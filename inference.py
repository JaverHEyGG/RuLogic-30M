"""Logic 1.5 Pro inference with PyTorch and safetensors."""
from dataclasses import dataclass
from pathlib import Path
from torch.nn.utils.rnn import pad_sequence
from safetensors.torch import load_file
import argparse

ROOT = Path(__file__).resolve().parent
@dataclass
class V4LoopQwenModelConfig:
    arch: str = "loopqwen_v4"
    vocab_size: int = 16384           # Существующий русский+математический BPE словарь (tied)
    d_model: int = 512                # +33% ширины (8 * 64 — кратно 64 для RTX 5070 & AVX2!)
    n_heads: int = 8                  # head_dim = 64
    n_kv_heads: int = 2               # GQA 4:1 -> kv_dim = 128 (кратно 64)
    d_ff: int = 1152                  # SwiGLU (18 * 64 — кратно 64)
    n_prelude_layers: int = 1         # 1 физический Prelude блок
    n_core_layers: int = 6            # 6 физических Core блоков (повторяются в цикле!)
    n_coda_layers: int = 1            # 1 физический Coda блок
    default_loops: int = 3            # 1 + 6*3 + 1 = 20 эффективных слоёв (адаптивно 1..4 -> 8..26 слоёв!)
    max_loops: int = 4                # До 4 циклов (26 слоёв) на трудных задачах
    max_seq_len: int = 1024
    rope_max_len: int = 2048
    rope_theta: float = 100000.0
    nope_interval: int = 4            # SmolLM3 3:1 RoPE/NoPE: каждый 4-й виртуальный слой без RoPE
    canon_kernel_size: int = 4        # Canon Layer: causal Depthwise Conv1d (k=4) до Attn и до FFN
    norm_eps: float = 1e-6
    dropout: float = 0.0
    tie_word_embeddings: bool = True
    use_mtp: bool = True              # Training-only Multi-Token Prediction (t+2), отбрасывается на инференсе
    use_exit_head: bool = True        # Опциональный Ouro exit-классификатор

    @property
    def head_dim(self) -> int:
        assert self.d_model % self.n_heads == 0
        return self.d_model // self.n_heads

    @property
    def effective_layers(self) -> int:
        return self.n_prelude_layers + self.n_core_layers * self.default_loops + self.n_coda_layers


from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as grad_ckpt




class ZeroCenteredRMSNorm(nn.Module):
    """Qwen3-Next / Qwen3.5 Zero-Centered RMSNorm: scale = (1 + weight), weight ~ 0 с weight_decay."""

    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.zeros(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        scale = (1.0 + self.weight).to(x.dtype)
        return F.rms_norm(x, (x.shape[-1],), scale, self.eps)


class CausalCanonConv1d(nn.Module):
    """
    Canon Layer (Allen-Zhu 2025): причинная Depthwise Conv1d (k=4) с остаточным соединением x + conv(x)
    и точным O(1) состоянием `conv_state` формы [B, D, k-1] для пошаговой генерации.
    """

    def __init__(self, dim: int, kernel_size: int = 4):
        super().__init__()
        self.dim = dim
        self.kernel_size = kernel_size
        self.conv = nn.Conv1d(dim, dim, kernel_size=kernel_size, groups=dim, bias=True)
        # Малая инициализация: на старте Canon мягко дополняет поток, не ломая остаточную ветку
        nn.init.normal_(self.conv.weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.conv.bias)

    def forward(
        self,
        x: torch.Tensor,
        conv_state: Optional[torch.Tensor] = None,
        use_cache: bool = False,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        # x: [B, T, D]
        B, T, D = x.shape
        k_pad = self.kernel_size - 1
        x_t = x.transpose(1, 2)  # [B, D, T]

        if conv_state is None:
            x_padded = F.pad(x_t, (k_pad, 0))  # [B, D, T + k_pad]
        else:
            x_padded = torch.cat([conv_state, x_t], dim=-1)  # [B, D, k_pad + T]

        out = F.conv1d(x_padded, self.conv.weight, self.conv.bias, groups=D)  # [B, D, T]
        new_state = x_padded[:, :, -k_pad:].detach() if use_cache else None
        return x + out.transpose(1, 2), new_state


def _precompute_rope(head_dim: int, max_len: int, theta: float) -> Tuple[torch.Tensor, torch.Tensor]:
    inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
    t = torch.arange(max_len, dtype=torch.float32)
    freqs = torch.outer(t, inv_freq)
    return torch.cos(freqs), torch.sin(freqs)


def _apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    # x: [B, H, T, D], cos/sin: [T, D/2] или [B, 1, T, D/2]
    d2 = x.shape[-1] // 2
    x1, x2 = x[..., :d2], x[..., d2:]
    if cos.ndim == 2:
        cos = cos.unsqueeze(0).unsqueeze(0)
        sin = sin.unsqueeze(0).unsqueeze(0)
    cos = cos.to(x.dtype)
    sin = sin.to(x.dtype)
    return torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)


@dataclass
class VirtualLayerCache:
    k: torch.Tensor
    v: torch.Tensor
    conv_attn: Optional[torch.Tensor]
    conv_ffn: Optional[torch.Tensor]


class LoopQwenBlock(nn.Module):
    """Физический блок LoopQwen: ZeroRMSNorm + Canon + Qwen Gated GQA + Value-Res + Canon + SwiGLU."""

    def __init__(self, cfg: V4LoopQwenModelConfig, residual_std: float):
        super().__init__()
        self.d_model = cfg.d_model
        self.n_heads = cfg.n_heads
        self.n_kv_heads = cfg.n_kv_heads
        self.head_dim = cfg.head_dim
        self.n_rep = cfg.n_heads // cfg.n_kv_heads
        self.max_loops = cfg.max_loops

        # Ветка внимания
        self.attn_norm = ZeroCenteredRMSNorm(cfg.d_model, cfg.norm_eps)
        self.canon_attn = CausalCanonConv1d(cfg.d_model, cfg.canon_kernel_size)
        # Объединённая проекция Q + Gate (Qwen Gated Attention, NeurIPS 2025 Best Paper)
        self.q_proj = nn.Linear(cfg.d_model, 2 * cfg.d_model, bias=False)
        self.k_proj = nn.Linear(cfg.d_model, cfg.n_kv_heads * cfg.head_dim, bias=False)
        self.v_proj = nn.Linear(cfg.d_model, cfg.n_kv_heads * cfg.head_dim, bias=False)
        self.o_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.q_norm = ZeroCenteredRMSNorm(cfg.head_dim, cfg.norm_eps)
        self.k_norm = ZeroCenteredRMSNorm(cfg.head_dim, cfg.norm_eps)
        # Value Residual (ResFormer) — по одному логиту на каждый возможный шаг цикла (0..max_loops-1)
        self.v_res_logit = nn.Parameter(torch.full((cfg.max_loops,), -2.0))

        # Ветка SwiGLU FFN
        self.ffn_norm = ZeroCenteredRMSNorm(cfg.d_model, cfg.norm_eps)
        self.canon_ffn = CausalCanonConv1d(cfg.d_model, cfg.canon_kernel_size)
        self.gate_proj = nn.Linear(cfg.d_model, cfg.d_ff, bias=False)
        self.up_proj = nn.Linear(cfg.d_model, cfg.d_ff, bias=False)
        self.down_proj = nn.Linear(cfg.d_ff, cfg.d_model, bias=False)

        # Инициализация: стандартная 0.02 + 1/L Residual Scaling на выходных проекциях!
        for lin in (self.q_proj, self.k_proj, self.v_proj, self.gate_proj, self.up_proj):
            nn.init.normal_(lin.weight, mean=0.0, std=0.02)
        nn.init.normal_(self.o_proj.weight, mean=0.0, std=residual_std)
        nn.init.normal_(self.down_proj.weight, mean=0.0, std=residual_std)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        use_rope: bool,
        loop_slot: int,
        v0: Optional[torch.Tensor] = None,
        layer_cache: Optional[VirtualLayerCache] = None,
        attn_bias: Optional[torch.Tensor] = None,
        use_cache: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, Optional[VirtualLayerCache]]:
        B, T, D = x.shape

        # --- 1. Attention Branch ---
        h = self.attn_norm(x)
        h, new_conv_attn = self.canon_attn(
            h,
            conv_state=layer_cache.conv_attn if layer_cache is not None else None,
            use_cache=use_cache,
        )

        qg = self.q_proj(h)
        q, gate = qg.chunk(2, dim=-1)  # [B, T, D], [B, T, D]
        q = q.view(B, T, self.n_heads, self.head_dim)
        k = self.k_proj(h).view(B, T, self.n_kv_heads, self.head_dim)
        v = self.v_proj(h).view(B, T, self.n_kv_heads, self.head_dim)

        q = self.q_norm(q).transpose(1, 2)  # [B, H, T, Dh]
        k = self.k_norm(k).transpose(1, 2)  # [B, Hkv, T, Dh]
        v = v.transpose(1, 2)               # [B, Hkv, T, Dh]

        if use_rope:
            q = _apply_rope(q, cos, sin)
            k = _apply_rope(k, cos, sin)

        # Value Residual (ResFormer): смешиваем с v0 от виртуального слоя 0
        v_raw_for_anchor = v
        if v0 is not None:
            lam = torch.sigmoid(self.v_res_logit[min(loop_slot, self.max_loops - 1)]).to(v.dtype)
            v = (1.0 - lam) * v + lam * v0

        if layer_cache is not None:
            k_full = torch.cat([layer_cache.k, k], dim=2)
            v_full = torch.cat([layer_cache.v, v], dim=2)
        else:
            k_full = k
            v_full = v

        # GQA repeat KV (сохраняет путь через FlashAttention на RTX 5070 — в 15x быстрее enable_gqa!)
        if self.n_rep > 1:
            k_sdpa = k_full.repeat_interleave(self.n_rep, dim=1)
            v_sdpa = v_full.repeat_interleave(self.n_rep, dim=1)
        else:
            k_sdpa, v_sdpa = k_full, v_full

        if attn_bias is not None:
            y = F.scaled_dot_product_attention(q, k_sdpa, v_sdpa, attn_mask=attn_bias, is_causal=False)
        else:
            is_causal = (layer_cache is None) and (T > 1)
            y = F.scaled_dot_product_attention(q, k_sdpa, v_sdpa, is_causal=is_causal)

        y = y.transpose(1, 2).contiguous().view(B, T, D)
        # Qwen Gated Attention: нелинейный sigmoid-гейт после SDPA убирает Attention Sinks!
        y = y * torch.sigmoid(gate)
        x = x + self.o_proj(y)

        # --- 2. SwiGLU FFN Branch ---
        hf = self.ffn_norm(x)
        hf, new_conv_ffn = self.canon_ffn(
            hf,
            conv_state=layer_cache.conv_ffn if layer_cache is not None else None,
            use_cache=use_cache,
        )
        ffn_out = self.down_proj(F.silu(self.gate_proj(hf)) * self.up_proj(hf))
        x = x + ffn_out

        new_cache = (
            VirtualLayerCache(k=k_full, v=v_full, conv_attn=new_conv_attn, conv_ffn=new_conv_ffn)
            if use_cache
            else None
        )
        return x, v_raw_for_anchor, new_cache


class MTPModule(nn.Module):
    """
    Training-only Multi-Token Prediction модуль (t+2, стиль Qwen3.5).
    Учит скрытое состояние h_t планировать на 2 токена вперёд; легко отбрасывается при инференсе!
    """

    def __init__(self, cfg: V4LoopQwenModelConfig):
        super().__init__()
        self.norm_h = ZeroCenteredRMSNorm(cfg.d_model, cfg.norm_eps)
        self.norm_e = ZeroCenteredRMSNorm(cfg.d_model, cfg.norm_eps)
        self.fuse_proj = nn.Linear(2 * cfg.d_model, cfg.d_model, bias=False)
        nn.init.normal_(self.fuse_proj.weight, mean=0.0, std=0.02)
        self.block = LoopQwenBlock(cfg, residual_std=0.02 / 4.0)
        self.out_norm = ZeroCenteredRMSNorm(cfg.d_model, cfg.norm_eps)

    def forward(
        self,
        hidden: torch.Tensor,
        next_embeds: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        attn_bias: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        # hidden: [B, T-1, D], next_embeds: [B, T-1, D]
        fused = self.fuse_proj(torch.cat([self.norm_h(hidden), self.norm_e(next_embeds)], dim=-1))
        out, _, _ = self.block(
            fused,
            cos=cos,
            sin=sin,
            use_rope=True,
            loop_slot=0,
            v0=None,
            layer_cache=None,
            attn_bias=attn_bias,
            use_cache=False,
        )
        return self.out_norm(out)


class LoopQwenLM(nn.Module):
    """
    RuLogic-LoopQwen-30M (v4): 29.94M физических параметров, 20 эффективных слоёв (адаптивно 8..26!).
    """

    def __init__(self, cfg: V4LoopQwenModelConfig):
        super().__init__()
        self.cfg = cfg
        residual_std = 0.02 / (2.0 * max(1, cfg.effective_layers))

        self.embed_tokens = nn.Embedding(cfg.vocab_size, cfg.d_model)
        nn.init.normal_(self.embed_tokens.weight, mean=0.0, std=0.02)

        # Обучаемый эмбеддинг номера цикла Core (0..max_loops-1)
        self.loop_step_emb = nn.Embedding(cfg.max_loops, cfg.d_model)
        nn.init.normal_(self.loop_step_emb.weight, mean=0.0, std=0.02)

        self.prelude = nn.ModuleList([LoopQwenBlock(cfg, residual_std) for _ in range(cfg.n_prelude_layers)])
        self.core = nn.ModuleList([LoopQwenBlock(cfg, residual_std) for _ in range(cfg.n_core_layers)])
        self.coda = nn.ModuleList([LoopQwenBlock(cfg, residual_std) for _ in range(cfg.n_coda_layers)])

        self.final_norm = ZeroCenteredRMSNorm(cfg.d_model, cfg.norm_eps)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        if cfg.tie_word_embeddings:
            self.lm_head.weight = self.embed_tokens.weight
        else:
            nn.init.normal_(self.lm_head.weight, mean=0.0, std=0.02)

        self.exit_head = nn.Linear(cfg.d_model, 1, bias=True) if cfg.use_exit_head else None
        if self.exit_head is not None:
            nn.init.normal_(self.exit_head.weight, mean=0.0, std=0.01)
            nn.init.zeros_(self.exit_head.bias)

        self.mtp = MTPModule(cfg) if cfg.use_mtp else None

        cos, sin = _precompute_rope(cfg.head_dim, cfg.rope_max_len, cfg.rope_theta)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)

        self.grad_checkpoint = False

    def num_parameters(self, include_mtp: bool = False) -> int:
        seen = set()
        total = 0
        for name, p in self.named_parameters():
            if not include_mtp and name.startswith("mtp."):
                continue
            if id(p) not in seen:
                seen.add(id(p))
                total += p.numel()
        return total

    def num_mtp_parameters(self) -> int:
        if self.mtp is None:
            return 0
        return sum(p.numel() for p in self.mtp.parameters())

    def _build_attn_bias(
        self,
        attention_mask: Optional[torch.Tensor],
        T: int,
        past_len: int,
        dtype: torch.dtype,
        device: torch.device,
    ) -> Optional[torch.Tensor]:
        if attention_mask is None:
            return None
        total_len = past_len + T
        # attention_mask: [B, total_len] (1=real, 0=pad)
        B = attention_mask.shape[0]
        q_pos = torch.arange(past_len, total_len, device=device)
        k_pos = torch.arange(total_len, device=device)
        causal_allow = k_pos.unsqueeze(0) <= q_pos.unsqueeze(1)  # [T, total_len]
        key_allow = attention_mask[:, None, None, :].bool()      # [B, 1, 1, total_len]
        allow = causal_allow[None, None, :, :] & key_allow       # [B, 1, T, total_len]
        # Защита от полностью замаскированной строки (left-pad query) -> избегаем NaN в softmax
        row_has_any = allow.any(dim=-1, keepdim=True)
        allow = torch.where(row_has_any, allow, causal_allow[None, None, :, :])
        bias = torch.zeros((B, 1, T, total_len), dtype=dtype, device=device)
        bias.masked_fill_(~allow, float("-inf"))
        return bias

    def _run_block(
        self,
        blk: LoopQwenBlock,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        use_rope: bool,
        loop_slot: int,
        v0: Optional[torch.Tensor],
        layer_cache: Optional[VirtualLayerCache],
        attn_bias: Optional[torch.Tensor],
        use_cache: bool,
    ):
        if self.grad_checkpoint and self.training and not use_cache:
            def fn(x_in, v0_in):
                return blk(
                    x_in,
                    cos=cos,
                    sin=sin,
                    use_rope=use_rope,
                    loop_slot=loop_slot,
                    v0=v0_in,
                    layer_cache=None,
                    attn_bias=attn_bias,
                    use_cache=False,
                )[:2]
            out_x, out_v = grad_ckpt(fn, x, v0, use_reentrant=False)
            return out_x, out_v, None
        return blk(
            x,
            cos=cos,
            sin=sin,
            use_rope=use_rope,
            loop_slot=loop_slot,
            v0=v0,
            layer_cache=layer_cache,
            attn_bias=attn_bias,
            use_cache=use_cache,
        )

    def forward(
        self,
        input_ids: torch.Tensor,
        labels: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        past_key_values: Optional[List[VirtualLayerCache]] = None,
        use_cache: bool = False,
        n_loops: Optional[int] = None,
        mtp_weight: float = 0.0,
        depth_sup_weight: float = 0.0,
        return_aux: bool = False,
    ):
        """
        Совместимо с сигнатурой RuLogicLM: возвращает (logits, loss, present_kv)
        (или (logits, loss, present_kv, aux_dict) при return_aux=True).
        """
        B, T = input_ids.shape
        device = input_ids.device
        loops = int(n_loops if n_loops is not None else self.cfg.default_loops)
        if not (1 <= loops <= self.cfg.max_loops):
            raise ValueError(f"n_loops={loops} вне диапазона [1, {self.cfg.max_loops}]")

        past_len = past_key_values[0].k.shape[2] if (past_key_values is not None and len(past_key_values) > 0) else 0
        if past_len + T > self.cfg.rope_max_len:
            raise ValueError(f"Длина {past_len + T} превышает rope_max_len={self.cfg.rope_max_len}")

        embeds = self.embed_tokens(input_ids)  # [B, T, D]
        x = embeds
        cos = self.rope_cos[past_len : past_len + T]
        sin = self.rope_sin[past_len : past_len + T]
        attn_bias = self._build_attn_bias(attention_mask, T, past_len, x.dtype, device)

        new_caches: Optional[List[VirtualLayerCache]] = [] if use_cache else None
        v_idx = 0
        v0: Optional[torch.Tensor] = None
        h_after_loop1: Optional[torch.Tensor] = None

        # 1. Prelude (виртуальный слой 0)
        for blk in self.prelude:
            lc = past_key_values[v_idx] if past_key_values is not None else None
            use_rope = ((v_idx + 1) % self.cfg.nope_interval) != 0
            x, v_out, nc = self._run_block(blk, x, cos, sin, use_rope, 0, None if v_idx == 0 else v0, lc, attn_bias, use_cache)
            if v_idx == 0:
                v0 = v_out
            if use_cache:
                new_caches.append(nc)
            v_idx += 1

        # 2. Core × loops (виртуальные слои 1 .. 6*loops)
        for r in range(loops):
            step_vec = self.loop_step_emb.weight[r].to(x.dtype)
            x = x + step_vec
            for blk in self.core:
                lc = past_key_values[v_idx] if past_key_values is not None else None
                use_rope = ((v_idx + 1) % self.cfg.nope_interval) != 0
                x, _, nc = self._run_block(blk, x, cos, sin, use_rope, r, v0, lc, attn_bias, use_cache)
                if use_cache:
                    new_caches.append(nc)
                v_idx += 1
            if r == 0 and depth_sup_weight > 0.0 and loops >= 2 and labels is not None:
                h_after_loop1 = x

        # 3. Coda (последний виртуальный слой)
        for blk in self.coda:
            lc = past_key_values[v_idx] if past_key_values is not None else None
            use_rope = ((v_idx + 1) % self.cfg.nope_interval) != 0
            x, _, nc = self._run_block(blk, x, cos, sin, use_rope, loops - 1, v0, lc, attn_bias, use_cache)
            if use_cache:
                new_caches.append(nc)
            v_idx += 1

        h_final = self.final_norm(x)
        logits = self.lm_head(h_final)

        loss = None
        aux: Dict[str, float] = {}
        if labels is not None:
            shift_logits = logits[:, :-1, :].contiguous()
            shift_labels = labels[:, 1:].contiguous()
            ntp_loss = F.cross_entropy(
                shift_logits.view(-1, shift_logits.size(-1)),
                shift_labels.view(-1),
                ignore_index=-100,
            )
            loss = ntp_loss
            aux["ntp_loss"] = float(ntp_loss.item())

            # Training-only Multi-Token Prediction (t+2)
            if self.mtp is not None and mtp_weight > 0.0 and T >= 3:
                mtp_bias = self._build_attn_bias(
                    attention_mask[:, :-1] if attention_mask is not None else None,
                    T - 1,
                    0,
                    x.dtype,
                    device,
                )
                h_mtp = self.mtp(
                    h_final[:, :-1, :],
                    embeds[:, 1:, :],
                    cos=self.rope_cos[: T - 1],
                    sin=self.rope_sin[: T - 1],
                    attn_bias=mtp_bias,
                )
                mtp_logits = self.lm_head(h_mtp[:, :-1, :]).contiguous()  # предсказывает labels[:, 2:]
                mtp_targets = labels[:, 2:].contiguous()
                if (mtp_targets != -100).any():
                    mtp_loss = F.cross_entropy(
                        mtp_logits.view(-1, mtp_logits.size(-1)),
                        mtp_targets.view(-1),
                        ignore_index=-100,
                    )
                    loss = loss + mtp_weight * mtp_loss
                    aux["mtp_loss"] = float(mtp_loss.item())

            # Auxiliary 1-Loop Depth Supervision (учит нативный быстрый режим n_loops=1!)
            if h_after_loop1 is not None and depth_sup_weight > 0.0:
                h1 = h_after_loop1
                coda_v_idx = self.cfg.n_prelude_layers + self.cfg.n_core_layers
                for blk in self.coda:
                    use_rope = ((coda_v_idx + 1) % self.cfg.nope_interval) != 0
                    h1, _, _ = self._run_block(blk, h1, cos, sin, use_rope, 0, v0, None, attn_bias, False)
                    coda_v_idx += 1
                logits_1 = self.lm_head(self.final_norm(h1))
                l1 = F.cross_entropy(
                    logits_1[:, :-1, :].contiguous().view(-1, logits_1.size(-1)),
                    shift_labels.view(-1),
                    ignore_index=-100,
                )
                loss = loss + depth_sup_weight * l1
                aux["loop1_loss"] = float(l1.item())

        if return_aux:
            return logits, loss, new_caches, aux
        return logits, loss, new_caches

    @torch.no_grad()
    def generate(
        self,
        input_ids: torch.Tensor,
        max_new_tokens: int = 256,
        temperature: float = 0.0,
        top_p: float = 0.9,
        top_k: int = 50,
        repetition_penalty: float = 1.0,
        stop_token_ids: Optional[List[int]] = None,
        pad_token_id: int = 0,
        n_loops: Optional[int] = None,
    ) -> torch.Tensor:
        """Быстрая батчевая генерация с KV-кэшем и Canon Conv1d-кэшем по всем виртуальным слоям."""
        self.eval()
        B, T0 = input_ids.shape
        device = input_ids.device
        loops = int(n_loops if n_loops is not None else self.cfg.default_loops)
        stops = set(stop_token_ids or [])

        # Поддержка left-padding в батчевой генерации
        has_pad = bool((input_ids == pad_token_id).any().item()) if B > 1 else False
        attn_mask = (input_ids != pad_token_id).long() if has_pad else None

        logits, _, past = self.forward(
            input_ids,
            attention_mask=attn_mask,
            past_key_values=None,
            use_cache=True,
            n_loops=loops,
        )
        next_logits = logits[:, -1, :]
        generated = input_ids
        finished = torch.zeros(B, dtype=torch.bool, device=device)

        for _ in range(max_new_tokens):
            if generated.shape[1] >= self.cfg.rope_max_len - 1:
                break

            step_logits = next_logits.float().clone()
            if repetition_penalty > 1.0:
                window = generated[:, -96:]
                for b in range(B):
                    seen = torch.unique(window[b])
                    vals = step_logits[b, seen]
                    step_logits[b, seen] = torch.where(vals > 0, vals / repetition_penalty, vals * repetition_penalty)

            if temperature <= 0.0:
                next_tok = torch.argmax(step_logits, dim=-1, keepdim=True)
            else:
                step_logits = step_logits / temperature
                if top_k > 0 and top_k < step_logits.size(-1):
                    kth = torch.topk(step_logits, top_k, dim=-1).values[:, -1:]
                    step_logits = step_logits.masked_fill(step_logits < kth, float("-inf"))
                probs = F.softmax(step_logits, dim=-1)
                if 0.0 < top_p < 1.0:
                    sorted_p, sorted_idx = torch.sort(probs, descending=True, dim=-1)
                    cdf = torch.cumsum(sorted_p, dim=-1)
                    mask = (cdf - sorted_p) > top_p
                    sorted_p = sorted_p.masked_fill(mask, 0.0)
                    sorted_p = sorted_p / sorted_p.sum(dim=-1, keepdim=True).clamp(min=1e-8)
                    pick = torch.multinomial(sorted_p, num_samples=1)
                    next_tok = sorted_idx.gather(-1, pick)
                else:
                    next_tok = torch.multinomial(probs, num_samples=1)

            if stops:
                next_tok = torch.where(finished.unsqueeze(-1), torch.full_like(next_tok, pad_token_id), next_tok)
                for st in stops:
                    finished = finished | (next_tok.squeeze(-1) == st)

            generated = torch.cat([generated, next_tok], dim=-1)
            if finished.all():
                break

            if attn_mask is not None:
                attn_mask = torch.cat([attn_mask, (~finished).long().unsqueeze(-1)], dim=-1)

            logits, _, past = self.forward(
                next_tok,
                attention_mask=attn_mask,
                past_key_values=past,
                use_cache=True,
                n_loops=loops,
            )
            next_logits = logits[:, -1, :]

        return generated

    def export_inference_state_dict(self) -> Dict[str, torch.Tensor]:
        """Экспортирует чистый state_dict для инференса (строго 29.94M, без training-only MTP!)."""
        return {k: v.detach().cpu() for k, v in self.state_dict().items() if not k.startswith("mtp.")}



"""Обёртка над кастомным BPE-токенизатором и единый шаблон чата с тегами <think>."""

from pathlib import Path
from typing import Dict, List, Optional, Tuple

from tokenizers import Tokenizer

SPECIAL_TOKENS = [
    "<|pad|>",        # 0
    "<|bos|>",        # 1
    "<|eos|>",        # 2
    "<|system|>",     # 3
    "<|user|>",       # 4
    "<|assistant|>",  # 5
    "<|end|>",        # 6
    "<think>",        # 7
    "</think>",       # 8
]

PAD_TOKEN = "<|pad|>"
BOS_TOKEN = "<|bos|>"
EOS_TOKEN = "<|eos|>"
SYSTEM_TOKEN = "<|system|>"
USER_TOKEN = "<|user|>"
ASSISTANT_TOKEN = "<|assistant|>"
END_TOKEN = "<|end|>"
THINK_START = "<think>"
THINK_END = "</think>"


class RuTokenizer:
    """Лёгкая, быстрая обёртка над HuggingFace `tokenizers.Tokenizer`."""

    def __init__(self, tokenizer_path: Path):
        if not Path(tokenizer_path).exists():
            raise FileNotFoundError(
                f"Токенизатор не найден: {tokenizer_path}. "
                f"Сначала запустите 01_train_tokenizer.py (или 1_tokenizer.bat)."
            )
        self.tok = Tokenizer.from_file(str(tokenizer_path))
        self.pad_id = self.tok.token_to_id(PAD_TOKEN)
        self.bos_id = self.tok.token_to_id(BOS_TOKEN)
        self.eos_id = self.tok.token_to_id(EOS_TOKEN)
        self.system_id = self.tok.token_to_id(SYSTEM_TOKEN)
        self.user_id = self.tok.token_to_id(USER_TOKEN)
        self.assistant_id = self.tok.token_to_id(ASSISTANT_TOKEN)
        self.end_id = self.tok.token_to_id(END_TOKEN)
        self.think_start_id = self.tok.token_to_id(THINK_START)
        self.think_end_id = self.tok.token_to_id(THINK_END)
        self.vocab_size = self.tok.get_vocab_size()

        for name, tid in [
            ("pad_id", self.pad_id),
            ("bos_id", self.bos_id),
            ("eos_id", self.eos_id),
            ("assistant_id", self.assistant_id),
            ("end_id", self.end_id),
            ("think_start_id", self.think_start_id),
            ("think_end_id", self.think_end_id),
        ]:
            if tid is None:
                raise ValueError(f"В токенизаторе отсутствует спецтокен {name}")

    def encode(self, text: str, add_bos: bool = False, add_eos: bool = False) -> List[int]:
        ids = self.tok.encode(text, add_special_tokens=False).ids
        if add_bos:
            ids = [self.bos_id] + ids
        if add_eos:
            ids = ids + [self.eos_id]
        return ids

    def encode_batch(self, texts: List[str], add_eos: bool = True) -> List[List[int]]:
        """Многопоточная Rust-токенизация батча текстов на всех ядрах CPU (в 5-10x быстрее encode)."""
        encs = self.tok.encode_batch(texts, add_special_tokens=False)
        if add_eos:
            eos = self.eos_id
            return [e.ids + [eos] for e in encs]
        return [e.ids for e in encs]

    def decode(self, ids: List[int], skip_special_tokens: bool = False) -> str:
        if skip_special_tokens:
            skip = {
                self.pad_id,
                self.bos_id,
                self.eos_id,
                self.system_id,
                self.user_id,
                self.assistant_id,
                self.end_id,
            }
            ids = [i for i in ids if i not in skip]
        return self.tok.decode(ids, skip_special_tokens=False)

    def format_chat_prompt(
        self,
        messages: List[Dict[str, str]],
        add_generation_prompt: bool = True,
        prefill_think: bool = False,
    ) -> str:
        """Собирает текстовый промпт в едином формате RuLogic-30M."""
        parts = [BOS_TOKEN]
        for msg in messages:
            role = msg["role"]
            content = msg["content"].strip()
            if role == "system":
                parts.append(f"{SYSTEM_TOKEN}\n{content}{END_TOKEN}\n")
            elif role == "user":
                parts.append(f"{USER_TOKEN}\n{content}{END_TOKEN}\n")
            elif role == "assistant":
                parts.append(f"{ASSISTANT_TOKEN}\n{content}{END_TOKEN}\n")
        if add_generation_prompt:
            parts.append(f"{ASSISTANT_TOKEN}\n")
            if prefill_think:
                parts.append(f"{THINK_START}\n")
        return "".join(parts)

    def encode_sft_conversation(
        self,
        messages: List[Dict[str, str]],
        max_len: int = 1024,
    ) -> Tuple[List[int], List[int]]:
        """
        Кодирует диалог для дистилляции (SFT) с точной маской лосса:
        labels == -100 для всех токенов system/user, и реальные token_id
        только для ответов assistant (включая <think>...</think> и <|end|>).
        """
        input_ids: List[int] = [self.bos_id]
        labels: List[int] = [-100]

        for msg in messages:
            role = msg["role"]
            content = msg["content"].strip()
            if not content:
                continue

            if role == "system":
                seg = self.encode(f"{SYSTEM_TOKEN}\n{content}{END_TOKEN}\n")
                input_ids.extend(seg)
                labels.extend([-100] * len(seg))
            elif role == "user":
                seg = self.encode(f"{USER_TOKEN}\n{content}{END_TOKEN}\n")
                input_ids.extend(seg)
                labels.extend([-100] * len(seg))
            elif role == "assistant":
                prefix = self.encode(f"{ASSISTANT_TOKEN}\n")
                body = self.encode(f"{content}{END_TOKEN}\n")
                input_ids.extend(prefix)
                labels.extend([-100] * len(prefix))
                input_ids.extend(body)
                labels.extend(body)

        if len(input_ids) > max_len:
            input_ids = input_ids[:max_len]
            labels = labels[:max_len]

        return input_ids, labels

ARCH = "logic_1_5_pro_20x512"


@dataclass(frozen=True)
class Level:
    context: int
    think: int
    reserve: int = 128


LEVELS = {"low": Level(1024, 64), "medium": Level(1024, 180),
          "high": Level(1024, 512), "xhigh": Level(2048, 900)}
SYSTEM = ("Ти Logic 1.5 Pro. Відповідай мовою запиту. Перевіряй обчислення. "
          "Якщо бракує даних, уточни умову.")


def system(level):
    if level not in LEVELS:
        raise ValueError("Choose low, medium, high or xhigh")
    return SYSTEM + "\nreasoning=" + level


class Logic15Pro(LoopQwenLM):
    def __init__(self):
        # Reuse the Lite dispatch and cache API, but allocate all 20 blocks independently.
        cfg = V4LoopQwenModelConfig(arch=ARCH, d_ff=2048, max_loops=3, max_seq_len=2048,
                                    use_exit_head=False, use_mtp=False)
        LoopQwenLM.__init__(self, cfg)
        for i, block in enumerate(self.core):
            block.core_index = i
        self.extra_passes = nn.ModuleList([
            nn.ModuleList([LoopQwenBlock(cfg, 0.02/(2*cfg.effective_layers)) for _ in self.core])
            for _ in range(2)])
        assert self.num_parameters() == 89780796

    def _run_block(self, blk, x, cos, sin, use_rope, loop_slot, v0,
                   layer_cache, attn_bias, use_cache):
        if loop_slot and hasattr(blk, "core_index"):
            blk = self.extra_passes[loop_slot - 1][blk.core_index]
        return super()._run_block(blk, x, cos, sin, use_rope, loop_slot, v0,
                                  layer_cache, attn_bias, use_cache)

    def forward(self, input_ids, labels=None, attention_mask=None,
                past_key_values=None, use_cache=False, n_loops=None,
                mtp_weight=0.0, depth_sup_weight=0.0, return_aux=False):
        if mtp_weight:
            raise ValueError("This prototype does not include an MTP head")
        if past_key_values is not None:
            depth = self.cfg.default_loops if n_loops is None else n_loops
            expected = len(self.prelude) + len(self.core) * depth + len(self.coda)
            if len(past_key_values) != expected:
                raise ValueError("Cache depth mismatch. Recompute the prompt at this depth.")
            # With a cached prefix and a multi-token suffix, SDPA needs an
            # explicit offset causal mask even when no padding is present.
            if input_ids.size(1) > 1 and attention_mask is None:
                total = past_key_values[0].k.size(2) + input_ids.size(1)
                attention_mask = input_ids.new_ones((input_ids.size(0), total))
        return super().forward(input_ids, labels, attention_mask, past_key_values,
                               use_cache, n_loops, mtp_weight, depth_sup_weight, return_aux)

@dataclass
class Response:
    text: str
    thought_tokens: int
    prompt_tokens: int
    new_tokens: int
    forced_close: bool
    truncated: bool

    @property
    def final(self):
        return self.text.split("</think>")[-1].strip() if "<think>" not in self.text or "</think>" in self.text else ""


@torch.inference_mode()
def generate(model,tok,prompts,level="medium",temperature=0.,limit=None,stop_at=None):
    """Prompts are unpadded token lists. Never cut the question or mix effort levels."""
    import time
    spec=LEVELS[level]
    if not prompts or not all(len(x)>0 for x in prompts):
        raise ValueError("Empty prompts")
    device=model.embed_tokens.weight.device
    width=max(map(len,prompts))
    room=spec.context-width
    if room<spec.reserve+4:
        raise ValueError(f"Недостаточно места для ответа. Сократите запрос до {spec.context-spec.reserve-4} токенов с учётом шаблона.")
    room=min(room,limit) if limit is not None else room
    if room<4:
        raise ValueError("Output limit too small")
    allowance=min(spec.think,room-min(spec.reserve,max(32,room//4))-2)
    allowance=max(0,allowance)
    batch=pad_sequence([torch.tensor(row) for row in prompts], batch_first=True,
                       padding_side="left", padding_value=tok.pad_id).to(device)
    mask=(batch!=tok.pad_id).long() if any(len(row)!=width for row in prompts) else None
    model.eval()
    seq=[[] for _ in prompts]
    counting=[False]*len(seq)
    used=[0]*len(seq)
    closed=[False]*len(seq)
    done=[False]*len(seq)
    cache=None
    with torch.autocast(device.type,dtype=torch.bfloat16,enabled=device.type=="cuda"):
        for j in range(room):
            if j%16==0 and stop_at and time.time()>=stop_at:
                raise TimeoutError("Generation reached its deadline")
            logits,_,cache=model(batch,attention_mask=mask,past_key_values=cache,use_cache=True)
            scores=logits[:,-1].float().contiguous()
            del logits
            scores[:,[tok.pad_id,tok.user_id,tok.assistant_id,tok.system_id,tok.bos_id]]=-torch.inf
            if j or not allowance:
                scores[:,tok.think_start_id]=-torch.inf
            force=[]
            for i,active in enumerate(counting):
                if not active:
                    scores[i,tok.think_end_id]=-torch.inf
                elif used[i]>=allowance:
                    force.append(i)
                else:
                    scores[i,[tok.end_id,tok.eos_id]]=-torch.inf
            if temperature>0:
                values,idx=scores.topk(40)
                nxt=idx.gather(1,torch.multinomial((values/temperature).softmax(-1),1)).squeeze(1)
            else:
                nxt=scores.argmax(-1)
            ids=nxt.tolist()
            for i,t in enumerate(ids):
                if done[i]:
                    ids[i]=tok.pad_id
                    continue
                if i in force:
                    t=ids[i]=tok.think_end_id
                    closed[i]=True
                if t in (tok.end_id,tok.eos_id):
                    done[i]=True
                    continue
                seq[i].append(t)
                if t==tok.think_start_id:
                    counting[i]=True
                elif t==tok.think_end_id:
                    counting[i]=False
                elif counting[i]:
                    used[i]+=1
            if all(done):
                break
            batch=torch.tensor(ids,device=device)[:,None]
            if mask is not None:
                mask=torch.cat((mask,(batch!=tok.pad_id).long()),1)
    return [Response(tok.decode(row),used[i],len(prompts[i]),len(row),closed[i],not done[i])
            for i,row in enumerate(seq)]


def prompt(tok, messages):
    return tok.encode(tok.format_chat_prompt(messages))



def load(device="cpu"):
    model = Logic15Pro()
    weights = load_file(str(ROOT / "model.safetensors"))
    weights["lm_head.weight"] = weights["embed_tokens.weight"]
    model.load_state_dict(weights, strict=True)
    return model.to(device).eval(), RuTokenizer(ROOT / "tokenizer.json")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("question")
    parser.add_argument("--level", choices=LEVELS, default="medium")
    args = parser.parse_args()
    torch.set_num_threads(4)
    net, tok = load("cuda" if torch.cuda.is_available() else "cpu")
    messages = [{"role":"system","content":system(args.level)},
                {"role":"user","content":args.question}]
    answer = generate(net, tok, [prompt(tok, messages)], args.level)[0]
    print(answer.final)
