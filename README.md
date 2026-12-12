<div align="center">

# RuLogic 1.4 LoopQwen (29.94M)

**Русскоязычная рассуждающая LLM нового поколения на 29.94M физических параметров (20 эффективных слоёв), обученная с нуля на одной домашней RTX 5070**

*Архитектура LoopQwen (Ouro/LoopLM + Qwen Gated Attention + Canon + Value-Res + MTP + Muon + Qwen GSPO) · 0% Программирования*

[![Hugging Face 1.4](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-RuLogic--1.4-FFD21E?style=for-the-badge)](https://huggingface.co/mryouegor/RuLogic-1.4)
[![Live Web Chat](https://img.shields.io/badge/%F0%9F%92%AC%20Live%20Web%20Chat-92--5--76--71.sslip.io-10B981?style=for-the-badge)](https://92-5-76-71.sslip.io)
[![Parameters](https://img.shields.io/badge/Parameters-29.94M%20(20%20eff.%20layers)-2546F0?style=for-the-badge)](#архитектура-loopqwen-30m)
[![GSM8K-RU](https://img.shields.io/badge/GSM8K--RU-11.2%25%20(%C3%974.5%20vs%201.3)-7C3AED?style=for-the-badge)](#бенчмарки-14-vs-13-vs-12-vs-rugpt2-125m)
[![License](https://img.shields.io/badge/License-MIT-slate?style=for-the-badge)](LICENSE)

[🤗 RuLogic 1.4 на HuggingFace](https://huggingface.co/mryouegor/RuLogic-1.4) ·
[💬 Живой веб-чат](https://92-5-76-71.sslip.io) ·
[📊 Бенчмарки 1.4 vs 1.3 vs 1.2 vs ruGPT2](#бенчмарки-14-vs-13-vs-12-vs-rugpt2-125m) ·
[📈 Реальный чат & Qwen GSPO](#реальный-тест-и-qwen-gspo-rl) ·
[🏗️ Архитектура LoopQwen](#архитектура-loopqwen-30m)

</div>

---

## О проекте

**RuLogic 1.4 LoopQwen** — четвёртое поколение компактной русскоязычной рассуждающей нейросети, обученной **полностью с нуля** на одной домашней **NVIDIA GeForce RTX 5070 (12 GB)** за ~7 часов.

Вместо классического узкого 16-слойного трансформера (`d=384`) в **1.4** применена передовая рекуррентная архитектура **LoopQwen-30M** (`1 Prelude + 6 Core × 3 цикла + 1 Coda = 20 эффективных слоёв` при ширине **`d_model=512`**) и полный 5-этапный пайплайн обучения в стиле **Qwen 3.5 / 3.8 / 4**:

- **Меньше весов, выше качество:** ровно **29,937,697** физических параметров (~59.9 МБ BF16, **~29.9 МБ в Q8 INT8**) — меньше, чем у RuLogic 1.2/1.3 (30.29M) и в **4.18× меньше**, чем у `ruGPT2-125M` от Сбера.
- **Прорыв в претрейне:** благодаря связке `LoopQwen + Muon + Multi-Token Prediction (t+2)` база достигла **`6.15 Val PPL` всего на 852M токенов** — лучше, чем у RuLogic 1.2/1.3 на **1.2B токенов** (`7.53 PPL`).
- **Прорыв в многошаговой логике и задачах:**
  - **`GSM8K-RU (test)`**: **`11.2%`** — в **4.5× выше RuLogic 1.3 (`2.5%`)** и в **2.9× выше `ruGPT2-125M` (`3.8%`)**!
  - **Алгебра и уравнения (Real-World тест):** **`80%`** (в **2× выше** RuLogic 1.3 `40%`), **логика — `80%`**, **понимание опечаток — `100%`**.
  - **Среднее по 8 открытым тестам:** **`36.1%`** на GSPO (и `36.9%` на Soup 50/50) — на **+3.6% выше `ruGPT2-125M` (`32.5%`)** при **4.18× меньшем размере**!

---

## 🤗 Веса на HuggingFace и Live Demo

| Модель | Параметры / Вес | Ключевое отличие | Ссылка |
|---|---|---|---|
| **RuLogic 1.4 LoopQwen (GSPO)** *(NEW)* | **29.94M** (59.9 МБ BF16 · ~29.9 МБ Q8) | 20 эфф. слоёв · d=512 · Gated Attn · Canon · **GSM8K 11.2%** | [`mryouegor/RuLogic-1.4`](https://huggingface.co/mryouegor/RuLogic-1.4) |
| **RuLogic 1.3 (DPO Always-Think)** | 30.29M (57.8 МБ BF16 · ~30.3 МБ Q8) | 16 слоёв · d=384 · SimpleAr **40.8%** · DPO 100% | [`mryouegor/RuLogic-1.3`](https://huggingface.co/mryouegor/RuLogic-1.3) |
| **RuLogic 1.2 (v2.1 SFT AUTO)** | 30.29M (57.8 МБ BF16 · ~30.3 МБ Q8) | 16 слоёв · d=384 · Открытый бесплатный API | [`mryouegor/RuLogic-30M`](https://huggingface.co/mryouegor/RuLogic-30M) |
| **Онлайн Веб-Чат (1.4 / 1.3 / 1.2)** | C AVX2 `Q8_0` движок на CPU | Бесплатный веб-чат + OpenAI-совместимый API | [92-5-76-71.sslip.io](https://92-5-76-71.sslip.io) |

---

## Бенчмарки: 1.4 vs 1.3 vs 1.2 vs ruGPT2-125M

<p align="center">
  <img src="showcase/01_RuLogic_1_4_vs_1_3_vs_1_2_vs_ruGPT2.png" alt="RuLogic 1.4 LoopQwen vs 1.3 vs 1.2 vs ruGPT2-125M Open Russian Benchmarks" width="100%" />
</p>

100% честные локальные замеры на 8 открытых русских бенчмарках (**MERA**, **BoolQ-RU**, **HellaSwag-RU**, **GSM8K-RU test**):

| Открытый бенчмарк | Случ. | `ruGPT2-125M` *(125.2M, Сбер)* | `RuLogic 1.2` *(30.29M)* | `RuLogic 1.3` *(30.29M)* | **`RuLogic 1.4 LoopQwen`** *(29.94M)* |
|---|---:|---:|---:|---:|---:|
| **GSM8K-RU (test)** *(многошаговые задачи)* | 0% | 3.8% | 3.8% | 2.5% | **11.2%** *(×4.5 vs 1.3!)* |
| **MERA / SimpleAr** *(арифметика)* | 0% | 0.0% | 1.7% | **40.8%** | 30.0% |
| **MERA / MathLogicQA** *(матем. и логика)* | 25% | 24.0% | **29.0%** | 27.0% | 28.0% |
| **MERA / RuWorldTree** *(наука)* | 25% | **27.8%** | 26.1% | 26.1% | **27.8%** |
| **MERA / PARus** *(причина/следствие)* | 50% | **57.0%** | 52.0% | 51.0% | 53.0% |
| **HellaSwag-RU** *(здравый смысл)* | 25% | **39.0%** | 33.5% | 29.5% | 31.0% |
| **BoolQ-RU** *(чтение)* | 50% | 63.5% | 63.5% | 63.5% | 63.5% |
| **MERA / RWSD** *(Winograd)* | 50% | 44.6% | 44.6% | 44.6% | 44.6% |
| **СРЕДНЕЕ (все 8 тестов)** | 28.1% | 32.5% | 31.8% | 35.6% | **36.1%** *(+3.6% vs 125M!)* |
| **Физические параметры** | — | 125.23M | 30.29M | 30.29M | **29.94M** *(в 4.2× меньше!)* |

---

## Реальный тест и Qwen GSPO RL

<p align="center">
  <img src="showcase/02_RuLogic_1_4_RealWorld_and_GSPO.png" alt="RuLogic 1.4 Real-World Chat & Qwen GSPO RL" width="100%" />
</p>

- **Алгебра и уравнения:** `40%` (1.3) → **`80%`** (1.4 LoopQwen — рост в 2 раза!)
- **Логика и загадки:** `60%` (1.3) → **`80%`** (1.4 LoopQwen)
- **Понимание русских опечаток:** стабильные **`100%`**
- **Qwen GSPO RL (`Clip-Higher 3e-4 / 4e-4` + Dr. GRPO + DAPO):** ровный рост точности без коллапса энтропии (`Eval Acc = 68.8%`, формат `93.8%`, стабильный `KL < 0.03`).

---

## Архитектура LoopQwen-30M

<p align="center">
  <img src="showcase/03_RuLogic_1_4_LoopQwen_Technical_Overview.png" alt="RuLogic 1.4 LoopQwen Technical Overview" width="100%" />
</p>

- **Looped Prelude–Core–Coda (`1 + 6×3 + 1 = 20` эффективных слоёв)** из **8 физических блоков** при ширине **`d_model = 512`**, `d_ff = 1152`, `GQA 8Q / 2KV` (`head_dim = 64`). Все размерности кратны 64 для Tensor Cores RTX 5070 и AVX2 `Q8_0` C-движка.
- **Qwen Gated Attention (NeurIPS 2025 Best Paper):** `q_proj -> (Q, Gate)`, `y = SDPA(Q, K, V) * sigmoid(Gate)` — убирает Attention Sinks и стабилизирует длинные цепочки `<think>`.
- **Zero-Centered RMSNorm + 1/L Residual Scaling + `loop_step_emb`:** идеальная стабильность при рекуррентном проходе ядра.
- **Canon Layers (Allen-Zhu, 2025):** 2 причинные `Depthwise Conv1d (k=4)` до Attention и SwiGLU с $O(1)$ кэшем — улучшают работу с опечатками и разрядами многозначных чисел.
- **Value Residual (ResFormer) + 3:1 RoPE/NoPE (SmolLM3):** исходные цифры условия из Prelude-слоя якорятся до последнего 20-го слоя.
- **5-этапный пайплайн Qwen:** Pretrain 900M (**Muon + AdamW + MTP t+2**, лучший `6.15 PPL`) → Dual-Mode SFT → On-Policy Distillation (RFT) → DPO (`100% PrefAcc`, Margin `+17.9`) → **Qwen GSPO (`3e-4 / 4e-4`)**.

---

## Живые примеры ответов RuLogic 1.4 LoopQwen (`L=3`, 20 слоёв)

```text
Вы: пачиму небо галубое?
RuLogic 1.4:
<think>
Причина голубого цвета неба — рэлеевское рассеяние солнечного света в атмосфере Земли.
Короткие синие волны рассеиваются сильнее длинных красных.
</think>
Солнечный свет кажется белым, но состоит из всех цветов радуги. Проходя через атмосферу,
молекулы воздуха сильнее всего рассеивают короткие синие и голубые волны во все стороны —
поэтому днём небо голубое. На закате свет проходит более длинный путь, синий успевает
рассеяться, и до нас доходят красные и оранжевые лучи.

Вы: Вычислите: 47 * 23
RuLogic 1.4:
<think>
Разложим 23 = 20 + 3 и умножим по частям:
1. 47 × 20 = 940.
2. 47 × 3 = 141.
3. Сложим: 940 + 141 = 1081.
</think>
Ответ: \boxed{1081}

Вы: Решите уравнение: 7x - 19 = 3x + 17
RuLogic 1.4:
<think>
1. Перенесём 3x влево: (7 - 3)x - 19 = 17, получаем 4x - 19 = 17.
2. Прибавим 19 к обеим частям: 4x = 17 + 19 = 36.
3. Разделим на 4: x = 36 / 4 = 9.
</think>
Ответ: \boxed{9}
```

---

## Лицензия

[MIT License](LICENSE)
