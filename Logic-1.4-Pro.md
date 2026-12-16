<div align="center">

# Logic 1.4 Pro (29.94M · UA + RU)

**Компактная украино-русская рассуждающая LLM на 29.94M физических параметров (20 эффективных слоёв), обученная с нуля на одной домашней RTX 5070**

*Українська (основна) + Русский · 1.94B токенов + Gold Annealing (`5.20 PPL`) · OPD + DPO + Balanced GSPO · Вшитая личность · 0% Программирования*

[![Hugging Face 1.4 Pro](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Logic--1.4--Pro-FFD21E?style=for-the-badge)](https://huggingface.co/mryouegor/Logic-1.4-Pro)
[![Live Web Chat](https://img.shields.io/badge/%F0%9F%92%AC%20Live%20Web%20Chat-92--5--76--71.sslip.io-10B981?style=for-the-badge)](https://92-5-76-71.sslip.io)
[![Parameters](https://img.shields.io/badge/Parameters-29.94M%20(20%20eff.%20layers)-1D4ED8?style=for-the-badge)](#архитектура-и-6-этапное-обучение)
[![LogicBench](https://img.shields.io/badge/LogicBench--UA%2BRU-64.9%25%20(%2B21.4%25%20vs%201.4)-7C3AED?style=for-the-badge)](#отдельный-бенчмарк-logicbench-uaru-n--240)
[![License](https://img.shields.io/badge/License-MIT-slate?style=for-the-badge)](LICENSE)

[🤗 Logic 1.4 Pro на HuggingFace](https://huggingface.co/mryouegor/Logic-1.4-Pro) ·
[💬 Живой веб-чат](https://92-5-76-71.sslip.io) ·
[📊 Бенчмарки математики и логики](#бенчмарки-математики-логики-и-науки) ·
[🧠 Отдельный LogicBench-UA+RU](#отдельный-бенчмарк-logicbench-uaru-n--240) ·
[🏗️ Архитектура и 6 этапов](#архитектура-и-6-этапное-обучение)

</div>

---

## О проекте

**Logic 1.4 Pro** — флагман линейки компактных рассуждающих нейросетей **Logic-30M**, обученный **полностью с нуля** на одной домашней **NVIDIA GeForce RTX 5070 (12 GB)** с фокусом на **украинский (основной)** и **русский** языки, математику, алгебру и дедуктивную логику (`0% кода`).

- **Меньше весов, выше потолок:** ровно **29,937,697** физических параметров (~59.9 МБ BF16, **~30 МБ в Q8 INT8**) при **20 эффективных слоях** (`1 Prelude + 6 Core × 3 цикла + 1 Coda`, `d_model=512`, `d_ff=1152`, `GQA 8Q/2KV`) — в **4.18× меньше**, чем `ruGPT2-125M` от Сбера.
- **Рекордный претрейн с Gold Annealing:** `1.94B` токенов (65% украинский + 35% свежий русский) + **Gold Annealing** (72% Wiki+Math в финальном cosine decay) → **`5.20 Val PPL`** (против `6.15 PPL` у Logic 1.4 и `7.53 PPL` у Logic 1.3!).
- **Абсолютный лидер в математике, логике и науке (без чисто языковых тестов):**
  - **`MERA / SimpleAr`:** **`52.5%`** *(новый рекорд: +22.5% над Logic 1.4, vs 0.0% у ruGPT2-125M!)*
  - **`MERA / RuWorldTree` (наука):** **`33.9%`** *(+6.1% над Logic 1.4 и ruGPT2-125M!)*
  - **Среднее по 4 открытым тестам математики/логики/науки:** **`28.9%`** — в **2.08× выше `ruGPT2-125M` (`13.9%`)** и на **+4.6% выше `Logic 1.4` (`24.3%`)**!
- **Разгром на отдельном бенчмарке `LogicBench-UA+RU` (N = 240):** **`64.9%`** против `43.5%` (Logic 1.4), `36.0%` (Logic 1.3) и `4.0%` (ruGPT2-125M) — **в 11.7× сильнее 1.4** на многошаговых задачах (3–4 шага) и **в 2.8× сильнее** на логических ловушках!
- **Вшитая личность (Stage 6 — финал):** даже **без system prompt** на вопрос «Хто ти / Яка ти модель / Кто ты / Какая ты модель» отвечает **`Я модель Logic-30M 1.4 Pro`**.

---

## 🤗 Линейка моделей Logic (HuggingFace и Live Demo)

| Модель | Параметры / Вес | Ключевое отличие | Ссылка |
|---|---|---|---|
| **Logic 1.4 Pro** *(NEW)* | **29.94M** (59.9 МБ BF16 · ~30 МБ Q8) | UA (основна) + RU · `5.20 PPL` · **SimpleAr 52.5%** · **LogicBench 64.9%** | [`mryouegor/Logic-1.4-Pro`](https://huggingface.co/mryouegor/Logic-1.4-Pro) |
| **Logic 1.4** | **29.94M** (59.9 МБ BF16 · ~30 МБ Q8) | 20 эфф. слоёв · d=512 · Gated Attn + Canon + GSPO · GSM8K-RU 11.2% | [`mryouegor/RuLogic-1.4`](https://huggingface.co/mryouegor/RuLogic-1.4) |
| **Logic 1.3** | 30.29M (57.8 МБ BF16 · ~30.3 МБ Q8) | 16 слоёв · d=384 · SimpleAr 40.8% · DPO 100% | [`mryouegor/RuLogic-1.3`](https://huggingface.co/mryouegor/RuLogic-1.3) |
| **Logic 1.2** | 30.29M (57.8 МБ BF16 · ~30.3 МБ Q8) | 16 слоёв · d=384 · Открытый бесплатный API | [`mryouegor/RuLogic-30M`](https://huggingface.co/mryouegor/RuLogic-30M) |
| **Онлайн Веб-Чат (1.4 Pro / 1.4 / 1.3 / 1.2)** | C AVX2 `Q8_0` движок на CPU | Бесплатный веб-чат + OpenAI-совместимый API | [92-5-76-71.sslip.io](https://92-5-76-71.sslip.io) |

---

## Бенчмарки математики, логики и науки

<p align="center">
  <img src="showcase/01_Logic_1_4_Pro_Math_Logic_Benchmarks.png" alt="Logic 1.4 Pro Math, Logic & Science Benchmarks" width="100%" />
</p>

100% честные локальные замеры **только по математике, логике и науке** (чисто языковые тесты вроде HellaSwag / BoolQ / RWSD / PARus убраны):

| Открытый бенчмарк | `ruGPT2-125M` *(125.2M)* | `Logic 1.2` *(30.29M)* | `Logic 1.3` *(30.29M)* | `Logic 1.4` *(29.94M)* | **`Logic 1.4 Pro`** *(29.94M)* |
|---|---:|---:|---:|---:|---:|
| **MERA / SimpleAr** *(арифметика)* | 0.0% | 1.7% | 40.8% | 30.0% | **52.5%** *(+22.5% vs 1.4!)* |
| **MERA / RuWorldTree** *(наука и факты)* | 27.8% | 26.1% | 26.1% | 27.8% | **33.9%** *(+6.1% vs 1.4 и 125M!)* |
| **MERA / MathLogicQA** *(матем. и логика)* | 24.0% | **29.0%** | 27.0% | 28.0% | 25.5% |
| **GSM8K-RU (test)** *(текстовые задачи)* | 3.8% | 3.8% | 2.5% | **11.2%** | 3.8% |
| **СРЕДНЕЕ (Математика, Логика, Наука)** | 13.9% | 15.2% | 24.1% | 24.3% | **28.9%** *(×2.08 vs 125M!)* |
| **Физические параметры** | 125.23M | 30.29M | 30.29M | 29.94M | **29.94M** *(в 4.2× меньше!)* |

---

## Отдельный бенчмарк `LogicBench-UA+RU` (N = 240)

<p align="center">
  <img src="showcase/02_Logic_1_4_Pro_LogicBench_UA_RU.png" alt="LogicBench-UA+RU Dedicated Math & Logic Benchmark" width="100%" />
</p>

Отдельный двуязычный бенчмарк из **240 невидимых задач** (`seed=9999` + официальный украинский `GSM8K-UK test` от `INSAIT-Institute/gsm8k_ukr`), честно прогнанный на 4 моделях лицом к лицу:

| Категория `LogicBench-UA+RU` | `ruGPT2-125M` *(125.2M)* | `Logic 1.3` *(30.29M)* | `Logic 1.4` *(29.94M)* | **`Logic 1.4 Pro`** *(29.94M)* |
|---|---:|---:|---:|---:|
| **Алгебра (двусторонние уравнения UA+RU, n=40)** | 0.0% | 82.5% | **100.0%** | **97.5%** |
| **Многошаговые задачи (3–4 шага UA+RU, n=40)** | 0.0% | 10.0% | 7.5% | **87.5%** *(×11.7 vs 1.4!)* |
| **Дедуктивная логика и ловушки (UA+RU, n=20)** | 20.0% | 30.0% | 25.0% | **70.0%** *(×2.8 vs 1.4!)* |
| **Украинская арифметика SimpleAr-UA (n=40)** | 0.0% | 57.5% | **85.0%** | 67.5% |
| **GSM8K-UK (официальный test, n=100)** | 0.0% | 0.0% | 0.0% | **2.0%** *(единственная >0%!)* |
| **СРЕДНЕЕ `LogicBench-UA+RU`** | 4.0% | 36.0% | 43.5% | **64.9%** *(+21.4% vs 1.4!)* |

---

## Архитектура и 6-этапное обучение

<p align="center">
  <img src="showcase/03_Logic_1_4_Pro_Training_and_Architecture.png" alt="Logic 1.4 Pro Gold Annealing & 6-Stage Pipeline" width="100%" />
</p>

- **Рекуррентная глубина (`1 Prelude + 6 Core × 3 цикла + 1 Coda = 20` эффективных слоёв)** из **8 физических блоков**, `d_model = 512`, `d_ff = 1152`, `GQA 8Q / 2KV` (`head_dim = 64`), **Gated Attention**, **Zero-Centered RMSNorm**, **Canon Layers (`Conv1d k=4`)**, **Value Residual**, **3:1 RoPE/NoPE**.
- **6-этапный пайплайн обучения Logic 1.4 Pro:**
  1. **CPT + Gold Annealing:** `1.94B` токенов (`65%` UA + `35%` свежий RU, `72%` Wiki+Math в финальном WSD decay) → **`5.20 Val PPL`**.
  2. **Bilingual Dual-Mode SFT (`100K` UA+RU, Muon + MTP):** **`0.8584 Val Loss`**.
  3. **OPD / STaR (`720 × 6` с SymPy-отбором):** **`67.5% Solved`** (`Pass@1 = 61.0%`).
  4. **Bilingual DPO + RPO (`17.9K` пар):** **`100.0% Val PrefAcc`** (`+14.97` margin).
  5. **Balanced GSPO 260 + Auto-Soup:** **`94.9% SimpleAr` · `90.5% UA` · `0% RL-налога`**.
  6. **Baked-In Identity Polish (финал):** вшитая личность **`Я модель Logic-30M 1.4 Pro`** даже при пустом system prompt.

---

## Живые примеры ответов Logic 1.4 Pro

```text
Ви (БЕЗ system prompt): Яка ти модель?
Logic 1.4 Pro:
<think>
Мене питають про мою назву та версію. Я модель Logic-30M 1.4 Pro.
</think>
Я модель Logic-30M 1.4 Pro! Мене навчили з нуля на 30 мільйонах параметрів
для української та російської мов, математики й дедуктивної логіки.

Ви: Розв'яжіть рівняння: 7x - 19 = 3x + 17
Logic 1.4 Pro:
<think>
1. Перенесемо 3x вліво: (7 - 3)x - 19 = 17, отримуємо 4x - 19 = 17.
2. Додамо 19 до обох частин: 4x = 17 + 19 = 36.
3. Поділимо на 4: x = 36 / 4 = 9.
</think>
Відповідь: \boxed{9}

Вы: Вычислите: 47 * 23
Logic 1.4 Pro:
<think>
Разложим 23 = 20 + 3 и умножим по частям:
1. 47 × 20 = 940.
2. 47 × 3 = 141.
3. Сложим: 940 + 141 = 1081.
</think>
Ответ: \boxed{1081}
```

---

## Лицензия

[MIT License](LICENSE)
