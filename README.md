# Qwen4-35B-A3B-ja-kit

[日本語版 README はこちら (README.ja.md)](README.ja.md) · **[Pre-built Artifacts on Hugging Face (`executionakata/Qwen4-35B-A3B-ja-kit`)](https://huggingface.co/executionakata/Qwen4-35B-A3B-ja-kit)**

Open-source (**Apache-2.0**) training-free toolkit to eliminate foreign-script leakage **and** English-prose code-switching while maximizing Japanese reasoning, coding, and creative writing quality for **Qwen4-35B-A3B** (and compatible Qwen-family tokenizers), with first-class support for **Strata**, **llama.cpp**, **Ollama**, **LM Studio**, **vLLM**, and any OpenAI-compatible server.

## Why This Exists

When running `Qwen/Qwen4-35B-A3B` in Japanese — especially inside coding agents (such as OpenCode) where most of the context is English source code, tool schemas, and shell output — stock inference exhibits recurring multilingual leakage:

- **Simplified Chinese & non-JIS Han leakage** (`这是`, `对于`, `啥`, `构`, `无`, `间`, `特征`, `最后`)
- **Chinese grammar calques & JIS-2 simplified variants** (`有的`, `好的`, `批量`, `并`, `档`, `它`, `日志`, `返回`, `破坏`)
- **Stray Cyrillic / Hangul tokens** (`автор`, `루프`, `허용`, `차단`, `리턴`)
- **Unnatural English prose code-switching** inside Japanese answers & creative writing (including English rebound slips after blocking Chinese)

### Three Training-Free Suppression Paths (v0.4.0)

1. **Conditional `output.weight` Editing ($\Delta W_{\text{out}} = b_{\text{en}} \, a_{\text{ja}}^T$) (`head/build_conditional_head.py`) — *NEW in v0.4.0 (Recommended)***:
   - Uses a 5-fold cross-validated 2048-d Ridge probe (`head/probe_ja_v1.bin`, 8 KB) over Qwen4's exact `gr_read(R)` lm-head input (**OOF AUROC `0.99736`**, Japanese final answer vs English `<think>` **AUROC `0.99915`**; mean activation `+1.000` on Japanese answers vs `+0.010` on `<think>` and `-0.018` on code).
   - **Strata (`--native-head-gguf`, 417 MB `output-head-ja-cond-a20-q6_k.gguf`)**: Combines **50,822 hard-zeroed `ja-strict` rows** + **100,624 conditionally damped English-prose rows** (`α_lower=2.0, α_title=0.8`, strictly protecting `11,870` code/tech tokens) + **96,874 bit-identical Japanese/code/acronym/special rows**. **Zero runtime overhead, zero Strata source patches required**, shared identically across Unsloth `UD-IQ4_XS` / `UD-Q4_K_S` / `UD-Q4_K_XL` (verified identical source `output.weight` SHA-256 `3aca187e...`).
   - **`llama.cpp` (`--lora`, `0.96 MiB` `qwen4-ja-cond-lora.gguf`)**: Rank-2 F16 LoRA applying conditional foreign-script (`-6.0`) and English-prose (`-2.0/-0.8`) suppression ONLY during Japanese output — leaving English `<think>`, code, AND explicit Chinese/Korean prompts fluent!
2. **Pure Exact `output.weight` Row-Zeroing (`head/patch_lm_head_ja.py`)**:
   - Strictly zeroes (`0x00` → exact `logit = 0.0`) ONLY the 50,822 `ja-strict` rows (or 25,435 `ja-zh-only` Chinese-only rows keeping Hangul/Cyrillic), leaving all unbanned logits **100% bit-identical (`max |Δz| = 0.0`)**. Works on Strata (`--extract-head-gguf`) and `llama.cpp`/Ollama/LM Studio (`--out` / `--in-place`).
3. **Runtime `logit_bias` (`ban/generate_ban_list.py`) + Gram-Schmidt Control Vector (`cvec/qwen4_ja_project_gs.gguf`)**:
   - Ideal for strongest English prose suppression in pure Japanese fiction (`ja-novel -5.0`) or per-request toggleability (`"logit_bias": {}`).

> [!WARNING]
> **Minimum Recommended Quantization (`UD-Q4_K_S` or higher for Full Stack)**: When applying the full steering stack (`CVEC` + Thinking mode + official `Loop.safetensors`), use **`UD-Q4_K_S` or higher** (`UD-Q4_K_S`, `UD-Q4_K_XL`, `Q8_0`). Below `UD-Q4_K_S` (`UD-IQ4_XS`), quantization noise can interact with `CVEC`/`Loop2` and trigger `<think>` repetition loops on long prompts (in our 50-run ablation, `UD-Q4_K_S` achieved **30/30 (100%)** clean stops with zero loops). *(Using `head_zero` alone without `CVEC`/`Loop2` leaves unbanned logits bit-identical with `max |Δz| = 0.0`.)* Always use official Qwen4-35B-A3B model-card Thinking sampling (`temperature=1.0, top_p=0.95, top_k=20, min_p=0.0`).

> [!CAUTION]
> **Sampler Requirement for Zeroed `output.weight` Heads**: Exact zeroing sets banned logits to `z = 0.0`. Across 24 full-vocabulary float32 dumps (`6` segments × `4` lengths), we measured `min(z_(20)) = +7.33` and `min(z_(64)) = +5.85`, so **any `top_k <= 64` (including official `top_k=20`) gives exact `0.000000%` banned probability** (Strata internally caps sampled candidates at `top_k <= 64`). On `llama.cpp` / Ollama / LM Studio, **do NOT disable both `top_k=0` and `min_p=0.0` simultaneously** (worst-case residual softmax mass across 50,822 zero rows: `9.12%`). Always keep **`top_k=20`** or `min_p >= 0.01` enabled.

## Headline Findings (v0.4.0)

1. **Public Standardized Japanese Benchmarks (`UD-Q4_K_XL` + `Q8_0 PLE`, NO Runtime `logit_bias`)**:
   - **JGLUE `JCommonsenseQA v1.1` (200 questions, 0-shot greedy)**: Stock `94.00% (188/200)` → `v0.3.0 head_zero` **`94.50% (189/200)`** → **`v0.4.0 cond_a20 + CVEC` `94.50% (189/200)`** (zero accuracy regression!).
   - **`ELYZA-tasks-100` (25 tasks, official Thinking `T=1.0, top_p=0.95, top_k=20`, paired seeds)**:
     - Foreign-script leaks: Stock **`25/25 tasks (1,362 chars; 7/25 in final answers)`** → **`v0.4.0` `0/25 tasks (0 chars)`** across 25,332 tokens!
     - English-prose rebound eliminated: `v0.3.0 head_zero` had `5/24` JA-only tasks (`7` stray lowercase EN words) → **`v0.4.0 cond_a20 + CVEC`** cut this to **`1/24` (`1` legitimate word `"watch"` in a smartwatch ad — `0` unnatural slips!)**.
2. **`quant_quality.py` (5,994 Positions on `UD-Q4_K_XL`, NO Runtime `logit_bias`)**:
   - **`v0.4.0 cond_a20` (no CVEC)**: **`code` Top-1 `99.20%` (`KL 0.00099`)**, **`english` PPL `5.534` (better than stock `5.538`!)**, **`agent` Top-1 `99.50%` (`KL 0.00067`)**, **`ja_novel` PPL `37.734` → `36.186` (`-4.10%`)**, `ja_novel` EN/1k **`2.54` → `1.11` (`-56.3%`)**, banned in Top-64 **`0 / 5,994`**.
   - **`v0.4.0 cond_a20 + CVEC`**: **`ja_novel` PPL `35.908` (`-1.826`, `-4.84%` all-time best!)**, banned in Top-64 **`0 / 5,994`**.
3. **Real-world 50-run multi-file code audit ablation (`17K–41K` prompt tokens, blind line-by-line evaluation)**:
   - **`UD-Q4_K_S` + `CVEC` + `ja-strict` + Official `Loop.safetensors` (`loop_passes=2`) reached `95 / 100`** (`loop1=84`, `loop2=95`, **`+11 pts`**) with **10/10 clean stops**, **0 thinking loops**, and **0 foreign leaks** — beating stock `no-ja` (`91/100`, 94 leaks) and `ja-tech -2.5` (`83/100`).

## Components

| Path | Description |
| --- | --- |
| `head/build_conditional_head.py` | **NEW (v0.4.0)**: Pure-NumPy Q6_K quantizer/dequantizer + conditional `lm_head` builder ($\Delta W_{\text{out}} = b_{\text{en}} a_{\text{ja}}^T$). Generates 417 MB Strata `--native-head-gguf` (`--extract-cond-head-gguf`) AND `0.96 MiB` `llama.cpp` Rank-2 LoRA (`--export-lora-gguf`). |
| `head/probe_ja_v1.bin` & `head/calibration_ja_cond_v1.json` | **NEW (v0.4.0)**: 8 KB calibrated 2048-d Ridge probe (OOF AUROC `0.99915` JA vs `<think>`) and self-authored Apache-2.0 calibration corpus. |
| `head/patch_lm_head_ja.py` | Zero-dependency Python CLI strictly zeroing banned rows (`ja-strict` 50,822 / `ja-zh-only` 25,435 / `--keep-cyrillic` / `--keep-hangul`) for Strata `--native-head-gguf`, `llama.cpp`/Ollama/LM Studio (`--out` / `--in-place`), and `--verify-only`. |
| `ban/generate_ban_list.py` | Zero-dependency CLI generating `logit_bias.json`, `logit_bias_pairs.json`, `ban_ids.txt`, and `audit_report.json` (`ja-strict`, `ja-zh-only`, `ja-novel`, `ja-tech`). |
| `cvec/qwen4_ja_project_gs.gguf` & `cvec/extract_and_build_cvec.py` | Gram-Schmidt orthogonalized Control Vector (314 KB, standard GGUF v3 for Strata & `llama.cpp`). |
| `configs/strata_native_head_example.json` | Zero-patch Strata config snippet using `--native-head-gguf` + `Q8_0 PLE` + `CVEC` + official `Loop.safetensors`. |
| `configs/strata_sampling_example.json` | Strata config snippet for runtime `logit_bias_file` (`ja-strict` / `ja-novel`). |
| `patches/strata/default_logit_bias_file.patch` | Optional Strata patch adding `sampling.logit_bias_file` config defaults. |
| `benchmarks/prompts_v1.json` & `benchmarks/opencode_ja_eval.py` | 20-prompt automated evaluation harness across 4 suites. |

## Quick Start

```bash
git clone https://github.com/executionakata/Qwen4-35B-A3B-ja-kit.git
cd Qwen4-35B-A3B-ja-kit
```

### Option A (Recommended, Zero Overhead): Conditional Japanese `lm_head` (v0.4.0)

#### 1. Strata — Use the 417 MB Conditional Head (No Strata Patch Needed!)

Download pre-built `strata/output-head-ja-cond-a20-q6_k.gguf` from **[Hugging Face](https://huggingface.co/executionakata/Qwen4-35B-A3B-ja-kit)**, or build locally in ~15 seconds (requires only `numpy`):

```bash
python head/build_conditional_head.py \
  --gguf /path/to/qwen4-35b-a3b-ud-q4_k_xl-trunk40.gguf \
  --probe head/probe_ja_v1.bin \
  --alpha-lower 2.0 --alpha-title 0.8 \
  --extract-cond-head-gguf ./output-head-ja-cond-a20-q6_k.gguf \
  --export-lora-gguf ./qwen4-ja-cond-lora.gguf
```

Pass `--native-head-gguf /path/to/output-head-ja-cond-a20-q6_k.gguf` **after** `--native` in your Strata config (see `configs/strata_native_head_example.json`), paired with `cvec/qwen4_ja_project_gs.gguf:0.8` (`L34..38`, `project`, `per-layer`) and `Q8_0` PLE.

#### 2. llama.cpp (`llama-server`) — Drop-In `0.96 MiB` Conditional LoRA (or Direct GGUF Patch)

```bash
# Option 2a: Drop-in 0.96 MiB Rank-2 LoRA (works on ANY Qwen4 GGUF quant, keeps ZH/KO usable!)
llama-server \
  -m /path/to/Qwen4-35B-A3B-UD-Q4_K_S-00001-of-00002.gguf \
  --lora /path/to/qwen4-ja-cond-lora.gguf \
  --control-vector-scaled cvec/qwen4_ja_project_gs.gguf 0.8 \
  --control-vector-layer-range 34 38 \
  --temp 1.0 --top-p 0.95 --top-k 20 --min-p 0.0

# Option 2b: Direct GGUF row-zeroing (also works in Ollama / LM Studio, zero dependencies)
python head/patch_lm_head_ja.py \
  --gguf /path/to/Qwen4-35B-A3B-UD-Q4_K_S-00001-of-00002.gguf \
  --preset ja-strict \
  --out /path/to/Qwen4-35B-A3B-UD-Q4_K_S-ja-strict-00001-of-00002.gguf
# (Use --preset ja-zh-only for 25,435 Chinese-only rows keeping Hangul & Cyrillic, or --keep-hangul / --keep-cyrillic.)
```

### Option B: Runtime `logit_bias` Generation (for `ja-novel -5.0` or vLLM)

```bash
python ban/generate_ban_list.py \
  --source /path/to/Qwen4-35B-A3B-UD-Q4_K_S-00001-of-00002.gguf \
  --preset ja-strict \
  --out-dir ./ban_qwen4_ja_strict

python ban/generate_ban_list.py \
  --source /path/to/Qwen4-35B-A3B-UD-Q4_K_S-00001-of-00002.gguf \
  --preset ja-novel \
  --out-dir ./ban_qwen4_ja_novel
```

### Run Unit Tests

```bash
python -m unittest discover -s tests -v   # 13/13 PASS
```

## Measured Benchmark Results

### 1. Public Standardized Japanese Benchmarks (`UD-Q4_K_XL` + `Q8_0 PLE`, NO Runtime `logit_bias`)

| Condition | JGLUE `JCommonsenseQA v1.1` (200, greedy) | `ELYZA-tasks-100` (25) Foreign Tasks (All / Ans) | `ELYZA-25` Foreign Chars (All / Ans) | `ELYZA-25` EN Lower Slips (JA-only 24 Tasks) | Speed |
| --- | ---: | :---: | :---: | :---: | ---: |
| Stock (`no_ja`) | `188 / 200` (`94.00%`) | `25 / 25` / `7 / 25` | `1,362` / `13` | `1 / 24` (`1` word) | `76.5 tok/s` |
| `v0.3.0 head_zero` | **`189 / 200` (`94.50%`)** | **`0 / 25` / `0 / 25`** | **`0` / `0`** | `5 / 24` (`7` words) | **`79.4 tok/s`** |
| **`v0.4.0 cond_a20 + CVEC`** | **`189 / 200` (`94.50%`)** | **`0 / 25` / `0 / 25`** | **`0` / `0`** | **`1 / 24` (`1` word: `"watch"` in smartwatch ad)** | `72.7 tok/s` |

### 2. `quant_quality.py` 5,994-Position Matrix (`UD-Q4_K_XL`, `kv=fp16`, NO Runtime `logit_bias`)

| Condition | `code` Top-1 / KL | `english` Top-1 / KL / PPL | `agent` Top-1 / KL | `ja_novel` PPL | Banned in Top-64 | `ja_novel` EN/1k (`T=1, k=20`) |
| --- | --- | --- | --- | ---: | :---: | ---: |
| `UD-Q4_K_XL` (`no_ja`) `[REF]` | `100.00%` / `0.00000` | `100.00%` / `0.00000` / `5.538` | `100.00%` / `0.00000` | `37.734` | `1,344` | `2.54` |
| `v0.3.0 head_zero` | `100.00%` / `0.00000` | `100.00%` / `0.00000` / `5.538` | `100.00%` / `0.00021` | `37.294` (`-0.440`) | **`0`** | `2.58` |
| `v0.3.0 head_zero + CVEC` | `98.70%` / `0.00419` | `91.89%` / `0.02788` / `5.866` | `94.39%` / `0.05020` | `37.006` (`-0.728`) | **`0`** | `2.65` |
| **`v0.4.0 cond_a20`** | **`99.20%` / `0.00099`** | **`97.80%` / `0.00150` / `5.534`** | **`99.50%` / `0.00067`** | **`36.186` (`-4.10%`)** | **`0`** | **`1.11` (`-56.3%`)** |
| **`v0.4.0 cond_a20 + CVEC`** | `98.40%` / `0.00470` | `92.19%` / `0.03027` / `5.882` | `94.49%` / `0.05115` | **`35.908` (`-4.84%`)** | **`0`** | **`1.17` (`-53.9%`)** |

### 3. Real-World Multi-File Code Audits (50 Runs: 5 Conditions × 5 Audits × `loop1`/`loop2`)

| Quantization | Japanese Stack | `loop_passes=1` | `loop_passes=2` (Official Loop) | Loop2 Delta | Clean Stops | Foreign Leaks (`non-JIS / JIS2 / Cyr / Hangul`) |
| --- | --- | ---: | ---: | ---: | :---: | --- |
| **`UD-Q4_K_S`** | **`ja-strict` + `CVEC`** | **`84 / 100`** | **`95 / 100`** | **`+11 pts`** | **10 / 10** | **`0 / 0 / 0 / 0`** |
| `UD-Q4_K_S` | None (`no-ja`) | `80 / 100` | `91 / 100` | `+11 pts` | 10 / 10 | L1: `43/1/0/10`, L2: `35/1/0/6` |
| `UD-Q4_K_S` | `ja-tech (-2.5)` + `CVEC` | `76 / 100` | `83 / 100` | `+7 pts` | 10 / 10 | `0 / 0 / 0 / 0` |
| `UD-IQ4_XS` | None (`no-ja`) | `80 / 100` | `81 / 100` | `+1 pt` | 10 / 10 | L1: `34/2/0/2`, L2: `23/1/2/5` |
| `UD-IQ4_XS` | `ja-tech (-2.5)` + `CVEC` | `81 / 100` | `68 / 100` | `-13 pts` | 9 / 10 *(1 loop)* | `0 / 0 / 0 / 0` |

## License

Licensed under the [Apache License, Version 2.0](LICENSE).
