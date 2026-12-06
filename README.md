# Qwen4-35B-A3B-ja-kit

[日本語版 README はこちら (README.ja.md)](README.ja.md)

Open-source (**Apache-2.0**) toolkit to stabilize Japanese output and maximize reasoning/coding quality for **Qwen4-35B-A3B** (and compatible Qwen-family tokenizers), with first-class support for **Strata**, **llama.cpp**, **vLLM**, and any OpenAI-compatible inference server.

## Why This Exists

When running `Qwen/Qwen4-35B-A3B` in Japanese — especially inside coding agents (such as OpenCode) where most of the context is English source code, tool schemas, and shell output — stock inference exhibits recurring multilingual leakage:

- **Simplified Chinese & non-JIS Han leakage** (`这是`, `对于`, `啥`, `构`, `无`, `间`, `特征`, `最后`)
- **Chinese grammar calques & JIS-2 simplified variants** (`有的`, `好的`, `批量`, `并`, `档`, `它`, `日志`, `返回`)
- **Stray Cyrillic / Hangul tokens** (`автор`, `루프`, `허용`, `차단`, `리턴`)
- **Unnatural English prose code-switching** inside Japanese creative writing

This toolkit eliminates foreign-script leakage **without mutating `lm_head` weights** (important on Qwen4, where `hyper_connection_mixer` feeds `lm_head` directly without a final `RMSNorm`, making naive weight-zeroing risky) — while preserving **100% of English coding and `<think>` reasoning quality**.

> [!WARNING]
> **Minimum Recommended Quantization (`UD-Q4_K_S` or higher)**: When applying this toolkit (`CVEC` + `logit_bias`, especially together with Thinking mode and official `Loop.safetensors`), use **`UD-Q4_K_S` or higher** (e.g., `UD-Q4_K_S`, `UD-Q4_K_XL`, `Q8_0`). On lower-precision quantizations below `UD-Q4_K_S` (such as `UD-IQ4_XS`), quantization noise can interact with steering/bias and trigger **runaway `<think>` repetition loops** on long prompts (in our 50-run ablation, `UD-IQ4_XS` looped on `loop_passes=2` even under official model-card sampling, whereas `UD-Q4_K_S` achieved **30/30 (100%)** clean completions with zero loops). Always use official Qwen4-35B-A3B model-card Thinking sampling (`temperature=1.0, top_p=0.95, top_k=20, min_p=0.0`).

## Headline Findings (v0.2.5)

Across a **5-condition × 10-run (50-run)** real-world multi-file Python/ML/risk/ops code-audit benchmark (17K–41K prompt tokens, unlimited Thinking, official Qwen4 model-card sampling, blind line-by-line evaluation against ground-truth source code):

1. **`UD-Q4_K_S` + `CVEC` + `ja-strict` + Official `Loop.safetensors` (`loop_passes=2`) reached `95 / 100`** (`loop1=84`, `loop2=95`, **`+11 pts`**) with **10/10 clean completions**, **0 thinking loops**, and **0 foreign-script leaks** — outperforming both stock `no-ja` (`91/100`, 78 Simplified Chinese + 16 Hangul leaks) and `ja-tech -2.5` (`83/100`).
2. **Why `ja-strict` beats English soft-penalties (`ja-tech`) for coding/Thinking**: Logit-distribution analysis (`STRATA_LOGPOS` Top-64, 5,994 positions) showed `ja-tech (-2.5)` trims English probability mass by `-13.5%` on `code` and `-14.8%` on `agent`, adding subtle friction to English `<think>` reasoning. **`ja-strict`** clamps foreign-script leakage to **`0.000 / 1k tok`** while preserving **`100.0%`** of `code` and `agent` English distributions.
3. **Always use Qwen4-35B-A3B official model-card Thinking sampling** (`temperature=1.0, top_p=0.95, top_k=20, min_p=0.0, presence_penalty=0.0, repetition_penalty=1.0`). Cold sampling (`temperature=0.6` / `min_p=0.06`) can trigger runaway `<think>` repetition loops on long 20K–40K prompts.
4. **Quantization × Dual-Coda Loop synergy**: Official `Qwen4-35B-A3B-Loop.safetensors` (`strata_dual_coda_loop_v1`) delivers `+7` to `+11` pts on K-quants (`UD-Q4_K_S`, 100% completion), whereas aggressive `UD-IQ4_XS` amplifies quantization error across loop passes (`+1` / `-13` pts). `UD-Q4_K_XL + CVEC` further improves Japanese prose PPL to **`37.423`** (best of all 6 measured quant × CVEC pairs).

## Components

| Path | Description |
| --- | --- |
| `ban/generate_ban_list.py` | Zero-dependency Python CLI reading `vocab.json`, `tokenizer.json`, or a `.gguf` file directly to emit `logit_bias.json`, `logit_bias_pairs.json`, `ban_ids.txt`, and `audit_report.json`. Presets: **`ja-strict`** (recommended for coding/OpenCode/audits: 50,822 hard bans, 0 English penalty), **`ja-novel`** (recommended for long-form Japanese fiction: `-5.0` English prose soft bias), and **`ja-tech`** (legacy `-2.5` non-code English soft bias protecting 10,579 code tokens). |
| `cvec/qwen4_ja_project_gs.gguf` & `cvec/extract_and_build_cvec.py` | Gram-Schmidt orthogonalized `project`-mode control vector (314 KB, standard GGUF v3) built from self-authored Apache-2.0 contrastive prompts (`cvec/contrastive_ja_v1.json`) to improve Japanese fluency (`-0.311` novel PPL on `UD-Q4_K_XL`) while keeping `code` Top-1 agreement at `98.4–98.7%` (`KL ~0.004`). |
| `patches/strata/default_logit_bias_file.patch` | Minimal upstream-friendly patch for Strata (`serve/server.py` + `serve/server_parts/http_api.py`) adding `sampling.logit_bias_file` / `sampling.logit_bias` config defaults with O(1) per-request cache reuse and per-request override (`"logit_bias": {}`). |
| `patches/strata/loop_adapter_qwen4.patch` | Strata C++/CUDA `loop_adapter` port for Qwen4-35B-A3B (`--loop-adapter` trained checkpoints + experimental `--loop-training-free` 3-phase RMS-restoring $\beta$-anchor kernel + automatic `--lookup-max-t` clamp). *(Note: upstream Strata `v0.2.26+` includes native trained Loop support.)* |
| `benchmarks/prompts_v1.json` & `benchmarks/opencode_ja_eval.py` | 20-prompt automated evaluation harness across 4 suites (`A_browser_ja`, `B_opencode_agent`, `C_tech_retention`, `R_capability_regression`). |
| `configs/opencode_system_prompt_ja.md` | Tail-anchored Japanese language instruction designed for Qwen4's `3:1` GDN/QSA hybrid attention layout. |
| `configs/strata_sampling_example.json` | Sanitized Strata config snippet combining `Q8_0 PLE`, `CVEC L34..38`, official `Loop.safetensors`, `ja-strict`, and official model-card sampling. |

## Quick Start

```bash
git clone https://github.com/executionakata/Qwen4-35B-A3B-ja-kit.git
cd Qwen4-35B-A3B-ja-kit
```

### 1. Generate the Qwen4 Japanese `logit_bias` Table

Point `--source` at **either** your model's `vocab.json`, `tokenizer.json`, or GGUF shard 1 (Python standard library only, zero dependencies):

```bash
# Recommended for Coding / OpenCode / Code Audits (zero English <think> friction)
python ban/generate_ban_list.py \
  --source /path/to/Qwen4-35B-A3B-UD-Q4_K_S-00001-of-00002.gguf \
  --preset ja-strict \
  --out-dir ./ban_qwen4_ja_strict

# Recommended for Long-Form Creative Japanese / Novel Writing (-5.0 English soft bias)
python ban/generate_ban_list.py \
  --source /path/to/Qwen4-35B-A3B-UD-Q4_K_S-00001-of-00002.gguf \
  --preset ja-novel \
  --out-dir ./ban_qwen4_ja_novel
```

On `Qwen/Qwen4-35B-A3B` (`vocab_size=248,320`), the `ja-strict` base hard-bans **50,822 tokens** (`-100.0`) while strictly protecting:
- All JIS X 0208 (`cp932`) Japanese kanji, kana, full-width punctuation, and ASCII
- All single-byte fallback tokens and incomplete UTF-8 BPE prefix tokens (preventing multi-byte decode corruption)
- All special control tokens (`id >= 248044`, including `<|im_end|>`, `<think>`, tool tags)
- Valid Japanese words that share kanji with Chinese (`握手`, `依然`, `所以`, `非常`, `需要`, `可能`, `附近`, `皇后`, `特徴`, `最後`, `几帳面`, `並`, `破壊`, `高坏`, etc. — verified by unit tests)

Category breakdown (`50,822` hard bans on Qwen4-35B-A3B):
- `non_jis_han`: **24,610** (also catches JIS X 0213 L3–L4 simplified forms like `构`, `确`, `极`, `离` unless `--protect-jis2004` is passed)
- `jis2_simplified_variants`: **1,090** (archaic JIS-2 glyphs emitted almost exclusively as Simplified Chinese: `无`, `从`, `个`, `气`, `档`, `并`, `它`)
- `cyrillic`: **18,580**
- `hangul`: **6,807**
- `zh_exact_phrases`: **144** collision-free standalone Chinese phrases (`有的`, `好的`, `批量`, `不是`, `可以`, `但是`, `如果`, `例如`, `痛点`, `日志`, `返回`, `特征`, `最后`, `破坏`, etc.)
- `ja-novel` additionally applies `-5.0` soft bias to **105,074** English prose tokens.
- `ja-tech` additionally applies `-2.5` soft bias to **94,602** non-code English prose tokens while keeping **10,579** programming keywords/identifiers/acronyms at `0.0`.

### 2. Apply to Your Inference Server

#### Strata (Recommended for Qwen4-35B-A3B with Q8_0 PLE & Official Loop)

1. Apply the config-default `logit_bias_file` patch inside your Strata checkout:
   ```bash
   git -C /path/to/Strata apply /path/to/Qwen4-35B-A3B-ja-kit/patches/strata/default_logit_bias_file.patch
   ```
2. Pair your `UD-Q4_K_S` or `UD-Q4_K_XL` trunk with the official `Q8_0` PLE shard (`--ple-gguf Qwen4-35B-A3B-Q8_0-00002-of-00002.gguf`).
3. Add `cvec/qwen4_ja_project_gs.gguf` (`--control-vector-scaled ...:0.8 --control-vector-layer-range 34 38 --cvec-mode project --cvec-dir per-layer`) and the `sampling` block from `configs/strata_sampling_example.json`.
   - Leave `temperature` / `top_p` / `top_k` / `min_p` unset in `sampling` so Strata uses **Qwen4-35B-A3B's official model-card defaults** (Thinking: `1.0 / 0.95 / 20 / 0.0`; Non-Thinking: `0.7 / 0.8 / 20` with `presence_penalty=1.5`).
   - Send `"logit_bias": {}` on any API request to bypass the server default.

#### llama.cpp (`llama-server`) / vLLM / OpenAI-Compatible Clients

- **OpenAI API / vLLM**: pass `logit_bias.json` as `logit_bias` (or use `logit_bias_pairs.json` for `llama.cpp` `[token_id, false]` pairs).
- **Recommended Thinking sampling**: `temperature=1.0`, `top_p=0.95`, `top_k=20`, `min_p=0.0`, `presence_penalty=0.0`, `repetition_penalty=1.0`.
- **Recommended Non-Thinking sampling**: `temperature=0.7`, `top_p=0.8`, `top_k=20`, `min_p=0.0`, `presence_penalty=1.5`, `repetition_penalty=1.0`.

### 3. Run Benchmarks & Unit Tests

```bash
# Unit & Japanese-protection invariant tests
python -m unittest discover -s tests -v

# 20-prompt automated Japanese evaluation harness
python benchmarks/opencode_ja_eval.py \
  --base-url http://127.0.0.1:8080/v1 \
  --model qwen4-35b-a3b \
  --prompts benchmarks/prompts_v1.json \
  --out results_patched.json
```

## Measured Benchmark Results

### 1. Real-World Multi-File Code Audits (50 Runs: 5 Conditions × 5 Audits × `loop1`/`loop2`)

Evaluated on Strata `v0.2.26` (`engine 0.1.74` CUDA 13) + `Q8_0 PLE` + official `Qwen4-35B-A3B-Loop.safetensors`, official model-card Thinking sampling (`temp=1.0, top_p=0.95, top_k=20, min_p=0.0`), unlimited `max_tokens` and `reasoning_budget_tokens`, blind-scored out of 100 against ground-truth source code:

| Quantization | Japanese Stack | `loop_passes=1` | `loop_passes=2` (Official Loop) | Loop2 Delta | Clean Stops | Foreign Leaks (`non-JIS / JIS2 / Cyr / Hangul`) |
| --- | --- | ---: | ---: | ---: | :---: | --- |
| **`UD-Q4_K_S`** | **`ja-strict` + `CVEC`** | **`84 / 100`** | **`95 / 100`** | **`+11 pts`** | **10 / 10** | **`0 / 0 / 0 / 0`** |
| `UD-Q4_K_S` | None (`no-ja`) | `80 / 100` | `91 / 100` | `+11 pts` | 10 / 10 | L1: `43/1/0/10`, L2: `35/1/0/6` |
| `UD-Q4_K_S` | `ja-tech (-2.5)` + `CVEC` | `76 / 100` | `83 / 100` | `+7 pts` | 10 / 10 | `0 / 0 / 0 / 0` |
| `UD-IQ4_XS` | None (`no-ja`) | `80 / 100` | `81 / 100` | `+1 pt` | 10 / 10 | L1: `34/2/0/2`, L2: `23/1/2/5` |
| `UD-IQ4_XS` | `ja-tech (-2.5)` + `CVEC` | `81 / 100` | `68 / 100` | `-13 pts` | 9 / 10 *(1 loop)* | `0 / 0 / 0 / 0` |

### 2. Strata `quant_quality.py` 3×2 Matrix (5,994 Positions: `v1` 5 Segments + 1,000-Token Japanese Novel)

Measured with `Q8_0 PLE`, `kv=fp16`, `STRATA_ROUTE_TAIL_SKIP=0`, `STRATA_PREFILL_CPU_SHARE=0` (reference = `UD-Q4_K_XL no_ja`):

| Condition | Overall Top-1 | Overall mean KL | `code` Top-1 / KL | `ja_novel` PPL | `ja_novel` Foreign / 1k tok (`no_ban` → `ja-strict`) |
| --- | ---: | ---: | --- | ---: | --- |
| `UD-IQ4_XS` (`no_ja`) | `89.17%` | `0.09615` | `95.60%` / `0.0212` | `37.680` | `2.594` → **`0.000`** |
| `UD-IQ4_XS` (`ja_cvec`) | `88.14%` | `0.11199` | `95.50%` / `0.0261` | `37.512` (`-0.168`) | `2.228` → **`0.000`** |
| `UD-Q4_K_S` (`no_ja`) | `91.54%` | `0.06667` (`-30.7%`) | `96.80%` / `0.0142` | `37.978` | `2.524` → **`0.000`** |
| `UD-Q4_K_S` (`ja_cvec`) | `90.59%` | `0.08255` | `96.80%` / `0.0174` | `37.913` (`-0.065`) | `2.246` → **`0.000`** |
| `UD-Q4_K_XL` (`no_ja`) `[REF]` | `100.00%` | `0.00000` | `100.00%` / `0.0000` | `37.734` | `2.271` → **`0.000`** |
| **`UD-Q4_K_XL` (`ja_cvec`)** | **`95.58%`** | **`0.01770`** | **`98.70%` / `0.0042`** | **`37.423` (`-0.311`)** | **`1.990` → `0.000`** |

### 3. Long-Form Japanese Creative Writing (12,370-Token Context)

- Combining `CVEC` (`project` L34..38, `s=0.8`) + `--preset ja-novel` (`-5.0`) + official `Loop.safetensors` (`loop_passes=2`) + `reasoning_budget_tokens: 8192` eliminated all non-JIS Han and Chinese calques across 13,000+ generated Japanese characters and improved blind consistency/literary scores by **`+10` pts overall (`79` vs `69`; `+14` pts on the 12K consistency task)** over single-pass.

### Recommended Profiles by Workload

| Workload | Quantization | Control Vector | `logit_bias` Preset | Loop (`Loop.safetensors`) | Sampling |
| --- | --- | --- | --- | --- | --- |
| **Interactive Coding / OpenCode** | `UD-Q4_K_XL` or `UD-Q4_K_S` (+ `Q8_0 PLE`) | `cvec/qwen4_ja_project_gs.gguf:0.8` (L34..38) | **`ja-strict`** | `loop_passes=1` (default) | Official model-card |
| **Deep Code Audits / Architecture Review** | `UD-Q4_K_XL` or `UD-Q4_K_S` (+ `Q8_0 PLE`) | `cvec/qwen4_ja_project_gs.gguf:0.8` (L34..38) | **`ja-strict`** | **`loop_passes=2`** | Official model-card |
| **Long-Form Creative Japanese / Fiction** | `UD-Q4_K_XL` or `UD-Q4_K_S` (+ `Q8_0 PLE`) | `cvec/qwen4_ja_project_gs.gguf:0.8` (L34..38) | **`ja-novel` (`-5.0`)** | **`loop_passes=2`** | Official model-card (+ optional `reasoning_budget_tokens: 8192`) |

## License

Licensed under the [Apache License, Version 2.0](LICENSE).
