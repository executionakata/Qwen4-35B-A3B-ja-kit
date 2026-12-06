# Qwen4-35B-A3B-ja-kit

[日本語版 README はこちら (README.ja.md)](README.ja.md) · **[Pre-built Artifacts on Hugging Face (`executionakata/Qwen4-35B-A3B-ja-kit`)](https://huggingface.co/executionakata/Qwen4-35B-A3B-ja-kit)**

Open-source (**Apache-2.0**) toolkit to eliminate foreign-script leakage and maximize Japanese reasoning, coding, and creative writing quality for **Qwen4-35B-A3B** (and compatible Qwen-family tokenizers), with first-class support for **Strata**, **llama.cpp**, **Ollama**, **LM Studio**, **vLLM**, and any OpenAI-compatible server.

## Why This Exists

When running `Qwen/Qwen4-35B-A3B` in Japanese — especially inside coding agents (such as OpenCode) where most of the context is English source code, tool schemas, and shell output — stock inference exhibits recurring multilingual leakage:

- **Simplified Chinese & non-JIS Han leakage** (`这是`, `对于`, `啥`, `构`, `无`, `间`, `特征`, `最后`)
- **Chinese grammar calques & JIS-2 simplified variants** (`有的`, `好的`, `批量`, `并`, `档`, `它`, `日志`, `返回`, `破坏`)
- **Stray Cyrillic / Hangul tokens** (`автор`, `루프`, `허용`, `차단`, `리턴`)
- **Unnatural English prose code-switching** inside Japanese creative writing

### Two Complementary Suppression Paths (New in v0.3.0!)

1. **Zero-Overhead Exact `output.weight` Row-Zeroing (`head/patch_lm_head_ja.py`) — *NEW in v0.3.0***:
   - Strictly zeroes (`0x00` bytes → exact weight `0.0` → exact logit `0.0`) ONLY the **50,822** `ja-strict` banned rows of `output.weight`, leaving all **197,498** unbanned rows bit-identical (`max |Δz| = 0.0`).
   - **Strata (`--native-head-gguf`)**: Extracts a compact **417 MB standalone head GGUF** (`output-head-ja-strict-q6_k.gguf`) in ~4 seconds — **zero Strata source patches required**, survives Strata upgrades, and works identically across Unsloth `UD-IQ4_XS` / `UD-Q4_K_S` / `UD-Q4_K_XL` (verified identical source `output.weight` SHA-256 `3aca187e...`).
   - **llama.cpp / Ollama / LM Studio**: Directly patches any Qwen4 GGUF (`Q6_K`, `Q8_0`, `Q5_K`, `Q4_K`, `F16`, `BF16`, `F32`, `IQ4_XS`, `IQ4_NL`, `MXFP4`) in streaming mode (`--out` or `--in-place`).
2. **Runtime `logit_bias` (`ban/generate_ban_list.py`) + Gram-Schmidt Control Vector (`cvec/qwen4_ja_project_gs.gguf`)**:
   - Required when you also want **soft penalties** (such as `ja-novel` `-5.0` English prose suppression for Japanese fiction) or per-request toggleability (`"logit_bias": {}`) without modifying any GGUF weights.

> [!WARNING]
> **Minimum Recommended Quantization (`UD-Q4_K_S` or higher for Full Stack)**: When applying the full steering stack (`CVEC` + `ja-strict` / zeroed head + Thinking mode + official `Loop.safetensors`), use **`UD-Q4_K_S` or higher** (e.g., `UD-Q4_K_S`, `UD-Q4_K_XL`, `Q8_0`). On lower-precision quantizations below `UD-Q4_K_S` (such as `UD-IQ4_XS`), quantization noise can interact with `CVEC` / `Loop2` and trigger **runaway `<think>` repetition loops** on long prompts (in our 50-run ablation, `UD-IQ4_XS` looped on `loop_passes=2`, whereas `UD-Q4_K_S` achieved **30/30 (100%)** clean completions with zero loops). *(If you are on 24 GB VRAM using `UD-IQ4_XS` without `CVEC`/`Loop2`, applying `head_zero` **alone** leaves every unbanned logit bit-identical with `max |Δz| = 0.0`.)* Always use official Qwen4-35B-A3B model-card Thinking sampling (`temperature=1.0, top_p=0.95, top_k=20, min_p=0.0`).

> [!CAUTION]
> **Sampler Requirement for Zeroed `output.weight` Heads**: Exact zeroing sets banned logits to `z = 0.0` (never positive, zero sign-flip risk). Across 24 full-vocabulary float32 dumps (`code` / `docs` / `english` / `multilingual` / `agent` / `ja_novel`), we measured `min(z_(20)) = +7.33` and `min(z_(64)) = +5.85`, so **any `top_k <= 64` (including official `top_k=20`) gives exact `0.000000%` banned probability** (Strata always caps sampled candidates at `top_k <= 64`). However, on `llama.cpp` / Ollama / LM Studio, **do NOT set both `top_k=0` and `min_p=0.0`** — with both disabled, 50,822 rows at `z = 0.0` can accumulate up to `9.12%` residual softmax mass at low-confidence tokens (`mean 0.50%`). Always keep **`top_k=20` (official default)** or `min_p >= 0.01` enabled.

## Headline Findings (v0.3.0)

1. **Zeroed `output.weight` (50,822 rows) is mathematically exact and lossless (`quant_quality.py`, 5,994 positions on `UD-Q4_K_XL`)**:
   - **Bit-identical unbanned logits**: `max |z_head[banned]| = 0.0` across 1,219,728 checked entries; `max |z_head[unbanned] - z_ref[unbanned]| = 0.0` across 4,739,952 checked entries.
   - **`100.00%` Top-1 agreement across all 5,994 positions** (`head_zero` vs `no_ja`, and `head_zero_cvec` vs `ja_cvec`), **`0.00000` KL on `code`/`docs`**, and **`0 / 5,994`** banned tokens in Top-1, Top-20, AND Top-64!
   - **New all-time best Japanese novel PPL**: `UD-Q4_K_XL` `ja_novel` PPL improved from `37.734` (`no_ja`) → `37.294` (`head_zero`, `-0.440`) → **`37.006`** (`head_zero + CVEC`, **`-0.728`**), with **`0.000` foreign tokens / 1k** and **zero runtime `logit_bias` overhead**.
2. **Real-world 50-run multi-file code audit ablation (`17K–41K` prompt tokens, blind line-by-line evaluation)**:
   - **`UD-Q4_K_S` + `CVEC` + `ja-strict` + Official `Loop.safetensors` (`loop_passes=2`) reached `95 / 100`** (`loop1=84`, `loop2=95`, **`+11 pts`**) with **10/10 clean completions**, **0 thinking loops**, and **0 foreign-script leaks** — outperforming both stock `no-ja` (`91/100`, 78 Simplified Chinese + 16 Hangul leaks) and `ja-tech -2.5` (`83/100`).
3. **Why `ja-strict` beats English soft-penalties (`ja-tech`) for coding/Thinking**:
   - `STRATA_LOGPOS` (5,994 positions) showed `ja-tech (-2.5)` trims English probability mass by `-13.5%` on `code` and `-14.8%` on `agent`. **`ja-strict`** clamps foreign-script leakage to **`0.000 / 1k tok`** while preserving **`100.0%`** of `code` and `agent` English distributions.
4. **Always use Qwen4-35B-A3B official model-card Thinking sampling** (`temperature=1.0, top_p=0.95, top_k=20, min_p=0.0, presence_penalty=0.0, repetition_penalty=1.0`). Cold sampling (`temperature=0.6` / `min_p=0.06`) can trigger runaway `<think>` repetition loops on long 20K–40K prompts.

## Components

| Path | Description |
| --- | --- |
| `head/patch_lm_head_ja.py` | **NEW (v0.3.0)**: Zero-dependency Python CLI that strictly zeroes (`0x00`) the 50,822 `ja-strict` rows of `output.weight`. Mode A (`--extract-head-gguf`) creates a 417 MB standalone head GGUF for Strata `--native-head-gguf` (no Strata patch needed); Mode B (`--out` / `--in-place`) patches full GGUFs for `llama.cpp`/Ollama/LM Studio; Mode C (`--verify-only`) audits patched files. |
| `ban/generate_ban_list.py` | Zero-dependency Python CLI reading `vocab.json`, `tokenizer.json`, or a `.gguf` file directly to emit `logit_bias.json`, `logit_bias_pairs.json`, `ban_ids.txt`, and `audit_report.json`. Presets: **`ja-strict`** (50,822 hard bans, 0 English penalty), **`ja-novel`** (`-5.0` English prose soft bias for Japanese fiction), and **`ja-tech`** (legacy `-2.5` non-code English soft bias). |
| `cvec/qwen4_ja_project_gs.gguf` & `cvec/extract_and_build_cvec.py` | Gram-Schmidt orthogonalized `project`-mode control vector (314 KB, standard GGUF v3) built from self-authored Apache-2.0 contrastive prompts (`cvec/contrastive_ja_v1.json`) to improve Japanese fluency (`-0.728` combined novel PPL on `UD-Q4_K_XL`) while keeping `code` Top-1 agreement at `98.7%` (`KL 0.0042`). |
| `configs/strata_native_head_example.json` | **NEW (v0.3.0)**: Zero-patch Strata config snippet using `--native-head-gguf` + `Q8_0 PLE` + `CVEC` + official `Loop.safetensors`. |
| `configs/strata_sampling_example.json` | Strata config snippet using `patches/strata/default_logit_bias_file.patch` (ideal when switching between `ja-strict` and `ja-novel` via `logit_bias_file`). |
| `patches/strata/default_logit_bias_file.patch` | Optional upstream-friendly patch for Strata (`serve/server.py` + `serve/server_parts/http_api.py`) adding `sampling.logit_bias_file` / `sampling.logit_bias` config defaults with O(1) cache reuse. |
| `patches/strata/loop_adapter_qwen4.patch` | Strata C++/CUDA `loop_adapter` port for Qwen4-35B-A3B. *(Upstream Strata `v0.2.26+` includes native trained Loop support.)* |
| `benchmarks/prompts_v1.json` & `benchmarks/opencode_ja_eval.py` | 20-prompt automated evaluation harness across 4 suites (`A_browser_ja`, `B_opencode_agent`, `C_tech_retention`, `R_capability_regression`). |
| `configs/opencode_system_prompt_ja.md` | Tail-anchored Japanese language instruction designed for Qwen4's `3:1` GDN/QSA hybrid attention layout. |

## Quick Start

```bash
git clone https://github.com/executionakata/Qwen4-35B-A3B-ja-kit.git
cd Qwen4-35B-A3B-ja-kit
```

### Option A (Recommended, Zero Overhead): Exact `output.weight` Row-Zeroing

#### 1. Strata — Use the 417 MB Standalone Head (No Strata Patch Needed!)

Download pre-built [`strata/output-head-ja-strict-q6_k.gguf`](https://huggingface.co/executionakata/Qwen4-35B-A3B-ja-kit) directly from Hugging Face, **or** generate it locally in ~4 seconds with zero external dependencies. The resulting `output-head-ja-strict-q6_k.gguf` works identically across Unsloth `UD-IQ4_XS`, `UD-Q4_K_S`, and `UD-Q4_K_XL`:

```bash
python head/patch_lm_head_ja.py \
  --gguf /path/to/qwen4-35b-a3b-ud-q4_k_xl-trunk40.gguf \
  --preset ja-strict \
  --extract-head-gguf ./output-head-ja-strict-q6_k.gguf

# Need to keep Korean (Hangul) and Russian (Cyrillic) usable? Use --preset ja-zh-only (25,435 Chinese-only rows)
# or add --keep-hangul / --keep-cyrillic to any preset!
python head/patch_lm_head_ja.py \
  --gguf /path/to/qwen4-35b-a3b-ud-q4_k_xl-trunk40.gguf \
  --preset ja-zh-only \
  --extract-head-gguf ./output-head-ja-zh-only-q6_k.gguf

# Optional integrity verification (confirms 50,822/50,822 banned rows are exact 0x00)
python head/patch_lm_head_ja.py \
  --gguf ./output-head-ja-strict-q6_k.gguf \
  --vocab-source /path/to/qwen4-35b-a3b-ud-q4_k_xl-trunk40.gguf \
  --preset ja-strict \
  --verify-only
```

Then add `--native-head-gguf /path/to/output-head-ja-strict-q6_k.gguf` **after** `--native` in your Strata run config (see `configs/strata_native_head_example.json`), paired with `cvec/qwen4_ja_project_gs.gguf:0.8` (`L34..38`, `project`, `per-layer`) and `Q8_0` PLE.

#### 2. llama.cpp (`llama-server`) / Ollama / LM Studio — Direct GGUF Patch + Standard Control Vector

```bash
# 1. Stream-copy to a new patched GGUF (recommended: keeps original untouched, preserves all other bytes bit-identically)
python head/patch_lm_head_ja.py \
  --gguf /path/to/Qwen4-35B-A3B-UD-Q4_K_S-00001-of-00002.gguf \
  --preset ja-strict \
  --out /path/to/Qwen4-35B-A3B-UD-Q4_K_S-ja-strict-00001-of-00002.gguf

# (Optional: use --preset ja-zh-only to block only 25,435 Chinese tokens while keeping Korean/Cyrillic,
#  or --in-place --yes-in-place to edit in place without extra disk space.)

# 2. Run in llama.cpp with official Thinking sampling + optional standard GGUF Control Vector:
llama-server \
  -m /path/to/Qwen4-35B-A3B-UD-Q4_K_S-ja-strict-00001-of-00002.gguf \
  --control-vector-scaled cvec/qwen4_ja_project_gs.gguf 0.8 \
  --control-vector-layer-range 34 38 \
  --temp 1.0 --top-p 0.95 --top-k 20 --min-p 0.0
```

*(Note: For split GGUF sets, `output.weight` resides in shard 1 — e.g. `00001-of-00002.gguf`. In Ollama / LM Studio, load the patched shard 1 alongside the original shard 2 and ensure `top_k=20` or `min_p >= 0.01` is enabled. Note that `llama.cpp` applies control vectors in `add` mode by default; try scale `0.5–0.8` or start without `--control-vector-scaled` first to compare against baseline.)*

### Option B: Runtime `logit_bias` Generation (Required for `ja-novel` Soft English Bias)

```bash
# Coding / OpenCode / Code Audits (50,822 hard bans, zero English <think> friction)
python ban/generate_ban_list.py \
  --source /path/to/Qwen4-35B-A3B-UD-Q4_K_S-00001-of-00002.gguf \
  --preset ja-strict \
  --out-dir ./ban_qwen4_ja_strict

# Long-Form Creative Japanese / Novel Writing (ja-strict + -5.0 English prose soft bias)
python ban/generate_ban_list.py \
  --source /path/to/Qwen4-35B-A3B-UD-Q4_K_S-00001-of-00002.gguf \
  --preset ja-novel \
  --out-dir ./ban_qwen4_ja_novel
```

On `Qwen/Qwen4-35B-A3B` (`vocab_size=248,320`), `ja-strict` hard-bans **50,822 tokens** while strictly protecting:
- All JIS X 0208 (`cp932`) Japanese kanji, kana, full-width punctuation, and ASCII
- All single-byte fallback tokens (`128`) and incomplete UTF-8 BPE prefix tokens (`944`)
- All special control tokens (`276`, `id >= 248044`, including `<|im_end|>`, `<think>`, tool tags)
- Valid Japanese words sharing kanji with Chinese (`握手`, `依然`, `所以`, `非常`, `需要`, `可能`, `附近`, `皇后`, `特徴`, `最後`, `几帳面`, `並`, `破壊`, `高坏`, etc.)

Category breakdown (`50,822` hard bans):
- `non_jis_han`: **24,610** (also catches JIS X 0213 L3–L4 simplified forms like `构`, `确`, `极`, `离` unless `--protect-jis2004` is passed)
- `jis2_simplified_variants`: **1,090** (`无`, `从`, `个`, `气`, `档`, `并`, `它`)
- `cyrillic`: **18,580**
- `hangul`: **6,807**
- `zh_exact_phrases`: **144** collision-free standalone Chinese phrases (`有的`, `好的`, `批量`, `不是`, `可以`, `但是`, `如果`, `例如`, `痛点`, `日志`, `返回`, `特征`, `最后`, `破坏`, etc.)
- `ja-novel` additionally applies `-5.0` soft bias to **105,074** English prose tokens.

### Run Unit Tests & Benchmarks

```bash
# Unit & Japanese-protection + GGUF head-patching round-trip tests (10/10 PASS)
python -m unittest discover -s tests -v

# 20-prompt automated Japanese evaluation harness
python benchmarks/opencode_ja_eval.py \
  --base-url http://127.0.0.1:8080/v1 \
  --model qwen4-35b-a3b \
  --prompts benchmarks/prompts_v1.json \
  --out results_patched.json
```

## Measured Benchmark Results

### 1. Exact `output.weight` Row-Zeroing Verification (`quant_quality.py`, 5,994 Positions on `UD-Q4_K_XL`, NO Runtime `logit_bias`)

Measured on Strata `v0.2.26` (`engine 0.1.74` CUDA 13) + `Q8_0 PLE`, `kv=fp16`, `STRATA_ROUTE_TAIL_SKIP=0`, `STRATA_PREFILL_CPU_SHARE=0`:

| Condition | All Top-1 (vs `no_ja`) | All KL | `code` Top-1 / KL | `ja_novel` PPL | Banned in Top-1 / Top-20 / Top-64 (of 5,994) | `ja_novel` Foreign / 1k (`T=1, k=20`, NO `logit_bias`) |
| --- | ---: | ---: | --- | ---: | :---: | ---: |
| `UD-Q4_K_XL` (`no_ja`) `[REF]` | `100.00%` | `0.00000` | `100.00%` / `0.00000` | `37.734` | `0 / 416 / 1,344` | `2.275` |
| `UD-Q4_K_XL` (`ja_cvec`) | `95.58%` | `0.01770` | `98.70%` / `0.00419` | `37.423` (`-0.311`) | `0 / 421 / 1,479` | `1.995` |
| **`UD-Q4_K_XL` (`head_zero`)** | **`100.00%`** | **`0.00119`** | **`100.00%` / `0.00000`** | **`37.294` (`-0.440`)** | **`0 / 0 / 0`** | **`0.000`** |
| **`UD-Q4_K_XL` (`head_zero` + `CVEC`)** | `95.58%` *(100.00% vs `ja_cvec`)* | `0.01884` *(0.00116 vs `ja_cvec`)* | `98.70%` / `0.00419` *(100% / 0.00000 vs `ja_cvec`)* | **`37.006` (`-0.728`)** | **`0 / 0 / 0`** | **`0.000`** |

Full-vocabulary raw float32 logit audit (24 dumps across 6 segments × lengths `256/512/768/1000`):
- `max |z_head[banned]| = 0.0` (1,219,728 entries), `max |z_head[unbanned] - z_ref[unbanned]| = 0.0` (4,739,952 entries)
- `z_(1)` min `+12.20` / mean `+22.76` · `z_(20)` min **`+7.33`** / mean `+11.51` · `z_(64)` min **`+5.85`** / mean `+9.28`
- Live Thinking + `Loop.safetensors` (`loop_passes=2`, `T=1.0, top_p=0.95, top_k=20`, NO `logit_bias`): **4,096 generated tokens across 4 prompts (including Simplified-Chinese bait), `0` foreign leaks**.

### 2. Real-World Multi-File Code Audits (50 Runs: 5 Conditions × 5 Audits × `loop1`/`loop2`)

| Quantization | Japanese Stack | `loop_passes=1` | `loop_passes=2` (Official Loop) | Loop2 Delta | Clean Stops | Foreign Leaks (`non-JIS / JIS2 / Cyr / Hangul`) |
| --- | --- | ---: | ---: | ---: | :---: | --- |
| **`UD-Q4_K_S`** | **`ja-strict` + `CVEC`** | **`84 / 100`** | **`95 / 100`** | **`+11 pts`** | **10 / 10** | **`0 / 0 / 0 / 0`** |
| `UD-Q4_K_S` | None (`no-ja`) | `80 / 100` | `91 / 100` | `+11 pts` | 10 / 10 | L1: `43/1/0/10`, L2: `35/1/0/6` |
| `UD-Q4_K_S` | `ja-tech (-2.5)` + `CVEC` | `76 / 100` | `83 / 100` | `+7 pts` | 10 / 10 | `0 / 0 / 0 / 0` |
| `UD-IQ4_XS` | None (`no-ja`) | `80 / 100` | `81 / 100` | `+1 pt` | 10 / 10 | L1: `34/2/0/2`, L2: `23/1/2/5` |
| `UD-IQ4_XS` | `ja-tech (-2.5)` + `CVEC` | `81 / 100` | `68 / 100` | `-13 pts` | 9 / 10 *(1 loop)* | `0 / 0 / 0 / 0` |

### 3. Strata `quant_quality.py` 3×2 Quantization Matrix (5,994 Positions)

| Condition | Overall Top-1 | Overall mean KL | `code` Top-1 / KL | `ja_novel` PPL | `ja_novel` Foreign / 1k tok (`no_ban` → `ja-strict`) |
| --- | ---: | ---: | --- | ---: | --- |
| `UD-IQ4_XS` (`no_ja`) | `89.17%` | `0.09615` | `95.60%` / `0.0212` | `37.680` | `2.594` → **`0.000`** |
| `UD-IQ4_XS` (`ja_cvec`) | `88.14%` | `0.11199` | `95.50%` / `0.0261` | `37.512` (`-0.168`) | `2.228` → **`0.000`** |
| `UD-Q4_K_S` (`no_ja`) | `91.54%` | `0.06667` (`-30.7%`) | `96.80%` / `0.0142` | `37.978` | `2.524` → **`0.000`** |
| `UD-Q4_K_S` (`ja_cvec`) | `90.59%` | `0.08255` | `96.80%` / `0.0174` | `37.913` (`-0.065`) | `2.246` → **`0.000`** |
| `UD-Q4_K_XL` (`no_ja`) `[REF]` | `100.00%` | `0.00000` | `100.00%` / `0.0000` | `37.734` | `2.271` → **`0.000`** |
| `UD-Q4_K_XL` (`ja_cvec`) | `95.58%` | `0.01770` | `98.70%` / `0.0042` | `37.423` (`-0.311`) | `1.990` → **`0.000`** |
| **`UD-Q4_K_XL` (`head_zero` + `CVEC`)** | **`95.58%`** | **`0.01884`** | **`98.70%` / `0.0042`** | **`37.006` (`-0.728`)** | **`0.000` (zero runtime bias!)** |

### Recommended Profiles by Workload

| Workload | Quantization | Control Vector | Foreign-Script Blocking | Loop (`Loop.safetensors`) | Sampling |
| --- | --- | --- | --- | --- | --- |
| **Interactive Coding / OpenCode** | `UD-Q4_K_XL` or `UD-Q4_K_S` (+ `Q8_0 PLE`) | `cvec/qwen4_ja_project_gs.gguf:0.8` (L34..38) | **`--native-head-gguf`** (or `ja-strict` `logit_bias`) | `loop_passes=1` (default) | Official model-card (`top_k=20`) |
| **Deep Code Audits / Architecture Review** | `UD-Q4_K_XL` or `UD-Q4_K_S` (+ `Q8_0 PLE`) | `cvec/qwen4_ja_project_gs.gguf:0.8` (L34..38) | **`--native-head-gguf`** (or `ja-strict` `logit_bias`) | **`loop_passes=2`** | Official model-card (`top_k=20`) |
| **Long-Form Creative Japanese / Fiction** | `UD-Q4_K_XL` or `UD-Q4_K_S` (+ `Q8_0 PLE`) | `cvec/qwen4_ja_project_gs.gguf:0.8` (L34..38) | **`ja-novel` (`-5.0`)** `logit_bias` *(optional `+ --native-head-gguf`)* | **`loop_passes=2`** | Official model-card (+ optional `reasoning_budget_tokens: 8192`) |

## License

Licensed under the [Apache License, Version 2.0](LICENSE).
