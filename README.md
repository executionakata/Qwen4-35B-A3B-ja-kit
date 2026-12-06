# Qwen4-35B-A3B-ja-kit

[日本語版 README はこちら (README.ja.md)](README.ja.md) · **[Pre-built Artifacts on Hugging Face (`executionakata/Qwen4-35B-A3B-ja-kit`)](https://huggingface.co/executionakata/Qwen4-35B-A3B-ja-kit)**

Open-source (**Apache-2.0**) toolkit to eliminate foreign-script leakage **and** reduce unnatural English-prose code-switching in Japanese outputs for **Qwen4-35B-A3B** (and compatible Qwen-family tokenizers) **without fine-tuning base model weights**. Supports **Strata** (verified end-to-end), **llama.cpp / Ollama / LM Studio** (full-GGUF row-zeroing & experimental Rank-1 LoRA), and **vLLM / OpenAI-compatible servers** (runtime `logit_bias`).

## Why This Exists

When running `Qwen/Qwen4-35B-A3B` in Japanese — especially inside coding agents (such as OpenCode) where most of the context is English source code, tool schemas, and shell output — stock inference exhibits recurring multilingual leakage:

- **Simplified Chinese & non-JIS Han leakage** (`这是`, `对于`, `啥`, `构`, `无`, `间`, `特征`, `最后`)
- **Chinese grammar calques & JIS-2 simplified variants** (`有的`, `好的`, `批量`, `并`, `档`, `它`, `日志`, `返回`, `破坏`)
- **Stray Cyrillic / Hangul tokens** (`автор`, `루프`, `허용`, `차단`, `리턴`)
- **Unnatural English prose code-switching** inside Japanese answers & creative writing (including English rebound slips after blocking Chinese)

### Three Base-Weight-Preserving Suppression Paths (v0.4.0)

1. **Conditional `output.weight` Editing ($\Delta W_{\text{out}} = b_{\text{en}} \, a_{\text{ja}}^T$, `head/build_conditional_head.py`) — *Recommended for Strata***:
   - Uses a compact 2048-d L2 Ridge probe (`head/probe_ja_v1.bin`, `8,192 B` / `8 KiB`) fit with 5-fold grouped cross-validation on 24 self-authored Apache-2.0 sequences (`5,763` labeled tokens, `head/calibration_ja_cond_v1.json`) over Qwen4's `gr_read(R)` `lm_head` input (without CVEC during training):
     - **OOF AUROC**: `0.99736` overall; **`0.99915`** for Japanese final answers vs English `<think>`.
     - **Mean probe activations ($a_{\text{ja}} \cdot h$)**: `ja_final_ans = +1.000`, `en_think = +0.010`, `english_code = -0.018`, `zh_ko_control = +0.057`, `code_in_ja = +0.122`. *(Note: because the inner product is linear, negative $a_{\text{ja}} \cdot h$ mildly boosts damped English rows; non-zero activations produce small residual shifts — e.g. in baked `cond_a20`, `code_in_ja` applies `0.122 × -2.0 ≈ -0.244` logits on lowercase EN prose while foreign rows are always hard-zeroed; in Rank-1 LoRA, `zh_ko_control` applies `0.057 × -6.0 ≈ -0.342` logits on foreign rows.)*
   - **Strata Standalone Head (`--native-head-gguf`, `417,180,896 B` / `397.85 MiB` `output-head-ja-cond-a20-q6_k.gguf`)**:
     - Partition of all `248,320` vocabulary rows: **`50,798` hard-zeroed `ja-strict` rows** + **`92,234` conditionally damped English-prose rows** (`69,050` lowercase `α=2.0`, `23,055` TitleCase `α=0.8`, `129` ALLCAPS prose denylist `α=2.0`) + **`105,288` bit-identical untouched rows** (which *include* `6,179` explicitly protected allowlist/mixed-case/acronym tokens plus all Japanese, `snake_case`, `.py`/`.md`/`.com`, CLI flags, digits, punctuation, incomplete UTF-8, and special tokens).
     - **Zero inference-time compute overhead, zero Strata source patches required**, shared identically across Unsloth `UD-IQ4_XS` / `UD-Q4_K_S` / `UD-Q4_K_XL` (verified bit-identical source `output.weight` SHA-256 `3aca187e11ae144e062f7de1a8873b18e18b39c28a31427256e4f8aeafaccdb1`).
   - **`llama.cpp` Rank-1 F16 LoRA (`--lora`, `501,216 B` / `0.48 MiB` `qwen4-ja-cond-lora.gguf`) — *Experimental***:
     - Single Rank-1 LoRA (`rank=1, alpha=1.0`, `output.weight.lora_a [2048, 1]`, `output.weight.lora_b [1, 248320]`) applying conditional foreign-script (`-6.0`) and English-prose (`-2.0 / -0.8`) penalties proportional to $a_{\text{ja}} \cdot h$.
     - **Status**: GGUF structure and FP32-reconstructed $\Delta z$ from saved FP16 payloads are verified by unit tests (and upstream `llama.cpp v1.1.1` routes `output.weight` through `build_lora_mm` in `src/models/qwen4exp.cpp`), **but live `llama-server` loading and logit deltas have not yet been empirically tested on real hardware**. Also note that during English `<think>` ($a_{\text{ja}} \cdot h \approx 0.01$), a `-6.0` conditional penalty applies only `~ -0.06` logits; for hard suppression inside `<think>` as well, use Mode 2 below.
2. **Pure Exact `output.weight` Row-Zeroing (`head/patch_lm_head_ja.py`) — *Zero Dependencies, Recommended for `llama.cpp` / Ollama / LM Studio***:
   - Strictly zeroes (`0x00` → exact weight `0.0` → exact dot-product logit `0.0`) ONLY the `50,798` `ja-strict` rows (or `25,411` `ja-zh-only` Chinese-only rows keeping Hangul & Cyrillic), protecting 2010 revised Joyo Kanji (`剝`, `頰`, `塡`, `𠮟`) and common Japanese non-CP932 kanji (`麴`, `鷗`, `驒`, `彅`, `𠮷`, `醬`, `麵`) plus legitimate Japanese terms (`痛点`, `想到`, `知道`). Leaves all unbanned logits **100% bit-identical (`max |Δz| = 0.0`)** with zero inference overhead.
3. **Runtime `logit_bias` (`ban/generate_ban_list.py`) + Strata Gram-Schmidt Control Vector (`cvec/qwen4_ja_project_gs.gguf`)**:
   - Ideal for strongest English prose suppression in pure Japanese creative writing (`ja-novel -5.0`), vLLM / OpenAI-compatible servers, or per-request toggling (`"logit_bias": {}`).

## Backend Compatibility Matrix

| Backend | Pure Zeroed Head (`patch_lm_head_ja.py`) | Conditional Baked Head (`build_conditional_head.py`) | Rank-1 Conditional LoRA (`qwen4-ja-cond-lora.gguf`) | Strata Projective CVEC (`qwen4_ja_project_gs.gguf`) | Runtime `logit_bias.json` (`generate_ban_list.py`) |
| --- | :---: | :---: | :---: | :---: | :---: |
| **Strata (`v0.2.26+`)** | Verified (`--native-head-gguf`) | **Verified (`--native-head-gguf`, Recommended)** | N/A (use baked head) | **Verified (`--cvec-mode project` ONLY)** | Verified (optional patch) |
| **`llama.cpp` (`llama-server`)** | Supported (`--out` / `--in-place` on full GGUF) | Format-compatible (requires full GGUF integration) | **Experimental** (format/math tested; live load unverified) | **DO NOT USE** *(additive mode amplifies drift!)* | Supported (small lists / server API) |
| **Ollama / LM Studio** | Supported (`--out` / `--in-place` on full GGUF) | N/A | N/A | **DO NOT USE** | Client-dependent |
| **vLLM / OpenAI API** | N/A | N/A | N/A | N/A | Supported (check server max `logit_bias` count) |

> [!WARNING]
> **Minimum Recommended Quantization (`UD-Q4_K_S` or higher for Full Stack)**: When combining `CVEC` + Thinking mode + official `Loop.safetensors`, use **`UD-Q4_K_S` or higher** (`UD-Q4_K_S`, `UD-Q4_K_XL`, `Q8_0`). Below `UD-Q4_K_S` (`UD-IQ4_XS`), quantization noise can interact with `CVEC`/`Loop2` and trigger `<think>` repetition loops on long prompts (across all `3` `UD-Q4_K_S` conditions × `10` runs = **`30/30` (100%)** clean stops with zero loops). *(Using `head_zero` alone without `CVEC`/`Loop2` leaves unbanned logits bit-identical with `max |Δz| = 0.0`.)* Always use official Qwen4-35B-A3B model-card Thinking sampling (`temperature=1.0, top_p=0.95, top_k=20, min_p=0.0`).
>
> **Loop Compatibility (`loop_passes=1` Recommended for `cond_a20` / `CVEC`)**: Both `head/probe_ja_v1.bin` (`cond_a20`) and `cvec/qwen4_ja_project_gs.gguf` (`L34..38`) are calibrated on **`loop_passes=1`** (stock single-pass) hidden states. Enabling `loop_passes=2` (official `Loop.safetensors` dual-coda pass) shifts final hidden-state geometry, weakening conditional English damping and Japanese CVEC alignment in long-form Japanese writing. Use **`loop_passes=1`** with `cond_a20` (+ CVEC); if you specifically need `loop_passes=2`, prefer the probe-free exact-zeroed head (`output-head-ja-strict-q6_k.gguf`) or runtime `ja-strict` `logit_bias` (see Section 3 below).

> [!CAUTION]
> **Sampler Requirement for Zeroed `output.weight` Heads**: Exact zeroing guarantees `w_i · h == 0.0` (logit `0.0`, **not** `-inf`). Across 24 measured full-vocabulary float32 dumps (`6` segments × `4` lengths on `UD-Q4_K_XL`), we observed `min(z_(20)) = +7.33` and `min(z_(64)) = +5.85 > 0.0`, so `top_k <= 64` (including official `top_k=20`) produced **`0 / 5,994` Top-64 intrusions** (Strata internally caps sampled candidates at `top_k <= 64`). However, on arbitrary unknown inputs where fewer than `k` unbanned logits are positive — or if both `top_k=0` and `min_p=0.0` are disabled on `llama.cpp`/Ollama/LM Studio (measured worst-case residual softmax mass: `9.12%`) — zeroed rows can receive non-zero probability. Always keep **`top_k=20`** or `min_p >= 0.01` enabled; for unconditional hard masks on arbitrary inputs, use backend-native hard-ban masking (`logit_bias_pairs.json` `[id, false]` on Strata/`llama.cpp`, or grammar masking).

> [!CAUTION]
> **Do NOT Pass `cvec/qwen4_ja_project_gs.gguf` to `llama.cpp`**: `qwen4_ja_project_gs.gguf` points *toward* English/Chinese drift for **Strata's subtractive projection mode** (`--cvec-mode project`: $h \leftarrow h - s (h \cdot v) v$). Upstream `llama.cpp` `--control-vector-scaled FILE:SCALE` only implements **additive** steering ($h \leftarrow h + s v$), which would **amplify** drift instead of removing it.

## Dependencies

- **Python standard library only**: `ban/generate_ban_list.py`, `head/patch_lm_head_ja.py`, `benchmarks/opencode_ja_eval.py`
- **Requires `numpy`**: `head/build_conditional_head.py`, `cvec/extract_and_build_cvec.py`, `tests/test_conditional_head.py` (plus Strata's `strata.exe` / `strata_tokenizer.py` when extracting fresh activations via `cvec/extract_and_build_cvec.py`)

## Components

| Path | Description |
| --- | --- |
| `head/build_conditional_head.py` | Pure-NumPy GGML-format Q6_K quantizer/dequantizer + conditional `lm_head` builder ($\Delta W_{\text{out}} = b_{\text{en}} a_{\text{ja}}^T$). Builds `417 MB` (`397.85 MiB`) Strata `--native-head-gguf` AND `0.48 MiB` Rank-1 `llama.cpp` LoRA (Experimental). Requires `numpy`. |
| `head/probe_ja_v1.bin` & `head/calibration_ja_cond_v1.json` | `8 KiB` (`8,192 B`) 2048-d Ridge probe (OOF AUROC `0.99736` overall / `0.99915` JA vs `<think>`) and 24-sequence self-authored Apache-2.0 calibration corpus. |
| `head/patch_lm_head_ja.py` | Zero-dependency CLI strictly zeroing banned rows (`ja-strict` `50,798` / `ja-zh-only` `25,411` / `--keep-cyrillic` / `--keep-hangul`) for Strata `--native-head-gguf`, `llama.cpp`/Ollama/LM Studio (`--out` / `--in-place`), and `--verify-only`. |
| `ban/generate_ban_list.py` | Zero-dependency CLI generating `logit_bias.json`, `logit_bias_pairs.json`, `ban_ids.txt`, and `audit_report.json` (`ja-strict`, `ja-zh-only`, `ja-scripts-only`, `ja-strict-plus-extra`, `ja-novel`, `ja-tech`). |
| `cvec/qwen4_ja_project_gs.gguf` & `cvec/extract_and_build_cvec.py` | Strata-only (`--cvec-mode project`) Gram-Schmidt orthogonalized Control Vector (`314 KiB` / `321,376 B`, 39 layers `L1..39`). Requires `numpy` + Strata for re-extraction. |
| `configs/strata_native_head_example.json` | Zero-patch Strata (`v0.2.26+`) config snippet using v0.4.0 `--native-head-gguf` + `Q8_0 PLE` + optional `CVEC` + official `Loop.safetensors`. |
| `configs/strata_sampling_example.json` | Strata config snippet for runtime `logit_bias_file` (`ja-strict` / `ja-novel`). |
| `configs/opencode_system_prompt_ja.md` | Short end-of-prompt Japanese language policy anchor for long coding-agent contexts. |
| `patches/strata/default_logit_bias_file.patch` | Optional Strata `v0.2.26` patch adding `sampling.logit_bias_file` config defaults (uses Strata's built-in `serve/logit_bias.py`). |
| `benchmarks/prompts_v1.json` & `benchmarks/opencode_ja_eval.py` | Zero-dependency 20-prompt automated evaluation harness across 4 suites (`temp=1.0`, `top_k=20` defaults). |

## Quick Start

```bash
git clone https://github.com/executionakata/Qwen4-35B-A3B-ja-kit.git
cd Qwen4-35B-A3B-ja-kit
```

### Option A (Recommended for Strata): Conditional Japanese `lm_head` (Zero Runtime Overhead)

Download pre-built `strata/output-head-ja-cond-a20-q6_k.gguf` from **[Hugging Face](https://huggingface.co/executionakata/Qwen4-35B-A3B-ja-kit)**, or build locally (requires `numpy`):

```bash
python head/build_conditional_head.py \
  --gguf /path/to/qwen4-35b-a3b-ud-q4_k_xl-trunk40.gguf \
  --probe head/probe_ja_v1.bin \
  --alpha-lower 2.0 --alpha-title 0.8 \
  --extract-cond-head-gguf ./output-head-ja-cond-a20-q6_k.gguf \
  --export-lora-gguf ./qwen4-ja-cond-lora.gguf
```

Pass `--native-head-gguf /path/to/output-head-ja-cond-a20-q6_k.gguf` **after** `--native` in your Strata config (see `configs/strata_native_head_example.json`).
- **For coding / OpenCode agents (lowest KL on code/English)**: run `output-head-ja-cond-a20-q6_k.gguf` **solo** (omit `--control-vector-scaled`).
- **For Japanese creative writing (lowest `ja_novel` PPL)**: pair with Strata's `--cvec-mode project` using `cvec/qwen4_ja_project_gs.gguf:0.8` (`L34..38`).

### Option B (`llama.cpp` / Ollama / LM Studio): Direct GGUF Row-Zeroing or Experimental Rank-1 LoRA

```bash
# Recommended for llama.cpp / Ollama / LM Studio (zero dependencies, bit-identical unbanned logits):
# In Unsloth's 2-shard Qwen4-35B-A3B GGUFs, `00001-of-00002.gguf` contains BOTH `output.weight` and
# `tokenizer.ggml.tokens` (while `00002-of-00002.gguf` holds only `per_layer_token_embd.weight`).
# Write the patched shard into a separate directory keeping identical shard filenames:
mkdir -p ./patched_model
python head/patch_lm_head_ja.py \
  --gguf /path/to/Qwen4-35B-A3B-UD-Q4_K_S-00001-of-00002.gguf \
  --preset ja-strict \
  --out ./patched_model/Qwen4-35B-A3B-UD-Q4_K_S-00001-of-00002.gguf
# (Then copy or symlink 00002-of-00002.gguf into ./patched_model/ and load ./patched_model/...-00001-of-00002.gguf.
#  For custom splits where `output.weight` and tokenizer are in different shards, pass `--vocab-source <shard_with_tokenizer>`.
#  Use --preset ja-zh-only for 25,411 Chinese-only rows keeping Hangul & Cyrillic.)

# Experimental (llama-server): 0.48 MiB Rank-1 Conditional LoRA (DO NOT combine with project_gs CVEC!)
# Format & FP16 math are unit-tested; live llama-server load has NOT yet been empirically verified.
# If your llama.cpp build expects a different `general.architecture`, rebuild with `--lora-arch <arch>`.
llama-server \
  -m /path/to/Qwen4-35B-A3B-UD-Q4_K_S-00001-of-00002.gguf \
  --lora /path/to/qwen4-ja-cond-lora.gguf \
  --temp 1.0 --top-p 0.95 --top-k 20 --min-p 0.0
```

### Option C: Runtime `logit_bias` Generation (for `ja-novel -5.0` or vLLM)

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
python -m unittest discover -s tests -v   # 19/19 PASS (requires numpy for test_conditional_head.py)
```

## Measured Benchmark Results

### 1. Strata `quant_quality.py` 5,994-Position Matrix (`UD-Q4_K_XL`, `kv=fp16`, NO Runtime `logit_bias`)

Measured using Strata's `terminal/tools/quant_quality.py` across 6 segments (`999` positions each = `5,994` total). `Top-1` and `KL` measure agreement against the stock `UD-Q4_K_XL` (`no_ja`) reference; `Banned in Top-64` counts positions where any `ja-strict` banned token appears inside Top-64 logits.

| Condition | `code` Top-1 / KL | `english` Top-1 / KL / PPL | `agent` Top-1 / KL | `ja_novel` PPL | Banned in Top-64 (pos / 5,994) | `ja_novel` EN/1k (`T=1, k=20`) |
| --- | --- | --- | --- | ---: | :---: | ---: |
| `UD-Q4_K_XL` (`no_ja`) `[REF]` | `100.00%` / `0.00000` | `100.00%` / `0.00000` / `5.538` | `100.00%` / `0.00000` | `37.734` | `1,344` | `2.54` |
| `v0.3.0 head_zero` | `100.00%` / `0.00000` | `100.00%` / `0.00000` / `5.538` | `100.00%` / `0.00021` | `37.294` (`-1.17%`) | **`0`** | `2.58` |
| `v0.3.0 head_zero + CVEC` | `98.70%` / `0.00419` | `91.89%` / `0.02788` / `5.866` | `94.39%` / `0.05020` | `37.006` (`-1.93%`) | **`0`** | `2.65` |
| **`v0.4.0 cond_a20` (solo, coding recommended)** | **`99.30%` / `0.00097`** | **`97.80%` / `0.00150` / `5.534`** | **`99.50%` / `0.00065`** | **`36.273` (`-3.87%`)** | **`0`** | **`1.11` (`-56.3%`)** |
| **`v0.4.0 cond_a20 + CVEC` (prose recommended)** | `98.50%` / `0.00467` | `92.19%` / `0.03029` / `5.882` | `94.49%` / `0.05114` | **`35.993` (`-4.61%`)** | **`0`** | **`1.16` (`-54.3%`)** |

### 2. Public Japanese Benchmark Subsets (`UD-Q4_K_XL` + `Q8_0 PLE`, NO Runtime `logit_bias`)

Evaluated on **subsets** (not full datasets): first `200 of 1,119` validation questions of JGLUE `JCommonsenseQA v1.1` (0-shot greedy; note `+1` question = `0.50%` is within `±1.68%` SE), and first `25 of 100` tasks of `ELYZA-tasks-100` (official Thinking `T=1.0, top_p=0.95, top_k=20`, paired seeds; custom foreign-script & lowercase-English slip metrics — not full human answer-quality grading). *(Measured on the initial v0.4.0 `cond_a20` head prior to the 24-kanji / code-extension refinement.)*

| Condition | JGLUE `JCommonsenseQA v1.1` (`200/1,119`, greedy) | `ELYZA-tasks-100` (`25/100`) Foreign Tasks (All / Final Ans) | `ELYZA-25` Foreign Chars (All / Final Ans) | `ELYZA-25` Lowercase EN Slips (JA-only 24 Tasks) | Speed |
| --- | ---: | :---: | :---: | :---: | ---: |
| Stock (`no_ja`) | `188 / 200` (`94.00%`) | `25 / 25` / `7 / 25` | `1,362` / `13` | `1 / 24` (`1` word) | `76.5 tok/s` |
| `v0.3.0 head_zero` | `189 / 200` (`94.50%`) | **`0 / 25` / `0 / 25`** | **`0` / `0`** | `5 / 24` (`7` words) | **`79.4 tok/s`** |
| **`v0.4.0 cond_a20 + CVEC`** | `189 / 200` (`94.50%`) | **`0 / 25` / `0 / 25`** | **`0` / `0`** | **`1 / 24` (`1` word: `"watch"` in smartwatch ad; manual review: natural)** | `72.7 tok/s` |

### 3. Real-World Multi-File Code Audits (`v0.2.5` Runtime `logit_bias` Stack — 50 Runs)

50-run ablation (`5` conditions × `5` multi-file `17K–41K` token audits × `loop1`/`loop2`) measured on **`v0.2.5` runtime `logit_bias` + Strata `CVEC` + official `Loop.safetensors`** (not `v0.4.0 cond_a20`). Across all `3` `UD-Q4_K_S` conditions (`3 × 10 = 30` runs), `UD-Q4_K_S` achieved **`30 / 30` (100%)** clean stops with zero `<think>` loops.

| Quantization | Japanese Stack (`v0.2.5` runtime `logit_bias`) | `loop_passes=1` | `loop_passes=2` (Official Loop) | Loop2 Delta | Clean Stops | Foreign Leaks (`non-JIS / JIS2 / Cyr / Hangul`) |
| --- | --- | ---: | ---: | ---: | :---: | --- |
| **`UD-Q4_K_S`** | **`ja-strict` + `CVEC`** | **`84 / 100`** | **`95 / 100`** | **`+11 pts`** | **10 / 10** | **`0 / 0 / 0 / 0`** |
| `UD-Q4_K_S` | None (`no-ja`) | `80 / 100` | `91 / 100` | `+11 pts` | 10 / 10 | L1: `43/1/0/10` (`54`), L2: `35/1/0/6` (`42`) — **`96` total** |
| `UD-Q4_K_S` | `ja-tech (-2.5)` + `CVEC` | `76 / 100` | `83 / 100` | `+7 pts` | 10 / 10 | `0 / 0 / 0 / 0` |
| `UD-IQ4_XS` | None (`no-ja`) | `80 / 100` | `81 / 100` | `+1 pt` | 10 / 10 | L1: `34/2/0/2` (`38`), L2: `23/1/2/5` (`31`) — `69` total |
| `UD-IQ4_XS` | `ja-tech (-2.5)` + `CVEC` | `81 / 100` | `68 / 100` | `-13 pts` | 9 / 10 *(1 loop)* | `0 / 0 / 0 / 0` |

## License & Third-Party Notices

- All scripts, configurations, probes, and self-authored calibration/prompt files in this repository are licensed under the **[Apache License, Version 2.0](LICENSE)**.
- Upstream model weights (`Qwen/Qwen4-35B-A3B`, Unsloth GGUF quants), inference engines (`Strata`, `llama.cpp`), and public evaluation datasets (`JGLUE / JCommonsenseQA`, `elyza/ELYZA-tasks-100`) remain governed by their respective original licenses.
