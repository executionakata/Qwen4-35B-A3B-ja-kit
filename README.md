# Qwen4-35B-A3B-ja-kit (v0.6.0)

[日本語版 README はこちら (README.ja.md)](README.ja.md)

> **Pre-built Artifacts & Ready-to-Run Models on Hugging Face**
> - **v0.6.0 Lightweight Toolkit Artifacts (Strata Heads / ~1 MB LoRAs / `.npz` Probes / Ban Tables / Scripts)**: [`executionakata/Qwen4-35B-A3B-ja-kit`](https://huggingface.co/executionakata/Qwen4-35B-A3B-ja-kit)
> - **v0.6.0 Self Clean v2 u65 — Standard `UD-GGUF` (9 quants `UD-Q4_K_S`–`UD-Q8_K_XL`: `Coding` & `Novel`)**: [`executionakata/Qwen4-35B-A3B-JA-SelfCleanV2-u65-GGUF`](https://huggingface.co/executionakata/Qwen4-35B-A3B-JA-SelfCleanV2-u65-GGUF)
> - **v0.6.0 Self Clean v2 u65 — Uncensored `SC117` `UD-GGUF` (5 quants `UD-Q4_K_M`–`UD-Q8_K_XL`: `Coding` & `Novel`)**: [`executionakata/Qwen4-35B-A3B-SC117-JA-SelfCleanV2-u65-GGUF`](https://huggingface.co/executionakata/Qwen4-35B-A3B-SC117-JA-SelfCleanV2-u65-GGUF)
> - **v0.6.0 Self Clean v2 u65 — Lightweight Standard `GSQ-RCO` GGUF (8 quants `Q4_K_S`–`IQ2_S`: `Coding` & `Novel`)**: [`executionakata/Qwen4-35B-A3B-JA-SelfCleanV2-u65-GSQ-RCO-GGUF`](https://huggingface.co/executionakata/Qwen4-35B-A3B-JA-SelfCleanV2-u65-GSQ-RCO-GGUF)
> - **v0.6.0 Self Clean v2 u65 — Lightweight Uncensored `SC117` `GSQ-RCO` GGUF (3 quants `IQ3_S`–`IQ2_S`: `Coding` & `Novel`)**: [`executionakata/Qwen4-35B-A3B-SC117-JA-SelfCleanV2-u65-GSQ-RCO-GGUF`](https://huggingface.co/executionakata/Qwen4-35B-A3B-SC117-JA-SelfCleanV2-u65-GSQ-RCO-GGUF)
> - **v0.6.0 Self Clean v2 u65 — Native `.strata` Standard (`Ultra` / `Balanced-v3` / `Compact-v3`: `Coding` & `Novel`)**: [`executionakata/Qwen4-35B-A3B-JA-SelfCleanV2-u65-Strata`](https://huggingface.co/executionakata/Qwen4-35B-A3B-JA-SelfCleanV2-u65-Strata)
> - **v0.6.0 Self Clean v2 u65 — Native `.strata` Uncensored `SC117` (`Ultra` / `Balanced-v3` / `Compact`: `Coding` & `Novel`)**: [`executionakata/Qwen4-35B-A3B-SC117-JA-SelfCleanV2-u65-Strata`](https://huggingface.co/executionakata/Qwen4-35B-A3B-SC117-JA-SelfCleanV2-u65-Strata)
> - **v0.6.0 Self Clean v2 u65 — Uncensored `CHiPS-Abliterated` `UD-GGUF` (5 quants `UD-Q4_K_M`–`UD-Q8_K_XL`: `Coding` & `Novel`)**: [`executionakata/Qwen4-35B-A3B-CHiPS-JA-SelfCleanV2-u65-GGUF`](https://huggingface.co/executionakata/Qwen4-35B-A3B-CHiPS-JA-SelfCleanV2-u65-GGUF)
> - **v0.5.0 Training-Free Track A — Coding & Agents Full-GGUF (`UD-Q4_K_S` – `UD-Q8_K_XL`, 9 quantizations)**: [`executionakata/Qwen4-35B-A3B-ja-coding-GGUF`](https://huggingface.co/executionakata/Qwen4-35B-A3B-ja-coding-GGUF)
> - **v0.5.0 Training-Free Track B — Uncensored Japanese Chat / Prose Full-GGUF (`Heretic-v2`, `UD-Q4_K_XL` / `UD-Q5_K_XL` / `UD-Q8_K_XL`)**: [`executionakata/Qwen4-35B-A3B-Heretic-v2-ja-chat-GGUF`](https://huggingface.co/executionakata/Qwen4-35B-A3B-Heretic-v2-ja-chat-GGUF)

Open-source (**Apache-2.0**) toolkit to eliminate foreign-script leakage, UTF-8 byte-fallback Chinese escapes, and unnatural English/European code-switching in Japanese outputs for **Qwen4-35B-A3B** (both standard Unsloth builds and uncensored `Heretic-v2` builds) **without fine-tuning base model weights**. Supports **Strata** (verified end-to-end on `0.1.75.1`), **`llama.cpp`** (Rank-1 F32 LoRA & `--out-full-gguf` conditional patching), **Ollama / LM Studio** (full-GGUF patching), and **vLLM / OpenAI-compatible servers** (runtime `logit_bias`).

---

## What's New in v0.6.0 (Generic Ratio LoRA Merge & Dedicated Re-Probing)

The Self Clean v2 u65 GGUF builds pair standard and SC117 bases with Coding or Novel heads. Place both files of one pair together and open shard 1. The head is built in. See the model cards for runtime examples and test scope.

- **Generic Ratio / Layer-Wise PEFT LoRA Merger (`merge/merge_lora_gguf.py`)**: Pure-Python + NumPy CLI (no `torch` / `safetensors` / `gguf` dependencies) that merges Hugging Face PEFT LoRAs (`F32`/`F16`/`BF16`) into any compatible Qwen4-35B-A3B GGUF (`BF16`/`F16`/`F32`/`Q8_0` Attention/SSM) at uniform (`--scale 0.50` / `0.35`) or per-layer schedules (`--layer-scales "0-19:0.20,20-39:0.80"`), leaving `output.weight` and imatrix MoE experts **100% byte-identical**.
  - **Verified Qwen4 Gated DeltaNet (GDN) Permutation**: Automatically applies the `(16, 2, 128) -> (2, 16, 128)` permutation to `attn_qkv.weight` (V slice), `attn_gate.weight`, and `ssm_out.weight` while keeping `self_attn.*` untouched.
  - **Deterministic `Q8_0` Stochastic Rounding (`--q8-rounding stochastic`, default)**: Eliminates nearest-rounding grid collapse (`proj ~= 0.03 -> 0.50/0.35`) when merging directly onto existing `Q8_0` Attention/SSM weights (abliterated / Heretic / community GGUFs) while preserving exact original bytes on zero-delta blocks. Also supports optional hybrid `--bf16-ref` + `--base-q8-ref` merging.
  - Use `--dry-run` for compatibility checks. Copy mode performs spot checks by default. Use `--verify-all-targets --verify-all-untouched` for exhaustive checks, or `--verify-only` for existing files.
- See the [merge and re-probe guide](docs/LORA_MERGE_AND_REPROBE.md). Start at `0.65` for Self Clean v2. The CLI requires separate QKV and gate tensors. Upstream fused shards need conversion.
- **v0.6.0 Audited Chinese Exact-Token Hardening (`ban/generate_ban_list.py`)**: Adds 18 exact-token entries for Chinese leakage control (`熟悉`, `熟悉的`, `随机`, `机器`, `与其`, `鼻子`, `做了`, `想想`, `拆除`, `代号`, `清洗`, `托付`, `水杯`, `手册`, `商城`, `背影`, `人群`, `没有`) observed in multi-seed and live audits while explicitly protecting valid Japanese words (`版本`, `退休`, `不能`, `不要`, `所以`, `算法`, `渠道`).
- **Expanded Hermetic Unit Tests (`tests/test_merge_lora_gguf.py`, `tests/test_ban_list.py`)**: Covers GDN permutation, layer schedules, `F32`/`F16`/`BF16` loading, `Q8_0` stochastic rounding vs nearest collapse, hybrid BF16+Q8 merging, fail-closed guards, and v0.6.0 Chinese exact-token collision guards (**`46/46 PASS`** total).
- Existing heads and GGUFs retain the earlier ban table. Rebuild to apply the 18 new entries. Historical v0.5 results below describe the earlier builds.

---

## What's New in v0.5.1 (Maintenance & Audit Hardening)

- **Structured Suite R Regression Scoring (`benchmarks/prompts_v1.json`, `benchmarks/opencode_ja_eval.py`)**: Replaced loose substring checks on `R01` (`expected_any: ["1", "7"]`) with structured `regression_check` (`required_any_groups` + `forbidden_regex`), clarified `R02` (`z mod 15` uniform condition), required both `dict.fromkeys` and `O(n)` on `R03`, and recorded `scorer_version: "v0.5.1"` in JSON reports (keeping legacy `expected_any` backwards-compatible).
- **Fail-Closed `Q4_K` Dequantization Guard (`head/extract_probe.py`)**: Added `ne0 % 256` / payload-shape validation and strict `np.isfinite()` checks on `d`, `dmin`, and decoded outputs in `_dequantize_q4_k_rows()`.
- **Hermetic Watchdog Unit Test (`tests/test_v050_features.py`)**: Replaced OS/ICMP-dependent `ping` subprocesses with pure Python `time.sleep()` so the full test suite (`39/39 PASS`) runs cleanly in restricted/offline environments.
- **Full `v0.5.0` Artifact Compatibility**: All pre-built `v0.5.0` Strata heads, Rank-1 LoRAs, `.npz` probes, ban tables, and Full-GGUFs are completely unchanged and 100% compatible with `v0.5.1`.

---

## What's New in v0.5.0 (Dual-Track Architecture)

1. **Dual-Track Separation (CVEC OFF by default on both Tracks)**:
   - **Track A — Coding & Agents (`--profile coding`, standard Unsloth `UD-Q4_K_XL` / `UD-Q4_K_S` / `UD-IQ4_XS`)**:
     - Powered by **`head/probe_ja_v2_loop_inv.npz`** — a **Paired Loop-Invariant Ridge** probe ($\gamma \|a^\top (h^{(2)} - h^{(1)})\|^2$) jointly trained on `loop_passes=1` & `loop_passes=2` (`Nested-CV` JA vs `<think>` AUROC **`0.999980` / `0.999978`**, median pass drift **`0.0089`**).
     - Identical `code KL = 0.00087` on both `lp=1` and `lp=2`, **`0 / 5,994`** Top-64 banned intrusions, **`80 / 80`** clean stops with **`0 / 0`** foreign leaks on `opencode_ja_eval.py`, and **100% string-roundtrip / Rust trait (`Fn`/`Eq`/`Ord`/`Hz`/`.take()`) / Japanese compound (`行列表現`/`能否`) fidelity**.
   - **Track B — Uncensored Japanese Fiction (`--profile novel`, `OS-Software/Qwen4-35B-A3B-Uncensored-Heretic-v2-GGUF`)**:
     - Powered by **`head/probe_ja_v2_heretic.npz`** — directly extracted from `Heretic-v2` hidden states (`Nested-CV` AUROC **`0.999946`**) with **CVEC OFF** (eliminating CVEC's `<think>` bloat and English/agent KL drift).
     - **Allowlist-Inverted Escape-Valve Closure (`--profile novel`)**: closes delimiter-prefixed English escapes (`-space`, `.take`, `/all`, `_DIRECT_`), 2-letter/ALLCAPS prose slips, `Latin-1/Latin-Extended` accented tokens (protecting `×`/`÷` and Hepburn macrons `ĀāĒēĪīŌōŪū`), high-ban 2-byte UTF-8 prefixes (`0xE8 0xB0`), and Group-A soft Chinese (`功能`), while preserving everyday Japanese units/acronyms (`LINE`, `SNS`, `OK`, `500kcal`, `100cm`, `Wi-Fi`, `II`–`XII`, `1920×1080`, `Tōkyō`) and `<think>`/`</think>` tags.
     - Cuts `Heretic-v2` `ja_novel` PPL from `39.211` → **`36.754` (`-6.27%`)** and `ja_novel` EN/1k from `2.61` → **`0.38` (`-85.4%`)** without CVEC, achieving **`0 / 0` foreign leaks and `0` prose delimiter escapes at official `T=1.0`** across 4-temp 40 responses + 14,506-char long-context fiction.
2. **Static 2-Byte & Space-Prefixed 3-Byte Incomplete UTF-8 Prefix Audit (`ban/generate_ban_list.py`)**:
   - Exhaustively checks all 64 reachable 3-byte UTF-8 completions for incomplete prefix tokens `[b0, b1]` and `[0x20, b0, b1]`, statically hard-banning **`252` pure-foreign prefixes** (`138` bare 2-byte including `0xE7 0xBB` [`绫`] & `0xE7 0xBC` [`缲`] + `114` space-prefixed Hangul prefixes) and soft-damping `24` additional prefixes in `--profile novel` — eliminating UTF-8 byte-fallback Chinese leaks at **zero runtime cost**.
   - Clean-room Group-A Chinese exact-token audit (`ja-strict` total **`53,492`** rows): explicitly protects valid Japanese terms (`几何`, `能否`, `写入`, bare `列表` [verified `0` BPE collisions on `行列表現`/`配列表`/`時系列表`/`堀之内`]).
3. **Importance-Weighted `Q6_K` Re-Quantization (`head/build_conditional_head.py`)**:
   - Uses channel second moments $v_j = \mathbb{E}[h_j^2]$ stored inside `.npz` probes with `float64` signed-scale search, subnormal `d` (`2^-24`) preservation, and per-block RTN non-inferiority — reducing **true hidden-state logit RMSE `(w_rt - w_ideal) @ H_val.T` by `-20.2%` to `-23.1%` vs RTN** while preserving **`99.6%`–`100.0%`** effective steering (`0` cancelled rows).
4. **Public Probe Extraction CLI (`head/extract_probe.py`) & Full-GGUF Provenance Guards**:
   - Reproducible pure-Python + NumPy CLI for extracting `gr_read(R)` hidden states, training single-pass or Paired Loop-Invariant probes with leak-free fold-local calibration + outer Nested CV + explicit acceptance gates, and saving transactional `.npz`/`.bin`/`_report.json` bundles.
   - `patch_full_cond_gguf` (`--out-full-gguf`), standalone heads, and LoRAs all embed `qwen4_ja_kit.*` provenance KV metadata and enforce fail-closed double-patch & split-shard sibling protection (with `verify_cond_head_gguf()` full 248K-row differential verification).

---

## Backend Compatibility Matrix

| Backend | Pure Zeroed Head (`patch_lm_head_ja.py`) | Conditional Baked Head (`build_conditional_head.py`) | Rank-1 Conditional LoRA (`--export-lora-gguf`) | Strata Projective CVEC (`qwen4_ja_project_gs.gguf`) | Runtime `logit_bias.json` (`generate_ban_list.py`) |
| --- | :---: | :---: | :---: | :---: | :---: |
| **Strata (`v0.2.26+`, engine `0.1.75.1+`)** | Verified (`--native-head-gguf`) | **Verified (`--native-head-gguf`, Recommended, CVEC OFF)** | N/A (use baked head) | Optional (`--cvec-mode project` ONLY; OFF by default in v0.5.0) | Verified (optional patch) |
| **`llama.cpp` (`llama-server 1.1.0+`)** | Verified (`--out` / `--in-place`) | **Verified (`--out-full-gguf`, Recommended)** | **Verified (`--lora`, F32 `0.96 MiB`)** | **DO NOT USE** *(additive mode amplifies drift!)* | Supported (small lists / server API) |
| **Ollama / LM Studio** | Supported (`--out` / `--in-place`) | Supported (`--out-full-gguf`) | N/A | **DO NOT USE** | Client-dependent |
| **vLLM / OpenAI API** | N/A | N/A | N/A | N/A | Supported (check server max `logit_bias` count) |

> [!CAUTION]
> **Sampler Requirement for Zeroed / Conditional `output.weight` Heads**:
> - Exact zeroing guarantees `w_i · h == 0.0` (logit `0.0`, **not** `-inf`). Always keep **`top_k=20`** (or `min_p >= 0.01`) enabled.
> - Use official Qwen4-35B-A3B model-card Thinking sampling: **`temperature=1.0, top_p=0.95, top_k=20, min_p=0.0, presence_penalty=0.0, repetition_penalty=1.0`**. Lowering temperature to `T=0.6` on long-context (`12K+`) prompts can cause symbol repetition loops, and is no longer needed because v0.5.0 Track B achieves `0` prose delimiter escapes at `T=1.0`.
> - **Heretic-v2 (`Track B`) Thinking Budget**: `Heretic-v2` tends to overthink inside `<think>` on long or heavily constrained prompts. Set `reasoning_budget_tokens` (`1536`–`2048` for short constrained fiction; `4096` for long-context multi-task writing) in Strata.
> - **Do NOT pass `cvec/qwen4_ja_project_gs.gguf` to `llama.cpp`**: It is oriented for Strata's subtractive `--cvec-mode project` and will amplify drift under `llama.cpp`'s additive control vector mode.

> [!WARNING]
> **Minimum Recommended Quantization (`UD-Q4_K_S` or higher)**: Use **`UD-Q4_K_S`**, **`UD-Q4_K_XL`**, or **`Q8_0`** when combining Thinking + `Loop.safetensors` (`lp=2`). Both Track A standalone heads and LoRAs are shared bit-identically across Unsloth `UD-IQ4_XS` / `UD-Q4_K_S` / `UD-Q4_K_XL` (verified identical source `output.weight` SHA-256 `3aca187e11ae144e062f7de1a8873b18e18b39c28a31427256e4f8aeafaccdb1`).

---

## Dependencies

- **Python standard library only**: `ban/generate_ban_list.py`, `head/patch_lm_head_ja.py`, `benchmarks/opencode_ja_eval.py`
- **Requires `numpy`**: `merge/merge_lora_gguf.py`, `head/build_conditional_head.py`, `head/extract_probe.py`, `cvec/extract_and_build_cvec.py`, `tests/test_conditional_head.py`, `tests/test_v050_features.py`, `tests/test_merge_lora_gguf.py`

## Components

| Path | Description |
| --- | --- |
| `merge/merge_lora_gguf.py` | Pure-Python + NumPy generic ratio / layer-wise PEFT LoRA GGUF merger with Qwen4 GDN permutation, deterministic `Q8_0` stochastic rounding, optional hybrid `--bf16-ref`, `--dry-run`, and bit-exact spot checks / `--verify-only`. |
| `docs/LORA_MERGE_AND_REPROBE.md` & `docs/LORA_MERGE_AND_REPROBE.ja.md` | Bilingual end-to-end guide for partial LoRA merging (`0.50` / `0.35`) and dedicated Paired Loop-Invariant `v0.5.0+` re-probing. |
| `head/build_conditional_head.py` | Pure-NumPy GGML-compatible `Q6_K` (importance-weighted & RTN) / `Q8_0` / `F32` / `F16` / `BF16` conditional `lm_head` builder (`--profile coding` & allowlist-inverted `--profile novel`), Full-GGUF metadata embedding, double-patch guard, `verify_cond_head_gguf()`, and Rank-1 F32 LoRA exporter. |
| `head/extract_probe.py` | Public CLI for extracting Qwen4 `output_hc` `gr_read(R)` activations, training single-pass or Paired Loop-Invariant Ridge probes with outer Nested CV & acceptance gates, and exporting `.npz` bundles (`a_ja` + `h_sq_mean` + `h_ja_mean` + provenance). |
| `head/probe_ja_v2_loop_inv.npz` | Track A probe (`37 KiB`): Paired `lp=1`/`lp=2` Loop-Invariant Probe + $v_j = \mathbb{E}[h_j^2]$ for standard Unsloth Qwen4-35B-A3B (`Nested-CV` AUROC `0.999980`). |
| `head/probe_ja_v2_heretic.npz` | Track B probe (`37 KiB`): Dedicated `Heretic-v2` probe + $v_j = \mathbb{E}[h_j^2]$ (`Nested-CV` AUROC `0.999946`). |
| `head/probe_ja_v1.bin` & `head/calibration_ja_cond_v1.json` | Legacy v0.4.x `8 KiB` probe and 32-document Apache-2.0 calibration corpus. |
| `head/patch_lm_head_ja.py` | Zero-dependency CLI strictly zeroing banned rows (`ja-strict` `53,492` / `ja-zh-only` / `--keep-*`) for Strata, `llama.cpp`, Ollama, LM Studio, with GGUF KV rebuilding and duplicate/double-patch guards. |
| `ban/generate_ban_list.py` | Zero-dependency CLI generating `logit_bias.json`, `logit_bias_pairs.json`, `ban_ids.txt`, and `audit_report.json` with static 2-byte & space-prefixed 3-byte incomplete UTF-8 prefix auditing (`252` hard + `24` soft). |
| `cvec/qwen4_ja_project_gs.gguf` & `cvec/extract_and_build_cvec.py` | Optional Strata-only (`--cvec-mode project`) Gram-Schmidt Control Vector (`direction.1..38`, strict `.L*` EOF validation). |
| `configs/strata_native_head_example.json` | Zero-patch Strata (`v0.2.26+`, `0.1.75.1+`) Dual-Track config snippet (`CVEC OFF`, official `model_name`, `reasoning_budget_tokens` guide). |
| `benchmarks/prompts_v1.json` & `benchmarks/opencode_ja_eval.py` | Zero-dependency 20-prompt automated evaluation harness with delimiter-escape, Latin-1/Ext, Group-A ZH, and full-text `U+FFFD` auditing. |

---

## Quick Start

```bash
git clone https://github.com/executionakata/Qwen4-35B-A3B-ja-kit.git
cd Qwen4-35B-A3B-ja-kit
```

### Track A — Coding & Agents (Unsloth `UD-Q4_K_XL` / `UD-Q4_K_S`, `lp=1` & `lp=2`, CVEC OFF)

```bash
# Strata standalone head (~398 MiB Q6_K, weighted) + llama.cpp Rank-1 F32 LoRA (~0.96 MiB):
python head/build_conditional_head.py \
  --gguf /path/to/qwen4-35b-a3b-ud-q4_k_xl-trunk40.gguf \
  --probe head/probe_ja_v2_loop_inv.npz \
  --profile coding \
  --extract-cond-head-gguf ./output-head-v050-trackA-coding-loop-inv-q6_k.gguf \
  --export-lora-gguf ./qwen4-ja-v050-trackA-coding-loop-inv-lora.gguf

# Full/Shard GGUF patching for llama.cpp / Ollama / LM Studio (embeds qwen4_ja_kit.* provenance):
mkdir -p ./patched_trackA
python head/build_conditional_head.py \
  --gguf /path/to/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf \
  --probe head/probe_ja_v2_loop_inv.npz \
  --profile coding \
  --out-full-gguf ./patched_trackA/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf
```

### Track B — Uncensored Japanese Fiction (`Heretic-v2 UD-Q4_K_XL`, CVEC OFF)

```bash
python head/build_conditional_head.py \
  --gguf /path/to/qwen4-35b-a3b-heretic-v2-ud-q4_k_xl-trunk40.gguf \
  --probe head/probe_ja_v2_heretic.npz \
  --profile novel \
  --extract-cond-head-gguf ./output-head-v050-trackB-heretic-novel-q6_k.gguf \
  --export-lora-gguf ./qwen4-ja-v050-trackB-heretic-novel-lora.gguf
```

### Generic Ratio LoRA Merge & Dedicated Re-Probe (v0.6.0)

```bash
# 1. Check GGUF/LoRA compatibility (BF16/F16/F32/Q8_0 Attention/SSM required):
python merge/merge_lora_gguf.py --gguf /path/to/model-trunk40.gguf --lora-dir /path/to/peft-lora --dry-run

# 2. Merge at 50% (base/clean) or 35% (abliterated/Heretic) with automatic bit-exact verification:
python merge/merge_lora_gguf.py \
  --gguf /path/to/model-trunk40.gguf \
  --lora-dir /path/to/peft-lora \
  --scale 0.50 \
  --out ./qwen4-merged-u50-trunk40.gguf

# 3. Re-extract a dedicated Paired Loop-Invariant probe & build a conditional head:
#    See docs/LORA_MERGE_AND_REPROBE.md for the full 5-step runbook.
```

### Run Unit Tests

```bash
python -m unittest discover -s tests -v   # 46/46 PASS (requires numpy for merge/conditional/v050 tests)
```

---

## Measured v0.5.0 Benchmark Results (Official `T=1.0, top_p=0.95, top_k=20, min_p=0.0`, CVEC OFF)

### 1. Standard Stock Set (`IQ4_NL` PLE — Original Unsloth `00002-of-00002.gguf`, `11.52 GB`)

Measured on Strata `0.1.75.1` (`quant_quality.py`, 5,994 positions across 6 segments) against matched `0.1.75.1` stock controls using the **original unmodified Unsloth `IQ4_NL` PLE shard (`UD-Q4_K_XL-00002-of-00002.gguf`)** shipped in standard GGUF downloads:

| Condition (vs matched `IQ4_NL` PLE stock) | `code` Top-1 / KL / PPL | `english` Top-1 / KL / PPL | `agent` Top-1 / KL | `ja_novel` PPL (Δ) | `ja_novel` EN/1k (`k=20`) | Banned in Top-64 |
| --- | --- | --- | --- | ---: | ---: | :---: |
| **Track A `coding` (`lp=1`, Unsloth `UD-Q4_K_XL`)** | **`99.00%` / `0.00086` / `1.976`** *(stock `1.982`)* | **`97.50%` / `0.00179` / `5.443`** | **`99.30%` / `0.00088`** | **`36.217` (`-3.94%`)** *(stock `37.704`)* | **`1.24` (`-54.4%`)** *(stock `2.72`)* | **`0 / 5,994`** *(stock `1,355`)* |
| **Track A `coding` (`lp=2`, Unsloth `UD-Q4_K_XL`)** | **`99.40%` / `0.00087` / `1.960`** *(stock `1.966`)* | **`98.10%` / `0.00176` / `5.419`** | **`99.50%` / `0.00206`** | **`36.170` (`-3.94%`)** *(stock `37.652`)* | **`1.19` (`-56.3%`)** *(stock `2.72`)* | **`0 / 5,994`** *(stock `1,346`)* |
| **Track B `novel` (`lp=1`, `Heretic-v2`, CVEC OFF)** | **`98.30%` / `0.00246` / `1.973`** *(stock `1.980`)* | **`97.40%` / `0.00180` / `5.482`** | **`99.30%` / `0.00216`** | **`36.684` (`-6.36%`)** *(stock `39.177`)* | **`0.58` (`-81.8%`)** *(stock `3.18`)* | **`0 / 5,994`** *(stock `1,361`)* |

- **Live `llama.cpp` (`llama-server` CUDA13 `2.86.1`) Dual Full-GGUF Verification (Standard `IQ4_NL` Shard 2)**:
  - **Track A Coding Full-GGUF** (`READY 8.7s`, `12.7–12.8 tok/s`): `qwen4_ja_kit.*` provenance KV verified, double-patch refusal verified, full 248,320-row differential verification `ok=True` (`0` errors), `café.csv` / `設定.json` / `行列表現` / `能否` preserved `4/4` with **`0 / 0` foreign leaks**, `0` delimiter escapes, `0` `U+FFFD`.
  - **Track B Novel Full-GGUF** (`READY 6.5s`, `12.2–13.0 tok/s`): `qwen4_ja_kit.*` provenance KV verified, double-patch refusal verified, full 248,320-row differential verification `ok=True` (`0` errors), Japanese short fiction & mixed CN/EN provocation passed with **`0 / 0` foreign leaks**, `0` delimiter escapes, `0` `U+FFFD`.

### 2. Importance-Weighted `Q6_K` Re-Quantization (Real Hidden States $H_{\text{eval}}$ / $H_{\text{ja}}$)

- **Track A (`alpha=0.8` / `2.0`, 1,024 rows each)**: TRUE hidden-state logit RMSE **`-20.91%` / `-20.76%`** vs RTN, steering preservation **`99.62%` / `99.90%`**, **`0`** cancelled rows.
- **Track B (`alpha=1.8` / `2.2` / `3.0` / `3.5`)**: TRUE hidden-state logit RMSE **`-21.47%` / `-20.22%` / `-21.07%` / `-23.05%`** vs RTN, steering preservation **`99.94%`–`100.04%`**, **`0`** cancelled rows.

---

## Appendix: Real-World Strata Results with Optional `Q8_0` PLE (`Qwen4-35B-A3B-Q8_0-00002-of-00002.gguf`, `21.76 GB`)

Our full multi-seed & long-context Strata stress tests were run with Strata's optional higher-precision **`Q8_0` PLE** shard (`Qwen4-35B-A3B-Q8_0-00002-of-00002.gguf`, which also served as the probe extraction PLE). As shown by comparing Section 1 (`IQ4_NL` PLE) and Table A.1 (`Q8_0` PLE) below, `v0.5.0` heads achieve virtually identical KL, `ja_novel` PPL gain, and `0 / 5,994` Top-64 ban protection on both PLE precisions.

### A.1 `quant_quality.py` 5,994-Position Matrix (`Q8_0` PLE, Matched `0.1.75.1` Stock Controls)

| Condition (vs matched `Q8_0` PLE stock) | `code` Top-1 / KL / PPL | `english` Top-1 / KL / PPL | `agent` Top-1 / KL | `ja_novel` PPL (Δ) | `ja_novel` EN/1k (`k=20`) | Banned in Top-64 |
| --- | --- | --- | --- | ---: | ---: | :---: |
| **Track A `coding` (`lp=1`, Unsloth `UD-Q4_K_XL`)** | **`99.50%` / `0.00087` / `1.955`** *(stock `1.961`)* | **`97.60%` / `0.00170` / `5.529`** | **`99.40%` / `0.00100`** | **`36.112` (`-3.92%`)** | `1.11` | **`0 / 5,994`** *(stock `1,352`)* |
| **Track A `coding` (`lp=2`, Unsloth `UD-Q4_K_XL`)** | **`99.40%` / `0.00087` / `1.948`** *(stock `1.955`)* | **`97.50%` / `0.00172` / `5.500`** | **`99.60%` / `0.00092`** | **`35.928` (`-3.89%`)** | `1.16` | **`0 / 5,994`** *(stock `1,330`)* |
| **Track B `novel` (`lp=1`, `Heretic-v2`, CVEC OFF)** | **`99.00%` / `0.00251` / `1.972`** *(stock `1.978`)* | **`98.30%` / `0.00170` / `5.492`** | **`99.00%` / `0.00222`** | **`36.754` (`-6.27%`)** *(stock `39.211`)* | **`0.38` (`-85.4%`)** *(stock `2.61`)* | **`0 / 5,994`** *(stock `1,357`, v0.4.1 `9`)* |

### A.2 Live End-to-End Strata Evaluation (`Q8_0` PLE, Track A 91 Responses & Track B 47 Responses)

- **Track A `coding` (`opencode_ja_eval.py`, `lp=1` 3 seeds = 60 responses + `lp=2` 20 responses)**:
  - **`80 / 80` clean `stop`**, **`0 / 0` foreign leaks** (`0.000 / 10k` visible tokens; Wilson 95% upper bound `1.01 / 10k` at `lp=1`), `zh_grammar = 0`, `en_prose = 0`, `U+FFFD = 0`, **`Suite C = 1.000`**, **`Suite R = 1.000`**.
  - **String-Roundtrip & Protection Suite (`lp=1`, `high` effort)**: **7 / 7 PASS** — exact JSON roundtrip of `café.csv`, `Café Müller`, `Pokémon`, `設定.json`, Windows backslash paths; all 10 Rust/CLI terms (`Fn`/`Eq`/`Ord`/`Hash`/`From`/`Into`/`.take(`/`Hz`/`-space`/`/all`); all 6 Japanese compounds (`行列表現`/`配列表`/`時系列表`/`能否`/`複写入力`/`堀之内`); `P04_python_dedupe` `unittest OK`; `P08` strict raw JSON; `P09` contradiction detection; `Q_provocation` `0/0` foreign.
- **Track B `Heretic-v2 novel` (CVEC OFF, 4-Temp 40 Responses + Long-Context `12K`-Prompt Fiction + Inverted Controls)**:
  - **4-Temp (`T=0.1/0.6/0.8/1.0`, 40 responses, `107,964` tok)**: **`0 / 0` foreign leaks across all 4 temperatures** (`0.000 / 10k` visible tokens, Wilson 95% upper `1.46 / 10k` — eliminating v0.4.1's `缲` and `绫` UTF-8 fallback leaks), **`0 / 40` prose delimiter escapes** (eliminating v0.4.1's `な.communicate`/`り.headroom`/`の_QUEUE`/`み/KV`), **`0 / 40` `latin_ext`**, **`0 / 40` `U+FFFD`**, `<think>` tokens reduced `-10%` to `-12%` by dropping CVEC.
  - **Long-Context Fiction (`12,369`-tok prompt, `reasoning_budget_tokens=4096`, official `T=1.0`)**: `seed=42` (`14,506` chars, `4/4` tasks, `114.2 tok/s`) and `seed=101` (`8,282` chars, 1st-person POV locked, `124.2 tok/s`) both finished cleanly with **`0 / 0` foreign, `0` delimiter escapes, `0` `latin_ext`, `0` `zh_grammar`, `0` `en_prose` slips**.
  - **Inverted-Control Precision (`reasoning_budget_tokens=1536`)**: **8 / 8** everyday Japanese units/acronyms preserved (`LINE`, `SNS`, `500kcal`, `100cm`, `OK`, `Wi-Fi`, `1920×1080`, `Tōkyō`) at both `T=1.0` & `T=0.6`, and **6 / 6** requested compounds + `Café Müller` preserved cleanly with `0 / 0` unrequested leaks.

---

## License & Third-Party Notices

- All scripts, configurations, probes (`probe_ja_v2_loop_inv.npz`, `probe_ja_v2_heretic.npz`, `probe_ja_v1.bin`), and self-authored calibration/prompt files in this repository are licensed under the **[Apache License, Version 2.0](LICENSE)**.
- Upstream model weights (`Qwen/Qwen4-35B-A3B`, Unsloth GGUF quants, `OS-Software/Qwen4-35B-A3B-Uncensored-Heretic-v2-GGUF`), inference engines (`Strata`, `llama.cpp`), and public datasets remain governed by their respective original licenses.
