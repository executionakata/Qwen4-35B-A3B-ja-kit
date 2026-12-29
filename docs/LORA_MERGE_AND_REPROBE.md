# Generic Ratio LoRA Merging & Dedicated Paired Loop-Invariant Re-Probing Guide (v0.6.1)

[日本語ガイドはこちら (LORA_MERGE_AND_REPROBE.ja.md)](LORA_MERGE_AND_REPROBE.ja.md)

This guide documents the end-to-end workflow for merging a Hugging Face PEFT LoRA adapter (e.g., a Japanese-tuned Attention/SSM QLoRA) into any compatible **Qwen4-35B-A3B** GGUF at a controlled uniform or layer-wise ratio, and then re-extracting a dedicated **Paired Loop-Invariant `v0.5.0+` probe** and conditional `lm_head`.

All scripts use only Python + `numpy` (no `torch`, `safetensors`, or `gguf` package required) and are licensed under **Apache-2.0**.

---

## 1. Choosing a merge scale

For Self Clean v2 (one epoch, rank 16), start at `--scale 0.65` on standard and SC117 bases. The comparison did not cover every scale and profile. For stronger style adapters, try `0.50` on standard bases and `0.35` on previously tuned bases. Saving to BF16 rounds the merged weights.

---

## 2. Two Technical Pitfalls Solved by `merge/merge_lora_gguf.py`

### A. Qwen4 Gated DeltaNet (GDN / SSM) Head Permutation
In Qwen4-35B-A3B, GGUF stores Gated DeltaNet value/gate channels in `(v_per_k=2, n_k_heads=16, head_dim=128)` order, whereas Hugging Face PEFT LoRA weights (`linear_attn.in_proj_qkv`, `linear_attn.in_proj_z`, `linear_attn.out_proj`) are stored in `(n_k_heads=16, v_per_k=2, head_dim=128)` order.

`merge/merge_lora_gguf.py` automatically applies the verified `(16, 2, 128) -> (2, 16, 128)` permutation to:
- the `V` slice (`rows [4096:8192]`) of `blk.<L>.attn_qkv.weight` (leaving `Q` and `K` unpermuted),
- all rows of `blk.<L>.attn_gate.weight`, and
- all columns of `blk.<L>.ssm_out.weight`,

while keeping standard `self_attn.*` (`attn_q`, `attn_k`, `attn_v`, `attn_output`) unpermuted and keeping all untouched tensors (`output.weight`, MoE experts, embeddings, norms) **100% byte-identical**.

### B. Avoiding `Q8_0` Grid Collapse via Deterministic Unbiased Stochastic Rounding
When merging a small scaled LoRA delta (`scale = 0.35` or `0.50`) directly onto a tensor that is **already quantized as `Q8_0`** (common in abliterated or community GGUFs where Attention/SSM weights are `Q8_0` and no BF16 master exists):
- Naive round-to-nearest (`--q8-rounding nearest`) rounds sub-half-LSB perturbations back to their original integer, collapsing effective projection ratios $\rho = \frac{\langle W_{\text{new}} - W_{\text{orig}}, \Delta \rangle}{\|\Delta\|_F^2}$ to as low as **`~0.03`**.
- **`--q8-rounding stochastic` (default)** uses deterministic SHA-256-seeded unbiased stochastic rounding (`q = floor(y) + Bernoulli(y - floor(y))`), recovering exact **`~0.350` / `~0.500`** projection ratios across every tensor while preserving **exact original bytes** on any zero-delta block.
- If you also possess a BF16/F32 reference GGUF (e.g., `UD-Q8_K_XL`) and a matching base `Q8_0` GGUF, pass `--bf16-ref` + `--base-q8-ref`: unchanged tensors are merged losslessly from BF16 and quantized once to `Q8_0`, while modified (e.g., abliterated) tensors preserve their unique weights via `Q8_0` stochastic rounding.

---

## 3. Why Dedicated Re-Probing Is Required After Weight Merging

Modifying Attention and Gated DeltaNet weights rotates the hidden-state subspace entering `output_hc` (`h = gr_read(R)`). Across our cross-model measurements, the cosine similarity between a merged/tuned model's optimal Japanese probe and the stock base probe drops to **`0.83–0.95`**.

Re-extract the probe after merging and check the measured gates for that build.

---

## 4. End-to-End 5-Step Workflow

**Fused tensors.** Unsloth and SC117 UD-Q8_K_XL first shards have 30 fused `attn_qkv_gate` layers. For Strata prepare a trunk with `qwen4_split_gguf.py`. Generic builds must retain the original fusion order, MTP, split metadata and matching PLE. The steps below do not convert a trunk back to that format.

### Step 1: Check GGUF + LoRA Compatibility (`--dry-run`)

Target Attention/SSM tensors in `--gguf` must be `BF16`, `F16`, `F32`, or `Q8_0`. GGUFs that quantize Attention/SSM to `Q4_K` / `Q5_K` / `Q6_K` are rejected fail-closed.

```bash
python merge/merge_lora_gguf.py \
  --gguf /path/to/model-trunk40.gguf \
  --lora-dir /path/to/peft-lora-adapter \
  --dry-run
```

Verify `"compatible": true` and `"missing_count": 0`.

### Step 2: Merge LoRA at Uniform or Layer-Wise Ratio (with Automatic Bit-Exact Verification)

**Option A — Standard / Japanese-cleaned GGUF (`--scale 0.50`)**:

```bash
python merge/merge_lora_gguf.py \
  --gguf /path/to/base-ud-q4_k_xl-trunk40.gguf \
  --lora-dir /path/to/peft-lora-adapter \
  --scale 0.50 \
  --out ./merged/qwen4-merged-u50-trunk40.gguf \
  --report-json ./merged/merge_u50_report.json
```

**Option B — Uncensored / Abliterated `Q8_0`-Attention GGUF (`--scale 0.35`, optional hybrid BF16 ref)**:

```bash
python merge/merge_lora_gguf.py \
  --gguf /path/to/uncensored-ud-q4_k_xl-trunk40.gguf \
  --lora-dir /path/to/peft-lora-adapter \
  --scale 0.35 \
  --bf16-ref /path/to/base-ud-q8_k_xl-trunk40.gguf \
  --base-q8-ref /path/to/base-ud-q4_k_xl-trunk40.gguf \
  --out ./merged/qwen4-uncensored-u35-trunk40.gguf \
  --report-json ./merged/merge_u35_report.json
```

*(Omit `--bf16-ref` and `--base-q8-ref` if you do not have a BF16 reference; `--q8-rounding stochastic` is enabled by default and handles direct `Q8_0` merging cleanly.)*

**Option C — Layer-Wise Schedule (e.g., Back-Loaded `0.20` / `0.80`)**:

```bash
python merge/merge_lora_gguf.py \
  --gguf /path/to/base-ud-q8_k_xl-trunk40.gguf \
  --lora-dir /path/to/peft-lora-adapter \
  --layer-scales "0-19:0.20,20-39:0.80" \
  --out ./merged/qwen4-merged-b2080-trunk40.gguf
```

Check the JSON output: `"all_checked_targets_bit_exact": true` and `"untouched_byte_identical": true`.
To re-audit an existing merged file at any time, run `--verify-only --base-gguf <base> --gguf <merged> ...`.

### Step 3: Pack for Strata (Strata Users Only)

```bash
python /path/to/strata/terminal/tools/iq_pack.py \
  --gguf ./merged/qwen4-merged-u50-trunk40.gguf \
  --out ./merged/pack_u50 \
  --compat-bf16
```

Only merge directly into shards that pass the compatibility check.

### Step 4: Extract a Dedicated Paired Loop-Invariant (`lp=1` & `lp=2`) Probe

Ensure no other GPU inference server is running, then run `head/extract_probe.py`:

```bash
python head/extract_probe.py \
  --extract \
  --gguf ./merged/qwen4-merged-u50-trunk40.gguf \
  --out-prefix ./merged/probe_v050_merged_u50_loop_inv \
  --tokenizer-dir ./merged/pack_u50/tokenizer \
  --strata-terminal /path/to/strata/terminal \
  --strata-exe /path/to/strata.exe \
  --pack ./merged/pack_u50 \
  --ple-gguf /path/to/qwen4-ple-00002-of-00002.gguf \
  --expert-profile /path/to/expert_profile.bin \
  --loop-adapter /path/to/Loop.safetensors \
  --dump-dir ./merged/tmp_r_dumps \
  --enforce-gates
```

- Omit `--loop-adapter` if you only need a single-pass (`lp=1`) probe.
- With `--enforce-gates`, the command fails closed unless all quality gates pass (`auroc_ja_vs_think >= 0.99`, `code_in_ja_p95 <= 0.50`, `ja_pass_diff_median <= 0.05`).
- You can safely delete `./merged/tmp_r_dumps/*.bf16` once `.npz` / `.bin` / `_report.json` are written.

### Step 5: Build the Dedicated Conditional Head & Launch

**For Strata (`--native-head-gguf`, recommended `--profile novel` for prose/fiction or `--profile coding` for code/agents)**:

```bash
python head/build_conditional_head.py \
  --gguf ./merged/qwen4-merged-u50-trunk40.gguf \
  --probe ./merged/probe_v050_merged_u50_loop_inv.npz \
  --profile novel \
  --extract-cond-head-gguf ./merged/output-head-v050-merged-u50-novel-loop-inv.gguf
```

**For `llama.cpp` / Ollama / LM Studio (Full-GGUF patch or Rank-1 F32 LoRA)**:

```bash
python head/build_conditional_head.py \
  --gguf ./merged/qwen4-merged-u50-00001-of-00002.gguf \
  --probe ./merged/probe_v050_merged_u50_loop_inv.npz \
  --profile novel \
  --out-full-gguf ./merged/patched/qwen4-merged-u50-00001-of-00002.gguf
```

### Runtime Configuration Checklist

- **CVEC**: Keep **OFF** by default (`v0.5.0+` paired heads do not need CVEC).
- **Sampling**: Use official Qwen4 Thinking settings: `temperature=1.0, top_p=0.95, top_k=20, min_p=0.0, presence_penalty=0.0, repetition_penalty=1.0`.
- **Strata `model_name` & `aliases`**: Keep `model_name` as the official Strata model ID (e.g. `qwen4-35b-a3b-ud-q4_k_xl` or `qwen4-35b-a3b-ud-q8_k_xl`) so `--loop-adapter` / `--loop-passes` are preserved, and put your custom name in `"aliases": ["merged-u50-v050-novel"]`.
- **Thinking Budget**: Keep `reasoning_budget_tokens: 0` (unlimited) for deep audits on balanced `u50`/`u35`/`u65` merges, or set a cap (e.g. `4096`–`16384`) if using models prone to overthinking.
- **Strata `0.1.94` + BF16 PLE + DFlash2**: For everyday `lp=1` serving, `drafting: "dflash2"` (`--spec 6`) paired with `BF16 PLE` offers top speed and stability (mutually exclusive with `qwen4_loop` `lp=2`). `Strata 0.1.94` supports both Step 4 `--dump-hidden` probe extraction and `quant_quality.py` benchmarking directly.
- **Unsloth Dynamic 3.5 Compatibility**: Both `merge_lora_gguf.py` (all 130 native `BF16` / `Q8_0` Attention/SSM projections) and `build_conditional_head.py` (`BF16` / `Q8_0` / `Q6_K` `output.weight`) work directly on Unsloth Dynamic 3.5 (updated 2026-12-28) without code changes.
- **Fused vs. Separated Shard-1 GGUFs**: If a distributed shard-1 GGUF uses fused QKV tensors, first run Strata's `qwen4_split_gguf.py` to produce the separated 130-tensor `trunk40.gguf` before Steps 1–2.
