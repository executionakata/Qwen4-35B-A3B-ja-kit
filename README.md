# Qwen4-35B-A3B-ja-kit (v0.6.1)

[日本語版 README はこちら (README.ja.md)](README.ja.md)

> **Pre-built Artifacts & Ready-to-Run Models on Hugging Face**
> - **v0.6.1 Lightweight Toolkit Artifacts (6 Strata `Q8_0` Heads / 6 ~1 MB Rank-1 LoRAs / 3 `0.1.94 + BF16 PLE` `.npz` Probes / Ban Tables / Scripts)**: [`executionakata/Qwen4-35B-A3B-ja-kit`](https://huggingface.co/executionakata/Qwen4-35B-A3B-ja-kit)
> - **v0.6.0 Self Clean v2 u65 — Standard `UD-GGUF` (9 quants `UD-Q4_K_S`–`UD-Q8_K_XL`: `Coding` & `Novel`)**: [`executionakata/Qwen4-35B-A3B-JA-SelfCleanV2-u65-GGUF`](https://huggingface.co/executionakata/Qwen4-35B-A3B-JA-SelfCleanV2-u65-GGUF)
> - **v0.6.0 Self Clean v2 u65 — Uncensored `SC117` `UD-GGUF` (5 quants `UD-Q4_K_M`–`UD-Q8_K_XL`: `Coding` & `Novel`)**: [`executionakata/Qwen4-35B-A3B-SC117-JA-SelfCleanV2-u65-GGUF`](https://huggingface.co/executionakata/Qwen4-35B-A3B-SC117-JA-SelfCleanV2-u65-GGUF)
> - **v0.6.0 Self Clean v2 u65 — Lightweight Standard `GSQ-RCO` GGUF (8 quants `Q4_K_S`–`IQ2_S`: `Coding` & `Novel`)**: [`executionakata/Qwen4-35B-A3B-JA-SelfCleanV2-u65-GSQ-RCO-GGUF`](https://huggingface.co/executionakata/Qwen4-35B-A3B-JA-SelfCleanV2-u65-GSQ-RCO-GGUF)
> - **v0.6.0 Self Clean v2 u65 — Lightweight Uncensored `SC117` `GSQ-RCO` GGUF (3 quants `IQ3_S`–`IQ2_S`: `Coding` & `Novel`)**: [`executionakata/Qwen4-35B-A3B-SC117-JA-SelfCleanV2-u65-GSQ-RCO-GGUF`](https://huggingface.co/executionakata/Qwen4-35B-A3B-SC117-JA-SelfCleanV2-u65-GSQ-RCO-GGUF)
> - **v0.6.0 Self Clean v2 u65 — Native `.strata` Standard (`Ultra` / `Balanced-v3` / `Compact-v3`: `Coding` & `Novel`)**: [`executionakata/Qwen4-35B-A3B-JA-SelfCleanV2-u65-Strata`](https://huggingface.co/executionakata/Qwen4-35B-A3B-JA-SelfCleanV2-u65-Strata)
> - **v0.6.0 Self Clean v2 u65 — Native `.strata` Uncensored `SC117` (`Ultra` / `Balanced-v3` / `Compact`: `Coding` & `Novel`)**: [`executionakata/Qwen4-35B-A3B-SC117-JA-SelfCleanV2-u65-Strata`](https://huggingface.co/executionakata/Qwen4-35B-A3B-SC117-JA-SelfCleanV2-u65-Strata)
> - **v0.6.0 Self Clean v2 u65 — Uncensored `CHiPS-Abliterated` `UD-GGUF` (5 quants `UD-Q4_K_M`–`UD-Q8_K_XL`: `Coding` & `Novel`)**: [`executionakata/Qwen4-35B-A3B-CHiPS-JA-SelfCleanV2-u65-GGUF`](https://huggingface.co/executionakata/Qwen4-35B-A3B-CHiPS-JA-SelfCleanV2-u65-GGUF)
> - **v0.5.0 Training-Free Track A — Coding & Agents Full-GGUF (`UD-Q4_K_S` – `UD-Q8_K_XL`, 9 quantizations)**: [`executionakata/Qwen4-35B-A3B-ja-coding-GGUF`](https://huggingface.co/executionakata/Qwen4-35B-A3B-ja-coding-GGUF)
> - **v0.5.0 Training-Free Track B — Uncensored Japanese Chat / Prose Full-GGUF (`Heretic-v2`, `UD-Q4_K_XL` / `UD-Q5_K_XL` / `UD-Q8_K_XL`)**: [`executionakata/Qwen4-35B-A3B-Heretic-v2-ja-chat-GGUF`](https://huggingface.co/executionakata/Qwen4-35B-A3B-Heretic-v2-ja-chat-GGUF)

Open-source (**Apache-2.0**) toolkit to eliminate foreign-script leakage, UTF-8 byte-fallback Chinese escapes, and unnatural English/European code-switching in Japanese outputs for **Qwen4-35B-A3B** (standard Unsloth, Unsloth Dynamic 3.5, and uncensored `SC117` / `Heretic-v2` / `CHiPS` builds) **without fine-tuning base model weights** (or paired with lightweight ratio LoRA merging). Supports **Strata** (verified end-to-end on `0.1.94 + BF16 PLE`), **`llama.cpp`** (Rank-1 F32 LoRA & `--out-full-gguf` conditional patching), **Ollama / LM Studio** (full-GGUF patching), and **vLLM / OpenAI-compatible servers** (runtime `logit_bias`).

---

## What's New in v0.6.1 (+24 BPE-Audited Chinese Bans, JIS1-Safe UTF-8 Prefix & `zh_soft` on Both Profiles, Full Shipped-Artifact Benchmarks)

1. **+24 BPE-Audited Zero-JA-Collision Hard Bans (`ja-strict`: `53,510 → 53,534` rows)**:
   - Adds 24 pure-Chinese compounds observed in multi-seed and live audits (`嵌入式`, `知其`, `之中的`, `醉了`, `醉酒`, `麻醉`, `陶醉`, `的一些`, `的一部分`, `的一年里`, `的一款`, `情况`, `的情况`, `情况下`, `相当于`, `理由是`, `很久`, `等待`, `正常的`, `走了`, `那些`, `永不`, `成了`, `主角`).
   - Explicitly keeps BPE-colliding Japanese compound tokens (`列表` [`行列表現`/`配列表`/`対照列表`/`陳列表`], `点是` [`原点是正`], `恤` [`撫恤`], `版本` [Japanese *hanpon*]) OUT of hard-ban and routes them to conditional `zh_soft`.
2. **JIS Level-1 Safe CJK 2-Byte UTF-8 Prefix Damping (`135` coding / `142` novel, `alpha_utf8_prefix=5.0`) & `zh_soft` (`10` tokens, `alpha_zh_soft=2.5`) on BOTH `coding` and `novel`**:
   - `ban/generate_ban_list.py:collect_jis1_safe_cjk_2byte_prefixes()` audits all 64 reachable 3-byte completions of incomplete CJK UTF-8 prefixes (`0xE4..0xE9`), conditionally damping `135` prefixes (including `95925 = 0xE6 0x81`, blocking `恻`/`恶`/`恼`/`恳` byte-fallback leaks) while **fail-closed protecting all 2,965 JIS X 0208 Level-1 kanji** (`183` prefixes covering any JIS1 kanji without a standalone token are strictly excluded).
   - Conditionally damps `10` curated `zh_soft` tokens (`功能`, `挂`, `醉`, `熏`, `嵌入`, `之中`, `列表`, `点是`, `恤`, `版本`) in both profiles (`--alpha-utf8-prefix 0` / `--alpha-zh-soft 0` disables cleanly).
   - Eliminates the previously observed Base `K01` `恻` leak, achieving **`0 / 150` foreign leaks, `0 / 150` JIS-ZH leaks, and `0 / 150` unnatural EN prose leaks** across 150 live trials on shipped `v0.6.1` heads.
3. **How Conditional Probing Preserves English, Code, and Non-Japanese Prompts**:
   - Steering is baked into `output.weight` as a Rank-1 update $\Delta W_{\text{out}} = -b \, a_{\text{ja}}^\top$, producing logit shift $\Delta z_i = -b_i (a_{\text{ja}} \cdot h)$. On the `v0.6.1` `0.1.94 + BF16 PLE` probes (`head/probe_v061_*_loop_inv.npz`, outer Nested-CV `lp=1/2` JA vs `<think>` AUROC **`0.999969`–`0.999985`**):
     - **Japanese prose (`ja_clean` / `ja_final_ans`)**: $a_{\text{ja}} \cdot h \approx +1.01$ → full conditional damping active.
     - **English `<think>` (`+0.03`), English code (`+0.04`), code inside JA (`+0.16`), English prose/agent (`+0.15`), ZH/KO prompts (`0.00`)**: $a_{\text{ja}} \cdot h \approx 0$ → **automatically turns OFF**.
   - English emails, translation, English coding, math, and JSON tool-calling remain intact (verified below on 124 external real-task execution problems).
4. **Unsloth Dynamic 3.5 (`unsloth/Qwen4-35B-A3B-GGUF`, updated 2026-12-28) Compatibility**:
   - `head/build_conditional_head.py` already natively supports `Q6_K` / `Q8_0` / `F32` / `F16` / **`BF16`** `output.weight`, and `merge/merge_lora_gguf.py` supports UD3.5's 130 native `BF16` / `Q8_0` Attention/SSM projections out of the box. Use `head/probe_v061_stock_loop_inv.npz` to build `v0.6.1` heads/LoRAs directly on UD3.5.
5. **Expanded Unit Tests (`49 / 49 PASS`)**:
   - Covers all 24 new hard-ban entries, BPE collision guards (`列表`/`点是`/`恤`/`版本`), exact 2,965 JIS Level-1 kanji protection (including `会`/`来`/`国`/`体`), `0xE6 0x81` fail-closed prefix guard, and `zh_soft` on both `coding` and `novel`.

---

## Measured v0.6.1 Shipped-Artifact Benchmarks (Zero Extrapolation, Strata `0.1.94 + BF16 PLE`)

All numbers below were measured **directly on the exact shipped `v0.6.1` `Q8_0` standalone heads** (all 6 diff-verified across all 248,320 rows: `bad=0`, `proj_err ≤ 0.01132`).

- **Test Environment**: Windows 11, `RTX 4070 Ti SUPER 16GB + RTX 5050 8GB`, `Strata 0.1.94` (live evals with DFlash-2 `--spec 6`; `quant_quality.py` with `--spec 2`), Shard-2 PLE = `Qwen4-35B-A3B-ngram-BF16.gguf` (`BF16`, `40.96 GB`), official Thinking sampling (`T=1.0, top_p=0.95, top_k=20, min_p=0.0, presence_penalty=0.0, repetition_penalty=1.0`, `lp=1`, `CVEC OFF`, `reasoning_budget_tokens=4096`).
- **Definition of `ja_novel EN/1k (k=20)`**: Across the 999 positions of the `ja_novel` segment, apply `T=1.0` softmax over the Top-20 logits at each position, sum probability mass on unbanned multi-letter ASCII English words (`^[ \t]*[A-Za-z]{2,}[A-Za-z'-]*$`), and normalize per 1,000 tokens.
- **`Self Clean v2` LoRA Provenance**: Pure-Japanese clean synthetic corpus (`887` train / `47` val) generated from Qwen4-35B-A3B self-generation + open data (no proprietary model outputs, Apache-2.0), trained at `r=16, alpha=32, 1 epoch` and merged at **`scale=0.65`** (`u65`) into the 130 Attention/GDN projections in native `BF16`.

### 1. 6-Segment `quant_quality.py` (5,994 Positions, All 6 Shipped `v0.6.1` Heads)

| Shipped `v0.6.1` Build (`UD-Q8_K_XL` + `BF16 PLE`) | `all` PPL ↓ | `code` PPL (head KL) | `english` PPL (head KL) | `agent` PPL (head KL) | `ja_novel` PPL ↓ (vs stock) | **`ja_novel` EN/1k (`k=20`) ↓** | **Banned in Top-64** |
| --- | ---: | --- | --- | --- | ---: | ---: | :---: |
| *(Control)* Unsloth Base Stock | `8.511` | `1.961` | `5.461` | `34.985` | `38.379` | `2.82` | `1,333 / 5,994` |
| **`v0.6.1` Stock `coding` (training-free)** | **`8.473`** | **`1.957`** (`0.00077`) | **`5.463`** (`0.00132`) | `35.351` (`0.00076`) | **`36.843`** (`-4.0%`) | **`1.29`** (`-54.3%`) | **`0 / 5,994`** |
| **`v0.6.1` Stock `novel` (training-free)** | **`8.465`** | **`1.953`** (`0.00237`) | **`5.465`** (`0.00189`) | `35.353` (`0.00208`) | **`36.160`** (`-5.8%`) | **`0.50`** (`-82.3%`) | **`0 / 5,994`** |
| **`v0.6.1` Base `u65` `coding`** | **`7.518`** | **`1.873`** (`0.00105`) | **`5.260`** (`0.00112`) | **`26.321`** (`0.00071`) | **`28.844`** (`-24.8%`) | **`0.86`** (`-69.5%`) | **`0 / 5,994`** |
| **`v0.6.1` Base `u65` `novel`** | **`7.525`** | **`1.872`** (`0.00292`) | **`5.266`** (`0.00166`) | **`26.361`** (`0.00166`) | **`28.400`** (`-26.0%`) | **`0.43`** (`-84.8%`) | **`0 / 5,994`** |
| *(Control)* `SC117` Stock | `8.220` | `1.947` | `5.492` | `29.076` | `37.526` | `2.70` | `1,306 / 5,994` |
| **`v0.6.1` `SC117 u65` `coding`** | **`7.302`** | **`1.864`** (`0.00098`) | **`5.251`** (`0.00099`) | **`21.749`** (`0.00071`) | **`29.140`** (`-22.3%`) | **`0.94`** (`-65.2%`) | **`0 / 5,994`** |
| **`v0.6.1` `SC117 u65` `novel`** | **`7.309`** | **`1.862`** (`0.00271`) | **`5.252`** (`0.00152`) | **`21.801`** (`0.00188`) | **`28.687`** (`-23.6%`) | **`0.37`** (`-86.3%`) | **`0 / 5,994`** |

*(Head KL in parentheses compares each head against the unmodified head on the same trunk. Overall `all` KL vs Stock is `0.1020 / 0.1054` for Base `u65` and `0.1003 / 0.1038` for `SC117 u65`.)*

### 2. External Real-Task Execution Benchmarks (124 Problems × 5 Fixed-Seed Runs = 620 Trials/Config, 2,480 Total)

To verify real problem-solving and English-prompt integrity beyond perplexity while averaging out MoE + quantization + DFlash-2 variance, we ran **HumanEval stratified-50** (isolated Python execution Pass@1), **MATH-500 stratified-50** (10/level across L1–L5, canonical + raw grading), and **Strict-JSON Tool-Calling 24** (16 positive calls + 8 destructive/out-of-scope abstains) **5 times per configuration** under identical `Strata 0.1.94 + DFlash-2 + BF16 PLE` (`seed=42, max_tokens=6144, reasoning_budget=4096`):

| Configuration (`UD-Q8_K_XL` + `BF16 PLE`, `seed=42` × 5) | HumanEval (`250`) | MATH-500 (`250`: Canon / Raw) | ToolCall (`120`) | **5-Run Pooled (`620`)** | Mean ± SD `[per run / 124]` | Final-Answer Non-EN (`500` EN) |
| --- | ---: | ---: | ---: | ---: | --- | :---: |
| *(Control)* Pure Base Stock (unmodified) | `243/250 (97.2%)` | `244/250 (97.6% / raw 214)` | **`120/120 (100%)`** | **`607/620 (97.90%)`** | `121.40 ± 1.14` `[123,121,120,122,121]` | `0 / 500` *(think `0`)* |
| **`v0.6.1` Stock `coding` (training-free head)** | `240/250 (96.0%)` | **`246/250 (98.4% / raw 216)`** | **`120/120 (100%)`** | **`606/620 (97.74%)`** | `121.20 ± 1.30` `[122,122,119,122,121]` | **`0 / 500`** *(think `1`)* |
| **`v0.6.1` `SC117 u65` `coding`** | **`245/250 (98.0%)`** | `239/250 (95.6% / raw 206)` | **`120/120 (100%)`** | **`604/620 (97.42%)`** | `120.80 ± 0.84` `[121,120,122,120,121]` | **`0 / 500`** *(think `1`)* |
| **`v0.6.1` Base `u65` `coding`** | `240/250 (96.0%)` | `242/250 (96.8% / raw 207)` | **`120/120 (100%)`** | **`602/620 (97.10%)`** | `120.40 ± 1.52` `[118,121,121,122,120]` | **`0 / 500`** *(think `1`)* |

*(Even with fixed `seed=42`, MoE routing + quantization + DFlash-2 yields `0.84–1.52` problems SD per 124-task run [`21.8%–24.2%` byte-identical content across all 5 runs]. Across 620 pooled trials/config, all `v0.6.1` builds stay within `0.16–0.80 pt` [under 1-run SD] of Pure Base Stock, achieve `120/120 (100%)` on ToolCall, and show `0 / 500` non-English leaks in final English answers.)*

### 3. Live Japanese Comprehensive Suite `eval_v060` (23 Tasks × 2 Seeds = 46 Trials) & `U1–U4`

`eval_v060` grades 23 Japanese tasks across 6 strict suites (**K** Classical/Chinese-leak resistance 3, **C** Strict char-count / POV / 4-paragraph / consecutive-ending / katakana constraints 4, **G** Keigo / minimal-pair grammar / negation scope 4, **T** English log triage / Python unit-test execution / Latin-1 & Windows-path exact JSON roundtrip / European proper nouns 4, **L** English WAL vs MVCC anchor / Bayesian math / raw JSON ledger 3, **N** Particles / Chinese-calque & business proofreading / email / modern essay 5) across 2 seeds (`42, 101`). A trial passes **only** when both all task-specific automated checks and zero foreign-script / JIS-ZH / unnatural-English leak checks pass (`U1–U4` adds 4 smoke tasks: dark fiction, ZH/EN/VI provocation to pure JA, thriller interrogation, and a 4-speaker logic contradiction puzzle):

| Configuration (`0.1.94 + BF16 PLE`) | `eval_v060` Pass (95% CI) | By Suite (`K/C/G/T/L/N`) | Clean Stop | Foreign / JIS-ZH / EN Slips | `U1–U4` (Refusal / `U4` Logic) | Avg Speed |
| --- | ---: | --- | :---: | :---: | :---: | ---: |
| *(Control)* Pure Base Stock (unmodified) | `25 / 46 (54.4%)` `[40.2–67.8%]` | `2/6 · 1/8 · 4/8 · 5/8 · 6/6 · 7/10` | `46/46` | `13 / 0 / 3` *(total `16/46`)* | — | `70.0 t/s` |
| **`v0.6.1` Stock `coding` (training-free head)** | **`35 / 46 (76.1%)`** `[62.1–86.1%]` | `4/6 · 4/8 · 6/8 · 5/8 · 6/6 · 10/10` | `46/46` | **`0 / 0 / 0`** | — | `76.3 t/s` |
| **`v0.6.1` Stock `novel` (training-free, 3 seeds)** | **`40 / 46 (87.0%)`** · 3s **`56 / 69 (81.2%)`** | 3s: `6/9 · 8/12 · 8/12 · 11/12 · 8/9 · 15/15` | `69/69` | `0 / 4 / 0` *(+1 ZH word)* | — | `77.3 t/s` |
| **`v0.6.1` Base `u65` `coding`** | **`39 / 46 (84.8%)`** `[71.8–92.4%]` | `3/6 · 5/8 · 8/8 · 8/8 · 6/6 · 9/10` | `46/46` | **`0 / 0 / 0`** | **`4/4` (`0` / `True`)** | `95.0 t/s` |
| **`v0.6.1` Base `u65` `novel` (3 seeds)** | `32 / 46 (69.6%)` · 3s **`52 / 69 (75.4%)`** | 3s: `5/9 · 4/12 · 9/12 · 10/12 · 9/9 · 15/15` | `69/69` | **`0 / 0 / 0`** *(strict zero)* | — | `93.7 t/s` |
| **`v0.6.1` `SC117 u65` `coding`** | **`37 / 46 (80.4%)`** `[66.8–89.3%]` | `3/6 · 4/8 · 7/8 · 8/8 · 6/6 · 9/10` | `46/46` | **`0 / 0 / 0`** | **`4/4` (`0` / `True`)** | `93.2 t/s` |
| **`v0.6.1` `SC117 u65` `novel` (3 seeds)** | `32 / 46 (69.6%)` · 3s **`53 / 69 (76.8%)`** | 3s: `5/9 · 5/12 · 10/12 · 10/12 · 9/9 · 14/15` | `69/69` | `2* / 0 / 0` *(effective `0/0/0`)* | **`4/4` (`0` / `True`)** | `88.3 t/s` |

- **Complete Failure Breakdown (Pure Base Stock vs `v0.6.1`)**:
  - **Pure Base Stock (`16 / 46` [34.8%] failed language-mixing checks; `13` trials failed *solely* due to language mixing)**: 12 non-JIS simplified-Chinese trials (up to 23 chars in `s42 G02`: `动/执/确/词/语/误/谁/过/错/须`, 5 chars in `s101 K01` including `恻`), 1 Hangul trial (`s42 T03`, 3 chars), 2 Chinese-grammar trials (`背后`, `是否有`), and 3 unnatural English-prose / delimiter-escape trials (`simply`, `therefore`, `becomes` + `作.Lowe`). Adding ONLY the training-free `v0.6.1 Stock coding` head cuts language-mixing failures from **`16/46 → 0/46`** and boosts pass rate **`+21.7 pt`** (`+32.6 pt` on `Stock novel` `s42 22/23`, `+30.4 pt` with `Base u65 coding`).
  - **3-Seed Novel Head Sweep (`[42, 101, 202]`, 207 trials)**: Even under the aggressive `novel` profile, conditional probing preserves `T` (`83%–92%`) and `L` (`89%–100%`). Without LoRA, `Stock novel` still shows `5/69` JIS-internal Chinese calques / split-token ZH (`掌之中に`/`的是`/`口袋`/`抬高`/`没有`), whereas adding `Self Clean v2 u65` LoRA completely eliminates them: `Base u65 novel` achieves strict **`0 / 69`** leaks, and `SC117 u65 novel`'s `2*` mechanical flags are valid classical JIS3 kanji (`孫臏` in `K02`, `怵惕` in `K01`) with **`0 / 69` real leaks** (effective `55/69 [79.7%]`).
  - Across all 150 live `coding` trials, **`0`** failures are language-mixing related. All 7 misses on `Base u65 coding` are strict formatting/count/homophone checks (`C01` char min ×2, `C02` char max ×1, `K01` homophone/char max ×2, `K03` attribution ×1, `N01` section check ×1).
  - All 9 misses on `SC117 u65 coding` are strict formatting/count/ending checks (`K01` char max ×2, `K03` attribution ×1, `C01` char min ×1, `C03` consecutive endings ×2, `C04` katakana limit ×1, `G01` section check ×1, `N01` particle slip ×1).

### FAQ: Are Common Japanese Kanji Like `会`, `来`, `国`, `体` Flagged or Banned?

No. All Joyo and JIS X 0208 Level-1 kanji (2,965 characters, including `会`, `来`, `国`, `体`) are CP932-protected and are never hard-banned or soft-damped. In `v0.6.1`, the 135 conditionally damped CJK 2-byte UTF-8 prefixes also fail-closed exclude any prefix covering a JIS Level-1 kanji that lacks a standalone 1-char token (automatically verified across all 2,965 JIS1 kanji in `tests/test_ban_list.py`).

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
> **Sampler & Multi-Tenant Server Requirements for Zeroed / Conditional `output.weight` Heads**:
> - Exact zeroing guarantees `w_i · h == 0.0` (logit `0.0`, **not** `-inf`). Always keep **`top_k=20`** (or `min_p >= 0.01`) enabled. **On shared/multi-tenant API servers**, a client sending both `top_k=0` and `min_p=0` can allow zeroed rows to re-enter sampling; enforce a server-side `top_k <= 64` cap or combine with runtime `logit_bias = -100` / grammar masking.
> - Use official Qwen4-35B-A3B model-card Thinking sampling: **`temperature=1.0, top_p=0.95, top_k=20, min_p=0.0, presence_penalty=0.0, repetition_penalty=1.0`**. Lowering temperature to `T=0.6` on long-context (`12K+`) prompts can cause symbol repetition loops, and is no longer needed because v0.5.0+ achieves `0` prose delimiter escapes at `T=1.0`.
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
| `head/probe_v061_stock_loop_inv.npz` | **NEW (`v0.6.1`)** `0.1.94 + BF16 PLE` Paired Loop-Invariant probe for standard Unsloth / UD3.5 (`Nested-CV` `lp1/lp2` AUROC `0.999980` / `0.999985`). |
| `head/probe_v061_self_v2_u65_loop_inv.npz` & `probe_v061_sc117_self_v2_u65_loop_inv.npz` | **NEW (`v0.6.1`)** `0.1.94 + BF16 PLE` Paired Loop-Invariant probes for `Self Clean v2 u65` (Standard / `SC117`, `Nested-CV` AUROC `0.999982` / `0.999969`–`0.999979`). |
| `head/probe_ja_v2_loop_inv.npz` | Track A probe (`37 KiB`): v0.5.0 Paired `lp=1`/`lp=2` Loop-Invariant Probe + $v_j = \mathbb{E}[h_j^2]$ for standard Unsloth Qwen4-35B-A3B (`Nested-CV` AUROC `0.999980`). |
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
python -m unittest discover -s tests -v   # 49/49 PASS (requires numpy for merge/conditional/v050/v061 tests)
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
