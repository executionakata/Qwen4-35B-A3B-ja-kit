# 汎用 LoRA 比率マージ ＆ 専用 Paired Loop-Invariant 再プローブ手順ガイド（v0.6.1）

[English Guide (LORA_MERGE_AND_REPROBE.md)](LORA_MERGE_AND_REPROBE.md)

本ガイドは、Hugging Face PEFT 形式の LoRA アダプタ（日本語特化 Attention/SSM QLoRA 等）を任意の互換 **Qwen4-35B-A3B** GGUF へ**任意の均一比率または層別スケジュール**でマージし、マージ後のモデル専用に **Paired Loop-Invariant `v0.5.0+` プローブ**と条件付き `lm_head` を再構築する手順をまとめたものです。

全スクリプトは Python 標準ライブラリ＋`numpy` のみ（`torch` / `safetensors` / `gguf` ライブラリ不要）で動作し、**Apache-2.0** で公開されています。

---

## 1. 比率の選び方

Self Clean v2（1 epoch、rank 16）では通常版・SC117 版とも `--scale 0.65` を推奨開始値とします。全条件の直接比較は未実施です。文体への影響が強いアダプタでは通常版 `0.50`、調整済みモデル `0.35` から試してください。BF16 への書き戻しでは丸めが生じます。

---

## 2. `merge/merge_lora_gguf.py` が解決する 2 つの技術的落とし穴

### A. Qwen4 Gated DeltaNet（GDN / SSM）ヘッド並べ替え
Qwen4-35B-A3B では、GGUF 側の Gated DeltaNet Value / Gate チャンネルは `(v_per_k=2, n_k_heads=16, head_dim=128)` 順で格納されているのに対し、Hugging Face PEFT LoRA（`linear_attn.in_proj_qkv`, `linear_attn.in_proj_z`, `linear_attn.out_proj`）は `(n_k_heads=16, v_per_k=2, head_dim=128)` 順で学習されています。

`merge/merge_lora_gguf.py` は検証済みの `(16, 2, 128) -> (2, 16, 128)` 並べ替えを自動適用します：
- `blk.<L>.attn_qkv.weight` の `V` スライス（行 `[4096:8192]` のみ並べ替え、`Q`/`K` は無変換）
- `blk.<L>.attn_gate.weight` の全行
- `blk.<L>.ssm_out.weight` の全列

一方、`self_attn.*`（`attn_q`, `attn_k`, `attn_v`, `attn_output`）は並べ替えず、非対象テンソル（`output.weight`、imatrix 量子化済み MoE エキスパート、埋め込み、Norm 等）は **100% バイト同一**のまま保持します。

### B. 決定論的・不偏ストキャスティック丸めによる `Q8_0` 格子崩壊の防止
すでに `Q8_0` 量子化されたテンソル（無検閲・コミュニティ配布 GGUF の Attention/SSM 層で BF16 原本が無い場合）に対し、`scale = 0.35` や `0.50` の微小 LoRA 差分をそのまま足し戻す場合：
- 通常の最近接丸め（`--q8-rounding nearest`）では、`0.5 * d` 未満の差分がほぼ元の整数へ吸い戻され、実効射影比 $\rho = \frac{\langle W_{\text{new}} - W_{\text{orig}}, \Delta \rangle}{\|\Delta\|_F^2}$ が **`~0.03` まで縮退**します。
- **既定の `--q8-rounding stochastic`** では、`(tensor_name, scale)` の SHA-256 をシードとする決定論的・不偏ストキャスティック丸め（`q = floor(y) + Bernoulli(y - floor(y))`）を適用し、全テンソルで理論値通りの **`~0.350` / `~0.500`** 射影比を回復します（かつ差分 `0` のブロックは元バイトを完全無変更で保持）。
- BF16/F32 参照 GGUF（例：`UD-Q8_K_XL`）と対応するベース `Q8_0` GGUF が手元にある場合は、`--bf16-ref`＋`--base-q8-ref` を併用することで、ベースと一致するテンソルは BF16 無劣化経路から 1 回だけ `Q8_0` 量子化し、モデル固有の改変テンソル（無検閲化済み層等）は `Q8_0` ストキャスティック丸めで固有重みを保全できます。

---

## 3. なぜマージ後に専用の再プローブが必要なのか

Attention / Gated DeltaNet の重みをマージすると、`output_hc` に入る隠れ状態 `h = gr_read(R)` の部分空間が回転します（実測ではマージ／無検閲モデルの最適プローブとベースプローブのコサイン類似度が **`0.83–0.95`** まで変化します）。

マージ後にプローブを再抽出し、各ゲートの測定値を確認してください。

---

## 4. エンドツーエンド 5 ステップ手順

**結合形式に注意。** Unsloth と SC117 の UD-Q8_K_XL 第1シャードは30層の `attn_qkv_gate` が結合されています。Strata 用には `qwen4_split_gguf.py` で trunk を準備してください。汎用版では元の結合順序、MTP、分割メタデータと対応する PLE が必要です。以下の手順は trunk を汎用版に戻す処理を含みません。

### Step 1：GGUF と LoRA の適合性チェック（`--dry-run`）

対象となる Attention/SSM テンソルが `BF16` / `F16` / `F32` / `Q8_0` であることを事前確認します（`Q4_K` / `Q5_K` / `Q6_K` 量子化テンソルは Fail-Closed で検出されます）。

```bash
python merge/merge_lora_gguf.py \
  --gguf /path/to/model-trunk40.gguf \
  --lora-dir /path/to/peft-lora-adapter \
  --dry-run
```

出力 JSON で `"compatible": true` および `"missing_count": 0` を確認してください。

### Step 2：均一比率または層別スケジュールで LoRA マージ（bit-exact 自動検証付き）

**パターン A — 標準・日本語クリーン系 GGUF（`--scale 0.50`）**：

```bash
python merge/merge_lora_gguf.py \
  --gguf /path/to/base-ud-q4_k_xl-trunk40.gguf \
  --lora-dir /path/to/peft-lora-adapter \
  --scale 0.50 \
  --out ./merged/qwen4-merged-u50-trunk40.gguf \
  --report-json ./merged/merge_u50_report.json
```

**パターン B — 無検閲・Abliterated 系 `Q8_0` GGUF（`--scale 0.35`・任意でハイブリッド BF16 参照）**：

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

*(BF16 参照が手元にない場合は `--bf16-ref` / `--base-q8-ref` を省略してください。既定の `--q8-rounding stochastic` により `Q8_0` 単体でも高精度にマージできます。)*

**パターン C — 層別スケジュール（例：後半層重点 `0.20` / `0.80`）**：

```bash
python merge/merge_lora_gguf.py \
  --gguf /path/to/base-ud-q8_k_xl-trunk40.gguf \
  --lora-dir /path/to/peft-lora-adapter \
  --layer-scales "0-19:0.20,20-39:0.80" \
  --out ./merged/qwen4-merged-b2080-trunk40.gguf
```

JSON 出力で `"all_checked_targets_bit_exact": true` と `"untouched_byte_identical": true` が返ることを確認します。既存マージ済みファイルの事後監査には `--verify-only --base-gguf <元GGUF> --gguf <マージ済GGUF> ...` が使えます。

### Step 3：Strata パック作成（Strata 利用時）

```bash
python /path/to/strata/terminal/tools/iq_pack.py \
  --gguf ./merged/qwen4-merged-u50-trunk40.gguf \
  --out ./merged/pack_u50 \
  --compat-bf16
```

配布シャードへの直接マージは適合確認に成功した場合のみ行えます。

### Step 4：専用 Paired Loop-Invariant（`lp=1` & `lp=2`）プローブ抽出

他に GPU 推論サーバーが起動していないことを確認し、`head/extract_probe.py` を実行します：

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

- `lp=1` のみで良い場合は `--loop-adapter` を省略します。
- `--enforce-gates` により、品質ゲート（`auroc_ja_vs_think >= 0.99`, `code_in_ja_p95 <= 0.50`, `ja_pass_diff_median <= 0.05`）をすべて満たさない場合は保存せず非ゼロ終了します。
- `.npz` / `.bin` / `_report.json` の出力完了後、`./merged/tmp_r_dumps/*.bf16` は削除して問題ありません。

### Step 5：専用条件付きヘッド生成 ＆ 起動設定

**Strata 向け（`--native-head-gguf`、創作・日本語文章は `--profile novel`、コーディング・エージェントは `--profile coding`）**：

```bash
python head/build_conditional_head.py \
  --gguf ./merged/qwen4-merged-u50-trunk40.gguf \
  --probe ./merged/probe_v050_merged_u50_loop_inv.npz \
  --profile novel \
  --extract-cond-head-gguf ./merged/output-head-v050-merged-u50-novel-loop-inv.gguf
```

**`llama.cpp` / Ollama / LM Studio 向け（Full-GGUF パッチ）**：

```bash
python head/build_conditional_head.py \
  --gguf ./merged/qwen4-merged-u50-00001-of-00002.gguf \
  --probe ./merged/probe_v050_merged_u50_loop_inv.npz \
  --profile novel \
  --out-full-gguf ./merged/patched/qwen4-merged-u50-00001-of-00002.gguf
```

### 運用設定チェックリスト

- **CVEC**：既定 **OFF**（`v0.5.0+` 条件付きヘッド単独で運用）。
- **サンプリング**：公式 Qwen4 Thinking 推奨値 `temperature=1.0, top_p=0.95, top_k=20, min_p=0.0, presence_penalty=0.0, repetition_penalty=1.0`。
- **Strata `model_name` と `aliases`**：`--loop-adapter` / `--loop-passes` が自動除去されないよう、`model_name` は公式名（`qwen4-35b-a3b-ud-q4_k_xl` / `qwen4-35b-a3b-ud-q8_k_xl` 等）のまま維持し、識別名は `"aliases": ["merged-u50-v050-novel"]` に記載してください。
- **思考予算**：バランス良好な `u50`/`u35`/`u65` マージの深い監査では `reasoning_budget_tokens: 0`（無制限）、思考過長になりやすいモデルでは `4096`–`16384` の上限設定を推奨します。
- **Strata `0.1.94`＋BF16 PLE＋DFlash2 併用**：`lp=1` の日常推論では `drafting: "dflash2"`（`--spec 6` 等）＋`BF16 PLE` が高速・高安定です（`qwen4_loop` `lp=2` と DFlash2 は排他）。`Strata 0.1.94` は `--dump-hidden` プローブ採取（Step 4）および `quant_quality.py` 計測の双方にそのまま対応しています。
- **Unsloth Dynamic 3.5 互換性**：`merge_lora_gguf.py`（130 本のネイティブ `BF16` / `Q8_0` Attention/SSM 射影）および `build_conditional_head.py`（`BF16` / `Q8_0` / `Q6_K` `output.weight`）はいずれも Unsloth Dynamic 3.5（2026-12-28 更新）へ無改造で対応します。
- **配布シャード GGUF の結合形式に関する注意**：配布第 1 シャード GGUF が結合 QKV 形式の場合は、先に Strata の `qwen4_split_gguf.py` で分離済み `trunk40.gguf`（130 本の Attention+GDN テンソル）へ変換してから Step 1〜2 を実行してください。
