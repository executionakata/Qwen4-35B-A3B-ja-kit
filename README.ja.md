# Qwen4-35B-A3B-ja-kit（日本語ガイド）

[English README](README.md) · **[ビルド済み成果物（Hugging Face: `executionakata/Qwen4-35B-A3B-ja-kit`）](https://huggingface.co/executionakata/Qwen4-35B-A3B-ja-kit)**

**Qwen4-35B-A3B**（および互換トークナイザの Qwen 系モデル）において、**ベースモデルの再学習なし**で外国語混入および日本語中の不自然な英単語混入を抑止し、日本語推論・コーディング・長編執筆品質を引き上げるためのオープンソース（**Apache-2.0**）ツールキットです。**Strata**（実機検証済み）・**llama.cpp / Ollama / LM Studio**（GGUF 行ゼロ化＆実験的 Rank-1 LoRA）・**vLLM / OpenAI 互換サーバー**（実行時 `logit_bias`）に対応します。

## なぜ必要か

日本語での利用時（特に OpenCode など英語のソースコード・ツール定義・ログがコンテキストの大半を占める環境）に、素の `Qwen/Qwen4-35B-A3B` は以下の混入を繰り返します：

- **簡体字・非 JIS 漢字の混入**（`这是`, `对于`, `啥`, `构`, `无`, `间`, `特征`, `最后`）
- **中国語文法表現・JIS 第2水準簡体字の混入**（`有的`, `好的`, `批量`, `并`, `档`, `它`, `日志`, `返回`, `破坏`）
- **キリル文字・ハングルの突発混入**（`автор`, `루프`, `허용`, `차단`, `리턴`）
- **日本語回答・小説中の不自然な英単語混入**（中国語遮断後の英語リバウンド含む）

### ベースモデル再学習なしの3つの抑止方式（v0.4.0）

1. **条件付き `output.weight` 編集（$\Delta W_{\text{out}} = b_{\text{en}} a_{\text{ja}}^T$, `head/build_conditional_head.py`）— *Strata 向け最推奨***：
   - 24 系列の自作 Apache-2.0 校正コーパス（`5,763` トークン、`head/calibration_ja_cond_v1.json`）から Qwen4 の `gr_read(R)` `lm_head` 入力上で 5-fold グループ交差検証済み L2 Ridge プローブ（`head/probe_ja_v1.bin`, `8,192 B` / `8 KiB`, 学習時は CVEC なし）を使用：
     - **OOF AUROC**: 全体 `0.99736`、日本語最終回答 vs 英語 `<think>` **`0.99915`**。
     - **平均活性値（$a_{\text{ja}} \cdot h$）**: `ja_final_ans = +1.000`、`en_think = +0.010`、`english_code = -0.018`、`zh_ko_control = +0.057`、`code_in_ja = +0.122`。（※ 線形内積のため $a_{\text{ja}} \cdot h < 0$ では対象英単語に微小な正ブーストが掛かります。非ゼロ活性での微小シフトは、焼込み `cond_a20` の `code_in_ja` で小文字英語行に `0.122 × -2.0 ≈ -0.244` ロジット（外国語行は常時ハードゼロ）、Rank-1 LoRA の `zh_ko_control` で外国語行に `0.057 × -6.0 ≈ -0.342` ロジット程度です。）
   - **Strata 向け単独ヘッド（`--native-head-gguf`, `417,180,896 B` / `397.85 MiB` `output-head-ja-cond-a20-q6_k.gguf`）**：
     - 全 `248,320` 語彙行の内訳：**`50,798` 行の `ja-strict` 厳密ゼロ化** ＋ **`92,234` 行の英語散文条件付き減衰**（小文字 `69,050` 行 `α=2.0`、TitleCase `23,055` 行 `α=0.8`、ALLCAPS 散文拒否リスト `129` 行 `α=2.0`）＋ **`105,288` 行のビット完全維持**（明示保護した技術/コード語 `6,179` 行を**内数**として含み、日本語・`snake_case`・`.py`/`.md`/`.com`・CLI フラグ・数字・記号・不完全 UTF-8・特殊トークンをすべて無変更維持）。
     - **推論時の追加演算オーバーヘッドゼロ・Strata 本体ソースパッチ不要**、Unsloth `UD-IQ4_XS` / `UD-Q4_K_S` / `UD-Q4_K_XL` の 3 量子化で共用可能（元 `output.weight` SHA-256 `3aca187e11ae144e062f7de1a8873b18e18b39c28a31427256e4f8aeafaccdb1` の完全一致を確認済み）。
   - **`llama.cpp` 向け Rank-1 F16 LoRA（`--lora`, `501,216 B` / `0.48 MiB` `qwen4-ja-cond-lora.gguf`）— *Experimental（実験的）***：
     - Rank-1 LoRA（`rank=1, alpha=1.0`, `output.weight.lora_a [2048, 1]`, `output.weight.lora_b [1, 248320]`）で $a_{\text{ja}} \cdot h$ に比例して外国語（`-6.0`）および英語散文（`-2.0 / -0.8`）を条件付き抑制。
     - **ステータス**: GGUF 形式および保存済み FP16 ペイロードから FP32 再構成した $\Delta z$ はユニットテストで検証済み（上流 `llama.cpp v1.1.1` `src/models/qwen4exp.cpp` でも `output.weight` が `build_lora_mm` を通ることを確認済み）ですが、**実機 `llama-server` でのロードおよび実ロジット変化は未検証**です。また英語 `<think>` 中（$a_{\text{ja}} \cdot h \approx 0.01$）の `-6.0` 減衰は約 `-0.06` ロジットにとどまるため、`<think>` 内も含めた完全遮断には下の方式2を使用してください。
2. **純粋 `output.weight` 厳密ゼロ化（`head/patch_lm_head_ja.py`）— *標準ライブラリのみ、`llama.cpp` / Ollama / LM Studio 推奨***：
   - `50,798` 語（韓国語・ロシア語を残す `--preset ja-zh-only` は `25,411` 語）のみを厳密 `0x00` 化し、2010 年改定常用漢字（`剝`, `頰`, `塡`, `𠮟`）・日本語人名/地名/食文化漢字（`麴`, `鷗`, `驒`, `彅`, `𠮷`, `醬`, `麵`）・正当な日本語語彙（`痛点`, `想到`, `知道`）を保護。非禁止ロジットを **100% ビット完全一致（`max |Δz| = 0.0`）**・推論負荷ゼロで保持します。
3. **実行時 `logit_bias`（`ban/generate_ban_list.py`）＋ Strata 専用 Gram-Schmidt Control Vector（`cvec/qwen4_ja_project_gs.gguf`）**：
   - 長編小説での強い英語抑制（`ja-novel -5.0`）、vLLM / OpenAI 互換サーバー、リクエスト単位の動的 ON/OFF（`"logit_bias": {}`）に最適。

## バックエンド別対応表

| バックエンド | 純粋ゼロ化ヘッド (`patch_lm_head_ja.py`) | 条件付き焼込みヘッド (`build_conditional_head.py`) | Rank-1 条件付き LoRA (`qwen4-ja-cond-lora.gguf`) | Strata 射影 CVEC (`qwen4_ja_project_gs.gguf`) | 実行時 `logit_bias.json` (`generate_ban_list.py`) |
| --- | :---: | :---: | :---: | :---: | :---: |
| **Strata (`v0.2.26+`)** | 実機検証済 (`--native-head-gguf`) | **実機検証済 (`--native-head-gguf`, 最推奨)** | 不要（焼込みヘッド使用） | **実機検証済 (`--cvec-mode project` 専用)** | 実機検証済（任意パッチ） |
| **`llama.cpp` (`llama-server`)** | 対応（フル GGUF へ `--out` / `--in-place`） | 形式互換（フル GGUF 統合要） | **Experimental**（形式/数理検証済・実機未検証） | **使用厳禁** *(加算型のためドリフトを増幅)* | 対応（件数上限はサーバー依存） |
| **Ollama / LM Studio** | 対応（フル GGUF へ `--out` / `--in-place`） | 非対応 | 非対応 | **使用厳禁** | クライアント依存 |
| **vLLM / OpenAI API** | 非対応 | 非対応 | 非対応 | 非対応 | 対応（`logit_bias` 上限要確認） |

> [!WARNING]
> **推奨モデル量子化（フルスタック運用は `UD-Q4_K_S` 以上）**: `CVEC` + Thinking + 公式 `Loop.safetensors` を併用するフル構成は **`UD-Q4_K_S` 以上**（`UD-Q4_K_S` / `UD-Q4_K_XL` / `Q8_0`）を使用してください（`UD-IQ4_XS` での `CVEC+Loop2` 併用時は `<think>` ループを確認済。一方 `UD-Q4_K_S` は全 `3` 条件 × `10` ラン = **`30/30`（100%）ループゼロ**）。※ `head_zero` 単体（`CVEC`/`Loop2` なし）は非禁止ロジット完全一致で動作します。Thinking では必ず公式モデルカード推奨サンプリング（`temperature=1.0, top_p=0.95, top_k=20, min_p=0.0`）を使用してください。
>
> **Loop 併用時の注意（`cond_a20` / `CVEC` は `loop_passes=1` 推奨）**: `head/probe_ja_v1.bin`（`cond_a20`）と `cvec/qwen4_ja_project_gs.gguf`（`L34..38`）はいずれも **`loop_passes=1`**（通常シングルパス）の隠れ状態で校正されています。公式 `Loop.safetensors` で `loop_passes=2` を有効化すると最終隠れ状態の分布がずれ、長文日本語での英語条件付き減衰・CVEC の効きが弱まります。`cond_a20`（＋CVEC）運用では **`loop_passes=1`** を推奨します。`loop_passes=2` を重視する場合は、プローブ非依存の純粋ゼロ化ヘッド（`output-head-ja-strict-q6_k.gguf`）または実行時 `ja-strict` `logit_bias` を使用してください（下記セクション3参照）。

> [!CAUTION]
> **ゼロ化ヘッド利用時のサンプラー要件**: 厳密ゼロ化が数学的に保証するのは `w_i · h == 0.0`（ロジット `0.0` であり `-inf` ではない）です。`UD-Q4_K_XL` 上の 24 点全語彙生 float32 実測では `min(z_(20)) = +7.33`・`min(z_(64)) = +5.85 > 0.0` を確認し、`top_k <= 64`（公式 `top_k=20` 含む）下で **Top-64 禁止語侵入 `0 / 5,994`** となりました（Strata は内部的に `top_k <= 64`）。ただし任意の未知入力で正の許可ロジットが `k` 個未満になった場合や、`llama.cpp` / Ollama / LM Studio で **`top_k=0` と `min_p=0.0` を両方無効化**した場合（実測最悪残余質量 `9.12%`）はゼロ化行にも非ゼロ確率が残ります。必ず **`top_k=20`** または `min_p >= 0.01` を有効にしてください（未知入力での無条件ハード遮断には Strata/`llama.cpp` の `logit_bias_pairs.json` `[id, false]` や文法マスクを使用）。

> [!CAUTION]
> **`cvec/qwen4_ja_project_gs.gguf` を `llama.cpp` に渡さないでください**: 同ファイルは **Strata の射影除去モード（`--cvec-mode project`: $h \leftarrow h - s(h \cdot v)v$）専用**に EN/ZH ドリフト方向を向けて構築されています。上流 `llama.cpp` の `--control-vector-scaled FILE:SCALE` は**加算**（$h \leftarrow h + s v$）のみ実装のため、渡すと逆にドリフトが増幅します。

## 依存関係

- **Python 標準ライブラリのみ**: `ban/generate_ban_list.py`、`head/patch_lm_head_ja.py`、`benchmarks/opencode_ja_eval.py`
- **`numpy` が必要**: `head/build_conditional_head.py`、`cvec/extract_and_build_cvec.py`、`tests/test_conditional_head.py`（CVEC 再抽出時は加えて Strata 本体が必要）

## 構成ファイル一覧

| パス | 説明 |
| --- | --- |
| `head/build_conditional_head.py` | 純 NumPy GGML 互換 Q6_K 量子化/逆量子化＋条件付きヘッド生成（$\Delta W_{\text{out}} = b_{\text{en}} a_{\text{ja}}^T$）。Strata 単独ヘッド（`417 MB` / `397.85 MiB`）および `llama.cpp` Rank-1 LoRA（`0.48 MiB`, Experimental）を生成。`numpy` 必須。 |
| `head/probe_ja_v1.bin` & `head/calibration_ja_cond_v1.json` | `8 KiB`（`8,192 B`）2048次元 Ridge プローブ（OOF AUROC `0.99736` / JA vs `<think>` `0.99915`）と 24 系列自作 Apache-2.0 校正コーパス。 |
| `head/patch_lm_head_ja.py` | 依存ゼロ CLI。`ja-strict`（`50,798` 語）/`ja-zh-only`（`25,411` 語）/`--keep-cyrillic`/`--keep-hangul` で `output.weight` を厳密ゼロ化（Strata `--extract-head-gguf`、`llama.cpp`/Ollama/LM Studio `--out`/`--in-place`、`--verify-only`）。 |
| `ban/generate_ban_list.py` | 依存ゼロ CLI。`logit_bias.json` / `logit_bias_pairs.json` / `ban_ids.txt` / `audit_report.json` を生成（`ja-strict`, `ja-zh-only`, `ja-scripts-only`, `ja-strict-plus-extra`, `ja-novel`, `ja-tech`）。 |
| `cvec/qwen4_ja_project_gs.gguf` & `cvec/extract_and_build_cvec.py` | Strata 専用（`--cvec-mode project`）Gram-Schmidt 直交化 Control Vector（`314 KiB` / `321,376 B`, 39 層 `L1..39`）。 |
| `configs/strata_native_head_example.json` | Strata `v0.2.26+` 用・パッチ不要の v0.4.0 `--native-head-gguf` 設定例。 |
| `configs/strata_sampling_example.json` | 実行時 `logit_bias_file`（`ja-strict` / `ja-novel`）設定例。 |
| `configs/opencode_system_prompt_ja.md` | 長文コーディングエージェントのシステムプロンプト末尾用・日本語アンカー。 |
| `patches/strata/default_logit_bias_file.patch` | Strata `v0.2.26` 向け任意パッチ（Strata 標準同梱の `serve/logit_bias.py` を利用して `sampling.logit_bias_file` を追加）。 |
| `benchmarks/prompts_v1.json` & `benchmarks/opencode_ja_eval.py` | 依存ゼロ 20 問自動評価ハーネス（既定 `temp=1.0`, `top_k=20`）。 |

## クイックスタート

```bash
git clone https://github.com/executionakata/Qwen4-35B-A3B-ja-kit.git
cd Qwen4-35B-A3B-ja-kit
```

### 方式 A（Strata 推奨・パッチ不要・推論負荷ゼロ）: 条件付き日本語 `lm_head`

**[Hugging Face](https://huggingface.co/executionakata/Qwen4-35B-A3B-ja-kit)** からビルド済み `strata/output-head-ja-cond-a20-q6_k.gguf` をダウンロードするか、ローカルで生成します（`numpy` 必須）：

```bash
python head/build_conditional_head.py \
  --gguf /path/to/qwen4-35b-a3b-ud-q4_k_xl-trunk40.gguf \
  --probe head/probe_ja_v1.bin \
  --alpha-lower 2.0 --alpha-title 0.8 \
  --extract-cond-head-gguf ./output-head-ja-cond-a20-q6_k.gguf \
  --export-lora-gguf ./qwen4-ja-cond-lora.gguf
```

Strata 設定 JSON の `--native` の**後ろ**に `--native-head-gguf /path/to/output-head-ja-cond-a20-q6_k.gguf` を追記します（`configs/strata_native_head_example.json` 参照）。
- **コーディング／エージェント用途（英語・コード KL 最小）**: `output-head-ja-cond-a20-q6_k.gguf` **単体**（CVEC なし）を推奨。
- **日本語小説・長文散文（`ja_novel` PPL 最小）**: Strata 専用 `--cvec-mode project` で `cvec/qwen4_ja_project_gs.gguf:0.8`（`L34..38`）を併用。

### 方式 B（`llama.cpp` / Ollama / LM Studio）: GGUF 直接行ゼロ化 / 実験的 Rank-1 LoRA

```bash
# llama.cpp / Ollama / LM Studio 推奨（標準ライブラリのみ・非禁止ロジット完全一致）:
# Unsloth 2分割 GGUF では `00001-of-00002.gguf` に `output.weight` と `tokenizer.ggml.tokens` の両方が
# 格納されています（`00002-of-00002.gguf` は `per_layer_token_embd.weight` 専用）。別ディレクトリへ同名出力します：
mkdir -p ./patched_model
python head/patch_lm_head_ja.py \
  --gguf /path/to/Qwen4-35B-A3B-UD-Q4_K_S-00001-of-00002.gguf \
  --preset ja-strict \
  --out ./patched_model/Qwen4-35B-A3B-UD-Q4_K_S-00001-of-00002.gguf
# （その後 00002-of-00002.gguf を ./patched_model/ へコピー/シンボリックリンクして第1シャードを起動。
#  `output.weight` と語彙が別シャードにあるカスタム分割では `--vocab-source <語彙側シャード>` を追加。
#  韓国語・ロシア語を残す場合は --preset ja-zh-only（25,411語）または --keep-hangul / --keep-cyrillic）

# Experimental（llama-server）: 0.48 MiB Rank-1 条件付き LoRA（project_gs CVEC は併用厳禁！）
# ※ 形式・FP16 算術はユニットテスト済みですが、実機 llama-server ロードは未検証です。
#   利用する llama.cpp が別アーキテクチャ名を要求する場合は `--lora-arch <arch>` で再生成してください。
llama-server \
  -m /path/to/Qwen4-35B-A3B-UD-Q4_K_S-00001-of-00002.gguf \
  --lora /path/to/qwen4-ja-cond-lora.gguf \
  --temp 1.0 --top-p 0.95 --top-k 20 --min-p 0.0
```

### 方式 C: 実行時 `logit_bias` 生成（`ja-novel -5.0` や vLLM 向け）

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

### ユニットテスト実行

```bash
python -m unittest discover -s tests -v   # 19/19 PASS（test_conditional_head.py のみ numpy 要）
```

## 実測ベンチマーク結果

### 1. Strata `quant_quality.py` 5,994 位置評価（`UD-Q4_K_XL`, `kv=fp16`, 実行時 `logit_bias` 完全オフ）

Strata 同梱の `terminal/tools/quant_quality.py` で 6 セグメント（各 `999` 位置、計 `5,994` 位置）を計測。`Top-1` / `KL` は素の `UD-Q4_K_XL` (`no_ja`) との一致度、`Top-64 禁止語侵入` は `ja-strict` 禁止語が Top-64 内に現れた位置数です。

| 条件 | `code` Top-1 / KL | `english` Top-1 / KL / PPL | `agent` Top-1 / KL | `ja_novel` PPL | Top-64 禁止語侵入 (位置 / 5,994) | `ja_novel` 英語/1k (`T=1, k=20`) |
| --- | --- | --- | --- | ---: | :---: | ---: |
| `UD-Q4_K_XL` (`no_ja`) `[REF]` | `100.00%` / `0.00000` | `100.00%` / `0.00000` / `5.538` | `100.00%` / `0.00000` | `37.734` | `1,344` | `2.54` |
| `v0.3.0 head_zero` | `100.00%` / `0.00000` | `100.00%` / `0.00000` / `5.538` | `100.00%` / `0.00021` | `37.294` (`-1.17%`) | **`0`** | `2.58` |
| `v0.3.0 head_zero + CVEC` | `98.70%` / `0.00419` | `91.89%` / `0.02788` / `5.866` | `94.39%` / `0.05020` | `37.006` (`-1.93%`) | **`0`** | `2.65` |
| **`v0.4.0 cond_a20`（単体・コーディング推奨）** | **`99.30%` / `0.00097`** | **`97.80%` / `0.00150` / `5.534`** | **`99.50%` / `0.00065`** | **`36.273` (`-3.87%`)** | **`0`** | **`1.11` (`-56.3%`)** |
| **`v0.4.0 cond_a20 + CVEC`（散文・小説推奨）** | `98.50%` / `0.00467` | `92.19%` / `0.03029` / `5.882` | `94.49%` / `0.05114` | **`35.993` (`-4.61%`)** | **`0`** | **`1.16` (`-54.3%`)** |

### 2. 公開標準日本語ベンチマーク（サブセット評価、`UD-Q4_K_XL` + `Q8_0 PLE`, 実行時 `logit_bias` 完全オフ）

全量ではなく**サブセット**による評価です：JGLUE `JCommonsenseQA v1.1` 検証セット先頭 **`200 / 1,119` 問**（0-shot greedy、`+1` 問＝`0.50%` は標準誤差 `±1.68%` の範囲内）、`ELYZA-tasks-100` 先頭 **`25 / 100` 問**（公式 Thinking `T=1.0, top_p=0.95, top_k=20`, ペアシード、独自混入・小文字英語スリップ集計であり人手品質採点ではありません）。※ 初期 v0.4.0 `cond_a20` ヘッドでの計測値（24漢字・コード拡張子保護修正前）。

| 条件 | JGLUE `JCommonsenseQA v1.1` (`200/1,119`, greedy) | `ELYZA-tasks-100` (`25/100`) 外国語混入タスク（全体 / 回答部） | `ELYZA-25` 外国語文字数（全体 / 回答部） | `ELYZA-25` 英語小文字スリップ（日本語専用24問） | 速度 |
| --- | ---: | :---: | :---: | :---: | ---: |
| Stock (`no_ja`) | `188 / 200` (`94.00%`) | `25 / 25` / `7 / 25` | `1,362` / `13` | `1 / 24` (`1`語) | `76.5 tok/s` |
| `v0.3.0 head_zero` | `189 / 200` (`94.50%`) | **`0 / 25` / `0 / 25`** | **`0` / `0`** | `5 / 24` (`7`語) | **`79.4 tok/s`** |
| **`v0.4.0 cond_a20 + CVEC`** | `189 / 200` (`94.50%`) | **`0 / 25` / `0 / 25`** | **`0` / `0`** | **`1 / 24` (`1`語: スマートウォッチ課題の `watch`、人手確認で自然)** | `72.7 tok/s` |

### 3. 実戦複数ファイルコード監査 50 ラン（`v0.2.5` 実行時 `logit_bias` スタック）

`v0.2.5` 実行時 `logit_bias` + Strata `CVEC` + 公式 `Loop.safetensors` での 50 ラン評価（5 条件 × 5 監査 17K〜41K 入力 × `loop1`/`loop2`、`v0.4.0 cond_a20` ではなく実行時 `logit_bias` 構成の実測値）。`UD-Q4_K_S` 全 3 条件（`3 × 10 = 30` ラン）で **`30 / 30`（100%）** 完走・ループゼロを達成。

| 量子化 | 日本語スタック（`v0.2.5` 実行時 `logit_bias`） | `loop_passes=1` | `loop_passes=2`（公式 Loop） | Loop2 差分 | 完走率 | 外国語流出（`non-JIS / JIS2 / Cyr / Hangul`） |
| --- | --- | ---: | ---: | ---: | :---: | --- |
| **`UD-Q4_K_S`** | **`ja-strict` + `CVEC`** | **`84 / 100`** | **`95 / 100`** | **`+11 pts`** | **10 / 10** | **`0 / 0 / 0 / 0`** |
| `UD-Q4_K_S` | なし (`no-ja`) | `80 / 100` | `91 / 100` | `+11 pts` | 10 / 10 | L1: `43/1/0/10` (`54`), L2: `35/1/0/6` (`42`) — **計 `96` 件** |
| `UD-Q4_K_S` | `ja-tech (-2.5)` + `CVEC` | `76 / 100` | `83 / 100` | `+7 pts` | 10 / 10 | `0 / 0 / 0 / 0` |
| `UD-IQ4_XS` | なし (`no-ja`) | `80 / 100` | `81 / 100` | `+1 pt` | 10 / 10 | L1: `34/2/0/2` (`38`), L2: `23/1/2/5` (`31`) — 計 `69` 件 |
| `UD-IQ4_XS` | `ja-tech (-2.5)` + `CVEC` | `81 / 100` | `68 / 100` | `-13 pts` | 9 / 10 *(1ループ)* | `0 / 0 / 0 / 0` |

## ライセンス・第三者表記

- 本リポジトリ内のスクリプト・設定・プローブ・自作校正/評価ファイルは **[Apache License, Version 2.0](LICENSE)** で公開しています。
- ベースモデル重み（`Qwen/Qwen4-35B-A3B`、Unsloth GGUF 量子化）、推論エンジン（`Strata`, `llama.cpp`）、公開データセット（`JGLUE / JCommonsenseQA`, `elyza/ELYZA-tasks-100`）は、それぞれの原ライセンスに従います。
