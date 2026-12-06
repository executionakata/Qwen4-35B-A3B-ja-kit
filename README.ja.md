# Qwen4-35B-A3B-ja-kit（日本語ガイド）

[English README](README.md) · **[ビルド済み成果物（Hugging Face: `executionakata/Qwen4-35B-A3B-ja-kit`）](https://huggingface.co/executionakata/Qwen4-35B-A3B-ja-kit)**

**Qwen4-35B-A3B**（および互換トークナイザの Qwen 系モデル）の外国語混入を完全遮断し、日本語の推論・コーディング・長編執筆品質を引き上げるためのオープンソース（**Apache-2.0**）ツールキットです。**Strata**・**llama.cpp**・**Ollama**・**LM Studio**・**vLLM**・各種 OpenAI 互換サーバーで利用できます。

## 背景と解決する課題

`Qwen/Qwen4-35B-A3B` を日本語で運用する場合（特に OpenCode などのコーディングエージェントでコンテキストの大半が英語コードやツール定義になる環境）、素のままだと以下の多言語崩壊・混入が発生します：

- **簡体字・非JIS漢字の混入**（`这是`, `对于`, `啥`, `构`, `无`, `间`, `特征`, `最后`）
- **中国語由来の不自然な語彙・JIS第2水準の稀少簡体字**（`有的`, `好的`, `批量`, `并`, `档`, `它`, `日志`, `返回`, `破坏`）
- **キリル文字・ハングルの突発的混入**（`автор`, `루프`, `허용`, `차단`, `리턴`）
- **日本語小説・散文への不自然な英単語混入**

### 2つの補完的な抑止方式（v0.3.0 新機能）

1. **実行時オーバーヘッドゼロの `output.weight` 厳密ゼロ化（`head/patch_lm_head_ja.py`）— *v0.3.0 新規***：
   - `output.weight` のうち `ja-strict` 禁止対象 **50,822 行** のみを厳密に `0x00` バイト化（重み `0.0` → ロジット厳密 `0.0`）し、残り **197,498 行** はビット完全一致（`max |Δz| = 0.0`）のまま無傷で保持します。
   - **Strata 向け（`--native-head-gguf`）**：約4秒で **417 MB の単独ヘッド GGUF**（`output-head-ja-strict-q6_k.gguf`）を生成。**Strata 本体のソースパッチ不要**でアップデート後もそのまま動作し、Unsloth `UD-IQ4_XS` / `UD-Q4_K_S` / `UD-Q4_K_XL` の3量子化すべてで共用できます（3種の元 `output.weight` が SHA-256 `3aca187e...` で完全一致することを実測確認済）。
   - **llama.cpp / Ollama / LM Studio 向け**：任意の Qwen4 GGUF（`Q6_K`, `Q8_0`, `Q5_K`, `Q4_K`, `F16`, `BF16`, `F32`, `IQ4_XS`, `IQ4_NL`, `MXFP4`）をストリーミング直接パッチ（`--out` / `--in-place`）可能。
2. **実行時 `logit_bias`（`ban/generate_ban_list.py`）＋ Gram-Schmidt 直交化 Control Vector（`cvec/qwen4_ja_project_gs.gguf`）**：
   - 長編日本語小説向けの英語散文ソフト抑制（`ja-novel` `-5.0`）や、リクエスト単位の動的 ON/OFF（`"logit_bias": {}`）を行いたい場合に最適です。

> [!WARNING]
> **推奨モデル量子化（フルスタック運用は `UD-Q4_K_S` 以上）に関する注意**: 本ツールキットのフル構成（`CVEC` + `ja-strict` / ゼロ化ヘッド + Thinking モード + 公式 `Loop.safetensors`）は、**`UD-Q4_K_S` 以上の量子化モデル（`UD-Q4_K_S` / `UD-Q4_K_XL` / `Q8_0` 等）** へ適用してください。`UD-Q4_K_S` 未満の低ビット量子化（`UD-IQ4_XS` 等）では量子化誤差と `CVEC` / `Loop2` が干渉し、長文プロンプトで **`<think>` 内の思考ループ（反復暴走）** が発生する可能性があります（計50ランの実測でも、`UD-IQ4_XS` は `loop_passes=2` で思考ループが発生した一方、`UD-Q4_K_S` は **30/30（100%）思考ループゼロ** で完走しています）。※ なお `UD-IQ4_XS` で `CVEC` / `Loop2` を使わず **`head_zero` 単体のみ** 適用する場合は、非禁止トークンのロジットが元モデルとビット完全一致（`max |Δz| = 0.0`）のまま動作します。あわせて、Thinking モードでは必ず公式モデルカード推奨サンプリング（`temperature=1.0, top_p=0.95, top_k=20, min_p=0.0`）を使用してください。

> [!CAUTION]
> **ゼロ化 `output.weight` ヘッド利用時のサンプラー要件**: 厳密ゼロ化では禁止トークンのロジットが厳密に `0.0` になります（符号反転リスクゼロ）。全6セグメント×4文脈長の計24点全語彙 float32 生ロジット実測で **`min(z_(20)) = +7.33`**・**`min(z_(64)) = +5.85`** を確認しており、**`top_k <= 64`（公式既定 `top_k=20` 含む）下では禁止トークンの採用確率は厳密に `0.000000%`** です（Strata は内部的に常に `top_k <= 64` で打ち切ります）。一方 `llama.cpp` / Ollama / LM Studio で **`top_k=0` かつ `min_p=0.0` の両方を無効化すると**、低確信位置で 50,822 個の `z=0.0` 行が最大 `9.12%`（平均 `0.50%`）の残余確率を持ち得ます。必ず **`top_k=20`（公式推奨）** または `min_p >= 0.01` を有効にしてください。

## 主な検証結果（v0.3.0）

1. **50,822 語 `output.weight` 厳密ゼロ化の完全検証（`UD-Q4_K_XL`, `quant_quality.py` 5,994 位置・実行時 `logit_bias` 完全オフ）**：
   - **生ロジット完全一致証明**：24 点全語彙ダンプで禁止 1,219,728 要素の `max |z| = 0.0`、非禁止 4,739,952 要素の元ヘッドとの差分 **`max |Δz| = 0.0`（ビット完全一致）**。
   - **全 5,994 位置で Top-1 一致率 `100.00%`**（`head_zero` vs `no_ja`、および `head_zero_cvec` vs `ja_cvec`）、`code`/`docs` KL **`0.00000`**、**Top-1 / Top-20 / Top-64 への禁止語侵入 `0 / 5,994`**。
   - **日本語小説 PPL 過去最良を更新**：`37.734`（`no_ja`）→ `37.294`（`head_zero`, `-0.440`）→ **`37.006`**（`head_zero + CVEC`, **`-0.728`**）。外国語流出は **`0.000 / 1k tok`**、実推論 Thinking + Loop2（4,096 tok・簡体字挑発プロンプト含）でも **外国語流出 `0`**。
2. **実戦コード監査 50 ラン（入力 17K〜41K トークン・実ソース照合ブラインド採点）**：
   - **`UD-Q4_K_S` + `CVEC` + `ja-strict` + 公式 `Loop.safetensors` (`loop_passes=2`) が過去最高 `95 / 100`**（`loop1=84` vs `loop2=95`, **`+11点`**、10/10 完走、思考ループ `0`、外国語流出 `0`）。素の `no-ja`（`91/100`・簡体字78＋ハングル16流出）と `ja-tech -2.5`（`83/100`）の双方を上回りました。
3. **コーディング用途で `ja-strict` が `ja-tech (-2.5)` に圧勝した理由**：
   - `STRATA_LOGPOS`（5,994 位置）解析により、`ja-tech (-2.5)` は `code` の英語確率質量を `-13.5%`、`agent` を `-14.8%` 削っていた一方、**`ja-strict`** は外国語混入を **`0.000 / 1k tok`** へ遮断しつつ `code` / `agent` の英語確率分布を **`100.0%` 無傷** で保持します。
4. **Thinking モードは必ず公式モデルカード推奨サンプリングを使うこと**：`temperature=1.0, top_p=0.95, top_k=20, min_p=0.0, presence_penalty=0.0, repetition_penalty=1.0`。冷たい設定（`temperature=0.6` / `min_p=0.06`）は長文 `<think>` 中の反復ループを誘発します。

## 同梱コンポーネント

| パス | 概要 |
| --- | --- |
| `head/patch_lm_head_ja.py` | **NEW (v0.3.0)**：外部依存ゼロの Python CLI。`output.weight` の `ja-strict` 50,822 行を厳密ゼロ化。Strata `--native-head-gguf` 用 417 MB 単独ヘッド抽出（`--extract-head-gguf`）、`llama.cpp`/Ollama/LM Studio 用 GGUF 直接パッチ（`--out` / `--in-place`）、検証モード（`--verify-only`）を搭載。 |
| `ban/generate_ban_list.py` | 外部依存ゼロの Python CLI。`vocab.json` / `tokenizer.json` / `.gguf` から `logit_bias.json`・`logit_bias_pairs.json`・`ban_ids.txt`・`audit_report.json` を自動生成（`ja-strict` / `ja-novel` / `ja-tech`）。 |
| `cvec/qwen4_ja_project_gs.gguf` / `cvec/extract_and_build_cvec.py` | Apache-2.0 自作対比データ（`cvec/contrastive_ja_v1.json`）から構築した Gram-Schmidt 直交化 `project` モード Control Vector（314 KB、GGUF v3）。`code` Top-1 一致率 `98.7%`（`KL 0.0042`）を保ちつつ日本語 PPL を改善。 |
| `configs/strata_native_head_example.json` | **NEW (v0.3.0)**：`--native-head-gguf` を使った **Strata ソースパッチ不要** の設定例。 |
| `configs/strata_sampling_example.json` | `default_logit_bias_file.patch` 経由で `ja-strict` / `ja-novel` を切り替える Strata 設定例。 |
| `patches/strata/default_logit_bias_file.patch` | Strata 向け `sampling.logit_bias_file` 対応パッチ（小説向け `ja-novel` 等で実行時 `logit_bias` を使う場合のみ必要）。 |
| `patches/strata/loop_adapter_qwen4.patch` | Qwen4-35B-A3B 向け C++/CUDA `loop_adapter` 移植パッチ（本家 Strata `v0.2.26` 以降は公式 Loop に標準対応）。 |
| `benchmarks/prompts_v1.json` / `benchmarks/opencode_ja_eval.py` | 4カテゴリ20問の日本語品質・専門用語保持・能力回帰ベンチマーク。 |
| `configs/opencode_system_prompt_ja.md` | Qwen4 の `3:1` GDN/QSA ハイブリッド構造向け末尾アンカー日本語指示テンプレート。 |

## クイックスタート

```bash
git clone https://github.com/executionakata/Qwen4-35B-A3B-ja-kit.git
cd Qwen4-35B-A3B-ja-kit
```

### 方式A（推奨・オーバーヘッドゼロ）：`output.weight` 厳密ゼロ化

#### 1. Strata — 417 MB 単独ヘッド利用（Strata 本体パッチ不要！）

Hugging Face（[`executionakata/Qwen4-35B-A3B-ja-kit`](https://huggingface.co/executionakata/Qwen4-35B-A3B-ja-kit)）からビルド済み `strata/output-head-ja-strict-q6_k.gguf` をダウンロードするか、手元の GGUF から約4秒で生成できます。Unsloth `UD-IQ4_XS` / `UD-Q4_K_S` / `UD-Q4_K_XL` の3量子化すべてで共用できます：

```bash
python head/patch_lm_head_ja.py \
  --gguf /path/to/qwen4-35b-a3b-ud-q4_k_xl-trunk40.gguf \
  --preset ja-strict \
  --extract-head-gguf ./output-head-ja-strict-q6_k.gguf

# 韓国語（ハングル）・ロシア語（キリル文字）を残し、簡体字のみ止めたい場合は --preset ja-zh-only（25,435語）
# または --keep-hangul / --keep-cyrillic を指定できます：
python head/patch_lm_head_ja.py \
  --gguf /path/to/qwen4-35b-a3b-ud-q4_k_xl-trunk40.gguf \
  --preset ja-zh-only \
  --extract-head-gguf ./output-head-ja-zh-only-q6_k.gguf

# 整合性検証（50,822 行が厳密に 0x00 であることを確認）
python head/patch_lm_head_ja.py \
  --gguf ./output-head-ja-strict-q6_k.gguf \
  --vocab-source /path/to/qwen4-35b-a3b-ud-q4_k_xl-trunk40.gguf \
  --preset ja-strict \
  --verify-only
```

Strata の設定 JSON で `--native` の**後ろ**に `--native-head-gguf /path/to/output-head-ja-strict-q6_k.gguf` を追記し、`cvec/qwen4_ja_project_gs.gguf:0.8`（`L34..38`）および `Q8_0` PLE と組み合わせて起動します（`configs/strata_native_head_example.json` 参照）。

#### 2. llama.cpp (`llama-server`) / Ollama / LM Studio — GGUF 直接パッチ＋標準 CVEC

```bash
# 1. 新規 GGUF へストリーミング出力（推奨：元ファイル無傷、非禁止行・他テンソルはビット完全一致）
python head/patch_lm_head_ja.py \
  --gguf /path/to/Qwen4-35B-A3B-UD-Q4_K_S-00001-of-00002.gguf \
  --preset ja-strict \
  --out /path/to/Qwen4-35B-A3B-UD-Q4_K_S-ja-strict-00001-of-00002.gguf

# （ハングル・キリル文字を残す場合は --preset ja-zh-only、上書きする場合は --in-place --yes-in-place）

# 2. llama.cpp で公式 Thinking サンプリング＋標準 GGUF Control Vector と併用起動：
llama-server \
  -m /path/to/Qwen4-35B-A3B-UD-Q4_K_S-ja-strict-00001-of-00002.gguf \
  --control-vector-scaled cvec/qwen4_ja_project_gs.gguf 0.8 \
  --control-vector-layer-range 34 38 \
  --temp 1.0 --top-p 0.95 --top-k 20 --min-p 0.0
```

※ 分割 GGUF の場合、`output.weight` はシャード1（`00001-of-00002.gguf`）に含まれます。Ollama / LM Studio ではパッチ済みシャード1をシャード2と同じフォルダで読み込み、推論時は必ず `top_k=20`（公式既定）または `min_p >= 0.01` を有効にしてください（`llama.cpp` の CVEC は既定で `add` モードのため、まずは CVEC なしまたは強度 `0.5–0.8` から試すのがおすすめです）。

### 方式B：実行時 `logit_bias` 生成（長編小説向け `ja-novel` 等）

```bash
# コーディング / OpenCode / コード監査向け（50,822語ハード禁止・英語思考無干渉）
python ban/generate_ban_list.py \
  --source /path/to/Qwen4-35B-A3B-UD-Q4_K_S-00001-of-00002.gguf \
  --preset ja-strict \
  --out-dir ./ban_qwen4_ja_strict

# 日本語小説・長編執筆向け（ja-strict + 英語散文 -5.0 ソフト抑制）
python ban/generate_ban_list.py \
  --source /path/to/Qwen4-35B-A3B-UD-Q4_K_S-00001-of-00002.gguf \
  --preset ja-novel \
  --out-dir ./ban_qwen4_ja_novel
```

### テスト・ベンチマーク実行

```bash
# ユニットテスト（日本語保護＋GGUFヘッドゼロ化往復検証 10/10 PASS）
python -m unittest discover -s tests -v

# 20問日本語品質ベンチマーク
python benchmarks/opencode_ja_eval.py \
  --base-url http://127.0.0.1:8080/v1 \
  --model qwen4-35b-a3b \
  --prompts benchmarks/prompts_v1.json \
  --out results_patched.json
```

## 用途別ベスト構成まとめ

| 用途 | 量子化 | Control Vector | 外国語抑止 | 公式 `Loop.safetensors` | サンプリング |
| --- | --- | --- | --- | --- | --- |
| **日常コーディング / OpenCode** | `UD-Q4_K_XL` または `UD-Q4_K_S`（+ `Q8_0 PLE`） | `qwen4_ja_project_gs.gguf:0.8` (L34..38) | **`--native-head-gguf`**（または `ja-strict` `logit_bias`） | `loop_passes=1`（既定） | 公式モデルカード推奨（`top_k=20`） |
| **深層コード監査 / 設計レビュー** | `UD-Q4_K_XL` または `UD-Q4_K_S`（+ `Q8_0 PLE`） | `qwen4_ja_project_gs.gguf:0.8` (L34..38) | **`--native-head-gguf`**（または `ja-strict` `logit_bias`） | **`loop_passes=2`** | 公式モデルカード推奨（`top_k=20`） |
| **長編日本語小説執筆** | `UD-Q4_K_XL` または `UD-Q4_K_S`（+ `Q8_0 PLE`） | `qwen4_ja_project_gs.gguf:0.8` (L34..38) | **`ja-novel` (`-5.0`)** `logit_bias`（`--native-head-gguf` 併用可） | **`loop_passes=2`** | 公式モデルカード推奨（必要に応じ `reasoning_budget_tokens: 8192`） |

## ライセンス

[Apache License, Version 2.0](LICENSE)
