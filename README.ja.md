# Qwen4-35B-A3B-ja-kit（日本語ガイド）

[English README](README.md)

**Qwen4-35B-A3B**（および互換トークナイザの Qwen 系モデル）の日本語出力を安定化し、推論・コーディング・長編執筆品質を引き上げるためのオープンソース（**Apache-2.0**）ツールキットです。**Strata**・**llama.cpp**・**vLLM**・各種 OpenAI 互換サーバーで利用できます。

## 背景と解決する課題

`Qwen/Qwen4-35B-A3B` を日本語で運用する場合（特に OpenCode などのコーディングエージェントでコンテキストの大半が英語コードやツール定義になる環境）、素のままだと以下の多言語崩壊・混入が発生します：

- **簡体字・非JIS漢字の混入**（`这是`, `对于`, `啥`, `构`, `无`, `间`, `特征`, `最后`）
- **中国語由来の不自然な語彙・JIS第2水準の稀少簡体字**（`有的`, `好的`, `批量`, `并`, `档`, `它`, `日志`, `返回`, `破坏`）
- **キリル文字・ハングルの突発的混入**（`автор`, `루프`, `허용`, `차단`, `리턴`）
- **日本語小説・散文への不自然な英単語混入**

本ツールキットは、`lm_head` の重みを破壊的にゼロ化することなく（Qwen4 は最終 `RMSNorm` なしで `hyper_connection_mixer` が `lm_head` に直結するため危険）、**`logit_bias` + Gram-Schmidt 直交化 Control Vector (`CVEC`) + 適切なサンプリング / 量子化 / 公式 Loop の組み合わせ** によって外国語混入を完全遮断しつつ、英語 `<think>` 推論・コーディング能力を 100% 維持します。

> [!WARNING]
> **推奨モデル量子化（`UD-Q4_K_S` 以上）に関する注意**: 本ツールキット（`CVEC` + `logit_bias`、特に Thinking モードや公式 `Loop.safetensors` 併用時）は、**`UD-Q4_K_S` 以上の量子化モデル（`UD-Q4_K_S` / `UD-Q4_K_XL` / `Q8_0` 等）** へ適用してください。`UD-Q4_K_S` 未満の低ビット量子化（`UD-IQ4_XS` 等）では量子化誤差とステアリング・バイアスが干渉し、長文プロンプトで **`<think>` 内の思考ループ（反復暴走）** が発生する可能性があります（計50ランの実測でも、`UD-IQ4_XS` は公式推奨サンプリング下でも `loop_passes=2` で思考ループが発生した一方、`UD-Q4_K_S` は **30/30（100%）思考ループゼロ** で完走しています）。あわせて、Thinking モードでは必ず公式モデルカード推奨サンプリング（`temperature=1.0, top_p=0.95, top_k=20, min_p=0.0`）を使用してください。

## 主な検証結果（v0.2.5）

実戦的な複数ファイル Python / ML / リスク管理 / 運用コード監査5問（入力 17K〜41K トークン・無制限思考・公式モデルカード推奨サンプリング）を **5条件 × 10ラン（計50ラン）** で実測し、実ソースコードと行単位照合のブラインド採点（100点満点）を実施した結果：

1. **`UD-Q4_K_S` + `CVEC` + `ja-strict` + 公式 `Loop.safetensors` (`loop_passes=2`) が過去最高 `95 / 100` を達成**（`loop1=84` vs `loop2=95`, **`+11点`**、10/10 完走、思考ループ `0`、外国語スクリプト流出 `0`）。日本語調整なし `no-ja`（`91/100`・簡体字78＋ハングル16流出）と `ja-tech -2.5`（`83/100`）の双方を上回りました。
2. **コーディング用途で `ja-strict` が `ja-tech (-2.5)` に圧勝した理由**：`STRATA_LOGPOS`（5,994 位置）解析により、`ja-tech (-2.5)` は `code` の英語確率質量を `-13.5%`、`agent` を `-14.8%` 削っていたことが判明。一方 **`ja-strict`** は外国語混入を **`0.000 / 1k tok`** へ完全遮断しつつ、`code` / `agent` の英語確率分布を **`100.0%` 無傷** で保持します。
3. **Thinking モードは必ず公式モデルカード推奨サンプリングを使うこと**：`temperature=1.0, top_p=0.95, top_k=20, min_p=0.0, presence_penalty=0.0, repetition_penalty=1.0`。旧来的な冷たい設定（`temperature=0.6` や `min_p=0.06`）は長文 `<think>` 中の反復ループを誘発します。
4. **量子化 × 公式 `Loop.safetensors` の相性**：公式 `Qwen4-35B-A3B-Loop.safetensors`（`strata_dual_coda_loop_v1`）は K-quant（`UD-Q4_K_S` / `UD-Q4_K_XL`）で **`+7〜+11点`** の明確な精度向上と 100% 完走を示す一方、`UD-IQ4_XS` では2周目で量子化誤差が増幅されます（`+1` / `-13点`）。`UD-Q4_K_XL + CVEC` では日本語小説 PPL も全6条件最良の **`37.423`**（`-0.311`）を記録しました。

## 同梱コンポーネント

| パス | 概要 |
| --- | --- |
| `ban/generate_ban_list.py` | 外部依存ゼロの Python CLI。`vocab.json` / `tokenizer.json` / `.gguf` から `logit_bias.json`・`logit_bias_pairs.json`・`ban_ids.txt`・`audit_report.json` を自動生成。`ja-strict`（コーディング・監査推奨：50,822語ハード禁止・英語ペナルティ0）、`ja-novel`（長編小説推奨：英語散文 `-5.0` ソフト抑制）、`ja-tech`（非コード英語 `-2.5` ソフト抑制）を搭載。 |
| `cvec/qwen4_ja_project_gs.gguf` / `cvec/extract_and_build_cvec.py` | Apache-2.0 自作対比データ（`cvec/contrastive_ja_v1.json`）から構築した Gram-Schmidt 直交化 `project` モード Control Vector（314 KB、GGUF v3）。`code` Top-1 一致率 `98.4–98.7%`（`KL ~0.004`）を保ちつつ日本語 PPL を改善。 |
| `patches/strata/default_logit_bias_file.patch` | Strata（`serve/server.py` + `serve/server_parts/http_api.py`）向けパッチ。設定 JSON に `sampling.logit_bias_file` / `sampling.logit_bias` を追加（初回以降は O(1) キャッシュ、リクエスト側で `"logit_bias": {}` を送れば無効化可）。 |
| `patches/strata/loop_adapter_qwen4.patch` | Qwen4-35B-A3B 向け C++/CUDA `loop_adapter` 移植パッチ（学習済チェックポイント対応 + 実験的 `--loop-training-free` + `--lookup-max-t` 自動クランプ）。※本家 Strata `v0.2.26` 以降は公式 Loop に標準対応しています。 |
| `benchmarks/prompts_v1.json` / `benchmarks/opencode_ja_eval.py` | 4カテゴリ20問の日本語品質・専門用語保持・能力回帰ベンチマーク。 |
| `configs/opencode_system_prompt_ja.md` | Qwen4 の `3:1` GDN/QSA ハイブリッド構造向け末尾アンカー日本語指示テンプレート。 |
| `configs/strata_sampling_example.json` | `Q8_0 PLE` + `CVEC` + 公式 `Loop.safetensors` + `ja-strict` + 公式モデルカード推奨サンプリングの Strata 設定例。 |

## クイックスタート

```bash
git clone https://github.com/executionakata/Qwen4-35B-A3B-ja-kit.git
cd Qwen4-35B-A3B-ja-kit
```

### 1. 日本語向け `logit_bias` リストを生成

`--source` に `vocab.json`、`tokenizer.json`、または GGUF シャード1のいずれかを指定します（Python 標準ライブラリのみで動作）：

```bash
# コーディング / OpenCode / コード監査向け（推奨・英語思考無干渉）
python ban/generate_ban_list.py \
  --source /path/to/Qwen4-35B-A3B-UD-Q4_K_S-00001-of-00002.gguf \
  --preset ja-strict \
  --out-dir ./ban_qwen4_ja_strict

# 日本語小説・長編執筆向け（推奨・英語散文 -5.0 ソフト抑制）
python ban/generate_ban_list.py \
  --source /path/to/Qwen4-35B-A3B-UD-Q4_K_S-00001-of-00002.gguf \
  --preset ja-novel \
  --out-dir ./ban_qwen4_ja_novel
```

`Qwen4-35B-A3B`（語彙数 `248,320`）では `ja-strict` が **50,822 トークン** をハード禁止（`-100.0`）しつつ、JIS 第1・第2水準の正当な日本語・単一バイト/不完全 UTF-8 トークン・特殊制御トークン（`id >= 248044`）・日本語と重複する漢字語（`握手`, `依然`, `所以`, `非常`, `需要`, `可能`, `附近`, `皇后`, `特徴`, `最後`, `几帳面`, `並`, `破壊`, `高坏` 等）を厳格に保護します。

### 2. 推論サーバーへ適用

#### Strata（`Q8_0 PLE` + 公式 `Loop.safetensors` 推奨）

1. Strata リポジトリへパッチを適用：
   ```bash
   git -C /path/to/Strata apply /path/to/Qwen4-35B-A3B-ja-kit/patches/strata/default_logit_bias_file.patch
   ```
2. `configs/strata_sampling_example.json` を参考に、`--ple-gguf`（`Q8_0` PLE）、`--control-vector-scaled`（`cvec/qwen4_ja_project_gs.gguf:0.8`, L34..38, `project`, `per-layer`）、`sampling.logit_bias_file` を設定します。
3. **`sampling` 内で `temperature` / `top_p` / `top_k` / `min_p` を上書きしない**ことで、Strata が Qwen4-35B-A3B 公式モデルカード推奨値を自動適用します。

#### llama.cpp / vLLM / OpenAI 互換サーバー

- 生成された `logit_bias.json`（OpenAI / vLLM 形式）または `logit_bias_pairs.json`（`llama.cpp` `[id, false]` 形式）を読み込みます。
- **Thinking 推奨サンプリング**: `temperature=1.0`, `top_p=0.95`, `top_k=20`, `min_p=0.0`, `presence_penalty=0.0`, `repetition_penalty=1.0`
- **Non-Thinking 推奨サンプリング**: `temperature=0.7`, `top_p=0.8`, `top_k=20`, `min_p=0.0`, `presence_penalty=1.5`, `repetition_penalty=1.0`

### 3. テスト・ベンチマーク実行

```bash
# ユニットテスト（日本語保護インバリアント検証）
python -m unittest discover -s tests -v

# 20問日本語品質ベンチマーク
python benchmarks/opencode_ja_eval.py \
  --base-url http://127.0.0.1:8080/v1 \
  --model qwen4-35b-a3b \
  --prompts benchmarks/prompts_v1.json \
  --out results_patched.json
```

## 用途別ベスト構成まとめ

| 用途 | 量子化 | Control Vector | `logit_bias` | 公式 `Loop.safetensors` | サンプリング |
| --- | --- | --- | --- | --- | --- |
| **日常コーディング / OpenCode** | `UD-Q4_K_XL` または `UD-Q4_K_S`（+ `Q8_0 PLE`） | `qwen4_ja_project_gs.gguf:0.8` (L34..38) | **`ja-strict`** | `loop_passes=1`（既定） | 公式モデルカード推奨 |
| **深層コード監査 / 設計レビュー** | `UD-Q4_K_XL` または `UD-Q4_K_S`（+ `Q8_0 PLE`） | `qwen4_ja_project_gs.gguf:0.8` (L34..38) | **`ja-strict`** | **`loop_passes=2`** | 公式モデルカード推奨 |
| **長編日本語小説執筆** | `UD-Q4_K_XL` または `UD-Q4_K_S`（+ `Q8_0 PLE`） | `qwen4_ja_project_gs.gguf:0.8` (L34..38) | **`ja-novel` (`-5.0`)** | **`loop_passes=2`** | 公式モデルカード推奨（必要に応じ `reasoning_budget_tokens: 8192`） |

## ライセンス

[Apache License, Version 2.0](LICENSE)
