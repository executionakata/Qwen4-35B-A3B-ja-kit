# Qwen4-35B-A3B-ja-kit（日本語ガイド）

[English README](README.md) · **[ビルド済み成果物（Hugging Face: `executionakata/Qwen4-35B-A3B-ja-kit`）](https://huggingface.co/executionakata/Qwen4-35B-A3B-ja-kit)**

**Qwen4-35B-A3B**（および互換トークナイザの Qwen 系モデル）の外国語混入**および日本語中の不自然な英単語混入**を学習ゼロ・実行時負荷ゼロで抑止し、推論・コーディング・長編執筆品質を引き上げるためのオープンソース（**Apache-2.0**）ツールキットです。**Strata**・**llama.cpp**・**Ollama**・**LM Studio**・**vLLM** に対応します。

## 3つの学習ゼロ抑止方式（v0.4.0）

1. **条件付き `output.weight` 編集（$\Delta W_{\text{out}} = b_{\text{en}} a_{\text{ja}}^T$, `head/build_conditional_head.py`）— *v0.4.0 新規・最推奨***：
   - Qwen4 の `lm_head` 直前隠れベクトル $h = \text{gr\_read}(R) \in \mathbb{R}^{2048}$ 上で 5-fold 交差検証済み Ridge プローブ（`head/probe_ja_v1.bin`, 8 KB, **OOF AUROC `0.99736`**, 日本語最終回答 vs 英語 `<think>` **AUROC `0.99915`**）を使用。日本語最終回答中は平均 **`+1.000`**、英語 `<think>` 中は **`+0.010`**、コード中は **`-0.018`** で発火します。
   - **Strata 向け（`--native-head-gguf`, 417 MB `output-head-ja-cond-a20-q6_k.gguf`）**：**50,822 語の `ja-strict` 厳密ゼロ化** ＋ **100,624 語の英語散文条件付き減衰**（`α_lower=2.0, α_title=0.8`、技術/コード `11,870` 語保護）＋ **96,874 語のビット完全維持**を 1 ファイルに統合。**Strata 本体ソースパッチ不要・実行時負荷ゼロ**、Unsloth `UD-IQ4_XS` / `UD-Q4_K_S` / `UD-Q4_K_XL` の 3 量子化すべてで共用可能。
   - **`llama.cpp` 向け（`--lora`, `0.96 MiB` `qwen4-ja-cond-lora.gguf`）**：Rank-2 F16 LoRA。日本語発話中のみ外国語（`-6.0`）＋英語散文（`-2.0/-0.8`）を抑制するため、英語 `<think>`・コードだけでなく **中国語・韓国語のプロンプトにもそのまま対応** できます。
2. **純粋 `output.weight` 厳密ゼロ化（`head/patch_lm_head_ja.py`）**：
   - 50,822 語（または韓国語/ロシア語を残す `--preset ja-zh-only` 25,435 語）のみを厳密 `0x00` 化し、非禁止ロジットをビット完全一致（`max |Δz| = 0.0`）で保持。Strata・`llama.cpp`・Ollama・LM Studio 対応。
3. **実行時 `logit_bias`（`ban/generate_ban_list.py`）＋ Gram-Schmidt Control Vector（`cvec/qwen4_ja_project_gs.gguf`）**：
   - 長編小説での強い英語抑制（`ja-novel -5.0`）やリクエスト単位の動的 ON/OFF に最適。

> [!WARNING]
> **推奨モデル量子化（フルスタック運用は `UD-Q4_K_S` 以上）**: `CVEC` + Thinking + 公式 `Loop.safetensors` を併用するフル構成は **`UD-Q4_K_S` 以上**（`UD-Q4_K_S` / `UD-Q4_K_XL` / `Q8_0`）を使用してください（`UD-IQ4_XS` での `CVEC+Loop2` 併用時は `<think>` ループを確認済、一方 `UD-Q4_K_S` は **30/30（100%）ループゼロ**）。※ `head_zero` 単体（`CVEC`/`Loop2` なし）は非禁止ロジット完全一致で動作します。Thinking では必ず公式モデルカード推奨サンプリング（`temperature=1.0, top_p=0.95, top_k=20, min_p=0.0`）を使用してください。

> [!CAUTION]
> **ゼロ化ヘッド利用時のサンプラー要件**: 24 点全語彙生 float32 実測で `min(z_(20)) = +7.33`・`min(z_(64)) = +5.85` を確認済であり、**`top_k <= 64`（公式 `top_k=20` 含む）下では禁止語確率は厳密 `0.000000%`** です（Strata は内部的に常に `top_k <= 64`）。一方 `llama.cpp` / Ollama / LM Studio で **`top_k=0` と `min_p=0.0` を両方無効化** すると最大 `9.12%` の残余質量が残るため、必ず **`top_k=20`** または `min_p >= 0.01` を有効にしてください。

## 主な実測結果（v0.4.0）

### 1. 公開標準日本語ベンチマーク（`UD-Q4_K_XL` + `Q8_0 PLE`, 実行時 `logit_bias` 完全オフ）

| 条件 | JGLUE `JCommonsenseQA v1.1` (200問, greedy) | `ELYZA-tasks-100` (25問) 外国語混入タスク（全体 / 回答部） | `ELYZA-25` 外国語文字数（全体 / 回答部） | `ELYZA-25` 英語小文字スリップ（日本語専用24問） | 速度 |
| --- | ---: | :---: | :---: | :---: | ---: |
| Stock (`no_ja`) | `188 / 200` (`94.00%`) | `25 / 25` / `7 / 25` | `1,362` / `13` | `1 / 24` (`1`語) | `76.5 tok/s` |
| `v0.3.0 head_zero` | **`189 / 200` (`94.50%`)** | **`0 / 25` / `0 / 25`** | **`0` / `0`** | `5 / 24` (`7`語) *(簡体字遮断の反動)* | **`79.4 tok/s`** |
| **`v0.4.0 cond_a20 + CVEC`** | **`189 / 200` (`94.50%`)** | **`0 / 25` / `0 / 25`** | **`0` / `0`** | **`1 / 24` (`1`語: スマートウォッチ課題の `watch` のみ)** | `72.7 tok/s` |

### 2. `quant_quality.py` 5,994 位置評価（`UD-Q4_K_XL`, `kv=fp16`, 実行時 `logit_bias` 完全オフ）

| 条件 | `code` Top-1 / KL | `english` Top-1 / KL / PPL | `agent` Top-1 / KL | `ja_novel` PPL | Top-64 禁止語侵入 | `ja_novel` 英語/1k (`T=1, k=20`) |
| --- | --- | --- | --- | ---: | :---: | ---: |
| `UD-Q4_K_XL` (`no_ja`) `[REF]` | `100.00%` / `0.00000` | `100.00%` / `0.00000` / `5.538` | `100.00%` / `0.00000` | `37.734` | `1,344` | `2.54` |
| `v0.3.0 head_zero` | `100.00%` / `0.00000` | `100.00%` / `0.00000` / `5.538` | `100.00%` / `0.00021` | `37.294` (`-0.440`) | **`0`** | `2.58` |
| `v0.3.0 head_zero + CVEC` | `98.70%` / `0.00419` | `91.89%` / `0.02788` / `5.866` | `94.39%` / `0.05020` | `37.006` (`-0.728`) | **`0`** | `2.65` |
| **`v0.4.0 cond_a20`** | **`99.20%` / `0.00099`** | **`97.80%` / `0.00150` / `5.534`** | **`99.50%` / `0.00067`** | **`36.186` (`-4.10%`)** | **`0`** | **`1.11` (`-56.3%`)** |
| **`v0.4.0 cond_a20 + CVEC`** | `98.40%` / `0.00470` | `92.19%` / `0.03027` / `5.882` | `94.49%` / `0.05115` | **`35.908` (`-4.84%`)** | **`0`** | **`1.17` (`-53.9%`)** |

### 3. 実戦複数ファイルコード監査 50 ラン（入力 17K〜41K トークン・実ソース照合ブラインド採点）

- **`UD-Q4_K_S` + `CVEC` + `ja-strict` + 公式 `Loop.safetensors` (`loop_passes=2`)**: **`95 / 100`**（`loop1=84` → `loop2=95`, **`+11点`**, 10/10 完走, ループ `0`, 外国語流出 `0`）。素の `no-ja`（`91/100`, 94件流出）と `ja-tech -2.5`（`83/100`）を上回りました。

## クイックスタート

```bash
git clone https://github.com/executionakata/Qwen4-35B-A3B-ja-kit.git
cd Qwen4-35B-A3B-ja-kit
```

### Strata（推奨・パッチ不要・オーバーヘッドゼロ）

**[Hugging Face](https://huggingface.co/executionakata/Qwen4-35B-A3B-ja-kit)** からビルド済み `strata/output-head-ja-cond-a20-q6_k.gguf`（417 MB）をダウンロードするか、ローカルで約15秒で生成します（`numpy` のみ）：

```bash
python head/build_conditional_head.py \
  --gguf /path/to/qwen4-35b-a3b-ud-q4_k_xl-trunk40.gguf \
  --probe head/probe_ja_v1.bin \
  --alpha-lower 2.0 --alpha-title 0.8 \
  --extract-cond-head-gguf ./output-head-ja-cond-a20-q6_k.gguf \
  --export-lora-gguf ./qwen4-ja-cond-lora.gguf
```

Strata 設定 JSON の `--native` の**後ろ**に `--native-head-gguf /path/to/output-head-ja-cond-a20-q6_k.gguf` を追記して起動します（`configs/strata_native_head_example.json` 参照）。

### llama.cpp (`llama-server`) / Ollama / LM Studio

```bash
# 方式1（llama.cpp 推奨）: 0.96 MiB の Rank-2 条件付き LoRA（任意の量子化 GGUF で利用可・中韓も維持）
llama-server \
  -m /path/to/Qwen4-35B-A3B-UD-Q4_K_S-00001-of-00002.gguf \
  --lora /path/to/qwen4-ja-cond-lora.gguf \
  --control-vector-scaled cvec/qwen4_ja_project_gs.gguf 0.8 \
  --control-vector-layer-range 34 38 \
  --temp 1.0 --top-p 0.95 --top-k 20 --min-p 0.0

# 方式2（Ollama / LM Studio でも可）: GGUF 直接ゼロ化（標準ライブラリのみ）
python head/patch_lm_head_ja.py \
  --gguf /path/to/Qwen4-35B-A3B-UD-Q4_K_S-00001-of-00002.gguf \
  --preset ja-strict \
  --out /path/to/Qwen4-35B-A3B-UD-Q4_K_S-ja-strict-00001-of-00002.gguf
# ※ 韓国語・ロシア語を残す場合は --preset ja-zh-only（25,435語）または --keep-hangul / --keep-cyrillic
```

### ユニットテスト実行

```bash
python -m unittest discover -s tests -v   # 13/13 PASS
```

## ライセンス

[Apache License, Version 2.0](LICENSE)
