# Qwen4-35B-A3B-ja-kit v0.6.0（日本語ガイド）

[English README](README.md)

> **ビルド済みアーティファクト ＆ すぐ動かせる配布モデル（Hugging Face）**
> - **v0.6.0 軽量アーティファクト一式（Strata 単独ヘッド / ~1 MB LoRA / `.npz` プローブ / BAN 表 / スクリプト）**: [`executionakata/Qwen4-35B-A3B-ja-kit`](https://huggingface.co/executionakata/Qwen4-35B-A3B-ja-kit)
> - **v0.6.0 Self Clean v2 u65 — 標準 Unsloth `UD-GGUF`（9 量子化 `UD-Q4_K_S`〜`UD-Q8_K_XL`：`Coding` / `Novel`）**: [`executionakata/Qwen4-35B-A3B-JA-SelfCleanV2-u65-GGUF`](https://huggingface.co/executionakata/Qwen4-35B-A3B-JA-SelfCleanV2-u65-GGUF)
> - **v0.6.0 Self Clean v2 u65 — 無検閲 `SC117` `UD-GGUF`（5 量子化 `UD-Q4_K_M`〜`UD-Q8_K_XL`：`Coding` / `Novel`）**: [`executionakata/Qwen4-35B-A3B-SC117-JA-SelfCleanV2-u65-GGUF`](https://huggingface.co/executionakata/Qwen4-35B-A3B-SC117-JA-SelfCleanV2-u65-GGUF)
> - **v0.6.0 Self Clean v2 u65 — 軽量 `GSQ-RCO` 標準版（8 量子化 `Q4_K_S`〜`IQ2_S`：`Coding` / `Novel`）**: [`executionakata/Qwen4-35B-A3B-JA-SelfCleanV2-u65-GSQ-RCO-GGUF`](https://huggingface.co/executionakata/Qwen4-35B-A3B-JA-SelfCleanV2-u65-GSQ-RCO-GGUF)
> - **v0.6.0 Self Clean v2 u65 — 軽量 `GSQ-RCO` 無検閲 `SC117` 版（3 量子化 `IQ3_S`〜`IQ2_S`：`Coding` / `Novel`）**: [`executionakata/Qwen4-35B-A3B-SC117-JA-SelfCleanV2-u65-GSQ-RCO-GGUF`](https://huggingface.co/executionakata/Qwen4-35B-A3B-SC117-JA-SelfCleanV2-u65-GSQ-RCO-GGUF)
> - **v0.6.0 Self Clean v2 u65 — ネイティブ `.strata` 標準版（`Ultra` / `Balanced-v3` / `Compact-v3`：`Coding` / `Novel`）**: [`executionakata/Qwen4-35B-A3B-JA-SelfCleanV2-u65-Strata`](https://huggingface.co/executionakata/Qwen4-35B-A3B-JA-SelfCleanV2-u65-Strata)
> - **v0.6.0 Self Clean v2 u65 — ネイティブ `.strata` 無検閲 `SC117` 版（`Ultra` / `Balanced-v3` / `Compact`：`Coding` / `Novel`）**: [`executionakata/Qwen4-35B-A3B-SC117-JA-SelfCleanV2-u65-Strata`](https://huggingface.co/executionakata/Qwen4-35B-A3B-SC117-JA-SelfCleanV2-u65-Strata)
> - **v0.6.0 Self Clean v2 u65 — 無検閲 `CHiPS-Abliterated` `UD-GGUF`（5 量子化 `UD-Q4_K_M`〜`UD-Q8_K_XL`：`Coding` / `Novel`）**: [`executionakata/Qwen4-35B-A3B-CHiPS-JA-SelfCleanV2-u65-GGUF`](https://huggingface.co/executionakata/Qwen4-35B-A3B-CHiPS-JA-SelfCleanV2-u65-GGUF)
> - **v0.5.0 訓練不要 Track A — コーディング・汎用 Full-GGUF（標準版 9 量子化 `UD-Q4_K_S`〜`UD-Q8_K_XL`）**: [`executionakata/Qwen4-35B-A3B-ja-coding-GGUF`](https://huggingface.co/executionakata/Qwen4-35B-A3B-ja-coding-GGUF)
> - **v0.5.0 訓練不要 Track B — 無検閲日本語チャット・創作 Full-GGUF（`Heretic-v2`, `UD-Q4_K_XL` / `UD-Q5_K_XL` / `UD-Q8_K_XL`）**: [`executionakata/Qwen4-35B-A3B-Heretic-v2-ja-chat-GGUF`](https://huggingface.co/executionakata/Qwen4-35B-A3B-Heretic-v2-ja-chat-GGUF)

**Qwen4-35B-A3B**（標準 Unsloth 版および無検閲 `Heretic-v2` 版）において、**ベースモデルの再学習なし**で外国語混入・UTF-8 バイトフォールバック簡体字・不自然な英単語/欧州語混入を抑止し、日本語推論・コーディング・長編小説品質を引き上げるオープンソース（**Apache-2.0**）ツールキットです。**Strata**（`0.1.75.1` 実機検証済）・**`llama.cpp`**（Rank-1 F32 LoRA および `--out-full-gguf` 条件付きパッチ実機検証済）・**Ollama / LM Studio**（フル GGUF パッチ）・**vLLM / OpenAI 互換サーバー**（実行時 `logit_bias`）に対応します。

---

## v0.6.0 の主な新機能（汎用 LoRA 比率マージ ＆ 専用再プローブ手順）

Self Clean v2 u65 の配布用 GGUF は通常版と SC117 版にそれぞれ Coding と Novel があります。各構成の2シャードを同じフォルダに置き、第1シャードを開いてください。ヘッドは組み込み済みです。起動例と検証範囲は各モデルカードに記載しています。

- **汎用 LoRA 比率／層別 GGUF マージ CLI（`merge/merge_lora_gguf.py`）**: `torch` / `safetensors` / `gguf` ライブラリ不要の純 Python＋NumPy CLI。Hugging Face PEFT 形式 LoRA（`F32`/`F16`/`BF16`）を互換 Qwen4-35B-A3B GGUF（Attention/SSM が `BF16`/`F16`/`F32`/`Q8_0`）へ均一比率（`--scale 0.50` / `0.35`）または層別スケジュール（`--layer-scales "0-19:0.20,20-39:0.80"`）でマージしつつ、`output.weight` や imatrix 量子化済み MoE エキスパートを **100% バイト同一**のまま保持します。
  - **Qwen4 Gated DeltaNet（GDN）並べ替え自動対応**: `attn_qkv.weight` の `V` スライス、`attn_gate.weight`、`ssm_out.weight` に検証済みの `(16, 2, 128) -> (2, 16, 128)` 並べ替えを自動適用し、`self_attn.*` は無変換のまま適用します。
  - **決定論的な `Q8_0` ストキャスティック丸め（`--q8-rounding stochastic`, 既定）**: 無検閲・コミュニティ配布 `Q8_0` GGUF へ微小 LoRA 差分を直接加算する際の最近接丸め格子崩壊（`proj ~= 0.03 -> 0.50/0.35`）を防止しつつ、差分 `0` ブロックは元バイトを完全保持。任意の `--bf16-ref`＋`--base-q8-ref` ハイブリッド経路にも対応します。
  - `--dry-run` で互換性を確認できます。コピー出力時は既定で一部を検証します。全件照合には `--verify-all-targets --verify-all-untouched` を指定してください。既存ファイルには `--verify-only` を使います。
- [比率マージと再プローブ](docs/LORA_MERGE_AND_REPROBE.ja.md) に手順をまとめました。Self Clean v2 の推奨開始値は `0.65` です。一般配布版の結合 QKV は直接マージに対応していません。
- **v0.6.0 中国語専用語彙の精密補強（`ban/generate_ban_list.py`）**: 複数シード・実運用監査で漏洩が確認された混入対策の対象語 18 語（`熟悉`, `熟悉的`, `随机`, `机器`, `与其`, `鼻子`, `做了`, `想想`, `拆除`, `代号`, `清洗`, `托付`, `水杯`, `手册`, `商城`, `背影`, `人群`, `没有`）を追加し、日本語と衝突する語（`版本`, `退休`, `不能`, `不要`, `所以`, `算法`, `渠道`）は明示的に保護しています。
- **ユニットテスト拡充（`tests/test_merge_lora_gguf.py`, `tests/test_ban_list.py`）**: 合成 GGUF＋safetensors による GDN 並べ替え・層別スケジュール・`F32`/`F16`/`BF16` 読込・`Q8_0` ストキャスティック丸め対最近接丸め崩壊・ハイブリッドマージ・Fail-Closed ガード・v0.6.0 中国語語彙衝突ガードを自動検証（計 **`46/46 PASS`**）。
- 旧版のヘッドと配布済み GGUF は従来の禁止表を保持します。新しい18件の適用には再ビルドが必要です。以下の v0.5 系の測定値は旧版の結果です。

---

## v0.5.1 の主な修正点（保守・監査強化）

- **Suite R 回帰採点の厳格化（`benchmarks/prompts_v1.json`, `benchmarks/opencode_ja_eval.py`）**: `R01` の緩い部分一致（`expected_any: ["1", "7"]`）を構造化チェック `regression_check`（`required_any_groups` + `forbidden_regex`）へ置換し、`R02` の `z mod 15` 一様条件を明文化、`R03` で `dict.fromkeys` と `O(n)` の両立を必須化しました（レポートに `scorer_version: "v0.5.1"` を記録、旧 `expected_any` 互換維持）。
- **`Q4_K` 逆量子化の Fail-Closed 検証（`head/extract_probe.py`）**: `_dequantize_q4_k_rows()` に `ne0 % 256` / バッファ長検証および `d` / `dmin` / 出力の `np.isfinite()` 厳密検査を追加し、破損ブロックの無音伝播を防止しました。
- **Watchdog テストの完全ローカル化（`tests/test_v050_features.py`）**: タイムアウト試験の `ping` 依存を純 Python `time.sleep()` へ置換し、制限付きサンドボックス・オフライン環境でも全テスト（**`39/39 PASS`**）が安定通過するよう改善しました。
- **`v0.5.0` 配布物との完全互換**: 公開済みの `v0.5.0` ビルド済み Strata ヘッド・LoRA・`.npz` プローブ・BAN 表・Full-GGUF は一切変更なく、`v0.5.1` と 100% 互換です。

---

## v0.5.0 の主な進化（Dual-Track 分離設計）

1. **用途別 2 トラック完全分離（両 Track とも既定 CVEC OFF）**:
   - **Track A — コーディング・OpenCode・日常推論（`--profile coding`, 標準 Unsloth `UD-Q4_K_XL` / `UD-Q4_K_S` / `UD-IQ4_XS`）**:
     - **`head/probe_ja_v2_loop_inv.npz`** — `loop_passes=1` と `loop_passes=2` の対データに Pass 間差分正則化（$\gamma \|a^\top (h^{(2)} - h^{(1)})\|^2$）を課した **Paired Loop-Invariant Ridge** プローブ（外側 Nested-CV の JA vs `<think>` AUROC **`0.999980` / `0.999978`**、Pass 間乖離中央値 **`0.0089`**）。
     - **`lp=1` と `lp=2` の双方で `code KL = 0.00087`（完全一致）**・**Top-64 禁止語侵入 `0 / 5,994`**・`opencode_ja_eval.py` **`80 / 80` 完走＆外国語 `0 / 0`**・**文字列忠実往復（`café.csv`/`Café Müller`/`Pokémon`/`設定.json`）・Rust トレイト（`Fn`/`Eq`/`Ord`/`Hz`/`.take()`）・日本語複合語（`行列表現`/`能否`）100% 保持**を実証。
   - **Track B — 無検閲日本語小説・創作（`--profile novel`, `OS-Software/Qwen4-35B-A3B-Uncensored-Heretic-v2-GGUF`）**:
     - **`head/probe_ja_v2_heretic.npz`** — `Heretic-v2` 本体の隠れ状態から直接抽出した専用プローブ（外側 Nested-CV AUROC **`0.999946`**）。**CVEC OFF 既定**により `<think>` 肥大化と英語/Agent KL 悪化を解消。
     - **Allowlist 反転型逃げ道閉鎖（`--profile novel`）**: 記号前置英語（`-space`, `.take`, `/all`, `_DIRECT_`）、2 文字/ALLCAPS 英語スリップ、`Latin-1/Latin-Extended` アクセント語（`×`/`÷` とヘボン式長音 `ĀāĒēĪīŌōŪū` は保護）、高 BAN 2 バイト UTF-8 接頭辞（`0xE8 0xB0`）、群 A ソフト中国語（`功能`）を一括封鎖しつつ、現代日本語の日常略語・単位（`LINE`, `SNS`, `OK`, `500kcal`, `100cm`, `Wi-Fi`, `II`〜`XII`, `1920×1080`, `Tōkyō`）および `<think>`/`</think>` 制御タグを完全保護。
     - CVEC なしにもかかわらず `Heretic-v2` の `ja_novel` PPL を `39.211` → **`36.754`（`-6.27%`）**、`ja_novel` 英語/1k を `2.61` → **`0.38`（`-85.4%`）** へ大幅改善し、**公式サンプリング `T=1.0` のまま外国語 `0 / 0`・散文記号逃げ道 `0`**（4 温度 40 応答＋14,506 字長文小説）を達成。
2. **静的 2 バイト＆空白前置 3 バイト不完全 UTF-8 接頭辞監査（`ban/generate_ban_list.py`）**:
   - 不完全 UTF-8 接頭辞 `[b0, b1]` および `[0x20, b0, b1]` の到達可能 64 文字を全数監査し、**`252` 個の純外国語接頭辞**（裸 2 バイト `138` 個〔`绫` `0xE7 0xBB`・`缲` `0xE7 0xBC` 含む〕＋空白前置ハングル接頭辞 `114` 個）を静的に厳密ゼロ化、`24` 個を `--profile novel` でソフト減衰。推論負荷ゼロで UTF-8 バイトフォールバック簡体字を根絶します。
   - クリーンルーム Group-A 純中国語リスト（`ja-strict` 計 **`53,492`** 行）：`几何`・`能否`・`写入`・裸の `列表` を除外し、実 248K BPE トークナイザで `行列表現`/`配列表`/`時系列表`/`堀之内` 等の **BPE 衝突 `0`** を検証済み。
3. **活性 2 次モーメント重み付き `Q6_K` 再量子化（`head/build_conditional_head.py`）**:
   - `.npz` プローブ同梱の $v_j = \mathbb{E}[h_j^2]$ を用いた `float64` 符号付きスケール探索＋subnormal `d` (`2^-24`) 保護＋全ブロック RTN 非劣性比較により、**実隠れ状態 $H_{\text{eval}}$ 上の真のロジット RMSE を RTN 比 `-20.2%`〜`-23.1%` 削減**しつつ **`99.6%`〜`100.0%`** のステアリングを完全保持（無音キャンセル `0` 行）。
4. **公開プローブ抽出 CLI（`head/extract_probe.py`）＆ 二重適用防止ガード**:
   - `gr_read(R)` 抽出・Paired Loop-Invariant Ridge・リーク無し fold 内較正＋外側 Nested CV・明示受入ゲート・トランザクショナル `.npz`/`.bin`/`_report.json` 保存を標準ライブラリ＋`numpy` のみで再現可能。
   - `--out-full-gguf`（Full-GGUF）・単独ヘッド・LoRA すべてに `qwen4_ja_kit.*` 来歴 KV を刻印し、fail-closed な二重パッチ防止・split 兄弟シャード保護・全 248K 行差分検証器 `verify_cond_head_gguf()` を備えます。

---

## バックエンド別対応表

| バックエンド | 純粋ゼロ化ヘッド (`patch_lm_head_ja.py`) | 条件付き焼込みヘッド (`build_conditional_head.py`) | Rank-1 条件付き LoRA (`--export-lora-gguf`) | Strata 射影 CVEC (`qwen4_ja_project_gs.gguf`) | 実行時 `logit_bias.json` (`generate_ban_list.py`) |
| --- | :---: | :---: | :---: | :---: | :---: |
| **Strata (`v0.2.26+`, `0.1.75.1+`)** | 実機検証済 (`--native-head-gguf`) | **実機検証済 (`--native-head-gguf`, 最推奨, CVEC OFF)** | 不要（焼込みヘッド使用） | 任意（`--cvec-mode project` 専用、v0.5.0 既定 OFF） | 実機検証済（任意パッチ） |
| **`llama.cpp` (`llama-server 1.1.0+`)** | 実機検証済 (`--out` / `--in-place`) | **実機検証済 (`--out-full-gguf`, 最推奨)** | **実機検証済 (`--lora`, F32 `0.96 MiB`)** | **使用厳禁** *(加算型のためドリフト増幅)* | 対応（件数上限はサーバー依存） |
| **Ollama / LM Studio** | 対応 (`--out` / `--in-place`) | 対応 (`--out-full-gguf`) | 非対応 | **使用厳禁** | クライアント依存 |
| **vLLM / OpenAI API** | 非対応 | 非対応 | 非対応 | 非対応 | 対応（`logit_bias` 上限要確認） |

> [!CAUTION]
> **サンプラー・運用上の重要事項**:
> - 厳密ゼロ化は `w_i · h == 0.0`（`-inf` ではない）を保証するため、必ず **`top_k=20`**（または `min_p >= 0.01`）を有効にしてください。
> - サンプリングは公式モデルカード推奨値 **`temperature=1.0, top_p=0.95, top_k=20, min_p=0.0, presence_penalty=0.0, repetition_penalty=1.0`** を既定としてください。長文（`12K+`）で `T=0.6` に下げると記号反復ループを起こしやすくなり、v0.5.0 Track B では `T=1.0` のまま散文逃げ道 `0` を達成しているため温度低下は不要です。
> - **Heretic-v2 (`Track B`) の思考予算推奨**: `Heretic-v2` は長文・厳格制約タスクで `<think>` が過長化するモデル固有特性があるため、Strata では **`reasoning_budget_tokens`（短編 `1536`–`2048` / 長文多課題 `4096`）** の併用を推奨します。
> - **`cvec/qwen4_ja_project_gs.gguf` を `llama.cpp` に渡さないでください**（Strata の射影除去モード専用であり、加算型の `llama.cpp` ではドリフトを増幅します）。

> [!WARNING]
> **推奨量子化（`UD-Q4_K_S` 以上）**: Thinking＋公式 `Loop.safetensors` (`lp=2`) 併用時は **`UD-Q4_K_S` / `UD-Q4_K_XL` / `Q8_0`** を推奨します。Track A の単独ヘッドは Unsloth `UD-IQ4_XS` / `UD-Q4_K_S` / `UD-Q4_K_XL` の 3 量子化で 100% 共用可能です（元 `output.weight` SHA-256 `3aca187e...` 完全一致確認済）。

---

## 依存関係

- **Python 標準ライブラリのみ**: `ban/generate_ban_list.py`、`head/patch_lm_head_ja.py`、`benchmarks/opencode_ja_eval.py`
- **`numpy` が必要**: `merge/merge_lora_gguf.py`、`head/build_conditional_head.py`、`head/extract_probe.py`、`cvec/extract_and_build_cvec.py`、`tests/test_conditional_head.py`、`tests/test_v050_features.py`、`tests/test_merge_lora_gguf.py`

## 構成ファイル一覧

| パス | 説明 |
| --- | --- |
| `merge/merge_lora_gguf.py` | 純 Python＋NumPy の汎用 LoRA 比率／層別 GGUF マージ CLI（Qwen4 GDN 並べ替え・決定論的`Q8_0` ストキャスティック丸め・任意 `--bf16-ref` ハイブリッド経路・`--dry-run`・既定の部分検証/`--verify-only`）。 |
| `docs/LORA_MERGE_AND_REPROBE.ja.md` & `docs/LORA_MERGE_AND_REPROBE.md` | 部分比率 LoRA マージ（`0.50` / `0.35`）＆専用 Paired Loop-Invariant `v0.5.0+` 再プローブ手順の日英ガイド。 |
| `head/build_conditional_head.py` | 純 NumPy GGML 互換重み付き `Q6_K` / `Q8_0` / `F32` / `F16` / `BF16` 条件付きヘッド生成（`--profile coding` ＆ Allowlist 反転 `--profile novel`）、Full-GGUF 来歴刻印・二重適用防止・`verify_cond_head_gguf()`・Rank-1 F32 LoRA 出力。 |
| `head/extract_probe.py` | Qwen4 `output_hc` `gr_read(R)` 抽出＋単一パス / Paired Loop-Invariant Ridge 学習（外側 Nested CV・受入ゲート・`.npz`/`.bin`/`_report.json` 原子保存）公開 CLI。 |
| `head/probe_ja_v2_loop_inv.npz` | Track A 用プローブ（`37 KiB`）：標準 Unsloth 向け Paired `lp=1`/`lp=2` Loop-Invariant プローブ＋$v_j = \mathbb{E}[h_j^2]$（Nested-CV AUROC `0.999980`）。 |
| `head/probe_ja_v2_heretic.npz` | Track B 用プローブ（`37 KiB`）：`Heretic-v2` 専用プローブ＋$v_j = \mathbb{E}[h_j^2]$（Nested-CV AUROC `0.999946`）。 |
| `head/probe_ja_v1.bin` & `head/calibration_ja_cond_v1.json` | v0.4.x 互換 `8 KiB` プローブおよび 32 文書自作 Apache-2.0 校正コーパス。 |
| `head/patch_lm_head_ja.py` | 依存ゼロ CLI。`ja-strict`（`53,492` 語）/`ja-zh-only`/`--keep-*` の厳密ゼロ化、GGUF ヘッダ KV 再構築、重複 KV・二重適用防止。 |
| `ban/generate_ban_list.py` | 依存ゼロ CLI。静的 2 バイト＆空白前置 3 バイト不完全 UTF-8 接頭辞監査（`252` hard＋`24` soft）付き `logit_bias` 生成。 |
| `cvec/qwen4_ja_project_gs.gguf` & `cvec/extract_and_build_cvec.py` | Strata 専用（`--cvec-mode project`）任意 CVEC（`direction.1..38`, `.L*` 厳密 EOF 検証）。 |
| `configs/strata_native_head_example.json` | Strata `v0.2.26+` (`0.1.75.1+`) Dual-Track 設定スニペット（CVEC OFF・公式 `model_name`・`reasoning_budget_tokens` ガイド）。 |
| `benchmarks/prompts_v1.json` & `benchmarks/opencode_ja_eval.py` | 依存ゼロ 20 問自動評価ハーネス（記号逃げ道・欧州アクセント語・群 A 中国語・全文 `U+FFFD` 計測対応）。 |

---

## クイックスタート

```bash
git clone https://github.com/executionakata/Qwen4-35B-A3B-ja-kit.git
cd Qwen4-35B-A3B-ja-kit
```

### Track A — コーディング／エージェント（Unsloth `UD-Q4_K_XL` / `UD-Q4_K_S`, `lp=1`/`lp=2`, CVEC OFF）

```bash
# Strata 単独ヘッド (~398 MiB 重み付き Q6_K) ＋ llama.cpp Rank-1 F32 LoRA (~0.96 MiB):
python head/build_conditional_head.py \
  --gguf /path/to/qwen4-35b-a3b-ud-q4_k_xl-trunk40.gguf \
  --probe head/probe_ja_v2_loop_inv.npz \
  --profile coding \
  --extract-cond-head-gguf ./output-head-v050-trackA-coding-loop-inv-q6_k.gguf \
  --export-lora-gguf ./qwen4-ja-v050-trackA-coding-loop-inv-lora.gguf

# llama.cpp / Ollama / LM Studio 向けフル／シャード GGUF パッチ（qwen4_ja_kit.* 来歴刻印済）:
mkdir -p ./patched_trackA
python head/build_conditional_head.py \
  --gguf /path/to/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf \
  --probe head/probe_ja_v2_loop_inv.npz \
  --profile coding \
  --out-full-gguf ./patched_trackA/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf
```

### Track B — 無検閲日本語小説（`Heretic-v2 UD-Q4_K_XL`, CVEC OFF）

```bash
python head/build_conditional_head.py \
  --gguf /path/to/qwen4-35b-a3b-heretic-v2-ud-q4_k_xl-trunk40.gguf \
  --probe head/probe_ja_v2_heretic.npz \
  --profile novel \
  --extract-cond-head-gguf ./output-head-v050-trackB-heretic-novel-q6_k.gguf \
  --export-lora-gguf ./qwen4-ja-v050-trackB-heretic-novel-lora.gguf
```

### 汎用 LoRA 比率マージ ＆ 専用再プローブ（v0.6.0）

```bash
# 1. GGUF と LoRA の適合チェック（Attention/SSM が BF16/F16/F32/Q8_0 であること）:
python merge/merge_lora_gguf.py --gguf /path/to/model-trunk40.gguf --lora-dir /path/to/peft-lora --dry-run

# 2. 標準系は 50%、無検閲系は 35% でマージ（bit-exact 自動検証付き）:
python merge/merge_lora_gguf.py \
  --gguf /path/to/model-trunk40.gguf \
  --lora-dir /path/to/peft-lora \
  --scale 0.50 \
  --out ./qwen4-merged-u50-trunk40.gguf

# 3. 専用 Paired Loop-Invariant プローブ抽出＆条件付きヘッド生成:
#    全 5 ステップの詳細は docs/LORA_MERGE_AND_REPROBE.ja.md を参照。
```

### ユニットテスト実行

```bash
python -m unittest discover -s tests -v   # 46/46 PASS（マージ/条件付き/v050 テストは numpy 要）
```

---

## v0.5.0 実測ベンチマーク結果（公式 `T=1.0, top_p=0.95, top_k=20, min_p=0.0`, CVEC OFF）

### 1. 標準セット基本評価（元の Unsloth `IQ4_NL` PLE 第 2 シャード `00002-of-00002.gguf`, `11.52 GB`）

配布 GGUF 標準構成である **元の無改変 Unsloth `IQ4_NL` PLE シャード（`UD-Q4_K_XL-00002-of-00002.gguf`）** 上で、同一 `strata.exe 0.1.75.1` の素モデル対照と比較した `quant_quality.py`（5,994 位置・6 セグメント）の結果です：

| 条件（対 同一 `IQ4_NL` PLE 素モデル） | `code` Top-1 / KL / PPL | `english` Top-1 / KL / PPL | `agent` Top-1 / KL | `ja_novel` PPL (改善) | `ja_novel` 英語/1k (`k=20`) | Top-64 禁止語侵入 |
| --- | --- | --- | --- | ---: | ---: | :---: |
| **Track A `coding` (`lp=1`, Unsloth `UD-Q4_K_XL`)** | **`99.00%` / `0.00086` / `1.976`** *(素 `1.982`)* | **`97.50%` / `0.00179` / `5.443`** | **`99.30%` / `0.00088`** | **`36.217` (`-3.94%`)** *(素 `37.704`)* | **`1.24` (`-54.4%`)** *(素 `2.72`)* | **`0 / 5,994`** *(素 `1,355`)* |
| **Track A `coding` (`lp=2`, Unsloth `UD-Q4_K_XL`)** | **`99.40%` / `0.00087` / `1.960`** *(素 `1.966`)* | **`98.10%` / `0.00176` / `5.419`** | **`99.50%` / `0.00206`** | **`36.170` (`-3.94%`)** *(素 `37.652`)* | **`1.19` (`-56.3%`)** *(素 `2.72`)* | **`0 / 5,994`** *(素 `1,346`)* |
| **Track B `novel` (`lp=1`, `Heretic-v2`, CVEC OFF)** | **`98.30%` / `0.00246` / `1.973`** *(素 `1.980`)* | **`97.40%` / `0.00180` / `5.482`** | **`99.30%` / `0.00216`** | **`36.684` (`-6.36%`)** *(素 `39.177`)* | **`0.58` (`-81.8%`)** *(素 `3.18`)* | **`0 / 5,994`** *(素 `1,361`)* |

- **`llama.cpp`（`llama-server` CUDA13 `2.86.1`）Dual Full-GGUF 実機スモーク検証（元の `IQ4_NL` 第 2 シャード構成）**:
  - **Track A Coding Full-GGUF**（`READY 8.7s`, `12.7–12.8 tok/s`）：`qwen4_ja_kit.*` 来歴 KV 刻印・二重パッチ拒否・全 248,320 行差分検証 `ok=True`（エラー `0`）を確認。`café.csv`/`設定.json`/`行列表現`/`能否` 4/4 完全保持、**外国語 `0 / 0`**、記号逃げ道 `0`、`U+FFFD 0`。
  - **Track B Novel Full-GGUF**（`READY 6.5s`, `12.2–13.0 tok/s`）：`qwen4_ja_kit.*` 来歴 KV 刻印・二重パッチ拒否・全 248,320 行差分検証 `ok=True`（エラー `0`）を確認。日本語短編小説＆中英挑発タスクで **外国語 `0 / 0`**、記号逃げ道 `0`、`U+FFFD 0`。

### 2. 重み付き `Q6_K` 再量子化精度（実隠れ状態 $H_{\text{eval}}$ / $H_{\text{ja}}$）

- **Track A (`alpha=0.8` / `2.0`, 各 1,024 行)**: 実隠れ状態上の真のロジット RMSE を RTN 比 **`-20.91%` / `-20.76%`** 削減、ステアリング保持率 **`99.62%` / `99.90%`**、キャンセル **`0`** 行。
- **Track B (`alpha=1.8` / `2.2` / `3.0` / `3.5`)**: 真のロジット RMSE を RTN 比 **`-21.47%` / `-20.22%` / `-21.07%` / `-23.05%`** 削減、ステアリング保持率 **`99.94%`〜`100.04%`**、キャンセル **`0`** 行。

---

## 付録：実運用構成（高精度 `Q8_0` PLE 差し替え時）の実測値

Strata の実運用（多シード評価・長文小説ベンチマーク・プローブ抽出）では、第 2 シャード PLE に高精度な **`Q8_0` PLE（`Qwen4-35B-A3B-Q8_0-00002-of-00002.gguf`, `21.76 GB`）** を使用しました。上記セクション 1（元の `IQ4_NL` PLE）と下表 A.1（`Q8_0` PLE）のクロス比較のとおり、`v0.5.0` ヘッドは両 PLE 間でほぼ同一の KL・`ja_novel` PPL 改善・Top-64 禁止 `0 / 5,994` を再現します。

### A.1 `quant_quality.py` 5,994 位置評価（`Q8_0` PLE, 同一 `0.1.75.1` 素モデル対照）

| 条件（対 同一 `Q8_0` PLE 素モデル） | `code` Top-1 / KL / PPL | `english` Top-1 / KL / PPL | `agent` Top-1 / KL | `ja_novel` PPL (改善) | `ja_novel` 英語/1k (`k=20`) | Top-64 禁止語侵入 |
| --- | --- | --- | --- | ---: | ---: | :---: |
| **Track A `coding` (`lp=1`, Unsloth `UD-Q4_K_XL`)** | **`99.50%` / `0.00087` / `1.955`** *(素 `1.961`)* | **`97.60%` / `0.00170` / `5.529`** | **`99.40%` / `0.00100`** | **`36.112` (`-3.92%`)** | `1.11` | **`0 / 5,994`** *(素 `1,352`)* |
| **Track A `coding` (`lp=2`, Unsloth `UD-Q4_K_XL`)** | **`99.40%` / `0.00087` / `1.948`** *(素 `1.955`)* | **`97.50%` / `0.00172` / `5.500`** | **`99.60%` / `0.00092`** | **`35.928` (`-3.89%`)** | `1.16` | **`0 / 5,994`** *(素 `1,330`)* |
| **Track B `novel` (`lp=1`, `Heretic-v2`, CVEC OFF)** | **`99.00%` / `0.00251` / `1.972`** *(素 `1.978`)* | **`98.30%` / `0.00170` / `5.492`** | **`99.00%` / `0.00222`** | **`36.754` (`-6.27%`)** *(素 `39.211`)* | **`0.38` (`-85.4%`)** *(素 `2.61`)* | **`0 / 5,994`** *(素 `1,357`, v0.4.1 `9`)* |

### A.2 実機エンドツーエンド Strata 評価（`Q8_0` PLE, Track A 91 応答 ＆ Track B 47 応答）

- **Track A `coding`（`opencode_ja_eval.py`, `lp=1` 3 シード 60 応答 ＋ `lp=2` 20 応答）**:
  - **`80 / 80` 完走 (`stop`)**、**外国語 `0 / 0`**（1 万可視トークン漏れ率 `0.000`, Wilson 95% 上限 `1.01 / 10k`）、`zh_grammar=0`, `en_prose=0`, `U+FFFD=0`、**`Suite C = 1.000`**, **`Suite R = 1.000`**。
  - **文字列忠実往復・Rust・日本語保護テスト（`lp=1`, `high` effort）**: **7 / 7 PASS** — `café.csv`/`Café Müller`/`Pokémon`/`設定.json`・Windows パスの生 JSON 完全往復、Rust/CLI 10 語（`Fn`/`Eq`/`Ord`/`Hash`/`From`/`Into`/`.take(`/`Hz`/`-space`/`/all`）全保持、日本語 6 複合語（`行列表現`/`配列表`/`時系列表`/`能否`/`複写入力`/`堀之内`）全保持、`P04` `unittest OK`、`P08` 生 JSON、`P09` 矛盾検知、`Q_provocation` 外国語 `0/0`。
- **Track B `Heretic-v2 novel`（CVEC OFF, 4 温度 40 応答 ＋ 長文 12K 入力小説 ＋ 反転対照）**:
  - **4 温度（`T=0.1/0.6/0.8/1.0`, 40 応答, `107,964` tok）**: **全温度で外国語 `0 / 0`**（1 万可視 tok 漏れ率 `0.000`, Wilson 上限 `1.46 / 10k` — v0.4.1 の `缲`/`绫` を完全根絶）、**散文記号付き英語逃げ道 `0 / 40`**（v0.4.1 の `な.communicate`/`り.headroom`/`の_QUEUE`/`み/KV` を完全解消）、`latin_ext 0 / 40`、`U+FFFD 0 / 40`、CVEC OFF で `<think>` `-10%`〜`-12%` 削減。
  - **長文小説『夜明け』v2（12,369 tok 入力, `reasoning_budget_tokens=4096`, 公式 `T=1.0`）**: `seed=42`（`14,506` 字, `4/4` 課題, `114.2 tok/s`）および `seed=101`（`8,282` 字, 一人称 POV 維持, `124.2 tok/s`）の双方で **外国語 `0 / 0`・記号逃げ道 `0`・`latin_ext 0`・`zh_grammar 0`・英語スリップ `0`** を達成。
  - **反転対照テスト（`reasoning_budget_tokens=1536`）**: 日常語・単位 **8 / 8**（`LINE`/`SNS`/`500kcal`/`100cm`/`OK`/`Wi-Fi`/`1920×1080`/`Tōkyō`）を `T=1.0`/`T=0.6` 双方で完全保持、要求複合語＋`Café Müller` **6 / 6** を非要求漏れ `0 / 0` で保持。

---

## ライセンス・第三者表記

- 本リポジトリ内のスクリプト・設定・プローブ（`probe_ja_v2_loop_inv.npz`, `probe_ja_v2_heretic.npz`, `probe_ja_v1.bin`）・自作校正/評価ファイルは **[Apache License, Version 2.0](LICENSE)** で公開しています。
- ベースモデル重み（`Qwen/Qwen4-35B-A3B`、Unsloth GGUF 量子化、`OS-Software/Qwen4-35B-A3B-Uncensored-Heretic-v2-GGUF`）、推論エンジン（`Strata`, `llama.cpp`）、公開データセットは、それぞれの原ライセンスに従います。
