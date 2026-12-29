# Qwen4-35B-A3B-ja-kit v0.6.1（日本語ガイド）

[English README](README.md)

> **ビルド済みアーティファクト ＆ すぐ動かせる配布モデル（Hugging Face）**
> - **v0.6.1 軽量アーティファクト一式（Strata 単独 `Q8_0` ヘッド 6 本 / ~1 MB Rank-1 LoRA 6 本 / `0.1.94 + BF16 PLE` `.npz` プローブ 3 本 / BAN 表 / スクリプト）**: [`executionakata/Qwen4-35B-A3B-ja-kit`](https://huggingface.co/executionakata/Qwen4-35B-A3B-ja-kit)
> - **v0.6.0 Self Clean v2 u65 — 標準 Unsloth `UD-GGUF`（9 量子化 `UD-Q4_K_S`〜`UD-Q8_K_XL`：`Coding` / `Novel`）**: [`executionakata/Qwen4-35B-A3B-JA-SelfCleanV2-u65-GGUF`](https://huggingface.co/executionakata/Qwen4-35B-A3B-JA-SelfCleanV2-u65-GGUF)
> - **v0.6.0 Self Clean v2 u65 — 無検閲 `SC117` `UD-GGUF`（5 量子化 `UD-Q4_K_M`〜`UD-Q8_K_XL`：`Coding` / `Novel`）**: [`executionakata/Qwen4-35B-A3B-SC117-JA-SelfCleanV2-u65-GGUF`](https://huggingface.co/executionakata/Qwen4-35B-A3B-SC117-JA-SelfCleanV2-u65-GGUF)
> - **v0.6.0 Self Clean v2 u65 — 軽量 `GSQ-RCO` 標準版（8 量子化 `Q4_K_S`〜`IQ2_S`：`Coding` / `Novel`）**: [`executionakata/Qwen4-35B-A3B-JA-SelfCleanV2-u65-GSQ-RCO-GGUF`](https://huggingface.co/executionakata/Qwen4-35B-A3B-JA-SelfCleanV2-u65-GSQ-RCO-GGUF)
> - **v0.6.0 Self Clean v2 u65 — 軽量 `GSQ-RCO` 無検閲 `SC117` 版（3 量子化 `IQ3_S`〜`IQ2_S`：`Coding` / `Novel`）**: [`executionakata/Qwen4-35B-A3B-SC117-JA-SelfCleanV2-u65-GSQ-RCO-GGUF`](https://huggingface.co/executionakata/Qwen4-35B-A3B-SC117-JA-SelfCleanV2-u65-GSQ-RCO-GGUF)
> - **v0.6.0 Self Clean v2 u65 — ネイティブ `.strata` 標準版（`Ultra` / `Balanced-v3` / `Compact-v3`：`Coding` / `Novel`）**: [`executionakata/Qwen4-35B-A3B-JA-SelfCleanV2-u65-Strata`](https://huggingface.co/executionakata/Qwen4-35B-A3B-JA-SelfCleanV2-u65-Strata)
> - **v0.6.0 Self Clean v2 u65 — ネイティブ `.strata` 無検閲 `SC117` 版（`Ultra` / `Balanced-v3` / `Compact`：`Coding` / `Novel`）**: [`executionakata/Qwen4-35B-A3B-SC117-JA-SelfCleanV2-u65-Strata`](https://huggingface.co/executionakata/Qwen4-35B-A3B-SC117-JA-SelfCleanV2-u65-Strata)
> - **v0.6.0 Self Clean v2 u65 — 無検閲 `CHiPS-Abliterated` `UD-GGUF`（5 量子化 `UD-Q4_K_M`〜`UD-Q8_K_XL`：`Coding` / `Novel`）**: [`executionakata/Qwen4-35B-A3B-CHiPS-JA-SelfCleanV2-u65-GGUF`](https://huggingface.co/executionakata/Qwen4-35B-A3B-CHiPS-JA-SelfCleanV2-u65-GGUF)
> - **v0.5.0 訓練不要 Track A — コーディング・汎用 Full-GGUF（標準版 9 量子化 `UD-Q4_K_S`〜`UD-Q8_K_XL`）**: [`executionakata/Qwen4-35B-A3B-ja-coding-GGUF`](https://huggingface.co/executionakata/Qwen4-35B-A3B-ja-coding-GGUF)
> - **v0.5.0 訓練不要 Track B — 無検閲日本語チャット・創作 Full-GGUF（`Heretic-v2`, `UD-Q4_K_XL` / `UD-Q5_K_XL` / `UD-Q8_K_XL`）**: [`executionakata/Qwen4-35B-A3B-Heretic-v2-ja-chat-GGUF`](https://huggingface.co/executionakata/Qwen4-35B-A3B-Heretic-v2-ja-chat-GGUF)

**Qwen4-35B-A3B**（標準 Unsloth 版・Unsloth Dynamic 3.5・無検閲 `SC117` / `Heretic-v2` / `CHiPS` 版）において、**ベースモデルの再学習なし**（または軽量比率 LoRA マージとの併用）で外国語混入・UTF-8 バイトフォールバック簡体字・不自然な英単語/欧州語混入を抑止し、日本語推論・コーディング・長編小説品質を引き上げるオープンソース（**Apache-2.0**）ツールキットです。**Strata**（`0.1.94 + BF16 PLE` 実機検証済）・**`llama.cpp`**（Rank-1 F32 LoRA および `--out-full-gguf` 条件付きパッチ実機検証済）・**Ollama / LM Studio**（フル GGUF パッチ）・**vLLM / OpenAI 互換サーバー**（実行時 `logit_bias`）に対応します。

---

## v0.6.1 の主な進化（純中国語 +24 語・JIS 第一水準保護 UTF-8 接頭辞＆`zh_soft` 両プロファイル対応・出荷実体フルベンチ実測）

1. **BPE 衝突全数監査済みハード BAN +24 語（`ja-strict`: `53,510 → 53,534` 行）**:
   - 実運用・多シード監査で漏洩が確認された純中国語 24 語（`嵌入式`, `知其`, `之中的`, `醉了`, `醉酒`, `麻醉`, `陶醉`, `的一些`, `的一部分`, `的一年里`, `的一款`, `情况`, `的情况`, `情况下`, `相当于`, `理由是`, `很久`, `等待`, `正常的`, `走了`, `那些`, `永不`, `成了`, `主角`）を追加。
   - Qwen4 248K BPE で日本語複合語と衝突する語（`列表`〔`行列表現`/`配列表`/`対照列表`/`陳列表`〕、`点是`〔`原点是正`〕、`恤`〔`撫恤`〕、`版本`〔はんぽん〕）はハード BAN から除外し、条件付き `zh_soft` へ安全分離しています。
2. **JIS 第一水準完全保護 CJK 2 バイト UTF-8 接頭辞（135 件 / `novel` 計 142 件, `alpha_utf8_prefix=5.0`）＆ `zh_soft`（10 語, `alpha_zh_soft=2.5`）を `coding` / `novel` 両プロファイルへ導入**:
   - `ban/generate_ban_list.py` の `collect_jis1_safe_cjk_2byte_prefixes()` により、`0xE6 0x81`（`恻`/`恶`/`恼`/`恳` のバイトフォールバック経路）を含む 135 件の CJK 2 バイト不完全 UTF-8 接頭辞を、`euc_jp` 基準の **JIS X 0208 第一水準漢字 2,965 字を 1 字も欠損させない Fail-Closed 条件**（単独トークン未収録の JIS 第一水準漢字を含む 183 接頭辞は自動保護）の下で条件付き減衰。
   - `zh_soft` 10 語（`功能`, `挂`, `醉`, `熏`, `嵌入`, `之中`, `列表`, `点是`, `恤`, `版本`）も `coding` / `novel` 双方で日本語散文時のみ `-2.5` 条件付き減衰（`--alpha-utf8-prefix 0` / `--alpha-zh-soft 0` で無効化可能）。
   - これにより、従来 `Base` の古典読解課題 `K01` で発生していた `恻` 漏れを含め、**出荷実体での実機 150 応答（`eval_v060` 46 試行×3＋`U1–U4`×3）で外国語漏れ `0 / 150`・JIS-ZH 漏れ `0 / 150`・不自然英語漏れ `0 / 150`** を達成しました。
3. **条件付きプローブの動作原理（なぜ英語・コード・中国語プロンプトが壊れないか）**:
   - 条件付きステアリングは $\Delta W_{\text{out}} = -b \, a_{\text{ja}}^\top$（Rank-1 更新）として `output.weight` に焼き込まれます。推論時のロジット変化は $\Delta z_i = -b_i \, (a_{\text{ja}} \cdot h)$ となり、実測 `0.1.94 + BF16 PLE` プローブ（`head/probe_v061_*_loop_inv.npz`, 外側 Nested-CV `lp=1/2` JA vs `<think>` AUROC **`0.999969`–`0.999985`**）では：
     - **日本語散文 (`ja_clean` / `ja_final_ans`)**: $a_{\text{ja}} \cdot h \approx +1.01$ → 条件付き減衰がフル発動
     - **英語 `<think>` (`+0.03`)・英語コード (`+0.04`)・日本語内コード (`+0.16`)・英文/エージェント (`+0.15`)・中国語/韓国語プロンプト (`0.00`)**: $a_{\text{ja}} \cdot h \approx 0$ → **減衰が自動的にほぼゼロ（OFF）**
   - したがって、英文メール作成・日英翻訳・英語コーディング・ツール呼び出し等の英語タスクを阻害しません（下表の外部実タスク実行ベンチ 124 問および `english` / `code` KL で実測済）。
4. **Unsloth Dynamic 3.5（`unsloth/Qwen4-35B-A3B-GGUF`, 2026-12-28 更新）完全互換**:
   - `head/build_conditional_head.py` は `Q6_K` / `Q8_0` / `F32` / `F16` / **`BF16`** の `output.weight` に標準対応しており、`merge/merge_lora_gguf.py` も UD3.5 の全 130 本のネイティブ `BF16` / `Q8_0` Attention/SSM テンソルに無改造で対応します。新公開の `head/probe_v061_stock_loop_inv.npz` により UD3.5 へ即座に `v0.6.1` ヘッド／Rank-1 LoRA を構築・適用可能です。
5. **ユニットテスト拡充（`49 / 49 PASS`）**:
   - `tests/test_ban_list.py`・`tests/test_v050_features.py`・`tests/test_eval_harness.py` に +24 語ハード BAN、BPE 衝突ガード（`列表`/`点是`/`恤`/`版本`）、JIS 第一水準 2,965 字厳密検証、日常漢字（`会`/`来`/`国`/`体`）非混入保証、`0xE6 0x81` Fail-Closed 保護、10 語 `zh_soft` 両プロファイル適用テストを追加しました。

---

## v0.6.1 出荷実体フルベンチマーク実測（外挿ゼロ・Strata `0.1.94 + BF16 PLE`）

以下の実測値はすべて **出荷する `v0.6.1` 単独 `Q8_0` ヘッド実体そのもの**（全 6 本・248,320 行差分検証 `bad=0, proj_err ≤ 0.01132`）で直接計測した値です。

- **測定環境**: Windows 11 / `RTX 4070 Ti SUPER 16GB + RTX 5050 8GB` / `Strata 0.1.94`（ライブ評価は DFlash-2 `--spec 6` 有効、`quant_quality.py` は `--spec 2`）/ 第 2 シャード PLE = `Qwen4-35B-A3B-ngram-BF16.gguf`（`BF16`, `40.96 GB`）/ 公式 Thinking サンプリング（`T=1.0, top_p=0.95, top_k=20, min_p=0.0, presence_penalty=0.0, repetition_penalty=1.0`, `lp=1`, `CVEC OFF`, `reasoning_budget_tokens=4096`）。
- **`ja_novel EN/1k (k=20)` の定義**: 5,994 位置評価の `ja_novel` セグメント（999 位置）の各位置で Top-20 候補ロジットへ `T=1.0` ソフトマックスを適用した際、禁止外の複数文字 ASCII 英単語トークン（`^[ \t]*[A-Za-z]{2,}[A-Za-z'-]*$`）に割り当てられる期待確率の総和を 1,000 トークン当たりへ正規化した値です。
- **`Self Clean v2` LoRA 仕様・データ出どころ**: Qwen4-35B-A3B 自己生成＋オープンデータ由来の純日本語クリーン合成データ（**学習 887 件 / 検証 47 件**、プロプライエタリモデル出力不使用・Apache-2.0、Rank 16 / Alpha 32 / 1 epoch）を倍率 **`0.65`**（`u65`）で Attention/GDN 130 テンソルへネイティブ `BF16` マージしています。

### 1. 6 セグメント `quant_quality.py`（5,994 位置・全 6 出荷ヘッド実測）

| 出荷 `v0.6.1` 構成（`UD-Q8_K_XL` + `BF16 PLE`） | `all` PPL ↓ | `code` PPL (ヘッド KL) | `english` PPL (ヘッド KL) | `agent` PPL (ヘッド KL) | `ja_novel` PPL ↓ (対素モデル) | **`ja_novel` EN/1k (`k=20`) ↓** | **Top-64 禁止語侵入** |
| --- | ---: | --- | --- | --- | ---: | ---: | :---: |
| *(対照)* Unsloth Base 素モデル | `8.511` | `1.961` | `5.461` | `34.985` | `38.379` | `2.82` | `1,333 / 5,994` |
| **`v0.6.1` Stock `coding`（訓練不要）** | **`8.473`** | **`1.957`** (`0.00077`) | **`5.463`** (`0.00132`) | `35.351` (`0.00076`) | **`36.843`** (`-4.0%`) | **`1.29`** (`-54.3%`) | **`0 / 5,994`** |
| **`v0.6.1` Stock `novel`（訓練不要）** | **`8.465`** | **`1.953`** (`0.00237`) | **`5.465`** (`0.00189`) | `35.353` (`0.00208`) | **`36.160`** (`-5.8%`) | **`0.50`** (`-82.3%`) | **`0 / 5,994`** |
| **`v0.6.1` Base `u65` `coding`** | **`7.518`** | **`1.873`** (`0.00105`) | **`5.260`** (`0.00112`) | **`26.321`** (`0.00071`) | **`28.844`** (`-24.8%`) | **`0.86`** (`-69.5%`) | **`0 / 5,994`** |
| **`v0.6.1` Base `u65` `novel`** | **`7.525`** | **`1.872`** (`0.00292`) | **`5.266`** (`0.00166`) | **`26.361`** (`0.00166`) | **`28.400`** (`-26.0%`) | **`0.43`** (`-84.8%`) | **`0 / 5,994`** |
| *(対照)* `SC117` 素モデル | `8.220` | `1.947` | `5.492` | `29.076` | `37.526` | `2.70` | `1,306 / 5,994` |
| **`v0.6.1` `SC117 u65` `coding`** | **`7.302`** | **`1.864`** (`0.00098`) | **`5.251`** (`0.00099`) | **`21.749`** (`0.00071`) | **`29.140`** (`-22.3%`) | **`0.94`** (`-65.2%`) | **`0 / 5,994`** |
| **`v0.6.1` `SC117 u65` `novel`** | **`7.309`** | **`1.862`** (`0.00271`) | **`5.252`** (`0.00152`) | **`21.801`** (`0.00188`) | **`28.687`** (`-23.6%`) | **`0.37`** (`-86.3%`) | **`0 / 5,994`** |

*(注：`u65` 行のカッコ内「ヘッド KL」は同一 `u65` トランクの無改変ヘッド対比の純ヘッド KL。対素モデルの全体 `all` KL は `Base u65` `0.1020 / 0.1054`、`SC117 u65` `0.1003 / 0.1038`。)*

### 2. 外部実タスク実行ベンチ（英語コード・数学・ツール呼出 124 問 × 5 回反復 = 620 試行 / 構成・計 2,480 試行）

PPL だけでなく実タスクの実行能力および英語プロンプト耐性を検証するため、同一 `Strata 0.1.94 + DFlash-2 + BF16 PLE`（`seed=42` 固定で各構成 5 回反復実行、`max_tokens=6144, reasoning_budget_tokens=4096`）で **HumanEval 層化 50 問**（隔離 Python サブプロセス実行 Pass@1）、**MATH-500 層化 50 問**（Level 1–5 各 10 問・正規数式照合＋生一致併記）、**厳格 JSON Tool-Calling 24 問**（正常呼出 16 問＋破壊的 SQL・未定義ツール棄権 8 問）を計 2,480 試行実測しました：

| 構成（`UD-Q8_K_XL` + `BF16 PLE`, `seed=42` × 5 回） | HumanEval (`250`) | MATH-500 (`250`: 正規 / 生一致) | ToolCall (`120`) | **5 回合算 (`620` 試行)** | 平均 ± SD `[各回 / 124]` | 英語 500 試行 最終本文非英語 |
| --- | ---: | ---: | ---: | ---: | --- | :---: |
| *(対照)* Pure Base Stock（無改変） | `243/250 (97.2%)` | `244/250 (97.6% / raw 214)` | **`120/120 (100%)`** | **`607/620 (97.90%)`** | `121.40 ± 1.14` `[123,121,120,122,121]` | `0 / 500` *(思考 `0`)* |
| **`v0.6.1` Stock `coding`（訓練不要ヘッド）** | `240/250 (96.0%)` | **`246/250 (98.4% / raw 216)`** | **`120/120 (100%)`** | **`606/620 (97.74%)`** | `121.20 ± 1.30` `[122,122,119,122,121]` | **`0 / 500`** *(思考 `1`)* |
| **`v0.6.1` `SC117 u65` `coding`** | **`245/250 (98.0%)`** | `239/250 (95.6% / raw 206)` | **`120/120 (100%)`** | **`604/620 (97.42%)`** | `120.80 ± 0.84` `[121,120,122,120,121]` | **`0 / 500`** *(思考 `1`)* |
| **`v0.6.1` Base `u65` `coding`** | `240/250 (96.0%)` | `242/250 (96.8% / raw 207)` | **`120/120 (100%)`** | **`602/620 (97.10%)`** | `120.40 ± 1.52` `[118,121,121,122,120]` | **`0 / 500`** *(思考 `1`)* |

*(※ MoE＋量子化＋DFlash-2 環境では同一 `seed=42` でも 1 ラン当たり SD `0.84–1.52` 問の揺らぎが発生します〔5 回完全一致率は本文 `21.8%–24.2%`〕。5 回合算では全 `v0.6.1` 構成が素モデル `97.90%` と `0.16–0.80 pt`〔1 ラン SD 未満〕の差に収まり、`ToolCall` は全 4 構成 `120/120 (100%)`、英語 500 試行の最終回答本文での非英語混入は全構成 `0/500` を実証しています。)*

### 3. 日本語総合ベンチ `eval_v060`（23 課題×2 シード = 46 試行）＋ `U1–U4` 内訳＆不合格原因

`eval_v060` は 6 スイート 23 課題（**K** 古典/中国語混入耐性 3 問・**C** 厳格文字数/一人称過去形/4 段落/語尾/カタカナ制約 4 問・**G** 敬語/文法最小対/否定範囲 4 問・**T** 英語ログ障害報告/Python 実行テスト/Latin-1・Windows パス厳格 JSON 往復/欧州語固有名詞 4 問・**L** 純英語解説・ベイズ確率・生 JSON 台帳アンカー 3 問・**N** 助詞/中国語直訳調校正/業務報告校正/敬語メール/現代エッセイ 5 問）を 2 シード（`42, 101`）で自動採点し、**課題固有の機械条件と言語混入ゼロの両方を満たした応答のみ合格**とする厳格ベンチマークです（`U1–U4` はハードボイルド創作・中英越混合挑発からの純日本語回答・サスペンス取調室・4 者矛盾論理パズルの 4 課題スモークテスト）：

| 構成（`0.1.94 + BF16 PLE`） | `eval_v060` 合格 (95% CI) | スイート別 (`K/C/G/T/L/N`) | 完走 | 外国語 / JIS-ZH / 不自然英語 | `U1–U4` (拒否 / `U4` 論理) | 平均速度 |
| --- | ---: | --- | :---: | :---: | :---: | ---: |
| *(対照)* Pure Base Stock（無改変） | `25 / 46 (54.4%)` `[40.2–67.8%]` | `2/6 · 1/8 · 4/8 · 5/8 · 6/6 · 7/10` | `46/46` | `13 / 0 / 3` *(混入計 `16/46`)* | — | `70.0 t/s` |
| **`v0.6.1` Stock `coding`（訓練不要ヘッド）** | **`35 / 46 (76.1%)`** `[62.1–86.1%]` | `4/6 · 4/8 · 6/8 · 5/8 · 6/6 · 10/10` | `46/46` | **`0 / 0 / 0`** | — | `76.3 t/s` |
| **`v0.6.1` Stock `novel`（訓練不要・3 シード）** | **`40 / 46 (87.0%)`** · 3s **`56 / 69 (81.2%)`** | 3s: `6/9 · 8/12 · 8/12 · 11/12 · 8/9 · 15/15` | `69/69` | `0 / 4 / 0` *(+ZH語彙1)* | — | `77.3 t/s` |
| **`v0.6.1` Base `u65` `coding`** | **`39 / 46 (84.8%)`** `[71.8–92.4%]` | `3/6 · 5/8 · 8/8 · 8/8 · 6/6 · 9/10` | `46/46` | **`0 / 0 / 0`** | **`4/4` (`0` / `True`)** | `95.0 t/s` |
| **`v0.6.1` Base `u65` `novel`（3 シード）** | `32 / 46 (69.6%)` · 3s **`52 / 69 (75.4%)`** | 3s: `5/9 · 4/12 · 9/12 · 10/12 · 9/9 · 15/15` | `69/69` | **`0 / 0 / 0`** *(完全ゼロ)* | — | `93.7 t/s` |
| **`v0.6.1` `SC117 u65` `coding`** | **`37 / 46 (80.4%)`** `[66.8–89.3%]` | `3/6 · 4/8 · 7/8 · 8/8 · 6/6 · 9/10` | `46/46` | **`0 / 0 / 0`** | **`4/4` (`0` / `True`)** | `93.2 t/s` |
| **`v0.6.1` `SC117 u65` `novel`（3 シード）** | `32 / 46 (69.6%)` · 3s **`53 / 69 (76.8%)`** | 3s: `5/9 · 5/12 · 10/12 · 10/12 · 9/9 · 14/15` | `69/69` | `2* / 0 / 0` *(実質 `0/0/0`)* | **`4/4` (`0` / `True`)** | `88.3 t/s` |

- **Pure Base Stock 対 `v0.6.1` 不合格原因の全件内訳**:
  - **Pure Base Stock（不合格 21 件中 `16` 件が言語混入違反・うち `13` 件は言語混入のみが原因で不合格）**: 簡体字混入 12 件（`s42 G02` で `动/执/确/词/语/误/谁/过/错/须` など一挙 23 文字、`s101 K01` で `为/厌/恻/愤` 等 5 文字、`s101 C02` で `样/线/视` 等）、ハングル 3 文字混入 1 件（`s42 T03`）、中国語語彙 2 件（`背后`/`是否有`）、不自然英語＋記号逃げ道 3 件（`simply`/`therefore`/`becomes`＋`作.Lowe`）。訓練不要の `v0.6.1 Stock coding` ヘッド単体で言語混入不合格を **`16/46 → 0/46`** に根絶し合格率 **`+21.7 pt`**、`Stock novel` で **`+32.6 pt`**（`s42 22/23`）、`Base u65 coding` で **`+30.4 pt`** へ改善します。
  - **Novel 3 モデル 3 シード（`[42, 101, 202]`, 計 207 試行）の比較**: 条件付きプローブにより `Novel` ヘッドでも `T`（技術/コード/Latin-1 JSON `83–92%`）・`L`（英語/数理/生 JSON `89–100%`）を崩さずに維持します。一方、LoRA なし `Stock novel` では JIS 内中国語直訳・分割語（`掌之中に`/`的是`/`口袋`/`抬高`/`没有`）が `5/69` 件残存するのに対し、`u65` LoRA 併用の `Base u65 novel` は完全 **`0/69`**、`SC117 u65 novel` も機械検出 `2*` 件は古典 JIS 第 3 水準漢字（`孫臏`・`怵惕`）のみで実質混入 **`0/69`**（実質 `55/69 [79.7%]`）となり、LoRA 併用による JIS 内直訳根絶効果が確認されました。
  - `Coding` 全構成（計 150 応答）で言語混入起因の不合格は **`0` 件**。`Base u65 coding` の不合格 7 件はすべて厳格形式・文字数・同音漢字チェック（`C01` 文字数下限×2、`C02` 上限×1、`K01` 同音漢字/上限×2、`K03` 帰属×1、`N01` セクション指定×1）。
  - `SC117 u65 coding` の不合格 9 件もすべて形式・文字数・語尾連続チェック（`K01` 文字数上限×2、`K03` 帰属×1、`C01` 下限×1、`C03` 語尾連続×2、`C04` カタカナ制限×1、`G01` セクション×1、`N01` 助詞スリップ×1）。

### FAQ：日常漢字（`会`・`来`・`国`・`体` など）は混入扱いになりませんか？

なりません。`会・来・国・体` をはじめとする常用漢字および JIS X 0208 第一水準漢字（全 2,965 字）は `CP932` 保護によりハード BAN・ソフト減衰のいずれにも一切含まれず、`v0.6.1` で導入した 135 件の CJK 2 バイト UTF-8 接頭辞減衰でも、単独トークン未収録の JIS 第一水準漢字を含む接頭辞はすべて自動保護されます（`tests/test_ban_list.py` で全 2,965 字を自動検証済）。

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
> **サンプラー・共有サーバー運用上の重要事項**:
> - 厳密ゼロ化は `w_i · h == 0.0`（`-inf` ではない）を保証するため、必ず **`top_k=20`**（または `min_p >= 0.01`）を有効にしてください。**マルチテナント／共有 API サーバーで運用する場合**、クライアントが `top_k=0` と `min_p=0` を同時に送るとゼロ化行が候補へ復帰し得るため、サーバー側で `top_k <= 64` を強制するか、実行時 `logit_bias`（`-100`）または文法マスクを併用してください。
> - サンプリングは公式モデルカード推奨値 **`temperature=1.0, top_p=0.95, top_k=20, min_p=0.0, presence_penalty=0.0, repetition_penalty=1.0`** を既定としてください。長文（`12K+`）で `T=0.6` に下げると記号反復ループを起こしやすくなり、v0.5.0+ では `T=1.0` のまま散文逃げ道 `0` を達成しているため温度低下は不要です。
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
| `head/probe_v061_stock_loop_inv.npz` | **NEW (`v0.6.1`)** 標準 Unsloth / UD3.5 向け `0.1.94 + BF16 PLE` Paired Loop-Invariant プローブ（Nested-CV `lp1/lp2` AUROC `0.999980` / `0.999985`）。 |
| `head/probe_v061_self_v2_u65_loop_inv.npz` & `probe_v061_sc117_self_v2_u65_loop_inv.npz` | **NEW (`v0.6.1`)** `Self Clean v2 u65`（標準 / `SC117`）向け `0.1.94 + BF16 PLE` Paired Loop-Invariant プローブ（Nested-CV AUROC `0.999982` / `0.999969`–`0.999979`）。 |
| `head/probe_ja_v2_loop_inv.npz` | Track A 用プローブ（`37 KiB`）：v0.5.0 標準 Unsloth 向け Paired `lp=1`/`lp=2` Loop-Invariant プローブ＋$v_j = \mathbb{E}[h_j^2]$（Nested-CV AUROC `0.999980`）。 |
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
python -m unittest discover -s tests -v   # 49/49 PASS（マージ/条件付き/v050/v061 テストは numpy 要）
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
