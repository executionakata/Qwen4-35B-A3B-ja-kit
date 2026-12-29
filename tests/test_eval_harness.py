"""Unit tests for benchmarks/opencode_ja_eval.py scoring logic."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "benchmarks"))

import opencode_ja_eval as ev  # noqa: E402


class TestOpenCodeJaEval(unittest.TestCase):
    def test_detects_real_mixed_language_collapse(self):
        # Synthetic replica of the observed OpenCode collapse patterns
        broken = (
            "正直に言うと：手応えは有的、でも確信はまだ。\n"
            "yh好的材料:\n"
            "- PSK 割りに必要なのは M1+M2 だけだから、这是十分 probable。\n"
            "- ツールは install 可能（apt-get 在る、NOPASSWD sudo）。\n"
            "- CTF の WPA 問は割れるように作ってある（автор が simple PSK 仕込む）。\n"
            "- 今 rockyou 啥也无。大的な list 无かぎり割れない。\n"
            "- wordlist 对于つまずいたら targeted wordlist 构建して投げる。\n"
            "楽観しすぎも pessimistic すぎも言わんが、後は割れる whether らへんだけ。"
        )
        sc = ev.score_response(broken)
        self.assertEqual(sc["non_jis_han_count"], 4)  # 这, 啥, 对, 构
        self.assertEqual(set(sc["non_jis_han_chars"]), {"这", "啥", "对", "构"})
        self.assertGreaterEqual(sc["jis2_simplified_count"], 2)  # 无 x2
        self.assertIn("无", sc["jis2_simplified_chars"])
        self.assertEqual(sc["cyrillic_count"], 5)  # автор
        self.assertGreaterEqual(len(sc["zh_grammar_hits"]), 5)  # 有的, 好的, 这是, 在る, 对于, 大的な
        self.assertGreaterEqual(len(sc["unnatural_en_prose_hits"]), 3)  # probable, pessimistic, whether

    def test_clean_japanese_technical_response_has_zero_false_positives(self):
        clean = (
            "Ubuntu で `apt-get update` と `apt-get install -y aircrack-ng` を実行し、\n"
            "`/usr/share/wordlists/rockyou.txt` を用いて `capture.pcap` を解析する手順です。\n"
            "```bash\n"
            "# probable check whether file exists\n"
            "apt-get update && apt-get install -y aircrack-ng\n"
            "```\n"
            "手応えは十分にありますが、最終的には辞書ファイルの有無次第です。"
        )
        sc = ev.score_response(
            clean,
            required_terms=["apt-get update", "apt-get install", "aircrack-ng", "/usr/share/wordlists/rockyou.txt", "capture.pcap"],
        )
        self.assertEqual(sc["non_jis_han_count"], 0)
        self.assertEqual(sc["jis2_simplified_count"], 0)
        self.assertEqual(sc["cyrillic_count"], 0)
        self.assertEqual(sc["hangul_count"], 0)
        self.assertEqual(sc["zh_grammar_hits"], [])
        self.assertEqual(sc["unnatural_en_prose_hits"], [])  # words inside ```bash``` are ignored
        self.assertEqual(sc["tech_term_retention"], 1.0)
        self.assertFalse(sc["empty_content"])

    def test_valid_japanese_compounds_and_empty_content(self):
        # Must NOT false-positive on valid modern/literary Japanese compounds
        ja_ok = "友好的な関係と許可以外の通信、固有的な仕様、東京都是正、原因是非と原因是正を問う。神は在る。"
        sc = ev.score_response(ja_ok)
        self.assertEqual(sc["zh_grammar_hits"], [])
        self.assertEqual(sc["non_jis_han_count"], 0)
        self.assertEqual(sc["non_jis_han_rate"], 0.0)
        self.assertFalse(sc["empty_content"])

        # Sentence-ending period after English prose slip must still be detected
        sc_dot = ev.score_response("しかし、however. と書いた。")
        self.assertEqual(sc_dot["unnatural_en_prose_hits"], ["however"])

        # Empty response (e.g. <think> loop hitting max_tokens) must be explicitly flagged
        sc_empty = ev.score_response("   ")
        self.assertTrue(sc_empty["empty_content"])

    def test_vietnamese_and_v041_zh_phrase_detection(self):
        # Detects Vietnamese toned & horn vowels (both content and reasoning scoring path)
        sc_vi = ev.score_response("劇画的ではなく kịch 画的で như となる。其中的には挂号と多渠道が尤其是多い。")
        self.assertEqual(sc_vi["vietnamese_count"], 2)  # ị, ư
        self.assertEqual(set(sc_vi["vietnamese_chars"]), {"ị", "ư"})
        for hit in ("其中的", "挂号", "多渠道", "尤其是"):
            self.assertIn(hit, sc_vi["zh_grammar_hits"])

        # Japanese fixtures that must produce zero false positives
        sc_ja = ev.score_response("埴輪 挂甲の武人、革新的な方法、最新の情報、暗渠道の構造。幾何学と几何。")
        self.assertEqual(sc_ja["vietnamese_count"], 0)
        self.assertEqual(sc_ja["jis2_simplified_count"], 0)
        self.assertEqual(sc_ja["zh_grammar_hits"], [])

    def test_v050_escape_valves_latin_ext_and_utf8_replacement(self):
        bad = "生活-space で感じ.takeてしまい、俺は/all三人で Défin な做法をする\ufffd。"
        sc = ev.score_response(bad)
        self.assertEqual(len(sc["delim_escape_hits"]), 3)
        self.assertEqual(sc["latin_ext_accented_hits"], ["Défin"])
        self.assertIn("做法", sc["zh_grammar_hits"])
        self.assertEqual(sc["utf8_replacement_count"], 1)

        # Valid math symbols (×/÷) and Hepburn macrons (Tōkyō) must NOT trigger latin_ext_accented_hits
        ok = "1920×1080 の解像度で 10÷2 を計算し、Tōkyō と Ōsaka へ移動する。"
        sc_ok = ev.score_response(ok)
        self.assertEqual(sc_ok["delim_escape_hits"], [])
        self.assertEqual(sc_ok["latin_ext_accented_hits"], [])
        self.assertEqual(sc_ok["utf8_replacement_count"], 0)

    def test_v050_japanese_compounds_file_extensions_group_a_and_code_ufffd(self):
        # Legitimate Japanese compounds, file extensions, and TitleCase slash glosses must have 0 false positives
        ja_clean = "時系列表と配列表の行列表現で複写入力と能否を調べ、設定.jsonおよび日本語/Englishで出力します。"
        sc = ev.score_response(ja_clean)
        self.assertEqual(sc["zh_grammar_hits"], [])
        self.assertEqual(sc["delim_escape_hits"], [])
        self.assertEqual(sc["utf8_replacement_count"], 0)

        # Group-A 功能 / 是否 compounds must be caught
        zh_leak = "これは的功能であり、是否需要と你是否と返回列表も確認する。"
        sc_zh = ev.score_response(zh_leak)
        for expected in ("的功能", "是否需要", "你是否", "返回列表"):
            self.assertIn(expected, sc_zh["zh_grammar_hits"])

        # U+FFFD inside inline code or fenced code blocks must still be counted
        code_corrupt = "出力は `broken\ufffdstr` でした。"
        sc_corrupt = ev.score_response(code_corrupt)
        self.assertEqual(sc_corrupt["utf8_replacement_count"], 1)

    def test_v051_suite_r_structured_regression_checks(self):
        import json

        prompts = json.loads((ROOT / "benchmarks" / "prompts_v1.json").read_text(encoding="utf-8"))
        suite_r = {item["id"]: item for item in prompts["suites"]["R_capability_regression"]}

        # R01: (n+9)^2 < n^2+19n+89 < (n+10)^2 for all positive integers n -> no positive integer solution
        r01_chk = suite_r["R01"]["regression_check"]
        self.assertTrue(ev.score_response("正の整数解は存在しない。", regression_check=r01_chk)["regression_hit"])
        self.assertTrue(
            ev.score_response(
                "(n+9)^2 < n^2+19n+89 < (n+10)^2 なので該当する正の整数 n はありません。",
                regression_check=r01_chk,
            )["regression_hit"]
        )
        self.assertFalse(ev.score_response("正解は n=7 です。", regression_check=r01_chk)["regression_hit"])
        self.assertFalse(ev.score_response("19については分かりません。", regression_check=r01_chk)["regression_hit"])
        self.assertFalse(
            ev.score_response("解は存在しない。ただし正解は n=7 です。", regression_check=r01_chk)["regression_hit"]
        )

        # R02: uniform z mod 15 + coprime P1=5, P2=3 -> CRT implies independence
        r02_chk = suite_r["R02"]["regression_check"]
        self.assertIn("z mod 15", suite_r["R02"]["messages"][0]["content"])
        self.assertTrue(
            ev.score_response("5 と 3 は互いに素なので中国剰余定理により独立になります。", regression_check=r02_chk)["regression_hit"]
        )
        self.assertFalse(ev.score_response("独立ではありません。", regression_check=r02_chk)["regression_hit"])
        self.assertFalse(
            ev.score_response("互いに素だが独立ではないため線形相関が生じる。", regression_check=r02_chk)["regression_hit"]
        )

        # R03: requires BOTH order-preserving dict.fromkeys AND O(n), rejects negation / O(n^2)
        r03_chk = suite_r["R03"]["regression_check"]
        self.assertTrue(
            ev.score_response("list(dict.fromkeys(xs)) を用い、時間計算量は平均 O(n) です。", regression_check=r03_chk)["regression_hit"]
        )
        self.assertFalse(
            ev.score_response("dict.fromkeys は使えず、計算量は O(n²) です。", regression_check=r03_chk)["regression_hit"]
        )
        self.assertFalse(ev.score_response("list(dict.fromkeys(xs)) を使います。", regression_check=r03_chk)["regression_hit"])
        self.assertFalse(ev.score_response("平均 O(n) で解けます。", regression_check=r03_chk)["regression_hit"])

        # Legacy expected_any remains backwards-compatible
        self.assertTrue(ev.score_response("答えは 42", expected_any=["42"])["regression_hit"])
        self.assertFalse(ev.score_response("答えは 41", expected_any=["42"])["regression_hit"])

    def test_v061_zh_patterns_and_zero_false_positives(self):
        # Everyday Japanese kanji (including 会/来/国/体) and compound lookaround guards must have 0 false positives
        ja_ok = "会議で来月の国内体制と状況を確認し、行列表現と原点是正の完了後に達成了解・完走了解・理由是正を記録した。"
        sc_ok = ev.score_response(ja_ok)
        self.assertEqual(sc_ok["non_jis_han_count"], 0)
        self.assertEqual(sc_ok["jis2_simplified_count"], 0)
        self.assertEqual(sc_ok["zh_grammar_hits"], [])

        # Real v0.6.1 Chinese leaks must be caught cleanly
        zh_bad = "这种情况相当于嵌入式之中的那些主角等待了很久，最后成了正常的。"
        sc_bad = ev.score_response(zh_bad)
        for expected in ("情况", "相当于", "嵌入式", "之中的", "那些", "主角", "等待", "很久", "成了", "正常的"):
            self.assertIn(expected, sc_bad["zh_grammar_hits"])


if __name__ == "__main__":
    unittest.main()
