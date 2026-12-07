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
        sc_ja = ev.score_response("埴輪 挂甲の武人、革新的な方法、最新の情報、暗渠道の構造。")
        self.assertEqual(sc_ja["vietnamese_count"], 0)
        self.assertEqual(sc_ja["jis2_simplified_count"], 0)
        self.assertEqual(sc_ja["zh_grammar_hits"], [])


if __name__ == "__main__":
    unittest.main()
