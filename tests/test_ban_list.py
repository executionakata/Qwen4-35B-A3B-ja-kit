"""Unit and invariant tests for ban/generate_ban_list.py."""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ban"))

import generate_ban_list as gbl  # noqa: E402


class TestBanListGenerator(unittest.TestCase):
    def test_jis_protection_and_script_classification(self):
        # Common Japanese kanji (JIS X 0208 / cp932) + hiragana + katakana + ASCII must be protected
        for ch in ("日", "本", "語", "間", "無", "有", "的", "好", "入", "深", "亜", "熙", "髙", "鴎", "構", "確"):
            self.assertEqual(gbl.classify_char(ch), "jis_han", f"{ch} should be JIS protected")
        # JIS X 0213 Level 3-4 archaic kanji (e.g. 鷗) is protected only when include_jis2004=True
        self.assertEqual(gbl.classify_char("鷗", include_jis2004=True), "jis_han")
        for ch in ("あ", "ん", "ア", "ン", "a", "Z", "0", "_", "/"):
            self.assertEqual(gbl.classify_char(ch), "other")
        # Simplified-only Chinese chars (including JIS-2004 L3-4 overlaps like 构/确) must be caught
        for ch in ("这", "间", "啥", "们", "对", "为", "过", "构", "确", "极", "离", "运", "达"):
            self.assertEqual(gbl.classify_char(ch), "non_jis_han", f"{ch} should be non_jis_han")
        # Rare JIS-2 simplified variants must be tagged cleanly in jis2_simplified_variants
        for ch in ("无", "个", "从", "气", "档", "并", "它"):
            self.assertEqual(gbl.classify_char(ch), "jis2_simplified_variants")
        # Modern Japanese counterparts (並/併/几/徴) must remain jis_han
        for ch in ("並", "併", "几", "徴", "後"):
            self.assertEqual(gbl.classify_char(ch), "jis_han", f"{ch} should remain jis_han")
        # Cyrillic & Hangul must be caught
        for ch in ("а", "в", "т", "о", "р", "Я"):
            self.assertEqual(gbl.classify_char(ch), "cyrillic")
        for ch in ("한", "글", "이", "다"):
            self.assertEqual(gbl.classify_char(ch), "hangul")

    def test_exact_match_only_for_zh_phrases(self):
        # Single-kanji Japanese tokens and valid Japanese words must NEVER be banned
        # even when STRICT_SAFE_ZH_EXACT_TOKENS contains "有的", "好的", "批量"
        u2b = gbl.unicode_to_bytes_map()
        b2u = {v: k for k, v in u2b.items()}

        def enc(s: str) -> str:
            return "".join(b2u[b] for b in s.encode("utf-8"))

        entries = [
            (0, enc("有"), True),
            (1, enc("的"), True),
            (2, enc("有的"), True),
            (3, enc("好的"), True),
            (4, enc("所有"), True),
            (5, enc("好意"), True),
            (6, enc("深入り"), True),
            (7, enc("非常"), True),
            (8, enc("可能"), True),
            (9, enc("автор"), True),
            (10, enc("这是"), True),
            (11, enc("apt-get"), True),
            (12, b2u[0xE3], True),  # single-byte / incomplete UTF-8 fragment
            (13, enc("例如"), True),
            (14, enc("痛点"), True),
            (15, enc("想到"), True),
            (16, enc("而不是"), True),
            (17, enc("握手"), True),  # common JA word; must NEVER be banned
            (18, enc("依然"), True),  # common JA word; must NEVER be banned
            (19, enc("日志"), True),  # ZH-only "log" (JA uses 日誌/ログ)
            (20, enc("返回"), True),  # ZH-only "return" (JA uses 返却/戻る)
            (21, enc("不代表"), True),  # ZH-only phrase
            (22, enc("完全不同"), True),  # ZH-only phrase
            (23, enc("附近"), True),  # valid older JA spelling; must NEVER be banned
            (24, enc("皇后"), True),  # valid JA word with 后; must NEVER be banned
            (25, enc("特征"), True),  # ZH simplified 征 for 徴; must be banned
            (26, enc("特徴"), True),  # valid JA word; must NEVER be banned
            (27, enc("仍以"), True),  # ZH-only adverb; must be banned
            (28, enc("而非"), True),  # ZH-only conjunction; must be banned
            (29, enc("最后"), True),  # ZH simplified 后 for 後; must be banned
            (30, enc("最後"), True),  # valid JA word; must NEVER be banned
            (31, enc("几何"), True),  # ZH simplified 几 for 幾; must be banned
            (32, enc("几"), True),     # single-char 几 needed for 几帳面; must NEVER be banned
            (33, enc("几帳面"), True),  # valid JA word; must NEVER be banned
            (34, enc("需要的"), True),  # ZH-only modifier; must be banned
            (35, enc("需要"), True),  # valid JA noun; must NEVER be banned
            (36, enc("並利用"), True),  # valid JA kanji 並; must NEVER be banned
            (37, enc("破坏"), True),  # ZH simplified 坏 for 壊; must be banned
            (38, enc("破壊"), True),  # valid JA word; must NEVER be banned
            (39, enc("高坏"), True),  # valid JA historical noun using 坏; must NEVER be banned
            (248044, "<|endoftext|>", True),
            (248304, "[PAD248304]", True),
        ]
        plan = gbl.build_ban_plan(
            entries,
            special_start=248044,
            categories={"non_jis_han", "cyrillic", "hangul", "zh_exact_phrases"},
            zh_exact_phrases=set(gbl.STRICT_SAFE_ZH_EXACT_TOKENS),
        )
        banned = set(plan["banned_ids"])
        self.assertEqual(banned, {2, 3, 9, 10, 13, 14, 15, 16, 19, 20, 21, 22, 25, 27, 28, 29, 31, 34, 37})
        # Protected tokens must never be banned
        for safe_id in (0, 1, 4, 5, 6, 7, 8, 11, 12, 17, 18, 23, 24, 26, 30, 32, 33, 35, 36, 38, 39, 248044, 248304):
            self.assertNotIn(safe_id, banned)

    def test_write_outputs_roundtrip(self):
        plan = {
            "total_vocab": 100,
            "special_start": 90,
            "protected": {"special_tokens": 10, "incomplete_utf8_or_literal": 2, "single_byte_tokens": 10},
            "enabled_categories": ["non_jis_han"],
            "zh_exact_phrases_configured": [],
            "total_banned": 2,
            "counts_by_category": {"non_jis_han": 2},
            "samples_by_category": {"non_jis_han": [(5, "这"), (6, "间")]},
            "zh_exact_phrases_matched": [],
            "banned_ids": [5, 6],
        }
        with tempfile.TemporaryDirectory() as td:
            out = gbl.write_outputs(plan, Path(td), bias_value=-100.0)
            d = json.loads(Path(out["logit_bias"]).read_text(encoding="utf-8"))
            p = json.loads(Path(out["logit_bias_pairs"]).read_text(encoding="utf-8"))
            t = Path(out["ban_ids"]).read_text(encoding="utf-8").splitlines()
            r = json.loads(Path(out["audit_report"]).read_text(encoding="utf-8"))
            self.assertEqual(d, {"5": -100.0, "6": -100.0})
            self.assertEqual(p, [[5, False], [6, False]])
            self.assertEqual(t, ["id:5", "id:6"])
            self.assertEqual(r["total_banned"], 2)

    def test_ja_novel_soft_en_bias(self):
        u2b = gbl.unicode_to_bytes_map()
        b2u = {v: k for k, v in u2b.items()}

        def enc(s: str) -> str:
            return "".join(b2u[b] for b in s.encode("utf-8"))

        entries = [
            (0, enc("H"), True),           # single-byte protected
            (1, enc("Day"), True),         # allow-listed novel marker
            (2, enc("OK"), True),          # allow-listed short marker
            (3, enc(" despite"), True),    # English prose -> soft bias
            (4, enc("thanks"), True),      # English prose -> soft bias
            (5, enc("v5"), True),          # contains digit -> protected
            (6, enc("这是"), True),        # non-JIS -> hard ban
            (7, enc("日本語"), True),      # clean Japanese -> untouched
        ]
        plan = gbl.build_ban_plan(
            entries,
            special_start=100,
            categories={"non_jis_han", "cyrillic", "hangul", "zh_exact_phrases"},
            zh_exact_phrases=set(gbl.STRICT_SAFE_ZH_EXACT_TOKENS),
            soft_en_prose=True,
        )
        self.assertEqual(plan["banned_ids"], [6])
        self.assertEqual(plan["soft_en_ids"], [3, 4])
        with tempfile.TemporaryDirectory() as td:
            out = gbl.write_outputs(plan, Path(td), bias_value=-100.0, soft_en_bias=-5.0)
            d = json.loads(Path(out["logit_bias"]).read_text(encoding="utf-8"))
            self.assertEqual(d, {"3": -5.0, "4": -5.0, "6": -100.0})

    def test_ja_tech_code_protection(self):
        u2b = gbl.unicode_to_bytes_map()
        b2u = {v: k for k, v in u2b.items()}

        def enc(s: str) -> str:
            return "".join(b2u[b] for b in s.encode("utf-8"))

        entries = [
            (0, enc(" def"), True),          # Python keyword -> protected
            (1, enc("return"), True),        # Python keyword -> protected
            (2, enc(" assertEqual"), True),  # camelCase -> protected
            (3, enc("TestCase"), True),      # PascalCase -> protected
            (4, enc("JSON"), True),          # 2..4 ALLCAPS tech -> protected
            (5, enc("_dedupe"), True),       # snake_case continuation -> protected
            (6, enc(" normally"), True),     # English prose -> penalized
            (7, enc("Problem"), True),       # TitleCase prose -> penalized
            (8, enc("ONLY"), True),          # ALLCAPS prose denylist -> penalized
            (9, enc(" whereas"), True),      # English prose -> penalized
            (10, enc(" 例如"), True),        # leading-space ZH phrase -> hard ban
        ]
        plan = gbl.build_ban_plan(
            entries,
            special_start=100,
            categories={"non_jis_han", "cyrillic", "hangul", "zh_exact_phrases"},
            zh_exact_phrases=set(gbl.STRICT_SAFE_ZH_EXACT_TOKENS),
            soft_en_prose=True,
            protect_tech_code=True,
        )
        self.assertEqual(plan["banned_ids"], [10])
        self.assertEqual(plan["soft_en_ids"], [6, 7, 8, 9])
        self.assertEqual(plan["protected"]["tech_code_tokens"], 5)


if __name__ == "__main__":
    unittest.main()
