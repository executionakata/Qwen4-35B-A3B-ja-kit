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
        # Common Japanese kanji (JIS X 0208 / cp932) + 2010 Joyo & common non-CP932 Japanese kanji must be protected
        for ch in ("日", "本", "語", "間", "無", "有", "的", "好", "入", "深", "亜", "熙", "髙", "鴎", "構", "確"):
            self.assertEqual(gbl.classify_char(ch), "jis_han", f"{ch} should be JIS protected")
        for ch in ("剝", "頰", "塡", "𠮟", "麴", "鷗", "驒", "彅", "𠮷", "醬", "麵"):
            self.assertEqual(gbl.classify_char(ch), "jis_han", f"{ch} should be protected by default")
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
            (14, enc("痛点"), True),  # legitimate Japanese medical/standard term; must NEVER be banned
            (15, enc("想到"), True),  # dictionary Japanese compound; must NEVER be banned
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
            (31, enc("几乎"), True),  # ZH simplified 几 for 幾; must be banned
            (32, enc("几"), True),     # single-char 几 needed for 几帳面; must NEVER be banned
            (33, enc("几帳面"), True),  # valid JA word; must NEVER be banned
            (34, enc("需要的"), True),  # ZH-only modifier; must be banned
            (35, enc("需要"), True),  # valid JA noun; must NEVER be banned
            (36, enc("並利用"), True),  # valid JA kanji 並; must NEVER be banned
            (37, enc("破坏"), True),  # ZH simplified 坏 for 壊; must be banned
            (38, enc("破壊"), True),  # valid JA word; must NEVER be banned
            (39, enc("高坏"), True),  # valid JA historical noun using 坏; must NEVER be banned
            (40, enc("几何"), True),  # v0.5.0: protected for archaic JA いくばく; must NEVER be banned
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
        self.assertEqual(banned, {2, 3, 9, 10, 13, 16, 19, 20, 21, 22, 25, 27, 28, 29, 31, 34, 37})
        # Protected tokens (including 痛点=14, 想到=15, and 几何=40) must never be banned
        for safe_id in (0, 1, 4, 5, 6, 7, 8, 11, 12, 14, 15, 17, 18, 23, 24, 26, 30, 32, 33, 35, 36, 38, 39, 40, 248044, 248304):
            self.assertNotIn(safe_id, banned)

    def test_v060_zh_exact_tokens_and_japanese_collision_guards(self):
        u2b = gbl.unicode_to_bytes_map()
        b2u = {v: k for k, v in u2b.items()}

        def enc(s: str) -> str:
            return "".join(b2u[b] for b in s.encode("utf-8"))

        must_ban = ("熟悉", "熟悉的", "随机", "机器", "与其", "鼻子", "做了", "想想", "拆除", "代号", "清洗", "托付", "水杯", "手册", "商城", "背影", "人群", "没有")
        must_keep = ("版本", "退休", "不能", "不要", "所以", "算法", "渠道", "熟知", "機器", "退職", "無作為")
        entries = [(i, enc(tok), True) for i, tok in enumerate(must_ban + must_keep)]
        plan = gbl.build_ban_plan(
            entries,
            special_start=1000,
            categories={"zh_exact_phrases"},
            zh_exact_phrases=set(gbl.STRICT_SAFE_ZH_EXACT_TOKENS),
        )
        banned = set(plan["banned_ids"])
        for i, tok in enumerate(must_ban):
            self.assertIn(i, banned, f"v0.6.0 ZH token {tok!r} should be banned")
        for j, tok in enumerate(must_keep, start=len(must_ban)):
            self.assertNotIn(j, banned, f"Japanese/protected word {tok!r} must NOT be banned")

    def test_v061_zh_exact_tokens_bpe_collision_guards_and_jis1_safe_prefixes(self):
        u2b = gbl.unicode_to_bytes_map()
        b2u = {v: k for k, v in u2b.items()}
        enc_b = lambda raw: "".join(b2u[b] for b in raw)
        enc = lambda s: enc_b(s.encode("utf-8"))

        # 1) All 24 v0.6.1 BPE-audited pure-ZH tokens must be banned; BPE-colliding & everyday JA kanji must NEVER be banned
        must_ban_v061 = (
            "嵌入式", "知其", "之中的", "醉了", "醉酒", "麻醉", "陶醉",
            "的一些", "的一部分", "的一年里", "的一款",
            "情况", "的情况", "情况下", "相当于", "理由是", "很久", "等待",
            "正常的", "走了", "那些", "永不", "成了", "主角",
        )
        must_keep_v061 = ("列表", "点是", "恤", "版本", "功能", "挂", "醉", "熏", "嵌入", "之中", "会", "来", "国", "体", "状況", "麻酔", "陶酔")
        entries = [(i, enc(tok), True) for i, tok in enumerate(must_ban_v061 + must_keep_v061)]
        plan = gbl.build_ban_plan(
            entries,
            special_start=1000,
            categories=gbl.resolve_ban_categories("ja-strict"),
            zh_exact_phrases=set(gbl.STRICT_SAFE_ZH_EXACT_TOKENS),
        )
        banned = set(plan["banned_ids"])
        for i, tok in enumerate(must_ban_v061):
            self.assertIn(i, banned, f"v0.6.1 ZH token {tok!r} should be hard-banned")
        for j, tok in enumerate(must_keep_v061, start=len(must_ban_v061)):
            self.assertNotIn(j, banned, f"Protected JA/soft token {tok!r} must NOT be hard-banned")

        # 2) Verify exact JIS X 0208 Level 1 kanji count (2,965) via stdlib euc_jp
        jis1_count = sum(1 for cp in range(0x4E00, 0xA000) if gbl.is_jis_level1_kanji(chr(cp)))
        self.assertEqual(jis1_count, 2965)
        for ch in ("会", "来", "国", "体", "恋", "悪", "悩"):
            self.assertTrue(gbl.is_jis_level1_kanji(ch), f"{ch} must be JIS Level 1")
            self.assertEqual(gbl.classify_char(ch), "jis_han", f"{ch} must be jis_han")

        # 3) collect_jis1_safe_cjk_2byte_prefixes: 0xE6 0x81 is selected ONLY when all its reachable JIS1 kanji
        #    exist as standalone 1-char tokens, and fail-closed excluded when any JIS1 kanji is missing!
        jis1_in_e681 = [
            chr(((0xE6 & 0x0F) << 12) | ((0x81 & 0x3F) << 6) | (b2 & 0x3F))
            for b2 in range(0x80, 0xC0)
            if gbl.is_jis_level1_kanji(chr(((0xE6 & 0x0F) << 12) | ((0x81 & 0x3F) << 6) | (b2 & 0x3F)))
        ]
        self.assertGreater(len(jis1_in_e681), 0)
        cats = gbl.resolve_ban_categories("ja-strict")

        # Missing one JIS1 kanji -> fail-closed excluded
        entries_missing = [(i, enc(ch), True) for i, ch in enumerate(jis1_in_e681[:-1])] + [
            (99, enc_b(b"\xe6\x81"), True),
        ]
        res_missing = gbl.collect_jis1_safe_cjk_2byte_prefixes(entries_missing, special_start=500, categories=cats)
        self.assertNotIn(99, res_missing)

        # All JIS1 kanji present standalone -> 0xE6 0x81 (covers non-JIS 恻/恶/恼/恳) IS selected
        entries_complete = [(i, enc(ch), True) for i, ch in enumerate(jis1_in_e681)] + [
            (99, enc_b(b"\xe6\x81"), True),
        ]
        res_complete = gbl.collect_jis1_safe_cjk_2byte_prefixes(entries_complete, special_start=500, categories=cats)
        self.assertEqual(res_complete, {99: "utf8_2b:e681"})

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
            out = gbl.write_outputs(plan, Path(td), bias_value=-50.0)
            d = json.loads(Path(out["logit_bias"]).read_text(encoding="utf-8"))
            p = json.loads(Path(out["logit_bias_pairs"]).read_text(encoding="utf-8"))
            t = Path(out["ban_ids"]).read_text(encoding="utf-8").splitlines()
            r = json.loads(Path(out["audit_report"]).read_text(encoding="utf-8"))
            self.assertEqual(d, {"5": -50.0, "6": -50.0})
            # Hard bans in pairs format must always emit False regardless of numeric bias value
            self.assertEqual(p, [[5, False], [6, False]])
            self.assertEqual(t, ["id:5", "id:6"])
            self.assertEqual(r["total_banned"], 2)

    def test_tokenizer_json_added_tokens_and_decoder_detection(self):
        with tempfile.TemporaryDirectory() as td:
            tok_path = Path(td) / "tokenizer.json"
            tok_path.write_text(
                json.dumps({
                    "decoder": {"type": "Metaspace"},
                    "model": {"vocab": {"日本": 0, "视频": 1}},
                    "added_tokens": [
                        {"id": 2, "content": "カスタム", "special": False},
                        {"id": 3, "content": "<|eos|>", "special": True},
                    ],
                }),
                encoding="utf-8",
            )
            entries, special_start = gbl.load_vocab_entries(tok_path)
            self.assertEqual(len(entries), 4)
            self.assertEqual(special_start, 3)
            self.assertEqual(entries[0][2], "metaspace")

            # Non-special added_tokens with no special tokens must NOT be shielded by special_start
            tok_nospec = Path(td) / "tok_nospec.json"
            tok_nospec.write_text(
                json.dumps({
                    "decoder": {"type": "ByteLevel"},
                    "model": {"vocab": {"a": 0, "b": 1}},
                    "added_tokens": [{"id": 5, "content": "视频", "special": False}],
                }),
                encoding="utf-8",
            )
            e2, s2, sp2 = gbl.load_vocab_with_specials(tok_nospec)
            self.assertEqual(s2, 6)
            self.assertEqual(sp2, set())
            plan2 = gbl.build_ban_plan(e2, special_start=s2, special_ids=sp2, categories={"non_jis_han"}, zh_exact_phrases=set())
            self.assertEqual(plan2["banned_ids"], [5])

            # Leading & middle special tokens containing foreign scripts MUST remain protected!
            b2u = {v: k for k, v in gbl.unicode_to_bytes_map().items()}
            enc = lambda s: "".join(b2u[b] for b in s.encode("utf-8"))
            tok_lead = Path(td) / "tok_lead_special.json"
            tok_lead.write_text(
                json.dumps({
                    "decoder": {"type": "ByteLevel"},
                    "model": {"vocab": {enc("a"): 1, enc("视频"): 3}},
                    "added_tokens": [
                        {"id": 0, "content": "<끝>", "special": True},
                        {"id": 2, "content": "<视频>", "special": True},
                        {"id": 4, "content": "<eos>", "special": True},
                    ],
                }),
                encoding="utf-8",
            )
            e3, s3, sp3 = gbl.load_vocab_with_specials(tok_lead)
            self.assertEqual(sp3, {0, 2, 4})
            self.assertEqual(s3, 4)
            plan3 = gbl.build_ban_plan(
                e3, special_start=s3, special_ids=sp3, categories={"non_jis_han", "hangul"}, zh_exact_phrases=set()
            )
            self.assertEqual(plan3["banned_ids"], [3])  # Only normal token 3; special 0, 2, 4 protected!

            # Non-finite bias must be rejected (no RFC 8259 -Infinity/NaN JSON)
            with self.assertRaises(ValueError):
                gbl.write_outputs(plan2, Path(td) / "out_inf", bias_value=float("-inf"))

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

    def test_vietnamese_classification_and_v041_collision_guards(self):
        # Vietnamese toned vowels (U+1EA0..U+1EF9) + horn vowels (Ơ/ơ/Ư/ư)
        for ch in ("\u1ea0", "\u1ecb", "\u1ef9", "Ơ", "ơ", "Ư", "ư"):
            self.assertEqual(gbl.classify_char(ch), "vietnamese", f"{ch!r} should be vietnamese")
        # Adjacent boundaries & non-Vietnamese Latin must stay "other"
        for ch in ("\u1e9f", "\u1efa", "ẞ", "Ẁ", "ḍ", "ṭ", "ṇ", "ō", "ū", "đ", "Đ", "ă", "Ă"):
            self.assertEqual(gbl.classify_char(ch), "other", f"{ch!r} should remain other")

        # Unified resolver: ja-strict includes vietnamese; ja-zh-only excludes it; --keep-vietnamese removes it
        self.assertIn("vietnamese", gbl.resolve_ban_categories("ja-strict"))
        self.assertNotIn("vietnamese", gbl.resolve_ban_categories("ja-strict", keep_vietnamese=True))
        self.assertNotIn("vietnamese", gbl.resolve_ban_categories("ja-zh-only"))
        self.assertIn("vietnamese", gbl.resolve_ban_categories("ja-scripts-only"))

        # Canonical GGUF special ID keys must be registered
        for key in (
            "tokenizer.ggml.unknown_token_id",
            "tokenizer.ggml.separator_token_id",
            "tokenizer.ggml.padding_token_id",
        ):
            self.assertIn(key, gbl._GGUF_SPECIAL_ID_KEYS)

        # Rejected Japanese/BPE collision candidates MUST NOT be in STRICT_SAFE_ZH_EXACT_TOKENS or JIS2
        for keep_ja in (
            "挂", "新的", "其他", "渠道", "其中", "其中最", "更新的", "清新的", "最新的",
            "全新的", "新的一", "新的一年", "及其他", "其他人", "其他方式", "尤其", "及其",
        ):
            self.assertNotIn(keep_ja, gbl.STRICT_SAFE_ZH_EXACT_TOKENS)
            self.assertNotIn(keep_ja, gbl.JIS2_SIMPLIFIED_VARIANTS)

        # Build plan with vietnamese + new multi-char safe ZH phrases without KeyError
        b2u = {v: k for k, v in gbl.unicode_to_bytes_map().items()}
        enc = lambda s: "".join(b2u[b] for b in s.encode("utf-8"))
        entries = [
            (0, enc(" kịch"), True),
            (1, enc(" như"), True),
            (2, enc("挂"), True),       # protected for 埴輪 挂甲の武人
            (3, enc("挂号"), True),     # multi-char ZH-only -> banned
            (4, enc("多渠道"), True),   # multi-char ZH-only -> banned
            (5, enc("其中的"), True),   # multi-char ZH-only -> banned
            (6, enc("在新的"), True),   # multi-char ZH-only -> banned
            (7, enc("尤其是"), True),   # multi-char ZH-only -> banned
            (8, enc("新的"), True),     # protected for 革新的 -> [革, 新的]
            (9, enc("暗渠道"), True),   # protected
        ]
        plan = gbl.build_ban_plan(
            entries,
            special_start=100,
            categories=gbl.resolve_ban_categories("ja-strict"),
            zh_exact_phrases=set(gbl.STRICT_SAFE_ZH_EXACT_TOKENS),
        )
        self.assertEqual(set(plan["banned_ids"]), {0, 1, 3, 4, 5, 6, 7})
        self.assertEqual(plan["counts_by_category"]["vietnamese"], 2)


if __name__ == "__main__":
    unittest.main()
