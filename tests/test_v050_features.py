#!/usr/bin/env python3
"""Unit and regression tests for Qwen4-35B-A3B-ja-kit v0.5.0 (Milestones M0–M3):
  - M0: extract_and_build_cvec.read_dump_layer strict EOF check (plain & +routing IDs) and no L39 duplicate
  - M1: Static 2-byte incomplete UTF-8 prefix reachability audit + clean-room Group-A ZH + 几何 protection
  - M2: Paired Loop-Invariant Ridge pass-gap suppression + extract_probe.py artifact bundle & GGUF tensor loader
  - M3: --profile novel allowlist-inverted escape-valve closure vs coding non-regression,
        importance-weighted Q6_K quantization, qwen4_ja_kit.* duplicate KV guard, double-patch guard.
"""
from __future__ import annotations

import json
import os
import struct
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(ROOT / "ban"))
sys.path.insert(0, str(ROOT / "head"))
sys.path.insert(0, str(ROOT / "cvec"))

import build_conditional_head as bch  # noqa: E402
import extract_and_build_cvec as cvec  # noqa: E402
import extract_probe as ep  # noqa: E402
import generate_ban_list as gbl  # noqa: E402
import patch_lm_head_ja as plh  # noqa: E402
from test_patch_lm_head import _build_synthetic_gguf  # noqa: E402


class TestV050Features(unittest.TestCase):
    def test_m0_cvec_read_dump_layer_eof_guard_and_no_l39_duplicate(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "bucket"
            T, N, K = 4, 8, 2
            mat = np.ones((T, N), dtype="<f4")
            routes = np.zeros((T, K), dtype="<i4")

            # 1. Exact plain (24 + 4*T*N) -> OK
            f0 = Path(f"{p}.L1")
            f0.write_bytes(struct.pack("<3q", T, N, 0) + mat.tobytes())
            got0 = cvec.read_dump_layer(p, 1)
            self.assertEqual(got0.shape, (T, N))

            # 2. Exact with trailing routing IDs (24 + 4*T*N + 4*T*K) -> OK
            f1 = Path(f"{p}.L2")
            f1.write_bytes(struct.pack("<3q", T, N, K) + mat.tobytes() + routes.tobytes())
            got1 = cvec.read_dump_layer(p, 2)
            self.assertEqual(got1.shape, (T, N))

            # 3. Appended 2nd pass (2x size) -> MUST fail-closed with ValueError
            f2 = Path(f"{p}.L3")
            rec = struct.pack("<3q", T, N, K) + mat.tobytes() + routes.tobytes()
            f2.write_bytes(rec + rec)
            with self.assertRaises(ValueError):
                cvec.read_dump_layer(p, 3)

    def test_m1_static_incomplete_utf8_2byte_prefix_audit_and_zh_group_a(self) -> None:
        u2b = gbl.unicode_to_bytes_map()
        b2u = {v: k for k, v in u2b.items()}
        enc_b = lambda raw: "".join(b2u[b] for b in raw)
        enc = lambda s: enc_b(s.encode("utf-8"))

        # Include complete standalone tokens for 缶/缸/缺 so 0xE7 0xBC (缲 prefix, 61/64 non-JIS) qualifies as hard-ban
        entries = [
            (0, enc("缶"), True),
            (1, enc("缸"), True),
            (2, enc("缺"), True),
            (3, enc("谷"), True),              # 0xE8 0xB0 still has 谺/谿 missing -> stays soft, NOT hard-banned!
            (4, enc_b(b"\xe7\xbb"), True),     # 0xE7 0xBB (绫 block): 64/64 non-JIS -> hard-ban in ja-strict & ja-zh-only
            (5, enc_b(b"\xe7\xbc"), True),     # 0xE7 0xBC (缲 block): 61/64 non-JIS, all 3 allowed in vocab -> hard-ban
            (6, enc_b(b"\xe8\xb0"), True),     # 0xE8 0xB0 (谏 block): 61/64 non-JIS, 谺/谿 missing -> soft only
            (7, enc_b(b"\xec\x9d"), True),     # 0xEC 0x9D (Hangul block): 64/64 Hangul -> hard-ban in ja-strict, kept in ja-zh-only!
            (8, enc("做法"), True),            # Group-A pure ZH -> hard-ban
            (9, enc("想象力"), True),          # Group-A pure ZH -> hard-ban
            (10, enc("之内"), True),           # JA name/place collision (堀之内) -> MUST stay protected
            (11, enc("功能"), True),           # Archaic JA 功能書き -> kept out of hard-ban (novel soft only)
            (12, enc("几何"), True),           # Rare JA いくばく -> kept out of hard-ban
        ]

        plan_strict = gbl.build_ban_plan(
            entries,
            special_start=100,
            categories=gbl.resolve_ban_categories("ja-strict"),
            zh_exact_phrases=set(gbl.STRICT_SAFE_ZH_EXACT_TOKENS),
        )
        self.assertEqual(set(plan_strict["banned_ids"]), {4, 5, 7, 8, 9})
        self.assertEqual(plan_strict["counts_by_category"]["incomplete_utf8_banned_prefix"], 3)
        self.assertNotIn(6, plan_strict["banned_ids"])  # 0xE8 0xB0 kept out of hard-ban
        for safe_tid in (0, 1, 2, 3, 10, 11, 12):
            self.assertNotIn(safe_tid, plan_strict["banned_ids"])

        # ja-zh-only must keep Hangul 2-byte prefix (7) while still banning Simplified Chinese prefixes (4, 5)!
        plan_zh = gbl.build_ban_plan(
            entries,
            special_start=100,
            categories=gbl.resolve_ban_categories("ja-zh-only"),
            zh_exact_phrases=set(gbl.STRICT_SAFE_ZH_EXACT_TOKENS),
        )
        self.assertEqual(set(plan_zh["banned_ids"]), {4, 5, 8, 9})
        self.assertNotIn(7, plan_zh["banned_ids"])

        # Soft 2-byte prefix detector catches 0xE8 0xB0 (tid 6)
        hard_p, soft_p = gbl.classify_incomplete_utf8_2byte_prefixes(
            entries, special_start=100, categories=gbl.resolve_ban_categories("ja-strict")
        )
        self.assertEqual(set(hard_p.keys()), {4, 5, 7})
        self.assertEqual(set(soft_p.keys()), {6})

    def test_m2_paired_loop_invariant_ridge_reduces_pass_drift_and_bundle_roundtrip(self) -> None:
        rng = np.random.default_rng(123)
        n, d = 240, 32
        y = np.array([1.0] * 120 + [0.0] * 120, dtype=np.float32)
        w = np.ones(n, dtype=np.float32)
        # Signal lives on dim 0 (loop-invariant) AND dim 1 (loop-unstable: flips/shifts on lp2!)
        H1 = rng.normal(0.0, 0.3, size=(n, d)).astype(np.float32)
        H1[:, 0] += 2.0 * y
        H1[:, 1] += 2.0 * y
        H2 = H1.copy()
        H2[:, 1] -= 3.0 * y  # Huge pass-2 drift on dim 1 only!

        a_plain = ep.fit_paired_loop_invariant_ridge(H1, H2, y, w, lam=1.0, gamma=0.0)
        a_inv = ep.fit_paired_loop_invariant_ridge(H1, H2, y, w, lam=1.0, gamma=50.0)
        drift_plain = float(np.mean(np.abs((H2 - H1) @ a_plain)))
        drift_inv = float(np.mean(np.abs((H2 - H1) @ a_inv)))
        self.assertLess(drift_inv, drift_plain * 0.25)
        self.assertGreater(ep.roc_auc(y, H1 @ a_inv), 0.99)
        self.assertGreater(ep.roc_auc(y, H2 @ a_inv), 0.99)

        # Save & reload probe bundle (.npz with h_sq_mean + metadata)
        with tempfile.TemporaryDirectory() as td:
            out_prefix = Path(td) / "test_probe"
            fit_res = {
                "a_ja": a_inv,
                "a_raw": a_inv,
                "h_sq_mean": np.mean(H1 ** 2, axis=0).astype(np.float32),
                "cal_scale": 1.0,
                "best_lambda": 1.0,
                "best_gamma": 50.0,
                "report": {"dim": d},
            }
            saved = ep.save_probe_artifacts(out_prefix, fit_res, {"version": "0.5.0", "dim": d})
            a_loaded, hm_loaded, meta_loaded, sha_loaded = bch.load_probe_bundle(Path(saved["npz"]))
            self.assertTrue(np.allclose(a_loaded, a_inv))
            self.assertIsNotNone(hm_loaded)
            self.assertTrue(np.allclose(hm_loaded, fit_res["h_sq_mean"]))
            self.assertEqual(meta_loaded["version"], "0.5.0")
            self.assertEqual(len(sha_loaded), 64)

    def test_m3_novel_allowlist_inversion_vs_coding_protection(self) -> None:
        u2b = gbl.unicode_to_bytes_map()
        b2u = {v: k for k, v in u2b.items()}
        enc_b = lambda raw: "".join(b2u[b] for b in raw)
        enc = lambda s: enc_b(s.encode("utf-8"))

        toks = [
            enc("-space"),      # 0: delimiter escape -> coding SAFE, novel DAMPED (3.0)
            enc(".take"),       # 1: delimiter escape -> coding SAFE, novel DAMPED (3.0)
            enc("/all"),        # 2: delimiter escape -> coding SAFE, novel DAMPED (3.0)
            enc("_DIRECT_"),    # 3: enclosed ALLCAPS -> coding SAFE, novel DAMPED (2.2)
            enc("form"),        # 4: TECH_CODE_ALLOWLIST -> coding SAFE, novel DAMPED (3.0)
            enc("ROLE"),        # 5: 4-char ALLCAPS -> coding SAFE, novel DAMPED (2.2)
            enc(" IN"),         # 6: 2-char ALLCAPS -> coding SAFE, novel DAMPED (2.2)
            enc(" In"),         # 7: 2-char TitleCase -> coding DAMPED (0.8), novel DAMPED (1.8)
            enc(" Go"),         # 8: 2-char tech TitleCase -> coding SAFE, novel SAFE (in proper noun allowlist)
            enc("Défin"),       # 9: Latin-1 accented -> coding SAFE, novel DAMPED (3.0)
            enc("için"),        # 10: Latin-1 accented -> coding SAFE, novel DAMPED (3.0)
            enc("×"),           # 11: math symbol U+00D7 -> BOTH SAFE!
            enc("÷"),           # 12: math symbol U+00F7 -> BOTH SAFE!
            enc("Tōkyō"),       # 13: Hepburn macrons -> BOTH SAFE!
            enc("LINE"),        # 14: modern JA everyday acronym -> BOTH SAFE!
            enc("cm"),          # 15: unit -> BOTH SAFE!
            enc("功能"),        # 16: Group-A ZH soft -> coding SAFE, novel DAMPED (2.5)
            enc_b(b"\xe8\xb0"), # 17: 0xE8 0xB0 (谏 prefix) -> coding SAFE, novel DAMPED (3.5)
        ]
        entries = [(i, t, True) for i, t in enumerate(toks)]

        # Coding mode: strict code safety (delimiters, TECH_CODE_ALLOWLIST, ALLCAPS, Latin-1/Ext untouched);
        # v0.6.1 enables conditional zh_soft (tid=16 '功能' -> 2.5) and optional soft_utf8_prefix_ids (tid=17 -> 5.0).
        pen_c, _ = bch.build_conditional_en_penalties(
            entries, hard_ban_set=set(), special_start=100, profile="coding", alpha_lower=2.0, alpha_title=0.8
        )
        for code_safe in (0, 1, 2, 3, 4, 5, 6, 8, 9, 10, 11, 12, 13, 14, 15, 17):
            self.assertNotIn(code_safe, pen_c, f"coding mode must keep tid={code_safe} untouched")
        self.assertEqual(pen_c.get(7), 0.8)   # 2-letter TitleCase " In" caught
        self.assertEqual(pen_c.get(16), 2.5)  # v0.6.1 zh_soft active on coding too

        # Coding mode with explicit soft_utf8_prefix_ids damps tid=17 at 5.0; alpha_*=0.0 disables both cleanly
        pen_c_pref, _ = bch.build_conditional_en_penalties(
            entries, hard_ban_set=set(), special_start=100, profile="coding", soft_utf8_prefix_ids={17}
        )
        self.assertEqual(pen_c_pref.get(17), 5.0)
        pen_c_off, _ = bch.build_conditional_en_penalties(
            entries,
            hard_ban_set=set(),
            special_start=100,
            profile="coding",
            alpha_utf8_prefix=0.0,
            alpha_zh_soft=0.0,
            soft_utf8_prefix_ids={17},
        )
        self.assertNotIn(16, pen_c_off)
        self.assertNotIn(17, pen_c_off)

        # Novel mode: allowlist-inverted escape-valve closure!
        pen_n, cnt_n = bch.build_conditional_en_penalties(
            entries,
            hard_ban_set=set(),
            special_start=100,
            profile="novel",
            alpha_lower=3.0,
            alpha_title=1.8,
            soft_utf8_prefix_ids={17},
        )
        for tid in (0, 1, 2, 4):
            self.assertEqual(pen_n.get(tid), 3.0, f"tid={tid} should be damped at 3.0")
        for tid in (3, 5, 6):
            self.assertEqual(pen_n.get(tid), 2.2, f"tid={tid} should be ALLCAPS damped at 2.2")
        self.assertEqual(pen_n.get(7), 1.8)
        for tid in (9, 10):
            self.assertEqual(pen_n.get(tid), 3.0, f"tid={tid} Latin-1/Ext should be damped at 3.0")
        self.assertEqual(pen_n.get(16), 2.5)
        self.assertEqual(pen_n.get(17), 5.0)
        # Protected everyday/math/macron tokens MUST stay 0.0
        for safe_tid in (8, 11, 12, 13, 14, 15):
            self.assertNotIn(safe_tid, pen_n, f"safe tid={safe_tid} must remain untouched")
        self.assertEqual(cnt_n["latin_ext_accented"], 2)
        self.assertEqual(cnt_n["utf8_2b_soft_prefix"], 1)
        self.assertEqual(cnt_n["zh_jis_soft"], 1)

    def test_m3_weighted_q6_k_beats_or_matches_rtn_and_prevents_duplicate_kv_and_double_patch(self) -> None:
        rng = np.random.default_rng(99)
        ne0 = 256
        w = rng.normal(0.0, 0.05, size=(12, ne0)).astype(np.float32)
        # Highly skewed second-moment channel weights (realistic RMSNorm outliers)
        h_sq = np.ones(ne0, dtype=np.float32)
        h_sq[::16] = 400.0

        q_rtn = bch.quantize_q6_k(w)
        q_w = bch.quantize_q6_k_weighted(w, h_sq)
        w_rtn = bch.dequantize_q6_k(q_rtn).reshape(12, ne0)
        w_w = bch.dequantize_q6_k(q_w).reshape(12, ne0)
        err_rtn = float(np.sum(((w_rtn - w) ** 2) * h_sq[None, :]))
        err_w = float(np.sum(((w_w - w) ** 2) * h_sq[None, :]))
        self.assertLessEqual(err_w, err_rtn)

        # Tiny delta safeguard: if target == original dequantized weights, keeping orig_raw_blocks yields exact 0 error
        q_orig = bch.quantize_q6_k(w)
        w_orig = bch.dequantize_q6_k(q_orig).reshape(12, ne0)
        q_keep = bch.quantize_q6_k_weighted(w_orig, h_sq, orig_raw_blocks=q_orig)
        self.assertTrue(np.array_equal(q_keep, q_orig))

        # Test duplicate KV guard on re-extract + double-patch fail-closed guard via CLI
        b2u = {v: k for k, v in gbl.unicode_to_bytes_map().items()}
        enc = lambda s: "".join(b2u[b] for b in s.encode("utf-8"))
        tokens = [enc("日本"), enc(" normally"), enc("视频"), "<|im_end|>"]
        with tempfile.TemporaryDirectory() as td:
            src = Path(td) / "src.gguf"
            h1 = Path(td) / "head1.gguf"
            h2 = Path(td) / "head2.gguf"
            probe = Path(td) / "probe.npz"
            _build_synthetic_gguf(src, tokens=tokens, ne0=ne0, ttype=14, row_bytes=210)
            a_ja = np.zeros(ne0, dtype=np.float32)
            a_ja[0] = 0.05
            np.savez(probe, a_ja=a_ja, h_sq_mean=h_sq)

            # First build succeeds and embeds qwen4_ja_kit.* metadata
            rc1 = bch.main([
                "--gguf", str(src), "--probe", str(probe), "--profile", "novel",
                "--extract-cond-head-gguf", str(h1),
            ])
            self.assertEqual(rc1, 0)
            kit_meta = plh.read_gguf_kit_metadata(h1)
            self.assertEqual(kit_meta.get("qwen4_ja_kit.version"), "0.6.1")
            self.assertEqual(kit_meta.get("qwen4_ja_kit.profile"), "novel")

            # Re-patching h1 without --force-repatch MUST fail-closed!
            with self.assertRaises(ValueError):
                bch.main([
                    "--gguf", str(h1), "--vocab-source", str(src), "--probe", str(probe),
                    "--extract-cond-head-gguf", str(h2),
                ])

            # With --force-repatch, re-extraction must NOT create duplicate qwen4_ja_kit.* KV keys!
            rc2 = bch.main([
                "--gguf", str(h1), "--vocab-source", str(src), "--probe", str(probe),
                "--force-repatch", "--extract-cond-head-gguf", str(h2),
            ])
            self.assertEqual(rc2, 0)
            # Parse raw KV keys of h2 and verify zero duplicates
            keys = []
            with h2.open("rb") as f:
                f.read(4)
                _ver, _nt, n_kv = struct.unpack("<IQQ", f.read(20))
                for _ in range(n_kv):
                    k = plh._read_str(f)
                    vt = struct.unpack("<I", f.read(4))[0]
                    keys.append(k)
                    plh._skip_kv_val(f, vt)
            self.assertEqual(len(keys), len(set(keys)), f"Duplicate KV keys found: {keys}")

    def test_m0_cvec_build_vectors_omits_l0_and_last_layer_and_rejects_corrupt_dumps(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            n_layers, T, N = 6, 24, 16
            rng = np.random.default_rng(7)
            for bname, shift in (("ja_clean", 1.5), ("en_drift", -1.0), ("zh_drift", -1.5), ("ja_tech_preserve", 0.2)):
                prefix = td_p / bname
                for layer in range(n_layers):
                    mat = rng.normal(shift * (layer + 1), 0.1, size=(T, N)).astype("<f4")
                    Path(f"{prefix}.L{layer}").write_bytes(struct.pack("<3q", T, N, 0) + mat.tobytes())
            # Also verify truncated / negative-dim / NaN dumps fail closed
            bad = td_p / "bad"
            Path(f"{bad}.L1").write_bytes(struct.pack("<3q", T, N, 0) + b"\x00" * (T * N * 4 - 1))
            with self.assertRaises(ValueError):
                cvec.read_dump_layer(bad, 1)
            bad_nan = np.ones((T, N), dtype="<f4")
            bad_nan[0, 0] = np.nan
            Path(f"{bad}.L2").write_bytes(struct.pack("<3q", T, N, 0) + bad_nan.tobytes())
            with self.assertRaises(ValueError):
                cvec.read_dump_layer(bad, 2)

            summary = cvec.build_vectors(td_p, td_p / "out", n_layers=n_layers, preserve_pcs=2)
            self.assertEqual(summary["omitted_layers"], [0, n_layers - 1])
            cvec_gguf = td_p / "out" / "qwen4_ja_project_gs.gguf"
            # Enumerate tensor names in written cvec GGUF: must be ONLY direction.1..4 (no .0, no .5)
            tnames = []
            with cvec_gguf.open("rb") as f:
                self.assertEqual(f.read(4), b"GGUF")
                _ver, nt, nkv = struct.unpack("<IQQ", f.read(20))
                for _ in range(nkv):
                    plh._read_str(f)
                    vt = struct.unpack("<I", f.read(4))[0]
                    plh._skip_kv_val(f, vt)
                for _ in range(nt):
                    tnames.append(plh._read_str(f))
                    nd = struct.unpack("<I", f.read(4))[0]
                    f.read(8 * nd + 12)
            self.assertEqual(tnames, ["direction.1", "direction.2", "direction.3", "direction.4"])

    def test_m1_utf8_edge_cases_allow_tokens_newline_zh_and_raw_bytes_vocab_mismatch(self) -> None:
        u2b = gbl.unicode_to_bytes_map()
        b2u = {v: k for k, v in u2b.items()}
        enc_b = lambda raw: "".join(b2u[b] for b in raw)
        enc = lambda s: enc_b(s.encode("utf-8"))

        # Confirm 能否, 写入, and bare 列表 are NOT in STRICT_SAFE_ZH_EXACT_TOKENS
        self.assertNotIn("能否", gbl.STRICT_SAFE_ZH_EXACT_TOKENS)
        self.assertNotIn("写入", gbl.STRICT_SAFE_ZH_EXACT_TOKENS)
        self.assertNotIn("列表", gbl.STRICT_SAFE_ZH_EXACT_TOKENS)

        # Lone surrogate in literal/metaspace mode must return None without crashing
        self.assertIsNone(gbl.decode_token_raw_bytes("\ud800", False, u2b))

        entries = [
            (0, enc_b(b"\xe0\x80"), True),  # Overlong UTF-8 -> 0 valid completions -> NEVER banned
            (1, enc_b(b"\xed\xa0"), True),  # Surrogate UTF-8 -> 0 valid completions -> NEVER banned
            (2, enc_b(b"\xe7\xbb"), True),  # 0xE7 0xBB (contains 绫 U+7EEB) -> hard unless 绫 is in allow_tokens
            (3, enc("\n做法"), True),       # Newline-prefixed Group-A ZH -> MUST be banned
            (4, enc("\r想象力"), True),     # CR-prefixed Group-A ZH -> MUST be banned
            (5, enc("能否"), True),         # Valid Japanese dictionary word -> NOT banned
            (6, enc("写入"), True),         # Historical Japanese usage -> NOT banned
            (7, enc_b(b"\x20\xec\x9d"), True),  # Space + Hangul 2-byte prefix -> hard-ban in ja-strict!
        ]
        plan = gbl.build_ban_plan(
            entries,
            special_start=100,
            categories=gbl.resolve_ban_categories("ja-strict"),
            zh_exact_phrases=set(gbl.STRICT_SAFE_ZH_EXACT_TOKENS),
            allow_tokens={"绫"},
        )
        self.assertNotIn(0, plan["banned_ids"])
        self.assertNotIn(1, plan["banned_ids"])
        self.assertNotIn(2, plan["banned_ids"])  # Saved because 绫 is explicitly allowed and has no standalone token
        self.assertIn(3, plan["banned_ids"])
        self.assertIn(4, plan["banned_ids"])
        self.assertNotIn(5, plan["banned_ids"])
        self.assertNotIn(6, plan["banned_ids"])
        self.assertIn(7, plan["banned_ids"])

        # External --vocab-source swapping two incomplete UTF-8 byte prefixes (E7 BB vs E8 B0) MUST fail closed!
        with tempfile.TemporaryDirectory() as td:
            src = Path(td) / "src.gguf"
            vjson = Path(td) / "vocab.json"
            out_h = Path(td) / "out.gguf"
            probe = Path(td) / "p.bin"
            np.zeros(256, dtype="<f4").tofile(probe)
            _build_synthetic_gguf(
                src, tokens=[enc("日本"), enc_b(b"\xe7\xbb"), enc_b(b"\xe8\xb0"), "<|im_end|>"],
                ne0=256, ttype=14, row_bytes=210,
            )
            # Swap tid 1 and tid 2 raw bytes in external vocab.json (both decode to text=None!)
            vjson.write_text(json.dumps({enc("日本"): 0, enc_b(b"\xe8\xb0"): 1, enc_b(b"\xe7\xbb"): 2}), encoding="utf-8")
            with self.assertRaises(ValueError):
                bch.main([
                    "--gguf", str(src), "--vocab-source", str(vjson), "--probe", str(probe),
                    "--extract-cond-head-gguf", str(out_h),
                ])

    def test_m2_probe_tie_auc_labels_gr_read_watchdog_and_transactional_paths(self) -> None:
        # 1) Tie-aware ROC-AUC must return exact 0.5 on constant scores regardless of label order
        self.assertEqual(ep.roc_auc(np.array([0, 0, 1, 1]), np.zeros(4)), 0.5)
        self.assertEqual(ep.roc_auc(np.array([1, 1, 0, 0]), np.zeros(4)), 0.5)

        # 2) Dotted prefix collision protection: probe.v1 and probe.v2 must map to distinct files
        p1 = ep.probe_artifact_paths(Path("probe.v1"))
        p2 = ep.probe_artifact_paths(Path("probe.v2"))
        self.assertEqual(p1[0].name, "probe.v1.npz")
        self.assertEqual(p2[0].name, "probe.v2.npz")
        self.assertNotEqual(p1, p2)

        # 3) Fence opening/closing and inline code labels + EOS ignore consistency
        class _CharTok:
            def encode(self, s: str, parse_special: bool = False) -> list[int]:
                return [ord(c) for c in s]

        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            calib = td_p / "calib.json"
            cvec_j = td_p / "cvec.json"
            calib.write_text(json.dumps({
                "dialogues_think_then_ja": [{
                    "id": "d1",
                    "user": "質問",
                    "think": "thinking about the answer carefully in English",
                    "answer": "前文は `opt` です。\n```py\nx=1\n```\n後文です。",
                }],
                "standalone_zero_anchors": {
                    "english_code": ["x = " + "a" * 80],
                    "english_prose_and_agent": ["The " + "b" * 80],
                    "zh_ko_control": ["这是" + "的" * 80],
                },
            }), encoding="utf-8")
            cvec_j.write_text(json.dumps({"buckets": {"ja_clean": ["あ" * 90], "ja_tech_preserve": []}}), encoding="utf-8")
            seqs = ep.build_labeled_sequences(_CharTok(), calib, cvec_j)
            dlg = seqs[0]
            # Verify fence tokens, inline code `opt`, and trailing EOS are all ignored (-1.0) while body `x=1\n` is code_in_ja
            self.assertIn("code_in_ja", dlg["buckets"])
            self.assertEqual(dlg["labels"][-1], -1.0)
            # Zero anchor & cvec chunks must also mark final EOS-predicting row as ignore (-1.0)
            for s in seqs[1:]:
                self.assertEqual(s["labels"][-1], -1.0)
                self.assertEqual(s["buckets"][-1], "ignore")

            # 4) read_r_dump_bf16 rejects extra trailing 1 byte
            bad_dump = td_p / "bad.bf16"
            bad_dump.write_bytes(b"\x00" * (4 * 8 * 2 + 1))
            with self.assertRaises(ValueError):
                ep.read_r_dump_bf16(bad_dump, d=8, n_streams=4)

            # 5) compute_gr_read_batch shape guard rejects mismatched w_up
            R = np.ones((2, 4, 8), dtype=np.float32)
            with self.assertRaises(ValueError):
                ep.compute_gr_read_batch(R, np.ones(32, dtype=np.float32), np.ones((4, 32), dtype=np.float32), np.ones((1, 4), dtype=np.float32))

            # 6) Transactional save_probe_artifacts preserves prior good files if report serialization fails on NaN
            pref = td_p / "probe.v1"
            good_res = {
                "a_ja": np.ones(8, dtype=np.float32),
                "a_raw": np.ones(8, dtype=np.float32),
                "h_sq_mean": np.ones(8, dtype=np.float32),
                "cal_scale": 1.0,
                "best_lambda": 1.0,
                "best_gamma": 0.0,
                "report": {"dim": 8},
            }
            saved = ep.save_probe_artifacts(pref, good_res, {"v": 1})
            before_bin = Path(saved["bin"]).read_bytes()
            before_npz = Path(saved["npz"]).read_bytes()
            bad_res = dict(good_res, a_ja=np.full(8, 2.0, dtype=np.float32), report={"dim": 8, "bad": float("nan")})
            with self.assertRaises(ValueError):
                ep.save_probe_artifacts(pref, bad_res, {"v": 2})
            self.assertEqual(Path(saved["bin"]).read_bytes(), before_bin)
            self.assertEqual(Path(saved["npz"]).read_bytes(), before_npz)

    def test_v051_q4_k_dequant_normal_and_nonfinite_rejection(self) -> None:
        # Build 2 valid Q4_K super-blocks (1 row x 512 elements = 288 bytes)
        raw = np.zeros((1, 288), dtype=np.uint8)
        d_f16 = np.array([0.5], dtype=np.float16).view(np.uint8)
        dmin_f16 = np.array([0.25], dtype=np.float16).view(np.uint8)
        for b in range(2):
            off = b * 144
            raw[0, off : off + 2] = d_f16
            raw[0, off + 2 : off + 4] = dmin_f16
            raw[0, off + 4 : off + 8] = 2     # sc0..sc3 = 2
            raw[0, off + 8 : off + 12] = 1    # m0..m3 = 1
            raw[0, off + 16 : off + 144] = 0x31  # low nibble=1, high nibble=3

        dec = ep.load_gguf_tensor_f32_rows(raw, "Q4_K", 512)
        self.assertEqual(dec.shape, (1, 512))
        self.assertTrue(np.isfinite(dec).all())
        # First 32 values: d * sc0 * 1 - dmin * m0 = 0.5*2*1 - 0.25*1 = 0.75
        np.testing.assert_allclose(dec[0, :32], 0.75, atol=1e-6)
        # Next 32 values: d * sc1 * 3 - dmin * m1 = 0.5*2*3 - 0.25*1 = 2.75
        np.testing.assert_allclose(dec[0, 32:64], 2.75, atol=1e-6)

        # NaN in super-block d scale MUST raise ValueError (fail-closed)
        bad_nan = raw.copy()
        bad_nan[0, 0:2] = np.array([np.nan], dtype=np.float16).view(np.uint8)
        with self.assertRaises(ValueError):
            ep.load_gguf_tensor_f32_rows(bad_nan, "Q4_K", 512)

        # +Inf in super-block dmin scale MUST raise ValueError (fail-closed)
        bad_inf = raw.copy()
        bad_inf[0, 2:4] = np.array([np.inf], dtype=np.float16).view(np.uint8)
        with self.assertRaises(ValueError):
            ep.load_gguf_tensor_f32_rows(bad_inf, "Q4_K", 512)

        # Invalid ne0 not divisible by 256 MUST raise ValueError
        with self.assertRaises(ValueError):
            ep.load_gguf_tensor_f32_rows(raw, "Q4_K", 300)

            # 7) extract_r_dump_via_strata watchdog kills hanging mock engine & preserves pre-existing dump
            # Uses pure-Python sleep (no ping/network dependency so it works identically in restricted sandboxes)
            if os.name == "nt":
                mock_engine = td_p / "hang.cmd"
                mock_engine.write_text(
                    f'@echo off\r\n"{sys.executable}" -c "import time; time.sleep(6)"\r\n',
                    encoding="utf-8",
                )
            else:
                mock_engine = td_p / "hang.sh"
                mock_engine.write_text(
                    f'#!/bin/sh\nexec "{sys.executable}" -c "import time; time.sleep(6)"\n',
                    encoding="utf-8",
                )
                mock_engine.chmod(0o755)
            existing_dump = td_p / "keep.bf16"
            existing_dump.write_bytes(b"KEEPME")
            with self.assertRaises(TimeoutError):
                ep.extract_r_dump_via_strata(
                    strata_exe=mock_engine,
                    strata_terminal=td_p,
                    pack_dir=td_p,
                    trunk_gguf=td_p / "a.gguf",
                    ple_gguf=td_p / "b.gguf",
                    expert_profile=td_p / "c.bin",
                    seqs=[{"doc_id": "d0", "ids": [1, 2, 3]}],
                    r_dump_out=existing_dump,
                    ready_timeout_s=0.4,
                    req_timeout_s=0.4,
                )
            self.assertEqual(existing_dump.read_bytes(), b"KEEPME")

    def test_m3_q6_k_weighted_steering_preservation_rtn_noninferiority_and_subnormal(self) -> None:
        from test_conditional_head import _ggml_ref_dequantize_q6_k_block

        # 1) Carbon P0-1 exact counterexample: correlated h_ja = 1_256, v=0.5, a_ja = 1/256, alpha=0.8
        # Steering MUST NOT be cancelled back to orig_raw_blocks (even on high-norm std=0.15 rows)!
        rng = np.random.default_rng(1234)
        ne0 = 256
        w_orig_raw = rng.normal(0.0, 0.15, size=(4, ne0)).astype(np.float32)
        q_orig = bch.quantize_q6_k(w_orig_raw)
        w_orig = bch.dequantize_q6_k(q_orig).reshape(4, ne0)
        h_ja = np.ones(ne0, dtype=np.float32)
        h_sq = np.full(ne0, 0.5, dtype=np.float32)
        a_ja = np.full(ne0, 1.0 / ne0, dtype=np.float32)
        alpha = 0.8
        w_target = w_orig - alpha * a_ja[None, :]
        q_steered = bch.quantize_q6_k_weighted(w_target, h_sq, orig_raw_blocks=q_orig)
        w_rt = np.vstack([_ggml_ref_dequantize_q6_k_block(q_steered[i].tobytes()) for i in range(4)])
        eff_delta_logit = (w_rt - w_orig) @ h_ja
        for val in eff_delta_logit:
            self.assertLess(float(val), -0.4, f"Steering was cancelled! eff_delta_logit={val}")
        self.assertAlmostEqual(float(np.mean(eff_delta_logit)), -alpha, delta=0.25)

        # And on realistic LM-head weight scale (std=0.04), steering tracks -alpha closely
        w_real = bch.dequantize_q6_k(bch.quantize_q6_k(rng.normal(0.0, 0.04, size=(4, ne0)).astype(np.float32))).reshape(4, ne0)
        q_real = bch.quantize_q6_k(w_real)
        q_real_s = bch.quantize_q6_k_weighted(w_real - alpha * a_ja[None, :], h_sq, orig_raw_blocks=q_real)
        w_real_rt = np.vstack([_ggml_ref_dequantize_q6_k_block(q_real_s[i].tobytes()) for i in range(4)])
        for val in (w_real_rt - w_real) @ h_ja:
            self.assertAlmostEqual(float(val), -alpha, delta=0.12)

        # 2) Astra S1 RTN non-inferiority counterexample: [-3937, -127, 0, ...] with v=1 -> 0 error
        blk_rtn = np.zeros((1, 256), dtype=np.float32)
        blk_rtn[0, 0] = -3937.0
        blk_rtn[0, 1] = -127.0
        q_w_rtn = bch.quantize_q6_k_weighted(blk_rtn, np.ones(256, dtype=np.float32))
        rt_rtn = _ggml_ref_dequantize_q6_k_block(q_w_rtn[0].tobytes())
        self.assertEqual(float(np.max(np.abs(rt_rtn - blk_rtn[0]))), 0.0)

        # 3) Astra S1 subnormal 2^-20 block must NOT underflow to zero
        sub_blk = np.full((1, 256), 2.0 ** -20, dtype=np.float32)
        q_sub = bch.quantize_q6_k_weighted(sub_blk, np.ones(256, dtype=np.float32))
        rt_sub = _ggml_ref_dequantize_q6_k_block(q_sub[0].tobytes())
        self.assertLess(float(np.max(np.abs(rt_sub - sub_blk[0]))), 1e-10)

        # 4) Reject invalid orig_raw_blocks shape and astronomical h_sq_mean
        with self.assertRaises(ValueError):
            bch.quantize_q6_k_weighted(w_orig[:1], h_sq, orig_raw_blocks=np.zeros((2, 105), dtype=np.uint8))
        with self.assertRaises(ValueError):
            bch.quantize_q6_k_weighted(w_orig[:1], np.full(ne0, 3e38, dtype=np.float32))

    def test_m3_novel_newline_tags_units_and_coding_rust_traits_protection(self) -> None:
        b2u = {v: k for k, v in gbl.unicode_to_bytes_map().items()}
        enc = lambda s: "".join(b2u[b] for b in s.encode("utf-8"))

        # Novel boundary tokens (Carbon P1-1 & Muse P1-H4)
        novel_toks = [
            "\nOK", "\nDay", "\nChapter", "\nLINE", "<think>", "</think>",
            "II", "III", "500kcal", "100cm", " OK.", " cm,", " No.", " Wi-Fi,", "**Chapter",
            "\nThe", "<|hello|>", "-ok", ".id",
        ]
        entries_n = [(i, enc(t), True) for i, t in enumerate(novel_toks)]
        pen_n, _ = bch.build_conditional_en_penalties(entries_n, hard_ban_set=set(), special_start=100, profile="novel")
        for safe_i in range(15):
            self.assertNotIn(safe_i, pen_n, f"Novel mode must protect {novel_toks[safe_i]!r}")
        self.assertEqual(pen_n.get(15), 1.8)  # "\nThe" -> alpha_title, NOT 3.0 escape!
        self.assertEqual(pen_n.get(16), 3.0)  # fake "<|hello|>" -> damped
        self.assertEqual(pen_n.get(17), 3.0)  # "-ok" -> damped
        self.assertEqual(pen_n.get(18), 3.0)  # ".id" -> damped

        # Coding mode Rust traits & units protection vs 2-letter prose starters (Carbon P1-2)
        coding_toks = ["Fn", " Fn", "Eq", " Eq", "Hz", " Hz", "Ord", "Rx", "Tx", "Ip", " In", " On", " To"]
        entries_c = [(i, enc(t), True) for i, t in enumerate(coding_toks)]
        pen_c, _ = bch.build_conditional_en_penalties(entries_c, hard_ban_set=set(), special_start=100, profile="coding")
        for safe_i in range(10):
            self.assertNotIn(safe_i, pen_c, f"Coding mode must protect {coding_toks[safe_i]!r}")
        for damp_i in (10, 11, 12):
            self.assertEqual(pen_c.get(damp_i), 0.8, f"Coding mode must damp {coding_toks[damp_i]!r}")

    def test_m3_full_gguf_double_patch_guard_sibling_protection_and_differential_verify(self) -> None:
        b2u = {v: k for k, v in gbl.unicode_to_bytes_map().items()}
        enc = lambda s: "".join(b2u[b] for b in s.encode("utf-8"))
        ne0 = 256
        tokens = [enc("日本"), enc(" normally"), enc("视频"), "<|im_end|>"]
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            src = td_p / "src.gguf"
            full1 = td_p / "full1.gguf"
            full2 = td_p / "full2.gguf"
            probe = td_p / "probe.npz"
            _build_synthetic_gguf(src, tokens=tokens, ne0=ne0, ttype=14, row_bytes=210)
            # Replace output.weight with clean Q6_K rows
            rng = np.random.default_rng(77)
            clean_q = bch.quantize_q6_k(rng.normal(0.0, 0.05, size=(len(tokens), ne0)).astype(np.float32)).reshape(len(tokens), 210)
            s_info = plh.inspect_gguf_tensor(src)
            raw_src = bytearray(src.read_bytes())
            raw_src[int(s_info["abs_offset"]) : int(s_info["abs_offset"]) + len(tokens) * 210] = clean_q.tobytes()
            src.write_bytes(bytes(raw_src))

            a_ja = np.full(ne0, 0.02, dtype=np.float32)
            np.savez(probe, a_ja=a_ja, h_sq_mean=np.ones(ne0, dtype=np.float32))

            # 1) Full-GGUF build writes qwen4_ja_kit.* metadata and passes differential verification
            rc1 = bch.main([
                "--gguf", str(src), "--probe", str(probe), "--profile", "novel",
                "--out-full-gguf", str(full1),
            ])
            self.assertEqual(rc1, 0)
            km = plh.read_gguf_kit_metadata(full1)
            self.assertEqual(km.get("qwen4_ja_kit.profile"), "novel")
            self.assertAlmostEqual(float(km.get("qwen4_ja_kit.alpha_allcaps", 0.0)), 2.2, places=4)
            ver = bch.verify_cond_head_gguf(src, full1, a_ja, [2], {1: 3.0})
            self.assertTrue(ver["ok"], f"Differential verification failed: {ver}")

            # 2) base -> full1 -> full2 WITHOUT --force-repatch MUST fail-closed!
            with self.assertRaises(ValueError):
                bch.main(["--gguf", str(full1), "--probe", str(probe), "--out-full-gguf", str(full2)])
            self.assertFalse(full2.exists())

            # 3) patch_lm_head_ja.main WITHOUT --force-repatch MUST also refuse to clobber conditional full1!
            with self.assertRaises(ValueError):
                plh.main(["--gguf", str(full1), "--extract-head-gguf", str(td_p / "clobber.gguf")])

            # 4) With --force-repatch, full1 -> full2 succeeds with ZERO duplicate KV keys
            rc2 = bch.main([
                "--gguf", str(full1), "--probe", str(probe), "--force-repatch",
                "--out-full-gguf", str(full2),
            ])
            self.assertEqual(rc2, 0)
            keys = []
            with full2.open("rb") as f:
                f.read(4)
                _v, _nt, nkv = struct.unpack("<IQQ", f.read(20))
                for _ in range(nkv):
                    keys.append(plh._read_str(f))
                    plh._skip_kv_val(f, struct.unpack("<I", f.read(4))[0])
            self.assertEqual(len(keys), len(set(keys)), f"Duplicate KV keys in full2: {keys}")

            # 5) Split sibling shard protection applies to standalone head and LoRA outputs too!
            s1 = td_p / "model-00001-of-00002.gguf"
            s2 = td_p / "model-00002-of-00002.gguf"
            s2.write_bytes(b"SIBLING_SHARD")
            kvs_sp = [
                plh._kv_str("general.architecture", "qwen4exp"),
                plh._kv_str("tokenizer.ggml.model", "gpt2"),
                plh._gguf_str("split.no") + struct.pack("<IH", 2, 0),
                plh._gguf_str("split.count") + struct.pack("<IH", 2, 2),
                plh._gguf_str("tokenizer.ggml.tokens") + struct.pack("<IIQ", 9, 8, len(tokens)) + b"".join(plh._gguf_str(t) for t in tokens),
            ]
            hdr_sp = b"GGUF" + struct.pack("<IQQ", 3, 1, len(kvs_sp)) + b"".join(kvs_sp)
            hdr_sp += plh._gguf_str("output.weight") + struct.pack("<IQQIQ", 2, ne0, len(tokens), 14, 0)
            hdr_sp += b"\x00" * ((-len(hdr_sp)) % 32)
            s1.write_bytes(hdr_sp + clean_q.tobytes())
            with self.assertRaises(ValueError):
                bch.main(["--gguf", str(s1), "--probe", str(probe), "--extract-cond-head-gguf", str(s2)])
            with self.assertRaises(ValueError):
                bch.main(["--gguf", str(s1), "--probe", str(probe), "--export-lora-gguf", str(s2)])
            self.assertEqual(s2.read_bytes(), b"SIBLING_SHARD")

    def test_v061_zh_soft_10_tokens_active_on_both_coding_and_novel(self) -> None:
        b2u = {v: k for k, v in gbl.unicode_to_bytes_map().items()}
        enc = lambda s: "".join(b2u[b] for b in s.encode("utf-8"))
        zh_soft_10 = ("功能", "挂", "醉", "熏", "嵌入", "之中", "列表", "点是", "恤", "版本")
        ja_safe = ("会", "来", "国", "体", "状況", "麻酔", "行列表現")
        entries = [(i, enc(tok), True) for i, tok in enumerate(zh_soft_10 + ja_safe)]
        for prof in ("coding", "novel"):
            pen, cnt = bch.build_conditional_en_penalties(
                entries, hard_ban_set=set(), special_start=100, profile=prof
            )
            self.assertEqual(cnt["zh_jis_soft"], len(zh_soft_10), f"profile={prof}")
            for i in range(len(zh_soft_10)):
                self.assertEqual(pen.get(i), 2.5, f"profile={prof} must soft-damp {zh_soft_10[i]!r}")
            for j in range(len(zh_soft_10), len(entries)):
                self.assertNotIn(j, pen, f"profile={prof} must leave {ja_safe[j - len(zh_soft_10)]!r} untouched")


if __name__ == "__main__":
    unittest.main()
