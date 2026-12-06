#!/usr/bin/env python3
"""Unit tests for head/build_conditional_head.py (pure-NumPy Q6_K round-trip,
conditional English prose tiering, baked Q6_K head, and Rank-2 llama.cpp LoRA export)."""
from __future__ import annotations

import struct
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "head"))
sys.path.insert(0, str(ROOT / "ban"))

import build_conditional_head as bch  # noqa: E402
import patch_lm_head_ja as plh  # noqa: E402
from test_patch_lm_head import _build_synthetic_gguf  # noqa: E402


class TestConditionalHead(unittest.TestCase):
    def test_q6_k_quantize_dequantize_roundtrip(self) -> None:
        rng = np.random.default_rng(42)
        x = rng.normal(0.0, 0.05, size=(8, 256)).astype(np.float32)
        q = bch.quantize_q6_k(x)
        self.assertEqual(q.shape, (8, 210))
        self.assertEqual(q.dtype, np.uint8)
        rt = bch.dequantize_q6_k(q)
        self.assertEqual(rt.shape, (8, 256))
        rmse = float(np.sqrt(np.mean((rt - x) ** 2)))
        cos = float(np.dot(rt.ravel(), x.ravel()) / (np.linalg.norm(rt) * np.linalg.norm(x)))
        self.assertLess(rmse, 0.002)
        self.assertGreater(cos, 0.999)

        # Exact zero block must remain exact zero
        z = np.zeros((2, 256), dtype=np.float32)
        zq = bch.quantize_q6_k(z)
        self.assertTrue(np.all(bch.dequantize_q6_k(zq) == 0.0))

    def test_conditional_head_and_lora_export_roundtrip(self) -> None:
        tokens = [
            "a",            # 0: single-byte -> bit-identical
            "def",          # 1: programming keyword -> protected bit-identical
            "API",          # 2: ALL-CAPS acronym -> protected bit-identical
            "日本",         # 3: Japanese -> bit-identical
            " normally",    # 4: lowercase EN prose -> steered (-alpha_lower)
            " However",     # 5: TitleCase EN prose -> steered (-alpha_title)
            "ONLY",         # 6: ALL-CAPS prose denylist -> steered (-alpha_lower)
            "视频",         # 7: Simplified ZH -> hard zeroed
            "한국",         # 8: Hangul -> hard zeroed
            "<|im_end|>",   # 9: special -> protected bit-identical
        ]
        b2u = {b: u for u, b in plh.gbl.unicode_to_bytes_map().items()}
        gpt2_tokens = [
            t if t.startswith("<|") else "".join(b2u[b] for b in t.encode("utf-8"))
            for t in tokens
        ]
        ne0 = 256
        a_ja = np.zeros(ne0, dtype=np.float32)
        a_ja[0] = 0.05  # Simple unit-like probe direction

        with tempfile.TemporaryDirectory() as td:
            src = Path(td) / "src.gguf"
            head = Path(td) / "cond_head.gguf"
            lora = Path(td) / "cond_lora.gguf"
            orig_rows, _ = _build_synthetic_gguf(src, tokens=gpt2_tokens, ne0=ne0, ttype=14, row_bytes=210)
            # Replace synthetic rows with clean valid Q6_K rows so dequantize/quantize is well-conditioned
            rng = np.random.default_rng(7)
            clean_w = rng.normal(0.0, 0.04, size=(len(tokens), ne0)).astype(np.float32)
            clean_q = bch.quantize_q6_k(clean_w).reshape(len(tokens), 210)
            info = plh.inspect_gguf_tensor(src)
            src_bytes = bytearray(src.read_bytes())
            base = int(info["abs_offset"])
            src_bytes[base : base + clean_q.nbytes] = clean_q.tobytes()
            src.write_bytes(src_bytes)

            hard_ban_ids, _ = plh.resolve_ban_ids(src, len(tokens), preset="ja-strict", special_start=9)
            self.assertEqual(hard_ban_ids, [7, 8])

            entries, _ = plh.gbl.load_vocab_entries(src)
            en_pen, counts = bch.build_conditional_en_penalties(
                entries, hard_ban_set=set(hard_ban_ids), special_start=9, alpha_lower=2.0, alpha_title=0.8
            )
            self.assertEqual(en_pen, {4: 2.0, 5: 0.8, 6: 2.0})
            self.assertEqual(counts["en_lower_prose"], 1)
            self.assertEqual(counts["en_title_prose"], 1)
            self.assertEqual(counts["en_allcaps_prose"], 1)

            res_h = bch.build_baked_cond_head_gguf(src, head, a_ja, hard_ban_ids, en_pen)
            self.assertEqual(res_h["rows_zeroed_hard"], 2)
            self.assertEqual(res_h["rows_cond_steered"], 3)
            self.assertEqual(res_h["rows_bit_identical"], 5)

            # Verify bit-identical rows (0,1,2,3,9) and exact zero rows (7,8) and steered direction (4,5,6)
            h_info = plh.inspect_gguf_tensor(head)
            h_data = head.read_bytes()[int(h_info["abs_offset"]) :]
            for tid in (0, 1, 2, 3, 9):
                self.assertEqual(h_data[tid * 210 : (tid + 1) * 210], clean_q[tid].tobytes())
            for tid in (7, 8):
                self.assertEqual(h_data[tid * 210 : (tid + 1) * 210], b"\x00" * 210)
            for tid, pen in en_pen.items():
                w_before = bch.dequantize_q6_k(clean_q[tid : tid + 1])[0]
                w_after = bch.dequantize_q6_k(np.frombuffer(h_data[tid * 210 : (tid + 1) * 210], dtype=np.uint8))[0]
                # Delta along a_ja[0] should be approximately -pen * 0.05
                self.assertAlmostEqual(float(w_after[0] - w_before[0]), -pen * 0.05, delta=0.005)

            # Verify llama.cpp Rank-2 LoRA GGUF header & math
            res_l = bch.export_llama_cpp_lora_gguf(lora, a_ja, len(tokens), hard_ban_ids, en_pen, foreign_penalty=6.0)
            self.assertEqual(res_l["rank"], 2)
            self.assertTrue(lora.read_bytes().startswith(b"GGUF"))
            la_info = plh.inspect_gguf_tensor(lora, tensor_name="output.weight.lora_a")
            lb_info = plh.inspect_gguf_tensor(lora, tensor_name="output.weight.lora_b")
            self.assertEqual((la_info["ne0"], la_info["ne1"]), (ne0, 2))
            self.assertEqual((lb_info["ne0"], lb_info["ne1"]), (2, len(tokens)))


if __name__ == "__main__":
    unittest.main()
