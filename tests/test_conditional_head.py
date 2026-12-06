#!/usr/bin/env python3
"""Unit tests for head/build_conditional_head.py (independent GGML Q6_K reference,
conditional English prose tiering, baked Q6_K head, safety guards, and Rank-1 llama.cpp LoRA export)."""
from __future__ import annotations

import struct
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(ROOT / "head"))
sys.path.insert(0, str(ROOT / "ban"))

import build_conditional_head as bch  # noqa: E402
import patch_lm_head_ja as plh  # noqa: E402
from test_patch_lm_head import _build_synthetic_gguf  # noqa: E402


def _ggml_ref_dequantize_q6_k_block(block: bytes) -> np.ndarray:
    """Direct scalar reference translation of ggml-quants.c dequantize_row_q6_K for 1 block (256 floats)."""
    assert len(block) == 210
    ql = block[0:128]
    qh = block[128:192]
    sc = struct.unpack("<16b", block[192:208])
    d = float(np.frombuffer(block[208:210], dtype="<f2")[0])
    y = np.zeros(256, dtype=np.float32)
    ql_off = 0
    qh_off = 0
    sc_off = 0
    y_off = 0
    for _n in range(0, 256, 128):
        for l in range(32):
            is_idx = l // 16
            q1 = ((ql[ql_off + l] & 0x0F) | (((qh[qh_off + l] >> 0) & 3) << 4)) - 32
            q2 = ((ql[ql_off + l + 32] & 0x0F) | (((qh[qh_off + l] >> 2) & 3) << 4)) - 32
            q3 = ((ql[ql_off + l] >> 4) | (((qh[qh_off + l] >> 4) & 3) << 4)) - 32
            q4 = ((ql[ql_off + l + 32] >> 4) | (((qh[qh_off + l] >> 6) & 3) << 4)) - 32
            y[y_off + l + 0] = np.float32(d * sc[sc_off + is_idx + 0] * q1)
            y[y_off + l + 32] = np.float32(d * sc[sc_off + is_idx + 2] * q2)
            y[y_off + l + 64] = np.float32(d * sc[sc_off + is_idx + 4] * q3)
            y[y_off + l + 96] = np.float32(d * sc[sc_off + is_idx + 6] * q4)
        y_off += 128
        ql_off += 64
        qh_off += 32
        sc_off += 8
    return y


class TestConditionalHead(unittest.TestCase):
    def test_q6_k_matches_independent_ggml_reference_and_roundtrip(self) -> None:
        rng = np.random.default_rng(42)
        # 1) Independent GGML reference check on arbitrary random raw blocks (including negative int8 scales)
        raw_blocks = rng.integers(0, 256, size=(8, 210), dtype=np.uint8)
        # Set finite FP16 scales in bytes 208..210
        scales_f16 = rng.normal(0.0, 0.05, size=(8, 1)).astype("<f2").view(np.uint8)
        raw_blocks[:, 208:210] = scales_f16
        got = bch.dequantize_q6_k(raw_blocks)
        for i in range(8):
            ref = _ggml_ref_dequantize_q6_k_block(raw_blocks[i].tobytes())
            self.assertEqual(float(np.max(np.abs(got[i] - ref))), 0.0)

        # 2) Quantize -> reference dequantize fidelity
        x = rng.normal(0.0, 0.05, size=(8, 256)).astype(np.float32)
        q = bch.quantize_q6_k(x)
        self.assertEqual(q.shape, (8, 210))
        self.assertEqual(q.dtype, np.uint8)
        rt = np.vstack([_ggml_ref_dequantize_q6_k_block(q[i].tobytes()) for i in range(8)])
        rmse = float(np.sqrt(np.mean((rt - x) ** 2)))
        cos = float(np.dot(rt.ravel(), x.ravel()) / (np.linalg.norm(rt) * np.linalg.norm(x)))
        self.assertLess(rmse, 0.002)
        self.assertGreater(cos, 0.999)

        # 3) Exact zero block must remain exact zero
        z = np.zeros((2, 256), dtype=np.float32)
        zq = bch.quantize_q6_k(z)
        self.assertTrue(np.all(bch.dequantize_q6_k(zq) == 0.0))

        # 4) FP16 scale overflow and non-finite inputs must raise ValueError (never silently emit NaN)
        huge = np.zeros((1, 256), dtype=np.float32)
        huge[0, 0] = 1e9
        with self.assertRaises(ValueError):
            bch.quantize_q6_k(huge)
        nan_arr = np.zeros((1, 256), dtype=np.float32)
        nan_arr[0, 0] = np.nan
        with self.assertRaises(ValueError):
            bch.quantize_q6_k(nan_arr)

    def test_code_extensions_and_snake_case_are_never_penalized(self) -> None:
        b2u = {b: u for u, b in plh.gbl.unicode_to_bytes_map().items()}
        enc = lambda s: "".join(b2u[b] for b in s.encode("utf-8"))
        toks = ["_dedupe", ".py", ".md", ".com", "-rf", "-head-gguf", ".Client", " normally", " However", "ONLY"]
        entries = [(i, enc(t), True) for i, t in enumerate(toks)]
        pen, counts = bch.build_conditional_en_penalties(
            entries, hard_ban_set=set(), special_start=100, special_ids={7}
        )
        # Special ID 7 (" normally") is explicitly protected via special_ids!
        self.assertEqual(pen, {8: 0.8, 9: 2.0})
        pen_all, counts = bch.build_conditional_en_penalties(entries, hard_ban_set=set(), special_start=100)
        # Only " normally" (7), " However" (8), "ONLY" (9) may receive penalties; all code/path/flag tokens stay 0.0
        self.assertEqual(pen_all, {7: 2.0, 8: 0.8, 9: 2.0})
        self.assertEqual(counts["en_lower_prose"], 1)
        self.assertEqual(counts["en_title_prose"], 1)
        self.assertEqual(counts["en_allcaps_prose"], 1)

    def test_conditional_head_and_rank1_lora_export_roundtrip(self) -> None:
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
            _build_synthetic_gguf(src, tokens=gpt2_tokens, ne0=ne0, ttype=14, row_bytes=210)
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

            # Input == output collision guard
            with self.assertRaises(ValueError):
                bch.build_baked_cond_head_gguf(src, src, a_ja, hard_ban_ids, en_pen)

            res_h = bch.build_baked_cond_head_gguf(src, head, a_ja, hard_ban_ids, en_pen)
            self.assertEqual(res_h["rows_zeroed_hard"], 2)
            self.assertEqual(res_h["rows_cond_steered"], 3)
            self.assertEqual(res_h["rows_bit_identical"], 5)

            # Verify bit-identical rows (0,1,2,3,9), exact zero rows (7,8), and steered direction (4,5,6)
            h_info = plh.inspect_gguf_tensor(head)
            h_data = head.read_bytes()[int(h_info["abs_offset"]) :]
            for tid in (0, 1, 2, 3, 9):
                self.assertEqual(h_data[tid * 210 : (tid + 1) * 210], clean_q[tid].tobytes())
            for tid in (7, 8):
                self.assertEqual(h_data[tid * 210 : (tid + 1) * 210], b"\x00" * 210)
            for tid, pen in en_pen.items():
                w_before = bch.dequantize_q6_k(clean_q[tid : tid + 1])[0]
                w_after = bch.dequantize_q6_k(np.frombuffer(h_data[tid * 210 : (tid + 1) * 210], dtype=np.uint8))[0]
                self.assertAlmostEqual(float(w_after[0] - w_before[0]), -pen * 0.05, delta=0.005)

            # Verify llama.cpp Rank-1 LoRA GGUF header, FP16 payload values, and exact delta
            res_l = bch.export_llama_cpp_lora_gguf(
                lora, a_ja, len(tokens), hard_ban_ids, en_pen, foreign_penalty=6.0, expected_embd=ne0
            )
            self.assertEqual(res_l["rank"], 1)
            self.assertEqual(res_l["alpha"], 1.0)
            raw_lora = lora.read_bytes()
            self.assertTrue(raw_lora.startswith(b"GGUF"))
            la_info = plh.inspect_gguf_tensor(lora, tensor_name="output.weight.lora_a")
            lb_info = plh.inspect_gguf_tensor(lora, tensor_name="output.weight.lora_b")
            self.assertEqual((la_info["ne0"], la_info["ne1"]), (ne0, 1))
            self.assertEqual((lb_info["ne0"], lb_info["ne1"]), (1, len(tokens)))

            # Reconstruct Delta W = (B @ A) * (alpha / rank) directly from saved FP16 payload
            la = np.frombuffer(
                raw_lora[int(la_info["abs_offset"]) : int(la_info["abs_offset"]) + int(la_info["total_bytes"])],
                dtype="<f2",
            ).astype(np.float32).reshape(1, ne0)
            lb = np.frombuffer(
                raw_lora[int(lb_info["abs_offset"]) : int(lb_info["abs_offset"]) + int(lb_info["total_bytes"])],
                dtype="<f2",
            ).astype(np.float32).reshape(len(tokens), 1)
            h_unit = np.zeros(ne0, dtype=np.float32)
            h_unit[0] = 20.0  # so a_ja . h_unit == 1.0
            delta_z = (lb @ (la @ h_unit)).reshape(-1) * (res_l["alpha"] / res_l["rank"])
            for tid in (0, 1, 2, 3, 9):
                self.assertEqual(float(delta_z[tid]), 0.0)
            self.assertAlmostEqual(float(delta_z[4]), -2.0, delta=1e-2)
            self.assertAlmostEqual(float(delta_z[5]), -0.8, delta=1e-2)
            self.assertAlmostEqual(float(delta_z[6]), -2.0, delta=1e-2)
            self.assertAlmostEqual(float(delta_z[7]), -6.0, delta=1e-2)
            self.assertAlmostEqual(float(delta_z[8]), -6.0, delta=1e-2)

            # LoRA overflow & dimension guards
            bad_probe = np.zeros(ne0, dtype=np.float32)
            bad_probe[0] = 4096.0  # 4096 * 16 = 65536 > FP16_MAX
            with self.assertRaises(ValueError):
                bch.export_llama_cpp_lora_gguf(lora, bad_probe, len(tokens), hard_ban_ids, en_pen)
            with self.assertRaises(ValueError):
                bch.export_llama_cpp_lora_gguf(
                    lora, np.ones(4, dtype=np.float32), len(tokens), hard_ban_ids, en_pen, expected_embd=ne0
                )

    def test_gguf_embedded_control_token_type_protects_lora_row(self) -> None:
        b2u = {b: u for u, b in plh.gbl.unicode_to_bytes_map().items()}
        enc = lambda s: "".join(b2u[b] for b in s.encode("utf-8"))
        # Token 0 (" normally") is marked CONTROL (3) in tokenizer.ggml.token_type -> MUST stay 0.0 in LoRA!
        # Token 1 (" probably") is NORMAL (1) -> receives -2.0 conditional damping!
        toks = [enc(" normally"), enc(" probably"), enc("视频")]
        ne0 = 256
        with tempfile.TemporaryDirectory() as td:
            src = Path(td) / "ctrl.gguf"
            probe = Path(td) / "probe.bin"
            lora = Path(td) / "ctrl_lora.gguf"
            a_ja = np.zeros(ne0, dtype="<f4")
            a_ja[0] = 0.05
            probe.write_bytes(a_ja.tobytes())

            kvs = [
                plh._kv_str("general.architecture", "qwen4exp"),
                plh._kv_str("tokenizer.ggml.model", "gpt2"),
                plh._gguf_str("tokenizer.ggml.tokens")
                + struct.pack("<IIQ", 9, 8, len(toks))
                + b"".join(plh._gguf_str(t) for t in toks),
                plh._gguf_str("tokenizer.ggml.token_type")
                + struct.pack("<IIQ", 9, 5, len(toks))
                + struct.pack("<3i", 3, 1, 1),  # ID 0 = CONTROL, IDs 1,2 = NORMAL
            ]
            hdr = b"GGUF" + struct.pack("<IQQ", 3, 1, len(kvs)) + b"".join(kvs)
            hdr += plh._gguf_str("output.weight") + struct.pack("<IQQIQ", 2, ne0, len(toks), 14, 0)
            hdr += b"\x00" * ((-len(hdr)) % 32)
            src.write_bytes(hdr + (b"\x01" * 210 * len(toks)))

            rc = bch.main(["--gguf", str(src), "--probe", str(probe), "--export-lora-gguf", str(lora)])
            self.assertEqual(rc, 0)
            raw = lora.read_bytes()
            lb_info = plh.inspect_gguf_tensor(lora, tensor_name="output.weight.lora_b")
            lb = np.frombuffer(
                raw[int(lb_info["abs_offset"]) : int(lb_info["abs_offset"]) + int(lb_info["total_bytes"])],
                dtype="<f2",
            ).astype(np.float32).reshape(len(toks), 1)
            self.assertEqual(float(lb[0, 0]), 0.0)   # CONTROL " normally" MUST NOT be penalized!
            self.assertLess(float(lb[1, 0]), 0.0)    # NORMAL " probably" IS penalized
            self.assertLess(float(lb[2, 0]), 0.0)    # NORMAL "视频" IS penalized


if __name__ == "__main__":
    unittest.main()
