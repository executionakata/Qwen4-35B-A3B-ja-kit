#!/usr/bin/env python3
"""Unit tests for merge/merge_lora_gguf.py (Qwen4 LoRA ratio/layer-wise GGUF merger).

Hermetic synthetic GGUF + safetensors tests — no external model files required.
License: Apache-2.0
"""
from __future__ import annotations

import hashlib
import io
import json
import struct
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "merge"))

import merge_lora_gguf as mlg  # noqa: E402


# ---------------------------------------------------------------------------
# Minimal synthetic GGUF v3 & Safetensors builders for hermetic tests
# ---------------------------------------------------------------------------

def _pack_gguf_str(s: str) -> bytes:
    b = s.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


def _write_synthetic_gguf(
    path: Path,
    tensors: List[Tuple[str, Tuple[int, ...], int, bytes]],
    *,
    architecture: str = "qwen4exp",
    alignment: int = 32,
) -> None:
    """Write a valid little-endian GGUF v3 file.

    `tensors`: list of `(name, gguf_dims (ne0, ne1), ggml_type_id, raw_bytes)`.
    """
    buf = bytearray()
    buf += b"GGUF"
    # version=3, n_tensors, n_kv=2
    buf += struct.pack("<IQQ", 3, len(tensors), 2)
    # KV 1: general.architecture (STRING=8)
    buf += _pack_gguf_str("general.architecture")
    buf += struct.pack("<I", 8)
    buf += _pack_gguf_str(architecture)
    # KV 2: general.alignment (UINT32=4)
    buf += _pack_gguf_str("general.alignment")
    buf += struct.pack("<II", 4, alignment)

    # Compute aligned relative offsets
    rel_offsets: List[int] = []
    cur_rel = 0
    for _, _, _, raw in tensors:
        rel_offsets.append(cur_rel)
        cur_rel += len(raw)
        rem = cur_rel % alignment
        if rem:
            cur_rel += alignment - rem

    for (name, dims, ttype, _), rel_off in zip(tensors, rel_offsets):
        buf += _pack_gguf_str(name)
        buf += struct.pack("<I", len(dims))
        for d in dims:
            buf += struct.pack("<Q", d)
        buf += struct.pack("<IQ", ttype, rel_off)

    # Pad header to alignment
    rem = len(buf) % alignment
    if rem:
        buf += b"\x00" * (alignment - rem)

    for (_, _, _, raw), rel_off in zip(tensors, rel_offsets):
        buf += raw
        rem = len(raw) % alignment
        if rem:
            buf += b"\x00" * (alignment - rem)

    path.write_bytes(bytes(buf))


def _write_synthetic_safetensors(
    path: Path,
    tensors: Dict[str, Tuple[np.ndarray, str]],
) -> None:
    """Write a valid `.safetensors` file supporting F32, F16, and BF16."""
    header: Dict[str, object] = {}
    blobs: List[bytes] = []
    off = 0
    for name, (arr, dtype) in tensors.items():
        if dtype == "F32":
            raw = np.ascontiguousarray(arr, dtype=np.float32).tobytes()
        elif dtype == "F16":
            raw = np.ascontiguousarray(arr, dtype=np.float16).tobytes()
        elif dtype == "BF16":
            raw = mlg.f32_to_bf16_bytes(arr)
        else:
            raise ValueError(dtype)
        header[name] = {
            "dtype": dtype,
            "shape": list(arr.shape),
            "data_offsets": [off, off + len(raw)],
        }
        blobs.append(raw)
        off += len(raw)
    hdr_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    with path.open("wb") as f:
        f.write(struct.pack("<Q", len(hdr_bytes)))
        f.write(hdr_bytes)
        for b in blobs:
            f.write(b)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


# ---------------------------------------------------------------------------
# Test cases
# ---------------------------------------------------------------------------

class TestMergeLoraGguf(unittest.TestCase):
    def test_gdn_permutation_exact_qwen4_and_parameterized(self) -> None:
        # 1. Verify exact real Qwen4-35B-A3B layout (16, 2, 128) -> (2, 16, 128) on 4096 rows/cols
        idx_rows = np.arange(4096, dtype=np.float32)[:, None]
        p_rows = mlg.perm_gdn_rows(idx_rows, n_k_heads=16, v_per_k=2, head_dim=128)
        # First 16*128 = 2048 rows should come from v_slot=0 of every k_head (0..127, 256..383, ...)
        self.assertEqual(int(p_rows[0, 0]), 0)
        self.assertEqual(int(p_rows[128, 0]), 256)
        self.assertEqual(int(p_rows[2048, 0]), 128)
        self.assertEqual(int(p_rows[2048 + 128, 0]), 384)
        # Applying perm_gdn_cols on transposed matrix matches transpose
        p_cols = mlg.perm_gdn_cols(idx_rows.T, n_k_heads=16, v_per_k=2, head_dim=128)
        np.testing.assert_array_equal(p_cols, p_rows.T)

        # 2. Parameterized small GDN (n_k=2, v_per_k=2, head_dim=8 => qk_dim=16, v_dim=32, qkv=64)
        rng = np.random.default_rng(7)
        r = 4
        st = {
            "base_model.model.model.layers.0.linear_attn.in_proj_qkv.lora_A.weight": rng.standard_normal((r, 32)).astype(np.float32),
            "base_model.model.model.layers.0.linear_attn.in_proj_qkv.lora_B.weight": rng.standard_normal((64, r)).astype(np.float32),
            "base_model.model.model.layers.0.linear_attn.in_proj_z.lora_A.weight": rng.standard_normal((r, 32)).astype(np.float32),
            "base_model.model.model.layers.0.linear_attn.in_proj_z.lora_B.weight": rng.standard_normal((32, r)).astype(np.float32),
            "base_model.model.model.layers.0.linear_attn.out_proj.lora_A.weight": rng.standard_normal((r, 32)).astype(np.float32),
            "base_model.model.model.layers.0.linear_attn.out_proj.lora_B.weight": rng.standard_normal((32, r)).astype(np.float32),
            "base_model.model.model.layers.1.self_attn.q_proj.lora_A.weight": rng.standard_normal((r, 32)).astype(np.float32),
            "base_model.model.model.layers.1.self_attn.q_proj.lora_B.weight": rng.standard_normal((32, r)).astype(np.float32),
        }
        deltas_perm = mlg.compute_permuted_lora_deltas(
            st, lora_r=r, lora_alpha=8.0, gdn_perm=True, n_k_heads=2, v_per_k=2, head_dim=8
        )
        deltas_raw = mlg.compute_permuted_lora_deltas(
            st, lora_r=r, lora_alpha=8.0, gdn_perm=False, n_k_heads=2, v_per_k=2, head_dim=8
        )
        # Q and K slices [0:32] of attn_qkv must be identical; V slice [32:64] must be permuted
        np.testing.assert_array_equal(deltas_perm["blk.0.attn_qkv.weight"][:32], deltas_raw["blk.0.attn_qkv.weight"][:32])
        np.testing.assert_array_equal(
            deltas_perm["blk.0.attn_qkv.weight"][32:],
            mlg.perm_gdn_rows(deltas_raw["blk.0.attn_qkv.weight"][32:], 2, 2, 8),
        )
        np.testing.assert_array_equal(
            deltas_perm["blk.0.attn_gate.weight"],
            mlg.perm_gdn_rows(deltas_raw["blk.0.attn_gate.weight"], 2, 2, 8),
        )
        np.testing.assert_array_equal(
            deltas_perm["blk.0.ssm_out.weight"],
            mlg.perm_gdn_cols(deltas_raw["blk.0.ssm_out.weight"], 2, 2, 8),
        )
        # self_attn must NEVER be permuted
        np.testing.assert_array_equal(deltas_perm["blk.1.attn_q.weight"], deltas_raw["blk.1.attn_q.weight"])

    def test_layer_scales_parser_and_guards(self) -> None:
        fn = mlg.parse_layer_scales_spec("0-19:0.20,20-39:0.80")
        self.assertAlmostEqual(fn(0), 0.20)
        self.assertAlmostEqual(fn(19), 0.20)
        self.assertAlmostEqual(fn(20), 0.80)
        self.assertAlmostEqual(fn(39), 0.80)
        with self.assertRaises(KeyError):
            fn(40)

        with tempfile.TemporaryDirectory() as td:
            sched_p = Path(td) / "sched.json"
            sched_p.write_text(json.dumps({"default": 0.5, "layers": {"0-3": 0.25, "10": 0.75}}), encoding="utf-8")
            fn2 = mlg.parse_layer_scales_spec(None, schedule_file=sched_p)
            self.assertAlmostEqual(fn2(2), 0.25)
            self.assertAlmostEqual(fn2(10), 0.75)
            self.assertAlmostEqual(fn2(7), 0.50)

        with self.assertRaises(ValueError):
            mlg.parse_layer_scales_spec("0-3:-0.2")
        fn_neg = mlg.parse_layer_scales_spec("0-3:-0.2", allow_negative=True)
        self.assertAlmostEqual(fn_neg(1), -0.2)

    def test_safetensors_loader_f32_f16_bf16_and_guards(self) -> None:
        rng = np.random.default_rng(11)
        a_f32 = rng.standard_normal((4, 32)).astype(np.float32)
        b_f16 = rng.standard_normal((32, 4)).astype(np.float32)
        c_bf16 = rng.standard_normal((4, 32)).astype(np.float32)
        with tempfile.TemporaryDirectory() as td:
            sp = Path(td) / "adapter_model.safetensors"
            _write_synthetic_safetensors(sp, {"a": (a_f32, "F32"), "b": (b_f16, "F16"), "c": (c_bf16, "BF16")})
            loaded = mlg.load_safetensors_as_f32(sp)
            np.testing.assert_array_equal(loaded["a"], a_f32)
            np.testing.assert_allclose(loaded["b"], b_f16.astype(np.float16).astype(np.float32), atol=0.0)
            np.testing.assert_allclose(loaded["c"], c_bf16, rtol=1e-2, atol=1e-2)

            # Corrupt/truncated header must fail closed
            bad = Path(td) / "bad.safetensors"
            bad.write_bytes(struct.pack("<Q", 99999) + b"{}")
            with self.assertRaises(ValueError):
                mlg.load_safetensors_as_f32(bad)

    def test_q8_0_stochastic_rounding_prevents_grid_collapse_and_preserves_zero(self) -> None:
        rng = np.random.default_rng(123)
        # Create base weights on an exact Q8_0 grid (scale d ~= 0.015)
        w_true = (rng.standard_normal((128, 64)) * 0.5).astype(np.float32)
        q8_base_bytes = mlg.quantize_q8_0_nearest_bytes(w_true)
        w_base = mlg.dequantize_q8_0(np.frombuffer(q8_base_bytes, dtype=np.uint8), w_true.shape)

        # Realistic small LoRA delta (rms ~ 0.002 -> smaller than half a Q8_0 step ~0.0075!)
        lora_a = (rng.standard_normal((8, 64)) * 0.015).astype(np.float32)
        lora_b = (rng.standard_normal((128, 8)) * 0.015).astype(np.float32)
        delta = (2.0 * (lora_b @ lora_a)).astype(np.float32)
        d64 = delta.astype(np.float64)
        denom = float(np.sum(d64 * d64))

        for scale in (0.35, 0.50):
            d_scaled = (np.float32(scale) * delta).astype(np.float32)
            w_target = w_base + d_scaled

            # Naive nearest rounding collapses on existing Q8_0 grid
            b_near = mlg.quantize_q8_0_nearest_bytes(w_target)
            w_near = mlg.dequantize_q8_0(np.frombuffer(b_near, dtype=np.uint8), w_true.shape)
            proj_near = float(np.sum((w_near - w_base).astype(np.float64) * d64) / denom)

            # Stochastic rounding recovers true scale accurately & deterministically
            seed = mlg.deterministic_tensor_seed("blk.2.ssm_out.weight", scale)
            b_st1 = mlg.quantize_q8_0_stochastic_bytes(w_target, seed, orig_raw_bytes=q8_base_bytes, delta_f32=d_scaled)
            b_st2 = mlg.quantize_q8_0_stochastic_bytes(w_target, seed, orig_raw_bytes=q8_base_bytes, delta_f32=d_scaled)
            self.assertEqual(b_st1, b_st2)  # Deterministic!
            w_st = mlg.dequantize_q8_0(np.frombuffer(b_st1, dtype=np.uint8), w_true.shape)
            proj_st = float(np.sum((w_st - w_base).astype(np.float64) * d64) / denom)

            self.assertLess(proj_near, scale * 0.45, f"Expected nearest collapse, got {proj_near}")
            self.assertAlmostEqual(proj_st, scale, delta=0.05)

        # Exact zero delta -> 100% bit-identical to original Q8_0 bytes!
        zero_d = np.zeros_like(delta)
        b_zero = mlg.quantize_q8_0_stochastic_bytes(
            w_base, 999, orig_raw_bytes=q8_base_bytes, delta_f32=zero_d
        )
        self.assertEqual(b_zero, q8_base_bytes)

    def test_end_to_end_bf16_and_hybrid_q8_merge_verify_and_cli(self) -> None:
        rng = np.random.default_rng(42)
        # Small GDN dims: n_k=2, v_per_k=2, head_dim=8 => qk=16, v=32, qkv=64, embd=32
        w_ssm0 = (rng.standard_normal((32, 32)) * 0.4).astype(np.float32)
        w_q1 = (rng.standard_normal((32, 32)) * 0.4).astype(np.float32)
        w_untouched = (rng.standard_normal((64, 32)) * 0.3).astype(np.float32)
        w_q1_abliterated = (w_q1 + rng.standard_normal((32, 32)).astype(np.float32) * 0.05).astype(np.float32)

        r = 4
        lora_st = {
            "base_model.model.model.layers.0.linear_attn.out_proj.lora_A.weight": (rng.standard_normal((r, 32)) * 0.04).astype(np.float32),
            "base_model.model.model.layers.0.linear_attn.out_proj.lora_B.weight": (rng.standard_normal((32, r)) * 0.04).astype(np.float32),
            "base_model.model.model.layers.1.self_attn.q_proj.lora_A.weight": (rng.standard_normal((r, 32)) * 0.04).astype(np.float32),
            "base_model.model.model.layers.1.self_attn.q_proj.lora_B.weight": (rng.standard_normal((32, r)) * 0.04).astype(np.float32),
        }

        with tempfile.TemporaryDirectory() as td:
            tdir = Path(td)
            lora_dir = tdir / "lora"
            lora_dir.mkdir()
            _write_synthetic_safetensors(lora_dir / "adapter_model.safetensors", {k: (v, "F32") for k, v in lora_st.items()})
            (lora_dir / "adapter_config.json").write_text(json.dumps({"r": r, "lora_alpha": 8}), encoding="utf-8")

            # 1. BF16 GGUF (like UD-Q8_K_XL)
            bf16_gguf = tdir / "base_bf16.gguf"
            _write_synthetic_gguf(
                bf16_gguf,
                [
                    ("blk.0.ssm_out.weight", (32, 32), 30, mlg.f32_to_bf16_bytes(w_ssm0)),
                    ("blk.1.attn_q.weight", (32, 32), 30, mlg.f32_to_bf16_bytes(w_q1)),
                    ("output.weight", (32, 64), 8, mlg.quantize_q8_0_nearest_bytes(w_untouched)),
                ],
            )
            # 2. Base Q8_0 GGUF (like Unsloth UD-Q4_K_XL)
            base_q8_gguf = tdir / "base_q8.gguf"
            _write_synthetic_gguf(
                base_q8_gguf,
                [
                    ("blk.0.ssm_out.weight", (32, 32), 8, mlg.quantize_q8_0_nearest_bytes(w_ssm0)),
                    ("blk.1.attn_q.weight", (32, 32), 8, mlg.quantize_q8_0_nearest_bytes(w_q1)),
                    ("output.weight", (32, 64), 8, mlg.quantize_q8_0_nearest_bytes(w_untouched)),
                ],
            )
            # 3. Abliterated Q8_0 GGUF (blk.0 matches base, blk.1 is modified!)
            ablit_q8_gguf = tdir / "ablit_q8.gguf"
            _write_synthetic_gguf(
                ablit_q8_gguf,
                [
                    ("blk.0.ssm_out.weight", (32, 32), 8, mlg.quantize_q8_0_nearest_bytes(w_ssm0)),
                    ("blk.1.attn_q.weight", (32, 32), 8, mlg.quantize_q8_0_nearest_bytes(w_q1_abliterated)),
                    ("output.weight", (32, 64), 8, mlg.quantize_q8_0_nearest_bytes(w_untouched)),
                ],
            )

            original = _sha256(bf16_gguf)
            with self.assertRaisesRegex(ValueError, "collide"):
                mlg.main(["--gguf", str(bf16_gguf), "--lora-dir", str(lora_dir),
                          "--dry-run", "--report-json", str(bf16_gguf)])
            with self.assertRaisesRegex(ValueError, "collide"):
                mlg.main(["--gguf", str(bf16_gguf), "--lora-dir", str(lora_dir),
                          "--verify-only", "--base-gguf", str(base_q8_gguf),
                          "--report-json", str(base_q8_gguf)])
            for collision in (bf16_gguf, lora_dir / "adapter_model.safetensors",
                              lora_dir / "adapter_config.json", tdir / "result.gguf"):
                with self.subTest(path=collision), self.assertRaisesRegex(ValueError, "collide"):
                    mlg.main(["--gguf", str(bf16_gguf), "--lora-dir", str(lora_dir),
                              "--dry-run", "--out", str(tdir / "result.gguf"),
                              "--report-json", str(collision)])
            self.assertEqual(original, _sha256(bf16_gguf))
            # CLI --dry-run on BF16 GGUF
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = mlg.main([
                    "--gguf", str(bf16_gguf),
                    "--lora-dir", str(lora_dir),
                    "--gdn-n-k-heads", "2", "--gdn-v-per-k", "2", "--gdn-head-dim", "8",
                    "--dry-run",
                ])
            self.assertEqual(rc, 0)
            dry = json.loads(buf.getvalue())
            self.assertTrue(dry["compatible"])
            self.assertEqual(dry["target_type_counts"], {"BF16": 2})

            # CLI layer-wise merge on BF16 GGUF + full verify
            out_bf16 = tdir / "merged_bf16.gguf"
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = mlg.main([
                    "--gguf", str(bf16_gguf),
                    "--lora-dir", str(lora_dir),
                    "--layer-scales", "0:0.20,1:0.80",
                    "--gdn-n-k-heads", "2", "--gdn-v-per-k", "2", "--gdn-head-dim", "8",
                    "--out", str(out_bf16),
                    "--verify-all-targets", "--verify-all-untouched",
                ])
            self.assertEqual(rc, 0)
            res = json.loads(buf.getvalue())
            self.assertTrue(res["ok"])
            self.assertTrue(res["verify"]["all_checked_targets_bit_exact"])
            self.assertTrue(res["verify"]["untouched_byte_identical"])
            self.assertEqual(res["path_counts"], {"native_bf16": 2})

            # CLI hybrid merge on abliterated Q8_0 GGUF using --bf16-ref + --base-q8-ref
            out_ablit = tdir / "merged_ablit_u35.gguf"
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = mlg.main([
                    "--gguf", str(ablit_q8_gguf),
                    "--lora-dir", str(lora_dir),
                    "--scale", "0.35",
                    "--bf16-ref", str(bf16_gguf),
                    "--base-q8-ref", str(base_q8_gguf),
                    "--gdn-n-k-heads", "2", "--gdn-v-per-k", "2", "--gdn-head-dim", "8",
                    "--out", str(out_ablit),
                    "--verify-all-targets", "--verify-all-untouched",
                ])
            self.assertEqual(rc, 0)
            res_hyb = json.loads(buf.getvalue())
            self.assertEqual(res_hyb["path_counts"], {"bf16_ref_to_q8_0": 1, "q8_0_stochastic": 1})
            self.assertTrue(res_hyb["verify"]["all_checked_targets_bit_exact"])
            self.assertTrue(res_hyb["verify"]["untouched_byte_identical"])
            self.assertEqual(res_hyb["verify"]["target_checks"]["blk.0.ssm_out.weight"]["path"], "bf16_ref_to_q8_0")
            self.assertEqual(res_hyb["verify"]["target_checks"]["blk.1.attn_q.weight"]["path"], "q8_0_stochastic")

            # Standalone --verify-only must succeed on out_ablit
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = mlg.main([
                    "--verify-only",
                    "--base-gguf", str(ablit_q8_gguf),
                    "--gguf", str(out_ablit),
                    "--lora-dir", str(lora_dir),
                    "--scale", "0.35",
                    "--bf16-ref", str(bf16_gguf),
                    "--base-q8-ref", str(base_q8_gguf),
                    "--gdn-n-k-heads", "2", "--gdn-v-per-k", "2", "--gdn-head-dim", "8",
                ])
            self.assertEqual(rc, 0)
            self.assertTrue(json.loads(buf.getvalue())["verify"]["ok"])

            # Path collision guard: --out == --gguf must raise ValueError
            with self.assertRaises(ValueError):
                mlg.main([
                    "--gguf", str(bf16_gguf),
                    "--lora-dir", str(lora_dir),
                    "--scale", "0.50",
                    "--gdn-n-k-heads", "2", "--gdn-v-per-k", "2", "--gdn-head-dim", "8",
                    "--out", str(bf16_gguf),
                ])

            # --in-place --yes-in-place matches copy merge bit-for-bit
            inplace_copy = tdir / "inplace.gguf"
            inplace_copy.write_bytes(bf16_gguf.read_bytes())
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = mlg.main([
                    "--gguf", str(inplace_copy),
                    "--lora-dir", str(lora_dir),
                    "--layer-scales", "0:0.20,1:0.80",
                    "--gdn-n-k-heads", "2", "--gdn-v-per-k", "2", "--gdn-head-dim", "8",
                    "--in-place", "--yes-in-place",
                ])
            self.assertEqual(rc, 0)
            self.assertEqual(_sha256(inplace_copy), _sha256(out_bf16))

    def test_unsupported_quant_type_rejected_fail_closed(self) -> None:
        # Target tensor quantized as Q4_K (type_id=12, block_size=256, 144 bytes/block) must fail dry-run & merge
        rng = np.random.default_rng(9)
        r = 4
        with tempfile.TemporaryDirectory() as td:
            tdir = Path(td)
            lora_dir = tdir / "lora"
            lora_dir.mkdir()
            _write_synthetic_safetensors(
                lora_dir / "adapter_model.safetensors",
                {
                    "base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight": (rng.standard_normal((r, 256)) * 0.01, "F32"),
                    "base_model.model.model.layers.0.self_attn.q_proj.lora_B.weight": (rng.standard_normal((16, r)) * 0.01, "F32"),
                },
            )
            (lora_dir / "adapter_config.json").write_text(json.dumps({"r": r, "lora_alpha": 8}), encoding="utf-8")

            q4k_gguf = tdir / "q4k_target.gguf"
            _write_synthetic_gguf(
                q4k_gguf,
                [
                    ("blk.0.attn_q.weight", (256, 16), 12, b"\x00" * (16 * 144)),
                ],
            )
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = mlg.main(["--gguf", str(q4k_gguf), "--lora-dir", str(lora_dir), "--dry-run"])
            self.assertEqual(rc, 2)
            dry = json.loads(buf.getvalue())
            self.assertFalse(dry["compatible"])
            self.assertIn("Q4_K", dry["unsupported_types"])

            with self.assertRaises(ValueError):
                mlg.main([
                    "--gguf", str(q4k_gguf),
                    "--lora-dir", str(lora_dir),
                    "--scale", "0.50",
                    "--out", str(tdir / "should_not_exist.gguf"),
                ])
            self.assertFalse((tdir / "should_not_exist.gguf").exists())


if __name__ == "__main__":
    unittest.main()
