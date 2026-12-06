#!/usr/bin/env python3
"""Unit tests for head/patch_lm_head_ja.py (synthetic GGUF round-trips)."""
from __future__ import annotations

import json
import struct
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "head"))
sys.path.insert(0, str(ROOT / "ban"))

import patch_lm_head_ja as plh  # noqa: E402


def _gguf_str(s: str) -> bytes:
    b = s.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


def _build_synthetic_gguf(
    path: Path,
    *,
    tokens: list[str],
    ne0: int,
    ttype: int,
    row_bytes: int,
    include_second_tensor: bool = True,
) -> tuple[list[bytes], bytes]:
    """Create a valid GGUF v3 file with tokenizer.ggml.tokens, output.weight, and optional dummy tensor."""
    n_vocab = len(tokens)
    rows = [bytes([(i * 37 + j * 13 + 7) & 0xFF for j in range(row_bytes)]) for i in range(n_vocab)]
    # Guarantee no row is accidentally all-zero
    rows = [b"\x01" + r[1:] for r in rows]
    dummy_bytes = b"\xAB\xCD\xEF\x01" * 16  # 64 bytes (aligned to 32)

    # KV entries: general.architecture, tokenizer.ggml.model, tokenizer.ggml.tokens
    kvs = []
    kvs.append(_gguf_str("general.architecture") + struct.pack("<I", 8) + _gguf_str("qwen35moe"))
    kvs.append(_gguf_str("tokenizer.ggml.model") + struct.pack("<I", 8) + _gguf_str("gpt2"))
    # Array of strings (vtype=9, elem_type=8)
    tok_arr = struct.pack("<IQ", 8, len(tokens)) + b"".join(_gguf_str(t) for t in tokens)
    kvs.append(_gguf_str("tokenizer.ggml.tokens") + struct.pack("<I", 9) + tok_arr)

    tensors_meta = []
    output_total = row_bytes * n_vocab
    tensors_meta.append(
        _gguf_str("output.weight")
        + struct.pack("<I", 2)
        + struct.pack("<QQ", ne0, n_vocab)
        + struct.pack("<IQ", ttype, 0)
    )
    if include_second_tensor:
        second_offset = ((output_total + 31) // 32) * 32
        tensors_meta.append(
            _gguf_str("dummy.weight")
            + struct.pack("<I", 2)
            + struct.pack("<QQ", 4, len(dummy_bytes) // 16)
            + struct.pack("<IQ", 0, second_offset)
        )
    else:
        second_offset = output_total

    hdr = (
        b"GGUF"
        + struct.pack("<IQQ", 3, len(tensors_meta), len(kvs))
        + b"".join(kvs)
        + b"".join(tensors_meta)
    )
    pad = (-len(hdr)) % 32
    hdr += b"\x00" * pad

    payload = b"".join(rows)
    if include_second_tensor:
        payload += b"\x00" * (second_offset - output_total) + dummy_bytes

    path.write_bytes(hdr + payload)
    return rows, dummy_bytes


class TestPatchLmHeadJa(unittest.TestCase):
    def setUp(self) -> None:
        # Synthetic GPT-2 byte-encoded vocab mixing JA, EN, Simplified ZH, Hangul, Cyrillic, special
        self.tokens = [
            "a",                           # 0: single-byte ASCII -> KEEP
            "def",                         # 1: code ASCII -> KEEP
            "日本",                        # 2: valid JIS JA -> KEEP
            "これ",                        # 3: hiragana -> KEEP
            "视频",                        # 4: Simplified ZH (non-JIS) -> BAN
            "无",                          # 5: JIS-2 simplified variant -> BAN
            "但是",                        # 6: ZH exact phrase -> BAN
            "한국",                        # 7: Hangul -> BAN
            "привет",                      # 8: Cyrillic -> BAN
            "<|im_end|>",                  # 9: special token -> PROTECT
        ]
        # Convert to GPT-2 byte-unicode strings like Qwen tokenizer
        b2u = {b: u for u, b in plh.gbl.unicode_to_bytes_map().items()}
        self.gpt2_tokens = [
            t if t.startswith("<|") else "".join(b2u[b] for b in t.encode("utf-8"))
            for t in self.tokens
        ]

    def test_extract_standalone_head_q6_k(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            src = Path(td) / "src.gguf"
            head = Path(td) / "head.gguf"
            rows, _ = _build_synthetic_gguf(
                src, tokens=self.gpt2_tokens, ne0=256, ttype=14, row_bytes=210
            )
            ban_ids, meta = plh.resolve_ban_ids(src, len(self.tokens), preset="ja-strict", special_start=9)
            self.assertEqual(ban_ids, [4, 5, 6, 7, 8])
            self.assertEqual(meta["rows_to_zero"], 5)

            res = plh.extract_standalone_head_gguf(src, head, ban_ids)
            self.assertEqual(res["quant_type"], "Q6_K")
            self.assertEqual(res["rows_zeroed"], 5)
            self.assertEqual(res["rows_untouched"], 5)

            ver = plh.verify_patched_gguf(head, ban_ids)
            self.assertTrue(ver["ok"])
            self.assertEqual(ver["banned_rows_zero"], 5)
            self.assertEqual(ver["banned_rows_nonzero"], 0)
            self.assertEqual(ver["unbanned_rows_nonzero"], 5)

            # Confirm untouched rows are bit-identical and banned rows are 0x00
            info = plh.inspect_gguf_tensor(head)
            self.assertEqual(info["architecture"], "qwen35moe")
            data = head.read_bytes()[int(info["abs_offset"]) :]
            self.assertEqual(len(data), len(self.tokens) * 210)
            for i in range(len(self.tokens)):
                got = data[i * 210 : (i + 1) * 210]
                if i in ban_ids:
                    self.assertEqual(got, b"\x00" * 210)
                else:
                    self.assertEqual(got, rows[i])

    def test_patch_full_gguf_preserves_other_tensors_bit_identically(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            src = Path(td) / "src.gguf"
            out = Path(td) / "patched.gguf"
            rows, dummy_bytes = _build_synthetic_gguf(
                src, tokens=self.gpt2_tokens, ne0=32, ttype=1, row_bytes=64  # F16
            )
            ban_ids, _ = plh.resolve_ban_ids(src, len(self.tokens), preset="ja-strict", special_start=9)
            res = plh.patch_full_gguf(src, out, ban_ids)
            self.assertEqual(res["quant_type"], "F16")
            self.assertEqual(out.stat().st_size, src.stat().st_size)

            # Verify dummy.weight is 100% untouched
            dummy_info = plh.inspect_gguf_tensor(out, tensor_name="dummy.weight")
            out_bytes = out.read_bytes()
            got_dummy = out_bytes[int(dummy_info["abs_offset"]) : int(dummy_info["abs_offset"]) + len(dummy_bytes)]
            self.assertEqual(got_dummy, dummy_bytes)

            # Verify output.weight
            ver = plh.verify_patched_gguf(out, ban_ids)
            self.assertTrue(ver["ok"])
            self.assertNotEqual(res["tensor_sha256_before"], res["tensor_sha256_after"])

            # Verify unbanned rows equal originals
            head_info = plh.inspect_gguf_tensor(out)
            base = int(head_info["abs_offset"])
            for i in range(len(self.tokens)):
                got = out_bytes[base + i * 64 : base + (i + 1) * 64]
                self.assertEqual(got, b"\x00" * 64 if i in ban_ids else rows[i])

    def test_in_place_and_ban_file_ignores_soft_bias_and_protects_special(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            src = Path(td) / "src.gguf"
            ban_json = Path(td) / "logit_bias.json"
            _build_synthetic_gguf(src, tokens=self.gpt2_tokens, ne0=32, ttype=30, row_bytes=64)  # BF16

            # Include hard ban (-100), soft EN bias (-2.5, must be ignored), and special token 9 (must be protected)
            ban_json.write_text(json.dumps({"1": -2.5, "4": -100.0, "7": -100.0, "9": -100.0}), encoding="utf-8")

            ban_ids, meta = plh.resolve_ban_ids(src, len(self.tokens), ban_file=ban_json, special_start=9)
            self.assertEqual(ban_ids, [4, 7])
            self.assertEqual(meta["ignored_soft_bias_count"], 1)
            self.assertEqual(meta["skipped_special_guard"], 1)

            plh.patch_gguf_in_place(src, ban_ids)
            ver = plh.verify_patched_gguf(src, ban_ids)
            self.assertTrue(ver["ok"])
            self.assertEqual(ver["banned_rows_zero"], 2)
            self.assertEqual(ver["unbanned_rows_nonzero"], 8)

    def test_ja_zh_only_and_keep_script_flags(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            src = Path(td) / "src.gguf"
            _build_synthetic_gguf(src, tokens=self.gpt2_tokens, ne0=256, ttype=14, row_bytes=210)
            # ja-zh-only keeps Hangul (7) and Cyrillic (8), zeros Simplified ZH (4,5,6)
            ids_zh_only, _ = plh.resolve_ban_ids(src, len(self.tokens), preset="ja-zh-only", special_start=9)
            self.assertEqual(ids_zh_only, [4, 5, 6])
            # ja-strict + keep_hangul keeps Hangul (7), zeros ZH (4,5,6) + Cyrillic (8)
            ids_keep_ko, _ = plh.resolve_ban_ids(
                src, len(self.tokens), preset="ja-strict", special_start=9, keep_hangul=True
            )
            self.assertEqual(ids_keep_ko, [4, 5, 6, 8])
            # ja-strict + keep_cyrillic keeps Cyrillic (8), zeros ZH (4,5,6) + Hangul (7)
            ids_keep_ru, _ = plh.resolve_ban_ids(
                src, len(self.tokens), preset="ja-strict", special_start=9, keep_cyrillic=True
            )
            self.assertEqual(ids_keep_ru, [4, 5, 6, 7])


if __name__ == "__main__":
    unittest.main()
