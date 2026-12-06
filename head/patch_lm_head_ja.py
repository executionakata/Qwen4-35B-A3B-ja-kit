#!/usr/bin/env python3
"""Zero-overhead Japanese LM head (`output.weight`) row-zeroing tool for Qwen4-35B-A3B GGUFs.

Zero external dependencies (Python standard library only).

Strictly zeroes (`0x00` bytes -> exact weight 0.0 -> exact logit 0.0) ONLY the banned
vocabulary rows of `output.weight`, leaving every other row and tensor bit-identical.

Why exact zeroing (`w_i = 0`) instead of tiny perturbation (`1e-6`)?
  - Exact `w_i = 0` guarantees dot product `z_i = w_i . h == 0.0` for EVERY hidden state `h`
    (never sign-flips positive even when `h` has negative entries).
  - Under Qwen4 official Thinking sampling (`temperature=1.0, top_p=0.95, top_k=20`),
    every valid position has its 20th-highest logit `z_(20) > 0.0`, so zeroed rows at
    `logit = 0.0` fall strictly outside `top_k=20` and receive exact `0.0000%` sampling
    probability with ZERO runtime logit-bias overhead.
  - IMPORTANT: Always keep `top_k <= 40` (official `top_k=20` recommended) or `min_p >= 0.01`
    enabled when using a zeroed `output.weight` head.

Modes:
  1. `--extract-head-gguf OUT.gguf`
       Produces a compact standalone 1-tensor GGUF (~417 MB for Q6_K) containing ONLY the
       patched `output.weight` for Strata's `--native-head-gguf` flag (no Strata source patch
       needed, survives Strata updates, and shared bit-identically across Unsloth UD-IQ4_XS /
       UD-Q4_K_S / UD-Q4_K_XL).
  2. `--out OUT.gguf`
       Streams the full source GGUF to `OUT.gguf`, zeroing only the banned rows of
       `output.weight` (for llama.cpp / Ollama / LM Studio / Strata).
  3. `--in-place --yes-in-place`
       Patches the banned rows of `output.weight` directly in-place inside `--gguf`.
  4. `--verify-only`
       Audits an existing patched GGUF or standalone head GGUF to verify that every banned
       row is strictly `0x00` and non-banned rows remain populated.

License: Apache-2.0
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import struct
import sys
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

# Ensure sibling `ban/generate_ban_list.py` is importable whether invoked as script or module
_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT / "ban") not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT / "ban"))

import generate_ban_list as gbl  # noqa: E402

GGUF_MAGIC = b"GGUF"
GGUF_DEFAULT_ALIGNMENT = 32
GGUF_TYPE_UINT32 = 4
GGUF_TYPE_STRING = 8

GGUF_SCALAR_SIZES: Dict[int, int] = {
    0: 1,   # UINT8
    1: 1,   # INT8
    2: 2,   # UINT16
    3: 2,   # INT16
    4: 4,   # UINT32
    5: 4,   # INT32
    6: 4,   # FLOAT32
    7: 1,   # BOOL
    10: 8,  # UINT64
    11: 8,  # INT64
    12: 8,  # FLOAT64
}

# GGML quantization types where an all-zero (`0x00`) block mathematically dequantizes
# to exact `0.0` for every element in the block (scale d == 0.0 and/or zero code == 0.0).
# Maps ggml_type_id -> (name, block_size, type_size_bytes)
GGML_ZERO_SAFE_TYPES: Dict[int, Tuple[str, int, int]] = {
    0: ("F32", 1, 4),
    1: ("F16", 1, 2),
    2: ("Q4_0", 32, 18),
    3: ("Q4_1", 32, 20),
    6: ("Q5_0", 32, 22),
    7: ("Q5_1", 32, 24),
    8: ("Q8_0", 32, 34),
    10: ("Q2_K", 256, 84),
    11: ("Q3_K", 256, 110),
    12: ("Q4_K", 256, 144),
    13: ("Q5_K", 256, 176),
    14: ("Q6_K", 256, 210),
    15: ("Q8_K", 256, 292),
    20: ("IQ4_NL", 32, 18),
    23: ("IQ4_XS", 256, 136),
    30: ("BF16", 1, 2),
    39: ("MXFP4", 32, 17),
}

STREAM_CHUNK_BYTES = 32 * 1024 * 1024


def _read_exact(f, n: int) -> bytes:
    buf = f.read(n)
    if len(buf) != n:
        raise EOFError(f"Unexpected EOF: expected {n} bytes, got {len(buf)}")
    return buf


def _read_u32(f) -> int:
    return struct.unpack("<I", _read_exact(f, 4))[0]


def _read_u64(f) -> int:
    return struct.unpack("<Q", _read_exact(f, 8))[0]


def _read_str(f) -> str:
    n = _read_u64(f)
    return _read_exact(f, n).decode("utf-8", errors="replace")


def _skip_kv_val(f, vtype: int) -> None:
    if vtype == GGUF_TYPE_STRING:
        n = _read_u64(f)
        f.seek(n, os.SEEK_CUR)
    elif vtype == 9:  # ARRAY
        et, cnt = struct.unpack("<IQ", _read_exact(f, 12))
        if et in GGUF_SCALAR_SIZES:
            f.seek(cnt * GGUF_SCALAR_SIZES[et], os.SEEK_CUR)
        else:
            for _ in range(cnt):
                _skip_kv_val(f, et)
    elif vtype in GGUF_SCALAR_SIZES:
        f.seek(GGUF_SCALAR_SIZES[vtype], os.SEEK_CUR)
    else:
        raise ValueError(f"Unsupported GGUF metadata value type: {vtype}")


def inspect_gguf_tensor(gguf_path: Path, tensor_name: str = "output.weight") -> Dict[str, object]:
    """Locate `tensor_name` and key metadata inside a GGUF v2/v3 file without loading weights."""
    file_size = gguf_path.stat().st_size
    with open(gguf_path, "rb") as f:
        magic = _read_exact(f, 4)
        if magic != GGUF_MAGIC:
            raise ValueError(f"Not a valid GGUF file (magic={magic!r}): {gguf_path}")
        version, n_tensors, n_kv = struct.unpack("<IQQ", _read_exact(f, 20))
        if version not in (2, 3):
            raise ValueError(f"Unsupported GGUF version {version} in {gguf_path}")

        alignment = GGUF_DEFAULT_ALIGNMENT
        architecture: Optional[str] = None
        has_tokenizer_tokens = False

        for _ in range(n_kv):
            key = _read_str(f)
            vtype = _read_u32(f)
            if key == "general.alignment" and vtype == GGUF_TYPE_UINT32:
                alignment = _read_u32(f)
            elif key == "general.architecture" and vtype == GGUF_TYPE_STRING:
                architecture = _read_str(f)
            else:
                if key == "tokenizer.ggml.tokens":
                    has_tokenizer_tokens = True
                _skip_kv_val(f, vtype)

        found = None
        for _ in range(n_tensors):
            name = _read_str(f)
            ndims = _read_u32(f)
            dims = struct.unpack(f"<{ndims}Q", _read_exact(f, 8 * ndims))
            ttype, offset = struct.unpack("<IQ", _read_exact(f, 12))
            if name == tensor_name:
                found = (name, dims, ttype, offset)

        pos = f.tell()
        data_start = ((pos + alignment - 1) // alignment) * alignment

    if found is None:
        raise KeyError(f"Tensor '{tensor_name}' not found in {gguf_path}")

    name, dims, ttype, offset = found
    if len(dims) != 2:
        raise ValueError(f"Expected 2D tensor for '{name}', got shape {dims}")
    if ttype not in GGML_ZERO_SAFE_TYPES:
        raise ValueError(
            f"Unsupported or non-zero-safe GGML type id={ttype} for '{name}'. "
            f"Supported: {sorted((k, v[0]) for k, v in GGML_ZERO_SAFE_TYPES.items())}"
        )

    type_name, block_size, type_size = GGML_ZERO_SAFE_TYPES[ttype]
    ne0, ne1 = int(dims[0]), int(dims[1])
    if ne0 % block_size != 0:
        raise ValueError(f"Tensor '{name}' ne0={ne0} is not divisible by {type_name} block_size={block_size}")

    row_bytes = (ne0 // block_size) * type_size
    total_bytes = row_bytes * ne1
    abs_offset = data_start + offset
    if abs_offset + total_bytes > file_size:
        raise ValueError(
            f"Tensor '{name}' extends past EOF ({abs_offset} + {total_bytes} > {file_size})"
        )

    return {
        "gguf_version": version,
        "alignment": alignment,
        "architecture": architecture or "qwen4",
        "has_tokenizer_tokens": has_tokenizer_tokens,
        "tensor_name": name,
        "ne0": ne0,
        "ne1": ne1,
        "ttype": ttype,
        "type_name": type_name,
        "block_size": block_size,
        "type_size": type_size,
        "row_bytes": row_bytes,
        "total_bytes": total_bytes,
        "data_start": data_start,
        "tensor_offset": offset,
        "abs_offset": abs_offset,
        "file_size": file_size,
    }


def load_hard_ban_ids_from_file(ban_file: Path) -> Tuple[List[int], int]:
    """Load hard-ban token IDs from logit_bias.json, logit_bias_pairs.json, or ban_ids.txt.

    Returns (sorted_hard_ban_ids, ignored_soft_bias_count).
    """
    text = ban_file.read_text(encoding="utf-8").strip()
    ignored_soft = 0
    ids: Set[int] = set()

    if ban_file.suffix.lower() == ".json" or text.startswith(("{", "[")):
        data = json.loads(text)
        if isinstance(data, dict):
            for k, v in data.items():
                fv = float(v)
                if fv <= -50.0:
                    ids.add(int(k))
                else:
                    ignored_soft += 1
        elif isinstance(data, list):
            for item in data:
                if isinstance(item, (list, tuple)) and len(item) == 2:
                    tid, val = int(item[0]), item[1]
                    if val is False or (isinstance(val, (int, float)) and not isinstance(val, bool) and float(val) <= -50.0):
                        ids.add(tid)
                    else:
                        ignored_soft += 1
                elif isinstance(item, int):
                    ids.add(item)
                else:
                    raise ValueError(f"Unsupported entry in ban JSON list: {item!r}")
        else:
            raise ValueError(f"Unsupported JSON root type in {ban_file}: {type(data).__name__}")
    else:
        for line in text.splitlines():
            s = line.strip()
            if not s or s.startswith("#"):
                continue
            if s.startswith("id:"):
                s = s[3:].strip()
            ids.add(int(s))

    return sorted(ids), ignored_soft


def resolve_ban_ids(
    gguf_path: Path,
    n_vocab: int,
    *,
    preset: str = "ja-strict",
    vocab_source: Optional[Path] = None,
    ban_file: Optional[Path] = None,
    special_start: Optional[int] = None,
    extra_zh_phrases: Optional[Path] = None,
    protect_jis2004: bool = False,
    keep_cyrillic: bool = False,
    keep_hangul: bool = False,
) -> Tuple[List[int], Dict[str, object]]:
    """Compute or load the exact sorted list of token IDs to zero in `output.weight`."""
    default_special = 248044 if n_vocab == 248320 else n_vocab
    meta: Dict[str, object] = {}

    if ban_file is not None:
        raw_ids, ignored_soft = load_hard_ban_ids_from_file(ban_file)
        eff_special = special_start if special_start is not None else default_special
        meta["source"] = "ban_file"
        meta["ban_file"] = str(ban_file)
        meta["ignored_soft_bias_count"] = ignored_soft
    else:
        vsrc = vocab_source if vocab_source is not None else gguf_path
        try:
            entries, hint = gbl.load_vocab_entries(vsrc)
        except ValueError as exc:
            raise ValueError(
                f"{exc}. If this GGUF shard does not embed tokenizer metadata, pass "
                f"--vocab-source <vocab.json|tokenizer.json|full.gguf> or --ban-file <logit_bias.json>."
            ) from exc
        if len(entries) != n_vocab:
            raise ValueError(
                f"Vocabulary size mismatch: vocab_source has {len(entries)} tokens, "
                f"but output.weight has ne1={n_vocab} rows."
            )
        eff_special = special_start if special_start is not None else hint
        cats: Set[str] = {"non_jis_han"}
        if preset != "ja-zh-only":
            if not keep_cyrillic:
                cats.add("cyrillic")
            if not keep_hangul:
                cats.add("hangul")
        zh_phrases: Set[str] = set()
        if preset in ("ja-zh-only", "ja-strict", "ja-strict-plus-extra"):
            cats.update({"jis2_simplified_variants", "zh_exact_phrases"})
            zh_phrases.update(gbl.STRICT_SAFE_ZH_EXACT_TOKENS)
        if preset == "ja-strict-plus-extra":
            cats.update({"arabic", "thai", "devanagari"})
        if extra_zh_phrases is not None:
            cats.add("zh_exact_phrases")
            for line in extra_zh_phrases.read_text(encoding="utf-8").splitlines():
                s = line.strip()
                if s and not s.startswith("#"):
                    zh_phrases.add(s)

        plan = gbl.build_ban_plan(
            entries,
            special_start=eff_special,
            categories=cats,
            zh_exact_phrases=zh_phrases,
            include_jis2004=protect_jis2004,
            soft_en_prose=False,
            protect_tech_code=False,
        )
        raw_ids = list(plan["banned_ids"])  # type: ignore[arg-type]
        meta["source"] = "preset"
        meta["preset"] = preset
        meta["counts_by_category"] = plan["counts_by_category"]
        meta["protected"] = plan["protected"]

    # Hard safety filter: never zero special tokens or out-of-range rows
    filtered: List[int] = []
    skipped_special = 0
    skipped_oob = 0
    for tid in sorted(set(raw_ids)):
        if tid < 0 or tid >= n_vocab:
            skipped_oob += 1
        elif tid >= eff_special:
            skipped_special += 1
        else:
            filtered.append(tid)

    meta["special_start"] = eff_special
    meta["skipped_special_guard"] = skipped_special
    meta["skipped_out_of_bounds"] = skipped_oob
    meta["rows_to_zero"] = len(filtered)
    return filtered, meta


def _gguf_str(s: str) -> bytes:
    b = s.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


def _kv_str(key: str, val: str) -> bytes:
    return _gguf_str(key) + struct.pack("<I", GGUF_TYPE_STRING) + _gguf_str(val)


def _kv_u32(key: str, val: int) -> bytes:
    return _gguf_str(key) + struct.pack("<II", GGUF_TYPE_UINT32, val)


def _read_raw_kv_entries(
    src_gguf: Path,
    *,
    skip_prefixes: Tuple[str, ...] = ("tokenizer.",),
    skip_keys: Tuple[str, ...] = ("general.alignment", "qwen4_ja_kit.preset", "qwen4_ja_kit.rows_zeroed"),
) -> List[bytes]:
    """Copy non-tokenizer raw KV entries verbatim from `src_gguf` so Strata engine checks
    (e.g. `qwen4exp.block_count`, `general.architecture`) succeed on standalone head GGUFs."""
    kept: List[bytes] = []
    with open(src_gguf, "rb") as f:
        magic = _read_exact(f, 4)
        if magic != GGUF_MAGIC:
            raise ValueError(f"Not a valid GGUF file: {src_gguf}")
        _ver, _n_tensors, n_kv = struct.unpack("<IQQ", _read_exact(f, 20))
        for _ in range(n_kv):
            start = f.tell()
            key = _read_str(f)
            vtype = _read_u32(f)
            _skip_kv_val(f, vtype)
            end = f.tell()
            if key in skip_keys or any(key.startswith(p) for p in skip_prefixes):
                continue
            f.seek(start)
            kept.append(_read_exact(f, end - start))
    return kept


def build_standalone_head_header(
    *,
    tensor_name: str,
    ne0: int,
    ne1: int,
    ttype: int,
    architecture: str,
    preset_label: str,
    rows_zeroed: int,
    inherited_kvs: Optional[List[bytes]] = None,
    alignment: int = GGUF_DEFAULT_ALIGNMENT,
) -> bytes:
    """Build a valid GGUF v3 1-tensor header containing only `output.weight`."""
    if inherited_kvs:
        kvs = list(inherited_kvs) + [
            _kv_u32("general.alignment", alignment),
            _kv_str("qwen4_ja_kit.preset", preset_label),
            _kv_u32("qwen4_ja_kit.rows_zeroed", rows_zeroed),
        ]
    else:
        kvs = [
            _kv_str("general.architecture", architecture),
            _kv_str("general.name", f"Qwen4-35B-A3B {preset_label} zeroed output head"),
            _kv_u32("general.alignment", alignment),
            _kv_str("qwen4_ja_kit.preset", preset_label),
            _kv_u32("qwen4_ja_kit.rows_zeroed", rows_zeroed),
        ]
    head = b"GGUF" + struct.pack("<IQQ", 3, 1, len(kvs)) + b"".join(kvs)
    head += _gguf_str(tensor_name) + struct.pack("<I", 2) + struct.pack("<QQ", ne0, ne1)
    head += struct.pack("<I", ttype) + struct.pack("<Q", 0)
    pad = (-len(head)) % alignment
    head += b"\x00" * pad
    return head


def _stream_patch_tensor(
    fin,
    fout,
    *,
    ne1: int,
    row_bytes: int,
    ban_set: Set[int],
    compute_hash: bool = True,
) -> Tuple[Optional[str], Optional[str]]:
    """Read `ne1` rows from `fin`, write patched rows to `fout` (zeroing `ban_set`)."""
    zero_row = b"\x00" * row_bytes
    h_before = hashlib.sha256() if compute_hash else None
    h_after = hashlib.sha256() if compute_hash else None

    rows_per_chunk = max(1, (8 * 1024 * 1024) // row_bytes)
    r = 0
    while r < ne1:
        batch = min(rows_per_chunk, ne1 - r)
        raw = _read_exact(fin, batch * row_bytes)
        if h_before is not None:
            h_before.update(raw)

        # Fast-path: check if any row in this batch is banned
        has_banned = any((r + i) in ban_set for i in range(batch))
        if not has_banned:
            fout.write(raw)
            if h_after is not None:
                h_after.update(raw)
        else:
            buf = bytearray(raw)
            for i in range(batch):
                if (r + i) in ban_set:
                    s = i * row_bytes
                    buf[s : s + row_bytes] = zero_row
            fout.write(buf)
            if h_after is not None:
                h_after.update(buf)
        r += batch

    return (
        h_before.hexdigest() if h_before is not None else None,
        h_after.hexdigest() if h_after is not None else None,
    )


def extract_standalone_head_gguf(
    src_gguf: Path,
    out_gguf: Path,
    ban_ids: List[int],
    *,
    tensor_name: str = "output.weight",
    preset_label: str = "ja-strict",
    compute_hash: bool = True,
) -> Dict[str, object]:
    """Extract and patch ONLY `output.weight` into a compact standalone GGUF v3 file."""
    info = inspect_gguf_tensor(src_gguf, tensor_name=tensor_name)
    ne0 = int(info["ne0"])
    ne1 = int(info["ne1"])
    ttype = int(info["ttype"])
    row_bytes = int(info["row_bytes"])
    total_bytes = int(info["total_bytes"])
    abs_offset = int(info["abs_offset"])

    inherited_kvs = _read_raw_kv_entries(src_gguf)
    header = build_standalone_head_header(
        tensor_name=tensor_name,
        ne0=ne0,
        ne1=ne1,
        ttype=ttype,
        architecture=str(info["architecture"]),
        preset_label=preset_label,
        rows_zeroed=len(ban_ids),
        inherited_kvs=inherited_kvs,
    )

    out_gguf.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_gguf.with_suffix(out_gguf.suffix + ".part")
    ban_set = set(ban_ids)

    try:
        with open(src_gguf, "rb") as fin, open(tmp_path, "wb") as fout:
            fout.write(header)
            fin.seek(abs_offset)
            sha_before, sha_after = _stream_patch_tensor(
                fin, fout, ne1=ne1, row_bytes=row_bytes, ban_set=ban_set, compute_hash=compute_hash
            )
        expected_size = len(header) + total_bytes
        actual_size = tmp_path.stat().st_size
        if actual_size != expected_size:
            raise IOError(f"Output size mismatch: expected {expected_size}, got {actual_size}")
        tmp_path.replace(out_gguf)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise

    file_sha256 = None
    if compute_hash:
        hf = hashlib.sha256()
        with open(out_gguf, "rb") as f:
            while True:
                b = f.read(STREAM_CHUNK_BYTES)
                if not b:
                    break
                hf.update(b)
        file_sha256 = hf.hexdigest()

    return {
        "mode": "extract-head-gguf",
        "tensor_name": tensor_name,
        "quant_type": info["type_name"],
        "dims": [ne0, ne1],
        "row_bytes": row_bytes,
        "rows_total": ne1,
        "rows_zeroed": len(ban_ids),
        "rows_untouched": ne1 - len(ban_ids),
        "header_bytes": len(header),
        "tensor_bytes": total_bytes,
        "output_bytes": expected_size,
        "output_path": str(out_gguf),
        "tensor_sha256_before": sha_before,
        "tensor_sha256_after": sha_after,
        "file_sha256": file_sha256,
    }


def patch_full_gguf(
    src_gguf: Path,
    out_gguf: Path,
    ban_ids: List[int],
    *,
    tensor_name: str = "output.weight",
    compute_hash: bool = True,
) -> Dict[str, object]:
    """Stream-copy a full GGUF while zeroing ONLY the banned rows of `output.weight`."""
    if src_gguf.resolve() == out_gguf.resolve():
        raise ValueError("--out must be different from --gguf (use --in-place --yes-in-place to edit in place)")

    info = inspect_gguf_tensor(src_gguf, tensor_name=tensor_name)
    ne0 = int(info["ne0"])
    ne1 = int(info["ne1"])
    row_bytes = int(info["row_bytes"])
    total_bytes = int(info["total_bytes"])
    abs_offset = int(info["abs_offset"])
    file_size = int(info["file_size"])

    out_gguf.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_gguf.with_suffix(out_gguf.suffix + ".part")
    ban_set = set(ban_ids)

    def _copy_exact(fin, fout, n_bytes: int) -> None:
        rem = n_bytes
        while rem > 0:
            chunk = fin.read(min(rem, STREAM_CHUNK_BYTES))
            if not chunk:
                raise EOFError(f"Unexpected EOF while copying {n_bytes} bytes ({rem} remaining)")
            fout.write(chunk)
            rem -= len(chunk)

    try:
        with open(src_gguf, "rb") as fin, open(tmp_path, "wb") as fout:
            # 1. Verbatim bytes before output.weight
            _copy_exact(fin, fout, abs_offset)
            # 2. Patched output.weight rows
            sha_before, sha_after = _stream_patch_tensor(
                fin, fout, ne1=ne1, row_bytes=row_bytes, ban_set=ban_set, compute_hash=compute_hash
            )
            # 3. Verbatim bytes after output.weight
            tail_bytes = file_size - (abs_offset + total_bytes)
            _copy_exact(fin, fout, tail_bytes)

        actual_size = tmp_path.stat().st_size
        if actual_size != file_size:
            raise IOError(f"Patched GGUF size mismatch: expected {file_size}, got {actual_size}")
        tmp_path.replace(out_gguf)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise

    return {
        "mode": "patch-full-gguf",
        "tensor_name": tensor_name,
        "quant_type": info["type_name"],
        "dims": [ne0, ne1],
        "row_bytes": row_bytes,
        "rows_total": ne1,
        "rows_zeroed": len(ban_ids),
        "rows_untouched": ne1 - len(ban_ids),
        "tensor_bytes": total_bytes,
        "output_bytes": file_size,
        "output_path": str(out_gguf),
        "tensor_sha256_before": sha_before,
        "tensor_sha256_after": sha_after,
    }


def patch_gguf_in_place(
    gguf_path: Path,
    ban_ids: List[int],
    *,
    tensor_name: str = "output.weight",
    compute_hash: bool = True,
) -> Dict[str, object]:
    """Patch banned rows of `output.weight` directly in-place inside `gguf_path`."""
    info = inspect_gguf_tensor(gguf_path, tensor_name=tensor_name)
    ne0 = int(info["ne0"])
    ne1 = int(info["ne1"])
    row_bytes = int(info["row_bytes"])
    total_bytes = int(info["total_bytes"])
    abs_offset = int(info["abs_offset"])
    zero_row = b"\x00" * row_bytes

    def _hash_tensor(f) -> str:
        f.seek(abs_offset)
        h = hashlib.sha256()
        rem = total_bytes
        while rem > 0:
            c = f.read(min(rem, STREAM_CHUNK_BYTES))
            if not c:
                raise EOFError("Unexpected EOF hashing tensor")
            h.update(c)
            rem -= len(c)
        return h.hexdigest()

    with open(gguf_path, "r+b") as f:
        sha_before = _hash_tensor(f) if compute_hash else None
        for tid in ban_ids:
            f.seek(abs_offset + tid * row_bytes)
            f.write(zero_row)
        f.flush()
        os.fsync(f.fileno())
        sha_after = _hash_tensor(f) if compute_hash else None

    return {
        "mode": "in-place",
        "tensor_name": tensor_name,
        "quant_type": info["type_name"],
        "dims": [ne0, ne1],
        "row_bytes": row_bytes,
        "rows_total": ne1,
        "rows_zeroed": len(ban_ids),
        "rows_untouched": ne1 - len(ban_ids),
        "tensor_bytes": total_bytes,
        "output_path": str(gguf_path),
        "tensor_sha256_before": sha_before,
        "tensor_sha256_after": sha_after,
    }


def verify_patched_gguf(
    gguf_path: Path,
    ban_ids: List[int],
    *,
    tensor_name: str = "output.weight",
) -> Dict[str, object]:
    """Verify every banned row is strictly `0x00` and count non-zero unbanned rows."""
    info = inspect_gguf_tensor(gguf_path, tensor_name=tensor_name)
    ne0 = int(info["ne0"])
    ne1 = int(info["ne1"])
    row_bytes = int(info["row_bytes"])
    abs_offset = int(info["abs_offset"])
    ban_set = set(ban_ids)
    zero_row = b"\x00" * row_bytes

    banned_zero = 0
    banned_nonzero = 0
    unbanned_zero = 0
    unbanned_nonzero = 0
    first_bad_ids: List[int] = []

    h = hashlib.sha256()
    rows_per_chunk = max(1, (8 * 1024 * 1024) // row_bytes)
    with open(gguf_path, "rb") as f:
        f.seek(abs_offset)
        r = 0
        while r < ne1:
            batch = min(rows_per_chunk, ne1 - r)
            raw = _read_exact(f, batch * row_bytes)
            h.update(raw)
            mv = memoryview(raw)
            for i in range(batch):
                tid = r + i
                row_slice = mv[i * row_bytes : (i + 1) * row_bytes]
                is_zero = row_slice == zero_row
                if tid in ban_set:
                    if is_zero:
                        banned_zero += 1
                    else:
                        banned_nonzero += 1
                        if len(first_bad_ids) < 10:
                            first_bad_ids.append(tid)
                else:
                    if is_zero:
                        unbanned_zero += 1
                    else:
                        unbanned_nonzero += 1
            r += batch

    ok = banned_nonzero == 0 and banned_zero == len(ban_set) and unbanned_nonzero > 0
    return {
        "mode": "verify-only",
        "ok": ok,
        "tensor_name": tensor_name,
        "quant_type": info["type_name"],
        "dims": [ne0, ne1],
        "rows_total": ne1,
        "expected_banned": len(ban_set),
        "banned_rows_zero": banned_zero,
        "banned_rows_nonzero": banned_nonzero,
        "unbanned_rows_nonzero": unbanned_nonzero,
        "unbanned_rows_zero": unbanned_zero,
        "first_bad_banned_ids": first_bad_ids,
        "tensor_sha256": h.hexdigest(),
    }


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(
        description="Zero banned foreign/Chinese vocabulary rows in Qwen4 output.weight (GGUF)."
    )
    ap.add_argument("--gguf", required=True, type=Path, help="Input GGUF file containing output.weight")
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument(
        "--extract-head-gguf",
        type=Path,
        help="Write a compact standalone 1-tensor GGUF with patched output.weight (for Strata --native-head-gguf)",
    )
    mode.add_argument(
        "--out",
        type=Path,
        help="Write a full patched copy of --gguf (for llama.cpp / Ollama / LM Studio / Strata)",
    )
    mode.add_argument(
        "--in-place",
        action="store_true",
        help="Patch --gguf directly in-place (requires --yes-in-place)",
    )
    mode.add_argument(
        "--verify-only",
        action="store_true",
        help="Verify that all banned rows of output.weight in --gguf are strictly zero",
    )
    ap.add_argument(
        "--yes-in-place",
        action="store_true",
        help="Safety confirmation required when using --in-place",
    )
    ap.add_argument(
        "--preset",
        choices=("ja-strict", "ja-zh-only", "ja-scripts-only", "ja-strict-plus-extra"),
        default="ja-strict",
        help="Hard-ban preset: ja-strict (default, 50,822 tokens on Qwen4), ja-zh-only (Chinese-only, keeps Hangul & Cyrillic), ja-scripts-only, or ja-strict-plus-extra",
    )
    ap.add_argument("--keep-cyrillic", action="store_true", help="Do not zero Cyrillic tokens (Russian/Ukrainian/etc.)")
    ap.add_argument("--keep-hangul", action="store_true", help="Do not zero Hangul tokens (Korean)")
    ap.add_argument(
        "--vocab-source",
        type=Path,
        default=None,
        help="Optional vocab.json / tokenizer.json / GGUF if --gguf omits tokenizer.ggml.tokens",
    )
    ap.add_argument(
        "--ban-file",
        type=Path,
        default=None,
        help="Optional pre-generated logit_bias.json, logit_bias_pairs.json, or ban_ids.txt (hard bans only)",
    )
    ap.add_argument("--extra-zh-phrases", type=Path, default=None, help="Optional extra UTF-8 exact-token ban file")
    ap.add_argument("--protect-jis2004", action="store_true", help="Protect JIS X 0213 Level 3-4 kanji")
    ap.add_argument("--special-start", type=int, default=None, help="Override first special token ID to protect")
    ap.add_argument("--tensor-name", default="output.weight", help="Target LM head tensor name (default: output.weight)")
    ap.add_argument("--no-hash", action="store_true", help="Skip SHA-256 computation for maximum speed")
    args = ap.parse_args(argv)

    if args.in_place and not args.yes_in_place:
        ap.error("--in-place modifies the source GGUF directly; pass --yes-in-place to confirm.")

    info = inspect_gguf_tensor(args.gguf, tensor_name=args.tensor_name)
    n_vocab = int(info["ne1"])

    ban_ids, ban_meta = resolve_ban_ids(
        args.gguf,
        n_vocab,
        preset=args.preset,
        vocab_source=args.vocab_source,
        ban_file=args.ban_file,
        special_start=args.special_start,
        extra_zh_phrases=args.extra_zh_phrases,
        protect_jis2004=args.protect_jis2004,
        keep_cyrillic=args.keep_cyrillic,
        keep_hangul=args.keep_hangul,
    )

    preset_label = args.preset if args.ban_file is None else args.ban_file.stem
    compute_hash = not args.no_hash

    if args.extract_head_gguf is not None:
        result = extract_standalone_head_gguf(
            args.gguf,
            args.extract_head_gguf,
            ban_ids,
            tensor_name=args.tensor_name,
            preset_label=preset_label,
            compute_hash=compute_hash,
        )
    elif args.out is not None:
        result = patch_full_gguf(
            args.gguf,
            args.out,
            ban_ids,
            tensor_name=args.tensor_name,
            compute_hash=compute_hash,
        )
    elif args.in_place:
        result = patch_gguf_in_place(
            args.gguf,
            ban_ids,
            tensor_name=args.tensor_name,
            compute_hash=compute_hash,
        )
    else:
        result = verify_patched_gguf(
            args.gguf,
            ban_ids,
            tensor_name=args.tensor_name,
        )

    payload = {"ok": result.get("ok", True), "ban_resolution": ban_meta, "result": result}
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    return 0 if payload["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
