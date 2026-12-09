#!/usr/bin/env python3
"""Zero-overhead Japanese LM head (`output.weight`) row-zeroing tool for Qwen4-35B-A3B GGUFs.

Zero external dependencies (Python standard library only).

Strictly zeroes (`0x00` bytes -> exact weight 0.0 -> exact logit 0.0) ONLY the banned
vocabulary rows of `output.weight`, leaving every other row and tensor bit-identical.

Why exact zeroing (`w_i = 0`) instead of tiny perturbation (`1e-6`)?
  - Exact `w_i = 0` guarantees dot product `z_i = w_i . h == 0.0` for EVERY finite hidden state `h`
    (never sign-flips positive even when `h` has negative entries).
  - Across 24 measured full-vocabulary float32 prefill dumps on Qwen4-35B-A3B (`UD-Q4_K_XL`),
    we observed `min(z_(20)) = +7.33` and `min(z_(64)) = +5.85 > 0.0`; under Qwen4 official
    Thinking sampling (`temperature=1.0, top_p=0.95, top_k=20`), zeroed rows at `logit = 0.0`
    fell outside `top_k <= 64` with `0 / 5,994` Top-64 intrusions and zero runtime logit-bias overhead.
  - IMPORTANT: Zeroing sets `z_i = 0.0` (not `-inf`). Always keep `top_k <= 64` (official
    `top_k=20` recommended) or `min_p >= 0.01` enabled; if all unbanned logits were negative or
    both `top_k=0` and `min_p=0` are disabled, zeroed rows can receive non-zero softmax probability.
    For strict unconditional hard masks on arbitrary unknown inputs, use runtime `logit_bias = -inf`
    or grammar masking.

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
import math
import os
import re
import struct
import sys
import tempfile
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Set, Tuple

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
# to exact `0.0` for every element in the block:
#   - Floating/legacy/K-quant/IQ4 types: scale d == 0.0 (and/or min == 0.0) -> exact 0.0
#   - MXFP4 (type 39, newer ggml/llama.cpp): E8M0 scale byte 0x00 represents 2^-127 (finite),
#     multiplied by FP4 E2M1 code 0 (= 0.0) -> exact 0.0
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

# Known GGML type byte-size table (from ggml.h) used for fail-closed tensor span / overlap verification
# even when sibling tensors use types outside GGML_ZERO_SAFE_TYPES (e.g. I32, IQ2_XXS, Q8_1, TQ1_0).
# Any unknown type ID preceding the target tensor is rejected fail-closed.
GGML_ALL_TYPE_SIZES: Dict[int, Tuple[str, int, int]] = {
    **GGML_ZERO_SAFE_TYPES,
    9: ("Q8_1", 32, 36),
    16: ("IQ2_XXS", 256, 66),
    17: ("IQ2_XS", 256, 74),
    18: ("IQ3_XXS", 256, 98),
    19: ("IQ1_S", 256, 50),
    21: ("IQ3_S", 256, 110),
    22: ("IQ2_S", 256, 82),
    24: ("I8", 1, 1),
    25: ("I16", 1, 2),
    26: ("I32", 1, 4),
    27: ("I64", 1, 8),
    28: ("F64", 1, 8),
    29: ("IQ1_M", 256, 56),
    34: ("TQ1_0", 256, 54),
    35: ("TQ2_0", 256, 66),
}

MAX_VOCAB_PADDING_GAP = 1024
MAX_KV_ARRAY_DEPTH = 16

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


def _read_str(f, file_size: Optional[int] = None) -> str:
    n = _read_u64(f)
    if file_size is not None and f.tell() + n > file_size:
        raise EOFError(f"GGUF string length {n} extends past EOF ({f.tell() + n} > {file_size})")
    return _read_exact(f, n).decode("utf-8", errors="replace")


def _paths_collide(a: Path, b: Path) -> bool:
    if a.resolve() == b.resolve():
        return True
    if a.exists() and b.exists():
        try:
            return os.path.samefile(a, b)
        except OSError:
            return False
    return False


def _assert_distinct_paths(
    inputs: Iterable[Optional[Path]],
    outputs: Iterable[Optional[Path]],
) -> None:
    """Refuse to overwrite any input file or collide two outputs with each other."""
    ins = [p for p in inputs if p is not None]
    outs = [p for p in outputs if p is not None]
    for out_p in outs:
        for in_p in ins:
            if _paths_collide(in_p, out_p):
                raise ValueError(
                    f"Output path collides with input path: {out_p} == {in_p} "
                    f"(use --in-place --yes-in-place for intentional in-place patching)"
                )
    for idx, p1 in enumerate(outs):
        for p2 in outs[idx + 1 :]:
            if _paths_collide(p1, p2):
                raise ValueError(f"Two output paths collide with each other: {p1} == {p2}")


def _make_temp_path(dst: Path) -> Path:
    dst.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{dst.name}.", suffix=".tmp", dir=str(dst.parent))
    os.close(fd)
    return Path(tmp_name)


def _validate_row_ids(ids: Iterable[int], ne1: int, *, label: str = "ban_ids") -> List[int]:
    validated: Set[int] = set()
    for tid in ids:
        if type(tid) is not int or tid < 0 or tid >= ne1:
            raise ValueError(f"Invalid row ID in {label}: {tid!r} (must be int in [0, {ne1}))")
        validated.add(tid)
    return sorted(validated)


def _skip_kv_val(f, vtype: int, file_size: Optional[int] = None, _depth: int = 0) -> None:
    if _depth > MAX_KV_ARRAY_DEPTH:
        raise ValueError(f"GGUF metadata array nesting depth exceeds limit ({MAX_KV_ARRAY_DEPTH})")
    if vtype == GGUF_TYPE_STRING:
        n = _read_u64(f)
        if file_size is not None and f.tell() + n > file_size:
            raise EOFError(f"GGUF metadata string extends past EOF ({f.tell() + n} > {file_size})")
        f.seek(n, os.SEEK_CUR)
    elif vtype == 9:  # ARRAY
        et, cnt = struct.unpack("<IQ", _read_exact(f, 12))
        if et in GGUF_SCALAR_SIZES:
            step = cnt * GGUF_SCALAR_SIZES[et]
            if file_size is not None and f.tell() + step > file_size:
                raise EOFError(f"GGUF metadata array extends past EOF ({f.tell() + step} > {file_size})")
            f.seek(step, os.SEEK_CUR)
        else:
            if file_size is not None and cnt > file_size:
                raise EOFError(f"GGUF metadata array count {cnt} exceeds file_size {file_size}")
            for _ in range(cnt):
                _skip_kv_val(f, et, file_size=file_size, _depth=_depth + 1)
    elif vtype in GGUF_SCALAR_SIZES:
        step = GGUF_SCALAR_SIZES[vtype]
        if file_size is not None and f.tell() + step > file_size:
            raise EOFError(f"GGUF metadata scalar extends past EOF ({f.tell() + step} > {file_size})")
        f.seek(step, os.SEEK_CUR)
    else:
        raise ValueError(f"Unsupported GGUF metadata value type: {vtype}")
    if file_size is not None and f.tell() > file_size:
        raise EOFError(f"GGUF metadata extends past EOF ({f.tell()} > {file_size})")


def inspect_gguf_tensor(gguf_path: Path, tensor_name: str = "output.weight") -> Dict[str, object]:
    """Locate `tensor_name` and key metadata inside a little-endian GGUF v2/v3 file without loading weights."""
    file_size = gguf_path.stat().st_size
    with open(gguf_path, "rb") as f:
        magic = _read_exact(f, 4)
        if magic != GGUF_MAGIC:
            raise ValueError(f"Not a valid GGUF file (magic={magic!r}): {gguf_path}")
        version, n_tensors, n_kv = struct.unpack("<IQQ", _read_exact(f, 20))
        if version not in (2, 3):
            raise ValueError(f"Unsupported GGUF version {version} in {gguf_path} (only little-endian v2/v3 supported)")

        alignment = GGUF_DEFAULT_ALIGNMENT
        architecture: Optional[str] = None
        has_tokenizer_tokens = False
        split_count: Optional[int] = None
        split_no: Optional[int] = None

        for _ in range(n_kv):
            key = _read_str(f)
            vtype = _read_u32(f)
            if key == "general.alignment":
                if vtype != GGUF_TYPE_UINT32:
                    raise ValueError(f"Invalid type {vtype} for general.alignment (expected UINT32)")
                alignment = _read_u32(f)
                if alignment == 0 or (alignment & (alignment - 1)) != 0:
                    raise ValueError(f"Invalid general.alignment={alignment} (must be positive power of 2)")
            elif key == "general.architecture" and vtype == GGUF_TYPE_STRING:
                architecture = _read_str(f)
            elif key in ("split.count", "split.no") and vtype in (2, 3, 4, 5):
                fmt = {2: "<H", 3: "<h", 4: "<I", 5: "<i"}[vtype]
                val = int(struct.unpack(fmt, _read_exact(f, struct.calcsize(fmt)))[0])
                if key == "split.count":
                    split_count = val
                else:
                    split_no = val
            else:
                if key == "tokenizer.ggml.tokens":
                    has_tokenizer_tokens = True
                _skip_kv_val(f, vtype, file_size=file_size)

        found = None
        seen_names: Set[str] = set()
        tensor_records: List[Tuple[str, Tuple[int, ...], int, int]] = []
        for _ in range(n_tensors):
            name = _read_str(f)
            if name in seen_names:
                raise ValueError(f"Duplicate tensor name '{name}' in {gguf_path}")
            seen_names.add(name)
            ndims = _read_u32(f)
            if ndims == 0 or ndims > 4:
                raise ValueError(f"Invalid ndims={ndims} for tensor '{name}' in {gguf_path}")
            dims = struct.unpack(f"<{ndims}Q", _read_exact(f, 8 * ndims))
            if any(d == 0 for d in dims):
                raise ValueError(f"Zero dimension in tensor '{name}': {dims}")
            ttype, offset = struct.unpack("<IQ", _read_exact(f, 12))
            tensor_records.append((name, dims, ttype, offset))
            if name == tensor_name:
                found = (name, dims, ttype, offset)

        pos = f.tell()
        data_start = ((pos + alignment - 1) // alignment) * alignment
        if data_start > file_size:
            raise EOFError(f"GGUF data_start={data_start} exceeds file_size={file_size}")

    if found is None:
        hint_msg = ""
        if split_count is not None and split_count > 1:
            hint_msg = (
                f" (this is split shard {(split_no or 0) + 1} of {split_count}; "
                f"check sibling -0000X-of-{split_count:05d}.gguf shards for '{tensor_name}')"
            )
        raise KeyError(f"Tensor '{tensor_name}' not found in {gguf_path}{hint_msg}")

    name, dims, ttype, offset = found
    if offset % alignment != 0:
        raise ValueError(
            f"Tensor '{name}' offset={offset} is not aligned to general.alignment={alignment} in {gguf_path}"
        )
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

    # Fail-closed overlap verification against EVERY other tensor in the GGUF
    target_end = abs_offset + total_bytes
    for other_name, other_dims, other_ttype, other_off in tensor_records:
        if other_name == name:
            continue
        o_start = data_start + other_off
        if abs_offset <= o_start < target_end:
            raise ValueError(
                f"Tensor '{other_name}' offset {o_start} overlaps target '{name}' [{abs_offset}, {target_end})"
            )
        if o_start < abs_offset:
            if other_ttype not in GGML_ALL_TYPE_SIZES:
                raise ValueError(
                    f"Cannot verify non-overlap of preceding tensor '{other_name}' with unknown GGML type id={other_ttype}"
                )
            o_tname, o_bs, o_ts = GGML_ALL_TYPE_SIZES[other_ttype]
            if other_dims[0] % o_bs != 0:
                raise ValueError(
                    f"Preceding tensor '{other_name}' ne0={other_dims[0]} not divisible by {o_tname} block_size={o_bs}"
                )
            o_rows = 1
            for d in other_dims[1:]:
                o_rows *= int(d)
            o_bytes = (int(other_dims[0]) // o_bs) * o_ts * o_rows
            o_end = o_start + o_bytes
            if o_end > file_size:
                raise ValueError(f"Tensor '{other_name}' extends past EOF ({o_end} > {file_size})")
            if o_end > abs_offset:
                raise ValueError(
                    f"Tensor '{other_name}' [{o_start}, {o_end}) overlaps target '{name}' [{abs_offset}, {target_end})"
                )

    return {
        "gguf_version": version,
        "alignment": alignment,
        "architecture": architecture or "qwen4",
        "has_architecture": architecture is not None,
        "has_tokenizer_tokens": has_tokenizer_tokens,
        "split_count": split_count,
        "split_no": split_no,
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


def load_hard_ban_ids_from_file(ban_file: Path, *, n_vocab: Optional[int] = None) -> Tuple[List[int], int]:
    """Load hard-ban token IDs from logit_bias.json, logit_bias_pairs.json, or ban_ids.txt.

    - For pair-list JSON (`[[id, false|float], ...]`), `false` marks a hard ban and numeric values
      are treated as soft biases (matching `generate_ban_list.py` output semantics).
    - For dict JSON (`{"id": float}`), values `<= -50.0` are treated as hard bans and `> -50.0` as soft.
    - When `n_vocab` is provided, ALL token IDs (both hard and soft) are bounds-checked in `[0, n_vocab)`.

    Returns (sorted_hard_ban_ids, ignored_soft_bias_count).
    """
    text = ban_file.read_text(encoding="utf-8-sig").strip()
    ignored_soft = 0
    ids: Set[int] = set()

    def _check_tid(tid: int) -> int:
        if n_vocab is not None and (tid < 0 or tid >= n_vocab):
            raise ValueError(f"Out-of-bounds token ID {tid} in {ban_file} for ne1={n_vocab}")
        return tid

    if ban_file.suffix.lower() == ".json" or text.startswith(("{", "[")):
        data = json.loads(text)
        if isinstance(data, dict):
            for k, v in data.items():
                if isinstance(v, bool) or not isinstance(v, (int, float)):
                    raise ValueError(f"Unsupported bias value for key {k!r}: {v!r}")
                fv = float(v)
                if not math.isfinite(fv):
                    raise ValueError(f"Non-finite bias value for key {k!r}: {v!r}")
                tid = _check_tid(int(k))
                if fv <= -50.0:
                    ids.add(tid)
                else:
                    ignored_soft += 1
        elif isinstance(data, list):
            for item in data:
                if isinstance(item, (list, tuple)) and len(item) == 2:
                    raw_tid, val = item[0], item[1]
                    if isinstance(raw_tid, bool) or not isinstance(raw_tid, int):
                        raise ValueError(f"Token ID must be an int (not bool): {raw_tid!r}")
                    tid = _check_tid(raw_tid)
                    if val is False:
                        ids.add(tid)
                    elif isinstance(val, (int, float)) and not isinstance(val, bool):
                        fv = float(val)
                        if not math.isfinite(fv):
                            raise ValueError(f"Non-finite bias value for tid {raw_tid}: {val!r}")
                        ignored_soft += 1
                    else:
                        raise ValueError(f"Unsupported bias value in pair {item!r}")
                elif isinstance(item, int) and not isinstance(item, bool):
                    ids.add(_check_tid(item))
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
            ids.add(_check_tid(int(s)))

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
    keep_vietnamese: bool = False,
    keep_incomplete_utf8_prefixes: bool = False,
) -> Tuple[List[int], Dict[str, object]]:
    """Compute or load the exact sorted list of token IDs to zero in `output.weight`."""
    default_special = 248044 if n_vocab == 248320 else n_vocab
    meta: Dict[str, object] = {}

    explicit_special: Set[int] = set()
    gguf_info = inspect_gguf_tensor(gguf_path)
    has_embedded_tok = bool(gguf_info.get("has_tokenizer_tokens"))
    if ban_file is not None:
        raw_ids, ignored_soft = load_hard_ban_ids_from_file(ban_file, n_vocab=n_vocab)
        if not raw_ids:
            raise ValueError(f"ban_file {ban_file} produced 0 hard-ban token IDs")
        # Always collect explicit special IDs from --vocab-source and/or embedded GGUF tokenizer
        # so leading/middle special tokens are protected even when using --ban-file!
        hint_from_tok: Optional[int] = None
        vs_entries: Optional[List[Tuple[int, str, object]]] = None
        if vocab_source is not None:
            vs_entries, hint_from_tok, vs_specials = gbl.load_vocab_with_specials(vocab_source)
            explicit_special.update(vs_specials)
        if has_embedded_tok:
            g_entries, g_hint, g_specials = gbl.load_vocab_with_specials(gguf_path)
            explicit_special.update(g_specials)
            if hint_from_tok is None:
                hint_from_tok = g_hint
            if (
                vs_entries is not None
                and vocab_source is not None
                and not _paths_collide(gbl.resolve_vocab_source_path(vocab_source), gguf_path)
            ):
                check_limit = special_start if special_start is not None else (hint_from_tok if hint_from_tok is not None else default_special)
                u2b = gbl.unicode_to_bytes_map()
                g_map = {tid: (tok, mode) for tid, tok, mode in g_entries}
                for tid, tok, mode in vs_entries:
                    if tid >= check_limit or tid in explicit_special or tid not in g_map:
                        continue
                    t1, _ = gbl.decode_token_text(tok, mode, u2b)
                    t2, _ = gbl.decode_token_text(g_map[tid][0], g_map[tid][1], u2b)
                    b1 = gbl.decode_token_raw_bytes(tok, mode, u2b)
                    b2 = gbl.decode_token_raw_bytes(g_map[tid][0], g_map[tid][1], u2b)
                    if t1 != t2 or b1 != b2:
                        raise ValueError(
                            f"External --vocab-source {vocab_source} disagrees with tokenizer embedded in {gguf_path} "
                            f"at token ID {tid}: {t1!r}/{b1!r} != {t2!r}/{b2!r}"
                        )
        eff_special = (
            special_start
            if special_start is not None
            else (hint_from_tok if hint_from_tok is not None else default_special)
        )
        meta["source"] = "ban_file"
        meta["ban_file"] = str(ban_file)
        meta["ignored_soft_bias_count"] = ignored_soft
    else:
        vsrc = vocab_source if vocab_source is not None else gguf_path
        try:
            entries, hint, explicit_special = gbl.load_vocab_with_specials(vsrc)
        except ValueError as exc:
            raise ValueError(
                f"{exc}. If this GGUF shard does not embed tokenizer metadata, pass "
                f"--vocab-source <vocab.json|tokenizer.json|full.gguf> or --ban-file <logit_bias.json>."
            ) from exc
        eff_special = special_start if special_start is not None else hint
        max_tid = max((tid for tid, _, _ in entries), default=-1)
        if not entries or len(entries) > n_vocab or max_tid >= n_vocab or len(entries) < eff_special:
            raise ValueError(
                f"Vocabulary size mismatch: vocab_source has {len(entries)} tokens "
                f"(max_id={max_tid}, special_start={eff_special}), incompatible with output.weight ne1={n_vocab}."
            )
        if (n_vocab - len(entries)) > MAX_VOCAB_PADDING_GAP:
            raise ValueError(
                f"Vocabulary size gap too large: vocab_source has {len(entries)} tokens vs output.weight ne1={n_vocab} "
                f"(gap={n_vocab - len(entries)} > {MAX_VOCAB_PADDING_GAP}); check that --vocab-source matches the model."
            )
        # If an external --vocab-source is passed alongside a GGUF that already embeds tokenizer.ggml.tokens,
        # cross-check EVERY overlapping normal token ID (fail on first mismatch, and also inherit GGUF special IDs).
        if vocab_source is not None and has_embedded_tok and not _paths_collide(
            gbl.resolve_vocab_source_path(vocab_source), gguf_path
        ):
            gguf_entries, gguf_specials = gbl._read_gguf_tokens_and_specials(gguf_path)
            explicit_special.update(gguf_specials)
            u2b = gbl.unicode_to_bytes_map()
            g_map = {tid: (tok, mode) for tid, tok, mode in gguf_entries}
            for tid, tok, mode in entries:
                if tid >= eff_special or tid in explicit_special or tid not in g_map:
                    continue
                t1, _ = gbl.decode_token_text(tok, mode, u2b)
                t2, _ = gbl.decode_token_text(g_map[tid][0], g_map[tid][1], u2b)
                b1 = gbl.decode_token_raw_bytes(tok, mode, u2b)
                b2 = gbl.decode_token_raw_bytes(g_map[tid][0], g_map[tid][1], u2b)
                if t1 != t2 or b1 != b2:
                    raise ValueError(
                        f"External --vocab-source {vocab_source} disagrees with tokenizer embedded in {gguf_path} "
                        f"at token ID {tid}: {t1!r}/{b1!r} != {t2!r}/{b2!r}"
                    )
        # Note: Hugging Face vocab.json / tokenizer.json often contain only base BPE + added tokens
        # (e.g. 248,044..248,077) while output.weight is padded to ne1=248,320; trailing rows >= eff_special
        # are always protected special/PAD rows and never zeroed.
        cats = gbl.resolve_ban_categories(
            preset,
            keep_cyrillic=keep_cyrillic,
            keep_hangul=keep_hangul,
            keep_vietnamese=keep_vietnamese,
        )
        zh_phrases: Set[str] = set()
        if "zh_exact_phrases" in cats:
            zh_phrases.update(gbl.STRICT_SAFE_ZH_EXACT_TOKENS)
        if extra_zh_phrases is not None:
            cats.add("zh_exact_phrases")
            for line in extra_zh_phrases.read_text(encoding="utf-8-sig").splitlines():
                s = line.strip()
                if s and not s.startswith("#"):
                    zh_phrases.add(s)

        plan = gbl.build_ban_plan(
            entries,
            special_start=eff_special,
            special_ids=explicit_special,
            categories=cats,
            zh_exact_phrases=zh_phrases,
            include_jis2004=protect_jis2004,
            soft_en_prose=False,
            protect_tech_code=False,
            ban_incomplete_utf8_prefixes=not keep_incomplete_utf8_prefixes,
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
        elif tid >= eff_special or tid in explicit_special:
            skipped_special += 1
        else:
            filtered.append(tid)

    if ban_file is not None and not filtered:
        raise ValueError(f"ban_file {ban_file} produced 0 effective non-special hard-ban token IDs")

    meta["special_start"] = eff_special
    meta["explicit_special_count"] = len(explicit_special)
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


def read_gguf_kit_metadata(src_gguf: Path) -> Dict[str, object]:
    """Return any existing `qwen4_ja_kit.*` KV keys present in `src_gguf` (fail-closed on invalid GGUF)."""
    found: Dict[str, object] = {}
    file_size = src_gguf.stat().st_size
    with open(src_gguf, "rb") as f:
        magic = _read_exact(f, 4)
        if magic != GGUF_MAGIC:
            raise ValueError(f"Not a valid GGUF file: {src_gguf}")
        ver, _n_tensors, n_kv = struct.unpack("<IQQ", _read_exact(f, 20))
        if ver not in (2, 3):
            raise ValueError(f"Unsupported GGUF version {ver} in {src_gguf} (expected 2 or 3)")
        for _ in range(n_kv):
            key = _read_str(f, file_size=file_size)
            vtype = struct.unpack("<I", _read_exact(f, 4))[0]
            if key.startswith("qwen4_ja_kit."):
                if vtype == GGUF_TYPE_STRING:
                    found[key] = _read_str(f, file_size=file_size)
                elif vtype == GGUF_TYPE_UINT32:
                    found[key] = struct.unpack("<I", _read_exact(f, 4))[0]
                elif vtype == 6:  # FLOAT32
                    found[key] = struct.unpack("<f", _read_exact(f, 4))[0]
                else:
                    _skip_kv_val(f, vtype, file_size=file_size)
                    found[key] = True
            else:
                _skip_kv_val(f, vtype, file_size=file_size)
    return found


def rebuild_gguf_header_with_extra_kvs(
    src_gguf: Path,
    extra_kvs: List[bytes],
    *,
    strip_prefixes: Tuple[str, ...] = ("qwen4_ja_kit.",),
) -> Tuple[bytes, int]:
    """Rebuild the GGUF header of `src_gguf`, stripping any KV keys matching `strip_prefixes`,
    appending `extra_kvs`, preserving the tensor info directory verbatim, and re-padding to
    the file's `general.alignment`.

    Because all GGUF tensor offsets are relative to `data_start`, copying `[old_data_start:]`
    after the returned header keeps every non-patched tensor 100% bit-identical.
    Returns `(new_header_bytes, old_data_start)`.
    """
    file_size = src_gguf.stat().st_size
    with open(src_gguf, "rb") as f:
        if _read_exact(f, 4) != GGUF_MAGIC:
            raise ValueError(f"Not a valid GGUF file: {src_gguf}")
        ver, n_tensors, n_kv = struct.unpack("<IQQ", _read_exact(f, 20))
        if ver not in (2, 3):
            raise ValueError(f"Unsupported GGUF version {ver} in {src_gguf} (expected 2 or 3)")

        alignment = GGUF_DEFAULT_ALIGNMENT
        kept_kvs: List[bytes] = []
        for _ in range(n_kv):
            start_pos = f.tell()
            key = _read_str(f, file_size=file_size)
            vtype = _read_u32(f)
            if key == "general.alignment" and vtype == GGUF_TYPE_UINT32:
                alignment = _read_u32(f)
                if alignment == 0 or (alignment & (alignment - 1)) != 0:
                    raise ValueError(f"Invalid general.alignment={alignment} in {src_gguf}")
            else:
                _skip_kv_val(f, vtype, file_size=file_size)
            end_pos = f.tell()
            if not any(key.startswith(p) for p in strip_prefixes):
                f.seek(start_pos)
                kept_kvs.append(_read_exact(f, end_pos - start_pos))

        tinfo_start = f.tell()
        seen_names: Set[str] = set()
        for _ in range(n_tensors):
            tname = _read_str(f, file_size=file_size)
            if tname in seen_names:
                raise ValueError(f"Duplicate tensor name {tname!r} in {src_gguf}")
            seen_names.add(tname)
            ndims = _read_u32(f)
            if ndims == 0 or ndims > 4:
                raise ValueError(f"Invalid ndims={ndims} in {src_gguf}")
            _read_exact(f, 8 * ndims + 12)
        tinfo_end = f.tell()
        f.seek(tinfo_start)
        tinfo_raw = _read_exact(f, tinfo_end - tinfo_start)
        old_data_start = ((tinfo_end + alignment - 1) // alignment) * alignment
        if old_data_start > file_size:
            raise EOFError(f"GGUF old_data_start={old_data_start} exceeds file_size={file_size}")

    all_kvs = kept_kvs + list(extra_kvs)
    hdr = bytearray()
    hdr += GGUF_MAGIC
    hdr += struct.pack("<IQQ", ver, n_tensors, len(all_kvs))
    for kv in all_kvs:
        hdr += kv
    hdr += tinfo_raw
    pad = (alignment - (len(hdr) % alignment)) % alignment
    hdr += b"\x00" * pad
    return bytes(hdr), old_data_start


def _read_raw_kv_entries(
    src_gguf: Path,
    *,
    skip_prefixes: Tuple[str, ...] = ("tokenizer.", "split.", "qwen4_ja_kit."),
    skip_keys: Tuple[str, ...] = (
        "general.alignment",
    ),
) -> List[bytes]:
    """Copy non-tokenizer, non-split raw KV entries verbatim from `src_gguf` so Strata engine checks
    (e.g. `qwen4exp.block_count`, `general.architecture`) succeed on standalone head GGUFs."""
    kept: List[bytes] = []
    file_size = src_gguf.stat().st_size
    with open(src_gguf, "rb") as f:
        magic = _read_exact(f, 4)
        if magic != GGUF_MAGIC:
            raise ValueError(f"Not a valid GGUF file: {src_gguf}")
        ver, _n_tensors, n_kv = struct.unpack("<IQQ", _read_exact(f, 20))
        if ver not in (2, 3):
            raise ValueError(f"Unsupported GGUF version {ver}: {src_gguf}")
        for _ in range(n_kv):
            start = f.tell()
            key = _read_str(f)
            vtype = _read_u32(f)
            _skip_kv_val(f, vtype, file_size=file_size)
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
    extra_kvs: Optional[List[bytes]] = None,
    alignment: int = GGUF_DEFAULT_ALIGNMENT,
) -> bytes:
    """Build a valid GGUF v3 1-tensor header containing only `output.weight`."""
    if inherited_kvs:
        arch_key_prefix = _gguf_str("general.architecture")
        has_arch = any(kv.startswith(arch_key_prefix) for kv in inherited_kvs)
        kvs = list(inherited_kvs)
        if not has_arch:
            kvs.insert(0, _kv_str("general.architecture", architecture))
        kvs.extend([
            _kv_u32("general.alignment", alignment),
            _kv_str("qwen4_ja_kit.preset", preset_label),
            _kv_u32("qwen4_ja_kit.rows_zeroed", rows_zeroed),
        ])
    else:
        kvs = [
            _kv_str("general.architecture", architecture),
            _kv_str("general.name", f"Qwen4-35B-A3B {preset_label} zeroed output head"),
            _kv_u32("general.alignment", alignment),
            _kv_str("qwen4_ja_kit.preset", preset_label),
            _kv_u32("qwen4_ja_kit.rows_zeroed", rows_zeroed),
        ]
    if extra_kvs:
        kvs.extend(extra_kvs)
    head = b"GGUF" + struct.pack("<IQQ", 3, 1, len(kvs)) + b"".join(kvs)
    head += _gguf_str(tensor_name) + struct.pack("<I", 2) + struct.pack("<QQ", ne0, ne1)
    head += struct.pack("<I", ttype) + struct.pack("<Q", 0)
    pad = (-len(head)) % alignment
    head += b"\x00" * pad
    return head


_SPLIT_SHARD_RE = re.compile(r"^(.*)-([0-9]{5})-of-([0-9]{5})\.gguf$", re.IGNORECASE)


def _protect_split_siblings(
    src_gguf: Path,
    outputs: Iterable[Optional[Path]],
    info: Dict[str, object],
) -> None:
    """Protect every existing sibling shard of a split GGUF from being overwritten by any output."""
    split_count = info.get("split_count")
    if not isinstance(split_count, int) or split_count <= 1:
        return
    m_src = _SPLIT_SHARD_RE.match(src_gguf.name)
    if m_src is None:
        return
    src_prefix = m_src.group(1)
    siblings: List[Path] = []
    for idx in range(1, split_count + 1):
        sib = src_gguf.parent / f"{src_prefix}-{idx:05d}-of-{split_count:05d}.gguf"
        if sib.exists():
            siblings.append(sib)
    if siblings:
        _assert_distinct_paths(siblings, outputs)


def _validate_split_output_path(
    src_gguf: Path,
    out_gguf: Path,
    info: Dict[str, object],
    *,
    allow_nonsplit_name: bool = False,
) -> None:
    """Validate split-GGUF output filename and protect companion shards from accidental overwrite."""
    split_count = info.get("split_count")
    split_no = info.get("split_no")
    if not isinstance(split_count, int) or split_count <= 1:
        return
    expected_idx = (split_no + 1) if isinstance(split_no, int) and split_no >= 0 else None
    _protect_split_siblings(src_gguf, [out_gguf], info)
    if allow_nonsplit_name:
        return
    m_out = _SPLIT_SHARD_RE.match(out_gguf.name)
    if m_out is None:
        want_suffix = (
            f"-{expected_idx:05d}-of-{split_count:05d}.gguf"
            if expected_idx is not None
            else f"-00001-of-{split_count:05d}.gguf"
        )
        raise ValueError(
            f"Source {src_gguf.name} is a split GGUF shard (split.count={split_count}); "
            f"llama.cpp requires output filename to end in '{want_suffix}' (got '{out_gguf.name}'). "
            f"Use a matching shard filename in a separate directory (or pass --allow-nonsplit-name)."
        )
    out_idx = int(m_out.group(2))
    out_cnt = int(m_out.group(3))
    if out_cnt != split_count or (expected_idx is not None and out_idx != expected_idx):
        want_suffix = (
            f"-{expected_idx:05d}-of-{split_count:05d}.gguf"
            if expected_idx is not None
            else f"-XXXXX-of-{split_count:05d}.gguf"
        )
        raise ValueError(
            f"Split shard index/count mismatch in output filename '{out_gguf.name}': "
            f"source metadata has split.no={split_no}, split.count={split_count} (expected '{want_suffix}')."
        )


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
    force_repatch: bool = False,
) -> Dict[str, object]:
    """Extract and patch ONLY `output.weight` into a compact standalone GGUF v3 file."""
    _assert_distinct_paths([src_gguf], [out_gguf])
    if not force_repatch:
        existing_kit = read_gguf_kit_metadata(src_gguf)
        if existing_kit and ("qwen4_ja_kit.profile" in existing_kit or "qwen4_ja_kit.alpha_lower" in existing_kit):
            raise ValueError(
                f"Source GGUF {src_gguf} already contains conditional qwen4_ja_kit metadata ({sorted(existing_kit.keys())}); "
                "re-extracting would discard conditional provenance. Pass force_repatch=True / --force-repatch to override."
            )
    info = inspect_gguf_tensor(src_gguf, tensor_name=tensor_name)
    _protect_split_siblings(src_gguf, [out_gguf], info)
    ne0 = int(info["ne0"])
    ne1 = int(info["ne1"])
    ttype = int(info["ttype"])
    row_bytes = int(info["row_bytes"])
    total_bytes = int(info["total_bytes"])
    abs_offset = int(info["abs_offset"])
    clean_ban_ids = _validate_row_ids(ban_ids, ne1, label="ban_ids")

    inherited_kvs = _read_raw_kv_entries(src_gguf)
    header = build_standalone_head_header(
        tensor_name=tensor_name,
        ne0=ne0,
        ne1=ne1,
        ttype=ttype,
        architecture=str(info["architecture"]),
        preset_label=preset_label,
        rows_zeroed=len(clean_ban_ids),
        inherited_kvs=inherited_kvs,
    )

    tmp_path = _make_temp_path(out_gguf)
    ban_set = set(clean_ban_ids)

    try:
        with open(src_gguf, "rb") as fin, open(tmp_path, "wb") as fout:
            fout.write(header)
            fin.seek(abs_offset)
            sha_before, sha_after = _stream_patch_tensor(
                fin, fout, ne1=ne1, row_bytes=row_bytes, ban_set=ban_set, compute_hash=compute_hash
            )
            fout.flush()
            os.fsync(fout.fileno())
        expected_size = len(header) + total_bytes
        actual_size = tmp_path.stat().st_size
        if actual_size != expected_size:
            raise IOError(f"Output size mismatch: expected {expected_size}, got {actual_size}")
        os.replace(tmp_path, out_gguf)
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
        "rows_zeroed": len(clean_ban_ids),
        "rows_untouched": ne1 - len(clean_ban_ids),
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
    allow_nonsplit_name: bool = False,
) -> Dict[str, object]:
    """Stream-copy a full GGUF while zeroing ONLY the banned rows of `output.weight`."""
    _assert_distinct_paths([src_gguf], [out_gguf])

    info = inspect_gguf_tensor(src_gguf, tensor_name=tensor_name)
    _validate_split_output_path(src_gguf, out_gguf, info, allow_nonsplit_name=allow_nonsplit_name)
    ne0 = int(info["ne0"])
    ne1 = int(info["ne1"])
    row_bytes = int(info["row_bytes"])
    total_bytes = int(info["total_bytes"])
    abs_offset = int(info["abs_offset"])
    file_size = int(info["file_size"])
    clean_ban_ids = _validate_row_ids(ban_ids, ne1, label="ban_ids")

    tmp_path = _make_temp_path(out_gguf)
    ban_set = set(clean_ban_ids)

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
            fout.flush()
            os.fsync(fout.fileno())

        actual_size = tmp_path.stat().st_size
        if actual_size != file_size:
            raise IOError(f"Patched GGUF size mismatch: expected {file_size}, got {actual_size}")
        os.replace(tmp_path, out_gguf)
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
        "rows_zeroed": len(clean_ban_ids),
        "rows_untouched": ne1 - len(clean_ban_ids),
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
    clean_ban_ids = _validate_row_ids(ban_ids, ne1, label="ban_ids")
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
        for tid in clean_ban_ids:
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
        "rows_zeroed": len(clean_ban_ids),
        "rows_untouched": ne1 - len(clean_ban_ids),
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
    clean_ban_ids = _validate_row_ids(ban_ids, ne1, label="ban_ids")
    ban_set = set(clean_ban_ids)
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
        help="Hard-ban preset: ja-strict (default), ja-zh-only (Chinese-only, keeps Hangul/Cyrillic/Vietnamese), ja-scripts-only, or ja-strict-plus-extra",
    )
    ap.add_argument("--keep-cyrillic", action="store_true", help="Do not zero Cyrillic tokens (Russian/Ukrainian/etc.)")
    ap.add_argument("--keep-hangul", action="store_true", help="Do not zero Hangul tokens (Korean)")
    ap.add_argument("--keep-vietnamese", action="store_true", help="Do not zero Vietnamese toned/horn vowel tokens")
    ap.add_argument(
        "--keep-incomplete-utf8-prefixes",
        action="store_true",
        help="Do not statically zero 2-byte incomplete UTF-8 prefixes whose completions are banned",
    )
    ap.add_argument(
        "--allow-nonsplit-name",
        action="store_true",
        help="Allow --out filename that does not match -0000X-of-0000Y.gguf when patching a split GGUF shard",
    )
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
    ap.add_argument(
        "--force-repatch",
        action="store_true",
        help="Allow overwriting/re-extracting a GGUF that already contains qwen4_ja_kit.* conditional metadata",
    )
    args = ap.parse_args(argv)

    if args.in_place and not args.yes_in_place:
        ap.error("--in-place modifies the source GGUF directly; pass --yes-in-place to confirm.")

    resolved_vsrc = gbl.resolve_vocab_source_path(args.vocab_source) if args.vocab_source is not None else None
    _assert_distinct_paths(
        [args.gguf, args.vocab_source, resolved_vsrc, args.ban_file, args.extra_zh_phrases],
        [args.extract_head_gguf, args.out],
    )

    if not args.verify_only and not args.force_repatch:
        existing_kit = read_gguf_kit_metadata(args.gguf)
        if existing_kit and ("qwen4_ja_kit.profile" in existing_kit or "qwen4_ja_kit.alpha_lower" in existing_kit):
            raise ValueError(
                f"Source GGUF {args.gguf} already contains conditional qwen4_ja_kit metadata ({sorted(existing_kit.keys())}); "
                "re-patching would discard conditional provenance. Pass --force-repatch to override."
            )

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
        keep_vietnamese=args.keep_vietnamese,
        keep_incomplete_utf8_prefixes=args.keep_incomplete_utf8_prefixes,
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
            force_repatch=args.force_repatch,
        )
    elif args.out is not None:
        result = patch_full_gguf(
            args.gguf,
            args.out,
            ban_ids,
            tensor_name=args.tensor_name,
            compute_hash=compute_hash,
            allow_nonsplit_name=args.allow_nonsplit_name,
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
