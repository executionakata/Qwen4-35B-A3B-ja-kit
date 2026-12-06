#!/usr/bin/env python3
"""Build training-free conditional Japanese LM heads (Strata standalone Q6_K head + llama.cpp LoRA)
for Qwen4-35B-A3B using the 2048-d linear Japanese-prose probe `a_ja`.

Mathematical principle (Delta W_out = b_mask @ a_ja^T):
  - At the lm_head input h = gr_read(R) in R^2048, our 5-fold CV Ridge probe satisfies:
      a_ja . h ~= +1.00  during Japanese prose / Japanese final answers
      a_ja . h ~= +0.01  during English <think> spans (OOF AUROC = 0.99915)
      a_ja . h ~= -0.02  during standalone source code
      a_ja . h ~= +0.06  during explicit Chinese/Korean prompts
  - Mode A (`--extract-cond-head-gguf`, Strata `--native-head-gguf`, ~417 MB):
      1. `ja-strict` foreign-script/ZH rows -> strictly zeroed (`0x00` -> exact logit 0.0)
      2. Non-code English prose rows -> w'_i = w_i - alpha_i * a_ja (re-quantized to Q6_K)
      3. All Japanese, programming keywords/identifiers (`snake_case`, `.py`, `-rf`, etc.),
         ALL-CAPS acronyms, digits, punctuation, incomplete UTF-8, and special tokens ->
         100% BIT-IDENTICAL untouched Q6_K bytes!
  - Mode B (`--export-lora-gguf`, llama.cpp `--lora`, ~0.5 MiB, Rank-1 F16, Experimental):
      Exports a standard llama.cpp GGUF LoRA (`output.weight.lora_a` [2048, 1],
      `output.weight.lora_b` [1, 248320], alpha = rank = 1.0) applying conditional suppression
      to BOTH foreign scripts (-foreign_penalty) AND English prose slips (-alpha_lower / -alpha_title)
      proportional to `a_ja . h`. Note: format & math verified by unit tests; live llama-server
      execution should be smoke-tested on your target llama.cpp build.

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
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT / "ban") not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT / "ban"))
if str(_REPO_ROOT / "head") not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT / "head"))

import generate_ban_list as gbl  # noqa: E402
import patch_lm_head_ja as plh  # noqa: E402

# Match ONLY space/tab-prefixed pure English prose words; never match leading `_`, `.`, `-`
# (so `snake_case`, `.py`/`.md`/`.com`, `-rf`, and `.Client` stay 100% untouched).
LOWER_EN_PROSE_RE = re.compile(r"^[ \t]*[a-z]{2,}[a-z']*$")
TITLE_EN_PROSE_RE = re.compile(r"^[ \t]*[A-Z][a-z]{2,}[a-z']*$")
ALLCAPS_EN_RE = re.compile(r"^[ \t]*[A-Z]{2,4}$")

GGUF_TYPE_FLOAT32 = 6
GGML_TYPE_F16 = 1
FP16_MAX = 65504.0


def dequantize_q6_k(raw_blocks: np.ndarray) -> np.ndarray:
    """GGML-compatible Q6_K dequantizer in pure NumPy. Input: (n_blocks, 210) uint8 -> (n_blocks, 256) float32."""
    b = np.ascontiguousarray(raw_blocks, dtype=np.uint8).reshape(-1, 210)
    n = b.shape[0]
    ql = b[:, :128]
    qh = b[:, 128:192]
    sc = np.ascontiguousarray(b[:, 192:208]).view(np.int8).astype(np.float32)
    d = np.ascontiguousarray(b[:, 208:210]).view("<f2").astype(np.float32)
    dl = (d * sc).reshape(n, 16, 1)
    lo = ((ql.reshape(n, 2, 1, 64) >> np.array([0, 4], dtype=np.uint8).reshape(1, 1, 2, 1)) & np.uint8(0x0F)).reshape(n, 8, 32)
    hi = ((qh.reshape(n, 2, 1, 32) >> np.array([0, 2, 4, 6], dtype=np.uint8).reshape(1, 1, 4, 1)) & np.uint8(0x03)).reshape(n, 8, 32)
    q = (lo | (hi << np.uint8(4))).astype(np.int8) - np.int8(32)
    return (dl * q.reshape(n, 16, 16).astype(np.float32)).reshape(n, 256)


def quantize_q6_k(values: np.ndarray) -> np.ndarray:
    """GGML-format Q6_K quantizer in pure NumPy (simplified RTN encoder).
    Input: (n_blocks, 256) float32 -> (n_blocks, 210) uint8.
    Raises ValueError if input contains non-finite values or overflows FP16 block scale `d`.
    """
    x = np.ascontiguousarray(values, dtype=np.float32)
    if x.size == 0 or x.size % 256 != 0:
        raise ValueError(f"quantize_q6_k requires non-empty input with size divisible by 256 (got shape={x.shape})")
    x = x.reshape(-1, 16, 16)
    if not np.isfinite(x).all():
        raise ValueError("Non-finite input passed to quantize_q6_k")
    n = x.shape[0]
    # Sub-block max abs and ideal scale
    amax = np.max(np.abs(x), axis=-1)  # (n, 16)
    s_ideal = amax / np.float32(31.0)  # (n, 16)
    s_max = np.max(s_ideal, axis=-1, keepdims=True)  # (n, 1)
    d_raw = s_max / np.float32(127.0)
    if float(np.max(d_raw)) > FP16_MAX:
        raise ValueError(
            f"Q6_K block scale overflow: max d={float(np.max(d_raw)):.6g} exceeds FP16_MAX ({FP16_MAX})"
        )
    with np.errstate(over="raise", invalid="raise"):
        d_f16 = d_raw.astype("<f2")  # (n, 1)
    d_f32 = d_f16.astype(np.float32)  # (n, 1)
    if not np.isfinite(d_f32).all():
        raise ValueError("Non-finite FP16 scale `d` produced in quantize_q6_k")

    safe_d = np.where(d_f32 > 0.0, d_f32, np.float32(1.0))
    sc_i8 = np.where(
        d_f32 > 0.0,
        np.clip(np.rint(s_ideal / safe_d), -128.0, 127.0),
        0.0,
    ).astype(np.int8)  # (n, 16)

    dl = (d_f32 * sc_i8.astype(np.float32)).reshape(n, 16, 1)
    safe_dl = np.where(dl != 0.0, dl, np.float32(1.0))
    q_i8 = np.where(
        dl != 0.0,
        np.clip(np.rint(x / safe_dl), -32.0, 31.0),
        0.0,
    ).astype(np.int8)  # (n, 16, 16)

    u = (q_i8 + np.int8(32)).astype(np.uint8)  # [0, 63]
    lo = (u & np.uint8(0x0F)).reshape(n, 2, 2, 64)
    ql = (lo[:, :, 0, :] | (lo[:, :, 1, :] << np.uint8(4))).reshape(n, 128)
    hi = ((u >> np.uint8(4)) & np.uint8(0x03)).reshape(n, 2, 4, 32)
    qh = (
        hi[:, :, 0, :]
        | (hi[:, :, 1, :] << np.uint8(2))
        | (hi[:, :, 2, :] << np.uint8(4))
        | (hi[:, :, 3, :] << np.uint8(6))
    ).reshape(n, 64)

    out = np.empty((n, 210), dtype=np.uint8)
    out[:, :128] = ql
    out[:, 128:192] = qh
    out[:, 192:208] = sc_i8.view(np.uint8)
    out[:, 208:210] = d_f16.view(np.uint8)
    return out


def _dequantize_rows(raw_mat: np.ndarray, type_name: str, ne0: int) -> np.ndarray:
    if type_name == "Q6_K":
        return dequantize_q6_k(raw_mat.reshape(-1, 210)).reshape(-1, ne0)
    if type_name == "F32":
        return np.ascontiguousarray(raw_mat).view("<f4").astype(np.float32).reshape(-1, ne0)
    if type_name == "F16":
        return np.ascontiguousarray(raw_mat).view("<f2").astype(np.float32).reshape(-1, ne0)
    if type_name == "BF16":
        u16 = np.ascontiguousarray(raw_mat).view("<u2")
        return (u16.astype(np.uint32) << 16).view(np.float32).reshape(-1, ne0)
    raise NotImplementedError(f"Conditional row re-quantization currently supports Q6_K/F32/F16/BF16 (got {type_name})")


def _quantize_rows(w_f32: np.ndarray, type_name: str, row_bytes: int) -> np.ndarray:
    if not np.isfinite(w_f32).all():
        raise ValueError("Non-finite weights passed to _quantize_rows")
    n_rows = w_f32.shape[0]
    if type_name == "Q6_K":
        return quantize_q6_k(w_f32.reshape(-1, 256)).reshape(n_rows, row_bytes)
    if type_name == "F32":
        return np.ascontiguousarray(w_f32, dtype="<f4").view(np.uint8).reshape(n_rows, row_bytes)
    if type_name == "F16":
        if float(np.max(np.abs(w_f32))) > FP16_MAX:
            raise ValueError(f"F16 weight overflow: max |w|={float(np.max(np.abs(w_f32))):.6g} > {FP16_MAX}")
        with np.errstate(over="raise", invalid="raise"):
            arr = np.ascontiguousarray(w_f32, dtype="<f2")
        if not np.isfinite(arr.astype(np.float32)).all():
            raise ValueError("Non-finite F16 weights produced")
        return arr.view(np.uint8).reshape(n_rows, row_bytes)
    if type_name == "BF16":
        u32 = np.ascontiguousarray(w_f32, dtype="<f4").view(np.uint32)
        u32 = u32 + np.uint32(0x7FFF) + ((u32 >> np.uint32(16)) & np.uint32(1))
        return (u32 >> np.uint32(16)).astype("<u2").view(np.uint8).reshape(n_rows, row_bytes)
    raise NotImplementedError(f"Conditional row re-quantization currently supports Q6_K/F32/F16/BF16 (got {type_name})")


def build_conditional_en_penalties(
    entries: List[Tuple[int, str, object]],
    *,
    hard_ban_set: Set[int],
    special_start: int,
    special_ids: Optional[Set[int]] = None,
    alpha_lower: float = 2.0,
    alpha_title: float = 0.8,
) -> Tuple[Dict[int, float], Dict[str, int]]:
    """Classify non-banned vocabulary tokens into conditional English-prose damping tiers.

    Strictly protects:
      - All special tokens (tid >= special_start or tid in special_ids), single-byte tokens, incomplete UTF-8
      - All programming keywords, builtins, stdlib modules, camelCase/PascalCase/snake_case
        code tokens (`gbl.is_ja_tech_protected`)
      - All technical 2..4-letter ALL-CAPS acronyms (API, GPU, SQL, HTTP, JSON, OK, NG, etc.)
    """
    u2b = gbl.unicode_to_bytes_map()
    explicit_special = special_ids or set()
    penalties: Dict[int, float] = {}
    counts = {
        "en_lower_prose": 0,
        "en_title_prose": 0,
        "en_allcaps_prose": 0,
        "protected_tech_code": 0,
    }

    for tid, tok_str, decode_mode in entries:
        if tid >= special_start or tid in explicit_special or tid in hard_ban_set:
            continue
        text, byte_len = gbl.decode_token_text(tok_str, decode_mode, u2b)
        if text is None or byte_len <= 1:
            continue

        stripped = text.strip(" \t")
        if not stripped:
            continue

        # Only classify tokens matching English prose regexes (fullmatch avoids trailing-newline `$` match);
        # tokens with leading/internal `_`, `.`, `-`, `/`, digits (`_dedupe`, `.py`, `.md`, `.com`, `-rf`,
        # `.Client`, `utf8`) fail all three regexes and stay 100% bit-identical!
        is_lower = LOWER_EN_PROSE_RE.fullmatch(text) is not None
        is_title = not is_lower and TITLE_EN_PROSE_RE.fullmatch(text) is not None
        is_allcaps = not is_lower and not is_title and ALLCAPS_EN_RE.fullmatch(text) is not None
        if not (is_lower or is_title or is_allcaps):
            continue

        # Protect code keywords/identifiers and keep-list acronyms
        if stripped in gbl.TECH_CODE_ALLOWLIST or stripped in gbl.JA_NOVEL_KEEP_ASCII:
            counts["protected_tech_code"] += 1
            continue
        if gbl.is_ja_tech_protected(text):
            counts["protected_tech_code"] += 1
            continue

        if is_lower:
            if alpha_lower > 0.0:
                penalties[tid] = float(alpha_lower)
                counts["en_lower_prose"] += 1
        elif is_title:
            if alpha_title > 0.0:
                penalties[tid] = float(alpha_title)
                counts["en_title_prose"] += 1
        elif is_allcaps and stripped in gbl.ALLCAPS_PROSE_DENYLIST:
            if alpha_lower > 0.0:
                penalties[tid] = float(alpha_lower)
                counts["en_allcaps_prose"] += 1

    return penalties, counts


def load_probe_vector(probe_path: Path) -> np.ndarray:
    if probe_path.suffix.lower() == ".npz":
        data = np.load(probe_path)
        arr = np.asarray(data["a_ja"], dtype=np.float32).reshape(-1)
    elif probe_path.suffix.lower() == ".json":
        obj = json.loads(probe_path.read_text(encoding="utf-8-sig"))
        arr = np.asarray(obj["a_ja"], dtype=np.float32).reshape(-1)
    else:
        arr = np.fromfile(probe_path, dtype="<f4").astype(np.float32).reshape(-1)
    if arr.ndim != 1 or arr.size == 0 or not np.isfinite(arr).all():
        raise ValueError(f"Invalid probe vector in {probe_path}: shape={arr.shape}")
    return arr


def _validate_penalties(en_penalties: Dict[int, float], ne1: int) -> Dict[int, float]:
    out: Dict[int, float] = {}
    for tid, pen in en_penalties.items():
        if type(tid) is not int or tid < 0 or tid >= ne1:
            raise ValueError(f"Invalid row ID in en_penalties: {tid!r} (expected int in [0, {ne1}))")
        if isinstance(pen, bool) or not isinstance(pen, (int, float)):
            raise ValueError(f"Invalid penalty value for tid {tid}: {pen!r}")
        fp = float(pen)
        if not math.isfinite(fp) or fp < 0.0:
            raise ValueError(f"Penalty must be finite and >= 0 for tid {tid}: {pen!r}")
        out[tid] = fp
    return out


def build_baked_cond_head_gguf(
    src_gguf: Path,
    out_gguf: Path,
    a_ja: np.ndarray,
    hard_ban_ids: List[int],
    en_penalties: Dict[int, float],
    *,
    preset_label: str = "ja-cond-v1",
) -> Dict[str, object]:
    """Create a 417 MB standalone Q6_K head GGUF for Strata `--native-head-gguf`:
      - hard_ban_ids -> exact 0x00 bytes
      - en_penalties -> w'_i = w_i - penalty_i * a_ja (re-quantized to Q6_K)
      - all other rows -> 100% bit-identical original Q6_K bytes!
    """
    plh._assert_distinct_paths([src_gguf], [out_gguf])
    info = plh.inspect_gguf_tensor(src_gguf, tensor_name="output.weight")
    ne0 = int(info["ne0"])
    ne1 = int(info["ne1"])
    ttype = int(info["ttype"])
    type_name = str(info["type_name"])
    row_bytes = int(info["row_bytes"])
    total_bytes = int(info["total_bytes"])
    abs_offset = int(info["abs_offset"])
    if a_ja.shape != (ne0,) or not np.isfinite(a_ja).all():
        raise ValueError(f"Invalid probe vector: shape={a_ja.shape}, expected ({ne0},) with finite values")
    clean_ban_ids = plh._validate_row_ids(hard_ban_ids, ne1, label="hard_ban_ids")
    clean_penalties = _validate_penalties(en_penalties, ne1)

    inherited_kvs = plh._read_raw_kv_entries(src_gguf)
    header = plh.build_standalone_head_header(
        tensor_name="output.weight",
        ne0=ne0,
        ne1=ne1,
        ttype=ttype,
        architecture=str(info["architecture"]),
        preset_label=preset_label,
        rows_zeroed=len(clean_ban_ids),
        inherited_kvs=inherited_kvs,
    )

    ban_set = set(clean_ban_ids)
    zero_row = b"\x00" * row_bytes
    tmp_path = plh._make_temp_path(out_gguf)

    rows_per_chunk = 4096
    h_out = hashlib.sha256()
    n_zeroed = 0
    n_steered = 0
    n_untouched = 0
    max_requant_err = 0.0

    try:
        with open(src_gguf, "rb") as fin, open(tmp_path, "wb") as fout:
            fout.write(header)
            fin.seek(abs_offset)
            r = 0
            while r < ne1:
                batch = min(rows_per_chunk, ne1 - r)
                raw = plh._read_exact(fin, batch * row_bytes)
                buf = bytearray(raw)

                # Collect rows in this batch needing English conditional steering
                steer_local_idxs: List[int] = []
                steer_alphas: List[float] = []
                for i in range(batch):
                    tid = r + i
                    if tid in ban_set:
                        s = i * row_bytes
                        buf[s : s + row_bytes] = zero_row
                        n_zeroed += 1
                    elif tid in clean_penalties:
                        steer_local_idxs.append(i)
                        steer_alphas.append(clean_penalties[tid])
                        n_steered += 1
                    else:
                        n_untouched += 1

                if steer_local_idxs:
                    raw_mat = np.frombuffer(raw, dtype=np.uint8).reshape(batch, row_bytes)
                    sub_raw = np.ascontiguousarray(raw_mat[steer_local_idxs])
                    w_f32 = _dequantize_rows(sub_raw, type_name, ne0)
                    alphas = np.asarray(steer_alphas, dtype=np.float32)[:, None]
                    w_new = w_f32 - alphas * a_ja[None, :]
                    if not np.isfinite(w_new).all():
                        raise ValueError("Non-finite weights produced during conditional steering")
                    sub_q_bytes = _quantize_rows(w_new, type_name, row_bytes)
                    # Verify dequantized roundtrip finiteness and track max error across ALL chunks
                    w_rt = _dequantize_rows(sub_q_bytes, type_name, ne0)
                    if not np.isfinite(w_rt).all():
                        raise ValueError("Non-finite weights detected after re-quantization roundtrip")
                    max_requant_err = max(max_requant_err, float(np.max(np.abs(w_rt - w_new))))
                    for idx_k, local_i in enumerate(steer_local_idxs):
                        s = local_i * row_bytes
                        buf[s : s + row_bytes] = sub_q_bytes[idx_k].tobytes()

                fout.write(buf)
                h_out.update(buf)
                r += batch
            fout.flush()
            os.fsync(fout.fileno())

        expected_size = len(header) + total_bytes
        if tmp_path.stat().st_size != expected_size:
            raise IOError(f"Size mismatch: {tmp_path.stat().st_size} != {expected_size}")
        os.replace(tmp_path, out_gguf)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise

    hf = hashlib.sha256()
    with open(out_gguf, "rb") as f:
        while True:
            b = f.read(16 * 1024 * 1024)
            if not b:
                break
            hf.update(b)

    return {
        "mode": "extract-cond-head-gguf",
        "quant_type": type_name,
        "dims": [ne0, ne1],
        "rows_total": ne1,
        "rows_zeroed_hard": n_zeroed,
        "rows_cond_steered": n_steered,
        "rows_bit_identical": n_untouched,
        "probe_l2_norm": round(float(np.linalg.norm(a_ja)), 6),
        "max_requant_err": round(max_requant_err, 6),
        "output_bytes": expected_size,
        "output_path": str(out_gguf),
        "tensor_sha256": h_out.hexdigest(),
        "file_sha256": hf.hexdigest(),
    }


def export_llama_cpp_lora_gguf(
    out_lora: Path,
    a_ja: np.ndarray,
    n_vocab: int,
    hard_ban_ids: List[int],
    en_penalties: Dict[int, float],
    *,
    architecture: str = "qwen4exp",
    foreign_penalty: float = 6.0,
    expected_embd: Optional[int] = None,
) -> Dict[str, object]:
    """Export a Rank-1 F16 GGUF LoRA (`output.weight.lora_a`, `output.weight.lora_b`)
    for llama.cpp (`--lora`), with alpha = rank = 1.0 (effective scale = 1.0).

    Because hard_ban_ids and en_penalties are disjoint and share the exact same probe direction
    `a_ja`, a single Rank-1 matrix `Delta W = b @ a_ja^T` is mathematically identical to Rank-2
    at half the file size (~0.5 MiB) and half the GEMV bandwidth.

    Note: Experimental — GGUF structure and FP16 arithmetic are verified by unit tests; live
    `llama-server` loading should be verified against your specific llama.cpp build.
    """
    if a_ja.ndim != 1 or a_ja.size == 0 or not np.isfinite(a_ja).all():
        raise ValueError(f"Invalid probe vector for LoRA export: shape={a_ja.shape}")
    n_embd = int(a_ja.shape[0])
    if expected_embd is not None and n_embd != expected_embd:
        raise ValueError(f"Probe dim mismatch: a_ja has {n_embd}, expected {expected_embd}")
    if isinstance(foreign_penalty, bool) or not isinstance(foreign_penalty, (int, float)):
        raise ValueError(f"Invalid foreign_penalty: {foreign_penalty!r}")
    fpen = float(foreign_penalty)
    if not math.isfinite(fpen) or fpen < 0.0:
        raise ValueError(f"foreign_penalty must be finite and >= 0 (got {foreign_penalty!r})")

    clean_ban_ids = plh._validate_row_ids(hard_ban_ids, n_vocab, label="hard_ban_ids")
    clean_penalties = _validate_penalties(en_penalties, n_vocab)
    rank = 1

    # In llama.cpp GGUF LoRA:
    #   lora_a: ne = [n_embd, rank] -> shape (rank, n_embd) in row-major C order
    #   lora_b: ne = [rank, n_vocab] -> shape (n_vocab, rank) in row-major C order
    #   effective delta: (lora_b @ lora_a) * (alpha / rank)
    # Power-of-two scale (16x on lora_a, 1/16 on lora_b) avoids FP16 subnormal underflow on tiny
    # probe entries while cancelling out identically in the product.
    a_scale = 16.0
    max_a_scaled = float(np.max(np.abs(a_ja))) * a_scale
    if max_a_scaled > FP16_MAX:
        raise ValueError(
            f"LoRA lora_a FP16 overflow: max |a_ja * {a_scale}| = {max_a_scaled:.6g} > {FP16_MAX}"
        )
    max_pen = max([fpen] + list(clean_penalties.values()))
    if max_pen / a_scale > FP16_MAX:
        raise ValueError(
            f"LoRA lora_b FP16 overflow: max |penalty / {a_scale}| = {max_pen / a_scale:.6g} > {FP16_MAX}"
        )

    with np.errstate(over="raise", invalid="raise"):
        lora_a = (a_ja * np.float32(a_scale)).astype("<f2").reshape(rank, n_embd)
        lora_b_f32 = np.zeros((n_vocab, rank), dtype=np.float32)
        ban_set = set(clean_ban_ids)
        for tid in clean_ban_ids:
            lora_b_f32[tid, 0] = -fpen / a_scale
        for tid, pen in clean_penalties.items():
            if tid not in ban_set:
                lora_b_f32[tid, 0] = -pen / a_scale
        lora_b = lora_b_f32.astype("<f2")

    if not np.isfinite(lora_a.astype(np.float32)).all() or not np.isfinite(lora_b.astype(np.float32)).all():
        raise ValueError("Non-finite FP16 value produced in LoRA export")

    def _kv_f32(key: str, val: float) -> bytes:
        return plh._gguf_str(key) + struct.pack("<If", GGUF_TYPE_FLOAT32, val)

    kvs = [
        plh._kv_str("general.architecture", architecture),
        plh._kv_str("general.type", "adapter"),
        plh._kv_str("general.name", "Qwen4-35B-A3B Conditional Japanese Fix LoRA (v0.4.0, Rank-1)"),
        plh._kv_str("general.license", "apache-2.0"),
        plh._kv_u32("general.alignment", 32),
        plh._kv_str("adapter.type", "lora"),
        _kv_f32("adapter.lora.alpha", float(rank)),
    ]

    a_bytes = np.ascontiguousarray(lora_a, dtype="<f2").tobytes()
    b_bytes = np.ascontiguousarray(lora_b, dtype="<f2").tobytes()
    b_off = ((len(a_bytes) + 31) // 32) * 32

    hdr = b"GGUF" + struct.pack("<IQQ", 3, 2, len(kvs)) + b"".join(kvs)
    hdr += plh._gguf_str("output.weight.lora_a") + struct.pack("<I", 2) + struct.pack("<QQ", n_embd, rank)
    hdr += struct.pack("<IQ", GGML_TYPE_F16, 0)
    hdr += plh._gguf_str("output.weight.lora_b") + struct.pack("<I", 2) + struct.pack("<QQ", rank, n_vocab)
    hdr += struct.pack("<IQ", GGML_TYPE_F16, b_off)
    hdr += b"\x00" * ((-len(hdr)) % 32)

    tmp = plh._make_temp_path(out_lora)
    try:
        with open(tmp, "wb") as f:
            f.write(hdr)
            f.write(a_bytes)
            f.write(b"\x00" * (b_off - len(a_bytes)))
            f.write(b_bytes)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, out_lora)
    except Exception:
        tmp.unlink(missing_ok=True)
        raise

    sha = hashlib.sha256(out_lora.read_bytes()).hexdigest()
    return {
        "mode": "export-lora-gguf",
        "architecture": architecture,
        "rank": rank,
        "alpha": float(rank),
        "lora_a_ne": [n_embd, rank],
        "lora_b_ne": [rank, n_vocab],
        "foreign_rows": len(clean_ban_ids),
        "foreign_penalty": fpen,
        "en_prose_rows": len(clean_penalties),
        "probe_l2_norm": round(float(np.linalg.norm(a_ja)), 6),
        "output_bytes": out_lora.stat().st_size,
        "output_path": str(out_lora),
        "file_sha256": sha,
    }


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Build conditional Japanese Q6_K head & llama.cpp Rank-1 LoRA for Qwen4.")
    ap.add_argument("--gguf", required=True, type=Path, help="Source Qwen4 GGUF containing output.weight")
    ap.add_argument("--probe", required=True, type=Path, help="2048-d probe file (.npz, .json, or raw f32 .bin)")
    ap.add_argument("--vocab-source", type=Path, default=None, help="Optional vocab.json/tokenizer.json/GGUF")
    ap.add_argument("--preset", choices=("ja-strict", "ja-zh-only"), default="ja-strict", help="Hard-ban preset (default: ja-strict)")
    ap.add_argument("--keep-cyrillic", action="store_true", help="Do not hard-ban Cyrillic tokens")
    ap.add_argument("--keep-hangul", action="store_true", help="Do not hard-ban Hangul tokens")
    ap.add_argument("--extract-cond-head-gguf", type=Path, default=None, help="Output 417 MB standalone Strata head GGUF")
    ap.add_argument("--export-lora-gguf", type=Path, default=None, help="Output ~0.5 MiB llama.cpp Rank-1 LoRA GGUF (Experimental)")
    ap.add_argument("--lora-arch", default=None, help="Override general.architecture in exported LoRA GGUF (default: source GGUF architecture)")
    ap.add_argument("--alpha-lower", type=float, default=2.0, help="Conditional logit penalty on lowercase EN prose (default: 2.0)")
    ap.add_argument("--alpha-title", type=float, default=0.8, help="Conditional logit penalty on TitleCase EN prose (default: 0.8)")
    ap.add_argument("--foreign-penalty", type=float, default=6.0, help="Conditional foreign penalty in LoRA mode (default: 6.0)")
    args = ap.parse_args(argv)

    if args.extract_cond_head_gguf is None and args.export_lora_gguf is None:
        ap.error("Specify at least one of --extract-cond-head-gguf or --export-lora-gguf.")
    for name, val in (
        ("--alpha-lower", args.alpha_lower),
        ("--alpha-title", args.alpha_title),
        ("--foreign-penalty", args.foreign_penalty),
    ):
        if not math.isfinite(val) or val < 0.0:
            ap.error(f"{name} must be finite and >= 0 (got {val!r})")

    resolved_vsrc = gbl.resolve_vocab_source_path(args.vocab_source) if args.vocab_source is not None else None
    plh._assert_distinct_paths(
        [args.gguf, args.probe, args.vocab_source, resolved_vsrc],
        [args.extract_cond_head_gguf, args.export_lora_gguf],
    )

    info = plh.inspect_gguf_tensor(args.gguf)
    ne0 = int(info["ne0"])
    n_vocab = int(info["ne1"])
    a_ja = load_probe_vector(args.probe)
    if a_ja.shape != (ne0,):
        raise ValueError(f"Probe dim mismatch: a_ja has {a_ja.shape}, expected ({ne0},)")

    # Load vocabulary once (including explicit leading/middle special_ids) and reuse for hard-ban & EN prose
    vsrc = resolved_vsrc if resolved_vsrc is not None else args.gguf
    entries, hint, explicit_special = gbl.load_vocab_with_specials(vsrc)
    max_tid = max((tid for tid, _, _ in entries), default=-1)
    if not entries or len(entries) > n_vocab or max_tid >= n_vocab or len(entries) < hint:
        raise ValueError(
            f"Vocabulary size mismatch: vocab_source has {len(entries)} tokens "
            f"(max_id={max_tid}, special_start={hint}), incompatible with output.weight ne1={n_vocab}."
        )
    if (n_vocab - len(entries)) > plh.MAX_VOCAB_PADDING_GAP:
        raise ValueError(
            f"Vocabulary size gap too large: vocab_source has {len(entries)} tokens vs output.weight ne1={n_vocab} "
            f"(gap={n_vocab - len(entries)} > {plh.MAX_VOCAB_PADDING_GAP}); check that --vocab-source matches the model."
        )
    if resolved_vsrc is not None and bool(info.get("has_tokenizer_tokens")) and not plh._paths_collide(
        resolved_vsrc, args.gguf
    ):
        gguf_entries, gguf_specials = gbl._read_gguf_tokens_and_specials(args.gguf)
        explicit_special.update(gguf_specials)
        u2b = gbl.unicode_to_bytes_map()
        g_map = {tid: (tok, mode) for tid, tok, mode in gguf_entries}
        for tid, tok, mode in entries:
            if tid >= hint or tid in explicit_special or tid not in g_map:
                continue
            t1, _ = gbl.decode_token_text(tok, mode, u2b)
            t2, _ = gbl.decode_token_text(g_map[tid][0], g_map[tid][1], u2b)
            if t1 != t2:
                raise ValueError(
                    f"External --vocab-source {args.vocab_source} disagrees with tokenizer embedded in {args.gguf} "
                    f"at token ID {tid}: {t1!r} != {t2!r}"
                )
    cats: Set[str] = {"non_jis_han", "jis2_simplified_variants", "zh_exact_phrases"}
    if args.preset != "ja-zh-only":
        if not args.keep_cyrillic:
            cats.add("cyrillic")
        if not args.keep_hangul:
            cats.add("hangul")
    plan = gbl.build_ban_plan(
        entries,
        special_start=hint,
        special_ids=explicit_special,
        categories=cats,
        zh_exact_phrases=set(gbl.STRICT_SAFE_ZH_EXACT_TOKENS),
        soft_en_prose=False,
        protect_tech_code=False,
    )
    hard_ban_ids = [tid for tid in plan["banned_ids"] if 0 <= tid < hint and tid not in explicit_special]  # type: ignore[union-attr]

    en_penalties, en_counts = build_conditional_en_penalties(
        entries,
        hard_ban_set=set(hard_ban_ids),
        special_start=hint,
        special_ids=explicit_special,
        alpha_lower=args.alpha_lower,
        alpha_title=args.alpha_title,
    )

    out_summary: Dict[str, object] = {
        "ok": True,
        "preset": args.preset,
        "alpha_lower": args.alpha_lower,
        "alpha_title": args.alpha_title,
        "probe_l2_norm": round(float(np.linalg.norm(a_ja)), 6),
        "hard_ban_count": len(hard_ban_ids),
        "en_conditional_counts": en_counts,
        "en_conditional_total": len(en_penalties),
    }
    if args.extract_cond_head_gguf is not None:
        out_summary["cond_head"] = build_baked_cond_head_gguf(
            args.gguf,
            args.extract_cond_head_gguf,
            a_ja,
            hard_ban_ids,
            en_penalties,
            preset_label=f"ja-cond-a{args.alpha_lower:.1f}",
        )
    if args.export_lora_gguf is not None:
        lora_arch = args.lora_arch if args.lora_arch else str(info["architecture"])
        out_summary["lora"] = export_llama_cpp_lora_gguf(
            args.export_lora_gguf,
            a_ja,
            n_vocab,
            hard_ban_ids,
            en_penalties,
            architecture=lora_arch,
            foreign_penalty=args.foreign_penalty,
            expected_embd=ne0,
        )

    print(json.dumps(out_summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
