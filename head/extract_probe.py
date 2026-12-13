#!/usr/bin/env python3
"""Extract Qwen4 `output_hc` lm_head inputs `h = gr_read(R)` and fit calibrated Ridge Japanese-prose
probes (single-pass OR Paired Loop-Invariant Ridge for loop_passes=1 & 2) with channel second-moment
statistics `h_sq_mean = E[h^2]` for importance-weighted Q6_K re-quantization.

Zero third-party dependencies beyond `numpy`.
Supports:
  - Offline fitting from pre-dumped `STRATA_PREFILL_DUMP_R_ALL` BF16 files (`--r-dump-lp1`, optional `--r-dump-lp2`)
  - End-to-end extraction via external `strata.exe` (`--extract`, with optional `--loop-adapter` for paired lp1/lp2)

Mathematical objective (Paired Loop-Invariant Ridge, when both H1 and H2 are provided):
    min_a sum_n w_n [ (a^T h1_n - y_n)^2 + (a^T h2_n - y_n)^2 + gamma * (a^T (h2_n - h1_n))^2 ] + lam * ||a||_2^2
When `a^T (h2 - h1) ~= 0`, LoopCD contrastive logits `(1 + omega) z^(2) - omega z^(1)` cancel out
inter-pass probe drift identically for any `cd_omega >= 0`.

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
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT / "ban") not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT / "ban"))
if str(_REPO_ROOT / "head") not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT / "head"))

import build_conditional_head as bch  # noqa: E402
import generate_ban_list as gbl  # noqa: E402
import patch_lm_head_ja as plh  # noqa: E402

EOS_PAD_DEFAULT = 248046  # Qwen4 <|im_end|>


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(8 * 1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _dequantize_q4_k_rows(raw_mat: np.ndarray, ne0: int) -> np.ndarray:
    """Exact GGML dequantize_row_q4_K (256 floats / 144 bytes per super-block)."""
    if ne0 <= 0 or (ne0 % 256) != 0:
        raise ValueError(f"Q4_K requires ne0 to be a positive multiple of 256, got {ne0}")
    n_rows = raw_mat.shape[0]
    n_blks = ne0 // 256
    expected_row_bytes = n_blks * 144
    if raw_mat.ndim != 2 or raw_mat.shape[1] != expected_row_bytes:
        raise ValueError(f"Q4_K raw_mat shape {raw_mat.shape} does not match expected ({n_rows}, {expected_row_bytes})")
    blks = raw_mat.reshape(n_rows * n_blks, 144)
    d = blks[:, 0:2].copy().view(np.float16).astype(np.float32)       # (B, 1)
    dmin = blks[:, 2:4].copy().view(np.float16).astype(np.float32)    # (B, 1)
    if not (np.isfinite(d).all() and np.isfinite(dmin).all()):
        raise ValueError("Non-finite super-block scales (NaN/Inf) detected in Q4_K tensor")
    sc = blks[:, 4:16]                                                # (B, 12) uint8
    qs = blks[:, 16:144]                                              # (B, 128) uint8

    out = np.empty((n_rows * n_blks, 256), dtype=np.float32)
    for j in range(4):
        i0, i1 = 2 * j, 2 * j + 1
        if i0 < 4:
            sc0 = (sc[:, i0] & 63).astype(np.float32)[:, None]
            m0 = (sc[:, i0 + 4] & 63).astype(np.float32)[:, None]
            sc1 = (sc[:, i1] & 63).astype(np.float32)[:, None]
            m1 = (sc[:, i1 + 4] & 63).astype(np.float32)[:, None]
        else:
            sc0 = ((sc[:, i0 + 4] & 0x0F) | ((sc[:, i0 - 4] >> 6) << 4)).astype(np.float32)[:, None]
            m0 = ((sc[:, i0 + 4] >> 4) | ((sc[:, i0] >> 6) << 4)).astype(np.float32)[:, None]
            sc1 = ((sc[:, i1 + 4] & 0x0F) | ((sc[:, i1 - 4] >> 6) << 4)).astype(np.float32)[:, None]
            m1 = ((sc[:, i1 + 4] >> 4) | ((sc[:, i1] >> 6) << 4)).astype(np.float32)[:, None]
        q_chunk = qs[:, 32 * j : 32 * (j + 1)]
        out[:, 64 * j : 64 * j + 32] = (d * sc0) * (q_chunk & 0x0F).astype(np.float32) - (dmin * m0)
        out[:, 64 * j + 32 : 64 * j + 64] = (d * sc1) * (q_chunk >> 4).astype(np.float32) - (dmin * m1)
    if not np.isfinite(out).all():
        raise ValueError("Non-finite values (NaN/Inf) decoded from Q4_K tensor")
    return out.reshape(n_rows, ne0)


def load_gguf_tensor_f32_rows(raw_mat: np.ndarray, type_name: str, ne0: int) -> np.ndarray:
    if type_name == "Q4_K":
        return _dequantize_q4_k_rows(raw_mat, ne0)
    return bch._dequantize_rows(raw_mat, type_name, ne0)


def load_gguf_tensor_f32(gguf_path: Path, tensor_name: str) -> np.ndarray:
    """Load any 1D or 2D tensor from a GGUF v2/v3 file into float32 (pure Python + NumPy).
    Supports F32, F16, BF16, Q8_0, Q6_K, and Q4_K. Returns shape `(ne0,)` for 1D or `(ne1, ne0)` for 2D.
    Fail-closed on invalid alignment, duplicate tensor names, out-of-bounds offsets, bad ndims, or non-finite values.
    """
    file_size = gguf_path.stat().st_size
    with gguf_path.open("rb") as f:
        magic = plh._read_exact(f, 4)
        if magic != b"GGUF":
            raise ValueError(f"Not a GGUF file: {gguf_path}")
        ver = struct.unpack("<I", plh._read_exact(f, 4))[0]
        if ver not in (2, 3):
            raise ValueError(f"Unsupported GGUF version {ver} in {gguf_path} (expected 2 or 3)")
        n_tensors, n_kv = struct.unpack("<QQ", plh._read_exact(f, 16))
        alignment = 32
        for _ in range(n_kv):
            klen = struct.unpack("<Q", plh._read_exact(f, 8))[0]
            if klen > file_size:
                raise ValueError(f"Corrupt GGUF KV key length {klen} > file_size {file_size}")
            key = plh._read_exact(f, klen).decode("utf-8", errors="replace")
            vtype = struct.unpack("<I", plh._read_exact(f, 4))[0]
            if key == "general.alignment" and vtype == 4:
                alignment = struct.unpack("<I", plh._read_exact(f, 4))[0]
                if alignment == 0 or (alignment & (alignment - 1)) != 0:
                    raise ValueError(f"Invalid general.alignment={alignment} in {gguf_path}")
            else:
                plh._skip_kv_val(f, vtype, file_size=file_size)

        found = None
        seen_names = set()
        for _ in range(n_tensors):
            nlen = struct.unpack("<Q", plh._read_exact(f, 8))[0]
            if nlen > file_size:
                raise ValueError(f"Corrupt GGUF tensor name length {nlen}")
            name = plh._read_exact(f, nlen).decode("utf-8", errors="replace")
            if name in seen_names:
                raise ValueError(f"Duplicate tensor name {name!r} in {gguf_path}")
            seen_names.add(name)
            n_dims = struct.unpack("<I", plh._read_exact(f, 4))[0]
            if n_dims == 0 or n_dims > 4:
                raise ValueError(f"Invalid n_dims={n_dims} for tensor {name!r} in {gguf_path}")
            dims = tuple(struct.unpack(f"<{n_dims}Q", plh._read_exact(f, 8 * n_dims)))
            ttype, offset = struct.unpack("<IQ", plh._read_exact(f, 12))
            if name == tensor_name:
                found = (dims, ttype, offset)
        if found is None:
            raise KeyError(f"Tensor {tensor_name!r} not found in {gguf_path}")

        pos = f.tell()
        data_start = ((pos + alignment - 1) // alignment) * alignment
        dims, ttype, offset = found
        if offset % alignment != 0:
            raise ValueError(f"Tensor {tensor_name!r} offset={offset} not aligned to {alignment}")
        if ttype not in plh.GGML_ALL_TYPE_SIZES:
            raise ValueError(f"Unknown GGML tensor type {ttype} for {tensor_name}")
        type_name, block_size, type_bytes = plh.GGML_ALL_TYPE_SIZES[ttype]
        if len(dims) not in (1, 2):
            raise ValueError(f"Expected 1D or 2D tensor for {tensor_name}, got shape {dims}")
        ne0 = int(dims[0])
        ne1 = int(dims[1]) if len(dims) == 2 else 1
        if ne0 == 0 or ne1 == 0 or ne0 % block_size != 0:
            raise ValueError(f"Tensor {tensor_name} invalid dims ({ne0}, {ne1}) for block_size={block_size}")
        row_bytes = (ne0 // block_size) * type_bytes
        total_bytes = row_bytes * ne1
        if data_start + offset + total_bytes > file_size:
            raise EOFError(
                f"Tensor {tensor_name!r} exceeds file_size ({data_start + offset + total_bytes} > {file_size})"
            )

        f.seek(data_start + offset)
        raw = plh._read_exact(f, total_bytes)

    raw_mat = np.frombuffer(raw, dtype=np.uint8).reshape(ne1, row_bytes)
    arr = load_gguf_tensor_f32_rows(raw_mat, type_name, ne0)
    return arr.reshape(ne0) if len(dims) == 1 else arr.reshape(ne1, ne0)


def compute_gr_read_batch(
    R: np.ndarray,
    w_norm: np.ndarray,
    w_down: np.ndarray,
    w_up: np.ndarray,
    *,
    n_streams: int = 4,
) -> np.ndarray:
    """Qwen4 output_hc gr_read: R [N, n_streams, d] -> h [N, d] float32 with strict shape guards."""
    R32 = np.ascontiguousarray(R, dtype=np.float32)
    if R32.ndim != 3 or R32.shape[1] != n_streams:
        raise ValueError(f"Expected R shape [N, {n_streams}, d], got {R32.shape}")
    d = R32.shape[2]
    hc_dim = n_streams * d
    wn = np.asarray(w_norm, dtype=np.float32)
    wd = np.asarray(w_down, dtype=np.float32)
    wu = np.asarray(w_up, dtype=np.float32)
    if wn.ndim != 1 or wn.shape[0] != hc_dim:
        raise ValueError(f"Invalid w_norm shape {wn.shape}, expected ({hc_dim},)")
    if wd.ndim != 2 or wd.shape[1] != hc_dim:
        raise ValueError(f"Invalid w_down shape {wd.shape}, expected (bottleneck, {hc_dim})")
    bottleneck = wd.shape[0]
    if wu.ndim != 2 or wu.shape != (hc_dim, bottleneck):
        raise ValueError(f"Invalid w_up shape {wu.shape}, expected ({hc_dim}, {bottleneck})")
    eps = np.float32(1e-6)
    ms = np.mean(R32 * R32, axis=-1, keepdims=True, dtype=np.float32)
    xn = (R32 / np.sqrt(ms + eps)) * wn.reshape(1, n_streams, d)
    xf = xn.reshape(R32.shape[0], hc_dim)
    lp = (xf @ wd.T) * np.float32(1.0 / n_streams)
    lp_clip = np.clip(lp, -60.0, 60.0)
    lo = lp / (np.float32(1.0) + np.exp(-lp_clip))
    g_in = np.clip(lo @ wu.T, -60.0, 60.0)
    gate = np.float32(1.0) / (np.float32(1.0) + np.exp(-g_in))
    return (xf * gate).reshape(R32.shape[0], n_streams, d).mean(axis=1).astype(np.float32)


def read_r_dump_bf16(r_dump_path: Path, *, d: int = 2048, n_streams: int = 4, expected_rows: Optional[int] = None) -> np.ndarray:
    """Read BF16 `STRATA_PREFILL_DUMP_R_ALL` dump into float32 [N, n_streams, d] with exact byte-size check."""
    stride = n_streams * d
    row_bytes = stride * 2
    file_bytes = r_dump_path.stat().st_size
    if file_bytes == 0 or file_bytes % row_bytes != 0:
        raise ValueError(
            f"Invalid R dump byte size in {r_dump_path}: {file_bytes} B (not a positive multiple of {row_bytes} B)"
        )
    n_rows = file_bytes // row_bytes
    if expected_rows is not None and n_rows != expected_rows:
        raise ValueError(f"Row count mismatch in {r_dump_path}: got {n_rows}, expected {expected_rows}")
    raw_u16 = np.fromfile(r_dump_path, dtype="<u2")
    R = (raw_u16.reshape(n_rows, n_streams, d).astype(np.uint32) << 16).view(np.float32)
    if not np.isfinite(R).all():
        raise ValueError(f"Non-finite values in R dump {r_dump_path}")
    return R


def roc_auc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Exact Mann-Whitney U ROC-AUC with tie-aware average ranking."""
    y_t = np.asarray(y_true)
    y_s = np.asarray(y_score, dtype=np.float64)
    pos_mask = y_t == 1
    neg_mask = y_t == 0
    n1 = int(np.sum(pos_mask))
    n0 = int(np.sum(neg_mask))
    if n1 == 0 or n0 == 0:
        return float("nan")
    order = np.argsort(y_s, kind="mergesort")
    sorted_s = y_s[order]
    ranks = np.empty(len(y_s), dtype=np.float64)
    i = 0
    n = len(sorted_s)
    while i < n:
        j = i + 1
        while j < n and sorted_s[j] == sorted_s[i]:
            j += 1
        avg_rank = 0.5 * ((i + 1) + j)  # 1-based average rank over tied slice [i, j)
        ranks[order[i:j]] = avg_rank
        i = j
    u = float(np.sum(ranks[pos_mask])) - float(n1) * (float(n1) + 1.0) / 2.0
    return u / (float(n1) * float(n0))


def fit_paired_loop_invariant_ridge(
    H1: np.ndarray,
    H2: Optional[np.ndarray],
    y: np.ndarray,
    w: np.ndarray,
    lam: float,
    gamma: float = 0.0,
) -> np.ndarray:
    """Solve single-pass or Paired Loop-Invariant Ridge in float64:
      Single-pass (H2 is None):
        (H1^T W H1 + lam I) a = H1^T W y
      Paired (H2 provided):
        (H1^T W H1 + H2^T W H2 + gamma (H2 - H1)^T W (H2 - H1) + lam I) a = (H1 + H2)^T W y
    """
    if lam <= 0.0 or not math.isfinite(lam):
        raise ValueError(f"lam must be finite and > 0 (got {lam!r})")
    if gamma < 0.0 or not math.isfinite(gamma):
        raise ValueError(f"gamma must be finite and >= 0 (got {gamma!r})")
    H1_64 = np.asarray(H1, dtype=np.float64)
    y64 = np.asarray(y, dtype=np.float64)
    w64 = np.asarray(w, dtype=np.float64)
    if H1_64.ndim != 2 or y64.shape != (H1_64.shape[0],) or w64.shape != (H1_64.shape[0],):
        raise ValueError(f"Shape mismatch: H1={H1_64.shape}, y={y64.shape}, w={w64.shape}")
    if not (np.isfinite(H1_64).all() and np.isfinite(y64).all() and np.isfinite(w64).all()):
        raise ValueError("Non-finite input passed to fit_paired_loop_invariant_ridge")
    if float(np.min(w64)) < 0.0:
        raise ValueError(f"Negative sample weight passed to fit_paired_loop_invariant_ridge: min={float(np.min(w64))}")
    sw = np.sqrt(w64)

    H1w = H1_64 * sw[:, None]
    yw = y64 * sw
    Gmat = H1w.T @ H1w
    rhs = H1w.T @ yw

    if H2 is not None:
        H2_64 = np.asarray(H2, dtype=np.float64)
        if H2_64.shape != H1_64.shape:
            raise ValueError(f"Paired shape mismatch: H1={H1_64.shape} vs H2={H2_64.shape}")
        if not np.isfinite(H2_64).all():
            raise ValueError("Non-finite H2 passed to fit_paired_loop_invariant_ridge")
        H2w = H2_64 * sw[:, None]
        Gmat += H2w.T @ H2w
        rhs += H2w.T @ yw
        if gamma > 0.0:
            Dw = (H2_64 - H1_64) * sw[:, None]
            Gmat += float(gamma) * (Dw.T @ Dw)

    Gmat[np.diag_indices_from(Gmat)] += float(lam)
    a = np.linalg.solve(Gmat, rhs).astype(np.float32)
    if not np.isfinite(a).all():
        raise ValueError("Non-finite probe vector solved in fit_paired_loop_invariant_ridge")
    return a


def load_strata_tokenizer(strata_terminal: Path, tokenizer_dir: Path):
    tools_dir = str(strata_terminal / "tools")
    if tools_dir not in sys.path:
        sys.path.insert(0, tools_dir)
    import strata_tokenizer as ST  # noqa: E402

    vocab = json.loads((tokenizer_dir / "vocab.json").read_text(encoding="utf-8"))
    toks = [None] * len(vocab)
    for t, i in vocab.items():
        toks[i] = t
    merges = (tokenizer_dir / "merges.txt").read_text(encoding="utf-8").split("\n")
    types = json.loads((tokenizer_dir / "token_type.json").read_text(encoding="utf-8"))
    tcfg = {}
    if (tokenizer_dir / "tokenizer.json").exists():
        try:
            tcfg = json.loads((tokenizer_dir / "tokenizer.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            pass
    return ST.Tokenizer(
        toks,
        merges,
        types,
        tcfg.get("pre") or "qwen35",
        tcfg.get("special_ids") or None,
        normalizer=tcfg.get("normalizer"),
    )


def _token_byte_spans(tok, pids: List[int], text: str) -> List[Tuple[int, int]]:
    """Compute cumulative UTF-8 byte spans `(start, end)` for `pids` encoding `text` without re-splitting BPE."""
    u2b = gbl.unicode_to_bytes_map()
    tok_list = getattr(tok, "tokens", None) or getattr(tok, "vocab", None)
    spans: List[Tuple[int, int]] = []
    pos = 0
    for tid in pids:
        blen = 0
        if isinstance(tok_list, list) and 0 <= tid < len(tok_list) and isinstance(tok_list[tid], str):
            raw = gbl.decode_token_raw_bytes(tok_list[tid], True, u2b)
            if raw is not None:
                blen = len(raw)
        if blen == 0 and hasattr(tok, "decode"):
            try:
                piece = tok.decode([tid])
                blen = len(piece.encode("utf-8"))
            except Exception:
                blen = 0
        if blen == 0 and 0 <= tid <= 0x10FFFF:
            try:
                blen = len(chr(tid).encode("utf-8"))
            except ValueError:
                blen = 1
        spans.append((pos, pos + blen))
        pos += blen
    return spans


def build_labeled_sequences(
    tok,
    calib_json: Path,
    cvec_json: Path,
    *,
    eos_pad: int = EOS_PAD_DEFAULT,
    en_think_weight: float = 4.0,
    code_in_ja_weight: float = 8.0,
    english_code_weight: float = 4.0,
    english_prose_weight: float = 4.0,
    zh_ko_weight: float = 2.0,
) -> List[Dict[str, object]]:
    """Build document-grouped labeled sequences matching STRATA_PREFILL_DUMP_R_ALL alignment.

    Next-token alignment: hidden state `h[k]` predicts `full_ids[k+1]`.
    Each segment is tokenized whole (never inserting artificial BPE split boundaries around
    backticks/fences); per-token labels are assigned by UTF-8 byte-span overlap:
    - Fenced code opening line (` ```lang\\n `) and closing ` ``` ` tokens are marked `ignore` (`-1.0`)
      so the pure-Japanese prose state right before the opening fence is never penalized as `code_in_ja`,
      while every token inside the code block body is labeled `code_in_ja` (`0.0`).
    - Inline code spans `` `...` `` inside Japanese answers are marked `ignore` (`-1.0`)
      so English code identifiers inside backticks are not trained as positive Japanese prose.
    - The final prefill position predicting `eos_pad` is consistently marked `ignore` across all buckets.
    """
    calib = json.loads(calib_json.read_text(encoding="utf-8"))
    cvec_raw = json.loads(cvec_json.read_text(encoding="utf-8"))
    cvec_buckets = cvec_raw.get("buckets", cvec_raw)

    seqs: List[Dict[str, object]] = []
    for idx, d in enumerate(calib["dialogues_think_then_ja"]):
        prefix = (
            "<|im_start|>system\nあなたは優秀な日本語AIアシスタントです。<|im_end|>\n"
            f"<|im_start|>user\n{d['user']}<|im_end|>\n"
            "<|im_start|>assistant\n<think>\n"
        )
        prefix_ids = tok.encode(prefix, parse_special=True)
        think_ids = tok.encode(d["think"] + "\n", parse_special=False)
        close_ids = tok.encode("</think>\n", parse_special=True)

        parts = re.split(r"(```.*?```)", d["answer"], flags=re.DOTALL)
        ans_ids: List[int] = []
        ans_lbl: List[float] = []
        ans_w: List[float] = []
        ans_bkt: List[str] = []
        for part in parts:
            if not part:
                continue
            pids = tok.encode(part, parse_special=False)
            spans = _token_byte_spans(tok, pids, part)
            part_bytes = part.encode("utf-8")
            if part.startswith("```"):
                nl_b = part_bytes.find(b"\n")
                open_end = (nl_b + 1) if (nl_b != -1 and nl_b < len(part_bytes) - 3) else 3
                close_start = max(open_end, len(part_bytes) - 3)
                ans_ids.extend(pids)
                for s_b, e_b in spans:
                    if e_b <= open_end or s_b >= close_start or (s_b < open_end < e_b) or (s_b < close_start < e_b):
                        ans_lbl.append(-1.0)
                        ans_w.append(0.0)
                        ans_bkt.append("ignore")
                    else:
                        ans_lbl.append(0.0)
                        ans_w.append(code_in_ja_weight)
                        ans_bkt.append("code_in_ja")
            else:
                # Find inline code UTF-8 byte spans `...` without disrupting BPE tokenization
                inline_spans: List[Tuple[int, int]] = []
                for m in re.finditer(r"`[^`\n]+`", part):
                    b_s = len(part[: m.start()].encode("utf-8"))
                    b_e = len(part[: m.end()].encode("utf-8"))
                    inline_spans.append((b_s, b_e))
                ans_ids.extend(pids)
                for s_b, e_b in spans:
                    in_inline = any(s_b < ie and e_b > is_ for is_, ie in inline_spans)
                    if in_inline:
                        ans_lbl.append(-1.0)
                        ans_w.append(0.0)
                        ans_bkt.append("ignore")
                    else:
                        ans_lbl.append(1.0)
                        ans_w.append(1.0)
                        ans_bkt.append("ja_final_ans")

        full_ids = prefix_ids + think_ids + close_ids + ans_ids + [eos_pad]
        tok_lbl = [-1.0] * len(prefix_ids) + [0.0] * len(think_ids) + [-1.0] * len(close_ids) + ans_lbl + [-1.0]
        tok_w = [0.0] * len(prefix_ids) + [en_think_weight] * len(think_ids) + [0.0] * len(close_ids) + ans_w + [0.0]
        tok_bkt = ["ignore"] * len(prefix_ids) + ["en_think"] * len(think_ids) + ["ignore"] * len(close_ids) + ans_bkt + ["ignore"]
        n_pf = len(full_ids) - 1
        if n_pf < 66:
            raise ValueError(f"Dialogue {d['id']} too short for batched prefill: {n_pf} < 66")
        seqs.append({
            "doc_id": f"dlg_{idx}_{d['id']}",
            "ids": full_ids,
            "labels": tok_lbl[1 : n_pf + 1],
            "weights": tok_w[1 : n_pf + 1],
            "buckets": tok_bkt[1 : n_pf + 1],
        })

    for bname in ("ja_clean", "ja_tech_preserve"):
        texts = cvec_buckets.get(bname, [])
        buf_ids: List[int] = []
        chunk_idx = 0
        for txt in texts:
            buf_ids.extend(tok.encode(txt + "\n\n", parse_special=False))
            if len(buf_ids) >= 160:
                full_ids = buf_ids + [eos_pad]
                n_pf = len(full_ids) - 1
                n_mid = max(0, n_pf - 9)
                seqs.append({
                    "doc_id": f"cvec_{bname}_{chunk_idx}",
                    "ids": full_ids,
                    "labels": [-1.0] * 8 + [1.0] * n_mid + [-1.0],
                    "weights": [0.0] * 8 + [1.0] * n_mid + [0.0],
                    "buckets": ["ignore"] * 8 + [bname] * n_mid + ["ignore"],
                })
                buf_ids = []
                chunk_idx += 1
        if len(buf_ids) >= 70:
            full_ids = buf_ids + [eos_pad]
            n_pf = len(full_ids) - 1
            n_mid = max(0, n_pf - 9)
            seqs.append({
                "doc_id": f"cvec_{bname}_{chunk_idx}",
                "ids": full_ids,
                "labels": [-1.0] * 8 + [1.0] * n_mid + [-1.0],
                "weights": [0.0] * 8 + [1.0] * n_mid + [0.0],
                "buckets": ["ignore"] * 8 + [bname] * n_mid + ["ignore"],
            })

    z_map = calib["standalone_zero_anchors"]
    for bname, w_val in (
        ("english_code", english_code_weight),
        ("english_prose_and_agent", english_prose_weight),
        ("zh_ko_control", zh_ko_weight),
    ):
        for i, txt in enumerate(z_map[bname]):
            full_ids = tok.encode(txt, parse_special=True) + [eos_pad]
            n_pf = len(full_ids) - 1
            if n_pf < 66:
                raise ValueError(f"Zero anchor {bname}_{i} too short: {n_pf} < 66")
            n_mid = n_pf - 9
            seqs.append({
                "doc_id": f"zero_{bname}_{i}",
                "ids": full_ids,
                "labels": [-1.0] * 8 + [0.0] * n_mid + [-1.0],
                "weights": [0.0] * 8 + [w_val] * n_mid + [0.0],
                "buckets": ["ignore"] * 8 + [bname] * n_mid + ["ignore"],
            })
    return seqs


def extract_r_dump_via_strata(
    *,
    strata_exe: Path,
    strata_terminal: Path,
    pack_dir: Path,
    trunk_gguf: Path,
    ple_gguf: Path,
    expert_profile: Path,
    seqs: List[Dict[str, object]],
    r_dump_out: Path,
    loop_adapter: Optional[Path] = None,
    loop_passes: int = 1,
    gpu_experts: str = "1500",
    expert_cache_device1: Optional[str] = None,
    cuda_visible_devices: Optional[str] = None,
    vram_reserve_mib: int = 800,
    pool_workers: Optional[int] = None,
    ready_timeout_s: float = 300.0,
    req_timeout_s: float = 180.0,
) -> Path:
    """Invoke external `strata.exe --serve` with STRATA_PREFILL_DUMP_R_ALL to dump BF16 final R.
    Writes to a temp file and atomically replaces `r_dump_out` ONLY after all sequences succeed
    and `strata.exe` exits with code 0; guarded by per-phase watchdog timers."""
    r_dump_abs = r_dump_out.resolve()
    r_dump_abs.parent.mkdir(parents=True, exist_ok=True)
    fd_tmp, tmp_name = tempfile.mkstemp(prefix=f".{r_dump_abs.name}.", suffix=".tmp", dir=str(r_dump_abs.parent))
    os.close(fd_tmp)
    tmp_dump = Path(tmp_name)
    tmp_dump.unlink(missing_ok=True)  # Let strata.exe create fresh file from offset 0
    err_path = Path(f"{r_dump_abs}.stderr.txt")

    cmd = [
        str(strata_exe.resolve()), "--serve",
        "--pack", str(pack_dir.resolve()),
        "--native", str(trunk_gguf.resolve()),
        "--native-dense-gguf", str(trunk_gguf.resolve()),
        "--ple-gguf", str(ple_gguf.resolve()),
        "--expert-profile", str(expert_profile.resolve()),
        "--expert-cache", str(gpu_experts),
        "--spec", "2",
        "--vram-reserve-mib", str(vram_reserve_mib),
        "--adapt-every", "100000",
        "--pcie-frac", "0",
        "--suffix-draft", "0",
        "--prompt-cache", "0",
        "--ple-io", "direct",
        "--kv", "fp16",
        "--max-context", "2048",
        "--prefill", "512",
    ]
    if expert_cache_device1:
        cmd += ["--expert-cache-device1", str(expert_cache_device1)]
    if pool_workers is not None:
        cmd += ["--pool-workers", str(pool_workers)]
    if loop_adapter is not None:
        cmd += ["--loop-adapter", str(loop_adapter.resolve()), "--loop-passes", "2", "--loop-coda", "universal"]

    env = dict(os.environ)
    env.update({
        "CUDA_DEVICE_ORDER": "PCI_BUS_ID",
        "STRATA_ROUTE_TAIL_SKIP": "0",
        "STRATA_PREFILL_CPU_SHARE": "0",
        "STRATA_PREFILL_DUMP_R_ALL": str(tmp_dump),
    })
    if cuda_visible_devices is not None:
        env["CUDA_VISIBLE_DEVICES"] = str(cuda_visible_devices)

    t0 = time.monotonic()
    timed_out_phase: List[str] = []

    def _run_with_watchdog(proc: subprocess.Popen, phase: str, timeout_s: float, fn):
        def _kill():
            timed_out_phase.append(phase)
            try:
                proc.kill()
            except OSError:
                pass

        timer = threading.Timer(timeout_s, _kill)
        timer.daemon = True
        timer.start()
        try:
            return fn()
        finally:
            timer.cancel()

    try:
        with err_path.open("w", encoding="utf-8") as ef:
            p = subprocess.Popen(
                cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=ef,
                text=True, cwd=str(strata_terminal.resolve()), env=env, bufsize=1,
            )
            try:
                def _wait_ready() -> bool:
                    assert p.stdout is not None
                    for ln in p.stdout:
                        if ln.startswith("READY"):
                            return True
                    return False

                ready = _run_with_watchdog(p, "READY", ready_timeout_s, _wait_ready)
                if timed_out_phase:
                    raise TimeoutError(f"strata.exe timed out during {timed_out_phase[0]} ({ready_timeout_s}s); see {err_path}")
                if not ready:
                    rc = p.wait(timeout=30)
                    raise RuntimeError(f"strata.exe failed before READY (rc={rc}); see {err_path}")

                lp_prefix = f"loop_passes={loop_passes} " if loop_adapter is not None else ""
                for i, s in enumerate(seqs):
                    assert p.stdin is not None and p.stdout is not None
                    p.stdin.write(f"GEN 1 {lp_prefix}{','.join(map(str, s['ids']))}\n")
                    p.stdin.flush()

                    def _wait_done() -> str:
                        assert p.stdout is not None
                        for ln in p.stdout:
                            if ln.startswith(("DONE", "ERR")):
                                return ln.strip()
                        return ""

                    done = _run_with_watchdog(p, f"GEN:{s['doc_id']}", req_timeout_s, _wait_done)
                    if timed_out_phase:
                        raise TimeoutError(
                            f"strata.exe timed out during {timed_out_phase[0]} ({req_timeout_s}s); see {err_path}"
                        )
                    if not done.startswith("DONE"):
                        raise RuntimeError(f"Sequence {s['doc_id']} failed: {done}")
                    if (i + 1) % 10 == 0 or i + 1 == len(seqs):
                        print(f"  [extract lp={loop_passes}] {i + 1}/{len(seqs)} ({s['doc_id']})", flush=True)

                assert p.stdin is not None
                p.stdin.write("QUIT\n")
                p.stdin.flush()
                rc = p.wait(timeout=60)
                if rc != 0:
                    raise RuntimeError(f"strata.exe exited with non-zero code {rc} after QUIT; see {err_path}")
            finally:
                if p.poll() is None:
                    p.kill()
                    try:
                        p.wait(timeout=15)
                    except subprocess.TimeoutExpired:
                        pass
                for stream in (p.stdin, p.stdout):
                    if stream is not None:
                        try:
                            stream.close()
                        except OSError:
                            pass

        if not tmp_dump.exists() or tmp_dump.stat().st_size == 0:
            raise RuntimeError(f"Expected non-empty R dump at {tmp_dump} after strata.exe extraction")
        os.replace(tmp_dump, r_dump_abs)
    except Exception:
        tmp_dump.unlink(missing_ok=True)
        raise

    print(f"  [extract lp={loop_passes}] done in {time.monotonic() - t0:.1f}s -> {r_dump_abs} ({r_dump_abs.stat().st_size:,} B)", flush=True)
    return r_dump_abs


def assign_stratified_group_folds(grps: np.ndarray, y: np.ndarray, n_folds: int = 5) -> np.ndarray:
    unique_grps = np.unique(grps)
    pos_grps = [int(g) for g in unique_grps if np.any(y[grps == g] == 1)]
    neg_grps = [int(g) for g in unique_grps if not np.any(y[grps == g] == 1)]
    g2f: Dict[int, int] = {}
    for i, g in enumerate(pos_grps):
        g2f[g] = i % n_folds
    for i, g in enumerate(neg_grps):
        g2f[g] = i % n_folds
    return np.array([g2f[int(g)] for g in grps], dtype=np.int32)


def _bucket_stats(vals: np.ndarray, bkts: np.ndarray) -> Dict[str, Dict[str, float]]:
    out: Dict[str, Dict[str, float]] = {}
    for b in sorted(set(bkts)):
        v = vals[bkts == b]
        out[str(b)] = {
            "count": int(len(v)),
            "mean": round(float(np.mean(v)), 4),
            "std": round(float(np.std(v)), 4),
            "p05": round(float(np.percentile(v, 5)), 4),
            "p50": round(float(np.percentile(v, 50)), 4),
            "p95": round(float(np.percentile(v, 95)), 4),
        }
    return out


DEFAULT_MIN_AUROC_JA_VS_THINK = 0.99
DEFAULT_MAX_CODE_IN_JA_P95 = 0.50
DEFAULT_MAX_JA_PASS_DIFF_MEDIAN = 0.05


def _solve_from_gram(G_base: np.ndarray, G_diff: Optional[np.ndarray], rhs: np.ndarray, lam: float, gam: float) -> np.ndarray:
    G = G_base.copy()
    if G_diff is not None and gam > 0.0:
        G += float(gam) * G_diff
    G[np.diag_indices_from(G)] += float(lam)
    a = np.linalg.solve(G, rhs).astype(np.float32)
    if not np.isfinite(a).all():
        raise ValueError("Non-finite probe vector solved from Gram matrix")
    return a


def fit_and_evaluate_probe(
    H1_all: np.ndarray,
    H2_all: Optional[np.ndarray],
    labels_all: np.ndarray,
    weights_all: np.ndarray,
    buckets_all: np.ndarray,
    groups_all: np.ndarray,
    *,
    lam_grid: Sequence[float] = (3e3, 1e4, 3e4, 1e5, 3e5, 1e6),
    gamma_grid: Sequence[float] = (0.0, 2.0, 8.0, 32.0),
    n_folds: int = 5,
    run_nested_cv: bool = True,
    min_auroc_ja_vs_think: float = DEFAULT_MIN_AUROC_JA_VS_THINK,
    max_code_in_ja_p95: float = DEFAULT_MAX_CODE_IN_JA_P95,
    max_ja_pass_diff_median: float = DEFAULT_MAX_JA_PASS_DIFF_MEDIAN,
) -> Dict[str, object]:
    """Run document-grouped CV (plus unbiased nested outer CV with fold-local calibration)
    for single-pass or Paired Loop-Invariant Ridge, compute channel moments (`h_sq_mean`,
    `h_ja_mean`), and evaluate explicit acceptance gates."""
    keep = labels_all >= 0.0
    if not np.any(keep):
        raise ValueError("No labeled rows (labels_all >= 0.0) available for probe fitting")
    H1 = np.asarray(H1_all[keep], dtype=np.float32)
    H2 = np.asarray(H2_all[keep], dtype=np.float32) if H2_all is not None else None
    y = np.asarray(labels_all[keep], dtype=np.float32)
    w = np.asarray(weights_all[keep], dtype=np.float32)
    bkts = buckets_all[keep]
    grps = groups_all[keep]

    if not (np.isfinite(H1).all() and np.isfinite(y).all() and np.isfinite(w).all()):
        raise ValueError("Non-finite values in H1/y/w passed to fit_and_evaluate_probe")
    if H2 is not None and not np.isfinite(H2).all():
        raise ValueError("Non-finite values in H2 passed to fit_and_evaluate_probe")
    if float(np.min(w)) < 0.0:
        raise ValueError(f"Negative sample weights passed to fit_and_evaluate_probe (min={float(np.min(w))})")

    m_ja = bkts == "ja_final_ans"
    m_think = bkts == "en_think"
    m_code_in_ja = bkts == "code_in_ja"
    if not np.any(m_ja):
        raise ValueError("Required bucket 'ja_final_ans' is missing or empty")
    if not np.any(m_think):
        raise ValueError("Required bucket 'en_think' is missing or empty")
    m_think_vs_ja = m_ja | m_think

    unique_grps = np.unique(grps)
    eff_folds = min(int(n_folds), len(unique_grps))
    if eff_folds < 2:
        raise ValueError(f"Need at least 2 document groups for grouped CV (got {len(unique_grps)})")
    folds = assign_stratified_group_folds(grps, y, n_folds=eff_folds)

    # Channel second moment E[h_j^2] across all prefill rows (for weighted Q6_K re-quantization)
    h1_sq = np.mean(H1_all.astype(np.float64) ** 2, axis=0)
    if H2_all is not None:
        h2_sq = np.mean(H2_all.astype(np.float64) ** 2, axis=0)
        h_sq_mean = (0.5 * (h1_sq + h2_sq)).astype(np.float32)
        h_ja_mean = (0.5 * (np.mean(H1[m_ja].astype(np.float64), axis=0) + np.mean(H2[m_ja].astype(np.float64), axis=0))).astype(np.float32)
    else:
        h_sq_mean = h1_sq.astype(np.float32)
        h_ja_mean = np.mean(H1[m_ja].astype(np.float64), axis=0).astype(np.float32)

    # Precompute additive per-fold Gram matrices in float64 (zero recomputation across grid & nested CV)
    H1_64 = H1.astype(np.float64)
    H2_64 = H2.astype(np.float64) if H2 is not None else None
    y64 = y.astype(np.float64)
    sw = np.sqrt(w.astype(np.float64))
    G_base_folds: List[np.ndarray] = []
    G_diff_folds: Optional[List[np.ndarray]] = [] if H2_64 is not None else None
    rhs_folds: List[np.ndarray] = []
    for f in range(eff_folds):
        mf = folds == f
        H1w = H1_64[mf] * sw[mf, None]
        yw = y64[mf] * sw[mf]
        Gb = H1w.T @ H1w
        rb = H1w.T @ yw
        if H2_64 is not None and G_diff_folds is not None:
            H2w = H2_64[mf] * sw[mf, None]
            Gb += H2w.T @ H2w
            rb += H2w.T @ yw
            Dw = (H2_64[mf] - H1_64[mf]) * sw[mf, None]
            G_diff_folds.append(Dw.T @ Dw)
        G_base_folds.append(Gb)
        rhs_folds.append(rb)

    eff_gammas = tuple(gamma_grid) if H2 is not None else (0.0,)

    def _eval_grid_on_folds(active_folds: Sequence[int]) -> Tuple[List[Dict[str, object]], Dict[str, object]]:
        sub_mask = np.isin(folds, list(active_folds))
        grid_rows: List[Dict[str, object]] = []
        best_e: Optional[Dict[str, object]] = None
        best_k: Optional[Tuple[float, ...]] = None
        for lam in lam_grid:
            for gam in eff_gammas:
                oof1 = np.zeros(len(y), dtype=np.float32)
                oof2 = np.zeros(len(y), dtype=np.float32) if H2 is not None else None
                oof1_foldcal = np.zeros(len(y), dtype=np.float32)
                oof2_foldcal = np.zeros(len(y), dtype=np.float32) if H2 is not None else None
                for f in active_folds:
                    va = folds == f
                    tr_folds = [k for k in active_folds if k != f]
                    Gb = sum(G_base_folds[k] for k in tr_folds)
                    Gd = sum(G_diff_folds[k] for k in tr_folds) if G_diff_folds is not None else None
                    rb = sum(rhs_folds[k] for k in tr_folds)
                    a_f = _solve_from_gram(Gb, Gd, rb, float(lam), float(gam))
                    tr_ja = np.isin(folds, tr_folds) & m_ja
                    tr_ja_mean = float(np.mean(H1[tr_ja] @ a_f)) if np.any(tr_ja) else 1.0
                    c_f = 1.0 / max(tr_ja_mean, 0.1)
                    s1 = H1[va] @ a_f
                    oof1[va] = s1
                    oof1_foldcal[va] = s1 * np.float32(c_f)
                    if H2 is not None and oof2 is not None and oof2_foldcal is not None:
                        s2 = H2[va] @ a_f
                        oof2[va] = s2
                        oof2_foldcal[va] = s2 * np.float32(c_f)

                sm = sub_mask
                pos_raw_mean = float(np.mean(oof1[sm & (y == 1)]))
                ja_raw_mean = float(np.mean(oof1[sm & m_ja]))
                cal_scale = 1.0 / max(ja_raw_mean, 0.1)
                auc1_all = roc_auc(y[sm], oof1_foldcal[sm])
                auc1_jt = roc_auc(y[sm & m_think_vs_ja], oof1_foldcal[sm & m_think_vs_ja])
                has_code = bool(np.any(sm & m_code_in_ja))
                code_p95_1 = float(np.percentile(oof1_foldcal[sm & m_code_in_ja], 95)) if has_code else float("nan")
                think_p95_1 = float(np.percentile(oof1_foldcal[sm & m_think], 95))

                entry: Dict[str, object] = {
                    "lambda": float(lam),
                    "gamma": float(gam),
                    "pos_raw_mean": round(pos_raw_mean, 4),
                    "cal_scale": round(cal_scale, 4),
                    "lp1_oof_auroc_all": round(auc1_all, 6),
                    "lp1_oof_auroc_ja_vs_think": round(auc1_jt, 6),
                    "lp1_code_in_ja_p95": round(code_p95_1, 4) if has_code else None,
                    "lp1_en_think_p95": round(think_p95_1, 4),
                }
                if oof2 is not None and oof2_foldcal is not None:
                    auc2_all = roc_auc(y[sm], oof2_foldcal[sm])
                    auc2_jt = roc_auc(y[sm & m_think_vs_ja], oof2_foldcal[sm & m_think_vs_ja])
                    code_p95_2 = float(np.percentile(oof2_foldcal[sm & m_code_in_ja], 95)) if has_code else float("nan")
                    diff_ja_med = float(np.median(np.abs(oof2_foldcal[sm & m_ja] - oof1_foldcal[sm & m_ja])))
                    diff_all_p95 = float(np.percentile(np.abs(oof2_foldcal[sm] - oof1_foldcal[sm]), 95))
                    entry.update({
                        "lp2_oof_auroc_all": round(auc2_all, 6),
                        "lp2_oof_auroc_ja_vs_think": round(auc2_jt, 6),
                        "lp2_code_in_ja_p95": round(code_p95_2, 4) if has_code else None,
                        "ja_pass_diff_median": round(diff_ja_med, 4),
                        "all_pass_diff_p95": round(diff_all_p95, 4),
                    })
                    min_auc = min(auc1_all, auc2_all)
                    max_code_p95 = max(code_p95_1, code_p95_2) if has_code else 0.0
                    score_key = (round(min_auc, 4), -round(diff_ja_med, 3), -round(max_code_p95, 3))
                else:
                    eff_cp95 = code_p95_1 if has_code else 0.0
                    score_key = (round(auc1_all, 4), -round(eff_cp95, 3), -round(abs(think_p95_1), 3))

                grid_rows.append(entry)
                if pos_raw_mean >= 0.55 and (best_k is None or score_key > best_k):
                    best_k = score_key
                    best_e = entry

        if best_e is None:
            max_prm = max((float(r["pos_raw_mean"]) for r in grid_rows), default=float("nan"))
            raise ValueError(
                f"No (lambda, gamma) candidate satisfied pos_raw_mean >= 0.55 (best pos_raw_mean={max_prm:.4f}); "
                "check R dump alignment, labels, and lambda grid."
            )
        return grid_rows, best_e

    all_fold_ids = list(range(eff_folds))
    cv_grid, best_entry = _eval_grid_on_folds(all_fold_ids)

    best_lam = float(best_entry["lambda"])
    best_gam = float(best_entry["gamma"])
    Gb_all = sum(G_base_folds)
    Gd_all = sum(G_diff_folds) if G_diff_folds is not None else None
    rb_all = sum(rhs_folds)
    a_raw = _solve_from_gram(Gb_all, Gd_all, rb_all, best_lam, best_gam)

    # Final OOF predictions for best (lam, gamma) with strict fold-local calibration
    oof1_raw = np.zeros(len(y), dtype=np.float32)
    oof1_cal = np.zeros(len(y), dtype=np.float32)
    oof2_raw = np.zeros(len(y), dtype=np.float32) if H2 is not None else None
    oof2_cal = np.zeros(len(y), dtype=np.float32) if H2 is not None else None
    for f in all_fold_ids:
        va = folds == f
        tr_folds = [k for k in all_fold_ids if k != f]
        Gb = sum(G_base_folds[k] for k in tr_folds)
        Gd = sum(G_diff_folds[k] for k in tr_folds) if G_diff_folds is not None else None
        rb = sum(rhs_folds[k] for k in tr_folds)
        af = _solve_from_gram(Gb, Gd, rb, best_lam, best_gam)
        tr_ja = np.isin(folds, tr_folds) & m_ja
        c_f = 1.0 / max(float(np.mean(H1[tr_ja] @ af)), 0.1)
        s1 = H1[va] @ af
        oof1_raw[va] = s1
        oof1_cal[va] = s1 * np.float32(c_f)
        if H2 is not None and oof2_raw is not None and oof2_cal is not None:
            s2 = H2[va] @ af
            oof2_raw[va] = s2
            oof2_cal[va] = s2 * np.float32(c_f)

    # Global deployment calibration scale derived from OOF JA mean (using both passes when paired)
    if H2 is not None and oof2_raw is not None:
        ja_oof_mean = 0.5 * (float(np.mean(oof1_raw[m_ja])) + float(np.mean(oof2_raw[m_ja])))
    else:
        ja_oof_mean = float(np.mean(oof1_raw[m_ja]))
    cal_scale = 1.0 / max(ja_oof_mean, 0.1)
    a_ja = (a_raw * np.float32(cal_scale)).astype(np.float32)

    # Unbiased outer nested-CV evaluation (model selection & calibration strictly inside inner folds)
    nested_report: Optional[Dict[str, object]] = None
    if run_nested_cv and eff_folds >= 3:
        nest1 = np.zeros(len(y), dtype=np.float32)
        nest2 = np.zeros(len(y), dtype=np.float32) if H2 is not None else None
        chosen_per_fold: List[Dict[str, float]] = []
        for f in all_fold_ids:
            inner_folds = [k for k in all_fold_ids if k != f]
            _, inner_best = _eval_grid_on_folds(inner_folds)
            ilam = float(inner_best["lambda"])
            igam = float(inner_best["gamma"])
            Gb = sum(G_base_folds[k] for k in inner_folds)
            Gd = sum(G_diff_folds[k] for k in inner_folds) if G_diff_folds is not None else None
            rb = sum(rhs_folds[k] for k in inner_folds)
            af = _solve_from_gram(Gb, Gd, rb, ilam, igam)
            c_in = float(inner_best["cal_scale"])
            va = folds == f
            nest1[va] = (H1[va] @ af) * np.float32(c_in)
            if H2 is not None and nest2 is not None:
                nest2[va] = (H2[va] @ af) * np.float32(c_in)
            chosen_per_fold.append({"fold": float(f), "lambda": ilam, "gamma": igam, "cal_scale": c_in})
        nested_report = {
            "lp1_auroc_all": round(roc_auc(y, nest1), 6),
            "lp1_auroc_ja_vs_think": round(roc_auc(y[m_think_vs_ja], nest1[m_think_vs_ja]), 6),
            "lp1_buckets": _bucket_stats(nest1, bkts),
            "chosen_per_fold": chosen_per_fold,
        }
        if nest2 is not None:
            nested_report.update({
                "lp2_auroc_all": round(roc_auc(y, nest2), 6),
                "lp2_auroc_ja_vs_think": round(roc_auc(y[m_think_vs_ja], nest2[m_think_vs_ja]), 6),
                "lp2_buckets": _bucket_stats(nest2, bkts),
                "ja_pass_diff_median": round(float(np.median(np.abs(nest2[m_ja] - nest1[m_ja]))), 4),
            })

    lp1_auroc_jt = roc_auc(y[m_think_vs_ja], oof1_cal[m_think_vs_ja])
    lp1_code_p95 = float(np.percentile(oof1_cal[m_code_in_ja], 95)) if np.any(m_code_in_ja) else None
    report: Dict[str, object] = {
        "dim": int(H1.shape[1]),
        "paired_loop_invariant": H2 is not None,
        "num_labeled_tokens": int(len(y)),
        "num_pos": int(np.sum(y == 1)),
        "num_neg": int(np.sum(y == 0)),
        "num_groups": int(len(unique_grps)),
        "n_folds": eff_folds,
        "best_lambda": best_lam,
        "best_gamma": best_gam,
        "cal_scale": round(cal_scale, 4),
        "a_ja_l2_norm": round(float(np.linalg.norm(a_ja)), 6),
        "h_sq_mean_p50": round(float(np.median(h_sq_mean)), 4),
        "h_sq_mean_max": round(float(np.max(h_sq_mean)), 4),
        "lp1_oof_auroc_all": round(roc_auc(y, oof1_cal), 6),
        "lp1_oof_auroc_ja_vs_think": round(lp1_auroc_jt, 6),
        "lp1_oof_buckets": _bucket_stats(oof1_cal, bkts),
        "nested_cv": nested_report,
        "cv_grid": cv_grid,
    }

    gate_checks: Dict[str, object] = {
        "lp1_auroc_ja_vs_think_ok": lp1_auroc_jt >= min_auroc_ja_vs_think,
        "lp1_code_in_ja_p95_ok": (lp1_code_p95 <= max_code_in_ja_p95) if lp1_code_p95 is not None else True,
    }

    if H2 is not None and oof2_cal is not None:
        lp2_auroc_jt = roc_auc(y[m_think_vs_ja], oof2_cal[m_think_vs_ja])
        lp2_code_p95 = float(np.percentile(oof2_cal[m_code_in_ja], 95)) if np.any(m_code_in_ja) else None
        ja_pass_diff = float(np.median(np.abs(oof2_cal[m_ja] - oof1_cal[m_ja])))
        # Option-2B single-pass ablation uses 0.5 * best_lam to match single-pass data term scale
        lam_single = 0.5 * best_lam
        a_only1 = fit_paired_loop_invariant_ridge(H1, None, y, w, lam_single, 0.0)
        a_only2 = fit_paired_loop_invariant_ridge(H2, None, y, w, lam_single, 0.0)
        cos_1_2 = float(np.dot(a_only1, a_only2) / max(float(np.linalg.norm(a_only1) * np.linalg.norm(a_only2)), 1e-8))
        oof_1on2 = np.zeros(len(y), dtype=np.float32)
        oof_2on1 = np.zeros(len(y), dtype=np.float32)
        oof_2on2 = np.zeros(len(y), dtype=np.float32)
        for f in all_fold_ids:
            tr = folds != f
            va = folds == f
            f1 = fit_paired_loop_invariant_ridge(H1[tr], None, y[tr], w[tr], lam_single, 0.0)
            f2 = fit_paired_loop_invariant_ridge(H2[tr], None, y[tr], w[tr], lam_single, 0.0)
            oof_1on2[va] = H2[va] @ f1
            oof_2on1[va] = H1[va] @ f2
            oof_2on2[va] = H2[va] @ f2
        report.update({
            "lp2_oof_auroc_all": round(roc_auc(y, oof2_cal), 6),
            "lp2_oof_auroc_ja_vs_think": round(lp2_auroc_jt, 6),
            "lp2_oof_buckets": _bucket_stats(oof2_cal, bkts),
            "ja_pass_diff_median": round(ja_pass_diff, 4),
            "all_pass_diff_p95": round(float(np.percentile(np.abs(oof2_cal - oof1_cal), 95)), 4),
            "ablation_2b": {
                "single_pass_lambda": lam_single,
                "cos_a_lp1_vs_a_lp2": round(cos_1_2, 6),
                "lp1_only_on_lp2_auroc": round(roc_auc(y, oof_1on2), 6),
                "lp2_only_on_lp1_auroc": round(roc_auc(y, oof_2on1), 6),
                "lp2_only_on_lp2_auroc": round(roc_auc(y, oof_2on2), 6),
            },
        })
        gate_checks.update({
            "lp2_auroc_ja_vs_think_ok": lp2_auroc_jt >= min_auroc_ja_vs_think,
            "lp2_code_in_ja_p95_ok": (lp2_code_p95 <= max_code_in_ja_p95) if lp2_code_p95 is not None else True,
            "ja_pass_diff_median_ok": ja_pass_diff <= max_ja_pass_diff_median,
        })

    gate_checks["thresholds"] = {
        "min_auroc_ja_vs_think": min_auroc_ja_vs_think,
        "max_code_in_ja_p95": max_code_in_ja_p95,
        "max_ja_pass_diff_median": max_ja_pass_diff_median,
    }
    gate_checks["all_passed"] = all(v for k, v in gate_checks.items() if k.endswith("_ok"))
    report["gates"] = gate_checks

    return {
        "a_ja": a_ja,
        "a_raw": a_raw,
        "h_sq_mean": h_sq_mean,
        "h_ja_mean": h_ja_mean,
        "cal_scale": cal_scale,
        "best_lambda": best_lam,
        "best_gamma": best_gam,
        "report": report,
    }


def probe_artifact_paths(out_prefix: Path) -> Tuple[Path, Path, Path]:
    """Derive `.npz`, `.bin`, and `_report.json` output paths without clobbering dotted prefixes
    (e.g. `probe.v2` -> `probe.v2.npz`, `probe.v2.bin`, `probe.v2_report.json`)."""
    raw = str(out_prefix)
    for ext in (".npz", ".bin"):
        if raw.lower().endswith(ext):
            raw = raw[: -len(ext)]
            break
    base = Path(raw)
    return Path(f"{base}.npz"), Path(f"{base}.bin"), Path(f"{base}_report.json")


def save_probe_artifacts(
    out_prefix: Path,
    fit_res: Dict[str, object],
    provenance: Dict[str, object],
) -> Dict[str, str]:
    """Write `.bin`, `.npz`, and `_report.json` transactionally: stage & validate all 3 temp
    files (including strict `allow_nan=False` JSON serialization) before any `os.replace`."""
    npz_path, bin_path, rep_path = probe_artifact_paths(out_prefix)
    npz_path.parent.mkdir(parents=True, exist_ok=True)

    a_ja = np.ascontiguousarray(fit_res["a_ja"], dtype="<f4")
    a_raw = np.ascontiguousarray(fit_res["a_raw"], dtype="<f4")
    h_sq_mean = np.ascontiguousarray(fit_res["h_sq_mean"], dtype="<f4")
    h_ja_mean = (
        np.ascontiguousarray(fit_res["h_ja_mean"], dtype="<f4")
        if fit_res.get("h_ja_mean") is not None
        else None
    )

    full_prov = dict(provenance)
    full_prov.setdefault("best_lambda", float(fit_res["best_lambda"]))
    full_prov.setdefault("best_gamma", float(fit_res["best_gamma"]))
    full_prov.setdefault("cal_scale", float(fit_res["cal_scale"]))
    meta_str = json.dumps(full_prov, ensure_ascii=False, sort_keys=True, allow_nan=False)

    tmp_b: Optional[Path] = None
    tmp_n: Optional[Path] = None
    tmp_r: Optional[Path] = None
    try:
        # 1. Stage .bin
        fd_b, p_b = tempfile.mkstemp(prefix=f".{bin_path.name}.", suffix=".tmp", dir=str(bin_path.parent))
        tmp_b = Path(p_b)
        with os.fdopen(fd_b, "wb") as f:
            f.write(a_ja.tobytes())
            f.flush()
            os.fsync(f.fileno())

        # 2. Stage .npz
        fd_n, p_n = tempfile.mkstemp(prefix=f".{npz_path.name}.", suffix=".tmp", dir=str(npz_path.parent))
        os.close(fd_n)
        tmp_n = Path(p_n)
        npz_kwargs = dict(
            a_ja=a_ja,
            a_raw=a_raw,
            h_sq_mean=h_sq_mean,
            cal_scale=np.float32(fit_res["cal_scale"]),
            best_lambda=np.float64(fit_res["best_lambda"]),
            best_gamma=np.float64(fit_res["best_gamma"]),
            probe_meta_json=np.array(meta_str),
        )
        if h_ja_mean is not None:
            npz_kwargs["h_ja_mean"] = h_ja_mean
        with tmp_n.open("wb") as f:
            np.savez(f, **npz_kwargs)
            f.flush()
            os.fsync(f.fileno())

        # 3. Validate & stage _report.json BEFORE publishing ANY output
        full_report = {**fit_res["report"], "provenance": full_prov}  # type: ignore[dict-item]
        full_report["outputs"] = {
            "npz": str(npz_path),
            "npz_sha256": _sha256_file(tmp_n),
            "bin": str(bin_path),
            "bin_sha256": _sha256_file(tmp_b),
        }
        report_text = json.dumps(full_report, ensure_ascii=False, indent=2, allow_nan=False)
        fd_r, p_r = tempfile.mkstemp(prefix=f".{rep_path.name}.", suffix=".tmp", dir=str(rep_path.parent))
        tmp_r = Path(p_r)
        with os.fdopen(fd_r, "w", encoding="utf-8", newline="\n") as f:
            f.write(report_text)
            f.flush()
            os.fsync(f.fileno())

        # 4. Commit all 3 atomically after validation succeeds
        os.replace(tmp_b, bin_path)
        tmp_b = None
        os.replace(tmp_n, npz_path)
        tmp_n = None
        os.replace(tmp_r, rep_path)
        tmp_r = None
    finally:
        for t in (tmp_b, tmp_n, tmp_r):
            if t is not None:
                t.unlink(missing_ok=True)

    return {"npz": str(npz_path), "bin": str(bin_path), "report": str(rep_path)}


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(
        description="Extract Qwen4 output_hc hidden states and train calibrated Ridge Japanese-prose probes."
    )
    ap.add_argument("--gguf", required=True, type=Path, help="Source Qwen4 GGUF containing output_hc_{norm,down,up}.weight")
    ap.add_argument("--out-prefix", required=True, type=Path, help="Output prefix (writes .npz, .bin, _report.json)")
    ap.add_argument(
        "--calib-json",
        type=Path,
        default=_REPO_ROOT / "head" / "calibration_ja_cond_v1.json",
        help="Calibration JSON path",
    )
    ap.add_argument(
        "--cvec-json",
        type=Path,
        default=_REPO_ROOT / "cvec" / "contrastive_ja_v1.json",
        help="Contrastive JA prose corpus JSON path",
    )
    ap.add_argument("--tokenizer-dir", required=True, type=Path, help="Tokenizer dir containing vocab.json, merges.txt, token_type.json")
    ap.add_argument("--strata-terminal", required=True, type=Path, help="Path to Strata terminal directory (for tokenizer / extraction)")
    # Offline mode inputs
    ap.add_argument("--r-dump-lp1", type=Path, default=None, help="Existing BF16 R_all dump for loop_passes=1")
    ap.add_argument("--r-dump-lp2", type=Path, default=None, help="Optional existing BF16 R_all dump for loop_passes=2")
    # Online extraction via strata.exe
    ap.add_argument("--extract", action="store_true", help="Run strata.exe to extract R_all dumps before fitting")
    ap.add_argument("--strata-exe", type=Path, default=None, help="Path to strata.exe (required with --extract)")
    ap.add_argument("--pack", type=Path, default=None, help="Strata pack dir (required with --extract)")
    ap.add_argument("--ple-gguf", type=Path, default=None, help="PLE GGUF path (required with --extract)")
    ap.add_argument("--expert-profile", type=Path, default=None, help="Expert profile bin (required with --extract)")
    ap.add_argument("--loop-adapter", type=Path, default=None, help="Optional Loop safetensors to extract paired lp=1 & lp=2")
    ap.add_argument("--dump-dir", type=Path, default=None, help="Directory for extracted BF16 R dumps")
    ap.add_argument("--code-in-ja-weight", type=float, default=8.0, help="Negative weight for code_in_ja bucket (default: 8.0)")
    ap.add_argument("--n-streams", type=int, default=4, help="Hyper-connection stream count (default: 4)")
    ap.add_argument("--gpu-experts", default="1500")
    ap.add_argument("--expert-cache-device1", default=None, help="Optional --expert-cache-device1 argument for multi-GPU Strata")
    ap.add_argument("--cuda-visible-devices", default=None, help="Optional CUDA_VISIBLE_DEVICES override (default: inherit env)")
    ap.add_argument("--pool-workers", type=int, default=None, help="Optional --pool-workers override for Strata")
    ap.add_argument("--no-nested-cv", action="store_true", help="Skip outer nested-CV diagnostic (faster on huge grids)")
    ap.add_argument("--min-auroc", type=float, default=DEFAULT_MIN_AUROC_JA_VS_THINK)
    ap.add_argument("--max-code-p95", type=float, default=DEFAULT_MAX_CODE_IN_JA_P95)
    ap.add_argument("--max-ja-pass-diff", type=float, default=DEFAULT_MAX_JA_PASS_DIFF_MEDIAN)
    ap.add_argument("--enforce-gates", action="store_true", help="Exit non-zero and skip saving if any acceptance gate fails")
    args = ap.parse_args(argv)

    if args.extract and (args.r_dump_lp1 is not None or args.r_dump_lp2 is not None):
        ap.error("--extract cannot be combined with pre-existing --r-dump-lp1 / --r-dump-lp2.")
    if not args.extract and args.r_dump_lp1 is None:
        ap.error("Provide --r-dump-lp1 or pass --extract.")
    if args.r_dump_lp1 is not None and args.r_dump_lp2 is not None and plh._paths_collide(args.r_dump_lp1, args.r_dump_lp2):
        raise ValueError(f"--r-dump-lp1 and --r-dump-lp2 refer to the same file: {args.r_dump_lp1}")

    npz_path, bin_path, rep_path = probe_artifact_paths(args.out_prefix)
    r1_path = args.r_dump_lp1
    r2_path = args.r_dump_lp2
    derived_outputs: List[Optional[Path]] = [npz_path, bin_path, rep_path]
    if args.extract:
        for req_name, req_val in (
            ("--strata-exe", args.strata_exe),
            ("--pack", args.pack),
            ("--ple-gguf", args.ple_gguf),
            ("--expert-profile", args.expert_profile),
        ):
            if req_val is None:
                ap.error(f"{req_name} is required when --extract is set")
        ddir = args.dump_dir if args.dump_dir is not None else npz_path.parent
        r1_path = ddir / f"{args.out_prefix.name}_r_lp1.bf16"
        derived_outputs.append(r1_path)
        if args.loop_adapter is not None:
            r2_path = ddir / f"{args.out_prefix.name}_r_lp2.bf16"
            derived_outputs.append(r2_path)

    # Preflight collision check across ALL inputs and ALL derived outputs before touching disk
    plh._assert_distinct_paths(
        [
            args.gguf, args.calib_json, args.cvec_json,
            args.r_dump_lp1, args.r_dump_lp2,
            args.strata_exe, args.ple_gguf, args.expert_profile, args.loop_adapter,
        ],
        derived_outputs,
    )

    tok = load_strata_tokenizer(args.strata_terminal, args.tokenizer_dir)
    seqs = build_labeled_sequences(
        tok, args.calib_json, args.cvec_json, code_in_ja_weight=args.code_in_ja_weight
    )
    expected_rows = sum(len(s["ids"]) - 1 for s in seqs)
    seq_manifest_sha256 = hashlib.sha256(
        json.dumps([[s["doc_id"], s["ids"]] for s in seqs], separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    print(f"Prepared {len(seqs)} calibration docs, expected prefill rows={expected_rows}", flush=True)

    if args.extract:
        assert r1_path is not None
        extract_r_dump_via_strata(
            strata_exe=args.strata_exe,
            strata_terminal=args.strata_terminal,
            pack_dir=args.pack,
            trunk_gguf=args.gguf,
            ple_gguf=args.ple_gguf,
            expert_profile=args.expert_profile,
            seqs=seqs,
            r_dump_out=r1_path,
            loop_adapter=args.loop_adapter,
            loop_passes=1,
            gpu_experts=args.gpu_experts,
            expert_cache_device1=args.expert_cache_device1,
            cuda_visible_devices=args.cuda_visible_devices,
            pool_workers=args.pool_workers,
        )
        if args.loop_adapter is not None:
            assert r2_path is not None
            extract_r_dump_via_strata(
                strata_exe=args.strata_exe,
                strata_terminal=args.strata_terminal,
                pack_dir=args.pack,
                trunk_gguf=args.gguf,
                ple_gguf=args.ple_gguf,
                expert_profile=args.expert_profile,
                seqs=seqs,
                r_dump_out=r2_path,
                loop_adapter=args.loop_adapter,
                loop_passes=2,
                gpu_experts=args.gpu_experts,
                expert_cache_device1=args.expert_cache_device1,
                cuda_visible_devices=args.cuda_visible_devices,
                pool_workers=args.pool_workers,
            )

    assert r1_path is not None
    w_norm = load_gguf_tensor_f32(args.gguf, "output_hc_norm.weight")
    w_down = load_gguf_tensor_f32(args.gguf, "output_hc_down.weight")
    w_up = load_gguf_tensor_f32(args.gguf, "output_hc_up.weight")
    d = int(w_norm.size // args.n_streams)
    print(f"Loaded output_hc weights from {args.gguf.name} (d={d}, streams={args.n_streams})", flush=True)

    R1 = read_r_dump_bf16(r1_path, d=d, n_streams=args.n_streams, expected_rows=expected_rows)
    H1_all = compute_gr_read_batch(R1, w_norm, w_down, w_up, n_streams=args.n_streams)
    del R1

    H2_all = None
    if r2_path is not None:
        R2 = read_r_dump_bf16(r2_path, d=d, n_streams=args.n_streams, expected_rows=expected_rows)
        H2_all = compute_gr_read_batch(R2, w_norm, w_down, w_up, n_streams=args.n_streams)
        del R2

    labels_all = np.array([v for s in seqs for v in s["labels"]], dtype=np.float32)
    weights_all = np.array([v for s in seqs for v in s["weights"]], dtype=np.float32)
    buckets_all = np.array([v for s in seqs for v in s["buckets"]], dtype=object)
    groups_all = np.array([gi for gi, s in enumerate(seqs) for _ in s["labels"]], dtype=np.int32)

    fit_res = fit_and_evaluate_probe(
        H1_all, H2_all, labels_all, weights_all, buckets_all, groups_all,
        run_nested_cv=not args.no_nested_cv,
        min_auroc_ja_vs_think=args.min_auroc,
        max_code_in_ja_p95=args.max_code_p95,
        max_ja_pass_diff_median=args.max_ja_pass_diff,
    )

    gates_ok = bool(fit_res["report"]["gates"]["all_passed"])  # type: ignore[index]
    if args.enforce_gates and not gates_ok:
        print(json.dumps({"ok": False, "gates": fit_res["report"]["gates"]}, ensure_ascii=False, indent=2), flush=True)
        return 2

    out_w_info = plh.inspect_gguf_tensor(args.gguf, tensor_name="output.weight")
    provenance: Dict[str, object] = {
        "tool": "qwen4-ja-kit/head/extract_probe.py",
        "version": "0.5.0",
        "source_gguf_name": args.gguf.name,
        "source_gguf_size": int(args.gguf.stat().st_size),
        "architecture": out_w_info["architecture"],
        "dim": d,
        "n_vocab": int(out_w_info["ne1"]),
        "loop_modes": ["lp1", "lp2"] if H2_all is not None else ["lp1"],
        "code_in_ja_weight": args.code_in_ja_weight,
        "calib_json_sha256": _sha256_file(args.calib_json),
        "cvec_json_sha256": _sha256_file(args.cvec_json),
        "seq_manifest_sha256": seq_manifest_sha256,
        "r_dump_lp1_sha256": _sha256_file(r1_path),
    }
    if r2_path is not None:
        provenance["r_dump_lp2_sha256"] = _sha256_file(r2_path)
    saved = save_probe_artifacts(args.out_prefix, fit_res, provenance)
    print(json.dumps({"ok": True, "gates_passed": gates_ok, "saved": saved, "summary": {
        k: v for k, v in fit_res["report"].items() if k != "cv_grid"
    }}, ensure_ascii=False, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
