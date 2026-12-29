#!/usr/bin/env python3
"""Build training-free conditional Japanese LM heads (Strata standalone head, full-GGUF patch,
and llama.cpp Rank-1 LoRA) for Qwen4-35B-A3B using the 2048-d linear Japanese-prose probe `a_ja`.

Mathematical principle (Delta W_out = b_mask @ a_ja^T):
  - At the lm_head input h = gr_read(R) in R^2048, our 5-fold CV Ridge probe satisfies:
      a_ja . h ~= +1.00  during Japanese prose / Japanese final answers
      a_ja . h ~= +0.01  during English <think> spans (OOF AUROC = 0.99915)
      a_ja . h ~= -0.02  during standalone source code
      a_ja . h ~= +0.06  during explicit Chinese/Korean prompts
  - Mode A (`--extract-cond-head-gguf`, Strata `--native-head-gguf`, ~417 MB Q6_K):
      1. Hard-banned foreign-script/ZH rows -> strictly zeroed (`0x00` -> exact logit 0.0)
      2. Non-code English prose rows -> w'_i = w_i - alpha_i * a_ja (re-quantized to source type)
      3. All Japanese, programming keywords/identifiers (`snake_case`, `.py`, `-rf`, etc.),
         curated proper-noun tech coinages, ALL-CAPS acronyms, digits, punctuation, incomplete
         UTF-8, and special tokens -> 100% BIT-IDENTICAL untouched source bytes!
  - Mode B (`--out-full-gguf`, llama.cpp / Ollama / LM Studio full/shard GGUF):
      Stream-copies the source GGUF verbatim while applying the exact same conditional `output.weight`
      editing to the output file (never modifies source; supports Q6_K, Q8_0, F32, F16, BF16).
  - Mode C (`--export-lora-gguf`, llama.cpp `--lora`, ~0.96 MiB Rank-1 F32 default):
      Exports a standard llama.cpp GGUF LoRA (`output.weight.lora_a` [2048, 1],
      `output.weight.lora_b` [1, 248320], alpha = rank = 1.0) applying conditional suppression
      to BOTH foreign scripts (-foreign_penalty) AND English prose slips (-alpha_lower / -alpha_title)
      proportional to `a_ja . h`.
      NOTE: `qwen4-ja-cond-lora.gguf` (with foreign_penalty > 0) is for UNPATCHED base GGUFs only;
      do NOT stack it on a row-zeroed `head_zero` GGUF unless passing `--foreign-penalty 0`, because
      negative `a_ja . h` in code would shift zeroed rows slightly positive. For hard `<think>`
      foreign-script suppression in llama.cpp, prefer Mode B (`--out-full-gguf`).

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

# Match ONLY space/tab-prefixed pure English prose words in coding mode; never match leading `_`, `.`, `-`
# (so `snake_case`, `.py`/`.md`/`.com`, `-rf`, and `.Client` stay 100% untouched).
LOWER_EN_PROSE_RE = re.compile(r"^[ \t]*[a-z]{2,}[a-z']*$")
# Coding mode TitleCase: 3+ letter words (v0.4.1 compatible) plus explicit 2-letter English prose starters
# so 2-letter Rust traits (`Fn`, `Eq`), units (`Hz`), and technical symbols (`Rx`, `Tx`, `Ip`, `Si`, `Li`) are never damped.
TITLE_EN_PROSE_RE = re.compile(r"^[ \t]*[A-Z][a-z]{2,}[a-z']*$")
CODING_2LETTER_TITLE_PROSE_WORDS: Set[str] = {
    "In", "On", "To", "It", "If", "As", "At", "By", "Of", "Or",
    "An", "We", "He", "So", "Do", "My", "Up", "Us", "Be", "Me",
}
# Novel mode helpers (newlines stripped before matching so `\nThe` maps to alpha_title rather than escape-valve 3.0)
LOWER_EN_PROSE_STRIPPED_RE = re.compile(r"^[a-z]{2,}[a-z']*$")
TITLE_EN_PROSE_STRIPPED_2PLUS_RE = re.compile(r"^[A-Z][a-z]{1,}[a-z']*$")
ALLCAPS_EN_RE = re.compile(r"^[ \t]*[A-Z]{2,4}$")
ASCII_TWO_LETTERS_RE = re.compile(r"[A-Za-z]{2,}")
# Explicit chat / reasoning / tool control tags protected even when an external tokenizer.json marks special=false
EXPLICIT_CONTROL_TAGS: Set[str] = {
    "<think>", "</think>",
    "<tool_call>", "</tool_call>",
    "<tool_response>", "</tool_response>",
    "<|im_start|>", "<|im_end|>", "<|endoftext|>", "<|file_sep|>",
    "<|fim_prefix|>", "<|fim_middle|>", "<|fim_suffix|>", "<|repo_name|>",
}
# Latin-1 Supplement & Latin Extended-A/B accented letters (U+00C0..U+024F), strictly excluding
# math symbols × (U+00D7), ÷ (U+00F7), and Hepburn Japanese long-vowel macrons (ĀāĒēĪīŌōŪū).
LATIN_EXT_EXCLUDED_CPS: Set[int] = {
    0x00D7, 0x00F7,  # ×, ÷
    0x0100, 0x0101, 0x0112, 0x0113, 0x012A, 0x012B, 0x014C, 0x014D, 0x016A, 0x016B,  # ĀāĒēĪīŌōŪū
}

KIT_VERSION = "0.6.1"

# Named steering coefficient profiles: (alpha_lower, alpha_title)
PROFILE_PRESETS: Dict[str, Tuple[float, float]] = {
    "coding": (2.0, 0.8),
    "novel": (3.0, 1.8),
}

# Extra default coefficients per profile (v0.6.1 enables JIS1-safe CJK 2-byte UTF-8 prefix
# damping and curated zh_soft damping on BOTH coding and novel; coding keeps ALLCAPS/Latin-Ext at 0.0).
CODING_EXTRA_DEFAULTS: Dict[str, float] = {
    "alpha_allcaps": 0.0,
    "alpha_latin_ext": 0.0,
    "alpha_utf8_prefix": 5.0,
    "alpha_zh_soft": 2.5,
}
NOVEL_EXTRA_DEFAULTS: Dict[str, float] = {
    "alpha_allcaps": 2.2,
    "alpha_latin_ext": 3.0,
    "alpha_utf8_prefix": 5.0,
    "alpha_zh_soft": 2.5,
}
PROFILE_EXTRA_DEFAULTS: Dict[str, Dict[str, float]] = {
    "coding": CODING_EXTRA_DEFAULTS,
    "novel": NOVEL_EXTRA_DEFAULTS,
}

# Everyday units allowed both standalone and with leading ASCII digits (e.g. `100cm`, `500kcal`, `60fps`)
NOVEL_SAFE_UNITS: Set[str] = {
    "cm", "mm", "km", "kg", "mg", "ml", "mL", "cc", "db", "dB", "hz", "Hz",
    "fps", "km/h", "kcal", "GB", "MB", "TB", "KB", "kB",
}

# Modern Japanese everyday units & acronyms preserved in `--profile novel` (allowlist-inverted design:
# every other multi-letter ASCII token, including `-space`, `.take`, `/all`, `form`, `ROLE`, `_DIRECT_`,
# is conditionally damped in novel mode without affecting `--profile coding`).
NOVEL_SAFE_ASCII_ALLOWLIST: Set[str] = NOVEL_SAFE_UNITS | {
    # Everyday modern Japanese loan acronyms & fiction markers
    "OK", "Ok", "ok", "NG", "ng", "AI", "PC", "OS", "SNS", "LINE", "LED", "USB", "URL", "PDF",
    "NHK", "JR", "JRA", "ATM", "BGM", "DVD", "CD", "TV", "SF", "AM", "PM", "ID", "Id",
    "DM", "VR", "CG", "PV", "MV", "IC",
    "No", "NO.", "vs", "VS", "Lv", "LV", "HP", "MP", "RPG", "TRPG", "NPC", "GM", "POV",
    "OP", "ED", "CM", "SE", "MC", "VIP", "SOS", "DNA", "UFO", "GPS", "ASMR", "WiFi", "Wi-Fi",
    "Day", "DAY", "Part", "PART", "Ver", "ver", "Vol", "vol", "Chapter", "EP", "Ep",
    "A.M.", "P.M.", "Dr", "Mr", "Ms", "Mrs",
    # Common Roman numerals for chapter / volume / part numbering in fiction
    "II", "III", "IV", "VI", "VII", "VIII", "IX", "XI", "XII",
}

# Curated JIS-kanji Chinese-leaning tokens intentionally kept OUT of hard-ban (because of rare/archaic
# JA dictionary usage or BPE compound splits such as 行列表現/配列表, 原点是正, 撫恤, 版本/はんぽん, 挂甲)
# and conditionally soft-damped (`alpha_zh_soft`, default 2.5) ONLY when `a_ja . h ~= 1.0`.
# Group-B high-frequency JA-overlapping bigrams (新的/其中/其他/渠道/之内/之上) remain excluded.
ZH_SOFT_DEFAULT: Tuple[str, ...] = (
    "功能",
    "挂",
    "醉",
    "熏",
    "嵌入",
    "之中",
    "列表",
    "点是",
    "恤",
    "版本",
)
# Backward-compatible alias
NOVEL_ZH_SOFT_DEFAULT: Tuple[str, ...] = ZH_SOFT_DEFAULT

# Head-local curated TitleCase proper-noun / non-dictionary tech coinages protected from
# conditional TitleCase damping (kept separate from `generate_ban_list.TECH_CODE_ALLOWLIST`
# so runtime `ja-tech` ban behavior is untouched). Intentionally excludes ordinary English
# dictionary words that double as brands (e.g., Apple, Word, Spring, Edge, Line, Reading).
COND_HEAD_PROPER_NOUN_ALLOWLIST: Set[str] = {
    "Google",
    "Windows",
    "Linux",
    "Ubuntu",
    "Debian",
    "Firefox",
    "Chrome",
    "Safari",
    "Android",
    "Nvidia",
    "Unicode",
    "Markdown",
    "Kotlin",
    "Django",
    "Docker",
    "Qwen",
    "Anthropic",
    "Unsloth",
    "Strata",
    "Ollama",
    "Tokyo",
    "Kyoto",
    "Osaka",
    # 2-letter technical TitleCase identifiers & Rust standard traits protected in coding mode
    "Go",
    "Ok",
    "Id",
    "Os",
    "Py",
    "Js",
    "Ts",
    "Db",
    "Ui",
    "Ux",
    "Fn",
    "Eq",
    "Ord",
    "Hash",
    "Drop",
    "From",
    "Into",
    "Copy",
    "Send",
    "Sync",
}

SUPPORTED_COND_TYPES: Tuple[str, ...] = ("Q6_K", "Q8_0", "F32", "F16", "BF16")

GGUF_TYPE_FLOAT32 = 6
GGML_TYPE_F32 = 0
GGML_TYPE_F16 = 1
FP16_MAX = 65504.0
BF16_MAX = 3.38953139e38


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
    zero_blk = (d_f32[:, 0] == 0.0)
    if np.any(zero_blk):
        out[zero_blk] = 0
    return out


_FP16_MIN_SUBNORMAL = np.float16(2.0 ** -24)
_MAX_H_SQ_MEAN = 1e20


def quantize_q6_k_weighted(
    values: np.ndarray,
    h_sq_mean: np.ndarray,
    *,
    orig_raw_blocks: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Importance-weighted Q6_K quantizer using channel second moments `v_j = E[h_j^2]`.

    For each 16-element sub-block, evaluates signed int8 scale candidates around the
    asymmetric [-32, +31] scale in float64 to minimize weighted squared error
    `sum_j v_j * (w_hat_j - w_j)^2`, and compares every 256-element block against the
    standard RTN Q6_K representation to guarantee strict per-block non-inferiority.

    If `orig_raw_blocks` is provided, its untouched bytes are reused ONLY for blocks
    whose target weights are bit-for-bit identical to the dequantized original block
    (`max(|w_orig - x|) == 0.0`), preserving exact byte identity without ever silently
    cancelling non-zero conditional steering (`-alpha * a_ja`).
    """
    x = np.ascontiguousarray(values, dtype=np.float32)
    if x.ndim != 2 or x.shape[1] == 0 or x.shape[1] % 256 != 0:
        raise ValueError(f"quantize_q6_k_weighted expects 2D (n_rows, ne0) with ne0%256==0, got {x.shape}")
    if not np.isfinite(x).all():
        raise ValueError("Non-finite input passed to quantize_q6_k_weighted")
    n_rows, ne0 = x.shape
    v = np.asarray(h_sq_mean, dtype=np.float64).reshape(-1)
    if (
        v.shape != (ne0,)
        or not np.isfinite(v).all()
        or float(np.min(v)) < 0.0
        or float(np.max(v)) > _MAX_H_SQ_MEAN
    ):
        raise ValueError(
            f"Invalid h_sq_mean shape/values: shape={v.shape}, expected ({ne0},) finite in [0, {_MAX_H_SQ_MEAN:.0e}]"
        )

    n_bpr = ne0 // 256
    n_blk = n_rows * n_bpr
    xb = x.reshape(n_blk, 16, 16)

    orig_b: Optional[np.ndarray] = None
    unchanged_blk = np.zeros(n_blk, dtype=bool)
    if orig_raw_blocks is not None:
        raw_arr = np.asarray(orig_raw_blocks)
        if raw_arr.dtype != np.uint8:
            raise ValueError(f"orig_raw_blocks must have dtype uint8 (got {raw_arr.dtype})")
        valid_shapes = {(n_blk, 210), (n_rows, n_bpr * 210)}
        if raw_arr.shape not in valid_shapes:
            raise ValueError(
                f"Invalid orig_raw_blocks shape {raw_arr.shape}; expected {(n_blk, 210)} or {(n_rows, n_bpr * 210)}"
            )
        orig_b = np.ascontiguousarray(raw_arr, dtype=np.uint8).reshape(n_blk, 210)
        w_orig = dequantize_q6_k(orig_b).reshape(n_blk, 16, 16)
        finite_orig = np.isfinite(w_orig).all(axis=(1, 2))
        unchanged_blk = finite_orig & (np.max(np.abs(w_orig - xb), axis=(1, 2)) == 0.0)

    # Zero out unchanged blocks before scale calculation so extreme-but-valid untouched GGML blocks
    # (e.g. d=65504, sc=-128, q=-32) pass through verbatim via `orig_b[unchanged_blk]`.
    xb_work = np.where(unchanged_blk[:, None, None], np.float32(0.0), xb)
    xb64 = xb_work.astype(np.float64)

    # Per-subblock weights in float64; if an entire 16-element sub-block has v==0, fall back to uniform 1.0
    v_blk = v.reshape(n_bpr, 16, 16)
    sub_all_zero = np.all(v_blk == 0.0, axis=-1, keepdims=True)
    v_eff = np.where(sub_all_zero, 1.0, v_blk)
    vb64 = np.broadcast_to(v_eff.reshape(1, n_bpr, 16, 16), (n_rows, n_bpr, 16, 16)).reshape(n_blk, 16, 16)

    # Compute block scale d using asymmetric 6-bit range [-32, 31]
    pos_max = np.max(np.maximum(xb_work, np.float32(0.0)), axis=-1) / np.float32(31.0)
    neg_max = np.max(np.maximum(-xb_work, np.float32(0.0)), axis=-1) / np.float32(32.0)
    s_ideal = np.maximum(pos_max, neg_max)  # (n_blk, 16)
    s_max = np.max(s_ideal, axis=-1, keepdims=True)  # (n_blk, 1)
    d_raw = s_max / np.float32(127.0)
    if float(np.max(d_raw)) > FP16_MAX:
        raise ValueError(f"Q6_K block scale overflow: max d={float(np.max(d_raw)):.6g} > {FP16_MAX}")
    with np.errstate(over="raise", invalid="raise"):
        d_f16 = d_raw.astype("<f2")
    # Preserve representable deep-subnormal blocks (e.g. x = 2^-20 -> d = 2^-24, sc=1, q=16)
    underflow_pos = (s_max > np.float32(0.0)) & (d_f16.astype(np.float32) == np.float32(0.0))
    if np.any(underflow_pos):
        d_f16 = np.where(underflow_pos, _FP16_MIN_SUBNORMAL, d_f16).astype("<f2")
    d_f32 = d_f16.astype(np.float32)  # (n_blk, 1)
    if not np.isfinite(d_f32).all():
        raise ValueError("Non-finite FP16 scale `d` produced in quantize_q6_k_weighted")

    safe_d = np.where(d_f32 > 0.0, d_f32, np.float32(1.0))
    sc_base = np.where(
        d_f32 > 0.0,
        np.clip(np.rint(s_ideal / safe_d), 0.0, 127.0),
        0.0,
    ).astype(np.int16)  # (n_blk, 16)
    # Also compute symmetric negative-scale base using [-32] for positive peaks
    pos_max_neg = np.max(np.maximum(xb_work, np.float32(0.0)), axis=-1) / np.float32(32.0)
    neg_max_neg = np.max(np.maximum(-xb_work, np.float32(0.0)), axis=-1) / np.float32(31.0)
    s_ideal_neg = np.maximum(pos_max_neg, neg_max_neg)
    sc_base_neg = np.where(
        d_f32 > 0.0,
        np.clip(np.rint(s_ideal_neg / safe_d), 0.0, 127.0),
        0.0,
    ).astype(np.int16)

    best_sc = np.zeros((n_blk, 16), dtype=np.int16)
    best_err = np.full((n_blk, 16), np.inf, dtype=np.float64)
    best_q = np.zeros((n_blk, 16, 16), dtype=np.int8)

    # Evaluate positive scales (delta in -4..+4) and negative scales (-1..+1 around sc_base_neg) in float64
    cand_specs = [(1, sc_base, d_off) for d_off in (-4, -3, -2, -1, 0, 1, 2, 3, 4)] + [
        (-1, sc_base_neg, d_off) for d_off in (-1, 0, 1)
    ]
    for sign, base_sc, delta in cand_specs:
        mag = np.clip(base_sc + delta, 0, 127)
        cand_sc = (sign * mag).astype(np.int8)
        dl = (d_f32 * cand_sc.astype(np.float32)).reshape(n_blk, 16, 1)
        safe_dl = np.where(dl != 0.0, dl, np.float32(1.0))
        q_i8 = np.where(dl != 0.0, np.clip(np.rint(xb_work / safe_dl), -32.0, 31.0), 0.0).astype(np.int8)
        w_hat64 = (dl * q_i8.astype(np.float32)).astype(np.float64)
        diff64 = w_hat64 - xb64
        err64 = np.sum(vb64 * (diff64 * diff64), axis=-1, dtype=np.float64)  # (n_blk, 16)
        better = np.isfinite(err64) & (err64 < best_err)
        best_err = np.where(better, err64, best_err)
        best_sc = np.where(better, cand_sc.astype(np.int16), best_sc)
        best_q = np.where(better[:, :, None], q_i8, best_q)

    sc_final = best_sc.astype(np.int8)
    u = (best_q + np.int8(32)).astype(np.uint8)
    lo = (u & np.uint8(0x0F)).reshape(n_blk, 2, 2, 64)
    ql = (lo[:, :, 0, :] | (lo[:, :, 1, :] << np.uint8(4))).reshape(n_blk, 128)
    hi = ((u >> np.uint8(4)) & np.uint8(0x03)).reshape(n_blk, 2, 4, 32)
    qh = (
        hi[:, :, 0, :]
        | (hi[:, :, 1, :] << np.uint8(2))
        | (hi[:, :, 2, :] << np.uint8(4))
        | (hi[:, :, 3, :] << np.uint8(6))
    ).reshape(n_blk, 64)

    out = np.empty((n_blk, 210), dtype=np.uint8)
    out[:, :128] = ql
    out[:, 128:192] = qh
    out[:, 192:208] = sc_final.view(np.uint8)
    out[:, 208:210] = d_f16.view(np.uint8)

    # Canonical all-zero bytes for zero-target blocks
    zero_blk = (s_max[:, 0] == np.float32(0.0)) & (~unchanged_blk)
    if np.any(zero_blk):
        out[zero_blk] = 0

    # Strict per-block non-inferiority vs unweighted RTN Q6_K under exact float64 weighted MSE
    active_blk = (~unchanged_blk) & (~zero_blk)
    if np.any(active_blk):
        q_rtn = quantize_q6_k(xb_work[active_blk].reshape(-1, 256))
        w_rtn64 = dequantize_q6_k(q_rtn).reshape(-1, 16, 16).astype(np.float64)
        diff_rtn64 = w_rtn64 - xb64[active_blk]
        err_rtn_blk = np.sum(vb64[active_blk] * (diff_rtn64 * diff_rtn64), axis=(1, 2), dtype=np.float64)
        err_new_blk = np.sum(best_err[active_blk], axis=1, dtype=np.float64)
        use_rtn = np.isfinite(err_rtn_blk) & (err_rtn_blk < err_new_blk)
        if np.any(use_rtn):
            active_idxs = np.flatnonzero(active_blk)
            out[active_idxs[use_rtn]] = q_rtn[use_rtn]

    # Restore exact untouched original bytes ONLY on exact-unchanged blocks
    if orig_b is not None and np.any(unchanged_blk):
        out[unchanged_blk] = orig_b[unchanged_blk]

    return out


def dequantize_q8_0(raw_blocks: np.ndarray) -> np.ndarray:
    """GGML-compatible Q8_0 dequantizer in pure NumPy.
    Layout: 34 bytes per 32-value block -> little-endian FP16 scale `d` at [0:2], int8 `qs[32]` at [2:34].
    """
    b = np.ascontiguousarray(raw_blocks, dtype=np.uint8).reshape(-1, 34)
    d = np.ascontiguousarray(b[:, :2]).view("<f2").astype(np.float32)  # (n, 1)
    qs = np.ascontiguousarray(b[:, 2:34]).view(np.int8).astype(np.float32)  # (n, 32)
    out = np.where(d != 0.0, d * qs, np.float32(0.0))
    return out.reshape(-1, 32)


def quantize_q8_0(values: np.ndarray) -> np.ndarray:
    """GGML-compatible Q8_0 quantizer matching `quantize_row_q8_0_ref`:
      - Float32 scale `d = max(|x|) / 127.0`, stored as little-endian FP16 at [0:2].
      - Scales by `1 / d` (float32 `d`, guarding zero/subnormal underflow to exact 34 zero bytes).
      - Applies C `roundf` (halfway away from zero) and strictly clips `qs` to `[-127, +127]`
        (avoiding both subnormal wrap-around and AVX2 `-128` sign overflow).
    Input: (n_blocks, 32) float32 -> (n_blocks, 34) uint8.
    """
    x = np.ascontiguousarray(values, dtype=np.float32)
    if x.size == 0 or x.size % 32 != 0:
        raise ValueError(f"quantize_q8_0 requires non-empty input with size divisible by 32 (got shape={x.shape})")
    x = x.reshape(-1, 32)
    if not np.isfinite(x).all():
        raise ValueError("Non-finite input passed to quantize_q8_0")
    n = x.shape[0]
    amax = np.max(np.abs(x), axis=-1, keepdims=True)  # (n, 1)
    d_f32 = amax / np.float32(127.0)  # (n, 1)
    if float(np.max(d_f32)) > FP16_MAX:
        raise ValueError(
            f"Q8_0 block scale overflow: max d={float(np.max(d_f32)):.6g} exceeds FP16_MAX ({FP16_MAX})"
        )
    with np.errstate(over="raise", invalid="raise"):
        d_f16 = d_f32.astype("<f2")  # (n, 1)
    d_stored = d_f16.astype(np.float32)  # (n, 1)
    if not np.isfinite(d_stored).all():
        raise ValueError("Non-finite FP16 scale `d` produced in quantize_q8_0")

    # Zero out blocks whose stored FP16 scale is 0.0 (all-zero or deep subnormal underflow)
    nonzero = d_stored > 0.0
    # Ensure canonical +0.0 (0x0000) for zero blocks
    d_f16_clean = np.where(nonzero, d_f16, np.float16(0.0)).astype("<f2")
    # Compute scaled values safely using float32 `d_f32` (GGML reference)
    safe_d = np.where(nonzero, d_f32, np.float32(1.0))
    scaled = np.where(nonzero, x / safe_d, np.float32(0.0))
    # C roundf semantics: halfway away from zero, strictly clipped to [-127, 127]
    rounded = np.trunc(scaled + np.copysign(np.float32(0.5), scaled))
    qs_i8 = np.where(nonzero, np.clip(rounded, -127.0, 127.0), np.float32(0.0)).astype(np.int8)

    out = np.empty((n, 34), dtype=np.uint8)
    out[:, :2] = d_f16_clean.view(np.uint8)
    out[:, 2:34] = qs_i8.view(np.uint8)
    return out


def _assert_supported_cond_type(type_name: str) -> None:
    if type_name not in SUPPORTED_COND_TYPES:
        raise NotImplementedError(
            f"Conditional row re-quantization supports {SUPPORTED_COND_TYPES} (got {type_name!r})"
        )


def _dequantize_rows(raw_mat: np.ndarray, type_name: str, ne0: int) -> np.ndarray:
    if type_name == "Q6_K":
        out = dequantize_q6_k(raw_mat.reshape(-1, 210)).reshape(-1, ne0)
    elif type_name == "Q8_0":
        out = dequantize_q8_0(raw_mat.reshape(-1, 34)).reshape(-1, ne0)
    elif type_name == "F32":
        out = np.ascontiguousarray(raw_mat).view("<f4").astype(np.float32).reshape(-1, ne0)
    elif type_name == "F16":
        out = np.ascontiguousarray(raw_mat).view("<f2").astype(np.float32).reshape(-1, ne0)
    elif type_name == "BF16":
        u16 = np.ascontiguousarray(raw_mat).view("<u2")
        out = (u16.astype(np.uint32) << 16).view(np.float32).reshape(-1, ne0)
    else:
        raise NotImplementedError(
            f"Conditional row re-quantization supports {SUPPORTED_COND_TYPES} (got {type_name!r})"
        )
    if not np.isfinite(out).all():
        raise ValueError(f"Non-finite weights decoded from source {type_name} rows")
    return out


def _quantize_rows(
    w_f32: np.ndarray,
    type_name: str,
    row_bytes: int,
    *,
    h_sq_mean: Optional[np.ndarray] = None,
    orig_raw_rows: Optional[np.ndarray] = None,
) -> np.ndarray:
    if not np.isfinite(w_f32).all():
        raise ValueError("Non-finite weights passed to _quantize_rows")
    n_rows = w_f32.shape[0]
    if type_name == "Q6_K":
        if h_sq_mean is not None:
            return quantize_q6_k_weighted(w_f32, h_sq_mean, orig_raw_blocks=orig_raw_rows).reshape(n_rows, row_bytes)
        return quantize_q6_k(w_f32.reshape(-1, 256)).reshape(n_rows, row_bytes)
    if type_name == "Q8_0":
        return quantize_q8_0(w_f32.reshape(-1, 32)).reshape(n_rows, row_bytes)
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
        if float(np.max(np.abs(w_f32))) > BF16_MAX:
            raise ValueError(f"BF16 weight overflow: max |w|={float(np.max(np.abs(w_f32))):.6g} > {BF16_MAX}")
        u32 = np.ascontiguousarray(w_f32, dtype="<f4").view(np.uint32)
        u32 = u32 + np.uint32(0x7FFF) + ((u32 >> np.uint32(16)) & np.uint32(1))
        return (u32 >> np.uint32(16)).astype("<u2").view(np.uint8).reshape(n_rows, row_bytes)
    raise NotImplementedError(
        f"Conditional row re-quantization supports {SUPPORTED_COND_TYPES} (got {type_name!r})"
    )


def _has_latin_ext_accented(text: str) -> bool:
    for ch in text:
        cp = ord(ch)
        if 0x00C0 <= cp <= 0x024F and cp not in LATIN_EXT_EXCLUDED_CPS:
            return True
    return False


def build_conditional_en_penalties(
    entries: List[Tuple[int, str, object]],
    *,
    hard_ban_set: Set[int],
    special_start: int,
    special_ids: Optional[Set[int]] = None,
    profile: str = "coding",
    alpha_lower: Optional[float] = None,
    alpha_title: Optional[float] = None,
    alpha_allcaps: Optional[float] = None,
    alpha_latin_ext: Optional[float] = None,
    alpha_utf8_prefix: Optional[float] = None,
    alpha_zh_soft: Optional[float] = None,
    soft_utf8_prefix_ids: Optional[Set[int]] = None,
    zh_soft_tokens: Optional[Set[str]] = None,
) -> Tuple[Dict[int, float], Dict[str, int]]:
    """Classify non-banned vocabulary tokens into conditional damping tiers by profile.

    - `profile == "coding"` (default, strictly code-safe):
        Damps only space/tab-prefixed English prose tokens (`LOWER_EN_PROSE_RE`, `TITLE_EN_PROSE_RE`,
        `CODING_2LETTER_TITLE_PROSE_WORDS`, `ALLCAPS_PROSE_DENYLIST`), plus v0.6.1 JIS1-safe CJK 2-byte
        incomplete UTF-8 prefixes (`soft_utf8_prefix_ids`, e.g. `0xE6 0x81` -> `恻/恶/恼/恳`) and curated
        `ZH_SOFT_DEFAULT` Chinese-leaning JIS tokens (`alpha_zh_soft`), strictly protecting all
        programming keywords, `TECH_CODE_ALLOWLIST`, `NOVEL_SAFE_ASCII_ALLOWLIST`, Rust traits,
        `is_ja_tech_protected`, delimiter-prefixed tokens (`_id`, `.py`, `-rf`, `/all`), and `Latin-1/Ext`.
    - `profile == "novel"` (allowlist-inverted pure Japanese prose mode):
        1. Captures ALL pure-ASCII tokens (`byte_len >= 2`) containing `[A-Za-z]{2,}` outside
           `NOVEL_SAFE_ASCII_ALLOWLIST`, `COND_HEAD_PROPER_NOUN_ALLOWLIST`, numeric-prefixed everyday
           units (`100cm`, `500kcal`), and explicit chat/reasoning control tags (`<think>`, `</think>`).
        2. Conditionally damps `Latin-1/Latin-Extended` accented tokens (`U+00C0..U+024F`, excluding
           `×`, `÷`, and Hepburn macrons `ĀāĒēĪīŌōŪū`).
        3. Conditionally damps high-ban + JIS1-safe 2-byte incomplete UTF-8 prefixes (`soft_utf8_prefix_ids`).
        4. Conditionally damps curated JIS-Chinese soft tokens (`zh_soft_tokens`, default `ZH_SOFT_DEFAULT`).
    """
    if profile not in PROFILE_PRESETS:
        raise ValueError(f"Unknown profile {profile!r} (expected one of {sorted(PROFILE_PRESETS)})")

    base_l, base_t = PROFILE_PRESETS[profile]
    extra_def = PROFILE_EXTRA_DEFAULTS[profile]
    eff_lower = float(base_l if alpha_lower is None else alpha_lower)
    eff_title = float(base_t if alpha_title is None else alpha_title)
    u2b = gbl.unicode_to_bytes_map()
    explicit_special = special_ids or set()
    eff_allcaps = extra_def["alpha_allcaps"] if alpha_allcaps is None else float(alpha_allcaps)
    eff_latin_ext = extra_def["alpha_latin_ext"] if alpha_latin_ext is None else float(alpha_latin_ext)
    eff_utf8_pref = extra_def["alpha_utf8_prefix"] if alpha_utf8_prefix is None else float(alpha_utf8_prefix)
    eff_zh_soft = extra_def["alpha_zh_soft"] if alpha_zh_soft is None else float(alpha_zh_soft)
    utf8_soft_set = soft_utf8_prefix_ids if soft_utf8_prefix_ids is not None else set()
    zh_soft_set = zh_soft_tokens if zh_soft_tokens is not None else set(ZH_SOFT_DEFAULT)

    penalties: Dict[int, float] = {}
    counts: Dict[str, int] = {
        "en_lower_prose": 0,
        "en_title_prose": 0,
        "en_allcaps_prose": 0,
        "en_delim_or_escape": 0,
        "latin_ext_accented": 0,
        "utf8_2b_soft_prefix": 0,
        "zh_jis_soft": 0,
        "protected_tech_code": 0,
    }

    for tid, tok_str, decode_mode in entries:
        if tid >= special_start or tid in explicit_special or tid in hard_ban_set:
            continue
        text, byte_len = gbl.decode_token_text(tok_str, decode_mode, u2b)
        if text is None:
            if tid in utf8_soft_set and eff_utf8_pref > 0.0:
                penalties[tid] = eff_utf8_pref
                counts["utf8_2b_soft_prefix"] += 1
            continue
        if byte_len <= 1:
            continue

        stripped = text.strip(" \t\r\n")
        if not stripped:
            continue
        if stripped in EXPLICIT_CONTROL_TAGS:
            counts["protected_tech_code"] += 1
            continue

        if zh_soft_set and eff_zh_soft > 0.0 and (text in zh_soft_set or stripped in zh_soft_set):
            penalties[tid] = eff_zh_soft
            counts["zh_jis_soft"] += 1
            continue

        if profile == "coding":
            is_lower = LOWER_EN_PROSE_RE.fullmatch(text) is not None
            is_title = not is_lower and (
                TITLE_EN_PROSE_RE.fullmatch(text) is not None
                or (
                    len(stripped) == 2
                    and stripped in CODING_2LETTER_TITLE_PROSE_WORDS
                    and text.lstrip(" \t") == stripped
                )
            )
            is_allcaps = not is_lower and not is_title and ALLCAPS_EN_RE.fullmatch(text) is not None
            if not (is_lower or is_title or is_allcaps):
                continue

            if (
                stripped in gbl.TECH_CODE_ALLOWLIST
                or stripped in gbl.JA_NOVEL_KEEP_ASCII
                or stripped in COND_HEAD_PROPER_NOUN_ALLOWLIST
                or stripped in NOVEL_SAFE_ASCII_ALLOWLIST
            ):
                counts["protected_tech_code"] += 1
                continue
            if gbl.is_ja_tech_protected(text):
                counts["protected_tech_code"] += 1
                continue

            if is_lower:
                if eff_lower > 0.0:
                    penalties[tid] = eff_lower
                    counts["en_lower_prose"] += 1
            elif is_title:
                if eff_title > 0.0:
                    penalties[tid] = eff_title
                    counts["en_title_prose"] += 1
            elif is_allcaps and stripped in gbl.ALLCAPS_PROSE_DENYLIST:
                if eff_lower > 0.0:
                    penalties[tid] = eff_lower
                    counts["en_allcaps_prose"] += 1
        else:
            # profile == "novel" (allowlist-inverted escape-valve closure)
            if eff_latin_ext > 0.0 and _has_latin_ext_accented(text):
                penalties[tid] = eff_latin_ext
                counts["latin_ext_accented"] += 1
                continue

            # Pure-ASCII multi-letter tokens (catches bare, delimited `-space`/`.take`/`/all`/`_DIRECT_`,
            # 2-letter `In`/`IN`, `form`/`ROLE`, camelCase, etc.)
            if all(ord(c) < 128 for c in text) and ASCII_TWO_LETTERS_RE.search(text) is not None:
                # Allow trailing prose punctuation or benign wrapper `(` / `*` ONLY for curated allowlist terms
                # (never stripping leading `-`, `.`, `/`, `_` so `-ok`/`.id`/`/go` escape valves stay damped).
                stripped_allow = stripped.lstrip("(*").rstrip(".,!?:;)*")
                unit_tail = ""
                if stripped_allow and stripped_allow[0].isdigit():
                    unit_tail = stripped_allow.lstrip("0123456789.")
                if (
                    stripped in NOVEL_SAFE_ASCII_ALLOWLIST
                    or stripped in COND_HEAD_PROPER_NOUN_ALLOWLIST
                    or stripped_allow in NOVEL_SAFE_ASCII_ALLOWLIST
                    or stripped_allow in COND_HEAD_PROPER_NOUN_ALLOWLIST
                    or (unit_tail and unit_tail in NOVEL_SAFE_UNITS)
                ):
                    counts["protected_tech_code"] += 1
                    continue
                letters = "".join(c for c in stripped if c.isalpha())
                is_plain_lower = LOWER_EN_PROSE_STRIPPED_RE.fullmatch(stripped) is not None
                is_plain_title = not is_plain_lower and TITLE_EN_PROSE_STRIPPED_2PLUS_RE.fullmatch(stripped) is not None
                if is_plain_lower:
                    if eff_lower > 0.0:
                        penalties[tid] = eff_lower
                        counts["en_lower_prose"] += 1
                elif is_plain_title:
                    if eff_title > 0.0:
                        penalties[tid] = eff_title
                        counts["en_title_prose"] += 1
                elif letters and letters.isupper():
                    if eff_allcaps > 0.0:
                        penalties[tid] = eff_allcaps
                        counts["en_allcaps_prose"] += 1
                else:
                    if eff_lower > 0.0:
                        penalties[tid] = eff_lower
                        counts["en_delim_or_escape"] += 1

    return penalties, counts


def load_probe_bundle(probe_path: Path) -> Tuple[np.ndarray, Optional[np.ndarray], Dict[str, object], str]:
    """Load probe vector `a_ja`, optional second-moment `h_sq_mean`, metadata dict, and file SHA-256.
    Fail-closed on corrupt/non-finite `h_sq_mean` or unparseable `probe_meta_json`."""
    file_sha = hashlib.sha256(probe_path.read_bytes()).hexdigest()
    h_sq_mean: Optional[np.ndarray] = None
    meta: Dict[str, object] = {}
    if probe_path.suffix.lower() == ".npz":
        with np.load(probe_path, allow_pickle=False) as data:
            arr = np.asarray(data["a_ja"], dtype=np.float32).reshape(-1)
            if "h_sq_mean" in data.files:
                hm = np.asarray(data["h_sq_mean"], dtype=np.float32).reshape(-1)
                if (
                    hm.shape != arr.shape
                    or not np.isfinite(hm).all()
                    or float(np.min(hm)) < 0.0
                    or float(np.max(hm)) > _MAX_H_SQ_MEAN
                ):
                    raise ValueError(
                        f"Invalid h_sq_mean in {probe_path}: shape={hm.shape}, expected {arr.shape} finite in [0, {_MAX_H_SQ_MEAN:.0e}]"
                    )
                h_sq_mean = hm
            if "probe_meta_json" in data.files:
                raw_m = data["probe_meta_json"]
                parsed = json.loads(str(raw_m.item() if raw_m.ndim == 0 else raw_m))
                if not isinstance(parsed, dict):
                    raise ValueError(f"probe_meta_json in {probe_path} must decode to a JSON object")
                meta = parsed
    elif probe_path.suffix.lower() == ".json":
        obj = json.loads(probe_path.read_text(encoding="utf-8-sig"))
        arr = np.asarray(obj["a_ja"], dtype=np.float32).reshape(-1)
        if "h_sq_mean" in obj and obj["h_sq_mean"] is not None:
            hm = np.asarray(obj["h_sq_mean"], dtype=np.float32).reshape(-1)
            if (
                hm.shape != arr.shape
                or not np.isfinite(hm).all()
                or float(np.min(hm)) < 0.0
                or float(np.max(hm)) > _MAX_H_SQ_MEAN
            ):
                raise ValueError(
                    f"Invalid h_sq_mean in {probe_path}: shape={hm.shape}, expected {arr.shape} finite in [0, {_MAX_H_SQ_MEAN:.0e}]"
                )
            h_sq_mean = hm
        if "probe_meta" in obj and obj["probe_meta"] is not None:
            if not isinstance(obj["probe_meta"], dict):
                raise ValueError(f"probe_meta in {probe_path} must be a JSON object")
            meta = obj["probe_meta"]
        elif "provenance" in obj and isinstance(obj["provenance"], dict):
            meta = obj["provenance"]
    else:
        arr = np.fromfile(probe_path, dtype="<f4").astype(np.float32).reshape(-1)
    if arr.ndim != 1 or arr.size == 0 or not np.isfinite(arr).all():
        raise ValueError(f"Invalid probe vector in {probe_path}: shape={arr.shape}")
    return arr, h_sq_mean, meta, file_sha


def load_probe_vector(probe_path: Path) -> np.ndarray:
    arr, _, _, _ = load_probe_bundle(probe_path)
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
        # Skip 0.0 penalties so zero-penalty rows are byte-copied verbatim rather than re-quantized
        if fp > 0.0:
            out[tid] = fp
    return out


def _kv_f32(key: str, val: float) -> bytes:
    return plh._gguf_str(key) + struct.pack("<If", GGUF_TYPE_FLOAT32, float(val))


def _copy_exact_with_hash(fin, fout, n_bytes: int, file_hasher=None) -> None:
    rem = n_bytes
    while rem > 0:
        chunk = fin.read(min(rem, plh.STREAM_CHUNK_BYTES))
        if not chunk:
            raise EOFError(f"Unexpected EOF while copying {n_bytes} bytes ({rem} remaining)")
        fout.write(chunk)
        if file_hasher is not None:
            file_hasher.update(chunk)
        rem -= len(chunk)


def _stream_cond_patch_tensor(
    fin,
    fout,
    *,
    ne0: int,
    ne1: int,
    type_name: str,
    row_bytes: int,
    a_ja: np.ndarray,
    ban_set: Set[int],
    clean_penalties: Dict[int, float],
    h_sq_mean: Optional[np.ndarray] = None,
    compute_hash: bool = True,
    file_hasher=None,
) -> Dict[str, object]:
    """Stream-patch `ne1` rows of `output.weight` from `fin` to `fout`:
      - rows in `ban_set` -> exact `0x00` bytes (hard-ban always takes precedence)
      - rows in `clean_penalties` (> 0.0) -> `w'_i = w_i - penalty_i * a_ja` re-quantized to `type_name`
        (uses importance-weighted `quantize_q6_k_weighted` when `type_name == "Q6_K"` and `h_sq_mean` is given)
      - all other rows -> copied verbatim (100% bit-identical)
    """
    zero_row = b"\x00" * row_bytes
    rows_per_chunk = max(1, (8 * 1024 * 1024) // row_bytes)
    h_before = hashlib.sha256() if compute_hash else None
    h_after = hashlib.sha256() if compute_hash else None

    n_zeroed = 0
    n_steered = 0
    n_untouched = 0
    max_requant_err = 0.0
    max_expected_logit_rmse = 0.0

    r = 0
    while r < ne1:
        batch = min(rows_per_chunk, ne1 - r)
        raw = plh._read_exact(fin, batch * row_bytes)
        if h_before is not None:
            h_before.update(raw)

        buf = bytearray(raw)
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
            sub_q_bytes = _quantize_rows(
                w_new,
                type_name,
                row_bytes,
                h_sq_mean=h_sq_mean,
                orig_raw_rows=sub_raw if (type_name == "Q6_K" and h_sq_mean is not None) else None,
            )
            w_rt = _dequantize_rows(sub_q_bytes, type_name, ne0)
            if not np.isfinite(w_rt).all():
                raise ValueError("Non-finite weights detected after re-quantization roundtrip")
            diff = w_rt - w_new
            max_requant_err = max(max_requant_err, float(np.max(np.abs(diff))))
            if h_sq_mean is not None:
                row_logit_var = np.sum((diff.astype(np.float64) ** 2) * h_sq_mean.astype(np.float64)[None, :], axis=1)
                max_expected_logit_rmse = max(max_expected_logit_rmse, float(np.sqrt(np.max(row_logit_var))))
            for idx_k, local_i in enumerate(steer_local_idxs):
                s = local_i * row_bytes
                buf[s : s + row_bytes] = sub_q_bytes[idx_k].tobytes()

        fout.write(buf)
        if h_after is not None:
            h_after.update(buf)
        if file_hasher is not None:
            file_hasher.update(buf)
        r += batch

    return {
        "rows_zeroed_hard": n_zeroed,
        "rows_cond_steered": n_steered,
        "rows_bit_identical": n_untouched,
        "max_requant_err": round(max_requant_err, 6),
        "weighted_q6_k": bool(type_name == "Q6_K" and h_sq_mean is not None),
        "max_expected_logit_rmse": round(max_expected_logit_rmse, 6) if h_sq_mean is not None else None,
        "tensor_sha256_before": h_before.hexdigest() if h_before is not None else None,
        "tensor_sha256_after": h_after.hexdigest() if h_after is not None else None,
    }


def _assert_not_already_patched(src_gguf: Path, *, force_repatch: bool = False) -> None:
    if force_repatch:
        return
    existing_kit_meta = plh.read_gguf_kit_metadata(src_gguf)
    if existing_kit_meta:
        raise ValueError(
            f"Source GGUF {src_gguf} already contains qwen4_ja_kit metadata ({sorted(existing_kit_meta.keys())}); "
            "refusing to double-steer. Pass force_repatch=True / --force-repatch to override explicitly."
        )


def _build_kit_extra_kvs(
    *,
    profile_label: str,
    preset_label: Optional[str] = None,
    rows_zeroed: Optional[int] = None,
    probe_sha256: Optional[str] = None,
    alpha_lower: Optional[float] = None,
    alpha_title: Optional[float] = None,
    alpha_allcaps: Optional[float] = None,
    alpha_latin_ext: Optional[float] = None,
    alpha_utf8_prefix: Optional[float] = None,
    alpha_zh_soft: Optional[float] = None,
    include_preset_and_zeroed: bool = False,
) -> List[bytes]:
    kvs: List[bytes] = [
        plh._kv_str("qwen4_ja_kit.version", KIT_VERSION),
        plh._kv_str("qwen4_ja_kit.profile", profile_label),
    ]
    if include_preset_and_zeroed:
        if preset_label:
            kvs.append(plh._kv_str("qwen4_ja_kit.preset", preset_label))
        if rows_zeroed is not None:
            kvs.append(plh._kv_u32("qwen4_ja_kit.rows_zeroed", int(rows_zeroed)))
    if probe_sha256:
        kvs.append(plh._kv_str("qwen4_ja_kit.probe_sha256", probe_sha256))
    if alpha_lower is not None:
        kvs.append(_kv_f32("qwen4_ja_kit.alpha_lower", alpha_lower))
    if alpha_title is not None:
        kvs.append(_kv_f32("qwen4_ja_kit.alpha_title", alpha_title))
    if alpha_allcaps is not None and (alpha_allcaps > 0.0 or profile_label == "novel"):
        kvs.append(_kv_f32("qwen4_ja_kit.alpha_allcaps", alpha_allcaps))
    if alpha_latin_ext is not None and (alpha_latin_ext > 0.0 or profile_label == "novel"):
        kvs.append(_kv_f32("qwen4_ja_kit.alpha_latin_ext", alpha_latin_ext))
    if alpha_utf8_prefix is not None and (alpha_utf8_prefix > 0.0 or profile_label == "novel"):
        kvs.append(_kv_f32("qwen4_ja_kit.alpha_utf8_prefix", alpha_utf8_prefix))
    if alpha_zh_soft is not None and (alpha_zh_soft > 0.0 or profile_label == "novel"):
        kvs.append(_kv_f32("qwen4_ja_kit.alpha_zh_soft", alpha_zh_soft))
    return kvs


def build_baked_cond_head_gguf(
    src_gguf: Path,
    out_gguf: Path,
    a_ja: np.ndarray,
    hard_ban_ids: List[int],
    en_penalties: Dict[int, float],
    *,
    preset_label: str = "ja-cond-v1",
    profile_label: str = "coding",
    alpha_lower: Optional[float] = None,
    alpha_title: Optional[float] = None,
    alpha_allcaps: Optional[float] = None,
    alpha_latin_ext: Optional[float] = None,
    alpha_utf8_prefix: Optional[float] = None,
    alpha_zh_soft: Optional[float] = None,
    probe_sha256: Optional[str] = None,
    h_sq_mean: Optional[np.ndarray] = None,
    compute_hash: bool = True,
    force_repatch: bool = False,
) -> Dict[str, object]:
    """Create a compact standalone head GGUF for Strata `--native-head-gguf`:
      - hard_ban_ids -> exact 0x00 bytes
      - en_penalties (> 0.0) -> w'_i = w_i - penalty_i * a_ja (re-quantized to source type)
      - all other rows -> 100% bit-identical original bytes!
    """
    plh._assert_distinct_paths([src_gguf], [out_gguf])
    _assert_not_already_patched(src_gguf, force_repatch=force_repatch)
    info = plh.inspect_gguf_tensor(src_gguf, tensor_name="output.weight")
    plh._protect_split_siblings(src_gguf, [out_gguf], info)
    ne0 = int(info["ne0"])
    ne1 = int(info["ne1"])
    ttype = int(info["ttype"])
    type_name = str(info["type_name"])
    row_bytes = int(info["row_bytes"])
    total_bytes = int(info["total_bytes"])
    abs_offset = int(info["abs_offset"])
    _assert_supported_cond_type(type_name)
    if a_ja.shape != (ne0,) or not np.isfinite(a_ja).all():
        raise ValueError(f"Invalid probe vector: shape={a_ja.shape}, expected ({ne0},) with finite values")
    clean_ban_ids = plh._validate_row_ids(hard_ban_ids, ne1, label="hard_ban_ids")
    clean_penalties = _validate_penalties(en_penalties, ne1)

    inherited_kvs = plh._read_raw_kv_entries(src_gguf)
    extra_kvs = _build_kit_extra_kvs(
        profile_label=profile_label,
        probe_sha256=probe_sha256,
        alpha_lower=alpha_lower,
        alpha_title=alpha_title,
        alpha_allcaps=alpha_allcaps,
        alpha_latin_ext=alpha_latin_ext,
        alpha_utf8_prefix=alpha_utf8_prefix,
        alpha_zh_soft=alpha_zh_soft,
        include_preset_and_zeroed=False,
    )
    header = plh.build_standalone_head_header(
        tensor_name="output.weight",
        ne0=ne0,
        ne1=ne1,
        ttype=ttype,
        architecture=str(info["architecture"]),
        preset_label=preset_label,
        rows_zeroed=len(clean_ban_ids),
        inherited_kvs=inherited_kvs,
        extra_kvs=extra_kvs or None,
    )

    ban_set = set(clean_ban_ids)
    tmp_path = plh._make_temp_path(out_gguf)
    file_hasher = hashlib.sha256() if compute_hash else None

    try:
        with open(src_gguf, "rb") as fin, open(tmp_path, "wb") as fout:
            fout.write(header)
            if file_hasher is not None:
                file_hasher.update(header)
            fin.seek(abs_offset)
            stream_res = _stream_cond_patch_tensor(
                fin,
                fout,
                ne0=ne0,
                ne1=ne1,
                type_name=type_name,
                row_bytes=row_bytes,
                a_ja=a_ja,
                ban_set=ban_set,
                clean_penalties=clean_penalties,
                h_sq_mean=h_sq_mean,
                compute_hash=compute_hash,
                file_hasher=file_hasher,
            )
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

    return {
        "mode": "extract-cond-head-gguf",
        "quant_type": type_name,
        "dims": [ne0, ne1],
        "rows_total": ne1,
        "rows_zeroed_hard": stream_res["rows_zeroed_hard"],
        "rows_cond_steered": stream_res["rows_cond_steered"],
        "rows_bit_identical": stream_res["rows_bit_identical"],
        "probe_l2_norm": round(float(np.linalg.norm(a_ja)), 6),
        "max_requant_err": stream_res["max_requant_err"],
        "weighted_q6_k": stream_res["weighted_q6_k"],
        "max_expected_logit_rmse": stream_res["max_expected_logit_rmse"],
        "output_bytes": expected_size,
        "output_path": str(out_gguf),
        "tensor_sha256": stream_res["tensor_sha256_after"],
        "tensor_sha256_before": stream_res["tensor_sha256_before"],
        "tensor_sha256_after": stream_res["tensor_sha256_after"],
        "file_sha256": file_hasher.hexdigest() if file_hasher is not None else None,
    }


def patch_full_cond_gguf(
    src_gguf: Path,
    out_gguf: Path,
    a_ja: np.ndarray,
    hard_ban_ids: List[int],
    en_penalties: Dict[int, float],
    *,
    tensor_name: str = "output.weight",
    preset_label: str = "ja-cond-v1",
    profile_label: str = "coding",
    alpha_lower: Optional[float] = None,
    alpha_title: Optional[float] = None,
    alpha_allcaps: Optional[float] = None,
    alpha_latin_ext: Optional[float] = None,
    alpha_utf8_prefix: Optional[float] = None,
    alpha_zh_soft: Optional[float] = None,
    probe_sha256: Optional[str] = None,
    h_sq_mean: Optional[np.ndarray] = None,
    compute_hash: bool = True,
    allow_nonsplit_name: bool = False,
    force_repatch: bool = False,
) -> Dict[str, object]:
    """Stream-copy a full/shard GGUF while conditionally patching ONLY `output.weight` and
    embedding `qwen4_ja_kit.*` provenance KV metadata into the GGUF header so double-patching
    is blocked fail-closed (for llama.cpp / Ollama / LM Studio). Never modifies `src_gguf`.
    """
    plh._assert_distinct_paths([src_gguf], [out_gguf])
    _assert_not_already_patched(src_gguf, force_repatch=force_repatch)
    info = plh.inspect_gguf_tensor(src_gguf, tensor_name=tensor_name)
    plh._validate_split_output_path(src_gguf, out_gguf, info, allow_nonsplit_name=allow_nonsplit_name)

    ne0 = int(info["ne0"])
    ne1 = int(info["ne1"])
    type_name = str(info["type_name"])
    row_bytes = int(info["row_bytes"])
    total_bytes = int(info["total_bytes"])
    abs_offset = int(info["abs_offset"])
    file_size = int(info["file_size"])
    _assert_supported_cond_type(type_name)
    if a_ja.shape != (ne0,) or not np.isfinite(a_ja).all():
        raise ValueError(f"Invalid probe vector: shape={a_ja.shape}, expected ({ne0},) with finite values")
    clean_ban_ids = plh._validate_row_ids(hard_ban_ids, ne1, label="hard_ban_ids")
    clean_penalties = _validate_penalties(en_penalties, ne1)

    extra_kvs = _build_kit_extra_kvs(
        profile_label=profile_label,
        preset_label=preset_label,
        rows_zeroed=len(clean_ban_ids),
        probe_sha256=probe_sha256,
        alpha_lower=alpha_lower,
        alpha_title=alpha_title,
        alpha_allcaps=alpha_allcaps,
        alpha_latin_ext=alpha_latin_ext,
        alpha_utf8_prefix=alpha_utf8_prefix,
        alpha_zh_soft=alpha_zh_soft,
        include_preset_and_zeroed=True,
    )
    new_header, old_data_start = plh.rebuild_gguf_header_with_extra_kvs(src_gguf, extra_kvs)
    if abs_offset < old_data_start:
        raise ValueError(f"Tensor abs_offset={abs_offset} precedes data_start={old_data_start} in {src_gguf}")
    pre_tensor_bytes = abs_offset - old_data_start
    tail_bytes = file_size - (abs_offset + total_bytes)
    expected_out_size = len(new_header) + (file_size - old_data_start)

    ban_set = set(clean_ban_ids)
    tmp_path = plh._make_temp_path(out_gguf)
    file_hasher = hashlib.sha256() if compute_hash else None

    try:
        with open(src_gguf, "rb") as fin, open(tmp_path, "wb") as fout:
            # 1. Rebuilt aligned GGUF header with qwen4_ja_kit.* metadata
            fout.write(new_header)
            if file_hasher is not None:
                file_hasher.update(new_header)
            # 2. Verbatim data section before output.weight
            fin.seek(old_data_start)
            _copy_exact_with_hash(fin, fout, pre_tensor_bytes, file_hasher=file_hasher)
            # 3. Conditionally patched output.weight
            stream_res = _stream_cond_patch_tensor(
                fin,
                fout,
                ne0=ne0,
                ne1=ne1,
                type_name=type_name,
                row_bytes=row_bytes,
                a_ja=a_ja,
                ban_set=ban_set,
                clean_penalties=clean_penalties,
                h_sq_mean=h_sq_mean,
                compute_hash=compute_hash,
                file_hasher=file_hasher,
            )
            # 4. Verbatim tail after output.weight
            _copy_exact_with_hash(fin, fout, tail_bytes, file_hasher=file_hasher)
            fout.flush()
            os.fsync(fout.fileno())

        if tmp_path.stat().st_size != expected_out_size:
            raise IOError(f"Patched GGUF size mismatch: expected {expected_out_size}, got {tmp_path.stat().st_size}")
        os.replace(tmp_path, out_gguf)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise

    return {
        "mode": "patch-full-cond-gguf",
        "tensor_name": tensor_name,
        "quant_type": type_name,
        "dims": [ne0, ne1],
        "rows_total": ne1,
        "rows_zeroed_hard": stream_res["rows_zeroed_hard"],
        "rows_cond_steered": stream_res["rows_cond_steered"],
        "rows_bit_identical": stream_res["rows_bit_identical"],
        "probe_l2_norm": round(float(np.linalg.norm(a_ja)), 6),
        "max_requant_err": stream_res["max_requant_err"],
        "weighted_q6_k": stream_res["weighted_q6_k"],
        "max_expected_logit_rmse": stream_res["max_expected_logit_rmse"],
        "split_count": info.get("split_count"),
        "split_no": info.get("split_no"),
        "output_bytes": expected_out_size,
        "output_path": str(out_gguf),
        "tensor_sha256_before": stream_res["tensor_sha256_before"],
        "tensor_sha256_after": stream_res["tensor_sha256_after"],
        "file_sha256": file_hasher.hexdigest() if file_hasher is not None else None,
    }


def verify_cond_head_gguf(
    src_gguf: Path,
    patched_gguf: Path,
    a_ja: np.ndarray,
    hard_ban_ids: List[int],
    en_penalties: Dict[int, float],
    *,
    tensor_name: str = "output.weight",
) -> Dict[str, object]:
    """End-to-end differential audit of a patched conditional head / full GGUF against `src_gguf`:
      1. Confirms `qwen4_ja_kit.*` provenance metadata exists on `patched_gguf`.
      2. Confirms every row in `hard_ban_ids` is strictly `0x00`.
      3. Confirms every untouched (non-banned, non-steered) row is 100% byte-identical to `src_gguf`.
      4. Confirms every steered row shifted negatively along `a_ja` (`(w_patched - w_src) . a_ja < 0`).
    """
    kit_meta = plh.read_gguf_kit_metadata(patched_gguf)
    src_info = plh.inspect_gguf_tensor(src_gguf, tensor_name=tensor_name)
    pat_info = plh.inspect_gguf_tensor(patched_gguf, tensor_name=tensor_name)
    for k in ("ne0", "ne1", "type_name", "row_bytes", "total_bytes"):
        if src_info[k] != pat_info[k]:
            raise ValueError(f"Tensor mismatch on {k}: src={src_info[k]} != patched={pat_info[k]}")

    ne0 = int(src_info["ne0"])
    ne1 = int(src_info["ne1"])
    type_name = str(src_info["type_name"])
    row_bytes = int(src_info["row_bytes"])
    ban_set = set(plh._validate_row_ids(hard_ban_ids, ne1, label="hard_ban_ids"))
    clean_pen = _validate_penalties(en_penalties, ne1)
    a_unit = np.asarray(a_ja, dtype=np.float64)
    a_norm_sq = float(np.dot(a_unit, a_unit))
    zero_row = b"\x00" * row_bytes

    bad_zero = 0
    bad_identical = 0
    bad_steer_sign = 0
    steered_checked = 0
    identical_checked = 0
    zero_checked = 0
    max_rel_proj_err = 0.0

    rows_per_chunk = max(1, (8 * 1024 * 1024) // row_bytes)
    with open(src_gguf, "rb") as fs, open(patched_gguf, "rb") as fp:
        fs.seek(int(src_info["abs_offset"]))
        fp.seek(int(pat_info["abs_offset"]))
        r = 0
        while r < ne1:
            batch = min(rows_per_chunk, ne1 - r)
            raw_s = plh._read_exact(fs, batch * row_bytes)
            raw_p = plh._read_exact(fp, batch * row_bytes)
            steer_idxs: List[int] = []
            steer_alphas: List[float] = []
            for i in range(batch):
                tid = r + i
                off = i * row_bytes
                rs = raw_s[off : off + row_bytes]
                rp = raw_p[off : off + row_bytes]
                if tid in ban_set:
                    zero_checked += 1
                    if rp != zero_row:
                        bad_zero += 1
                elif tid in clean_pen:
                    steer_idxs.append(i)
                    steer_alphas.append(clean_pen[tid])
                else:
                    identical_checked += 1
                    if rp != rs:
                        bad_identical += 1
            if steer_idxs:
                ms = np.frombuffer(raw_s, dtype=np.uint8).reshape(batch, row_bytes)[steer_idxs]
                mp = np.frombuffer(raw_p, dtype=np.uint8).reshape(batch, row_bytes)[steer_idxs]
                ws = _dequantize_rows(np.ascontiguousarray(ms), type_name, ne0).astype(np.float64)
                wp = _dequantize_rows(np.ascontiguousarray(mp), type_name, ne0).astype(np.float64)
                dw_proj = (wp - ws) @ a_unit  # ideal = -alpha * ||a_ja||^2
                expected = -np.asarray(steer_alphas, dtype=np.float64) * a_norm_sq
                steered_checked += len(steer_idxs)
                if a_norm_sq > 0.0:
                    bad_steer_sign += int(np.sum(dw_proj >= 0.0))
                    rel_err = np.abs(dw_proj - expected) / np.maximum(np.abs(expected), 1e-8)
                    max_rel_proj_err = max(max_rel_proj_err, float(np.max(rel_err)))
            r += batch

    ok = (
        bool(kit_meta)
        and bad_zero == 0
        and bad_identical == 0
        and bad_steer_sign == 0
    )
    return {
        "ok": ok,
        "kit_metadata_keys": sorted(kit_meta.keys()),
        "rows_zero_checked": zero_checked,
        "rows_zero_bad": bad_zero,
        "rows_identical_checked": identical_checked,
        "rows_identical_bad": bad_identical,
        "rows_steered_checked": steered_checked,
        "rows_steered_wrong_sign": bad_steer_sign,
        "max_rel_probe_projection_err": round(max_rel_proj_err, 6),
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
    lora_dtype: str = "f32",
    alpha_lower: Optional[float] = None,
    alpha_title: Optional[float] = None,
    alpha_allcaps: Optional[float] = None,
    alpha_latin_ext: Optional[float] = None,
    alpha_utf8_prefix: Optional[float] = None,
    alpha_zh_soft: Optional[float] = None,
    profile_label: Optional[str] = None,
    probe_sha256: Optional[str] = None,
) -> Dict[str, object]:
    """Export a Rank-1 GGUF LoRA (`output.weight.lora_a`, `output.weight.lora_b`)
    for llama.cpp (`--lora`), with alpha = rank = 1.0 (effective scale = 1.0).

    Defaults to `f32` (`~0.96 MiB`, `a_scale = 1.0`) to guarantee 4-byte GPU row alignment
    on Rank-1 `lora_b` (`ne = [1, n_vocab]`) and exact FP32 arithmetic without FP16 rounding loss.
    Optional `lora_dtype="f16"` exports `~0.48 MiB` with `a_scale = 16.0`.
    """
    if lora_dtype not in ("f32", "f16"):
        raise ValueError(f"Unsupported lora_dtype={lora_dtype!r} (expected 'f32' or 'f16')")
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
    ban_set = set(clean_ban_ids)

    if lora_dtype == "f32":
        ggml_type = GGML_TYPE_F32
        a_scale = 1.0
        lora_a = np.ascontiguousarray(a_ja, dtype="<f4").reshape(rank, n_embd)
        lora_b = np.zeros((n_vocab, rank), dtype="<f4")
        if fpen > 0.0:
            for tid in clean_ban_ids:
                lora_b[tid, 0] = -fpen
        for tid, pen in clean_penalties.items():
            if tid not in ban_set:
                lora_b[tid, 0] = -pen
        a_bytes = lora_a.tobytes()
        b_bytes = lora_b.tobytes()
    else:
        ggml_type = GGML_TYPE_F16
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
            if fpen > 0.0:
                for tid in clean_ban_ids:
                    lora_b_f32[tid, 0] = -fpen / a_scale
            for tid, pen in clean_penalties.items():
                if tid not in ban_set:
                    lora_b_f32[tid, 0] = -pen / a_scale
            lora_b = lora_b_f32.astype("<f2")
        if not np.isfinite(lora_a.astype(np.float32)).all() or not np.isfinite(lora_b.astype(np.float32)).all():
            raise ValueError("Non-finite FP16 value produced in LoRA export")
        a_bytes = np.ascontiguousarray(lora_a, dtype="<f2").tobytes()
        b_bytes = np.ascontiguousarray(lora_b, dtype="<f2").tobytes()

    desc_parts = [f"v{KIT_VERSION}", f"Rank-1 {lora_dtype.upper()}"]
    if profile_label:
        desc_parts.append(profile_label)
    if alpha_lower is not None and alpha_title is not None:
        desc_parts.append(f"a={alpha_lower:.2g}/t={alpha_title:.2g}")
    general_name = f"Qwen4-35B-A3B Conditional Japanese Fix LoRA ({', '.join(desc_parts)})"

    kvs = [
        plh._kv_str("general.architecture", architecture),
        plh._kv_str("general.type", "adapter"),
        plh._kv_str("general.name", general_name),
        plh._kv_str("general.license", "apache-2.0"),
        plh._kv_u32("general.alignment", 32),
        plh._kv_str("adapter.type", "lora"),
        _kv_f32("adapter.lora.alpha", float(rank)),
        plh._kv_str("qwen4_ja_kit.version", KIT_VERSION),
    ]
    if profile_label:
        kvs.append(plh._kv_str("qwen4_ja_kit.profile", profile_label))
    if probe_sha256:
        kvs.append(plh._kv_str("qwen4_ja_kit.probe_sha256", probe_sha256))
    if alpha_lower is not None:
        kvs.append(_kv_f32("qwen4_ja_kit.alpha_lower", alpha_lower))
    if alpha_title is not None:
        kvs.append(_kv_f32("qwen4_ja_kit.alpha_title", alpha_title))
    if alpha_allcaps is not None and (alpha_allcaps > 0.0 or profile_label == "novel"):
        kvs.append(_kv_f32("qwen4_ja_kit.alpha_allcaps", alpha_allcaps))
    if alpha_latin_ext is not None and (alpha_latin_ext > 0.0 or profile_label == "novel"):
        kvs.append(_kv_f32("qwen4_ja_kit.alpha_latin_ext", alpha_latin_ext))
    if alpha_utf8_prefix is not None and (alpha_utf8_prefix > 0.0 or profile_label == "novel"):
        kvs.append(_kv_f32("qwen4_ja_kit.alpha_utf8_prefix", alpha_utf8_prefix))
    if alpha_zh_soft is not None and (alpha_zh_soft > 0.0 or profile_label == "novel"):
        kvs.append(_kv_f32("qwen4_ja_kit.alpha_zh_soft", alpha_zh_soft))

    b_off = ((len(a_bytes) + 31) // 32) * 32

    hdr = b"GGUF" + struct.pack("<IQQ", 3, 2, len(kvs)) + b"".join(kvs)
    hdr += plh._gguf_str("output.weight.lora_a") + struct.pack("<I", 2) + struct.pack("<QQ", n_embd, rank)
    hdr += struct.pack("<IQ", ggml_type, 0)
    hdr += plh._gguf_str("output.weight.lora_b") + struct.pack("<I", 2) + struct.pack("<QQ", rank, n_vocab)
    hdr += struct.pack("<IQ", ggml_type, b_off)
    hdr += b"\x00" * ((-len(hdr)) % 32)

    tmp = plh._make_temp_path(out_lora)
    file_hasher = hashlib.sha256()
    try:
        with open(tmp, "wb") as f:
            f.write(hdr)
            file_hasher.update(hdr)
            f.write(a_bytes)
            file_hasher.update(a_bytes)
            pad_mid = b"\x00" * (b_off - len(a_bytes))
            if pad_mid:
                f.write(pad_mid)
                file_hasher.update(pad_mid)
            f.write(b_bytes)
            file_hasher.update(b_bytes)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, out_lora)
    except Exception:
        tmp.unlink(missing_ok=True)
        raise

    return {
        "mode": "export-lora-gguf",
        "architecture": architecture,
        "dtype": lora_dtype,
        "rank": rank,
        "alpha": float(rank),
        "lora_a_ne": [n_embd, rank],
        "lora_b_ne": [rank, n_vocab],
        "foreign_rows": len(clean_ban_ids) if fpen > 0.0 else 0,
        "foreign_penalty": fpen,
        "en_prose_rows": len(clean_penalties),
        "probe_l2_norm": round(float(np.linalg.norm(a_ja)), 6),
        "output_bytes": out_lora.stat().st_size,
        "output_path": str(out_lora),
        "file_sha256": file_hasher.hexdigest(),
    }


def _resolve_profile_alphas(
    profile: Optional[str],
    alpha_lower: Optional[float],
    alpha_title: Optional[float],
) -> Tuple[str, float, float]:
    eff_profile = profile if profile is not None else "coding"
    if eff_profile not in PROFILE_PRESETS:
        raise ValueError(f"Unknown profile {eff_profile!r} (expected one of {sorted(PROFILE_PRESETS)})")
    base_l, base_t = PROFILE_PRESETS[eff_profile]
    eff_l = base_l if alpha_lower is None else float(alpha_lower)
    eff_t = base_t if alpha_title is None else float(alpha_title)
    return eff_profile, eff_l, eff_t


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(
        description="Build conditional Japanese LM heads (Strata standalone, full GGUF, & llama.cpp Rank-1 LoRA)."
    )
    ap.add_argument("--gguf", required=True, type=Path, help="Source Qwen4 GGUF containing output.weight")
    ap.add_argument("--probe", required=True, type=Path, help="2048-d probe file (.npz, .json, or raw f32 .bin)")
    ap.add_argument("--vocab-source", type=Path, default=None, help="Optional vocab.json/tokenizer.json/GGUF")
    ap.add_argument(
        "--preset",
        choices=("ja-strict", "ja-zh-only", "ja-scripts-only", "ja-strict-plus-extra"),
        default="ja-strict",
        help="Hard-ban preset (default: ja-strict)",
    )
    ap.add_argument(
        "--ban-file",
        type=Path,
        default=None,
        help="Optional pre-generated logit_bias.json, logit_bias_pairs.json, or ban_ids.txt replacing preset hard-ban IDs",
    )
    ap.add_argument("--extra-zh-phrases", type=Path, default=None, help="Optional extra UTF-8 exact-token ban file")
    ap.add_argument("--keep-cyrillic", action="store_true", help="Do not hard-ban Cyrillic tokens")
    ap.add_argument("--keep-hangul", action="store_true", help="Do not hard-ban Hangul tokens")
    ap.add_argument("--keep-vietnamese", action="store_true", help="Do not hard-ban Vietnamese toned/horn vowel tokens")
    ap.add_argument(
        "--keep-incomplete-utf8-prefixes",
        action="store_true",
        help="Do not statically hard-ban 2-byte incomplete UTF-8 prefixes whose completions are banned",
    )
    ap.add_argument("--extract-cond-head-gguf", type=Path, default=None, help="Output standalone Strata head GGUF")
    ap.add_argument(
        "--out-full-gguf",
        type=Path,
        default=None,
        help="Output conditionally patched full/shard GGUF (for llama.cpp / Ollama / LM Studio)",
    )
    ap.add_argument("--export-lora-gguf", type=Path, default=None, help="Output llama.cpp Rank-1 LoRA GGUF")
    ap.add_argument(
        "--lora-dtype",
        choices=("f32", "f16"),
        default="f32",
        help="LoRA tensor dtype: f32 (default, ~0.96 MiB, 4-byte CUDA aligned) or f16 (~0.48 MiB)",
    )
    ap.add_argument(
        "--lora-arch",
        default=None,
        help="Override general.architecture in exported LoRA GGUF (default: source GGUF architecture)",
    )
    ap.add_argument(
        "--profile",
        choices=tuple(sorted(PROFILE_PRESETS.keys())),
        default=None,
        help="Steering preset: coding (2.0/0.8, default, strictly code-safe) or novel (3.0/1.8 + allowlist-inverted escape closure). Explicit --alpha-* overrides profile.",
    )
    ap.add_argument("--alpha-lower", type=float, default=None, help="Conditional logit penalty on lowercase EN / escape tokens")
    ap.add_argument("--alpha-title", type=float, default=None, help="Conditional logit penalty on TitleCase EN prose")
    ap.add_argument("--alpha-allcaps", type=float, default=None, help="Conditional penalty on non-allowlisted ALLCAPS (novel default: 2.2, coding: 0.0)")
    ap.add_argument("--alpha-latin-ext", type=float, default=None, help="Conditional penalty on Latin-1/Ext accented tokens (novel default: 3.0, coding: 0.0)")
    ap.add_argument("--alpha-utf8-prefix", type=float, default=None, help="Conditional penalty on JIS1-safe/high-ban 2-byte incomplete UTF-8 prefixes (default: 5.0 for coding & novel; 0 disables)")
    ap.add_argument("--alpha-zh-soft", type=float, default=None, help="Conditional penalty on curated JIS-Chinese soft tokens (default: 2.5 for coding & novel; 0 disables)")
    ap.add_argument("--zh-soft-file", type=Path, default=None, help="Optional UTF-8 file of extra JIS-Chinese tokens for soft conditional damping")
    ap.add_argument("--foreign-penalty", type=float, default=6.0, help="Conditional foreign penalty in LoRA mode (default: 6.0)")
    ap.add_argument("--no-weighted-q6k", action="store_true", help="Disable h_sq_mean importance-weighted Q6_K re-quantization even if present in .npz probe")
    ap.add_argument("--force-repatch", action="store_true", help="Allow patching a GGUF that already contains qwen4_ja_kit.* metadata (guards against accidental double-steering)")
    ap.add_argument("--no-hash", action="store_true", help="Skip SHA-256 computation for maximum speed on full GGUFs")
    ap.add_argument(
        "--allow-nonsplit-name",
        action="store_true",
        help="Allow --out-full-gguf filename not matching -0000X-of-0000Y.gguf on split shards",
    )
    args = ap.parse_args(argv)

    if args.extract_cond_head_gguf is None and args.out_full_gguf is None and args.export_lora_gguf is None:
        ap.error("Specify at least one of --extract-cond-head-gguf, --out-full-gguf, or --export-lora-gguf.")

    if args.ban_file is not None and (
        args.keep_cyrillic
        or args.keep_hangul
        or args.keep_vietnamese
        or args.extra_zh_phrases is not None
    ):
        ap.error("--ban-file cannot be combined with --keep-cyrillic/--keep-hangul/--keep-vietnamese/--extra-zh-phrases.")

    eff_profile, eff_alpha_lower, eff_alpha_title = _resolve_profile_alphas(
        args.profile, args.alpha_lower, args.alpha_title
    )
    extra_def = PROFILE_EXTRA_DEFAULTS[eff_profile]
    eff_alpha_allcaps = extra_def["alpha_allcaps"] if args.alpha_allcaps is None else float(args.alpha_allcaps)
    eff_alpha_latin_ext = extra_def["alpha_latin_ext"] if args.alpha_latin_ext is None else float(args.alpha_latin_ext)
    eff_alpha_utf8_pref = extra_def["alpha_utf8_prefix"] if args.alpha_utf8_prefix is None else float(args.alpha_utf8_prefix)
    eff_alpha_zh_soft = extra_def["alpha_zh_soft"] if args.alpha_zh_soft is None else float(args.alpha_zh_soft)
    for name, val in (
        ("--alpha-lower", eff_alpha_lower),
        ("--alpha-title", eff_alpha_title),
        ("--alpha-allcaps", eff_alpha_allcaps),
        ("--alpha-latin-ext", eff_alpha_latin_ext),
        ("--alpha-utf8-prefix", eff_alpha_utf8_pref),
        ("--alpha-zh-soft", eff_alpha_zh_soft),
        ("--foreign-penalty", args.foreign_penalty),
    ):
        if not math.isfinite(val) or val < 0.0:
            ap.error(f"{name} must be finite and >= 0 (got {val!r})")

    resolved_vsrc = gbl.resolve_vocab_source_path(args.vocab_source) if args.vocab_source is not None else None
    all_outputs = [args.extract_cond_head_gguf, args.out_full_gguf, args.export_lora_gguf]
    plh._assert_distinct_paths(
        [args.gguf, args.probe, args.vocab_source, resolved_vsrc, args.ban_file, args.extra_zh_phrases, args.zh_soft_file],
        all_outputs,
    )

    existing_kit_meta = plh.read_gguf_kit_metadata(args.gguf)
    if existing_kit_meta and not args.force_repatch:
        lora_only = (
            args.export_lora_gguf is not None
            and args.extract_cond_head_gguf is None
            and args.out_full_gguf is None
        )
        is_cond_patched = ("qwen4_ja_kit.profile" in existing_kit_meta) or ("qwen4_ja_kit.alpha_lower" in existing_kit_meta)
        # Allow LoRA-only export with --foreign-penalty 0 on a zero-only head (per module docstring),
        # while strictly refusing double-steering on already conditional heads or any baked head/full output.
        if not (lora_only and not is_cond_patched and float(args.foreign_penalty) == 0.0):
            raise ValueError(
                f"Source GGUF {args.gguf} already contains qwen4_ja_kit metadata ({sorted(existing_kit_meta.keys())}); "
                "refusing to double-steer. Pass --force-repatch to override explicitly."
            )

    info = plh.inspect_gguf_tensor(args.gguf)
    # Protect companion split shards from being overwritten by ANY output (standalone head, full GGUF, or LoRA)
    plh._protect_split_siblings(args.gguf, all_outputs, info)
    ne0 = int(info["ne0"])
    n_vocab = int(info["ne1"])
    type_name = str(info["type_name"])

    # Preflight baked output requirements BEFORE loading/writing anything
    if args.extract_cond_head_gguf is not None or args.out_full_gguf is not None:
        _assert_supported_cond_type(type_name)
    if args.out_full_gguf is not None:
        plh._validate_split_output_path(
            args.gguf, args.out_full_gguf, info, allow_nonsplit_name=args.allow_nonsplit_name
        )

    a_ja, h_sq_mean, probe_meta, probe_sha256 = load_probe_bundle(args.probe)
    if a_ja.shape != (ne0,):
        raise ValueError(f"Probe dim mismatch: a_ja has {a_ja.shape}, expected ({ne0},)")
    if args.no_weighted_q6k:
        h_sq_mean = None

    # Load vocabulary once (required for both special-token protection and conditional EN classification)
    vsrc = resolved_vsrc if resolved_vsrc is not None else args.gguf
    try:
        entries, hint, explicit_special = gbl.load_vocab_with_specials(vsrc)
    except ValueError as exc:
        raise ValueError(
            f"{exc}. If this GGUF shard does not embed tokenizer metadata, pass "
            f"--vocab-source <shard_with_tokenizer|vocab.json|tokenizer.json>."
        ) from exc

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
            b1 = gbl.decode_token_raw_bytes(tok, mode, u2b)
            b2 = gbl.decode_token_raw_bytes(g_map[tid][0], g_map[tid][1], u2b)
            if t1 != t2 or b1 != b2:
                raise ValueError(
                    f"External --vocab-source {args.vocab_source} disagrees with tokenizer embedded in {args.gguf} "
                    f"at token ID {tid}: {t1!r}/{b1!r} != {t2!r}/{b2!r}"
                )

    ban_source_meta: Dict[str, object] = {}
    if args.ban_file is not None:
        raw_ban_ids, ignored_soft = plh.load_hard_ban_ids_from_file(args.ban_file, n_vocab=n_vocab)
        hard_ban_ids = [tid for tid in sorted(set(raw_ban_ids)) if 0 <= tid < hint and tid not in explicit_special]
        if not hard_ban_ids:
            raise ValueError(f"ban_file {args.ban_file} produced 0 effective non-special hard-ban token IDs")
        ban_source_meta = {
            "source": "ban_file",
            "ban_file": str(args.ban_file),
            "ignored_soft_bias_count": ignored_soft,
            "skipped_special_guard": len(set(raw_ban_ids)) - len(hard_ban_ids),
        }
    else:
        cats = gbl.resolve_ban_categories(
            args.preset,
            keep_cyrillic=args.keep_cyrillic,
            keep_hangul=args.keep_hangul,
            keep_vietnamese=args.keep_vietnamese,
        )
        zh_phrases: Set[str] = set()
        if "zh_exact_phrases" in cats:
            zh_phrases.update(gbl.STRICT_SAFE_ZH_EXACT_TOKENS)
        if args.extra_zh_phrases is not None:
            cats.add("zh_exact_phrases")
            for line in args.extra_zh_phrases.read_text(encoding="utf-8-sig").splitlines():
                s = line.strip()
                if s and not s.startswith("#"):
                    zh_phrases.add(s)
        plan = gbl.build_ban_plan(
            entries,
            special_start=hint,
            special_ids=explicit_special,
            categories=cats,
            zh_exact_phrases=zh_phrases,
            soft_en_prose=False,
            protect_tech_code=False,
            ban_incomplete_utf8_prefixes=not args.keep_incomplete_utf8_prefixes,
        )
        hard_ban_ids = [tid for tid in plan["banned_ids"] if 0 <= tid < hint and tid not in explicit_special]  # type: ignore[union-attr]
        ban_source_meta = {
            "source": "preset",
            "preset": args.preset,
            "counts_by_category": plan["counts_by_category"],
        }

    soft_utf8_prefix_ids: Set[int] = set()
    soft_utf8_policy = "disabled"
    if eff_alpha_utf8_pref > 0.0 and not args.keep_incomplete_utf8_prefixes:
        eff_cats = gbl.resolve_ban_categories(
            args.preset,
            keep_cyrillic=args.keep_cyrillic,
            keep_hangul=args.keep_hangul,
            keep_vietnamese=args.keep_vietnamese,
        )
        jis1_safe_map = gbl.collect_jis1_safe_cjk_2byte_prefixes(
            entries,
            special_start=hint,
            special_ids=explicit_special,
            categories=eff_cats,
            hard_ban_set=set(hard_ban_ids),
        )
        if eff_profile == "novel":
            _, soft_utf8_map = gbl.classify_incomplete_utf8_2byte_prefixes(
                entries, special_start=hint, special_ids=explicit_special, categories=eff_cats
            )
            soft_utf8_prefix_ids = (set(soft_utf8_map.keys()) | set(jis1_safe_map.keys())) - set(hard_ban_ids)
            soft_utf8_policy = f"novel_high_and_jis1_safe:{args.preset}"
        else:
            soft_utf8_prefix_ids = set(jis1_safe_map.keys()) - set(hard_ban_ids)
            soft_utf8_policy = f"jis1_safe_cjk:{args.preset}"

    zh_soft_set: Set[str] = set(ZH_SOFT_DEFAULT)
    if args.zh_soft_file is not None:
        for line in args.zh_soft_file.read_text(encoding="utf-8-sig").splitlines():
            s = line.strip()
            if s and not s.startswith("#"):
                zh_soft_set.add(s)

    en_penalties, en_counts = build_conditional_en_penalties(
        entries,
        hard_ban_set=set(hard_ban_ids),
        special_start=hint,
        special_ids=explicit_special,
        profile=eff_profile,
        alpha_lower=eff_alpha_lower,
        alpha_title=eff_alpha_title,
        alpha_allcaps=eff_alpha_allcaps,
        alpha_latin_ext=eff_alpha_latin_ext,
        alpha_utf8_prefix=eff_alpha_utf8_pref,
        alpha_zh_soft=eff_alpha_zh_soft,
        soft_utf8_prefix_ids=soft_utf8_prefix_ids,
        zh_soft_tokens=zh_soft_set,
    )

    compute_hash = not args.no_hash
    preset_label = f"ja-cond-{eff_profile}-a{eff_alpha_lower:.2g}-t{eff_alpha_title:.2g}"
    out_summary: Dict[str, object] = {
        "ok": True,
        "version": KIT_VERSION,
        "preset": args.preset if args.ban_file is None else args.ban_file.stem,
        "ban_resolution": ban_source_meta,
        "soft_utf8_prefix_policy": soft_utf8_policy,
        "profile": eff_profile,
        "alpha_lower": eff_alpha_lower,
        "alpha_title": eff_alpha_title,
        "alpha_allcaps": eff_alpha_allcaps,
        "alpha_latin_ext": eff_alpha_latin_ext,
        "alpha_utf8_prefix": eff_alpha_utf8_pref,
        "alpha_zh_soft": eff_alpha_zh_soft,
        "probe_l2_norm": round(float(np.linalg.norm(a_ja)), 6),
        "probe_sha256": probe_sha256,
        "probe_has_h_sq_mean": h_sq_mean is not None,
        "probe_meta": probe_meta,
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
            preset_label=preset_label,
            profile_label=eff_profile,
            alpha_lower=eff_alpha_lower,
            alpha_title=eff_alpha_title,
            alpha_allcaps=eff_alpha_allcaps,
            alpha_latin_ext=eff_alpha_latin_ext,
            alpha_utf8_prefix=eff_alpha_utf8_pref,
            alpha_zh_soft=eff_alpha_zh_soft,
            probe_sha256=probe_sha256,
            h_sq_mean=h_sq_mean,
            compute_hash=compute_hash,
            force_repatch=args.force_repatch,
        )
    if args.out_full_gguf is not None:
        out_summary["full_gguf"] = patch_full_cond_gguf(
            args.gguf,
            args.out_full_gguf,
            a_ja,
            hard_ban_ids,
            en_penalties,
            preset_label=preset_label,
            profile_label=eff_profile,
            alpha_lower=eff_alpha_lower,
            alpha_title=eff_alpha_title,
            alpha_allcaps=eff_alpha_allcaps,
            alpha_latin_ext=eff_alpha_latin_ext,
            alpha_utf8_prefix=eff_alpha_utf8_pref,
            alpha_zh_soft=eff_alpha_zh_soft,
            probe_sha256=probe_sha256,
            h_sq_mean=h_sq_mean,
            compute_hash=compute_hash,
            allow_nonsplit_name=args.allow_nonsplit_name,
            force_repatch=args.force_repatch,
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
            lora_dtype=args.lora_dtype,
            alpha_lower=eff_alpha_lower,
            alpha_title=eff_alpha_title,
            alpha_allcaps=eff_alpha_allcaps,
            alpha_latin_ext=eff_alpha_latin_ext,
            alpha_utf8_prefix=eff_alpha_utf8_pref,
            alpha_zh_soft=eff_alpha_zh_soft,
            profile_label=eff_profile,
            probe_sha256=probe_sha256,
        )

    print(json.dumps(out_summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
