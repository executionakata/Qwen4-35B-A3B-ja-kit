#!/usr/bin/env python3
"""Generic ratio and layer-wise PEFT LoRA merger for Qwen4-35B-A3B GGUF models.

Zero third-party dependencies beyond `numpy` (no `torch`, `safetensors`, or `gguf` package required).

Key capabilities proven across Qwen4-35B-A3B standard, Japanese-tuned, and uncensored GGUF builds:
  1. Generic HF PEFT LoRA loading (`adapter_model.safetensors` + `adapter_config.json`, F32/F16/BF16).
  2. Verified Qwen4 Gated DeltaNet (GDN / SSM) head permutation (`(n_k, v_per_k, d_h) -> (v_per_k, n_k, d_h)`)
     on `attn_qkv.weight` (V slice), `attn_gate.weight` (Z), and `ssm_out.weight` (out_proj cols).
  3. Uniform ratio (`--scale 0.50` / `0.35`) OR arbitrary per-layer schedules
     (`--layer-scales "0-19:0.20,20-39:0.80"` or `--layer-scales-file schedule.json`).
  4. Three precision-preserving write paths (all untouched tensors including `output.weight` and
     imatrix MoE experts remain 100% byte-identical):
       - Native float tensors (`BF16` / `F16` / `F32`): merged in float32 and written back natively.
       - Optional hybrid BF16 reference (`--bf16-ref` + optional `--base-q8-ref`): when targeting a `Q8_0`
         GGUF, tensors matching `--base-q8-ref` are merged from `--bf16-ref` in float32 and quantized
         once to `Q8_0` (zero double-quantization loss).
       - Direct `Q8_0` preservation (`--q8-rounding stochastic`, default): for `Q8_0` tensors already on
         a `Q8_0` grid (e.g., abliterated / Heretic / fine-tuned GGUFs), deterministic SHA-256-seeded
         unbiased stochastic rounding prevents nearest-rounding grid collapse (`proj ~= 0.03 -> 0.50/0.35`)
         while keeping exact bit-identity on zero-delta blocks.
  5. Built-in fail-closed `--dry-run` compatibility check and post-write `--verify` (bit-exact match,
     projection ratio telemetry, and untouched-tensor byte-identity audit).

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
import time
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT / "head") not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT / "head"))

import patch_lm_head_ja as plh  # noqa: E402

# Default Hugging Face PEFT -> Qwen4 GGUF tensor suffix mapping (Attention + Gated DeltaNet SSM)
QWEN4_HF_TO_GGUF_MODULE_MAP: Dict[str, str] = {
    "linear_attn.in_proj_qkv": "attn_qkv.weight",
    "linear_attn.in_proj_z": "attn_gate.weight",
    "linear_attn.out_proj": "ssm_out.weight",
    "self_attn.q_proj": "attn_q.weight",
    "self_attn.k_proj": "attn_k.weight",
    "self_attn.v_proj": "attn_v.weight",
    "self_attn.o_proj": "attn_output.weight",
}

# Target GGML tensor types supported for direct weight merging
SUPPORTED_MERGE_TYPES: Dict[str, int] = {
    "F32": 0,
    "F16": 1,
    "Q8_0": 8,
    "BF16": 30,
}

# Verified Qwen4-35B-A3B Gated DeltaNet defaults: 16 K-heads, 2 V-heads per K-head (32 total V-heads), head_dim=128
DEFAULT_GDN_N_K_HEADS = 16
DEFAULT_GDN_V_PER_K = 2
DEFAULT_GDN_HEAD_DIM = 128

_LAYER_RANGE_RE = re.compile(r"^\s*(\d+)(?:\s*-\s*(\d+))?\s*:\s*([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)\s*$")
_COPY_CHUNK_BYTES = 32 * 1024 * 1024


# ---------------------------------------------------------------------------
# Numeric & GGML quantization primitives (pure NumPy, exact GGML wire layout)
# ---------------------------------------------------------------------------

def bf16_bytes_to_f32(raw_u8: np.ndarray, shape: Tuple[int, ...]) -> np.ndarray:
    u16 = np.ascontiguousarray(raw_u8, dtype=np.uint8).view(np.uint16).reshape(shape)
    u32 = u16.astype(np.uint32) << np.uint32(16)
    return u32.view(np.float32)


def f32_to_bf16_bytes(x: np.ndarray) -> bytes:
    """Round-to-nearest-even float32 -> bfloat16 bytes."""
    x32 = np.ascontiguousarray(x, dtype=np.float32)
    if not np.isfinite(x32).all():
        raise ValueError("Non-finite float32 values cannot be encoded to BF16")
    u32 = x32.view(np.uint32)
    bias = ((u32 >> np.uint32(16)) & np.uint32(1)) + np.uint32(0x7FFF)
    bf16 = ((u32 + bias) >> np.uint32(16)).astype(np.uint16)
    return bf16.tobytes()


def f16_bytes_to_f32(raw_u8: np.ndarray, shape: Tuple[int, ...]) -> np.ndarray:
    return np.ascontiguousarray(raw_u8, dtype=np.uint8).view(np.float16).reshape(shape).astype(np.float32)


def f32_to_f16_bytes(x: np.ndarray) -> bytes:
    x32 = np.ascontiguousarray(x, dtype=np.float32)
    if not np.isfinite(x32).all():
        raise ValueError("Non-finite float32 values cannot be encoded to F16")
    x16 = x32.astype(np.float16)
    if not np.isfinite(x16).all():
        raise ValueError("Overflow to Inf when converting float32 to F16")
    return x16.tobytes()


def f32_bytes_to_f32(raw_u8: np.ndarray, shape: Tuple[int, ...]) -> np.ndarray:
    return np.ascontiguousarray(raw_u8, dtype=np.uint8).view(np.float32).reshape(shape).copy()


def f32_to_f32_bytes(x: np.ndarray) -> bytes:
    x32 = np.ascontiguousarray(x, dtype=np.float32)
    if not np.isfinite(x32).all():
        raise ValueError("Non-finite float32 values cannot be written to F32 tensor")
    return x32.tobytes()


def dequantize_q8_0(raw_u8: np.ndarray, shape: Tuple[int, ...]) -> np.ndarray:
    """Exact GGML Q8_0 dequantization (32 floats / 34 bytes per block: float16 d + 32 int8 qs)."""
    total = int(np.prod(shape))
    if total <= 0 or (total % 32) != 0:
        raise ValueError(f"Q8_0 element count must be a positive multiple of 32, got {total}")
    nblk = total // 32
    expected_bytes = nblk * 34
    arr = np.ascontiguousarray(raw_u8, dtype=np.uint8)
    if arr.size != expected_bytes:
        raise ValueError(f"Q8_0 byte size mismatch: got {arr.size}, expected {expected_bytes}")
    b = arr.reshape(nblk, 34)
    d = b[:, :2].copy().view(np.float16).astype(np.float32)
    if not np.isfinite(d).all():
        raise ValueError("Non-finite float16 scale detected in Q8_0 tensor")
    q = b[:, 2:].view(np.int8).astype(np.float32)
    return (q * d).reshape(shape)


def quantize_q8_0_nearest_bytes(x: np.ndarray) -> bytes:
    """Standard GGML Q8_0 round-to-nearest quantization: 32 floats -> [float16 d (2B), int8 qs (32B)]."""
    x32 = np.ascontiguousarray(x, dtype=np.float32)
    if x32.size == 0 or (x32.size % 32) != 0:
        raise ValueError(f"Q8_0 quantization requires element count multiple of 32, got {x32.size}")
    if not np.isfinite(x32).all():
        raise ValueError("Non-finite float32 values cannot be quantized to Q8_0")
    blocks = x32.reshape(-1, 32)
    amax = np.max(np.abs(blocks), axis=1)
    d_f16 = (amax / np.float32(127.0)).astype(np.float16)
    d_back = d_f16.astype(np.float32)
    inv_d = np.where(d_back != 0.0, np.float32(1.0) / d_back, np.float32(0.0))
    q = np.rint(blocks * inv_d[:, None]).clip(-127.0, 127.0).astype(np.int8)
    out = np.empty((blocks.shape[0], 34), dtype=np.uint8)
    out[:, :2] = d_f16.view(np.uint8).reshape(-1, 2)
    out[:, 2:] = q.view(np.uint8)
    return out.tobytes()


def quantize_q8_0_stochastic_bytes(
    x: np.ndarray,
    seed: int,
    *,
    orig_raw_bytes: Optional[bytes] = None,
    delta_f32: Optional[np.ndarray] = None,
) -> bytes:
    """Deterministic unbiased stochastic rounding to GGML Q8_0.

    Why this matters when merging a small scaled LoRA delta (`scale = 0.35` or `0.50`) directly
    onto weights that already sit on an existing `Q8_0` grid:
      - Standard nearest rounding (`np.rint`) rounds small sub-LSB perturbations (`|delta| < 0.5*d`)
        almost entirely back to the original integer, collapsing effective projection ratios to ~0.03.
      - Unbiased stochastic rounding sets `q = floor(y) + Bernoulli(y - floor(y))` using a deterministic
        PRNG seeded from `(tensor_name, scale)`, guaranteeing `E[W_new - W_orig] == scale * delta`
        and recovering full ~`0.350` / `0.500` projection ratios across every tensor.
      - When `orig_raw_bytes` and `delta_f32` are supplied, any block whose `delta` is identically zero
        preserves its exact original 34 bytes (zero extra noise).
    """
    x32 = np.ascontiguousarray(x, dtype=np.float32)
    if x32.size == 0 or (x32.size % 32) != 0:
        raise ValueError(f"Q8_0 quantization requires element count multiple of 32, got {x32.size}")
    if not np.isfinite(x32).all():
        raise ValueError("Non-finite float32 values cannot be quantized to Q8_0")
    blocks = x32.reshape(-1, 32)
    nblk = blocks.shape[0]
    amax = np.max(np.abs(blocks), axis=1)
    d_f16 = (amax / np.float32(127.0)).astype(np.float16)
    d_back = d_f16.astype(np.float32)
    inv_d = np.where(d_back != 0.0, np.float32(1.0) / d_back, np.float32(0.0))
    y = blocks * inv_d[:, None]
    fl = np.floor(y)
    frac = y - fl
    rng = np.random.default_rng(int(seed) & 0xFFFFFFFFFFFFFFFF)
    u = rng.random(y.shape, dtype=np.float32)
    q = (fl + (u < frac).astype(np.float32)).clip(-127.0, 127.0).astype(np.int8)

    out = np.empty((nblk, 34), dtype=np.uint8)
    out[:, :2] = d_f16.view(np.uint8).reshape(nblk, 2)
    out[:, 2:] = q.view(np.uint8)

    if orig_raw_bytes is not None and delta_f32 is not None:
        orig_u8 = np.frombuffer(orig_raw_bytes, dtype=np.uint8).reshape(nblk, 34)
        d_blocks = np.ascontiguousarray(delta_f32, dtype=np.float32).reshape(nblk, 32)
        zero_mask = np.all(d_blocks == 0.0, axis=1)
        if np.any(zero_mask):
            out[zero_mask] = orig_u8[zero_mask]

    return out.tobytes()


def deterministic_tensor_seed(tensor_name: str, scale: float, salt: str = "") -> int:
    key = f"{tensor_name}:{scale:.6f}:{salt}".encode("utf-8")
    return int(hashlib.sha256(key).hexdigest()[:16], 16)


def decode_tensor_f32(raw_bytes: bytes, type_name: str, shape: Tuple[int, ...]) -> np.ndarray:
    u8 = np.frombuffer(raw_bytes, dtype=np.uint8)
    if type_name == "BF16":
        return bf16_bytes_to_f32(u8, shape)
    if type_name == "F16":
        return f16_bytes_to_f32(u8, shape)
    if type_name == "F32":
        return f32_bytes_to_f32(u8, shape)
    if type_name == "Q8_0":
        return dequantize_q8_0(u8, shape)
    raise ValueError(f"Unsupported tensor type for LoRA merge: {type_name}")


def encode_tensor_bytes(
    w_f32: np.ndarray,
    type_name: str,
    *,
    q8_rounding: str = "nearest",
    seed: int = 0,
    orig_raw_bytes: Optional[bytes] = None,
    delta_f32: Optional[np.ndarray] = None,
) -> bytes:
    if type_name == "BF16":
        return f32_to_bf16_bytes(w_f32)
    if type_name == "F16":
        return f32_to_f16_bytes(w_f32)
    if type_name == "F32":
        return f32_to_f32_bytes(w_f32)
    if type_name == "Q8_0":
        if q8_rounding == "stochastic":
            return quantize_q8_0_stochastic_bytes(
                w_f32, seed, orig_raw_bytes=orig_raw_bytes, delta_f32=delta_f32
            )
        if q8_rounding == "nearest":
            return quantize_q8_0_nearest_bytes(w_f32)
        raise ValueError(f"Unknown q8_rounding mode: {q8_rounding!r}")
    raise ValueError(f"Unsupported tensor type for LoRA merge: {type_name}")


# ---------------------------------------------------------------------------
# Pure-Python Safetensors & PEFT LoRA loader (supports F32, F16, BF16)
# ---------------------------------------------------------------------------

def load_safetensors_as_f32(path: Path) -> Dict[str, np.ndarray]:
    """Read a `.safetensors` file into float32 NumPy arrays with strict bounds validation."""
    file_size = path.stat().st_size
    if file_size < 8:
        raise ValueError(f"Safetensors file too small ({file_size} bytes): {path}")
    with path.open("rb") as f:
        hlen = struct.unpack("<Q", plh._read_exact(f, 8))[0]
        if hlen == 0 or 8 + hlen > file_size:
            raise ValueError(f"Invalid safetensors header length {hlen} (file_size={file_size}): {path}")
        hdr = json.loads(plh._read_exact(f, hlen).decode("utf-8"))
        if not isinstance(hdr, dict):
            raise ValueError(f"Safetensors header must be a JSON object: {path}")
        data_base = 8 + hlen
        out: Dict[str, np.ndarray] = {}
        for k, meta in hdr.items():
            if k == "__metadata__":
                continue
            dtype = meta["dtype"]
            shape = tuple(int(d) for d in meta["shape"])
            start, end = int(meta["data_offsets"][0]), int(meta["data_offsets"][1])
            if start < 0 or end < start or data_base + end > file_size:
                raise ValueError(
                    f"Out-of-bounds safetensors slice [{start}, {end}) for {k!r} (file_size={file_size})"
                )
            f.seek(data_base + start)
            raw = plh._read_exact(f, end - start)
            if dtype == "F32":
                expected = int(np.prod(shape)) * 4
                if len(raw) != expected:
                    raise ValueError(f"Safetensors byte mismatch for {k!r}: {len(raw)} != {expected}")
                arr = np.frombuffer(raw, dtype=np.float32).reshape(shape).copy()
            elif dtype == "F16":
                expected = int(np.prod(shape)) * 2
                if len(raw) != expected:
                    raise ValueError(f"Safetensors byte mismatch for {k!r}: {len(raw)} != {expected}")
                arr = np.frombuffer(raw, dtype=np.float16).reshape(shape).astype(np.float32)
            elif dtype == "BF16":
                expected = int(np.prod(shape)) * 2
                if len(raw) != expected:
                    raise ValueError(f"Safetensors byte mismatch for {k!r}: {len(raw)} != {expected}")
                arr = bf16_bytes_to_f32(np.frombuffer(raw, dtype=np.uint8), shape)
            else:
                raise ValueError(f"Unsupported safetensors dtype {dtype!r} for {k!r} (supported: F32, F16, BF16)")
            if not np.isfinite(arr).all():
                raise ValueError(f"Non-finite values in LoRA tensor {k!r}")
            out[k] = arr
    return out


def resolve_lora_inputs(
    lora_dir: Optional[Path],
    lora_safetensors: Optional[Path],
    lora_config: Optional[Path],
    lora_r: Optional[int],
    lora_alpha: Optional[float],
) -> Tuple[Path, int, float]:
    """Resolve adapter safetensors path and `(r, lora_alpha)` scaling metadata."""
    st_path = lora_safetensors
    cfg_path = lora_config
    if lora_dir is not None:
        if st_path is None:
            st_path = lora_dir / "adapter_model.safetensors"
        if cfg_path is None and (lora_dir / "adapter_config.json").exists():
            cfg_path = lora_dir / "adapter_config.json"
    if st_path is None or not st_path.is_file():
        raise FileNotFoundError(f"LoRA safetensors not found: {st_path}")

    r_val = lora_r
    alpha_val = lora_alpha
    if cfg_path is not None:
        if not cfg_path.is_file():
            raise FileNotFoundError(f"LoRA config not found: {cfg_path}")
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        if r_val is None and "r" in cfg:
            r_val = int(cfg["r"])
        if alpha_val is None and "lora_alpha" in cfg:
            alpha_val = float(cfg["lora_alpha"])
    if r_val is None or r_val <= 0:
        raise ValueError("LoRA rank `r` must be positive (provide adapter_config.json or --lora-r)")
    if alpha_val is None or not math.isfinite(alpha_val):
        raise ValueError("LoRA `lora_alpha` must be finite (provide adapter_config.json or --lora-alpha)")
    return st_path, r_val, float(alpha_val)


# ---------------------------------------------------------------------------
# Qwen4 Gated DeltaNet (GDN) permutation & LoRA delta computation
# ---------------------------------------------------------------------------

def perm_gdn_rows(mat: np.ndarray, n_k_heads: int, v_per_k: int, head_dim: int) -> np.ndarray:
    """Permute GDN output rows from HF `(n_k_heads, v_per_k, head_dim)` to GGUF `(v_per_k, n_k_heads, head_dim)`."""
    v_dim = n_k_heads * v_per_k * head_dim
    if mat.ndim != 2 or mat.shape[0] != v_dim:
        raise ValueError(f"GDN row permutation expects shape ({v_dim}, *), got {mat.shape}")
    return (
        mat.reshape(n_k_heads, v_per_k, head_dim, mat.shape[1])
        .transpose(1, 0, 2, 3)
        .reshape(v_dim, mat.shape[1])
    )


def perm_gdn_cols(mat: np.ndarray, n_k_heads: int, v_per_k: int, head_dim: int) -> np.ndarray:
    """Permute GDN input columns from HF `(n_k_heads, v_per_k, head_dim)` to GGUF `(v_per_k, n_k_heads, head_dim)`."""
    v_dim = n_k_heads * v_per_k * head_dim
    if mat.ndim != 2 or mat.shape[1] != v_dim:
        raise ValueError(f"GDN col permutation expects shape (*, {v_dim}), got {mat.shape}")
    return (
        mat.reshape(mat.shape[0], n_k_heads, v_per_k, head_dim)
        .transpose(0, 2, 1, 3)
        .reshape(mat.shape[0], v_dim)
    )


def map_hf_lora_key_to_gguf(
    key: str,
    module_map: Dict[str, str] = QWEN4_HF_TO_GGUF_MODULE_MAP,
) -> Optional[Tuple[str, str]]:
    """Map a PEFT safetensors key like
    `base_model.model.model.layers.12.linear_attn.out_proj.lora_A.weight`
    to `("blk.12.ssm_out.weight", "lora_A")`. Returns `None` if unmapped.
    """
    parts = key.split(".")
    if "layers" not in parts or len(parts) < 5:
        return None
    li = parts.index("layers")
    if li + 1 >= len(parts) or not parts[li + 1].isdigit():
        return None
    layer = int(parts[li + 1])

    # Identify lora_A / lora_B token (supports both `...lora_A.weight` and `...lora_A.default.weight`)
    ab_idx = None
    ab_kind = None
    for idx in range(li + 2, len(parts)):
        if parts[idx] in ("lora_A", "lora_B"):
            ab_idx = idx
            ab_kind = parts[idx]
            break
    if ab_idx is None or ab_kind is None:
        return None
    mod = ".".join(parts[li + 2 : ab_idx])
    if mod not in module_map:
        return None
    return f"blk.{layer}.{module_map[mod]}", ab_kind


def compute_permuted_lora_deltas(
    st_tensors: Dict[str, np.ndarray],
    *,
    lora_r: int,
    lora_alpha: float,
    gdn_perm: bool = True,
    n_k_heads: int = DEFAULT_GDN_N_K_HEADS,
    v_per_k: int = DEFAULT_GDN_V_PER_K,
    head_dim: int = DEFAULT_GDN_HEAD_DIM,
    ignore_unmapped: bool = False,
) -> Dict[str, np.ndarray]:
    """Compute base-scaled (`alpha / r * B @ A`) float32 deltas keyed by GGUF tensor name,
    applying Qwen4 Gated DeltaNet row/column permutations where required.
    """
    pairs: Dict[str, List[Optional[np.ndarray]]] = {}
    unmapped: List[str] = []
    for k, arr in st_tensors.items():
        mapped = map_hf_lora_key_to_gguf(k)
        if mapped is None:
            unmapped.append(k)
            continue
        gname, ab = mapped
        slot = 0 if ab == "lora_A" else 1
        cur = pairs.setdefault(gname, [None, None])
        if cur[slot] is not None:
            raise ValueError(f"Duplicate {ab} tensor for mapped GGUF target {gname!r} (key={k!r})")
        cur[slot] = arr

    if unmapped and not ignore_unmapped:
        sample = ", ".join(unmapped[:5])
        raise ValueError(
            f"Found {len(unmapped)} unmapped LoRA tensor(s) (e.g. {sample}). "
            f"Pass --ignore-unmapped to skip them intentionally."
        )
    if not pairs:
        raise ValueError("No mappable Qwen4 LoRA (lora_A, lora_B) pairs found in safetensors")

    missing_half = [g for g, ab in pairs.items() if ab[0] is None or ab[1] is None]
    if missing_half:
        raise ValueError(f"Incomplete LoRA A/B pairs for target(s): {missing_half[:5]}")

    base_scale = np.float32(float(lora_alpha) / float(lora_r))
    qk_dim = n_k_heads * head_dim
    v_dim = n_k_heads * v_per_k * head_dim

    deltas: Dict[str, np.ndarray] = {}
    for gname in sorted(pairs.keys()):
        lora_a, lora_b = pairs[gname]
        assert lora_a is not None and lora_b is not None
        if lora_a.ndim != 2 or lora_b.ndim != 2 or lora_b.shape[1] != lora_a.shape[0]:
            raise ValueError(
                f"Incompatible LoRA shapes for {gname}: lora_B={lora_b.shape}, lora_A={lora_a.shape}"
            )
        delta = (base_scale * (lora_b @ lora_a)).astype(np.float32)
        if gdn_perm:
            if gname.endswith(".attn_qkv.weight"):
                expected_rows = 2 * qk_dim + v_dim
                if delta.shape[0] != expected_rows:
                    raise ValueError(
                        f"GDN permutation shape mismatch on {gname}: rows={delta.shape[0]} != "
                        f"2*qk_dim + v_dim ({expected_rows}); verify --gdn-n-k-heads/--gdn-v-per-k/--gdn-head-dim"
                    )
                dp = delta.copy()
                dp[2 * qk_dim : 2 * qk_dim + v_dim] = perm_gdn_rows(
                    delta[2 * qk_dim : 2 * qk_dim + v_dim], n_k_heads, v_per_k, head_dim
                )
                delta = dp
            elif gname.endswith(".attn_gate.weight"):
                delta = perm_gdn_rows(delta, n_k_heads, v_per_k, head_dim)
            elif gname.endswith(".ssm_out.weight"):
                delta = perm_gdn_cols(delta, n_k_heads, v_per_k, head_dim)
        deltas[gname] = delta
    return deltas


# ---------------------------------------------------------------------------
# Layer-wise scale schedule parser
# ---------------------------------------------------------------------------

def parse_layer_idx(gguf_tensor_name: str) -> int:
    parts = gguf_tensor_name.split(".")
    if len(parts) < 3 or parts[0] != "blk" or not parts[1].isdigit():
        raise ValueError(f"Cannot parse layer index from tensor name: {gguf_tensor_name!r}")
    return int(parts[1])


def parse_layer_scales_spec(
    spec: Optional[str],
    *,
    schedule_file: Optional[Path] = None,
    default_scale: Optional[float] = None,
    allow_negative: bool = False,
) -> Callable[[int], float]:
    """Build a `layer_idx -> multiplier` function from `--scale`, `--layer-scales`, and/or JSON file.

    Examples:
      - `default_scale=0.50` -> uniform 0.50 on all layers
      - `spec="0-19:0.20,20-39:0.80"` -> back-loaded layer schedule
      - `schedule_file` JSON: `{"default": 0.5, "layers": {"0-19": 0.2, "20-39": 0.8}}` or `{"0": 0.2, ...}`
    """
    layer_map: Dict[int, float] = {}
    fallback = default_scale

    if schedule_file is not None:
        raw = json.loads(schedule_file.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            raise ValueError(f"Schedule file must contain a JSON object: {schedule_file}")
        if "default" in raw and fallback is None:
            fallback = float(raw["default"])
        entries = raw["layers"] if isinstance(raw.get("layers"), dict) else {
            k: v for k, v in raw.items() if k != "default"
        }
        for k, v in entries.items():
            val = float(v)
            m = _LAYER_RANGE_RE.match(f"{k}:{val}")
            if not m:
                raise ValueError(f"Invalid layer key {k!r} in {schedule_file}")
            lo = int(m.group(1))
            hi = int(m.group(2)) if m.group(2) is not None else lo
            if hi < lo:
                raise ValueError(f"Descending layer range {lo}-{hi} in {schedule_file}")
            for layer in range(lo, hi + 1):
                layer_map[layer] = val

    if spec is not None and spec.strip():
        for chunk in spec.split(","):
            chunk = chunk.strip()
            if not chunk:
                continue
            m = _LAYER_RANGE_RE.match(chunk)
            if not m:
                raise ValueError(
                    f"Invalid --layer-scales entry {chunk!r}; expected 'L:scale' or 'L0-L1:scale'"
                )
            lo = int(m.group(1))
            hi = int(m.group(2)) if m.group(2) is not None else lo
            val = float(m.group(3))
            if hi < lo:
                raise ValueError(f"Descending layer range {lo}-{hi} in --layer-scales")
            for layer in range(lo, hi + 1):
                layer_map[layer] = val

    if not layer_map and fallback is None:
        raise ValueError("Specify --scale, --layer-scales, or --layer-scales-file")

    for lyr, val in layer_map.items():
        if not math.isfinite(val) or (not allow_negative and val < 0.0):
            raise ValueError(f"Invalid scale {val} for layer {lyr}")
    if fallback is not None and (not math.isfinite(fallback) or (not allow_negative and fallback < 0.0)):
        raise ValueError(f"Invalid default scale {fallback}")

    def _mult(layer: int) -> float:
        if layer in layer_map:
            return layer_map[layer]
        if fallback is not None:
            return float(fallback)
        raise KeyError(
            f"Layer {layer} is not covered by --layer-scales / --layer-scales-file and no --scale default was set"
        )

    return _mult


# ---------------------------------------------------------------------------
# Pure-Python GGUF v2/v3 full tensor table indexer (fail-closed)
# ---------------------------------------------------------------------------

def index_gguf_tensors(gguf_path: Path) -> Dict[str, object]:
    """Scan a GGUF v2/v3 header and return exact file byte offsets, shapes, and types for all tensors.

    Fail-closed on invalid magic/version, corrupt alignment, duplicate tensor names, unknown types,
    out-of-bounds spans, or overlapping tensor byte ranges.
    """
    file_size = gguf_path.stat().st_size
    with gguf_path.open("rb") as f:
        magic = plh._read_exact(f, 4)
        if magic != plh.GGUF_MAGIC:
            raise ValueError(f"Not a GGUF file (magic={magic!r}): {gguf_path}")
        version, n_tensors, n_kv = struct.unpack("<IQQ", plh._read_exact(f, 20))
        if version not in (2, 3):
            raise ValueError(f"Unsupported GGUF version {version} in {gguf_path}")

        alignment = plh.GGUF_DEFAULT_ALIGNMENT
        architecture: Optional[str] = None
        kv_ints: Dict[str, int] = {}

        for _ in range(n_kv):
            key = plh._read_str(f, file_size=file_size)
            vtype = plh._read_u32(f)
            if key == "general.alignment" and vtype == plh.GGUF_TYPE_UINT32:
                alignment = plh._read_u32(f)
                if alignment == 0 or (alignment & (alignment - 1)) != 0:
                    raise ValueError(f"Invalid general.alignment={alignment} in {gguf_path}")
            elif key == "general.architecture" and vtype == plh.GGUF_TYPE_STRING:
                architecture = plh._read_str(f, file_size=file_size)
            elif key.endswith((".ssm.group_count", ".ssm.time_step_rank", ".ssm.state_size")) and vtype == plh.GGUF_TYPE_UINT32:
                kv_ints[key] = plh._read_u32(f)
            else:
                plh._skip_kv_val(f, vtype, file_size=file_size)

        raw_tensors: List[Tuple[str, Tuple[int, ...], int, int]] = []
        seen = set()
        for _ in range(n_tensors):
            name = plh._read_str(f, file_size=file_size)
            if name in seen:
                raise ValueError(f"Duplicate tensor name {name!r} in {gguf_path}")
            seen.add(name)
            n_dims = plh._read_u32(f)
            if n_dims == 0 or n_dims > 4:
                raise ValueError(f"Invalid n_dims={n_dims} for tensor {name!r} in {gguf_path}")
            dims = tuple(struct.unpack(f"<{n_dims}Q", plh._read_exact(f, 8 * n_dims)))
            ttype, rel_off = struct.unpack("<IQ", plh._read_exact(f, 12))
            raw_tensors.append((name, dims, ttype, rel_off))

        data_start = ((f.tell() + alignment - 1) // alignment) * alignment

    tensors: Dict[str, Dict[str, object]] = {}
    spans: List[Tuple[int, int, str]] = []
    for name, dims, ttype, rel_off in raw_tensors:
        if rel_off % alignment != 0:
            raise ValueError(f"Tensor {name!r} offset={rel_off} is not aligned to {alignment}")
        if ttype not in plh.GGML_ALL_TYPE_SIZES:
            raise ValueError(f"Unknown GGML tensor type {ttype} for {name!r} in {gguf_path}")
        type_name, block_size, type_bytes = plh.GGML_ALL_TYPE_SIZES[ttype]
        ne0 = int(dims[0])
        if ne0 == 0 or (ne0 % block_size) != 0:
            raise ValueError(
                f"Tensor {name!r} ne0={ne0} not divisible by block_size={block_size} ({type_name})"
            )
        n_rows = 1
        for d in dims[1:]:
            n_rows *= int(d)
        n_bytes = n_rows * (ne0 // block_size) * type_bytes
        abs_off = data_start + rel_off
        if abs_off + n_bytes > file_size:
            raise ValueError(
                f"Tensor {name!r} span [{abs_off}, {abs_off + n_bytes}) exceeds EOF ({file_size})"
            )
        # Numpy 2D row-major shape for GGML 2D tensor [ne0, ne1] is (ne1, ne0)
        np_shape = tuple(reversed(dims))
        tensors[name] = {
            "name": name,
            "dims": dims,
            "np_shape": np_shape,
            "type_id": ttype,
            "type_name": type_name,
            "abs_offset": abs_off,
            "rel_offset": rel_off,
            "n_bytes": n_bytes,
        }
        spans.append((abs_off, abs_off + n_bytes, name))

    spans.sort(key=lambda s: s[0])
    for i in range(1, len(spans)):
        prev_s, prev_e, prev_n = spans[i - 1]
        cur_s, cur_e, cur_n = spans[i]
        if cur_s < prev_e:
            raise ValueError(
                f"Overlapping tensor spans in {gguf_path}: {prev_n} [{prev_s},{prev_e}) vs {cur_n} [{cur_s},{cur_e})"
            )

    return {
        "path": str(gguf_path),
        "file_size": file_size,
        "version": version,
        "alignment": alignment,
        "architecture": architecture,
        "data_start": data_start,
        "kv_ints": kv_ints,
        "tensors": tensors,
    }


# ---------------------------------------------------------------------------
# Compatibility audit, merging, and post-write verification
# ---------------------------------------------------------------------------

def inspect_compatibility(
    gguf_index: Dict[str, object],
    deltas: Dict[str, np.ndarray],
    *,
    bf16_ref_index: Optional[Dict[str, object]] = None,
    base_q8_ref_index: Optional[Dict[str, object]] = None,
) -> Dict[str, object]:
    """Validate that every LoRA target tensor exists in the GGUF with matching shape and supported type."""
    tensors: Dict[str, Dict[str, object]] = gguf_index["tensors"]  # type: ignore[assignment]
    missing: List[str] = []
    shape_mismatches: List[Dict[str, object]] = []
    unsupported_types: Dict[str, List[str]] = {}
    type_counts: Dict[str, int] = {}

    for gname, delta in sorted(deltas.items()):
        if gname not in tensors:
            missing.append(gname)
            continue
        info = tensors[gname]
        tname = str(info["type_name"])
        type_counts[tname] = type_counts.get(tname, 0) + 1
        np_shape = tuple(info["np_shape"])  # type: ignore[arg-type]
        if np_shape != delta.shape:
            shape_mismatches.append({"tensor": gname, "gguf_shape": list(np_shape), "lora_shape": list(delta.shape)})
        if tname not in SUPPORTED_MERGE_TYPES:
            unsupported_types.setdefault(tname, []).append(gname)

    ref_errors: List[str] = []
    if bf16_ref_index is not None:
        r_tensors: Dict[str, Dict[str, object]] = bf16_ref_index["tensors"]  # type: ignore[assignment]
        for gname, delta in sorted(deltas.items()):
            if gname not in r_tensors:
                ref_errors.append(f"bf16_ref missing {gname}")
                break
            rt = str(r_tensors[gname]["type_name"])
            if rt not in ("BF16", "F32", "F16"):
                ref_errors.append(f"bf16_ref {gname} has non-float type {rt}")
                break
            if tuple(r_tensors[gname]["np_shape"]) != delta.shape:  # type: ignore[arg-type]
                ref_errors.append(f"bf16_ref {gname} shape mismatch")
                break
    if base_q8_ref_index is not None:
        b_tensors: Dict[str, Dict[str, object]] = base_q8_ref_index["tensors"]  # type: ignore[assignment]
        for gname in sorted(deltas.keys()):
            if gname not in b_tensors:
                ref_errors.append(f"base_q8_ref missing {gname}")
                break
            if gname in tensors and int(b_tensors[gname]["n_bytes"]) != int(tensors[gname]["n_bytes"]):
                ref_errors.append(f"base_q8_ref {gname} byte-size mismatch vs target")
                break

    compatible = not (missing or shape_mismatches or unsupported_types or ref_errors)
    return {
        "compatible": compatible,
        "architecture": gguf_index["architecture"],
        "target_tensor_count": len(deltas),
        "target_type_counts": type_counts,
        "missing_tensors": missing[:10],
        "missing_count": len(missing),
        "shape_mismatches": shape_mismatches[:10],
        "unsupported_types": {k: {"count": len(v), "examples": v[:5]} for k, v in unsupported_types.items()},
        "ref_errors": ref_errors,
    }


def _stream_copy_file(src: Path, dst: Path) -> None:
    with src.open("rb") as fi, dst.open("wb") as fo:
        while True:
            buf = fi.read(_COPY_CHUNK_BYTES)
            if not buf:
                break
            fo.write(buf)


def _select_spot_targets(target_names: Sequence[str], verify_all: bool) -> List[str]:
    names = sorted(target_names)
    if verify_all or len(names) <= 8:
        return names
    # Pick representative early, mid, and late layers across both GDN and self-attn
    picks: List[str] = []
    for idx in (0, len(names) // 4, len(names) // 2, (3 * len(names)) // 4, len(names) - 1):
        if names[idx] not in picks:
            picks.append(names[idx])
    for suffix in (".ssm_out.weight", ".attn_qkv.weight", ".attn_gate.weight", ".attn_q.weight", ".attn_output.weight"):
        for n in names:
            if n.endswith(suffix) and n not in picks:
                picks.append(n)
                break
    return sorted(picks)


def _select_untouched_tensors(
    all_tensors: Dict[str, Dict[str, object]],
    target_set: set,
    verify_all: bool,
) -> List[str]:
    untouched = sorted(k for k in all_tensors.keys() if k not in target_set)
    if verify_all or len(untouched) <= 8:
        return untouched
    preferred = [
        "output.weight",
        "token_embd.weight",
        "output_norm.weight",
        "blk.0.ffn_gate_exps.weight",
        "blk.10.ffn_gate_exps.weight",
        "blk.25.ffn_down_exps.weight",
    ]
    picks = [p for p in preferred if p in all_tensors and p not in target_set]
    for idx in (0, len(untouched) // 2, len(untouched) - 1):
        if untouched[idx] not in picks:
            picks.append(untouched[idx])
    return picks


def verify_merged_gguf(
    base_gguf: Path,
    merged_gguf: Path,
    deltas: Dict[str, np.ndarray],
    layer_mult: Callable[[int], float],
    *,
    q8_rounding: str = "stochastic",
    seed_salt: str = "",
    bf16_ref: Optional[Path] = None,
    base_q8_ref: Optional[Path] = None,
    verify_all_targets: bool = False,
    verify_all_untouched: bool = False,
) -> Dict[str, object]:
    """Verify bit-exactness of merged target tensors, projection ratios, and byte-identity of untouched tensors."""
    idx_base = index_gguf_tensors(base_gguf)
    idx_merged = index_gguf_tensors(merged_gguf)
    if idx_base["file_size"] != idx_merged["file_size"]:
        raise AssertionError(
            f"Merged GGUF size ({idx_merged['file_size']}) != base GGUF size ({idx_base['file_size']})"
        )

    t_base: Dict[str, Dict[str, object]] = idx_base["tensors"]  # type: ignore[assignment]
    t_merged: Dict[str, Dict[str, object]] = idx_merged["tensors"]  # type: ignore[assignment]
    t_bf16 = index_gguf_tensors(bf16_ref)["tensors"] if bf16_ref is not None else None  # type: ignore[index]
    t_bq8 = index_gguf_tensors(base_q8_ref)["tensors"] if base_q8_ref is not None else None  # type: ignore[index]

    spot_targets = _select_spot_targets(list(deltas.keys()), verify_all=verify_all_targets)
    spot_untouched = _select_untouched_tensors(t_base, set(deltas.keys()), verify_all=verify_all_untouched)

    target_checks: Dict[str, Dict[str, object]] = {}
    all_bit_exact = True

    f_bf16 = bf16_ref.open("rb") if bf16_ref is not None else None
    f_bq8 = base_q8_ref.open("rb") if base_q8_ref is not None else None
    try:
        with base_gguf.open("rb") as fb, merged_gguf.open("rb") as fm:
            for gname in spot_targets:
                info = t_base[gname]
                off = int(info["abs_offset"])
                nbytes = int(info["n_bytes"])
                shape = tuple(info["np_shape"])  # type: ignore[arg-type]
                tname = str(info["type_name"])
                layer = parse_layer_idx(gname)
                m = float(layer_mult(layer))
                d_full = deltas[gname]
                d_scaled = (np.float32(m) * d_full).astype(np.float32)

                fb.seek(off)
                orig_bytes = plh._read_exact(fb, nbytes)
                fm.seek(off)
                actual_bytes = plh._read_exact(fm, nbytes)

                use_bf16_ref = False
                if tname == "Q8_0" and f_bf16 is not None and t_bf16 is not None:
                    if f_bq8 is None or t_bq8 is None:
                        use_bf16_ref = True
                    else:
                        binfo = t_bq8[gname]
                        f_bq8.seek(int(binfo["abs_offset"]))
                        if orig_bytes == plh._read_exact(f_bq8, int(binfo["n_bytes"])):
                            use_bf16_ref = True

                if m == 0.0:
                    expected_bytes = orig_bytes
                    path_used = "zero_scale_passthrough"
                elif use_bf16_ref:
                    assert f_bf16 is not None and t_bf16 is not None
                    rinfo = t_bf16[gname]
                    f_bf16.seek(int(rinfo["abs_offset"]))
                    rraw = plh._read_exact(f_bf16, int(rinfo["n_bytes"]))
                    w_ref = decode_tensor_f32(rraw, str(rinfo["type_name"]), tuple(rinfo["np_shape"]))  # type: ignore[arg-type]
                    expected_bytes = quantize_q8_0_nearest_bytes(w_ref + d_scaled)
                    path_used = "bf16_ref_to_q8_0"
                else:
                    w_orig = decode_tensor_f32(orig_bytes, tname, shape)
                    w_new = w_orig + d_scaled
                    t_seed = deterministic_tensor_seed(gname, m, salt=seed_salt)
                    expected_bytes = encode_tensor_bytes(
                        w_new,
                        tname,
                        q8_rounding=q8_rounding,
                        seed=t_seed,
                        orig_raw_bytes=orig_bytes,
                        delta_f32=d_scaled,
                    )
                    path_used = f"native_{tname.lower()}" if tname != "Q8_0" else f"q8_0_{q8_rounding}"

                bit_exact = actual_bytes == expected_bytes
                if not bit_exact:
                    all_bit_exact = False

                w0 = decode_tensor_f32(orig_bytes, tname, shape)
                w1 = decode_tensor_f32(actual_bytes, tname, shape)
                d64 = d_full.astype(np.float64)
                denom = float(np.sum(d64 * d64))
                proj = float(np.sum((w1 - w0).astype(np.float64) * d64) / denom) if denom > 1e-18 else 0.0
                target_checks[gname] = {
                    "type": tname,
                    "path": path_used,
                    "expected_scale": round(m, 6),
                    "proj_ratio": round(proj, 4),
                    "bit_exact": bit_exact,
                }

            untouched_mismatches: List[str] = []
            for uname in spot_untouched:
                uinfo = t_base[uname]
                off = int(uinfo["abs_offset"])
                nbytes = int(uinfo["n_bytes"])
                fb.seek(off)
                fm.seek(off)
                rem = nbytes
                while rem > 0:
                    step = min(rem, _COPY_CHUNK_BYTES)
                    if plh._read_exact(fb, step) != plh._read_exact(fm, step):
                        untouched_mismatches.append(uname)
                        break
                    rem -= step
    finally:
        if f_bf16 is not None:
            f_bf16.close()
        if f_bq8 is not None:
            f_bq8.close()

    untouched_ok = len(untouched_mismatches) == 0
    if not all_bit_exact:
        failed = [k for k, v in target_checks.items() if not v["bit_exact"]]
        raise AssertionError(f"Post-write bit-exact verification failed on target tensor(s): {failed}")
    if not untouched_ok:
        raise AssertionError(f"Untouched tensor(s) were unexpectedly mutated: {untouched_mismatches}")

    return {
        "ok": True,
        "all_checked_targets_bit_exact": all_bit_exact,
        "checked_target_count": len(target_checks),
        "checked_untouched_count": len(spot_untouched),
        "untouched_byte_identical": untouched_ok,
        "target_checks": target_checks,
    }


def merge_lora_into_gguf(
    gguf_path: Path,
    deltas: Dict[str, np.ndarray],
    layer_mult: Callable[[int], float],
    *,
    out_path: Optional[Path] = None,
    in_place: bool = False,
    q8_rounding: str = "stochastic",
    seed_salt: str = "",
    bf16_ref: Optional[Path] = None,
    base_q8_ref: Optional[Path] = None,
    verify: bool = True,
    verify_all_targets: bool = False,
    verify_all_untouched: bool = False,
) -> Dict[str, object]:
    """Apply scaled / layer-wise LoRA deltas to a GGUF file safely with optional post-write verification."""
    t0 = time.monotonic()
    if in_place and out_path is not None:
        raise ValueError("Cannot specify both --out and --in-place")
    if not in_place and out_path is None:
        raise ValueError("Specify --out PATH (or --in-place --yes-in-place)")
    if not in_place:
        assert out_path is not None
        plh._assert_distinct_paths([gguf_path, bf16_ref, base_q8_ref], [out_path])

    idx = index_gguf_tensors(gguf_path)
    idx_bf16 = index_gguf_tensors(bf16_ref) if bf16_ref is not None else None
    idx_bq8 = index_gguf_tensors(base_q8_ref) if base_q8_ref is not None else None

    compat = inspect_compatibility(idx, deltas, bf16_ref_index=idx_bf16, base_q8_ref_index=idx_bq8)
    if not compat["compatible"]:
        raise ValueError(f"GGUF/LoRA compatibility check failed: {json.dumps(compat, ensure_ascii=False)}")

    # Pre-validate layer schedule covers every target tensor before copying multi-GB files
    layer_scales_resolved: Dict[str, float] = {
        gname: float(layer_mult(parse_layer_idx(gname))) for gname in sorted(deltas.keys())
    }

    t_map: Dict[str, Dict[str, object]] = idx["tensors"]  # type: ignore[assignment]
    t_bf16 = idx_bf16["tensors"] if idx_bf16 is not None else None  # type: ignore[index]
    t_bq8 = idx_bq8["tensors"] if idx_bq8 is not None else None  # type: ignore[index]

    work_target: Path
    tmp_path: Optional[Path] = None
    if in_place:
        work_target = gguf_path
    else:
        assert out_path is not None
        tmp_path = plh._make_temp_path(out_path)
        work_target = tmp_path

    path_counts: Dict[str, int] = {}
    rel_deltas: List[float] = []

    f_bf16 = bf16_ref.open("rb") if bf16_ref is not None else None
    f_bq8 = base_q8_ref.open("rb") if base_q8_ref is not None else None
    try:
        if tmp_path is not None:
            _stream_copy_file(gguf_path, tmp_path)

        with work_target.open("r+b") as fd:
            for gname in sorted(deltas.keys()):
                info = t_map[gname]
                off = int(info["abs_offset"])
                nbytes = int(info["n_bytes"])
                shape = tuple(info["np_shape"])  # type: ignore[arg-type]
                tname = str(info["type_name"])
                m = layer_scales_resolved[gname]

                if m == 0.0:
                    path_counts["zero_scale_passthrough"] = path_counts.get("zero_scale_passthrough", 0) + 1
                    continue

                fd.seek(off)
                orig_bytes = plh._read_exact(fd, nbytes)
                d_scaled = (np.float32(m) * deltas[gname]).astype(np.float32)

                use_bf16_ref = False
                if tname == "Q8_0" and f_bf16 is not None and t_bf16 is not None:
                    if f_bq8 is None or t_bq8 is None:
                        use_bf16_ref = True
                    else:
                        binfo = t_bq8[gname]
                        f_bq8.seek(int(binfo["abs_offset"]))
                        if orig_bytes == plh._read_exact(f_bq8, int(binfo["n_bytes"])):
                            use_bf16_ref = True

                if use_bf16_ref:
                    assert f_bf16 is not None and t_bf16 is not None
                    rinfo = t_bf16[gname]
                    f_bf16.seek(int(rinfo["abs_offset"]))
                    rraw = plh._read_exact(f_bf16, int(rinfo["n_bytes"]))
                    w_base = decode_tensor_f32(rraw, str(rinfo["type_name"]), tuple(rinfo["np_shape"]))  # type: ignore[arg-type]
                    new_bytes = quantize_q8_0_nearest_bytes(w_base + d_scaled)
                    path_key = "bf16_ref_to_q8_0"
                else:
                    w_base = decode_tensor_f32(orig_bytes, tname, shape)
                    t_seed = deterministic_tensor_seed(gname, m, salt=seed_salt)
                    new_bytes = encode_tensor_bytes(
                        w_base + d_scaled,
                        tname,
                        q8_rounding=q8_rounding,
                        seed=t_seed,
                        orig_raw_bytes=orig_bytes,
                        delta_f32=d_scaled,
                    )
                    path_key = f"native_{tname.lower()}" if tname != "Q8_0" else f"q8_0_{q8_rounding}"

                if len(new_bytes) != nbytes:
                    raise RuntimeError(f"Encoded byte length mismatch on {gname}: {len(new_bytes)} != {nbytes}")

                w_norm = float(np.linalg.norm(w_base))
                d_norm = float(np.linalg.norm(d_scaled))
                rel_deltas.append(d_norm / max(w_norm, 1e-12))

                fd.seek(off)
                fd.write(new_bytes)
                path_counts[path_key] = path_counts.get(path_key, 0) + 1

        if tmp_path is not None:
            assert out_path is not None
            os.replace(tmp_path, out_path)
            tmp_path = None
    except Exception:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)
        raise
    finally:
        if f_bf16 is not None:
            f_bf16.close()
        if f_bq8 is not None:
            f_bq8.close()

    final_path = gguf_path if in_place else out_path
    assert final_path is not None

    verify_res = None
    if verify and not in_place:
        verify_res = verify_merged_gguf(
            gguf_path,
            final_path,
            deltas,
            layer_mult,
            q8_rounding=q8_rounding,
            seed_salt=seed_salt,
            bf16_ref=bf16_ref,
            base_q8_ref=base_q8_ref,
            verify_all_targets=verify_all_targets,
            verify_all_untouched=verify_all_untouched,
        )

    return {
        "ok": True,
        "mode": "in_place" if in_place else "copy_merge",
        "output_path": str(final_path),
        "output_bytes": int(final_path.stat().st_size),
        "tensors_merged": len(deltas),
        "path_counts": path_counts,
        "q8_rounding": q8_rounding,
        "rel_delta_mean": round(sum(rel_deltas) / len(rel_deltas), 6) if rel_deltas else 0.0,
        "rel_delta_max": round(max(rel_deltas), 6) if rel_deltas else 0.0,
        "verify": verify_res,
        "wall_s": round(time.monotonic() - t0, 2),
    }


# ---------------------------------------------------------------------------
# CLI entrypoint
# ---------------------------------------------------------------------------

def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(
        description=(
            "Merge a Hugging Face PEFT LoRA adapter into a Qwen4-35B-A3B GGUF at uniform or "
            "layer-wise ratios with Gated DeltaNet permutation, unbiased Q8_0 stochastic rounding, "
            "and bit-exact verification."
        )
    )
    ap.add_argument("--gguf", required=True, type=Path, help="Target Qwen4 GGUF file (or merged GGUF with --verify-only)")
    ap.add_argument("--lora-dir", type=Path, default=None, help="Directory containing adapter_model.safetensors & adapter_config.json")
    ap.add_argument("--lora-safetensors", type=Path, default=None, help="Explicit path to adapter_model.safetensors")
    ap.add_argument("--lora-config", type=Path, default=None, help="Explicit path to adapter_config.json")
    ap.add_argument("--lora-r", type=int, default=None, help="Override LoRA rank r")
    ap.add_argument("--lora-alpha", type=float, default=None, help="Override LoRA alpha")

    # Scaling / schedule
    ap.add_argument("--scale", type=float, default=None, help="Uniform merge ratio (e.g. 0.50 for base/clean, 0.35 for abliterated/Heretic)")
    ap.add_argument("--layer-scales", type=str, default=None, help='Per-layer schedule, e.g. "0-19:0.20,20-39:0.80"')
    ap.add_argument("--layer-scales-file", type=Path, default=None, help="JSON file defining per-layer scales")
    ap.add_argument("--allow-negative-scale", action="store_true", help="Allow negative merge scales (e.g. subtraction experiments)")

    # GDN permutation config
    ap.add_argument("--no-gdn-perm", action="store_true", help="Disable Qwen4 Gated DeltaNet V/Z/out_proj permutation")
    ap.add_argument("--gdn-n-k-heads", type=int, default=DEFAULT_GDN_N_K_HEADS, help=f"GDN key head count (default: {DEFAULT_GDN_N_K_HEADS})")
    ap.add_argument("--gdn-v-per-k", type=int, default=DEFAULT_GDN_V_PER_K, help=f"GDN value heads per key head (default: {DEFAULT_GDN_V_PER_K})")
    ap.add_argument("--gdn-head-dim", type=int, default=DEFAULT_GDN_HEAD_DIM, help=f"GDN head dim (default: {DEFAULT_GDN_HEAD_DIM})")
    ap.add_argument("--ignore-unmapped", action="store_true", help="Skip safetensors keys outside Qwen4 Attention/SSM map instead of failing")

    # Precision / rounding / hybrid BF16 reference
    ap.add_argument(
        "--q8-rounding",
        choices=("stochastic", "nearest"),
        default="stochastic",
        help="Rounding mode when writing Q8_0 tensors directly from Q8_0 source (default: stochastic)",
    )
    ap.add_argument("--seed-salt", type=str, default="", help="Optional deterministic salt for Q8_0 stochastic rounding")
    ap.add_argument("--bf16-ref", type=Path, default=None, help="Optional BF16/F32 reference GGUF for lossless merge into Q8_0 targets")
    ap.add_argument("--base-q8-ref", type=Path, default=None, help="Optional base Q8_0 GGUF; only tensors matching it use --bf16-ref (others preserve Q8_0)")

    # Output / execution modes
    ap.add_argument("--out", type=Path, default=None, help="Output merged GGUF path (atomic stream copy + patch)")
    ap.add_argument("--in-place", action="store_true", help="Modify --gguf directly in-place (requires --yes-in-place)")
    ap.add_argument("--yes-in-place", action="store_true", help="Explicit confirmation flag for --in-place")
    ap.add_argument("--dry-run", action="store_true", help="Check compatibility without writing model weights. An explicit --report-json is still written.")
    ap.add_argument("--verify-only", action="store_true", help="Verify an existing merged --gguf against --base-gguf without writing")
    ap.add_argument("--base-gguf", type=Path, default=None, help="Unmerged base GGUF path (required with --verify-only)")
    ap.add_argument("--no-verify", action="store_true", help="Skip post-write verification (not recommended)")
    ap.add_argument("--verify-all-targets", action="store_true", help="Verify every merged tensor instead of spot-checking")
    ap.add_argument("--verify-all-untouched", action="store_true", help="Verify every untouched tensor byte-for-byte")
    ap.add_argument("--report-json", type=Path, default=None, help="Optional JSON report output path")

    args = ap.parse_args(argv)

    if args.in_place and not args.yes_in_place:
        ap.error("--in-place requires --yes-in-place to confirm destructive modification of --gguf")
    if args.verify_only and args.base_gguf is None:
        ap.error("--verify-only requires --base-gguf")
    if args.base_q8_ref is not None and args.bf16_ref is None:
        ap.error("--base-q8-ref requires --bf16-ref")

    st_path, r_val, alpha_val = resolve_lora_inputs(
        args.lora_dir, args.lora_safetensors, args.lora_config, args.lora_r, args.lora_alpha
    )
    cfg_path = args.lora_config
    if cfg_path is None and args.lora_dir is not None:
        cfg_path = args.lora_dir / "adapter_config.json"
    inputs = [args.gguf, args.base_gguf, args.bf16_ref, args.base_q8_ref,
              args.layer_scales_file, st_path, cfg_path]
    plh._assert_distinct_paths(inputs, [args.out, args.report_json])
    if args.in_place:
        plh._assert_distinct_paths(inputs[1:], [args.gguf])
    st_tensors = load_safetensors_as_f32(st_path)
    deltas = compute_permuted_lora_deltas(
        st_tensors,
        lora_r=r_val,
        lora_alpha=alpha_val,
        gdn_perm=not args.no_gdn_perm,
        n_k_heads=args.gdn_n_k_heads,
        v_per_k=args.gdn_v_per_k,
        head_dim=args.gdn_head_dim,
        ignore_unmapped=args.ignore_unmapped,
    )

    if args.dry_run:
        idx = index_gguf_tensors(args.gguf)
        idx_bf16 = index_gguf_tensors(args.bf16_ref) if args.bf16_ref is not None else None
        idx_bq8 = index_gguf_tensors(args.base_q8_ref) if args.base_q8_ref is not None else None
        compat = inspect_compatibility(idx, deltas, bf16_ref_index=idx_bf16, base_q8_ref_index=idx_bq8)
        summary = {
            "ok": bool(compat["compatible"]),
            "mode": "dry_run",
            "lora_r": r_val,
            "lora_alpha": alpha_val,
            "gdn_perm": not args.no_gdn_perm,
            **compat,
        }
        if args.report_json is not None:
            args.report_json.parent.mkdir(parents=True, exist_ok=True)
            args.report_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(json.dumps(summary, indent=2, ensure_ascii=False))
        return 0 if compat["compatible"] else 2

    layer_mult = parse_layer_scales_spec(
        args.layer_scales,
        schedule_file=args.layer_scales_file,
        default_scale=args.scale,
        allow_negative=args.allow_negative_scale,
    )

    if args.verify_only:
        assert args.base_gguf is not None
        ver = verify_merged_gguf(
            args.base_gguf,
            args.gguf,
            deltas,
            layer_mult,
            q8_rounding=args.q8_rounding,
            seed_salt=args.seed_salt,
            bf16_ref=args.bf16_ref,
            base_q8_ref=args.base_q8_ref,
            verify_all_targets=args.verify_all_targets,
            verify_all_untouched=args.verify_all_untouched,
        )
        summary = {"ok": True, "mode": "verify_only", "verify": ver}
    else:
        summary = merge_lora_into_gguf(
            args.gguf,
            deltas,
            layer_mult,
            out_path=args.out,
            in_place=args.in_place,
            q8_rounding=args.q8_rounding,
            seed_salt=args.seed_salt,
            bf16_ref=args.bf16_ref,
            base_q8_ref=args.base_q8_ref,
            verify=not args.no_verify,
            verify_all_targets=args.verify_all_targets,
            verify_all_untouched=args.verify_all_untouched,
        )

    if args.report_json is not None:
        args.report_json.parent.mkdir(parents=True, exist_ok=True)
        args.report_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
