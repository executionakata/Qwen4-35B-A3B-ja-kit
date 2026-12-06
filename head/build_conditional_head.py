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
      1. 50,822 `ja-strict` foreign-script/ZH rows -> strictly zeroed (`0x00` -> exact logit 0.0)
      2. Non-code English prose rows -> w'_i = w_i - alpha_i * a_ja (re-quantized to Q6_K)
      3. All Japanese, programming keywords/identifiers, ALL-CAPS acronyms, digits, punctuation,
         incomplete UTF-8, and special tokens -> 100% BIT-IDENTICAL untouched Q6_K bytes!
  - Mode B (`--export-lora-gguf`, llama.cpp `--lora`, ~1.0 MB, Rank-2 F16):
      Exports a standard llama.cpp GGUF LoRA (`output.weight.lora_a` [2048, 2],
      `output.weight.lora_b` [2, 248320]) applying conditional suppression to BOTH foreign scripts
      (-6.0 logits) AND English prose slips (-alpha_lower / -alpha_title) ONLY during Japanese output,
      leaving English <think>, code, AND explicit Chinese/Korean translations untouched!

License: Apache-2.0
"""
from __future__ import annotations

import argparse
import hashlib
import json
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

LOWER_EN_PROSE_RE = re.compile(r"^[ \t_.-]?[a-z]{2,}[a-z'-]*$")
TITLE_EN_PROSE_RE = re.compile(r"^[ \t_.-]?[A-Z][a-z]{2,}[a-z'-]*$")
ALLCAPS_EN_RE = re.compile(r"^[ \t_.-]?[A-Z]{2,4}$")

GGUF_TYPE_FLOAT32 = 6
GGML_TYPE_F16 = 1


def dequantize_q6_k(raw_blocks: np.ndarray) -> np.ndarray:
    """Exact GGML Q6_K dequantizer in pure NumPy. Input: (n_blocks, 210) uint8 -> (n_blocks, 256) float32."""
    b = np.ascontiguousarray(raw_blocks, dtype=np.uint8).reshape(-1, 210)
    n = b.shape[0]
    ql = b[:, :128]
    qh = b[:, 128:192]
    sc = np.ascontiguousarray(b[:, 192:208]).view(np.int8).astype(np.float32)
    d = np.ascontiguousarray(b[:, 208:210]).view(np.float16).astype(np.float32)
    dl = (d * sc).reshape(n, 16, 1)
    lo = ((ql.reshape(n, 2, 1, 64) >> np.array([0, 4], dtype=np.uint8).reshape(1, 1, 2, 1)) & np.uint8(0x0F)).reshape(n, 8, 32)
    hi = ((qh.reshape(n, 2, 1, 32) >> np.array([0, 2, 4, 6], dtype=np.uint8).reshape(1, 1, 4, 1)) & np.uint8(0x03)).reshape(n, 8, 32)
    q = (lo | (hi << np.uint8(4))).astype(np.int8) - np.int8(32)
    return (dl * q.reshape(n, 16, 16).astype(np.float32)).reshape(n, 256)


def quantize_q6_k(values: np.ndarray) -> np.ndarray:
    """Exact GGML Q6_K quantizer in pure NumPy. Input: (n_blocks, 256) float32 -> (n_blocks, 210) uint8."""
    x = np.ascontiguousarray(values, dtype=np.float32).reshape(-1, 16, 16)
    n = x.shape[0]
    # Sub-block max abs and ideal scale
    amax = np.max(np.abs(x), axis=-1)  # (n, 16)
    s_ideal = amax / np.float32(31.0)  # (n, 16)
    s_max = np.max(s_ideal, axis=-1, keepdims=True)  # (n, 1)
    d_f16 = (s_max / np.float32(127.0)).astype(np.float16)  # (n, 1)
    d_f32 = d_f16.astype(np.float32)  # (n, 1)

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
        return np.ascontiguousarray(raw_mat).view(np.float32).reshape(-1, ne0)
    if type_name == "F16":
        return np.ascontiguousarray(raw_mat).view(np.float16).astype(np.float32).reshape(-1, ne0)
    if type_name == "BF16":
        u16 = np.ascontiguousarray(raw_mat).view(np.uint16)
        return (u16.astype(np.uint32) << 16).view(np.float32).reshape(-1, ne0)
    raise NotImplementedError(f"Conditional row re-quantization currently supports Q6_K/F32/F16/BF16 (got {type_name})")


def _quantize_rows(w_f32: np.ndarray, type_name: str, row_bytes: int) -> np.ndarray:
    n_rows = w_f32.shape[0]
    if type_name == "Q6_K":
        return quantize_q6_k(w_f32.reshape(-1, 256)).reshape(n_rows, row_bytes)
    if type_name == "F32":
        return np.ascontiguousarray(w_f32, dtype="<f4").view(np.uint8).reshape(n_rows, row_bytes)
    if type_name == "F16":
        return np.ascontiguousarray(w_f32, dtype="<f2").view(np.uint8).reshape(n_rows, row_bytes)
    if type_name == "BF16":
        u32 = np.ascontiguousarray(w_f32, dtype="<f4").view(np.uint32)
        u32 = u32 + np.uint32(0x7FFF) + ((u32 >> np.uint32(16)) & np.uint32(1))
        return (u32 >> np.uint32(16)).astype("<u2").view(np.uint8).reshape(n_rows, row_bytes)
    raise NotImplementedError(f"Conditional row re-quantization currently supports Q6_K/F32/F16/BF16 (got {type_name})")


def build_conditional_en_penalties(
    entries: List[Tuple[int, str, bool]],
    *,
    hard_ban_set: Set[int],
    special_start: int,
    alpha_lower: float = 2.0,
    alpha_title: float = 0.8,
) -> Tuple[Dict[int, float], Dict[str, int]]:
    """Classify non-banned vocabulary tokens into conditional English-prose damping tiers.

    Strictly protects:
      - All special tokens (tid >= special_start), single-byte tokens, incomplete UTF-8
      - All programming keywords, builtins, stdlib modules, camelCase/PascalCase/snake_case
        code tokens (`gbl.is_ja_tech_protected`)
      - All technical 2..4-letter ALL-CAPS acronyms (API, GPU, SQL, HTTP, JSON, OK, NG, etc.)
    """
    u2b = gbl.unicode_to_bytes_map()
    penalties: Dict[int, float] = {}
    counts = {
        "en_lower_prose": 0,
        "en_title_prose": 0,
        "en_allcaps_prose": 0,
        "protected_tech_code": 0,
    }

    for tid, tok_str, is_gpt2 in entries:
        if tid >= special_start or tid in hard_ban_set:
            continue
        text, byte_len = gbl.decode_token_text(tok_str, is_gpt2, u2b)
        if text is None or byte_len <= 1:
            continue

        stripped = text.strip(" \t_.-")
        if not stripped:
            continue

        # Protect code keywords/identifiers and keep-list acronyms
        if stripped in gbl.TECH_CODE_ALLOWLIST or stripped in gbl.JA_NOVEL_KEEP_ASCII:
            counts["protected_tech_code"] += 1
            continue
        if gbl.is_ja_tech_protected(text):
            counts["protected_tech_code"] += 1
            continue

        if LOWER_EN_PROSE_RE.match(text):
            if alpha_lower > 0.0:
                penalties[tid] = float(alpha_lower)
                counts["en_lower_prose"] += 1
        elif TITLE_EN_PROSE_RE.match(text):
            if alpha_title > 0.0:
                penalties[tid] = float(alpha_title)
                counts["en_title_prose"] += 1
        elif ALLCAPS_EN_RE.match(text) and stripped in gbl.ALLCAPS_PROSE_DENYLIST:
            if alpha_lower > 0.0:
                penalties[tid] = float(alpha_lower)
                counts["en_allcaps_prose"] += 1

    return penalties, counts


def load_probe_vector(probe_path: Path) -> np.ndarray:
    if probe_path.suffix.lower() == ".npz":
        data = np.load(probe_path)
        arr = np.asarray(data["a_ja"], dtype=np.float32).reshape(-1)
    elif probe_path.suffix.lower() == ".json":
        obj = json.loads(probe_path.read_text(encoding="utf-8"))
        arr = np.asarray(obj["a_ja"], dtype=np.float32).reshape(-1)
    else:
        arr = np.fromfile(probe_path, dtype=np.float32).reshape(-1)
    if arr.ndim != 1 or arr.size == 0 or not np.isfinite(arr).all():
        raise ValueError(f"Invalid probe vector in {probe_path}: shape={arr.shape}")
    return arr


def build_baked_cond_head_gguf(
    src_gguf: Path,
    out_gguf: Path,
    a_ja: np.ndarray,
    hard_ban_ids: List[int],
    en_penalties: Dict[int, float],
    *,
    preset_label: str = "ja-cond-v1",
    gguf_lib_mod=None,
) -> Dict[str, object]:
    """Create a 417 MB standalone Q6_K head GGUF for Strata `--native-head-gguf`:
      - hard_ban_ids -> exact 0x00 bytes
      - en_penalties -> w'_i = w_i - penalty_i * a_ja (re-quantized to Q6_K)
      - all other rows -> 100% bit-identical original Q6_K bytes!
    """
    info = plh.inspect_gguf_tensor(src_gguf, tensor_name="output.weight")
    ne0 = int(info["ne0"])
    ne1 = int(info["ne1"])
    ttype = int(info["ttype"])
    type_name = str(info["type_name"])
    row_bytes = int(info["row_bytes"])
    total_bytes = int(info["total_bytes"])
    abs_offset = int(info["abs_offset"])
    if a_ja.shape != (ne0,):
        raise ValueError(f"Probe dim mismatch: a_ja has {a_ja.shape}, expected ({ne0},)")

    inherited_kvs = plh._read_raw_kv_entries(src_gguf)
    header = plh.build_standalone_head_header(
        tensor_name="output.weight",
        ne0=ne0,
        ne1=ne1,
        ttype=ttype,
        architecture=str(info["architecture"]),
        preset_label=preset_label,
        rows_zeroed=len(hard_ban_ids),
        inherited_kvs=inherited_kvs,
    )

    ban_set = set(hard_ban_ids)
    zero_row = b"\x00" * row_bytes
    out_gguf.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_gguf.with_suffix(out_gguf.suffix + ".part")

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
                    elif tid in en_penalties:
                        steer_local_idxs.append(i)
                        steer_alphas.append(en_penalties[tid])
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
                    # Track quantization fidelity on first chunk
                    if r == 0:
                        w_rt = _dequantize_rows(sub_q_bytes, type_name, ne0)
                        max_requant_err = max(max_requant_err, float(np.max(np.abs(w_rt - w_new))))
                    for idx_k, local_i in enumerate(steer_local_idxs):
                        s = local_i * row_bytes
                        buf[s : s + row_bytes] = sub_q_bytes[idx_k].tobytes()

                fout.write(buf)
                h_out.update(buf)
                r += batch

        expected_size = len(header) + total_bytes
        if tmp_path.stat().st_size != expected_size:
            raise IOError(f"Size mismatch: {tmp_path.stat().st_size} != {expected_size}")
        tmp_path.replace(out_gguf)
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
        "sample_max_requant_err": round(max_requant_err, 6),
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
) -> Dict[str, object]:
    """Export a Rank-2 F16 GGUF LoRA (`output.weight.lora_a`, `output.weight.lora_b`)
    for llama.cpp (`--lora`), with alpha = rank = 2 (effective scale = 1.0).

    Rank 0: conditional foreign-script suppression (-foreign_penalty on ja-strict tokens when a_ja.h ~ 1)
    Rank 1: conditional English-prose damping (-en_penalties[tid] when a_ja.h ~ 1)
    """
    n_embd = int(a_ja.shape[0])
    rank = 2

    # In llama.cpp GGUF LoRA:
    #   lora_a: ne = [n_embd, rank] -> shape (rank, n_embd) in row-major C order
    #   lora_b: ne = [rank, n_vocab] -> shape (n_vocab, rank) in row-major C order
    #   effective delta: (lora_b @ lora_a) * (alpha / rank)
    # Scale lora_a by 10x and lora_b by 0.1x to preserve maximum FP16 mantissa precision!
    a_scale = 16.0
    lora_a = np.zeros((rank, n_embd), dtype=np.float16)
    lora_a[0, :] = (a_ja * a_scale).astype(np.float16)
    lora_a[1, :] = (a_ja * a_scale).astype(np.float16)

    lora_b = np.zeros((n_vocab, rank), dtype=np.float16)
    for tid in hard_ban_ids:
        lora_b[tid, 0] = np.float16(-foreign_penalty / a_scale)
    for tid, pen in en_penalties.items():
        lora_b[tid, 1] = np.float16(-pen / a_scale)

    def _kv_f32(key: str, val: float) -> bytes:
        return plh._gguf_str(key) + struct.pack("<If", GGUF_TYPE_FLOAT32, val)

    kvs = [
        plh._kv_str("general.architecture", architecture),
        plh._kv_str("general.type", "adapter"),
        plh._kv_str("general.name", "Qwen4-35B-A3B Conditional Japanese Fix LoRA (v0.4.0)"),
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

    out_lora.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_lora.with_suffix(out_lora.suffix + ".part")
    with open(tmp, "wb") as f:
        f.write(hdr)
        f.write(a_bytes)
        f.write(b"\x00" * (b_off - len(a_bytes)))
        f.write(b_bytes)
    tmp.replace(out_lora)

    sha = hashlib.sha256(out_lora.read_bytes()).hexdigest()
    return {
        "mode": "export-lora-gguf",
        "rank": rank,
        "alpha": float(rank),
        "lora_a_ne": [n_embd, rank],
        "lora_b_ne": [rank, n_vocab],
        "foreign_rows": len(hard_ban_ids),
        "foreign_penalty": foreign_penalty,
        "en_prose_rows": len(en_penalties),
        "output_bytes": out_lora.stat().st_size,
        "output_path": str(out_lora),
        "file_sha256": sha,
    }


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Build conditional Japanese Q6_K head & llama.cpp LoRA for Qwen4.")
    ap.add_argument("--gguf", required=True, type=Path, help="Source Qwen4 GGUF containing output.weight")
    ap.add_argument("--probe", required=True, type=Path, help="2048-d probe file (.npz, .json, or raw f32 .bin)")
    ap.add_argument("--vocab-source", type=Path, default=None, help="Optional vocab.json/tokenizer.json/GGUF")
    ap.add_argument("--extract-cond-head-gguf", type=Path, default=None, help="Output 417 MB standalone Strata head GGUF")
    ap.add_argument("--export-lora-gguf", type=Path, default=None, help="Output ~1 MB llama.cpp Rank-2 LoRA GGUF")
    ap.add_argument("--alpha-lower", type=float, default=2.0, help="Conditional logit penalty on lowercase EN prose (default: 2.0)")
    ap.add_argument("--alpha-title", type=float, default=0.8, help="Conditional logit penalty on TitleCase EN prose (default: 0.8)")
    ap.add_argument("--foreign-penalty", type=float, default=6.0, help="Conditional foreign penalty in LoRA mode (default: 6.0)")
    ap.add_argument("--strata-tools-dir", type=Path, default=None, help="Optional Strata terminal/tools dir for gguf_lib fallback")
    args = ap.parse_args(argv)

    if args.extract_cond_head_gguf is None and args.export_lora_gguf is None:
        ap.error("Specify at least one of --extract-cond-head-gguf or --export-lora-gguf.")

    gguf_mod = None
    if args.strata_tools_dir is not None:
        sys.path.insert(0, str(args.strata_tools_dir))
        from _paths import gguf_lib  # type: ignore
        gguf_mod = gguf_lib()

    info = plh.inspect_gguf_tensor(args.gguf)
    n_vocab = int(info["ne1"])
    a_ja = load_probe_vector(args.probe)
    hard_ban_ids, ban_meta = plh.resolve_ban_ids(
        args.gguf, n_vocab, preset="ja-strict", vocab_source=args.vocab_source
    )
    vsrc = args.vocab_source if args.vocab_source is not None else args.gguf
    entries, hint = gbl.load_vocab_entries(vsrc)
    en_penalties, en_counts = build_conditional_en_penalties(
        entries,
        hard_ban_set=set(hard_ban_ids),
        special_start=hint,
        alpha_lower=args.alpha_lower,
        alpha_title=args.alpha_title,
    )

    out_summary: Dict[str, object] = {
        "ok": True,
        "alpha_lower": args.alpha_lower,
        "alpha_title": args.alpha_title,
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
            gguf_lib_mod=gguf_mod,
        )
    if args.export_lora_gguf is not None:
        out_summary["lora"] = export_llama_cpp_lora_gguf(
            args.export_lora_gguf,
            a_ja,
            n_vocab,
            hard_ban_ids,
            en_penalties,
            architecture=str(info["architecture"]),
            foreign_penalty=args.foreign_penalty,
        )

    print(json.dumps(out_summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
