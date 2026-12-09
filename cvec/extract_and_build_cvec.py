#!/usr/bin/env python3
"""Extract per-layer Qwen4 hidden states via Strata (STRATA_DUMP_MOE_INPUT) and build
Gram-Schmidt orthogonalized control vectors (cvec.gguf) compatible with Strata & llama.cpp.

How it works:
  1. Tokenizes each contrastive bucket (`ja_clean`, `en_drift`, `zh_drift`, `ja_tech_preserve`)
     using the model's tokenizer (up to 3800 tokens per bucket so each runs as a single prefill chunk).
  2. Runs `strata.exe --serve` with `STRATA_DUMP_MOE_INPUT=<prefix>` and `STRATA_DUMP_MOE_LAYER=all`,
     which dumps exact [T, N=2048] float32 activations (`m.mixed`) at every layer l=0..39.
  3. Maps layer `l+1`'s input activation (`m.mixed` after layer `l`'s FFN + HC write) to `direction.<l>`
     for l = 1..38 (layers 0 and 39 are omitted rather than duplicating layer 38).
  4. Computes two control-vector GGUFs:
     - `project` mode (`qwen4_ja_project_gs.gguf`, **Strata `--cvec-mode project` ONLY**:
       `h <- h - s (h . v) v`):
       Builds the drift direction `u_l = mean(H_drift) - mean(H_ja_clean)`, then applies
       Gram-Schmidt orthogonalization against `mean(H_ja_clean)`, `mean(H_ja_tech_preserve)`,
       and the top-K principal components of clean Japanese + technical Japanese so projecting
       out `v_l` erases English/Chinese drift with minimal distortion to Japanese & coding terms.
       WARNING: Do NOT pass `qwen4_ja_project_gs.gguf` to upstream `llama.cpp` additive CVEC
       (`h <- h + s * v`), because `v_l` points TOWARD drift and additive scaling would amplify it!
     - `add` mode (`qwen4_ja_add.gguf`, experimental):
       Builds unit-normalized `-u_raw` (opposite sign, pointing toward clean Japanese). Not
       residual-norm calibrated and not yet empirically tuned for upstream `llama.cpp`.

Zero third-party dependencies beyond `numpy`.
License: Apache-2.0
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import struct
import subprocess
import sys
import tempfile
import threading
import time
from typing import Dict, List, Tuple

import numpy as np

# GGUF v3 constants
GGUF_MAGIC = b"GGUF"
GGUF_VERSION = 3
GGUF_TYPE_UINT32 = 4
GGUF_TYPE_INT32 = 5
GGUF_TYPE_STRING = 8
GGML_TYPE_F32 = 0
DEFAULT_ALIGN = 32


def _pack_str(s: str) -> bytes:
    b = s.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


def write_cvec_gguf(
    out_path: pathlib.Path,
    directions: Dict[int, np.ndarray],
    *,
    model_hint: str = "qwen4exp",
    layer_count: int = 40,
) -> None:
    """Write a standard llama.cpp / Strata controlvector GGUF v3 file."""
    kv_entries: List[Tuple[str, int, bytes]] = [
        ("general.architecture", GGUF_TYPE_STRING, _pack_str("controlvector")),
        ("controlvector.model_hint", GGUF_TYPE_STRING, _pack_str(model_hint)),
        ("controlvector.layer_count", GGUF_TYPE_INT32, struct.pack("<i", layer_count)),
    ]

    tensor_names = sorted(directions.keys())
    if not tensor_names:
        raise ValueError("Cannot write empty control vector GGUF (no layer directions)")
    tensors: List[Tuple[str, np.ndarray]] = []
    for l in tensor_names:
        arr = np.ascontiguousarray(directions[l], dtype="<f4").reshape(-1)
        if arr.size == 0 or not np.isfinite(arr).all():
            raise ValueError(f"Invalid or non-finite direction vector for layer {l}")
        tensors.append((f"direction.{l}", arr))

    header = bytearray()
    header += GGUF_MAGIC
    header += struct.pack("<I", GGUF_VERSION)
    header += struct.pack("<Q", len(tensors))
    header += struct.pack("<Q", len(kv_entries))

    for key, vtype, vbytes in kv_entries:
        header += _pack_str(key)
        header += struct.pack("<I", vtype)
        header += vbytes

    offset = 0
    for name, arr in tensors:
        header += _pack_str(name)
        header += struct.pack("<I", 1)  # n_dims = 1
        header += struct.pack("<Q", arr.shape[0])
        header += struct.pack("<I", GGML_TYPE_F32)
        header += struct.pack("<Q", offset)
        nbytes = arr.nbytes
        offset += (nbytes + DEFAULT_ALIGN - 1) // DEFAULT_ALIGN * DEFAULT_ALIGN

    pad0 = (DEFAULT_ALIGN - (len(header) % DEFAULT_ALIGN)) % DEFAULT_ALIGN
    header += b"\x00" * pad0

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{out_path.name}.", suffix=".tmp", dir=str(out_path.parent))
    tmp_path = pathlib.Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(header)
            for _, arr in tensors:
                raw = arr.tobytes()
                f.write(raw)
                pad = (DEFAULT_ALIGN - (len(raw) % DEFAULT_ALIGN)) % DEFAULT_ALIGN
                if pad:
                    f.write(b"\x00" * pad)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_path, out_path)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise


def load_strata_tokenizer(strata_terminal_dir: pathlib.Path, tokenizer_dir: pathlib.Path):
    sys.path.insert(0, str(strata_terminal_dir / "tools"))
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


def dump_bucket_activations(
    cfg: dict,
    ids: List[int],
    dump_prefix: pathlib.Path,
    *,
    gpu_experts: str = "1500",
) -> None:
    """Invoke `strata.exe --serve` once with STRATA_DUMP_MOE_INPUT & STRATA_DUMP_MOE_LAYER=all."""
    # Clean old files
    dump_prefix.parent.mkdir(parents=True, exist_ok=True)
    for old in dump_prefix.parent.glob(dump_prefix.name + ".L*"):
        old.unlink()

    drop_val = {
        "--expert-cache", "--adapt-every", "--pcie-frac", "--suffix-draft",
        "--prompt-cache", "--max-context", "--prefill", "--prompt-cache-every",
        "--short-read", "--conversation-cache-mib", "--eos-ids", "--kv", "--kv-resident",
        "--control-vector", "--control-vector-scaled",
        "--cvec-mode", "--cvec-dir",
    }
    drop_val2 = {"--control-vector-layer-range"}
    drop_flag = {"--serve", "--vision", "--resident-experts", "--resident-cpu-experts", "--prefill-head-alias"}

    base = list(cfg["args"])
    cleaned = []
    i = 0
    while i < len(base):
        x = base[i]
        flag_name = x.split("=", 1)[0]
        has_eq = "=" in x
        if flag_name in drop_flag:
            i += 1
            continue
        if flag_name in drop_val2:
            if has_eq:
                i += 2 if (i + 1 < len(base) and not base[i + 1].startswith("-")) else 1
            else:
                i += 3
            continue
        if flag_name in drop_val:
            i += 1 if has_eq else 2
            continue
        cleaned.append(x)
        i += 1

    # Ensure single batched prefill chunk (prompt length > short_read=64 and <= prefill=4096)
    max_ctx = max(2048, len(ids) + 256)
    args = [
        cfg["exe"],
        "--serve",
        *cleaned,
        "--expert-cache", gpu_experts,
        "--adapt-every", "100000",
        "--pcie-frac", "0",
        "--suffix-draft", "0",
        "--prompt-cache", "0",
        "--kv", "fp16",
        "--max-context", str(max_ctx),
        "--prefill", str(max(len(ids) + 64, 2048)),
        "--short-read", "64",
    ]
    env = dict(os.environ)
    env.update(cfg.get("env") or {})
    env["STRATA_ROUTE_TAIL_SKIP"] = "0"
    env["STRATA_PREFILL_CPU_SHARE"] = "0"
    env["STRATA_DUMP_MOE_INPUT"] = str(dump_prefix)
    env["STRATA_DUMP_MOE_LAYER"] = "all"

    stderr_path = dump_prefix.with_suffix(".stderr.txt")
    t0 = time.perf_counter()
    timeout_s = 600.0
    timed_out = threading.Event()
    with open(stderr_path, "w", encoding="utf-8") as errf:
        proc = subprocess.Popen(
            args,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=errf,
            text=True,
            cwd=cfg.get("cwd"),
            env=env,
            bufsize=1,
        )

        def _watchdog() -> None:
            if proc.poll() is None:
                timed_out.set()
                proc.kill()

        timer = threading.Timer(timeout_s, _watchdog)
        timer.daemon = True
        timer.start()
        try:
            ready = False
            for line in proc.stdout:
                if line.startswith("READY"):
                    ready = True
                    break
            if timed_out.is_set():
                raise TimeoutError(f"strata.exe timed out waiting for READY after {timeout_s:.0f}s; see {stderr_path}")
            if not ready:
                rc = proc.wait(timeout=30)
                raise RuntimeError(f"strata.exe exited before READY (rc={rc}); see {stderr_path}")

            # Reset watchdog budget for the prefill/dump phase after READY
            timer.cancel()
            timer = threading.Timer(timeout_s, _watchdog)
            timer.daemon = True
            timer.start()

            proc.stdin.write("GEN 1 " + ",".join(map(str, ids)) + "\n")
            proc.stdin.flush()
            done_line = None
            for line in proc.stdout:
                if line.startswith(("DONE", "ERR")):
                    done_line = line.strip()
                    break
            if timed_out.is_set():
                raise TimeoutError(f"strata.exe timed out waiting for DONE after {timeout_s:.0f}s; see {stderr_path}")
            try:
                proc.stdin.write("QUIT\n")
                proc.stdin.flush()
            except OSError:
                pass
            rc = proc.wait(timeout=120)
            if rc != 0:
                raise RuntimeError(f"strata.exe exited with non-zero code {rc} after QUIT; see {stderr_path}")
        finally:
            timer.cancel()
            if proc.poll() is None:
                proc.kill()
                try:
                    proc.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    pass

    if not done_line or not done_line.startswith("DONE"):
        raise RuntimeError(f"Unexpected engine reply {done_line!r}; see {stderr_path}")
    print(f"  dumped {dump_prefix.name}: {len(ids)} tokens in {time.perf_counter() - t0:.1f}s", flush=True)


def read_dump_layer(prefix: pathlib.Path, layer: int) -> np.ndarray:
    p = pathlib.Path(f"{prefix}.L{layer}")
    with open(p, "rb") as f:
        actual_size = os.fstat(f.fileno()).st_size
        hdr = f.read(24)
        if len(hdr) != 24:
            raise EOFError(f"Truncated dump header in {p}")
        T, N, K = struct.unpack("<3q", hdr)
        if T <= 0 or N <= 0 or K < 0:
            raise ValueError(f"Invalid dump shape T={T}, N={N}, K={K} in {p}")
        act_bytes = 4 * T * N
        expected_plain = 24 + act_bytes
        expected_with_routes = expected_plain + (4 * T * K if K > 0 else 0)
        if actual_size not in (expected_plain, expected_with_routes):
            raise ValueError(
                f"Dump size mismatch in {p}: actual={actual_size} B, expected {expected_plain} B "
                f"(or {expected_with_routes} B with int32[T,K] routing IDs); multi-pass/chunk append?"
            )
        arr = np.fromfile(f, dtype="<f4", count=T * N)
        if arr.size != T * N:
            raise EOFError(f"Truncated dump payload in {p}: got {arr.size} floats, expected {T * N}")
    mat = arr.reshape(T, N).astype(np.float64)
    if not np.isfinite(mat).all():
        raise ValueError(f"Non-finite activations in {p}")
    return mat


def gram_schmidt_orthogonalize(vec: np.ndarray, basis_rows: List[np.ndarray]) -> np.ndarray:
    """Project `vec` onto the orthogonal complement of `basis_rows` via modified Gram-Schmidt."""
    q_basis: List[np.ndarray] = []
    for b in basis_rows:
        w = b.copy()
        for q in q_basis:
            w -= np.dot(w, q) * q
        nrm = float(np.linalg.norm(w))
        if nrm > 1e-8:
            q_basis.append(w / nrm)

    out = vec.copy()
    for q in q_basis:
        out -= np.dot(out, q) * q
    return out


def top_pcs(X: np.ndarray, k: int) -> List[np.ndarray]:
    if k <= 0 or X.shape[0] < 2:
        return []
    Xc = X - X.mean(axis=0, keepdims=True)
    _, _, vt = np.linalg.svd(Xc, full_matrices=False)
    return [vt[i] for i in range(min(k, vt.shape[0]))]


def build_vectors(
    dump_dir: pathlib.Path,
    out_dir: pathlib.Path,
    *,
    n_layers: int = 40,
    preserve_pcs: int = 4,
    en_weight: float = 0.65,
    zh_weight: float = 0.35,
    skip_first_tokens: int = 16,
) -> dict:
    """Compute per-layer Gram-Schmidt `project` and `add` vectors from dumped activations."""
    proj_dirs: Dict[int, np.ndarray] = {}
    add_dirs: Dict[int, np.ndarray] = {}
    en_proj_dirs: Dict[int, np.ndarray] = {}
    layer_stats = []

    # direction.<l> is applied AFTER layer l's FFN write, which feeds layer l+1's MoE input.
    # Omit layer n_layers - 1 (39) rather than duplicating layer 38's activation.
    for l in range(1, n_layers - 1):
        src_layer = l + 1
        H_ja = read_dump_layer(dump_dir / "ja_clean", src_layer)[skip_first_tokens:]
        H_en = read_dump_layer(dump_dir / "en_drift", src_layer)[skip_first_tokens:]
        H_zh = read_dump_layer(dump_dir / "zh_drift", src_layer)[skip_first_tokens:]
        H_tech = read_dump_layer(dump_dir / "ja_tech_preserve", src_layer)[skip_first_tokens:]
        for bname, mat in (("ja_clean", H_ja), ("en_drift", H_en), ("zh_drift", H_zh), ("ja_tech_preserve", H_tech)):
            if mat.shape[0] < 2:
                raise ValueError(f"Bucket {bname} layer {src_layer} has too few tokens after skip={skip_first_tokens}: {mat.shape}")

        mu_ja = H_ja.mean(axis=0)
        mu_en = H_en.mean(axis=0)
        mu_zh = H_zh.mean(axis=0)
        mu_tech = H_tech.mean(axis=0)

        # Raw combined drift direction (points FROM clean Japanese TOWARD EN+ZH drift)
        u_en = mu_en - mu_ja
        u_zh = mu_zh - mu_ja
        # Normalize each component before weighted blend so neither dominates purely by norm
        u_en_u = u_en / max(float(np.linalg.norm(u_en)), 1e-8)
        u_zh_u = u_zh / max(float(np.linalg.norm(u_zh)), 1e-8)
        u_raw = en_weight * u_en_u + zh_weight * u_zh_u

        # Gram-Schmidt preserve subspace: clean JA mean + tech JA mean + top-K PCs of clean JA + tech JA
        H_preserve = np.vstack([H_ja, H_tech])
        basis = [mu_ja, mu_tech] + top_pcs(H_preserve, preserve_pcs)

        v_proj = gram_schmidt_orthogonalize(u_raw, basis)
        v_proj_norm = float(np.linalg.norm(v_proj))
        v_proj_unit = v_proj / max(v_proj_norm, 1e-8)

        # Pure English-drift orthogonalized direction (also useful for analysis / targeted ablations)
        v_en = gram_schmidt_orthogonalize(u_en_u, basis)
        v_en_unit = v_en / max(float(np.linalg.norm(v_en)), 1e-8)

        # Additive vector: points TOWARD clean Japanese (opposite sign of drift!), unit-normalized
        d_add = -u_raw
        d_add_unit = d_add / max(float(np.linalg.norm(d_add)), 1e-8)

        # Measure separation on project direction (positive on drift, ~0 on clean JA / tech JA!)
        dot_ja = H_ja @ v_proj_unit
        dot_tech = H_tech @ v_proj_unit
        dot_en = H_en @ v_proj_unit
        dot_zh = H_zh @ v_proj_unit
        sep_en = float(dot_en.mean() - dot_ja.mean())
        sep_zh = float(dot_zh.mean() - dot_ja.mean())
        pooled_std = float(np.sqrt(0.5 * (dot_ja.var() + 0.5 * (dot_en.var() + dot_zh.var()))) + 1e-8)
        snr = float((en_weight * sep_en + zh_weight * sep_zh) / pooled_std)

        proj_dirs[l] = v_proj_unit.astype(np.float32)
        en_proj_dirs[l] = v_en_unit.astype(np.float32)
        add_dirs[l] = d_add_unit.astype(np.float32)
        for dname, dvec in (("project_gs", proj_dirs[l]), ("en_project_gs", en_proj_dirs[l]), ("add", add_dirs[l])):
            if not np.isfinite(dvec).all():
                raise ValueError(f"Non-finite direction vector produced for {dname} layer {l}")

        layer_stats.append({
            "layer": l,
            "src_moe_layer": src_layer,
            "gs_retained_frac": round(v_proj_norm / max(float(np.linalg.norm(u_raw)), 1e-8), 4),
            "mean_dot_ja": round(float(dot_ja.mean()), 4),
            "mean_dot_tech": round(float(dot_tech.mean()), 4),
            "mean_dot_en": round(float(dot_en.mean()), 4),
            "mean_dot_zh": round(float(dot_zh.mean()), 4),
            "snr": round(snr, 4),
            "mean_norm_ja": round(float(np.linalg.norm(H_ja, axis=1).mean()), 3),
        })

    out_dir.mkdir(parents=True, exist_ok=True)
    p_proj = out_dir / "qwen4_ja_project_gs.gguf"
    p_en = out_dir / "qwen4_ja_en_project_gs.gguf"
    p_add = out_dir / "qwen4_ja_add.gguf"
    write_cvec_gguf(p_proj, proj_dirs, model_hint="qwen4exp", layer_count=n_layers)
    write_cvec_gguf(p_en, en_proj_dirs, model_hint="qwen4exp", layer_count=n_layers)
    write_cvec_gguf(p_add, add_dirs, model_hint="qwen4exp", layer_count=n_layers)

    summary = {
        "n_layers": n_layers,
        "omitted_layers": [0, n_layers - 1],
        "preserve_pcs": preserve_pcs,
        "en_weight": en_weight,
        "zh_weight": zh_weight,
        "outputs": {
            "project_gs": str(p_proj),
            "en_project_gs": str(p_en),
            "add": str(p_add),
        },
        "layer_stats": layer_stats,
    }
    (out_dir / "cvec_stats.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description="Extract Qwen4 activations via Strata and build Japanese cvec.gguf.")
    ap.add_argument("--config", type=pathlib.Path, default=None, help="Strata run config JSON (required unless --skip-extract)")
    ap.add_argument("--strata-terminal", type=pathlib.Path, default=None, help="Path to Strata/terminal (required unless --skip-extract)")
    ap.add_argument(
        "--corpus",
        type=pathlib.Path,
        default=pathlib.Path(__file__).resolve().parent / "contrastive_ja_v1.json",
    )
    ap.add_argument("--dump-dir", required=True, type=pathlib.Path, help="Temp directory for activation dumps")
    ap.add_argument("--out-dir", required=True, type=pathlib.Path, help="Output directory for cvec GGUFs")
    ap.add_argument("--gpu-experts", default="1500")
    ap.add_argument("--preserve-pcs", type=int, default=4)
    ap.add_argument("--skip-extract", action="store_true", help="Reuse existing dumps in --dump-dir")
    args = ap.parse_args()

    dump_dir = args.dump_dir.resolve()
    out_dir = args.out_dir.resolve()

    if not args.skip_extract:
        if args.config is None or args.strata_terminal is None:
            ap.error("--config and --strata-terminal are required unless --skip-extract is set.")
        cfg = json.loads(args.config.read_text(encoding="utf-8-sig"))
        corpus = json.loads(args.corpus.read_text(encoding="utf-8"))["buckets"]
        tok = load_strata_tokenizer(args.strata_terminal, pathlib.Path(cfg["tokenizer"]))
        for name in ("ja_clean", "en_drift", "zh_drift", "ja_tech_preserve"):
            text = "\n\n".join(corpus[name])
            ids = tok.encode(text, parse_special=False)[:3800]
            if len(ids) < 128:
                raise SystemExit(f"Bucket {name} too short: {len(ids)} tokens")
            print(f"[extract] bucket={name} tokens={len(ids)}", flush=True)
            dump_bucket_activations(cfg, ids, dump_dir / name, gpu_experts=args.gpu_experts)

    summary = build_vectors(dump_dir, out_dir, preserve_pcs=args.preserve_pcs)
    print("\nTop 10 layers by drift separation SNR (Gram-Schmidt project mode):")
    top = sorted(summary["layer_stats"], key=lambda r: r["snr"], reverse=True)[:10]
    for r in top:
        print(
            f"  L{r['layer']:2d} (src L{r['src_moe_layer']:2d}): SNR={r['snr']:6.3f} "
            f"gs_keep={r['gs_retained_frac']:.3f} dot_ja={r['mean_dot_ja']:+.3f} "
            f"dot_tech={r['mean_dot_tech']:+.3f} dot_en={r['mean_dot_en']:+.3f} dot_zh={r['mean_dot_zh']:+.3f}"
        )


if __name__ == "__main__":
    main()
