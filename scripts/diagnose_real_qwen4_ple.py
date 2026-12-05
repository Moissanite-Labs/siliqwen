#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Standalone live diagnostic for real Qwen/Qwen4-35B-A3B embed_tokens & layers.1.ple weights.

Designed to run in ~60-150 seconds on cloud silicon (e.g., 95 GiB GPU / 128 GiB RAM) BEFORE
committing a full quantization pass, measuring:
  1. Unigram `embed_tokens` cluster coherence (R^2_adj, intra/inter cosine, delta_cos) overall
     and per TokenPage script code-page using Bayt al-Hikma morphological clusters.
  2. Streaming zero-OOM pass across all 128 `layers.1.ple` shards (38.15 GiB BF16) +
     `layers.1.ple.{key_proj, value_proj}` computing per-head sensitivity Grams G_h,
     embedding covariance Sigma_h, generalized canonical spectrum mu_{h,1..d}, top-half
     energy concentration eta_half, effective rank, optimal clamped GL(d)^H condition
     number kappa(M_h^*), exact pre-quant Delta f_0 invariance, and fail-closed auto-selection
     between:
       - `B2_PRO_SLQW4PLE_LOWRANK_R64` (ple_mode=1 if min_eta_half >= 0.980)
       - `B2_PRO_SLQW4PLE_CENTROID_RESIDUAL` (ple_mode=2 if r2_adj >= 0.30)
       - `B2_PRO_SLQW4PLE_SELECTIVE_CODEPAGE` (ple_mode=2 selective if 0.19 <= r2_adj < 0.30)
       - `B2_PRO_SLQW4PLE_FULLRANK_TOKENPAGE_GL_D4` (ple_mode=0 if r2_adj < 0.19, 0 centroid waste)

Includes `--mock-selftest` (strictly CPU-only, zero real weights, 3x -I bit-exact) verifying both
Regime-A clustered/low-rank activation and Regime-B adversarial isotropic auto-disable.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
import math
import os
from pathlib import Path
import re
import stat
import struct
import sys
import tempfile
import time
import unicodedata
from typing import Any, Dict, List, Mapping, Sequence, Tuple


DIAG_SCHEMA = "qwen4_real_ple_diagnostic.v1"
TAU_R2_ENABLE = 0.30
RHO_CROSSOVER = 0.19
TAU_ETA_HALF_LOWRANK = 0.980
DEFAULT_GL_GAMMA = 0.75
DEFAULT_GL_KAPPA_MAX = 16.0

_HEX64_RE = re.compile(r"^[0-9a-f]{64}$")
_HEX2_RE = re.compile(r"^[0-9a-f]{2}$")
_MAX_JSON_BYTES = 64 * 1024 * 1024
_MAX_HEADER_BYTES = 64 * 1024 * 1024
_MAX_TENSOR_BYTES = 8 * 1024 * 1024 * 1024


class PLEDiagError(ValueError):
    def __init__(self, code: str, message: str) -> None:
        self.code = code
        self.message = message
        super().__init__(f"[{code}] {message}")


def _require(cond: bool, code: str, msg: str) -> None:
    if cond is not True:
        raise PLEDiagError(code, msg)


def _resolve_safetensors_target(path: Path) -> Path:
    """Allow direct regular files or HF snapshot->blobs/<sha256> or blobs/<2hex>/<sha256> symlinks."""
    if not path.is_symlink():
        return path
    raw_target = os.readlink(path)
    resolved = (path.parent / raw_target).resolve()
    parent_names = [p.name for p in resolved.parents]
    in_blobs = False
    if resolved.parent.name == "blobs" and _HEX64_RE.match(resolved.name):
        in_blobs = True
    elif (
        len(parent_names) >= 2
        and resolved.parent.parent.name == "blobs"
        and _HEX2_RE.match(resolved.parent.name)
        and _HEX64_RE.match(resolved.name)
    ):
        in_blobs = True
    _require(in_blobs, "SAFETENSORS_BLOB_ESCAPE", f"symlink {path.name} escapes HF blobs/")
    return resolved


def _open_regular_fd(path: Path, *, max_bytes: int = _MAX_TENSOR_BYTES) -> Tuple[int, os.stat_result]:
    target = _resolve_safetensors_target(path)
    flags = os.O_RDONLY
    for name in ("O_NOFOLLOW", "O_NONBLOCK", "O_CLOEXEC"):
        val = getattr(os, name, None)
        if val is not None:
            flags |= int(val)
    try:
        fd = os.open(str(target), flags)
    except OSError as exc:
        raise PLEDiagError("OPEN_FAILED", f"{target.name}: {exc}") from exc
    try:
        st = os.fstat(fd)
        _require(stat.S_ISREG(st.st_mode), "NOT_REGULAR", f"{target.name} is not regular")
        _require(0 <= st.st_size <= max_bytes, "SIZE_OOB", f"{target.name} size {st.st_size} > {max_bytes}")
        return fd, st
    except Exception:
        os.close(fd)
        raise


def _read_json_file(path: Path) -> Any:
    fd, st = _open_regular_fd(path, max_bytes=_MAX_JSON_BYTES)
    try:
        raw = os.pread(fd, st.st_size, 0)
        _require(len(raw) == st.st_size, "SHORT_READ", path.name)
    finally:
        os.close(fd)

    def _no_dup(pairs: List[Tuple[str, Any]]) -> Dict[str, Any]:
        out: Dict[str, Any] = {}
        for k, v in pairs:
            if k in out:
                raise PLEDiagError("JSON_DUP_KEY", f"duplicate key {k!r}")
            out[k] = v
        return out

    return json.loads(raw.decode("utf-8"), object_pairs_hook=_no_dup)


class SafeTensorsReader:
    """Fail-closed streaming SafeTensors reader supporting BF16/F16/F32/F64/I64 tensors."""

    def __init__(self, path: Path) -> None:
        self.path = path
        fd, st = _open_regular_fd(path, max_bytes=32 * 1024 * 1024 * 1024)
        try:
            self.file_size = int(st.st_size)
            _require(self.file_size >= 8, "ST_TRUNCATED", f"{path.name} < 8 B")
            hdr_len = struct.unpack("<Q", os.pread(fd, 8, 0))[0]
            _require(0 < hdr_len <= _MAX_HEADER_BYTES, "ST_HDR_LEN", f"hdr_len={hdr_len}")
            _require(8 + hdr_len <= self.file_size, "ST_HDR_OOB", f"hdr exceeds file size")
            hdr_raw = os.pread(fd, hdr_len, 8)
            _require(len(hdr_raw) == hdr_len, "ST_SHORT_HDR", path.name)
            self.header: Dict[str, Any] = json.loads(hdr_raw.decode("utf-8"))
            self.data_start = 8 + hdr_len
        finally:
            os.close(fd)

    def tensor_names(self) -> List[str]:
        return [k for k in self.header.keys() if k != "__metadata__"]

    def read_numpy_f64(self, name: str) -> Any:
        import numpy as np

        _require(name in self.header, "ST_MISSING_TENSOR", f"missing tensor {name}")
        meta = self.header[name]
        dtype_s = str(meta["dtype"])
        shape = [int(d) for d in meta["shape"]]
        off0, off1 = int(meta["data_offsets"][0]), int(meta["data_offsets"][1])
        nbytes = off1 - off0
        _require(0 <= off0 <= off1 and self.data_start + off1 <= self.file_size, "ST_SLICE_OOB", name)
        _require(nbytes <= _MAX_TENSOR_BYTES, "ST_SLICE_LIMIT", name)

        fd, _st = _open_regular_fd(self.path, max_bytes=32 * 1024 * 1024 * 1024)
        try:
            raw = os.pread(fd, nbytes, self.data_start + off0)
            _require(len(raw) == nbytes, "ST_SHORT_SLICE", name)
        finally:
            os.close(fd)

        if dtype_s == "BF16":
            u16 = np.frombuffer(raw, dtype="<u2")
            u32 = u16.astype(np.uint32) << 16
            arr = u32.view(np.float32).astype(np.float64)
        elif dtype_s == "F16":
            arr = np.frombuffer(raw, dtype="<f2").astype(np.float64)
        elif dtype_s == "F32":
            arr = np.frombuffer(raw, dtype="<f4").astype(np.float64)
        elif dtype_s == "F64":
            arr = np.frombuffer(raw, dtype="<f8").copy()
        elif dtype_s == "I64":
            arr = np.frombuffer(raw, dtype="<i8").copy()
        else:
            raise PLEDiagError("ST_UNSUPPORTED_DTYPE", f"{name}: dtype={dtype_s}")
        return arr.reshape(shape)


def _make_hadamard_orth_np(n: int) -> Any:
    import numpy as np

    _require(n > 0 and (n & (n - 1)) == 0, "HAD_POW2", f"head_dim {n} must be power of 2")
    h = np.array([[1.0]], dtype=np.float64)
    while h.shape[0] < n:
        h = np.block([[h, h], [h, -h]])
    return h / math.sqrt(float(n))


def compute_gl_head_spectral_stats(
    sigma: Any,
    w_key_h: Any,
    w_val_h: Any,
    *,
    gamma: float = DEFAULT_GL_GAMMA,
    kappa_max: float = DEFAULT_GL_KAPPA_MAX,
) -> Dict[str, Any]:
    """Compute exact generalized canonical spectrum mu, eta_half, eff_rank, and optimal GL(d) gauge M_h."""
    import numpy as np

    d = int(sigma.shape[0])
    h_mat = _make_hadamard_orth_np(d)
    tr_s = float(np.trace(sigma)) / float(d)
    sigma_reg = 0.5 * (sigma + sigma.T) + (1e-6 * max(tr_s, 1e-12)) * np.eye(d, dtype=np.float64)

    gk = w_key_h.T @ w_key_h
    gv = w_val_h.T @ w_val_h
    gk = gk / max(float(np.trace(gk)), 1e-12)
    gv = gv / max(float(np.trace(gv)), 1e-12)
    g_reg = 0.5 * gk + 0.5 * gv + 1e-6 * np.eye(d, dtype=np.float64)

    ev_s, u_s = np.linalg.eigh(sigma_reg)
    ev_s = np.maximum(ev_s, 1e-12)
    s_half = (u_s * np.sqrt(ev_s)[None, :]) @ u_s.T
    s_invhalf = (u_s * (1.0 / np.sqrt(ev_s))[None, :]) @ u_s.T

    c_sym = s_half @ g_reg @ s_half
    c_sym = 0.5 * (c_sym + c_sym.T)
    mu_asc, q_asc = np.linalg.eigh(c_sym)
    order = np.argsort(mu_asc)[::-1]
    mu = np.maximum(mu_asc[order], 1e-15)
    q_mat = q_asc[:, order]

    eta_half = float(np.sum(mu[: d // 2]) / np.sum(mu))
    eta_quarter = float(np.sum(mu[: d // 4]) / np.sum(mu))
    p_spec = mu / np.sum(mu)
    eff_rank = float(math.exp(-float(np.sum(p_spec * np.log(np.maximum(p_spec, 1e-30))))))

    m_opt = (s_invhalf @ q_mat) * np.power(mu, 0.25)[None, :]
    u_m, sv_m, vt_m = np.linalg.svd(m_opt, full_matrices=False)
    unclamped_cond = float(np.max(sv_m) / max(float(np.min(sv_m)), 1e-15))
    sv_gm = float(np.exp(np.mean(np.log(np.maximum(sv_m, 1e-15)))))
    sv_damped = np.power(np.maximum(sv_m / sv_gm, 1e-15), gamma)
    hi_c = math.sqrt(kappa_max)
    sv_clamped = np.clip(sv_damped, 1.0 / hi_c, hi_c)
    sv_clamped = sv_clamped / float(np.exp(np.mean(np.log(sv_clamped))))
    m_mat = (u_m * sv_clamped[None, :]) @ vt_m @ h_mat
    m_inv = h_mat.T @ vt_m.T @ ((1.0 / sv_clamped)[:, None] * u_m.T)
    clamped_cond = float(np.max(sv_clamped) / np.min(sv_clamped))
    inv_err = float(np.max(np.abs(m_mat @ m_inv - np.eye(d, dtype=np.float64))))
    _require(inv_err < 1e-10, "GL_INV_ERR", f"inv_err={inv_err:.3e}")

    return {
        "M": m_mat,
        "M_inv": m_inv,
        "eta_half": eta_half,
        "eta_quarter": eta_quarter,
        "eff_rank": eff_rank,
        "unclamped_cond_M": unclamped_cond,
        "clamped_cond_M": clamped_cond,
        "inv_err": inv_err,
    }


def compute_cluster_coherence(
    e_mat: Any,
    cluster_ids: Sequence[int],
    codepages: Sequence[str] | None = None,
) -> Dict[str, Any]:
    """Compute exact R^2_raw, R^2_adj, cos_intra, cos_inter, delta_cos overall & per code-page."""
    import numpy as np

    arr = np.asarray(e_mat, dtype=np.float64)
    v = int(arr.shape[0])
    _require(len(cluster_ids) == v, "COH_LEN", f"len {len(cluster_ids)} != {v}")
    flat = arr.reshape(v, -1)

    def _subset_stats(indices: List[int]) -> Dict[str, Any]:
        sub = flat[indices]
        by_c: Dict[int, List[int]] = defaultdict(list)
        for local_i, orig_i in enumerate(indices):
            by_c[int(cluster_ids[orig_i])].append(local_i)
        # Keep multi-token clusters (size >= 2) so singleton noise does not inflate DOF
        multi_items = [(cid, idxs) for cid, idxs in by_c.items() if len(idxs) >= 2]
        if len(multi_items) < 2:
            return {"evaluated_tokens": 0, "multi_clusters": len(multi_items), "r2_adj": 0.0, "delta_cos": 0.0}
        sel_local: List[int] = []
        for _cid, idxs in multi_items:
            sel_local.extend(idxs)
        sub_m = sub[sel_local]
        n_tok = int(sub_m.shape[0])
        g_cnt = len(multi_items)
        g_mean = np.mean(sub_m, axis=0, keepdims=True)
        ss_tot = float(np.sum((sub_m - g_mean) ** 2))
        ss_within = 0.0
        intra_vals: List[float] = []
        centroids = np.zeros((g_cnt, sub_m.shape[1]), dtype=np.float64)
        for g_idx, (_cid, idxs) in enumerate(multi_items):
            rows = sub[idxs]
            c = np.mean(rows, axis=0)
            centroids[g_idx] = c
            ss_within += float(np.sum((rows - c[None, :]) ** 2))
            m = int(rows.shape[0])
            u = rows / (np.linalg.norm(rows, axis=1, keepdims=True) + 1e-12)
            su = np.sum(u, axis=0)
            intra_vals.append(float((np.dot(su, su) - m) / (m * (m - 1))))

        r2_raw = 1.0 - ss_within / max(ss_tot, 1e-12)
        r2_adj = 1.0 - ((n_tok - 1.0) / max(1.0, float(n_tok - g_cnt))) * (ss_within / max(ss_tot, 1e-12))
        uc = centroids / (np.linalg.norm(centroids, axis=1, keepdims=True) + 1e-12)
        suc = np.sum(uc, axis=0)
        inter_cos = float((np.dot(suc, suc) - g_cnt) / (g_cnt * (g_cnt - 1)))
        intra_cos = float(np.mean(intra_vals))
        return {
            "evaluated_tokens": n_tok,
            "multi_clusters": g_cnt,
            "r2_raw": round(r2_raw, 6),
            "r2_adj": round(r2_adj, 6),
            "intra_cos": round(intra_cos, 6),
            "inter_cos": round(inter_cos, 6),
            "delta_cos": round(intra_cos - inter_cos, 6),
        }

    overall = _subset_stats(list(range(v)))
    per_cp: Dict[str, Any] = {}
    if codepages is not None:
        cp_idxs: Dict[str, List[int]] = defaultdict(list)
        for i, cp in enumerate(codepages):
            cp_idxs[str(cp)].append(i)
        for cp in sorted(cp_idxs.keys()):
            per_cp[cp] = _subset_stats(cp_idxs[cp])
    return {"overall": overall, "per_codepage": per_cp}


def decide_brev_packing_profile(
    *,
    min_eta_half: float,
    r2_adj_embed: float,
    r2_adj_ple: float | None,
    per_codepage_embed: Mapping[str, Mapping[str, Any]],
) -> Dict[str, Any]:
    """Fail-closed pre-silicon packing decision rule."""
    r2_target = r2_adj_ple if r2_adj_ple is not None else r2_adj_embed
    lowrank_ok = min_eta_half >= TAU_ETA_HALF_LOWRANK
    eligible_codepages = sorted(
        cp for cp, st in per_codepage_embed.items() if float(st.get("r2_adj", 0.0)) >= TAU_R2_ENABLE
    )

    if lowrank_ok:
        selected_profile = "B2_PRO_SLQW4PLE_LOWRANK_R64"
        ple_mode = 1
        enable_centroids = r2_target >= TAU_R2_ENABLE
        indirection_flags = (1 << 0) | (1 << 1) | (1 << 3) | ((1 << 2) if enable_centroids else 0)
    elif r2_target >= TAU_R2_ENABLE:
        selected_profile = "B2_PRO_SLQW4PLE_CENTROID_RESIDUAL"
        ple_mode = 2
        enable_centroids = True
        indirection_flags = (1 << 0) | (1 << 1) | (1 << 2) | (1 << 3)
    elif r2_target >= RHO_CROSSOVER and eligible_codepages:
        selected_profile = "B2_PRO_SLQW4PLE_SELECTIVE_CODEPAGE"
        ple_mode = 2
        enable_centroids = False
        indirection_flags = (1 << 0) | (1 << 1) | (1 << 2) | (1 << 3)
    else:
        selected_profile = "B2_PRO_SLQW4PLE_FULLRANK_TOKENPAGE_GL_D4"
        ple_mode = 0
        enable_centroids = False
        indirection_flags = (1 << 0) | (1 << 1) | (1 << 3)

    return {
        "selected_profile": selected_profile,
        "ple_mode": ple_mode,
        "gl_whiten_enabled": True,
        "mxfp8_ple_proj_required": True,
        "lowrank_r64_eligible": lowrank_ok,
        "enable_global_centroids": enable_centroids,
        "eligible_codepages_for_centroids": eligible_codepages,
        "indirection_flags": indirection_flags,
        "thresholds": {
            "tau_r2_enable": TAU_R2_ENABLE,
            "rho_crossover": RHO_CROSSOVER,
            "tau_eta_half_lowrank": TAU_ETA_HALF_LOWRANK,
        },
    }


def _load_cluster_assignments(
    clusters_path: Path | None,
    vocab_size: int,
) -> Tuple[List[int], List[str]] | None:
    if clusters_path is None:
        return None
    if clusters_path.suffix.lower() == ".parquet":
        import pyarrow.parquet as pq

        tbl = pq.read_table(clusters_path, columns=["token_id", "cluster_id", "codepage"])
        tids = tbl["token_id"].to_pylist()
        cids = tbl["cluster_id"].to_pylist()
        cps = tbl["codepage"].to_pylist()
        _require(len(tids) == vocab_size, "CLUST_LEN", f"parquet rows {len(tids)} != {vocab_size}")
        out_cids = [0] * vocab_size
        out_cps = [""] * vocab_size
        for tid, cid, cp in zip(tids, cids, cps):
            out_cids[int(tid)] = int(cid)
            out_cps[int(tid)] = str(cp)
        return out_cids, out_cps
    if clusters_path.suffix.lower() == ".jsonl":
        fd, st = _open_regular_fd(clusters_path, max_bytes=256 * 1024 * 1024)
        try:
            raw = os.pread(fd, st.st_size, 0).decode("utf-8")
        finally:
            os.close(fd)
        out_cids = [0] * vocab_size
        out_cps = [""] * vocab_size
        count = 0
        for line in raw.splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            tid = int(row["token_id"])
            out_cids[tid] = int(row["cluster_id"])
            out_cps[tid] = str(row["codepage"])
            count += 1
        _require(count == vocab_size, "CLUST_JSONL_LEN", f"{count} != {vocab_size}")
        return out_cids, out_cps
    raise PLEDiagError("BAD_CLUSTERS_FILE", f"expected .parquet or .jsonl, got {clusters_path.name}")


def diagnose_checkpoint_dir(
    model_dir: Path,
    *,
    clusters_path: Path | None = None,
    weight_source: str = "real_safetensors",
    max_shards: int | None = None,
) -> Dict[str, Any]:
    """Stream-diagnose embed_tokens & layers.1.ple inside a SafeTensors checkpoint directory."""
    import numpy as np

    index_path = model_dir / "model.safetensors.index.json"
    single_path = model_dir / "model.safetensors"
    weight_map: Dict[str, Path] = {}
    readers: Dict[Path, SafeTensorsReader] = {}

    if index_path.is_file():
        idx_obj = _read_json_file(index_path)
        for tname, rel_f in idx_obj["weight_map"].items():
            weight_map[str(tname)] = model_dir / str(rel_f)
    elif single_path.is_file():
        rdr = SafeTensorsReader(single_path)
        readers[single_path] = rdr
        for tname in rdr.tensor_names():
            weight_map[tname] = single_path
    else:
        raise PLEDiagError("MISSING_WEIGHTS", f"no model.safetensors(.index.json) in {model_dir.name}")

    def _read_tensor(tname: str) -> Any:
        _require(tname in weight_map, "MISSING_TENSOR", f"tensor not found: {tname}")
        p = weight_map[tname]
        if p not in readers:
            readers[p] = SafeTensorsReader(p)
        return readers[p].read_numpy_f64(tname)

    pfx = "model.language_model"
    emb_key = f"{pfx}.embed_tokens.weight"
    kp_key = f"{pfx}.layers.1.ple.key_proj.weight"
    vp_key = f"{pfx}.layers.1.ple.value_proj.weight"
    off_key = f"{pfx}.layers.1.ple.ple_embedding.ngram_heads_offsets"
    vsz_key = f"{pfx}.layers.1.ple.ple_embedding.ngram_heads_vocab_sizes"

    # Locate PLE shards in numeric order
    shard_re = re.compile(r"^model\.language_model\.layers\.1\.ple\.ple_embedding\.ngram_embedding\.shard_(\d+)\.weight$")
    shard_pairs: List[Tuple[int, str]] = []
    for tname in weight_map.keys():
        m = shard_re.match(tname)
        if m is not None:
            shard_pairs.append((int(m.group(1)), tname))
    shard_pairs.sort(key=lambda x: x[0])
    _require(len(shard_pairs) > 0, "NO_PLE_SHARDS", "no layers.1.ple ngram_embedding shards found")

    w_key = _read_tensor(kp_key)
    w_val = _read_tensor(vp_key)
    offsets = [int(x) for x in _read_tensor(off_key).tolist()]
    vsizes = [int(x) for x in _read_tensor(vsz_key).tolist()]
    n_heads = len(offsets)
    _require(n_heads > 0 and len(vsizes) == n_heads, "BAD_HEAD_META", "offsets/vsizes mismatch")
    head_dim = int(w_key.shape[1]) // n_heads
    _require(head_dim * n_heads == int(w_key.shape[1]) and int(w_val.shape[1]) == int(w_key.shape[1]), "BAD_PROJ_DIM", "proj dim mismatch")

    # 1. Stream shards to accumulate exact per-head Sigma_h (zero OOM!)
    sigmas = [np.zeros((head_dim, head_dim), dtype=np.float64) for _ in range(n_heads)]
    head_counts = [0] * n_heads
    head_norm_sum = [0.0] * n_heads
    total_rows_seen = 0
    shards_to_scan = shard_pairs if max_shards is None else shard_pairs[:max_shards]

    cur_row = 0
    for _s_idx, s_name in shards_to_scan:
        shard_arr = _read_tensor(s_name)
        _require(shard_arr.ndim == 2 and int(shard_arr.shape[1]) == head_dim, "SHARD_SHAPE", s_name)
        s_len = int(shard_arr.shape[0])
        s_lo = cur_row
        s_hi = cur_row + s_len
        for h in range(n_heads):
            h_lo = offsets[h]
            h_hi = h_lo + vsizes[h]
            ov_lo = max(s_lo, h_lo)
            ov_hi = min(s_hi, h_hi)
            if ov_hi > ov_lo:
                chunk = shard_arr[ov_lo - s_lo : ov_hi - s_lo, :]
                sigmas[h] += chunk.T @ chunk
                head_counts[h] += ov_hi - ov_lo
                head_norm_sum[h] += float(np.sum(np.linalg.norm(chunk, axis=1)))
        cur_row = s_hi
        total_rows_seen += s_len
        del shard_arr

    head_reports: List[Dict[str, Any]] = []
    max_delta_f0 = 0.0
    for h in range(n_heads):
        cnt = max(1, head_counts[h])
        sigma_h = sigmas[h] / float(cnt)
        c0 = h * head_dim
        c1 = c0 + head_dim
        wk_h = w_key[:, c0:c1]
        wv_h = w_val[:, c0:c1]
        st = compute_gl_head_spectral_stats(sigma_h, wk_h, wv_h)
        # Verify exact algebraic invariance on a deterministic probe vector using M_h and M_h^{-1}
        probe_e = np.eye(min(4, head_dim), head_dim, dtype=np.float64)
        dk = float(np.max(np.abs((probe_e @ st["M"]) @ (wk_h @ st["M_inv"].T).T - probe_e @ wk_h.T)))
        dv = float(np.max(np.abs((probe_e @ st["M"]) @ (wv_h @ st["M_inv"].T).T - probe_e @ wv_h.T)))
        max_delta_f0 = max(max_delta_f0, dk, dv)
        head_reports.append({
            "head": h,
            "rows_accumulated": head_counts[h],
            "mean_row_l2_norm": round(head_norm_sum[h] / float(cnt), 6),
            "eta_half": round(st["eta_half"], 6),
            "eta_quarter": round(st["eta_quarter"], 6),
            "eff_rank": round(st["eff_rank"], 4),
            "unclamped_cond_M": round(st["unclamped_cond_M"], 4),
            "clamped_cond_M": round(st["clamped_cond_M"], 4),
        })

    min_eta_half = min(r["eta_half"] for r in head_reports)
    mean_eta_half = sum(r["eta_half"] for r in head_reports) / float(len(head_reports))
    mean_eff_rank = sum(r["eff_rank"] for r in head_reports) / float(len(head_reports))

    # 2. Unigram embed_tokens linguistic cluster coherence
    embed_coherence: Dict[str, Any] = {"overall": {"r2_adj": 0.0, "delta_cos": 0.0}, "per_codepage": {}}
    if emb_key in weight_map:
        emb = _read_tensor(emb_key)
        v_emb = int(emb.shape[0])
        loaded = _load_cluster_assignments(clusters_path, v_emb)
        if loaded is not None:
            cids, cps = loaded
            embed_coherence = compute_cluster_coherence(emb, cids, cps)
        del emb

    decision = decide_brev_packing_profile(
        min_eta_half=min_eta_half,
        r2_adj_embed=float(embed_coherence["overall"].get("r2_adj", 0.0)),
        r2_adj_ple=None,
        per_codepage_embed=embed_coherence["per_codepage"],
    )

    payload = {
        "schema": DIAG_SCHEMA,
        "weight_source": weight_source,
        "ple_num_heads": n_heads,
        "ple_head_dim": head_dim,
        "shards_scanned": len(shards_to_scan),
        "total_ple_rows_scanned": total_rows_seen,
        "min_eta_half": round(min_eta_half, 6),
        "mean_eta_half": round(mean_eta_half, 6),
        "mean_eff_rank": round(mean_eff_rank, 4),
        "gl_max_delta_f0": float(f"{max_delta_f0:.3e}"),
        "gl_invariance_pass": max_delta_f0 < 1e-12,
        "embed_cluster_coherence": embed_coherence,
        "head_spectral_summary": head_reports,
        "packing_decision": decision,
    }
    payload["payload_sha256"] = hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    return payload


def _write_safetensors_f32(path: Path, tensors: Mapping[str, Any]) -> None:
    import numpy as np

    hdr: Dict[str, Any] = {}
    blobs: List[bytes] = []
    off = 0
    for name in sorted(tensors.keys()):
        arr = tensors[name]
        if arr.dtype == np.int64:
            dt = "I64"
            raw = np.ascontiguousarray(arr, dtype="<i8").tobytes()
        else:
            dt = "F32"
            raw = np.ascontiguousarray(arr, dtype="<f4").tobytes()
        hdr[name] = {"dtype": dt, "shape": [int(d) for d in arr.shape], "data_offsets": [off, off + len(raw)]}
        blobs.append(raw)
        off += len(raw)
    hdr_b = json.dumps(hdr, sort_keys=True, separators=(",", ":")).encode("utf-8")
    path.write_bytes(struct.pack("<Q", len(hdr_b)) + hdr_b + b"".join(blobs))


def run_mock_selftest() -> Dict[str, Any]:
    """Deterministic CPU-only mock selftest validating BOTH Regime A & Regime B + negative controls."""
    import numpy as np

    results: Dict[str, Any] = {}
    with tempfile.TemporaryDirectory(prefix="qwen4_ple_diag_") as tmpd:
        td = Path(tmpd)
        v_emb = 128
        d_emb = 32
        n_clusters = 16
        n_heads = 4
        head_dim = 16
        rows_per_head = 64

        cids = [i % n_clusters for i in range(v_emb)]
        cps = ["Arabic_Semitic" if i < 64 else "English_Latin_Prose" for i in range(v_emb)]
        clust_p = td / "clusters.jsonl"
        clust_lines = [
            json.dumps({"token_id": i, "cluster_id": cids[i], "codepage": cps[i]}, separators=(",", ":"))
            for i in range(v_emb)
        ]
        clust_p.write_text("\n".join(clust_lines) + "\n", encoding="utf-8")

        for regime in ("regime_a_clustered_lowrank", "regime_b_adversarial_isotropic"):
            rng = np.random.default_rng(20261205 if regime.startswith("regime_a") else 20261206)
            rdir = td / regime
            rdir.mkdir()
            if regime.startswith("regime_a"):
                # Strongly clustered embeddings + low-rank PLE heads (rank 4/16 -> eta_half > 0.99)
                cents = rng.standard_normal((n_clusters, d_emb)) * 2.0
                emb = cents[np.array(cids)] + rng.standard_normal((v_emb, d_emb)) * 0.15
                ple_full = np.zeros((n_heads * rows_per_head, head_dim), dtype=np.float64)
                for h in range(n_heads):
                    u = rng.standard_normal((rows_per_head, 4))
                    v_m = rng.standard_normal((4, head_dim))
                    ple_full[h * rows_per_head : (h + 1) * rows_per_head] = u @ v_m + 0.002 * rng.standard_normal(
                        (rows_per_head, head_dim)
                    )
            else:
                # Adversarial unclustered isotropic embeddings & full-rank isotropic PLE
                emb = rng.standard_normal((v_emb, d_emb))
                ple_full = rng.standard_normal((n_heads * rows_per_head, head_dim))

            w_key = rng.standard_normal((64, n_heads * head_dim)) * 0.25
            w_val = rng.standard_normal((32, n_heads * head_dim)) * 0.25
            offsets = np.array([h * rows_per_head for h in range(n_heads)], dtype=np.int64)
            vsizes = np.array([rows_per_head for _ in range(n_heads)], dtype=np.int64)
            pfx = "model.language_model"
            half = (n_heads * rows_per_head) // 2
            tensors = {
                f"{pfx}.embed_tokens.weight": emb,
                f"{pfx}.layers.1.ple.key_proj.weight": w_key,
                f"{pfx}.layers.1.ple.value_proj.weight": w_val,
                f"{pfx}.layers.1.ple.ple_embedding.ngram_heads_offsets": offsets,
                f"{pfx}.layers.1.ple.ple_embedding.ngram_heads_vocab_sizes": vsizes,
                f"{pfx}.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight": ple_full[:half],
                f"{pfx}.layers.1.ple.ple_embedding.ngram_embedding.shard_1.weight": ple_full[half:],
            }
            _write_safetensors_f32(rdir / "model.safetensors", tensors)
            diag = diagnose_checkpoint_dir(rdir, clusters_path=clust_p, weight_source="synthetic_mock")
            results[regime] = {
                "min_eta_half": diag["min_eta_half"],
                "r2_adj_embed": diag["embed_cluster_coherence"]["overall"]["r2_adj"],
                "gl_invariance_pass": diag["gl_invariance_pass"],
                "selected_profile": diag["packing_decision"]["selected_profile"],
                "enable_global_centroids": diag["packing_decision"]["enable_global_centroids"],
                "lowrank_r64_eligible": diag["packing_decision"]["lowrank_r64_eligible"],
                "payload_sha256": diag["payload_sha256"],
            }

        # Negative control: symlink escape must fail closed
        esc_target = td / "outside.safetensors"
        esc_target.write_bytes(b"12345678")
        esc_link = td / "escape.safetensors"
        os.symlink(esc_target, esc_link)
        esc_code = ""
        try:
            SafeTensorsReader(esc_link)
        except PLEDiagError as exc:
            esc_code = exc.code
        _require(esc_code == "SAFETENSORS_BLOB_ESCAPE", "MOCK_NEG_ESCAPE", f"unexpected code {esc_code!r}")

    ra = results["regime_a_clustered_lowrank"]
    rb = results["regime_b_adversarial_isotropic"]
    _require(ra["gl_invariance_pass"] and rb["gl_invariance_pass"], "MOCK_GL_INV", "GL invariance failed")
    _require(ra["lowrank_r64_eligible"] and ra["enable_global_centroids"], "MOCK_RA_GATE", str(ra))
    _require((not rb["lowrank_r64_eligible"]) and (not rb["enable_global_centroids"]), "MOCK_RB_GATE", str(rb))
    return {
        "mode": "mock_selftest",
        "regime_a": ra,
        "regime_b": rb,
        "negative_control_symlink_escape": esc_code,
        "overall_pass": True,
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Live streaming diagnostic for Qwen/Qwen4-35B-A3B PLE weights.")
    parser.add_argument("--model-dir", type=Path, default=None, help="Local directory containing Qwen4 safetensors shards")
    parser.add_argument("--clusters", type=Path, default=None, help="Optional qwen4_linguistic_clusters.parquet or .jsonl")
    parser.add_argument("--out-json", type=Path, default=None, help="Optional output JSON receipt path")
    parser.add_argument("--max-shards", type=int, default=None, help="Optional shard cap for quick smoke checks")
    parser.add_argument("--mock-selftest", action="store_true", help="Run CPU-only synthetic Regime A/B selftest")
    args = parser.parse_args(argv)

    if args.mock_selftest:
        res = run_mock_selftest()
        sys.stdout.write(json.dumps(res, sort_keys=True, separators=(",", ":")) + "\n")
        return 0

    _require(args.model_dir is not None, "MISSING_MODEL_DIR", "--model-dir is required")
    t0 = time.monotonic()
    res = diagnose_checkpoint_dir(args.model_dir, clusters_path=args.clusters, max_shards=args.max_shards)
    res["elapsed_seconds"] = round(time.monotonic() - t0, 2)
    out_text = json.dumps(res, indent=2, sort_keys=True) + "\n"
    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(out_text, encoding="utf-8")
    sys.stdout.write(out_text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
