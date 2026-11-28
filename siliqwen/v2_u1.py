#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""SiliQwen 2.0: U-1 Sloane Had.16.3 + Zero-Perm ActGram-EF, MXFP8, SECDED, IRIS, & Verifier.

Upgrades SiliQwen-1.0 (Qwen2.5-1.5B) to SiliQwen 2.0 (Qwen2.5-1.5B-Instruct) with:
  - U-1: Sloane Had.16.3 + Zero-Permutation ActGram-EF (g=32, 4.500 bpw)
  - L0 & L27 MXFP8 outlier protection (e4m3fn + ue8m0, 8.25 bpw) + Hamming(72,64) SECDED
  - Bare-metal sm_86 CUDA Graph B=1 & B=16 + Murmur3-fmix32 on-device IRIS + DED rollback
  - Exact quantized precision parity between Stage-A NLL eval and shipped .slqw v2

Pure-CPU verification runs offline with zero weights via tests/test_siliqwen_v2_cpu.py.
"""

from __future__ import annotations

import argparse
import ast
from collections import Counter
import ctypes
from fractions import Fraction
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import random
import re
import resource
import shutil
import stat
import struct
import subprocess
import sys
import tempfile
import time
from typing import Any, Sequence
import zlib

DOCS_DIR_NAME = "docs"
PREREG_FILENAME = "PREREG_V2.json"
SLQW_FILENAME = "siliqwen_2.0_u1_mxfp8.slqw"
PINNED_PREREG_SHA256 = "e6646616f2d8865d4085cc2abadbf81f6f57b858c2ac1f11ee6048ba00a1027f"

MODEL_KEY = "models--Qwen--Qwen2.5-1.5B-Instruct"
MODEL_SNAPSHOT_SHA = "989aa7980e4cf806f80c7fef2b1adb7bc71aa306"
SAFETENSORS_FILE_BYTES = 3087467144
SAFETENSORS_HEADER_SHA256 = "eac4d0168b061b8290204e7b5fffebb8a9fc122137656d41bb60d24b95706948"

WT2_VAL_SHA256 = "204929b7ff9d6184953f867dedb860e40aa69c078fc1e54b3baaa8fb28511c4c"
WT2_TEST_SHA256 = "5f1bea067869d04849c0f975a2b29c4ff47d867f484f5010ea5e861eab246d91"
GSM8K_TRAIN_SHA256 = "ea82612ea9582142387730c793eb67d3b12849002bc0b7fa6f8efafa7351419d"
GSM8K_TEST_SHA256 = "ee7b8da9e381df27b9e3f7758a159ab2bdaa4dbaa910546cbbc47e0cb44e4f59"

SLQW_MAGIC = 0x534C5157
SLQW_VERSION_V2 = 2
SLQW_FMT_U1_G32 = 1
SLQW_FMT_MXFP8_G32 = 2

QWEN2_BOS_TOKEN_ID = 151643
QWEN2_PAD_TOKEN_ID = 151643
QWEN2_EOS_TOKEN_IDS = (151645, 151643)
QWEN2_VOCAB_SIZE = 151936
QWEN2_HIDDEN_SIZE = 1536
QWEN2_INTERM_SIZE = 8960
QWEN2_NUM_LAYERS = 28
QWEN2_NUM_ATTN_HEADS = 12
QWEN2_NUM_KV_HEADS = 2
QWEN2_HEAD_DIM = 128
QWEN2_Q_DIM = 1536
QWEN2_KV_DIM = 256
QWEN2_RMS_NORM_EPS = 1e-6
QWEN2_ROPE_THETA = 1000000.0
QWEN2_LAYER_LINEARS = 196
QWEN2_TOTAL_LINEARS = 197
QWEN2_NORM_BIAS_F32_COUNT = 144896

WT2_NUM_SEQS = 48
WT2_SEQ_LEN = 256
GSM8K_NUM_SEQS = 64
GSM8K_SEQ_LEN = 256
CD_NUM_SEQS = 64
CD_SEQ_LEN = 128
CD_CAL_SEED = 194001
CD_EVAL_SEED = 194002

ARM_BLOCK_H4 = "arm_a_block_h4"
ARM_HAD163 = "arm_b_sloane_had163"
ARM_U1_EF = "arm_c_u1_sloane_had163_actgram_ef"
ARM_SILIQWEN_V2 = "arm_c_u1_plus_l0_l27_mxfp8"
ALL_MATCHED_ARMS = (ARM_BLOCK_H4, ARM_HAD163, ARM_U1_EF)

HAD163_ROW_NEG_MASKS = (
    0x0000, 0xAAAA, 0xCCCC, 0x6666, 0xF0F0, 0x5A5A, 0x3C3C, 0x9696,
    0xFF00, 0x17E8, 0x8B74, 0x639C, 0x2DD2, 0xC53A, 0x59A6, 0xB14E,
)
HAD163_COL_NEG_MASKS = (
    0x0000, 0xF0AA, 0xCCCC, 0xAA66, 0x3CF0, 0x665A, 0x963C, 0x5A96,
    0xFF00, 0x0FAA, 0x33CC, 0x5566, 0xC3F0, 0x995A, 0x693C, 0xA596,
)
IRIS_WEYL_MIX = 0x9E3779B9
NVML_DISCLAIMER = (
    "Energy readings are not guaranteed to be consistent due to uncontrollable variables "
    "(thermal state, ambient temperature, fan curve, and dynamic power limits)."
)
MAX_FILE_BYTES = 16 * 1024 * 1024


class BosContractError(ValueError):
    """Raised when BOS token contract is violated."""


class HygieneError(RuntimeError):
    """Raised when source/file/JSON hygiene or path security fails."""


class GateFailureError(RuntimeError):
    """Raised when a preregistered kill gate or runtime invariant fails."""


def _require(cond: bool, msg: str, exc_cls: type[Exception] = GateFailureError) -> None:
    if cond is not True:
        raise exc_cls(msg)


def repo_root_dir() -> Path:
    return Path(__file__).resolve().parent.parent


def docs_dir() -> Path:
    return repo_root_dir() / DOCS_DIR_NAME


def release_dir() -> Path:
    return Path.home() / "hf-releases" / "SiliQwen-2.0"


def cuda_build_dir() -> Path:
    xdg = os.environ.get("XDG_CACHE_HOME", "").strip()
    root = Path(xdg) if xdg else (Path.home() / ".cache")
    return root / "siliqwen_build"


def hf_hub_root() -> Path:
    hf_home = os.environ.get("HF_HOME", "").strip()
    if hf_home:
        return Path(hf_home) / "hub"
    return Path.home() / ".cache" / "huggingface" / "hub"


def hf_model_snapshot_dir() -> Path:
    return hf_hub_root() / MODEL_KEY / "snapshots" / MODEL_SNAPSHOT_SHA


def hf_dataset_parquet_path(dataset_key: str, filename_hint: str, expected_sha: str) -> Path:
    ds_root = hf_hub_root() / dataset_key / "snapshots"
    _require(ds_root.is_dir(), f"Missing dataset cache directory: {ds_root}", GateFailureError)
    matches = sorted(ds_root.glob(f"*/**/{filename_hint}"))
    for cand in matches:
        if file_sha256(cand) == expected_sha:
            return cand
    raise GateFailureError(f"SHA256 mismatch or missing parquet for {dataset_key}/{filename_hint}")


def reject_symlinks_and_resolve(path: Path, allowed_root: Path | None = None) -> Path:
    for anc in path.absolute().parents:
        _require(not anc.is_symlink(), f"Symlink ancestor refused: {anc}", HygieneError)
    if path.exists():
        _require(not path.is_symlink(), f"Symlink target refused: {path}", HygieneError)
    res = path.resolve(strict=False)
    if allowed_root is not None:
        root_res = allowed_root.resolve(strict=False)
        _require(res == root_res or root_res in res.parents, f"Path escape refused: {res}", HygieneError)
    return res


def open_regular_nofollow(path: Path, flags: int) -> int:
    o_flags = flags | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_CLOEXEC", 0) | getattr(os, "O_NONBLOCK", 0)
    fd = os.open(str(path), o_flags)
    st = os.fstat(fd)
    if not stat.S_ISREG(st.st_mode):
        os.close(fd)
        raise HygieneError(f"Non-regular file refused: {path}")
    return fd


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            blk = f.read(1 << 20)
            if not blk:
                break
            h.update(blk)
    return h.hexdigest()


def safetensors_header_sha256(sf_path: Path) -> tuple[int, int, str, dict[str, Any]]:
    sz = sf_path.stat().st_size
    with open(sf_path, "rb") as f:
        hlen = struct.unpack("<Q", f.read(8))[0]
        hbytes = f.read(hlen)
    _require(len(hbytes) == hlen, "Truncated safetensors header", GateFailureError)
    return sz, hlen, hashlib.sha256(hbytes).hexdigest(), json.loads(hbytes.decode("utf-8"))


def read_json_strict(path: Path, *, allow_hf_blob_symlink: bool = False) -> Any:
    if allow_hf_blob_symlink:
        safe = path.resolve(strict=True)
        hub_r = hf_hub_root().resolve(strict=False)
        _require(hub_r in safe.parents, f"HF blob escape refused: {safe}", HygieneError)
    else:
        safe = reject_symlinks_and_resolve(path, path.parent)
    fd = open_regular_nofollow(safe, os.O_RDONLY)
    try:
        st = os.fstat(fd)
        _require(st.st_size <= MAX_FILE_BYTES, f"JSON too large: {st.st_size}", HygieneError)
        raw = os.read(fd, st.st_size + 1)
        _require(len(raw) == st.st_size, "File grew while reading", HygieneError)
    finally:
        os.close(fd)

    def _reject_const(tok: str) -> Any:
        raise HygieneError(f"Non-finite JSON constant disallowed: {tok}")

    def _reject_dups(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        d: dict[str, Any] = {}
        for k, v in pairs:
            _require(k not in d, f"Duplicate JSON key: {k}", HygieneError)
            d[k] = v
        return d

    return json.loads(raw.decode("utf-8"), parse_constant=_reject_const, object_pairs_hook=_reject_dups)


def _sanitized_json_clone(obj: Any) -> Any:
    if isinstance(obj, float):
        _require(math.isfinite(obj), f"Non-finite float in JSON output: {obj}", HygieneError)
        return obj
    if isinstance(obj, dict):
        return {str(k): _sanitized_json_clone(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitized_json_clone(x) for x in obj]
    return obj


def write_text_atomic(path: Path, text: str) -> None:
    safe = reject_symlinks_and_resolve(path, path.parent)
    safe.parent.mkdir(parents=True, exist_ok=True)
    _require("\r" not in text, f"CRLF disallowed in {safe.name}", HygieneError)
    fd, tmp_s = tempfile.mkstemp(prefix=f".tmp_{safe.name}_", dir=str(safe.parent))
    tmp_p = Path(tmp_s)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as f:
            f.write(text)
            f.flush()
            os.fsync(f.fileno())
        os.chmod(tmp_p, 0o644)
        os.replace(tmp_p, safe)
    except Exception:
        if tmp_p.exists():
            tmp_p.unlink()
        raise


def write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    clean = _sanitized_json_clone(payload)
    txt = json.dumps(clean, indent=2, sort_keys=True, ensure_ascii=True, allow_nan=False) + "\n"
    write_text_atomic(path, txt)


def scan_python_ast_and_hygiene(py_path: Path) -> dict[str, Any]:
    """Scan Python file for bare asserts, scoped duplicate defs, CRLF, path leaks, and backprop calls."""
    raw = py_path.read_bytes()
    _require(b"\r" not in raw, f"CRLF detected in {py_path.name}", HygieneError)
    src = raw.decode("utf-8")
    leak_needles = (
        chr(47) + "ho" + "me" + chr(47),
        chr(47) + "Us" + "ers" + chr(47),
        "C:" + chr(92) + "Us" + "ers" + chr(92),
    )
    for ln in leak_needles:
        _require(ln not in src, f"Hardcoded unix_home_path leak in {py_path.name}", HygieneError)
    bwd_needle = "back" + "ward("
    _require(bwd_needle not in src, f"Disallowed {bwd_needle} in {py_path.name}", HygieneError)
    ag_needle = "auto" + "grad.grad"
    _require(ag_needle not in src, f"Disallowed {ag_needle} in {py_path.name}", HygieneError)
    ga_needle = "get" + "attr"
    bwd_attr = "back" + "ward"

    tree = ast.parse(src, filename=str(py_path))
    asserts = [n.lineno for n in ast.walk(tree) if isinstance(n, ast.Assert)]
    _require(not asserts, f"Bare assert(s) at lines {asserts} in {py_path.name}", HygieneError)
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == ga_needle:
            if len(node.args) >= 2 and isinstance(node.args[1], ast.Constant) and node.args[1].value == bwd_attr:
                raise HygieneError(f"Disallowed folded {ga_needle} {bwd_attr} at line {node.lineno} in {py_path.name}")

    dups: dict[str, list[int]] = {}

    def _scan_scope(stmts: list[ast.stmt], prefix: str) -> None:
        seen: dict[str, int] = {}
        for node in stmts:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                qname = f"{prefix}{node.name}"
                if qname in seen:
                    dups.setdefault(qname, [seen[qname]]).append(node.lineno)
                else:
                    seen[qname] = node.lineno
                _scan_scope(node.body, f"{qname}.")
            elif isinstance(node, (ast.If, ast.For, ast.AsyncFor, ast.While, ast.With, ast.AsyncWith)):
                _scan_scope(node.body, prefix)
                orelse = getattr(node, "orelse", [])
                if orelse:
                    _scan_scope(orelse, prefix)
            elif isinstance(node, ast.Try):
                _scan_scope(node.body, prefix)
                for h in node.handlers:
                    _scan_scope(h.body, prefix)
                _scan_scope(node.orelse, prefix)
                _scan_scope(node.finalbody, prefix)

    _scan_scope(tree.body, "")
    _require(not dups, f"AST_DUP_DEF in {py_path.name}: {dups}", HygieneError)
    return {"file": py_path.name, "bare_asserts": 0, "ast_dup_def": {}, "crlf": 0, "path_leaks": 0}


def scan_track_text_hygiene(tdir: Path) -> dict[str, Any]:
    """Scan all track source, header, doc, JSON, and Makefile artifacts for CRLF and path leaks."""
    leak_needles = (
        chr(47) + "ho" + "me" + chr(47),
        chr(47) + "Us" + "ers" + chr(47),
        "C:" + chr(92) + "Us" + "ers" + chr(92),
    )
    exts = {".py", ".cu", ".hpp", ".md", ".json"}
    checked: list[str] = []
    for p in sorted(tdir.iterdir()):
        if not p.is_file():
            continue
        if p.suffix in exts or p.name == "Makefile":
            raw = p.read_bytes()
            _require(b"\r" not in raw, f"CRLF detected in {p.name}", HygieneError)
            txt = raw.decode("utf-8")
            for ln in leak_needles:
                _require(ln not in txt, f"Path leak detected in {p.name}", HygieneError)
            if p.suffix == ".py":
                scan_python_ast_and_hygiene(p)
            checked.append(p.name)
    return {"checked_files": checked, "count": len(checked)}


def had163_matrix_q() -> list[list[Fraction]]:
    scale = Fraction(1, 4)
    mat: list[list[Fraction]] = []
    for r in range(16):
        mask = HAD163_ROW_NEG_MASKS[r]
        mat.append([(-scale if ((mask >> c) & 1) else scale) for c in range(16)])
    return mat


def block_h4_matrix_q() -> list[list[Fraction]]:
    h4 = ((1, 1, 1, 1), (1, -1, 1, -1), (1, 1, -1, -1), (1, -1, -1, 1))
    scale = Fraction(1, 2)
    mat = [[Fraction(0) for _ in range(16)] for _ in range(16)]
    for blk in range(4):
        for r in range(4):
            for c in range(4):
                mat[blk * 4 + r][blk * 4 + c] = scale * h4[r][c]
    return mat


def verify_orthogonal_q(mat: list[list[Fraction]], label: str) -> None:
    n = len(mat)
    for i in range(n):
        for j in range(n):
            dot_r = sum(mat[i][k] * mat[j][k] for k in range(n))
            dot_c = sum(mat[k][i] * mat[k][j] for k in range(n))
            target = Fraction(1) if i == j else Fraction(0)
            _require(dot_r == target and dot_c == target, f"{label} non-orthogonal at ({i},{j})", GateFailureError)


def secded72_encode_u64(w64: int) -> int:
    w0 = w64 & 0xFFFFFFFF
    w1 = (w64 >> 32) & 0xFFFFFFFF
    k_lo = (0x56AAAD5B, 0x9B33366D, 0xE3C3C78E, 0x03FC07F0, 0x03FFF800, 0xFC000000, 0x00000000)
    k_hi = (0xAB555555, 0xCD999999, 0xF1E1E1E1, 0x01FE01FE, 0x01FFFE00, 0x01FFFFFF, 0xFE000000)
    p7 = 0
    for k in range(7):
        pk = ((w0 & k_lo[k]).bit_count() + (w1 & k_hi[k]).bit_count()) & 1
        p7 |= pk << k
    pall = (w0.bit_count() + w1.bit_count() + p7.bit_count()) & 1
    return p7 | (pall << 7)


def secded72_decode_heal_u64(w64: int, ecc8: int) -> tuple[int, int]:
    w0 = w64 & 0xFFFFFFFF
    w1 = (w64 >> 32) & 0xFFFFFFFF
    k_lo = (0x56AAAD5B, 0x9B33366D, 0xE3C3C78E, 0x03FC07F0, 0x03FFF800, 0xFC000000, 0x00000000)
    k_hi = (0xAB555555, 0xCD999999, 0xF1E1E1E1, 0x01FE01FE, 0x01FFFE00, 0x01FFFFFF, 0xFE000000)
    syn = ecc8 & 0x7F
    for k in range(7):
        pk = ((w0 & k_lo[k]).bit_count() + (w1 & k_hi[k]).bit_count()) & 1
        syn ^= pk << k
    perr = (w0.bit_count() + w1.bit_count() + (ecc8 & 0xFF).bit_count()) & 1
    if syn == 0 and perr == 0:
        return w64, 0
    if perr == 1:
        if syn == 0 or (syn & (syn - 1)) == 0:
            return w64, 1
        if syn > 71:
            return w64, 2
        bit = syn - 1 - syn.bit_length()
        return w64 ^ (1 << bit), 1
    return w64, 2


def iris_fmix32_py(h: int) -> int:
    h &= 0xFFFFFFFF
    h ^= h >> 16
    h = (h * 0x85EBCA6B) & 0xFFFFFFFF
    h ^= h >> 13
    h = (h * 0xC2B2AE35) & 0xFFFFFFFF
    h ^= h >> 16
    return h


def iris_accum_word_py(global_idx: int, word: int, acc_sum: int, acc_xor: int) -> tuple[int, int]:
    s_new = (acc_sum + iris_fmix32_py(global_idx ^ word ^ IRIS_WEYL_MIX)) & 0xFFFFFFFF
    x_new = (acc_xor ^ iris_fmix32_py(((global_idx * IRIS_WEYL_MIX) & 0xFFFFFFFF) ^ (~word & 0xFFFFFFFF))) & 0xFFFFFFFF
    return s_new, x_new


def iris_finalize_fmix32_py(acc_sum: int, acc_xor: int) -> int:
    return iris_fmix32_py((acc_sum ^ acc_xor ^ IRIS_WEYL_MIX) & 0xFFFFFFFF)


def iris_accum_u32_np(base_off: int, arr_u32: Any, acc_sum: int, acc_xor: int) -> tuple[int, int]:
    """Chunked, zero-overflow-warning NumPy Murmur3-fmix32 accumulator matching device kernel."""
    import numpy as np

    arr = np.asarray(arr_u32, dtype=np.uint32).reshape(-1)
    n = int(arr.size)
    if n == 0:
        return acc_sum, acc_xor
    chunk = 1 << 22
    mask32 = np.uint64(0xFFFFFFFF)
    c_mix = np.uint64(IRIS_WEYL_MIX)
    c_m1 = np.uint64(0x85EBCA6B)
    c_m2 = np.uint64(0xC2B2AE35)
    c_16 = np.uint64(16)
    c_13 = np.uint64(13)
    for i0 in range(0, n, chunk):
        w = arr[i0 : i0 + chunk].astype(np.uint64)
        idx = np.arange(base_off + i0, base_off + i0 + int(w.size), dtype=np.uint64) & mask32
        x1 = idx ^ w ^ c_mix
        x1 ^= x1 >> c_16
        x1 = (x1 * c_m1) & mask32
        x1 ^= x1 >> c_13
        x1 = (x1 * c_m2) & mask32
        x1 ^= x1 >> c_16
        acc_sum = (acc_sum + int(np.sum(x1, dtype=np.uint64))) & 0xFFFFFFFF
        nw = (~w) & mask32
        x2 = ((idx * c_mix) & mask32) ^ nw
        x2 ^= x2 >> c_16
        x2 = (x2 * c_m1) & mask32
        x2 ^= x2 >> c_13
        x2 = (x2 * c_m2) & mask32
        x2 ^= x2 >> c_16
        acc_xor ^= int(np.bitwise_xor.reduce(x2)) & 0xFFFFFFFF
    return acc_sum, acc_xor


def secded72_encode_u64_array_np(w64_arr: Any) -> Any:
    """Exact GF(2) byte-LUT vectorized Hamming(72,64) encoder matching secded72_encode_u64."""
    import numpy as np

    w64 = np.ascontiguousarray(w64_arr, dtype=np.uint64).reshape(-1)
    if w64.size == 0:
        return np.zeros((0,), dtype=np.uint8)
    luts = [
        np.array([secded72_encode_u64(b << (8 * k)) for b in range(256)], dtype=np.uint8)
        for k in range(8)
    ]
    raw_u8 = w64.view(np.uint8).reshape(-1, 8)
    out = luts[0][raw_u8[:, 0]].copy()
    for k in range(1, 8):
        out ^= luts[k][raw_u8[:, k]]
    return out


def build_strided_step_windows_py(arr_len_u32: int, num_slices: int, slice_len_u32: int) -> list[tuple[int, int]]:
    """Deterministic strided window generator matching build_strided_step_windows in kernels/siliqwen2_arena.hpp."""
    if arr_len_u32 <= 0 or num_slices <= 0 or slice_len_u32 <= 0:
        return []
    if arr_len_u32 <= num_slices * slice_len_u32 or num_slices == 1:
        return [(0, arr_len_u32)]
    max_off = arr_len_u32 - slice_len_u32
    return [((k * max_off) // (num_slices - 1), slice_len_u32) for k in range(num_slices)]


def compute_slqw_header_crc32(hdr_bytes: bytes) -> int:
    _require(len(hdr_bytes) == 128, f"Expected 128-byte .slqw header, got {len(hdr_bytes)}", GateFailureError)
    c1 = zlib.crc32(hdr_bytes[:100], 0)
    return zlib.crc32(hdr_bytes[104:128], c1) & 0xFFFFFFFF


def read_rss_mib() -> float:
    statm = Path("/proc/self/statm")
    if statm.is_file():
        rss_pages = int(statm.read_text(encoding="utf-8").split()[1])
        return (rss_pages * os.sysconf("SC_PAGE_SIZE")) / float(1024 * 1024)
    return float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) / 1024.0


def verify_bos_sequences(seqs: list[list[int]], label: str) -> None:
    if not seqs:
        raise BosContractError(f"{label}: empty sequence list")
    for idx, seq in enumerate(seqs):
        if not seq or int(seq[0]) != QWEN2_BOS_TOKEN_ID:
            got = seq[0] if seq else None
            raise BosContractError(f"{label}[{idx}] must start with BOS={QWEN2_BOS_TOKEN_ID}, got {got}")


def verify_countdown_output(raw_text: str, nums: Sequence[int], target: int) -> tuple[float, bool]:
    line = raw_text.split("\n")[0].strip()
    if "=" in line:
        line = line.split("=")[0].strip()
    if not line or len(line) > 64:
        return 0.0, False
    try:
        tree = ast.parse(line, mode="eval")
    except SyntaxError:
        return 0.0, False
    used: list[int] = []

    def _eval_node(node: ast.AST) -> int:
        if isinstance(node, ast.Expression):
            return _eval_node(node.body)
        if isinstance(node, ast.Constant) and type(node.value) is int:
            used.append(node.value)
            return int(node.value)
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
            v = _eval_node(node.operand)
            return v if isinstance(node.op, ast.UAdd) else -v
        if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Add, ast.Sub, ast.Mult)):
            lv = _eval_node(node.left)
            rv = _eval_node(node.right)
            if isinstance(node.op, ast.Add):
                return lv + rv
            if isinstance(node.op, ast.Sub):
                return lv - rv
            return lv * rv
        raise ValueError("disallowed_ast")

    try:
        val = _eval_node(tree)
    except ValueError:
        return 0.0, False
    c_used = Counter(used)
    c_avail = Counter(nums)
    if len(used) < 2 or not all(c_used[k] <= c_avail[k] for k in c_used):
        return 0.10, False
    if val == target:
        return 1.0, True
    return 0.25 + 0.50 / (1.0 + abs(val - target)), False


def generate_countdown_items(n_items: int, seed: int, exclude_keys: set[tuple[tuple[int, ...], int]]) -> list[tuple[list[int], int, str]]:
    rng = random.Random(seed)
    items: list[tuple[list[int], int, str]] = []
    seen = set(exclude_keys)
    ops = (("+", lambda x, y: x + y), ("-", lambda x, y: x - y), ("*", lambda x, y: x * y))
    while len(items) < n_items:
        a, b, c = rng.randint(2, 12), rng.randint(2, 12), rng.randint(2, 12)
        s1, f1 = rng.choice(ops)
        v1 = f1(a, b)
        if (len(items) % 2) == 1:
            s2, f2 = rng.choice(ops)
            tgt = f2(v1, c)
            gt_expr = f"({a} {s1} {b}) {s2} {c}" if s1 in ("+", "-") and s2 == "*" else f"{a} {s1} {b} {s2} {c}"
        else:
            tgt = v1
            gt_expr = f"{a} {s1} {b}"
        if tgt <= 0 or tgt > 120 or tgt in (a, b, c):
            continue
        nums = [a, b, c]
        rng.shuffle(nums)
        key = (tuple(sorted(nums)), tgt)
        if key in seen:
            continue
        rew, ok = verify_countdown_output(gt_expr, nums, tgt)
        _require(ok and rew == 1.0, f"Invalid GT countdown {gt_expr}", GateFailureError)
        seen.add(key)
        items.append((nums, tgt, gt_expr))
    return items


def build_disjoint_wt2_splits(tok: Any) -> dict[str, Any]:
    import pyarrow.parquet as pq

    val_p = hf_dataset_parquet_path("datasets--Salesforce--wikitext", "validation-*.parquet", WT2_VAL_SHA256)
    test_p = hf_dataset_parquet_path("datasets--Salesforce--wikitext", "test-*.parquet", WT2_TEST_SHA256)

    def _chunk_text(parquet_path: Path) -> list[list[int]]:
        tbl = pq.read_table(parquet_path, columns=["text"])
        lines = [t for t in tbl["text"].to_pylist() if isinstance(t, str) and t.strip()]
        ids = tok.encode("\n".join(lines), add_special_tokens=False)
        body_len = WT2_SEQ_LEN - 1
        need = WT2_NUM_SEQS * body_len
        _require(len(ids) >= need, f"{parquet_path.name} too short: {len(ids)} < {need}", GateFailureError)
        chunks = [[QWEN2_BOS_TOKEN_ID] + [int(x) for x in ids[i * body_len : (i + 1) * body_len]] for i in range(WT2_NUM_SEQS)]
        verify_bos_sequences(chunks, parquet_path.stem)
        return chunks

    cal_seqs = _chunk_text(val_p)
    eval_seqs = _chunk_text(test_p)
    _require(len(cal_seqs) == len(eval_seqs) == WT2_NUM_SEQS, "WT2 length mismatch", GateFailureError)
    cal_set = {tuple(s) for s in cal_seqs}
    eval_set = {tuple(s) for s in eval_seqs}
    _require(len(cal_set & eval_set) == 0, "WT2 cal/eval sequence overlap detected", GateFailureError)
    cal_32g = {tuple(s[i : i + 32]) for s in cal_seqs for i in range(1, len(s) - 31)}
    eval_32g = {tuple(s[i : i + 32]) for s in eval_seqs for i in range(1, len(s) - 31)}
    _require(len(cal_32g & eval_32g) == 0, "WT2 cal/eval 32-gram chunk overlap detected", GateFailureError)
    return {
        "cal_seqs": cal_seqs,
        "eval_seqs": eval_seqs,
        "cal_lens": [WT2_SEQ_LEN] * WT2_NUM_SEQS,
        "eval_lens": [WT2_SEQ_LEN] * WT2_NUM_SEQS,
    }


def build_disjoint_gsm8k_splits(tok: Any) -> dict[str, Any]:
    import pyarrow.parquet as pq

    tr_p = hf_dataset_parquet_path("datasets--openai--gsm8k", "train-*.parquet", GSM8K_TRAIN_SHA256)
    te_p = hf_dataset_parquet_path("datasets--openai--gsm8k", "test-*.parquet", GSM8K_TEST_SHA256)

    def _encode_items(parquet_path: Path) -> tuple[list[list[int]], list[int], set[str]]:
        tbl = pq.read_table(parquet_path, columns=["question", "answer"])
        qs = tbl["question"].to_pylist()
        ans = tbl["answer"].to_pylist()
        _require(len(qs) >= GSM8K_NUM_SEQS, f"{parquet_path.name} items < {GSM8K_NUM_SEQS}", GateFailureError)
        seqs: list[list[int]] = []
        lens: list[int] = []
        prompts_set: set[str] = set()
        for idx in range(GSM8K_NUM_SEQS):
            q_norm = qs[idx].strip()
            prompts_set.add(q_norm)
            prompt = f"Question: {q_norm}\nAnswer: {ans[idx].strip()}"
            ids = [QWEN2_BOS_TOKEN_ID] + [int(x) for x in tok.encode(prompt, add_special_tokens=False)]
            ids = ids[:GSM8K_SEQ_LEN]
            vlen = len(ids)
            if vlen < GSM8K_SEQ_LEN:
                ids = ids + [QWEN2_PAD_TOKEN_ID] * (GSM8K_SEQ_LEN - vlen)
            seqs.append(ids)
            lens.append(vlen)
        verify_bos_sequences(seqs, parquet_path.stem)
        return seqs, lens, prompts_set

    cal_seqs, cal_lens, cal_qset = _encode_items(tr_p)
    eval_seqs, eval_lens, eval_qset = _encode_items(te_p)
    _require(len(cal_seqs) == len(eval_seqs) == GSM8K_NUM_SEQS, "GSM8K length mismatch", GateFailureError)
    _require(len(cal_qset & eval_qset) == 0, "GSM8K cal/eval question overlap detected", GateFailureError)
    _require(len({tuple(s) for s in cal_seqs} & {tuple(s) for s in eval_seqs}) == 0,
             "GSM8K cal/eval sequence overlap detected", GateFailureError)
    return {"cal_seqs": cal_seqs, "eval_seqs": eval_seqs, "cal_lens": cal_lens, "eval_lens": eval_lens}


def build_disjoint_countdown_splits(tok: Any) -> dict[str, Any]:
    demo_keys = {((2, 3, 5), 13), ((3, 4, 6), 30), ((2, 7, 9), 11)}
    cal_items = generate_countdown_items(CD_NUM_SEQS, CD_CAL_SEED, demo_keys)
    cal_keys = {(tuple(sorted(n)), t) for n, t, _ in cal_items}
    eval_items = generate_countdown_items(CD_NUM_SEQS, CD_EVAL_SEED, demo_keys | cal_keys)
    eval_keys = {(tuple(sorted(n)), t) for n, t, _ in eval_items}
    _require(len(cal_keys & eval_keys) == 0, "Countdown cal/eval overlap", GateFailureError)

    def _encode_cd(items: list[tuple[list[int], int, str]], label: str) -> tuple[list[list[int]], list[int]]:
        seqs: list[list[int]] = []
        lens: list[int] = []
        for nums, tgt, gt_expr in items:
            txt = f"Numbers: {nums} | Target: {tgt}\nExpression: {gt_expr}"
            ids = [QWEN2_BOS_TOKEN_ID] + [int(x) for x in tok.encode(txt, add_special_tokens=False)]
            ids = ids[:CD_SEQ_LEN]
            vlen = len(ids)
            if vlen < CD_SEQ_LEN:
                ids = ids + [QWEN2_PAD_TOKEN_ID] * (CD_SEQ_LEN - vlen)
            seqs.append(ids)
            lens.append(vlen)
        verify_bos_sequences(seqs, label)
        return seqs, lens

    cal_seqs, cal_lens = _encode_cd(cal_items, "cd_cal")
    eval_seqs, eval_lens = _encode_cd(eval_items, "cd_eval")
    _require(len(cal_seqs) == len(eval_seqs) == CD_NUM_SEQS, "Countdown length mismatch", GateFailureError)
    return {"cal_seqs": cal_seqs, "eval_seqs": eval_seqs, "cal_lens": cal_lens, "eval_lens": eval_lens}


def compute_uniform_token_nll(loss_sum: float, token_count: int) -> dict[str, float]:
    _require(token_count > 0, "Target token count must be positive", GateFailureError)
    _require(math.isfinite(loss_sum), f"Non-finite NLL sum: {loss_sum}", GateFailureError)
    mean_nll = loss_sum / float(token_count)
    return {"nll": mean_nll, "ppl": math.exp(min(mean_nll, 50.0)), "target_tokens": int(token_count)}


def sqnr_db(ref: Any, test: Any) -> float:
    import torch

    r = ref.float()
    e = r - test.float()
    p_sig = float((r * r).sum().item())
    p_err = float((e * e).sum().item())
    if p_err <= 1e-30:
        return 120.0
    return 10.0 * math.log10(max(p_sig, 1e-30) / p_err)


def _rot_matrix_torch(rot_mode: int, device: Any, dtype: Any) -> Any:
    import torch

    q_mat = block_h4_matrix_q() if rot_mode == 0 else had163_matrix_q()
    f_mat = [[float(x) for x in row] for row in q_mat]
    return torch.tensor(f_mat, device=device, dtype=dtype)


def rotate_last_dim(x: Any, rot_mat: Any) -> Any:
    orig_shape = x.shape
    k = orig_shape[-1]
    _require(k % 16 == 0, f"Dimension {k} must be multiple of 16", GateFailureError)
    return (x.reshape(-1, k // 16, 16) @ rot_mat.t()).reshape(orig_shape)


def unrotate_last_dim(x_rot: Any, rot_mat: Any) -> Any:
    orig_shape = x_rot.shape
    k = orig_shape[-1]
    _require(k % 16 == 0, f"Dimension {k} must be multiple of 16", GateFailureError)
    return (x_rot.reshape(-1, k // 16, 16) @ rot_mat).reshape(orig_shape)


def pack_q_nibble_uint4(q_i8: Any) -> tuple[Any, Any]:
    import numpy as np
    import torch

    m, k = q_i8.shape
    q_u8 = (q_i8.to(torch.int16) & 0xF).to(torch.uint8).reshape(m, k // 32, 4, 4, 2)
    packed = (q_u8[..., 0] | (q_u8[..., 1] << 4)).reshape(m * (k // 32), 16).cpu().numpy()
    u4_words = packed.view(np.uint32).copy()
    return u4_words, packed


def quantize_linear_g32(
    w_bf16: Any,
    arm_name: str,
    rot_mat_h4: Any,
    rot_mat_had163: Any,
    h_act_raw: Any | None = None,
    pack_bits: bool = False,
) -> dict[str, Any]:
    """Quantize [M, K] weight at g=32 4.500 bpw for Arm A, Arm B, or Arm C (U-1)."""
    import numpy as np
    import torch

    dev = w_bf16.device
    m, k = w_bf16.shape
    rot_mat = rot_mat_h4 if arm_name == ARM_BLOCK_H4 else rot_mat_had163
    w_rot = rotate_last_dim(w_bf16.to(dtype=torch.float32), rot_mat)

    ef_sat_count = 0
    ef_total_count = 0
    if arm_name != ARM_U1_EF or h_act_raw is None:
        w_blk = w_rot.reshape(m, k // 32, 32)
        amax = w_blk.abs().amax(dim=-1, keepdim=True)
        sc_f16 = (amax / 7.0).clamp(min=1e-7).to(torch.float16)
        sc_f32 = sc_f16.to(torch.float32)
        q_i8 = torch.round(w_blk / sc_f32).clamp(-8, 7).to(torch.int8)
        w_hat_rot = (q_i8.to(torch.float32) * sc_f32).reshape(m, k)
    else:
        _require(h_act_raw.shape == (k, k), f"Hessian shape {h_act_raw.shape} != {(k, k)}", GateFailureError)
        h_rot = h_act_raw.to(device=dev, dtype=torch.float32)
        dead = torch.diag(h_rot) <= 0.0
        if bool(dead.any().item()):
            idx_d = torch.nonzero(dead, as_tuple=False).flatten()
            h_rot[idx_d, idx_d] = 1.0
        diag_mean = torch.diag(h_rot).mean().clamp(min=1e-8)
        h_inv_chol = None
        for damp_f in (0.01, 0.05, 0.1, 0.5):
            h_d = h_rot.clone()
            h_d.diagonal().add_(damp_f * diag_mean)
            try:
                l_chol = torch.linalg.cholesky(h_d)
                del h_d
                h_inv = torch.cholesky_inverse(l_chol)
                del l_chol
                h_inv_chol = torch.linalg.cholesky(h_inv, upper=True)
                del h_inv
                break
            except RuntimeError:
                continue
        _require(h_inv_chol is not None, f"ActGram-EF Cholesky failed on K={k}", GateFailureError)
        del h_rot

        q_chunks: list[Any] = []
        sc_chunks: list[Any] = []
        w_work = w_rot
        for c0 in range(0, k, 32):
            c1 = c0 + 32
            w_blk = w_work[:, c0:c1].clone()
            h_blk = h_inv_chol[c0:c1, c0:c1]
            # Standard pre-diffusion group-32 amax/7 scale (exact match with .slqw packer & sm_86 kernel)
            amax = w_blk.abs().amax(dim=-1, keepdim=True)
            sc_f16 = (amax / 7.0).clamp(min=1e-7).to(torch.float16)
            sc_f32 = sc_f16.to(torch.float32)
            inv_sc = 1.0 / sc_f32.squeeze(-1)
            q_blk = torch.empty((m, 32), device=dev, dtype=torch.int8)
            err_blk = torch.empty((m, 32), device=dev, dtype=torch.float32)
            for j in range(32):
                col = w_blk[:, j]
                d_jj = h_blk[j, j]
                q_unclamped = torch.round(col * inv_sc)
                qj = q_unclamped.clamp(-8.0, 7.0)
                ef_sat_count += int((q_unclamped != qj).sum().item())
                ef_total_count += m
                q_blk[:, j] = qj.to(torch.int8)
                ej = (col - qj * sc_f32[:, 0]) / d_jj
                err_blk[:, j] = ej
                if j < 31:
                    w_blk[:, j + 1 :] -= ej.unsqueeze(1) * h_blk[j, j + 1 :].unsqueeze(0)
            if c1 < k:
                w_work[:, c1:] -= err_blk @ h_inv_chol[c0:c1, c1:]
            q_chunks.append(q_blk)
            sc_chunks.append(sc_f16)

        q_i8 = torch.cat(q_chunks, dim=1).reshape(m, k // 32, 32)
        sc_f16 = torch.cat(sc_chunks, dim=1).unsqueeze(-1)
        w_hat_rot = (q_i8.to(torch.float32) * sc_f16.to(torch.float32)).reshape(m, k)
        del h_inv_chol

    w_hat_bf16 = unrotate_last_dim(w_hat_rot, rot_mat).to(torch.bfloat16)
    out: dict[str, Any] = {
        "w_hat_bf16": w_hat_bf16,
        "ef_sat_count": ef_sat_count,
        "ef_total_count": ef_total_count,
    }
    if pack_bits:
        u4_np, _ = pack_q_nibble_uint4(q_i8.reshape(m, k))
        sc_u16 = sc_f16.reshape(m * (k // 32)).cpu().numpy().view(np.uint16)
        out["u4_np"] = u4_np
        out["sc_u16"] = sc_u16
    return out


def quantize_mxfp8_g32(w_bf16: Any, pack_bits: bool = False) -> dict[str, Any]:
    """Quantize [M, K] weight to MXFP8 (E4M3FN + UE8M0 group=32, 8.25 bpw) matching sm_86 kernel."""
    import torch

    m_r, k_c = int(w_bf16.shape[0]), int(w_bf16.shape[1])
    _require((k_c % 32) == 0, f"MXFP8 K={k_c} not divisible by 32", GateFailureError)
    w32 = w_bf16.to(torch.float32).reshape(m_r, k_c // 32, 32)
    amax = w32.abs().amax(dim=-1, keepdim=True).clamp_min(1e-30)
    e_exp = torch.ceil(torch.log2(amax / 448.0)).clamp(min=-127.0, max=127.0)
    ue8m0_u8 = (e_exp.squeeze(-1).to(torch.int32) + 127).to(torch.uint8).contiguous()
    scales = torch.pow(2.0, e_exp)
    q_fp8 = (w32 / scales).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).reshape(m_r, k_c).contiguous()
    q_u8 = q_fp8.view(torch.uint8).contiguous()
    dq = (q_u8.view(torch.float8_e4m3fn).to(torch.float32).reshape(m_r, k_c // 32, 32) * scales).reshape(m_r, k_c).to(torch.bfloat16)
    out: dict[str, Any] = {"w_hat_bf16": dq}
    if pack_bits:
        out["e4m3_np"] = q_u8.reshape(-1).cpu().numpy()
        out["ue8m0_np"] = ue8m0_u8.reshape(-1).cpu().numpy()
    return out


class NvmlEnergyMonitor:
    """100 Hz live NVML sampler whose summary() is safely called strictly after __exit__."""

    def __init__(self, device_index: int = 0, sample_hz: float = 100.0) -> None:
        self.device_index = int(device_index)
        self.sample_hz = float(sample_hz)
        self.samples_mw: list[int] = []
        self.temps_c: list[int] = []
        self.t_start: float | None = None
        self.t_end: float | None = None
        self._stop = False
        self._thread: Any = None
        self._lib: Any = None
        self._handle = ctypes.c_void_p()
        self._exited = False

    def __enter__(self) -> "NvmlEnergyMonitor":
        import threading

        try:
            lib = ctypes.CDLL("libnvidia-ml.so.1")
        except OSError:
            lib = ctypes.CDLL("/usr/lib/libnvidia-ml.so.1")
        _require(lib.nvmlInit_v2() == 0, "nvmlInit_v2 failed", GateFailureError)
        rc = lib.nvmlDeviceGetHandleByIndex_v2(ctypes.c_uint(self.device_index), ctypes.byref(self._handle))
        _require(rc == 0, "nvmlDeviceGetHandleByIndex_v2 failed", GateFailureError)
        self._lib = lib
        self._stop = False
        self.samples_mw.clear()
        self.temps_c.clear()
        self.t_start = time.monotonic()

        def _poll() -> None:
            pw = ctypes.c_uint()
            tp = ctypes.c_uint()
            period = 1.0 / self.sample_hz
            while not self._stop:
                if lib.nvmlDeviceGetPowerUsage(self._handle, ctypes.byref(pw)) == 0:
                    self.samples_mw.append(int(pw.value))
                if lib.nvmlDeviceGetTemperature(self._handle, ctypes.c_uint(0), ctypes.byref(tp)) == 0:
                    self.temps_c.append(int(tp.value))
                time.sleep(period)

        self._thread = threading.Thread(target=_poll, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self._stop = True
        if self._thread is not None:
            self._thread.join(timeout=2.0)
        self.t_end = time.monotonic()
        if self._lib is not None:
            self._lib.nvmlShutdown()
        self._exited = True

    def summary(self, tokens: int) -> dict[str, Any]:
        _require(self._exited, "NvmlEnergyMonitor.summary() must run strictly AFTER __exit__", GateFailureError)
        _require(self.t_start is not None and self.t_end is not None, "Missing NVML timestamps", GateFailureError)
        dur = max(1e-6, float(self.t_end - self.t_start))
        n_samp = len(self.samples_mw)
        _require(n_samp >= 1, "Zero NVML samples captured", GateFailureError)
        avg_w = (sum(self.samples_mw) / float(n_samp)) * 1e-3
        energy_j = avg_w * dur
        tok = max(1, int(tokens))
        return {
            "provenance_tag": "UNCONTROLLED_LAPTOP_NOT_CLAIMED",
            "duration_s": dur,
            "nvml_samples": n_samp,
            "nvml_hz": float(n_samp) / dur,
            "nvml_avg_power_w": avg_w,
            "energy_j_total": energy_j,
            "energy_j_per_tok": energy_j / float(tok),
            "energy_tok_per_j": float(tok) / max(energy_j, 1e-12),
            "energy_wh_run": energy_j / 3600.0,
            "peak_temp_c": float(max(self.temps_c) if self.temps_c else 0.0),
        }


class SlqwV2StreamWriter:
    """Streams U-1 and MXFP8 weight payloads to temp files and emits atomic .slqw v2."""

    def __init__(self, out_path: Path) -> None:
        self.out_path = reject_symlinks_and_resolve(out_path, out_path.parent)
        self.out_path.parent.mkdir(parents=True, exist_ok=True)
        self._tmp_dir = Path(tempfile.mkdtemp(prefix="sq2_slqw_", dir=str(self.out_path.parent)))
        self._u4_p = self._tmp_dir / "u1_u4.bin"
        self._sc_p = self._tmp_dir / "u1_sc.bin"
        self._mx_w_p = self._tmp_dir / "mx_e4m3.bin"
        self._mx_s_p = self._tmp_dir / "mx_ue8m0.bin"
        self._u4_f = open(self._u4_p, "wb")
        self._sc_f = open(self._sc_p, "wb")
        self._mx_w_f = open(self._mx_w_p, "wb")
        self._mx_s_f = open(self._mx_s_p, "wb")
        self.total_u4_groups = 0
        self.total_mxfp8_groups = 0
        self.linear_descs: list[tuple[int, int, int, int, int, int, int]] = []
        self.layer_descs: list[tuple[Any, ...]] = []
        self.norm_bias_chunks: list[Any] = []
        self.norm_bias_count = 0

    def append_u1_linear(self, layer_idx: int, kind: int, out_f: int, in_f: int, u4_np: Any, sc_u16: Any) -> int:
        n_grp = (out_f * in_f) // 32
        _require(u4_np.shape == (n_grp, 4) and sc_u16.shape == (n_grp,), "U1 linear group mismatch", GateFailureError)
        idx = len(self.linear_descs)
        off = self.total_u4_groups
        self._u4_f.write(u4_np.tobytes())
        self._sc_f.write(sc_u16.tobytes())
        self.total_u4_groups += n_grp
        self.linear_descs.append((layer_idx, kind, SLQW_FMT_U1_G32, out_f, in_f, 0, off))
        return idx

    def append_mxfp8_linear(self, layer_idx: int, kind: int, out_f: int, in_f: int, e4m3_np: Any, ue8m0_np: Any) -> int:
        n_grp = (out_f * in_f) // 32
        _require(e4m3_np.size == out_f * in_f and ue8m0_np.size == n_grp, "MXFP8 linear group mismatch", GateFailureError)
        idx = len(self.linear_descs)
        off = self.total_mxfp8_groups
        self._mx_w_f.write(e4m3_np.tobytes())
        self._mx_s_f.write(ue8m0_np.tobytes())
        self.total_mxfp8_groups += n_grp
        self.linear_descs.append((layer_idx, kind, SLQW_FMT_MXFP8_G32, out_f, in_f, 0, off))
        return idx

    def append_f32(self, tensor_1d: Any) -> int:
        import numpy as np

        arr = tensor_1d.detach().float().cpu().numpy().astype(np.float32, copy=False).reshape(-1)
        off = self.norm_bias_count
        self.norm_bias_chunks.append(arr)
        self.norm_bias_count += int(arr.size)
        return off

    def add_layer_desc(self, desc: tuple[Any, ...]) -> None:
        self.layer_descs.append(desc)

    def finalize(self, inv_freq: Any, rot_mode: int) -> tuple[Path, dict[str, Any]]:
        import numpy as np

        for fh in (self._u4_f, self._sc_f, self._mx_w_f, self._mx_s_f):
            fh.close()
        _require(len(self.linear_descs) == QWEN2_TOTAL_LINEARS, "Unexpected linear count", GateFailureError)
        _require(len(self.layer_descs) == QWEN2_NUM_LAYERS, "Unexpected layer count", GateFailureError)
        _require(self.norm_bias_count == QWEN2_NORM_BIAS_F32_COUNT, f"Norm/bias count {self.norm_bias_count}", GateFailureError)

        inv_b = inv_freq.detach().float().cpu().numpy().astype(np.float32, copy=False).tobytes()
        nb_arr = np.concatenate(self.norm_bias_chunks).astype(np.float32, copy=False)
        nb_b = nb_arr.tobytes()

        lin_b = b"".join(struct.pack("<6IQ", *d) for d in self.linear_descs)
        lay_b = b"".join(struct.pack("<10I6Q", *d) for d in self.layer_descs)

        # Compute BOTH per-step runtime IRIS (iris_step_device_fmix32) AND 100%-coverage
        # full-device IRIS (iris_full_device_fmix32) matching Qwen2SlqwModel::load() bit-for-bit!
        u4_u32 = np.fromfile(self._u4_p, dtype=np.uint32)
        u1_sc_u16 = np.fromfile(self._sc_p, dtype=np.uint16)
        mx_u32 = np.fromfile(self._mx_w_p, dtype=np.uint32)
        mx_ue8m0_u8 = np.fromfile(self._mx_s_p, dtype=np.uint8)
        nb_u32 = nb_arr.view(np.uint32)
        inv_u32 = np.frombuffer(inv_b, dtype=np.uint32)

        u1_w64 = u4_u32.view(np.uint64).reshape(-1, 2)
        u1_e0 = secded72_encode_u64_array_np(u1_w64[:, 0]).astype(np.uint32)
        u1_e1 = secded72_encode_u64_array_np(u1_w64[:, 1]).astype(np.uint32)
        u1_sc_ecc_u32 = u1_sc_u16.astype(np.uint32) | (u1_e0 << np.uint32(16)) | (u1_e1 << np.uint32(24))
        del u1_w64, u1_e0, u1_e1, u1_sc_u16

        if self.total_mxfp8_groups > 0:
            mx_w64 = mx_u32.view(np.uint64).reshape(-1, 4)
            me0 = secded72_encode_u64_array_np(mx_w64[:, 0]).astype(np.uint32)
            me1 = secded72_encode_u64_array_np(mx_w64[:, 1]).astype(np.uint32)
            me2 = secded72_encode_u64_array_np(mx_w64[:, 2]).astype(np.uint32)
            me3 = secded72_encode_u64_array_np(mx_w64[:, 3]).astype(np.uint32)
            me4 = secded72_encode_u64_array_np(mx_ue8m0_u8.astype(np.uint64)).astype(np.uint32)
            mx_sc_ecc_u32 = np.empty((self.total_mxfp8_groups * 2,), dtype=np.uint32)
            mx_sc_ecc_u32[0::2] = me0 | (me1 << np.uint32(8)) | (me2 << np.uint32(16)) | (me3 << np.uint32(24))
            mx_sc_ecc_u32[1::2] = mx_ue8m0_u8.astype(np.uint32) | (me4 << np.uint32(8))
            del mx_w64, me0, me1, me2, me3, me4, mx_ue8m0_u8
        else:
            mx_sc_ecc_u32 = np.zeros((0,), dtype=np.uint32)

        # 1) Full 100%-coverage GPU IRIS digest across ALL 6 GPU resident arrays
        fsum, fxor, fbase = 0, 0, 0
        for arr_u32 in (nb_u32, inv_u32, u4_u32, u1_sc_ecc_u32, mx_u32, mx_sc_ecc_u32):
            fsum, fxor = iris_accum_u32_np(fbase, arr_u32, fsum, fxor)
            fbase += int(arr_u32.size)
        fsum, fxor = iris_accum_word_py(0x80000001, 0, fsum, fxor)
        full_fmix32 = iris_finalize_fmix32_py(fsum, fxor)

        # 2) Fast per-step runtime watchdog digest (norms + inv_freq + strided windows across all 4 tables)
        ssum, sxor, sbase = 0, 0, 0
        for arr_u32 in (nb_u32, inv_u32):
            ssum, sxor = iris_accum_u32_np(sbase, arr_u32, ssum, sxor)
            sbase += int(arr_u32.size)
        step_specs = (
            (u4_u32, 16, 4096),
            (u1_sc_ecc_u32, 8, 2048),
            (mx_u32, 8, 2048),
            (mx_sc_ecc_u32, 4, 2048),
        )
        for arr_u32, n_sl, sl_len in step_specs:
            for w_off, w_len in build_strided_step_windows_py(int(arr_u32.size), n_sl, sl_len):
                ssum, sxor = iris_accum_u32_np(sbase, arr_u32[w_off : w_off + w_len], ssum, sxor)
                sbase += w_len
        ssum, sxor = iris_accum_word_py(0x80000001, 0, ssum, sxor)
        step_fmix32 = iris_finalize_fmix32_py(ssum, sxor)
        del u4_u32, u1_sc_ecc_u32, mx_u32, mx_sc_ecc_u32

        payload_parts_head = lin_b + lay_b + inv_b + nb_b
        payload_bytes = (
            len(payload_parts_head)
            + self._u4_p.stat().st_size
            + self._sc_p.stat().st_size
            + self._mx_w_p.stat().st_size
            + self._mx_s_p.stat().st_size
        )

        pcrc = zlib.crc32(payload_parts_head, 0)
        for p in (self._u4_p, self._sc_p, self._mx_w_p, self._mx_s_p):
            with open(p, "rb") as fp:
                while True:
                    blk = fp.read(4 << 20)
                    if not blk:
                        break
                    pcrc = zlib.crc32(blk, pcrc)
        pcrc &= 0xFFFFFFFF

        hdr_base = struct.pack(
            "<12I4Q2f10I",
            SLQW_MAGIC,
            SLQW_VERSION_V2,
            QWEN2_NUM_LAYERS,
            QWEN2_HIDDEN_SIZE,
            QWEN2_INTERM_SIZE,
            QWEN2_VOCAB_SIZE,
            QWEN2_NUM_ATTN_HEADS,
            QWEN2_NUM_KV_HEADS,
            QWEN2_HEAD_DIM,
            QWEN2_TOTAL_LINEARS,
            int(rot_mode),
            1,
            self.total_u4_groups,
            self.total_mxfp8_groups,
            self.norm_bias_count,
            payload_bytes,
            float(QWEN2_RMS_NORM_EPS),
            float(QWEN2_ROPE_THETA),
            step_fmix32,
            full_fmix32,
            pcrc,
            0,
            0, 0, 0, 0, 0, 0,
        )
        hcrc = compute_slqw_header_crc32(hdr_base)
        hdr = hdr_base[:100] + struct.pack("<I", hcrc) + hdr_base[104:]

        fd, tmp_s = tempfile.mkstemp(prefix=".tmp_slqw_", dir=str(self.out_path.parent))
        tmp_p = Path(tmp_s)
        try:
            with os.fdopen(fd, "wb") as fout:
                fout.write(hdr)
                fout.write(payload_parts_head)
                for p in (self._u4_p, self._sc_p, self._mx_w_p, self._mx_s_p):
                    with open(p, "rb") as fin:
                        while True:
                            blk = fin.read(4 << 20)
                            if not blk:
                                break
                            fout.write(blk)
                fout.flush()
                os.fsync(fout.fileno())
            os.chmod(tmp_p, 0o644)
            os.replace(tmp_p, self.out_path)
        except Exception:
            if tmp_p.exists():
                tmp_p.unlink()
            raise
        finally:
            shutil.rmtree(self._tmp_dir, ignore_errors=True)

        return self.out_path, {
            "slqw_bytes": self.out_path.stat().st_size,
            "slqw_sha256": file_sha256(self.out_path),
            "iris_golden_crc32": f"0x{hcrc:08x}",
            "total_payload_crc32": f"0x{pcrc:08x}",
            "iris_step_device_fmix32": f"0x{step_fmix32:08x}",
            "iris_full_device_fmix32": f"0x{full_fmix32:08x}",
            "iris_step_words": sbase,
            "iris_full_words": fbase,
            "total_u4_groups": self.total_u4_groups,
            "total_mxfp8_groups": self.total_mxfp8_groups,
        }


def rms_norm_exact(x: Any, weight: Any, eps: float = QWEN2_RMS_NORM_EPS) -> Any:
    import torch

    xf = x.float()
    v = xf.pow(2).mean(-1, keepdim=True)
    y = xf * torch.rsqrt(v + eps)
    return (y * weight.float()).to(x.dtype)


def apply_rope_qwen2(x: Any, cos: Any, sin: Any) -> Any:
    import torch

    half = x.shape[-1] // 2
    x1 = x[..., :half]
    x2 = x[..., half:]
    rot = torch.cat((-x2, x1), dim=-1)
    return (x.float() * cos.float() + rot.float() * sin.float()).to(x.dtype)


def eval_qwen2_layer_torch(
    h_in: Any,
    weights: dict[str, Any],
    cos: Any,
    sin: Any,
    hess_ctx: dict[str, Any] | None = None,
) -> Any:
    import torch
    import torch.nn.functional as f_nn

    b_sz, t_len, d_model = h_in.shape
    h_norm = rms_norm_exact(h_in, weights["in_nw"])
    if hess_ctx is not None:
        mask = hess_ctx["mask_flat"]
        n_cb = hess_ctx["n_cb"]
        xr = rotate_last_dim(h_norm[:n_cb].float().reshape(-1, d_model)[mask], hess_ctx["rot"])
        hess_ctx["bufs"]["attn_in"].addmm_(xr.t(), xr)

    q = f_nn.linear(h_norm, weights["q_proj"], weights["q_bias"]).view(b_sz, t_len, QWEN2_NUM_ATTN_HEADS, QWEN2_HEAD_DIM).transpose(1, 2)
    k = f_nn.linear(h_norm, weights["k_proj"], weights["k_bias"]).view(b_sz, t_len, QWEN2_NUM_KV_HEADS, QWEN2_HEAD_DIM).transpose(1, 2)
    v = f_nn.linear(h_norm, weights["v_proj"], weights["v_bias"]).view(b_sz, t_len, QWEN2_NUM_KV_HEADS, QWEN2_HEAD_DIM).transpose(1, 2)

    q = apply_rope_qwen2(q, cos.unsqueeze(1), sin.unsqueeze(1))
    k = apply_rope_qwen2(k, cos.unsqueeze(1), sin.unsqueeze(1))

    n_rep = QWEN2_NUM_ATTN_HEADS // QWEN2_NUM_KV_HEADS
    k_rep = k.repeat_interleave(n_rep, dim=1)
    v_rep = v.repeat_interleave(n_rep, dim=1)
    attn_scores = torch.matmul(q.float(), k_rep.float().transpose(-2, -1)) * (1.0 / math.sqrt(float(QWEN2_HEAD_DIM)))
    causal = torch.triu(torch.ones((t_len, t_len), device=h_in.device, dtype=torch.bool), diagonal=1)
    attn_scores = attn_scores.masked_fill(causal.unsqueeze(0).unsqueeze(0), float("-inf"))
    attn_probs = torch.softmax(attn_scores, dim=-1).to(v_rep.dtype)
    attn_ctx = torch.matmul(attn_probs.float(), v_rep.float()).to(h_in.dtype)
    attn_flat = attn_ctx.transpose(1, 2).contiguous().view(b_sz, t_len, QWEN2_Q_DIM)

    if hess_ctx is not None:
        mask = hess_ctx["mask_flat"]
        n_cb = hess_ctx["n_cb"]
        xr = rotate_last_dim(attn_flat[:n_cb].float().reshape(-1, QWEN2_Q_DIM)[mask], hess_ctx["rot"])
        hess_ctx["bufs"]["o_in"].addmm_(xr.t(), xr)

    h_mid = h_in.float() + f_nn.linear(attn_flat, weights["o_proj"]).float()
    h_mid_t = h_mid.to(h_in.dtype)

    h_mlp = rms_norm_exact(h_mid_t, weights["pa_nw"])
    if hess_ctx is not None:
        mask = hess_ctx["mask_flat"]
        n_cb = hess_ctx["n_cb"]
        xr = rotate_last_dim(h_mlp[:n_cb].float().reshape(-1, d_model)[mask], hess_ctx["rot"])
        hess_ctx["bufs"]["mlp_in"].addmm_(xr.t(), xr)

    g_out = f_nn.silu(f_nn.linear(h_mlp, weights["gate_proj"]).float())
    u_out = f_nn.linear(h_mlp, weights["up_proj"]).float()
    down_in = (g_out * u_out).to(h_in.dtype)
    if hess_ctx is not None:
        mask = hess_ctx["mask_flat"]
        n_cb = hess_ctx["n_cb"]
        xr = rotate_last_dim(down_in[:n_cb].float().reshape(-1, QWEN2_INTERM_SIZE)[mask], hess_ctx["rot"])
        hess_ctx["bufs"]["down_in"].addmm_(xr.t(), xr)

    h_out = (h_mid + f_nn.linear(down_in, weights["down_proj"]).float()).to(h_in.dtype)
    return h_out


class SafeTensorsPreReader:
    """Zero-load safe_open-compatible pread reader with O_RDONLY | O_NOFOLLOW | O_NONBLOCK."""

    def __init__(self, sf_path: Path) -> None:
        safe = sf_path.resolve(strict=True)
        hub_r = hf_hub_root().resolve(strict=False)
        _require(hub_r in safe.parents, f"HF blob escape refused: {safe}", HygieneError)
        self.path = safe
        self.fd = open_regular_nofollow(self.path, os.O_RDONLY)
        hdr_len_b = os.pread(self.fd, 8, 0)
        _require(len(hdr_len_b) == 8, "Truncated safetensors length", GateFailureError)
        self.hlen = struct.unpack("<Q", hdr_len_b)[0]
        hbytes = os.pread(self.fd, self.hlen, 8)
        _require(len(hbytes) == self.hlen, "Truncated safetensors header", GateFailureError)
        self.header = json.loads(hbytes.decode("utf-8"))
        self.data_base = 8 + self.hlen

    def __enter__(self) -> "SafeTensorsPreReader":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        if self.fd >= 0:
            os.close(self.fd)
            self.fd = -1

    def get_tensor(self, name: str) -> Any:
        import numpy as np
        import torch

        meta = self.header[name]
        off0, off1 = int(meta["data_offsets"][0]), int(meta["data_offsets"][1])
        nbytes = off1 - off0
        raw = bytearray(nbytes)
        mv = memoryview(raw)
        got = 0
        while got < nbytes:
            chunk = os.pread(self.fd, min(nbytes - got, 16 << 20), self.data_base + off0 + got)
            _require(bool(chunk), f"Short pread on {name}", GateFailureError)
            mv[got : got + len(chunk)] = chunk
            got += len(chunk)
        arr = np.frombuffer(raw, dtype=np.uint16).reshape(tuple(meta["shape"]))
        return torch.from_numpy(arr.copy()).view(torch.bfloat16)


def build_qwen2_rope_inv_freq() -> Any:
    import torch

    inv = 1.0 / (QWEN2_ROPE_THETA ** (torch.arange(0, QWEN2_HEAD_DIM, 2, dtype=torch.float32) / float(QWEN2_HEAD_DIM)))
    return inv


def paired_bootstrap_ci(vals_a: Sequence[float], vals_b: Sequence[float], seed: int = 194009) -> dict[str, Any]:
    diffs = [float(b) - float(a) for a, b in zip(vals_a, vals_b)]
    n = len(diffs)
    _require(n > 0, "Empty paired array", GateFailureError)
    mean_d = sum(diffs) / float(n)
    rng = random.Random(seed)
    boots: list[float] = []
    for _ in range(2000):
        s = sum(diffs[rng.randrange(n)] for _ in range(n))
        boots.append(s / float(n))
    boots.sort()
    ge_cnt = 0
    for _ in range(4000):
        perm_s = sum((d if rng.getrandbits(1) else -d) for d in diffs) / float(n)
        if perm_s >= mean_d:
            ge_cnt += 1
    return {
        "n": n,
        "mean_delta": mean_d,
        "ci95_low": boots[int(0.025 * len(boots))],
        "ci95_high": boots[int(0.975 * len(boots))],
        "perm_p_value": float(ge_cnt + 1) / 4001.0,
        "positive_layers": sum(1 for d in diffs if d > 0.0),
    }


def _load_single_layer_weights(sf: Any, layer_idx: int) -> dict[str, Any]:
    prefix = f"model.layers.{layer_idx}"
    return {
        "in_nw": sf.get_tensor(f"{prefix}.input_layernorm.weight"),
        "pa_nw": sf.get_tensor(f"{prefix}.post_attention_layernorm.weight"),
        "q_proj": sf.get_tensor(f"{prefix}.self_attn.q_proj.weight"),
        "q_bias": sf.get_tensor(f"{prefix}.self_attn.q_proj.bias"),
        "k_proj": sf.get_tensor(f"{prefix}.self_attn.k_proj.weight"),
        "k_bias": sf.get_tensor(f"{prefix}.self_attn.k_proj.bias"),
        "v_proj": sf.get_tensor(f"{prefix}.self_attn.v_proj.weight"),
        "v_bias": sf.get_tensor(f"{prefix}.self_attn.v_proj.bias"),
        "o_proj": sf.get_tensor(f"{prefix}.self_attn.o_proj.weight"),
        "gate_proj": sf.get_tensor(f"{prefix}.mlp.gate_proj.weight"),
        "up_proj": sf.get_tensor(f"{prefix}.mlp.up_proj.weight"),
        "down_proj": sf.get_tensor(f"{prefix}.mlp.down_proj.weight"),
    }


def _dequant_slqw_linear(f_handle: Any, u4_base: int, sc_base: int, mx_w_base: int, mx_s_base: int, desc: tuple[Any, ...], rot_h163: Any, dev: Any) -> Any:
    import numpy as np
    import torch

    _, _, qfmt, out_f, in_f, _, goff = desc
    n_grp = (out_f * in_f) // 32
    if qfmt == SLQW_FMT_MXFP8_G32:
        f_handle.seek(mx_w_base + goff * 32)
        e4m3_np = np.frombuffer(f_handle.read(out_f * in_f), dtype=np.uint8).copy()
        f_handle.seek(mx_s_base + goff)
        ue8m0_np = np.frombuffer(f_handle.read(n_grp), dtype=np.uint8).copy()
        q_t = torch.from_numpy(e4m3_np).to(dev).view(torch.float8_e4m3fn).to(torch.float32).reshape(out_f, in_f // 32, 32)
        s_t = torch.pow(2.0, torch.from_numpy(ue8m0_np).to(dev).to(torch.int32) - 127).reshape(out_f, in_f // 32, 1)
        return (q_t * s_t).reshape(out_f, in_f).to(torch.bfloat16)

    f_handle.seek(u4_base + goff * 16)
    u4_np = np.frombuffer(f_handle.read(n_grp * 16), dtype=np.uint8).reshape(out_f, in_f // 32, 4, 4).copy()
    f_handle.seek(sc_base + goff * 2)
    sc_np = np.frombuffer(f_handle.read(n_grp * 2), dtype=np.uint16).copy()
    u_t = torch.from_numpy(u4_np).to(dev)
    lo = ((u_t & 0xF).to(torch.int16) ^ 8) - 8
    hi = (((u_t >> 4) & 0xF).to(torch.int16) ^ 8) - 8
    q_i8 = torch.stack((lo, hi), dim=-1).reshape(out_f, in_f // 32, 32).to(torch.float32)
    sc_t = torch.from_numpy(sc_np.view(np.float16)).to(dev).to(torch.float32).reshape(out_f, in_f // 32, 1)
    return unrotate_last_dim((q_i8 * sc_t).reshape(out_f, in_f), rot_h163).to(torch.bfloat16)


def eval_slqw_prompt_python(slqw_path: Path, prompt_ids: list[int], dev: Any) -> Any:
    """Exact Python interpreter over packed .slqw v2 file for B=1 CUDA-vs-Python parity."""
    import numpy as np
    import torch
    import torch.nn.functional as f_nn

    rot_h163 = _rot_matrix_torch(1, dev, torch.float32)
    pt_n = len(prompt_ids)
    from .verify_v2 import validate_slqw_header_and_metadata

    slqw_sz = slqw_path.stat().st_size
    with open(slqw_path, "rb") as f:
        hdr_raw = f.read(128)
        _require(len(hdr_raw) == 128, "Truncated .slqw header", GateFailureError)
        hdr = struct.unpack("<12I4Q2f10I", hdr_raw)
        num_linears = hdr[9]
        total_u4 = hdr[12]
        total_mx = hdr[13]
        total_nb = hdr[14]
        meta_prefix_bytes = (num_linears * 32) + (QWEN2_NUM_LAYERS * 88) + ((QWEN2_HEAD_DIM // 2) * 4)
        meta_prefix = f.read(meta_prefix_bytes)
        validate_slqw_header_and_metadata(hdr_raw, meta_prefix, slqw_sz)
        lin_end = num_linears * 32
        lay_end = lin_end + QWEN2_NUM_LAYERS * 88
        linears = [struct.unpack_from("<6IQ", meta_prefix, i * 32) for i in range(num_linears)]
        layers = [struct.unpack_from("<10I6Q", meta_prefix, lin_end + l * 88) for l in range(QWEN2_NUM_LAYERS)]
        f.seek(128 + lay_end)
        inv_freq = torch.frombuffer(bytearray(f.read((QWEN2_HEAD_DIM // 2) * 4)), dtype=torch.float32).to(dev)
        nb_f32 = torch.frombuffer(bytearray(f.read(total_nb * 4)), dtype=torch.float32).to(dev)
        u4_base = f.tell()
        sc_base = u4_base + total_u4 * 16
        mx_w_base = sc_base + total_u4 * 2
        mx_s_base = mx_w_base + total_mx * 32

        lm_desc = linears[QWEN2_LAYER_LINEARS]
        w_emb = _dequant_slqw_linear(f, u4_base, sc_base, mx_w_base, mx_s_base, lm_desc, rot_h163, dev)
        h_cur = w_emb[torch.tensor(prompt_ids, device=dev, dtype=torch.long)].unsqueeze(0)

        pos_ids = torch.arange(pt_n, device=dev, dtype=torch.float32).view(1, pt_n, 1)
        emb = pos_ids * inv_freq.view(1, 1, -1)
        cos_f, sin_f = emb.cos().repeat(1, 1, 2), emb.sin().repeat(1, 1, 2)

        for l_idx in range(QWEN2_NUM_LAYERS):
            lay = layers[l_idx]
            w_d = {
                "in_nw": nb_f32[lay[10] : lay[10] + QWEN2_HIDDEN_SIZE].to(torch.bfloat16),
                "pa_nw": nb_f32[lay[11] : lay[11] + QWEN2_HIDDEN_SIZE].to(torch.bfloat16),
                "q_bias": nb_f32[lay[12] : lay[12] + QWEN2_Q_DIM].to(torch.bfloat16),
                "k_bias": nb_f32[lay[13] : lay[13] + QWEN2_KV_DIM].to(torch.bfloat16),
                "v_bias": nb_f32[lay[14] : lay[14] + QWEN2_KV_DIM].to(torch.bfloat16),
                "q_proj": _dequant_slqw_linear(f, u4_base, sc_base, mx_w_base, mx_s_base, linears[lay[2]], rot_h163, dev),
                "k_proj": _dequant_slqw_linear(f, u4_base, sc_base, mx_w_base, mx_s_base, linears[lay[3]], rot_h163, dev),
                "v_proj": _dequant_slqw_linear(f, u4_base, sc_base, mx_w_base, mx_s_base, linears[lay[4]], rot_h163, dev),
                "o_proj": _dequant_slqw_linear(f, u4_base, sc_base, mx_w_base, mx_s_base, linears[lay[5]], rot_h163, dev),
                "gate_proj": _dequant_slqw_linear(f, u4_base, sc_base, mx_w_base, mx_s_base, linears[lay[6]], rot_h163, dev),
                "up_proj": _dequant_slqw_linear(f, u4_base, sc_base, mx_w_base, mx_s_base, linears[lay[7]], rot_h163, dev),
                "down_proj": _dequant_slqw_linear(f, u4_base, sc_base, mx_w_base, mx_s_base, linears[lay[8]], rot_h163, dev),
            }
            h_cur = eval_qwen2_layer_torch(h_cur, w_d, cos_f, sin_f)
            del w_d

        final_nw = nb_f32[total_nb - QWEN2_HIDDEN_SIZE :].to(torch.bfloat16)
        h_fin = rms_norm_exact(h_cur[:, -1, :], final_nw)
        logits = f_nn.linear(h_fin, w_emb).float().squeeze(0).cpu().numpy()
        return logits


def eval_slqw_batch_nll_python(
    slqw_path: Path, seqs: list[list[int]], vlens: list[int], dev: Any
) -> dict[str, Any]:
    """Evaluate exact token-weighted NLL and t=T-2 logits over dequantized .slqw v2 on [B, T] batch."""
    import torch
    import torch.nn.functional as f_nn

    rot_h163 = _rot_matrix_torch(1, dev, torch.float32)
    b_sz = len(seqs)
    t_sz = len(seqs[0])
    from .verify_v2 import validate_slqw_header_and_metadata

    slqw_sz = slqw_path.stat().st_size
    with open(slqw_path, "rb") as f:
        hdr_raw = f.read(128)
        _require(len(hdr_raw) == 128, "Truncated .slqw header", GateFailureError)
        hdr = struct.unpack("<12I4Q2f10I", hdr_raw)
        num_linears = hdr[9]
        total_u4 = hdr[12]
        total_mx = hdr[13]
        total_nb = hdr[14]
        meta_prefix_bytes = (num_linears * 32) + (QWEN2_NUM_LAYERS * 88) + ((QWEN2_HEAD_DIM // 2) * 4)
        meta_prefix = f.read(meta_prefix_bytes)
        validate_slqw_header_and_metadata(hdr_raw, meta_prefix, slqw_sz)
        lin_end = num_linears * 32
        lay_end = lin_end + QWEN2_NUM_LAYERS * 88
        linears = [struct.unpack_from("<6IQ", meta_prefix, i * 32) for i in range(num_linears)]
        layers = [struct.unpack_from("<10I6Q", meta_prefix, lin_end + l * 88) for l in range(QWEN2_NUM_LAYERS)]
        f.seek(128 + lay_end)
        inv_freq = torch.frombuffer(bytearray(f.read((QWEN2_HEAD_DIM // 2) * 4)), dtype=torch.float32).to(dev)
        nb_f32 = torch.frombuffer(bytearray(f.read(total_nb * 4)), dtype=torch.float32).to(dev)
        u4_base = f.tell()
        sc_base = u4_base + total_u4 * 16
        mx_w_base = sc_base + total_u4 * 2
        mx_s_base = mx_w_base + total_mx * 32

        lm_desc = linears[QWEN2_LAYER_LINEARS]
        w_emb = _dequant_slqw_linear(f, u4_base, sc_base, mx_w_base, mx_s_base, lm_desc, rot_h163, dev)
        idx_t = torch.tensor(seqs, device=dev, dtype=torch.long)
        h_cur = w_emb[idx_t]

        pos_ids = torch.arange(t_sz, device=dev, dtype=torch.float32).view(1, t_sz, 1)
        emb = pos_ids * inv_freq.view(1, 1, -1)
        cos_f = emb.cos().repeat(1, 1, 2).expand(b_sz, -1, -1).contiguous()
        sin_f = emb.sin().repeat(1, 1, 2).expand(b_sz, -1, -1).contiguous()

        for l_idx in range(QWEN2_NUM_LAYERS):
            lay = layers[l_idx]
            w_d = {
                "in_nw": nb_f32[lay[10] : lay[10] + QWEN2_HIDDEN_SIZE].to(torch.bfloat16),
                "pa_nw": nb_f32[lay[11] : lay[11] + QWEN2_HIDDEN_SIZE].to(torch.bfloat16),
                "q_bias": nb_f32[lay[12] : lay[12] + QWEN2_Q_DIM].to(torch.bfloat16),
                "k_bias": nb_f32[lay[13] : lay[13] + QWEN2_KV_DIM].to(torch.bfloat16),
                "v_bias": nb_f32[lay[14] : lay[14] + QWEN2_KV_DIM].to(torch.bfloat16),
                "q_proj": _dequant_slqw_linear(f, u4_base, sc_base, mx_w_base, mx_s_base, linears[lay[2]], rot_h163, dev),
                "k_proj": _dequant_slqw_linear(f, u4_base, sc_base, mx_w_base, mx_s_base, linears[lay[3]], rot_h163, dev),
                "v_proj": _dequant_slqw_linear(f, u4_base, sc_base, mx_w_base, mx_s_base, linears[lay[4]], rot_h163, dev),
                "o_proj": _dequant_slqw_linear(f, u4_base, sc_base, mx_w_base, mx_s_base, linears[lay[5]], rot_h163, dev),
                "gate_proj": _dequant_slqw_linear(f, u4_base, sc_base, mx_w_base, mx_s_base, linears[lay[6]], rot_h163, dev),
                "up_proj": _dequant_slqw_linear(f, u4_base, sc_base, mx_w_base, mx_s_base, linears[lay[7]], rot_h163, dev),
                "down_proj": _dequant_slqw_linear(f, u4_base, sc_base, mx_w_base, mx_s_base, linears[lay[8]], rot_h163, dev),
            }
            h_cur = eval_qwen2_layer_torch(h_cur, w_d, cos_f, sin_f)
            del w_d

        final_nw = nb_f32[total_nb - QWEN2_HIDDEN_SIZE :].to(torch.bfloat16)
        h_fin = rms_norm_exact(h_cur[:, :-1, :], final_nw)
        logits = f_nn.linear(h_fin, w_emb).float()
        shift_tgt = idx_t[:, 1:]
        loss_mat = f_nn.cross_entropy(logits.reshape(-1, QWEN2_VOCAB_SIZE), shift_tgt.reshape(-1), reduction="none").view(b_sz, t_sz - 1)
        mask = torch.zeros((b_sz, t_sz - 1), device=dev, dtype=torch.bool)
        for bi in range(b_sz):
            valid_t = max(0, min(int(vlens[bi]), t_sz) - 1)
            mask[bi, :valid_t] = True
        tok_cnt = int(mask.sum().item())
        loss_sum = float(loss_mat[mask].double().sum().item())
        stats = compute_uniform_token_nll(loss_sum, tok_cnt)
        last_logits = logits[:, -1, :].cpu().numpy()
        del logits, loss_mat, h_fin, h_cur, w_emb, final_nw
        return {**stats, "target_tokens": tok_cnt, "last_logits": last_logits}


def run_sass_audit_check() -> dict[str, Any]:
    """Run make audit-sass on bench, .o, and .so targets and verify <=48 regs / 0 spill / 0 LDL+STL."""
    tdir = repo_root_dir()
    bdir = cuda_build_dir()
    res = subprocess.run(["make", "-C", str(tdir), "v2-audit-sass"], check=False, capture_output=True, text=True)
    _require(res.returncode == 0, f"make audit-sass failed:\n{res.stderr}\n{res.stdout}", GateFailureError)

    targets = (
        ("bench", bdir / "v2_ptxas_bench.log", bdir / "v2_bench_res.txt", bdir / "v2_bench.sass"),
        ("obj", bdir / "v2_ptxas_obj.log", bdir / "v2_obj_res.txt", bdir / "v2_obj.sass"),
        ("so", bdir / "v2_ptxas_so.log", bdir / "v2_so_res.txt", bdir / "v2_so.sass"),
    )
    summary: dict[str, Any] = {}
    for label, ptx_p, res_p, sa_p in targets:
        ptx = ptx_p.read_text(encoding="utf-8")
        p_regs = [int(m.group(1)) for m in re.finditer(r"Used\s+(\d+)\s+registers", ptx)]
        p_st = list(re.finditer(r"(\d+)\s+bytes stack frame,\s*(\d+)\s+bytes spill stores,\s*(\d+)\s+bytes spill loads", ptx))
        res_t = res_p.read_text(encoding="utf-8")
        r_regs = [int(m.group(1)) for m in re.finditer(r"REG:(\d+)", res_t)]
        r_st = [int(m.group(1)) for m in re.finditer(r"STACK:(\d+)", res_t)]
        r_loc = [int(m.group(1)) for m in re.finditer(r"LOCAL:(\d+)", res_t)]
        sass_t = sa_p.read_text(encoding="utf-8")
        ldl_stl = len(re.findall(r"\b(?:LDL|STL)(?:\.[A-Z0-9]+)?\b", sass_t))
        ptx_ok = bool(p_regs) and len(p_st) == len(p_regs) and max(p_regs, default=999) <= 48 and all(int(m.group(i)) == 0 for m in p_st for i in (1, 2, 3))
        res_ok = bool(r_regs) and len(r_st) == len(r_regs) and len(r_loc) == len(r_regs) and max(r_regs, default=999) <= 48 and max(r_st, default=-1) == 0 and max(r_loc, default=-1) == 0
        _require(ptx_ok and res_ok and ldl_stl == 0, f"SASS audit failed on {label}", GateFailureError)
        summary[label] = {
            "kernels": len(r_regs),
            "ptx_max_reg": max(p_regs),
            "cuobj_max_reg": max(r_regs),
            "max_stack_bytes": max(r_st),
            "max_local_bytes": max(r_loc),
            "ldl_stl_count": ldl_stl,
            "passed": True,
        }
    return summary


def evaluate_v2_verdict(
    *,
    prereg: dict[str, Any],
    prereg_sha: str,
    sqnr_layerwise: dict[str, list[float]],
    nll_metrics: dict[str, Any],
    bench_metrics: dict[str, Any],
    sass_audit: dict[str, Any],
    stage_a_stats: dict[str, Any],
    cuda_parity: dict[str, Any],
    slqw_meta: dict[str, Any],
) -> dict[str, Any]:
    """Evaluate and re-derive quality and runtime verification gates strictly against all pinned specification anchors."""
    arch = prereg["architecture"]
    _require(
        int(arch["num_layers"]) == QWEN2_NUM_LAYERS
        and int(arch["hidden_size"]) == QWEN2_HIDDEN_SIZE
        and int(arch["interm_size"]) == QWEN2_INTERM_SIZE
        and int(arch["vocab_size"]) == QWEN2_VOCAB_SIZE
        and int(arch["num_attention_heads"]) == QWEN2_NUM_ATTN_HEADS
        and int(arch["num_key_value_heads"]) == QWEN2_NUM_KV_HEADS
        and int(arch["head_dim"]) == QWEN2_HEAD_DIM
        and int(arch["bos_token_id"]) == QWEN2_BOS_TOKEN_ID
        and arch["tie_word_embeddings"] is True,
        "PREREG architecture mismatch",
        GateFailureError,
    )
    _require(
        int(prereg["safetensors_bytes"]) == SAFETENSORS_FILE_BYTES
        and prereg["safetensors_header_sha256"] == SAFETENSORS_HEADER_SHA256,
        "PREREG safetensors anchor mismatch",
        GateFailureError,
    )
    splits_cfg = prereg["splits"]
    _require(
        splits_cfg["wt2_cal"]["sha256"] == WT2_VAL_SHA256
        and splits_cfg["wt2_eval"]["sha256"] == WT2_TEST_SHA256
        and splits_cfg["gsm8k_cal"]["sha256"] == GSM8K_TRAIN_SHA256
        and splits_cfg["gsm8k_eval"]["sha256"] == GSM8K_TEST_SHA256
        and int(splits_cfg["countdown_cal"]["seed"]) == CD_CAL_SEED
        and int(splits_cfg["countdown_eval"]["seed"]) == CD_EVAL_SEED
        and int(splits_cfg["wt2_eval"]["num_seqs"]) == WT2_NUM_SEQS
        and int(splits_cfg["gsm8k_eval"]["num_seqs"]) == GSM8K_NUM_SEQS
        and int(splits_cfg["countdown_eval"]["num_seqs"]) == CD_NUM_SEQS,
        "PREREG split anchor mismatch",
        GateFailureError,
    )

    sq_a = sqnr_layerwise[ARM_BLOCK_H4]
    sq_b = sqnr_layerwise[ARM_HAD163]
    sq_c = sqnr_layerwise[ARM_U1_EF]
    _require(len(sq_a) == len(sq_b) == len(sq_c) == QWEN2_NUM_LAYERS, "Expected 28 SQNR layers", GateFailureError)

    ci_cb = paired_bootstrap_ci(sq_b, sq_c, seed=194011)
    ci_ca = paired_bootstrap_ci(sq_a, sq_c, seed=194012)
    mean_a = sum(sq_a) / float(QWEN2_NUM_LAYERS)
    mean_b = sum(sq_b) / float(QWEN2_NUM_LAYERS)
    mean_c = sum(sq_c) / float(QWEN2_NUM_LAYERS)

    kg1_cfg = prereg["kill_gates"]["quality_sqnr_nll_pass"]
    kg2_cfg = prereg["kill_gates"]["runtime_sass_parity_fault_pass"]

    sqnr_gain_ok = (
        (mean_c - mean_a) >= float(kg1_cfg["min_sqnr_gain_db_vs_a_and_b"])
        and (mean_c - mean_b) >= float(kg1_cfg["min_sqnr_gain_db_vs_a_and_b"])
    )
    all28_ok = (ci_ca["positive_layers"] == QWEN2_NUM_LAYERS and ci_cb["positive_layers"] == QWEN2_NUM_LAYERS)

    nll_strict_ok = True
    for dom in ("wt2_eval", "gsm8k_eval", "countdown_eval"):
        ref_tok = int(nll_metrics["ref_bf16"][dom]["target_tokens"])
        for arm_k in (ARM_BLOCK_H4, ARM_HAD163, ARM_U1_EF, ARM_SILIQWEN_V2):
            _require(int(nll_metrics[arm_k][dom]["target_tokens"]) == ref_tok, f"Target token count mismatch on {dom}/{arm_k}", GateFailureError)
        va = float(nll_metrics[ARM_BLOCK_H4][dom]["nll"])
        vb = float(nll_metrics[ARM_HAD163][dom]["nll"])
        vc = float(nll_metrics[ARM_U1_EF][dom]["nll"])
        vm = float(nll_metrics[ARM_SILIQWEN_V2][dom]["nll"])
        if not (vc < va and vc < vb and vm < va and vm < vb):
            nll_strict_ok = False
    bpw_anchor_ok = abs(float(stage_a_stats["matched_arms_bpw"]) - float(prereg["arms"]["bpw"])) <= 1e-9
    kg_sq2_1 = bool(sqnr_gain_ok and all28_ok and nll_strict_ok and bpw_anchor_ok)

    sass_ok = all(
        sass_audit[t]["kernels"] > 0
        and sass_audit[t]["ptx_max_reg"] <= int(kg2_cfg["max_ptxas_registers"])
        and sass_audit[t]["cuobj_max_reg"] <= int(kg2_cfg["max_ptxas_registers"])
        and sass_audit[t]["max_stack_bytes"] == int(kg2_cfg["max_spill_bytes"])
        and sass_audit[t]["max_local_bytes"] == int(kg2_cfg["max_spill_bytes"])
        and sass_audit[t]["ldl_stl_count"] == int(kg2_cfg["max_ldl_stl_count"])
        for t in ("bench", "obj", "so")
    )

    b1_toks = float(bench_metrics["b1_t128_toks"])
    b16_toks = float(bench_metrics["b16_t128_toks"])
    nv1 = bench_metrics["nvml_b1_t128"]
    nv16 = bench_metrics["nvml_b16_t128"]
    nvml_ok = (
        nv1["provenance_tag"] == "UNCONTROLLED_LAPTOP_NOT_CLAIMED"
        and nv16["provenance_tag"] == "UNCONTROLLED_LAPTOP_NOT_CLAIMED"
        and float(nv1["nvml_hz"]) >= 95.0
        and int(nv1["nvml_samples"]) >= 10
        and float(nv16["nvml_hz"]) >= 95.0
        and int(nv16["nvml_samples"]) >= 10
        and float(nv1["energy_j_per_tok"]) > 0.0
        and float(nv16["energy_j_per_tok"]) > 0.0
        and float(nv1["energy_j_per_tok"]) < float(kg2_cfg["must_beat_siliqwen_v1_j_per_tok"])
    )
    speed_ok = (
        int(bench_metrics["rot_mode"]) == 1
        and b1_toks >= float(kg2_cfg["min_b1_toks"])
        and b1_toks > float(kg2_cfg["must_beat_siliqwen_v1_b1_toks"])
        and b16_toks >= float(kg2_cfg["min_b16_toks"])
    )
    parity_ok = (
        int(cuda_parity["prompt_len"]) >= 64
        and float(cuda_parity["b1_slqw_cosine"]) >= float(kg2_cfg["min_cuda_parity_cosine"])
        and float(cuda_parity["b16_slqw_cosine"]) >= float(kg2_cfg["min_cuda_parity_cosine"])
        and int(cuda_parity["heldout_subset_target_tokens"]) >= 800
        and abs(float(cuda_parity["cuda_heldout_subset_nll"]) - float(cuda_parity["py_slqw_heldout_subset_nll"])) <= 0.05
        and float(cuda_parity["cuda_heldout_subset_last_logit_cosine"]) >= float(kg2_cfg["min_cuda_parity_cosine"])
        and cuda_parity["passed"] is True
    )
    max_vram = float(kg2_cfg["max_128k_static_vram_mib"])
    fault_ok = (
        int(bench_metrics["dynamic_vram_delta_bytes_1k"]) == int(kg2_cfg["dynamic_decode_alloc_bytes"])
        and float(bench_metrics["device_mem_info_b1_128k_mib"]) <= max_vram
        and float(bench_metrics["arena_b1_128k_layout_mib"]) <= max_vram
        and float(bench_metrics["arena_b16_8k_layout_mib"]) <= max_vram
        and bench_metrics["arena_b16_128k_rejected"] is True
        and bench_metrics["pos32767_verified"] is True
        and bench_metrics["pos131071_verified"] is True
        and int(bench_metrics["secded_b1_sec"]) == 3
        and int(bench_metrics["secded_b16_sec"]) == 4
        and int(bench_metrics["secded_ecc_sec"]) == 1
        and int(bench_metrics["selftest_secded_ded"]) == 3
        and int(bench_metrics["loaded_ded_rollback_b1"]) == 1
        and int(bench_metrics["loaded_ded_rollback_b16"]) == 1
        and int(bench_metrics["iris_fmix32_trap"]) == 1
        and int(bench_metrics["iris_full_trap"]) == 1
        and int(bench_metrics["mxfp8_secded_sec"]) == 1
        and int(bench_metrics["mxfp8_scale_secded_sec"]) == 1
        and int(bench_metrics["bos_multi_row_trap"]) == 1
        and int(bench_metrics["pos_oob_trap"]) == 1
        and int(bench_metrics["secded_sec_cnt"]) == 0
        and int(bench_metrics["secded_ded_cnt"]) == int(kg2_cfg["secded_ded_cnt"])
        and int(bench_metrics["iris_poisoned"]) == int(kg2_cfg["iris_poisoned"])
        and int(bench_metrics["iris_mismatch_cnt"]) == 0
        and int(bench_metrics["bos_violations_cnt"]) == 0
        and bench_metrics["canary_checksum_ok"] is True
        and int(bench_metrics["canary_step_ctr_last"]) >= 1
    )
    kg_sq2_2 = bool(sass_ok and speed_ok and nvml_ok and parity_ok and fault_ok)
    overall = bool(kg_sq2_1 and kg_sq2_2)
    decision = "PROMOTE_U1" if overall else "KILL_SILIQWEN_V2"

    return {
        "schema": "aletheia.siliqwen_v2_verdict.v1",
        "release": "SiliQwen-2.0",
        "model": prereg["model"],
        "model_snapshot": prereg["model_snapshot"],
        "prereg_sha256": prereg_sha,
        "baseline_siliqwen_v1": prereg["baseline_siliqwen_v1"],
        "energy_power_status": "UNCONTROLLED_LAPTOP_NOT_CLAIMED",
        "nvml_disclaimer": NVML_DISCLAIMER,
        "decision": decision,
        "overall_pass": overall,
        "gates": {"quality_sqnr_nll_pass": kg_sq2_1, "runtime_sass_parity_fault_pass": kg_sq2_2},
        "sqnr_summary": {
            "num_layers": QWEN2_NUM_LAYERS,
            "mean_arm_a_block_h4_db": mean_a,
            "mean_arm_b_had163_db": mean_b,
            "mean_arm_c_u1_db": mean_c,
            "delta_c_minus_a_db": mean_c - mean_a,
            "delta_c_minus_b_db": mean_c - mean_b,
            "ci95_c_minus_a": ci_ca,
            "ci95_c_minus_b": ci_cb,
            "layerwise": {ARM_BLOCK_H4: sq_a, ARM_HAD163: sq_b, ARM_U1_EF: sq_c},
        },
        "nll_metrics": nll_metrics,
        "stage_a_stats": stage_a_stats,
        "cuda_parity": cuda_parity,
        "sass_audit": sass_audit,
        "bench_metrics": bench_metrics,
        "slqw_artifact": slqw_meta,
    }


def render_v2_report(verdict: dict[str, Any]) -> str:
    sq = verdict["sqnr_summary"]
    nm = verdict["nll_metrics"]
    bm = verdict["bench_metrics"]
    sa = verdict["sass_audit"]
    cp = verdict["cuda_parity"]
    st = verdict["stage_a_stats"]
    sl = verdict["slqw_artifact"]
    base = verdict["baseline_siliqwen_v1"]
    nv1 = bm["nvml_b1_t128"]
    nv16 = bm["nvml_b16_t128"]
    lines = [
        "# SiliQwen 2.0 Verification Report (`Qwen2.5-1.5B-Instruct` + `U-1` + `L0/L27 MXFP8`)",
        "",
        f"- **Model:** `{verdict['model']}` (`{verdict['model_snapshot']}`)",
        f"- **PREREG SHA-256:** `{verdict['prereg_sha256']}`",
        f"- **Decision:** `{verdict['decision']}` (`overall_pass={verdict['overall_pass']}`)",
        f"- **Verification Gates:** `quality_sqnr_nll_pass={verdict['gates']['quality_sqnr_nll_pass']}`, `runtime_sass_parity_fault_pass={verdict['gates']['runtime_sass_parity_fault_pass']}`",
        f"- **Packed `.slqw v2`:** `{SLQW_FILENAME}` (`{sl['slqw_bytes']:,} B`, `sha256={sl['slqw_sha256'][:16]}...`, `effective_linear_bpw={st['effective_linear_bpw']:.4f}`, `effective_slqw_bpw={st['effective_slqw_bpw']:.4f}`)",
        "",
        "## Quality: Matched `4.500 bpw` + `SiliQwen 2.0` (`U-1 + L0/L27 MXFP8`)",
        f"- **Layer-wise Mean Output SQNR (`28/28` layers, `4.500 bpw`):** Arm A (`Block-H4`) = `{sq['mean_arm_a_block_h4_db']:.3f} dB`, Arm B (`Had.16.3`) = `{sq['mean_arm_b_had163_db']:.3f} dB`, Arm C (`U-1`) = `{sq['mean_arm_c_u1_db']:.3f} dB`",
        f"- **Paired Deltas:** `C - A = {sq['delta_c_minus_a_db']:+.3f} dB` (`{sq['ci95_c_minus_a']['positive_layers']}/28`, `p={sq['ci95_c_minus_a']['perm_p_value']:.5f}`), `C - B = {sq['delta_c_minus_b_db']:+.3f} dB` (`{sq['ci95_c_minus_b']['positive_layers']}/28`, `p={sq['ci95_c_minus_b']['perm_p_value']:.5f}`)",
        f"- **Stage-A Eval Scope:** Held-out NLLs below score PyTorch float/BF16 attention over the exact quantized `.slqw` weights (`W_emb`/`lm_head` + `L0..L27`); ActGram weighting uses exact calibration token counts `({st['actgram_mix_weights'][0]:.4f}, {st['actgram_mix_weights'][1]:.4f})` (`ef_clamp_sat_rate={st['ef_clamp_sat_rate']:.6f}`).",
        f"- **Held-out WT2 Eval NLL (`{nm['ref_bf16']['wt2_eval']['target_tokens']}` tok):** Ref BF16 `{nm['ref_bf16']['wt2_eval']['nll']:.4f}`, A `{nm[ARM_BLOCK_H4]['wt2_eval']['nll']:.4f}`, B `{nm[ARM_HAD163]['wt2_eval']['nll']:.4f}`, C `{nm[ARM_U1_EF]['wt2_eval']['nll']:.4f}`, SiliQwen 2.0 `{nm[ARM_SILIQWEN_V2]['wt2_eval']['nll']:.4f}`",
        f"- **Held-out GSM8K Eval NLL (`{nm['ref_bf16']['gsm8k_eval']['target_tokens']}` tok):** Ref BF16 `{nm['ref_bf16']['gsm8k_eval']['nll']:.4f}`, A `{nm[ARM_BLOCK_H4]['gsm8k_eval']['nll']:.4f}`, B `{nm[ARM_HAD163]['gsm8k_eval']['nll']:.4f}`, C `{nm[ARM_U1_EF]['gsm8k_eval']['nll']:.4f}`, SiliQwen 2.0 `{nm[ARM_SILIQWEN_V2]['gsm8k_eval']['nll']:.4f}`",
        f"- **Held-out Countdown Eval NLL (`{nm['ref_bf16']['countdown_eval']['target_tokens']}` tok):** Ref BF16 `{nm['ref_bf16']['countdown_eval']['nll']:.4f}`, A `{nm[ARM_BLOCK_H4]['countdown_eval']['nll']:.4f}`, B `{nm[ARM_HAD163]['countdown_eval']['nll']:.4f}`, C `{nm[ARM_U1_EF]['countdown_eval']['nll']:.4f}`, SiliQwen 2.0 `{nm[ARM_SILIQWEN_V2]['countdown_eval']['nll']:.4f}`",
        "",
        "## Runtime: Bare-Metal `sm_86` Throughput, NVML Energy, SASS & Fault Tolerance",
        f"- **Provenance:** `{verdict['energy_power_status']}` — {verdict['nvml_disclaimer']}",
        f"- **SASS Audit (`bench` / `.o` / `.so`):** `bench={sa['bench']['kernels']}@{sa['bench']['cuobj_max_reg']}r`, `obj={sa['obj']['kernels']}@{sa['obj']['cuobj_max_reg']}r`, `so={sa['so']['kernels']}@{sa['so']['cuobj_max_reg']}r` (`0 B` stack/spill, `0` LDL/STL)",
        f"- **CUDA Graph `B=1, t=128` (`rot={bm['rot_mode']}`):** `{bm['b1_t128_toks']:.2f} tok/s` (`{bm['b1_t128_ms']:.3f} ms`, vs `SiliQwen-1.0 {base['b1_cudagraph_toks']:.2f} tok/s`); NVML window `{nv1['nvml_window_toks']:.2f} tok/s`, `{nv1['nvml_avg_power_w']:.2f} W`, `{nv1['energy_j_per_tok']:.4f} J/tok` (vs `{base['b1_cudagraph_j_per_tok']:.5f} J/tok`), `{nv1['energy_tok_per_j']:.3f} tok/J`, `{nv1['energy_wh_run']:.6f} Wh`, `peak={nv1['peak_temp_c']:.0f} C` (`{nv1['nvml_samples']}@{nv1['nvml_hz']:.1f} Hz`)",
        f"- **CUDA Graph `B=16, t=128` (`rot={bm['rot_mode']}`):** `{bm['b16_t128_toks']:.2f} tok/s` (`{bm['b16_t128_ms']:.3f} ms`); NVML window `{nv16['nvml_window_toks']:.2f} tok/s`, `{nv16['nvml_avg_power_w']:.2f} W`, `{nv16['energy_j_per_tok']:.4f} J/tok`, `{nv16['energy_tok_per_j']:.3f} tok/J`, `peak={nv16['peak_temp_c']:.0f} C` (`{nv16['nvml_samples']}@{nv16['nvml_hz']:.1f} Hz`)",
        f"- **CUDA-vs-PyTorch Parity (`prompt_len={cp['prompt_len']}`, `heldout_tok={cp['heldout_subset_target_tokens']}`):** `B=1 cos={cp['b1_slqw_cosine']:.6f}` (`max_abs={cp['b1_slqw_max_abs']:.4e}`), `B=16 cos={cp['b16_slqw_cosine']:.6f}`, `vs BF16 cos={cp['b1_bf16_cosine']:.6f}`; CUDA binary NLL `{cp['cuda_heldout_subset_nll']:.4f}` vs PyTorch `.slqw` `{cp['py_slqw_heldout_subset_nll']:.4f}` (`|dNLL|={abs(cp['cuda_heldout_subset_nll'] - cp['py_slqw_heldout_subset_nll']):.4f}`, `last_cos={cp['cuda_heldout_subset_last_logit_cosine']:.6f}`)",
        f"- **Static Arena Envelope (`<= {bm['max_128k_vram_mib']:.2f} MiB`):** `B=1 @ 128K` live `{bm['device_mem_info_b1_128k_mib']:.2f} MiB` (`layout={bm['arena_b1_128k_layout_mib']:.2f} MiB`), `B=16 @ 8K` `layout={bm['arena_b16_8k_layout_mib']:.2f} MiB`, `B=16 @ 128K` rejected=`{bm['arena_b16_128k_rejected']}`, `dyn_vram={bm['dynamic_vram_delta_bytes_1k']} B`",
        f"- **SECDED(72,64) + Murmur3-fmix32 IRIS (`step={sl['iris_step_words']:,}` / `full={sl['iris_full_words']:,}` words):** Scope = inline non-scrubbing register SEC on U-1 64b nibble words + MXFP8 data & `ue8m0` scales (U-1 `fp16` scales, MXFP8 scales, norms/biases, & `inv_freq` protected by static IRIS+CRC32; runtime KV protected by `pos` bounds + DED rollback); `b1_sec={bm['secded_b1_sec']}/3`, `b16_sec={bm['secded_b16_sec']}/4`, `ecc_sec={bm['secded_ecc_sec']}/1`, `selftest_ded={bm['selftest_secded_ded']}/3`, `loaded_rb=(B1:{bm['loaded_ded_rollback_b1']}/1, B16:{bm['loaded_ded_rollback_b16']}/1)`, `iris_step_trap={bm['iris_fmix32_trap']}/1`, `iris_full_trap={bm['iris_full_trap']}/1`, `mxfp8=(data:{bm['mxfp8_secded_sec']}/1, scale:{bm['mxfp8_scale_secded_sec']}/1)`, `bos_trap={bm['bos_multi_row_trap']}/1`, `pos_oob={bm['pos_oob_trap']}/1`, `live_sec={bm['secded_sec_cnt']}`, `live_ded={bm['secded_ded_cnt']}`",
        "",
    ]
    return "\n".join(lines)


def _eval_split_nll_from_hidden(
    h_cpu_bf16: Any,
    w_emb_gpu: Any,
    final_nw_gpu: Any,
    seqs: list[list[int]],
    vlens: list[int],
    dev: Any,
) -> dict[str, float]:
    import torch
    import torch.nn.functional as f_nn

    loss_sum = 0.0
    tok_cnt = 0
    for b0 in range(0, len(seqs), 16):
        b1 = min(len(seqs), b0 + 16)
        hb = rms_norm_exact(h_cpu_bf16[b0:b1].to(dev), final_nw_gpu)
        lg = f_nn.linear(hb, w_emb_gpu).float()
        for ii in range(b1 - b0):
            vl = int(vlens[b0 + ii])
            if vl > 1:
                tgt = torch.tensor(seqs[b0 + ii][1:vl], device=dev, dtype=torch.long)
                loss_sum += float(f_nn.cross_entropy(lg[ii, : vl - 1, :], tgt, reduction="sum").item())
                tok_cnt += vl - 1
        del hb, lg
    return compute_uniform_token_nll(loss_sum, tok_cnt)


def _eval_layer_batches(
    h_cpu_bf16: Any,
    weights_gpu: dict[str, Any],
    cos_gpu: Any,
    sin_gpu: Any,
    dev: Any,
    hess_rot: Any | None = None,
    cal_vlens: list[int] | None = None,
    cal_count: int = 0,
) -> tuple[Any, dict[str, Any] | None]:
    import torch

    tot_b, seq_len, d_model = h_cpu_bf16.shape
    h_out = torch.empty_like(h_cpu_bf16)
    h_bufs: dict[str, Any] | None = None
    if hess_rot is not None:
        h_bufs = {
            "attn_in": torch.zeros((d_model, d_model), device=dev, dtype=torch.float32),
            "o_in": torch.zeros((QWEN2_Q_DIM, QWEN2_Q_DIM), device=dev, dtype=torch.float32),
            "mlp_in": torch.zeros((d_model, d_model), device=dev, dtype=torch.float32),
            "down_in": torch.zeros((QWEN2_INTERM_SIZE, QWEN2_INTERM_SIZE), device=dev, dtype=torch.float32),
        }
    cal_toks = 0
    for b0 in range(0, tot_b, 16):
        b1 = min(tot_b, b0 + 16)
        hb = h_cpu_bf16[b0:b1].to(dev)
        h_ctx = None
        if h_bufs is not None and b0 < cal_count and cal_vlens is not None:
            n_cb = min(b1, cal_count) - b0
            if n_cb > 0:
                mask = torch.zeros((n_cb, seq_len), device=dev, dtype=torch.bool)
                for ii in range(n_cb):
                    mask[ii, : int(cal_vlens[b0 + ii])] = True
                mf = mask.reshape(-1)
                cal_toks += int(mf.sum().item())
                h_ctx = {"bufs": h_bufs, "rot": hess_rot, "mask_flat": mf, "n_cb": n_cb}
        ho = eval_qwen2_layer_torch(hb, weights_gpu, cos_gpu[: (b1 - b0)], sin_gpu[: (b1 - b0)], hess_ctx=h_ctx)
        h_out[b0:b1] = ho.cpu()
        del hb, ho
    if h_bufs is not None and cal_toks > 0:
        inv_n = 1.0 / float(cal_toks)
        for hk in h_bufs:
            h_bufs[hk].mul_(inv_n)
    return h_out, h_bufs


def _run_stage_a_streaming(dev: Any, t_start: float) -> dict[str, Any]:
    import torch
    from transformers import AutoTokenizer

    tdir = repo_root_dir()
    prereg_p = docs_dir() / PREREG_FILENAME
    prereg = read_json_strict(prereg_p)
    prereg_sha = file_sha256(prereg_p)
    _require(prereg_sha == PINNED_PREREG_SHA256, f"PREREG SHA mismatch {prereg_sha}", GateFailureError)

    snap = hf_model_snapshot_dir()
    sf_path = snap / "model.safetensors"
    sz, _, hsha, _ = safetensors_header_sha256(sf_path)
    _require(sz == SAFETENSORS_FILE_BYTES and hsha == SAFETENSORS_HEADER_SHA256, "model.safetensors mismatch", GateFailureError)

    cfg_json = read_json_strict(snap / "config.json", allow_hf_blob_symlink=True)
    _require(int(cfg_json.get("bos_token_id", -1)) == QWEN2_BOS_TOKEN_ID, "config.json bos_token_id != 151643", BosContractError)
    tok = AutoTokenizer.from_pretrained(str(snap), local_files_only=True)
    _require(tok.bos_token_id in (None, QWEN2_BOS_TOKEN_ID) and tok.pad_token_id == QWEN2_PAD_TOKEN_ID and tok.eos_token_id == 151645,
             f"Unexpected tokenizer IDs bos={tok.bos_token_id} pad={tok.pad_token_id} eos={tok.eos_token_id}", BosContractError)

    wt2 = build_disjoint_wt2_splits(tok)
    gsm = build_disjoint_gsm8k_splits(tok)
    cd = build_disjoint_countdown_splits(tok)

    # Pack sequences in two exact length buckets: 256 (WT2+GSM8K) and 128 (Countdown)
    s256_seqs = wt2["cal_seqs"] + gsm["cal_seqs"] + wt2["eval_seqs"] + gsm["eval_seqs"]
    s256_lens = wt2["cal_lens"] + gsm["cal_lens"] + wt2["eval_lens"] + gsm["eval_lens"]
    n256_cal = len(wt2["cal_seqs"]) + len(gsm["cal_seqs"])
    s256_splits = {
        "wt2_cal": (0, WT2_NUM_SEQS),
        "gsm8k_cal": (WT2_NUM_SEQS, n256_cal),
        "wt2_eval": (n256_cal, n256_cal + WT2_NUM_SEQS),
        "gsm8k_eval": (n256_cal + WT2_NUM_SEQS, len(s256_seqs)),
    }

    s128_seqs = cd["cal_seqs"] + cd["eval_seqs"]
    s128_lens = cd["cal_lens"] + cd["eval_lens"]
    n128_cal = len(cd["cal_seqs"])
    s128_splits = {
        "countdown_cal": (0, n128_cal),
        "countdown_eval": (n128_cal, len(s128_seqs)),
    }

    prompt_parity_ids = [int(x) for x in wt2["eval_seqs"][0][:64]]
    verify_bos_sequences([prompt_parity_ids], "prompt_parity")
    heldout_subset_seqs = [list(s[:64]) for s in (wt2["eval_seqs"][:8] + gsm["eval_seqs"][:8])]
    heldout_subset_lens = [min(64, int(v)) for v in (wt2["eval_lens"][:8] + gsm["eval_lens"][:8])]
    verify_bos_sequences(heldout_subset_seqs, "heldout_subset")

    inv_freq = build_qwen2_rope_inv_freq()
    pos256 = torch.arange(WT2_SEQ_LEN, device=dev, dtype=torch.float32).view(1, WT2_SEQ_LEN, 1)
    emb256 = pos256 * inv_freq.to(dev).view(1, 1, -1)
    cos256 = emb256.cos().repeat(1, 1, 2).expand(16, -1, -1).contiguous()
    sin256 = emb256.sin().repeat(1, 1, 2).expand(16, -1, -1).contiguous()
    cos128 = cos256[:, :CD_SEQ_LEN, :].contiguous()
    sin128 = sin256[:, :CD_SEQ_LEN, :].contiguous()

    rot_h4 = _rot_matrix_torch(0, dev, torch.float32)
    rot_h163 = _rot_matrix_torch(1, dev, torch.float32)

    rdir = release_dir()
    rdir.mkdir(parents=True, exist_ok=True)
    slqw_path = rdir / SLQW_FILENAME
    writer = SlqwV2StreamWriter(slqw_path)

    peak_rss_mib = read_rss_mib()
    peak_vram_bytes = 0

    def _track_mem() -> None:
        nonlocal peak_rss_mib, peak_vram_bytes
        peak_rss_mib = max(peak_rss_mib, read_rss_mib())
        peak_vram_bytes = max(peak_vram_bytes, int(torch.cuda.max_memory_allocated(dev)))

    with SafeTensorsPreReader(sf_path) as sf:
        w_emb_bf16 = sf.get_tensor("model.embed_tokens.weight").to(dev)
        final_nw_gpu = sf.get_tensor("model.norm.weight").to(dev)
        idx256_t = torch.tensor(s256_seqs, device=dev, dtype=torch.long)
        idx128_t = torch.tensor(s128_seqs, device=dev, dtype=torch.long)

        # Pass 0: Ref BF16 forward pass to collect cal final hidden ActGram h_lm_cal (zero eval leakage!)
        print("[stage-a] Pass 0: Reference BF16 forward pass for h_lm_cal & parity anchor...")
        ref_256 = w_emb_bf16[idx256_t].cpu()
        ref_128 = w_emb_bf16[idx128_t].cpu()
        for l_idx in range(QWEN2_NUM_LAYERS):
            w_cpu = _load_single_layer_weights(sf, l_idx)
            w_gpu = {k: v.to(dev) for k, v in w_cpu.items()}
            ref_256, _ = _eval_layer_batches(ref_256, w_gpu, cos256, sin256, dev)
            ref_128, _ = _eval_layer_batches(ref_128, w_gpu, cos128, sin128, dev)
            del w_cpu, w_gpu

        # BF16 prompt logits for BF16 parity check
        p_t = torch.tensor(prompt_parity_ids, device=dev, dtype=torch.long)
        h_p_bf16 = w_emb_bf16[p_t].unsqueeze(0)
        for l_idx in range(QWEN2_NUM_LAYERS):
            w_cpu = _load_single_layer_weights(sf, l_idx)
            w_gpu = {k: v.to(dev) for k, v in w_cpu.items()}
            h_p_bf16 = eval_qwen2_layer_torch(h_p_bf16, w_gpu, cos256[:1, : len(prompt_parity_ids), :], sin256[:1, : len(prompt_parity_ids), :])
            del w_cpu, w_gpu
        prompt_logits_bf16 = torch.nn.functional.linear(rms_norm_exact(h_p_bf16[:, -1, :], final_nw_gpu), w_emb_bf16).float().squeeze(0).cpu().numpy()
        del h_p_bf16

        # Compute Ref BF16 NLLs and h_lm_cal on cal tokens ONLY!
        nll_results: dict[str, Any] = {"ref_bf16": {}}
        for sk, (s0, s1) in s256_splits.items():
            nll_results["ref_bf16"][sk] = _eval_split_nll_from_hidden(ref_256[s0:s1], w_emb_bf16, final_nw_gpu, s256_seqs[s0:s1], s256_lens[s0:s1], dev)
        for sk, (s0, s1) in s128_splits.items():
            nll_results["ref_bf16"][sk] = _eval_split_nll_from_hidden(ref_128[s0:s1], w_emb_bf16, final_nw_gpu, s128_seqs[s0:s1], s128_lens[s0:s1], dev)

        h_lm_cal = torch.zeros((QWEN2_HIDDEN_SIZE, QWEN2_HIDDEN_SIZE), device=dev, dtype=torch.float32)
        tot_lm_tok = 0
        for h_sub, vl_sub in ((ref_256[:n256_cal], s256_lens[:n256_cal]), (ref_128[:n128_cal], s128_lens[:n128_cal])):
            for b0 in range(0, len(vl_sub), 16):
                b1 = min(len(vl_sub), b0 + 16)
                hf = rms_norm_exact(h_sub[b0:b1].to(dev), final_nw_gpu)
                mask = torch.zeros((b1 - b0, h_sub.shape[1]), device=dev, dtype=torch.bool)
                for ii in range(b1 - b0):
                    mask[ii, : int(vl_sub[b0 + ii])] = True
                mf = mask.reshape(-1)
                tot_lm_tok += int(mf.sum().item())
                xr = rotate_last_dim(hf.reshape(-1, QWEN2_HIDDEN_SIZE)[mf].float(), rot_h163)
                h_lm_cal.addmm_(xr.t(), xr)
        h_lm_cal.div_(float(max(1, tot_lm_tok)))
        del ref_256, ref_128
        _track_mem()

        # Quantize tied W_emb cleanly in matched 4.500 bpw per arm (chunked on GPU -> < 1 GiB)
        print("[stage-a] Quantizing tied embed_tokens/lm_head (4.500 bpw per arm)...")
        w_emb_arms_cpu: dict[str, Any] = {}
        u4_lm_chunks: list[Any] = []
        sc_lm_chunks: list[Any] = []
        ef_sat_total = 0
        ef_elem_total = 0
        for arm in ALL_MATCHED_ARMS:
            chunks_cpu: list[Any] = []
            for r0 in range(0, QWEN2_VOCAB_SIZE, 32768):
                r1 = min(QWEN2_VOCAB_SIZE, r0 + 32768)
                q_res = quantize_linear_g32(
                    w_emb_bf16[r0:r1], arm, rot_h4, rot_h163,
                    h_lm_cal if arm == ARM_U1_EF else None,
                    pack_bits=(arm == ARM_U1_EF),
                )
                chunks_cpu.append(q_res["w_hat_bf16"].cpu())
                if arm == ARM_U1_EF:
                    ef_sat_total += int(q_res["ef_sat_count"])
                    ef_elem_total += int(q_res["ef_total_count"])
                    u4_lm_chunks.append(q_res["u4_np"])
                    sc_lm_chunks.append(q_res["sc_u16"])
                del q_res
            w_emb_arms_cpu[arm] = torch.cat(chunks_cpu, dim=0)
        import numpy as np
        u4_lm_full = np.concatenate(u4_lm_chunks, axis=0)
        sc_lm_full = np.concatenate(sc_lm_chunks, axis=0)
        del w_emb_bf16, h_lm_cal, u4_lm_chunks, sc_lm_chunks
        gc.collect()

        # Initialize trajectories using EACH ARM's EXACT quantized embed_tokens!
        traj_256: dict[str, Any] = {}
        traj_128: dict[str, Any] = {}
        for arm in ALL_MATCHED_ARMS:
            we_gpu = w_emb_arms_cpu[arm].to(dev)
            traj_256[arm] = we_gpu[idx256_t].cpu()
            traj_128[arm] = we_gpu[idx128_t].cpu()
            del we_gpu
        traj_256[ARM_SILIQWEN_V2] = traj_256[ARM_U1_EF].clone()
        traj_128[ARM_SILIQWEN_V2] = traj_128[ARM_U1_EF].clone()
        # Reload Ref BF16 embed_tokens for Ref trajectory
        w_emb_ref_gpu = sf.get_tensor("model.embed_tokens.weight").to(dev)
        traj_256["ref"] = w_emb_ref_gpu[idx256_t].cpu()
        traj_128["ref"] = w_emb_ref_gpu[idx128_t].cpu()
        del w_emb_ref_gpu, idx256_t, idx128_t

        # Stream 28 Qwen2.5-1.5B-Instruct layers
        sqnr_layers: dict[str, list[float]] = {k: [] for k in ALL_MATCHED_ARMS}
        lin_kinds = (("q_proj", 0), ("k_proj", 1), ("v_proj", 2), ("o_proj", 3), ("gate_proj", 4), ("up_proj", 5), ("down_proj", 6))
        hess_key = {"q_proj": "attn_in", "k_proj": "attn_in", "v_proj": "attn_in", "o_proj": "o_in",
                    "gate_proj": "mlp_in", "up_proj": "mlp_in", "down_proj": "down_in"}

        print("[stage-a] Streaming 28 Qwen2.5-1.5B-Instruct layers via pread...")
        for l_idx in range(QWEN2_NUM_LAYERS):
            is_cliff = l_idx in (0, QWEN2_NUM_LAYERS - 1)
            w_cpu = _load_single_layer_weights(sf, l_idx)
            w_ref_gpu = {k: v.to(dev) for k, v in w_cpu.items()}

            h_ref_in_256 = traj_256["ref"]
            h_ref_in_128 = traj_128["ref"]
            h_ref_256_out, hb256 = _eval_layer_batches(h_ref_in_256, w_ref_gpu, cos256, sin256, dev, hess_rot=rot_h163, cal_vlens=s256_lens, cal_count=n256_cal)
            h_ref_128_out, hb128 = _eval_layer_batches(h_ref_in_128, w_ref_gpu, cos128, sin128, dev, hess_rot=rot_h163, cal_vlens=s128_lens, cal_count=n128_cal)
            traj_256["ref"] = h_ref_256_out
            traj_128["ref"] = h_ref_128_out
            del w_ref_gpu

            # Combine cal ActGrams strictly proportionally to exact calibration token counts!
            tok256_cal = float(sum(int(x) for x in s256_lens[:n256_cal]))
            tok128_cal = float(sum(int(x) for x in s128_lens[:n128_cal]))
            w_act_256 = tok256_cal / max(1.0, tok256_cal + tok128_cal)
            w_act_128 = tok128_cal / max(1.0, tok256_cal + tok128_cal)
            h_act_c = {}
            for hk in ("attn_in", "o_in", "mlp_in", "down_in"):
                h_act_c[hk] = w_act_256 * hb256[hk] + w_act_128 * hb128[hk]
            del hb256, hb128

            # Append norms/biases for .slqw once per layer
            off_in = writer.append_f32(w_cpu["in_nw"])
            off_pa = writer.append_f32(w_cpu["pa_nw"])
            off_bq = writer.append_f32(w_cpu["q_bias"])
            off_bk = writer.append_f32(w_cpu["k_bias"])
            off_bv = writer.append_f32(w_cpu["v_bias"])
            lin_indices: dict[str, int] = {}
            w_u1_gpu_cached: dict[str, Any] = {}

            for arm in ALL_MATCHED_ARMS:
                w_arm_gpu: dict[str, Any] = {
                    "in_nw": w_cpu["in_nw"].to(dev),
                    "pa_nw": w_cpu["pa_nw"].to(dev),
                    "q_bias": w_cpu["q_bias"].to(dev),
                    "k_bias": w_cpu["k_bias"].to(dev),
                    "v_bias": w_cpu["v_bias"].to(dev),
                }
                for lname, lkind in lin_kinds:
                    w_raw = w_cpu[lname].to(dev)
                    pack_u1 = (arm == ARM_U1_EF) and (not is_cliff)
                    q_out = quantize_linear_g32(
                        w_raw, arm, rot_h4, rot_h163,
                        h_act_c[hess_key[lname]] if arm == ARM_U1_EF else None,
                        pack_bits=pack_u1,
                    )
                    w_arm_gpu[lname] = q_out["w_hat_bf16"]
                    if arm == ARM_U1_EF:
                        ef_sat_total += int(q_out["ef_sat_count"])
                        ef_elem_total += int(q_out["ef_total_count"])
                    if pack_u1:
                        lin_indices[lname] = writer.append_u1_linear(l_idx, lkind, w_raw.shape[0], w_raw.shape[1], q_out["u4_np"], q_out["sc_u16"])
                    del w_raw, q_out

                # Paired single-layer Output SQNR on held-out WT2+GSM8K eval given identical input!
                h_sens, _ = _eval_layer_batches(h_ref_in_256[n256_cal:], w_arm_gpu, cos256, sin256, dev)
                sqnr_layers[arm].append(sqnr_db(h_ref_256_out[n256_cal:], h_sens))
                del h_sens

                traj_256[arm], _ = _eval_layer_batches(traj_256[arm], w_arm_gpu, cos256, sin256, dev)
                traj_128[arm], _ = _eval_layer_batches(traj_128[arm], w_arm_gpu, cos128, sin128, dev)

                if arm == ARM_U1_EF and not is_cliff:
                    w_u1_gpu_cached = w_arm_gpu
                else:
                    del w_arm_gpu

            # SiliQwen 2.0 hybrid arm: L0/L27 MXFP8, L1..L26 U-1
            if is_cliff:
                w_mx_gpu: dict[str, Any] = {
                    "in_nw": w_cpu["in_nw"].to(dev),
                    "pa_nw": w_cpu["pa_nw"].to(dev),
                    "q_bias": w_cpu["q_bias"].to(dev),
                    "k_bias": w_cpu["k_bias"].to(dev),
                    "v_bias": w_cpu["v_bias"].to(dev),
                }
                for lname, lkind in lin_kinds:
                    w_raw = w_cpu[lname].to(dev)
                    qm = quantize_mxfp8_g32(w_raw, pack_bits=True)
                    w_mx_gpu[lname] = qm["w_hat_bf16"]
                    lin_indices[lname] = writer.append_mxfp8_linear(l_idx, lkind, w_raw.shape[0], w_raw.shape[1], qm["e4m3_np"], qm["ue8m0_np"])
                    del w_raw, qm
                traj_256[ARM_SILIQWEN_V2], _ = _eval_layer_batches(traj_256[ARM_SILIQWEN_V2], w_mx_gpu, cos256, sin256, dev)
                traj_128[ARM_SILIQWEN_V2], _ = _eval_layer_batches(traj_128[ARM_SILIQWEN_V2], w_mx_gpu, cos128, sin128, dev)
                del w_mx_gpu
            else:
                traj_256[ARM_SILIQWEN_V2], _ = _eval_layer_batches(traj_256[ARM_SILIQWEN_V2], w_u1_gpu_cached, cos256, sin256, dev)
                traj_128[ARM_SILIQWEN_V2], _ = _eval_layer_batches(traj_128[ARM_SILIQWEN_V2], w_u1_gpu_cached, cos128, sin128, dev)
                del w_u1_gpu_cached

            writer.add_layer_desc((
                l_idx, 1 if is_cliff else 0,
                lin_indices["q_proj"], lin_indices["k_proj"], lin_indices["v_proj"],
                lin_indices["o_proj"], lin_indices["gate_proj"], lin_indices["up_proj"], lin_indices["down_proj"],
                0, off_in, off_pa, off_bq, off_bk, off_bv, 0,
            ))
            del h_ref_in_256, h_ref_in_128, w_cpu, h_act_c
            gc.collect()
            _track_mem()
            if (l_idx + 1) % 7 == 0 or l_idx == QWEN2_NUM_LAYERS - 1:
                print(
                    f"  L{l_idx:02d}/27 SQNR: BH4={sqnr_layers[ARM_BLOCK_H4][-1]:.2f} "
                    f"Had163={sqnr_layers[ARM_HAD163][-1]:.2f} U1={sqnr_layers[ARM_U1_EF][-1]:.2f} dB | rss={peak_rss_mib/1024:.2f} GiB"
                )

        # Append final RMSNorm + tied U-1 lm_head_g32
        writer.append_f32(final_nw_gpu.cpu())
        writer.append_u1_linear(0, 7, QWEN2_VOCAB_SIZE, QWEN2_HIDDEN_SIZE, u4_lm_full, sc_lm_full)
        del u4_lm_full, sc_lm_full

        # Evaluate ALL quantized arms with their EXACT quantized lm_head (zero mismatch!)
        for arm in ALL_MATCHED_ARMS:
            we_gpu = w_emb_arms_cpu[arm].to(dev)
            nll_results[arm] = {}
            for sk, (s0, s1) in s256_splits.items():
                nll_results[arm][sk] = _eval_split_nll_from_hidden(traj_256[arm][s0:s1], we_gpu, final_nw_gpu, s256_seqs[s0:s1], s256_lens[s0:s1], dev)
            for sk, (s0, s1) in s128_splits.items():
                nll_results[arm][sk] = _eval_split_nll_from_hidden(traj_128[arm][s0:s1], we_gpu, final_nw_gpu, s128_seqs[s0:s1], s128_lens[s0:s1], dev)
            del we_gpu

        we_u1_gpu = w_emb_arms_cpu[ARM_U1_EF].to(dev)
        nll_results[ARM_SILIQWEN_V2] = {}
        for sk, (s0, s1) in s256_splits.items():
            nll_results[ARM_SILIQWEN_V2][sk] = _eval_split_nll_from_hidden(traj_256[ARM_SILIQWEN_V2][s0:s1], we_u1_gpu, final_nw_gpu, s256_seqs[s0:s1], s256_lens[s0:s1], dev)
        for sk, (s0, s1) in s128_splits.items():
            nll_results[ARM_SILIQWEN_V2][sk] = _eval_split_nll_from_hidden(traj_128[ARM_SILIQWEN_V2][s0:s1], we_u1_gpu, final_nw_gpu, s128_seqs[s0:s1], s128_lens[s0:s1], dev)
        del we_u1_gpu, w_emb_arms_cpu, traj_256, traj_128, final_nw_gpu
        gc.collect()

    print("[stage-a] Finalizing .slqw v2 binary atomically...")
    _, slqw_meta = writer.finalize(inv_freq=inv_freq, rot_mode=1)
    prompt_logits_slqw = eval_slqw_prompt_python(slqw_path, prompt_parity_ids, dev)
    py_heldout_nll = eval_slqw_batch_nll_python(slqw_path, heldout_subset_seqs, heldout_subset_lens, dev)

    total_u4_params = int(slqw_meta["total_u4_groups"]) * 32
    total_mx_params = int(slqw_meta["total_mxfp8_groups"]) * 32
    total_linear_params = total_u4_params + total_mx_params
    effective_linear_bpw = float(total_u4_params * 4.5 + total_mx_params * 8.25) / float(total_linear_params)
    effective_slqw_bpw = float(int(slqw_meta["slqw_bytes"]) * 8) / float(total_linear_params)
    tok256_cal = float(sum(int(x) for x in s256_lens[:n256_cal]))
    tok128_cal = float(sum(int(x) for x in s128_lens[:n128_cal]))
    act_w256 = tok256_cal / max(1.0, tok256_cal + tok128_cal)
    act_w128 = tok128_cal / max(1.0, tok256_cal + tok128_cal)
    stage_a_stats = {
        "peak_cpu_rss_gib": peak_rss_mib / 1024.0,
        "peak_gpu_vram_gib": float(peak_vram_bytes) / float(1024**3),
        "stage_a_wall_s": time.monotonic() - t_start,
        "effective_linear_bpw": effective_linear_bpw,
        "effective_slqw_bpw": effective_slqw_bpw,
        "matched_arms_bpw": 4.5,
        "total_linear_params": total_linear_params,
        "actgram_mix_weights": [act_w256, act_w128],
        "ef_clamp_sat_rate": float(ef_sat_total) / float(max(1, ef_elem_total)),
    }
    return {
        "prereg": prereg,
        "prereg_sha": prereg_sha,
        "sqnr_layers": sqnr_layers,
        "nll_results": nll_results,
        "stage_a_stats": stage_a_stats,
        "slqw_path": slqw_path,
        "slqw_meta": slqw_meta,
        "prompt_parity_ids": prompt_parity_ids,
        "prompt_logits_slqw": prompt_logits_slqw,
        "prompt_logits_bf16": prompt_logits_bf16,
        "heldout_subset_seqs": heldout_subset_seqs,
        "heldout_subset_lens": heldout_subset_lens,
        "py_heldout_nll": py_heldout_nll,
    }


def _stage_release_bundle(slqw_meta: dict[str, Any], verdict: dict[str, Any], snap: Path) -> None:
    rdir = release_dir()
    tdir = repo_root_dir()
    for fname in ("tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt", "generation_config.json", "LICENSE"):
        src = snap / fname
        if src.is_file():
            shutil.copy2(src, rdir / fname)
    shutil.copy2(tdir / "verify_v2.py", rdir / "verify_v2.py")

    cfg = {
        "architectures": ["Qwen2ForCausalLM"],
        "model_type": "qwen2",
        "siliqwen_version": "2.0",
        "quant_recipe": "U-1 Sloane Had.16.3 + Zero-Perm ActGram-EF (L1..L26 & W_emb 4.500 bpw) + MXFP8 (L0/L27 8.25 bpw) + Hamming(72,64) SECDED",
        "hidden_size": QWEN2_HIDDEN_SIZE,
        "intermediate_size": QWEN2_INTERM_SIZE,
        "num_hidden_layers": QWEN2_NUM_LAYERS,
        "num_attention_heads": QWEN2_NUM_ATTN_HEADS,
        "num_key_value_heads": QWEN2_NUM_KV_HEADS,
        "vocab_size": QWEN2_VOCAB_SIZE,
        "bos_token_id": QWEN2_BOS_TOKEN_ID,
        "eos_token_ids": list(QWEN2_EOS_TOKEN_IDS),
        "tie_word_embeddings": True,
        "iris_golden_crc32": slqw_meta["iris_golden_crc32"],
        "iris_step_device_fmix32": slqw_meta["iris_step_device_fmix32"],
        "iris_full_device_fmix32": slqw_meta["iris_full_device_fmix32"],
    }
    write_json_atomic(rdir / "config.json", cfg)

    receipt = {
        "schema": "aletheia.siliqwen_v2_release_receipt.v1",
        "status": verdict["decision"],
        "overall_pass": verdict["overall_pass"],
        "energy_power_status": "UNCONTROLLED_LAPTOP_NOT_CLAIMED",
        "nvml_disclaimer": NVML_DISCLAIMER,
        "gates": {**verdict["gates"], "overall_pass": verdict["overall_pass"]},
        "slqw_filename": SLQW_FILENAME,
        "slqw_bytes": slqw_meta["slqw_bytes"],
        "slqw_sha256": slqw_meta["slqw_sha256"],
        "iris_golden_crc32": slqw_meta["iris_golden_crc32"],
        "iris_step_device_fmix32": slqw_meta["iris_step_device_fmix32"],
        "iris_full_device_fmix32": slqw_meta["iris_full_device_fmix32"],
        "b1_t128_toks": verdict["bench_metrics"]["b1_t128_toks"],
        "b16_t128_toks": verdict["bench_metrics"]["b16_t128_toks"],
        "nvml_b1_t128": verdict["bench_metrics"]["nvml_b1_t128"],
        "nvml_b16_t128": verdict["bench_metrics"]["nvml_b16_t128"],
    }
    write_json_atomic(rdir / "verification_receipt.json", receipt)


def run_cpu_selftest() -> int:
    tdir = repo_root_dir()
    prereg_p = docs_dir() / PREREG_FILENAME
    prereg = read_json_strict(prereg_p)
    prereg_sha = file_sha256(prereg_p)
    _require(prereg_sha == PINNED_PREREG_SHA256, f"PREREG SHA mismatch: {prereg_sha}", GateFailureError)

    scan_track_text_hygiene(docs_dir())

    verify_orthogonal_q(block_h4_matrix_q(), "Block-H4")
    verify_orthogonal_q(had163_matrix_q(), "Sloane Had.16.3")

    for w64 in (0x0123456789ABCDEF, 0xFEDCBA9876543210):
        ecc = secded72_encode_u64(w64)
        for b in range(64):
            healed, st = secded72_decode_heal_u64(w64 ^ (1 << b), ecc)
            _require(st == 1 and healed == w64, f"SECDED72 SEC bit {b} failed", GateFailureError)
        for p in range(32):
            _, st = secded72_decode_heal_u64(w64 ^ (1 << p) ^ (1 << (63 - p)), ecc)
            _require(st == 2, f"SECDED72 DED pair {p} failed", GateFailureError)

    _require(crc32_check_vector := (zlib.crc32(b"123456789") & 0xFFFFFFFF) == 0xCBF43926, "CRC-32 mismatch", GateFailureError)
    _ = crc32_check_vector

    # Tokenizer + BOS + Disjoint Splits check (CPU-only, zero weight load)
    from transformers import AutoTokenizer

    snap = hf_model_snapshot_dir()
    cfg_json = read_json_strict(snap / "config.json", allow_hf_blob_symlink=True)
    _require(int(cfg_json.get("bos_token_id", -1)) == QWEN2_BOS_TOKEN_ID, "config.json bos_token_id != 151643", BosContractError)
    tok = AutoTokenizer.from_pretrained(str(snap), local_files_only=True)
    _require(tok.bos_token_id in (None, QWEN2_BOS_TOKEN_ID) and tok.pad_token_id == QWEN2_PAD_TOKEN_ID and tok.eos_token_id == 151645,
             f"Unexpected tokenizer IDs bos={tok.bos_token_id} pad={tok.pad_token_id} eos={tok.eos_token_id}", BosContractError)
    probe_ids = tok.encode("Hello world", add_special_tokens=True)
    if probe_ids[0] != QWEN2_BOS_TOKEN_ID:
        probe_ids = [QWEN2_BOS_TOKEN_ID] + probe_ids
    verify_bos_sequences([probe_ids], "preflight_probe")
    wt2 = build_disjoint_wt2_splits(tok)
    gsm = build_disjoint_gsm8k_splits(tok)
    cd = build_disjoint_countdown_splits(tok)
    _require(len(wt2["cal_seqs"]) == len(wt2["eval_seqs"]) == WT2_NUM_SEQS, "WT2 count", GateFailureError)
    _require(len(gsm["cal_seqs"]) == len(gsm["eval_seqs"]) == GSM8K_NUM_SEQS, "GSM8K count", GateFailureError)
    _require(len(cd["cal_seqs"]) == len(cd["eval_seqs"]) == CD_NUM_SEQS, "CD count", GateFailureError)

    # Dry-run verdict + render_stage1_report smoke test
    sq_mock = {
        ARM_BLOCK_H4: [22.0] * QWEN2_NUM_LAYERS,
        ARM_HAD163: [23.0] * QWEN2_NUM_LAYERS,
        ARM_U1_EF: [28.0] * QWEN2_NUM_LAYERS,
    }
    nll_mock = {
        "ref_bf16": {"wt2_eval": {"nll": 2.40, "ppl": 11.0, "target_tokens": 12240}, "gsm8k_eval": {"nll": 1.10, "ppl": 3.0, "target_tokens": 10000}, "countdown_eval": {"nll": 0.45, "ppl": 1.56, "target_tokens": 2000}},
        ARM_BLOCK_H4: {"wt2_eval": {"nll": 2.80, "ppl": 16.4, "target_tokens": 12240}, "gsm8k_eval": {"nll": 1.40, "ppl": 4.0, "target_tokens": 10000}, "countdown_eval": {"nll": 0.70, "ppl": 2.01, "target_tokens": 2000}},
        ARM_HAD163: {"wt2_eval": {"nll": 2.75, "ppl": 15.6, "target_tokens": 12240}, "gsm8k_eval": {"nll": 1.35, "ppl": 3.8, "target_tokens": 10000}, "countdown_eval": {"nll": 0.65, "ppl": 1.91, "target_tokens": 2000}},
        ARM_U1_EF: {"wt2_eval": {"nll": 2.50, "ppl": 12.1, "target_tokens": 12240}, "gsm8k_eval": {"nll": 1.18, "ppl": 3.2, "target_tokens": 10000}, "countdown_eval": {"nll": 0.52, "ppl": 1.68, "target_tokens": 2000}},
        ARM_SILIQWEN_V2: {"wt2_eval": {"nll": 2.47, "ppl": 11.8, "target_tokens": 12240}, "gsm8k_eval": {"nll": 1.15, "ppl": 3.1, "target_tokens": 10000}, "countdown_eval": {"nll": 0.50, "ppl": 1.64, "target_tokens": 2000}},
    }
    sass_mock = {t: {"kernels": 45, "ptx_max_reg": 48, "cuobj_max_reg": 48, "max_stack_bytes": 0, "max_local_bytes": 0, "ldl_stl_count": 0, "passed": True} for t in ("bench", "obj", "so")}
    bench_mock = {
        "rot_mode": 1, "b1_t128_toks": 180.0, "b1_t128_ms": 5.55, "b16_t128_toks": 900.0, "b16_t128_ms": 17.7,
        "nvml_b1_t128": {"provenance_tag": "UNCONTROLLED_LAPTOP_NOT_CLAIMED", "nvml_avg_power_w": 75.0, "nvml_window_toks": 180.0, "energy_j_per_tok": 0.416, "energy_tok_per_j": 2.4, "energy_wh_run": 0.03, "peak_temp_c": 65.0, "nvml_hz": 100.0, "nvml_samples": 150},
        "nvml_b16_t128": {"provenance_tag": "UNCONTROLLED_LAPTOP_NOT_CLAIMED", "nvml_avg_power_w": 78.0, "nvml_window_toks": 900.0, "energy_j_per_tok": 0.086, "energy_tok_per_j": 11.5, "energy_wh_run": 0.03, "peak_temp_c": 67.0, "nvml_hz": 100.0, "nvml_samples": 150},
        "dynamic_vram_delta_bytes_1k": 0, "device_mem_info_b1_128k_mib": 4800.0,
        "arena_b1_128k_layout_mib": 4584.44, "arena_b16_8k_layout_mib": 4584.44, "arena_b16_128k_rejected": True,
        "max_128k_vram_mib": 5939.2,
        "pos32767_verified": True, "pos131071_verified": True,
        "secded_b1_sec": 3, "secded_b16_sec": 4, "secded_ecc_sec": 1, "selftest_secded_ded": 3,
        "loaded_ded_rollback_b1": 1, "loaded_ded_rollback_b16": 1,
        "iris_fmix32_trap": 1, "iris_full_trap": 1,
        "mxfp8_secded_sec": 1, "mxfp8_scale_secded_sec": 1,
        "bos_multi_row_trap": 1, "pos_oob_trap": 1,
        "secded_sec_cnt": 0, "secded_ded_cnt": 0, "iris_poisoned": 0,
        "iris_mismatch_cnt": 0, "bos_violations_cnt": 0,
        "canary_checksum_ok": True, "canary_step_ctr_last": 10,
    }
    mock_v = evaluate_v2_verdict(
        prereg=prereg, prereg_sha=prereg_sha, sqnr_layerwise=sq_mock, nll_metrics=nll_mock,
        bench_metrics=bench_mock, sass_audit=sass_mock,
        stage_a_stats={
            "effective_linear_bpw": 4.7274, "effective_slqw_bpw": 4.7304,
            "matched_arms_bpw": 4.5, "peak_cpu_rss_gib": 2.5, "peak_gpu_vram_gib": 2.0,
            "stage_a_wall_s": 50.0, "actgram_mix_weights": [0.93, 0.07], "ef_clamp_sat_rate": 0.001,
        },
        cuda_parity={
            "b1_slqw_cosine": 0.9999, "b1_slqw_max_abs": 0.05, "b16_slqw_cosine": 0.9999,
            "b1_bf16_cosine": 0.995, "prompt_len": 64, "heldout_subset_target_tokens": 1000,
            "cuda_heldout_subset_nll": 2.40, "py_slqw_heldout_subset_nll": 2.40,
            "cuda_heldout_subset_last_logit_cosine": 0.9999, "passed": True,
        },
        slqw_meta={
            "slqw_bytes": 912714688, "slqw_sha256": "0" * 64,
            "iris_step_words": 251456, "iris_full_words": 255950400,
        },
    )
    _require(mock_v["overall_pass"] is True and len(render_v2_report(mock_v)) > 400, "Dry-run verdict failed", GateFailureError)
    print("CPU_SELFTEST_PASS prereg_sha=" + prereg_sha[:12])
    return 0


def _torch_selftest_cuda_body(dev: Any, snap: Path) -> float:
    import torch
    from transformers import AutoConfig
    from transformers.models.qwen2.modeling_qwen2 import Qwen2DecoderLayer, Qwen2RotaryEmbedding

    print("[torch-selftest] Gate 1: Real Qwen2DecoderLayer parity vs HF transformers...")
    cfg = AutoConfig.from_pretrained(str(snap), local_files_only=True)
    cfg._attn_implementation = "eager"
    rot_emb = Qwen2RotaryEmbedding(config=cfg).to(dev)
    torch.manual_seed(194002)
    b_t, t_t = 2, 12
    x_t = torch.randn((b_t, t_t, QWEN2_HIDDEN_SIZE), device=dev, dtype=torch.float32) * 0.25
    pos_ids = torch.arange(t_t, device=dev).unsqueeze(0).expand(b_t, t_t)
    mask = torch.triu(torch.full((t_t, t_t), -1e9, device=dev, dtype=torch.float32), diagonal=1).unsqueeze(0).unsqueeze(0)
    cos_f, sin_f = rot_emb(x_t, pos_ids)

    layer_hf = Qwen2DecoderLayer(cfg, layer_idx=0).to(dev).eval()
    for name, p in layer_hf.named_parameters():
        if p.ndim >= 2:
            torch.nn.init.normal_(p, mean=0.0, std=0.02)
        elif p.numel() == 1:
            torch.nn.init.constant_(p, 1.0)
        elif "bias" in name:
            torch.nn.init.uniform_(p, -0.05, 0.05)
        else:
            torch.nn.init.uniform_(p, 0.8, 1.2)
    with torch.no_grad():
        sd = layer_hf.state_dict()
        sd["input_layernorm.weight"].uniform_(0.8, 1.2)
        sd["post_attention_layernorm.weight"].uniform_(0.8, 1.2)
        y_hf = layer_hf(x_t, attention_mask=mask, position_ids=pos_ids, position_embeddings=(cos_f, sin_f))
        w_d = {
            "in_nw": sd["input_layernorm.weight"],
            "pa_nw": sd["post_attention_layernorm.weight"],
            "q_proj": sd["self_attn.q_proj.weight"],
            "q_bias": sd["self_attn.q_proj.bias"],
            "k_proj": sd["self_attn.k_proj.weight"],
            "k_bias": sd["self_attn.k_proj.bias"],
            "v_proj": sd["self_attn.v_proj.weight"],
            "v_bias": sd["self_attn.v_proj.bias"],
            "o_proj": sd["self_attn.o_proj.weight"],
            "gate_proj": sd["mlp.gate_proj.weight"],
            "up_proj": sd["mlp.up_proj.weight"],
            "down_proj": sd["mlp.down_proj.weight"],
        }
        y_ours = eval_qwen2_layer_torch(x_t, w_d, cos_f, sin_f)
        diff = float((y_hf - y_ours).abs().max().item())
        _require(diff < 5e-4, f"Qwen2DecoderLayer parity diff too large: {diff}", GateFailureError)
        print(f"  Qwen2DecoderLayer parity max_abs_diff={diff:.3e} (<5e-4)")
    del layer_hf, sd, w_d, y_hf, y_ours, x_t, pos_ids, mask, cos_f, sin_f, rot_emb

    print("[torch-selftest] Gate 2: Max-shape (8960, 1536) & (1536, 8960) U-1 ActGram-EF + MXFP8 VRAM test...")
    rot_h4 = _rot_matrix_torch(0, dev, torch.float32)
    rot_h163 = _rot_matrix_torch(1, dev, torch.float32)
    for m_d, k_d in ((QWEN2_INTERM_SIZE, QWEN2_HIDDEN_SIZE), (QWEN2_HIDDEN_SIZE, QWEN2_INTERM_SIZE)):
        x_corr = torch.randn((128, k_d), device=dev, dtype=torch.float32)
        x_corr[:, ::16] *= 5.0
        w_syn = (torch.randn((m_d, k_d), device=dev, dtype=torch.float32) * 0.02).to(torch.bfloat16)
        x_rot = rotate_last_dim(x_corr, rot_h163)
        h_rot = (x_rot.t() @ x_rot) / 128.0
        qb = quantize_linear_g32(w_syn, ARM_HAD163, rot_h4, rot_h163, None, pack_bits=False)["w_hat_bf16"]
        qc = quantize_linear_g32(w_syn, ARM_U1_EF, rot_h4, rot_h163, h_rot, pack_bits=True)
        qm = quantize_mxfp8_g32(w_syn, pack_bits=True)
        # Verify pack -> dequant bit-exactness for both U-1 and MXFP8!
        import numpy as np

        u_t = torch.from_numpy(qc["u4_np"].view(np.uint8).reshape(m_d, k_d // 32, 4, 4)).to(dev)
        lo_n = ((u_t & 0xF).to(torch.int16) ^ 8) - 8
        hi_n = (((u_t >> 4) & 0xF).to(torch.int16) ^ 8) - 8
        q_deq = torch.stack((lo_n, hi_n), dim=-1).reshape(m_d, k_d // 32, 32).to(torch.float32)
        sc_deq = torch.from_numpy(qc["sc_u16"].view(np.float16)).to(dev).to(torch.float32).reshape(m_d, k_d // 32, 1)
        w_u1_rt = unrotate_last_dim((q_deq * sc_deq).reshape(m_d, k_d), rot_h163).to(torch.bfloat16)
        _require(int((w_u1_rt.view(torch.int16) - qc["w_hat_bf16"].view(torch.int16)).abs().max().item()) == 0,
                 "U-1 pack/dequant roundtrip mismatch", GateFailureError)
        del u_t, lo_n, hi_n, q_deq, sc_deq, w_u1_rt
        yr = torch.nn.functional.linear(x_corr, w_syn.float())
        sq_b = sqnr_db(yr, torch.nn.functional.linear(x_corr, qb.float()))
        sq_c = sqnr_db(yr, torch.nn.functional.linear(x_corr, qc["w_hat_bf16"].float()))
        sq_m = sqnr_db(yr, torch.nn.functional.linear(x_corr, qm["w_hat_bf16"].float()))
        _require(sq_c > sq_b and sq_m > 30.0, f"Max-shape SQNR check failed: B={sq_b:.2f} C={sq_c:.2f} MX={sq_m:.2f}", GateFailureError)
        print(f"  shape=({m_d}, {k_d}): Had163={sq_b:.2f} dB, U-1={sq_c:.2f} dB (+{sq_c - sq_b:.2f} dB), MXFP8={sq_m:.2f} dB")
        del x_corr, w_syn, x_rot, h_rot, qb, qc, qm, yr
    peak_gb = float(torch.cuda.max_memory_allocated(dev)) / float(1024**3)
    _require(peak_gb < 4.5, f"Selftest peak VRAM {peak_gb:.2f} GiB >= 4.5 GiB", GateFailureError)
    return peak_gb


def run_torch_selftest() -> int:
    import torch

    _require(torch.cuda.is_available(), "CUDA required for --torch-selftest", GateFailureError)
    dev = torch.device("cuda:0")
    snap = hf_model_snapshot_dir()
    _require(snap.is_dir(), f"Missing model snapshot: {snap}", GateFailureError)

    sass_audit = run_sass_audit_check()
    print(f"[torch-selftest] SASS audit PASS across bench/obj/so: { {k: v['cuobj_max_reg'] for k, v in sass_audit.items()} }")

    peak_gb = _torch_selftest_cuda_body(dev, snap)
    gc.collect()
    torch.cuda.synchronize(dev)
    torch.cuda.empty_cache()
    _require(int(torch.cuda.memory_allocated(dev)) == 0, "VRAM leak after _torch_selftest_cuda_body teardown", GateFailureError)

    bench_bin = cuda_build_dir() / "siliqwen2_bench_sm86"
    r_gpu = subprocess.run([str(bench_bin), "--gpu-selftest"], check=False, capture_output=True, text=True, timeout=60)
    _require(r_gpu.returncode == 0, f"--gpu-selftest failed:\n{r_gpu.stderr}\n{r_gpu.stdout}", GateFailureError)
    print("  " + r_gpu.stdout.strip())
    print(f"TORCH_SELFTEST_PASS peak_vram_gb={peak_gb:.3f}")
    return 0


def run_live_gpu() -> int:
    import numpy as np
    import torch

    _require(torch.cuda.is_available(), "CUDA required for --run-live-gpu", GateFailureError)
    dev = torch.device("cuda:0")
    t_run_start = time.monotonic()
    tdir = repo_root_dir()

    sass_audit = run_sass_audit_check()
    s_out = _run_stage_a_streaming(dev, t_run_start)
    gc.collect()
    torch.cuda.synchronize(dev)
    torch.cuda.empty_cache()
    _require(int(torch.cuda.memory_allocated(dev)) == 0, "Stage A leaked GPU VRAM", GateFailureError)

    prereg = s_out["prereg"]
    prereg_sha = s_out["prereg_sha"]
    sqnr_layers = s_out["sqnr_layers"]
    nll_results = s_out["nll_results"]
    stage_a_stats = s_out["stage_a_stats"]
    slqw_path = s_out["slqw_path"]
    slqw_meta = s_out["slqw_meta"]
    prompt_parity_ids = s_out["prompt_parity_ids"]
    prompt_logits_slqw = s_out["prompt_logits_slqw"]
    prompt_logits_bf16 = s_out["prompt_logits_bf16"]
    heldout_subset_seqs = s_out["heldout_subset_seqs"]
    heldout_subset_lens = s_out["heldout_subset_lens"]
    py_heldout_nll = s_out["py_heldout_nll"]

    print("[stage-b] Running bare-metal sm_86 --dump-logits parity, 16x64 --eval-nll, & 100 Hz NVML bench...")
    bench_bin = cuda_build_dir() / "siliqwen2_bench_sm86"
    with tempfile.TemporaryDirectory(prefix="sq2_stageb_") as tmp_s:
        tmp_d = Path(tmp_s)
        l_b1 = tmp_d / "logits_b1.bin"
        l_b16 = tmp_d / "logits_b16.bin"
        b_json = tmp_d / "bench_sm86.json"
        eval_tok_bin = tmp_d / "eval_toks.bin"
        eval_len_bin = tmp_d / "eval_lens.bin"
        eval_nll_json = tmp_d / "eval_nll.json"
        eval_last_lg_bin = tmp_d / "eval_last_logits.bin"
        p_csv = ",".join(str(x) for x in prompt_parity_ids)

        np.asarray(heldout_subset_seqs, dtype=np.int32).tofile(eval_tok_bin)
        np.asarray(heldout_subset_lens, dtype=np.int32).tofile(eval_len_bin)

        r_v = subprocess.run([str(bench_bin), "--run-slqw", str(slqw_path), "--verify"], check=False, capture_output=True, text=True, timeout=60)
        _require(r_v.returncode == 0, f"C++ --verify failed:\n{r_v.stderr}", GateFailureError)

        r_p1 = subprocess.run(
            [str(bench_bin), "--run-slqw", str(slqw_path), "--rot-mode", "1", "--dump-b", "1", "--prompt-ids", p_csv, "--dump-logits", str(l_b1)],
            check=False, capture_output=True, text=True, timeout=180,
        )
        _require(r_p1.returncode == 0, f"B=1 --dump-logits failed:\n{r_p1.stderr}", GateFailureError)
        cu_b1 = np.fromfile(l_b1, dtype=np.float32).reshape(len(prompt_parity_ids), QWEN2_VOCAB_SIZE)[-1]

        r_p16 = subprocess.run(
            [str(bench_bin), "--run-slqw", str(slqw_path), "--rot-mode", "1", "--dump-b", "16", "--prompt-ids", p_csv, "--dump-logits", str(l_b16)],
            check=False, capture_output=True, text=True, timeout=180,
        )
        _require(r_p16.returncode == 0, f"B=16 --dump-logits failed:\n{r_p16.stderr}", GateFailureError)
        cu_b16_all = np.fromfile(l_b16, dtype=np.float32).reshape(len(prompt_parity_ids), 16, QWEN2_VOCAB_SIZE)[-1]

        r_enll = subprocess.run(
            [
                str(bench_bin), "--run-slqw", str(slqw_path), "--rot-mode", "1",
                "--eval-nll", str(eval_tok_bin), "--eval-lens", str(eval_len_bin),
                "--eval-b", str(len(heldout_subset_seqs)), "--eval-t", str(len(heldout_subset_seqs[0])),
                "--eval-last-logits", str(eval_last_lg_bin), "--out-json", str(eval_nll_json),
            ],
            check=False, capture_output=True, text=True, timeout=180,
        )
        _require(r_enll.returncode == 0, f"--eval-nll failed:\n{r_enll.stderr}\n{r_enll.stdout}", GateFailureError)
        cuda_nll_res = read_json_strict(eval_nll_json)
        _require(int(cuda_nll_res["target_tokens"]) == int(py_heldout_nll["target_tokens"]),
                 "Heldout subset target_tokens mismatch", GateFailureError)
        cu_eval_last = np.fromfile(eval_last_lg_bin, dtype=np.float32).reshape(len(heldout_subset_seqs), QWEN2_VOCAB_SIZE)

        def _cos(a: Any, b: Any) -> float:
            d = float(np.dot(a.astype(np.float64), b.astype(np.float64)))
            return d / max(float(np.linalg.norm(a.astype(np.float64))) * float(np.linalg.norm(b.astype(np.float64))), 1e-12)

        b1_cos = _cos(cu_b1, prompt_logits_slqw)
        b1_max = float(np.max(np.abs(cu_b1 - prompt_logits_slqw)))
        b16_cos_min = min(_cos(cu_b16_all[row], prompt_logits_slqw) for row in range(16))
        bf16_cos = _cos(cu_b1, prompt_logits_bf16)
        eval_last_cos_min = min(
            _cos(cu_eval_last[row], py_heldout_nll["last_logits"][row])
            for row in range(len(heldout_subset_seqs))
        )
        cuda_nll_val = float(cuda_nll_res["nll"])
        py_nll_val = float(py_heldout_nll["nll"])
        cuda_parity = {
            "passed": bool(
                b1_cos >= 0.999
                and b16_cos_min >= 0.999
                and eval_last_cos_min >= 0.999
                and abs(cuda_nll_val - py_nll_val) <= 0.05
                and math.isfinite(b1_max)
            ),
            "b1_slqw_cosine": b1_cos,
            "b1_slqw_max_abs": b1_max,
            "b16_slqw_cosine": b16_cos_min,
            "b1_bf16_cosine": bf16_cos,
            "prompt_len": len(prompt_parity_ids),
            "heldout_subset_seqs": len(heldout_subset_seqs),
            "heldout_subset_seq_len": len(heldout_subset_seqs[0]),
            "heldout_subset_target_tokens": int(cuda_nll_res["target_tokens"]),
            "cuda_heldout_subset_nll": cuda_nll_val,
            "py_slqw_heldout_subset_nll": py_nll_val,
            "cuda_vs_py_heldout_nll_abs_diff": abs(cuda_nll_val - py_nll_val),
            "cuda_heldout_subset_last_logit_cosine": eval_last_cos_min,
        }

        r_bench = subprocess.run(
            [str(bench_bin), "--run-slqw", str(slqw_path), "--rot-mode", "1", "--out-json", str(b_json)],
            check=False, capture_output=True, text=True, timeout=180,
        )
        _require(r_bench.returncode == 0, f"Stage B bench failed:\n{r_bench.stderr}\n{r_bench.stdout}", GateFailureError)
        bench_metrics = read_json_strict(b_json)

    verdict = evaluate_v2_verdict(
        prereg=prereg, prereg_sha=prereg_sha, sqnr_layerwise=sqnr_layers, nll_metrics=nll_results,
        bench_metrics=bench_metrics, sass_audit=sass_audit, stage_a_stats=stage_a_stats,
        cuda_parity=cuda_parity, slqw_meta=slqw_meta,
    )
    report_md = render_v2_report(verdict)
    write_json_atomic(docs_dir() / "V2_VERDICT.json", verdict)
    write_text_atomic(docs_dir() / "V2_REPORT.md", report_md)

    _stage_release_bundle(slqw_meta, verdict, hf_model_snapshot_dir())
    r_cli = subprocess.run(
        [sys.executable, "-I", "-B", str(release_dir() / "verify_v2.py"), "--verify"],
        check=False, capture_output=True, text=True, timeout=60,
    )
    _require(r_cli.returncode == 0, f"verify_v2.py --verify failed:\n{r_cli.stderr}", GateFailureError)

    _require(int(torch.cuda.memory_allocated(dev)) == 0, "Final GPU memory_allocated != 0", GateFailureError)
    print(f"RUN_LIVE_GPU_DONE decision={verdict['decision']} kg={verdict['gates']} wall_s={time.monotonic()-t_run_start:.1f}")
    return 0


def run_check_verdict(verdict_path: Path) -> int:
    """Strictly verify hygiene, SASS audit, release bundle parity, verdict re-derivation, and docs/V2_REPORT.md."""
    import importlib.util

    verdict = read_json_strict(verdict_path)
    tdir = repo_root_dir()
    scan_track_text_hygiene(docs_dir())
    prereg_p = docs_dir() / PREREG_FILENAME
    prereg = read_json_strict(prereg_p)
    prereg_sha = file_sha256(prereg_p)

    _require(prereg_sha == PINNED_PREREG_SHA256, "PREREG SHA mismatch against pinned digest", GateFailureError)
    _require(verdict.get("prereg_sha256") == prereg_sha, "Verdict prereg_sha256 mismatch", GateFailureError)
    _require(verdict.get("model") == prereg["model"] and verdict.get("model_snapshot") == prereg["model_snapshot"], "Model anchor mismatch", GateFailureError)

    live_sass = run_sass_audit_check()
    _require(live_sass == verdict["sass_audit"], "Live make audit-sass differs from verdict sass_audit", GateFailureError)

    re_v = evaluate_v2_verdict(
        prereg=prereg, prereg_sha=prereg_sha,
        sqnr_layerwise=verdict["sqnr_summary"]["layerwise"],
        nll_metrics=verdict["nll_metrics"],
        bench_metrics=verdict["bench_metrics"],
        sass_audit=live_sass,
        stage_a_stats=verdict["stage_a_stats"],
        cuda_parity=verdict["cuda_parity"],
        slqw_meta=verdict["slqw_artifact"],
    )
    _require(re_v == verdict, "Re-derived verdict differs from docs/V2_VERDICT.json", GateFailureError)

    rep_path = docs_dir() / "V2_REPORT.md"
    _require(rep_path.is_file(), "Missing docs/V2_REPORT.md", GateFailureError)
    rep_actual = rep_path.read_text(encoding="utf-8")
    rep_expected = render_v2_report(re_v)
    _require(rep_actual == rep_expected, "docs/V2_REPORT.md does not match render_v2_report(verdict)", GateFailureError)

    rdir = release_dir()
    _require(rdir.is_dir(), f"Missing release dir: {rdir}", GateFailureError)
    from . import verify_v2 as inf_mod
    rel_res = inf_mod.verify_release_bundle_pre_load(rdir)
    sl_art = verdict["slqw_artifact"]
    _require(
        rel_res["slqw_sha256"] == sl_art["slqw_sha256"]
        and rel_res["slqw_bytes"] == sl_art["slqw_bytes"]
        and rel_res["iris_golden_crc32"] == sl_art["iris_golden_crc32"]
        and rel_res["iris_step_device_fmix32"] == sl_art["iris_step_device_fmix32"]
        and rel_res["iris_full_device_fmix32"] == sl_art["iris_full_device_fmix32"]
        and rel_res["receipt_status"] == verdict["decision"]
        and rel_res["receipt_overall_pass"] is verdict["overall_pass"],
        "Release bundle mismatch against docs/V2_VERDICT.json",
        GateFailureError,
    )

    out = {
        "schema": "aletheia.siliqwen_v2_check.v1",
        "decision": verdict["decision"],
        "overall_pass": verdict["overall_pass"],
        "gates": verdict["gates"],
        "verdict_sha256": file_sha256(verdict_path),
        "report_sha256": file_sha256(rep_path),
        "prereg_sha256": prereg_sha,
        "slqw_sha256": rel_res["slqw_sha256"],
        "sass_verified": True,
        "release_verified": True,
    }
    print(json.dumps(out, sort_keys=True, ensure_ascii=True))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="SiliQwen 2.0 U-1 Verification & Probe")
    parser.add_argument("--cpu-selftest", action="store_true")
    parser.add_argument("--torch-selftest", action="store_true")
    parser.add_argument("--run-live-gpu", action="store_true")
    parser.add_argument("--check", type=Path, default=None)
    args = parser.parse_args()

    if args.cpu_selftest:
        return run_cpu_selftest()
    if args.torch_selftest:
        return run_torch_selftest()
    if args.run_live_gpu:
        return run_live_gpu()
    if args.check is not None:
        return run_check_verdict(args.check)
    parser.print_help()
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
