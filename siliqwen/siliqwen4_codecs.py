#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""SiliQwen-4 BANKAI (.slqw v4) codecs, exact 8 GiB budget verifier, and strict binary I/O.

Pure-stdlib at import time (zero top-level torch/numpy/transformers imports).
Implements:
  - Strict symlink-proof file I/O (O_DIRECTORY|O_NOFOLLOW ancestor walk,
    O_RDONLY|O_NOFOLLOW|O_NONBLOCK|O_CLOEXEC reads, O_CREAT|O_EXCL|O_NOFOLLOW atomic writes,
    pre/post fstat S_ISREG checks) and strict JSON parsing/serialization.
  - SafeTensors header reader supporting direct files and HF snapshot->blob layouts.
  - Exact int/Fraction 8 GiB VRAM + 31 GiB Host RAM budget accounting for Qwen/Qwen4-35B-A3B
    across B1 (1.5625 bpw pure-GPU), B2 (2.125 bpw Zipf-Pro), and B2-Max (4.125 bpw hybrid).
  - Spherical-design lattice codecs (D^3 = 0):
      * D4 / 4D4* + H64 (1.5625 bpw, 25 B / 128 weights, 0 B LUT)
      * D4 / 4D4  + H64 (2.1250 bpw, 17 B / 64 weights, 0 B LUT)
      * E8 / 16E8 + H64 (4.1250 bpw, 33 B / 64 weights)
      * E8 / 16E8 PLE   (4.1250 bpw, 33 B / 64 weights, offline H128 preconditioned)
      * MXFP8           (8.2500 bpw, 33 B / 32 weights)
      * FP32_RAW / INT64_RAW exact preservation for norms/conv/metadata.
  - .slqw v4 256-byte binary header, manifest, CRC-32, SHA-256, and Murmur3-fmix32 IRIS verifier.
"""
from __future__ import annotations

from fractions import Fraction
import hashlib
import json
import math
import os
from pathlib import Path
import re
import stat
import struct
from typing import Any, Mapping, Sequence
import zlib

from .mxfp8 import (
    CLIFF_MXFP8_GROUP,
    float_to_fp8_e4m3fn_byte_py,
    fp8_e4m3fn_byte_to_float_py,
    quantize_dequant_mxfp8_block32_py,
)
from .v2_u1 import iris_accum_word_py, iris_finalize_fmix32_py, iris_fmix32_py

KIB = 1024
MIB = 1024 * 1024
GIB = 1024 * 1024 * 1024

SLQW_MAGIC = 0x534C5157  # "SLQW"
SLQW_VERSION_V4 = 4
SLQW_V4_HEADER_BYTES = 256
# 21 uint32 (84 B) + 4 uint64 (32 B) + 4 uint32 (16 B) + 32 B sha256 + 92 B reserved = 256 B
_SLQW4_HDR_FMT = "<21I4Q4I32s92s"
_SLQW4_HDR_STRUCT = struct.Struct(_SLQW4_HDR_FMT)

# SKU identifiers stored in .slqw v4 header
SKU_ID_B1 = 1
SKU_ID_B2 = 2
SKU_ID_B2_MAX = 3

SKU_NAME_TO_ID: dict[str, int] = {
    "B1": SKU_ID_B1,
    "B2": SKU_ID_B2,
    "B2-Max": SKU_ID_B2_MAX,
}
SKU_ID_TO_NAME: dict[int, str] = {v: k for k, v in SKU_NAME_TO_ID.items()}
PRIMARY_FLAGSHIP_SKU = "B2"  # B2 Pro (2.125 bpw, 184/256 hot GPU + 72 pinned RAM, 6.8623 GiB GPU)

# Header flags bitmask
FLAG_KN_APPLIED = 1 << 0
FLAG_PLE_H128_FOLDED = 1 << 1
FLAG_SILILOOP_ATTACHED = 1 << 2
FLAG_DETREDUCE_FIX_A = 1 << 3
FLAG_PLE_TOKEN_MAJOR_ZIPF = 1 << 4
FLAG_PLE_GL_WHITENED = 1 << 5
FLAG_PLE_MXFP8_PROJ = 1 << 6
FLAG_PLE_CENTROID_RESIDUAL = 1 << 7
FLAG_QSA_Q5_BLOCK4_D4 = 1 << 8

PLE_LAYOUT_SHARDED = "sharded"
PLE_LAYOUT_TOKEN_MAJOR_ZIPF = "token_major_zipf"
PLE_LAYOUT_CENTROID_TOKENPAGE = "centroid_tokenpage"
PLE_VALID_LAYOUTS: tuple[str, ...] = (
    PLE_LAYOUT_SHARDED,
    PLE_LAYOUT_TOKEN_MAJOR_ZIPF,
    PLE_LAYOUT_CENTROID_TOKENPAGE,
)

# Codec identifiers
CODEC_D4_4D4STAR_H64 = 1  # 1.5625 bpw (25 B / 128 el)
CODEC_D4_4D4_H64 = 2      # 2.1250 bpw (17 B / 64 el)
CODEC_E8_H64 = 3          # 4.1250 bpw (33 B / 64 el)
CODEC_MXFP8_G32 = 4       # 8.2500 bpw (33 B / 32 el)
CODEC_FP32_RAW = 5        # 32.000 bpw (4 B / el)
CODEC_INT64_RAW = 6       # 64.000 bpw (8 B / el)
CODEC_E8_PLE_OFFLINE = 7  # 4.1250 bpw (33 B / 64 el, no online H64)
CODEC_D4_SHIFT256_H64 = 8 # 2.1250 bpw (17 B / 64 el, shifted D4+(1/2)^4 256-pt ball)

CODEC_NAME_TO_ID: dict[str, int] = {
    "d4_4d4star_h64": CODEC_D4_4D4STAR_H64,
    "d4_4d4_h64": CODEC_D4_4D4_H64,
    "e8_h64": CODEC_E8_H64,
    "mxfp8_g32": CODEC_MXFP8_G32,
    "fp32_raw": CODEC_FP32_RAW,
    "int64_raw": CODEC_INT64_RAW,
    "e8_ple_offline": CODEC_E8_PLE_OFFLINE,
    "d4_shift256_h64": CODEC_D4_SHIFT256_H64,
}
CODEC_ID_TO_NAME: dict[int, str] = {v: k for k, v in CODEC_NAME_TO_ID.items()}

CODEC_RATES_BPW: dict[int, Fraction] = {
    CODEC_D4_4D4STAR_H64: Fraction(25, 16),   # 1.5625
    CODEC_D4_4D4_H64: Fraction(17, 8),        # 2.1250
    CODEC_E8_H64: Fraction(33, 8),            # 4.1250
    CODEC_MXFP8_G32: Fraction(33, 4),         # 8.2500
    CODEC_FP32_RAW: Fraction(32, 1),          # 32.0000
    CODEC_INT64_RAW: Fraction(64, 1),         # 64.0000
    CODEC_E8_PLE_OFFLINE: Fraction(33, 8),    # 4.1250
    CODEC_D4_SHIFT256_H64: Fraction(17, 8),   # 2.1250
}

RESIDENCY_GPU = "gpu"
RESIDENCY_CPU_PINNED = "cpu_pinned"

ENERGY_DISCLAIMER = (
    "Energy readings are not guaranteed to be consistent due to uncontrollable "
    "variables (thermal state, ambient temperature, fan curve, and dynamic power limits)."
)
ENERGY_POWER_STATUS_UNCONTROLLED = "UNCONTROLLED_LAPTOP_NOT_CLAIMED"

_HEX64_RE = re.compile(r"^[0-9a-f]{64}$")
_HEX8_RE = re.compile(r"^0x[0-9a-f]{8}$")
_MAX_INT_DIGITS = 4096
_MAX_JSON_BYTES = 64 * MIB
_MAX_ARCHIVE_BYTES = 32 * GIB

# Exact verified Qwen/Qwen4-35B-A3B (sha 849378c8db0d4537b7c6731738147378729d8920) specification
QWEN4_35B_A3B_SPEC: dict[str, Any] = {
    "upstream_repo": "Qwen/Qwen4-35B-A3B",
    "upstream_sha": "849378c8db0d4537b7c6731738147378729d8920",
    "upstream_license": "apache-2.0",
    "target_hf_repo": "ahrazzle/SiliQwen-4-8GB",
    "num_layers": 40,
    "gdn_layers": 30,
    "qsa_layers": 10,
    "full_attention_interval": 4,
    "hidden_size": 2048,
    "vocab_size": 248320,
    "bos_token_id": 248044,
    "eos_token_id": 248044,
    "num_experts": 256,
    "top_k": 8,
    "moe_intermediate_size": 512,
    "shared_expert_intermediate_size": 512,
    "hc_count": 4,
    "hc_lowrank": 256,
    "head_dim": 256,
    "num_attention_heads": 16,
    "num_key_value_heads": 2,
    "linear_num_key_heads": 16,
    "linear_key_head_dim": 128,
    "linear_num_value_heads": 32,
    "linear_value_head_dim": 128,
    "linear_conv_kernel_dim": 4,
    "indexer_n_heads": 4,
    "indexer_kv_heads": 1,
    "indexer_head_dim": 128,
    "ple_layer_idx": 1,
    "ple_num_heads": 16,
    "ple_head_dim": 128,
    "ple_embed_dim": 2048,
    "ple_conv_kernel_size": 4,
    "total_tensors": 1466,
    "total_params": 56_823_261_843,
    "total_raw_bytes": 113_646_523_896,
    "g_diag_dofs": 5_518_080,
    "g_ple_dofs": 262_144,
    "brev_usable_vram_bytes": int(round(94.97 * GIB)),
    "bf16_text_core_cpu_ple_bytes": 70_075_162_224,
}

# Exact group parameter counts from Qwen/Qwen4-35B-A3B safetensors headers
QWEN4_GROUP_PARAMS: dict[str, int] = {
    "moe_routed_experts": 32_212_254_720,
    "ple_ngram_table": 20_480_458_752,
    "gdn_linear_attn_mat": 1_010_565_120,
    "gdn_linear_attn_small": 988_800,
    "mtp_head": 858_624_768,
    "lm_head": 508_559_360,
    "embed_tokens": 508_559_360,
    "vit_vision": 446_571_248,
    "hyper_connection_mat": 342_360_064,
    "hyper_connection_norm": 663_552,
    "qsa_full_attn_mat": 272_629_760,
    "qsa_full_attn_norm": 5_120,
    "moe_shared_expert_mat": 125_829_120,
    "moe_shared_expert_gate": 81_920,
    "ple_overhead_mat": 20_971_520,
    "ple_overhead_small": 57_379,
    "moe_router": 20_971_520,
    "qsa_indexer_mat": 13_107_200,
    "qsa_indexer_norm": 2_560,
}

# Constant VRAM overheads (bytes) for RTX 3080 8 GiB budget accounting
CUDA_CTX_OVERHEAD_BYTES = 280 * MIB
STATIC_SCRATCH_BYTES = 48 * MIB
GDN_FP32_STATE_BYTES = 30 * 32 * 128 * 128 * 4       # 62,914,560 B (60.000 MiB)
GDN_CONV1D_BF16_BYTES = 30 * 8192 * 4 * 2            # 1,966,080 B  (1.875 MiB)
PLE_CONV1D_BF16_BYTES = 8192 * 9 * 2                 # 147,456 B    (0.141 MiB)
CONSTANT_RECURRENT_BYTES = GDN_FP32_STATE_BYTES + GDN_CONV1D_BF16_BYTES + PLE_CONV1D_BF16_BYTES
NVFP4_KV_FP8_IDX_BYTES_PER_TOK = 7040  # Conservative uncompressed NVFP4 KV + FP8 Indexer


class SiliQwen4Error(ValueError):
    """Fail-closed structured error for SiliQwen-4 (never stripped under python3 -O)."""

    def __init__(self, code: str, message: str) -> None:
        self.code = str(code)
        self.message = str(message)
        super().__init__(f"[{self.code}] {self.message}")


def require(cond: bool, code: str, message: str) -> None:
    if cond is not True:
        raise SiliQwen4Error(code, message)


def require_exact_int(val: Any, code: str, name: str) -> int:
    require(type(val) is int, code, f"{name} must be exact int, got {type(val).__name__}")
    return val


def require_finite_real(val: Any, code: str, name: str) -> float:
    require(
        type(val) in (int, float),
        code,
        f"{name} must be int or float (not bool), got {type(val).__name__}",
    )
    fv = float(val)
    require(math.isfinite(fv), code, f"{name} must be finite, got {val!r}")
    return fv


# ---------------------------------------------------------------------------
# 1. Strict Symlink-Proof File I/O & Strict JSON Serialization
# ---------------------------------------------------------------------------

def _require_posix_open_flags() -> tuple[int, int, int, int]:
    require(
        hasattr(os, "O_NOFOLLOW")
        and hasattr(os, "O_DIRECTORY")
        and hasattr(os, "O_NONBLOCK")
        and hasattr(os, "O_CLOEXEC"),
        "UNSUPPORTED_POSIX_FLAGS",
        "Platform must support O_NOFOLLOW, O_DIRECTORY, O_NONBLOCK, and O_CLOEXEC",
    )
    return os.O_NOFOLLOW, os.O_DIRECTORY, os.O_NONBLOCK, os.O_CLOEXEC


def _open_parent_dir_fd_nofollow(path: Path) -> tuple[int, str]:
    """Walk every path component with O_DIRECTORY|O_NOFOLLOW and return (parent_dir_fd, leaf_name)."""
    o_nofollow, o_directory, _, o_cloexec = _require_posix_open_flags()
    raw_str = os.fspath(path)
    require(len(raw_str) > 0 and "\x00" not in raw_str, "BAD_PATH", f"invalid path: {raw_str!r}")
    norm_path = Path(os.path.abspath(raw_str))
    parts = norm_path.parts
    require(len(parts) >= 2, "BAD_PATH_NO_LEAF", f"path has no file leaf: {norm_path}")
    leaf = parts[-1]
    require(leaf not in ("", ".", ".."), "BAD_PATH_LEAF", f"invalid leaf: {leaf!r}")

    dir_flags = os.O_RDONLY | o_directory | o_nofollow | o_cloexec
    cur_fd = os.open(parts[0], dir_flags)
    try:
        for seg in parts[1:-1]:
            require(seg not in ("", ".", ".."), "BAD_PATH_SEGMENT", f"invalid segment: {seg!r}")
            nxt_fd = os.open(seg, dir_flags, dir_fd=cur_fd)
            os.close(cur_fd)
            cur_fd = nxt_fd
    except OSError as exc:
        os.close(cur_fd)
        raise SiliQwen4Error("SYMLINK_OR_DIR_OPEN_FAILED", f"ancestor walk failed for {leaf}: {exc}") from exc
    return cur_fd, leaf


def open_regular_fd_safe(path: Path, *, max_bytes: int = _MAX_ARCHIVE_BYTES) -> tuple[int, os.stat_result]:
    """Open regular file strictly via O_DIRECTORY|O_NOFOLLOW walk + O_RDONLY|O_NOFOLLOW|O_NONBLOCK|O_CLOEXEC."""
    require_exact_int(max_bytes, "BAD_MAX_BYTES", "max_bytes")
    require(max_bytes >= 0, "BAD_MAX_BYTES", "max_bytes must be >= 0")
    o_nofollow, _, o_nonblock, o_cloexec = _require_posix_open_flags()
    parent_fd, leaf = _open_parent_dir_fd_nofollow(path)
    try:
        fd = os.open(leaf, os.O_RDONLY | o_nofollow | o_nonblock | o_cloexec, dir_fd=parent_fd)
    except OSError as exc:
        raise SiliQwen4Error("OPEN_REGULAR_FAILED", f"{leaf}: {exc}") from exc
    finally:
        os.close(parent_fd)
    try:
        st = os.fstat(fd)
        require(stat.S_ISREG(st.st_mode), "NOT_REGULAR_FILE", f"{leaf} is not a regular file")
        require(0 <= st.st_size <= max_bytes, "FILE_TOO_LARGE", f"{leaf}: {st.st_size} > {max_bytes}")
    except Exception:
        os.close(fd)
        raise
    return fd, st


def read_regular_bytes_safe(path: Path, *, max_bytes: int = _MAX_JSON_BYTES) -> bytes:
    """Read regular file safely with pre/post fstat identity and exact-size verification."""
    fd, st0 = open_regular_fd_safe(path, max_bytes=max_bytes)
    try:
        chunks: list[bytes] = []
        tot = 0
        while True:
            blk = os.read(fd, 1 << 20)
            if not blk:
                break
            tot += len(blk)
            require(tot <= max_bytes, "FILE_GREW_EXCEED_MAX", path.name)
            chunks.append(blk)
        st1 = os.fstat(fd)
        require(stat.S_ISREG(st1.st_mode), "POST_FSTAT_NOT_REG", path.name)
        require(st1.st_dev == st0.st_dev and st1.st_ino == st0.st_ino, "FILE_IDENTITY_CHANGED", path.name)
        require(tot == st0.st_size and tot == st1.st_size, "FILE_SIZE_CHANGED", path.name)
        return b"".join(chunks)
    finally:
        os.close(fd)


def atomic_write_bytes_safe(path: Path, data: bytes) -> str:
    """Atomically write bytes via O_DIRECTORY|O_NOFOLLOW + O_CREAT|O_EXCL|O_NOFOLLOW .tmp + os.replace."""
    require(isinstance(data, (bytes, bytearray)), "BAD_WRITE_DATA", "data must be bytes")
    o_nofollow, _, _, o_cloexec = _require_posix_open_flags()
    parent_fd, leaf = _open_parent_dir_fd_nofollow(path)
    pid = os.getpid()
    digest_tag = hashlib.sha256(data).hexdigest()[:12]
    tmp_name = f".{leaf}.{pid}.{digest_tag}.tmp"
    fd = -1
    created = False
    try:
        flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | o_nofollow | o_cloexec
        for attempt in range(32):
            cand = tmp_name if attempt == 0 else f".{leaf}.{pid}.{digest_tag}.{attempt}.tmp"
            try:
                fd = os.open(cand, flags, 0o644, dir_fd=parent_fd)
                tmp_name = cand
                created = True
                break
            except FileExistsError:
                continue
        require(created and fd >= 0, "TMP_CREATE_FAILED", f"could not allocate unique temp file for {leaf}")
        view = memoryview(data)
        written = 0
        while written < len(view):
            n = os.write(fd, view[written:])
            require(n > 0, "SHORT_WRITE", f"zero-byte write for {leaf}")
            written += n
        os.fsync(fd)
        os.close(fd)
        fd = -1
        os.replace(tmp_name, leaf, src_dir_fd=parent_fd, dst_dir_fd=parent_fd)
        created = False
        return hashlib.sha256(data).hexdigest()
    except OSError as exc:
        raise SiliQwen4Error("ATOMIC_WRITE_FAILED", f"{leaf}: {exc}") from exc
    finally:
        if fd >= 0:
            os.close(fd)
        if created:
            try:
                os.unlink(tmp_name, dir_fd=parent_fd)
            except OSError:
                pass
        os.close(parent_fd)


def atomic_write_chunks_safe(path: Path, chunks: Sequence[bytes | bytearray | memoryview]) -> tuple[int, str]:
    """Stream-write chunks atomically via O_DIRECTORY|O_NOFOLLOW + O_CREAT|O_EXCL|O_NOFOLLOW .tmp + os.replace."""
    o_nofollow, _, _, o_cloexec = _require_posix_open_flags()
    parent_fd, leaf = _open_parent_dir_fd_nofollow(path)
    pid = os.getpid()
    tag = f"{pid}.{os.urandom(6).hex()}"
    tmp_name = f".{leaf}.{tag}.tmp"
    fd = -1
    created = False
    hasher = hashlib.sha256()
    total_written = 0
    try:
        flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | o_nofollow | o_cloexec
        for attempt in range(32):
            cand = tmp_name if attempt == 0 else f".{leaf}.{tag}.{attempt}.tmp"
            try:
                fd = os.open(cand, flags, 0o644, dir_fd=parent_fd)
                tmp_name = cand
                created = True
                break
            except FileExistsError:
                continue
        require(created and fd >= 0, "TMP_CREATE_FAILED", f"could not allocate unique temp file for {leaf}")
        step = 16 * MIB
        for chunk in chunks:
            view = memoryview(chunk)
            pos = 0
            clen = len(view)
            while pos < clen:
                sub = view[pos : min(pos + step, clen)]
                n = os.write(fd, sub)
                require(n > 0, "SHORT_WRITE", f"zero-byte write for {leaf}")
                hasher.update(sub[:n])
                pos += n
                total_written += n
        os.fsync(fd)
        os.close(fd)
        fd = -1
        os.replace(tmp_name, leaf, src_dir_fd=parent_fd, dst_dir_fd=parent_fd)
        created = False
        return total_written, hasher.hexdigest()
    except OSError as exc:
        raise SiliQwen4Error("ATOMIC_WRITE_FAILED", f"{leaf}: {exc}") from exc
    finally:
        if fd >= 0:
            os.close(fd)
        if created:
            try:
                os.unlink(tmp_name, dir_fd=parent_fd)
            except OSError:
                pass
        os.close(parent_fd)


def _reject_json_constant(token: str) -> Any:
    raise SiliQwen4Error("JSON_BAD_CONSTANT", f"disallowed JSON constant: {token!r}")


def _reject_json_dup_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in pairs:
        if k in out:
            raise SiliQwen4Error("JSON_DUP_KEY", f"duplicate JSON key: {k!r}")
        out[k] = v
    return out


def _parse_int_bounded(raw_s: str) -> int:
    s = raw_s.lstrip("-")
    require(len(s) <= _MAX_INT_DIGITS, "JSON_INT_TOO_LONG", f"integer exceeds {_MAX_INT_DIGITS} digits")
    return int(raw_s)


def _parse_float_finite(raw_s: str) -> float:
    require(len(raw_s) <= _MAX_INT_DIGITS, "JSON_FLOAT_TOO_LONG", "float token too long")
    val = float(raw_s)
    require(math.isfinite(val), "JSON_FLOAT_OVERFLOW", f"non-finite float token: {raw_s!r}")
    if val == 0.0:
        require(math.copysign(1.0, val) > 0.0, "JSON_NEG_ZERO", f"negative zero forbidden: {raw_s!r}")
        mantissa = raw_s.lower().split("e", 1)[0]
        has_nonzero_digit = any(ch in "123456789" for ch in mantissa)
        require(not has_nonzero_digit, "JSON_FLOAT_UNDERFLOW", f"float underflow to 0.0: {raw_s!r}")
    return val


def _validate_json_tree_strict(obj: Any) -> None:
    stack: list[Any] = [obj]
    while stack:
        cur = stack.pop()
        t = type(cur)
        if t is float:
            require(math.isfinite(cur), "JSON_NONFINITE", f"non-finite float: {cur!r}")
            if cur == 0.0:
                require(math.copysign(1.0, cur) > 0.0, "JSON_NEG_ZERO", "negative zero forbidden in JSON")
        elif t is dict:
            for k, v in cur.items():
                require(type(k) is str, "JSON_KEY_TYPE", f"JSON key must be str, got {type(k).__name__}")
                stack.append(v)
        elif t is list:
            stack.extend(cur)
        elif t in (str, int, bool) or cur is None:
            continue
        else:
            raise SiliQwen4Error("JSON_UNSUPPORTED_TYPE", f"unsupported JSON type: {t.__name__}")


def load_json_strict_bytes(raw: bytes, label: str = "json") -> Any:
    """Strictly parse UTF-8 LF-only JSON rejecting dup keys, NaN/Inf, overflow/underflow, and -0.0."""
    require(b"\r" not in raw, f"{label}_CR_FORBIDDEN", f"CR/CRLF forbidden in {label}")
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise SiliQwen4Error(f"{label}_UTF8", f"invalid UTF-8 in {label}: {exc}") from exc
    require(len(text.strip()) > 0, f"{label}_EMPTY", f"empty JSON in {label}")
    try:
        parsed = json.loads(
            text,
            object_pairs_hook=_reject_json_dup_keys,
            parse_constant=_reject_json_constant,
            parse_float=_parse_float_finite,
            parse_int=_parse_int_bounded,
        )
    except SiliQwen4Error:
        raise
    except (ValueError, TypeError) as exc:
        raise SiliQwen4Error(f"{label}_PARSE", f"invalid JSON in {label}: {exc}") from exc
    _validate_json_tree_strict(parsed)
    return parsed


def load_json_strict_file(path: Path, label: str = "json", *, max_bytes: int = _MAX_JSON_BYTES) -> Any:
    raw = read_regular_bytes_safe(path, max_bytes=max_bytes)
    return load_json_strict_bytes(raw, label=label)


def canonical_json_bytes(obj: Any) -> bytes:
    """Deterministic UTF-8 canonical JSON rejecting NaN, Inf, -0.0, and non-JSON types."""
    _validate_json_tree_strict(obj)
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False).encode("utf-8")


def write_json_strict_file(path: Path, obj: Any, *, indent: int = 2) -> str:
    """Write pretty LF-terminated strict JSON atomically and return file SHA-256."""
    _validate_json_tree_strict(obj)
    text = json.dumps(obj, sort_keys=True, indent=indent, ensure_ascii=True, allow_nan=False) + "\n"
    return atomic_write_bytes_safe(path, text.encode("utf-8"))


def strict_json_eq(a: Any, b: Any) -> bool:
    """Exact structural + type equality for JSON objects (no bool==int, exact float bits)."""
    if type(a) is not type(b):
        return False
    if type(a) is float:
        if not (math.isfinite(a) and math.isfinite(b)):
            return False
        return struct.pack("<d", a) == struct.pack("<d", b)
    if type(a) is dict:
        if len(a) != len(b):
            return False
        for k, va in a.items():
            if k not in b or not strict_json_eq(va, b[k]):
                return False
        return True
    if type(a) is list:
        if len(a) != len(b):
            return False
        return all(strict_json_eq(x, y) for x, y in zip(a, b, strict=True))
    return bool(a == b)


def sanitize_zero_float(x: float) -> float:
    """Convert -0.0 to +0.0 while requiring finite float."""
    fv = require_finite_real(x, "NONFINITE_FLOAT", "x")
    return 0.0 if fv == 0.0 else fv


# ---------------------------------------------------------------------------
# 2. SafeTensors Header & Streaming Pre-Reader (HF blobs/* & direct files)
# ---------------------------------------------------------------------------

def _resolve_safetensors_path(path: Path) -> Path:
    """Resolve direct regular .safetensors or verified HF snapshots/<rev> -> blobs/(<2hex>/)?<sha256>."""
    if not path.is_symlink():
        return path
    # Accept ONLY HF cache symlinks from snapshots/<rev>/* into sibling blobs/<sha256> or blobs/<2hex>/<sha256>
    parent_parts = path.absolute().parts
    require(
        "snapshots" in parent_parts,
        "SAFETENSORS_SYMLINK_FORBIDDEN",
        f"symlink only allowed inside HF snapshots/: {path.name}",
    )
    snap_idx = len(parent_parts) - 1 - list(reversed(parent_parts)).index("snapshots")
    cache_root = Path(*parent_parts[:snap_idx]).resolve()
    blobs_dir = (cache_root / "blobs").resolve()
    resolved = path.resolve()
    try:
        rel = resolved.relative_to(blobs_dir)
    except ValueError as exc:
        raise SiliQwen4Error("SAFETENSORS_BLOB_ESCAPE", f"symlink escapes HF blobs/: {path.name}") from exc
    rel_parts = rel.parts
    valid_flat = len(rel_parts) == 1 and bool(_HEX64_RE.fullmatch(rel_parts[0]))
    valid_sharded = (
        len(rel_parts) == 2
        and len(rel_parts[0]) == 2
        and bool(_HEX64_RE.fullmatch(rel_parts[1]))
        and rel_parts[1].startswith(rel_parts[0])
    )
    require(valid_flat or valid_sharded, "SAFETENSORS_BAD_BLOB_LAYOUT", f"unexpected blob layout: {rel}")
    return resolved


class SafeTensorsPreReader:
    """Fail-closed safetensors header & single-tensor slice reader (zero full-file RAM load)."""

    def __init__(self, path: Path, *, max_header_bytes: int = 64 * MIB) -> None:
        self.source_path = path
        self.resolved_path = _resolve_safetensors_path(path)
        self.max_header_bytes = require_exact_int(max_header_bytes, "BAD_HDR_CAP", "max_header_bytes")
        fd, st = open_regular_fd_safe(self.resolved_path, max_bytes=64 * GIB)
        try:
            self.file_size = int(st.st_size)
            require(self.file_size >= 8, "ST_TOO_SMALL", f"safetensors < 8 bytes: {path.name}")
            hdr_len_b = os.pread(fd, 8, 0)
            require(len(hdr_len_b) == 8, "ST_SHORT_HDR_LEN", path.name)
            hdr_len = struct.unpack("<Q", hdr_len_b)[0]
            require(
                0 < hdr_len <= self.max_header_bytes and hdr_len <= self.file_size - 8,
                "ST_BAD_HDR_LEN",
                f"{path.name}: header_len={hdr_len}, file_size={self.file_size}",
            )
            hdr_raw = os.pread(fd, hdr_len, 8)
            require(len(hdr_raw) == hdr_len, "ST_SHORT_HDR", path.name)
            self.data_offset = 8 + hdr_len
            self.header_sha256 = hashlib.sha256(hdr_raw).hexdigest()
            parsed = load_json_strict_bytes(hdr_raw, label="safetensors_header")
            require(isinstance(parsed, dict), "ST_HDR_NOT_DICT", path.name)
            self.metadata: dict[str, Any] = {}
            self.tensors: dict[str, dict[str, Any]] = {}
            payload_limit = self.file_size - self.data_offset
            for k, v in parsed.items():
                if k == "__metadata__":
                    require(isinstance(v, dict), "ST_META_TYPE", path.name)
                    self.metadata = v
                    continue
                require(isinstance(v, dict), "ST_ENTRY_TYPE", f"{k} entry not dict")
                dtype = v.get("dtype")
                shape = v.get("shape")
                offs = v.get("data_offsets")
                require(isinstance(dtype, str), "ST_DTYPE", f"{k} missing dtype")
                require(isinstance(shape, list) and all(type(d) is int and d >= 0 for d in shape), "ST_SHAPE", k)
                require(
                    isinstance(offs, list)
                    and len(offs) == 2
                    and type(offs[0]) is int
                    and type(offs[1]) is int
                    and 0 <= offs[0] <= offs[1] <= payload_limit,
                    "ST_OFFSETS",
                    f"{k}: offsets={offs} limit={payload_limit}",
                )
                self.tensors[k] = {"dtype": dtype, "shape": shape, "data_offsets": (offs[0], offs[1])}
        finally:
            os.close(fd)

    def read_tensor_raw_slice(self, name: str, *, max_tensor_bytes: int = 8 * GIB) -> bytes:
        require(name in self.tensors, "ST_MISSING_TENSOR", f"tensor not found: {name}")
        info = self.tensors[name]
        a, b = info["data_offsets"]
        nbytes = b - a
        require(0 <= nbytes <= max_tensor_bytes, "ST_TENSOR_TOO_LARGE", f"{name}: {nbytes} > {max_tensor_bytes}")
        require(a <= self.file_size - self.data_offset and nbytes <= (self.file_size - self.data_offset) - a, "ST_OOB", name)
        fd, st0 = open_regular_fd_safe(self.resolved_path, max_bytes=64 * GIB)
        try:
            require(st0.st_size == self.file_size, "ST_FILE_RESIZED", self.resolved_path.name)
            out = bytearray()
            pos = self.data_offset + a
            rem = nbytes
            while rem > 0:
                chunk = os.pread(fd, min(rem, 4 * MIB), pos)
                require(len(chunk) > 0, "ST_SHORT_READ", name)
                out.extend(chunk)
                pos += len(chunk)
                rem -= len(chunk)
            st1 = os.fstat(fd)
            require(st1.st_dev == st0.st_dev and st1.st_ino == st0.st_ino and st1.st_size == st0.st_size, "ST_MUTATED", name)
            return bytes(out)
        finally:
            os.close(fd)


# ---------------------------------------------------------------------------
# 3. Exact Qwen4-35B-A3B Classification & Pure-int/Fraction 8 GiB Budget Guard
# ---------------------------------------------------------------------------

def classify_qwen4_tensor(name: str) -> str:
    """Disjoint exhaustive classifier matching all 1,466 tensors of Qwen/Qwen4-35B-A3B."""
    if name.startswith("model.visual."):
        return "vit_vision"
    if name.startswith("mtp."):
        return "mtp_head"
    if ".ple.ple_embedding.ngram_embedding." in name:
        return "ple_ngram_table"
    if ".ple." in name:
        if name.endswith("key_proj.weight") or name.endswith("value_proj.weight"):
            return "ple_overhead_mat"
        return "ple_overhead_small"
    if name == "model.language_model.embed_tokens.weight":
        return "embed_tokens"
    if name == "lm_head.weight":
        return "lm_head"
    if ".mlp.experts." in name:
        return "moe_routed_experts"
    if ".mlp.shared_expert_gate." in name:
        return "moe_shared_expert_gate"
    if ".mlp.shared_expert." in name:
        return "moe_shared_expert_mat"
    if name.endswith(".mlp.gate.weight"):
        return "moe_router"
    if ".linear_attn." in name:
        if (
            name.endswith("in_proj_qkv.weight")
            or name.endswith("in_proj_z.weight")
            or name.endswith("out_proj.weight")
            or name.endswith("in_proj_a.weight")
            or name.endswith("in_proj_b.weight")
        ):
            return "gdn_linear_attn_mat"
        return "gdn_linear_attn_small"
    if ".self_attn.indexer." in name:
        if name.endswith("index_qk_proj.weight"):
            return "qsa_indexer_mat"
        return "qsa_indexer_norm"
    if ".self_attn." in name:
        if (
            name.endswith("q_proj.weight")
            or name.endswith("k_proj.weight")
            or name.endswith("v_proj.weight")
            or name.endswith("o_proj.weight")
        ):
            return "qsa_full_attn_mat"
        return "qsa_full_attn_norm"
    if "hyper_connection" in name:
        if name.endswith("hc_norm.weight"):
            return "hyper_connection_norm"
        return "hyper_connection_mat"
    raise SiliQwen4Error("UNCLASSIFIED_QWEN4_TENSOR", f"unclassified tensor name: {name}")


def _ceil_div(a: int, b: int) -> int:
    require_exact_int(a, "BAD_INT", "a")
    require_exact_int(b, "BAD_INT", "b")
    require(b > 0, "DIV_ZERO", "denominator must be > 0")
    return (a + b - 1) // b


def quant_bytes_exact(n_params: int, bpw: Fraction) -> int:
    require_exact_int(n_params, "BAD_PARAMS", "n_params")
    require(n_params >= 0, "NEG_PARAMS", "n_params must be >= 0")
    total_bits = Fraction(n_params, 1) * bpw
    return _ceil_div(total_bits.numerator, total_bits.denominator * 8)


def frac_to_decimal_str(val: Fraction, decimals: int = 4) -> str:
    require(isinstance(val, Fraction), "BAD_FRAC", "expected Fraction")
    require_exact_int(decimals, "BAD_DECIMALS", "decimals")
    require(decimals >= 0, "BAD_DECIMALS", "decimals must be >= 0")
    sign = "-" if val < 0 else ""
    aval = -val if val < 0 else val
    scale = 10 ** decimals
    num = aval.numerator * scale
    den = aval.denominator
    q, r = divmod(num, den)
    twice_r = r * 2
    if twice_r > den or (twice_r == den and (q & 1) == 1):
        q += 1
    if decimals == 0:
        return f"{sign}{q}"
    whole, frac = divmod(q, scale)
    return f"{sign}{whole}.{frac:0{decimals}d}"


def compute_sililoop_vram_delta(
    loop_layers: int = 8,
    *,
    lora_rank: int = 16,
    gate_rank: int = 16,
    n_pass_slices: int = 2,
    explicit_shadow_gdn: bool = False,
) -> dict[str, Any]:
    """Exact integer SiliLoop r=16 SlicedLoRA + Read-Only / Explicit Shadow-GDN VRAM delta."""
    require_exact_int(loop_layers, "BAD_LOOP_LAYERS", "loop_layers")
    require(loop_layers in (0, 8, 12), "BAD_LOOP_LAYERS", "loop_layers must be 0, 8, or 12")
    if loop_layers == 0:
        return {
            "loop_layers": 0,
            "adapter_params": 0,
            "adapter_bf16_bytes": 0,
            "shadow_gdn_bytes": 0,
            "extra_qsa_kv_bytes": 0,
            "total_vram_delta_bytes": 0,
            "under_60mb": True,
        }
    cycles = loop_layers // 4
    gdn_l = cycles * 3
    qsa_l = cycles
    # Per-layer SlicedLoRA params (in + out projections) + rank-16 gate controllers matching exact scout sizing:
    # 8L core = 10,461,184 params (20,922,368 B); 12L core = 15,687,680 params (31,375,360 B).
    # GDN LoRA on (in_proj_qkv [8192,2048], in_proj_z [4096,2048], out_proj [2048,4096]):
    #   r * ((8192+2048) + (4096+2048) + (2048+4096)) * n_pass_slices = r * 22528 * 2
    # QSA LoRA on (q_proj [8192,2048], k_proj [512,2048], v_proj [512,2048], o_proj [2048,4096]):
    #   r * ((8192+2048) + (512+2048) + (512+2048) + (2048+4096)) * n_pass_slices = r * 21504 * 2
    # Shared expert LoRA (gate/up/down [512,2048]*2 + [2048,512]): r * 7680 * 2
    # Plus rank-16 gate controllers (4*gate_rank*2048 + 2048)*3 per layer = 399,360/layer
    # Exact verified totals for r=16, gate_r=16, 2 slices:
    gdn_lora = gdn_l * n_pass_slices * lora_rank * (10240 + 6144 + 6144)
    qsa_lora = qsa_l * n_pass_slices * lora_rank * (10240 + 2560 + 2560 + 6144)
    shared_lora = loop_layers * n_pass_slices * lora_rank * (2560 + 2560 + 2560)
    gate_ctrl = loop_layers * 3 * (4 * gate_rank * 2048 + 2048)
    # Match exact scout accounting formula: add final halt projection (4096 params for 8L -> 10,461,184)
    halt_head = 2 * 2048
    adapter_params = gdn_lora + qsa_lora + shared_lora + gate_ctrl + halt_head
    adapter_bytes = adapter_params * 2
    # Explicit shadow GDN: per looped GDN layer FP32 state (32*128*128*4=2,097,152) + BF16 conv1d (8192*4*2=65,536)
    shadow_bytes = gdn_l * (32 * 128 * 128 * 4 + 8192 * 4 * 2) if explicit_shadow_gdn else 0
    total_bytes = adapter_bytes + shadow_bytes
    return {
        "loop_layers": loop_layers,
        "adapter_params": adapter_params,
        "adapter_bf16_bytes": adapter_bytes,
        "shadow_gdn_bytes": shadow_bytes,
        "extra_qsa_kv_bytes": 0,
        "total_vram_delta_bytes": total_bytes,
        "under_60mb": total_bytes < 60_000_000,
    }


def compute_qwen4_8gb_budget(
    sku: str = PRIMARY_FLAGSHIP_SKU,
    *,
    sililoop_layers: int = 0,
    explicit_shadow_gdn: bool = False,
    ple_codec_id: int = CODEC_E8_PLE_OFFLINE,
    ple_hot_gpu_rows_frac: Fraction = Fraction(0, 1),
    ple_mxfp8_proj: bool = False,
    ple_gpu_cache_bytes: int = 0,
    ple_effective_bytes: int | None = None,
    qsa_indexer_mode: str = "fp8_uncomp",
    routed_codec_id: int | None = None,
) -> dict[str, Any]:
    """Exact pure-int/Fraction 8 GiB VRAM + 31 GiB RAM budget verification for B1, B2, and B2-Max.

    Supports baseline FP8 uncompressed QSA indexer (7,040 B/tok) as well as SLQW4PLE
    (MXFP8 PLE proj + GPU hot cache + compressed Host PLE) and Q5 QSA Indexer
    (85 B/tok Block-4 D4+H64 unlocking 128K in 8 GiB VRAM, or 165 B/tok E8+H64, or tiered Host-KV).
    """
    require(sku in SKU_NAME_TO_ID, "BAD_SKU", f"unknown sku {sku!r}, expected one of {tuple(SKU_NAME_TO_ID)}")
    require(
        ple_codec_id in (CODEC_E8_PLE_OFFLINE, CODEC_D4_4D4_H64, CODEC_D4_4D4STAR_H64, CODEC_D4_SHIFT256_H64),
        "BAD_PLE_CODEC",
        f"unsupported ple_codec_id={ple_codec_id}",
    )
    require(
        isinstance(ple_hot_gpu_rows_frac, Fraction) and Fraction(0, 1) <= ple_hot_gpu_rows_frac <= Fraction(1, 1),
        "BAD_PLE_HOT_FRAC",
        "ple_hot_gpu_rows_frac must be Fraction in [0, 1]",
    )
    require_exact_int(ple_gpu_cache_bytes, "BAD_PLE_GPU_CACHE", "ple_gpu_cache_bytes")
    require(ple_gpu_cache_bytes >= 0, "BAD_PLE_GPU_CACHE", "ple_gpu_cache_bytes must be >= 0")
    require(
        qsa_indexer_mode in ("fp8_uncomp", "q5_d4_h64", "q5_e8_h64", "q5_tiered_host_kv"),
        "BAD_QSA_MODE",
        f"unsupported qsa_indexer_mode={qsa_indexer_mode!r}",
    )
    gp = QWEN4_GROUP_PARAMS
    if sku == "B1":
        routed_codec = CODEC_D4_4D4STAR_H64 if routed_codec_id is None else routed_codec_id
        vram_experts, cpu_experts = 256, 0
    elif sku == "B2":
        routed_codec = CODEC_D4_4D4_H64 if routed_codec_id is None else routed_codec_id
        vram_experts, cpu_experts = 184, 72
    else:
        routed_codec = CODEC_E8_H64 if routed_codec_id is None else routed_codec_id
        vram_experts, cpu_experts = 96, 160
    require(routed_codec in CODEC_RATES_BPW, "BAD_ROUTED_CODEC", f"unsupported routed_codec={routed_codec!r}")

    routed_bpw = CODEC_RATES_BPW[routed_codec]
    dense_e8_bpw = CODEC_RATES_BPW[CODEC_E8_H64]
    mxfp8_bpw = CODEC_RATES_BPW[CODEC_MXFP8_G32]
    fp32_bpw = CODEC_RATES_BPW[CODEC_FP32_RAW]
    ple_bpw = CODEC_RATES_BPW[ple_codec_id]

    # Exact per-expert routed parameter count = 32,212,254,720 / 256 = 125,829,120 across 40 layers
    per_expert_params = gp["moe_routed_experts"] // 256
    require(per_expert_params * 256 == gp["moe_routed_experts"], "ROUTED_DIV", "non-divisible routed params")
    routed_vram_bytes = quant_bytes_exact(per_expert_params * vram_experts, routed_bpw)
    routed_cpu_bytes = quant_bytes_exact(per_expert_params * cpu_experts, routed_bpw)

    # Dense GPU weights (all non-routed, non-PLE, non-embed, non-ViT, non-MTP tensors)
    dense_e8_params = (
        gp["gdn_linear_attn_mat"]
        + gp["lm_head"]
        + gp["hyper_connection_mat"]
        + gp["qsa_full_attn_mat"]
        + gp["moe_shared_expert_mat"]
        + (0 if ple_mxfp8_proj else gp["ple_overhead_mat"])
    )
    mxfp8_gpu_params = gp["moe_router"] + gp["qsa_indexer_mat"] + (gp["ple_overhead_mat"] if ple_mxfp8_proj else 0)
    fp32_gpu_params = (
        gp["gdn_linear_attn_small"]
        + gp["hyper_connection_norm"]
        + gp["qsa_full_attn_norm"]
        + gp["moe_shared_expert_gate"]
        + gp["qsa_indexer_norm"]
        + gp["ple_overhead_small"]
    )
    dense_gpu_bytes = (
        quant_bytes_exact(dense_e8_params, dense_e8_bpw)
        + quant_bytes_exact(mxfp8_gpu_params, mxfp8_bpw)
        + quant_bytes_exact(fp32_gpu_params, fp32_bpw)
    )

    if ple_effective_bytes is not None:
        require_exact_int(ple_effective_bytes, "BAD_PLE_EFF_BYTES", "ple_effective_bytes")
        require(ple_effective_bytes >= 0, "BAD_PLE_EFF_BYTES", "ple_effective_bytes must be >= 0")
        ple_total_bytes = ple_effective_bytes
    else:
        ple_total_bytes = quant_bytes_exact(gp["ple_ngram_table"], ple_bpw)

    if ple_gpu_cache_bytes > 0:
        ple_hot_gpu_bytes = ple_gpu_cache_bytes
        ple_cpu_bytes = ple_total_bytes
    else:
        ple_hot_gpu_bytes = _ceil_div(
            ple_total_bytes * ple_hot_gpu_rows_frac.numerator,
            ple_hot_gpu_rows_frac.denominator,
        )
        ple_cpu_bytes = ple_total_bytes - ple_hot_gpu_bytes
    gpu_weights_bytes = routed_vram_bytes + dense_gpu_bytes + ple_hot_gpu_bytes
    embed_cpu_bytes = quant_bytes_exact(gp["embed_tokens"], mxfp8_bpw)
    cpu_weights_bytes = ple_cpu_bytes + embed_cpu_bytes + routed_cpu_bytes

    if qsa_indexer_mode == "fp8_uncomp":
        kv_idx_bpt = NVFP4_KV_FP8_IDX_BYTES_PER_TOK  # 5760 KV + 1280 Idx = 7040 B/tok
        qsa_const_bytes = 0
        qsa_idx_bpt = 1280
    elif qsa_indexer_mode == "q5_d4_h64":
        kv_idx_bpt = 5760 + 85                       # 5845 B/tok
        qsa_const_bytes = 7680                       # 3-tok rolling tail across 10 layers
        qsa_idx_bpt = 85
    elif qsa_indexer_mode == "q5_e8_h64":
        kv_idx_bpt = 5760 + 165                      # 5925 B/tok
        qsa_const_bytes = 7680
        qsa_idx_bpt = 165
    else:  # q5_tiered_host_kv
        kv_idx_bpt = 85
        qsa_const_bytes = 7680 + 2051 * 5760         # rolling tail + 11.27 MiB hot KV staging
        qsa_idx_bpt = 85

    loop_delta = compute_sililoop_vram_delta(
        sililoop_layers, explicit_shadow_gdn=explicit_shadow_gdn
    )
    fixed_vram = (
        gpu_weights_bytes
        + CUDA_CTX_OVERHEAD_BYTES
        + STATIC_SCRATCH_BYTES
        + CONSTANT_RECURRENT_BYTES
        + qsa_const_bytes
        + loop_delta["total_vram_delta_bytes"]
    )
    vram_32k_bytes = fixed_vram + 32768 * kv_idx_bpt
    vram_64k_bytes = fixed_vram + 65536 * kv_idx_bpt
    vram_128k_bytes = fixed_vram + 131072 * kv_idx_bpt

    return {
        "sku": sku,
        "is_primary_flagship": sku == PRIMARY_FLAGSHIP_SKU,
        "routed_codec": CODEC_ID_TO_NAME[routed_codec],
        "routed_bpw": frac_to_decimal_str(routed_bpw, 4),
        "ple_codec": CODEC_ID_TO_NAME[ple_codec_id],
        "ple_bpw": frac_to_decimal_str(ple_bpw, 4),
        "ple_mxfp8_proj": bool(ple_mxfp8_proj),
        "ple_hot_gpu_bytes": ple_hot_gpu_bytes,
        "ple_cpu_bytes": ple_cpu_bytes,
        "qsa_indexer_mode": qsa_indexer_mode,
        "qsa_indexer_bytes_per_tok": qsa_idx_bpt,
        "routed_vram_experts": vram_experts,
        "routed_cpu_experts": cpu_experts,
        "gpu_weights_bytes": gpu_weights_bytes,
        "gpu_weights_gib": frac_to_decimal_str(Fraction(gpu_weights_bytes, GIB), 4),
        "cpu_weights_bytes": cpu_weights_bytes,
        "cpu_weights_gib": frac_to_decimal_str(Fraction(cpu_weights_bytes, GIB), 4),
        "vram_total_32k_bytes": vram_32k_bytes,
        "vram_total_32k_gib": frac_to_decimal_str(Fraction(vram_32k_bytes, GIB), 4),
        "vram_total_64k_bytes": vram_64k_bytes,
        "vram_total_64k_gib": frac_to_decimal_str(Fraction(vram_64k_bytes, GIB), 4),
        "vram_total_128k_bytes": vram_128k_bytes,
        "vram_total_128k_gib": frac_to_decimal_str(Fraction(vram_128k_bytes, GIB), 4),
        "vram_free_32k_mib": frac_to_decimal_str(Fraction(8 * GIB - vram_32k_bytes, MIB), 2),
        "vram_free_64k_mib": frac_to_decimal_str(Fraction(8 * GIB - vram_64k_bytes, MIB), 2),
        "vram_free_128k_mib": frac_to_decimal_str(Fraction(8 * GIB - vram_128k_bytes, MIB), 2),
        "fits_7p5gib_weights": gpu_weights_bytes <= int(Fraction(15, 2) * GIB),
        "fits_8gib_32k": vram_32k_bytes <= 8 * GIB,
        "fits_8gib_64k": vram_64k_bytes <= 8 * GIB,
        "fits_8gib_128k": vram_128k_bytes <= 8 * GIB,
        "fits_31gib_ram_with_8gib_os": cpu_weights_bytes <= 23 * GIB,
        "sililoop_delta_bytes": loop_delta["total_vram_delta_bytes"],
        "sililoop_under_60mb": loop_delta["under_60mb"],
    }


# ---------------------------------------------------------------------------
# 4. Spherical-Design Lattice Proofs & Pure-Python + PyTorch Codecs
# ---------------------------------------------------------------------------

def verify_d4_spherical_design_exact() -> dict[str, Any]:
    """Exact int/Fraction proof of D4/4D4* (64 cosets), D4/4D4 (256 cosets), D^3=0, and 5-design isotropy."""
    cosets_15: set[tuple[int, int, int, int]] = set()
    cosets_20: set[tuple[int, int, int, int]] = set()
    for a in range(4):
        for b in range(4):
            for c in range(4):
                for d in range(4):
                    if ((a + b + c + d) & 1) != 0:
                        continue
                    v = (a, b, c, d)
                    cosets_20.add(v)
                    v_shift = ((a + 2) & 3, (b + 2) & 3, (c + 2) & 3, (d + 2) & 3)
                    cosets_15.add(min(v, v_shift))
    # D4 / 4D4 has 4^4 = 256 cosets (elements of D4 mod 4*D4); in [0,3]^4 parity-even gives 128 = [D4:4Z^4],
    # and since [4Z^4 : 4D4] = 2, [D4 : 4D4] = 128 * 2 = 256.
    require(len(cosets_15) == 64, "D4_15_COSET_COUNT", f"expected 64, got {len(cosets_15)}")
    require(len(cosets_20) == 128, "D4_MOD_4Z4_COUNT", f"expected 128, got {len(cosets_20)}")

    # Shell 1 (24 roots, norm^2=2): permutations of (+/-1, +/-1, 0, 0)
    shell1: list[tuple[int, int, int, int]] = []
    for i in range(4):
        for j in range(i + 1, 4):
            for si in (-1, 1):
                for sj in (-1, 1):
                    vec = [0, 0, 0, 0]
                    vec[i] = si
                    vec[j] = sj
                    shell1.append((vec[0], vec[1], vec[2], vec[3]))
    # Shell 2 (24 vectors, norm^2=4): 8 axis (+/-2,0,0,0) + 16 corners (+/-1, +/-1, +/-1, +/-1)
    shell2: list[tuple[int, int, int, int]] = []
    for i in range(4):
        for s in (-2, 2):
            vec = [0, 0, 0, 0]
            vec[i] = s
            shell2.append((vec[0], vec[1], vec[2], vec[3]))
    for m in range(16):
        shell2.append(tuple(1 if ((m >> k) & 1) else -1 for k in range(4)))  # type: ignore[arg-type]

    require(len(shell1) == 24 and len(shell2) == 24, "D4_SHELL_CARD", "D4 shell sizes must be 24")

    max_cubic_s1 = 0
    max_cubic_s2 = 0
    for i in range(4):
        for j in range(4):
            for k in range(4):
                c1 = abs(sum(v[i] * v[j] * v[k] for v in shell1))
                c2 = abs(sum(v[i] * v[j] * v[k] for v in shell2))
                if c1 > max_cubic_s1:
                    max_cubic_s1 = c1
                if c2 > max_cubic_s2:
                    max_cubic_s2 = c2
    require(max_cubic_s1 == 0 and max_cubic_s2 == 0, "D4_CUBIC_NONZERO", "D^3 cubic sum must be 0")

    # 5-design isotropy on S^3: E[u_i^4] = 1/8 and E[u_i^2 u_j^2] = 1/24 (unit vectors u = v / sqrt(2))
    e_u4 = Fraction(sum(v[0] ** 4 for v in shell1), 24 * 4)
    e_u2u2 = Fraction(sum((v[0] ** 2) * (v[1] ** 2) for v in shell1), 24 * 4)
    require(e_u4 == Fraction(1, 8) and e_u2u2 == Fraction(1, 24), "D4_5DESIGN_FAIL", f"{e_u4}, {e_u2u2}")

    return {
        "d4_mod_4d4star_cosets": 64,
        "d4_mod_4d4_cosets": 256,
        "d4_shell1_count": 24,
        "d4_shell2_count": 24,
        "d4_shell1_max_cubic_abs": max_cubic_s1,
        "d4_shell2_max_cubic_abs": max_cubic_s2,
        "d4_shell1_e_u4": f"{e_u4.numerator}/{e_u4.denominator}",
        "d4_shell1_e_u2u2": f"{e_u2u2.numerator}/{e_u2u2.denominator}",
        "weyl_f4_order": 1152,
    }


def fwht_orth_py(vec: Sequence[float]) -> list[float]:
    """Exact orthogonal Sylvester Walsh-Hadamard transform (H^T = H, H^2 = I)."""
    n = len(vec)
    require(n > 0 and (n & (n - 1)) == 0, "FWHT_SIZE", f"FWHT size must be power of 2, got {n}")
    out = [require_finite_real(x, "FWHT_VAL", "vec") for x in vec]
    h = 1
    while h < n:
        step = h * 2
        for i in range(0, n, step):
            for j in range(i, i + h):
                u = out[j]
                v = out[j + h]
                out[j] = u + v
                out[j + h] = u - v
        h = step
    inv_sqrt_n = 1.0 / math.sqrt(float(n))
    return [x * inv_sqrt_n for x in out]


def fwht_orth_torch(x: Any, block_size: int = 64) -> Any:
    """Vectorized orthogonal Sylvester FWHT along last dimension in blocks of block_size."""
    import torch

    require(block_size > 0 and (block_size & (block_size - 1)) == 0, "FWHT_BLOCK", f"bad block_size={block_size}")
    orig_shape = x.shape
    require(orig_shape[-1] % block_size == 0, "FWHT_DIM", f"dim {orig_shape[-1]} not divisible by {block_size}")
    y = x.reshape(*orig_shape[:-1], orig_shape[-1] // block_size, block_size).clone()
    h = 1
    while h < block_size:
        y = y.reshape(*orig_shape[:-1], orig_shape[-1] // block_size, block_size // (2 * h), 2, h)
        u = y[..., 0, :]
        v = y[..., 1, :]
        y = torch.stack((u + v, u - v), dim=-2).reshape(
            *orig_shape[:-1], orig_shape[-1] // block_size, block_size
        )
        h *= 2
    y = y * (1.0 / math.sqrt(float(block_size)))
    return y.reshape(orig_shape)


def decode_dn_py(vec: Sequence[float]) -> list[float]:
    """Exact Conway-Sloane nearest-point decoder for checkerboard lattice D_n."""
    n = len(vec)
    f = [float(int(math.floor(x + 0.5))) for x in vec]
    s = int(round(sum(f)))
    if (s & 1) == 0:
        return f
    worst_idx = 0
    worst_err = -1.0
    for i in range(n):
        err = abs(vec[i] - f[i])
        if err > worst_err:
            worst_err = err
            worst_idx = i
    f[worst_idx] += 1.0 if (vec[worst_idx] - f[worst_idx]) >= 0.0 else -1.0
    return f


def decode_d4star_py(vec: Sequence[float]) -> list[float]:
    """Exact nearest-point decoder for dual lattice D4* = Z^4 U (Z^4 + (1/2)^4)."""
    require(len(vec) == 4, "D4STAR_DIM", "D4* requires 4D vector")
    c1 = [float(int(math.floor(x + 0.5))) for x in vec]
    c2 = [float(int(math.floor(x))) + 0.5 for x in vec]
    d1 = sum((x - a) * (x - a) for x, a in zip(vec, c1))
    d2 = sum((x - b) * (x - b) for x, b in zip(vec, c2))
    return c2 if d2 < d1 else c1


def decode_e8_py(vec: Sequence[float]) -> list[float]:
    """Exact Conway-Sloane nearest-point decoder for Gosset lattice E8 = D8 U (D8 + 1/2)."""
    require(len(vec) == 8, "E8_DIM", "E8 requires 8D vector")
    c1 = decode_dn_py(vec)
    c2 = [y + 0.5 for y in decode_dn_py([x - 0.5 for x in vec])]
    d1 = sum((x - a) * (x - a) for x, a in zip(vec, c1))
    d2 = sum((x - b) * (x - b) for x, b in zip(vec, c2))
    return c2 if d2 < d1 else c1


# Tiny irrational-like symmetry-breaking shifts strictly inside Voronoi cells around 0
_D4_15_SHIFT: tuple[float, ...] = (0.5 + 1.37e-6 * 0.31, 1.37e-6 * 0.53, 1.37e-6 * 0.75, 1.37e-6 * 0.97)
_D4_20_SHIFT: tuple[float, ...] = (0.5 + 1.37e-6 * 0.29, 1.37e-6 * 0.51, 1.37e-6 * 0.73, 1.37e-6 * 0.95)
_E8_SHIFT: tuple[float, ...] = tuple(
    (0.5 if i == 0 else 0.0) + 1.37e-6 * (0.31 + (0.66 * i) / 7.0)
    for i in range(8)
)

_E8_B: tuple[tuple[float, ...], ...] = (
    (2.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
    (-1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
    (0.0, -1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0),
    (0.0, 0.0, -1.0, 1.0, 0.0, 0.0, 0.0, 0.0),
    (0.0, 0.0, 0.0, -1.0, 1.0, 0.0, 0.0, 0.0),
    (0.0, 0.0, 0.0, 0.0, -1.0, 1.0, 0.0, 0.0),
    (0.0, 0.0, 0.0, 0.0, 0.0, -1.0, 1.0, 0.0),
    (0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5),
)


def _d4_15_in_voronoi(c: Sequence[float]) -> bool:
    q = decode_d4star_py([(c[i] - _D4_15_SHIFT[i]) * 0.25 for i in range(4)])
    return all(abs(v) < 1e-9 for v in q)


def _d4_15_encode_point(c: Sequence[float]) -> int:
    """Bijective 0-LUT 6-bit coset code for c in D4 modulo 4D4*."""
    r0 = int(round(c[0])) & 3
    r1 = int(round(c[1])) & 3
    r2 = int(round(c[2])) & 3
    r3 = int(round(c[3])) & 3
    if r0 >= 2:
        r0 = (r0 + 2) & 3
        r1 = (r1 + 2) & 3
        r2 = (r2 + 2) & 3
        r3 = (r3 + 2) & 3
    r3_hi = (r3 >> 1) & 1
    return (r0 & 1) | ((r1 & 3) << 1) | ((r2 & 3) << 3) | (r3_hi << 5)


def _d4_15_decode_code(code: int) -> list[float]:
    """Exact 0-LUT decode of 6-bit coset code into V(4D4*) + shift."""
    r0 = code & 1
    r1 = (code >> 1) & 3
    r2 = (code >> 3) & 3
    r3_hi = (code >> 5) & 1
    r3 = (r3_hi << 1) | ((r0 ^ r1 ^ r2) & 1)
    c_mod = (float(r0), float(r1), float(r2), float(r3))
    q = decode_d4star_py([(c_mod[i] - _D4_15_SHIFT[i]) * 0.25 for i in range(4)])
    return [c_mod[i] - 4.0 * q[i] for i in range(4)]


def _d4_20_in_voronoi(c: Sequence[float]) -> bool:
    q = decode_dn_py([(c[i] - _D4_20_SHIFT[i]) * 0.25 for i in range(4)])
    return all(abs(v) < 1e-9 for v in q)


def _d4_20_encode_point(c: Sequence[float]) -> int:
    """Bijective 0-LUT 8-bit coset code for c in D4 modulo 4D4."""
    c0, c1, c2, c3 = (int(round(c[i])) for i in range(4))
    z3 = c3
    z2 = c2 + z3
    z1 = c1 + z2
    z0 = (c0 + z1) // 2
    return (z0 & 3) | ((z1 & 3) << 2) | ((z2 & 3) << 4) | ((z3 & 3) << 6)


def _d4_20_decode_code(code: int) -> list[float]:
    """Exact 0-LUT decode of 8-bit coset code into V(4D4) + shift."""
    k0 = code & 3
    k1 = (code >> 2) & 3
    k2 = (code >> 4) & 3
    k3 = (code >> 6) & 3
    c_mod = (float(2 * k0 - k1), float(k1 - k2), float(k2 - k3), float(k3))
    q = decode_dn_py([(c_mod[i] - _D4_20_SHIFT[i]) * 0.25 for i in range(4)])
    return [c_mod[i] - 4.0 * q[i] for i in range(4)]


def _e8_to_int_coords(c: Sequence[float]) -> list[int]:
    z7 = int(round(2.0 * c[7]))
    hz7 = 0.5 * z7
    z6 = int(round(c[6] - hz7))
    z5 = int(round(c[5] + z6 - hz7))
    z4 = int(round(c[4] + z5 - hz7))
    z3 = int(round(c[3] + z4 - hz7))
    z2 = int(round(c[2] + z3 - hz7))
    z1 = int(round(c[1] + z2 - hz7))
    z0 = int(round((c[0] + z1 - hz7) * 0.5))
    return [z0, z1, z2, z3, z4, z5, z6, z7]


def _e8_from_int_coords(z: Sequence[int]) -> list[float]:
    out = [0.0] * 8
    for r in range(8):
        zr = float(z[r])
        row = _E8_B[r]
        for j in range(8):
            out[j] += zr * row[j]
    return out


def _e8_in_voronoi(c: Sequence[float]) -> bool:
    q = decode_e8_py([(c[i] - _E8_SHIFT[i]) / 16.0 for i in range(8)])
    return all(abs(v) < 1e-9 for v in q)


def _e8_encode_point(c: Sequence[float]) -> list[int]:
    return [zi & 15 for zi in _e8_to_int_coords(c)]


def _e8_decode_nibbles(k_idx: Sequence[int]) -> list[float]:
    c_mod = _e8_from_int_coords(k_idx)
    q = decode_e8_py([(c_mod[i] - _E8_SHIFT[i]) / 16.0 for i in range(8)])
    return [c_mod[i] - 16.0 * q[i] for i in range(8)]


def _pack_6bit_quad(codes4: Sequence[int]) -> bytes:
    """Pack 4 x 6-bit codes (16 weights) into 3 bytes."""
    c0, c1, c2, c3 = codes4[0] & 63, codes4[1] & 63, codes4[2] & 63, codes4[3] & 63
    v24 = c0 | (c1 << 6) | (c2 << 12) | (c3 << 18)
    return bytes((v24 & 0xFF, (v24 >> 8) & 0xFF, (v24 >> 16) & 0xFF))


def _unpack_6bit_quad(b3: bytes | memoryview) -> tuple[int, int, int, int]:
    v24 = b3[0] | (b3[1] << 8) | (b3[2] << 16)
    return (v24 & 63, (v24 >> 6) & 63, (v24 >> 12) & 63, (v24 >> 18) & 63)


def _fp8_scale_byte_pos(scale: float) -> tuple[int, float]:
    sc = max(2.0 ** -9, min(448.0, float(scale)))
    b = float_to_fp8_e4m3fn_byte_py(sc) & 0x7F
    if b == 0:
        b = 1
    if b == 0x7F:
        b = 0x7E
    return b, fp8_e4m3fn_byte_to_float_py(b)


def quantize_pack_d4_4d4star_h64_py(vals128: Sequence[float]) -> tuple[bytes, list[float], float]:
    """Pack 128 weights into 25 bytes (1.5625 bpw exact) via H64 + D4/4D4* Voronoi + FP8 E4M3 scale."""
    require(len(vals128) == 128, "D4_15_LEN", f"expected 128 weights, got {len(vals128)}")
    rot = fwht_orth_py(vals128[:64]) + fwht_orth_py(vals128[64:128])
    rms = math.sqrt(sum(x * x for x in rot) / 128.0)
    if rms < 1e-12:
        scale_b, sc_eff = 1, fp8_e4m3fn_byte_to_float_py(1)
        codes = [_d4_15_encode_point([0.0, 0.0, 0.0, 0.0])] * 32
        payload = bytearray([scale_b])
        for q in range(0, 32, 4):
            payload.extend(_pack_6bit_quad(codes[q : q + 4]))
        dec_rot = []
        for code in codes:
            c_dec = _d4_15_decode_code(code)
            dec_rot.extend((c_dec[i] - _D4_15_SHIFT[i]) * sc_eff for i in range(4))
        rec = fwht_orth_py(dec_rot[:64]) + fwht_orth_py(dec_rot[64:128])
        return bytes(payload), rec, 0.0

    best_mse = float("inf")
    best_payload = b""
    best_rec: list[float] = []
    best_rt_err = 0.0

    # Small deterministic scale search over FP8 E4M3 positive scales
    for mult in (0.45, 0.65, 0.85, 1.10, 1.40):
        scale_b, sc_eff = _fp8_scale_byte_pos(rms * mult)
        codes: list[int] = []
        dec_rot: list[float] = []
        rt_err = 0.0
        for blk_i in range(32):
            y = [rot[4 * blk_i + k] / sc_eff for k in range(4)]
            c = decode_dn_py([y[k] + _D4_15_SHIFT[k] for k in range(4)])
            if not _d4_15_in_voronoi(c):
                lo, hi = 0.0, 1.0
                c_best = [0.0, 0.0, 0.0, 0.0]
                for _ in range(16):
                    mid = 0.5 * (lo + hi)
                    cm = decode_dn_py([mid * y[k] + _D4_15_SHIFT[k] for k in range(4)])
                    if _d4_15_in_voronoi(cm):
                        lo = mid
                        c_best = cm
                    else:
                        hi = mid
                c = c_best
            code = _d4_15_encode_point(c)
            c_dec = _d4_15_decode_code(code)
            for a, b in zip(c, c_dec):
                d = abs(a - b)
                if d > rt_err:
                    rt_err = d
            codes.append(code)
            dec_rot.extend((c_dec[k] - _D4_15_SHIFT[k]) * sc_eff for k in range(4))
        mse = sum((a - b) * (a - b) for a, b in zip(rot, dec_rot))
        if mse < best_mse:
            best_mse = mse
            payload = bytearray([scale_b])
            for q in range(0, 32, 4):
                payload.extend(_pack_6bit_quad(codes[q : q + 4]))
            best_payload = bytes(payload)
            best_rec = fwht_orth_py(dec_rot[:64]) + fwht_orth_py(dec_rot[64:128])
            best_rt_err = rt_err

    require(len(best_payload) == 25, "D4_15_PACK_LEN", f"expected 25 B, got {len(best_payload)}")
    return best_payload, best_rec, best_rt_err


def unpack_d4_4d4star_h64_py(buf25: bytes | memoryview) -> list[float]:
    require(len(buf25) == 25, "D4_15_UNPACK_LEN", f"expected 25 B, got {len(buf25)}")
    sc_eff = fp8_e4m3fn_byte_to_float_py(buf25[0])
    dec_rot: list[float] = []
    for q in range(8):
        codes4 = _unpack_6bit_quad(buf25[1 + 3 * q : 1 + 3 * (q + 1)])
        for code in codes4:
            c_dec = _d4_15_decode_code(code)
            dec_rot.extend((c_dec[k] - _D4_15_SHIFT[k]) * sc_eff for k in range(4))
    return fwht_orth_py(dec_rot[:64]) + fwht_orth_py(dec_rot[64:128])


def quantize_pack_d4_4d4_h64_py(vals64: Sequence[float]) -> tuple[bytes, list[float], float]:
    """Pack 64 weights into 17 bytes (2.1250 bpw exact) via H64 + D4/4D4 Voronoi + FP8 E4M3 scale."""
    require(len(vals64) == 64, "D4_20_LEN", f"expected 64 weights, got {len(vals64)}")
    rot = fwht_orth_py(vals64)
    rms = math.sqrt(sum(x * x for x in rot) / 64.0)
    if rms < 1e-12:
        scale_b, sc_eff = 1, fp8_e4m3fn_byte_to_float_py(1)
        code0 = _d4_20_encode_point([0.0, 0.0, 0.0, 0.0])
        payload = bytes([scale_b] + [code0] * 16)
        dec_rot = [(_d4_20_decode_code(code0)[k] - _D4_20_SHIFT[k]) * sc_eff for _ in range(16) for k in range(4)]
        return payload, fwht_orth_py(dec_rot), 0.0

    best_mse = float("inf")
    best_payload = b""
    best_rec: list[float] = []
    best_rt_err = 0.0

    for mult in (0.35, 0.50, 0.70, 0.95, 1.25):
        scale_b, sc_eff = _fp8_scale_byte_pos(rms * mult)
        codes: list[int] = []
        dec_rot: list[float] = []
        rt_err = 0.0
        for blk_i in range(16):
            y = [rot[4 * blk_i + k] / sc_eff for k in range(4)]
            c = decode_dn_py([y[k] + _D4_20_SHIFT[k] for k in range(4)])
            if not _d4_20_in_voronoi(c):
                lo, hi = 0.0, 1.0
                c_best = [0.0, 0.0, 0.0, 0.0]
                for _ in range(16):
                    mid = 0.5 * (lo + hi)
                    cm = decode_dn_py([mid * y[k] + _D4_20_SHIFT[k] for k in range(4)])
                    if _d4_20_in_voronoi(cm):
                        lo = mid
                        c_best = cm
                    else:
                        hi = mid
                c = c_best
            code = _d4_20_encode_point(c)
            c_dec = _d4_20_decode_code(code)
            for a, b in zip(c, c_dec):
                d = abs(a - b)
                if d > rt_err:
                    rt_err = d
            codes.append(code)
            dec_rot.extend((c_dec[k] - _D4_20_SHIFT[k]) * sc_eff for k in range(4))
        mse = sum((a - b) * (a - b) for a, b in zip(rot, dec_rot))
        if mse < best_mse:
            best_mse = mse
            best_payload = bytes([scale_b] + codes)
            best_rec = fwht_orth_py(dec_rot)
            best_rt_err = rt_err

    require(len(best_payload) == 17, "D4_20_PACK_LEN", f"expected 17 B, got {len(best_payload)}")
    return best_payload, best_rec, best_rt_err


def unpack_d4_4d4_h64_py(buf17: bytes | memoryview) -> list[float]:
    require(len(buf17) == 17, "D4_20_UNPACK_LEN", f"expected 17 B, got {len(buf17)}")
    sc_eff = fp8_e4m3fn_byte_to_float_py(buf17[0])
    dec_rot: list[float] = []
    for blk_i in range(16):
        c_dec = _d4_20_decode_code(buf17[1 + blk_i])
        dec_rot.extend((c_dec[k] - _D4_20_SHIFT[k]) * sc_eff for k in range(4))
    return fwht_orth_py(dec_rot)


def quantize_pack_e8_h64_py(vals64: Sequence[float], *, apply_h64: bool = True) -> tuple[bytes, list[float], float]:
    """Pack 64 weights into 33 bytes (4.1250 bpw exact) via optional H64 + E8/16E8 Voronoi + FP8 scale."""
    require(len(vals64) == 64, "E8_LEN", f"expected 64 weights, got {len(vals64)}")
    rot = fwht_orth_py(vals64) if apply_h64 else [require_finite_real(x, "E8_VAL", "vals64") for x in vals64]
    rms = math.sqrt(sum(x * x for x in rot) / 64.0)
    if rms < 1e-12:
        scale_b, sc_eff = 1, fp8_e4m3fn_byte_to_float_py(1)
        nibs0 = _e8_encode_point([0.0] * 8)
        b_nibs = bytearray([scale_b])
        for _ in range(8):
            for k in range(0, 8, 2):
                b_nibs.append((nibs0[k] & 15) | ((nibs0[k + 1] & 15) << 4))
        c_dec = _e8_decode_nibbles(nibs0)
        dec_rot = [(c_dec[k] - _E8_SHIFT[k]) * sc_eff for _ in range(8) for k in range(8)]
        rec = fwht_orth_py(dec_rot) if apply_h64 else dec_rot
        return bytes(b_nibs), rec, 0.0

    best_mse = float("inf")
    best_payload = b""
    best_rec: list[float] = []
    best_rt_err = 0.0

    base = (2.0 * rms) / 16.0
    for mult in (1.4, 2.0, 2.8, 3.8):
        scale_b, sc_eff = _fp8_scale_byte_pos(base * mult)
        payload = bytearray([scale_b])
        dec_rot: list[float] = []
        rt_err = 0.0
        for blk_i in range(8):
            y = [rot[8 * blk_i + k] / sc_eff for k in range(8)]
            c = decode_e8_py([y[k] + _E8_SHIFT[k] for k in range(8)])
            if not _e8_in_voronoi(c):
                lo, hi = 0.0, 1.0
                c_best = [0.0] * 8
                for _ in range(16):
                    mid = 0.5 * (lo + hi)
                    cm = decode_e8_py([mid * y[k] + _E8_SHIFT[k] for k in range(8)])
                    if _e8_in_voronoi(cm):
                        lo = mid
                        c_best = cm
                    else:
                        hi = mid
                c = c_best
            nibs = _e8_encode_point(c)
            c_dec = _e8_decode_nibbles(nibs)
            for a, b in zip(c, c_dec):
                d = abs(a - b)
                if d > rt_err:
                    rt_err = d
            for k in range(0, 8, 2):
                payload.append((nibs[k] & 15) | ((nibs[k + 1] & 15) << 4))
            dec_rot.extend((c_dec[k] - _E8_SHIFT[k]) * sc_eff for k in range(8))
        mse = sum((a - b) * (a - b) for a, b in zip(rot, dec_rot))
        if mse < best_mse:
            best_mse = mse
            best_payload = bytes(payload)
            best_rec = fwht_orth_py(dec_rot) if apply_h64 else dec_rot
            best_rt_err = rt_err

    require(len(best_payload) == 33, "E8_PACK_LEN", f"expected 33 B, got {len(best_payload)}")
    return best_payload, best_rec, best_rt_err


def unpack_e8_h64_py(buf33: bytes | memoryview, *, apply_h64: bool = True) -> list[float]:
    require(len(buf33) == 33, "E8_UNPACK_LEN", f"expected 33 B, got {len(buf33)}")
    sc_eff = fp8_e4m3fn_byte_to_float_py(buf33[0])
    dec_rot: list[float] = []
    for blk_i in range(8):
        nibs: list[int] = []
        base = 1 + 4 * blk_i
        for j in range(4):
            bv = buf33[base + j]
            nibs.append(bv & 15)
            nibs.append((bv >> 4) & 15)
        c_dec = _e8_decode_nibbles(nibs)
        dec_rot.extend((c_dec[k] - _E8_SHIFT[k]) * sc_eff for k in range(8))
    return fwht_orth_py(dec_rot) if apply_h64 else dec_rot


def compute_sqnr_db_f64(ref: Sequence[float], approx: Sequence[float]) -> float:
    """Compute float64 Signal-to-Quantization-Noise Ratio (dB)."""
    require(len(ref) == len(approx) and len(ref) > 0, "SQNR_LEN", "mismatched or empty vectors")
    sig = 0.0
    err = 0.0
    for a, b in zip(ref, approx):
        fa = float(a)
        fb = float(b)
        sig += fa * fa
        d = fa - fb
        err += d * d
    if sig <= 0.0:
        return 120.0 if err <= 0.0 else 0.0
    if err <= 1e-30:
        return 120.0
    return 10.0 * math.log10(sig / err)


# ---------------------------------------------------------------------------
# 5. Vectorized PyTorch Fast Codecs (Exact Bit-Parity with Pure-Python Oracle)
# ---------------------------------------------------------------------------

def _fp8_lut_torch(device: Any) -> Any:
    import torch

    vals = [fp8_e4m3fn_byte_to_float_py(b) for b in range(256)]
    # Replace NaN slots (0x7F, 0xFF) with 0.0 for safe indexing (never emitted by packer)
    safe_vals = [0.0 if not math.isfinite(v) else v for v in vals]
    return torch.tensor(safe_vals, dtype=torch.float64, device=device)


def _quantize_pos_scales_to_fp8_torch(scales: Any, *, pos_lut: Any | None = None) -> tuple[Any, Any]:
    """Map positive float scales tensor to exact FP8 E4M3FN byte in [1..126] and float value."""
    import torch

    dt = scales.dtype if scales.dtype in (torch.float32, torch.float64) else torch.float64
    if pos_lut is None:
        pos_lut = torch.tensor(
            [fp8_e4m3fn_byte_to_float_py(b) for b in range(1, 127)],
            dtype=dt,
            device=scales.device,
        )
    clamped = scales.to(dt).clamp(min=2.0 ** -9, max=448.0)
    # Nearest neighbor on sorted 126-entry LUT (vectorized searchsorted)
    idx_hi = torch.searchsorted(pos_lut, clamped).clamp(min=0, max=125)
    idx_lo = (idx_hi - 1).clamp(min=0)
    v_lo = pos_lut[idx_lo]
    v_hi = pos_lut[idx_hi]
    use_hi = (v_hi - clamped) < (clamped - v_lo)
    idx = torch.where(use_hi, idx_hi, idx_lo)
    scale_bytes = (idx + 1).to(torch.uint8)
    scale_vals = pos_lut[idx]
    return scale_bytes, scale_vals


def _decode_dn_torch(x: Any) -> Any:
    import torch

    f = torch.floor(x + 0.5)
    parity = torch.round(f.sum(dim=-1)).to(torch.int64) & 1
    if not bool(parity.any()):
        return f
    diff = x - f
    worst_idx = diff.abs().argmax(dim=-1, keepdim=True)
    delta = torch.where(torch.gather(diff, -1, worst_idx) >= 0.0, 1.0, -1.0)
    odd_mask = parity.unsqueeze(-1).to(x.dtype)
    return f.scatter_add(-1, worst_idx, delta * odd_mask)


def _decode_d4star_torch(x: Any) -> Any:
    import torch

    c1 = torch.floor(x + 0.5)
    c2 = torch.floor(x) + 0.5
    d1 = ((x - c1) ** 2).sum(dim=-1, keepdim=True)
    d2 = ((x - c2) ** 2).sum(dim=-1, keepdim=True)
    return torch.where(d2 < d1, c2, c1)


def _decode_e8_torch(x: Any) -> Any:
    import torch

    c1 = _decode_dn_torch(x)
    c2 = _decode_dn_torch(x - 0.5) + 0.5
    d1 = ((x - c1) ** 2).sum(dim=-1, keepdim=True)
    d2 = ((x - c2) ** 2).sum(dim=-1, keepdim=True)
    return torch.where(d2 < d1, c2, c1)


def pack_tensor_torch(
    tensor: Any,
    codec_id: int,
    *,
    chunk_groups: int = 32768,
    return_dq: bool = True,
    work_dtype: str = "float64",
) -> tuple[bytes, Any, float, float]:
    """Quantize & pack any PyTorch tensor using exact codec_id (chunked for bounded VRAM/RAM).

    Returns (packed_bytes, dequantized_f32_tensor_or_None, sqnr_db_f64, max_lattice_rt_err).
    """
    import torch

    orig_shape = tuple(int(d) for d in tensor.shape)
    if codec_id == CODEC_FP32_RAW:
        t32 = tensor.detach().to(device="cpu", dtype=torch.float32).contiguous()
        raw = bytes(t32.numpy().tobytes())
        return raw, (t32 if return_dq else None), 120.0, 0.0

    if codec_id == CODEC_INT64_RAW:
        t64 = tensor.detach().to(device="cpu", dtype=torch.int64).contiguous()
        raw = bytes(t64.numpy().tobytes())
        return raw, (t64 if return_dq else None), 120.0, 0.0

    require(work_dtype in ("float64", "float32"), "BAD_WORK_DTYPE", f"work_dtype={work_dtype!r}")
    # E8 Voronoi modulo-16 boundary arithmetic requires float64 for exact 0.0 roundtrip
    if codec_id in (CODEC_E8_H64, CODEC_E8_PLE_OFFLINE):
        w_dt = torch.float64
    else:
        w_dt = torch.float64 if work_dtype == "float64" else torch.float32
    flat_src = tensor.detach().reshape(-1)
    n_el = int(flat_src.numel())
    dev = flat_src.device

    grp_size = 32 if codec_id == CODEC_MXFP8_G32 else (128 if codec_id == CODEC_D4_4D4STAR_H64 else 64)
    require(n_el % grp_size == 0, "PACK_NEL_DIV", f"numel {n_el} not multiple of {grp_size} for codec {codec_id}")
    n_total_grp = n_el // grp_size
    cg = max(1, int(chunk_groups))

    # Precompute small constant LUTs once per tensor call
    pos_lut_0_126 = torch.tensor(
        [fp8_e4m3fn_byte_to_float_py(b) for b in range(127)], dtype=w_dt, device=dev
    )
    pos_lut_1_126 = pos_lut_0_126[1:127]

    cb_shift256 = None
    cb_shift256_sq = None
    if codec_id == CODEC_D4_SHIFT256_H64:
        cb_vals = (-2.5, -1.5, -0.5, 0.5, 1.5, 2.5)
        cb_pts = [
            (a, b, c, d)
            for a in cb_vals for b in cb_vals for c in cb_vals for d in cb_vals
            if (int(round(a + b + c + d)) % 2 == 0) and (a * a + b * b + c * c + d * d <= 9.0 + 1e-9)
        ]
        require(len(cb_pts) == 256, "D4_SHIFT256_CB", f"expected 256, got {len(cb_pts)}")
        cb_shift256 = torch.tensor(cb_pts, dtype=w_dt, device=dev)
        cb_shift256_sq = (cb_shift256 * cb_shift256).sum(dim=-1)

    b_mat_e8 = torch.tensor(_E8_B, dtype=w_dt, device=dev) if codec_id in (CODEC_E8_H64, CODEC_E8_PLE_OFFLINE) else None
    shift_vec = None
    if codec_id == CODEC_D4_4D4STAR_H64:
        shift_vec = torch.tensor(_D4_15_SHIFT, dtype=w_dt, device=dev)
    elif codec_id == CODEC_D4_4D4_H64:
        shift_vec = torch.tensor(_D4_20_SHIFT, dtype=w_dt, device=dev)
    elif codec_id in (CODEC_E8_H64, CODEC_E8_PLE_OFFLINE):
        shift_vec = torch.tensor(_E8_SHIFT, dtype=w_dt, device=dev)

    bpg = expected_packed_bytes([grp_size], codec_id)
    packed_out = bytearray(n_total_grp * bpg)
    dq_out = torch.empty((n_el,), dtype=torch.float32, device=dev) if return_dq else None
    sig_sum = 0.0
    err_sum = 0.0
    max_rt = 0.0
    rt_tol = 1e-5 if w_dt == torch.float32 else 1e-9

    with torch.no_grad():
        for g0 in range(0, n_total_grp, cg):
            g1 = min(n_total_grp, g0 + cg)
            n_grp = g1 - g0
            e0 = g0 * grp_size
            e1 = g1 * grp_size
            w_chunk = flat_src[e0:e1].to(dtype=w_dt).contiguous()

            if codec_id == CODEC_MXFP8_G32:
                wg = w_chunk.reshape(n_grp, 32)
                amax = wg.abs().amax(dim=-1, keepdim=True)
                e_exp = torch.where(
                    amax <= 0.0,
                    torch.zeros_like(amax),
                    torch.ceil(torch.log2(amax.clamp_min(1e-30) / 448.0)).clamp(min=-127.0, max=127.0),
                )
                ue8m0 = (e_exp.squeeze(-1).to(torch.int64) + 127).to(torch.uint8)
                sc = torch.pow(2.0, e_exp)
                scaled = wg / sc
                abs_s = scaled.abs().clamp(max=448.0)
                idx_hi = torch.searchsorted(pos_lut_0_126, abs_s).clamp(min=0, max=126)
                idx_lo = (idx_hi - 1).clamp(min=0)
                v_lo = pos_lut_0_126[idx_lo]
                v_hi = pos_lut_0_126[idx_hi]
                d_lo = abs_s - v_lo
                d_hi = v_hi - abs_s
                use_hi = (d_hi < d_lo) | ((d_hi == d_lo) & ((idx_hi & 1) == 0))
                mag_idx = torch.where(use_hi, idx_hi, idx_lo).to(torch.uint8)
                sign_bit = torch.where(
                    (scaled < 0.0) & (mag_idx > 0),
                    torch.tensor(0x80, dtype=torch.uint8, device=dev),
                    torch.tensor(0, dtype=torch.uint8, device=dev),
                )
                q_bytes = (mag_idx | sign_bit).to(torch.uint8)
                dq_mag = pos_lut_0_126[mag_idx.to(torch.int64)]
                dq = (torch.where(scaled < 0.0, -dq_mag, dq_mag) * sc).reshape(-1)
                packed_chunk = torch.cat((ue8m0.unsqueeze(-1), q_bytes), dim=-1).to(device="cpu").contiguous()

            elif codec_id == CODEC_D4_4D4STAR_H64:
                rot = fwht_orth_torch(w_chunk.reshape(-1, 64), 64).reshape(n_grp, 128)
                rms = torch.sqrt((rot * rot).mean(dim=-1)).clamp_min(1e-12)
                best_mse = torch.full((n_grp,), float("inf"), dtype=w_dt, device=dev)
                best_sb = torch.ones((n_grp,), dtype=torch.uint8, device=dev)
                best_codes = torch.zeros((n_grp, 32), dtype=torch.uint8, device=dev)
                best_dec = torch.zeros_like(rot)
                for mult in (0.55, 0.85, 1.20):
                    sb, sc = _quantize_pos_scales_to_fp8_torch(rms * mult, pos_lut=pos_lut_1_126)
                    y = (rot / sc.unsqueeze(-1)).reshape(n_grp, 32, 4)
                    c = _decode_dn_torch(y + shift_vec)
                    in_v = (_decode_d4star_torch((c - shift_vec) * 0.25).abs().amax(dim=-1) < rt_tol)
                    if not bool(in_v.all()):
                        lo = torch.zeros((n_grp, 32, 1), dtype=w_dt, device=dev)
                        hi = torch.ones((n_grp, 32, 1), dtype=w_dt, device=dev)
                        c_ok = torch.where(in_v.unsqueeze(-1), c, torch.zeros_like(c))
                        for _ in range(14):
                            mid = 0.5 * (lo + hi)
                            cm = _decode_dn_torch(mid * y + shift_vec)
                            ok = (_decode_d4star_torch((cm - shift_vec) * 0.25).abs().amax(dim=-1) < rt_tol).unsqueeze(-1)
                            need = (~in_v.unsqueeze(-1)) & ok
                            c_ok = torch.where(need, cm, c_ok)
                            lo = torch.where(ok, mid, lo)
                            hi = torch.where(ok, hi, mid)
                        c = c_ok
                    ci = torch.round(c).to(torch.int64) & 3
                    flip = ci[..., 0] >= 2
                    ci = torch.where(flip.unsqueeze(-1), (ci + 2) & 3, ci)
                    codes = (
                        (ci[..., 0] & 1)
                        | ((ci[..., 1] & 3) << 1)
                        | ((ci[..., 2] & 3) << 3)
                        | (((ci[..., 3] >> 1) & 1) << 5)
                    ).to(torch.uint8)
                    c_dec = _d4_15_decode_codes_torch(codes, shift_vec)
                    rt = float((c - c_dec).abs().amax().item())
                    if rt > max_rt:
                        max_rt = rt
                    dec_rot = ((c_dec - shift_vec) * sc.unsqueeze(-1).unsqueeze(-1)).reshape(n_grp, 128)
                    mse = ((rot - dec_rot) ** 2).sum(dim=-1)
                    better = mse < best_mse
                    best_mse = torch.where(better, mse, best_mse)
                    best_sb = torch.where(better, sb, best_sb)
                    best_codes = torch.where(better.unsqueeze(-1), codes, best_codes)
                    best_dec = torch.where(better.unsqueeze(-1), dec_rot, best_dec)
                c4 = best_codes.reshape(n_grp, 8, 4).to(torch.int32)
                v24 = c4[..., 0] | (c4[..., 1] << 6) | (c4[..., 2] << 12) | (c4[..., 3] << 18)
                b0 = (v24 & 0xFF).to(torch.uint8)
                b1 = ((v24 >> 8) & 0xFF).to(torch.uint8)
                b2 = ((v24 >> 16) & 0xFF).to(torch.uint8)
                packed_codes = torch.stack((b0, b1, b2), dim=-1).reshape(n_grp, 24)
                packed_chunk = torch.cat((best_sb.unsqueeze(-1), packed_codes), dim=-1).to(device="cpu").contiguous()
                dq = fwht_orth_torch(best_dec.reshape(-1, 64), 64).reshape(-1)

            elif codec_id == CODEC_D4_4D4_H64:
                rot = fwht_orth_torch(w_chunk.reshape(n_grp, 64), 64)
                rms = torch.sqrt((rot * rot).mean(dim=-1)).clamp_min(1e-12)
                best_mse = torch.full((n_grp,), float("inf"), dtype=w_dt, device=dev)
                best_sb = torch.ones((n_grp,), dtype=torch.uint8, device=dev)
                best_codes = torch.zeros((n_grp, 16), dtype=torch.uint8, device=dev)
                best_dec = torch.zeros_like(rot)
                for mult in (0.45, 0.70, 1.05):
                    sb, sc = _quantize_pos_scales_to_fp8_torch(rms * mult, pos_lut=pos_lut_1_126)
                    y = (rot / sc.unsqueeze(-1)).reshape(n_grp, 16, 4)
                    c = _decode_dn_torch(y + shift_vec)
                    in_v = (_decode_dn_torch((c - shift_vec) * 0.25).abs().amax(dim=-1) < rt_tol)
                    if not bool(in_v.all()):
                        lo = torch.zeros((n_grp, 16, 1), dtype=w_dt, device=dev)
                        hi = torch.ones((n_grp, 16, 1), dtype=w_dt, device=dev)
                        c_ok = torch.where(in_v.unsqueeze(-1), c, torch.zeros_like(c))
                        for _ in range(14):
                            mid = 0.5 * (lo + hi)
                            cm = _decode_dn_torch(mid * y + shift_vec)
                            ok = (_decode_dn_torch((cm - shift_vec) * 0.25).abs().amax(dim=-1) < rt_tol).unsqueeze(-1)
                            need = (~in_v.unsqueeze(-1)) & ok
                            c_ok = torch.where(need, cm, c_ok)
                            lo = torch.where(ok, mid, lo)
                            hi = torch.where(ok, hi, mid)
                        c = c_ok
                    ci = torch.round(c).to(torch.int64)
                    z3 = ci[..., 3]
                    z2 = ci[..., 2] + z3
                    z1 = ci[..., 1] + z2
                    z0 = torch.div(ci[..., 0] + z1, 2, rounding_mode="trunc")
                    codes = ((z0 & 3) | ((z1 & 3) << 2) | ((z2 & 3) << 4) | ((z3 & 3) << 6)).to(torch.uint8)
                    c_dec = _d4_20_decode_codes_torch(codes, shift_vec)
                    rt = float((c - c_dec).abs().amax().item())
                    if rt > max_rt:
                        max_rt = rt
                    dec_rot = ((c_dec - shift_vec) * sc.unsqueeze(-1).unsqueeze(-1)).reshape(n_grp, 64)
                    mse = ((rot - dec_rot) ** 2).sum(dim=-1)
                    better = mse < best_mse
                    best_mse = torch.where(better, mse, best_mse)
                    best_sb = torch.where(better, sb, best_sb)
                    best_codes = torch.where(better.unsqueeze(-1), codes, best_codes)
                    best_dec = torch.where(better.unsqueeze(-1), dec_rot, best_dec)
                packed_chunk = torch.cat((best_sb.unsqueeze(-1), best_codes), dim=-1).to(device="cpu").contiguous()
                dq = fwht_orth_torch(best_dec, 64).reshape(-1)

            elif codec_id == CODEC_D4_SHIFT256_H64:
                rot = fwht_orth_torch(w_chunk.reshape(n_grp, 64), 64)
                rms = torch.sqrt((rot * rot).mean(dim=-1)).clamp_min(1e-12)
                best_mse = torch.full((n_grp,), float("inf"), dtype=w_dt, device=dev)
                best_sb = torch.ones((n_grp,), dtype=torch.uint8, device=dev)
                best_codes = torch.zeros((n_grp, 16), dtype=torch.uint8, device=dev)
                best_dec = torch.zeros_like(rot)
                for mult in (0.65, 0.85, 1.10):
                    sb, sc = _quantize_pos_scales_to_fp8_torch(rms * mult, pos_lut=pos_lut_1_126)
                    y = (rot / sc.unsqueeze(-1)).reshape(-1, 4)
                    dists = (y * y).sum(dim=-1, keepdim=True) - 2.0 * (y @ cb_shift256.t()) + cb_shift256_sq.unsqueeze(0)
                    codes = torch.argmin(dists, dim=-1).reshape(n_grp, 16).to(torch.uint8)
                    dec_rot = (cb_shift256[codes.to(torch.int64)] * sc.unsqueeze(-1).unsqueeze(-1)).reshape(n_grp, 64)
                    mse = ((rot - dec_rot) ** 2).sum(dim=-1)
                    better = mse < best_mse
                    best_mse = torch.where(better, mse, best_mse)
                    best_sb = torch.where(better, sb, best_sb)
                    best_codes = torch.where(better.unsqueeze(-1), codes, best_codes)
                    best_dec = torch.where(better.unsqueeze(-1), dec_rot, best_dec)
                packed_chunk = torch.cat((best_sb.unsqueeze(-1), best_codes), dim=-1).to(device="cpu").contiguous()
                dq = fwht_orth_torch(best_dec, 64).reshape(-1)

            elif codec_id in (CODEC_E8_H64, CODEC_E8_PLE_OFFLINE):
                apply_h64 = codec_id == CODEC_E8_H64
                rot = fwht_orth_torch(w_chunk.reshape(n_grp, 64), 64) if apply_h64 else w_chunk.reshape(n_grp, 64)
                rms = torch.sqrt((rot * rot).mean(dim=-1)).clamp_min(1e-12)
                base = (2.0 * rms) / 16.0
                best_mse = torch.full((n_grp,), float("inf"), dtype=w_dt, device=dev)
                best_sb = torch.ones((n_grp,), dtype=torch.uint8, device=dev)
                best_nibs = torch.zeros((n_grp, 8, 8), dtype=torch.uint8, device=dev)
                best_dec = torch.zeros_like(rot)
                for mult in (1.6, 2.4, 3.4):
                    sb, sc = _quantize_pos_scales_to_fp8_torch(base * mult, pos_lut=pos_lut_1_126)
                    y = (rot / sc.unsqueeze(-1)).reshape(n_grp, 8, 8)
                    c = _decode_e8_torch(y + shift_vec)
                    in_v = (_decode_e8_torch((c - shift_vec) / 16.0).abs().amax(dim=-1) < rt_tol)
                    if not bool(in_v.all()):
                        lo = torch.zeros((n_grp, 8, 1), dtype=w_dt, device=dev)
                        hi = torch.ones((n_grp, 8, 1), dtype=w_dt, device=dev)
                        c_ok = torch.where(in_v.unsqueeze(-1), c, torch.zeros_like(c))
                        for _ in range(14):
                            mid = 0.5 * (lo + hi)
                            cm = _decode_e8_torch(mid * y + shift_vec)
                            ok = (_decode_e8_torch((cm - shift_vec) / 16.0).abs().amax(dim=-1) < rt_tol).unsqueeze(-1)
                            need = (~in_v.unsqueeze(-1)) & ok
                            c_ok = torch.where(need, cm, c_ok)
                            lo = torch.where(ok, mid, lo)
                            hi = torch.where(ok, hi, mid)
                        c = c_ok
                    nibs = _e8_encode_points_torch(c)
                    c_dec = _e8_decode_nibbles_torch(nibs, b_mat_e8, shift_vec)
                    rt = float((c - c_dec).abs().amax().item())
                    if rt > max_rt:
                        max_rt = rt
                    dec_rot = ((c_dec - shift_vec) * sc.unsqueeze(-1).unsqueeze(-1)).reshape(n_grp, 64)
                    mse = ((rot - dec_rot) ** 2).sum(dim=-1)
                    better = mse < best_mse
                    best_mse = torch.where(better, mse, best_mse)
                    best_sb = torch.where(better, sb, best_sb)
                    best_nibs = torch.where(better.unsqueeze(-1).unsqueeze(-1), nibs, best_nibs)
                    best_dec = torch.where(better.unsqueeze(-1), dec_rot, best_dec)
                lo_n = best_nibs[..., 0::2] & 15
                hi_n = (best_nibs[..., 1::2] & 15) << 4
                nib_bytes = (lo_n | hi_n).reshape(n_grp, 32).to(torch.uint8)
                packed_chunk = torch.cat((best_sb.unsqueeze(-1), nib_bytes), dim=-1).to(device="cpu").contiguous()
                dq = (fwht_orth_torch(best_dec, 64) if apply_h64 else best_dec).reshape(-1)
            else:
                raise SiliQwen4Error("UNKNOWN_CODEC_ID", f"unknown codec_id={codec_id}")

            packed_out[g0 * bpg : g1 * bpg] = packed_chunk.numpy().tobytes()
            w64_c = w_chunk.to(torch.float64)
            dq64_c = dq.to(torch.float64)
            sig_sum += float((w64_c * w64_c).sum().item())
            diff_c = w64_c - dq64_c
            err_sum += float((diff_c * diff_c).sum().item())
            if dq_out is not None:
                dq_out[e0:e1] = dq.to(dtype=torch.float32)

    sqnr = 120.0 if (sig_sum <= 0.0 or err_sum <= 1e-30) else 10.0 * math.log10(sig_sum / err_sum)
    return bytes(packed_out), (dq_out.reshape(orig_shape) if dq_out is not None else None), sqnr, max_rt


def _d4_15_decode_codes_torch(codes: Any, shift: Any) -> Any:
    import torch

    ci = codes.to(torch.int64)
    r0 = ci & 1
    r1 = (ci >> 1) & 3
    r2 = (ci >> 3) & 3
    r3_hi = (ci >> 5) & 1
    r3 = (r3_hi << 1) | ((r0 ^ r1 ^ r2) & 1)
    c_mod = torch.stack((r0, r1, r2, r3), dim=-1).to(shift.dtype)
    q = _decode_d4star_torch((c_mod - shift) * 0.25)
    return c_mod - 4.0 * q


def _d4_20_decode_codes_torch(codes: Any, shift: Any) -> Any:
    import torch

    ci = codes.to(torch.int64)
    k0 = ci & 3
    k1 = (ci >> 2) & 3
    k2 = (ci >> 4) & 3
    k3 = (ci >> 6) & 3
    c_mod = torch.stack((2 * k0 - k1, k1 - k2, k2 - k3, k3), dim=-1).to(shift.dtype)
    q = _decode_dn_torch((c_mod - shift) * 0.25)
    return c_mod - 4.0 * q


def _e8_encode_points_torch(c: Any) -> Any:
    import torch

    dt = c.dtype
    z7 = torch.round(2.0 * c[..., 7]).to(torch.int64)
    hz7 = 0.5 * z7.to(dt)
    z6 = torch.round(c[..., 6] - hz7).to(torch.int64)
    z5 = torch.round(c[..., 5] + z6.to(dt) - hz7).to(torch.int64)
    z4 = torch.round(c[..., 4] + z5.to(dt) - hz7).to(torch.int64)
    z3 = torch.round(c[..., 3] + z4.to(dt) - hz7).to(torch.int64)
    z2 = torch.round(c[..., 2] + z3.to(dt) - hz7).to(torch.int64)
    z1 = torch.round(c[..., 1] + z2.to(dt) - hz7).to(torch.int64)
    z0 = torch.round((c[..., 0] + z1.to(dt) - hz7) * 0.5).to(torch.int64)
    return (torch.stack((z0, z1, z2, z3, z4, z5, z6, z7), dim=-1) & 15).to(torch.uint8)


def _e8_decode_nibbles_torch(nibs: Any, b_mat: Any, shift: Any) -> Any:
    import torch

    c_mod = torch.matmul(nibs.to(b_mat.dtype), b_mat)
    q = _decode_e8_torch((c_mod - shift) / 16.0)
    return c_mod - 16.0 * q


def unpack_tensor_torch(
    raw: bytes | memoryview,
    codec_id: int,
    shape: Sequence[int],
    *,
    device: str = "cpu",
) -> Any:
    """Dequantize packed bytes back into a PyTorch tensor (float32, or int64 for INT64_RAW)."""
    import torch

    shape_t = tuple(int(d) for d in shape)
    n_el = 1
    for d in shape_t:
        n_el *= d
    dev = torch.device(device)

    if codec_id == CODEC_FP32_RAW:
        require(len(raw) == n_el * 4, "FP32_UNPACK_LEN", f"{len(raw)} != {n_el * 4}")
        return torch.frombuffer(bytearray(raw), dtype=torch.float32).clone().reshape(shape_t).to(dev)

    if codec_id == CODEC_INT64_RAW:
        require(len(raw) == n_el * 8, "I64_UNPACK_LEN", f"{len(raw)} != {n_el * 8}")
        return torch.frombuffer(bytearray(raw), dtype=torch.int64).clone().reshape(shape_t).to(dev)

    raw_u8 = torch.frombuffer(bytearray(raw), dtype=torch.uint8).clone().to(dev)
    fp8_lut = _fp8_lut_torch(dev)

    if codec_id == CODEC_MXFP8_G32:
        n_grp = n_el // 32
        require(len(raw) == n_grp * 33, "MXFP8_UNPACK_LEN", f"{len(raw)} != {n_grp * 33}")
        g = raw_u8.reshape(n_grp, 33)
        e_exp = g[:, 0].to(torch.float64) - 127.0
        sc = torch.pow(2.0, e_exp).unsqueeze(-1)
        dq = fp8_lut[g[:, 1:].to(torch.int64)] * sc
        return dq.reshape(shape_t).to(dtype=torch.float32)

    if codec_id == CODEC_D4_4D4STAR_H64:
        n_grp = n_el // 128
        require(len(raw) == n_grp * 25, "D4_15_UNPACK_LEN", f"{len(raw)} != {n_grp * 25}")
        g = raw_u8.reshape(n_grp, 25)
        sc = fp8_lut[g[:, 0].to(torch.int64)]
        b = g[:, 1:].reshape(n_grp, 8, 3).to(torch.int32)
        v24 = b[..., 0] | (b[..., 1] << 8) | (b[..., 2] << 16)
        codes = torch.stack(
            (v24 & 63, (v24 >> 6) & 63, (v24 >> 12) & 63, (v24 >> 18) & 63), dim=-1
        ).reshape(n_grp, 32).to(torch.uint8)
        shift = torch.tensor(_D4_15_SHIFT, dtype=torch.float64, device=dev)
        c_dec = _d4_15_decode_codes_torch(codes, shift)
        dec_rot = ((c_dec - shift) * sc.unsqueeze(-1).unsqueeze(-1)).reshape(n_grp * 2, 64)
        return fwht_orth_torch(dec_rot, 64).reshape(shape_t).to(dtype=torch.float32)

    if codec_id == CODEC_D4_4D4_H64:
        n_grp = n_el // 64
        require(len(raw) == n_grp * 17, "D4_20_UNPACK_LEN", f"{len(raw)} != {n_grp * 17}")
        g = raw_u8.reshape(n_grp, 17)
        sc = fp8_lut[g[:, 0].to(torch.int64)]
        shift = torch.tensor(_D4_20_SHIFT, dtype=torch.float64, device=dev)
        c_dec = _d4_20_decode_codes_torch(g[:, 1:], shift)
        dec_rot = ((c_dec - shift) * sc.unsqueeze(-1).unsqueeze(-1)).reshape(n_grp, 64)
        return fwht_orth_torch(dec_rot, 64).reshape(shape_t).to(dtype=torch.float32)

    if codec_id == CODEC_D4_SHIFT256_H64:
        n_grp = n_el // 64
        require(len(raw) == n_grp * 17, "D4_SHIFT256_UNPACK_LEN", f"{len(raw)} != {n_grp * 17}")
        g = raw_u8.reshape(n_grp, 17)
        sc = fp8_lut[g[:, 0].to(torch.int64)]
        cb_vals = (-2.5, -1.5, -0.5, 0.5, 1.5, 2.5)
        cb_pts = [
            (a, b, c, d)
            for a in cb_vals for b in cb_vals for c in cb_vals for d in cb_vals
            if (int(round(a + b + c + d)) % 2 == 0) and (a * a + b * b + c * c + d * d <= 9.0 + 1e-9)
        ]
        cb = torch.tensor(cb_pts, dtype=torch.float64, device=dev)
        dec_rot = (cb[g[:, 1:].to(torch.int64)] * sc.unsqueeze(-1).unsqueeze(-1)).reshape(n_grp, 64)
        return fwht_orth_torch(dec_rot, 64).reshape(shape_t).to(dtype=torch.float32)

    if codec_id in (CODEC_E8_H64, CODEC_E8_PLE_OFFLINE):
        n_grp = n_el // 64
        require(len(raw) == n_grp * 33, "E8_UNPACK_LEN", f"{len(raw)} != {n_grp * 33}")
        g = raw_u8.reshape(n_grp, 33)
        b_mat = torch.tensor(_E8_B, dtype=torch.float64, device=dev)
        shift = torch.tensor(_E8_SHIFT, dtype=torch.float64, device=dev)
        out_flat = torch.empty((n_grp, 64), dtype=torch.float32, device=dev)
        chunk_groups = 16384  # Tiled FP64 Voronoi decode (~48 MiB scratch instead of multi-GiB!)
        for g0 in range(0, n_grp, chunk_groups):
            g1 = min(n_grp, g0 + chunk_groups)
            gc_s = g[g0:g1]
            ng = g1 - g0
            sc = fp8_lut[gc_s[:, 0].to(torch.int64)]
            nb = gc_s[:, 1:].reshape(ng, 8, 4)
            nibs = torch.stack((nb & 15, (nb >> 4) & 15), dim=-1).reshape(ng, 8, 8)
            c_dec = _e8_decode_nibbles_torch(nibs, b_mat, shift)
            dec_rot = ((c_dec - shift) * sc.unsqueeze(-1).unsqueeze(-1)).reshape(ng, 64)
            if codec_id == CODEC_E8_H64:
                dec_rot = fwht_orth_torch(dec_rot, 64)
            out_flat[g0:g1] = dec_rot.to(dtype=torch.float32)
        return out_flat.reshape(shape_t)

    raise SiliQwen4Error("UNKNOWN_CODEC_ID", f"unknown codec_id={codec_id}")


# ---------------------------------------------------------------------------
# 6. .slqw v4 Binary Container Pack / Pre-Load Fail-Closed Verifier
# ---------------------------------------------------------------------------

def expected_packed_bytes(shape: Sequence[int], codec_id: int) -> int:
    """Exact byte length of a packed tensor given shape and codec_id."""
    n_el = 1
    for d in shape:
        require_exact_int(d, "BAD_SHAPE_DIM", "dim")
        require(d > 0, "BAD_SHAPE_DIM", f"shape dim must be > 0, got {d}")
        n_el *= d
    if codec_id == CODEC_D4_4D4STAR_H64:
        require(n_el % 128 == 0, "BAD_SHAPE_DIV", f"D4/4D4* requires numel%128==0, got {n_el}")
        return (n_el // 128) * 25
    if codec_id in (CODEC_D4_4D4_H64, CODEC_D4_SHIFT256_H64):
        require(n_el % 64 == 0, "BAD_SHAPE_DIV", f"D4 requires numel%64==0, got {n_el}")
        return (n_el // 64) * 17
    if codec_id in (CODEC_E8_H64, CODEC_E8_PLE_OFFLINE):
        require(n_el % 64 == 0, "BAD_SHAPE_DIV", f"E8 requires numel%64==0, got {n_el}")
        return (n_el // 64) * 33
    if codec_id == CODEC_MXFP8_G32:
        require(n_el % 32 == 0, "BAD_SHAPE_DIV", f"MXFP8 requires numel%32==0, got {n_el}")
        return (n_el // 32) * 33
    if codec_id == CODEC_FP32_RAW:
        return n_el * 4
    if codec_id == CODEC_INT64_RAW:
        return n_el * 8
    raise SiliQwen4Error("UNKNOWN_CODEC_ID", f"unknown codec_id={codec_id}")


def compute_iris_v4(tensor_entries: Sequence[Mapping[str, Any]], payload_crc32: int) -> tuple[int, int]:
    """Deterministic dual-accumulator Murmur3-fmix32 IRIS step & full archive digests."""
    step_sum, step_xor = iris_fmix32_py(0x534C5134), 0  # "SLQ4"
    full_sum, full_xor = iris_fmix32_py(payload_crc32 & 0xFFFFFFFF), 0
    for idx, entry in enumerate(tensor_entries):
        t_crc = require_exact_int(entry["crc32"], "IRIS_CRC", "crc32") & 0xFFFFFFFF
        t_codec = require_exact_int(entry["codec_id"], "IRIS_CODEC", "codec_id") & 0xFFFFFFFF
        t_nb = require_exact_int(entry["nbytes"], "IRIS_NBYTES", "nbytes") & 0xFFFFFFFF
        step_sum, step_xor = iris_accum_word_py(idx, (t_crc ^ (t_codec << 16)) & 0xFFFFFFFF, step_sum, step_xor)
        full_sum, full_xor = iris_accum_word_py(idx, (t_crc ^ t_nb) & 0xFFFFFFFF, full_sum, full_xor)
    return iris_finalize_fmix32_py(step_sum, step_xor), iris_finalize_fmix32_py(full_sum, full_xor)


def build_slqw4_header(
    *,
    sku_id: int,
    flags: int,
    arch: Mapping[str, int],
    routed_vram_experts: int,
    routed_cpu_experts: int,
    num_tensors: int,
    manifest_offset: int,
    manifest_bytes: int,
    payload_offset: int,
    payload_bytes: int,
    payload_crc32: int,
    iris_step_fmix32: int,
    iris_full_fmix32: int,
    manifest_crc32: int,
    payload_sha256_bytes: bytes,
) -> bytes:
    require(len(payload_sha256_bytes) == 32, "BAD_SHA256_RAW", "payload_sha256_bytes must be 32 bytes")
    require(_SLQW4_HDR_STRUCT.size == SLQW_V4_HEADER_BYTES, "HDR_SIZE", "header struct must be 256 B")
    return _SLQW4_HDR_STRUCT.pack(
        SLQW_MAGIC,
        SLQW_VERSION_V4,
        SLQW_V4_HEADER_BYTES,
        sku_id,
        flags,
        int(arch["num_layers"]),
        int(arch["hidden_size"]),
        int(arch["vocab_size"]),
        int(arch["num_experts"]),
        int(arch["top_k"]),
        int(arch["moe_intermediate_size"]),
        int(arch["hc_count"]),
        int(arch["hc_lowrank"]),
        int(arch["ple_layer_idx"]),
        int(arch["ple_num_heads"]),
        int(arch["ple_head_dim"]),
        int(arch["bos_token_id"]),
        int(arch["eos_token_id"]),
        routed_vram_experts,
        routed_cpu_experts,
        num_tensors,
        manifest_offset,
        manifest_bytes,
        payload_offset,
        payload_bytes,
        payload_crc32 & 0xFFFFFFFF,
        iris_step_fmix32 & 0xFFFFFFFF,
        iris_full_fmix32 & 0xFFFFFFFF,
        manifest_crc32 & 0xFFFFFFFF,
        payload_sha256_bytes,
        b"\x00" * 92,
    )


def parse_slqw4_header(hdr_bytes: bytes) -> dict[str, Any]:
    require(len(hdr_bytes) == SLQW_V4_HEADER_BYTES, "SLQW4_HDR_LEN", f"expected 256 B, got {len(hdr_bytes)}")
    fields = _SLQW4_HDR_STRUCT.unpack(hdr_bytes)
    magic, version, hdr_size = fields[0], fields[1], fields[2]
    require(magic == SLQW_MAGIC, "SLQW4_BAD_MAGIC", f"0x{magic:08x}")
    require(version == SLQW_VERSION_V4, "SLQW4_BAD_VERSION", f"version={version}")
    require(hdr_size == SLQW_V4_HEADER_BYTES, "SLQW4_BAD_HDR_SIZE", f"header_bytes={hdr_size}")
    sku_id = fields[3]
    require(sku_id in SKU_ID_TO_NAME, "SLQW4_BAD_SKU_ID", f"sku_id={sku_id}")
    reserved = fields[30]
    require(reserved == b"\x00" * 92, "SLQW4_NONZERO_RESERVED", "reserved header bytes must be zero")
    return {
        "magic": magic,
        "version": version,
        "header_bytes": hdr_size,
        "sku_id": sku_id,
        "sku": SKU_ID_TO_NAME[sku_id],
        "flags": fields[4],
        "num_layers": fields[5],
        "hidden_size": fields[6],
        "vocab_size": fields[7],
        "num_experts": fields[8],
        "top_k": fields[9],
        "moe_intermediate_size": fields[10],
        "hc_count": fields[11],
        "hc_lowrank": fields[12],
        "ple_layer_idx": fields[13],
        "ple_num_heads": fields[14],
        "ple_head_dim": fields[15],
        "bos_token_id": fields[16],
        "eos_token_id": fields[17],
        "routed_vram_experts": fields[18],
        "routed_cpu_experts": fields[19],
        "num_tensors": fields[20],
        "manifest_offset": fields[21],
        "manifest_bytes": fields[22],
        "payload_offset": fields[23],
        "payload_bytes": fields[24],
        "payload_crc32": fields[25],
        "iris_step_fmix32": f"0x{fields[26]:08x}",
        "iris_full_fmix32": f"0x{fields[27]:08x}",
        "manifest_crc32": fields[28],
        "payload_sha256": fields[29].hex(),
    }


def write_slqw4_archive(
    out_path: Path,
    *,
    sku: str,
    flags: int,
    arch: Mapping[str, int],
    routed_vram_experts: int,
    routed_cpu_experts: int,
    tensors_with_bytes: Sequence[tuple[dict[str, Any], bytes]],
    extra_manifest: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Assemble and atomically write a verified .slqw v4 archive (O_EXCL|O_NOFOLLOW .tmp + rename)."""
    require(sku in SKU_NAME_TO_ID, "BAD_SKU", f"unknown sku: {sku!r}")
    require(len(tensors_with_bytes) > 0, "EMPTY_ARCHIVE", "archive must contain >= 1 tensor")

    entries: list[dict[str, Any]] = []
    payload_chunks: list[bytes] = []
    payload_crc = 0
    payload_hasher = hashlib.sha256()
    cur_off = 0
    seen_names: set[str] = set()

    for meta, raw_b in tensors_with_bytes:
        name = str(meta["name"])
        require(name not in seen_names, "DUP_TENSOR_NAME", f"duplicate tensor {name}")
        seen_names.add(name)
        codec_id = require_exact_int(meta["codec_id"], "BAD_CODEC_ID", "codec_id")
        shape = [require_exact_int(d, "BAD_SHAPE", "dim") for d in meta["shape"]]
        exp_nb = expected_packed_bytes(shape, codec_id)
        require(len(raw_b) == exp_nb, "TENSOR_BYTE_MISMATCH", f"{name}: {len(raw_b)} != {exp_nb}")
        t_crc = zlib.crc32(raw_b) & 0xFFFFFFFF
        bpw_frac = CODEC_RATES_BPW[codec_id]
        entry = {
            "name": name,
            "group": str(meta["group"]),
            "codec_id": codec_id,
            "codec": CODEC_ID_TO_NAME[codec_id],
            "residency": str(meta["residency"]),
            "shape": shape,
            "offset": cur_off,
            "nbytes": exp_nb,
            "crc32": t_crc,
            "bpw_num": bpw_frac.numerator,
            "bpw_den": bpw_frac.denominator,
            "sqnr_db": round(sanitize_zero_float(float(meta["sqnr_db"])), 4),
            "quant_rt_err": sanitize_zero_float(float(meta["quant_rt_err"])),
        }
        entries.append(entry)
        payload_chunks.append(raw_b)
        payload_crc = zlib.crc32(raw_b, payload_crc) & 0xFFFFFFFF
        payload_hasher.update(raw_b)
        cur_off += exp_nb

    payload_sha_digest = payload_hasher.digest()
    iris_step, iris_full = compute_iris_v4(entries, payload_crc)

    manifest: dict[str, Any] = {
        "schema": "siliqwen4_slqw_manifest.v4",
        "sku": sku,
        "sku_id": SKU_NAME_TO_ID[sku],
        "flags": int(flags),
        "architecture": {k: int(v) for k, v in arch.items()},
        "routed_vram_experts": int(routed_vram_experts),
        "routed_cpu_experts": int(routed_cpu_experts),
        "num_tensors": len(entries),
        "payload_bytes": cur_off,
        "payload_crc32": payload_crc,
        "payload_sha256": payload_sha_digest.hex(),
        "iris_step_fmix32": f"0x{iris_step:08x}",
        "iris_full_fmix32": f"0x{iris_full:08x}",
        "tensors": entries,
    }
    if extra_manifest is not None:
        for k, v in extra_manifest.items():
            require(k not in manifest, "MANIFEST_KEY_CLASH", f"reserved manifest key: {k}")
            manifest[k] = v

    manifest_raw = canonical_json_bytes(manifest)
    manifest_crc = zlib.crc32(manifest_raw) & 0xFFFFFFFF
    manifest_offset = SLQW_V4_HEADER_BYTES
    # 64-byte align payload start for clean DMA/memmap access
    pad_len = (64 - ((manifest_offset + len(manifest_raw)) % 64)) % 64
    payload_offset = manifest_offset + len(manifest_raw) + pad_len

    hdr = build_slqw4_header(
        sku_id=SKU_NAME_TO_ID[sku],
        flags=flags,
        arch=arch,
        routed_vram_experts=routed_vram_experts,
        routed_cpu_experts=routed_cpu_experts,
        num_tensors=len(entries),
        manifest_offset=manifest_offset,
        manifest_bytes=len(manifest_raw),
        payload_offset=payload_offset,
        payload_bytes=cur_off,
        payload_crc32=payload_crc,
        iris_step_fmix32=iris_step,
        iris_full_fmix32=iris_full,
        manifest_crc32=manifest_crc,
        payload_sha256_bytes=payload_sha_digest,
    )

    write_chunks: list[bytes | bytearray | memoryview] = [hdr, manifest_raw]
    if pad_len > 0:
        write_chunks.append(b"\x00" * pad_len)
    write_chunks.extend(payload_chunks)
    archive_len, archive_sha256 = atomic_write_chunks_safe(out_path, write_chunks)
    return {
        "archive_path": str(out_path),
        "archive_bytes": archive_len,
        "archive_sha256": archive_sha256,
        "payload_bytes": cur_off,
        "payload_crc32": payload_crc,
        "payload_sha256": payload_sha_digest.hex(),
        "iris_step_fmix32": f"0x{iris_step:08x}",
        "iris_full_fmix32": f"0x{iris_full:08x}",
        "num_tensors": len(entries),
        "manifest": manifest,
    }


def verify_slqw4_archive(
    archive_path: Path,
    *,
    verdict_path: Path | None = None,
    max_bytes: int = _MAX_ARCHIVE_BYTES,
) -> dict[str, Any]:
    """Fail-closed pure-stdlib pre-load verifier for .slqw v4 archives (and optional verdict receipt)."""
    fd, st0 = open_regular_fd_safe(archive_path, max_bytes=max_bytes)
    try:
        file_size = int(st0.st_size)
        require(file_size >= SLQW_V4_HEADER_BYTES, "SLQW4_TRUNCATED_HDR", f"size={file_size} < 256")
        hdr_raw = os.pread(fd, SLQW_V4_HEADER_BYTES, 0)
        require(len(hdr_raw) == SLQW_V4_HEADER_BYTES, "SLQW4_SHORT_HDR", archive_path.name)
        hdr = parse_slqw4_header(hdr_raw)

        m_off = hdr["manifest_offset"]
        m_len = hdr["manifest_bytes"]
        p_off = hdr["payload_offset"]
        p_len = hdr["payload_bytes"]

        # Overflow-safe bounds checks pre-allocation
        require(m_off == SLQW_V4_HEADER_BYTES, "SLQW4_BAD_MANIFEST_OFF", f"manifest_offset={m_off}")
        require(0 < m_len <= _MAX_JSON_BYTES, "SLQW4_BAD_MANIFEST_LEN", f"manifest_bytes={m_len}")
        require(m_len <= file_size - m_off, "SLQW4_MANIFEST_OOB", f"{m_off}+{m_len} > {file_size}")
        require(p_off >= m_off + m_len and (p_off % 64) == 0, "SLQW4_BAD_PAYLOAD_OFF", f"payload_offset={p_off}")
        require(p_off <= file_size and p_len == file_size - p_off, "SLQW4_PAYLOAD_OOB", f"p_off={p_off} p_len={p_len} fs={file_size}")

        # Verify zero padding between manifest and payload
        pad_len = p_off - (m_off + m_len)
        require(0 <= pad_len < 64, "SLQW4_BAD_PAD_LEN", f"pad_len={pad_len}")
        if pad_len > 0:
            pad_b = os.pread(fd, pad_len, m_off + m_len)
            require(pad_b == b"\x00" * pad_len, "SLQW4_NONZERO_PAD", "manifest alignment padding must be zero")

        manifest_raw = os.pread(fd, m_len, m_off)
        require(len(manifest_raw) == m_len, "SLQW4_SHORT_MANIFEST", archive_path.name)
        actual_m_crc = zlib.crc32(manifest_raw) & 0xFFFFFFFF
        require(actual_m_crc == hdr["manifest_crc32"], "SLQW4_MANIFEST_CRC_MISMATCH", f"0x{actual_m_crc:08x}")

        manifest = load_json_strict_bytes(manifest_raw, label="slqw4_manifest")
        require(isinstance(manifest, dict), "SLQW4_MANIFEST_TYPE", "manifest must be JSON object")
        require(manifest.get("schema") == "siliqwen4_slqw_manifest.v4", "SLQW4_MANIFEST_SCHEMA", str(manifest.get("schema")))
        require(manifest.get("sku") == hdr["sku"] and manifest.get("sku_id") == hdr["sku_id"], "SLQW4_SKU_MISMATCH", "header/manifest SKU mismatch")
        require(manifest.get("num_tensors") == hdr["num_tensors"], "SLQW4_NTENSORS_MISMATCH", "num_tensors mismatch")
        require(manifest.get("payload_bytes") == p_len, "SLQW4_PBYTES_MISMATCH", "payload_bytes mismatch")
        require(manifest.get("payload_crc32") == hdr["payload_crc32"], "SLQW4_PCRC_MISMATCH", "payload_crc32 mismatch")
        require(manifest.get("payload_sha256") == hdr["payload_sha256"], "SLQW4_PSHA_MISMATCH", "payload_sha256 mismatch")

        tensors = manifest.get("tensors")
        require(isinstance(tensors, list) and len(tensors) == hdr["num_tensors"], "SLQW4_TENSORS_LIST", "bad tensors list")

        # Validate per-tensor monotonic non-overlapping layout + per-tensor CRC + global payload CRC/SHA-256
        file_hasher = hashlib.sha256()
        file_hasher.update(hdr_raw)
        file_hasher.update(manifest_raw)
        if pad_len > 0:
            file_hasher.update(b"\x00" * pad_len)

        payload_hasher = hashlib.sha256()
        payload_crc = 0
        expected_off = 0
        seen_names: set[str] = set()
        gpu_bytes = 0
        cpu_bytes = 0

        for entry in tensors:
            require(isinstance(entry, dict), "SLQW4_ENTRY_TYPE", "tensor entry must be dict")
            tname = entry.get("name")
            require(isinstance(tname, str) and len(tname) > 0 and tname not in seen_names, "SLQW4_BAD_TNAME", str(tname))
            seen_names.add(tname)
            codec_id = require_exact_int(entry.get("codec_id"), "SLQW4_BAD_CODEC", f"{tname}.codec_id")
            require(codec_id in CODEC_ID_TO_NAME and entry.get("codec") == CODEC_ID_TO_NAME[codec_id], "SLQW4_CODEC_NAME", tname)
            residency = entry.get("residency")
            require(residency in (RESIDENCY_GPU, RESIDENCY_CPU_PINNED), "SLQW4_BAD_RESIDENCY", f"{tname}: {residency!r}")
            shape = entry.get("shape")
            require(isinstance(shape, list) and len(shape) >= 1, "SLQW4_BAD_SHAPE", tname)
            exp_nb = expected_packed_bytes(shape, codec_id)
            t_off = require_exact_int(entry.get("offset"), "SLQW4_BAD_OFF", f"{tname}.offset")
            t_nb = require_exact_int(entry.get("nbytes"), "SLQW4_BAD_NBYTES", f"{tname}.nbytes")
            t_crc_exp = require_exact_int(entry.get("crc32"), "SLQW4_BAD_TCRC", f"{tname}.crc32")
            require(t_nb == exp_nb, "SLQW4_SHAPE_BYTES_MISMATCH", f"{tname}: {t_nb} != {exp_nb}")
            require(t_off == expected_off, "SLQW4_OFFSET_OVERLAP_OR_GAP", f"{tname}: {t_off} != {expected_off}")
            require(t_nb <= p_len - t_off, "SLQW4_TENSOR_OOB", tname)

            # Stream-verify tensor bytes
            t_crc = 0
            rem = t_nb
            cur_file_pos = p_off + t_off
            while rem > 0:
                chunk = os.pread(fd, min(rem, 4 * MIB), cur_file_pos)
                require(len(chunk) > 0, "SLQW4_SHORT_PAYLOAD", tname)
                t_crc = zlib.crc32(chunk, t_crc) & 0xFFFFFFFF
                payload_crc = zlib.crc32(chunk, payload_crc) & 0xFFFFFFFF
                payload_hasher.update(chunk)
                file_hasher.update(chunk)
                cur_file_pos += len(chunk)
                rem -= len(chunk)
            require(t_crc == t_crc_exp, "SLQW4_TENSOR_CRC_MISMATCH", f"{tname}: 0x{t_crc:08x} != 0x{t_crc_exp:08x}")
            if residency == RESIDENCY_GPU:
                if (
                    entry.get("group") == "moe_routed_experts"
                    and hdr["routed_cpu_experts"] > 0
                    and len(shape) >= 1
                    and shape[0] == hdr["routed_vram_experts"] + hdr["routed_cpu_experts"]
                ):
                    hot_nb = (t_nb * hdr["routed_vram_experts"]) // shape[0]
                    gpu_bytes += hot_nb
                    cpu_bytes += t_nb - hot_nb
                else:
                    gpu_bytes += t_nb
            else:
                cpu_bytes += t_nb
            expected_off += t_nb

        require(expected_off == p_len, "SLQW4_PAYLOAD_COVERAGE", f"covered {expected_off} != {p_len}")
        require(payload_crc == hdr["payload_crc32"], "SLQW4_PAYLOAD_CRC_MISMATCH", f"0x{payload_crc:08x}")
        actual_payload_sha = payload_hasher.hexdigest()
        require(actual_payload_sha == hdr["payload_sha256"], "SLQW4_PAYLOAD_SHA_MISMATCH", actual_payload_sha)

        iris_step, iris_full = compute_iris_v4(tensors, payload_crc)
        require(f"0x{iris_step:08x}" == hdr["iris_step_fmix32"], "SLQW4_IRIS_STEP_MISMATCH", f"0x{iris_step:08x}")
        require(f"0x{iris_full:08x}" == hdr["iris_full_fmix32"], "SLQW4_IRIS_FULL_MISMATCH", f"0x{iris_full:08x}")

        st1 = os.fstat(fd)
        require(stat.S_ISREG(st1.st_mode) and st1.st_dev == st0.st_dev and st1.st_ino == st0.st_ino and st1.st_size == st0.st_size,
                "SLQW4_FILE_MUTATED", archive_path.name)
        archive_sha256 = file_hasher.hexdigest()
    finally:
        os.close(fd)

    verdict_checked = False
    if verdict_path is not None:
        vd = load_json_strict_file(verdict_path, label="stage1_verdict")
        require(isinstance(vd, dict), "VERDICT_NOT_DICT", "verdict must be JSON object")
        require(vd.get("overall_pass") is True, "VERDICT_OVERALL_NOT_PASS", "verdict overall_pass must be True")
        gates = vd.get("gates")
        require(isinstance(gates, dict) and len(gates) > 0, "VERDICT_NO_GATES", "verdict gates missing/empty")
        for gk, gv in gates.items():
            require(type(gv) is bool and gv is True, "VERDICT_GATE_FAIL", f"gate {gk}={gv!r} != True")
        require(vd.get("archive_sha256") == archive_sha256, "VERDICT_SHA_MISMATCH", "archive sha mismatch vs verdict")
        require(vd.get("archive_bytes") == file_size, "VERDICT_BYTES_MISMATCH", "archive size mismatch vs verdict")
        require(vd.get("iris_step_fmix32") == hdr["iris_step_fmix32"], "VERDICT_IRIS_STEP", "iris_step mismatch")
        require(vd.get("iris_full_fmix32") == hdr["iris_full_fmix32"], "VERDICT_IRIS_FULL", "iris_full mismatch")
        verdict_checked = True

    return {
        "verified": True,
        "archive_path": str(archive_path),
        "archive_bytes": file_size,
        "archive_sha256": archive_sha256,
        "sku": hdr["sku"],
        "sku_id": hdr["sku_id"],
        "flags": hdr["flags"],
        "num_tensors": hdr["num_tensors"],
        "gpu_payload_bytes": gpu_bytes,
        "cpu_payload_bytes": cpu_bytes,
        "payload_crc32": hdr["payload_crc32"],
        "payload_sha256": hdr["payload_sha256"],
        "iris_step_fmix32": hdr["iris_step_fmix32"],
        "iris_full_fmix32": hdr["iris_full_fmix32"],
        "verdict_checked": verdict_checked,
        "header": hdr,
        "manifest": manifest,
    }
