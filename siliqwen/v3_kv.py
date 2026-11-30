#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""SiliQwen-3.0: 0-bpw Linear-RoPE k_bias Separation, H_8 x Had.16.3 KV Compression, & Verifier.

Provides:
  - Exact-Q proofs for H_8 x Had.16.3 (128D crest-factor-1 orthogonality) and 0-bpw k_bias RoPE linearity
  - Exact rational KV BPW, compression ratios, and static 8 GiB VRAM arena sizing
  - Root config.json 19-field upstream parity guard (eliminating RoPE/context drift)
  - Fail-closed release bundle verification and optional PyTorch inference with explicit CPU fallback
"""

from __future__ import annotations

import argparse
from fractions import Fraction
import hashlib
import json
import math
import os
import pathlib
import re
import stat
import struct
import sys
from typing import Any
import zlib

from ._validation import SiliQwenError, require
from .v2_u1 import (
    HAD163_ROW_NEG_MASKS,
    QWEN2_BOS_TOKEN_ID,
    QWEN2_HEAD_DIM,
    QWEN2_HIDDEN_SIZE,
    QWEN2_INTERM_SIZE,
    QWEN2_NORM_BIAS_F32_COUNT,
    QWEN2_NUM_ATTN_HEADS,
    QWEN2_NUM_KV_HEADS,
    QWEN2_NUM_LAYERS,
    QWEN2_RMS_NORM_EPS,
    QWEN2_ROPE_THETA,
    QWEN2_VOCAB_SIZE,
    SLQW_FMT_MXFP8_G32,
    SLQW_FMT_U1_G32,
    SLQW_MAGIC,
    SLQW_VERSION_V2,
    open_regular_nofollow,
)

KV_D_SEED_BASE = 219100
KV_S_SEED_BASE = 223100

EXPECTED_CONFIG_PARITY: dict[str, Any] = {
    "architectures": ["Qwen2ForCausalLM"],
    "model_type": "qwen2",
    "hidden_size": QWEN2_HIDDEN_SIZE,
    "intermediate_size": QWEN2_INTERM_SIZE,
    "num_hidden_layers": QWEN2_NUM_LAYERS,
    "num_attention_heads": QWEN2_NUM_ATTN_HEADS,
    "num_key_value_heads": QWEN2_NUM_KV_HEADS,
    "vocab_size": QWEN2_VOCAB_SIZE,
    "tie_word_embeddings": True,
    "rms_norm_eps": QWEN2_RMS_NORM_EPS,
    "rope_theta": QWEN2_ROPE_THETA,
    "rope_scaling": None,
    "max_position_embeddings": 32768,
    "sliding_window": 32768,
    "use_sliding_window": False,
    "max_window_layers": 21,
    "hidden_act": "silu",
    "bos_token_id": QWEN2_BOS_TOKEN_ID,
    "eos_token_id": 151645,
}

SLOANE_HAD_16_3_INT: tuple[tuple[int, ...], ...] = tuple(
    tuple(-1 if ((mask >> c) & 1) else 1 for c in range(16)) for mask in HAD163_ROW_NEG_MASKS
)
SYLVESTER_H8_INT: tuple[tuple[int, ...], ...] = tuple(
    tuple(-1 if ((i & j).bit_count() & 1) else 1 for j in range(8)) for i in range(8)
)


def _splitmix64_next(state: int) -> tuple[int, int]:
    state = (state + 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
    z = state
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
    z = z ^ (z >> 31)
    return state, z


def _make_rademacher_diag_int(seed: int, n: int) -> list[int]:
    st = seed & 0xFFFFFFFFFFFFFFFF
    out: list[int] = []
    for _ in range(n):
        st, z = _splitmix64_next(st)
        out.append(1 if (z & 1) == 0 else -1)
    return out


def verify_bartleby_config_parity(
    cfg: dict[str, Any],
    ref_cfg: dict[str, Any] | None = None,
    fields: tuple[str, ...] | list[str] | None = None,
) -> dict[str, Any]:
    """Fail-closed check that `cfg` preserves all 19 upstream architectural fields."""
    reference = EXPECTED_CONFIG_PARITY if ref_cfg is None else ref_cfg
    check_fields = list(EXPECTED_CONFIG_PARITY.keys()) if fields is None else list(fields)
    require(isinstance(cfg, dict), "CONFIG_INVALID", "config must be a JSON object")
    for key in check_fields:
        exp_val = reference.get(key)
        if exp_val is not None:
            require(key in cfg, "CONFIG_FIELD_MISSING", f"Missing config.json key: {key!r}")
        require(
            cfg.get(key) == exp_val,
            "CONFIG_PARITY_DRIFT",
            f"config.json mismatch on {key!r}: {cfg.get(key)!r} != {exp_val!r}",
        )
    return {"bartleby_parity_ok": True, "checked_fields": check_fields}


def prove_h8_had163_and_kbias_exact_q(
    d_seed_base: int = KV_D_SEED_BASE,
    s_seed_base: int = KV_S_SEED_BASE,
) -> dict[str, Any]:
    """Prove exact orthogonality of H_8 x Had.16.3 (128D) and 0-bpw k_bias RoPE linearity over Q."""
    for i in range(16):
        for j in range(16):
            dp = sum(SLOANE_HAD_16_3_INT[r][i] * SLOANE_HAD_16_3_INT[r][j] for r in range(16))
            require(dp == (16 if i == j else 0), "EXACT_Q_HAD163_FAIL", f"({i},{j})={dp}")

    for i in range(8):
        for j in range(8):
            dp = sum(SYLVESTER_H8_INT[r][i] * SYLVESTER_H8_INT[r][j] for r in range(8))
            require(dp == (8 if i == j else 0), "EXACT_Q_H8_FAIL", f"({i},{j})={dp}")

    d_vec = _make_rademacher_diag_int(d_seed_base, 128)
    s_vec = _make_rademacher_diag_int(s_seed_base, 128)
    m128: list[list[int]] = [[0] * 128 for _ in range(128)]
    for blk_r in range(8):
        for r16 in range(16):
            row_idx = blk_r * 16 + r16
            for blk_c in range(8):
                coef = SYLVESTER_H8_INT[blk_r][blk_c] * s_vec[blk_c * 16 + r16]
                for c16 in range(16):
                    col_idx = blk_c * 16 + c16
                    m128[row_idx][col_idx] = coef * SLOANE_HAD_16_3_INT[r16][c16] * d_vec[col_idx]

    for i in range(128):
        for j in range(128):
            val = m128[i][j]
            require(val in (1, -1), "EXACT_Q_CREST_FAIL", f"entry=({i},{j})={val}")
    for i in range(128):
        col_i = [m128[r][i] for r in range(128)]
        for j in range(i, 128):
            dp = sum(col_i[r] * m128[r][j] for r in range(128))
            require(dp == (128 if i == j else 0), "EXACT_Q_M128_ORTHO_FAIL", f"({i},{j})={dp}")

    half = 64
    k_lin = [Fraction(i - 31, 7) for i in range(128)]
    b_k = [Fraction((i * 11) % 19 - 9, 3) for i in range(128)]
    cos_q = [Fraction(3, 5) if i % 2 == 0 else Fraction(5, 13) for i in range(half)]
    sin_q = [Fraction(4, 5) if i % 2 == 0 else Fraction(12, 13) for i in range(half)]
    for i in range(half):
        require(cos_q[i] * cos_q[i] + sin_q[i] * sin_q[i] == Fraction(1, 1), "EXACT_Q_ROPE_UNIT_FAIL", str(i))

    def _rope_q(vec: list[Fraction]) -> list[Fraction]:
        out = [Fraction(0, 1)] * 128
        for idx in range(half):
            x0, x1 = vec[idx], vec[idx + half]
            out[idx] = x0 * cos_q[idx] - x1 * sin_q[idx]
            out[idx + half] = x1 * cos_q[idx] + x0 * sin_q[idx]
        return out

    lhs = _rope_q([a + b for a, b in zip(k_lin, b_k, strict=True)])
    rhs = [a + b for a, b in zip(_rope_q(k_lin), _rope_q(b_k), strict=True)]
    require(lhs == rhs, "EXACT_Q_KBIAS_LINEARITY_FAIL", "RoPE(k+bk) != RoPE(k)+RoPE(bk)")

    return {
        "had163_ortho_exact": True,
        "h8_ortho_exact": True,
        "h8_had163_128d_ortho_exact": True,
        "crest_sq_num": 1,
        "crest_sq_den": 1,
        "k_bias_rope_linearity_exact_q": True,
        "k_bias_extra_bpw_num": 0,
        "k_bias_extra_bpw_den": 1,
    }


def _align256(n: int) -> int:
    return (n + 255) & ~255


def compute_qwen2_v3_arena_bytes(
    ctx_len: int,
    batch_size: int,
    k_head_bytes: int,
    v_head_bytes: int,
    u4_groups: int = 45312000,
    mx_groups: int = 2924544,
) -> dict[str, int]:
    """Compute exact 256B-aligned static VRAM arena byte totals matching kernels/siliqwen3_arena.hpp."""
    require(ctx_len > 0 and batch_size > 0, "ARENA_BAD_DIMS", f"ctx={ctx_len} batch={batch_size}")
    w_bytes = _align256(u4_groups * 16) + _align256(u4_groups * 4) + _align256(mx_groups * 32) + _align256(mx_groups * 8)
    nb_bytes = _align256(QWEN2_NORM_BIAS_F32_COUNT * 4) + _align256((QWEN2_HEAD_DIM // 2) * 4)
    fixed_bytes = w_bytes + nb_bytes + 25165824 + 65536
    kv_bytes = QWEN2_NUM_LAYERS * (
        _align256(batch_size * ctx_len * QWEN2_NUM_KV_HEADS * k_head_bytes)
        + _align256(batch_size * ctx_len * QWEN2_NUM_KV_HEADS * v_head_bytes)
    )
    return {
        "fixed_arena_bytes": fixed_bytes,
        "kv_arena_bytes": kv_bytes,
        "total_arena_bytes": fixed_bytes + kv_bytes,
    }


def prove_kv_bpw_and_arena_exact_q() -> dict[str, Any]:
    """Prove exact pure-int / Fraction KV BPW, compression ratios, and static 128K/32K arena sizes."""
    profiles = {
        "bf16": (256, 256),
        "h8_had163_k3v3": (49, 49),
        "h8_had163_k3v2": (49, 33),
        "v720_64b": (64, 64),
    }
    out: dict[str, Any] = {"profiles": {}}
    fixed_bytes = 0
    for pname, (kb, vb) in profiles.items():
        bpw = Fraction((kb + vb) * 8, 2 * QWEN2_HEAD_DIM)
        comp = Fraction(16 * int(bpw.denominator), int(bpw.numerator))
        b1_128k = compute_qwen2_v3_arena_bytes(131072, 1, kb, vb)
        b16_32k = compute_qwen2_v3_arena_bytes(32768, 16, kb, vb)
        fixed_bytes = b1_128k["fixed_arena_bytes"]
        out["profiles"][pname] = {
            "k_head_bytes": kb,
            "v_head_bytes": vb,
            "bpw_num": int(bpw.numerator),
            "bpw_den": int(bpw.denominator),
            "compression_num": int(comp.numerator),
            "compression_den": int(comp.denominator),
            "kv_128k_b1_bytes": b1_128k["kv_arena_bytes"],
            "arena_128k_b1_bytes": b1_128k["total_arena_bytes"],
            "kv_32k_b16_bytes": b16_32k["kv_arena_bytes"],
            "arena_32k_b16_bytes": b16_32k["total_arena_bytes"],
        }
    out["fixed_arena_bytes"] = fixed_bytes
    return out


def _open_reg_nofollow(path: pathlib.Path) -> int:
    try:
        return open_regular_nofollow(path, os.O_RDONLY)
    except Exception as exc:
        raise SiliQwenError("OPEN_REG_FAILED", f"{path}: {exc}") from exc


def _pread_exact(fd: int, size: int, offset: int) -> bytes:
    out = bytearray()
    while len(out) < size:
        chunk = os.pread(fd, size - len(out), offset + len(out))
        if not chunk:
            raise SiliQwenError("SHORT_READ", f"offset={offset} want={size} got={len(out)}")
        out.extend(chunk)
    return bytes(out)


def _read_text_nofollow(path: pathlib.Path, *, max_bytes: int = 16 * 1024 * 1024) -> str:
    fd = _open_reg_nofollow(path)
    try:
        st_pre = os.fstat(fd)
        require(stat.S_ISREG(st_pre.st_mode), "NOT_REGULAR", str(path))
        require(st_pre.st_size <= max_bytes, "FILE_TOO_LARGE", f"{path.name}: {st_pre.st_size}")
        buf = bytearray()
        while True:
            blk = os.read(fd, 1 << 20)
            if not blk:
                break
            require(len(buf) + len(blk) <= max_bytes, "FILE_GREW", path.name)
            buf.extend(blk)
        st_post = os.fstat(fd)
        require(st_post.st_size == st_pre.st_size and len(buf) == st_pre.st_size, "FILE_CHANGED", path.name)
        require(b"\r" not in buf, "CR_FORBIDDEN", path.name)
        return bytes(buf).decode("utf-8")
    finally:
        os.close(fd)


def _sha256_file_nofollow(path: pathlib.Path, *, max_bytes: int = 4 * 1024 * 1024 * 1024) -> str:
    fd = _open_reg_nofollow(path)
    try:
        st_pre = os.fstat(fd)
        require(st_pre.st_size <= max_bytes, "FILE_TOO_LARGE", path.name)
        h = hashlib.sha256()
        tot = 0
        while True:
            blk = os.read(fd, 1 << 20)
            if not blk:
                break
            tot += len(blk)
            require(tot <= max_bytes, "FILE_GREW", path.name)
            h.update(blk)
        st_post = os.fstat(fd)
        require(st_post.st_size == st_pre.st_size and tot == st_pre.st_size, "FILE_CHANGED", path.name)
        return h.hexdigest()
    finally:
        os.close(fd)


def _safe_rel_bundle_path(model_dir: pathlib.Path, rel_name: Any) -> pathlib.Path:
    if not isinstance(rel_name, str) or not rel_name or "\\" in rel_name:
        raise SiliQwenError("UNSAFE_PATH", f"Unsafe bundle path: {rel_name!r}")
    p = pathlib.PurePosixPath(rel_name)
    if p.is_absolute() or pathlib.Path(rel_name).is_absolute():
        raise SiliQwenError("ABS_PATH", f"Absolute bundle path forbidden: {rel_name!r}")
    if not p.parts or any(part in ("", ".", "..") for part in p.parts):
        raise SiliQwenError("TRAVERSAL_PATH", f"Traversal or empty segment in bundle path: {rel_name!r}")
    return model_dir / p


def verify_slqw_container(slqw_path: pathlib.Path, *, check_payload_crc: bool = True) -> dict[str, Any]:
    """Fail-closed header and optional full-payload IEEE CRC-32 check of a `.slqw v2` container."""
    fd = _open_reg_nofollow(slqw_path)
    try:
        st_size = os.fstat(fd).st_size
        if st_size < 128:
            raise SiliQwenError("SLQW_TRUNCATED", f"File smaller than 128B header: {slqw_path}")
        hdr_raw = _pread_exact(fd, 128, 0)
        hdr = struct.unpack("<12I4Q2f10I", hdr_raw)
        magic, version, num_layers, hidden_size, interm_size, vocab_size = hdr[0:6]
        num_q_heads, num_kv_heads, head_dim, num_linears, rot_mode, flags = hdr[6:12]
        total_u4, total_mx, total_nb, total_payload_bytes = hdr[12:16]
        rms_eps, rope_theta = hdr[16:18]
        iris_step, iris_full, payload_crc, header_crc = hdr[18:22]

        calc_hcrc = zlib.crc32(hdr_raw[104:128], zlib.crc32(hdr_raw[:100], 0)) & 0xFFFFFFFF
        if calc_hcrc != header_crc:
            raise SiliQwenError("SLQW_HEADER_CRC", f"Header CRC-32 mismatch: 0x{calc_hcrc:08x} != 0x{header_crc:08x}")
        if magic != SLQW_MAGIC or version != SLQW_VERSION_V2:
            raise SiliQwenError("SLQW_MAGIC", f"Invalid .slqw magic/version: 0x{magic:08x} v{version}")
        if (
            num_layers != QWEN2_NUM_LAYERS
            or hidden_size != QWEN2_HIDDEN_SIZE
            or interm_size != QWEN2_INTERM_SIZE
            or vocab_size != QWEN2_VOCAB_SIZE
            or num_q_heads != QWEN2_NUM_ATTN_HEADS
            or num_kv_heads != QWEN2_NUM_KV_HEADS
            or head_dim != QWEN2_HEAD_DIM
            or num_linears != 197
            or rot_mode != 1
            or flags != 1
            or not math.isfinite(rms_eps)
            or abs(rms_eps - QWEN2_RMS_NORM_EPS) > 1e-12
            or not math.isfinite(rope_theta)
            or abs(rope_theta - QWEN2_ROPE_THETA) > 1e-3
        ):
            raise SiliQwenError("SLQW_METADATA", "Unexpected .slqw metadata parameters")

        meta_prefix_bytes = num_linears * 32 + num_layers * 88 + (head_dim // 2) * 4
        expected_payload = meta_prefix_bytes + total_nb * 4 + total_u4 * 18 + total_mx * 33
        if total_payload_bytes != expected_payload or st_size != 128 + expected_payload:
            raise SiliQwenError(
                "SLQW_SIZE",
                f"File size/payload mismatch: size={st_size} payload={total_payload_bytes} expected={expected_payload}",
            )

        info: dict[str, Any] = {
            "bytes": int(st_size),
            "num_linears": int(num_linears),
            "rot_mode": int(rot_mode),
            "iris_golden_crc32": f"0x{header_crc:08x}",
            "iris_step_device_fmix32": f"0x{iris_step:08x}",
            "iris_full_device_fmix32": f"0x{iris_full:08x}",
            "header_crc_ok": True,
        }
        if check_payload_crc:
            crc = 0
            pos = 128
            rem = int(total_payload_bytes)
            while rem > 0:
                chunk = _pread_exact(fd, min(rem, 4 * 1024 * 1024), pos)
                crc = zlib.crc32(chunk, crc) & 0xFFFFFFFF
                pos += len(chunk)
                rem -= len(chunk)
            if crc != payload_crc:
                raise SiliQwenError("SLQW_PAYLOAD_CRC", f"Payload CRC-32 mismatch: 0x{crc:08x} != 0x{payload_crc:08x}")
            info["payload_crc_ok"] = True
        return info
    finally:
        os.close(fd)


def verify_bundle(model_dir: pathlib.Path) -> dict[str, Any]:
    """Fail-closed verification of config.json, SHA256SUMS, verification_receipt.json, and .slqw v2."""
    cfg = json.loads(_read_text_nofollow(model_dir / "config.json"))
    verify_bartleby_config_parity(cfg)

    sums: dict[str, str] = {}
    for line in _read_text_nofollow(model_dir / "SHA256SUMS").splitlines():
        if not line.strip():
            continue
        m = re.fullmatch(r"([0-9a-f]{64})  (\S+)", line)
        if m is None:
            raise SiliQwenError("SHA256SUMS_FORMAT", f"Malformed SHA256SUMS line: {line!r}")
        digest, fname = m.group(1), m.group(2)
        target_path = _safe_rel_bundle_path(model_dir, fname)
        sums[fname] = digest
        actual = _sha256_file_nofollow(target_path)
        if actual != digest:
            raise SiliQwenError("SHA256_MISMATCH", f"SHA-256 mismatch for {fname}: {actual} != {digest}")

    actual_files = {fn for fn in os.listdir(model_dir) if fn != "SHA256SUMS" and not fn.startswith(".")}
    if set(sums.keys()) != actual_files:
        raise SiliQwenError(
            "SHA256SUMS_COVERAGE",
            f"SHA256SUMS file set mismatch: missing={sorted(actual_files - set(sums.keys()))} extra={sorted(set(sums.keys()) - actual_files)}",
        )

    rcpt = json.loads(_read_text_nofollow(model_dir / "verification_receipt.json"))
    if rcpt.get("schema") != "siliqwen.v3.verification_receipt.v1":
        raise SiliQwenError("RECEIPT_SCHEMA", f"Invalid schema in verification_receipt.json: {rcpt.get('schema')!r}")
    if rcpt.get("energy_power_status") != "UNCONTROLLED_LAPTOP_NOT_CLAIMED":
        raise SiliQwenError("RECEIPT_ENERGY_STATUS", "Invalid energy_power_status in verification_receipt.json")
    fmap = rcpt.get("file_sha256")
    if not isinstance(fmap, dict) or set(fmap.keys()) != (set(sums.keys()) - {"verification_receipt.json"}):
        raise SiliQwenError("RECEIPT_FILE_KEYS", "Receipt file_sha256 keyset mismatch against SHA256SUMS")
    for fname, digest in fmap.items():
        if sums.get(fname) != digest:
            raise SiliQwenError("RECEIPT_FILE_SHA", f"Receipt file_sha256 mismatch for {fname}")

    slqw_name = cfg.get("siliqwen_slqw_file", "siliqwen_2.0_u1_mxfp8.slqw")
    slqw_art = rcpt.get("slqw_v2_artifact")
    if not isinstance(slqw_art, dict):
        raise SiliQwenError("RECEIPT_SLQW_ARTIFACT", "Missing or invalid slqw_v2_artifact in verification_receipt.json")
    if slqw_art.get("slqw_filename") != slqw_name:
        raise SiliQwenError("RECEIPT_SLQW_NAME", f"Receipt slqw_filename mismatch: {slqw_art.get('slqw_filename')!r} != {slqw_name!r}")
    exp_slqw_sha = slqw_art.get("slqw_sha256")
    if not isinstance(exp_slqw_sha, str) or re.fullmatch(r"[0-9a-f]{64}", exp_slqw_sha) is None:
        raise SiliQwenError("RECEIPT_SLQW_SHA_FMT", "Invalid slqw_sha256 in verification_receipt.json")
    if sums.get(slqw_name) != exp_slqw_sha:
        raise SiliQwenError("RECEIPT_SLQW_SHA", f"On-disk .slqw SHA-256 mismatch: {sums.get(slqw_name)} != {exp_slqw_sha}")
    slqw_info = verify_slqw_container(_safe_rel_bundle_path(model_dir, slqw_name), check_payload_crc=True)
    if slqw_art.get("slqw_bytes") != slqw_info["bytes"]:
        raise SiliQwenError("RECEIPT_SLQW_BYTES", f"On-disk .slqw bytes mismatch: {slqw_info['bytes']} != {slqw_art.get('slqw_bytes')}")
    return {
        "verify": "PASS",
        "files_verified": len(sums),
        "config_parity_fields": len(EXPECTED_CONFIG_PARITY),
        "slqw": slqw_info,
    }


def _rot_h163_torch(dev: Any, dtype: Any) -> Any:
    import torch

    blk16 = torch.tensor(
        [[-1.0 if ((m >> c) & 1) else 1.0 for c in range(16)] for m in HAD163_ROW_NEG_MASKS],
        device=dev,
        dtype=torch.float32,
    ) * 0.25
    return blk16.to(dtype).contiguous()


def _kv_h8_had163_matrix(seed_d: int, seed_s: int, dev: Any) -> Any:
    import torch

    d_diag = torch.tensor(_make_rademacher_diag_int(seed_d, 128), device=dev, dtype=torch.float32)
    s_diag = torch.tensor(_make_rademacher_diag_int(seed_s, 128), device=dev, dtype=torch.float32)
    h8 = torch.tensor(SYLVESTER_H8_INT, device=dev, dtype=torch.float32) / math.sqrt(8.0)
    had16 = _rot_h163_torch(dev, torch.float32)
    i8 = torch.eye(8, device=dev, dtype=torch.float32)
    i16 = torch.eye(16, device=dev, dtype=torch.float32)
    stage1 = torch.kron(i8, had16) * d_diag.unsqueeze(0)
    stage2 = (torch.kron(h8, i16) * s_diag.unsqueeze(0)) @ stage1
    return stage2.contiguous()


def _quant_dequant_scalar_rht(x: Any, r_mat: Any, cent: Any, thr: Any, *, bits: int) -> Any:
    import torch

    xr = torch.matmul(x.float(), r_mat.t())
    max_abs = xr.abs().amax(dim=-1, keepdim=True)
    max_c = float(cent[-1].item())
    if bits == 3:
        scale = (max_abs / max_c).clamp(min=1e-6).to(torch.float8_e4m3fn).float()
    else:
        scale = (max_abs / max_c).clamp(min=2.0 ** -16).to(torch.float8_e5m2).float()
    z = xr / scale
    idx = torch.bucketize(z, thr.to(x.device))
    zq = cent.to(x.device)[idx]
    return torch.matmul(zq * scale, r_mat)


def _dequant_slqw_linear(
    fd: int,
    u4_base: int,
    sc_base: int,
    mx_w_base: int,
    mx_s_base: int,
    total_u4: int,
    total_mx: int,
    desc: tuple[Any, ...],
    rot_h163: Any,
    dev: Any,
) -> Any:
    import numpy as np
    import torch

    _, _, qfmt, out_f, in_f, _, grp_off = desc
    n_grp = (out_f * in_f) // 32
    if qfmt == SLQW_FMT_U1_G32:
        if grp_off + n_grp > total_u4:
            raise SiliQwenError("SLQW_U1_OOB", f"U-1 group offset out of bounds: {grp_off}+{n_grp} > {total_u4}")
        raw_u4 = np.frombuffer(_pread_exact(fd, n_grp * 16, u4_base + grp_off * 16), dtype=np.uint8)
        raw_sc = np.frombuffer(_pread_exact(fd, n_grp * 2, sc_base + grp_off * 2), dtype=np.float16)
        u4_t = torch.from_numpy(raw_u4.copy()).to(dev)
        lo = (((u4_t & 0x0F) ^ 8).to(torch.int16) - 8).to(torch.bfloat16)
        hi = ((((u4_t >> 4) & 0x0F) ^ 8).to(torch.int16) - 8).to(torch.bfloat16)
        nib = torch.stack((lo, hi), dim=-1).view(n_grp, 32)
        sc = torch.from_numpy(raw_sc.copy()).to(dev=dev, dtype=torch.bfloat16).view(n_grp, 1)
        w_rot = (nib * sc).view(n_grp * 2, 16)
        return (w_rot @ rot_h163).view(out_f, in_f)
    if qfmt == SLQW_FMT_MXFP8_G32:
        if grp_off + n_grp > total_mx:
            raise SiliQwenError("SLQW_MXFP8_OOB", f"MXFP8 group offset out of bounds: {grp_off}+{n_grp} > {total_mx}")
        raw_w = np.frombuffer(_pread_exact(fd, n_grp * 32, mx_w_base + grp_off * 32), dtype=np.uint8)
        raw_s = np.frombuffer(_pread_exact(fd, n_grp, mx_s_base + grp_off), dtype=np.uint8)
        w_fp8 = torch.from_numpy(raw_w.copy()).to(dev).view(torch.float8_e4m3fn).to(torch.float32).view(n_grp, 32)
        exp_i = torch.from_numpy(raw_s.copy()).to(dev=dev, dtype=torch.int32) - 127
        sc = torch.ldexp(torch.ones((n_grp, 1), device=dev, dtype=torch.float32), exp_i.view(n_grp, 1))
        return (w_fp8 * sc).to(torch.bfloat16).view(out_f, in_f)
    raise SiliQwenError("SLQW_QFMT", f"Unsupported qfmt={qfmt}")


def load_slqw_weights(slqw_path: pathlib.Path, dev: Any) -> dict[str, Any]:
    """Load and verify `.slqw v2` quantized weights onto `dev`."""
    import torch

    verify_slqw_container(slqw_path, check_payload_crc=False)
    fd = _open_reg_nofollow(slqw_path)
    try:
        st_size = os.fstat(fd).st_size
        hdr = struct.unpack("<12I4Q2f10I", _pread_exact(fd, 128, 0))
        num_layers, _, _, _, num_q_heads, num_kv_heads, head_dim = hdr[2:9]
        num_linears = hdr[9]
        total_u4, total_mx, total_nb = int(hdr[12]), int(hdr[13]), int(hdr[14])
        meta_prefix_bytes = num_linears * 32 + num_layers * 88 + (head_dim // 2) * 4
        meta_prefix = _pread_exact(fd, meta_prefix_bytes, 128)
        linears = [struct.unpack_from("<6IQ", meta_prefix, i * 32) for i in range(num_linears)]
        layer_off = num_linears * 32
        layers_meta = [struct.unpack_from("<10I6Q", meta_prefix, layer_off + l * 88) for l in range(num_layers)]
        inv_off = layer_off + num_layers * 88
        inv_freq_bytes = meta_prefix[inv_off : inv_off + (head_dim // 2) * 4]
        inv_freq = torch.frombuffer(bytearray(inv_freq_bytes), dtype=torch.float32).to(dev)
        nb_base = 128 + len(meta_prefix)
        nb_bytes = _pread_exact(fd, total_nb * 4, nb_base)
        nb_t = torch.frombuffer(bytearray(nb_bytes), dtype=torch.float32).to(dev)
        u4_base = nb_base + total_nb * 4
        sc_base = u4_base + total_u4 * 16
        mx_w_base = sc_base + total_u4 * 2
        mx_s_base = mx_w_base + total_mx * 32
        rot_h163 = _rot_h163_torch(dev, torch.bfloat16)
        require(st_size == mx_s_base + total_mx, "SLQW_SIZE", "Unexpected .slqw file size")

        def _deq(desc: tuple[Any, ...]) -> Any:
            return _dequant_slqw_linear(fd, u4_base, sc_base, mx_w_base, mx_s_base, total_u4, total_mx, desc, rot_h163, dev)

        layers_w: list[dict[str, Any]] = []
        q_dim = num_q_heads * head_dim
        kv_dim = num_kv_heads * head_dim
        for expected_l, lm in enumerate(layers_meta):
            (layer_idx, is_mxfp8, lin_q, lin_k, lin_v, lin_o, lin_g, lin_u, lin_d, _pad0,
             off_in_nw, off_pa_nw, off_bq, off_bk, off_bv, _pad1) = lm
            exp_mxfp8 = 1 if expected_l in (0, num_layers - 1) else 0
            if layer_idx != expected_l or is_mxfp8 != exp_mxfp8:
                raise SiliQwenError("SLQW_LAYER_META", f"Layer {expected_l} metadata mismatch idx={layer_idx} is_mxfp8={is_mxfp8}")
            for li in (lin_q, lin_k, lin_v, lin_o, lin_g, lin_u, lin_d):
                if li >= num_linears:
                    raise SiliQwenError("SLQW_LINEAR_IDX", f"Layer {expected_l} linear index out of range: {li}")
            for off_v, span in ((off_in_nw, QWEN2_HIDDEN_SIZE), (off_pa_nw, QWEN2_HIDDEN_SIZE), (off_bq, q_dim), (off_bk, kv_dim), (off_bv, kv_dim)):
                if off_v + span > total_nb:
                    raise SiliQwenError("SLQW_NB_OOB", f"Layer {expected_l} norm/bias offset out of bounds: {off_v}+{span} > {total_nb}")
            layers_w.append({
                "q_proj": _deq(linears[lin_q]),
                "k_proj": _deq(linears[lin_k]),
                "v_proj": _deq(linears[lin_v]),
                "o_proj": _deq(linears[lin_o]),
                "gate_proj": _deq(linears[lin_g]),
                "up_proj": _deq(linears[lin_u]),
                "down_proj": _deq(linears[lin_d]),
                "in_nw": nb_t[off_in_nw : off_in_nw + QWEN2_HIDDEN_SIZE].to(torch.bfloat16),
                "pa_nw": nb_t[off_pa_nw : off_pa_nw + QWEN2_HIDDEN_SIZE].to(torch.bfloat16),
                "q_bias": nb_t[off_bq : off_bq + q_dim].to(torch.bfloat16),
                "k_bias": nb_t[off_bk : off_bk + kv_dim].to(torch.bfloat16),
                "v_bias": nb_t[off_bv : off_bv + kv_dim].to(torch.bfloat16),
            })
        w_emb = _deq(linears[num_layers * 7])
        final_off = total_nb - QWEN2_HIDDEN_SIZE
        final_nw = nb_t[final_off : final_off + QWEN2_HIDDEN_SIZE].to(torch.bfloat16)
        return {"w_emb": w_emb, "layers": layers_w, "final_nw": final_nw, "inv_freq": inv_freq}
    finally:
        os.close(fd)


def run_generate(model_dir: pathlib.Path, prompt: str, kv_mode: str, max_new_tokens: int, device_str: str) -> str:
    """Run SiliQwen-3.0 generation with 0-bpw k_bias RoPE separation and explicit CPU fallback guard."""
    import torch
    import torch.nn.functional as f_nn
    from transformers import AutoTokenizer

    if kv_mode not in ("h8_had163_3b3b", "h8_had163_3b2b", "bf16"):
        raise ValueError(f"Unsupported kv_mode: {kv_mode!r}")
    if device_str.startswith("cuda") and not torch.cuda.is_available():
        raise SiliQwenError(
            "CUDA_UNAVAILABLE",
            "CUDA requested but torch.cuda.is_available() is False; pass --device cpu for explicit CPU fallback.",
        )
    dev = torch.device(device_str)
    slqw_name = json.loads(_read_text_nofollow(model_dir / "config.json"))["siliqwen_slqw_file"]
    slqw_path = _safe_rel_bundle_path(model_dir, slqw_name)
    tok = AutoTokenizer.from_pretrained(str(model_dir), local_files_only=True)
    weights = load_slqw_weights(slqw_path, dev)

    cent3 = torch.tensor([-2.1519927, -1.3439093, -0.7560053, -0.2450942, 0.2450942, 0.7560053, 1.3439093, 2.1519927], dtype=torch.float32)
    thr3 = 0.5 * (cent3[:-1] + cent3[1:])
    cent2 = torch.tensor([-1.5104176, -0.4527800, 0.4527800, 1.5104176], dtype=torch.float32)
    thr2 = 0.5 * (cent2[:-1] + cent2[1:])
    k_mats = [_kv_h8_had163_matrix(KV_D_SEED_BASE + l * 2, KV_S_SEED_BASE + l * 2, dev) for l in range(QWEN2_NUM_LAYERS)]
    v_mats = [_kv_h8_had163_matrix(KV_D_SEED_BASE + l * 2 + 1, KV_S_SEED_BASE + l * 2 + 1, dev) for l in range(QWEN2_NUM_LAYERS)]

    def _rope(x: Any, cos: Any, sin: Any) -> Any:
        h = x.shape[-1] // 2
        x0, x1 = x[..., :h], x[..., h:]
        return torch.cat((x0 * cos - x1 * sin, x1 * cos + x0 * sin), dim=-1)

    def _rmsnorm(x: Any, w: Any) -> Any:
        xf = x.float()
        return (xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + QWEN2_RMS_NORM_EPS)).to(x.dtype) * w

    ids = [QWEN2_BOS_TOKEN_ID] + [int(x) for x in tok.encode(prompt, add_special_tokens=False)]
    kv_cache: list[tuple[Any, Any]] = [(None, None) for _ in range(QWEN2_NUM_LAYERS)]
    generated: list[int] = []

    with torch.inference_mode():
        cur_t = torch.tensor([ids], device=dev, dtype=torch.long)
        pos_start = 0
        for _ in range(max_new_tokens):
            bsz, slen = cur_t.shape
            h = f_nn.embedding(cur_t, weights["w_emb"])
            pos = torch.arange(pos_start, pos_start + slen, device=dev, dtype=torch.float32)
            ang = pos.unsqueeze(-1) * weights["inv_freq"].unsqueeze(0)
            cos_p, sin_p = ang.cos()[None, None, :, :], ang.sin()[None, None, :, :]

            for l_idx, lw in enumerate(weights["layers"]):
                xn = _rmsnorm(h, lw["in_nw"])
                q = (f_nn.linear(xn, lw["q_proj"], lw["q_bias"])).view(bsz, slen, QWEN2_NUM_ATTN_HEADS, QWEN2_HEAD_DIM).transpose(1, 2)
                k_lin = f_nn.linear(xn, lw["k_proj"]).view(bsz, slen, QWEN2_NUM_KV_HEADS, QWEN2_HEAD_DIM).transpose(1, 2)
                v = f_nn.linear(xn, lw["v_proj"], lw["v_bias"]).view(bsz, slen, QWEN2_NUM_KV_HEADS, QWEN2_HEAD_DIM).transpose(1, 2)

                q_r = _rope(q.float(), cos_p, sin_p)
                k_lin_r = _rope(k_lin.float(), cos_p, sin_p)
                if kv_mode == "h8_had163_3b3b":
                    k_store = _quant_dequant_scalar_rht(k_lin_r, k_mats[l_idx], cent3, thr3, bits=3).to(torch.bfloat16)
                    v_store = _quant_dequant_scalar_rht(v, v_mats[l_idx], cent3, thr3, bits=3).to(torch.bfloat16)
                elif kv_mode == "h8_had163_3b2b":
                    k_store = _quant_dequant_scalar_rht(k_lin_r, k_mats[l_idx], cent3, thr3, bits=3).to(torch.bfloat16)
                    v_store = _quant_dequant_scalar_rht(v, v_mats[l_idx], cent2, thr2, bits=2).to(torch.bfloat16)
                else:
                    k_store = k_lin_r.to(torch.bfloat16)
                    v_store = v.to(torch.bfloat16)

                pk, pv = kv_cache[l_idx]
                if pk is not None:
                    k_full, v_full = torch.cat((pk, k_store), dim=2), torch.cat((pv, v_store), dim=2)
                else:
                    k_full, v_full = k_store, v_store
                kv_cache[l_idx] = (k_full, v_full)

                k_rep = k_full.repeat_interleave(6, dim=1).float()
                v_rep = v_full.repeat_interleave(6, dim=1).float()
                scores = torch.matmul(q_r, k_rep.transpose(-2, -1))
                t_tot = k_full.shape[2]
                t_all = torch.arange(t_tot, device=dev, dtype=torch.float32)
                ang_all = t_all.unsqueeze(-1) * weights["inv_freq"].unsqueeze(0)
                bk = lw["k_bias"].view(1, QWEN2_NUM_KV_HEADS, 1, QWEN2_HEAD_DIM).float()
                bk_r = _rope(bk, ang_all.cos()[None, None, :, :], ang_all.sin()[None, None, :, :]).repeat_interleave(6, dim=1)
                scores = (scores + torch.matmul(q_r, bk_r.transpose(-2, -1))) / math.sqrt(float(QWEN2_HEAD_DIM))
                if slen > 1:
                    mask = torch.triu(torch.full((slen, t_tot), float("-inf"), device=dev), diagonal=t_tot - slen + 1)
                    scores = scores + mask[None, None, :, :]
                attn = torch.matmul(f_nn.softmax(scores, dim=-1), v_rep).transpose(1, 2).contiguous().view(bsz, slen, QWEN2_HIDDEN_SIZE)
                h = h + f_nn.linear(attn.to(torch.bfloat16), lw["o_proj"])
                pm = _rmsnorm(h, lw["pa_nw"])
                h = h + f_nn.linear(f_nn.silu(f_nn.linear(pm, lw["gate_proj"])) * f_nn.linear(pm, lw["up_proj"]), lw["down_proj"])

            logits = f_nn.linear(_rmsnorm(h[:, -1, :], weights["final_nw"]), weights["w_emb"]).float()
            nxt = int(torch.argmax(logits, dim=-1).item())
            if nxt == 151645:
                break
            generated.append(nxt)
            pos_start += slen
            cur_t = torch.tensor([[nxt]], device=dev, dtype=torch.long)

    return tok.decode(generated, skip_special_tokens=True)


def main() -> int:
    parser = argparse.ArgumentParser(description="SiliQwen-3.0 Bundle Verifier & Reference Runner")
    parser.add_argument("--model-dir", type=pathlib.Path, required=True)
    parser.add_argument("--verify", action="store_true", help="Pure-stdlib integrity, config parity, receipt, & .slqw CRC check")
    parser.add_argument("--prompt", type=str, default=None, help="Prompt string for local generation")
    parser.add_argument("--kv-mode", choices=("h8_had163_3b3b", "h8_had163_3b2b", "bf16"), default="h8_had163_3b3b")
    parser.add_argument("--max-new-tokens", type=int, default=64)
    parser.add_argument("--device", type=str, default="cuda:0")
    args = parser.parse_args()

    model_dir = pathlib.Path(os.path.abspath(str(args.model_dir)))
    if args.verify:
        res = verify_bundle(model_dir)
        sys.stdout.write(json.dumps(res, indent=2, sort_keys=True) + "\n")
        return 0
    if args.prompt is not None:
        out = run_generate(model_dir, args.prompt, args.kv_mode, args.max_new_tokens, args.device)
        sys.stdout.write(out + "\n")
        return 0
    parser.print_help(sys.stderr)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
