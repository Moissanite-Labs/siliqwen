#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Standalone Fail-Closed Pre-Load Verification CLI for SiliQwen 2.0 (.slqw v2)."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import stat
import struct
import sys
from typing import Any
import zlib

_HERE = Path(__file__).resolve().parent
_DEFAULT_RELEASE_DIR = Path(".")
_SLQW_MAGIC = 0x534C5157
_SLQW_VERSION = 2
_SLQW_HEADER_BYTES = 128
_SLQW_NUM_LINEARS = 197
_SLQW_NUM_LAYERS = 28
_SLQW_HIDDEN_SIZE = 1536
_SLQW_INTERM_SIZE = 8960
_SLQW_VOCAB_SIZE = 151936
_SLQW_NUM_ATTN_HEADS = 12
_SLQW_NUM_KV_HEADS = 2
_SLQW_HEAD_DIM = 128
_SLQW_NORM_BIAS_F32_COUNT = 144896
_SLQW_FMT_U1_G32 = 1
_SLQW_FMT_MXFP8_G32 = 2
_SLQW_META_PREFIX_BYTES = (_SLQW_NUM_LINEARS * 32) + (_SLQW_NUM_LAYERS * 88) + ((_SLQW_HEAD_DIM // 2) * 4)
_MAX_JSON_BYTES = 16 * 1024 * 1024
_MAX_WEIGHT_BYTES = 4 * 1024 * 1024 * 1024
_EXPECTED_RECEIPT_SCHEMA = "aletheia.siliqwen_v2_release_receipt.v1"
_EXPECTED_ENERGY_STATUS = "UNCONTROLLED_LAPTOP_NOT_CLAIMED"
_HEX64_RE = re.compile(r"^[0-9a-f]{64}$")
_HEX8_RE = re.compile(r"^0x[0-9a-f]{8}$")
_EXPECTED_LINEAR_SHAPES = {
    0: (_SLQW_NUM_ATTN_HEADS * _SLQW_HEAD_DIM, _SLQW_HIDDEN_SIZE),
    1: (_SLQW_NUM_KV_HEADS * _SLQW_HEAD_DIM, _SLQW_HIDDEN_SIZE),
    2: (_SLQW_NUM_KV_HEADS * _SLQW_HEAD_DIM, _SLQW_HIDDEN_SIZE),
    3: (_SLQW_HIDDEN_SIZE, _SLQW_NUM_ATTN_HEADS * _SLQW_HEAD_DIM),
    4: (_SLQW_INTERM_SIZE, _SLQW_HIDDEN_SIZE),
    5: (_SLQW_INTERM_SIZE, _SLQW_HIDDEN_SIZE),
    6: (_SLQW_HIDDEN_SIZE, _SLQW_INTERM_SIZE),
    7: (_SLQW_VOCAB_SIZE, _SLQW_HIDDEN_SIZE),
}


class SiliQwen2VerifyPreloadError(RuntimeError):
    """Fail-closed pure-stdlib verification error raised before loading model weights."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(f"[{code}] {message}")
        self.code = code
        self.message = message


def _require_pre(cond: bool, code: str, msg: str) -> None:
    if cond is not True:
        raise SiliQwen2VerifyPreloadError(code, msg)


def _check_no_symlink_ancestors_pre(path: Path) -> None:
    for anc in path.absolute().parents:
        if anc.is_symlink():
            raise SiliQwen2VerifyPreloadError("SYMLINK_ANCESTOR_FORBIDDEN", anc.name)


def _open_regular_safe(path: Path, release_dir: Path, *, max_bytes: int) -> tuple[int, os.stat_result]:
    _check_no_symlink_ancestors_pre(path)
    o_nofollow = getattr(os, "O_NOFOLLOW", 0)
    o_nonblock = getattr(os, "O_NONBLOCK", 0)
    try:
        fd = os.open(path, os.O_RDONLY | o_nofollow | o_nonblock)
    except OSError as exc:
        raise SiliQwen2VerifyPreloadError("OPEN_REGULAR_FAILED", f"{path.name}: {exc}") from exc
    try:
        fst = os.fstat(fd)
        _require_pre(stat.S_ISREG(fst.st_mode), "NOT_REGULAR_FD", path.name)
        _require_pre(fst.st_size <= max_bytes, "FILE_TOO_LARGE_FD", f"{path.name}: {fst.st_size} > {max_bytes}")
        _require_pre(release_dir.is_dir() and not release_dir.is_symlink(), "BAD_RELEASE_DIR", release_dir.name)
    except Exception:
        os.close(fd)
        raise
    return fd, fst


def _read_regular_bytes_pre(path: Path, release_dir: Path, *, max_bytes: int) -> bytes:
    fd, fst = _open_regular_safe(path, release_dir, max_bytes=max_bytes)
    try:
        chunks: list[bytes] = []
        tot = 0
        while True:
            blk = os.read(fd, 1 << 20)
            if not blk:
                break
            tot += len(blk)
            _require_pre(tot <= max_bytes, "FILE_SIZE_GREW", path.name)
            chunks.append(blk)
        _require_pre(tot == fst.st_size, "FILE_SIZE_CHANGED", path.name)
        return b"".join(chunks)
    finally:
        os.close(fd)


def _sha256_regular_file(path: Path, release_dir: Path, *, max_bytes: int) -> str:
    fd, fst = _open_regular_safe(path, release_dir, max_bytes=max_bytes)
    try:
        h = hashlib.sha256()
        tot = 0
        while True:
            blk = os.read(fd, 1 << 20)
            if not blk:
                break
            tot += len(blk)
            _require_pre(tot <= max_bytes, "FILE_SIZE_GREW", path.name)
            h.update(blk)
        _require_pre(tot == fst.st_size, "FILE_SIZE_CHANGED", path.name)
        return h.hexdigest()
    finally:
        os.close(fd)


def _sha256_and_crc32_regular_file(path: Path, release_dir: Path, *, max_bytes: int) -> tuple[str, int, bytes, bytes, int]:
    fd, fst = _open_regular_safe(path, release_dir, max_bytes=max_bytes)
    try:
        h = hashlib.sha256()
        head_chunks: list[bytes] = []
        meta_chunks: list[bytes] = []
        head_len = 0
        meta_len = 0
        payload_crc = 0
        tot = 0
        while True:
            blk = os.read(fd, 1 << 20)
            if not blk:
                break
            tot += len(blk)
            _require_pre(tot <= max_bytes, "FILE_SIZE_GREW", path.name)
            h.update(blk)
            if head_len < _SLQW_HEADER_BYTES:
                need = _SLQW_HEADER_BYTES - head_len
                head_chunks.append(blk[:need])
                rem = blk[need:]
                head_len += len(head_chunks[-1])
                if rem:
                    payload_crc = zlib.crc32(rem, payload_crc) & 0xFFFFFFFF
                    if meta_len < _SLQW_META_PREFIX_BYTES:
                        mneed = _SLQW_META_PREFIX_BYTES - meta_len
                        meta_chunks.append(rem[:mneed])
                        meta_len += len(meta_chunks[-1])
            else:
                payload_crc = zlib.crc32(blk, payload_crc) & 0xFFFFFFFF
                if meta_len < _SLQW_META_PREFIX_BYTES:
                    mneed = _SLQW_META_PREFIX_BYTES - meta_len
                    meta_chunks.append(blk[:mneed])
                    meta_len += len(meta_chunks[-1])
        _require_pre(tot == fst.st_size, "FILE_SIZE_CHANGED", path.name)
        return h.hexdigest(), payload_crc, b"".join(head_chunks), b"".join(meta_chunks), tot
    finally:
        os.close(fd)


def _load_json_strict(raw_bytes: bytes, label: str) -> Any:
    def _bad_const(tok: str) -> Any:
        raise SiliQwen2VerifyPreloadError("NON_FINITE_JSON", f"{label}: invalid token {tok}")

    def _reject_dups(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for k, v in pairs:
            if k in out:
                raise SiliQwen2VerifyPreloadError("DUP_JSON_KEY", f"{label}: duplicate key {k}")
            out[k] = v
        return out

    return json.loads(raw_bytes.decode("utf-8"), parse_constant=_bad_const, object_pairs_hook=_reject_dups)


def validate_slqw_header_and_metadata(hdr: bytes, meta_prefix: bytes, slqw_size: int) -> dict[str, Any]:
    """Validate all 128-byte header fields, section sizes, 197 monotonic disjoint linears, 28 layers, and inv_freq."""
    _require_pre(len(hdr) == _SLQW_HEADER_BYTES, "SLQW_TRUNCATED_HEADER", str(len(hdr)))
    unpacked = struct.unpack("<12I4Q2f10I", hdr)
    (
        magic, version, num_layers, hidden_size, interm_size, vocab_size,
        num_attn_heads, num_kv_heads, head_dim, num_linears, rot_mode, flags,
        total_u4_groups, total_mxfp8_groups, total_norm_bias_f32, total_payload_bytes,
        rms_norm_eps, rope_theta, iris_step_fmix32, iris_full_fmix32,
        total_payload_crc32, iris_golden_crc32,
    ) = unpacked[:22]

    _require_pre(magic == _SLQW_MAGIC and version == _SLQW_VERSION, "SLQW_BAD_MAGIC_OR_VERSION", f"0x{magic:08x} v{version}")
    _require_pre(
        num_layers == _SLQW_NUM_LAYERS
        and hidden_size == _SLQW_HIDDEN_SIZE
        and interm_size == _SLQW_INTERM_SIZE
        and vocab_size == _SLQW_VOCAB_SIZE
        and num_attn_heads == _SLQW_NUM_ATTN_HEADS
        and num_kv_heads == _SLQW_NUM_KV_HEADS
        and head_dim == _SLQW_HEAD_DIM
        and num_linears == _SLQW_NUM_LINEARS
        and total_norm_bias_f32 == _SLQW_NORM_BIAS_F32_COUNT,
        "SLQW_ARCH_MISMATCH",
        f"layers={num_layers} hidden={hidden_size} interm={interm_size} vocab={vocab_size} linears={num_linears}",
    )
    _require_pre(rot_mode == 1 and flags == 1, "SLQW_ROT_OR_FLAGS_MISMATCH", f"rot={rot_mode} flags={flags}")
    _require_pre(
        isinstance(rms_norm_eps, float) and rms_norm_eps == rms_norm_eps and abs(rms_norm_eps - 1e-6) <= 1e-12
        and isinstance(rope_theta, float) and rope_theta == rope_theta and abs(rope_theta - 1e6) <= 1e-3,
        "SLQW_NUMERIC_PARAM_MISMATCH",
        f"eps={rms_norm_eps} theta={rope_theta}",
    )

    calc_hcrc = zlib.crc32(hdr[104:128], zlib.crc32(hdr[:100], 0)) & 0xFFFFFFFF
    _require_pre(calc_hcrc == iris_golden_crc32, "SLQW_HEADER_CRC32_MISMATCH", f"0x{calc_hcrc:08x} != 0x{iris_golden_crc32:08x}")

    expected_payload = (
        _SLQW_META_PREFIX_BYTES
        + (total_norm_bias_f32 * 4)
        + (total_u4_groups * 18)
        + (total_mxfp8_groups * 33)
    )
    _require_pre(total_payload_bytes == expected_payload, "SLQW_SECTION_ACCOUNTING_MISMATCH",
                 f"{total_payload_bytes} != {expected_payload}")
    _require_pre(slqw_size == _SLQW_HEADER_BYTES + expected_payload, "SLQW_PAYLOAD_SIZE_MISMATCH",
                 f"{slqw_size} != {_SLQW_HEADER_BYTES + expected_payload}")

    _require_pre(len(meta_prefix) == _SLQW_META_PREFIX_BYTES, "SLQW_TRUNCATED_METADATA", str(len(meta_prefix)))
    lin_bytes_end = _SLQW_NUM_LINEARS * 32
    lay_bytes_end = lin_bytes_end + _SLQW_NUM_LAYERS * 88
    linears = [struct.unpack_from("<6IQ", meta_prefix, i * 32) for i in range(_SLQW_NUM_LINEARS)]
    layers = [struct.unpack_from("<10I6Q", meta_prefix, lin_bytes_end + l * 88) for l in range(_SLQW_NUM_LAYERS)]
    inv_freq = struct.unpack_from(f"<{_SLQW_HEAD_DIM // 2}f", meta_prefix, lay_bytes_end)

    for idx_f, val_f in enumerate(inv_freq):
        exp_f = 1.0 / (rope_theta ** (float(2 * idx_f) / float(_SLQW_HEAD_DIM)))
        _require_pre(abs(val_f - exp_f) <= 1e-5 * max(1.0, exp_f), "SLQW_INV_FREQ_MISMATCH", f"idx={idx_f}")

    accounted_u4 = 0
    accounted_mx = 0
    prev_u4_end = 0
    prev_mx_end = 0
    for idx_l, ld in enumerate(linears):
        l_idx, kind, qfmt, out_f, in_f, _, grp_off = ld
        exp_shape = _EXPECTED_LINEAR_SHAPES.get(kind)
        _require_pre(exp_shape is not None and (out_f, in_f) == exp_shape and (in_f % 32) == 0,
                     "SLQW_LINEAR_SHAPE_MISMATCH", f"lin={idx_l} kind={kind} shape=({out_f},{in_f})")
        n_grp = (out_f * in_f) // 32
        if qfmt == _SLQW_FMT_U1_G32:
            _require_pre(grp_off >= prev_u4_end, "SLQW_LINEAR_U4_OVERLAP", f"lin={idx_l} off={grp_off} < {prev_u4_end}")
            _require_pre(grp_off + n_grp <= total_u4_groups, "SLQW_LINEAR_U4_OOB", str(idx_l))
            prev_u4_end = grp_off + n_grp
            accounted_u4 += n_grp
        elif qfmt == _SLQW_FMT_MXFP8_G32:
            _require_pre(grp_off >= prev_mx_end, "SLQW_LINEAR_MX_OVERLAP", f"lin={idx_l} off={grp_off} < {prev_mx_end}")
            _require_pre(grp_off + n_grp <= total_mxfp8_groups, "SLQW_LINEAR_MX_OOB", str(idx_l))
            prev_mx_end = grp_off + n_grp
            accounted_mx += n_grp
        else:
            raise SiliQwen2VerifyPreloadError("SLQW_UNKNOWN_QUANT_FMT", f"lin={idx_l} fmt={qfmt}")
    _require_pre(accounted_u4 == total_u4_groups and accounted_mx == total_mxfp8_groups,
                 "SLQW_GROUP_TOTAL_MISMATCH", f"u4={accounted_u4}/{total_u4_groups} mx={accounted_mx}/{total_mxfp8_groups}")

    lm_d = linears[_SLQW_NUM_LINEARS - 1]
    _require_pre(lm_d[0] == 0 and lm_d[1] == 7 and lm_d[2] == _SLQW_FMT_U1_G32 and (lm_d[3], lm_d[4]) == (_SLQW_VOCAB_SIZE, _SLQW_HIDDEN_SIZE),
                 "SLQW_LM_HEAD_MISMATCH", str(lm_d))

    seen_lin: set[int] = set()
    prev_nb_end = 0
    q_dim = _SLQW_NUM_ATTN_HEADS * _SLQW_HEAD_DIM
    kv_dim = _SLQW_NUM_KV_HEADS * _SLQW_HEAD_DIM
    for l_idx, ly in enumerate(layers):
        ly_i, is_mx, lq, lk, lv, lo, lg, lu, ld_i, _, off_in, off_pa, off_bq, off_bk, off_bv, _ = ly
        exp_mx = 1 if l_idx in (0, _SLQW_NUM_LAYERS - 1) else 0
        _require_pre(ly_i == l_idx and is_mx == exp_mx, "SLQW_LAYER_MXFP8_MISMATCH", f"layer={l_idx} is_mx={is_mx}")
        exp_fmt = _SLQW_FMT_MXFP8_G32 if is_mx else _SLQW_FMT_U1_G32
        for k_expect, lin_id in enumerate((lq, lk, lv, lo, lg, lu, ld_i)):
            _require_pre(0 <= lin_id < (_SLQW_NUM_LINEARS - 1) and lin_id not in seen_lin,
                         "SLQW_LAYER_LINEAR_INDEX_ERR", f"layer={l_idx} lin={lin_id}")
            seen_lin.add(lin_id)
            ld_row = linears[lin_id]
            _require_pre(ld_row[0] == l_idx and ld_row[1] == k_expect and ld_row[2] == exp_fmt,
                         "SLQW_LAYER_LINEAR_FMT_ERR", f"layer={l_idx} lin={lin_id}")
        _require_pre(
            off_in >= prev_nb_end
            and off_pa >= off_in + _SLQW_HIDDEN_SIZE
            and off_bq >= off_pa + _SLQW_HIDDEN_SIZE
            and off_bk >= off_bq + q_dim
            and off_bv >= off_bk + kv_dim
            and off_bv + kv_dim + _SLQW_HIDDEN_SIZE <= total_norm_bias_f32,
            "SLQW_NORM_BIAS_OOB_OR_OVERLAP",
            str(l_idx),
        )
        prev_nb_end = off_bv + kv_dim

    return {
        "rot_mode": rot_mode,
        "total_u4_groups": total_u4_groups,
        "total_mxfp8_groups": total_mxfp8_groups,
        "iris_step_device_fmix32": f"0x{iris_step_fmix32:08x}",
        "iris_full_device_fmix32": f"0x{iris_full_fmix32:08x}",
        "total_payload_crc32": total_payload_crc32,
        "iris_golden_crc32": f"0x{iris_golden_crc32:08x}",
    }


def verify_release_bundle_pre_load(release_dir: Path) -> dict[str, Any]:
    """Fail-closed pure-stdlib verification of receipt, config, file manifest, and .slqw v2 before loading weights."""
    _check_no_symlink_ancestors_pre(release_dir)
    _require_pre(release_dir.is_dir() and not release_dir.is_symlink(), "BAD_RELEASE_DIR", str(release_dir))

    rcpt_path = release_dir / "verification_receipt.json"
    rcpt_raw = _read_regular_bytes_pre(rcpt_path, release_dir, max_bytes=_MAX_JSON_BYTES)
    rcpt = _load_json_strict(rcpt_raw, "verification_receipt.json")
    _require_pre(isinstance(rcpt, dict), "BAD_RECEIPT_TYPE", "receipt must be JSON object")
    _require_pre(rcpt.get("schema") == _EXPECTED_RECEIPT_SCHEMA, "BAD_RECEIPT_SCHEMA", str(rcpt.get("schema")))
    _require_pre(rcpt.get("energy_power_status") == _EXPECTED_ENERGY_STATUS, "BAD_ENERGY_STATUS", str(rcpt.get("energy_power_status")))

    gates = rcpt.get("gates")
    _require_pre(isinstance(gates, dict), "MISSING_RECEIPT_GATES", "gates required in receipt")
    for gk in ("quality_sqnr_nll_pass", "runtime_sass_parity_fault_pass", "overall_pass"):
        _require_pre(isinstance(gates.get(gk), bool), "BAD_GATE_BOOL", f"gates.{gk} must be bool")
        _require_pre(gates.get(gk) is True, "GATES_NOT_PASS", f"gates.{gk} must be True")
    _require_pre(rcpt.get("overall_pass") is True, "RECEIPT_OVERALL_NOT_PASS", "overall_pass must be True")
    _require_pre(rcpt.get("status") == "PROMOTE_U1", "BAD_RECEIPT_STATUS", str(rcpt.get("status")))

    exp_slqw_sha = rcpt.get("slqw_sha256")
    _require_pre(isinstance(exp_slqw_sha, str) and bool(_HEX64_RE.fullmatch(exp_slqw_sha)), "MISSING_SLQW_SHA256", str(exp_slqw_sha))
    exp_slqw_bytes = rcpt.get("slqw_bytes")
    _require_pre(isinstance(exp_slqw_bytes, int) and not isinstance(exp_slqw_bytes, bool) and exp_slqw_bytes > 0,
                 "BAD_SLQW_BYTES", str(exp_slqw_bytes))
    exp_slqw_name = rcpt.get("slqw_filename")
    _require_pre(isinstance(exp_slqw_name, str) and bool(exp_slqw_name) and "/" not in exp_slqw_name and ".." not in exp_slqw_name,
                 "BAD_SLQW_FILENAME", str(exp_slqw_name))
    exp_step_iris = rcpt.get("iris_step_device_fmix32")
    exp_full_iris = rcpt.get("iris_full_device_fmix32")
    exp_golden_crc = rcpt.get("iris_golden_crc32")
    _require_pre(isinstance(exp_step_iris, str) and bool(_HEX8_RE.fullmatch(exp_step_iris)), "MISSING_STEP_IRIS_FMIX32", str(exp_step_iris))
    _require_pre(isinstance(exp_full_iris, str) and bool(_HEX8_RE.fullmatch(exp_full_iris)), "MISSING_FULL_IRIS_FMIX32", str(exp_full_iris))
    _require_pre(isinstance(exp_golden_crc, str) and bool(_HEX8_RE.fullmatch(exp_golden_crc)), "MISSING_IRIS_GOLDEN", str(exp_golden_crc))

    slqw_path = release_dir / exp_slqw_name
    slqw_sha, payload_crc, hdr, meta_prefix, slqw_size = _sha256_and_crc32_regular_file(
        slqw_path, release_dir, max_bytes=_MAX_WEIGHT_BYTES,
    )
    _require_pre(slqw_sha == exp_slqw_sha, "SLQW_SHA256_MISMATCH", f"actual={slqw_sha} expected={exp_slqw_sha}")
    _require_pre(slqw_size == exp_slqw_bytes, "SLQW_BYTES_MISMATCH", f"{slqw_size} != {exp_slqw_bytes}")

    slqw_meta = validate_slqw_header_and_metadata(hdr, meta_prefix, slqw_size)
    _require_pre(payload_crc == slqw_meta["total_payload_crc32"], "SLQW_PAYLOAD_CRC32_MISMATCH",
                 f"0x{payload_crc:08x} != 0x{slqw_meta['total_payload_crc32']:08x}")
    _require_pre(slqw_meta["iris_golden_crc32"] == exp_golden_crc, "SLQW_GOLDEN_CRC_RECEIPT_MISMATCH",
                 f"{slqw_meta['iris_golden_crc32']} != {exp_golden_crc}")
    _require_pre(slqw_meta["iris_step_device_fmix32"] == exp_step_iris, "SLQW_STEP_IRIS_MISMATCH",
                 f"{slqw_meta['iris_step_device_fmix32']} != {exp_step_iris}")
    _require_pre(slqw_meta["iris_full_device_fmix32"] == exp_full_iris, "SLQW_FULL_IRIS_MISMATCH",
                 f"{slqw_meta['iris_full_device_fmix32']} != {exp_full_iris}")

    cfg_path = release_dir / "config.json"
    cfg_obj = _load_json_strict(_read_regular_bytes_pre(cfg_path, release_dir, max_bytes=_MAX_JSON_BYTES), "config.json")
    _require_pre(isinstance(cfg_obj, dict), "BAD_CONFIG_TYPE", "config.json must be JSON object")
    _require_pre(
        cfg_obj.get("hidden_size") == _SLQW_HIDDEN_SIZE
        and cfg_obj.get("intermediate_size") == _SLQW_INTERM_SIZE
        and cfg_obj.get("num_hidden_layers") == _SLQW_NUM_LAYERS
        and cfg_obj.get("num_attention_heads") == _SLQW_NUM_ATTN_HEADS
        and cfg_obj.get("num_key_value_heads") == _SLQW_NUM_KV_HEADS
        and cfg_obj.get("vocab_size") == _SLQW_VOCAB_SIZE
        and cfg_obj.get("bos_token_id") == 151643
        and cfg_obj.get("tie_word_embeddings") is True,
        "CONFIG_ARCH_MISMATCH",
        "config.json architecture mismatch",
    )
    _require_pre(cfg_obj.get("iris_golden_crc32") == exp_golden_crc, "CONFIG_IRIS_GOLDEN_MISMATCH",
                 str(cfg_obj.get("iris_golden_crc32")))
    _require_pre(cfg_obj.get("iris_step_device_fmix32") == exp_step_iris, "CONFIG_STEP_IRIS_FMIX32_MISMATCH",
                 str(cfg_obj.get("iris_step_device_fmix32")))
    _require_pre(cfg_obj.get("iris_full_device_fmix32") == exp_full_iris, "CONFIG_FULL_IRIS_FMIX32_MISMATCH",
                 str(cfg_obj.get("iris_full_device_fmix32")))

    file_manifest = rcpt.get("file_sha256")
    verified_manifest_files = 0
    if file_manifest is not None:
        _require_pre(isinstance(file_manifest, dict), "BAD_FILE_MANIFEST_TYPE", "file_sha256 must be JSON object")
        for rel_name, expected_hex in file_manifest.items():
            _require_pre(isinstance(rel_name, str) and bool(rel_name) and "/" not in rel_name and ".." not in rel_name,
                         "BAD_MANIFEST_FILENAME", str(rel_name))
            _require_pre(isinstance(expected_hex, str) and bool(_HEX64_RE.fullmatch(expected_hex)),
                         "BAD_MANIFEST_SHA256", str(rel_name))
            if rel_name == exp_slqw_name:
                actual_hex = slqw_sha
            else:
                actual_hex = _sha256_regular_file(release_dir / rel_name, release_dir, max_bytes=_MAX_WEIGHT_BYTES)
            _require_pre(actual_hex == expected_hex, "MANIFEST_SHA256_MISMATCH", f"{rel_name}: {actual_hex} != {expected_hex}")
            verified_manifest_files += 1

    return {
        "slqw_filename": exp_slqw_name,
        "slqw_bytes": slqw_size,
        "slqw_sha256": slqw_sha,
        "receipt_sha256_match": True,
        "manifest_files_verified": verified_manifest_files,
        "slqw_header_crc32_ok": True,
        "slqw_payload_crc32_ok": True,
        "descriptors_verified": True,
        "rot_mode": slqw_meta["rot_mode"],
        "iris_golden_crc32": exp_golden_crc,
        "iris_step_device_fmix32": exp_step_iris,
        "iris_full_device_fmix32": exp_full_iris,
        "receipt_status": rcpt["status"],
        "receipt_overall_pass": rcpt["overall_pass"],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="SiliQwen 2.0 (.slqw v2) Fail-Closed Verification CLI")
    default_dir = _HERE if (_HERE / "verification_receipt.json").is_file() else _DEFAULT_RELEASE_DIR
    parser.add_argument("--model-dir", type=Path, default=default_dir)
    parser.add_argument("--verify", action="store_true", help="Run fail-closed pre-load bundle verification")
    args = parser.parse_args()

    if not args.verify:
        parser.print_help(sys.stderr)
        sys.stderr.write("ERROR: --verify is required for pre-load bundle verification.\n")
        return 2

    _check_no_symlink_ancestors_pre(args.model_dir)
    _require_pre(not args.model_dir.is_symlink(), "SYMLINK_RELEASE_DIR_FORBIDDEN", str(args.model_dir))
    release_dir = args.model_dir.resolve()
    res = verify_release_bundle_pre_load(release_dir)
    out = {
        "model_dir_name": release_dir.name,
        "energy_power_status": _EXPECTED_ENERGY_STATUS,
        "verify": {**res, "passed": True},
    }
    sys.stdout.write(json.dumps(out, indent=2, sort_keys=True, ensure_ascii=True, allow_nan=False) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
