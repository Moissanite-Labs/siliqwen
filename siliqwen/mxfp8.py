"""Block-32 MXFP8 (E4M3FN + UE8M0, 8.25 bpw) codec & L0/L27 cliff-protection accounting."""

from __future__ import annotations

import math
from typing import Any, Sequence

from ._validation import (
    ALL_15B_TOTAL_PARAMS,
    CLIFF_L0_L27_A16_SHIPPED_BYTES,
    CLIFF_L0_L27_WEIGHTS,
    require,
)

CLIFF_MXFP8_GROUP = 32
CLIFF_MXFP8_BPW = 8.25
CLIFF_BPW_DELTA_MAX = 0.20


def float_to_fp8_e4m3fn_byte_py(val: float) -> int:
    """Quantize a finite scalar to the nearest FP8 E4M3FN byte (bias=7, max=448)."""
    require(math.isfinite(val), "MXFP8_NONFINITE", f"non-finite input: {val!r}")
    if val == 0.0:
        return 0x00
    sign = 0x80 if val < 0.0 else 0x00
    ax = min(abs(val), 448.0)
    if ax < 2.0 ** -6:
        m = int(round(ax / (2.0 ** -9)))
        if m <= 0:
            return sign
        if m >= 8:
            return sign | (1 << 3)
        return sign | m
    exp_unbiased = int(math.floor(math.log2(ax)))
    exp_unbiased = max(-6, min(8, exp_unbiased))
    sig = ax / (2.0 ** exp_unbiased)
    mant = int(round((sig - 1.0) * 8.0))
    if mant >= 8:
        mant = 0
        exp_unbiased += 1
    if exp_unbiased > 8:
        exp_unbiased = 8
        mant = 6
    if exp_unbiased == 8 and mant >= 7:
        mant = 6
    exp_field = exp_unbiased + 7
    return sign | (exp_field << 3) | (mant & 0x07)


def fp8_e4m3fn_byte_to_float_py(byte_val: int) -> float:
    """Decode one unsigned FP8 E4M3FN byte (`0..255`) to Python float."""
    b = int(byte_val)
    require(0 <= b <= 255, "FP8_BYTE_RANGE", f"byte out of range [0, 255]: {b}")
    sign = -1.0 if ((b >> 7) & 1) else 1.0
    exp = (b >> 3) & 0x0F
    mant = b & 0x07
    if exp == 0:
        return sign * (float(mant) / 8.0) * (2.0 ** -6)
    if exp == 15 and mant == 7:
        return float("nan")
    return sign * (1.0 + float(mant) / 8.0) * (2.0 ** (exp - 7))


def quantize_dequant_mxfp8_block32_py(vals32: Sequence[float]) -> tuple[int, list[int], list[float]]:
    """Quantize and dequantize one 32-element block using UE8M0 + FP8 E4M3FN (8.25 bpw)."""
    require(len(vals32) == CLIFF_MXFP8_GROUP, "MXFP8_LEN", f"expected {CLIFF_MXFP8_GROUP}, got {len(vals32)}")
    amax = max(abs(float(v)) for v in vals32)
    if amax <= 0.0:
        return 127, [0] * CLIFF_MXFP8_GROUP, [0.0] * CLIFF_MXFP8_GROUP
    req_scale = amax / 448.0
    e_raw = int(math.ceil(math.log2(req_scale)))
    e_clamped = max(-127, min(127, e_raw))
    ue8m0_byte = e_clamped + 127
    scale = 2.0 ** float(e_clamped)
    q_bytes = [float_to_fp8_e4m3fn_byte_py(float(v) / scale) for v in vals32]
    dq = [fp8_e4m3fn_byte_to_float_py(qb) * scale for qb in q_bytes]
    return ue8m0_byte, q_bytes, dq


def compute_l0_l27_cliff_bpw_stats() -> dict[str, Any]:
    """Return exact L0 + L27 (14 matrices) MXFP8 vs shipped QuadLPT A16 byte and bpw deltas."""
    per_layer_weights = (
        1536 * 1536 + 256 * 1536 + 256 * 1536 + 1536 * 1536 + 3 * (8960 * 1536)
    )
    two_layer_weights = 2 * per_layer_weights
    require(two_layer_weights == CLIFF_L0_L27_WEIGHTS, "CLIFF_W_MISMATCH", str(two_layer_weights))
    mxfp8_bytes = (two_layer_weights * 33) // 32
    actual_bpw = 8.0 * float(mxfp8_bytes) / float(two_layer_weights)
    delta_bytes = mxfp8_bytes - CLIFF_L0_L27_A16_SHIPPED_BYTES
    delta_bpw = 8.0 * float(delta_bytes) / float(ALL_15B_TOTAL_PARAMS)
    return {
        "n_matrices": 14,
        "two_layer_weights": two_layer_weights,
        "mxfp8_bpw": actual_bpw,
        "mxfp8_bytes": mxfp8_bytes,
        "a16_shipped_bytes": CLIFF_L0_L27_A16_SHIPPED_BYTES,
        "delta_bytes_vs_shipped": delta_bytes,
        "delta_bpw_over_1p544b": delta_bpw,
        "within_cliff_cap": delta_bpw <= CLIFF_BPW_DELTA_MAX,
    }


def quantize_pack_mxfp8_torch(w_t: Any) -> tuple[dict[str, Any], Any, dict[str, Any]]:
    """Quantize and pack a 2D weight tensor into dtype-immune uint8 MXFP8 buffers (8.25 bpw)."""
    import torch

    require(
        w_t.ndim == 2 and int(w_t.shape[1]) > 0 and (int(w_t.shape[1]) % CLIFF_MXFP8_GROUP) == 0,
        "MXFP8_SHAPE",
        f"expected 2D tensor with in_features % {CLIFF_MXFP8_GROUP} == 0, got {tuple(w_t.shape)}",
    )
    w32 = w_t.to(torch.float32)
    m_r, k_c = int(w32.shape[0]), int(w32.shape[1])
    wg = w32.reshape(m_r, k_c // CLIFF_MXFP8_GROUP, CLIFF_MXFP8_GROUP)
    amax_raw = wg.abs().amax(dim=-1, keepdim=True)
    e_exp = torch.where(
        amax_raw <= 0.0,
        torch.zeros_like(amax_raw),
        torch.ceil(torch.log2(amax_raw.clamp_min(1e-30) / 448.0)).clamp(min=-127.0, max=127.0),
    )
    ue8m0_u8 = (e_exp.squeeze(-1).to(torch.int32) + 127).to(torch.uint8).contiguous()
    scales = torch.pow(2.0, e_exp)
    q_fp8 = torch.where(
        wg == 0.0,
        torch.zeros_like(wg),
        (wg / scales).clamp(-448.0, 448.0),
    ).to(torch.float8_e4m3fn).reshape(m_r, k_c).contiguous()
    q_u8 = q_fp8.view(torch.uint8).contiguous()
    dq = (
        q_u8.view(torch.float8_e4m3fn)
        .to(torch.float32)
        .reshape(m_r, k_c // CLIFF_MXFP8_GROUP, CLIFF_MXFP8_GROUP)
        * scales
    ).reshape(m_r, k_c).to(torch.bfloat16).contiguous()
    mxfp8_bytes = int(q_u8.numel()) * int(q_u8.element_size()) + int(ue8m0_u8.numel()) * int(ue8m0_u8.element_size())
    bufs = {"mxfp8_e4m3fn": q_u8, "mxfp8_ue8m0": ue8m0_u8}
    stats = {"weights": m_r * k_c, "mxfp8_bytes": mxfp8_bytes, "bpw": CLIFF_MXFP8_BPW}
    return bufs, dq, stats


def dequantize_mxfp8_weight(
    mxfp8_e4m3fn: Any,
    mxfp8_ue8m0: Any,
    *,
    out_features: int,
    in_features: int,
    group_size: int = CLIFF_MXFP8_GROUP,
    target_dtype: Any = None,
) -> Any:
    """Delegate block-32 MXFP8 dequantization to `modeling_siliquant.dequantize_mxfp8_weight`."""
    from .modeling_siliquant import dequantize_mxfp8_weight as _dq_mx

    return _dq_mx(
        mxfp8_e4m3fn,
        mxfp8_ue8m0,
        out_features=out_features,
        in_features=in_features,
        group_size=group_size,
        target_dtype=target_dtype,
    )
