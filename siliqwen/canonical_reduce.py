"""P223c 0-ULP count-fixed balanced binary float32 reduction helpers.

Standardizes Hadamard dot products, RMSNorm variance sums (e.g., d=1536 = 12 * 128),
and Cayley-Woodbury contractions onto a fixed-shape balanced pairwise binary tree in
IEEE-754 single precision, eliminating warp/CTA reduction-order ULP divergence.
"""

from __future__ import annotations

import math
import struct
from typing import Any, Sequence

from ._validation import SiliQwenError, require


def f32(value: float) -> float:
    """Round finite Python float to exact IEEE-754 binary32 value (RNE)."""
    val = float(value)
    require(math.isfinite(val), "F32_NONFINITE", f"non-finite value: {value!r}")
    try:
        packed = struct.pack("!f", val)
    except OverflowError as exc:
        raise SiliQwenError("F32_OVERFLOW", f"value exceeds binary32 range: {value!r}") from exc
    return float(struct.unpack("!f", packed)[0])


def f32_bits(value: float) -> int:
    """Return exact 32-bit unsigned integer IEEE-754 representation of `f32(value)`."""
    val = f32(value)
    return int(struct.unpack("!I", struct.pack("!f", val))[0])


def _next_power_of_two(n: int) -> int:
    if n <= 1:
        return 1
    return 1 << (n - 1).bit_length()


def canonical_tree_sum_f32(values: Sequence[float]) -> float:
    """Reduce `values` along a padded balanced binary tree in IEEE-754 float32.

    Pads to `next_power_of_two(len(values))` with `+0.0` so `n=128` uses 7 exact
    stages and `n=1536` (`12 * 128`) composes 12 contiguous 128-trees into 4 upper
    binary stages. By Boldo's double-rounding theorem (53 >= 2*24 + 2), rounding each
    binary32 sum through IEEE-754 float64 matches hardware C++/CUDA `float` addition
    bit-for-bit (`0` ULP drift).
    """
    n = len(values)
    if n == 0:
        return f32(0.0)
    p = _next_power_of_two(n)
    buf = [f32(v) for v in values]
    if p > n:
        buf.extend([f32(0.0)] * (p - n))
    stride = p
    while stride > 1:
        half = stride >> 1
        buf = [f32(buf[2 * i] + buf[2 * i + 1]) for i in range(half)]
        stride = half
    return buf[0]


def canonical_tree_dot_f32(a: Sequence[float], b: Sequence[float]) -> float:
    """Compute exact IEEE-754 float32 canonical binary-tree dot product `<a, b>`."""
    require(len(a) == len(b), "DOT_LEN", f"length mismatch: {len(a)} != {len(b)}")
    if len(a) == 0:
        return f32(0.0)
    prods = [f32(f32(x) * f32(y)) for x, y in zip(a, b)]
    return canonical_tree_sum_f32(prods)


def canonical_tree_rmsnorm_f32(
    x: Sequence[float],
    gamma: Sequence[float],
    eps: float = 1.0e-6,
) -> list[float]:
    """Compute RMSNorm using the canonical binary tree for the variance reduction."""
    d = len(x)
    require(d > 0 and len(gamma) == d, "RMS_LEN", f"invalid rmsnorm shapes: {d} vs {len(gamma)}")
    sq = [f32(f32(v) * f32(v)) for v in x]
    sum_sq = canonical_tree_sum_f32(sq)
    mean_sq = f32(sum_sq / f32(float(d)))
    denom = f32(math.sqrt(f32(mean_sq + f32(eps))))
    inv_rms = f32(f32(1.0) / denom)
    return [f32(f32(f32(v) * inv_rms) * f32(g)) for v, g in zip(x, gamma)]


def canonical_tree_sum_f32_torch(tensor: Any, dim: int = -1) -> Any:
    """PyTorch float32 padded balanced binary tree reduction matching `canonical_tree_sum_f32` to 0 ULP."""
    import torch

    x = tensor.to(torch.float32)
    rank = x.ndim
    require(rank >= 1, "TORCH_TREE_NDIM", "expected tensor with ndim >= 1")
    d_axis = dim if dim >= 0 else rank + dim
    require(0 <= d_axis < rank, "TORCH_TREE_DIM", f"dim={dim} out of range for ndim={rank}")

    if d_axis != rank - 1:
        x = x.movedim(d_axis, -1)
    n = int(x.shape[-1])
    if n == 0:
        return torch.zeros(x.shape[:-1], dtype=torch.float32, device=x.device)
    p = _next_power_of_two(n)
    if p > n:
        pad_shape = (*x.shape[:-1], p - n)
        x = torch.cat([x, torch.zeros(pad_shape, dtype=torch.float32, device=x.device)], dim=-1)
    cur = x
    stride = p
    while stride > 1:
        half = stride >> 1
        pairs = cur.reshape(*cur.shape[:-1], half, 2)
        cur = pairs[..., 0] + pairs[..., 1]
        stride = half
    return cur.squeeze(-1)
