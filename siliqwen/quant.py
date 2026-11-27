"""SiliQuant A_16 [16, 11, 4] lattice codec, Block-H4 L2-ball quantizer, and QuadLPT-SharedNorm permutations."""

from __future__ import annotations

import math
from typing import Any, Sequence

from ._validation import BALL_BOUND_45_G128, require

A16_INFO_POSITIONS: tuple[int, ...] = (3, 5, 6, 7, 9, 10, 11, 12, 13, 14, 15)
BALL_BOUNDS: dict[str, dict[int, float]] = {
    "4.5": {128: 5213.0, 32: 1207.0},
    "3.0": {128: 651.0, 32: 151.0},
}
SUPPORTED_ROTATIONS: tuple[str, ...] = ("axis", "block_h2", "block_h4", "h16")
QUANT_ROW_CHUNK = 512


def check_a16_syndrome_py(y16: Sequence[int]) -> bool:
    """Return True iff 16 integer coordinates form a valid Extended Hamming [16, 11, 4] codeword."""
    require(len(y16) == 16, "A16_LEN", f"expected 16 integers, got {len(y16)}")
    bits = [abs(int(v)) & 1 for v in y16]
    p0 = sum(bits) & 1
    p1 = (bits[1] ^ bits[3] ^ bits[5] ^ bits[7] ^ bits[9] ^ bits[11] ^ bits[13] ^ bits[15]) & 1
    p2 = (bits[2] ^ bits[3] ^ bits[6] ^ bits[7] ^ bits[10] ^ bits[11] ^ bits[14] ^ bits[15]) & 1
    p4 = (bits[4] ^ bits[5] ^ bits[6] ^ bits[7] ^ bits[12] ^ bits[13] ^ bits[14] ^ bits[15]) & 1
    p8 = (bits[8] ^ bits[9] ^ bits[10] ^ bits[11] ^ bits[12] ^ bits[13] ^ bits[14] ^ bits[15]) & 1
    return (p0 | p1 | p2 | p4 | p8) == 0


def build_c16_codewords_py() -> list[tuple[int, ...]]:
    """Enumerate all 2048 Extended Hamming [16, 11, 4] binary codewords."""
    codewords: list[tuple[int, ...]] = []
    for u11 in range(2048):
        b = [0] * 16
        for j, pos in enumerate(A16_INFO_POSITIONS):
            b[pos] = (u11 >> j) & 1
        b[1] = b[3] ^ b[5] ^ b[7] ^ b[9] ^ b[11] ^ b[13] ^ b[15]
        b[2] = b[3] ^ b[6] ^ b[7] ^ b[10] ^ b[11] ^ b[14] ^ b[15]
        b[4] = b[5] ^ b[6] ^ b[7] ^ b[12] ^ b[13] ^ b[14] ^ b[15]
        b[8] = b[9] ^ b[10] ^ b[11] ^ b[12] ^ b[13] ^ b[14] ^ b[15]
        b[0] = sum(b[1:]) & 1
        codewords.append(tuple(b))
    return codewords


def a16_nearest_py(x16: Sequence[float], codewords: Sequence[tuple[int, ...]] | None = None) -> list[int]:
    """Exact pure-Python A_16 = 2Z^16 + C_[16,11,4] nearest-lattice-point decoder.

    Note: on exact equidistant lattice ties, exhaustive enumeration returns the first
    minimal codeword in `codewords`, whereas `a16_closest_torch` breaks ties via hard-decision
    + minimal pair-flip index; both outputs are valid zero-syndrome A_16 lattice points.
    """
    require(len(x16) == 16, "A16_LEN", f"expected 16 floats, got {len(x16)}")
    cws = codewords if codewords is not None else build_c16_codewords_py()
    even_round = [2 * int(round(0.5 * v)) for v in x16]
    odd_round = [2 * int(round(0.5 * (v - 1.0))) + 1 for v in x16]
    even_err = [(x16[i] - even_round[i]) ** 2 for i in range(16)]
    odd_err = [(x16[i] - odd_round[i]) ** 2 for i in range(16)]

    best_y: list[int] | None = None
    best_d2 = float("inf")
    for cw in cws:
        d2 = 0.0
        for i in range(16):
            d2 += odd_err[i] if cw[i] else even_err[i]
        if d2 < best_d2:
            best_d2 = d2
            best_y = [odd_round[i] if cw[i] else even_round[i] for i in range(16)]
    require(best_y is not None and check_a16_syndrome_py(best_y), "A16_SYN", "pure-Python A16 decode failed")
    return best_y if best_y is not None else [0] * 16


def quantize_a16_group_ball_py(
    w_group: Sequence[float],
    codewords: Sequence[tuple[int, ...]] | None = None,
    r2_bound: float = BALL_BOUND_45_G128,
) -> tuple[list[int], float]:
    """Pure-Python 128-dim L2-ball scale binary search for exact A_16 codebook fit."""
    require(len(w_group) == 128, "A16_GRP_LEN", f"expected 128 elements, got {len(w_group)}")
    cws = codewords if codewords is not None else build_c16_codewords_py()
    norm_w = math.sqrt(sum(float(v) * float(v) for v in w_group))
    if norm_w < 1e-12:
        return [0] * 128, 1.0
    s_min = norm_w / math.sqrt(r2_bound)
    s_hi = max(s_min * 4.0, max(abs(float(v)) for v in w_group) / 2.0)

    def _fit(scale_val: float) -> tuple[list[int], int]:
        ys: list[int] = []
        r2 = 0
        for b0 in range(0, 128, 16):
            y16 = a16_nearest_py([float(v) / scale_val for v in w_group[b0 : b0 + 16]], cws)
            ys.extend(y16)
            r2 += sum(iv * iv for iv in y16)
        return ys, r2

    lo = s_min
    hi = s_hi
    for _ in range(12):
        _, r2_hi = _fit(hi)
        if r2_hi <= r2_bound:
            break
        hi *= 1.5
    best_y, _ = _fit(hi)
    best_s = hi
    for _ in range(16):
        mid = 0.5 * (lo + hi)
        ym, r2_m = _fit(mid)
        if r2_m <= r2_bound:
            best_y, best_s = ym, mid
            hi = mid
        else:
            lo = mid
    return best_y, best_s


def _validate_quad_perm_geom(k: int, group_size: int, block_w: int) -> None:
    require(
        k > 0 and group_size > 0 and block_w > 0 and (k % group_size) == 0 and (group_size % block_w) == 0,
        "LPT_GEOM",
        f"invalid geometry k={k}, group_size={group_size}, block_w={block_w}",
    )


def make_quad_lpt_perm_py(
    score: Sequence[float],
    group_size: int = 128,
    block_w: int = 4,
    load_power: float = 1.0,
) -> list[int]:
    """Stratified greedy Longest-Processing-Time (QuadLPT) column permutation (pure Python)."""
    k = len(score)
    _validate_quad_perm_geom(k, group_size, block_w)
    n_groups = k // group_size
    n_quads = k // block_w
    qpg = group_size // block_w
    s64 = [max(float(v), 1e-30) for v in score]
    idx = sorted(range(k), key=lambda i: (-s64[i], i))
    quads = [idx[q * block_w : (q + 1) * block_w] for q in range(n_quads)]
    q_loads = [sum(s64[i] for i in q) ** float(load_power) for q in quads]

    loads = [0.0] * n_groups
    counts = [0] * n_groups
    buckets: list[list[int]] = [[] for _ in range(n_groups)]
    for q_idx, q_cols in enumerate(quads):
        best_g = -1
        best_load = float("inf")
        for g in range(n_groups):
            if counts[g] < qpg and loads[g] < best_load:
                best_load = loads[g]
                best_g = g
        require(best_g >= 0, "LPT_CAP", "LPT bucket capacity exceeded")
        buckets[best_g].extend(q_cols)
        loads[best_g] += q_loads[q_idx]
        counts[best_g] += 1
    return [col for b in buckets for col in b]


def make_quad_snake_perm_py(score: Sequence[float], group_size: int = 128, block_w: int = 4) -> list[int]:
    """Stratified boustrophedon (QuadSnake) column permutation (pure Python)."""
    k = len(score)
    _validate_quad_perm_geom(k, group_size, block_w)
    n_groups = k // group_size
    n_quads = k // block_w
    qpg = group_size // block_w
    s64 = [max(float(v), 1e-30) for v in score]
    idx = sorted(range(k), key=lambda i: (-s64[i], i))
    quads = [idx[q * block_w : (q + 1) * block_w] for q in range(n_quads)]
    buckets: list[list[int]] = [[] for _ in range(n_groups)]
    for t in range(qpg):
        order = range(n_groups) if (t % 2 == 0) else range(n_groups - 1, -1, -1)
        for pos, g in enumerate(order):
            buckets[g].extend(quads[t * n_groups + pos])
    return [col for b in buckets for col in b]


def _sylvester_hadamard_torch(n: int, device: Any, dtype: Any) -> Any:
    import torch

    h = torch.tensor([[1.0]], device=device, dtype=dtype)
    while int(h.shape[0]) < n:
        h = torch.cat([torch.cat([h, h], dim=1), torch.cat([h, -h], dim=1)], dim=0)
    return h / math.sqrt(float(n))


def _rotation_matrix_torch(rotation: str, device: Any, dtype: Any) -> Any:
    require(rotation in SUPPORTED_ROTATIONS, "BAD_ROT", f"unsupported rotation={rotation!r}")
    if rotation == "axis":
        return None
    dim_map = {"block_h2": 2, "block_h4": 4, "h16": 16}
    return _sylvester_hadamard_torch(dim_map[rotation], device, dtype)


def a16_closest_torch(u16: Any) -> tuple[Any, int]:
    """Exact vectorized O(B*16) Extended Hamming [16, 11, 4] nearest-lattice-point decoder."""
    import torch

    e_val = 2.0 * torch.round(u16 * 0.5)
    o_val = 2.0 * torch.floor(u16 * 0.5) + 1.0
    de = (u16 - e_val) ** 2
    do = (u16 - o_val) ** 2
    is_odd = do < de
    hard = torch.where(is_odd, o_val, e_val)
    alt = torch.where(is_odd, e_val, o_val)
    fc = (de - do).abs()

    bits = is_odd.to(torch.int32)
    p0 = bits.sum(dim=1) & 1
    s0 = bits[:, 1::2].sum(dim=1) & 1
    s1 = (bits[:, 2::4].sum(dim=1) + bits[:, 3::4].sum(dim=1)) & 1
    s2 = (bits[:, 4:8].sum(dim=1) + bits[:, 12:16].sum(dim=1)) & 1
    s3 = bits[:, 8:16].sum(dim=1) & 1
    syn = s0 + (s1 << 1) + (s2 << 2) + (s3 << 3)

    out = hard.clone()
    out_b = bits.clone()

    odd_m = p0 == 1
    if bool(odd_m.any().item()):
        r_o = torch.nonzero(odd_m, as_tuple=False).squeeze(1)
        c_o = syn[r_o].to(torch.int64)
        out[r_o, c_o] = alt[r_o, c_o]
        out_b[r_o, c_o] ^= 1

    ev_m = (p0 == 0) & (syn != 0)
    if bool(ev_m.any().item()):
        r_e = torch.nonzero(ev_m, as_tuple=False).squeeze(1)
        se = syn[r_e].to(torch.int64)
        jg = torch.arange(16, device=u16.device, dtype=torch.int64).unsqueeze(0)
        pg = jg ^ se.unsqueeze(1)
        pc = fc[r_e] + fc[r_e].gather(1, pg)
        bj = pc.argmin(dim=1)
        bp = bj ^ se
        out[r_e, bj] = alt[r_e, bj]
        out[r_e, bp] = alt[r_e, bp]
        out_b[r_e, bj] ^= 1
        out_b[r_e, bp] ^= 1

    vp0 = out_b.sum(dim=1) & 1
    vs0 = out_b[:, 1::2].sum(dim=1) & 1
    vs1 = (out_b[:, 2::4].sum(dim=1) + out_b[:, 3::4].sum(dim=1)) & 1
    vs2 = (out_b[:, 4:8].sum(dim=1) + out_b[:, 12:16].sum(dim=1)) & 1
    vs3 = out_b[:, 8:16].sum(dim=1) & 1
    errs = int(((vp0 | vs0 | vs1 | vs2 | vs3) != 0).sum().item())
    return out, errs


def build_a16_torch_tools(device: Any) -> dict[str, Any]:
    """Build cached PyTorch device helpers (`h4`, `codes_f32`) for A_16 Block-H4 operations."""
    import torch

    words = build_c16_codewords_py()
    codes_f32 = torch.tensor(words, dtype=torch.float32, device=device)
    h4 = _sylvester_hadamard_torch(4, device, torch.float32).contiguous()
    return {"codes_f32": codes_f32, "h4": h4}


def a16_nearest_torch(x_rows: Any, tools: dict[str, Any] | None = None, chunk_rows: int = 65536) -> Any:
    """Exact A_16 ML decoder on CPU/GPU PyTorch tensors."""
    import torch

    _ = tools
    n_rows = int(x_rows.shape[0])
    out = torch.empty((n_rows, 16), device=x_rows.device, dtype=torch.int32)
    with torch.no_grad():
        for r0 in range(0, n_rows, chunk_rows):
            r1 = min(r0 + chunk_rows, n_rows)
            y_sub, syn_errs = a16_closest_torch(x_rows[r0:r1].float())
            require(syn_errs == 0, "A16_TORCH_SYN", f"syndrome errors={syn_errs}")
            out[r0:r1] = y_sub.round().to(torch.int32)
    return out


def _quantize_a16_ball_chunk(
    w_chunk: Any,
    group_size: int,
    bpw_key: str,
    q_rot: Any = None,
    colscale: Any = None,
) -> tuple[Any, Any, Any, int]:
    import torch

    x = w_chunk.clone()
    if colscale is not None:
        x = x * colscale.unsqueeze(0)
    if q_rot is not None:
        d = int(q_rot.shape[0])
        m_r, k_c = int(x.shape[0]), int(x.shape[1])
        x = (x.reshape(m_r, k_c // d, d) @ q_rot.T).reshape(m_r, k_c)

    xg = x.reshape(-1, group_size)
    bound = BALL_BOUNDS[bpw_key][group_size]
    r_ball = math.sqrt(bound)
    margin = math.sqrt(group_size / 4.0 + 1.5 * (group_size / 16.0))

    g_norm = torch.sqrt((xg ** 2).sum(dim=1)).clamp_min(1e-30)
    lo = g_norm / (r_ball + margin) * 0.99
    hi = g_norm / max(r_ball - margin, 0.05 * r_ball) * 1.01

    for _ in range(16):
        mid = torch.sqrt(lo * hi)
        y_try, _ = a16_closest_torch((xg / mid.unsqueeze(1)).reshape(-1, 16))
        y_try = y_try.reshape(-1, group_size)
        inside = (y_try ** 2).sum(dim=1) <= bound
        hi = torch.where(inside, mid, hi)
        lo = torch.where(inside, lo, mid)

    scaled_f = xg / hi.unsqueeze(1)
    y_fin, syn_errs = a16_closest_torch(scaled_f.reshape(-1, 16))
    y_fin = y_fin.reshape(-1, group_size)

    out_m = (y_fin ** 2).sum(dim=1) > bound
    if bool(out_m.any().item()):
        xo = scaled_f[out_m]
        s_lo = torch.zeros(xo.shape[0], device=w_chunk.device, dtype=w_chunk.dtype)
        s_hi = torch.ones(xo.shape[0], device=w_chunk.device, dtype=w_chunk.dtype)
        for _ in range(12):
            sm = 0.5 * (s_lo + s_hi)
            yt, _ = a16_closest_torch((xo * sm.unsqueeze(1)).reshape(-1, 16))
            yt = yt.reshape(-1, group_size)
            good = (yt ** 2).sum(dim=1) <= bound
            s_lo = torch.where(good, sm, s_lo)
            s_hi = torch.where(good, s_hi, sm)
        yf2, se2 = a16_closest_torch((xo * s_lo.unsqueeze(1)).reshape(-1, 16))
        y_fin[out_m] = yf2.reshape(-1, group_size)
        syn_errs += se2
        nz = s_lo > 0.0
        hi_adj = hi.clone()
        hi_adj[out_m] = torch.where(nz, hi[out_m] / s_lo.clamp_min(1e-30), hi[out_m])
        hi = hi_adj

    m_rows, k_cols = int(w_chunk.shape[0]), int(w_chunk.shape[1])
    scales_fp16 = hi.to(torch.float16).reshape(m_rows, k_cols // group_size)
    scales_f32 = scales_fp16.to(torch.float32).reshape(-1, 1)
    y_int = y_fin.round().to(torch.int16).reshape(m_rows, k_cols)
    wq = (y_int.to(torch.float32).reshape(-1, group_size) * scales_f32).reshape(m_rows, k_cols)
    if q_rot is not None:
        d = int(q_rot.shape[0])
        wq = (wq.reshape(m_rows, k_cols // d, d) @ q_rot).reshape(m_rows, k_cols)
    if colscale is not None:
        wq = wq / colscale.unsqueeze(0)
    return y_int, scales_fp16, wq, syn_errs


def quantize_a16_matrix(
    w_f32: Any,
    *,
    group_size: int = 128,
    bpw_key: str = "4.5",
    rotation: str = "block_h4",
    colscale: Any = None,
    perm_in: Any = None,
) -> tuple[Any, Any, Any, int]:
    """Row-chunked exact A_16 L2-ball quantizer returning `(y_int, scales_fp16, wq_f32, syn_errs)`."""
    import torch

    require(bpw_key in BALL_BOUNDS and group_size in BALL_BOUNDS[bpw_key], "A16_CFG", f"({bpw_key}, {group_size})")
    q_rot = _rotation_matrix_torch(rotation, w_f32.device, torch.float32)

    w_work = w_f32
    cs_work = colscale
    if perm_in is not None:
        from .modeling_siliquant import _validate_perm_in

        p_idx = _validate_perm_in(perm_in, int(w_f32.shape[1])).to(device=w_f32.device)
        w_work = w_work.index_select(1, p_idx)
        if cs_work is not None:
            cs_work = cs_work.index_select(0, p_idx)

    m = int(w_work.shape[0])
    if m <= QUANT_ROW_CHUNK:
        y_int, sc_f16, wq, syn_tot = _quantize_a16_ball_chunk(w_work, group_size, bpw_key, q_rot, cs_work)
    else:
        y_parts, sc_parts, wq_parts = [], [], []
        syn_tot = 0
        for r0 in range(0, m, QUANT_ROW_CHUNK):
            r1 = min(r0 + QUANT_ROW_CHUNK, m)
            yi, sci, wqi, syn_i = _quantize_a16_ball_chunk(w_work[r0:r1], group_size, bpw_key, q_rot, cs_work)
            y_parts.append(yi)
            sc_parts.append(sci)
            wq_parts.append(wqi)
            syn_tot += syn_i
        y_int = torch.cat(y_parts, dim=0)
        sc_f16 = torch.cat(sc_parts, dim=0)
        wq = torch.cat(wq_parts, dim=0)

    if perm_in is not None:
        p_idx = perm_in.to(device=w_f32.device, dtype=torch.long)
        inv_p = torch.empty_like(p_idx)
        inv_p[p_idx] = torch.arange(p_idx.shape[0], device=w_f32.device, dtype=torch.long)
        wq = wq.index_select(1, inv_p)

    return y_int, sc_f16, wq, syn_tot


def make_quad_lpt_perm(score: Any, group_size: int = 128, block_w: int = 4, load_power: float = 1.0) -> Any:
    """PyTorch stratified greedy QuadLPT column permutation."""
    import torch

    require(score.ndim == 1, "LPT_DIM", f"score must be 1D, got {tuple(score.shape)}")
    perm = make_quad_lpt_perm_py(score.detach().cpu().tolist(), group_size=group_size, block_w=block_w, load_power=load_power)
    return torch.tensor(perm, device=score.device, dtype=torch.int32)


def make_quad_snake_perm(score: Any, group_size: int = 128, block_w: int = 4) -> Any:
    """PyTorch stratified boustrophedon (QuadSnake) column permutation."""
    import torch

    require(score.ndim == 1, "SNAKE_DIM", f"score must be 1D, got {tuple(score.shape)}")
    perm = make_quad_snake_perm_py(score.detach().cpu().tolist(), group_size=group_size, block_w=block_w)
    return torch.tensor(perm, device=score.device, dtype=torch.int32)


def y_to_w(y_int: Any, meta: dict[str, Any], h4: Any) -> Any:
    """Reconstruct dense float32 weight matrix from integer A_16 coordinates and lattice metadata."""
    m_r, k_c, g_sz = int(meta["m"]), int(meta["k"]), int(meta["group_size"])
    x_rot = (y_int.float().reshape(m_r, k_c // g_sz, g_sz) * meta["scales_g"]).reshape(m_r, k_c)
    if meta["rotation"] == "block_h4":
        x_rot = (x_rot.reshape(m_r, k_c // 4, 4) @ h4).reshape(m_r, k_c)
    w = x_rot if meta["colscale"] is None else x_rot / meta["colscale"].unsqueeze(0)
    if meta["inv_perm"] is not None:
        w = w.index_select(1, meta["inv_perm"])
    return w


def w_to_x(w_f32: Any, meta: dict[str, Any], h4: Any) -> Any:
    """Map dense float32 target weights into scaled/permuted/rotated A_16 lattice coordinates."""
    m_r, k_c, g_sz = int(meta["m"]), int(meta["k"]), int(meta["group_size"])
    wp = w_f32 if meta["perm_in"] is None else w_f32.index_select(1, meta["perm_in"])
    xr = wp if meta["colscale"] is None else wp * meta["colscale"].unsqueeze(0)
    if meta["rotation"] == "block_h4":
        xr = (xr.reshape(m_r, k_c // 4, 4) @ h4).reshape(m_r, k_c)
    return (xr.reshape(m_r, k_c // g_sz, g_sz) / meta["scales_g"].clamp_min(1e-30)).reshape(m_r, k_c)


def check_a16_syndrome_errors(y_int: Any) -> int:
    """Delegate syndrome error count to `modeling_siliquant.check_a16_syndrome_errors`."""
    from .modeling_siliquant import check_a16_syndrome_errors as _chk

    return _chk(y_int)


def pack_a16_tensor(
    y_int: Any,
    scales_fp16: Any,
    *,
    group_size: int,
    rotation: str = "axis",
    colscale_f32: Any = None,
    perm_in: Any = None,
    k_bits: int | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Delegate lossless packing to `modeling_siliquant.pack_a16_tensor`."""
    from .modeling_siliquant import pack_a16_tensor as _pack

    return _pack(
        y_int,
        scales_fp16,
        group_size=group_size,
        rotation=rotation,
        colscale_f32=colscale_f32,
        perm_in=perm_in,
        k_bits=k_bits,
    )


def unpack_a16_integers(*args: Any, **kwargs: Any) -> tuple[Any, int]:
    """Delegate exact integer unpack to `modeling_siliquant.unpack_a16_integers`."""
    from .modeling_siliquant import unpack_a16_integers as _unpack

    return _unpack(*args, **kwargs)


def dequantize_a16_weight(*args: Any, **kwargs: Any) -> tuple[Any, int]:
    """Delegate exact dequantization to `modeling_siliquant.dequantize_a16_weight`."""
    from .modeling_siliquant import dequantize_a16_weight as _dq

    return _dq(*args, **kwargs)
