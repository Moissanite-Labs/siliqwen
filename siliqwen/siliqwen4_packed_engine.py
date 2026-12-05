#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""True 8 GiB VRAM + CPU-mmap Packed Runtime Engine for SiliQwen-4 (Qwen/Qwen4-35B-A3B).

Executes the exact upstream Qwen4-35B-A3B (Qwen4Moe / Qwen4Exp) forward equations
directly over packed .slqw v4 weights without ever materializing dense 35B/57B weights:
  - 184/256 Zipf-hot routed experts + dense projections stay packed as uint8 in GPU VRAM (~6.87 GiB)
  - 72/256 cold routed experts + 20.48B Layer-1 PLE n-gram table + embed_tokens stay mmap-backed on CPU
  - On-the-fly GPU LUT dequantization (256x4 D4 LUT + H64 matmul) decodes ONLY active layers & top-8 experts
  - Optional K=1 BF16 LoRA recovery sidecar (<25 MiB) and live 100 Hz NVML energy/power telemetry.
"""
from __future__ import annotations

import argparse
import gc
import math
import mmap
import os
from pathlib import Path
import sys
import time
from typing import Any, Mapping, Sequence

if __name__ == "__main__" and not __package__:
    _repo_root = str(Path(__file__).resolve().parent.parent)
    if _repo_root not in sys.path:
        sys.path.insert(0, _repo_root)
    __package__ = "siliqwen"

from .siliqwen4_codecs import (
    CODEC_D4_4D4STAR_H64,
    CODEC_D4_4D4_H64,
    CODEC_D4_SHIFT256_H64,
    CODEC_E8_H64,
    CODEC_E8_PLE_OFFLINE,
    CODEC_FP32_RAW,
    CODEC_INT64_RAW,
    CODEC_MXFP8_G32,
    GIB,
    MIB,
    RESIDENCY_CPU_PINNED,
    RESIDENCY_GPU,
    _D4_15_SHIFT,
    _D4_20_SHIFT,
    _E8_B,
    _E8_SHIFT,
    _d4_15_decode_codes_torch,
    _d4_20_decode_codes_torch,
    _decode_e8_torch,
    canonical_json_bytes,
    expected_packed_bytes,
    fp8_e4m3fn_byte_to_float_py,
    open_regular_fd_safe,
    require,
    verify_slqw4_archive,
)
from .siliqwen4_runtime import (
    Hyst2MoECache256,
    NvmlEnergyMonitorV4,
    Qwen4ArchConfig,
    quantize_dequant_nvfp4_kv_torch,
    sha256_fp32_bytes,
)


class FastCodecDequant:
    """Cached GPU/CPU LUT tables for zero-allocation-overhead on-the-fly .slqw v4 dequantization."""

    def __init__(self, device: str | Any, compute_dtype: Any = None) -> None:
        import torch

        self.device = torch.device(device)
        self.compute_dtype = compute_dtype if compute_dtype is not None else (
            torch.bfloat16 if self.device.type == "cuda" else torch.float32
        )

        # FP8 E4M3FN byte -> float32 LUT
        fp8_vals = [fp8_e4m3fn_byte_to_float_py(b) for b in range(256)]
        fp8_safe = [0.0 if not math.isfinite(v) else v for v in fp8_vals]
        self.fp8_lut_f32 = torch.tensor(fp8_safe, dtype=torch.float32, device=self.device)
        self.fp8_lut = self.fp8_lut_f32.to(self.compute_dtype)

        # Exact 64x64 orthogonal Hadamard matrix (H_64 = H_64^T)
        h = torch.tensor([[1.0]], dtype=torch.float64)
        for _ in range(6):
            h = torch.cat((torch.cat((h, h), dim=1), torch.cat((h, -h), dim=1)), dim=0)
        h = h / 8.0
        self.h64_f32 = h.to(device=self.device, dtype=torch.float32).contiguous()
        self.h64 = self.h64_f32.to(self.compute_dtype).contiguous()

        # Precompute D4/4D4 (256x4) LUT exactly in FP64 once
        codes_256 = torch.arange(256, dtype=torch.uint8)
        sh20 = torch.tensor(_D4_20_SHIFT, dtype=torch.float64)
        d4_20_pts = (_d4_20_decode_codes_torch(codes_256, sh20) - sh20).to(device=self.device)
        self.d4_20_lut_f32 = d4_20_pts.to(torch.float32).contiguous()
        self.d4_20_lut = d4_20_pts.to(self.compute_dtype).contiguous()

        # Precompute D4/4D4* (64x4) LUT exactly in FP64 once
        codes_64 = torch.arange(64, dtype=torch.uint8)
        sh15 = torch.tensor(_D4_15_SHIFT, dtype=torch.float64)
        d4_15_pts = (_d4_15_decode_codes_torch(codes_64, sh15) - sh15).to(device=self.device)
        self.d4_15_lut_f32 = d4_15_pts.to(torch.float32).contiguous()
        self.d4_15_lut = d4_15_pts.to(self.compute_dtype).contiguous()

        # Precompute D4_SHIFT256 (256x4) LUT
        cb_vals = (-2.5, -1.5, -0.5, 0.5, 1.5, 2.5)
        cb_pts = [
            (a, b, c, d)
            for a in cb_vals for b in cb_vals for c in cb_vals for d in cb_vals
            if (int(round(a + b + c + d)) % 2 == 0) and (a * a + b * b + c * c + d * d <= 9.0 + 1e-9)
        ]
        self.d4_shift256_lut_f32 = torch.tensor(cb_pts, dtype=torch.float32, device=self.device).contiguous()
        self.d4_shift256_lut = self.d4_shift256_lut_f32.to(self.compute_dtype).contiguous()

        # E8 basis & shift (FP64 required for bit-exact modulo-16 Voronoi coset decode!)
        self.e8_b_f64 = torch.tensor(_E8_B, dtype=torch.float64, device=self.device).contiguous()
        self.e8_shift_f64 = torch.tensor(_E8_SHIFT, dtype=torch.float64, device=self.device).contiguous()

        # UE8M0 power-of-two table [0..255] -> 2^(e - 127)
        exps = torch.arange(256, dtype=torch.float32, device=self.device) - 127.0
        self.ue8m0_lut_f32 = torch.pow(2.0, exps).contiguous()

    def dequant_u8(
        self,
        raw_u8: Any,
        codec_id: int,
        shape: Sequence[int],
        *,
        out_dtype: Any = None,
    ) -> Any:
        """Fast vectorized on-the-fly dequantization of a packed uint8 tensor on self.device."""
        import torch

        dt = out_dtype if out_dtype is not None else self.compute_dtype
        shape_t = tuple(int(d) for d in shape)
        n_el = 1
        for d in shape_t:
            n_el *= d

        if raw_u8.device != self.device:
            raw_u8 = raw_u8.to(self.device, non_blocking=True)

        if codec_id == CODEC_FP32_RAW:
            return raw_u8.view(torch.float32).reshape(shape_t).to(dt)
        if codec_id == CODEC_INT64_RAW:
            return raw_u8.view(torch.int64).reshape(shape_t)

        if codec_id == CODEC_MXFP8_G32:
            n_grp = n_el // 32
            g = raw_u8.reshape(n_grp, 33)
            sc = self.ue8m0_lut_f32[g[:, 0].to(torch.int64)].unsqueeze(-1)
            dq = self.fp8_lut_f32[g[:, 1:].to(torch.int64)] * sc
            return dq.reshape(shape_t).to(dt)

        if codec_id == CODEC_D4_4D4_H64:
            n_grp = n_el // 64
            g = raw_u8.reshape(n_grp, 17)
            lut = self.d4_20_lut if dt == self.compute_dtype else self.d4_20_lut_f32
            fp8 = self.fp8_lut if dt == self.compute_dtype else self.fp8_lut_f32
            h64 = self.h64 if dt == self.compute_dtype else self.h64_f32
            sc = fp8[g[:, 0].to(torch.int64)].unsqueeze(-1)
            pts = lut[g[:, 1:].to(torch.int64)].reshape(n_grp, 64)
            dec_rot = pts * sc
            out = dec_rot @ h64
            return out.reshape(shape_t).to(dt)

        if codec_id == CODEC_D4_SHIFT256_H64:
            n_grp = n_el // 64
            g = raw_u8.reshape(n_grp, 17)
            lut = self.d4_shift256_lut if dt == self.compute_dtype else self.d4_shift256_lut_f32
            fp8 = self.fp8_lut if dt == self.compute_dtype else self.fp8_lut_f32
            h64 = self.h64 if dt == self.compute_dtype else self.h64_f32
            sc = fp8[g[:, 0].to(torch.int64)].unsqueeze(-1)
            pts = lut[g[:, 1:].to(torch.int64)].reshape(n_grp, 64)
            dec_rot = pts * sc
            out = dec_rot @ h64
            return out.reshape(shape_t).to(dt)

        if codec_id == CODEC_D4_4D4STAR_H64:
            n_grp = n_el // 128
            g = raw_u8.reshape(n_grp, 25)
            lut = self.d4_15_lut if dt == self.compute_dtype else self.d4_15_lut_f32
            fp8 = self.fp8_lut if dt == self.compute_dtype else self.fp8_lut_f32
            h64 = self.h64 if dt == self.compute_dtype else self.h64_f32
            sc = fp8[g[:, 0].to(torch.int64)].unsqueeze(-1)
            b = g[:, 1:].reshape(n_grp, 8, 3).to(torch.int32)
            v24 = b[..., 0] | (b[..., 1] << 8) | (b[..., 2] << 16)
            codes = torch.stack(
                (v24 & 63, (v24 >> 6) & 63, (v24 >> 12) & 63, (v24 >> 18) & 63), dim=-1
            ).reshape(n_grp, 32).to(torch.int64)
            pts = lut[codes].reshape(n_grp, 128) * sc
            out = pts.reshape(n_grp * 2, 64) @ h64
            return out.reshape(shape_t).to(dt)

        if codec_id in (CODEC_E8_H64, CODEC_E8_PLE_OFFLINE):
            n_grp = n_el // 64
            g = raw_u8.reshape(n_grp, 33)
            out_flat = torch.empty((n_grp, 64), dtype=dt, device=self.device)
            cg = 16384  # 1M elements per chunk -> ~48 MiB FP64 scratch instead of 32 GiB!
            for g0 in range(0, n_grp, cg):
                g1 = min(n_grp, g0 + cg)
                gc_s = g[g0:g1]
                ng = g1 - g0
                sc = self.fp8_lut_f32[gc_s[:, 0].to(torch.int64)].unsqueeze(-1)
                nb = gc_s[:, 1:].reshape(ng, 8, 4)
                nibs = torch.stack((nb & 15, (nb >> 4) & 15), dim=-1).reshape(ng, 8, 8).to(torch.float64)
                c_mod = torch.matmul(nibs, self.e8_b_f64)
                q = _decode_e8_torch((c_mod - self.e8_shift_f64) / 16.0)
                c_dec = c_mod - 16.0 * q
                dec_rot = (c_dec - self.e8_shift_f64).to(torch.float32).reshape(ng, 64) * sc
                if codec_id == CODEC_E8_H64:
                    dec_rot = dec_rot @ self.h64_f32
                out_flat[g0:g1] = dec_rot.to(dt)
            return out_flat.reshape(shape_t)

        raise ValueError(f"unsupported codec_id={codec_id}")


# ---------------------------------------------------------------------------
# Exact Qwen4-35B-A3B (Qwen4Exp) Functional Math Primitives
# ---------------------------------------------------------------------------

def qwen4_rms_norm(x: Any, weight: Any, *, group_size: int | None = None, eps: float = 1e-6) -> Any:
    """Exact Qwen4ExpTextRMSNorm: FP32 group norm * (1.0 + weight.float())."""
    import torch

    orig_dt = x.dtype
    xf = x.float()
    if group_size is not None:
        xf = xf.reshape(*xf.shape[:-1], -1, group_size)
    out = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)
    if group_size is not None:
        out = out.flatten(-2)
    out = out * (1.0 + weight.float())
    return out.to(orig_dt)


def qwen4_rms_norm_gated(hidden_states: Any, gate: Any, weight: Any, *, eps: float = 1e-6, act: str = "sigmoid") -> Any:
    """Exact Qwen4ExpTextRMSNormGated (NO +1 offset on weight; sigmoid gate for Qwen4-35B-A3B)."""
    import torch
    import torch.nn.functional as F

    orig_dt = hidden_states.dtype
    h = hidden_states.float()
    h = h * torch.rsqrt(h.pow(2).mean(-1, keepdim=True) + eps)
    h = weight.to(orig_dt) * h.to(orig_dt)
    g = torch.sigmoid(gate.float()) if act == "sigmoid" else F.silu(gate.float())
    return (h * g).to(orig_dt)


def qwen4_rotate_half(x: Any) -> Any:
    import torch

    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


def qwen4_apply_rope(q: Any, cos: Any, sin: Any, k: Any = None, *, unsqueeze_dim: int = 1) -> Any:
    """Exact modeling_qwen4_exp.py apply_rotary_pos_emb."""
    import torch

    c = cos.unsqueeze(unsqueeze_dim)
    s = sin.unsqueeze(unsqueeze_dim)
    rdim = c.shape[-1]
    q_r, q_n = q[..., :rdim], q[..., rdim:]
    q_out = torch.cat(((q_r * c) + (qwen4_rotate_half(q_r) * s), q_n), dim=-1)
    if k is None:
        return q_out
    k_r, k_n = k[..., :rdim], k[..., rdim:]
    k_out = torch.cat(((k_r * c) + (qwen4_rotate_half(k_r) * s), k_n), dim=-1)
    return q_out, k_out


def qwen4_l2norm(x: Any, dim: int = -1, eps: float = 1e-6) -> Any:
    import torch

    return x * torch.rsqrt((x * x).sum(dim=dim, keepdim=True) + eps)


def qwen4_recurrent_gdn(
    query: Any,
    key: Any,
    value: Any,
    g: Any,
    beta: Any,
    initial_state: Any = None,
) -> tuple[Any, Any]:
    """Exact modeling_qwen4_exp.py torch_recurrent_gated_delta_rule (FP32 state)."""
    import torch

    orig_dt = query.dtype
    b, slen, nk, dk = key.shape
    nv, dv = value.shape[-2:]
    if nk != nv:
        rep = nv // nk
        query = query.repeat_interleave(rep, dim=2)
        key = key.repeat_interleave(rep, dim=2)
    q, k, v, bt, dec = [x.transpose(1, 2).float().contiguous() for x in (query, key, value, beta, g)]
    q = qwen4_l2norm(q, dim=-1, eps=1e-6) * (dk ** -0.5)
    k = qwen4_l2norm(k, dim=-1, eps=1e-6)

    if initial_state is None:
        state = torch.zeros((b, nv, dk, dv), dtype=torch.float32, device=q.device)
    else:
        state = initial_state.to(dtype=torch.float32, device=q.device)
    out = torch.zeros_like(v)
    for i in range(slen):
        qt, kt, vt = q[:, :, i], k[:, :, i], v[:, :, i]
        dt = dec[:, :, i].exp()[..., None, None]
        state = state * dt
        kv_mem = (state * kt.unsqueeze(-1)).sum(dim=-2)
        delta = (vt - kv_mem) * bt[:, :, i].unsqueeze(-1)
        state = state + kt.unsqueeze(-1) * delta.unsqueeze(-2)
        out[:, :, i] = (state * qt.unsqueeze(-1)).sum(dim=-2)
    return out.transpose(1, 2).contiguous().to(orig_dt), state


def qwen4_chunk_gdn(
    query: Any,
    key: Any,
    value: Any,
    g: Any,
    beta: Any,
    initial_state: Any = None,
    chunk_size: int = 64,
) -> tuple[Any, Any]:
    """Exact modeling_qwen4_exp.py torch_chunk_gated_delta_rule (fast prefill)."""
    import torch
    import torch.nn.functional as F

    orig_dt = query.dtype
    b, slen, nk, dk = key.shape
    nv, dv = value.shape[-2:]
    if nk != nv:
        rep = nv // nk
        query = query.repeat_interleave(rep, dim=2)
        key = key.repeat_interleave(rep, dim=2)
    q, k, v, bt, dec = [x.transpose(1, 2).float().contiguous() for x in (query, key, value, beta, g)]
    q = qwen4_l2norm(q, dim=-1, eps=1e-6) * (dk ** -0.5)
    k = qwen4_l2norm(k, dim=-1, eps=1e-6)

    pad_sz = (chunk_size - slen % chunk_size) % chunk_size
    if pad_sz > 0:
        q = F.pad(q, (0, 0, 0, pad_sz))
        k = F.pad(k, (0, 0, 0, pad_sz))
        v = F.pad(v, (0, 0, 0, pad_sz))
        bt = F.pad(bt, (0, pad_sz))
        dec = F.pad(dec, (0, pad_sz))
    n_chunks = (slen + pad_sz) // chunk_size
    v_beta = v * bt.unsqueeze(-1)
    k_beta = k * bt.unsqueeze(-1)
    q = q.reshape(b, nv, n_chunks, chunk_size, dk)
    k = k.reshape(b, nv, n_chunks, chunk_size, dk)
    k_beta = k_beta.reshape(b, nv, n_chunks, chunk_size, dk)
    v_beta = v_beta.reshape(b, nv, n_chunks, chunk_size, dv)
    dec = dec.reshape(b, nv, n_chunks, chunk_size)

    upper = torch.ones((chunk_size, chunk_size), dtype=torch.bool, device=q.device).triu(1)
    cum_dec = dec.cumsum(dim=3)
    pw_dec = (cum_dec.unsqueeze(4) - cum_dec.unsqueeze(3)).masked_fill(upper, float("-inf")).exp()
    ut_sys = (k_beta @ k.transpose(-1, -2)) * pw_dec
    intra = (q @ k.transpose(-1, -2)) * pw_dec
    dec_kb = k_beta * cum_dec.exp().unsqueeze(-1)
    new_v = torch.linalg.solve_triangular(ut_sys, v_beta, upper=False, unitriangular=True)
    k_cum = torch.linalg.solve_triangular(ut_sys, dec_kb, upper=False, unitriangular=True)

    if initial_state is None:
        state = torch.zeros((b, nv, dk, dv), dtype=torch.float32, device=q.device)
    else:
        state = initial_state.to(dtype=torch.float32, device=q.device)
    out = torch.zeros_like(new_v)
    q = q * cum_dec.exp().unsqueeze(-1)
    k = k * (cum_dec[..., -1:] - cum_dec).exp().unsqueeze(-1)
    ch_dec = cum_dec[..., -1].exp()[..., None, None]

    for i in range(n_chunks):
        v_new = new_v[:, :, i] - k_cum[:, :, i] @ state
        out[:, :, i] = q[:, :, i] @ state + intra[:, :, i] @ v_new
        state = state * ch_dec[:, :, i] + k[:, :, i].transpose(-1, -2) @ v_new

    out = out.reshape(b, nv, n_chunks * chunk_size, dv)[:, :, :slen]
    return out.transpose(1, 2).contiguous().to(orig_dt), state


def _shift_right_ignore_eos(token_ids: Any, shift: int, eos_id: int) -> Any:
    """Exact modeling_qwen4_exp.py _shift_right_ignore_eos."""
    import torch

    if shift == 0:
        return token_ids
    bsz, slen = token_ids.shape
    pos = torch.arange(slen, device=token_ids.device, dtype=torch.long)
    eos_pos = torch.where(token_ids == eos_id, pos, -1)
    prev_eos_inc = torch.cummax(eos_pos, dim=1).values
    prev_eos = torch.cat([eos_pos.new_full((bsz, 1), -1), prev_eos_inc[:, :-1]], dim=1)
    seg_start = prev_eos + 1
    pos_in_seg = pos.unsqueeze(0) - seg_start
    src_pos = pos - shift
    gather_pos = src_pos.clamp_min(0).unsqueeze(0).expand(bsz, -1)
    shifted = token_ids.gather(dim=1, index=gather_pos)
    valid = (pos_in_seg >= shift) & (src_pos.unsqueeze(0) >= 0)
    return torch.where(valid, shifted, token_ids.new_full((), eos_id))


# ---------------------------------------------------------------------------
# True 8 GiB VRAM + CPU-mmap Packed Engine
# ---------------------------------------------------------------------------

class SiliQwen4PackedEngine:
    """Runs real 56.8B Qwen/Qwen4-35B-A3B inside <= 7.8 GiB VRAM & low CPU RSS from .slqw v4."""

    def __init__(
        self,
        archive_path: Path,
        *,
        verdict_path: Path | None = None,
        lora_path: Path | None = None,
        device: str = "cuda:0",
        compute_dtype: Any = None,
        max_vram_gib: float = 7.80,
        vram_experts_override: int | None = None,
        skip_preload_verify: bool = False,
        nvfp4_kv: bool = True,
    ) -> None:
        import torch

        self.archive_path = Path(archive_path)
        self.device = torch.device(device)
        self.compute_dtype = compute_dtype if compute_dtype is not None else (
            torch.bfloat16 if self.device.type == "cuda" else torch.float32
        )
        self.nvfp4_kv = bool(nvfp4_kv)
        self.deq = FastCodecDequant(self.device, self.compute_dtype)

        if not skip_preload_verify:
            self.vinfo = verify_slqw4_archive(self.archive_path, verdict_path=verdict_path)
        else:
            # Still parse & validate header + manifest bounds safely
            fd_tmp, st_tmp = open_regular_fd_safe(self.archive_path)
            try:
                from .siliqwen4_codecs import SLQW_V4_HEADER_BYTES, load_json_strict_bytes, parse_slqw4_header

                hdr_raw = os.pread(fd_tmp, SLQW_V4_HEADER_BYTES, 0)
                hdr = parse_slqw4_header(hdr_raw)
                m_raw = os.pread(fd_tmp, hdr["manifest_bytes"], hdr["manifest_offset"])
                manifest = load_json_strict_bytes(m_raw, label="slqw4_manifest")
                self.vinfo = {"header": hdr, "manifest": manifest, "verified": False}
            finally:
                os.close(fd_tmp)

        self.hdr = self.vinfo["header"]
        self.manifest = self.vinfo["manifest"]
        self.cfg = Qwen4ArchConfig.from_int_dict(self.manifest["architecture"])
        self.p_off = int(self.hdr["payload_offset"])

        # Open read-only mmap over .slqw v4 archive (zero RAM copy for CPU-pinned PLE/embed/cold experts!)
        self._fd, _ = open_regular_fd_safe(self.archive_path)
        self._mm = mmap.mmap(self._fd, 0, access=mmap.ACCESS_READ)

        # Build fast lookup maps
        self.entries: dict[str, dict[str, Any]] = {
            e["name"]: e for e in self.manifest["tensors"]
        }

        # Determine hot/cold expert split per layer
        num_exp = self.cfg.num_experts
        self.vram_experts = (
            int(vram_experts_override)
            if vram_experts_override is not None
            else int(self.hdr["routed_vram_experts"])
        )
        self.vram_experts = max(0, min(num_exp, self.vram_experts))
        self.cpu_experts = num_exp - self.vram_experts

        raw_orders = self.manifest.get("zipf_hot_orders")
        self.hot_orders: list[list[int]] = []
        for l_idx in range(self.cfg.num_layers):
            if raw_orders is not None and l_idx < len(raw_orders) and len(raw_orders[l_idx]) == num_exp:
                self.hot_orders.append([int(x) for x in raw_orders[l_idx]])
            else:
                self.hot_orders.append(list(range(num_exp)))

        # Map expert_id -> (is_gpu_bool, slot_idx_in_gpu_or_original_eid)
        self.expert_gpu_slot: list[list[int]] = []
        for l_idx in range(self.cfg.num_layers):
            slots = [-1] * num_exp
            for slot_i, eid in enumerate(self.hot_orders[l_idx][: self.vram_experts]):
                slots[eid] = slot_i
            self.expert_gpu_slot.append(slots)

        # Load GPU-resident packed weights directly into VRAM (1 tensor at a time -> minimal CPU RSS!)
        self.gpu_packed: dict[str, tuple[Any, int, tuple[int, ...]]] = {}
        self.gpu_dense_small: dict[str, Any] = {}
        self.gpu_hot_gu: list[Any] = []
        self.gpu_hot_dn: list[Any] = []
        self.moe_gu_meta: list[tuple[int, int, int]] = []  # (abs_off, bytes_per_exp, codec_id)
        self.moe_dn_meta: list[tuple[int, int, int]] = []

        self._load_gpu_weights()

        # Precompute PLE shard index metadata for O(1) mmap row gathering
        self.ple_shards_meta: list[tuple[int, int, int, int, int]] = []  # (row_start, row_end, abs_off, bytes_per_row, codec_id)
        self._init_ple_metadata()

        # Precompute RoPE inv_freq (partial_rotary_factor=0.25, rope_theta=1e7)
        rot_dim = max(2, (self.cfg.head_dim // 4) & ~1)
        self.rot_dim = rot_dim
        self.rope_inv_freq = 1.0 / (
            10000000.0 ** (torch.arange(0, rot_dim, 2, dtype=torch.float32, device=self.device) / float(rot_dim))
        )

        # Optional K=1 LoRA recovery adapters
        self.lora_adapters: dict[str, tuple[Any, Any, float]] = {}
        if lora_path is not None and Path(lora_path).is_file():
            self._load_lora_sidecar(Path(lora_path))

        # Hyst2 MoE telemetry cache (tracks hits/misses on hot vs cold experts)
        exp_bytes = max(1, (self.cfg.moe_intermediate_size * self.cfg.hidden_size * 3 * 17) // 64)
        self.moe_cache = Hyst2MoECache256(
            num_layers=self.cfg.num_layers,
            num_experts=self.cfg.num_experts,
            hot_cap_per_layer=max(1, self.vram_experts),
            expert_bytes=exp_bytes,
            initial_hot_orders=self.hot_orders,
        )
        self.hot_expert_hits = 0
        self.cold_expert_fetches = 0
        self.caches: list[dict[str, Any]] = [{} for _ in range(self.cfg.num_layers)]
        self.ple_token_ctx: Any = None
        self.ple_conv_state: Any = None
        self.past_len = 0

        if self.device.type == "cuda" and torch.cuda.is_available():
            peak_b = int(torch.cuda.max_memory_allocated(self.device))
            alloc_b = int(torch.cuda.memory_allocated(self.device))
            require(
                alloc_b <= int(max_vram_gib * GIB),
                "PACKED_VRAM_CAP_EXCEEDED",
                f"allocated={alloc_b / GIB:.3f} GiB > {max_vram_gib:.3f} GiB (peak={peak_b / GIB:.3f} GiB)",
            )

    def close(self) -> None:
        mm = getattr(self, "_mm", None)
        if mm is not None:
            mm.close()
            self._mm = None
        fd = getattr(self, "_fd", -1)
        if fd >= 0:
            os.close(fd)
            self._fd = -1

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass

    def _read_u8_cpu_from_mmap(self, abs_off: int, nbytes: int) -> Any:
        import torch

        buf = bytearray(self._mm[abs_off : abs_off + nbytes])
        return torch.frombuffer(buf, dtype=torch.uint8)

    def _load_gpu_weights(self) -> None:
        import torch

        for name, entry in self.entries.items():
            grp = entry["group"]
            if grp in ("ple_ngram_table", "embed_tokens"):
                continue
            if grp == "moe_routed_experts":
                continue
            abs_off = self.p_off + int(entry["offset"])
            nbytes = int(entry["nbytes"])
            cid = int(entry["codec_id"])
            shape = tuple(int(d) for d in entry["shape"])
            u8_cpu = self._read_u8_cpu_from_mmap(abs_off, nbytes)
            if cid == CODEC_FP32_RAW:
                self.gpu_dense_small[name] = u8_cpu.view(torch.float32).reshape(shape).to(self.device)
            elif cid == CODEC_INT64_RAW:
                self.gpu_dense_small[name] = u8_cpu.view(torch.int64).reshape(shape).to("cpu")
            else:
                self.gpu_packed[name] = (u8_cpu.to(self.device), cid, shape)

        # Load 184/256 Zipf-hot routed experts per layer directly into GPU VRAM
        for l_idx in range(self.cfg.num_layers):
            gu_name = f"model.language_model.layers.{l_idx}.mlp.experts.gate_up_proj"
            dn_name = f"model.language_model.layers.{l_idx}.mlp.experts.down_proj"
            for lst, meta_lst, ename in (
                (self.gpu_hot_gu, self.moe_gu_meta, gu_name),
                (self.gpu_hot_dn, self.moe_dn_meta, dn_name),
            ):
                e = self.entries[ename]
                abs_off = self.p_off + int(e["offset"])
                nbytes = int(e["nbytes"])
                cid = int(e["codec_id"])
                n_exp = int(e["shape"][0])
                bpe = nbytes // n_exp
                require(bpe * n_exp == nbytes, "MOE_BPE_DIV", ename)
                meta_lst.append((abs_off, bpe, cid))
                if self.vram_experts > 0:
                    hot_buf = torch.empty((self.vram_experts, bpe), dtype=torch.uint8, device=self.device)
                    for slot_i, eid in enumerate(self.hot_orders[l_idx][: self.vram_experts]):
                        e_off = abs_off + eid * bpe
                        chunk = self._read_u8_cpu_from_mmap(e_off, bpe)
                        hot_buf[slot_i].copy_(chunk, non_blocking=False)
                    lst.append(hot_buf)
                else:
                    lst.append(None)

    def _init_ple_metadata(self) -> None:
        import torch

        pfx = f"model.language_model.layers.{self.cfg.ple_layer_idx}.ple.ple_embedding"
        self.ple_layer_mult = self.gpu_dense_small[f"{pfx}.layer_multipliers"].to("cpu", dtype=torch.int64)
        self.ple_head_offsets = self.gpu_dense_small[f"{pfx}.ngram_heads_offsets"].to("cpu", dtype=torch.int64)
        self.ple_head_vsizes = self.gpu_dense_small[f"{pfx}.ngram_heads_vocab_sizes"].to("cpu", dtype=torch.int64)
        cur_row = 0
        for s_idx in range(self.cfg.ple_shards):
            sname = f"{pfx}.ngram_embedding.shard_{s_idx}.weight"
            e = self.entries[sname]
            rows = int(e["shape"][0])
            cols = int(e["shape"][1])
            cid = int(e["codec_id"])
            abs_off = self.p_off + int(e["offset"])
            self.ple_shards_meta.append((cur_row, cur_row + rows, abs_off, cols, cid))
            cur_row += rows
        self.ple_total_rows = cur_row
        self.ple_rows_per_shard = self.ple_shards_meta[0][1] - self.ple_shards_meta[0][0]

    def _load_lora_sidecar(self, lora_path: Path) -> None:
        import torch
        from safetensors.torch import load_file

        sd = load_file(str(lora_path), device=str(self.device))
        meta_keys = sorted(k[:-len(".lora_A")] for k in sd if k.endswith(".lora_A"))
        for target in meta_keys:
            a_t = sd[f"{target}.lora_A"].to(device=self.device, dtype=self.compute_dtype)
            b_t = sd[f"{target}.lora_B"].to(device=self.device, dtype=self.compute_dtype)
            sc_k = f"{target}.lora_scale"
            sc = float(sd[sc_k].item()) if sc_k in sd else 1.0
            self.lora_adapters[target] = (a_t, b_t, sc)

    def _linear_packed(self, x: Any, weight_name: str) -> Any:
        import torch
        import torch.nn.functional as F

        x_c = x.to(self.compute_dtype)
        if weight_name in self.gpu_packed:
            raw_u8, cid, shape = self.gpu_packed[weight_name]
            # Stream large 2D matrices (e.g. lm_head [248320, 2048] = 1 GiB BF16) in 8192-row tiles -> <48 MiB VRAM!
            if len(shape) == 2 and shape[0] > 16384:
                out_f, in_f = shape
                bpr = expected_packed_bytes([in_f], cid)
                tile = 8192
                out = torch.empty((*x_c.shape[:-1], out_f), dtype=self.compute_dtype, device=self.device)
                for r0 in range(0, out_f, tile):
                    r1 = min(out_f, r0 + tile)
                    w_sub = self.deq.dequant_u8(raw_u8[r0 * bpr : r1 * bpr], cid, (r1 - r0, in_f), out_dtype=self.compute_dtype)
                    out[..., r0:r1] = F.linear(x_c, w_sub)
                    del w_sub
            else:
                w = self.deq.dequant_u8(raw_u8, cid, shape, out_dtype=self.compute_dtype)
                out = F.linear(x_c, w)
                del w
        else:
            w = self.gpu_dense_small[weight_name].to(self.compute_dtype)
            out = F.linear(x_c, w)
        if weight_name in self.lora_adapters:
            a_t, b_t, sc = self.lora_adapters[weight_name]
            out = out + (F.linear(F.linear(x_c, a_t), b_t) * sc)
        return out

    def _lookup_embed_mmap(self, input_ids: Any) -> Any:
        import torch

        e = self.entries["model.language_model.embed_tokens.weight"]
        abs_off = self.p_off + int(e["offset"])
        cid = int(e["codec_id"])
        dim = int(e["shape"][1])
        bpr = expected_packed_bytes([dim], cid)
        ids_flat = input_ids.detach().to("cpu", dtype=torch.int64).reshape(-1).tolist()
        raw_cat = bytearray(len(ids_flat) * bpr)
        for i, tid in enumerate(ids_flat):
            r_off = abs_off + tid * bpr
            raw_cat[i * bpr : (i + 1) * bpr] = self._mm[r_off : r_off + bpr]
        u8 = torch.frombuffer(raw_cat, dtype=torch.uint8).to(self.device)
        out = self.deq.dequant_u8(u8, cid, (len(ids_flat), dim), out_dtype=self.compute_dtype)
        return out.reshape(*input_ids.shape, dim)

    def _lookup_ple_mmap(self, input_ids: Any, *, use_cache: bool = True) -> Any:
        import torch

        ids_cpu = input_ids.detach().to("cpu", dtype=torch.int64)
        bsz, slen = ids_cpu.shape
        eos_id = int(self.cfg.eos_token_id)
        ctx_len = 2  # ngram_size - 1 = 3 - 1 = 2

        if use_cache and self.ple_token_ctx is not None:
            prev_ctx = self.ple_token_ctx.clone()
        else:
            prev_ctx = ids_cpu.new_full((bsz, ctx_len), eos_id)

        token_history = torch.cat([prev_ctx, ids_cpu], dim=-1)
        if use_cache:
            self.ple_token_ctx = token_history[:, -ctx_len:].clone()

        shifted = [_shift_right_ignore_eos(token_history, sh, eos_id) for sh in range(3)]
        h_per_ng = self.cfg.ple_num_heads // 2
        blocks = []
        for ng in (2, 3):
            s0 = (ng - 2) * h_per_ng
            s1 = s0 + h_per_ng
            mixed = shifted[0] * self.ple_layer_mult[0]
            for pos in range(1, ng):
                mixed = torch.bitwise_xor(mixed, shifted[pos] * self.ple_layer_mult[pos])
            vsz = self.ple_head_vsizes[s0:s1]
            offs = self.ple_head_offsets[s0:s1]
            ng_ids = torch.remainder(mixed.unsqueeze(-1), vsz.view(1, 1, -1)) + offs.view(1, 1, -1)
            blocks.append(ng_ids)

        all_row_ids = torch.cat(blocks, dim=-1)[:, -slen:, :]  # [B, S, 16]
        flat_rows = all_row_ids.reshape(-1).tolist()
        rps = self.ple_rows_per_shard
        cid = self.ple_shards_meta[0][4]
        hd = self.cfg.ple_head_dim
        grp_el = 32 if cid == CODEC_MXFP8_G32 else (128 if cid == CODEC_D4_4D4STAR_H64 else (1 if cid in (CODEC_FP32_RAW, CODEC_INT64_RAW) else 64))
        if hd % grp_el == 0:
            bpr = expected_packed_bytes([hd], cid)
            raw_cat = bytearray(len(flat_rows) * bpr)
            for i, rid in enumerate(flat_rows):
                sh_i = rid // rps
                local_r = rid - sh_i * rps
                r_off = self.ple_shards_meta[sh_i][2] + local_r * bpr
                raw_cat[i * bpr : (i + 1) * bpr] = self._mm[r_off : r_off + bpr]
            u8 = torch.frombuffer(raw_cat, dtype=torch.uint8).to(self.device)
            rows_dec = self.deq.dequant_u8(u8, cid, (len(flat_rows), hd), out_dtype=self.compute_dtype)
        else:
            rows_per_blk = grp_el // hd
            bpb = expected_packed_bytes([grp_el], cid)
            raw_cat = bytearray(len(flat_rows) * bpb)
            sub_idx = []
            for i, rid in enumerate(flat_rows):
                sh_i = rid // rps
                local_r = rid - sh_i * rps
                blk_i = local_r // rows_per_blk
                sub_idx.append(local_r % rows_per_blk)
                b_off = self.ple_shards_meta[sh_i][2] + blk_i * bpb
                raw_cat[i * bpb : (i + 1) * bpb] = self._mm[b_off : b_off + bpb]
            u8 = torch.frombuffer(raw_cat, dtype=torch.uint8).to(self.device)
            blks_dec = self.deq.dequant_u8(u8, cid, (len(flat_rows), rows_per_blk, hd), out_dtype=self.compute_dtype)
            idx_t = torch.tensor(sub_idx, dtype=torch.int64, device=self.device)
            rows_dec = blks_dec[torch.arange(len(flat_rows), device=self.device), idx_t]
        return rows_dec.reshape(bsz, slen, self.cfg.ple_num_heads * hd)

    def _run_ple_layer(self, hidden_states: Any, input_ids: Any, *, use_cache: bool = True) -> Any:
        import torch
        import torch.nn.functional as F

        pfx = f"model.language_model.layers.{self.cfg.ple_layer_idx}.ple"
        bsz, slen, _ = hidden_states.shape
        hdim = self.cfg.hidden_size
        hc = self.cfg.hc_count
        emb = self._lookup_ple_mmap(input_ids, use_cache=use_cache)
        k_proj = self._linear_packed(emb, f"{pfx}.key_proj.weight")
        k_norm = qwen4_rms_norm(k_proj, self.gpu_dense_small[f"{pfx}.norm_key.weight"], group_size=hdim, eps=self.cfg.rms_norm_eps)
        k_norm = k_norm.unflatten(-1, (hc, hdim))
        val = self._linear_packed(emb, f"{pfx}.value_proj.weight")
        q_norm = qwen4_rms_norm(hidden_states, self.gpu_dense_small[f"{pfx}.norm_query.weight"], group_size=hdim, eps=self.cfg.rms_norm_eps)
        q_norm = q_norm.unflatten(-1, (hc, hdim))

        gate = (k_norm.float() * q_norm.float()).sum(dim=-1, keepdim=True) / math.sqrt(float(hdim))
        gate = gate.abs().clamp_min(1e-6).sqrt() * gate.sign()
        gated_val = (torch.sigmoid(gate).to(self.compute_dtype) * val.unsqueeze(-2)).flatten(-2)
        gv_norm = qwen4_rms_norm(gated_val, self.gpu_dense_small[f"{pfx}.norm_conv.weight"], group_size=hdim, eps=self.cfg.rms_norm_eps)

        # Dilated causal conv1d (k=4, dilation=3 -> state_len=9)
        state_len = (self.cfg.ple_conv_kernel_size - 1) * 3
        gv_t = gv_norm.transpose(1, 2)  # [B, 4H, S]
        if use_cache and self.ple_conv_state is not None:
            cat_c = torch.cat([self.ple_conv_state, gv_t], dim=-1)
        else:
            cat_c = F.pad(gv_t, (state_len, 0))
        if use_cache:
            if cat_c.shape[-1] < state_len:
                self.ple_conv_state = F.pad(cat_c, (state_len - cat_c.shape[-1], 0)).detach().clone()
            else:
                self.ple_conv_state = cat_c[..., -state_len:].detach().clone()
        conv_in = cat_c[..., -(state_len + slen) :]
        cw = self.gpu_dense_small[f"{pfx}.conv1d.weight"].to(self.compute_dtype)
        c_out = F.silu(F.conv1d(conv_in, cw, dilation=3, groups=hc * hdim)).transpose(1, 2)
        return hidden_states + gated_val + c_out

    def _run_gated_residual(self, hyper_input: Any, pfx: str, *, use_combine: bool = True) -> Any:
        import torch
        import torch.nn.functional as F

        hdim = self.cfg.hidden_size
        hc = self.cfg.hc_count
        normed = qwen4_rms_norm(hyper_input, self.gpu_dense_small[f"{pfx}.hc_norm.weight"], group_size=hdim, eps=self.cfg.rms_norm_eps)
        w = F.silu(self._linear_packed(normed, f"{pfx}.input_mix_weight_down.weight") / float(hc))
        w = torch.sigmoid(self._linear_packed(w, f"{pfx}.input_mix_weight_up.weight"))
        w = w.unflatten(-1, (hc, hdim))
        mixed = (w * normed.unflatten(-1, (hc, hdim))).mean(dim=-2)
        if not use_combine:
            return mixed
        inj = 2.0 * torch.sigmoid(self._linear_packed(normed, f"{pfx}.block_inject_weight.weight") / float(hc))
        return mixed, hyper_input, inj

    def _run_gdn_layer(self, x: Any, l_idx: int, *, use_cache: bool = True) -> Any:
        import torch
        import torch.nn.functional as F

        pfx = f"model.language_model.layers.{l_idx}.linear_attn"
        bsz, slen, _ = x.shape
        qkv = self._linear_packed(x, f"{pfx}.in_proj_qkv.weight").transpose(1, 2)
        z = self._linear_packed(x, f"{pfx}.in_proj_z.weight").reshape(bsz, slen, self.cfg.linear_num_value_heads, self.cfg.linear_value_head_dim)
        b_val = self._linear_packed(x, f"{pfx}.in_proj_b.weight")
        a_val = self._linear_packed(x, f"{pfx}.in_proj_a.weight")

        k_sz = self.cfg.linear_conv_kernel_dim
        cw = self.gpu_dense_small[f"{pfx}.conv1d.weight"].to(self.compute_dtype)
        cache = self.caches[l_idx] if use_cache else None
        prev_conv = cache.get("conv") if cache is not None else None
        if prev_conv is not None:
            cat_c = torch.cat([prev_conv, qkv], dim=-1)
        else:
            cat_c = F.pad(qkv, (k_sz - 1, 0))
        if cache is not None:
            cache["conv"] = cat_c[..., -(k_sz - 1) :].detach().clone()
        conv_in = cat_c[..., -(k_sz - 1 + slen) :]
        mixed_qkv = F.silu(F.conv1d(conv_in, cw, groups=cw.shape[0])).transpose(1, 2)

        k_dim = self.cfg.linear_num_key_heads * self.cfg.linear_key_head_dim
        v_dim = self.cfg.linear_num_value_heads * self.cfg.linear_value_head_dim
        q_raw, k_raw, v_raw = torch.split(mixed_qkv, [k_dim, k_dim, v_dim], dim=-1)
        q = q_raw.reshape(bsz, slen, self.cfg.linear_num_key_heads, self.cfg.linear_key_head_dim)
        k = k_raw.reshape(bsz, slen, self.cfg.linear_num_key_heads, self.cfg.linear_key_head_dim)
        v = v_raw.reshape(bsz, slen, self.cfg.linear_num_value_heads, self.cfg.linear_value_head_dim)

        beta = torch.sigmoid(b_val)
        a_log = self.gpu_dense_small[f"{pfx}.A_log"]
        dt_bias = self.gpu_dense_small[f"{pfx}.dt_bias"]
        g = -a_log.float().exp() * F.softplus(a_val.float() + dt_bias.float())

        rec_state = cache.get("S") if cache is not None else None
        if slen == 1 and rec_state is not None:
            core_out, new_s = qwen4_recurrent_gdn(q, k, v, g, beta, initial_state=rec_state)
        else:
            core_out, new_s = qwen4_chunk_gdn(q, k, v, g, beta, initial_state=rec_state)
        if cache is not None:
            cache["S"] = new_s.detach()

        nw = self.gpu_dense_small[f"{pfx}.norm.weight"]
        core_out = qwen4_rms_norm_gated(core_out, z, nw, eps=self.cfg.rms_norm_eps, act="sigmoid")
        return self._linear_packed(core_out.reshape(bsz, slen, v_dim), f"{pfx}.out_proj.weight")

    def _run_qsa_layer(self, x: Any, l_idx: int, full_cos: Any, full_sin: Any, *, use_cache: bool = True) -> Any:
        import torch
        import torch.nn.functional as F

        pfx = f"model.language_model.layers.{l_idx}.self_attn"
        bsz, slen, _ = x.shape
        nq = self.cfg.num_attention_heads
        nkv = self.cfg.num_key_value_heads
        hd = self.cfg.head_dim
        cur_cos = full_cos[:, -slen:, :]
        cur_sin = full_sin[:, -slen:, :]
        cache = self.caches[l_idx] if use_cache else None

        # 1. QSA Indexer (exact modeling_qwen4_exp.py Block-4 selection)
        idx_qk = self._linear_packed(x, f"{pfx}.indexer.index_qk_proj.weight")
        iq_dim = self.cfg.indexer_n_heads * self.cfg.indexer_head_dim
        iq_raw, ik_raw = torch.split(idx_qk, [iq_dim, self.cfg.indexer_kv_heads * self.cfg.indexer_head_dim], dim=-1)
        iq = qwen4_rms_norm(
            iq_raw.reshape(bsz, slen, self.cfg.indexer_n_heads, self.cfg.indexer_head_dim),
            self.gpu_dense_small[f"{pfx}.indexer.q_layernorm.weight"],
            eps=self.cfg.rms_norm_eps,
        )
        iq = qwen4_apply_rope(iq, cur_cos, cur_sin, unsqueeze_dim=2)
        ik_cur = ik_raw.reshape(bsz, slen, self.cfg.indexer_head_dim)
        if cache is not None and cache.get("idx_k") is not None:
            all_ik = torch.cat([cache["idx_k"], ik_cur], dim=1)
        else:
            all_ik = ik_cur
        if cache is not None:
            cache["idx_k"] = all_ik.detach()

        t_len = int(all_ik.shape[1])
        past_len = t_len - slen

        # 2. Main Q/K/V + Gate + QK-norm + partial RoPE
        qg = self._linear_packed(x, f"{pfx}.q_proj.weight").view(bsz, slen, nq, 2 * hd)
        q_raw, gate = torch.chunk(qg, 2, dim=-1)
        gate = gate.reshape(bsz, slen, nq * hd)
        q = qwen4_rms_norm(q_raw, self.gpu_dense_small[f"{pfx}.q_norm.weight"], eps=self.cfg.rms_norm_eps).transpose(1, 2)
        k = qwen4_rms_norm(
            self._linear_packed(x, f"{pfx}.k_proj.weight").view(bsz, slen, nkv, hd),
            self.gpu_dense_small[f"{pfx}.k_norm.weight"],
            eps=self.cfg.rms_norm_eps,
        ).transpose(1, 2)
        v = self._linear_packed(x, f"{pfx}.v_proj.weight").view(bsz, slen, nkv, hd).transpose(1, 2)
        q, k = qwen4_apply_rope(q, cur_cos, cur_sin, k=k, unsqueeze_dim=1)

        if self.nvfp4_kv:
            k_store = quantize_dequant_nvfp4_kv_torch(k).to(self.compute_dtype)
            v_store = quantize_dequant_nvfp4_kv_torch(v).to(self.compute_dtype)
        else:
            k_store, v_store = k, v

        if cache is not None and cache.get("k") is not None:
            k_all = torch.cat([cache["k"], k_store], dim=2)
            v_all = torch.cat([cache["v"], v_store], dim=2)
        else:
            k_all, v_all = k_store, v_store
        if cache is not None:
            cache["k"] = k_all.detach()
            cache["v"] = v_all.detach()

        # Build causal mask + QSA top-512 block mask (when t_len > 2048)
        q_pos = torch.arange(past_len, past_len + slen, device=self.device)[:, None]
        k_pos = torch.arange(0, t_len, device=self.device)[None, :]
        causal_ok = k_pos <= q_pos  # [S, T]
        token_budget = 2048
        comp_ratio = 4
        if t_len > token_budget:
            block_topk = token_budget // comp_ratio
            sel_mask = torch.zeros((bsz, 1, slen, t_len), dtype=torch.bool, device=self.device)
            k_ln_w = self.gpu_dense_small[f"{pfx}.indexer.k_layernorm.weight"]
            for bi in range(bsz):
                for qi in range(slen):
                    vis_len = past_len + qi + 1
                    n_blk = vis_len // comp_ratio
                    if n_blk > 0:
                        blk_k = all_ik[bi, : n_blk * comp_ratio].view(n_blk, comp_ratio, self.cfg.indexer_head_dim).float().mean(dim=1).to(self.compute_dtype)
                        blk_k = qwen4_rms_norm(blk_k, k_ln_w, eps=self.cfg.rms_norm_eps)
                        g_starts = torch.arange(0, n_blk * comp_ratio, comp_ratio, device=self.device)
                        blk_k = qwen4_apply_rope(
                            blk_k.unsqueeze(0),
                            full_cos[bi, g_starts].unsqueeze(0),
                            full_sin[bi, g_starts].unsqueeze(0),
                            unsqueeze_dim=1,
                        ).squeeze(0)
                        sc = torch.matmul(iq[bi, qi].float(), blk_k.float().t()).t()
                        sc = torch.relu(sc).sum(dim=-1) / math.sqrt(float(self.cfg.indexer_head_dim))
                        top_b = sc.topk(min(block_topk, n_blk), dim=0).indices
                        for tb in top_b.tolist():
                            sel_mask[bi, 0, qi, tb * comp_ratio : (tb + 1) * comp_ratio] = True
                    if n_blk * comp_ratio < vis_len:
                        sel_mask[bi, 0, qi, n_blk * comp_ratio : vis_len] = True
            attn_mask = causal_ok[None, None, :, :] & sel_mask
        else:
            attn_mask = causal_ok[None, None, :, :]

        rep = nq // nkv
        k_rep = k_all.repeat_interleave(rep, dim=1)
        v_rep = v_all.repeat_interleave(rep, dim=1)
        attn_out = F.scaled_dot_product_attention(q, k_rep, v_rep, attn_mask=attn_mask, scale=hd ** -0.5)
        attn_out = attn_out.transpose(1, 2).contiguous().reshape(bsz, slen, nq * hd)
        attn_out = attn_out * torch.sigmoid(gate)
        return self._linear_packed(attn_out, f"{pfx}.o_proj.weight")

    def _fetch_expert_weights(self, l_idx: int, eid: int) -> tuple[Any, Any]:
        import torch

        slot = self.expert_gpu_slot[l_idx][eid]
        gu_off, gu_bpe, gu_cid = self.moe_gu_meta[l_idx]
        dn_off, dn_bpe, dn_cid = self.moe_dn_meta[l_idx]
        interm = self.cfg.moe_intermediate_size
        hdim = self.cfg.hidden_size
        if slot >= 0:
            self.hot_expert_hits += 1
            gu_u8 = self.gpu_hot_gu[l_idx][slot]
            dn_u8 = self.gpu_hot_dn[l_idx][slot]
        else:
            self.cold_expert_fetches += 1
            gu_u8 = self._read_u8_cpu_from_mmap(gu_off + eid * gu_bpe, gu_bpe).to(self.device)
            dn_u8 = self._read_u8_cpu_from_mmap(dn_off + eid * dn_bpe, dn_bpe).to(self.device)
        w_gu = self.deq.dequant_u8(gu_u8, gu_cid, (2 * interm, hdim), out_dtype=self.compute_dtype)
        w_dn = self.deq.dequant_u8(dn_u8, dn_cid, (hdim, interm), out_dtype=self.compute_dtype)
        return w_gu, w_dn

    def _run_moe_layer(self, x: Any, l_idx: int) -> Any:
        import torch
        import torch.nn.functional as F

        pfx = f"model.language_model.layers.{l_idx}.mlp"
        bsz, slen, hdim = x.shape
        x_flat = x.reshape(-1, hdim)

        router_logits = self._linear_packed(x_flat, f"{pfx}.gate.weight")
        probs = F.softmax(router_logits.float(), dim=-1)
        top_w, top_idx = torch.topk(probs, self.cfg.top_k, dim=-1)
        top_w = (top_w / top_w.sum(dim=-1, keepdim=True).clamp_min(1e-12)).to(self.compute_dtype)

        self.moe_cache.access_experts(l_idx, [int(e) for e in top_idx.reshape(-1).tolist()])

        final_out = torch.zeros_like(x_flat, dtype=self.compute_dtype)
        unique_eids = torch.unique(top_idx).tolist()
        for eid in unique_eids:
            tok_mask = top_idx == eid
            tok_pos, k_pos = torch.where(tok_mask)
            w_gu, w_dn = self._fetch_expert_weights(l_idx, int(eid))
            cur_x = x_flat[tok_pos]
            g_p, u_p = F.linear(cur_x, w_gu).chunk(2, dim=-1)
            e_out = F.linear(F.silu(g_p) * u_p, w_dn)
            e_out = e_out * top_w[tok_pos, k_pos].unsqueeze(-1)
            final_out.index_add_(0, tok_pos, e_out)

        # Shared expert + sigmoid gate
        sh_g = self._linear_packed(x_flat, f"{pfx}.shared_expert.gate_proj.weight")
        sh_u = self._linear_packed(x_flat, f"{pfx}.shared_expert.up_proj.weight")
        sh_out = self._linear_packed(F.silu(sh_g) * sh_u, f"{pfx}.shared_expert.down_proj.weight")
        sh_gate = torch.sigmoid(self._linear_packed(x_flat, f"{pfx}.shared_expert_gate.weight"))
        final_out = final_out + sh_gate * sh_out
        return final_out.reshape(bsz, slen, hdim)

    def reset_state(self) -> None:
        self.caches = [{} for _ in range(self.cfg.num_layers)]
        self.ple_token_ctx = None
        self.ple_conv_state = None
        self.past_len = 0
        self.hot_expert_hits = 0
        self.cold_expert_fetches = 0
        self.moe_cache.reset_hyst2()

    def forward_logits(self, input_ids: Any, *, use_cache: bool = True) -> Any:
        import torch

        with torch.no_grad():
            bsz, slen = input_ids.shape
            inputs_embeds = self._lookup_embed_mmap(input_ids)
            hidden_states = inputs_embeds.repeat(1, 1, self.cfg.hc_count)

            # Full cos/sin up to past_len + slen for QSA indexer + attention
            total_len = (self.past_len + slen) if use_cache else slen
            pos = torch.arange(0, total_len, dtype=torch.float32, device=self.device)
            freqs = torch.outer(pos, self.rope_inv_freq)
            full_cos = torch.cat((freqs.cos(), freqs.cos()), dim=-1).unsqueeze(0).expand(bsz, -1, -1).to(self.compute_dtype)
            full_sin = torch.cat((freqs.sin(), freqs.sin()), dim=-1).unsqueeze(0).expand(bsz, -1, -1).to(self.compute_dtype)

            for l_idx in range(self.cfg.num_layers):
                lpfx = f"model.language_model.layers.{l_idx}"
                if l_idx == self.cfg.ple_layer_idx:
                    hidden_states = self._run_ple_layer(hidden_states, input_ids, use_cache=use_cache)
                block_in, hyper_in, inj_w = self._run_gated_residual(
                    hidden_states, f"{lpfx}.attn_hyper_connection", use_combine=True
                )
                is_qsa = ((l_idx + 1) % self.cfg.full_attention_interval) == 0
                if is_qsa:
                    attn_out = self._run_qsa_layer(block_in, l_idx, full_cos, full_sin, use_cache=use_cache)
                else:
                    attn_out = self._run_gdn_layer(block_in, l_idx, use_cache=use_cache)
                hidden_states = hyper_in + (attn_out.unsqueeze(-2) * inj_w.unsqueeze(-1)).flatten(-2)

                mlp_in, hyper_in, inj_w = self._run_gated_residual(
                    hidden_states, f"{lpfx}.mlp_hyper_connection", use_combine=True
                )
                mlp_out = self._run_moe_layer(mlp_in, l_idx)
                hidden_states = hyper_in + (mlp_out.unsqueeze(-2) * inj_w.unsqueeze(-1)).flatten(-2)

            if use_cache:
                self.past_len += slen
            final_h = self._run_gated_residual(
                hidden_states, "model.language_model.hyper_connection_mixer", use_combine=False
            )
            return self._linear_packed(final_h, "lm_head.weight")

    def generate_greedy(
        self,
        prompt_ids: Sequence[int],
        *,
        max_new_tokens: int = 32,
        eos_token_ids: Sequence[int] = (248044, 248046),
        measure_nvml: bool = True,
    ) -> dict[str, Any]:
        import torch

        self.reset_state()
        eos_set = set(int(x) for x in eos_token_ids)
        generated = [int(t) for t in prompt_ids]
        step_shas: list[str] = []

        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        with NvmlEnergyMonitorV4(allow_cpu_fallback=True) as mon:
            t0 = time.perf_counter()
            inp = torch.tensor([generated], dtype=torch.int64, device=self.device)
            logits = self.forward_logits(inp, use_cache=True)
            if self.device.type == "cuda":
                torch.cuda.synchronize(self.device)
            t_prefill = time.perf_counter() - t0
            last_vec = logits[0, -1].float().cpu().tolist()
            step_shas.append(sha256_fp32_bytes(last_vec))
            nxt = int(logits[0, -1].argmax(dim=-1).item())
            generated.append(nxt)

            t_dec0 = time.perf_counter()
            n_decoded = 1
            for _ in range(max_new_tokens - 1):
                if nxt in eos_set:
                    break
                tok_t = torch.tensor([[nxt]], dtype=torch.int64, device=self.device)
                logits = self.forward_logits(tok_t, use_cache=True)
                last_vec = logits[0, -1].float().cpu().tolist()
                step_shas.append(sha256_fp32_bytes(last_vec))
                nxt = int(logits[0, -1].argmax(dim=-1).item())
                generated.append(nxt)
                n_decoded += 1
            if self.device.type == "cuda":
                torch.cuda.synchronize(self.device)
            t_decode = time.perf_counter() - t_dec0

        nvml = mon.summary(tokens=max(1, n_decoded)) if measure_nvml else None
        peak_vram_bytes = int(torch.cuda.max_memory_allocated(self.device)) if self.device.type == "cuda" else 0
        total_acc = self.hot_expert_hits + self.cold_expert_fetches
        return {
            "prompt_len": len(prompt_ids),
            "generated_ids": generated,
            "new_tokens": generated[len(prompt_ids) :],
            "n_decoded": n_decoded,
            "prefill_s": round(t_prefill, 4),
            "decode_s": round(t_decode, 4),
            "prefill_tok_s": round(len(prompt_ids) / max(t_prefill, 1e-6), 2),
            "decode_tok_s": round(max(1, n_decoded - 1) / max(t_decode, 1e-6), 2) if n_decoded > 1 else 0.0,
            "peak_vram_bytes": peak_vram_bytes,
            "peak_vram_gib": round(peak_vram_bytes / float(GIB), 4),
            "hot_expert_hits": self.hot_expert_hits,
            "cold_expert_fetches": self.cold_expert_fetches,
            "hot_hit_rate": round(self.hot_expert_hits / max(1, total_acc), 4),
            "step_logits_sha256": step_shas,
            "nvml_telemetry": nvml,
        }


def run_parity_selftest_against_transformers() -> dict[str, Any]:
    """Verify exact numerical parity (< 1e-4 FP32) between SiliQwen4PackedEngine and transformers Qwen4ExpForCausalLM."""
    import tempfile
    import torch
    from transformers.models.qwen4_exp.configuration_qwen4_exp import Qwen4ExpTextConfig
    from transformers.models.qwen4_exp.modeling_qwen4_exp import Qwen4ExpForCausalLM
    from .siliqwen4_codecs import write_slqw4_archive, classify_qwen4_tensor, pack_tensor_torch

    torch.manual_seed(20261205)
    tcfg = Qwen4ExpTextConfig(
        vocab_size=256,
        hidden_size=64,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=32,
        linear_conv_kernel_dim=4,
        linear_key_head_dim=16,
        linear_value_head_dim=16,
        linear_num_key_heads=2,
        linear_num_value_heads=4,
        moe_intermediate_size=32,
        shared_expert_intermediate_size=32,
        num_experts=8,
        num_experts_per_tok=2,
        hc_count=4,
        hc_lowrank=16,
        ple_layer_ids=[2],
        ple_embed_dim=64,
        ple_conv_kernel_size=4,
        ngram_size=3,
        heads_per_ngram=2,
        ngram_vocab_size_base=32,
        make_ngram_vocab_size_divisible_by=16,
        split_ngram_parts=2,
        indexer_n_heads=2,
        indexer_kv_heads=1,
        indexer_head_dim=16,
        indexer_budget=2048,
        indexer_compress_ratio=4,
        output_gate_type="sigmoid",
        bos_token_id=1,
        eos_token_id=2,
        tie_word_embeddings=False,
        rope_parameters={
            "mrope_interleaved": True,
            "mrope_section": [2, 1, 1],
            "partial_rotary_factor": 0.25,
            "rope_theta": 10000000.0,
            "rope_type": "default",
        },
        layer_types=["linear_attention", "linear_attention", "linear_attention", "full_attention"],
    )
    ref = Qwen4ExpForCausalLM(tcfg).eval()
    # Give non-zero random norms so (1.0 + weight) and RMSNormGated are genuinely exercised
    with torch.no_grad():
        for n, p in ref.named_parameters():
            if "norm" in n or "A_log" in n or "dt_bias" in n:
                p.uniform_(-0.2, 0.2)
            else:
                p.normal_(0.0, 0.05)

    # Convert ref state_dict to exact Qwen/Qwen4-35B-A3B sharded naming & pack losslessly (FP32/I64)
    sd_raw = ref.state_dict()
    ple_w = sd_raw["model.layers.1.ple.ple_embedding.ngram_embedding.weight"]
    total_rows = int(ple_w.shape[0])
    half = total_rows // 2
    tensors_with_bytes = []
    for k, v in sorted(sd_raw.items()):
        if k == "model.layers.1.ple.ple_embedding.ngram_embedding.weight":
            for si, sl in enumerate((ple_w[:half], ple_w[half:])):
                tname = f"model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_{si}.weight"
                rb, _, sq, rt = pack_tensor_torch(sl, CODEC_FP32_RAW, return_dq=False)
                tensors_with_bytes.append((
                    {"name": tname, "group": "ple_ngram_table", "codec_id": CODEC_FP32_RAW,
                     "residency": RESIDENCY_CPU_PINNED, "shape": list(sl.shape), "sqnr_db": sq, "quant_rt_err": rt},
                    rb,
                ))
            continue
        tname = ("model.language_model." + k[len("model."):]) if k.startswith("model.") else k
        grp = classify_qwen4_tensor(tname)
        cid = CODEC_INT64_RAW if v.dtype == torch.int64 else CODEC_FP32_RAW
        res = RESIDENCY_CPU_PINNED if grp in ("embed_tokens", "ple_ngram_table") else RESIDENCY_GPU
        rb, _, sq, rt = pack_tensor_torch(v, cid, return_dq=False)
        tensors_with_bytes.append((
            {"name": tname, "group": grp, "codec_id": cid,
             "residency": res, "shape": list(v.shape), "sqnr_db": sq, "quant_rt_err": rt},
            rb,
        ))

    arch = Qwen4ArchConfig(
        num_layers=4, full_attention_interval=4, hidden_size=64, vocab_size=256,
        bos_token_id=1, eos_token_id=2, num_experts=8, top_k=2,
        moe_intermediate_size=32, shared_expert_intermediate_size=32,
        hc_count=4, hc_lowrank=16, linear_num_key_heads=2, linear_key_head_dim=16,
        linear_num_value_heads=4, linear_value_head_dim=16, linear_conv_kernel_dim=4,
        num_attention_heads=4, num_key_value_heads=2, head_dim=32,
        indexer_n_heads=2, indexer_kv_heads=1, indexer_head_dim=16,
        ple_layer_idx=1, ple_num_heads=4, ple_head_dim=16,
        ple_vocab_per_head=total_rows // 4, ple_shards=2, ple_conv_kernel_size=4,
    )
    with tempfile.TemporaryDirectory() as td:
        arc = Path(td) / "parity_test.slqw"
        write_slqw4_archive(
            arc, sku="B2", flags=0, arch=arch.to_int_dict(),
            routed_vram_experts=6, routed_cpu_experts=2,
            tensors_with_bytes=tensors_with_bytes,
        )
        eng = SiliQwen4PackedEngine(arc, device="cpu", compute_dtype=torch.float32, nvfp4_kv=False)
        try:
            prompt = torch.tensor([[5, 19, 2, 42, 77, 13, 88]], dtype=torch.int64)
            with torch.no_grad():
                ref_out = ref(input_ids=prompt, use_cache=True)
                ref_logits = ref_out.logits
                eng_logits = eng.forward_logits(prompt, use_cache=True)
                prefill_max_diff = float((ref_logits - eng_logits).abs().max().item())

                # Multi-step cached decode parity (3 decode steps!)
                past = ref_out.past_key_values
                decode_diffs = []
                for next_tok in (91, 14, 200):
                    nt = torch.tensor([[next_tok]], dtype=torch.int64)
                    r2 = ref(input_ids=nt, past_key_values=past, use_cache=True)
                    past = r2.past_key_values
                    e2 = eng.forward_logits(nt, use_cache=True)
                    decode_diffs.append(float((r2.logits - e2).abs().max().item()))
        finally:
            eng.close()

    max_decode_diff = max(decode_diffs)
    passed = (prefill_max_diff < 1e-4) and (max_decode_diff < 1e-4)
    return {
        "prefill_max_abs_diff": prefill_max_diff,
        "decode_step_max_abs_diffs": decode_diffs,
        "max_decode_diff": max_decode_diff,
        "passed": passed,
    }


def _cli_main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="SiliQwen-4 True 8 GiB Packed Engine")
    ap.add_argument("--parity-selftest", action="store_true", help="Verify exact float parity vs transformers Qwen4ExpForCausalLM")
    ap.add_argument("--archive", type=Path, help="Path to .slqw v4 archive")
    ap.add_argument("--verdict", type=Path, default=None)
    ap.add_argument("--lora", type=Path, default=None)
    ap.add_argument("--device", type=str, default="cuda:0")
    ap.add_argument("--vram-experts", type=int, default=None)
    ap.add_argument("--prompt-ids", type=str, default="1,2,3")
    ap.add_argument("--max-new-tokens", type=int, default=32)
    args = ap.parse_args(argv)

    if args.parity_selftest:
        res = run_parity_selftest_against_transformers()
        sys.stdout.write(canonical_json_bytes(res).decode("utf-8") + "\n")
        return 0 if res["passed"] else 1

    if args.archive is not None:
        eng = SiliQwen4PackedEngine(
            args.archive, verdict_path=args.verdict, lora_path=args.lora,
            device=args.device, vram_experts_override=args.vram_experts,
        )
        try:
            pids = [int(x.strip()) for x in args.prompt_ids.split(",") if x.strip()]
            res = eng.generate_greedy(pids, max_new_tokens=args.max_new_tokens)
            sys.stdout.write(canonical_json_bytes(res).decode("utf-8") + "\n")
        finally:
            eng.close()
        return 0

    ap.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(_cli_main())
