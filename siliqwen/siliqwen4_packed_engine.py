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
    CODEC_RATES_BPW,
    CONSTANT_RECURRENT_BYTES,
    CUDA_CTX_OVERHEAD_BYTES,
    GIB,
    MIB,
    QWEN4_GROUP_PARAMS,
    RESIDENCY_CPU_PINNED,
    RESIDENCY_GPU,
    STATIC_SCRATCH_BYTES,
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
    quant_bytes_exact,
    require,
    verify_slqw4_archive,
)
from .siliqwen4_runtime import (
    Hyst2MoECache256,
    NvmlEnergyMonitorV4,
    Qwen4ArchConfig,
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

        # UE8M0 power-of-two table [0..254] -> 2^(e - 127); byte 0xFF (255) is OCP MXFP8 NaN slot (never +inf)
        exps = torch.arange(256, dtype=torch.float32, device=self.device) - 127.0
        ue8m0_lut = torch.pow(2.0, exps)
        ue8m0_lut[255] = float("nan")
        self.ue8m0_lut_f32 = ue8m0_lut.contiguous()

        # Positive FP8 E4M3FN scale LUT [1..126] (strictly increasing) for on-device Q5 Block-4 D4_SHIFT256+H64 packing
        self.fp8_pos_1_126_f32 = self.fp8_lut_f32[1:127].contiguous()

        # Packed NVFP4 KV cache LUTs: 4-bit E2M1 nibbles + 1-byte unsigned E5M3 scale per 16 elements (4.5 bpw = 5,760 B/tok)
        self.e2m1_pos_lut_f32 = torch.tensor(
            (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0), dtype=torch.float32, device=self.device
        ).contiguous()
        self.e2m1_signed_lut_f32 = torch.tensor(
            (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0),
            dtype=torch.float32,
            device=self.device,
        ).contiguous()
        # Unsigned E5M3 scale table [0..254] finite; byte 0xFF (255) reserved as OCP-aligned NaN sentinel
        u_e5m3 = [0.0]
        for code in range(1, 255):
            e = code >> 3
            m = code & 7
            if e == 0:
                u_e5m3.append((m / 8.0) * (2.0 ** -14))
            else:
                u_e5m3.append((1.0 + m / 8.0) * (2.0 ** (e - 15)))
        u_e5m3.append(float("nan"))
        self.u_e5m3_lut_f32 = torch.tensor(u_e5m3, dtype=torch.float32, device=self.device).contiguous()
        self.u_e5m3_finite_lut_f32 = self.u_e5m3_lut_f32[:255].contiguous()

    def pack_nvfp4_kv(self, t: Any) -> tuple[Any, Any]:
        """Pack [..., hd] (hd % 16 == 0) into uint8 NVFP4 nibbles + uint8 unsigned E5M3 block-16 scales (9*hd/16 B)."""
        import torch

        orig_shape = tuple(t.shape)
        hd = int(orig_shape[-1])
        require(hd % 16 == 0, "NVFP4_KV_DIM", f"head_dim {hd} must be multiple of 16")
        x = t.to(device=self.device, dtype=torch.float32).reshape(*orig_shape[:-1], hd // 16, 16)
        amax = x.abs().amax(dim=-1)  # [..., hd//16]
        scale_f32 = (amax / 6.0).clamp(min=0.0, max=float(self.u_e5m3_finite_lut_f32[-1].item()))

        idx_hi = torch.searchsorted(self.u_e5m3_finite_lut_f32, scale_f32).clamp(min=0, max=254)
        idx_lo = (idx_hi - 1).clamp(min=0)
        v_lo = self.u_e5m3_finite_lut_f32[idx_lo]
        v_hi = self.u_e5m3_finite_lut_f32[idx_hi]
        use_hi = (v_hi - scale_f32) < (scale_f32 - v_lo)
        sc_u8 = torch.where(use_hi, idx_hi, idx_lo).to(torch.uint8)
        # Preserve non-zero tiny vectors with min positive subnormal scale (code 1) instead of flushing to 0
        sc_u8 = torch.where((amax > 0.0) & (sc_u8 == 0), torch.ones_like(sc_u8), sc_u8)
        sc_dec = self.u_e5m3_finite_lut_f32[sc_u8.to(torch.int64)].unsqueeze(-1)
        sc_safe = sc_dec.clamp_min(1e-12)

        abs_u = (x / sc_safe).abs().clamp(max=6.0)
        mag_idx = (abs_u.unsqueeze(-1) - self.e2m1_pos_lut_f32).abs().argmin(dim=-1).to(torch.uint8)
        sign_bit = torch.where(
            (x < 0.0) & (mag_idx > 0),
            torch.tensor(8, dtype=torch.uint8, device=self.device),
            torch.tensor(0, dtype=torch.uint8, device=self.device),
        )
        nib = (sign_bit | mag_idx).reshape(*orig_shape[:-1], hd)
        q_u8 = (nib[..., 0::2] | (nib[..., 1::2] << 4)).contiguous()
        return q_u8, sc_u8.contiguous()

    def unpack_nvfp4_kv(self, q_u8: Any, sc_u8: Any, *, out_dtype: Any = None) -> Any:
        """Unpack (q_u8 [..., hd//2], sc_u8 [..., hd//16]) back to [..., hd] in out_dtype."""
        import torch

        require(
            not bool((sc_u8 == 255).any().item()),
            "NVFP4_E5M3_NAN_SCALE",
            "NVFP4 KV scale byte 0xFF (NaN sentinel) encountered",
        )
        dt = out_dtype if out_dtype is not None else self.compute_dtype
        lo = (q_u8 & 0x0F).to(torch.int64)
        hi = ((q_u8 >> 4) & 0x0F).to(torch.int64)
        vals = torch.stack((self.e2m1_signed_lut_f32[lo], self.e2m1_signed_lut_f32[hi]), dim=-1)
        lead_shape = q_u8.shape[:-1]
        hd = int(q_u8.shape[-1]) * 2
        vals = vals.reshape(*lead_shape, hd // 16, 16)
        sc = self.u_e5m3_lut_f32[sc_u8.to(torch.int64)].unsqueeze(-1)
        return (vals * sc).reshape(*lead_shape, hd).to(dt)

    def pack_qsa_idx_block4(self, blk_k: Any) -> tuple[Any, Any | None]:
        """Pack Block-4 averaged QSA indexer keys [bsz, n_blk, idx_hd].

        For idx_hd % 64 == 0 (real Qwen4 idx_hd=128), uses exact Q5 D4_SHIFT256 + H64
        (17 B / 64 dims -> 34 B / Block-4 / layer = 85 B/tok across 10 QSA layers).
        For small synthetic mock dims (idx_hd % 16 == 0, not % 64), uses packed NVFP4 block-16.
        """
        import torch

        bsz, n_blk, idx_hd = (int(d) for d in blk_k.shape)
        if idx_hd % 64 == 0:
            n_g_per_blk = idx_hd // 64
            n_grp = bsz * n_blk * n_g_per_blk
            rot = blk_k.to(device=self.device, dtype=torch.float32).reshape(n_grp, 64) @ self.h64_f32
            rms = torch.sqrt((rot * rot).mean(dim=-1)).clamp_min(1e-8)
            cb = self.d4_shift256_lut_f32  # [256, 4]
            best_mse = torch.full((n_grp,), float("inf"), dtype=torch.float32, device=self.device)
            best_sb = torch.ones((n_grp,), dtype=torch.uint8, device=self.device)
            best_codes = torch.zeros((n_grp, 16), dtype=torch.uint8, device=self.device)
            for mult in (0.55, 0.75, 1.00):
                target_sc = (rms * mult).clamp(
                    min=float(self.fp8_pos_1_126_f32[0].item()),
                    max=float(self.fp8_pos_1_126_f32[-1].item()),
                )
                i_hi = torch.searchsorted(self.fp8_pos_1_126_f32, target_sc).clamp(min=0, max=125)
                i_lo = (i_hi - 1).clamp(min=0)
                v_lo = self.fp8_pos_1_126_f32[i_lo]
                v_hi = self.fp8_pos_1_126_f32[i_hi]
                sb = (torch.where((v_hi - target_sc) < (target_sc - v_lo), i_hi, i_lo) + 1).to(torch.uint8)
                sc = self.fp8_lut_f32[sb.to(torch.int64)]
                y = (rot / sc.unsqueeze(-1)).reshape(n_grp, 16, 4)
                # Chunked nearest-neighbor over D4_SHIFT256 (256 points) to keep scratch tiny
                codes = torch.empty((n_grp, 16), dtype=torch.uint8, device=self.device)
                dec_rot = torch.empty((n_grp, 64), dtype=torch.float32, device=self.device)
                cg = 1024
                for g0 in range(0, n_grp, cg):
                    g1 = min(n_grp, g0 + cg)
                    ys = y[g0:g1]  # [ng, 16, 4]
                    # ||ys - cb||^2 = ||ys||^2 + ||cb||^2 - 2 ys @ cb^T
                    d2 = (ys * ys).sum(dim=-1, keepdim=True) + (cb * cb).sum(dim=-1).view(1, 1, 256) - 2.0 * torch.matmul(ys, cb.t())
                    c_sub = d2.argmin(dim=-1).to(torch.uint8)
                    codes[g0:g1] = c_sub
                    dec_rot[g0:g1] = (cb[c_sub.to(torch.int64)].reshape(g1 - g0, 64)) * sc[g0:g1].unsqueeze(-1)
                mse = ((rot - dec_rot) ** 2).sum(dim=-1)
                better = mse < best_mse
                best_mse = torch.where(better, mse, best_mse)
                best_sb = torch.where(better, sb, best_sb)
                best_codes = torch.where(better.unsqueeze(-1), codes, best_codes)
            packed = torch.cat((best_sb.unsqueeze(-1), best_codes), dim=-1).reshape(bsz, n_blk, n_g_per_blk * 17)
            return packed.contiguous(), None
        return self.pack_nvfp4_kv(blk_k)

    def unpack_qsa_idx_block4(
        self,
        blk_u8: Any,
        blk_sc: Any | None,
        idx_hd: int,
        *,
        out_dtype: Any = None,
    ) -> Any:
        """Unpack Block-4 QSA indexer keys back to [bsz, n_blk, idx_hd]."""
        dt = out_dtype if out_dtype is not None else self.compute_dtype
        bsz, n_blk = int(blk_u8.shape[0]), int(blk_u8.shape[1])
        if blk_sc is None:
            return self.dequant_u8(blk_u8.reshape(-1), CODEC_D4_SHIFT256_H64, (bsz, n_blk, idx_hd), out_dtype=dt)
        return self.unpack_nvfp4_kv(blk_u8, blk_sc, out_dtype=dt)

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
            require(
                not bool((g[:, 0] == 255).any().item()),
                "MXFP8_UE8M0_NAN_SCALE",
                "UE8M0 scale byte 0xFF (NaN slot) encountered during MXFP8 dequantization",
            )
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
    """Runs real 55.5B packed text-core of Qwen/Qwen4-35B-A3B inside <= 7.8 GiB VRAM & low CPU RSS from .slqw v4."""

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
        kv_cache_mode: str | None = None,
        qsa_token_budget: int = 2048,
    ) -> None:
        import torch

        self.archive_path = Path(archive_path)
        self.device = torch.device(device)
        self.compute_dtype = compute_dtype if compute_dtype is not None else (
            torch.bfloat16 if self.device.type == "cuda" else torch.float32
        )
        if kv_cache_mode is None:
            self.kv_cache_mode = "packed_q5" if bool(nvfp4_kv) else "bf16"
        else:
            require(
                kv_cache_mode in ("packed_q5", "bf16"),
                "BAD_KV_CACHE_MODE",
                f"kv_cache_mode must be 'packed_q5' or 'bf16', got {kv_cache_mode!r}",
            )
            self.kv_cache_mode = str(kv_cache_mode)
        self.nvfp4_kv = self.kv_cache_mode == "packed_q5"
        require(
            type(qsa_token_budget) is int and qsa_token_budget >= 4 and (qsa_token_budget % 4 == 0),
            "BAD_QSA_TOKEN_BUDGET",
            f"qsa_token_budget must be multiple of 4 >= 4, got {qsa_token_budget!r}",
        )
        self.qsa_token_budget = qsa_token_budget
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
            b_key = f"{target}.lora_B"
            require(b_key in sd, "LORA_MISSING_B", f"missing {b_key} in LoRA sidecar")
            require(target in self.entries, "LORA_UNKNOWN_TARGET", f"LoRA target {target!r} not in archive")
            t_shape = self.entries[target]["shape"]
            require(len(t_shape) == 2, "LORA_NON_2D_TARGET", f"LoRA target {target!r} shape {t_shape} is not 2D")
            out_f, in_f = int(t_shape[0]), int(t_shape[1])

            a_raw = sd[f"{target}.lora_A"]
            b_raw = sd[b_key]
            require(
                a_raw.ndim == 2 and b_raw.ndim == 2,
                "LORA_BAD_SHAPE",
                f"{target}: lora_A/lora_B must be 2D, got {tuple(a_raw.shape)} and {tuple(b_raw.shape)}",
            )
            rank_a, a_in = int(a_raw.shape[0]), int(a_raw.shape[1])
            b_out, rank_b = int(b_raw.shape[0]), int(b_raw.shape[1])
            require(
                rank_a > 0 and rank_a == rank_b and a_in == in_f and b_out == out_f,
                "LORA_BAD_SHAPE",
                f"{target}: adapter ({rank_a},{a_in})x({b_out},{rank_b}) mismatches target ({out_f},{in_f})",
            )
            require(
                bool(torch.isfinite(a_raw).all().item()) and bool(torch.isfinite(b_raw).all().item()),
                "LORA_NONFINITE",
                f"{target}: non-finite values in lora_A or lora_B",
            )

            sc_k = f"{target}.lora_scale"
            sc = float(sd[sc_k].item()) if sc_k in sd else 1.0
            require(math.isfinite(sc), "LORA_NONFINITE", f"{target}: non-finite lora_scale={sc!r}")

            a_t = a_raw.to(device=self.device, dtype=self.compute_dtype)
            b_t = b_raw.to(device=self.device, dtype=self.compute_dtype)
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
        vocab_size = int(e["shape"][0])
        dim = int(e["shape"][1])
        bpr = expected_packed_bytes([dim], cid)
        mm_len = len(self._mm)
        ids_flat = input_ids.detach().to("cpu", dtype=torch.int64).reshape(-1).tolist()
        raw_cat = bytearray(len(ids_flat) * bpr)
        for i, tid in enumerate(ids_flat):
            require(0 <= tid < vocab_size, "EMBED_TOKEN_OOB", f"token_id {tid} out of range [0, {vocab_size})")
            r_off = abs_off + tid * bpr
            require(r_off + bpr <= mm_len, "EMBED_MMAP_OOB", f"token_id {tid} mmap slice [{r_off}:{r_off + bpr}] > {mm_len}")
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
        mm_len = len(self._mm)
        n_shards = len(self.ple_shards_meta)
        if hd % grp_el == 0:
            bpr = expected_packed_bytes([hd], cid)
            raw_cat = bytearray(len(flat_rows) * bpr)
            for i, rid in enumerate(flat_rows):
                require(0 <= rid < self.ple_total_rows, "PLE_ROW_OOB", f"ple row_id {rid} out of range [0, {self.ple_total_rows})")
                sh_i = rid // rps
                require(0 <= sh_i < n_shards, "PLE_ROW_OOB", f"ple shard {sh_i} out of range [0, {n_shards})")
                local_r = rid - sh_i * rps
                r_off = self.ple_shards_meta[sh_i][2] + local_r * bpr
                require(
                    0 <= r_off and r_off + bpr <= mm_len,
                    "PLE_MMAP_OOB",
                    f"ple row_id {rid} mmap slice [{r_off}:{r_off + bpr}] > {mm_len}",
                )
                raw_cat[i * bpr : (i + 1) * bpr] = self._mm[r_off : r_off + bpr]
            u8 = torch.frombuffer(raw_cat, dtype=torch.uint8).to(self.device)
            rows_dec = self.deq.dequant_u8(u8, cid, (len(flat_rows), hd), out_dtype=self.compute_dtype)
        else:
            rows_per_blk = grp_el // hd
            bpb = expected_packed_bytes([grp_el], cid)
            raw_cat = bytearray(len(flat_rows) * bpb)
            sub_idx = []
            for i, rid in enumerate(flat_rows):
                require(0 <= rid < self.ple_total_rows, "PLE_ROW_OOB", f"ple row_id {rid} out of range [0, {self.ple_total_rows})")
                sh_i = rid // rps
                require(0 <= sh_i < n_shards, "PLE_ROW_OOB", f"ple shard {sh_i} out of range [0, {n_shards})")
                local_r = rid - sh_i * rps
                blk_i = local_r // rows_per_blk
                sub_idx.append(local_r % rows_per_blk)
                b_off = self.ple_shards_meta[sh_i][2] + blk_i * bpb
                require(
                    0 <= b_off and b_off + bpb <= mm_len,
                    "PLE_MMAP_OOB",
                    f"ple row_id {rid} mmap slice [{b_off}:{b_off + bpb}] > {mm_len}",
                )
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

    def _compute_rope_cos_sin(self, pos_1d: Any, bsz: int) -> tuple[Any, Any]:
        """Compute RoPE (cos, sin) for explicit 1D positions in bounded 4096-position chunks."""
        import torch

        n_pos = int(pos_1d.shape[0])
        rot_dim = self.rot_dim
        if n_pos <= 4096:
            freqs = torch.outer(pos_1d.to(dtype=torch.float32, device=self.device), self.rope_inv_freq)
            cos = torch.cat((freqs.cos(), freqs.cos()), dim=-1).to(self.compute_dtype)
            sin = torch.cat((freqs.sin(), freqs.sin()), dim=-1).to(self.compute_dtype)
        else:
            cos = torch.empty((n_pos, rot_dim), dtype=self.compute_dtype, device=self.device)
            sin = torch.empty((n_pos, rot_dim), dtype=self.compute_dtype, device=self.device)
            for p0 in range(0, n_pos, 4096):
                p1 = min(n_pos, p0 + 4096)
                freqs = torch.outer(pos_1d[p0:p1].to(dtype=torch.float32, device=self.device), self.rope_inv_freq)
                cos[p0:p1] = torch.cat((freqs.cos(), freqs.cos()), dim=-1).to(self.compute_dtype)
                sin[p0:p1] = torch.cat((freqs.sin(), freqs.sin()), dim=-1).to(self.compute_dtype)
                del freqs
        return cos.unsqueeze(0).expand(bsz, -1, -1), sin.unsqueeze(0).expand(bsz, -1, -1)

    def _run_qsa_layer(self, x: Any, l_idx: int, cur_cos: Any, cur_sin: Any, *, use_cache: bool = True) -> Any:
        import torch
        import torch.nn.functional as F

        pfx = f"model.language_model.layers.{l_idx}.self_attn"
        bsz, slen, _ = x.shape
        nq = self.cfg.num_attention_heads
        nkv = self.cfg.num_key_value_heads
        hd = self.cfg.head_dim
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
        comp_ratio = 4
        token_budget = self.qsa_token_budget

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
        rep = nq // nkv

        if self.kv_cache_mode == "packed_q5":
            # Real packed uint8 KV (NVFP4 4-bit nibbles + 1 B/16 scale = 5,760 B/tok)
            # + packed Block-4 Q5 D4_SHIFT256+H64 indexer keys (85 B/tok + <= 7,680 B tail)
            prev_t_len = int(cache.get("t_len", 0)) if cache is not None else 0
            t_len = prev_t_len + slen
            past_len = prev_t_len

            prev_tail = cache.pop("idx_k_tail", None) if cache is not None else None
            if prev_tail is not None and int(prev_tail.shape[1]) > 0:
                ik_comb = torch.cat([prev_tail, ik_cur], dim=1)
                del prev_tail
            else:
                ik_comb = ik_cur
            n_new_blk = int(ik_comb.shape[1]) // comp_ratio
            rem_tail = int(ik_comb.shape[1]) % comp_ratio
            if n_new_blk > 0:
                blk_means = ik_comb[:, : n_new_blk * comp_ratio].float().view(
                    bsz, n_new_blk, comp_ratio, self.cfg.indexer_head_dim
                ).mean(dim=2)
                new_blk_u8, new_blk_sc = self.deq.pack_qsa_idx_block4(blk_means)
                prev_blk_u8 = cache.pop("idx_k_blk_u8", None) if cache is not None else None
                if prev_blk_u8 is not None:
                    all_blk_u8 = torch.cat([prev_blk_u8, new_blk_u8], dim=1)
                    del prev_blk_u8
                else:
                    all_blk_u8 = new_blk_u8
                prev_blk_sc = cache.pop("idx_k_blk_sc", None) if cache is not None else None
                if new_blk_sc is not None:
                    if prev_blk_sc is not None:
                        all_blk_sc = torch.cat([prev_blk_sc, new_blk_sc], dim=1)
                        del prev_blk_sc
                    else:
                        all_blk_sc = new_blk_sc
                else:
                    all_blk_sc = None
            else:
                all_blk_u8 = cache.get("idx_k_blk_u8") if cache is not None else None
                all_blk_sc = cache.get("idx_k_blk_sc") if cache is not None else None
            new_tail = ik_comb[:, n_new_blk * comp_ratio :].detach() if rem_tail > 0 else ik_cur[:, :0, :].detach()
            if cache is not None:
                cache["t_len"] = t_len
                cache["idx_k_blk_u8"] = all_blk_u8.detach() if all_blk_u8 is not None else None
                cache["idx_k_blk_sc"] = all_blk_sc.detach() if all_blk_sc is not None else None
                cache["idx_k_tail"] = new_tail

            # Sequential per-tensor pop-and-cat frees each old KV tensor immediately (cuts 128K cat transient 72 -> 32 MiB)
            kq_cur, ksc_cur = self.deq.pack_nvfp4_kv(k)
            vq_cur, vsc_cur = self.deq.pack_nvfp4_kv(v)
            if cache is not None:
                for ck, cur_t in (("k_q", kq_cur), ("k_sc", ksc_cur), ("v_q", vq_cur), ("v_sc", vsc_cur)):
                    prev_t = cache.pop(ck, None)
                    if prev_t is not None:
                        merged = torch.cat([prev_t, cur_t], dim=2).detach()
                        del prev_t
                        cache[ck] = merged
                    else:
                        cache[ck] = cur_t.detach()
                kq_all, ksc_all, vq_all, vsc_all = cache["k_q"], cache["k_sc"], cache["v_q"], cache["v_sc"]
            else:
                kq_all, ksc_all, vq_all, vsc_all = kq_cur, ksc_cur, vq_cur, vsc_cur

            if t_len <= token_budget:
                q_pos = torch.arange(past_len, past_len + slen, device=self.device)[:, None]
                k_pos = torch.arange(0, t_len, device=self.device)[None, :]
                attn_mask = (k_pos <= q_pos)[None, None, :, :]
                k_all = self.deq.unpack_nvfp4_kv(kq_all, ksc_all, out_dtype=self.compute_dtype)
                v_all = self.deq.unpack_nvfp4_kv(vq_all, vsc_all, out_dtype=self.compute_dtype)
                k_rep = k_all.repeat_interleave(rep, dim=1)
                v_rep = v_all.repeat_interleave(rep, dim=1)
                attn_out = F.scaled_dot_product_attention(q, k_rep, v_rep, attn_mask=attn_mask, scale=hd ** -0.5)
            else:
                # Sparse QSA decode/prefill: unpack ONLY <= token_budget + 3 selected packed K/V tokens
                # (~4.01 MiB unpacked KV + ~32.05 MiB GQA expansion + ~8 MiB unpacked indexer blocks at 128K)
                block_topk = token_budget // comp_ratio
                k_ln_w = self.gpu_dense_small[f"{pfx}.indexer.k_layernorm.weight"]
                blk_k_all = (
                    self.deq.unpack_qsa_idx_block4(
                        all_blk_u8, all_blk_sc, self.cfg.indexer_head_dim, out_dtype=self.compute_dtype
                    )
                    if all_blk_u8 is not None
                    else None
                )
                attn_out = torch.empty((bsz, nq, slen, hd), dtype=self.compute_dtype, device=self.device)
                for bi in range(bsz):
                    for qi in range(slen):
                        vis_len = past_len + qi + 1
                        n_blk = vis_len // comp_ratio
                        if n_blk > block_topk and blk_k_all is not None:
                            # Chunk block scoring (4096 blocks) so FP32 RMS-norm/RoPE
                            # temporaries stay bounded at 128K instead of scaling
                            # with all 32,768 indexer blocks (~64 MiB unchunked).
                            sc_parts = []
                            for b0 in range(0, n_blk, 4096):
                                b1 = min(n_blk, b0 + 4096)
                                g_starts = torch.arange(
                                    b0 * comp_ratio, b1 * comp_ratio, comp_ratio,
                                    dtype=torch.float32, device=self.device,
                                )
                                blk_cos, blk_sin = self._compute_rope_cos_sin(g_starts, 1)
                                blk_k = qwen4_rms_norm(blk_k_all[bi, b0:b1], k_ln_w, eps=self.cfg.rms_norm_eps)
                                blk_k = qwen4_apply_rope(
                                    blk_k.unsqueeze(0).unsqueeze(0),
                                    blk_cos,
                                    blk_sin,
                                    unsqueeze_dim=1,
                                ).squeeze(0).squeeze(0)
                                sc_c = torch.matmul(iq[bi, qi].float(), blk_k.float().t()).t()
                                sc_parts.append(
                                    torch.relu(sc_c).sum(dim=-1) / math.sqrt(float(self.cfg.indexer_head_dim))
                                )
                                del blk_k, blk_cos, blk_sin, sc_c, g_starts
                            sc = torch.cat(sc_parts, dim=0) if len(sc_parts) > 1 else sc_parts[0]
                            top_b, _ = torch.sort(sc.topk(block_topk, dim=0).indices)
                            blk_offs = torch.arange(comp_ratio, device=self.device)
                            sel_idx = (top_b[:, None] * comp_ratio + blk_offs[None, :]).reshape(-1)
                            if n_blk * comp_ratio < vis_len:
                                tail_idx = torch.arange(n_blk * comp_ratio, vis_len, device=self.device)
                                sel_idx = torch.cat([sel_idx, tail_idx], dim=0)
                        else:
                            sel_idx = torch.arange(0, vis_len, device=self.device)

                        k_sel = self.deq.unpack_nvfp4_kv(
                            kq_all[bi : bi + 1, :, sel_idx, :],
                            ksc_all[bi : bi + 1, :, sel_idx, :],
                            out_dtype=self.compute_dtype,
                        )
                        v_sel = self.deq.unpack_nvfp4_kv(
                            vq_all[bi : bi + 1, :, sel_idx, :],
                            vsc_all[bi : bi + 1, :, sel_idx, :],
                            out_dtype=self.compute_dtype,
                        )
                        k_rep = k_sel.repeat_interleave(rep, dim=1)
                        v_rep = v_sel.repeat_interleave(rep, dim=1)
                        q_one = q[bi : bi + 1, :, qi : qi + 1, :]
                        attn_out[bi : bi + 1, :, qi : qi + 1, :] = F.scaled_dot_product_attention(
                            q_one, k_rep, v_rep, attn_mask=None, scale=hd ** -0.5
                        )
                if blk_cos_all is not None:
                    del blk_cos_all, blk_sin_all
        else:
            # Exact uncompressed BF16/compute_dtype reference KV + indexer cache (23,040 B/tok in BF16 at 35B)
            if cache is not None:
                prev_ik = cache.pop("idx_k", None)
                if prev_ik is not None:
                    all_ik = torch.cat([prev_ik, ik_cur], dim=1).detach()
                    del prev_ik
                else:
                    all_ik = ik_cur.detach()
                cache["idx_k"] = all_ik
            else:
                all_ik = ik_cur

            t_len = int(all_ik.shape[1])
            past_len = t_len - slen

            if cache is not None:
                for ck, cur_t in (("k", k), ("v", v)):
                    prev_t = cache.pop(ck, None)
                    if prev_t is not None:
                        merged = torch.cat([prev_t, cur_t], dim=2).detach()
                        del prev_t
                        cache[ck] = merged
                    else:
                        cache[ck] = cur_t.detach()
                k_all, v_all = cache["k"], cache["v"]
            else:
                k_all, v_all = k, v

            q_pos = torch.arange(past_len, past_len + slen, device=self.device)[:, None]
            k_pos = torch.arange(0, t_len, device=self.device)[None, :]
            causal_ok = k_pos <= q_pos  # [S, T]
            if t_len > token_budget:
                block_topk = token_budget // comp_ratio
                sel_mask = torch.zeros((bsz, 1, slen, t_len), dtype=torch.bool, device=self.device)
                k_ln_w = self.gpu_dense_small[f"{pfx}.indexer.k_layernorm.weight"]
                for bi in range(bsz):
                    for qi in range(slen):
                        vis_len = past_len + qi + 1
                        n_blk = vis_len // comp_ratio
                        if n_blk > 0:
                            # Chunked block scoring, as in the packed path above:
                            # FP32 temporaries stay bounded at long context.
                            sc_parts = []
                            for b0 in range(0, n_blk, 4096):
                                b1 = min(n_blk, b0 + 4096)
                                g_starts = torch.arange(
                                    b0 * comp_ratio, b1 * comp_ratio, comp_ratio,
                                    dtype=torch.float32, device=self.device,
                                )
                                blk_cos, blk_sin = self._compute_rope_cos_sin(g_starts, 1)
                                blk_k = all_ik[bi, b0 * comp_ratio : b1 * comp_ratio].view(b1 - b0, comp_ratio, self.cfg.indexer_head_dim).float().mean(dim=1).to(self.compute_dtype)
                                blk_k = qwen4_rms_norm(blk_k, k_ln_w, eps=self.cfg.rms_norm_eps)
                                blk_k = qwen4_apply_rope(
                                    blk_k.unsqueeze(0).unsqueeze(0),
                                    blk_cos,
                                    blk_sin,
                                    unsqueeze_dim=1,
                                ).squeeze(0).squeeze(0)
                                sc_c = torch.matmul(iq[bi, qi].float(), blk_k.float().t()).t()
                                sc_parts.append(
                                    torch.relu(sc_c).sum(dim=-1) / math.sqrt(float(self.cfg.indexer_head_dim))
                                )
                                del blk_k, blk_cos, blk_sin, sc_c, g_starts
                            sc = torch.cat(sc_parts, dim=0) if len(sc_parts) > 1 else sc_parts[0]
                            top_b = sc.topk(min(block_topk, n_blk), dim=0).indices
                            for tb in top_b.tolist():
                                sel_mask[bi, 0, qi, tb * comp_ratio : (tb + 1) * comp_ratio] = True
                        if n_blk * comp_ratio < vis_len:
                            sel_mask[bi, 0, qi, n_blk * comp_ratio : vis_len] = True
                attn_mask = causal_ok[None, None, :, :] & sel_mask
            else:
                attn_mask = causal_ok[None, None, :, :]

            k_rep = k_all.repeat_interleave(rep, dim=1)
            v_rep = v_all.repeat_interleave(rep, dim=1)
            attn_out = F.scaled_dot_product_attention(q, k_rep, v_rep, attn_mask=attn_mask, scale=hd ** -0.5)

        attn_out = attn_out.transpose(1, 2).contiguous().reshape(bsz, slen, nq * hd)
        attn_out = attn_out * torch.sigmoid(gate)
        return self._linear_packed(attn_out, f"{pfx}.o_proj.weight")

    def kv_cache_bytes(self) -> dict[str, Any]:
        """Exact live byte accounting of QSA main KV + indexer key caches across all QSA layers."""
        main_kv_b = 0
        idx_k_b = 0
        qsa_layers = 0
        for l_idx, c in enumerate(self.caches):
            if ((l_idx + 1) % self.cfg.full_attention_interval) != 0:
                continue
            qsa_layers += 1
            for kname in ("k", "v", "k_q", "k_sc", "v_q", "v_sc"):
                t = c.get(kname)
                if t is not None:
                    main_kv_b += int(t.numel()) * int(t.element_size())
            for iname in ("idx_k", "idx_k_blk_u8", "idx_k_blk_sc", "idx_k_tail"):
                t = c.get(iname)
                if t is not None:
                    idx_k_b += int(t.numel()) * int(t.element_size())
        return {
            "kv_cache_mode": self.kv_cache_mode,
            "qsa_layers": qsa_layers,
            "past_len": int(self.past_len),
            "main_kv_bytes": main_kv_b,
            "idx_k_bytes": idx_k_b,
            "total_kv_bytes": main_kv_b + idx_k_b,
        }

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

            # Position-only RoPE for current [start_pos, start_pos + slen) tokens (eliminates O(T) full-seq RoPE rebuild)
            start_pos = self.past_len if use_cache else 0
            cur_pos = torch.arange(start_pos, start_pos + slen, dtype=torch.float32, device=self.device)
            cur_cos, cur_sin = self._compute_rope_cos_sin(cur_pos, bsz)

            for l_idx in range(self.cfg.num_layers):
                lpfx = f"model.language_model.layers.{l_idx}"
                if l_idx == self.cfg.ple_layer_idx:
                    hidden_states = self._run_ple_layer(hidden_states, input_ids, use_cache=use_cache)
                block_in, hyper_in, inj_w = self._run_gated_residual(
                    hidden_states, f"{lpfx}.attn_hyper_connection", use_combine=True
                )
                is_qsa = ((l_idx + 1) % self.cfg.full_attention_interval) == 0
                if is_qsa:
                    attn_out = self._run_qsa_layer(block_in, l_idx, cur_cos, cur_sin, use_cache=use_cache)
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


def run_packed_q5_kv_budget_and_parity_selftest() -> dict[str, Any]:
    """Deterministic CPU selftest for packed_q5 KV memory budgets (32K/64K/128K <= 7.80 GiB) & BF16 decode parity."""
    import tempfile
    import torch
    import torch.nn.functional as F
    from .siliqwen4_codecs import SiliQwen4Error, classify_qwen4_tensor, pack_tensor_torch, write_slqw4_archive
    from .siliqwen4_runtime import build_qwen4_text_model, init_qwen4_model_deterministic

    torch.manual_seed(20261205)
    deq = FastCodecDequant("cpu", torch.float32)

    # 1. Real 35B Qwen4 QSA geometry (10 QSA layers, nkv=2, hd=256, idx_hd=128):
    # Measure exact packed uint8 tensor byte counts for 1 QSA layer at 32K/64K/128K + verify 10-layer scaling
    n_qsa_layers = 10
    nkv_35b, hd_35b, idx_hd_35b = 2, 256, 128
    gpu_weights_35b = 7_379_149_592  # Exact shipped siliqwen4_b2.slqw GPU payload (6.8724 GiB, 184/256 VRAM experts)
    lora_sidecar_bytes_35b = 11_173_776  # Exact shipped lora_k1_recovery.safetensors (10.66 MiB)
    per_expert_params_35b = QWEN4_GROUP_PARAMS["moe_routed_experts"] // 256  # 125,829,120 across 40 layers
    per_expert_bytes_35b = quant_bytes_exact(per_expert_params_35b, CODEC_RATES_BPW[CODEC_D4_SHIFT256_H64])  # 33,423,360 B (31.875 MiB)
    runtime_scratch_and_rec = CONSTANT_RECURRENT_BYTES + STATIC_SCRATCH_BYTES  # 62.02 MiB recurrent + 48.00 MiB static scratch = 110.02 MiB (115,359,744 B)
    ctx_budgets: dict[str, Any] = {}

    # Pack 1 real-geometry chunk (4,096 tokens) and 1 rolling tail (3 tokens) to measure exact uint8 tensor bytes
    k_sample = torch.randn((1, nkv_35b, 4096, hd_35b), dtype=torch.float32)
    v_sample = torch.randn((1, nkv_35b, 4096, hd_35b), dtype=torch.float32)
    ik_blk_sample = torch.randn((1, 1024, idx_hd_35b), dtype=torch.float32)
    kq, ksc = deq.pack_nvfp4_kv(k_sample)
    vq, vsc = deq.pack_nvfp4_kv(v_sample)
    ik_u8, ik_sc = deq.pack_qsa_idx_block4(ik_blk_sample)
    require(ik_sc is None, "Q5_IDX_EXPECTED_D4", "idx_hd=128 must use D4_SHIFT256+H64 with None scale tensor")

    # Verify numerical round-trip quality of packed NVFP4 KV & packed Q5-D4 indexer on real 35B dims
    k_rec = deq.unpack_nvfp4_kv(kq, ksc, out_dtype=torch.float32)
    v_rec = deq.unpack_nvfp4_kv(vq, vsc, out_dtype=torch.float32)
    ik_rec = deq.unpack_qsa_idx_block4(ik_u8, ik_sc, idx_hd_35b, out_dtype=torch.float32)
    k_cos = float(F.cosine_similarity(k_sample.reshape(-1), k_rec.reshape(-1), dim=0).item())
    v_cos = float(F.cosine_similarity(v_sample.reshape(-1), v_rec.reshape(-1), dim=0).item())
    ik_cos = float(F.cosine_similarity(ik_blk_sample.reshape(-1), ik_rec.reshape(-1), dim=0).item())
    k_sqnr_db = float(10.0 * math.log10(float((k_sample ** 2).sum().item()) / max(float(((k_sample - k_rec) ** 2).sum().item()), 1e-12)))
    v_sqnr_db = float(10.0 * math.log10(float((v_sample ** 2).sum().item()) / max(float(((v_sample - v_rec) ** 2).sum().item()), 1e-12)))
    ik_sqnr_db = float(10.0 * math.log10(float((ik_blk_sample ** 2).sum().item()) / max(float(((ik_blk_sample - ik_rec) ** 2).sum().item()), 1e-12)))

    bytes_per_layer_4k = (
        int(kq.numel()) * int(kq.element_size())
        + int(ksc.numel()) * int(ksc.element_size())
        + int(vq.numel()) * int(vq.element_size())
        + int(vsc.numel()) * int(vsc.element_size())
        + int(ik_u8.numel()) * int(ik_u8.element_size())
    )
    bpt_packed_q5_10l = (bytes_per_layer_4k * n_qsa_layers) // 4096
    require(bpt_packed_q5_10l == 5845, "PACKED_Q5_BPT_EXACT", f"expected 5845 B/tok, got {bpt_packed_q5_10l}")
    tail_bytes_10l = n_qsa_layers * 3 * idx_hd_35b * 2  # 7,680 B rolling BF16 tail
    bf16_bpt_10l = n_qsa_layers * (2 * nkv_35b * hd_35b * 2 + idx_hd_35b * 2)  # 23,040 B/tok

    for tag, ctx_toks in (("32k", 32768), ("64k", 65536), ("128k", 131072)):
        kv_b = ctx_toks * bpt_packed_q5_10l + tail_bytes_10l
        total_alloc_b = gpu_weights_35b + kv_b + runtime_scratch_and_rec
        total_vram_with_ctx_b = total_alloc_b + CUDA_CTX_OVERHEAD_BYTES
        total_with_lora_and_ctx_b = total_vram_with_ctx_b + lora_sidecar_bytes_35b
        ctx_budgets[tag] = {
            "ctx_tokens": ctx_toks,
            "packed_q5_kv_bytes": kv_b,
            "packed_q5_kv_mib": round(kv_b / float(MIB), 2),
            "bf16_kv_bytes": ctx_toks * bf16_bpt_10l,
            "total_alloc_gib": round(total_alloc_b / float(GIB), 4),
            "total_with_cuda_ctx_gib": round(total_vram_with_ctx_b / float(GIB), 4),
            "total_with_lora_and_cuda_ctx_gib": round(total_with_lora_and_ctx_b / float(GIB), 4),
            "free_vs_8gib_nominal_mib": round((8 * GIB - total_vram_with_ctx_b) / float(MIB), 2),
            "fits_7p8gib_alloc": total_alloc_b <= int(7.80 * GIB),
            "fits_8gib_vram": total_vram_with_ctx_b <= 8 * GIB,
        }

    # Hardware-headroom --vram-experts profiles (nominal 8.00 GiB headless vs tested RTX 3080 Laptop 7.7087 GiB usable / 7.5418 GiB free)
    laptop_cap_bytes = int(7.50 * GIB)
    vram_experts_profiles: dict[str, Any] = {}
    for v_exp in (184, 168, 160):
        w_b = gpu_weights_35b - (184 - v_exp) * per_expert_bytes_35b
        prof: dict[str, Any] = {
            "vram_experts": v_exp,
            "cpu_experts": 256 - v_exp,
            "gpu_weights_bytes": w_b,
            "gpu_weights_gib": round(w_b / float(GIB), 4),
            "delta_vs_184_mib": round(((w_b - gpu_weights_35b) / float(MIB)), 2),
        }
        for tag, ctx_toks in (("32k", 32768), ("64k", 65536), ("128k", 131072)):
            kv_b = ctx_toks * bpt_packed_q5_10l + tail_bytes_10l
            alloc_b = w_b + kv_b + runtime_scratch_and_rec
            tot_b = alloc_b + CUDA_CTX_OVERHEAD_BYTES
            tot_lora_b = tot_b + lora_sidecar_bytes_35b
            prof[tag] = {
                "total_alloc_gib": round(alloc_b / float(GIB), 4),
                "total_with_cuda_ctx_gib": round(tot_b / float(GIB), 4),
                "total_with_lora_and_cuda_ctx_gib": round(tot_lora_b / float(GIB), 4),
                "fits_8gib_nominal": tot_b <= 8 * GIB,
                "fits_7p5gib_laptop": tot_b <= laptop_cap_bytes,
                "fits_7p5gib_laptop_with_lora": tot_lora_b <= laptop_cap_bytes,
            }
        vram_experts_profiles[str(v_exp)] = prof

    # 2. End-to-end mock SiliQwen4PackedEngine parity (packed_q5 vs bf16) exercising BOTH dense & sparse QSA (>budget)
    arch = Qwen4ArchConfig(
        num_layers=4, full_attention_interval=4, hidden_size=64, vocab_size=128,
        bos_token_id=1, eos_token_id=2, num_experts=8, top_k=2,
        moe_intermediate_size=32, shared_expert_intermediate_size=32,
        hc_count=4, hc_lowrank=16, linear_num_key_heads=2, linear_key_head_dim=16,
        linear_num_value_heads=4, linear_value_head_dim=16, linear_conv_kernel_dim=4,
        num_attention_heads=4, num_key_value_heads=2, head_dim=32,
        indexer_n_heads=2, indexer_kv_heads=1, indexer_head_dim=64,
        ple_layer_idx=1, ple_num_heads=4, ple_head_dim=16,
        ple_vocab_per_head=64, ple_shards=2, ple_conv_kernel_size=4,
    )
    ref_m = build_qwen4_text_model(arch, dtype=torch.float32)
    init_qwen4_model_deterministic(ref_m, seed=20261205)
    sd_raw = ref_m.state_dict()
    tensors_with_bytes = []
    for kname, v in sorted(sd_raw.items()):
        grp = classify_qwen4_tensor(kname)
        cid = CODEC_INT64_RAW if v.dtype == torch.int64 else CODEC_FP32_RAW
        res = RESIDENCY_CPU_PINNED if grp in ("embed_tokens", "ple_ngram_table") else RESIDENCY_GPU
        rb, _, sq, rt = pack_tensor_torch(v, cid, return_dq=False)
        tensors_with_bytes.append((
            {"name": kname, "group": grp, "codec_id": cid, "residency": res, "shape": list(v.shape), "sqnr_db": sq, "quant_rt_err": rt},
            rb,
        ))

    with tempfile.TemporaryDirectory() as td:
        arc = Path(td) / "kv_parity.slqw"
        write_slqw4_archive(
            arc, sku="B2", flags=0, arch=arch.to_int_dict(),
            routed_vram_experts=6, routed_cpu_experts=2,
            tensors_with_bytes=tensors_with_bytes,
        )
        # 2a. Dense prefill+decode parity (qsa_token_budget=2048): NVFP4 KV vs exact FP32/BF16 ref
        eng_bf16_d = SiliQwen4PackedEngine(arc, device="cpu", compute_dtype=torch.float32, kv_cache_mode="bf16", qsa_token_budget=2048)
        eng_q5_d = SiliQwen4PackedEngine(arc, device="cpu", compute_dtype=torch.float32, kv_cache_mode="packed_q5", qsa_token_budget=2048)
        try:
            prompt_d = torch.tensor([[5, 19, 2, 42, 77, 13, 88, 7]], dtype=torch.int64)
            ld_b = eng_bf16_d.forward_logits(prompt_d, use_cache=True)
            ld_q = eng_q5_d.forward_logits(prompt_d, use_cache=True)
            dense_prefill_cos = float(F.cosine_similarity(ld_b.reshape(-1), ld_q.reshape(-1), dim=0).item())
            dense_prefill_diff = float((ld_b - ld_q).abs().max().item())
            dense_dec_cos = []
            dense_dec_diff = []
            for nt in (11, 29, 43, 61):
                tok = torch.tensor([[nt]], dtype=torch.int64)
                lb = eng_bf16_d.forward_logits(tok, use_cache=True)
                lq = eng_q5_d.forward_logits(tok, use_cache=True)
                dense_dec_cos.append(float(F.cosine_similarity(lb.reshape(-1), lq.reshape(-1), dim=0).item()))
                dense_dec_diff.append(float((lb - lq).abs().max().item()))
        finally:
            eng_bf16_d.close()
            eng_q5_d.close()

        # 2b. Sparse QSA prefill+decode parity (qsa_token_budget=16 with 20-tok prefill + 4 decode steps):
        # directly exercises Block-4 D4_SHIFT256+H64 indexer unpack + top-k block selection + sparse packed KV gather!
        eng_bf16 = SiliQwen4PackedEngine(arc, device="cpu", compute_dtype=torch.float32, kv_cache_mode="bf16", qsa_token_budget=16)
        eng_q5 = SiliQwen4PackedEngine(arc, device="cpu", compute_dtype=torch.float32, kv_cache_mode="packed_q5", qsa_token_budget=16)
        neg_controls = {
            "embed_oob_rejected": False,
            "ue8m0_ff_rejected": False,
            "nvfp4_e5m3_ff_rejected": False,
            "lora_bad_shape_rejected": False,
            "lora_nan_rejected": False,
            "bad_kv_cache_mode_rejected": False,
            "bad_qsa_token_budget_rejected": False,
            "ple_row_oob_rejected": False,
            "ple_mmap_oob_rejected": False,
        }
        boundary_checks = {
            "tail_boundaries_1_3_4_5_ok": False,
            "use_cache_false_ok": False,
            "default_budget_2048_2051_2052_ok": False,
        }
        try:
            prompt = torch.tensor([[5, 19, 2, 42, 77, 13, 88, 7, 15, 23, 31, 39, 47, 55, 63, 71, 79, 87, 95, 103]], dtype=torch.int64)
            l_bf16 = eng_bf16.forward_logits(prompt, use_cache=True)
            l_q5 = eng_q5.forward_logits(prompt, use_cache=True)
            prefill_cos = float(F.cosine_similarity(l_bf16.reshape(-1), l_q5.reshape(-1), dim=0).item())
            prefill_max_diff = float((l_bf16 - l_q5).abs().max().item())

            dec_cos_list = []
            dec_diff_list = []
            for nt in (11, 29, 43, 61):
                tok = torch.tensor([[nt]], dtype=torch.int64)
                lb = eng_bf16.forward_logits(tok, use_cache=True)
                lq = eng_q5.forward_logits(tok, use_cache=True)
                dec_cos_list.append(float(F.cosine_similarity(lb.reshape(-1), lq.reshape(-1), dim=0).item()))
                dec_diff_list.append(float((lb - lq).abs().max().item()))

            kv_bf16_info = eng_bf16.kv_cache_bytes()
            kv_q5_info = eng_q5.kv_cache_bytes()

            # Negative control 1: OOB embed token ID must fail closed
            try:
                eng_q5._lookup_embed_mmap(torch.tensor([[999]], dtype=torch.int64))
            except SiliQwen4Error as exc:
                neg_controls["embed_oob_rejected"] = exc.code == "EMBED_TOKEN_OOB"

            # Negative control 2: UE8M0 0xFF scale byte must fail closed
            try:
                bad_mxfp8 = torch.zeros((33,), dtype=torch.uint8)
                bad_mxfp8[0] = 255
                eng_q5.deq.dequant_u8(bad_mxfp8, CODEC_MXFP8_G32, (32,))
            except SiliQwen4Error as exc:
                neg_controls["ue8m0_ff_rejected"] = exc.code == "MXFP8_UE8M0_NAN_SCALE"

            # Negative control 3: Unsigned E5M3 0xFF scale byte in NVFP4 KV must fail closed
            try:
                bad_kv_q = torch.zeros((1, 2, 1, 16), dtype=torch.uint8)
                bad_kv_sc = torch.full((1, 2, 1, 2), 255, dtype=torch.uint8)
                eng_q5.deq.unpack_nvfp4_kv(bad_kv_q, bad_kv_sc)
            except SiliQwen4Error as exc:
                neg_controls["nvfp4_e5m3_ff_rejected"] = exc.code == "NVFP4_E5M3_NAN_SCALE"

            # Negative control 4 & 5: malformed & non-finite LoRA sidecars must fail closed
            from safetensors.torch import save_file

            bad_lora_shape = Path(td) / "bad_shape.safetensors"
            save_file(
                {
                    "lm_head.weight.lora_A": torch.zeros((4, 17), dtype=torch.float32),
                    "lm_head.weight.lora_B": torch.zeros((128, 4), dtype=torch.float32),
                },
                str(bad_lora_shape),
            )
            try:
                eng_q5._load_lora_sidecar(bad_lora_shape)
            except SiliQwen4Error as exc:
                neg_controls["lora_bad_shape_rejected"] = exc.code == "LORA_BAD_SHAPE"

            bad_lora_nan = Path(td) / "bad_nan.safetensors"
            a_nan = torch.zeros((4, 64), dtype=torch.float32)
            a_nan[0, 0] = float("nan")
            save_file(
                {
                    "lm_head.weight.lora_A": a_nan,
                    "lm_head.weight.lora_B": torch.zeros((128, 4), dtype=torch.float32),
                },
                str(bad_lora_nan),
            )
            try:
                eng_q5._load_lora_sidecar(bad_lora_nan)
            except SiliQwen4Error as exc:
                neg_controls["lora_nan_rejected"] = exc.code == "LORA_NONFINITE"

            # Negative control 6 & 7: invalid kv_cache_mode & qsa_token_budget must fail closed
            try:
                SiliQwen4PackedEngine(arc, device="cpu", compute_dtype=torch.float32, kv_cache_mode="invalid_mode")
            except SiliQwen4Error as exc:
                neg_controls["bad_kv_cache_mode_rejected"] = exc.code == "BAD_KV_CACHE_MODE"

            try:
                SiliQwen4PackedEngine(arc, device="cpu", compute_dtype=torch.float32, qsa_token_budget=6)
            except SiliQwen4Error as exc:
                neg_controls["bad_qsa_token_budget_rejected"] = exc.code == "BAD_QSA_TOKEN_BUDGET"

            # Negative control 8 & 9: _lookup_ple_mmap row-OOB and mmap-OOB guards must fail closed
            orig_ple_rows = eng_q5.ple_total_rows
            try:
                eng_q5.ple_total_rows = 0
                eng_q5._lookup_ple_mmap(torch.tensor([[5]], dtype=torch.int64), use_cache=False)
            except SiliQwen4Error as exc:
                neg_controls["ple_row_oob_rejected"] = exc.code == "PLE_ROW_OOB"
            finally:
                eng_q5.ple_total_rows = orig_ple_rows

            orig_ple_meta = list(eng_q5.ple_shards_meta)
            try:
                mm_len = len(eng_q5._mm)
                eng_q5.ple_shards_meta = [(r0, r1, mm_len + 64, cols, cid) for (r0, r1, _off, cols, cid) in orig_ple_meta]
                eng_q5._lookup_ple_mmap(torch.tensor([[5]], dtype=torch.int64), use_cache=False)
            except SiliQwen4Error as exc:
                neg_controls["ple_mmap_oob_rejected"] = exc.code == "PLE_MMAP_OOB"
            finally:
                eng_q5.ple_shards_meta = orig_ple_meta
        finally:
            eng_bf16.close()
            eng_q5.close()

        # 2c. Boundary checks: T=1/3/4/5 rolling tail transitions, use_cache=False, and default budget T=2048/2051/2052
        eng_bf16_b = SiliQwen4PackedEngine(arc, device="cpu", compute_dtype=torch.float32, kv_cache_mode="bf16", qsa_token_budget=2048)
        eng_q5_b = SiliQwen4PackedEngine(arc, device="cpu", compute_dtype=torch.float32, kv_cache_mode="packed_q5", qsa_token_budget=2048)
        try:
            # use_cache=False parity + zero cache mutation
            p_nc = torch.tensor([[5, 19, 42, 77, 13]], dtype=torch.int64)
            l_nc_b = eng_bf16_b.forward_logits(p_nc, use_cache=False)
            l_nc_q = eng_q5_b.forward_logits(p_nc, use_cache=False)
            nc_cos = float(F.cosine_similarity(l_nc_b.reshape(-1), l_nc_q.reshape(-1), dim=0).item())
            boundary_checks["use_cache_false_ok"] = (
                nc_cos > 0.995
                and eng_q5_b.past_len == 0
                and eng_q5_b.kv_cache_bytes()["total_kv_bytes"] == 0
            )

            # T=1, 3, 4, 5 rolling tail & Block-4 flush boundary transitions
            qsa_l = arch.full_attention_interval - 1
            tail_ok = True
            for step_toks, exp_t, exp_blk, exp_tail in (
                ([5], 1, 0, 1),
                ([19, 42], 3, 0, 3),
                ([77], 4, 1, 0),
                ([13], 5, 1, 1),
            ):
                t_in = torch.tensor([step_toks], dtype=torch.int64)
                lb_s = eng_bf16_b.forward_logits(t_in, use_cache=True)
                lq_s = eng_q5_b.forward_logits(t_in, use_cache=True)
                sc_cos = float(F.cosine_similarity(lb_s.reshape(-1), lq_s.reshape(-1), dim=0).item())
                qc = eng_q5_b.caches[qsa_l]
                got_blk = 0 if qc.get("idx_k_blk_u8") is None else int(qc["idx_k_blk_u8"].shape[1])
                got_tail = int(qc["idx_k_tail"].shape[1])
                if not (sc_cos > 0.995 and qc["t_len"] == exp_t and got_blk == exp_blk and got_tail == exp_tail):
                    tail_ok = False
            boundary_checks["tail_boundaries_1_3_4_5_ok"] = tail_ok

            # Default qsa_token_budget=2048 crossing: T=2048 (dense) -> T=2051 (sparse n_blk==512) -> T=2052 (sparse n_blk==513 top-k)
            eng_q5_b.reset_state()
            # Pre-seed 2047 packed tokens in the single QSA layer to test exact 2048/2051/2052 transitions in <0.1s CPU
            qsa_c = eng_q5_b.caches[qsa_l]
            k_seed = torch.randn((1, arch.num_key_value_heads, 2047, arch.head_dim), dtype=torch.float32)
            v_seed = torch.randn((1, arch.num_key_value_heads, 2047, arch.head_dim), dtype=torch.float32)
            kq_s, ksc_s = eng_q5_b.deq.pack_nvfp4_kv(k_seed)
            vq_s, vsc_s = eng_q5_b.deq.pack_nvfp4_kv(v_seed)
            ik_seed_blk = torch.randn((1, 511, arch.indexer_head_dim), dtype=torch.float32)
            ik_u8_s, ik_sc_s = eng_q5_b.deq.pack_qsa_idx_block4(ik_seed_blk)
            qsa_c["t_len"] = 2047
            qsa_c["k_q"], qsa_c["k_sc"], qsa_c["v_q"], qsa_c["v_sc"] = kq_s, ksc_s, vq_s, vsc_s
            qsa_c["idx_k_blk_u8"], qsa_c["idx_k_blk_sc"] = ik_u8_s, ik_sc_s
            qsa_c["idx_k_tail"] = torch.randn((1, 3, arch.indexer_head_dim), dtype=torch.float32)
            eng_q5_b.past_len = 2047

            b2048_ok = True
            for step_toks, exp_t, exp_blk, exp_tail in (
                ([9], 2048, 512, 0),
                ([17, 25, 33], 2051, 512, 3),
                ([41], 2052, 513, 0),
            ):
                out_l = eng_q5_b.forward_logits(torch.tensor([step_toks], dtype=torch.int64), use_cache=True)
                got_blk = int(qsa_c["idx_k_blk_u8"].shape[1])
                got_tail = int(qsa_c["idx_k_tail"].shape[1])
                if not (
                    bool(torch.isfinite(out_l).all().item())
                    and qsa_c["t_len"] == exp_t
                    and got_blk == exp_blk
                    and got_tail == exp_tail
                ):
                    b2048_ok = False
            boundary_checks["default_budget_2048_2051_2052_ok"] = b2048_ok
        finally:
            eng_bf16_b.close()
            eng_q5_b.close()

    all_budgets_fit = all(v["fits_7p8gib_alloc"] and v["fits_8gib_vram"] for v in ctx_budgets.values())
    all_laptop_profiles_fit = all(
        vram_experts_profiles[ve][ctx]["fits_7p5gib_laptop_with_lora"]
        for ve in ("168", "160")
        for ctx in ("32k", "64k", "128k")
    )
    all_negs_pass = all(neg_controls.values())
    all_boundaries_pass = all(boundary_checks.values())
    min_dense_dec_cos = min(dense_dec_cos)
    max_dense_dec_diff = max(dense_dec_diff)
    min_dec_cos = min(dec_cos_list)
    max_dec_diff = max(dec_diff_list)
    # Note: eng_bf16 ran in FP32 (4 B/elem) so ratio vs packed_q5 is ~10x in FP32 (~3.94x in BF16)
    kv_compression_ok = kv_q5_info["total_kv_bytes"] < kv_bf16_info["total_kv_bytes"] // 4
    passed = (
        all_budgets_fit
        and all_laptop_profiles_fit
        and all_negs_pass
        and all_boundaries_pass
        and kv_compression_ok
        and (k_cos > 0.990)
        and (v_cos > 0.990)
        and (k_sqnr_db >= 20.0)
        and (v_sqnr_db >= 20.0)
        and (ik_cos > 0.94)
        and (ik_sqnr_db >= 9.5)
        and (dense_prefill_cos > 0.995)
        and (min_dense_dec_cos > 0.995)
        and (prefill_cos > 0.995)
        and (min_dec_cos > 0.980)
    )
    return {
        "schema": "siliqwen4_packed_q5_kv_selftest.v1",
        "packed_q5_bytes_per_tok_35b": bpt_packed_q5_10l,
        "bf16_bytes_per_tok_35b": bf16_bpt_10l,
        "rolling_tail_bytes_35b": tail_bytes_10l,
        "constant_recurrent_bytes": CONSTANT_RECURRENT_BYTES,
        "static_scratch_bytes": STATIC_SCRATCH_BYTES,
        "recurrent_plus_scratch_bytes": runtime_scratch_and_rec,
        "recurrent_plus_scratch_mib": round(runtime_scratch_and_rec / float(MIB), 2),
        "cuda_ctx_overhead_mib": round(CUDA_CTX_OVERHEAD_BYTES / float(MIB), 2),
        "per_expert_bytes_35b": per_expert_bytes_35b,
        "lora_sidecar_bytes_35b": lora_sidecar_bytes_35b,
        "k_nvfp4_cos": round(k_cos, 6),
        "v_nvfp4_cos": round(v_cos, 6),
        "k_nvfp4_sqnr_db": round(k_sqnr_db, 3),
        "v_nvfp4_sqnr_db": round(v_sqnr_db, 3),
        "idx_q5_d4_cos": round(ik_cos, 6),
        "idx_q5_d4_sqnr_db": round(ik_sqnr_db, 3),
        "ctx_budgets_35b": ctx_budgets,
        "vram_experts_profiles_35b": vram_experts_profiles,
        "mock_dense_prefill_cos": round(dense_prefill_cos, 6),
        "mock_dense_prefill_max_diff": round(dense_prefill_diff, 6),
        "mock_dense_min_decode_cos": round(min_dense_dec_cos, 6),
        "mock_dense_max_decode_diff": round(max_dense_dec_diff, 6),
        "mock_sparse_prefill_cos": round(prefill_cos, 6),
        "mock_sparse_prefill_max_diff": round(prefill_max_diff, 6),
        "mock_sparse_min_decode_cos": round(min_dec_cos, 6),
        "mock_sparse_max_decode_diff": round(max_dec_diff, 6),
        "mock_kv_bytes_bf16_fp32ref": kv_bf16_info["total_kv_bytes"],
        "mock_kv_bytes_packed_q5": kv_q5_info["total_kv_bytes"],
        "boundary_checks": boundary_checks,
        "negative_controls": neg_controls,
        "passed": passed,
    }


def _cli_main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="SiliQwen-4 True 8 GiB Packed Engine")
    ap.add_argument("--parity-selftest", action="store_true", help="Verify exact float parity vs transformers Qwen4ExpForCausalLM")
    ap.add_argument("--kv-selftest", action="store_true", help="Verify packed_q5 KV 32K/64K/128K 8 GiB budgets, BF16 parity, & negative controls")
    ap.add_argument("--archive", type=Path, help="Path to .slqw v4 archive")
    ap.add_argument("--verdict", type=Path, default=None)
    ap.add_argument("--lora", type=Path, default=None)
    ap.add_argument("--device", type=str, default="cuda:0")
    ap.add_argument("--vram-experts", type=int, default=None)
    ap.add_argument("--kv-cache-mode", type=str, choices=("packed_q5", "bf16"), default="packed_q5")
    ap.add_argument("--prompt-ids", type=str, default="1,2,3")
    ap.add_argument("--max-new-tokens", type=int, default=32)
    args = ap.parse_args(argv)

    if args.parity_selftest:
        res = run_parity_selftest_against_transformers()
        sys.stdout.write(canonical_json_bytes(res).decode("utf-8") + "\n")
        return 0 if res["passed"] else 1

    if args.kv_selftest:
        res = run_packed_q5_kv_budget_and_parity_selftest()
        sys.stdout.write(canonical_json_bytes(res).decode("utf-8") + "\n")
        return 0 if res["passed"] else 1

    if args.archive is not None:
        eng = SiliQwen4PackedEngine(
            args.archive, verdict_path=args.verdict, lora_path=args.lora,
            device=args.device, vram_experts_override=args.vram_experts,
            kv_cache_mode=args.kv_cache_mode,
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
