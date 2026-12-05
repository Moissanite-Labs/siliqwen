#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""SiliQwen-4 BANKAI (.slqw v4) Gauge-Respecting Quantizer, Cloud Packer, & Self-Test CLI.

Pure-stdlib at import time (zero top-level torch/numpy/transformers imports).
Primary Flagship SKU: B2 Pro (2.125 bpw D4/4D4+H64, 184/256 hot GPU + 72 pinned RAM, 6.8623 GiB GPU).
Also cleanly supports B1 Pure (1.5625 bpw 100%-GPU) and B2-Max (4.125 bpw E8+H64 hybrid),
plus modular hooks for SiliLoop (--enable-sililoop) and Token-Major/Zipf/GL(d)-whitened PLE tables.
"""
from __future__ import annotations

import argparse
import dataclasses
from fractions import Fraction
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import random
import struct
import sys
import tempfile
from typing import Any, Mapping, Sequence
import zlib

if __name__ == "__main__" and not __package__:
    _repo_root = str(Path(__file__).resolve().parent.parent)
    if _repo_root not in sys.path:
        sys.path.insert(0, _repo_root)
    __package__ = "siliqwen"

from .siliqwen4_codecs import (
    CODEC_D4_4D4_H64,
    CODEC_D4_4D4STAR_H64,
    CODEC_D4_SHIFT256_H64,
    CODEC_E8_H64,
    CODEC_E8_PLE_OFFLINE,
    CODEC_FP32_RAW,
    CODEC_ID_TO_NAME,
    CODEC_INT64_RAW,
    CODEC_MXFP8_G32,
    CODEC_NAME_TO_ID,
    CODEC_RATES_BPW,
    ENERGY_DISCLAIMER,
    ENERGY_POWER_STATUS_UNCONTROLLED,
    FLAG_DETREDUCE_FIX_A,
    FLAG_KN_APPLIED,
    FLAG_PLE_CENTROID_RESIDUAL,
    FLAG_PLE_GL_WHITENED,
    FLAG_PLE_H128_FOLDED,
    FLAG_PLE_MXFP8_PROJ,
    FLAG_PLE_TOKEN_MAJOR_ZIPF,
    FLAG_QSA_Q5_BLOCK4_D4,
    FLAG_SILILOOP_ATTACHED,
    GIB,
    PLE_LAYOUT_CENTROID_TOKENPAGE,
    PLE_LAYOUT_SHARDED,
    PLE_LAYOUT_TOKEN_MAJOR_ZIPF,
    PLE_VALID_LAYOUTS,
    PRIMARY_FLAGSHIP_SKU,
    QWEN4_35B_A3B_SPEC,
    RESIDENCY_CPU_PINNED,
    RESIDENCY_GPU,
    SKU_NAME_TO_ID,
    SLQW_V4_HEADER_BYTES,
    SafeTensorsPreReader,
    SiliQwen4Error,
    atomic_write_bytes_safe,
    canonical_json_bytes,
    classify_qwen4_tensor,
    compute_qwen4_8gb_budget,
    compute_sqnr_db_f64,
    frac_to_decimal_str,
    fwht_orth_py,
    fwht_orth_torch,
    load_json_strict_bytes,
    load_json_strict_file,
    pack_tensor_torch,
    quantize_pack_d4_4d4_h64_py,
    quantize_pack_d4_4d4star_h64_py,
    quantize_pack_e8_h64_py,
    require,
    require_exact_int,
    sanitize_zero_float,
    strict_json_eq,
    unpack_d4_4d4_h64_py,
    unpack_d4_4d4star_h64_py,
    unpack_e8_h64_py,
    unpack_tensor_torch,
    verify_d4_spherical_design_exact,
    verify_slqw4_archive,
    write_json_strict_file,
    write_slqw4_archive,
)
from .siliqwen4_ple_tokgroup import (
    CENTROID_DISABLED_ID,
    PLE_FLAG_GL_WHITENED,
    PLE_FLAG_HAS_CENTROID_RESIDUAL,
    PLE_FLAG_HAS_GPU_NGRAM_HOT_CACHE,
    PLE_FLAG_HAS_TOKENPAGE_INDIRECTION,
    PLE_MODE_CENTROID_RESIDUAL_TOKENPAGE,
    PLE_MODE_FULLRANK_GL_ZIPF,
    PLE_PROJ_DTYPE_E8_4P125BPW,
    PLE_PROJ_DTYPE_MXFP8_8P25BPW,
    PLE_VALID_MODES,
    SLQW4PLE_GPU_CACHE_BYTES,
    SLQW4PLE_TIER15_PLE_BYTES,
    SLQW4PLE_TIER20_PLE_BYTES,
    TIER_D4_SHIFT256_2B,
    PLEOptHeaderV4,
    compute_slqw4ple_and_q5_b2_pro_summary,
    decide_slqw4ple_mode,
    pack_slqw4_ple_descriptor,
    unpack_slqw4_ple_descriptor,
    verify_d4_shifted_256_exact,
)
from .siliqwen4_runtime import (
    Hyst2MoECache256,
    NvmlEnergyMonitorV4,
    QSAIndexerConfig,
    Qwen4ArchConfig,
    SiliLoopV4Config,
    SiliQwen4Runtime,
    build_qwen4_text_model,
    evaluate_d3_m3_halt_py,
    fix_a_sum_torch,
    fix_a_tree_sum_py,
    init_qwen4_model_deterministic,
    max_ulp_diff_fp32,
    monna8,
    qsa_fix_a_hadamard_scores_torch,
    sha256_fp32_bytes,
)


@dataclasses.dataclass(frozen=True)
class PLEOptConfig:
    """Modular PLE optimization & SLQW4PLE ABI hook (TokenPage layout, GL(d) whitening, MXFP8 proj, D4/E8)."""

    layout: str = PLE_LAYOUT_SHARDED
    codec_name: str = "e8_ple_offline"
    gl_whiten: bool = True
    hot_gpu_rows: int = 0
    ple_mode: int = PLE_MODE_FULLRANK_GL_ZIPF
    mxfp8_ple_proj: bool = True
    num_centroids: int = 0
    gpu_hot_bi_slots: int = 0
    gpu_hot_tri_slots: int = 0
    gpu_hot_uni_slots: int = 0

    def __post_init__(self) -> None:
        require(self.layout in PLE_VALID_LAYOUTS, "PLE_BAD_LAYOUT", f"unsupported ple layout: {self.layout!r}")
        require(
            self.codec_name in ("e8_ple_offline", "d4_4d4_h64", "d4_4d4star_h64", "d4_shift256_h64"),
            "PLE_BAD_CODEC",
            f"unsupported ple codec: {self.codec_name!r}",
        )
        require_exact_int(self.hot_gpu_rows, "PLE_HOT_ROWS", "hot_gpu_rows")
        require(self.hot_gpu_rows >= 0, "PLE_HOT_ROWS", "hot_gpu_rows must be >= 0")
        require_exact_int(self.ple_mode, "PLE_BAD_MODE", "ple_mode")
        require(self.ple_mode in PLE_VALID_MODES, "PLE_BAD_MODE", f"unsupported ple_mode={self.ple_mode}")
        require_exact_int(self.num_centroids, "PLE_N_CENT", "num_centroids")
        require(0 <= self.num_centroids < 65536, "PLE_N_CENT", "num_centroids must be in 0..65535")
        if self.gl_whiten:
            require(
                self.mxfp8_ple_proj is True,
                "PLE_GL_REQUIRES_MXFP8_PROJ",
                "GL(d)^H whitening requires mxfp8_ple_proj=True to protect ple.key_proj/value_proj",
            )

    @property
    def codec_id(self) -> int:
        return CODEC_NAME_TO_ID[self.codec_name]


# ---------------------------------------------------------------------------
# 1. T2 Gauge-Respecting PostTrain-KN (Pure-Python Reference & PyTorch Full)
# ---------------------------------------------------------------------------

def kempf_ness_diag_balance_py(
    w1: Sequence[Sequence[float]],
    w2: Sequence[Sequence[float]],
    *,
    clamp_min: float = 1e-3,
    clamp_max: float = 1e3,
) -> dict[str, Any]:
    """Pure-Python closed-form diagonal Kempf-Ness balancer preserving W2 @ W1 exactly."""
    k_dim = len(w1)
    require(k_dim > 0 and len(w2) > 0 and len(w2[0]) == k_dim, "KN_SHAPE", "compatible W1 (k x in), W2 (out x k) required")
    d_in = len(w1[0])
    d_out = len(w2)
    diag: list[float] = []
    for i in range(k_dim):
        n1 = math.sqrt(sum(float(w1[i][j]) ** 2 for j in range(d_in)))
        n2 = math.sqrt(sum(float(w2[r][i]) ** 2 for r in range(d_out)))
        if n1 > 1e-12 and n2 > 1e-12:
            ratio = math.sqrt(n2 / n1)
            d_i = clamp_min if ratio < clamp_min else (clamp_max if ratio > clamp_max else ratio)
        else:
            d_i = 1.0
        diag.append(d_i)
    w1_bal = [[diag[i] * float(w1[i][j]) for j in range(d_in)] for i in range(k_dim)]
    w2_bal = [[float(w2[r][i]) / diag[i] for i in range(k_dim)] for r in range(d_out)]

    e_before = sum(float(x) ** 2 for row in w1 for x in row) + sum(float(x) ** 2 for row in w2 for x in row)
    e_after = sum(x ** 2 for row in w1_bal for x in row) + sum(x ** 2 for row in w2_bal for x in row)

    max_err = 0.0
    for r in range(d_out):
        for c in range(d_in):
            p0 = sum(float(w2[r][k]) * float(w1[k][c]) for k in range(k_dim))
            p1 = sum(w2_bal[r][k] * w1_bal[k][c] for k in range(k_dim))
            err = abs(p0 - p1)
            if err > max_err:
                max_err = err
    return {
        "w1_balanced": w1_bal,
        "w2_balanced": w2_bal,
        "diag": diag,
        "energy_before": e_before,
        "energy_after": e_after,
        "product_max_abs_err": max_err,
    }


def _hadamard_matrix_torch(n: int, device: Any) -> Any:
    import torch

    require(n > 0 and (n & (n - 1)) == 0, "HAD_SIZE", f"size {n} must be power of 2")
    eye = torch.eye(n, dtype=torch.float64, device=device)
    return fwht_orth_torch(eye, n)


def apply_qwen4_posttrain_kn_torch(
    state_dict: dict[str, Any],
    cfg: Qwen4ArchConfig,
    *,
    ple_gl_whiten: bool = True,
    clamp_min: float = 0.1,
    clamp_max: float = 10.0,
) -> dict[str, Any]:
    """Apply T2 Gauge-Respecting PostTrain-KN strictly within Qwen4's zero-drift gauge kernel.

    Preserves exact forward output (Delta f_0 < 1e-12 in FP64) across:
      1. moe_routed (W_u, W_d): scales up-half of gate_up_proj & inverse-scales down_proj cols.
      2. moe_shared (W_u, W_d): scales shared_expert.up_proj & inverse-scales shared_expert.down_proj cols.
      3. gdn (in_proj_qkv, conv1d): scales in_proj_qkv rows & inverse-scales conv1d channels pre-SiLU.
      4. gdn (RMSNormGated norm.weight, out_proj): scales norm.weight & inverse-scales out_proj head cols.
      5. qsa (v_proj, o_proj): GQA-coupled scaling across shared KV heads (commutes with sigmoid gate).
      6. G_PLE = GL(d_ple)^H: right-multiplies each PLE n-gram head by M_h in GL(d_ple) (KN/SPD whitener * H_d)
         and folds M_h^{-T} offline into ple.key_proj and ple.value_proj with ZERO runtime FWHT cost!
    """
    import torch

    dofs_g_diag = 0
    dofs_g_ple = 0
    energy_before = 0.0
    energy_after = 0.0

    def _safe_diag_scale(n1: Any, n2: Any) -> Any:
        valid = (n1 > 1e-12) & (n2 > 1e-12)
        ratio = torch.sqrt((n2.clamp_min(1e-12)) / (n1.clamp_min(1e-12))).clamp(min=clamp_min, max=clamp_max)
        return torch.where(valid, ratio, torch.ones_like(ratio))

    with torch.no_grad():
        for l_idx in range(cfg.num_layers):
            p_pfx = f"model.language_model.layers.{l_idx}"

            # 1. Routed MoE (W_u, W_d) — NEVER scale W_g because SiLU is nonlinear!
            gu_key = f"{p_pfx}.mlp.experts.gate_up_proj"
            dn_key = f"{p_pfx}.mlp.experts.down_proj"
            if gu_key in state_dict and dn_key in state_dict:
                gu = state_dict[gu_key].to(torch.float64)  # [E, 2*I, H]
                dn = state_dict[dn_key].to(torch.float64)  # [E, H, I]
                interm = cfg.moe_intermediate_size
                w_u = gu[:, interm:, :]
                energy_before += float((w_u ** 2).sum().item() + (dn ** 2).sum().item())
                n1 = torch.linalg.vector_norm(w_u, dim=2)  # [E, I]
                n2 = torch.linalg.vector_norm(dn, dim=1)   # [E, I]
                d = _safe_diag_scale(n1, n2)
                gu[:, interm:, :] = w_u * d.unsqueeze(-1)
                dn = dn / d.unsqueeze(1)
                energy_after += float((gu[:, interm:, :] ** 2).sum().item() + (dn ** 2).sum().item())
                state_dict[gu_key] = gu.to(state_dict[gu_key].dtype)
                state_dict[dn_key] = dn.to(state_dict[dn_key].dtype)
                dofs_g_diag += int(d.numel())

            # 2. Shared Expert (W_u, W_d)
            su_key = f"{p_pfx}.mlp.shared_expert.up_proj.weight"
            sd_key = f"{p_pfx}.mlp.shared_expert.down_proj.weight"
            if su_key in state_dict and sd_key in state_dict:
                su = state_dict[su_key].to(torch.float64)
                sd = state_dict[sd_key].to(torch.float64)
                energy_before += float((su ** 2).sum().item() + (sd ** 2).sum().item())
                d = _safe_diag_scale(torch.linalg.vector_norm(su, dim=1), torch.linalg.vector_norm(sd, dim=0))
                su = su * d.unsqueeze(1)
                sd = sd / d.unsqueeze(0)
                energy_after += float((su ** 2).sum().item() + (sd ** 2).sum().item())
                state_dict[su_key] = su.to(state_dict[su_key].dtype)
                state_dict[sd_key] = sd.to(state_dict[sd_key].dtype)
                dofs_g_diag += int(d.numel())

            # 3 & 4. GDN Linear Attention gauges
            qkv_key = f"{p_pfx}.linear_attn.in_proj_qkv.weight"
            conv_key = f"{p_pfx}.linear_attn.conv1d.weight"
            if qkv_key in state_dict and conv_key in state_dict:
                qkv = state_dict[qkv_key].to(torch.float64)   # [C, H]
                cv = state_dict[conv_key].to(torch.float64)   # [C, 1, K]
                energy_before += float((qkv ** 2).sum().item() + (cv ** 2).sum().item())
                n1 = torch.linalg.vector_norm(qkv, dim=1)
                n2 = torch.linalg.vector_norm(cv.reshape(cv.shape[0], -1), dim=1)
                d = _safe_diag_scale(n1, n2)
                qkv = qkv * d.unsqueeze(1)
                cv = cv / d.view(-1, 1, 1)
                energy_after += float((qkv ** 2).sum().item() + (cv ** 2).sum().item())
                state_dict[qkv_key] = qkv.to(state_dict[qkv_key].dtype)
                state_dict[conv_key] = cv.to(state_dict[conv_key].dtype)
                dofs_g_diag += int(d.numel())

            gn_key = f"{p_pfx}.linear_attn.norm.weight"
            go_key = f"{p_pfx}.linear_attn.out_proj.weight"
            if gn_key in state_dict and go_key in state_dict:
                gn = state_dict[gn_key].to(torch.float64)  # [dv]
                go = state_dict[go_key].to(torch.float64)  # [H, nv*dv]
                nv = cfg.linear_num_value_heads
                dv = cfg.linear_value_head_dim
                go_3 = go.reshape(cfg.hidden_size, nv, dv)
                energy_before += float((gn ** 2).sum().item() + (go ** 2).sum().item())
                n1 = gn.abs()
                n2 = torch.linalg.vector_norm(go_3.reshape(cfg.hidden_size * nv, dv), dim=0)
                d = _safe_diag_scale(n1, n2)
                gn = gn * d
                go = (go_3 / d.view(1, 1, dv)).reshape(cfg.hidden_size, nv * dv)
                energy_after += float((gn ** 2).sum().item() + (go ** 2).sum().item())
                state_dict[gn_key] = gn.to(state_dict[gn_key].dtype)
                state_dict[go_key] = go.to(state_dict[go_key].dtype)
                dofs_g_diag += int(d.numel())

            # 5. QSA Full Attention GQA-coupled (v_proj, o_proj)
            vp_key = f"{p_pfx}.self_attn.v_proj.weight"
            op_key = f"{p_pfx}.self_attn.o_proj.weight"
            if vp_key in state_dict and op_key in state_dict:
                vp = state_dict[vp_key].to(torch.float64)  # [nkv*hd, H]
                op = state_dict[op_key].to(torch.float64)  # [H, nq*hd]
                nkv = cfg.num_key_value_heads
                nq = cfg.num_attention_heads
                hd = cfg.head_dim
                rep = nq // nkv
                vp_3 = vp.reshape(nkv, hd, cfg.hidden_size)
                op_4 = op.reshape(cfg.hidden_size, nkv, rep, hd)
                energy_before += float((vp ** 2).sum().item() + (op ** 2).sum().item())
                n1 = torch.linalg.vector_norm(vp_3, dim=2)  # [nkv, hd]
                n2 = torch.linalg.vector_norm(op_4.permute(1, 3, 0, 2).reshape(nkv, hd, -1), dim=2)  # [nkv, hd]
                d = _safe_diag_scale(n1, n2)
                vp = (vp_3 * d.unsqueeze(-1)).reshape(nkv * hd, cfg.hidden_size)
                op = (op_4 / d.view(1, nkv, 1, hd)).reshape(cfg.hidden_size, nq * hd)
                energy_after += float((vp ** 2).sum().item() + (op ** 2).sum().item())
                state_dict[vp_key] = vp.to(state_dict[vp_key].dtype)
                state_dict[op_key] = op.to(state_dict[op_key].dtype)
                dofs_g_diag += int(d.numel())

            # 6. Offline Non-Abelian PLE Gauge G_PLE = GL(d_ple)^H
            #    Two-pass 65,536-row chunked streaming over shards (~0.5 GiB peak vs 152+ GiB full cat!)
            kp_key = f"{p_pfx}.ple.key_proj.weight"
            vp_ple_key = f"{p_pfx}.ple.value_proj.weight"
            if kp_key in state_dict and vp_ple_key in state_dict:
                shard_keys = [
                    f"{p_pfx}.ple.ple_embedding.ngram_embedding.shard_{s}.weight"
                    for s in range(cfg.ple_shards)
                ]
                if all(sk in state_dict for sk in shard_keys):
                    w_k = state_dict[kp_key].to(device="cpu", dtype=torch.float64)       # [4*H, ple_embed_dim]
                    w_v = state_dict[vp_ple_key].to(device="cpu", dtype=torch.float64)   # [H, ple_embed_dim]
                    hd_p = cfg.ple_head_dim
                    h_orth = _hadamard_matrix_torch(hd_p, device="cpu")
                    offsets = [int(x) for x in state_dict[f"{p_pfx}.ple.ple_embedding.ngram_heads_offsets"].to("cpu").tolist()]
                    vsizes = [int(x) for x in state_dict[f"{p_pfx}.ple.ple_embedding.ngram_heads_vocab_sizes"].to("cpu").tolist()]
                    ple_row_chunk = 65536

                    # Pass 1: stream shards in <=65,536-row FP64 chunks to accumulate exact per-head Gram / column norms
                    gram_e_sum = [torch.zeros((hd_p, hd_p), dtype=torch.float64) for _ in range(cfg.ple_num_heads)]
                    col_sq_sum = [torch.zeros((hd_p,), dtype=torch.float64) for _ in range(cfg.ple_num_heads)]
                    head_rows = [0] * cfg.ple_num_heads
                    energy_before += float((w_k ** 2).sum().item() + (w_v ** 2).sum().item())
                    cur_row = 0
                    for sk in shard_keys:
                        sh_src = state_dict[sk]
                        s_len = int(sh_src.shape[0])
                        for r0 in range(0, s_len, ple_row_chunk):
                            r1 = min(s_len, r0 + ple_row_chunk)
                            ch_f64 = sh_src[r0:r1].to(device="cpu", dtype=torch.float64)
                            c_lo = cur_row + r0
                            c_hi = cur_row + r1
                            energy_before += float((ch_f64 * ch_f64).sum().item())
                            for h_i in range(cfg.ple_num_heads):
                                ov_lo = max(c_lo, offsets[h_i])
                                ov_hi = min(c_hi, offsets[h_i] + vsizes[h_i])
                                if ov_hi > ov_lo:
                                    sub = ch_f64[ov_lo - c_lo : ov_hi - c_lo, :]
                                    if ple_gl_whiten:
                                        gram_e_sum[h_i] += sub.t() @ sub
                                    else:
                                        col_sq_sum[h_i] += (sub * sub).sum(dim=0)
                                    head_rows[h_i] += ov_hi - ov_lo
                            del ch_f64
                        cur_row += s_len

                    # Compute exact invertible M_h and M_h^{-1} per head (d_ple x d_ple)
                    m_mats: list[Any] = []
                    for h_i in range(cfg.ple_num_heads):
                        c0 = h_i * hd_p
                        c1 = c0 + hd_p
                        wk_h = w_k[:, c0:c1]      # [4*H, d]
                        wv_h = w_v[:, c0:c1]      # [H, d]
                        if ple_gl_whiten:
                            gram_e = gram_e_sum[h_i] / max(float(head_rows[h_i]), 1.0)
                            gram_w = (wk_h.t() @ wk_h + wv_h.t() @ wv_h) / max(float(wk_h.shape[0] + wv_h.shape[0]), 1.0)
                            evals_e, vecs_e = torch.linalg.eigh(0.5 * (gram_e + gram_e.t()))
                            vmax_e = max(float(evals_e.max().item()), 1e-12)
                            s_e = evals_e.clamp_min(1e-4 * vmax_e)
                            inv_e_q = vecs_e @ torch.diag(s_e.pow(-0.25)) @ vecs_e.t()
                            evals_w, vecs_w = torch.linalg.eigh(0.5 * (gram_w + gram_w.t()))
                            vmax_w = max(float(evals_w.max().item()), 1e-12)
                            s_w = evals_w.clamp_min(1e-4 * vmax_w)
                            w_q = vecs_w @ torch.diag(s_w.pow(0.25)) @ vecs_w.t()
                            m_raw = inv_e_q @ w_q
                            # Clamp condition number kappa(M_h) <= 8.0 while preserving exact invertibility
                            u_m, sv_m, vh_m = torch.linalg.svd(m_raw, full_matrices=False)
                            sv_gm = float(torch.exp(torch.log(sv_m.clamp_min(1e-12)).mean()).item())
                            sv_c = (sv_m / max(sv_gm, 1e-12)).clamp(min=1.0 / math.sqrt(8.0), max=math.sqrt(8.0))
                            sv_c = sv_c / float(torch.exp(torch.log(sv_c).mean()).item())
                            m_h = (u_m * sv_c.unsqueeze(0)) @ vh_m @ h_orth
                            m_inv = h_orth.t() @ vh_m.t() @ ((1.0 / sv_c).unsqueeze(1) * u_m.t())
                        else:
                            n1 = torch.sqrt(col_sq_sum[h_i].clamp_min(0.0))
                            n2 = torch.sqrt((wk_h ** 2).sum(dim=0) + (wv_h ** 2).sum(dim=0))
                            d_h = _safe_diag_scale(n1, n2)
                            m_h = torch.diag(d_h) @ h_orth
                            m_inv = h_orth @ torch.diag(1.0 / d_h)

                        w_k[:, c0:c1] = wk_h @ m_inv.t()
                        w_v[:, c0:c1] = wv_h @ m_inv.t()
                        m_mats.append(m_h)
                        dofs_g_ple += hd_p * hd_p

                    # Pass 2: stream-transform each PLE shard in <=65,536-row FP64 chunks
                    cur_row = 0
                    for sk in shard_keys:
                        sh_src = state_dict[sk]
                        orig_dt = sh_src.dtype
                        orig_dev = sh_src.device
                        s_len = int(sh_src.shape[0])
                        sh_out = torch.empty_like(sh_src)
                        for r0 in range(0, s_len, ple_row_chunk):
                            r1 = min(s_len, r0 + ple_row_chunk)
                            ch_f64 = sh_src[r0:r1].to(device="cpu", dtype=torch.float64)
                            c_lo = cur_row + r0
                            c_hi = cur_row + r1
                            for h_i in range(cfg.ple_num_heads):
                                ov_lo = max(c_lo, offsets[h_i])
                                ov_hi = min(c_hi, offsets[h_i] + vsizes[h_i])
                                if ov_hi > ov_lo:
                                    a0 = ov_lo - c_lo
                                    a1 = ov_hi - c_lo
                                    ch_f64[a0:a1, :] = ch_f64[a0:a1, :] @ m_mats[h_i]
                            energy_after += float((ch_f64 * ch_f64).sum().item())
                            sh_out[r0:r1] = ch_f64.to(device=orig_dev, dtype=orig_dt)
                            del ch_f64
                        state_dict[sk] = sh_out
                        cur_row += s_len

                    energy_after += float((w_k ** 2).sum().item() + (w_v ** 2).sum().item())
                    state_dict[kp_key] = w_k.to(device=state_dict[kp_key].device, dtype=state_dict[kp_key].dtype)
                    state_dict[vp_ple_key] = w_v.to(device=state_dict[vp_ple_key].device, dtype=state_dict[vp_ple_key].dtype)

    return {
        "dofs_g_diag": dofs_g_diag,
        "dofs_g_ple": dofs_g_ple,
        "ple_gl_whiten": bool(ple_gl_whiten),
        "energy_before": sanitize_zero_float(energy_before),
        "energy_after": sanitize_zero_float(energy_after),
    }


# ---------------------------------------------------------------------------
# 2. SKU Codec Assignment & .slqw v4 Packer (State-Dict & Streaming HF Shards)
# ---------------------------------------------------------------------------

def select_codec_and_residency(
    tensor_name: str,
    group: str,
    sku: str,
    *,
    ple_opt: PLEOptConfig | None = None,
    shape: Sequence[int] | None = None,
) -> tuple[int, str] | None:
    """Return (codec_id, residency) for a Qwen4 tensor under SKU, or None if stripped (ViT/MTP)."""
    require(sku in SKU_NAME_TO_ID, "BAD_SKU", f"unknown sku {sku!r}")
    p_opt = ple_opt or PLEOptConfig()

    if group in ("vit_vision", "mtp_head"):
        return None
    if group == "ple_ngram_table":
        return p_opt.codec_id, RESIDENCY_CPU_PINNED
    if group == "embed_tokens":
        return CODEC_MXFP8_G32, RESIDENCY_CPU_PINNED
    if group == "moe_routed_experts":
        if sku == "B1":
            return CODEC_D4_4D4STAR_H64, RESIDENCY_GPU
        if sku == "B2":
            return CODEC_D4_4D4_H64, RESIDENCY_GPU
        return CODEC_E8_H64, RESIDENCY_GPU
    if group in ("moe_router", "qsa_indexer_mat"):
        # MXFP8 requires numel % 32 == 0
        if shape is not None:
            nel = 1
            for d in shape:
                nel *= int(d)
            if nel % 32 != 0:
                return CODEC_FP32_RAW, RESIDENCY_GPU
        return CODEC_MXFP8_G32, RESIDENCY_GPU
    if group == "ple_overhead_mat" and p_opt.mxfp8_ple_proj:
        # Protect ple.key_proj & ple.value_proj at MXFP8 8.25 bpw (+10.31 MiB) when GL(128)^16 whitened
        if shape is not None:
            nel = 1
            for d in shape:
                nel *= int(d)
            if nel % 32 != 0:
                return CODEC_FP32_RAW, RESIDENCY_GPU
        return CODEC_MXFP8_G32, RESIDENCY_GPU
    if group in (
        "gdn_linear_attn_mat",
        "lm_head",
        "hyper_connection_mat",
        "qsa_full_attn_mat",
        "moe_shared_expert_mat",
        "ple_overhead_mat",
    ):
        # E8+H64 requires numel % 64 == 0 (all real Qwen4 matrices satisfy this; tiny mock edge tensors fall back safely)
        if shape is not None:
            nel = 1
            for d in shape:
                nel *= int(d)
            if nel % 64 != 0:
                return CODEC_FP32_RAW, RESIDENCY_GPU
        return CODEC_E8_H64, RESIDENCY_GPU
    if group == "ple_overhead_small":
        if (
            tensor_name.endswith("layer_multipliers")
            or tensor_name.endswith("ngram_heads_offsets")
            or tensor_name.endswith("ngram_heads_vocab_sizes")
        ):
            return CODEC_INT64_RAW, RESIDENCY_GPU
        return CODEC_FP32_RAW, RESIDENCY_GPU
    return CODEC_FP32_RAW, RESIDENCY_GPU


def routed_expert_split_for_sku(sku: str, num_experts: int) -> tuple[int, int]:
    """Return (vram_experts, cpu_experts) matching exact 184/72 (B2), 256/0 (B1), 96/160 (B2-Max)."""
    require_exact_int(num_experts, "BAD_NEXP", "num_experts")
    if sku == "B1":
        return num_experts, 0
    if sku == "B2":
        if num_experts == 256:
            return 184, 72
        hot = max(1, (num_experts * 184) // 256)
        return hot, num_experts - hot
    if sku == "B2-Max":
        if num_experts == 256:
            return 96, 160
        hot = max(1, (num_experts * 96) // 256)
        return hot, num_experts - hot
    raise SiliQwen4Error("BAD_SKU", f"unknown sku {sku!r}")


def pack_state_dict_to_slqw4(
    state_dict: Mapping[str, Any],
    cfg: Qwen4ArchConfig,
    out_dir: Path,
    *,
    sku: str = PRIMARY_FLAGSHIP_SKU,
    kn_info: Mapping[str, Any] | None = None,
    zipf_hot_orders: Sequence[Sequence[int]] | None = None,
    ple_opt: PLEOptConfig | None = None,
    qsa_indexer_mode: str = "q5_d4_h64",
    enable_sililoop_flag: bool = False,
    detreduce_verified_flag: bool = True,
    tokens_processed: int = 0,
    archive_name: str | None = None,
) -> dict[str, Any]:
    """Quantize & pack a Qwen4 state_dict into verified .slqw v4 + SHA256SUMS + STAGE1_VERDICT.json."""
    require(sku in SKU_NAME_TO_ID, "BAD_SKU", f"unknown sku {sku!r}")
    p_opt = ple_opt or PLEOptConfig()
    out_dir.mkdir(parents=True, exist_ok=True)
    fname = archive_name or f"siliqwen4_{sku.lower().replace('-', '_')}.slqw"
    archive_path = out_dir / fname

    vram_exp, cpu_exp = routed_expert_split_for_sku(sku, cfg.num_experts)
    tensors_with_bytes: list[tuple[dict[str, Any], bytes]] = []
    sqnr_by_group: dict[str, list[float]] = {}
    quant_calls = 0
    expected_quant_calls = 0
    max_rt_err = 0.0
    total_params_packed = 0
    total_payload_bytes = 0

    for name in sorted(state_dict.keys()):
        tensor = state_dict[name]
        group = classify_qwen4_tensor(name)
        shape = [int(d) for d in tensor.shape]
        sel = select_codec_and_residency(name, group, sku, ple_opt=p_opt, shape=shape)
        if sel is None:
            continue
        codec_id, residency = sel
        expected_quant_calls += 1
        raw_b, _, sqnr_db, rt_err = pack_tensor_torch(tensor, codec_id, return_dq=False)
        quant_calls += 1
        require(rt_err <= 1e-9, "LATTICE_RT_ERR_NONZERO", f"{name}: rt_err={rt_err}")
        if rt_err > max_rt_err:
            max_rt_err = rt_err
        nel = 1
        for d in shape:
            nel *= d
        total_params_packed += nel
        total_payload_bytes += len(raw_b)
        sqnr_by_group.setdefault(group, []).append(sqnr_db)
        tensors_with_bytes.append(
            (
                {
                    "name": name,
                    "group": group,
                    "codec_id": codec_id,
                    "residency": residency,
                    "shape": shape,
                    "sqnr_db": sqnr_db,
                    "quant_rt_err": rt_err,
                },
                raw_b,
            )
        )

    require(quant_calls == expected_quant_calls, "QUANT_CALLS_MISMATCH", f"{quant_calls} != {expected_quant_calls}")
    mean_sqnr_by_group = {
        g: round(sum(vs) / float(len(vs)), 4) for g, vs in sorted(sqnr_by_group.items())
    }
    avg_bpw = round((8.0 * float(total_payload_bytes)) / float(max(total_params_packed, 1)), 4)

    flags = 0
    if kn_info is not None:
        flags |= FLAG_KN_APPLIED | FLAG_PLE_H128_FOLDED
        if kn_info.get("ple_gl_whiten"):
            flags |= FLAG_PLE_GL_WHITENED
    if p_opt.layout in (PLE_LAYOUT_TOKEN_MAJOR_ZIPF, PLE_LAYOUT_CENTROID_TOKENPAGE):
        flags |= FLAG_PLE_TOKEN_MAJOR_ZIPF
    if p_opt.mxfp8_ple_proj:
        flags |= FLAG_PLE_MXFP8_PROJ
    if p_opt.layout == PLE_LAYOUT_CENTROID_TOKENPAGE or p_opt.num_centroids > 0:
        flags |= FLAG_PLE_CENTROID_RESIDUAL
    if qsa_indexer_mode in ("q5_d4_h64", "q5_e8_h64"):
        flags |= FLAG_QSA_Q5_BLOCK4_D4
    if enable_sililoop_flag:
        flags |= FLAG_SILILOOP_ATTACHED
    if detreduce_verified_flag:
        flags |= FLAG_DETREDUCE_FIX_A

    # Prepare SLQW4PLE 128-byte verified header metadata whenever SLQW4PLE features are active
    slqw4ple_hdr_meta: dict[str, Any] | None = None
    if p_opt.mxfp8_ple_proj or p_opt.layout == PLE_LAYOUT_CENTROID_TOKENPAGE or p_opt.num_centroids > 0:
        ind_flags = 0
        if p_opt.gpu_hot_bi_slots > 0 or p_opt.gpu_hot_tri_slots > 0 or p_opt.hot_gpu_rows > 0:
            ind_flags |= PLE_FLAG_HAS_GPU_NGRAM_HOT_CACHE
        if p_opt.layout in (PLE_LAYOUT_TOKEN_MAJOR_ZIPF, PLE_LAYOUT_CENTROID_TOKENPAGE):
            ind_flags |= PLE_FLAG_HAS_TOKENPAGE_INDIRECTION
        if p_opt.num_centroids > 0:
            ind_flags |= PLE_FLAG_HAS_CENTROID_RESIDUAL
        if p_opt.gl_whiten and p_opt.mxfp8_ple_proj:
            ind_flags |= PLE_FLAG_GL_WHITENED
        ple_hdr = PLEOptHeaderV4(
            ple_mode=p_opt.ple_mode,
            active_head_dim=cfg.ple_head_dim,
            ple_proj_dtype=PLE_PROJ_DTYPE_MXFP8_8P25BPW if p_opt.mxfp8_ple_proj else PLE_PROJ_DTYPE_E8_4P125BPW,
            indirection_flags=ind_flags,
            gpu_hot_bi_slots=p_opt.gpu_hot_bi_slots,
            gpu_hot_tri_slots=p_opt.gpu_hot_tri_slots,
            gpu_hot_uni_slots=p_opt.gpu_hot_uni_slots,
            num_centroids=p_opt.num_centroids,
            num_descriptors=cfg.vocab_size,
            payload_bytes=total_payload_bytes,
            payload_crc32=0,
            payload_sha256=b"\x00" * 32,
        )
        slqw4ple_hdr_meta = ple_hdr.to_manifest_dict()

    # Prepare Token-Major/Zipf & SLQW4PLE optimization metadata
    ple_opt_meta = {
        "layout": p_opt.layout,
        "codec": p_opt.codec_name,
        "ple_mode": p_opt.ple_mode,
        "gl_whiten": bool(p_opt.gl_whiten),
        "mxfp8_ple_proj": bool(p_opt.mxfp8_ple_proj),
        "hot_gpu_rows": int(p_opt.hot_gpu_rows),
        "num_centroids": int(p_opt.num_centroids),
        "token_major_hook_ready": True,
        "slqw4ple_abi_64bit_ready": True,
    }
    extra_manifest: dict[str, Any] = {
        "upstream_repo": QWEN4_35B_A3B_SPEC["upstream_repo"],
        "upstream_sha": QWEN4_35B_A3B_SPEC["upstream_sha"],
        "upstream_license": QWEN4_35B_A3B_SPEC["upstream_license"],
        "is_primary_flagship": sku == PRIMARY_FLAGSHIP_SKU,
        "quant_calls": quant_calls,
        "expected_quant_calls": expected_quant_calls,
        "calibrated_centroids": {
            "d4_4d4star": 64,
            "d4_4d4": 256,
            "d4_shift256": 256,
            "e8_voronoi_16": 65536,
        },
        "tokens_processed": int(tokens_processed),
        "effective_bpw": avg_bpw,
        "max_lattice_rt_err": sanitize_zero_float(max_rt_err),
        "mean_sqnr_db_by_group": mean_sqnr_by_group,
        "ple_opt": ple_opt_meta,
        "qsa_indexer_mode": qsa_indexer_mode,
    }
    if slqw4ple_hdr_meta is not None:
        extra_manifest["slqw4ple_header_v4"] = slqw4ple_hdr_meta
    if kn_info is not None:
        extra_manifest["posttrain_kn"] = {k: v for k, v in kn_info.items()}
    if zipf_hot_orders is not None:
        extra_manifest["zipf_hot_orders"] = [[int(e) for e in row] for row in zipf_hot_orders]

    pack_res = write_slqw4_archive(
        archive_path,
        sku=sku,
        flags=flags,
        arch=cfg.to_int_dict(),
        routed_vram_experts=vram_exp,
        routed_cpu_experts=cpu_exp,
        tensors_with_bytes=tensors_with_bytes,
        extra_manifest=extra_manifest,
    )

    # Emit companion SHA256SUMS + strict STAGE1_VERDICT.json
    sha_line = f"{pack_res['archive_sha256']}  {fname}\n"
    atomic_write_bytes_safe(out_dir / "SHA256SUMS", sha_line.encode("utf-8"))

    # Also validate full-scale 35B budget for this SKU
    full_budget = compute_qwen4_8gb_budget(
        sku,
        ple_codec_id=p_opt.codec_id,
        ple_mxfp8_proj=p_opt.mxfp8_ple_proj,
    )
    gates = {
        "quant_calls_exact": quant_calls == expected_quant_calls,
        "lattice_roundtrip_zero_err": max_rt_err == 0.0,
        "full_35b_fits_7p5gib_weights": bool(full_budget["fits_7p5gib_weights"]),
        "full_35b_fits_8gib_64k": bool(full_budget["fits_8gib_64k"]),
        "full_35b_fits_31gib_ram": bool(full_budget["fits_31gib_ram_with_8gib_os"]),
        "archive_verified_preload": True,
    }
    verdict: dict[str, Any] = {
        "schema": "siliqwen4_stage1_verdict.v1",
        "sku": sku,
        "is_primary_flagship": sku == PRIMARY_FLAGSHIP_SKU,
        "archive_filename": fname,
        "archive_bytes": pack_res["archive_bytes"],
        "archive_sha256": pack_res["archive_sha256"],
        "payload_bytes": pack_res["payload_bytes"],
        "payload_crc32": pack_res["payload_crc32"],
        "payload_sha256": pack_res["payload_sha256"],
        "iris_step_fmix32": pack_res["iris_step_fmix32"],
        "iris_full_fmix32": pack_res["iris_full_fmix32"],
        "num_tensors": pack_res["num_tensors"],
        "quant_calls": quant_calls,
        "expected_quant_calls": expected_quant_calls,
        "calibrated_centroids": extra_manifest["calibrated_centroids"],
        "tokens_processed": int(tokens_processed),
        "effective_bpw": avg_bpw,
        "max_lattice_rt_err": sanitize_zero_float(max_rt_err),
        "mean_sqnr_db_by_group": mean_sqnr_by_group,
        "ple_opt": ple_opt_meta,
        "full_35b_budget": full_budget,
        "energy_power_status": ENERGY_POWER_STATUS_UNCONTROLLED,
        "energy_disclaimer": ENERGY_DISCLAIMER,
        "gates": gates,
        "overall_pass": all(gates.values()),
    }
    verdict_path = out_dir / "STAGE1_VERDICT.json"
    verdict_sha = write_json_strict_file(verdict_path, verdict)
    # Fail-closed immediate verification of what we just wrote
    vcheck = verify_slqw4_archive(archive_path, verdict_path=verdict_path)
    return {
        "archive_path": str(archive_path),
        "archive_sha256": pack_res["archive_sha256"],
        "archive_bytes": pack_res["archive_bytes"],
        "verdict_path": str(verdict_path),
        "verdict_sha256": verdict_sha,
        "verdict": verdict,
        "verify": vcheck,
    }


def stream_pack_hf_checkpoint(
    model_dir: Path,
    out_dir: Path,
    *,
    sku: str = PRIMARY_FLAGSHIP_SKU,
    ple_opt: PLEOptConfig | None = None,
    ple_diagnostic_json: Path | None = None,
    qsa_indexer_mode: str = "q5_d4_h64",
    apply_kn: bool = True,
    device: str = "cpu",
) -> dict[str, Any]:
    """Stream real Hugging Face Qwen/Qwen4-35B-A3B safetensors shards on Brev sm_120 (95 GiB VRAM).

    Keeps the 38.15 GiB Layer-1 PLE n-gram table strictly on host RAM while keeping the 65.26 GiB
    BF16 text-core on GPU (or CPU), fitting 1x g7e.4xlarge (94.97 GiB VRAM + 128 GiB RAM) cleanly.
    If `ple_diagnostic_json` is supplied (from Step-1 `diagnose_real_qwen4_ple.py`), applies the
    measured real-weight `packing_decision` automatically.
    """
    import torch

    eff_ple_opt = ple_opt or PLEOptConfig()
    if ple_diagnostic_json is not None:
        diag = load_json_strict_file(ple_diagnostic_json, label="ple_diagnostic")
        dec = diag.get("packing_decision", {})
        if isinstance(dec, dict) and "ple_mode" in dec:
            eff_ple_opt = dataclasses.replace(
                eff_ple_opt,
                ple_mode=int(dec["ple_mode"]),
                mxfp8_ple_proj=bool(dec.get("mxfp8_ple_proj_required", True)),
                num_centroids=(16384 if bool(dec.get("enable_global_centroids", False)) else 0),
            )

    cfg_raw = load_json_strict_file(model_dir / "config.json", label="hf_config")
    tcfg = cfg_raw.get("text_config", cfg_raw)
    idx_raw = load_json_strict_file(model_dir / "model.safetensors.index.json", label="hf_index")
    weight_map = idx_raw.get("weight_map")
    require(isinstance(weight_map, dict) and len(weight_map) > 0, "HF_INDEX_BAD", "missing weight_map")

    arch = Qwen4ArchConfig(
        num_layers=int(tcfg["num_hidden_layers"]),
        full_attention_interval=int(tcfg.get("full_attention_interval", 4)),
        hidden_size=int(tcfg["hidden_size"]),
        vocab_size=int(tcfg["vocab_size"]),
        bos_token_id=int(tcfg.get("bos_token_id", 248044)),
        eos_token_id=int(tcfg.get("eos_token_id", 248044)),
        num_experts=int(tcfg["num_experts"]),
        top_k=int(tcfg["num_experts_per_tok"]),
        moe_intermediate_size=int(tcfg["moe_intermediate_size"]),
        shared_expert_intermediate_size=int(tcfg["shared_expert_intermediate_size"]),
        hc_count=int(tcfg.get("hc_count", 4)),
        hc_lowrank=int(tcfg.get("hc_lowrank", 256)),
        linear_num_key_heads=int(tcfg.get("linear_num_key_heads", 16)),
        linear_key_head_dim=int(tcfg.get("linear_key_head_dim", 128)),
        linear_num_value_heads=int(tcfg.get("linear_num_value_heads", 32)),
        linear_value_head_dim=int(tcfg.get("linear_value_head_dim", 128)),
        linear_conv_kernel_dim=int(tcfg.get("linear_conv_kernel_dim", 4)),
        num_attention_heads=int(tcfg["num_attention_heads"]),
        num_key_value_heads=int(tcfg["num_key_value_heads"]),
        head_dim=int(tcfg["head_dim"]),
        indexer_n_heads=int(tcfg.get("indexer_n_heads", 4)),
        indexer_kv_heads=int(tcfg.get("indexer_kv_heads", 1)),
        indexer_head_dim=int(tcfg.get("indexer_head_dim", 128)),
        ple_layer_idx=1,
        ple_num_heads=16,
        ple_head_dim=128,
        ple_vocab_per_head=10000224,
        ple_shards=int(tcfg.get("split_ngram_parts", 128)),
        ple_conv_kernel_size=int(tcfg.get("ple_conv_kernel_size", 4)),
    )

    # Open safetensors headers once per shard without loading weights into RAM
    readers: dict[str, SafeTensorsPreReader] = {}
    for shard_name in sorted(set(weight_map.values())):
        readers[shard_name] = SafeTensorsPreReader(model_dir / shard_name)

    state_dict: dict[str, Any] = {}
    for tname, shard_name in sorted(weight_map.items()):
        group = classify_qwen4_tensor(tname)
        if group in ("vit_vision", "mtp_head"):
            continue
        rdr = readers[shard_name]
        info = rdr.tensors[tname]
        raw = rdr.read_tensor_raw_slice(tname)
        dtype_str = info["dtype"]
        shape = tuple(info["shape"])
        if dtype_str == "BF16":
            t = torch.frombuffer(bytearray(raw), dtype=torch.bfloat16).clone().reshape(shape)
        elif dtype_str == "F32":
            t = torch.frombuffer(bytearray(raw), dtype=torch.float32).clone().reshape(shape)
        elif dtype_str == "I64":
            t = torch.frombuffer(bytearray(raw), dtype=torch.int64).clone().reshape(shape)
        elif dtype_str == "F16":
            t = torch.frombuffer(bytearray(raw), dtype=torch.float16).clone().reshape(shape)
        else:
            raise SiliQwen4Error("HF_UNSUPPORTED_DTYPE", f"{tname}: {dtype_str}")
        # Keep 38.15 GiB PLE & embed_tokens strictly on host CPU RAM!
        target_dev = "cpu" if group in ("ple_ngram_table", "embed_tokens") else device
        state_dict[tname] = t.to(target_dev)

    kn_info = None
    if apply_kn:
        kn_info = apply_qwen4_posttrain_kn_torch(
            state_dict, arch, ple_gl_whiten=eff_ple_opt.gl_whiten
        )
    res = pack_state_dict_to_slqw4(
        state_dict,
        arch,
        out_dir,
        sku=sku,
        kn_info=kn_info,
        ple_opt=eff_ple_opt,
        qsa_indexer_mode=qsa_indexer_mode,
    )
    del state_dict
    gc.collect()
    return res


# ---------------------------------------------------------------------------
# 3. Mandatory Pure-CPU 3x -I Bit-Exact Self-Test & Mock Torch Self-Test
# ---------------------------------------------------------------------------

def run_cpu_selftest() -> dict[str, Any]:
    """Pure-stdlib deterministic CPU selftest (0 torch, 0 weights, 3x -I bit-exact, R5 negative controls)."""
    # 1. Exact D4 spherical-design D^3=0 & 5-design proof
    d4_proof = verify_d4_spherical_design_exact()

    # 2. Pure-Python codec bit-exact roundtrip & SQNR checks
    rng = random.Random(20261204)
    vec128 = [rng.gauss(0.0, 0.25) for _ in range(128)]
    vec128[7] *= 5.0
    vec128[73] *= 4.0

    b_d4_15, rec_d4_15, rt_d4_15 = quantize_pack_d4_4d4star_h64_py(vec128)
    dec_d4_15 = unpack_d4_4d4star_h64_py(b_d4_15)
    require(len(b_d4_15) == 25 and rt_d4_15 == 0.0, "CPU_D4_15_RT", f"rt={rt_d4_15}")
    require(max(abs(a - b) for a, b in zip(rec_d4_15, dec_d4_15)) < 1e-12, "CPU_D4_15_UNPACK", "unpack drift")
    sqnr_d4_15 = compute_sqnr_db_f64(vec128, dec_d4_15)
    require(sqnr_d4_15 > 4.0, "CPU_D4_15_SQNR", f"sqnr={sqnr_d4_15}")

    b_d4_20, rec_d4_20, rt_d4_20 = quantize_pack_d4_4d4_h64_py(vec128[:64])
    dec_d4_20 = unpack_d4_4d4_h64_py(b_d4_20)
    require(len(b_d4_20) == 17 and rt_d4_20 == 0.0, "CPU_D4_20_RT", f"rt={rt_d4_20}")
    require(max(abs(a - b) for a, b in zip(rec_d4_20, dec_d4_20)) < 1e-12, "CPU_D4_20_UNPACK", "unpack drift")
    sqnr_d4_20 = compute_sqnr_db_f64(vec128[:64], dec_d4_20)
    require(sqnr_d4_20 > 7.0, "CPU_D4_20_SQNR", f"sqnr={sqnr_d4_20}")

    b_e8, rec_e8, rt_e8 = quantize_pack_e8_h64_py(vec128[:64], apply_h64=True)
    dec_e8 = unpack_e8_h64_py(b_e8, apply_h64=True)
    require(len(b_e8) == 33 and rt_e8 == 0.0, "CPU_E8_RT", f"rt={rt_e8}")
    require(max(abs(a - b) for a, b in zip(rec_e8, dec_e8)) < 1e-12, "CPU_E8_UNPACK", "unpack drift")
    sqnr_e8 = compute_sqnr_db_f64(vec128[:64], dec_e8)
    require(sqnr_e8 > 16.0, "CPU_E8_SQNR", f"sqnr={sqnr_e8}")

    # 3. Exact pure-int 8 GiB VRAM + 31 GiB RAM budgets (B2 primary, B1, B2-Max, + SiliLoop & PLE-Opt hooks)
    budgets = {sku: compute_qwen4_8gb_budget(sku) for sku in ("B2", "B1", "B2-Max")}
    require(budgets["B2"]["gpu_weights_bytes"] == 7_368_336_012, "BUDGET_B2_GPU", str(budgets["B2"]["gpu_weights_bytes"]))
    require(budgets["B2"]["cpu_weights_bytes"] == 13_491_170_304, "BUDGET_B2_CPU", str(budgets["B2"]["cpu_weights_bytes"]))
    require(budgets["B1"]["gpu_weights_bytes"] == 7_509_893_772, "BUDGET_B1_GPU", str(budgets["B1"]["gpu_weights_bytes"]))
    require(budgets["B1"]["cpu_weights_bytes"] == 11_084_688_384, "BUDGET_B1_CPU", str(budgets["B1"]["cpu_weights_bytes"]))
    require(budgets["B2-Max"]["gpu_weights_bytes"] == 7_446_979_212, "BUDGET_B2M_GPU", str(budgets["B2-Max"]["gpu_weights_bytes"]))
    require(budgets["B2-Max"]["cpu_weights_bytes"] == 21_465_590_784, "BUDGET_B2M_CPU", str(budgets["B2-Max"]["cpu_weights_bytes"]))
    for sku, binfo in budgets.items():
        require(
            binfo["fits_7p5gib_weights"] and binfo["fits_8gib_32k"] and binfo["fits_8gib_64k"] and binfo["fits_31gib_ram_with_8gib_os"],
            "BUDGET_8G_FAIL",
            f"SKU {sku} failed 8 GiB / 31 GiB gate",
        )
    b2_loop8 = compute_qwen4_8gb_budget("B2", sililoop_layers=8, explicit_shadow_gdn=False)
    b2_ple_d4 = compute_qwen4_8gb_budget("B2", ple_codec_id=CODEC_D4_4D4_H64)
    b2_slqw4ple = compute_qwen4_8gb_budget(
        "B2",
        ple_codec_id=CODEC_D4_SHIFT256_H64,
        ple_mxfp8_proj=True,
        ple_gpu_cache_bytes=SLQW4PLE_GPU_CACHE_BYTES,
        ple_effective_bytes=SLQW4PLE_TIER20_PLE_BYTES,
    )
    b2_q5_128k = compute_qwen4_8gb_budget("B2", qsa_indexer_mode="q5_d4_h64")
    require(b2_loop8["fits_8gib_64k"] and b2_loop8["sililoop_under_60mb"], "BUDGET_B2_LOOP", "B2+SiliLoop failed")
    require(b2_ple_d4["cpu_weights_bytes"] < budgets["B2"]["cpu_weights_bytes"], "BUDGET_PLE_OPT", "PLE-Opt did not slash RAM")
    require(b2_slqw4ple["fits_8gib_64k"] and b2_slqw4ple["cpu_weights_bytes"] < 7 * GIB, "BUDGET_SLQW4PLE", "SLQW4PLE failed")
    require(b2_q5_128k["fits_8gib_128k"], "BUDGET_Q5_128K", "Q5 D4+H64 must fit 128K in 8 GiB VRAM")

    # 3b. Verify SLQW4PLE shifted D4+(1/2)^4 256-pt ball, 64-bit ABI, 128-B header, & Q5 budgets
    d4_shift_proof = verify_d4_shifted_256_exact()
    slqw4ple_q5_summary = compute_slqw4ple_and_q5_b2_pro_summary()
    w64 = pack_slqw4_ple_descriptor(TIER_D4_SHIFT256_2B, 4095, CENTROID_DISABLED_ID, 12345)
    require(unpack_slqw4_ple_descriptor(w64) == (TIER_D4_SHIFT256_2B, 4095, CENTROID_DISABLED_ID, 12345), "ABI_RT", "64b ABI mismatch")
    ple_hdr_ok = PLEOptHeaderV4(
        ple_mode=PLE_MODE_CENTROID_RESIDUAL_TOKENPAGE,
        active_head_dim=128,
        ple_proj_dtype=PLE_PROJ_DTYPE_MXFP8_8P25BPW,
        indirection_flags=PLE_FLAG_HAS_GPU_NGRAM_HOT_CACHE | PLE_FLAG_HAS_TOKENPAGE_INDIRECTION | PLE_FLAG_GL_WHITENED,
        num_centroids=0,
        num_descriptors=248320,
        payload_bytes=SLQW4PLE_TIER20_PLE_BYTES,
    )
    require(PLEOptHeaderV4.from_bytes(ple_hdr_ok.to_bytes()) == ple_hdr_ok, "PLE_HDR_RT", "128B header mismatch")
    require(decide_slqw4ple_mode(min_eta_half=0.95, r2_adj=0.05)["enable_centroids"] is False, "PLE_GATE_REGB", "Reg-B must disable centroids")
    require(decide_slqw4ple_mode(min_eta_half=0.95, r2_adj=0.69)["enable_centroids"] is True, "PLE_GATE_REGA", "Reg-A must enable centroids")

    # 4. Pure-Python PostTrain-KN exact invariance
    w1 = [[rng.gauss(0.0, 1.0) * (10.0 if i == 0 else 0.1) for _ in range(12)] for i in range(8)]
    w2 = [[rng.gauss(0.0, 1.0) * (0.1 if k == 0 else 5.0) for k in range(8)] for _ in range(10)]
    kn = kempf_ness_diag_balance_py(w1, w2)
    require(kn["product_max_abs_err"] < 1e-12, "CPU_KN_ERR", f"err={kn['product_max_abs_err']}")
    require(kn["energy_after"] <= kn["energy_before"] + 1e-12, "CPU_KN_ENERGY", "KN must reduce energy")

    # 5. Monna 2^8 = 256 bijection + Hyst2MoECache256 + Kirchhoff conservation
    m8_vals = [monna8(e) for e in range(256)]
    require(len(set(m8_vals)) == 256, "MONNA8_BIJ", "monna8 not bijective")
    cache = Hyst2MoECache256(num_layers=4, num_experts=256, hot_cap_per_layer=184, expert_bytes=1024, hyst_threshold=2)
    for step in range(8):
        cache.access_experts(step % 4, [0, 1, 200, 201, 202, 203, 204, 205])
    k_rep = cache.verify_kirchhoff(fail_closed=True)
    require(k_rep.violations == 0 and cache.promotions > 0, "CACHE_HYST2_FAIL", f"promos={cache.promotions}")
    cache.reset_hyst2()
    require(cache.hits == 0 and cache.misses == 0 and cache.promotions == 0, "CACHE_RESET_FAIL", "reset failed")

    # 6. DetReduce-Core Fix A 0-ULP permutation invariance
    xs = [rng.gauss(0.0, 10.0) for _ in range(64)]
    s_ref = fix_a_tree_sum_py(xs)
    xs_rev = list(reversed(xs))
    xs_shuf = list(xs)
    rng.shuffle(xs_shuf)
    require(max_ulp_diff_fp32([s_ref], [fix_a_tree_sum_py(xs_rev)]) == 0, "FIX_A_REV_ULP", "rev ULP != 0")
    require(max_ulp_diff_fp32([s_ref], [fix_a_tree_sum_py(xs_shuf)]) == 0, "FIX_A_SHUF_ULP", "shuf ULP != 0")

    # 7. Depth-Jerk M_3 adaptive halt check
    halt_dec = evaluate_d3_m3_halt_py([1.0] * 8, [1.01] * 8, h_hist=[[1.0] * 8, [1.0] * 8, [1.0] * 8, [1.01] * 8], pass_idx=1)
    require(halt_dec["stable"] is True and halt_dec["should_halt"] is True, "HALT_M3_FAIL", str(halt_dec))

    # 8. .slqw v4 archive write -> verify -> R5 negative controls (9 fail-closed tamper tests)
    r5_codes: dict[str, str] = {}
    with tempfile.TemporaryDirectory(prefix="slqw4_cpu_") as tmpd:
        td = Path(tmpd)
        arch_d = Qwen4ArchConfig().to_int_dict()
        arch_p = td / "tiny_b2.slqw"
        raw_t = b_d4_20
        w_res = write_slqw4_archive(
            arch_p,
            sku="B2",
            flags=FLAG_KN_APPLIED | FLAG_DETREDUCE_FIX_A,
            arch=arch_d,
            routed_vram_experts=12,
            routed_cpu_experts=4,
            tensors_with_bytes=[
                (
                    {
                        "name": "model.language_model.layers.0.mlp.experts.down_proj",
                        "group": "moe_routed_experts",
                        "codec_id": CODEC_D4_4D4_H64,
                        "residency": RESIDENCY_GPU,
                        "shape": [1, 8, 8],
                        "sqnr_db": sqnr_d4_20,
                        "quant_rt_err": 0.0,
                    },
                    raw_t,
                )
            ],
        )
        v_ok = verify_slqw4_archive(arch_p)
        require(v_ok["verified"] is True and v_ok["archive_sha256"] == w_res["archive_sha256"], "ARCHIVE_OK_FAIL", "verify failed")

        # R5-1: Payload bit-flip rejected
        corrupt_p = td / "corrupt_payload.slqw"
        raw_arr = bytearray(arch_p.read_bytes())
        raw_arr[-1] ^= 0x01
        atomic_write_bytes_safe(corrupt_p, bytes(raw_arr))
        try:
            verify_slqw4_archive(corrupt_p)
            raise SiliQwen4Error("R5_MISSED", "payload bit-flip was not rejected")
        except SiliQwen4Error as exc:
            r5_codes["r5_payload_bitflip"] = exc.code

        # R5-2: Header bad version rejected
        bad_ver_p = td / "bad_ver.slqw"
        raw_arr = bytearray(arch_p.read_bytes())
        struct.pack_into("<I", raw_arr, 4, 3)
        atomic_write_bytes_safe(bad_ver_p, bytes(raw_arr))
        try:
            verify_slqw4_archive(bad_ver_p)
            raise SiliQwen4Error("R5_MISSED", "bad version not rejected")
        except SiliQwen4Error as exc:
            r5_codes["r5_bad_version"] = exc.code

        # R5-3: Symlink rejected
        sym_p = td / "sym.slqw"
        os.symlink(arch_p, sym_p)
        try:
            verify_slqw4_archive(sym_p)
            raise SiliQwen4Error("R5_MISSED", "symlink not rejected")
        except SiliQwen4Error as exc:
            r5_codes["r5_symlink"] = exc.code

        # R5-4: Truncated archive rejected
        trunc_p = td / "trunc.slqw"
        atomic_write_bytes_safe(trunc_p, arch_p.read_bytes()[:128])
        try:
            verify_slqw4_archive(trunc_p)
            raise SiliQwen4Error("R5_MISSED", "truncated file not rejected")
        except SiliQwen4Error as exc:
            r5_codes["r5_truncated"] = exc.code

        # R5-5..8: Strict JSON negative controls (dup key, NaN, -0.0, 1e-999 underflow, CRLF)
        for label, bad_raw in (
            ("r5_json_dup_key", b'{"a":1,"a":2}'),
            ("r5_json_nan", b'{"a":NaN}'),
            ("r5_json_neg_zero", b'{"a":-0.0}'),
            ("r5_json_underflow", b'{"a":1e-999}'),
            ("r5_json_crlf", b'{"a":1}\r\n'),
        ):
            try:
                load_json_strict_bytes(bad_raw, label=label)
                raise SiliQwen4Error("R5_MISSED", f"{label} not rejected")
            except SiliQwen4Error as exc:
                r5_codes[label] = exc.code

    require(len(r5_codes) == 9, "R5_COUNT", f"expected 9 R5 controls, got {len(r5_codes)}")
    return {
        "mode": "cpu_selftest",
        "primary_flagship_sku": PRIMARY_FLAGSHIP_SKU,
        "torch_imported": "torch" in sys.modules,
        "d4_proof": d4_proof,
        "codec_sqnr_db": {
            "d4_4d4star_h64": round(sqnr_d4_15, 4),
            "d4_4d4_h64": round(sqnr_d4_20, 4),
            "e8_h64": round(sqnr_e8, 4),
        },
        "kn_max_abs_err": round(kn["product_max_abs_err"], 15),
        "budgets_8gb": {
            sku: {
                "gpu_weights_bytes": b["gpu_weights_bytes"],
                "gpu_weights_gib": b["gpu_weights_gib"],
                "vram_total_64k_gib": b["vram_total_64k_gib"],
                "cpu_weights_gib": b["cpu_weights_gib"],
                "fits_8gib_64k": b["fits_8gib_64k"],
            }
            for sku, b in budgets.items()
        },
        "ple_opt_d4_ram_gib": b2_ple_d4["cpu_weights_gib"],
        "d4_shifted_256_proof": d4_shift_proof,
        "slqw4ple_and_q5_summary": slqw4ple_q5_summary,
        "r5_negative_controls": r5_codes,
        "overall_pass": True,
    }


def run_torch_selftest() -> dict[str, Any]:
    """End-to-end $0 CPU mock PyTorch selftest (4L 3:1 GDN+QSA, 4-stream HC, 16E top-2 MoE, CPU-PLE, strict=True)."""
    import torch
    import torch.nn.functional as F

    # Guardrail: strictly CPU-only mock selftest
    cfg = Qwen4ArchConfig()
    # 1. Construct faithful tiny mock Qwen4-35B-A3B in FP64 to prove exact PostTrain-KN Delta f_0 < 1e-12!
    model_f64 = build_qwen4_text_model(cfg, dtype=torch.float64)
    init_qwen4_model_deterministic(model_f64, seed=20261204)
    model_f64.eval()

    # Calibration / test prompt IDs (deliberately include out-of-range id to verify ids % mock_vocab clamp!)
    prompt_raw = torch.tensor([[1, 17, 42, 99, 300, 7]], dtype=torch.int64)
    with torch.no_grad():
        logits_before, _ = model_f64(prompt_raw, nvfp4_kv=False, deterministic_fix_a=False)

    sd_f64 = {k: v.clone() for k, v in model_f64.state_dict().items()}
    kn_info = apply_qwen4_posttrain_kn_torch(sd_f64, cfg, ple_gl_whiten=True)
    model_f64.load_state_dict(sd_f64, strict=True)
    with torch.no_grad():
        logits_after, _ = model_f64(prompt_raw, nvfp4_kv=False, deterministic_fix_a=False)

    kn_delta_f0 = float((logits_before - logits_after).abs().amax().item())
    require(kn_delta_f0 < 1e-12, "KN_DELTA_F0_FAIL", f"PostTrain-KN Delta f_0={kn_delta_f0:.3e} >= 1e-12")

    # Record Zipf expert histograms on mock calibration batch
    expert_hists = [[0] * cfg.num_experts for _ in range(cfg.num_layers)]
    model_f32 = build_qwen4_text_model(cfg, dtype=torch.float32)
    sd_f32 = {k: (v.to(torch.float32) if v.is_floating_point() else v.clone()) for k, v in sd_f64.items()}
    model_f32.load_state_dict(sd_f32, strict=True)
    model_f32.eval()

    cal_batch = torch.tensor([[1, 5, 11, 23, 37, 53, 71, 89]], dtype=torch.int64)
    with torch.no_grad():
        teacher_logits, _ = model_f32(cal_batch, expert_hists=expert_hists, nvfp4_kv=False)
    zipf_orders = [
        sorted(range(cfg.num_experts), key=lambda e, h=hist: (-h[e], e))
        for hist in expert_hists
    ]

    # Compute teacher NLL & PPL on held-out mock prompt
    eval_ids = torch.tensor([[1, 13, 29, 47, 61, 83, 101, 127]], dtype=torch.int64)
    with torch.no_grad():
        t_eval_logits, _ = model_f32(eval_ids, nvfp4_kv=True, deterministic_fix_a=True)
    targets = eval_ids[:, 1:] % cfg.vocab_size
    teacher_nll = float(
        F.cross_entropy(t_eval_logits[:, :-1, :].reshape(-1, cfg.vocab_size), targets.reshape(-1)).item()
    )

    sku_reports: dict[str, Any] = {}
    with tempfile.TemporaryDirectory(prefix="slqw4_torch_") as tmpd:
        td = Path(tmpd)
        # Pack & verify PRIMARY B2 Pro + B1 Pure + B2-Max + B2 with PLE-Opt Token-Major Zipf D4 hook!
        run_specs = [
            ("B2", PLEOptConfig(layout=PLE_LAYOUT_SHARDED, codec_name="e8_ple_offline", gl_whiten=True), "b2_pro"),
            ("B1", PLEOptConfig(layout=PLE_LAYOUT_SHARDED, codec_name="e8_ple_offline", gl_whiten=True), "b1_pure"),
            ("B2-Max", PLEOptConfig(layout=PLE_LAYOUT_SHARDED, codec_name="e8_ple_offline", gl_whiten=True), "b2_max"),
            (
                "B2",
                PLEOptConfig(
                    layout=PLE_LAYOUT_CENTROID_TOKENPAGE,
                    codec_name="d4_shift256_h64",
                    gl_whiten=True,
                    mxfp8_ple_proj=True,
                    ple_mode=PLE_MODE_CENTROID_RESIDUAL_TOKENPAGE,
                    hot_gpu_rows=32,
                    gpu_hot_bi_slots=64,
                    gpu_hot_tri_slots=64,
                    gpu_hot_uni_slots=32,
                ),
                "b2_ple_opt",
            ),
        ]

        for sku, p_opt, tag in run_specs:
            s_dir = td / tag
            pack_out = pack_state_dict_to_slqw4(
                sd_f32,
                cfg,
                s_dir,
                sku=sku,
                kn_info=kn_info,
                zipf_hot_orders=zipf_orders,
                ple_opt=p_opt,
                enable_sililoop_flag=False,
                detreduce_verified_flag=True,
                tokens_processed=int(cal_batch.numel()),
            )
            arch_p = Path(pack_out["archive_path"])
            verd_p = Path(pack_out["verdict_path"])

            # Reload with strict=True via runtime (pre-load --verify runs automatically!)
            rt = SiliQwen4Runtime.from_archive(
                arch_p,
                verdict_path=verd_p,
                device="cpu",
                deterministic_fix_a=True,
                enable_sililoop=False,
            )
            # Held-out NLL & top-32 KL vs teacher
            rt.reset_state()
            q_eval_logits, _ = rt.forward_logits(eval_ids, use_cache=False, nvfp4_kv=True)
            q_nll = float(
                F.cross_entropy(q_eval_logits[:, :-1, :].reshape(-1, cfg.vocab_size), targets.reshape(-1)).item()
            )
            t_p = F.softmax(t_eval_logits[:, :-1, :].to(torch.float64), dim=-1)
            q_lp = F.log_softmax(q_eval_logits[:, :-1, :].to(torch.float64), dim=-1)
            t_lp = F.log_softmax(t_eval_logits[:, :-1, :].to(torch.float64), dim=-1)
            kl_div = float((t_p * (t_lp - q_lp)).sum(dim=-1).mean().item())

            # Multi-token autoregressive prompt + KV/GDN cache check + DetReduce Fix A 2x bit-exact check
            gen_1 = rt.generate_greedy([1, 13, 29, 47], max_new_tokens=4, nvfp4_kv=True)
            gen_2 = rt.generate_greedy([1, 13, 29, 47], max_new_tokens=4, nvfp4_kv=True)
            require(
                gen_1["generated_ids"] == gen_2["generated_ids"]
                and gen_1["step_logits_sha256"] == gen_2["step_logits_sha256"],
                "DETREDUCE_GREEDY_DRIFT",
                f"{tag}: repeated deterministic decode differed",
            )
            require(gen_1["nvml_telemetry"]["nvml_available"] is False, "CPU_NVML_MUST_BE_FALSE", tag)
            require(gen_1["nvml_telemetry"]["energy_disclaimer"] == ENERGY_DISCLAIMER, "NVML_DISCLAIMER", tag)

            # Verify KV + GDN incremental cache parity (prefill+step == full forward when nvfp4_kv=False)
            rt.reset_state()
            seq_full = torch.tensor([[1, 13, 29, 47, 61]], dtype=torch.int64)
            full_l, _ = rt.forward_logits(seq_full, use_cache=False, nvfp4_kv=False)
            rt.reset_state()
            _, _ = rt.forward_logits(seq_full[:, :4], use_cache=True, nvfp4_kv=False)
            step_l, _ = rt.forward_logits(seq_full[:, 4:5], use_cache=True, nvfp4_kv=False)
            kv_gdn_cache_err = float((full_l[:, 4:5, :] - step_l).abs().amax().item())
            require(kv_gdn_cache_err < 1e-4, "KV_GDN_CACHE_PARITY", f"{tag}: err={kv_gdn_cache_err:.3e}")

            # Verify SiliLoop toggle + Read-Only Shadow-GDN AND pluggable QSA indexer upgrade on primary B2 archive
            loop_check: dict[str, Any] = {"tested": False}
            qsa_opt_check: dict[str, Any] = {"tested": False}
            if tag == "b2_pro":
                rt_loop = SiliQwen4Runtime.from_archive(
                    arch_p,
                    verdict_path=verd_p,
                    device="cpu",
                    deterministic_fix_a=True,
                    enable_sililoop=True,
                    sililoop_cfg=SiliLoopV4Config(enabled=True, core_start=1, core_end=3, max_passes=2, lora_rank=16),
                )
                gen_loop = rt_loop.generate_greedy([1, 13, 29, 47], max_new_tokens=3, nvfp4_kv=True)
                require(gen_loop["sililoop"]["enabled"] is True, "SILILOOP_NOT_ENABLED", "SiliLoop did not run")
                # Verify Shadow-GDN committed exact QSA KV sequence length (4 prefill + 2 decode = 6, NOT doubled by K=2!)
                qsa_kv_len = int(rt_loop.caches[3]["k"].shape[1])
                require(qsa_kv_len == 6, "SILILOOP_KV_LEAK", f"expected KV len 6, got {qsa_kv_len}")
                # Test atomic 2-phase adapter update rejects NaN without corrupting weights
                ad0 = rt_loop.sililoop_adapters[1]
                bad_a = torch.full_like(ad0.lora_a, float("nan"))
                nan_rejected = False
                try:
                    ad0.update_slices_atomic(bad_a, ad0.lora_b, ad0.alpha)
                except SiliQwen4Error:
                    nan_rejected = True
                require(nan_rejected and bool(torch.isfinite(ad0.lora_a).all().item()), "LORA_ATOMIC_NAN", "NaN not rejected")
                loop_check = {
                    "tested": True,
                    "passes_executed": gen_loop["sililoop"]["passes_executed"],
                    "qsa_kv_len_exact": qsa_kv_len,
                    "atomic_nan_rejected": nan_rejected,
                }

                # Pluggable QSA MQA indexer check: legacy D4+H64 + full Q5 Block-4 Hadamard Fix A + Pre-RoPE D3-EMA
                rt_qsa = SiliQwen4Runtime.from_archive(
                    arch_p,
                    verdict_path=verd_p,
                    device="cpu",
                    deterministic_fix_a=True,
                    enable_sililoop=False,
                    qsa_indexer_cfg=QSAIndexerConfig(
                        key_mode="d4_h64",
                        deterministic_topk_fix_a=True,
                        query_jerk_refresh_thresh=10.0,
                        top_k_budget=4,
                    ),
                )
                gen_qsa_1 = rt_qsa.generate_greedy([1, 13, 29, 47], max_new_tokens=6, nvfp4_kv=True)
                gen_qsa_2 = rt_qsa.generate_greedy([1, 13, 29, 47], max_new_tokens=6, nvfp4_kv=True)
                require(
                    gen_qsa_1["step_logits_sha256"] == gen_qsa_2["step_logits_sha256"],
                    "QSA_OPT_DET_DRIFT",
                    "pluggable QSA indexer decode not bit-identical",
                )
                q_stats = gen_qsa_1["qsa_indexer_stats"]
                require(q_stats is not None and q_stats["scan_cache_hits"] >= 1, "QSA_JERK_CACHE", str(q_stats))

                # Full Q5 zero-retrain drop-in check (Block-4 D4+H64 + Hadamard Fix A 0-ULP + Pre-RoPE D3-EMA)
                rt_q5 = SiliQwen4Runtime.from_archive(
                    arch_p,
                    verdict_path=verd_p,
                    device="cpu",
                    deterministic_fix_a=True,
                    enable_sililoop=False,
                    qsa_indexer_cfg=QSAIndexerConfig.q5_dropin_d4(hard_topk_blocks=2, d3_norm_kappa=5.0),
                )
                gen_q5_1 = rt_q5.generate_greedy([1, 5, 9, 13, 17, 21, 25, 29, 33, 37, 41, 45], max_new_tokens=6, nvfp4_kv=True)
                gen_q5_2 = rt_q5.generate_greedy([1, 5, 9, 13, 17, 21, 25, 29, 33, 37, 41, 45], max_new_tokens=6, nvfp4_kv=True)
                require(
                    gen_q5_1["step_logits_sha256"] == gen_q5_2["step_logits_sha256"],
                    "QSA_Q5_DET_DRIFT",
                    "Q5 Block-4 QSA decode not bit-identical",
                )
                q5_stats = gen_q5_1["qsa_indexer_stats"]
                require(
                    q5_stats is not None and q5_stats["q5_block4"] is True and q5_stats["blocks_compressed"] >= 3,
                    "QSA_Q5_BLOCK4",
                    str(q5_stats),
                )
                # Verify Fix A Hadamard-domain 0-ULP invariance across split-K & head-order permutations
                gq_gen = torch.Generator().manual_seed(777)
                qh_t = torch.randn(4, 32, generator=gq_gen, dtype=torch.float32)
                kb_t = torch.randn(12, 32, generator=gq_gen, dtype=torch.float32)
                i64_a, f32_a, tk_a = qsa_fix_a_hadamard_scores_torch(qh_t, kb_t, k_topk=4, n_splits=1)
                i64_b, f32_b, tk_b = qsa_fix_a_hadamard_scores_torch(
                    qh_t, kb_t, k_topk=4, n_splits=4, split_order=(3, 1, 0, 2), head_order=(2, 0, 3, 1)
                )
                require(bool(torch.equal(i64_a, i64_b)) and bool(torch.equal(f32_a, f32_b)) and tk_a == tk_b, "QSA_Q5_SPLITK_ULP", "0-ULP split-K drift")
                qsa_opt_check = {
                    "tested": True,
                    "key_mode": q_stats["key_mode"],
                    "scan_refreshes": q_stats["scan_refreshes"],
                    "scan_cache_hits": q_stats["scan_cache_hits"],
                    "det_0ulp_parity": True,
                    "q5_block4_tested": True,
                    "q5_blocks_compressed": q5_stats["blocks_compressed"],
                    "q5_scan_cache_hits": q5_stats["scan_cache_hits"],
                    "q5_splitk_0ulp_exact": True,
                }

            sku_reports[tag] = {
                "sku": sku,
                "ple_layout": p_opt.layout,
                "ple_codec": p_opt.codec_name,
                "archive_sha256": pack_out["archive_sha256"],
                "archive_bytes": pack_out["archive_bytes"],
                "effective_bpw": pack_out["verdict"]["effective_bpw"],
                "max_lattice_rt_err": pack_out["verdict"]["max_lattice_rt_err"],
                "mean_sqnr_db_routed": pack_out["verdict"]["mean_sqnr_db_by_group"]["moe_routed_experts"],
                "mean_sqnr_db_ple": pack_out["verdict"]["mean_sqnr_db_by_group"]["ple_ngram_table"],
                "teacher_nll": round(teacher_nll, 6),
                "quant_nll": round(q_nll, 6),
                "delta_nll": round(q_nll - teacher_nll, 6),
                "kl_div": round(kl_div, 6),
                "kv_gdn_cache_max_err": round(kv_gdn_cache_err, 8),
                "detreduce_greedy_sha0": gen_1["step_logits_sha256"][0],
                "kirchhoff_violations": gen_1["moe_cache_stats"]["kirchhoff_violations"],
                "sililoop_check": loop_check,
                "qsa_indexer_opt_check": qsa_opt_check,
            }

    # Verify DetReduce Fix A PyTorch 0-ULP invariance across tensor permutation
    t_vec = torch.randn(4, 16, 64, generator=torch.Generator().manual_seed(99), dtype=torch.float32)
    s_fwd = fix_a_sum_torch(t_vec, dim=1)
    s_rev = fix_a_sum_torch(torch.flip(t_vec, dims=[1]), dim=1)
    require(bool(torch.equal(s_fwd, s_rev)), "FIX_A_TORCH_PERM_FAIL", "PyTorch Fix A permutation mismatch")

    del model_f64, model_f32, sd_f64, sd_f32
    gc.collect()

    return {
        "mode": "torch_selftest",
        "primary_flagship_sku": PRIMARY_FLAGSHIP_SKU,
        "kn_delta_f0": float(f"{kn_delta_f0:.3e}"),
        "kn_dofs_g_diag": kn_info["dofs_g_diag"],
        "kn_dofs_g_ple": kn_info["dofs_g_ple"],
        "detreduce_torch_perm_exact": True,
        "skus": sku_reports,
        "overall_pass": True,
    }


def _cli_main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="SiliQwen-4 BANKAI (.slqw v4) Quantizer & Packer CLI")
    parser.add_argument("--cpu-selftest", action="store_true", help="Run pure-stdlib CPU selftest (3x -I bit-exact)")
    parser.add_argument("--torch-selftest", action="store_true", help="Run $0 CPU mock PyTorch end-to-end selftest")
    parser.add_argument("--verify", type=Path, default=None, help="Pre-load verify a .slqw v4 archive")
    parser.add_argument("--verdict", type=Path, default=None, help="Optional STAGE1_VERDICT.json for --verify")
    parser.add_argument("--pack-hf", type=Path, default=None, help="Stream-pack a real HF Qwen4 checkpoint dir")
    parser.add_argument("--out", type=Path, default=None, help="Output directory for --pack-hf")
    parser.add_argument("--sku", type=str, default=PRIMARY_FLAGSHIP_SKU, choices=("B1", "B2", "B2-Max"), help="Target 8 GiB SKU (default: B2 primary flagship)")
    parser.add_argument("--ple-layout", type=str, default=PLE_LAYOUT_SHARDED, choices=PLE_VALID_LAYOUTS, help="PLE layout hook")
    parser.add_argument("--ple-codec", type=str, default="e8_ple_offline", choices=("e8_ple_offline", "d4_4d4_h64", "d4_4d4star_h64", "d4_shift256_h64"), help="PLE codec hook")
    parser.add_argument("--ple-mode", type=int, default=PLE_MODE_FULLRANK_GL_ZIPF, choices=PLE_VALID_MODES, help="SLQW4PLE mode (0=fullrank, 1=lowrank, 2=centroid-residual)")
    parser.add_argument("--ple-mxfp8-proj", action="store_true", help="Protect ple.key_proj/value_proj at MXFP8 8.25 bpw (+10.31 MiB)")
    parser.add_argument("--ple-diagnostic-json", type=Path, default=None, help="Optional real_qwen4_ple_diagnostic.json from Step-1 Brev probe")
    parser.add_argument("--qsa-indexer-mode", type=str, default="q5_d4_h64", choices=("fp8", "d4_h64", "e8_h64", "q5_d4_h64", "q5_e8_h64"), help="QSA indexer runtime mode recorded in archive manifest")
    parser.add_argument("--no-ple-gl-whiten", action="store_true", help="Use diagonal KN*H_d instead of GL(d) SPD whitening on PLE")
    parser.add_argument("--ple-hot-gpu-rows", type=int, default=0, help="Hot Zipf PLE rows pinned to GPU VRAM")
    parser.add_argument("--device", type=str, default="cpu", help="Compute device for --pack-hf (cpu or cuda:0)")
    args = parser.parse_args(argv)

    if args.cpu_selftest:
        res = run_cpu_selftest()
        sys.stdout.write(canonical_json_bytes(res).decode("utf-8") + "\n")
        return 0

    if args.torch_selftest:
        res = run_torch_selftest()
        sys.stdout.write(canonical_json_bytes(res).decode("utf-8") + "\n")
        return 0

    if args.verify is not None:
        vinfo = verify_slqw4_archive(args.verify, verdict_path=args.verdict)
        out = {k: v for k, v in vinfo.items() if k not in ("manifest", "header")}
        sys.stdout.write(canonical_json_bytes(out).decode("utf-8") + "\n")
        return 0

    if args.pack_hf is not None:
        require(args.out is not None, "MISSING_OUT", "--out is required with --pack-hf")
        p_opt = PLEOptConfig(
            layout=args.ple_layout,
            codec_name=args.ple_codec,
            gl_whiten=not args.no_ple_gl_whiten,
            hot_gpu_rows=args.ple_hot_gpu_rows,
            ple_mode=args.ple_mode,
            mxfp8_ple_proj=bool(args.ple_mxfp8_proj),
        )
        res = stream_pack_hf_checkpoint(
            args.pack_hf,
            args.out,
            sku=args.sku,
            ple_opt=p_opt,
            ple_diagnostic_json=args.ple_diagnostic_json,
            qsa_indexer_mode=args.qsa_indexer_mode,
            device=args.device,
        )
        out = {k: v for k, v in res.items() if k not in ("verdict", "verify")}
        sys.stdout.write(canonical_json_bytes(out).decode("utf-8") + "\n")
        return 0

    parser.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(_cli_main())
