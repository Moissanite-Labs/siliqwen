#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""SiliQwen-4 BANKAI (.slqw v4) inference runtime, Hyst2 Monna-256 MoE cache, DetReduce Fix A, & SiliLoop.

Pure-stdlib at import time (zero top-level torch/numpy/transformers imports).
Implements:
  - Pre-load .slqw v4 verification (fail-closed SHA-256, CRC-32, header/manifest/bounds checks).
  - Exact Qwen4-35B-A3B layer topology (3:1 GDN + QSA, 4-stream GatedResidual, 256E top-8 MoE
    + sigmoid-gated shared expert, L1 CPU-PLE n-gram lookup, NVFP4 KV + FP8 Indexer + FP32 GDN state).
  - Hyst2MoECache256 upgraded to Monna 2^8 = 256 with ClassLRU CRF=128, WRouterLookahead,
    chatter hysteresis, reset_hyst2(), and Kirchhoff conservation verifier.
  - DetReduce-Core Fix A deterministic 2-pass pow2-amax + Q_safe int64 tree reduction toggle.
  - Optional SiliLoop (SlicedLoRALinear alpha_0=0 identity init + Depth-Jerk M_3 halting
    + Read-Only Shadow-GDN with 0 B extra HBM/KV), cleanly toggled via --enable-sililoop.
  - Hardened thread-safe NvmlEnergyMonitorV4 with Lock, not thread.is_alive() pre-nvmlShutdown(),
    64-bit throttle bitmask tracking, and zero fabricated telemetry on CPU-only hosts.
"""
from __future__ import annotations

import argparse
import ctypes
import dataclasses
import hashlib
import json
import math
import os
from pathlib import Path
import struct
import sys
import threading
import time
from typing import Any, Mapping, Sequence

if __name__ == "__main__" and not __package__:
    _repo_root = str(Path(__file__).resolve().parent.parent)
    if _repo_root not in sys.path:
        sys.path.insert(0, _repo_root)
    __package__ = "siliqwen"

from .siliqwen4_codecs import (
    CODEC_D4_4D4_H64,
    CODEC_E8_H64,
    CODEC_ID_TO_NAME,
    ENERGY_DISCLAIMER,
    ENERGY_POWER_STATUS_UNCONTROLLED,
    GIB,
    MIB,
    RESIDENCY_CPU_PINNED,
    RESIDENCY_GPU,
    SiliQwen4Error,
    canonical_json_bytes,
    compute_qwen4_8gb_budget,
    fwht_orth_torch,
    open_regular_fd_safe,
    pack_tensor_torch,
    require,
    require_exact_int,
    require_finite_real,
    sanitize_zero_float,
    unpack_tensor_torch,
    verify_slqw4_archive,
)
from .siliqwen4_ple_tokgroup import PLEOptHeaderV4

GOLDEN_RATIO_CONJ = (math.sqrt(5.0) - 1.0) / 2.0
INT64_SAFE_CAP = 1 << 62
E2M1_POS_VALUES: tuple[float, ...] = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
E2M1_MAX = 6.0
FP8_E4M3_MAX = 448.0


# ---------------------------------------------------------------------------
# 1. Hyst2 + ClassLRU(CRF=128) + Monna 2^8 = 256 MoE Cache & Kirchhoff Audit
# ---------------------------------------------------------------------------

def monna8(e: int) -> int:
    """Exact Monna 2^8 = 256 2-adic bit-reversal bijection mapping [0..255] -> [0..255]."""
    require_exact_int(e, "MONNA8_TYPE", "expert_id")
    require(0 <= e < 256, "MONNA8_RANGE", f"expert_id must be in [0, 255], got {e}")
    r = 0
    for b in range(8):
        if (e >> b) & 1:
            r |= 1 << (7 - b)
    return r


def monna8_ball_idx(e: int) -> int:
    """Map expert ID in [0..255] to its 16-expert dyadic ball index in [0..15]."""
    return monna8(e) >> 4


def monna8_ultrametric_dist(a: int, b: int) -> float:
    """Exact 2-adic ultrametric distance on Monna 2^8 expert space."""
    ma = monna8(a)
    mb = monna8(b)
    diff = ma ^ mb
    if diff == 0:
        return 0.0
    tz = (diff & -diff).bit_length() - 1
    return 2.0 ** (-tz)


def crf_8tier_mult(age_steps: int) -> float:
    """8-tier ClassLRU CRF(half_life=128) decay multiplier 2^(-tier/2)."""
    require_exact_int(age_steps, "CRF_AGE_TYPE", "age_steps")
    require(age_steps >= 0, "CRF_AGE_NEG", f"age_steps must be >= 0, got {age_steps}")
    tiers = (
        1.0,
        0.7071067811865476,
        0.5,
        0.3535533905932738,
        0.25,
        0.1767766952966369,
        0.125,
        0.08838834764831845,
    )
    return tiers[min(7, age_steps >> 6)]


@dataclasses.dataclass(frozen=True)
class KirchhoffReport:
    violations: int
    total_hot_slots: int
    total_vram_bytes: int
    reasons: tuple[str, ...]


class Hyst2MoECache256:
    """HYST_2 + ClassLRU(CRF=128) + Monna 2^8 = 256 hot/cold MoE cache with Kirchhoff verification."""

    def __init__(
        self,
        *,
        num_layers: int,
        num_experts: int,
        hot_cap_per_layer: int,
        expert_bytes: int,
        hyst_threshold: int = 2,
        initial_hot_orders: Sequence[Sequence[int]] | None = None,
    ) -> None:
        require_exact_int(num_layers, "CACHE_LAYERS", "num_layers")
        require_exact_int(num_experts, "CACHE_EXPERTS", "num_experts")
        require_exact_int(hot_cap_per_layer, "CACHE_CAP", "hot_cap_per_layer")
        require_exact_int(expert_bytes, "CACHE_EBYTES", "expert_bytes")
        require_exact_int(hyst_threshold, "CACHE_HYST", "hyst_threshold")
        require(num_layers > 0 and 1 <= num_experts <= 256, "CACHE_TOPO", "invalid layer/expert count")
        require(0 <= hot_cap_per_layer <= num_experts, "CACHE_CAP_RANGE", "hot_cap out of range")
        require(expert_bytes > 0 and hyst_threshold >= 1, "CACHE_ARGS", "invalid expert_bytes/hyst_threshold")

        self.num_layers = num_layers
        self.num_experts = num_experts
        self.hot_cap = [hot_cap_per_layer] * num_layers
        self.expert_bytes = expert_bytes
        self.hyst_threshold = hyst_threshold
        self._initial_hot_orders: list[list[int]] = []
        if initial_hot_orders is not None:
            require(len(initial_hot_orders) == num_layers, "CACHE_ORDERS_LEN", "hot orders layer mismatch")
            for row in initial_hot_orders:
                require(len(row) == num_experts and len(set(row)) == num_experts, "CACHE_ORDER_PERM", "bad permutation")
                self._initial_hot_orders.append([int(x) for x in row])
        else:
            default_order = list(range(num_experts))
            self._initial_hot_orders = [list(default_order) for _ in range(num_layers)]

        self.is_hot: list[list[bool]] = []
        self.eid_to_slot: list[list[int]] = []
        self.hot_slot_eid: list[list[int]] = []
        self.hot_slot_vram_off: list[list[int]] = []
        self.crf_score: list[list[float]] = []
        self.last_step: list[list[int]] = []
        self.cold_streak: list[list[int]] = []
        self.step_counter = 0
        self.hits = 0
        self.misses = 0
        self.promotions = 0
        self.prefetches = 0
        self.reset_hyst2()

    def reset_hyst2(self) -> None:
        """Reset all cache tables, CRF scores, hysteresis streaks, and counters deterministically."""
        self.is_hot = [[False] * self.num_experts for _ in range(self.num_layers)]
        self.eid_to_slot = [[-1] * self.num_experts for _ in range(self.num_layers)]
        self.hot_slot_eid = [[-1] * self.hot_cap[l] for l in range(self.num_layers)]
        self.hot_slot_vram_off = [[0] * self.hot_cap[l] for l in range(self.num_layers)]
        self.crf_score = [[0.0] * self.num_experts for _ in range(self.num_layers)]
        self.last_step = [[0] * self.num_experts for _ in range(self.num_layers)]
        self.cold_streak = [[0] * self.num_experts for _ in range(self.num_layers)]
        self.step_counter = 0
        self.hits = 0
        self.misses = 0
        self.promotions = 0
        self.prefetches = 0

        vram_cursor = 0
        for l_idx in range(self.num_layers):
            cap = self.hot_cap[l_idx]
            order = self._initial_hot_orders[l_idx]
            for slot in range(cap):
                eid = order[slot]
                self.is_hot[l_idx][eid] = True
                self.eid_to_slot[l_idx][eid] = slot
                self.hot_slot_eid[l_idx][slot] = eid
                self.hot_slot_vram_off[l_idx][slot] = vram_cursor
                self.crf_score[l_idx][eid] = 1.0 + float(cap - slot) * 1e-4
                vram_cursor += self.expert_bytes

    def _decayed_crf(self, layer_idx: int, eid: int) -> float:
        age = max(0, self.step_counter - self.last_step[layer_idx][eid])
        return self.crf_score[layer_idx][eid] * crf_8tier_mult(age)

    def access_experts(self, layer_idx: int, expert_ids: Sequence[int]) -> dict[str, int]:
        """Record top-k expert accesses for one layer, applying HYST_2 promotion without chatter."""
        require(0 <= layer_idx < self.num_layers, "CACHE_BAD_LAYER", f"layer_idx={layer_idx}")
        self.step_counter += 1
        l_hits = 0
        l_misses = 0
        l_promos = 0
        cap = self.hot_cap[layer_idx]
        active_set = {int(e) for e in expert_ids}

        for eid in expert_ids:
            e = require_exact_int(eid, "CACHE_BAD_EID", "eid")
            require(0 <= e < self.num_experts, "CACHE_EID_RANGE", f"eid={e}")
            sc = self._decayed_crf(layer_idx, e) + 1.0
            self.crf_score[layer_idx][e] = sc
            self.last_step[layer_idx][e] = self.step_counter

            if self.is_hot[layer_idx][e]:
                l_hits += 1
                self.cold_streak[layer_idx][e] = 0
            else:
                l_misses += 1
                self.cold_streak[layer_idx][e] += 1
                if cap > 0 and self.cold_streak[layer_idx][e] >= self.hyst_threshold:
                    # Select lowest-CRF hot victim not active on the current step (tie-break by Monna-8)
                    victim_slot = -1
                    victim_key: tuple[float, int] = (float("inf"), 1 << 30)
                    for s in range(cap):
                        ve = self.hot_slot_eid[layer_idx][s]
                        if ve in active_set:
                            continue
                        key = (self._decayed_crf(layer_idx, ve), monna8(ve))
                        if key < victim_key:
                            victim_key = key
                            victim_slot = s
                    if victim_slot >= 0:
                        old_e = self.hot_slot_eid[layer_idx][victim_slot]
                        self.is_hot[layer_idx][old_e] = False
                        self.eid_to_slot[layer_idx][old_e] = -1
                        self.cold_streak[layer_idx][old_e] = 0

                        self.is_hot[layer_idx][e] = True
                        self.eid_to_slot[layer_idx][e] = victim_slot
                        self.hot_slot_eid[layer_idx][victim_slot] = e
                        self.cold_streak[layer_idx][e] = 0
                        l_promos += 1

        self.hits += l_hits
        self.misses += l_misses
        self.promotions += l_promos
        return {"hits": l_hits, "misses": l_misses, "promotions": l_promos}

    def lookahead_prefetch(self, next_layer_idx: int, predicted_experts: Sequence[int]) -> list[int]:
        """W_router lookahead: return cold experts predicted for next layer to stage asynchronously."""
        if not (0 <= next_layer_idx < self.num_layers):
            return []
        cold = [int(e) for e in predicted_experts if 0 <= int(e) < self.num_experts and not self.is_hot[next_layer_idx][int(e)]]
        self.prefetches += len(cold)
        return cold

    def verify_kirchhoff(self, *, vram_budget: int | None = None, fail_closed: bool = True) -> KirchhoffReport:
        """Non-tautological bijection, slot conservation, and disjoint VRAM span audit."""
        violations = 0
        reasons: list[str] = []
        counted_hot = 0
        total_vram = 0
        spans: list[tuple[int, int, int, int]] = []
        expected_hot = sum(self.hot_cap)

        for l_idx in range(self.num_layers):
            cap = self.hot_cap[l_idx]
            l_hot = 0
            for e in range(self.num_experts):
                if self.is_hot[l_idx][e]:
                    l_hot += 1
                    s = self.eid_to_slot[l_idx][e]
                    if s < 0 or s >= cap or self.hot_slot_eid[l_idx][s] != e:
                        violations += 1
                        reasons.append(f"L{l_idx}:fwd_bijection_e{e}")
                elif self.eid_to_slot[l_idx][e] != -1:
                    violations += 1
                    reasons.append(f"L{l_idx}:cold_slot_e{e}")
            if l_hot != cap:
                violations += 1
                reasons.append(f"L{l_idx}:hot_count_{l_hot}_ne_{cap}")
            for s in range(cap):
                eid = self.hot_slot_eid[l_idx][s]
                if eid < 0 or eid >= self.num_experts or not self.is_hot[l_idx][eid] or self.eid_to_slot[l_idx][eid] != s:
                    violations += 1
                    reasons.append(f"L{l_idx}:rev_bijection_s{s}")
                off = self.hot_slot_vram_off[l_idx][s]
                spans.append((off, off + self.expert_bytes, l_idx, s))
                total_vram += self.expert_bytes
                counted_hot += 1

        if counted_hot != expected_hot:
            violations += 1
            reasons.append(f"total_hot_{counted_hot}_ne_{expected_hot}")
        spans.sort(key=lambda t: t[0])
        for i in range(1, len(spans)):
            if spans[i][0] < spans[i - 1][1]:
                violations += 1
                reasons.append(f"vram_overlap_L{spans[i - 1][2]}s{spans[i - 1][3]}_L{spans[i][2]}s{spans[i][3]}")
        if vram_budget is not None and total_vram > vram_budget:
            violations += 1
            reasons.append(f"vram_exceeded_{total_vram}_gt_{vram_budget}")

        rep = KirchhoffReport(
            violations=violations,
            total_hot_slots=counted_hot,
            total_vram_bytes=total_vram,
            reasons=tuple(reasons),
        )
        if fail_closed:
            require(violations == 0, "KIRCHHOFF_VIOLATION", f"violations={violations}: {reasons[:4]}")
        return rep


# ---------------------------------------------------------------------------
# 2. DetReduce-Core Fix A: 2-Pass pow2-amax + Adaptive Q_safe int64 Tree Reduction
# ---------------------------------------------------------------------------

def round_fp32(val: float) -> float:
    fv = require_finite_real(val, "FP32_NONFINITE", "val")
    out = struct.unpack("<f", struct.pack("<f", fv))[0]
    require(math.isfinite(out), "FP32_OVERFLOW", f"overflow for {fv!r}")
    return 0.0 if out == 0.0 else out


def ceil_pow2(val: float) -> float:
    """Exact smallest power of two >= max(val, 2^-100), strictly order-invariant."""
    fv = require_finite_real(val, "POW2_NONFINITE", "val")
    v = fv if fv > (2.0 ** -100) else (2.0 ** -100)
    mant, exp = math.frexp(v)
    return math.ldexp(1.0, exp - 1) if mant == 0.5 else math.ldexp(1.0, exp)


def safe_radix_shift(max_term_abs: float, n_terms: int) -> int:
    """Largest integer radix Q such that n_terms * max_term_abs * 2^Q <= 2^62 (0 int64 overflow)."""
    require_exact_int(n_terms, "RADIX_NTERMS", "n_terms")
    require(n_terms >= 1, "RADIX_NTERMS", "n_terms must be >= 1")
    m_abs = require_finite_real(max_term_abs, "RADIX_MAX", "max_term_abs")
    require(m_abs >= 0.0, "RADIX_MAX", "max_term_abs must be >= 0")
    bits_n = (n_terms - 1).bit_length() if n_terms > 1 else 0
    if m_abs == 0.0:
        return 30
    _, e_max = math.frexp(m_abs)
    return max(-60, min(52, 62 - bits_n - e_max))


def fix_a_tree_sum_py(values: Sequence[float]) -> float:
    """DetReduce-Core Fix A: 0-ULP order- & split-invariant sum via pow2 amax + Q_safe int64 tree."""
    n = len(values)
    require(n >= 1, "FIX_A_EMPTY", "values must be non-empty")
    fvals = [require_finite_real(v, "FIX_A_VAL", "values") for v in values]
    amax = max(abs(v) for v in fvals)
    if amax == 0.0:
        return 0.0
    p2_amax = ceil_pow2(amax)
    q_shift = safe_radix_shift(p2_amax, n)
    scale = math.ldexp(1.0, q_shift)
    ints = [int(round(v * scale)) for v in fvals]
    # Exact signed int64 balanced-tree sum (order-invariant because integer addition is exact & associative)
    while len(ints) > 1:
        nxt: list[int] = []
        i = 0
        m = len(ints)
        while i + 1 < m:
            s_pair = ints[i] + ints[i + 1]
            require(abs(s_pair) <= INT64_SAFE_CAP, "FIX_A_I64_CAP", "int64 cap exceeded")
            nxt.append(s_pair)
            i += 2
        if i < m:
            nxt.append(ints[i])
        ints = nxt
    return round_fp32(math.ldexp(float(ints[0]), -q_shift))


def sha256_fp32_bytes(values: Sequence[float]) -> str:
    buf = bytearray(4 * len(values))
    for i, v in enumerate(values):
        struct.pack_into("<f", buf, 4 * i, round_fp32(v))
    return hashlib.sha256(buf).hexdigest()


def max_ulp_diff_fp32(a: Sequence[float], b: Sequence[float]) -> int:
    require(len(a) == len(b), "ULP_LEN", f"{len(a)} != {len(b)}")
    max_d = 0
    for xa, xb in zip(a, b):
        ia = struct.unpack("<i", struct.pack("<f", round_fp32(xa)))[0]
        ib = struct.unpack("<i", struct.pack("<f", round_fp32(xb)))[0]
        oa = (-0x80000000 - ia) if ia < 0 else ia
        ob = (-0x80000000 - ib) if ib < 0 else ib
        d = abs(oa - ob)
        if d > max_d:
            max_d = d
    return max_d


def fix_a_sum_torch(x: Any, dim: int = -1) -> Any:
    """Vectorized DetReduce Fix A 0-ULP deterministic reduction along dim using int64 fixed-point tree."""
    import torch

    x64 = x.to(torch.float64)
    n_terms = int(x64.shape[dim])
    require(n_terms >= 1, "FIX_A_TORCH_EMPTY", "reduction dim must be >= 1")
    amax = x64.abs().amax(dim=dim, keepdim=True)
    # Exact per-slice power-of-2 ceiling amax (invariant to permutation & batch size)
    is_zero = amax <= 0.0
    safe_amax = torch.where(is_zero, torch.ones_like(amax), amax.clamp_min(2.0 ** -100))
    _, e_max = torch.frexp(safe_amax)
    bits_n = (n_terms - 1).bit_length() if n_terms > 1 else 0
    q_shift = (62 - bits_n - e_max.to(torch.int64)).clamp(min=-60, max=52)
    scale = torch.ldexp(torch.ones_like(safe_amax), q_shift)
    # Round to nearest-even int64, exact commutative/associative integer sum -> 0-ULP order invariance!
    q_int = torch.round(x64 * scale).to(torch.int64)
    s_int = q_int.sum(dim=dim, keepdim=True)
    res = torch.ldexp(s_int.to(torch.float64), -q_shift)
    res = torch.where(is_zero, torch.zeros_like(res), res).squeeze(dim)
    return res.to(dtype=torch.float32)


# ---------------------------------------------------------------------------
# 3. Optional SiliLoop (SlicedLoRA alpha_0=0 + Depth-Jerk M_3 + Shadow-GDN)
# ---------------------------------------------------------------------------

@dataclasses.dataclass(frozen=True)
class SiliLoopV4Config:
    enabled: bool = False
    core_start: int = 1
    core_end: int = 3
    max_passes: int = 2
    lora_rank: int = 16
    gate_rank: int = 16
    rho_max: float = GOLDEN_RATIO_CONJ
    step_ratio_max: float = 1.5
    exit_cos_min: float = 0.75
    jerk_halt_thresh: float = 0.15
    explicit_shadow_gdn: bool = False

    def __post_init__(self) -> None:
        require_exact_int(self.core_start, "LOOP_START", "core_start")
        require_exact_int(self.core_end, "LOOP_END", "core_end")
        require_exact_int(self.max_passes, "LOOP_PASSES", "max_passes")
        require_exact_int(self.lora_rank, "LOOP_RANK", "lora_rank")
        require(0 <= self.core_start < self.core_end, "LOOP_SPAN", "core_start < core_end required")
        require(1 <= self.max_passes <= 3, "LOOP_MAX_PASSES", f"max_passes must be in 1..3, got {self.max_passes}")
        require(self.lora_rank > 0 and (self.lora_rank % 4) == 0, "LOOP_RANK_DIV", "lora_rank must be positive multiple of 4")
        require(0.0 < self.rho_max <= GOLDEN_RATIO_CONJ + 1e-12, "LOOP_RHO", "rho_max > phi^-1")
        require(0.0 < self.step_ratio_max <= 1.5, "LOOP_SR", "step_ratio_max > 1.5")


def depth_jerk_energy_py(h_hist: Sequence[Sequence[float]]) -> float:
    """Third-order depth-jerk curvature energy ||Delta^3 h||_2 / (||h_k||_2 + 1e-12)."""
    if len(h_hist) < 4:
        return 0.0
    h0, h1, h2, h3 = h_hist[-4], h_hist[-3], h_hist[-2], h_hist[-1]
    d = len(h3)
    require(len(h0) == d and len(h1) == d and len(h2) == d and d > 0, "JERK_DIM", "mismatched state dims")
    j_sq = 0.0
    n_sq = 0.0
    for i in range(d):
        j_val = float(h3[i]) - 3.0 * float(h2[i]) + 3.0 * float(h1[i]) - float(h0[i])
        j_sq += j_val * j_val
        n_sq += float(h3[i]) * float(h3[i])
    return math.sqrt(j_sq) / (math.sqrt(n_sq) + 1e-12)


def evaluate_d3_m3_halt_py(
    prev_h: Sequence[float],
    cur_h: Sequence[float],
    *,
    prev_delta: Sequence[float] | None = None,
    h_hist: Sequence[Sequence[float]] | None = None,
    pass_idx: int = 1,
    cfg: SiliLoopV4Config | None = None,
) -> dict[str, Any]:
    """Norm-gated + Depth-Jerk M_3 adaptive halting decision with contraction guard."""
    c = cfg or SiliLoopV4Config()
    d = len(prev_h)
    require(d > 0 and len(cur_h) == d, "HALT_LEN", "mismatched prev_h/cur_h")
    n_prev = math.sqrt(sum(float(x) * float(x) for x in prev_h))
    n_cur = math.sqrt(sum(float(x) * float(x) for x in cur_h))
    diff = [float(b) - float(a) for a, b in zip(prev_h, cur_h)]
    n_diff = math.sqrt(sum(x * x for x in diff))
    dot = sum(float(a) * float(b) for a, b in zip(prev_h, cur_h))
    exit_cos = dot / (n_prev * n_cur) if (n_prev > 1e-12 and n_cur > 1e-12) else 1.0
    step_ratio = n_diff / (n_prev + 1e-12)
    rho_hat = 0.0
    if prev_delta is not None:
        n_pd = math.sqrt(sum(float(x) * float(x) for x in prev_delta))
        rho_hat = (n_diff / n_pd) if n_pd > 1e-12 else 0.0
    jerk = depth_jerk_energy_py(h_hist) if h_hist is not None else 0.0
    stable = (step_ratio <= c.step_ratio_max) and (rho_hat <= c.rho_max)
    converged = (exit_cos >= c.exit_cos_min and step_ratio <= 0.85) or (len(h_hist or ()) >= 4 and jerk <= c.jerk_halt_thresh)
    should_halt = (pass_idx >= c.max_passes) or (not stable) or converged
    return {
        "pass_idx": int(pass_idx),
        "should_halt": bool(should_halt),
        "stable": bool(stable),
        "rho_hat": sanitize_zero_float(rho_hat),
        "step_ratio": sanitize_zero_float(step_ratio),
        "exit_cos": sanitize_zero_float(exit_cos),
        "depth_jerk": sanitize_zero_float(jerk),
    }


def make_sliced_lora_module(in_features: int, out_features: int, rank: int = 16, n_slices: int = 2) -> Any:
    """Create a SlicedLoRALinear PyTorch module with exact alpha_0 = 0 identity initialization."""
    import torch
    import torch.nn as nn

    class SlicedLoRALinear(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.in_features = int(in_features)
            self.out_features = int(out_features)
            self.rank = int(rank)
            self.n_slices = int(n_slices)
            # Zero-init B and alpha so untouched adapter is exact identity (0.0 drift)
            self.lora_a = nn.Parameter(torch.zeros(n_slices, rank, in_features, dtype=torch.float32))
            self.lora_b = nn.Parameter(torch.zeros(n_slices, out_features, rank, dtype=torch.float32))
            self.alpha = nn.Parameter(torch.zeros(n_slices, dtype=torch.float32))

        def update_slices_atomic(self, new_a: Any, new_b: Any, new_alpha: Any) -> None:
            """Atomic 2-phase adapter reload: validate shapes & finiteness BEFORE mutating parameters."""
            require(tuple(new_a.shape) == tuple(self.lora_a.shape), "LORA_A_SHAPE", "shape mismatch")
            require(tuple(new_b.shape) == tuple(self.lora_b.shape), "LORA_B_SHAPE", "shape mismatch")
            require(tuple(new_alpha.shape) == tuple(self.alpha.shape), "LORA_ALPHA_SHAPE", "shape mismatch")
            require(bool(torch.isfinite(new_a).all().item()), "LORA_A_NONFINITE", "non-finite lora_a")
            require(bool(torch.isfinite(new_b).all().item()), "LORA_B_NONFINITE", "non-finite lora_b")
            require(bool(torch.isfinite(new_alpha).all().item()), "LORA_ALPHA_NONFINITE", "non-finite alpha")
            with torch.no_grad():
                self.lora_a.copy_(new_a.to(dtype=self.lora_a.dtype, device=self.lora_a.device))
                self.lora_b.copy_(new_b.to(dtype=self.lora_b.dtype, device=self.lora_b.device))
                self.alpha.copy_(new_alpha.to(dtype=self.alpha.dtype, device=self.alpha.device))

        def forward(self, x: Any, pass_idx: int) -> Any:
            s_idx = min(max(int(pass_idx), 0), self.n_slices - 1)
            a_scale = self.alpha[s_idx]
            h = torch.matmul(x, self.lora_a[s_idx].to(x.dtype).t())
            return torch.matmul(h, self.lora_b[s_idx].to(x.dtype).t()) * a_scale.to(x.dtype)

    return SlicedLoRALinear()


# ---------------------------------------------------------------------------
# 4. Hardened Thread-Safe NvmlEnergyMonitorV4
# ---------------------------------------------------------------------------

class NvmlEnergyMonitorV4:
    """Thread-safe NVML monitor with Lock, not thread.is_alive() pre-nvmlShutdown(), and 64-bit throttle mask."""

    def __init__(self, device_index: int = 0, sample_hz: float = 100.0, *, allow_cpu_fallback: bool = True) -> None:
        self.device_index = require_exact_int(device_index, "NVML_DEV", "device_index")
        self.sample_hz = require_finite_real(sample_hz, "NVML_HZ", "sample_hz")
        require(1.0 <= self.sample_hz <= 500.0, "NVML_HZ_RANGE", f"sample_hz={self.sample_hz} out of [1, 500]")
        self.allow_cpu_fallback = bool(allow_cpu_fallback)
        self._lock = threading.Lock()
        self._stop_evt = threading.Event()
        self._samples_mw: list[int] = []
        self._temps_c: list[int] = []
        self._throttle_masks: list[int] = []
        self._thr_ok_cnt = 0
        self._thr_fail_cnt = 0
        self._thread: threading.Thread | None = None
        self._lib: Any = None
        self._nvml_inited = False
        self._available = False
        self._handle = ctypes.c_void_p()
        self._t_start: float | None = None
        self._t_end: float | None = None
        self._exited = False

    def __enter__(self) -> "NvmlEnergyMonitorV4":
        self._stop_evt.clear()
        self._exited = False
        with self._lock:
            self._samples_mw.clear()
            self._temps_c.clear()
            self._throttle_masks.clear()
            self._thr_ok_cnt = 0
            self._thr_fail_cnt = 0

        cuda_vis = os.environ.get("CUDA_VISIBLE_DEVICES")
        if cuda_vis is not None and cuda_vis.strip() == "":
            if self.allow_cpu_fallback:
                self._available = False
                self._t_start = time.monotonic()
                return self
            raise SiliQwen4Error("NVML_DISABLED_BY_ENV", "CUDA_VISIBLE_DEVICES is empty")

        lib = None
        for soname in ("libnvidia-ml.so.1", "/usr/lib/libnvidia-ml.so.1", "/usr/lib64/libnvidia-ml.so.1"):
            try:
                lib = ctypes.CDLL(soname)
                break
            except OSError:
                continue
        if lib is None:
            if self.allow_cpu_fallback:
                self._available = False
                self._t_start = time.monotonic()
                return self
            raise SiliQwen4Error("NVML_MISSING", "libnvidia-ml.so.1 not found")

        rc_init = lib.nvmlInit_v2()
        if rc_init != 0:
            if self.allow_cpu_fallback:
                self._available = False
                self._t_start = time.monotonic()
                return self
            raise SiliQwen4Error("NVML_INIT_FAILED", f"nvmlInit_v2 rc={rc_init}")

        self._lib = lib
        self._nvml_inited = True
        try:
            rc_h = lib.nvmlDeviceGetHandleByIndex_v2(ctypes.c_uint(self.device_index), ctypes.byref(self._handle))
            require(rc_h == 0, "NVML_HANDLE_FAILED", f"nvmlDeviceGetHandleByIndex_v2 rc={rc_h}")
        except Exception:
            try:
                lib.nvmlShutdown()
            except Exception:
                pass
            self._nvml_inited = False
            self._lib = None
            if self.allow_cpu_fallback:
                self._available = False
                self._t_start = time.monotonic()
                return self
            raise

        self._available = True
        self._t_start = time.monotonic()
        fn_thr = getattr(lib, "nvmlDeviceGetCurrentClocksThrottleReasons", None)

        def _poll() -> None:
            pw = ctypes.c_uint()
            tp = ctypes.c_uint()
            thr = ctypes.c_ulonglong()
            period = 1.0 / self.sample_hz
            while not self._stop_evt.is_set():
                p_ok = lib.nvmlDeviceGetPowerUsage(self._handle, ctypes.byref(pw)) == 0
                t_ok = lib.nvmlDeviceGetTemperature(self._handle, ctypes.c_uint(0), ctypes.byref(tp)) == 0
                thr_ok = (fn_thr is not None) and (fn_thr(self._handle, ctypes.byref(thr)) == 0)
                with self._lock:
                    if p_ok:
                        self._samples_mw.append(int(pw.value))
                    if t_ok:
                        self._temps_c.append(int(tp.value))
                    if thr_ok:
                        self._throttle_masks.append(int(thr.value))
                        self._thr_ok_cnt += 1
                    else:
                        self._thr_fail_cnt += 1
                self._stop_evt.wait(period)

        self._thread = threading.Thread(target=_poll, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self._stop_evt.set()
        thread_stopped = True
        if self._thread is not None:
            self._thread.join(timeout=3.0)
            thread_stopped = not self._thread.is_alive()
        self._t_end = time.monotonic()
        # Strict Rule 11 invariant: ONLY call nvmlShutdown() when polling thread is confirmed dead!
        if self._nvml_inited and self._lib is not None and thread_stopped:
            try:
                self._lib.nvmlShutdown()
            finally:
                self._nvml_inited = False
        self._exited = True

    def summary(self, tokens: int) -> dict[str, Any]:
        require(self._exited, "NVML_SUMMARY_PRE_EXIT", "summary() must run strictly after __exit__")
        require(self._t_start is not None and self._t_end is not None, "NVML_TIMESTAMPS", "missing timestamps")
        dur = max(1e-6, float(self._t_end - self._t_start))
        tok = max(1, require_exact_int(tokens, "NVML_TOKENS", "tokens"))
        if not self._available:
            return {
                "nvml_available": False,
                "telemetry_complete": False,
                "energy_power_status": ENERGY_POWER_STATUS_UNCONTROLLED,
                "energy_disclaimer": ENERGY_DISCLAIMER,
                "duration_s": round(dur, 6),
                "tokens": tok,
                "nvml_avg_power_w": None,
                "energy_j_per_tok": None,
                "energy_tok_per_j": None,
                "energy_wh_run": None,
            }

        with self._lock:
            samples_mw = list(self._samples_mw)
            temps_c = list(self._temps_c)
            masks = list(self._throttle_masks)
            thr_ok = int(self._thr_ok_cnt)
            thr_fail = int(self._thr_fail_cnt)

        n_samp = len(samples_mw)
        require(n_samp >= 1, "NVML_ZERO_SAMPLES", "zero NVML power samples captured")
        avg_w = (sum(samples_mw) / float(n_samp)) * 1e-3
        energy_j = avg_w * dur
        temp_mean = (sum(temps_c) / float(len(temps_c))) if temps_c else 0.0
        peak_temp = float(max(temps_c)) if temps_c else 0.0
        union_mask = 0
        for m in masks:
            union_mask |= m
        known_mask_bits = 0x1FF  # Standard NVML throttle reason bitmask bits 0..8
        unknown_bits = union_mask & ~known_mask_bits
        hz = float(n_samp) / dur
        phys_ok = (
            (0.0 < temp_mean <= peak_temp <= 115.0)
            and (1.0 <= avg_w <= 600.0)
            and (0.0 < dur <= 86400.0)
            and (unknown_bits == 0)
        )
        thread_clean = (self._thread is None) or (not self._thread.is_alive())
        telemetry_complete = bool(phys_ok and thread_clean and thr_ok >= 10 and thr_fail == 0)
        return {
            "nvml_available": True,
            "telemetry_complete": telemetry_complete,
            "energy_power_status": ENERGY_POWER_STATUS_UNCONTROLLED,
            "energy_disclaimer": ENERGY_DISCLAIMER,
            "duration_s": round(dur, 6),
            "tokens": tok,
            "nvml_samples": n_samp,
            "nvml_hz": round(hz, 3),
            "nvml_avg_power_w": round(avg_w, 4),
            "energy_j_total": round(energy_j, 6),
            "energy_j_per_tok": round(energy_j / float(tok), 6),
            "energy_tok_per_j": round(float(tok) / max(energy_j, 1e-12), 6),
            "energy_wh_run": round(energy_j / 3600.0, 8),
            "temp_mean_c": round(temp_mean, 2),
            "peak_temp_c": round(peak_temp, 2),
            "throttle_mask_hex": f"0x{union_mask:016x}",
            "unknown_throttle_bits": unknown_bits,
            "thr_ok_cnt": thr_ok,
            "thr_fail_cnt": thr_fail,
        }


# ---------------------------------------------------------------------------
# 5. Faithful Qwen4-35B-A3B Topology (PyTorch, Lazy-Imported) & Runtime
# ---------------------------------------------------------------------------

@dataclasses.dataclass(frozen=True)
class Qwen4ArchConfig:
    """Exact Qwen4-35B-A3B topology (parameterized for both full 40L 35B and tiny mock 4L selftest)."""

    num_layers: int = 4
    full_attention_interval: int = 4
    hidden_size: int = 64
    vocab_size: int = 256
    bos_token_id: int = 1
    eos_token_id: int = 2
    num_experts: int = 16
    top_k: int = 2
    moe_intermediate_size: int = 64
    shared_expert_intermediate_size: int = 64
    hc_count: int = 4
    hc_lowrank: int = 32
    # GDN (3/4 layers)
    linear_num_key_heads: int = 2
    linear_key_head_dim: int = 32
    linear_num_value_heads: int = 4
    linear_value_head_dim: int = 32
    linear_conv_kernel_dim: int = 4
    # QSA (1/4 layers)
    num_attention_heads: int = 4
    num_key_value_heads: int = 2
    head_dim: int = 32
    indexer_n_heads: int = 2
    indexer_kv_heads: int = 1
    indexer_head_dim: int = 32
    # PLE (layer 1)
    ple_layer_idx: int = 1
    ple_num_heads: int = 4
    ple_head_dim: int = 16
    ple_vocab_per_head: int = 64
    ple_shards: int = 4
    ple_conv_kernel_size: int = 4
    rms_norm_eps: float = 1e-6

    @property
    def gdn_qkv_dim(self) -> int:
        return (
            2 * self.linear_num_key_heads * self.linear_key_head_dim
            + self.linear_num_value_heads * self.linear_value_head_dim
        )

    @property
    def gdn_v_dim(self) -> int:
        return self.linear_num_value_heads * self.linear_value_head_dim

    @property
    def ple_embed_dim(self) -> int:
        return self.ple_num_heads * self.ple_head_dim

    def to_int_dict(self) -> dict[str, int]:
        return {
            "num_layers": int(self.num_layers),
            "full_attention_interval": int(self.full_attention_interval),
            "hidden_size": int(self.hidden_size),
            "vocab_size": int(self.vocab_size),
            "bos_token_id": int(self.bos_token_id),
            "eos_token_id": int(self.eos_token_id),
            "num_experts": int(self.num_experts),
            "top_k": int(self.top_k),
            "moe_intermediate_size": int(self.moe_intermediate_size),
            "shared_expert_intermediate_size": int(self.shared_expert_intermediate_size),
            "hc_count": int(self.hc_count),
            "hc_lowrank": int(self.hc_lowrank),
            "linear_num_key_heads": int(self.linear_num_key_heads),
            "linear_key_head_dim": int(self.linear_key_head_dim),
            "linear_num_value_heads": int(self.linear_num_value_heads),
            "linear_value_head_dim": int(self.linear_value_head_dim),
            "linear_conv_kernel_dim": int(self.linear_conv_kernel_dim),
            "num_attention_heads": int(self.num_attention_heads),
            "num_key_value_heads": int(self.num_key_value_heads),
            "head_dim": int(self.head_dim),
            "indexer_n_heads": int(self.indexer_n_heads),
            "indexer_kv_heads": int(self.indexer_kv_heads),
            "indexer_head_dim": int(self.indexer_head_dim),
            "ple_layer_idx": int(self.ple_layer_idx),
            "ple_num_heads": int(self.ple_num_heads),
            "ple_head_dim": int(self.ple_head_dim),
            "ple_vocab_per_head": int(self.ple_vocab_per_head),
            "ple_shards": int(self.ple_shards),
            "ple_conv_kernel_size": int(self.ple_conv_kernel_size),
        }

    @classmethod
    def from_int_dict(cls, d: Mapping[str, Any]) -> "Qwen4ArchConfig":
        return cls(
            num_layers=int(d["num_layers"]),
            full_attention_interval=int(d["full_attention_interval"]),
            hidden_size=int(d["hidden_size"]),
            vocab_size=int(d["vocab_size"]),
            bos_token_id=int(d["bos_token_id"]),
            eos_token_id=int(d["eos_token_id"]),
            num_experts=int(d["num_experts"]),
            top_k=int(d["top_k"]),
            moe_intermediate_size=int(d["moe_intermediate_size"]),
            shared_expert_intermediate_size=int(d["shared_expert_intermediate_size"]),
            hc_count=int(d["hc_count"]),
            hc_lowrank=int(d["hc_lowrank"]),
            linear_num_key_heads=int(d["linear_num_key_heads"]),
            linear_key_head_dim=int(d["linear_key_head_dim"]),
            linear_num_value_heads=int(d["linear_num_value_heads"]),
            linear_value_head_dim=int(d["linear_value_head_dim"]),
            linear_conv_kernel_dim=int(d["linear_conv_kernel_dim"]),
            num_attention_heads=int(d["num_attention_heads"]),
            num_key_value_heads=int(d["num_key_value_heads"]),
            head_dim=int(d["head_dim"]),
            indexer_n_heads=int(d["indexer_n_heads"]),
            indexer_kv_heads=int(d["indexer_kv_heads"]),
            indexer_head_dim=int(d["indexer_head_dim"]),
            ple_layer_idx=int(d["ple_layer_idx"]),
            ple_num_heads=int(d["ple_num_heads"]),
            ple_head_dim=int(d["ple_head_dim"]),
            ple_vocab_per_head=int(d["ple_vocab_per_head"]),
            ple_shards=int(d["ple_shards"]),
            ple_conv_kernel_size=int(d["ple_conv_kernel_size"]),
        )


@dataclasses.dataclass(frozen=True)
class QSAIndexerConfig:
    """Modular pluggable QSA MQA indexer upgrade config.

    Supports both baseline/legacy pluggable mode (q5_block4=False) and full Q5 zero-retrain
    drop-in mode (q5_block4=True): Block-4 pool-before-norm D4/4D4+H64 (85 B/tok) or E8+H64
    (165 B/tok), Hadamard-domain DetReduce Fix A 0-ULP ReLU Top-K scoring, and Pre-RoPE
    normalized D3-EMA adaptive scan caching.
    """

    key_mode: str = "fp8"
    deterministic_topk_fix_a: bool = True
    query_jerk_refresh_thresh: float = 0.0  # 0.0 disables legacy fixed-thresh reuse; >0 enables reuse
    top_k_budget: int = 2048
    q5_block4: bool = False
    compress_ratio: int = 4
    hadamard_domain_scoring: bool = False
    pre_rope_d3_ema: bool = False
    d3_ema_alpha: float = 0.5
    d3_norm_kappa: float = 1.5
    d3_max_stale_steps: int = 16
    hard_topk_blocks: int = 512
    asym_bg_lambda: float = 0.0  # Strictly opt-in (0.0 disables); zero-shot Snowflake/ring excluded

    def __post_init__(self) -> None:
        require(self.key_mode in ("fp8", "d4_h64", "e8_h64"), "QSA_KEY_MODE", f"unsupported key_mode={self.key_mode!r}")
        require_finite_real(self.query_jerk_refresh_thresh, "QSA_JERK_THRESH", "query_jerk_refresh_thresh")
        require(self.query_jerk_refresh_thresh >= 0.0, "QSA_JERK_NEG", "query_jerk_refresh_thresh must be >= 0")
        require_exact_int(self.top_k_budget, "QSA_BUDGET", "top_k_budget")
        require(self.top_k_budget >= 1, "QSA_BUDGET", "top_k_budget must be >= 1")
        require_exact_int(self.compress_ratio, "QSA_COMP_RATIO", "compress_ratio")
        require(self.compress_ratio >= 1, "QSA_COMP_RATIO", "compress_ratio must be >= 1")
        require_finite_real(self.d3_ema_alpha, "QSA_EMA_ALPHA", "d3_ema_alpha")
        require(0.0 < self.d3_ema_alpha <= 1.0, "QSA_EMA_ALPHA", "d3_ema_alpha must be in (0, 1]")
        require_finite_real(self.d3_norm_kappa, "QSA_NORM_KAPPA", "d3_norm_kappa")
        require(self.d3_norm_kappa >= 0.0, "QSA_NORM_KAPPA", "d3_norm_kappa must be >= 0")
        require_exact_int(self.d3_max_stale_steps, "QSA_MAX_STALE", "d3_max_stale_steps")
        require(self.d3_max_stale_steps >= 1, "QSA_MAX_STALE", "d3_max_stale_steps must be >= 1")
        require_exact_int(self.hard_topk_blocks, "QSA_TOPK_BLK", "hard_topk_blocks")
        require(self.hard_topk_blocks >= 1, "QSA_TOPK_BLK", "hard_topk_blocks must be >= 1")
        require_finite_real(self.asym_bg_lambda, "QSA_BG_LAM", "asym_bg_lambda")
        require(self.asym_bg_lambda >= 0.0, "QSA_BG_LAM", "asym_bg_lambda must be >= 0")

    @classmethod
    def q5_dropin_d4(
        cls,
        *,
        hard_topk_blocks: int = 512,
        d3_norm_kappa: float = 1.5,
        d3_max_stale_steps: int = 16,
        asym_bg_lambda: float = 0.0,
    ) -> "QSAIndexerConfig":
        """Canonical Q5 zero-retrain drop-in (D4/4D4+H64 85 B/tok, 0-ULP Fix A, Pre-RoPE D3-EMA)."""
        return cls(
            key_mode="d4_h64",
            deterministic_topk_fix_a=True,
            query_jerk_refresh_thresh=0.0,
            top_k_budget=hard_topk_blocks * 4,
            q5_block4=True,
            compress_ratio=4,
            hadamard_domain_scoring=True,
            pre_rope_d3_ema=True,
            d3_ema_alpha=0.5,
            d3_norm_kappa=d3_norm_kappa,
            d3_max_stale_steps=d3_max_stale_steps,
            hard_topk_blocks=hard_topk_blocks,
            asym_bg_lambda=asym_bg_lambda,
        )

    @classmethod
    def q5_dropin_e8(
        cls,
        *,
        hard_topk_blocks: int = 512,
        d3_norm_kappa: float = 1.5,
        d3_max_stale_steps: int = 16,
        asym_bg_lambda: float = 0.0,
    ) -> "QSAIndexerConfig":
        """High-precision Q5 zero-retrain drop-in (E8/16E8+H64 165 B/tok, 0-ULP Fix A, Pre-RoPE D3-EMA)."""
        return cls(
            key_mode="e8_h64",
            deterministic_topk_fix_a=True,
            query_jerk_refresh_thresh=0.0,
            top_k_budget=hard_topk_blocks * 4,
            q5_block4=True,
            compress_ratio=4,
            hadamard_domain_scoring=True,
            pre_rope_d3_ema=True,
            d3_ema_alpha=0.5,
            d3_norm_kappa=d3_norm_kappa,
            d3_max_stale_steps=d3_max_stale_steps,
            hard_topk_blocks=hard_topk_blocks,
            asym_bg_lambda=asym_bg_lambda,
        )


def _hadamard_block_size_for_dim(d_dim: int) -> int:
    """Return Sylvester Hadamard block size aligned to the RoPE/NoPE boundary (64 for 128-d)."""
    if d_dim >= 64 and (d_dim % 64) == 0:
        return 64
    blk = d_dim // 2
    if blk >= 2 and (blk & (blk - 1)) == 0:
        return blk
    require(d_dim >= 2 and (d_dim & (d_dim - 1)) == 0, "QSA_HAD_DIM", f"indexer dim {d_dim} must be power of 2")
    return d_dim


def qsa_apply_hadamard_blocks_torch(x: Any) -> Any:
    """Apply orthogonal H_blk (+) H_blk across the last dimension (H64 (+) H64 for d=128)."""
    d_dim = int(x.shape[-1])
    blk = _hadamard_block_size_for_dim(d_dim)
    orig_shape = x.shape
    orig_dtype = x.dtype
    y = fwht_orth_torch(x.to(x.device, dtype=__import__("torch").float64).reshape(-1, blk), blk)
    return y.reshape(orig_shape).to(dtype=orig_dtype)


def qsa_fix_a_hadamard_scores_torch(
    q_h: Any,
    k_blk: Any,
    *,
    k_topk: int = 512,
    n_splits: int = 1,
    split_order: Sequence[int] | None = None,
    head_order: Sequence[int] | None = None,
    asym_bg_lambda: float = 0.0,
) -> tuple[Any, Any, list[int]]:
    """DetReduce-Core Fix A exact Q_safe int64 0-ULP QSA weight-free ReLU scorer & canonical Top-K.

    Guarantees 0-ULP bit-exact invariance across arbitrary split-K partitions, head summation
    orders, and batch compositions via per-query pow2 amax and exact integer ReLU + summation.
    q_h: [H_idx, D] (already Hadamard-transformed), k_blk: [N_blk, D] (Hadamard-transformed).
    Returns (tot_i64 [N_blk], scores_f32 [N_blk], topk_block_indices sorted ascending).
    """
    import torch

    qf = q_h.to(device="cpu", dtype=torch.float64)
    kf = k_blk.to(device="cpu", dtype=torch.float64)
    require(qf.ndim == 2 and kf.ndim == 2, "QSA_FIXA_NDIM", "expected 2D q_h and k_blk")
    n_heads, d_dim = int(qf.shape[0]), int(qf.shape[1])
    n_blk = int(kf.shape[0])
    require(int(kf.shape[1]) == d_dim, "QSA_FIXA_DIM", f"{int(kf.shape[1])} != {d_dim}")
    require(n_blk > 0 and n_heads > 0, "QSA_FIXA_EMPTY", "empty q_h or k_blk")
    require(d_dim % n_splits == 0, "QSA_FIXA_SPLIT", f"d={d_dim} not divisible by n_splits={n_splits}")
    require(bool(torch.isfinite(qf).all().item()) and bool(torch.isfinite(kf).all().item()), "QSA_FIXA_FINITE", "non-finite input")

    if asym_bg_lambda > 0.0 and n_blk >= 2:
        # Opt-in O(1) asymmetric background-centroid defense (strictly off when asym_bg_lambda == 0.0)
        k_mean = kf.mean(dim=0, keepdim=True)
        k_norm = torch.linalg.vector_norm(k_mean, dim=-1, keepdim=True).clamp_min(1e-12)
        mu_bg = k_mean / k_norm
        proj = (qf @ mu_bg.t()) * mu_bg
        qf = qf - float(asym_bg_lambda) * proj

    q_amax = ceil_pow2(float(qf.abs().amax().item()))
    k_amax = ceil_pow2(float(kf.abs().amax().item()))
    max_prod = max(q_amax * k_amax, 1e-30)
    q_safe = safe_radix_shift(max_prod, max(1, n_heads * d_dim))
    scale_2q = math.ldexp(1.0, q_safe)

    chunk = d_dim // n_splits
    s_ord = tuple(range(n_splits)) if split_order is None else tuple(split_order)
    h_ord = tuple(range(n_heads)) if head_order is None else tuple(head_order)

    dot_i64 = torch.zeros((n_blk, n_heads), dtype=torch.int64)
    for s_idx in s_ord:
        lo = int(s_idx) * chunk
        hi = lo + chunk
        prods = kf[:, None, lo:hi] * qf[None, :, lo:hi]
        terms = torch.round(prods * scale_2q).to(torch.int64)
        dot_i64 = dot_i64 + terms.sum(dim=-1, dtype=torch.int64)

    relu_i64 = torch.clamp_min(dot_i64, 0)
    tot_i64 = torch.zeros((n_blk,), dtype=torch.int64)
    for h in h_ord:
        tot_i64 = tot_i64 + relu_i64[:, int(h)]

    scores_f32 = (tot_i64.to(torch.float64) * math.ldexp(1.0, -q_safe) / math.sqrt(float(d_dim))).to(torch.float32)

    # Canonical deterministic Top-K tie-break: (-score_i64 ASC, block_idx ASC)
    k_eff = min(int(k_topk), n_blk)
    tot_list = tot_i64.tolist()
    ranked = sorted(range(n_blk), key=lambda bi: (-int(tot_list[bi]), bi))
    topk_blocks = sorted(ranked[:k_eff])
    return tot_i64, scores_f32, topk_blocks


class QSAIndexerBackend:
    """Pluggable QSA MQA indexer strategy (key compression, Fix A 0-ULP scoring, Pre-RoPE D3-EMA cache)."""

    def __init__(self, cfg: QSAIndexerConfig | None = None) -> None:
        self.cfg = cfg or QSAIndexerConfig()
        self.scan_refreshes = 0
        self.scan_cache_hits = 0
        self.blocks_compressed = 0

    def reset_stats(self) -> None:
        self.scan_refreshes = 0
        self.scan_cache_hits = 0
        self.blocks_compressed = 0

    def compress_indexer_key(self, ik: Any, *, already_hadamard: bool = False) -> Any:
        """Compress QSA indexer key tensor according to pluggable key_mode (fp8, d4_h64, e8_h64)."""
        import torch

        if self.cfg.key_mode == "fp8":
            x = ik.to(torch.float32)
            amax = x.abs().amax(dim=-1, keepdim=True).clamp_min(1e-8)
            sc = amax / FP8_E4M3_MAX
            q = torch.round((x / sc) * 8.0) / 8.0
            return (q * sc).to(ik.dtype)
        # D4+H64 or E8+H64 lattice key compression (pad to 64 only for tiny mock dims < 64)
        orig_shape = tuple(ik.shape)
        flat = ik.reshape(-1)
        pad = (64 - (int(flat.numel()) % 64)) % 64
        padded = torch.nn.functional.pad(flat, (0, pad)) if pad > 0 else flat
        codec_id = CODEC_D4_4D4_H64 if self.cfg.key_mode == "d4_h64" else CODEC_E8_H64
        if already_hadamard and codec_id == CODEC_D4_4D4_H64:
            # Undo H64 before pack_tensor_torch (which applies H64 internally) so stored domain stays exact
            padded_in = fwht_orth_torch(padded.to(torch.float64).reshape(-1, 64), 64).reshape(-1).to(ik.dtype)
            _, dq, _, rt_err = pack_tensor_torch(padded_in, codec_id)
            dq = fwht_orth_torch(dq.to(torch.float64).reshape(-1, 64), 64).reshape(-1).to(ik.dtype)
        else:
            _, dq, _, rt_err = pack_tensor_torch(padded, codec_id)
        require(rt_err <= 1e-9, "QSA_KEY_RT_ERR", f"indexer key lattice rt_err={rt_err}")
        out = dq[: int(flat.numel())] if pad > 0 else dq
        return out.reshape(orig_shape).to(device=ik.device, dtype=ik.dtype)

    def _update_pre_rope_d3_ema(self, q_pre_vec: list[float], kv_cache: dict[str, Any]) -> tuple[bool, float]:
        """Update Pre-RoPE normalized D3-EMA query-jerk monitor; returns (is_cache_hit, m3_val)."""
        alpha = self.cfg.d3_ema_alpha
        ema_prev = kv_cache.get("q5_q_pre_ema")
        if ema_prev is None:
            q_ema = list(q_pre_vec)
        else:
            q_ema = [alpha * a + (1.0 - alpha) * b for a, b in zip(q_pre_vec, ema_prev)]
        kv_cache["q5_q_pre_ema"] = q_ema

        hist: list[list[float]] = kv_cache.setdefault("q5_q_pre_hist", [])
        hist.append(q_ema)
        if len(hist) > 4:
            del hist[:-4]

        stale = int(kv_cache.get("q5_stale_steps", 0))
        if len(hist) < 4:
            kv_cache["q5_stale_steps"] = 0
            return False, float("inf")

        m3 = depth_jerk_energy_py(hist)
        slow_ema = kv_cache.get("q5_m3_slow_ema")
        if slow_ema is None:
            slow_new = max(m3, 1e-6)
            kv_cache["q5_m3_slow_ema"] = slow_new
            kv_cache["q5_stale_steps"] = 0
            return False, m3

        # Running slow-EMA normalization prevents saturation under high query-noise regimes
        thresh = self.cfg.d3_norm_kappa * float(slow_ema)
        if self.cfg.query_jerk_refresh_thresh > 0.0:
            thresh = max(thresh, self.cfg.query_jerk_refresh_thresh)
        kv_cache["q5_m3_slow_ema"] = 0.9 * float(slow_ema) + 0.1 * max(m3, 1e-6)

        if (m3 <= thresh) and (stale < self.cfg.d3_max_stale_steps) and (kv_cache.get("q5_cached_topk_blocks") is not None):
            kv_cache["q5_stale_steps"] = stale + 1
            return True, m3
        kv_cache["q5_stale_steps"] = 0
        return False, m3

    def q5_update_and_sparse_mask(
        self,
        *,
        iq_pre: Any,
        iq_rot: Any,
        ik_raw: Any,
        k_layernorm: Any,
        apply_rot_fn: Any,
        past_len: int,
        kv_cache: dict[str, Any] | None,
        commit_kv: bool,
    ) -> Any:
        """Execute full Q5 Block-4 Hadamard-domain Fix A + Pre-RoPE D3-EMA sparse masking.

        Returns additive mask [B, 1, S, T_total] with 0.0 for selected tokens and -1e9 masked.
        """
        import torch

        b, s, n_q_idx, d_idx = iq_rot.shape
        t_total = past_len + s
        c_ratio = self.cfg.compress_ratio

        # Gather rolling tail + new raw keys -> complete 4-token blocks (pool-before-norm!)
        if kv_cache is not None and kv_cache.get("q5_k_tail") is not None:
            k_tail_prev = kv_cache["q5_k_tail"].to(ik_raw.device, dtype=ik_raw.dtype)
            k_stream = torch.cat((k_tail_prev, ik_raw), dim=1)
        else:
            k_stream = ik_raw
        n_stream = int(k_stream.shape[1])
        n_new_blks = n_stream // c_ratio
        rem_tail = n_stream % c_ratio

        prev_blks = kv_cache.get("q5_k_blocks_had") if kv_cache is not None else None
        n_prev_blks = int(prev_blks.shape[1]) if prev_blks is not None else 0

        if n_new_blks > 0:
            k_complete = k_stream[:, : n_new_blks * c_ratio, :, :].reshape(b, n_new_blks, c_ratio, 1, d_idx)
            k_pool = k_complete.to(torch.float32).mean(dim=2).to(ik_raw.dtype)  # [B, n_new, 1, D]
            k_norm = k_layernorm(k_pool)
            blk_starts = [c_ratio * (n_prev_blks + bi) for bi in range(n_new_blks)]
            k_rot = apply_rot_fn(k_norm, blk_starts)
            k_had = qsa_apply_hadamard_blocks_torch(k_rot) if self.cfg.hadamard_domain_scoring else k_rot
            k_comp = self.compress_indexer_key(k_had, already_hadamard=self.cfg.hadamard_domain_scoring)
            self.blocks_compressed += n_new_blks
            k_blks_all = torch.cat((prev_blks.to(k_comp.device), k_comp), dim=1) if prev_blks is not None else k_comp
        else:
            k_blks_all = prev_blks

        k_tail_new = k_stream[:, n_new_blks * c_ratio :, :, :] if rem_tail > 0 else None
        if kv_cache is not None and commit_kv:
            kv_cache["q5_k_blocks_had"] = k_blks_all.detach() if k_blks_all is not None else None
            kv_cache["q5_k_tail"] = k_tail_new.detach() if k_tail_new is not None else None

        n_blks_total = int(k_blks_all.shape[1]) if k_blks_all is not None else 0
        mask = torch.zeros((b, 1, s, t_total), device=iq_rot.device, dtype=torch.float32)
        if n_blks_total <= self.cfg.hard_topk_blocks:
            # All completed blocks fit within sparse budget; update D3-EMA history & count refresh/hit
            if s == 1 and kv_cache is not None and self.cfg.pre_rope_d3_ema:
                q_pre_mean = iq_pre[0, 0].mean(dim=0).detach().to("cpu", torch.float32).tolist()
                is_hit, _ = self._update_pre_rope_d3_ema([float(v) for v in q_pre_mean], kv_cache)
                if is_hit:
                    self.scan_cache_hits += 1
                else:
                    self.scan_refreshes += 1
                    kv_cache["q5_cached_topk_blocks"] = list(range(n_blks_total))
            else:
                self.scan_refreshes += 1
            return mask

        # Hard Top-K block selection in Hadamard domain using DetReduce Fix A 0-ULP ReLU int64
        iq_had = qsa_apply_hadamard_blocks_torch(iq_rot) if self.cfg.hadamard_domain_scoring else iq_rot
        mask.fill_(-1e9)
        for bi_batch in range(b):
            k_mat = k_blks_all[bi_batch, :, 0, :]  # [N_blk, D]
            for s_i in range(s):
                cur_pos = past_len + s_i
                visible_blks = min(n_blks_total, (cur_pos + 1) // c_ratio)
                sel_blocks: list[int]
                if visible_blks <= self.cfg.hard_topk_blocks:
                    sel_blocks = list(range(visible_blks))
                    self.scan_refreshes += 1
                elif s == 1 and bi_batch == 0 and kv_cache is not None and self.cfg.pre_rope_d3_ema:
                    q_pre_mean = iq_pre[0, 0].mean(dim=0).detach().to("cpu", torch.float32).tolist()
                    is_hit, _ = self._update_pre_rope_d3_ema([float(v) for v in q_pre_mean], kv_cache)
                    if is_hit:
                        prev_sel = list(kv_cache["q5_cached_topk_blocks"])
                        # Always include newest completed block on cache hit (O(1) local inclusion)
                        newest = visible_blks - 1
                        if newest >= 0 and newest not in prev_sel:
                            prev_sel.append(newest)
                        sel_blocks = sorted(set(prev_sel))[-self.cfg.hard_topk_blocks :]
                        self.scan_cache_hits += 1
                    else:
                        _, _, sel_blocks = qsa_fix_a_hadamard_scores_torch(
                            iq_had[bi_batch, s_i],
                            k_mat[:visible_blks],
                            k_topk=self.cfg.hard_topk_blocks,
                            asym_bg_lambda=self.cfg.asym_bg_lambda,
                        )
                        kv_cache["q5_cached_topk_blocks"] = list(sel_blocks)
                        self.scan_refreshes += 1
                else:
                    _, _, sel_blocks = qsa_fix_a_hadamard_scores_torch(
                        iq_had[bi_batch, s_i],
                        k_mat[:visible_blks],
                        k_topk=self.cfg.hard_topk_blocks,
                        asym_bg_lambda=self.cfg.asym_bg_lambda,
                    )
                    self.scan_refreshes += 1
                for blk_id in sel_blocks:
                    t0 = blk_id * c_ratio
                    t1 = min(cur_pos + 1, t0 + c_ratio)
                    mask[bi_batch, 0, s_i, t0:t1] = 0.0
                # Always keep rolling tail tokens (<= c_ratio - 1) unmasked
                tail_start = visible_blks * c_ratio
                if tail_start <= cur_pos:
                    mask[bi_batch, 0, s_i, tail_start : cur_pos + 1] = 0.0
        return mask

    def score_and_bias(
        self,
        iq: Any,
        ik_all: Any,
        *,
        kv_cache: dict[str, Any] | None = None,
        deterministic_fix_a: bool = False,
    ) -> Any:
        """Compute pluggable QSA indexer score bias [B, 1, S, T] with Fix A 0-ULP + D3 query-jerk cache."""
        import torch

        b, s, _, _ = iq.shape
        t_len = int(ik_all.shape[1])
        use_fix_a = bool(deterministic_fix_a or self.cfg.deterministic_topk_fix_a)

        # D3 query-jerk adaptive scan cache (only during S=1 decode with established 4-step history)
        if (
            self.cfg.query_jerk_refresh_thresh > 0.0
            and kv_cache is not None
            and s == 1
        ):
            q_vec = [float(v) for v in iq[0, 0].reshape(-1).detach().to("cpu", torch.float32).tolist()]
            hist: list[list[float]] = kv_cache.setdefault("q_idx_hist", [])
            hist.append(q_vec)
            if len(hist) > 4:
                del hist[:-4]
            cached_bias = kv_cache.get("cached_idx_bias")
            if (
                len(hist) == 4
                and cached_bias is not None
                and int(cached_bias.shape[-1]) == t_len - 1
            ):
                jerk = depth_jerk_energy_py(hist)
                if jerk <= self.cfg.query_jerk_refresh_thresh:
                    # Reuse cached prefix bias and compute only the newest key token!
                    new_k = ik_all[:, -1:, :, :]
                    if use_fix_a:
                        prod = iq.to(torch.float32).unsqueeze(3) * new_k.to(torch.float32).unsqueeze(1)
                        new_sc = fix_a_sum_torch(prod, dim=-1).mean(dim=2, keepdim=True)
                    else:
                        new_sc = torch.einsum("bsgd,btkd->bgst", iq.to(torch.float32), new_k.to(torch.float32)).mean(dim=1, keepdim=True)
                    bias = torch.cat((cached_bias.to(new_sc.device), new_sc), dim=-1)
                    kv_cache["cached_idx_bias"] = bias.detach()
                    self.scan_cache_hits += 1
                    return bias

        self.scan_refreshes += 1
        if use_fix_a:
            # iq: [B, S, G, D], ik_all: [B, T, 1, D] -> pairwise products [B, G, S, T, D] -> Fix A sum over D
            prod = iq.permute(0, 2, 1, 3).unsqueeze(3).to(torch.float32) * ik_all.permute(0, 2, 1, 3).unsqueeze(2).to(torch.float32)
            idx_score = fix_a_sum_torch(prod, dim=-1).mean(dim=1, keepdim=True)
        else:
            idx_score = torch.einsum("bsgd,btkd->bgst", iq.to(torch.float32), ik_all.to(torch.float32)).mean(dim=1, keepdim=True)

        # Apply Top-K sparse mask when sequence exceeds top_k_budget (keeps Top-K keys active)
        if t_len > self.cfg.top_k_budget:
            top_vals, top_idx = torch.topk(idx_score, k=self.cfg.top_k_budget, dim=-1)
            sparse_bias = torch.full_like(idx_score, -1e4)
            sparse_bias.scatter_(-1, top_idx, top_vals)
            idx_score = sparse_bias

        if kv_cache is not None and s == 1:
            kv_cache["cached_idx_bias"] = idx_score.detach()
        return idx_score


def quantize_dequant_nvfp4_kv_torch(t: Any) -> Any:
    """Simulate Qwen4 QAT-native NVFP4 (E2M1 block-16 + FP8 E4M3 scale) KV cache quantization."""
    import torch

    orig_shape = t.shape
    orig_dtype = t.dtype
    require(orig_shape[-1] % 16 == 0, "NVFP4_KV_DIM", f"head_dim {orig_shape[-1]} must be multiple of 16")
    x = t.to(torch.float32).reshape(-1, 16)
    amax = x.abs().amax(dim=-1, keepdim=True)
    scale = (amax / E2M1_MAX).clamp_min(1e-8)
    # E2M1 positive levels: {0, 0.5, 1, 1.5, 2, 3, 4, 6}
    lut = torch.tensor(E2M1_POS_VALUES, dtype=torch.float32, device=t.device)
    abs_u = (x / scale).abs().clamp(max=E2M1_MAX)
    idx = (abs_u.unsqueeze(-1) - lut).abs().argmin(dim=-1)
    q_mag = lut[idx]
    dq = torch.where(x < 0.0, -q_mag, q_mag) * scale
    return dq.reshape(orig_shape).to(orig_dtype)


def build_qwen4_text_model(cfg: Qwen4ArchConfig, *, dtype: Any = None) -> Any:
    """Construct faithful Qwen4-35B-A3B topology PyTorch model using exact upstream state_dict keys.

    Exact upstream tensor hierarchy:
      - model.language_model.embed_tokens.weight
      - model.language_model.hyper_connection_mixer.{hc_norm, input_mix_weight_down, input_mix_weight_up}.weight
      - model.language_model.layers.{L}.{attn,mlp}_hyper_connection.{hc_norm, input_mix_weight_down, input_mix_weight_up, block_inject_weight}.weight
      - model.language_model.layers.{L}.linear_attn.{in_proj_qkv, in_proj_z, in_proj_a, in_proj_b, conv1d, A_log, dt_bias, norm, out_proj}
      - model.language_model.layers.{L}.self_attn.{q_proj, k_proj, v_proj, o_proj, q_norm, k_norm, indexer.{index_qk_proj, q_layernorm, k_layernorm}}
      - model.language_model.layers.{ple_layer_idx}.ple.{ple_embedding.{ngram_embedding.shard_*, layer_multipliers, ngram_heads_offsets, ngram_heads_vocab_sizes}, key_proj, value_proj, conv1d, norm_conv, norm_key, norm_query}
      - model.language_model.layers.{L}.mlp.{gate, experts.{gate_up_proj, down_proj}, shared_expert.{gate_proj, up_proj, down_proj}, shared_expert_gate}
      - lm_head.weight
    """
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    work_dtype = dtype if dtype is not None else torch.float32

    class RMSNorm(nn.Module):
        def __init__(self, dim: int, eps: float = 1e-6) -> None:
            super().__init__()
            self.eps = float(eps)
            self.weight = nn.Parameter(torch.ones(dim, dtype=work_dtype))

        def forward(self, x: Any) -> Any:
            acc_dt = torch.float64 if x.dtype == torch.float64 else torch.float32
            xf = x.to(acc_dt)
            inv_rms = torch.rsqrt((xf * xf).mean(dim=-1, keepdim=True) + self.eps)
            return (xf * inv_rms).to(x.dtype) * self.weight.to(x.dtype)

    class GatedResidualHC(nn.Module):
        """4-stream GatedResidual hyper-connection (matches Qwen4MoeTextGatedResidual)."""

        def __init__(self, *, has_inject: bool = True) -> None:
            super().__init__()
            dim_4 = cfg.hc_count * cfg.hidden_size
            self.hc_norm = RMSNorm(dim_4, eps=cfg.rms_norm_eps)
            self.input_mix_weight_down = nn.Linear(dim_4, cfg.hc_lowrank, bias=False, dtype=work_dtype)
            self.input_mix_weight_up = nn.Linear(cfg.hc_lowrank, dim_4, bias=False, dtype=work_dtype)
            self.has_inject = has_inject
            if has_inject:
                self.block_inject_weight = nn.Linear(dim_4, cfg.hc_count, bias=False, dtype=work_dtype)

        def mix_streams(self, streams: Any) -> tuple[Any, Any]:
            # streams: [B, S, hc_count, H]
            b, s, c, h = streams.shape
            flat = streams.reshape(b, s, c * h)
            normed = self.hc_norm(flat)
            gate = torch.sigmoid(self.input_mix_weight_up(self.input_mix_weight_down(normed)))
            mixed = (flat * gate).reshape(b, s, c, h)
            block_in = mixed.mean(dim=-2)  # [B, S, H]
            return mixed, block_in

        def inject(self, streams: Any, block_out: Any) -> Any:
            b, s, c, h = streams.shape
            flat = streams.reshape(b, s, c * h)
            w_inj = torch.sigmoid(self.block_inject_weight(self.hc_norm(flat)))  # [B, S, C]
            return streams + w_inj.unsqueeze(-1) * block_out.unsqueeze(-2)

    class GDNLinearAttention(nn.Module):
        """Gated DeltaNet recurrent linear attention (supports Read-Only Shadow-GDN during SiliLoop)."""

        def __init__(self) -> None:
            super().__init__()
            self.in_proj_qkv = nn.Linear(cfg.hidden_size, cfg.gdn_qkv_dim, bias=False, dtype=work_dtype)
            self.in_proj_z = nn.Linear(cfg.hidden_size, cfg.gdn_v_dim, bias=False, dtype=work_dtype)
            self.in_proj_a = nn.Linear(cfg.hidden_size, cfg.linear_num_value_heads, bias=False, dtype=work_dtype)
            self.in_proj_b = nn.Linear(cfg.hidden_size, cfg.linear_num_value_heads, bias=False, dtype=work_dtype)
            self.conv1d = nn.Conv1d(
                cfg.gdn_qkv_dim,
                cfg.gdn_qkv_dim,
                kernel_size=cfg.linear_conv_kernel_dim,
                groups=cfg.gdn_qkv_dim,
                bias=False,
                dtype=work_dtype,
            )
            self.A_log = nn.Parameter(torch.zeros(cfg.linear_num_value_heads, dtype=work_dtype))
            self.dt_bias = nn.Parameter(torch.zeros(cfg.linear_num_value_heads, dtype=work_dtype))
            self.norm = RMSNorm(cfg.linear_value_head_dim, eps=cfg.rms_norm_eps)
            self.out_proj = nn.Linear(cfg.gdn_v_dim, cfg.hidden_size, bias=False, dtype=work_dtype)

        def forward(
            self,
            x: Any,
            *,
            state: dict[str, Any] | None = None,
            commit_state: bool = True,
            lora_out: Any = None,
            pass_idx: int = 0,
        ) -> Any:
            b, s, _ = x.shape
            qkv = self.in_proj_qkv(x)  # [B, S, qkv_dim]
            z = self.in_proj_z(x)      # [B, S, v_dim]
            a_val = self.in_proj_a(x)  # [B, S, n_v]
            b_val = self.in_proj_b(x)  # [B, S, n_v]

            # Causal depthwise conv1d using rolling conv_state (Read-Only if commit_state=False!)
            k_sz = cfg.linear_conv_kernel_dim
            qkv_t = qkv.transpose(1, 2)  # [B, C, S]
            if state is not None and state.get("conv") is not None:
                prev_conv = state["conv"].to(qkv_t.dtype)
            else:
                prev_conv = torch.zeros(b, cfg.gdn_qkv_dim, k_sz - 1, dtype=qkv_t.dtype, device=x.device)
            cat_conv = torch.cat((prev_conv, qkv_t), dim=-1)
            conv_out = F.conv1d(cat_conv, self.conv1d.weight.to(qkv_t.dtype), groups=cfg.gdn_qkv_dim)
            new_conv = cat_conv[:, :, -(k_sz - 1) :].detach().clone()
            conv_act = F.silu(conv_out.transpose(1, 2))  # [B, S, qkv_dim]

            nk = cfg.linear_num_key_heads
            dk = cfg.linear_key_head_dim
            nv = cfg.linear_num_value_heads
            dv = cfg.linear_value_head_dim
            q_dim = nk * dk
            q_raw, k_raw, v_raw = torch.split(conv_act, (q_dim, q_dim, nv * dv), dim=-1)
            # Repeat Q/K heads to match nv value heads (GQA-style 16->32 in real Qwen4, 2->4 in mock)
            rep = nv // nk
            q = q_raw.reshape(b, s, nk, dk).repeat_interleave(rep, dim=2)
            k = k_raw.reshape(b, s, nk, dk).repeat_interleave(rep, dim=2)
            v = v_raw.reshape(b, s, nv, dv)
            # L2 normalize q, k in high precision (FP64 if x is FP64, else FP32) for delta rule stability
            acc_dt = torch.float64 if x.dtype == torch.float64 else torch.float32
            q_f = F.normalize(q.to(acc_dt), dim=-1, eps=1e-6)
            k_f = F.normalize(k.to(acc_dt), dim=-1, eps=1e-6)
            v_f = v.to(acc_dt)

            decay = torch.exp(-torch.exp(self.A_log.to(acc_dt)) * F.softplus(a_val.to(acc_dt) + self.dt_bias.to(acc_dt)))
            beta = torch.sigmoid(b_val.to(acc_dt))

            # High-precision recurrent state S: [B, nv, dk, dv]
            if state is not None and state.get("S") is not None:
                # Read-only Shadow-GDN: clone only in working register/local var when commit_state=False!
                s_mat = state["S"].to(acc_dt)
                if not commit_state:
                    s_mat = s_mat.clone()
            else:
                s_mat = torch.zeros(b, nv, dk, dv, dtype=acc_dt, device=x.device)

            ys: list[Any] = []
            for t in range(s):
                g_t = decay[:, t, :, None, None]
                b_t = beta[:, t, :, None]
                k_t = k_f[:, t]  # [B, nv, dk]
                v_t = v_f[:, t]  # [B, nv, dv]
                q_t = q_f[:, t]  # [B, nv, dk]
                s_dec = s_mat * g_t
                pred_v = torch.einsum("bnhd,bnh->bnd", s_dec, k_t)
                delta_v = b_t * (v_t - pred_v)
                s_next = s_dec + torch.einsum("bnh,bnd->bnhd", k_t, delta_v)
                y_t = torch.einsum("bnhd,bnh->bnd", s_next, q_t)
                ys.append(y_t)
                s_mat = s_next

            if state is not None and commit_state:
                state["S"] = s_mat.detach()
                state["conv"] = new_conv

            y = torch.stack(ys, dim=1).to(x.dtype)  # [B, S, nv, dv]
            y_norm = self.norm(y) * F.silu(z.reshape(b, s, nv, dv))
            y_flat = y_norm.reshape(b, s, nv * dv)
            out = self.out_proj(y_flat)
            if lora_out is not None:
                out = out + lora_out(y_flat, pass_idx)
            return out

    class QSAIndexer(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            out_dim = (cfg.indexer_n_heads + cfg.indexer_kv_heads) * cfg.indexer_head_dim
            self.index_qk_proj = nn.Linear(cfg.hidden_size, out_dim, bias=False, dtype=work_dtype)
            self.q_layernorm = RMSNorm(cfg.indexer_head_dim, eps=cfg.rms_norm_eps)
            self.k_layernorm = RMSNorm(cfg.indexer_head_dim, eps=cfg.rms_norm_eps)

        def forward_raw(self, x: Any) -> tuple[Any, Any]:
            """Return (iq_pre_rope_normed, ik_raw_unnormed) for Q5 Block-4 pool-before-norm pipeline."""
            b, s, _ = x.shape
            qk = self.index_qk_proj(x)
            qd = cfg.indexer_n_heads * cfg.indexer_head_dim
            iq_pre = self.q_layernorm(qk[..., :qd].reshape(b, s, cfg.indexer_n_heads, cfg.indexer_head_dim))
            ik_raw = qk[..., qd:].reshape(b, s, cfg.indexer_kv_heads, cfg.indexer_head_dim)
            return iq_pre, ik_raw

        def forward(self, x: Any) -> tuple[Any, Any]:
            iq_pre, ik_raw = self.forward_raw(x)
            ik = self.k_layernorm(ik_raw)
            return iq_pre, ik

    class QSAFullAttention(nn.Module):
        """Qwen4 Sparse Full Attention with sigmoid output gate, QK-norm, NVFP4 KV cache, and indexer."""

        def __init__(self) -> None:
            super().__init__()
            self.q_proj = nn.Linear(cfg.hidden_size, 2 * cfg.num_attention_heads * cfg.head_dim, bias=False, dtype=work_dtype)
            self.k_proj = nn.Linear(cfg.hidden_size, cfg.num_key_value_heads * cfg.head_dim, bias=False, dtype=work_dtype)
            self.v_proj = nn.Linear(cfg.hidden_size, cfg.num_key_value_heads * cfg.head_dim, bias=False, dtype=work_dtype)
            self.o_proj = nn.Linear(cfg.num_attention_heads * cfg.head_dim, cfg.hidden_size, bias=False, dtype=work_dtype)
            self.q_norm = RMSNorm(cfg.head_dim, eps=cfg.rms_norm_eps)
            self.k_norm = RMSNorm(cfg.head_dim, eps=cfg.rms_norm_eps)
            self.indexer = QSAIndexer()

        def forward(
            self,
            x: Any,
            *,
            kv_cache: dict[str, Any] | None = None,
            commit_kv: bool = True,
            nvfp4_kv: bool = True,
            deterministic_fix_a: bool = False,
            qsa_indexer_backend: QSAIndexerBackend | None = None,
            lora_out: Any = None,
            pass_idx: int = 0,
            max_seq_cap: int = 65536,
        ) -> Any:
            b, s, _ = x.shape
            nq = cfg.num_attention_heads
            nkv = cfg.num_key_value_heads
            hd = cfg.head_dim
            qg = self.q_proj(x).reshape(b, s, nq, 2 * hd)
            q_raw, gate_raw = torch.split(qg, (hd, hd), dim=-1)
            q = self.q_norm(q_raw)
            k = self.k_norm(self.k_proj(x).reshape(b, s, nkv, hd))
            v = self.v_proj(x).reshape(b, s, nkv, hd)
            use_q5 = (qsa_indexer_backend is not None) and bool(qsa_indexer_backend.cfg.q5_block4)
            if use_q5:
                iq_pre, ik_raw = self.indexer.forward_raw(x)
                ik = self.indexer.k_layernorm(ik_raw)
            else:
                iq_pre, ik = self.indexer(x)
                ik_raw = None
                if qsa_indexer_backend is not None:
                    ik = qsa_indexer_backend.compress_indexer_key(ik)

            # Apply partial RoPE in high precision (FP64 if x is FP64, else FP32) on first 25% of head_dim
            acc_dt = torch.float64 if x.dtype == torch.float64 else torch.float32
            past_len = int(kv_cache["k"].shape[1]) if (kv_cache is not None and kv_cache.get("k") is not None) else 0
            require(0 <= past_len and past_len + s <= max_seq_cap, "KV_POS_OOB", f"pos {past_len}+{s} > {max_seq_cap}")
            rot_dim = max(2, (hd // 4) & ~1)
            pos = torch.arange(past_len, past_len + s, device=x.device, dtype=acc_dt)
            inv_freq = 1.0 / (10000000.0 ** (torch.arange(0, rot_dim, 2, device=x.device, dtype=acc_dt) / float(rot_dim)))
            freqs = torch.outer(pos, inv_freq)
            cos_f = torch.cos(freqs)[None, :, None, :]
            sin_f = torch.sin(freqs)[None, :, None, :]

            def _apply_rot(t: Any) -> Any:
                t_hi = t.to(acc_dt)
                t_r, t_p = t_hi[..., :rot_dim], t_hi[..., rot_dim:]
                t1, t2 = t_r[..., 0::2], t_r[..., 1::2]
                out_r = torch.stack((t1 * cos_f - t2 * sin_f, t1 * sin_f + t2 * cos_f), dim=-1).flatten(-2)
                return torch.cat((out_r, t_p), dim=-1).to(t.dtype)

            def _apply_rot_idx(t: Any, pos_seq: Sequence[int]) -> Any:
                idx_rot = max(2, (cfg.indexer_head_dim // 2) & ~1)
                p_t = torch.tensor(pos_seq, device=t.device, dtype=acc_dt)
                inv_f = 1.0 / (10000000.0 ** (torch.arange(0, idx_rot, 2, device=t.device, dtype=acc_dt) / float(idx_rot)))
                fr = torch.outer(p_t, inv_f)
                cf = torch.cos(fr)[None, :, None, :]
                sf = torch.sin(fr)[None, :, None, :]
                t_hi = t.to(acc_dt)
                t_r, t_p = t_hi[..., :idx_rot], t_hi[..., idx_rot:]
                t1, t2 = t_r[..., 0::2], t_r[..., 1::2]
                out_r = torch.stack((t1 * cf - t2 * sf, t1 * sf + t2 * cf), dim=-1).flatten(-2)
                return torch.cat((out_r, t_p), dim=-1).to(t.dtype)

            q = _apply_rot(q)
            k = _apply_rot(k)

            k_store = quantize_dequant_nvfp4_kv_torch(k) if nvfp4_kv else k
            v_store = quantize_dequant_nvfp4_kv_torch(v) if nvfp4_kv else v

            if kv_cache is not None and kv_cache.get("k") is not None:
                k_all = torch.cat((kv_cache["k"].to(k.dtype), k_store), dim=1)
                v_all = torch.cat((kv_cache["v"].to(v.dtype), v_store), dim=1)
                ik_all = torch.cat((kv_cache["ik"].to(ik.dtype), ik), dim=1)
            else:
                k_all, v_all, ik_all = k_store, v_store, ik

            if kv_cache is not None and commit_kv:
                kv_cache["k"] = k_all.detach()
                kv_cache["v"] = v_all.detach()
                kv_cache["ik"] = ik_all.detach()

            rep = nq // nkv
            k_rep = k_all.repeat_interleave(rep, dim=2)  # [B, T, nq, hd]
            v_rep = v_all.repeat_interleave(rep, dim=2)
            t_len = int(k_all.shape[1])

            # Compute causal attention scores in high precision + pluggable sparse indexer
            scores = torch.einsum("bsnd,btnd->bnst", q.to(acc_dt), k_rep.to(acc_dt)) / math.sqrt(float(hd))
            if use_q5 and qsa_indexer_backend is not None:
                iq_rot = _apply_rot_idx(iq_pre, list(range(past_len, past_len + s)))
                q5_mask = qsa_indexer_backend.q5_update_and_sparse_mask(
                    iq_pre=iq_pre,
                    iq_rot=iq_rot,
                    ik_raw=ik_raw,
                    k_layernorm=self.indexer.k_layernorm,
                    apply_rot_fn=_apply_rot_idx,
                    past_len=past_len,
                    kv_cache=kv_cache,
                    commit_kv=commit_kv,
                ).to(acc_dt)
                scores = scores + q5_mask
            elif qsa_indexer_backend is not None:
                idx_score = qsa_indexer_backend.score_and_bias(
                    iq_pre, ik_all, kv_cache=kv_cache if commit_kv else None, deterministic_fix_a=deterministic_fix_a
                ).to(acc_dt)
                scores = scores + 0.01 * idx_score
            else:
                idx_score = torch.einsum("bsgd,btkd->bgst", iq_pre.to(acc_dt), ik_all.to(acc_dt)).mean(dim=1, keepdim=True)
                scores = scores + 0.01 * idx_score
            # Causal mask
            q_pos = torch.arange(past_len, past_len + s, device=x.device)[:, None]
            k_pos = torch.arange(0, t_len, device=x.device)[None, :]
            mask = k_pos > q_pos
            scores = scores.masked_fill(mask[None, None, :, :], -1e9)
            probs = torch.softmax(scores, dim=-1)

            if deterministic_fix_a:
                # 0-ULP deterministic weighted sum over t using DetReduce Fix A
                weighted = probs.unsqueeze(-1) * v_rep.permute(0, 2, 1, 3).unsqueeze(2).to(torch.float32)
                attn_out = fix_a_sum_torch(weighted, dim=-2).permute(0, 2, 1, 3).to(x.dtype)
            else:
                attn_out = torch.einsum("bnst,btnd->bsnd", probs, v_rep.to(acc_dt)).to(x.dtype)

            gated = (attn_out * torch.sigmoid(gate_raw)).reshape(b, s, nq * hd)
            out = self.o_proj(gated)
            if lora_out is not None:
                out = out + lora_out(gated, pass_idx)
            return out

    class PLENgramEmbedding(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            # Sharded CPU-PLE table matching upstream ngram_embedding.shard_{0..S-1}.weight
            total_rows = cfg.ple_num_heads * cfg.ple_vocab_per_head
            rows_per_shard = total_rows // cfg.ple_shards
            require(rows_per_shard * cfg.ple_shards == total_rows, "PLE_SHARD_DIV", "PLE rows must divide by shards")
            self.ngram_embedding = nn.ModuleDict(
                {
                    f"shard_{i}": nn.Embedding(rows_per_shard, cfg.ple_head_dim, dtype=work_dtype)
                    for i in range(cfg.ple_shards)
                }
            )
            self.register_buffer("layer_multipliers", torch.tensor([1315423911, 2654435761, 2246822519], dtype=torch.int64))
            offsets = [h * cfg.ple_vocab_per_head for h in range(cfg.ple_num_heads)]
            sizes = [cfg.ple_vocab_per_head for _ in range(cfg.ple_num_heads)]
            self.register_buffer("ngram_heads_offsets", torch.tensor(offsets, dtype=torch.int64))
            self.register_buffer("ngram_heads_vocab_sizes", torch.tensor(sizes, dtype=torch.int64))

        def lookup_cpu(self, input_ids: Any, *, prev_token_ids: Any = None) -> Any:
            # input_ids: [B, S] int64 -> deterministic n-gram hash lookup across ple_num_heads
            ids_cpu = input_ids.detach().to(device="cpu", dtype=torch.int64)
            b, s = ids_cpu.shape
            m0 = int(self.layer_multipliers[0].item())
            m1 = int(self.layer_multipliers[1].item())
            first_prev = (
                prev_token_ids.detach().to(device="cpu", dtype=torch.int64)
                if prev_token_ids is not None
                else torch.zeros(b, 1, dtype=torch.int64)
            )
            prev_ids = torch.cat((first_prev, ids_cpu[:, :-1]), dim=1)
            rows_per_shard = int(self.ngram_embedding["shard_0"].weight.shape[0])
            head_outs: list[Any] = []
            for h in range(cfg.ple_num_heads):
                off = int(self.ngram_heads_offsets[h].item())
                vsz = int(self.ngram_heads_vocab_sizes[h].item())
                hashed = ((ids_cpu * m0 + prev_ids * m1 + (h + 1) * 1000003) & 0x7FFFFFFF) % vsz
                global_idx = off + hashed
                flat_g = global_idx.reshape(-1)
                sh_i = flat_g // rows_per_shard
                loc_i = flat_g - sh_i * rows_per_shard
                h_out = torch.empty((flat_g.numel(), cfg.ple_head_dim), dtype=self.ngram_embedding["shard_0"].weight.dtype)
                for s_k in torch.unique(sh_i).tolist():
                    m_s = sh_i == s_k
                    h_out[m_s] = self.ngram_embedding[f"shard_{int(s_k)}"].weight.to(device="cpu")[loc_i[m_s]]
                head_outs.append(h_out.reshape(b, s, cfg.ple_head_dim))
            return torch.cat(head_outs, dim=-1).to(device=input_ids.device)

    class PLEModule(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            dim_4 = cfg.hc_count * cfg.hidden_size
            self.ple_embedding = PLENgramEmbedding()
            self.key_proj = nn.Linear(cfg.ple_embed_dim, dim_4, bias=False, dtype=work_dtype)
            self.value_proj = nn.Linear(cfg.ple_embed_dim, cfg.hidden_size, bias=False, dtype=work_dtype)
            self.conv1d = nn.Conv1d(
                dim_4, dim_4, kernel_size=cfg.ple_conv_kernel_size, groups=dim_4, bias=False, dtype=work_dtype
            )
            self.norm_conv = RMSNorm(dim_4, eps=cfg.rms_norm_eps)
            self.norm_key = RMSNorm(dim_4, eps=cfg.rms_norm_eps)
            self.norm_query = RMSNorm(dim_4, eps=cfg.rms_norm_eps)

        def forward(self, streams: Any, input_ids: Any, *, ple_state: dict[str, Any] | None = None, commit_state: bool = True) -> Any:
            b, s, c, h = streams.shape
            prev_tok = ple_state.get("last_token_id") if ple_state is not None else None
            ple_e = self.ple_embedding.lookup_cpu(input_ids, prev_token_ids=prev_tok).to(streams.dtype)  # [B, S, ple_embed_dim]
            k = self.norm_key(self.key_proj(ple_e))       # [B, S, 4*H]
            v = self.value_proj(ple_e)                    # [B, S, H]
            q = self.norm_query(streams.reshape(b, s, c * h))
            k_sz = cfg.ple_conv_kernel_size
            q_t = q.transpose(1, 2)
            if ple_state is not None and ple_state.get("conv") is not None:
                prev_c = ple_state["conv"].to(q_t.dtype)
            else:
                prev_c = torch.zeros(b, c * h, k_sz - 1, dtype=q_t.dtype, device=streams.device)
            cat_c = torch.cat((prev_c, q_t), dim=-1)
            c_out = self.norm_conv(F.conv1d(cat_c, self.conv1d.weight.to(q_t.dtype), groups=c * h).transpose(1, 2))
            if ple_state is not None and commit_state:
                ple_state["conv"] = cat_c[:, :, -(k_sz - 1) :].detach().clone()
                ple_state["last_token_id"] = input_ids[:, -1:].detach().clone()
            gate = torch.sigmoid((c_out * k).mean(dim=-1, keepdim=True))  # [B, S, 1]
            return streams + (gate * v).unsqueeze(-2)

    class RoutedExperts(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.gate_up_proj = nn.Parameter(
                torch.empty(cfg.num_experts, 2 * cfg.moe_intermediate_size, cfg.hidden_size, dtype=work_dtype)
            )
            self.down_proj = nn.Parameter(
                torch.empty(cfg.num_experts, cfg.hidden_size, cfg.moe_intermediate_size, dtype=work_dtype)
            )

    class SharedExpert(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.gate_proj = nn.Linear(cfg.hidden_size, cfg.shared_expert_intermediate_size, bias=False, dtype=work_dtype)
            self.up_proj = nn.Linear(cfg.hidden_size, cfg.shared_expert_intermediate_size, bias=False, dtype=work_dtype)
            self.down_proj = nn.Linear(cfg.shared_expert_intermediate_size, cfg.hidden_size, bias=False, dtype=work_dtype)

        def forward(self, x: Any) -> Any:
            return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))

    class Qwen4MoEMLP(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.gate = nn.Linear(cfg.hidden_size, cfg.num_experts, bias=False, dtype=work_dtype)
            self.experts = RoutedExperts()
            self.shared_expert = SharedExpert()
            self.shared_expert_gate = nn.Linear(cfg.hidden_size, 1, bias=False, dtype=work_dtype)

        def forward(
            self,
            x: Any,
            *,
            layer_idx: int,
            moe_cache: Hyst2MoECache256 | None = None,
            expert_hist: list[int] | None = None,
            deterministic_fix_a: bool = False,
        ) -> Any:
            b, s, h = x.shape
            x_flat = x.reshape(b * s, h)
            acc_dt = torch.float64 if x.dtype == torch.float64 else torch.float32
            logits = self.gate(x_flat).to(acc_dt)
            probs = torch.softmax(logits, dim=-1)
            top_w, top_idx = torch.topk(probs, k=cfg.top_k, dim=-1)
            top_w = top_w / top_w.sum(dim=-1, keepdim=True).clamp_min(1e-12)

            if moe_cache is not None:
                moe_cache.access_experts(layer_idx, [int(e) for e in top_idx.reshape(-1).tolist()])
            if expert_hist is not None:
                for e in top_idx.reshape(-1).tolist():
                    expert_hist[int(e)] += 1

            # Token-centric deterministic gather (avoids nondeterministic scatter index_add_!)
            w_gu = self.experts.gate_up_proj.to(x.dtype)  # [E, 2*I, H]
            w_dn = self.experts.down_proj.to(x.dtype)     # [E, H, I]
            interm = cfg.moe_intermediate_size
            tok_contribs: list[Any] = []
            for k_i in range(cfg.top_k):
                e_ids = top_idx[:, k_i]  # [N]
                gu_sel = w_gu[e_ids]     # [N, 2*I, H]
                dn_sel = w_dn[e_ids]     # [N, H, I]
                proj = torch.bmm(gu_sel, x_flat.unsqueeze(-1)).squeeze(-1)  # [N, 2*I]
                g_p, u_p = proj[:, :interm], proj[:, interm:]
                act = F.silu(g_p) * u_p
                e_out = torch.bmm(dn_sel, act.unsqueeze(-1)).squeeze(-1)    # [N, H]
                tok_contribs.append(e_out * top_w[:, k_i : k_i + 1].to(x.dtype))

            stacked = torch.stack(tok_contribs, dim=1)  # [N, top_k, H]
            if deterministic_fix_a:
                routed_out = fix_a_sum_torch(stacked, dim=1).to(x.dtype)
            else:
                routed_out = stacked.sum(dim=1)

            sh_gate = torch.sigmoid(self.shared_expert_gate(x_flat))
            sh_out = sh_gate * self.shared_expert(x_flat)
            return (routed_out + sh_out).reshape(b, s, h)

    class Qwen4DecoderLayer(nn.Module):
        def __init__(self, layer_idx: int) -> None:
            super().__init__()
            self.layer_idx = layer_idx
            self.is_qsa = ((layer_idx + 1) % cfg.full_attention_interval) == 0
            self.attn_hyper_connection = GatedResidualHC(has_inject=True)
            if self.is_qsa:
                self.self_attn = QSAFullAttention()
            else:
                self.linear_attn = GDNLinearAttention()
            if layer_idx == cfg.ple_layer_idx:
                self.ple = PLEModule()
            self.mlp_hyper_connection = GatedResidualHC(has_inject=True)
            self.mlp = Qwen4MoEMLP()

        def forward(
            self,
            streams: Any,
            input_ids: Any,
            *,
            layer_cache: dict[str, Any] | None = None,
            moe_cache: Hyst2MoECache256 | None = None,
            expert_hist: list[int] | None = None,
            commit_state: bool = True,
            nvfp4_kv: bool = True,
            deterministic_fix_a: bool = False,
            qsa_indexer_backend: QSAIndexerBackend | None = None,
            lora_out: Any = None,
            pass_idx: int = 0,
        ) -> Any:
            mixed, block_in = self.attn_hyper_connection.mix_streams(streams)
            if self.is_qsa:
                attn_out = self.self_attn(
                    block_in,
                    kv_cache=layer_cache,
                    commit_kv=commit_state,
                    nvfp4_kv=nvfp4_kv,
                    deterministic_fix_a=deterministic_fix_a,
                    qsa_indexer_backend=qsa_indexer_backend,
                    lora_out=lora_out,
                    pass_idx=pass_idx,
                )
            else:
                attn_out = self.linear_attn(
                    block_in,
                    state=layer_cache,
                    commit_state=commit_state,
                    lora_out=lora_out,
                    pass_idx=pass_idx,
                )
            streams = self.attn_hyper_connection.inject(mixed, attn_out)
            if hasattr(self, "ple"):
                ple_st = layer_cache.setdefault("ple", {}) if layer_cache is not None else None
                streams = self.ple(streams, input_ids, ple_state=ple_st, commit_state=commit_state)
            mixed_m, mlp_in = self.mlp_hyper_connection.mix_streams(streams)
            mlp_out = self.mlp(
                mlp_in,
                layer_idx=self.layer_idx,
                moe_cache=moe_cache,
                expert_hist=expert_hist,
                deterministic_fix_a=deterministic_fix_a,
            )
            return self.mlp_hyper_connection.inject(mixed_m, mlp_out)

    class Qwen4LanguageModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.embed_tokens = nn.Embedding(cfg.vocab_size, cfg.hidden_size, dtype=work_dtype)
            self.layers = nn.ModuleList([Qwen4DecoderLayer(i) for i in range(cfg.num_layers)])
            self.hyper_connection_mixer = GatedResidualHC(has_inject=False)

    class Qwen4ModelWrapper(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.language_model = Qwen4LanguageModel()

    class Qwen4ForCausalLM(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.cfg = cfg
            self.model = Qwen4ModelWrapper()
            self.lm_head = nn.Linear(cfg.hidden_size, cfg.vocab_size, bias=False, dtype=work_dtype)

        def forward(
            self,
            input_ids: Any,
            *,
            caches: list[dict[str, Any]] | None = None,
            moe_cache: Hyst2MoECache256 | None = None,
            expert_hists: list[list[int]] | None = None,
            nvfp4_kv: bool = True,
            deterministic_fix_a: bool = False,
            qsa_indexer_backend: QSAIndexerBackend | None = None,
            sililoop_cfg: SiliLoopV4Config | None = None,
            sililoop_adapters: Mapping[int, Any] | None = None,
        ) -> tuple[Any, dict[str, Any]]:
            # Clamp IDs strictly into [0, vocab_size) & match embedding dtype to hidden dtype
            safe_ids = torch.remainder(input_ids.to(torch.int64), cfg.vocab_size)
            w_emb = self.model.language_model.embed_tokens.weight
            require(
                tuple(w_emb.shape) == (cfg.vocab_size, cfg.hidden_size),
                "EMB_SHAPE_MISMATCH",
                f"{tuple(w_emb.shape)} != {(cfg.vocab_size, cfg.hidden_size)}",
            )
            require(
                tuple(self.lm_head.weight.shape) == (cfg.vocab_size, cfg.hidden_size),
                "LM_HEAD_SHAPE_MISMATCH",
                f"{tuple(self.lm_head.weight.shape)} != {(cfg.vocab_size, cfg.hidden_size)}",
            )
            h0 = F.embedding(safe_ids, w_emb.to(device=safe_ids.device, dtype=self.lm_head.weight.dtype))
            # Broadcast into 4-stream hyper-connection state [B, S, hc_count, H]
            streams = h0.unsqueeze(-2).expand(-1, -1, cfg.hc_count, -1).clone()

            loop_telemetry: dict[str, Any] = {"enabled": False, "passes_executed": 1, "halt_decisions": []}
            layers = self.model.language_model.layers

            if sililoop_cfg is not None and sililoop_cfg.enabled and sililoop_cfg.max_passes > 1:
                loop_telemetry["enabled"] = True
                # Prefix layers [0 .. core_start)
                for l_idx in range(0, sililoop_cfg.core_start):
                    streams = layers[l_idx](
                        streams,
                        safe_ids,
                        layer_cache=caches[l_idx] if caches is not None else None,
                        moe_cache=moe_cache,
                        expert_hist=expert_hists[l_idx] if expert_hists is not None else None,
                        commit_state=True,
                        nvfp4_kv=nvfp4_kv,
                        deterministic_fix_a=deterministic_fix_a,
                        qsa_indexer_backend=qsa_indexer_backend,
                    )
                # Recurrent core [core_start .. core_end): Read-Only Shadow-GDN & 0-B KV on inner passes!
                prev_vec: list[float] | None = None
                prev_delta: list[float] | None = None
                h_hist: list[list[float]] = []
                passes_run = 0
                for p_idx in range(sililoop_cfg.max_passes):
                    is_final = p_idx == (sililoop_cfg.max_passes - 1)
                    # Determine whether this pass should commit state (if halted early, commit on that pass)
                    trial_streams = streams
                    for l_idx in range(sililoop_cfg.core_start, sililoop_cfg.core_end):
                        adapter = sililoop_adapters.get(l_idx) if sililoop_adapters is not None else None
                        trial_streams = layers[l_idx](
                            trial_streams,
                            safe_ids,
                            layer_cache=caches[l_idx] if caches is not None else None,
                            moe_cache=moe_cache,
                            expert_hist=expert_hists[l_idx] if expert_hists is not None else None,
                            commit_state=is_final,
                            nvfp4_kv=nvfp4_kv,
                            deterministic_fix_a=deterministic_fix_a,
                            qsa_indexer_backend=qsa_indexer_backend,
                            lora_out=adapter,
                            pass_idx=p_idx,
                        )
                    passes_run = p_idx + 1
                    cur_vec = [float(v) for v in trial_streams[0, -1].mean(dim=0).detach().to("cpu", torch.float32).tolist()]
                    h_hist.append(cur_vec)
                    if prev_vec is not None:
                        dec = evaluate_d3_m3_halt_py(
                            prev_vec, cur_vec, prev_delta=prev_delta, h_hist=h_hist, pass_idx=passes_run, cfg=sililoop_cfg
                        )
                        loop_telemetry["halt_decisions"].append(dec)
                        prev_delta = [b - a for a, b in zip(prev_vec, cur_vec)]
                        if dec["should_halt"] and not is_final:
                            # Commit final state on this early-exit pass
                            for l_idx in range(sililoop_cfg.core_start, sililoop_cfg.core_end):
                                adapter = sililoop_adapters.get(l_idx) if sililoop_adapters is not None else None
                                streams = layers[l_idx](
                                    streams,
                                    safe_ids,
                                    layer_cache=caches[l_idx] if caches is not None else None,
                                    moe_cache=moe_cache,
                                    expert_hist=expert_hists[l_idx] if expert_hists is not None else None,
                                    commit_state=True,
                                    nvfp4_kv=nvfp4_kv,
                                    deterministic_fix_a=deterministic_fix_a,
                                    qsa_indexer_backend=qsa_indexer_backend,
                                    lora_out=adapter,
                                    pass_idx=p_idx,
                                )
                            break
                    streams = trial_streams
                    prev_vec = cur_vec
                loop_telemetry["passes_executed"] = passes_run
                # Suffix layers [core_end .. num_layers)
                for l_idx in range(sililoop_cfg.core_end, cfg.num_layers):
                    streams = layers[l_idx](
                        streams,
                        safe_ids,
                        layer_cache=caches[l_idx] if caches is not None else None,
                        moe_cache=moe_cache,
                        expert_hist=expert_hists[l_idx] if expert_hists is not None else None,
                        commit_state=True,
                        nvfp4_kv=nvfp4_kv,
                        deterministic_fix_a=deterministic_fix_a,
                        qsa_indexer_backend=qsa_indexer_backend,
                    )
            else:
                for l_idx in range(cfg.num_layers):
                    streams = layers[l_idx](
                        streams,
                        safe_ids,
                        layer_cache=caches[l_idx] if caches is not None else None,
                        moe_cache=moe_cache,
                        expert_hist=expert_hists[l_idx] if expert_hists is not None else None,
                        commit_state=True,
                        nvfp4_kv=nvfp4_kv,
                        deterministic_fix_a=deterministic_fix_a,
                        qsa_indexer_backend=qsa_indexer_backend,
                    )

            _, final_h = self.model.language_model.hyper_connection_mixer.mix_streams(streams)
            logits = self.lm_head(final_h)
            return logits, loop_telemetry

    return Qwen4ForCausalLM()


def init_qwen4_model_deterministic(model: Any, *, seed: int = 20261204) -> None:
    """Deterministically initialize all floating weights of a mock Qwen4ForCausalLM."""
    import torch

    gen = torch.Generator(device="cpu")
    gen.manual_seed(seed)
    with torch.no_grad():
        for name, param in model.named_parameters():
            if "norm" in name or "hc_norm" in name:
                param.copy_(torch.ones(param.shape, dtype=param.dtype) + 0.05 * torch.randn(param.shape, generator=gen, dtype=param.dtype))
            elif name.endswith("A_log"):
                param.copy_(torch.full(param.shape, -1.5, dtype=param.dtype))
            elif name.endswith("dt_bias"):
                param.copy_(torch.full(param.shape, -0.5, dtype=param.dtype))
            else:
                scale = 0.08 if param.ndim >= 2 else 0.02
                param.copy_(scale * torch.randn(param.shape, generator=gen, dtype=param.dtype))


class SiliQwen4Runtime:
    """Verified .slqw v4 inference runtime with pre-load verification, Hyst2, DetReduce Fix A, & SiliLoop."""

    def __init__(
        self,
        *,
        model: Any,
        cfg: Qwen4ArchConfig,
        verify_info: dict[str, Any],
        moe_cache: Hyst2MoECache256,
        device: str = "cpu",
        deterministic_fix_a: bool = False,
        enable_sililoop: bool = False,
        sililoop_cfg: SiliLoopV4Config | None = None,
        qsa_indexer_cfg: QSAIndexerConfig | None = None,
        max_vram_gib: float = 7.8,
    ) -> None:
        self.model = model
        self.cfg = cfg
        self.verify_info = verify_info
        self.moe_cache = moe_cache
        self.device = device
        self.deterministic_fix_a = bool(deterministic_fix_a)
        self.enable_sililoop = bool(enable_sililoop)
        self.max_vram_gib = float(max_vram_gib)
        self.qsa_indexer_backend: QSAIndexerBackend | None = (
            QSAIndexerBackend(qsa_indexer_cfg) if qsa_indexer_cfg is not None else None
        )
        manifest_ple_hdr = verify_info.get("manifest", {}).get("slqw4ple_header_v4")
        self.slqw4ple_header: PLEOptHeaderV4 | None = (
            PLEOptHeaderV4.verify_manifest_dict(manifest_ple_hdr) if manifest_ple_hdr is not None else None
        )
        self.caches: list[dict[str, Any]] = [{} for _ in range(cfg.num_layers)]

        if self.enable_sililoop:
            if sililoop_cfg is not None:
                self.sililoop_cfg = sililoop_cfg
            else:
                c_start = min(1, max(0, cfg.num_layers // 4))
                c_end = min(cfg.num_layers, max(c_start + 1, (cfg.num_layers * 3) // 4))
                self.sililoop_cfg = SiliLoopV4Config(
                    enabled=True, core_start=c_start, core_end=c_end, max_passes=2, lora_rank=16
                )
            self.sililoop_adapters: dict[int, Any] = {}
            for l_idx in range(self.sililoop_cfg.core_start, self.sililoop_cfg.core_end):
                is_qsa = ((l_idx + 1) % cfg.full_attention_interval) == 0
                in_f = (cfg.num_attention_heads * cfg.head_dim) if is_qsa else cfg.gdn_v_dim
                self.sililoop_adapters[l_idx] = make_sliced_lora_module(
                    in_f, cfg.hidden_size, rank=self.sililoop_cfg.lora_rank, n_slices=self.sililoop_cfg.max_passes
                ).to(device)
        else:
            self.sililoop_cfg = None
            self.sililoop_adapters = {}

    @classmethod
    def from_archive(
        cls,
        archive_path: Path,
        *,
        verdict_path: Path | None = None,
        device: str = "cpu",
        deterministic_fix_a: bool = False,
        enable_sililoop: bool = False,
        sililoop_cfg: SiliLoopV4Config | None = None,
        qsa_indexer_cfg: QSAIndexerConfig | None = None,
        max_vram_gib: float = 7.8,
    ) -> "SiliQwen4Runtime":
        """Verify .slqw v4 archive fail-closed, enforce VRAM cap, reload with strict=True, and build runtime."""
        import torch

        vinfo = verify_slqw4_archive(archive_path, verdict_path=verdict_path)
        max_vram_bytes = int(max_vram_gib * GIB)
        require(
            vinfo["gpu_payload_bytes"] <= max_vram_bytes,
            "VRAM_CAP_EXCEEDED",
            f"gpu_payload_bytes={vinfo['gpu_payload_bytes']} > {max_vram_bytes}",
        )

        manifest = vinfo["manifest"]
        hdr = vinfo["header"]
        cfg = Qwen4ArchConfig.from_int_dict(manifest["architecture"])
        with torch.device("meta"):
            model = build_qwen4_text_model(cfg, dtype=torch.float32)

        # Read and dequantize every tensor strictly via O_RDONLY|O_NOFOLLOW|O_NONBLOCK fd
        state_dict: dict[str, Any] = {}
        p_off = hdr["payload_offset"]
        fd, _ = open_regular_fd_safe(archive_path)
        try:
            for entry in manifest["tensors"]:
                t_off = int(entry["offset"])
                t_nb = int(entry["nbytes"])
                raw = os.pread(fd, t_nb, p_off + t_off)
                require(len(raw) == t_nb, "RUNTIME_SHORT_READ", entry["name"])
                # CPU-pinned tensors stay on CPU; GPU tensors move to target device
                t_dev = "cpu" if entry["residency"] == RESIDENCY_CPU_PINNED else device
                state_dict[entry["name"]] = unpack_tensor_torch(raw, int(entry["codec_id"]), entry["shape"], device=t_dev)
        finally:
            os.close(fd)

        # Load with strict=True, assign=True (zero duplicate meta allocation & zero missing keys!)
        model.load_state_dict(state_dict, strict=True, assign=True)
        model.eval()
        if device != "cpu" and torch.cuda.is_available():
            peak_b = int(torch.cuda.max_memory_allocated())
            require(peak_b <= max_vram_bytes, "CUDA_VRAM_PEAK_EXCEEDED", f"{peak_b} > {max_vram_bytes}")

        # Construct Hyst2MoECache256 with Zipf hot order from manifest if present
        hot_orders = manifest.get("zipf_hot_orders")
        exp_bytes_per_expert = max(1, (cfg.moe_intermediate_size * cfg.hidden_size * 3 * 2) // 8)
        moe_cache = Hyst2MoECache256(
            num_layers=cfg.num_layers,
            num_experts=cfg.num_experts,
            hot_cap_per_layer=int(hdr["routed_vram_experts"]),
            expert_bytes=exp_bytes_per_expert,
            initial_hot_orders=hot_orders,
        )
        moe_cache.verify_kirchhoff(fail_closed=True)

        return cls(
            model=model,
            cfg=cfg,
            verify_info=vinfo,
            moe_cache=moe_cache,
            device=device,
            deterministic_fix_a=deterministic_fix_a,
            enable_sililoop=enable_sililoop,
            sililoop_cfg=sililoop_cfg,
            qsa_indexer_cfg=qsa_indexer_cfg,
            max_vram_gib=max_vram_gib,
        )

    def reset_state(self) -> None:
        """Reset KV cache, GDN recurrent state, PLE conv state, QSA indexer stats, and Hyst2 MoE cache cleanly."""
        self.caches = [{} for _ in range(self.cfg.num_layers)]
        self.moe_cache.reset_hyst2()
        if self.qsa_indexer_backend is not None:
            self.qsa_indexer_backend.reset_stats()

    def forward_logits(self, input_ids: Any, *, use_cache: bool = True, nvfp4_kv: bool = True) -> tuple[Any, dict[str, Any]]:
        import torch

        with torch.no_grad():
            return self.model(
                input_ids,
                caches=self.caches if use_cache else None,
                moe_cache=self.moe_cache,
                nvfp4_kv=nvfp4_kv,
                deterministic_fix_a=self.deterministic_fix_a,
                qsa_indexer_backend=self.qsa_indexer_backend,
                sililoop_cfg=self.sililoop_cfg,
                sililoop_adapters=self.sililoop_adapters,
            )

    def generate_greedy(
        self,
        prompt_ids: Sequence[int],
        *,
        max_new_tokens: int = 4,
        nvfp4_kv: bool = True,
        measure_nvml: bool = True,
    ) -> dict[str, Any]:
        """Run prefill + multi-token autoregressive greedy decode with KV/GDN cache & optional NVML telemetry."""
        import torch

        require(len(prompt_ids) >= 1, "GEN_EMPTY_PROMPT", "prompt_ids must be non-empty")
        require_exact_int(max_new_tokens, "GEN_MAX_TOK", "max_new_tokens")
        require(max_new_tokens >= 1, "GEN_MAX_TOK", "max_new_tokens must be >= 1")
        self.reset_state()

        generated: list[int] = [int(t) % self.cfg.vocab_size for t in prompt_ids]
        step_logits_sha: list[str] = []
        last_loop_info: dict[str, Any] = {}

        with NvmlEnergyMonitorV4(allow_cpu_fallback=True) as mon:
            # Prefill prompt
            inp = torch.tensor([generated], dtype=torch.int64, device=self.device)
            logits, last_loop_info = self.forward_logits(inp, use_cache=True, nvfp4_kv=nvfp4_kv)
            last_vec = logits[0, -1].detach().to("cpu", torch.float32).tolist()
            step_logits_sha.append(sha256_fp32_bytes(last_vec))
            nxt = int(logits[0, -1].argmax(dim=-1).item())
            generated.append(nxt)

            # Autoregressive decode steps using cached KV + FP32 GDN recurrent state
            for _ in range(max_new_tokens - 1):
                tok_t = torch.tensor([[nxt]], dtype=torch.int64, device=self.device)
                logits, last_loop_info = self.forward_logits(tok_t, use_cache=True, nvfp4_kv=nvfp4_kv)
                last_vec = logits[0, -1].detach().to("cpu", torch.float32).tolist()
                step_logits_sha.append(sha256_fp32_bytes(last_vec))
                nxt = int(logits[0, -1].argmax(dim=-1).item())
                generated.append(nxt)

        nvml_summary = mon.summary(tokens=max_new_tokens) if measure_nvml else None
        k_rep = self.moe_cache.verify_kirchhoff(fail_closed=True)
        return {
            "prompt_len": len(prompt_ids),
            "generated_ids": generated,
            "new_tokens": generated[len(prompt_ids) :],
            "step_logits_sha256": step_logits_sha,
            "deterministic_fix_a": self.deterministic_fix_a,
            "sililoop": last_loop_info,
            "qsa_indexer_stats": (
                {
                    "key_mode": self.qsa_indexer_backend.cfg.key_mode,
                    "q5_block4": self.qsa_indexer_backend.cfg.q5_block4,
                    "hadamard_domain_scoring": self.qsa_indexer_backend.cfg.hadamard_domain_scoring,
                    "pre_rope_d3_ema": self.qsa_indexer_backend.cfg.pre_rope_d3_ema,
                    "deterministic_topk_fix_a": self.qsa_indexer_backend.cfg.deterministic_topk_fix_a,
                    "scan_refreshes": self.qsa_indexer_backend.scan_refreshes,
                    "scan_cache_hits": self.qsa_indexer_backend.scan_cache_hits,
                    "blocks_compressed": self.qsa_indexer_backend.blocks_compressed,
                }
                if self.qsa_indexer_backend is not None
                else None
            ),
            "moe_cache_stats": {
                "hits": self.moe_cache.hits,
                "misses": self.moe_cache.misses,
                "promotions": self.moe_cache.promotions,
                "kirchhoff_violations": k_rep.violations,
            },
            "nvml_telemetry": nvml_summary,
        }


def _cli_main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="SiliQwen-4 BANKAI (.slqw v4) Runtime & Pre-Load Verifier CLI")
    parser.add_argument("--verify", type=Path, help="Verify a .slqw v4 archive fail-closed before loading")
    parser.add_argument("--verdict", type=Path, default=None, help="Optional STAGE1_VERDICT.json to verify against")
    parser.add_argument("--archive", type=Path, help="Run autoregressive greedy decode on a verified .slqw v4 archive")
    parser.add_argument("--prompt-ids", type=str, default="1,5,9,13", help="Comma-separated prompt token IDs")
    parser.add_argument("--max-new-tokens", type=int, default=4, help="Number of new tokens to decode")
    parser.add_argument("--deterministic-fix-a", action="store_true", help="Enable DetReduce-Core Fix A 0-ULP reduction")
    parser.add_argument("--enable-sililoop", action="store_true", help="Enable opt-in SiliLoop SlicedLoRA + Shadow-GDN")
    parser.add_argument("--qsa-indexer-key-mode", type=str, default=None, choices=("fp8", "d4_h64", "e8_h64"), help="Pluggable QSA indexer key compression mode")
    parser.add_argument("--qsa-query-jerk-thresh", type=float, default=0.0, help="D3 query-jerk scan cache threshold (0 disables)")
    parser.add_argument("--budget-check", action="store_true", help="Print exact pure-int 8 GiB budgets for B2/B1/B2-Max")
    args = parser.parse_args(argv)

    if args.budget_check:
        out = {sku: compute_qwen4_8gb_budget(sku) for sku in ("B2", "B1", "B2-Max")}
        sys.stdout.write(canonical_json_bytes(out).decode("utf-8") + "\n")
        return 0

    if args.verify is not None:
        vinfo = verify_slqw4_archive(args.verify, verdict_path=args.verdict)
        summary = {k: v for k, v in vinfo.items() if k not in ("manifest", "header")}
        sys.stdout.write(canonical_json_bytes(summary).decode("utf-8") + "\n")
        return 0

    if args.archive is not None:
        pids = [int(x.strip()) for x in args.prompt_ids.split(",") if x.strip()]
        qsa_cfg = (
            QSAIndexerConfig(
                key_mode=args.qsa_indexer_key_mode,
                deterministic_topk_fix_a=True,
                query_jerk_refresh_thresh=args.qsa_query_jerk_thresh,
            )
            if args.qsa_indexer_key_mode is not None
            else None
        )
        rt = SiliQwen4Runtime.from_archive(
            args.archive,
            verdict_path=args.verdict,
            device="cpu",
            deterministic_fix_a=args.deterministic_fix_a,
            enable_sililoop=args.enable_sililoop,
            qsa_indexer_cfg=qsa_cfg,
        )
        res = rt.generate_greedy(pids, max_new_tokens=args.max_new_tokens)
        sys.stdout.write(canonical_json_bytes(res).decode("utf-8") + "\n")
        return 0

    parser.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(_cli_main())
