#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""SLQW4PLE (64-bit descriptor ABI + 128-byte PLEOptHeaderV4) & Q5 QSA 8 GiB budget module.

Pure-stdlib at import time (zero top-level torch/numpy imports; zero bare asserts).
Integrates:
  - Shared 64-bit SLQW4PLE indirection descriptor ABI & 128-byte aligned PLEOptHeaderV4
    (CRC-32 + SHA-256 verified, fail-closed GL-whitening -> MXFP8 projection guard).
  - Exact zero-float Fraction verification of the 256-point shifted D4+(1/2)^4 spherical ball
    (||y||^2 <= 9: 8 + 32 + 48 + 64 + 104 = 256, exact D^1 = D^3 = 0, D^2 = 432 * I_4).
  - Exact pure-int/Fraction B2 Pro + SLQW4PLE (38.15 -> 3.83/3.23 GiB PLE, 39.31 MiB GPU cache
    + MXFP8 proj, 12.56 -> 6.56/5.96 GiB Host RAM) & Q5 QSA Indexer (85 B/tok Block-4 D4+H64,
    128K in 8 GiB VRAM with +5.04 MiB free incl. 39.31 MiB cache & 7,680 B tail / +34.05 MiB
    MXFP8-only / +44.36 MiB base, 256K/1M tiered) budget oracles.
"""

from __future__ import annotations

import dataclasses
from fractions import Fraction
import hashlib
import math
import struct
from typing import Any, Mapping, Sequence, Tuple
import zlib

from .siliqwen4_codecs import (
    CODEC_D4_4D4_H64,
    CODEC_E8_H64,
    CODEC_MXFP8_G32,
    CODEC_RATES_BPW,
    CONSTANT_RECURRENT_BYTES,
    CUDA_CTX_OVERHEAD_BYTES,
    GIB,
    MIB,
    QWEN4_GROUP_PARAMS,
    STATIC_SCRATCH_BYTES,
    SiliQwen4Error,
    frac_to_decimal_str,
    quant_bytes_exact,
    require,
    require_exact_int,
)

# ---------------------------------------------------------------------------
# 1. Shared 64-Bit SLQW4PLE Descriptor ABI & 128-Byte Aligned PLEOptHeaderV4
# ---------------------------------------------------------------------------

SLQW4PLE_MAGIC = b"SLQW4PLE"
SLQW4PLE_HEADER_BYTES = 128
_PLE_HDR_FMT = "<8sBBHBBH3IIQQII32s40s"
_PLE_HDR_STRUCT = struct.Struct(_PLE_HDR_FMT)
PLE_HEADER_VERSION = 1

PLE_MODE_FULLRANK_GL_ZIPF = 0
PLE_MODE_LOWRANK_GL_ZIPF = 1
PLE_MODE_CENTROID_RESIDUAL_TOKENPAGE = 2
PLE_VALID_MODES: tuple[int, ...] = (
    PLE_MODE_FULLRANK_GL_ZIPF,
    PLE_MODE_LOWRANK_GL_ZIPF,
    PLE_MODE_CENTROID_RESIDUAL_TOKENPAGE,
)

PLE_PROJ_DTYPE_E8_4P125BPW = 0
PLE_PROJ_DTYPE_MXFP8_8P25BPW = 1

PLE_FLAG_HAS_GPU_NGRAM_HOT_CACHE = 1 << 0
PLE_FLAG_HAS_TOKENPAGE_INDIRECTION = 1 << 1
PLE_FLAG_HAS_CENTROID_RESIDUAL = 1 << 2
PLE_FLAG_GL_WHITENED = 1 << 3

TIER_GPU_HOT_D4 = 0
TIER_E8_4B = 1
TIER_D4_SHIFT256_2B = 2
TIER_D4_64PT_1P5B = 3
CENTROID_DISABLED_ID = 0xFFFF

# Exact Q5 QSA Indexer bytes/token constants (10 full-attention QSA layers)
NVFP4_MAIN_KV_BYTES_PER_TOK = 5760          # 10 * 2 * 2 * 256 * 4.5 / 8
QSA_FP8_UNCOMP_IDX_BYTES_PER_TOK = 1280     # 10 * 128 * 1 B
QSA_Q5_D4_H64_IDX_BYTES_PER_TOK = 85        # 10 * 34 B / 4 tokens
QSA_Q5_E8_H64_IDX_BYTES_PER_TOK = 165       # 10 * 66 B / 4 tokens
QSA_Q5_ROLLING_TAIL_BYTES = 7680            # 3 tokens * 10 layers * 128 dim * 2 B BF16
QSA_Q5_TIERED_HOT_KV_BYTES = 2051 * NVFP4_MAIN_KV_BYTES_PER_TOK  # 11,813,760 B = 11.27 MiB

# Exact SLQW4PLE GPU hot-cache & MXFP8 projection delta constants (<=40 MiB cap so combined + Q5-D4 @ 128K fits 8 GiB!)
SLQW4PLE_GPU_CENTROIDS_COUNT = 8192
SLQW4PLE_GPU_CENTROID_ROW_BYTES = 1056      # 2048 dim @ E8 4.125 bpw
SLQW4PLE_GPU_HOT_ROWS_COUNT = 40000
SLQW4PLE_GPU_HOT_ROW_BYTES = 544            # 2048 dim @ shifted D4 2.125 bpw
SLQW4PLE_GPU_CACHE_BYTES = (
    SLQW4PLE_GPU_CENTROIDS_COUNT * SLQW4PLE_GPU_CENTROID_ROW_BYTES
    + SLQW4PLE_GPU_HOT_ROWS_COUNT * SLQW4PLE_GPU_HOT_ROW_BYTES
)  # 30,410,752 B = 29.00 MiB
SLQW4PLE_MXFP8_PROJ_DELTA_BYTES = (
    quant_bytes_exact(QWEN4_GROUP_PARAMS["ple_overhead_mat"], CODEC_RATES_BPW[CODEC_MXFP8_G32])
    - quant_bytes_exact(QWEN4_GROUP_PARAMS["ple_overhead_mat"], CODEC_RATES_BPW[CODEC_E8_H64])
)  # 10,813,440 B = 10.3125 MiB (total gpu_addition = 41,224,192 B = 39.31 MiB)

# Full 160,003,584-row PLE compressed footprints (65,536 centroids + 2 B/group cluster map)
QWEN4_PLE_TOTAL_ROWS = 160_003_584
SLQW4PLE_HOST_CENTROIDS_BYTES = 65536 * SLQW4PLE_GPU_CENTROID_ROW_BYTES  # 69,206,016 B
SLQW4PLE_HOST_CLUSTER_MAP_BYTES = (QWEN4_PLE_TOTAL_ROWS // 8) * 2        # 40,000,896 B
SLQW4PLE_TIER20_PLE_BYTES = QWEN4_PLE_TOTAL_ROWS * 25 + SLQW4PLE_HOST_CENTROIDS_BYTES + SLQW4PLE_HOST_CLUSTER_MAP_BYTES
SLQW4PLE_TIER15_PLE_BYTES = QWEN4_PLE_TOTAL_ROWS * 21 + SLQW4PLE_HOST_CENTROIDS_BYTES + SLQW4PLE_HOST_CLUSTER_MAP_BYTES


def pack_slqw4_ple_descriptor(
    tier_codec: int,
    page_id: int,
    group_centroid_id: int,
    residual_slot: int,
) -> int:
    """Pack a 64-bit SLQW4PLE descriptor word: [63..62:tier][61..40:page][39..24:centroid][23..0:slot]."""
    require_exact_int(tier_codec, "SLQW4PLE_TIER_TYPE", "tier_codec")
    require_exact_int(page_id, "SLQW4PLE_PAGE_TYPE", "page_id")
    require_exact_int(group_centroid_id, "SLQW4PLE_CENTROID_TYPE", "group_centroid_id")
    require_exact_int(residual_slot, "SLQW4PLE_SLOT_TYPE", "residual_slot")
    require(0 <= tier_codec < 4, "SLQW4PLE_TIER_RANGE", "tier_codec must be in 0..3")
    require(0 <= page_id < (1 << 22), "SLQW4PLE_PAGE_RANGE", "page_id exceeds 22 bits")
    require(0 <= group_centroid_id < (1 << 16), "SLQW4PLE_CENTROID_RANGE", "group_centroid_id exceeds 16 bits")
    require(0 <= residual_slot < (1 << 24), "SLQW4PLE_SLOT_RANGE", "residual_slot exceeds 24 bits")
    return (tier_codec << 62) | (page_id << 40) | (group_centroid_id << 24) | residual_slot


def unpack_slqw4_ple_descriptor(word: int) -> Tuple[int, int, int, int]:
    """Unpack a 64-bit SLQW4PLE descriptor word into (tier_codec, page_id, group_centroid_id, residual_slot)."""
    require_exact_int(word, "SLQW4PLE_WORD_TYPE", "word")
    require(0 <= word < (1 << 64), "SLQW4PLE_WORD_RANGE", "descriptor must fit in uint64")
    return (
        (word >> 62) & 0x3,
        (word >> 40) & 0x3FFFFF,
        (word >> 24) & 0xFFFF,
        word & 0xFFFFFF,
    )


@dataclasses.dataclass(frozen=True)
class PLEOptHeaderV4:
    """128-byte aligned SLQW4PLE binary header (CRC-32 + SHA-256 fail-closed verified)."""

    ple_mode: int = PLE_MODE_CENTROID_RESIDUAL_TOKENPAGE
    active_head_dim: int = 128
    ple_proj_dtype: int = PLE_PROJ_DTYPE_MXFP8_8P25BPW
    indirection_flags: int = (
        PLE_FLAG_HAS_GPU_NGRAM_HOT_CACHE
        | PLE_FLAG_HAS_TOKENPAGE_INDIRECTION
        | PLE_FLAG_GL_WHITENED
    )
    gpu_hot_bi_slots: int = 65536
    gpu_hot_tri_slots: int = 65536
    gpu_hot_uni_slots: int = 16384
    num_centroids: int = 0
    num_descriptors: int = 0
    payload_bytes: int = 0
    payload_crc32: int = 0
    payload_sha256: bytes = b"\x00" * 32

    def __post_init__(self) -> None:
        require_exact_int(self.ple_mode, "PLE_HDR_MODE", "ple_mode")
        require(self.ple_mode in PLE_VALID_MODES, "PLE_HDR_MODE", f"invalid ple_mode={self.ple_mode}")
        require_exact_int(self.active_head_dim, "PLE_HDR_HDIM", "active_head_dim")
        require(self.active_head_dim in (8, 16, 32, 64, 128), "PLE_HDR_HDIM", f"bad head_dim={self.active_head_dim}")
        require_exact_int(self.ple_proj_dtype, "PLE_HDR_PDTYPE", "ple_proj_dtype")
        require(
            self.ple_proj_dtype in (PLE_PROJ_DTYPE_E8_4P125BPW, PLE_PROJ_DTYPE_MXFP8_8P25BPW),
            "PLE_HDR_PDTYPE",
            f"bad ple_proj_dtype={self.ple_proj_dtype}",
        )
        require_exact_int(self.indirection_flags, "PLE_HDR_FLAGS", "indirection_flags")
        require(0 <= self.indirection_flags < 256, "PLE_HDR_FLAGS", "flags out of uint8")
        if self.indirection_flags & PLE_FLAG_GL_WHITENED:
            require(
                self.ple_proj_dtype == PLE_PROJ_DTYPE_MXFP8_8P25BPW,
                "PLE_GL_REQUIRES_MXFP8_PROJ",
                "GL(d)^H whitening requires MXFP8 8.25 bpw ple.key_proj/value_proj",
            )
        if not (self.indirection_flags & PLE_FLAG_HAS_CENTROID_RESIDUAL):
            require(self.num_centroids == 0, "PLE_CENTROID_FLAG", "num_centroids must be 0 when centroid bit is clear")
        for nm, val in (
            ("gpu_hot_bi_slots", self.gpu_hot_bi_slots),
            ("gpu_hot_tri_slots", self.gpu_hot_tri_slots),
            ("gpu_hot_uni_slots", self.gpu_hot_uni_slots),
            ("num_centroids", self.num_centroids),
            ("payload_crc32", self.payload_crc32),
        ):
            require_exact_int(val, "PLE_HDR_U32", nm)
            require(0 <= val < (1 << 32), "PLE_HDR_U32", f"{nm} out of uint32")
        for nm, val in (("num_descriptors", self.num_descriptors), ("payload_bytes", self.payload_bytes)):
            require_exact_int(val, "PLE_HDR_U64", nm)
            require(0 <= val < (1 << 64), "PLE_HDR_U64", f"{nm} out of uint64")
        require(
            isinstance(self.payload_sha256, bytes) and len(self.payload_sha256) == 32,
            "PLE_HDR_SHA",
            "payload_sha256 must be 32 raw bytes",
        )

    def to_bytes(self) -> bytes:
        require(_PLE_HDR_STRUCT.size == SLQW4PLE_HEADER_BYTES, "PLE_HDR_SIZE", "struct size != 128")
        pre = _PLE_HDR_STRUCT.pack(
            SLQW4PLE_MAGIC,
            PLE_HEADER_VERSION,
            self.ple_mode,
            self.active_head_dim,
            self.ple_proj_dtype,
            self.indirection_flags,
            0,
            self.gpu_hot_bi_slots,
            self.gpu_hot_tri_slots,
            self.gpu_hot_uni_slots,
            self.num_centroids,
            self.num_descriptors,
            self.payload_bytes,
            0,
            self.payload_crc32,
            self.payload_sha256,
            b"\x00" * 40,
        )
        hdr_crc = zlib.crc32(pre) & 0xFFFFFFFF
        return _PLE_HDR_STRUCT.pack(
            SLQW4PLE_MAGIC,
            PLE_HEADER_VERSION,
            self.ple_mode,
            self.active_head_dim,
            self.ple_proj_dtype,
            self.indirection_flags,
            0,
            self.gpu_hot_bi_slots,
            self.gpu_hot_tri_slots,
            self.gpu_hot_uni_slots,
            self.num_centroids,
            self.num_descriptors,
            self.payload_bytes,
            hdr_crc,
            self.payload_crc32,
            self.payload_sha256,
            b"\x00" * 40,
        )

    @classmethod
    def from_bytes(cls, raw: bytes) -> "PLEOptHeaderV4":
        require(isinstance(raw, (bytes, bytearray)) and len(raw) == SLQW4PLE_HEADER_BYTES, "PLE_HDR_LEN", "expected 128 B")
        fields = _PLE_HDR_STRUCT.unpack(raw)
        magic, ver, mode, hdim, pdtype, flags, res0 = fields[0:7]
        bi_s, tri_s, uni_s, n_cent, n_desc, pbytes = fields[7:13]
        hdr_crc, payload_crc, payload_sha, zero_pad = fields[13:17]
        require(magic == SLQW4PLE_MAGIC, "PLE_HDR_BAD_MAGIC", f"bad magic {magic!r}")
        require(ver == PLE_HEADER_VERSION, "PLE_HDR_BAD_VER", f"bad version {ver}")
        require(res0 == 0 and zero_pad == b"\x00" * 40, "PLE_HDR_RESERVED", "reserved bytes must be zero")
        zeroed = _PLE_HDR_STRUCT.pack(
            magic, ver, mode, hdim, pdtype, flags, res0,
            bi_s, tri_s, uni_s, n_cent, n_desc, pbytes,
            0, payload_crc, payload_sha, zero_pad,
        )
        calc_crc = zlib.crc32(zeroed) & 0xFFFFFFFF
        require(calc_crc == hdr_crc, "PLE_HDR_CRC_MISMATCH", f"0x{calc_crc:08x} != 0x{hdr_crc:08x}")
        return cls(
            ple_mode=mode,
            active_head_dim=hdim,
            ple_proj_dtype=pdtype,
            indirection_flags=flags,
            gpu_hot_bi_slots=bi_s,
            gpu_hot_tri_slots=tri_s,
            gpu_hot_uni_slots=uni_s,
            num_centroids=n_cent,
            num_descriptors=n_desc,
            payload_bytes=pbytes,
            payload_crc32=payload_crc,
            payload_sha256=payload_sha,
        )

    def to_manifest_dict(self) -> dict[str, Any]:
        raw = self.to_bytes()
        return {
            "magic": SLQW4PLE_MAGIC.decode("ascii"),
            "version": PLE_HEADER_VERSION,
            "header_bytes": SLQW4PLE_HEADER_BYTES,
            "ple_mode": self.ple_mode,
            "active_head_dim": self.active_head_dim,
            "ple_proj_dtype": self.ple_proj_dtype,
            "indirection_flags": self.indirection_flags,
            "gpu_hot_bi_slots": self.gpu_hot_bi_slots,
            "gpu_hot_tri_slots": self.gpu_hot_tri_slots,
            "gpu_hot_uni_slots": self.gpu_hot_uni_slots,
            "num_centroids": self.num_centroids,
            "num_descriptors": self.num_descriptors,
            "payload_bytes": self.payload_bytes,
            "payload_crc32": self.payload_crc32,
            "payload_sha256": self.payload_sha256.hex(),
            "header_hex": raw.hex(),
            "header_sha256": hashlib.sha256(raw).hexdigest(),
        }

    @classmethod
    def verify_manifest_dict(cls, meta: Mapping[str, Any]) -> "PLEOptHeaderV4":
        require(isinstance(meta, Mapping), "PLE_META_TYPE", "slqw4ple_header_v4 must be dict")
        hdr_hex = meta.get("header_hex")
        require(isinstance(hdr_hex, str) and len(hdr_hex) == SLQW4PLE_HEADER_BYTES * 2, "PLE_META_HEX", "bad header_hex")
        raw = bytes.fromhex(hdr_hex)
        parsed = cls.from_bytes(raw)
        require(hashlib.sha256(raw).hexdigest() == meta.get("header_sha256"), "PLE_META_SHA", "header_sha256 mismatch")
        require(parsed.ple_mode == meta.get("ple_mode"), "PLE_META_MODE", "ple_mode mismatch")
        require(parsed.active_head_dim == meta.get("active_head_dim"), "PLE_META_HDIM", "active_head_dim mismatch")
        require(parsed.indirection_flags == meta.get("indirection_flags"), "PLE_META_FLAGS", "flags mismatch")
        return parsed


# ---------------------------------------------------------------------------
# 2. Exact Zero-Float Shifted D4+(1/2)^4 256-Point Ball Proof
# ---------------------------------------------------------------------------

def build_d4_shifted_256_ball_exact() -> tuple[tuple[Fraction, Fraction, Fraction, Fraction], ...]:
    """Exact 256-point centrally symmetric shifted D4+(1/2)^4 ball ||y||^2 <= 9."""
    vals = (
        Fraction(-5, 2), Fraction(-3, 2), Fraction(-1, 2),
        Fraction(1, 2), Fraction(3, 2), Fraction(5, 2),
    )
    pts: list[tuple[Fraction, Fraction, Fraction, Fraction]] = []
    for a in vals:
        for b in vals:
            for c in vals:
                for d in vals:
                    s_sum = a + b + c + d
                    if s_sum.denominator == 1 and (s_sum.numerator % 2 == 0):
                        if (a * a + b * b + c * c + d * d) <= 9:
                            pts.append((a, b, c, d))
    require(len(pts) == 256, "D4_SHIFT256_COUNT", f"expected 256 points, got {len(pts)}")
    return tuple(pts)


def verify_d4_shifted_256_exact() -> dict[str, Any]:
    """Pure-Fraction proof of cardinality=256, D^1=D^3=0, isotropic D^2=432*I_4, shells 8/32/48/64/104."""
    pts = build_d4_shifted_256_ball_exact()
    max_d1 = Fraction(0, 1)
    for i in range(4):
        s1 = sum((p[i] for p in pts), Fraction(0, 1))
        if abs(s1) > max_d1:
            max_d1 = abs(s1)
    d2_diag = [sum((p[i] * p[i] for p in pts), Fraction(0, 1)) for i in range(4)]
    d2_off = max(
        abs(sum((p[i] * p[j] for p in pts), Fraction(0, 1)))
        for i in range(4)
        for j in range(i + 1, 4)
    )
    max_d3 = Fraction(0, 1)
    for i in range(4):
        for j in range(4):
            for k in range(4):
                s3 = sum((p[i] * p[j] * p[k] for p in pts), Fraction(0, 1))
                if abs(s3) > max_d3:
                    max_d3 = abs(s3)
    shells: dict[str, int] = {}
    for p in pts:
        nsq = p[0] * p[0] + p[1] * p[1] + p[2] * p[2] + p[3] * p[3]
        key = str(nsq)
        shells[key] = shells.get(key, 0) + 1
    passed = (
        len(pts) == 256
        and max_d1 == 0
        and max_d3 == 0
        and d2_off == 0
        and d2_diag == [Fraction(432, 1)] * 4
        and shells == {"1": 8, "3": 32, "5": 48, "7": 64, "9": 104}
    )
    require(passed, "D4_SHIFT256_PROOF", "shifted D4 256-ball proof failed")
    return {
        "count": 256,
        "max_abs_d1": "0/1",
        "max_abs_d3": "0/1",
        "d2_diag": "432/1",
        "shells": shells,
        "exact_pass": True,
    }


# ---------------------------------------------------------------------------
# 3. Exact B2 Pro + SLQW4PLE & Q5 QSA 8 GiB Budget Oracles
# ---------------------------------------------------------------------------

def decide_slqw4ple_mode(
    *,
    min_eta_half: float,
    r2_adj: float,
    tau_eta_half: float = 0.980,
    tau_r2_enable: float = 0.30,
    rho_crossover: float = 0.19,
) -> dict[str, Any]:
    """Fail-closed mode selection from real-weight PLE diagnostic measurements."""
    require(math.isfinite(min_eta_half) and math.isfinite(r2_adj), "PLE_DEC_FINITE", "metrics must be finite")
    if min_eta_half >= tau_eta_half:
        return {
            "ple_mode": PLE_MODE_LOWRANK_GL_ZIPF,
            "active_head_dim": 64,
            "enable_centroids": r2_adj >= tau_r2_enable,
            "mxfp8_ple_proj": True,
            "profile": "B2_PRO_SLQW4PLE_LOWRANK_R64",
        }
    if r2_adj >= tau_r2_enable:
        return {
            "ple_mode": PLE_MODE_CENTROID_RESIDUAL_TOKENPAGE,
            "active_head_dim": 128,
            "enable_centroids": True,
            "mxfp8_ple_proj": True,
            "profile": "B2_PRO_SLQW4PLE_CENTROID_RESIDUAL",
        }
    if r2_adj >= rho_crossover:
        return {
            "ple_mode": PLE_MODE_CENTROID_RESIDUAL_TOKENPAGE,
            "active_head_dim": 128,
            "enable_centroids": False,
            "selective_codepages": True,
            "mxfp8_ple_proj": True,
            "profile": "B2_PRO_SLQW4PLE_SELECTIVE_CODEPAGE",
        }
    return {
        "ple_mode": PLE_MODE_FULLRANK_GL_ZIPF,
        "active_head_dim": 128,
        "enable_centroids": False,
        "mxfp8_ple_proj": True,
        "profile": "B2_PRO_SLQW4PLE_FULLRANK_TOKENPAGE_GL_D4",
    }


def compute_slqw4ple_and_q5_b2_pro_summary() -> dict[str, Any]:
    """Exact int/Fraction B2 Pro budget summary for SLQW4PLE + Q5 QSA Indexer."""
    gp = QWEN4_GROUP_PARAMS
    ple_bf16_bytes = gp["ple_ngram_table"] * 2
    gpu_addition_bytes = SLQW4PLE_GPU_CACHE_BYTES + SLQW4PLE_MXFP8_PROJ_DELTA_BYTES

    # B2 Pro base weights in VRAM (184/256 routed D4 + dense E8 + MXFP8 router/idx + FP32 norms)
    per_expert = gp["moe_routed_experts"] // 256
    routed_vram = quant_bytes_exact(per_expert * 184, CODEC_RATES_BPW[CODEC_D4_4D4_H64])
    routed_cpu = quant_bytes_exact(per_expert * 72, CODEC_RATES_BPW[CODEC_D4_4D4_H64])
    dense_e8 = quant_bytes_exact(
        gp["gdn_linear_attn_mat"]
        + gp["lm_head"]
        + gp["hyper_connection_mat"]
        + gp["qsa_full_attn_mat"]
        + gp["moe_shared_expert_mat"]
        + gp["ple_overhead_mat"],
        CODEC_RATES_BPW[CODEC_E8_H64],
    )
    mxfp8_gpu = quant_bytes_exact(gp["moe_router"] + gp["qsa_indexer_mat"], CODEC_RATES_BPW[CODEC_MXFP8_G32])
    fp32_gpu = quant_bytes_exact(
        gp["gdn_linear_attn_small"]
        + gp["hyper_connection_norm"]
        + gp["qsa_full_attn_norm"]
        + gp["moe_shared_expert_gate"]
        + gp["qsa_indexer_norm"]
        + gp["ple_overhead_small"],
        Fraction(32, 1),
    )
    b2_base_gpu_weights = routed_vram + dense_e8 + mxfp8_gpu + fp32_gpu
    fixed_vram_overhead = b2_base_gpu_weights + CUDA_CTX_OVERHEAD_BYTES + STATIC_SCRATCH_BYTES + CONSTANT_RECURRENT_BYTES
    embed_cpu = quant_bytes_exact(gp["embed_tokens"], CODEC_RATES_BPW[CODEC_MXFP8_G32])
    non_ple_ram = embed_cpu + routed_cpu

    # 1. SLQW4PLE @ 64K (conservative uncompressed FP8 idx + 39.31 MiB GPU cache + MXFP8 proj)
    vram_64k_slqw4ple = fixed_vram_overhead + gpu_addition_bytes + 65536 * (
        NVFP4_MAIN_KV_BYTES_PER_TOK + QSA_FP8_UNCOMP_IDX_BYTES_PER_TOK
    )
    host_ram_tier20 = non_ple_ram + SLQW4PLE_TIER20_PLE_BYTES
    host_ram_tier15 = non_ple_ram + SLQW4PLE_TIER15_PLE_BYTES

    # 2. Combined SLQW4PLE (39.31 MiB GPU cache+MXFP8 proj) + Q5 QSA Indexer on B2 Pro @ 128K (100% VRAM!)
    q5_d4_bpt = NVFP4_MAIN_KV_BYTES_PER_TOK + QSA_Q5_D4_H64_IDX_BYTES_PER_TOK  # 5,845 B/tok
    vram_128k_q5_d4 = fixed_vram_overhead + gpu_addition_bytes + 131072 * q5_d4_bpt + QSA_Q5_ROLLING_TAIL_BYTES
    q5_e8_bpt = NVFP4_MAIN_KV_BYTES_PER_TOK + QSA_Q5_E8_H64_IDX_BYTES_PER_TOK  # 5,925 B/tok
    vram_128k_q5_e8 = fixed_vram_overhead + gpu_addition_bytes + 131072 * q5_e8_bpt + QSA_Q5_ROLLING_TAIL_BYTES

    # 3. Combined SLQW4PLE + Q5 QSA Tiered Host-KV @ 256K & 1M (100% VRAM D4 Indexer + 11.27 MiB hot KV staging)
    vram_256k_tiered = fixed_vram_overhead + gpu_addition_bytes + 262144 * QSA_Q5_D4_H64_IDX_BYTES_PER_TOK + QSA_Q5_ROLLING_TAIL_BYTES + QSA_Q5_TIERED_HOT_KV_BYTES
    vram_1m_tiered = fixed_vram_overhead + gpu_addition_bytes + 1048576 * QSA_Q5_D4_H64_IDX_BYTES_PER_TOK + QSA_Q5_ROLLING_TAIL_BYTES + QSA_Q5_TIERED_HOT_KV_BYTES

    return {
        "slqw4ple": {
            "ple_bf16_gib": frac_to_decimal_str(Fraction(ple_bf16_bytes, GIB), 4),
            "ple_tier20_gib": frac_to_decimal_str(Fraction(SLQW4PLE_TIER20_PLE_BYTES, GIB), 4),
            "ple_tier15_gib": frac_to_decimal_str(Fraction(SLQW4PLE_TIER15_PLE_BYTES, GIB), 4),
            "gpu_addition_bytes": gpu_addition_bytes,
            "gpu_addition_mib": frac_to_decimal_str(Fraction(gpu_addition_bytes, MIB), 2),
            "gpu_addition_under_180mib": gpu_addition_bytes < 180 * MIB,
            "vram_64k_gib": frac_to_decimal_str(Fraction(vram_64k_slqw4ple, GIB), 4),
            "vram_64k_free_mib": frac_to_decimal_str(Fraction(8 * GIB - vram_64k_slqw4ple, MIB), 2),
            "fits_8gib_64k": vram_64k_slqw4ple <= 8 * GIB,
            "host_ram_tier20_gib": frac_to_decimal_str(Fraction(host_ram_tier20, GIB), 4),
            "host_ram_tier15_gib": frac_to_decimal_str(Fraction(host_ram_tier15, GIB), 4),
        },
        "q5_qsa_indexer": {
            "d4_h64_bytes_per_tok": QSA_Q5_D4_H64_IDX_BYTES_PER_TOK,
            "e8_h64_bytes_per_tok": QSA_Q5_E8_H64_IDX_BYTES_PER_TOK,
            "rolling_tail_bytes": QSA_Q5_ROLLING_TAIL_BYTES,
            "vram_128k_q5_d4_gib": frac_to_decimal_str(Fraction(vram_128k_q5_d4, GIB), 4),
            "vram_128k_q5_d4_free_mib": frac_to_decimal_str(Fraction(8 * GIB - vram_128k_q5_d4, MIB), 2),
            "fits_8gib_128k_q5_d4": vram_128k_q5_d4 <= 8 * GIB,
            "vram_128k_q5_e8_free_mib": frac_to_decimal_str(Fraction(8 * GIB - vram_128k_q5_e8, MIB), 2),
            "fits_8gib_128k_q5_e8": vram_128k_q5_e8 <= 8 * GIB,
            "vram_256k_tiered_free_mib": frac_to_decimal_str(Fraction(8 * GIB - vram_256k_tiered, MIB), 2),
            "fits_8gib_256k_tiered": vram_256k_tiered <= 8 * GIB,
            "vram_1m_tiered_free_mib": frac_to_decimal_str(Fraction(8 * GIB - vram_1m_tiered, MIB), 2),
            "fits_8gib_1m_tiered": vram_1m_tiered <= 8 * GIB,
        },
    }
