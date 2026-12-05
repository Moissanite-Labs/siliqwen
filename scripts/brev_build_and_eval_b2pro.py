#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Turnkey 1-Pass Brev sm_120 Build, Real PLE Diagnosis, Quality Gate Eval & .slqw v4 Packer.

Executes all phases in a single bounded GPU session (<$10 hard cap):
  Phase 1: Real layers.1.ple & embed_tokens diagnosis (16-head GL(128)^16 spectrum, real Reg-A/Reg-B
           intra-cluster variance, real G0..G4 SQNR & optimal SLQW4PLE bitwidth).
  Phase 2: BF16 teacher baseline on disjoint held-out WikiText-2 test split + calibration Zipf
           expert histogram + 6 live generation prompts (EN/code/math/ZH/AR/tool-call).
  Phase 3: PostTrain-KN (5.52M G_diag + streaming GL(128)^16 PLE fold) + real max |Delta f_0|.
  Phase 4: In-place B2 Pro quantization & packing (2.125 bpw D4+H64 routed MoE with real Zipf
           184/72 hot/cold ordering, E8+H64 dense, MXFP8 protected routers/QSA/PLE-proj, optimal
           SLQW4PLE) + zero-shot held-out PPL / top-64 KL / live generation.
  Phase 5: K=1 rank-16 BF16 LoRA KL-distillation recovery on strictly disjoint calibration split
           + held-out test re-evaluation (kept strictly iff disjoint validation NLL improves).
  Phase 6: Streaming .slqw v4 write, fail-closed verify_slqw4_archive(), SiliQwen4PackedEngine
           reload smoke test (peak VRAM <= 7.8 GiB), STAGE1_VERDICT.json & SHA256SUMS.
"""
from __future__ import annotations

import argparse
import dataclasses
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import tempfile
import time
from typing import Any, Mapping, Sequence

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.diagnose_real_qwen4_ple import (  # noqa: E402
    compute_cluster_coherence,
    compute_gl_head_spectral_stats,
    diagnose_checkpoint_dir,
)
from siliqwen.siliqwen4_codecs import (  # noqa: E402
    CODEC_D4_4D4STAR_H64,
    CODEC_D4_4D4_H64,
    CODEC_D4_SHIFT256_H64,
    CODEC_E8_H64,
    CODEC_E8_PLE_OFFLINE,
    CODEC_FP32_RAW,
    CODEC_ID_TO_NAME,
    CODEC_INT64_RAW,
    CODEC_MXFP8_G32,
    CONSTANT_RECURRENT_BYTES,
    CUDA_CTX_OVERHEAD_BYTES,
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
    GIB,
    MIB,
    PLE_LAYOUT_CENTROID_TOKENPAGE,
    PRIMARY_FLAGSHIP_SKU,
    QWEN4_35B_A3B_SPEC,
    RESIDENCY_CPU_PINNED,
    RESIDENCY_GPU,
    STATIC_SCRATCH_BYTES,
    SafeTensorsPreReader,
    atomic_write_bytes_safe,
    classify_qwen4_tensor,
    compute_qwen4_8gb_budget,
    load_json_strict_file,
    pack_tensor_torch,
    require,
    sanitize_zero_float,
    verify_slqw4_archive,
    write_json_strict_file,
    write_slqw4_archive,
)
from siliqwen.siliqwen4_packed_engine import (  # noqa: E402
    SiliQwen4PackedEngine,
    _shift_right_ignore_eos,
    qwen4_apply_rope,
    qwen4_chunk_gdn,
    qwen4_recurrent_gdn,
    qwen4_rms_norm,
    qwen4_rms_norm_gated,
)
from siliqwen.siliqwen4_ple_tokgroup import (  # noqa: E402
    PLEOptHeaderV4,
    PLE_FLAG_GL_WHITENED,
    PLE_FLAG_HAS_CENTROID_RESIDUAL,
    PLE_FLAG_HAS_GPU_NGRAM_HOT_CACHE,
    PLE_FLAG_HAS_TOKENPAGE_INDIRECTION,
    PLE_PROJ_DTYPE_E8_4P125BPW,
    PLE_PROJ_DTYPE_MXFP8_8P25BPW,
)
from siliqwen.siliqwen4_quant_packer import (  # noqa: E402
    PLEOptConfig,
    apply_qwen4_posttrain_kn_torch,
    routed_expert_split_for_sku,
    select_codec_and_residency,
)
from siliqwen.siliqwen4_runtime import Qwen4ArchConfig  # noqa: E402


LIVE_EVAL_PROMPTS: list[tuple[str, str]] = [
    ("en_lattice", "Explain concisely why the D4 lattice is an optimal spherical 5-design in 4 dimensions."),
    ("python_code", "Write a concise Python function gcd(a, b) using Euclid's algorithm and show gcd(48, 18)."),
    ("math_step", "Solve step by step: A train travels 180 km in 2 hours and 15 minutes. What is its average speed in km/h?"),
    ("zh_moe", "请用两句话简洁解释什么是混合专家模型（MoE）及其主要优势。"),
    ("ar_quant", "اشرح باختصار مفهوم التكميم الشبكي في نماذج اللغة الكبيرة."),
    ("tool_call", 'You have a tool get_weather(city: str). Respond ONLY with <tool_call>{"name": "get_weather", "arguments": {"city": "Tokyo"}}</tool_call> for Tokyo.'),
]


def _log(msg: str) -> None:
    ts = time.strftime("%H:%M:%S", time.gmtime())
    sys.stdout.write(f"[{ts}Z] {msg}\n")
    sys.stdout.flush()


def _format_qwen4_prompt(user_msg: str) -> str:
    return (
        "<|im_start|>user\n"
        f"{user_msg}<|im_end|>\n"
        "<|im_start|>assistant\n<think>\n</think>\n"
    )


def _load_arch_from_config(model_dir: Path) -> Qwen4ArchConfig:
    cfg_raw = load_json_strict_file(model_dir / "config.json", label="hf_config")
    tcfg = cfg_raw.get("text_config", cfg_raw)
    ple_ids = tcfg.get("ple_layer_ids", [2])
    ple_lidx = int(ple_ids[0]) - 1 if ple_ids else 1
    ple_edim = int(tcfg.get("ple_embed_dim", tcfg["hidden_size"]))
    n_heads = (int(tcfg.get("ngram_size", 3)) - 1) * int(tcfg.get("heads_per_ngram", 8))
    return Qwen4ArchConfig(
        num_layers=int(tcfg["num_hidden_layers"]),
        full_attention_interval=int(tcfg.get("full_attention_interval", 4)),
        hidden_size=int(tcfg["hidden_size"]),
        vocab_size=int(tcfg["vocab_size"]),
        bos_token_id=int(tcfg.get("bos_token_id", 248044) or 248044),
        eos_token_id=int(tcfg.get("eos_token_id", 248044) or 248044),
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
        ple_layer_idx=ple_lidx,
        ple_num_heads=n_heads,
        ple_head_dim=ple_edim // n_heads,
        ple_vocab_per_head=10000224 if int(tcfg.get("ngram_vocab_size_base", 10000000)) >= 10000000 else int(tcfg.get("ngram_vocab_size_base", 64)),
        ple_shards=int(tcfg.get("split_ngram_parts", 128)),
        ple_conv_kernel_size=int(tcfg.get("ple_conv_kernel_size", 4)),
    )


def _load_wikitext_chunks(parquet_path: Path, tokenizer: Any, seq_len: int, n_chunks: int) -> list[list[int]]:
    import pyarrow.parquet as pq

    tbl = pq.read_table(parquet_path, columns=["text"])
    texts = [t for t in tbl["text"].to_pylist() if isinstance(t, str) and t.strip()]
    joined = "\n\n".join(texts)
    ids = tokenizer.encode(joined).ids
    chunks: list[list[int]] = []
    need = seq_len + 1
    for i in range(0, len(ids) - need + 1, seq_len):
        chunks.append(ids[i : i + need])
        if len(chunks) >= n_chunks:
            break
    require(len(chunks) > 0, "WT2_EMPTY", f"no chunks of len {need} in {parquet_path}")
    return chunks


# ---------------------------------------------------------------------------
# Phase 1 Extension: Real layers.1.ple G0..G4 SQNR & Real Hashed N-Gram Coherence
# ---------------------------------------------------------------------------

def measure_real_ple_g0_g4_and_coherence(
    model_dir: Path,
    base_diag: dict[str, Any],
    *,
    clusters_parquet: Path | None,
    sample_token_ids: Sequence[int] | None,
    device: str = "cuda:0",
    sample_rows_per_head: int = 2048,
) -> dict[str, Any]:
    """Measure real layers.1.ple G0..G4 SQNR (raw + GL(128)-whitened) and real n-gram cluster coherence."""
    import numpy as np
    import torch

    t0 = time.perf_counter()
    idx_raw = load_json_strict_file(model_dir / "model.safetensors.index.json", label="hf_index")
    wm = idx_raw["weight_map"]
    readers: dict[str, SafeTensorsPreReader] = {}

    def _get_t(name: str) -> Any:
        sh = wm[name]
        if sh not in readers:
            readers[sh] = SafeTensorsPreReader(model_dir / sh)
        r = readers[sh]
        info = r.tensors[name]
        raw = r.read_tensor_raw_slice(name)
        dt = info["dtype"]
        shape = tuple(info["shape"])
        if dt == "BF16":
            return torch.frombuffer(bytearray(raw), dtype=torch.bfloat16).clone().reshape(shape)
        if dt == "F32":
            return torch.frombuffer(bytearray(raw), dtype=torch.float32).clone().reshape(shape)
        if dt == "I64":
            return torch.frombuffer(bytearray(raw), dtype=torch.int64).clone().reshape(shape)
        raise ValueError(f"unsupported dtype {dt} for {name}")

    pfx = "model.language_model.layers.1.ple"
    offsets = [int(x) for x in _get_t(f"{pfx}.ple_embedding.ngram_heads_offsets").tolist()]
    vsizes = [int(x) for x in _get_t(f"{pfx}.ple_embedding.ngram_heads_vocab_sizes").tolist()]
    layer_mult = _get_t(f"{pfx}.ple_embedding.layer_multipliers").to(torch.int64)
    w_key = _get_t(f"{pfx}.key_proj.weight").to(torch.float64).numpy()
    w_val = _get_t(f"{pfx}.value_proj.weight").to(torch.float64).numpy()
    n_heads = len(offsets)
    head_dim = int(w_key.shape[1]) // n_heads

    shard_names = sorted(
        [k for k in wm if ".ple.ple_embedding.ngram_embedding.shard_" in k],
        key=lambda k: int(k.rsplit("shard_", 1)[1].split(".", 1)[0]),
    )
    shard0_shape = readers[wm[shard_names[0]]].tensors[shard_names[0]]["shape"] if wm[shard_names[0]] in readers else None
    if shard0_shape is None:
        readers[wm[shard_names[0]]] = SafeTensorsPreReader(model_dir / wm[shard_names[0]])
        shard0_shape = readers[wm[shard_names[0]]].tensors[shard_names[0]]["shape"]
    rows_per_shard = int(shard0_shape[0])

    # Helper to gather specific global row indices directly from safetensors shards
    def _gather_ple_rows(global_rows: Sequence[int]) -> Any:
        by_shard: dict[int, list[tuple[int, int]]] = {}
        for out_i, r in enumerate(global_rows):
            sh_i = int(r) // rows_per_shard
            loc_r = int(r) - sh_i * rows_per_shard
            by_shard.setdefault(sh_i, []).append((out_i, loc_r))
        out = torch.empty((len(global_rows), head_dim), dtype=torch.float32)
        for sh_i, pairs in sorted(by_shard.items()):
            sh_t = _get_t(shard_names[sh_i]).to(torch.float32)
            out_idxs = torch.tensor([p[0] for p in pairs], dtype=torch.int64)
            loc_idxs = torch.tensor([p[1] for p in pairs], dtype=torch.int64)
            out[out_idxs] = sh_t[loc_idxs]
            del sh_t
        return out

    # 1. Evenly sample real rows across all 16 heads for exact G0..G4 SQNR measurements
    rng = np.random.default_rng(20261205)
    sample_rows_list: list[int] = []
    head_slices: list[tuple[int, int]] = []
    for h in range(n_heads):
        cnt = min(sample_rows_per_head, vsizes[h])
        picked = rng.choice(vsizes[h], size=cnt, replace=False) + offsets[h]
        s0 = len(sample_rows_list)
        sample_rows_list.extend(int(x) for x in picked.tolist())
        head_slices.append((s0, len(sample_rows_list)))

    raw_sample = _gather_ple_rows(sample_rows_list)  # [N_samp, head_dim] float32

    # Compute exact GL(head_dim) M_h per head on real sample + projections
    gl_sample = torch.empty_like(raw_sample)
    sv_ratios: list[float] = []
    for h in range(n_heads):
        s0, s1 = head_slices[h]
        e_h = raw_sample[s0:s1].to(torch.float64).numpy()
        sig_h = (e_h.T @ e_h) / max(float(e_h.shape[0]), 1.0)
        c0 = h * head_dim
        c1 = c0 + head_dim
        st = compute_gl_head_spectral_stats(sig_h, w_key[:, c0:c1], w_val[:, c0:c1])
        gl_sample[s0:s1] = torch.from_numpy((e_h @ st["M"]).astype(np.float32))
        sv_ratios.append(st["eta_half"])

    dev = torch.device(device if (device != "cpu" and torch.cuda.is_available()) else "cpu")
    raw_dev = raw_sample.to(dev)
    gl_dev = gl_sample.to(dev)

    # G0: flat uniform 4-bit Z1 (per-64 scale, symmetric [-7..7]) = 4.125 bpw
    def _z1_4bit_sqnr(t: Any) -> float:
        x64 = t.to(torch.float64).reshape(-1, 64)
        amax = x64.abs().amax(dim=-1, keepdim=True).clamp_min(1e-12)
        sc = amax / 7.0
        q = torch.round(x64 / sc).clamp(-7.0, 7.0) * sc
        sig = float((x64 * x64).sum().item())
        err = float(((x64 - q) ** 2).sum().item())
        return round(10.0 * math.log10(sig / max(err, 1e-30)), 4)

    # SVD rank-d/2 control (2.0625 bpw equivalent)
    def _svd_half_sqnr(t: Any) -> float:
        x64 = t.to(torch.float64)
        u, s, vh = torch.linalg.svd(x64, full_matrices=False)
        r = max(1, x64.shape[1] // 2)
        rec = (u[:, :r] * s[:r].unsqueeze(0)) @ vh[:r, :]
        sig = float((x64 * x64).sum().item())
        err = float(((x64 - rec) ** 2).sum().item())
        return round(10.0 * math.log10(sig / max(err, 1e-30)), 4)

    # Real G0..G4 codecs on actual layers.1.ple weights
    sq_g0_raw = _z1_4bit_sqnr(raw_dev)
    sq_g0_gl = _z1_4bit_sqnr(gl_dev)
    sq_svd_raw = _svd_half_sqnr(raw_sample)
    _, _, sq_g1_e8_raw, rt_g1_raw = pack_tensor_torch(raw_dev, CODEC_E8_H64, return_dq=False, work_dtype="float64")
    _, _, sq_g1_e8_gl, rt_g1_gl = pack_tensor_torch(gl_dev, CODEC_E8_PLE_OFFLINE, return_dq=False, work_dtype="float64")
    _, _, sq_g2_d4_gl, rt_g2 = pack_tensor_torch(gl_dev, CODEC_D4_4D4_H64, return_dq=False, work_dtype="float32")
    _, _, sq_g3_sh256_raw, _ = pack_tensor_torch(raw_dev, CODEC_D4_SHIFT256_H64, return_dq=False, work_dtype="float32")
    _, _, sq_g3_sh256_gl, rt_g3 = pack_tensor_torch(gl_dev, CODEC_D4_SHIFT256_H64, return_dq=False, work_dtype="float32")
    _, _, sq_d4star_gl, rt_d4star = pack_tensor_torch(gl_dev, CODEC_D4_4D4STAR_H64, return_dq=False, work_dtype="float32")

    # 2. Real hashed n-gram cluster coherence on layers.1.ple (grouped by current token's TokenPage cluster!)
    ple_ngram_coherence: dict[str, Any] = {"evaluated": False}
    if clusters_parquet is not None and clusters_parquet.is_file() and sample_token_ids and len(sample_token_ids) >= 64:
        import pyarrow.parquet as pq

        tbl = pq.read_table(clusters_parquet, columns=["token_id", "cluster_id", "codepage"])
        tids_col = tbl["token_id"].to_pylist()
        cids_col = tbl["cluster_id"].to_pylist()
        cps_col = tbl["codepage"].to_pylist()
        cid_map = {int(t): int(c) for t, c in zip(tids_col, cids_col)}
        cp_map = {int(t): str(cp) for t, cp in zip(tids_col, cps_col)}

        tok_seq = torch.tensor([list(sample_token_ids[:4096])], dtype=torch.int64)
        eos_id = 248044
        s0_t = _shift_right_ignore_eos(tok_seq, 0, eos_id)
        s1_t = _shift_right_ignore_eos(tok_seq, 1, eos_id)
        s2_t = _shift_right_ignore_eos(tok_seq, 2, eos_id)
        # Head 0 (bigram) and Head 8 (trigram)
        bi_hash = torch.bitwise_xor(s0_t * layer_mult[0], s1_t * layer_mult[1])
        bi_rows = (torch.remainder(bi_hash, vsizes[0]) + offsets[0])[0].tolist()
        tri_hash = torch.bitwise_xor(bi_hash, s2_t * layer_mult[2])
        tri_rows = (torch.remainder(tri_hash, vsizes[min(8, n_heads - 1)]) + offsets[min(8, n_heads - 1)])[0].tolist()
        cur_tids = tok_seq[0].tolist()
        cids_seq = [cid_map.get(int(t), 0) for t in cur_tids]
        cps_seq = [cp_map.get(int(t), "unknown") for t in cur_tids]

        bi_vecs = _gather_ple_rows(bi_rows).numpy()
        tri_vecs = _gather_ple_rows(tri_rows).numpy()
        bi_coh = compute_cluster_coherence(bi_vecs, cids_seq, cps_seq)
        tri_coh = compute_cluster_coherence(tri_vecs, cids_seq, cps_seq)
        ple_ngram_coherence = {
            "evaluated": True,
            "n_tokens": len(cur_tids),
            "bigram_head0": bi_coh,
            "trigram_head8": tri_coh,
        }

    # Exact RAM footprint table for full 20,480,458,752-param real Qwen4 PLE
    n_ple_params = 20_480_458_752
    ram_4p125_gib = round((n_ple_params * 33 / 64) / float(GIB), 4)
    ram_2p125_gib = round((n_ple_params * 17 / 64) / float(GIB), 4)
    ram_1p5625_gib = round((n_ple_params * 25 / 128) / float(GIB), 4)

    r2_embed = float(base_diag.get("embed_cluster_coherence", {}).get("overall", {}).get("r2_adj", 0.0))
    r2_bi = float(ple_ngram_coherence.get("bigram_head0", {}).get("overall", {}).get("r2_adj", 0.0)) if ple_ngram_coherence.get("evaluated") else 0.0
    regime_verdict = "Reg-A_Clustered" if max(r2_embed, r2_bi) >= 0.30 else "Reg-B_Isotropic_Unclustered"

    return {
        "sample_rows_total": len(sample_rows_list),
        "sample_rows_per_head": sample_rows_per_head,
        "wall_seconds": round(time.perf_counter() - t0, 2),
        "regime_verdict_real_weights": regime_verdict,
        "real_ple_sqnr_db": {
            "G0_Z1_4bit_raw_4p125bpw": {"sqnr_db": sq_g0_raw, "bpw": 4.125, "full_ple_ram_gib": ram_4p125_gib},
            "G0_Z1_4bit_gl128_4p125bpw": {"sqnr_db": sq_g0_gl, "bpw": 4.125, "full_ple_ram_gib": ram_4p125_gib},
            "SVD_rank_half_raw_2p0625bpw": {"sqnr_db": sq_svd_raw, "bpw": 2.0625, "full_ple_ram_gib": round(ram_2p125_gib * 0.97, 4)},
            "G1_E8_H64_raw_4p125bpw": {"sqnr_db": round(sq_g1_e8_raw, 4), "rt_err": rt_g1_raw, "bpw": 4.125, "full_ple_ram_gib": ram_4p125_gib},
            "G1_E8_PLE_offline_gl128_4p125bpw": {"sqnr_db": round(sq_g1_e8_gl, 4), "rt_err": rt_g1_gl, "bpw": 4.125, "full_ple_ram_gib": ram_4p125_gib},
            "G2_D4_4D4_H64_gl128_2p125bpw": {"sqnr_db": round(sq_g2_d4_gl, 4), "rt_err": rt_g2, "bpw": 2.125, "full_ple_ram_gib": ram_2p125_gib},
            "G3_D4_SHIFT256_H64_raw_2p125bpw": {"sqnr_db": round(sq_g3_sh256_raw, 4), "bpw": 2.125, "full_ple_ram_gib": ram_2p125_gib},
            "G3_D4_SHIFT256_H64_gl128_2p125bpw": {"sqnr_db": round(sq_g3_sh256_gl, 4), "rt_err": rt_g3, "bpw": 2.125, "full_ple_ram_gib": ram_2p125_gib},
            "G4_D4_4D4STAR_H64_gl128_1p5625bpw": {"sqnr_db": round(sq_d4star_gl, 4), "rt_err": rt_d4star, "bpw": 1.5625, "full_ple_ram_gib": ram_1p5625_gib},
        },
        "ple_ngram_cluster_coherence": ple_ngram_coherence,
    }


# ---------------------------------------------------------------------------
# Exact In-Memory BF16 / Quantized Qwen4 Evaluator (Fast GPU + CPU-PLE!)
# ---------------------------------------------------------------------------

class Qwen4InMemoryModel:
    """Runs exact Qwen4-35B-A3B forward pass on an in-memory state_dict (GPU text-core + CPU PLE)."""

    def __init__(self, state_dict: dict[str, Any], arch: Qwen4ArchConfig, *, device: str = "cuda:0") -> None:
        import torch

        self.sd = state_dict
        self.arch = arch
        self.device = torch.device(device)
        self.dtype = state_dict["lm_head.weight"].dtype
        rot_dim = max(2, (arch.head_dim // 4) & ~1)
        self.rope_inv_freq = 1.0 / (
            10000000.0 ** (torch.arange(0, rot_dim, 2, dtype=torch.float32, device=self.device) / float(rot_dim))
        )
        pfx = f"model.language_model.layers.{arch.ple_layer_idx}.ple.ple_embedding"
        self.ple_shard_keys = [f"{pfx}.ngram_embedding.shard_{i}.weight" for i in range(arch.ple_shards)]
        self.ple_rows_per_shard = int(state_dict[self.ple_shard_keys[0]].shape[0])
        self.ple_mult = state_dict[f"{pfx}.layer_multipliers"].to("cpu", dtype=torch.int64)
        self.ple_offs = state_dict[f"{pfx}.ngram_heads_offsets"].to("cpu", dtype=torch.int64)
        self.ple_vszs = state_dict[f"{pfx}.ngram_heads_vocab_sizes"].to("cpu", dtype=torch.int64)
        self.lora_modules: dict[str, tuple[Any, Any, float]] = {}  # name -> (A_param, B_param, scale)

    def _lin(self, x: Any, key: str) -> Any:
        import torch.nn.functional as F

        w = self.sd[key]
        out = F.linear(x, w.to(x.dtype))
        if key in self.lora_modules:
            a_p, b_p, sc = self.lora_modules[key]
            out = out + F.linear(F.linear(x, a_p.to(x.dtype)), b_p.to(x.dtype)) * sc
        return out

    def _lookup_ple_cpu(self, input_ids: Any, cache: dict[str, Any] | None) -> Any:
        import torch

        ids_cpu = input_ids.detach().to("cpu", dtype=torch.int64)
        bsz, slen = ids_cpu.shape
        eos_id = int(self.arch.eos_token_id)
        ctx_len = 2
        prev_ctx = cache.get("ple_ctx") if (cache is not None and cache.get("ple_ctx") is not None) else ids_cpu.new_full((bsz, ctx_len), eos_id)
        hist = torch.cat([prev_ctx, ids_cpu], dim=-1)
        if cache is not None:
            cache["ple_ctx"] = hist[:, -ctx_len:].clone()
        shifted = [_shift_right_ignore_eos(hist, sh, eos_id) for sh in range(3)]
        h_per_ng = self.arch.ple_num_heads // 2
        blocks = []
        for ng in (2, 3):
            s0 = (ng - 2) * h_per_ng
            s1 = s0 + h_per_ng
            mixed = shifted[0] * self.ple_mult[0]
            for pos in range(1, ng):
                mixed = torch.bitwise_xor(mixed, shifted[pos] * self.ple_mult[pos])
            ng_ids = torch.remainder(mixed.unsqueeze(-1), self.ple_vszs[s0:s1].view(1, 1, -1)) + self.ple_offs[s0:s1].view(1, 1, -1)
            blocks.append(ng_ids)
        row_ids = torch.cat(blocks, dim=-1)[:, -slen:, :]  # [B, S, 16]
        flat = row_ids.reshape(-1)
        sh_idx = flat // self.ple_rows_per_shard
        loc_idx = flat - sh_idx * self.ple_rows_per_shard
        out = torch.empty((flat.numel(), self.arch.ple_head_dim), dtype=self.dtype)
        for si in torch.unique(sh_idx).tolist():
            mask = sh_idx == si
            out[mask] = self.sd[self.ple_shard_keys[int(si)]][loc_idx[mask]].to(self.dtype)
        return out.reshape(bsz, slen, self.arch.ple_num_heads * self.arch.ple_head_dim).to(self.device)

    def _run_hc(self, hyper_input: Any, pfx: str, *, use_combine: bool = True) -> Any:
        import torch
        import torch.nn.functional as F

        hdim = self.arch.hidden_size
        hc = self.arch.hc_count
        normed = qwen4_rms_norm(hyper_input, self.sd[f"{pfx}.hc_norm.weight"], group_size=hdim, eps=self.arch.rms_norm_eps)
        w = F.silu(self._lin(normed, f"{pfx}.input_mix_weight_down.weight") / float(hc))
        w = torch.sigmoid(self._lin(w, f"{pfx}.input_mix_weight_up.weight")).unflatten(-1, (hc, hdim))
        mixed = (w * normed.unflatten(-1, (hc, hdim))).mean(dim=-2)
        if not use_combine:
            return mixed
        inj = 2.0 * torch.sigmoid(self._lin(normed, f"{pfx}.block_inject_weight.weight") / float(hc))
        return mixed, hyper_input, inj

    def forward(
        self,
        input_ids: Any,
        *,
        caches: list[dict[str, Any]] | None = None,
        expert_hist: list[list[int]] | None = None,
        grad_enabled: bool = False,
    ) -> Any:
        import torch
        import torch.nn.functional as F

        bsz, slen = input_ids.shape
        ids_cpu = input_ids.detach().to("cpu", dtype=torch.int64)
        inputs_embeds = self.sd["model.language_model.embed_tokens.weight"][ids_cpu].to(device=self.device, dtype=self.dtype)
        hidden_states = inputs_embeds.repeat(1, 1, self.arch.hc_count)

        past_len = 0
        if caches is not None:
            for c in caches:
                if "k" in c:
                    past_len = int(c["k"].shape[2])
                    break
        total_len = past_len + slen
        pos = torch.arange(0, total_len, dtype=torch.float32, device=self.device)
        freqs = torch.outer(pos, self.rope_inv_freq)
        full_cos = torch.cat((freqs.cos(), freqs.cos()), dim=-1).unsqueeze(0).expand(bsz, -1, -1).to(self.dtype)
        full_sin = torch.cat((freqs.sin(), freqs.sin()), dim=-1).unsqueeze(0).expand(bsz, -1, -1).to(self.dtype)
        cur_cos = full_cos[:, -slen:, :]
        cur_sin = full_sin[:, -slen:, :]

        for l_idx in range(self.arch.num_layers):
            lpfx = f"model.language_model.layers.{l_idx}"
            lc = caches[l_idx] if caches is not None else None

            if l_idx == self.arch.ple_layer_idx:
                ple_pfx = f"{lpfx}.ple"
                emb = self._lookup_ple_cpu(input_ids, lc)
                k_n = qwen4_rms_norm(self._lin(emb, f"{ple_pfx}.key_proj.weight"), self.sd[f"{ple_pfx}.norm_key.weight"], group_size=self.arch.hidden_size, eps=self.arch.rms_norm_eps).unflatten(-1, (self.arch.hc_count, self.arch.hidden_size))
                val = self._lin(emb, f"{ple_pfx}.value_proj.weight")
                q_n = qwen4_rms_norm(hidden_states, self.sd[f"{ple_pfx}.norm_query.weight"], group_size=self.arch.hidden_size, eps=self.arch.rms_norm_eps).unflatten(-1, (self.arch.hc_count, self.arch.hidden_size))
                gate = (k_n.float() * q_n.float()).sum(dim=-1, keepdim=True) / math.sqrt(float(self.arch.hidden_size))
                gate = gate.abs().clamp_min(1e-6).sqrt() * gate.sign()
                gv = (torch.sigmoid(gate).to(self.dtype) * val.unsqueeze(-2)).flatten(-2)
                gvn = qwen4_rms_norm(gv, self.sd[f"{ple_pfx}.norm_conv.weight"], group_size=self.arch.hidden_size, eps=self.arch.rms_norm_eps)
                st_len = (self.arch.ple_conv_kernel_size - 1) * 3
                gvt = gvn.transpose(1, 2)
                if lc is not None and lc.get("ple_conv") is not None:
                    cat_c = torch.cat([lc["ple_conv"], gvt], dim=-1)
                else:
                    cat_c = F.pad(gvt, (st_len, 0))
                if lc is not None:
                    lc["ple_conv"] = (F.pad(cat_c, (st_len - cat_c.shape[-1], 0)) if cat_c.shape[-1] < st_len else cat_c[..., -st_len:]).detach().clone()
                cw = self.sd[f"{ple_pfx}.conv1d.weight"].to(self.dtype)
                c_out = F.silu(F.conv1d(cat_c[..., -(st_len + slen):], cw, dilation=3, groups=cw.shape[0])).transpose(1, 2)
                hidden_states = hidden_states + gv + c_out

            block_in, hyper_in, inj_w = self._run_hc(hidden_states, f"{lpfx}.attn_hyper_connection", use_combine=True)
            is_qsa = ((l_idx + 1) % self.arch.full_attention_interval) == 0
            if is_qsa:
                apfx = f"{lpfx}.self_attn"
                nq, nkv, hd = self.arch.num_attention_heads, self.arch.num_key_value_heads, self.arch.head_dim
                qg = self._lin(block_in, f"{apfx}.q_proj.weight").view(bsz, slen, nq, 2 * hd)
                q_raw, gate = torch.chunk(qg, 2, dim=-1)
                gate = gate.reshape(bsz, slen, nq * hd)
                q = qwen4_rms_norm(q_raw, self.sd[f"{apfx}.q_norm.weight"], eps=self.arch.rms_norm_eps).transpose(1, 2)
                k = qwen4_rms_norm(self._lin(block_in, f"{apfx}.k_proj.weight").view(bsz, slen, nkv, hd), self.sd[f"{apfx}.k_norm.weight"], eps=self.arch.rms_norm_eps).transpose(1, 2)
                v = self._lin(block_in, f"{apfx}.v_proj.weight").view(bsz, slen, nkv, hd).transpose(1, 2)
                q, k = qwen4_apply_rope(q, cur_cos, cur_sin, k=k, unsqueeze_dim=1)
                if lc is not None and lc.get("k") is not None:
                    k_all = torch.cat([lc["k"], k], dim=2)
                    v_all = torch.cat([lc["v"], v], dim=2)
                else:
                    k_all, v_all = k, v
                if lc is not None:
                    lc["k"] = k_all.detach()
                    lc["v"] = v_all.detach()
                t_len = int(k_all.shape[2])
                q_pos = torch.arange(t_len - slen, t_len, device=self.device)[:, None]
                k_pos = torch.arange(0, t_len, device=self.device)[None, :]
                attn_mask = (k_pos <= q_pos)[None, None, :, :]
                k_rep = k_all.repeat_interleave(nq // nkv, dim=1)
                v_rep = v_all.repeat_interleave(nq // nkv, dim=1)
                a_out = F.scaled_dot_product_attention(q, k_rep, v_rep, attn_mask=attn_mask, scale=hd ** -0.5)
                a_out = a_out.transpose(1, 2).contiguous().reshape(bsz, slen, nq * hd) * torch.sigmoid(gate)
                attn_out = self._lin(a_out, f"{apfx}.o_proj.weight")
            else:
                gpfx = f"{lpfx}.linear_attn"
                qkv = self._lin(block_in, f"{gpfx}.in_proj_qkv.weight").transpose(1, 2)
                z = self._lin(block_in, f"{gpfx}.in_proj_z.weight").reshape(bsz, slen, self.arch.linear_num_value_heads, self.arch.linear_value_head_dim)
                b_v = self._lin(block_in, f"{gpfx}.in_proj_b.weight")
                a_v = self._lin(block_in, f"{gpfx}.in_proj_a.weight")
                k_sz = self.arch.linear_conv_kernel_dim
                cw = self.sd[f"{gpfx}.conv1d.weight"].to(self.dtype)
                if lc is not None and lc.get("conv") is not None:
                    cat_c = torch.cat([lc["conv"], qkv], dim=-1)
                else:
                    cat_c = F.pad(qkv, (k_sz - 1, 0))
                if lc is not None:
                    lc["conv"] = cat_c[..., -(k_sz - 1):].detach().clone()
                mqkv = F.silu(F.conv1d(cat_c[..., -(k_sz - 1 + slen):], cw, groups=cw.shape[0])).transpose(1, 2)
                kd = self.arch.linear_num_key_heads * self.arch.linear_key_head_dim
                vd = self.arch.linear_num_value_heads * self.arch.linear_value_head_dim
                qr, kr, vr = torch.split(mqkv, [kd, kd, vd], dim=-1)
                q = qr.reshape(bsz, slen, self.arch.linear_num_key_heads, self.arch.linear_key_head_dim)
                k = kr.reshape(bsz, slen, self.arch.linear_num_key_heads, self.arch.linear_key_head_dim)
                v = vr.reshape(bsz, slen, self.arch.linear_num_value_heads, self.arch.linear_value_head_dim)
                beta = torch.sigmoid(b_v)
                g = -self.sd[f"{gpfx}.A_log"].float().exp() * F.softplus(a_v.float() + self.sd[f"{gpfx}.dt_bias"].float())
                r_st = lc.get("S") if lc is not None else None
                if slen == 1 and r_st is not None:
                    c_out, new_s = qwen4_recurrent_gdn(q, k, v, g, beta, initial_state=r_st)
                else:
                    c_out, new_s = qwen4_chunk_gdn(q, k, v, g, beta, initial_state=r_st)
                if lc is not None:
                    lc["S"] = new_s.detach()
                c_out = qwen4_rms_norm_gated(c_out, z, self.sd[f"{gpfx}.norm.weight"], eps=self.arch.rms_norm_eps, act="sigmoid")
                attn_out = self._lin(c_out.reshape(bsz, slen, vd), f"{gpfx}.out_proj.weight")

            hidden_states = hyper_in + (attn_out.unsqueeze(-2) * inj_w.unsqueeze(-1)).flatten(-2)

            mlp_in, hyper_in, inj_w = self._run_hc(hidden_states, f"{lpfx}.mlp_hyper_connection", use_combine=True)
            mpfx = f"{lpfx}.mlp"
            x_flat = mlp_in.reshape(-1, self.arch.hidden_size)
            r_log = self._lin(x_flat, f"{mpfx}.gate.weight")
            r_probs = F.softmax(r_log.float(), dim=-1)
            top_w, top_idx = torch.topk(r_probs, self.arch.top_k, dim=-1)
            top_w = (top_w / top_w.sum(dim=-1, keepdim=True).clamp_min(1e-12)).to(self.dtype)

            if expert_hist is not None:
                counts = torch.bincount(top_idx.reshape(-1), minlength=self.arch.num_experts).tolist()
                eh = expert_hist[l_idx]
                for ei, cv in enumerate(counts):
                    eh[ei] += int(cv)

            w_gu = self.sd[f"{mpfx}.experts.gate_up_proj"]
            w_dn = self.sd[f"{mpfx}.experts.down_proj"]
            moe_out = torch.zeros_like(x_flat, dtype=self.dtype)
            for eid in torch.unique(top_idx).tolist():
                tok_pos, k_pos = torch.where(top_idx == eid)
                gp, up = F.linear(x_flat[tok_pos], w_gu[eid]).chunk(2, dim=-1)
                eo = F.linear(F.silu(gp) * up, w_dn[eid]) * top_w[tok_pos, k_pos].unsqueeze(-1)
                moe_out = moe_out.index_add(0, tok_pos, eo) if grad_enabled else moe_out.index_add_(0, tok_pos, eo)

            sh_g = self._lin(x_flat, f"{mpfx}.shared_expert.gate_proj.weight")
            sh_u = self._lin(x_flat, f"{mpfx}.shared_expert.up_proj.weight")
            sh_out = self._lin(F.silu(sh_g) * sh_u, f"{mpfx}.shared_expert.down_proj.weight")
            sh_gate = torch.sigmoid(self._lin(x_flat, f"{mpfx}.shared_expert_gate.weight"))
            mlp_out = (moe_out + sh_gate * sh_out).reshape(bsz, slen, self.arch.hidden_size)
            hidden_states = hyper_in + (mlp_out.unsqueeze(-2) * inj_w.unsqueeze(-1)).flatten(-2)

        final_h = self._run_hc(hidden_states, "model.language_model.hyper_connection_mixer", use_combine=False)
        return self._lin(final_h, "lm_head.weight")

    def eval_chunks(
        self,
        chunks: Sequence[Sequence[int]],
        *,
        teacher_top64: list[tuple[Any, Any]] | None = None,
        collect_teacher_top64: bool = False,
        expert_hist: list[list[int]] | None = None,
    ) -> dict[str, Any]:
        import torch
        import torch.nn.functional as F

        total_nll = 0.0
        total_tok = 0
        total_kl = 0.0
        saved_top64: list[tuple[Any, Any]] = []
        with torch.no_grad():
            for ci, ch in enumerate(chunks):
                inp = torch.tensor([ch[:-1]], dtype=torch.int64, device=self.device)
                tgt = torch.tensor([ch[1:]], dtype=torch.int64, device=self.device)
                logits = self.forward(inp, caches=None, expert_hist=expert_hist)  # [1, S, V]
                log_p = F.log_softmax(logits[0].float(), dim=-1)  # [S, V]
                nll = float(F.nll_loss(log_p, tgt[0], reduction="sum").item())
                total_nll += nll
                total_tok += int(tgt.numel())

                if collect_teacher_top64:
                    tv, ti = torch.topk(log_p, k=min(64, log_p.shape[-1]), dim=-1)
                    saved_top64.append((ti.to("cpu", dtype=torch.int32), tv.to("cpu", dtype=torch.float16)))
                if teacher_top64 is not None:
                    ti_c, tv_c = teacher_top64[ci]
                    ti_d = ti_c.to(self.device, dtype=torch.int64)
                    t_lp = tv_c.to(self.device, dtype=torch.float32)
                    t_p = torch.softmax(t_lp, dim=-1)
                    s_lp = log_p.gather(-1, ti_d)
                    s_lp_norm = F.log_softmax(s_lp, dim=-1)
                    kl = float((t_p * (torch.log(t_p.clamp_min(1e-12)) - s_lp_norm)).sum(dim=-1).sum().item())
                    total_kl += kl

        mean_nll = total_nll / max(1, total_tok)
        out: dict[str, Any] = {
            "tokens": total_tok,
            "nll": round(mean_nll, 6),
            "ppl": round(math.exp(min(mean_nll, 20.0)), 4),
        }
        if teacher_top64 is not None:
            out["top64_kl_div"] = round(total_kl / max(1, total_tok), 6)
        if collect_teacher_top64:
            out["teacher_top64"] = saved_top64
        return out

    def generate_greedy(
        self,
        prompt_ids: Sequence[int],
        *,
        max_new_tokens: int = 64,
        eos_ids: Sequence[int] = (248044, 248046),
    ) -> list[int]:
        import torch

        eos_set = set(int(x) for x in eos_ids)
        caches = [{} for _ in range(self.arch.num_layers)]
        gen = [int(t) for t in prompt_ids]
        with torch.no_grad():
            inp = torch.tensor([gen], dtype=torch.int64, device=self.device)
            logits = self.forward(inp, caches=caches)
            nxt = int(logits[0, -1].argmax(dim=-1).item())
            gen.append(nxt)
            for _ in range(max_new_tokens - 1):
                if nxt in eos_set:
                    break
                tok = torch.tensor([[nxt]], dtype=torch.int64, device=self.device)
                logits = self.forward(tok, caches=caches)
                nxt = int(logits[0, -1].argmax(dim=-1).item())
                gen.append(nxt)
        return gen[len(prompt_ids):]


def train_k1_lora_recovery(
    model: Qwen4InMemoryModel,
    cal_chunks: Sequence[Sequence[int]],
    cal_teacher_top64: Sequence[tuple[Any, Any]],
    *,
    rank: int = 16,
    epochs: int = 2,
    lr: float = 2e-4,
    max_seq_len: int = 256,
) -> dict[str, Any]:
    """Train compact K=1 rank-16 BF16 LoRA adapters on attention output + shared expert down_proj via KL distillation."""
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    t0 = time.perf_counter()
    target_keys: list[str] = []
    for l_idx in range(model.arch.num_layers):
        lpfx = f"model.language_model.layers.{l_idx}"
        is_qsa = ((l_idx + 1) % model.arch.full_attention_interval) == 0
        target_keys.append(f"{lpfx}.self_attn.o_proj.weight" if is_qsa else f"{lpfx}.linear_attn.out_proj.weight")
        target_keys.append(f"{lpfx}.mlp.shared_expert.down_proj.weight")

    params: list[Any] = []
    lora_dict: dict[str, tuple[Any, Any, float]] = {}
    total_lora_params = 0
    for tk in target_keys:
        out_f, in_f = model.sd[tk].shape
        r = min(rank, out_f, in_f)
        a_p = nn.Parameter(torch.empty((r, in_f), device=model.device, dtype=torch.float32))
        b_p = nn.Parameter(torch.zeros((out_f, r), device=model.device, dtype=torch.float32))
        nn.init.kaiming_uniform_(a_p, a=math.sqrt(5.0))
        lora_dict[tk] = (a_p, b_p, 1.0 / math.sqrt(float(r)))
        params.extend([a_p, b_p])
        total_lora_params += int(a_p.numel() + b_p.numel())

    model.lora_modules = lora_dict
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.01)
    n_steps = max(1, epochs * len(cal_chunks))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_steps, eta_min=lr * 0.1)

    losses: list[float] = []
    step = 0
    for ep in range(epochs):
        for ci, ch in enumerate(cal_chunks):
            opt.zero_grad(set_to_none=True)
            s_use = min(len(ch) - 1, max_seq_len)
            inp = torch.tensor([ch[:s_use]], dtype=torch.int64, device=model.device)
            tgt = torch.tensor([ch[1 : s_use + 1]], dtype=torch.int64, device=model.device)
            ti_c, tv_c = cal_teacher_top64[ci]
            ti_d = ti_c[:s_use].to(model.device, dtype=torch.int64)
            t_lp = tv_c[:s_use].to(model.device, dtype=torch.float32)
            t_p = torch.softmax(t_lp, dim=-1)

            logits = model.forward(inp, caches=None, grad_enabled=True)
            log_p = F.log_softmax(logits[0].float(), dim=-1)
            s_lp = F.log_softmax(log_p.gather(-1, ti_d), dim=-1)
            kl_loss = (t_p * (torch.log(t_p.clamp_min(1e-12)) - s_lp)).sum(dim=-1).mean()
            ce_loss = F.nll_loss(log_p, tgt[0])
            loss = kl_loss + 0.15 * ce_loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            sched.step()
            losses.append(float(loss.item()))
            step += 1

    return {
        "rank": rank,
        "num_adapters": len(target_keys),
        "total_lora_params": total_lora_params,
        "lora_bf16_mib": round((total_lora_params * 2) / float(1024 * 1024), 3),
        "steps": step,
        "loss_first": round(losses[0], 5) if losses else 0.0,
        "loss_last": round(losses[-1], 5) if losses else 0.0,
        "wall_seconds": round(time.perf_counter() - t0, 2),
    }


def save_lora_safetensors(lora_modules: Mapping[str, tuple[Any, Any, float]], out_path: Path) -> str:
    import torch
    from safetensors.torch import save_file

    tensors: dict[str, Any] = {}
    for tk, (a_p, b_p, sc) in sorted(lora_modules.items()):
        tensors[f"{tk}.lora_A"] = a_p.detach().to(device="cpu", dtype=torch.bfloat16).contiguous()
        tensors[f"{tk}.lora_B"] = b_p.detach().to(device="cpu", dtype=torch.bfloat16).contiguous()
        tensors[f"{tk}.lora_scale"] = torch.tensor([float(sc)], dtype=torch.float32)
    save_file(tensors, str(out_path))
    return hashlib.sha256(out_path.read_bytes()).hexdigest()


def run_full_pipeline(
    *,
    model_dir: Path,
    out_dir: Path,
    clusters_parquet: Path | None,
    wt2_test_parquet: Path | None,
    wt2_val_parquet: Path | None,
    device: str = "cuda:0",
    eval_chunks_n: int = 16,
    cal_chunks_n: int = 32,
    seq_len: int = 512,
    max_gen_tokens: int = 64,
    lora_epochs: int = 2,
    lora_rank: int = 16,
    lora_seq_len: int = 256,
    ple_sample_rows_per_head: int = 2048,
    skip_lora: bool = False,
    is_mock: bool = False,
) -> dict[str, Any]:
    import torch

    t_start = time.perf_counter()
    out_dir.mkdir(parents=True, exist_ok=True)
    arch = _load_arch_from_config(model_dir)
    _log(f"Loaded arch: L={arch.num_layers} H={arch.hidden_size} E={arch.num_experts} top_k={arch.top_k} PLE_shards={arch.ple_shards}")

    # Load tokenizer (or mock id list)
    tokenizer = None
    tok_path = model_dir / "tokenizer-compat" / "tokenizer.json"
    if not tok_path.is_file():
        tok_path = model_dir / "tokenizer.json"
    if tok_path.is_file():
        from tokenizers import Tokenizer

        tokenizer = Tokenizer.from_file(str(tok_path))

    if wt2_test_parquet is not None and wt2_test_parquet.is_file() and tokenizer is not None:
        eval_chunks = _load_wikitext_chunks(wt2_test_parquet, tokenizer, seq_len, eval_chunks_n)
        cal_chunks = _load_wikitext_chunks(wt2_val_parquet, tokenizer, seq_len, cal_chunks_n)
    else:
        # Deterministic mock chunks for --mock-selftest
        rng_g = torch.Generator().manual_seed(20261205)
        eval_chunks = [torch.randint(4, arch.vocab_size, (seq_len + 1,), generator=rng_g).tolist() for _ in range(eval_chunks_n)]
        cal_chunks = [torch.randint(4, arch.vocab_size, (seq_len + 1,), generator=rng_g).tolist() for _ in range(cal_chunks_n)]

    # ------------------------------------------------------------------
    # Phase 1: Real layers.1.ple & embed_tokens diagnosis (~60-90s)
    # ------------------------------------------------------------------
    _log("=== Phase 1: Real layers.1.ple & embed_tokens Diagnosis ===")
    t1 = time.perf_counter()
    base_diag = diagnose_checkpoint_dir(
        model_dir,
        clusters_path=clusters_parquet,
        weight_source=("mock_safetensors" if is_mock else "real_qwen4_35b_a3b_849378c8"),
    )
    sample_toks = [t for ch in eval_chunks[:8] for t in ch[:512]]
    g0_g4_diag = measure_real_ple_g0_g4_and_coherence(
        model_dir,
        base_diag,
        clusters_parquet=clusters_parquet,
        sample_token_ids=sample_toks,
        device=device,
        sample_rows_per_head=ple_sample_rows_per_head,
    )
    full_ple_diag = dict(base_diag)
    full_ple_diag["real_ple_g0_g4_and_coherence"] = g0_g4_diag
    full_ple_diag["upstream_repo"] = QWEN4_35B_A3B_SPEC["upstream_repo"]
    full_ple_diag["upstream_sha"] = QWEN4_35B_A3B_SPEC["upstream_sha"]
    full_ple_diag["phase1_wall_seconds"] = round(time.perf_counter() - t1, 2)
    diag_path = out_dir / "real_qwen4_ple_diagnosis.json"
    diag_sha = write_json_strict_file(diag_path, full_ple_diag)
    _log(
        f"Phase 1 DONE in {full_ple_diag['phase1_wall_seconds']}s: "
        f"min_eta_half={base_diag['min_eta_half']} mean_eff_rank={base_diag['mean_eff_rank']} "
        f"embed_R2_adj={base_diag['embed_cluster_coherence']['overall'].get('r2_adj')} "
        f"regime={g0_g4_diag['regime_verdict_real_weights']} "
        f"G1_E8_GL={g0_g4_diag['real_ple_sqnr_db']['G1_E8_PLE_offline_gl128_4p125bpw']['sqnr_db']}dB "
        f"G3_D4SH256_GL={g0_g4_diag['real_ple_sqnr_db']['G3_D4_SHIFT256_H64_gl128_2p125bpw']['sqnr_db']}dB"
    )

    # ------------------------------------------------------------------
    # Phase 2: Load BF16 Model -> Teacher Baseline + Zipf Profiling
    # ------------------------------------------------------------------
    _log("=== Phase 2: Load BF16 Model & Run Teacher Baseline + Calibration Zipf Profiling ===")
    t2 = time.perf_counter()
    idx_raw = load_json_strict_file(model_dir / "model.safetensors.index.json", label="hf_index")
    wm = idx_raw["weight_map"]
    readers: dict[str, SafeTensorsPreReader] = {
        sh: SafeTensorsPreReader(model_dir / sh) for sh in sorted(set(wm.values()))
    }
    state_dict: dict[str, Any] = {}
    target_dtype = torch.bfloat16 if (device != "cpu" and torch.cuda.is_available()) else torch.float32
    for tname, sh in sorted(wm.items()):
        grp = classify_qwen4_tensor(tname)
        if grp in ("vit_vision", "mtp_head"):
            continue
        r = readers[sh]
        info = r.tensors[tname]
        raw = r.read_tensor_raw_slice(tname)
        dt = info["dtype"]
        shape = tuple(info["shape"])
        if dt == "BF16":
            t = torch.frombuffer(bytearray(raw), dtype=torch.bfloat16).clone().reshape(shape)
        elif dt == "F32":
            t = torch.frombuffer(bytearray(raw), dtype=torch.float32).clone().reshape(shape)
        elif dt == "I64":
            t = torch.frombuffer(bytearray(raw), dtype=torch.int64).clone().reshape(shape)
        else:
            raise ValueError(f"unsupported dtype {dt} for {tname}")
        tdev = "cpu" if grp in ("ple_ngram_table", "embed_tokens") else device
        if t.dtype != torch.int64 and grp not in ("gdn_linear_attn_small", "hyper_connection_norm", "qsa_full_attn_norm", "qsa_indexer_norm", "ple_overhead_small"):
            t = t.to(dtype=target_dtype)
        state_dict[tname] = t.to(tdev)
    del readers
    gc.collect()
    _log(f"Loaded {len(state_dict)} BF16 LM+PLE tensors in {time.perf_counter() - t2:.1f}s")

    mem_model = Qwen4InMemoryModel(state_dict, arch, device=device)

    # BF16 Teacher on Held-Out Test Split (also record exact first-4-chunk NLL for apples-to-apples PLE check)
    bf16_eval = mem_model.eval_chunks(eval_chunks, collect_teacher_top64=True)
    eval_teacher_top64 = bf16_eval.pop("teacher_top64")
    bf16_eval_4ch = mem_model.eval_chunks(eval_chunks[:4])
    _log(f"BF16 Teacher Held-Out WT2: NLL={bf16_eval['nll']} PPL={bf16_eval['ppl']} (first-4ch NLL={bf16_eval_4ch['nll']}, {bf16_eval['tokens']} toks)")

    # BF16 Teacher on Strictly Disjoint Calibration Split + Zipf Histogram
    cal_expert_hist = [[0] * arch.num_experts for _ in range(arch.num_layers)]
    bf16_cal = mem_model.eval_chunks(cal_chunks, collect_teacher_top64=(not skip_lora), expert_hist=cal_expert_hist)
    cal_teacher_top64 = bf16_cal.pop("teacher_top64", None)
    bf16_cal_4ch = mem_model.eval_chunks(cal_chunks[:4])
    zipf_hot_orders = [
        sorted(range(arch.num_experts), key=lambda e, row=cal_expert_hist[l]: (-row[e], e))
        for l in range(arch.num_layers)
    ]

    # Measure true held-out 184/256 Zipf hit rate on eval split
    vram_exp, cpu_exp = routed_expert_split_for_sku(PRIMARY_FLAGSHIP_SKU, arch.num_experts)
    eval_expert_hist = [[0] * arch.num_experts for _ in range(arch.num_layers)]
    _ = mem_model.eval_chunks(eval_chunks[:4], expert_hist=eval_expert_hist)
    hot_hits = 0
    tot_hits = 0
    for l_idx in range(arch.num_layers):
        hot_set = set(zipf_hot_orders[l_idx][:vram_exp])
        for ei, cnt in enumerate(eval_expert_hist[l_idx]):
            tot_hits += cnt
            if ei in hot_set:
                hot_hits += cnt
    heldout_zipf_hit_rate = round(hot_hits / max(1, tot_hits), 4)
    _log(f"Real Cal-Derived Zipf {vram_exp}/{arch.num_experts} Held-Out Hit Rate: {heldout_zipf_hit_rate:.4f}")

    # BF16 Teacher Live Generation
    bf16_gens: dict[str, Any] = {}
    if tokenizer is not None:
        for pid, prompt_txt in LIVE_EVAL_PROMPTS:
            pids = tokenizer.encode(_format_qwen4_prompt(prompt_txt)).ids
            out_ids = mem_model.generate_greedy(pids, max_new_tokens=max_gen_tokens)
            bf16_gens[pid] = tokenizer.decode(out_ids)
        _log(f"BF16 Teacher sample[en_lattice]: {bf16_gens['en_lattice'][:140]!r}")

    # Save 1-chunk reference logits for exact KN invariance check
    probe_inp = torch.tensor([eval_chunks[0][:64]], dtype=torch.int64, device=device)
    with torch.no_grad():
        logits_pre_kn = mem_model.forward(probe_inp).float().cpu()
    phase2_s = round(time.perf_counter() - t2, 2)

    # ------------------------------------------------------------------
    # Phase 3: PostTrain-KN (5.52M G_diag + Streaming GL(128)^16 PLE)
    # ------------------------------------------------------------------
    _log("=== Phase 3: Apply PostTrain-KN + Streaming GL(128)^16 PLE Fold ===")
    t3 = time.perf_counter()
    kn_info = apply_qwen4_posttrain_kn_torch(state_dict, arch, ple_gl_whiten=True)
    with torch.no_grad():
        logits_post_kn = mem_model.forward(probe_inp).float().cpu()
    kn_max_delta_f0 = float((logits_pre_kn - logits_post_kn).abs().max().item())
    kn_mean_delta_f0 = float((logits_pre_kn - logits_post_kn).abs().mean().item())
    del logits_pre_kn, logits_post_kn
    kn_eval_spot = mem_model.eval_chunks(eval_chunks[:2])
    phase3_s = round(time.perf_counter() - t3, 2)
    _log(
        f"Phase 3 KN DONE in {phase3_s}s: dofs_g_diag={kn_info['dofs_g_diag']} dofs_g_ple={kn_info['dofs_g_ple']} "
        f"max_delta_f0={kn_max_delta_f0:.4e} mean_delta_f0={kn_mean_delta_f0:.4e} spot_nll={kn_eval_spot['nll']}"
    )

    # ------------------------------------------------------------------
    # Phase 4: In-Place B2 Pro Quantization & Packing (.slqw v4)
    # ------------------------------------------------------------------
    _log("=== Phase 4: In-Place B2 Pro Quantization & Packing ===")
    t4 = time.perf_counter()

    # 4a. Quick 1-layer A/B codec check: D4_SHIFT256_H64 vs D4_4D4_H64 (both exact 2.125 bpw, D^3=0)
    l0_gu = state_dict["model.language_model.layers.0.mlp.experts.gate_up_proj"]
    _, _, sq_l0_d4, _ = pack_tensor_torch(l0_gu[:16], CODEC_D4_4D4_H64, return_dq=False, work_dtype="float32")
    _, _, sq_l0_sh, _ = pack_tensor_torch(l0_gu[:16], CODEC_D4_SHIFT256_H64, return_dq=False, work_dtype="float32")
    del l0_gu
    routed_codec_id = CODEC_D4_SHIFT256_H64 if sq_l0_sh >= sq_l0_d4 else CODEC_D4_4D4_H64
    _log(
        f"Routed MoE 2.125 bpw A/B (L0 16E): D4_4D4={sq_l0_d4:.3f} dB vs D4_SHIFT256={sq_l0_sh:.3f} dB "
        f"-> SELECTED {CODEC_ID_TO_NAME[routed_codec_id]}"
    )

    # 4b. Empirically gate PLE codec (2.125 bpw D4_SHIFT256 vs 4.125 bpw E8_PLE_OFFLINE) strictly on validation split!
    ple_shard_keys = [
        f"model.language_model.layers.{arch.ple_layer_idx}.ple.ple_embedding.ngram_embedding.shard_{s}.weight"
        for s in range(arch.ple_shards)
    ]
    ple_codec_id = CODEC_D4_SHIFT256_H64
    ple_codec_name = "d4_shift256_h64"
    ple_backup_needed = False
    _log("Quantizing 128 PLE shards at 2.125 bpw (d4_shift256_h64) & checking PLE-only validation Delta_NLL...")
    ple_packed_temp: dict[str, tuple[bytes, float, float]] = {}
    ple_d4_sqnrs: list[float] = []
    for sk in ple_shard_keys:
        t_gpu = state_dict[sk].to(device)
        rb, dq, sq, rt = pack_tensor_torch(t_gpu, CODEC_D4_SHIFT256_H64, return_dq=True, work_dtype="float32")
        ple_packed_temp[sk] = (rb, sq, rt)
        ple_d4_sqnrs.append(sq)
        state_dict[sk] = dq.to(device="cpu", dtype=target_dtype)
        del t_gpu, dq
    ple_only_cal = mem_model.eval_chunks(cal_chunks[:4])
    ple_delta_nll_est = round(ple_only_cal["nll"] - bf16_cal_4ch["nll"], 6)
    _log(f"PLE-only 2.125 bpw Validation(4ch) NLL={ple_only_cal['nll']} (vs BF16 cal-4ch {bf16_cal_4ch['nll']}, delta={ple_delta_nll_est:+.5f}, mean_sqnr={sum(ple_d4_sqnrs)/len(ple_d4_sqnrs):.2f} dB)")

    # Keep 2.125 bpw D4_SHIFT256 (5.07 GiB!) if PLE delta <= +0.025, else upgrade PLE to 4.125 bpw E8_PLE_OFFLINE (9.84 GiB)
    if ple_delta_nll_est > 0.025 and not is_mock:
        _log("PLE 2.125 bpw exceeded +0.025 NLL -> upgrading PLE to 4.125 bpw E8_PLE_OFFLINE (9.84 GiB)...")
        ple_packed_temp.clear()
        gc.collect()
        # Reload original BF16 PLE shards from disk and re-apply exact GL(128)^16 PLE fold only
        readers_ple: dict[str, SafeTensorsPreReader] = {}
        for sk in ple_shard_keys:
            sh = wm[sk]
            if sh not in readers_ple:
                readers_ple[sh] = SafeTensorsPreReader(model_dir / sh)
            raw = readers_ple[sh].read_tensor_raw_slice(sk)
            shape = tuple(readers_ple[sh].tensors[sk]["shape"])
            state_dict[sk] = torch.frombuffer(bytearray(raw), dtype=torch.bfloat16).clone().reshape(shape)
        # Re-load original key_proj / value_proj too so GL fold applies cleanly once
        for pk in (f"model.language_model.layers.{arch.ple_layer_idx}.ple.key_proj.weight", f"model.language_model.layers.{arch.ple_layer_idx}.ple.value_proj.weight"):
            sh = wm[pk]
            if sh not in readers_ple:
                readers_ple[sh] = SafeTensorsPreReader(model_dir / sh)
            raw = readers_ple[sh].read_tensor_raw_slice(pk)
            shape = tuple(readers_ple[sh].tensors[pk]["shape"])
            state_dict[pk] = torch.frombuffer(bytearray(raw), dtype=torch.bfloat16).clone().reshape(shape).to(device)
        del readers_ple
        # Apply PLE-only GL fold by running on a mini dict
        ple_sub = {sk: state_dict[sk] for sk in ple_shard_keys}
        for k_aux in (
            f"model.language_model.layers.{arch.ple_layer_idx}.ple.key_proj.weight",
            f"model.language_model.layers.{arch.ple_layer_idx}.ple.value_proj.weight",
            f"model.language_model.layers.{arch.ple_layer_idx}.ple.ple_embedding.ngram_heads_offsets",
            f"model.language_model.layers.{arch.ple_layer_idx}.ple.ple_embedding.ngram_heads_vocab_sizes",
        ):
            ple_sub[k_aux] = state_dict[k_aux]
        apply_qwen4_posttrain_kn_torch(ple_sub, arch, ple_gl_whiten=True)
        for k_u, v_u in ple_sub.items():
            state_dict[k_u] = v_u
        ple_codec_id = CODEC_E8_PLE_OFFLINE
        ple_codec_name = "e8_ple_offline"
        for sk in ple_shard_keys:
            t_gpu = state_dict[sk].to(device)
            rb, dq, sq, rt = pack_tensor_torch(t_gpu, CODEC_E8_PLE_OFFLINE, return_dq=True, work_dtype="float64")
            ple_packed_temp[sk] = (rb, sq, rt)
            state_dict[sk] = dq.to(device="cpu", dtype=target_dtype)
            del t_gpu, dq

    # 4c. Quantize all remaining tensors in-place and assemble tensors_with_bytes
    dec = base_diag.get("packing_decision", {})
    ple_opt = PLEOptConfig(
        layout=PLE_LAYOUT_CENTROID_TOKENPAGE,
        codec_name=ple_codec_name,
        ple_mode=int(dec.get("ple_mode", 0)),
        gl_whiten=True,
        mxfp8_ple_proj=True,
        num_centroids=(16384 if bool(dec.get("enable_global_centroids", False)) else 0),
    )

    tensors_with_bytes: list[tuple[dict[str, Any], bytes]] = []
    sqnr_by_group: dict[str, list[float]] = {}
    quant_calls = 0
    expected_quant_calls = 0
    max_rt_err = 0.0
    total_params_packed = 0
    total_payload_bytes = 0

    for tname in sorted(state_dict.keys()):
        t = state_dict[tname]
        grp = classify_qwen4_tensor(tname)
        shape = [int(d) for d in t.shape]
        sel = select_codec_and_residency(tname, grp, PRIMARY_FLAGSHIP_SKU, ple_opt=ple_opt, shape=shape)
        if sel is None:
            continue
        cid, residency = sel
        if grp == "moe_routed_experts":
            cid = routed_codec_id
        expected_quant_calls += 1

        if tname in ple_packed_temp:
            rb, sq, rt = ple_packed_temp.pop(tname)
        else:
            t_in = t.to(device) if (grp == "embed_tokens" and device != "cpu" and torch.cuda.is_available()) else t
            rb, dq, sq, rt = pack_tensor_torch(t_in, cid, return_dq=True, work_dtype="float32")
            if dq is not None and cid not in (CODEC_FP32_RAW, CODEC_INT64_RAW):
                state_dict[tname] = dq.to(device=t.device, dtype=t.dtype)
            if t_in is not t:
                del t_in
            del dq

        quant_calls += 1
        require(rt <= 1e-9, "LATTICE_RT_ERR_NONZERO", f"{tname}: rt={rt}")
        if rt > max_rt_err:
            max_rt_err = rt
        nel = 1
        for d in shape:
            nel *= d
        total_params_packed += nel
        total_payload_bytes += len(rb)
        sqnr_by_group.setdefault(grp, []).append(sq)
        tensors_with_bytes.append(
            (
                {
                    "name": tname,
                    "group": grp,
                    "codec_id": cid,
                    "residency": residency,
                    "shape": shape,
                    "sqnr_db": sq,
                    "quant_rt_err": rt,
                },
                rb,
            )
        )

    mean_sqnr_by_group = {g: round(sum(vs) / len(vs), 4) for g, vs in sorted(sqnr_by_group.items())}
    avg_bpw = round((8.0 * float(total_payload_bytes)) / float(max(total_params_packed, 1)), 4)
    phase4_quant_s = round(time.perf_counter() - t4, 2)
    _log(f"Quantized {quant_calls} tensors in {phase4_quant_s}s: avg_bpw={avg_bpw} total_payload={total_payload_bytes / GIB:.3f} GiB mean_sqnr={mean_sqnr_by_group}")

    # Evaluate Zero-Shot Quantized B2 Pro on Validation (for LoRA keep gate) + Held-Out WikiText-2
    b2_zeroshot_cal = mem_model.eval_chunks(cal_chunks[:4])
    b2_zeroshot_eval = mem_model.eval_chunks(eval_chunks, teacher_top64=eval_teacher_top64)
    b2_zeroshot_eval["delta_nll"] = round(b2_zeroshot_eval["nll"] - bf16_eval["nll"], 6)
    b2_zeroshot_eval["delta_ppl"] = round(b2_zeroshot_eval["ppl"] - bf16_eval["ppl"], 4)
    _log(
        f"B2 Pro Zero-Shot Held-Out WT2: NLL={b2_zeroshot_eval['nll']} (Delta={b2_zeroshot_eval['delta_nll']:+.6f}) "
        f"PPL={b2_zeroshot_eval['ppl']} KL={b2_zeroshot_eval['top64_kl_div']}"
    )
    b2_zeroshot_gens: dict[str, Any] = {}
    if tokenizer is not None:
        for pid, prompt_txt in LIVE_EVAL_PROMPTS:
            pids = tokenizer.encode(_format_qwen4_prompt(prompt_txt)).ids
            out_ids = mem_model.generate_greedy(pids, max_new_tokens=max_gen_tokens)
            b2_zeroshot_gens[pid] = tokenizer.decode(out_ids)
        _log(f"B2 Pro Zero-Shot sample[en_lattice]: {b2_zeroshot_gens['en_lattice'][:140]!r}")

    # ------------------------------------------------------------------
    # Phase 5: K=1 LoRA KL-Distillation Recovery (Strictly Disjoint Cal Split)
    # ------------------------------------------------------------------
    lora_info: dict[str, Any] = {"enabled": False, "kept": False}
    b2_final_eval = dict(b2_zeroshot_eval)
    b2_final_gens = dict(b2_zeroshot_gens)
    lora_path: Path | None = None
    lora_sha: str | None = None

    if not skip_lora and cal_teacher_top64 is not None:
        _log("=== Phase 5: K=1 Rank-16 BF16 LoRA KL-Distillation Recovery ===")
        lora_train = None
        for try_sl in (lora_seq_len, max(64, lora_seq_len // 2)):
            try:
                lora_train = train_k1_lora_recovery(
                    mem_model,
                    cal_chunks,
                    cal_teacher_top64,
                    rank=lora_rank,
                    epochs=lora_epochs,
                    max_seq_len=try_sl,
                )
                break
            except RuntimeError as exc:
                if "out of memory" in str(exc).lower() and try_sl > 64:
                    _log(f"Phase 5 OOM at seq_len={try_sl}; retrying cleanly at {max(64, try_sl // 2)}...")
                    mem_model.lora_modules = {}
                    gc.collect()
                    if device != "cpu" and torch.cuda.is_available():
                        torch.cuda.empty_cache()
                    continue
                _log(f"Phase 5 LoRA skipped due to runtime error: {exc}")
                mem_model.lora_modules = {}
                lora_train = None
                break
        if lora_train is not None:
            b2_lora_cal = mem_model.eval_chunks(cal_chunks[:4])
            improved = b2_lora_cal["nll"] < b2_zeroshot_cal["nll"]
            b2_lora_eval = mem_model.eval_chunks(eval_chunks, teacher_top64=eval_teacher_top64)
            b2_lora_eval["delta_nll"] = round(b2_lora_eval["nll"] - bf16_eval["nll"], 6)
            b2_lora_eval["delta_ppl"] = round(b2_lora_eval["ppl"] - bf16_eval["ppl"], 4)
            _log(
                f"B2 Pro + K=1 LoRA Validation(4ch) NLL={b2_lora_cal['nll']} (vs {b2_zeroshot_cal['nll']}, kept={improved}) | "
                f"Held-Out WT2: NLL={b2_lora_eval['nll']} (Delta={b2_lora_eval['delta_nll']:+.6f}) "
                f"PPL={b2_lora_eval['ppl']} KL={b2_lora_eval['top64_kl_div']} (train {lora_train['wall_seconds']}s)"
            )
            lora_info = {
                "enabled": True,
                "train": lora_train,
                "validation_nll_before": b2_zeroshot_cal["nll"],
                "validation_nll_after": b2_lora_cal["nll"],
                "heldout_eval": b2_lora_eval,
                "kept": improved,
            }
            if improved:
                lora_path = out_dir / "lora_k1_recovery.safetensors"
                lora_sha = save_lora_safetensors(mem_model.lora_modules, lora_path)
                lora_info["filename"] = lora_path.name
                lora_info["sha256"] = lora_sha
                b2_final_eval = dict(b2_lora_eval)
                if tokenizer is not None:
                    b2_final_gens = {}
                    for pid, prompt_txt in LIVE_EVAL_PROMPTS:
                        pids = tokenizer.encode(_format_qwen4_prompt(prompt_txt)).ids
                        out_ids = mem_model.generate_greedy(pids, max_new_tokens=max_gen_tokens)
                        b2_final_gens[pid] = tokenizer.decode(out_ids)
                    _log(f"B2 Pro + K=1 LoRA sample[en_lattice]: {b2_final_gens['en_lattice'][:140]!r}")
            else:
                mem_model.lora_modules = {}

    # ------------------------------------------------------------------
    # Phase 6: Write .slqw v4 + Verify + SiliQwen4PackedEngine GPU Smoke
    # ------------------------------------------------------------------
    _log("=== Phase 6: Stream-Write Verified .slqw v4 Archive & Packed Engine Smoke ===")
    t6 = time.perf_counter()
    # Free 65 GiB BF16 GPU + 39 GiB CPU state_dict BEFORE writing/reloading packed archive!
    del mem_model
    state_dict.clear()
    del state_dict
    gc.collect()
    if device != "cpu" and torch.cuda.is_available():
        torch.cuda.empty_cache()

    flags = (
        FLAG_KN_APPLIED
        | FLAG_PLE_H128_FOLDED
        | FLAG_PLE_GL_WHITENED
        | FLAG_PLE_TOKEN_MAJOR_ZIPF
        | FLAG_PLE_MXFP8_PROJ
        | FLAG_QSA_Q5_BLOCK4_D4
        | FLAG_DETREDUCE_FIX_A
    )
    if ple_opt.num_centroids > 0:
        flags |= FLAG_PLE_CENTROID_RESIDUAL

    ind_flags = PLE_FLAG_HAS_GPU_NGRAM_HOT_CACHE | PLE_FLAG_HAS_TOKENPAGE_INDIRECTION | PLE_FLAG_GL_WHITENED
    if ple_opt.num_centroids > 0:
        ind_flags |= PLE_FLAG_HAS_CENTROID_RESIDUAL
    ple_hdr = PLEOptHeaderV4(
        ple_mode=ple_opt.ple_mode,
        active_head_dim=arch.ple_head_dim,
        ple_proj_dtype=PLE_PROJ_DTYPE_MXFP8_8P25BPW,
        indirection_flags=ind_flags,
        gpu_hot_bi_slots=ple_opt.gpu_hot_bi_slots,
        gpu_hot_tri_slots=ple_opt.gpu_hot_tri_slots,
        gpu_hot_uni_slots=ple_opt.gpu_hot_uni_slots,
        num_centroids=ple_opt.num_centroids,
        num_descriptors=arch.vocab_size,
        payload_bytes=total_payload_bytes,
        payload_crc32=0,
        payload_sha256=b"\x00" * 32,
    )

    extra_manifest: dict[str, Any] = {
        "upstream_repo": QWEN4_35B_A3B_SPEC["upstream_repo"],
        "upstream_sha": QWEN4_35B_A3B_SPEC["upstream_sha"],
        "upstream_license": QWEN4_35B_A3B_SPEC["upstream_license"],
        "is_primary_flagship": True,
        "quant_calls": quant_calls,
        "expected_quant_calls": expected_quant_calls,
        "calibrated_centroids": {
            "d4_4d4star": 64,
            "d4_4d4": 256,
            "d4_shift256": 256,
            "e8_voronoi_16": 65536,
        },
        "tokens_processed": int(bf16_eval["tokens"] + bf16_cal["tokens"]),
        "effective_bpw": avg_bpw,
        "max_lattice_rt_err": sanitize_zero_float(max_rt_err),
        "mean_sqnr_db_by_group": mean_sqnr_by_group,
        "routed_moe_codec": CODEC_ID_TO_NAME[routed_codec_id],
        "ple_opt": {
            "layout": ple_opt.layout,
            "codec": ple_opt.codec_name,
            "ple_mode": ple_opt.ple_mode,
            "gl_whiten": True,
            "mxfp8_ple_proj": True,
            "num_centroids": ple_opt.num_centroids,
        },
        "qsa_indexer_mode": "q5_d4_h64",
        "slqw4ple_header_v4": ple_hdr.to_manifest_dict(),
        "posttrain_kn": {k: v for k, v in kn_info.items()},
        "zipf_hot_orders": zipf_hot_orders,
        "k1_lora_attached": bool(lora_path is not None),
        "k1_lora_filename": lora_path.name if lora_path is not None else None,
    }

    fname = "siliqwen4_b2.slqw"
    archive_path = out_dir / fname
    pack_res = write_slqw4_archive(
        archive_path,
        sku=PRIMARY_FLAGSHIP_SKU,
        flags=flags,
        arch=arch.to_int_dict(),
        routed_vram_experts=vram_exp,
        routed_cpu_experts=cpu_exp,
        tensors_with_bytes=tensors_with_bytes,
        extra_manifest=extra_manifest,
    )
    del tensors_with_bytes
    gc.collect()
    _log(f"Wrote {archive_path.name}: {pack_res['archive_bytes'] / GIB:.3f} GiB sha256={pack_res['archive_sha256'][:16]}...")

    # Pre-load fail-closed verification
    vinfo = verify_slqw4_archive(archive_path)
    _log(f"verify_slqw4_archive PASS: gpu_payload={vinfo['gpu_payload_bytes'] / GIB:.3f} GiB cpu_payload={vinfo['cpu_payload_bytes'] / GIB:.3f} GiB")

    # Smoke-test reloading through SiliQwen4PackedEngine (proves <= 7.8 GiB VRAM fit on GPU!)
    if device != "cpu" and torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats(torch.device(device))
    eng = SiliQwen4PackedEngine(
        archive_path,
        lora_path=lora_path,
        device=device,
        max_vram_gib=7.80,
        skip_preload_verify=True,
        nvfp4_kv=True,
    )
    try:
        if tokenizer is not None:
            smoke_pids = tokenizer.encode(_format_qwen4_prompt(LIVE_EVAL_PROMPTS[0][1])).ids
        else:
            smoke_pids = eval_chunks[0][:16]
        packed_smoke = eng.generate_greedy(smoke_pids, max_new_tokens=min(32, max_gen_tokens), measure_nvml=True)
        packed_smoke_text = tokenizer.decode(packed_smoke["new_tokens"]) if tokenizer is not None else str(packed_smoke["new_tokens"][:8])
    finally:
        eng.close()
        del eng
        gc.collect()
        if device != "cpu" and torch.cuda.is_available():
            torch.cuda.empty_cache()

    _log(
        f"SiliQwen4PackedEngine GPU smoke PASS: peak_vram={packed_smoke['peak_vram_gib']} GiB "
        f"decode_tok_s={packed_smoke['decode_tok_s']} hot_hit_rate={packed_smoke['hot_hit_rate']} "
        f"text={packed_smoke_text[:100]!r}"
    )

    full_budget = compute_qwen4_8gb_budget(
        PRIMARY_FLAGSHIP_SKU,
        ple_codec_id=ple_codec_id,
        ple_mxfp8_proj=True,
        routed_codec_id=routed_codec_id,
    )
    full_budget_q5 = compute_qwen4_8gb_budget(
        PRIMARY_FLAGSHIP_SKU,
        ple_codec_id=ple_codec_id,
        ple_mxfp8_proj=True,
        qsa_indexer_mode="q5_d4_h64",
        routed_codec_id=routed_codec_id,
    )
    full_budget_q5_cache = compute_qwen4_8gb_budget(
        PRIMARY_FLAGSHIP_SKU,
        ple_codec_id=ple_codec_id,
        ple_mxfp8_proj=False,
        ple_gpu_cache_bytes=41_224_192,
        qsa_indexer_mode="q5_d4_h64",
        routed_codec_id=routed_codec_id,
    )
    gpu_payload_delta_b = int(vinfo["gpu_payload_bytes"]) - int(full_budget["gpu_weights_bytes"])
    gpu_payload_delta_expl = (
        "35 int64 PLE metadata scalars (ngram_heads_offsets[16], ngram_heads_vocab_sizes[16], "
        "layer_multipliers[3]) stored at 8 B vs 4 B FP32 estimate = +140 B"
        if gpu_payload_delta_b == 140
        else ("mock_small_arch_payload" if is_mock else f"actual_minus_analytical_bytes={gpu_payload_delta_b}")
    )
    q5_alloc_32k_b = int(full_budget_q5["vram_total_32k_bytes"]) - CUDA_CTX_OVERHEAD_BYTES
    q5_alloc_64k_b = int(full_budget_q5["vram_total_64k_bytes"]) - CUDA_CTX_OVERHEAD_BYTES
    q5_alloc_128k_b = int(full_budget_q5["vram_total_128k_bytes"]) - CUDA_CTX_OVERHEAD_BYTES
    kv_cache_modes = {
        "bf16_reference": {
            "bytes_per_tok_35b": 23040,
            "practical_8gb_max_ctx_tokens": "16384-24576",
            "verified_smoke_peak_vram_gib": float(packed_smoke["peak_vram_gib"]),
        },
        "packed_q5_default": {
            "bytes_per_tok_35b": 5845,
            "main_kv_bytes_per_tok": 5760,
            "q5_d4_indexer_bytes_per_tok": 85,
            "rolling_tail_bytes_35b": 7680,
            "recurrent_plus_scratch_mib": round((CONSTANT_RECURRENT_BYTES + STATIC_SCRATCH_BYTES) / float(MIB), 2),
            "cuda_ctx_overhead_mib": round(CUDA_CTX_OVERHEAD_BYTES / float(MIB), 2),
            "vram_alloc_32k_gib": round(q5_alloc_32k_b / float(GIB), 4),
            "vram_alloc_64k_gib": round(q5_alloc_64k_b / float(GIB), 4),
            "vram_alloc_128k_gib": round(q5_alloc_128k_b / float(GIB), 4),
            "vram_total_with_cuda_ctx_128k_gib": float(full_budget_q5["vram_total_128k_gib"]),
            "vram_128k_free_mib_mxfp8_only": float(full_budget_q5["vram_free_128k_mib"]),
            "vram_128k_free_mib_with_39p31mib_slqw4ple_cache": float(full_budget_q5_cache["vram_free_128k_mib"]),
            "verification_status": "verified_cpu_deterministic_unit_test_pending_live_longctx_gpu_timing",
        },
    }
    gates = {
        "quant_calls_exact": quant_calls == expected_quant_calls,
        "lattice_roundtrip_zero_err": max_rt_err == 0.0,
        "full_35b_fits_7p5gib_weights": bool(full_budget["fits_7p5gib_weights"]),
        "full_35b_fits_8gib_64k": bool(full_budget["fits_8gib_64k"]),
        "full_35b_fits_31gib_ram": bool(full_budget["fits_31gib_ram_with_8gib_os"]),
        "archive_verified_preload": bool(vinfo["verified"]),
        "gpu_payload_under_7p5gib": int(vinfo["gpu_payload_bytes"]) <= int(7.5 * GIB),
        "packed_engine_peak_vram_under_7p8gib": float(packed_smoke["peak_vram_gib"]) <= 7.80,
    }
    verdict = {
        "schema": "siliqwen4_stage1_verdict.v1",
        "sku": PRIMARY_FLAGSHIP_SKU,
        "is_primary_flagship": True,
        "archive_filename": fname,
        "archive_bytes": pack_res["archive_bytes"],
        "archive_sha256": pack_res["archive_sha256"],
        "payload_bytes": pack_res["payload_bytes"],
        "payload_crc32": pack_res["payload_crc32"],
        "payload_sha256": pack_res["payload_sha256"],
        "iris_step_fmix32": pack_res["iris_step_fmix32"],
        "iris_full_fmix32": pack_res["iris_full_fmix32"],
        "num_tensors": pack_res["num_tensors"],
        "gpu_payload_bytes": int(vinfo["gpu_payload_bytes"]),
        "gpu_payload_vs_analytical_delta_bytes": gpu_payload_delta_b,
        "gpu_payload_delta_explanation": gpu_payload_delta_expl,
        "cpu_payload_bytes": int(vinfo["cpu_payload_bytes"]),
        "quant_calls": quant_calls,
        "expected_quant_calls": expected_quant_calls,
        "calibrated_centroids": extra_manifest["calibrated_centroids"],
        "tokens_processed": int(bf16_eval["tokens"] + bf16_cal["tokens"]),
        "effective_bpw": avg_bpw,
        "routed_moe_codec": CODEC_ID_TO_NAME[routed_codec_id],
        "max_lattice_rt_err": sanitize_zero_float(max_rt_err),
        "mean_sqnr_db_by_group": mean_sqnr_by_group,
        "ple_opt": extra_manifest["ple_opt"],
        "full_35b_budget": full_budget,
        "kv_cache_modes": kv_cache_modes,
        "energy_power_status": ENERGY_POWER_STATUS_UNCONTROLLED,
        "energy_disclaimer": ENERGY_DISCLAIMER,
        "gates": gates,
        "overall_pass": all(gates.values()),
    }
    verdict_path = out_dir / "STAGE1_VERDICT.json"
    write_json_strict_file(verdict_path, verdict)
    # Confirm verify_slqw4_archive passes WITH verdict_path
    verify_slqw4_archive(archive_path, verdict_path=verdict_path)

    total_wall_s = round(time.perf_counter() - t_start, 2)
    telemetry = {
        "schema": "brev_siliqwen4_b2pro_telemetry.v1",
        "upstream_repo": QWEN4_35B_A3B_SPEC["upstream_repo"],
        "upstream_sha": QWEN4_35B_A3B_SPEC["upstream_sha"],
        "is_mock": is_mock,
        "total_wall_seconds": total_wall_s,
        "phase_wall_seconds": {
            "phase1_ple_diag": full_ple_diag["phase1_wall_seconds"],
            "phase2_bf16_teacher_and_zipf": phase2_s,
            "phase3_posttrain_kn": phase3_s,
            "phase4_quant_pack": phase4_quant_s,
            "phase5_k1_lora": lora_info.get("train", {}).get("wall_seconds", 0.0),
            "phase6_write_verify_smoke": round(time.perf_counter() - t6, 2),
        },
        "ple_diagnosis_sha256": diag_sha,
        "kn_invariance": {
            "dofs_g_diag": kn_info["dofs_g_diag"],
            "dofs_g_ple": kn_info["dofs_g_ple"],
            "energy_before": kn_info["energy_before"],
            "energy_after": kn_info["energy_after"],
            "bf16_max_delta_f0": float(f"{kn_max_delta_f0:.4e}"),
            "bf16_mean_delta_f0": float(f"{kn_mean_delta_f0:.4e}"),
            "spot_nll": kn_eval_spot["nll"],
        },
        "routed_moe_codec_ab": {
            "d4_4d4_h64_l0_sqnr_db": round(sq_l0_d4, 4),
            "d4_shift256_h64_l0_sqnr_db": round(sq_l0_sh, 4),
            "selected": CODEC_ID_TO_NAME[routed_codec_id],
        },
        "ple_codec_selected": ple_codec_name,
        "ple_only_2p125bpw_delta_nll_est": ple_delta_nll_est,
        "zipf_heldout_184_256_hit_rate": heldout_zipf_hit_rate,
        "bf16_teacher_eval": bf16_eval,
        "b2_zeroshot_eval": b2_zeroshot_eval,
        "k1_lora_recovery": lora_info,
        "b2_final_eval": b2_final_eval,
        "bf16_teacher_generations": bf16_gens,
        "b2_zeroshot_generations": b2_zeroshot_gens,
        "b2_final_generations": b2_final_gens,
        "packed_engine_brev_smoke": {
            "peak_vram_gib": packed_smoke["peak_vram_gib"],
            "prefill_tok_s": packed_smoke["prefill_tok_s"],
            "decode_tok_s": packed_smoke["decode_tok_s"],
            "hot_hit_rate": packed_smoke["hot_hit_rate"],
            "text_preview": packed_smoke_text,
            "nvml_telemetry": packed_smoke["nvml_telemetry"],
        },
        "archive": {
            "filename": fname,
            "bytes": pack_res["archive_bytes"],
            "gib": round(pack_res["archive_bytes"] / float(GIB), 4),
            "sha256": pack_res["archive_sha256"],
            "effective_bpw": avg_bpw,
            "gpu_payload_gib": round(vinfo["gpu_payload_bytes"] / float(GIB), 4),
            "cpu_payload_gib": round(vinfo["cpu_payload_bytes"] / float(GIB), 4),
            "iris_step_fmix32": pack_res["iris_step_fmix32"],
            "iris_full_fmix32": pack_res["iris_full_fmix32"],
        },
        "verdict_overall_pass": verdict["overall_pass"],
    }
    telem_path = out_dir / "brev_build_telemetry.json"
    write_json_strict_file(telem_path, telemetry)

    # Write SHA256SUMS for out_dir artifacts
    sum_lines: list[str] = []
    for p in sorted(out_dir.iterdir()):
        if not p.is_file() or p.name == "SHA256SUMS":
            continue
        h = hashlib.sha256()
        with p.open("rb") as fh:
            while True:
                blk = fh.read(8 * 1024 * 1024)
                if not blk:
                    break
                h.update(blk)
        sum_lines.append(f"{h.hexdigest()}  {p.name}\n")
    atomic_write_bytes_safe(out_dir / "SHA256SUMS", "".join(sum_lines).encode("utf-8"))
    _log(f"=== ALL PHASES COMPLETE in {total_wall_s}s (overall_pass={verdict['overall_pass']}) ===")
    return telemetry


def run_mock_selftest() -> dict[str, Any]:
    """End-to-end $0 local CPU selftest of ALL 6 phases on a mini synthetic Qwen4Exp checkpoint."""
    import torch
    from safetensors.torch import save_file
    from transformers.models.qwen4_exp.configuration_qwen4_exp import Qwen4ExpTextConfig
    from transformers.models.qwen4_exp.modeling_qwen4_exp import Qwen4ExpForCausalLM

    torch.manual_seed(20261205)
    tcfg = Qwen4ExpTextConfig(
        vocab_size=256, hidden_size=64, num_hidden_layers=4,
        num_attention_heads=4, num_key_value_heads=2, head_dim=32,
        linear_conv_kernel_dim=4, linear_key_head_dim=16, linear_value_head_dim=16,
        linear_num_key_heads=2, linear_num_value_heads=4,
        moe_intermediate_size=32, shared_expert_intermediate_size=32,
        num_experts=8, num_experts_per_tok=2, hc_count=4, hc_lowrank=16,
        ple_layer_ids=[2], ple_embed_dim=64, ple_conv_kernel_size=4,
        ngram_size=3, heads_per_ngram=2, ngram_vocab_size_base=64,
        make_ngram_vocab_size_divisible_by=64, split_ngram_parts=2,
        indexer_n_heads=2, indexer_kv_heads=1, indexer_head_dim=16,
        indexer_budget=2048, indexer_compress_ratio=4, output_gate_type="sigmoid",
        bos_token_id=1, eos_token_id=2, tie_word_embeddings=False,
        rope_parameters={"mrope_interleaved": True, "mrope_section": [2, 1, 1], "partial_rotary_factor": 0.25, "rope_theta": 1e7, "rope_type": "default"},
        layer_types=["linear_attention", "linear_attention", "linear_attention", "full_attention"],
    )
    ref = Qwen4ExpForCausalLM(tcfg).eval()
    with torch.no_grad():
        for n, p in ref.named_parameters():
            if "norm" in n or "A_log" in n or "dt_bias" in n:
                p.uniform_(-0.2, 0.2)
            else:
                p.normal_(0.0, 0.05)

    with tempfile.TemporaryDirectory() as td:
        mdir = Path(td) / "mock_hf"
        odir = Path(td) / "mock_out"
        mdir.mkdir(parents=True, exist_ok=True)
        # Emit config.json in Qwen/Qwen4-35B-A3B nested text_config format
        cfg_out = {
            "architectures": ["Qwen4MoeForConditionalGeneration"],
            "model_type": "qwen4_moe",
            "text_config": {
                "num_hidden_layers": 4, "full_attention_interval": 4, "hidden_size": 64,
                "vocab_size": 256, "bos_token_id": 1, "eos_token_id": 2,
                "num_experts": 8, "num_experts_per_tok": 2, "moe_intermediate_size": 32,
                "shared_expert_intermediate_size": 32, "hc_count": 4, "hc_lowrank": 16,
                "linear_num_key_heads": 2, "linear_key_head_dim": 16,
                "linear_num_value_heads": 4, "linear_value_head_dim": 16, "linear_conv_kernel_dim": 4,
                "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 32,
                "indexer_n_heads": 2, "indexer_kv_heads": 1, "indexer_head_dim": 16,
                "ple_layer_ids": [2], "ple_embed_dim": 64, "ple_conv_kernel_size": 4,
                "ngram_size": 3, "heads_per_ngram": 2, "ngram_vocab_size_base": 64,
                "split_ngram_parts": 2,
            },
        }
        (mdir / "config.json").write_text(json.dumps(cfg_out, indent=2), encoding="utf-8")

        sd_raw = ref.state_dict()
        ple_w = sd_raw["model.layers.1.ple.ple_embedding.ngram_embedding.weight"]
        half = int(ple_w.shape[0]) // 2
        st_tensors: dict[str, Any] = {}
        for k, v in sorted(sd_raw.items()):
            if k == "model.layers.1.ple.ple_embedding.ngram_embedding.weight":
                st_tensors["model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight"] = ple_w[:half].contiguous()
                st_tensors["model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_1.weight"] = ple_w[half:].contiguous()
                continue
            nk = ("model.language_model." + k[len("model."):]) if k.startswith("model.") else k
            st_tensors[nk] = v.contiguous()
        save_file(st_tensors, str(mdir / "model-00001-of-00001.safetensors"))
        wm = {k: "model-00001-of-00001.safetensors" for k in sorted(st_tensors.keys())}
        (mdir / "model.safetensors.index.json").write_text(json.dumps({"metadata": {}, "weight_map": wm}, indent=2), encoding="utf-8")

        return run_full_pipeline(
            model_dir=mdir,
            out_dir=odir,
            clusters_parquet=None,
            wt2_test_parquet=None,
            wt2_val_parquet=None,
            device="cpu",
            eval_chunks_n=2,
            cal_chunks_n=2,
            seq_len=64,
            max_gen_tokens=4,
            lora_epochs=1,
            lora_rank=4,
            lora_seq_len=32,
            ple_sample_rows_per_head=32,
            skip_lora=False,
            is_mock=True,
        )


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Brev 1-Pass SiliQwen-4 B2 Pro Build, Eval & Pack")
    ap.add_argument("--mock-selftest", action="store_true")
    ap.add_argument("--model-dir", type=Path)
    ap.add_argument("--out-dir", type=Path)
    ap.add_argument("--clusters-parquet", type=Path, default=None)
    ap.add_argument("--wt2-test-parquet", type=Path, default=None)
    ap.add_argument("--wt2-val-parquet", type=Path, default=None)
    ap.add_argument("--device", type=str, default="cuda:0")
    ap.add_argument("--eval-chunks", type=int, default=16)
    ap.add_argument("--cal-chunks", type=int, default=32)
    ap.add_argument("--seq-len", type=int, default=512)
    ap.add_argument("--max-gen-tokens", type=int, default=64)
    ap.add_argument("--lora-epochs", type=int, default=2)
    ap.add_argument("--lora-rank", type=int, default=16)
    ap.add_argument("--lora-seq-len", type=int, default=256)
    ap.add_argument("--ple-sample-rows", type=int, default=2048)
    ap.add_argument("--skip-lora", action="store_true")
    args = ap.parse_args(argv)

    if args.mock_selftest:
        res = run_mock_selftest()
        sys.stdout.write(json.dumps({
            "verdict_overall_pass": res["verdict_overall_pass"],
            "kn_max_delta_f0": res["kn_invariance"]["bf16_max_delta_f0"],
            "bf16_nll": res["bf16_teacher_eval"]["nll"],
            "b2_zeroshot_nll": res["b2_zeroshot_eval"]["nll"],
            "b2_final_nll": res["b2_final_eval"]["nll"],
            "lora_enabled": res["k1_lora_recovery"]["enabled"],
            "lora_kept": res["k1_lora_recovery"]["kept"],
            "ple_sqnr_g3": res["ple_codec_selected"],
        }, indent=2) + "\n")
        return 0 if res["verdict_overall_pass"] else 1

    require(args.model_dir is not None and args.out_dir is not None, "BAD_ARGS", "--model-dir and --out-dir required")
    res = run_full_pipeline(
        model_dir=args.model_dir,
        out_dir=args.out_dir,
        clusters_parquet=args.clusters_parquet,
        wt2_test_parquet=args.wt2_test_parquet,
        wt2_val_parquet=args.wt2_val_parquet,
        device=args.device,
        eval_chunks_n=args.eval_chunks,
        cal_chunks_n=args.cal_chunks,
        seq_len=args.seq_len,
        max_gen_tokens=args.max_gen_tokens,
        lora_epochs=args.lora_epochs,
        lora_rank=args.lora_rank,
        lora_seq_len=args.lora_seq_len,
        ple_sample_rows_per_head=args.ple_sample_rows,
        skip_lora=args.skip_lora,
        is_mock=False,
    )
    return 0 if res["verdict_overall_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
