#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Pure-CPU stdlib-only 3x -I isolated verification suite for SiliQwen-4 BANKAI (.slqw v4)."""
from __future__ import annotations

import ast
import hashlib
import json
import os
from pathlib import Path
import struct
import sys
import tempfile
import unittest

sys.dont_write_bytecode = True
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["HF_HUB_OFFLINE"] = "1"

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from siliqwen.eval_siliqwen4_gates import run_gates_cpu_selftest  # noqa: E402
from siliqwen.siliqwen4_codecs import (  # noqa: E402
    CODEC_D4_4D4_H64,
    CODEC_D4_4D4STAR_H64,
    CODEC_D4_SHIFT256_H64,
    ENERGY_DISCLAIMER,
    PRIMARY_FLAGSHIP_SKU,
    SafeTensorsPreReader,
    SiliQwen4Error,
    atomic_write_bytes_safe,
    canonical_json_bytes,
    classify_qwen4_tensor,
    compute_qwen4_8gb_budget,
    strict_json_eq,
)
from siliqwen.siliqwen4_ple_tokgroup import (  # noqa: E402
    CENTROID_DISABLED_ID,
    PLE_FLAG_GL_WHITENED,
    PLE_FLAG_HAS_GPU_NGRAM_HOT_CACHE,
    PLE_FLAG_HAS_TOKENPAGE_INDIRECTION,
    PLE_MODE_CENTROID_RESIDUAL_TOKENPAGE,
    PLE_MODE_FULLRANK_GL_ZIPF,
    PLE_PROJ_DTYPE_E8_4P125BPW,
    PLE_PROJ_DTYPE_MXFP8_8P25BPW,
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
from siliqwen.siliqwen4_quant_packer import PLEOptConfig, run_cpu_selftest  # noqa: E402
from siliqwen.siliqwen4_runtime import (  # noqa: E402
    Hyst2MoECache256,
    NvmlEnergyMonitorV4,
    QSAIndexerConfig,
    SiliLoopV4Config,
    monna8,
    monna8_ball_idx,
    monna8_ultrametric_dist,
)


def _write_fake_safetensors(path: Path, tensor_name: str, payload: bytes) -> None:
    hdr_obj = {
        tensor_name: {
            "dtype": "F32",
            "shape": [len(payload) // 4],
            "data_offsets": [0, len(payload)],
        }
    }
    hdr_b = json.dumps(hdr_obj, separators=(",", ":")).encode("utf-8")
    raw = struct.pack("<Q", len(hdr_b)) + hdr_b + payload
    atomic_write_bytes_safe(path, raw)


class TestSiliQwen4CPU(unittest.TestCase):
    def test_01_zero_torch_import_and_zero_bare_asserts(self) -> None:
        self.assertNotIn("torch", sys.modules)
        self.assertNotIn("transformers", sys.modules)
        new_py = [
            REPO_ROOT / "siliqwen" / "siliqwen4_codecs.py",
            REPO_ROOT / "siliqwen" / "siliqwen4_ple_tokgroup.py",
            REPO_ROOT / "siliqwen" / "siliqwen4_runtime.py",
            REPO_ROOT / "siliqwen" / "siliqwen4_quant_packer.py",
            REPO_ROOT / "siliqwen" / "eval_siliqwen4_gates.py",
            REPO_ROOT / "scripts" / "diagnose_real_qwen4_ple.py",
            REPO_ROOT / "scripts" / "build_qwen4_clusters.py",
            REPO_ROOT / "tests" / "test_siliqwen4_cpu.py",
            REPO_ROOT / "tests" / "test_siliqwen4_torch.py",
        ]
        for p in new_py:
            self.assertTrue(p.is_file(), f"missing {p}")
            raw = p.read_bytes()
            self.assertNotIn(b"\r", raw, f"CR forbidden in {p}")
            tree = ast.parse(raw.decode("utf-8"), filename=str(p))
            for node in ast.walk(tree):
                self.assertNotIsInstance(node, ast.Assert, f"bare assert in {p}:{getattr(node, 'lineno', 0)}")

    def test_02_packer_and_gates_cpu_selftest_bit_exact(self) -> None:
        r1 = run_cpu_selftest()
        r2 = run_cpu_selftest()
        self.assertTrue(r1["overall_pass"])
        self.assertEqual(r1["primary_flagship_sku"], PRIMARY_FLAGSHIP_SKU)
        self.assertEqual(PRIMARY_FLAGSHIP_SKU, "B2")
        self.assertFalse(r1["torch_imported"])
        self.assertTrue(strict_json_eq(r1, r2))
        self.assertEqual(canonical_json_bytes(r1), canonical_json_bytes(r2))

        g1 = run_gates_cpu_selftest()
        g2 = run_gates_cpu_selftest()
        self.assertTrue(g1["overall_pass"])
        self.assertTrue(strict_json_eq(g1, g2))

    def test_03_safetensors_prereader_direct_and_hf_blobs(self) -> None:
        payload = struct.pack("<4f", 1.0, -2.5, 3.25, 0.5)
        with tempfile.TemporaryDirectory(prefix="slqw4_st_") as tmpd:
            td = Path(tmpd)
            # 1. Direct regular safetensors file
            direct_p = td / "direct.safetensors"
            _write_fake_safetensors(direct_p, "lm_head.weight", payload)
            rdr = SafeTensorsPreReader(direct_p)
            self.assertEqual(rdr.read_tensor_raw_slice("lm_head.weight"), payload)

            # 2. HF flat blobs/<sha256> symlink inside snapshots/<rev>/
            hf_root = td / "models--Qwen--Mock"
            blobs = hf_root / "blobs"
            snap = hf_root / "snapshots" / "849378c8"
            blobs.mkdir(parents=True)
            snap.mkdir(parents=True)
            blob_sha = "a" * 64
            blob_flat = blobs / blob_sha
            _write_fake_safetensors(blob_flat, "lm_head.weight", payload)
            link_flat = snap / "model-00001.safetensors"
            os.symlink(blob_flat, link_flat)
            rdr_flat = SafeTensorsPreReader(link_flat)
            self.assertEqual(rdr_flat.read_tensor_raw_slice("lm_head.weight"), payload)

            # 3. HF sharded blobs/<2hex>/<sha256> symlink
            blob_sha2 = "bc" + "d" * 62
            blob_sub = blobs / "bc"
            blob_sub.mkdir()
            blob_sharded = blob_sub / blob_sha2
            _write_fake_safetensors(blob_sharded, "lm_head.weight", payload)
            link_sharded = snap / "model-00002.safetensors"
            os.symlink(blob_sharded, link_sharded)
            rdr_sh = SafeTensorsPreReader(link_sharded)
            self.assertEqual(rdr_sh.read_tensor_raw_slice("lm_head.weight"), payload)

            # 4. Symlink escaping blobs/ MUST fail closed!
            escape_link = snap / "escape.safetensors"
            os.symlink(direct_p, escape_link)
            with self.assertRaises(SiliQwen4Error) as ctx:
                SafeTensorsPreReader(escape_link)
            self.assertEqual(ctx.exception.code, "SAFETENSORS_BLOB_ESCAPE")

    def test_04_monna8_hyst2_nvml_fallback_and_configs(self) -> None:
        self.assertEqual(len({monna8(e) for e in range(256)}), 256)
        self.assertTrue(0 <= monna8_ball_idx(184) < 16)
        self.assertEqual(monna8_ultrametric_dist(42, 42), 0.0)
        self.assertGreater(monna8_ultrametric_dist(42, 43), 0.0)

        cache = Hyst2MoECache256(num_layers=2, num_experts=256, hot_cap_per_layer=184, expert_bytes=512)
        pref = cache.lookahead_prefetch(1, [0, 183, 184, 255])
        self.assertEqual(pref, [184, 255])
        self.assertEqual(cache.verify_kirchhoff(fail_closed=True).violations, 0)

        # Hardened NvmlEnergyMonitorV4 CPU-only fallback & pre-exit guard
        mon = NvmlEnergyMonitorV4(allow_cpu_fallback=True)
        with self.assertRaises(SiliQwen4Error) as ctx:
            mon.summary(tokens=4)
        self.assertEqual(ctx.exception.code, "NVML_SUMMARY_PRE_EXIT")
        with mon:
            pass
        summ = mon.summary(tokens=8)
        self.assertFalse(summ["nvml_available"])
        self.assertFalse(summ["telemetry_complete"])
        self.assertIsNone(summ["nvml_avg_power_w"])
        self.assertEqual(summ["energy_disclaimer"], ENERGY_DISCLAIMER)

        # Modular config guards
        qcfg = QSAIndexerConfig(key_mode="d4_h64", deterministic_topk_fix_a=True, query_jerk_refresh_thresh=0.1)
        self.assertEqual(qcfg.key_mode, "d4_h64")
        lcfg = SiliLoopV4Config(enabled=True, core_start=16, core_end=24, max_passes=2, lora_rank=16)
        self.assertEqual(lcfg.max_passes, 2)
        b_ple15 = compute_qwen4_8gb_budget("B2", ple_codec_id=CODEC_D4_4D4STAR_H64)
        b_ple20 = compute_qwen4_8gb_budget("B2", ple_codec_id=CODEC_D4_4D4_H64)
        self.assertLess(b_ple15["cpu_weights_bytes"], b_ple20["cpu_weights_bytes"])
        self.assertEqual(classify_qwen4_tensor("model.language_model.layers.1.ple.key_proj.weight"), "ple_overhead_mat")

    def test_05_slqw4ple_abi_and_q5_qsa_8gb_budgets(self) -> None:
        d4s = verify_d4_shifted_256_exact()
        self.assertTrue(d4s["exact_pass"])
        self.assertEqual(d4s["count"], 256)
        self.assertEqual(d4s["max_abs_d3"], "0/1")

        # 64-bit SLQW4PLE descriptor round-trip + negative controls
        w = pack_slqw4_ple_descriptor(TIER_D4_SHIFT256_2B, 1024, CENTROID_DISABLED_ID, 777)
        self.assertEqual(unpack_slqw4_ple_descriptor(w), (TIER_D4_SHIFT256_2B, 1024, CENTROID_DISABLED_ID, 777))
        with self.assertRaises(SiliQwen4Error) as c_tier:
            pack_slqw4_ple_descriptor(4, 0, 0, 0)
        self.assertEqual(c_tier.exception.code, "SLQW4PLE_TIER_RANGE")

        # 128-byte PLEOptHeaderV4 round-trip + GL-requires-MXFP8 negative control
        hdr = PLEOptHeaderV4(
            ple_mode=PLE_MODE_CENTROID_RESIDUAL_TOKENPAGE,
            active_head_dim=128,
            ple_proj_dtype=PLE_PROJ_DTYPE_MXFP8_8P25BPW,
            indirection_flags=PLE_FLAG_HAS_GPU_NGRAM_HOT_CACHE | PLE_FLAG_HAS_TOKENPAGE_INDIRECTION | PLE_FLAG_GL_WHITENED,
            num_centroids=0,
            num_descriptors=248320,
            payload_bytes=SLQW4PLE_TIER20_PLE_BYTES,
        )
        self.assertEqual(PLEOptHeaderV4.from_bytes(hdr.to_bytes()), hdr)
        self.assertEqual(PLEOptHeaderV4.verify_manifest_dict(hdr.to_manifest_dict()), hdr)
        with self.assertRaises(SiliQwen4Error) as c_gl:
            PLEOptHeaderV4(
                ple_mode=PLE_MODE_FULLRANK_GL_ZIPF,
                ple_proj_dtype=PLE_PROJ_DTYPE_E8_4P125BPW,
                indirection_flags=PLE_FLAG_GL_WHITENED,
            )
        self.assertEqual(c_gl.exception.code, "PLE_GL_REQUIRES_MXFP8_PROJ")
        with self.assertRaises(SiliQwen4Error) as c_cfg_gl:
            PLEOptConfig(gl_whiten=True, mxfp8_ple_proj=False)
        self.assertEqual(c_cfg_gl.exception.code, "PLE_GL_REQUIRES_MXFP8_PROJ")

        # Exact combined B2 Pro + SLQW4PLE (39.31 MiB) + Q5 QSA 8 GiB budgets
        summ = compute_slqw4ple_and_q5_b2_pro_summary()
        self.assertTrue(summ["slqw4ple"]["gpu_addition_under_180mib"])
        self.assertTrue(summ["slqw4ple"]["fits_8gib_64k"])
        self.assertEqual(summ["slqw4ple"]["gpu_addition_mib"], "39.31")
        self.assertEqual(summ["q5_qsa_indexer"]["d4_h64_bytes_per_tok"], 85)
        self.assertTrue(summ["q5_qsa_indexer"]["fits_8gib_128k_q5_d4"])
        self.assertTrue(summ["q5_qsa_indexer"]["fits_8gib_256k_tiered"])
        self.assertTrue(summ["q5_qsa_indexer"]["fits_8gib_1m_tiered"])

        # Direct compute_qwen4_8gb_budget integration checks
        b_slqw = compute_qwen4_8gb_budget(
            "B2",
            ple_codec_id=CODEC_D4_SHIFT256_H64,
            ple_mxfp8_proj=True,
            ple_gpu_cache_bytes=SLQW4PLE_GPU_CACHE_BYTES,
            ple_effective_bytes=SLQW4PLE_TIER15_PLE_BYTES,
        )
        self.assertTrue(b_slqw["fits_8gib_64k"])
        self.assertLess(float(b_slqw["cpu_weights_gib"]), 6.0)
        b_q5 = compute_qwen4_8gb_budget("B2", qsa_indexer_mode="q5_d4_h64")
        self.assertTrue(b_q5["fits_8gib_128k"])
        self.assertEqual(b_q5["qsa_indexer_bytes_per_tok"], 85)

        # Auto-gate Reg-A vs Reg-B + Q5 config factory
        self.assertTrue(decide_slqw4ple_mode(min_eta_half=0.95, r2_adj=0.69)["enable_centroids"])
        self.assertFalse(decide_slqw4ple_mode(min_eta_half=0.95, r2_adj=0.05)["enable_centroids"])
        q5_cfg = QSAIndexerConfig.q5_dropin_d4()
        self.assertTrue(q5_cfg.q5_block4)
        self.assertEqual(q5_cfg.key_mode, "d4_h64")
        self.assertTrue(q5_cfg.pre_rope_d3_ema)
        self.assertEqual(q5_cfg.asym_bg_lambda, 0.0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
