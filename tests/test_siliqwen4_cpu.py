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
from siliqwen.siliqwen4_quant_packer import run_cpu_selftest  # noqa: E402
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
            REPO_ROOT / "siliqwen" / "siliqwen4_runtime.py",
            REPO_ROOT / "siliqwen" / "siliqwen4_quant_packer.py",
            REPO_ROOT / "siliqwen" / "eval_siliqwen4_gates.py",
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


if __name__ == "__main__":
    unittest.main(verbosity=2)
