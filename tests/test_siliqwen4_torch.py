#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""$0 CPU-only PyTorch end-to-end mock selftest suite for SiliQwen-4 BANKAI (.slqw v4)."""
from __future__ import annotations

import os
from pathlib import Path
import sys
import unittest

sys.dont_write_bytecode = True
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["HF_HUB_OFFLINE"] = "1"

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from siliqwen.eval_siliqwen4_gates import run_mock_torch_gate_eval  # noqa: E402
from siliqwen.siliqwen4_codecs import PRIMARY_FLAGSHIP_SKU  # noqa: E402
from siliqwen.siliqwen4_packed_engine import run_packed_q5_kv_budget_and_parity_selftest  # noqa: E402
from siliqwen.siliqwen4_quant_packer import run_torch_selftest  # noqa: E402


class TestSiliQwen4TorchCPU(unittest.TestCase):
    def test_01_end_to_end_kn_pack_verify_dequant_prompt_loop_qsa(self) -> None:
        res = run_torch_selftest()
        self.assertTrue(res["overall_pass"])
        self.assertEqual(res["primary_flagship_sku"], PRIMARY_FLAGSHIP_SKU)
        self.assertLess(res["kn_delta_f0"], 1e-12)
        self.assertTrue(res["detreduce_torch_perm_exact"])
        for tag in ("b2_pro", "b1_pure", "b2_max", "b2_ple_opt"):
            self.assertIn(tag, res["skus"])
            entry = res["skus"][tag]
            self.assertEqual(entry["max_lattice_rt_err"], 0.0)
            self.assertEqual(entry["kirchhoff_violations"], 0)
            self.assertLess(entry["kv_gdn_cache_max_err"], 1e-4)
        b2 = res["skus"]["b2_pro"]
        self.assertTrue(b2["sililoop_check"]["tested"])
        self.assertEqual(b2["sililoop_check"]["qsa_kv_len_exact"], 6)
        self.assertTrue(b2["sililoop_check"]["atomic_nan_rejected"])
        self.assertTrue(b2["qsa_indexer_opt_check"]["tested"])
        self.assertTrue(b2["qsa_indexer_opt_check"]["det_0ulp_parity"])
        self.assertGreaterEqual(b2["qsa_indexer_opt_check"]["scan_cache_hits"], 1)
        self.assertTrue(b2["qsa_indexer_opt_check"]["q5_block4_tested"])
        self.assertGreaterEqual(b2["qsa_indexer_opt_check"]["q5_blocks_compressed"], 3)
        self.assertTrue(b2["qsa_indexer_opt_check"]["q5_splitk_0ulp_exact"])
        self.assertEqual(res["skus"]["b2_ple_opt"]["ple_layout"], "centroid_tokenpage")
        self.assertEqual(res["skus"]["b2_ple_opt"]["ple_codec"], "d4_shift256_h64")

    def test_02_fail_closed_gate_eval_and_staging_receipt_rederivation(self) -> None:
        res = run_mock_torch_gate_eval()
        self.assertTrue(res["overall_pass"])
        self.assertEqual(res["primary_flagship_sku"], "B2")
        self.assertLess(res["kn_delta_f0"], 1e-12)
        for sku in ("B2", "B1", "B2-Max"):
            self.assertIn(sku, res["skus"])
            self.assertTrue(res["skus"][sku]["overall_pass"])
            self.assertEqual(res["skus"][sku]["status"], "PROMOTE")
            self.assertTrue(res["skus"][sku]["detreduce_3x_exact"])

    def test_03_packed_q5_kv_memory_budgets_bf16_parity_and_neg_controls(self) -> None:
        res = run_packed_q5_kv_budget_and_parity_selftest()
        self.assertTrue(res["passed"])
        self.assertEqual(res["packed_q5_bytes_per_tok_35b"], 5845)
        self.assertEqual(res["bf16_bytes_per_tok_35b"], 23040)
        self.assertEqual(res["recurrent_plus_scratch_mib"], 110.02)
        self.assertGreaterEqual(res["k_nvfp4_sqnr_db"], 20.0)
        self.assertGreaterEqual(res["v_nvfp4_sqnr_db"], 20.0)
        self.assertGreaterEqual(res["idx_q5_d4_sqnr_db"], 9.5)
        for ctx_tag in ("32k", "64k", "128k"):
            b = res["ctx_budgets_35b"][ctx_tag]
            self.assertTrue(b["fits_7p8gib_alloc"])
            self.assertTrue(b["fits_8gib_vram"])
        for ve in ("168", "160"):
            for ctx_tag in ("32k", "64k", "128k"):
                self.assertTrue(res["vram_experts_profiles_35b"][ve][ctx_tag]["fits_7p5gib_laptop_with_lora"])
        self.assertGreater(res["mock_dense_prefill_cos"], 0.995)
        self.assertGreater(res["mock_dense_min_decode_cos"], 0.995)
        self.assertGreater(res["mock_sparse_min_decode_cos"], 0.980)
        for bk, bv in res["boundary_checks"].items():
            self.assertTrue(bv, f"boundary check failed: {bk}")
        for nk, nv in res["negative_controls"].items():
            self.assertTrue(nv, f"negative control failed: {nk}")


if __name__ == "__main__":
    unittest.main(verbosity=2)
