#!/usr/bin/env python3
"""Pure-CPU stdlib-only 3x -I isolated test suite & R5 negative controls for siliqwen."""

from __future__ import annotations

import ast
import math
import os
from pathlib import Path
import random
import re
import sys
import tempfile
import unittest

sys.dont_write_bytecode = True
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import siliqwen  # noqa: E402
from siliqwen._validation import load_json_strict, write_json_strict  # noqa: E402
from siliqwen.canonical_reduce import f32_bits  # noqa: E402

SLASH = chr(47)
HOST_USER_RE = re.compile(
    "(?:" + SLASH + "ho" + "me" + SLASH + "|" + SLASH + "Us" + "ers" + SLASH + ")[A-Za-z0-9._-]+"
)


class TestSiliQwenCPU(unittest.TestCase):
    def test_01_repo_hygiene_no_bare_asserts_no_leaks(self) -> None:
        self.assertGreaterEqual(len(list((REPO_ROOT / "siliqwen").glob("*.py"))), 10)
        for p in sorted(REPO_ROOT.rglob("*")):
            if ".git" in p.parts:
                continue
            self.assertFalse(p.is_symlink(), f"Symlink forbidden: {p}")
            self.assertNotEqual(p.name, "__pycache__", f"Bytecode cache forbidden: {p}")
            self.assertNotIn(p.suffix, (".pyc", ".pyo", ".safetensors", ".bin", ".o", ".so"))
            if p.is_file() and p.suffix in (".py", ".md", ".txt", ".json", ".yml", ".yaml", ".toml", ".c", ".cu", ".cuh"):
                raw = p.read_bytes()
                self.assertNotIn(b"\r", raw, f"CRLF forbidden in {p}")
                txt = raw.decode("utf-8")
                self.assertIsNone(HOST_USER_RE.search(txt), f"Host user path leak in {p}")
                if p.suffix == ".py":
                    tree = ast.parse(txt, filename=str(p))
                    for node in ast.walk(tree):
                        self.assertNotIsInstance(node, ast.Assert, f"Bare assert in {p}:{getattr(node, 'lineno', 0)}")

        # Ensure siliqwen imports cleanly without heavy third-party packages
        self.assertNotIn("torch", sys.modules)
        self.assertNotIn("transformers", sys.modules)

    def test_02_canonical_binary_tree_f32_zero_ulp(self) -> None:
        rng = random.Random(223001)
        vals = [rng.gauss(0.0, 1.0) for _ in range(128)]
        s0 = siliqwen.canonical_tree_sum_f32(vals)
        s1 = siliqwen.canonical_tree_sum_f32(vals)
        self.assertEqual(f32_bits(s0), f32_bits(s1))

        # 1536 = 12 * 128 must reduce deterministically and compose 128-element chunks
        x1536 = [rng.gauss(0.0, 1.5) for _ in range(1536)]
        gamma = [rng.uniform(0.7, 1.3) for _ in range(1536)]
        chunk_sums = [siliqwen.canonical_tree_sum_f32(x1536[i * 128 : (i + 1) * 128]) for i in range(12)]
        composed = siliqwen.canonical_tree_sum_f32(chunk_sums)
        direct = siliqwen.canonical_tree_sum_f32(x1536)
        self.assertEqual(f32_bits(composed), f32_bits(direct))

        rms = siliqwen.canonical_tree_rmsnorm_f32(x1536, gamma)
        self.assertEqual(len(rms), 1536)
        dot_val = siliqwen.canonical_tree_dot_f32(vals, [v * 0.5 for v in vals])
        self.assertGreater(dot_val, 0.0)

        with self.assertRaises(siliqwen.SiliQwenError):
            siliqwen.canonical_tree_dot_f32(vals, vals[:-1])
        with self.assertRaises(siliqwen.SiliQwenError):
            siliqwen.canonical_tree_sum_f32([float("nan")])

        # Cross-language golden vector bit-exact parity against canonical_hoist_sm86.cuh C++20 self-test
        lcg = 20261127
        c_vals: list[float] = []
        for _ in range(128):
            lcg = (lcg * 1664525 + 1013904223) & 0xFFFFFFFF
            c_vals.append(((lcg >> 8) / 16777216.0) - 0.5)
        self.assertEqual(f32_bits(siliqwen.canonical_tree_sum_f32(c_vals)), 0xBE71FA60)

    def test_03_a16_secded_quadlpt_and_mxfp8_cliff(self) -> None:
        cws = siliqwen.build_c16_codewords_py()
        self.assertEqual(len(cws), 2048)

        rng = random.Random(182002)
        w128 = [rng.gauss(0.0, 0.07) for _ in range(128)]
        y128, sc = siliqwen.quantize_a16_group_ball_py(w128, cws)
        self.assertGreater(sc, 0.0)
        self.assertLessEqual(sum(v * v for v in y128), 5213.0)
        for b0 in range(0, 128, 16):
            self.assertTrue(siliqwen.check_a16_syndrome_py(y128[b0 : b0 + 16]))

        # R5 negative control: 1-bit flip MUST trigger SECDED failure
        bad16 = list(y128[:16])
        bad16[3] += 1
        self.assertFalse(siliqwen.check_a16_syndrome_py(bad16))

        scores = [100.0 if i < 16 else 1.0 for i in range(256)]
        perm = siliqwen.make_quad_lpt_perm_py(scores, group_size=128, block_w=4)
        self.assertEqual(sorted(perm), list(range(256)))
        g0 = sum(scores[perm[i]] for i in range(128))
        g1 = sum(scores[perm[i]] for i in range(128, 256))
        self.assertLess(abs(g0 - g1), 1e-9)

        snake = siliqwen.make_quad_snake_perm_py(scores, group_size=128, block_w=4)
        self.assertEqual(sorted(snake), list(range(256)))

        vec32 = [rng.gauss(0.0, 0.35) for _ in range(32)]
        ue8, q8, dq32 = siliqwen.quantize_dequant_mxfp8_block32_py(vec32)
        self.assertTrue(0 <= ue8 <= 254 and len(q8) == 32)
        rel_err = math.sqrt(sum((a - b) ** 2 for a, b in zip(vec32, dq32)) / max(sum(a * a for a in vec32), 1e-12))
        self.assertLess(rel_err, 0.08)

        cliff = siliqwen.compute_l0_l27_cliff_bpw_stats()
        self.assertEqual(cliff["n_matrices"], 14)
        self.assertEqual(cliff["two_layer_weights"], 93585408)
        self.assertEqual(cliff["delta_bytes_vs_shipped"], 35418068)
        self.assertAlmostEqual(cliff["mxfp8_bpw"], 8.25, places=6)
        self.assertTrue(cliff["within_cliff_cap"])

    def test_04_gauges_hoist_es_piwl_and_qmc(self) -> None:
        gauge = siliqwen.verify_gauge_group_algebra_py()
        self.assertLess(gauge["g1_to_g4_exact_max_abs_err"], 1e-12)
        self.assertLess(gauge["h4_squared_identity_err"], 1e-12)
        self.assertTrue(gauge["o_proj_axis_required_after_h128"])

        hoist = siliqwen.verify_prefix_hoist_equivalence_py()
        self.assertEqual(hoist["max_abs_diff"], 0.0)

        qmc = siliqwen.generate_plastic_phid_qmc_block_py(128, n_pairs=4, seed=9001, d_blk=64)
        self.assertEqual(len(qmc), 4)
        for row in qmc:
            blk0_norm2 = sum(v * v for v in row[:64])
            self.assertAlmostEqual(blk0_norm2, 64.0, places=9)

        cws = siliqwen.build_c16_codewords_py()
        step_res = siliqwen.ft_piwl_step_py(
            [0] * 16,
            0.05,
            [0.08 if i == 0 else 0.0 for i in range(16)],
            [0.0] * 16,
            cws,
            rail_limit=15,
        )
        self.assertTrue(siliqwen.check_a16_syndrome_py(step_res["y_new"]))

        # Anti-windup R5 check: saturated valid A_16 rail codeword with same-sign residual freezes EF
        sat_res = siliqwen.ft_piwl_step_py(
            [15, 15, 15, 15] + [0] * 12,
            0.05,
            [0.5] + [0.0] * 15,
            [0.123] + [0.0] * 15,
            cws,
            rail_limit=15,
        )
        self.assertAlmostEqual(sat_res["ef_new"][0], 0.123, places=12)
        with self.assertRaises(siliqwen.SiliQwenError):
            siliqwen.ft_piwl_step_py([15] + [0] * 15, 0.05, [0.0] * 16, [0.0] * 16, cws)

        # LOO-ROLL exact linear oracle check
        eps = [[1.0, 0.0], [-1.0, 0.0], [0.0, 1.0], [0.0, -1.0]]
        rews = [2.0, -2.0, 4.0, -4.0]
        g_loo = siliqwen.loo_roll_estimator_py(rews, eps, sigma=1.0)
        self.assertGreater(g_loo[1], g_loo[0])

        # QR nullspace R5 check: projected delta_w is orthogonal to x_keep
        dw = [[1.0, 2.0, 3.0, 4.0], [-0.5, 1.5, -2.5, 0.5]]
        x_keep = [[1.0, 1.0, 0.0, 0.0], [0.0, 1.0, 1.0, 0.0]]
        dw_proj = siliqwen.project_nullspace_qr_py(dw, x_keep)
        for xk in x_keep:
            for row in dw_proj:
                self.assertLess(abs(sum(a * b for a, b in zip(xk, row))), 1e-12)

        d4 = siliqwen.ood_clamp_decision(step=4, cd_cal=0.58, gsm_cal=0.53, wt2val_kl=0.02, best_cd_cal=0.61, base_gsm_cal=0.51)
        self.assertEqual(d4["action"], "RECORD_ONLY")
        d8 = siliqwen.ood_clamp_decision(step=8, cd_cal=0.54, gsm_cal=0.512, wt2val_kl=0.02, best_cd_cal=0.61, base_gsm_cal=0.51)
        self.assertEqual(d8["action"], "SAVE_BEST")
        p = [0.5, 0.25, 0.125, 0.0625, 0.03, 0.02, 0.0125]
        self.assertAlmostEqual(siliqwen.coarse_kl_top_tail_py(p, [math.log(v) for v in p], top_k=4), 0.0, places=12)

    def test_05_specdec_failfast_and_sililoop_guards(self) -> None:
        ulp = siliqwen.fp16_vs_bf16_ulp_at_magnitude(22.0)
        self.assertAlmostEqual(ulp["fp16_ulp"], 0.015625, places=9)
        self.assertAlmostEqual(ulp["bf16_ulp"], 0.125, places=9)

        def _target_oracle(seq: list[int]) -> list[float]:
            last = seq[-1]
            logits = [-5.0] * 8
            logits[(last + 1) % 8] = 4.0
            logits[(last + 2) % 8] = 3.5
            return logits

        def _draft_oracle(seq: list[int]) -> list[float]:
            last = seq[-1]
            logits = [-5.0] * 8
            # Alternate high-confidence match and low-margin uncertain mismatch to exercise truncation + rollback
            if len(seq) % 3 == 0:
                logits[(last + 3) % 8] = 3.1
                logits[(last + 1) % 8] = 2.6
            else:
                logits[(last + 1) % 8] = 4.5
                logits[(last + 2) % 8] = 1.0
            return logits

        sim = siliqwen.simulate_fail_fast_speculative_py(
            _draft_oracle, _target_oracle, [1, 2], max_new_tokens=20, draft_k=6, fail_fast_margin=2.0
        )
        self.assertTrue(sim["exact_match"])
        self.assertGreater(sim["early_truncs"], 0)

        # Experimental SiliLoop parameter budget & contraction checks
        b16 = siliqwen.sililoop_param_budget(gate_rank=16, n_gates=4, num_passes=2)
        self.assertEqual(b16["norm_params"], 86_016)
        self.assertEqual(b16["controller_params"], 2_881_536)
        self.assertEqual(b16["controller_bf16_bytes"], 5_763_072)
        self.assertEqual(b16["effective_depth"], 35)
        self.assertEqual(b16["extra_bulk_params"], 0)
        b32 = siliqwen.sililoop_param_budget(gate_rank=32, n_gates=4, num_passes=3)
        self.assertEqual(b32["controller_params"], 5_634_048)
        self.assertEqual(b32["effective_depth"], 42)

        self.assertLessEqual(siliqwen.g3_noise_amplification(0.6), 2.0)
        self.assertGreater(siliqwen.g3_noise_amplification(0.625), 2.0)

        cfg = siliqwen.SiliLoopConfig(enabled=True, num_passes=2)
        ok_g = siliqwen.check_loop_contraction_py(
            [1.0, 0.5, 0.25, 0.1],
            [1.05, 0.52, 0.24, 0.12],
            prev_delta=[0.4, 0.2, 0.1, 0.0],
            cur_delta=[0.1, 0.05, 0.02, 0.01],
            config=cfg,
        )
        self.assertTrue(ok_g["admissible"])

        # R5 negative control: L18-style sign flip MUST fail contraction guard
        flip_g = siliqwen.check_loop_contraction_py([1.0, 0.5, 0.2, 0.1], [-1.0, -0.5, -0.2, -0.1], config=cfg)
        self.assertFalse(flip_g["admissible"])
        self.assertEqual(flip_g["action"], "DAMP_OR_HALT")

        with self.assertRaises(siliqwen.SiliQwenError):
            siliqwen.SiliLoopConfig(enabled=True, num_passes=4)
        with self.assertRaises(siliqwen.SiliQwenError):
            siliqwen.SiliLoopConfig(enabled=True, rho_max=0.75)

    def test_06_r5_strict_json_negative_controls(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            ok_p = td_p / "ok.json"
            write_json_strict(ok_p, {"schema": "test.v1", "ok": True})
            self.assertTrue(load_json_strict(ok_p)["ok"])

            dup_p = td_p / "dup.json"
            dup_p.write_text('{"a": 1, "a": 2}\n', encoding="utf-8")
            with self.assertRaises(siliqwen.SiliQwenError):
                load_json_strict(dup_p)

            nan_p = td_p / "nan.json"
            nan_p.write_text('{"x": NaN}\n', encoding="utf-8")
            with self.assertRaises(siliqwen.SiliQwenError):
                load_json_strict(nan_p)

            crlf_p = td_p / "crlf.json"
            crlf_p.write_bytes(b'{"a": 1}\r\n')
            with self.assertRaises(siliqwen.SiliQwenError):
                load_json_strict(crlf_p)

            sym_p = td_p / "sym.json"
            sym_p.symlink_to(ok_p)
            with self.assertRaises(siliqwen.SiliQwenError):
                load_json_strict(sym_p)


if __name__ == "__main__":
    unittest.main(verbosity=2)
