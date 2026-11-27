#!/usr/bin/env python3
"""Pure-CPU synthetic PyTorch & Transformers 3x -I parity tests (< 100 MiB RAM, 0 HF weights)."""

from __future__ import annotations

import copy
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest

sys.dont_write_bytecode = True
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import torch  # noqa: E402
from safetensors.torch import save_file  # noqa: E402
from transformers import Qwen2Config, Qwen2ForCausalLM  # noqa: E402

from siliqwen._validation import SiliQwenError, sha256_file, write_json_strict  # noqa: E402
from siliqwen.canonical_reduce import canonical_tree_sum_f32, canonical_tree_sum_f32_torch, f32_bits  # noqa: E402
from siliqwen.configuration_siliquant import SiliquantConfig  # noqa: E402
from siliqwen.dequant import inspect_model, unpack_to_safetensors, verify_receipt_and_syndromes  # noqa: E402
from siliqwen.es_piwl import (  # noqa: E402
    FTPiwlState,
    ValveState,
    generate_plastic_phid_lora_es_noise,
    generate_valve_phid_noise,
    loo_roll_estimator_torch,
    project_nullspace_qr_torch,
)
from siliqwen.gauges import apply_reverse_functor_gauges, collect_wt2_activation_moments  # noqa: E402
from siliqwen.hoist import forward_qwen2_suffix, prepare_qwen2_prefix_cache  # noqa: E402
from siliqwen.modeling_siliquant import SiliquantForCausalLM, SiliquantMXFP8Linear, pack_a16_tensor  # noqa: E402
from siliqwen.mxfp8 import quantize_dequant_mxfp8_block32_py, quantize_pack_mxfp8_torch  # noqa: E402
from siliqwen.quant import build_a16_torch_tools, make_quad_lpt_perm, quantize_a16_matrix  # noqa: E402
from siliqwen.sililoop import SiliLoopConfig, build_sililoop_torch_modules, sililoop_param_budget  # noqa: E402
from siliqwen.specdec import CudaGraphCausalRunner, run_fail_fast_speculative_eager  # noqa: E402


def _make_tiny_qwen_cfg() -> Qwen2Config:
    return Qwen2Config(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=4,
        num_attention_heads=2,
        num_key_value_heads=1,
        max_position_embeddings=32,
        tie_word_embeddings=True,
    )


def _pack_synthetic_qwen(base_model: Qwen2ForCausalLM, cfg: Qwen2Config) -> tuple[SiliquantConfig, dict[str, torch.Tensor]]:
    packed_sd: dict[str, torch.Tensor] = {}
    base_sd = base_model.state_dict()
    for k, v in base_sd.items():
        if not k.startswith("model.layers.") and k != "lm_head.weight":
            packed_sd[k] = v.to(torch.bfloat16).clone() if v.is_floating_point() else v.clone()

    layer_map: dict[str, dict[str, object]] = {}
    mxfp8_map: dict[str, dict[str, object]] = {}
    suffixes = (
        "self_attn.q_proj",
        "self_attn.k_proj",
        "self_attn.v_proj",
        "self_attn.o_proj",
        "mlp.gate_proj",
        "mlp.up_proj",
        "mlp.down_proj",
    )
    gen = torch.Generator(device="cpu").manual_seed(182700)
    for li in range(int(cfg.num_hidden_layers)):
        pref = f"model.layers.{li}"
        for k, v in base_sd.items():
            if k.startswith(pref + ".") and not any(k == f"{pref}.{s}.weight" for s in suffixes):
                packed_sd[k] = v.to(torch.bfloat16).clone() if v.is_floating_point() else v.clone()

        for s in suffixes:
            lname = f"{pref}.{s}"
            w = base_sd[f"{lname}.weight"].float()
            m_r, k_c = int(w.shape[0]), int(w.shape[1])
            has_bias = f"{lname}.bias" in base_sd
            if li in (0, int(cfg.num_hidden_layers) - 1):
                mx_bufs, _, _ = quantize_pack_mxfp8_torch(w)
                for bk, bv in mx_bufs.items():
                    packed_sd[f"{lname}.{bk}"] = bv
                mxfp8_map[lname] = {"in_features": k_c, "out_features": m_r, "group_size": 32, "has_bias": has_bias}
            else:
                scores = torch.exp(torch.randn(k_c, generator=gen))
                perm = None if s == "self_attn.o_proj" else make_quad_lpt_perm(scores, group_size=32, block_w=4)
                rot = "axis" if s == "self_attn.o_proj" else "block_h4"
                cs = (scores / scores.mean().clamp_min(1e-30)).clamp_min(1e-8).pow(0.25)
                yi, sc, _, syn = quantize_a16_matrix(w, group_size=32, bpw_key="4.5", rotation=rot, colscale=cs, perm_in=perm)
                if syn != 0:
                    raise RuntimeError(f"Syndrome error on synthetic pack {lname}: {syn}")
                cs_store = cs.index_select(0, perm.long()) if perm is not None else cs
                bufs, meta = pack_a16_tensor(
                    yi.to(torch.int32), sc, group_size=32, rotation=rot, colscale_f32=cs_store, perm_in=perm, k_bits=4
                )
                for bk, bv in bufs.items():
                    packed_sd[f"{lname}.{bk}"] = bv
                layer_map[lname] = {
                    "in_features": k_c,
                    "out_features": m_r,
                    "group_size": 32,
                    "rotation": rot,
                    "k_bits": int(meta["k_bits"]),
                    "n_overflow": int(meta["n_overflow"]),
                    "ov_col_dtype": str(meta["ov_col_dtype"]),
                    "ov_val_dtype": str(meta["ov_val_dtype"]),
                    "has_colscale": True,
                    "has_perm_in": perm is not None,
                    "has_bias": has_bias,
                }

    sq_cfg = SiliquantConfig.from_base_config(
        cfg,
        siliquant_default_group_size=32,
        siliquant_recipe="SiliQwenSyntheticTest",
        siliquant_layer_map=layer_map,
        siliquant_mxfp8_layer_map=mxfp8_map,
    )
    return sq_cfg, packed_sd


class TestSiliQwenTorchCPU(unittest.TestCase):
    def test_01_canonical_tree_zero_ulp_torch_vs_python(self) -> None:
        gen = torch.Generator(device="cpu").manual_seed(223101)
        x = torch.randn(1536, generator=gen, dtype=torch.float32)
        t_sum = float(canonical_tree_sum_f32_torch(x, dim=0).item())
        p_sum = canonical_tree_sum_f32(x.tolist())
        self.assertEqual(f32_bits(t_sum), f32_bits(p_sum))

    def test_02_siliquant_mxfp8_tied_model_and_dequant_receipt(self) -> None:
        torch.manual_seed(182701)
        cfg = _make_tiny_qwen_cfg()
        dense = Qwen2ForCausalLM(cfg).eval()
        sq_cfg, packed_sd = _pack_synthetic_qwen(dense, cfg)

        # Verify tied lm_head omitted from packed state_dict & dtype immunity on MXFP8
        self.assertNotIn("lm_head.weight", packed_sd)
        sq_model = SiliquantForCausalLM(sq_cfg).eval()
        sd_load = dict(packed_sd)
        sd_load["lm_head.weight"] = sd_load["model.embed_tokens.weight"]
        sq_model.load_state_dict(sd_load, strict=True, assign=True)
        sq_model.tie_weights()
        self.assertEqual(int(sq_model.lm_head.weight.data_ptr()), int(sq_model.model.embed_tokens.weight.data_ptr()))
        syn = sq_model.verify_all_syndromes()
        self.assertEqual(syn["total_syndrome_errors"], 0)
        self.assertEqual(syn["mxfp8_layers"], 14)

        mx_layer = sq_model.model.layers[0].self_attn.q_proj
        self.assertIsInstance(mx_layer, SiliquantMXFP8Linear)
        ref_mx = mx_layer.dequantize(dtype=torch.float32)
        for dt in (torch.bfloat16, torch.float16, torch.float32):
            probe = copy.deepcopy(mx_layer).to(dtype=dt)
            self.assertEqual(float((probe.dequantize(dtype=torch.float32) - ref_mx).abs().max().item()), 0.0)

        # MXFP8 zero-block & mixed-block -0.0 canonical UE8M0/FP8 byte check (py <-> torch)
        for zval in (0.0, -0.0):
            mx_zero_bufs, mx_zero_dq, _ = quantize_pack_mxfp8_torch(torch.full((1, 32), zval, dtype=torch.float32))
            self.assertEqual(int(mx_zero_bufs["mxfp8_ue8m0"][0, 0].item()), 127)
            self.assertEqual(int(mx_zero_bufs["mxfp8_e4m3fn"][0, 0].item()), 0)
            self.assertEqual(float(mx_zero_dq.abs().max().item()), 0.0)
        mix_vals = [1.5, -0.0] + [0.25] * 30
        ue_py, qb_py, _ = quantize_dequant_mxfp8_block32_py(mix_vals)
        mix_bufs, _, _ = quantize_pack_mxfp8_torch(torch.tensor([mix_vals], dtype=torch.float32))
        self.assertEqual(int(mix_bufs["mxfp8_ue8m0"][0, 0].item()), ue_py)
        self.assertEqual(int(mix_bufs["mxfp8_e4m3fn"][0, 1].item()), qb_py[1])
        self.assertEqual(qb_py[1], 0)

        with self.assertRaises(ValueError):
            SiliquantConfig(
                siliquant_layer_map={"model.layers.0.self_attn.q_proj": {"k_bits": 4}},
            )
        with self.assertRaises(ValueError):
            SiliquantConfig(
                siliquant_layer_map={"model.layers.0.self_attn.q_proj": {"in_features": 32, "out_features": 32, "k_bits": 7}},
            )
        with self.assertRaises(ValueError):
            SiliquantConfig(
                siliquant_layer_map={"model.layers.0.self_attn.q_proj": {"in_features": 32, "out_features": 32, "k_bits": 4}},
                siliquant_mxfp8_layer_map={"model.layers.0.self_attn.q_proj": {"in_features": 32, "out_features": 32, "group_size": 32}},
            )

        # A_16 L2-ball quantizer must preserve reconstructed magnitude on high-kurtosis / outlier-shrink groups
        w_out = torch.full((1, 128), 10.0, dtype=torch.float32)
        w_out[0, :16] = 6.45
        y_o, sc_o, wq_o, syn_o = quantize_a16_matrix(w_out, group_size=128, rotation="axis")
        self.assertEqual(syn_o, 0)
        self.assertLessEqual(int((y_o.to(torch.int32) ** 2).sum().item()), 5213)
        self.assertGreater(float(sc_o.float().item()), 0.0)
        self.assertLess(float((wq_o - w_out).abs().max().item()), 1.5)

        with tempfile.TemporaryDirectory() as td:
            m_dir = Path(td)
            cfg_dict = sq_cfg.to_dict()
            cfg_dict["tie_word_embeddings"] = True
            write_json_strict(m_dir / "config.json", cfg_dict)
            save_file(packed_sd, str(m_dir / "model.safetensors"), metadata={"format": "pt"})
            receipt = {
                "schema": "siliquant.verification_receipt.v1",
                "file_sha256": {
                    "config.json": sha256_file(m_dir / "config.json"),
                    "model.safetensors": sha256_file(m_dir / "model.safetensors"),
                },
            }
            write_json_strict(m_dir / "siliquant_verification_receipt.json", receipt)
            res = verify_receipt_and_syndromes(m_dir)
            self.assertEqual(res["status"], "PASS")
            self.assertEqual(res["total_syndrome_errors"], 0)
            ins = inspect_model(m_dir)
            self.assertEqual(ins["mxfp8_layers"], 14)
            unp = unpack_to_safetensors(m_dir, m_dir / "unpacked.safetensors", dtype_name="bfloat16")
            self.assertEqual(unp["total_syndrome_errors"], 0)

    def test_03_gauges_and_prefix_hoist_parity(self) -> None:
        torch.manual_seed(182702)
        cfg = _make_tiny_qwen_cfg()
        dense = Qwen2ForCausalLM(cfg).to(torch.float64).eval()
        ids = torch.randint(0, 64, (2, 10), dtype=torch.long)
        mask = torch.ones_like(ids)
        with torch.no_grad():
            ref_logits = dense(input_ids=ids, attention_mask=mask, use_cache=False).logits.float()

        moments = collect_wt2_activation_moments(dense, ids, torch.device("cpu"), batch_size=2)
        sd_g, _ = apply_reverse_functor_gauges(
            dense.state_dict(),
            moments,
            norm_bf16_round=False,
            n_layers=int(cfg.num_hidden_layers),
            hidden_size=int(cfg.hidden_size),
            n_q_heads=int(cfg.num_attention_heads),
            n_kv_heads=int(cfg.num_key_value_heads),
            head_dim=int(cfg.hidden_size) // int(cfg.num_attention_heads),
        )
        gauged = Qwen2ForCausalLM(cfg).to(torch.float64).eval()
        gauged.load_state_dict(sd_g, strict=True)
        with torch.no_grad():
            g_logits = gauged(input_ids=ids, attention_mask=mask, use_cache=False).logits.float()
        self.assertLess(float((ref_logits - g_logits).abs().max().item()), 1e-5)

        # Even when starting from BF16 state dict, norm_bf16_round=False must preserve float64 exact parity
        dense_bf_in = Qwen2ForCausalLM(cfg).to(torch.bfloat16).eval()
        bf_sd_src = {k: v.clone() for k, v in dense_bf_in.state_dict().items()}
        moments_bf = collect_wt2_activation_moments(dense_bf_in, ids, torch.device("cpu"), batch_size=2)
        with torch.no_grad():
            ref_bf_logits = dense_bf_in.to(torch.float64)(input_ids=ids, attention_mask=mask, use_cache=False).logits.float()
        sd_g_exact_from_bf, _ = apply_reverse_functor_gauges(
            bf_sd_src,
            moments_bf,
            norm_bf16_round=False,
            n_layers=int(cfg.num_hidden_layers),
            hidden_size=int(cfg.hidden_size),
            n_q_heads=int(cfg.num_attention_heads),
            n_kv_heads=int(cfg.num_key_value_heads),
            head_dim=int(cfg.hidden_size) // int(cfg.num_attention_heads),
        )
        self.assertEqual(sd_g_exact_from_bf["model.layers.0.input_layernorm.weight"].dtype, torch.float64)
        gauged_bf_exact = Qwen2ForCausalLM(cfg).to(torch.float64).eval()
        gauged_bf_exact.load_state_dict(sd_g_exact_from_bf, strict=True)
        with torch.no_grad():
            g_logits_bf_exact = gauged_bf_exact(input_ids=ids, attention_mask=mask, use_cache=False).logits.float()
        self.assertLess(float((ref_bf_logits - g_logits_bf_exact).abs().max().item()), 1e-5)

        sd_g_bf, _ = apply_reverse_functor_gauges(
            dense.state_dict(),
            moments,
            norm_bf16_round=True,
            n_layers=int(cfg.num_hidden_layers),
            hidden_size=int(cfg.hidden_size),
            n_q_heads=int(cfg.num_attention_heads),
            n_kv_heads=int(cfg.num_key_value_heads),
            head_dim=int(cfg.hidden_size) // int(cfg.num_attention_heads),
        )
        gauged_bf = Qwen2ForCausalLM(cfg).to(torch.float64).eval()
        gauged_bf.load_state_dict(sd_g_bf, strict=True)
        with torch.no_grad():
            g_logits_bf = gauged_bf(input_ids=ids, attention_mask=mask, use_cache=False).logits.float()
        self.assertLess(float((ref_logits - g_logits_bf).abs().max().item()), 5e-2)

        # Exact prefix hoist parity on L0..1
        dense_bf = Qwen2ForCausalLM(cfg).to(torch.bfloat16).eval()
        with torch.no_grad():
            hs_full = dense_bf.model(input_ids=ids, attention_mask=mask, use_cache=False).last_hidden_state
            pcache = prepare_qwen2_prefix_cache(dense_bf, ids, mask, n_prefix_layers=2)
            hs_hoist = forward_qwen2_suffix(dense_bf, pcache, pair_batched=False)
            self.assertEqual(float((hs_full - hs_hoist).abs().max().item()), 0.0)

    def test_04_ft_piwl_valves_qmc_looroll_qr_specdec_sililoop(self) -> None:
        torch.manual_seed(182703)
        cfg = _make_tiny_qwen_cfg()
        dense = Qwen2ForCausalLM(cfg).eval()
        sq_cfg, packed_sd = _pack_synthetic_qwen(dense, cfg)
        sq_model = SiliquantForCausalLM(sq_cfg).to(torch.bfloat16).eval()
        sd_load = dict(packed_sd)
        sd_load["lm_head.weight"] = sd_load["model.embed_tokens.weight"]
        sq_model.load_state_dict(sd_load, strict=True, assign=True)
        sq_model.tie_weights()

        tools = build_a16_torch_tools(torch.device("cpu"))
        mod_name = "model.layers.1.self_attn.q_proj"
        mod = sq_model.get_submodule(mod_name)
        piwl = FTPiwlState({mod_name: mod}, [mod_name], tools, torch.device("cpu"))
        valves = ValveState(sq_model, [1, 2], torch.device("cpu"))
        self.assertGreater(valves.total_params(), 0)

        w_before = mod.dequantize(torch.float32).clone()
        a0 = {mod_name: torch.randn((4, 32), dtype=torch.float32) * 0.25}
        b0 = {mod_name: torch.randn((32, 4), dtype=torch.float32) * 0.25}
        ea, eb = generate_plastic_phid_lora_es_noise([mod_name], [0], {mod_name: (32, 32)}, iter_seed=77, n_pairs=2, rank=4, device=torch.device("cpu"))
        ev = generate_valve_phid_noise(valves, iter_seed=77, n_pairs=2, device=torch.device("cpu"))
        crec = piwl.commit([mod_name], a0, b0, {mod_name: ea[mod_name][0] * 0.25}, {mod_name: eb[mod_name][0] * 0.25})
        vrec = valves.commit({vn: ev[vn][0] * 0.01 for vn in valves.names})
        self.assertEqual(crec["committed_syndrome_errors"], 0)
        self.assertGreater(crec["step_int_flip_frac"], 0.0)
        self.assertGreaterEqual(vrec["valve_move_fro"], 0.0)
        sq_model.clear_dequant_cache()
        self.assertEqual(sq_model.verify_all_syndromes()["total_syndrome_errors"], 0)
        w_committed = mod.dequantize(torch.float32).clone()
        self.assertGreater(float((w_committed - w_before).abs().max().item()), 0.0)
        piwl.restore()
        valves.restore()
        sq_model.clear_dequant_cache()
        self.assertEqual(float((mod.dequantize(torch.float32) - w_before).abs().max().item()), 0.0)

        # QR nullspace & LOO-ROLL torch checks
        x_keep = torch.randn((4, 16), dtype=torch.float32)
        dw = torch.randn((8, 16), dtype=torch.float32)
        dw_proj = project_nullspace_qr_torch(dw, x_keep)
        self.assertLess(float((x_keep @ dw_proj.T).abs().max().item()), 1e-5)

        eps = torch.tensor([[1.0, 0.0], [-1.0, 0.0], [0.0, 1.0], [0.0, -1.0]])
        rew = torch.tensor([1.0, -1.0, 2.0, -2.0])
        g = loo_roll_estimator_torch(rew, eps, sigma=1.0)
        self.assertGreater(float(g[1].item()), float(g[0].item()))

        # Eager speculative decode parity check
        prompt = torch.tensor([[1, 2, 3]], dtype=torch.long)
        spec_out = run_fail_fast_speculative_eager(dense, sq_model, prompt, n_new=8, draft_k=4, fail_fast_margin=1.5)
        self.assertTrue(spec_out["exact_match"])

        # Experimental SiliLoop K=1 bypass and K=2 zero-init exact equivalence
        gate_cls, core_cls = build_sililoop_torch_modules()
        gate = gate_cls(hidden_size=32, gate_rank=8)
        self.assertEqual(gate.spectral_contraction_bound(), 0.0)

        id_layers = torch.nn.ModuleList([torch.nn.Linear(32, 32) for _ in range(2)])
        h_in = torch.randn((1, 4, 32), dtype=torch.float32)
        core_k1 = core_cls(id_layers, SiliLoopConfig(enabled=True, core_start=1, core_end=3, num_passes=1, gate_rank=8, hidden_size=32, n_total_layers=4))
        core_k2 = core_cls(id_layers, SiliLoopConfig(enabled=True, core_start=1, core_end=3, num_passes=2, gate_rank=8, hidden_size=32, n_total_layers=4))
        expected_budget = sililoop_param_budget(
            hidden_size=32,
            core_start=1,
            core_end=3,
            gate_rank=8,
            n_gates=4,
            num_passes=2,
            n_total_layers=4,
        )
        ctrl_params = list(core_k2.gates.parameters()) + [core_k2.message_query]
        actual_ctrl_params = sum(p.numel() for p in ctrl_params)
        actual_ctrl_bytes = sum(p.numel() * p.element_size() for p in ctrl_params)
        self.assertEqual(actual_ctrl_params, expected_budget["controller_params"])
        self.assertEqual(actual_ctrl_bytes, expected_budget["controller_bf16_bytes"])
        self.assertTrue(all(p.dtype == torch.bfloat16 for p in ctrl_params))
        with self.assertRaises(SiliQwenError):
            CudaGraphCausalRunner(sq_model, max_cache_len=16, q_lens=(2,), device=torch.device("cpu"), warmup_seq_len=0)
        with torch.no_grad():
            y1, m1 = core_k1(h_in)
            y2, m2 = core_k2(h_in)
            y_gate_bf = gate(h_in.to(torch.bfloat16), h_in.to(torch.bfloat16))
        self.assertTrue(m1["bypassed"])
        self.assertEqual(m2["frame_count"], 2)
        self.assertEqual(float((y1 - y2).abs().max().item()), 0.0)
        self.assertEqual(y_gate_bf.dtype, torch.bfloat16)
        self.assertEqual(float((y_gate_bf - h_in.to(torch.bfloat16)).abs().max().item()), 0.0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
