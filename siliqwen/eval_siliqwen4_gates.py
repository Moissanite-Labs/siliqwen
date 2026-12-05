#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Fail-closed evaluation, kill-gate verifier, and public HF release staging manifest for SiliQwen-4.

Pure-stdlib at import time (zero top-level torch/numpy/transformers imports).
Locks B2 Pro (2.125 bpw, 184/256 hot GPU + 72 pinned RAM, 6.8623 GiB GPU) as primary flagship SKU
while supporting B1 Pure (1.5625 bpw) and B2-Max (4.125 bpw) cleanly.
"""
from __future__ import annotations

import argparse
import hashlib
import math
import os
from pathlib import Path
import re
import sys
import tempfile
from typing import Any, Mapping, Sequence

if __name__ == "__main__" and not __package__:
    _repo_root = str(Path(__file__).resolve().parent.parent)
    if _repo_root not in sys.path:
        sys.path.insert(0, _repo_root)
    __package__ = "siliqwen"

from .siliqwen4_codecs import (
    CODEC_NAME_TO_ID,
    ENERGY_DISCLAIMER,
    ENERGY_POWER_STATUS_UNCONTROLLED,
    GIB,
    PLE_LAYOUT_SHARDED,
    PRIMARY_FLAGSHIP_SKU,
    QWEN4_35B_A3B_SPEC,
    SKU_NAME_TO_ID,
    SiliQwen4Error,
    atomic_write_bytes_safe,
    canonical_json_bytes,
    compute_qwen4_8gb_budget,
    load_json_strict_file,
    require,
    require_finite_real,
    sanitize_zero_float,
    strict_json_eq,
    verify_slqw4_archive,
    write_json_strict_file,
)
from .siliqwen4_quant_packer import (
    PLEOptConfig,
    apply_qwen4_posttrain_kn_torch,
    pack_state_dict_to_slqw4,
)
from .siliqwen4_runtime import (
    QSAIndexerConfig,
    Qwen4ArchConfig,
    SiliQwen4Runtime,
    build_qwen4_text_model,
    init_qwen4_model_deterministic,
)

# Exact per-SKU held-out quality thresholds vs BF16 teacher
SKU_QUALITY_THRESHOLDS: dict[str, dict[str, float]] = {
    "B1": {"max_delta_nll": 0.080, "max_kl_div": 0.120},
    "B2": {"max_delta_nll": 0.040, "max_kl_div": 0.060},
    "B2-Max": {"max_delta_nll": 0.015, "max_kl_div": 0.020},
}

_SLASH = chr(47)
_HOST_PATH_RE = re.compile(
    "(?:" + _SLASH + "ho" + "me" + _SLASH + "|" + _SLASH + "Us" + "ers" + _SLASH + ")[A-Za-z0-9._-]+"
)
_STAGING_INTERNAL_ID_RE = re.compile(
    r"(?:(?i:\btr" + r"ack[-_ ]s\d+[a-z0-9_-]*\b)"
    r"|\bEX" + r"P-Q\d+[A-Za-z0-9_-]*\b"
    r"|\bK" + r"G-[A-Z0-9][A-Z0-9_-]*\b"
    r"|\bSO" + r"P-\d+[A-Za-z0-9-]*\b"
    r"|\bC" + r"S-\d+[A-Za-z0-9-]*\b"
    r"|\bAU" + r"DIT-(?:S\d+|\d+)[A-Za-z0-9._-]*\b"
    r"|Pro" + "jects/exped" + "ition"
    r"|\bswa" + r"rm_wait\b)"
)

RELEASE_RECEIPT_SCHEMA = "hf_release_receipt.v1"


def evaluate_kill_gates_from_metrics(
    *,
    sku: str,
    metrics: Mapping[str, Any],
    ple_codec_name: str = "e8_ple_offline",
    ple_mxfp8_proj: bool = True,
    sililoop_layers: int = 0,
    max_vram_gib: float = 7.82,
) -> dict[str, Any]:
    """Deterministically derive every fail-closed kill gate from raw measured metrics."""
    require(sku in SKU_QUALITY_THRESHOLDS, "GATE_BAD_SKU", f"unknown sku {sku!r}")
    thresh = SKU_QUALITY_THRESHOLDS[sku]
    budget = compute_qwen4_8gb_budget(
        sku,
        sililoop_layers=sililoop_layers,
        ple_codec_id=CODEC_NAME_TO_ID[ple_codec_name],
        ple_mxfp8_proj=ple_mxfp8_proj,
    )

    delta_nll = require_finite_real(metrics["delta_nll"], "GATE_DELTA_NLL", "delta_nll")
    kl_div = require_finite_real(metrics["kl_div"], "GATE_KL_DIV", "kl_div")
    kn_delta_f0 = require_finite_real(metrics["kn_delta_f0"], "GATE_KN_DF0", "kn_delta_f0")
    max_rt_err = require_finite_real(metrics["max_lattice_rt_err"], "GATE_RT_ERR", "max_lattice_rt_err")
    gpu_payload_bytes = metrics["gpu_payload_bytes"]
    require(type(gpu_payload_bytes) is int and gpu_payload_bytes > 0, "GATE_GPU_BYTES", "gpu_payload_bytes must be int > 0")
    quant_calls = metrics["quant_calls"]
    expected_quant_calls = metrics["expected_quant_calls"]
    require(type(quant_calls) is int and type(expected_quant_calls) is int, "GATE_QCALLS", "quant_calls must be int")
    kirchhoff_violations = metrics["kirchhoff_violations"]
    require(type(kirchhoff_violations) is int, "GATE_KIRCHHOFF", "kirchhoff_violations must be int")
    det_3x_exact = metrics["detreduce_3x_exact"]
    require(type(det_3x_exact) is bool, "GATE_DET_BOOL", "detreduce_3x_exact must be bool")
    preload_verified = metrics["preload_verified"]
    require(type(preload_verified) is bool, "GATE_PRELOAD_BOOL", "preload_verified must be bool")

    kn_tol = float(metrics.get("kn_delta_f0_tol", 1e-5))
    max_vram_bytes = int(max_vram_gib * GIB)
    gates = {
        "preload_archive_verified": preload_verified is True,
        "quant_calls_match_expected": (quant_calls == expected_quant_calls) and (quant_calls > 0),
        "lattice_roundtrip_zero_err": max_rt_err == 0.0,
        "posttrain_kn_zero_drift": abs(kn_delta_f0) <= kn_tol,
        "heldout_delta_nll_pass": delta_nll <= thresh["max_delta_nll"],
        "heldout_kl_div_pass": kl_div <= thresh["max_kl_div"],
        "gpu_payload_under_7p5gib": gpu_payload_bytes <= int(7.5 * GIB),
        "full_35b_8gib_64k_budget_pass": (
            bool(budget["fits_7p5gib_weights"])
            and bool(budget["fits_8gib_64k"])
            and (int(budget["vram_total_64k_bytes"]) <= max_vram_bytes)
        ),
        "full_35b_31gib_ram_budget_pass": bool(budget["fits_31gib_ram_with_8gib_os"]),
        "detreduce_fix_a_3x_0ulp": det_3x_exact is True,
        "hyst2_kirchhoff_zero_violations": kirchhoff_violations == 0,
    }
    return {
        "sku": sku,
        "is_primary_flagship": sku == PRIMARY_FLAGSHIP_SKU,
        "thresholds": thresh,
        "gates": gates,
        "overall_pass": all(gates.values()),
        "full_35b_budget": budget,
    }


def build_expected_staging_receipt(
    *,
    sku: str,
    verification_scope: str,
    archive_filename: str,
    archive_sha256: str,
    archive_bytes: int,
    iris_step_fmix32: str,
    iris_full_fmix32: str,
    metrics: Mapping[str, Any],
    ple_codec_name: str = "e8_ple_offline",
    ple_mxfp8_proj: bool = True,
    sililoop_layers: int = 0,
) -> dict[str, Any]:
    """Build closed-keyset public HF release receipt (zero internal IDs, zero host paths)."""
    require(
        verification_scope in ("mock_cpu_preflight", "live_brev_sm120_and_rtx3080"),
        "BAD_VERIF_SCOPE",
        f"unsupported verification_scope={verification_scope!r}",
    )
    eval_res = evaluate_kill_gates_from_metrics(
        sku=sku,
        metrics=metrics,
        ple_codec_name=ple_codec_name,
        ple_mxfp8_proj=ple_mxfp8_proj,
        sililoop_layers=sililoop_layers,
    )
    payload_obj: dict[str, Any] = {
        "schema": RELEASE_RECEIPT_SCHEMA,
        "target_hf_repo": QWEN4_35B_A3B_SPEC["target_hf_repo"],
        "upstream_repo": QWEN4_35B_A3B_SPEC["upstream_repo"],
        "upstream_sha": QWEN4_35B_A3B_SPEC["upstream_sha"],
        "license": QWEN4_35B_A3B_SPEC["upstream_license"],
        "notice_upstream_license": "NOTICE_UPSTREAM_LICENSE.txt",
        "sku": sku,
        "is_primary_flagship": sku == PRIMARY_FLAGSHIP_SKU,
        "verification_scope": verification_scope,
        "archive_filename": archive_filename,
        "archive_sha256": archive_sha256,
        "archive_bytes": int(archive_bytes),
        "iris_step_fmix32": iris_step_fmix32,
        "iris_full_fmix32": iris_full_fmix32,
        "metrics": {
            "delta_nll": round(sanitize_zero_float(float(metrics["delta_nll"])), 6),
            "kl_div": round(sanitize_zero_float(float(metrics["kl_div"])), 6),
            "kn_delta_f0": float(f"{float(metrics['kn_delta_f0']):.3e}"),
            "kn_delta_f0_tol": float(metrics.get("kn_delta_f0_tol", 1e-5)),
            "max_lattice_rt_err": sanitize_zero_float(float(metrics["max_lattice_rt_err"])),
            "gpu_payload_bytes": int(metrics["gpu_payload_bytes"]),
            "quant_calls": int(metrics["quant_calls"]),
            "expected_quant_calls": int(metrics["expected_quant_calls"]),
            "kirchhoff_violations": int(metrics["kirchhoff_violations"]),
            "detreduce_3x_exact": bool(metrics["detreduce_3x_exact"]),
            "preload_verified": bool(metrics["preload_verified"]),
        },
        "thresholds": eval_res["thresholds"],
        "full_35b_budget": eval_res["full_35b_budget"],
        "energy_power_status": ENERGY_POWER_STATUS_UNCONTROLLED,
        "energy_disclaimer": ENERGY_DISCLAIMER,
        "gates": eval_res["gates"],
        "overall_pass": eval_res["overall_pass"],
        "status": "PROMOTE" if eval_res["overall_pass"] else "KILL_FALSIFIED",
    }
    raw_canon = canonical_json_bytes(payload_obj)
    # Fail-closed hygiene check: zero host user paths and zero internal IDs in public release receipt!
    raw_txt = raw_canon.decode("utf-8")
    require(_HOST_PATH_RE.search(raw_txt) is None, "STAGING_HOST_PATH_LEAK", "host user path found in staging receipt")
    require(_STAGING_INTERNAL_ID_RE.search(raw_txt) is None, "STAGING_INTERNAL_ID_LEAK", "internal ID found in staging receipt")
    return {
        "payload_sha256": hashlib.sha256(raw_canon).hexdigest(),
        "receipt": payload_obj,
    }


def verify_staging_receipt_file(receipt_path: Path, archive_path: Path) -> dict[str, Any]:
    """Re-derive staging receipt from disk, verify strict_json_eq, payload_sha256, & on-disk archive."""
    disk = load_json_strict_file(receipt_path, label="hf_release_receipt")
    require(isinstance(disk, dict) and set(disk.keys()) == {"payload_sha256", "receipt"}, "RECEIPT_KEYS", "bad outer keys")
    rcpt = disk["receipt"]
    require(isinstance(rcpt, dict) and rcpt.get("schema") == RELEASE_RECEIPT_SCHEMA, "RECEIPT_SCHEMA", str(rcpt.get("schema")))
    vinfo = verify_slqw4_archive(archive_path)
    require(rcpt.get("archive_sha256") == vinfo["archive_sha256"], "RECEIPT_ARCH_SHA", "archive SHA mismatch")
    require(rcpt.get("archive_bytes") == vinfo["archive_bytes"], "RECEIPT_ARCH_BYTES", "archive bytes mismatch")
    require(rcpt.get("iris_step_fmix32") == vinfo["iris_step_fmix32"], "RECEIPT_IRIS_STEP", "iris_step mismatch")
    require(rcpt.get("iris_full_fmix32") == vinfo["iris_full_fmix32"], "RECEIPT_IRIS_FULL", "iris_full mismatch")

    rederived = build_expected_staging_receipt(
        sku=rcpt["sku"],
        verification_scope=rcpt["verification_scope"],
        archive_filename=rcpt["archive_filename"],
        archive_sha256=vinfo["archive_sha256"],
        archive_bytes=vinfo["archive_bytes"],
        iris_step_fmix32=vinfo["iris_step_fmix32"],
        iris_full_fmix32=vinfo["iris_full_fmix32"],
        metrics=rcpt["metrics"],
        ple_codec_name=rcpt["full_35b_budget"]["ple_codec"],
    )
    require(strict_json_eq(rederived, disk), "RECEIPT_REDERIVE_MISMATCH", "re-derived receipt != disk receipt")
    return {"verified": True, "payload_sha256": disk["payload_sha256"], "status": rcpt["status"], "overall_pass": rcpt["overall_pass"]}


def run_gates_cpu_selftest() -> dict[str, Any]:
    """Pure-stdlib CPU selftest of kill gates, strict receipt re-derivation, and R5 negative controls."""
    base_metrics = {
        "delta_nll": 0.018,
        "kl_div": 0.025,
        "kn_delta_f0": 1e-13,
        "kn_delta_f0_tol": 1e-12,
        "max_lattice_rt_err": 0.0,
        "gpu_payload_bytes": 7_368_336_012,
        "quant_calls": 100,
        "expected_quant_calls": 100,
        "kirchhoff_violations": 0,
        "detreduce_3x_exact": True,
        "preload_verified": True,
    }
    pass_b2 = evaluate_kill_gates_from_metrics(sku="B2", metrics=base_metrics)
    require(pass_b2["overall_pass"] is True and pass_b2["is_primary_flagship"] is True, "B2_GATE_FAIL", str(pass_b2))

    # R5 fail-closed negative controls: tripping any single threshold MUST flip overall_pass to False!
    r5_tripped: dict[str, bool] = {}
    for name, patch in (
        ("r5_b2_nll_exceed", {"delta_nll": 0.041}),
        ("r5_b2_kl_exceed", {"kl_div": 0.061}),
        ("r5_kn_drift_exceed", {"kn_delta_f0": 1e-4}),
        ("r5_rt_err_nonzero", {"max_lattice_rt_err": 1e-6}),
        ("r5_vram_over_7p5g", {"gpu_payload_bytes": 8 * GIB}),
        ("r5_kirchhoff_violation", {"kirchhoff_violations": 1}),
        ("r5_detreduce_failed", {"detreduce_3x_exact": False}),
        ("r5_quant_calls_short", {"quant_calls": 99}),
    ):
        m_bad = dict(base_metrics)
        m_bad.update(patch)
        res = evaluate_kill_gates_from_metrics(sku="B2", metrics=m_bad)
        require(res["overall_pass"] is False, "R5_GATE_DID_NOT_FAIL", f"{name} did not trip kill gate")
        r5_tripped[name] = True

    # R5 staging leak guard: host path inside filename must raise fail-closed error
    leak_caught = False
    try:
        build_expected_staging_receipt(
            sku="B2",
            verification_scope="mock_cpu_preflight",
            archive_filename="/ho" + "me/user/leak.slqw",
            archive_sha256="0" * 64,
            archive_bytes=1024,
            iris_step_fmix32="0x00000001",
            iris_full_fmix32="0x00000002",
            metrics=base_metrics,
        )
    except SiliQwen4Error as exc:
        leak_caught = exc.code == "STAGING_HOST_PATH_LEAK"
    require(leak_caught, "R5_LEAK_NOT_CAUGHT", "host path leak in staging receipt was not caught")

    return {
        "mode": "eval_gates_cpu_selftest",
        "primary_flagship_sku": PRIMARY_FLAGSHIP_SKU,
        "b2_overall_pass": pass_b2["overall_pass"],
        "r5_gate_controls_tripped": r5_tripped,
        "r5_staging_leak_caught": leak_caught,
        "overall_pass": True,
    }


def run_mock_torch_gate_eval() -> dict[str, Any]:
    """Full $0 CPU mock PyTorch BF16 teacher vs .slqw v4 (B2 primary, B1, B2-Max) gate suite."""
    import torch
    import torch.nn.functional as F

    cfg = Qwen4ArchConfig()
    model_f64 = build_qwen4_text_model(cfg, dtype=torch.float64)
    init_qwen4_model_deterministic(model_f64, seed=20261204)
    model_f64.eval()

    prompt_eval = torch.tensor([[1, 19, 31, 59, 73, 107, 131, 157]], dtype=torch.int64)
    with torch.no_grad():
        l0, _ = model_f64(prompt_eval, nvfp4_kv=False)
    sd_f64 = {k: v.clone() for k, v in model_f64.state_dict().items()}
    kn_info = apply_qwen4_posttrain_kn_torch(sd_f64, cfg, ple_gl_whiten=True)
    model_f64.load_state_dict(sd_f64, strict=True)
    with torch.no_grad():
        l1, _ = model_f64(prompt_eval, nvfp4_kv=False)
    kn_delta_f0 = float((l0 - l1).abs().amax().item())

    model_f32 = build_qwen4_text_model(cfg, dtype=torch.float32)
    sd_f32 = {k: (v.to(torch.float32) if v.is_floating_point() else v.clone()) for k, v in sd_f64.items()}
    model_f32.load_state_dict(sd_f32, strict=True)
    model_f32.eval()

    with torch.no_grad():
        t_logits, _ = model_f32(prompt_eval, nvfp4_kv=True, deterministic_fix_a=True)
    targets = prompt_eval[:, 1:] % cfg.vocab_size
    t_nll = float(F.cross_entropy(t_logits[:, :-1, :].reshape(-1, cfg.vocab_size), targets.reshape(-1)).item())

    results: dict[str, Any] = {}
    with tempfile.TemporaryDirectory(prefix="slqw4_gates_") as tmpd:
        td = Path(tmpd)
        for sku in ("B2", "B1", "B2-Max"):
            s_dir = td / sku.lower().replace("-", "_")
            pack_out = pack_state_dict_to_slqw4(
                sd_f32,
                cfg,
                s_dir,
                sku=sku,
                kn_info=kn_info,
                ple_opt=PLEOptConfig(layout=PLE_LAYOUT_SHARDED, codec_name="e8_ple_offline", gl_whiten=True, mxfp8_ple_proj=True),
                tokens_processed=int(prompt_eval.numel()),
            )
            arch_p = Path(pack_out["archive_path"])
            verd_p = Path(pack_out["verdict_path"])
            rt = SiliQwen4Runtime.from_archive(
                arch_p,
                verdict_path=verd_p,
                device="cpu",
                deterministic_fix_a=True,
                enable_sililoop=False,
                qsa_indexer_cfg=QSAIndexerConfig(key_mode="fp8", deterministic_topk_fix_a=True),
            )
            rt.reset_state()
            q_logits, _ = rt.forward_logits(prompt_eval, use_cache=False, nvfp4_kv=True)
            q_nll = float(F.cross_entropy(q_logits[:, :-1, :].reshape(-1, cfg.vocab_size), targets.reshape(-1)).item())
            t_p = F.softmax(t_logits[:, :-1, :].to(torch.float64), dim=-1)
            t_lp = F.log_softmax(t_logits[:, :-1, :].to(torch.float64), dim=-1)
            q_lp = F.log_softmax(q_logits[:, :-1, :].to(torch.float64), dim=-1)
            kl_div = float((t_p * (t_lp - q_lp)).sum(dim=-1).mean().item())

            # 3x repeated greedy decode 0-ULP determinism check
            runs = [rt.generate_greedy([1, 19, 31, 59], max_new_tokens=3, nvfp4_kv=True) for _ in range(3)]
            det_3x = all(
                r["generated_ids"] == runs[0]["generated_ids"]
                and r["step_logits_sha256"] == runs[0]["step_logits_sha256"]
                for r in runs[1:]
            )
            k_viol = runs[0]["moe_cache_stats"]["kirchhoff_violations"]

            metrics = {
                "delta_nll": q_nll - t_nll,
                "kl_div": kl_div,
                "kn_delta_f0": kn_delta_f0,
                "kn_delta_f0_tol": 1e-12,
                "max_lattice_rt_err": pack_out["verdict"]["max_lattice_rt_err"],
                "gpu_payload_bytes": pack_out["verify"]["gpu_payload_bytes"],
                "quant_calls": pack_out["verdict"]["quant_calls"],
                "expected_quant_calls": pack_out["verdict"]["expected_quant_calls"],
                "kirchhoff_violations": k_viol,
                "detreduce_3x_exact": det_3x,
                "preload_verified": bool(pack_out["verify"]["verified"]),
            }
            staged = build_expected_staging_receipt(
                sku=sku,
                verification_scope="mock_cpu_preflight",
                archive_filename=arch_p.name,
                archive_sha256=pack_out["archive_sha256"],
                archive_bytes=pack_out["archive_bytes"],
                iris_step_fmix32=pack_out["verify"]["iris_step_fmix32"],
                iris_full_fmix32=pack_out["verify"]["iris_full_fmix32"],
                metrics=metrics,
            )
            rcpt_p = s_dir / "hf_release_receipt.json"
            write_json_strict_file(rcpt_p, staged)
            v_rcpt = verify_staging_receipt_file(rcpt_p, arch_p)
            require(v_rcpt["verified"] is True and v_rcpt["overall_pass"] is True, "MOCK_GATE_FAIL", f"{sku}: {staged['receipt']['gates']}")
            results[sku] = {
                "status": v_rcpt["status"],
                "overall_pass": v_rcpt["overall_pass"],
                "receipt_payload_sha256": v_rcpt["payload_sha256"],
                "delta_nll": staged["receipt"]["metrics"]["delta_nll"],
                "kl_div": staged["receipt"]["metrics"]["kl_div"],
                "detreduce_3x_exact": det_3x,
            }

    return {
        "mode": "eval_gates_mock_torch",
        "primary_flagship_sku": PRIMARY_FLAGSHIP_SKU,
        "kn_delta_f0": float(f"{kn_delta_f0:.3e}"),
        "skus": results,
        "overall_pass": all(v["overall_pass"] for v in results.values()),
    }


def _cli_main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="SiliQwen-4 Fail-Closed Gate Evaluator & HF Release Receipt Builder")
    parser.add_argument("--cpu-selftest", action="store_true", help="Pure-stdlib gate & R5 negative-control selftest")
    parser.add_argument("--mock-eval", action="store_true", help="Run $0 CPU mock PyTorch gate evaluation & staging receipt check")
    parser.add_argument("--verify-receipt", type=Path, default=None, help="Verify an existing hf_release_receipt.json against archive")
    parser.add_argument("--archive", type=Path, default=None, help="Archive path paired with --verify-receipt")
    args = parser.parse_args(argv)

    if args.cpu_selftest:
        res = run_gates_cpu_selftest()
        sys.stdout.write(canonical_json_bytes(res).decode("utf-8") + "\n")
        return 0
    if args.mock_eval:
        res = run_mock_torch_gate_eval()
        sys.stdout.write(canonical_json_bytes(res).decode("utf-8") + "\n")
        return 0
    if args.verify_receipt is not None:
        require(args.archive is not None, "MISSING_ARCHIVE", "--archive is required with --verify-receipt")
        res = verify_staging_receipt_file(args.verify_receipt, args.archive)
        sys.stdout.write(canonical_json_bytes(res).decode("utf-8") + "\n")
        return 0

    parser.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(_cli_main())
