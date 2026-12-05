#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Live Local RTX 3080 8 GiB VRAM + 100 Hz NVML Inference Benchmark for SiliQwen-4 B2 Pro.

Loads a verified .slqw v4 archive (+ optional K=1 LoRA sidecar) via SiliQwen4PackedEngine
strictly inside <= 7.8 GiB VRAM with CPU-mmap PLE/embed/cold-experts, runs real prompts,
measures 3x greedy determinism, peak VRAM, host RSS, prefill/decode tok/s, and live 100 Hz
NVML power/energy telemetry. Emits a clean self-contained JSON receipt (zero host paths).
"""
from __future__ import annotations

import argparse
import gc
import json
import os
from pathlib import Path
import sys
import time
from typing import Any, Sequence

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from siliqwen.siliqwen4_codecs import (  # noqa: E402
    ENERGY_DISCLAIMER,
    ENERGY_POWER_STATUS_UNCONTROLLED,
    GIB,
    MIB,
    require,
    verify_slqw4_archive,
    write_json_strict_file,
)
from siliqwen.siliqwen4_packed_engine import SiliQwen4PackedEngine  # noqa: E402
from siliqwen.siliqwen4_runtime import NvmlEnergyMonitorV4  # noqa: E402


BENCH_PROMPTS: list[tuple[str, str]] = [
    ("en_lattice", "Explain concisely why the D4 lattice is an optimal spherical 5-design in 4 dimensions."),
    ("python_code", "Write a concise Python function gcd(a, b) using Euclid's algorithm and show gcd(48, 18)."),
    ("math_step", "Solve step by step: A train travels 180 km in 2 hours and 15 minutes. What is its average speed in km/h?"),
    ("tool_call", 'You have a tool get_weather(city: str). Respond ONLY with <tool_call>{"name": "get_weather", "arguments": {"city": "Tokyo"}}</tool_call> for Tokyo.'),
]


def _format_qwen4_prompt(user_msg: str) -> str:
    return (
        "<|im_start|>user\n"
        f"{user_msg}<|im_end|>\n"
        "<|im_start|>assistant\n<think>\n</think>\n"
    )


def _read_proc_rss_gib() -> dict[str, float]:
    out = {"vm_rss_gib": 0.0, "vm_hwm_gib": 0.0}
    try:
        with open("/proc/self/status", "r", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("VmRSS:"):
                    out["vm_rss_gib"] = round(int(line.split()[1]) / (1024.0 * 1024.0), 4)
                elif line.startswith("VmHWM:"):
                    out["vm_hwm_gib"] = round(int(line.split()[1]) / (1024.0 * 1024.0), 4)
    except OSError:
        pass
    return out


def main(argv: Sequence[str] | None = None) -> int:
    import torch
    from tokenizers import Tokenizer

    ap = argparse.ArgumentParser(description="Local RTX 3080 8 GiB NVML Benchmark for SiliQwen-4 B2 Pro")
    ap.add_argument("--release-dir", type=Path, required=True)
    ap.add_argument("--archive-name", type=str, default="siliqwen4_b2.slqw")
    ap.add_argument("--verdict-name", type=str, default="STAGE1_VERDICT.json")
    ap.add_argument("--lora-name", type=str, default="lora_k1_recovery.safetensors")
    ap.add_argument("--out-json", type=Path, required=True)
    ap.add_argument("--max-new-tokens", type=int, default=32)
    ap.add_argument("--det-tokens", type=int, default=6)
    ap.add_argument("--max-vram-gib", type=float, default=7.80)
    ap.add_argument("--max-host-rss-gib", type=float, default=23.0)
    ap.add_argument("--vram-experts", type=int, default=None)
    ap.add_argument("--kv-cache-mode", type=str, choices=("packed_q5", "bf16"), default="packed_q5")
    args = ap.parse_args(argv)

    require(torch.cuda.is_available(), "NO_CUDA", "CUDA device required for RTX 3080 benchmark")
    dev = torch.device("cuda:0")
    torch.cuda.set_device(dev)
    _probe = torch.empty((1,), device=dev)
    del _probe
    torch.cuda.reset_peak_memory_stats(dev)

    gpu_name = torch.cuda.get_device_name(dev)
    free_b0, total_b0 = torch.cuda.mem_get_info(dev)

    archive_path = args.release_dir / args.archive_name
    verdict_path = args.release_dir / args.verdict_name
    lora_path = args.release_dir / args.lora_name
    tok_path = args.release_dir / "tokenizer.json"

    require(archive_path.is_file(), "MISSING_ARCHIVE", archive_path.name)
    require(tok_path.is_file(), "MISSING_TOKENIZER", tok_path.name)

    t_v0 = time.perf_counter()
    vinfo = verify_slqw4_archive(
        archive_path,
        verdict_path=(verdict_path if verdict_path.is_file() else None),
    )
    verify_s = round(time.perf_counter() - t_v0, 3)
    sys.stderr.write(f"[bench] verify_slqw4_archive PASS in {verify_s}s\n")
    sys.stderr.flush()

    tokenizer = Tokenizer.from_file(str(tok_path))

    t_l0 = time.perf_counter()
    eng = SiliQwen4PackedEngine(
        archive_path,
        lora_path=(lora_path if lora_path.is_file() else None),
        device="cuda:0",
        max_vram_gib=args.max_vram_gib,
        vram_experts_override=args.vram_experts,
        skip_preload_verify=True,
        kv_cache_mode=args.kv_cache_mode,
    )
    load_s = round(time.perf_counter() - t_l0, 3)
    eng_vram_experts_loaded = int(eng.vram_experts)  # post-clamp value actually loaded

    torch.cuda.synchronize(dev)
    free_b_load, total_b_load = torch.cuda.mem_get_info(dev)
    alloc_load_gib = round(torch.cuda.memory_allocated(dev) / float(GIB), 4)
    res_load_gib = round(torch.cuda.memory_reserved(dev) / float(GIB), 4)
    meminfo_used_load_gib = round((total_b_load - free_b_load) / float(GIB), 4)
    rss_load = _read_proc_rss_gib()
    sys.stderr.write(
        f"[bench] loaded in {load_s}s | alloc={alloc_load_gib}GiB res={res_load_gib}GiB "
        f"meminfo_used={meminfo_used_load_gib}GiB rss={rss_load['vm_rss_gib']}GiB\n"
    )
    sys.stderr.flush()

    # Run all benchmark prompts under one continuous 100 Hz NVML energy monitor + per-prompt timings
    prompt_results: list[dict[str, Any]] = []
    total_prefill_toks = 0
    total_prefill_s = 0.0
    total_decode_toks = 0
    total_decode_s = 0.0
    total_hot = 0
    total_cold = 0

    try:
        with NvmlEnergyMonitorV4(device_index=0, sample_hz=100.0, allow_cpu_fallback=False) as mon:
            for pid, ptxt in BENCH_PROMPTS:
                pids = tokenizer.encode(_format_qwen4_prompt(ptxt)).ids
                res = eng.generate_greedy(pids, max_new_tokens=args.max_new_tokens, measure_nvml=False)
                out_text = tokenizer.decode(res["new_tokens"])
                prompt_results.append({
                    "id": pid,
                    "prompt_len": res["prompt_len"],
                    "n_decoded": res["n_decoded"],
                    "prefill_s": res["prefill_s"],
                    "decode_s": res["decode_s"],
                    "prefill_tok_s": res["prefill_tok_s"],
                    "decode_tok_s": res["decode_tok_s"],
                    "hot_hit_rate": res["hot_hit_rate"],
                    "output_text": out_text,
                })
                total_prefill_toks += int(res["prompt_len"])
                total_prefill_s += float(res["prefill_s"])
                total_decode_toks += max(0, int(res["n_decoded"]) - 1)
                total_decode_s += float(res["decode_s"])
                total_hot += int(res["hot_expert_hits"])
                total_cold += int(res["cold_expert_fetches"])
                sys.stderr.write(
                    f"[bench] prompt={pid} n={res['n_decoded']} "
                    f"prefill={res['prefill_tok_s']}tok/s decode={res['decode_tok_s']}tok/s "
                    f"hot={res['hot_hit_rate']}\n"
                )
                sys.stderr.flush()

        total_gen_tokens = sum(int(r["n_decoded"]) for r in prompt_results)
        nvml_summary = mon.summary(tokens=max(1, total_gen_tokens))

        # 3x repeated greedy decode determinism check
        det_pids = tokenizer.encode(_format_qwen4_prompt("What is 2 + 2?")).ids
        det_runs = [eng.generate_greedy(det_pids, max_new_tokens=args.det_tokens, measure_nvml=False) for _ in range(3)]
        sys.stderr.write("[bench] 3x determinism complete\n")
        sys.stderr.flush()
        det_3x_tokens_exact = all(r["new_tokens"] == det_runs[0]["new_tokens"] for r in det_runs[1:])
        det_3x_logits_sha_exact = all(r["step_logits_sha256"] == det_runs[0]["step_logits_sha256"] for r in det_runs[1:])

        torch.cuda.synchronize(dev)
        peak_alloc_b = int(torch.cuda.max_memory_allocated(dev))
        peak_res_b = int(torch.cuda.max_memory_reserved(dev))
        free_b_end, total_b_end = torch.cuda.mem_get_info(dev)
        meminfo_used_end_gib = round((total_b_end - free_b_end) / float(GIB), 4)
        rss_end = _read_proc_rss_gib()
    finally:
        eng.close()
        del eng
        gc.collect()
        torch.cuda.empty_cache()

    post_teardown_alloc_b = int(torch.cuda.memory_allocated(dev))
    peak_alloc_gib = round(peak_alloc_b / float(GIB), 4)
    peak_res_gib = round(peak_res_b / float(GIB), 4)
    overall_prefill_tok_s = round(total_prefill_toks / max(total_prefill_s, 1e-6), 2)
    overall_decode_tok_s = round(total_decode_toks / max(total_decode_s, 1e-6), 2) if total_decode_toks > 0 else 0.0
    overall_hot_rate = round(total_hot / max(1, total_hot + total_cold), 4)

    non_degenerate = all(len(r["output_text"].strip()) >= 4 for r in prompt_results)
    gates = {
        "preload_archive_verified": bool(vinfo["verified"]),
        "peak_vram_alloc_under_7p8gib": peak_alloc_gib <= args.max_vram_gib,
        "peak_vram_reserved_under_8gib": peak_res_gib <= 8.0,
        "host_rss_under_limit": float(rss_end["vm_hwm_gib"]) <= args.max_host_rss_gib,
        "nvml_telemetry_complete": bool(nvml_summary.get("telemetry_complete", False)),
        "det_3x_tokens_exact": bool(det_3x_tokens_exact),
        "det_3x_logits_sha_exact": bool(det_3x_logits_sha_exact),
        "non_degenerate_outputs": bool(non_degenerate),
        "post_teardown_vram_zero": post_teardown_alloc_b == 0,
    }

    report = {
        "schema": "siliqwen4_rtx3080_8gb_nvml_bench.v1",
        "hardware": {
            "gpu_name": str(gpu_name),
            "gpu_total_vram_gib": round(total_b0 / float(GIB), 4),
            "gpu_initial_free_vram_gib": round(free_b0 / float(GIB), 4),
            "torch_version": str(torch.__version__),
            "cuda_version": str(torch.version.cuda),
        },
        "archive": {
            "filename": str(args.archive_name),
            "archive_bytes": int(vinfo["archive_bytes"]),
            "archive_sha256": str(vinfo["archive_sha256"]),
            "gpu_payload_gib": round(vinfo["gpu_payload_bytes"] / float(GIB), 4),
            "cpu_payload_gib": round(vinfo["cpu_payload_bytes"] / float(GIB), 4),
            "vram_experts_loaded": eng_vram_experts_loaded,
            "lora_attached": bool(lora_path.is_file()),
            "kv_cache_mode": str(args.kv_cache_mode),
        },
        "timing_and_memory": {
            "preload_verify_seconds": verify_s,
            "load_seconds": load_s,
            "post_load_vram_allocated_gib": alloc_load_gib,
            "post_load_vram_reserved_gib": res_load_gib,
            "post_load_meminfo_used_gib": meminfo_used_load_gib,
            "peak_vram_allocated_bytes": peak_alloc_b,
            "peak_vram_allocated_gib": peak_alloc_gib,
            "peak_vram_reserved_gib": peak_res_gib,
            "end_meminfo_used_gib": meminfo_used_end_gib,
            "post_teardown_vram_allocated_bytes": post_teardown_alloc_b,
            "host_rss_post_load": rss_load,
            "host_rss_end": rss_end,
            "overall_prefill_tok_s": overall_prefill_tok_s,
            "overall_decode_tok_s": overall_decode_tok_s,
            "overall_hot_expert_hit_rate": overall_hot_rate,
            "total_generated_tokens": total_gen_tokens,
        },
        "determinism_3x": {
            "tokens_exact": det_3x_tokens_exact,
            "logits_sha256_exact": det_3x_logits_sha_exact,
            "decoded_sample": tokenizer.decode(det_runs[0]["new_tokens"]),
        },
        "nvml_telemetry": nvml_summary,
        "energy_power_status": ENERGY_POWER_STATUS_UNCONTROLLED,
        "energy_disclaimer": ENERGY_DISCLAIMER,
        "prompts": prompt_results,
        "gates": gates,
        "overall_pass": all(gates.values()),
    }
    write_json_strict_file(args.out_json, report)
    sys.stdout.write(json.dumps({
        "overall_pass": report["overall_pass"],
        "peak_vram_allocated_gib": peak_alloc_gib,
        "peak_vram_reserved_gib": peak_res_gib,
        "host_rss_end_gib": rss_end["vm_rss_gib"],
        "overall_prefill_tok_s": overall_prefill_tok_s,
        "overall_decode_tok_s": overall_decode_tok_s,
        "nvml_avg_power_w": nvml_summary.get("nvml_avg_power_w"),
        "energy_j_per_tok": nvml_summary.get("energy_j_per_tok"),
        "energy_tok_per_j": nvml_summary.get("energy_tok_per_j"),
        "energy_wh_run": nvml_summary.get("energy_wh_run"),
        "gates": gates,
    }, indent=2) + "\n")
    return 0 if report["overall_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
