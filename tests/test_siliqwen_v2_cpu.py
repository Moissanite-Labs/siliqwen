#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Pure-CPU 3x -I isolated verification suite for SiliQwen 2.0 (0 GPU/PyTorch/HF weights)."""

from __future__ import annotations

import ast
import hashlib
import json
import os
from pathlib import Path
import re
import struct
import subprocess
import sys
import tempfile
import unittest
import zlib

sys.dont_write_bytecode = True
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from siliqwen import v2_u1 as probe  # noqa: E402
from siliqwen import verify_v2 as inf_cli  # noqa: E402

SLASH = chr(47)
HOST_USER_RE = re.compile(
    "(?:" + SLASH + "ho" + "me" + SLASH + "|" + SLASH + "Us" + "ers" + SLASH + ")[A-Za-z0-9._-]+"
)
INTERNAL_ID_RE = re.compile(
    r"(?:(?i:\btr" + r"ack[-_ ]s\d+[a-z0-9_-]*\b)"
    r"|\bEX" + r"P-Q\d+[A-Za-z0-9_-]*\b"
    r"|\bK" + r"G-[A-Z0-9][A-Z0-9_-]*\b"
    r"|\bSO" + r"P-\d+[A-Za-z0-9-]*\b"
    r"|\bC" + r"S-\d+[A-Za-z0-9-]*\b"
    r"|\bAU" + r"DIT-(?:S\d+|\d+)[A-Za-z0-9._-]*\b"
    r"|exped" + "ition/tra" + "ck-"
    r"|Pro" + "jects/exped" + "ition"
    r"|\b(?:kai" + r"zen-v\d+|carto" + r"grapher-p\d+|cor" + r"pus-p\d+|coun" + r"cil-router|swa" + r"rm_wait|alet" + r"heia-snaps|alet" + r"heia_mut_|fa" + r"st_mut_)\b"
    r"|(?<![/A-Za-z0-9_])#[345]\d{3}\b)"
)

EXPECTED_PINNED_SHA256 = {
    "Makefile": "309175962588fc24739eccfec88c0d9b9ed5a2bc79aee9e3243743eef072c0fa",
    "docs/PREREG_V2.json": "e6646616f2d8865d4085cc2abadbf81f6f57b858c2ac1f11ee6048ba00a1027f",
    "docs/V2_VERDICT.json": "85d6245531f38d533e52b10927a2397ddd7d839fa8074bf7d44f6f1afd56ce82",
    "docs/V2_REPORT.md": "098319a4864b91839c7adbe7edd4c367bb6befa5fbfc5b736c5e990930f717ca",
    "kernels/siliqwen2_arena.hpp": "11d770cac3f1965941d374a44b4568cff6b00f423044c76f07eca255d2061371",
    "kernels/siliqwen2_kernels_sm86.cu": "5bb99109d036cf63358bd7c06a230cd0c319135ed91b165ed291797a2ab8bf68",
    "kernels/siliqwen2_bench_sm86.cu": "7697b0b361c42120ac1190e9d8230f804783f1acfb39162fda35d6699b8ad016",
    "siliqwen/verify_v2.py": "655c2139d46172859416b76f1cdf72a8dfedbda4720992ca004c9c3d890aaaf2",
    "siliqwen/v2_u1.py": "4ba2136361c4b655e3307bad748b29c5551e96e300fdc757e58eb5bfd9f1c87e",
}


def _build_valid_qwen2_meta_fixture() -> tuple[bytes, bytes, int, int, int]:
    """Build valid 128B-companion 9,024B metadata prefix (197 linears, 28 layers, inv_freq)."""
    shapes = [
        (probe.QWEN2_Q_DIM, probe.QWEN2_HIDDEN_SIZE),
        (probe.QWEN2_KV_DIM, probe.QWEN2_HIDDEN_SIZE),
        (probe.QWEN2_KV_DIM, probe.QWEN2_HIDDEN_SIZE),
        (probe.QWEN2_HIDDEN_SIZE, probe.QWEN2_Q_DIM),
        (probe.QWEN2_INTERM_SIZE, probe.QWEN2_HIDDEN_SIZE),
        (probe.QWEN2_INTERM_SIZE, probe.QWEN2_HIDDEN_SIZE),
        (probe.QWEN2_HIDDEN_SIZE, probe.QWEN2_INTERM_SIZE),
    ]
    lin_chunks: list[bytes] = []
    lay_chunks: list[bytes] = []
    u4_off = 0
    mx_off = 0
    nb_off = 0
    for l_idx in range(probe.QWEN2_NUM_LAYERS):
        is_mx = 1 if l_idx in (0, probe.QWEN2_NUM_LAYERS - 1) else 0
        qfmt = probe.SLQW_FMT_MXFP8_G32 if is_mx else probe.SLQW_FMT_U1_G32
        idxs: list[int] = []
        for kind, (out_f, in_f) in enumerate(shapes):
            n_grp = (out_f * in_f) // 32
            lin_idx = len(lin_chunks)
            idxs.append(lin_idx)
            if is_mx:
                lin_chunks.append(struct.pack("<6IQ", l_idx, kind, qfmt, out_f, in_f, 0, mx_off))
                mx_off += n_grp
            else:
                lin_chunks.append(struct.pack("<6IQ", l_idx, kind, qfmt, out_f, in_f, 0, u4_off))
                u4_off += n_grp
        o_in = nb_off
        nb_off += probe.QWEN2_HIDDEN_SIZE
        o_pa = nb_off
        nb_off += probe.QWEN2_HIDDEN_SIZE
        o_bq = nb_off
        nb_off += probe.QWEN2_Q_DIM
        o_bk = nb_off
        nb_off += probe.QWEN2_KV_DIM
        o_bv = nb_off
        nb_off += probe.QWEN2_KV_DIM
        lay_chunks.append(struct.pack("<10I6Q", l_idx, is_mx, *idxs, 0, o_in, o_pa, o_bq, o_bk, o_bv, 0))
    lm_grps = (probe.QWEN2_VOCAB_SIZE * probe.QWEN2_HIDDEN_SIZE) // 32
    lin_chunks.append(
        struct.pack("<6IQ", 0, 7, probe.SLQW_FMT_U1_G32, probe.QWEN2_VOCAB_SIZE, probe.QWEN2_HIDDEN_SIZE, 0, u4_off)
    )
    u4_off += lm_grps
    nb_off += probe.QWEN2_HIDDEN_SIZE
    probe._require(nb_off == probe.QWEN2_NORM_BIAS_F32_COUNT, "fixture norm/bias count")

    inv_vals = [
        1.0 / (probe.QWEN2_ROPE_THETA ** (float(2 * i) / float(probe.QWEN2_HEAD_DIM)))
        for i in range(probe.QWEN2_HEAD_DIM // 2)
    ]
    inv_b = struct.pack(f"<{probe.QWEN2_HEAD_DIM // 2}f", *inv_vals)
    meta_prefix = b"".join(lin_chunks) + b"".join(lay_chunks) + inv_b
    payload_bytes = (len(meta_prefix) + nb_off * 4) + (u4_off * 18) + (mx_off * 33)
    return meta_prefix, inv_b, u4_off, mx_off, payload_bytes


class TestSiliQwenV2CPU(unittest.TestCase):
    def test_01_repo_hygiene_internal_ids_and_pinned_hashes(self) -> None:
        text_exts = {".py", ".md", ".txt", ".json", ".yml", ".yaml", ".toml", ".c", ".cpp", ".hpp", ".cu", ".cuh"}
        for p in sorted(REPO_ROOT.rglob("*")):
            if ".git" in p.parts:
                continue
            self.assertFalse(p.is_symlink(), f"Symlink forbidden: {p}")
            self.assertNotEqual(p.name, "__pycache__", f"Bytecode cache forbidden: {p}")
            self.assertNotIn(p.suffix, (".pyc", ".pyo", ".safetensors", ".slqw", ".slgb", ".bin", ".o", ".so"))
            if p.is_file():
                raw = p.read_bytes()
                self.assertNotEqual(raw[:4], b"\x7fELF", f"ELF binary forbidden: {p}")
                if p.suffix in text_exts or p.name == "Makefile":
                    self.assertNotIn(b"\r", raw, f"CRLF forbidden in {p}")
                    txt = raw.decode("utf-8")
                    self.assertIsNone(HOST_USER_RE.search(txt), f"Host user path leak in {p}")
                    self.assertIsNone(INTERNAL_ID_RE.search(txt), f"Internal ID leak in {p}")
                    if p.suffix == ".py":
                        tree = ast.parse(txt, filename=str(p))
                        for node in ast.walk(tree):
                            self.assertNotIsInstance(node, ast.Assert, f"Bare assert in {p}:{getattr(node, 'lineno', 0)}")

        for rel, expected_sha in EXPECTED_PINNED_SHA256.items():
            actual_sha = hashlib.sha256((REPO_ROOT / rel).read_bytes()).hexdigest()
            self.assertEqual(actual_sha, expected_sha, f"Pinned SHA-256 mismatch for {rel}")

        self.assertNotIn("torch", sys.modules)
        self.assertNotIn("transformers", sys.modules)

    def test_02_pure_q_had163_secded72_fmix32_and_bos(self) -> None:
        probe.verify_orthogonal_q(probe.block_h4_matrix_q(), "Block-H4")
        probe.verify_orthogonal_q(probe.had163_matrix_q(), "Sloane Had.16.3")

        w64 = 0x13579BDF02468ACE
        ecc = probe.secded72_encode_u64(w64)
        for b in (0, 17, 31, 32, 47, 63):
            healed, st = probe.secded72_decode_heal_u64(w64 ^ (1 << b), ecc)
            self.assertEqual(st, 1)
            self.assertEqual(healed, w64)
        _, ded_st = probe.secded72_decode_heal_u64(w64 ^ (1 << 5) ^ (1 << 41), ecc)
        self.assertEqual(ded_st, 2)

        s0, x0 = probe.iris_accum_word_py(0, 0x12345678, 0, 0)
        d0 = probe.iris_finalize_fmix32_py(s0, x0)
        self.assertEqual(d0, 0xBA36B39D)

        with self.assertRaises(probe.BosContractError):
            probe.verify_bos_sequences([], "empty")
        with self.assertRaises(probe.BosContractError):
            probe.verify_bos_sequences([[0, 10, 20]], "wrong_bos")
        probe.verify_bos_sequences([[probe.QWEN2_BOS_TOKEN_ID, 10, 20]], "valid")

    def test_03_slqw_preload_verify_and_monotonic_disjoint_controls(self) -> None:
        meta_prefix, _, u4_off, mx_off, payload_bytes = _build_valid_qwen2_meta_fixture()
        iris_step = 0xBA36B39D
        iris_full = 0xCAFEBABE

        pcrc = zlib.crc32(meta_prefix, 0)
        zero_1m = b"\x00" * (1 << 20)
        rem_z = payload_bytes - len(meta_prefix)
        while rem_z > 0:
            take = min(rem_z, len(zero_1m))
            pcrc = zlib.crc32(zero_1m[:take] if take < len(zero_1m) else zero_1m, pcrc)
            rem_z -= take
        pcrc &= 0xFFFFFFFF

        hdr_base = struct.pack(
            "<12I4Q2f10I",
            probe.SLQW_MAGIC,
            probe.SLQW_VERSION_V2,
            probe.QWEN2_NUM_LAYERS,
            probe.QWEN2_HIDDEN_SIZE,
            probe.QWEN2_INTERM_SIZE,
            probe.QWEN2_VOCAB_SIZE,
            probe.QWEN2_NUM_ATTN_HEADS,
            probe.QWEN2_NUM_KV_HEADS,
            probe.QWEN2_HEAD_DIM,
            probe.QWEN2_TOTAL_LINEARS,
            1,
            1,
            u4_off,
            mx_off,
            probe.QWEN2_NORM_BIAS_F32_COUNT,
            payload_bytes,
            probe.QWEN2_RMS_NORM_EPS,
            probe.QWEN2_ROPE_THETA,
            iris_step,
            iris_full,
            pcrc,
            0,
            0, 0, 0, 0, 0, 0,
        )
        hcrc = probe.compute_slqw_header_crc32(hdr_base)
        hdr = hdr_base[:100] + struct.pack("<I", hcrc) + hdr_base[104:]
        slqw_total = 128 + payload_bytes

        meta_ok = inf_cli.validate_slqw_header_and_metadata(hdr, meta_prefix, slqw_total)
        self.assertEqual(meta_ok["total_u4_groups"], u4_off)
        self.assertEqual(meta_ok["total_mxfp8_groups"], mx_off)

        # Negative control: overlapping U-1 group_offset (monotonic disjoint check)
        bad_overlap_u4 = bytearray(meta_prefix)
        struct.pack_into("<Q", bad_overlap_u4, (8 * 32) + 24, 0)
        with self.assertRaises(inf_cli.SiliQwen2VerifyPreloadError):
            inf_cli.validate_slqw_header_and_metadata(hdr, bytes(bad_overlap_u4), slqw_total)

        # Negative control: overlapping MXFP8 group_offset
        bad_overlap_mx = bytearray(meta_prefix)
        struct.pack_into("<Q", bad_overlap_mx, (1 * 32) + 24, 0)
        with self.assertRaises(inf_cli.SiliQwen2VerifyPreloadError):
            inf_cli.validate_slqw_header_and_metadata(hdr, bytes(bad_overlap_mx), slqw_total)

        # Negative control: non-zero tied lm_head layer_idx
        bad_lm_layer = bytearray(meta_prefix)
        struct.pack_into("<I", bad_lm_layer, 196 * 32, 3)
        with self.assertRaises(inf_cli.SiliQwen2VerifyPreloadError):
            inf_cli.validate_slqw_header_and_metadata(hdr, bytes(bad_lm_layer), slqw_total)

        # Negative control: overlapping layer norm/bias offset
        bad_nb_overlap = bytearray(meta_prefix)
        lay0_base = 197 * 32
        struct.pack_into("<Q", bad_nb_overlap, lay0_base + 48, 0)
        with self.assertRaises(inf_cli.SiliQwen2VerifyPreloadError):
            inf_cli.validate_slqw_header_and_metadata(hdr, bytes(bad_nb_overlap), slqw_total)

        # Negative control: corrupted hidden_size & lm_head format
        bad_hdr_dim = bytearray(hdr)
        struct.pack_into("<I", bad_hdr_dim, 12, 768)
        struct.pack_into("<I", bad_hdr_dim, 100, probe.compute_slqw_header_crc32(bytes(bad_hdr_dim)))
        with self.assertRaises(inf_cli.SiliQwen2VerifyPreloadError):
            inf_cli.validate_slqw_header_and_metadata(bytes(bad_hdr_dim), meta_prefix, slqw_total)

        bad_meta_fmt = bytearray(meta_prefix)
        struct.pack_into("<I", bad_meta_fmt, (196 * 32) + 8, 2)
        with self.assertRaises(inf_cli.SiliQwen2VerifyPreloadError):
            inf_cli.validate_slqw_header_and_metadata(hdr, bytes(bad_meta_fmt), slqw_total)

        with tempfile.TemporaryDirectory(prefix="sq2_rel_") as tmp_s:
            rd = Path(tmp_s)
            slqw_p = rd / probe.SLQW_FILENAME
            with open(slqw_p, "wb") as f:
                f.write(hdr)
                f.write(meta_prefix)
                f.truncate(slqw_total)
            slqw_sha = probe.file_sha256(slqw_p)

            cfg_p = rd / "config.json"
            cfg_p.write_text(
                json.dumps(
                    {
                        "hidden_size": probe.QWEN2_HIDDEN_SIZE,
                        "intermediate_size": probe.QWEN2_INTERM_SIZE,
                        "num_hidden_layers": probe.QWEN2_NUM_LAYERS,
                        "num_attention_heads": probe.QWEN2_NUM_ATTN_HEADS,
                        "num_key_value_heads": probe.QWEN2_NUM_KV_HEADS,
                        "vocab_size": probe.QWEN2_VOCAB_SIZE,
                        "bos_token_id": probe.QWEN2_BOS_TOKEN_ID,
                        "tie_word_embeddings": True,
                        "iris_golden_crc32": f"0x{hcrc:08x}",
                        "iris_step_device_fmix32": f"0x{iris_step:08x}",
                        "iris_full_device_fmix32": f"0x{iris_full:08x}",
                    }
                ),
                encoding="utf-8",
            )
            rcpt_base = {
                "schema": "aletheia.siliqwen_v2_release_receipt.v1",
                "status": "PROMOTE_U1",
                "overall_pass": True,
                "energy_power_status": "UNCONTROLLED_LAPTOP_NOT_CLAIMED",
                "gates": {
                    "quality_sqnr_nll_pass": True,
                    "runtime_sass_parity_fault_pass": True,
                    "overall_pass": True,
                },
                "slqw_filename": probe.SLQW_FILENAME,
                "slqw_bytes": slqw_total,
                "slqw_sha256": slqw_sha,
                "iris_golden_crc32": f"0x{hcrc:08x}",
                "iris_step_device_fmix32": f"0x{iris_step:08x}",
                "iris_full_device_fmix32": f"0x{iris_full:08x}",
                "file_sha256": {
                    "config.json": probe.file_sha256(cfg_p),
                    probe.SLQW_FILENAME: slqw_sha,
                },
            }
            rcpt_p = rd / "verification_receipt.json"
            rcpt_p.write_text(json.dumps(rcpt_base), encoding="utf-8")

            ok = inf_cli.verify_release_bundle_pre_load(rd)
            self.assertTrue(ok["slqw_header_crc32_ok"])
            self.assertTrue(ok["slqw_payload_crc32_ok"])
            self.assertTrue(ok["descriptors_verified"])
            self.assertEqual(ok["manifest_files_verified"], 2)

            rcpt_bad_g1 = {
                **rcpt_base,
                "gates": {"quality_sqnr_nll_pass": False, "runtime_sass_parity_fault_pass": True, "overall_pass": True},
            }
            rcpt_p.write_text(json.dumps(rcpt_bad_g1), encoding="utf-8")
            with self.assertRaises(inf_cli.SiliQwen2VerifyPreloadError):
                inf_cli.verify_release_bundle_pre_load(rd)

            rcpt_p.write_text(json.dumps({**rcpt_base, "slqw_bytes": True}), encoding="utf-8")
            with self.assertRaises(inf_cli.SiliQwen2VerifyPreloadError):
                inf_cli.verify_release_bundle_pre_load(rd)

            rcpt_p.write_text(json.dumps(rcpt_base), encoding="utf-8")
            with open(slqw_p, "r+b") as f:
                f.seek(slqw_total - 1)
                f.write(b"\x01")
            with self.assertRaises(inf_cli.SiliQwen2VerifyPreloadError):
                inf_cli.verify_release_bundle_pre_load(rd)

    def test_04_cpp20_arena_parity_and_verdict_rederivation(self) -> None:
        # Re-derive docs/V2_VERDICT.json and docs/V2_REPORT.md deterministically from docs/PREREG_V2.json
        prereg = probe.read_json_strict(REPO_ROOT / "docs" / "PREREG_V2.json")
        prereg_sha = probe.file_sha256(REPO_ROOT / "docs" / "PREREG_V2.json")
        self.assertEqual(prereg_sha, probe.PINNED_PREREG_SHA256)
        verdict = probe.read_json_strict(REPO_ROOT / "docs" / "V2_VERDICT.json")
        re_v = probe.evaluate_v2_verdict(
            prereg=prereg,
            prereg_sha=prereg_sha,
            sqnr_layerwise=verdict["sqnr_summary"]["layerwise"],
            nll_metrics=verdict["nll_metrics"],
            bench_metrics=verdict["bench_metrics"],
            sass_audit=verdict["sass_audit"],
            stage_a_stats=verdict["stage_a_stats"],
            cuda_parity=verdict["cuda_parity"],
            slqw_meta=verdict["slqw_artifact"],
        )
        self.assertEqual(re_v, verdict)
        rep_actual = (REPO_ROOT / "docs" / "V2_REPORT.md").read_text(encoding="utf-8")
        self.assertEqual(rep_actual, probe.render_v2_report(re_v))

        # Compile and run live C++20 reference checks directly against kernels/siliqwen2_arena.hpp
        cpp_src = r"""
#include "siliqwen2_arena.hpp"
#include <cmath>
#include <cstdio>

int main() {
    using namespace siliqwen2;
    const uint32_t crc = crc32_ieee_cpu("123456789", 9u, 0u);
    if (crc != 0xCBF43926u) return 1;
    uint64_t w64 = 0x13579BDF02468ACEull;
    uint8_t ecc = secded72_encode_cpu(w64);
    for (int b = 0; b < 64; ++b) {
        uint64_t cor = w64 ^ (1ULL << b);
        if (secded72_decode_heal_cpu(cor, ecc) != 1 || cor != w64) return 2;
    }
    uint64_t ded_w = w64 ^ (1ULL << 5) ^ (1ULL << 41);
    if (secded72_decode_heal_cpu(ded_w, ecc) != 2) return 3;

    uint32_t s = 0u, x = 0u;
    iris_accum_word(0u, 0x12345678u, s, x);
    if (iris_finalize_fmix32(s, x) != 0xBA36B39Du) return 4;

    const auto lay_b1_128k = compute_qwen2_arena_layout(131072u, 1u, 45312000ULL, 2924544ULL);
    const auto lay_b16_8k = compute_qwen2_arena_layout(8192u, 16u, 45312000ULL, 2924544ULL);
    const auto lay_b16_128k = compute_qwen2_arena_layout(131072u, 16u, 45312000ULL, 2924544ULL);
    if (!validate_qwen2_arena_budget(lay_b1_128k) || !validate_qwen2_arena_budget(lay_b16_8k) || validate_qwen2_arena_budget(lay_b16_128k)) return 5;

    std::printf("CPP20_ARENA_OK crc=0x%08x b1_128k=%.2f\n", crc, double(lay_b1_128k.total_arena_bytes) / (1024.0 * 1024.0));
    return 0;
}
"""
        with tempfile.TemporaryDirectory(prefix="sq2_cpp_") as td_s:
            td = Path(td_s)
            src_p = td / "arena_test.cpp"
            bin_p = td / "arena_test"
            src_p.write_text(cpp_src, encoding="utf-8")
            comp = subprocess.run(
                ["g++", "-O3", "-std=c++20", "-Wall", "-Wextra", "-Werror", "-I", str(REPO_ROOT / "kernels"), str(src_p), "-lm", "-ldl", "-lpthread", "-o", str(bin_p)],
                check=False,
                capture_output=True,
                text=True,
                timeout=30,
            )
            self.assertEqual(comp.returncode, 0, f"g++ compile failed: {comp.stderr}")
            run_r = subprocess.run([str(bin_p)], check=False, capture_output=True, text=True, timeout=15)
            self.assertEqual(run_r.returncode, 0, f"arena_test failed: {run_r.stderr}")
            self.assertIn("CPP20_ARENA_OK crc=0xcbf43926 b1_128k=4584.44", run_r.stdout)


if __name__ == "__main__":
    unittest.main(verbosity=2)
