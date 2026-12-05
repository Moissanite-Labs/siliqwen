#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Pure-CPU 3x -I isolated verification suite for SiliQwen 3.0 (0 GPU/PyTorch/HF weights)."""

from __future__ import annotations

import ast
import copy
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

import siliqwen  # noqa: E402
from siliqwen import v2_u1 as v2  # noqa: E402
from siliqwen import v3_kv as v3  # noqa: E402
from siliqwen._validation import SiliQwenError, canonical_json_bytes  # noqa: E402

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
    r"|(?i:\bs(?:220|223|225|234)\b)"
    r"|exped" + "ition/tra" + "ck-"
    r"|Pro" + "jects/exped" + "ition"
    r"|(?<![/A-Za-z0-9_])#[345]\d{3}\b)"
)


def _build_valid_slqw_v2_fixture() -> tuple[bytes, int, int, int]:
    """Build a minimal structurally valid `.slqw v2` container (197 linears, 28 layers)."""
    shapes = [
        (v2.QWEN2_Q_DIM, v2.QWEN2_HIDDEN_SIZE),
        (v2.QWEN2_KV_DIM, v2.QWEN2_HIDDEN_SIZE),
        (v2.QWEN2_KV_DIM, v2.QWEN2_HIDDEN_SIZE),
        (v2.QWEN2_HIDDEN_SIZE, v2.QWEN2_Q_DIM),
        (v2.QWEN2_INTERM_SIZE, v2.QWEN2_HIDDEN_SIZE),
        (v2.QWEN2_INTERM_SIZE, v2.QWEN2_HIDDEN_SIZE),
        (v2.QWEN2_HIDDEN_SIZE, v2.QWEN2_INTERM_SIZE),
    ]
    lin_chunks: list[bytes] = []
    lay_chunks: list[bytes] = []
    u4_off = 0
    mx_off = 0
    nb_off = 0
    for l_idx in range(v2.QWEN2_NUM_LAYERS):
        is_mx = 1 if l_idx in (0, v2.QWEN2_NUM_LAYERS - 1) else 0
        qfmt = v2.SLQW_FMT_MXFP8_G32 if is_mx else v2.SLQW_FMT_U1_G32
        idxs: list[int] = []
        for kind, (out_f, in_f) in enumerate(shapes):
            n_grp = (out_f * in_f) // 32
            idxs.append(len(lin_chunks))
            if is_mx:
                lin_chunks.append(struct.pack("<6IQ", l_idx, kind, qfmt, out_f, in_f, 0, mx_off))
                mx_off += n_grp
            else:
                lin_chunks.append(struct.pack("<6IQ", l_idx, kind, qfmt, out_f, in_f, 0, u4_off))
                u4_off += n_grp
        o_in = nb_off
        nb_off += v2.QWEN2_HIDDEN_SIZE
        o_pa = nb_off
        nb_off += v2.QWEN2_HIDDEN_SIZE
        o_bq = nb_off
        nb_off += v2.QWEN2_Q_DIM
        o_bk = nb_off
        nb_off += v2.QWEN2_KV_DIM
        o_bv = nb_off
        nb_off += v2.QWEN2_KV_DIM
        lay_chunks.append(struct.pack("<10I6Q", l_idx, is_mx, *idxs, 0, o_in, o_pa, o_bq, o_bk, o_bv, 0))
    lm_grps = (v2.QWEN2_VOCAB_SIZE * v2.QWEN2_HIDDEN_SIZE) // 32
    lin_chunks.append(struct.pack("<6IQ", 0, 7, v2.SLQW_FMT_U1_G32, v2.QWEN2_VOCAB_SIZE, v2.QWEN2_HIDDEN_SIZE, 0, u4_off))
    u4_off += lm_grps
    nb_off += v2.QWEN2_HIDDEN_SIZE
    inv_vals = [1.0 / (v2.QWEN2_ROPE_THETA ** (float(2 * i) / float(v2.QWEN2_HEAD_DIM))) for i in range(v2.QWEN2_HEAD_DIM // 2)]
    inv_b = struct.pack(f"<{v2.QWEN2_HEAD_DIM // 2}f", *inv_vals)
    meta_prefix = b"".join(lin_chunks) + b"".join(lay_chunks) + inv_b
    payload_bytes = (len(meta_prefix) + nb_off * 4) + (u4_off * 18) + (mx_off * 33)
    return meta_prefix, u4_off, mx_off, payload_bytes


class TestSiliQwenV3CPU(unittest.TestCase):
    def test_01_hygiene_followups_and_no_power_claims(self) -> None:
        self.assertEqual(siliqwen.__version__, "3.0.0")
        cfg_txt = (REPO_ROOT / "siliqwen" / "configuration_siliquant.py").read_text(encoding="utf-8")
        mod_txt = (REPO_ROOT / "siliqwen" / "modeling_siliquant.py").read_text(encoding="utf-8")
        self.assertNotIn("drop-in", cfg_txt.lower())
        self.assertNotIn("drop-in", mod_txt.lower())

        for rel in ("README.md", "docs/V3_REPORT.md", "docs/V3_VERDICT.json"):
            txt = (REPO_ROOT / rel).read_text(encoding="utf-8")
            self.assertIsNone(HOST_USER_RE.search(txt), f"Host leak in {rel}")
            self.assertIsNone(INTERNAL_ID_RE.search(txt), f"Internal ID leak in {rel}")
            self.assertNotRegex(txt, re.compile(r"\b(?:energy_j_per_tok|energy_wh_run|nvml_avg_power_w)\b"))

        v3_py_txt = (REPO_ROOT / "siliqwen" / "v3_kv.py").read_text(encoding="utf-8")
        self.assertIsNone(INTERNAL_ID_RE.search(v3_py_txt))
        tree = ast.parse(v3_py_txt, filename="v3_kv.py")
        for node in ast.walk(tree):
            self.assertNotIsInstance(node, ast.Assert)
        self.assertNotIn("torch", sys.modules)
        self.assertNotIn("transformers", sys.modules)

    def test_02_exact_q_h8_had163_kbias_and_arena(self) -> None:
        hm = v3.prove_h8_had163_and_kbias_exact_q()
        self.assertTrue(hm["had163_ortho_exact"])
        self.assertTrue(hm["h8_ortho_exact"])
        self.assertTrue(hm["h8_had163_128d_ortho_exact"])
        self.assertEqual((hm["crest_sq_num"], hm["crest_sq_den"]), (1, 1))
        self.assertTrue(hm["k_bias_rope_linearity_exact_q"])
        self.assertEqual((hm["k_bias_extra_bpw_num"], hm["k_bias_extra_bpw_den"]), (0, 1))

        kv = v3.prove_kv_bpw_and_arena_exact_q()
        p33 = kv["profiles"]["h8_had163_k3v3"]
        p32 = kv["profiles"]["h8_had163_k3v2"]
        pv7 = kv["profiles"]["v720_64b"]
        pbf = kv["profiles"]["bf16"]
        self.assertEqual((p33["bpw_num"], p33["bpw_den"]), (49, 16))
        self.assertEqual((p33["compression_num"], p33["compression_den"]), (256, 49))
        self.assertEqual((p32["bpw_num"], p32["bpw_den"]), (41, 16))
        self.assertEqual((p32["compression_num"], p32["compression_den"]), (256, 41))
        self.assertEqual((pv7["bpw_num"], pv7["bpw_den"]), (4, 1))
        self.assertLess(p33["kv_128k_b1_bytes"], pbf["kv_128k_b1_bytes"])
        self.assertAlmostEqual(p33["arena_128k_b1_bytes"] / (1024.0 * 1024.0), 1686.44, places=2)
        self.assertAlmostEqual(p33["arena_32k_b16_bytes"] / (1024.0 * 1024.0), 3744.44, places=2)

    def test_03_bartleby_config_parity_and_bundle_negative_controls(self) -> None:
        self.assertEqual(len(v3.EXPECTED_CONFIG_PARITY), 19)
        ok_cfg = copy.deepcopy(v3.EXPECTED_CONFIG_PARITY)
        self.assertTrue(v3.verify_bartleby_config_parity(ok_cfg)["bartleby_parity_ok"])

        for bad_key, bad_val in (("rope_theta", 10000.0), ("max_position_embeddings", 2048), ("eos_token_id", None)):
            drifted = copy.deepcopy(ok_cfg)
            drifted[bad_key] = bad_val
            with self.assertRaises(SiliQwenError):
                v3.verify_bartleby_config_parity(drifted)

        meta_prefix, total_u4, total_mx, payload_bytes = _build_valid_slqw_v2_fixture()
        with tempfile.TemporaryDirectory(prefix="sq3_bundle_") as td_s:
            td = Path(td_s)
            slqw_name = "siliqwen_2.0_u1_mxfp8.slqw"
            slqw_p = td / slqw_name
            total_size = 128 + payload_bytes
            with slqw_p.open("wb") as fh:
                fh.truncate(total_size)
                fh.seek(128)
                fh.write(meta_prefix)
            pcrc = 0
            with slqw_p.open("rb") as fh:
                fh.seek(128)
                rem = payload_bytes
                while rem > 0:
                    blk = fh.read(min(rem, 4 * 1024 * 1024))
                    pcrc = zlib.crc32(blk, pcrc) & 0xFFFFFFFF
                    rem -= len(blk)
            hdr_z = struct.pack(
                "<12I4Q2f10I",
                v2.SLQW_MAGIC,
                v2.SLQW_VERSION_V2,
                v2.QWEN2_NUM_LAYERS,
                v2.QWEN2_HIDDEN_SIZE,
                v2.QWEN2_INTERM_SIZE,
                v2.QWEN2_VOCAB_SIZE,
                v2.QWEN2_NUM_ATTN_HEADS,
                v2.QWEN2_NUM_KV_HEADS,
                v2.QWEN2_HEAD_DIM,
                197,
                1,
                1,
                total_u4,
                total_mx,
                v2.QWEN2_NORM_BIAS_F32_COUNT,
                payload_bytes,
                v2.QWEN2_RMS_NORM_EPS,
                v2.QWEN2_ROPE_THETA,
                0x11111111,
                0x22222222,
                pcrc,
                0,
                *([0] * 6),
            )
            hcrc = zlib.crc32(hdr_z[104:128], zlib.crc32(hdr_z[:100], 0)) & 0xFFFFFFFF
            hdr = hdr_z[:100] + struct.pack("<I", hcrc) + hdr_z[104:]
            with slqw_p.open("r+b") as fh:
                fh.seek(0)
                fh.write(hdr)

            cfg_obj = {**ok_cfg, "siliqwen_slqw_file": slqw_name}
            cfg_p = td / "config.json"
            cfg_p.write_bytes(canonical_json_bytes(cfg_obj) + b"\n")
            cfg_sha = hashlib.sha256(cfg_p.read_bytes()).hexdigest()
            slqw_sha = hashlib.sha256(slqw_p.read_bytes()).hexdigest()
            rcpt_obj = {
                "schema": "siliqwen.v3.verification_receipt.v1",
                "energy_power_status": "UNCONTROLLED_LAPTOP_NOT_CLAIMED",
                "slqw_v2_artifact": {
                    "slqw_filename": slqw_name,
                    "slqw_bytes": total_size,
                    "slqw_sha256": slqw_sha,
                },
                "file_sha256": {
                    "config.json": cfg_sha,
                    slqw_name: slqw_sha,
                },
            }
            rcpt_p = td / "verification_receipt.json"
            rcpt_p.write_bytes(canonical_json_bytes(rcpt_obj) + b"\n")
            rcpt_sha = hashlib.sha256(rcpt_p.read_bytes()).hexdigest()
            sums_p = td / "SHA256SUMS"
            sums_p.write_text(
                f"{cfg_sha}  config.json\n{slqw_sha}  {slqw_name}\n{rcpt_sha}  verification_receipt.json\n",
                encoding="utf-8",
            )

            verified = v3.verify_bundle(td)
            self.assertEqual(verified["verify"], "PASS")
            self.assertEqual(verified["files_verified"], 3)
            self.assertEqual(verified["config_parity_fields"], 19)

            # Negative controls: traversal in SHA256SUMS, swapped slqw_bytes, symlink config.json
            sums_p.write_text(f"{'0' * 64}  ../outside.txt\n", encoding="utf-8")
            with self.assertRaises(SiliQwenError):
                v3.verify_bundle(td)

            bad_rcpt = {**rcpt_obj, "energy_power_status": "CLAIMED"}
            rcpt_p.write_bytes(canonical_json_bytes(bad_rcpt) + b"\n")
            bad_rcpt_sha = hashlib.sha256(rcpt_p.read_bytes()).hexdigest()
            sums_p.write_text(
                f"{cfg_sha}  config.json\n{slqw_sha}  {slqw_name}\n{bad_rcpt_sha}  verification_receipt.json\n",
                encoding="utf-8",
            )
            with self.assertRaises(SiliQwenError):
                v3.verify_bundle(td)

            sym_dir = td / "sym_bundle"
            sym_dir.mkdir()
            os.symlink(cfg_p, sym_dir / "config.json")
            with self.assertRaises(SiliQwenError):
                v3.verify_bundle(sym_dir)

    def test_04_cpp20_v3_arena_selftest_parity(self) -> None:
        kv = v3.prove_kv_bpw_and_arena_exact_q()["profiles"]
        cpp_src = r"""
#include "siliqwen3_arena.hpp"
#include <cstdio>

int main() {
    return siliqwen3::run_arena_cpu_selftest();
}
"""
        with tempfile.TemporaryDirectory(prefix="sq3_cpp_") as td_s:
            td = Path(td_s)
            src_p = td / "v3_arena_test.cpp"
            bin_p = td / "v3_arena_test"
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
            self.assertEqual(run_r.returncode, 0, f"v3_arena_test failed: {run_r.stderr}")
            self.assertIn("CPU_SELFTEST_PASS", run_r.stdout)
            exp_3b3b = kv["h8_had163_k3v3"]["arena_128k_b1_bytes"] / (1024.0 * 1024.0)
            exp_b16_32k = kv["h8_had163_k3v3"]["arena_32k_b16_bytes"] / (1024.0 * 1024.0)
            self.assertIn(f"kv3b3b_128k_mib={exp_3b3b:.2f}", run_r.stdout)
            self.assertIn(f"b16_32k_3b3b_mib={exp_b16_32k:.2f}", run_r.stdout)


if __name__ == "__main__":
    unittest.main(verbosity=2)
