# SiliQwen (`Moissanite-Labs/siliqwen`)

**SiliQwen 3.0** extends [`SiliQwen 2.0`](https://huggingface.co/ahrazzle/SiliQwen-2.0) (`Qwen/Qwen2.5-1.5B-Instruct`, `4.7304 bpw` U-1 + `L0`/`L27` `MXFP8` weights in `siliqwen_2.0_u1_mxfp8.slqw`, `0.0s` weight repack reuse) with **exact `0-bpw` Linear-RoPE `k_bias` separation**, **zero-calibration `H_8 x Had.16.3` / `V720-64B` KV compression**, **`19/19` root `config.json` parity** (`rope_theta = 1000000.0`, `max_position_embeddings = 32768`), and a **`62`-kernel zero-spill bare-metal C++/CUDA `sm_86` static-arena engine** fitting `B=1 @ 128K` in `1,686.44 MiB` (`2,076.06 MiB` live VRAM) and `B=16 @ 32K` in `3,744.44 MiB` (`4,134.06 MiB` live VRAM) on an 8 GiB GPU.

- **GitHub Repository:** [https://github.com/Moissanite-Labs/siliqwen](https://github.com/Moissanite-Labs/siliqwen)
- **Hugging Face Flagship (V3):** [https://huggingface.co/ahrazzle/SiliQwen-3.0](https://huggingface.co/ahrazzle/SiliQwen-3.0) (`3.0625 bpw` `h8_had163_3b3b` KV + `4.7304 bpw` `.slqw v2` weights, `40/40` Passkey NIAH, `10.847` WT2 PPL)
- **Prior Flagships:** [SiliQwen 2.0](https://huggingface.co/ahrazzle/SiliQwen-2.0) (`912,714,688 B` `.slqw v2`) · [SiliQwen 1.0](https://huggingface.co/ahrazzle/SiliQwen-1.0) (`siliquant-hf-v1`, `1,359,683,413 B`)
- **License:** Apache License 2.0 (inherited from `Qwen/Qwen2.5-1.5B-Instruct` and `Qwen/Qwen2.5-1.5B`; see [LICENSE](LICENSE) and [NOTICE_UPSTREAM_LICENSE.txt](NOTICE_UPSTREAM_LICENSE.txt))

---

## SiliQwen 3.0 Core Advances

* **Exact `0-bpw` Linear-RoPE `k_bias` Separation (`40/40` NIAH vs. `0/40` Unseparated):**
  * Qwen2 attention carries large `k_proj.bias` vectors (`~5–30` magnitude). Because RoPE is linear (`RoPE(k + b_k) = RoPE(k) + RoPE(b_k)`), SiliQwen 3.0 applies RoPE and `H_8 x Had.16.3` KV quantization strictly to linear `W_k * h` (`b_k` excluded from the KV cache) and reconstructs `q_rot^T RoPE(b_k)` analytically on the query side at **zero** extra KV bits. Folding `b_k` directly into the quantized KV (`k_bias_mode="none"`) or misapplying `b_k` collapses `WT2` PPL to `26,464.5` / `64,368.2` and `0/40` Passkey NIAH.
* **Zero-Calibration `H_8 x Had.16.3` & `V720-64B` KV Cache (`5.22x`–`6.24x` Compression):**
  * Kronecker-factored 128D orthogonal rotation (`H_8` Sylvester x Sloane `Had.16.3`, crest factor `1`) paired with N(0,1) Lloyd-Max centroids (`h8_had163_3b3b` at `3.0625 bpw` / `49 B` per head; `h8_had163_3b2b` at `2.5625 bpw` / `49 B` K / `33 B` V) plus optional `v720_64b` E_8 spherical KV (`4.000 bpw`).
* **8 GiB VRAM Static Arena (`0 B` Dynamic Allocation Over `1,000` Steps):**
  * `B=1 @ 128K` (`3b3b`): **`1,686.44 MiB`** static arena (`2,076.06 MiB` live VRAM), `pos=32767` & `pos=131071` verified finite, `pos=131072` trapped.
  * `B=16 @ 32K` (`3b3b`): **`3,744.44 MiB`** static arena (`4,134.06 MiB` live VRAM), live `pos=32767` verified; `B=16 @ 128K` cleanly rejected pre-allocation.
* **Bare-Metal `sm_86` Kernels (`kernels/siliqwen3_*`) + SECDED + IRIS + Bartleby Config Parity:**
  * `62/62` SASS-audited CUDA kernels at `<= 48` registers (`0 B` stack, `0 B` local, `0 B` spill, `0` `LDL`/`STL` across bench, `.o`, and `.so`), inline `Hamming(72,64)` SECDED + `B=1`/`B=16` DED pre-commit rollback, `Murmur3-fmix32` `IRIS`, `19/19` root `config.json` parity, and explicit CPU fallback guards (`--device cpu` required when CUDA is unavailable).

---

## Verified Evaluations & Honest Gate Disclosures

All GPU/CUDA/SASS benchmarks below are from the **author's local verification runs** on an `NVIDIA GeForce RTX 3080 Laptop GPU (8,192 MiB, sm_86)` backed by committed verification receipts ([docs/V3_VERDICT.json](docs/V3_VERDICT.json), [docs/V3_REPORT.md](docs/V3_REPORT.md), [docs/V2_VERDICT.json](docs/V2_VERDICT.json), and [docs/V2_REPORT.md](docs/V2_REPORT.md)); they have not yet been independently reproduced in CI (which reproduces all pure-CPU, C++20, 0-ULP parity, and hygiene suites).

### SiliQwen 3.0 Quality, Needle, & ARC-Easy Summary

| Configuration | KV BPW | `WT2` PPL (`L=2048`) | `GSM8K` NLL | Passkey (`N=40`) | `ARC-Easy` (`N=300`) |
|---|---:|---:|---:|---:|---:|
| Dense `BF16` (`bf16` KV) | `16.0000` | `9.708` | `1.3236` | `40/40 (100.0%)` | `77.00%` |
| `.slqw v2` + `bf16` KV | `16.0000` | `10.140` | `1.3303` | `40/40 (100.0%)` | `75.33%` |
| **SiliQwen 3.0 `h8_had163_3b3b`** | **`3.0625`** | **`10.847`** | **`1.3135`** | **`40/40 (100.0%)`** | **`75.00%`** |
| SiliQwen 3.0 `h8_had163_3b2b` | `2.5625` | `12.041` | `--` | `40/40 (100.0%)` | `70.67%` |
| SiliQwen 3.0 `v720_64b` | `4.0000` | `10.779` | `--` | `40/40 (100.0%)` | `75.33%` |
| Ablation (`k_bias_mode="none"`, `3b3b`) | `3.0625` | `26464.503` | `--` | `0/40 (0.0%)` | `--` |
| Ablation (`wrong k_bias`, `3b3b`) | `3.0625` | `64368.240` | `--` | `0/40 (0.0%)` | `--` |

### Throughput, Parity, & Energy Policy (`UNCONTROLLED_LAPTOP_NOT_CLAIMED`)

- **Throughput (`3b3b` vs. `bf16`):** `B=1, t=128`: `187.90 tok/s` vs. `203.01 tok/s`; `B=16, t=128`: `1,263.09 tok/s` vs. `1,434.90 tok/s`; `B=1, t=16384`: `45.28 tok/s` vs. `80.75 tok/s` (`1.78x` decode speed trade-off at `16K` for `5.22x` KV compression). Strict preregistered `190` / `1,300 tok/s` targets miss by `1.1%` / `2.8%`.
- **CUDA-vs-Python `.slqw` Parity (`3b3b`):** Held-out `16x64` NLL difference is within budget (`|dNLL| = 0.0327 <= 0.05`, last-step cosine `0.9766`), while `B=1` `min_cos = 0.9055` (`54/64` top-1) and `B=16` `min_cos = 0.9533` (`768/1024` top-1) miss strict `0.9995` / `0.99` thresholds due to U-1/FP32-vs-BF16 quantization boundary rounding.
- **SiliQwen 2.0 Baseline:** Reused `.slqw v2` weights (`U-1` `44.055 dB` mean SQNR across `28/28` layers, `96.1%` GSM8K loss erased, `203.89 tok/s` `B=1` / `1,430.17 tok/s` `B=16` with `bf16` KV); full tables in [docs/V2_REPORT.md](docs/V2_REPORT.md).
- **Energy & Power Policy:** Throughput and latency are uncontrolled mobile measurements (`thermal state, ambient temperature, fan curve, and dynamic power limits vary`). Laptop power, energy, and efficiency values are **not** published in this repository and are withheld until a controlled rerun.

---

## Installation & Verification

The core pure-Python package has **zero runtime dependencies** (`Python >= 3.11`). PyTorch/Transformers features are optional (`pip install -e ".[torch]"`).

```bash
# 1. Pure-CPU 3x -I isolated parity suites (V1 + V2 + V3, zero external deps, zero bare asserts)
python3 -I -B tests/test_siliqwen_cpu.py
python3 -I -O -B tests/test_siliqwen_cpu.py
python3 -I -B -W error tests/test_siliqwen_cpu.py

python3 -I -B tests/test_siliqwen_v2_cpu.py
python3 -I -O -B tests/test_siliqwen_v2_cpu.py
python3 -I -B -W error tests/test_siliqwen_v2_cpu.py

python3 -I -B tests/test_siliqwen_v3_cpu.py
python3 -I -O -B tests/test_siliqwen_v3_cpu.py
python3 -I -B -W error tests/test_siliqwen_v3_cpu.py

# 2. Portable C & C++20 reference and V2/V3 arena self-tests
make test-cpu && make clean

# 3. Bare-metal sm_86 <=48-reg / 0-spill SASS audits (requires local CUDA toolkit)
make v3-audit-sass && make v3-test-cpu && make clean
```

---

## Custom Infrastructure Stack & Source Repositories

| Stack Layer | Component | Role in SiliQwen | Public Repository |
| :--- | :--- | :--- | :--- |
| **Inference & Quantization Stack** | **SiliQwen** | `0-bpw k_bias`, `H_8 x Had.16.3` KV, `U-1`, `.slqw v2` verifier, & `sm_86` CUDA Graph engine | [`Moissanite-Labs/siliqwen`](https://github.com/Moissanite-Labs/siliqwen) |
| **Lattice Quantization & ECC** | **SiliQuant** | Extended Hamming `[16, 11, 4]` `A_16` + `Sloane Had.16.3` / `MXFP8` quantization toolkit | [`Moissanite-Labs/siliquant`](https://github.com/Moissanite-Labs/siliquant) |
| **Bare-Metal Silicon Kernels** | **SiliKernels** | Zero-spill Ampere `sm_86` `dp4a22` / `mma.m16n8k16` & `AVX-512` VBMI/VNNI kernels | [`Moissanite-Labs/silikernels`](https://github.com/Moissanite-Labs/silikernels) |
| **Verified Zero-Spill Compiler** | **HoloEmit** | Pure-`Init` `Lean 4.36.0` compiler for zero-spill `sm_86` PTX & `AVX-512` decoders | [`Moissanite-Labs/holoemit`](https://github.com/Moissanite-Labs/holoemit) |
| **Metrology & Runtime Telemetry** | **SiliSense** | Pure-stdlib silicon physics metrology & fault-canary telemetry | [`Moissanite-Labs/silisense`](https://github.com/Moissanite-Labs/silisense) |
| **Bounded Adaptation & Rollback** | **ML Weft / Weft-Loom** | Deterministic weight-space bounds & zero-drift rollback | [`Moissanite-Labs/weft`](https://github.com/Moissanite-Labs/weft) · [`Moissanite-Labs/weft-loom`](https://github.com/Moissanite-Labs/weft-loom) |
| **Workbench OS & Exoskeleton** | **ML-OS / Aletheion** | Research workbench OS & host hardware exoskeleton | [`Moissanite-Labs/ml-os`](https://github.com/Moissanite-Labs/ml-os) · [`Foundation-0/aletheion`](https://github.com/Foundation-0/aletheion) |
| **Verification & Audit Harness** | **Aletheia** | 3-mode `-I` parity, isolated verification, & leak/safety scanning | [`Foundation-0/aletheia`](https://github.com/Foundation-0/aletheia) |
| **Five-Layer Stack Blueprint** | **Siliconcordat** | Open L1–L5 stack specification | [`siliconcordat/.github`](https://github.com/siliconcordat/.github) |

---

## License & Upstream Attribution

- **Repository License:** Apache License 2.0 ([LICENSE](LICENSE)).
- **Upstream Model Attribution:** SiliQwen 3.0 and 2.0 derive from [`Qwen/Qwen2.5-1.5B-Instruct`](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct) (`SiliQwen 1.0` from [`Qwen/Qwen2.5-1.5B`](https://huggingface.co/Qwen/Qwen2.5-1.5B)) under the inherited **Apache License 2.0** — see [NOTICE_UPSTREAM_LICENSE.txt](NOTICE_UPSTREAM_LICENSE.txt).
