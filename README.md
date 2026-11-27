# SiliQwen (`Moissanite-Labs/siliqwen`)

**SiliQwen 1.0** packages the `SiliQuant A_16-BlockH4` (`QuadLPT-SharedNorm` + `0`-syndrome Extended Hamming `[16, 11, 4]` SECDED) inference and zero-backprop adaptation stack for [`Qwen/Qwen2.5-1.5B`](https://huggingface.co/Qwen/Qwen2.5-1.5B).

- **GitHub Repository:** [https://github.com/Moissanite-Labs/siliqwen](https://github.com/Moissanite-Labs/siliqwen)
- **Hugging Face Model:** [https://huggingface.co/ahrazzle/SiliQwen-1.0](https://huggingface.co/ahrazzle/SiliQwen-1.0)
- **Release Gate Provenance:** Stage-1 local staging logged `stage1_upload_authorized = false` pending mandatory `SOP-11` external non-Claude verification prior to public upload.
- **License:** Apache License 2.0 (inherited from `Qwen/Qwen2.5-1.5B`; see [LICENSE](LICENSE) and [NOTICE_UPSTREAM_LICENSE.txt](NOTICE_UPSTREAM_LICENSE.txt))

---

## Core Components

- **SiliQuant `A_16-BlockH4` + `QuadLPT-SharedNorm` (`siliqwen/quant.py`, `siliqwen/modeling_siliquant.py`):**
  - Exact Extended Hamming `[16, 11, 4]` lattice decomposition `y = 2k + c` (`qham11` 11 info bits/block + `k_bits in {2, 3, 4}` + sparse CSR overflow `qov_*`), `0` SECDED syndrome errors, and dtype-immune integer bit-pattern scales (`scales_fp16_bits`, `colscale_fp32_bits`).
  - Deduplicates tied `lm_head.weight` when `tie_word_embeddings = true` (saving `466,747,392 B` / `445.13 MiB` on `Qwen2.5-1.5B`).
- **Gauge Group `G1..G4` (`siliqwen/gauges.py`):**
  - `RMSNorm <-> qkv/mlp` (`G1`, `G2`), half-split RoPE `q <-> k` pair scaling (`G3`), and `O(128)` Walsh-Hadamard + diagonal head scaling `v <-> o` (`G4`) keeping `o_proj` axis-aligned under `Block-H4`.
  - Algebraically exact in `FP32`/`FP64` when `norm_bf16_round=False` and `bias_bf16_round=False` (`< 1e-5` max logit diff); under `BF16` export rounding (`norm_bf16_round=True`, `bias_bf16_round=True`), `G1/G2` apply inverse-scale ratio compensation while `G3/G4` biases (`bq`/`bk`/`bv`) undergo bounded `BF16` rounding.
- **`L0/L27` `MXFP8` Edge-Cliff Protection (`siliqwen/mxfp8.py`, `SiliquantMXFP8Linear`):**
  - Keeps `L1..L26` (`182` linears) in `A_16 Block-H4` while storing residual-cliff layers `L0` and `L27` (`14` linears, `93,585,408` weights) in dtype-immune block-32 `MXFP8` (`E4M3FN` + `UE8M0`, `8.25 bpw`, `+0.1835 bpw` over `1.544B` params).
- **Exact `L0..L9` Frozen-Prefix Hoisting (`siliqwen/hoist.py`):**
  - Evaluates `embed + L0..L9` (`10/28 = 35.7%` layers) once per batch for zero-backprop ES rollouts (`0.0` hidden-state and logit drift, `1.5640x` single-step suffix speedup in `Track S182f`, `1.5688x` in `Track S182g`).
- **In-Loop `+0 B` `FT_PIWL` + `87K` Continuous Valves + `Plastic_PhiD_QMC` (`siliqwen/es_piwl.py`):**
  - Discrete Voronoi-gated `+0 B` sidecar updates repacked directly into `A_16` codeword buffers (`FTPiwlState`, surviving dequant cache clears) with `FP32` error-feedback, `87,040` native `BF16` continuous `RMSNorm` / `qkv.bias` valves on `L10..L26` (`ValveState`), `Plastic_PhiD_QMC` perturbations, `LOO-ROLL`, and `Protected FisherGate` QR nullspace projection.
- **FP16 Fail-Fast Speculative Runner (`siliqwen/specdec.py`):**
  - Two-stage `StaticCache` + zero-allocation replay `CUDAGraph` runner (`CudaGraphCausalRunner`, `run_fail_fast_speculative_decode`) truncating drafts early when `top1 - top2 < margin` and defaulting to `FP16` (10-bit mantissa) to prevent `BF16` 7-bit ULP tie-flips (`Track S171`).
- **`P223c` `0`-ULP Canonical Binary Reduction (`siliqwen/canonical_reduce.py`, `kernels/canonical_hoist_sm86.cuh`):**
  - Fixed-shape adjacent-pair (`buf[2i] + buf[2i+1]`) IEEE-754 `float32` binary reduction tree verified bit-for-bit (`0` ULP, `0xbe71fa60` golden vector in CI) across Python and C++20; `tree_reduce_128_sm86` mirrors the identical adjacent-pair structure, instantiates cleanly for `0`-spill verification under `nvcc -arch=sm_86` (`make check-zero-spill` when a local CUDA toolkit is installed; not run on GitHub CPU CI, and runtime CUDA execution requires `sm_86` hardware).
- **Experimental Opt-In `SiliLoop` (`siliqwen/sililoop.py`):**
  - *Experimental Stage-0 Spec (`EXPERIMENTAL_STAGE0_SPEC`):* Opt-in `L12..L18` (`7L`) `K in {1, 2, 3}` recurrence (`28L -> 35L / 42L` at `+0 B` bulk weights) with zero-initialized `BF16` rank-`16`/`32` `tanh` gates, `O(1)` 1-pass frame collapse, and contraction guards (`rho < (sqrt(5)-1)/2 ~= 0.6180`, `G_3(rho) <= 2`, step ratio `< 3/2`, cosine `>= 0.75`).
- **Reference C / C++20 / CUDA `sm_86` Kernels (`kernels/`):**
  - Standalone fixed-4-bit nibble-packed `A_16` + `Block-H4` reference GEMV kernels (`kernels/avx512_a16_blockh4.c` Intel AVX-512 VBMI/VNNI with portable scalar fallback, `kernels/sm86_a16_blockh4.cu` Ampere `sm_86` `dp4a`, plus `kernels/canonical_hoist_sm86.cuh`).
  - *Kernel vs Container Scope:* The two GEMV reference kernels operate on fixed-4-bit `[-8, 7]` nibble-packed `A_16` weights (`sm86_a16_blockh4.cu` uses group-32 scales) and are byte-identical to `ahrazzle/SiliQwen-1.0/kernels/`; the shipped `siliquant-hf-v1` archive unpacked by `modeling_siliquant.py` uses variable `qham11 + qquot (k_bits in {2, 3, 4}) + CSR` overflow with group-128 scales.

---

## Verified Held-Out Pareto Table & Honest Scope Limits (Law 4)

All empirical hardware measurements below were executed on an RTX 3080 Laptop GPU (`sm_86`, `8 GiB` VRAM) with `energy_power_status = UNCONTROLLED_LAPTOP_NOT_CLAIMED` (no energy or Joule-efficiency claims are made for SiliQwen).

### 1. Complete `SiliQwen 1.0` Pareto Progression (`Track S182f` / `EXP-Q79b` & `Track S182g` / `EXP-Q79c`)

| Variant / Pareto Point | WT2 NLL | WT2 PPL | GSM8K NLL | GSM8K Pass@1 | CD GT NLL | CD Pass@1 | Size / Invariants |
|---|---:|---:|---:|---:|---:|---:|---|
| `V0_Shipped_45bpw` (`4.5 bpw` `A_16` anchor) | 2.64225 | 14.0448 | 0.64160 | 7.81% | 0.53489 | 7.03% | `1,319,757,780 B` (`1.32 GB` / `1.23 GiB`), `0` SECDED |
| `V1_SuperBase_F1b` (`QuadLPT + G1..G4 + L0/L27 MXFP8`) | 2.63809 | 13.9864 | 0.62831 | 9.38% | 0.54155 | 6.25% | In-memory `F1b` base (`~1.36 GB` config prior to ES), `0` SECDED |
| `V2_F1b_L10_23_QO_16step` (`S182f`, seed `1753`) | 2.63621 | 13.9602 | 0.62775 | 6.25% | 0.53497 | 7.03% | `3`-seed CD mean `0.53866` |
| **`SiliQwen 1.0` (`V3_F1b_L10_26_QO_Valves_16step`, seed `1753`)** | **2.63750** | **13.9783** | **0.62318** | **9.38%** | **0.52415** | 5.47% | **`1,359,683,413 B` (`1.36 GB` / `1.27 GiB`), `5.4494` quantized-linear-only bpw (`~7.05` full-file bpw), `0` SECDED, `0.0` reload diff, `+0 B` sidecar, `0 B` backprop** |
| `S182g` `44`-step CD-pushed Pareto point (seed `1753`, `best_step=44`) | 2.64330 | 14.0595 | 0.62541 | 7.81% | **0.51340** | **7.03%** | `1,359,756,096 B` (`1.36 GB` / `1.27 GiB`), `5.4498` quantized-linear-only bpw, `0` SECDED, `0.0` reload diff, `+0 B` sidecar, `0 B` backprop |

- **Verified Structural & Hardware Receipts (`KG-V1 PASS`, `KG-V2 PASS`):**
  - Released `ahrazzle/SiliQwen-1.0` artifact (`V3` seed `1753`): `model.safetensors = 1,359,683,413 B` (tied `lm_head` omitted, saving `466,747,392 B`), `5.4494` quantized-linear-only bpw (`L1..26` `A_16` `5.2339 bpw` + `L0/27` `MXFP8` `8.25 bpw`; full-checkpoint ratio including `BF16` embeddings/norms/biases across `1,543,714,304` params is `~7.05 bpw`), `+0 B` sidecar, `0 B` backprop activations, `0` SECDED syndrome errors, `0.0` cold-reload Countdown NLL diff, `4,662.1 MiB` peak VRAM (`4,988.0 MiB` reserved), `526.1 s` GPU wall.
  - **Receipt Provenance Chain:** `S182f` `STAGE1_VERDICT.json` pinned `model.safetensors = 7b89e915890abe105433f7d9cb73ecdee641a6fc3ebcf73c0914be434205f699` and Stage-1 pre-release receipt SHA-256 `740a79af2da7ec4b226fd7b1608ba59931bf1c4804a6ef1949ad53ed460cce7f`; the shipped HF bundle receipt extends `file_sha256` to include full `LICENSE`, synced HF modules/kernels, refreshed READMEs, and `SHA256SUMS` while keeping the identical `model.safetensors` (`7b89e915...`).
  - `L0..L9` exact prefix hoist: `0.0` hidden-state and logit diff, `1.5640x` single-step suffix speedup in `S182f` (`1.5688x` in `S182g`; `Track S180c` / `EXP-Q74e` `2P=16` rollout benchmark: `1.4915x`, exact `1.49145x`).
  - `V3` (`16` updates, `N_PAIRS=5`) improved Countdown GT NLL across `3/3` seeds (`mean 0.52614`: `0.52580` / `0.52848` / `0.52415`, `best_step = 16/16`), GSM8K Gold NLL (`-0.01842` sel, `-0.01709` mean vs `V0`), and WT2 NLL (`-0.00475` sel, `-0.00437` mean vs `V0`).
- **Honest `KG-V3` / `KG-P3` Scope Limits & Failure Modes:**
  - `Track S182f` (`EXP-Q79b`) recorded `overall_stage1_verdict = FAIL` strictly because its preregistered Countdown target (`cd_gt_nll <= 0.45`) was not reached in `16` updates (`0.52415 > 0.45`, and Countdown `Pass@1` was `5.47%` vs `V0` `7.03%`).
  - `Track S182g` (`EXP-Q79c`) restored `G1..G4` lattice-scale covariance (`g_n in [4.7814, 10.0]`) over `48` steps (`2` seeds, `484.9 s` GPU wall, `4,666.4 MiB` peak VRAM) and pushed Countdown to `0.51340` GT NLL / `7.03%` Pass@1 at `best_step = 44` (`2`-seed mean `0.52229`), trading `+0.0812` WT2 PPL (`14.0595`) and `+0.00223` GSM8K NLL (`0.62541`) relative to `V3 s1753`. `S182g` recorded `PARTIAL_PROMOTE_SELECTIVE` (`KG-P1 PASS`, `KG-P2 PASS`, `KG-P3 FAIL` on `cd_nll <= 0.49`, `Pass@1 >= 9.38%`, `wt2_ppl <= 14.02`). Accordingly, **`ahrazzle/SiliQwen-1.0` ships `V3 s1753`** as the balanced Pareto flagship, while `S182g` is reported above as the CD-pushed frontier point.
  - Because `qham11` stores the `11` systematic Extended Hamming bits and reconstructs the `5` parity bits algebraically, `verify_syndrome=True` enforces codec/lattice consistency while end-to-end payload tamper integrity across `qquot`, `qham11`, and scales is enforced by `siliquant_verification_receipt.json` SHA-256 and `SHA256SUMS`.

### 2. FP16 Fail-Fast Speculative Decoding (`Track S171` / `EXP-Q61b`, `0.5B-A16 -> 1.5B-A16`)

- **`SiliQuant A_16` (`FP16`, `failfast_k6_m2p0`):** **`97.98 tok/s`** vs `77.18 tok/s` target-only (**`1.2695x`** decode speedup, `1.249x` E2E), **`512/512 = 100.0%`** bit-exact across `8/8` held-out prompts (`alpha = 0.7632`), `5.079 GiB` peak alloc (`5.387 GiB` reserved).
- **Honest `S171` Scope Limits:** `BF16` compute suffered 7-bit mantissa 1-ULP tie-flips (`43.16%` exact match on `SiliQuant A_16` `BF16`, `KILL_FALSIFIED`); dense `FP16` reached only `1.0834x` (`< 1.25x` gate); fixed `k in {2, 4, 6}` failed both `1.25x` and `100%` exactness under `FP16`.

### 3. Experimental `SiliLoop` Scope Boundary (`Track S182d` / `KG-3WAY`)

- `siliqwen.sililoop` is an **experimental Stage-0 module** (`EXPERIMENTAL_STAGE0_SPEC`) verified with pure-CPU/PyTorch synthetic zero-init, contraction-guard, and `O(1)` frame-collapse tests; live `Qwen2.5-1.5B` GPU `SiliLoop` benchmarks have **not** been run yet.
- Depth-looping `L12..L18` (`K = 1..3`) multiplies iterative compute at `+0 B` bulk weights (`+28.0 MiB/pass` KV @ `T=4096`) and **never** increases conditional MoE parametric capacity (it does not replicate `26.39B` `128`-expert knowledge).

---

## Installation & Verification

The core pure-Python package has **zero runtime dependencies** (`Python >= 3.11`). PyTorch/Transformers features are optional (`pip install -e ".[torch]"`).

```bash
# 1. Pure-CPU 3x -I isolated R4 parity suite (zero external deps, zero bare asserts)
python3 -I -B tests/test_siliqwen_cpu.py
python3 -I -O -B tests/test_siliqwen_cpu.py
python3 -I -B -W error tests/test_siliqwen_cpu.py

# 2. Optional synthetic PyTorch CPU parity suite (when [torch] extra is installed)
CUDA_VISIBLE_DEVICES="" python3 -I -B tests/test_siliqwen_torch.py

# 3. Optional portable C & C++20 canonical reduction self-tests
make test-cpu
```

---

## Custom Infrastructure Stack & Source Repositories

| Stack Layer | Component | Role in SiliQwen 1.0 | Public Repository |
| :--- | :--- | :--- | :--- |
| **Inference & ES Stack** | **SiliQwen** | `A_16-BlockH4`, `G1..G4`, `MXFP8` cliff protection, `L0..9` hoist, `+0 B` `FT_PIWL`, `S171` SpecDec, `P223c`, `SiliLoop` | [`Moissanite-Labs/siliqwen`](https://github.com/Moissanite-Labs/siliqwen) |
| **Lattice Quantization & ECC** | **SiliQuant** | Extended Hamming `[16, 11, 4]` `A_16` + `BlockH4` quantization & `siliquant-hf-v1` format | [`Moissanite-Labs/siliquant`](https://github.com/Moissanite-Labs/siliquant) |
| **Bare-Metal Silicon Kernels** | **SiliKernels** | Zero-spill Ampere `sm_86` `dp4a` CUDA & Intel `AVX-512` VBMI/VNNI C11 kernels | [`Moissanite-Labs/silikernels`](https://github.com/Moissanite-Labs/silikernels) |
| **Verified Zero-Spill Compiler** | **HoloEmit** | Pure-`Init` `Lean 4.36.0` compiler for zero-spill `sm_86` PTX & `AVX-512` `[16, 11, 4]` decoders | [`Moissanite-Labs/holoemit`](https://github.com/Moissanite-Labs/holoemit) |
| **Metrology & Runtime Telemetry** | **SiliSense** | Pure-stdlib silicon physics metrology & fault-canary telemetry | [`Moissanite-Labs/silisense`](https://github.com/Moissanite-Labs/silisense) |
| **Bounded Adaptation & Rollback** | **ML Weft / Weft-Loom** | Deterministic weight-space bounds & zero-drift rollback | [`Moissanite-Labs/weft`](https://github.com/Moissanite-Labs/weft) · [`Moissanite-Labs/weft-loom`](https://github.com/Moissanite-Labs/weft-loom) |
| **Workbench OS & Exoskeleton** | **ML-OS / Aletheion** | Research workbench OS & host hardware exoskeleton | [`Moissanite-Labs/ml-os`](https://github.com/Moissanite-Labs/ml-os) · [`Foundation-0/aletheion`](https://github.com/Foundation-0/aletheion) |
| **Verification & Audit Harness** | **Aletheia** | 3-mode `-I` parity, R1–R5 gates, & leak/safety scanning (`audit-check`) | [`Foundation-0/aletheia`](https://github.com/Foundation-0/aletheia) |
| **Five-Layer Stack Blueprint** | **Siliconcordat** | Open L1–L5 stack specification | [`siliconcordat/.github`](https://github.com/siliconcordat/.github) |

---

## License & Upstream Attribution

- **Repository License:** Apache License 2.0 ([LICENSE](LICENSE)).
- **Upstream Model Attribution:** SiliQwen 1.0 derives from [`Qwen/Qwen2.5-1.5B`](https://huggingface.co/Qwen/Qwen2.5-1.5B) under the inherited **Apache License 2.0** — see [NOTICE_UPSTREAM_LICENSE.txt](NOTICE_UPSTREAM_LICENSE.txt).
