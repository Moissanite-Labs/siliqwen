# SiliQwen (`Moissanite-Labs/siliqwen`)

**SiliQwen 1.0** packages the `SiliQuant A_16-BlockH4` (`QuadLPT-SharedNorm` + `0`-syndrome Extended Hamming `[16, 11, 4]` SECDED) inference & zero-backprop adaptation stack for `Qwen/Qwen2.5-1.5B` (target HF artifact: [`ahrazzle/SiliQwen-1.0`](https://huggingface.co/ahrazzle/SiliQwen-1.0)).

> **Release Status (Aletheia Law 4 Disclosure):** This repository is staged locally pending final `SiliQwen 1.0` convergence benchmarks and independent non-Claude external audit. Remote GitHub/Hugging Face uploads remain disabled (`upload_authorized = false`).

---

## Core Components

- **SiliQuant `A_16-BlockH4` + `QuadLPT-SharedNorm` (`siliqwen/quant.py`, `siliqwen/modeling_siliquant.py`):**
  - Exact Extended Hamming `[16, 11, 4]` lattice decomposition `y = 2k + c` (`qham11` 11 info bits/block + `k_bits in {2, 3, 4}` + sparse CSR overflow `qov_*`), `0` SECDED syndrome errors, and dtype-immune integer bit-pattern scales (`scales_fp16_bits`, `colscale_fp32_bits`).
  - Deduplicates tied `lm_head.weight` when `tie_word_embeddings = true` (saving `466,747,392 B` / `445.13 MiB` on `Qwen2.5-1.5B`).
- **Zero-Drift Gauge Group `G1..G4` (`siliqwen/gauges.py`):**
  - Exact `RMSNorm <-> qkv/mlp` (`G1`, `G2`), half-split RoPE `q <-> k` pair scaling (`G3`), and `O(128)` Walsh–Hadamard + diagonal head scaling `v <-> o` (`G4`) keeping `o_proj` axis-aligned under `Block-H4`.
- **`L0/L27` `MXFP8` Edge-Cliff Protection (`siliqwen/mxfp8.py`, `SiliquantMXFP8Linear`):**
  - Keeps `L1..L26` (`182` linears) in `A_16 Block-H4` while storing residual-cliff layers `L0` and `L27` (`14` linears, `93,585,408` weights) in dtype-immune block-32 `MXFP8` (`E4M3FN` + `UE8M0`, `8.25 bpw`, `+0.1835 bpw` over `1.544B` params).
- **Exact `L0..L9` Frozen-Prefix Hoisting (`siliqwen/hoist.py`):**
  - Evaluates `embed + L0..L9` (`10/28 = 35.7%` layers) once per batch for zero-backprop ES rollouts (`0.0` hidden-state and logit drift, `1.5640x` measured suffix speedup in `Track S182f`).
- **In-Loop `+0 B` `FT_PIWL` + `87K` Continuous Valves + `Plastic_PhiD_QMC` (`siliqwen/es_piwl.py`):**
  - Discrete Voronoi-gated `+0 B` sidecar updates directly inside `A_16` codewords with FP32 error-feedback (`FTPiwlState`), `87,040` native `BF16` continuous `RMSNorm` / `qkv.bias` valves on `L10..L26` (`ValveState`), `Plastic_PhiD_QMC` quasi-Monte-Carlo perturbations, `LOO-ROLL`, and `Protected FisherGate` QR nullspace projection.
- **FP16 Fail-Fast Speculative Runner (`siliqwen/specdec.py`):**
  - Two-stage `StaticCache` + `CUDAGraph` runner (`CudaGraphCausalRunner`, `run_fail_fast_speculative_decode`) truncating drafts early when `top1 - top2 < margin` and defaulting to `FP16` (10-bit mantissa) to prevent `BF16` 7-bit ULP tie-flips (`Track S171`).
- **`P223c` `0`-ULP Canonical Binary Reduction (`siliqwen/canonical_reduce.py`, `kernels/canonical_hoist_sm86.cuh`):**
  - Fixed-shape padded pairwise IEEE-754 `float32` binary reduction tree matching across Python, C++20, and CUDA at `0` ULP drift.
- **Experimental Opt-In `SiliLoop` (`siliqwen/sililoop.py`):**
  - *Experimental Stage-0 Spec (`EXPERIMENTAL_STAGE0_SPEC`):* Opt-in `L12..L18` (`7L`) `K in {1, 2, 3}` recurrence (`28L -> 35L / 42L` at `+0 B` bulk weights) with zero-initialized `BF16` rank-`16`/`32` `tanh` gates, `O(1)` 1-pass frame collapse, and contraction guards (`rho < (sqrt(5)-1)/2 ~= 0.6180`, `G_3(rho) <= 2`, step ratio `< 3/2`, cosine `>= 0.75`).
- **Optional C / C++20 / CUDA `sm_86` Kernels (`kernels/`):**
  - Reference Intel `AVX-512` VBMI/VNNI (`kernels/avx512_a16_blockh4.c` with portable scalar fallback), Ampere `sm_86` `dp4a.s32.s32` (`kernels/sm86_a16_blockh4.cu`), and `P223c` C++20/CUDA header (`kernels/canonical_hoist_sm86.cuh`).

---

## Observed Benchmarks & Honest Scope Limits (Law 4)

All empirical hardware measurements below were executed on an RTX 3080 Laptop GPU (`sm_86`, `8 GiB` VRAM) with `energy_power_status = UNCONTROLLED_LAPTOP_NOT_CLAIMED` (no energy-efficiency claims are made for SiliQwen).

### 1. SiliQwen 1.0 Stage-1 (`Track S182f` / `EXP-Q79b`, `16` ES Updates, `N_PAIRS=5`, `3` Seeds)

| Configuration | CD GT NLL | CD Pass@1 | GSM8K Gold NLL | GSM8K Pass@1 | WT2 NLL | WT2 PPL |
|---|---:|---:|---:|---:|---:|---:|
| `V0_Shipped_45bpw` (4.5 bpw `A_16` anchor) | 0.53489 | 7.03% | 0.64160 | 7.81% | 2.64225 | 14.0448 |
| `V1_SuperBase_F1b` (`QuadLPT + G1..G4 + L0/L27 MXFP8`) | 0.54155 | 6.25% | 0.62831 | 9.38% | 2.63809 | **13.9864** |
| `V2_F1b_L10_23_QO_16step` (selected seed `1753`) | 0.53497 | 7.03% | 0.62775 | 6.25% | 2.63621 | **13.9602** |
| **`V3_F1b_L10_26_QO_Valves_16step` (selected seed `1753`)** | **0.52415** | 5.47% | **0.62318** | **9.38%** | **2.63750** | **13.9783** |

- **Verified Structural Invariants (`KG-V1 PASS`, `KG-V2 PASS`):**
  - Staged `model.safetensors`: `1,359,683,413 B` (tied `lm_head` omitted, `effective_packed_bpw = 5.4494`, `a16_l1_26_bpw = 5.2339`), `+0 B` sidecar, `0 B` backprop activations, `0` SECDED syndromes, `0.0` cold-reload NLL diff, `4,662.1 MiB` peak VRAM (`4,988.0 MiB` reserved), `526.1 s` GPU wall.
  - `L0..L9` exact prefix hoist: `0.0` hidden-state and logit diff, `1.5640x` single-step speedup (`Track S180c` `2P=16` rollout benchmark: `1.4915x`).
- **Honest `KG-V3` Scope Limit:** `Track S182f` logged `overall_stage1_verdict = FAIL` strictly because its preregistered Countdown target (`cd_gt_nll <= 0.45`) was not reached in `16` updates (`0.52415 > 0.45`, and Countdown `Pass@1` was `5.47%` vs `V0` `7.03%`), even though `V3` improved Countdown NLL across `3/3` seeds (`mean 0.52614`), GSM8K NLL (`-0.01842`), and WT2 NLL (`-0.00475`) simultaneously with `best_step = 16/16`. Extended `48`-step convergence and non-Claude external audits are separate follow-ups.

### 2. FP16 Fail-Fast Speculative Decoding (`Track S171` / `EXP-Q61b`, `0.5B-A16 -> 1.5B-A16`)

- **`SiliQuant A_16` (`FP16`, `failfast_k6_m2p0`):** **`97.98 tok/s`** vs `77.18 tok/s` target-only (**`1.2695x`** decode speedup, `1.249x` E2E), **`512/512 = 100.0%`** bit-exact across `8/8` held-out prompts (`alpha = 0.7632`), `5.079 GiB` peak alloc.
- **Honest `S171` Scope Limits:** `BF16` compute suffered 7-bit mantissa 1-ULP tie-flips (`43.2%` exact match on `SiliQuant A_16` `BF16`, `KILL_FALSIFIED`); dense `FP16` reached only `1.0834x` (`< 1.25x` gate); fixed `k in {2, 4, 6}` failed both `1.25x` and `100%` exactness under `FP16`.

### 3. Experimental `SiliLoop` Scope Boundary (`Track S182d` / `KG-3WAY`)

- `siliqwen.sililoop` is currently an **experimental Stage-0 module** verified with pure-CPU/PyTorch synthetic zero-init, contraction-guard, and `O(1)` frame-collapse tests; live `Qwen2.5-1.5B` GPU `SiliLoop` benchmarks have **not** been run yet.
- Depth-looping `L12..L18` (`K = 1..3`) multiplies iterative compute at `+0 B` bulk weights (`+28.0 MiB/pass` KV @ `T=4096`) and **never** increases conditional MoE parametric capacity (e.g., it does not replicate `26.39B` `128`-expert knowledge).

---

## Installation & Verification

The core pure-Python package has **zero runtime dependencies** (`Python >= 3.11`). PyTorch/Transformers features are optional (`pip install -e ".[torch]"`).

```bash
# 1. Pure-CPU 3x -I isolated R4 parity suite (zero external deps, zero bare asserts)
python3 -I -B tests/test_siliqwen_cpu.py
python3 -I -O -B tests/test_siliqwen_cpu.py
python3 -I -B -W error tests/test_siliqwen_cpu.py

# 2. Optional synthetic PyTorch CPU parity suite (when [torch] extra is installed)
CUDA_VISIBLE_DEVICES="" python -I -B tests/test_siliqwen_torch.py

# 3. Optional portable C & C++20 canonical reduction self-tests
make test-cpu
```

---

## License & Upstream Attribution

- **Repository License:** Apache License 2.0 ([LICENSE](LICENSE)).
- **Upstream Model Attribution:** SiliQwen 1.0 derives from [`Qwen/Qwen2.5-1.5B`](https://huggingface.co/Qwen/Qwen2.5-1.5B) under the inherited **Apache License 2.0** — see [NOTICE_UPSTREAM_LICENSE.txt](NOTICE_UPSTREAM_LICENSE.txt).
