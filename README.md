# SiliQwen (`Moissanite-Labs/siliqwen`)

**SiliQwen 2.0** upgrades [`SiliQwen 1.0`](https://huggingface.co/ahrazzle/SiliQwen-1.0) to [`Qwen/Qwen2.5-1.5B-Instruct`](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct) (`28` layers, `151,936` vocab, tied embeddings) with **Sloane `Had.16.3` + Zero-Permutation Activation-Gram Error Feedback (`U-1`)**, boundary **`L0`/`L27` `MXFP8`** outlier protection (`8.25 bpw`), and a **`49`-kernel zero-spill bare-metal C++20/CUDA `sm_86` engine** (`<= 48` registers, `0 B` stack, `0 B` spill, `0` SASS `LDL`/`STL` across bench, `.o`, and `.so`).

- **GitHub Repository:** [https://github.com/Moissanite-Labs/siliqwen](https://github.com/Moissanite-Labs/siliqwen)
- **Hugging Face Flagship (V2):** [https://huggingface.co/ahrazzle/SiliQwen-2.0](https://huggingface.co/ahrazzle/SiliQwen-2.0) (`siliqwen_2.0_u1_mxfp8.slqw`, `912,714,688 B`, `4.7304 bpw` file / `4.7274 bpw` linear)
- **Prior Release (V1):** [https://huggingface.co/ahrazzle/SiliQwen-1.0](https://huggingface.co/ahrazzle/SiliQwen-1.0) (`siliquant-hf-v1`, `1,359,683,413 B`)
- **License:** Apache License 2.0 (inherited from `Qwen/Qwen2.5-1.5B-Instruct` and `Qwen/Qwen2.5-1.5B`; see [LICENSE](LICENSE) and [NOTICE_UPSTREAM_LICENSE.txt](NOTICE_UPSTREAM_LICENSE.txt))

---

## SiliQwen 2.0 Core Advances

* **Sloane `Had.16.3` + Zero-Permutation `ActGram-EF` (`U-1`) + `L0`/`L27` `MXFP8` (`+4.893 dB` SQNR, `96.1%` GSM8K Loss Erased):**
  * Interior layers `L1..L26` and tied `lm_head_g32` (`183` linears, `45,312,000` groups at `g=32`, `4.500 bpw`) use the pure-$\mathbb{Q}$ orthogonal Sloane `Had.16.3` transform (`rot_mode = 1`) paired with token-proportional `(0.9297, 0.0703)` activation-Gram Cholesky error feedback (`U-1`). Edge layers `L0` and `L27` (`14` linears, `2,924,544` groups at `g=32`, `8.25 bpw`) use `MXFP8` (`E4M3FN` + `UE8M0`).
  * Across all `28/28` layers at matched `4.500 bpw`, `U-1` raises mean Output SQNR from `39.163 dB` (`Block-H4`) / `39.277 dB` (`Had.16.3`) to **`44.055 dB`** (`+4.893 dB` vs. `Block-H4`, `+4.778 dB` vs. `Had.16.3`, `28/28` positive layers, `p = 0.00025`).
* **`203.89 tok/s` (`B=1`) & `1,430.17 tok/s` (`B=16`) Bare-Metal `sm_86` Engine (`kernels/siliqwen2_*`):**
  * Fuses exact `int32_t` 3-limb radix-128 **`dp4a22`** GEMVs (`B=1`) and `FP16`-split `mma.sync.aligned.m16n8k16` Tensor Core GEMMs (`B=16`) across `49/49` CUDA kernels strictly at `<= 48` registers (`0 B` stack, `0 B` local, `0 B` spill, `0` SASS `LDL`/`STL` verified on bench, `.o`, and `.so`; `compute-sanitizer --tool memcheck` `0` errors).
  * `B=1 (t=128)`: **`203.89 tok/s`** (`4.905 ms/tok`, `2.55x` vs. `SiliQwen 1.0` `79.84 tok/s`; `t=1024`: **`187.01 tok/s`**).
  * `B=16 (t=128)`: **`1,430.17 tok/s`** (`11.187 ms/step`).
* **Static `128K` / `B=16 @ 8K` Arena (`4,584.44 MiB`), `0 B` Dynamic Alloc, & Exact `.slqw v2` Parity:**
  * Fits `B=1 @ 128K` (`pos=32767` and `pos=131071` verified finite) and `B=16 @ 8K` inside `4,584.44 MiB` layout (`4,986.06 MiB` live `cudaMemGetInfo <= 5,939.20 MiB`), cleanly rejects `B=16 @ 128K` (`58,344.44 MiB`), and allocates `0 B` dynamically over `1,000` decode steps.
  * Direct `16 x 64` (`1,008`-token) held-out CUDA `--eval-nll` achieves **`3.0808`** vs. PyTorch `.slqw` **`3.0852`** (`|dNLL| = 0.0044 <= 0.05`, last-logit min `cos = 0.999426`); `64`-token `B=1` `cos = 0.999972` (`max_abs = 0.1429`), `B=16` `cos = 0.999971`, vs. Dense `BF16` `cos = 0.994237`.
* **Inline `Hamming(72, 64)` SECDED + Arbitrary-`(B, t)` DED Rollback + `Murmur3-fmix32` `IRIS`:**
  * Protects `U-1` 64-bit nibble words and `MXFP8` data + `UE8M0` scales in registers (`3/3` `B=1`, `4/4` `B=16`, `1/1` ECC, `1/1` MXFP8 data, and `1/1` MXFP8 scale SEC heals; `3/3` selftest DED traps; `1/1` `B=1 @ t=100` and `1/1` `B=16 @ t=5` live DED rollback traps), alongside 100%-coverage `255,950,400`-word device `IRIS` (`0x33c6ffad`), per-step `251,456`-word `IRIS` (`0xd38baf39`), and IEEE `CRC-32` (`header = 0x8df72e44`, `payload = 0x6ebcb007`) with `O_NOFOLLOW` + monotonic disjoint descriptor verification (`siliqwen/verify_v2.py`).

---

## Verified Evaluations & NVML Profile (`UNCONTROLLED_LAPTOP_NOT_CLAIMED`)

All V2 empirical benchmarks ran on an `NVIDIA GeForce RTX 3080 Laptop GPU (8,192 MiB, sm_86)` (`357.14 GB/s` D2D bidirectional ceiling, `provenance_tag = UNCONTROLLED_LAPTOP_NOT_CLAIMED`). See [docs/V2_REPORT.md](docs/V2_REPORT.md) and [docs/V2_VERDICT.json](docs/V2_VERDICT.json) for full tables.

### Held-Out NLL & Output SQNR (Disjoint Splits, `BOS = 151643`, Uniform Token-Weighted)

| Arm / Release | Mean SQNR (`4.5 bpw`) | `WT2 eval` NLL | `GSM8K eval` NLL | `Countdown eval` NLL | Artifact / Notes |
| :--- | :---: | :---: | :---: | :---: | :--- |
| Dense `BF16` (`Qwen2.5-1.5B-Instruct`) | `—` | `2.8024` | `1.3222` | `2.5467` | `3,087,467,144 B` |
| `Block-H4` (`4.500 bpw` anchor) | `39.163 dB` | `2.9899` | `1.4623` | `2.7924` | `4.500 bpw` baseline |
| `Sloane Had.16.3` (`4.500 bpw`) | `39.277 dB` | `2.9988` | `1.4441` | `2.5709` | Pure-`Q` verified |
| `U-1` (`Had.16.3 + ActGram-EF`, `4.500 bpw`) | **`44.055 dB`** | `2.8532` | `1.3287` | `2.5191` | `+4.893 dB` (`p = 0.00025`) |
| **`SiliQwen 2.0` (`U-1 + L0/L27 MXFP8`)** | **`44.055 dB`** (`L1..26`) | **`2.8495`** | **`1.3276`** | **`2.5043`** | `912,714,688 B` (`96.1%` GSM8K loss erased) |

### NVML Power & Energy (`100 Hz` `libnvidia-ml.so.1`)

| Workload / Regime | Graph Throughput | NVML Window (`tok/s`) | Avg Power (`W`) | Energy / Token (`J/tok`) | Efficiency (`tok/J`) | Run Energy (`Wh/run`) | Peak Temp (`°C`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `SiliQwen 1.0` `B=1` CUDA Graph | `79.84 tok/s` | `79.84` | `78.00` | `0.97827` | `1.022` | `0.10435` | `68 °C` |
| **`SiliQwen 2.0` `B=1` (`t=128`, `rot=1`)** | **`203.89 tok/s`** | `201.29` | **`71.46`** | **`0.3550`** | **`2.817`** | `0.030175` | `66 °C` |
| **`SiliQwen 2.0` `B=16` (`t=128`, `rot=1`)** | **`1,430.17 tok/s`** | `1,420.85` | **`79.93`** | **`0.0563`** | **`17.775`** | `0.033755` | `68 °C` |

> Energy readings are not guaranteed to be consistent due to uncontrollable variables (thermal state, ambient temperature, fan curve, and dynamic power limits).

### Honest Scope Limits

- **Static Weight-Payload `IRIS` + `CRC-32` vs. Dynamic `KV` Cache:** Static `Murmur3-fmix32` `IRIS` (`full = 0x33c6ffad`, `step = 0xd38baf39`) and full-payload IEEE `CRC-32` (`0x6ebcb007`) protect `U-1` `fp16` scales, `MXFP8` scales, quantized weights, norms/biases, and `inv_freq` (`100%` of `.slqw` arrays). Mutable runtime `BF16` KV cache (`d_p5`) is **not** covered by static `.slqw` `IRIS`/`CRC-32`; it is guarded by strict `0 <= pos < T_cap` bounds and arbitrary-`(B, t)` `kv_slot_snap_or_restore_sm86` DED rollback.
- **Stage-A NLL vs. End-to-End CUDA Parity:** Held-out `WT2`/`GSM8K`/`Countdown` NLL tables score PyTorch float/BF16 attention over the exact quantized `.slqw` weights, paired with direct `16 x 64` (`1,008`-token) CUDA `--eval-nll` parity (`3.0808` vs. `3.0852`, `|dNLL| = 0.0044`).
- **Experimental `SiliLoop` (`siliqwen/sililoop.py`):** Remains an experimental Stage-0 specification (`EXPERIMENTAL_STAGE0_SPEC`) with CPU/PyTorch synthetic checks only.

---

## Installation & Verification

The core pure-Python package has **zero runtime dependencies** (`Python >= 3.11`). PyTorch/Transformers features are optional (`pip install -e ".[torch]"`).

```bash
# 1. Pure-CPU 3x -I isolated parity suites (V1 + V2, zero external deps, zero bare asserts)
python3 -I -B tests/test_siliqwen_cpu.py
python3 -I -O -B tests/test_siliqwen_cpu.py
python3 -I -B -W error tests/test_siliqwen_cpu.py

python3 -I -B tests/test_siliqwen_v2_cpu.py
python3 -I -O -B tests/test_siliqwen_v2_cpu.py
python3 -I -B -W error tests/test_siliqwen_v2_cpu.py

# 2. Portable C & C++20 reference and V2 arena self-tests
make test-cpu && make clean

# 3. Bare-metal sm_86 49-kernel <=48-reg / 0-spill SASS audit (requires local CUDA toolkit)
make audit-sass && make v2-test-cpu && make clean
```

---

## Custom Infrastructure Stack & Source Repositories

| Stack Layer | Component | Role in SiliQwen 2.0 | Public Repository |
| :--- | :--- | :--- | :--- |
| **Inference & Quantization Stack** | **SiliQwen** | `U-1` (`Sloane Had.16.3 + ActGram-EF`), `.slqw v2` verifier, & `49`-kernel `sm_86` CUDA Graph engine | [`Moissanite-Labs/siliqwen`](https://github.com/Moissanite-Labs/siliqwen) |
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
- **Upstream Model Attribution:** SiliQwen 2.0 derives from [`Qwen/Qwen2.5-1.5B-Instruct`](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct) (`SiliQwen 1.0` from [`Qwen/Qwen2.5-1.5B`](https://huggingface.co/Qwen/Qwen2.5-1.5B)) under the inherited **Apache License 2.0** — see [NOTICE_UPSTREAM_LICENSE.txt](NOTICE_UPSTREAM_LICENSE.txt).
