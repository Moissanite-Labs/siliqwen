# SiliQwen 3.0 Verification Report (`Qwen2.5-1.5B-Instruct` + `0-bpw k_bias` + `H_8 x Had.16.3`)

- **Model & Hugging Face Release:** [`ahrazzle/SiliQwen-3.0`](https://huggingface.co/ahrazzle/SiliQwen-3.0) (`Qwen/Qwen2.5-1.5B-Instruct`, revision `989aa7980e4cf806f80c7fef2b1adb7bc71aa306`)
- **Reused `.slqw v2` Weight Container:** `siliqwen_2.0_u1_mxfp8.slqw` (`912,714,688 B`, SHA-256 `b3746ebdf3a2bc6849373938b5a1e354e10d192b60a210deb95838d3ef3a0564`, `0.0s` repack)
- **Root `config.json` Parity Guard:** `PASS` (`19/19` upstream fields exact-matched, including `rope_theta: 1000000.0`, `max_position_embeddings: 32768`, `eos_token_id: 151645`, `tie_word_embeddings: true`)
- **Verification Receipt:** [docs/V3_VERDICT.json](V3_VERDICT.json) (author's local `NVIDIA GeForce RTX 3080 Laptop GPU (8192 MiB, sm_86)` run; decision `HONEST_PARTIAL_KILL_GATE_DISCLOSURE`)

## Quality, Passkey NIAH, & ARC-Easy (`0-bpw k_bias` + `H_8 x Had.16.3` / `V720-64B`)

| Arm | KV BPW | `WT2` PPL (`L=2048`) | `GSM8K` NLL | Passkey (`N=40`) | `ARC-Easy` (`N=300`) |
|---|---:|---:|---:|---:|---:|
| Dense BF16 (`bf16` KV) | `16.0000` | `9.708` | `1.3236` | `40/40 (100.0%)` | `77.00%` |
| `.slqw v2` + `bf16` KV | `16.0000` | `10.140` | `1.3303` | `40/40 (100.0%)` | `75.33%` |
| **`h8_had163_3b3b`** | **`3.0625`** | **`10.847`** | **`1.3135`** | **`40/40 (100.0%)`** | **`75.00%`** |
| `h8_had163_3b2b` | `2.5625` | `12.041` | `--` | `40/40 (100.0%)` | `70.67%` |
| `v720_64b` | `4.0000` | `10.779` | `--` | `40/40 (100.0%)` | `75.33%` |
| Causal Ablation (`k_bias_mode="none"`, `3b3b`) | `3.0625` | `26464.503` | `--` | `0/40 (0.0%)` | `--` |
| Causal Ablation (`wrong k_bias`, `3b3b`) | `3.0625` | `64368.240` | `--` | `0/40 (0.0%)` | `--` |

## Runtime, Static Arena, SASS, & Honest Gate Disclosures

- **SASS Audit (`bench` / `.o` / `.so`, `62` `sm_86` kernels each):** `<= 48` registers (`ptx_max_reg=48`, `cuobj_max_reg=48`), `0 B` stack, `0 B` local, `0 B` spill, `0` `LDL`/`STL`.
- **Static Arena (`0 B` dynamic alloc over `1,000` decode steps):**
  - `B=1 @ 128K` (`3b3b`): `1686.44 MiB` layout (`2076.06 MiB` live VRAM), `pos=32767` & `pos=131071` verified, `pos=131072` trapped.
  - `B=16 @ 32K` (`3b3b`): `3744.44 MiB` layout (`4134.06 MiB` live VRAM), live `pos=32767` verified; `B=16 @ 128K` rejected pre-allocation.
- **Throughput (`B=1`/`B=16`, `t=128` & `t=16384`):**
  - `3b3b`: `187.90 tok/s` (`B=1, t=128`) vs `203.01 tok/s` (`bf16`), `1263.09 tok/s` (`B=16, t=128`) vs `1434.90 tok/s` (`bf16`), and `45.28 tok/s` (`B=1, t=16384`) vs `80.75 tok/s` (`bf16`, `1.78x` decode speed trade-off for `5.22x` KV compression).
  - Strict preregistered throughput targets (`190` / `1300 tok/s`) and tight CUDA-vs-Python logit-cosine targets (`0.9055` B=1, `0.9533` B=16 vs `0.9995`; `16x64 |dNLL| = 0.032682 <= 0.05`, `last_cos = 0.976616` vs `0.999`) miss cleanly and are disclosed verbatim.
- **Provenance & Energy Policy (`UNCONTROLLED_LAPTOP_NOT_CLAIMED`):** Throughput and latency are uncontrolled mobile measurements. Laptop power, energy, and efficiency values are withheld from this GitHub repository until a controlled rerun; energy readings are not guaranteed to be consistent due to uncontrollable variables (thermal state, ambient temperature, fan curve, and dynamic power limits).
