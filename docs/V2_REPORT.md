# SiliQwen 2.0 Verification Report (`Qwen2.5-1.5B-Instruct` + `U-1` + `L0/L27 MXFP8`)

- **Model:** `Qwen/Qwen2.5-1.5B-Instruct` (`989aa7980e4cf806f80c7fef2b1adb7bc71aa306`)
- **PREREG SHA-256:** `e6646616f2d8865d4085cc2abadbf81f6f57b858c2ac1f11ee6048ba00a1027f`
- **Decision:** `PROMOTE_U1` (`overall_pass=True`)
- **Verification Gates:** `quality_sqnr_nll_pass=True`, `runtime_sass_parity_fault_pass=True`
- **Packed `.slqw v2`:** `siliqwen_2.0_u1_mxfp8.slqw` (`912,714,688 B`, `sha256=b3746ebdf3a2bc68...`, `effective_linear_bpw=4.7274`, `effective_slqw_bpw=4.7304`)

## Quality: Matched `4.500 bpw` + `SiliQwen 2.0` (`U-1 + L0/L27 MXFP8`)
- **Layer-wise Mean Output SQNR (`28/28` layers, `4.500 bpw`):** Arm A (`Block-H4`) = `39.163 dB`, Arm B (`Had.16.3`) = `39.277 dB`, Arm C (`U-1`) = `44.055 dB`
- **Paired Deltas:** `C - A = +4.893 dB` (`28/28`, `p=0.00025`), `C - B = +4.778 dB` (`28/28`, `p=0.00025`)
- **Stage-A Eval Scope:** Held-out NLLs below score PyTorch float/BF16 attention over the exact quantized `.slqw` weights (`W_emb`/`lm_head` + `L0..L27`); ActGram weighting uses exact calibration token counts `(0.9297, 0.0703)` (`ef_clamp_sat_rate=0.000012`).
- **Held-out WT2 Eval NLL (`12240` tok):** Ref BF16 `2.8024`, A `2.9899`, B `2.9988`, C `2.8532`, SiliQwen 2.0 `2.8495`
- **Held-out GSM8K Eval NLL (`11574` tok):** Ref BF16 `1.3222`, A `1.4623`, B `1.4441`, C `1.3287`, SiliQwen 2.0 `1.3276`
- **Held-out Countdown Eval NLL (`1794` tok):** Ref BF16 `2.5467`, A `2.7924`, B `2.5709`, C `2.5191`, SiliQwen 2.0 `2.5043`

## Runtime: Bare-Metal `sm_86` Throughput, NVML Energy, SASS & Fault Tolerance
- **Provenance:** `UNCONTROLLED_LAPTOP_NOT_CLAIMED` — Energy readings are not guaranteed to be consistent due to uncontrollable variables (thermal state, ambient temperature, fan curve, and dynamic power limits).
- **SASS Audit (`bench` / `.o` / `.so`):** `bench=49@48r`, `obj=49@48r`, `so=49@48r` (`0 B` stack/spill, `0` LDL/STL)
- **CUDA Graph `B=1, t=128` (`rot=1`):** `203.89 tok/s` (`4.905 ms`, vs `SiliQwen-1.0 79.84 tok/s`); NVML window `201.29 tok/s`, `71.46 W`, `0.3550 J/tok` (vs `0.97827 J/tok`), `2.817 tok/J`, `0.030175 Wh`, `peak=66 C` (`152@100.0 Hz`)
- **CUDA Graph `B=16, t=128` (`rot=1`):** `1430.17 tok/s` (`11.187 ms`); NVML window `1420.85 tok/s`, `79.93 W`, `0.0563 J/tok`, `17.775 tok/J`, `peak=68 C` (`152@100.0 Hz`)
- **CUDA-vs-PyTorch Parity (`prompt_len=64`, `heldout_tok=1008`):** `B=1 cos=0.999972` (`max_abs=1.4290e-01`), `B=16 cos=0.999971`, `vs BF16 cos=0.994237`; CUDA binary NLL `3.0808` vs PyTorch `.slqw` `3.0852` (`|dNLL|=0.0044`, `last_cos=0.999426`)
- **Static Arena Envelope (`<= 5939.20 MiB`):** `B=1 @ 128K` live `4986.06 MiB` (`layout=4584.44 MiB`), `B=16 @ 8K` `layout=4584.44 MiB`, `B=16 @ 128K` rejected=`True`, `dyn_vram=0 B`
- **SECDED(72,64) + Murmur3-fmix32 IRIS (`step=251,456` / `full=255,950,400` words):** Scope = inline non-scrubbing register SEC on U-1 64b nibble words + MXFP8 data & `ue8m0` scales (U-1 `fp16` scales, MXFP8 scales, norms/biases, & `inv_freq` protected by static IRIS+CRC32; runtime KV protected by `pos` bounds + DED rollback); `b1_sec=3/3`, `b16_sec=4/4`, `ecc_sec=1/1`, `selftest_ded=3/3`, `loaded_rb=(B1:1/1, B16:1/1)`, `iris_step_trap=1/1`, `iris_full_trap=1/1`, `mxfp8=(data:1/1, scale:1/1)`, `bos_trap=1/1`, `pos_oob=1/1`, `live_sec=0`, `live_ded=0`
