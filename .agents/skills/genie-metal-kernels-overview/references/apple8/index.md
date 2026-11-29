# Apple8 (M2 / M2 Ultra) Recipe Index

Verified hardware-interface recipes for `MTLGPUFamily::Apple8` (M2 / M2 Pro / M2 Max / M2 Ultra, `metal3` / `metal4`).

| Recipe | Purpose (one line) | Status |
| --- | --- | --- |
| [`simdgroup_half_mma`](simdgroup_half_mma.md) | Direct-lane-load half-operand `simdgroup_matrix` (`r64c64t128`), two-pass pre-tiled `q4_dequant_f16_tiled` + `f16_matmul_mma_tiled` (`18.39 TFLOPS`), `decode_m2` (`M=2..3`), `ks4` skinny HMMA (`M=4..8`), self-calibrated AMX CPU co-prefill, and `M=7..8` E=512 MoE MMA refutation | ✅ Verified (`18.39 TFLOPS` tiled, `318.4 / 324.1 tok/s` 64L 2048-tok prefill) |
