# Apple8 (M2 / M2 Ultra) Recipe Index

Verified hardware-interface recipes for `MTLGPUFamily::Apple8` (M2 / M2 Pro / M2 Max / M2 Ultra, `metal3` / `metal4`).

| Recipe | Purpose (one line) | Status |
| --- | --- | --- |
| [`simdgroup_half_mma`](simdgroup_half_mma.md) | Direct-lane-load half-operand `simdgroup_matrix` (`r64c64t128`), two-pass pre-tiled `q4_dequant_f16_tiled` + `f16_matmul_mma_tiled` (`18.39 TFLOPS`), `decode_m2` (`M=2..3`), `Q4`/`Q8` skinny `f16` (`n2_s8`/`ks4`/`n1_s4`/`fused2`/`fused3`), `E=512` `w2_qw_bf16_r8` MoE GEMV, `M=4..8` MLA `vup_gate` `_mma`, and AMX CPU co-prefill | ✅ Verified (`18.39 TFLOPS` tiled, `641 GB/s` Q8 `n2_s8`, `-14.3%` `w2_qw_bf16_r8`) |
