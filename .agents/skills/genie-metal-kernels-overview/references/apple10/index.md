# Apple10 (M5 / M5 Max, Metal 4) Recipe Index

Verified hardware-interface recipes for `MTLGPUFamily::Apple10` + `MTLGPUFamily::Metal4` (M5 / M5 Pro / M5 Max / M5 Ultra Neural Accelerators & `mpp::tensor_ops`).

| Recipe | Purpose (one line) | Status |
| --- | --- | --- |
| [`metal4_tensor_ops_fp16`](metal4_tensor_ops_fp16.md) | Metal 4 `mpp::tensor_ops::matmul2d` FP16/BF16 Q4/Q5/Q6/Q8/BF16 prefill (`TENSOR_K=64`, fused epilogues + Split-K + `8 KiB` staged `m48`/`m64`, `q6_matmul_tensor_split5`, mixed `half × bfloat`), zero-SRAM `m32`, causal paged BF16 attention (`bq16`), `gdn_scan_prefill_f32_d128`, `attn_relpos_tensor_hd128`, & direct-DMA `bfloat` Split-KV `attn_relpos_paged_{tree_,}tensor_gqa_split_hd128` | ✅ Verified (`58.8 TFLOPS` Q4F16, `3.42–4.62×` paged BF16 attn, `-32.4%` Split-KV RelPos verify, `2.99×` GDN scan, `100.0%` parity) |
| [`metal4_w4a8_int8`](metal4_w4a8_int8.md) | Zero-staging Metal 4 `int8 × int8 → int32` (`16×32×16`) dense W4A8 (`128×32`), 4-bucket `{128,64,32,16}` Grouped MoE W4A8 (`1.541 ms/L`), & 2-group pipelined `m64` verify + SDK/codegen gotchas | ✅ Verified (`75.33 TFLOPS` dense, `74.0 ms/48L` MoE, `200.1 tok/s` `8×` verify) |
| [`metal4_w4a8_repacked`](metal4_w4a8_repacked.md) | Load-time `512 B` MXU-repacked `Q4G64`/`Q4G32` W4A8 (`32×32×32` DMA `M128`, `M16Sk8`/`M32Sk2` split-K verify, `<104`-VGPR RHT `fwht32`) & cross-layer deferred `BF16` residual fusion | ✅ Verified (`104.5 TFLOPS` warm / `102.3 TFLOPS` e2e, `1,683.7 tok/s` PF2048, `96.96 tok/s` `1×` spec) |
| [`metal4_tensor_attention_and_gdn`](metal4_tensor_attention_and_gdn.md) | Direct-DMA `INT8 QK^T` + `bfloat V` paged FlashAttention (`87.23 ms`), `256`-thread `matmul2d` Chunk-64 WY GDN prefill (`84.94 ms`), & tree-parallel `W <= 16` WY GDN verify (`1.52 ms`/step) | ✅ Verified (`100.0%` parity) |
| [`skinny_s8_and_m32_verify`](skinny_s8_and_m32_verify.md) | Apple10 `M = 2..8` wide `skinny_f16` `S = 8` (`256` threads) vs `S = 4` (`2.38×` faster on `M=8 N=5120 K=17408`, `505–511 GB/s`), disabling `ks4`, and zero-SRAM `m32` verify (`M=9..32`) | ✅ Verified (`485–511 GB/s` at `M=8`, `420–484 GB/s` at `M=16`) |
