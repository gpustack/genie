# Kernel Evolution, Refutation Invalidation & Re-Validation Playbook

> Target family: `common` (`apple7`–`apple10+` and future Apple Silicon generations) · Metal: `metal3 | metal4+`
> Status: `✅ Verified` (living decision & hypothesis-revalidation guide)

## Purpose
Prevent hardware- or SDK-era refutations from calcifying into permanent dogma by recording the **exact bottleneck assumptions** behind each refuted or deferred kernel path, the **hardware / SDK / format / layout triggers** that can overturn them, and the **evidence-gated re-validation protocol** for expanding the optimization search space on new chips, OS releases, or workloads.

## Hardware Fact & Roofline
Every "refuted" or "deferred" kernel result in this knowledge base is **conditional on a 5-axis environment tuple** — never an eternal universal law:

1. **Microarchitecture ratios**: `Peak_Matrix_TFLOPS : Scalar_ALU_TeraInst/s : DRAM_BW_GB/s`, TG SRAM capacity (`32 KiB` on Apple8/10), and per-thread register spill cliffs (`> 64` FP32 accumulators/lane on Apple10).
2. **Metal SDK & runtime instruction set**: e.g., macOS 26 Metal 4 (`fp16`, `bf16`, `int8`/`uint8` `matmul2d`) vs macOS 27.0+ SDK `_v2` (`__TENSOR_OPS_SUPPORT_DEPLOYMENT_TARGET_27_0` introducing `fp8e4m3`, `fp8e5m2`, `fp4e2m1`, and hardware block-scale descriptors `leftScaleDataType / rightScaleDataType / ScaleBlockSize`). `[MEASURED from MacOSX SDK headers]`
3. **Quantization format & group geometry**: bit width (`W4`/`W5`/`W6`/`W8`/`FP8`/`FP4`), affine (`s*q + b`) vs symmetric (`s*q`), `group_size` (`64` vs `128` vs per-channel), and incoherence transforms (`fwht32` / RHT).
4. **Weight storage & residency contract**: strict zero-copy `mmap` row-major MLX bitstreams vs load-time / offline tile-interleaved or bitplane-repacked weights (`layout_soa_aos_aosoa.md`).
5. **Workload geometry & numerical contract**: `(M, N, K)`, sparsity `(E, top_k)`, Amdahl phase share, and `100.0%` greedy parity vs throughput-first opt-in precision.

### Refutation Invalidation & Future Evolution Matrix

| Candidate Mechanism | Current Verdict & Bottleneck | Exact Trigger(s) That Can Overturn It | Next Kernel Evolution to Try |
| --- | --- | --- | --- |
| **`W6A8` (`q6_matmul_tensor_w6a8{,_split5}`)** | **Unrouted on Apple10 + macOS 26 (`Q6G64`)**: `241.7 ms` pure + `~14 ms` quant = `255.7 ms` vs cooperative FP16 `230.92 ms` (`1,216` dispatches, `4,096 × {8576, 2304} × 2304`) `[MEASURED]`. Bottleneck: per-warp 6-bit cross-word unpack + `~170 op/lane/group` scalar FP32 affine fold saturates Apple10's `~7.68 Tera-Inst/s` scalar ALU. | 1. **Hardware block-scaled `matmul2d_v2`** (macOS 27+) eliminating per-64-group scalar FP32 fold.<br>2. **Apple11+ higher scalar ALU / hardware unpack ratio**.<br>3. **Larger `group_size` (`G >= 128`) or bias-free symmetric weights** (halving fold ops).<br>4. **Load-time / offline bitplane repacking** (`4-bit + 2-bit` aligned planes). | Re-benchmark retained `q6_matmul_tensor_w6a8{,_split5}` first; if `matmul2d_v2` block-scaling lands, move scale fold into hardware descriptor; if offline repacking is allowed, test aligned `4+2` plane unpack. |
| **`W5A8` (`Q5G64 × Int8G64`)** | **Deferred on Apple10 + macOS 26**: `5`-bit bitstream (`10 u32 / 64 weights`, smallest word-aligned sub-unit `32 weights = 5 u32`, `16 weights = 2.5 u32`) requires heavier cross-word shifts than `Q6G64` `[INFERRED from q5_g64_unpack.md + W6A8 refutation]`, while `W5A16` (`q5_matmul_tensor`) already hits `45.56 TFLOPS` with zero per-group FP32 fold `[MEASURED]`. Also `M_ridge(W5A8) ≈ 72` and 5-bit buyers prioritize quality. | Same 4 triggers as `W6A8`, **plus** RHT / Hadamard-rotated 5-bit weights (making dynamic `int8` activations near-lossless). | Prototype only after `W6A8` flips positive on the target `(family, OS)` or when hardware block-scaling removes the scalar fold wall. |
| **`W8(Q8G64)A8(INT8)`** | **Deferred on Apple10 + macOS 26**: byte-aligned `uint8 ^ 0x80` has negligible unpack cost (unlike `Q5`/`Q6`), **but** `M_ridge(W8A16) ≈ 58`, `M_ridge(W8A8) ≈ 116` `[INFERRED]` (0 gain for decode/verify `M <= 64`), per-64-group scalar fold caps gain at `~1.20–1.30×` for `M >= 128` only, and dynamic `int8` activations conflict with 8-bit's near-lossless accuracy goal. | 1. **Ultra-long-prompt TTFT workloads (`M >= 256`)** on RHT/Hadamard-rotated 8-bit models.<br>2. **Hardware block-scaled `matmul2d_v2`** raising net speedup well above `1.5×`. | Reuse zero-staging `128×32` `W4A8` template with `q ^ 0x80` (`1` XOR / 4 weights) gated strictly to `M >= 128` and `--activation-format int8|auto`. |
| **`W8(FP8)A8(FP8)` & `FP4 (MXFP4 / FP4E2M1)`** | **Unavailable on macOS 26.6.2 runtime**: `MPPTensorOpsMatMul2dImpl.h` has zero non-`_v2` FP8/FP4 ops; all `fp8e4m3`, `fp8e5m2`, `fp4e2m1` `_v2` ops are gated by `__TENSOR_OPS_SUPPORT_DEPLOYMENT_TARGET_27_0` `[MEASURED]`. Current `Fp8E4M3` usage is small-batch (`M = 16`) bandwidth-bound drafters. | 1. **macOS 27.0+ / Metal 4.1+ runtime & hardware** exposing `_v2` block-scaled FP8/FP4 TensorOps.<br>2. **Large FP8 main-model checkpoints** running on macOS 26 (before OS upgrade). | On **macOS 26**: build `W8(FP8)A16` (dequant FP8 → FP16 into TG SRAM + existing FP16 TensorOps).<br>On **macOS 27+**: adopt native `_v2` `fp8e4m3 × fp8e4m3`, `f16 × fp8e4m3`, and `fp4e2m1 × fp4e2m1` with hardware block-scales. |
| **Mixed-Precision Linear-Attention Recurrence (`WY-C32` / GDN)** | **Pure FP32 on Apple7–Apple10**: live state `S` MUST stay `FP32` (per-token read-modify-write drifts under `BF16` 7-bit mantissa and overflows/underflows under `FP16` 5-bit exponent); live state is O(1) `~150 MiB` (`~1%` of 27B weights) and `WY-C32` is only `~3.5%` of cold prefill (`38.9 ms / 1,024 tok / 48L`) `[MEASURED]`. | Architectures where linear-attention recurrence exceeds `> 10–15%` of prefill wall time (e.g., much larger `D`, pure linear-attention stacks, or much faster linear GEMMs shrinking the rest of the layer). | Keep **state accumulator `S` strictly `FP32`** in registers; test mixed-precision **`BF16 × BF16 → FP32` TensorOps** *only* for the temporary inter-chunk GEMM operands (`S @ W^T`, `S @ Q^T`, `U_new @ K_decay`) and gate on long-context greedy parity. |
| **TG-SRAM Staging (`K`-double-buffer / W4A8 weight staging) & Tile Shapes** | **Refuted on Apple10 (`32 KiB` TG SRAM, `64`-float/lane register cliff)**: `KS=32` double-buffered `m128` regressed `-17%..-25%`; W4A8 `5.25 KiB` TG weight staging regressed `2,487.5 → 2,525.5 ms`; `m80/m96` (`>64` acc/lane) spilled `2×` `[MEASURED]`. | 1. **Larger per-core TG SRAM (`>= 64 KiB`)** or **larger register file** (`Apple11+`).<br>2. **Hardware async SRAM DMA / barrier-free prefetch**.<br>3. **Different SKU compute-to-BW ratio** (e.g., Ultra dual-die `2×` BW vs Base/Pro). | Re-run the tile sweep (`m32`/`m48`/`m64`/`m128`, staged vs zero-staging, `BK=32/64/128`) whenever bringing up a new `MTLGPUFamily` or a new SKU tier, rather than copying Apple10 cutoffs blindly. |
| **ANE Heterogeneous FFN Split** | **Apple9+ dense Q4G64 only** (auto-calibrated at startup; requires `>= 5%` net speedup & UMA headroom; disabled on Apple7/8 and sparse MoE). | 1. **Apple11+ 1024-channel MIL** or higher ANE TOPS / lower dispatch latency.<br>2. **Different GPU:ANE speed ratio** on Base/Pro chips (where GPU is smaller relative to ANE than on Max/Ultra!). | Always let the startup Roofline auto-calibrator measure real end-to-end gain on the host instead of hardcoding chip-name allowlists. |

## When Needed (Trigger)
Consult this card whenever:
- A performance investigation hits an apparent Roofline wall and you want to check **which alternative mechanisms exist just beyond current constraints** (e.g., offline layout repacking, mixed-precision temporary operands, or new OS/SDK ops).
- Bringing up a **new Apple Silicon family (`Apple11+`)**, a **new SKU ratio** (Base / Pro / Max / Ultra), a **new macOS / Metal SDK** (`macOS 27+` / `Metal 4.1+`), or a **new quantization format** (`G=128`, symmetric, `FP8`, `MXFP4`, RHT-rotated `Q5`/`Q8`).
- Recording a new refutation in any hardware card — always pair the measured failure with its **invalidation trigger** so future engineers know *when* to re-test it.

## Data Orchestration & Re-Validation Protocol
Before re-opening a previously refuted kernel path (or adding a new precision/schedule family), run this 5-step gate so exploration stays fast and blast-radius-free:

```text
1. SENSE CAPABILITY & TRIGGER
   - Verify the invalidating trigger is ACTUALLY present on the host:
     (MTLGPUFamily, Metal version, macOS runtime version, SDK header gates,
      Roofline probe TFLOPS/BW, weight format / group_size / layout).
2. CHECK AMDAHL CEILING FIRST
   - Measure `GENIE_TRACE_ATTRIBUTION=kernel` on the real target workload.
   - Compute the theoretical max e2e speedup: `1 / (1 - f + f / S_max)`.
   - Skip if theoretical ceiling is `< 2–3%` unless it unlocks a strategic format/hardware tier.
3. PROTOTYPE ADDITIVELY (ZERO BLAST RADIUS)
   - Add a gated variant (`machines.table` / `.family` / runtime `supports_*` / shape cutoff);
     NEVER overwrite an existing verified kernel or cutoff before beating it across shapes.
4. RUN THE 4-PROOF VERIFICATION GATE
   - (a) Zero-warning MSL compile (`xcrun metal -Wall`).
   - (b) FP64/FP32 oracle parity (aligned + unaligned tails + subnormal/zero/NaN)
         AND negative control rejection (`make verify`).
   - (c) Same-process DVFS-warmed microbenchmark vs current winner (report BOTH cold & steady-state).
   - (d) End-to-end throughput + `100.0%` greedy parity (or explicit opt-in accuracy disclosure)
         across BOTH new and existing canonical shapes.
5. BACK-PROPAGATE TO LIVING KB
   - If the new `(family, OS/SDK, format)` cell flips to ✅ Verified: add a new cell/card
     and keep the older hardware/OS refutation intact with its exact `(family, OS)` scope.
   - If still refuted: record the new measured numbers and tighten the invalidation trigger.
```

## Gotchas & Refutations
- **SDK headers ≠ Runtime support**: Xcode may ship newer SDK headers (e.g., `macOS 27.0` `MPPTensorOpsMatMul2dImpl.h` `_v2` FP8/FP4 symbols) while the host runs an older OS (`macOS 26.6.2`). Always gate on runtime OS / `MTLGPUFamily` availability AND run a real GPU dispatch test — a successful shader compile does not guarantee runtime pipeline creation or hardware acceleration. `[MEASURED]`
- **Never generalize a single-SKU cutoff across SKUs**: Base/Pro chips have much lower `Peak_TFLOPS / DRAM_BW` (or different GPU:ANE balance) than Max/Ultra chips of the *same* `AppleN` family. Prefer Roofline-derived thresholds (`M_ridge(W, A)`) and startup probes over hardcoded chip-brand branches.
- **Separate "numerically unsafe" from "currently ALU/BW-bound"**:
  - Hardware/ALU refutations (`W6A8 < W6A16`, TG staging regressions, tile cliffs) **can flip** on new chips or SDKs.
  - Mathematical/numerical invariants (e.g., `BF16` 7-bit mantissa drift in per-token recurrent state `S` updates, `FP16` `65504` overflow in log-decay sums, `NaN` from `log(0.0f) - log(0.0f)`) **do NOT disappear on faster hardware** — preserve those invariants even when upgrading precision elsewhere in the kernel.

## Verification & Provenance
- Grounded in verified measurements from [`hardware-profiles.md`](../hardware-profiles.md), [`metal4_w4a8_int8.md`](../apple10/metal4_w4a8_int8.md), [`metal4_tensor_ops_fp16.md`](../apple10/metal4_tensor_ops_fp16.md), [`q5_g64_unpack.md`](q5_g64_unpack.md), [`chunked_wy_recurrence.md`](chunked_wy_recurrence.md), [`state_codec_and_prefix_checkpoints.md`](state_codec_and_prefix_checkpoints.md), and direct inspection of Apple `MetalPerformancePrimitives` SDK headers on Apple M5 Max (`40c`, `apple10`/`metal4`, `macOS 26.6.2`).
