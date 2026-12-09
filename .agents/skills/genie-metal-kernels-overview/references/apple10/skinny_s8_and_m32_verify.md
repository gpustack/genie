# Apple10 Small-Batch `skinny_f16` (`S = 8`, 256 Threads) & Zero-SRAM `m32` Multi-Lane Verify

> Target family: `apple10` (M5 / M5 Max, 40c, `538 GB/s` RO) · Metal: `metal4`
> Status: `✅ Verified`

## Purpose
Maximize DRAM bandwidth and Neural Accelerator utilization across the entire small-batch / multi-lane speculative verify regime on Apple10: `S = 8` (`256` threads) `skinny_f16` for `M = 2..=8` (`485–511 GB/s`) and zero-SRAM `execution_simdgroup` `q4_matmul_tensor_m32` for `M = 9..=32` (`420–484 GB/s` at `M = 16`, `338–377 GB/s` / `37–41 TFLOPS` at `M = 24..32`).

## Hardware Fact & Roofline
- On Apple10 (`M5 Max`, `40` cores), `M = 2..=16` is memory-bandwidth bound while `M = 24..32` transitions into the FP16 TensorOps + shader-dequant roofline (`M_ridge ≈ 20..29`).
- **Measured `skinny_f16` `S = 8` (`256` threads) vs `S = 4` (`128` threads) microbenchmark on M5 Max (`M = 8`)**:
  - `M=8, N=5120, K=17408` (`down_proj`): `S = 8` **`214.8 µs`** vs `S = 4` `512.1 µs` (**`2.38×` faster!**) `[MEASURED]`
  - `N=16384, K=5120`: **`505 GB/s`** (`94%` of `538 GB/s` RO ceiling) `[MEASURED]`
  - `N=34816, K=5120` (`gate+up`): **`485 GB/s`** `[MEASURED]`
  - `N=248320, K=5120` (`lm_head`): **`511 GB/s`** (`95%` of RO ceiling!) `[MEASURED]`
- **Measured zero-SRAM `q4_matmul_tensor_m32` vs legacy staged `m32` & `skinny_f16` (`r2`) on M5 Max (`test_affine4_tensor`)**:
  - `17408 × 5120`:
    - `M = 16`: **`0.108 ms` (`474.3 GB/s`)** vs `0.226 ms` staged `m32` (`2.09×`) and `0.199 ms` `skinny_f16` `r2` `258 GB/s` (**`1.84×` faster!**) `[MEASURED]`
    - `M = 24 / 32`: **`0.151 / 0.152 ms` (`344.6 / 346.8 GB/s`, `37.54 TFLOPS`)** vs `0.225 / 0.227 ms` staged `m32` (**`1.49×` faster!**) `[MEASURED]`
  - `34816 × 5120` (`gate+up`):
    - `M = 16`: **`0.240–0.244 ms` (`420.5–427.3 GB/s`)** vs `0.445 ms` staged `m32` (`1.85×`) and `0.391–0.400 ms` `skinny_f16` (**`1.63×` faster!**) `[MEASURED]`
    - `M = 24 / 32`: **`0.307 ms` (`337.8 / 342.7 GB/s`, `37.21 TFLOPS`)** vs `0.442 / 0.444 ms` staged `m32` (**`1.45×` faster!**) `[MEASURED]`
  - `5120 × 17408` (`down_proj`):
    - `M = 24 / 32`: **`0.209–0.215 ms` (`241–248 GB/s`)** vs `0.377 ms` staged `m32` (**`1.80×` faster!**) `[MEASURED]`
  - `248320 × 5120` (`lm_head`):
    - `M = 16`: **`1.71–1.73 ms` (`422–427 GB/s`)** vs `2.28 ms` staged `m32` (`1.33×`) and `2.64–2.69 ms` `skinny_f16` (**`1.56×` faster!**) `[MEASURED]`
    - `M = 24 / 32`: **`1.97–2.06 ms` (`363–377 GB/s`, `39.6–41.1 TFLOPS`)** vs `2.28 ms` staged `m32` (`1.15×` faster) `[MEASURED]`
- **Multi-lane parallel verify scaling on M5 Max (`64L H=5120 I=17408 Q4G64`, block-draft verify, `100.0%` greedy parity)**:
  - `1×` (`W = 8`, `8` rows via `skinny_f16` `S = 8`): **`82.4–84.0 tok/s`** (`2.60×` vs `31.7 tok/s` plain decode). `[MEASURED]`
  - `2×` (`W = 4`, `8` rows via `skinny_f16` `S = 8`): **`108.0–112.2 tok/s`** end-to-end (**`128.1–131.4 tok/s`** post-TTFT decode, `2.0×` vs `54.2 tok/s` plain batch). `[MEASURED]`
  - `4×` (`W = 8`, `32` rows via zero-SRAM `q4_matmul_tensor_m32`): **`124.0 → 149.5 tok/s`** end-to-end (**`+20.5%`**), **`135.1 → 182.2–193.1 tok/s`** post-TTFT pure decode (**`+35–43%`**)! `[MEASURED]`
  - `8×` (`W = 4`, `32` rows via zero-SRAM `q4_matmul_tensor_m32`): **`162.6–167.0 → 190.8 tok/s`** end-to-end (**`+14.3–17.4%`**), **`194.8 → 248.0–256.6 tok/s`** post-TTFT pure decode (**`+27–32%`**)! `[MEASURED]`

## When Needed (Trigger)
- Apple10 `M in 2..=8` wide projections (`K >= 512`): keep `F32Act`/`SkinnyF16Act` on `Q4SkinnyF16` `S = 8` (`256` threads: `r1_n2_s8`, `fused2_r1_s8`, `fused3_r1_s8`, winning `510 vs 489 GB/s` over `f32_to_f16 + q4_matmul_sg_tensor_sk4_r8` on `248,320 × 5,120`), while routing pre-staged `RawF16Act` directly to `q4_matmul_sg_tensor_sk{4,8}_r8` (`398–521 GB/s`, `0` conversion cost, no `32`-row padding requirement).
- Apple10 `M in 9..=32` (`skinny_qmm_max_block_rows(true) == 8`): route `Q4G64` (`OutputFormat::F32`, both `F32Act` and `RawF16Act`) to intra-TG Split-K `q4_matmul_sg_tensor_sk{4,8}_{m16,r32,m32}` (`504–540 GB/s` at `M = 16`, `1.16×–2.62×` faster than unsplit `q4_matmul_tensor_m32`; `OutputFormat::Bf16` keeps `q4_matmul_tensor_bf16_m32`), and route `BF16` drafter projections (`M >= 9`) to `bf16_matmul_tensor_strided`. Keep `Q4_SKINNY_MAX_ROWS = 16` on non-TensorOps families (`apple8`).

## Gotchas & Refutations
- **Refutation (`skinny_f16` `r2` for `M = 9..=16` on Apple10)**: Legacy `simdgroup_matrix<half, 8, 8>` `skinny_f16` `r2` caps at `255–272 GB/s` on M5 Max, losing by `1.56×–1.84×` to zero-SRAM `q4_matmul_tensor_m32` (`420–484 GB/s`). Cap `skinny_qmm` block routing at `M = 8` when `supports_tensor_matmul()` is true. `[MEASURED]`
- **Refutation (`ks4` on Apple10)**: Enabling `q4_matmul_skinny_f16_ks4` on Apple10 regresses `M = 2..8` due to partial-buffer write/reduce traffic; gate `ks4` with `!encoder.supports_tensor_matmul()`. `[MEASURED]`
- **Refutation (falling out of parallel block verify to plain batch at `conc = 2`)**: Dropping speculative verify at `conc = 2` cuts aggregate throughput from `83.7 tok/s` (`1×` spec) down to `53.7 tok/s` (`2×` plain batch). Batched multi-lane verify reaches `108.0–112.2 tok/s` (`128.1–131.4` decode). `[MEASURED]`
- **Refutation (splitting `8×` into two `4×8` sub-batches)**: Running `2 × (4 lanes × W=8 = 32 rows)` reads the 15 GB weights twice, losing heavily to a single `8 lanes × W=4 = 32 rows` pass (`190.8 tok/s` e2e / `248.0–256.6 tok/s` pure decode). `[MEASURED]`
- **Drafter `lm_head` slot pruning**: Pruning unexpanded mask slots before the `248,320 × 5,120` drafter `lm_head` cuts rows from `L × 7` to `L × active_slots` (`24` vs `56` at `8×`), saving `~2.1 ms/round`. `[MEASURED]`
- **Coalesced `512`-lane strided `argmax_partial` + zero-copy readonly weights + pipeline dedup**: Replacing per-thread contiguous-chunk scans (`15.5 KiB` stride, `64` lanes) in `argmax_partial` with a `4×`-unrolled coalesced strided scan across `512` lanes (preserving exact smallest-index tie-breaking) cuts `V = 248,320` argmax from **`0.439 → 0.081 ms` (`5.4×` faster)**; pairing `MTLResourceOptions::HAZARD_TRACKING_MODE_UNTRACKED` on immutable `mmap` weight shards with `OpenBuffer::bind_pipeline` dedup removes redundant Metal tracking/encoding overhead on multi-thousand-dispatch decode steps. `[MEASURED]`
- **Refutation (host-side `MTLCommandBuffer::status()` spin-wait on macOS 26 / Apple10)**: Polling `command.status()` in a user-space spin loop (up to `20 ms`) instead of `wait_until_completed()` left host wait overhead `(wait - gpu)` unchanged (`0.33 → 0.30 ms` on `48`-visit sparse-MoE, `0.26 → 0.28 ms` on `64L` dense) while P-core spinning burned shared power/thermal headroom and slightly increased GPU execution time (`26.55 → 26.66 ms`, `33.55 → 33.69 ms`). Keep blocking `wait_until_completed()`. *Re-evaluation trigger*: future OS/driver versions where `wait_until_completed()` wakeup jitter exceeds `0.5 ms`. `[MEASURED]`
- **Always guard `_s8` and `_m32` PSO dispatch**: Check `encoder.device().max_threads_per_threadgroup(kernel).is_some()` so minimal test kernel allowlists fall back gracefully.

## Verification & Provenance
- `cargo test --release -p metal --test test_affine4_tensor` + `genie-verify kernels` (`13/13` suites pass) + `64L H=5120 I=17408 Q4G64` M5 Max baseline (`31.66 / 54.19 / 89.06 / 144.21 tok/s`) and multi-lane speculative verify (`1×: 82.44`, `2×: 107.98`, `4×: 149.50` e2e / `182.2–193.1` decode, `8×: 190.80` e2e / `248.0–256.6` decode, `18.88 GiB` Peak RSS, `100.0%` greedy parity).
