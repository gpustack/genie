# Role-Scoped GGML Quantization Kernels, `bk32_constlut_m64` Tiling & Per-Worker-`fd` NVMe I/O

> Target family: `common` (`apple7`–`apple10+`, tuned for `apple8` `32 KiB` TG SRAM) · Metal: `metal3 | metal4`
> Status: `✅ Verified`

## Purpose
Execute native GGUF sub-2-bit MoE (`IQ1_S`/`IQ1_M`/`IQ2_XXS`/`IQ2_XS`/`IQ2_S`), dense `Q8_0`/`Q5_K`, and `IQ4_NL` NVMe-streamed lookup tables directly from whole-shard `MAP_PRIVATE` zero-copy Metal buffers without offline weight repacking or UMA double-residency.

## Hardware Fact & Roofline
- **GGML Metal Activation Precision Contract**:
  - Single-token & small-batch GEMV (`_r1` dense, `_r16` indirect MoE): **FP32 activations + FP32 dequant + FP32 `simd_sum`**.
  - Skinny & prefill HMMA (`_r8`, `_m64`, `bk32_constlut_m64`, `f16_matmul_mma_tiled`): **FP16 (`half`) staged weights + FP16 (`half`) activations -> `simdgroup_half8x8` -> FP32 accumulators**. `ggml-metal` never uses `Q8_1` quantized activations on Metal.
- **`bk32_constlut_m64` Grouped HMMA Schedule (`nn_ggml_moe.metal`, `3` TGs/core on Apple8 `32 KiB`)** `[MEASURED]` / `[INFERRED]`:
  - Staging both `w_tile[64][36]` (`4.50 KiB`) and `x_tile[64][36]` (`4.50 KiB`) yields exact **`9,216 B` (`9.00 KiB`)** static TG SRAM across all 5 IQ formats (`IQ1_S`, `IQ1_M`, `IQ2_XXS`, `IQ2_XS`, `IQ2_S`), verified via `kernel_static_threadgroup_memory_length() == 9216` on all 10 grouped HMMA PSOs.
  - Storing compact 2-bit packed codebooks (`GGML_IQ1S_GRID_2BIT[2048]` = `4.0 KiB`, `GGML_IQ2S_GRID_2BIT[1024]` = `2.0 KiB`, `GGML_IQ2XS_GRID_2BIT[512]` = `1.0 KiB`, `GGML_IQ2XXS_GRID_2BIT[256]` = `0.5 KiB`) in Metal **`constant` address space** uses **`0 B` TG SRAM** and zero per-TG LUT copy loops, guaranteeing `floor(32,768 / 9,216) = 3` TGs/core (`384` threads/core) on `apple8` (`32 KiB` TG SRAM) without hitting the `10,922 B` 2-TG occupancy cliff `[INFERRED]`.
  - Apple M5 Max (`--release`, `21` timed runs after `6` warmup) microbenchmark sweep `[MEASURED]`:
    - `(64, 2304, 5120)` `IQ1_M`: `bk32_constlut_m64` = **`784.75 us`** vs `bk16_staged_m64` (`1,029.88 us`, **`1.31×`**) vs `bk32_direct_m64` (`1,452.21 us`, **`1.85×`**).
    - `(64, 2304, 5120)` `IQ2_XXS`: `bk32_constlut_m64` = **`802.88 us`** vs `bk16_staged_m64` (`1,021.63 us`, **`1.27×`**) vs `bk32_direct_m64` (`1,413.37 us`, **`1.76×`**).
    - `(64, 2304, 5120)` `IQ2_S`: `bk32_constlut_m64` = **`799.25 us`** vs `bk16_staged_m64` (`1,039.50 us`, **`1.30×`**) vs `bk32_direct_m64` (`1,410.75 us`, **`1.77×`**).
    - `(64, 5120, 2304)` (`K = 2304`, `% 4 == 2` row strides): `bk32_constlut_m64` = **`665.12 us`** (`IQ1_M`, `1.10×` vs `bk16_staged`), **`649.62 us`** (`IQ2_XXS`, **`1.80×`** vs `bk16_staged`), **`663.04 us`** (`IQ2_S`, **`1.40×`** vs `bk16_staged`).
- **`M = 1..=16` Indirect GGML MoE GEMV (`K = 2304`, `N = 512`, `base_byte_offset = 2`, Apple M5 Max)** `[MEASURED]`:
  - `IQ1_M` (`504 B/row`): `M=1: 9.62 us`, `M=4: 12.37 us`, `M=8: 17.13 us`, `M=16: 28.75 us` (`worst_max_abs = 9.35e-7`).
  - `IQ2_XXS` (`594 B/row`, `% 4 == 2`): `M=1: 6.92 us`, `M=4: 11.00 us`, `M=8: 20.54 us`, `M=16: 129.17 us`.
  - `IQ2_S` (`738 B/row`, `% 4 == 2`): `M=1: 29.67 us`, `M=4: 47.50 us`, `M=8: 75.92 us`, `M=16: 130.88 us`.
- **Per-Worker-`fd` `144 B` `F_NOCACHE` `QD = 16` NVMe `pread` (`256 MiB` physical file, `32,768` random reads, Apple M5 Max)** `[MEASURED]`:
  - `single_fd` (1 shared `File` across 16 workers): `131,817 rows/s` (`18.10 MiB/s`), `p50 = 104.0 us`, `p95 = 177.0 us`, `p99 = 417.7 us`, `phys_footprint` delta `0.00 MiB`.
  - **`per_worker_fds` (16 independent `O_RDONLY + F_NOCACHE=1 + F_RDAHEAD=0` `File` descriptors)**: **`149,892 rows/s`** (`20.58 MiB/s`, **`+13.7%` IOPS**), `p50 = 101.2 us`, `p95 = 144.2 us`, **`p99 = 176.7 us` (`2.36×` lower tail latency)**, `0.00 MiB` UBC/RSS growth.

## Shipped Role-Scoped Metal 3.1 Catalog

| File (`crates/metal/kernels/`) | Rust Module (`crates/metal/src/nn/`) | Kernels & Dispatch Role |
| --- | --- | --- |
| `nn_ggml_dequant.metal` | `ggml_linear.rs` | `ggml_{q8_0,q5_k}_dequant_f16_tiled`: `N`-paneled (`<= 16,384` cols, `<= 160 MiB` FP16 scratch) `[N_panel / 64, K, 64]` dequant feeding `f16_matmul_mma_tiled` at `M >= 320` (`supports_f16_matmul_mma_tiled()` decoupled from Apple8-only `supports_wide_gemm()`; optional `dims.w = out_stride` in `nn_linear_half.metal`). |
| `nn_ggml_linear.metal` | `ggml_linear.rs`, `linear_dispatch.rs` | `ggml_{q8_0,q5_k}_f32_gemv_r1` (`M = 1`), `ggml_{q8_0,q5_k}_f16_skinny_r8` (`2 <= M <= 8`, `8.75 KiB`), `ggml_{q8_0,q5_k}_f16_matmul_m64` (`9 <= M < 320` and `N % 64 != 0`, `9.50 KiB`), `ggml_{q8_0,q5_k}_embed_gather_f32`. Exhaustive 30-cell `GGML_LINEAR_DISPATCH_TABLE`. |
| `nn_ggml_moe.metal`, `nn_moe_grouped.metal` | `moe.rs`, `loop_ops.rs` | `ggml_moe_scan_m64{,_e512}`, `pre_clamped_swiglu_f32` (`act_kind == 3`), 10 `ggml_moe_gemv_{gate_up,down}_{iq1s,iq1m,iq2xxs,iq2xs,iq2s}_f32_r16` (`M <= 16`), 10 `ggml_moe_grouped_{gate_up,down}_{...}_f16_bk32_constlut_m64` (`T > 16`, `9,216 B` SRAM), plus additive `MoeRoutingFunc::SqrtSoftplus` + `noaux_tc` (`1e-20f` denom) in `nn_moe_grouped.metal`. |
| `nn_mla.metal` *(additive)* | `mla.rs` | `rope_trailing_yarn_{f32,f16}`, `kv_compress_gated_pool2_{f32,f16}`, `kv_compress_save_carry_f32`, `hybrid_kv_attn_{f16,f32}` (simultaneous SWA ring + compressed KV + FP32 `attn_sinks`), `grouped_linear_{f32,f16,bf16}_f32`, `transpose_{tgd_to_gtd,gtd_to_tgd}_f32`. |
| `nn_dsa_indexer.metal` *(additive)* | `dsa.rs` | `dsa_twolevel_score_{f16k,f32k}_f32`, `dsa_twolevel_block_topk_i32` (`cand_pin = +1e30f` on newest partial block), `dsa_twolevel_fine_topk_i32`, `dsa_twolevel_score_candidates_{f16k,f32k}_f32`, `dsa_twolevel_select_candidates_i32`. |
| `nn_ihc_engram.metal` *(additive)* | `ihc_engram.rs` | `mhc_sinkhorn_mixes_f32`, `mhc_pre_collapse_f32`, `mhc_stream_mean_f32`, `mhc_post_combine_f32`, `iq4_nl_unpack_rows_{f32,f16}` (`144 B -> 256`), `engram_direct_gate_apply_f32`. |

## When Needed (Trigger)
- Loading sharded GGUF v3 checkpoints (`Q8_0`, `Q5_K`, `IQ1_S`, `IQ1_M`, `IQ2_XXS`, `IQ2_XS`, `IQ2_S`, `IQ4_NL`) directly via whole-shard `MAP_PRIVATE` zero-copy `mmap` (`16 KiB` aligned, verified `<= MTLDevice.maxBufferLength`).
- Streaming huge sparse quantized lookup tables (`144 B/row` `IQ4_NL`) from NVMe without polluting UMA/UBC.

## Data Orchestration & Minimal MSL Patterns
```metal
// 2-byte-safe packed GGML reads and 64-bit byte offsets inside whole-shard buffers:
// Never bind a `% 4 == 2` buffer_view offset to Encoder::bind; compute `ulong` offsets in MSL.
const device uchar* row_ptr = weights
    + base_byte_offset
    + ulong(eid) * expert_stride_bytes
    + ulong(row) * ulong(row_stride_bytes);
half d = *(const device half*)row_ptr;                  // 2-byte aligned OK
packed_ushort2 aux = *(const device packed_ushort2*)(row_ptr + 2); // alignof == 2
```

## Gotchas & Refutations
- **Refuted — `bk32_direct_m64` (direct device `simdgroup_load` of `x_grouped` without `x_tile`)**: On `K = 5120` (`10 KiB` row stride), skipping `x_tile` causes severe L1 cache-line thrashing, regressing `784.75 us -> 1,452.21 us` (`1.85×` slower on `IQ1_M`). Always stage `x_tile[64][36]` in TG SRAM via coalesced `half4` loads. *Re-evaluation trigger*: hardware-managed tensor DMA (`matmul2d` on `apple10+`) or much smaller `K <= 1024`. `[MEASURED]`
- **Refuted — `bk16_staged_m64` (`8,832 B` SRAM) vs `bk32_constlut_m64` (`9,216 B` SRAM)**: `BK = 16` doubles `threadgroup_barrier` frequency and breaks alignment with GGML's 32-weight sub-blocks, running `1.27×–1.80×` slower while `bk32_constlut_m64` still stays under Apple8's `10,922 B` 3-TG/core cliff (`9,216 B`). `[MEASURED]`
- **Gotcha — `IQ1S_GRID_2BIT` nibble packing order**: Pack `GGML_IQ1S_GRID_2BIT[2048]` in **linear weight order `w = 0..7`**, never by concatenating nibbles of `iq1s_grid_gpu` (whose low nibbles hold `w = 0..3` and high nibbles hold `w = 4..7`).
- **Gotcha — `% 4 == 2` row strides (`K = 2304`, `K = 288`) & `> 4 GiB` offsets**: `IQ2_XXS` (`594 B`), `IQ2_XS` (`666 B`), `IQ2_S` (`738 B`), `IQ1_S` (`450 B`), and `Q8_0` (`K = 288` -> `306 B`) produce `stride % 4 == 2`. Bind the `16 B`-aligned whole shard buffer to `Encoder`, pass `(byte_offset_lo, byte_offset_hi)` (`u64`) in `<= 128 B` `#[repr(C)]` params, use `device const uchar*` + `packed_ushort2` / `ulong`, and validate with `MTL_DEBUG_LAYER=1`.
- **Gotcha — `PreClampedSwiGlu` (`act_kind == 3`) vs `ClampedSwiGlu` (`act_kind == 2`)**: `ggml_swiglu_clamp` clamps `gate` **before** `silu` (`silu(min(gate, L)) * clamp(up, -L, L)`), diverging from `ClampedSwiGlu` (`min(silu(gate), L) * clamp(up, -L, L)` by `4.54e-4` per unit of `up` at `gate >= 10.0`). Keep `act_kind == 3` additive and apply the same `ggml_swiglu_clamp` to shared experts.
- **Gotcha — YaRN `precise::pow`/`precise::log` vs Sinkhorn-20 `-ffast-math` `exp`**: Large-context YaRN RoPE (`pos >= 4096`) requires `precise::pow(freq_base, -exp)` and `precise::log` to avoid `-ffast-math` drift, whereas Sinkhorn-20 `exp(v - vmax)` is safe under default `-ffast-math` (`[MEASURED]` `max_abs = 2.692e-7` at `20.38 us` vs `precise::exp` `1.878e-7` at `48.62 us`, `2.39×` slower).

## Verification & Provenance
- `make build metallib && MTL_DEBUG_LAYER=1 cargo test -p metal --test test_ggml_linear --test test_ggml_moe --test test_deepseek_v4_primitives` — **PASS** (zero debug-layer faults, dual FP16/FP64 parity, `<= 9,216 B` TG SRAM on all 10 grouped MoE PSOs, `> 4 GiB` `u64` offset checks).
- `make verify && make verify negative-control` (`ggml_dense_linear`, `ggml_moe_iq_and_router`, `hybrid_kv_twolevel_dsa_mhc_engram`, `40/40` suites PASS + negative-control rejections).
- Verified on `Apple M5 Max (40c, apple10/metal4)` with Apple8 `32 KiB` TG-SRAM occupancy verified via `static_threadgroup_memory_length()`.
