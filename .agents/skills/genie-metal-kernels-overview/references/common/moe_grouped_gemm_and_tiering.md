# Sparse MoE Indirect Grouped GEMV, Layer-First Bucketed Grouped GEMM & UMA/SSD Tiering

> One file per kernel mechanism, scheduling recipe, or GPU-family hardware trait. Model-agnostic; hardware-grounded.
> Target family: `common` (`apple7`–`apple10+`, plus optional `apple10` Metal 4 MPP grouped tiles) · Metal: `metal3 | metal4`
> Status: `✅ Verified` (Indirect Grouped GEMV, `{128, 64, 32, 16}` Grouped GEMM, `MoeSlotPool` wave-scatter/split-interleave, and `MetalIoTransport` (`MTLIOCommandQueue`) vs `PreadTransport` SSD tiering verified on Apple M5 Max across `Q4G64/Q5G64/Q6G64/Q8G64/BF16/F32`)

## Purpose
Maximize sparse MoE throughput on Apple Silicon across **100% UMA-resident execution** — eliminating redundant expert weight reads via Layer-First multi-bucket Grouped MoE GEMM at `T > 16` while saturating UMA DRAM bandwidth via zero-atomic Indirect Grouped MoE GEMV at `M = 1..=16` — and bound memory safely under UMA pressure or SSD expert tiering.

## Hardware Fact & Roofline
1. **Per-Expert Arithmetic Intensity (`E` routed experts, `top_k` active per token)**:
   - Expected tokens routed per expert: $m_e \approx T \cdot \text{top\_k} / E$.
   - For sparse geometry `E = 128, top_k = 8, D = 2304, inter = 1152` (`w13 = [2304, 2304]` interleaved `[gate, up]` + `w2 = [2304, 1152]`, `7.96M` weights/expert; active bytes for 8 experts at `M = 1`: `35.83 MB` `Q4G64`, `43.80 MB` `Q5G64`, `67.68 MB` `Q8G64`):
     - `M = 1` (`m_e <= 1` on `<= 8` active experts): `AI ≈ 2.3–3.5 FLOP/B` — strictly DRAM bandwidth-bound.
     - `T = 512` (`m_e ≈ 32`): `AI ≈ 59–113 FLOP/B` (`Q8..Q4`) — crosses `simdgroup_half8x8` `M_ridge ≈ 26` into compute-bound HMMA.
     - `T = 2048` (`m_e ≈ 128`): `AI ≈ 236–452 FLOP/B` — deeply compute-saturated (`<= 53 GB/s` weight traffic needed).
2. **`[MEASURED]` Apple M5 Max (`40c`, `apple10 / metal4`, `E = 128, top_k = 8, D = 2304, inter = 1152`, `nn_moe_grouped.metal`, `8` warmup + `10×20` batched `M=1` GEMV / `10×10` batched `M=8` GEMV / `4` warmup + `8` GEMM timed dispatches)**:

| Precision | Indirect GEMV `M = 1` (`_m1`, 2 cols/sg) | Effective BW (`M = 1`) | Indirect GEMV `M = 8` (`_m8`, 39 active experts) | Effective BW (`M = 8`) | 3-Bucket GEMM (`T = 512`) | 3-Bucket GEMM (`T = 2048`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **`Q4G64`** | **`0.0676 ms/layer`** (`1.52×` vs generic) | **`530.17 GB/s`** (`97.1%` peak) | **`0.3920 ms/layer`** | `445.57 GB/s` | `6.115 ms` (`10.67 TFLOPS`, `93.8 GB/s`) | **`20.387 ms`** (`12.80 TFLOPS`, `28.1 GB/s`) |
| **`Q5G64`** | **`0.0843 ms/layer`** (`1.34×` vs generic) | **`519.25 GB/s`** (`95.1%` peak) | **`0.5273 ms/layer`** | `404.88 GB/s` | `6.180 ms` (`10.55 TFLOPS`, `113.4 GB/s`) | **`20.488 ms`** (`12.74 TFLOPS`, `34.2 GB/s`, `11.4×` vs serial GEMV) |
| **`Q8G64`** | **`0.1255 ms/layer`** (`1.11×` vs generic) | **`539.19 GB/s`** (`98.8%` peak) | **`0.5935 ms/layer`** | **`555.97 GB/s`** | `6.133 ms` (`10.64 TFLOPS`, `176.6 GB/s`) | **`20.240 ms`** (`12.89 TFLOPS`, `53.5 GB/s`) |

   - Specializing dedicated `*_m1` Indirect GEMV kernels (`2` output cols/simdgroup = `8` cols/TG, scalar accumulators, `packed_uint2` loads + IEEE-754 `0x4B000000u` bit-magic nibble unpack) eliminates dynamic array spilling and lifts `M = 1` effective weight BW from `348.6 -> 530.2 GB/s` (`Q4G64`), `387.5 -> 519.3 GB/s` (`Q5G64`), and `487.9 -> 539.2 GB/s` (`Q8G64`) — `95–99%` of M5 Max's `546 GB/s` DRAM ceiling.
   - Specializing `*_m8` Indirect GEMV kernels (`tok_cnt == 1` and `tok_cnt == 2` scalar fast paths covering `>90%` of active experts at `M = 8` verify, plus pre-loaded `toks[8]` and statically unrolled `MAX_T = 8` accumulators) eliminates dynamic indexing spills and sustains `405–556 GB/s` across `Q4/Q5/Q8G64`.
   - `Q4G64`, `Q5G64`, and `Q8G64` hit **identical HMMA prefill latency within `< 2.4%`** (`6.12–6.18 ms` at `T = 512`, `20.24–20.49 ms` at `T = 2048`), proving that Layer-First bucketing places all three bit-widths inside the compute-bound HMMA shadow where dequantization hides behind matrix issue.
   - **Apple10 Metal 4 `matmul2d` Grouped MoE GEMM (`moe_gather_x_half_f32` + `moe_gemm_{w13_situ,w2}_{q4,q5,q6,q8,bf16}_tensor_m{64,32,16}`, `T = 512, D = 2304, I = 1152, E = 128, top_k = 8`, `tiles_64=32, tiles_32=66, tiles_16=35`, M5 Max)**:
     - Contiguous gathered `x_grouped_half` eliminates TG SRAM activation staging, and zero-SRAM `execution_simdgroup` (`16×32×16`) handles `Q4` `m32`/`m16` buckets: **`2.252 ms/L`** (`Q4G64`, **`2.65×`** vs `5.969 ms/L` HMMA), **`2.699 ms/L`** (`Q5G64`, **`2.24×`**), **`2.879 ms/L`** (`Q6G64`, **`2.09×`**), **`3.250 ms/L`** (`Q8G64`, **`1.86×`**), all matching HMMA baseline within `max_abs <= 2.37e-6` (`< 5e-5` scaled) across `SITU` and `SwiGLU`. `[MEASURED]`
     - **4-Bucket `{128, 64, 32, 16}` (`moe_scan_and_emit_buckets_4b`, emitting `m128` when `rem > 72`) + `moe_combine_topk_bf16` + 32-thread `uint4` zero-barrier `moe_place_tokens` (`T = 512, D = 2304, I = 1024, E = 128, top_k = 8`, M5 Max)**: Adding `BM = 128` (`128×64` FP16 / `128×32` W4A8) cuts `Q4G64` FP16 from `2.252 -> 1.990 ms/L` (`95.5 ms/48L`) and W4A8 to **`1.541 ms/L` (`74.0 ms/48L`)**; writing `BF16` `expert_y` + `moe_combine_topk_bf16` halves top-`k` combine latency (`25.75 -> 12.47 ms` across `384` dispatches, **`2.06×` faster**), and shrinking `moe_place_tokens` from `256` threads + barrier to `32` threads (`1` simdgroup, zero barriers, `uint4` 4-token loads) cuts placement latency `12.91 -> 8.06 ms` (`-37.6%`). `[MEASURED]`
     - **Fused Top-K Combine + 4-Tap `ShortConv` (`moe_combine_shortconv_batched_bf16`)**: Fusing weighted `BF16` expert combine directly into causal/tree 4-tap `ShortConv` + residual add (`0.58–0.66 ms/step` across `48` visits) eliminates `48` `[T, D]` intermediate buffer round-trips per step. `[MEASURED]`
     - **512-Expert (`E <= 512, top_k = 16`) Single-TG `16`-SG Prefix Scans & `ClampedSwiGlu`**: Raising single-TG router/planner/bucket scans (`moe_route_topk_e512_f32`, `moe_plan_indirect_gemv_e512`, `moe_route_topk_plan_indirect_gemv_e512_f32`, `moe_scan_and_emit_buckets_4b_e512`, `moe_plan_tensor_4b_small_e512`) from `256` (`8` SGs) to `512` threads (`16` SGs) uses `64–320 B` cross-SG scratch with zero register spill (fused 512E router+plan saves `1.01 ms` on `60`-core `apple8`). Bucketed 4-bucket TensorOps planning (`MoeTensorPrefillScratch::tiles_128`) MUST allocate `+ MAX_MOE_EXPERTS` tile-header headroom (`max_assign.div_ceil(32) + MAX_MOE_EXPERTS`). `[MEASURED]`
     - **Cold Sparse-MoE Prefill Chunk Width (`512 -> 1024 -> 2112` rows, `E = 128, top_k = 8`, `40c` `apple10 / metal4`)**: Raising cold prefill chunks from `512 -> 1024` rows lifts `2048`-suite cold prefill **`2,266.4 → 2,979.1 tok/s` (`+31.4%`)** baseline and **`2,220.8 → 2,740.8 tok/s` (`+23.4%`)** `+dflash2` (with `LogitMode::LastRowPerLane` avoiding `[T, V]` `lm_head` waste); raising further to `PREFILL_COLD_BLOCK_ROWS = 2112` halves weight streaming passes on `~4,191`-token prompts (`4 -> 2` passes) and lifts `2048`-suite cold prefill to **`3,398.9 tok/s`** (`bf16`), **`3,401.3 tok/s`** (`bf16 +dflash2`), and **`3,521.4 tok/s`** (`int8` W4A8; `8× +dflash2` **`446.27 tok/s`**). `[MEASURED]`
3. **Apple Silicon UMA vs. discrete PCIe & macOS VM residency**:
   - CPU and GPU share one physical DRAM controller: splitting cold experts onto CPU steals GPU DRAM bandwidth and loses to GPU execution from `StorageModeShared`.
   - Cap pageable anonymous (`MAP_ANON`) streaming arenas at **~60% of RAM** (vs **~70%** for clean file-backed `mmap`) to avoid `vm_page_filecache_min` compressor storms; grow in `1.5 GiB` increments checking live `free + purgeable + file_backed` headroom.
   - Alias transient prefill scratch into the tail of LRU expert caches during large prefill chunks so scratch does not stack on top of resident experts.
   - When SSD streaming (`~3–7 GB/s` NVMe vs `~546 GB/s` UMA) is unavoidable, bypass the OS page cache via `MetalIoTransport` (`MTLIOCommandQueue` + `MTLIOFileHandle`) or `PreadTransport` (`F_NOCACHE` + `F_RDAHEAD=0`) into bounded per-layer `MoeSlotPool` buffers (`[slot_count, ...]`) plus one shared cross-layer untracked split-interleave staging buffer (`moe_interleave_w13_slots`) when checkpoints store split `gate_proj`/`up_proj` tensors.
4. **`[MEASURED]` Apple M5 Max (`apple10 / metal4`, macOS 26.6, `24` physical / `48` virtual looped MoE layers, `E = 128, top_k = 8`, `12.8 GiB` routed experts, split `gate_proj`/`up_proj` with unaligned safetensors offsets `file_offset % 16 == 9`, cross-shard layers, steady-state `128`-token decode via `genie serve`, `100.0%` greedy parity vs `FullResident` across all caps)**:

| Residency Cap | Resident Expert Slots | `MetalIoTransport` (`MTLIOCommandQueue`) | `PreadTransport` (`F_NOCACHE` + `F_RDAHEAD=0`) | `MTLIO` vs `pread` |
| --- | --- | ---: | ---: | ---: |
| **`FullResident`** (`100%`) | `12.8 / 12.8 GiB` (`100%`) | `83.9 tok/s` (`105.3 tok/s` `+spec`) |  | baseline |
| **`7 GiB`** (`54%` slots) | `7.0 / 12.8 GiB` (`54%`) | **`43.2 tok/s`** | `35.7 tok/s` | **`1.21×`** |
| **`3.5 GiB`** (`26%` slots) | `3.4 / 12.8 GiB` (`26%`) | **`36.9 tok/s`** (**`42.4 tok/s`** `+spec`) | `25.0 tok/s` | **`1.48×`** |
| **`900 MiB`** (`slots == top_k`) | `0.9 / 12.8 GiB` (`7%`) | **`24.4 tok/s`** | `12.6 tok/s` | **`1.94×`** |

   - `MTLIOCommandQueue` sustains a `1.21×–1.94×` steady-state decode advantage over `F_NOCACHE` POSIX `pread` even on unaligned `file_offset % 16 == 9` split-projection shards, widening as miss rate approaches `100%` (`slots == top_k`). `[MEASURED]`
   - On `FullResident` (`Auto` when weights fit in UMA), keeping `GpuExpertsBackend::Resident` zero-indirection with zero slot pool, staging, or I/O queue allocations produces `<= 0.5%` (noise-floor) delta across plain decode, `+spec` verify, `8×` concurrency, and `PF2048`. `[MEASURED]`

## When Needed (Trigger)
- **Indirect Grouped MoE GEMV (`M = 1..=8` on `apple10 / metal4`; `M = 1..=16` on non-TensorOps families)**: single-token decode, small-batch continuous decode (`M = 2..=8`), and single-lane `block = 8` speculative verification where specialized `_m1` and `_m8` kernels run with zero stack spills.
  - Single-TG `moe_route_topk_plan_indirect_gemv_f32` (`256` threads, `2 KiB` SRAM staging of `topk_ids` / `topk_weights`, `0.60 ms/48L` on M5 Max) fuses `moe_route_topk_f32` + `moe_plan_indirect_gemv`, eliminating `48` router-to-planner device barriers per step; on non-TensorOps HMMA families (`apple8`), `chunk_m8` decomposes `M = 9..=16` into `<= 8`-token indirect GEMV sub-tiles so `acc[8]` never spills. `[MEASURED]`
- **Layer-First 3-Bucket (`{64, 32, 16}`) / Single-Wave `only_m16` Grouped MoE GEMM (`T > 8` on `apple10 / metal4` TensorOps; `T > 16` on HMMA families)**:
  - Maintain one single-layer activation buffer `[T, D]` (`~18.9 MiB` FP32 / `~9.4 MiB` FP16 at `T = 2048, D = 2304`), advance all `T` tokens through layer `v` (attention/conv + deterministic `moe_plan_tensor_4b_small` / 3-pass `hist -> scan/bucket -> place` + Grouped MoE GEMM), then proceed to `v + 1`. Every expert weight matrix streams at most **once** per layer pass regardless of `T`.
  - On `apple10 / metal4`, crossover drops from `T > 16` to **`T > 8`**, and for **`T = 17..=32`** (`4×` multi-lane verify, `E = 128, top_k = 8`, average `1.5` tokens/expert), `moe_plan_tensor_4b_small` (`only_m16` mode) decomposes rare `17 <= cnt <= 32` experts into two zero-SRAM `BM = 16` `m16` tiles instead of launching separate `m32` `w13` + `w2` indirect dispatches (`96` serial dispatches + wave drains eliminated per step, saving **`~2.0 ms/step`** and lifting `4×` speculative throughput from `263.6 → 273.1 tok/s` on M5 Max). `[MEASURED]`
  - **Refuted on `apple10 / metal4`**: (a) routing `M = 9..=16` through `chunk_m8` Indirect GEMV regresses `2×` speculative throughput from `176.2 → 153.0 tok/s` vs `moe_gemm_w13_situ_q4_idx_tensor_m16`; (b) `simdgroup_float8x8` `moe_gemv_w13_situ_q4_mma_r8` at `M = 2..8` is `+0.56 ms/48L` slower than `_m8` + `moe_gemv_w2_q4_hw2_bf16_r8`. `[MEASURED]`
- **When NOT to use**:
  - Never dispatch `moe_gemm_*` at `M <= 8` (where register-specialized `_m1` / `_m8` Indirect GEMV saturates `405–556 GB/s` with zero tile padding), or at `M = 9..=16` on non-TensorOps HMMA families (`93.75%` TG-SRAM tile padding waste).
  - Never merge multiple sequential loop passes over shared physical layers when pass `p + 1` causally depends on pass `p`'s completed depth outputs or accumulated residual banks.

## Data Orchestration & Minimal MSL Pattern
When `w13` (`[E, 2 * inter, D]`) stores interleaved `(gate, up)` rows `(2*j, 2*j+1)`, Apple's `simdgroup_matrix<float, 8, 8>` maps each lane's `thread_elements()` (`float2 frag`) to consecutive columns `(c0, c0 + 1)` with `c0` **guaranteed even** across all three buckets (`BM = 64, 32, 16`). Thus `frag.x` is `gate[j]` and `frag.y` is `up[j]` in the **same lane's registers**, fusing gated activations (`SwiGLU` / softcapped `SITU`) with zero shuffles, zero barriers, and `2×` lower intermediate DRAM traffic (`[N_assign, inter]` `FP16`):

```metal
// 1. Decompose per-expert token count `cnt` into {64, 32, 16} buckets (`moe_scan_and_emit_buckets`):
//    - cnt >= 64 -> full 64-row tiles (`9.5 KiB` TG SRAM: 2x32 staged inside outer BK=64 loop)
//    - rem >  32 -> one  64-row tile; 16 < rem <= 32 -> one 32-row tile (`7.0 KiB`); 1 <= rem <= 16 -> one 16-row tile (`5.75 KiB`).
// 2. Register-pair fused gated activation epilogue (`moe_gemm_w13_*_{m64,m32,m16}`):
#pragma unroll
for (uint mi = 0u; mi < SG_M_TILES; ++mi) {
    uint r = uint(tm + fm) + mi * 8u;
    if (r < valid_m) {
        ulong dst_row = ulong(tinfo.y + r) * ulong(p.inter);
        #pragma unroll
        for (uint ni = 0u; ni < 4u; ++ni) {
            uint c0 = col_base + uint(tn + fn) + ni * 16u; // always even: (2*j, 2*j+1)
            if (c0 + 1u < out_features) {
                float2 gu = acc[mi * 4u + ni].thread_elements();
                float g = p.gate_softcap * precise::tanh(gu.x / p.gate_softcap);
                float u = p.up_softcap * precise::tanh(gu.y / p.up_softcap);
                float act = (g / (1.0f + fast::exp(-g))) * u;
                inter_out[dst_row + ulong(c0 >> 1u)] = half(clamp(act, -65504.0f, 65504.0f));
            }
        }
    }
}
```

- **FP16 saturation (`hsat`)**: Clamp activations into `[-65504.0, 65504.0]` when pre-gathering FP16 inputs/intermediates to prevent `inf * 0 = NaN` poisoning in matrix units.

## Gotchas & Refutations
- **Gotcha — Dynamic array indexing (`float acc[16]` with runtime `for (uint t = 0; t < tok_cnt; ++t)`) in Indirect MoE GEMV**: Even when `tok_cnt == 1`, a runtime-indexed local `float[16]` array inflates register/stack usage across the whole kernel and caps `M = 1` Q4G64 BW at `348.6 GB/s`. Dedicated `*_m1` (2 cols/simdgroup, scalar accumulators, `packed_uint2` + `0x4B000000u` bit-magic unpack) and `*_m8` (scalar `tok_cnt == 1, 2` + statically unrolled `#pragma unroll` `0..8` loop) kernels eliminate spills and reach **`530.2 GB/s`** (`97.1%` peak M5 Max DRAM BW). `[MEASURED]`
- **Refuted — Single `BM = 64` bucket without `{32, 16}` sub-buckets**: At `m_e = 32` (`T = 512, E = 128, top_k = 8`), `BM = 64`-only pads `50%` of every HMMA tile. Adding `BM = 32` (`7.0 KiB`) and `BM = 16` (`5.75 KiB`) eliminates padding at medium `T` and bounds tail waste to `<= 15` rows. `[MEASURED]`
- **Refuted — Staging full `64 × 64` FP16 weight tiles (`18 KiB` TG SRAM)**: Exceeds Apple9/Apple10's `10.6 KiB` 3-TG/core occupancy cliff (`q5_g64_unpack.md`). Keep an outer `BK = 64` scale/bias loop staging two `32`-element half-groups (`9.5 / 7.0 / 5.75 KiB` TG SRAM). `[MEASURED]`
- **Sub-group splitting for narrow `K` GEMV (`K / 64 < 32`, e.g. `inter = 1152 -> 18` groups)**: Assigning 1 group per lane leaves `14/32` (`44%`) lanes idle. Split `Q4/Q6/Q8` into `16`-weight chunks (`72` chunks) and `Q5` into `32`-weight half-groups (`36` halves) to keep all `32` lanes busy. `[MEASURED]`
- **Explicit `indirect_args` buffer memory barrier**: Whenever a GPU planner kernel writes `[u32; 3]` `MTLDispatchThreadgroupsIndirectArguments` earlier in the same `MTLComputeCommandEncoder`, emit `memoryBarrierWithResources` (`Encoder::buffer_barrier`) on `indirect_args` before `dispatchThreadgroupsWithIndirectBuffer`. `[MEASURED]`
- **Dual-source (`ring` + `batch`) sliding-window KV when `T > W`**: Updating a size-`W` SWA ring buffer before batched attention overwrites keys `[0..W)` still needed by early queries. Read `kp < start_pos` from `ring` and `kp >= start_pos` from `batch`, then commit trailing `min(T, W)` slots *after* attention finishes. `[MEASURED]`
- **Refuted — CPU cold-expert offload & OS page-cache `mmap` for SSD streaming on macOS**: CPU offload steals UMA DRAM bandwidth; OS page-cache `mmap` for cold experts triggers `vm_page_filecache_min` compressor storms. Use GPU compute on `StorageModeShared` and `MTLIOCommandQueue` (preferred, `1.21×–1.94×` faster) or `F_NOCACHE` `pread` fallback into a capped `MoeSlotPool`. `[MEASURED]`
- **Gotcha — `MTLIOCommandQueue` / `MTLIOCommandBuffer` autorelease retention on plain Rust threads (macOS 26.6 `IOGPUMetalIOCommandQueue`)**: `new_io_command_queue_with_descriptor` and `queue.command_buffer()` push autoreleased Objective-C objects onto the calling thread's `NSAutoreleasePool`. On plain Rust threads (`std::thread::spawn`, `cargo test` workers) without an active `objc2::rc::autoreleasepool`, autoreleased `MTLIOCommandBuffer`s retain their parent `IOGPUMetalIOCommandQueue` (`4` `com.Metal.IOThreads` GCD threads per queue; `>= 23` queues hits libdispatch's 90-thread soft limit). Wrap both queue creation and command-buffer submission in `objc2::rc::autoreleasepool(|_| { ... })`. `[MEASURED]`
- **Gotcha — `MTLIOCommandBuffer` intra-CB barrier, canonical shard URLs, and host status verification**: Canonicalize symlinked shard paths (e.g., HF Hub cache symlinks) before `new_io_file_handle_with_url`. On concurrent `MTLIOCommandQueue`s, emit `add_barrier()` after all `load_buffer_*` commands before `signal_event_value(...)`. Verify `io_cb.wait_until_completed()` and `status() == MTLIOStatus::Complete` on the host before committing dependent GPU miss waves so an I/O error never triggers a GPU `MTLSharedEvent` watchdog deadlock or reads stale slots. `[MEASURED]`
- **Gotcha — Partial-wave bounds (`wave_assign < total_assign`) & canonical wave scatter (`moe_scatter_wave_y_{f32,bf16}`)**: Keep all `FullResident` GEMV/GEMM inner loops untouched. For streamed partial waves, pass `wave_assign` (never `total_assign`) into `moe_gather_x_half_*`, `encode_bf16_to_i8_g64`, and `moe_grouped_f32_*`, scatter each wave's `[wave_assign, D]` output into canonical `[M * top_k, D]` predicated on `wave_slot_ids[a] != SLOT_ABSENT`, and execute the final top-`k` combine once with identity `assign_to_grouped[a] = a`. For split `gate_proj`/`up_proj` checkpoints, stage raw halves into one shared cross-layer untracked `K_stage`-expert buffer (`Device::buffer_untracked`, excluded from `KeepAliveController`) and interleave `(2*j, 2*j+1)` rows on GPU via `moe_interleave_w13_slots`. `[MEASURED]`
- **Cold prefill chunk width (`T = 512` vs `1024/2112`) on high-expert-count MoE (`E = 128, top_k = 8`)**: At `T = 512`, expected tokens per expert is only `m_e = 32` and a 4K prompt streams the entire expert weight body `8×`; wider cold prefill chunks (`T = 1024..2112`) push tiles into `BM = 64/128` buckets and halve expert weight DRAM passes without changing kernel math. `[MEASURED]`
- **Refuted — `16`-bit `ushort` `c4` Sub-Chunking on `Q4G64` `w2` (`K = 1152`) vs `32`-bit `uint` `c8` on `w13` (`K = 2304`)**:
  - In `moe_gemv_w13_situ_q4_{m1,m8}` (`K = 2304`), `c16` (`2304 / 16 = 144 = 4.5 × 32`) wastes `50%` of lanes on wave 5; switching to `c8` (`1` `uint` = `8` nibbles/lane, `2304 / 8 = 288 = 9 × 32`, `0%` tail-lane idle waste) speeds up `m1` (`2.70 → 2.53 ms`) and `m8` (`9.00 → 8.28 ms`).
  - Applying `c4` (`1` `ushort` = `4` nibbles/lane, `1152 / 4 = 288 = 9 × 32`) to `w2` (`K = 1152`, where `c16` already divides `1152 / 16 = 72` into `3` waves) triples loop iterations (`3 → 9`) with narrow 16-bit L1 loads and **regresses** `m1` (`1.44 → 1.69 ms`) and `m8` (`7.43 → 8.17 ms`). Keep `c16` (`uint2` 64-bit loads) on `K = 1152`. `[MEASURED]`
- **`top_k = 16` BF16 `moe_combine_topk_bf16` cancellation noise & `ClampedSwiGlu` NaN preservation**: Summing `16` BF16 expert outputs of opposite signs produces elementwise cancellation spikes in synthetic fixtures; validate `moe_combine_topk_bf16` using relative L2 error (`rel_l2`) + cosine similarity (`cos_sim >= 0.999`) alongside strict `ClampedSwiGlu` negative controls (`limit`-exceeding weights so unclamped `SwiGlu` fails immediately). Use ternary comparisons `(silu(g) < limit) ? silu(g) : limit` + `(u < -limit) ? -limit : ((u > limit) ? limit : u)` rather than `clamp(...)`/`fmin(...)` when `NaN` propagation must match CPU IEEE-754 ordering under `-ffast-math`. `[MEASURED]`

## Verification & Provenance
- `cargo test -p metal --test test_inkling2_kernels` — **`7/7 PASS`** on Apple M5 Max (`apple10 / metal4`, macOS 26.6): Indirect Grouped GEMV (`< 1e-4`) and Grouped GEMM (`< 3e-3`) vs FP64 CPU oracle across `Q4G64/Q5G64/Q6G64/Q8G64/BF16/F32`, unaligned tails, subnormal/NaN guards, dual-source `T > W` SWA, kernel manifest checks, and negative controls.
- `cargo test -p metal --lib moe_512_experts_router_and_clamped_swiglu_gemv_gemm_tensor_parity` + `make verify gate` (`moe_e512_clamped`) on Apple M5 Max (`40c`) and Apple M2 Ultra (`60c`–`76c`).
- `cargo test -p metal --lib io::tests` (`5/5 PASS`) and `cargo test -p metal --lib moe_pool` (`3/3 PASS`) — verify `MetalIoTransport` vs `PreadTransport` (including unaligned `mod 16 == 9` offsets and fault-injection rejection), `moe_scatter_wave_y_{f32,bf16}`, `moe_interleave_w13_slots`, and partial-wave/4-wave `slots == top_k` bit-exact parity across all 6 precisions.
- `cargo test --release -p metal --test test_inkling2_kernels bench_inkling2_moe_m5_max -- --ignored --nocapture` — **`PASS`** (M5 Max Roofline table above).
