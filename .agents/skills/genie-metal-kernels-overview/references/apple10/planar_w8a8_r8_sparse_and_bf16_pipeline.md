# Apple10 Planar Q6/Q8, W8A8/W6A8 Prefill, 8-Row Tile-Union Sparse GQA, BF16 Pipeline & Awake-Spin

- **Hardware Target**: `MTLGPUFamily::Apple10` + `MTLGPUFamily::Metal4` (M5 Max 40-core, `543–558 GB/s` cold-DRAM `stream_ro_uint4` `B_meas`, `~56–88 TFLOPS` matrix compute).
- **Provenance**: `[MEASURED]` via `make verify`, `make verify roofline`, `GENIE_TRACE_ATTRIBUTION=kernel`, and 900s `c = 2` `128K` concurrent serving replays on `40L` hybrid (`30 GDN + 10 block-sparse GQA`, `4-stream HC`, `Q4/Q6/Q8G64` mixed precision, `10.7 GiB` disk n-gram table).

---

## 1. 64-Column Planar `Q6G64`/`Q8G64` Repacking, `W8A8`/`W6A8` Prefill & Sibling Fusion

Row-major affine `Q6G64`/`Q8G64` checkpoints scatter consecutive lane loads by `3–12 KiB` and keep `(scales, biases)` in separate buffers. Load-time repacking into 64-row column-major `StorageModePrivate` planar tiles with interleaved `(scale, bias)` metadata (`q6_repack_planar_g64`, `q8_repack_planar_g64`) plus `int8 × int8 → int32` `matmul2d` (`q8_planar_matmul_tensor_w8a8*`, `q6_planar_matmul_tensor_w6a8*`) and fused sibling projections (`planar_sibling_matmul_tensor_*`, `planar_gate_up_swiglu_tensor_*`) delivers `[MEASURED]` `M = 2048` prefill wins:

| Workload (`M = 2048`, Apple10) | Baseline Row-Major | Planar / `W8A8` / Sibling | Speedup / Throughput |
| --- | ---: | ---: | --- |
| `Q6G64` `4096 × 4096` | `1.374 ms` | `0.803 ms` | **`-41.6%`** (`85.56 TFLOPS`) |
| `Q6G64` `6144 × 4096` | `1.989 ms` | `1.167 ms` | **`-41.3%`** (`88.34 TFLOPS`) |
| Sibling `q\|k\|v` (`Q6G64`) | `2.326 ms` | `1.210 ms` | **`-48.0%`** |
| Recurrence sibling `qkv\|z\|b\|a` | `1.789 ms` | `1.034 ms` | **`-42.2%`** |
| `Q8G64` `W8A8` `4096 × 4096` | `1.422 ms` | `0.829 ms` | **`-41.7%`** (`82.92 TFLOPS`) |
| `Q8G64` `W8A8` `256 × 4096` (HC down) | `0.217 ms` | `0.098 ms` | **`-54.8%`** |
| `Q8G64` `W8A8` `4096 × 256` (HC up) | `0.098 ms` | `0.054 ms` | **`-44.8%`** |

### Register-Direct `BN = 32` Planar `M16`/`R8` Verify (`rows <= 32`) & Row-Major Crossover
- Register-direct `BN = 32` (`0 B` weight SRAM, `4×`-MLP group loads, `half4` + 1 `simd_shuffle_xor` activation pairing, compile-time `HAS_UPPER_HALF = false` `_r8` fast path for `rows <= 8`) planar `Q6G64`/`Q8G64` and mixed sibling verify kernels (`{q6,q8}_planar_matmul_tensor_{f16a,bf16a}_sk{4,8}_{r8,m16,r32}*`, `planar_sibling_matmul_tensor_{f16a,bf16a}_sk{4,8}_{r8,m16,r32}*`) are **`2.4×–6.2×` faster** than `BM = 64` planar prefill kernels across `rows ∈ {2, 8, 16, 24, 32}` (`max_tg = 1024`).
- `[MEASURED]` Cold-DRAM M5 Max (`200 MiB` ring) vs row-major `AffineG64` `sg_tensor` (`M16`/`R8`):
  - **Verified planar wins**: 4-way fused `Q6` sibling (`4096|512|512|128 × 2048`): `M = 2`: `21.46 → 19.47 µs` (**`-9.3%`**), `M = 8`: `21.47 → 19.67 µs` (**`-8.4%`**), `M = 24`: `26.93 → 26.49 µs` (`-1.6%`); `Q6 2048 × 512`: `M = 2`: `3.73 → 3.46 µs` (**`-7.2%`**), `M = 8`: `3.76 → 3.52 µs` (**`-6.3%`**), `M = 24`: `5.22 → 5.01 µs` (**`-4.0%`**); `Q8 2048 × 4096`: `M = 2`: `18.44 → 17.84 µs` (`-3.2%`); `Q6 512 × 2048`: `M = 24`: `8.05 → 7.55 µs` (`-6.2%`); `Q6 32 × 2048`: `M = 24`: `7.70 → 7.04 µs` (`-8.6%`).
  - **Verified crossover (keep wide `N >= 2048, K >= 2048` on row-major `sg_tensor` for `rows ∈ 9..=32`)**: Row-major `sg_tensor_sk{4,8}_{m16,r32}` already reaches `455–480 GB/s` (`~85%` of M5 Max cold DRAM) via 4-lane contiguous reads with zero activation shuffles. Planar's INT8-paired even/odd lane layout (`(k0,k2,k4,k6)` vs `(k1,k3,k5,k7)`) requires `1` `simd_shuffle_xor` + `half2` swizzle per active `A` row-half plus `nn_planar_q6_expand_lane` (`12` bit-ops/step), regressing wide `M = 16..32` shapes by `+5–25%` (`6144|4096|32|32 × 2048` at `M = 16`: `37.11 µs` row-major vs `44.11 µs` planar). Gate planar `M16`/`R8` strictly to shapes/row regimes verified faster.

### Invariants & Gotchas
- **Roofline verification**: `genie-verify roofline` gates 64-col `StorageModePrivate` planar `Q6G64`/`Q8G64` across `M ∈ {32, 64, 512}` (`q{6,8}_g64_planar_m{32,64,512}`) using the live `(B_meas, T_meas)` hardware-sensed Roofline floor (`BM = 64` active tile compute span at `M = 32`, `W6A8`/`W8A8` compute-bound prefill at `M = 64, 512`): `[MEASURED]` Apple M5 Max (`4096 × 2048`): `q6_g64_planar_m512 = 64.9 GB/s` (`105 µs`, `1.79×` over row-major `36.3 GB/s`), `q8_g64_planar_m512 = 86.0 GB/s` (`104 µs`, `1.78×` over row-major `48.3 GB/s`).
- **UMA budget & decode-layout retention**: Guard planar repacking with a UMA budget check (`PlanarRepackBudget`) that falls back cleanly to zero-copy row-major `AffineG64`. Production loaders (`repack_affine_to_planar_private`) keep the original `AffineG64` source buffers resident alongside `StorageModePrivate` planar prefill tiles for `M <= 16` decode/verify (`upload_linear_planar_streaming` / `repack_affine_to_planar_releasing_source` are available for prefill-only paths that drop sources per layer). Observed total model load overhead for `40L` planar repacking is `+264 ms` (`3,443 → 3,707 ms`).
- **Typed boundaries**: Route planar and `W8A8`/`W6A8` prefill strictly through strongly typed activation views (`RawBf16Act`, `RawF16Act`, `W4A8Int8Act`) with explicit vector buffer-offset alignment checks (`16 B` `uint4*`/`float4*`, `8 B` `half4*`/`uint2*`, `4 B` `uint*`/`float*`, `2 B` `ushort*`).

---

## 2. 8-Row Tile-Union Block-Sparse GQA (`_r8`) & BF16 Indexer

In `M_tok = 1` block-sparse prefill, adjacent queries select `80–90%` identical top-k KV blocks yet independently re-read KV from DRAM. Unioning top-k block bitmasks across `8` consecutive query rows (`block_sparse_tile_list_r8`) and executing `block_sparse_gqa_tensor_hd256_{int8,bf16}_r8` with per-row bitmask masking inside softmax guarantees exact mathematical equivalence to `M_tok = 1` (`max_diff = 1.08e-5` on `49K` Int8 `2048-tok × 10L`):

- `[MEASURED]` Sparse GQA (`49K`, `2048-tok × 10L`, Int8 KV): `62.87 ms → 30.89 ms` (**`2.04×`**, `25.6 TFLOPS`, reaching the Apple10 compute roofline vs `21.4 TFLOPS` `M_tok = 1`).
- `[MEASURED]` BF16 fused indexer (`block_pool_rmsnorm_mrope_bf16`, `block_indexer_q_*_bf16`, `block_indexer_score_tensor_bf16`, wired end-to-end into session prefill, decode/verify, tree compaction, and full/chunked prefix snapshots with clean `ActivationFormat::Fp32` fallback): `10.34 ms → 6.19 ms` (**`1.67×`**; verified in `make verify` and end-to-end GPU parity).
- `[MEASURED]` Combined `10L` sparse attention + BF16 indexer + topk microbenchmark: `86.83 ms → 50.94 ms` (**`1.70×`**).
- `[MEASURED]` Speculative-tree `r8` block-sparse GQA (`block_sparse_gqa_tree_buf_tensor_hd256_{int8,bf16}_r8`, `block_sparse_tile_list_r8` tree-tail mode via `tree_base_plus1`, `tokens in 2..=16`, `anc_masks_buf` masking on `[tree_base..tree_base+16)`): matches `M_tok = 1` within `5.1e-4` across `tokens ∈ {2, 5, 8, 16}` (`splits = 1, 4`) in `make verify`; at `10L × 2` distinct lanes × `8` tree rows (`32K` KV, `topk = 512`, `94%` prefix overlap), `Int8` cuts `1.260 → 1.218 ms` auto (`1.143 ms` at `splits = 20`, `0.808 ms` attention+combine vs `0.335 ms` `q_bf16_r8 + tile_list_r8` prepass).
- `[MEASURED]` Multi-lane batched block-sparse tree verify (`<= 8` lanes, `block_indexer_q_f32_mrope_bf16_batched8` + `block_indexer_score_bf16_batched8` + `block_indexer_topk_batched8` + `block_sparse_q_bf16_r8_batched8` + `block_sparse_tile_list_r8_batched8` + `block_sparse_gqa_tree_buf_tensor_hd256_{bf16,int8}_r8_batched8` + `block_sparse_gqa_split_combine_batched8`): packs all active lanes into 1 launch per stage per layer with disjoint per-row scratch slices (`140 → 70` dispatches at `10L × c = 2`, `W = 8`, `32K` Int8 KV, `topk = 512`), cutting GPU time from `2.868 ms` (`splits = 20/lane`) to **`2.329 ms`** (`splits = 10` across both lanes, **`-18.8%`**) with `<= 1e-3` parity vs single-lane reference across mixed sparse+dense lanes and both `Bf16`/`Int8` KV.
- `[MEASURED]` Batched Phase-0 tree compaction (`capture_compact_tree_rows_batched8` + `gdn_compact_tree_pending_batched30` + `qsa_compact_tree_kv_batched10` inside one `with_concurrent` block, followed by concurrent BF16 block pooling): replaces `~100` sequential tiny per-layer/per-lane Phase-0 barriers (`5` capture slots + `30L` deferred recurrence slabs + `10L` sparse-attention KV caches × `c = 2`) with `5` concurrent batched launches, cutting Phase-0 latency from `549.2 µs` to **`217.2 µs`** (**`-60.5%`**, **`2.53×`** speedup, bit-exact parity).
- `[MEASURED]` Batched multi-lane tree GDN deferred verify (`gdn_deferred_prep_tree_f32_batched8` + `gdn_step_tree_wy_deferred_batched8`, mixed tree & linear-chain lanes `<= 8`, `6.6 KiB` SRAM `160`-thread WY solver): cuts `30L × c = 2` (`2 × 8` rows, `Hk = 16, Hv = 32, Dk = Dv = 128`) from `450` dispatches (`2.666 ms`, including `240` `copy_f32` round-trips) to `60` dispatches (**`1.496 ms`**, **`1.78×`** faster, `< 1e-4` vs single-lane reference).
- `[MEASURED]` Extending `q6_matmul_gate_up_swiglu_sg_tensor_sk8_m16_to_f16` along `grid.y = rows.div_ceil(16)` (`rows <= 32`) keeps `17..=32`-row concurrent verify on `RawF16` end-to-end across HC `Fast Path 2c` and concurrent MoE/shared-expert overlap.
- **Naming invariant**: Always use `_r8` (NEVER `_m8`) for the 8-query-row tile-union family per `AGENTS.md`. Causal prefill falls back cleanly to `M_tok = 1` when `rows < 8`; speculative tree verify routes `r8` for `tokens >= 2` (`HD = 256`, `Bf16`/`Int8`, strict `16 B` alignment).

---

## 3. BF16 Inter-Op Activation Pipeline (`RawBf16Act`) with FP32 Residuals

Keeping only multi-stream residual tensors (`4 × H`) and recurrent state in FP32 while moving inter-op activations (`normed`, `mixed`, `branch`, `GDN WY`, `MoE`) onto `RawBf16Act` eliminates dual FP32+FP16 norm writes:

- `hc_inject_scale_add_rmsnorm_bf16` writes only updated FP32 streams + BF16 normalized output (`168 MiB` vs `240 MiB` per `2048`-token chunk, `-30%` HC DRAM traffic), alongside `grouped_rmsnorm_bf16`, `hc_split_silu_inject_to_bf16`, `hc_gated_mix_bf16`, `gdn_norm_sigmoid_to_bf16`, and `mul_sigmoid_to_bf16`.
- `[MEASURED]` `2048`-token `40L` chunk GPU time dropped from `~610 ms` to **`343.56 ms`** (`1.78×` end-to-end chunk GPU speedup combining planar `Q6`/`Q8`, `W8A8`/`W6A8`, `_r8` sparse GQA, and BF16 HC) with `0` numerical drift (`hc_bf16_pipeline` `max_abs = 0.00781`, full `40L` GPU parity `17/17`, zero output collapse over `134` `900s` concurrent turns).

---

## 4. Host/GPU Overlap, Bulk Table Packing, Paged KV & Unattached `MTLResidencySet`

- **Bounded GPU Awake-Spin (`host_step_awake_spin` / `HostStepGpuMode::Awake`)**: Dispatches a bounded spin kernel (`max_spin_iters`) polling a host-signaled atomic word (`READY` / `ABORT`, Metal 3.2+ system-coherent fence with Metal 3.1 fallback) over a `64`-slot `16 B`-aligned ring, with RAII `ABORT` writes on every error, panic unwind, timeout, and `Drop` path so macOS GPU watchdog can never hang.
- **Bulk sequential packing for disk-backed quantized lookup tables**: Never build multi-GiB single-`pread` caches (`weights-cache/<weights_key>/ple-rows.bin`) via per-row `F_NOCACHE` `pread` loops (`450M` tiny syscalls stalled at `1.4 MB/s`, `> 180s`). Bulk-reading contiguous `65,536`-row segment chunks (`3` sequential syscalls/chunk) + in-RAM interleaving + `16 MiB` `BufWriter` cuts a `10.7 GiB` build to `~10s` one-time (`~300×` faster) and `< 1 ms` open on subsequent starts.
- **Demand-paged KV arena (`PagedArenaPool`) + opt-in unattached `MTLResidencySet` (`10s` heartbeat)**: Eliminates `65K → 131K` monolithic buffer doubling cliffs; `[MEASURED]` `900s` `c = 2` `128K` concurrent serving held `Peak RSS = 9.56 GiB` (`0` errors) and cut `TTFT avg/p50/p99` to `818 / 419 / 5,623 ms` with `Request Latency p50/p90/p99 = 2.91 / 8.97 / 25.79 s`.
