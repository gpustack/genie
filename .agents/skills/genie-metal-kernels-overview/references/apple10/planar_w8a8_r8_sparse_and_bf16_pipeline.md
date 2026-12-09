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

### Invariants & Gotchas
- **UMA budget & decode-layout retention**: Guard planar repacking with a UMA budget check (`PlanarRepackBudget`) that falls back cleanly to zero-copy row-major `AffineG64`. Production loaders (`repack_affine_to_planar_private`) keep the original `AffineG64` source buffers resident alongside `StorageModePrivate` planar prefill tiles for `M <= 16` decode/verify (`upload_linear_planar_streaming` / `repack_affine_to_planar_releasing_source` are available for prefill-only paths that drop sources per layer). Observed total model load overhead for `40L` planar repacking is `+264 ms` (`3,443 → 3,707 ms`).
- **Typed boundaries**: Route planar and `W8A8`/`W6A8` prefill strictly through strongly typed activation views (`RawBf16Act`, `RawF16Act`, `W4A8Int8Act`) with explicit vector buffer-offset alignment checks (`16 B` `uint4*`/`float4*`, `8 B` `half4*`/`uint2*`, `4 B` `uint*`/`float*`, `2 B` `ushort*`).

---

## 2. 8-Row Tile-Union Block-Sparse GQA (`_r8`) & BF16 Indexer

In `M_tok = 1` block-sparse prefill, adjacent queries select `80–90%` identical top-k KV blocks yet independently re-read KV from DRAM. Unioning top-k block bitmasks across `8` consecutive query rows (`block_sparse_tile_list_r8`) and executing `block_sparse_gqa_tensor_hd256_{int8,bf16}_r8` with per-row bitmask masking inside softmax guarantees exact mathematical equivalence to `M_tok = 1` (`max_diff = 1.08e-5` on `49K` Int8 `2048-tok × 10L`):

- `[MEASURED]` Sparse GQA (`49K`, `2048-tok × 10L`, Int8 KV): `62.87 ms → 30.89 ms` (**`2.04×`**, `25.6 TFLOPS`, reaching the Apple10 compute roofline vs `21.4 TFLOPS` `M_tok = 1`).
- `[MEASURED]` BF16 fused indexer microbenchmark (`block_pool_rmsnorm_mrope_bf16`, `block_indexer_q_*_bf16`, `block_indexer_score_tensor_bf16`): `10.34 ms → 6.19 ms` (**`1.67×`**; verified in `make verify` and unit benchmarks, pending end-to-end session wiring).
- `[MEASURED]` Combined `10L` sparse attention + BF16 indexer + topk microbenchmark: `86.83 ms → 50.94 ms` (**`1.70×`**).
- **Naming invariant**: Always use `_r8` (NEVER `_m8`) for the 8-query-row tile-union family per `AGENTS.md`. Fall back cleanly to `M_tok = 1` when `rows < 8`.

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
