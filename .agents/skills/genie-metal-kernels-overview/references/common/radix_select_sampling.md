# 4-Pass MSB 8-Bit Radix-Select GPU Sampling (Top-K & Top-P)

> Target family: `common` (`apple7`–`apple10+`) · Metal: `metal3 | metal4`
> Status: `✅ Verified`

## Purpose
Replace the `O(V log^2 V)` full-vocabulary bitonic sort (`171` passes per filter at `V = 201,024`–`248,320`, `342` passes when both `top_k` and `top_p` are active) with 4 coalesced 8-bit MSB radix passes (`sample_radix_topk_{partial,step}` and `sample_radix_topp_{partial,step}`) directly over FP32 logit rows, while preserving exact IEEE-754 rank/nucleus score boundaries and cutting scratch memory `16×` (`2.0 MiB -> 128 KiB`).

## Hardware Fact & Roofline
- **Bitonic Sort Bottleneck (`V = 201,024`–`248,320`, `temperature > 0, top_k = 20, top_p = 0.95`)** `[MEASURED]`:
  - Legacy `sample_prepare` + `2 × 171` `bitonic_step` passes pads `V` to `N = 262,144` (`1 MiB` per buffer) and streams `~344 MiB` of DRAM read+write traffic per row (`~2.75 GiB` per 8-row speculative verify block).
  - On Apple10 (`M5 Max`, `40`-core, `cargo test --release -p sampling bench_radix_vs_bitonic_sampling -- --ignored --nocapture`):
    - `V = 201,024`: 1-row **`2.446 ms -> 0.383 ms`** (**`6.39×`**); 8-row verify block **`17.488 ms -> 1.903 ms`** (**`9.19×`**, saving `15.59 ms`/block).
    - `V = 248,320`: 1-row **`2.352 ms -> 0.408 ms`** (**`5.77×`**); 8-row verify block **`17.673 ms -> 2.114 ms`** (**`8.36×`**, saving `15.56 ms`/block).
- **Threadgroup SRAM & Scratch Footprint** `[MEASURED]`:
  - `sample_radix_topk_partial`: `1,024 B` (`threadgroup atomic_uint tg_hist[256]`), `256` threads/TG, up to `64` tiles (`vocab.div_ceil(2048).clamp(1, 64)`).
  - `sample_radix_topp_partial`: `2,048 B` (`tg_lo[256]` + `tg_hi[256]` carry-safe 64-bit fixed-point mass), `256` threads/TG, up to `64` tiles.
  - `sample_radix_topp_step`: `2,048 B` (`threadgroup ulong tg_mass[256]`, 8-step Hillis-Steele 64-bit inclusive scan without `simd_prefix_inclusive_sum(ulong)`).
  - Device scratch drops from `2 × 262,144 × 4 B = 2.0 MiB` (`sort_a`, `sort_b`) to `2 × 64 × 256 × 4 B + 16 B = 128 KiB` (`radix_partial_lo`, `radix_partial_hi`, `radix_state`).
- **Coalesced `sample_max_partial`** `[MEASURED]`:
  - Changing `sample_max_partial` from strided chunks (`begin = lane * per`, `stride = 1`) to coalesced stride-`lanes` (`for (uint i = lane; i < count; i += lanes)`) eliminates 32-cache-line scatter per simdgroup while keeping the exact same `max` reduction.

## When Needed (Trigger)
- Any stochastic decode or multi-row speculative verify step (`temperature > 0`) with `top_k > 0` and/or `top_p < 1.0`, across all vocab sizes (`V = 1..10M+`) and all Apple Silicon GPU families (`apple7`–`apple10+`).

## Data Orchestration & Minimal MSL Patterns

### 1. `-ffast-math`-Safe Descending Float Key (`sampling.metal`)
```metal
inline bool sample_is_finite(float f) {
    return (as_type<uint>(f) & 0x7F800000u) != 0x7F800000u;
}
inline uint sample_float_to_desc_key(float f) {
    uint b = as_type<uint>(f);
    b = ((b & 0x7FFFFFFFu) == 0u) ? 0u : b; // canonicalize -0.0f -> +0.0f
    uint asc = b ^ ((b >> 31u) != 0u ? 0xFFFFFFFFu : 0x80000000u);
    return ~asc;
}
```
Operating in exact 32-bit descending key space preserves exact ordering for underflowing tails (`[0.0, -1000.0, -1001.0]`) and adjacent scores sharing an exponential (`0.0` vs `f32::from_bits(1)`).

### 2. Carry-Safe 64-Bit Fixed-Point Mass With 32-Bit Threadgroup Atomics
```metal
float d = v - offset;
if (!(d >= -21.5f)) return; // exp(-21.5) * 2^30 < 0.5 -> q == 0, skip exp & atomics
uint q = uint(min(exp(d), 1.0f) * 0x1.0p30f + 0.5f);
if (q == 0u) return;
uint old_lo = atomic_fetch_add_explicit(&tg_lo[bucket], q, memory_order_relaxed);
if (old_lo + q < old_lo) {
    atomic_fetch_add_explicit(&tg_hi[bucket], 1u, memory_order_relaxed);
}
```
Every thread crossing a `2^32` wrap independently adds `1u` to `tg_hi[bucket]`, yielding an exact race-free 64-bit fixed-point sum using only 32-bit `threadgroup atomic_uint` (portable back to Apple7/Metal 3) with zero CAS loops. Exact target mass `ceil(total_mass * top_p)` is computed in 64-bit integer arithmetic (`top_p * 0x1.0p32f` is an exact exponent shift in FP32 for `top_p < 1.0f`), requiring no FP64 support.

## Gotchas & Refutations
- **Cross-simdgroup device-state read/write hazard in `*_step`**: In single-TG 256-thread step kernels (`8` simdgroups), every lane must load `prev_prefix` and `target_rank`/`prev_want` from `device uint* state` **before** the prefix-scan `threadgroup_barrier`. Otherwise a faster simdgroup's winning lane can overwrite `state` before a trailing simdgroup reads the prior pass's state, causing two lanes to match.
- **No `simd_prefix_inclusive_sum(ulong)` in Metal 3**: 64-bit integer simdgroup scans are not available across Apple7–Apple10; use an 8-step `threadgroup ulong tg_mass[256]` Hillis-Steele scan (`2 KiB` SRAM).
- **No FP64 in Metal MSL**: Compute `want = ceil(total_mass * top_p)` via `ulong p_q32 = ulong(top_p * 0x1.0p32f)` and split `(total >> 32) * p_q32 + ((total & 0xFFFFFFFFul) * p_q32) >> 32`, clamped to `[1ul, total]`, guaranteeing by induction that `0 < remaining_want <= total_mass` on all 4 passes.
- **Legacy bitonic kernels retained additively**: Keep `sample_prepare`, `bitonic_step`, `sample_block_sums`, `sample_rank_cutoff`, and `sample_nucleus` in `sampling.metal` and `sampling::KERNELS` so existing kernel-table tests continue to compile and pass without breaking contracts.

## Verification & Provenance
- `xcrun metal -Wall -c crates/metal/kernels/sampling.metal -o /tmp/sampling_check.air` (0 warnings).
- `cargo test -p sampling` (`48/48 PASS`, including `radix_topk_and_topp_edge_cases_match_cpu_reference` and `radix_sampling_matches_cpu_reference_on_large_production_vocabs` at `V = 201,024` & `248,320`, 100% token identity vs `reference::sample`).
- `cargo test --release -p sampling bench_radix_vs_bitonic_sampling -- --ignored --nocapture` on Apple M5 Max (`40`-core, `apple10`/`metal4`).
