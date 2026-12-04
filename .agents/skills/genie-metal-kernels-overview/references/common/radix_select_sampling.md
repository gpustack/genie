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
- **Multi-Threadgroup Tiled `sample_max_partial` & `sample_exp_sum_partial`** `[MEASURED]`:
  - Dispatching `sample_max_partial` and `sample_exp_sum_partial` as a single `256`-thread threadgroup (`LANES = 256`) under-utilizes wide Apple Silicon GPUs (`1/40` cores on M5 Max, `1/76` on M2 Ultra), taking `~203–211 µs` per row (`3.10 ms` per 8-row verify block / `6.79 ms` per 16-row verify block at `V = 248,320`).
  - Splitting both reductions across `tiles = vocab.div_ceil(2048).clamp(1, 64)` threadgroups of `256` threads with 4× unrolled coalesced loads and two-level `simd_{max,sum}` + 8-slot `threadgroup float` reduction into `partial[tile]` (`<= 64` floats, reusing `max_partial`) matches `sample_radix_*_partial` bandwidth (`~6 µs`/row) while keeping `sample_max_final`, `sample_spec_reject`, and `sample_tree_reject` unchanged.
- **Lossless Speculative Rejection Sampling (`sample_exp_sum_partial`, `sample_spec_reject`, `sample_tree_extract_cands`, `sample_tree_reject`)** `[MEASURED]`:
  - Under stochastic sampling (`temperature > 0`), exact-draw matching (`target_draw == draft_token`) caps acceptance at `p(draft_token)` even for a perfect drafter (`q == p`).
  - Linear chains: multi-TG `sample_exp_sum_partial` (`tiles <= 64` threadgroups × `256` threads reusing `max_partial`) + single-simdgroup `sample_spec_reject` evaluates Leviathan rejection (`u * q(x_d) <= p(x_d)`) and on rejection rewrites only the `<= 32` drafter candidates' scores in place to `max_s + log(max(0, exp(scores[c] - max_s) - Z * q(c)))` (or `-INFINITY`), leaving all non-candidate tokens (`q = 0`) untouched so the existing `sample_draw + argmax` samples directly from `norm(max(0, p - q))` with zero full-vocabulary residual copies (`16 KiB` extra scratch per sampler). Verified lossless across `8,000` GPU draws in `gpu_spec_reject_is_lossless_and_respects_filters_and_bans`.
  - Speculative trees (multi-child branching, up to `32` rows): `sample_tree_extract_cands` gathers per-node target scores for drafted child token IDs and `sample_tree_reject` runs sequential multi-child rejection sampling (`p^{(k)} = norm(max(0, p^{(k-1)} - q_k))` across siblings in a single command buffer without reading full-vocab logits back to CPU), updating the final rejected node's residual scores in place for exact bonus-token sampling from `norm(max(0, p - sum_k q_k))`.
- **Fused 2-Dispatch Batched `top_k <= 32` Tree Rejection & Draw (`sample_topk32_partial`, `sample_topk32_tree_reject`)** `[MEASURED]`:
  - When `1 <= top_k <= 32`, `temperature > 0`, and dynamic history penalties are neutral, looping the general radix path serially over `W` rows issues `~25–28` full-vocab dispatches per row (`~400` serial dispatches at `W = 16`, including 9 full-vocab `top_p` radix passes over `<= 32` surviving finite entries).
  - Replacing the serial loop with two batched dispatches across all `W <= 32` rows simultaneously eliminates all full-vocab `scores` writes and collapses `~400` dispatches to `2`:
    1. `sample_topk32_partial`: `(tiles, W)` threadgroups of `256` threads (`tiles = vocab.div_ceil(4096).clamp(1, max_tiles)` with `max_tiles = 32` at `W = 1`, `16` at `W = 2..=16`, `8` at `W > 16`) scan `logits[row, :]` once with 4× unrolled coalesced loads, keeping a 32-lane register-resident sorted top-`K` per simdgroup (`simd_ballot` + `simd_shuffle_up` parallel insertion with monotonic threshold skip) plus `excl_max` (largest excluded finite score), merging the 8 simdgroups into `260 KiB` total device scratch (`partial_val`, `partial_idx`, `partial_excl`).
    2. `sample_topk32_tree_reject`: `(1, W)` threadgroups of `256` threads merge the `tiles` sorted lists per row into the global top-`K`. Whenever `excl_max < top[K - 1]` (no boundary tie spilling past `K`), simdgroup 0 applies exact `top_p` (`simd_prefix_inclusive_sum`), `min_p`, multi-child rejection (`SpecInfer` Theorem 4.1), and residual/bonus Gumbel draw entirely in registers/SRAM without rereading global logits. On a rare exact boundary tie (`excl_max >= top[K - 1]`), all `256` threads scan the row once in parallel to count and draw over all tied tokens, preserving bit-for-bit parity with the CPU reference even on all-equal rows.
  - On Apple10 (`40`-core, `cargo test --release -p sampling --lib bench_fused_topk32_vs_radix_tree_reject -- --ignored --nocapture --test-threads=1`, `T = 0.6, top_k = 20, top_p = 0.95`):
    - `V = 200,704`: in-CB GPU `W = 1` **`0.157 -> 0.084 ms`** (`1.87×`), `W = 8` **`1.090 -> 0.089 ms`** (**`12.20×`**, saving `1.000 ms`), `W = 16` **`2.158 -> 0.110 ms`** (**`19.58×`**, saving `2.048 ms`), `W = 32` **`4.328 -> 0.115 ms`** (**`37.51×`**, saving `4.213 ms`).
    - `V = 248,320`: in-CB GPU `W = 1` **`0.162 -> 0.070 ms`** (`2.30×`), `W = 8` **`1.165 -> 0.088 ms`** (**`13.19×`**, saving `1.076 ms`), `W = 16` **`2.295 -> 0.113 ms`** (**`20.28×`**, saving `2.182 ms`), `W = 32` **`4.586 -> 0.123 ms`** (**`37.14×`**, saving `4.463 ms`).
    - Standalone end-to-end (including command-buffer submit + readback) at `V = 248,320`: `W = 8` `1.307 -> 0.227 ms` (`5.77×`), `W = 16` `2.465 -> 0.253 ms` (`9.74×`), `W = 32` `4.794 -> 0.277 ms` (`17.32×`).

## When Needed (Trigger)
- `sample_topk32_{partial,tree_reject}`: any stochastic decode, batched row draw, or multi-child speculative tree verify step (`temperature > 0`, neutral dynamic penalties, `1 <= top_k <= 32`, `rows <= 32`) across `apple7`–`apple10+` (`metal3.1` / `metal4`).
- General 4-pass MSB radix path (`sample_radix_{topk,topp}_*`): fallback for `top_k == 0`, `top_k > 32`, or active repetition/presence/frequency penalties across all vocab sizes (`V = 1..10M+`).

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
- **Uniform loop bounds for simdgroup-ballot top-K extraction**: In `sample_topk32_partial`, loop over a threadgroup-uniform `base` (`0, 1024, ...` then `256`-stride tail) rather than per-lane `i + 3*256 < end` so all 32 lanes of every simdgroup execute the exact same number of `simd_ballot` / `simd_broadcast` / `simd_shuffle_up` calls regardless of vocabulary tail alignment.
- **Zero-write single-row / contiguous-step mode**: Pass `base_step` as a constant `ulong` argument when `mode_flags` selects contiguous steps (`encode_row_to_slot` and `encode_draw_rows`) instead of writing a shared device scratch buffer, preventing CPU write-after-encode races when two double-buffered slots are encoded into the same command buffer.
- **Scalar `threadgroup` uninitialized warning under `-Wall -Wextra -Werror`**: Store single-lane-written threadgroup scalars (like `(n, tie_flag)`) in a small `threadgroup uint tg_state[2]` array rather than bare `threadgroup uint` variables to avoid clang `-Wsometimes-uninitialized` across Metal 3.1 and Metal 4.0.

## Verification & Provenance
- `xcrun -sdk macosx metal -std=metal3.1 -Wall -Wextra -Werror -c crates/metal/kernels/sampling.metal -o /tmp/sampling_m31.air` and `-std=metal4.0` (0 warnings).
- `cargo test --release -p sampling --lib -- --test-threads=1` (`53/53 PASS`, including `fused_topk32_tree_reject_matches_cpu_and_radix_across_shapes_ties_and_controls`, `gpu_spec_tree_reject_is_lossless_matches_cpu_reference_and_replays_deterministically`, and `radix_sampling_matches_cpu_reference_on_large_production_vocabs`).
- `cargo test --release -p sampling --lib bench_fused_topk32_vs_radix_tree_reject -- --ignored --nocapture --test-threads=1` on `apple10`/`metal4`.
- `cargo test --release -p sampling bench_radix_vs_bitonic_sampling -- --ignored --nocapture` on `apple10`/`metal4`.
