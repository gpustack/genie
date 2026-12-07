# Split-K Online Softmax Attention (8-Simdgroup Parallel Reduction)

> Target family: `common` (`apple8`, `apple10`) · Metal: `metal3 | metal4`
> Status: `✅ Verified`

## Purpose
Eliminate long-context single-simdgroup serial stalls in small-Q decode and block-draft attention by splitting the KV context length `K_len` across 8 simdgroups (`256` threads) and merging `(max, sum, weighted_v)` with exact online softmax in threadgroup memory.

## Hardware Fact & Roofline
- When `Q_len` is small (`1..8` rows) and `K_len` is large (`1024..8192`), assigning only 1 simdgroup (`32` threads) per `(query_row, head)` leaves 80%+ of GPU SIMD units idle and serializes the entire KV scan.
- Splitting `K_len` across `SG = 8` simdgroups (`256` threads/threadgroup) yields 8× memory-level parallelism over KV pages while keeping threadgroup SRAM tiny (~`8 × (head_dim + 2) × 4 B ≈ 4.1 KiB` for `head_dim = 128`).
- **Measured speedup (`dflash_draft_attention`, `head_dim = 128, repeat = 4`, `ctx = 1372`, M5 Max)**:
  - Before (1-SG serial scan): `~2.91 ms`
  - After (8-SG `256`-thread split-K online softmax): **`~0.35 ms` (`8.3×` speedup!)**. `[MEASURED]`
- **Measured speedup (32-key coalesced `rel_proj` + `float4` K/V + 8-SG `256`-thread SWA/causal attention, `48` visits `Q=24 KV=8 D=128 d_rel=16 rel_extent=1024`, `M=1` at `ctx=600` and `M=512` prefill, M5 Max)**:
  - Before (4-SG `128`-thread scalar loads + stride-`rel_extent` per-key `rel_proj` gather + `precise::exp`): `16.34 ms` decode (`M=1`), `137.08 ms` prefill (`M=512`).
  - After (8-SG `256`-thread 32-key contiguous blocks: 32 lanes coalesce `rel_proj[rc * rel_extent + dist]` and broadcast via 1-cycle register `simd_shuffle(rb, j)`, `float4` K/V loads, hardware `exp2`): **`2.93 ms` decode (`5.58×` speedup!)**, **`59.74 ms` prefill (`2.29×` speedup!)**. `[MEASURED]`
- **Measured speedup (BF16 KV `2 B/elem` + GQA-shared register reuse + 4-key pipelined 1-SG Split-KV + parallel `simd_max` reduce, `48` visits = `40` local SWA-1024 + `8` global, `Q=24 KV=8 D=128 d_rel=16 rel_extent=1024`, distinct per-layer KV buffers on M5 Max)**:
  - `T = 620, M = 1`: FP32 `8`-SG/head `2.688 ms` → BF16 `8`-SG/head `1.969 ms` (`1.37×`) → **BF16 GQA-shared Split-KV (`splits=31`) `0.962 ms` (`2.80×` speedup!)**. `[MEASURED]`
  - `T = 620, M = 8`: FP32 `8`-SG/head `4.632 ms` → BF16 `8`-SG/head `3.197 ms` (`1.45×`) → **BF16 GQA-shared Split-KV (`splits=12`) `1.642 ms` (`2.82×` speedup!)**. `[MEASURED]`
  - `T = 2048, M = 1`: FP32 `8`-SG/head `3.751 ms` → BF16 `8`-SG/head `3.061 ms` (`1.23×`) → **BF16 GQA-shared Split-KV (`splits=48`) `1.309 ms` (`2.87×` speedup!)**. `[MEASURED]`
  - `T = 2048, M = 8`: FP32 `8`-SG/head `8.696 ms` → BF16 `8`-SG/head `5.227 ms` (`1.66×`) → **BF16 GQA-shared Split-KV (`splits=12`) `2.745 ms` (`3.17×` speedup!)**. `[MEASURED]`
  - Key mechanisms: (1) storing KV history in BF16 (`ushort4` 8 B/lane = 256 B/SG) halves DRAM traffic and KV RAM (`2.0×`); (2) 1 simdgroup holds all `GQA <= 4` query heads (`qv[GQA]`, `vacc[GQA]`) in registers, loading each K, V, and `rel_proj` line once (`3×–4×` fewer loads); (3) 4-key pipelined inner loop (`kv0..3` loads → `4 × GQA` `simd_sum`s → `vv0..3` loads → single rescale branch per 4 keys) gives 4× memory-level parallelism without growing peak registers; (4) splitting across `(num_kv_heads × splits)` saturates all 40–76 GPU cores at `M = 1` (`~384` SGs) and `M = 2..15` (`~768` SGs).
- **Paged `INT8` KV Vectorization, `12.4 KiB` Half-MMA Multi-Row Verify, & Batched Multi-Lane Tree Attention (`nn_attn_paged.metal`, `Q = 24, KV = 4, D = 256`, M5 Max)**:
  - Vectorizing `KV_FMT_INT8` (`char4` loads + page-hoisted pointer stepping in `attention_paged`, `attention_paged_tree`, and `attention_split_online_paged`) and deferring `k_scale * scale` score multiplication in `attention_prefill_mma_paged` (`kv_load_raw_half4` into `shared_kv`, `387.12 ms → 336.45 ms`, `-13.1%` across `16L × 3,588` rows `[MEASURED]`) eliminated `1×` speculative decode regressions (`58.2 → 78.8 tok/s` `[MEASURED]`, `100.0%` greedy parity).
  - Shrinking `attention_multirow_paged[_tree]` (`BF16` & `INT8`) to `12.4 KiB` TG SRAM (`16 × 264` `half` + `4 KiB` `sbuf` = `2×` TG occupancy/core), using hardware `simdgroup_load` on `simdgroup_half8x8` (zero `simdgroup_barrier`s), and loading `INT8` K/V as 8-byte `uint2` (`char8`, `512` loads/tile = half of `BF16`'s `1,024` loads) with unified 32-lane warp-0 scale preload and exponent-shifted FP16 V scaling (`half(vs * 128) * 2^-7` to avoid FP16 subnormals) dropped `q_len = 8` multi-row attention at `kv_len = 16,384` from `2.263 ms → 0.969 ms` (`2.34×` faster, `2.65×` vs `attention_paged`, beating `BF16` `1.055 ms`) and at `kv_len = 32,768` to `1.771 ms` (`2.93×` vs `attention_paged`, `1.60×` faster than `BF16` `2.832 ms`) `[MEASURED]`.
  - Batched multi-lane speculative attention (`rope_qkv_paged_batch_tree_*` + `attention_multirow_paged_batch_tree_ds{1,2}_*` + `attention_multirow_combine_batch_paged`) stages per-lane `PagedBatchLaneDesc` (`160 B/lane`) + page tables once per step, collapsing `5 × num_lanes` dispatches/layer (`40` at `8` lanes) into `2–3` dispatches across mixed tree/chain/uneven-width lanes.

## When Needed (Trigger)
- Attention with small `Q_len` (`1..16`) and `K_len >= 128`, especially GQA (`repeat = q_heads / kv_heads`, e.g. `repeat = 4` or `repeat = 8`) where multiple Q heads share the same K/V load.
- Multi-layer draft attention (`dflash_draft_attention`), where 5 drafter layers execute on every draft round (`~1.5–3 ms` budget) under either bidirectional (`ENCODER_ONLY`, `is_causal = false`) or intra-block causal (`DECODER`, `is_causal = true`) block masking:
  - Generalizing the 2-row 4-Q-head BF16 ring fast path (`ring_mode = 1`, grid `(ceil_div(rows, 2), query_heads / 4, 256)`) from `repeat == 4` to any `repeat % 4 == 0` (`kv_head = (gqa_sub4 * 4) / repeat`, covering `Q = 16, KV = 2, D = 128` `repeat = 8`) preserves shared-KV 8-SG parallelism with a `ring_mode = 2` per-head BF16 fallback for non-multiple-of-4 GQA ratios.
  - Intra-block causal draft checkpoints (`flags & 4u`) restrict block query `r` to `0 .. context + r + 1` (all committed ring keys plus block keys `0..=r`) and bypass the non-causal `dflash_draft_attention_bf16_tensor_gqa4_split_hd128` path.

## Data Orchestration & Minimal MSL Pattern
```metal
// 8 simdgroups (256 threads) split context [0..ctx_len) strided or contiguous:
// Each SG computes local online softmax: (m_sg, l_sg, acc_sg[D/32])
// Write (m_sg, l_sg, acc_sg) into small TG arrays, barrier, then SG 0 merges:
float m_global = -INFINITY;
for (uint s = 0; s < 8; ++s) m_global = max(m_global, tg_m[s]);
float l_global = 0.0f;
float4 o = 0.0f;
for (uint s = 0; s < 8; ++s) {
    float alpha = exp(tg_m[s] - m_global);
    l_global += tg_l[s] * alpha;
    o += tg_acc[s][lane] * alpha;
}
out[...] = o / l_global;
```

## Gotchas & Refutations
- **Empty slice (`tg_m[s] == -INFINITY`)**: When `ctx_len < 8`, trailing simdgroups have zero keys; guard `alpha = (tg_m[s] > -1e30f) ? exp(tg_m[s] - m_global) : 0.0f` to avoid `exp(-inf - (-inf)) = NaN`.
- **Keep softmax accumulation strictly FP32**: Even when KV cache is `bf16` or `int8`, accumulate `dot(q, k)`, `m`, `l`, and `acc` in `float` so long-context attention does not lose precision.
- **Check `max_threads_per_threadgroup` before dispatching 256-thread variant**: Always guard specialized 256-thread PSO lookup cleanly against minimal test devices/allowlists.
- **Refuted (`M = 8` verify TG-SRAM staging vs L2-cached zero-barrier GQA Split-KV)**: Staging `BK = 16` BF16 K/V tiles into `8 KiB` TG SRAM across `BQ = 8` queries (`256` threads, 2 TG barriers/tile) was **1.38×–1.40× slower** than zero-barrier 1-SG GQA-shared Split-KV on M5 Max (`2.26–2.31 ms` vs `1.64 ms` at `T=620 M=8`; `3.83–4.08 ms` vs `2.74 ms` at `T=2048 M=8`) `[MEASURED]`. One visit's BF16 KV cache (`2.5–8 MB`) already fits in M5 Max's `48 MB` L2 cache, so L2 broadcasts across `M = 8` concurrent query TGs without paying 2 barriers per 16 keys.
- **Avoid rounding `chunk_keys` up to `32` in Split-KV dispatch**: `next_multiple_of(32)` creates severe split-count quantization cliffs (`splits = 12` and `16` both snapped to `10` splits at `T = 620`, starving 40–76 GPU cores). Use exact `chunk_keys = ceil_div(visible, splits).max(16)` with inner-loop tail handling instead, and keep `>= 20` keys/split (`M = 1`) / `>= 32` keys/split (`M >= 2`) so reduce and Q/R-prep overhead stays amortized (`splits = 64` at `T = 620/2048` regressed `+0.12–0.22 ms` vs `splits = 32/48`). `[MEASURED]`

## Verification & Provenance
- `genie-verify kernels` (`dflash`: `max_abs = 3.8e-6`, `PASS` on M5 Max & M2 Ultra) and `64L H=5120` M5 Max parallel-verify decode lifted to `83.71 tok/s` (`2.61×`, `100.0%` greedy parity).
- `test_inkling2_kernels` (`bf16_kv_attention_and_split_gqa_match_fp64_oracle_and_negative_controls`: `max_abs <= 1.73e-6` vs FP64 BF16-KV oracle; `bench_inkling2_bf16_kv_attention_m5_max`: `2.80×–3.17×` across `T=620/2048`, `M=1/8`), `test_inkling2_prefill` (BF16-KV multi-chunk prefill & SWA wraparound: `max_abs <= 4.53e-5`), and `test_gpu_vs_reference` (`HD=128` multi-chunk prefill + decode + `M=8` verify + `rewind_keep` + `full_snapshot`/`restore_full`: `100%` greedy parity).
