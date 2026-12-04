# Metal 4 Intra-TG Split-K (`SK = 4`) Small-Batch `Q6G64` & Grouped `Q4G64` MoE Verify (`M = 5..32`)

> One file per kernel mechanism, scheduling recipe, or GPU-family hardware trait.
> **Strictly model-agnostic**: describe workloads by tensor geometry `(M, N, K)`,
> sparsity `(E, top_k)`, precision `(W_bits, A_dtype)`, and layer structure — never by model brand.
> Target family: `apple10` (M5 / M5 Max, `40c`) · Metal: `metal4` (macOS 26.2+ SDK)
> Status: `✅ Verified`

## Purpose

Eliminate threadgroup starvation, strided sub-cache-line weight fetches, and router/planner dispatch barriers during speculative tree verification (`M = 5..32`) across narrow `Q6G64` dense projections, routed `Q4G64` Grouped MoE (`E = 128..512, top_k = 8`), narrow `BF16` router projections (`N < 256`), and causal-tree `ShortConv` on `apple10 / metal4`.

## Hardware Fact & Roofline

1. **Why Unsplit `BN = 64` Small-Batch Tensor Kernels Under-Perform at `M = 5..32` on `40` Cores `[MEASURED]`**:
   - **Narrow `Q6G64` (`q6_matmul_sg_tensor_m32`, `BN = 64`, `0 B` SRAM)**:
     - For `K = 2304` and `N = 1024..2304`, `BN = 64` launches only `N / 64 = 16..36` threadgroups (`< 40` GPU cores!), and each lane (`cx = 0..3`) reads `12 B` of `Q6G64` weights strided across `words_per_row` per output column (`3.71 ms` across `104` dispatches + `2.21 ms` across `48` `split5` dispatches = **`5.92 ms`** at `M = 16`, only `~177 GB/s`).
     - **Intra-TG `SK = 4` (`q6_matmul_sg_tensor_sk4_m32` & `q6_matmul_sg_tensor_split5_sk4_m32`, `BN = 32, 128` threads/TG, `8.0 KiB` TG SRAM -> `3–4` TGs/core)**: `4` simdgroups in one TG stride `g = sg; g < groups_per_row; g += 4` over the same `32` output rows (`4 × 48 B = 192 B` contiguous per row in L1) while doubling `N`-tiles (`N / 32 = 32..146` TGs, `m_tile` fastest in `tgpig.x` for `M = 17..32` SLC reuse) and reducing in parallel across all `128` threads -> **`1.73 + 1.65 = 3.38 ms` (`1.75×` total speedup; `2.14×` faster on `N = 1024..2304`)** `[MEASURED]`.
     - **Small-M `r8` (`rows = 2..8`, `q6_matmul_sg_tensor_sk4_r8` + `q6_matmul_sg_tensor_split5_sk4_r8` `4.0 KiB` + `q6_matmul_sg_tensor_sk8_r8` `8.0 KiB`)**: Staging only the active `8 × 32` row half (`part4[4 * 64]` = `4.0 KiB` in `sk4_r8` & `split5_sk4_r8`) unlocks Apple10's **`8` TGs/core = `32` warps/core (`320` TGs/wave)**, fitting `out = 8576` (`268` TGs) and `out = 6528` (`204` TGs) in **1 single wave** (eliminating `sk4_m32`'s `8.0 KiB` `160`-TG 2-wave tail), while `sk8_r8` (`256` threads = `8` warps/TG, `8.0 KiB`) doubles warp occupancy on narrow `out <= 2560` (`[1024, 2304]` and `[2304, 3072]`). Across a `152`-dispatch `1,090.25 MB` cold-DRAM `Q6G64` schedule (`rows = 2..8`), `r8_fast` raises throughput from **`3.12–3.50 ms` (`312–350 GB/s`)** (`q6_matmul_skinny + split_rows_5way`) and `2.92–3.19 ms` (`sk4_m32`) to **`2.67–2.76 ms` (`395–409 GB/s`, `-13.8%..-23%`)**, while also removing standalone `split_rows_5way_f32` and `f32_to_f16` dispatches `[MEASURED]`.
   - **Routed `Q4G64` Grouped MoE (`E = 128, top_k = 8, K = 2304, I = 1152`, `48` visits)**:
     - At `M = 8..16` (`64..128` assignments across `~45–75` active experts, `1–4` tokens/expert), `moe_gemm_{w13_situ,w2}_q4_tensor_m16` (`BN = 64`) reads `32 B` per group (`1/4` of a `128 B` cache line) per warp and uses only `32` threads in the `SITU`/`w2` epilogue (`20.16 ms` at `M = 16`, `15.50 ms` at `M = 9`).
     - **Intra-TG `SK = 4` (`moe_gemm_{w13_situ_q4_idx,w13_situ_q4,w2_q4}_tensor_{bf16_,}sk4_m16`, `BN = 32, 128` threads/TG, `8.0 KiB` TG SRAM -> `3–4` TGs/core, planner flag `pad0 |= 4`)**: `4` warps coalesce **exact `4 × 32 B = 128 B` cache lines** per output row (`36` vs `18` `w13` TGs/expert, `72` vs `36` `w2` TGs/expert) and run all `128` threads in parallel during `SITU` activation / `BF16` `w2` stores -> **`16.71 ms` (`15.74 ms` linear) at `M = 16` (`1.21×` faster)** and **`12.34 ms` at `M = 8` (`1.29×` faster than `m8` indirect GEMV's `15.88 ms`)** `[MEASURED]`.
   - **Fused Single-TG Router + 4-Bucket Planner (`moe_route_topk_plan_tensor_4b_small{,_e512}_f32`)**:
     - Fuses deterministic `Sigmoid`/`Softmax` top-k routing, `uint4` `ctz` bitmask token placement, and 4-bucket indirect grid emission (`M * top_k <= 512`) into `1` launch (`96 -> 48` dispatches, `1.16 -> 0.89 ms` at `M = 16`, `0.63 ms` at `M = 8`). Eliminating `chosen_ids`/`chosen_probs` stack arrays and adding `SLOTS_PER_LANE = 4u` (`E <= 128`) with 4-`ulong` Phase-2 bitmask capture (`hit_m0..hit_m3`) to skip Phase-3 re-scans further drops `48`-visit routing to **`0.572 ms` (`1×8`, `-9%`)**, **`0.789 ms` (`1×16 / 2×8`, `-12%`)**, and **`1.213 ms` (`2×16`, `-12%`)** `[MEASURED]`.
   - **Expanded `Q6G64` `sk8_m16` & Multi-Block `r32` (`q6_matmul_sg_tensor_sk8_m16`, `sk4_r32`, `sk8_r32`, `split5_sk4_r32`, `8 KiB` `part4`)**:
     - Templating `q6_matmul_sg_tensor_sk_core_impl<SK, M_BLOCKS>` enables `SK = 8` (`256` threads/TG, 2-phase 8-row reduction in `8 KiB` `part4`) for `rows = 9..=16, out <= 2560` (`q6_sk8_m16`: **`1.652 -> 1.383 ms`**, `-0.27 ms` at `KV = 0`, `-0.19 ms` at `KV = 110K`) and `M_BLOCKS = 2` single-pass `Q6G64` weight reuse across `rows = 17..=32` (`split5_sk4_r32`: **`2.078 -> 1.977 ms`**, `-0.10 ms`; `sk8_r32`: **`1.844 -> 1.713 ms`**, `-0.13 ms`) `[MEASURED]`.
   - **Intra-TG `SK = 8` Low-Rank Controller Down-Projection (`loop_down_bf16_f16a_batched_f16out_tensor_sk8_m16`, `256` threads/TG, `4.0 KiB` SRAM)**:
     - Templating `SK = 8` gated on `sk_tgs <= 64 && two_d >= 1024` doubles K-parallelism on narrow `rank = 64` down-projections without increasing TG SRAM, cutting `48`-visit `loop_down` from **`0.795 -> 0.527 ms` (`-34%`, `1×8`)**, **`0.838 -> 0.554 ms` (`-34%`, `1×16 / 2×8`)**, and **`0.80 -> 0.597 ms` (`-25%`, `2×16`)** `[MEASURED]`.
   - **Fused Causal-Tree `K+V` `ShortConv` + `K` L2-Clip + `V` RMSNorm + Paged Pool Write (`shortconv_kv_pair_tree_kv_prep_paged_b4_{int8,bf16}`)**:
     - Fuses `4`-tap causal-tree `K+V` `ShortConv` directly into `K` L2-clip, `V` RMSNorm, and `KvFormat::Int8` / `KvFormat::Bf16` paged pool writes across `1..=4` lanes (`HD = 128`), eliminating `48` dispatches and `48` `[M, 1024] × 2` DRAM round-trips per step (`0.527 ms` `Int8` / `0.492 ms` `Bf16` at `1×8 / 2×8`, `0.727–0.803 ms` at `2×16`, saving `~0.20 ms` across both KV precisions with bit-exact rings and `<= 1` LSB pool parity) `[MEASURED]`.
   - **Narrow `BF16` Router & Low-Rank Controller Projections (`N = 16..128, K = 2304..4608, M = 4..32`) `[MEASURED]`**:
     - `bf16_matmul_f32_mma` (`BM = 32, BN = 64`) launches only `(128 / 64) * 1 = 2`..`16` TGs across `40` cores (`2.55 ms` for `28 MB` at `M = 32` = `11 GB/s`). Routing `M <= 16 && N < 256 && K >= 256` to Split-K `bf16_matmul_row_f32` (`512` TGs) drops `48` router projections from **`2.55 ms -> ~0.31–0.37 ms` (`7–8×` faster)**.
     - **Intra-TG `SK = 4` `16 × 16` `BF16 × FP16` TensorOps (`loop_down_bf16_f16a_batched_f16out_tensor_sk4_m16` & `bf16_f16a_matmul_tensor_sk4_m16`, `128` threads/TG, `4.0 KiB` TG SRAM)**:
       - For low-rank `BF16` down-projections (`4 <= M <= 32, N = rank >= 16, K = 2*D >= 512`), `SK = 4` splits the `K` reduction across `4` warps inside one `16 × 16` tile (raising TG occupancy and coalescing `BF16` row loads), cutting `loop_down` across `48` visits from **`1.10 -> 0.84 ms` (`-24%`, `M = 8`)**, **`1.13 -> 0.88 ms` (`-22%`, `M = 16`)**, and **`1.45 -> 0.92 ms` (`-36%`, `M = 32`)**.
       - For narrow `BF16` router projections (`17 <= M <= 32, N >= 64, K >= 512`), `bf16_f16a_matmul_tensor_sk4_m16` cuts `48`-visit `router_gate` at `M = 32` (`2 × 16`) from **`0.78 -> 0.50 ms` (`-35%`)**, whereas at `M <= 16` `bf16_matmul_row_f32` (`0.31–0.37 ms`) remains faster than `sk4_m16` (`0.49 ms`, due to `BM = 16` padding + `f32_to_f16` overhead). Keep `bf16_f16a` cutoff strictly at `M > 32 || (M > 16 && N >= 64)`.
   - **Intra-TG `SK = 4` `Q8G64` Wide-N Small-Batch TensorOps (`q8_matmul_sg_tensor_sk4_m16`, `128` threads/TG, `8.0 KiB` `part4`, `rows <= 16 && K >= 1024`)**:
     - On `M = 10..16, N = 201,024, K = 2304` (`500 MB` cold DRAM), unsplit `q8_matmul_sg_tensor_m32` (`BN = 64, 64` threads) stalled at `1.160–1.176 ms` (`430 GB/s`) regardless of threadgroup width (`threads = 64/128/256` all measured `1.158–1.169 ms`). Splitting K `4`-ways across `4` warps (`BN = 32`, aligned `device const uint4*` loads, `8 KiB` `part4` `float4` reduction) cuts `M = 10` from **`1.160 -> 0.905 ms` (`552 GB/s`, `101%` DRAM roofline, `-0.255 ms/round`)** and `M = 16` from **`1.176 -> 0.920 ms` (`-0.256 ms/round`)** `[MEASURED]`.
   - **Paired `float4` Causal-Tree `ShortConv` (`shortconv_tree_vec4_batched_f32` + `shortconv_kv_pair_tree_batched_f32`)**:
     - Replaces `3 × 48 = 144` scalar `shortconv_tree_batched_f32` dispatches (`1.42 ms` at `M = 16`) with `2 × 48 = 96` `float4`-coalesced launches (`1.17 ms`) `[MEASURED]`.
   - **Zero-Alloca `attn_res_mix_bf16_f32` (`__attribute__((noinline))` Cold Outlining, `n_states <= 64`)**:
     - Outlining the cold fallback path in `nn_loop_ops.metal` eliminated `5` entry-block LLVM `alloca`s (`352 B`/thread stack frame) on Apple10 Metal 4 and extended the zero-spill register fast path (`n_states <= 64`) to `blocks <= 63` (`n_q == 1`) / `blocks <= 31` (`2 <= n_q <= 4`), cutting `48L` `blocks = 12..16` `fused_rms` (`hidden = 2304`) from `0.945–1.463 ms` to **`0.436–0.551 ms` (`-55%..-61%`)** (see [`../common/narrow_bf16_f32_mma_and_stacked_views.md`](../common/narrow_bf16_f32_mma_and_stacked_views.md)) `[MEASURED]`.

2. **End-to-End `48`-Visit Step Attribution on Apple M5 Max (`40c`, `apple10 / metal4`, `D = 2304, I = 1152, E = 128, top_k = 8, KV = 512` & `75,000`) `[MEASURED]`**:

| Shape (`48` visits) | Baseline Wall | Optimized Wall | MoE (`w13 + w2 + route/plan`) | `Q6G64` (`wqkv + wo`) | Dispatches |
| --- | ---: | ---: | ---: | ---: | ---: |
| `1×8` tree @ `KV = 512` | `28.00 ms` | **`24.38 ms`** (`1.15×`) | `16.55 -> 12.97 ms` | `3.18 ms` (`skinny`) | `1,171 -> 1,123` |
| `1×9` tree @ `KV = 512` | `30.79 ms` | **`25.83 ms`** (`1.19×`) | `16.43 -> 13.71 ms` | `5.74 -> 3.30 ms` | `1,240 -> 1,096` |
| `1×16` tree @ `KV = 512` (uniform / suffix) | `36.34 ms` | **`30.50 / 28.87 ms`** (`1.26×`) | `21.32 -> 17.60 ms` | `5.92 -> 3.38 ms` | `1,240 -> 1,096` |
| `1×16` linear @ `KV = 512` | `34.68 ms` | **`29.51 ms`** (`1.18×`) | `19.67 -> 16.64 ms` | `5.86 -> 3.38 ms` | `1,192 -> 1,096` |
| `2×16` tree @ `KV = 512` | `47.89 ms` | **`40.47 ms`** (`1.18×`) | `29.20 -> 25.34 ms` | `6.12 -> 3.86 ms` | `1,225 -> 1,081` |
| `1×8 / 1×16 / 2×16` tree @ `KV = 75,000` | `34.50 / 48.99 / 70.81 ms` | **`31.11 / 42.15 / 62.17 ms`** | `16.68 / 21.53 / 28.15 -> 13.46 / 17.62 / 23.23 ms` | `3.20 / 5.87 / 6.19 -> 3.21 / 3.39 / 3.87 ms` | `-48` to `-144` |

## When Needed (Trigger)

- `apple10 / metal4`:
  - `q6_matmul_sg_tensor_sk4_r8` / `q6_matmul_sg_tensor_split5_sk4_r8` (`4.0 KiB`, `out > 2560`) + `q6_matmul_sg_tensor_sk8_r8` (`8.0 KiB`, `out <= 2560`): `rows in 2..=8` on `Q6G64` projections when FP16 activations are resident; `q6_matmul_sg_tensor_sk4_m32` / `q6_matmul_sg_tensor_split5_sk4_m32`: `rows in 9..=32` (and `rows > 128` tail `rows % 128 in 1..=32` when `out_features >= 4096`).
  - `moe_gemm_{w13_situ_q4_idx,w13_situ_q4,w2_q4}_tensor_{bf16_,}sk4_m16` + `moe_route_topk_plan_tensor_4b_small{,_e512}_f32`: `Q4G64` Grouped MoE with `num_tokens > 4` (`gemv_max_tokens = 4`, keeping `m1`/`r8` indirect GEMV for `num_tokens <= 4`), `pad0 |= 4` so the 4-bucket planner emits `groups_x = ceil(out_cols / 32)` exclusively for bucket 3 (`m16`).
  - `bf16_matmul_row_f32`: `BF16` projections with `rows <= 16 && out_features < 256 && in_features >= 256` (or `rows <= 32 && out_features < 64`).
  - `bf16_f16a_matmul_tensor_sk4_m16`: `BF16` projections with `17 <= rows <= 32 && out_features >= 64 && in_features >= 512` (when FP16 activation is already resident).
  - `loop_down_bf16_f16a_batched_f16out_tensor_sk4_m16`: batched low-rank `BF16 × FP16 -> FP16` down-projections with `4 <= rows <= 32 && rank >= 16 && two_d >= 512`.

## Data Orchestration & Minimal MSL Pattern

```metal
// 4 warps (128 threads/TG), BN = 32, SK = 4, 8.0 KiB TG SRAM (`part4[4 * 128]`).
// Warp `sg` (0..3) accumulates `g = sg; g < groups_per_row; g += 4` (coalesced 4 x 32 B = 128 B
// Q4 line or 4 x 48 B = 192 B Q6 span), stores `float4` partial sums to `part4[sg * 128 + ...]`,
// barriers once, and all 128 threads reduce `part4[tid] + part4[128+tid] + part4[256+tid] + part4[384+tid]`
// and apply SITU / BF16 / FP32 output epilogues in parallel.
```

## Gotchas & Refutations

- **Refuted — `float4` Epilogue on `execution_simdgroup` `BM = 16, BN = 32` (`loop_controller_mix_bf16_f16a_batched_tensor_m16`) `[MEASURED]`**:
  - Replacing the scalar cooperative-tensor output store with a `float4`-packed epilogue regressed `48`-visit `loop_controller_mix` from `0.55 -> 0.79 ms` (`M = 8`, `+44%`) and `0.69 -> 1.20 ms` (`M = 16`, `+74%`) because `execution_simdgroup` cooperative-tensor element coordinates do not map to contiguous 4-float spans without cross-lane shuffling and divergent boundary branches. Keep the scalar cooperative-tensor store loop. *Re-evaluation trigger*: a future MSL release exposing contiguous row-major `cooperative_tensor` slice stores for `execution_simdgroup`.
- **Refuted — Raising `gemv_max_tokens` from `8` to `16` (`moe_gemv_w13_situ_q4_c2_r16` + `moe_gemv_w2_q4_hw2_bf16_r16`) on `apple10` `[MEASURED]`**:
  - Measured head-to-head on `48` visits (`E = 128, top_k = 8, K = 2304, I = 1152`) at `M = 16`: `c2_r16 + hw2_bf16_r16` took **`23.85 + 11.48 = 35.33 ms` (`49.93 ms` full step)** vs **`10.98 + 5.73 = 16.71 ms` (`28.87–30.50 ms` full step)** for `sk4_m16` — **`2.11×` slower** because register-tiled scalar GEMV at `r16` blows per-SIMD register pressure while forfeiting Apple10 `matmul2d` Neural Accelerator throughput. Conversely, lowering `gemv_max_tokens` from `8` to **`4`** routes `M = 5..8` onto `sk4_m16`, beating `m8` indirect GEMV by **`-3.62 ms`** (`28.00 -> 24.38 ms`).
- **Gotcha — `encode_f32_to_f16` zero-pads up to `q4_tensor_padded_rows(rows)` (`>= 32` rows) `[MEASURED]`**:
  - Even though `q6_matmul_sg_tensor_sk4_m32` clamps row reads to `rows - 1`, any caller invoking `encode_f32_to_f16` beforehand MUST allocate `x_half` for `q4_tensor_padded_rows(rows) * in_features * 2` bytes so `f32_to_f16` never overwrites neighboring heap-suballocated buffers.
- **Refuted — Paired Two-Stream `q6_matmul_sg_tensor_pair_sk4_r8` (`(ceil(N/32), 2)`, `128` threads) at `rows = 2..8` `[MEASURED]`**:
  - Measured across the `152`-dispatch `1,090.25 MB` `Q6G64` schedule at `rows = 2 / 4 / 6 / 8`: `3.033 / 2.645 / 2.806 / 2.860 ms`, losing to unpaired `q6_matmul_sg_tensor_sk8_r8` (`2.772 / 2.686 / 2.665 / 2.718 ms`) due to lower per-tile K-parallelism (`SK = 4` vs `SK = 8`), `11`-buffer dynamic pointer selection, and L1 thrashing when stream `0` and stream `1` TGs co-schedule on the same core. Keep unpaired `sk8_r8` on narrow `out <= 2560`. *Re-evaluation trigger*: an architecture with larger per-core L1 data cache or hardware dual-stream pointer descriptors. `[MEASURED]`
- **Refuted — Scaling Unsplit `q8_matmul_sg_tensor_m32` Threadgroup Width (`64 -> 128/256` threads) Without Split-K `[MEASURED]`**:
  - On `M = 10 / 16 / 32, N = 201,024, K = 2304`, widening `q8_matmul_sg_tensor_m32` from `64` (`BN = 64`) to `128` (`BN = 128`) or `256` (`BN = 256`) threads without Split-K produced zero gain (`1.160 / 1.167 / 1.164 ms` at `M = 10`); only intra-TG `SK = 4` (`q8_matmul_sg_tensor_sk4_m16`) broke the `430 GB/s` ceiling and reached `0.905 ms` (`552 GB/s`).
- **Refuted — Unaligned 64-Bit `ulong` Loads (`load i64, align 1`) in `Q4G64` Grouped MoE `sk4_m16` `[MEASURED]`**:
  - Replacing `packed_uchar4` weight loads with `struct __attribute__((packed)) { ulong v; }` in `moe_gemm_split_gate_up_situ_q4_idx_tensor_sk4_m16` passed parity but regressed `48`-visit `sk4_m16` by **`+29%`** on Apple10 AGX because unaligned `64`-bit loads trigger slow hardware alignment fixups. Roofline attribution confirms `packed_uchar4` `sk4_m16` (`w13 + w2`) already runs at **`519–578 GB/s` (`95–106%` of `546 GB/s` DRAM roofline)** on `E = 128, top_k = 8, K = 2304, I = 1152`; further speedups must come from reducing unique expert reads or surrounding ops rather than micro-tuning `sk4_m16` loads. *Re-evaluation trigger*: a future AGX generation with zero-penalty unaligned 64-bit loads or a repacked 16-byte-aligned MoE weight layout.

## Verification & Provenance

- `xcrun -sdk macosx metal -c -std=metal4.0 -O3 -Wall -Wextra -Werror crates/metal/kernels/nn_relpos_attention_split.metal` & `nn_moe_grouped.metal` — `0` warnings, `0` errors.
- `cargo test --release -p metal --test test_inkling2_prefill -- --test-threads=1` — `13/13 PASS` (`M = 1, 8, 9, 16, 17, 24, 32, 145`, empty buckets, single-expert saturation, all-experts active, unaligned dims, negative controls).
- Verified on `Apple M5 Max (40c, apple10 / metal4)`.
