# Metal 4 Direct-DMA Split-KV & Unsplit GQA-Shared Paged INT8 & BF16 RelPos Attention (`M = 2..2112`, `0..128K`)

> One file per kernel mechanism, scheduling recipe, or GPU-family hardware trait.
> **Strictly model-agnostic**: describe workloads by tensor geometry `(M, N, K)`,
> sparsity `(E, top_k)`, precision `(W_bits, A_dtype)`, and layer structure — never by model brand.
> Target family: `apple10` (M5 / M5 Max, `40c`) · Metal: `metal4` (macOS 26.2+ SDK)
> Status: `✅ Verified`

## Purpose

Maximize DRAM bandwidth utilization, MXU throughput, and `160`-TG / `640`-warp occupancy across Split-KV paged `INT8` and `BF16` RelPos attention (`M = 2..2112`, causal & `W <= 32` speculative tree verify, single-lane & multi-lane `c = 2..8`) on `apple10 / metal4`:
- Dedicated low-VGPR pure-prefix Split-KV kernels (`*_split_prefix{,_b8}_hd128`) with 2-barrier overlapped coalesced `int4` `V` SRAM staging (`smem_v`), `640`-warp (`16` warps/core) occupancy targeting (`40` splits for `2`-warp `BQ = 32`, `20` splits for `4`-warp `BQ = 64`), and `kvh`-fastest dispatch when `q_blocks == 1`, paired with short RelPos/boundary tail splits on the full direct-DMA kernel (`4.50 KiB` / `2.38 KiB` SRAM).
- Wave-quantization-aware splitting at `KV >= 16K`, unified `gqa64_split` routing for `M >= 22..2112`, and per-lane Metal 4 Tensor Split-KV for multi-lane `BF16` verify.

## Hardware Fact & Roofline

1. **Dual Direct-DMA `qk_i8` (`int8 × int8 -> int32`) + `pv32` (`bfloat × device int8_t -> float`) Dataflow (`8` global full-attention visits + `40` SWA-`1024` visits, `H_q = 24, H_kv = 8, GQA = 3, HD = 128, page_size = 32, KvFormat::Int8`) `[MEASURED]`**:
   - Each `Int8` KV token occupies `2 * H_kv * HD * 1 B + 2 * H_kv * 4 B = 2,112 B` per global visit (`158.4 MB` per visit at `KV = 75,000`, `1.267 GB` across `8` global visits — `3.3×` larger than M5 Max's `48 MB` SLC per visit).
   - **Zero-SRAM `K` & `V` Streaming (`2` Barriers/Page)**: Full `32`-key physical pages bind BOTH `device const int8_t*` `K` and `V` directly inside `pool` as strided Metal 4 `tensor<device int8_t, extents<128, 32>>` (`stride = kv_dim`), feeding `qk_i8` (`16×32×128`, `int8 × int8 -> int32` at `127 TFLOPS`) and a single `pv32` (`16×128×32`, `threadgroup bfloat × device int8_t -> float`). Masked/tail keys store `0.0bf` in `smem_p` and `int8_t` cannot represent `NaN`/`Inf`, so `0.0bf * int8_t == 0.0f` is exact on partial pages without `V` SRAM copies or `char4 -> float4 -> bfloat4` dequant ALU.
   - **Symmetric `int8_t` `Q` Register Budget (`<= 104` VGPRs) + Warp-Local `simd_any` Rescale + `band_active` Elision**: Quantizing pre-clipped `(query, head)` rows in prologue to `int8_t` `q_ct_i8` (`16` VGPRs) and writing all `32` `bfloat` probabilities directly to `stage.smem_p[BQ * 32]` (aliasing `q_sc_init`) retires `p_hi_reg0/1` and `tg_any_rescale` (replaced by `simd_any(any_rsc)`), shrinking TG SRAM to **`2.38 KiB`** (`BQ = 32`, `64` threads) / **`4.50 KiB`** (`BQ = 64`, `128` threads -> `4` TGs/core = `160` TGs/wave on `40c`) and cutting per-page barriers from **`5` -> `2`** (`kv_scales_sh` written in Step A, read in Step B; `smem_p`/`row_meta` written in Step B, read in Step C).
   - **Wave-Quantization-Aware KV Splitting (`KV >= 16K`, `total_pages >= 512`, `base_groups >= 80`)**: On `40c` Apple10 (`160` TGs/wave for `BQ = 64`), unsplit grids like `M = 512` (`base_groups = 192 = 160 + 32`, `60%` fill) and `M = 1024` (`384 = 320 + 64`, `80%` fill) stall on under-filled tail waves, while `M = 256` with `s = 2` (`192` TGs, `60%` fill) stalls identically. Selecting the smallest `s in 1..=4` achieving wave fill efficiency `(base_groups * s) / (ceil(base_groups * s / 160) * 160) >= 0.90` (with `>= 0.08` gain and `>= 128` pages/split) routes `M = 256 -> s = 3` (`90%`), `M = 384 -> s = 1` (`90%`, zero reduce), `M = 512 -> s = 3` (`90%`), and `M = 1024 -> s = 2` (`96%`), while keeping `KV < 16K` (`0..8K` & `SWA-1024`) strictly at `s = 1`.
   - **Unified `gqa64_split` Routing for All `M >= 2, max_visible > 256` (`KvFormat::Int8`, `page_size == 32`)**: Because `4.50 KiB` `pv32` `gqa64_split` eliminates `relpos_prep_q_gqa_f16`, packs `64` rows/TG (`24`/`48` tiles vs `25`/`49`), and launches `q_ord` inner (`1`–`2` KV heads = `18–36 MB < 48 MB` SLC), it beats `8.50 KiB` `attn_relpos_paged_tensor_gqa_int8_hd128` across every measured shape (`KV = 0, 4096, 70000`, `SWA-1024` & Global, `M = 64..1370`), superseding the prior `H_kv * q_blocks < 160` cutoff.

    - **Dedicated Low-VGPR Pure-Prefix Split-KV (`*_split_prefix{,_b8}_hd128`) + 2-Barrier Overlapped `int4` `V` SRAM Staging (`smem_v`) + `640`-Warp Occupancy (`KV >= 8K`, `prefix_pages >= 256`, global layers) `[MEASURED]`**:
      - Even when `98.6%` of long-context pages (`2,311 / 2,344` at `KV = 75,000`, `rel_extent = 1024`) dynamically skip RelPos and tree masking, co-locating cold RelPos/tree/SWA/sinks/gate/unsplit-epilogue code in the same kernel forces AGX's global register allocator past Apple10's occupancy ceiling, capping unified small-`W` (`W = 8..16`) long-KV bandwidth to `~224–247 GB/s` (`41–45%` of `546 GB/s` DRAM roofline; `154–178 GB/s` including RelPos tail + reduce).
      - Splitting global attention (`window_size == None`, `prefix_pages = min(start_pos, start_pos + 1 - rel_extent) / 32 >= 256`) into **(1) a dedicated pure-prefix dispatch** (`attn_relpos_paged_int8_tensor_{gqa,gqa64}_split_prefix{,_b8}_hd128`, omitting RelPos, tree/causal masks, SWA, sinks, gating, and `splits == 1` epilogue) + **(2) a short RelPos/boundary tail dispatch** on the full direct-DMA kernel (`tail_want = min(ceil(80 / base_groups), ceil(max_tail_pages / 4))`, `9` splits for `33`-page `W = 8, 16` tails) feeding one unified `attn_relpos_int8_split_reduce_hd128` eliminates the VGPR occupancy cliff.
      - Targeting **`640` active warps** (`16` warps/core × `40` cores -> `320` TGs = `40` prefix splits for `2`-warp `BQ = 32`, `160` TGs = `20` prefix splits for `4`-warp `BQ = 64`, `10` prefix splits for `2`-lane `BQ = 64`) raises `BQ = 32` warp occupancy from `8 -> 16` warps/core (`W = 8`: `0.499 -> 0.394 ms` standalone, **`345.5 us`/visit = `452 GB/s` (`82.8%` of `546 GB/s` roofline)** end-to-end!).
      - Inside the pure-prefix kernel, coalesced `128`-bit `int4` `V` staging into `threadgroup int8_t v_i8[32 * 128]` (`4 KiB`, `8` threads = `128 B` cache line) overlapped with online softmax — reusing Barrier #1 between prior `pv32` and next `V` load (`2` barriers/page total) — plus last-warp (`tid >= THREADS - 32`) `kv_scales_sh` loads beats direct-DMA `dev_v` across every pure-prefix shape (`W = 16`: `0.559 -> 0.455 ms`, `-18.6%`; `W = 32`: `0.906 -> 0.751 ms`, `-17.1%`; `M = 512 @ 70K`: `9.501 -> 8.415 ms`, `-11.4%`), while keeping the full kernel direct-DMA (`4.50 KiB` SRAM, zero `v_i8`) preserves `100%` of short-context (`KV <= 4K`) and `SWA-1024` speed.
      - Launching **`kvh`-fastest** (`kvh = group.x % num_kv_heads; local_split = group.x / num_kv_heads;`) when `q_blocks == 1` keeps all `8` KV heads co-scheduled on the same physical pages across multi-wave dispatches, eliminating redundant `k_scale`/`v_scale` cache-line re-fetches (`W = 16, s = 40`: `0.953 -> 0.753 ms`, `-200 us`), while retaining reverse-causal `q_block`-fastest ordering when `q_blocks > 1` for SLC KV sharing.
      - **Zero-Extra-Barrier RelPos TG SRAM Staging (`r_scaled[BQ * 16]` + `float4`-Vectorized `rel_proj_sh[16 * 48]`) `[MEASURED]`**:
        - In the full RelPos/SWA kernel (`nn_relpos_attention_split.metal`), pre-staging per-row scaled `r_queries` (`r_scaled[BQ * 16]`, `2–4 KiB` SRAM) once in the prologue and cooperatively loading `48` `rel_proj` rows (`16 × 48` `float` = `3 KiB` via coalesced `float4` reads before Barrier #1, zero extra barriers!) for `d_rel <= 16` — plus removing `8 × 32` `#pragma unroll` bloat from `relpos_eval_single_bias` — eliminates per-lane uncoalesced `device` `rel_proj` gathers inside the RelPos tail and SWA-`1024` pages.
        - Full `48`-visit `apple10 / metal4` (`KvFormat::Int8`, `KV = 75,000` / `70,000`) impact: RelPos split attention drops `4.40 -> 3.88 ms` (`-12%`, `1×8`), `4.91 -> 3.73 ms` (`-24%`, `1×16`), and `5.91 -> 4.59 ms` (`-22%`, `2×16`), cutting full-step `Q = 512 @ 70K` delta-prefill by **`-15.66 ms` (`262.70 -> 247.04 ms`)** (`<= 1.9e-4` FP64 parity across `KV = 0..70,000`, causal & tree, single & `b8`).
      - **Full-model `48`-visit (`8` global + `40` SWA-`1024`) before/after (`Apple M5 Max 40c, apple10 / metal4`, `KvFormat::Int8`) `[MEASURED]`**:

| Workload (`KV`, `48` visits) | Baseline `attn+red` (`48x`) | **Prefix+Tail `pfx + full + red`** | Delta `attn` | Pure-Prefix `8x` (`us`/visit, `GB/s`) | End-to-End `prod_wall` med (Before -> **After**) |
| --- | ---: | ---: | ---: | ---: | --- |
| `1x8` tree @ `KV = 512` | `3.672 ms` | **`3.686 ms`** (unified) | `+0.01 ms` | — | `25.38 -> 25.32 ms` (parity) |
| `1x16` tree @ `KV = 512` | `3.766 ms` | **`3.802 ms`** (unified) | `+0.04 ms` | — | `31.04 -> 30.99 ms` (parity) |
| `2x16` tree @ `KV = 512` | `4.148 ms` | **`4.106 ms`** (unified) | `-0.04 ms` | — | `39.58 -> 39.33 ms` (`-0.25 ms`) |
| **`1x8` tree @ `KV = 75,000`** | `8.879 ms` | **`7.480 ms`** (`2.764 + 4.272 + 0.444`) | **`-1.40 ms`** | **`345.5 us` (`452 GB/s`, `83%`)** | `30.39 ->` **`29.42 ms`** (`unsplit 29.14`) |
| **`1x16` tree @ `KV = 75,000`** | `9.925 ms` | **`8.716 ms`** (`3.356 + 4.936 + 0.424`) | **`-1.21 ms`** | **`419.5 us` (`372 GB/s`, `68%`)** | `37.13 ->` **`35.49 ms`** (`unsplit 35.23`) |
| **`2x16` tree @ `KV = 75,000`** | `15.084 ms` | **`12.866 ms`** (`6.386 + 5.928 + 0.552`) | **`-2.22 ms`** | **`798.2 us` (`391 GB/s`, `72%`)** | `49.75 ->` **`47.30 ms`** (`unsplit 47.07`) |
| **`Q = 32` delta @ `KV = 71,000`** | `14.152 ms` | **`11.922 ms`** (`5.464 + 5.949 + 0.509`) | **`-2.23 ms`** | **`683.1 us`** (`2` q_blocks) | `46.43 ->` **`44.43 ms`** (`-2.00 ms`) |
| **`Q = 145` delta @ `KV = 71,000`** | `56.749 ms` | **`49.867 ms`** (`32.575 + 17.292`) | **`-6.88 ms`** | **`4.07 ms`/visit** | `131.54 ->` **`124.93 ms`** (`-6.61 ms`) |
| **`Q = 512` delta @ `KV = 70,000`** | `114.923 ms` | **`101.336 ms`** (`66.160 + 35.176`) | **`-13.59 ms`** | **`8.27 ms`/visit** | `259.91 ->` **`246.76 ms`** (`-13.15 ms`) |
| **`Q = 1370` delta @ `KV = 68,000`** | `279.874 ms` | **`238.536 ms`** (`161.159 + 77.377`) | **`-41.34 ms`** | **`20.14 ms`/visit** | `599.08 ->` **`559.10 ms`** (`-39.98 ms`) |
| `Q = 512` short @ `KV = 4,096` | `37.690 ms` | **`39.018 ms`** (unified `s=1`) | noise | — | `181.96 -> 182.46 ms` (`+0.3%`, parity) |
| `Q = 1370` short @ `KV = 2,048` | `78.777 ms` | **`81.015 ms`** (unified `s=1`) | noise | — | `400.97 -> 399.95 ms` (`-0.3%`, parity) |

2. **Measured Prefill Sweep on Apple M5 Max (`40c`, `apple10 / metal4`, `H_q = 24, H_kv = 8, HD = 128, page_size = 32, rel_extent = 1024`, 1 visit median ms / ×8 global visits) `[MEASURED]`**:

| Workload (`KV`, `d_rel`) | `M` | `BF16` Unsplit (`×8`) | Prior `INT8` Unsplit (`pv16`, `×8`) | Prior `INT8` Split (`pv16`, `×8`) | New `INT8` Unsplit (`pv32`, `×8`) | **New `INT8` Split (`pv32` + Wave, `×8`)** | **Gain vs `BF16` / vs Prior `INT8`** |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Global `70K`, `d_rel=16` | `64` | `9.58 ms` (`76.7`) | `8.34 ms` (`66.7`) | `3.27 ms` (`26.2`) | `7.74 ms` (`61.9`) | **`2.58 ms` (`20.6`)** | **`3.71×`** / `1.27×` |
| Global `70K`, `d_rel=16` | `128` | `9.68 ms` (`77.4`) | `8.45 ms` (`67.6`) | `5.54 ms` (`44.3`) | `7.79 ms` (`62.3`) | **`4.08 ms` (`32.7`)** | **`2.37×`** / `1.36×` |
| Global `70K`, `d_rel=16` | `145` | `9.58 ms` (`76.6`) | `8.47 ms` (`67.8`) | `7.24 ms` (`57.9`) | `7.75 ms` (`62.0`) | **`5.36 ms` (`42.9`)** | **`1.79×`** / `1.35×` |
| Global `70K`, `d_rel=16` | `256` | `10.76 ms` (`86.1`) | `10.37 ms` (`82.9`) | `10.59 ms` (`84.7`) | `8.35 ms` (`66.8`) | **`5.82 ms` (`46.6`, `s=3`)** | **`1.85×`** / **`1.82×`** |
| Global `70K`, `d_rel=16` | `384` | `15.45 ms` (`123.6`) | `18.17 ms` (`145.3`) | `14.37 ms` (`115.0`) | `12.71 ms` (`101.7`) | **`8.26 ms` (`66.0`, `s=1`)** | **`1.87×`** / **`1.74×`** |
| Global `70K`, `d_rel=16` | `512` | `26.21 ms` (`209.7`) | `26.53 ms` (`212.2`) | `21.31 ms` (`170.5`) | `19.54 ms` (`156.3`) | **`10.76 ms` (`86.1`, `s=3`)** | **`2.44×`** / **`2.47×`** |
| Global `70K`, `d_rel=16` | `1,024` | `40.80 ms` (`326.4`) | `44.54 ms` (`356.3`) | `36.18 ms` (`289.5`) | `32.20 ms` (`257.6`) | **`20.29 ms` (`162.3`, `s=2`)** | **`2.01×`** / **`2.20×`** |
| Global `70K`, `d_rel=16` | `1,370` | `60.01 ms` (`480.1`) | — | — | `43.12 ms` (`345.0`) | **`28.17 ms` (`225.4`, `s=2`)** | **`2.13×`** / **`1.53×` vs unsplit** |
| Global `70K`, `d_rel=32` | `512` | `28.13 ms` (`225.0`) | `26.39 ms` (`211.2`) | `21.68 ms` (`173.5`) | `19.72 ms` (`157.7`) | **`11.33 ms` (`90.6`, `s=3`)** | **`2.48×`** / **`2.33×`** |
| Global `70K`, `d_rel=32` | `1,024` | `44.09 ms` (`352.7`) | `45.99 ms` (`367.9`) | `36.24 ms` (`289.9`) | `32.89 ms` (`263.1`) | **`21.45 ms` (`171.6`, `s=2`)** | **`2.06×`** / **`2.14×`** |
| Short `4K`, `d_rel=16` | `512` | `1.919 ms` | `2.118 ms` | `1.811 ms` | `1.816 ms` | **`1.492 ms` (`s=1`)** | **`1.29×`** vs `BF16` (zero `8K` regression) |
| Short `4K`, `d_rel=16` | `1,024` | `3.080 ms` | `3.628 ms` | `3.077 ms` | `3.043 ms` | **`2.400 ms` (`s=1`)** | **`1.28×`** vs `BF16` (zero `8K` regression) |
| Cold `0`, `d_rel=16` | `1,024` | `0.813 ms` | — | — | `0.959 ms` | **`0.856 ms` (`s=1`)** | **`1.12×`** vs `INT8` unsplit |
| `SWA-1024`, `70K` | `512` | `0.825 ms` | — | — | `0.946 ms` | **`0.822 ms` (`s=1`)** | parity vs `BF16`, `1.15×` vs unsplit |

   - **KV Prep (`encode_kv_prep_paged_batched_fmt`) `[MEASURED]`**: `0.15–0.18 ms`/visit (`7.5–8.8 ms` across `48` visits) across `M = 64..1024` for BOTH `BF16` and `INT8` (identical within measurement noise — not a bottleneck).

3. **Measured Multi-Lane (`c = 2`) `BF16` & `INT8` Batched Verify (`KV = 70,000, d_rel = 16`, 1 visit median ms / ×8 Global or ×40 SWA visits) `[MEASURED]`**:

| Window | `c = 2` Shape | Mode | `BF16` Scalar `b8` | `BF16` `mma_bq8` | **Per-Lane `BF16` Metal 4 Tensor Split** | **`INT8` `pv32` `b8`** | `BF16` Tensor Gain |
| --- | --- | --- | ---: | ---: | ---: | ---: | --- |
| Global `70K` (`×8`) | `W = 8+8` | Causal / Tree | `5.37–5.38 ms` (`43.0`) | `12.35 ms` (`98.8`) | **`1.72–1.76 ms` (`13.8–14.1`)** | **`1.19–1.22 ms` (`9.5–9.7`)** | **`3.06×–3.11×`** vs scalar |
| Global `70K` (`×8`) | `W = 16+16` | Causal / Tree | `10.50–10.62 ms` (`84.0–85.0`) | `12.21 ms` (`97.7`) | **`2.71–2.79 ms` (`21.7–22.3`)** | **`1.23–1.26 ms` (`9.8–10.1`)** | **`3.81×–3.87×`** vs scalar (**`4.51×`** vs `mma_bq8`) |
| Global `70K` (`×8`) | `W = 32+32` | Causal / Tree | `20.43–20.45 ms` (`163.4–163.6`) | `12.97 ms` (`103.8`) | **`4.72–4.86 ms` (`37.8–38.9`)** | **`2.07–2.26 ms` (`16.5–18.1`)** | **`4.20×–4.33×`** vs scalar (**`2.75×`** vs `mma_bq8`) |
| `SWA-1024` (`×40`) | `W = 8+8` | Causal / Tree | `0.26–0.27 ms` (`10.5–10.6`) | `0.76 ms` (`30.2`) | **`0.26–0.27 ms` (`10.3–10.8`)** | **`0.24–0.26 ms` (`9.8–10.2`)** | parity vs scalar (`2.8×` vs `mma_bq8`) |
| `SWA-1024` (`×40`) | `W = 16+16` | Causal / Tree | `0.34–0.35 ms` (`13.5–13.9`) | `0.73 ms` (`29.3`) | **`0.25–0.26 ms` (`10.0–10.5`)** | **`0.25–0.27 ms` (`10.2–10.8`)** | **`1.28×–1.39×`** vs scalar (`2.9×` vs `mma_bq8`) |
| `SWA-1024` (`×40`) | `W = 32+32` | Causal / Tree | `0.52 ms` (`20.7–21.0`) | `0.71 ms` (`28.4`) | **`0.28–0.32 ms` (`11.2–12.6`)** | **`0.32 ms` (`12.6–12.7`)** | **`1.64×–1.86×`** vs scalar (`2.5×` vs `mma_bq8`) |

4. **Apple10 Metal 4 `BF16` Pure-Prefix + `BQ = 32` / `BQ = 64` Split-KV (`nn_linear_tensor.metal`, `H_q = 24, H_kv = 8, GQA = 3, HD = 128, page_size = 32, rel_extent = 1024`, `307.2 MB`/visit at `KV = 75,000` -> `0.563 ms` roofline at `546 GB/s`) `[MEASURED]`**:
   - **Legacy Bottlenecks Eliminated**: The prior `BQ = 32` (`m_q = 10` at `GQA = 3`) `execution_simdgroups<4>` kernel used `14.25 KiB` TG SRAM (`q_tile` `8 KiB` + `score_storage` `4 KiB` + `probs_storage` `2 KiB` -> `2` TGs/core = `8` warps/core), rescaled every page unconditionally without `LAZY_MAX_STEP = 4.0f`, targeted only `96` TGs (`12 × 8 = 96` -> `2.4` TGs/core wave quantization), and split `W = 16` into `q_blocks = 2` (reading `614.4 MB` TWICE) and `W = 32` into `q_blocks = 4` (reading `1.23 GB` FOUR TIMES).
   - **Per-Simdgroup `execution_simdgroup` + Pure-Prefix Split (`BQ = 32` direct-DMA `0` TG barriers + `BQ = 64` coalesced `int4` `smem_v`)**:
     - `BQ = 32` (`flat_rows <= 32`, `64` threads = `2` warps, `2.125 KiB` SRAM, **zero cross-warp `threadgroup_barrier`** inside the KV loop): keeps `q_ct_bf` (`32` VGPRs) and `scores` (`16` VGPRs) in registers, streaming `dev_k` + `dev_v` directly with `160`-TG (`s = 20`) saturation and `LAZY_MAX_STEP = 4.0f`. Pure-prefix `W = 8` reaches **`0.691 / 0.752 ms` (`438 / 403 GB/s`, `74–80%` of `546 GB/s` DRAM roofline)**.
     - `BQ = 64` (`flat_rows > 32`, `128` threads = `4` warps, `12.25 KiB` SRAM): packs `W = 16` (`48` rows) in **`q_blocks = 1`** (`2×` less DRAM traffic) and `W = 32` (`96` rows) in **`q_blocks = 2`**, using direct-DMA `dev_k` + coalesced `128`-bit `int4` `smem_v` (`8 KiB` `kv_bf[32 * 128]`, zero-filled for `tok >= tile_len` so partial tail pages are 100% NaN-safe) overlapped with online softmax (`2` barriers/page), with `160`-TG (`s = 20`) saturation for small `W` and wave-quantized splitting (`s = 3` at `M = 512`, `s = 2` at `M = 1024`) for long-KV prefill.
   - **Measured `BF16` Before/After Sweep (1 visit `min / med ms`, Apple M5 Max `40c`, `apple10 / metal4`) `[MEASURED]`**:

| Workload (`KvFormat::Bf16`, `d_rel = 16`) | Legacy Split (`med`) | Legacy Unsplit (`gqa64`, `med`) | **New `BQ = 32/64` Prefix+Tail (`min / med`)** | Gain vs Legacy Split / Unsplit |
| --- | ---: | ---: | ---: | --- |
| **`W = 8` tree Global `KV = 75,000`** | `1.276 ms` (`241 GB/s`) | — | **`0.803 / 0.862 ms`** (pfx `0.691 / 0.752 ms`, `403–438 GB/s`) | **`1.48×`** (`-32%`, `-3.3 ms` ×8) |
| `W = 8` tree `SWA-1024` `KV = 75,000` | `0.198 ms` | — | **`0.197 / 0.228 ms`** (unified) | parity |
| **`W = 16` tree Global `KV = 75,000`** | `1.596 ms` (`192 GB/s`) | — | **`0.872 / 0.894 ms`** (pfx `0.756 / 0.790 ms`, `384–399 GB/s`) | **`1.79×`** (`-44%`, `-5.6 ms` ×8) |
| `W = 16` tree `SWA-1024` `KV = 75,000` | `0.221 ms` | — | **`0.246 / 0.258 ms`** (unified) | `+37 us` (`BQ = 64` `smem_v`) |
| **`W = 16+16` (`c = 2`) tree Global `KV = 75,000`** | `2.982 ms` (`206 GB/s`) | — | **`1.591 / 1.617 ms`** (`380 GB/s` total) | **`1.84×`** (`-46%`, `-10.9 ms` ×8) |
| **`W = 32` tree Global `KV = 75,000`** | `2.683 ms` (`114 GB/s`) | — | **`1.679 / 1.817 ms`** | **`1.48×`** (`-32%`, `-6.9 ms` ×8) |
| **`M = 512` causal Global `KV = 70,000`** | `19.345 ms` | `26.228 ms` | **`16.049 / 16.395 ms`** (`s = 3` wave) | **`1.18×`** / **`1.60×`** vs unsplit |
| **`M = 1,024` causal Global `KV = 70,000`** | `36.855 ms` | `39.807 ms` | **`30.337 / 30.558 ms`** (`s = 2` wave) | **`1.21×`** / **`1.30×`** vs unsplit |
| `M = 512` causal Global `KV = 4,096` | `1.552 ms` | `1.901 ms` | `2.124 / 2.161 ms` (prefill stays on unsplit `1.901 ms`) | short prefill stays on `gqa64` unsplit |

## When Needed (Trigger)

- **`KvFormat::Int8` (`apple10 / metal4`, `supports_relpos_paged_int8_tensor_gqa_split_hd128()`, `page_size == 32`, `HD == 128`, `1 <= GQA <= 4`, `rel_dim <= 32`, `max_visible > 256`)**:
  - Single-lane (`M >= 2`, causal or `W <= 32` tree) AND multi-lane `b8` (`1..=8` lanes, `1 <= lane.rows <= 32`, at least one lane with `rows >= 2`):
    - `flat_rows = M * GQA <= 32` (`W <= 10` at `GQA = 3`): `64`-thread `BQ = 32` `attn_relpos_paged_{tree_,}int8_tensor_gqa_split{,_b8}_hd128` (`2.38 KiB` SRAM).
    - `flat_rows > 32` (`W >= 11` verify & ALL delta/long prefill chunks `M = 22..2112`): `128`-thread `BQ = 64` `attn_relpos_paged_{tree_,}int8_tensor_gqa64_split{,_b8}_hd128` (`4.50 KiB` SRAM, wave-aware splitting at `total_pages >= 512`, `splits = 1` at `KV < 16K` and `SWA-1024`).
    - **Pure-prefix + tail split (`window_size == None`, `prefix_pages >= 256`, scratch fits `prefix_splits + tail_splits`)**: when `*_split_prefix{,_b8}_hd128` is loaded, dispatches pages `[0, prefix_page_end)` on the low-VGPR `smem_v` pure-prefix kernel (`640`-warp target -> `40` splits for `BQ = 32`, `20` splits for `BQ = 64`, wave-quantized for `base_groups >= 80`) and `[prefix_page_end, tg_page_end)` on the full direct-DMA kernel (`tail_want = min(ceil(80 / base_groups), ceil(max_tail_pages / 4))`), reducing all `prefix_splits + tail_splits` partials in one `attn_relpos_int8_split_reduce_hd128` pass. Size per-head scratch to at least `768` slots (`ATTN_SPLIT_MAX_SLOTS_PER_HEAD = 768`) so `40 + 9 = 49` splits at `W = 8` and `20 + 9 = 29` splits at `W = 16` fit without clamping.
- **`KvFormat::Bf16` (`apple10 / metal4`, `ATTN_RELPOS_PAGED_{TREE_,}TENSOR_GQA_SPLIT_HD128_KERNEL` + `*_bf16_tensor_gqa{,64}_split{,_prefix}_hd128`, `page_size == 32`, `HD == 128`, `1 <= GQA <= 4`, `rel_dim <= 32`)**:
  - Single-lane (`M >= 2`, causal or `W <= 32` tree) AND multi-lane (`1..=8` lanes, `1 <= lane.rows <= 32`, `any(rows >= 2 && vis > 256)`, causal or tree via per-lane `encode_relpos_paged_attention_tensor_gqa_split` slicing `tree_meta` at `lane_idx * 32 * 8` bytes):
    - `flat_rows = M * GQA <= 32`: `64`-thread `BQ = 32` direct-DMA (`2.125 KiB` SRAM, `0` TG barriers/page), `160`-TG (`20` prefix splits) saturation.
    - `flat_rows > 32`: `128`-thread `BQ = 64` `dev_k` + coalesced `int4` `smem_v` (`12.25 KiB` SRAM, `2` barriers/page), `160`-TG saturation for small `W` and wave-quantized splitting (`s = 3` at `M = 512`, `s = 2` at `M = 1024`) when `prefix_pages >= 512 && base_groups >= 80`.
    - Global layers with `window_size == None && prefix_pages >= 256`: dispatches `[0, prefix_page_end)` on `*_bf16_tensor_gqa{,64}_split_prefix_hd128` + `[prefix_page_end, tg_page_end)` on the full kernel, reducing in one `attn_relpos_bf16_kv_reduce` pass. Excludes Apple10 `BF16` `W <= 32` multi-lane batches from `use_batched_mma_bq8`.
- **When NOT to use**:
  - `M == 1` single-token decode (use zero-barrier `1`-SG `attn_relpos_paged_{int8,bf16}_kv_gqa_split{,_b8}`).
  - `page_size != 32` (fall back to `attn_relpos_paged_tensor_gqa_int8_hd128` `stage.kv_i8` `pv32` path).
  - Short context `max_visible <= 256`.

## Data Orchestration & Minimal MSL Pattern

```metal
// Union `q_sc_init` with full `[BQ, 32]` `bfloat` probability tile (`4.50 KiB` for BQ=64, `2.38 KiB` for BQ=32):
template <ushort BQ>
struct RelPosSplitInt8Shared {
    union Stage { float q_sc_init[BQ]; bfloat smem_p[BQ * 32u]; } stage;
    float kv_scales_sh[64u];
    float row_meta[BQ];
};
// Dual direct-DMA `int8_t` K & V with only 2 barriers per 32-key page:
auto dev_k = tensor(k_dev, extents<int, 128, 32>{}, array<int, 2>{1, int(kv_dim)});
qk_i8.run(q_ct_i8, dev_k, scores_i32);           // int8 x int8 -> int32 (0 B K SRAM)
threadgroup_barrier(mem_flags::mem_threadgroup); // Barrier #1: kv_scales_sh ready, prior pv32 done
// ... softmax writes both halves to smem_p[BQ, 32], computes sg_any_rescale = simd_any(any_rsc) ...
threadgroup_barrier(mem_flags::mem_threadgroup); // Barrier #2: smem_p ready, kv_scales_sh reads done
auto dev_v = tensor(v_dev, extents<int, 128, 32>{}, array<int, 2>{1, int(kv_dim)});
pv32.run(pt_band, dev_v, out_acc);               // threadgroup bfloat x device int8_t -> float (0 B V SRAM)
```

## Gotchas & Refutations

- **Superseded — Staged `16`-Row `int4` `V` Unpack (`pv16`, `5` Barriers/Page) & `H_kv * q_blocks < 160` Unsplit Cutoff `[MEASURED]`**:
  - Previously, `INT8` paged RelPos prefill unpacked `V` manually (`int4 -> char4 -> float4 -> bfloat4` into `4 KiB` `stage.v_half`) across `2` `pv16` passes and `5` threadgroup barriers per page, and routed `H_kv * q_blocks >= 160` (`M >= 406`) to unsplit `attn_relpos_paged_tensor_gqa_int8_hd128` (`kvh`-fastest), making `INT8` prefill `10–20%` *slower* than `BF16` at `M = 384, 512, 1024` (`26.53` vs `26.14 ms` at `M = 512`, `44.54` vs `40.08 ms` at `M = 1024`). Switching to hardware direct-DMA `pv32` (`threadgroup bfloat × device int8_t -> float`, `2` barriers/page, `4.50 KiB` SRAM) + wave-quantization splitting (`s = 3` @ `M = 256, 512`; `s = 2` @ `M = 1024, 1370`) + unified `gqa64_split` routing flips `INT8` to **`1.8×–3.7×` faster than `BF16`** across `M = 64..1370` at `70K` (`M = 512`: `26.53 -> 10.76 ms`; `M = 1024`: `44.54 -> 20.29 ms`) and **`1.28×` faster than `BF16`** at `4K` (`M = 512`: `1.492 ms`; `M = 1024`: `2.400 ms`). Re-evaluate only if a future GPU family drops `bfloat × int8 -> float` `matmul2d` support.
- **Refuted — `mma_bq8_b8` (`use_batched_mma_bq8`) for Multi-Lane `BF16` `W <= 32` Verify on `apple10 / metal4` `[MEASURED]`**:
  - At `c = 2, W = 16+16` (`KV = 70K`), unsplit `mma_bq8_b8` launched only `32` TGs on `40c` and ran at `12.21 ms` Global + `0.73 ms` SWA (`127.0 ms`/step), `4.0×` slower than per-lane Metal 4 `attn_relpos_paged_tensor_gqa_split_hd128` (`2.71 ms` Global + `0.25 ms` SWA = `31.7 ms`/step). Gate `use_batched_mma_bq8` off whenever `ATTN_RELPOS_PAGED_TENSOR_GQA_SPLIT_HD128_KERNEL` is available (`apple10+`); retain `mma_bq8_b8` on `apple7–apple9`.
- **Gotcha — `TREE_MODE` `tg_k_end` Must Span Full `p.start_pos + p.num_queries` Across All `q_blocks` `[MEASURED]`**:
  - When widening `attn_relpos_paged_tree_tensor_gqa_split_hd128` from `16` to `32` rows (`q_blocks = 3..4` at `GQA = 3`), computing `tg_k_end = TREE_MODE ? (p.start_pos + p.num_queries) : (p.start_pos + q_hi)` keeps split bounds consistent with the Rust launcher (`k_end_last = start_pos + num_queries`) and supports any `32`-bit `anc_mask` bit `0..31` without `<= 16` truncation.
- **Gotcha — Multi-Lane `tree_meta` Stride Is `32 × 8 = 256 B` Per Lane `[MEASURED]`**:
  - Always slice per-lane `tree_meta` at `lane_idx * 32 * 8` bytes (`Buffer::byte_slice`) and verify with a lane-1 corruption negative control (lane 0 drift `== 0.0`, lane 1 diff `> 1e-2`).
- **Gotcha — Fine-Grained KV Splitting on Saturated `base_groups >= 40` Hurts SWA-`1024` Delta Prefill `[MEASURED]`**:
  - Requiring `>= 32` pages/split whenever `base_groups >= 40` (`SATURATED_BASE_GROUPS_FLOOR = 40`) and gating wave-quantization splitting on `total_pages >= 512` (`KV >= 16K`) keeps `SWA-1024` and `0..8K` short context at `splits = 1` (zero `split_reduce` dispatches).
- **Gotcha — Vector `float4[j]` Loop Indexing & Early `break` Emit LLVM Stack `alloca`s `[MEASURED]`**:
  - Construct vectors via SSA `float4(a0, a1, a2, a3)` and mark row-bias helpers `__attribute__((always_inline))` taking `thread float4& lv_lo, thread float4& lv_hi` directly (returning a struct by value adds `8` live VGPRs in `tile_all_rel`, and `__attribute__((noinline))` adds call/spill overhead on every SWA/short-prefill RelPos page, regressing `Q = 512 @ 4K` by `+2.0 ms` and `Q = 1370 @ 2K` by `+5.0 ms`).
- **Refuted — Single-Kernel Two-Phase Prefix/Tail Loop (`fast_prefix` + `slow_tail` in One Kernel) `[MEASURED]`**:
  - Putting a branchless Phase 1 loop and a RelPos/tree Phase 2 loop in the *same* kernel still hits AGX's global function-wide VGPR allocation ceiling (`W = 8` regressed from `0.394 ms` separate prefix kernel to `0.542 ms`, `W = 16` from `0.455 ms` to `0.638 ms`). Always isolate the pure-prefix loop in its own `kernel` entry point. Re-evaluate only if a future Metal compiler supports per-region register-file throttling on AGX.
- **Refuted — `BQ = 48` (`3` Warps/TG, `96` Threads) for `W = 16` (`48` Fused Rows) `[MEASURED]`**:
  - Standalone `W = 16, KV = 75K` ran `0.485–0.495 ms` with `BQ = 48` vs **`0.455 ms`** with `BQ = 64` `smem_v`: the idle 4th warp in `BQ = 64` participates in coalesced `int4` `V` staging (`25%` fewer `V` loads per active warp) and absorbs `kv_scales_sh` reads (`tid >= THREADS - 32`). Re-evaluate only if `V` staging is removed on a future architecture where `dev_v` matches `smem_v`.
- **Refuted — `smem_q` (`threadgroup int8_t` `Q`) and Multi-Simdgroup Cooperative `matmul2d<execution_simdgroups<N>>` `[MEASURED]`**:
  - Moving `q_ct_i8` out of `16` VGPRs into `threadgroup int8_t` (`+6–8 KiB` SRAM) or using `execution_simdgroups<NUM_BANDS>` regressed `W = 16, KV = 75K` from `0.455 ms` to `0.575–0.615 ms` because the larger TG SRAM footprint caps concurrent TGs/core below latency-hiding capacity. Re-evaluate only if future Apple GPUs expand per-core TG SRAM above `32 KiB`.
- **Refuted — Staging `K` (`smem_kv`) or Enabling `smem_v` in the Full RelPos/SWA Kernel `[MEASURED]`**:
  - Staging both `K` and `V` via `int4` (`+4 KiB` extra SRAM) was slower than direct-DMA `dev_k` + `smem_v` `pv32`, and enabling `smem_v` inside the full `BQ = 64` kernel raised SRAM from `4.50 KiB` to `8.50 KiB` and regressed `SHORT-PREFILL Q = 512 @ 4K` / `Q = 1370 @ 2K` by `+2.5%` to `+5.3%`. Keep `smem_v` exclusively in the pure-prefix kernels and direct-DMA `dev_v` in the full kernels.
- **Gotcha — End-of-Page `threadgroup_barrier` Required After `pv32.run` in `!REL_T16` `BQ = 64` RelPos Loop `[MEASURED]`**:
  - In `attn_relpos_paged[_tree]_int8_tensor_gqa64_split_hd128` (`REL_T16 = false`, `19.5 KiB` TG struct with shared `kv_scales_sh` + `rel_proj_sh`), looping directly from `pv32.run(pt_band, dev_v, out_acc)` into the next page's cross-warp TG staging without a `threadgroup_barrier(mem_flags::mem_threadgroup)` caused intermittent corruption of `out_acc` tiles (`max_diff ≈ 0.003–0.010` on `d = 81..93` / `112..127` at `q >= 16, sp >= 1500`). Adding Barrier #3 after `pv32.run` for `!REL_T16` eliminated the flake (`0/40` failures) at zero microbenchmark regression, while `REL_T16 = true` (per-warp `kv_scales_sh`, no `rel_proj_sh`) remains bit-exact (`0.000000` self-diff) with `simdgroup_barrier` only.
- **Gotcha — Inline Constant Argument Slot Limit Is `128` Bytes `[MEASURED]`**:
  - `RelPosSplitPagedInt8BatchedParams` hits the exact `128 B` Metal inline constant limit (`136 B` panics at encode time). Pack `split_offset` (low 16b) and `local_splits` (high 16b) into one `uint split_range` (`112 B` paged, `128 B` batched) and enforce `static_assert(sizeof(...) <= 128u)`.
- **Gotcha — `BF16` Partial Last Pages Can Hold `NaN`/`Inf` in Unused Tail Slots `[MEASURED]`**:
  - Unlike `int8_t` (where `0.0bf * int8_t == 0.0f` always), `bfloat` tail slots `k >= tile_len` on a partial last page can contain `NaN`/`Inf`, so hardware `0.0bf * NaN = NaN` inside `pv_bf.run(pt_band, dev_v, out_acc)` will poison output rows. Always guard partial pages (`tile_len < 32`) by either zero-filling `tok >= tile_len` in `smem_v` (`BQ = 64`) or running a bounds-checked `0..tile_len` `V` accumulation (`BQ = 32`), and verify with a `0x7FC0` (`BF16` quiet `NaN`) tail-slot poison test.
- **Refuted — `BF16` `BQ = 32` `s = 40` (`320` TGs), `q_tile` SRAM (`8 KiB`), `smem_kv`, and `BQ = 64` Direct-DMA `dev_v` on Prefill `[MEASURED]`**:
  - Because `q_ct_bf` (`16×128` `bfloat`) uses `32` VGPRs (`2×` `q_ct_i8`'s `16` VGPRs), `BQ = 32` `BF16` already saturates Apple10's register occupancy at `160` TGs (`s = 20`: `0.691 / 0.752 ms`), whereas `s = 40` (`0.761 / 0.796 ms`) adds a second wave and extra reduce traffic. Moving `Q` to `8 KiB` TG SRAM (`q_tile`) regressed `W = 8` (`0.859` vs `0.752 ms`) by capping TGs/core to `3`. Staging both `K` and `V` (`smem_kv`) regressed `BQ = 64` across all shapes (`W = 16`: `0.917` vs `0.790 ms`; `M = 512`: `19.27` vs `15.27 ms`). Conversely, direct-DMA `dev_v` on `4`-warp `BQ = 64` suffered `4×` strided `V` read amplification on prefill (`M = 512`: `23.99` vs `16.40 ms`; `M = 1024`: `48.04` vs `30.56 ms`), making `dev_k` + coalesced `int4` `smem_v` the clear winner for `BQ = 64` and `dev_k` + `dev_v` (`0` TG barriers) the winner for `BQ = 32`. Re-evaluate only if future Apple GPUs expand per-core VGPR/SRAM budgets or add cooperative `dev_v` broadcast across independent simdgroups.
- **Gotcha — New `nn_linear_tensor.metal` Kernels Require `TENSOR_KERNEL_FUNCTIONS` Registration `[MEASURED]`**:
  - `Device::open` routes kernels to `genie-tensor.metallib` exclusively via `is_tensor_kernel_name()` (`TENSOR_KERNEL_FUNCTIONS` in `metallib.rs`). Always register any new `nn_linear_tensor.metal` kernel in `TENSOR_KERNEL_FUNCTIONS` (`metallib.rs`), `wrapper_fallbacks` (`nn.rs`), `required_loop_ops_kernels()` (`loop_ops.rs`), and `KernelFamily::Attention` (`attribution.rs`) while keeping non-Apple10 (`Metal 3.1`) paths untouched.

## Verification & Provenance

- `xcrun -sdk macosx metal -c -std=metal4.0 -O3 -Wall -Wextra -Werror` on `nn_relpos_attention_split.metal` and `nn_linear_tensor.metal` — `0` warnings, `0` errors.
- `cargo test --release -p metal --lib relpos_attention_split::tests -- --test-threads=1` (`6/6 PASS`, incl. `r_scaled`/`rel_proj_sh` TG staging `<= 1.9e-4` FP64 parity across `KV = 0..70,000`), `cargo test --release -p metal --lib relpos_prefill::tests -- --test-threads=1` (`8/8 PASS`, incl. `BF16` `PrefixTail` `W = 8/16/32` causal & tree parity at unaligned `start_pos = 8,405`, `0x7FC0` NaN-poisoned `K`/`V` tail slots, prefix-page corruption negative control, and `PrefixTail`/wave-split chooser tests), `cargo test --release -p metal --lib attribution::tests` (`8/8 PASS`), `cargo test --release -p metal --lib linear_dispatch::tests` (`10/10 PASS`, incl. non-Apple10 Metal 3.1 exclusion checks), `cargo test -p inkling2 --lib` (`29/29 PASS`), `rustfmt --check`, and `cargo clippy -p metal -p inkling2 --all-targets -- -D warnings`.
- Verified on `Apple M5 Max (40c, apple10 / metal4)`.
