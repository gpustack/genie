# Full-Head Folded-Hadamard `HqK4V3` Compressed Dense KV Cache

> One file per kernel mechanism, scheduling recipe, or GPU-family hardware trait.
> **Strictly model-agnostic**: describe workloads by tensor geometry `(M, N, K)`,
> sparsity `(E, top_k)`, precision `(W_bits, A_dtype)`, and layer structure — never by model brand.
> Target family: `common` (`apple7`–`apple11`, `mac2`, Metal 3.1+) + `apple10` (`apple10`–`apple11`, Metal 4 `matmul2d`) · Metal: `metal3 | metal4`
> Status: `✅ Verified`

## Purpose
Compress paged full-attention KV residency by `4.41×` (`head_dim = 128`, `116 B/token/head`) to `4.49×` (`head_dim = 256`, `228 B/token/head`) vs `BF16` (`2.28×` vs `INT8`) with zero calibration or weight mutation via register-only `Full-H_d + SO(2) 2×2 Haar` rotation, 2D Gaussian Lloyd-Max vector quantization (`4`-bit Keys + `3`-bit split-plane `4+2` Values), uniform `128×128 tau=4` shortlist LUTs, and 1-pass norm-correcting `Fp16` scaling, accelerating long-context decode (`16K–64K`) up to `2.59×` over `BF16` and `2.35×` over `INT8` on Apple10 Metal 4.

## Hardware Fact & Roofline
- **Exact SOA page layout (`64 B`-aligned segments: `K_data -> K_scales -> V_data -> V_scales`)**:
  - `head_dim = 128`: `K4 = 64 B` (`64` 2D codewords × `1 B`) + `K_scale = 2 B` (`Fp16`) + `V3 = 48 B` (`4` 32-dim split-plane `4+2` chunks × `12 B`) + `V_scale = 2 B` (`Fp16`) = **`116 B/token/head`** (`29,696 B/layer/page` at `page_size = 32, kv_heads = 8`, `4.41×` vs `BF16`, `2.28×` vs `INT8`).
  - `head_dim = 256`: `K4 = 128 B` + `K_scale = 2 B` + `V3 = 96 B` (`8` chunks × `12 B`) + `V_scale = 2 B` = **`228 B/token/head`** (`29,184 B/layer/page` at `page_size = 32, kv_heads = 4`, `4.49×` vs `BF16`, `2.28×` vs `INT8`).
- **Warp-register `Full-H_d + SO(2) 2×2 Haar` (`0 B` TG SRAM, `0` barriers)**:
  - Each 32-lane SIMD group owns one full head (`4` floats/lane for `head_dim = 128`: 2 local + 5 `simd_shuffle_xor` butterfly stages; `8` floats/lane for `head_dim = 256`: 3 local + 5 `simd_shuffle_xor` stages), followed by per-pair `SO(2)` `2×2` rotations `(cos θ_m, sin θ_m)` derived deterministically from `(layer, kv_head)` via SplitMix64.
- **L1/L2-resident quantization tables**:
  - Codebooks: `K4` = `256 × half2` (`1,024 B`), `V3` = `64 × half2` (`256 B`) — resident in L1 constant cache (`1.25 KiB` total).
  - Write-side shortlist LUTs: uniform `128×128 tau=4` `uchar4` (`64 KiB` each for `K4` and `V3`, **`100.000%` exact nearest-codeword coverage** on `N(0, I_2)` with `0.0000%` excess MSE).
- **Coalesced `V3` split-plane `4+2` staging**:
  - Packing each 32-dim chunk (16 pairs × 6 bits = `96` bits = `12 B`) as `8 B` low nibbles (`2 × uint`) + `4 B` high 2-bit crumbs (`1 × uint`) keeps every row `16 B`-aligned (`48 B` or `96 B`) and decodes 16 pairs in 3 coalesced `uint` loads with zero cross-lane shuffles.
- **Apple10 Metal 4 `mpp::tensor_ops::matmul2d` TG SRAM & occupancy (`nn_hq_kv_tensor.metal`)**:
  - `_r1` decode (`BM = 16` Q-heads/TG, `128` threads): **`9,584 B`** (`HD=128`) and **`8,704 B`** (`HD=256`) static TG SRAM (`<= 10.00 KiB`, `>= 3` TGs/core, `max_threads_per_threadgroup = 1024`, `static_assert`-checked).
  - GQA-packed causal & tree prefill (`128` threads = `4` SGs, 100% stager utilization on 128 32-dim chunks, `grid = (q_blocks, kv_heads, num_splits)` where `q_blocks = (tokens * gqa).div_ceil(BM)`, reverse-order causal block scheduling `qb = num_q_blocks - 1 - gid.x`):
    - `HD = 128` (`_m64`, `BM = 64, BK = 32, SliceD = 128, DepthSlices = 1`): zero `sc_exch`, in-register online softmax on `scores_ct` (`mxu_coord`), per-band `simd_any` rescale skip, 4 barriers/32 keys, **`12,800 B`** (`12.50 KiB <= 13.00 KiB`) TG SRAM (`4` TGs/core = `160` TGs/wave, `max_threads_per_threadgroup = 1024`).
    - `HD = 256` (`_m32`, `BM = 32, BK = 16, SliceD = 128, DepthSlices = 2`): aliased `kv_tile`/`sc_exch` union, **`9,488 B`** (`9.27 KiB <= 10.00 KiB`) TG SRAM (`4+` TGs/core = `160` TGs/wave, `max_threads_per_threadgroup = 1024`).
  - Wave-aligned Split-KV (`hq_kv_tensor_split_plan`): targets `WAVE_TGS = 160` (`40` Apple10 cores × `4` TGs/core) using **floor division** `(WAVE_TGS / base_tgs)` so Split-KV never rounds up into a sparse 2nd wave.
  - Operands (`Q`, dequantized `K4`/`V3` tiles from `half2` codebooks, and `smem_p`) use IEEE-754 `half` (10-bit mantissa) with FP32 online-softmax accumulators, matching Metal 3.1 FP32 and FP64 references to **`3.98e-5`–`7.75e-5` max abs diff** across `GQA ∈ {1, 2, 4, 6, 8, 16}` and aligned/unaligned token counts `[MEASURED]`.
- **`[MEASURED]` GQA-Packed Prefill & Tree Verify Microbenchmark** (`Apple M5 Max`, `40c`, `apple10 / metal4`, `cargo test --release -p metal --test test_hq_kv_gpu bench_hq_kv_tree_and_prefill_vs_bf16 -- --ignored --nocapture`, 10 warmup / 40 timed CBs, end-to-end including `hq_rot_q_f32` + attention + Split-KV combine + `hq_inv_rot_out_f32` vs Apple10 direct-DMA `BF16` Split-KV tensor attention):

| Workload (`hd, qH, kvH`) | `seq_len` | `BF16` (`µs`) | `HqK4V3` GQA (`µs`) | `HqK4V3` vs `BF16` | `HqK4V3` `(base, ns, TGs)` |
| --- | ---: | ---: | ---: | ---: | --- |
| Tree verify `W=16, hd=128, qH=32, kvH=2` (`GQA=16`) | `16,384` | `868.5` | **`445.5`** | **`1.95×`** | `(8, 20, 160)` |
| Tree verify `W=16, hd=128, qH=32, kvH=2` (`GQA=16`) | `65,536` | `878.1` | **`775.6`** | **`1.13×`** | `(8, 20, 160)` |
| Tree verify `W=16, hd=128, qH=32, kvH=2` (`GQA=16`) | `81,920` | `1030.7` | **`896.6`** | **`1.15×`** | `(8, 20, 160)` |
| Tree verify `W=16, hd=256, qH=24, kvH=4` (`GQA=6`) | `16,384` | `496.9` | **`495.6`** | **`1.00×`** | `(12, 13, 156)` |
| Tree verify `W=16, hd=256, qH=24, kvH=4` (`GQA=6`) | `65,536` | `1207.9` | `1259.2` | `0.96×` | `(12, 13, 156)` |
| Causal prefill `T=512, hd=128, qH=32, kvH=2` (`GQA=16`) | `16,384` | `3800.0` | `5268.0` | `0.72×` | `(256, 1, 256)` |
| Causal prefill `T=512, hd=128, qH=32, kvH=2` (`GQA=16`) | `65,536` | `13040.3` | `20315.0` | `0.64×` | `(256, 1, 256)` |

  - **Compute vs bandwidth regime crossover**: At `W=16` tree verify (`256` packed Q rows on `GQA=16`), `HqK4V3` is memory-bandwidth bound and beats zero-staging direct-DMA `BF16` by **`1.13×–1.95×`** across `16K–80K`. At `T=512` causal prefill (`8,192` Q rows, `15 MB` KV pool fits inside M5 Max SLC), `HqK4V3` is staging/ALU-bound (`26.6 TFLOPS` vs `BF16` direct-DMA `42.2 TFLOPS`), while cutting redundant KV loads and LUT dequantizations by `4×–16×` vs per-Q-head `_m32`.
- **`[MEASURED]` Decode Attention Microbenchmark** (`Apple M5 Max`, `40c`, `apple10 / metal4`, `cargo test --release -p metal --test test_hq_kv_gpu bench_hq_kv_vs_bf16_int8 -- --ignored --nocapture`, 10 warmup / 40 timed CBs, end-to-end including `hq_rot_q_f32` + attention + Split-KV combine + `hq_inv_rot_out_f32`):

| Geometry (`hd, qH, kvH`) | `seq_len` | `BF16` (`µs`) | `INT8` (`µs`) | `HqK4V3` Metal 3.1 (`µs`) | `HqK4V3` Metal 4 `_r1` (`µs`) | Best `HqK4V3` vs `BF16` / `INT8` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `hd=256, qH=16, kvH=2` (`4.49×` / `2.28×` bytes) | `4,096` | `330.8` | `361.0` | `362.8` | `342.4` | `0.97×` / `1.05×` |
| `hd=256, qH=16, kvH=2` | `16,384` | `423.3` | `435.9` | `410.0` | **`326.1`** | **`1.30×` / `1.34×`** |
| `hd=256, qH=16, kvH=2` | `32,768` | `528.7` | `426.8` | `390.1` | **`324.1`** | **`1.63×` / `1.32×`** |
| `hd=256, qH=16, kvH=2` | `65,536` | `601.2` | `662.6` | `605.8` | **`441.4`** | **`1.36×` / `1.50×`** |
| `hd=128, qH=32, kvH=2` (`4.41×` / `2.28×` bytes) | `4,096` | `193.9` | `208.7` | `233.3` | `198.8` | `0.98×` / `1.05×` |
| `hd=128, qH=32, kvH=2` | `16,384` | `291.7` | `324.6` | `329.5` | **`223.6`** | **`1.30×` / `1.45×`** |
| `hd=128, qH=32, kvH=2` | `32,768` | `462.1` | `520.3` | `544.6` | **`276.7`** | **`1.67×` / `1.88×`** |
| `hd=128, qH=32, kvH=2` | `65,536` | `887.8` | `807.5` | `742.4` | **`343.3`** | **`2.59×` / `2.35×`** |

- **`[MEASURED]` Apple8 Universal Metal 3.1 Decode Attention Microbenchmark** (`Apple M2 Ultra`, `apple8 / metal3.1`, `800 GB/s` UMA, `supports_hq_kv_tensor() == false`, same `bench_hq_kv_vs_bf16_int8` harness including `hq_rot_q_f32` + Split-KV combine + `hq_inv_rot_out_f32`):

| Geometry (`hd, qH, kvH`) | `seq_len` | `BF16` (`µs`) | `INT8` (`µs`) | `HqK4V3` Metal 3.1 (`µs`) | `HqK4V3` vs `BF16` / `INT8` |
| --- | ---: | ---: | ---: | ---: | ---: |
| `hd=256, qH=16, kvH=2` (`4.49×` / `2.28×` bytes) | `4,096` | `274.2` | `290.8` | `294.6` | `0.93×` / `0.99×` |
| `hd=256, qH=16, kvH=2` | `16,384` | `411.6` | `488.0` | `467.5` | `0.88×` / `1.04×` |
| `hd=256, qH=16, kvH=2` | `32,768` | `643.9` | `687.3` | **`594.8`** | **`1.08×` / `1.16×`** |
| `hd=256, qH=16, kvH=2` | `65,536` | `951.9` | `1042.3` | `961.3` | `0.99×` / `1.08×` |
| `hd=128, qH=32, kvH=2` (`4.41×` / `2.28×` bytes) | `4,096` | `251.4` | `279.2` | `281.9` | `0.89×` / `0.99×` |
| `hd=128, qH=32, kvH=2` | `16,384` | `444.2` | `461.4` | **`440.7`** | **`1.01×` / `1.05×`** |
| `hd=128, qH=32, kvH=2` | `32,768` | `672.1` | `684.2` | **`632.9`** | **`1.06×` / `1.08×`** |
| `hd=128, qH=32, kvH=2` | `65,536` | `1223.5` | `1161.7` | **`1015.9`** | **`1.20×` / `1.14×`** |

  - **Apple8 vs Apple10 architectural takeaway**: On Apple8's `800 GB/s` UMA without Metal 4 TensorOps, per-Q-head SIMT `attention_split_online_paged_hqk4v3` dequantizes `K4`/`V3` codebook LUTs per Q-head threadgroup without cross-Q-head GQA sharing (`0.88×–1.01×` vs `BF16` at `4K–16K`, crossing over to `1.06×–1.20×` vs `BF16` and `1.05×–1.16×` vs `INT8` at `32K–64K`), while delivering the full `4.41×–4.49×` KV memory reduction. On Apple10, Metal 4 `_r1` (`BM = 16` Q-heads/TG) amortizes LUT dequantization across GQA heads in hardware `matmul2d`, unlocking `1.30×–2.59×` vs `BF16` from `16K` onward.

- **`[MEASURED]` Quality & Live End-to-End Parity** (`Apple M5 Max`):
  - Real-weights FP64 attention ablation (`8,192` tokens, `hd=256, rot=64`, `10` full-attention layers, mixed prose + source code + 8 planted 7-digit passkeys): mean KL **`0.00999`** (`p95 = 0.0170`), attention output `relL2 = 0.0662`, `top-1 / top-8` match `0.884 / 0.918`, verbatim needle attention mass retention **`99.65%`** (`4,820` needle-attending queries).
  - Live 30B dense checkpoint (`52L`, `13` global full-attention layers `hd=128, qH=32, kvH=2`, mixed Rust/Metal source + docs corpus via `genie eval-ppl` at `4K / 16K / 32K`):
    - `4K`: `BF16 = 5.0293`, `INT8 = 5.0293` (`0.00%`), **`HqK4V3 = 5.0499`** (`+0.41%` PPL, `+0.00408` NLL)
    - `16K`: `BF16 = 3.4984`, `INT8 = 3.4979` (`-0.01%`), **`HqK4V3 = 3.5127`** (`+0.41%` PPL, `+0.00411` NLL, `29.4 s` vs `30.6 s` `BF16`)
    - `32K`: `BF16 = 2.8398`, `INT8 = 2.8390` (`-0.03%`), **`HqK4V3 = 2.8499`** (`+0.36%` PPL, `+0.00357` NLL) — zero long-context perplexity drift across an `8×` context expansion.
  - Live 30B `16K` 4-depth needle-in-a-haystack (`10% / 35% / 65% / 90%`, `~16.7K` tokens beyond local SWA window, DFlash2 active) + coding/strict-JSON sanity (`T = 0.0`): **`4/4` (`100%`) exact 7-digit recall** across all four depths for both `BF16` and `HqK4V3`; strict JSON tool-call valid (`unique_4gram_ratio = 1.0`, zero repetition collapse).
  - Live 30B `AgentX` long-horizon coding replay (`semianalysis_cc_traces_weka_062126`, `128K` context, `c = 2`, `180 s` probe, DFlash2 active, `T = 0.6, top_p = 0.95, top_k = 20, seed = 42`): **`10/10` profiled turns (`68.8K–85.5K` prompt tokens) completed with `0` errors, `0` overflows, `97.6%` PrefixCache hit rate, and identical `3,764` total output tokens** (`[103, 278, 159, 145, 553, 522, 580, 606, 251, 567]`, `output_tok/s = 17.92` vs `17.92`). With GQA-packed `_m64` prefill/tree verify, overlapped multi-lane `stage_at`/`combine_at`, and unique-page / bounded-CPU-snapshot prefix cache accounting:
    - `HqK4V3` ITL p50 improved **`17.63 ms -> 13.25 ms` (`-24.8%`)**, ITL p90 **`22.44 ms -> 15.43 ms` (`-31.2%`)**, per-user decode **`56.75 -> 75.48 tok/s` (`+33.0%`)** — beating same-run `BF16` control (`13.58 ms` p50 / `15.49 ms` p90 / `73.67 tok/s`) by **`+2.5%`**.
    - `HqK4V3` TTFT p50 improved **`3,425 ms -> 3,213 ms` (`-6.2%`)** and TTFT p90 **`7,052 ms -> 6,435 ms` (`-8.7%`)** (vs `BF16` `2,992 / 5,765 ms`).
    - `HqK4V3` runtime `peak_phys_footprint` dropped **`31.30 GiB -> 27.21 GiB` (`-4.09 GiB`)**, strictly below `BF16` (`27.37 GiB`, load peak `25.48` vs `26.49 GiB`), with `peak_rss` `8.04` vs `8.07 GiB` and planned `peak_uma = 24.48 GiB` vs `28.25 GiB`.

## When Needed (Trigger)
- Long-context (`16K–256K+`) full-attention decode or high-concurrency serving where paged KV residency (`BF16`/`INT8`) limits UMA capacity, `ColdTier` SSD prefix footprint, or long-context attention bandwidth (`>= 8K–16K` crossover where `HqK4V3` Metal 4 `_r1` overtakes `BF16` on Apple10).
- Architectures with `head_dim ∈ {128, 256}` and `page_size % 32 == 0` where stateless per-token paged KV preserves zero-copy radix `PrefixCache` and `ColdTier` sharing.
- **When NOT to use**:
  - `head_dim ∉ {128, 256}` or `page_size % 32 != 0` (rejected cleanly by `KvPoolLayout::new`).
  - Short-context (`<= 4K`) single-stream decode where LUT dequantization ALU slightly trails `BF16` (`0.97×–0.98×`), or non-QK-Normed high-DC-bias checkpoints (`||mu_K|| / RMS(K - mu_K) >> 1`) that require lossless `BF16`/`INT8` precision.
  - Never fold inverse Value rotation offline into `o_proj` weights on gated-attention architectures (`o = out * sigmoid(gate)`): `R^T` must execute strictly **before** elementwise gating (`hq_inv_rot_mul_sigmoid_f32`).

## Data Orchestration & Minimal MSL Pattern
Two-tier kernel ownership:
- **Universal Metal 3.1+ (`crates/metal/kernels/nn_hq_kv.{metal,family}`, `genie.metallib`)**: `hq_rot_q_f32`, `hq_inv_rot_out_f32`, `hq_inv_rot_mul_sigmoid_f32`, `rope_k_paged_hqk4v3`, `mrope_k_paged_hqk4v3`, `rope_k_paged_tree_hqk4v3`, `cache_write_v_paged_hqk4v3`, `cache_write_v_paged_strided_hqk4v3`, `kv_compact_tree_paged_hqk4v3`, `attention_paged_hqk4v3`, `attention_split_online_paged_hqk4v3` (plug-compatible with `attention_combine`), and `attention_paged_tree_hqk4v3`.
- **Apple10+ Metal 4 (`crates/metal/kernels/nn_hq_kv_tensor.{metal,family,tensor}`, `genie-tensor.metallib`, gated by symmetric `Device`/`Encoder::supports_hq_kv_tensor()`)**: `attn_decode_tensor_paged_split_hqk4v3_hd{128,256}_r1`, GQA-packed `attn_prefill_tensor_paged_split_hqk4v3_hd128_m64` / `_hd256_m32`, `attn_prefill_tensor_paged_split_tree_hqk4v3_hd128_m64` / `_hd256_m32`, and `attn_hqk4v3_tensor_split_combine_f32`.

```metal
// 1) Register-only Full-H_128 butterfly in one 32-lane SIMD group (0 B TG SRAM, 0 barriers):
static inline void hq_fwht128_lane(thread float v[4], ushort lane) {
    float a0 = v[0] + v[1], a1 = v[0] - v[1];
    float a2 = v[2] + v[3], a3 = v[2] - v[3];
    v[0] = a0 + a2; v[1] = a1 + a3; v[2] = a0 - a2; v[3] = a1 - a3;
    #pragma unroll
    for (ushort stride = 1u; stride < 32u; stride <<= 1u) {
        const float sgn = (lane & stride) ? -1.0f : 1.0f;
        #pragma unroll
        for (uint j = 0u; j < 4u; ++j) {
            v[j] = fma(v[j], sgn, simd_shuffle_xor(v[j], stride));
        }
    }
    const float inv_sqrt_128 = 0.08838834764831845f;
    #pragma unroll
    for (uint j = 0u; j < 4u; ++j) v[j] *= inv_sqrt_128;
}

// 2) Coalesced V3 split-plane 4+2 unpack for a 32-dim chunk (12 B = 8 B lo nibbles + 4 B hi crumbs):
uint lo0 = chunk_u32[0], lo1 = chunk_u32[1], hi = chunk_u32[2];
// Pair p in 0..16: 6-bit V3 codeword index = low nibble | ((2-bit crumb) << 4)
uint idx = (((p < 8u ? lo0 : lo1) >> ((p & 7u) * 4u)) & 0xFu)
         | (((hi >> (p * 2u)) & 0x3u) << 4u);
half2 val_pair = cb_v3[idx] * half(v_scale);
```

- **1-pass norm-correcting scale (`s_nc`)**: After rotating `y = R_{l,h}(x)` and computing `rms = sqrt(||y||_2^2 / d)`, quantize normalized pairs `y / rms` via the `128×128 tau=4` `uchar4` shortlist LUT, accumulate `||c_hat||_2^2` across the warp via `simd_sum`, and store `s_nc = half(||y||_2 / ||c_hat||_2)` (`0.0h` when `||y||_2 == 0`). Zero second pass over the input vector.
- **Namespace versioning**: Stamp `hqk4v3:full_h_so2_haar:v1:<codebook_digest>` into `PrefixCache` and `ColdTier` layout tags so codebook or rotation revisions invalidate stale cached pages deterministically.

## Gotchas & Refutations
1. **Constant-buffer sizing & `partial_stats` binding under `MTL_DEBUG_LAYER=1`**:
   - Parameter structs exceeding `128 B` (tree-mask structs at `184 B`) must use `set_inline_bytes` (up to `4 KiB`), not `set_bytes` (`<= 128 B`).
   - All `#[repr(C)]` Rust structs use `metal_params!` to forbid implicit trailing padding (e.g., `u64 + 17*u32` = `72 B` exact, no trailing `_pad0`).
   - When `num_splits == 1`, bind `partial_stats` (`device float2*`, `8 B` min) to `out_or_partial` (never a `4 B` dummy `u32` buffer) so Metal API validation does not flag an under-sized binding.
   - `threadgroup` storage in MSL must be declared inside the `kernel` entry point and passed by `threadgroup` reference to helper functions.
2. **NaN-poisoned tail slots (`0x7E00` sentinel)**:
   - Unused page tail slots may contain `0x7E00` (`Fp16 NaN`) scales or garbage indices. Both Metal 3.1 and Metal 4 kernels strictly zero out-of-range tiles and mask `s > valid_len` before `exp2` accumulation (`0.0f` max abs leak verified under `0x7E00` poisoning).
3. **Refuted Alternatives (with Invalidation / Re-Evaluation Triggers)**:
   - **Block-32 `Fwht32` rotation without `2×2` Haar (Refuted)**: `[MEASURED]` On pure-RoPE `hd=128` where per-32-block RMS varies up to `4.12×`, `Fwht32` suffered `+29%` higher mean KL and `+63%` higher `p95` KL (`0.1133` vs `0.0696`) vs `Full-H_d + 2×2 Haar`; even on partial-RoPE `hd=256 (rot=64|NoPE=192)`, `Full-H_256 + 2×2 Haar` beat both `Fwht32` (`0.01001` vs `0.01061`) and `Grouped RoPE64|NoPE192` (`0.01078`). *Re-evaluate only if* `head_dim` is not a power of 2 (`> 256` or non-SIMD-multiple) where warp-register `Full-H_d` cannot fit in registers.
   - **RMS Key scale `s_0 = ||y|| / sqrt(d)` (Refuted)**: `[MEASURED]` Ignoring codebook radial norm `||c_hat||` degraded attention KL by `+20%` to `+35%` across all three real-weights datasets (`+23.5%` on `hd=256 rot=64`, `+35.1%` on `hd=128` pure-RoPE) at identical byte cost vs HayateQuant Eq. 8 `s_nc = ||y|| / ||c_hat||`. *Re-evaluate*: never for unit-variance Gaussian Lloyd-Max codebooks (`s_nc` is strictly dominated only by per-subblock scales that cost extra bytes).
   - **2-pass Least-Squares Value scale `s_ls = (y · c_hat) / ||c_hat||^2` (Refuted)**: `[MEASURED]` Degraded attention output `relL2` by `+6.5%` (`0.0709` vs `0.0662` on `hd=256`) across all three real-weights datasets while doubling Value write compute, because `s_ls` induces systematic radial shrinkage (`~cos θ ≈ 0.985`) that sums coherently across softmax weights. *Re-evaluate only if* downstream uses post-attention LayerNorm/RMSNorm directly on raw Value outputs before residual addition.
   - **Streaming 64-token per-head Key mean centering (Refuted as unconditional Phase 1 default)**: `[MEASURED]` On QK-Normed `hd=256` checkpoints (`||mu_K|| / RMS(K - mu_K) = 0.354`), subtracting a 64-token prefix mean degraded KL by `+23.6%` (`0.01237` vs `0.00999`) AND broke prefix-independent zero-copy `PrefixCache` sharing. *Re-evaluate only for* non-QK-Normed checkpoints with measured `||mu_K|| / RMS(K - mu_K) > 2.0` as an opt-in non-shared mode.
   - **1D scalar Lloyd-Max (`TQ-MSE`) and 2-bit Values (`HqK4V2`) (Refuted)**: `[MEASURED]` 2D VQ beat 1D scalar `TQ-MSE` by `-17%` to `-18%` KL at identical byte budgets; `V3` (`64` centroids) cut output `relL2` by `2.3×` (`0.1634 -> 0.0709`) over `V2` (`16` centroids) for `+16`–`+32 B/token/head`. *Re-evaluate `V2` only if* extreme UMA pressure demands `> 5×` compression on non-precision-critical workloads.
   - **`DC-Box` / `Super-Box` block-sparse KV indexing (Refuted / Deferred in Gate P1)**: `[MEASURED]` Across `8K` (`hd=256 rot=64`), `4K` (`hd=128 NoPE`), and `2K` (`hd=128 pure-RoPE`) real-weights prompts: (a) `Super-Box` (`256`-token) exact pruning rate was **`0.0%`** in both rotated (UB slack `+25.35` to `+34.59` logits) and unrotated spaces (`+19.39` to `+24.47`); (b) rotated zero-drop `DC-Box` collapsed dense source-code attention (`code KL = 4.25–7.28`, mass `70.8%–83.7%` at `12.7%–25.3%` budgets); (c) scanning `64 B/tok/h` of box bounds (`+28%` UMA bloat, `4.49× -> 3.46×`) yielded only `+2%` (`32K`) to `+8%` (`128K`) theoretical decode Roofline speedup on a `15 GB` hybrid dense model before scorer dispatch overhead. *Re-evaluate only for* Pure-GQA `32L–64L` `>= 128K` workloads using **unrotated** bounding boxes, **per-head union / peak-normalized** GQA aggregation, and a **1-slot Zero-Drop Value Moment Residual** (which reduced sparse dense-code KL `7×–9×` in Gate P1 simulation).
   - **Packing 4 `half2` codebook LUT lookups into `uint4` TG stores in `hq_stage_{k4,v3}_chunk32` (Refuted on Apple10)**: `[MEASURED]` Replacing immediate `dst2[i] = centroids[idx]` `half2` TG stores with `uint4(...)` 128-bit packed stores regressed `T=512, seq=65536` causal prefill by `+2.8%` (`21,248 µs` vs `20,668 µs`) and `16K` by `+3.9%` (`5,496 µs` vs `5,292 µs`), because holding 4 LUT results live simultaneously restricts instruction-level overlap between constant-cache LUT loads and TG SRAM stores. *Re-evaluate only if* a future GPU family penalizes 32-bit TG stores relative to 128-bit stores.
   - **Per-Q-head non-GQA `_m32` prefill/tree dispatch & ceiling-divided `WAVE_TGS` Split-KV (Refuted on Apple10)**: `[MEASURED]` Dispatching 1 Q-head per TG (`256` threads, `18.8 KiB` TG SRAM, `7` barriers/tile) caused `4×–16×` redundant K4/V3 KV loads and LUT dequantizations on `GQA=16`, while `WAVE_TGS.div_ceil(base_tgs)` spilled `32 × 4 = 128 > 120` TGs into a sparse 2nd wave. Replaced by GQA-packed `128`-thread `_m64`/`_m32` + floor-divided `WAVE_TGS = 160` Split-KV.

## Verification & Provenance
- `make build metallib` (`xcrun metal -Wall`, both `-std=metal3.1` and `-std=metal4.0`): **0 warnings**.
- `cargo test -p metal --test test_hq_kv_poc`: **`5/5 PASS`** (`Full-H_{128,256} + 2×2 Haar` orthogonality `<= 1e-5`, `128×128 tau=4` `100.000%` coverage, split-plane `4+2` round-trip, `K4`/`V3` cosine & FP64 attention parity).
- `MTL_DEBUG_LAYER=1 cargo test -p metal --test test_hq_kv_gpu`: **`6/6 PASS`** (`< 1e-5` rotation, `< 1e-4` Metal 3.1 paged/split/tree attention, `<= 7.75e-5` Apple10 Metal 4 `_r1`/GQA-packed `_m64`/`_m32`/`tree` parity across `hd ∈ {128, 256}`, `GQA ∈ {1, 2, 4, 6, 8, 16}`, aligned/unaligned token counts, `0x7E00` NaN tail immunity, `c=4` overlapped multi-lane `stage_at`/`combine_at` `< 1e-6`, bit-exact multi-layer compaction, all PSO `max_threads_per_threadgroup = 1024`).
- `MTL_DEBUG_LAYER=1 make verify -- --kernel hq_kv`: **`46` cases PASS** on `Apple M5 Max` (`max_abs = 0.0000398` / `3.98e-5`, `1,095.6 ms`, covering `hd=128 gqa=16` & `hd=256 gqa∈{6,8}` across `tokens∈{7, 16, 37}` and `ns∈{1, 2}`) and **`13` cases PASS** on `Apple M2 Ultra` (`max_abs = 2.38e-7`, `max_rel = 1.09e-4`, `113.3 ms`, Apple10-only TensorOps cases skipped cleanly via `supports_hq_kv_tensor() == false`).
- `make verify negative-control hq_kv`: **`PASS`** on both `Apple M5 Max` and `Apple M2 Ultra` (perturbed centroids, flipped signs, and mismatched seeds rejected).
- `MTL_DEBUG_LAYER=1 cargo test -p qwen3_5 --test hqk4v3_integration`: **`2/2 PASS`** on both `Apple M5 Max` (`hd=128` prefill logit cosine `0.999415` vs `BF16`) and `Apple M2 Ultra` (`hd=128` prefill logit cosine `0.999533` vs `BF16`, prefix save/restore `max_diff = 0.001249`, batch vs single-lane `max_diff = 1e-6`, `hd=32` rejected cleanly).
- Hardware verified: `Apple M5 Max (40c, apple10 / metal4, macOS 26.6)` and `Apple M2 Ultra (apple8 / metal3.1, macOS 27.2)`.
