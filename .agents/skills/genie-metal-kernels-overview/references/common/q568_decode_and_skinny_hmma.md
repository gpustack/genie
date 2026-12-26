# Affine `Q5G64` / `Q6G64` / `Q8G64` Decode (`M = 1`) & Skinny (`M = 2..=8`) HMMA Kernels

> Target family: `common` (`apple7`–`apple10+`) · Metal: `metal3 | metal4`
> Status: `✅ Verified`

## Purpose
Eliminate register/SRAM occupancy bloat on `M = 1` decode, `8×` weight re-read / `50%`-idle HMMA column waste on `M = 2..=8` skinny batches across `Q5G64`, `Q6G64`, and `Q8G64`, and `200–250+` redundant inter-dispatch barriers + `N <= 512` split-K barrier storms across sibling `Q8G64` projections sharing a common input `x` via zero-duplication multi-pointer `q8_matmul_row_{pair,triple,quad}` and `q8_matmul_skinny_{pair,triple,quad}`.

## Hardware Fact & Roofline
- **Bit-width Roofline (`M_ridge` on Apple M5 Max `40c`, `538 GB/s` RO, `~15.5 TFLOPS` `simdgroup_half8x8`)**:
  - `Q5G64` (`0.6875 B/w` incl. BF16 scale/bias): `M_ridge ≈ 10` `[INFERRED]`.
  - `Q6G64` (`0.8125 B/w` incl. BF16 scale/bias): `M_ridge ≈ 12` `[INFERRED]`.
  - `Q8G64` (`1.0625 B/w` incl. BF16 scale/bias): `M_ridge ≈ 15` `[INFERRED]`.
  - Both `M = 1` (`Decode`) and `M = 2..=8` (`Skinny`) sit strictly below `M_ridge` across `apple7`–`apple10+` and are memory-bandwidth + dispatch-barrier bound.
- **Measured Apple M5 Max (`40c`, `apple10`/`metal4`) throughput (`bench_q568_decode_and_skinny`, cold-DRAM `> 256 MB` rings & `288`-dispatch / `489.74 MB` schedules with `16`-CB DVFS warmup)**:
  - **`Q8G64` wide vocab projection (`N = 200058, K = 2304`, `489.74 MB`)**:
    - `M = 1` (`q8_matmul_row`, `2` rows/SG = `8` rows/TG): **`0.819 ms`** vs `1`-row/SG `0.842 ms` (`-0.024 ms`; microbench `0.817–0.844 ms`, `580–598 GB/s` weight BW) `[MEASURED]`.
    - `M = 8` (`q8_matmul_skinny`): **`0.921 ms` (`531.68 GB/s` weight BW, `538.63 GB/s` r+w, `min = 0.909 ms`)** vs legacy `1.390 ms` (`352.21 GB/s`) = **`1.51×` faster (`100.1%` of M5 Max `538 GB/s` RO DRAM ceiling)** `[MEASURED]`.
  - **`Q6G64` projections (`[2048, 2304]`, `[512, 2304]`, `[2304, 2048]`, and `48`-visit × `6`-op `288`-dispatch `690.09 MB` loop)**:
    - `M = 1` (`q6_matmul_row`, `2` rows/SG = `8` rows/TG on `N > 512`):
      - End-to-end `48`-visit loop (`D = 2304`): **`2.449 ms`** vs `1`-row/SG `2.611 ms` (**`-0.162 ms`, `-6.2%`**); `64L` `H = 5120` dynamic `Q6` projections: **`5.950 ms`** vs `6.084 ms` (**`-0.134 ms`**) `[MEASURED]`.
      - `1 × 2048 × 2304` (`3.83 MB`): **`0.0091 ms` (`419.33–423.52 GB/s`)** `[MEASURED]`.
      - `1 × 2304 × 2048` (`3.83 MB`): **`0.0087 ms` (`438.87–441.04 GB/s`)** `[MEASURED]`.
      - `1 × 512 × 2304` (`0.96 MB`): **`0.0038 ms` (`251.40–252.14 GB/s`)** vs legacy `0.0041 ms` (`235.64 GB/s`; bounded by `1.78 µs` DRAM + `~2.0 µs` implicit Metal inter-dispatch barrier) `[MEASURED]`.
      - `288`-dispatch (`690.09 MB`): **`1.813–1.831 ms` (`376.9–380.6 GB/s` incl. `288` encoder barriers, `min = 1.807 ms`)** vs legacy `1.897 ms` (`2.88 ms` / `239 GB/s` under split-CB attribution) `[MEASURED]`.
    - `M = 8` (`q6_matmul_skinny`):
      - `8 × 2048 × 2304`: **`0.0112 ms` (`341.71 GB/s`)** vs legacy `0.0188 ms` (`204.33 GB/s`, **`1.68×` faster**) `[MEASURED]`.
      - `8 × 512 × 2304`: **`0.0050 ms` (`190.22 GB/s`)** vs legacy `0.0084 ms` (`114.15 GB/s`, **`1.68×` faster**) `[MEASURED]`.
      - `8 × 2304 × 2048`: **`0.0106 ms` (`361.44 GB/s`)** vs legacy `0.0190 ms` (`201.31 GB/s`, **`1.79×` faster**) `[MEASURED]`.
      - `288`-dispatch (`690.09 MB`): **`2.320 ms` (`297.49 GB/s`, `min = 2.311 ms`)** vs legacy `3.921 ms` (`176.01 GB/s` unsplit; **`5.84 ms` / `118 GB/s` attributed -> `2.52×` faster**, and **`6.31×` faster** than `8 ×` single-row `q6_matmul_row`) `[MEASURED]`.
  - **`Q5G64` projections (`[2048, 2304]`, `[512, 2304]`, `[2304, 2048]`, and `288`-dispatch `583.93 MB` loop)**:
    - `M = 1` (`q5_matmul_row`): `1 × 2048 × 2304` **`0.0092 ms` (`352.88–354.42 GB/s`)** vs legacy `0.0104 ms` (`312.54 GB/s`); `1 × 2304 × 2048` **`0.0080–0.0082 ms` (`393.9–405.0 GB/s`)** vs legacy `0.0087 ms` (`374.20 GB/s`) `[MEASURED]`.
    - `M = 8` (`q5_matmul_skinny`):
      - `8 × 2048 × 2304`: **`0.0112 ms` (`290.27 GB/s`)** vs legacy `0.0301 ms` (`107.84 GB/s`, **`2.69×` faster**) `[MEASURED]`.
      - `8 × 512 × 2304`: **`0.0051 ms` (`158.27 GB/s`)** vs legacy `0.0116 ms` (`69.94 GB/s`, **`2.27×` faster**) `[MEASURED]`.
      - `8 × 2304 × 2048`: **`0.0106 ms` (`306.82 GB/s`)** vs legacy `0.0246 ms` (`132.11 GB/s`, **`2.32×` faster**) `[MEASURED]`.
      - `288`-dispatch (`583.93 MB`): **`2.318 ms` (`251.94 GB/s`)** vs legacy `5.727 ms` (`101.96 GB/s`, **`2.47×` faster**) `[MEASURED]`.
  - **`Q8G64` medium shapes (`M = 1` / `M = 8`)**:
    - `2048 × 2304`: `M = 1` **`0.0110 ms` (`453.92 GB/s`)**, `M = 8` **`0.0129 ms` (`388.26 GB/s`)** vs legacy `0.0189 ms` (`265.54 GB/s`, **`1.47×` faster**) `[MEASURED]`.
    - `2304 × 2048`: `M = 1` **`0.0108 ms` (`464.54 GB/s`)**, `M = 8` **`0.0124 ms` (`405.60 GB/s`)** vs legacy `0.0192 ms` (`261.06 GB/s`, **`1.55×` faster**) `[MEASURED]`.
  - **Multi-projection `Q8G64` sibling fusion (`q8_matmul_row_{pair,triple,quad}` & `q8_matmul_skinny_{pair,triple,quad}`, `bench_q8_multi_proj_decode_and_skinny` across `30 × [8192, 4096, 32, 32] + 10 × [8192, 512, 512, 128] + 40 × [128, 512, 512, 1]` at `K = 2048`, `1.11 GB` total weights, `320 -> 80` dispatches)**:
    - `M = 1` (`q8_matmul_row_quad`): **`2.333 ms` (`475.8 GB/s`)** vs `320` separate `q8_matmul_row` dispatches `2.875 ms` (`386.1 GB/s`) = **`1.232×` faster (`-0.542 ms` per `1.11 GB`)** by eliminating `240` inter-dispatch barriers and promoting `N <= 512` sibling legs (`512`, `128`, `32`) out of `1`-row/TG barrier-synchronized split-K into zero-barrier `8`-row/TG (`2`-row/SG) tiles whenever `sum(N_i) > 512` `[MEASURED]`.
    - `M = 4` (`q8_matmul_skinny_quad`): **`2.646 ms`** vs `320` separate `q8_matmul_skinny` dispatches `3.444 ms` = **`1.302×` faster (`-0.798 ms` per `1.11 GB`)** `[MEASURED]`.

## When Needed (Trigger)
- Route `(Q5G64 | Q6G64 | Q8G64, RowRegime::Decode, *)` (`M = 1`) to `q{5,6,8}_matmul_row` (`Q5Row`, `Q6Row`, `Q8Row`):
  - `N <= 512 && K >= 256`: `groups_x = N`, `128` threads (`4`-way intra-TG split-K on 1 output row, `2×` warp-uniform raw-word K-unroll, `16 B` `shared_part`).
  - `N > 512 || K < 256`:
    - `Q6`/`Q8` (`q6_matmul_row`, `q8_matmul_row`): `groups_x = ceil(N / 8)`, `128` threads (`2` output rows per simdgroup, zero barriers, sharing L1 `float4` activation loads and `sum_x` while overlapping two row weight fetches in flight; raw `uint4` packed loads only — never pre-unpack `float4×4` arrays).
    - `Q5` (`q5_matmul_row`, `q5_row_dispatch`): `groups_x = ceil(N / 4)`, `128` threads (`1` output row per simdgroup, zero barriers, `2×` raw-word K-unroll; `32`-weight `5-uint` half-groups when `K % 1024 == 0` and `16`-weight `3-uint` quarter-groups when `K % 1024 != 0` so `K = 2304` avoids a `75%`-idle tail step).
- Route `(Q5G64 | Q6G64 | Q8G64, RowRegime::Skinny, *)` (`M = 2..=8`, `N >= 64`) across all hardware tiers (`BaselineMma`, `HalfMma`, `TensorOps`) to `q{5,6,8}_matmul_skinny` (`Q5Skinny`, `Q6Skinny`, `Q8Skinny`, `ActivationFormat::F32` — zero external scratch required):
  - `N < 1024`: `NT = 1, S = 16` (`8` cols/TG, `512` threads/TG = `1,024` warps at `N = 512`, `4 KiB` `part[1024]`).
  - `N >= 1024`: `NT = 2, S = 8` (`16` cols/TG, `256` threads/TG, `4 KiB` `part[1024]`).
- **Multi-projection sibling `Q8G64` fusion (`2..=4` projections sharing `x` at `M = 1..=8`)**:
  - Route `M = 1` to `q8_matmul_row_{pair,triple,quad}` and `M = 2..=8` to `q8_matmul_skinny_{pair,triple,quad}` (`encode_q8_matmul_{pair,triple,quad}` with borrowed `Q8Projection` descriptors — `0 B` weight duplication).
  - Gate split-K vs `8`-row/TG (`2`-row/SG) in `q8_matmul_row_{pair,triple,quad}` on **aggregate** `total_out = sum(N_i) <= 512` (with `N_i == 1` kept on `4`-warp split-K so single-row scalar gates do not idle `3` of `4` warps), and gate `NT = 1, S = 16` vs `NT = 2, S = 8` in `q8_matmul_skinny_{pair,triple,quad}` on `total_out < 1024`.
- **When NOT to use `q{5,6,8}_matmul_skinny`**:
  - `M == 1` (use `q{5,6,8}_matmul_row`).
  - `N < 64` exact-FP32 small projections (use `q{5,6,8}_matmul_row` split-K).
  - `M >= 9` (`SmallBlock`/`MedBlock`/`LargeBlock`: use `q{5,6,8}_matmul_mma` on `BaselineMma`/`HalfMma` or `q{5,6,8}_matmul_tensor{_m64}` on `TensorOps`).

## Data Orchestration & Minimal MSL Pattern
```metal
// 1. Scoreboard-pipelined skinny HMMA (`q68_matmul_skinny_tile<IS_Q8, NT, S>`):
//    Issue ALL `NT` weight/scale/bias DRAM loads and L1 activation loads BEFORE
//    any dependent bit-shifts so all `NT` tiles overlap in one DRAM flight window.
uint4 raw_w[NT];
ushort raw_s[NT], raw_b[NT];
for (uint t = 0u; t < NT; ++t) {
    device const uint* wp = wptr[t] + w_col;
    raw_w[t] = IS_Q8 ? *reinterpret_cast<device const uint4*>(wp)
                     : uint4(wp[0], wp[1], wp[2], 0u); // 4B-aligned scalar loads!
    raw_s[t] = sptr[t][g];
    raw_b[t] = bptr[t][g];
}
// Consume L1-hot activations + compute FP32 `sum_r` while DRAM loads complete:
const float4 fa0 = *reinterpret_cast<device const float4*>(x0_base + xo);
const float4 fa1 = *reinterpret_cast<device const float4*>(x0_base + xo + 4ul);
// ...
// Centered IEEE-754 binary16 exponent injection (`0x6400 == 1024.0h`) into HMMA:
// Q5: -1040.0h (q - 16), Q6: -1056.0h (q - 32), Q8: -1152.0h (q - 128)
uint pair = (p0[t].x & MASK) | ((p0[t].y & MASK) << 16u) | 0x64006400u;
reinterpret_cast<thread half2&>(a.thread_elements()) = as_type<half2>(pair) - half2(CENTER);
simdgroup_multiply_accumulate(P[t], a, b, P[t]);
```

## Gotchas & Refutations
- **Refutation (Unaligned `packed_uint2` 8-weight per-lane loads in `Q5`/`Q6`)**:
  - Loading 8 weights per lane via `packed_uint2` at odd `4-byte` offsets (`w_lane_off = 1, 3, 5, 7`) with overlapping words across adjacent lanes cut M5 Max `M = 1` bandwidth from `416–456 GB/s` down to **`199–300 GB/s`** due to serialized misaligned 64-bit LSU micro-ops and doubled loop/scale overhead. Always use `4-byte`/`16-byte` aligned `16`-weight (`3 uint` / `uint4`) or `32`-weight (`5 uint`) chunks. `[MEASURED]`
- **Refutation (Pre-unpacking multi-row `float4×4` structs up front on `M = 1`)**:
  - Holding four unpacked `16`-float weight structs (`64` float regs) simultaneously for `2 rows × 2× K-unroll` inflated `q6_matmul_row` allocation past `~96` registers/thread and dropped `[2048, 2304]` `M = 1` throughput from **`423.5 GB/s` (`0.0091 ms`)** to **`319.9 GB/s` (`0.0120 ms`)**. Preload only raw packed `uint` words (`3–4` regs) and stream scalar `fma(q.x, a.x, dot)` on the fly (`~24` regs total). `[MEASURED]`
- **Refutation (Register multi-row split-K at `M = 8, N = 512` vs `tile<1, 16>` HMMA)**:
  - Launching `groups_x = 512` TGs of scalar `8`-row register GEMV read `512 × 73.7 KB = 37.7 MB` of `FP32` activations (`39×` the `0.96 MB` weight size!), regressing `8 × 512 × 2304` `Q6` from **`0.0050 ms` (`190.2 GB/s`)** to **`0.0115 ms` (`83.3 GB/s`, `2.3×` slower)**. Keeping `simdgroup_half8x8` HMMA with `NT = 1, S = 16` (`512` threads/TG = `1,024` warps, `4 KiB` SRAM) shares activations across 8 columns while saturating warps. `[MEASURED]`
- **Refutation (`8 KiB` `tile<2, 16>` & `6 KiB` `tile<2, 12>` TG SRAM vs `4 KiB` `tile<2, 8>` on `N >= 1024`)**:
  - Increasing `part` above `4 KiB` (`384` threads `6 KiB` `tile<2, 12>` or `512` threads `8 KiB` `tile<2, 16>`) capped core residency at `2` TGs/core instead of `4` TGs/core (`4 × 256 = 1,024` threads), regressing `288`-dispatch `Q6 M = 8` from **`2.320 ms` (`297.5 GB/s`)** to **`2.446–2.548 ms` (`270.9–282.1 GB/s`)**. Keep `part` strictly at `4 KiB` (`1,024` floats = `16×1×64` for `N < 1024` and `8×2×64` for `N >= 1024`). `[MEASURED]`
- **Legacy `4`-column HMMA trap (`fm < 4`)**: Launching `groups_x = ceil(N / 4)` with `active_col = (fm < 4)` wastes `50%` of every `8×8` HMMA and quadruples `FP32` activation traffic (`3.69 GB` on `N = 200058`), capping `8 × 200058 × 2304` `Q8` at `1.390 ms` (`352 GB/s`) vs **`0.921 ms` (`538.6 GB/s` r+w)** with `NT = 2, S = 8` (`16` active cols/TG). `[MEASURED]`
- **Refutation (`S = 4`, `128` threads on `q{5,6,8}_matmul_skinny` for `K = 2304`, `G = 36`)**:
  - Halving warps/TG from `S = 8` (`256` threads) to `S = 4` (`128` threads) to make `36 / 4 = 9` divide evenly (eliminating the `36 / 8 = 4.5` remainder step) halved concurrent in-flight DRAM weight fetches per threadgroup and **regressed** `q6_matmul_skinny` across `48` visits on `40c` `apple10` from **`3.169 → 3.279 ms` (`+0.110 ms`)**. Keep `NT = 2, S = 8` (`256` threads, `4 KiB` SRAM). *Re-evaluation trigger*: GPUs with `<= 16` cores where `S = 8` oversubscribes TG SRAM or causes register spills. `[MEASURED]`
- **Refutation (`4` rows/SG `16`-row/TG `uint4×4` register tiling in `q8_matmul_row_quad` when `total_out >= 2048`)**:
  - Doubling per-simdgroup output rows from `2` (`8` rows/TG) to `4` (`16` rows/TG) to overlap four `uint4` row fetches and halve L1 `x` reads pushed VGPR usage past the `48`-register occupancy boundary and regressed the `80`-dispatch `1.11 GB` `Q8G64` `M = 1` schedule on `40c` Apple M5 Max from **`2.333 ms` (`475.8 GB/s`)** to **`2.396 ms` (`+0.063 ms`)**. Keep warp-uniform pointer selection delegating directly to the single-body `2`-row/SG `q68_matmul_row_impl<true>`. *Re-evaluation trigger*: future GPUs with wider per-SIMD register files where `4 × uint4` + `4 × float4` stays at maximum threadgroup occupancy, or `K >= 8192` projections bound by L1 activation port pressure. `[MEASURED]`
- **DVFS warmup after host buffer setup**: Allocating `> 256 MB` benchmark rings on CPU idles the GPU for `~200+ ms`, dropping macOS GPU P-states so `4` short (`~0.6 ms`) warmup CBs yield bimodal `0.009–0.014 ms` medians; always run `>= 15 ms` of continuous GPU warmup (`>= 16` CBs) before timing. `[MEASURED]`
- **Apple8 `HalfMma` `Q8G64` `M = 2..=32` Balanced Sub-Batch `q8_matmul_skinny_f16` & Coalesced `q8_matmul_mma` (`apple8 / metal3.1`, Apple M2 Ultra) `[MEASURED]`**:
  - Routing `Q8G64` `SmallBlock` (`M = 9..=32`) on `HardwareTier::HalfMma` to `q8_matmul_skinny_f16` (with narrow-deep `ks4` for `[260, 8192]` HC down-projections) avoids the `16×` cache-line thrash (`24.5 GB/s`, `155 ms` on `M = 32` verify) of the legacy scalar `q8_matmul_mma`, while upgrading `q8_matmul_mma` itself to coalesced `4`-lane/row K-strided loads for `M >= 33` prefill.
  - **Boundary gotcha — `M = 17` Sub-Batch Split Invariant (`16 + 1` crashes `skinny_f16`, use `rows / 2` + `rows - rows / 2`)**: When splitting `rows ∈ 17..=32` into two `<= 16`-row `q8_matmul_skinny_f16` sub-batches to reuse `16`-row `skinny_f32_to_f16_rowsums` scratch with zero extra allocations, naively taking `16 + (rows - 16)` emits a `1`-row remainder at `M = 17` that violates `skinny_f16`'s `rows ∈ 2..=16` invariant. Splitting symmetrically into `first_rows = rows / 2` and `rem_rows = rows - first_rows` guarantees both halves fall in `8..=16` (`17 -> 8 + 9`, `32 -> 16 + 16`), balances GPU work, and validates both scratch views up front before encoding sub-batch 0 (`27/27` suites PASS on Apple M2 Ultra `make verify`, `affine_g64_small_m_matrix` `256/256` cases `max_abs = 2.14e-3`). `[MEASURED]`
- **`M = 1` `N = 512` Split-K Barrier Trap & Apple8 `M = 32 -> 48..64` `q8_matmul_skinny_f16` Cliff (`40L` `250`-proj trunk, `K = 2048`) `[MEASURED]`**:
  - At `M = 1`, `N = 512` projections (`40× shared.{gate,up}`, `10× k/v_proj`) trigger `q{6,8}_matmul_row`'s `N <= 512` `1`-row/TG `4`-SG Split-K barrier path while re-reading `norm_x` across siblings. Load-time row concatenation along `out_features` (`(qkv, z) -> [12288, 2048]`, `(q, k, v) -> [9216, 2048]`, `(shared.gate, shared.up) -> [1024, 2048]`, zero weight duplication) promotes all narrow `N = 512` legs above `N > 512` into zero-barrier `8`-row/TG streaming GEMV, cutting `250 -> 160` dispatches (`3.283 → 2.980 ms` on Apple10 `Q6G64`, `5.87 → 5.05 ms` on Apple8 `Q8G64`).
  - On Apple8 (`M2 Ultra`), exceeding `M = 32` (`2`-chunk `q8_matmul_skinny_f16`: `9.10 ms/250 proj`) into `M = 48..64` drops into unsplit `q8_matmul_mma` / `q8_matmul_mma_half_wide` (`50.5–56.0 ms/250 proj`, **`6.15×` cliff**); keep speculative/small-batch schedules within `M <= 32` on `HardwareTier::HalfMma`. `[MEASURED]`
- **Apple8 Split-K `q6_matmul_skinny_f16`, Fused Draft Bridge (`embed_gather_copy_hidden_*_r1_f32`), & 2-Stage `Q2G64 -> Q8G64` Draft `lm_head` (`Q2DraftLmHead`) `[MEASURED]`**:
  - Extending `q68_matmul_skinny_f16_tile` (`SkinnyF16Act { half, row_sums }`) with `Q6G64` Split-K `SK = 4` (`q6_matmul_skinny_f16_r1_n2_ks4` + `q68_skinny_reduce_f32`) mirrors `q8_matmul_skinny_f16` for `rows in 2..=16` on `HardwareTier::HalfMma` while preserving `BF16` `(scale, bias)` per group-64.
  - `embed_gather_copy_hidden_{q8,q6,q5,q4,bf16,f32}_r1_f32` collapses draft-step `[sampled_tok] -> gather -> hidden copy -> draft_tokens_out` into one GPU dispatch (eliminating host token readbacks).
  - `Q2DraftLmHead` repacks `Q8G64 [V, K]` weights on GPU (`quantize_q8_g64_to_q2_g64`, `BF16` `q8` scales/biases converted to `half2(scale, bias)` in `20 B` per 64 weights), scans `128`-row tiles via `uint2` coalesced loads + `q2_dot16` (`q2_matmul_tile_winners_g64_{r1,r2,r8}`), and rescores winning candidate IDs against exact `Q8G64` weights (`q8_matmul_indexed_{argmax,scores}_g64_*` + `q8_indexed_argmax_final_{f32,r8}`, verified on `V = 1024, K = 256` at `r1`, `r2`, and `r8` `M = 4` scores/argmax under `MTL_DEBUG_LAYER=1`). Avoiding dynamic-indexed local arrays (`dot_q[r]`, `acc[r]`) inside runtime-bounded `for (r < R)` loops eliminates Metal stack-memory `alloca` spills; combining register-clean `q2_matmul_tile_winners_g64_r2` (2-output-row weight amortization across both input rows) with multi-row GPU argmax (`encode_q2_q8_draft_argmax_r8`) cut 2-lane 3-step `V = 262144, K = 3072` draft latency on Apple10 (`M5 Max`) from **`14.54 ms/round` → `1.64–2.05 ms/round`** (**`7.5×`**). `[MEASURED]`

## Verification & Provenance
- `make lint metallib` (`0` warnings).
- `genie-verify kernels` (`linear_matrix` `54` cases covering `M = 1`, `M = 4`, `M = 8` across all `WeightFormat`s, `q5_affine` `8` cases, `q6_q8_affine` covering standalone + `q8_matmul_{row,skinny}_{pair,triple,quad}` heterogeneous shapes — `PASS`) + `--kernel linear_matrix --negative-control` (`FAIL` as required).
- `cargo test --release -p metal --features device-tests --lib bench_q8_multi_proj_decode_and_skinny -- --ignored --nocapture` and `bench_q568_decode_and_skinny -- --ignored --nocapture` on Apple M5 Max (`40c`, `apple10`/`metal4`, macOS 26).
