# Self-Probing Roofline & Parallel Speculative Verify Budget

> Target family: `common` (`apple7`–`apple10+`) · Metal: `metal3 | metal4`
> Status: `✅ Verified` (hardware self-probe `crates/metal/src/nn/roofline.rs` verified on both Apple8 M2 Ultra and Apple10 M5 Max)

## Purpose
Derive kernel regime thresholds and parallel speculative verification budgets (block width `W`, tree node budget `T`, and multi-lane batch width `L × W`) from the host's **measured compute-to-bandwidth ratio** and the loaded weights' **effective bit-width**, rather than hardcoding chip-generation constants.

## Hardware Fact & Roofline
1. **Why GPU family alone is insufficient**:
   - `MTLGPUFamily` (`apple8`, `apple9`, `apple10`) tells us **instruction/unit legality** (e.g., whether Metal 4 TensorOps or W4A8 INT8 exist), NOT the host's actual `TFLOPS / BW` ratio.
   - Within one generation, base / Pro / Max / Ultra SKUs differ in core count, memory channel count, L2 cache size, and sustained thermal clock envelope.
   - The true Roofline ridge point scales jointly with hardware ratio AND weight storage `W_bytes`:
     $$M_{\text{ridge}} \approx \frac{\text{TFLOPS}_{\text{eff}}}{\text{BW}_{\text{eff (TB/s)}}} \cdot \frac{W_{\text{bytes}}}{2}$$
2. **Parallel block/tree/multi-lane verify impact diverges sharply across chips**:
   - **Why parallel beats serial**:
     - Draft phase: block-diffusion drafting produces `W` candidate tokens (or a candidate tree) in **one** forward pass instead of `W` serial drafter launches.
     - Verify phase: single-token target decode (`M = 1`) is deeply bandwidth-bound. Any parallel verify batch `M <= M_ridge` reuses the same DRAM weight read across `M` tokens at near-zero marginal compute cost.
   - **M2 Ultra (`apple8`, `76c`, ~`700 GB/s` RO, ~`27 TFLOPS` FP16)**:
     - Compute/BW ratio `~38` → `M_ridge(Q4) ≈ 10` `[INFERRED]`.
     - **Empirical silicon proof (`64L H=5120 I=17408 Q4G64` on Apple M2 Ultra)**: `[MEASURED]`
       - Plain continuous batching baseline: `1×: 33.95`, `2×: 36.80`, `4×: 64.33`, `8×: 98.69 tok/s`.
       - Multi-lane parallel verify (`W = 8`): `1×: 65.13` (`1.92×`), **`2×: 78.48 tok/s` (`+113%` / `2.13×` over plain batch!)**, but `4×` (`M = 32`) dropped to `32.82 tok/s` (`-49%`) and `8×` (`M = 64`) dropped to `57.27 tok/s` (`-42%`) upon hitting M2 Ultra's `27 TFLOPS` compute wall!
     - **Runtime self-probe (`roofline-v2`, `N = K = 5120`, 16 dispatches/sample, `crates/metal/src/nn/roofline.rs`)**: `[MEASURED]`
       - Apple M2 Ultra (`apple8`): `t8 = 72.9 us`, `t16 = 118.3 us` (`r16 = 1.62 <= 1.85`), `t32 = 504.8 us` (`r32 = 6.92 > 2.15`) → auto-derives `spec_max_lanes = 2` with zero chip hardcoding.
       - Verified end-to-end with auto-derived ceiling (`64L H=5120 I=17408 Q4G64` on Apple M2 Ultra): `1×: 64.78` (`1.91×`), **`2×: 78.73 tok/s` (`+114%`!)**, `4×: 63.30 tok/s`, `8×: 96.78 tok/s` (`100.0%` greedy parity) `[MEASURED]`.
   - **M5 Max (`apple10`, `40c`, ~`538 GB/s` RO, ~`63.7 TFLOPS` FP16 / ~`127 TFLOPS` INT8)**:
     - Compute/BW ratio `~116` (W4A16) / `~232` (W4A8) → `M_ridge(Q4) ≈ 29` (W4A16) / `~58` (W4A8) `[INFERRED]`.
     - **Runtime self-probe (`roofline-v2`, `N = K = 5120`, 16 dispatches/sample)**: `[MEASURED]`
       - Apple M5 Max (`apple10`): `t8 = 168.5 us` (`skinny_f16`), `t16 = 108.2 us` (`q4_matmul_tensor_m32`), `t32 = 75.3 us` (`r32 = 0.45 <= 2.15`) → auto-derives `spec_max_lanes = 8` with zero chip hardcoding.
     - Verified end-to-end with Zero-SRAM `q4_matmul_tensor_m32` + tile-aligned multi-lane verify (`64L H=5120 I=17408 Q4G64` on Apple M5 Max):
       - Prefill `512 / 2048`: `850.3 / 849.9 tok/s` (matches baseline `863.7 / 849.8` after `replan_capture` no-shrink guard); Decode `1×: 83.72 tok/s` (`2.65×`), `2× / 4× / 8×`: **`107.22 / 149.31 / 188.84 tok/s`** (`100.0%` greedy parity) `[MEASURED]`.
       - **One-pass weight-read law**: Packing all `8` lanes at `W = 4` (`32` rows, one 15 GB weight read) beats two `4 × 8` sub-batches (`2 × 32` rows, two 15 GB weight reads) by **`+53–68%`** (`194.8` vs `116.0 tok/s` pure decode) while retaining 87% of `W = 8` per-lane acceptance (`~2.45` vs `~2.82` tok/round) `[MEASURED]`.

      - **Multi-lane batched drafter + heterogeneous cross-lane verify budget (`64L H=5120 I=17408 Q4G64` target with `48` recurrent layers + `5L H=5120 I=17408` 8-row block-diffusion drafter, `V = 248,320`, on Apple M5 Max)**: `[MEASURED]`
        - **Batched drafter GPU Amdahl reduction (`17.05 ms -> 9.95 ms` at `8 × 8 = 64` rows, `-41.6%`)**:
          - `dflash_select_edges` (`16` candidates, `rank = 256`): replacing `1` simdgroup/position strided codebook reads (`8` per-lane launches) with an 8-simdgroup (`256`-thread) coalesced `dim = lane + i * 32` kernel caching `context[8]` and `succ[8][8]` in registers + SRAM row-0 broadcast at `position == 0` cuts GPU time from **`2.46 ms -> 0.019 ms`** (`129×` speedup, `1` 2-D launch across all `8 × 7` positions) `[MEASURED]`.
          - Two-range zero-copy `Buffer::byte_slice` active-vocabulary subset projection (`148,288` leading + `320` trailing = `148,608 / 248,320` = `59.8%` rows when anchor and trailing `63` committed tokens stay in subset, falling back seamlessly to full `248,320` rows) + single-launch 2-D `dflash_select_candidates` cuts candidate selection from **`0.82 ms -> 0.100 ms`** (`8.2×` speedup) and shrinks `lm_head` matmul by `40%` `[MEASURED]`.
          - Routing `rows >= 33` drafter backbone projections to `q4_matmul_tensor_w4a8{_bf16}_m64` plus block-strided `dflash_conv_stage{_residual}` (`80 -> 10` launches, `0.182 ms` total) and single-pass `dflash_draft_context_kv` (`40 -> 5` launches, `0.018 ms` total) brings total drafter GPU time to `9.95 ms` with `0 B` extra resident scratch `[MEASURED]`.
        - **Tile-aligned heterogeneous cross-lane verify budget**:
          - At `conc = 8`, target verify GPU cost is **`80.9 ms`** at `M = 32` (`q4_matmul_tensor_m32` zero-SRAM FP16), **`112.9 ms`** at `M = 64` under W4A8 (`q4_matmul_tensor_w4a8_m64`, `1.35×` total cycle cost ratio), and **`143.9 ms`** at `M = 64` under FP16 (`q4_matmul_tensor_m64`, `1.72×` cliff; intermediate `M = 48` still pays `141.3 ms` FP16 / `117.2 ms` W4A8 due to `BM = 64` tiling) `[MEASURED]`.
          - Replacing static uniform `W = 4` (`n = 3`) / `W = 8` (`n = 7`) per-lane caps with best-first cross-lane slot allocation (`W_l in 1..=8`, online 16-cycle MAP logistic calibration + `[0.70, 1.00]` remaining-token straggler weight, snapping `total_rows` between `M = 32` and `M = 64`) lifts end-to-end throughput to **`1×: 84.55 / 90.53 tok/s`**, **`2×: 123.17 / 107.35 tok/s`**, **`4×: 166.31 / 156.28 tok/s`**, and **`8×: 213.27 / 222.40 tok/s`** (`bf16 / int8` medians; `216.60 / 226.87 tok/s` peaks) with `100.0%` greedy parity `[MEASURED]`.
      - **Block-diffusion drafter compact BF16 ring + fused selector + architecture-aware `1×` verify budgeting (`Apple M5 Max`, `40c`, `apple10`/`metal4`)**: `[MEASURED]`
        - **Drafter kernel & ring bandwidth reduction**:
          - Storing drafter KV context rings in RNE `BF16` (`ushort4`) and tiling `2` query rows per `(kvh, split_k)` threadgroup in `dflash_draft_attention` halves resident ring memory and cuts ring DRAM reads by `4×` per layer; fusing `dflash_draft_context_kv` directly into modulo-window `BF16` ring slots and fusing `dflash_draft_split_qkv` + `simd_shuffle_xor(..., 16)` RoPE (`head_dim = 128`) + `dflash_conv_stage` / `dflash_draft_norm` `skinny_f16_rowsums` epilogues reduces per-round drafter dispatches from `135 -> 105` `[MEASURED]`.
          - Replacing `48`-barrier iterative top-`16` scanning in `dflash_select_candidates` with a coalesced `float4` scan + `max4 >= tv[3]` fast reject + single-barrier two-level simdgroup reduction (`48 -> 1` TG barrier), plus moving tanh logit softcapping and cumulative path-confidence gating onto GPU `dflash_select_walk` (`2`-word `select_count + select_tokens` readback instead of `6` full selector buffers), brings single-lane drafter GPU latency to `4.07 ms/rnd` (`H = 5120`, `V_sub = 148,608` Q4G64) and `2.06 ms/rnd` (`H = 2048`, `V = 201,024` Q8G64) `[MEASURED]`.
        - **Dense 48-layer recurrent hybrid `1×` cliff vs suffix-lookup step-up (`64L H=5120 I=17408 Q4G64`)**:
          - At `1×` decode, `W <= 8` (`k <= 7` drafted nodes) runs on fused `q4_matmul_skinny_f16_*_s8` + `gdn_step_tree_deferred` (`~42.2 ms/rnd`), whereas `W in 9..=16` (`k in 8..=15`) crosses `Q4_ROW_MAX_TOKENS = 8` into unfused `q4_matmul_tensor_m32` + `gdn_step_tree_deferred_w16` (`~65.7 ms/rnd`, **`1.56×`–`1.62×` round cost**). Unconditionally raising `k` to `9..15` on ordinary prose drops throughput by `-30%` (`80.3 -> 54–56 tok/s`) `[MEASURED]`.
          - Joining variable-length (`3..=64`-token) suffix-lookup continuations (`LOOKUP_ACCEPTANCE_PRIOR` `[length][depth][agreement]`, counting pure-lookup child rate before sibling caps) into `ScoredDraftTree` and stepping past `k = 7` **only** when `E[1 + sum est] / cost_wide(k) > (E_fast / cost_fast) * 1.05` keeps ordinary rounds strictly at `W <= 8` while accelerating verbatim prompt/code quote rounds to **`129.95 tok/s` (`4.11×` over `31.63 tok/s` baseline)** with `100.0%` greedy parity `[MEASURED]`.
        - **48-visit looped Sparse-MoE `1×` proposal-width scaling (`E = 128`, `top-8`)**:
          - Unlike dense models (`W = 2..8` reads identical weight bytes), unaccepted tail proposals in a `48`-visit `top-8 / 128` Sparse-MoE activate disjoint experts across all `48` visits (`W = 8` verify takes `32.1 ms` vs `14.8 ms` at `W = 1` — **`2.17×` verify cost**!) `[MEASURED]`.
          - Truncating single-lane chains on GPU via cumulative path survival probability `prod_{j=0..=i} p_j >= 0.45` with `max_proposals = 6` (extending to `7` only when an `>= 8`-token suffix-lookup match agrees with the gated prefix) cuts per-round target verify time from `32.09 ms -> 20.92 ms` (`-34.8%`) and lifts `1×` decode by **`+19.2%`** (`128`-tok) and **`+34.4%–+48.3%`** (`256`-tok) `[MEASURED]`.

## When Needed (Trigger)
- Tuning or scheduling speculative decoding (`crates/engine/src/speculative.rs`, `crates/engine/src/resident.rs`) across different Apple Silicon machines or concurrency levels (`conc = 1..8`).
- Choosing runtime regime cutoffs (`skinny` → `tensor_m32` → `tensor_m64` → `w4a8`) for mixed-precision models (`q4-dynamic`, `q5-dynamic`, `q6-dynamic`, `q8-dynamic`, `bf16`).

## Data Orchestration & Three-Layer Self-Sensing Design
1. **Layer 1 — Static capability detection (`0 ms`)**:
   - Read `GpuFamily`, `Metal` version, `supports_tensor_matmul`, `gpu_name`, unified memory budget. Gate legal ISA/kernel paths only.
2. **Layer 2 — Lightweight one-time Roofline probe (`~10–20 ms`, persisted per hardware fingerprint)**:
   - Extend Genie's existing bandwidth probe (`crates/metal/src/bench/probe.rs`) and hardware-keyed disk cache (`crates/metal/src/cache/schema.rs`, `NamespaceIdentity: metallib_digest + os_build + gpu_name + gpu_registry_id + gpu_family`) to measure and cache once per device/OS build:
     - Effective read-only DRAM bandwidth `BW_eff`
     - Effective matrix compute `TFLOPS_fp16` (and `TFLOPS_int8` when `supports_tensor_matmul`)
     - Optional 4-point small-batch latency curve (`M = 1, 8, 16, 32`) capturing real dispatch + kernel transition slope
   - Subsequent engine launches read the cached hardware profile in `0 ms`.
3. **Layer 3 — Model + Runtime adaptive budget**:
   - Compute hardware-and-model ridge `M_ridge = (TFLOPS_eff / BW_eff) * (W_bytes / 2)` and verify budget `M_budget = c * M_ridge`.
   - Under concurrency `L` with online acceptance rate `α`:
     - Select per-lane draft width `W(L) <= floor(M_budget / L)`.
     - Weight the cost of state rollback by model architecture:
       - **Pure Attention**: tree verify needs only a tree causal mask (near-zero extra state cost) → wide trees pay off on high-`M_ridge` chips.
       - **Stateful Linear-Attention / Recurrent Hybrids** (e.g. 48 recurrent layers): each tree branch forks/rolls back a large FP32 recurrent state matrix → prefer chained block verify + multi-lane batching over overly wide trees.

## Gotchas & Refutations
- **Hardcoded `spec_tree_max_nodes = 7` ignores hardware**: In `crates/engine/src/speculative.rs`, fixing the drafted node budget at `7` (`W = 8`) across all chips leaves Apple10 under-utilized at `conc = 1` and cannot adapt per-lane width at `conc = 2..8`.
- **Avoid `W > 8` (`9..16` rows/lane) on 48-layer stateful linear-attention hybrids at `conc = 4..8`**: Allowing per-lane tree width `W > 8` switches recurrent verification from `gdn_step_tree_deferred` (`8 KiB` TG SRAM) to `gdn_step_tree_deferred_w16` (`16 KiB` TG SRAM) across 48 layers and pulls confident chains off zero-SRAM `gdn_step_deferred`; keeping `W <= 8` while redistributing `M_target - L` slots across lanes beats `W <= 16` by `+16%` (`222.4` vs `191.8 tok/s` at `8×`) `[MEASURED]`.
- **Order `ScoredDraftTree` heap expansion by calibrated path `estimate` when joining external lookup chains**: When joining suffix-lookup continuation chains (`LOOKUP_ACCEPTANCE_PRIOR`) alongside neural drafter candidates (`slope = 0.95`), ordering `CalibratedHeapEntry` by calibrated path `estimate` (counting a non-drawn lookup child's prior rate against `left` before sibling remainder caps) preserves sibling probability conservation (`sum(children) <= parent_est`) and lets high-confidence lookup chains extend cleanly past the drafter's `7` slots up to `W = 16`, whereas raw `cum_logp` ignores sibling remainder caps and starves multi-step lookup continuations `[MEASURED]`.
- **`encode_f32_to_f16` (`F32_TO_F16_KERNEL`) is `TENSOR_METALLIB`-only**: Calling it inside a cross-family probe fails with `MissingKernel` on Apple8 (`M1–M4`) and also zero-pads up to `q4_tensor_padded_rows(rows)` (`64` rows). Always use universal `encode_mma_f32_to_f16` (`MMA_F32_TO_F16_KERNEL`) for skinny F16 conversion and size `x_half` to `q4_tensor_padded_rows(32)` when invoking `encode_q4_matmul_tensor`. `[MEASURED]`
- **Amortize command-buffer submission overhead in micro-probes**: Running only `4` dispatches per sample (`~100 us` GPU time) gets swamped by `~200–1000 us` CPU submit/wait latency, artificially flattening `t32 / t8`. Batching `16` dispatches per sample cleanly isolates the true hardware roofline slope while still completing in `< 25 ms` once per fingerprint. `[MEASURED]`
- **Prefix-cache replay MUST use batched block prefill, never `M = 1` `step()`**: Replaying an unmatched recurrent-state gap via token-by-token `model.step()` runs at `~31 tok/s` instead of `~850 tok/s` (`27×` slower — turning an `80%` shared-prefix 4K turn into `469 s` vs `15.5 s` on M5 Max!). Always replay gaps in `PREFILL_COLD_BLOCK_ROWS` blocks and subdivide long single turns (`> 1024` tokens past the last turn boundary) with grid-aligned recurrent stride checkpoints. `[MEASURED]`
- **Refuted — Naive chunk-splitting `stride = 512 / 8` recurrent checkpoints on 64-layer linear-attention hybrids (`~78 MiB/snapshot`)**: Halving the fallback checkpoint stride via prefill chunk splitting (`1024` -> `512`) regresses cold `0%` multi-turn prefill by `-3.3%` (`1×`) and `-11.0%` (`8×`) and inflates Peak RSS by `+1.97 GiB` on M5 Max due to extra weight reads and copy overhead; use in-loop zero-split checkpoint capture (`1024`-row prefill chunks preserved) paired with block-32 `INT8` dormant state quantization (`state_codec_and_prefix_checkpoints.md`) to support denser checkpoints without splitting chunks. `[MEASURED]`
- **Pre-size prefill capture hidden buffers once to `PREFILL_COLD_BLOCK_ROWS`**: Growing `CapturePlan` hidden buffers incrementally across progressively longer prompts triggers repeated Metal buffer reallocations and GPU first-write page-fault stalls; pre-sizing on the first multi-row chunk eliminates `+11%–15.5%` speculative pre-TTFT overhead with zero steady-state RSS growth. `[MEASURED]`
- **Sparse MoE `2×` speculative verify row cap (`<= 8` total rows) + `roofline-v2` multi-lane ceiling (`spec_max_lanes`)**: On 128-expert `top-8` looped MoE models (`48` visits), capping `2×` multi-lane verification at `<= 8` total rows keeps both Apple8 and Apple10+ inside register-tiled `_m8` Indirect MoE GEMV (`+21.4%` at `2×`), **and** wiring `Device::probe_spec_roofline()` + `spec_max_lanes_with_default` into the resident scheduler is mandatory so `apple8` (`27 TFLOPS` HMMA wall, `spec_max_lanes = 2`) runs speculative verify at `1×/2×` and falls back to continuous batched 1-token decode at `>= 4×` (avoiding the `93.7 -> 80.1 tok/s` `4×` speculative cliff on `76c` `apple8`), while `apple10` (`spec_max_lanes = 8`) sustains full `1×–8×` speculative verify (`122.9 / 136.1 / 214.0 / 313.1 tok/s` on `40c` `apple10`, `100.0%` greedy parity). `[MEASURED]`
- **Thermal steady-state vs cold probe**: On laptop form factors (MacBook Pro M5 Max), sustained TensorOps load drops clocks by ~8–10% after 30–40 s, reducing `TFLOPS_eff` slightly more than `BW_eff`; leave ~10–15% headroom in `c` when translating `M_ridge` into `M_budget`. `[MEASURED]`

## Verification & Provenance
- Grounded in Apple M5 Max (`40c`, `apple10`/`metal4`) measured `M = 8 / 16 / 32` verify timings (`34.8 / 36.8 / 44.3 ms`) and Apple M2 Ultra (`76c`, `apple8`/`metal4`) Roofline measurements on `64L H=5120 I=17408 Q4G64`.
