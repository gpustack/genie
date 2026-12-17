# Heterogeneous GPU:ANE Split FFN Auto-Calibration & Lifecycle

> Target family: `common` (`apple9`, `apple10`, `apple11+`) · Metal: `metal3 | metal4`
> Status: `✅ Verified` (hardware model & refutations grounded in Apple9/Apple10/Apple11+ silicon measurements; host calibration & lifecycle unit-tested)

## Purpose
Partition dense SwiGLU prefill FFN channels between the Metal GPU and the Apple Neural Engine (ANE) using a hardware-sensed UMA bandwidth-contention Roofline model, per-row-bucket eligibility cutoffs, and fast idle `release()`/`restore()` lifecycle management without hardcoding per-chip shares.

## Hardware Fact & Roofline
1. **Parallel GPU:ANE Layer Roofline with UMA Bandwidth Contention (`u`)**:
   - Splitting `s ∈ (0, 1)` of the FFN intermediate channel units (in whole `512`-channel blocks) onto the ANE while the GPU executes the remaining `1 - s` share plus next-layer int8 weight staging overlaps both engines via a single `MTLSharedEvent`.
   - Both engines share Unified Memory Architecture (UMA) DRAM bandwidth. Concurrent ANE traffic slows the GPU stream proportionally to ANE work by a dimensionless contention factor `u ∈ [0, 1]`:
     $$T_{\text{layer}}(s) = \max\big(A(s),\; T_{\text{mixer}} + G(s) + u \cdot A(s)\big)$$
     - `G(s)` is the linear GPU FFN slice time fitted across two measured shares (`LOW_SHARE = 0.4`, `HIGH_SHARE = 0.8`).
     - `A(s)` is the ANE FFN time scaled linearly from the high share (where ANE dominates on measured Apple Silicon hosts).
     - When a chunk splits into two pipelined half-row ANE steps (`two_steps`), `A(s)` is replaced by `H(s) = 2 * T_half(s_high) / s_high * s`, overlapping the layer's attention/GDN mixer `T_mixer` with the opposite half-step.
     - `u` is recovered at `s_low` (and refit at the initial optimum) whenever `G(s) > A(s)`:
       $$u = \mathrm{clamp}\!\left(\frac{T_{\text{split}}(s) - G(s)}{A(s)},\; 0.0,\; 1.0\right)$$
2. **SKU Divergence (Why Fixed Shares Fail)** `[MEASURED]` / `[INFERRED]`:
   - **Lower GPU-core SKUs** (e.g. Apple9 M4, 20-core Apple10 M5 Pro): GPU FFN is slower relative to ANE (`G(s)` high), so the balance point sits at a high ANE share (`~20–27 / 34` units on `H = 5120, I = 17408`) `[MEASURED]`.
   - **High GPU-core SKUs** (e.g. 40-core Apple10 M5 Max with Metal 4 TensorOps): GPU FFN is fast (`~19 ms` full `2048`-row layer alone) and ANE costs `~1.7 ms/unit` vs GPU `~0.6 ms/unit`, with `u ≈ 0.06` near the balance point; optimal share drops to `~6–9 / 34` units, or disables completely when predicted net gain falls below `DEFAULT_MIN_GAIN = 0.05` (`5%`) `[MEASURED]`.
   - **Direct Apple M5 Max (`40c`, `apple10`) Empirical ANE A/B (`64L H=5120 I=17408 Q4G64`, `GENIE_ANE_FORCE=1`, pure prefill)**: `[MEASURED]`
     - Genie's `AnePrefillLane` compiles, loads, and passes layer-0 `512`-row startup verification cleanly on M5 Max (`0.0152–0.0169` relative RMS vs GPU, `91.9–133.1 MiB` device memory across `4/6/8` of `34` units).
     - `pure GPU bf16`: `prefill_512 = 866.1 tok/s (1076 ms)`, `prefill_2048 = 848.0 tok/s (4233 ms)`.
     - `GPU+ANE bf16` (`8/34` = 24%): `prefill_512 = 940.9 tok/s (991 ms, +8.6%)`, `prefill_2048 = 846.5 tok/s (4249 ms, -0.2%)`.
     - `pure GPU int8` (W4A8): `prefill_512 = 1,064.6 tok/s (876 ms)`, `prefill_2048 = 964.0–1,044.8 tok/s (3434–3724 ms)`.
     - `GPU+ANE int8` (`6/34` = 18%, W4A8 GPU slice + W8A8 ANE slice): `prefill_512 = 1,184.2 tok/s (787 ms, +11.2% burst!)`, `prefill_2048 = 787.4 tok/s (4629 ms, -18.3%; rep1 885.8 → rep2 689.0 tok/s)`.
     - `GPU+ANE int8` (`8/34` = 24%): `prefill_512 = 1,038.3 tok/s (898 ms, -2.5%)`, `prefill_2048 = 771.4 tok/s (4652 ms, -20.0%)`.
     - `GPU+ANE int8` (`4/34` = 12%): `prefill_512 = 676.2 tok/s (1382 ms, -36.5%)`, `prefill_2048 = 670.0 tok/s (5359 ms, -30.5%)`.
     - **Conclusion**: Even though a tuned `6–7/34` share can gain slightly on short single-block burst prefill (`512`–`932` tok), sustained multi-block `2048`-class prefill regresses or stays flat under simultaneous 40-core GPU + ANE UMA contention (`u = 0.15–0.26` measured live via `AnePrefillLane::install_auto`). With `Apple9+` unlocked for startup auto-calibration (`ane-ffn-calibration-v2` keyed by `activation_format` alongside device/OS/shape), 40-core Apple10 M5 Max measures `+4.8%` (`bf16`) and `+4.9%` (`int8`) net gain — both below `DEFAULT_MIN_GAIN = 5.0%` — so auto-calibration caches the pure-GPU decision (`< 1 ms` recall on repeat launches, `~2.4–4.7 s` one-time cold probe) while lower-core Apple9/Apple10 SKUs automatically enable ANE when net gain meets `>= 5%` and UMA headroom holds. `[MEASURED]`
   - **Minimax 1-unit neighbor selection**: `choose_ane_units` picks the discrete unit count minimizing `max(T(u-1), T(u), T(u+1))` so ±1 unit calibration noise stays on the gentler GPU slope rather than stepping onto the steeper ANE wall `[INFERRED]`.
3. **ANE SRAM Input Chunking (`SEGMENT_WIDTH = 2560`)**:
   - Splitting gate/up hidden inputs (`5120`) and down ANE inputs into `SEGMENT_WIDTH = 2560` matmul segments (`2 × 2560` summed in FP16) keeps per-matmul working sets inside ANE on-chip SRAM.
   - Measured **`+14%` faster** on `5120`-hidden `2048`-row FFN on Apple10 (M5 Pro) vs a single monolithic `5120`-wide matmul `[MEASURED]`.
4. **Idle Lifecycle Timings (`release()` / `restore()`)**:
   - Cold ANE MIL compilation of a 13-bucket program (`512..=2048` in steps of `128`) takes **`20–52 s`** (`LIMITS.build = 210 s`) `[MEASURED]`.
   - `Program::release(RELOAD_LIMIT)` unloads the model from ANE memory in **`3–4 ms`** while preserving the compiled artifact in the per-user ANE cache `[MEASURED]`.
   - `Program::restore(RELOAD_LIMIT)` reloads the already-compiled artifact in **`50–150 ms`** under `RELOAD_LIMIT = 10 s` without triggering recompilation, verifying that `modelAttributes` procedure tables match before returning to `Ready` `[MEASURED]`.

## When Needed (Trigger)
- Long-context prefill chunks (`rows ∈ [512, 2048]`) on dense SwiGLU FFN layers whose hidden dimension is a multiple of `SEGMENT_WIDTH` (`2560`) and intermediate dimension holds `>= 2` blocks of `512`.
- Only when calibration predicts at least `5%` net reduction over pure GPU (`T_layer(s*) <= 0.95 * T_gpu_alone`) AND the chunk's row count meets the per-bucket `ChunkSchedule` cutoff (`T_split(bucket) <= (1 + CHUNK_NOISE) * T_gpu_alone(rows)` with `CHUNK_NOISE = 0.02`).
- **When NOT to use**:
  - Single-token decode or small batches (`rows < minimum_rows` or `< 512`): ANE pads up to its smallest compiled function bucket (`512`) and loses to pure GPU.
  - Chips/shapes where pure GPU (e.g. Apple10 `W*A8` TensorOps: `W4A8_MXU`, `PlanarQ5`, `PlanarQ6`, `PlanarQ8`) beats the split within the `5%` gain margin: `AnePrefillLane::install_auto` short-circuits directly to `AneInstallOutcome::PureGpu` (before calibration cache lookup, unless an explicit `GENIE_ANE_SHARE` / `options.share` override is set) whenever `HardwareTier::from_device(device) == HardwareTier::TensorOps && activation_format.uses_w4a8_prefill()`, because `70–104 TFLOPS` Apple10 `W*A8` TensorOps outpaces ANE split FFN under shared UMA contention without incurring cold calibration latency `[MEASURED]`.
  - Strict `bf16` 100% greedy-parity default paths: W8A8 + Hadamard on ANE introduces `~2.5–3%` relative RMS error on the ANE's channel slice and must remain opt-in / int8-mode compatible rather than breaking default `bf16` exact greedy parity.

## Data Orchestration & Minimal Pattern
1. **Zero-copy shared-event handoff (`crates/models/ane/src/prefill.rs`)**:
   - GPU rotates + quantizes `normed` into channel-major `int8` `IOSurface` segments (`2560`-wide) + `fp16` token scales, then signals `MTLSharedEvent = ready`.
   - Host immediately enqueues the ANE evaluation waiting on `ready` and signaling `done`, while GPU concurrently executes its leading `1 - s` FFN channels and double-buffered `layer + 1` weight staging.
   - GPU waits on `done` and executes `ane_ffn_join` in `fp32` (multiplying `token_scale * hscale` and flagging non-finite outputs into `status`).
2. **Four-state lane lifecycle (`Unavailable` / `Ready` / `Released` / `Retired`)**:
   ```rust
   // Idle release frees ANE memory (~3-4 ms) without losing the compiled artifact;
   // restore reloads (~50-150 ms, bounded by RELOAD_LIMIT = 10 s) without recompiling.
   // Any unload/reload/runtime fault permanently transitions to Retired (GPU-only).
   match lane.state() {
       LaneState::Ready => { let _ = lane.release(); }    // Ready -> Released
       LaneState::Released => { let _ = lane.restore(); } // Released -> Ready (or Retired)
       LaneState::Unavailable | LaneState::Retired(_) => {}
   }
   ```
3. **Hardware-keyed calibration cache (`crates/models/ane/src/calibration.rs`)**:
   - Version-tagged (`ane-ffn-calibration-v2`) JSON record keyed by `(gpu_name, gpu_family, os_build, hidden, intermediate, quant_bits, activation_format)` using FNV-1a hex digest; caches both positive and negative (`ane_units: null`) decisions plus `predicted_gain` and `decision_reason`, loading in `< 1 ms` on repeat launches and rejecting stale tags or mismatched fingerprints.
   - **W4A8 probe scratch sizing gotcha**: `swiglu_bf16_to_i8_g64` and `f32_to_i8_g64` store `float2(s_x, sum_x)` (`8` bytes per 64-element group, not `2` or `4`) in the `scales` buffer (`padded_rows * (max_width / 64) * 8`). `[MEASURED]`
4. **In-place recurrent state snapshot reuse (`snapshot_delta_state`)**:
   - When an ANE lane is armed on a hybrid attention + linear-recurrence architecture, snapshotting recurrent states before each prefill chunk (for GPU-only retry rollback) must reuse existing snapshot GPU buffers in-place whenever layer count and per-layer byte lengths match, avoiding per-chunk `MTLBuffer` allocations (`0` allocations after the first chunk). `[MEASURED]`

## Gotchas & Refutations
- **Refuted on Apple9 & Apple10 — Output-Blocked Gate/Up (`GATE_UP_OUTPUT_BLOCK = 1024`)**:
  - Slicing gate and up into `1024`-channel output blocks and running scales + SiLU + product per block before `concat` is gated strictly behind `gate_up_in_blocks(apple_gpu_family) == (apple_gpu_family >= 11)`.
  - **Apple10 (M5 Pro)**: regressed **`1–7%` slower** on ANE across `512–1024`-row buckets (raising one-step `minimum_rows` from `535` to `648` and slowing `640`-row prompts by `10%`) while increasing compile time **`+30–45%`** `[MEASURED]`.
  - **Apple9 (M4)**: saved only `2.5%` runtime at the cost of **`+46%` longer compile time** on a 2-minute cold compile — net negative `[MEASURED]`.
  - **Apple11+**: saved **`7.6%`** on a `2048`-row layer at `26/34` units (`26.4 ms` vs `28.6 ms`) and `2.5%` at `10/34` units (`10–12%` faster TTFT at `>= 1024` rows) `[MEASURED]`.
  - **Refuted everywhere — Output-Blocked Down Projection**: blocking `down` into `1024`-hidden chunks gave zero speedup, and eagerly concatenating blocked matmuls regressed **`+5%`** `[MEASURED]`.
- **Precision boundary (W8A8 + Hadamard vs `bf16` parity)**:
  - Per-token/per-row symmetric `int8` quantization (`INT8_PEAK = INT8_UNIT = 127`) with orthogonal Hadamard rotation (`128`-wide input blocks, `512`-wide intermediate blocks) yields **`~2.5–2.8%` (~3%) relative RMS error** on the ANE contribution (startup self-check bound `MAXIMUM_VERIFY_ERROR = 0.10`) `[MEASURED]`.
  - **ANE `sigmoid` trap**: computing `silu(g)` through ANE's native `sigmoid` produced **`6.5%` RMS error** on layers with gate pre-activations near `0.1`; rewriting as `g/2 * (1 + tanh(g/2))` reduced error to **`1.6%` RMS** `[MEASURED]`.
  - Because `~3%` RMS error can flip near-tie argmax tokens, ANE W8A8 prefill must stay opt-in / int8-mode scoped and never silently alter default `bf16` 100% greedy parity.
- **Never recompile during `restore()`**:
  - Calling `loadModel:` with a purge-and-recompile fallback inside `restore()` can stall an interactive request for `20–52 s` under thermal load. `Program::restore` must load only an existing compiled artifact (`compiledModelExistsFor:` + `loadModel:` without purge/recompile), verify `describe()` matches the original procedures (unloading on mismatch), and retire the lane to GPU-only fallback on any failure.
- **No `release()` while commands are in flight**:
  - Unloading while an `MTLSharedEvent` handoff has pending evaluations can deadlock or abort queued GPU waits; `AnePrefillLane::release` refuses to unload while pending jobs or outstanding handoff evaluations exist.

## Verification & Provenance
- Pure host unit test & lint gates (`crates/models/ane`):
  - `cargo fmt -p ane -- --check`
  - `cargo clippy -p ane --lib --tests -- -D warnings`
  - `cargo clippy -p ane --lib --tests --features ane-prefill -- -D warnings`
  - `cargo test -p ane --lib`
  - `cargo test -p ane --lib --features ane-prefill`
- Silicon measurements referenced from Apple M4 (`apple9`), Apple M5 Pro (`20c`, `apple10`), Apple M5 Max (`40c`, `apple10`), and Apple11+ (`hidden = 5120`, `intermediate = 17408`, `34` units of `512`).
