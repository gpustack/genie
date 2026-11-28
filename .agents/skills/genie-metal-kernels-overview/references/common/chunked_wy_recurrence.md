# Chunked Parallel WY Recurrence for Linear Attention / GDN Prefill

> Target family: `common` (`apple7`–`apple10+`) · Metal: `metal3 | metal4`
> Status: `✅ Verified`

## Purpose
Replace `O(T)` sequential `gdn_step` recurrence during multi-row Gated DeltaNet (GDN) prefill with an algebraically exact **2-stage FP32 WY-chunked parallel block solve + register-resident inter-chunk scan** (`C = 32`, universal `simdgroup_matrix<float, 8, 8>`).

## Hardware Fact & Roofline
- **True per-kernel Amdahl attribution on Apple M5 Max (`48` recurrent GDN layers, `H_k = 16, H_v = 48, D = 128`)**:
  - Earlier coarse subtraction (`total - matmul ≈ 302 ms` at `932` tok / `1,456 ms` at `3,588` tok) bundled quadratic paged full attention (`attention_prefill_mma_paged_bf16`, `~402 ms` at `3,588` tok), `rmsnorm`, `conv1d_silu_prefill`, and dynamic quantizers together with `gdn_step`. `[MEASURED]`
  - Exact per-kernel timing (`GENIE_TRACE_ATTRIBUTION=kernel` and `test_wy_gdn`) shows sequential 16-named-float `gdn_step` consumes **`47.8 ms`** across 48 layers at `T = 932` (`50.3 ms` per `1,024`-token block, `~177.5 ms` at `T = 3,588`). `[MEASURED]`
  - 2-stage named-register **`WY-C32`** (`gdn_wy_prep_c32` + `gdn_wy_scan_c32`) reduces 48-layer recurrence to **`35.9–37.8 ms`** at `T = 884..932` (`prep = 15.2 ms`, `scan = 20.7 ms`) and **`38.9 ms`** at `T = 1,024` (**`1.29×` faster** than sequential `gdn_step`; `gdn_wy_scan_c32` sustains **`11.35 TFLOPS` FP32 = 81% of M5 Max's ~14 TFLOPS FP32 pipe**). `[MEASURED]`
- **Chunk size sweep (`C = 32` vs `C = 64`, 48 layers, Apple M5 Max)**:
  - `T = 512`: `seq = 26.08 ms` | **`WY-C32 = 21.80 ms` (`1.20×`)** | `WY-C64 = 30.80 ms` (`0.85×`) `[MEASURED]`
  - `T = 932`: `seq = 47.76 ms` | **`WY-C32 = 37.77 ms` (`1.26×`)** | `WY-C64 = 55.18 ms` (`0.87×`) `[MEASURED]`
  - `T = 1,024`: `seq = 50.33 ms` | **`WY-C32 = 38.90 ms` (`1.29×`; `prep = 17.50 ms`, `scan = 22.41 ms`)** | `WY-C64 = 58.55 ms` (`0.86×`; `prep = 28.72 ms`, `scan = 30.26 ms`) `[MEASURED]`
  - **Why `C = 32` beats `C = 64` by `1.51×`**: `C = 32` doubles `prep` threadgroup occupancy (`16 × 32 = 512` TGs vs `256` TGs across 40 cores), halves `(I + A)^{-1}` forward-substitution serial depth (`32` vs `64` steps), halves intra-chunk quadratic FLOPs, and cuts threadgroup SRAM from `26.5 KiB` to **`13.75 KiB`** (`2` TGs/core). `[MEASURED]`
- **End-to-end M5 Max `64L (48 GDN + 16 Full Attn) Q4G64` cold prefill**:
  - `bf16`: `prefill_512` (`932` tok) `851.5 → 858.7 tok/s` (`1,086 ms`), `prefill_2048` (`3,588` tok) **`805.8 → 856.2 tok/s` (`4,466 → 4,191 ms`, `-275 ms` / `+6.3%`)**. `[MEASURED]`
  - `int8` (`W4A8` + `WY-C32`): `prefill_512` (`932` tok) **`1,055.0 → 1,098.4 tok/s` (`883 → 849 ms`, `+4.1%`, up to `1,102.1 tok/s`)**, `prefill_2048` (`3,588` tok) **`949.2 → 992.0 tok/s` (`3,782 → 3,626 ms`, `-156 ms` / `+4.5%`, up to `1,040.9 tok/s`)**. `[MEASURED]`

## When Needed (Trigger)
- Linear-attention / gated-delta recurrence layers during non-exact multi-row prefill (`rows >= 32`, `state_width in {16, 32, ..., 128}`, `value_dim % 8 == 0`).
- Keep sequential `gdn_step` / `gdn_step_deferred` / `gdn_step_tree_deferred` for `M = 1` decode, small speculative verify blocks, and `Apple8ExactBlock`.
- Note on short-prompt occupancy: on 40-core Apple10, `T = 32..128` launches only `16 × (T / 32) = 16..64` `prep` threadgroups (`9.8–11.6 ms` vs `3.9–7.1 ms` sequential `gdn_step`), with net speedup beginning around `T >= 256` (`1.20×–1.29×`). `[MEASURED]`

## Data Orchestration & 2-Stage Fused Algorithm
Instead of materializing per-chunk `[num_chunks, H_v, D, D]` state history in DRAM, Genie fuses inter-chunk scan and intra-chunk readout into a **2-stage** pipeline (`crates/metal/kernels/nn_gdn.metal`):

1. **Stage 1 — `gdn_wy_prep_c32` (Grid `(key_heads, num_chunks)`, `128` threads, `13.75 KiB` TG SRAM)**:
   - Exploits GQA sharing (`key_heads = 16` vs `value_heads = 48`) to stage `Q[32, D]` and `K[32, D]` once per key head and compute `K @ K^T` (`[32, 32]`) and `Q @ K^T` (`[32, 32]`) **once per key head** (`3×` less work than per-value-head `prep`).
   - For each GQA value head `vh`:
     - Converts multiplicative gate `alpha = g[t, vh] in [0, 1]` to clamped log-decay `g_log = (alpha > 0.0f) ? log(alpha) : -104.0f` and prefix-sums `g_cum[i]` in FP32.
     - Forms strictly lower-triangular `A[i, j] = beta[i] * exp(g_cum[i] - g_cum[j]) * dot(k[i], k[j])` (`j < i`) and solves `(I + A) T = I` via exact FP32 forward substitution.
     - Emits `W = T @ diag(beta * exp(g_cum)) @ K`, `K_decay = diag(exp(g_end - g_cum)) @ K`, `Q_scaled = diag(exp(g_cum)) @ Q`, causal `M = CausalMask((Q @ K^T) * exp(g_cum[i] - g_cum[j]))`, scalar chunk decay `d_chunk = exp(g_end)`, and `U = T @ diag(beta) @ V`.
2. **Stage 2 — `gdn_wy_scan_c32` (Grid `(value_heads, ceil(D_v / 32))`, `128` threads = `4` independent simdgroups, `0 B` TG SRAM, zero barriers)**:
   - Each simdgroup owns `8` value rows of `S[D_v, D_k]` in **16 explicitly named `simdgroup_matrix<float, 8, 8>` register tiles** (`st0..st15` for `D_k = 128`).
   - Across `c = 0..num_chunks`, streams `W, K_decay, Q_scaled, U, M` from device memory with 4-way pipelined `simdgroup_load`s:
     - `U_new = U - S_prev @ W^T`
     - `O = S_prev @ Q_scaled^T + U_new @ M^T` (stored directly to `out`)
     - `S_next = d_chunk * S_prev + U_new @ K_decay`
   - Writes final `S_next` back to `state` once after the loop (`0 B` intermediate `wy_s` traffic).

## Gotchas & Refutations
- **Metal 4 `-O2` `simdgroup_matrix` array `alloca` stack-spill trap**: Declaring C++ arrays of `simdgroup_matrix<float, 8, 8>` (e.g. `st[16]`, `u_acc[4]`, `o_acc[4]`) fails to promote to registers even with `#pragma unroll`, spilling to thread stack memory and throttling `gdn_wy_scan` to **`1.98 TFLOPS` (`77.8 ms`)**. Expanding them as explicitly named variables (`st0..st15`, `u0..u3`, `o0..o3`) via X-macros eliminates `alloca` and vaults throughput **`3.65×` to `11.35 TFLOPS` (`21.3 ms`)**! `[MEASURED]`
- **Refutation (3-stage pipeline materializing `wy_s` in DRAM)**: Writing and re-reading `wy_s[num_chunks, 48, 128, 128]` costs `9.2 GiB` (`~17.2 ms` pure DRAM floor per `1,024` tokens across 48 layers). Keeping `S` register-resident in a fused 2-stage scan eliminates `wy_s` completely. `[MEASURED]`
- **Multiplicative `g == 0` hard state reset (`NaN` trap)**: Genie's `gdn_gates` outputs multiplicative `alpha = exp(-exp(a_log) * softplus(a + dt_bias))` in `[0, 1]`, which underflows to exact `0.0f` on strong reset gates. Taking `log(0.0f) = -inf` produces `g_cum[i] - g_cum[j] = -inf - (-inf) = NaN`! Clamping `g_log = (alpha > 0.0f) ? log(alpha) : -104.0f` (`exp(-104.0f) == 0.0f` in IEEE-754 binary32) preserves exact hard state resets without `NaN`. `[MEASURED]`
- **Exponent stability in `exp(g_cum[i] - g_cum[j])`**: Always subtract log-decays (`<= 0`, `exp <= 1`) rather than dividing `exp(g_cum[i]) / exp(g_cum[j])`.
- **Separate `kk_buf` workspace slice for small `D < C`**: Do not alias `kk_buf` (`[key_heads, C, C]`) onto `wy_w` (`[value_heads, C, D]`) — when `D = 16` and `C = 64`, `C * C = 4,096 > (H_v / H_k) * C * D = 2,048`, corrupting adjacent chunks. Allocate a dedicated `kk_off` slice. `[MEASURED]`
- **Unaligned chunk tails (`rows % C != 0`)**: Zero-pad inactive tail rows (`beta = 0, g_log = 0, k = 0, q = 0, v = 0`) so `(I + A)` stays unit-diagonal on tail rows and `d_chunk = exp(g_cum[valid_len - 1])` matches exact unpadded `gdn_step`.

## Verification & Provenance
- `cargo test --release -p metal --test test_wy_gdn` (`3/3` pass, `max_abs <= 1e-4`), `cargo test -p qwen3_5 --test block_prefill` (`6/6` pass), `genie-verify kernels --kernel gdn_wy_chunk` (`7` cases pass, `max_abs = 4.12e-7`, negative control exits `1`), and M5 Max `64L (48 GDN) Q4G64` `1,098.4 / 992.0 tok/s` W4A8 prefill + `858.7 / 856.2 tok/s` BF16 prefill (`100.0%` FP32/BF16 greedy token parity).
- Reference algorithm: FlashLinearAttention (Yang et al., 2024) chunked WY delta rule.
