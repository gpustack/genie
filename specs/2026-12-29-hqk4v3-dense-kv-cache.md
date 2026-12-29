# Spec: Full-Head Folded-Hadamard HqK4V3 Compressed Dense KV Cache

Status: Built
Type: Feature

## Summary

Add `KvFormat::HqK4V3` (`--kv-format hqk4v3`), a calibration-free, stateless online 2D vector-quantized paged KV cache format across `crates/metal`, `crates/engine`, `crates/models/qwen3_5`, `crates/genie`, and `tools/verify`. `HqK4V3` applies a deterministic per-`(attn_layer, kv_head)` full-head signed Walsh-Hadamard transform folded with per-pair `2x2` Haar rotations (`Full-H_d + 2x2 Haar`, warp-register butterfly with `0 B` threadgroup SRAM and `0` barriers), followed by 2D Gaussian Lloyd-Max vector quantization (`4`-bit Keys with `256` centroids in `1,024 B` constant memory + `3`-bit Values with `64` centroids in `256 B` constant memory), uniform `128x128 tau=4` `uchar4` (`64 KiB` each, `100.000%` exact coverage) candidate shortlist LUTs, and 1-pass norm-correcting `Fp16` scaling `s_nc = ||y|| / ||c_hat||` for both Keys and Values. It compresses paged full-attention KV residency by `4.41x` (`head_dim = 128`, `116 B/token/head`) to `4.49x` (`head_dim = 256`, `228 B/token/head`) relative to `KvFormat::Bf16` (`2.28x` smaller than `KvFormat::Int8`) with zero weight modification, zero calibration datasets, full Apple7–Apple10+ Metal 3.1 dense execution, Apple10+ Metal 4 `mpp::tensor_ops::matmul2d` dense decode/prefill/tree-verify acceleration, and 100% prefix-independent zero-copy `PrefixCache` and `ColdTier` compatibility.

## Motivation

### Goals

- Compress paged full-attention KV residency by `4.41x` (`head_dim = 128`, `116 B/token/head`, `29,696 B/layer/page` at `page_size = 32, kv_heads = 8`) to `4.49x` (`head_dim = 256`, `228 B/token/head`, `29,184 B/layer/page` at `page_size = 32, kv_heads = 4`) relative to `KvFormat::Bf16` (`2.28x` smaller than `KvFormat::Int8`), expanding long-context UMA working sets and shrinking `ColdTier` SSD prefix snapshots by `2.28x`–`4.49x`.
- Deliver empirically validated attention fidelity across partial-RoPE (`hd=256, rotary_dim=64`), pure-RoPE (`hd=128`), and NoPE (`hd=128`) checkpoints using four Gate P0 real-weights findings:
  1. Full-head `Full-H_d + 2x2 Haar` warp-register rotation (`0 B` SRAM) instead of block-32 `Fwht32`, eliminating the `+29%` mean / `+63%` p95 pure-RoPE KL degradation caused by inter-32-block energy dispersion (`up to 4.12x` RMS ratio).
  2. True HayateQuant Eq. 8 norm-correcting `Fp16` scaling `s_nc = ||y|| / ||c_hat||` for both Keys and Values, fixing the `-20%` to `-35%` KL degradation of RMS scale `||y|| / sqrt(D)` on Keys and cutting Value output relative L2 error by `-6.5%` relative to 2-pass least-squares scaling at half the write compute.
  3. Uniform `128x128 tau=4` `uchar4` (`64 KiB` each) shortlist LUTs for both `K4` and `V3`, achieving `100.000%` exact nearest-codeword coverage (`0.0000%` excess MSE) at half the L2 footprint of `256x256 tau=2` (`128 KiB`).
  4. Stateless per-token encoding without streaming 64-token mean subtraction (which degrades QK-Normed checkpoints with low key DC bias by `+23.6%` KL and breaks prefix sharing), preserving 100% zero-copy `Arc<PhysicalPage>` radix sharing and `ColdTier` restore determinism.
- Provide universal Metal 3.1+ `HqK4V3` paged write and dense attention kernels (`crates/metal/kernels/nn_hq_kv.{metal,family}`) for Apple7–Apple10+ GPUs (including Apple8 M2 Ultra) alongside isolated Apple10+ Metal 4 `matmul2d` TensorOps dense decode/prefill/tree-verify kernels (`crates/metal/kernels/nn_hq_kv_tensor.{metal,family,tensor}`), with zero mutation to existing `Bf16` or `Int8` kernel loops and dispatch cutoffs.
- Verify numerical parity, `0x7E00` NaN-tail immunity, PSO threadgroup SRAM (`<= 10.6 KiB` for Apple10 `_r1` decode, `<= 32 KiB` for `_m32` prefill/tree), and negative controls under `MTL_DEBUG_LAYER=1` and `make verify`, and back-propagate all verified and refuted hardware/codec findings into [`.agents/skills/genie-metal-kernels-overview/`](../.agents/skills/genie-metal-kernels-overview/SKILL.md).

### Non-Goals

- Block-sparse KV eviction or `DC-Box` / `Super-Box` indexing (empirically refuted and deferred in Gate P1; see `## Alternatives`).
- Offline model weight folding (`W_V` or `W_O` mutation), fine-tuning, or dataset-driven codebook calibration.
- Mutating existing `Bf16` or `Int8` paged attention kernels, planar QSA kernels, or Apple7–Apple9 dispatch cutoffs when `HqK4V3` is not selected.
- Changing the default `--kv-format` away from `bf16` or modifying on-disk `ColdTier` `.pay` / `.rec` framing (namespace identity stamping isolates `hqk4v3` cleanly within the existing format).

## Proposal

Introduce `KvFormat::HqK4V3` across `crates/metal`, `crates/models/qwen3_5`, `crates/engine`, `crates/genie`, and `tools/verify`:

1. **Codec & Rotation (`crates/metal/src/hq_kv.rs`)**:
   - Deterministic per-`(attn_layer, kv_head)` SplitMix64 Rademacher signs `sigma in {-1, +1}^d` and per-pair `SO(2)` `2x2` Haar rotations `(cos theta_m, sin theta_m)` (`m in 0..d/2`), defining `R_{l,h}(x) = bdiag(Q_m) (H_d (sigma * x))` and `R_{l,h}^T(y) = sigma * (H_d (bdiag(Q_m^T) y))`.
   - On Metal GPUs, each 32-lane SIMD group transforms one full head strictly in registers (`4` elements/lane for `head_dim = 128`: 2 local + 5 `simd_shuffle_xor` butterflies; `8` elements/lane for `head_dim = 256`: 3 local + 5 `simd_shuffle_xor` butterflies; `0 B` TG SRAM, `0` barriers).
   - Quantize rotated post-RoPE Keys `k_tilde = R_{l,h}(k)` at `4` bits/coord (`K4`: `256` 2D Lloyd-Max centroids in `1,024 B` `half2` constant memory, `128x128 tau=4` `uchar4` `64 KiB` shortlist LUT, 1-pass `Fp16` norm-correcting scale `s_k = ||k_tilde||_2 / ||c_hat_k||_2`, packed `1 B` per coordinate pair -> `64 B` at `hd=128`, `128 B` at `hd=256`).
   - Quantize rotated Values `v_tilde = R_{l,h}(v)` at `3` bits/coord (`V3`: `64` 2D Lloyd-Max centroids in `256 B` `half2` constant memory, `128x128 tau=4` `uchar4` `64 KiB` shortlist LUT, 1-pass `Fp16` norm-correcting scale `s_v = ||v_tilde||_2 / ||c_hat_v||_2`), packed in SIMD-coalesced split-plane `4+2` layout (`8 B` low nibbles + `4 B` high 2-bit crumbs = `12 B` per 32-dim chunk -> `48 B` at `hd=128`, `96 B` at `hd=256`, `16 B`-aligned per row).
   - Rotate queries once (`q_tilde = R_{l,h}(q)`), accumulate attention outputs directly in rotated Value space (`o_tilde = P V_tilde`), and apply inverse rotation (`o = R_{l,h}^T(o_tilde)`) once per `(token, q_head)` strictly before elementwise output gating (`out *= sigmoid(gate)`) and `o_proj` (fused into `hq_inv_rot_mul_sigmoid_f32` when gating is present).

2. **Workspace `KvFormat` Geometry & Namespace Isolation (`crates/metal/src/kv_pool.rs`, `crates/engine`, `crates/genie`)**:
   - Replace scalar `KvFormat::element_bytes()` with role-aware `k_row_bytes(head_dim)`, `v_row_bytes(head_dim)`, `k_scale_bytes()`, `v_scale_bytes()`, and `bytes_per_token_per_head(head_dim)` so sub-byte asymmetric K/V formats are first-class across `KvPoolLayout`, `planner.rs`, `PrefixCache`, and `speculative.rs`.
   - Maintain 64-byte-aligned SOA segments (`k_data`, `k_scales`, `v_data`, `v_scales`) inside each `PhysicalPage` slot, keeping existing `Fp32`, `Bf16`, and `Int8` offsets bit-for-bit identical.
   - Stamp `hqk4v3:<rotation_kind>:<seed_version>:<codebook_digest>` into `PrefixCache` and `ColdTier` namespace identities so any future codec table change invalidates cached pages safely.

3. **Two-Tier Metal Kernel Delivery (`nn_hq_kv.{metal,family}` + `nn_hq_kv_tensor.{metal,family,tensor}`)**:
   - Universal Metal 3.1+ (`genie.metallib`): `rope_k_paged_hqk4v3`, `mrope_k_paged_hqk4v3`, `cache_write_v_paged_hqk4v3`, `cache_write_v_paged_strided_hqk4v3`, `hq_rot_q_f32`, `hq_inv_rot_out_f32`, `hq_inv_rot_mul_sigmoid_f32`, `attention_paged_hqk4v3`, `attention_split_online_paged_hqk4v3`, and `attention_paged_tree_hqk4v3`.
   - Apple10+ Metal 4 (`genie-tensor.metallib`, gated by symmetric `Device`/`Encoder::supports_hq_kv_tensor()`): `attn_decode_tensor_paged_split_hqk4v3_hd{128,256}_r1` (`<= 10.6 KiB` TG SRAM, 3+ TGs/core), `attn_prefill_tensor_paged_split_hqk4v3_hd{128,256}_m32`, and `attn_prefill_tensor_paged_split_tree_hqk4v3_hd{128,256}_m32`.

### User Stories

#### Story 1
As a user running `64K`–`256K` multi-turn coding or reasoning sessions on a `36 GiB`–`64 GiB` Apple Silicon Mac, I want `--kv-format hqk4v3` to compress full-attention KV pages by `4.41x`–`4.49x` vs `Bf16` (`2.28x` vs `Int8`) with zero calibration and negligible attention degradation, so long sessions fit in UMA without swapping or prefix eviction.

#### Story 2
As a developer maintaining Genie's `PrefixCache` and `ColdTier`, I want `HqK4V3` pages to be stateless per token and aligned 1:1 with `PhysicalPage` (`slot_id`, `page_size = 32`), so radix prefix hits share KV pages zero-copy and `ColdTier` SSD snapshots shrink `2.28x`–`4.49x` with deterministic namespace versioning.

#### Story 3
As a maintainer running Genie across Apple8 (M2 Ultra) and Apple10 (M5 Max) GPUs, I want `HqK4V3` dense paged write and attention available on all Metal 3.1+ GPUs while Apple10 Metal 4 `matmul2d` shaders stay strictly isolated in `genie-tensor.metallib`, with zero regressions to existing `Bf16` and `Int8` paths.

### Core Features & Acceptance Criteria

1. **Host `HqK4V3` Codec & CPU Reference Proofs (`crates/metal/src/hq_kv.rs`, `test_hq_kv_poc.rs`)**:
   - `Full-H_d + 2x2 Haar` satisfies `||R^T R x - x||_inf <= 1e-5` for `head_dim in {128, 256}`.
   - Uniform `128x128 tau=4` `uchar4` shortlist LUTs achieve `100.000%` exact nearest-codeword coverage on `N(0, I_2)` for both `K4` (`256` centroids) and `V3` (`64` centroids).
   - Split-plane `4+2` `V3` packing round-trips all 64 codeword indices (`0..64`) bit-exactly across `head_dim in {128, 256}`.
   - Single-vector round-trip distortion on `N(0, I_d)` satisfies `cos_sim(k, k_hat) >= 0.995` (`K4` + `s_nc`) and `cos_sim(v, v_hat) >= 0.984` (`V3` + `s_nc`), and attention output RMSE against FP64 reference stays `<= 1.5e-2` across `head_dim in {128, 256}`.

2. **Workspace-Wide `KvFormat::HqK4V3` & `KvPoolLayout` (`crates/metal`, `crates/engine`, `crates/models`, `crates/genie`)**:
   - `KvFormat` parses `"hqk4v3"`, computes exact 64-byte-aligned SOA offsets (`29,184 B/layer/page` at `32 x 4 x 256`; `29,696 B/layer/page` at `32 x 8 x 128`), and leaves existing `Fp32`/`Bf16`/`Int8` layouts unchanged.
   - `PrefixCache` and `ColdTier` stamp the `HqK4V3` codec identity digest (`rotation_kind + seed_version + codebook_digest`) into cache namespaces.
   - Non-target model residents return explicit typed unsupported-format `Result` errors when configured with `KvFormat::HqK4V3`, with zero workspace compilation or test regressions.

3. **Metal 3.1+ (`nn_hq_kv.metal`) & Apple10+ Metal 4 (`nn_hq_kv_tensor.metal`) Kernels**:
   - GPU paged write and Metal 3.1 dense read match the CPU reference codec within FP16/FP32 rounding tolerance across aligned, partial-page, and Split-KV shapes for `head_dim in {128, 256}` under `MTL_DEBUG_LAYER=1`.
   - Apple10 Metal 4 `_r1` decode (`static_threadgroup_memory_length <= 10,854 B`, `>= 3` TGs/core, `maxTotalThreadsPerThreadgroup >= 256`) and `_m32` causal/tree prefill (`<= 32,768 B`) match Metal 3.1 dense `HqK4V3` within `1e-3` max abs diff, including `0x7E00` NaN-poisoned tail slots and multi-branch `anc_masks` trees.
   - All constant-buffer bindings mirror 1:1 `#[repr(C)]` Rust structs sized via `std::mem::size_of::<T>()` with compile-time layout assertions and zero `KernelFamily::Other` attribution.

4. **Resident Integration, `tools/verify`, Quality & Living-KB Back-Propagation**:
   - `qwen3_5` (and any cleanly wired real checkpoint resident) supports `--kv-format hqk4v3` across prefill, decode, batched decode, speculative/MTP tree verify, `PrefixCache` zero-copy sharing, and `ColdTier` SSD restore, applying `hq_inv_rot_out_f32` / `hq_inv_rot_mul_sigmoid_f32` strictly before `sigmoid(gate)` and `o_proj`.
   - `tools/verify` suite `hq_kv` passes `make verify -- --kernel hq_kv` and `make verify negative-control hq_kv` (confirming rejection on perturbed centroids, flipped signs, and mismatched seeds).
   - Verified measurements and refuted hypotheses (`Fwht32`, `K=rms`, `V=2p_ls`, `head_mean_64` on QK-Normed models, `DC-Box` / `Super-Box 0%` pruning) are back-propagated into `.agents/skills/genie-metal-kernels-overview/`.

### Notes / Constraints / Caveats

- **Naming Grammar (`AGENTS.md`)**: Use single-capital acronyms in Rust (`KvFormat::HqK4V3`, `HqCodebookTables`, `HqKvError`) and `<op>[_<subop>]_[<dtype>_][<schedule>][_m<tile>|_r<rows>]` in Metal (`_r1` for single-row decode, `_m32` for 32-row matrix tiles; never `_m1`–`_m15` for row counts). Keep `crates/metal` model-agnostic.
- **Compiler-Derived Layouts**: Every Metal constant struct mirrors a `#[repr(C)]` Rust struct sized via `std::mem::size_of::<T>()` and verified under `MTL_DEBUG_LAYER=1`.
- **Short-Context Crossover**: At short contexts (`<= 8K` tokens), `HqK4V3` LUT dequantization ALU overhead may be slower than `Bf16` bandwidth reads; `--kv-format` remains explicit opt-in (`bf16` default) and measured crossover latency is documented.

### Boundaries

- **Always:** Gate Apple10+ Metal 4 `matmul2d` kernels via `.tensor` and `.family` (`apple10`, `metal4`) into `genie-tensor.metallib`; expose symmetric `Device::supports_hq_kv_tensor()` and `Encoder::supports_hq_kv_tensor()` predicates; apply inverse Value rotation strictly before `sigmoid(gate)` and `o_proj`; validate under `MTL_DEBUG_LAYER=1`, `make lint`, `make verify`, and `make verify negative-control hq_kv`.
- **Ask first:** Changing default `--kv-format` away from `bf16`, modifying on-disk `ColdTier` `.pay` / `.rec` framing, expanding scope to sparse KV eviction, or adding any external crate dependency.
- **Never:** Mutate existing `Bf16`/`Int8` inner loops or dispatch cutoffs in place; fold Value rotations offline into `o_proj` weights on gated-attention architectures; or commit local paths, hostnames, IPs, or timestamps into repository prose.

### Risks and Mitigations

- **Precision degradation on non-QK-Normed or high-DC-bias checkpoints (e.g., Qwen2.5 / R1-Distill-Qwen)** -> Keep `--kv-format hqk4v3` opt-in (default `bf16`), expose decode-mode teacher-forced PPL and 8-depth passkey gates, and document QK-Norm vs high-DC behavior explicitly.
- **Wide `KvFormat` enum match-arm churn across workspace crates** -> Execute `T2` as a dedicated expand prefactor replacing `element_bytes()` with role-aware `k_row_bytes`/`v_row_bytes`/`k_scale_bytes`/`v_scale_bytes` and handling non-target models with explicit `Result` errors before landing GPU kernels.
- **Apple8 (Metal 3.1) blind spot when developing on Apple10 (Metal 4)** -> Implement and test the universal Metal 3.1 `nn_hq_kv.metal` reader independently against CPU reference on M5 Max (via direct kernel invocation bypassing TensorOps routing) AND record an explicit M2 Ultra (Apple8) verification checklist before merge.

## Design Details

### Commands

```sh
# Build Metal 3.1 (`genie.metallib`) and Apple10 Metal 4 (`genie-tensor.metallib`)
make build metallib

# Format, lint, metallib freshness, and KEP spec verification
make lint
python3 hack/lib/verify-specs.py

# T1 CPU codec proofs & T2-T4 Metal tests under Metal API Validation
cargo test -p metal --test test_hq_kv_poc
MTL_DEBUG_LAYER=1 cargo test -p metal --test test_paged_kv --test test_hq_kv_gpu

# Shipped kernel verification and negative controls
make verify -- --kernel hq_kv
make verify negative-control hq_kv

# Qwen3.5 & Engine integration tests
MTL_DEBUG_LAYER=1 cargo test -p qwen3_5 --test decode_step --test block_prefill --test batch_decode
MTL_DEBUG_LAYER=1 cargo test -p engine --test qwen3_5_zero_copy_radix --test qwen3_5_cold_tier_prefix --test qwen3_5_multi_lane_speculative
```

### Project Structure

- `crates/metal/src/hq_kv.rs` & [`crates/metal/src/kv_pool.rs`](../crates/metal/src/kv_pool.rs) — `KvFormat::HqK4V3`, role-aware byte sizing, SOA `KvPoolLayout` offsets, canonical `K4`/`V3` `f16` codebooks, uniform `128x128 tau=4` shortlist builders, SplitMix64 `Full-H_d + SO(2) 2x2 Haar` parameter generators, `HqCodebookTables` GPU uploader, and host reference codec.
- `crates/metal/kernels/nn_hq_kv.{metal,family}` — Universal Metal 3.1+ register-only `Full-H_{128,256} + 2x2 Haar` butterflies (`0 B` SRAM), fused RoPE/MRoPE `HqK4V3` paged write (`K4` + `V3` split-plane `4+2`, 1-pass `s_nc`), query forward rotation, fused output inverse rotation + `sigmoid(gate)`, and Metal 3.1 dense paged causal/split/tree readers.
- `crates/metal/kernels/nn_hq_kv_tensor.{metal,family,tensor}` & `crates/metal/src/nn/hq_kv_tensor.rs` — Apple10+ Metal 4 `mpp::tensor_ops::matmul2d` dense paged `HqK4V3` `_r1` decode (`<= 10.6 KiB` TG SRAM) and `_m32` causal/tree prefill kernels.
- [`crates/metal/src/metallib.rs`](../crates/metal/src/metallib.rs), [`crates/metal/src/nn.rs`](../crates/metal/src/nn.rs), & [`crates/metal/src/attribution.rs`](../crates/metal/src/attribution.rs) — Kernel manifests, symmetric `supports_hq_kv_tensor()` predicates, and `KernelFamily::Attention` attribution.
- [`crates/models/qwen3_5/src/model/block_attention.rs`](../crates/models/qwen3_5/src/model/block_attention.rs), [`crates/models/qwen3_5/src/model.rs`](../crates/models/qwen3_5/src/model.rs), [`crates/engine/src/qwen3_5_resident.rs`](../crates/engine/src/qwen3_5_resident.rs), [`crates/engine/src/prefix_cache.rs`](../crates/engine/src/prefix_cache.rs), & [`crates/genie/src/planner.rs`](../crates/genie/src/planner.rs) — CLI/planner wiring, `HqCodebookTables` lifecycle, namespace digest stamping, and pre-gate inverse rotation.
- `tools/verify/src/kernels/hq_kv_suites.rs` & [`tools/verify/src/kernels.rs`](../tools/verify/src/kernels.rs) — Correctness, `0x7E00` NaN tail, PSO occupancy/SRAM, and negative-control verification suites.
- [`.agents/skills/genie-metal-kernels-overview/SKILL.md`](../.agents/skills/genie-metal-kernels-overview/SKILL.md) — Living hardware/kernel KB card documenting `HqK4V3` and Gate P0/P1 findings and refutations.

### Code Style

Follow `AGENTS.md` naming conventions, 1:1 `#[repr(C)]` constant structs sized via `std::mem::size_of::<T>()`, and register-only `Full-H_d` butterflies:

```metal
// Full-head H_128 in one 32-lane SIMD group: 4 elements/lane, 0 B TG SRAM, 0 barriers.
static inline void hq_fwht128_lane(thread float v[4], ushort lane) {
    // Stage 0-1: local 4-point Hadamard across the 4 register elements
    float a0 = v[0] + v[1], a1 = v[0] - v[1];
    float a2 = v[2] + v[3], a3 = v[2] - v[3];
    v[0] = a0 + a2; v[1] = a1 + a3; v[2] = a0 - a2; v[3] = a1 - a3;
    // Stage 2-6: 5 warp-register simd_shuffle_xor stages across 32 lanes
    #pragma unroll
    for (ushort stride = 1u; stride < 32u; stride <<= 1u) {
        const float sgn = (lane & stride) ? -1.0f : 1.0f;
        #pragma unroll
        for (uint j = 0u; j < 4u; ++j) {
            const float partner = simd_shuffle_xor(v[j], stride);
            v[j] = fma(v[j], sgn, partner);
        }
    }
    const float inv_sqrt_128 = 0.08838834764831845f;
    #pragma unroll
    for (uint j = 0u; j < 4u; ++j) {
        v[j] *= inv_sqrt_128;
    }
}
```

### Implementation Plan

- [x] **T1 · Host `HqK4V3` codec (`Full-H_d + 2x2 Haar`, 1-pass `s_nc`, `128x128 tau=4` LUTs) & CPU proofs**
      Blocked by: None
      Owns: `crates/metal/src/hq_kv.rs`, `crates/metal/src/lib.rs`, `crates/metal/tests/test_hq_kv_poc.rs`
      Gate: review
      Acceptance: Implement canonical `K4`/`V3` `f16` codebooks, deterministic `128x128 tau=4` `uchar4` shortlist builders, SplitMix64 `Full-H_{128,256} + SO(2) 2x2 Haar` rotation, 1-pass `s_nc` for K and V, split-plane `4+2` V3 bit packing, namespace digest, and `HqCodebookTables` GPU uploader. Pass all CPU orthogonality, `100%` shortlist coverage, distortion, FP64 attention parity, and negative-control tests.
      Verify: `cargo test -p metal --test test_hq_kv_poc`

- [x] **T2 · Workspace-wide `KvFormat::HqK4V3` expand prefactor and role-aware `KvPoolLayout`**
      Blocked by: T1
      Owns: `crates/metal/src/kv_pool.rs`, `crates/metal/src/nn.rs`, `crates/models/**`, `crates/engine/**`, `crates/genie/src/{main.rs,planner.rs}`
      Gate: review
      Acceptance: Add `KvFormat::HqK4V3` (`"hqk4v3"`), replace `element_bytes()` with role-aware `k_row_bytes`/`v_row_bytes`/`k_scale_bytes`/`v_scale_bytes`, implement 64-byte-aligned SOA offsets (`29,184 B` at `32x4x256`; `29,696 B` at `32x8x128`), stamp codec digest into `PrefixCache`/`ColdTier` namespaces, update `planner.rs`, and return explicit unsupported-format errors on non-target residents with zero workspace test regressions.
      Verify: `cargo test -p metal --lib kv_pool:: && make test cpu`

- [x] **T3 · Universal Metal 3.1+ `nn_hq_kv.{metal,family}` write, rotation, and dense paged attention kernels**
      Blocked by: T2
      Owns: `crates/metal/kernels/nn_hq_kv.{metal,family}`, `crates/metal/src/metallib.rs`, `crates/metal/src/attribution.rs`, `crates/metal/src/hq_kv.rs`, `crates/metal/src/kv_pool.rs`, `crates/metal/tests/test_hq_kv_gpu.rs`
      Gate: review
      Acceptance: Implement `Full-H_{128,256} + 2x2 Haar` register butterflies, fused RoPE/MRoPE `HqK4V3` paged write, query forward rotation, output inverse rotation (standalone and fused with `sigmoid(gate)`), and Metal 3.1 dense paged causal/split/tree attention readers. Verify GPU vs CPU reference parity, partial-page and Split-KV parity, and `0x7E00` NaN-tail immunity under `MTL_DEBUG_LAYER=1`.
      Verify: `make build metallib && MTL_DEBUG_LAYER=1 cargo test -p metal --test test_hq_kv_gpu`

- [x] **T4 · Apple10+ Metal 4 `matmul2d` `nn_hq_kv_tensor.{metal,family,tensor}` dense paged kernels**
      Blocked by: T3
      Owns: `crates/metal/kernels/nn_hq_kv_tensor.{metal,family,tensor}`, `crates/metal/src/nn/hq_kv_tensor.rs`, `crates/metal/src/nn.rs`, `crates/metal/src/metallib.rs`, `crates/metal/src/attribution.rs`, `crates/metal/tests/test_hq_kv_gpu.rs`
      Gate: review
      Acceptance: Implement Apple10+ Metal 4 `attn_decode_tensor_paged_split_hqk4v3_hd{128,256}_r1` (`<= 10.6 KiB` TG SRAM, `>= 3` TGs/core) and `attn_prefill_tensor_paged_split{,_tree}_hqk4v3_hd{128,256}_m32` (`<= 32 KiB` TG SRAM), gated by symmetric `Device`/`Encoder::supports_hq_kv_tensor()`. Verify parity against Metal 3.1 dense `HqK4V3` across causal and multi-branch `anc_masks` trees under `MTL_DEBUG_LAYER=1`.
      Verify: `make build metallib && MTL_DEBUG_LAYER=1 cargo test -p metal --test test_hq_kv_gpu`

- [x] **T5 · Integrate `KvFormat::HqK4V3` into `qwen3_5`, `muse_glimmer`, `engine`, and `genie` CLI**
      Blocked by: T4
      Owns: `crates/models/qwen3_5/**`, `crates/models/muse_glimmer/**`, `crates/engine/**`, `crates/genie/**`
      Gate: review
      Acceptance: Wire `--kv-format hqk4v3` through CLI/planner, `qwen3_5_resident`, `muse_glimmer_resident`, and full-attention paths (prefill, decode, batched decode, speculative tree verify, `PrefixCache` zero-copy sharing, `ColdTier` SSD restore), applying pre-gate inverse rotation strictly before `sigmoid(gate)` and `o_proj`. Verify `qwen3_5`, `muse_glimmer`, and `engine` integration tests under `MTL_DEBUG_LAYER=1`.
      Verify: `MTL_DEBUG_LAYER=1 cargo test -p qwen3_5 --test hqk4v3_integration && cargo test -p qwen3_5 --test decode_step --test block_prefill && cargo test -p engine --test qwen3_5_zero_copy_radix --test qwen3_5_cold_tier_prefix`

- [x] **T6 · `tools/verify` `hq_kv` suites, negative controls, real-checkpoint eval, and living-KB back-propagation**
      Blocked by: T5
      Owns: `tools/verify/**`, `.agents/skills/genie-metal-kernels-overview/**`, `specs/2026-12-29-hqk4v3-dense-kv-cache.md`
      Gate: review
      Acceptance: Add `tools/verify/src/kernels/hq_kv_suites.rs` covering GPU parity, `0x7E00` NaN tail, PSO SRAM/occupancy bounds, and negative controls (`make verify negative-control hq_kv`). Run real-checkpoint evaluation and benchmarks on Apple M5 Max, back-propagate all verified and refuted findings into `.agents/skills/genie-metal-kernels-overview/`, and pass `make lint && make verify && python3 hack/lib/verify-specs.py`.
      Verify: `make lint && make verify -- --kernel hq_kv && make verify negative-control hq_kv && python3 hack/lib/verify-specs.py`

### Test Plan

[x] I/we understand the owners of the involved components may require updates to existing tests to make this code solid enough prior to committing the changes necessary to implement this enhancement.

#### Prerequisite testing updates
- Add FP64 reference `Full-H_d + 2x2 Haar` + 2D Lloyd-Max (`K4`/`V3`) codec helpers and `0x7E00` NaN-poisoned tail helpers in `crates/metal/tests/test_hq_kv_poc.rs`, `crates/metal/tests/test_hq_kv_gpu.rs`, and `tools/verify/src/kernels/hq_kv_suites.rs`.

#### Unit tests
- `crates/metal`: `hq_kv.rs` (`Full-H_{128,256} + 2x2 Haar` orthogonality, `128x128 tau=4` `100%` shortlist coverage, split-plane `4+2` packing, 1-pass `s_nc` distortion, namespace digest determinism), `kv_pool.rs` (`KvFormat::HqK4V3` SOA offsets & alignment), `metallib.rs` (Apple10+ Metal 4 gating & Apple7–Apple9 safety), and `attribution.rs` (zero-`Other` classification).
- `crates/engine` & `crates/genie`: `KvFormat::HqK4V3` CLI parsing, `PrefixCache` namespace isolation across `bf16`/`int8`/`hqk4v3`, and `planner.rs` byte accounting.

#### Integration tests
- `crates/metal/tests/test_hq_kv_gpu.rs`: Metal 3.1 and Apple10 Metal 4 `HqK4V3` paged write/read round-trip (`head_dim` 128 & 256, partial pages, Split-KV, causal & multi-branch `anc_masks` tree verify, `0x7E00` NaN-poisoned tails, PSO SRAM & occupancy bounds) under `MTL_DEBUG_LAYER=1`.
- `crates/models/qwen3_5` & `crates/engine`: `decode_step`, `block_prefill`, `batch_decode`, `qwen3_5_zero_copy_radix`, `qwen3_5_cold_tier_prefix`, and `qwen3_5_multi_lane_speculative` with `KvFormat::HqK4V3`.

#### e2e tests
- `make lint && make verify -- --kernel hq_kv && make verify negative-control hq_kv && python3 hack/lib/verify-specs.py`: Apple M5 Max (`46` shipped `hq_kv` verify cases including GQA-packed `_m64`/`_m32` prefill & tree, `max_abs = 3.98e-5`, negative control rejected) and Apple M2 Ultra (`13` universal Metal 3.1 `hq_kv` verify cases, `max_abs = 2.38e-7`, Apple10-only cases skipped cleanly, negative control rejected; `qwen3_5 hqk4v3_integration` 2/2 passed with prefill logit cosine `0.999533`).
- `[MEASURED]` Apple M5 Max microbenchmarks (end-to-end including `hq_rot_q` + attention + combine + `hq_inv_rot_out`):
  - Decode (`bench_hq_kv_vs_bf16_int8`, `_r1`): `hd=256, qH=16, kvH=2` reaches `1.30x–1.63x` vs `BF16` (`1.32x–1.50x` vs `INT8`) at `16K–64K`; `hd=128, qH=32, kvH=2` reaches `1.30x–2.59x` vs `BF16` (`1.45x–2.35x` vs `INT8`) at `16K–64K`.
  - GQA-packed tree verify (`bench_hq_kv_tree_and_prefill_vs_bf16`, `W = 16`): `hd=128, qH=32, kvH=2 (GQA=16)` beats Apple10 direct-DMA `BF16` by `1.95x` at `16K` (`445.5` vs `868.5 us`), `1.13x` at `64K` (`775.6` vs `878.1 us`), and `1.15x` at `80K` (`896.6` vs `1,030.7 us`); `hd=256, qH=24, kvH=4 (GQA=6)` achieves `1.00x` at `16K` (`495.6` vs `496.9 us`) and `0.96x` at `64K`.
- `[MEASURED]` Apple M2 Ultra microbenchmark (`apple8 / metal3.1`, `tensor=false`, universal Metal 3.1 Split-KV): `hd=256, qH=16, kvH=2` measures `0.88x–1.08x` vs `BF16` (`0.99x–1.16x` vs `INT8`) across `4K–64K`; `hd=128, qH=32, kvH=2` crosses over at `16K` (`1.01x` vs `BF16`) and reaches `1.20x` vs `BF16` (`1.14x` vs `INT8`) at `64K`, with full `4.41x–4.49x` KV compression.
- `[MEASURED]` Live 30B checkpoint (`13` global full-attention layers `hd=128, qH=32, kvH=2`, Apple M5 Max):
  - Long-context `eval-ppl` progression across mixed Rust/Metal source + docs corpus (`4K / 16K / 32K`): `4K` `BF16 = 5.0293` vs `HqK4V3 = 5.0499` (`+0.41%`); `16K` `BF16 = 3.4984` vs `HqK4V3 = 3.5127` (`+0.41%`); `32K` `BF16 = 2.8398` vs `HqK4V3 = 2.8499` (`+0.36%`, `+0.00357` NLL) — zero perplexity drift across an `8x` context expansion.
  - `16K` 4-depth needle-in-a-haystack (`10% / 35% / 65% / 90%`, `~16.7K` tokens) + coding/JSON sanity (`T = 0.0`, DFlash2 active): `4/4` (`100%`) exact 7-digit recall across all depths and valid JSON tool-call output (`u4 = 1.0`, zero repetition collapse).
  - `AgentX` long-horizon coding replay (`semianalysis_cc_traces_weka_062126`, `128K` context, `c = 2`, `180 s` probe, DFlash2 active, `T = 0.6, top_p = 0.95, top_k = 20, seed = 42`): `10/10` profiled turns (`68.8K–85.5K` prompt tokens) completed with `0` errors, `97.6%` PrefixCache hit rate, exact `3,764` total output tokens (`output_tok/s = 17.92` vs `17.92`). With GQA-packed `_m64` prefill/tree verify, overlapped multi-lane Split-KV, and unique-page / bounded-CPU-snapshot prefix cache accounting: `HqK4V3` achieves ITL p50/p90 `13.25 / 15.43 ms` (`75.48 tok/s` per user, beating same-run `BF16`'s `13.58 / 15.49 ms` and `73.67 tok/s`), TTFT p50/p90 `3,213 / 6,435 ms` (vs `BF16` `2,992 / 5,765 ms`), and runtime `peak_phys_footprint = 27.21 GiB` (down `-4.09 GiB` from `31.30 GiB`, below `BF16`'s `27.37 GiB`; load peak `25.48` vs `26.49 GiB`; planned `peak_uma = 24.48` vs `28.25 GiB`).

## Alternatives

- **`DC-Box` / `Super-Box` block-sparse GQA indexing (Deferred / Removed from this spec based on Gate P1 real-weights measurements)**: Evaluated on real FP32 post-RoPE/NoPE `Q/K/V` tensors across `8K` (`hd=256, rotary_dim=64`), `4K` (`hd=128` NoPE), and `2K` (`hd=128` pure-RoPE) multi-domain prompts (prose + dense Rust/Metal source code + 8 planted 7-digit passkeys):
  - `Super-Box` (`256`-token) exact pruning rate measured **`0.0%`** across all three checkpoints in both rotated and unrotated spaces (rotated mean UB slack `+25.35` to `+34.59` logit units; unrotated `+19.39` to `+24.47`).
  - Naive zero-drop `DC-Box` in rotated space degraded dense source-code attention severely (`code KL = 4.25` to `7.28`, captured mass `70.8%` to `83.7%` at `12.7%`–`25.3%` token budgets).
  - Without `Super-Box` pruning, scanning `64 B/tok/h` of `DC-Box` bounds (`+28%` UMA footprint, cutting compression from `4.49x` to `3.46x`) yields only `+2%` (`32K`) to `+8%` (`128K`) theoretical decode Roofline speedup on a `15 GB` dense hybrid model on Apple M5 Max (`538 GB/s`) before scorer/top-K dispatch overhead.
  - Any future sparse-KV spec targeting Pure-GQA `32L`/`64L` long-context models should build boxes in **unrotated space**, aggregate GQA groups via **per-head union or peak-normalized max**, and pair sparse selection with a **1-slot Zero-Drop Value Moment Residual** (which cut sparse dense-code KL `7x`–`9x` in Gate P1 simulation).
- **Block-32 `Fwht32` without `2x2` Haar**: Rejected after Gate P0 showed `+29%` higher mean KL and `+63%` higher p95 KL on pure-RoPE `hd=128` (where per-32-block RMS varies up to `4.12x`), whereas `Full-H_d + 2x2 Haar` runs strictly in warp registers (`0 B` SRAM) and matches dense `O(d)` Haar across all tested geometries.
- **RMS Key scale (`||y|| / sqrt(D)`) and 2-pass Least-Squares Value scale**: Rejected after Gate P0 measured `-20%` to `-35%` KL reduction from true HayateQuant Eq. 8 `s_nc = ||y|| / ||c_hat||` on Keys, and `-6.5%` lower attention output relative L2 error from 1-pass `s_nc` vs 2-pass `LS` on Values (eliminating systematic radial shrinkage bias while halving Value write compute).
- **TurboQuant 1D scalar Lloyd-Max (`TQ-MSE`) and `HqK4V2` (2-bit Values)**: Rejected after Gate P0 showed 2D VQ beats 1D `TQ-MSE` by `-17%` to `-18%` KL at identical byte budgets, and `V3` (`64` centroids) cuts output relative L2 error by `2.3x` vs `V2` (`16` centroids) for only `+16` to `+32 B/token/head`.
- **Per-head streaming 64-token key mean centering**: Rejected as an unconditional Phase 1 transform because modern QK-Normed models exhibit low key DC bias (`||mu_K|| / RMS(K-mu_K) = 0.354`), where subtracting a 64-token prefix mean worsens KL by `+23.6%` and breaks zero-copy `PrefixCache` sharing across divergent prefixes.

## Open Questions

- None. Gate P0 and Gate P1 real-weights measurements settled all Phase 1 codec, layout, hardware-tier, and scope decisions.
