# Kernel Generality, Two-Tier Ownership & Blast-Radius Isolation

> One file per kernel mechanism, scheduling recipe, or GPU-family hardware trait.
> **Strictly model-agnostic**: describe workloads by tensor geometry `(M, N, K)`,
> sparsity `(E, top_k)`, precision `(W_bits, A_dtype)`, and layer structure — never by model brand.
> Target family: `common` · Metal: `metal3` / `metal4`
> Status: `✅ Verified`

## Purpose

Prevent optimizations added for a newly onboarded model or benchmark alignment from silently regressing existing models by enforcing a strict boundary between shared generic operator primitives (`crates/metal`) and model-specific glue kernels (`crates/models/<model>/`).

## Two-Tier Kernel Ownership Architecture

Every Metal kernel in Genie belongs to exactly one of two tiers:

| Tier | Home | Allowed Scope | Blast Radius | Promotion / Mutation Rule |
| --- | --- | --- | --- | --- |
| **Tier 1: Generic Operator Primitives** | `crates/metal/kernels/` + `crates/metal/src/nn/` | Shape-parameterized, mechanism-based hardware primitives (`gemm`, `gemv`, `moe_grouped`, `flash_attn`, `sdpa`, `rmsnorm`, `rope`, `kv_cache`, `gdn`, `short_conv`, `dflash`, `fwht32`) | **Workspace-wide** (shared by all model families) | **Additive-first**: add new `(WeightFormat, RowRegime, HardwareTier, shape)` dispatch paths instead of mutating tuned paths; must pass full `make verify` + cross-shape regression check and update this KB |
| **Tier 2: Model-Specific Kernels & Glue** | `crates/models/<model>/` | Kernels tied to one model family's unique tensor layout, vision patching/CLS/LayerScale glue, hardcoded channel splits, custom loop/depth controllers, or checkpoint-specific adapters | **Single model crate** (zero impact on other models) | Owned, compiled/dispatched, and unit-tested inside `crates/models/<model>/`; promote to Tier 1 only when reused by >= 2 distinct architectures with a fully shape-generic contract |

## Decision Gate (Run Before Writing or Editing Any Kernel)

1. **Classify the kernel before touching code**:
   - *Does this solve a general hardware/operator bottleneck parameterized solely by `(M, N, K, head_dim, E, top_k, W_bits, A_dtype)`?* → **Tier 1 (`crates/metal`)**.
   - *Does it hardcode one model's fused channel counts, vision patch geometry, positional interpolation rule, activation quirk, or checkpoint layout?* → **Tier 2 (`crates/models/<model>/`)**.
2. **Never silently mutate a tuned Tier 1 kernel for a corner shape**:
   - Example: if a new architecture introduces a narrow projection (`N = 48`) or small tile regime where the existing large-`N` `m64` TensorOps kernel under-fills GPU cores, **do not** weaken or alter the large-`N` (`N >= 2048`) schedule.
   - Instead, add a dedicated shape-gated dispatch entry (e.g., `N <= 128` skinny/split-K variant) while keeping the existing large-`N` path bit-for-bit identical.
3. **Never add model-brand branches to `crates/metal`**:
   - Avoid model names, model-specific constants (`248320`, `200058`, `17408`), or one-off flags inside `crates/metal/kernels/` or `crates/metal/src/nn/linear_dispatch.rs`.
   - Pass every dimension and scale explicitly via uniform/param structs, or keep the fused wrapper in `crates/models/<model>/`.
4. **Preserve explicit dispatch tables without wildcards**:
   - `LINEAR_DISPATCH_TABLE`, `MOE_DISPATCH_TABLE`, and `EMBED_DISPATCH_TABLE` enumerate every `(WeightFormat, RowRegime, HardwareTier)` combination explicitly so any change is immediately auditable in diff review and exercised by `make verify`.

## Cross-Model Regression Checklist for Tier 1 Changes

Any PR or commit modifying a file under `crates/metal/kernels/` or `crates/metal/src/nn/` **must** verify:

1. **Compile cleanliness**: `make lint` (`xcrun metal -Wall`, zero warnings across all `.metal` stems, `clippy -D warnings`).
2. **Deterministic numerical + negative-control gates**: `make verify` (including `linear_matrix`, `moe_matrix`, and `--negative-control`) and `make test cpu`.
3. **Canonical shape preservation**: confirm no throughput regression on **both** the new target shape and previously tuned canonical shapes:
   - Dense linear prefill/decode (`K = 5120, N ∈ {5120, 17408}`, `M ∈ {1, 2..8, 16..64, 512, 2048}`).
   - Sparse MoE (`E = 128, top_k = 8, D = 2304, I = 1152`, `M ∈ {1, 2..8, 16..64, 512, 2048}`).
   - Attention & vision (`head_dim ∈ {64, 72, 128, 256}`).
4. **Living KB back-propagation**: update the matching card under `.agents/skills/genie-metal-kernels-overview/references/` with `[MEASURED]` before/after numbers, shape cutoffs, and any refuted variants in the same commit.

## Universal Metal Runtime & Attribution Contracts

Every kernel and host wrapper in `crates/metal` MUST uphold four runtime invariants across all chip families:

1. **16-byte buffer-offset alignment checks in `uint4` / TensorOps host wrappers**: Any host wrapper dispatching a shader that casts device pointers to `uint4*` / `float4*` or constructs Metal 4 `tensor` views MUST validate `offset.is_multiple_of(16)` (returning `GpuError::Encode` on misalignment) before encoding so unaligned safetensors shards or sub-buffer views never trigger misaligned GPU loads or silent corruption.
2. **`Encoder` RAII `Drop` `end_encoding` invariant**: `Encoder` owns an active `MTLComputeCommandEncoder` and MUST unconditionally end encoding in `Drop` whenever `finish()` was not reached (for example, on early `?` error returns during multi-dispatch encoding), preventing Metal command-buffer deallocation assertions.
3. **Mandatory `KernelFamily` registration in `crates/metal/src/attribution.rs`**: Every new shipped Metal kernel MUST be classified explicitly under its owning `KernelFamily` in `crates/metal/src/attribution.rs` AND covered by a unit test in `attribution::tests`, so `GENIE_TRACE_ATTRIBUTION` never misclassifies new kernels as `KernelFamily::Other`.
4. **No barrier-free threadgroup SRAM reuse across multi-pass simdgroup reductions (WAR race invariant)**: In multi-simdgroup two-pass reductions (such as `mean` → `variance` in LayerNorm or `max` → `sum` in softmax), never overwrite the same `threadgroup` scratch array (`sg_sum[sg] = pass2`) immediately after reading `sg_sum[0..SG-1]` without a second barrier or a separate array. On Apple Silicon (verified on Apple10), a faster simdgroup can finish pass 1 and clobber `sg_sum[sg]` while sibling simdgroups are still reading pass-1 results, producing silent non-deterministic corruption. Always allocate a distinct `threadgroup` reduction slot (`sg_sq_buf[SG]`, typically `16 B`) so pass 2 avoids the Write-After-Read race with **zero extra barriers** and zero occupancy loss.

## Gotchas & Refutations

- **In-place threshold drift**: Lowering or raising a global `M` crossover (such as `skinny` vs `mma`, or MoE `GEMV` vs `TensorOps`) based on a single model's `D/I` dimensions can silently push another model across a DRAM-BW or SRAM-occupancy cliff. Always gate crossovers by explicit hardware tier and tensor geometry (or Roofline micro-probe) and record the verified boundary in `references/common/bitwidth_aware_tiling.md` or `references/common/moe_grouped_gemm_and_tiering.md`.
- **Fused projection creep in `crates/metal`**: Hardcoding a single model's `qkv` / `gdn` / `vision` channel layout into a shared `.metal` file couples `crates/metal` to one architecture and inflates the shared metallib surface. Keep one-model fused glue in `crates/models/<model>/` until a clean, parameterized Tier 1 primitive emerges.

## Verification & Provenance

- Enforced by `AGENTS.md` (`## Metal kernel conventions`), `SKILL.md` (`## 2. Mandatory Workflow`), and the `make lint` + `make verify` workspace gates across Apple Silicon (`Apple8` M2 Ultra and `Apple10` M5 Max).
