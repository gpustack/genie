# Memory-Bandwidth-Bound Q4 Decode (`M = 1`): Factored Pair, Fusion & Barrier Elimination

> Target family: `common` (`apple8`, `apple10`, `metal4`) · Metal: `metal3 | metal4`
> Status: `✅ Verified`

## Purpose
Saturate UMA DRAM bandwidth (~95–98% of physical read-only peak) during single-token (`M = 1`) decode by factoring affine bias terms, coalescing 4-lane vector reductions/stores, and fusing sibling projections sharing the same input to eliminate GPU barriers and intermediate DRAM traffic.

## Hardware Fact & Roofline
- At `M = 1`, a ~15 GB `64L H=5120 I=17408 Q4G64` workload has arithmetic intensity `2 / 0.5 = 4 FLOP/Byte` (`<< M_ridge`). Performance is 100% bounded by DRAM read bandwidth + dispatch/barrier latency across 64 layers (~300+ dispatches/token if unfused).
- **Factored affine identity**:
  $$\sum_{k \in g} x_k (s_w q_k + b_w) = s_w \sum_{k \in g} x_k q_k + b_w \sum_{k \in g} x_k$$
  Factoring `s_w` and `b_w` outside the inner 64-element dot product eliminates per-nibble FMA and keeps only 1 `fma` per 64-group.
- **Measured throughput**:
  - Apple M5 Max (`538 GB/s` RO): **`32.06 tok/s`** (`~97.8%` effective DRAM ceiling). `[MEASURED]`
  - Apple M2 Ultra (`800 GB/s` peak): **`34.07 tok/s`** (`+7.3%` over prior un-fused baseline). `[MEASURED]`

## When Needed (Trigger)
- `M = 1` decode projections (`Q4G64`) with `K` in standard hidden/MLP widths (`5120`, `6144`, `17408`).
- Multiple projections sharing the exact same normalized input vector `x` (Q/K/V, GDN `in_proj_qkv/z/a/b`, MLP `gate+up`), or a projection immediately followed by residual `+ x` (`o_proj`, `out_proj`, `down_proj`).

## Data Orchestration & Minimal MSL Pattern
```metal
// 1. Pair-of-rows per simdgroup (4 outputs per threadgroup with float4 simd_sum):
//    Reduce 4 output lanes in one float4 simd_sum(acc) + 1 coalesced 16B store.
float4 sums = simd_sum(acc4);
if (lane == 0u) {
    *reinterpret_cast<device float4*>(out + row_base) = sums; // or += residual_x
}

// 2. Sibling projection fusion (e.g. q4_decode_pair_fused3_5120 / gdn4_5120):
//    Select (packed, scales, biases, out, out_offset) ONCE from grid.x/y range,
//    then execute ONE shared q4_decode_pair_impl() body -> eliminates 2-3 barriers/layer
//    and avoids duplicating shader code in the binary.

// 3. Two-dispatch fused M=1 MLP:
//    Dispatch 1: gate_proj + up_proj + SiLU(gate)*up -> compact intermediate
//    Dispatch 2: down_proj + residual add -> avoids 128 barriers + intermediate writes.
```

## Gotchas & Refutations
- **1-ULP difference vs unfactored `q4_matmul_row`**: Factored `s * dot(x, q) + b * sum(x)` differs by up to 1 ULP from unfactored `sum(x * (s * q + b))` due to FMA rounding order. Tests pinning bit-exact `q4_matmul_row_group` must call `encode_q4_matmul_row_group` directly, not the `tokens = 1` factored route. `[MEASURED]`
- **By-value `uint3 dims` in inline helpers**: Passing `constant uint3& dims` into a helper called from multiple fused entries fails Metal address-space binding when constructing adjusted `dims` on the stack; pass `uint3 dims` by value. `[MEASURED]`
- **Single-body fused entries**: Always select pointers first and call one shared `impl(...)` rather than pasting `impl` 2–3× inside branches; prevents instruction-cache bloat and register spikes.

## Verification & Provenance
- `genie-verify kernels` (`q4_decode_pair`, `nn_mlp_fused` — `13/13 PASS` on both M5 Max & M2 Ultra) + negative control.
- `64L H=5120 I=17408 Q4G64` `M = 1` decode: M5 Max `32.06 tok/s`, M2 Ultra `34.07 tok/s`, `100.0%` greedy parity.

## Shape-Generic Factored `q4_decode_g64_*` (`in_features % 64 == 0`)
- **Kernels**: `q4_decode_g64_f32`, `q4_decode_g64_add_f32`, `q4_decode_g64_fused3_f32`, and `q4_decode_g64_gate_up_swiglu_f32` (`crates/metal/kernels/nn_linear_row.metal`, `encode_q4_decode_g64_*` in `crates/metal/src/nn.rs`).
- **Mechanism**: Removes hardcoded `K = 5120 / 6144` assumptions by stepping `1024 -> 512 -> 64`-element `uint4`/`uint2`/`uint` coalesced loops per simdgroup, factoring `s * dot(x, q) + b * sum(x)` across 4 rows per simdgroup (`2` rows for `gate_up_swiglu` so 1 simdgroup evaluates `gate0/up0/gate1/up1` while reading `x` once).
- **Measured on Apple M5 Max (`28L D=2048 I_dense=8192`, `M = 1` decode)**: Layer-0 dense `gate+up+SwiGLU` `[8192, 2048]` completes in **`0.040 ms`** (`1` dispatch vs `3` unfused dispatches), and `cargo test -p metal --lib q4_decode_g64_kernels_match_cpu_reference_and_reject_invalid_dims` passes across `K ∈ {64, 576, 1088, 2048}` and non-4-multiple `out_features` plus invalid-dim rejection. `[MEASURED]`
