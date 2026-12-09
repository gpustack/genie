# genie-verify

Focused release-artifact verification runner for Genie's shipped Apple Silicon
Metal kernel libraries (`genie.metallib`, `genie-tensor.metallib`, and
`genie-mlp-fused.metallib`).

## Scope & Overview

`tools/verify` exists to catch numerical, layout, indexing, and shader-compiler
regressions in **the exact compiled `.metallib` archives embedded into the
release binary**, separate from unit tests and model benchmarks:

1. **Real GPU + Shipped `.metallib` Execution**: Opens `metal::nn::Device::open`
   against the local Apple Silicon GPU and records the GPU name plus both
   embedded SHA-256 digests (`metallib_digest` for `KERNEL_METALLIB` and
   `tensor_metallib_digest` for `TENSOR_METALLIB`) in every JSON report.
2. **Independent CPU References**: Every suite checks canonical and unaligned
   tail shapes against an independent CPU FP64/FP32 reference with explicit
   `tolerance_abs` / `tolerance_rel` bounds.
3. **Hardware-Aware Skipping**: Suites that require Apple10+ Metal 4
   `mpp::tensor_ops` or Apple8-exclusive schedules report `status: "skipped"` on
   ineligible hardware without false failures.
4. **Negative Controls (`--negative-control`)**: Injects a controlled
   perturbation into the verification path and requires a non-zero exit (`1`),
   proving the gate rejects real regressions rather than vacuously passing.

## Usage

```sh
# Run all shipped Metal kernel verification suites on the local GPU
make verify

# List registered kernel suites (JSON array)
make verify list

# Run specific suite(s)
make verify --kernel mxu_w4a8_w4a16,int8_split_tree_attn_gdn,draft_select_tree

# Verify negative-control rejection (must detect injected perturbation)
make verify negative-control
cargo run --release -p genie-verify -- kernels --kernel draft_select_tree --negative-control
```

Every run writes one JSON report to stdout and exits `0` on pass, `1` on
verification failure, and `2` on CLI usage error.

## Registered Kernel Suites

- **Quantized Linear & Matmul**: `q4_decode_pair`, `apple8_mlp`,
  `q4_decode_r2_r3`, `q4_matmul_skinny`, `q4_matmul_mma_half`, `q5_affine`,
  `q6_q8_affine`, `linear_matrix`, `mxu_w4a8_w4a16`, `q6_r8_and_attn_res`,
  `affine_g64_small_m_matrix`
- **Activations, Norms & Drafter Primitives**: `bf16_activations`, `rmsnorm`,
  `dflash`, `draft_select_tree`
- **Attention & Recurrence**: `attention_prefill_mma_paged`, `gdn_deferred`,
  `gdn_wy_chunk`, `int8_split_tree_attn_gdn`, `relpos_split_t16`,
  `mla_absorbed`, `dsa_indexer`
- **MoE & Hyper-Connections**: `moe_matrix`, `ihc_engram`,
  `gated_hc_block_sparse`, `q6_q8_small_m_and_gdn_f32`, `moe_e512_clamped`
