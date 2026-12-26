//! High-throughput prefill kernel wrappers:
//! - Apple10 Metal 4 `q5_matmul_tensor{,_m64}` (closing the Q5G64 TensorOps gap).
//! - Apple10 Metal 4 Grouped MoE GEMM (`moe_gather_x_half_f32` + `moe_gemm_w13_situ_*_tensor_m{64,32,16}`
//!   + `moe_gemm_w2_*_tensor_m{64,32,16}` across `Q4G64`, `Q5G64`, `Q6G64`, `Q8G64`, and `BF16`).
//! - Tiled FlashAttention-2 with relative-position bias (`HD = 128`, `rel_dim <= 32`):
//!   - Universal Apple7-Apple10+ `simdgroup_half8x8` (`attn_relpos_mma_hd128`).
//!   - Apple10 Metal 4 `matmul2d` (`attn_relpos_tensor_hd128`).

use super::loop_ops::{
    validate_relpos_paged_attention, BatchedLaneMaxPages, BatchedLaneMeta, MoeActivationKind,
    MoeCombineParams, MoeExecParams, MoeExpertWeights, MoeGroupedWorkspace, MoePlanParams,
    MoeTensorExecParams, RelPosAttentionLaunch, RelPosAttnBatchedParams, RelPosAttnLaneSlice,
    RelPosAttnParams, RelPosAttnSplitScratch, RelPosPagedAttentionLaunch,
    RelPosPagedAttnBatchedParams, RelPosPagedAttnParams, RelPosPagedLaneSlice, ATTN_FLAG_BF16_KV,
    ATTN_FLAG_CLIP_KEYS, ATTN_FLAG_GATE, ATTN_FLAG_LOG_SCALE, ATTN_FLAG_NORM_V, ATTN_FLAG_Q_CLIP,
    ATTN_FLAG_Q_SCALE, ATTN_FLAG_REL_CLIP, ATTN_FLAG_REL_POS, ATTN_FLAG_REL_SCALE, ATTN_FLAG_SINKS,
    ATTN_RELPOS_BF16_KV_REDUCE_KERNEL, MAX_BATCHED_STATE_LANES, MAX_MOE_EXPERTS,
    MAX_MOE_EXPERTS_BASE, MOE_SCAN_4B_E512_KERNEL,
};
use super::{
    encode_bf16_to_i8_g64, encode_f32_to_f16, encode_f32_to_i8_g64, w4a8_codes_bytes,
    w4a8_scales_bytes, w4a8_storage_rows, Buffer, Device, Encoder, GpuError, TensorMatmulShape,
    CONVERT_LANES, Q4_TENSOR_LANES, Q4_TENSOR_M64_ROWS_PER_GROUP,
};

/// Metal 4 tensor-operations affine 5-bit (Q5G64) matmul kernel (`BM = 128`).
pub const Q5_TENSOR_KERNEL: &str = "q5_matmul_tensor";

/// Small-M (`rows <= 64`) Metal 4 tensor-operations affine 5-bit matmul kernel (`BM = 64`).
pub const Q5_TENSOR_M64_KERNEL: &str = "q5_matmul_tensor_m64";

/// Gather `x[grouped_tokens[row], k]` (`FP32`) into contiguous saturated `FP16` for Metal 4 MoE GEMM.
pub const MOE_GATHER_X_HALF_KERNEL: &str = "moe_gather_x_half_f32";

/// Gather pre-converted `x_half[grouped_tokens[row], k]` (`FP16`) into contiguous `FP16` for Metal 4 MoE GEMM.
pub const MOE_GATHER_X_HALF_F16_KERNEL: &str = "moe_gather_x_half_f16";

/// Flag bit requesting direct `FP16` (`half`, padded to `pad0` rows) output from `attn_relpos_paged_tensor_gqa2_*`.
pub const ATTN_FLAG_OUT_F16: u32 = 1 << 16;

/// 4-bucket (`{128, 64, 32, 16}`) zero-atomic MoE exclusive scan and indirect grid emitter.
pub const MOE_SCAN_4B_KERNEL: &str = "moe_scan_and_emit_buckets_4b";

/// Universal Apple7-Apple10+ `simdgroup_half8x8` FlashAttention-2 kernel (`HD = 128`, `rel_dim <= 32`).
pub const ATTN_RELPOS_MMA_HD128_KERNEL: &str = "attn_relpos_mma_hd128";

/// Multi-lane (`1..=8`) GQA-shared `BQ = 8` `simdgroup_half8x8` FlashAttention-2 kernel (`HD = 128`).
pub const ATTN_RELPOS_MMA_GQA_BQ8_B8_HD128_KERNEL: &str = "attn_relpos_mma_gqa_bq8_b8_hd128";

/// Universal Apple7-Apple10+ `simdgroup_half8x8` paged FlashAttention-2 kernel (`HD = 128`, `rel_dim <= 32`).
pub const ATTN_RELPOS_PAGED_MMA_HD128_KERNEL: &str = "attn_relpos_paged_mma_hd128";

/// Multi-lane (`1..=8`) GQA-shared `BQ = 8` `simdgroup_half8x8` paged FlashAttention-2 kernel (`HD = 128`).
pub const ATTN_RELPOS_PAGED_MMA_GQA_BQ8_B8_HD128_KERNEL: &str =
    "attn_relpos_paged_mma_gqa_bq8_b8_hd128";

/// Apple10 Metal 4 `matmul2d` FlashAttention-2 kernel (`HD = 128`, `rel_dim <= 32`).
pub const ATTN_RELPOS_TENSOR_HD128_KERNEL: &str = "attn_relpos_tensor_hd128";

/// Apple10 Metal 4 `matmul2d` paged FlashAttention-2 kernel (`HD = 128`, `rel_dim <= 32`).
pub const ATTN_RELPOS_PAGED_TENSOR_HD128_KERNEL: &str = "attn_relpos_paged_tensor_hd128";

/// Apple10 Metal 4 GQA-2 (`M = 32, N = 64, D = 128`, `4` SGs) paged FlashAttention-2 kernel.
pub const ATTN_RELPOS_PAGED_TENSOR_GQA2_HD128_KERNEL: &str = "attn_relpos_paged_tensor_gqa2_hd128";

/// Apple10 Metal 4 direct-DMA `bfloat` Split-KV GQA-shared paged attention (`BQ = 32`, `N = 32`, `D = 128`).
pub const ATTN_RELPOS_PAGED_TENSOR_GQA_SPLIT_HD128_KERNEL: &str =
    "attn_relpos_paged_tensor_gqa_split_hd128";

/// Apple10 Metal 4 direct-DMA `bfloat` Split-KV GQA-shared paged tree attention (`BQ = 32`, `N = 32`, `D = 128`).
pub const ATTN_RELPOS_PAGED_TREE_TENSOR_GQA_SPLIT_HD128_KERNEL: &str =
    "attn_relpos_paged_tree_tensor_gqa_split_hd128";

/// Apple10 Metal 4 low-VGPR pure-prefix `bfloat` Split-KV paged attention (`BQ = 32`, `2` warps, `D = 128`).
pub const ATTN_RELPOS_PAGED_BF16_TENSOR_GQA_SPLIT_PREFIX_HD128_KERNEL: &str =
    "attn_relpos_paged_bf16_tensor_gqa_split_prefix_hd128";

/// Apple10 Metal 4 wide `BQ = 64` (`4` warps) direct-DMA `bfloat` Split-KV paged attention (`D = 128`).
pub const ATTN_RELPOS_PAGED_BF16_TENSOR_GQA64_SPLIT_HD128_KERNEL: &str =
    "attn_relpos_paged_bf16_tensor_gqa64_split_hd128";

/// Apple10 Metal 4 wide `BQ = 64` (`4` warps) direct-DMA `bfloat` Split-KV paged tree attention (`D = 128`).
pub const ATTN_RELPOS_PAGED_TREE_BF16_TENSOR_GQA64_SPLIT_HD128_KERNEL: &str =
    "attn_relpos_paged_tree_bf16_tensor_gqa64_split_hd128";

/// Apple10 Metal 4 low-VGPR pure-prefix `bfloat` Split-KV paged attention (`BQ = 64`, `4` warps, `D = 128`).
pub const ATTN_RELPOS_PAGED_BF16_TENSOR_GQA64_SPLIT_PREFIX_HD128_KERNEL: &str =
    "attn_relpos_paged_bf16_tensor_gqa64_split_prefix_hd128";

/// Apple10 Metal 4 wide `BQ = 128` (`8` warps) pure-prefix `bfloat` Split-KV paged attention (`D = 128`).
pub const ATTN_RELPOS_PAGED_BF16_TENSOR_GQA128_SPLIT_PREFIX_HD128_KERNEL: &str =
    "attn_relpos_paged_bf16_tensor_gqa128_split_prefix_hd128";

/// Transposed `[rel_extent, 16]` `rel_proj` (`REL_T16`) Apple10 Metal 4 `bfloat` Split-KV paged RelPos attention (`D = 128`).
pub const ATTN_RELPOS_PAGED_TENSOR_GQA_SPLIT_T16_HD128_KERNEL: &str =
    "attn_relpos_paged_tensor_gqa_split_t16_hd128";
pub const ATTN_RELPOS_PAGED_TREE_TENSOR_GQA_SPLIT_T16_HD128_KERNEL: &str =
    "attn_relpos_paged_tree_tensor_gqa_split_t16_hd128";
pub const ATTN_RELPOS_PAGED_BF16_TENSOR_GQA64_SPLIT_T16_HD128_KERNEL: &str =
    "attn_relpos_paged_bf16_tensor_gqa64_split_t16_hd128";
pub const ATTN_RELPOS_PAGED_TREE_BF16_TENSOR_GQA64_SPLIT_T16_HD128_KERNEL: &str =
    "attn_relpos_paged_tree_bf16_tensor_gqa64_split_t16_hd128";
/// Multi-lane (`1..=8`) batched `REL_T16` and pure-prefix Apple10 Metal 4 `bfloat` Split-KV kernels (`D = 128`).
pub const ATTN_RELPOS_PAGED_BF16_TENSOR_GQA_SPLIT_B8_T16_HD128_KERNEL: &str =
    "attn_relpos_paged_bf16_tensor_gqa_split_b8_t16_hd128";
pub const ATTN_RELPOS_PAGED_TREE_BF16_TENSOR_GQA_SPLIT_B8_T16_HD128_KERNEL: &str =
    "attn_relpos_paged_tree_bf16_tensor_gqa_split_b8_t16_hd128";
pub const ATTN_RELPOS_PAGED_BF16_TENSOR_GQA_SPLIT_PREFIX_B8_HD128_KERNEL: &str =
    "attn_relpos_paged_bf16_tensor_gqa_split_prefix_b8_hd128";
pub const ATTN_RELPOS_PAGED_BF16_TENSOR_GQA64_SPLIT_B8_T16_HD128_KERNEL: &str =
    "attn_relpos_paged_bf16_tensor_gqa64_split_b8_t16_hd128";
pub const ATTN_RELPOS_PAGED_TREE_BF16_TENSOR_GQA64_SPLIT_B8_T16_HD128_KERNEL: &str =
    "attn_relpos_paged_tree_bf16_tensor_gqa64_split_b8_t16_hd128";
pub const ATTN_RELPOS_PAGED_BF16_TENSOR_GQA64_SPLIT_PREFIX_B8_HD128_KERNEL: &str =
    "attn_relpos_paged_bf16_tensor_gqa64_split_prefix_b8_hd128";
/// Pre-quantize BF16 paged prefix `K` and `V` into page-interleaved contiguous symmetric `INT8` + `float2` scales (`D = 128`).
pub const RELPOS_PREQUANT_KV_BF16_TO_I8_HD128_KERNEL: &str = "relpos_prequant_kv_bf16_to_i8_hd128";
/// Pure-prefix `BQ = 64` Split-KV kernel over pre-quantized `INT8` `K`+`V` (`127 TFLOPS` `qk_i8` + `bfloat x int8` `pv32`).
pub const ATTN_RELPOS_PAGED_BF16_TENSOR_GQA64_SPLIT_PREFIX_KV_I8_HD128_KERNEL: &str =
    "attn_relpos_paged_bf16_tensor_gqa64_split_prefix_kv_i8_hd128";

/// Apple10 Metal 4 GQA (`2..=4`) query pre-pack/scale/clip (`FP32 -> FP16`) kernel.
pub const RELPOS_PREP_Q_GQA_F16_KERNEL: &str = "relpos_prep_q_gqa_f16";

/// Apple10 Metal 4 GQA (`2..=4`, `M = 64, N = 64, D = 128`, `8` SGs) paged FlashAttention-2 kernel.
pub const ATTN_RELPOS_PAGED_TENSOR_GQA_HD128_KERNEL: &str = "attn_relpos_paged_tensor_gqa_hd128";

/// Maximum `rel_dim` supported by the tiled FlashAttention-2 `HD = 128` kernels.
pub const MAX_RELPOS_FLASH_DIM: usize = 32;

/// Extra zero-padded rows past `total_assign` so static `BM = 128` / `BM = 64` `matmul2d`
/// activation descriptors never read out-of-bounds on partial tail tiles.
const MOE_TENSOR_PAD_ROWS: usize = 128;

/// Remainder threshold (`rem > 64 -> m128`) promoting `65..=128`-token experts into a single
/// `m128` tile to eliminate `m64 + m16/m32` duplicate expert Q4 weight reads.
const MOE_Q4_FP16_M128_CUTOFF: u32 = 64;

/// Remainder threshold (`rem > 64 -> m128`) for W4A8 (`m128` has `BN = 32` `4x1` SGs, keeping `65..=128`-token
/// experts in one weight pass while partial warps with `<= 16` rows run a single-half `acc0` path).
const MOE_Q4_W4A8_M128_CUTOFF: u32 = 64;

/// Remainder threshold (`rem > 32 -> m64`) eliminating `m32 + m16` double weight reads.
const MOE_TENSOR_M64_CUTOFF: u32 = 32;

const MOE_HIST_EXPERTS_KERNEL: &str = "moe_hist_experts";
const MOE_PLACE_TOKENS_KERNEL: &str = "moe_place_tokens";
const MOE_COMBINE_TOPK_F32_KERNEL: &str = "moe_combine_topk_f32";

/// Half-bandwidth BF16 `expert_y` top-k combine kernel (`nn_moe_grouped.metal`).
pub const MOE_COMBINE_TOPK_BF16_KERNEL: &str = "moe_combine_topk_bf16";

const MOE_W13_Q4_TENSOR_M128_KERNEL: &str = "moe_gemm_w13_situ_q4_tensor_m128";
const MOE_W2_Q4_TENSOR_M128_KERNEL: &str = "moe_gemm_w2_q4_tensor_m128";

const MOE_W13_Q4_W4A8_KERNELS: [&str; 4] = [
    "moe_gemm_w13_situ_q4_w4a8_tensor_m128",
    "moe_gemm_w13_situ_q4_w4a8_tensor_m64",
    "moe_gemm_w13_situ_q4_w4a8_tensor_m32",
    "moe_gemm_w13_situ_q4_w4a8_tensor_m16",
];

const MOE_W2_Q4_W4A8_KERNELS: [&str; 4] = [
    "moe_gemm_w2_q4_w4a8_tensor_m128",
    "moe_gemm_w2_q4_w4a8_tensor_m64",
    "moe_gemm_w2_q4_w4a8_tensor_m32",
    "moe_gemm_w2_q4_w4a8_tensor_m16",
];

/// All Metal 4 Grouped MoE GEMM kernels (`w13_situ` + `w2`, FP16 + W4A8 buckets + gather).
pub const MOE_TENSOR_KERNELS: &[&str] = &[
    MOE_GATHER_X_HALF_KERNEL,
    MOE_GATHER_X_HALF_F16_KERNEL,
    super::F32_TO_I8_G64_KERNEL,
    super::BF16_TO_I8_G64_KERNEL,
    super::BF16_F16A_TENSOR_KERNEL,
    super::BF16_F16A_TENSOR_M64_KERNEL,
    super::BF16_F16A_TENSOR_SK4_M16_KERNEL,
    super::BF16_F32A_TENSOR_S16_KERNEL,
    super::BF16_TENSOR_KERNEL,
    super::BF16_TENSOR_M32_KERNEL,
    super::F32_TO_BF16_KERNEL,
    super::Q6_TENSOR_W6A8_KERNEL,
    super::Q6_TENSOR_W6A8_SPLIT5_KERNEL,
    MOE_W13_Q4_TENSOR_M128_KERNEL,
    MOE_W2_Q4_TENSOR_M128_KERNEL,
    "moe_gemm_w13_situ_q4_tensor_m64",
    "moe_gemm_w2_q4_tensor_m64",
    "moe_gemm_w13_situ_q4_tensor_m32",
    "moe_gemm_w13_situ_q4_idx_tensor_m32",
    "moe_gemm_w2_q4_tensor_m32",
    "moe_gemm_w13_situ_q4_tensor_m16",
    "moe_gemm_w13_situ_q4_idx_tensor_m16",
    "moe_gemm_w2_q4_tensor_m16",
    "moe_gemm_w13_situ_q4_w4a8_tensor_m128",
    "moe_gemm_w2_q4_w4a8_tensor_m128",
    "moe_gemm_w13_situ_q4_w4a8_tensor_m64",
    "moe_gemm_w2_q4_w4a8_tensor_m64",
    "moe_gemm_w13_situ_q4_w4a8_tensor_m32",
    "moe_gemm_w2_q4_w4a8_tensor_m32",
    "moe_gemm_w13_situ_q4_w4a8_tensor_m16",
    "moe_gemm_w2_q4_w4a8_tensor_m16",
    "moe_gemm_w13_situ_q5_tensor_m64",
    "moe_gemm_w2_q5_tensor_m64",
    "moe_gemm_w13_situ_q5_tensor_m32",
    "moe_gemm_w2_q5_tensor_m32",
    "moe_gemm_w13_situ_q5_tensor_m16",
    "moe_gemm_w2_q5_tensor_m16",
    "moe_gemm_w13_situ_q6_tensor_m64",
    "moe_gemm_w2_q6_tensor_m64",
    "moe_gemm_w13_situ_q6_tensor_m32",
    "moe_gemm_w2_q6_tensor_m32",
    "moe_gemm_w13_situ_q6_tensor_m16",
    "moe_gemm_w2_q6_tensor_m16",
    "moe_gemm_w13_situ_q8_tensor_m64",
    "moe_gemm_w2_q8_tensor_m64",
    "moe_gemm_w13_situ_q8_tensor_m32",
    "moe_gemm_w2_q8_tensor_m32",
    "moe_gemm_w13_situ_q8_tensor_m16",
    "moe_gemm_w2_q8_tensor_m16",
    "moe_gemm_w13_situ_bf16_tensor_m64",
    "moe_gemm_w2_bf16_tensor_m64",
    "moe_gemm_w13_situ_bf16_tensor_m32",
    "moe_gemm_w2_bf16_tensor_m32",
    "moe_gemm_w13_situ_bf16_tensor_m16",
    "moe_gemm_w2_bf16_tensor_m16",
    "moe_gemm_split_gate_up_situ_q4_tensor_m128",
    "moe_gemm_w2_u8_q4_tensor_m128",
    "moe_gemm_w2_u8_q4_tensor_bf16_m128",
    "moe_gemm_split_gate_up_situ_q4_tensor_m64",
    "moe_gemm_w2_u8_q4_tensor_m64",
    "moe_gemm_w2_u8_q4_tensor_bf16_m64",
    "moe_gemm_split_gate_up_situ_q4_tensor_m32",
    "moe_gemm_split_gate_up_situ_q4_idx_tensor_m32",
    "moe_gemm_w2_u8_q4_tensor_m32",
    "moe_gemm_w2_u8_q4_tensor_bf16_m32",
    "moe_gemm_split_gate_up_situ_q4_tensor_m16",
    "moe_gemm_split_gate_up_situ_q4_idx_tensor_m16",
    "moe_gemm_w2_u8_q4_tensor_m16",
    "moe_gemm_w2_u8_q4_tensor_bf16_m16",
    "moe_gemm_split_gate_up_situ_q4_w4a8_tensor_m128",
    "moe_gemm_w2_u8_q4_w4a8_tensor_m128",
    "moe_gemm_split_gate_up_situ_q4_w4a8_tensor_m64",
    "moe_gemm_w2_u8_q4_w4a8_tensor_m64",
    "moe_gemm_split_gate_up_situ_q4_w4a8_tensor_m32",
    "moe_gemm_w2_u8_q4_w4a8_tensor_m32",
    "moe_gemm_split_gate_up_situ_q4_w4a8_tensor_m16",
    "moe_gemm_w2_u8_q4_w4a8_tensor_m16",
    "moe_gemm_split_gate_up_situ_q5_tensor_m64",
    "moe_gemm_w2_u8_q5_tensor_m64",
    "moe_gemm_split_gate_up_situ_q5_tensor_m32",
    "moe_gemm_w2_u8_q5_tensor_m32",
    "moe_gemm_split_gate_up_situ_q5_tensor_m16",
    "moe_gemm_w2_u8_q5_tensor_m16",
    "moe_gemm_split_gate_up_situ_q6_tensor_m64",
    "moe_gemm_w2_u8_q6_tensor_m64",
    "moe_gemm_split_gate_up_situ_q6_tensor_m32",
    "moe_gemm_w2_u8_q6_tensor_m32",
    "moe_gemm_split_gate_up_situ_q6_tensor_m16",
    "moe_gemm_w2_u8_q6_tensor_m16",
    "moe_gemm_split_gate_up_situ_q8_tensor_m64",
    "moe_gemm_w2_u8_q8_tensor_m64",
    "moe_gemm_split_gate_up_situ_q8_tensor_m32",
    "moe_gemm_w2_u8_q8_tensor_m32",
    "moe_gemm_split_gate_up_situ_q8_tensor_m16",
    "moe_gemm_w2_u8_q8_tensor_m16",
    "moe_gemm_split_gate_up_situ_bf16_tensor_m64",
    "moe_gemm_w2_u8_bf16_tensor_m64",
    "moe_gemm_split_gate_up_situ_bf16_tensor_m32",
    "moe_gemm_w2_u8_bf16_tensor_m32",
    "moe_gemm_split_gate_up_situ_bf16_tensor_m16",
    "moe_gemm_w2_u8_bf16_tensor_m16",
    "moe_gemm_split_gate_up_situ_q4_tensor_sk4_m16",
    "moe_gemm_split_gate_up_situ_q4_idx_tensor_sk4_m16",
    "moe_gemm_w2_u8_q4_tensor_sk4_m16",
    "moe_gemm_w2_u8_q4_tensor_bf16_sk4_m16",
];

metal_params! {
    #[allow(dead_code)]
    struct MoePlan4bParams {
        num_tokens: u32,
        num_experts: u32,
        top_k: u32,
        hidden_size: u32,
        intermediate_size: u32,
        w13_groups_x: u32,
        w2_groups_x: u32,
        m128_cut: u32,
        m64_cut: u32,
        w13_m128_groups_x: u32,
        w2_m128_groups_x: u32,
        pad0: u32,
    }
}

metal_params! {
    #[allow(dead_code)]
    struct RelPosTensorPagedSplitAttnParams {
        num_queries: u32,
        num_q_heads: u32,
        num_kv_heads: u32,
        head_dim: u32,
        start_pos: u32,
        window_size: u32,
        d_rel: u32,
        rel_extent: u32,
        flags: u32,
        log_n_floor: u32,
        log_alpha: f32,
        qk_clip_threshold: f32,
        rel_clip_threshold: f32,
        v_rms_eps: f32,
        pad0: u32,
        pad1: u32,
        slot_bytes: u64,
        k_offset: u32,
        v_offset: u32,
        page_size: u32,
        max_pages: u32,
        split_range: u32,
        prefix_page_end: u32,
    }
}

impl RelPosTensorPagedSplitAttnParams {
    #[inline]
    fn from_paged(paged: RelPosPagedAttnParams, split_range: u32, prefix_page_end: u32) -> Self {
        Self {
            num_queries: paged.num_queries,
            num_q_heads: paged.num_q_heads,
            num_kv_heads: paged.num_kv_heads,
            head_dim: paged.head_dim,
            start_pos: paged.start_pos,
            window_size: paged.window_size,
            d_rel: paged.d_rel,
            rel_extent: paged.rel_extent,
            flags: paged.flags,
            log_n_floor: paged.log_n_floor,
            log_alpha: paged.log_alpha,
            qk_clip_threshold: paged.qk_clip_threshold,
            rel_clip_threshold: paged.rel_clip_threshold,
            v_rms_eps: paged.v_rms_eps,
            pad0: paged.pad0,
            pad1: paged.pad1,
            slot_bytes: paged.slot_bytes,
            k_offset: paged.k_offset,
            v_offset: paged.v_offset,
            page_size: paged.page_size,
            max_pages: paged.max_pages,
            split_range,
            prefix_page_end,
        }
    }
}

metal_params! {
    #[allow(dead_code)]
    struct RelPosTensorPagedSplitBatchedParams {
        num_queries: u32,
        num_q_heads: u32,
        num_kv_heads: u32,
        head_dim: u32,
        start_pos: u32,
        window_size: u32,
        d_rel: u32,
        rel_extent: u32,
        flags: u32,
        log_n_floor: u32,
        log_alpha: f32,
        qk_clip_threshold: f32,
        rel_clip_threshold: f32,
        v_rms_eps: f32,
        base_pad0: u32,
        base_pad1: u32,
        slot_bytes: u64,
        k_offset: u32,
        v_offset: u32,
        page_size: u32,
        max_pages: u32,
        split_range: u32,
        prefix_page_end: u32,
        num_lanes: u32,
        max_q_blocks: u32,
        pad0: u32,
        pad1: u32,
    }
}

impl RelPosTensorPagedSplitBatchedParams {
    #[inline]
    fn from_split(
        split: RelPosTensorPagedSplitAttnParams,
        num_lanes: u32,
        max_q_blocks: u32,
    ) -> Self {
        Self {
            num_queries: split.num_queries,
            num_q_heads: split.num_q_heads,
            num_kv_heads: split.num_kv_heads,
            head_dim: split.head_dim,
            start_pos: split.start_pos,
            window_size: split.window_size,
            d_rel: split.d_rel,
            rel_extent: split.rel_extent,
            flags: split.flags,
            log_n_floor: split.log_n_floor,
            log_alpha: split.log_alpha,
            qk_clip_threshold: split.qk_clip_threshold,
            rel_clip_threshold: split.rel_clip_threshold,
            v_rms_eps: split.v_rms_eps,
            base_pad0: split.pad0,
            base_pad1: split.pad1,
            slot_bytes: split.slot_bytes,
            k_offset: split.k_offset,
            v_offset: split.v_offset,
            page_size: split.page_size,
            max_pages: split.max_pages,
            split_range: split.split_range,
            prefix_page_end: split.prefix_page_end,
            num_lanes,
            max_q_blocks,
            pad0: 0,
            pad1: 0,
        }
    }
}

metal_params! {
    #[allow(dead_code)]
    struct RelPosPrequantKvBf16Params {
        slot_bytes: u64,
        k_offset: u32,
        v_offset: u32,
        num_kv_heads: u32,
        prefix_pages: u32,
    }
}

fn check_buf_bytes(buf: &Buffer, needed: usize, label: &str) -> Result<(), GpuError> {
    if buf.len() < needed {
        return Err(GpuError::Encode(format!(
            "{label} needs {needed} bytes, buffer has {}",
            buf.len()
        )));
    }
    Ok(())
}

fn checked_f32_bytes(a: usize, b: usize, label: &str) -> Result<usize, GpuError> {
    a.checked_mul(b)
        .and_then(|n| n.checked_mul(4))
        .ok_or_else(|| GpuError::Encode(format!("{label} byte size overflow")))
}

fn checked_f16_bytes(a: usize, b: usize, label: &str) -> Result<usize, GpuError> {
    a.checked_mul(b)
        .and_then(|n| n.checked_mul(2))
        .ok_or_else(|| GpuError::Encode(format!("{label} byte size overflow")))
}

// ---------------------------------------------------------------------------
// 1. Apple10 Metal 4 Affine 5-Bit (`Q5G64`) TensorOps Matmul
// ---------------------------------------------------------------------------

/// Dispatch `q5_matmul_tensor` (or `q5_matmul_tensor_m64` when `rows <= 64`) on a
/// float32 activation block using `x_half` scratch.
#[allow(clippy::too_many_arguments)]
pub fn encode_q5_matmul_tensor(
    encoder: &Encoder<'_>,
    shape: TensorMatmulShape,
    x: &Buffer,
    x_half: &Buffer,
    packed: &Buffer,
    scales: &Buffer,
    biases: &Buffer,
    out: &Buffer,
) -> Result<(), GpuError> {
    encode_f32_to_f16(encoder, x, x_half, shape.rows, shape.in_features)?;
    encode_q5_matmul_tensor_f16(encoder, shape, x_half, packed, scales, biases, out)
}

/// Dispatch `q5_matmul_tensor` (or `q5_matmul_tensor_m64` when `rows <= 64`) directly
/// on a pre-converted, tile-padded FP16 activation buffer `x_half`.
#[allow(clippy::too_many_arguments)]
pub fn encode_q5_matmul_tensor_f16(
    encoder: &Encoder<'_>,
    shape: TensorMatmulShape,
    x_half: &Buffer,
    packed: &Buffer,
    scales: &Buffer,
    biases: &Buffer,
    out: &Buffer,
) -> Result<(), GpuError> {
    encoder.bind(0, x_half);
    encoder.bind(1, packed);
    encoder.bind(2, scales);
    encoder.bind(3, biases);
    encoder.bind(4, out);
    encoder.set_u32x4(5, shape.config());
    let (columns, rows) = shape.dispatch_groups();
    let kernel = if shape.rows <= Q4_TENSOR_M64_ROWS_PER_GROUP {
        Q5_TENSOR_M64_KERNEL
    } else {
        Q5_TENSOR_KERNEL
    };
    encoder.dispatch_threadgroups(kernel, columns, rows, Q4_TENSOR_LANES)?;
    Ok(())
}

// ---------------------------------------------------------------------------
// 2. Apple10 Metal 4 Grouped MoE GEMM (`Q4/Q5/Q6/Q8/BF16` x `{m128, m64, m32, m16}`)
// ---------------------------------------------------------------------------

/// Scratch buffers for Apple10 Metal 4 Grouped MoE GEMM:
/// - `+128`-row padded `x_grouped_half` and `inter_padded_half` (`FP16`) so static `BM`
///   `matmul2d` activation descriptors run without dynamic row-bound predicates.
/// - `tiles_128` + `indirect_args_128` for 4-bucket (`{128, 64, 32, 16}`) routing.
/// - W4A8 (`x_codes`, `x_scales`, `inter_codes`, `inter_scales`) for `int8 x int8 -> int32`
///   Grouped MoE GEMM (`encode_moe_bucketed_gemm_tensor_w4a8`).
pub struct MoeTensorPrefillScratch {
    max_tokens: usize,
    max_assign: usize,
    hidden_size: usize,
    max_inter_cols: usize,
    pub x_grouped_half: Buffer,
    pub inter_padded_half: Buffer,
    pub tiles_128: Buffer,
    pub indirect_args_128: Buffer,
    pub x_codes: Buffer,
    pub x_scales: Buffer,
    pub inter_codes: Buffer,
    pub inter_scales: Buffer,
}

impl MoeTensorPrefillScratch {
    /// Allocate Metal 4 MoE prefill scratch for up to `max_tokens * top_k` assignments
    /// (with default intermediate capacity `max(4 * hidden_size, 64)`).
    pub fn allocate(
        device: &Device,
        max_tokens: usize,
        top_k: usize,
        hidden_size: usize,
    ) -> Result<Self, GpuError> {
        let default_max_inter = hidden_size
            .checked_mul(4)
            .ok_or_else(|| GpuError::Encode("max_inter_cols overflow".into()))?
            .max(64);
        Self::allocate_with_inter(device, max_tokens, top_k, hidden_size, default_max_inter)
    }

    /// Allocate Metal 4 MoE prefill scratch with explicit `max_intermediate_size` bound.
    pub fn allocate_with_inter(
        device: &Device,
        max_tokens: usize,
        top_k: usize,
        hidden_size: usize,
        max_intermediate_size: usize,
    ) -> Result<Self, GpuError> {
        if max_tokens == 0 || top_k == 0 || hidden_size == 0 || max_intermediate_size == 0 {
            return Err(GpuError::Encode(
                "MoeTensorPrefillScratch dimensions must be non-zero".into(),
            ));
        }
        let max_assign = max_tokens
            .checked_mul(top_k)
            .ok_or_else(|| GpuError::Encode("max_assign overflow".into()))?;
        let padded_assign = max_assign
            .checked_add(MOE_TENSOR_PAD_ROWS)
            .ok_or_else(|| GpuError::Encode("padded_assign overflow".into()))?;
        let max_inter_cols = max_intermediate_size.div_ceil(64) * 64;
        let x_w4a8_cols = hidden_size.div_ceil(64) * 64;

        let x_half_bytes = checked_f16_bytes(padded_assign, hidden_size, "x_grouped_half")?;
        let inter_half_bytes =
            checked_f16_bytes(padded_assign, max_inter_cols, "inter_padded_half")?;
        let max_tiles_128 = max_assign.div_ceil(32) + MAX_MOE_EXPERTS;
        let tiles_128_bytes = max_tiles_128 * 16;

        Ok(Self {
            max_tokens,
            max_assign,
            hidden_size,
            max_inter_cols,
            x_grouped_half: device.buffer(x_half_bytes)?,
            inter_padded_half: device.buffer(inter_half_bytes)?,
            tiles_128: device.buffer(tiles_128_bytes)?,
            indirect_args_128: device.buffer(64)?,
            x_codes: device.buffer(w4a8_codes_bytes(max_tokens, x_w4a8_cols))?,
            x_scales: device.buffer(w4a8_scales_bytes(max_tokens, x_w4a8_cols))?,
            inter_codes: device.buffer(w4a8_codes_bytes(max_assign, max_inter_cols))?,
            inter_scales: device.buffer(w4a8_scales_bytes(max_assign, max_inter_cols))?,
        })
    }

    pub const fn max_tokens(&self) -> usize {
        self.max_tokens
    }

    pub const fn max_assign(&self) -> usize {
        self.max_assign
    }

    pub const fn hidden_size(&self) -> usize {
        self.hidden_size
    }

    pub const fn max_inter_cols(&self) -> usize {
        self.max_inter_cols
    }
}

/// Dispatch `moe_gather_x_half_f32` gathering `x[grouped_tokens[row], k]` (`FP32`) into
/// contiguous saturated `FP16` `x_grouped_half[total_assign, hidden_size]`.
pub fn encode_moe_gather_x_half(
    encoder: &Encoder<'_>,
    x: &Buffer,
    grouped_tokens: &Buffer,
    x_grouped_half: &Buffer,
    total_assign: usize,
    hidden_size: usize,
) -> Result<(), GpuError> {
    encode_moe_gather_x_half_rows(
        encoder,
        x,
        grouped_tokens,
        x_grouped_half,
        total_assign,
        total_assign,
        hidden_size,
    )
}

fn encode_moe_gather_x_half_rows(
    encoder: &Encoder<'_>,
    x: &Buffer,
    grouped_tokens: &Buffer,
    x_grouped_half: &Buffer,
    total_assign: usize,
    dispatch_rows: usize,
    hidden_size: usize,
) -> Result<(), GpuError> {
    if total_assign == 0 || dispatch_rows < total_assign || hidden_size == 0 {
        return Err(GpuError::Encode(
            "moe_gather_x_half dimensions must be non-zero".into(),
        ));
    }
    check_buf_bytes(
        grouped_tokens,
        checked_f32_bytes(total_assign, 1, "grouped_tokens")?,
        "grouped_tokens",
    )?;
    check_buf_bytes(
        x_grouped_half,
        checked_f16_bytes(dispatch_rows, hidden_size, "x_grouped_half")?,
        "x_grouped_half",
    )?;

    encoder.bind(0, x);
    encoder.bind(1, grouped_tokens);
    encoder.bind(2, x_grouped_half);
    encoder.set_u32x2(3, [total_assign as u32, hidden_size as u32]);
    encoder.dispatch_threadgroups(
        MOE_GATHER_X_HALF_KERNEL,
        hidden_size.div_ceil(CONVERT_LANES * 4),
        dispatch_rows,
        CONVERT_LANES,
    )
}

fn validate_moe_tensor_weights(
    w: MoeExpertWeights<'_>,
    num_experts: usize,
    out_f: usize,
    in_f: usize,
    label: &str,
) -> Result<(), GpuError> {
    match w {
        MoeExpertWeights::Affine {
            bits,
            packed,
            scales,
            biases,
        } => {
            if !in_f.is_multiple_of(64) {
                return Err(GpuError::Encode(format!(
                    "{label} affine in_features ({in_f}) must be divisible by 64"
                )));
            }
            let group_bytes = match bits {
                4 => 32usize,
                5 => 40usize,
                6 => 48usize,
                8 => 64usize,
                _ => {
                    return Err(GpuError::Encode(format!(
                        "unsupported affine expert bit width {bits}"
                    )))
                }
            };
            let groups = in_f / 64;
            let total_rows = num_experts
                .checked_mul(out_f)
                .ok_or_else(|| GpuError::Encode("expert row count overflow".into()))?;
            check_buf_bytes(packed, total_rows * groups * group_bytes, label)?;
            check_buf_bytes(scales, total_rows * groups * 2, label)?;
            check_buf_bytes(biases, total_rows * groups * 2, label)?;
            Ok(())
        }
        MoeExpertWeights::Bf16 { weight } => {
            let bytes = num_experts
                .checked_mul(out_f)
                .and_then(|r| r.checked_mul(in_f))
                .and_then(|e| e.checked_mul(2))
                .ok_or_else(|| GpuError::Encode("BF16 expert byte overflow".into()))?;
            check_buf_bytes(weight, bytes, label)?;
            Ok(())
        }
        MoeExpertWeights::Mxfp4 { .. } => Err(GpuError::Encode(format!(
            "{label} MXFP4 single-matrix tensor MoE GEMM requires encode_moe_mxfp4_single_bucketed_tensor"
        ))),
        MoeExpertWeights::F32 { .. } => Err(GpuError::Encode(format!(
            "{label} Metal 4 tensor MoE GEMM supports Q4/Q5/Q6/Q8/BF16, not F32"
        ))),
    }
}

/// Encode Apple10 Metal 4 `matmul2d` 3-Bucket (`{64, 32, 16}`) Grouped MoE GEMM
/// from `ws.topk_ids` and `ws.topk_weights` into `out[num_tokens, hidden_size]`.
///
/// Supports all 5 quantized/dense formats (`Q4G64`, `Q5G64`, `Q6G64`, `Q8G64`, `BF16`)
/// independently for `w13` and `w2` (arbitrary mixed-precision combinations compose cleanly).
#[allow(clippy::too_many_arguments)]
pub fn encode_moe_bucketed_gemm_tensor(
    encoder: &Encoder<'_>,
    x: &Buffer,
    w13: MoeExpertWeights<'_>,
    w2: MoeExpertWeights<'_>,
    ws: &MoeGroupedWorkspace,
    scratch: &MoeTensorPrefillScratch,
    out: &Buffer,
    num_tokens: usize,
    num_experts: usize,
    top_k: usize,
    hidden_size: usize,
    intermediate_size: usize,
    activation: MoeActivationKind,
) -> Result<(), GpuError> {
    if num_tokens == 0 || num_tokens > ws.max_tokens() {
        return Err(GpuError::Encode(format!(
            "encode_moe_bucketed_gemm_tensor requires 1..={} tokens, got {num_tokens}",
            ws.max_tokens()
        )));
    }
    if num_experts == 0 || num_experts > MAX_MOE_EXPERTS {
        return Err(GpuError::Encode(format!(
            "encode_moe_bucketed_gemm_tensor requires num_experts in 1..={MAX_MOE_EXPERTS}, got {num_experts}"
        )));
    }
    let total_assign = num_tokens
        .checked_mul(top_k)
        .ok_or_else(|| GpuError::Encode("total_assign overflow".into()))?;
    if total_assign > scratch.max_assign()
        || hidden_size != scratch.hidden_size()
        || intermediate_size > scratch.max_inter_cols()
    {
        return Err(GpuError::Encode(format!(
            "MoeTensorPrefillScratch (max_assign={}, D={}, max_inter={}) incompatible with (total_assign={total_assign}, D={hidden_size}, inter={intermediate_size})",
            scratch.max_assign(),
            scratch.hidden_size(),
            scratch.max_inter_cols(),
        )));
    }
    let io_bytes = checked_f32_bytes(num_tokens, hidden_size, "MoE tensor GEMM io")?;
    check_buf_bytes(x, io_bytes, "MoE tensor GEMM x")?;
    check_buf_bytes(out, io_bytes, "MoE tensor GEMM out")?;
    validate_moe_tensor_weights(
        w13,
        num_experts,
        2 * intermediate_size,
        hidden_size,
        "MoE w13",
    )?;
    validate_moe_tensor_weights(w2, num_experts, hidden_size, intermediate_size, "MoE w2")?;

    let (act_kind, gate_sc, up_sc) = activation.as_raw()?;

    let both_q4 = matches!(w13, MoeExpertWeights::Affine { bits: 4, .. })
        && matches!(w2, MoeExpertWeights::Affine { bits: 4, .. });
    let m128_cut = if both_q4 {
        MOE_Q4_FP16_M128_CUTOFF
    } else {
        u32::MAX
    };

    let w13_gx = (2 * intermediate_size).div_ceil(64);
    let w2_gx = hidden_size.div_ceil(64);

    let plan_params = MoePlanParams {
        num_tokens: num_tokens as u32,
        num_experts: num_experts as u32,
        top_k: top_k as u32,
        hidden_size: hidden_size as u32,
        intermediate_size: intermediate_size as u32,
        w13_groups_x: w13_gx as u32,
        w2_groups_x: w2_gx as u32,
        max_tile_tokens: m128_cut,
    };
    let plan_4b_params = MoePlan4bParams {
        num_tokens: num_tokens as u32,
        num_experts: num_experts as u32,
        top_k: top_k as u32,
        hidden_size: hidden_size as u32,
        intermediate_size: intermediate_size as u32,
        w13_groups_x: w13_gx as u32,
        w2_groups_x: w2_gx as u32,
        m128_cut,
        m64_cut: MOE_TENSOR_M64_CUTOFF,
        w13_m128_groups_x: w13_gx as u32,
        w2_m128_groups_x: w2_gx as u32,
        pad0: 0,
    };

    // 1. Deterministic 3-pass sort (`hist -> 4-bucket scan -> place`):
    encoder.bind(0, &ws.topk_ids);
    encoder.bind(1, &ws.expert_counts);
    encoder.set_bytes(2, plan_params.as_bytes());
    encoder.dispatch_threadgroups(MOE_HIST_EXPERTS_KERNEL, num_experts, 1, 128)?;

    encoder.bind(0, &ws.expert_counts);
    encoder.bind(1, &ws.expert_offsets);
    encoder.bind(2, &scratch.tiles_128);
    encoder.bind(3, &ws.tiles_64);
    encoder.bind(4, &ws.tiles_32);
    encoder.bind(5, &ws.tiles_16);
    encoder.bind(6, &ws.indirect_args);
    encoder.bind(7, &scratch.indirect_args_128);
    encoder.set_bytes(8, plan_4b_params.as_bytes());
    let (scan_kernel, scan_threads) = if num_experts <= MAX_MOE_EXPERTS_BASE {
        (MOE_SCAN_4B_KERNEL, 256)
    } else {
        (MOE_SCAN_4B_E512_KERNEL, 512)
    };
    encoder.dispatch_threadgroups(scan_kernel, 1, 1, scan_threads)?;

    encoder.bind(0, &ws.topk_ids);
    encoder.bind(1, &ws.topk_weights);
    encoder.bind(2, &ws.expert_offsets);
    encoder.bind(3, &ws.grouped_tokens);
    encoder.bind(4, &ws.grouped_weights);
    encoder.bind(5, &ws.assign_to_grouped);
    encoder.set_bytes(6, plan_params.as_bytes());
    encoder.dispatch_threadgroups(MOE_PLACE_TOKENS_KERNEL, num_experts, 1, 32)?;

    // 2. Gather `x[grouped_tokens[row], k]` into `+128`-row zero-padded FP16 `x_grouped_half`:
    encode_moe_gather_x_half_rows(
        encoder,
        x,
        &ws.grouped_tokens,
        &scratch.x_grouped_half,
        total_assign,
        total_assign + MOE_TENSOR_PAD_ROWS,
        hidden_size,
    )?;

    let exec_params = MoeExecParams {
        num_tokens: num_tokens as u32,
        hidden_size: hidden_size as u32,
        intermediate_size: intermediate_size as u32,
        act_kind,
        gate_softcap: gate_sc,
        up_softcap: up_sc,
        shared_slot: 0,
        flags: 0,
    };

    let tile_bufs = [&ws.tiles_64, &ws.tiles_32, &ws.tiles_16];

    // 3. Bucketed Metal 4 `w13 + SITU/SwiGLU` indirect dispatches (`m128` + `offsets 0, 12, 24`):
    match w13 {
        MoeExpertWeights::Affine {
            bits,
            packed,
            scales,
            biases,
        } => {
            if both_q4 {
                encoder.bind(0, &scratch.x_grouped_half);
                encoder.bind(1, packed);
                encoder.bind(2, scales);
                encoder.bind(3, biases);
                encoder.bind(4, &scratch.tiles_128);
                encoder.bind(5, &scratch.inter_padded_half);
                encoder.set_bytes(6, exec_params.as_bytes());
                encoder.dispatch_threadgroups_indirect(
                    MOE_W13_Q4_TENSOR_M128_KERNEL,
                    &scratch.indirect_args_128,
                    0,
                    128,
                )?;
            }
            let kernels: [&'static str; 3] = match bits {
                4 => [
                    "moe_gemm_w13_situ_q4_tensor_m64",
                    "moe_gemm_w13_situ_q4_tensor_m32",
                    "moe_gemm_w13_situ_q4_tensor_m16",
                ],
                5 => [
                    "moe_gemm_w13_situ_q5_tensor_m64",
                    "moe_gemm_w13_situ_q5_tensor_m32",
                    "moe_gemm_w13_situ_q5_tensor_m16",
                ],
                6 => [
                    "moe_gemm_w13_situ_q6_tensor_m64",
                    "moe_gemm_w13_situ_q6_tensor_m32",
                    "moe_gemm_w13_situ_q6_tensor_m16",
                ],
                8 => [
                    "moe_gemm_w13_situ_q8_tensor_m64",
                    "moe_gemm_w13_situ_q8_tensor_m32",
                    "moe_gemm_w13_situ_q8_tensor_m16",
                ],
                _ => return Err(GpuError::Encode("invalid w13 bits".into())),
            };
            for (b_idx, &kname) in kernels.iter().enumerate() {
                encoder.bind(0, &scratch.x_grouped_half);
                encoder.bind(1, packed);
                encoder.bind(2, scales);
                encoder.bind(3, biases);
                encoder.bind(4, tile_bufs[b_idx]);
                encoder.bind(5, &scratch.inter_padded_half);
                encoder.set_bytes(6, exec_params.as_bytes());
                let threads = if bits == 4 && b_idx == 2 { 64 } else { 128 };
                encoder.dispatch_threadgroups_indirect(
                    kname,
                    &ws.indirect_args,
                    b_idx * 12,
                    threads,
                )?;
            }
        }
        MoeExpertWeights::Bf16 { weight } => {
            let kernels = [
                "moe_gemm_w13_situ_bf16_tensor_m64",
                "moe_gemm_w13_situ_bf16_tensor_m32",
                "moe_gemm_w13_situ_bf16_tensor_m16",
            ];
            for (b_idx, &kname) in kernels.iter().enumerate() {
                encoder.bind(0, &scratch.x_grouped_half);
                encoder.bind(1, weight);
                encoder.bind(2, tile_bufs[b_idx]);
                encoder.bind(3, &scratch.inter_padded_half);
                encoder.set_bytes(4, exec_params.as_bytes());
                encoder.dispatch_threadgroups_indirect(
                    kname,
                    &ws.indirect_args,
                    b_idx * 12,
                    128,
                )?;
            }
        }
        MoeExpertWeights::F32 { .. } => {
            return Err(GpuError::Encode(
                "tensor MoE GEMM does not support F32 weights".into(),
            ));
        }
        MoeExpertWeights::Mxfp4 { .. } => {
            return Err(GpuError::Encode(
                "MXFP4 single-matrix tensor MoE GEMM requires encode_moe_mxfp4_single_bucketed_tensor"
                    .into(),
            ));
        }
    }

    // 4. Bucketed Metal 4 weighted `w2` indirect dispatches (`m128` + `offsets 36, 48, 60`):
    match w2 {
        MoeExpertWeights::Affine {
            bits,
            packed,
            scales,
            biases,
        } => {
            if both_q4 {
                encoder.bind(0, &scratch.inter_padded_half);
                encoder.bind(1, packed);
                encoder.bind(2, scales);
                encoder.bind(3, biases);
                encoder.bind(4, &scratch.tiles_128);
                encoder.bind(5, &ws.grouped_weights);
                encoder.bind(6, &ws.expert_y);
                encoder.set_bytes(7, exec_params.as_bytes());
                encoder.dispatch_threadgroups_indirect(
                    MOE_W2_Q4_TENSOR_M128_KERNEL,
                    &scratch.indirect_args_128,
                    12,
                    128,
                )?;
            }
            let kernels: [&'static str; 3] = match bits {
                4 => [
                    "moe_gemm_w2_q4_tensor_m64",
                    "moe_gemm_w2_q4_tensor_m32",
                    "moe_gemm_w2_q4_tensor_m16",
                ],
                5 => [
                    "moe_gemm_w2_q5_tensor_m64",
                    "moe_gemm_w2_q5_tensor_m32",
                    "moe_gemm_w2_q5_tensor_m16",
                ],
                6 => [
                    "moe_gemm_w2_q6_tensor_m64",
                    "moe_gemm_w2_q6_tensor_m32",
                    "moe_gemm_w2_q6_tensor_m16",
                ],
                8 => [
                    "moe_gemm_w2_q8_tensor_m64",
                    "moe_gemm_w2_q8_tensor_m32",
                    "moe_gemm_w2_q8_tensor_m16",
                ],
                _ => return Err(GpuError::Encode("invalid w2 bits".into())),
            };
            for (b_idx, &kname) in kernels.iter().enumerate() {
                encoder.bind(0, &scratch.inter_padded_half);
                encoder.bind(1, packed);
                encoder.bind(2, scales);
                encoder.bind(3, biases);
                encoder.bind(4, tile_bufs[b_idx]);
                encoder.bind(5, &ws.grouped_weights);
                encoder.bind(6, &ws.expert_y);
                encoder.set_bytes(7, exec_params.as_bytes());
                let threads = if bits == 4 && b_idx == 2 { 64 } else { 128 };
                encoder.dispatch_threadgroups_indirect(
                    kname,
                    &ws.indirect_args,
                    36 + b_idx * 12,
                    threads,
                )?;
            }
        }
        MoeExpertWeights::Bf16 { weight } => {
            let kernels = [
                "moe_gemm_w2_bf16_tensor_m64",
                "moe_gemm_w2_bf16_tensor_m32",
                "moe_gemm_w2_bf16_tensor_m16",
            ];
            for (b_idx, &kname) in kernels.iter().enumerate() {
                encoder.bind(0, &scratch.inter_padded_half);
                encoder.bind(1, weight);
                encoder.bind(2, tile_bufs[b_idx]);
                encoder.bind(3, &ws.grouped_weights);
                encoder.bind(4, &ws.expert_y);
                encoder.set_bytes(5, exec_params.as_bytes());
                encoder.dispatch_threadgroups_indirect(
                    kname,
                    &ws.indirect_args,
                    36 + b_idx * 12,
                    128,
                )?;
            }
        }
        MoeExpertWeights::F32 { .. } => {
            return Err(GpuError::Encode(
                "tensor MoE GEMM does not support F32 weights".into(),
            ));
        }
        MoeExpertWeights::Mxfp4 { .. } => {
            return Err(GpuError::Encode(
                "MXFP4 single-matrix tensor MoE GEMM requires encode_moe_mxfp4_single_bucketed_tensor"
                    .into(),
            ));
        }
    }

    // 5. Zero-atomic deterministic top-k combine:
    let use_vec4 = hidden_size.is_multiple_of(4);
    let comb_params = MoeCombineParams {
        num_tokens: num_tokens as u32,
        hidden_size: hidden_size as u32,
        top_k: top_k as u32,
        use_vec4: u32::from(use_vec4),
    };

    encoder.bind(0, &ws.expert_y);
    encoder.bind(1, &ws.assign_to_grouped);
    encoder.bind(2, out);
    encoder.set_bytes(3, comb_params.as_bytes());
    encoder.dispatch(
        MOE_COMBINE_TOPK_F32_KERNEL,
        if use_vec4 {
            hidden_size / 4
        } else {
            hidden_size
        },
        num_tokens,
        1,
    )
}

/// Encode Apple10 Metal 4 W4A8 (`int8 x int8 -> int32` per 64-group) 4-Bucket (`{128, 64, 32, 16}`)
/// Grouped MoE GEMM for `Q4G64` `w13` and `w2`.
///
/// Quantizes `x[num_tokens, hidden_size]` once (`1.3 MB` L2-resident across all 128 experts,
/// eliminating `moe_gather_x_half_f32`), writes exact `FP32` `SITU`/`SwiGLU` into `ws.inter_buf`,
/// quantizes `ws.inter_buf[total_assign, intermediate_size]` via `f32_to_i8_g64`, and accumulates
/// weighted `w2` into `ws.expert_y`.
#[allow(clippy::too_many_arguments)]
pub fn encode_moe_bucketed_gemm_tensor_w4a8(
    encoder: &Encoder<'_>,
    x: &Buffer,
    w13: MoeExpertWeights<'_>,
    w2: MoeExpertWeights<'_>,
    ws: &MoeGroupedWorkspace,
    scratch: &MoeTensorPrefillScratch,
    out: &Buffer,
    num_tokens: usize,
    num_experts: usize,
    top_k: usize,
    hidden_size: usize,
    intermediate_size: usize,
    activation: MoeActivationKind,
) -> Result<(), GpuError> {
    if num_tokens == 0 || num_tokens > ws.max_tokens() || num_tokens > scratch.max_tokens() {
        return Err(GpuError::Encode(format!(
            "encode_moe_bucketed_gemm_tensor_w4a8 requires 1..={} tokens, got {num_tokens}",
            ws.max_tokens().min(scratch.max_tokens())
        )));
    }
    if num_experts == 0 || num_experts > MAX_MOE_EXPERTS {
        return Err(GpuError::Encode(format!(
            "encode_moe_bucketed_gemm_tensor_w4a8 requires num_experts in 1..={MAX_MOE_EXPERTS}, got {num_experts}"
        )));
    }
    let total_assign = num_tokens
        .checked_mul(top_k)
        .ok_or_else(|| GpuError::Encode("total_assign overflow".into()))?;
    if total_assign > scratch.max_assign()
        || hidden_size != scratch.hidden_size()
        || intermediate_size > scratch.max_inter_cols()
        || !hidden_size.is_multiple_of(64)
        || !intermediate_size.is_multiple_of(64)
    {
        return Err(GpuError::Encode(format!(
            "MoeTensorPrefillScratch W4A8 incompatible with (tokens={num_tokens}, total_assign={total_assign}, D={hidden_size}, inter={intermediate_size})"
        )));
    }
    let (
        MoeExpertWeights::Affine {
            bits: 4,
            packed: w13_packed,
            scales: w13_scales,
            biases: w13_biases,
        },
        MoeExpertWeights::Affine {
            bits: 4,
            packed: w2_packed,
            scales: w2_scales,
            biases: w2_biases,
        },
    ) = (w13, w2)
    else {
        return Err(GpuError::Encode(
            "encode_moe_bucketed_gemm_tensor_w4a8 requires Q4G64 w13 and w2".into(),
        ));
    };

    let io_bytes = checked_f32_bytes(num_tokens, hidden_size, "MoE W4A8 io")?;
    check_buf_bytes(x, io_bytes, "MoE W4A8 x")?;
    check_buf_bytes(out, io_bytes, "MoE W4A8 out")?;
    validate_moe_tensor_weights(
        w13,
        num_experts,
        2 * intermediate_size,
        hidden_size,
        "MoE W4A8 w13",
    )?;
    validate_moe_tensor_weights(
        w2,
        num_experts,
        hidden_size,
        intermediate_size,
        "MoE W4A8 w2",
    )?;

    let (act_kind, gate_sc, up_sc) = activation.as_raw()?;

    let w13_gx = (2 * intermediate_size).div_ceil(64);
    let w2_gx = hidden_size.div_ceil(64);
    let w13_m128_gx = (2 * intermediate_size).div_ceil(32);
    let w2_m128_gx = hidden_size.div_ceil(32);

    let plan_params = MoePlanParams {
        num_tokens: num_tokens as u32,
        num_experts: num_experts as u32,
        top_k: top_k as u32,
        hidden_size: hidden_size as u32,
        intermediate_size: intermediate_size as u32,
        w13_groups_x: w13_gx as u32,
        w2_groups_x: w2_gx as u32,
        max_tile_tokens: MOE_Q4_W4A8_M128_CUTOFF,
    };
    let plan_4b_params = MoePlan4bParams {
        num_tokens: num_tokens as u32,
        num_experts: num_experts as u32,
        top_k: top_k as u32,
        hidden_size: hidden_size as u32,
        intermediate_size: intermediate_size as u32,
        w13_groups_x: w13_gx as u32,
        w2_groups_x: w2_gx as u32,
        m128_cut: MOE_Q4_W4A8_M128_CUTOFF,
        m64_cut: MOE_TENSOR_M64_CUTOFF,
        w13_m128_groups_x: w13_m128_gx as u32,
        w2_m128_groups_x: w2_m128_gx as u32,
        pad0: 0,
    };

    // 1. Deterministic 3-pass sort (`hist -> 4-bucket scan -> place`):
    encoder.bind(0, &ws.topk_ids);
    encoder.bind(1, &ws.expert_counts);
    encoder.set_bytes(2, plan_params.as_bytes());
    encoder.dispatch_threadgroups(MOE_HIST_EXPERTS_KERNEL, num_experts, 1, 128)?;

    encoder.bind(0, &ws.expert_counts);
    encoder.bind(1, &ws.expert_offsets);
    encoder.bind(2, &scratch.tiles_128);
    encoder.bind(3, &ws.tiles_64);
    encoder.bind(4, &ws.tiles_32);
    encoder.bind(5, &ws.tiles_16);
    encoder.bind(6, &ws.indirect_args);
    encoder.bind(7, &scratch.indirect_args_128);
    encoder.set_bytes(8, plan_4b_params.as_bytes());
    let (scan_kernel, scan_threads) = if num_experts <= MAX_MOE_EXPERTS_BASE {
        (MOE_SCAN_4B_KERNEL, 256)
    } else {
        (MOE_SCAN_4B_E512_KERNEL, 512)
    };
    encoder.dispatch_threadgroups(scan_kernel, 1, 1, scan_threads)?;

    encoder.bind(0, &ws.topk_ids);
    encoder.bind(1, &ws.topk_weights);
    encoder.bind(2, &ws.expert_offsets);
    encoder.bind(3, &ws.grouped_tokens);
    encoder.bind(4, &ws.grouped_weights);
    encoder.bind(5, &ws.assign_to_grouped);
    encoder.set_bytes(6, plan_params.as_bytes());
    encoder.dispatch_threadgroups(MOE_PLACE_TOKENS_KERNEL, num_experts, 1, 32)?;

    // 2. Quantize `x[num_tokens, hidden_size]` once (`1.3 MB` L2-resident across all experts):
    encode_f32_to_i8_g64(
        encoder,
        num_tokens,
        hidden_size,
        x,
        &scratch.x_codes,
        &scratch.x_scales,
    )?;

    let x_storage_rows = w4a8_storage_rows(num_tokens) as u32;
    let inter_storage_rows = w4a8_storage_rows(total_assign) as u32;
    let exec_params = MoeTensorExecParams {
        num_tokens: num_tokens as u32,
        hidden_size: hidden_size as u32,
        intermediate_size: intermediate_size as u32,
        act_kind,
        gate_softcap: gate_sc,
        up_softcap: up_sc,
        x_storage_rows,
        inter_storage_rows,
    };

    let all_tiles = [&scratch.tiles_128, &ws.tiles_64, &ws.tiles_32, &ws.tiles_16];

    // 3. 4-bucket W4A8 `w13 + SITU/SwiGLU` -> BF16 `ws.inter_buf`:
    for (b_idx, &kname) in MOE_W13_Q4_W4A8_KERNELS.iter().enumerate() {
        encoder.bind(0, &scratch.x_codes);
        encoder.bind(1, &scratch.x_scales);
        encoder.bind(2, w13_packed);
        encoder.bind(3, w13_scales);
        encoder.bind(4, w13_biases);
        encoder.bind(5, all_tiles[b_idx]);
        encoder.bind(6, &ws.grouped_tokens);
        encoder.bind(7, &ws.inter_buf);
        encoder.set_bytes(8, exec_params.as_bytes());
        let (ind_buf, ind_off) = if b_idx == 0 {
            (&scratch.indirect_args_128, 0)
        } else {
            (&ws.indirect_args, (b_idx - 1) * 12)
        };
        let threads = if b_idx == 3 { 64 } else { 128 };
        encoder.dispatch_threadgroups_indirect(kname, ind_buf, ind_off, threads)?;
    }

    // 4. Quantize BF16 `ws.inter_buf[total_assign, intermediate_size]` -> `(inter_codes, inter_scales)`:
    encode_bf16_to_i8_g64(
        encoder,
        total_assign,
        intermediate_size,
        &ws.inter_buf,
        &scratch.inter_codes,
        &scratch.inter_scales,
    )?;

    // 5. 4-bucket W4A8 weighted `w2` -> BF16 `ws.expert_y`:
    for (b_idx, &kname) in MOE_W2_Q4_W4A8_KERNELS.iter().enumerate() {
        encoder.bind(0, &scratch.inter_codes);
        encoder.bind(1, &scratch.inter_scales);
        encoder.bind(2, w2_packed);
        encoder.bind(3, w2_scales);
        encoder.bind(4, w2_biases);
        encoder.bind(5, all_tiles[b_idx]);
        encoder.bind(6, &ws.grouped_weights);
        encoder.bind(7, &ws.expert_y);
        encoder.set_bytes(8, exec_params.as_bytes());
        let (ind_buf, ind_off) = if b_idx == 0 {
            (&scratch.indirect_args_128, 12)
        } else {
            (&ws.indirect_args, 36 + (b_idx - 1) * 12)
        };
        let threads = if b_idx == 3 { 64 } else { 128 };
        encoder.dispatch_threadgroups_indirect(kname, ind_buf, ind_off, threads)?;
    }

    // 6. Half-bandwidth zero-atomic deterministic BF16 -> FP32 top-k combine:
    let use_vec4 = hidden_size.is_multiple_of(4);
    let comb_params = MoeCombineParams {
        num_tokens: num_tokens as u32,
        hidden_size: hidden_size as u32,
        top_k: top_k as u32,
        use_vec4: u32::from(use_vec4),
    };

    encoder.bind(0, &ws.expert_y);
    encoder.bind(1, &ws.assign_to_grouped);
    encoder.bind(2, out);
    encoder.set_bytes(3, comb_params.as_bytes());
    encoder.dispatch(
        MOE_COMBINE_TOPK_BF16_KERNEL,
        if use_vec4 {
            hidden_size / 4
        } else {
            hidden_size
        },
        num_tokens,
        1,
    )
}

// ---------------------------------------------------------------------------
// 3. Tiled FlashAttention-2 with relative-position bias (`HD = 128`, `rel_dim <= 32`)
// ---------------------------------------------------------------------------

struct ValidatedFlashAttn<'a> {
    params: RelPosAttnParams,
    r_queries: &'a Buffer,
    rel_proj: &'a Buffer,
    q_scale: &'a Buffer,
    r_scale: &'a Buffer,
    sinks: &'a Buffer,
    attn_gate: &'a Buffer,
}

fn validate_relpos_flash_hd128<'a>(
    cfg: RelPosAttentionLaunch<'a>,
    hist_bf16: bool,
) -> Result<ValidatedFlashAttn<'a>, GpuError> {
    if cfg.num_queries == 0 || cfg.num_q_heads == 0 || cfg.num_kv_heads == 0 {
        return Err(GpuError::Encode(
            "FlashAttention-2 dimensions must be non-zero".into(),
        ));
    }
    if cfg.head_dim != 128 {
        return Err(GpuError::Encode(format!(
            "relpos FlashAttention-2 requires head_dim == 128, got {}",
            cfg.head_dim
        )));
    }
    if !cfg.num_q_heads.is_multiple_of(cfg.num_kv_heads) {
        return Err(GpuError::Encode(format!(
            "num_q_heads ({}) must be a multiple of num_kv_heads ({})",
            cfg.num_q_heads, cfg.num_kv_heads
        )));
    }
    if let Some(0) = cfg.window_size {
        return Err(GpuError::Encode("SWA window_size must be non-zero".into()));
    }

    let q_dim = cfg.num_q_heads * 128;
    let kv_dim = cfg.num_kv_heads * 128;
    let q_bytes = checked_f32_bytes(cfg.num_queries, q_dim, "attention q")?;
    let batch_kv_bytes = checked_f32_bytes(cfg.num_queries, kv_dim, "attention k_batch")?;
    check_buf_bytes(cfg.q, q_bytes, "attention q")?;
    check_buf_bytes(cfg.out, q_bytes, "attention out")?;
    check_buf_bytes(cfg.k_batch, batch_kv_bytes, "attention k_batch")?;
    check_buf_bytes(cfg.v_batch, batch_kv_bytes, "attention v_batch")?;

    let checked_hist = |rows: usize, label: &str| -> Result<usize, GpuError> {
        if hist_bf16 {
            checked_f16_bytes(rows, kv_dim, label)
        } else {
            checked_f32_bytes(rows, kv_dim, label)
        }
    };
    if let Some(w) = cfg.window_size {
        if cfg.start_pos > 0 {
            let ring_bytes = checked_hist(w, "attention SWA ring")?;
            check_buf_bytes(cfg.k_hist, ring_bytes, "attention k_hist")?;
            check_buf_bytes(cfg.v_hist, ring_bytes, "attention v_hist")?;
        }
    } else if cfg.start_pos > 0 {
        let hist_bytes = checked_hist(cfg.start_pos, "attention global hist")?;
        check_buf_bytes(cfg.k_hist, hist_bytes, "attention k_hist")?;
        check_buf_bytes(cfg.v_hist, hist_bytes, "attention v_hist")?;
    }

    let dummy = cfg.q;
    let mut flags = if hist_bf16 { ATTN_FLAG_BF16_KV } else { 0u32 };
    let mut qk_th = 1.0f32;
    let mut q_scale_buf = dummy;
    if let Some((th, qsc_opt, clip_keys)) = cfg.qk_clip {
        if !th.is_finite() || th <= 0.0 {
            return Err(GpuError::Encode(
                "qk_clip threshold must be finite and positive".into(),
            ));
        }
        if clip_keys {
            return Err(GpuError::Encode(
                "relpos FlashAttention-2 expects pre-clipped K (clip_keys == false)".into(),
            ));
        }
        flags |= ATTN_FLAG_Q_CLIP;
        qk_th = th;
        if let Some(qsc) = qsc_opt {
            check_buf_bytes(qsc, checked_f32_bytes(q_dim, 1, "q_scale")?, "q_scale")?;
            flags |= ATTN_FLAG_Q_SCALE;
            q_scale_buf = qsc;
        }
    }

    if cfg.value_rms_norm_eps.is_some() {
        return Err(GpuError::Encode(
            "relpos FlashAttention-2 expects pre-normalized V (value_rms_norm_eps == None)".into(),
        ));
    }
    let _ = (ATTN_FLAG_CLIP_KEYS, ATTN_FLAG_NORM_V);

    let mut rel_dim = 0usize;
    let mut rel_extent = 0usize;
    let mut rel_th = 1.0f32;
    let mut r_queries_buf = dummy;
    let mut rel_proj_buf = dummy;
    let mut r_scale_buf = dummy;
    if let Some(rp_cfg) = cfg.rel_pos {
        let dr = rp_cfg.rel_dim;
        let re = rp_cfg.rel_extent;
        if dr == 0 || re == 0 || dr > MAX_RELPOS_FLASH_DIM {
            return Err(GpuError::Encode(format!(
                "invalid FlashAttention-2 rel_pos rel_dim={dr} (max {MAX_RELPOS_FLASH_DIM}), rel_extent={re}"
            )));
        }
        let r_dim = cfg.num_q_heads * dr;
        check_buf_bytes(
            rp_cfg.r_queries,
            checked_f32_bytes(cfg.num_queries, r_dim, "r_queries")?,
            "r_queries",
        )?;
        check_buf_bytes(
            rp_cfg.rel_proj,
            checked_f32_bytes(dr, re, "rel_proj")?,
            "rel_proj",
        )?;
        flags |= ATTN_FLAG_REL_POS;
        rel_dim = dr;
        rel_extent = re;
        r_queries_buf = rp_cfg.r_queries;
        rel_proj_buf = rp_cfg.rel_proj;
        if let Some(th) = rp_cfg.clip_threshold {
            if !th.is_finite() || th <= 0.0 {
                return Err(GpuError::Encode(
                    "rel_clip threshold must be finite and positive".into(),
                ));
            }
            flags |= ATTN_FLAG_REL_CLIP;
            rel_th = th;
        }
        if let Some(rsc) = rp_cfg.clip_scale {
            check_buf_bytes(rsc, checked_f32_bytes(r_dim, 1, "r_scale")?, "r_scale")?;
            flags |= ATTN_FLAG_REL_SCALE;
            r_scale_buf = rsc;
        }
    }

    let mut sinks_buf = dummy;
    if let Some(sb) = cfg.sinks {
        check_buf_bytes(
            sb,
            checked_f32_bytes(cfg.num_queries, cfg.num_q_heads, "sinks")?,
            "sinks",
        )?;
        flags |= ATTN_FLAG_SINKS;
        sinks_buf = sb;
    }

    let mut gate_buf = dummy;
    if let Some(gb) = cfg.attn_gate {
        check_buf_bytes(gb, q_bytes, "attn_gate")?;
        flags |= ATTN_FLAG_GATE;
        gate_buf = gb;
    }

    let mut log_n_floor = 1u32;
    let mut log_alpha = 0.0f32;
    if let Some((nf, alpha)) = cfg.log_scale {
        if nf == 0 || !alpha.is_finite() || alpha < 0.0 {
            return Err(GpuError::Encode("invalid log_scale parameters".into()));
        }
        flags |= ATTN_FLAG_LOG_SCALE;
        log_n_floor = nf as u32;
        log_alpha = alpha;
    }

    let params = RelPosAttnParams {
        num_queries: cfg.num_queries as u32,
        num_q_heads: cfg.num_q_heads as u32,
        num_kv_heads: cfg.num_kv_heads as u32,
        head_dim: cfg.head_dim as u32,
        start_pos: cfg.start_pos as u32,
        window_size: cfg.window_size.unwrap_or(0) as u32,
        d_rel: rel_dim as u32,
        rel_extent: rel_extent as u32,
        flags,
        log_n_floor,
        log_alpha,
        qk_clip_threshold: qk_th,
        rel_clip_threshold: rel_th,
        v_rms_eps: 1.0e-6f32,
        pad0: 0,
        pad1: 0,
    };

    Ok(ValidatedFlashAttn {
        params,
        r_queries: r_queries_buf,
        rel_proj: rel_proj_buf,
        q_scale: q_scale_buf,
        r_scale: r_scale_buf,
        sinks: sinks_buf,
        attn_gate: gate_buf,
    })
}

fn encode_relpos_attention_mma_hd128_impl(
    encoder: &Encoder<'_>,
    cfg: RelPosAttentionLaunch<'_>,
    hist_bf16: bool,
) -> Result<(), GpuError> {
    let v = validate_relpos_flash_hd128(cfg, hist_bf16)?;
    encoder.bind(0, cfg.q);
    encoder.bind(1, cfg.k_hist);
    encoder.bind(2, cfg.v_hist);
    encoder.bind(3, cfg.k_batch);
    encoder.bind(4, cfg.v_batch);
    encoder.bind(5, v.r_queries);
    encoder.bind(6, v.rel_proj);
    encoder.bind(7, v.q_scale);
    encoder.bind(8, v.r_scale);
    encoder.bind(9, v.sinks);
    encoder.bind(10, v.attn_gate);
    encoder.bind(11, cfg.out);
    encoder.set_bytes(12, v.params.as_bytes());
    encoder.dispatch_threadgroups(
        ATTN_RELPOS_MMA_HD128_KERNEL,
        cfg.num_q_heads,
        cfg.num_queries.div_ceil(64),
        256,
    )
}

/// Validate and dispatch universal Apple7-Apple10+ `simdgroup_half8x8` FlashAttention-2
/// (`attn_relpos_mma_hd128`, `BQ = 64`, `BK = 32`, `256` threads/TG) with FP32 KV history.
pub fn encode_relpos_attention_mma_hd128(
    encoder: &Encoder<'_>,
    cfg: RelPosAttentionLaunch<'_>,
) -> Result<(), GpuError> {
    encode_relpos_attention_mma_hd128_impl(encoder, cfg, false)
}

/// Validate and dispatch universal Apple7-Apple10+ `simdgroup_half8x8` FlashAttention-2
/// (`attn_relpos_mma_hd128`) reading BF16 `k_hist`/`v_hist` and FP32 `k_batch`/`v_batch`.
pub fn encode_relpos_attention_mma_hd128_bf16_kv(
    encoder: &Encoder<'_>,
    cfg: RelPosAttentionLaunch<'_>,
) -> Result<(), GpuError> {
    encode_relpos_attention_mma_hd128_impl(encoder, cfg, true)
}

fn encode_relpos_attention_tensor_hd128_impl(
    encoder: &Encoder<'_>,
    cfg: RelPosAttentionLaunch<'_>,
    hist_bf16: bool,
) -> Result<(), GpuError> {
    let v = validate_relpos_flash_hd128(cfg, hist_bf16)?;
    encoder.bind(0, cfg.q);
    encoder.bind(1, cfg.k_hist);
    encoder.bind(2, cfg.v_hist);
    encoder.bind(3, cfg.k_batch);
    encoder.bind(4, cfg.v_batch);
    encoder.bind(5, v.r_queries);
    encoder.bind(6, v.rel_proj);
    encoder.bind(7, v.q_scale);
    encoder.bind(8, v.r_scale);
    encoder.bind(9, v.sinks);
    encoder.bind(10, v.attn_gate);
    encoder.bind(11, cfg.out);
    encoder.set_bytes(12, v.params.as_bytes());
    encoder.dispatch_threadgroups(
        ATTN_RELPOS_TENSOR_HD128_KERNEL,
        cfg.num_q_heads,
        cfg.num_queries.div_ceil(32),
        128,
    )
}

/// Validate and dispatch Apple10 Metal 4 `matmul2d` FlashAttention-2
/// (`attn_relpos_tensor_hd128`, `M = 32`, `N = 64`, `D = 128`, `128` threads/TG)
/// with FP32 KV history.
pub fn encode_relpos_attention_tensor_hd128(
    encoder: &Encoder<'_>,
    cfg: RelPosAttentionLaunch<'_>,
) -> Result<(), GpuError> {
    encode_relpos_attention_tensor_hd128_impl(encoder, cfg, false)
}

/// Validate and dispatch Apple10 Metal 4 `matmul2d` FlashAttention-2
/// (`attn_relpos_tensor_hd128`) reading BF16 `k_hist`/`v_hist` and FP32 `k_batch`/`v_batch`.
pub fn encode_relpos_attention_tensor_hd128_bf16_kv(
    encoder: &Encoder<'_>,
    cfg: RelPosAttentionLaunch<'_>,
) -> Result<(), GpuError> {
    encode_relpos_attention_tensor_hd128_impl(encoder, cfg, true)
}

/// Validate and dispatch universal Apple7-Apple10+ multi-lane (`1..=8`) GQA-shared `BQ = 8`
/// `simdgroup_half8x8` FlashAttention-2 (`attn_relpos_mma_gqa_bq8_b8_hd128`, `128` threads/TG)
/// reading isolated per-lane BF16 `k_hist`/`v_hist` caches and contiguous FP32 `k_batch`/`v_batch`.
pub fn encode_relpos_attention_mma_gqa_bq8_batched_bf16_kv(
    encoder: &Encoder<'_>,
    base_cfg: RelPosAttentionLaunch<'_>,
    lanes: &[RelPosAttnLaneSlice<'_>],
) -> Result<(), GpuError> {
    if lanes.is_empty() || lanes.len() > MAX_BATCHED_STATE_LANES {
        return Err(GpuError::Encode(format!(
            "encode_relpos_attention_mma_gqa_bq8_batched_bf16_kv requires 1..={MAX_BATCHED_STATE_LANES} lanes, got {}",
            lanes.len()
        )));
    }
    let n_rep = base_cfg
        .num_q_heads
        .checked_div(base_cfg.num_kv_heads)
        .unwrap_or(0);
    if !(1..=4).contains(&n_rep) {
        return Err(GpuError::Encode(format!(
            "attn_relpos_mma_gqa_bq8_b8_hd128 requires 1 <= GQA <= 4, got {n_rep}"
        )));
    }

    let kv_dim = base_cfg.num_kv_heads * 128;
    let mut max_q_blocks8 = 0usize;
    for l in lanes {
        if l.rows == 0 || l.row_offset.saturating_add(l.rows) > base_cfg.num_queries {
            return Err(GpuError::Encode(
                "invalid RelPosAttnLaneSlice bounds".into(),
            ));
        }
        if let Some(0) = l.window_size {
            return Err(GpuError::Encode("SWA window_size must be non-zero".into()));
        }
        if l.start_pos > 0 {
            let req_rows = l.window_size.unwrap_or(l.start_pos);
            let hist_bytes = checked_f16_bytes(req_rows, kv_dim, "batched FlashAttention-2 hist")?;
            check_buf_bytes(l.k_hist, hist_bytes, "batched FlashAttention-2 k_hist")?;
            check_buf_bytes(l.v_hist, hist_bytes, "batched FlashAttention-2 v_hist")?;
        }
        max_q_blocks8 = max_q_blocks8.max(l.rows.div_ceil(8));
    }

    let mut shared_cfg = base_cfg;
    shared_cfg.start_pos = 0;
    shared_cfg.window_size = None;
    let v = validate_relpos_flash_hd128(shared_cfg, true)?;

    let bparams =
        RelPosAttnBatchedParams::from_base(v.params, lanes.len() as u32, max_q_blocks8 as u32);

    let mut lane_meta = BatchedLaneMeta::zeroed();
    for (idx, l) in lanes.iter().enumerate() {
        lane_meta.lanes[idx] = [
            l.row_offset as u32,
            l.rows as u32,
            l.start_pos as u32,
            l.window_size.unwrap_or(0) as u32,
        ];
    }

    encoder.bind(0, base_cfg.q);
    encoder.bind(1, base_cfg.k_batch);
    encoder.bind(2, base_cfg.v_batch);
    encoder.bind(3, v.r_queries);
    encoder.bind(4, v.rel_proj);
    encoder.bind(5, v.q_scale);
    encoder.bind(6, v.r_scale);
    encoder.bind(7, v.sinks);
    encoder.bind(8, v.attn_gate);
    encoder.bind(9, base_cfg.out);
    let fb_k = lanes[0].k_hist;
    let fb_v = lanes[0].v_hist;
    for idx in 0..MAX_BATCHED_STATE_LANES {
        encoder.bind(10 + idx, lanes.get(idx).map_or(fb_k, |l| l.k_hist));
        encoder.bind(18 + idx, lanes.get(idx).map_or(fb_v, |l| l.v_hist));
    }
    encoder.set_bytes(26, bparams.as_bytes());
    encoder.set_bytes(27, lane_meta.as_bytes_for(lanes.len()));
    encoder.dispatch_threadgroups(
        ATTN_RELPOS_MMA_GQA_BQ8_B8_HD128_KERNEL,
        base_cfg.num_kv_heads,
        lanes.len() * max_q_blocks8,
        128,
    )
}

fn check_paged_flash_hd128_invariants(cfg: RelPosPagedAttentionLaunch<'_>) -> Result<(), GpuError> {
    if cfg.head_dim != 128 {
        return Err(GpuError::Encode(format!(
            "paged FlashAttention-2 requires head_dim == 128, got {}",
            cfg.head_dim
        )));
    }
    if cfg.value_rms_norm_eps.is_some() || cfg.qk_clip.is_some_and(|(_, _, clip_keys)| clip_keys) {
        return Err(GpuError::Encode(
            "paged FlashAttention-2 expects pre-clipped K and pre-normalized V".into(),
        ));
    }
    if let Some(rp) = cfg.rel_pos {
        if rp.rel_dim > MAX_RELPOS_FLASH_DIM {
            return Err(GpuError::Encode(format!(
                "paged FlashAttention-2 rel_dim ({}) exceeds MAX_RELPOS_FLASH_DIM ({MAX_RELPOS_FLASH_DIM})",
                rp.rel_dim
            )));
        }
    }
    Ok(())
}

/// Validate and dispatch universal Apple7-Apple10+ `simdgroup_half8x8` paged FlashAttention-2
/// (`attn_relpos_paged_mma_hd128`, `BQ = 64`, `BK = 32`, `256` threads/TG).
pub fn encode_relpos_paged_attention_mma_hd128(
    encoder: &Encoder<'_>,
    cfg: RelPosPagedAttentionLaunch<'_>,
) -> Result<(), GpuError> {
    check_paged_flash_hd128_invariants(cfg)?;
    let v = validate_relpos_paged_attention(cfg, 0, 0)?;
    encoder.bind(0, cfg.q);
    encoder.bind(1, cfg.pool);
    encoder.bind(2, cfg.page_table);
    encoder.bind(3, v.r_queries);
    encoder.bind(4, v.rel_proj);
    encoder.bind(5, v.q_scale);
    encoder.bind(6, v.r_scale);
    encoder.bind(7, v.sinks);
    encoder.bind(8, v.attn_gate);
    encoder.bind(9, cfg.out);
    encoder.set_bytes(10, v.paged_params.as_bytes());
    encoder.dispatch_threadgroups(
        ATTN_RELPOS_PAGED_MMA_HD128_KERNEL,
        cfg.num_q_heads,
        cfg.num_queries.div_ceil(64),
        256,
    )
}

/// Return `(m_q, num_q_tiles, required_scratch_bytes)` for `GQA in 2..=4` `64 x 64` paged
/// TensorOps FlashAttention-2 (`q_packed_half`), or `None` when `num_q_heads / num_kv_heads` is outside `2..=4`.
pub fn relpos_gqa_tensor_scratch_plan(
    num_queries: usize,
    num_q_heads: usize,
    num_kv_heads: usize,
) -> Option<(usize, usize, usize)> {
    if num_queries == 0 || num_kv_heads == 0 || !num_q_heads.is_multiple_of(num_kv_heads) {
        return None;
    }
    let n_rep = num_q_heads / num_kv_heads;
    let m_q = match n_rep {
        2 => 32usize,
        3 => 21usize,
        4 => 16usize,
        _ => return None,
    };
    let num_q_tiles = num_queries.div_ceil(m_q);
    let bytes = num_kv_heads
        .checked_mul(num_q_tiles)?
        .checked_mul(64 * 128 * 2)?;
    Some((m_q, num_q_tiles, bytes))
}

/// Return `num_q_tiles` for `GQA in 2..=4` `32 x 64` TG-SRAM `attn_relpos_paged_tensor_gqa2_*`
/// (`m_q = 16 / 10 / 8`, `128` threads/TG), or `None` when `num_q_heads / num_kv_heads` is outside `2..=4`.
pub fn relpos_gqa2_num_q_tiles(
    num_queries: usize,
    num_q_heads: usize,
    num_kv_heads: usize,
) -> Option<usize> {
    if num_queries == 0 || num_kv_heads == 0 || !num_q_heads.is_multiple_of(num_kv_heads) {
        return None;
    }
    let m_q = match num_q_heads / num_kv_heads {
        2 => 16usize,
        3 => 10usize,
        4 => 8usize,
        _ => return None,
    };
    Some(num_queries.div_ceil(m_q))
}

/// Validate and dispatch Apple10 Metal 4 `matmul2d` paged FlashAttention-2
/// (`attn_relpos_paged_tensor_hd128`, `M = 32`, `N = 64`, `D = 128`, `128` threads/TG).
pub fn encode_relpos_paged_attention_tensor_hd128(
    encoder: &Encoder<'_>,
    cfg: RelPosPagedAttentionLaunch<'_>,
) -> Result<(), GpuError> {
    encode_relpos_paged_attention_tensor_hd128_with_scratch(encoder, cfg, None)
}

/// Validate and dispatch Apple10 Metal 4 `matmul2d` paged FlashAttention-2, promoting
/// `GQA in 2..=4` directly onto TG-SRAM `attn_relpos_paged_tensor_gqa2_hd128` (`M = 32, N = 64, D = 128`, `4` SGs).
pub fn encode_relpos_paged_attention_tensor_hd128_with_scratch(
    encoder: &Encoder<'_>,
    cfg: RelPosPagedAttentionLaunch<'_>,
    _q_packed_scratch: Option<&Buffer>,
) -> Result<(), GpuError> {
    check_paged_flash_hd128_invariants(cfg)?;
    let v = validate_relpos_paged_attention(cfg, 0, 0)?;
    encoder.bind(0, cfg.q);
    encoder.bind(1, cfg.pool);
    encoder.bind(2, cfg.page_table);
    encoder.bind(3, v.r_queries);
    encoder.bind(4, v.rel_proj);
    encoder.bind(5, v.q_scale);
    encoder.bind(6, v.r_scale);
    encoder.bind(7, v.sinks);
    encoder.bind(8, v.attn_gate);
    encoder.bind(9, cfg.out);
    encoder.set_bytes(10, v.paged_params.as_bytes());
    if let Some(num_q_tiles) =
        relpos_gqa2_num_q_tiles(cfg.num_queries, cfg.num_q_heads, cfg.num_kv_heads)
    {
        if encoder.supports_relpos_paged_attention_tensor_gqa2_hd128() {
            return encoder.dispatch_threadgroups(
                ATTN_RELPOS_PAGED_TENSOR_GQA2_HD128_KERNEL,
                cfg.num_kv_heads,
                num_q_tiles,
                128,
            );
        }
    }
    encoder.dispatch_threadgroups(
        ATTN_RELPOS_PAGED_TENSOR_HD128_KERNEL,
        cfg.num_q_heads,
        cfg.num_queries.div_ceil(32),
        128,
    )
}

/// Dispatch TG-SRAM `attn_relpos_paged_tensor_gqa2_hd128` (`GQA in 2..=4`, `Bf16` KV) writing
/// saturated `FP16` directly into `out_half` (zero-padded through `padded_rows`).
pub fn encode_relpos_paged_attention_tensor_hd128_f16_out(
    encoder: &Encoder<'_>,
    cfg: RelPosPagedAttentionLaunch<'_>,
    out_half: &Buffer,
    padded_rows: usize,
) -> Result<(), GpuError> {
    if padded_rows < cfg.num_queries {
        return Err(GpuError::Encode(
            "padded_rows must be >= num_queries for f16_out paged attention".into(),
        ));
    }
    let Some(num_q_tiles) =
        relpos_gqa2_num_q_tiles(cfg.num_queries, cfg.num_q_heads, cfg.num_kv_heads)
    else {
        return Err(GpuError::Encode(
            "f16_out paged tensor attention requires GQA in 2..=4".into(),
        ));
    };
    if !encoder.supports_relpos_paged_attention_tensor_gqa2_hd128() {
        return Err(GpuError::Encode(
            "device does not support attn_relpos_paged_tensor_gqa2_hd128".into(),
        ));
    }
    check_paged_flash_hd128_invariants(cfg)?;
    let q_dim = cfg.num_q_heads * cfg.head_dim;
    check_buf_bytes(
        out_half,
        checked_f16_bytes(padded_rows, q_dim, "paged attention out_half")?,
        "paged attention out_half",
    )?;
    let mut v = validate_relpos_paged_attention(
        RelPosPagedAttentionLaunch { out: cfg.q, ..cfg },
        padded_rows as u32,
        0,
    )?;
    v.paged_params.flags |= ATTN_FLAG_OUT_F16;

    encoder.bind(0, cfg.q);
    encoder.bind(1, cfg.pool);
    encoder.bind(2, cfg.page_table);
    encoder.bind(3, v.r_queries);
    encoder.bind(4, v.rel_proj);
    encoder.bind(5, v.q_scale);
    encoder.bind(6, v.r_scale);
    encoder.bind(7, v.sinks);
    encoder.bind(8, v.attn_gate);
    encoder.bind(9, out_half);
    encoder.set_bytes(10, v.paged_params.as_bytes());
    encoder.dispatch_threadgroups(
        ATTN_RELPOS_PAGED_TENSOR_GQA2_HD128_KERNEL,
        cfg.num_kv_heads,
        num_q_tiles,
        128,
    )
}

/// Dispatch `relpos_prep_q_gqa_f16` + `attn_relpos_paged_tensor_gqa_hd128` (`M = 64, N = 64`, `8` SGs = `256` threads)
/// writing saturated `FP16` directly into `out_half` (zero-padded through `padded_rows`).
pub fn encode_relpos_paged_attention_tensor_gqa64_hd128_f16_out(
    encoder: &Encoder<'_>,
    cfg: RelPosPagedAttentionLaunch<'_>,
    q_packed_scratch: &Buffer,
    out_half: &Buffer,
    padded_rows: usize,
) -> Result<(), GpuError> {
    if padded_rows < cfg.num_queries {
        return Err(GpuError::Encode(
            "padded_rows must be >= num_queries for gqa64 f16_out paged attention".into(),
        ));
    }
    let Some((_, num_q_tiles, scratch_bytes)) =
        relpos_gqa_tensor_scratch_plan(cfg.num_queries, cfg.num_q_heads, cfg.num_kv_heads)
    else {
        return Err(GpuError::Encode(
            "gqa64 f16_out paged tensor attention requires GQA in 2..=4".into(),
        ));
    };
    if !encoder.supports_relpos_paged_attention_tensor_gqa_hd128() {
        return Err(GpuError::Encode(
            "device does not support attn_relpos_paged_tensor_gqa_hd128".into(),
        ));
    }
    check_paged_flash_hd128_invariants(cfg)?;
    check_buf_bytes(q_packed_scratch, scratch_bytes, "relpos q_packed_scratch")?;
    let q_dim = cfg.num_q_heads * cfg.head_dim;
    check_buf_bytes(
        out_half,
        checked_f16_bytes(padded_rows, q_dim, "paged attention out_half")?,
        "paged attention out_half",
    )?;
    let mut v = validate_relpos_paged_attention(
        RelPosPagedAttentionLaunch { out: cfg.q, ..cfg },
        padded_rows as u32,
        0,
    )?;
    v.base_params.flags |= ATTN_FLAG_OUT_F16;
    v.paged_params.flags |= ATTN_FLAG_OUT_F16;

    encoder.bind(0, cfg.q);
    encoder.bind(1, v.q_scale);
    encoder.bind(2, q_packed_scratch);
    encoder.set_bytes(3, v.base_params.as_bytes());
    encoder.dispatch_threadgroups(
        RELPOS_PREP_Q_GQA_F16_KERNEL,
        cfg.num_kv_heads,
        num_q_tiles,
        256,
    )?;

    encoder.bind(0, q_packed_scratch);
    encoder.bind(1, cfg.pool);
    encoder.bind(2, cfg.page_table);
    encoder.bind(3, v.r_queries);
    encoder.bind(4, v.rel_proj);
    encoder.bind(5, v.r_scale);
    encoder.bind(6, v.sinks);
    encoder.bind(7, v.attn_gate);
    encoder.bind(8, out_half);
    encoder.set_bytes(9, v.paged_params.as_bytes());
    encoder.dispatch_threadgroups(
        ATTN_RELPOS_PAGED_TENSOR_GQA_HD128_KERNEL,
        cfg.num_kv_heads,
        num_q_tiles,
        128,
    )
}

/// Validate and dispatch multi-lane (`1..=8`) GQA-shared `BQ = 8` `simdgroup_half8x8`
/// paged FlashAttention-2 (`attn_relpos_paged_mma_gqa_bq8_b8_hd128`, `128` threads/TG).
pub fn encode_relpos_paged_attention_mma_gqa_bq8_batched(
    encoder: &Encoder<'_>,
    base_cfg: RelPosPagedAttentionLaunch<'_>,
    lanes: &[RelPosPagedLaneSlice<'_>],
) -> Result<(), GpuError> {
    if lanes.is_empty() || lanes.len() > MAX_BATCHED_STATE_LANES {
        return Err(GpuError::Encode(format!(
            "encode_relpos_paged_attention_mma_gqa_bq8_batched requires 1..={MAX_BATCHED_STATE_LANES} lanes, got {}",
            lanes.len()
        )));
    }
    check_paged_flash_hd128_invariants(base_cfg)?;
    let n_rep = base_cfg
        .num_q_heads
        .checked_div(base_cfg.num_kv_heads)
        .unwrap_or(0);
    if !(1..=4).contains(&n_rep) {
        return Err(GpuError::Encode(format!(
            "attn_relpos_paged_mma_gqa_bq8_b8_hd128 requires 1 <= GQA <= 4, got {n_rep}"
        )));
    }

    let mut max_q_blocks8 = 0usize;
    for l in lanes {
        if l.rows == 0 || l.row_offset.saturating_add(l.rows) > base_cfg.num_queries {
            return Err(GpuError::Encode(
                "invalid RelPosPagedLaneSlice bounds".into(),
            ));
        }
        if let Some(0) = l.window_size {
            return Err(GpuError::Encode("SWA window_size must be non-zero".into()));
        }
        let req_pages = (l.start_pos + l.rows).div_ceil(base_cfg.layout.page_size);
        if l.max_pages < req_pages {
            return Err(GpuError::Encode(format!(
                "lane max_pages ({}) < required pages ({req_pages})",
                l.max_pages
            )));
        }
        check_buf_bytes(
            l.page_table,
            checked_f32_bytes(l.max_pages, 1, "lane page_table")?,
            "lane page_table",
        )?;
        max_q_blocks8 = max_q_blocks8.max(l.rows.div_ceil(8));
    }

    let mut val_cfg = base_cfg;
    val_cfg.start_pos = 0;
    val_cfg.window_size = None;
    val_cfg.max_pages = base_cfg
        .num_queries
        .div_ceil(base_cfg.layout.page_size)
        .max(1);
    let dummy_pt_buf;
    if lanes[0].page_table.len() < val_cfg.max_pages * 4 {
        dummy_pt_buf = encoder.device().buffer(val_cfg.max_pages * 4)?;
        val_cfg.page_table = &dummy_pt_buf;
    } else {
        val_cfg.page_table = lanes[0].page_table;
    }
    let v = validate_relpos_paged_attention(val_cfg, 0, 0)?;

    let bparams = RelPosPagedAttnBatchedParams::from_paged(
        v.paged_params,
        lanes.len() as u32,
        max_q_blocks8 as u32,
    );

    let mut lane_meta = BatchedLaneMeta::zeroed();
    let mut lane_max_pages = BatchedLaneMaxPages::zeroed();
    for (idx, l) in lanes.iter().enumerate() {
        lane_meta.lanes[idx] = [
            l.row_offset as u32,
            l.rows as u32,
            l.start_pos as u32,
            l.window_size.unwrap_or(0) as u32,
        ];
        lane_max_pages.max_pages[idx] = l.max_pages as u32;
    }

    encoder.bind(0, base_cfg.q);
    encoder.bind(1, base_cfg.pool);
    encoder.bind(2, v.r_queries);
    encoder.bind(3, v.rel_proj);
    encoder.bind(4, v.q_scale);
    encoder.bind(5, v.r_scale);
    encoder.bind(6, v.sinks);
    encoder.bind(7, v.attn_gate);
    encoder.bind(8, base_cfg.out);
    let fb_pt = lanes[0].page_table;
    for idx in 0..MAX_BATCHED_STATE_LANES {
        encoder.bind(9 + idx, lanes.get(idx).map_or(fb_pt, |l| l.page_table));
    }
    encoder.set_bytes(17, bparams.as_bytes());
    encoder.set_bytes(18, lane_meta.as_bytes_for(lanes.len()));
    encoder.set_bytes(19, lane_max_pages.as_bytes_for(lanes.len()));
    encoder.dispatch_threadgroups(
        ATTN_RELPOS_PAGED_MMA_GQA_BQ8_B8_HD128_KERNEL,
        base_cfg.num_kv_heads,
        lanes.len() * max_q_blocks8,
        128,
    )
}

const RELPOS_BF16_SPLIT_FLAG_OUT_F16: u32 = 1u32 << 16;
const RELPOS_BF16_SPLIT_FLAG_TREE_META: u32 = 1u32 << 17;
const RELPOS_BF16_SPLIT_NARROW_ROWS: usize = 32;
const RELPOS_BF16_SPLIT_WIDE_ROWS: usize = 64;
const RELPOS_BF16_SPLIT_TARGET_TGS: usize = 160;
const RELPOS_BF16_SPLIT_MAX_SPLITS: usize = 20;
const RELPOS_BF16_SPLIT_SATURATED_BASE_GROUPS: usize = 40;
const RELPOS_BF16_SPLIT_MIN_PAGES_SATURATED: usize = 32;
const RELPOS_BF16_SPLIT_PREFIX_MIN_PAGES: usize = 256;
const RELPOS_BF16_SPLIT_WAVE_MIN_PAGES: usize = 512;
const RELPOS_BF16_SPLIT_WAVE_MIN_PAGES_PER_SPLIT: usize = 128;
const RELPOS_BF16_SPLIT_WAVE_TARGET_EFF: f64 = 0.90;
const RELPOS_BF16_SPLIT_WAVE_MIN_EFF_GAIN: f64 = 0.08;
const RELPOS_BF16_SPLIT_MAX_WAVE_SPLITS: usize = 4;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum RelPosBf16SplitPlan {
    Unified {
        splits: usize,
        pages_per_split: usize,
    },
    PrefixTail {
        prefix_splits: usize,
        prefix_pps: usize,
        tail_splits: usize,
        tail_pps: usize,
    },
}

#[inline]
fn relpos_bf16_safe_prefix_end_pages(
    start_pos: usize,
    rel_extent: Option<usize>,
    max_pages: usize,
) -> usize {
    let rel_min = match rel_extent {
        Some(re) => (start_pos + 1).saturating_sub(re),
        None => start_pos,
    };
    (start_pos.min(rel_min) / 32).min(max_pages)
}

#[inline]
fn choose_bf16_wave_quant_splits(base_groups: usize, pages: usize, hard_cap: usize) -> usize {
    let wave_cap = hard_cap
        .min((pages / RELPOS_BF16_SPLIT_WAVE_MIN_PAGES_PER_SPLIT).max(1))
        .min(RELPOS_BF16_SPLIT_MAX_WAVE_SPLITS);
    let wave_eff = |s: usize| -> f64 {
        let total_tgs = base_groups * s;
        let waves = total_tgs.div_ceil(RELPOS_BF16_SPLIT_TARGET_TGS);
        (total_tgs as f64) / ((waves * RELPOS_BF16_SPLIT_TARGET_TGS) as f64)
    };
    let mut best_s = 1usize;
    let mut best_eff = wave_eff(1);
    if best_eff < RELPOS_BF16_SPLIT_WAVE_TARGET_EFF {
        for s in 2..=wave_cap {
            let eff = wave_eff(s);
            if eff >= best_eff + RELPOS_BF16_SPLIT_WAVE_MIN_EFF_GAIN {
                best_s = s;
                best_eff = eff;
                if best_eff >= RELPOS_BF16_SPLIT_WAVE_TARGET_EFF {
                    break;
                }
            }
        }
    }
    best_s
}

#[allow(clippy::too_many_arguments)]
fn choose_relpos_bf16_tensor_split_plan(
    num_kv_heads: usize,
    q_blocks: usize,
    total_pages: usize,
    prefix_pages: usize,
    max_tail_pages: usize,
    num_queries: usize,
    max_slots_per_head: usize,
    use_bq64: bool,
    allow_prefix_split: bool,
) -> RelPosBf16SplitPlan {
    let base_groups = num_kv_heads.saturating_mul(q_blocks).max(1);
    let max_splits_from_scratch = (max_slots_per_head / num_queries.max(1)).max(1);
    // Both `BQ = 32` (`2` warps, `q_ct_bf` 32 VGPRs) and `BQ = 64` (`4` warps) saturate
    // Apple10 at `160` TGs (`4` TGs/core -> `20` splits at `num_kv_heads == 8, q_blocks == 1`).
    let target_tgs = RELPOS_BF16_SPLIT_TARGET_TGS;
    let max_splits_cap = RELPOS_BF16_SPLIT_MAX_SPLITS;

    if allow_prefix_split
        && prefix_pages >= RELPOS_BF16_SPLIT_PREFIX_MIN_PAGES
        && max_tail_pages > 0
    {
        let tail_want = if base_groups >= RELPOS_BF16_SPLIT_SATURATED_BASE_GROUPS {
            1
        } else {
            (RELPOS_BF16_SPLIT_SATURATED_BASE_GROUPS * 2)
                .div_ceil(base_groups)
                .min(max_tail_pages.div_ceil(3))
                .max(1)
        };
        if max_splits_from_scratch > tail_want {
            let prefix_scratch_cap = max_splits_from_scratch - tail_want;
            let prefix_pages_cap = if base_groups >= RELPOS_BF16_SPLIT_SATURATED_BASE_GROUPS {
                (prefix_pages / RELPOS_BF16_SPLIT_MIN_PAGES_SATURATED).max(1)
            } else {
                prefix_pages.div_ceil(2).max(1)
            };
            let prefix_hard_cap = max_splits_cap
                .min(prefix_pages_cap)
                .min(prefix_scratch_cap)
                .max(1);

            let want_prefix = if prefix_pages >= RELPOS_BF16_SPLIT_WAVE_MIN_PAGES
                && base_groups >= 80
                && use_bq64
            {
                choose_bf16_wave_quant_splits(base_groups, prefix_pages, prefix_hard_cap)
            } else if base_groups >= target_tgs {
                1
            } else {
                target_tgs.div_ceil(base_groups).clamp(1, prefix_hard_cap)
            };

            let prefix_pps = prefix_pages.div_ceil(want_prefix).max(1);
            let prefix_splits = prefix_pages.div_ceil(prefix_pps).max(1);
            let tail_pps = max_tail_pages.div_ceil(tail_want).max(1);
            let tail_splits = max_tail_pages.div_ceil(tail_pps).max(1);
            if prefix_splits + tail_splits <= max_splits_from_scratch {
                return RelPosBf16SplitPlan::PrefixTail {
                    prefix_splits,
                    prefix_pps,
                    tail_splits,
                    tail_pps,
                };
            }
        }
    }

    let max_splits_from_pages = if base_groups >= RELPOS_BF16_SPLIT_SATURATED_BASE_GROUPS {
        (total_pages / RELPOS_BF16_SPLIT_MIN_PAGES_SATURATED).max(1)
    } else {
        total_pages.div_ceil(2).max(1)
    };
    let hard_cap = max_splits_cap
        .min(max_splits_from_pages)
        .min(max_splits_from_scratch)
        .max(1);
    let want_splits =
        if total_pages >= RELPOS_BF16_SPLIT_WAVE_MIN_PAGES && base_groups >= 80 && use_bq64 {
            choose_bf16_wave_quant_splits(base_groups, total_pages, hard_cap)
        } else if base_groups >= target_tgs {
            1
        } else {
            target_tgs.div_ceil(base_groups).clamp(1, hard_cap)
        };
    let pages_per_split = total_pages.div_ceil(want_splits).max(1);
    let splits = total_pages.div_ceil(pages_per_split).max(1);
    RelPosBf16SplitPlan::Unified {
        splits,
        pages_per_split,
    }
}

/// Dispatch Apple10+ Metal 4 direct-DMA `bfloat` Split-KV GQA-shared paged BF16 attention
/// (`HD = 128`, `page_size == 32`, `1 <= GQA <= 4`, `rel_dim <= 32`), optionally applying
/// causal-tree ancestor masks (`tree_meta: [num_queries]` `uint2(depth, anc_mask)`).
///
/// Automatically selects `BQ = 32` (`2` warps/TG) when `num_queries * gqa_ratio <= 32` and
/// `BQ = 64` (`4` warps/TG) for larger query sets, and splits long-context global layers
/// (`window_size == None`, `prefix_pages >= 256`) into a low-VGPR pure-prefix dispatch plus
/// a short RelPos/boundary tail feeding one unified `attn_relpos_bf16_kv_reduce` pass.
pub fn encode_relpos_paged_attention_tensor_gqa_split(
    encoder: &Encoder<'_>,
    cfg: RelPosPagedAttentionLaunch<'_>,
    scratch: RelPosAttnSplitScratch<'_>,
    tree_meta: Option<&Buffer>,
) -> Result<(), GpuError> {
    encode_relpos_paged_attention_tensor_gqa_split_t16_opt(encoder, cfg, scratch, tree_meta, None)
}

/// Dispatch Apple10+ Metal 4 direct-DMA `bfloat` Split-KV GQA-shared paged RelPos attention
/// (`HD = 128`, `page_size == 32`, `1 <= GQA <= 4`, `rel_dim <= 32`), optionally using a
/// transposed `[rel_extent, 16]` `rel_proj_t` fast path (`REL_T16`) when `rel_dim == 16`.
pub fn encode_relpos_paged_attention_tensor_gqa_split_t16_opt(
    encoder: &Encoder<'_>,
    cfg: RelPosPagedAttentionLaunch<'_>,
    scratch: RelPosAttnSplitScratch<'_>,
    tree_meta: Option<&Buffer>,
    rel_proj_t: Option<&Buffer>,
) -> Result<(), GpuError> {
    encode_relpos_paged_attention_tensor_gqa_split_full_opt(
        encoder, cfg, scratch, tree_meta, rel_proj_t, None, None,
    )
}

/// Dispatch Apple10+ Metal 4 direct-DMA `bfloat` Split-KV GQA-shared paged RelPos attention
/// (`HD = 128`, `page_size == 32`, `1 <= GQA <= 4`, `rel_dim <= 32`) with optional `REL_T16`
/// transposed `rel_proj`, optional direct zero-padded FP16 output (`out_f16`), and optional
/// `INT8`-`K` pre-quantization scratch (`(k_i8, k_scale)`) for long-context prefill chunks.
#[allow(clippy::too_many_arguments)]
pub fn encode_relpos_paged_attention_tensor_gqa_split_full_opt(
    encoder: &Encoder<'_>,
    cfg: RelPosPagedAttentionLaunch<'_>,
    scratch: RelPosAttnSplitScratch<'_>,
    tree_meta: Option<&Buffer>,
    rel_proj_t: Option<&Buffer>,
    out_f16: Option<(&Buffer, usize)>,
    prequant_k: Option<(&Buffer, &Buffer)>,
) -> Result<(), GpuError> {
    check_paged_flash_hd128_invariants(cfg)?;
    if cfg.layout.page_size != 32 {
        return Err(GpuError::Encode(format!(
            "attn_relpos_paged_tensor_gqa_split_hd128 requires page_size == 32, got {}",
            cfg.layout.page_size
        )));
    }
    let n_rep = cfg.num_q_heads.checked_div(cfg.num_kv_heads).unwrap_or(0);
    if !(1..=4).contains(&n_rep) {
        return Err(GpuError::Encode(format!(
            "attn_relpos_paged_tensor_gqa_split_hd128 requires 1 <= GQA <= 4, got {n_rep}"
        )));
    }
    if let Some((out_h, pad_align)) = out_f16 {
        let req_h = pad_align
            .max(cfg.num_queries)
            .checked_mul(cfg.num_q_heads * 128 * 2)
            .ok_or_else(|| GpuError::Encode("bf16 split out_f16 byte overflow".into()))?;
        check_buf_bytes(out_h, req_h, "bf16 split out_f16")?;
    }
    if let Some(tm) = tree_meta {
        if cfg.num_queries > 32 {
            return Err(GpuError::Encode(
                "tree tensor gqa split paged attention requires num_queries <= 32".into(),
            ));
        }
        let req_tm = cfg
            .num_queries
            .checked_mul(8)
            .ok_or_else(|| GpuError::Encode("tree_meta byte size overflow".into()))?;
        check_buf_bytes(tm, req_tm, "tree_meta")?;
    }

    let flat_rows = cfg.num_queries.saturating_mul(n_rep);
    let dev = encoder.device();
    let full_bq64_kernel_base = if tree_meta.is_some() {
        ATTN_RELPOS_PAGED_TREE_BF16_TENSOR_GQA64_SPLIT_HD128_KERNEL
    } else {
        ATTN_RELPOS_PAGED_BF16_TENSOR_GQA64_SPLIT_HD128_KERNEL
    };
    let use_bq64 = flat_rows > RELPOS_BF16_SPLIT_NARROW_ROWS
        && dev
            .max_threads_per_threadgroup(full_bq64_kernel_base)
            .is_some();
    let bq_rows = if use_bq64 {
        RELPOS_BF16_SPLIT_WIDE_ROWS
    } else {
        RELPOS_BF16_SPLIT_NARROW_ROWS
    };
    let threads_per_tg = if use_bq64 { 128usize } else { 64usize };
    let q_blocks = flat_rows.div_ceil(bq_rows).max(1);

    let t16_kernel = match (use_bq64, tree_meta.is_some()) {
        (true, true) => ATTN_RELPOS_PAGED_TREE_BF16_TENSOR_GQA64_SPLIT_T16_HD128_KERNEL,
        (true, false) => ATTN_RELPOS_PAGED_BF16_TENSOR_GQA64_SPLIT_T16_HD128_KERNEL,
        (false, true) => ATTN_RELPOS_PAGED_TREE_TENSOR_GQA_SPLIT_T16_HD128_KERNEL,
        (false, false) => ATTN_RELPOS_PAGED_TENSOR_GQA_SPLIT_T16_HD128_KERNEL,
    };
    let active_rel_proj_t = rel_proj_t.filter(|rpt| {
        cfg.rel_pos
            .is_some_and(|rp| rp.rel_dim == 16 && rpt.len() >= rp.rel_extent.saturating_mul(16 * 2))
            && dev.max_threads_per_threadgroup(t16_kernel).is_some()
    });
    let full_kernel = if active_rel_proj_t.is_some() {
        t16_kernel
    } else if use_bq64 {
        full_bq64_kernel_base
    } else if tree_meta.is_some() {
        ATTN_RELPOS_PAGED_TREE_TENSOR_GQA_SPLIT_HD128_KERNEL
    } else {
        ATTN_RELPOS_PAGED_TENSOR_GQA_SPLIT_HD128_KERNEL
    };
    let k_end_last = cfg.start_pos + cfg.num_queries;
    let tg_k_start_raw = match cfg.window_size {
        Some(w) if cfg.start_pos + 1 > w => cfg.start_pos + 1 - w,
        _ => 0,
    };
    let tg_page_start = tg_k_start_raw / 32;
    let tg_page_end = k_end_last.div_ceil(32).min(cfg.max_pages);
    let total_pages = tg_page_end.saturating_sub(tg_page_start).max(1);

    let rel_extent = cfg.rel_pos.filter(|r| r.rel_dim > 0).map(|r| r.rel_extent);
    let prefix_pages = if cfg.window_size.is_none() {
        relpos_bf16_safe_prefix_end_pages(cfg.start_pos, rel_extent, cfg.max_pages)
    } else {
        0
    };
    let max_tail_pages = tg_page_end.saturating_sub(prefix_pages);
    let kv_dim = cfg.num_kv_heads * 128;
    let req_kv_i8_bytes = prefix_pages.saturating_mul(2 * 32 * kv_dim);
    let req_kv_sc_bytes = prefix_pages.saturating_mul(32 * cfg.num_kv_heads * 8);
    let active_prequant_k = prequant_k.filter(|&(kv_i8, kv_sc)| {
        tree_meta.is_none()
            && cfg.window_size.is_none()
            && use_bq64
            && cfg.num_queries >= 128
            && prefix_pages >= RELPOS_BF16_SPLIT_PREFIX_MIN_PAGES
            && max_tail_pages > 0
            && kv_i8.len() >= req_kv_i8_bytes
            && kv_sc.len() >= req_kv_sc_bytes
            && dev
                .max_threads_per_threadgroup(RELPOS_PREQUANT_KV_BF16_TO_I8_HD128_KERNEL)
                .is_some_and(|m| m >= 256)
            && dev
                .max_threads_per_threadgroup(
                    ATTN_RELPOS_PAGED_BF16_TENSOR_GQA64_SPLIT_PREFIX_KV_I8_HD128_KERNEL,
                )
                .is_some_and(|m| m >= 128)
    });
    let use_bq128_prefix = active_prequant_k.is_none()
        && cfg.window_size.is_none()
        && use_bq64
        && (256..=3072).contains(&flat_rows)
        && prefix_pages >= RELPOS_BF16_SPLIT_PREFIX_MIN_PAGES
        && max_tail_pages > 0
        && dev
            .max_threads_per_threadgroup(
                ATTN_RELPOS_PAGED_BF16_TENSOR_GQA128_SPLIT_PREFIX_HD128_KERNEL,
            )
            .is_some_and(|m| m >= 256);
    let prefix_kernel = if active_prequant_k.is_some() {
        ATTN_RELPOS_PAGED_BF16_TENSOR_GQA64_SPLIT_PREFIX_KV_I8_HD128_KERNEL
    } else if use_bq128_prefix {
        ATTN_RELPOS_PAGED_BF16_TENSOR_GQA128_SPLIT_PREFIX_HD128_KERNEL
    } else if use_bq64 {
        ATTN_RELPOS_PAGED_BF16_TENSOR_GQA64_SPLIT_PREFIX_HD128_KERNEL
    } else {
        ATTN_RELPOS_PAGED_BF16_TENSOR_GQA_SPLIT_PREFIX_HD128_KERNEL
    };
    let prefix_q_blocks = if use_bq128_prefix {
        flat_rows.div_ceil(128).max(1)
    } else {
        q_blocks
    };
    let prefix_threads = if use_bq128_prefix {
        256usize
    } else {
        threads_per_tg
    };
    let allow_prefix_split =
        cfg.window_size.is_none() && dev.max_threads_per_threadgroup(prefix_kernel).is_some();

    let mut plan = choose_relpos_bf16_tensor_split_plan(
        cfg.num_kv_heads,
        prefix_q_blocks,
        total_pages,
        prefix_pages,
        max_tail_pages,
        cfg.num_queries,
        scratch.max_slots_per_head,
        use_bq64,
        allow_prefix_split,
    );
    if use_bq128_prefix && matches!(plan, RelPosBf16SplitPlan::Unified { .. }) {
        plan = choose_relpos_bf16_tensor_split_plan(
            cfg.num_kv_heads,
            q_blocks,
            total_pages,
            prefix_pages,
            max_tail_pages,
            cfg.num_queries,
            scratch.max_slots_per_head,
            use_bq64,
            false,
        );
    }

    let total_splits = match plan {
        RelPosBf16SplitPlan::Unified { splits, .. } => splits,
        RelPosBf16SplitPlan::PrefixTail {
            prefix_splits,
            tail_splits,
            ..
        } => prefix_splits + tail_splits,
    };

    let total_slots = cfg
        .num_queries
        .checked_mul(total_splits)
        .ok_or_else(|| GpuError::Encode("split-KV tensor slot count overflow".into()))?;
    if total_splits > 1 {
        let pv_bytes = checked_f32_bytes(total_slots, cfg.num_q_heads * 128, "split partial_v")?;
        let ml_bytes = checked_f32_bytes(total_slots, cfg.num_q_heads * 2, "split partial_ml")?;
        check_buf_bytes(scratch.partial_v, pv_bytes, "split partial_v")?;
        check_buf_bytes(scratch.partial_ml, ml_bytes, "split partial_ml")?;
    }

    let out_f16_flag = if out_f16.is_some() {
        RELPOS_BF16_SPLIT_FLAG_OUT_F16
    } else {
        0u32
    };
    let dst_out = out_f16.map_or(cfg.out, |(b, _)| b);
    let pad_align_u32 = out_f16.map_or(0u32, |(_, pa)| pa as u32);

    let make_split_params = |mut paged: RelPosPagedAttnParams,
                             flags_or: u32,
                             split_offset: usize,
                             local_splits: usize,
                             pfx_end: usize| {
        paged.flags |= flags_or;
        let split_range = ((local_splits as u32) << 16) | ((split_offset as u32) & 0xFFFF);
        RelPosTensorPagedSplitAttnParams::from_paged(paged, split_range, pfx_end as u32)
    };

    let patch_reduce_params = |mut base: RelPosAttnParams| {
        if out_f16_flag != 0 {
            base.flags |= out_f16_flag;
            base.pad1 = pad_align_u32;
        }
        base
    };

    match plan {
        RelPosBf16SplitPlan::Unified {
            splits,
            pages_per_split,
        } => {
            let v = validate_relpos_paged_attention(cfg, splits as u32, pages_per_split as u32)?;
            let sp = make_split_params(
                v.paged_params,
                if splits == 1 { out_f16_flag } else { 0 },
                0,
                splits,
                if splits == 1 && out_f16.is_some() {
                    pad_align_u32 as usize
                } else {
                    0
                },
            );
            encoder.bind(0, cfg.q);
            encoder.bind(1, cfg.pool);
            encoder.bind(2, cfg.page_table);
            encoder.bind(3, v.r_queries);
            encoder.bind(4, active_rel_proj_t.unwrap_or(v.rel_proj));
            encoder.bind(5, v.q_scale);
            encoder.bind(6, v.r_scale);
            encoder.bind(7, v.sinks);
            encoder.bind(8, v.attn_gate);
            encoder.bind(9, scratch.partial_v);
            encoder.bind(10, scratch.partial_ml);
            encoder.bind(11, dst_out);
            let grid_x = cfg.num_kv_heads * splits * q_blocks;
            if let Some(tm) = tree_meta {
                encoder.bind(12, tm);
                encoder.set_bytes(13, sp.as_bytes());
            } else {
                encoder.set_bytes(12, sp.as_bytes());
            }
            encoder.dispatch_threadgroups(full_kernel, grid_x, 1, threads_per_tg)?;

            if splits > 1 {
                let red_params = patch_reduce_params(v.base_params);
                encoder.bind(0, scratch.partial_v);
                encoder.bind(1, scratch.partial_ml);
                encoder.bind(2, v.sinks);
                encoder.bind(3, v.attn_gate);
                encoder.bind(4, dst_out);
                encoder.set_bytes(5, red_params.as_bytes());
                encoder.dispatch_threadgroups(
                    ATTN_RELPOS_BF16_KV_REDUCE_KERNEL,
                    cfg.num_q_heads,
                    cfg.num_queries,
                    32,
                )?;
            }
        }
        RelPosBf16SplitPlan::PrefixTail {
            prefix_splits,
            prefix_pps,
            tail_splits,
            tail_pps,
        } => {
            let v_pfx =
                validate_relpos_paged_attention(cfg, total_splits as u32, prefix_pps as u32)?;
            if let Some((kv_i8_buf, kv_sc_buf)) = active_prequant_k {
                let pq_params = RelPosPrequantKvBf16Params {
                    slot_bytes: cfg.layout.slot_bytes() as u64,
                    k_offset: cfg.layout.k_offset(cfg.attn_layer),
                    v_offset: cfg.layout.v_offset(cfg.attn_layer),
                    num_kv_heads: cfg.num_kv_heads as u32,
                    prefix_pages: prefix_pages as u32,
                };
                encoder.bind(0, cfg.pool);
                encoder.bind(1, cfg.page_table);
                encoder.bind(2, kv_i8_buf);
                encoder.bind(3, kv_sc_buf);
                encoder.set_bytes(4, pq_params.as_bytes());
                encoder.dispatch_threadgroups(
                    RELPOS_PREQUANT_KV_BF16_TO_I8_HD128_KERNEL,
                    cfg.num_kv_heads,
                    prefix_pages,
                    256,
                )?;

                let sp_pfx =
                    make_split_params(v_pfx.paged_params, 0, 0, prefix_splits, prefix_pages);
                encoder.bind(0, cfg.q);
                encoder.bind(1, v_pfx.q_scale);
                encoder.bind(2, kv_i8_buf);
                encoder.bind(3, kv_sc_buf);
                encoder.bind(4, scratch.partial_v);
                encoder.bind(5, scratch.partial_ml);
                encoder.set_bytes(6, sp_pfx.as_bytes());
                encoder.dispatch_threadgroups(
                    ATTN_RELPOS_PAGED_BF16_TENSOR_GQA64_SPLIT_PREFIX_KV_I8_HD128_KERNEL,
                    cfg.num_kv_heads * prefix_splits * q_blocks,
                    1,
                    128,
                )?;
            } else {
                let pfx_flags = if tree_meta.is_some() {
                    RELPOS_BF16_SPLIT_FLAG_TREE_META
                } else {
                    0
                };
                let sp_pfx = make_split_params(
                    v_pfx.paged_params,
                    pfx_flags,
                    0,
                    prefix_splits,
                    prefix_pages,
                );
                encoder.bind(0, cfg.q);
                encoder.bind(1, cfg.pool);
                encoder.bind(2, cfg.page_table);
                encoder.bind(3, v_pfx.q_scale);
                encoder.bind(4, scratch.partial_v);
                encoder.bind(5, scratch.partial_ml);
                encoder.bind(6, tree_meta.unwrap_or(cfg.q));
                encoder.set_bytes(7, sp_pfx.as_bytes());
                encoder.dispatch_threadgroups(
                    prefix_kernel,
                    cfg.num_kv_heads * prefix_splits * prefix_q_blocks,
                    1,
                    prefix_threads,
                )?;
            }

            let v_tail =
                validate_relpos_paged_attention(cfg, total_splits as u32, tail_pps as u32)?;
            let sp_tail = make_split_params(
                v_tail.paged_params,
                0,
                prefix_splits,
                tail_splits,
                prefix_pages,
            );
            encoder.bind(0, cfg.q);
            encoder.bind(1, cfg.pool);
            encoder.bind(2, cfg.page_table);
            encoder.bind(3, v_tail.r_queries);
            encoder.bind(4, active_rel_proj_t.unwrap_or(v_tail.rel_proj));
            encoder.bind(5, v_tail.q_scale);
            encoder.bind(6, v_tail.r_scale);
            encoder.bind(7, v_tail.sinks);
            encoder.bind(8, v_tail.attn_gate);
            encoder.bind(9, scratch.partial_v);
            encoder.bind(10, scratch.partial_ml);
            encoder.bind(11, dst_out);
            if let Some(tm) = tree_meta {
                encoder.bind(12, tm);
                encoder.set_bytes(13, sp_tail.as_bytes());
            } else {
                encoder.set_bytes(12, sp_tail.as_bytes());
            }
            encoder.dispatch_threadgroups(
                full_kernel,
                cfg.num_kv_heads * tail_splits * q_blocks,
                1,
                threads_per_tg,
            )?;

            let red_params = patch_reduce_params(v_tail.base_params);
            encoder.bind(0, scratch.partial_v);
            encoder.bind(1, scratch.partial_ml);
            encoder.bind(2, v_tail.sinks);
            encoder.bind(3, v_tail.attn_gate);
            encoder.bind(4, dst_out);
            encoder.set_bytes(5, red_params.as_bytes());
            encoder.dispatch_threadgroups(
                ATTN_RELPOS_BF16_KV_REDUCE_KERNEL,
                cfg.num_q_heads,
                cfg.num_queries,
                32,
            )?;
        }
    }
    Ok(())
}

/// Multi-lane (`1..=8`) batched Apple10+ Metal 4 `bfloat` Split-KV GQA-shared `REL_T16` +
/// pure-prefix paged RelPos attention (`HD = 128`, `page_size == 32`, `rel_dim == 16`) with
/// optional direct zero-padded FP16 output (`out_f16`).
#[allow(clippy::too_many_arguments)]
pub fn encode_relpos_paged_attention_bf16_tensor_gqa_split_batched_opt(
    encoder: &Encoder<'_>,
    base_cfg: RelPosPagedAttentionLaunch<'_>,
    lanes: &[RelPosPagedLaneSlice<'_>],
    scratch: RelPosAttnSplitScratch<'_>,
    tree_meta: Option<&Buffer>,
    out_f16: Option<(&Buffer, usize)>,
    rel_proj_t: &Buffer,
) -> Result<(), GpuError> {
    if lanes.is_empty() || lanes.len() > 8 {
        return Err(GpuError::Encode(
            "batched BF16 tensor split attention requires 1..=8 lanes".into(),
        ));
    }
    if lanes.len() == 1 && lanes[0].row_offset == 0 && lanes[0].rows == base_cfg.num_queries {
        let l = lanes[0];
        let single_cfg = RelPosPagedAttentionLaunch {
            start_pos: l.start_pos,
            window_size: l.window_size,
            page_table: l.page_table,
            max_pages: l.max_pages,
            ..base_cfg
        };
        return encode_relpos_paged_attention_tensor_gqa_split_full_opt(
            encoder,
            single_cfg,
            scratch,
            tree_meta,
            Some(rel_proj_t),
            out_f16,
            None,
        );
    }
    check_paged_flash_hd128_invariants(base_cfg)?;
    if base_cfg.layout.page_size != 32 {
        return Err(GpuError::Encode(
            "batched BF16 tensor split attention requires page_size == 32".into(),
        ));
    }
    let n_rep = base_cfg
        .num_q_heads
        .checked_div(base_cfg.num_kv_heads)
        .unwrap_or(0);
    if !(1..=4).contains(&n_rep) {
        return Err(GpuError::Encode(
            "batched BF16 tensor split attention requires 1 <= GQA <= 4".into(),
        ));
    }
    if let Some((out_h, pad_align)) = out_f16 {
        let req_h = pad_align
            .max(base_cfg.num_queries)
            .checked_mul(base_cfg.num_q_heads * 128 * 2)
            .ok_or_else(|| GpuError::Encode("batched bf16 split out_f16 overflow".into()))?;
        check_buf_bytes(out_h, req_h, "batched bf16 split out_f16")?;
    }
    if let Some(tm) = tree_meta {
        let req_tm = lanes
            .len()
            .checked_mul(32 * 8)
            .ok_or_else(|| GpuError::Encode("batched bf16 tree_meta overflow".into()))?;
        check_buf_bytes(tm, req_tm, "batched bf16 tree_meta")?;
    }

    let mut max_lane_rows = 0usize;
    let mut max_total_pages = 1usize;
    let mut max_prefix_pages = 0usize;
    let mut max_tail_pages = 0usize;
    let mut all_global = true;
    let rel_extent = base_cfg
        .rel_pos
        .filter(|r| r.rel_dim > 0)
        .map(|r| r.rel_extent);
    let mut lane_meta = BatchedLaneMeta::zeroed();
    let mut lane_max_pages = BatchedLaneMaxPages::zeroed();
    for (idx, l) in lanes.iter().enumerate() {
        if l.rows == 0 || l.rows > 32 || l.row_offset.saturating_add(l.rows) > base_cfg.num_queries
        {
            return Err(GpuError::Encode(
                "invalid lane bounds for batched BF16 tensor split attention".into(),
            ));
        }
        max_lane_rows = max_lane_rows.max(l.rows);
        let k_end = l.start_pos + l.rows;
        let tg_k_start = match l.window_size {
            Some(w) if l.start_pos + 1 > w => l.start_pos + 1 - w,
            _ => 0,
        };
        let pg_start = tg_k_start / 32;
        let pg_end = k_end.div_ceil(32).min(l.max_pages);
        max_total_pages = max_total_pages.max(pg_end.saturating_sub(pg_start).max(1));
        if l.window_size.is_some() {
            all_global = false;
        } else {
            let pfx = relpos_bf16_safe_prefix_end_pages(l.start_pos, rel_extent, l.max_pages);
            max_prefix_pages = max_prefix_pages.max(pfx);
            max_tail_pages = max_tail_pages.max(pg_end.saturating_sub(pfx));
        }
        lane_meta.lanes[idx] = [
            l.row_offset as u32,
            l.rows as u32,
            l.start_pos as u32,
            l.window_size.unwrap_or(0) as u32,
        ];
        lane_max_pages.max_pages[idx] = l.max_pages as u32;
    }
    let lane_meta_bytes = lane_meta.as_bytes_for(lanes.len());
    let lane_max_pages_bytes = lane_max_pages.as_bytes_for(lanes.len());

    let max_flat_rows = max_lane_rows.saturating_mul(n_rep);
    let use_bq64 = max_flat_rows > RELPOS_BF16_SPLIT_NARROW_ROWS;
    let bq_rows = if use_bq64 {
        RELPOS_BF16_SPLIT_WIDE_ROWS
    } else {
        RELPOS_BF16_SPLIT_NARROW_ROWS
    };
    let threads_per_tg = if use_bq64 { 128usize } else { 64usize };
    let max_q_blocks = max_flat_rows.div_ceil(bq_rows).max(1);

    let full_b8_kernel = match (use_bq64, tree_meta.is_some()) {
        (true, true) => ATTN_RELPOS_PAGED_TREE_BF16_TENSOR_GQA64_SPLIT_B8_T16_HD128_KERNEL,
        (true, false) => ATTN_RELPOS_PAGED_BF16_TENSOR_GQA64_SPLIT_B8_T16_HD128_KERNEL,
        (false, true) => ATTN_RELPOS_PAGED_TREE_BF16_TENSOR_GQA_SPLIT_B8_T16_HD128_KERNEL,
        (false, false) => ATTN_RELPOS_PAGED_BF16_TENSOR_GQA_SPLIT_B8_T16_HD128_KERNEL,
    };
    let prefix_b8_kernel = if use_bq64 {
        ATTN_RELPOS_PAGED_BF16_TENSOR_GQA64_SPLIT_PREFIX_B8_HD128_KERNEL
    } else {
        ATTN_RELPOS_PAGED_BF16_TENSOR_GQA_SPLIT_PREFIX_B8_HD128_KERNEL
    };
    let allow_prefix_split = all_global
        && encoder
            .device()
            .max_threads_per_threadgroup(prefix_b8_kernel)
            .is_some();

    let plan = choose_relpos_bf16_tensor_split_plan(
        base_cfg.num_kv_heads * lanes.len(),
        max_q_blocks,
        max_total_pages,
        if all_global { max_prefix_pages } else { 0 },
        if all_global { max_tail_pages } else { 0 },
        base_cfg.num_queries,
        scratch.max_slots_per_head,
        use_bq64,
        allow_prefix_split,
    );

    let total_splits = match plan {
        RelPosBf16SplitPlan::Unified { splits, .. } => splits,
        RelPosBf16SplitPlan::PrefixTail {
            prefix_splits,
            tail_splits,
            ..
        } => prefix_splits + tail_splits,
    };

    let total_slots = base_cfg
        .num_queries
        .checked_mul(total_splits)
        .ok_or_else(|| GpuError::Encode("batched bf16 split slot count overflow".into()))?;
    if total_splits > 1 {
        let pv_bytes = checked_f32_bytes(total_slots, base_cfg.num_q_heads * 128, "partial_v")?;
        let ml_bytes = checked_f32_bytes(total_slots, base_cfg.num_q_heads * 2, "partial_ml")?;
        check_buf_bytes(scratch.partial_v, pv_bytes, "partial_v")?;
        check_buf_bytes(scratch.partial_ml, ml_bytes, "partial_ml")?;
    }

    let out_f16_flag = if out_f16.is_some() {
        RELPOS_BF16_SPLIT_FLAG_OUT_F16
    } else {
        0u32
    };
    let dst_out = out_f16.map_or(base_cfg.out, |(b, _)| b);
    let pad_align_u32 = out_f16.map_or(0u32, |(_, pa)| pa as u32);

    let make_b8_params = |mut paged: RelPosPagedAttnParams,
                          flags_or: u32,
                          split_offset: usize,
                          local_splits: usize,
                          pfx_end: usize| {
        paged.flags |= flags_or;
        let split_range = ((local_splits as u32) << 16) | ((split_offset as u32) & 0xFFFF);
        let split =
            RelPosTensorPagedSplitAttnParams::from_paged(paged, split_range, pfx_end as u32);
        RelPosTensorPagedSplitBatchedParams::from_split(
            split,
            lanes.len() as u32,
            max_q_blocks as u32,
        )
    };

    let patch_reduce_params = |mut base: RelPosAttnParams| {
        if out_f16_flag != 0 {
            base.flags |= out_f16_flag;
            base.pad1 = pad_align_u32;
        }
        base
    };

    let fb_pt = lanes[0].page_table;
    match plan {
        RelPosBf16SplitPlan::Unified {
            splits,
            pages_per_split,
        } => {
            let v =
                validate_relpos_paged_attention(base_cfg, splits as u32, pages_per_split as u32)?;
            let bp = make_b8_params(
                v.paged_params,
                if splits == 1 { out_f16_flag } else { 0 },
                0,
                splits,
                if splits == 1 && out_f16.is_some() {
                    pad_align_u32 as usize
                } else {
                    0
                },
            );
            encoder.bind(0, base_cfg.q);
            encoder.bind(1, base_cfg.pool);
            encoder.bind(2, v.r_queries);
            encoder.bind(3, rel_proj_t);
            encoder.bind(4, v.q_scale);
            encoder.bind(5, v.r_scale);
            encoder.bind(6, v.sinks);
            encoder.bind(7, v.attn_gate);
            encoder.bind(8, scratch.partial_v);
            encoder.bind(9, scratch.partial_ml);
            encoder.bind(10, dst_out);
            for idx in 0..8 {
                encoder.bind(11 + idx, lanes.get(idx).map_or(fb_pt, |l| l.page_table));
            }
            if let Some(tm) = tree_meta {
                encoder.bind(19, tm);
                encoder.set_bytes(20, bp.as_bytes());
                encoder.set_bytes(21, lane_meta_bytes);
                encoder.set_bytes(22, lane_max_pages_bytes);
            } else {
                encoder.set_bytes(19, bp.as_bytes());
                encoder.set_bytes(20, lane_meta_bytes);
                encoder.set_bytes(21, lane_max_pages_bytes);
            }
            encoder.dispatch_threadgroups(
                full_b8_kernel,
                base_cfg.num_kv_heads * splits * max_q_blocks,
                lanes.len(),
                threads_per_tg,
            )?;
            if splits > 1 {
                let red_params = patch_reduce_params(v.base_params);
                encoder.bind(0, scratch.partial_v);
                encoder.bind(1, scratch.partial_ml);
                encoder.bind(2, v.sinks);
                encoder.bind(3, v.attn_gate);
                encoder.bind(4, dst_out);
                encoder.set_bytes(5, red_params.as_bytes());
                encoder.dispatch_threadgroups(
                    ATTN_RELPOS_BF16_KV_REDUCE_KERNEL,
                    base_cfg.num_q_heads,
                    base_cfg.num_queries,
                    32,
                )?;
            }
        }
        RelPosBf16SplitPlan::PrefixTail {
            prefix_splits,
            prefix_pps,
            tail_splits,
            tail_pps,
        } => {
            let v_pfx =
                validate_relpos_paged_attention(base_cfg, total_splits as u32, prefix_pps as u32)?;
            let pfx_flags = if tree_meta.is_some() {
                RELPOS_BF16_SPLIT_FLAG_TREE_META
            } else {
                0
            };
            let bp_pfx = make_b8_params(v_pfx.paged_params, pfx_flags, 0, prefix_splits, 0);
            encoder.bind(0, base_cfg.q);
            encoder.bind(1, base_cfg.pool);
            encoder.bind(2, v_pfx.q_scale);
            encoder.bind(3, scratch.partial_v);
            encoder.bind(4, scratch.partial_ml);
            for idx in 0..8 {
                encoder.bind(5 + idx, lanes.get(idx).map_or(fb_pt, |l| l.page_table));
            }
            encoder.bind(13, tree_meta.unwrap_or(base_cfg.q));
            encoder.set_bytes(14, bp_pfx.as_bytes());
            encoder.set_bytes(15, lane_meta_bytes);
            encoder.set_bytes(16, lane_max_pages_bytes);
            encoder.dispatch_threadgroups(
                prefix_b8_kernel,
                base_cfg.num_kv_heads * prefix_splits * max_q_blocks,
                lanes.len(),
                threads_per_tg,
            )?;

            let v_tail =
                validate_relpos_paged_attention(base_cfg, total_splits as u32, tail_pps as u32)?;
            let bp_tail = make_b8_params(v_tail.paged_params, 0, prefix_splits, tail_splits, 0);
            encoder.bind(0, base_cfg.q);
            encoder.bind(1, base_cfg.pool);
            encoder.bind(2, v_tail.r_queries);
            encoder.bind(3, rel_proj_t);
            encoder.bind(4, v_tail.q_scale);
            encoder.bind(5, v_tail.r_scale);
            encoder.bind(6, v_tail.sinks);
            encoder.bind(7, v_tail.attn_gate);
            encoder.bind(8, scratch.partial_v);
            encoder.bind(9, scratch.partial_ml);
            encoder.bind(10, dst_out);
            for idx in 0..8 {
                encoder.bind(11 + idx, lanes.get(idx).map_or(fb_pt, |l| l.page_table));
            }
            if let Some(tm) = tree_meta {
                encoder.bind(19, tm);
                encoder.set_bytes(20, bp_tail.as_bytes());
                encoder.set_bytes(21, lane_meta_bytes);
                encoder.set_bytes(22, lane_max_pages_bytes);
            } else {
                encoder.set_bytes(19, bp_tail.as_bytes());
                encoder.set_bytes(20, lane_meta_bytes);
                encoder.set_bytes(21, lane_max_pages_bytes);
            }
            encoder.dispatch_threadgroups(
                full_b8_kernel,
                base_cfg.num_kv_heads * tail_splits * max_q_blocks,
                lanes.len(),
                threads_per_tg,
            )?;

            let red_params = patch_reduce_params(v_tail.base_params);
            encoder.bind(0, scratch.partial_v);
            encoder.bind(1, scratch.partial_ml);
            encoder.bind(2, v_tail.sinks);
            encoder.bind(3, v_tail.attn_gate);
            encoder.bind(4, dst_out);
            encoder.set_bytes(5, red_params.as_bytes());
            encoder.dispatch_threadgroups(
                ATTN_RELPOS_BF16_KV_REDUCE_KERNEL,
                base_cfg.num_q_heads,
                base_cfg.num_queries,
                32,
            )?;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::nn::loop_ops::{
        encode_moe_bucketed_gemm, encode_moe_route_topk, required_loop_ops_kernels, MoeScoringKind,
    };
    use std::time::Instant;

    fn prng_f32(len: usize, mut state: u64, scale: f32) -> Vec<f32> {
        let mut out = Vec::with_capacity(len);
        for _ in 0..len {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            let u = ((state >> 40) as f32) * (1.0 / ((1u32 << 24) as f32));
            out.push((u * 2.0 - 1.0) * scale);
        }
        out
    }

    fn f32_to_bf16_bits(v: f32) -> u16 {
        let b = v.to_bits();
        let lsb = (b >> 16) & 1;
        b.wrapping_add(0x7FFF + lsb).wrapping_shr(16) as u16
    }

    fn bf16_bits_to_f32(bits: u16) -> f32 {
        f32::from_bits(u32::from(bits) << 16)
    }

    fn f32_bytes(xs: &[f32]) -> Vec<u8> {
        let mut b = Vec::with_capacity(xs.len() * 4);
        for &x in xs {
            b.extend_from_slice(&x.to_le_bytes());
        }
        b
    }

    fn u16_bytes(xs: &[u16]) -> Vec<u8> {
        let mut b = Vec::with_capacity(xs.len() * 2);
        for &x in xs {
            b.extend_from_slice(&x.to_le_bytes());
        }
        b
    }

    fn u32_bytes(xs: &[u32]) -> Vec<u8> {
        let mut b = Vec::with_capacity(xs.len() * 4);
        for &x in xs {
            b.extend_from_slice(&x.to_le_bytes());
        }
        b
    }

    fn make_q4_weights(
        device: &Device,
        rows: usize,
        in_f: usize,
        mut seed: u64,
        scale_amp: f32,
    ) -> (Buffer, Buffer, Buffer, Vec<f64>) {
        let groups = in_f / 64;
        let mut packed = Vec::with_capacity(rows * groups * 8);
        let mut scales = Vec::with_capacity(rows * groups);
        let mut biases = Vec::with_capacity(rows * groups);
        let mut deq = vec![0.0f64; rows * in_f];

        for r in 0..rows {
            for g in 0..groups {
                seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
                let sc_f = (((seed >> 40) as f32) / ((1u32 << 24) as f32) * 0.8 + 0.2) * scale_amp;
                let sc_b = f32_to_bf16_bits(sc_f);
                let sc = bf16_bits_to_f32(sc_b);
                let bi_b = f32_to_bf16_bits(-7.5 * sc);
                let bi = bf16_bits_to_f32(bi_b);
                scales.push(sc_b);
                biases.push(bi_b);

                for w in 0..8 {
                    seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
                    let word = (seed >> 32) as u32;
                    packed.push(word);
                    for nib in 0..8 {
                        let q = ((word >> (nib * 4)) & 0xF) as f32;
                        deq[r * in_f + g * 64 + w * 8 + nib] =
                            f64::from(sc) * f64::from(q) + f64::from(bi);
                    }
                }
            }
        }
        (
            device.buffer_from_bytes(&u32_bytes(&packed)).unwrap(),
            device.buffer_from_bytes(&u16_bytes(&scales)).unwrap(),
            device.buffer_from_bytes(&u16_bytes(&biases)).unwrap(),
            deq,
        )
    }

    fn situ_f64(gate: f64, up: f64, gate_cap: f64, up_cap: f64) -> f64 {
        let sig = 1.0 / (1.0 + (-gate).exp());
        let gt = (gate / gate_cap).tanh();
        let ut = (up / up_cap).tanh();
        (gate_cap * gt * sig) * (up_cap * ut)
    }

    #[test]
    fn moe_q4_4bucket_fp16_and_w4a8_match_fp64_reference_and_reject_perturbation() {
        let kernels = required_loop_ops_kernels();
        let Ok(device) = Device::open(&kernels) else {
            return;
        };
        if !device.supports_moe_tensor_gemm() {
            return;
        }

        // Exercise all 4 buckets (`m128` >72, `m64` 33..64, `m32` 17..32, `m16` 1..16) + 0-token experts!
        let t = 96usize;
        let num_experts = 8usize;
        let top_k = 2usize;
        let d = 128usize;
        let inter = 128usize;
        let gate_cap = 4.0f32;
        let up_cap = 25.0f32;
        let act = MoeActivationKind::Situ {
            gate_softcap: gate_cap,
            up_softcap: up_cap,
        };

        let ws = MoeGroupedWorkspace::allocate(&device, t, num_experts, top_k, d, inter).unwrap();
        let scratch = MoeTensorPrefillScratch::allocate(&device, t, top_k, d).unwrap();

        // Deterministic routing counts across 8 experts (total = 192 assignments):
        // e0 = 84 (`m128`), e1 = 44 (`m64`), e2 = 24 (`m32`), e3 = 12 (`m16`),
        // e4 = 18 (`m32`), e5 = 10 (`m16`), e6 = 0, e7 = 0!
        let mut route_logits = vec![-30.0f32; t * num_experts];
        for tok in 0..t {
            let e_primary = if tok < 84 { 0usize } else { 3usize };
            let e_secondary = if tok < 44 {
                1usize
            } else if tok < 68 {
                2usize
            } else if tok < 86 {
                4usize
            } else {
                5usize
            };
            route_logits[tok * num_experts + e_primary] = 2.0;
            route_logits[tok * num_experts + e_secondary] = 1.0;
        }
        let route_buf = device.buffer_from_bytes(&f32_bytes(&route_logits)).unwrap();
        let enc = device.encode().unwrap();
        encode_moe_route_topk(
            &enc,
            &route_buf,
            None,
            &ws.topk_ids,
            &ws.topk_weights,
            t,
            num_experts,
            top_k,
            MoeScoringKind::Sigmoid,
            1.0,
            true,
        )
        .unwrap();
        enc.finish().unwrap();

        let raw_ids = ws.topk_ids.read_bytes();
        let topk_ids: Vec<u32> = raw_ids
            .as_chunks::<4>()
            .0
            .iter()
            .take(t * top_k)
            .copied()
            .map(u32::from_le_bytes)
            .collect();
        let topk_weights = ws.topk_weights.read_f32().unwrap();

        let x = prng_f32(t * d, 0x5150, 0.6);
        let x_buf = device.buffer_from_bytes(&f32_bytes(&x)).unwrap();
        let (w13_p, w13_s, w13_b, w13_deq) =
            make_q4_weights(&device, num_experts * 2 * inter, d, 0xA11CE, 0.025);
        let (w2_p, w2_s, w2_b, w2_deq) =
            make_q4_weights(&device, num_experts * d, inter, 0xB0B00, 0.025);
        let w13 = MoeExpertWeights::Affine {
            bits: 4,
            packed: &w13_p,
            scales: &w13_s,
            biases: &w13_b,
        };
        let w2 = MoeExpertWeights::Affine {
            bits: 4,
            packed: &w2_p,
            scales: &w2_s,
            biases: &w2_b,
        };

        // Exact FP64 CPU reference:
        let mut ref_out = vec![0.0f32; t * d];
        for tok in 0..t {
            let mut sum_d = vec![0.0f64; d];
            for slot in 0..top_k {
                let eid = topk_ids[tok * top_k + slot] as usize;
                let rw = f64::from(topk_weights[tok * top_k + slot]);
                let mut inter_v = vec![0.0f64; inter];
                for (ic, dst_iv) in inter_v.iter_mut().enumerate() {
                    let g_row = (eid * 2 * inter + 2 * ic) * d;
                    let u_row = (eid * 2 * inter + 2 * ic + 1) * d;
                    let mut g_acc = 0.0f64;
                    let mut u_acc = 0.0f64;
                    for k in 0..d {
                        let xv = f64::from(x[tok * d + k]);
                        g_acc += xv * w13_deq[g_row + k];
                        u_acc += xv * w13_deq[u_row + k];
                    }
                    *dst_iv = situ_f64(g_acc, u_acc, f64::from(gate_cap), f64::from(up_cap));
                }
                for (oc, dst_sd) in sum_d.iter_mut().enumerate() {
                    let w2_row = (eid * d + oc) * inter;
                    let mut y_acc = 0.0f64;
                    for (ic, &iv) in inter_v.iter().enumerate() {
                        y_acc += iv * w2_deq[w2_row + ic];
                    }
                    *dst_sd += rw * y_acc;
                }
            }
            for (oc, &sd) in sum_d.iter().enumerate() {
                ref_out[tok * d + oc] = sd as f32;
            }
        }

        let out_fp16 = device.buffer(t * d * 4).unwrap();
        let out_w4a8 = device.buffer(t * d * 4).unwrap();

        let enc = device.encode().unwrap();
        encode_moe_bucketed_gemm_tensor(
            &enc,
            &x_buf,
            w13,
            w2,
            &ws,
            &scratch,
            &out_fp16,
            t,
            num_experts,
            top_k,
            d,
            inter,
            act,
        )
        .unwrap();
        enc.finish().unwrap();

        // Confirm all 4 buckets (`m128, m64, m32, m16`) were exercised!
        let ind128 = scratch.indirect_args_128.read_bytes();
        let t128 = u32::from_le_bytes(ind128[4..8].try_into().unwrap());
        let ind = ws.indirect_args.read_bytes();
        let t64 = u32::from_le_bytes(ind[4..8].try_into().unwrap());
        let t32 = u32::from_le_bytes(ind[16..20].try_into().unwrap());
        let t16 = u32::from_le_bytes(ind[28..32].try_into().unwrap());
        assert_eq!(
            (t128, t64, t32, t16),
            (1, 1, 2, 2),
            "expected (1, 1, 2, 2) across (m128, m64, m32, m16)"
        );

        let enc = device.encode().unwrap();
        encode_moe_bucketed_gemm_tensor_w4a8(
            &enc,
            &x_buf,
            w13,
            w2,
            &ws,
            &scratch,
            &out_w4a8,
            t,
            num_experts,
            top_k,
            d,
            inter,
            act,
        )
        .unwrap();
        enc.finish().unwrap();

        let got_fp16 = out_fp16.read_f32().unwrap();
        let got_w4a8 = out_w4a8.read_f32().unwrap();
        let max_ref = ref_out.iter().fold(0.0f32, |m, v| m.max(v.abs())).max(1.0);

        let err_fp16 = got_fp16
            .iter()
            .zip(&ref_out)
            .fold(0.0f32, |m, (a, b)| m.max((a - b).abs()))
            / max_ref;
        let err_w4a8 = got_w4a8
            .iter()
            .zip(&ref_out)
            .fold(0.0f32, |m, (a, b)| m.max((a - b).abs()))
            / max_ref;
        eprintln!(
            "[PARITY] 4-bucket MoE vs FP64 ref: fp16_scaled_err={err_fp16:.6e}, w4a8_scaled_err={err_w4a8:.6e}"
        );
        assert!(
            err_fp16 < 3.0e-3,
            "FP16 4-bucket MoE exceeded FP64 tolerance: {err_fp16}"
        );
        assert!(
            err_w4a8 < 1.5e-2,
            "W4A8 4-bucket MoE exceeded FP64 tolerance: {err_w4a8}"
        );

        // Negative controls:
        let bad_err = {
            let mut bad = got_w4a8.clone();
            bad[17] += 0.5 * max_ref;
            bad.iter()
                .zip(&ref_out)
                .fold(0.0f32, |m, (a, b)| m.max((a - b).abs()))
                / max_ref
        };
        assert!(
            bad_err >= 1.5e-2,
            "negative control must reject perturbed output"
        );

        // W4A8 encoder must reject non-Q4 weights:
        let w5 = MoeExpertWeights::Affine {
            bits: 5,
            packed: &w13_p,
            scales: &w13_s,
            biases: &w13_b,
        };
        let enc = device.encode().unwrap();
        assert!(encode_moe_bucketed_gemm_tensor_w4a8(
            &enc,
            &x_buf,
            w5,
            w2,
            &ws,
            &scratch,
            &out_w4a8,
            t,
            num_experts,
            top_k,
            d,
            inter,
            act,
        )
        .is_err());
        enc.finish().unwrap();

        // Microbenchmark at E=128, top_k=8, T=512, D=2304, I=1024 when running in release mode:
        if !cfg!(debug_assertions) {
            let bt = 512usize;
            let be = 128usize;
            let bk = 8usize;
            let bd = 2304usize;
            let bi = 1024usize;
            let bws = MoeGroupedWorkspace::allocate(&device, bt, be, bk, bd, bi).unwrap();
            let bscratch =
                MoeTensorPrefillScratch::allocate_with_inter(&device, bt, bk, bd, bi).unwrap();
            let mut logits = prng_f32(bt * be, 0x7777, 1.0);
            for tok in 0..bt {
                for e in 0..be {
                    logits[tok * be + e] += if e < 16 {
                        0.55
                    } else if e < 80 {
                        0.15
                    } else if e < 120 {
                        -0.15
                    } else {
                        -3.0
                    };
                }
            }
            let lbuf = device.buffer_from_bytes(&f32_bytes(&logits)).unwrap();
            let enc = device.encode().unwrap();
            encode_moe_route_topk(
                &enc,
                &lbuf,
                None,
                &bws.topk_ids,
                &bws.topk_weights,
                bt,
                be,
                bk,
                MoeScoringKind::Sigmoid,
                2.5,
                true,
            )
            .unwrap();
            enc.finish().unwrap();

            let bx = device
                .buffer_from_bytes(&f32_bytes(&prng_f32(bt * bd, 0x8888, 0.45)))
                .unwrap();
            let bw13_p = device.buffer(be * 2 * bi * (bd / 64) * 32).unwrap();
            let bw13_s = device.buffer(be * 2 * bi * (bd / 64) * 2).unwrap();
            let bw13_b = device.buffer(be * 2 * bi * (bd / 64) * 2).unwrap();
            let bw2_p = device.buffer(be * bd * (bi / 64) * 32).unwrap();
            let bw2_s = device.buffer(be * bd * (bi / 64) * 2).unwrap();
            let bw2_b = device.buffer(be * bd * (bi / 64) * 2).unwrap();
            let bw13 = MoeExpertWeights::Affine {
                bits: 4,
                packed: &bw13_p,
                scales: &bw13_s,
                biases: &bw13_b,
            };
            let bw2 = MoeExpertWeights::Affine {
                bits: 4,
                packed: &bw2_p,
                scales: &bw2_s,
                biases: &bw2_b,
            };
            let bout = device.buffer(bt * bd * 4).unwrap();

            for _ in 0..2 {
                let enc = device.encode().unwrap();
                encode_moe_bucketed_gemm(&enc, &bx, bw13, bw2, &bws, &bout, bt, act).unwrap();
                encode_moe_bucketed_gemm_tensor(
                    &enc, &bx, bw13, bw2, &bws, &bscratch, &bout, bt, be, bk, bd, bi, act,
                )
                .unwrap();
                encode_moe_bucketed_gemm_tensor_w4a8(
                    &enc, &bx, bw13, bw2, &bws, &bscratch, &bout, bt, be, bk, bd, bi, act,
                )
                .unwrap();
                enc.finish().unwrap();
            }

            let iters = 10;
            let t0 = Instant::now();
            let enc = device.encode().unwrap();
            for _ in 0..iters {
                encode_moe_bucketed_gemm_tensor(
                    &enc, &bx, bw13, bw2, &bws, &bscratch, &bout, bt, be, bk, bd, bi, act,
                )
                .unwrap();
            }
            enc.finish().unwrap();
            let fp16_ms = t0.elapsed().as_secs_f64() * 1e3 / iters as f64;

            let t1 = Instant::now();
            let enc = device.encode().unwrap();
            for _ in 0..iters {
                encode_moe_bucketed_gemm_tensor_w4a8(
                    &enc, &bx, bw13, bw2, &bws, &bscratch, &bout, bt, be, bk, bd, bi, act,
                )
                .unwrap();
            }
            enc.finish().unwrap();
            let w4a8_ms = t1.elapsed().as_secs_f64() * 1e3 / iters as f64;

            eprintln!(
                "[MEASURED] MoE Q4G64 (T=512, D=2304, I=1024, E=128, k=8): fp16_4b={fp16_ms:.3} ms/L ({:.1} ms/48L) | w4a8_4b={w4a8_ms:.3} ms/L ({:.1} ms/48L)",
                fp16_ms * 48.0,
                w4a8_ms * 48.0,
            );
        }
    }

    #[test]
    fn q6_tensor_m32_m64_m128_and_split5_match_fp64_reference_and_reject_unaligned_split() {
        let kernels = required_loop_ops_kernels();
        let Ok(device) = Device::open(&kernels) else {
            return;
        };
        if !device.supports_q6_tensor_matmul() {
            return;
        }

        let in_f = 192usize;
        let widths = [128usize, 64, 128, 64, 64]; // total_out = 448 (7 tiles of 64)
        let total_out: usize = widths.iter().sum();
        let groups = in_f / 64;
        let mut seed = 0x6060_1234_5678_9ABCu64;
        let mut packed = Vec::with_capacity(total_out * groups * 12);
        let mut scales = Vec::with_capacity(total_out * groups);
        let mut biases = Vec::with_capacity(total_out * groups);
        let mut deq = vec![0.0f64; total_out * in_f];

        for row in 0..total_out {
            for g in 0..groups {
                seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
                let sc_b = f32_to_bf16_bits(
                    (((seed >> 40) as f32) / ((1u32 << 24) as f32) * 0.6 + 0.1) * 0.02,
                );
                let sc = bf16_bits_to_f32(sc_b);
                let bi_b = f32_to_bf16_bits(-31.5 * sc);
                let bi = bf16_bits_to_f32(bi_b);
                scales.push(sc_b);
                biases.push(bi_b);

                // Pack 64 6-bit values (4 chunks of 16 values = 3 u32s each -> 12 u32s/group):
                for sub in 0..4 {
                    let mut qs = [0u32; 16];
                    for q in &mut qs {
                        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
                        *q = ((seed >> 58) as u32) & 0x3F;
                    }
                    let pack4 = |i: usize| -> u32 {
                        qs[i] | (qs[i + 1] << 6) | (qs[i + 2] << 12) | (qs[i + 3] << 18)
                    };
                    let c0 = pack4(0);
                    let c1 = pack4(4);
                    let c2 = pack4(8);
                    let c3 = pack4(12);
                    let u0 = c0 | (c1 << 24);
                    let u1 = (c1 >> 8) | (c2 << 16);
                    let u2 = (c2 >> 16) | (c3 << 8);
                    packed.extend_from_slice(&[u0, u1, u2]);
                    for (k_sub, &qv) in qs.iter().enumerate() {
                        deq[row * in_f + g * 64 + sub * 16 + k_sub] =
                            f64::from(sc) * f64::from(qv) + f64::from(bi);
                    }
                }
            }
        }

        let p_buf = device.buffer_from_bytes(&u32_bytes(&packed)).unwrap();
        let s_buf = device.buffer_from_bytes(&u16_bytes(&scales)).unwrap();
        let b_buf = device.buffer_from_bytes(&u16_bytes(&biases)).unwrap();

        for &rows in &[20usize, 48, 160] {
            let x = prng_f32(rows * in_f, 0x7700 + rows as u64, 0.7);
            let x_buf = device.buffer_from_bytes(&f32_bytes(&x)).unwrap();
            let padded_rows = crate::nn::q4_tensor_padded_rows(rows);
            let x_half = device.buffer(padded_rows * in_f * 2).unwrap();
            let out_full = device.buffer(rows * total_out * 4).unwrap();
            let s0 = device.buffer(rows * widths[0] * 4).unwrap();
            let s1 = device.buffer(rows * widths[1] * 4).unwrap();
            let s2 = device.buffer(rows * widths[2] * 4).unwrap();
            let s3 = device.buffer(rows * widths[3] * 4).unwrap();
            let s4 = device.buffer(rows * widths[4] * 4).unwrap();

            let shape = TensorMatmulShape::new(rows, total_out, in_f).unwrap();
            let enc = device.encode().unwrap();
            crate::nn::encode_q6_matmul_tensor(
                &enc, shape, &x_buf, &x_half, &p_buf, &s_buf, &b_buf, &out_full,
            )
            .unwrap();
            crate::nn::encode_q6_matmul_tensor_split5_f16(
                &enc,
                shape,
                &x_half,
                &p_buf,
                &s_buf,
                &b_buf,
                &[
                    (&s0, widths[0]),
                    (&s1, widths[1]),
                    (&s2, widths[2]),
                    (&s3, widths[3]),
                    (&s4, widths[4]),
                ],
            )
            .unwrap();
            enc.finish().unwrap();

            let full_v = out_full.read_f32().unwrap();
            let split_vs = [
                s0.read_f32().unwrap(),
                s1.read_f32().unwrap(),
                s2.read_f32().unwrap(),
                s3.read_f32().unwrap(),
                s4.read_f32().unwrap(),
            ];

            let mut max_abs = 0.0f32;
            let mut max_ref = 1.0f32;
            for r in 0..rows {
                let mut col_cursor = 0usize;
                for (si, &w) in widths.iter().enumerate() {
                    for c in 0..w {
                        let oc = col_cursor + c;
                        // 0-ULP bit-exact parity between `q6_matmul_tensor` and `q6_matmul_tensor_split5`:
                        assert_eq!(
                            split_vs[si][r * w + c].to_bits(),
                            full_v[r * total_out + oc].to_bits(),
                            "split5 diverged from full Q6 tensor at rows={rows}, r={r}, oc={oc}"
                        );
                        let mut acc = 0.0f64;
                        for k in 0..in_f {
                            acc += f64::from(x[r * in_f + k]) * deq[oc * in_f + k];
                        }
                        let ref_f = acc as f32;
                        max_ref = max_ref.max(ref_f.abs());
                        max_abs = max_abs.max((full_v[r * total_out + oc] - ref_f).abs());
                    }
                    col_cursor += w;
                }
            }
            assert!(
                max_abs / max_ref < 2.0e-3,
                "Q6 tensor rows={rows} scaled error too high: {}",
                max_abs / max_ref
            );

            // Verify zero-SRAM `2 x 2` SG (`rows = 20`, `128` threads) `*_f16_fast` paths + negative control:
            if rows == 20 {
                let out_fast = device.buffer(rows * total_out * 4).unwrap();
                let sf0 = device.buffer(rows * widths[0] * 4).unwrap();
                let sf1 = device.buffer(rows * widths[1] * 4).unwrap();
                let sf2 = device.buffer(rows * widths[2] * 4).unwrap();
                let sf3 = device.buffer(rows * widths[3] * 4).unwrap();
                let sf4 = device.buffer(rows * widths[4] * 4).unwrap();
                let enc = device.encode().unwrap();
                crate::nn::moe::encode_q6_matmul_tensor_f16_fast(
                    &enc, shape, &x_half, &p_buf, &s_buf, &b_buf, &out_fast,
                )
                .unwrap();
                crate::nn::moe::encode_q6_matmul_tensor_split5_f16_fast(
                    &enc,
                    shape,
                    &x_half,
                    &p_buf,
                    &s_buf,
                    &b_buf,
                    &[
                        (&sf0, widths[0]),
                        (&sf1, widths[1]),
                        (&sf2, widths[2]),
                        (&sf3, widths[3]),
                        (&sf4, widths[4]),
                    ],
                )
                .unwrap();
                let bad_buf = device.buffer(rows * 32 * 4).unwrap();
                assert!(crate::nn::encode_q6_matmul_tensor_split5_f16(
                    &enc,
                    shape,
                    &x_half,
                    &p_buf,
                    &s_buf,
                    &b_buf,
                    &[(&bad_buf, 32), (&s0, total_out - 32)],
                )
                .is_err());
                assert!(crate::nn::moe::encode_q6_matmul_tensor_split5_f16_fast(
                    &enc,
                    shape,
                    &x_half,
                    &p_buf,
                    &s_buf,
                    &b_buf,
                    &[(&bad_buf, 32), (&sf0, total_out - 32)],
                )
                .is_err());
                enc.finish().unwrap();

                let fast_v = out_fast.read_f32().unwrap();
                let fast_splits = [
                    sf0.read_f32().unwrap(),
                    sf1.read_f32().unwrap(),
                    sf2.read_f32().unwrap(),
                    sf3.read_f32().unwrap(),
                    sf4.read_f32().unwrap(),
                ];
                let mut fast_max_abs = 0.0f32;
                for r in 0..rows {
                    let mut col_cursor = 0usize;
                    for (si, &w) in widths.iter().enumerate() {
                        for c in 0..w {
                            let oc = col_cursor + c;
                            assert_eq!(
                                fast_splits[si][r * w + c].to_bits(),
                                fast_v[r * total_out + oc].to_bits(),
                                "split5_f16_fast diverged from f16_fast at rows={rows}, r={r}, oc={oc}"
                            );
                            fast_max_abs = fast_max_abs.max(
                                (fast_v[r * total_out + oc] - full_v[r * total_out + oc]).abs(),
                            );
                        }
                        col_cursor += w;
                    }
                }
                assert!(
                    fast_max_abs / max_ref < 2.0e-3,
                    "Q6 sg_tensor_m32 rows={rows} scaled diff vs TG tensor too high: {}",
                    fast_max_abs / max_ref
                );
            }

            // Also verify W6A8 (`q6_matmul_tensor_w6a8` + `q6_matmul_tensor_w6a8_split5`) across
            // both partial (`rows = 48`) and multi-tile (`rows = 160`) grids against FP64 reference!
            if rows >= 48 {
                let x_codes = device.buffer(w4a8_codes_bytes(rows, in_f)).unwrap();
                let x_scales = device.buffer(w4a8_scales_bytes(rows, in_f)).unwrap();
                let out_w6a8 = device.buffer(rows * total_out * 4).unwrap();
                let w0 = device.buffer(rows * widths[0] * 4).unwrap();
                let w1 = device.buffer(rows * widths[1] * 4).unwrap();
                let w2 = device.buffer(rows * widths[2] * 4).unwrap();
                let w3 = device.buffer(rows * widths[3] * 4).unwrap();
                let w4 = device.buffer(rows * widths[4] * 4).unwrap();

                let enc = device.encode().unwrap();
                encode_f32_to_i8_g64(&enc, rows, in_f, &x_buf, &x_codes, &x_scales).unwrap();
                crate::nn::encode_q6_matmul_tensor_w6a8_i8(
                    &enc, shape, &x_codes, &x_scales, &p_buf, &s_buf, &b_buf, &out_w6a8,
                )
                .unwrap();
                crate::nn::encode_q6_matmul_tensor_w6a8_split5_i8(
                    &enc,
                    shape,
                    &x_codes,
                    &x_scales,
                    &p_buf,
                    &s_buf,
                    &b_buf,
                    &[
                        (&w0, widths[0]),
                        (&w1, widths[1]),
                        (&w2, widths[2]),
                        (&w3, widths[3]),
                        (&w4, widths[4]),
                    ],
                )
                .unwrap();
                enc.finish().unwrap();

                let full_w6 = out_w6a8.read_f32().unwrap();
                let split_w6 = [
                    w0.read_f32().unwrap(),
                    w1.read_f32().unwrap(),
                    w2.read_f32().unwrap(),
                    w3.read_f32().unwrap(),
                    w4.read_f32().unwrap(),
                ];
                let mut max_w6_abs = 0.0f32;
                for r in 0..rows {
                    let mut col_cursor = 0usize;
                    for (si, &w) in widths.iter().enumerate() {
                        for c in 0..w {
                            let oc = col_cursor + c;
                            assert_eq!(
                                split_w6[si][r * w + c].to_bits(),
                                full_w6[r * total_out + oc].to_bits(),
                                "w6a8_split5 diverged from w6a8 at rows={rows}, r={r}, oc={oc}"
                            );
                            let mut acc = 0.0f64;
                            for k in 0..in_f {
                                acc += f64::from(x[r * in_f + k]) * deq[oc * in_f + k];
                            }
                            max_w6_abs =
                                max_w6_abs.max((full_w6[r * total_out + oc] - acc as f32).abs());
                        }
                        col_cursor += w;
                    }
                }
                assert!(
                    max_w6_abs / max_ref < 1.2e-2,
                    "Q6 W6A8 rows={rows} scaled error too high: {}",
                    max_w6_abs / max_ref
                );

                // Negative control: non-32-aligned split width (`16`) rejected by W6A8 split5!
                if rows == 48 {
                    let bad16 = device.buffer(rows * 16 * 4).unwrap();
                    let enc = device.encode().unwrap();
                    assert!(crate::nn::encode_q6_matmul_tensor_w6a8_split5_i8(
                        &enc,
                        shape,
                        &x_codes,
                        &x_scales,
                        &p_buf,
                        &s_buf,
                        &b_buf,
                        &[(&bad16, 16), (&w0, total_out - 16)],
                    )
                    .is_err());
                    enc.finish().unwrap();
                }
            }
        }
    }

    #[test]
    fn bf16_f16a_matmul_tensor_m64_and_m128_match_fp64_reference_and_reject_zero_dim() {
        let kernels = required_loop_ops_kernels();
        let Ok(device) = Device::open(&kernels) else {
            return;
        };
        if !device.supports_bf16_f16a_tensor_matmul() {
            return;
        }

        // Exercise narrow non-64-aligned `out_features = 36` (`kv_sconv_dyn_proj`) and non-32-aligned
        // tail `in_features = 168` across both `m64` (`rows = 48`) and `m128` (`rows = 160`)!
        let out_f = 36usize;
        let in_f = 168usize;
        let w_f32 = prng_f32(out_f * in_f, 0xBF16_F16A, 0.25);
        let w_bf16: Vec<u16> = w_f32.iter().copied().map(f32_to_bf16_bits).collect();
        let w_deq: Vec<f64> = w_bf16
            .iter()
            .copied()
            .map(|b| f64::from(bf16_bits_to_f32(b)))
            .collect();
        let w_buf = device.buffer_from_bytes(&u16_bytes(&w_bf16)).unwrap();

        for &rows in &[24usize, 48, 160] {
            let x = prng_f32(rows * in_f, 0x4200 + rows as u64, 0.8);
            let x_buf = device.buffer_from_bytes(&f32_bytes(&x)).unwrap();
            let padded_rows = crate::nn::q4_tensor_padded_rows(rows);
            let x_half = device.buffer(padded_rows * in_f * 2).unwrap();
            let x_bf16 = device.buffer(rows.div_ceil(64) * 64 * in_f * 2).unwrap();
            let out_buf = device.buffer(rows * out_f * 4).unwrap();
            let out_s16 = device.buffer(rows * out_f * 4).unwrap();
            let out_m32 = device.buffer(rows * out_f * 4).unwrap();

            let enc = device.encode().unwrap();
            encode_f32_to_f16(&enc, &x_buf, &x_half, rows, in_f).unwrap();
            crate::nn::encode_f32_to_bf16(&enc, &x_buf, &x_bf16, rows, in_f).unwrap();
            crate::nn::encode_bf16_f16a_matmul_tensor_f16(
                &enc, rows, out_f, in_f, &x_half, &w_buf, &out_buf,
            )
            .unwrap();
            crate::nn::encode_bf16_f32a_matmul_tensor_s16(
                &enc, rows, out_f, in_f, &x_buf, &w_buf, &out_s16,
            )
            .unwrap();
            crate::nn::encode_bf16_matmul_tensor_m32(
                &enc, rows, out_f, in_f, &x_bf16, &w_buf, &out_m32,
            )
            .unwrap();
            enc.finish().unwrap();

            let got = out_buf.read_f32().unwrap();
            let got_s16 = out_s16.read_f32().unwrap();
            let got_m32 = out_m32.read_f32().unwrap();
            let mut max_abs = 0.0f32;
            let mut max_s16_abs = 0.0f32;
            let mut max_m32_abs = 0.0f32;
            let mut max_ref = 1.0f32;
            for r in 0..rows {
                for c in 0..out_f {
                    let mut acc = 0.0f64;
                    for k in 0..in_f {
                        acc += f64::from(x[r * in_f + k]) * w_deq[c * in_f + k];
                    }
                    let rf = acc as f32;
                    max_ref = max_ref.max(rf.abs());
                    max_abs = max_abs.max((got[r * out_f + c] - rf).abs());
                    max_s16_abs = max_s16_abs.max((got_s16[r * out_f + c] - rf).abs());
                    max_m32_abs = max_m32_abs.max((got_m32[r * out_f + c] - rf).abs());
                }
            }
            assert!(
                max_abs / max_ref < 2.0e-3,
                "bf16_f16a_matmul_tensor rows={rows} scaled error too high: {}",
                max_abs / max_ref
            );
            assert!(
                max_s16_abs / max_ref < 2.0e-3,
                "bf16_f32a_matmul_tensor_s16 rows={rows} scaled error too high: {}",
                max_s16_abs / max_ref
            );
            assert!(
                max_m32_abs / max_ref < 8.0e-3,
                "bf16_matmul_tensor_m32 rows={rows} scaled error too high: {}",
                max_m32_abs / max_ref
            );

            // Negative control: zero dimension rejected!
            if rows == 48 {
                let enc = device.encode().unwrap();
                assert!(crate::nn::encode_bf16_f16a_matmul_tensor_f16(
                    &enc, 0, out_f, in_f, &x_half, &w_buf, &out_buf,
                )
                .is_err());
                assert!(crate::nn::encode_bf16_f32a_matmul_tensor_s16(
                    &enc, 0, out_f, in_f, &x_buf, &w_buf, &out_s16,
                )
                .is_err());
                assert!(crate::nn::encode_bf16_matmul_tensor_m32(
                    &enc, 0, out_f, in_f, &x_bf16, &w_buf, &out_m32,
                )
                .is_err());
                enc.finish().unwrap();
            }
        }
    }

    #[test]
    fn relpos_tensor_hd128_distant_rel_extent_and_rescale_skip_match_mma_oracle() {
        use crate::nn::loop_ops::RelPosBiasLaunch;

        let kernels = required_loop_ops_kernels();
        let Ok(device) = Device::open(&kernels) else {
            return;
        };
        if !device.supports_relpos_attention_tensor_hd128() {
            return;
        }

        // `start_pos = 768, num_queries = 64, rel_extent = 256` exercises:
        // - distant KV tiles (`0..512`, `dist >= 256` -> `tile_in_rel_range == false`),
        // - boundary + in-range KV tiles (`512..832`, `tile_in_rel_range == true`),
        // - high-sink + non-increasing tiles (`any_rescale == false`) AND increasing tiles (`any_rescale == true`).
        let start_pos = 768usize;
        let num_q = 64usize;
        let q_heads = 4usize;
        let kv_heads = 2usize;
        let hd = 128usize;
        let d_rel = 16usize;
        let rel_extent = 256usize;

        let q = device
            .buffer_from_bytes(&f32_bytes(&prng_f32(num_q * q_heads * hd, 0x9101, 0.5)))
            .unwrap();
        let k_hist_bf16: Vec<u16> = prng_f32(start_pos * kv_heads * hd, 0x9102, 0.5)
            .into_iter()
            .map(f32_to_bf16_bits)
            .collect();
        let v_hist_bf16: Vec<u16> = prng_f32(start_pos * kv_heads * hd, 0x9103, 0.5)
            .into_iter()
            .map(f32_to_bf16_bits)
            .collect();
        let k_hist = device.buffer_from_bytes(&u16_bytes(&k_hist_bf16)).unwrap();
        let v_hist = device.buffer_from_bytes(&u16_bytes(&v_hist_bf16)).unwrap();
        let k_batch = device
            .buffer_from_bytes(&f32_bytes(&prng_f32(num_q * kv_heads * hd, 0x9104, 0.5)))
            .unwrap();
        let v_batch = device
            .buffer_from_bytes(&f32_bytes(&prng_f32(num_q * kv_heads * hd, 0x9105, 0.5)))
            .unwrap();
        let r_queries = device
            .buffer_from_bytes(&f32_bytes(&prng_f32(num_q * q_heads * d_rel, 0x9106, 0.4)))
            .unwrap();
        let rel_proj = device
            .buffer_from_bytes(&f32_bytes(&prng_f32(d_rel * rel_extent, 0x9107, 0.3)))
            .unwrap();
        let q_scale = device
            .buffer_from_bytes(&f32_bytes(&vec![1.0f32; q_heads * hd]))
            .unwrap();
        let r_scale = device
            .buffer_from_bytes(&f32_bytes(&vec![1.0f32; q_heads * d_rel]))
            .unwrap();
        let sinks = device
            .buffer_from_bytes(&f32_bytes(&vec![3.5f32; num_q * q_heads]))
            .unwrap();
        let gate = device
            .buffer_from_bytes(&f32_bytes(&prng_f32(num_q * q_heads * hd, 0x9108, 0.8)))
            .unwrap();
        let out_mma = device.buffer(num_q * q_heads * hd * 4).unwrap();
        let out_ten = device.buffer(num_q * q_heads * hd * 4).unwrap();

        let cfg_mma = RelPosAttentionLaunch {
            num_queries: num_q,
            num_q_heads: q_heads,
            num_kv_heads: kv_heads,
            head_dim: hd,
            start_pos,
            window_size: None,
            q: &q,
            k_hist: &k_hist,
            v_hist: &v_hist,
            k_batch: &k_batch,
            v_batch: &v_batch,
            qk_clip: Some((8.0, Some(&q_scale), false)),
            value_rms_norm_eps: None,
            rel_pos: Some(RelPosBiasLaunch {
                r_queries: &r_queries,
                rel_proj: &rel_proj,
                rel_dim: d_rel,
                rel_extent,
                clip_threshold: Some(6.0),
                clip_scale: Some(&r_scale),
            }),
            sinks: Some(&sinks),
            attn_gate: Some(&gate),
            log_scale: Some((256, 0.25)),
            out: &out_mma,
        };
        let mut cfg_ten = cfg_mma;
        cfg_ten.out = &out_ten;

        let enc = device.encode().unwrap();
        encode_relpos_attention_mma_hd128_bf16_kv(&enc, cfg_mma).unwrap();
        encode_relpos_attention_tensor_hd128_bf16_kv(&enc, cfg_ten).unwrap();
        enc.finish().unwrap();

        let ref_v = out_mma.read_f32().unwrap();
        let got_v = out_ten.read_f32().unwrap();
        let max_abs = got_v
            .iter()
            .zip(&ref_v)
            .fold(0.0f32, |m, (a, b)| m.max((a - b).abs()));
        assert!(
            max_abs < 1.0e-3,
            "attn_relpos_tensor_hd128 diverged from MMA oracle: max_abs={max_abs}"
        );
    }

    #[test]
    fn paged_relpos_attention_decode_b8_mma_and_tensor_match_fp64_reference_with_negative_controls()
    {
        use crate::kv_pool::{KvFormat, KvPagePool, KvPoolLayout};
        use crate::nn::loop_ops::{
            encode_kv_prep_paged_batched_bf16, encode_relpos_paged_attention_bf16_kv,
            encode_relpos_paged_attention_bf16_kv_split,
            encode_relpos_paged_attention_bf16_kv_split_batched, RelPosAttnSplitScratch,
            RelPosBiasLaunch, RelPosPagedAttentionLaunch, RelPosPagedLaneSlice,
        };

        let mut kernels = required_loop_ops_kernels();
        for &k in &[
            ATTN_RELPOS_PAGED_MMA_HD128_KERNEL,
            ATTN_RELPOS_PAGED_MMA_GQA_BQ8_B8_HD128_KERNEL,
            ATTN_RELPOS_PAGED_TENSOR_HD128_KERNEL,
        ] {
            if !kernels.contains(&k) {
                kernels.push(k);
            }
        }
        let Ok(device) = Device::open(&kernels) else {
            return;
        };

        let q_heads = 6usize;
        let kv_heads = 2usize;
        let hd = 128usize;
        let d_rel = 16usize;
        let rel_extent = 32usize;
        let page_size = 8usize;
        let attn_layer = 1usize;
        let k_clip_thr = 6.5f32;
        let q_clip_thr = 7.0f32;
        let r_clip_thr = 5.0f32;
        let v_eps = 1e-6f32;
        let log_floor = 16usize;
        let log_alpha = 0.2f32;

        let layout = KvPoolLayout::new(KvFormat::Bf16, 2, page_size, kv_heads, hd).unwrap();
        let pool = KvPagePool::new(&device, layout, 32).unwrap();

        // Allocate physical pages in scrambled non-sequential order across 2 lanes:
        // lane 0 has `t0 = 70` tokens (9 pages), lane 1 has `t1 = 54` tokens (7 pages).
        let t0 = 70usize;
        let t1 = 54usize;
        let pages0_cnt = t0.div_ceil(page_size);
        let pages1_cnt = t1.div_ceil(page_size);
        let mut raw_pages: Vec<_> = (0..(pages0_cnt + pages1_cnt + 4))
            .map(|_| pool.allocate().unwrap())
            .collect();
        // Reverse + interleave so logical pages map to non-monotonic physical slot IDs.
        raw_pages.reverse();
        let pages0: Vec<_> = raw_pages.drain(..pages0_cnt).collect();
        let _spacer: Vec<_> = raw_pages.drain(..2).collect();
        let pages1: Vec<_> = raw_pages.drain(..pages1_cnt).collect();
        drop(raw_pages);

        let slots0: Vec<u32> = pages0.iter().map(|p| p.slot_id()).collect();
        let slots1: Vec<u32> = pages1.iter().map(|p| p.slot_id()).collect();
        let pt0 = device.buffer_from_bytes(&u32_bytes(&slots0)).unwrap();
        let pt1 = device.buffer_from_bytes(&u32_bytes(&slots1)).unwrap();

        let total_kv_rows = t0 + t1;
        let k_in_f32 = prng_f32(total_kv_rows * kv_heads * hd, 0xA101, 0.7);
        let v_in_f32 = prng_f32(total_kv_rows * kv_heads * hd, 0xA102, 0.7);
        let k_in_buf = device.buffer_from_bytes(&f32_bytes(&k_in_f32)).unwrap();
        let v_in_buf = device.buffer_from_bytes(&f32_bytes(&v_in_f32)).unwrap();

        // Populate `pool` via `encode_kv_prep_paged_batched_bf16` for both lanes at once.
        {
            let prep_lanes = [
                RelPosPagedLaneSlice {
                    row_offset: 0,
                    rows: t0,
                    start_pos: 0,
                    window_size: None,
                    page_table: &pt0,
                    max_pages: pages0_cnt,
                },
                RelPosPagedLaneSlice {
                    row_offset: t0,
                    rows: t1,
                    start_pos: 0,
                    window_size: Some(20),
                    page_table: &pt1,
                    max_pages: pages1_cnt,
                },
            ];
            let enc = device.encode().unwrap();
            encode_kv_prep_paged_batched_bf16(
                &enc,
                &k_in_buf,
                &v_in_buf,
                pool.buffer(),
                layout,
                attn_layer,
                total_kv_rows,
                k_clip_thr,
                v_eps,
                &prep_lanes,
            )
            .unwrap();
            enc.finish().unwrap();
        }

        // Exact FP64 CPU reference matching `kv_prep_paged_batched_bf16` (K L2-clip + V RMSNorm -> BF16 RNE)
        // + RelPos causal/SWA attention (`q_scale`, `q_clip`, `r_scale`, `r_clip`, `log_scale`, `sinks`, `gate`).
        let prep_lane_kv_bf16 = |row_off: usize, rows: usize| -> (Vec<f64>, Vec<f64>) {
            let mut k_out = vec![0.0f64; rows * kv_heads * hd];
            let mut v_out = vec![0.0f64; rows * kv_heads * hd];
            for r in 0..rows {
                for kh in 0..kv_heads {
                    let base = (row_off + r) * kv_heads * hd + kh * hd;
                    let mut k_sq = 0.0f32;
                    let mut v_sq = 0.0f32;
                    for j in 0..hd {
                        let kv = k_in_f32[base + j];
                        let vv = v_in_f32[base + j];
                        k_sq += kv * kv;
                        v_sq += vv * vv;
                    }
                    let k_fac = (k_clip_thr / (k_sq.sqrt() + 1e-6)).min(1.0);
                    let v_fac = 1.0 / (v_sq / (hd as f32) + v_eps).sqrt();
                    let dst = r * kv_heads * hd + kh * hd;
                    for j in 0..hd {
                        k_out[dst + j] = f64::from(bf16_bits_to_f32(f32_to_bf16_bits(
                            k_in_f32[base + j] * k_fac,
                        )));
                        v_out[dst + j] = f64::from(bf16_bits_to_f32(f32_to_bf16_bits(
                            v_in_f32[base + j] * v_fac,
                        )));
                    }
                }
            }
            (k_out, v_out)
        };
        let (k0_ref, v0_ref) = prep_lane_kv_bf16(0, t0);
        let (k1_ref, v1_ref) = prep_lane_kv_bf16(t0, t1);

        let q_scale_f32 = prng_f32(q_heads * hd, 0xA103, 0.25)
            .into_iter()
            .map(|x| 1.0 + x)
            .collect::<Vec<_>>();
        let r_scale_f32 = prng_f32(q_heads * d_rel, 0xA104, 0.25)
            .into_iter()
            .map(|x| 1.0 + x)
            .collect::<Vec<_>>();
        let rel_proj_f32 = prng_f32(d_rel * rel_extent, 0xA105, 0.35);
        let q_scale_buf = device.buffer_from_bytes(&f32_bytes(&q_scale_f32)).unwrap();
        let r_scale_buf = device.buffer_from_bytes(&f32_bytes(&r_scale_f32)).unwrap();
        let rel_proj_buf = device.buffer_from_bytes(&f32_bytes(&rel_proj_f32)).unwrap();

        #[allow(clippy::too_many_arguments)]
        let cpu_oracle = |q_f: &[f32],
                          r_f: &[f32],
                          sinks_f: &[f32],
                          gate_f: &[f32],
                          k_ref: &[f64],
                          v_ref: &[f64],
                          num_q: usize,
                          start_pos: usize,
                          win: Option<usize>,
                          use_log: bool|
         -> Vec<f32> {
            let n_rep = q_heads / kv_heads;
            let inv_sqrt_hd = 1.0f64 / (hd as f64).sqrt();
            let mut out = vec![0.0f32; num_q * q_heads * hd];
            for qi in 0..num_q {
                let pos = start_pos + qi;
                let tau = if use_log {
                    let ratio = ((pos + 1) as f64) / (log_floor as f64);
                    1.0 + f64::from(log_alpha) * ratio.max(1.0).ln()
                } else {
                    1.0
                };
                let k_end = pos + 1;
                let k_start = match win {
                    Some(w) if k_end > w => k_end - w,
                    _ => 0,
                };
                for h in 0..q_heads {
                    let kvh = h / n_rep;
                    let qb = qi * q_heads * hd + h * hd;
                    let mut q_vec = vec![0.0f64; hd];
                    let mut q_sq = 0.0f64;
                    for j in 0..hd {
                        let v = f64::from(q_f[qb + j]) * f64::from(q_scale_f32[h * hd + j]);
                        q_vec[j] = v;
                        q_sq += v * v;
                    }
                    let q_fac = tau * (f64::from(q_clip_thr) / (q_sq.sqrt() + 1e-6)).min(1.0);
                    for v in &mut q_vec {
                        *v *= q_fac;
                    }

                    let rb = qi * q_heads * d_rel + h * d_rel;
                    let mut r_vec = vec![0.0f64; d_rel];
                    let mut r_sq = 0.0f64;
                    for rc in 0..d_rel {
                        let rv = f64::from(r_f[rb + rc]) * f64::from(r_scale_f32[h * d_rel + rc]);
                        r_vec[rc] = rv;
                        r_sq += rv * rv;
                    }
                    let r_fac = tau * (f64::from(r_clip_thr) / (r_sq.sqrt() + 1e-6)).min(1.0);
                    for rv in &mut r_vec {
                        *rv *= r_fac;
                    }

                    let sink = f64::from(sinks_f[qi * q_heads + h]);
                    let mut max_s = sink;
                    let mut scores = Vec::with_capacity(k_end - k_start);
                    for kp in k_start..k_end {
                        let kb = kp * kv_heads * hd + kvh * hd;
                        let mut dot = 0.0f64;
                        for j in 0..hd {
                            dot += q_vec[j] * k_ref[kb + j];
                        }
                        let dist = pos - kp;
                        let mut rel = 0.0f64;
                        if dist < rel_extent {
                            for rc in 0..d_rel {
                                rel += r_vec[rc] * f64::from(rel_proj_f32[rc * rel_extent + dist]);
                            }
                        }
                        let sc = dot * inv_sqrt_hd + rel;
                        if sc > max_s {
                            max_s = sc;
                        }
                        scores.push((kp, sc));
                    }
                    let mut denom = (sink - max_s).exp();
                    let mut acc = vec![0.0f64; hd];
                    for (kp, sc) in scores {
                        let w = (sc - max_s).exp();
                        denom += w;
                        let vb = kp * kv_heads * hd + kvh * hd;
                        for j in 0..hd {
                            acc[j] += w * v_ref[vb + j];
                        }
                    }
                    for j in 0..hd {
                        let g = f64::from(gate_f[qb + j]);
                        let sig = 1.0 / (1.0 + (-g).exp());
                        out[qb + j] = ((acc[j] / denom) * sig) as f32;
                    }
                }
            }
            out
        };

        let max_diff = |a: &[f32], b: &[f32]| -> f32 {
            assert_eq!(a.len(), b.len());
            a.iter()
                .zip(b)
                .fold(0.0f32, |m, (x, y)| m.max((x - y).abs()))
        };

        let max_slots = 128usize;
        let split_v = device.buffer(max_slots * q_heads * hd * 4).unwrap();
        let split_ml = device.buffer(max_slots * q_heads * 2 * 4).unwrap();
        let split_scratch = RelPosAttnSplitScratch {
            partial_v: &split_v,
            partial_ml: &split_ml,
            max_slots_per_head: max_slots,
        };

        // 1. Decode (`M = 1`, `start_pos = 69`) & Verify (`M = 6`, `start_pos = 64`) on
        // `bf16_kv`, `bf16_kv_split` (hitting `sg4_hd128`), and single-lane `bf16_kv_split_batched`
        // across both SWA (`win = 20`) and Global (`log_scale`):
        for (m_q, s_pos, win, use_log) in [
            (1usize, 69usize, Some(20usize), false),
            (1usize, 69usize, None, true),
            (6usize, 64usize, Some(20usize), false),
            (6usize, 64usize, None, true),
        ] {
            let q_f = prng_f32(m_q * q_heads * hd, 0xB100 + m_q as u64, 0.6);
            let r_f = prng_f32(m_q * q_heads * d_rel, 0xB200 + m_q as u64, 0.5);
            let sinks_f = prng_f32(m_q * q_heads, 0xB300 + m_q as u64, 1.2);
            let gate_f = prng_f32(m_q * q_heads * hd, 0xB400 + m_q as u64, 0.9);
            let want = cpu_oracle(
                &q_f, &r_f, &sinks_f, &gate_f, &k0_ref, &v0_ref, m_q, s_pos, win, use_log,
            );

            let q_b = device.buffer_from_bytes(&f32_bytes(&q_f)).unwrap();
            let r_b = device.buffer_from_bytes(&f32_bytes(&r_f)).unwrap();
            let s_b = device.buffer_from_bytes(&f32_bytes(&sinks_f)).unwrap();
            let g_b = device.buffer_from_bytes(&f32_bytes(&gate_f)).unwrap();
            let out_base = device.buffer(m_q * q_heads * hd * 4).unwrap();
            let out_split = device.buffer(m_q * q_heads * hd * 4).unwrap();
            let out_batched1 = device.buffer(m_q * q_heads * hd * 4).unwrap();

            let cfg_base = RelPosPagedAttentionLaunch {
                num_queries: m_q,
                num_q_heads: q_heads,
                num_kv_heads: kv_heads,
                head_dim: hd,
                start_pos: s_pos,
                window_size: win,
                layout,
                attn_layer,
                pool: pool.buffer(),
                page_table: &pt0,
                max_pages: pages0_cnt,
                q: &q_b,
                f32_batch_kv: None,
                qk_clip: Some((q_clip_thr, Some(&q_scale_buf), false)),
                value_rms_norm_eps: None,
                rel_pos: Some(RelPosBiasLaunch {
                    r_queries: &r_b,
                    rel_proj: &rel_proj_buf,
                    rel_dim: d_rel,
                    rel_extent,
                    clip_threshold: Some(r_clip_thr),
                    clip_scale: Some(&r_scale_buf),
                }),
                sinks: Some(&s_b),
                attn_gate: Some(&g_b),
                log_scale: use_log.then_some((log_floor, log_alpha)),
                out: &out_base,
            };
            let mut cfg_split = cfg_base;
            cfg_split.out = &out_split;
            let mut cfg_batched1 = cfg_base;
            cfg_batched1.out = &out_batched1;
            let single_lane = [RelPosPagedLaneSlice {
                row_offset: 0,
                rows: m_q,
                start_pos: s_pos,
                window_size: win,
                page_table: &pt0,
                max_pages: pages0_cnt,
            }];

            let enc = device.encode().unwrap();
            encode_relpos_paged_attention_bf16_kv(&enc, cfg_base).unwrap();
            encode_relpos_paged_attention_bf16_kv_split(&enc, cfg_split, split_scratch).unwrap();
            encode_relpos_paged_attention_bf16_kv_split_batched(
                &enc,
                cfg_batched1,
                &single_lane,
                split_scratch,
            )
            .unwrap();
            enc.finish().unwrap();

            // Reference: FP64 CPU oracle; FP32 online-softmax over BF16 KV tolerance <= 1.5e-5.
            let d_base = max_diff(&out_base.read_f32().unwrap(), &want);
            let d_split = max_diff(&out_split.read_f32().unwrap(), &want);
            let d_batched1 = max_diff(&out_batched1.read_f32().unwrap(), &want);
            assert!(
                d_base <= 1.5e-5,
                "paged bf16_kv (m={m_q}, win={win:?}) max_diff={d_base} > 1.5e-5"
            );
            assert!(
                d_split <= 1.5e-5,
                "paged bf16_kv_split (m={m_q}, win={win:?}) max_diff={d_split} > 1.5e-5"
            );
            assert!(
                d_batched1 <= 1.5e-5,
                "paged bf16_kv_split_batched 1-lane (m={m_q}, win={win:?}) max_diff={d_batched1} > 1.5e-5"
            );
        }

        // 2. Multi-lane `b8` (`rows = [6, 4]`, `start_pos = [64, 50]`, mixed SWA) AND `bq8` (`rows = [12, 10]`):
        {
            let m0 = 12usize;
            let m1 = 10usize;
            let tot = m0 + m1;
            let q_f = prng_f32(tot * q_heads * hd, 0xC101, 0.6);
            let r_f = prng_f32(tot * q_heads * d_rel, 0xC102, 0.5);
            let s_f = prng_f32(tot * q_heads, 0xC103, 1.1);
            let g_f = prng_f32(tot * q_heads * hd, 0xC104, 0.8);

            let want0 = cpu_oracle(
                &q_f[..m0 * q_heads * hd],
                &r_f[..m0 * q_heads * d_rel],
                &s_f[..m0 * q_heads],
                &g_f[..m0 * q_heads * hd],
                &k0_ref,
                &v0_ref,
                m0,
                t0 - m0,
                Some(20),
                false,
            );
            let want1 = cpu_oracle(
                &q_f[m0 * q_heads * hd..],
                &r_f[m0 * q_heads * d_rel..],
                &s_f[m0 * q_heads..],
                &g_f[m0 * q_heads * hd..],
                &k1_ref,
                &v1_ref,
                m1,
                t1 - m1,
                None,
                false,
            );
            let mut want_all = want0;
            want_all.extend_from_slice(&want1);

            let q_b = device.buffer_from_bytes(&f32_bytes(&q_f)).unwrap();
            let r_b = device.buffer_from_bytes(&f32_bytes(&r_f)).unwrap();
            let s_b = device.buffer_from_bytes(&f32_bytes(&s_f)).unwrap();
            let g_b = device.buffer_from_bytes(&f32_bytes(&g_f)).unwrap();
            let out_b8 = device.buffer(tot * q_heads * hd * 4).unwrap();
            let out_bq8 = device.buffer(tot * q_heads * hd * 4).unwrap();

            let lanes = [
                RelPosPagedLaneSlice {
                    row_offset: 0,
                    rows: m0,
                    start_pos: t0 - m0,
                    window_size: Some(20),
                    page_table: &pt0,
                    max_pages: pages0_cnt,
                },
                RelPosPagedLaneSlice {
                    row_offset: m0,
                    rows: m1,
                    start_pos: t1 - m1,
                    window_size: None,
                    page_table: &pt1,
                    max_pages: pages1_cnt,
                },
            ];
            let base_cfg = RelPosPagedAttentionLaunch {
                num_queries: tot,
                num_q_heads: q_heads,
                num_kv_heads: kv_heads,
                head_dim: hd,
                start_pos: 0,
                window_size: None,
                layout,
                attn_layer,
                pool: pool.buffer(),
                page_table: &pt0,
                max_pages: pages0_cnt,
                q: &q_b,
                f32_batch_kv: None,
                qk_clip: Some((q_clip_thr, Some(&q_scale_buf), false)),
                value_rms_norm_eps: None,
                rel_pos: Some(RelPosBiasLaunch {
                    r_queries: &r_b,
                    rel_proj: &rel_proj_buf,
                    rel_dim: d_rel,
                    rel_extent,
                    clip_threshold: Some(r_clip_thr),
                    clip_scale: Some(&r_scale_buf),
                }),
                sinks: Some(&s_b),
                attn_gate: Some(&g_b),
                log_scale: None,
                out: &out_b8,
            };
            let mut bq8_cfg = base_cfg;
            bq8_cfg.out = &out_bq8;

            let enc = device.encode().unwrap();
            encode_relpos_paged_attention_bf16_kv_split_batched(
                &enc,
                base_cfg,
                &lanes,
                split_scratch,
            )
            .unwrap();
            encode_relpos_paged_attention_mma_gqa_bq8_batched(&enc, bq8_cfg, &lanes).unwrap();
            enc.finish().unwrap();

            let d_b8 = max_diff(&out_b8.read_f32().unwrap(), &want_all);
            let d_bq8 = max_diff(&out_bq8.read_f32().unwrap(), &want_all);
            // Reference: FP64 CPU oracle; Split-KV FP32 <= 1.5e-5, FP16 HMMA bq8 <= 2.5e-3.
            assert!(d_b8 <= 1.5e-5, "paged b8 split max_diff={d_b8} > 1.5e-5");
            assert!(d_bq8 <= 2.5e-3, "paged bq8 mma max_diff={d_bq8} > 2.5e-3");
        }

        // 3. Prefill FlashAttention-2 (`mma_hd128` + `tensor_hd128` when supported, `M = 36`, `start_pos = 34`):
        for (win, use_log) in [(Some(24usize), false), (None, true)] {
            let m_q = 36usize;
            let s_pos = t0 - m_q;
            let q_f = prng_f32(m_q * q_heads * hd, 0xD101, 0.6);
            let r_f = prng_f32(m_q * q_heads * d_rel, 0xD102, 0.5);
            let s_f = prng_f32(m_q * q_heads, 0xD103, 1.0);
            let g_f = prng_f32(m_q * q_heads * hd, 0xD104, 0.8);
            let want = cpu_oracle(
                &q_f, &r_f, &s_f, &g_f, &k0_ref, &v0_ref, m_q, s_pos, win, use_log,
            );

            let q_b = device.buffer_from_bytes(&f32_bytes(&q_f)).unwrap();
            let r_b = device.buffer_from_bytes(&f32_bytes(&r_f)).unwrap();
            let s_b = device.buffer_from_bytes(&f32_bytes(&s_f)).unwrap();
            let g_b = device.buffer_from_bytes(&f32_bytes(&g_f)).unwrap();
            let out_mma = device.buffer(m_q * q_heads * hd * 4).unwrap();
            let out_ten = device.buffer(m_q * q_heads * hd * 4).unwrap();

            let cfg_mma = RelPosPagedAttentionLaunch {
                num_queries: m_q,
                num_q_heads: q_heads,
                num_kv_heads: kv_heads,
                head_dim: hd,
                start_pos: s_pos,
                window_size: win,
                layout,
                attn_layer,
                pool: pool.buffer(),
                page_table: &pt0,
                max_pages: pages0_cnt,
                q: &q_b,
                f32_batch_kv: None,
                qk_clip: Some((q_clip_thr, Some(&q_scale_buf), false)),
                value_rms_norm_eps: None,
                rel_pos: Some(RelPosBiasLaunch {
                    r_queries: &r_b,
                    rel_proj: &rel_proj_buf,
                    rel_dim: d_rel,
                    rel_extent,
                    clip_threshold: Some(r_clip_thr),
                    clip_scale: Some(&r_scale_buf),
                }),
                sinks: Some(&s_b),
                attn_gate: Some(&g_b),
                log_scale: use_log.then_some((log_floor, log_alpha)),
                out: &out_mma,
            };

            let enc = device.encode().unwrap();
            encode_relpos_paged_attention_mma_hd128(&enc, cfg_mma).unwrap();
            if device.supports_relpos_paged_attention_tensor_hd128() {
                let mut cfg_ten = cfg_mma;
                cfg_ten.out = &out_ten;
                encode_relpos_paged_attention_tensor_hd128(&enc, cfg_ten).unwrap();
            }
            enc.finish().unwrap();

            // Reference: FP64 CPU oracle; FP16 HMMA / Metal 4 TensorOps tolerance <= 2.5e-3.
            let d_mma = max_diff(&out_mma.read_f32().unwrap(), &want);
            assert!(
                d_mma <= 2.5e-3,
                "paged mma_hd128 (win={win:?}) max_diff={d_mma} > 2.5e-3"
            );
            if device.supports_relpos_paged_attention_tensor_hd128() {
                let d_ten = max_diff(&out_ten.read_f32().unwrap(), &want);
                assert!(
                    d_ten <= 2.5e-3,
                    "paged tensor_hd128 (win={win:?}) max_diff={d_ten} > 2.5e-3"
                );
            }

            // Negative controls:
            // (a) Insufficient `max_pages` (`pages0_cnt - 1`) must be rejected immediately.
            let enc_bad = device.encode().unwrap();
            let mut bad_pages = cfg_mma;
            bad_pages.max_pages = pages0_cnt - 1;
            assert!(encode_relpos_paged_attention_mma_hd128(&enc_bad, bad_pages).is_err());
            // (b) `window_size = Some(0)` must be rejected.
            let mut bad_win = cfg_mma;
            bad_win.window_size = Some(0);
            assert!(encode_relpos_paged_attention_mma_hd128(&enc_bad, bad_win).is_err());
            // (c) `attn_layer >= layout.num_attn_layers` must be rejected.
            let mut bad_layer = cfg_mma;
            bad_layer.attn_layer = layout.num_attn_layers;
            assert!(encode_relpos_paged_attention_mma_hd128(&enc_bad, bad_layer).is_err());
            let _ = enc_bad.finish();

            // (d) Perturbing a live `page_table` slot must observably alter outputs (> 1e-2).
            let mut wrong_slots = slots0.clone();
            wrong_slots[pages0_cnt - 2] = slots1[0];
            let pt_wrong = device.buffer_from_bytes(&u32_bytes(&wrong_slots)).unwrap();
            let out_wrong = device.buffer(m_q * q_heads * hd * 4).unwrap();
            let mut cfg_wrong = cfg_mma;
            cfg_wrong.page_table = &pt_wrong;
            cfg_wrong.out = &out_wrong;
            let enc_w = device.encode().unwrap();
            encode_relpos_paged_attention_mma_hd128(&enc_w, cfg_wrong).unwrap();
            enc_w.finish().unwrap();
            assert!(
                max_diff(&out_wrong.read_f32().unwrap(), &want) > 1.0e-2,
                "negative control failed: corrupting page_table did not alter output"
            );
        }
    }

    #[test]
    fn relpos_paged_attention_tensor_gqa_split_linear_and_tree_suite() {
        use super::super::loop_ops::{
            encode_kv_prep_paged_batched_bf16, encode_relpos_paged_attention_bf16_kv_split,
            required_loop_ops_kernels, RelPosAttnSplitScratch, RelPosBiasLaunch,
            RelPosPagedAttentionLaunch, RelPosPagedLaneSlice,
        };
        use crate::kv_pool::{KvFormat, KvPagePool, KvPoolLayout};

        let device = Device::open(&required_loop_ops_kernels()).unwrap();
        if device
            .max_threads_per_threadgroup(ATTN_RELPOS_PAGED_TENSOR_GQA_SPLIT_HD128_KERNEL)
            .is_none()
        {
            return;
        }

        let q_heads = 6usize;
        let kv_heads = 2usize; // GQA = 3 -> m_q = 10
        let hd = 128usize;
        let d_rel = 16usize;
        let rel_extent = 128usize;
        let page_size = 32usize;
        let attn_layer = 0usize;
        let kv_dim = kv_heads * hd;

        let layout = KvPoolLayout::new(KvFormat::Bf16, 1, page_size, kv_heads, hd).unwrap();
        let total_len = 360usize; // > 256 so Split-KV (`splits > 1`) is exercised
        let pages_cnt = total_len.div_ceil(page_size);
        let pool = KvPagePool::new(&device, layout, pages_cnt + 4).unwrap();

        let k_raw = prng_f32(total_len * kv_dim, 0x5101, 0.45);
        let v_raw = prng_f32(total_len * kv_dim, 0x5102, 0.45);
        let q_scale = prng_f32(q_heads * hd, 0x5104, 0.35)
            .into_iter()
            .map(|v| 0.8 + v.abs())
            .collect::<Vec<_>>();
        let r_scale = prng_f32(q_heads * d_rel, 0x5105, 0.3)
            .into_iter()
            .map(|v| 0.8 + v.abs())
            .collect::<Vec<_>>();
        let rel_proj = prng_f32(d_rel * rel_extent, 0x5106, 0.3);
        let q_clip_thr = 3.5f32;
        let k_clip_thr = 4.0f32;
        let r_clip_thr = 2.5f32;
        let v_eps = 1.0e-5f32;
        let log_floor = 64usize;
        let log_alpha = 0.25f32;

        let bf16_rt = |v: f32| -> f32 { f32::from_bits(v.to_bits() & 0xFFFF_0000) };
        let prep_kv = |k_in: &[f32], v_in: &[f32], t_len: usize| -> (Vec<f32>, Vec<f32>) {
            let mut ko = vec![0.0f32; t_len * kv_dim];
            let mut vo = vec![0.0f32; t_len * kv_dim];
            for t in 0..t_len {
                for kh in 0..kv_heads {
                    let base = t * kv_dim + kh * hd;
                    let mut ks = vec![0.0f64; hd];
                    let mut ksq = 0.0f64;
                    let mut vsq = 0.0f64;
                    for d in 0..hd {
                        let kv = k_in[base + d] as f64;
                        ks[d] = kv;
                        ksq += kv * kv;
                        let vv = v_in[base + d] as f64;
                        vsq += vv * vv;
                    }
                    let kfac = (k_clip_thr as f64 / (ksq.sqrt() + 1.0e-6)).min(1.0);
                    let vinv = 1.0 / (vsq / (hd as f64) + v_eps as f64).sqrt();
                    for d in 0..hd {
                        ko[base + d] = bf16_rt((ks[d] * kfac) as f32);
                        vo[base + d] = bf16_rt(((v_in[base + d] as f64) * vinv) as f32);
                    }
                }
            }
            (ko, vo)
        };
        let (k_ref, v_ref) = prep_kv(&k_raw, &v_raw, total_len);

        let mut pages = Vec::with_capacity(pages_cnt);
        let mut slots = Vec::with_capacity(pages_cnt);
        for _ in 0..pages_cnt {
            let p = pool.allocate().unwrap();
            slots.push(p.slot_id());
            pages.push(p);
        }
        slots.reverse();

        let k_buf = device.buffer_from_bytes(&f32_bytes(&k_raw)).unwrap();
        let v_buf = device.buffer_from_bytes(&f32_bytes(&v_raw)).unwrap();
        let q_scale_buf = device.buffer_from_bytes(&f32_bytes(&q_scale)).unwrap();
        let r_scale_buf = device.buffer_from_bytes(&f32_bytes(&r_scale)).unwrap();
        let rel_proj_buf = device.buffer_from_bytes(&f32_bytes(&rel_proj)).unwrap();
        let pt_buf = device.buffer_from_bytes(&u32_bytes(&slots)).unwrap();

        let enc = device.encode().unwrap();
        encode_kv_prep_paged_batched_bf16(
            &enc,
            &k_buf,
            &v_buf,
            pool.buffer(),
            layout,
            attn_layer,
            total_len,
            k_clip_thr,
            v_eps,
            &[RelPosPagedLaneSlice {
                row_offset: 0,
                rows: total_len,
                start_pos: 0,
                window_size: None,
                page_table: &pt_buf,
                max_pages: pages_cnt,
            }],
        )
        .unwrap();
        enc.finish().unwrap();

        let n_rep = q_heads / kv_heads;
        let max_diff = |a: &[f32], b: &[f32]| -> f32 {
            a.iter()
                .zip(b.iter())
                .fold(0.0f32, |m, (x, y)| m.max((x - y).abs()))
        };

        #[allow(clippy::too_many_arguments)]
        let cpu_oracle = |q_f: &[f32],
                          r_f: &[f32],
                          sinks_f: &[f32],
                          gate_f: &[f32],
                          m_q: usize,
                          start_pos: usize,
                          win: Option<usize>,
                          use_log: bool,
                          tree_meta: Option<&[(u32, u32)]>|
         -> Vec<f32> {
            let mut out = vec![0.0f32; m_q * q_heads * hd];
            let inv_sqrt = 1.0f64 / (hd as f64).sqrt();
            for qi in 0..m_q {
                let (d_q, anc_mask) =
                    tree_meta.map_or((qi, u32::MAX), |tm| (tm[qi].0 as usize, tm[qi].1));
                let pos = start_pos + d_q;
                let tau = if use_log {
                    1.0 + (log_alpha as f64)
                        * (((pos + 1) as f64) / (log_floor as f64)).max(1.0).ln()
                } else {
                    1.0
                };
                let k_start = match win {
                    Some(w) if pos + 1 > w => pos + 1 - w,
                    _ => 0,
                };
                let scan_end = start_pos + m_q;
                for h in 0..q_heads {
                    let kh = h / n_rep;
                    let q_off = (qi * q_heads + h) * hd;
                    let mut qv = vec![0.0f64; hd];
                    let mut qsq = 0.0f64;
                    for d in 0..hd {
                        let v = (q_f[q_off + d] as f64) * (q_scale[h * hd + d] as f64);
                        qv[d] = v;
                        qsq += v * v;
                    }
                    let qfac =
                        tau * inv_sqrt * (q_clip_thr as f64 / (qsq.sqrt() + 1.0e-6)).min(1.0);
                    for x in &mut qv {
                        *x *= qfac;
                    }

                    let r_off = (qi * q_heads + h) * d_rel;
                    let mut rv = vec![0.0f64; d_rel];
                    let mut rsq = 0.0f64;
                    for c in 0..d_rel {
                        let v = (r_f[r_off + c] as f64) * (r_scale[h * d_rel + c] as f64);
                        rv[c] = v;
                        rsq += v * v;
                    }
                    let rfac = tau * (r_clip_thr as f64 / (rsq.sqrt() + 1.0e-6)).min(1.0);
                    for x in &mut rv {
                        *x *= rfac;
                    }

                    let sink_v = sinks_f[qi * q_heads + h] as f64;
                    let mut scores = Vec::<(usize, f64)>::new();
                    let mut m_val = sink_v;
                    for key in 0..scan_end {
                        let dist_opt = match tree_meta {
                            Some(tm) if key >= start_pos => {
                                let tj = key - start_pos;
                                if tj < m_q && ((anc_mask >> tj) & 1) != 0 {
                                    let k_log = start_pos + tm[tj].0 as usize;
                                    (k_log >= k_start && k_log <= pos).then(|| pos - k_log)
                                } else {
                                    None
                                }
                            }
                            _ => (key >= k_start && key <= pos).then(|| pos - key),
                        };
                        let Some(dist) = dist_opt else {
                            continue;
                        };
                        let k_off = key * kv_dim + kh * hd;
                        let mut sc = 0.0f64;
                        for d in 0..hd {
                            sc += qv[d] * (k_ref[k_off + d] as f64);
                        }
                        if dist < rel_extent {
                            for c in 0..d_rel {
                                sc += rv[c] * (rel_proj[c * rel_extent + dist] as f64);
                            }
                        }
                        m_val = m_val.max(sc);
                        scores.push((key, sc));
                    }
                    let mut l_val = (sink_v - m_val).exp();
                    let mut acc = vec![0.0f64; hd];
                    for (key, sc) in scores {
                        let w = (sc - m_val).exp();
                        l_val += w;
                        let v_off = key * kv_dim + kh * hd;
                        for d in 0..hd {
                            acc[d] += w * (v_ref[v_off + d] as f64);
                        }
                    }
                    for d in 0..hd {
                        let g = gate_f[q_off + d] as f64;
                        let sig = 1.0 / (1.0 + (-g).exp());
                        out[q_off + d] = ((acc[d] / l_val) * sig) as f32;
                    }
                }
            }
            out
        };

        let max_slots = 512usize;
        let split_v = device.buffer(max_slots * q_heads * hd * 4).unwrap();
        let split_ml = device.buffer(max_slots * q_heads * 2 * 4).unwrap();
        let split_scratch = RelPosAttnSplitScratch {
            partial_v: &split_v,
            partial_ml: &split_ml,
            max_slots_per_head: max_slots,
        };

        // 1. Linear direct-DMA `bfloat` Split-KV across `M = 6`, `M = 8` (1 block) & `M = 12` (2 blocks):
        for (m_q, win, use_log) in [
            (6usize, Some(280usize), false),
            (8usize, None, true),
            (12usize, Some(280usize), false),
            (12usize, None, true),
        ] {
            let s_pos = total_len - m_q;
            let q_f = prng_f32(m_q * q_heads * hd, 0x6100 + m_q as u64, 0.5);
            let r_f = prng_f32(m_q * q_heads * d_rel, 0x6200 + m_q as u64, 0.45);
            let s_f = prng_f32(m_q * q_heads, 0x6300 + m_q as u64, 1.0);
            let g_f = prng_f32(m_q * q_heads * hd, 0x6400 + m_q as u64, 0.8);
            let want = cpu_oracle(&q_f, &r_f, &s_f, &g_f, m_q, s_pos, win, use_log, None);

            let q_b = device.buffer_from_bytes(&f32_bytes(&q_f)).unwrap();
            let r_b = device.buffer_from_bytes(&f32_bytes(&r_f)).unwrap();
            let s_b = device.buffer_from_bytes(&f32_bytes(&s_f)).unwrap();
            let g_b = device.buffer_from_bytes(&f32_bytes(&g_f)).unwrap();
            let out_b = device.buffer(m_q * q_heads * hd * 4).unwrap();
            let cfg = RelPosPagedAttentionLaunch {
                num_queries: m_q,
                num_q_heads: q_heads,
                num_kv_heads: kv_heads,
                head_dim: hd,
                start_pos: s_pos,
                window_size: win,
                layout,
                attn_layer,
                pool: pool.buffer(),
                page_table: &pt_buf,
                max_pages: pages_cnt,
                q: &q_b,
                f32_batch_kv: None,
                qk_clip: Some((q_clip_thr, Some(&q_scale_buf), false)),
                value_rms_norm_eps: None,
                rel_pos: Some(RelPosBiasLaunch {
                    r_queries: &r_b,
                    rel_proj: &rel_proj_buf,
                    rel_dim: d_rel,
                    rel_extent,
                    clip_threshold: Some(r_clip_thr),
                    clip_scale: Some(&r_scale_buf),
                }),
                sinks: Some(&s_b),
                attn_gate: Some(&g_b),
                log_scale: use_log.then_some((log_floor, log_alpha)),
                out: &out_b,
            };

            let enc = device.encode().unwrap();
            encode_relpos_paged_attention_bf16_kv_split(&enc, cfg, split_scratch).unwrap();
            enc.finish().unwrap();

            // Reference: FP64 CPU oracle; BF16 TensorOps Split-KV tolerance <= 5e-3.
            let diff = max_diff(&out_b.read_f32().unwrap(), &want);
            assert!(
                diff <= 5.0e-3,
                "tensor_gqa_split linear (m={m_q}, win={win:?}, log={use_log}) max_diff={diff} > 5e-3"
            );
        }

        // 2. Branching Tree direct-DMA `bfloat` Split-KV across `W = 12`, `W = 24`, and `W = 32`
        //    (spanning up to 4 query blocks and exercising bit 31 of `uint` `anc_mask`):
        let parents_12: &[i32] = &[-1, 0, 1, 2, 0, 4, 1, 6, 3, 4, 2, 8];
        let parents_24: &[i32] = &[
            -1, 0, 1, 2, 0, 4, 1, 6, 3, 4, 2, 8, 5, 12, 7, 14, 9, 16, 10, 18, 11, 20, 13, 22,
        ];
        let parents_32: &[i32] = &[
            -1, 0, 1, 2, 0, 4, 1, 6, 3, 4, 2, 8, 5, 12, 7, 14, 9, 16, 10, 18, 11, 20, 13, 22, 15,
            24, 17, 26, 19, 28, 21, 30,
        ];
        for parent in [parents_12, parents_24, parents_32] {
            let mut tree_meta = Vec::<(u32, u32)>::with_capacity(parent.len());
            let mut tm_u32 = Vec::<u32>::with_capacity(parent.len() * 2);
            for (r, &par) in parent.iter().enumerate() {
                let (depth, mask) = if par < 0 {
                    (0u32, 1u32 << r)
                } else {
                    let p = par as usize;
                    (tree_meta[p].0 + 1, tree_meta[p].1 | (1u32 << r))
                };
                tree_meta.push((depth, mask));
                tm_u32.push(depth);
                tm_u32.push(mask);
            }
            let tm_buf = device.buffer_from_bytes(&u32_bytes(&tm_u32)).unwrap();
            let m_tree = parent.len();
            let s_pos_tree = total_len - m_tree;

            for (win, use_log) in [(Some(280usize), false), (None, true)] {
                let q_f = prng_f32(m_tree * q_heads * hd, 0x7101 ^ (m_tree as u64), 0.5);
                let r_f = prng_f32(m_tree * q_heads * d_rel, 0x7102 ^ (m_tree as u64), 0.45);
                let s_f = prng_f32(m_tree * q_heads, 0x7103 ^ (m_tree as u64), 1.0);
                let g_f = prng_f32(m_tree * q_heads * hd, 0x7104 ^ (m_tree as u64), 0.8);
                let want = cpu_oracle(
                    &q_f,
                    &r_f,
                    &s_f,
                    &g_f,
                    m_tree,
                    s_pos_tree,
                    win,
                    use_log,
                    Some(&tree_meta),
                );

                let q_b = device.buffer_from_bytes(&f32_bytes(&q_f)).unwrap();
                let r_b = device.buffer_from_bytes(&f32_bytes(&r_f)).unwrap();
                let s_b = device.buffer_from_bytes(&f32_bytes(&s_f)).unwrap();
                let g_b = device.buffer_from_bytes(&f32_bytes(&g_f)).unwrap();
                let out_b = device.buffer(m_tree * q_heads * hd * 4).unwrap();
                let cfg = RelPosPagedAttentionLaunch {
                    num_queries: m_tree,
                    num_q_heads: q_heads,
                    num_kv_heads: kv_heads,
                    head_dim: hd,
                    start_pos: s_pos_tree,
                    window_size: win,
                    layout,
                    attn_layer,
                    pool: pool.buffer(),
                    page_table: &pt_buf,
                    max_pages: pages_cnt,
                    q: &q_b,
                    f32_batch_kv: None,
                    qk_clip: Some((q_clip_thr, Some(&q_scale_buf), false)),
                    value_rms_norm_eps: None,
                    rel_pos: Some(RelPosBiasLaunch {
                        r_queries: &r_b,
                        rel_proj: &rel_proj_buf,
                        rel_dim: d_rel,
                        rel_extent,
                        clip_threshold: Some(r_clip_thr),
                        clip_scale: Some(&r_scale_buf),
                    }),
                    sinks: Some(&s_b),
                    attn_gate: Some(&g_b),
                    log_scale: use_log.then_some((log_floor, log_alpha)),
                    out: &out_b,
                };

                let enc = device.encode().unwrap();
                encode_relpos_paged_attention_tensor_gqa_split(
                    &enc,
                    cfg,
                    split_scratch,
                    Some(&tm_buf),
                )
                .unwrap();
                enc.finish().unwrap();

                let diff = max_diff(&out_b.read_f32().unwrap(), &want);
                assert!(
                    diff <= 5.0e-3,
                    "tensor_gqa_split tree (m={m_tree}, win={win:?}, log={use_log}) max_diff={diff} > 5e-3"
                );

                // Negative control: undersized `tree_meta` buffer must be rejected immediately.
                let tiny_tm = device.buffer(4).unwrap();
                let enc_bad = device.encode().unwrap();
                assert!(encode_relpos_paged_attention_tensor_gqa_split(
                    &enc_bad,
                    cfg,
                    split_scratch,
                    Some(&tiny_tm),
                )
                .is_err());
                let _ = enc_bad.finish();

                // Negative control on `W = 32`: corrupting `anc_mask` on the final leaf must diverge.
                if m_tree == 32 && win.is_none() {
                    let mut bad_tm_u32 = tm_u32.clone();
                    bad_tm_u32[31 * 2 + 1] = 0xFFFF_FFFFu32;
                    let bad_tm_buf = device.buffer_from_bytes(&u32_bytes(&bad_tm_u32)).unwrap();
                    let enc_corrupt = device.encode().unwrap();
                    encode_relpos_paged_attention_tensor_gqa_split(
                        &enc_corrupt,
                        cfg,
                        split_scratch,
                        Some(&bad_tm_buf),
                    )
                    .unwrap();
                    enc_corrupt.finish().unwrap();
                    let corrupt_diff = max_diff(&out_b.read_f32().unwrap(), &want);
                    assert!(
                        corrupt_diff > 1.0e-2,
                        "W=32 corrupted anc_mask negative control must diverge (> 1e-2), got {corrupt_diff}"
                    );
                }
            }
        }

        // Negative control: `num_queries = 33` in tree mode must be rejected (`> 32`).
        {
            let m_over = 33usize;
            let q_b = device.buffer(m_over * q_heads * hd * 4).unwrap();
            let r_b = device.buffer(m_over * q_heads * d_rel * 4).unwrap();
            let out_b = device.buffer(m_over * q_heads * hd * 4).unwrap();
            let tm_over = device.buffer(m_over * 8).unwrap();
            let cfg_over = RelPosPagedAttentionLaunch {
                num_queries: m_over,
                num_q_heads: q_heads,
                num_kv_heads: kv_heads,
                head_dim: hd,
                start_pos: total_len - m_over,
                window_size: None,
                layout,
                attn_layer,
                pool: pool.buffer(),
                page_table: &pt_buf,
                max_pages: pages_cnt,
                q: &q_b,
                f32_batch_kv: None,
                qk_clip: Some((q_clip_thr, Some(&q_scale_buf), false)),
                value_rms_norm_eps: None,
                rel_pos: Some(RelPosBiasLaunch {
                    r_queries: &r_b,
                    rel_proj: &rel_proj_buf,
                    rel_dim: d_rel,
                    rel_extent,
                    clip_threshold: Some(r_clip_thr),
                    clip_scale: Some(&r_scale_buf),
                }),
                sinks: None,
                attn_gate: None,
                log_scale: None,
                out: &out_b,
            };
            let enc_over = device.encode().unwrap();
            assert!(
                encode_relpos_paged_attention_tensor_gqa_split(
                    &enc_over,
                    cfg_over,
                    split_scratch,
                    Some(&tm_over),
                )
                .is_err(),
                "tree mode with num_queries=33 must be rejected"
            );
            let _ = enc_over.finish();
        }

        // 3. Multi-lane (`c = 2`) BF16 batched Metal 4 Tensor Split-KV via
        //    `encode_relpos_paged_attention_split_batched_fmt`: covers causal `8+8`, `16+16`,
        //    branching trees `12+16` and `24+32` (per-lane `tree_meta` byte offset `li * 32 * 8`),
        //    mixed `16+1` (tree + 1-row decode), disjoint page tables, and corrupted lane-1
        //    `tree_meta` negative control.
        {
            use crate::nn::moe::encode_relpos_paged_attention_split_batched_fmt;

            // Build a second independent page table reversing physical page order so both lanes
            // exercise distinct page tables and distinct KV histories within the same pool.
            let pt_rev: Vec<u32> = slots.iter().copied().rev().collect();
            let pt_rev_buf = device.buffer_from_bytes(&u32_bytes(&pt_rev)).unwrap();

            // Helper to compute exact FP64 CPU reference for an arbitrary page table.
            let pool_bytes_local = pool.buffer().read_bytes();
            let cpu_oracle_pt = |pt_vec: &[u32],
                                 q_in: &[f32],
                                 r_in: &[f32],
                                 s_in: &[f32],
                                 g_in: &[f32],
                                 m: usize,
                                 start_pos: usize,
                                 win: Option<usize>,
                                 use_log: bool,
                                 tree: Option<&[(u32, u32)]>|
             -> Vec<f32> {
                let mut out = vec![0.0f32; m * q_heads * hd];
                let inv_sqrt = 1.0 / (hd as f64).sqrt();
                for qi in 0..m {
                    let (d_q, anc_mask) = match tree {
                        Some(tm) => (tm[qi].0 as usize, tm[qi].1),
                        None => (qi, u32::MAX),
                    };
                    let pos = start_pos + d_q;
                    let k_end = pos + 1;
                    let k_start = match win {
                        Some(w) if k_end > w => k_end - w,
                        _ => 0,
                    };
                    let tau = if use_log {
                        let ratio = (pos + 1) as f64 / (log_floor as f64);
                        1.0 + (log_alpha as f64) * ratio.max(1.0).ln()
                    } else {
                        1.0
                    };
                    let scan_end = if tree.is_some() { start_pos + m } else { k_end };
                    for h in 0..q_heads {
                        let kvh = h / (q_heads / kv_heads);
                        let mut q_v = [0.0f64; 128];
                        let mut q_sq = 0.0f64;
                        for d in 0..hd {
                            let val = q_in[(qi * q_heads + h) * hd + d] as f64
                                * q_scale[h * hd + d] as f64;
                            q_v[d] = val;
                            q_sq += val * val;
                        }
                        let q_fac =
                            tau * inv_sqrt * ((q_clip_thr as f64) / (q_sq.sqrt() + 1e-6)).min(1.0);
                        for v in &mut q_v {
                            *v *= q_fac;
                        }

                        let mut r_v = vec![0.0f64; d_rel];
                        let mut r_sq = 0.0f64;
                        for rc in 0..d_rel {
                            let val = r_in[(qi * q_heads + h) * d_rel + rc] as f64
                                * r_scale[h * d_rel + rc] as f64;
                            r_v[rc] = val;
                            r_sq += val * val;
                        }
                        let r_fac = tau * ((r_clip_thr as f64) / (r_sq.sqrt() + 1e-6)).min(1.0);
                        for v in &mut r_v {
                            *v *= r_fac;
                        }

                        let mut scores = Vec::<(usize, f64)>::new();
                        let mut max_s = s_in[qi * q_heads + h] as f64;
                        for k_pos in 0..scan_end {
                            let (ok, dist) = match tree {
                                Some(tm) if k_pos >= start_pos => {
                                    let tj = k_pos - start_pos;
                                    if tj < m && ((anc_mask >> tj) & 1) != 0 {
                                        let k_log = start_pos + tm[tj].0 as usize;
                                        if k_log >= k_start && k_log <= pos {
                                            (true, pos - k_log)
                                        } else {
                                            (false, 0)
                                        }
                                    } else {
                                        (false, 0)
                                    }
                                }
                                _ => {
                                    if k_pos >= k_start && k_pos <= pos {
                                        (true, pos - k_pos)
                                    } else {
                                        (false, 0)
                                    }
                                }
                            };
                            if !ok {
                                continue;
                            }
                            let pg = pt_vec[k_pos / page_size] as usize;
                            let ip = k_pos % page_size;
                            let k_off = pg * layout.slot_bytes()
                                + layout.k_offset(attn_layer) as usize
                                + ((ip * kv_heads + kvh) * hd) * 2;
                            let mut dot = 0.0f64;
                            for d in 0..hd {
                                let bits = u16::from_le_bytes([
                                    pool_bytes_local[k_off + d * 2],
                                    pool_bytes_local[k_off + d * 2 + 1],
                                ]);
                                dot += q_v[d] * bf16_bits_to_f32(bits) as f64;
                            }
                            if dist < rel_extent {
                                for (rc, &rv) in r_v.iter().enumerate() {
                                    dot += rv * rel_proj[rc * rel_extent + dist] as f64;
                                }
                            }
                            if dot > max_s {
                                max_s = dot;
                            }
                            scores.push((k_pos, dot));
                        }
                        let mut sum = (s_in[qi * q_heads + h] as f64 - max_s).exp();
                        let mut acc = [0.0f64; 128];
                        for &(k_pos, sc) in &scores {
                            let w = (sc - max_s).exp();
                            sum += w;
                            let pg = pt_vec[k_pos / page_size] as usize;
                            let ip = k_pos % page_size;
                            let v_off = pg * layout.slot_bytes()
                                + layout.v_offset(attn_layer) as usize
                                + ((ip * kv_heads + kvh) * hd) * 2;
                            for d in 0..hd {
                                let bits = u16::from_le_bytes([
                                    pool_bytes_local[v_off + d * 2],
                                    pool_bytes_local[v_off + d * 2 + 1],
                                ]);
                                acc[d] += w * bf16_bits_to_f32(bits) as f64;
                            }
                        }
                        let inv_sum = 1.0 / sum;
                        for d in 0..hd {
                            let g = g_in[(qi * q_heads + h) * hd + d] as f64;
                            let sig = 1.0 / (1.0 + (-g).exp());
                            out[(qi * q_heads + h) * hd + d] = (acc[d] * inv_sum * sig) as f32;
                        }
                    }
                }
                out
            };

            let make_tree = |len: usize, seed_flip: bool| -> Vec<(u32, u32)> {
                let mut tm = Vec::<(u32, u32)>::with_capacity(len);
                for r in 0..len {
                    if r == 0 {
                        tm.push((0u32, 1u32));
                    } else {
                        let par = if seed_flip {
                            (r - 1) / 2
                        } else {
                            r.saturating_sub(2)
                        };
                        tm.push((tm[par].0 + 1, tm[par].1 | (1u32 << r)));
                    }
                }
                tm
            };

            type C2Bf16Case = (usize, usize, Option<usize>, Option<usize>, bool, bool);
            let cases_c2: &[C2Bf16Case] = &[
                (8, 8, None, None, false, true),
                (16, 16, Some(280), None, false, false),
                (12, 16, None, Some(280), true, true),
                (24, 32, None, None, true, true),
                (16, 1, None, Some(280), true, false),
            ];
            for &(w0, w1, win0, win1, is_tree, use_log) in cases_c2 {
                let batch = w0 + w1;
                let sp0 = total_len - w0;
                let sp1 = total_len - 17 - w1;
                let q_f = prng_f32(batch * q_heads * hd, 0x8100 ^ (batch as u64), 0.5);
                let r_f = prng_f32(batch * q_heads * d_rel, 0x8200 ^ (batch as u64), 0.45);
                let s_f = prng_f32(batch * q_heads, 0x8300 ^ (batch as u64), 1.0);
                let g_f = prng_f32(batch * q_heads * hd, 0x8400 ^ (batch as u64), 0.8);

                let tm0 = is_tree.then(|| make_tree(w0, false));
                let tm1 = is_tree.then(|| make_tree(w1, true));
                let mut tm_flat = vec![0u32; 2 * 32 * 2];
                if let (Some(t0), Some(t1)) = (tm0.as_ref(), tm1.as_ref()) {
                    for (r, &(d, m)) in t0.iter().enumerate() {
                        tm_flat[r * 2] = d;
                        tm_flat[r * 2 + 1] = m;
                    }
                    for (r, &(d, m)) in t1.iter().enumerate() {
                        tm_flat[(32 + r) * 2] = d;
                        tm_flat[(32 + r) * 2 + 1] = m;
                    }
                }
                let tm_buf = device.buffer_from_bytes(&u32_bytes(&tm_flat)).unwrap();

                let want0 = cpu_oracle_pt(
                    &slots,
                    &q_f[..w0 * q_heads * hd],
                    &r_f[..w0 * q_heads * d_rel],
                    &s_f[..w0 * q_heads],
                    &g_f[..w0 * q_heads * hd],
                    w0,
                    sp0,
                    win0,
                    use_log,
                    tm0.as_deref(),
                );
                let want1 = cpu_oracle_pt(
                    &pt_rev,
                    &q_f[w0 * q_heads * hd..],
                    &r_f[w0 * q_heads * d_rel..],
                    &s_f[w0 * q_heads..],
                    &g_f[w0 * q_heads * hd..],
                    w1,
                    sp1,
                    win1,
                    use_log,
                    tm1.as_deref(),
                );

                let q_b = device.buffer_from_bytes(&f32_bytes(&q_f)).unwrap();
                let r_b = device.buffer_from_bytes(&f32_bytes(&r_f)).unwrap();
                let s_b = device.buffer_from_bytes(&f32_bytes(&s_f)).unwrap();
                let g_b = device.buffer_from_bytes(&f32_bytes(&g_f)).unwrap();
                let out_b = device.buffer(batch * q_heads * hd * 4).unwrap();
                let lanes = [
                    RelPosPagedLaneSlice {
                        row_offset: 0,
                        rows: w0,
                        start_pos: sp0,
                        window_size: win0,
                        page_table: &pt_buf,
                        max_pages: pages_cnt,
                    },
                    RelPosPagedLaneSlice {
                        row_offset: w0,
                        rows: w1,
                        start_pos: sp1,
                        window_size: win1,
                        page_table: &pt_rev_buf,
                        max_pages: pages_cnt,
                    },
                ];
                let base_cfg = RelPosPagedAttentionLaunch {
                    num_queries: batch,
                    num_q_heads: q_heads,
                    num_kv_heads: kv_heads,
                    head_dim: hd,
                    start_pos: 0,
                    window_size: None,
                    layout,
                    attn_layer,
                    pool: pool.buffer(),
                    page_table: &pt_buf,
                    max_pages: pages_cnt,
                    q: &q_b,
                    f32_batch_kv: None,
                    qk_clip: Some((q_clip_thr, Some(&q_scale_buf), false)),
                    value_rms_norm_eps: None,
                    rel_pos: Some(RelPosBiasLaunch {
                        r_queries: &r_b,
                        rel_proj: &rel_proj_buf,
                        rel_dim: d_rel,
                        rel_extent,
                        clip_threshold: Some(r_clip_thr),
                        clip_scale: Some(&r_scale_buf),
                    }),
                    sinks: Some(&s_b),
                    attn_gate: Some(&g_b),
                    log_scale: use_log.then_some((log_floor, log_alpha)),
                    out: &out_b,
                };

                let enc = device.encode().unwrap();
                encode_relpos_paged_attention_split_batched_fmt(
                    &enc,
                    base_cfg,
                    &lanes,
                    split_scratch,
                    is_tree.then_some(&tm_buf),
                )
                .unwrap();
                enc.finish().unwrap();

                let got = out_b.read_f32().unwrap();
                let d0 = max_diff(&got[..w0 * q_heads * hd], &want0);
                let d1 = max_diff(&got[w0 * q_heads * hd..], &want1);
                assert!(
                    d0 <= 5.0e-3 && d1 <= 5.0e-3,
                    "BF16 c=2 split_batched (w={w0}+{w1}, tree={is_tree}, log={use_log}) d0={d0} d1={d1} > 5e-3"
                );

                // Negative control on `24+32` tree: corrupt lane 1's `tree_meta` at byte offset
                // `1 * 32 * 8` -> lane 1 MUST diverge > 1e-2 while lane 0 stays bit-identical!
                if w0 == 24 && w1 == 32 && is_tree {
                    let mut bad_flat = tm_flat.clone();
                    bad_flat[(32 + 31) * 2 + 1] = 0xFFFF_FFFFu32;
                    let bad_tm_buf = device.buffer_from_bytes(&u32_bytes(&bad_flat)).unwrap();
                    let out_bad = device.buffer(batch * q_heads * hd * 4).unwrap();
                    let bad_cfg = RelPosPagedAttentionLaunch {
                        out: &out_bad,
                        ..base_cfg
                    };
                    let enc_b = device.encode().unwrap();
                    encode_relpos_paged_attention_split_batched_fmt(
                        &enc_b,
                        bad_cfg,
                        &lanes,
                        split_scratch,
                        Some(&bad_tm_buf),
                    )
                    .unwrap();
                    enc_b.finish().unwrap();
                    let got_bad = out_bad.read_f32().unwrap();
                    let lane0_drift =
                        max_diff(&got_bad[..w0 * q_heads * hd], &got[..w0 * q_heads * hd]);
                    let lane1_corrupt = max_diff(&got_bad[w0 * q_heads * hd..], &want1);
                    assert_eq!(
                        lane0_drift, 0.0,
                        "lane 1 tree_meta corruption must not affect lane 0"
                    );
                    assert!(
                        lane1_corrupt > 1.0e-2,
                        "corrupted lane 1 tree_meta at offset 32*8 must diverge > 1e-2, got {lane1_corrupt}"
                    );
                }
            }
        }
        drop(pages);
    }

    #[test]
    fn choose_relpos_bf16_tensor_split_plan_routes_prefix_tail_wave_and_fallback() {
        // W = 8 (BQ = 32, q_blocks = 1, 8 KV heads): 160-TG prefix (20 splits) + 80-TG tail (10 splits).
        assert_eq!(
            choose_relpos_bf16_tensor_split_plan(8, 1, 2344, 2311, 33, 8, 768, false, true),
            RelPosBf16SplitPlan::PrefixTail {
                prefix_splits: 20,
                prefix_pps: 116,
                tail_splits: 9,
                tail_pps: 4,
            }
        );
        // W = 16 (BQ = 64, q_blocks = 1, 8 KV heads): 160-TG prefix (20 splits) + 9 tail splits.
        assert_eq!(
            choose_relpos_bf16_tensor_split_plan(8, 1, 2344, 2311, 33, 16, 768, true, true),
            RelPosBf16SplitPlan::PrefixTail {
                prefix_splits: 20,
                prefix_pps: 116,
                tail_splits: 9,
                tail_pps: 4,
            }
        );
        // W = 32 (BQ = 64, q_blocks = 2, 8 KV heads): 10 prefix splits (160 TGs) + 5 tail splits.
        assert_eq!(
            choose_relpos_bf16_tensor_split_plan(8, 2, 2345, 2311, 34, 32, 768, true, true),
            RelPosBf16SplitPlan::PrefixTail {
                prefix_splits: 10,
                prefix_pps: 232,
                tail_splits: 5,
                tail_pps: 7,
            }
        );
        // M = 512 (base_groups = 192): wave-quantized prefix s = 3 (576 TGs, 90% fill) + 1 tail split.
        assert_eq!(
            choose_relpos_bf16_tensor_split_plan(8, 24, 2204, 2155, 49, 512, 2048, true, true),
            RelPosBf16SplitPlan::PrefixTail {
                prefix_splits: 3,
                prefix_pps: 719,
                tail_splits: 1,
                tail_pps: 49,
            }
        );
        // M = 1024 (base_groups = 384): wave-quantized prefix s = 2 (768 TGs, 96% fill) + 1 tail split.
        assert_eq!(
            choose_relpos_bf16_tensor_split_plan(8, 48, 2220, 2155, 65, 1024, 4096, true, true),
            RelPosBf16SplitPlan::PrefixTail {
                prefix_splits: 2,
                prefix_pps: 1078,
                tail_splits: 1,
                tail_pps: 65,
            }
        );
        // Short context (`prefix_pages < 256`) stays Unified (`s = 1` on saturated query grids).
        assert_eq!(
            choose_relpos_bf16_tensor_split_plan(8, 24, 144, 96, 48, 512, 2048, true, true),
            RelPosBf16SplitPlan::Unified {
                splits: 1,
                pages_per_split: 144,
            }
        );
        // Tight scratch capacity clamps cleanly without overflowing `max_slots_per_head`.
        let tight = choose_relpos_bf16_tensor_split_plan(8, 1, 2344, 2311, 33, 16, 128, true, true);
        let used_splits = match tight {
            RelPosBf16SplitPlan::Unified { splits, .. } => splits,
            RelPosBf16SplitPlan::PrefixTail {
                prefix_splits,
                tail_splits,
                ..
            } => prefix_splits + tail_splits,
        };
        assert!(
            used_splits * 16 <= 128,
            "splits={used_splits} exceeded scratch"
        );
    }

    #[test]
    fn relpos_paged_bf16_tensor_gqa_split_prefix_tail_nan_safe_and_negative_controls() {
        use super::super::loop_ops::{
            encode_kv_prep_paged_batched_bf16, required_loop_ops_kernels, RelPosAttnSplitScratch,
            RelPosBiasLaunch, RelPosPagedAttentionLaunch, RelPosPagedLaneSlice,
        };
        use crate::kv_pool::{KvFormat, KvPagePool, KvPoolLayout};

        let device = Device::open(&required_loop_ops_kernels()).unwrap();
        if device
            .max_threads_per_threadgroup(
                ATTN_RELPOS_PAGED_BF16_TENSOR_GQA_SPLIT_PREFIX_HD128_KERNEL,
            )
            .is_none()
            || device
                .max_threads_per_threadgroup(
                    ATTN_RELPOS_PAGED_BF16_TENSOR_GQA64_SPLIT_PREFIX_HD128_KERNEL,
                )
                .is_none()
        {
            return;
        }

        let q_heads = 6usize;
        let kv_heads = 2usize; // GQA = 3
        let hd = 128usize;
        let d_rel = 16usize;
        let rel_extent = 128usize;
        let page_size = 32usize;
        let kv_dim = kv_heads * hd;

        // Unaligned prefix length (`start_pos = 8405`, `8405 % 32 == 21`) guarantees
        // `prefix_pages = (8405 + 1 - 128) / 32 = 258 >= 256` so `PrefixTail` executes.
        let start_pos = 8_405usize;
        let max_m = 32usize;
        let total_cap = start_pos + max_m;
        let pages_cnt = total_cap.div_ceil(page_size);

        let layout = KvPoolLayout::new(KvFormat::Bf16, 1, page_size, kv_heads, hd).unwrap();
        let pool = KvPagePool::new(&device, layout, pages_cnt + 2).unwrap();
        let mut pages = Vec::with_capacity(pages_cnt);
        let mut slots = Vec::with_capacity(pages_cnt);
        for _ in 0..pages_cnt {
            let p = pool.allocate().unwrap();
            slots.push(p.slot_id());
            pages.push(p);
        }
        // Reverse physical page order to exercise non-monotonic page tables.
        slots.reverse();
        let pt_buf = device.buffer_from_bytes(&u32_bytes(&slots)).unwrap();

        let k_raw = prng_f32(total_cap * kv_dim, 0x9101, 0.35);
        let v_raw = prng_f32(total_cap * kv_dim, 0x9102, 0.35);
        let q_scale = prng_f32(q_heads * hd, 0x9104, 0.25)
            .into_iter()
            .map(|v| 0.85 + v.abs())
            .collect::<Vec<_>>();
        let r_scale = prng_f32(q_heads * d_rel, 0x9105, 0.25)
            .into_iter()
            .map(|v| 0.85 + v.abs())
            .collect::<Vec<_>>();
        let rel_proj = prng_f32(d_rel * rel_extent, 0x9106, 0.25);
        let q_clip_thr = 3.5f32;
        let k_clip_thr = 4.0f32;
        let r_clip_thr = 2.5f32;
        let v_eps = 1.0e-5f32;
        let log_floor = 64usize;
        let log_alpha = 0.20f32;

        let bf16_rt = |v: f32| -> f32 { f32::from_bits(v.to_bits() & 0xFFFF_0000) };
        let mut k_ref = vec![0.0f32; total_cap * kv_dim];
        let mut v_ref = vec![0.0f32; total_cap * kv_dim];
        for t in 0..total_cap {
            for kh in 0..kv_heads {
                let base = t * kv_dim + kh * hd;
                let mut ksq = 0.0f64;
                let mut vsq = 0.0f64;
                for d in 0..hd {
                    let kv = k_raw[base + d] as f64;
                    let vv = v_raw[base + d] as f64;
                    ksq += kv * kv;
                    vsq += vv * vv;
                }
                let kfac = (k_clip_thr as f64 / (ksq.sqrt() + 1.0e-6)).min(1.0);
                let vinv = 1.0 / (vsq / (hd as f64) + v_eps as f64).sqrt();
                for d in 0..hd {
                    k_ref[base + d] = bf16_rt((k_raw[base + d] as f64 * kfac) as f32);
                    v_ref[base + d] = bf16_rt((v_raw[base + d] as f64 * vinv) as f32);
                }
            }
        }

        let q_scale_buf = device.buffer_from_bytes(&f32_bytes(&q_scale)).unwrap();
        let r_scale_buf = device.buffer_from_bytes(&f32_bytes(&r_scale)).unwrap();
        let rel_proj_buf = device.buffer_from_bytes(&f32_bytes(&rel_proj)).unwrap();
        let max_slots = 1024usize;
        let partial_v = device.buffer(max_slots * q_heads * hd * 4).unwrap();
        let partial_ml = device.buffer(max_slots * q_heads * 2 * 4).unwrap();
        let split_scratch = RelPosAttnSplitScratch {
            partial_v: &partial_v,
            partial_ml: &partial_ml,
            max_slots_per_head: max_slots,
        };

        let cpu_ref = |q_f: &[f32],
                       r_f: &[f32],
                       s_f: &[f32],
                       g_f: &[f32],
                       m: usize,
                       tree: Option<&[(usize, u32)]>|
         -> Vec<f32> {
            let mut out = vec![0.0f32; m * q_heads * hd];
            let k_total = start_pos + m;
            let inv_sqrt_hd = 1.0f64 / (hd as f64).sqrt();
            for qi in 0..m {
                let (dq, anc) = tree.map_or((qi, u32::MAX), |tm| tm[qi]);
                let pos = start_pos + dq;
                let tau = 1.0f64
                    + (log_alpha as f64) * ((pos + 1) as f64 / log_floor as f64).max(1.0).ln();
                for h in 0..q_heads {
                    let kh = h / (q_heads / kv_heads);
                    let q_off = (qi * q_heads + h) * hd;
                    let mut qv = vec![0.0f64; hd];
                    let mut qsq = 0.0f64;
                    for d in 0..hd {
                        let v = (q_f[q_off + d] * q_scale[h * hd + d]) as f64;
                        qv[d] = v;
                        qsq += v * v;
                    }
                    let qfac =
                        tau * inv_sqrt_hd * ((q_clip_thr as f64) / (qsq.sqrt() + 1.0e-6)).min(1.0);
                    for v in &mut qv {
                        *v = bf16_rt((*v * qfac) as f32) as f64;
                    }

                    let r_off = (qi * q_heads + h) * d_rel;
                    let mut rv = vec![0.0f64; d_rel];
                    let mut rsq = 0.0f64;
                    for rc in 0..d_rel {
                        let v = (r_f[r_off + rc] * r_scale[h * d_rel + rc]) as f64;
                        rv[rc] = v;
                        rsq += v * v;
                    }
                    let rfac = tau * ((r_clip_thr as f64) / (rsq.sqrt() + 1.0e-6)).min(1.0);
                    for v in &mut rv {
                        *v *= rfac;
                    }

                    let mut scores = Vec::with_capacity(k_total);
                    let mut max_s = s_f[qi * q_heads + h] as f64;
                    for k in 0..k_total {
                        let (vis, dist) = if let Some(tm) = tree {
                            if k < start_pos {
                                (true, pos - k)
                            } else {
                                let tj = k - start_pos;
                                if ((anc >> tj) & 1) != 0 {
                                    let k_log = start_pos + tm[tj].0;
                                    if k_log <= pos {
                                        (true, pos - k_log)
                                    } else {
                                        (false, 0)
                                    }
                                } else {
                                    (false, 0)
                                }
                            }
                        } else if k <= pos {
                            (true, pos - k)
                        } else {
                            (false, 0)
                        };
                        if !vis {
                            scores.push(f64::NEG_INFINITY);
                            continue;
                        }
                        let k_off = k * kv_dim + kh * hd;
                        let mut dot = 0.0f64;
                        for d in 0..hd {
                            dot += qv[d] * (k_ref[k_off + d] as f64);
                        }
                        if dist < rel_extent {
                            for rc in 0..d_rel {
                                dot += rv[rc] * (rel_proj[rc * rel_extent + dist] as f64);
                            }
                        }
                        if dot > max_s {
                            max_s = dot;
                        }
                        scores.push(dot);
                    }
                    let mut denom = ((s_f[qi * q_heads + h] as f64) - max_s).exp();
                    let mut acc = vec![0.0f64; hd];
                    for (k, &sc) in scores.iter().enumerate() {
                        if sc == f64::NEG_INFINITY {
                            continue;
                        }
                        let w = (sc - max_s).exp();
                        denom += w;
                        let v_off = k * kv_dim + kh * hd;
                        for d in 0..hd {
                            acc[d] += w * (v_ref[v_off + d] as f64);
                        }
                    }
                    for d in 0..hd {
                        let g = g_f[q_off + d] as f64;
                        let sig = 1.0 / (1.0 + (-g).exp());
                        out[q_off + d] = ((acc[d] / denom) * sig) as f32;
                    }
                }
            }
            out
        };

        let k_buf_all = device.buffer_from_bytes(&f32_bytes(&k_raw)).unwrap();
        let v_buf_all = device.buffer_from_bytes(&f32_bytes(&v_raw)).unwrap();
        let max_diff = |a: &[f32], b: &[f32]| -> f32 {
            a.iter()
                .zip(b.iter())
                .map(|(x, y)| (x - y).abs())
                .fold(0.0f32, f32::max)
        };

        for &(m, is_tree) in &[
            (8usize, false),
            (8usize, true),
            (16usize, false),
            (16usize, true),
            (32usize, false),
            (32usize, true),
        ] {
            let valid_len = start_pos + m;
            let active_pages = valid_len.div_ceil(page_size);
            // Poison the entire final page with BF16 quiet NaN (`0x7FC0`) BEFORE writing the
            // `valid_len % page_size` live tokens so unused tail slots hold NaN in both K and V.
            let last_slot = slots[active_pages - 1] as usize;
            let slot_bytes = layout.slot_bytes();
            let mut nan_slot = vec![0u8; slot_bytes];
            for chunk in nan_slot.as_chunks_mut::<2>().0 {
                *chunk = 0x7FC0u16.to_le_bytes();
            }
            let mut nan_view = pool
                .buffer()
                .byte_slice(last_slot * slot_bytes, slot_bytes)
                .unwrap();
            nan_view.write_bytes(&nan_slot).unwrap();

            let enc_prep = device.encode().unwrap();
            encode_kv_prep_paged_batched_bf16(
                &enc_prep,
                &k_buf_all,
                &v_buf_all,
                pool.buffer(),
                layout,
                0,
                valid_len,
                k_clip_thr,
                v_eps,
                &[RelPosPagedLaneSlice {
                    row_offset: 0,
                    rows: valid_len,
                    start_pos: 0,
                    window_size: None,
                    page_table: &pt_buf,
                    max_pages: pages_cnt,
                }],
            )
            .unwrap();
            enc_prep.finish().unwrap();

            let q_f = prng_f32(m * q_heads * hd, 0x9201 + m as u64, 0.35);
            let r_f = prng_f32(m * q_heads * d_rel, 0x9202 + m as u64, 0.35);
            let s_f = prng_f32(m * q_heads, 0x9203 + m as u64, 0.5);
            let g_f = prng_f32(m * q_heads * hd, 0x9204 + m as u64, 0.6);

            let tree_pairs: Vec<(usize, u32)> = (0..m)
                .map(|i| {
                    if i == 0 {
                        (0, 1u32)
                    } else if i % 3 == 1 {
                        (1, 1u32 | (1u32 << i))
                    } else {
                        let parent = i - 1;
                        let p_mask = if parent == 0 {
                            1u32
                        } else if parent % 3 == 1 {
                            1u32 | (1u32 << parent)
                        } else {
                            1u32 | (1u32 << (parent - 1)) | (1u32 << parent)
                        };
                        let depth = p_mask.count_ones() as usize;
                        (depth, p_mask | (1u32 << i))
                    }
                })
                .collect();
            let mut tm_u32 = Vec::with_capacity(m * 2);
            for &(d, mask) in &tree_pairs {
                tm_u32.push(d as u32);
                tm_u32.push(mask);
            }
            let tm_buf = device.buffer_from_bytes(&u32_bytes(&tm_u32)).unwrap();

            let q_b = device.buffer_from_bytes(&f32_bytes(&q_f)).unwrap();
            let r_b = device.buffer_from_bytes(&f32_bytes(&r_f)).unwrap();
            let s_b = device.buffer_from_bytes(&f32_bytes(&s_f)).unwrap();
            let g_b = device.buffer_from_bytes(&f32_bytes(&g_f)).unwrap();
            let out_b = device.buffer(m * q_heads * hd * 4).unwrap();

            let cfg = RelPosPagedAttentionLaunch {
                num_queries: m,
                num_q_heads: q_heads,
                num_kv_heads: kv_heads,
                head_dim: hd,
                start_pos,
                window_size: None,
                layout,
                attn_layer: 0,
                pool: pool.buffer(),
                page_table: &pt_buf,
                max_pages: pages_cnt,
                q: &q_b,
                f32_batch_kv: None,
                qk_clip: Some((q_clip_thr, Some(&q_scale_buf), false)),
                value_rms_norm_eps: None,
                rel_pos: Some(RelPosBiasLaunch {
                    r_queries: &r_b,
                    rel_proj: &rel_proj_buf,
                    rel_dim: d_rel,
                    rel_extent,
                    clip_threshold: Some(r_clip_thr),
                    clip_scale: Some(&r_scale_buf),
                }),
                sinks: Some(&s_b),
                attn_gate: Some(&g_b),
                log_scale: Some((log_floor, log_alpha)),
                out: &out_b,
            };

            let enc = device.encode().unwrap();
            encode_relpos_paged_attention_tensor_gqa_split(
                &enc,
                cfg,
                split_scratch,
                is_tree.then_some(&tm_buf),
            )
            .unwrap();
            enc.finish().unwrap();

            let got = out_b.read_f32().unwrap();
            assert!(
                got.iter().all(|v| v.is_finite()),
                "NaN/Inf leaked from poisoned tail slots (m={m}, tree={is_tree})"
            );
            let want = cpu_ref(
                &q_f,
                &r_f,
                &s_f,
                &g_f,
                m,
                is_tree.then_some(&tree_pairs[..]),
            );
            let diff = max_diff(&got, &want);
            assert!(
                diff <= 5.0e-3,
                "BF16 PrefixTail (m={m}, tree={is_tree}, start_pos={start_pos}) max_diff={diff} > 5e-3"
            );

            // Negative control on `W = 16` tree: corrupt page 0 inside the pure-prefix range
            // (`< prefix_pages`) and confirm the combined output diverges cleanly (`> 1e-2`).
            if m == 16 && is_tree {
                let p0_slot = slots[0] as usize;
                let mut corrupt_page = vec![0u8; slot_bytes];
                let big_bf16 = f32_to_bf16_bits(16.0f32).to_le_bytes();
                for chunk in corrupt_page.as_chunks_mut::<2>().0 {
                    *chunk = big_bf16;
                }
                let mut corrupt_view = pool
                    .buffer()
                    .byte_slice(p0_slot * slot_bytes, slot_bytes)
                    .unwrap();
                corrupt_view.write_bytes(&corrupt_page).unwrap();
                let out_corrupt = device.buffer(m * q_heads * hd * 4).unwrap();
                let cfg_c = RelPosPagedAttentionLaunch {
                    out: &out_corrupt,
                    ..cfg
                };
                let enc_c = device.encode().unwrap();
                encode_relpos_paged_attention_tensor_gqa_split(
                    &enc_c,
                    cfg_c,
                    split_scratch,
                    Some(&tm_buf),
                )
                .unwrap();
                enc_c.finish().unwrap();
                let corrupt_diff = max_diff(&out_corrupt.read_f32().unwrap(), &want);
                assert!(
                    corrupt_diff > 1.0e-2,
                    "prefix-page corruption negative control must diverge (> 1e-2), got {corrupt_diff}"
                );
            }
        }
        drop(pages);
    }

    #[test]
    #[ignore = "GPU performance sweep requiring Apple10 Metal 4 device"]
    fn bench_relpos_paged_bf16_tensor_gqa_split_sweep() {
        use super::super::loop_ops::{
            required_loop_ops_kernels, RelPosAttnSplitScratch, RelPosBiasLaunch,
            RelPosPagedAttentionLaunch,
        };
        use crate::kv_pool::{KvFormat, KvPagePool, KvPoolLayout};

        let device = Device::open(&required_loop_ops_kernels()).unwrap();
        if device
            .max_threads_per_threadgroup(ATTN_RELPOS_PAGED_TENSOR_GQA_SPLIT_HD128_KERNEL)
            .is_none()
        {
            return;
        }

        let q_heads = 24usize;
        let kv_heads = 8usize;
        let hd = 128usize;
        let d_rel = 16usize;
        let rel_extent = 1024usize;
        let page_size = 32usize;
        let max_kv = 75_000usize;
        let max_q = 1024usize;
        let max_pages = (max_kv + max_q).div_ceil(page_size);

        let layout = KvPoolLayout::new(KvFormat::Bf16, 1, page_size, kv_heads, hd).unwrap();
        let pool = KvPagePool::new(&device, layout, max_pages + 4).unwrap();
        let pages: Vec<_> = (0..max_pages).map(|_| pool.allocate().unwrap()).collect();
        let pt_u32: Vec<u32> = pages.iter().map(|p| p.slot_id()).collect();
        let pt_buf = device.buffer_from_bytes(&u32_bytes(&pt_u32)).unwrap();

        let q_buf = device.buffer(max_q * q_heads * hd * 4).unwrap();
        let r_buf = device.buffer(max_q * q_heads * d_rel * 4).unwrap();
        let q_scale = device.buffer(q_heads * hd * 4).unwrap();
        let r_scale = device.buffer(q_heads * d_rel * 4).unwrap();
        let rel_proj = device.buffer(d_rel * rel_extent * 4).unwrap();
        let sinks = device.buffer(max_q * q_heads * 4).unwrap();
        let gate = device.buffer(max_q * q_heads * hd * 4).unwrap();
        let out_f32 = device.buffer(max_q * q_heads * hd * 4).unwrap();
        let out_f16 = device.buffer(max_q * q_heads * hd * 2).unwrap();

        let mut tm_u32 = Vec::with_capacity(32 * 2);
        for i in 0..32u32 {
            tm_u32.push(i);
            tm_u32.push(if i == 31 {
                u32::MAX
            } else {
                (1u32 << (i + 1)) - 1
            });
        }
        let tm_buf = device.buffer_from_bytes(&u32_bytes(&tm_u32)).unwrap();

        let max_slots = 3072usize;
        let partial_v = device.buffer(max_slots * q_heads * hd * 4).unwrap();
        let partial_ml = device.buffer(max_slots * q_heads * 2 * 4).unwrap();
        let split_scratch = RelPosAttnSplitScratch {
            partial_v: &partial_v,
            partial_ml: &partial_ml,
            max_slots_per_head: max_slots,
        };
        let (_, _, q_packed_bytes) =
            relpos_gqa_tensor_scratch_plan(max_q, q_heads, kv_heads).unwrap();
        let q_packed = device.buffer(q_packed_bytes).unwrap();

        let run_bench = |label: &str, iters: usize, f: &dyn Fn()| {
            for _ in 0..3 {
                f();
            }
            let mut times_ms = Vec::with_capacity(iters);
            for _ in 0..iters {
                let t0 = Instant::now();
                f();
                times_ms.push(t0.elapsed().as_secs_f64() * 1e3);
            }
            times_ms.sort_by(|a, b| a.total_cmp(b));
            let med = times_ms[times_ms.len() / 2];
            let min = times_ms[0];
            eprintln!("[bf16_split_bench] {label:<42} min={min:7.3} ms  med={med:7.3} ms");
        };

        let make_cfg =
            |m: usize, start_pos: usize, win: Option<usize>| RelPosPagedAttentionLaunch {
                num_queries: m,
                num_q_heads: q_heads,
                num_kv_heads: kv_heads,
                head_dim: hd,
                start_pos,
                window_size: win,
                layout,
                attn_layer: 0,
                pool: pool.buffer(),
                page_table: &pt_buf,
                max_pages: (start_pos + m).div_ceil(page_size),
                q: &q_buf,
                f32_batch_kv: None,
                qk_clip: Some((3.5, Some(&q_scale), false)),
                value_rms_norm_eps: None,
                rel_pos: Some(RelPosBiasLaunch {
                    r_queries: &r_buf,
                    rel_proj: &rel_proj,
                    rel_dim: d_rel,
                    rel_extent,
                    clip_threshold: Some(2.5),
                    clip_scale: Some(&r_scale),
                }),
                sinks: Some(&sinks),
                attn_gate: Some(&gate),
                log_scale: win.is_none().then_some((64, 0.25)),
                out: &out_f32,
            };

        for &(m, kv, win, is_tree, label) in &[
            (8, 75_000, None, true, "W=8 tree Global KV=75000 (split)"),
            (
                8,
                75_000,
                Some(1024),
                true,
                "W=8 tree SWA-1024 KV=75000 (split)",
            ),
            (16, 75_000, None, true, "W=16 tree Global KV=75000 (split)"),
            (
                16,
                75_000,
                Some(1024),
                true,
                "W=16 tree SWA-1024 KV=75000 (split)",
            ),
            (32, 75_000, None, true, "W=32 tree Global KV=75000 (split)"),
            (
                512,
                70_000,
                None,
                false,
                "M=512 causal Global KV=70000 (split)",
            ),
            (
                512,
                4_096,
                None,
                false,
                "M=512 causal Global KV=4096 (split)",
            ),
            (
                512,
                70_000,
                Some(1024),
                false,
                "M=512 causal SWA-1024 KV=70000 (split)",
            ),
            (
                1024,
                70_000,
                None,
                false,
                "M=1024 causal Global KV=70000 (split)",
            ),
            (
                1024,
                4_096,
                None,
                false,
                "M=1024 causal Global KV=4096 (split)",
            ),
        ] {
            let cfg = make_cfg(m, kv, win);
            let scratch_for_m = RelPosAttnSplitScratch {
                max_slots_per_head: 768usize.max(m * 4),
                ..split_scratch
            };
            let iters = if m >= 512 && kv > 8192 { 7 } else { 15 };
            run_bench(label, iters, &|| {
                let enc = device.encode().unwrap();
                encode_relpos_paged_attention_tensor_gqa_split(
                    &enc,
                    cfg,
                    scratch_for_m,
                    is_tree.then_some(&tm_buf),
                )
                .unwrap();
                enc.finish().unwrap();
            });
        }

        // Compare `2x16` per-lane (exact pattern used by batched multi-lane verify).
        let cfg16 = make_cfg(16, 75_000, None);
        let scratch16 = RelPosAttnSplitScratch {
            max_slots_per_head: 768,
            ..split_scratch
        };
        run_bench("W=16+16 (2-lane) tree Global KV=75000", 15, &|| {
            let enc = device.encode().unwrap();
            encode_relpos_paged_attention_tensor_gqa_split(&enc, cfg16, scratch16, Some(&tm_buf))
                .unwrap();
            encode_relpos_paged_attention_tensor_gqa_split(&enc, cfg16, scratch16, Some(&tm_buf))
                .unwrap();
            enc.finish().unwrap();
        });

        // Baseline unsplit `gqa64` prefill reference at `M = 512, 1024`.
        for &(m, kv, label) in &[
            (512, 70_000, "M=512 causal Global KV=70000 (unsplit)"),
            (512, 4_096, "M=512 causal Global KV=4096 (unsplit)"),
            (1024, 70_000, "M=1024 causal Global KV=70000 (unsplit)"),
            (1024, 4_096, "M=1024 causal Global KV=4096 (unsplit)"),
        ] {
            let cfg = make_cfg(m, kv, None);
            let iters = if kv > 8192 { 7 } else { 15 };
            run_bench(label, iters, &|| {
                let enc = device.encode().unwrap();
                encode_relpos_paged_attention_tensor_gqa64_hd128_f16_out(
                    &enc, cfg, &q_packed, &out_f16, m,
                )
                .unwrap();
                enc.finish().unwrap();
            });
        }

        drop(pages);
    }
}
