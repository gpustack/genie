//! Fused Sparse-MoE combine + ShortConv epilogues, batched loop controllers,
//! causal-tree ShortConv/RelPos paged attention, and `KvFormat::{Fp32, Bf16, Int8}`
//! paged relative-position attention wrappers.

use mtl::{MTLComputeCommandEncoder, MTLSize};

use super::loop_ops::{
    encode_kv_prep_paged_batched_bf16, encode_relpos_paged_attention_bf16_kv,
    encode_relpos_paged_attention_bf16_kv_split,
    encode_relpos_paged_attention_bf16_kv_split_batched, AttnResParams, BatchedLaneMaxPages,
    BatchedLaneMeta, MoeActivationKind, MoeCombineParams, MoeExecParams, MoeExpertWeights,
    MoeGroupedWorkspace, MoePlanParams, MoeTensorExecParams, RelPosAttnSplitScratch,
    RelPosPagedAttentionLaunch, RelPosPagedLaneSlice, ShortConvBatchedParams, ShortConvLaneSlice,
    ATTN_FLAG_BF16_KV, ATTN_FLAG_CLIP_KEYS, ATTN_FLAG_GATE, ATTN_FLAG_LOG_SCALE, ATTN_FLAG_NORM_V,
    ATTN_FLAG_Q_CLIP, ATTN_FLAG_Q_SCALE, ATTN_FLAG_REL_CLIP, ATTN_FLAG_REL_POS,
    ATTN_FLAG_REL_SCALE, ATTN_FLAG_SINKS, ATTN_RELPOS_BF16_KV_REDUCE_KERNEL,
    ATTN_RES_SPLIT_SCRATCH_FLOATS_PER_ROW, MAX_ATTN_RES_QUERIES, MAX_ATTN_RES_STATES,
    MAX_BATCHED_STATE_LANES, MAX_LOOP_CTRL_RANK, MAX_MOE_EXPERTS, MAX_MOE_EXPERTS_BASE,
    MAX_MOE_INDIRECT_GEMV_TOKENS, MAX_RELPOS_DIM, MAX_RELPOS_HEAD_DIM, MAX_SHORTCONV_BATCHED_ROWS,
    MOE_PLAN_INDIRECT_GEMV_E512_KERNEL, MOE_PLAN_TENSOR_4B_SMALL_E512_KERNEL,
    MOE_ROUTE_TOPK_PLAN_INDIRECT_GEMV_E512_F32_KERNEL, MOE_SCAN_4B_E512_KERNEL,
    MOE_SCAN_E512_KERNEL,
};
use super::relpos_prefill::{
    encode_moe_gather_x_half, encode_relpos_paged_attention_mma_gqa_bq8_batched,
    encode_relpos_paged_attention_mma_hd128, MoeTensorPrefillScratch, MAX_RELPOS_FLASH_DIM,
    MOE_COMBINE_TOPK_BF16_KERNEL, MOE_SCAN_4B_KERNEL,
};
use super::{
    encode_bf16_to_i8_g64, encode_f32_to_i8_g64, rmsnorm_lanes, w4a8_storage_rows, Buffer, Encoder,
    GpuError, KernelFamily, MAX_THREADGROUP, SIMDGROUP_WIDTH,
};
use crate::kv_pool::{KvFormat, KvPoolLayout};

/// Fused FP32 `expert_y` top-k combine + causal `ShortConv` + ring update + residual add.
pub const MOE_COMBINE_SHORTCONV_BATCHED_F32_KERNEL: &str = "moe_combine_shortconv_batched_f32";
/// Fused BF16 `expert_y` top-k combine + causal `ShortConv` + ring update + residual add.
pub const MOE_COMBINE_SHORTCONV_BATCHED_BF16_KERNEL: &str = "moe_combine_shortconv_batched_bf16";
/// Parallel 3D prefill FP32 `expert_y` top-k combine + causal `ShortConv` + residual add.
pub const MOE_COMBINE_SHORTCONV_PREFILL_F32_KERNEL: &str = "moe_combine_shortconv_prefill_f32";
/// Parallel 3D prefill BF16 `expert_y` top-k combine + causal `ShortConv` + residual add.
pub const MOE_COMBINE_SHORTCONV_PREFILL_BF16_KERNEL: &str = "moe_combine_shortconv_prefill_bf16";
/// Prefill tail `ShortConv` ring updater from FP32 `expert_y`.
pub const MOE_COMBINE_UPDATE_RING_F32_KERNEL: &str = "moe_combine_update_ring_f32";
/// Prefill tail `ShortConv` ring updater from BF16 `expert_y`.
pub const MOE_COMBINE_UPDATE_RING_BF16_KERNEL: &str = "moe_combine_update_ring_bf16";
/// Multi-lane causal-tree `ShortConv` + ring update + optional dynamic taps + optional residual add.
pub const SHORTCONV_TREE_BATCHED_F32_KERNEL: &str = "shortconv_tree_batched_f32";
/// Single-dispatch accepted-tree compaction across all `ShortConv` rings of a session arena.
pub const SHORTCONV_COMPACT_TREE_F32_KERNEL: &str = "shortconv_compact_tree_f32";
/// Batched (`1..=4` gates) `[rms_no_gamma(cur), rms_no_gamma(msg_g)]` FP32 concatenation.
pub const LOOP_RMS_CONCAT_BATCHED_F32_KERNEL: &str = "loop_rms_concat_batched_f32";
/// Batched (`1..=4` gates) `[rms_no_gamma(cur), rms_no_gamma(msg_g)]` FP16 concatenation.
pub const LOOP_RMS_CONCAT_BATCHED_F16_KERNEL: &str = "loop_rms_concat_batched_f16";
/// Batched (`1..=4` gates) Apple10 Metal 4 TensorOps (`32 x 64`) BF16 `down` projection (`rows > 32`).
pub const LOOP_DOWN_BF16_F16A_BATCHED_TENSOR_KERNEL: &str = "loop_down_bf16_f16a_batched_tensor";
/// Batched (`1..=4` gates) Apple10 Metal 4 TensorOps (`16 x 32`) BF16 `down` projection (`16 <= rows <= 32`).
pub const LOOP_DOWN_BF16_F16A_BATCHED_TENSOR_M16_KERNEL: &str =
    "loop_down_bf16_f16a_batched_tensor_m16";
pub use super::relpos_prefill::relpos_gqa_tensor_scratch_plan;

/// Batched (`1..=4` gates) Apple10 Metal 4 TensorOps (`32 x 64`) BF16 `down` projection writing `half` (`rows > 32`).
pub const LOOP_DOWN_BF16_F16A_BATCHED_F16OUT_TENSOR_KERNEL: &str =
    "loop_down_bf16_f16a_batched_f16out_tensor";
/// Batched (`1..=4` gates) Apple10 Metal 4 TensorOps (`16 x 32`) BF16 `down` projection writing `half` (`rows > 32, rows <= 128`).
pub const LOOP_DOWN_BF16_F16A_BATCHED_F16OUT_TENSOR_M16_KERNEL: &str =
    "loop_down_bf16_f16a_batched_f16out_tensor_m16";
/// Batched (`1..=4` gates) Apple10 Metal 4 intra-TG Split-K (`SK = 4`, `16 x 16`) BF16 `down` projection writing `half` (`rows <= 32`).
pub const LOOP_DOWN_BF16_F16A_BATCHED_F16OUT_TENSOR_SK4_M16_KERNEL: &str =
    "loop_down_bf16_f16a_batched_f16out_tensor_sk4_m16";
pub const LOOP_DOWN_BF16_F16A_BATCHED_F16OUT_TENSOR_SK8_M16_KERNEL: &str =
    "loop_down_bf16_f16a_batched_f16out_tensor_sk8_m16";
/// Indexed (`grouped_tokens`) Apple10 Metal 4 `execution_simdgroup` Q4G64 Grouped MoE `w13 + SITU` (`BM = 32`).
pub const MOE_W13_Q4_IDX_TENSOR_M32_KERNEL: &str = "moe_gemm_w13_situ_q4_idx_tensor_m32";
/// Indexed (`grouped_tokens`) Apple10 Metal 4 `execution_simdgroup` Q4G64 Grouped MoE `w13 + SITU` (`BM = 16`).
pub const MOE_W13_Q4_IDX_TENSOR_M16_KERNEL: &str = "moe_gemm_w13_situ_q4_idx_tensor_m16";
/// Batched (`1..=4` gates) Apple10 Metal 4 TensorOps (`32 x 64`) BF16 loop-controller `forget + gain + tanh mix` (`rows > 32`).
pub const LOOP_CONTROLLER_MIX_BF16_F16A_BATCHED_TENSOR_KERNEL: &str =
    "loop_controller_mix_bf16_f16a_batched_tensor";
/// Batched (`1..=4` gates) Apple10 Metal 4 TensorOps (`16 x 32`) BF16 loop-controller `forget + gain + tanh mix` (`16 <= rows <= 32`).
pub const LOOP_CONTROLLER_MIX_BF16_F16A_BATCHED_TENSOR_M16_KERNEL: &str =
    "loop_controller_mix_bf16_f16a_batched_tensor_m16";
/// Batched (`1..=4` gates) small-batch (`rows <= 16`) BF16 `down` projection with exact FP32 input.
pub const LOOP_DOWN_BF16_BATCHED_ROW_F32_KERNEL: &str = "loop_down_bf16_batched_row_f32";
/// Batched (`1..=4` gates) `16 x 16 x 32` `simdgroup_float8x8` BF16 `down` projection (`rows > 16`).
pub const LOOP_DOWN_BF16_BATCHED_F32_MMA_KERNEL: &str = "loop_down_bf16_batched_f32_mma";
/// Batched (`1..=4` gates) single-row BF16 loop-controller `forget + gain + tanh mix`.
pub const LOOP_CONTROLLER_MIX_BF16_BATCHED_R1_KERNEL: &str = "loop_controller_mix_bf16_batched_r1";
/// Batched (`1..=4` gates) small-batch (`2..=16`) `simdgroup_float8x8` BF16 loop-controller mix.
pub const LOOP_CONTROLLER_MIX_BF16_BATCHED_MMA_R8_KERNEL: &str =
    "loop_controller_mix_bf16_batched_mma_r8";
/// Batched (`1..=4` gates) many-row (`> 16`) `simdgroup_float8x8` BF16 loop-controller mix.
pub const LOOP_CONTROLLER_MIX_BF16_BATCHED_MMA_KERNEL: &str =
    "loop_controller_mix_bf16_batched_mma";
/// Batched (`1..=4` gates) `RMSNorm` over `[gates, rows, hidden_size]`.
pub const RMSNORM_BATCHED_F32_KERNEL: &str = "rmsnorm_batched_f32";
/// Batched (`1..=4` gates) `RMSNorm` writing zero-padded `half` `[gates, padded_rows, hidden_size]` (+ optional `float`).
pub const RMSNORM_BATCHED_F16_PADDED_KERNEL: &str = "rmsnorm_batched_f16_padded";
/// Multi-lane fused `K` L2 clip + `V` RMSNorm + direct FP32 `KvPagePool` write.
pub const KV_PREP_PAGED_BATCHED_FP32_KERNEL: &str = "kv_prep_paged_batched_fp32";
/// Multi-lane fused `K` L2 clip + `V` RMSNorm + symmetric INT8 + FP32 scale `KvPagePool` write.
pub const KV_PREP_PAGED_BATCHED_INT8_KERNEL: &str = "kv_prep_paged_batched_int8";
/// General 8-simdgroup paged FP32 relative-position attention.
pub const ATTN_RELPOS_PAGED_FP32_KV_KERNEL: &str = "attn_relpos_paged_fp32_kv";
/// General 8-simdgroup paged INT8 relative-position attention.
pub const ATTN_RELPOS_PAGED_INT8_KV_KERNEL: &str = "attn_relpos_paged_int8_kv";
/// Single-lane GQA-shared Split-KV paged INT8 relative-position attention.
pub const ATTN_RELPOS_PAGED_INT8_KV_GQA_SPLIT_KERNEL: &str = "attn_relpos_paged_int8_kv_gqa_split";
/// Multi-lane (`1..=8`) GQA-shared Split-KV paged INT8 relative-position attention.
pub const ATTN_RELPOS_PAGED_INT8_KV_GQA_SPLIT_B8_KERNEL: &str =
    "attn_relpos_paged_int8_kv_gqa_split_b8";
/// Multi-lane (`1..=8`) causal-tree GQA-shared Split-KV paged BF16 relative-position attention.
pub const ATTN_RELPOS_PAGED_TREE_BF16_KV_GQA_SPLIT_B8_KERNEL: &str =
    "attn_relpos_paged_tree_bf16_kv_gqa_split_b8";
/// Multi-lane (`1..=8`) causal-tree GQA-shared Split-KV paged INT8 relative-position attention.
pub const ATTN_RELPOS_PAGED_TREE_INT8_KV_GQA_SPLIT_B8_KERNEL: &str =
    "attn_relpos_paged_tree_int8_kv_gqa_split_b8";
/// Multi-lane (`1..=8`) causal-tree GQA-shared Split-KV paged FP32 relative-position attention.
pub const ATTN_RELPOS_PAGED_TREE_FP32_KV_GQA_SPLIT_B8_KERNEL: &str =
    "attn_relpos_paged_tree_fp32_kv_gqa_split_b8";
/// Universal `simdgroup_half8x8` paged INT8 FlashAttention-2 (`BQ = 64, BK = 32`).
pub const ATTN_RELPOS_PAGED_MMA_INT8_HD128_KERNEL: &str = "attn_relpos_paged_mma_int8_hd128";
/// Universal `simdgroup_half8x8` paged FP32 FlashAttention-2 (`BQ = 64, BK = 32`).
pub const ATTN_RELPOS_PAGED_MMA_FP32_HD128_KERNEL: &str = "attn_relpos_paged_mma_fp32_hd128";
/// Multi-lane (`1..=8`) GQA-shared `BQ = 8` `simdgroup_half8x8` paged INT8 FlashAttention-2.
pub const ATTN_RELPOS_PAGED_MMA_GQA_BQ8_B8_INT8_HD128_KERNEL: &str =
    "attn_relpos_paged_mma_gqa_bq8_b8_int8_hd128";
/// Apple10 Metal 4 `matmul2d` paged INT8 FlashAttention-2 (`M = 32, N = 64, D = 128`).
pub const ATTN_RELPOS_PAGED_TENSOR_INT8_HD128_KERNEL: &str = "attn_relpos_paged_tensor_int8_hd128";
/// Apple10 Metal 4 GQA-2 (`M = 32, N = 64, D = 128`, `4` SGs) paged INT8 FlashAttention-2.
pub const ATTN_RELPOS_PAGED_TENSOR_GQA2_INT8_HD128_KERNEL: &str =
    "attn_relpos_paged_tensor_gqa2_int8_hd128";
/// Apple10 Metal 4 GQA (`2..=4`, `M = 64, N = 64, D = 128`, `8` SGs) paged INT8 FlashAttention-2.
pub const ATTN_RELPOS_PAGED_TENSOR_GQA_INT8_HD128_KERNEL: &str =
    "attn_relpos_paged_tensor_gqa_int8_hd128";
/// Single-TG (`256` threads) zero-atomic 4-bucket planner for `num_tokens <= 128`.
pub const MOE_PLAN_TENSOR_4B_SMALL_KERNEL: &str = "moe_plan_tensor_4b_small";
/// Multi-column (`2` `inter_col`s/SG) Q4G64 `w13 + SITU/SwiGLU` indirect GEMV (`M <= 8`).
pub const MOE_GEMV_W13_SITU_Q4_C2_R8_KERNEL: &str = "moe_gemv_w13_situ_q4_c2_r8";
/// Multi-column (`2` `inter_col`s/SG) Q4G64 `w13 + SITU/SwiGLU` indirect GEMV (`M <= 16`).
pub const MOE_GEMV_W13_SITU_Q4_C2_R16_KERNEL: &str = "moe_gemv_w13_situ_q4_c2_r16";
/// Half-warp (`16` cols/TG) Q4G64 `w2` indirect GEMV writing BF16 `expert_y` (`M == 1`).
pub const MOE_GEMV_W2_Q4_HW2_BF16_R1_KERNEL: &str = "moe_gemv_w2_q4_hw2_bf16_r1";
/// Half-warp (`16` cols/TG) Q4G64 `w2` indirect GEMV writing BF16 `expert_y` (`M <= 8`).
pub const MOE_GEMV_W2_Q4_HW2_BF16_R8_KERNEL: &str = "moe_gemv_w2_q4_hw2_bf16_r8";
/// Half-warp (`16` cols/TG) Q4G64 `w2` indirect GEMV writing BF16 `expert_y` (`M <= 16`).
pub const MOE_GEMV_W2_Q4_HW2_BF16_R16_KERNEL: &str = "moe_gemv_w2_q4_hw2_bf16_r16";
/// Hybrid scalar + `simdgroup_half8x8` MMA (`16` `inter_col`s/TG) Q4G64 `w13 + SITU/SwiGLU` (`M <= 8`).
pub const MOE_GEMV_W13_SITU_Q4_MMA_R8_KERNEL: &str = "moe_gemv_w13_situ_q4_mma_r8";
/// Hybrid half-warp + `simdgroup_half8x8` MMA (`32` cols/TG) Q4G64 `w2` BF16 `expert_y` (`M <= 8`).
pub const MOE_GEMV_W2_Q4_MMA_BF16_R8_KERNEL: &str = "moe_gemv_w2_q4_mma_bf16_r8";
/// Quarter-warp (`16` cols/TG, coalesced `uint4`) Q4G64 `w2` BF16 `expert_y` indirect GEMV (`M <= 8`).
pub const MOE_GEMV_W2_Q4_QW_BF16_R8_KERNEL: &str = "moe_gemv_w2_q4_qw_bf16_r8";
/// Unpadded `[0..count)` `FP32 -> BF16` copy kernel.
pub const COPY_F32_TO_BF16_VEC4_KERNEL: &str = "copy_f32_to_bf16_vec4";
/// Unpadded `[0..count)` `BF16 -> BF16` copy kernel.
pub const COPY_BF16_VEC4_KERNEL: &str = "copy_bf16_vec4";
/// Paired `K + V` multi-lane (`1..=8`) shift-register `ShortConv` (`rows <= 16`).
pub const SHORTCONV_KV_PAIR_BATCHED_F32_KERNEL: &str = "shortconv_kv_pair_batched_f32";
/// Half-bandwidth BF16-blocks `AttnRes` mix + optional fused `RMSNorm`.
pub const ATTN_RES_MIX_BF16_F32_KERNEL: &str = "attn_res_mix_bf16_f32";
/// Half-bandwidth BF16-blocks Pass-1 `AttnRes` scores (`rows <= 16`).
pub const ATTN_RES_SCORES_BF16_F32_KERNEL: &str = "attn_res_scores_bf16_f32";
/// Half-bandwidth BF16-blocks Pass-2 `AttnRes` combine (`rows <= 16`).
pub const ATTN_RES_COMBINE_BF16_F32_KERNEL: &str = "attn_res_combine_bf16_f32";
/// High-occupancy 4-simdgroup split-K batched BF16 `down` projection (`half -> half`).
pub const LOOP_DOWN_BF16_F16A_BATCHED_ROW_F16OUT_KERNEL: &str =
    "loop_down_bf16_f16a_batched_row_f16out";
/// Apple10 Metal 4 `4 KiB` intra-TG Split-K (`SK = 4`) `Q4G64` matmul (`rows <= 8`, `8` TGs/core).
pub const Q4_MATMUL_SG_TENSOR_SK4_R8_KERNEL: &str = "q4_matmul_sg_tensor_sk4_r8";
/// Apple10 Metal 4 `8 KiB` intra-TG Split-K (`SK = 8`) `Q4G64` matmul (`rows <= 8`, `256` threads).
pub const Q4_MATMUL_SG_TENSOR_SK8_R8_KERNEL: &str = "q4_matmul_sg_tensor_sk8_r8";
/// Apple10 Metal 4 `8 KiB` intra-TG Split-K (`SK = 4`) `Q4G64` matmul (`rows <= 16`, `128` threads).
pub const Q4_MATMUL_SG_TENSOR_SK4_M16_KERNEL: &str = "q4_matmul_sg_tensor_sk4_m16";
/// Apple10 Metal 4 `8 KiB` intra-TG Split-K (`SK = 8`) `Q4G64` matmul (`rows <= 16`, `256` threads).
pub const Q4_MATMUL_SG_TENSOR_SK8_M16_KERNEL: &str = "q4_matmul_sg_tensor_sk8_m16";
/// Apple10 Metal 4 `8 KiB` intra-TG Split-K (`SK = 4`) M-tiled `Q4G64` matmul (`rows <= 32`, `128` threads).
pub const Q4_MATMUL_SG_TENSOR_SK4_M32_KERNEL: &str = "q4_matmul_sg_tensor_sk4_m32";
/// Apple10 Metal 4 single-pass `BM = 32` (`SK = 4`) `Q4G64` matmul (`17 <= rows <= 32`, `128` threads).
pub const Q4_MATMUL_SG_TENSOR_SK4_R32_KERNEL: &str = "q4_matmul_sg_tensor_sk4_r32";
/// Apple10 Metal 4 single-pass `BM = 32` (`SK = 8`) `Q4G64` matmul (`17 <= rows <= 32`, `256` threads).
pub const Q4_MATMUL_SG_TENSOR_SK8_R32_KERNEL: &str = "q4_matmul_sg_tensor_sk8_r32";
/// Apple10 Metal 4 2D Cross-TG (`8`-way) x Intra-TG (`4`-way) `Q4G64` matmul (`rows <= 16`).
pub const Q4_MATMUL_SG_TENSOR_M16_SK8_PART_KERNEL: &str = "q4_matmul_sg_tensor_m16_sk8_part";
/// Apple10 Metal 4 single-read `BM = 32` 2D Cross-TG (`8`-way) x Intra-TG (`4`-way) `Q4G64` matmul (`17 <= rows <= 32`).
pub const Q4_MATMUL_SG_TENSOR_R32_SK8_PART_KERNEL: &str = "q4_matmul_sg_tensor_r32_sk8_part";
/// Apple10 Metal 4 fused `Q4G64` `gate + up + SwiGLU` -> raw FP16 (`rows <= 16`, `SK = 8`, `256` threads).
pub const Q4_MATMUL_GATE_UP_SWIGLU_SG_TENSOR_SK8_M16_TO_F16_KERNEL: &str =
    "q4_matmul_gate_up_swiglu_sg_tensor_sk8_m16_to_f16";
/// Apple10 Metal 4 fused 4-stream `Q4G64` HC `input_mix_up` + `sigmoid`-gated reduction (`BM = 16`).
pub const HC_UP_GATED_MIX_Q4_G64_M16_KERNEL: &str = "hc_up_gated_mix_q4_g64_m16";

/// Apple10 Metal 4 `4 KiB` intra-TG Split-K (`SK = 4`) `Q5G64` matmul (`rows <= 8`, `8` TGs/core).
pub const Q5_MATMUL_SG_TENSOR_SK4_R8_KERNEL: &str = "q5_matmul_sg_tensor_sk4_r8";
/// Apple10 Metal 4 `8 KiB` intra-TG Split-K (`SK = 8`) `Q5G64` matmul (`rows <= 8`, `256` threads).
pub const Q5_MATMUL_SG_TENSOR_SK8_R8_KERNEL: &str = "q5_matmul_sg_tensor_sk8_r8";
/// Apple10 Metal 4 `8 KiB` intra-TG Split-K (`SK = 4`) `Q5G64` matmul (`rows <= 16`, `128` threads).
pub const Q5_MATMUL_SG_TENSOR_SK4_M16_KERNEL: &str = "q5_matmul_sg_tensor_sk4_m16";
/// Apple10 Metal 4 `8 KiB` intra-TG Split-K (`SK = 8`) `Q5G64` matmul (`rows <= 16`, `256` threads).
pub const Q5_MATMUL_SG_TENSOR_SK8_M16_KERNEL: &str = "q5_matmul_sg_tensor_sk8_m16";
/// Apple10 Metal 4 `8 KiB` intra-TG Split-K (`SK = 4`) M-tiled `Q5G64` matmul (`rows <= 32`, `128` threads).
pub const Q5_MATMUL_SG_TENSOR_SK4_M32_KERNEL: &str = "q5_matmul_sg_tensor_sk4_m32";
/// Apple10 Metal 4 single-pass `BM = 32` (`SK = 4`) `Q5G64` matmul (`17 <= rows <= 32`, `128` threads).
pub const Q5_MATMUL_SG_TENSOR_SK4_R32_KERNEL: &str = "q5_matmul_sg_tensor_sk4_r32";
/// Apple10 Metal 4 single-pass `BM = 32` (`SK = 8`) `Q5G64` matmul (`17 <= rows <= 32`, `256` threads).
pub const Q5_MATMUL_SG_TENSOR_SK8_R32_KERNEL: &str = "q5_matmul_sg_tensor_sk8_r32";
/// Apple10 Metal 4 2D Cross-TG (`8`-way) x Intra-TG (`4`-way) `Q5G64` matmul (`rows <= 16`).
pub const Q5_MATMUL_SG_TENSOR_M16_SK8_PART_KERNEL: &str = "q5_matmul_sg_tensor_m16_sk8_part";
/// Apple10 Metal 4 single-read `BM = 32` 2D Cross-TG (`8`-way) x Intra-TG (`4`-way) `Q5G64` matmul (`17 <= rows <= 32`).
pub const Q5_MATMUL_SG_TENSOR_R32_SK8_PART_KERNEL: &str = "q5_matmul_sg_tensor_r32_sk8_part";
/// Apple10 Metal 4 fused `Q5G64` `gate + up + SwiGLU` -> raw FP16 (`rows <= 16`, `SK = 8`, `256` threads).
pub const Q5_MATMUL_GATE_UP_SWIGLU_SG_TENSOR_SK8_M16_TO_F16_KERNEL: &str =
    "q5_matmul_gate_up_swiglu_sg_tensor_sk8_m16_to_f16";
/// Apple10 Metal 4 fused 4-stream `Q5G64` HC `input_mix_up` + `sigmoid`-gated reduction (`BM = 16`).
pub const HC_UP_GATED_MIX_Q5_G64_M16_KERNEL: &str = "hc_up_gated_mix_q5_g64_m16";

/// Apple10 Metal 4 zero-SRAM `16 x 32 x 16` `execution_simdgroup` `Q6G64` matmul (`rows <= 32`).
pub const Q6_MATMUL_SG_TENSOR_M32_KERNEL: &str = "q6_matmul_sg_tensor_m32";
/// Apple10 Metal 4 `4 KiB` intra-TG Split-K (`SK = 4`) `Q6G64` matmul (`rows <= 8`, `8` TGs/core).
pub const Q6_MATMUL_SG_TENSOR_SK4_R8_KERNEL: &str = "q6_matmul_sg_tensor_sk4_r8";
/// Apple10 Metal 4 `8 KiB` intra-TG Split-K (`SK = 8`) `Q6G64` matmul (`rows <= 8`, `256` threads).
pub const Q6_MATMUL_SG_TENSOR_SK8_R8_KERNEL: &str = "q6_matmul_sg_tensor_sk8_r8";
/// Apple10 Metal 4 `8 KiB` intra-TG Split-K (`SK = 4`) `Q6G64` matmul (`rows <= 16`, `128` threads).
pub const Q6_MATMUL_SG_TENSOR_SK4_M16_KERNEL: &str = "q6_matmul_sg_tensor_sk4_m16";
pub use super::relpos_attention_split::{
    Q6_MATMUL_SG_TENSOR_SK4_M32_KERNEL, Q6_MATMUL_SG_TENSOR_SK4_R32_KERNEL,
    Q6_MATMUL_SG_TENSOR_SK8_M16_KERNEL, Q6_MATMUL_SG_TENSOR_SK8_R32_KERNEL,
};
/// Apple10 Metal 4 2D Cross-TG (`8`-way) x Intra-TG (`4`-way) `Q6G64` matmul (`rows <= 16`).
pub const Q6_MATMUL_SG_TENSOR_M16_SK8_PART_KERNEL: &str = "q6_matmul_sg_tensor_m16_sk8_part";
/// Apple10 Metal 4 single-read `BM = 32` 2D Cross-TG (`8`-way) x Intra-TG (`4`-way) `Q6G64` matmul (`17 <= rows <= 32`).
pub const Q6_MATMUL_SG_TENSOR_R32_SK8_PART_KERNEL: &str = "q6_matmul_sg_tensor_r32_sk8_part";
/// Apple10 Metal 4 fused `Q6G64` `gate + up + SwiGLU` -> raw FP16 (`rows <= 16`, `SK = 8`, `256` threads).
pub const Q6_MATMUL_GATE_UP_SWIGLU_SG_TENSOR_SK8_M16_TO_F16_KERNEL: &str =
    "q6_matmul_gate_up_swiglu_sg_tensor_sk8_m16_to_f16";
/// Apple10 Metal 4 fused 4-stream `Q6G64` HC `input_mix_up` + `sigmoid`-gated reduction (`BM = 16`).
pub const HC_UP_GATED_MIX_Q6_G64_M16_KERNEL: &str = "hc_up_gated_mix_q6_g64_m16";
/// Apple10 Metal 4 zero-SRAM `16 x 32 x 16` `execution_simdgroup` fused 5-way `Q6G64` matmul (`rows <= 32`).
pub const Q6_MATMUL_SG_TENSOR_SPLIT5_M32_KERNEL: &str = "q6_matmul_sg_tensor_split5_m32";
/// Apple10 Metal 4 `4 KiB` intra-TG Split-K (`SK = 4`) fused 5-way `Q6G64` matmul (`rows <= 8`, `8` TGs/core).
pub const Q6_MATMUL_SG_TENSOR_SPLIT5_SK4_R8_KERNEL: &str = "q6_matmul_sg_tensor_split5_sk4_r8";

/// Apple10 Metal 4 zero-SRAM `16 x 32 x 16` `execution_simdgroup` `Q8G64` matmul (`rows <= 32`).
pub const Q8_MATMUL_SG_TENSOR_M32_KERNEL: &str = "q8_matmul_sg_tensor_m32";
/// Apple10 Metal 4 `4 KiB` intra-TG Split-K (`SK = 4`) `Q8G64` matmul (`rows <= 8`, `8` TGs/core).
pub const Q8_MATMUL_SG_TENSOR_SK4_R8_KERNEL: &str = "q8_matmul_sg_tensor_sk4_r8";
/// Apple10 Metal 4 `8 KiB` intra-TG Split-K (`SK = 8`) `Q8G64` matmul (`rows <= 8`, `256` threads).
pub const Q8_MATMUL_SG_TENSOR_SK8_R8_KERNEL: &str = "q8_matmul_sg_tensor_sk8_r8";
/// Apple10 Metal 4 `8 KiB` intra-TG Split-K (`SK = 4`) `Q8G64` matmul (`rows <= 16`, `128` threads).
pub const Q8_MATMUL_SG_TENSOR_SK4_M16_KERNEL: &str = "q8_matmul_sg_tensor_sk4_m16";
/// Apple10 Metal 4 `8 KiB` intra-TG Split-K (`SK = 8`) `Q8G64` matmul (`rows <= 16`, `256` threads).
pub const Q8_MATMUL_SG_TENSOR_SK8_M16_KERNEL: &str = "q8_matmul_sg_tensor_sk8_m16";
/// Apple10 Metal 4 `8 KiB` intra-TG Split-K (`SK = 4`) M-tiled `Q8G64` matmul (`rows <= 32`, `128` threads).
pub const Q8_MATMUL_SG_TENSOR_SK4_M32_KERNEL: &str = "q8_matmul_sg_tensor_sk4_m32";
/// Apple10 Metal 4 single-pass `BM = 32` (`SK = 4`) `Q8G64` matmul (`17 <= rows <= 32`, `128` threads).
pub const Q8_MATMUL_SG_TENSOR_SK4_R32_KERNEL: &str = "q8_matmul_sg_tensor_sk4_r32";
/// Apple10 Metal 4 single-pass `BM = 32` (`SK = 8`) `Q8G64` matmul (`17 <= rows <= 32`, `256` threads).
pub const Q8_MATMUL_SG_TENSOR_SK8_R32_KERNEL: &str = "q8_matmul_sg_tensor_sk8_r32";
/// Apple10 Metal 4 2D Cross-TG (`8`-way) x Intra-TG (`4`-way) `Q8G64` matmul (`rows <= 16`).
pub const Q8_MATMUL_SG_TENSOR_M16_SK8_PART_KERNEL: &str = "q8_matmul_sg_tensor_m16_sk8_part";
/// Apple10 Metal 4 single-read `BM = 32` 2D Cross-TG (`8`-way) x Intra-TG (`4`-way) `Q8G64` matmul (`17 <= rows <= 32`).
pub const Q8_MATMUL_SG_TENSOR_R32_SK8_PART_KERNEL: &str = "q8_matmul_sg_tensor_r32_sk8_part";
/// Apple10 Metal 4 fused `Q8G64` `gate + up + SwiGLU` -> raw FP16 (`rows <= 16`, `SK = 8`, `256` threads).
pub const Q8_MATMUL_GATE_UP_SWIGLU_SG_TENSOR_SK8_M16_TO_F16_KERNEL: &str =
    "q8_matmul_gate_up_swiglu_sg_tensor_sk8_m16_to_f16";
/// Apple10 Metal 4 fused 4-stream `Q8G64` HC `input_mix_up` + `sigmoid`-gated reduction (`BM = 16`).
pub const HC_UP_GATED_MIX_Q8_G64_M16_KERNEL: &str = "hc_up_gated_mix_q8_g64_m16";
/// Apple10 Metal 4 fused 4-stream `Q8G64` HC `input_mix_up` + `sigmoid`-gated reduction
/// (`M_BLOCKS = 2`, `BM = 32`, single-pass weight read for `rows in 17..=32`).
pub const HC_UP_GATED_MIX_Q8_G64_R32_KERNEL: &str = "hc_up_gated_mix_q8_g64_r32";
/// Fused single-threadgroup (`256` threads) top-k router + zero-atomic indirect GEMV planner (`num_tokens <= 16`).
pub const MOE_ROUTE_TOPK_PLAN_INDIRECT_GEMV_F32_KERNEL: &str =
    "moe_route_topk_plan_indirect_gemv_f32";
/// Single-token single-simdgroup (`32` threads) zero-barrier fused top-k router + indirect GEMV planner (`E <= 256`).
pub const MOE_ROUTE_TOPK_PLAN_INDIRECT_GEMV_R1_F32_KERNEL: &str =
    "moe_route_topk_plan_indirect_gemv_r1_f32";
/// Fused single-threadgroup (`256` threads) top-k router + 4-bucket TensorOps planner (`num_tokens * top_k <= 512`, `E <= 256`).
pub const MOE_ROUTE_TOPK_PLAN_TENSOR_4B_SMALL_F32_KERNEL: &str =
    "moe_route_topk_plan_tensor_4b_small_f32";
/// Fused single-threadgroup (`512` threads) top-k router + 4-bucket TensorOps planner (`num_tokens * top_k <= 512`, `256 < E <= 512`).
pub const MOE_ROUTE_TOPK_PLAN_TENSOR_4B_SMALL_E512_F32_KERNEL: &str =
    "moe_route_topk_plan_tensor_4b_small_e512_f32";
/// `float4`-coalesced multi-lane causal-tree `ShortConv` (`kernel_size == 4`).
pub const SHORTCONV_TREE_VEC4_BATCHED_F32_KERNEL: &str = "shortconv_tree_vec4_batched_f32";
/// Paired `K + V` multi-lane (`1..=8`) causal-tree `ShortConv` (`kernel_size <= 4`).
pub const SHORTCONV_KV_PAIR_TREE_BATCHED_F32_KERNEL: &str = "shortconv_kv_pair_tree_batched_f32";
/// Fused `K + V` causal-tree 4-tap `ShortConv` + `K` clip + `V` RMSNorm + paged `Int8` KV write (`1..=4` lanes, `head_dim == 128`).
pub const SHORTCONV_KV_PAIR_TREE_KV_PREP_PAGED_B4_INT8_KERNEL: &str =
    "shortconv_kv_pair_tree_kv_prep_paged_b4_int8";
/// Fused `K + V` causal-tree 4-tap `ShortConv` + `K` clip + `V` RMSNorm + paged `Bf16` KV write (`1..=4` lanes, `head_dim == 128`).
pub const SHORTCONV_KV_PAIR_TREE_KV_PREP_PAGED_B4_BF16_KERNEL: &str =
    "shortconv_kv_pair_tree_kv_prep_paged_b4_bf16";
/// Block-level cumulative top-k routing-mass `top_p` coreset logit mask (`nn_moe_grouped.metal`).
pub const MOE_BLOCK_CORESET_MASK_F32_KERNEL: &str = "moe_block_coreset_mask_f32";
/// Maximum inline per-block valid bitmasks packed into `MoeBlockCoresetParams`.
pub const MAX_MOE_CORESET_INLINE_BLOCKS: usize = 8;
/// Maximum uniform padded block width (`block_len`) supported by `moe_block_coreset_mask_f32`.
pub const MAX_MOE_CORESET_BLOCK_TOKENS: usize = 32;
/// Maximum `top_k` per token supported by `moe_block_coreset_mask_f32`.
pub const MAX_MOE_CORESET_TOPK: usize = 16;
/// Flag bit 0 in `MoeBlockCoresetParams::flags`: read per-block masks from `valid_masks_buf`.
pub const MOE_CORESET_FLAG_USE_MASK_BUF: u32 = 1 << 0;
/// Default denominator clamp `eps` for normalized coreset block routing mass.
pub const DEFAULT_MOE_CORESET_EPS: f32 = 1.0e-9;

/// Additive small-batch verify & Split-KV kernels compiled across `nn_linear_tensor.metal`,
/// `nn_moe_grouped.metal`, and `nn_relpos_attention_split.metal`.
pub const EXTRA_SMALL_M_KERNELS: &[&str] = &[
    MOE_ROUTE_TOPK_PLAN_TENSOR_4B_SMALL_F32_KERNEL,
    MOE_ROUTE_TOPK_PLAN_TENSOR_4B_SMALL_E512_F32_KERNEL,
    SHORTCONV_TREE_VEC4_BATCHED_F32_KERNEL,
    SHORTCONV_KV_PAIR_TREE_BATCHED_F32_KERNEL,
    SHORTCONV_KV_PAIR_TREE_KV_PREP_PAGED_B4_INT8_KERNEL,
    SHORTCONV_KV_PAIR_TREE_KV_PREP_PAGED_B4_BF16_KERNEL,
    super::relpos_attention_split::ATTN_RELPOS_PAGED_INT8_TENSOR_GQA_SPLIT_HD128_KERNEL,
    super::relpos_attention_split::ATTN_RELPOS_PAGED_TREE_INT8_TENSOR_GQA_SPLIT_HD128_KERNEL,
    super::relpos_attention_split::ATTN_RELPOS_PAGED_INT8_TENSOR_GQA_SPLIT_B8_HD128_KERNEL,
    super::relpos_attention_split::ATTN_RELPOS_PAGED_TREE_INT8_TENSOR_GQA_SPLIT_B8_HD128_KERNEL,
    super::relpos_attention_split::ATTN_RELPOS_PAGED_INT8_TENSOR_GQA64_SPLIT_HD128_KERNEL,
    super::relpos_attention_split::ATTN_RELPOS_PAGED_TREE_INT8_TENSOR_GQA64_SPLIT_HD128_KERNEL,
    super::relpos_attention_split::ATTN_RELPOS_PAGED_INT8_TENSOR_GQA64_SPLIT_B8_HD128_KERNEL,
    super::relpos_attention_split::ATTN_RELPOS_PAGED_TREE_INT8_TENSOR_GQA64_SPLIT_B8_HD128_KERNEL,
    super::relpos_attention_split::ATTN_RELPOS_PAGED_INT8_TENSOR_GQA_SPLIT_T16_HD128_KERNEL,
    super::relpos_attention_split::ATTN_RELPOS_PAGED_TREE_INT8_TENSOR_GQA_SPLIT_T16_HD128_KERNEL,
    super::relpos_attention_split::ATTN_RELPOS_PAGED_INT8_TENSOR_GQA_SPLIT_B8_T16_HD128_KERNEL,
    super::relpos_attention_split::ATTN_RELPOS_PAGED_TREE_INT8_TENSOR_GQA_SPLIT_B8_T16_HD128_KERNEL,
    super::relpos_attention_split::ATTN_RELPOS_PAGED_INT8_TENSOR_GQA64_SPLIT_T16_HD128_KERNEL,
    super::relpos_attention_split::ATTN_RELPOS_PAGED_TREE_INT8_TENSOR_GQA64_SPLIT_T16_HD128_KERNEL,
    super::relpos_attention_split::ATTN_RELPOS_PAGED_INT8_TENSOR_GQA64_SPLIT_B8_T16_HD128_KERNEL,
    super::relpos_attention_split::ATTN_RELPOS_PAGED_TREE_INT8_TENSOR_GQA64_SPLIT_B8_T16_HD128_KERNEL,
    super::relpos_attention_split::ATTN_RELPOS_INT8_SPLIT_REDUCE_HD128_KERNEL,
    Q4_MATMUL_SG_TENSOR_SK4_R8_KERNEL,
    Q4_MATMUL_SG_TENSOR_SK8_R8_KERNEL,
    Q4_MATMUL_SG_TENSOR_SK4_M16_KERNEL,
    Q4_MATMUL_SG_TENSOR_SK8_M16_KERNEL,
    Q4_MATMUL_SG_TENSOR_SK4_M32_KERNEL,
    Q4_MATMUL_SG_TENSOR_SK4_R32_KERNEL,
    Q4_MATMUL_SG_TENSOR_SK8_R32_KERNEL,
    Q4_MATMUL_SG_TENSOR_M16_SK8_PART_KERNEL,
    Q4_MATMUL_SG_TENSOR_R32_SK8_PART_KERNEL,
    Q4_MATMUL_GATE_UP_SWIGLU_SG_TENSOR_SK8_M16_TO_F16_KERNEL,
    HC_UP_GATED_MIX_Q4_G64_M16_KERNEL,
    Q5_MATMUL_SG_TENSOR_SK4_R8_KERNEL,
    Q5_MATMUL_SG_TENSOR_SK8_R8_KERNEL,
    Q5_MATMUL_SG_TENSOR_SK4_M16_KERNEL,
    Q5_MATMUL_SG_TENSOR_SK8_M16_KERNEL,
    Q5_MATMUL_SG_TENSOR_SK4_M32_KERNEL,
    Q5_MATMUL_SG_TENSOR_SK4_R32_KERNEL,
    Q5_MATMUL_SG_TENSOR_SK8_R32_KERNEL,
    Q5_MATMUL_SG_TENSOR_M16_SK8_PART_KERNEL,
    Q5_MATMUL_SG_TENSOR_R32_SK8_PART_KERNEL,
    Q5_MATMUL_GATE_UP_SWIGLU_SG_TENSOR_SK8_M16_TO_F16_KERNEL,
    HC_UP_GATED_MIX_Q5_G64_M16_KERNEL,
    Q6_MATMUL_SG_TENSOR_SK4_R8_KERNEL,
    Q6_MATMUL_SG_TENSOR_SK8_R8_KERNEL,
    Q6_MATMUL_SG_TENSOR_SK4_M16_KERNEL,
    Q6_MATMUL_SG_TENSOR_SK8_M16_KERNEL,
    Q6_MATMUL_SG_TENSOR_SK4_M32_KERNEL,
    Q6_MATMUL_SG_TENSOR_SK4_R32_KERNEL,
    Q6_MATMUL_SG_TENSOR_SK8_R32_KERNEL,
    Q6_MATMUL_SG_TENSOR_M16_SK8_PART_KERNEL,
    Q6_MATMUL_SG_TENSOR_R32_SK8_PART_KERNEL,
    Q6_MATMUL_GATE_UP_SWIGLU_SG_TENSOR_SK8_M16_TO_F16_KERNEL,
    HC_UP_GATED_MIX_Q6_G64_M16_KERNEL,
    super::relpos_attention_split::Q6_MATMUL_SG_TENSOR_SPLIT5_SK4_M32_KERNEL,
    super::relpos_attention_split::Q6_MATMUL_SG_TENSOR_SPLIT5_SK4_R32_KERNEL,
    Q6_MATMUL_SG_TENSOR_SPLIT5_SK4_R8_KERNEL,
    Q8_MATMUL_SG_TENSOR_SK4_R8_KERNEL,
    Q8_MATMUL_SG_TENSOR_SK8_R8_KERNEL,
    Q8_MATMUL_SG_TENSOR_SK4_M16_KERNEL,
    Q8_MATMUL_SG_TENSOR_SK8_M16_KERNEL,
    Q8_MATMUL_SG_TENSOR_SK4_M32_KERNEL,
    Q8_MATMUL_SG_TENSOR_SK4_R32_KERNEL,
    Q8_MATMUL_SG_TENSOR_SK8_R32_KERNEL,
    Q8_MATMUL_SG_TENSOR_M16_SK8_PART_KERNEL,
    Q8_MATMUL_SG_TENSOR_R32_SK8_PART_KERNEL,
    Q8_MATMUL_GATE_UP_SWIGLU_SG_TENSOR_SK8_M16_TO_F16_KERNEL,
    HC_UP_GATED_MIX_Q8_G64_M16_KERNEL,
    HC_UP_GATED_MIX_Q8_G64_R32_KERNEL,
    super::relpos_attention_split::MOE_W13_Q4_TENSOR_SK4_M16_KERNEL,
    super::relpos_attention_split::MOE_W13_Q4_IDX_TENSOR_SK4_M16_KERNEL,
    super::relpos_attention_split::MOE_W2_Q4_TENSOR_SK4_M16_KERNEL,
    super::relpos_attention_split::MOE_W2_Q4_TENSOR_BF16_SK4_M16_KERNEL,
    MOE_SPLIT_Q4_IDX_TENSOR_SK4_R8_KERNEL,
    MOE_SPLIT_Q4_CHAINED_TENSOR_SK4_R8_KERNEL,
    MOE_W2_Q4_TENSOR_BF16_SK4_R8_KERNEL,
];

const MOE_TENSOR_PAD_ROWS: usize = 128;
const MOE_Q4_FP16_M128_CUTOFF: u32 = 64;
const MOE_Q4_W4A8_M128_CUTOFF: u32 = 64;
const MOE_TENSOR_M64_CUTOFF: u32 = 32;

/// Optional dispatch policy overrides for streamed / partial-slot MoE TensorOps GEMM.
#[derive(Debug, Clone, Copy, Default)]
pub struct MoeTensorDispatchOptions<'a> {
    /// Logical routed expert count of the full MoE layer (`>= slot_count`), used to
    /// derive the layer-wide `m128` tile cutoff consistently across `FullResident`,
    /// 100%-hit `Streamed`, and partial-wave `Streamed` execution. When `None`, falls
    /// back to the pool `slot_count` / `num_experts` argument.
    pub logical_num_experts: Option<usize>,
    /// Allow `only_m16` (`m64_cut = 64`) up to `63` tokens, matching the resident
    /// `use_only_m16` schedule on ultra-sparse (`E >= 128`) layers.
    pub allow_only_m16_up_to_63: bool,
    /// Optional zero-initialized per-tile handoff counter buffer for
    /// [`MOE_SPLIT_Q4_CHAINED_TENSOR_SK4_R8_KERNEL`] (`num_tokens in 2..=8`), matching
    /// `FullResident`'s single-dispatch chained `w13 -> w2` path across both 100%-hit
    /// and multi-wave streamed execution.
    pub chained_counters: Option<&'a Buffer>,
}

/// Compute the default Q4 FP16 `m128` tile cutoff from layer-wide routing density
/// `(num_tokens, logical_num_experts, top_k, intermediate_size)`.
///
/// When `w13_gx <= 16` (`intermediate_size <= 512`, so 1 expert launches `<= 16` TGs
/// `< 40` GPU cores) and average tokens/expert `< 24`, only a handful of router-sink
/// experts exceed 64 rows; splitting them into `BM = 64` tiles doubles M-tile
/// parallelism instead of launching a starved `BM = 128` runt wave. Computing this
/// strictly from layer-wide `logical_num_experts` (never per-wave `slot_count` or
/// `wave_assign`) preserves both occupancy and bit-exact parity across residency modes.
pub fn default_moe_q4_fp16_m128_cut(
    num_tokens: usize,
    logical_num_experts: usize,
    top_k: usize,
    intermediate_size: usize,
) -> u32 {
    let w13_gx = (2 * intermediate_size).div_ceil(64);
    let total_assign = num_tokens.saturating_mul(top_k);
    if w13_gx <= 16 && total_assign < logical_num_experts.saturating_mul(24) {
        u32::MAX
    } else if num_tokens >= 700 {
        88
    } else {
        MOE_Q4_FP16_M128_CUTOFF
    }
}
const MOE_HIST_EXPERTS_KERNEL: &str = "moe_hist_experts";
const MOE_PLACE_TOKENS_KERNEL: &str = "moe_place_tokens";
const MOE_COMBINE_TOPK_F32_KERNEL: &str = "moe_combine_topk_f32";
const MOE_W13_Q4_TENSOR_M128_KERNEL: &str = "moe_gemm_w13_situ_q4_tensor_m128";
const MOE_W2_Q4_TENSOR_BF16_M128_KERNEL: &str = "moe_gemm_w2_q4_tensor_bf16_m128";
const MOE_W2_Q4_TENSOR_BF16_KERNELS: [&str; 3] = [
    "moe_gemm_w2_q4_tensor_bf16_m64",
    "moe_gemm_w2_q4_tensor_bf16_m32",
    "moe_gemm_w2_q4_tensor_bf16_m16",
];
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
const MOE_SPLIT_Q4_TENSOR_M128_KERNEL: &str = "moe_gemm_split_gate_up_situ_q4_tensor_m128";
const MOE_SPLIT_Q4_IDX_TENSOR_M32_KERNEL: &str = "moe_gemm_split_gate_up_situ_q4_idx_tensor_m32";
const MOE_SPLIT_Q4_IDX_TENSOR_M16_KERNEL: &str = "moe_gemm_split_gate_up_situ_q4_idx_tensor_m16";
const MOE_SPLIT_Q4_TENSOR_SK4_M16_KERNEL: &str = "moe_gemm_split_gate_up_situ_q4_tensor_sk4_m16";
const MOE_SPLIT_Q4_IDX_TENSOR_SK4_M16_KERNEL: &str =
    "moe_gemm_split_gate_up_situ_q4_idx_tensor_sk4_m16";
/// `_r8` (`HAS_UPPER_HALF = false`, `ALIGNED = true`, `4.0 KiB` TG SRAM -> `8` TGs/core on Apple10)
/// split gate/up indexed Q4G64 MoE kernel with inline `row_count <= 2` register GEMV fast path.
pub const MOE_SPLIT_Q4_IDX_TENSOR_SK4_R8_KERNEL: &str =
    "moe_gemm_split_gate_up_situ_q4_idx_tensor_sk4_r8";
/// Single-dispatch chained `w13 -> w2` Apple10 `_r8` (`4.0 KiB` TG SRAM -> `8` TGs/core) kernel
/// for aligned Split-Affine `Q4G64` `w13` + aligned `Q4G64` BF16-output `w2` (`num_tokens in 2..=8`).
pub const MOE_SPLIT_Q4_CHAINED_TENSOR_SK4_R8_KERNEL: &str =
    "moe_gemm_split_q4_chained_tensor_sk4_r8";
/// Maximum down-projection column tiles (`hidden_size / 32`) supported by
/// [`MOE_SPLIT_Q4_CHAINED_TENSOR_SK4_R8_KERNEL`] (`hidden_size <= 4096`).
pub const MOE_CHAINED_R8_MAX_DOWN_COLS: usize = 128;
/// `_r8` (`HAS_UPPER_HALF = false`, `4.0 KiB` TG SRAM -> `8` TGs/core on Apple10) aligned Q4G64
/// BF16-output MoE `w2` kernel with inline `row_count <= 2` register GEMV fast path.
pub const MOE_W2_Q4_TENSOR_BF16_SK4_R8_KERNEL: &str = "moe_gemm_w2_q4_tensor_bf16_sk4_r8";
const MOE_W2_U8_Q4_TENSOR_SK4_M16_KERNEL: &str = "moe_gemm_w2_u8_q4_tensor_sk4_m16";
const MOE_W2_U8_Q4_TENSOR_BF16_SK4_M16_KERNEL: &str = "moe_gemm_w2_u8_q4_tensor_bf16_sk4_m16";
const MOE_W2_U8_Q4_TENSOR_BF16_M128_KERNEL: &str = "moe_gemm_w2_u8_q4_tensor_bf16_m128";
const MOE_W2_U8_Q4_TENSOR_BF16_KERNELS: [&str; 3] = [
    "moe_gemm_w2_u8_q4_tensor_bf16_m64",
    "moe_gemm_w2_u8_q4_tensor_bf16_m32",
    "moe_gemm_w2_u8_q4_tensor_bf16_m16",
];
const MOE_SPLIT_Q4_W4A8_KERNELS: [&str; 4] = [
    "moe_gemm_split_gate_up_situ_q4_w4a8_tensor_m128",
    "moe_gemm_split_gate_up_situ_q4_w4a8_tensor_m64",
    "moe_gemm_split_gate_up_situ_q4_w4a8_tensor_m32",
    "moe_gemm_split_gate_up_situ_q4_w4a8_tensor_m16",
];
const MOE_W2_U8_Q4_W4A8_KERNELS: [&str; 4] = [
    "moe_gemm_w2_u8_q4_w4a8_tensor_m128",
    "moe_gemm_w2_u8_q4_w4a8_tensor_m64",
    "moe_gemm_w2_u8_q4_w4a8_tensor_m32",
    "moe_gemm_w2_u8_q4_w4a8_tensor_m16",
];
const MOE_GEMV_SPLIT_Q4_C2_R16_KERNEL: &str = "moe_gemv_split_gate_up_situ_q4_c2_r16";
const MOE_GEMV_SPLIT_Q4_P4_R1_KERNEL: &str = "moe_gemv_split_gate_up_situ_q4_p4_r1";
const MOE_GEMV_SPLIT_Q4_P4_R8_KERNEL: &str = "moe_gemv_split_gate_up_situ_q4_p4_r8";
const MOE_GEMV_SPLIT_Q4_P4_SHARED_R1_KERNEL: &str = "moe_gemv_split_gate_up_situ_q4_p4_shared_r1";
const MOE_GEMV_SPLIT_Q4_HW_P4_SHARED_R1_KERNEL: &str =
    "moe_gemv_split_gate_up_situ_q4_hw_p4_shared_r1";
const MOE_GEMV_W2_U8_Q4_HW2_BF16_R1_KERNEL: &str = "moe_gemv_w2_u8_q4_hw2_bf16_r1";
const MOE_GEMV_W2_U8_Q4_HW2_BF16_R8_KERNEL: &str = "moe_gemv_w2_u8_q4_hw2_bf16_r8";
const MOE_GEMV_W2_U8_Q4_HW2_BF16_R16_KERNEL: &str = "moe_gemv_w2_u8_q4_hw2_bf16_r16";
const MOE_GEMV_W2_Q4_QW_P4_BF16_R1_KERNEL: &str = "moe_gemv_w2_q4_qw_p4_bf16_r1";
const MOE_GEMV_W2_Q4_QW_P4_BF16_R8_KERNEL: &str = "moe_gemv_w2_q4_qw_p4_bf16_r8";
const MOE_GEMV_W2_Q4_QW_P4_SHARED_BF16_R1_KERNEL: &str = "moe_gemv_w2_q4_qw_p4_shared_bf16_r1";
pub const MOE_GEMV_SPLIT_Q5_P4_R1_KERNEL: &str = "moe_gemv_split_gate_up_situ_q5_p4_r1";
pub const MOE_GEMV_SPLIT_Q5_P4_R8_KERNEL: &str = "moe_gemv_split_gate_up_situ_q5_p4_r8";
pub const MOE_GEMV_W2_Q5_QW_P4_BF16_R1_KERNEL: &str = "moe_gemv_w2_q5_qw_p4_bf16_r1";
pub const MOE_GEMV_W2_Q5_QW_P4_BF16_R8_KERNEL: &str = "moe_gemv_w2_q5_qw_p4_bf16_r8";
pub const MOE_SPLIT_Q5_P4_KERNELS: &[&str] = &[
    MOE_GEMV_SPLIT_Q5_P4_R1_KERNEL,
    MOE_GEMV_SPLIT_Q5_P4_R8_KERNEL,
    MOE_GEMV_W2_Q5_QW_P4_BF16_R1_KERNEL,
    MOE_GEMV_W2_Q5_QW_P4_BF16_R8_KERNEL,
];

/// Same-shape Q4G64 shared expert weights (`gate: [I, H]`, `up: [I, H]`, `down: [H, I]`)
/// piggybacked as an extra `group.y == top_k` slice onto single-token split-MoE GEMV.
#[derive(Clone, Copy)]
pub struct MoeSharedQ4Weights<'a> {
    pub gate_packed: &'a Buffer,
    pub gate_scales: &'a Buffer,
    pub gate_biases: &'a Buffer,
    pub up_packed: &'a Buffer,
    pub up_scales: &'a Buffer,
    pub up_biases: &'a Buffer,
    pub down_packed: &'a Buffer,
    pub down_scales: &'a Buffer,
    pub down_biases: &'a Buffer,
}

/// Expert gate+up (`w13`) weight binding: either row-interleaved (`[E, 2*I, H]`)
/// or zero-copy split (`gate: [E, I, H]`, `up: [E, I, H]`) read via byte-addressed
/// kernels so file-backed mappings work at arbitrary shard byte alignment.
#[derive(Clone, Copy)]
pub enum MoeW13Weights<'a> {
    Interleaved(MoeExpertWeights<'a>),
    /// Single contiguous `[num_experts, intermediate_size, hidden_size]` `w1` matrix
    /// (`0 B` `w3`, used with 2-matrix activations such as `ClampedSquaredRelu`).
    Single(MoeExpertWeights<'a>),
    SplitAffine {
        bits: u32,
        gate_packed: &'a Buffer,
        gate_scales: &'a Buffer,
        gate_biases: &'a Buffer,
        up_packed: &'a Buffer,
        up_scales: &'a Buffer,
        up_biases: &'a Buffer,
    },
    SplitBf16 {
        gate: &'a Buffer,
        up: &'a Buffer,
    },
    SplitF32 {
        gate: &'a Buffer,
        up: &'a Buffer,
    },
}

impl MoeW13Weights<'_> {
    fn is_affine(self) -> bool {
        matches!(
            self,
            Self::Interleaved(MoeExpertWeights::Affine { .. }) | Self::SplitAffine { .. }
        )
    }

    fn is_q4(self) -> bool {
        matches!(
            self,
            Self::Interleaved(MoeExpertWeights::Affine { bits: 4, .. })
                | Self::SplitAffine { bits: 4, .. }
        )
    }

    fn is_f32(self) -> bool {
        matches!(
            self,
            Self::Interleaved(MoeExpertWeights::F32 { .. }) | Self::SplitF32 { .. }
        )
    }
}

fn w2_is_aligned(w2: MoeExpertWeights<'_>) -> bool {
    match w2 {
        MoeExpertWeights::Affine {
            packed,
            scales,
            biases,
            ..
        } => {
            packed.gpu_address().is_multiple_of(16)
                && scales.gpu_address().is_multiple_of(4)
                && biases.gpu_address().is_multiple_of(4)
        }
        MoeExpertWeights::Mxfp4 { packed, scales } => {
            packed.gpu_address().is_multiple_of(16) && scales.gpu_address().is_multiple_of(16)
        }
        MoeExpertWeights::Bf16 { weight } | MoeExpertWeights::F32 { weight } => {
            weight.gpu_address().is_multiple_of(16)
        }
    }
}

fn w2_p4_is_aligned(w2: MoeExpertWeights<'_>) -> bool {
    matches!(
        w2,
        MoeExpertWeights::Affine {
            bits: 4,
            packed,
            scales,
            biases,
        } if packed.gpu_address().is_multiple_of(4)
            && scales.gpu_address().is_multiple_of(2)
            && biases.gpu_address().is_multiple_of(2)
    )
}

fn w13_split_q4_p4_is_aligned(w13: MoeW13Weights<'_>) -> bool {
    matches!(
        w13,
        MoeW13Weights::SplitAffine {
            bits: 4,
            gate_packed,
            gate_scales,
            gate_biases,
            up_packed,
            up_scales,
            up_biases,
        } if gate_packed.gpu_address().is_multiple_of(4)
            && gate_scales.gpu_address().is_multiple_of(2)
            && gate_biases.gpu_address().is_multiple_of(2)
            && up_packed.gpu_address().is_multiple_of(4)
            && up_scales.gpu_address().is_multiple_of(2)
            && up_biases.gpu_address().is_multiple_of(2)
    )
}

fn w13_split_q4_sk4_r8_is_aligned(w13: MoeW13Weights<'_>) -> bool {
    matches!(
        w13,
        MoeW13Weights::SplitAffine {
            bits: 4,
            gate_packed,
            gate_scales,
            gate_biases,
            up_packed,
            up_scales,
            up_biases,
        } if gate_packed.gpu_address().is_multiple_of(8)
            && up_packed.gpu_address().is_multiple_of(8)
            && gate_scales.gpu_address().is_multiple_of(2)
            && gate_biases.gpu_address().is_multiple_of(2)
            && up_scales.gpu_address().is_multiple_of(2)
            && up_biases.gpu_address().is_multiple_of(2)
    )
}

/// Required byte size of the zero-initialized per-tile atomic handoff counter buffer for
/// [`MOE_SPLIT_Q4_CHAINED_TENSOR_SK4_R8_KERNEL`].
///
/// Each active expert tile reserves `1 + hidden_size / 32` `u32` words (arrival count plus one
/// `Ready / GivenUp` mark per 32-column down tile). The kernel self-resets every word to `0`
/// before returning, so the buffer must be zeroed once at allocation and never aliased by other
/// kernels. Returns `None` when `hidden_size` is ineligible (`hidden_size % 64 != 0` or
/// `hidden_size / 32 > MOE_CHAINED_R8_MAX_DOWN_COLS`).
pub fn moe_chained_r8_counters_bytes(max_live_tiles: usize, hidden_size: usize) -> Option<usize> {
    if hidden_size < 64 || !hidden_size.is_multiple_of(64) {
        return None;
    }
    let down_cols = hidden_size / 32;
    if down_cols > MOE_CHAINED_R8_MAX_DOWN_COLS {
        return None;
    }
    max_live_tiles
        .max(1)
        .checked_mul(1usize.checked_add(down_cols)?)?
        .checked_mul(4)
}

fn w2_q5_p4_is_aligned(w2: MoeExpertWeights<'_>) -> bool {
    matches!(
        w2,
        MoeExpertWeights::Affine {
            bits: 5,
            packed,
            scales,
            biases,
        } if packed.gpu_address().is_multiple_of(4)
            && scales.gpu_address().is_multiple_of(2)
            && biases.gpu_address().is_multiple_of(2)
    )
}

fn w13_split_q5_p4_is_aligned(w13: MoeW13Weights<'_>) -> bool {
    matches!(
        w13,
        MoeW13Weights::SplitAffine {
            bits: 5,
            gate_packed,
            gate_scales,
            gate_biases,
            up_packed,
            up_scales,
            up_biases,
        } if gate_packed.gpu_address().is_multiple_of(4)
            && gate_scales.gpu_address().is_multiple_of(2)
            && gate_biases.gpu_address().is_multiple_of(2)
            && up_packed.gpu_address().is_multiple_of(4)
            && up_scales.gpu_address().is_multiple_of(2)
            && up_biases.gpu_address().is_multiple_of(2)
    )
}

fn shared_q4_p4_is_aligned(shared: MoeSharedQ4Weights<'_>) -> bool {
    shared.gate_packed.gpu_address().is_multiple_of(4)
        && shared.gate_scales.gpu_address().is_multiple_of(2)
        && shared.gate_biases.gpu_address().is_multiple_of(2)
        && shared.up_packed.gpu_address().is_multiple_of(4)
        && shared.up_scales.gpu_address().is_multiple_of(2)
        && shared.up_biases.gpu_address().is_multiple_of(2)
        && shared.down_packed.gpu_address().is_multiple_of(4)
        && shared.down_scales.gpu_address().is_multiple_of(2)
        && shared.down_biases.gpu_address().is_multiple_of(2)
}

/// Whether single-token (`num_tokens == 1`) split-Q4G64 MoE can piggyback a
/// same-shape Q4G64 shared expert (`[I, H]` gate/up, `[H, I]` down) onto the
/// routed `w13`/`w2`/`combine` dispatches directly.
#[allow(clippy::too_many_arguments)]
pub fn can_piggyback_moe_shared_q4_r1(
    encoder: &Encoder<'_>,
    w13: MoeW13Weights<'_>,
    w2: MoeExpertWeights<'_>,
    shared: MoeSharedQ4Weights<'_>,
    ws: &MoeGroupedWorkspace,
    num_experts: usize,
    top_k: usize,
    hidden_size: usize,
    intermediate_size: usize,
) -> bool {
    let slots = top_k + 1;
    let inter_bytes = slots.saturating_mul(intermediate_size).saturating_mul(4);
    let ey_bytes = slots.saturating_mul(hidden_size).saturating_mul(2);
    let assign_bytes = slots.saturating_mul(4);
    num_experts <= MAX_MOE_EXPERTS_BASE
        && hidden_size.is_multiple_of(64)
        && intermediate_size.is_multiple_of(64)
        && w13_split_q4_p4_is_aligned(w13)
        && w2_p4_is_aligned(w2)
        && shared_q4_p4_is_aligned(shared)
        && ws.assign_to_grouped.len() >= assign_bytes
        && ws.inter_buf.len() >= inter_bytes
        && ws.expert_y.len() >= ey_bytes
        && encoder
            .device
            .pipelines
            .contains_key(MOE_ROUTE_TOPK_PLAN_INDIRECT_GEMV_R1_F32_KERNEL)
        && encoder
            .device
            .pipelines
            .contains_key(MOE_GEMV_SPLIT_Q4_P4_SHARED_R1_KERNEL)
        && encoder
            .device
            .pipelines
            .contains_key(MOE_GEMV_W2_Q4_QW_P4_SHARED_BF16_R1_KERNEL)
}

metal_params! {
    /// Mirrors `struct MoeCombineRmsNormParams` in `crates/metal/kernels/nn_moe_grouped.metal`.
    struct MoeCombineRmsNormParams {
        num_tokens: u32,
        hidden_size: u32,
        top_k: u32,
        eps: f32,
    }
}

metal_params! {
    /// Mirrors `struct MoeCombineShortConvParams` in `crates/metal/kernels/nn_moe_grouped.metal`.
    struct MoeCombineShortConvParams {
        hidden_size: u32,
        top_k: u32,
        kernel_size: u32,
        plain_scale: u32,
        add_residual: u32,
        num_lanes: u32,
        max_rows: u32,
        has_tree: u32,
    }
}

metal_params! {
    /// Mirrors `struct MoeRoutePlanGemvParams` in `crates/metal/kernels/nn_moe_grouped.metal`.
    struct MoeRoutePlanGemvParams {
        num_tokens: u32,
        num_experts: u32,
        top_k: u32,
        scoring: u32,
        has_bias: u32,
        norm_topk_prob: u32,
        route_scale: f32,
        w13_groups_x: u32,
        w2_groups_x: u32,
        max_tile_tokens: u32,
        shared_mode: u32,
        pad2: u32,
    }
}

metal_params! {
    /// Mirrors `struct MoePlan4bParams` in `crates/metal/kernels/nn_moe_grouped.metal`.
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

impl MoePlan4bParams {
    fn as_plan_params(&self) -> MoePlanParams {
        MoePlanParams {
            num_tokens: self.num_tokens,
            num_experts: self.num_experts,
            top_k: self.top_k,
            hidden_size: self.hidden_size,
            intermediate_size: self.intermediate_size,
            w13_groups_x: self.w13_groups_x,
            w2_groups_x: self.w2_groups_x,
            max_tile_tokens: self.m128_cut,
        }
    }
}

metal_params! {
    /// Mirrors `struct MoeRoutePlan4bParams` in `crates/metal/kernels/nn_moe_grouped.metal`.
    struct MoeRoutePlan4bParams {
        num_tokens: u32,
        num_experts: u32,
        top_k: u32,
        scoring: u32,
        has_bias: u32,
        norm_topk_prob: u32,
        route_scale: f32,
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
    /// Mirrors `struct MoeSplitTensorExecParams` (`nn_moe_split_tensor.metal`) for
    /// chained split-K MoE where slot 6 holds `polls + 1` (`0` = kernel default).
    struct MoeChainedExecParams {
        num_tokens: u32,
        hidden_size: u32,
        intermediate_size: u32,
        act_kind: u32,
        gate_softcap: f32,
        up_softcap: f32,
        polls_plus_one: u32,
        pad1: u32,
    }
}

metal_params! {
    /// Mirrors `struct ShortConvTreeBatchedParams` (`nn_loop_ops.metal`) and
    /// `struct MoeShortConvTreeBatchedParams` (`nn_moe_grouped.metal`).
    struct ShortConvTreeBatchedParams {
        channels: u32,
        kernel_size: u32,
        num_heads: u32,
        has_dyn: u32,
        plain_scale: u32,
        add_residual: u32,
        num_lanes: u32,
        max_rows_stride: u32,
    }
}

metal_params! {
    /// Mirrors `struct ShortConvTreeCompactParams` in `crates/metal/kernels/nn_loop_ops.metal`.
    struct ShortConvTreeCompactParams {
        kv_rings: u32,
        kv_channels: u32,
        d_rings: u32,
        d_channels: u32,
        ring_slots: u32,
        base_step: u32,
        accepted_count: u32,
        d_section_offset_floats: u32,
    }
}

metal_params! {
    /// Mirrors `constant uint* accepted_rows` (`MAX_SHORTCONV_BATCHED_ROWS` entries)
    /// in `crates/metal/kernels/nn_loop_ops.metal`.
    struct ShortConvCompactRowsParams {
        accepted_rows: [u32; MAX_SHORTCONV_BATCHED_ROWS],
    }
}

metal_params! {
    /// Mirrors `struct LoopRmsConcatBatchedParams` in `crates/metal/kernels/nn_loop_ops.metal`.
    struct LoopRmsConcatBatchedParams {
        rows: u32,
        hidden_size: u32,
        gates: u32,
        shared_cur: u32,
        eps: f32,
        pad0: u32,
        pad1: u32,
        pad2: u32,
    }
}

metal_params! {
    /// Mirrors `struct LoopControllerMixBatchedParams` (`nn_loop_ops.metal`) and
    /// `struct LoopCtrlMixTensorParams` (`nn_linear_tensor.metal`).
    struct LoopControllerMixBatchedParams {
        rows: u32,
        hidden_size: u32,
        rank: u32,
        gates: u32,
        shared_cur: u32,
        pad0: u32,
        pad1: u32,
        pad2: u32,
    }
}

metal_params! {
    /// Mirrors `struct Q6Split5Params` in `crates/metal/kernels/nn_linear_tensor.metal`.
    struct Q6Split5Params {
        rows: u32,
        total_out: u32,
        in_features: u32,
        end0: u32,
        end1: u32,
        end2: u32,
        end3: u32,
        end4: u32,
    }
}

metal_params! {
    /// Mirrors `struct RmsNormBatchedParams` in `crates/metal/kernels/nn_loop_ops.metal`.
    struct RmsNormBatchedParams {
        rows: u32,
        hidden_size: u32,
        gates: u32,
        shared_gamma: u32,
        eps: f32,
        pad0: u32,
        pad1: u32,
        pad2: u32,
    }
}

metal_params! {
    /// Mirrors `struct ShortConvKvPrepPagedB4Params` in `crates/metal/kernels/nn_moe_grouped.metal`.
    struct ShortConvKvPrepPagedB4Params {
        slot_bytes: u64,
        k_offset: u32,
        k_scale_offset: u32,
        v_offset: u32,
        v_scale_offset: u32,
        page_size: u32,
        num_kv_heads: u32,
        num_lanes: u32,
        max_rows_stride: u32,
        has_dyn: u32,
        plain_scale: u32,
        k_clip_threshold: f32,
        v_rms_eps: f32,
    }
}

metal_params! {
    /// Mirrors `struct KvPrepPagedFmtBatchedParams` in `crates/metal/kernels/nn_loop_ops.metal`.
    struct KvPrepPagedFmtBatchedParams {
        slot_bytes: u64,
        k_offset: u32,
        k_scale_offset: u32,
        v_offset: u32,
        v_scale_offset: u32,
        page_size: u32,
        num_kv_heads: u32,
        head_dim: u32,
        num_lanes: u32,
        max_lane_rows: u32,
        k_clip_threshold: f32,
        v_rms_eps: f32,
        pad0: u32,
    }
}

metal_params! {
    /// Mirrors `struct RelPosAttnParams` (`nn_loop_ops.metal`), `RelPosPrefillAttnParams`
    /// (`nn_attn_relpos_prefill.metal`), and `RelPosTensorAttnParams` (`nn_linear_tensor.metal`).
    struct RelPosAttnParams {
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
    }
}

metal_params! {
    /// Mirrors `struct RelPosPagedFmtAttnParams` (`nn_loop_ops.metal`),
    /// `RelPosPrefillPagedFmtAttnParams` (`nn_attn_relpos_prefill.metal`), and
    /// `RelPosTensorPagedFmtAttnParams` (`nn_linear_tensor.metal`).
    struct RelPosPagedFmtAttnParams {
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
        k_scale_offset: u32,
        v_offset: u32,
        v_scale_offset: u32,
        page_size: u32,
        max_pages: u32,
    }
}

impl RelPosPagedFmtAttnParams {
    fn base_params(&self) -> RelPosAttnParams {
        RelPosAttnParams {
            num_queries: self.num_queries,
            num_q_heads: self.num_q_heads,
            num_kv_heads: self.num_kv_heads,
            head_dim: self.head_dim,
            start_pos: self.start_pos,
            window_size: self.window_size,
            d_rel: self.d_rel,
            rel_extent: self.rel_extent,
            flags: self.flags,
            log_n_floor: self.log_n_floor,
            log_alpha: self.log_alpha,
            qk_clip_threshold: self.qk_clip_threshold,
            rel_clip_threshold: self.rel_clip_threshold,
            v_rms_eps: self.v_rms_eps,
            pad0: self.pad0,
            pad1: self.pad1,
        }
    }

    fn into_batched(
        self,
        num_lanes: u32,
        max_lane_rows: u32,
        has_tree: u32,
    ) -> RelPosPagedFmtAttnBatchedParams {
        RelPosPagedFmtAttnBatchedParams {
            num_queries: self.num_queries,
            num_q_heads: self.num_q_heads,
            num_kv_heads: self.num_kv_heads,
            head_dim: self.head_dim,
            start_pos: self.start_pos,
            window_size: self.window_size,
            d_rel: self.d_rel,
            rel_extent: self.rel_extent,
            flags: self.flags,
            log_n_floor: self.log_n_floor,
            log_alpha: self.log_alpha,
            qk_clip_threshold: self.qk_clip_threshold,
            rel_clip_threshold: self.rel_clip_threshold,
            v_rms_eps: self.v_rms_eps,
            base_pad0: self.pad0,
            base_pad1: self.pad1,
            slot_bytes: self.slot_bytes,
            k_offset: self.k_offset,
            k_scale_offset: self.k_scale_offset,
            v_offset: self.v_offset,
            v_scale_offset: self.v_scale_offset,
            page_size: self.page_size,
            max_pages: self.max_pages,
            num_lanes,
            max_lane_rows,
            has_tree,
            pad0: 0,
        }
    }

    fn into_prefill_batched(
        self,
        num_lanes: u32,
        max_q_blocks8: u32,
    ) -> RelPosPrefillPagedFmtBatchedAttnParams {
        RelPosPrefillPagedFmtBatchedAttnParams {
            num_queries: self.num_queries,
            num_q_heads: self.num_q_heads,
            num_kv_heads: self.num_kv_heads,
            head_dim: self.head_dim,
            start_pos: self.start_pos,
            window_size: self.window_size,
            d_rel: self.d_rel,
            rel_extent: self.rel_extent,
            flags: self.flags,
            log_n_floor: self.log_n_floor,
            log_alpha: self.log_alpha,
            qk_clip_threshold: self.qk_clip_threshold,
            rel_clip_threshold: self.rel_clip_threshold,
            v_rms_eps: self.v_rms_eps,
            pad0: self.pad0,
            pad1: self.pad1,
            slot_bytes: self.slot_bytes,
            k_offset: self.k_offset,
            k_scale_offset: self.k_scale_offset,
            v_offset: self.v_offset,
            v_scale_offset: self.v_scale_offset,
            page_size: self.page_size,
            max_pages: self.max_pages,
            num_lanes,
            max_q_blocks8,
        }
    }
}

metal_params! {
    /// Mirrors `struct RelPosPagedFmtAttnBatchedParams` in `crates/metal/kernels/nn_loop_ops.metal`.
    struct RelPosPagedFmtAttnBatchedParams {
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
        k_scale_offset: u32,
        v_offset: u32,
        v_scale_offset: u32,
        page_size: u32,
        max_pages: u32,
        num_lanes: u32,
        max_lane_rows: u32,
        has_tree: u32,
        pad0: u32,
    }
}

metal_params! {
    /// Mirrors `struct RelPosPrefillPagedFmtBatchedAttnParams` in
    /// `crates/metal/kernels/nn_attn_relpos_prefill.metal`.
    struct RelPosPrefillPagedFmtBatchedAttnParams {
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
        k_scale_offset: u32,
        v_offset: u32,
        v_scale_offset: u32,
        page_size: u32,
        max_pages: u32,
        num_lanes: u32,
        max_q_blocks8: u32,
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

impl super::Device {
    /// Whether this device has the zero-copy split gate/up and byte-addressed (`u8`) MoE kernels loaded.
    pub fn supports_split_moe(&self) -> bool {
        crate::metallib::MOE_SPLIT_GROUPED_KERNELS
            .iter()
            .all(|k| self.pipelines.contains_key(*k))
    }

    /// Whether this device has the GGML IQ1/IQ2 MoE and pre-clamped SwiGLU kernels loaded.
    pub fn supports_ggml_moe(&self) -> bool {
        crate::metallib::GGML_MOE_KERNELS
            .iter()
            .all(|k| self.pipelines.contains_key(*k))
    }

    /// Whether this device compiled the Apple10+ Metal 4 `nn_ggml_moe_tensor`
    /// grouped sub-2-bit GGML MoE `matmul2d` pipelines and contiguous `x_half` gather.
    pub fn supports_ggml_moe_tensor(&self) -> bool {
        self.routing.runs(crate::metallib::TENSOR_KERNEL_STEM)
            && self
                .pipelines
                .contains_key(super::relpos_prefill::MOE_GATHER_X_HALF_KERNEL)
            && crate::metallib::GGML_MOE_TENSOR_KERNELS
                .iter()
                .all(|k| self.pipelines.contains_key(*k))
    }

    /// Static threadgroup memory length in bytes for a compiled pipeline on this device.
    pub fn kernel_static_threadgroup_memory_length(&self, name: &str) -> Option<usize> {
        use mtl::MTLComputePipelineState;
        self.pipelines
            .get(name)
            .map(|pso| pso.static_threadgroup_memory_length())
    }
}

impl Encoder<'_> {
    /// Whether this encoder's device has the zero-copy split gate/up and byte-addressed (`u8`) MoE kernels loaded.
    pub fn supports_split_moe(&self) -> bool {
        self.device.supports_split_moe()
    }

    /// Whether this encoder's device has the GGML IQ1/IQ2 MoE and pre-clamped SwiGLU kernels loaded.
    pub fn supports_ggml_moe(&self) -> bool {
        self.device.supports_ggml_moe()
    }

    /// Whether this encoder's device runs the Apple10+ Metal 4 `nn_ggml_moe_tensor` pipelines.
    pub fn supports_ggml_moe_tensor(&self) -> bool {
        self.device.supports_ggml_moe_tensor()
    }

    /// Bind a compute pipeline and dispatch whole 1D threadgroups over a 3D grid `(gx, gy, gz)`.
    pub fn dispatch_threadgroups3d(
        &self,
        kernel: &'static str,
        groups_x: usize,
        groups_y: usize,
        groups_z: usize,
        threads: usize,
    ) -> Result<(), GpuError> {
        if threads == 0 || !threads.is_multiple_of(SIMDGROUP_WIDTH) || threads > MAX_THREADGROUP {
            return Err(GpuError::ThreadgroupShape {
                kernel: kernel.to_string(),
                threads,
            });
        }
        if self.setting.is_some() {
            let family = KernelFamily::classify(kernel);
            self.note_dispatch(family, kernel)?;
        }
        let pipeline = self
            .device
            .pipelines
            .get(kernel)
            .ok_or_else(|| GpuError::MissingKernel(kernel.to_string()))?;
        if groups_x == 0 || groups_y == 0 || groups_z == 0 {
            return Ok(());
        }
        let open = self.open();
        open.bind_pipeline(pipeline);
        open.encoder.dispatch_threadgroups(
            MTLSize {
                width: groups_x,
                height: groups_y,
                depth: groups_z,
            },
            MTLSize {
                width: threads,
                height: 1,
                depth: 1,
            },
        );
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// 1. Fused Sparse-MoE Combine + Causal ShortConv Epilogue
// ---------------------------------------------------------------------------

/// Top-K MoE combine with in-place FP32 residual accumulation (`residual += sum`).
pub const MOE_COMBINE_TOPK_F32_ADD_KERNEL: &str = "moe_combine_topk_f32_add";
pub const MOE_COMBINE_TOPK_BF16_ADD_KERNEL: &str = "moe_combine_topk_bf16_add";
/// Top-K MoE combine with in-place FP32 residual accumulation + fused next-layer RMSNorm.
pub const MOE_COMBINE_TOPK_F32_ADD_RMSNORM_KERNEL: &str = "moe_combine_topk_f32_add_rmsnorm";
pub const MOE_COMBINE_TOPK_BF16_ADD_RMSNORM_KERNEL: &str = "moe_combine_topk_bf16_add_rmsnorm";

/// Epilogue mode for grouped Sparse-MoE execution (`w13 -> SITU/SwiGLU -> w2 -> epilogue`).
#[derive(Clone, Copy)]
pub enum MoeCombineEpilogue<'a> {
    /// Standard top-k sum into `out[num_tokens, hidden_size]`.
    PlainOut(&'a Buffer),
    /// Fused top-k sum accumulated in-place onto `residual[num_tokens, hidden_size]`
    /// (`residual += sum`), eliminating a separate residual `add` dispatch.
    ResidualAdd(&'a Buffer),
    /// Fused top-k sum accumulated in-place onto `residual[num_tokens, hidden_size]`
    /// followed by RMSNorm into `norm_out[num_tokens, hidden_size]`, eliminating both
    /// the residual `add` and the subsequent layer/final `rmsnorm` dispatches.
    ResidualAddRmsNorm {
        residual: &'a Buffer,
        weight: &'a Buffer,
        norm_out: &'a Buffer,
        eps: f32,
    },
    /// Fused top-k sum + static causal `ShortConv` + ring update + optional `residual` add
    /// (`lanes.len() <= 8`, `lane.rows <= 16`, eliminating the intermediate `moe_out` buffer write).
    FusedShortConv {
        static_weights: &'a Buffer,
        kernel_size: usize,
        plain_scale: bool,
        residual: Option<&'a Buffer>,
        out: &'a Buffer,
        lanes: &'a [ShortConvLaneSlice<'a>],
        /// Optional `(tree_slots_buf, max_rows_stride)` where `tree_slots_buf` holds
        /// `[lanes.len(), max_rows_stride]` `uint4(slot_lag1, slot_lag2, slot_lag3, dst_slot)`.
        tree_slots: Option<(&'a Buffer, usize)>,
    },
}

impl<'a> MoeCombineEpilogue<'a> {
    fn out_buffer(self) -> &'a Buffer {
        match self {
            Self::PlainOut(out)
            | Self::ResidualAdd(out)
            | Self::ResidualAddRmsNorm { residual: out, .. }
            | Self::FusedShortConv { out, .. } => out,
        }
    }
}

fn validate_moe_epilogue(
    epilogue: MoeCombineEpilogue<'_>,
    num_tokens: usize,
    hidden_size: usize,
) -> Result<(), GpuError> {
    let out_bytes = checked_f32_bytes(num_tokens, hidden_size, "MoE epilogue out")?;
    check_buf_bytes(epilogue.out_buffer(), out_bytes, "MoE epilogue out")?;
    if let MoeCombineEpilogue::ResidualAddRmsNorm {
        weight,
        norm_out,
        eps,
        ..
    } = epilogue
    {
        if !eps.is_finite() || eps < 0.0 {
            return Err(GpuError::Encode(
                "invalid MoeCombineEpilogue::ResidualAddRmsNorm eps".into(),
            ));
        }
        check_buf_bytes(
            weight,
            checked_f32_bytes(1, hidden_size, "MoE epilogue rmsnorm weight")?,
            "MoE epilogue rmsnorm weight",
        )?;
        check_buf_bytes(norm_out, out_bytes, "MoE epilogue rmsnorm out")?;
    }
    if let MoeCombineEpilogue::FusedShortConv {
        static_weights,
        kernel_size,
        residual,
        lanes,
        tree_slots,
        ..
    } = epilogue
    {
        if lanes.is_empty()
            || lanes.len() > MAX_BATCHED_STATE_LANES
            || kernel_size == 0
            || kernel_size > 9
        {
            return Err(GpuError::Encode(
                "invalid MoeCombineEpilogue::FusedShortConv lane count or kernel_size".into(),
            ));
        }
        check_buf_bytes(
            static_weights,
            checked_f32_bytes(hidden_size, kernel_size, "MoE ShortConv static_w")?,
            "MoE ShortConv static_w",
        )?;
        if let Some(res) = residual {
            check_buf_bytes(res, out_bytes, "MoE ShortConv residual")?;
        }
        let any_prefill_rows = lanes.iter().any(|l| l.rows > MAX_SHORTCONV_BATCHED_ROWS);
        if any_prefill_rows
            && (tree_slots.is_some() || !hidden_size.is_multiple_of(4) || kernel_size != 4)
        {
            return Err(GpuError::Encode(
                "prefill MoeCombineEpilogue::FusedShortConv (> 16 rows) requires non-tree kernel_size=4 and hidden_size % 4 == 0".into(),
            ));
        }
        let mut covered = 0usize;
        for l in lanes {
            if l.rows == 0 || l.ring_slots < kernel_size || l.row_offset != covered {
                return Err(GpuError::Encode(
                    "invalid or non-contiguous ShortConvLaneSlice in MoeCombineEpilogue".into(),
                ));
            }
            covered = covered
                .checked_add(l.rows)
                .ok_or_else(|| GpuError::Encode("ShortConv row count overflow".into()))?;
            check_buf_bytes(
                l.ring,
                checked_f32_bytes(l.ring_slots, hidden_size, "MoE ShortConv ring")?,
                "MoE ShortConv ring",
            )?;
            let end_step = l
                .step_offset
                .checked_add(l.rows)
                .ok_or_else(|| GpuError::Encode("ShortConv step_offset overflow".into()))?;
            let _ = u32::try_from(end_step)
                .map_err(|_| GpuError::Encode("ShortConv step_offset exceeds u32".into()))?;
        }
        if covered != num_tokens {
            return Err(GpuError::Encode(format!(
                "MoeCombineEpilogue::FusedShortConv lanes cover {covered} rows, expected {num_tokens}"
            )));
        }
        if let Some((ts_buf, max_rows)) = tree_slots {
            if kernel_size > 4 || max_rows == 0 || lanes.iter().any(|l| l.rows > max_rows) {
                return Err(GpuError::Encode(
                    "invalid tree_slots configuration in MoeCombineEpilogue".into(),
                ));
            }
            check_buf_bytes(
                ts_buf,
                lanes
                    .len()
                    .checked_mul(max_rows)
                    .and_then(|n| n.checked_mul(16))
                    .ok_or_else(|| GpuError::Encode("tree_slots byte overflow".into()))?,
                "MoE ShortConv tree_slots",
            )?;
        }
    }
    Ok(())
}

fn encode_moe_combine_epilogue(
    encoder: &Encoder<'_>,
    ws: &MoeGroupedWorkspace,
    num_tokens: usize,
    hidden_size: usize,
    top_k: usize,
    expert_y_bf16: bool,
    epilogue: MoeCombineEpilogue<'_>,
) -> Result<(), GpuError> {
    encode_moe_combine_epilogue_buffers(
        encoder,
        &ws.expert_y,
        &ws.assign_to_grouped,
        num_tokens,
        hidden_size,
        top_k,
        expert_y_bf16,
        epilogue,
    )
}

#[allow(clippy::too_many_arguments)]
fn encode_moe_combine_epilogue_buffers(
    encoder: &Encoder<'_>,
    expert_y_buf: &Buffer,
    assign_to_grouped_buf: &Buffer,
    num_tokens: usize,
    hidden_size: usize,
    top_k: usize,
    expert_y_bf16: bool,
    epilogue: MoeCombineEpilogue<'_>,
) -> Result<(), GpuError> {
    match epilogue {
        MoeCombineEpilogue::ResidualAddRmsNorm {
            residual,
            weight,
            norm_out,
            eps,
        } => {
            let comb_params = MoeCombineRmsNormParams {
                num_tokens: num_tokens as u32,
                hidden_size: hidden_size as u32,
                top_k: top_k as u32,
                eps,
            };

            encoder.bind(0, expert_y_buf);
            encoder.bind(1, assign_to_grouped_buf);
            encoder.bind(2, residual);
            encoder.bind(3, weight);
            encoder.bind(4, norm_out);
            encoder.set_bytes(5, comb_params.as_bytes());
            let kernel = if expert_y_bf16 {
                MOE_COMBINE_TOPK_BF16_ADD_RMSNORM_KERNEL
            } else {
                MOE_COMBINE_TOPK_F32_ADD_RMSNORM_KERNEL
            };
            encoder.dispatch_threadgroups(kernel, num_tokens, 1, 256)
        }
        MoeCombineEpilogue::PlainOut(out) | MoeCombineEpilogue::ResidualAdd(out) => {
            let add_residual = matches!(epilogue, MoeCombineEpilogue::ResidualAdd(_));
            let use_vec4 = hidden_size.is_multiple_of(4);
            let comb_params = MoeCombineParams {
                num_tokens: num_tokens as u32,
                hidden_size: hidden_size as u32,
                top_k: top_k as u32,
                use_vec4: u32::from(use_vec4),
            };

            encoder.bind(0, expert_y_buf);
            encoder.bind(1, assign_to_grouped_buf);
            encoder.bind(2, out);
            encoder.set_bytes(3, comb_params.as_bytes());
            let kernel = match (expert_y_bf16, add_residual) {
                (true, true) => MOE_COMBINE_TOPK_BF16_ADD_KERNEL,
                (false, true) => MOE_COMBINE_TOPK_F32_ADD_KERNEL,
                (true, false) => MOE_COMBINE_TOPK_BF16_KERNEL,
                (false, false) => MOE_COMBINE_TOPK_F32_KERNEL,
            };
            encoder.dispatch(
                kernel,
                if use_vec4 {
                    hidden_size / 4
                } else {
                    hidden_size
                },
                num_tokens,
                1,
            )
        }
        MoeCombineEpilogue::FusedShortConv {
            static_weights,
            kernel_size,
            plain_scale,
            residual,
            out,
            lanes,
            tree_slots,
        } => {
            let (ts_buf, max_rows, has_tree) = match tree_slots {
                Some((b, mr)) => (b, mr, 1u32),
                None => (assign_to_grouped_buf, MAX_SHORTCONV_BATCHED_ROWS, 0u32),
            };
            let params = MoeCombineShortConvParams {
                hidden_size: hidden_size as u32,
                top_k: top_k as u32,
                kernel_size: kernel_size as u32,
                plain_scale: u32::from(plain_scale),
                add_residual: u32::from(residual.is_some()),
                num_lanes: lanes.len() as u32,
                max_rows: max_rows as u32,
                has_tree,
            };

            let lane_meta = BatchedLaneMeta::from_shortconv_lanes(lanes);

            encoder.bind(0, expert_y_buf);
            encoder.bind(1, assign_to_grouped_buf);
            encoder.bind(2, static_weights);
            encoder.bind(3, residual.unwrap_or(out));
            encoder.bind(4, out);
            let fb_ring = lanes[0].ring;
            for idx in 0..MAX_BATCHED_STATE_LANES {
                encoder.bind(5 + idx, lanes.get(idx).map_or(fb_ring, |l| l.ring));
            }
            encoder.bind(13, ts_buf);
            encoder.set_bytes(14, params.as_bytes());
            encoder.set_bytes(15, lane_meta.as_bytes_for(lanes.len()));

            let any_prefill_rows = lanes.iter().any(|l| l.rows > MAX_SHORTCONV_BATCHED_ROWS);
            if any_prefill_rows {
                let kernel = if expert_y_bf16 {
                    MOE_COMBINE_SHORTCONV_PREFILL_BF16_KERNEL
                } else {
                    MOE_COMBINE_SHORTCONV_PREFILL_F32_KERNEL
                };
                let ring_kernel = if expert_y_bf16 {
                    MOE_COMBINE_UPDATE_RING_BF16_KERNEL
                } else {
                    MOE_COMBINE_UPDATE_RING_F32_KERNEL
                };
                let max_lane_rows = lanes.iter().map(|l| l.rows).max().unwrap_or(1);
                let max_tail_rows = lanes
                    .iter()
                    .map(|l| l.rows.min(l.ring_slots))
                    .max()
                    .unwrap_or(1);
                encoder.dispatch_threadgroups3d(
                    kernel,
                    (hidden_size / 4).div_ceil(8),
                    max_lane_rows.div_ceil(32),
                    lanes.len(),
                    256,
                )?;
                return encoder.dispatch_threadgroups3d(
                    ring_kernel,
                    (hidden_size / 4).div_ceil(64),
                    max_tail_rows,
                    lanes.len(),
                    64,
                );
            }

            let kernel = if expert_y_bf16 {
                MOE_COMBINE_SHORTCONV_BATCHED_BF16_KERNEL
            } else {
                MOE_COMBINE_SHORTCONV_BATCHED_F32_KERNEL
            };
            let fast_vec4 = hidden_size.is_multiple_of(4) && kernel_size == 4;
            let (gx, threads) = if fast_vec4 {
                let th = if lanes.len() <= 2 { 32 } else { 64 };
                ((hidden_size / 4).div_ceil(th), th)
            } else {
                (hidden_size.div_ceil(256), 256)
            };
            encoder.dispatch_threadgroups(kernel, gx, lanes.len(), threads)
        }
    }
}

/// Combine a contiguous `[row_offset .. row_offset + rows)` slice of MoE `expert_y`
/// assignments into `out`, allowing intra-chunk `ShortConv` checkpoint staging to
/// extract its `<= 3` lag rows while the main pass uses fused `MoeCombineShortConv`.
#[allow(clippy::too_many_arguments)]
pub fn encode_moe_combine_rows(
    encoder: &Encoder<'_>,
    ws: &MoeGroupedWorkspace,
    row_offset: usize,
    rows: usize,
    hidden_size: usize,
    top_k: usize,
    expert_y_bf16: bool,
    out: &Buffer,
) -> Result<(), GpuError> {
    if rows == 0 {
        return Ok(());
    }
    let end_row = row_offset
        .checked_add(rows)
        .ok_or_else(|| GpuError::Encode("MoE combine row_offset + rows overflow".into()))?;
    if end_row > ws.max_tokens() {
        return Err(GpuError::Encode(
            "MoE combine row slice exceeds workspace token capacity".into(),
        ));
    }
    check_buf_bytes(
        out,
        checked_f32_bytes(rows, hidden_size, "MoE combine slice out")?,
        "MoE combine slice out",
    )?;
    let assign_slice = ws
        .assign_to_grouped
        .byte_slice(row_offset * top_k * 4, rows * top_k * 4)?;
    let use_vec4 = hidden_size.is_multiple_of(4);
    let comb_params = MoeCombineParams {
        num_tokens: rows as u32,
        hidden_size: hidden_size as u32,
        top_k: top_k as u32,
        use_vec4: u32::from(use_vec4),
    };

    encoder.bind(0, &ws.expert_y);
    encoder.bind(1, &assign_slice);
    encoder.bind(2, out);
    encoder.set_bytes(3, comb_params.as_bytes());
    let kernel = if expert_y_bf16 {
        MOE_COMBINE_TOPK_BF16_KERNEL
    } else {
        MOE_COMBINE_TOPK_F32_KERNEL
    };
    encoder.dispatch(
        kernel,
        if use_vec4 {
            hidden_size / 4
        } else {
            hidden_size
        },
        rows,
        1,
    )
}

fn validate_moe_weights_common(
    w: MoeExpertWeights<'_>,
    num_experts: usize,
    out_f: usize,
    in_f: usize,
    allow_f32: bool,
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
        MoeExpertWeights::Mxfp4 { packed, scales } => {
            if !in_f.is_multiple_of(32) {
                return Err(GpuError::Encode(format!(
                    "{label} MXFP4 in_features ({in_f}) must be divisible by 32"
                )));
            }
            let groups = in_f / 32;
            let total_rows = num_experts
                .checked_mul(out_f)
                .ok_or_else(|| GpuError::Encode("expert row count overflow".into()))?;
            check_buf_bytes(packed, total_rows * (in_f / 2), label)?;
            check_buf_bytes(scales, total_rows * groups, label)
        }
        MoeExpertWeights::Bf16 { weight } => {
            let bytes = num_experts
                .checked_mul(out_f)
                .and_then(|r| r.checked_mul(in_f))
                .and_then(|e| e.checked_mul(2))
                .ok_or_else(|| GpuError::Encode("BF16 expert byte overflow".into()))?;
            check_buf_bytes(weight, bytes, label)
        }
        MoeExpertWeights::F32 { weight } => {
            if !allow_f32 {
                return Err(GpuError::Encode(format!(
                    "{label} tensor MoE GEMM supports Q4/Q5/Q6/Q8/BF16, not F32"
                )));
            }
            let bytes = num_experts
                .checked_mul(out_f)
                .and_then(|r| r.checked_mul(in_f))
                .and_then(|e| e.checked_mul(4))
                .ok_or_else(|| GpuError::Encode("F32 expert byte overflow".into()))?;
            check_buf_bytes(weight, bytes, label)
        }
    }
}

fn validate_moe_w13_weights(
    w13: MoeW13Weights<'_>,
    num_experts: usize,
    intermediate_size: usize,
    hidden_size: usize,
    allow_f32: bool,
    label: &str,
) -> Result<(), GpuError> {
    match w13 {
        MoeW13Weights::Interleaved(w) => validate_moe_weights_common(
            w,
            num_experts,
            2 * intermediate_size,
            hidden_size,
            allow_f32,
            label,
        ),
        MoeW13Weights::Single(w) => validate_moe_weights_common(
            w,
            num_experts,
            intermediate_size,
            hidden_size,
            allow_f32,
            label,
        ),
        MoeW13Weights::SplitAffine {
            bits,
            gate_packed,
            gate_scales,
            gate_biases,
            up_packed,
            up_scales,
            up_biases,
        } => {
            validate_moe_weights_common(
                MoeExpertWeights::Affine {
                    bits,
                    packed: gate_packed,
                    scales: gate_scales,
                    biases: gate_biases,
                },
                num_experts,
                intermediate_size,
                hidden_size,
                allow_f32,
                label,
            )?;
            validate_moe_weights_common(
                MoeExpertWeights::Affine {
                    bits,
                    packed: up_packed,
                    scales: up_scales,
                    biases: up_biases,
                },
                num_experts,
                intermediate_size,
                hidden_size,
                allow_f32,
                label,
            )
        }
        MoeW13Weights::SplitBf16 { gate, up } => {
            validate_moe_weights_common(
                MoeExpertWeights::Bf16 { weight: gate },
                num_experts,
                intermediate_size,
                hidden_size,
                allow_f32,
                label,
            )?;
            validate_moe_weights_common(
                MoeExpertWeights::Bf16 { weight: up },
                num_experts,
                intermediate_size,
                hidden_size,
                allow_f32,
                label,
            )
        }
        MoeW13Weights::SplitF32 { gate, up } => {
            validate_moe_weights_common(
                MoeExpertWeights::F32 { weight: gate },
                num_experts,
                intermediate_size,
                hidden_size,
                allow_f32,
                label,
            )?;
            validate_moe_weights_common(
                MoeExpertWeights::F32 { weight: up },
                num_experts,
                intermediate_size,
                hidden_size,
                allow_f32,
                label,
            )
        }
    }
}

fn activation_raw(act: MoeActivationKind) -> Result<(u32, f32, f32), GpuError> {
    act.as_raw()
}

fn validate_moe_expert_count(num_experts: usize, label: &str) -> Result<(), GpuError> {
    if num_experts == 0 || num_experts > MAX_MOE_EXPERTS {
        return Err(GpuError::Encode(format!(
            "{label} requires num_experts in 1..={MAX_MOE_EXPERTS}, got {num_experts}"
        )));
    }
    Ok(())
}

fn moe_plan_indirect_gemv_kernel(num_experts: usize) -> (&'static str, usize) {
    if num_experts <= MAX_MOE_EXPERTS_BASE {
        ("moe_plan_indirect_gemv", 256)
    } else {
        (MOE_PLAN_INDIRECT_GEMV_E512_KERNEL, 512)
    }
}

fn moe_route_plan_indirect_gemv_kernel(num_experts: usize) -> (&'static str, usize) {
    if num_experts <= MAX_MOE_EXPERTS_BASE {
        (MOE_ROUTE_TOPK_PLAN_INDIRECT_GEMV_F32_KERNEL, 256)
    } else {
        (MOE_ROUTE_TOPK_PLAN_INDIRECT_GEMV_E512_F32_KERNEL, 512)
    }
}

fn moe_scan_3b_kernel(num_experts: usize) -> (&'static str, usize) {
    if num_experts <= MAX_MOE_EXPERTS_BASE {
        ("moe_scan_and_emit_buckets", 256)
    } else {
        (MOE_SCAN_E512_KERNEL, 512)
    }
}

fn moe_scan_4b_kernel(num_experts: usize) -> (&'static str, usize) {
    if num_experts <= MAX_MOE_EXPERTS_BASE {
        (MOE_SCAN_4B_KERNEL, 256)
    } else {
        (MOE_SCAN_4B_E512_KERNEL, 512)
    }
}

fn moe_plan_4b_small_kernel(num_experts: usize) -> (&'static str, usize) {
    if num_experts <= MAX_MOE_EXPERTS_BASE {
        (MOE_PLAN_TENSOR_4B_SMALL_KERNEL, 256)
    } else {
        (MOE_PLAN_TENSOR_4B_SMALL_E512_KERNEL, 512)
    }
}

fn moe_route_plan_4b_small_kernel(num_experts: usize) -> (&'static str, usize) {
    if num_experts <= MAX_MOE_EXPERTS_BASE {
        (MOE_ROUTE_TOPK_PLAN_TENSOR_4B_SMALL_F32_KERNEL, 256)
    } else {
        (MOE_ROUTE_TOPK_PLAN_TENSOR_4B_SMALL_E512_F32_KERNEL, 512)
    }
}

struct FusedMoeRouterLaunch<'a> {
    logits: &'a Buffer,
    bias: Option<&'a Buffer>,
    config: super::loop_ops::MoeRouterConfig,
}

impl<'a> FusedMoeRouterLaunch<'a> {
    const fn from_scoring(
        logits: &'a Buffer,
        bias: Option<&'a Buffer>,
        scoring: super::loop_ops::MoeScoringKind,
        route_scale: f32,
        norm_topk_prob: bool,
    ) -> Self {
        let routing = match scoring {
            super::loop_ops::MoeScoringKind::Sigmoid => super::loop_ops::MoeRoutingFunc::Sigmoid,
            super::loop_ops::MoeScoringKind::Softmax => super::loop_ops::MoeRoutingFunc::Softmax,
        };
        Self {
            logits,
            bias,
            config: super::loop_ops::MoeRouterConfig::new(routing, route_scale, norm_topk_prob),
        }
    }
}

pub use super::loop_ops::MOE_ROUTE_REMAP_PLAN_E512_F32_KERNEL;

metal_params! {
    /// Mirrors `struct MoeRouteRemapPlanParams` in `crates/metal/kernels/nn_moe_grouped.metal`.
    #[derive(Debug)]
    pub struct MoeRouteRemapPlanParams {
        pub rows: u32,
        pub num_experts: u32,
        pub top_k: u32,
        pub norm_topk_prob: u32,
        pub scoring_func: u32,
        pub routed_scaling_factor: f32,
        pub w1_tiles_per_expert: u32,
        pub w2_tiles_per_expert: u32,
        pub layer_tag: u32,
        pub pad0: u32,
    }
}

/// Encode transactional 512-thread (`16`-SG, 1-lane-per-expert) register top-k router +
/// GPU `expert_to_slot` lookup + indirect grouped GEMV planner (`moe_route_remap_plan_e512_f32`).
///
/// On any resident slot miss (`expert_to_slot[eid] == u32::MAX`), atomically latches
/// `abort_layer` (`0 -> params.layer_tag`) and zeroes both indirect argument triplets.
#[allow(clippy::too_many_arguments)]
pub fn encode_moe_route_remap_plan_e512(
    encoder: &Encoder<'_>,
    router_logits: &Buffer,
    router_bias: Option<&Buffer>,
    expert_to_slot: &Buffer,
    abort_layer: &Buffer,
    raw_topk_ids_out: &Buffer,
    remapped_slots_out: &Buffer,
    topk_probs_out: &Buffer,
    active_experts: &Buffer,
    expert_offsets: &Buffer,
    grouped_tokens: &Buffer,
    grouped_weights: &Buffer,
    w1_indirect_args: &Buffer,
    w1_indirect_offset_bytes: usize,
    w2_indirect_args: &Buffer,
    w2_indirect_offset_bytes: usize,
    params: MoeRouteRemapPlanParams,
) -> Result<(), GpuError> {
    let rows = params.rows as usize;
    let num_experts = params.num_experts as usize;
    let top_k = params.top_k as usize;
    if rows == 0
        || rows > MAX_MOE_INDIRECT_GEMV_TOKENS
        || num_experts == 0
        || num_experts > MAX_MOE_EXPERTS
        || top_k == 0
        || top_k > super::loop_ops::MAX_MOE_TOPK
        || top_k > num_experts
        || params.scoring_func > 1
        || !params.routed_scaling_factor.is_finite()
        || params.routed_scaling_factor <= 0.0
        || params.layer_tag == 0
    {
        return Err(GpuError::Encode(
            "invalid moe_route_remap_plan_e512 configuration".into(),
        ));
    }
    let total_assign = rows
        .checked_mul(top_k)
        .ok_or_else(|| GpuError::Encode("moe_route_remap_plan_e512 assign overflow".into()))?;
    check_buf_bytes(
        router_logits,
        checked_f32_bytes(rows, num_experts, "router logits")?,
        "moe_route_remap_plan_e512 router_logits",
    )?;
    let (bias_buf, has_bias) = match router_bias {
        Some(b) => {
            check_buf_bytes(
                b,
                checked_f32_bytes(num_experts, 1, "router bias")?,
                "moe_route_remap_plan_e512 router_bias",
            )?;
            (b, 1u32)
        }
        None => (router_logits, 0u32),
    };
    check_buf_bytes(
        expert_to_slot,
        num_experts * std::mem::size_of::<u32>(),
        "moe_route_remap_plan_e512 expert_to_slot",
    )?;
    check_buf_bytes(
        abort_layer,
        std::mem::size_of::<u32>(),
        "moe_route_remap_plan_e512 abort_layer",
    )?;
    let assign_bytes = total_assign * std::mem::size_of::<u32>();
    check_buf_bytes(
        raw_topk_ids_out,
        assign_bytes,
        "moe_route_remap_plan_e512 raw_topk_ids_out",
    )?;
    check_buf_bytes(
        remapped_slots_out,
        assign_bytes,
        "moe_route_remap_plan_e512 remapped_slots_out",
    )?;
    check_buf_bytes(
        topk_probs_out,
        assign_bytes,
        "moe_route_remap_plan_e512 topk_probs_out",
    )?;
    check_buf_bytes(
        active_experts,
        total_assign.min(num_experts) * std::mem::size_of::<u32>(),
        "moe_route_remap_plan_e512 active_experts",
    )?;
    check_buf_bytes(
        expert_offsets,
        (total_assign.min(num_experts) + 1) * std::mem::size_of::<u32>(),
        "moe_route_remap_plan_e512 expert_offsets",
    )?;
    check_buf_bytes(
        grouped_tokens,
        assign_bytes,
        "moe_route_remap_plan_e512 grouped_tokens",
    )?;
    check_buf_bytes(
        grouped_weights,
        assign_bytes,
        "moe_route_remap_plan_e512 grouped_weights",
    )?;
    if !w1_indirect_offset_bytes.is_multiple_of(4) || !w2_indirect_offset_bytes.is_multiple_of(4) {
        return Err(GpuError::Encode(
            "moe_route_remap_plan_e512 indirect arg offsets must be 4-byte aligned".into(),
        ));
    }
    super::Range::check(w1_indirect_offset_bytes, 12, w1_indirect_args.len())?;
    super::Range::check(w2_indirect_offset_bytes, 12, w2_indirect_args.len())?;

    let effective_params = MoeRouteRemapPlanParams {
        pad0: (params.pad0 & !1u32) | has_bias,
        ..params
    };

    encoder.bind(0, router_logits);
    encoder.bind(1, bias_buf);
    encoder.bind(2, expert_to_slot);
    encoder.bind(3, abort_layer);
    encoder.bind(4, raw_topk_ids_out);
    encoder.bind(5, remapped_slots_out);
    encoder.bind(6, topk_probs_out);
    encoder.bind(7, active_experts);
    encoder.bind(8, expert_offsets);
    encoder.bind(9, grouped_tokens);
    encoder.bind(10, grouped_weights);
    encoder.bind_at(11, w1_indirect_args, w1_indirect_offset_bytes);
    encoder.bind_at(12, w2_indirect_args, w2_indirect_offset_bytes);
    encoder.set_bytes(13, effective_params.as_bytes());
    encoder.dispatch_threadgroups(MOE_ROUTE_REMAP_PLAN_E512_F32_KERNEL, 1, 1, 512)?;
    // Barrier so downstream indirect GEMV dispatches (`w1_indirect_args` /
    // `w2_indirect_args` and grouped routing tables) never observe stale writes
    // inside `Encoder::with_concurrent` (no-op in serial mode).
    encoder.memory_barrier_buffers();
    Ok(())
}

/// Convenience wrapper for [`encode_moe_route_remap_plan_e512`] targeting [`MoeGroupedWorkspace`]
/// (`w1_indirect_args` at offset `0`, `w2_indirect_args` at offset `12`).
#[allow(clippy::too_many_arguments)]
pub fn encode_moe_route_remap_plan_e512_ws(
    encoder: &Encoder<'_>,
    router_logits: &Buffer,
    router_bias: Option<&Buffer>,
    expert_to_slot: &Buffer,
    abort_layer: &Buffer,
    raw_topk_ids_out: &Buffer,
    ws: &MoeGroupedWorkspace,
    rows: usize,
    num_experts: usize,
    top_k: usize,
    scoring: super::loop_ops::MoeScoringKind,
    norm_topk_prob: bool,
    routed_scaling_factor: f32,
    w1_tiles_per_expert: usize,
    w2_tiles_per_expert: usize,
    layer_tag: u32,
) -> Result<(), GpuError> {
    let params = MoeRouteRemapPlanParams {
        rows: rows as u32,
        num_experts: num_experts as u32,
        top_k: top_k as u32,
        norm_topk_prob: u32::from(norm_topk_prob),
        scoring_func: match scoring {
            super::loop_ops::MoeScoringKind::Sigmoid => 0,
            super::loop_ops::MoeScoringKind::Softmax => 1,
        },
        routed_scaling_factor,
        w1_tiles_per_expert: w1_tiles_per_expert as u32,
        w2_tiles_per_expert: w2_tiles_per_expert as u32,
        layer_tag,
        pad0: u32::from(router_bias.is_some()),
    };
    encode_moe_route_remap_plan_e512(
        encoder,
        router_logits,
        router_bias,
        expert_to_slot,
        abort_layer,
        raw_topk_ids_out,
        &ws.topk_ids,
        &ws.topk_weights,
        &ws.active_experts,
        &ws.expert_offsets,
        &ws.grouped_tokens,
        &ws.grouped_weights,
        &ws.indirect_args,
        0,
        &ws.indirect_args,
        12,
        params,
    )
}

/// Fuse `moe_route_topk_f32` + `moe_plan_indirect_gemv` into one single-TG (`256`-thread)
/// launch (`moe_route_topk_plan_indirect_gemv_f32`) followed by Indirect Grouped MoE GEMV + `epilogue`.
#[allow(clippy::too_many_arguments)]
pub fn encode_moe_route_and_indirect_gemv_with_epilogue(
    encoder: &Encoder<'_>,
    logits: &Buffer,
    bias: Option<&Buffer>,
    scoring: super::loop_ops::MoeScoringKind,
    route_scale: f32,
    norm_topk_prob: bool,
    x: &Buffer,
    w13: MoeExpertWeights<'_>,
    w2: MoeExpertWeights<'_>,
    ws: &MoeGroupedWorkspace,
    num_tokens: usize,
    num_experts: usize,
    top_k: usize,
    hidden_size: usize,
    intermediate_size: usize,
    activation: MoeActivationKind,
    epilogue: MoeCombineEpilogue<'_>,
) -> Result<(), GpuError> {
    encode_moe_route_and_indirect_gemv_w13_with_epilogue(
        encoder,
        logits,
        bias,
        scoring,
        route_scale,
        norm_topk_prob,
        x,
        MoeW13Weights::Interleaved(w13),
        w2,
        ws,
        num_tokens,
        num_experts,
        top_k,
        hidden_size,
        intermediate_size,
        activation,
        epilogue,
    )
}

/// Maximum token count supported by [`encode_moe_route_and_tiled_r8_indirect_gemv_w13_with_epilogue`]
/// for ultra-sparse (`E >= 128`) multi-lane speculative verify (`M <= 64`, 8-token per-expert tiling).
pub const MAX_MOE_TILED_R8_INDIRECT_TOKENS: usize = 64;

/// Like [`encode_moe_route_and_indirect_gemv_with_epilogue`], accepting either interleaved
/// or zero-copy split gate/up `w13` weights and arbitrary-alignment `w2` weights.
#[allow(clippy::too_many_arguments)]
pub fn encode_moe_route_and_indirect_gemv_w13_with_epilogue(
    encoder: &Encoder<'_>,
    logits: &Buffer,
    bias: Option<&Buffer>,
    scoring: super::loop_ops::MoeScoringKind,
    route_scale: f32,
    norm_topk_prob: bool,
    x: &Buffer,
    w13: MoeW13Weights<'_>,
    w2: MoeExpertWeights<'_>,
    ws: &MoeGroupedWorkspace,
    num_tokens: usize,
    num_experts: usize,
    top_k: usize,
    hidden_size: usize,
    intermediate_size: usize,
    activation: MoeActivationKind,
    epilogue: MoeCombineEpilogue<'_>,
) -> Result<(), GpuError> {
    encode_moe_indirect_gemv_impl(
        encoder,
        Some(FusedMoeRouterLaunch::from_scoring(
            logits,
            bias,
            scoring,
            route_scale,
            norm_topk_prob,
        )),
        None,
        x,
        w13,
        w2,
        ws,
        num_tokens,
        num_experts,
        top_k,
        hidden_size,
        intermediate_size,
        activation,
        Some(epilogue),
        MAX_MOE_INDIRECT_GEMV_TOKENS,
        false,
    )
}

/// Additive 8-row-tiled (`_r8`) indirect grouped MoE GEMV for ultra-sparse
/// (`num_experts >= 128`) multi-lane speculative verify (`1..=64` tokens).
///
/// Avoids padding sparse experts (`M * top_k / E <= 2`) to `BM = 16` TensorOps
/// GEMM tiles while keeping `MAX_MOE_INDIRECT_GEMV_TOKENS` untouched for all
/// other callers.
#[allow(clippy::too_many_arguments)]
pub fn encode_moe_route_and_tiled_r8_indirect_gemv_w13_with_epilogue(
    encoder: &Encoder<'_>,
    logits: &Buffer,
    bias: Option<&Buffer>,
    scoring: super::loop_ops::MoeScoringKind,
    route_scale: f32,
    norm_topk_prob: bool,
    x: &Buffer,
    w13: MoeW13Weights<'_>,
    w2: MoeExpertWeights<'_>,
    ws: &MoeGroupedWorkspace,
    num_tokens: usize,
    num_experts: usize,
    top_k: usize,
    hidden_size: usize,
    intermediate_size: usize,
    activation: MoeActivationKind,
    epilogue: MoeCombineEpilogue<'_>,
) -> Result<(), GpuError> {
    encode_moe_indirect_gemv_impl(
        encoder,
        Some(FusedMoeRouterLaunch::from_scoring(
            logits,
            bias,
            scoring,
            route_scale,
            norm_topk_prob,
        )),
        None,
        x,
        w13,
        w2,
        ws,
        num_tokens,
        num_experts,
        top_k,
        hidden_size,
        intermediate_size,
        activation,
        Some(epilogue),
        MAX_MOE_TILED_R8_INDIRECT_TOKENS,
        true,
    )
}

/// Like [`encode_moe_route_and_indirect_gemv_w13_with_epilogue`], piggybacking
/// a same-shape Q4G64 shared expert onto the single-token (`num_tokens == 1`)
/// `w13`, `w2`, and combine dispatches when [`can_piggyback_moe_shared_q4_r1`] holds.
#[allow(clippy::too_many_arguments)]
pub fn encode_moe_route_and_indirect_gemv_w13_with_shared_and_epilogue(
    encoder: &Encoder<'_>,
    logits: &Buffer,
    bias: Option<&Buffer>,
    scoring: super::loop_ops::MoeScoringKind,
    route_scale: f32,
    norm_topk_prob: bool,
    x: &Buffer,
    w13: MoeW13Weights<'_>,
    w2: MoeExpertWeights<'_>,
    shared: MoeSharedQ4Weights<'_>,
    ws: &MoeGroupedWorkspace,
    num_experts: usize,
    top_k: usize,
    hidden_size: usize,
    intermediate_size: usize,
    activation: MoeActivationKind,
    epilogue: MoeCombineEpilogue<'_>,
) -> Result<(), GpuError> {
    if !can_piggyback_moe_shared_q4_r1(
        encoder,
        w13,
        w2,
        shared,
        ws,
        num_experts,
        top_k,
        hidden_size,
        intermediate_size,
    ) {
        return Err(GpuError::Encode(
            "encode_moe_route_and_indirect_gemv_w13_with_shared_and_epilogue preconditions not met"
                .into(),
        ));
    }
    encode_moe_indirect_gemv_impl(
        encoder,
        Some(FusedMoeRouterLaunch::from_scoring(
            logits,
            bias,
            scoring,
            route_scale,
            norm_topk_prob,
        )),
        Some((shared, false)),
        x,
        w13,
        w2,
        ws,
        1,
        num_experts,
        top_k,
        hidden_size,
        intermediate_size,
        activation,
        Some(epilogue),
        MAX_MOE_INDIRECT_GEMV_TOKENS,
        false,
    )
}

/// Like [`encode_moe_route_and_indirect_gemv_w13_with_shared_and_epilogue`],
/// weighting the piggybacked shared expert by `sigmoid(logits[num_experts])`
/// when `logits` holds `[1, num_experts + 1]` fused router + shared-gate logits.
#[allow(clippy::too_many_arguments)]
pub fn encode_moe_route_and_indirect_gemv_w13_with_sigmoid_gated_shared_and_epilogue(
    encoder: &Encoder<'_>,
    logits: &Buffer,
    bias: Option<&Buffer>,
    scoring: super::loop_ops::MoeScoringKind,
    route_scale: f32,
    norm_topk_prob: bool,
    x: &Buffer,
    w13: MoeW13Weights<'_>,
    w2: MoeExpertWeights<'_>,
    shared: MoeSharedQ4Weights<'_>,
    ws: &MoeGroupedWorkspace,
    num_experts: usize,
    top_k: usize,
    hidden_size: usize,
    intermediate_size: usize,
    activation: MoeActivationKind,
    epilogue: MoeCombineEpilogue<'_>,
) -> Result<(), GpuError> {
    if !can_piggyback_moe_shared_q4_r1(
        encoder,
        w13,
        w2,
        shared,
        ws,
        num_experts,
        top_k,
        hidden_size,
        intermediate_size,
    ) || ws.grouped_weights.len() < (top_k + 1) * 4
        || logits.len() < (num_experts + 1) * 4
    {
        return Err(GpuError::Encode(
            "encode_moe_route_and_indirect_gemv_w13_with_sigmoid_gated_shared_and_epilogue preconditions not met"
                .into(),
        ));
    }
    encode_moe_indirect_gemv_impl(
        encoder,
        Some(FusedMoeRouterLaunch::from_scoring(
            logits,
            bias,
            scoring,
            route_scale,
            norm_topk_prob,
        )),
        Some((shared, true)),
        x,
        w13,
        w2,
        ws,
        1,
        num_experts,
        top_k,
        hidden_size,
        intermediate_size,
        activation,
        Some(epilogue),
        MAX_MOE_INDIRECT_GEMV_TOKENS,
        false,
    )
}

/// Like [`encode_moe_route_and_indirect_gemv_w13_with_sigmoid_gated_shared_and_epilogue`],
/// omitting `moe_combine_topk_bf16` so a downstream fused consumer can reduce the
/// `top_k + 1` pre-weighted BF16 rows in `ws.expert_y` directly in registers.
#[allow(clippy::too_many_arguments)]
pub fn encode_moe_route_and_indirect_gemv_w13_with_sigmoid_gated_shared_deferred_combine(
    encoder: &Encoder<'_>,
    logits: &Buffer,
    bias: Option<&Buffer>,
    scoring: super::loop_ops::MoeScoringKind,
    route_scale: f32,
    norm_topk_prob: bool,
    x: &Buffer,
    w13: MoeW13Weights<'_>,
    w2: MoeExpertWeights<'_>,
    shared: MoeSharedQ4Weights<'_>,
    ws: &MoeGroupedWorkspace,
    num_experts: usize,
    top_k: usize,
    hidden_size: usize,
    intermediate_size: usize,
    activation: MoeActivationKind,
) -> Result<(), GpuError> {
    if !can_piggyback_moe_shared_q4_r1(
        encoder,
        w13,
        w2,
        shared,
        ws,
        num_experts,
        top_k,
        hidden_size,
        intermediate_size,
    ) || ws.grouped_weights.len() < (top_k + 1) * 4
        || logits.len() < (num_experts + 1) * 4
    {
        return Err(GpuError::Encode(
            "encode_moe_route_and_indirect_gemv_w13_with_sigmoid_gated_shared_deferred_combine preconditions not met"
                .into(),
        ));
    }
    encode_moe_indirect_gemv_impl(
        encoder,
        Some(FusedMoeRouterLaunch::from_scoring(
            logits,
            bias,
            scoring,
            route_scale,
            norm_topk_prob,
        )),
        Some((shared, true)),
        x,
        w13,
        w2,
        ws,
        1,
        num_experts,
        top_k,
        hidden_size,
        intermediate_size,
        activation,
        None,
        MAX_MOE_INDIRECT_GEMV_TOKENS,
        false,
    )
}

/// Encode Decode / Small-Batch (`num_tokens <= 16`) Indirect Grouped MoE GEMV with `epilogue`.
#[allow(clippy::too_many_arguments)]
pub fn encode_moe_indirect_gemv_with_epilogue(
    encoder: &Encoder<'_>,
    x: &Buffer,
    w13: MoeExpertWeights<'_>,
    w2: MoeExpertWeights<'_>,
    ws: &MoeGroupedWorkspace,
    num_tokens: usize,
    num_experts: usize,
    top_k: usize,
    hidden_size: usize,
    intermediate_size: usize,
    activation: MoeActivationKind,
    epilogue: MoeCombineEpilogue<'_>,
) -> Result<(), GpuError> {
    encode_moe_indirect_gemv_w13_with_epilogue(
        encoder,
        x,
        MoeW13Weights::Interleaved(w13),
        w2,
        ws,
        num_tokens,
        num_experts,
        top_k,
        hidden_size,
        intermediate_size,
        activation,
        epilogue,
    )
}

/// Like [`encode_moe_indirect_gemv_with_epilogue`], accepting either interleaved
/// or zero-copy split gate/up `w13` weights and arbitrary-alignment `w2` weights.
#[allow(clippy::too_many_arguments)]
pub fn encode_moe_indirect_gemv_w13_with_epilogue(
    encoder: &Encoder<'_>,
    x: &Buffer,
    w13: MoeW13Weights<'_>,
    w2: MoeExpertWeights<'_>,
    ws: &MoeGroupedWorkspace,
    num_tokens: usize,
    num_experts: usize,
    top_k: usize,
    hidden_size: usize,
    intermediate_size: usize,
    activation: MoeActivationKind,
    epilogue: MoeCombineEpilogue<'_>,
) -> Result<(), GpuError> {
    encode_moe_indirect_gemv_impl(
        encoder,
        None,
        None,
        x,
        w13,
        w2,
        ws,
        num_tokens,
        num_experts,
        top_k,
        hidden_size,
        intermediate_size,
        activation,
        Some(epilogue),
        MAX_MOE_INDIRECT_GEMV_TOKENS,
        false,
    )
}

fn should_use_q4_w2_qw_r8(encoder: &Encoder<'_>, both_q4_fast: bool, num_tokens: usize) -> bool {
    both_q4_fast
        && (2..=8).contains(&num_tokens)
        && !encoder.device.supports_moe_tensor_gemm()
        && encoder
            .device
            .pipelines
            .contains_key(MOE_GEMV_W2_Q4_QW_BF16_R8_KERNEL)
}

#[allow(clippy::too_many_arguments)]
fn encode_moe_indirect_gemv_impl(
    encoder: &Encoder<'_>,
    fused_router: Option<FusedMoeRouterLaunch<'_>>,
    shared_q4_opt: Option<(MoeSharedQ4Weights<'_>, bool)>,
    x: &Buffer,
    w13: MoeW13Weights<'_>,
    w2: MoeExpertWeights<'_>,
    ws: &MoeGroupedWorkspace,
    num_tokens: usize,
    num_experts: usize,
    top_k: usize,
    hidden_size: usize,
    intermediate_size: usize,
    activation: MoeActivationKind,
    epilogue: Option<MoeCombineEpilogue<'_>>,
    max_tokens_limit: usize,
    force_tile_r8: bool,
) -> Result<(), GpuError> {
    if num_tokens == 0 || num_tokens > max_tokens_limit || num_tokens > ws.max_tokens() {
        return Err(GpuError::Encode(format!(
            "encode_moe_indirect_gemv_with_epilogue requires 1..={max_tokens_limit} tokens, got {num_tokens}"
        )));
    }
    validate_moe_expert_count(num_experts, "encode_moe_indirect_gemv_with_epilogue")?;
    if force_tile_r8 && num_tokens > 8 {
        let max_tiles = num_experts + (num_tokens * top_k).div_ceil(8) + 1;
        check_buf_bytes(&ws.active_experts, max_tiles * 4, "MoE active_experts")?;
        check_buf_bytes(
            &ws.expert_offsets,
            (max_tiles + 1) * 4,
            "MoE expert_offsets",
        )?;
    }
    check_buf_bytes(
        x,
        checked_f32_bytes(num_tokens, hidden_size, "MoE GEMV x")?,
        "MoE GEMV x",
    )?;
    if let Some(ep) = epilogue {
        validate_moe_epilogue(ep, num_tokens, hidden_size)?;
    }
    validate_moe_w13_weights(
        w13,
        num_experts,
        intermediate_size,
        hidden_size,
        true,
        "MoE w13",
    )?;
    validate_moe_weights_common(
        w2,
        num_experts,
        hidden_size,
        intermediate_size,
        true,
        "MoE w2",
    )?;

    let (act_kind, gate_sc, up_sc) = activation_raw(activation)?;
    let both_q4_fast = num_tokens <= max_tokens_limit
        && w13.is_q4()
        && matches!(w2, MoeExpertWeights::Affine { bits: 4, .. })
        && hidden_size.is_multiple_of(64)
        && intermediate_size.is_multiple_of(64);
    let chunk_r8 = num_tokens > 8
        && (force_tile_r8
            || (!encoder.device.supports_moe_tensor_gemm()
                && num_tokens.saturating_mul(top_k) <= num_experts))
        && w13.is_affine()
        && matches!(w2, MoeExpertWeights::Affine { .. });
    let max_tile_tokens: u32 = if chunk_r8 { 8 } else { 0 };
    let w13_use_r1 = num_tokens == 1 && w13.is_affine();
    let w13_use_c2_r16 = both_q4_fast && num_tokens > 8 && !chunk_r8;
    let w13_split_p4_aligned = hidden_size.is_multiple_of(64) && w13_split_q4_p4_is_aligned(w13);
    let w13_use_split_q4_p4_r1 = num_tokens == 1
        && w13_split_p4_aligned
        && encoder
            .device
            .pipelines
            .contains_key(MOE_GEMV_SPLIT_Q4_P4_R1_KERNEL);
    let w13_use_split_q4_p4_r8 = (num_tokens > 1 && (num_tokens <= 8 || chunk_r8))
        && w13_split_p4_aligned
        && encoder
            .device
            .pipelines
            .contains_key(MOE_GEMV_SPLIT_Q4_P4_R8_KERNEL);
    let w2_aligned = w2_is_aligned(w2);
    let w2_p4_aligned = w2_p4_is_aligned(w2);
    let use_q4_w2_qw_r8 = w2_aligned && should_use_q4_w2_qw_r8(encoder, both_q4_fast, num_tokens);
    let use_q4_w2_qw_p4_r1 = both_q4_fast
        && num_tokens == 1
        && w2_p4_aligned
        && (!w2_aligned || (intermediate_size <= 512 && encoder.device.supports_moe_tensor_gemm()))
        && encoder
            .device
            .pipelines
            .contains_key(MOE_GEMV_W2_Q4_QW_P4_BF16_R1_KERNEL);
    let use_q4_w2_qw_p4_r8 = both_q4_fast
        && num_tokens > 1
        && (num_tokens <= 8 || chunk_r8)
        && w2_p4_aligned
        && (!w2_aligned || (intermediate_size <= 512 && encoder.device.supports_moe_tensor_gemm()))
        && encoder
            .device
            .pipelines
            .contains_key(MOE_GEMV_W2_Q4_QW_P4_BF16_R8_KERNEL);
    let bf16_combine_available = match epilogue {
        None => true,
        Some(MoeCombineEpilogue::PlainOut(_)) => encoder
            .device
            .pipelines
            .contains_key(MOE_COMBINE_TOPK_BF16_KERNEL),
        Some(MoeCombineEpilogue::ResidualAdd(_)) => encoder
            .device
            .pipelines
            .contains_key(MOE_COMBINE_TOPK_BF16_ADD_KERNEL),
        Some(MoeCombineEpilogue::ResidualAddRmsNorm { .. }) => encoder
            .device
            .pipelines
            .contains_key(MOE_COMBINE_TOPK_BF16_ADD_RMSNORM_KERNEL),
        Some(MoeCombineEpilogue::FusedShortConv { lanes, .. }) => {
            if lanes.iter().any(|l| l.rows > MAX_SHORTCONV_BATCHED_ROWS) {
                encoder
                    .device
                    .pipelines
                    .contains_key(MOE_COMBINE_SHORTCONV_PREFILL_BF16_KERNEL)
                    && encoder
                        .device
                        .pipelines
                        .contains_key(MOE_COMBINE_UPDATE_RING_BF16_KERNEL)
            } else {
                encoder
                    .device
                    .pipelines
                    .contains_key(MOE_COMBINE_SHORTCONV_BATCHED_BF16_KERNEL)
            }
        }
    };
    let both_q5_p4_fast = num_tokens <= max_tokens_limit
        && (num_tokens <= 8 || chunk_r8)
        && shared_q4_opt.is_none()
        && w13_split_q5_p4_is_aligned(w13)
        && w2_q5_p4_is_aligned(w2)
        && hidden_size.is_multiple_of(64)
        && intermediate_size.is_multiple_of(64)
        && intermediate_size >= 256
        && bf16_combine_available
        && encoder
            .device
            .pipelines
            .contains_key(MOE_GEMV_SPLIT_Q5_P4_R1_KERNEL)
        && encoder
            .device
            .pipelines
            .contains_key(MOE_GEMV_SPLIT_Q5_P4_R8_KERNEL)
        && encoder
            .device
            .pipelines
            .contains_key(MOE_GEMV_W2_Q5_QW_P4_BF16_R1_KERNEL)
        && encoder
            .device
            .pipelines
            .contains_key(MOE_GEMV_W2_Q5_QW_P4_BF16_R8_KERNEL);
    let w13_use_split_q5_p4_r1 = both_q5_p4_fast && num_tokens == 1;
    let w13_use_split_q5_p4_r8 = both_q5_p4_fast && num_tokens > 1;
    let use_q5_w2_qw_p4_r1 = both_q5_p4_fast && num_tokens == 1;
    let use_q5_w2_qw_p4_r8 = both_q5_p4_fast && num_tokens > 1;
    let use_bf16_combine = both_q4_fast || both_q5_p4_fast;
    let w2_use_r1 = !both_q4_fast
        && !both_q5_p4_fast
        && num_tokens == 1
        && matches!(w2, MoeExpertWeights::Affine { .. });
    let w13_gx = if w13_use_split_q4_p4_r8 {
        intermediate_size.div_ceil(16)
    } else if w13_use_split_q5_p4_r8 || w13_use_c2_r16 || w13_use_r1 {
        intermediate_size.div_ceil(8)
    } else {
        intermediate_size.div_ceil(4)
    };
    let shared_q4 = shared_q4_opt.map(|(s, _)| s);
    let shared_sigmoid_gated = shared_q4_opt.is_some_and(|(_, g)| g);
    let piggyback_shared = shared_q4.is_some();
    if let Some(shared) = shared_q4 {
        let w13_packed = intermediate_size * (hidden_size / 8) * 4;
        let w13_meta = intermediate_size * (hidden_size / 64) * 2;
        let w2_packed = hidden_size * (intermediate_size / 8) * 4;
        let w2_meta = hidden_size * (intermediate_size / 64) * 2;
        check_buf_bytes(shared.gate_packed, w13_packed, "shared gate_packed")?;
        check_buf_bytes(shared.gate_scales, w13_meta, "shared gate_scales")?;
        check_buf_bytes(shared.gate_biases, w13_meta, "shared gate_biases")?;
        check_buf_bytes(shared.up_packed, w13_packed, "shared up_packed")?;
        check_buf_bytes(shared.up_scales, w13_meta, "shared up_scales")?;
        check_buf_bytes(shared.up_biases, w13_meta, "shared up_biases")?;
        check_buf_bytes(shared.down_packed, w2_packed, "shared down_packed")?;
        check_buf_bytes(shared.down_scales, w2_meta, "shared down_scales")?;
        check_buf_bytes(shared.down_biases, w2_meta, "shared down_biases")?;
    }
    let w2_gx = if piggyback_shared || use_q4_w2_qw_p4_r1 || use_q5_w2_qw_p4_r1 {
        hidden_size.div_ceil(32)
    } else if both_q4_fast || both_q5_p4_fast {
        hidden_size.div_ceil(16)
    } else if w2_use_r1 {
        hidden_size.div_ceil(8)
    } else {
        hidden_size.div_ceil(4)
    };

    if let Some(router) = fused_router {
        if num_experts == 0
            || num_experts > MAX_MOE_EXPERTS
            || top_k == 0
            || top_k > super::loop_ops::MAX_MOE_TOPK
            || top_k > num_experts
            || !router.config.route_scale.is_finite()
            || router.config.route_scale <= 0.0
        {
            return Err(GpuError::Encode(
                "invalid moe_route_topk_plan_indirect_gemv_f32 configuration".into(),
            ));
        }
        let noaux_packed = if let Some(noaux) = router.config.noaux_tc {
            noaux.validate(num_experts)?;
            noaux.pack_u16_pair()
        } else {
            0
        };
        check_buf_bytes(
            router.logits,
            checked_f32_bytes(num_tokens, num_experts, "router logits")?,
            "router logits",
        )?;
        let out_bytes = checked_f32_bytes(num_tokens, top_k, "router topk")?;
        check_buf_bytes(&ws.topk_ids, out_bytes, "topk_ids")?;
        check_buf_bytes(&ws.topk_weights, out_bytes, "topk_weights")?;
        let (bias_buf, has_bias) = match router.bias {
            Some(b) => {
                check_buf_bytes(
                    b,
                    checked_f32_bytes(num_experts, 1, "router bias")?,
                    "router bias",
                )?;
                (b, 1u32)
            }
            None => (router.logits, 0u32),
        };
        let (fused_kernel, fused_threads) = if num_tokens == 1
            && num_experts <= MAX_MOE_EXPERTS_BASE
            && max_tile_tokens == 0
            && router.config.routing != super::loop_ops::MoeRoutingFunc::SqrtSoftplus
            && router.config.noaux_tc.is_none()
            && encoder
                .device
                .pipelines
                .contains_key(MOE_ROUTE_TOPK_PLAN_INDIRECT_GEMV_R1_F32_KERNEL)
        {
            (MOE_ROUTE_TOPK_PLAN_INDIRECT_GEMV_R1_F32_KERNEL, 32)
        } else {
            moe_route_plan_indirect_gemv_kernel(num_experts)
        };
        if num_tokens <= MAX_MOE_INDIRECT_GEMV_TOKENS
            && encoder.device.pipelines.contains_key(fused_kernel)
        {
            let shared_mode = if shared_sigmoid_gated {
                2u32
            } else {
                u32::from(piggyback_shared)
            };
            let rp = MoeRoutePlanGemvParams {
                num_tokens: num_tokens as u32,
                num_experts: num_experts as u32,
                top_k: top_k as u32,
                scoring: router.config.routing.as_raw(),
                has_bias,
                norm_topk_prob: u32::from(router.config.norm_topk_prob),
                route_scale: router.config.route_scale,
                w13_groups_x: w13_gx as u32,
                w2_groups_x: w2_gx as u32,
                max_tile_tokens,
                shared_mode,
                pad2: noaux_packed,
            };

            encoder.bind(0, router.logits);
            encoder.bind(1, bias_buf);
            encoder.bind(2, &ws.topk_ids);
            encoder.bind(3, &ws.topk_weights);
            encoder.bind(4, &ws.active_experts);
            encoder.bind(5, &ws.expert_offsets);
            encoder.bind(6, &ws.grouped_tokens);
            encoder.bind(7, &ws.grouped_weights);
            encoder.bind(8, &ws.assign_to_grouped);
            encoder.bind(9, &ws.indirect_args);
            encoder.set_bytes(10, rp.as_bytes());
            encoder.dispatch_threadgroups(fused_kernel, 1, 1, fused_threads)?;
        } else {
            super::loop_ops::encode_moe_route_topk_configured(
                encoder,
                router.logits,
                router.bias,
                &ws.topk_ids,
                &ws.topk_weights,
                num_tokens,
                num_experts,
                top_k,
                router.config,
            )?;
            let plan_params = MoePlanParams {
                num_tokens: num_tokens as u32,
                num_experts: num_experts as u32,
                top_k: top_k as u32,
                hidden_size: hidden_size as u32,
                intermediate_size: intermediate_size as u32,
                w13_groups_x: w13_gx as u32,
                w2_groups_x: w2_gx as u32,
                max_tile_tokens,
            };
            encoder.bind(0, &ws.topk_ids);
            encoder.bind(1, &ws.topk_weights);
            encoder.bind(2, &ws.active_experts);
            encoder.bind(3, &ws.expert_offsets);
            encoder.bind(4, &ws.grouped_tokens);
            encoder.bind(5, &ws.grouped_weights);
            encoder.bind(6, &ws.assign_to_grouped);
            encoder.bind(7, &ws.indirect_args);
            encoder.set_bytes(8, plan_params.as_bytes());
            let (plan_kernel, plan_threads) = moe_plan_indirect_gemv_kernel(num_experts);
            encoder.dispatch_threadgroups(plan_kernel, 1, 1, plan_threads)?;
        }
    } else {
        let plan_params = MoePlanParams {
            num_tokens: num_tokens as u32,
            num_experts: num_experts as u32,
            top_k: top_k as u32,
            hidden_size: hidden_size as u32,
            intermediate_size: intermediate_size as u32,
            w13_groups_x: w13_gx as u32,
            w2_groups_x: w2_gx as u32,
            max_tile_tokens,
        };

        encoder.bind(0, &ws.topk_ids);
        encoder.bind(1, &ws.topk_weights);
        encoder.bind(2, &ws.active_experts);
        encoder.bind(3, &ws.expert_offsets);
        encoder.bind(4, &ws.grouped_tokens);
        encoder.bind(5, &ws.grouped_weights);
        encoder.bind(6, &ws.assign_to_grouped);
        encoder.bind(7, &ws.indirect_args);
        encoder.set_bytes(8, plan_params.as_bytes());
        let (plan_kernel, plan_threads) = moe_plan_indirect_gemv_kernel(num_experts);
        encoder.dispatch_threadgroups(plan_kernel, 1, 1, plan_threads)?;
    }

    let w13_align16 = hidden_size.is_multiple_of(32)
        && matches!(
            w13,
            MoeW13Weights::SplitAffine {
                gate_packed,
                up_packed,
                ..
            } if gate_packed.gpu_address().is_multiple_of(16)
                && up_packed.gpu_address().is_multiple_of(16)
        )
        && shared_q4.is_none_or(|s| {
            s.gate_packed.gpu_address().is_multiple_of(16)
                && s.up_packed.gpu_address().is_multiple_of(16)
        });
    let w2_align16 = intermediate_size.is_multiple_of(64)
        && matches!(
            w2,
            MoeExpertWeights::Affine { packed, .. } if packed.gpu_address().is_multiple_of(16)
        )
        && shared_q4.is_none_or(|s| s.down_packed.gpu_address().is_multiple_of(16));
    let pad1_flags = u32::from(shared_sigmoid_gated)
        | (u32::from(w13_align16) << 1)
        | (u32::from(w2_align16) << 2);

    let exec_params = MoeExecParams {
        num_tokens: num_tokens as u32,
        hidden_size: hidden_size as u32,
        intermediate_size: intermediate_size as u32,
        act_kind,
        gate_softcap: gate_sc,
        up_softcap: up_sc,
        shared_slot: if piggyback_shared { top_k as u32 } else { 0 },
        flags: pad1_flags,
    };

    match w13 {
        MoeW13Weights::Interleaved(MoeExpertWeights::Affine {
            bits,
            packed,
            scales,
            biases,
        }) => {
            let kname = if num_tokens == 1 {
                match bits {
                    4 => "moe_gemv_w13_situ_q4_r1",
                    5 => "moe_gemv_w13_situ_q5_r1",
                    6 => "moe_gemv_w13_situ_q6_r1",
                    8 => "moe_gemv_w13_situ_q8_r1",
                    _ => return Err(GpuError::Encode("invalid w13 bits".into())),
                }
            } else if num_tokens <= 8 || chunk_r8 {
                match bits {
                    4 => "moe_gemv_w13_situ_q4_r8",
                    5 => "moe_gemv_w13_situ_q5_r8",
                    6 => "moe_gemv_w13_situ_q6_r8",
                    8 => "moe_gemv_w13_situ_q8_r8",
                    _ => return Err(GpuError::Encode("invalid w13 bits".into())),
                }
            } else {
                match bits {
                    4 if both_q4_fast => MOE_GEMV_W13_SITU_Q4_C2_R16_KERNEL,
                    4 => "moe_gemv_w13_situ_q4",
                    5 => "moe_gemv_w13_situ_q5",
                    6 => "moe_gemv_w13_situ_q6",
                    8 => "moe_gemv_w13_situ_q8",
                    _ => return Err(GpuError::Encode("invalid w13 bits".into())),
                }
            };
            encoder.bind(0, x);
            encoder.bind(1, packed);
            encoder.bind(2, scales);
            encoder.bind(3, biases);
            encoder.bind(4, &ws.active_experts);
            encoder.bind(5, &ws.expert_offsets);
            encoder.bind(6, &ws.grouped_tokens);
            encoder.bind(7, &ws.inter_buf);
            encoder.set_bytes(8, exec_params.as_bytes());
            encoder.dispatch_threadgroups_indirect(kname, &ws.indirect_args, 0, 128)?;
        }
        MoeW13Weights::Interleaved(MoeExpertWeights::Bf16 { weight }) => {
            encoder.bind(0, x);
            encoder.bind(1, weight);
            encoder.bind(2, &ws.active_experts);
            encoder.bind(3, &ws.expert_offsets);
            encoder.bind(4, &ws.grouped_tokens);
            encoder.bind(5, &ws.inter_buf);
            encoder.set_bytes(6, exec_params.as_bytes());
            encoder.dispatch_threadgroups_indirect(
                "moe_gemv_w13_situ_bf16",
                &ws.indirect_args,
                0,
                128,
            )?;
        }
        MoeW13Weights::Interleaved(MoeExpertWeights::F32 { weight }) => {
            encoder.bind(0, x);
            encoder.bind(1, weight);
            encoder.bind(2, &ws.active_experts);
            encoder.bind(3, &ws.expert_offsets);
            encoder.bind(4, &ws.grouped_tokens);
            encoder.bind(5, &ws.inter_buf);
            encoder.set_bytes(6, exec_params.as_bytes());
            encoder.dispatch_threadgroups_indirect(
                "moe_gemv_w13_situ_f32",
                &ws.indirect_args,
                0,
                128,
            )?;
        }
        MoeW13Weights::SplitAffine {
            bits,
            gate_packed,
            gate_scales,
            gate_biases,
            up_packed,
            up_scales,
            up_biases,
        } => {
            let kname = if num_tokens == 1 {
                match bits {
                    4 if w13_use_split_q4_p4_r1 => MOE_GEMV_SPLIT_Q4_P4_R1_KERNEL,
                    4 => "moe_gemv_split_gate_up_situ_q4_r1",
                    5 if w13_use_split_q5_p4_r1 => MOE_GEMV_SPLIT_Q5_P4_R1_KERNEL,
                    5 => "moe_gemv_split_gate_up_situ_q5_r1",
                    6 => "moe_gemv_split_gate_up_situ_q6_r1",
                    8 => "moe_gemv_split_gate_up_situ_q8_r1",
                    _ => return Err(GpuError::Encode("invalid w13 bits".into())),
                }
            } else if num_tokens <= 8 || chunk_r8 {
                match bits {
                    4 if w13_use_split_q4_p4_r8 => MOE_GEMV_SPLIT_Q4_P4_R8_KERNEL,
                    4 => "moe_gemv_split_gate_up_situ_q4_r8",
                    5 if w13_use_split_q5_p4_r8 => MOE_GEMV_SPLIT_Q5_P4_R8_KERNEL,
                    5 => "moe_gemv_split_gate_up_situ_q5_r8",
                    6 => "moe_gemv_split_gate_up_situ_q6_r8",
                    8 => "moe_gemv_split_gate_up_situ_q8_r8",
                    _ => return Err(GpuError::Encode("invalid w13 bits".into())),
                }
            } else {
                match bits {
                    4 if both_q4_fast => MOE_GEMV_SPLIT_Q4_C2_R16_KERNEL,
                    4 => "moe_gemv_split_gate_up_situ_q4",
                    5 => "moe_gemv_split_gate_up_situ_q5",
                    6 => "moe_gemv_split_gate_up_situ_q6",
                    8 => "moe_gemv_split_gate_up_situ_q8",
                    _ => return Err(GpuError::Encode("invalid w13 bits".into())),
                }
            };
            encoder.bind(0, x);
            encoder.bind(1, gate_packed);
            encoder.bind(2, gate_scales);
            encoder.bind(3, gate_biases);
            encoder.bind(4, up_packed);
            encoder.bind(5, up_scales);
            encoder.bind(6, up_biases);
            encoder.bind(7, &ws.active_experts);
            encoder.bind(8, &ws.expert_offsets);
            encoder.bind(9, &ws.grouped_tokens);
            encoder.bind(10, &ws.inter_buf);
            encoder.set_bytes(11, exec_params.as_bytes());
            if let Some(shared) = shared_q4 {
                encoder.bind(12, shared.gate_packed);
                encoder.bind(13, shared.gate_scales);
                encoder.bind(14, shared.gate_biases);
                encoder.bind(15, shared.up_packed);
                encoder.bind(16, shared.up_scales);
                encoder.bind(17, shared.up_biases);
                let hw_gx = intermediate_size.div_ceil(16);
                let (shared_kname, shared_gx) = if hw_gx * (top_k + 1) >= 128
                    && encoder
                        .device
                        .pipelines
                        .contains_key(MOE_GEMV_SPLIT_Q4_HW_P4_SHARED_R1_KERNEL)
                {
                    (MOE_GEMV_SPLIT_Q4_HW_P4_SHARED_R1_KERNEL, hw_gx)
                } else {
                    (MOE_GEMV_SPLIT_Q4_P4_SHARED_R1_KERNEL, w13_gx)
                };
                encoder.dispatch_threadgroups(shared_kname, shared_gx, top_k + 1, 128)?;
            } else {
                encoder.dispatch_threadgroups_indirect(kname, &ws.indirect_args, 0, 128)?;
            }
        }
        MoeW13Weights::SplitBf16 { gate, up } => {
            encoder.bind(0, x);
            encoder.bind(1, gate);
            encoder.bind(2, up);
            encoder.bind(3, &ws.active_experts);
            encoder.bind(4, &ws.expert_offsets);
            encoder.bind(5, &ws.grouped_tokens);
            encoder.bind(6, &ws.inter_buf);
            encoder.set_bytes(7, exec_params.as_bytes());
            encoder.dispatch_threadgroups_indirect(
                "moe_gemv_split_gate_up_situ_bf16",
                &ws.indirect_args,
                0,
                128,
            )?;
        }
        MoeW13Weights::SplitF32 { gate, up } => {
            encoder.bind(0, x);
            encoder.bind(1, gate);
            encoder.bind(2, up);
            encoder.bind(3, &ws.active_experts);
            encoder.bind(4, &ws.expert_offsets);
            encoder.bind(5, &ws.grouped_tokens);
            encoder.bind(6, &ws.inter_buf);
            encoder.set_bytes(7, exec_params.as_bytes());
            encoder.dispatch_threadgroups_indirect(
                "moe_gemv_split_gate_up_situ_f32",
                &ws.indirect_args,
                0,
                128,
            )?;
        }
        MoeW13Weights::Single(_) | MoeW13Weights::Interleaved(MoeExpertWeights::Mxfp4 { .. }) => {
            return Err(GpuError::Encode(
                "Single/MXFP4 MoE GEMV requires the single-matrix MXFP4 or Q3G64 MoE encoders"
                    .into(),
            ));
        }
    }

    match w2 {
        MoeExpertWeights::Affine {
            bits,
            packed,
            scales,
            biases,
        } => {
            let kname = if use_q4_w2_qw_p4_r1 {
                MOE_GEMV_W2_Q4_QW_P4_BF16_R1_KERNEL
            } else if use_q4_w2_qw_p4_r8 {
                MOE_GEMV_W2_Q4_QW_P4_BF16_R8_KERNEL
            } else if use_q5_w2_qw_p4_r1 {
                MOE_GEMV_W2_Q5_QW_P4_BF16_R1_KERNEL
            } else if use_q5_w2_qw_p4_r8 {
                MOE_GEMV_W2_Q5_QW_P4_BF16_R8_KERNEL
            } else if w2_aligned {
                if num_tokens == 1 {
                    match bits {
                        4 if both_q4_fast => MOE_GEMV_W2_Q4_HW2_BF16_R1_KERNEL,
                        4 => "moe_gemv_w2_q4_r1",
                        5 => "moe_gemv_w2_q5_r1",
                        6 => "moe_gemv_w2_q6_r1",
                        8 => "moe_gemv_w2_q8_r1",
                        _ => return Err(GpuError::Encode("invalid w2 bits".into())),
                    }
                } else if num_tokens <= 8 || chunk_r8 {
                    match bits {
                        4 if use_q4_w2_qw_r8 => MOE_GEMV_W2_Q4_QW_BF16_R8_KERNEL,
                        4 if both_q4_fast => MOE_GEMV_W2_Q4_HW2_BF16_R8_KERNEL,
                        4 => "moe_gemv_w2_q4_r8",
                        5 => "moe_gemv_w2_q5_r8",
                        6 => "moe_gemv_w2_q6_r8",
                        8 => "moe_gemv_w2_q8_r8",
                        _ => return Err(GpuError::Encode("invalid w2 bits".into())),
                    }
                } else {
                    match bits {
                        4 if both_q4_fast => MOE_GEMV_W2_Q4_HW2_BF16_R16_KERNEL,
                        4 => "moe_gemv_w2_q4",
                        5 => "moe_gemv_w2_q5",
                        6 => "moe_gemv_w2_q6",
                        8 => "moe_gemv_w2_q8",
                        _ => return Err(GpuError::Encode("invalid w2 bits".into())),
                    }
                }
            } else if num_tokens == 1 {
                match bits {
                    4 if both_q4_fast => MOE_GEMV_W2_U8_Q4_HW2_BF16_R1_KERNEL,
                    4 => "moe_gemv_w2_u8_q4_r1",
                    5 => "moe_gemv_w2_u8_q5_r1",
                    6 => "moe_gemv_w2_u8_q6_r1",
                    8 => "moe_gemv_w2_u8_q8_r1",
                    _ => return Err(GpuError::Encode("invalid w2 bits".into())),
                }
            } else if num_tokens <= 8 || chunk_r8 {
                match bits {
                    4 if both_q4_fast => MOE_GEMV_W2_U8_Q4_HW2_BF16_R8_KERNEL,
                    4 => "moe_gemv_w2_u8_q4_r8",
                    5 => "moe_gemv_w2_u8_q5_r8",
                    6 => "moe_gemv_w2_u8_q6_r8",
                    8 => "moe_gemv_w2_u8_q8_r8",
                    _ => return Err(GpuError::Encode("invalid w2 bits".into())),
                }
            } else {
                match bits {
                    4 if both_q4_fast => MOE_GEMV_W2_U8_Q4_HW2_BF16_R16_KERNEL,
                    4 => "moe_gemv_w2_u8_q4",
                    5 => "moe_gemv_w2_u8_q5",
                    6 => "moe_gemv_w2_u8_q6",
                    8 => "moe_gemv_w2_u8_q8",
                    _ => return Err(GpuError::Encode("invalid w2 bits".into())),
                }
            };
            encoder.bind(0, &ws.inter_buf);
            encoder.bind(1, packed);
            encoder.bind(2, scales);
            encoder.bind(3, biases);
            encoder.bind(4, &ws.active_experts);
            encoder.bind(5, &ws.expert_offsets);
            encoder.bind(6, &ws.grouped_weights);
            encoder.bind(7, &ws.expert_y);
            encoder.set_bytes(8, exec_params.as_bytes());
            if let Some(shared) = shared_q4 {
                encoder.bind(9, shared.down_packed);
                encoder.bind(10, shared.down_scales);
                encoder.bind(11, shared.down_biases);
                encoder.dispatch_threadgroups(
                    MOE_GEMV_W2_Q4_QW_P4_SHARED_BF16_R1_KERNEL,
                    w2_gx,
                    top_k + 1,
                    128,
                )?;
            } else {
                encoder.dispatch_threadgroups_indirect(kname, &ws.indirect_args, 12, 128)?;
            }
        }
        MoeExpertWeights::Bf16 { weight } => {
            let kname = if w2_aligned {
                "moe_gemv_w2_bf16"
            } else {
                "moe_gemv_w2_u8_bf16"
            };
            encoder.bind(0, &ws.inter_buf);
            encoder.bind(1, weight);
            encoder.bind(2, &ws.active_experts);
            encoder.bind(3, &ws.expert_offsets);
            encoder.bind(4, &ws.grouped_weights);
            encoder.bind(5, &ws.expert_y);
            encoder.set_bytes(6, exec_params.as_bytes());
            encoder.dispatch_threadgroups_indirect(kname, &ws.indirect_args, 12, 128)?;
        }
        MoeExpertWeights::F32 { weight } => {
            let kname = if w2_aligned {
                "moe_gemv_w2_f32"
            } else {
                "moe_gemv_w2_u8_f32"
            };
            encoder.bind(0, &ws.inter_buf);
            encoder.bind(1, weight);
            encoder.bind(2, &ws.active_experts);
            encoder.bind(3, &ws.expert_offsets);
            encoder.bind(4, &ws.grouped_weights);
            encoder.bind(5, &ws.expert_y);
            encoder.set_bytes(6, exec_params.as_bytes());
            encoder.dispatch_threadgroups_indirect(kname, &ws.indirect_args, 12, 128)?;
        }
        MoeExpertWeights::Mxfp4 { .. } => {
            return Err(GpuError::Encode(
                "MXFP4 MoE w2 GEMV requires encode_moe_mxfp4_single_indirect_gemv".into(),
            ));
        }
    }

    if let Some(ep) = epilogue {
        encode_moe_combine_epilogue(
            encoder,
            ws,
            num_tokens,
            hidden_size,
            if piggyback_shared { top_k + 1 } else { top_k },
            use_bf16_combine,
            ep,
        )
    } else {
        Ok(())
    }
}

/// Encode universal 3-Bucket (`{64, 32, 16}`) `simdgroup_half8x8` Grouped MoE GEMM with `epilogue`.
#[allow(clippy::too_many_arguments)]
pub fn encode_moe_bucketed_gemm_with_epilogue(
    encoder: &Encoder<'_>,
    x: &Buffer,
    w13: MoeExpertWeights<'_>,
    w2: MoeExpertWeights<'_>,
    ws: &MoeGroupedWorkspace,
    num_tokens: usize,
    num_experts: usize,
    top_k: usize,
    hidden_size: usize,
    intermediate_size: usize,
    activation: MoeActivationKind,
    epilogue: MoeCombineEpilogue<'_>,
) -> Result<(), GpuError> {
    encode_moe_bucketed_gemm_w13_with_epilogue(
        encoder,
        x,
        MoeW13Weights::Interleaved(w13),
        w2,
        ws,
        num_tokens,
        num_experts,
        top_k,
        hidden_size,
        intermediate_size,
        activation,
        epilogue,
    )
}

/// Like [`encode_moe_bucketed_gemm_with_epilogue`], accepting either interleaved
/// or zero-copy split gate/up `w13` weights and arbitrary-alignment `w2` weights.
#[allow(clippy::too_many_arguments)]
pub fn encode_moe_bucketed_gemm_w13_with_epilogue(
    encoder: &Encoder<'_>,
    x: &Buffer,
    w13: MoeW13Weights<'_>,
    w2: MoeExpertWeights<'_>,
    ws: &MoeGroupedWorkspace,
    num_tokens: usize,
    num_experts: usize,
    top_k: usize,
    hidden_size: usize,
    intermediate_size: usize,
    activation: MoeActivationKind,
    epilogue: MoeCombineEpilogue<'_>,
) -> Result<(), GpuError> {
    if num_tokens == 0 || num_tokens > ws.max_tokens() {
        return Err(GpuError::Encode(format!(
            "encode_moe_bucketed_gemm_with_epilogue requires 1..={} tokens, got {num_tokens}",
            ws.max_tokens()
        )));
    }
    validate_moe_expert_count(num_experts, "encode_moe_bucketed_gemm_with_epilogue")?;
    check_buf_bytes(
        x,
        checked_f32_bytes(num_tokens, hidden_size, "MoE GEMM x")?,
        "MoE GEMM x",
    )?;
    validate_moe_epilogue(epilogue, num_tokens, hidden_size)?;
    validate_moe_w13_weights(
        w13,
        num_experts,
        intermediate_size,
        hidden_size,
        true,
        "MoE w13",
    )?;
    validate_moe_weights_common(
        w2,
        num_experts,
        hidden_size,
        intermediate_size,
        true,
        "MoE w2",
    )?;

    let (act_kind, gate_sc, up_sc) = activation_raw(activation)?;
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
        max_tile_tokens: 0,
    };

    encoder.bind(0, &ws.topk_ids);
    encoder.bind(1, &ws.expert_counts);
    encoder.set_bytes(2, plan_params.as_bytes());
    encoder.dispatch_threadgroups(MOE_HIST_EXPERTS_KERNEL, num_experts, 1, 128)?;

    encoder.bind(0, &ws.expert_counts);
    encoder.bind(1, &ws.expert_offsets);
    encoder.bind(2, &ws.tiles_64);
    encoder.bind(3, &ws.tiles_32);
    encoder.bind(4, &ws.tiles_16);
    encoder.bind(5, &ws.indirect_args);
    encoder.set_bytes(6, plan_params.as_bytes());
    let (scan_kernel, scan_threads) = moe_scan_3b_kernel(num_experts);
    encoder.dispatch_threadgroups(scan_kernel, 1, 1, scan_threads)?;

    encoder.bind(0, &ws.topk_ids);
    encoder.bind(1, &ws.topk_weights);
    encoder.bind(2, &ws.expert_offsets);
    encoder.bind(3, &ws.grouped_tokens);
    encoder.bind(4, &ws.grouped_weights);
    encoder.bind(5, &ws.assign_to_grouped);
    encoder.set_bytes(6, plan_params.as_bytes());
    encoder.dispatch_threadgroups(MOE_PLACE_TOKENS_KERNEL, num_experts, 1, 32)?;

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

    let w2_aligned = w2_is_aligned(w2);
    let is_f32_dense = w13.is_f32() || matches!(w2, MoeExpertWeights::F32 { .. });
    if is_f32_dense {
        let MoeExpertWeights::F32 { weight: w2_b } = w2 else {
            return Err(GpuError::Encode(
                "F32 MoE expert mode requires both w13 and w2 in F32".into(),
            ));
        };
        let total_assign = num_tokens * top_k;
        match w13 {
            MoeW13Weights::Interleaved(MoeExpertWeights::F32 { weight: w13_b }) => {
                encoder.bind(0, x);
                encoder.bind(1, w13_b);
                encoder.bind(2, &ws.expert_offsets);
                encoder.bind(3, &ws.grouped_tokens);
                encoder.bind(4, &ws.inter_buf);
                encoder.set_bytes(5, plan_params.as_bytes());
                encoder.set_bytes(6, exec_params.as_bytes());
                encoder.dispatch(
                    "moe_grouped_f32_w13_situ",
                    intermediate_size,
                    total_assign,
                    1,
                )?;
            }
            MoeW13Weights::SplitF32 { gate, up } => {
                encoder.bind(0, x);
                encoder.bind(1, gate);
                encoder.bind(2, up);
                encoder.bind(3, &ws.expert_offsets);
                encoder.bind(4, &ws.grouped_tokens);
                encoder.bind(5, &ws.inter_buf);
                encoder.set_bytes(6, plan_params.as_bytes());
                encoder.set_bytes(7, exec_params.as_bytes());
                encoder.dispatch(
                    "moe_grouped_f32_split_gate_up_situ",
                    intermediate_size,
                    total_assign,
                    1,
                )?;
            }
            _ => {
                return Err(GpuError::Encode(
                    "F32 MoE expert mode requires both w13 and w2 in F32".into(),
                ));
            }
        }

        encoder.bind(0, &ws.inter_buf);
        encoder.bind(1, w2_b);
        encoder.bind(2, &ws.expert_offsets);
        encoder.bind(3, &ws.grouped_weights);
        encoder.bind(4, &ws.expert_y);
        encoder.set_bytes(5, plan_params.as_bytes());
        encoder.set_bytes(6, exec_params.as_bytes());
        let w2_f32_kernel = if w2_aligned {
            "moe_grouped_f32_w2"
        } else {
            "moe_grouped_f32_w2_u8"
        };
        encoder.dispatch(w2_f32_kernel, hidden_size, total_assign, 1)?;
    } else {
        let x_elems = num_tokens * hidden_size;
        encoder.bind(0, x);
        encoder.bind(1, &ws.x_half);
        encoder.set_u32(2, x_elems as u32);
        encoder.dispatch_1d("moe_f32_to_f16_sat", x_elems.div_ceil(4))?;

        let tile_bufs = [&ws.tiles_64, &ws.tiles_32, &ws.tiles_16];
        match w13 {
            MoeW13Weights::Interleaved(MoeExpertWeights::Affine {
                bits,
                packed,
                scales,
                biases,
            }) => {
                let kernels: [&'static str; 3] = match bits {
                    4 => [
                        "moe_gemm_w13_situ_q4_m64",
                        "moe_gemm_w13_situ_q4_m32",
                        "moe_gemm_w13_situ_q4_m16",
                    ],
                    5 => [
                        "moe_gemm_w13_situ_q5_m64",
                        "moe_gemm_w13_situ_q5_m32",
                        "moe_gemm_w13_situ_q5_m16",
                    ],
                    6 => [
                        "moe_gemm_w13_situ_q6_m64",
                        "moe_gemm_w13_situ_q6_m32",
                        "moe_gemm_w13_situ_q6_m16",
                    ],
                    8 => [
                        "moe_gemm_w13_situ_q8_m64",
                        "moe_gemm_w13_situ_q8_m32",
                        "moe_gemm_w13_situ_q8_m16",
                    ],
                    _ => return Err(GpuError::Encode("invalid w13 bits".into())),
                };
                for (b_idx, &kname) in kernels.iter().enumerate() {
                    encoder.bind(0, &ws.x_half);
                    encoder.bind(1, packed);
                    encoder.bind(2, scales);
                    encoder.bind(3, biases);
                    encoder.bind(4, tile_bufs[b_idx]);
                    encoder.bind(5, &ws.grouped_tokens);
                    encoder.bind(6, &ws.inter_buf);
                    encoder.set_bytes(7, exec_params.as_bytes());
                    encoder.dispatch_threadgroups_indirect(
                        kname,
                        &ws.indirect_args,
                        b_idx * 12,
                        128,
                    )?;
                }
            }
            MoeW13Weights::Interleaved(MoeExpertWeights::Bf16 { weight }) => {
                let kernels = [
                    "moe_gemm_w13_situ_bf16_m64",
                    "moe_gemm_w13_situ_bf16_m32",
                    "moe_gemm_w13_situ_bf16_m16",
                ];
                for (b_idx, &kname) in kernels.iter().enumerate() {
                    encoder.bind(0, &ws.x_half);
                    encoder.bind(1, weight);
                    encoder.bind(2, tile_bufs[b_idx]);
                    encoder.bind(3, &ws.grouped_tokens);
                    encoder.bind(4, &ws.inter_buf);
                    encoder.set_bytes(5, exec_params.as_bytes());
                    encoder.dispatch_threadgroups_indirect(
                        kname,
                        &ws.indirect_args,
                        b_idx * 12,
                        128,
                    )?;
                }
            }
            MoeW13Weights::SplitAffine {
                bits,
                gate_packed,
                gate_scales,
                gate_biases,
                up_packed,
                up_scales,
                up_biases,
            } => {
                let kernels: [&'static str; 3] = match bits {
                    4 => [
                        "moe_gemm_split_gate_up_situ_q4_m64",
                        "moe_gemm_split_gate_up_situ_q4_m32",
                        "moe_gemm_split_gate_up_situ_q4_m16",
                    ],
                    5 => [
                        "moe_gemm_split_gate_up_situ_q5_m64",
                        "moe_gemm_split_gate_up_situ_q5_m32",
                        "moe_gemm_split_gate_up_situ_q5_m16",
                    ],
                    6 => [
                        "moe_gemm_split_gate_up_situ_q6_m64",
                        "moe_gemm_split_gate_up_situ_q6_m32",
                        "moe_gemm_split_gate_up_situ_q6_m16",
                    ],
                    8 => [
                        "moe_gemm_split_gate_up_situ_q8_m64",
                        "moe_gemm_split_gate_up_situ_q8_m32",
                        "moe_gemm_split_gate_up_situ_q8_m16",
                    ],
                    _ => return Err(GpuError::Encode("invalid w13 bits".into())),
                };
                for (b_idx, &kname) in kernels.iter().enumerate() {
                    encoder.bind(0, &ws.x_half);
                    encoder.bind(1, gate_packed);
                    encoder.bind(2, gate_scales);
                    encoder.bind(3, gate_biases);
                    encoder.bind(4, up_packed);
                    encoder.bind(5, up_scales);
                    encoder.bind(6, up_biases);
                    encoder.bind(7, tile_bufs[b_idx]);
                    encoder.bind(8, &ws.grouped_tokens);
                    encoder.bind(9, &ws.inter_buf);
                    encoder.set_bytes(10, exec_params.as_bytes());
                    encoder.dispatch_threadgroups_indirect(
                        kname,
                        &ws.indirect_args,
                        b_idx * 12,
                        128,
                    )?;
                }
            }
            MoeW13Weights::SplitBf16 { gate, up } => {
                let kernels = [
                    "moe_gemm_split_gate_up_situ_bf16_m64",
                    "moe_gemm_split_gate_up_situ_bf16_m32",
                    "moe_gemm_split_gate_up_situ_bf16_m16",
                ];
                for (b_idx, &kname) in kernels.iter().enumerate() {
                    encoder.bind(0, &ws.x_half);
                    encoder.bind(1, gate);
                    encoder.bind(2, up);
                    encoder.bind(3, tile_bufs[b_idx]);
                    encoder.bind(4, &ws.grouped_tokens);
                    encoder.bind(5, &ws.inter_buf);
                    encoder.set_bytes(6, exec_params.as_bytes());
                    encoder.dispatch_threadgroups_indirect(
                        kname,
                        &ws.indirect_args,
                        b_idx * 12,
                        128,
                    )?;
                }
            }
            MoeW13Weights::Interleaved(MoeExpertWeights::F32 { .. })
            | MoeW13Weights::SplitF32 { .. } => unreachable!(),
            MoeW13Weights::Single(_)
            | MoeW13Weights::Interleaved(MoeExpertWeights::Mxfp4 { .. }) => {
                return Err(GpuError::Encode(
                    "Single/MXFP4 MoE GEMM requires encode_moe_mxfp4_single_bucketed_mma".into(),
                ));
            }
        }

        match w2 {
            MoeExpertWeights::Affine {
                bits,
                packed,
                scales,
                biases,
            } => {
                let kernels: [&'static str; 3] = if w2_aligned {
                    match bits {
                        4 => [
                            "moe_gemm_w2_q4_m64",
                            "moe_gemm_w2_q4_m32",
                            "moe_gemm_w2_q4_m16",
                        ],
                        5 => [
                            "moe_gemm_w2_q5_m64",
                            "moe_gemm_w2_q5_m32",
                            "moe_gemm_w2_q5_m16",
                        ],
                        6 => [
                            "moe_gemm_w2_q6_m64",
                            "moe_gemm_w2_q6_m32",
                            "moe_gemm_w2_q6_m16",
                        ],
                        8 => [
                            "moe_gemm_w2_q8_m64",
                            "moe_gemm_w2_q8_m32",
                            "moe_gemm_w2_q8_m16",
                        ],
                        _ => return Err(GpuError::Encode("invalid w2 bits".into())),
                    }
                } else {
                    match bits {
                        4 => [
                            "moe_gemm_w2_u8_q4_m64",
                            "moe_gemm_w2_u8_q4_m32",
                            "moe_gemm_w2_u8_q4_m16",
                        ],
                        5 => [
                            "moe_gemm_w2_u8_q5_m64",
                            "moe_gemm_w2_u8_q5_m32",
                            "moe_gemm_w2_u8_q5_m16",
                        ],
                        6 => [
                            "moe_gemm_w2_u8_q6_m64",
                            "moe_gemm_w2_u8_q6_m32",
                            "moe_gemm_w2_u8_q6_m16",
                        ],
                        8 => [
                            "moe_gemm_w2_u8_q8_m64",
                            "moe_gemm_w2_u8_q8_m32",
                            "moe_gemm_w2_u8_q8_m16",
                        ],
                        _ => return Err(GpuError::Encode("invalid w2 bits".into())),
                    }
                };
                for (b_idx, &kname) in kernels.iter().enumerate() {
                    encoder.bind(0, &ws.inter_buf);
                    encoder.bind(1, packed);
                    encoder.bind(2, scales);
                    encoder.bind(3, biases);
                    encoder.bind(4, tile_bufs[b_idx]);
                    encoder.bind(5, &ws.grouped_weights);
                    encoder.bind(6, &ws.expert_y);
                    encoder.set_bytes(7, exec_params.as_bytes());
                    encoder.dispatch_threadgroups_indirect(
                        kname,
                        &ws.indirect_args,
                        36 + b_idx * 12,
                        128,
                    )?;
                }
            }
            MoeExpertWeights::Bf16 { weight } => {
                let kernels = if w2_aligned {
                    [
                        "moe_gemm_w2_bf16_m64",
                        "moe_gemm_w2_bf16_m32",
                        "moe_gemm_w2_bf16_m16",
                    ]
                } else {
                    [
                        "moe_gemm_w2_u8_bf16_m64",
                        "moe_gemm_w2_u8_bf16_m32",
                        "moe_gemm_w2_u8_bf16_m16",
                    ]
                };
                for (b_idx, &kname) in kernels.iter().enumerate() {
                    encoder.bind(0, &ws.inter_buf);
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
            MoeExpertWeights::F32 { .. } => unreachable!(),
            MoeExpertWeights::Mxfp4 { .. } => {
                return Err(GpuError::Encode(
                    "MXFP4 MoE w2 GEMM requires encode_moe_mxfp4_single_bucketed_mma".into(),
                ));
            }
        }
    }

    encode_moe_combine_epilogue(encoder, ws, num_tokens, hidden_size, top_k, false, epilogue)
}

/// Encode Apple10 Metal 4 FP16-activation 4-Bucket (`{128, 64, 32, 16}`) Grouped MoE GEMM with `epilogue`.
#[allow(clippy::too_many_arguments)]
pub fn encode_moe_bucketed_gemm_tensor_with_epilogue(
    encoder: &Encoder<'_>,
    x: &Buffer,
    w13: MoeExpertWeights<'_>,
    w2: MoeExpertWeights<'_>,
    ws: &MoeGroupedWorkspace,
    scratch: &MoeTensorPrefillScratch,
    num_tokens: usize,
    num_experts: usize,
    top_k: usize,
    hidden_size: usize,
    intermediate_size: usize,
    activation: MoeActivationKind,
    epilogue: MoeCombineEpilogue<'_>,
) -> Result<(), GpuError> {
    encode_moe_bucketed_gemm_tensor_with_x_half_act_epilogue(
        encoder,
        x,
        None,
        w13,
        w2,
        ws,
        scratch,
        num_tokens,
        num_experts,
        top_k,
        hidden_size,
        intermediate_size,
        activation,
        epilogue,
    )
}

/// Closure invoked on the same concurrent compute encoder alongside a MoE stage.
pub type ConcurrentEncodeHook<'e> = dyn FnMut(&Encoder<'_>) -> Result<(), GpuError> + 'e;

fn validate_x_pre_half_act<'a>(
    act: Option<&'a super::activation::RawF16Act>,
    num_tokens: usize,
    hidden_size: usize,
    label: &str,
) -> Result<Option<&'a Buffer>, GpuError> {
    let Some(act) = act else {
        return Ok(None);
    };
    if act.rows() != num_tokens || act.cols() != hidden_size {
        return Err(GpuError::Encode(format!(
            "{label} x_pre_half_act shape ({}, {}) != expected ({num_tokens}, {hidden_size})",
            act.rows(),
            act.cols()
        )));
    }
    Ok(Some(act.buf()))
}

/// Like [`encode_moe_bucketed_gemm_tensor_with_epilogue`], accepting an optional pre-converted
/// [`super::activation::RawF16Act`] (`[num_tokens, hidden_size]`) to halve gather read bandwidth.
#[allow(clippy::too_many_arguments)]
pub fn encode_moe_bucketed_gemm_tensor_with_x_half_act_epilogue(
    encoder: &Encoder<'_>,
    x: &Buffer,
    x_pre_half_act: Option<super::activation::RawF16Act>,
    w13: MoeExpertWeights<'_>,
    w2: MoeExpertWeights<'_>,
    ws: &MoeGroupedWorkspace,
    scratch: &MoeTensorPrefillScratch,
    num_tokens: usize,
    num_experts: usize,
    top_k: usize,
    hidden_size: usize,
    intermediate_size: usize,
    activation: MoeActivationKind,
    epilogue: MoeCombineEpilogue<'_>,
) -> Result<(), GpuError> {
    encode_moe_bucketed_gemm_tensor_w13_with_x_half_act_epilogue(
        encoder,
        x,
        x_pre_half_act,
        MoeW13Weights::Interleaved(w13),
        w2,
        ws,
        scratch,
        num_tokens,
        num_experts,
        top_k,
        hidden_size,
        intermediate_size,
        activation,
        epilogue,
    )
}

/// Like [`encode_moe_bucketed_gemm_tensor_with_x_half_act_epilogue`], accepting either interleaved
/// or zero-copy split gate/up `w13` weights and arbitrary-alignment `w2` weights.
#[allow(clippy::too_many_arguments)]
pub fn encode_moe_bucketed_gemm_tensor_w13_with_x_half_act_epilogue(
    encoder: &Encoder<'_>,
    x: &Buffer,
    x_pre_half_act: Option<super::activation::RawF16Act>,
    w13: MoeW13Weights<'_>,
    w2: MoeExpertWeights<'_>,
    ws: &MoeGroupedWorkspace,
    scratch: &MoeTensorPrefillScratch,
    num_tokens: usize,
    num_experts: usize,
    top_k: usize,
    hidden_size: usize,
    intermediate_size: usize,
    activation: MoeActivationKind,
    epilogue: MoeCombineEpilogue<'_>,
) -> Result<(), GpuError> {
    let x_pre_half = validate_x_pre_half_act(
        x_pre_half_act.as_ref(),
        num_tokens,
        hidden_size,
        "MoE tensor GEMM",
    )?;
    encode_moe_bucketed_gemm_tensor_inner(
        encoder,
        x,
        x_pre_half,
        w13,
        w2,
        ws,
        scratch,
        num_tokens,
        num_experts,
        top_k,
        hidden_size,
        intermediate_size,
        activation,
        epilogue,
        None,
    )
}

/// Like [`encode_moe_bucketed_gemm_tensor_w13_with_x_half_act_epilogue`], applying explicit
/// [`MoeTensorDispatchOptions`] so 100%-hit streamed pools (`slot_count <= logical_num_experts`)
/// select the exact same `m128` / `only_m16` tile schedule as `FullResident`.
#[allow(clippy::too_many_arguments)]
pub fn encode_moe_bucketed_gemm_tensor_w13_with_options(
    encoder: &Encoder<'_>,
    x: &Buffer,
    x_pre_half_act: Option<super::activation::RawF16Act>,
    w13: MoeW13Weights<'_>,
    w2: MoeExpertWeights<'_>,
    ws: &MoeGroupedWorkspace,
    scratch: &MoeTensorPrefillScratch,
    num_tokens: usize,
    slot_count: usize,
    top_k: usize,
    hidden_size: usize,
    intermediate_size: usize,
    activation: MoeActivationKind,
    epilogue: MoeCombineEpilogue<'_>,
    options: MoeTensorDispatchOptions<'_>,
) -> Result<(), GpuError> {
    let x_pre_half = validate_x_pre_half_act(
        x_pre_half_act.as_ref(),
        num_tokens,
        hidden_size,
        "MoE tensor GEMM",
    )?;
    let m128_cut_override = options.logical_num_experts.map(|logical_experts| {
        default_moe_q4_fp16_m128_cut(num_tokens, logical_experts, top_k, intermediate_size)
    });
    encode_moe_bucketed_gemm_tensor_inner_with_router(
        encoder,
        None,
        x,
        x_pre_half,
        w13,
        w2,
        ws,
        scratch,
        num_tokens,
        slot_count,
        top_k,
        hidden_size,
        intermediate_size,
        activation,
        epilogue,
        m128_cut_override,
        options.allow_only_m16_up_to_63,
        None,
        None,
        options.chained_counters,
        None,
    )
}

/// Interleaved-`w13` convenience wrapper over [`encode_moe_bucketed_gemm_tensor_w13_with_options`].
#[allow(clippy::too_many_arguments)]
pub fn encode_moe_bucketed_gemm_tensor_with_options(
    encoder: &Encoder<'_>,
    x: &Buffer,
    x_pre_half_act: Option<super::activation::RawF16Act>,
    w13: MoeExpertWeights<'_>,
    w2: MoeExpertWeights<'_>,
    ws: &MoeGroupedWorkspace,
    scratch: &MoeTensorPrefillScratch,
    num_tokens: usize,
    slot_count: usize,
    top_k: usize,
    hidden_size: usize,
    intermediate_size: usize,
    activation: MoeActivationKind,
    epilogue: MoeCombineEpilogue<'_>,
    options: MoeTensorDispatchOptions<'_>,
) -> Result<(), GpuError> {
    encode_moe_bucketed_gemm_tensor_w13_with_options(
        encoder,
        x,
        x_pre_half_act,
        MoeW13Weights::Interleaved(w13),
        w2,
        ws,
        scratch,
        num_tokens,
        slot_count,
        top_k,
        hidden_size,
        intermediate_size,
        activation,
        epilogue,
        options,
    )
}

/// Fuse `moe_route_topk_f32` + `moe_plan_tensor_4b_small` (`num_tokens * top_k <= 512`) into one
/// single-TG launch when available, followed by 4-bucket Metal 4 TensorOps Grouped MoE GEMM + `epilogue`.
#[allow(clippy::too_many_arguments)]
pub fn encode_moe_route_and_bucketed_gemm_tensor_with_x_half_act_epilogue(
    encoder: &Encoder<'_>,
    logits: &Buffer,
    bias: Option<&Buffer>,
    scoring: super::loop_ops::MoeScoringKind,
    route_scale: f32,
    norm_topk_prob: bool,
    x: &Buffer,
    x_pre_half_act: Option<super::activation::RawF16Act>,
    w13: MoeExpertWeights<'_>,
    w2: MoeExpertWeights<'_>,
    ws: &MoeGroupedWorkspace,
    scratch: &MoeTensorPrefillScratch,
    num_tokens: usize,
    num_experts: usize,
    top_k: usize,
    hidden_size: usize,
    intermediate_size: usize,
    activation: MoeActivationKind,
    epilogue: MoeCombineEpilogue<'_>,
) -> Result<(), GpuError> {
    encode_moe_route_and_bucketed_gemm_tensor_w13_with_x_half_act_epilogue(
        encoder,
        logits,
        bias,
        scoring,
        route_scale,
        norm_topk_prob,
        x,
        x_pre_half_act,
        MoeW13Weights::Interleaved(w13),
        w2,
        ws,
        scratch,
        num_tokens,
        num_experts,
        top_k,
        hidden_size,
        intermediate_size,
        activation,
        epilogue,
    )
}

/// Like [`encode_moe_route_and_bucketed_gemm_tensor_with_x_half_act_epilogue`], accepting either
/// interleaved or zero-copy split gate/up `w13` weights and arbitrary-alignment `w2` weights.
#[allow(clippy::too_many_arguments)]
pub fn encode_moe_route_and_bucketed_gemm_tensor_w13_with_x_half_act_epilogue(
    encoder: &Encoder<'_>,
    logits: &Buffer,
    bias: Option<&Buffer>,
    scoring: super::loop_ops::MoeScoringKind,
    route_scale: f32,
    norm_topk_prob: bool,
    x: &Buffer,
    x_pre_half_act: Option<super::activation::RawF16Act>,
    w13: MoeW13Weights<'_>,
    w2: MoeExpertWeights<'_>,
    ws: &MoeGroupedWorkspace,
    scratch: &MoeTensorPrefillScratch,
    num_tokens: usize,
    num_experts: usize,
    top_k: usize,
    hidden_size: usize,
    intermediate_size: usize,
    activation: MoeActivationKind,
    epilogue: MoeCombineEpilogue<'_>,
) -> Result<(), GpuError> {
    let x_pre_half = validate_x_pre_half_act(
        x_pre_half_act.as_ref(),
        num_tokens,
        hidden_size,
        "MoE route + tensor GEMM",
    )?;
    encode_moe_bucketed_gemm_tensor_inner_with_router(
        encoder,
        Some(FusedMoeRouterLaunch::from_scoring(
            logits,
            bias,
            scoring,
            route_scale,
            norm_topk_prob,
        )),
        x,
        x_pre_half,
        w13,
        w2,
        ws,
        scratch,
        num_tokens,
        num_experts,
        top_k,
        hidden_size,
        intermediate_size,
        activation,
        epilogue,
        None,
        false,
        None,
        None,
        None,
        None,
    )
}

/// Additive `only_m16` (`SK4_M16` + indexed `x_pre_half`, zero gather) TensorOps
/// grouped MoE GEMM for ultra-sparse (`num_experts >= 128`) multi-lane verify
/// up to `num_tokens <= 63` (`cnt[e] < 64` strict invariant).
#[allow(clippy::too_many_arguments)]
pub fn encode_moe_route_and_only_m16_gemm_tensor_w13_with_x_half_act_epilogue(
    encoder: &Encoder<'_>,
    logits: &Buffer,
    bias: Option<&Buffer>,
    scoring: super::loop_ops::MoeScoringKind,
    route_scale: f32,
    norm_topk_prob: bool,
    x: &Buffer,
    x_pre_half_act: Option<super::activation::RawF16Act>,
    w13: MoeW13Weights<'_>,
    w2: MoeExpertWeights<'_>,
    ws: &MoeGroupedWorkspace,
    scratch: &MoeTensorPrefillScratch,
    num_tokens: usize,
    num_experts: usize,
    top_k: usize,
    hidden_size: usize,
    intermediate_size: usize,
    activation: MoeActivationKind,
    epilogue: MoeCombineEpilogue<'_>,
) -> Result<(), GpuError> {
    let x_pre_half = validate_x_pre_half_act(
        x_pre_half_act.as_ref(),
        num_tokens,
        hidden_size,
        "MoE route + only_m16 tensor GEMM",
    )?;
    encode_moe_bucketed_gemm_tensor_inner_with_router(
        encoder,
        Some(FusedMoeRouterLaunch::from_scoring(
            logits,
            bias,
            scoring,
            route_scale,
            norm_topk_prob,
        )),
        x,
        x_pre_half,
        w13,
        w2,
        ws,
        scratch,
        num_tokens,
        num_experts,
        top_k,
        hidden_size,
        intermediate_size,
        activation,
        epilogue,
        None,
        true,
        None,
        None,
        None,
        None,
    )
}

/// Like [`encode_moe_route_and_only_m16_gemm_tensor_w13_with_x_half_act_epilogue`],
/// enabling the single-dispatch chained `w13 -> w2` `_r8` kernel when eligible
/// (`num_tokens in 2..=8`, aligned Split-Affine `Q4G64` `w13`, aligned `Q4G64` `w2`,
/// `hidden_size % 64 == 0`, `hidden_size <= 4096`, `intermediate_size % 64 == 0`).
/// `polls_override` optionally sets the W2 spin-poll limit (e.g. `Some(0)` to exercise the
/// deadlock-free `GivenUp` fallback path in verification tests).
#[allow(clippy::too_many_arguments)]
pub fn encode_moe_route_and_only_m16_gemm_tensor_w13_with_x_half_act_chained_epilogue(
    encoder: &Encoder<'_>,
    logits: &Buffer,
    bias: Option<&Buffer>,
    scoring: super::loop_ops::MoeScoringKind,
    route_scale: f32,
    norm_topk_prob: bool,
    x: &Buffer,
    x_pre_half_act: Option<super::activation::RawF16Act>,
    w13: MoeW13Weights<'_>,
    w2: MoeExpertWeights<'_>,
    ws: &MoeGroupedWorkspace,
    scratch: &MoeTensorPrefillScratch,
    chained_counters: Option<&Buffer>,
    polls_override: Option<u32>,
    num_tokens: usize,
    num_experts: usize,
    top_k: usize,
    hidden_size: usize,
    intermediate_size: usize,
    activation: MoeActivationKind,
    epilogue: MoeCombineEpilogue<'_>,
) -> Result<(), GpuError> {
    let x_pre_half = validate_x_pre_half_act(
        x_pre_half_act.as_ref(),
        num_tokens,
        hidden_size,
        "MoE route + only_m16 chained tensor GEMM",
    )?;
    encode_moe_bucketed_gemm_tensor_inner_with_router(
        encoder,
        Some(FusedMoeRouterLaunch::from_scoring(
            logits,
            bias,
            scoring,
            route_scale,
            norm_topk_prob,
        )),
        x,
        x_pre_half,
        w13,
        w2,
        ws,
        scratch,
        num_tokens,
        num_experts,
        top_k,
        hidden_size,
        intermediate_size,
        activation,
        epilogue,
        None,
        true,
        None,
        None,
        chained_counters,
        polls_override,
    )
}

/// Like [`encode_moe_route_and_only_m16_gemm_tensor_w13_with_x_half_act_epilogue`],
/// allowing independent dispatches (`alongside_route_plan`, `alongside_w13`) to
/// overlap with routed MoE inside [`Encoder::with_concurrent`] separated by
/// explicit `MTLBarrierScope::Buffers` barriers.
#[allow(clippy::too_many_arguments)]
pub fn encode_moe_route_and_only_m16_gemm_tensor_w13_with_x_half_act_concurrent<'e>(
    encoder: &Encoder<'_>,
    logits: &Buffer,
    bias: Option<&Buffer>,
    scoring: super::loop_ops::MoeScoringKind,
    route_scale: f32,
    norm_topk_prob: bool,
    x: &Buffer,
    x_pre_half_act: Option<super::activation::RawF16Act>,
    w13: MoeW13Weights<'_>,
    w2: MoeExpertWeights<'_>,
    ws: &MoeGroupedWorkspace,
    scratch: &MoeTensorPrefillScratch,
    num_tokens: usize,
    num_experts: usize,
    top_k: usize,
    hidden_size: usize,
    intermediate_size: usize,
    activation: MoeActivationKind,
    epilogue: MoeCombineEpilogue<'_>,
    alongside_route_plan: Option<&mut ConcurrentEncodeHook<'e>>,
    alongside_w13: Option<&mut ConcurrentEncodeHook<'e>>,
) -> Result<(), GpuError> {
    encode_moe_route_and_only_m16_gemm_tensor_w13_with_x_half_act_concurrent_chained(
        encoder,
        logits,
        bias,
        scoring,
        route_scale,
        norm_topk_prob,
        x,
        x_pre_half_act,
        w13,
        w2,
        ws,
        scratch,
        None,
        num_tokens,
        num_experts,
        top_k,
        hidden_size,
        intermediate_size,
        activation,
        epilogue,
        alongside_route_plan,
        alongside_w13,
    )
}

/// Like [`encode_moe_route_and_only_m16_gemm_tensor_w13_with_x_half_act_concurrent`],
/// optionally engaging [`MOE_SPLIT_Q4_CHAINED_TENSOR_SK4_R8_KERNEL`] when `chained_counters`
/// is provided and the shape/alignment/dtype constraints are met.
#[allow(clippy::too_many_arguments)]
pub fn encode_moe_route_and_only_m16_gemm_tensor_w13_with_x_half_act_concurrent_chained<'e>(
    encoder: &Encoder<'_>,
    logits: &Buffer,
    bias: Option<&Buffer>,
    scoring: super::loop_ops::MoeScoringKind,
    route_scale: f32,
    norm_topk_prob: bool,
    x: &Buffer,
    x_pre_half_act: Option<super::activation::RawF16Act>,
    w13: MoeW13Weights<'_>,
    w2: MoeExpertWeights<'_>,
    ws: &MoeGroupedWorkspace,
    scratch: &MoeTensorPrefillScratch,
    chained_counters: Option<&Buffer>,
    num_tokens: usize,
    num_experts: usize,
    top_k: usize,
    hidden_size: usize,
    intermediate_size: usize,
    activation: MoeActivationKind,
    epilogue: MoeCombineEpilogue<'_>,
    alongside_route_plan: Option<&mut ConcurrentEncodeHook<'e>>,
    alongside_w13: Option<&mut ConcurrentEncodeHook<'e>>,
) -> Result<(), GpuError> {
    let x_pre_half = validate_x_pre_half_act(
        x_pre_half_act.as_ref(),
        num_tokens,
        hidden_size,
        "MoE concurrent only_m16 tensor GEMM",
    )?;
    encode_moe_bucketed_gemm_tensor_inner_with_router(
        encoder,
        Some(FusedMoeRouterLaunch::from_scoring(
            logits,
            bias,
            scoring,
            route_scale,
            norm_topk_prob,
        )),
        x,
        x_pre_half,
        w13,
        w2,
        ws,
        scratch,
        num_tokens,
        num_experts,
        top_k,
        hidden_size,
        intermediate_size,
        activation,
        epilogue,
        None,
        true,
        alongside_route_plan,
        alongside_w13,
        chained_counters,
        None,
    )
}

#[allow(clippy::too_many_arguments)]
fn encode_moe_bucketed_gemm_tensor_inner(
    encoder: &Encoder<'_>,
    x: &Buffer,
    x_pre_half: Option<&Buffer>,
    w13: MoeW13Weights<'_>,
    w2: MoeExpertWeights<'_>,
    ws: &MoeGroupedWorkspace,
    scratch: &MoeTensorPrefillScratch,
    num_tokens: usize,
    num_experts: usize,
    top_k: usize,
    hidden_size: usize,
    intermediate_size: usize,
    activation: MoeActivationKind,
    epilogue: MoeCombineEpilogue<'_>,
    m128_cut_override: Option<u32>,
) -> Result<(), GpuError> {
    encode_moe_bucketed_gemm_tensor_inner_with_router(
        encoder,
        None,
        x,
        x_pre_half,
        w13,
        w2,
        ws,
        scratch,
        num_tokens,
        num_experts,
        top_k,
        hidden_size,
        intermediate_size,
        activation,
        epilogue,
        m128_cut_override,
        false,
        None,
        None,
        None,
        None,
    )
}

#[allow(clippy::too_many_arguments)]
fn encode_moe_bucketed_gemm_tensor_inner_with_router<'e>(
    encoder: &Encoder<'_>,
    fused_router: Option<FusedMoeRouterLaunch<'_>>,
    x: &Buffer,
    x_pre_half: Option<&Buffer>,
    w13: MoeW13Weights<'_>,
    w2: MoeExpertWeights<'_>,
    ws: &MoeGroupedWorkspace,
    scratch: &MoeTensorPrefillScratch,
    num_tokens: usize,
    num_experts: usize,
    top_k: usize,
    hidden_size: usize,
    intermediate_size: usize,
    activation: MoeActivationKind,
    epilogue: MoeCombineEpilogue<'_>,
    m128_cut_override: Option<u32>,
    allow_only_m16_up_to_63: bool,
    alongside_route_plan: Option<&mut ConcurrentEncodeHook<'e>>,
    alongside_w13: Option<&mut ConcurrentEncodeHook<'e>>,
    chained_counters: Option<&Buffer>,
    chained_polls_override: Option<u32>,
) -> Result<(), GpuError> {
    if num_tokens == 0 || num_tokens > ws.max_tokens() {
        return Err(GpuError::Encode(format!(
            "encode_moe_bucketed_gemm_tensor_with_epilogue requires 1..={} tokens, got {num_tokens}",
            ws.max_tokens()
        )));
    }
    validate_moe_expert_count(num_experts, "encode_moe_bucketed_gemm_tensor_with_epilogue")?;
    let total_assign = num_tokens
        .checked_mul(top_k)
        .ok_or_else(|| GpuError::Encode("total_assign overflow".into()))?;
    if total_assign > scratch.max_assign()
        || hidden_size != scratch.hidden_size()
        || intermediate_size > scratch.max_inter_cols()
    {
        return Err(GpuError::Encode(
            "MoeTensorPrefillScratch incompatible with MoE tensor GEMM shape".into(),
        ));
    }
    check_buf_bytes(
        x,
        checked_f32_bytes(num_tokens, hidden_size, "MoE tensor GEMM x")?,
        "MoE tensor GEMM x",
    )?;
    validate_moe_epilogue(epilogue, num_tokens, hidden_size)?;
    validate_moe_w13_weights(
        w13,
        num_experts,
        intermediate_size,
        hidden_size,
        false,
        "MoE w13",
    )?;
    validate_moe_weights_common(
        w2,
        num_experts,
        hidden_size,
        intermediate_size,
        false,
        "MoE w2",
    )?;

    let (act_kind, gate_sc, up_sc) = activation_raw(activation)?;
    let both_q4 = w13.is_q4() && matches!(w2, MoeExpertWeights::Affine { bits: 4, .. });
    let w2_aligned = w2_is_aligned(w2);
    let w13_gx = (2 * intermediate_size).div_ceil(64);
    let w2_gx = hidden_size.div_ceil(64);
    let default_m128_cut =
        default_moe_q4_fp16_m128_cut(num_tokens, num_experts, top_k, intermediate_size);
    let m128_cut = if both_q4 {
        m128_cut_override.unwrap_or(default_m128_cut)
    } else {
        u32::MAX
    };
    let max_only_m16_tokens = if allow_only_m16_up_to_63 { 63 } else { 32 };
    let max_m16_tiles_needed = num_experts + total_assign.div_ceil(16) + 1;
    let only_m16 = both_q4
        && num_tokens <= max_only_m16_tokens
        && num_experts <= MAX_MOE_EXPERTS
        && ws.tiles_16.len() >= max_m16_tiles_needed * 16;
    let m64_cut = if only_m16 && num_tokens > 32 {
        64u32
    } else {
        MOE_TENSOR_M64_CUTOFF
    };
    let use_sk4_m16 =
        both_q4
            && match w13 {
                MoeW13Weights::Interleaved(_) => {
                    encoder.device.pipelines.contains_key(
                        super::relpos_attention_split::MOE_W13_Q4_IDX_TENSOR_SK4_M16_KERNEL,
                    ) && encoder.device.pipelines.contains_key(
                        super::relpos_attention_split::MOE_W13_Q4_TENSOR_SK4_M16_KERNEL,
                    )
                }
                MoeW13Weights::SplitAffine { .. } => {
                    encoder
                        .device
                        .pipelines
                        .contains_key(MOE_SPLIT_Q4_IDX_TENSOR_SK4_M16_KERNEL)
                        && encoder
                            .device
                            .pipelines
                            .contains_key(MOE_SPLIT_Q4_TENSOR_SK4_M16_KERNEL)
                }
                _ => false,
            }
            && if w2_aligned {
                encoder.device.pipelines.contains_key(
                    super::relpos_attention_split::MOE_W2_Q4_TENSOR_BF16_SK4_M16_KERNEL,
                ) && encoder
                    .device
                    .pipelines
                    .contains_key(super::relpos_attention_split::MOE_W2_Q4_TENSOR_SK4_M16_KERNEL)
            } else {
                encoder
                    .device
                    .pipelines
                    .contains_key(MOE_W2_U8_Q4_TENSOR_BF16_SK4_M16_KERNEL)
                    && encoder
                        .device
                        .pipelines
                        .contains_key(MOE_W2_U8_Q4_TENSOR_SK4_M16_KERNEL)
            };
    let w13_split_aligned = w13_split_q4_sk4_r8_is_aligned(w13);
    let max_live_tiles = num_experts.min(total_assign);
    let chained_counters_buf = chained_counters.filter(|buf| {
        moe_chained_r8_counters_bytes(max_live_tiles, hidden_size)
            .is_some_and(|needed| buf.len() >= needed)
    });
    let will_have_indexed_x_half = x_pre_half.is_some()
        || (allow_only_m16_up_to_63
            && both_q4
            && num_tokens <= 8
            && encoder.device.pipelines.contains_key("moe_f32_to_f16_sat")
            && ws.x_half.len() >= num_tokens.saturating_mul(hidden_size).saturating_mul(2));
    let use_chained_r8 = both_q4
        && only_m16
        && use_sk4_m16
        && w13_split_aligned
        && w2_aligned
        && (2..=8).contains(&num_tokens)
        && will_have_indexed_x_half
        && hidden_size >= 64
        && hidden_size.is_multiple_of(64)
        && hidden_size / 32 <= MOE_CHAINED_R8_MAX_DOWN_COLS
        && intermediate_size >= 64
        && intermediate_size.is_multiple_of(64)
        && chained_counters_buf.is_some()
        && encoder
            .device
            .pipelines
            .contains_key(MOE_SPLIT_Q4_CHAINED_TENSOR_SK4_R8_KERNEL);
    let plan_w13_gx = if use_chained_r8 {
        (intermediate_size / 16) + (hidden_size / 32)
    } else {
        w13_gx
    };
    let pad0_flags = if use_chained_r8 {
        // `only_m16 = true` (bit 1) + chained 1D indirect grid (bit 3), with bits 0 and 2 clear so
        // `moeg_emit_m16_w13_indirect` emits `((G + D) * live, 1, 1)` into `indirect_args[6..9]`.
        2u32 | 8u32
    } else {
        u32::from(both_q4) | (u32::from(only_m16) << 1) | (u32::from(use_sk4_m16) << 2)
    };

    let plan_params = MoePlan4bParams {
        num_tokens: num_tokens as u32,
        num_experts: num_experts as u32,
        top_k: top_k as u32,
        hidden_size: hidden_size as u32,
        intermediate_size: intermediate_size as u32,
        w13_groups_x: plan_w13_gx as u32,
        w2_groups_x: w2_gx as u32,
        m128_cut,
        m64_cut,
        w13_m128_groups_x: w13_gx as u32,
        w2_m128_groups_x: w2_gx as u32,
        pad0: pad0_flags,
    };

    let mut did_fused_route_plan = false;
    if let Some(router) = fused_router {
        if num_experts == 0
            || num_experts > MAX_MOE_EXPERTS
            || top_k == 0
            || top_k > super::loop_ops::MAX_MOE_TOPK
            || top_k > num_experts
            || !router.config.route_scale.is_finite()
            || router.config.route_scale <= 0.0
        {
            return Err(GpuError::Encode(
                "invalid moe_route_topk_plan_tensor_4b_small_f32 configuration".into(),
            ));
        }
        let packed_pad0 = if let Some(noaux) = router.config.noaux_tc {
            noaux.validate(num_experts)?;
            noaux.pack_into_pad0_upper(pad0_flags)
        } else {
            pad0_flags
        };
        check_buf_bytes(
            router.logits,
            checked_f32_bytes(num_tokens, num_experts, "router logits")?,
            "router logits",
        )?;
        let out_bytes = checked_f32_bytes(num_tokens, top_k, "router topk")?;
        check_buf_bytes(&ws.topk_ids, out_bytes, "topk_ids")?;
        check_buf_bytes(&ws.topk_weights, out_bytes, "topk_weights")?;
        let (bias_buf, has_bias) = match router.bias {
            Some(b) => {
                check_buf_bytes(
                    b,
                    checked_f32_bytes(num_experts, 1, "router bias")?,
                    "router bias",
                )?;
                (b, 1u32)
            }
            None => (router.logits, 0u32),
        };
        let (fused_k, fused_threads) = moe_route_plan_4b_small_kernel(num_experts);
        if total_assign <= 512 && encoder.device.pipelines.contains_key(fused_k) {
            let rp = MoeRoutePlan4bParams {
                num_tokens: num_tokens as u32,
                num_experts: num_experts as u32,
                top_k: top_k as u32,
                scoring: router.config.routing.as_raw(),
                has_bias,
                norm_topk_prob: u32::from(router.config.norm_topk_prob),
                route_scale: router.config.route_scale,
                hidden_size: hidden_size as u32,
                intermediate_size: intermediate_size as u32,
                w13_groups_x: plan_w13_gx as u32,
                w2_groups_x: w2_gx as u32,
                m128_cut,
                m64_cut,
                w13_m128_groups_x: w13_gx as u32,
                w2_m128_groups_x: w2_gx as u32,
                pad0: packed_pad0,
            };

            encoder.bind(0, router.logits);
            encoder.bind(1, bias_buf);
            encoder.bind(2, &ws.topk_ids);
            encoder.bind(3, &ws.topk_weights);
            encoder.bind(4, &ws.expert_offsets);
            encoder.bind(5, &ws.grouped_tokens);
            encoder.bind(6, &ws.grouped_weights);
            encoder.bind(7, &ws.assign_to_grouped);
            encoder.bind(8, &scratch.tiles_128);
            encoder.bind(9, &ws.tiles_64);
            encoder.bind(10, &ws.tiles_32);
            encoder.bind(11, &ws.tiles_16);
            encoder.bind(12, &ws.indirect_args);
            encoder.bind(13, &scratch.indirect_args_128);
            encoder.set_bytes(14, rp.as_bytes());
            encoder.dispatch_threadgroups(fused_k, 1, 1, fused_threads)?;
            did_fused_route_plan = true;
        } else {
            super::loop_ops::encode_moe_route_topk_configured(
                encoder,
                router.logits,
                router.bias,
                &ws.topk_ids,
                &ws.topk_weights,
                num_tokens,
                num_experts,
                top_k,
                router.config,
            )?;
        }
    }

    if !did_fused_route_plan {
        if num_tokens <= 128 && num_experts <= MAX_MOE_EXPERTS {
            encoder.bind(0, &ws.topk_ids);
            encoder.bind(1, &ws.topk_weights);
            encoder.bind(2, &ws.expert_offsets);
            encoder.bind(3, &ws.grouped_tokens);
            encoder.bind(4, &ws.grouped_weights);
            encoder.bind(5, &ws.assign_to_grouped);
            encoder.bind(6, &scratch.tiles_128);
            encoder.bind(7, &ws.tiles_64);
            encoder.bind(8, &ws.tiles_32);
            encoder.bind(9, &ws.tiles_16);
            encoder.bind(10, &ws.indirect_args);
            encoder.bind(11, &scratch.indirect_args_128);
            encoder.set_bytes(12, plan_params.as_bytes());
            let (small_kernel, small_threads) = moe_plan_4b_small_kernel(num_experts);
            encoder.dispatch_threadgroups(small_kernel, 1, 1, small_threads)?;
        } else {
            let base_plan_params = plan_params.as_plan_params();
            encoder.bind(0, &ws.topk_ids);
            encoder.bind(1, &ws.expert_counts);
            encoder.set_bytes(2, base_plan_params.as_bytes());
            encoder.dispatch_threadgroups(MOE_HIST_EXPERTS_KERNEL, num_experts, 1, 128)?;

            encoder.bind(0, &ws.expert_counts);
            encoder.bind(1, &ws.expert_offsets);
            encoder.bind(2, &scratch.tiles_128);
            encoder.bind(3, &ws.tiles_64);
            encoder.bind(4, &ws.tiles_32);
            encoder.bind(5, &ws.tiles_16);
            encoder.bind(6, &ws.indirect_args);
            encoder.bind(7, &scratch.indirect_args_128);
            encoder.set_bytes(8, plan_params.as_bytes());
            let (scan_kernel, scan_threads) = moe_scan_4b_kernel(num_experts);
            encoder.dispatch_threadgroups(scan_kernel, 1, 1, scan_threads)?;

            encoder.bind(0, &ws.topk_ids);
            encoder.bind(1, &ws.topk_weights);
            encoder.bind(2, &ws.expert_offsets);
            encoder.bind(3, &ws.grouped_tokens);
            encoder.bind(4, &ws.grouped_weights);
            encoder.bind(5, &ws.assign_to_grouped);
            encoder.set_bytes(6, base_plan_params.as_bytes());
            encoder.dispatch_threadgroups(MOE_PLACE_TOKENS_KERNEL, num_experts, 1, 32)?;
        }
    }

    if let Some(hook) = alongside_route_plan {
        hook(encoder)?;
    }
    encoder.memory_barrier_buffers();

    // Because each token picks `top_k` distinct experts, `cnt[e] <= num_tokens` is a strict invariant:
    // skip guaranteed-empty bucket dispatches and size zero-padding to the largest active bucket.
    let can_have_m128 = both_q4 && num_tokens > m128_cut as usize;
    let can_have_m64 = num_tokens > m64_cut as usize;
    let can_have_m32 = !only_m16 && m64_cut > 16 && num_tokens > 16;
    let first_bucket = if can_have_m64 {
        0usize
    } else if can_have_m32 {
        1usize
    } else {
        2usize
    };
    let bucket_end = 3usize;
    let pad_rows = if can_have_m128 {
        MOE_TENSOR_PAD_ROWS
    } else if can_have_m64 {
        64
    } else if can_have_m32 {
        32
    } else {
        16
    };
    let dispatch_rows = total_assign + pad_rows;
    check_buf_bytes(
        &scratch.x_grouped_half,
        checked_f16_bytes(
            total_assign + MOE_TENSOR_PAD_ROWS,
            hidden_size,
            "x_grouped_half",
        )?,
        "x_grouped_half",
    )?;
    let (idx_m32_kernel, idx_m16_kernel) = match w13 {
        MoeW13Weights::SplitAffine { bits: 4, .. } => (
            MOE_SPLIT_Q4_IDX_TENSOR_M32_KERNEL,
            MOE_SPLIT_Q4_IDX_TENSOR_M16_KERNEL,
        ),
        _ => (
            MOE_W13_Q4_IDX_TENSOR_M32_KERNEL,
            MOE_W13_Q4_IDX_TENSOR_M16_KERNEL,
        ),
    };
    let mut effective_x_pre_half = x_pre_half;
    let mut converted_x_pre_half = false;
    if (allow_only_m16_up_to_63 || use_chained_r8)
        && effective_x_pre_half.is_none()
        && both_q4
        && !can_have_m64
        && encoder.device.pipelines.contains_key("moe_f32_to_f16_sat")
        && (use_chained_r8
            || (encoder.device.pipelines.contains_key(idx_m32_kernel)
                && encoder.device.pipelines.contains_key(idx_m16_kernel)))
    {
        let need_xh = checked_f16_bytes(num_tokens, hidden_size, "MoE ws.x_half")?;
        if ws.x_half.len() >= need_xh {
            let x_elems = num_tokens * hidden_size;
            encoder.bind(0, x);
            encoder.bind(1, &ws.x_half);
            encoder.set_u32(2, x_elems as u32);
            encoder.dispatch_1d("moe_f32_to_f16_sat", x_elems.div_ceil(4))?;
            effective_x_pre_half = Some(&ws.x_half);
            converted_x_pre_half = true;
        }
    }
    let use_indexed_w13_q4 = both_q4
        && !can_have_m64
        && effective_x_pre_half.is_some()
        && (use_chained_r8
            || (encoder.device.pipelines.contains_key(idx_m32_kernel)
                && encoder.device.pipelines.contains_key(idx_m16_kernel)));
    if use_indexed_w13_q4 {
        let xh = effective_x_pre_half.expect("checked Some above");
        check_buf_bytes(
            xh,
            checked_f16_bytes(num_tokens, hidden_size, "MoE tensor GEMM x_pre_half")?,
            "MoE tensor GEMM x_pre_half",
        )?;
        if converted_x_pre_half {
            encoder.memory_barrier_buffers();
        }
    } else if let Some(xh) = effective_x_pre_half.filter(|_| {
        encoder
            .device
            .pipelines
            .contains_key(super::relpos_prefill::MOE_GATHER_X_HALF_F16_KERNEL)
    }) {
        check_buf_bytes(
            xh,
            checked_f16_bytes(num_tokens, hidden_size, "MoE tensor GEMM x_pre_half")?,
            "MoE tensor GEMM x_pre_half",
        )?;
        encoder.bind(0, xh);
        encoder.bind(1, &ws.grouped_tokens);
        encoder.bind(2, &scratch.x_grouped_half);
        encoder.set_u32x2(3, [total_assign as u32, hidden_size as u32]);
        if hidden_size.is_multiple_of(4) {
            encoder.dispatch_threadgroups(
                super::relpos_prefill::MOE_GATHER_X_HALF_F16_KERNEL,
                dispatch_rows.div_ceil(4),
                1,
                256,
            )?;
        } else {
            encoder.dispatch_threadgroups(
                super::relpos_prefill::MOE_GATHER_X_HALF_F16_KERNEL,
                hidden_size.div_ceil(super::CONVERT_LANES * 4),
                dispatch_rows,
                super::CONVERT_LANES,
            )?;
        }
    } else {
        encoder.bind(0, x);
        encoder.bind(1, &ws.grouped_tokens);
        encoder.bind(2, &scratch.x_grouped_half);
        encoder.set_u32x2(3, [total_assign as u32, hidden_size as u32]);
        encoder.dispatch_threadgroups(
            super::relpos_prefill::MOE_GATHER_X_HALF_KERNEL,
            hidden_size.div_ceil(super::CONVERT_LANES * 4),
            dispatch_rows,
            super::CONVERT_LANES,
        )?;
    }
    let _ = encode_moe_gather_x_half;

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

    if use_chained_r8 {
        let xh = effective_x_pre_half.expect("checked Some above");
        let counters = chained_counters_buf.expect("checked Some above");
        let (gate_packed, gate_scales, gate_biases, up_packed, up_scales, up_biases) = match w13 {
            MoeW13Weights::SplitAffine {
                bits: 4,
                gate_packed,
                gate_scales,
                gate_biases,
                up_packed,
                up_scales,
                up_biases,
            } => (
                gate_packed,
                gate_scales,
                gate_biases,
                up_packed,
                up_scales,
                up_biases,
            ),
            _ => unreachable!("use_chained_r8 verified SplitAffine Q4"),
        };
        let (w2_packed, w2_scales, w2_biases) = match w2 {
            MoeExpertWeights::Affine {
                bits: 4,
                packed,
                scales,
                biases,
            } => (packed, scales, biases),
            _ => unreachable!("use_chained_r8 verified Affine Q4 w2"),
        };
        let chained_params = MoeChainedExecParams {
            num_tokens: exec_params.num_tokens,
            hidden_size: exec_params.hidden_size,
            intermediate_size: exec_params.intermediate_size,
            act_kind: exec_params.act_kind,
            gate_softcap: exec_params.gate_softcap,
            up_softcap: exec_params.up_softcap,
            // `0` -> default 4096 polls; `polls + 1` -> explicit poll cap.
            polls_plus_one: chained_polls_override.map_or(0, |polls| polls.saturating_add(1)),
            pad1: 0,
        };
        encoder.bind(0, xh);
        encoder.bind(1, gate_packed);
        encoder.bind(2, gate_scales);
        encoder.bind(3, gate_biases);
        encoder.bind(4, up_packed);
        encoder.bind(5, up_scales);
        encoder.bind(6, up_biases);
        encoder.bind(7, w2_packed);
        encoder.bind(8, w2_scales);
        encoder.bind(9, w2_biases);
        encoder.bind(10, &ws.tiles_16);
        encoder.bind(11, &ws.grouped_tokens);
        encoder.bind(12, &ws.grouped_weights);
        encoder.bind(13, &scratch.inter_padded_half);
        encoder.bind(14, &ws.expert_y);
        encoder.bind(15, counters);
        encoder.set_bytes(16, chained_params.as_bytes());
        encoder.dispatch_threadgroups_indirect(
            MOE_SPLIT_Q4_CHAINED_TENSOR_SK4_R8_KERNEL,
            &ws.indirect_args,
            2 * 12,
            128,
        )?;
        if let Some(hook) = alongside_w13 {
            hook(encoder)?;
        }
        encoder.memory_barrier_buffers();
        return encode_moe_combine_epilogue(
            encoder,
            ws,
            num_tokens,
            hidden_size,
            top_k,
            both_q4,
            epilogue,
        );
    }

    let tile_bufs = [&ws.tiles_64, &ws.tiles_32, &ws.tiles_16];
    match w13 {
        MoeW13Weights::Interleaved(MoeExpertWeights::Affine {
            bits,
            packed,
            scales,
            biases,
        }) => {
            if use_indexed_w13_q4 {
                let xh = effective_x_pre_half.expect("checked Some above");
                let idx_m16 = if use_sk4_m16 {
                    super::relpos_attention_split::MOE_W13_Q4_IDX_TENSOR_SK4_M16_KERNEL
                } else {
                    MOE_W13_Q4_IDX_TENSOR_M16_KERNEL
                };
                let idx_kernels = [
                    "moe_gemm_w13_situ_q4_tensor_m64",
                    MOE_W13_Q4_IDX_TENSOR_M32_KERNEL,
                    idx_m16,
                ];
                for (b_idx, &kname) in idx_kernels.iter().enumerate().skip(first_bucket) {
                    encoder.bind(0, xh);
                    encoder.bind(1, packed);
                    encoder.bind(2, scales);
                    encoder.bind(3, biases);
                    encoder.bind(4, tile_bufs[b_idx]);
                    encoder.bind(5, &ws.grouped_tokens);
                    encoder.bind(6, &scratch.inter_padded_half);
                    encoder.set_bytes(7, exec_params.as_bytes());
                    encoder.dispatch_threadgroups_indirect(
                        kname,
                        &ws.indirect_args,
                        b_idx * 12,
                        128,
                    )?;
                }
            } else {
                if can_have_m128 {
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
                let q4_w13_m16 = if use_sk4_m16 {
                    super::relpos_attention_split::MOE_W13_Q4_TENSOR_SK4_M16_KERNEL
                } else {
                    "moe_gemm_w13_situ_q4_tensor_m16"
                };
                let kernels: [&'static str; 3] = match bits {
                    4 => [
                        "moe_gemm_w13_situ_q4_tensor_m64",
                        "moe_gemm_w13_situ_q4_tensor_m32",
                        q4_w13_m16,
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
                for (b_idx, &kname) in kernels
                    .iter()
                    .enumerate()
                    .take(bucket_end)
                    .skip(first_bucket)
                {
                    encoder.bind(0, &scratch.x_grouped_half);
                    encoder.bind(1, packed);
                    encoder.bind(2, scales);
                    encoder.bind(3, biases);
                    encoder.bind(4, tile_bufs[b_idx]);
                    encoder.bind(5, &scratch.inter_padded_half);
                    encoder.set_bytes(6, exec_params.as_bytes());
                    let threads = if bits == 4 && b_idx == 2 && !both_q4 {
                        64
                    } else {
                        128
                    };
                    encoder.dispatch_threadgroups_indirect(
                        kname,
                        &ws.indirect_args,
                        b_idx * 12,
                        threads,
                    )?;
                }
            }
        }
        MoeW13Weights::Interleaved(MoeExpertWeights::Bf16 { weight }) => {
            let kernels = [
                "moe_gemm_w13_situ_bf16_tensor_m64",
                "moe_gemm_w13_situ_bf16_tensor_m32",
                "moe_gemm_w13_situ_bf16_tensor_m16",
            ];
            for (b_idx, &kname) in kernels.iter().enumerate().skip(first_bucket) {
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
        MoeW13Weights::SplitAffine {
            bits,
            gate_packed,
            gate_scales,
            gate_biases,
            up_packed,
            up_scales,
            up_biases,
        } => {
            if use_indexed_w13_q4 {
                let xh = effective_x_pre_half.expect("checked Some above");
                let use_sk4_r8 = allow_only_m16_up_to_63
                    && use_sk4_m16
                    && w13_split_aligned
                    && (2..=8).contains(&num_tokens)
                    && encoder
                        .device
                        .pipelines
                        .contains_key(MOE_SPLIT_Q4_IDX_TENSOR_SK4_R8_KERNEL);
                let idx_m16 = if use_sk4_r8 {
                    MOE_SPLIT_Q4_IDX_TENSOR_SK4_R8_KERNEL
                } else if use_sk4_m16 {
                    MOE_SPLIT_Q4_IDX_TENSOR_SK4_M16_KERNEL
                } else {
                    MOE_SPLIT_Q4_IDX_TENSOR_M16_KERNEL
                };
                let idx_kernels = [
                    "moe_gemm_split_gate_up_situ_q4_tensor_m64",
                    MOE_SPLIT_Q4_IDX_TENSOR_M32_KERNEL,
                    idx_m16,
                ];
                for (b_idx, &kname) in idx_kernels.iter().enumerate().skip(first_bucket) {
                    encoder.bind(0, xh);
                    encoder.bind(1, gate_packed);
                    encoder.bind(2, gate_scales);
                    encoder.bind(3, gate_biases);
                    encoder.bind(4, up_packed);
                    encoder.bind(5, up_scales);
                    encoder.bind(6, up_biases);
                    encoder.bind(7, tile_bufs[b_idx]);
                    encoder.bind(8, &ws.grouped_tokens);
                    encoder.bind(9, &scratch.inter_padded_half);
                    encoder.set_bytes(10, exec_params.as_bytes());
                    encoder.dispatch_threadgroups_indirect(
                        kname,
                        &ws.indirect_args,
                        b_idx * 12,
                        128,
                    )?;
                }
            } else {
                if can_have_m128 {
                    encoder.bind(0, &scratch.x_grouped_half);
                    encoder.bind(1, gate_packed);
                    encoder.bind(2, gate_scales);
                    encoder.bind(3, gate_biases);
                    encoder.bind(4, up_packed);
                    encoder.bind(5, up_scales);
                    encoder.bind(6, up_biases);
                    encoder.bind(7, &scratch.tiles_128);
                    encoder.bind(8, &scratch.inter_padded_half);
                    encoder.set_bytes(9, exec_params.as_bytes());
                    encoder.dispatch_threadgroups_indirect(
                        MOE_SPLIT_Q4_TENSOR_M128_KERNEL,
                        &scratch.indirect_args_128,
                        0,
                        128,
                    )?;
                }
                let q4_split_m16 = if use_sk4_m16 {
                    MOE_SPLIT_Q4_TENSOR_SK4_M16_KERNEL
                } else {
                    "moe_gemm_split_gate_up_situ_q4_tensor_m16"
                };
                let kernels: [&'static str; 3] = match bits {
                    4 => [
                        "moe_gemm_split_gate_up_situ_q4_tensor_m64",
                        "moe_gemm_split_gate_up_situ_q4_tensor_m32",
                        q4_split_m16,
                    ],
                    5 => [
                        "moe_gemm_split_gate_up_situ_q5_tensor_m64",
                        "moe_gemm_split_gate_up_situ_q5_tensor_m32",
                        "moe_gemm_split_gate_up_situ_q5_tensor_m16",
                    ],
                    6 => [
                        "moe_gemm_split_gate_up_situ_q6_tensor_m64",
                        "moe_gemm_split_gate_up_situ_q6_tensor_m32",
                        "moe_gemm_split_gate_up_situ_q6_tensor_m16",
                    ],
                    8 => [
                        "moe_gemm_split_gate_up_situ_q8_tensor_m64",
                        "moe_gemm_split_gate_up_situ_q8_tensor_m32",
                        "moe_gemm_split_gate_up_situ_q8_tensor_m16",
                    ],
                    _ => return Err(GpuError::Encode("invalid w13 bits".into())),
                };
                for (b_idx, &kname) in kernels
                    .iter()
                    .enumerate()
                    .take(bucket_end)
                    .skip(first_bucket)
                {
                    encoder.bind(0, &scratch.x_grouped_half);
                    encoder.bind(1, gate_packed);
                    encoder.bind(2, gate_scales);
                    encoder.bind(3, gate_biases);
                    encoder.bind(4, up_packed);
                    encoder.bind(5, up_scales);
                    encoder.bind(6, up_biases);
                    encoder.bind(7, tile_bufs[b_idx]);
                    encoder.bind(8, &scratch.inter_padded_half);
                    encoder.set_bytes(9, exec_params.as_bytes());
                    let threads = if bits == 4 && b_idx == 2 && !both_q4 {
                        64
                    } else {
                        128
                    };
                    encoder.dispatch_threadgroups_indirect(
                        kname,
                        &ws.indirect_args,
                        b_idx * 12,
                        threads,
                    )?;
                }
            }
        }
        MoeW13Weights::SplitBf16 { gate, up } => {
            let kernels = [
                "moe_gemm_split_gate_up_situ_bf16_tensor_m64",
                "moe_gemm_split_gate_up_situ_bf16_tensor_m32",
                "moe_gemm_split_gate_up_situ_bf16_tensor_m16",
            ];
            for (b_idx, &kname) in kernels.iter().enumerate().skip(first_bucket) {
                encoder.bind(0, &scratch.x_grouped_half);
                encoder.bind(1, gate);
                encoder.bind(2, up);
                encoder.bind(3, tile_bufs[b_idx]);
                encoder.bind(4, &scratch.inter_padded_half);
                encoder.set_bytes(5, exec_params.as_bytes());
                encoder.dispatch_threadgroups_indirect(
                    kname,
                    &ws.indirect_args,
                    b_idx * 12,
                    128,
                )?;
            }
        }
        MoeW13Weights::Interleaved(MoeExpertWeights::F32 { .. })
        | MoeW13Weights::SplitF32 { .. } => unreachable!(),
        MoeW13Weights::Single(_) | MoeW13Weights::Interleaved(MoeExpertWeights::Mxfp4 { .. }) => {
            return Err(GpuError::Encode(
                "Single/MXFP4 MoE TensorOps GEMM requires encode_moe_mxfp4_single_bucketed_tensor"
                    .into(),
            ));
        }
    }

    if let Some(hook) = alongside_w13 {
        hook(encoder)?;
    }
    encoder.memory_barrier_buffers();

    match w2 {
        MoeExpertWeights::Affine {
            bits,
            packed,
            scales,
            biases,
        } => {
            if can_have_m128 {
                let m128_kname = if w2_aligned {
                    MOE_W2_Q4_TENSOR_BF16_M128_KERNEL
                } else {
                    MOE_W2_U8_Q4_TENSOR_BF16_M128_KERNEL
                };
                encoder.bind(0, &scratch.inter_padded_half);
                encoder.bind(1, packed);
                encoder.bind(2, scales);
                encoder.bind(3, biases);
                encoder.bind(4, &scratch.tiles_128);
                encoder.bind(5, &ws.grouped_weights);
                encoder.bind(6, &ws.expert_y);
                encoder.set_bytes(7, exec_params.as_bytes());
                encoder.dispatch_threadgroups_indirect(
                    m128_kname,
                    &scratch.indirect_args_128,
                    12,
                    128,
                )?;
            }
            let use_w2_sk4_r8 = allow_only_m16_up_to_63
                && both_q4
                && use_sk4_m16
                && w2_aligned
                && (2..=8).contains(&num_tokens)
                && encoder
                    .device
                    .pipelines
                    .contains_key(MOE_W2_Q4_TENSOR_BF16_SK4_R8_KERNEL);
            let kernels: [&'static str; 3] = if w2_aligned {
                match bits {
                    4 if both_q4 && use_sk4_m16 => [
                        MOE_W2_Q4_TENSOR_BF16_KERNELS[0],
                        MOE_W2_Q4_TENSOR_BF16_KERNELS[1],
                        if use_w2_sk4_r8 {
                            MOE_W2_Q4_TENSOR_BF16_SK4_R8_KERNEL
                        } else {
                            super::relpos_attention_split::MOE_W2_Q4_TENSOR_BF16_SK4_M16_KERNEL
                        },
                    ],
                    4 if both_q4 => MOE_W2_Q4_TENSOR_BF16_KERNELS,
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
                }
            } else {
                match bits {
                    4 if both_q4 && use_sk4_m16 => [
                        MOE_W2_U8_Q4_TENSOR_BF16_KERNELS[0],
                        MOE_W2_U8_Q4_TENSOR_BF16_KERNELS[1],
                        MOE_W2_U8_Q4_TENSOR_BF16_SK4_M16_KERNEL,
                    ],
                    4 if both_q4 => MOE_W2_U8_Q4_TENSOR_BF16_KERNELS,
                    4 => [
                        "moe_gemm_w2_u8_q4_tensor_m64",
                        "moe_gemm_w2_u8_q4_tensor_m32",
                        "moe_gemm_w2_u8_q4_tensor_m16",
                    ],
                    5 => [
                        "moe_gemm_w2_u8_q5_tensor_m64",
                        "moe_gemm_w2_u8_q5_tensor_m32",
                        "moe_gemm_w2_u8_q5_tensor_m16",
                    ],
                    6 => [
                        "moe_gemm_w2_u8_q6_tensor_m64",
                        "moe_gemm_w2_u8_q6_tensor_m32",
                        "moe_gemm_w2_u8_q6_tensor_m16",
                    ],
                    8 => [
                        "moe_gemm_w2_u8_q8_tensor_m64",
                        "moe_gemm_w2_u8_q8_tensor_m32",
                        "moe_gemm_w2_u8_q8_tensor_m16",
                    ],
                    _ => return Err(GpuError::Encode("invalid w2 bits".into())),
                }
            };
            for (b_idx, &kname) in kernels
                .iter()
                .enumerate()
                .take(bucket_end)
                .skip(first_bucket)
            {
                encoder.bind(0, &scratch.inter_padded_half);
                encoder.bind(1, packed);
                encoder.bind(2, scales);
                encoder.bind(3, biases);
                encoder.bind(4, tile_bufs[b_idx]);
                encoder.bind(5, &ws.grouped_weights);
                encoder.bind(6, &ws.expert_y);
                encoder.set_bytes(7, exec_params.as_bytes());
                let threads = if bits == 4 && b_idx == 2 && !both_q4 {
                    64
                } else {
                    128
                };
                encoder.dispatch_threadgroups_indirect(
                    kname,
                    &ws.indirect_args,
                    36 + b_idx * 12,
                    threads,
                )?;
            }
        }
        MoeExpertWeights::Bf16 { weight } => {
            let kernels = if w2_aligned {
                [
                    "moe_gemm_w2_bf16_tensor_m64",
                    "moe_gemm_w2_bf16_tensor_m32",
                    "moe_gemm_w2_bf16_tensor_m16",
                ]
            } else {
                [
                    "moe_gemm_w2_u8_bf16_tensor_m64",
                    "moe_gemm_w2_u8_bf16_tensor_m32",
                    "moe_gemm_w2_u8_bf16_tensor_m16",
                ]
            };
            for (b_idx, &kname) in kernels.iter().enumerate().skip(first_bucket) {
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
        MoeExpertWeights::F32 { .. } => unreachable!(),
        MoeExpertWeights::Mxfp4 { .. } => {
            return Err(GpuError::Encode(
                "MXFP4 MoE TensorOps w2 requires encode_moe_mxfp4_single_bucketed_tensor".into(),
            ));
        }
    }

    encoder.memory_barrier_buffers();

    encode_moe_combine_epilogue(
        encoder,
        ws,
        num_tokens,
        hidden_size,
        top_k,
        both_q4,
        epilogue,
    )
}

/// Encode Apple10 Metal 4 W4A8 (`int8 x int8 -> int32`) 4-Bucket Grouped MoE GEMM with `epilogue`
/// (fusing half-bandwidth BF16 `expert_y` top-k combine + causal `ShortConv` when requested).
#[allow(clippy::too_many_arguments)]
pub fn encode_moe_bucketed_gemm_tensor_w4a8_with_epilogue(
    encoder: &Encoder<'_>,
    x: &Buffer,
    w13: MoeExpertWeights<'_>,
    w2: MoeExpertWeights<'_>,
    ws: &MoeGroupedWorkspace,
    scratch: &MoeTensorPrefillScratch,
    num_tokens: usize,
    num_experts: usize,
    top_k: usize,
    hidden_size: usize,
    intermediate_size: usize,
    activation: MoeActivationKind,
    epilogue: MoeCombineEpilogue<'_>,
) -> Result<(), GpuError> {
    encode_moe_bucketed_gemm_tensor_w4a8_w13_with_epilogue(
        encoder,
        x,
        MoeW13Weights::Interleaved(w13),
        w2,
        ws,
        scratch,
        num_tokens,
        num_experts,
        top_k,
        hidden_size,
        intermediate_size,
        activation,
        epilogue,
    )
}

/// Like [`encode_moe_bucketed_gemm_tensor_w4a8_with_epilogue`], accepting either interleaved
/// or zero-copy split gate/up `w13` weights and arbitrary-alignment `w2` weights.
#[allow(clippy::too_many_arguments)]
pub fn encode_moe_bucketed_gemm_tensor_w4a8_w13_with_epilogue(
    encoder: &Encoder<'_>,
    x: &Buffer,
    w13: MoeW13Weights<'_>,
    w2: MoeExpertWeights<'_>,
    ws: &MoeGroupedWorkspace,
    scratch: &MoeTensorPrefillScratch,
    num_tokens: usize,
    num_experts: usize,
    top_k: usize,
    hidden_size: usize,
    intermediate_size: usize,
    activation: MoeActivationKind,
    epilogue: MoeCombineEpilogue<'_>,
) -> Result<(), GpuError> {
    if num_tokens == 0 || num_tokens > ws.max_tokens() || num_tokens > scratch.max_tokens() {
        return Err(GpuError::Encode(format!(
            "encode_moe_bucketed_gemm_tensor_w4a8_with_epilogue requires 1..={} tokens, got {num_tokens}",
            ws.max_tokens().min(scratch.max_tokens())
        )));
    }
    validate_moe_expert_count(
        num_experts,
        "encode_moe_bucketed_gemm_tensor_w4a8_with_epilogue",
    )?;
    let total_assign = num_tokens
        .checked_mul(top_k)
        .ok_or_else(|| GpuError::Encode("total_assign overflow".into()))?;
    if total_assign > scratch.max_assign()
        || hidden_size != scratch.hidden_size()
        || intermediate_size > scratch.max_inter_cols()
        || !hidden_size.is_multiple_of(64)
        || !intermediate_size.is_multiple_of(64)
    {
        return Err(GpuError::Encode(
            "MoeTensorPrefillScratch W4A8 incompatible with MoE W4A8 shape".into(),
        ));
    }
    if !w13.is_q4() {
        return Err(GpuError::Encode(
            "encode_moe_bucketed_gemm_tensor_w4a8_with_epilogue requires Q4G64 w13 and w2".into(),
        ));
    }
    let MoeExpertWeights::Affine {
        bits: 4,
        packed: w2_packed,
        scales: w2_scales,
        biases: w2_biases,
    } = w2
    else {
        return Err(GpuError::Encode(
            "encode_moe_bucketed_gemm_tensor_w4a8_with_epilogue requires Q4G64 w13 and w2".into(),
        ));
    };

    check_buf_bytes(
        x,
        checked_f32_bytes(num_tokens, hidden_size, "MoE W4A8 x")?,
        "MoE W4A8 x",
    )?;
    validate_moe_epilogue(epilogue, num_tokens, hidden_size)?;
    validate_moe_w13_weights(
        w13,
        num_experts,
        intermediate_size,
        hidden_size,
        false,
        "MoE W4A8 w13",
    )?;
    validate_moe_weights_common(
        w2,
        num_experts,
        hidden_size,
        intermediate_size,
        false,
        "MoE W4A8 w2",
    )?;

    let (act_kind, gate_sc, up_sc) = activation_raw(activation)?;
    let w13_gx = (2 * intermediate_size).div_ceil(64);
    let w2_gx = hidden_size.div_ceil(64);
    let w13_m128_gx = (2 * intermediate_size).div_ceil(32);
    let w2_m128_gx = hidden_size.div_ceil(32);

    let w4a8_m64_cut = MOE_TENSOR_M64_CUTOFF;
    let w4a8_bucket_end = 4usize;
    let plan_params = MoePlan4bParams {
        num_tokens: num_tokens as u32,
        num_experts: num_experts as u32,
        top_k: top_k as u32,
        hidden_size: hidden_size as u32,
        intermediate_size: intermediate_size as u32,
        w13_groups_x: w13_gx as u32,
        w2_groups_x: w2_gx as u32,
        m128_cut: MOE_Q4_W4A8_M128_CUTOFF,
        m64_cut: w4a8_m64_cut,
        w13_m128_groups_x: w13_m128_gx as u32,
        w2_m128_groups_x: w2_m128_gx as u32,
        pad0: 0,
    };

    if num_tokens <= 128 && num_experts <= MAX_MOE_EXPERTS {
        encoder.bind(0, &ws.topk_ids);
        encoder.bind(1, &ws.topk_weights);
        encoder.bind(2, &ws.expert_offsets);
        encoder.bind(3, &ws.grouped_tokens);
        encoder.bind(4, &ws.grouped_weights);
        encoder.bind(5, &ws.assign_to_grouped);
        encoder.bind(6, &scratch.tiles_128);
        encoder.bind(7, &ws.tiles_64);
        encoder.bind(8, &ws.tiles_32);
        encoder.bind(9, &ws.tiles_16);
        encoder.bind(10, &ws.indirect_args);
        encoder.bind(11, &scratch.indirect_args_128);
        encoder.set_bytes(12, plan_params.as_bytes());
        let (small_kernel, small_threads) = moe_plan_4b_small_kernel(num_experts);
        encoder.dispatch_threadgroups(small_kernel, 1, 1, small_threads)?;
    } else {
        let base_plan_params = plan_params.as_plan_params();
        encoder.bind(0, &ws.topk_ids);
        encoder.bind(1, &ws.expert_counts);
        encoder.set_bytes(2, base_plan_params.as_bytes());
        encoder.dispatch_threadgroups(MOE_HIST_EXPERTS_KERNEL, num_experts, 1, 128)?;

        encoder.bind(0, &ws.expert_counts);
        encoder.bind(1, &ws.expert_offsets);
        encoder.bind(2, &scratch.tiles_128);
        encoder.bind(3, &ws.tiles_64);
        encoder.bind(4, &ws.tiles_32);
        encoder.bind(5, &ws.tiles_16);
        encoder.bind(6, &ws.indirect_args);
        encoder.bind(7, &scratch.indirect_args_128);
        encoder.set_bytes(8, plan_params.as_bytes());
        let (scan_kernel, scan_threads) = moe_scan_4b_kernel(num_experts);
        encoder.dispatch_threadgroups(scan_kernel, 1, 1, scan_threads)?;

        encoder.bind(0, &ws.topk_ids);
        encoder.bind(1, &ws.topk_weights);
        encoder.bind(2, &ws.expert_offsets);
        encoder.bind(3, &ws.grouped_tokens);
        encoder.bind(4, &ws.grouped_weights);
        encoder.bind(5, &ws.assign_to_grouped);
        encoder.set_bytes(6, base_plan_params.as_bytes());
        encoder.dispatch_threadgroups(MOE_PLACE_TOKENS_KERNEL, num_experts, 1, 32)?;
    }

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

    let first_w4a8_bucket = if num_tokens > MOE_Q4_W4A8_M128_CUTOFF as usize {
        0usize
    } else if num_tokens > w4a8_m64_cut as usize {
        1usize
    } else if num_tokens > 16 {
        2usize
    } else {
        3usize
    };
    let all_tiles = [&scratch.tiles_128, &ws.tiles_64, &ws.tiles_32, &ws.tiles_16];
    match w13 {
        MoeW13Weights::Interleaved(MoeExpertWeights::Affine {
            bits: 4,
            packed: w13_packed,
            scales: w13_scales,
            biases: w13_biases,
        }) => {
            for (b_idx, &kname) in MOE_W13_Q4_W4A8_KERNELS
                .iter()
                .enumerate()
                .take(w4a8_bucket_end)
                .skip(first_w4a8_bucket)
            {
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
        }
        MoeW13Weights::SplitAffine {
            bits: 4,
            gate_packed,
            gate_scales,
            gate_biases,
            up_packed,
            up_scales,
            up_biases,
        } => {
            for (b_idx, &kname) in MOE_SPLIT_Q4_W4A8_KERNELS
                .iter()
                .enumerate()
                .take(w4a8_bucket_end)
                .skip(first_w4a8_bucket)
            {
                encoder.bind(0, &scratch.x_codes);
                encoder.bind(1, &scratch.x_scales);
                encoder.bind(2, gate_packed);
                encoder.bind(3, gate_scales);
                encoder.bind(4, gate_biases);
                encoder.bind(5, up_packed);
                encoder.bind(6, up_scales);
                encoder.bind(7, up_biases);
                encoder.bind(8, all_tiles[b_idx]);
                encoder.bind(9, &ws.grouped_tokens);
                encoder.bind(10, &ws.inter_buf);
                encoder.set_bytes(11, exec_params.as_bytes());
                let (ind_buf, ind_off) = if b_idx == 0 {
                    (&scratch.indirect_args_128, 0)
                } else {
                    (&ws.indirect_args, (b_idx - 1) * 12)
                };
                let threads = if b_idx == 3 { 64 } else { 128 };
                encoder.dispatch_threadgroups_indirect(kname, ind_buf, ind_off, threads)?;
            }
        }
        _ => unreachable!(),
    }

    encode_bf16_to_i8_g64(
        encoder,
        total_assign,
        intermediate_size,
        &ws.inter_buf,
        &scratch.inter_codes,
        &scratch.inter_scales,
    )?;

    let w2_w4a8_kernels = if w2_is_aligned(w2) {
        &MOE_W2_Q4_W4A8_KERNELS
    } else {
        &MOE_W2_U8_Q4_W4A8_KERNELS
    };
    for (b_idx, &kname) in w2_w4a8_kernels
        .iter()
        .enumerate()
        .take(w4a8_bucket_end)
        .skip(first_w4a8_bucket)
    {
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

    encode_moe_combine_epilogue(encoder, ws, num_tokens, hidden_size, top_k, true, epilogue)
}

// ---------------------------------------------------------------------------
// 1b. Streamed Multi-Wave Partial-Wave Bounds & Canonical Combine Entrypoints
// ---------------------------------------------------------------------------

#[allow(clippy::too_many_arguments)]
fn validate_moe_wave_workspace(
    topk_ids_buf: &Buffer,
    ws: &MoeGroupedWorkspace,
    num_tokens: usize,
    slot_count: usize,
    top_k: usize,
    wave_assign: usize,
    hidden_size: usize,
    intermediate_size: usize,
    inter_elem_bytes: usize,
    expert_y_bf16: bool,
    need_buckets: bool,
    label: &str,
) -> Result<usize, GpuError> {
    if num_tokens == 0 || num_tokens > ws.max_tokens() {
        return Err(GpuError::Encode(format!(
            "{label} requires 1..={} tokens, got {num_tokens}",
            ws.max_tokens()
        )));
    }
    if slot_count == 0 || slot_count > MAX_MOE_EXPERTS {
        return Err(GpuError::Encode(format!(
            "{label} requires slot_count in 1..={MAX_MOE_EXPERTS}, got {slot_count}"
        )));
    }
    if top_k == 0 || top_k > super::loop_ops::MAX_MOE_TOPK {
        return Err(GpuError::Encode(format!(
            "{label} requires top_k in 1..={}, got {top_k}",
            super::loop_ops::MAX_MOE_TOPK
        )));
    }
    if hidden_size == 0 || intermediate_size == 0 {
        return Err(GpuError::Encode(format!(
            "{label} requires non-zero hidden_size and intermediate_size"
        )));
    }
    let total_assign = num_tokens
        .checked_mul(top_k)
        .ok_or_else(|| GpuError::Encode(format!("{label} total_assign overflow")))?;
    if wave_assign > total_assign {
        return Err(GpuError::Encode(format!(
            "{label} wave_assign ({wave_assign}) exceeds total_assign ({total_assign})"
        )));
    }
    let assign_u32_bytes = checked_f32_bytes(total_assign, 1, "wave topk_ids")?;
    check_buf_bytes(topk_ids_buf, assign_u32_bytes, "wave topk_ids")?;
    check_buf_bytes(&ws.topk_weights, assign_u32_bytes, "ws.topk_weights")?;
    check_buf_bytes(
        &ws.assign_to_grouped,
        assign_u32_bytes,
        "ws.assign_to_grouped",
    )?;
    check_buf_bytes(
        &ws.active_experts,
        checked_f32_bytes(slot_count, 1, "ws.active_experts")?,
        "ws.active_experts",
    )?;
    check_buf_bytes(
        &ws.expert_offsets,
        checked_f32_bytes(slot_count + 1, 1, "ws.expert_offsets")?,
        "ws.expert_offsets",
    )?;
    check_buf_bytes(&ws.indirect_args, 6 * 4, "ws.indirect_args")?;

    if wave_assign > 0 {
        let wave_u32_bytes = checked_f32_bytes(wave_assign, 1, "wave grouped")?;
        check_buf_bytes(&ws.grouped_tokens, wave_u32_bytes, "ws.grouped_tokens")?;
        check_buf_bytes(&ws.grouped_weights, wave_u32_bytes, "ws.grouped_weights")?;
        let inter_bytes = wave_assign
            .checked_mul(intermediate_size)
            .and_then(|n| n.checked_mul(inter_elem_bytes))
            .ok_or_else(|| GpuError::Encode(format!("{label} inter_buf byte overflow")))?;
        check_buf_bytes(&ws.inter_buf, inter_bytes, "ws.inter_buf")?;
        let ey_bytes = if expert_y_bf16 {
            checked_f16_bytes(wave_assign, hidden_size, "ws.expert_y")?
        } else {
            checked_f32_bytes(wave_assign, hidden_size, "ws.expert_y")?
        };
        check_buf_bytes(&ws.expert_y, ey_bytes, "ws.expert_y")?;
    }

    if need_buckets {
        check_buf_bytes(
            &ws.expert_counts,
            checked_f32_bytes(slot_count, 1, "ws.expert_counts")?,
            "ws.expert_counts",
        )?;
        let min_tiles_64 = (wave_assign / 64) + slot_count + 1;
        check_buf_bytes(&ws.tiles_64, min_tiles_64 * 16, "ws.tiles_64")?;
        check_buf_bytes(&ws.tiles_32, (slot_count + 1) * 16, "ws.tiles_32")?;
        check_buf_bytes(&ws.tiles_16, (slot_count + 1) * 16, "ws.tiles_16")?;
        check_buf_bytes(&ws.indirect_args, 18 * 4, "ws.indirect_args")?;
    }

    Ok(total_assign)
}

#[inline]
fn moeg_sigmoid_f32(x: f32) -> f32 {
    if x.is_nan() {
        return x;
    }
    if x >= 0.0 {
        let e = (-x).exp();
        1.0 / (1.0 + e)
    } else {
        let e = x.exp();
        e / (1.0 + e)
    }
}

/// Encode a single-token (`num_tokens == 1`) 100%-hit split-Q4G64 MoE + piggybacked
/// same-shape Q4G64 shared expert directly from host-validated remapped `slot_ids`
/// (`0..slot_count`, pairwise distinct) without launching `moe_plan_indirect_gemv`.
///
/// The caller must ensure `ws` is idle on the GPU (e.g. after [`Encoder::flush_and_wait`])
/// before invoking this entrypoint, because it populates the `top_k + 1` planner words
/// (`active_experts`, `expert_offsets`, `grouped_tokens`, `grouped_weights`,
/// `assign_to_grouped`) directly into `StorageModeShared` `ws` on CPU.
#[allow(clippy::too_many_arguments)]
pub fn encode_moe_preplanned_indirect_gemv_w13_with_shared_r1(
    encoder: &Encoder<'_>,
    x: &Buffer,
    w13: MoeW13Weights<'_>,
    w2: MoeExpertWeights<'_>,
    shared: MoeSharedQ4Weights<'_>,
    ws: &mut MoeGroupedWorkspace,
    slot_ids: &[u32],
    topk_weights: &[f32],
    shared_gate_logit: Option<f32>,
    slot_count: usize,
    top_k: usize,
    hidden_size: usize,
    intermediate_size: usize,
    activation: MoeActivationKind,
    epilogue: Option<MoeCombineEpilogue<'_>>,
) -> Result<(), GpuError> {
    if ws.max_tokens() == 0 {
        return Err(GpuError::Encode(
            "encode_moe_preplanned_indirect_gemv_w13_with_shared_r1 requires ws.max_tokens() >= 1"
                .into(),
        ));
    }
    validate_moe_expert_count(
        slot_count,
        "encode_moe_preplanned_indirect_gemv_w13_with_shared_r1",
    )?;
    if top_k == 0 || top_k > super::loop_ops::MAX_MOE_TOPK {
        return Err(GpuError::Encode(format!(
            "encode_moe_preplanned_indirect_gemv_w13_with_shared_r1 requires top_k in 1..={}, got {top_k}",
            super::loop_ops::MAX_MOE_TOPK
        )));
    }
    if slot_ids.len() != top_k || topk_weights.len() != top_k {
        return Err(GpuError::Encode(format!(
            "encode_moe_preplanned_indirect_gemv_w13_with_shared_r1 requires slot_ids.len() ({}) and topk_weights.len() ({}) == top_k ({top_k})",
            slot_ids.len(),
            topk_weights.len()
        )));
    }
    for i in 0..top_k {
        let s = slot_ids[i] as usize;
        if s >= slot_count {
            return Err(GpuError::Encode(format!(
                "encode_moe_preplanned_indirect_gemv_w13_with_shared_r1 slot_ids[{i}] = {s} out of bounds for slot_count {slot_count}"
            )));
        }
        for j in (i + 1)..top_k {
            if slot_ids[i] == slot_ids[j] {
                return Err(GpuError::Encode(format!(
                    "encode_moe_preplanned_indirect_gemv_w13_with_shared_r1 duplicate slot_id {} at indices {i} and {j}",
                    slot_ids[i]
                )));
            }
        }
    }
    if hidden_size == 0
        || intermediate_size == 0
        || !hidden_size.is_multiple_of(64)
        || !intermediate_size.is_multiple_of(64)
    {
        return Err(GpuError::Encode(
            "encode_moe_preplanned_indirect_gemv_w13_with_shared_r1 requires non-zero 64-aligned hidden_size and intermediate_size".into(),
        ));
    }
    if !w13_split_q4_p4_is_aligned(w13) || !w2_p4_is_aligned(w2) || !shared_q4_p4_is_aligned(shared)
    {
        return Err(GpuError::Encode(
            "encode_moe_preplanned_indirect_gemv_w13_with_shared_r1 requires 4-byte-aligned split Q4G64 w13, w2, and shared weights".into(),
        ));
    }

    check_buf_bytes(
        x,
        checked_f32_bytes(1, hidden_size, "MoE preplanned shared r1 x")?,
        "MoE preplanned shared r1 x",
    )?;
    if let Some(ep) = epilogue {
        validate_moe_epilogue(ep, 1, hidden_size)?;
    }
    validate_moe_w13_weights(
        w13,
        slot_count,
        intermediate_size,
        hidden_size,
        false,
        "MoE preplanned shared r1 w13",
    )?;
    validate_moe_weights_common(
        w2,
        slot_count,
        hidden_size,
        intermediate_size,
        false,
        "MoE preplanned shared r1 w2",
    )?;
    let w13_packed_bytes = intermediate_size * (hidden_size / 8) * 4;
    let w13_meta_bytes = intermediate_size * (hidden_size / 64) * 2;
    let w2_packed_bytes = hidden_size * (intermediate_size / 8) * 4;
    let w2_meta_bytes = hidden_size * (intermediate_size / 64) * 2;
    check_buf_bytes(shared.gate_packed, w13_packed_bytes, "shared gate_packed")?;
    check_buf_bytes(shared.gate_scales, w13_meta_bytes, "shared gate_scales")?;
    check_buf_bytes(shared.gate_biases, w13_meta_bytes, "shared gate_biases")?;
    check_buf_bytes(shared.up_packed, w13_packed_bytes, "shared up_packed")?;
    check_buf_bytes(shared.up_scales, w13_meta_bytes, "shared up_scales")?;
    check_buf_bytes(shared.up_biases, w13_meta_bytes, "shared up_biases")?;
    check_buf_bytes(shared.down_packed, w2_packed_bytes, "shared down_packed")?;
    check_buf_bytes(shared.down_scales, w2_meta_bytes, "shared down_scales")?;
    check_buf_bytes(shared.down_biases, w2_meta_bytes, "shared down_biases")?;

    let slots = top_k + 1;
    check_buf_bytes(&ws.active_experts, top_k * 4, "ws.active_experts")?;
    check_buf_bytes(&ws.expert_offsets, slots * 4, "ws.expert_offsets")?;
    check_buf_bytes(&ws.grouped_tokens, top_k * 4, "ws.grouped_tokens")?;
    check_buf_bytes(&ws.grouped_weights, slots * 4, "ws.grouped_weights")?;
    check_buf_bytes(&ws.assign_to_grouped, slots * 4, "ws.assign_to_grouped")?;
    check_buf_bytes(
        &ws.inter_buf,
        checked_f32_bytes(slots, intermediate_size, "ws.inter_buf")?,
        "ws.inter_buf",
    )?;
    check_buf_bytes(
        &ws.expert_y,
        checked_f16_bytes(slots, hidden_size, "ws.expert_y")?,
        "ws.expert_y",
    )?;

    let (act_kind, gate_sc, up_sc) = activation_raw(activation)?;

    let hw_gx = intermediate_size.div_ceil(16);
    let (shared_w13_kernel, w13_gx) = if hw_gx * slots >= 128
        && encoder
            .device
            .pipelines
            .contains_key(MOE_GEMV_SPLIT_Q4_HW_P4_SHARED_R1_KERNEL)
    {
        (MOE_GEMV_SPLIT_Q4_HW_P4_SHARED_R1_KERNEL, hw_gx)
    } else if encoder
        .device
        .pipelines
        .contains_key(MOE_GEMV_SPLIT_Q4_P4_SHARED_R1_KERNEL)
    {
        (
            MOE_GEMV_SPLIT_Q4_P4_SHARED_R1_KERNEL,
            intermediate_size.div_ceil(8),
        )
    } else {
        return Err(GpuError::MissingKernel(
            MOE_GEMV_SPLIT_Q4_P4_SHARED_R1_KERNEL.to_string(),
        ));
    };
    if !encoder
        .device
        .pipelines
        .contains_key(MOE_GEMV_W2_Q4_QW_P4_SHARED_BF16_R1_KERNEL)
    {
        return Err(GpuError::MissingKernel(
            MOE_GEMV_W2_Q4_QW_P4_SHARED_BF16_R1_KERNEL.to_string(),
        ));
    }

    // Write exact `top_k + 1` planner words directly into `StorageModeShared` `ws`
    // from CPU (skipping `moe_plan_indirect_gemv` GPU launch completely) without
    // per-layer heap allocations.
    let mut offsets = [0u32; super::loop_ops::MAX_MOE_TOPK + 1];
    for (i, slot) in offsets.iter_mut().take(slots).enumerate() {
        *slot = i as u32;
    }
    let zeros = [0u32; super::loop_ops::MAX_MOE_TOPK];
    let shared_sigmoid_gated = shared_gate_logit.is_some();
    let shared_weight = match shared_gate_logit {
        Some(logit) => moeg_sigmoid_f32(logit),
        None => 1.0f32,
    };
    let mut grouped_weights = [0.0f32; super::loop_ops::MAX_MOE_TOPK + 1];
    grouped_weights[..top_k].copy_from_slice(topk_weights);
    grouped_weights[top_k] = shared_weight;

    ws.active_experts.write_u32(slot_ids)?;
    ws.expert_offsets.write_u32(&offsets[..slots])?;
    ws.grouped_tokens.write_u32(&zeros[..top_k])?;
    ws.grouped_weights.write_f32(&grouped_weights[..slots])?;
    ws.assign_to_grouped.write_u32(&offsets[..slots])?;

    let (gate_packed, gate_scales, gate_biases, up_packed, up_scales, up_biases) = match w13 {
        MoeW13Weights::SplitAffine {
            bits: 4,
            gate_packed,
            gate_scales,
            gate_biases,
            up_packed,
            up_scales,
            up_biases,
        } => (
            gate_packed,
            gate_scales,
            gate_biases,
            up_packed,
            up_scales,
            up_biases,
        ),
        _ => unreachable!("w13_split_q4_p4_is_aligned checked above"),
    };
    let (w2_packed, w2_scales, w2_biases) = match w2 {
        MoeExpertWeights::Affine {
            bits: 4,
            packed,
            scales,
            biases,
        } => (packed, scales, biases),
        _ => unreachable!("w2_p4_is_aligned checked above"),
    };

    let w13_align16 = hidden_size.is_multiple_of(32)
        && gate_packed.gpu_address().is_multiple_of(16)
        && up_packed.gpu_address().is_multiple_of(16)
        && shared.gate_packed.gpu_address().is_multiple_of(16)
        && shared.up_packed.gpu_address().is_multiple_of(16);
    let w2_align16 = intermediate_size.is_multiple_of(64)
        && w2_packed.gpu_address().is_multiple_of(16)
        && shared.down_packed.gpu_address().is_multiple_of(16);
    let pad1_flags = u32::from(shared_sigmoid_gated)
        | (u32::from(w13_align16) << 1)
        | (u32::from(w2_align16) << 2);

    let exec_params = MoeExecParams {
        num_tokens: 1,
        hidden_size: hidden_size as u32,
        intermediate_size: intermediate_size as u32,
        act_kind,
        gate_softcap: gate_sc,
        up_softcap: up_sc,
        shared_slot: top_k as u32,
        flags: pad1_flags,
    };

    encoder.bind(0, x);
    encoder.bind(1, gate_packed);
    encoder.bind(2, gate_scales);
    encoder.bind(3, gate_biases);
    encoder.bind(4, up_packed);
    encoder.bind(5, up_scales);
    encoder.bind(6, up_biases);
    encoder.bind(7, &ws.active_experts);
    encoder.bind(8, &ws.expert_offsets);
    encoder.bind(9, &ws.grouped_tokens);
    encoder.bind(10, &ws.inter_buf);
    encoder.set_bytes(11, exec_params.as_bytes());
    encoder.bind(12, shared.gate_packed);
    encoder.bind(13, shared.gate_scales);
    encoder.bind(14, shared.gate_biases);
    encoder.bind(15, shared.up_packed);
    encoder.bind(16, shared.up_scales);
    encoder.bind(17, shared.up_biases);
    encoder.dispatch_threadgroups(shared_w13_kernel, w13_gx, slots, 128)?;

    let w2_gx = hidden_size.div_ceil(32);
    encoder.bind(0, &ws.inter_buf);
    encoder.bind(1, w2_packed);
    encoder.bind(2, w2_scales);
    encoder.bind(3, w2_biases);
    encoder.bind(4, &ws.active_experts);
    encoder.bind(5, &ws.expert_offsets);
    encoder.bind(6, &ws.grouped_weights);
    encoder.bind(7, &ws.expert_y);
    encoder.set_bytes(8, exec_params.as_bytes());
    encoder.bind(9, shared.down_packed);
    encoder.bind(10, shared.down_scales);
    encoder.bind(11, shared.down_biases);
    encoder.dispatch_threadgroups(
        MOE_GEMV_W2_Q4_QW_P4_SHARED_BF16_R1_KERNEL,
        w2_gx,
        slots,
        128,
    )?;

    if let Some(ep) = epilogue {
        encode_moe_combine_epilogue(encoder, ws, 1, hidden_size, slots, true, ep)
    } else {
        Ok(())
    }
}

/// Encode one partial wave of Decode / Small-Batch (`num_tokens <= 16`) Indirect Grouped MoE GEMV
/// using remapped `topk_ids_buf` (`0..slot_count`, `SLOT_ABSENT = 0xFFFF_FFFF` for out-of-wave
/// assignments) without running final combine, returning `expert_y_bf16`.
#[allow(clippy::too_many_arguments)]
pub fn encode_moe_indirect_gemv_wave(
    encoder: &Encoder<'_>,
    topk_ids_buf: &Buffer,
    x: &Buffer,
    w13: MoeExpertWeights<'_>,
    w2: MoeExpertWeights<'_>,
    ws: &MoeGroupedWorkspace,
    num_tokens: usize,
    slot_count: usize,
    top_k: usize,
    wave_assign: usize,
    hidden_size: usize,
    intermediate_size: usize,
    activation: MoeActivationKind,
) -> Result<bool, GpuError> {
    encode_moe_indirect_gemv_w13_wave(
        encoder,
        topk_ids_buf,
        x,
        MoeW13Weights::Interleaved(w13),
        w2,
        ws,
        num_tokens,
        slot_count,
        top_k,
        wave_assign,
        hidden_size,
        intermediate_size,
        activation,
    )
}

/// Like [`encode_moe_indirect_gemv_wave`], accepting either interleaved or zero-copy
/// native split `gate`/`up` [`MoeW13Weights`] and arbitrary-alignment `w2` weights.
#[allow(clippy::too_many_arguments)]
pub fn encode_moe_indirect_gemv_w13_wave(
    encoder: &Encoder<'_>,
    topk_ids_buf: &Buffer,
    x: &Buffer,
    w13: MoeW13Weights<'_>,
    w2: MoeExpertWeights<'_>,
    ws: &MoeGroupedWorkspace,
    num_tokens: usize,
    slot_count: usize,
    top_k: usize,
    wave_assign: usize,
    hidden_size: usize,
    intermediate_size: usize,
    activation: MoeActivationKind,
) -> Result<bool, GpuError> {
    if let (
        MoeW13Weights::Single(MoeExpertWeights::Mxfp4 {
            packed: w1_packed,
            scales: w1_scales,
        }),
        MoeExpertWeights::Mxfp4 {
            packed: w2_packed,
            scales: w2_scales,
        },
    ) = (w13, w2)
    {
        super::mxfp4::encode_moe_mxfp4_single_indirect_gemv_wave(
            encoder,
            topk_ids_buf,
            x,
            w1_packed,
            w1_scales,
            w2_packed,
            w2_scales,
            ws,
            num_tokens,
            slot_count,
            top_k,
            wave_assign,
            hidden_size,
            intermediate_size,
            activation,
        )?;
        return Ok(false);
    }
    if num_tokens == 0 || num_tokens > MAX_MOE_INDIRECT_GEMV_TOKENS {
        return Err(GpuError::Encode(format!(
            "encode_moe_indirect_gemv_w13_wave requires 1..={MAX_MOE_INDIRECT_GEMV_TOKENS} tokens, got {num_tokens}"
        )));
    }
    let active_cap =
        (ws.active_experts.len() / 4).min((ws.expert_offsets.len() / 4).saturating_sub(1));
    let both_q4_fast = num_tokens <= MAX_MOE_INDIRECT_GEMV_TOKENS
        && w13.is_q4()
        && matches!(w2, MoeExpertWeights::Affine { bits: 4, .. })
        && hidden_size.is_multiple_of(64)
        && intermediate_size.is_multiple_of(64);
    let chunk_r8 = num_tokens > 8
        && !encoder.device.supports_moe_tensor_gemm()
        && num_tokens.saturating_mul(top_k) <= active_cap
        && w13.is_affine()
        && matches!(w2, MoeExpertWeights::Affine { .. });
    let both_q5_p4_fast = num_tokens <= MAX_MOE_INDIRECT_GEMV_TOKENS
        && (num_tokens <= 8 || chunk_r8)
        && w13_split_q5_p4_is_aligned(w13)
        && w2_q5_p4_is_aligned(w2)
        && hidden_size.is_multiple_of(64)
        && intermediate_size.is_multiple_of(64)
        && intermediate_size >= 256
        && encoder
            .device
            .pipelines
            .contains_key(MOE_GEMV_SPLIT_Q5_P4_R1_KERNEL)
        && encoder
            .device
            .pipelines
            .contains_key(MOE_GEMV_SPLIT_Q5_P4_R8_KERNEL)
        && encoder
            .device
            .pipelines
            .contains_key(MOE_GEMV_W2_Q5_QW_P4_BF16_R1_KERNEL)
        && encoder
            .device
            .pipelines
            .contains_key(MOE_GEMV_W2_Q5_QW_P4_BF16_R8_KERNEL);
    let use_bf16_expert_y = both_q4_fast || both_q5_p4_fast;

    validate_moe_wave_workspace(
        topk_ids_buf,
        ws,
        num_tokens,
        slot_count,
        top_k,
        wave_assign,
        hidden_size,
        intermediate_size,
        4,
        use_bf16_expert_y,
        false,
        "encode_moe_indirect_gemv_w13_wave",
    )?;
    check_buf_bytes(
        x,
        checked_f32_bytes(num_tokens, hidden_size, "MoE GEMV wave x")?,
        "MoE GEMV wave x",
    )?;
    validate_moe_w13_weights(
        w13,
        slot_count,
        intermediate_size,
        hidden_size,
        true,
        "MoE wave w13",
    )?;
    validate_moe_weights_common(
        w2,
        slot_count,
        hidden_size,
        intermediate_size,
        true,
        "MoE wave w2",
    )?;
    let (act_kind, gate_sc, up_sc) = activation_raw(activation)?;

    if wave_assign == 0 {
        return Ok(use_bf16_expert_y);
    }

    let max_tile_tokens: u32 = if chunk_r8 { 8 } else { 0 };
    let w13_use_r1 = num_tokens == 1 && w13.is_affine();
    let w13_use_c2_r16 = both_q4_fast && num_tokens > 8 && !chunk_r8;
    let w13_split_p4_aligned = hidden_size.is_multiple_of(64) && w13_split_q4_p4_is_aligned(w13);
    let w13_use_split_q4_p4_r1 = num_tokens == 1
        && w13_split_p4_aligned
        && encoder
            .device
            .pipelines
            .contains_key(MOE_GEMV_SPLIT_Q4_P4_R1_KERNEL);
    let w13_use_split_q4_p4_r8 = (num_tokens > 1 && (num_tokens <= 8 || chunk_r8))
        && w13_split_p4_aligned
        && encoder
            .device
            .pipelines
            .contains_key(MOE_GEMV_SPLIT_Q4_P4_R8_KERNEL);
    let w2_aligned = w2_is_aligned(w2);
    let w2_p4_aligned = w2_p4_is_aligned(w2);
    let use_q4_w2_qw_r8 = w2_aligned && should_use_q4_w2_qw_r8(encoder, both_q4_fast, num_tokens);
    let use_q4_w2_qw_p4_r1 = both_q4_fast
        && num_tokens == 1
        && w2_p4_aligned
        && (!w2_aligned || (intermediate_size <= 512 && encoder.device.supports_moe_tensor_gemm()))
        && encoder
            .device
            .pipelines
            .contains_key(MOE_GEMV_W2_Q4_QW_P4_BF16_R1_KERNEL);
    let use_q4_w2_qw_p4_r8 = both_q4_fast
        && num_tokens > 1
        && (num_tokens <= 8 || chunk_r8)
        && w2_p4_aligned
        && (!w2_aligned || (intermediate_size <= 512 && encoder.device.supports_moe_tensor_gemm()))
        && encoder
            .device
            .pipelines
            .contains_key(MOE_GEMV_W2_Q4_QW_P4_BF16_R8_KERNEL);
    let w13_use_split_q5_p4_r1 = both_q5_p4_fast && num_tokens == 1;
    let w13_use_split_q5_p4_r8 = both_q5_p4_fast && num_tokens > 1;
    let use_q5_w2_qw_p4_r1 = both_q5_p4_fast && num_tokens == 1;
    let use_q5_w2_qw_p4_r8 = both_q5_p4_fast && num_tokens > 1;
    let w2_use_r1 = !both_q4_fast
        && !both_q5_p4_fast
        && num_tokens == 1
        && matches!(w2, MoeExpertWeights::Affine { .. });
    let w13_gx = if w13_use_split_q4_p4_r8 {
        intermediate_size.div_ceil(16)
    } else if w13_use_split_q5_p4_r8 || w13_use_c2_r16 || w13_use_r1 {
        intermediate_size.div_ceil(8)
    } else {
        intermediate_size.div_ceil(4)
    };
    let w2_gx = if use_q4_w2_qw_p4_r1 || use_q5_w2_qw_p4_r1 {
        hidden_size.div_ceil(32)
    } else if both_q4_fast || both_q5_p4_fast {
        hidden_size.div_ceil(16)
    } else if w2_use_r1 {
        hidden_size.div_ceil(8)
    } else {
        hidden_size.div_ceil(4)
    };

    let plan_params = MoePlanParams {
        num_tokens: num_tokens as u32,
        num_experts: slot_count as u32,
        top_k: top_k as u32,
        hidden_size: hidden_size as u32,
        intermediate_size: intermediate_size as u32,
        w13_groups_x: w13_gx as u32,
        w2_groups_x: w2_gx as u32,
        max_tile_tokens,
    };

    encoder.bind(0, topk_ids_buf);
    encoder.bind(1, &ws.topk_weights);
    encoder.bind(2, &ws.active_experts);
    encoder.bind(3, &ws.expert_offsets);
    encoder.bind(4, &ws.grouped_tokens);
    encoder.bind(5, &ws.grouped_weights);
    encoder.bind(6, &ws.assign_to_grouped);
    encoder.bind(7, &ws.indirect_args);
    encoder.set_bytes(8, plan_params.as_bytes());
    let (plan_kernel, plan_threads) = moe_plan_indirect_gemv_kernel(slot_count);
    encoder.dispatch_threadgroups(plan_kernel, 1, 1, plan_threads)?;

    let w13_align16 = hidden_size.is_multiple_of(32)
        && matches!(
            w13,
            MoeW13Weights::SplitAffine {
                gate_packed,
                up_packed,
                ..
            } if gate_packed.gpu_address().is_multiple_of(16)
                && up_packed.gpu_address().is_multiple_of(16)
        );
    let w2_align16 = intermediate_size.is_multiple_of(64)
        && matches!(
            w2,
            MoeExpertWeights::Affine { packed, .. } if packed.gpu_address().is_multiple_of(16)
        );
    let pad1_flags = (u32::from(w13_align16) << 1) | (u32::from(w2_align16) << 2);

    let exec_params = MoeExecParams {
        num_tokens: num_tokens as u32,
        hidden_size: hidden_size as u32,
        intermediate_size: intermediate_size as u32,
        act_kind,
        gate_softcap: gate_sc,
        up_softcap: up_sc,
        shared_slot: 0,
        flags: pad1_flags,
    };

    match w13 {
        MoeW13Weights::Interleaved(MoeExpertWeights::Affine {
            bits,
            packed,
            scales,
            biases,
        }) => {
            let kname = if num_tokens == 1 {
                match bits {
                    4 => "moe_gemv_w13_situ_q4_r1",
                    5 => "moe_gemv_w13_situ_q5_r1",
                    6 => "moe_gemv_w13_situ_q6_r1",
                    8 => "moe_gemv_w13_situ_q8_r1",
                    _ => return Err(GpuError::Encode("invalid w13 bits".into())),
                }
            } else if num_tokens <= 8 || chunk_r8 {
                match bits {
                    4 => "moe_gemv_w13_situ_q4_r8",
                    5 => "moe_gemv_w13_situ_q5_r8",
                    6 => "moe_gemv_w13_situ_q6_r8",
                    8 => "moe_gemv_w13_situ_q8_r8",
                    _ => return Err(GpuError::Encode("invalid w13 bits".into())),
                }
            } else {
                match bits {
                    4 if both_q4_fast => MOE_GEMV_W13_SITU_Q4_C2_R16_KERNEL,
                    4 => "moe_gemv_w13_situ_q4",
                    5 => "moe_gemv_w13_situ_q5",
                    6 => "moe_gemv_w13_situ_q6",
                    8 => "moe_gemv_w13_situ_q8",
                    _ => return Err(GpuError::Encode("invalid w13 bits".into())),
                }
            };
            encoder.bind(0, x);
            encoder.bind(1, packed);
            encoder.bind(2, scales);
            encoder.bind(3, biases);
            encoder.bind(4, &ws.active_experts);
            encoder.bind(5, &ws.expert_offsets);
            encoder.bind(6, &ws.grouped_tokens);
            encoder.bind(7, &ws.inter_buf);
            encoder.set_bytes(8, exec_params.as_bytes());
            encoder.dispatch_threadgroups_indirect(kname, &ws.indirect_args, 0, 128)?;
        }
        MoeW13Weights::Interleaved(MoeExpertWeights::Bf16 { weight }) => {
            encoder.bind(0, x);
            encoder.bind(1, weight);
            encoder.bind(2, &ws.active_experts);
            encoder.bind(3, &ws.expert_offsets);
            encoder.bind(4, &ws.grouped_tokens);
            encoder.bind(5, &ws.inter_buf);
            encoder.set_bytes(6, exec_params.as_bytes());
            encoder.dispatch_threadgroups_indirect(
                "moe_gemv_w13_situ_bf16",
                &ws.indirect_args,
                0,
                128,
            )?;
        }
        MoeW13Weights::Interleaved(MoeExpertWeights::F32 { weight }) => {
            encoder.bind(0, x);
            encoder.bind(1, weight);
            encoder.bind(2, &ws.active_experts);
            encoder.bind(3, &ws.expert_offsets);
            encoder.bind(4, &ws.grouped_tokens);
            encoder.bind(5, &ws.inter_buf);
            encoder.set_bytes(6, exec_params.as_bytes());
            encoder.dispatch_threadgroups_indirect(
                "moe_gemv_w13_situ_f32",
                &ws.indirect_args,
                0,
                128,
            )?;
        }
        MoeW13Weights::SplitAffine {
            bits,
            gate_packed,
            gate_scales,
            gate_biases,
            up_packed,
            up_scales,
            up_biases,
        } => {
            let kname = if num_tokens == 1 {
                match bits {
                    4 if w13_use_split_q4_p4_r1 => MOE_GEMV_SPLIT_Q4_P4_R1_KERNEL,
                    4 => "moe_gemv_split_gate_up_situ_q4_r1",
                    5 if w13_use_split_q5_p4_r1 => MOE_GEMV_SPLIT_Q5_P4_R1_KERNEL,
                    5 => "moe_gemv_split_gate_up_situ_q5_r1",
                    6 => "moe_gemv_split_gate_up_situ_q6_r1",
                    8 => "moe_gemv_split_gate_up_situ_q8_r1",
                    _ => return Err(GpuError::Encode("invalid w13 bits".into())),
                }
            } else if num_tokens <= 8 || chunk_r8 {
                match bits {
                    4 if w13_use_split_q4_p4_r8 => MOE_GEMV_SPLIT_Q4_P4_R8_KERNEL,
                    4 => "moe_gemv_split_gate_up_situ_q4_r8",
                    5 if w13_use_split_q5_p4_r8 => MOE_GEMV_SPLIT_Q5_P4_R8_KERNEL,
                    5 => "moe_gemv_split_gate_up_situ_q5_r8",
                    6 => "moe_gemv_split_gate_up_situ_q6_r8",
                    8 => "moe_gemv_split_gate_up_situ_q8_r8",
                    _ => return Err(GpuError::Encode("invalid w13 bits".into())),
                }
            } else {
                match bits {
                    4 if both_q4_fast => MOE_GEMV_SPLIT_Q4_C2_R16_KERNEL,
                    4 => "moe_gemv_split_gate_up_situ_q4",
                    5 => "moe_gemv_split_gate_up_situ_q5",
                    6 => "moe_gemv_split_gate_up_situ_q6",
                    8 => "moe_gemv_split_gate_up_situ_q8",
                    _ => return Err(GpuError::Encode("invalid w13 bits".into())),
                }
            };
            encoder.bind(0, x);
            encoder.bind(1, gate_packed);
            encoder.bind(2, gate_scales);
            encoder.bind(3, gate_biases);
            encoder.bind(4, up_packed);
            encoder.bind(5, up_scales);
            encoder.bind(6, up_biases);
            encoder.bind(7, &ws.active_experts);
            encoder.bind(8, &ws.expert_offsets);
            encoder.bind(9, &ws.grouped_tokens);
            encoder.bind(10, &ws.inter_buf);
            encoder.set_bytes(11, exec_params.as_bytes());
            encoder.dispatch_threadgroups_indirect(kname, &ws.indirect_args, 0, 128)?;
        }
        MoeW13Weights::SplitBf16 { gate, up } => {
            encoder.bind(0, x);
            encoder.bind(1, gate);
            encoder.bind(2, up);
            encoder.bind(3, &ws.active_experts);
            encoder.bind(4, &ws.expert_offsets);
            encoder.bind(5, &ws.grouped_tokens);
            encoder.bind(6, &ws.inter_buf);
            encoder.set_bytes(7, exec_params.as_bytes());
            encoder.dispatch_threadgroups_indirect(
                "moe_gemv_split_gate_up_situ_bf16",
                &ws.indirect_args,
                0,
                128,
            )?;
        }
        MoeW13Weights::SplitF32 { gate, up } => {
            encoder.bind(0, x);
            encoder.bind(1, gate);
            encoder.bind(2, up);
            encoder.bind(3, &ws.active_experts);
            encoder.bind(4, &ws.expert_offsets);
            encoder.bind(5, &ws.grouped_tokens);
            encoder.bind(6, &ws.inter_buf);
            encoder.set_bytes(7, exec_params.as_bytes());
            encoder.dispatch_threadgroups_indirect(
                "moe_gemv_split_gate_up_situ_f32",
                &ws.indirect_args,
                0,
                128,
            )?;
        }
        MoeW13Weights::Single(_) | MoeW13Weights::Interleaved(MoeExpertWeights::Mxfp4 { .. }) => {
            return Err(GpuError::Encode(
                "Single/MXFP4 MoE GEMV requires the single-matrix MXFP4 or Q3G64 MoE encoders"
                    .into(),
            ));
        }
    }

    match w2 {
        MoeExpertWeights::Affine {
            bits,
            packed,
            scales,
            biases,
        } => {
            let kname = if use_q4_w2_qw_p4_r1 {
                MOE_GEMV_W2_Q4_QW_P4_BF16_R1_KERNEL
            } else if use_q4_w2_qw_p4_r8 {
                MOE_GEMV_W2_Q4_QW_P4_BF16_R8_KERNEL
            } else if use_q5_w2_qw_p4_r1 {
                MOE_GEMV_W2_Q5_QW_P4_BF16_R1_KERNEL
            } else if use_q5_w2_qw_p4_r8 {
                MOE_GEMV_W2_Q5_QW_P4_BF16_R8_KERNEL
            } else if w2_aligned {
                if num_tokens == 1 {
                    match bits {
                        4 if both_q4_fast => MOE_GEMV_W2_Q4_HW2_BF16_R1_KERNEL,
                        4 => "moe_gemv_w2_q4_r1",
                        5 => "moe_gemv_w2_q5_r1",
                        6 => "moe_gemv_w2_q6_r1",
                        8 => "moe_gemv_w2_q8_r1",
                        _ => return Err(GpuError::Encode("invalid w2 bits".into())),
                    }
                } else if num_tokens <= 8 || chunk_r8 {
                    match bits {
                        4 if use_q4_w2_qw_r8 => MOE_GEMV_W2_Q4_QW_BF16_R8_KERNEL,
                        4 if both_q4_fast => MOE_GEMV_W2_Q4_HW2_BF16_R8_KERNEL,
                        4 => "moe_gemv_w2_q4_r8",
                        5 => "moe_gemv_w2_q5_r8",
                        6 => "moe_gemv_w2_q6_r8",
                        8 => "moe_gemv_w2_q8_r8",
                        _ => return Err(GpuError::Encode("invalid w2 bits".into())),
                    }
                } else {
                    match bits {
                        4 if both_q4_fast => MOE_GEMV_W2_Q4_HW2_BF16_R16_KERNEL,
                        4 => "moe_gemv_w2_q4",
                        5 => "moe_gemv_w2_q5",
                        6 => "moe_gemv_w2_q6",
                        8 => "moe_gemv_w2_q8",
                        _ => return Err(GpuError::Encode("invalid w2 bits".into())),
                    }
                }
            } else if num_tokens == 1 {
                match bits {
                    4 if both_q4_fast => MOE_GEMV_W2_U8_Q4_HW2_BF16_R1_KERNEL,
                    4 => "moe_gemv_w2_u8_q4_r1",
                    5 => "moe_gemv_w2_u8_q5_r1",
                    6 => "moe_gemv_w2_u8_q6_r1",
                    8 => "moe_gemv_w2_u8_q8_r1",
                    _ => return Err(GpuError::Encode("invalid w2 bits".into())),
                }
            } else if num_tokens <= 8 || chunk_r8 {
                match bits {
                    4 if both_q4_fast => MOE_GEMV_W2_U8_Q4_HW2_BF16_R8_KERNEL,
                    4 => "moe_gemv_w2_u8_q4_r8",
                    5 => "moe_gemv_w2_u8_q5_r8",
                    6 => "moe_gemv_w2_u8_q6_r8",
                    8 => "moe_gemv_w2_u8_q8_r8",
                    _ => return Err(GpuError::Encode("invalid w2 bits".into())),
                }
            } else {
                match bits {
                    4 if both_q4_fast => MOE_GEMV_W2_U8_Q4_HW2_BF16_R16_KERNEL,
                    4 => "moe_gemv_w2_u8_q4",
                    5 => "moe_gemv_w2_u8_q5",
                    6 => "moe_gemv_w2_u8_q6",
                    8 => "moe_gemv_w2_u8_q8",
                    _ => return Err(GpuError::Encode("invalid w2 bits".into())),
                }
            };
            encoder.bind(0, &ws.inter_buf);
            encoder.bind(1, packed);
            encoder.bind(2, scales);
            encoder.bind(3, biases);
            encoder.bind(4, &ws.active_experts);
            encoder.bind(5, &ws.expert_offsets);
            encoder.bind(6, &ws.grouped_weights);
            encoder.bind(7, &ws.expert_y);
            encoder.set_bytes(8, exec_params.as_bytes());
            encoder.dispatch_threadgroups_indirect(kname, &ws.indirect_args, 12, 128)?;
        }
        MoeExpertWeights::Bf16 { weight } => {
            let kname = if w2_aligned {
                "moe_gemv_w2_bf16"
            } else {
                "moe_gemv_w2_u8_bf16"
            };
            encoder.bind(0, &ws.inter_buf);
            encoder.bind(1, weight);
            encoder.bind(2, &ws.active_experts);
            encoder.bind(3, &ws.expert_offsets);
            encoder.bind(4, &ws.grouped_weights);
            encoder.bind(5, &ws.expert_y);
            encoder.set_bytes(6, exec_params.as_bytes());
            encoder.dispatch_threadgroups_indirect(kname, &ws.indirect_args, 12, 128)?;
        }
        MoeExpertWeights::F32 { weight } => {
            let kname = if w2_aligned {
                "moe_gemv_w2_f32"
            } else {
                "moe_gemv_w2_u8_f32"
            };
            encoder.bind(0, &ws.inter_buf);
            encoder.bind(1, weight);
            encoder.bind(2, &ws.active_experts);
            encoder.bind(3, &ws.expert_offsets);
            encoder.bind(4, &ws.grouped_weights);
            encoder.bind(5, &ws.expert_y);
            encoder.set_bytes(6, exec_params.as_bytes());
            encoder.dispatch_threadgroups_indirect(kname, &ws.indirect_args, 12, 128)?;
        }
        MoeExpertWeights::Mxfp4 { .. } => {
            return Err(GpuError::Encode(
                "MXFP4 MoE w2 wave GEMV requires encode_moe_mxfp4_single_indirect_gemv".into(),
            ));
        }
    }

    Ok(use_bf16_expert_y)
}

/// Encode one partial wave of 3-Bucket (`{64, 32, 16}`) HMMA / `FP32` Grouped MoE GEMM, bounding
/// `moe_grouped_f32_*` to `0..wave_assign` without running final combine, returning `expert_y_bf16`.
#[allow(clippy::too_many_arguments)]
pub fn encode_moe_bucketed_gemm_wave(
    encoder: &Encoder<'_>,
    topk_ids_buf: &Buffer,
    x: &Buffer,
    w13: MoeExpertWeights<'_>,
    w2: MoeExpertWeights<'_>,
    ws: &MoeGroupedWorkspace,
    num_tokens: usize,
    slot_count: usize,
    top_k: usize,
    wave_assign: usize,
    hidden_size: usize,
    intermediate_size: usize,
    activation: MoeActivationKind,
) -> Result<bool, GpuError> {
    encode_moe_bucketed_gemm_w13_wave(
        encoder,
        topk_ids_buf,
        x,
        MoeW13Weights::Interleaved(w13),
        w2,
        ws,
        num_tokens,
        slot_count,
        top_k,
        wave_assign,
        hidden_size,
        intermediate_size,
        activation,
    )
}

/// Like [`encode_moe_bucketed_gemm_wave`], accepting either interleaved or zero-copy
/// native split `gate`/`up` [`MoeW13Weights`] and arbitrary-alignment `w2` weights.
#[allow(clippy::too_many_arguments)]
pub fn encode_moe_bucketed_gemm_w13_wave(
    encoder: &Encoder<'_>,
    topk_ids_buf: &Buffer,
    x: &Buffer,
    w13: MoeW13Weights<'_>,
    w2: MoeExpertWeights<'_>,
    ws: &MoeGroupedWorkspace,
    num_tokens: usize,
    slot_count: usize,
    top_k: usize,
    wave_assign: usize,
    hidden_size: usize,
    intermediate_size: usize,
    activation: MoeActivationKind,
) -> Result<bool, GpuError> {
    if let (
        MoeW13Weights::Single(MoeExpertWeights::Mxfp4 {
            packed: w1_packed,
            scales: w1_scales,
        }),
        MoeExpertWeights::Mxfp4 {
            packed: w2_packed,
            scales: w2_scales,
        },
    ) = (w13, w2)
    {
        super::mxfp4::encode_moe_mxfp4_single_bucketed_mma_wave(
            encoder,
            topk_ids_buf,
            x,
            w1_packed,
            w1_scales,
            w2_packed,
            w2_scales,
            ws,
            num_tokens,
            slot_count,
            top_k,
            wave_assign,
            hidden_size,
            intermediate_size,
            activation,
        )?;
        return Ok(false);
    }
    let is_f32_dense = w13.is_f32() || matches!(w2, MoeExpertWeights::F32 { .. });
    if is_f32_dense && !(w13.is_f32() && matches!(w2, MoeExpertWeights::F32 { .. })) {
        return Err(GpuError::Encode(
            "F32 MoE expert mode requires both w13 and w2 in F32".into(),
        ));
    }
    validate_moe_wave_workspace(
        topk_ids_buf,
        ws,
        num_tokens,
        slot_count,
        top_k,
        wave_assign,
        hidden_size,
        intermediate_size,
        if is_f32_dense { 4 } else { 2 },
        false,
        true,
        "encode_moe_bucketed_gemm_w13_wave",
    )?;
    check_buf_bytes(
        x,
        checked_f32_bytes(num_tokens, hidden_size, "MoE GEMM wave x")?,
        "MoE GEMM wave x",
    )?;
    if !is_f32_dense {
        check_buf_bytes(
            &ws.x_half,
            checked_f16_bytes(num_tokens, hidden_size, "MoE GEMM wave x_half")?,
            "MoE GEMM wave x_half",
        )?;
    }
    validate_moe_w13_weights(
        w13,
        slot_count,
        intermediate_size,
        hidden_size,
        true,
        "MoE wave w13",
    )?;
    validate_moe_weights_common(
        w2,
        slot_count,
        hidden_size,
        intermediate_size,
        true,
        "MoE wave w2",
    )?;
    let (act_kind, gate_sc, up_sc) = activation_raw(activation)?;

    if wave_assign == 0 {
        return Ok(false);
    }

    let w13_gx = (2 * intermediate_size).div_ceil(64);
    let w2_gx = hidden_size.div_ceil(64);

    let plan_params = MoePlanParams {
        num_tokens: num_tokens as u32,
        num_experts: slot_count as u32,
        top_k: top_k as u32,
        hidden_size: hidden_size as u32,
        intermediate_size: intermediate_size as u32,
        w13_groups_x: w13_gx as u32,
        w2_groups_x: w2_gx as u32,
        max_tile_tokens: 0,
    };

    encoder.bind(0, topk_ids_buf);
    encoder.bind(1, &ws.expert_counts);
    encoder.set_bytes(2, plan_params.as_bytes());
    encoder.dispatch_threadgroups(MOE_HIST_EXPERTS_KERNEL, slot_count, 1, 128)?;

    encoder.bind(0, &ws.expert_counts);
    encoder.bind(1, &ws.expert_offsets);
    encoder.bind(2, &ws.tiles_64);
    encoder.bind(3, &ws.tiles_32);
    encoder.bind(4, &ws.tiles_16);
    encoder.bind(5, &ws.indirect_args);
    encoder.set_bytes(6, plan_params.as_bytes());
    let (scan_kernel, scan_threads) = moe_scan_3b_kernel(slot_count);
    encoder.dispatch_threadgroups(scan_kernel, 1, 1, scan_threads)?;

    encoder.bind(0, topk_ids_buf);
    encoder.bind(1, &ws.topk_weights);
    encoder.bind(2, &ws.expert_offsets);
    encoder.bind(3, &ws.grouped_tokens);
    encoder.bind(4, &ws.grouped_weights);
    encoder.bind(5, &ws.assign_to_grouped);
    encoder.set_bytes(6, plan_params.as_bytes());
    encoder.dispatch_threadgroups(MOE_PLACE_TOKENS_KERNEL, slot_count, 1, 32)?;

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

    let w2_aligned = w2_is_aligned(w2);
    if is_f32_dense {
        let MoeExpertWeights::F32 { weight: w2_b } = w2 else {
            unreachable!("checked above");
        };
        match w13 {
            MoeW13Weights::Interleaved(MoeExpertWeights::F32 { weight: w13_b }) => {
                encoder.bind(0, x);
                encoder.bind(1, w13_b);
                encoder.bind(2, &ws.expert_offsets);
                encoder.bind(3, &ws.grouped_tokens);
                encoder.bind(4, &ws.inter_buf);
                encoder.set_bytes(5, plan_params.as_bytes());
                encoder.set_bytes(6, exec_params.as_bytes());
                encoder.dispatch(
                    "moe_grouped_f32_w13_situ",
                    intermediate_size,
                    wave_assign,
                    1,
                )?;
            }
            MoeW13Weights::SplitF32 { gate, up } => {
                encoder.bind(0, x);
                encoder.bind(1, gate);
                encoder.bind(2, up);
                encoder.bind(3, &ws.expert_offsets);
                encoder.bind(4, &ws.grouped_tokens);
                encoder.bind(5, &ws.inter_buf);
                encoder.set_bytes(6, plan_params.as_bytes());
                encoder.set_bytes(7, exec_params.as_bytes());
                encoder.dispatch(
                    "moe_grouped_f32_split_gate_up_situ",
                    intermediate_size,
                    wave_assign,
                    1,
                )?;
            }
            _ => unreachable!("checked above"),
        }

        encoder.bind(0, &ws.inter_buf);
        encoder.bind(1, w2_b);
        encoder.bind(2, &ws.expert_offsets);
        encoder.bind(3, &ws.grouped_weights);
        encoder.bind(4, &ws.expert_y);
        encoder.set_bytes(5, plan_params.as_bytes());
        encoder.set_bytes(6, exec_params.as_bytes());
        let w2_f32_kernel = if w2_aligned {
            "moe_grouped_f32_w2"
        } else {
            "moe_grouped_f32_w2_u8"
        };
        encoder.dispatch(w2_f32_kernel, hidden_size, wave_assign, 1)?;
    } else {
        let x_elems = num_tokens * hidden_size;
        encoder.bind(0, x);
        encoder.bind(1, &ws.x_half);
        encoder.set_u32(2, x_elems as u32);
        encoder.dispatch_1d("moe_f32_to_f16_sat", x_elems.div_ceil(4))?;

        let tile_bufs = [&ws.tiles_64, &ws.tiles_32, &ws.tiles_16];
        match w13 {
            MoeW13Weights::Interleaved(MoeExpertWeights::Affine {
                bits,
                packed,
                scales,
                biases,
            }) => {
                let kernels: [&'static str; 3] = match bits {
                    4 => [
                        "moe_gemm_w13_situ_q4_m64",
                        "moe_gemm_w13_situ_q4_m32",
                        "moe_gemm_w13_situ_q4_m16",
                    ],
                    5 => [
                        "moe_gemm_w13_situ_q5_m64",
                        "moe_gemm_w13_situ_q5_m32",
                        "moe_gemm_w13_situ_q5_m16",
                    ],
                    6 => [
                        "moe_gemm_w13_situ_q6_m64",
                        "moe_gemm_w13_situ_q6_m32",
                        "moe_gemm_w13_situ_q6_m16",
                    ],
                    8 => [
                        "moe_gemm_w13_situ_q8_m64",
                        "moe_gemm_w13_situ_q8_m32",
                        "moe_gemm_w13_situ_q8_m16",
                    ],
                    _ => return Err(GpuError::Encode("invalid w13 bits".into())),
                };
                for (b_idx, &kname) in kernels.iter().enumerate() {
                    encoder.bind(0, &ws.x_half);
                    encoder.bind(1, packed);
                    encoder.bind(2, scales);
                    encoder.bind(3, biases);
                    encoder.bind(4, tile_bufs[b_idx]);
                    encoder.bind(5, &ws.grouped_tokens);
                    encoder.bind(6, &ws.inter_buf);
                    encoder.set_bytes(7, exec_params.as_bytes());
                    encoder.dispatch_threadgroups_indirect(
                        kname,
                        &ws.indirect_args,
                        b_idx * 12,
                        128,
                    )?;
                }
            }
            MoeW13Weights::Interleaved(MoeExpertWeights::Bf16 { weight }) => {
                let kernels = [
                    "moe_gemm_w13_situ_bf16_m64",
                    "moe_gemm_w13_situ_bf16_m32",
                    "moe_gemm_w13_situ_bf16_m16",
                ];
                for (b_idx, &kname) in kernels.iter().enumerate() {
                    encoder.bind(0, &ws.x_half);
                    encoder.bind(1, weight);
                    encoder.bind(2, tile_bufs[b_idx]);
                    encoder.bind(3, &ws.grouped_tokens);
                    encoder.bind(4, &ws.inter_buf);
                    encoder.set_bytes(5, exec_params.as_bytes());
                    encoder.dispatch_threadgroups_indirect(
                        kname,
                        &ws.indirect_args,
                        b_idx * 12,
                        128,
                    )?;
                }
            }
            MoeW13Weights::SplitAffine {
                bits,
                gate_packed,
                gate_scales,
                gate_biases,
                up_packed,
                up_scales,
                up_biases,
            } => {
                let kernels: [&'static str; 3] = match bits {
                    4 => [
                        "moe_gemm_split_gate_up_situ_q4_m64",
                        "moe_gemm_split_gate_up_situ_q4_m32",
                        "moe_gemm_split_gate_up_situ_q4_m16",
                    ],
                    5 => [
                        "moe_gemm_split_gate_up_situ_q5_m64",
                        "moe_gemm_split_gate_up_situ_q5_m32",
                        "moe_gemm_split_gate_up_situ_q5_m16",
                    ],
                    6 => [
                        "moe_gemm_split_gate_up_situ_q6_m64",
                        "moe_gemm_split_gate_up_situ_q6_m32",
                        "moe_gemm_split_gate_up_situ_q6_m16",
                    ],
                    8 => [
                        "moe_gemm_split_gate_up_situ_q8_m64",
                        "moe_gemm_split_gate_up_situ_q8_m32",
                        "moe_gemm_split_gate_up_situ_q8_m16",
                    ],
                    _ => return Err(GpuError::Encode("invalid w13 bits".into())),
                };
                for (b_idx, &kname) in kernels.iter().enumerate() {
                    encoder.bind(0, &ws.x_half);
                    encoder.bind(1, gate_packed);
                    encoder.bind(2, gate_scales);
                    encoder.bind(3, gate_biases);
                    encoder.bind(4, up_packed);
                    encoder.bind(5, up_scales);
                    encoder.bind(6, up_biases);
                    encoder.bind(7, tile_bufs[b_idx]);
                    encoder.bind(8, &ws.grouped_tokens);
                    encoder.bind(9, &ws.inter_buf);
                    encoder.set_bytes(10, exec_params.as_bytes());
                    encoder.dispatch_threadgroups_indirect(
                        kname,
                        &ws.indirect_args,
                        b_idx * 12,
                        128,
                    )?;
                }
            }
            MoeW13Weights::SplitBf16 { gate, up } => {
                let kernels = [
                    "moe_gemm_split_gate_up_situ_bf16_m64",
                    "moe_gemm_split_gate_up_situ_bf16_m32",
                    "moe_gemm_split_gate_up_situ_bf16_m16",
                ];
                for (b_idx, &kname) in kernels.iter().enumerate() {
                    encoder.bind(0, &ws.x_half);
                    encoder.bind(1, gate);
                    encoder.bind(2, up);
                    encoder.bind(3, tile_bufs[b_idx]);
                    encoder.bind(4, &ws.grouped_tokens);
                    encoder.bind(5, &ws.inter_buf);
                    encoder.set_bytes(6, exec_params.as_bytes());
                    encoder.dispatch_threadgroups_indirect(
                        kname,
                        &ws.indirect_args,
                        b_idx * 12,
                        128,
                    )?;
                }
            }
            MoeW13Weights::Interleaved(MoeExpertWeights::F32 { .. })
            | MoeW13Weights::SplitF32 { .. } => unreachable!(),
            MoeW13Weights::Single(_)
            | MoeW13Weights::Interleaved(MoeExpertWeights::Mxfp4 { .. }) => {
                return Err(GpuError::Encode(
                    "Single/MXFP4 MoE GEMM requires encode_moe_mxfp4_single_bucketed_mma".into(),
                ));
            }
        }

        match w2 {
            MoeExpertWeights::Affine {
                bits,
                packed,
                scales,
                biases,
            } => {
                let kernels: [&'static str; 3] = if w2_aligned {
                    match bits {
                        4 => [
                            "moe_gemm_w2_q4_m64",
                            "moe_gemm_w2_q4_m32",
                            "moe_gemm_w2_q4_m16",
                        ],
                        5 => [
                            "moe_gemm_w2_q5_m64",
                            "moe_gemm_w2_q5_m32",
                            "moe_gemm_w2_q5_m16",
                        ],
                        6 => [
                            "moe_gemm_w2_q6_m64",
                            "moe_gemm_w2_q6_m32",
                            "moe_gemm_w2_q6_m16",
                        ],
                        8 => [
                            "moe_gemm_w2_q8_m64",
                            "moe_gemm_w2_q8_m32",
                            "moe_gemm_w2_q8_m16",
                        ],
                        _ => return Err(GpuError::Encode("invalid w2 bits".into())),
                    }
                } else {
                    match bits {
                        4 => [
                            "moe_gemm_w2_u8_q4_m64",
                            "moe_gemm_w2_u8_q4_m32",
                            "moe_gemm_w2_u8_q4_m16",
                        ],
                        5 => [
                            "moe_gemm_w2_u8_q5_m64",
                            "moe_gemm_w2_u8_q5_m32",
                            "moe_gemm_w2_u8_q5_m16",
                        ],
                        6 => [
                            "moe_gemm_w2_u8_q6_m64",
                            "moe_gemm_w2_u8_q6_m32",
                            "moe_gemm_w2_u8_q6_m16",
                        ],
                        8 => [
                            "moe_gemm_w2_u8_q8_m64",
                            "moe_gemm_w2_u8_q8_m32",
                            "moe_gemm_w2_u8_q8_m16",
                        ],
                        _ => return Err(GpuError::Encode("invalid w2 bits".into())),
                    }
                };
                for (b_idx, &kname) in kernels.iter().enumerate() {
                    encoder.bind(0, &ws.inter_buf);
                    encoder.bind(1, packed);
                    encoder.bind(2, scales);
                    encoder.bind(3, biases);
                    encoder.bind(4, tile_bufs[b_idx]);
                    encoder.bind(5, &ws.grouped_weights);
                    encoder.bind(6, &ws.expert_y);
                    encoder.set_bytes(7, exec_params.as_bytes());
                    encoder.dispatch_threadgroups_indirect(
                        kname,
                        &ws.indirect_args,
                        36 + b_idx * 12,
                        128,
                    )?;
                }
            }
            MoeExpertWeights::Bf16 { weight } => {
                let kernels = if w2_aligned {
                    [
                        "moe_gemm_w2_bf16_m64",
                        "moe_gemm_w2_bf16_m32",
                        "moe_gemm_w2_bf16_m16",
                    ]
                } else {
                    [
                        "moe_gemm_w2_u8_bf16_m64",
                        "moe_gemm_w2_u8_bf16_m32",
                        "moe_gemm_w2_u8_bf16_m16",
                    ]
                };
                for (b_idx, &kname) in kernels.iter().enumerate() {
                    encoder.bind(0, &ws.inter_buf);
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
            MoeExpertWeights::F32 { .. } => unreachable!(),
            MoeExpertWeights::Mxfp4 { .. } => {
                return Err(GpuError::Encode(
                    "MXFP4 MoE w2 wave GEMM requires encode_moe_mxfp4_single_bucketed_mma".into(),
                ));
            }
        }
    }

    Ok(false)
}

/// Encode one partial wave of Apple10 Metal 4 `FP16`-activation 4-Bucket (`{128, 64, 32, 16}`)
/// Grouped MoE GEMM, bounding `moe_gather_x_half_*` to `0..wave_assign` without running final
/// combine, returning `expert_y_bf16`.
#[allow(clippy::too_many_arguments)]
pub fn encode_moe_bucketed_gemm_tensor_with_x_half_act_wave(
    encoder: &Encoder<'_>,
    topk_ids_buf: &Buffer,
    x: &Buffer,
    x_pre_half_act: Option<super::activation::RawF16Act>,
    w13: MoeExpertWeights<'_>,
    w2: MoeExpertWeights<'_>,
    ws: &MoeGroupedWorkspace,
    scratch: &MoeTensorPrefillScratch,
    num_tokens: usize,
    slot_count: usize,
    top_k: usize,
    wave_assign: usize,
    hidden_size: usize,
    intermediate_size: usize,
    activation: MoeActivationKind,
) -> Result<bool, GpuError> {
    encode_moe_bucketed_gemm_tensor_w13_with_x_half_act_wave(
        encoder,
        topk_ids_buf,
        x,
        x_pre_half_act,
        MoeW13Weights::Interleaved(w13),
        w2,
        ws,
        scratch,
        num_tokens,
        slot_count,
        top_k,
        wave_assign,
        hidden_size,
        intermediate_size,
        activation,
    )
}

/// Like [`encode_moe_bucketed_gemm_tensor_with_x_half_act_wave`], accepting either interleaved
/// or zero-copy native split `gate`/`up` [`MoeW13Weights`] and arbitrary-alignment `w2` weights.
#[allow(clippy::too_many_arguments)]
pub fn encode_moe_bucketed_gemm_tensor_w13_with_x_half_act_wave(
    encoder: &Encoder<'_>,
    topk_ids_buf: &Buffer,
    x: &Buffer,
    x_pre_half_act: Option<super::activation::RawF16Act>,
    w13: MoeW13Weights<'_>,
    w2: MoeExpertWeights<'_>,
    ws: &MoeGroupedWorkspace,
    scratch: &MoeTensorPrefillScratch,
    num_tokens: usize,
    slot_count: usize,
    top_k: usize,
    wave_assign: usize,
    hidden_size: usize,
    intermediate_size: usize,
    activation: MoeActivationKind,
) -> Result<bool, GpuError> {
    let x_pre_half = validate_x_pre_half_act(
        x_pre_half_act.as_ref(),
        num_tokens,
        hidden_size,
        "MoE tensor GEMM wave",
    )?;
    encode_moe_bucketed_gemm_tensor_w13_wave_inner(
        encoder,
        topk_ids_buf,
        x,
        x_pre_half,
        w13,
        w2,
        ws,
        scratch,
        num_tokens,
        slot_count,
        top_k,
        wave_assign,
        hidden_size,
        intermediate_size,
        activation,
        MoeTensorDispatchOptions::default(),
    )
}

/// Like [`encode_moe_bucketed_gemm_tensor_w13_with_x_half_act_wave`], applying explicit
/// [`MoeTensorDispatchOptions`] so multi-wave streamed pools select the exact same
/// `m128` / `only_m16` tile schedule as `FullResident` regardless of `slot_count` or
/// wave composition.
#[allow(clippy::too_many_arguments)]
pub fn encode_moe_bucketed_gemm_tensor_w13_wave_with_options(
    encoder: &Encoder<'_>,
    topk_ids_buf: &Buffer,
    x: &Buffer,
    x_pre_half_act: Option<super::activation::RawF16Act>,
    w13: MoeW13Weights<'_>,
    w2: MoeExpertWeights<'_>,
    ws: &MoeGroupedWorkspace,
    scratch: &MoeTensorPrefillScratch,
    num_tokens: usize,
    slot_count: usize,
    top_k: usize,
    wave_assign: usize,
    hidden_size: usize,
    intermediate_size: usize,
    activation: MoeActivationKind,
    options: MoeTensorDispatchOptions<'_>,
) -> Result<bool, GpuError> {
    let x_pre_half = validate_x_pre_half_act(
        x_pre_half_act.as_ref(),
        num_tokens,
        hidden_size,
        "MoE tensor GEMM wave",
    )?;
    encode_moe_bucketed_gemm_tensor_w13_wave_inner(
        encoder,
        topk_ids_buf,
        x,
        x_pre_half,
        w13,
        w2,
        ws,
        scratch,
        num_tokens,
        slot_count,
        top_k,
        wave_assign,
        hidden_size,
        intermediate_size,
        activation,
        options,
    )
}

/// Interleaved-`w13` convenience wrapper over [`encode_moe_bucketed_gemm_tensor_w13_wave_with_options`].
#[allow(clippy::too_many_arguments)]
pub fn encode_moe_bucketed_gemm_tensor_wave_with_options(
    encoder: &Encoder<'_>,
    topk_ids_buf: &Buffer,
    x: &Buffer,
    x_pre_half_act: Option<super::activation::RawF16Act>,
    w13: MoeExpertWeights<'_>,
    w2: MoeExpertWeights<'_>,
    ws: &MoeGroupedWorkspace,
    scratch: &MoeTensorPrefillScratch,
    num_tokens: usize,
    slot_count: usize,
    top_k: usize,
    wave_assign: usize,
    hidden_size: usize,
    intermediate_size: usize,
    activation: MoeActivationKind,
    options: MoeTensorDispatchOptions<'_>,
) -> Result<bool, GpuError> {
    encode_moe_bucketed_gemm_tensor_w13_wave_with_options(
        encoder,
        topk_ids_buf,
        x,
        x_pre_half_act,
        MoeW13Weights::Interleaved(w13),
        w2,
        ws,
        scratch,
        num_tokens,
        slot_count,
        top_k,
        wave_assign,
        hidden_size,
        intermediate_size,
        activation,
        options,
    )
}

#[allow(clippy::too_many_arguments)]
fn encode_moe_bucketed_gemm_tensor_w13_wave_inner(
    encoder: &Encoder<'_>,
    topk_ids_buf: &Buffer,
    x: &Buffer,
    x_pre_half: Option<&Buffer>,
    w13: MoeW13Weights<'_>,
    w2: MoeExpertWeights<'_>,
    ws: &MoeGroupedWorkspace,
    scratch: &MoeTensorPrefillScratch,
    num_tokens: usize,
    slot_count: usize,
    top_k: usize,
    wave_assign: usize,
    hidden_size: usize,
    intermediate_size: usize,
    activation: MoeActivationKind,
    options: MoeTensorDispatchOptions<'_>,
) -> Result<bool, GpuError> {
    if let (
        MoeW13Weights::Single(MoeExpertWeights::Mxfp4 {
            packed: w1_packed,
            scales: w1_scales,
        }),
        MoeExpertWeights::Mxfp4 {
            packed: w2_packed,
            scales: w2_scales,
        },
    ) = (w13, w2)
    {
        super::mxfp4::encode_moe_mxfp4_single_bucketed_tensor_wave(
            encoder,
            topk_ids_buf,
            x,
            w1_packed,
            w1_scales,
            w2_packed,
            w2_scales,
            ws,
            scratch,
            num_tokens,
            slot_count,
            top_k,
            wave_assign,
            hidden_size,
            intermediate_size,
            activation,
        )?;
        return Ok(false);
    }
    let both_q4 = w13.is_q4() && matches!(w2, MoeExpertWeights::Affine { bits: 4, .. });
    let w2_aligned = w2_is_aligned(w2);
    let total_assign = validate_moe_wave_workspace(
        topk_ids_buf,
        ws,
        num_tokens,
        slot_count,
        top_k,
        wave_assign,
        hidden_size,
        intermediate_size,
        2,
        both_q4,
        true,
        "encode_moe_bucketed_gemm_tensor_w13_wave",
    )?;
    if total_assign > scratch.max_assign()
        || hidden_size != scratch.hidden_size()
        || intermediate_size > scratch.max_inter_cols()
    {
        return Err(GpuError::Encode(
            "MoeTensorPrefillScratch incompatible with MoE tensor GEMM wave shape".into(),
        ));
    }
    check_buf_bytes(
        x,
        checked_f32_bytes(num_tokens, hidden_size, "MoE tensor GEMM wave x")?,
        "MoE tensor GEMM wave x",
    )?;
    if let Some(xh) = x_pre_half {
        check_buf_bytes(
            xh,
            checked_f16_bytes(num_tokens, hidden_size, "MoE tensor GEMM wave x_pre_half")?,
            "MoE tensor GEMM wave x_pre_half",
        )?;
    }
    validate_moe_w13_weights(
        w13,
        slot_count,
        intermediate_size,
        hidden_size,
        false,
        "MoE wave w13",
    )?;
    validate_moe_weights_common(
        w2,
        slot_count,
        hidden_size,
        intermediate_size,
        false,
        "MoE wave w2",
    )?;
    let (act_kind, gate_sc, up_sc) = activation_raw(activation)?;

    if wave_assign == 0 {
        return Ok(both_q4);
    }

    let w13_gx = (2 * intermediate_size).div_ceil(64);
    let w2_gx = hidden_size.div_ceil(64);
    let logical_experts = options.logical_num_experts.unwrap_or(slot_count);
    let default_m128_cut =
        default_moe_q4_fp16_m128_cut(num_tokens, logical_experts, top_k, intermediate_size);
    let m128_cut = if both_q4 { default_m128_cut } else { u32::MAX };
    let max_only_m16_tokens = if options.allow_only_m16_up_to_63 {
        63
    } else {
        32
    };
    let max_m16_tiles_needed = slot_count + wave_assign.div_ceil(16) + 1;
    let only_m16 = both_q4
        && num_tokens <= max_only_m16_tokens
        && slot_count <= MAX_MOE_EXPERTS
        && ws.tiles_16.len() >= max_m16_tiles_needed * 16;
    let m64_cut = if only_m16 && num_tokens > 32 {
        64u32
    } else {
        MOE_TENSOR_M64_CUTOFF
    };
    let use_sk4_m16 =
        both_q4
            && match w13 {
                MoeW13Weights::Interleaved(_) => {
                    encoder.device.pipelines.contains_key(
                        super::relpos_attention_split::MOE_W13_Q4_IDX_TENSOR_SK4_M16_KERNEL,
                    ) && encoder.device.pipelines.contains_key(
                        super::relpos_attention_split::MOE_W13_Q4_TENSOR_SK4_M16_KERNEL,
                    )
                }
                MoeW13Weights::SplitAffine { .. } => {
                    encoder
                        .device
                        .pipelines
                        .contains_key(MOE_SPLIT_Q4_IDX_TENSOR_SK4_M16_KERNEL)
                        && encoder
                            .device
                            .pipelines
                            .contains_key(MOE_SPLIT_Q4_TENSOR_SK4_M16_KERNEL)
                }
                _ => false,
            }
            && if w2_aligned {
                encoder.device.pipelines.contains_key(
                    super::relpos_attention_split::MOE_W2_Q4_TENSOR_BF16_SK4_M16_KERNEL,
                ) && encoder
                    .device
                    .pipelines
                    .contains_key(super::relpos_attention_split::MOE_W2_Q4_TENSOR_SK4_M16_KERNEL)
            } else {
                encoder
                    .device
                    .pipelines
                    .contains_key(MOE_W2_U8_Q4_TENSOR_BF16_SK4_M16_KERNEL)
                    && encoder
                        .device
                        .pipelines
                        .contains_key(MOE_W2_U8_Q4_TENSOR_SK4_M16_KERNEL)
            };
    let w13_split_aligned = w13_split_q4_sk4_r8_is_aligned(w13);
    let max_live_tiles = slot_count.min(wave_assign);
    let chained_counters_buf = options.chained_counters.filter(|buf| {
        moe_chained_r8_counters_bytes(max_live_tiles, hidden_size)
            .is_some_and(|needed| buf.len() >= needed)
    });
    let will_have_indexed_x_half = x_pre_half.is_some()
        || (options.allow_only_m16_up_to_63
            && both_q4
            && num_tokens <= 8
            && encoder.device.pipelines.contains_key("moe_f32_to_f16_sat")
            && ws.x_half.len() >= num_tokens.saturating_mul(hidden_size).saturating_mul(2));
    let use_chained_r8 = both_q4
        && only_m16
        && use_sk4_m16
        && w13_split_aligned
        && w2_aligned
        && (2..=8).contains(&num_tokens)
        && will_have_indexed_x_half
        && hidden_size >= 64
        && hidden_size.is_multiple_of(64)
        && hidden_size / 32 <= MOE_CHAINED_R8_MAX_DOWN_COLS
        && intermediate_size >= 64
        && intermediate_size.is_multiple_of(64)
        && chained_counters_buf.is_some()
        && encoder
            .device
            .pipelines
            .contains_key(MOE_SPLIT_Q4_CHAINED_TENSOR_SK4_R8_KERNEL);
    let plan_w13_gx = if use_chained_r8 {
        (intermediate_size / 16) + (hidden_size / 32)
    } else {
        w13_gx
    };
    let pad0_flags = if use_chained_r8 {
        2u32 | 8u32
    } else {
        u32::from(both_q4) | (u32::from(only_m16) << 1) | (u32::from(use_sk4_m16) << 2)
    };

    let plan_params = MoePlan4bParams {
        num_tokens: num_tokens as u32,
        num_experts: slot_count as u32,
        top_k: top_k as u32,
        hidden_size: hidden_size as u32,
        intermediate_size: intermediate_size as u32,
        w13_groups_x: plan_w13_gx as u32,
        w2_groups_x: w2_gx as u32,
        m128_cut,
        m64_cut,
        w13_m128_groups_x: w13_gx as u32,
        w2_m128_groups_x: w2_gx as u32,
        pad0: pad0_flags,
    };

    if num_tokens <= 128 && slot_count <= MAX_MOE_EXPERTS {
        encoder.bind(0, topk_ids_buf);
        encoder.bind(1, &ws.topk_weights);
        encoder.bind(2, &ws.expert_offsets);
        encoder.bind(3, &ws.grouped_tokens);
        encoder.bind(4, &ws.grouped_weights);
        encoder.bind(5, &ws.assign_to_grouped);
        encoder.bind(6, &scratch.tiles_128);
        encoder.bind(7, &ws.tiles_64);
        encoder.bind(8, &ws.tiles_32);
        encoder.bind(9, &ws.tiles_16);
        encoder.bind(10, &ws.indirect_args);
        encoder.bind(11, &scratch.indirect_args_128);
        encoder.set_bytes(12, plan_params.as_bytes());
        let (small_kernel, small_threads) = moe_plan_4b_small_kernel(slot_count);
        encoder.dispatch_threadgroups(small_kernel, 1, 1, small_threads)?;
    } else {
        let base_plan_params = plan_params.as_plan_params();
        encoder.bind(0, topk_ids_buf);
        encoder.bind(1, &ws.expert_counts);
        encoder.set_bytes(2, base_plan_params.as_bytes());
        encoder.dispatch_threadgroups(MOE_HIST_EXPERTS_KERNEL, slot_count, 1, 128)?;

        encoder.bind(0, &ws.expert_counts);
        encoder.bind(1, &ws.expert_offsets);
        encoder.bind(2, &scratch.tiles_128);
        encoder.bind(3, &ws.tiles_64);
        encoder.bind(4, &ws.tiles_32);
        encoder.bind(5, &ws.tiles_16);
        encoder.bind(6, &ws.indirect_args);
        encoder.bind(7, &scratch.indirect_args_128);
        encoder.set_bytes(8, plan_params.as_bytes());
        let (scan_kernel, scan_threads) = moe_scan_4b_kernel(slot_count);
        encoder.dispatch_threadgroups(scan_kernel, 1, 1, scan_threads)?;

        encoder.bind(0, topk_ids_buf);
        encoder.bind(1, &ws.topk_weights);
        encoder.bind(2, &ws.expert_offsets);
        encoder.bind(3, &ws.grouped_tokens);
        encoder.bind(4, &ws.grouped_weights);
        encoder.bind(5, &ws.assign_to_grouped);
        encoder.set_bytes(6, base_plan_params.as_bytes());
        encoder.dispatch_threadgroups(MOE_PLACE_TOKENS_KERNEL, slot_count, 1, 32)?;
    }

    let can_have_m128 = both_q4 && num_tokens > m128_cut as usize;
    let can_have_m64 = num_tokens > m64_cut as usize;
    let can_have_m32 = !only_m16 && m64_cut > 16 && num_tokens > 16;
    let first_bucket = if can_have_m64 {
        0usize
    } else if can_have_m32 {
        1usize
    } else {
        2usize
    };
    let bucket_end = 3usize;
    let pad_rows = if can_have_m128 {
        MOE_TENSOR_PAD_ROWS
    } else if can_have_m64 {
        64
    } else if can_have_m32 {
        32
    } else {
        16
    };
    let dispatch_rows = wave_assign + pad_rows;
    check_buf_bytes(
        &scratch.x_grouped_half,
        checked_f16_bytes(
            wave_assign + MOE_TENSOR_PAD_ROWS,
            hidden_size,
            "x_grouped_half",
        )?,
        "x_grouped_half",
    )?;
    let (idx_m32_kernel, idx_m16_kernel) = match w13 {
        MoeW13Weights::SplitAffine { bits: 4, .. } => (
            MOE_SPLIT_Q4_IDX_TENSOR_M32_KERNEL,
            MOE_SPLIT_Q4_IDX_TENSOR_M16_KERNEL,
        ),
        _ => (
            MOE_W13_Q4_IDX_TENSOR_M32_KERNEL,
            MOE_W13_Q4_IDX_TENSOR_M16_KERNEL,
        ),
    };
    let mut effective_x_pre_half = x_pre_half;
    let mut converted_x_pre_half = false;
    if (options.allow_only_m16_up_to_63 || use_chained_r8)
        && effective_x_pre_half.is_none()
        && both_q4
        && !can_have_m64
        && encoder.device.pipelines.contains_key("moe_f32_to_f16_sat")
        && (use_chained_r8
            || (encoder.device.pipelines.contains_key(idx_m32_kernel)
                && encoder.device.pipelines.contains_key(idx_m16_kernel)))
    {
        let need_xh = checked_f16_bytes(num_tokens, hidden_size, "MoE ws.x_half")?;
        if ws.x_half.len() >= need_xh {
            let x_elems = num_tokens * hidden_size;
            encoder.bind(0, x);
            encoder.bind(1, &ws.x_half);
            encoder.set_u32(2, x_elems as u32);
            encoder.dispatch_1d("moe_f32_to_f16_sat", x_elems.div_ceil(4))?;
            effective_x_pre_half = Some(&ws.x_half);
            converted_x_pre_half = true;
        }
    }
    let use_indexed_w13_q4 = both_q4
        && !can_have_m64
        && effective_x_pre_half.is_some()
        && (use_chained_r8
            || (encoder.device.pipelines.contains_key(idx_m32_kernel)
                && encoder.device.pipelines.contains_key(idx_m16_kernel)));
    if use_indexed_w13_q4 {
        if converted_x_pre_half {
            encoder.memory_barrier_buffers();
        }
    } else if let Some(xh) = effective_x_pre_half.filter(|_| {
        encoder
            .device
            .pipelines
            .contains_key(super::relpos_prefill::MOE_GATHER_X_HALF_F16_KERNEL)
    }) {
        encoder.bind(0, xh);
        encoder.bind(1, &ws.grouped_tokens);
        encoder.bind(2, &scratch.x_grouped_half);
        encoder.set_u32x2(3, [wave_assign as u32, hidden_size as u32]);
        if hidden_size.is_multiple_of(4) {
            encoder.dispatch_threadgroups(
                super::relpos_prefill::MOE_GATHER_X_HALF_F16_KERNEL,
                dispatch_rows.div_ceil(4),
                1,
                256,
            )?;
        } else {
            encoder.dispatch_threadgroups(
                super::relpos_prefill::MOE_GATHER_X_HALF_F16_KERNEL,
                hidden_size.div_ceil(super::CONVERT_LANES * 4),
                dispatch_rows,
                super::CONVERT_LANES,
            )?;
        }
    } else {
        encoder.bind(0, x);
        encoder.bind(1, &ws.grouped_tokens);
        encoder.bind(2, &scratch.x_grouped_half);
        encoder.set_u32x2(3, [wave_assign as u32, hidden_size as u32]);
        encoder.dispatch_threadgroups(
            super::relpos_prefill::MOE_GATHER_X_HALF_KERNEL,
            hidden_size.div_ceil(super::CONVERT_LANES * 4),
            dispatch_rows,
            super::CONVERT_LANES,
        )?;
    }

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

    if use_chained_r8 {
        let xh = effective_x_pre_half.expect("checked Some above");
        let counters = chained_counters_buf.expect("checked Some above");
        let (gate_packed, gate_scales, gate_biases, up_packed, up_scales, up_biases) = match w13 {
            MoeW13Weights::SplitAffine {
                bits: 4,
                gate_packed,
                gate_scales,
                gate_biases,
                up_packed,
                up_scales,
                up_biases,
            } => (
                gate_packed,
                gate_scales,
                gate_biases,
                up_packed,
                up_scales,
                up_biases,
            ),
            _ => unreachable!("use_chained_r8 verified SplitAffine Q4"),
        };
        let (w2_packed, w2_scales, w2_biases) = match w2 {
            MoeExpertWeights::Affine {
                bits: 4,
                packed,
                scales,
                biases,
            } => (packed, scales, biases),
            _ => unreachable!("use_chained_r8 verified Affine Q4 w2"),
        };
        let chained_params = MoeChainedExecParams {
            num_tokens: exec_params.num_tokens,
            hidden_size: exec_params.hidden_size,
            intermediate_size: exec_params.intermediate_size,
            act_kind: exec_params.act_kind,
            gate_softcap: exec_params.gate_softcap,
            up_softcap: exec_params.up_softcap,
            polls_plus_one: 0,
            pad1: 0,
        };
        encoder.bind(0, xh);
        encoder.bind(1, gate_packed);
        encoder.bind(2, gate_scales);
        encoder.bind(3, gate_biases);
        encoder.bind(4, up_packed);
        encoder.bind(5, up_scales);
        encoder.bind(6, up_biases);
        encoder.bind(7, w2_packed);
        encoder.bind(8, w2_scales);
        encoder.bind(9, w2_biases);
        encoder.bind(10, &ws.tiles_16);
        encoder.bind(11, &ws.grouped_tokens);
        encoder.bind(12, &ws.grouped_weights);
        encoder.bind(13, &scratch.inter_padded_half);
        encoder.bind(14, &ws.expert_y);
        encoder.bind(15, counters);
        encoder.set_bytes(16, chained_params.as_bytes());
        encoder.dispatch_threadgroups_indirect(
            MOE_SPLIT_Q4_CHAINED_TENSOR_SK4_R8_KERNEL,
            &ws.indirect_args,
            2 * 12,
            128,
        )?;
        encoder.memory_barrier_buffers();
        return Ok(both_q4);
    }

    let tile_bufs = [&ws.tiles_64, &ws.tiles_32, &ws.tiles_16];
    match w13 {
        MoeW13Weights::Interleaved(MoeExpertWeights::Affine {
            bits,
            packed,
            scales,
            biases,
        }) => {
            if use_indexed_w13_q4 {
                let xh = effective_x_pre_half.expect("checked Some above");
                let idx_m16 = if use_sk4_m16 {
                    super::relpos_attention_split::MOE_W13_Q4_IDX_TENSOR_SK4_M16_KERNEL
                } else {
                    MOE_W13_Q4_IDX_TENSOR_M16_KERNEL
                };
                let idx_kernels = [
                    "moe_gemm_w13_situ_q4_tensor_m64",
                    MOE_W13_Q4_IDX_TENSOR_M32_KERNEL,
                    idx_m16,
                ];
                for (b_idx, &kname) in idx_kernels.iter().enumerate().skip(first_bucket) {
                    encoder.bind(0, xh);
                    encoder.bind(1, packed);
                    encoder.bind(2, scales);
                    encoder.bind(3, biases);
                    encoder.bind(4, tile_bufs[b_idx]);
                    encoder.bind(5, &ws.grouped_tokens);
                    encoder.bind(6, &scratch.inter_padded_half);
                    encoder.set_bytes(7, exec_params.as_bytes());
                    encoder.dispatch_threadgroups_indirect(
                        kname,
                        &ws.indirect_args,
                        b_idx * 12,
                        128,
                    )?;
                }
            } else {
                if can_have_m128 {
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
                let q4_w13_m16 = if use_sk4_m16 {
                    super::relpos_attention_split::MOE_W13_Q4_TENSOR_SK4_M16_KERNEL
                } else {
                    "moe_gemm_w13_situ_q4_tensor_m16"
                };
                let kernels: [&'static str; 3] = match bits {
                    4 => [
                        "moe_gemm_w13_situ_q4_tensor_m64",
                        "moe_gemm_w13_situ_q4_tensor_m32",
                        q4_w13_m16,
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
                for (b_idx, &kname) in kernels
                    .iter()
                    .enumerate()
                    .take(bucket_end)
                    .skip(first_bucket)
                {
                    encoder.bind(0, &scratch.x_grouped_half);
                    encoder.bind(1, packed);
                    encoder.bind(2, scales);
                    encoder.bind(3, biases);
                    encoder.bind(4, tile_bufs[b_idx]);
                    encoder.bind(5, &scratch.inter_padded_half);
                    encoder.set_bytes(6, exec_params.as_bytes());
                    let threads = if bits == 4 && b_idx == 2 && !both_q4 {
                        64
                    } else {
                        128
                    };
                    encoder.dispatch_threadgroups_indirect(
                        kname,
                        &ws.indirect_args,
                        b_idx * 12,
                        threads,
                    )?;
                }
            }
        }
        MoeW13Weights::Interleaved(MoeExpertWeights::Bf16 { weight }) => {
            let kernels = [
                "moe_gemm_w13_situ_bf16_tensor_m64",
                "moe_gemm_w13_situ_bf16_tensor_m32",
                "moe_gemm_w13_situ_bf16_tensor_m16",
            ];
            for (b_idx, &kname) in kernels.iter().enumerate().skip(first_bucket) {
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
        MoeW13Weights::SplitAffine {
            bits,
            gate_packed,
            gate_scales,
            gate_biases,
            up_packed,
            up_scales,
            up_biases,
        } => {
            if use_indexed_w13_q4 {
                let xh = effective_x_pre_half.expect("checked Some above");
                let use_sk4_r8 = options.allow_only_m16_up_to_63
                    && use_sk4_m16
                    && w13_split_aligned
                    && (2..=8).contains(&num_tokens)
                    && encoder
                        .device
                        .pipelines
                        .contains_key(MOE_SPLIT_Q4_IDX_TENSOR_SK4_R8_KERNEL);
                let idx_m16 = if use_sk4_r8 {
                    MOE_SPLIT_Q4_IDX_TENSOR_SK4_R8_KERNEL
                } else if use_sk4_m16 {
                    MOE_SPLIT_Q4_IDX_TENSOR_SK4_M16_KERNEL
                } else {
                    MOE_SPLIT_Q4_IDX_TENSOR_M16_KERNEL
                };
                let idx_kernels = [
                    "moe_gemm_split_gate_up_situ_q4_tensor_m64",
                    MOE_SPLIT_Q4_IDX_TENSOR_M32_KERNEL,
                    idx_m16,
                ];
                for (b_idx, &kname) in idx_kernels.iter().enumerate().skip(first_bucket) {
                    encoder.bind(0, xh);
                    encoder.bind(1, gate_packed);
                    encoder.bind(2, gate_scales);
                    encoder.bind(3, gate_biases);
                    encoder.bind(4, up_packed);
                    encoder.bind(5, up_scales);
                    encoder.bind(6, up_biases);
                    encoder.bind(7, tile_bufs[b_idx]);
                    encoder.bind(8, &ws.grouped_tokens);
                    encoder.bind(9, &scratch.inter_padded_half);
                    encoder.set_bytes(10, exec_params.as_bytes());
                    encoder.dispatch_threadgroups_indirect(
                        kname,
                        &ws.indirect_args,
                        b_idx * 12,
                        128,
                    )?;
                }
            } else {
                if can_have_m128 {
                    encoder.bind(0, &scratch.x_grouped_half);
                    encoder.bind(1, gate_packed);
                    encoder.bind(2, gate_scales);
                    encoder.bind(3, gate_biases);
                    encoder.bind(4, up_packed);
                    encoder.bind(5, up_scales);
                    encoder.bind(6, up_biases);
                    encoder.bind(7, &scratch.tiles_128);
                    encoder.bind(8, &scratch.inter_padded_half);
                    encoder.set_bytes(9, exec_params.as_bytes());
                    encoder.dispatch_threadgroups_indirect(
                        MOE_SPLIT_Q4_TENSOR_M128_KERNEL,
                        &scratch.indirect_args_128,
                        0,
                        128,
                    )?;
                }
                let q4_split_m16 = if use_sk4_m16 {
                    MOE_SPLIT_Q4_TENSOR_SK4_M16_KERNEL
                } else {
                    "moe_gemm_split_gate_up_situ_q4_tensor_m16"
                };
                let kernels: [&'static str; 3] = match bits {
                    4 => [
                        "moe_gemm_split_gate_up_situ_q4_tensor_m64",
                        "moe_gemm_split_gate_up_situ_q4_tensor_m32",
                        q4_split_m16,
                    ],
                    5 => [
                        "moe_gemm_split_gate_up_situ_q5_tensor_m64",
                        "moe_gemm_split_gate_up_situ_q5_tensor_m32",
                        "moe_gemm_split_gate_up_situ_q5_tensor_m16",
                    ],
                    6 => [
                        "moe_gemm_split_gate_up_situ_q6_tensor_m64",
                        "moe_gemm_split_gate_up_situ_q6_tensor_m32",
                        "moe_gemm_split_gate_up_situ_q6_tensor_m16",
                    ],
                    8 => [
                        "moe_gemm_split_gate_up_situ_q8_tensor_m64",
                        "moe_gemm_split_gate_up_situ_q8_tensor_m32",
                        "moe_gemm_split_gate_up_situ_q8_tensor_m16",
                    ],
                    _ => return Err(GpuError::Encode("invalid w13 bits".into())),
                };
                for (b_idx, &kname) in kernels
                    .iter()
                    .enumerate()
                    .take(bucket_end)
                    .skip(first_bucket)
                {
                    encoder.bind(0, &scratch.x_grouped_half);
                    encoder.bind(1, gate_packed);
                    encoder.bind(2, gate_scales);
                    encoder.bind(3, gate_biases);
                    encoder.bind(4, up_packed);
                    encoder.bind(5, up_scales);
                    encoder.bind(6, up_biases);
                    encoder.bind(7, tile_bufs[b_idx]);
                    encoder.bind(8, &scratch.inter_padded_half);
                    encoder.set_bytes(9, exec_params.as_bytes());
                    let threads = if bits == 4 && b_idx == 2 && !both_q4 {
                        64
                    } else {
                        128
                    };
                    encoder.dispatch_threadgroups_indirect(
                        kname,
                        &ws.indirect_args,
                        b_idx * 12,
                        threads,
                    )?;
                }
            }
        }
        MoeW13Weights::SplitBf16 { gate, up } => {
            let kernels = [
                "moe_gemm_split_gate_up_situ_bf16_tensor_m64",
                "moe_gemm_split_gate_up_situ_bf16_tensor_m32",
                "moe_gemm_split_gate_up_situ_bf16_tensor_m16",
            ];
            for (b_idx, &kname) in kernels.iter().enumerate().skip(first_bucket) {
                encoder.bind(0, &scratch.x_grouped_half);
                encoder.bind(1, gate);
                encoder.bind(2, up);
                encoder.bind(3, tile_bufs[b_idx]);
                encoder.bind(4, &scratch.inter_padded_half);
                encoder.set_bytes(5, exec_params.as_bytes());
                encoder.dispatch_threadgroups_indirect(
                    kname,
                    &ws.indirect_args,
                    b_idx * 12,
                    128,
                )?;
            }
        }
        MoeW13Weights::Interleaved(MoeExpertWeights::F32 { .. })
        | MoeW13Weights::SplitF32 { .. } => unreachable!(),
        MoeW13Weights::Single(_) | MoeW13Weights::Interleaved(MoeExpertWeights::Mxfp4 { .. }) => {
            return Err(GpuError::Encode(
                "Single/MXFP4 MoE TensorOps wave GEMM requires encode_moe_mxfp4_single_bucketed_tensor".into(),
            ));
        }
    }

    match w2 {
        MoeExpertWeights::Affine {
            bits,
            packed,
            scales,
            biases,
        } => {
            if can_have_m128 {
                let m128_kname = if w2_aligned {
                    MOE_W2_Q4_TENSOR_BF16_M128_KERNEL
                } else {
                    MOE_W2_U8_Q4_TENSOR_BF16_M128_KERNEL
                };
                encoder.bind(0, &scratch.inter_padded_half);
                encoder.bind(1, packed);
                encoder.bind(2, scales);
                encoder.bind(3, biases);
                encoder.bind(4, &scratch.tiles_128);
                encoder.bind(5, &ws.grouped_weights);
                encoder.bind(6, &ws.expert_y);
                encoder.set_bytes(7, exec_params.as_bytes());
                encoder.dispatch_threadgroups_indirect(
                    m128_kname,
                    &scratch.indirect_args_128,
                    12,
                    128,
                )?;
            }
            let use_w2_sk4_r8 = options.allow_only_m16_up_to_63
                && both_q4
                && use_sk4_m16
                && w2_aligned
                && (2..=8).contains(&num_tokens)
                && encoder
                    .device
                    .pipelines
                    .contains_key(MOE_W2_Q4_TENSOR_BF16_SK4_R8_KERNEL);
            let kernels: [&'static str; 3] = if w2_aligned {
                match bits {
                    4 if both_q4 && use_sk4_m16 => [
                        MOE_W2_Q4_TENSOR_BF16_KERNELS[0],
                        MOE_W2_Q4_TENSOR_BF16_KERNELS[1],
                        if use_w2_sk4_r8 {
                            MOE_W2_Q4_TENSOR_BF16_SK4_R8_KERNEL
                        } else {
                            super::relpos_attention_split::MOE_W2_Q4_TENSOR_BF16_SK4_M16_KERNEL
                        },
                    ],
                    4 if both_q4 => MOE_W2_Q4_TENSOR_BF16_KERNELS,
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
                }
            } else {
                match bits {
                    4 if both_q4 && use_sk4_m16 => [
                        MOE_W2_U8_Q4_TENSOR_BF16_KERNELS[0],
                        MOE_W2_U8_Q4_TENSOR_BF16_KERNELS[1],
                        MOE_W2_U8_Q4_TENSOR_BF16_SK4_M16_KERNEL,
                    ],
                    4 if both_q4 => MOE_W2_U8_Q4_TENSOR_BF16_KERNELS,
                    4 => [
                        "moe_gemm_w2_u8_q4_tensor_m64",
                        "moe_gemm_w2_u8_q4_tensor_m32",
                        "moe_gemm_w2_u8_q4_tensor_m16",
                    ],
                    5 => [
                        "moe_gemm_w2_u8_q5_tensor_m64",
                        "moe_gemm_w2_u8_q5_tensor_m32",
                        "moe_gemm_w2_u8_q5_tensor_m16",
                    ],
                    6 => [
                        "moe_gemm_w2_u8_q6_tensor_m64",
                        "moe_gemm_w2_u8_q6_tensor_m32",
                        "moe_gemm_w2_u8_q6_tensor_m16",
                    ],
                    8 => [
                        "moe_gemm_w2_u8_q8_tensor_m64",
                        "moe_gemm_w2_u8_q8_tensor_m32",
                        "moe_gemm_w2_u8_q8_tensor_m16",
                    ],
                    _ => return Err(GpuError::Encode("invalid w2 bits".into())),
                }
            };
            for (b_idx, &kname) in kernels
                .iter()
                .enumerate()
                .take(bucket_end)
                .skip(first_bucket)
            {
                encoder.bind(0, &scratch.inter_padded_half);
                encoder.bind(1, packed);
                encoder.bind(2, scales);
                encoder.bind(3, biases);
                encoder.bind(4, tile_bufs[b_idx]);
                encoder.bind(5, &ws.grouped_weights);
                encoder.bind(6, &ws.expert_y);
                encoder.set_bytes(7, exec_params.as_bytes());
                let threads = if bits == 4 && b_idx == 2 && !both_q4 {
                    64
                } else {
                    128
                };
                encoder.dispatch_threadgroups_indirect(
                    kname,
                    &ws.indirect_args,
                    36 + b_idx * 12,
                    threads,
                )?;
            }
        }
        MoeExpertWeights::Bf16 { weight } => {
            let kernels = if w2_aligned {
                [
                    "moe_gemm_w2_bf16_tensor_m64",
                    "moe_gemm_w2_bf16_tensor_m32",
                    "moe_gemm_w2_bf16_tensor_m16",
                ]
            } else {
                [
                    "moe_gemm_w2_u8_bf16_tensor_m64",
                    "moe_gemm_w2_u8_bf16_tensor_m32",
                    "moe_gemm_w2_u8_bf16_tensor_m16",
                ]
            };
            for (b_idx, &kname) in kernels.iter().enumerate().skip(first_bucket) {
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
        MoeExpertWeights::F32 { .. } => unreachable!(),
        MoeExpertWeights::Mxfp4 { .. } => {
            return Err(GpuError::Encode(
                "MXFP4 MoE TensorOps w2 wave requires encode_moe_mxfp4_single_bucketed_tensor"
                    .into(),
            ));
        }
    }

    Ok(both_q4)
}

/// Encode one partial wave of Apple10 Metal 4 `W4A8` 4-Bucket Grouped MoE GEMM, bounding
/// `inter_storage_rows` and `encode_bf16_to_i8_g64` to `0..wave_assign` without running final
/// combine, returning `expert_y_bf16`.
#[allow(clippy::too_many_arguments)]
pub fn encode_moe_bucketed_gemm_tensor_w4a8_wave(
    encoder: &Encoder<'_>,
    topk_ids_buf: &Buffer,
    x: &Buffer,
    w13: MoeExpertWeights<'_>,
    w2: MoeExpertWeights<'_>,
    ws: &MoeGroupedWorkspace,
    scratch: &MoeTensorPrefillScratch,
    num_tokens: usize,
    slot_count: usize,
    top_k: usize,
    wave_assign: usize,
    hidden_size: usize,
    intermediate_size: usize,
    activation: MoeActivationKind,
) -> Result<bool, GpuError> {
    encode_moe_bucketed_gemm_tensor_w4a8_w13_wave(
        encoder,
        topk_ids_buf,
        x,
        MoeW13Weights::Interleaved(w13),
        w2,
        ws,
        scratch,
        num_tokens,
        slot_count,
        top_k,
        wave_assign,
        hidden_size,
        intermediate_size,
        activation,
    )
}

/// Like [`encode_moe_bucketed_gemm_tensor_w4a8_wave`], accepting either interleaved or zero-copy
/// native split `gate`/`up` [`MoeW13Weights`] and arbitrary-alignment `w2` weights.
#[allow(clippy::too_many_arguments)]
pub fn encode_moe_bucketed_gemm_tensor_w4a8_w13_wave(
    encoder: &Encoder<'_>,
    topk_ids_buf: &Buffer,
    x: &Buffer,
    w13: MoeW13Weights<'_>,
    w2: MoeExpertWeights<'_>,
    ws: &MoeGroupedWorkspace,
    scratch: &MoeTensorPrefillScratch,
    num_tokens: usize,
    slot_count: usize,
    top_k: usize,
    wave_assign: usize,
    hidden_size: usize,
    intermediate_size: usize,
    activation: MoeActivationKind,
) -> Result<bool, GpuError> {
    if num_tokens > scratch.max_tokens() {
        return Err(GpuError::Encode(format!(
            "encode_moe_bucketed_gemm_tensor_w4a8_w13_wave requires 1..={} tokens, got {num_tokens}",
            scratch.max_tokens()
        )));
    }
    let total_assign = validate_moe_wave_workspace(
        topk_ids_buf,
        ws,
        num_tokens,
        slot_count,
        top_k,
        wave_assign,
        hidden_size,
        intermediate_size,
        2,
        true,
        true,
        "encode_moe_bucketed_gemm_tensor_w4a8_w13_wave",
    )?;
    if total_assign > scratch.max_assign()
        || hidden_size != scratch.hidden_size()
        || intermediate_size > scratch.max_inter_cols()
        || !hidden_size.is_multiple_of(64)
        || !intermediate_size.is_multiple_of(64)
    {
        return Err(GpuError::Encode(
            "MoeTensorPrefillScratch W4A8 incompatible with MoE W4A8 wave shape".into(),
        ));
    }
    if !w13.is_q4() {
        return Err(GpuError::Encode(
            "encode_moe_bucketed_gemm_tensor_w4a8_w13_wave requires Q4G64 w13 and w2".into(),
        ));
    }
    let MoeExpertWeights::Affine {
        bits: 4,
        packed: w2_packed,
        scales: w2_scales,
        biases: w2_biases,
    } = w2
    else {
        return Err(GpuError::Encode(
            "encode_moe_bucketed_gemm_tensor_w4a8_w13_wave requires Q4G64 w13 and w2".into(),
        ));
    };
    check_buf_bytes(
        x,
        checked_f32_bytes(num_tokens, hidden_size, "MoE W4A8 wave x")?,
        "MoE W4A8 wave x",
    )?;
    validate_moe_w13_weights(
        w13,
        slot_count,
        intermediate_size,
        hidden_size,
        false,
        "MoE W4A8 wave w13",
    )?;
    validate_moe_weights_common(
        w2,
        slot_count,
        hidden_size,
        intermediate_size,
        false,
        "MoE W4A8 wave w2",
    )?;
    let (act_kind, gate_sc, up_sc) = activation_raw(activation)?;

    if wave_assign == 0 {
        return Ok(true);
    }

    let w13_gx = (2 * intermediate_size).div_ceil(64);
    let w2_gx = hidden_size.div_ceil(64);
    let w13_m128_gx = (2 * intermediate_size).div_ceil(32);
    let w2_m128_gx = hidden_size.div_ceil(32);
    let w4a8_m64_cut = MOE_TENSOR_M64_CUTOFF;
    let w4a8_bucket_end = 4usize;

    let plan_params = MoePlan4bParams {
        num_tokens: num_tokens as u32,
        num_experts: slot_count as u32,
        top_k: top_k as u32,
        hidden_size: hidden_size as u32,
        intermediate_size: intermediate_size as u32,
        w13_groups_x: w13_gx as u32,
        w2_groups_x: w2_gx as u32,
        m128_cut: MOE_Q4_W4A8_M128_CUTOFF,
        m64_cut: w4a8_m64_cut,
        w13_m128_groups_x: w13_m128_gx as u32,
        w2_m128_groups_x: w2_m128_gx as u32,
        pad0: 0,
    };

    if num_tokens <= 128 && slot_count <= MAX_MOE_EXPERTS {
        encoder.bind(0, topk_ids_buf);
        encoder.bind(1, &ws.topk_weights);
        encoder.bind(2, &ws.expert_offsets);
        encoder.bind(3, &ws.grouped_tokens);
        encoder.bind(4, &ws.grouped_weights);
        encoder.bind(5, &ws.assign_to_grouped);
        encoder.bind(6, &scratch.tiles_128);
        encoder.bind(7, &ws.tiles_64);
        encoder.bind(8, &ws.tiles_32);
        encoder.bind(9, &ws.tiles_16);
        encoder.bind(10, &ws.indirect_args);
        encoder.bind(11, &scratch.indirect_args_128);
        encoder.set_bytes(12, plan_params.as_bytes());
        let (small_kernel, small_threads) = moe_plan_4b_small_kernel(slot_count);
        encoder.dispatch_threadgroups(small_kernel, 1, 1, small_threads)?;
    } else {
        let base_plan_params = plan_params.as_plan_params();
        encoder.bind(0, topk_ids_buf);
        encoder.bind(1, &ws.expert_counts);
        encoder.set_bytes(2, base_plan_params.as_bytes());
        encoder.dispatch_threadgroups(MOE_HIST_EXPERTS_KERNEL, slot_count, 1, 128)?;

        encoder.bind(0, &ws.expert_counts);
        encoder.bind(1, &ws.expert_offsets);
        encoder.bind(2, &scratch.tiles_128);
        encoder.bind(3, &ws.tiles_64);
        encoder.bind(4, &ws.tiles_32);
        encoder.bind(5, &ws.tiles_16);
        encoder.bind(6, &ws.indirect_args);
        encoder.bind(7, &scratch.indirect_args_128);
        encoder.set_bytes(8, plan_params.as_bytes());
        let (scan_kernel, scan_threads) = moe_scan_4b_kernel(slot_count);
        encoder.dispatch_threadgroups(scan_kernel, 1, 1, scan_threads)?;

        encoder.bind(0, topk_ids_buf);
        encoder.bind(1, &ws.topk_weights);
        encoder.bind(2, &ws.expert_offsets);
        encoder.bind(3, &ws.grouped_tokens);
        encoder.bind(4, &ws.grouped_weights);
        encoder.bind(5, &ws.assign_to_grouped);
        encoder.set_bytes(6, base_plan_params.as_bytes());
        encoder.dispatch_threadgroups(MOE_PLACE_TOKENS_KERNEL, slot_count, 1, 32)?;
    }

    encode_f32_to_i8_g64(
        encoder,
        num_tokens,
        hidden_size,
        x,
        &scratch.x_codes,
        &scratch.x_scales,
    )?;

    let x_storage_rows = w4a8_storage_rows(num_tokens) as u32;
    let inter_storage_rows = w4a8_storage_rows(wave_assign) as u32;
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

    let first_w4a8_bucket = if num_tokens > MOE_Q4_W4A8_M128_CUTOFF as usize {
        0usize
    } else if num_tokens > w4a8_m64_cut as usize {
        1usize
    } else if num_tokens > 16 {
        2usize
    } else {
        3usize
    };
    let all_tiles = [&scratch.tiles_128, &ws.tiles_64, &ws.tiles_32, &ws.tiles_16];
    match w13 {
        MoeW13Weights::Interleaved(MoeExpertWeights::Affine {
            bits: 4,
            packed: w13_packed,
            scales: w13_scales,
            biases: w13_biases,
        }) => {
            for (b_idx, &kname) in MOE_W13_Q4_W4A8_KERNELS
                .iter()
                .enumerate()
                .take(w4a8_bucket_end)
                .skip(first_w4a8_bucket)
            {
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
        }
        MoeW13Weights::SplitAffine {
            bits: 4,
            gate_packed,
            gate_scales,
            gate_biases,
            up_packed,
            up_scales,
            up_biases,
        } => {
            for (b_idx, &kname) in MOE_SPLIT_Q4_W4A8_KERNELS
                .iter()
                .enumerate()
                .take(w4a8_bucket_end)
                .skip(first_w4a8_bucket)
            {
                encoder.bind(0, &scratch.x_codes);
                encoder.bind(1, &scratch.x_scales);
                encoder.bind(2, gate_packed);
                encoder.bind(3, gate_scales);
                encoder.bind(4, gate_biases);
                encoder.bind(5, up_packed);
                encoder.bind(6, up_scales);
                encoder.bind(7, up_biases);
                encoder.bind(8, all_tiles[b_idx]);
                encoder.bind(9, &ws.grouped_tokens);
                encoder.bind(10, &ws.inter_buf);
                encoder.set_bytes(11, exec_params.as_bytes());
                let (ind_buf, ind_off) = if b_idx == 0 {
                    (&scratch.indirect_args_128, 0)
                } else {
                    (&ws.indirect_args, (b_idx - 1) * 12)
                };
                let threads = if b_idx == 3 { 64 } else { 128 };
                encoder.dispatch_threadgroups_indirect(kname, ind_buf, ind_off, threads)?;
            }
        }
        _ => unreachable!("checked w13.is_q4() above"),
    }

    encode_bf16_to_i8_g64(
        encoder,
        wave_assign,
        intermediate_size,
        &ws.inter_buf,
        &scratch.inter_codes,
        &scratch.inter_scales,
    )?;

    let w2_w4a8_kernels = if w2_is_aligned(w2) {
        &MOE_W2_Q4_W4A8_KERNELS
    } else {
        &MOE_W2_U8_Q4_W4A8_KERNELS
    };
    for (b_idx, &kname) in w2_w4a8_kernels
        .iter()
        .enumerate()
        .take(w4a8_bucket_end)
        .skip(first_w4a8_bucket)
    {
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

    Ok(true)
}

/// Run final `MoeCombineEpilogue` (`PlainOut` or `FusedShortConv`) once over canonical
/// `wave_expert_y` (`[num_tokens * top_k, hidden_size]`) and `identity_assign_to_grouped`
/// (`[0, 1, ..., num_tokens * top_k - 1]`).
#[allow(clippy::too_many_arguments)]
pub fn encode_moe_combine_canonical(
    encoder: &Encoder<'_>,
    wave_expert_y: &Buffer,
    identity_assign_to_grouped: &Buffer,
    num_tokens: usize,
    hidden_size: usize,
    top_k: usize,
    expert_y_bf16: bool,
    epilogue: MoeCombineEpilogue<'_>,
) -> Result<(), GpuError> {
    if num_tokens == 0 || hidden_size == 0 || top_k == 0 {
        return Err(GpuError::Encode(
            "encode_moe_combine_canonical requires non-zero num_tokens, hidden_size, and top_k"
                .into(),
        ));
    }
    let total_assign = num_tokens
        .checked_mul(top_k)
        .ok_or_else(|| GpuError::Encode("canonical MoE total_assign overflow".into()))?;
    validate_moe_epilogue(epilogue, num_tokens, hidden_size)?;
    let ey_bytes = if expert_y_bf16 {
        checked_f16_bytes(total_assign, hidden_size, "wave_expert_y")?
    } else {
        checked_f32_bytes(total_assign, hidden_size, "wave_expert_y")?
    };
    check_buf_bytes(wave_expert_y, ey_bytes, "wave_expert_y")?;
    check_buf_bytes(
        identity_assign_to_grouped,
        checked_f32_bytes(total_assign, 1, "identity_assign_to_grouped")?,
        "identity_assign_to_grouped",
    )?;
    encode_moe_combine_epilogue_buffers(
        encoder,
        wave_expert_y,
        identity_assign_to_grouped,
        num_tokens,
        hidden_size,
        top_k,
        expert_y_bf16,
        epilogue,
    )
}

/// Combine a contiguous `[row_offset .. row_offset + rows)` slice of canonical `wave_expert_y`
/// (`[num_tokens * top_k, hidden_size]`) using `identity_assign_to_grouped` into `out` for
/// intra-chunk `ShortConv` prefix-cache checkpoint staging in streamed MoE mode.
#[allow(clippy::too_many_arguments)]
pub fn encode_moe_combine_rows_canonical(
    encoder: &Encoder<'_>,
    wave_expert_y: &Buffer,
    identity_assign_to_grouped: &Buffer,
    row_offset: usize,
    rows: usize,
    hidden_size: usize,
    top_k: usize,
    expert_y_bf16: bool,
    out: &Buffer,
) -> Result<(), GpuError> {
    if rows == 0 {
        return Ok(());
    }
    if hidden_size == 0 || top_k == 0 {
        return Err(GpuError::Encode(
            "encode_moe_combine_rows_canonical requires non-zero hidden_size and top_k".into(),
        ));
    }
    let end_row = row_offset
        .checked_add(rows)
        .ok_or_else(|| GpuError::Encode("MoE combine row_offset + rows overflow".into()))?;
    let end_assign = end_row
        .checked_mul(top_k)
        .ok_or_else(|| GpuError::Encode("MoE combine end_assign overflow".into()))?;
    let ey_bytes = if expert_y_bf16 {
        checked_f16_bytes(end_assign, hidden_size, "wave_expert_y")?
    } else {
        checked_f32_bytes(end_assign, hidden_size, "wave_expert_y")?
    };
    check_buf_bytes(wave_expert_y, ey_bytes, "wave_expert_y")?;
    check_buf_bytes(
        identity_assign_to_grouped,
        checked_f32_bytes(end_assign, 1, "identity_assign_to_grouped")?,
        "identity_assign_to_grouped",
    )?;
    check_buf_bytes(
        out,
        checked_f32_bytes(rows, hidden_size, "MoE combine canonical slice out")?,
        "MoE combine canonical slice out",
    )?;
    let assign_slice =
        identity_assign_to_grouped.byte_slice(row_offset * top_k * 4, rows * top_k * 4)?;
    let use_vec4 = hidden_size.is_multiple_of(4);
    let comb_params = MoeCombineParams {
        num_tokens: rows as u32,
        hidden_size: hidden_size as u32,
        top_k: top_k as u32,
        use_vec4: u32::from(use_vec4),
    };

    encoder.bind(0, wave_expert_y);
    encoder.bind(1, &assign_slice);
    encoder.bind(2, out);
    encoder.set_bytes(3, comb_params.as_bytes());
    let kernel = if expert_y_bf16 {
        MOE_COMBINE_TOPK_BF16_KERNEL
    } else {
        MOE_COMBINE_TOPK_F32_KERNEL
    };
    encoder.dispatch(
        kernel,
        if use_vec4 {
            hidden_size / 4
        } else {
            hidden_size
        },
        rows,
        1,
    )
}

// ---------------------------------------------------------------------------
// 2. Causal-Tree ShortConv & Single-Launch Session Ring Compaction
// ---------------------------------------------------------------------------

/// Multi-lane (`1..=8`) causal-tree `ShortConv` (`kernel_size <= 4`) + fused ring update
/// + optional dynamic taps + optional residual add.
#[allow(clippy::too_many_arguments)]
pub fn encode_shortconv_tree_batched(
    encoder: &Encoder<'_>,
    total_tokens: usize,
    channels: usize,
    kernel_size: usize,
    plain_scale: bool,
    x: &Buffer,
    static_weights: &Buffer,
    dynamic_taps: Option<(&Buffer, usize)>,
    residual: Option<&Buffer>,
    out: &Buffer,
    lanes: &[ShortConvLaneSlice<'_>],
    tree_slots: &Buffer,
    max_rows_stride: usize,
) -> Result<(), GpuError> {
    if lanes.is_empty()
        || lanes.len() > MAX_BATCHED_STATE_LANES
        || total_tokens == 0
        || channels == 0
        || kernel_size == 0
        || kernel_size > 4
        || max_rows_stride == 0
    {
        return Err(GpuError::Encode(
            "invalid encode_shortconv_tree_batched dimensions or lane count".into(),
        ));
    }
    let io_bytes = checked_f32_bytes(total_tokens, channels, "ShortConv tree io")?;
    let sw_bytes = checked_f32_bytes(channels, kernel_size, "ShortConv tree static_w")?;
    check_buf_bytes(x, io_bytes, "ShortConv tree x")?;
    check_buf_bytes(out, io_bytes, "ShortConv tree out")?;
    check_buf_bytes(static_weights, sw_bytes, "ShortConv tree static_w")?;
    if let Some(res) = residual {
        check_buf_bytes(res, io_bytes, "ShortConv tree residual")?;
    }
    check_buf_bytes(
        tree_slots,
        lanes
            .len()
            .checked_mul(max_rows_stride)
            .and_then(|n| n.checked_mul(16))
            .ok_or_else(|| GpuError::Encode("tree_slots byte overflow".into()))?,
        "ShortConv tree_slots",
    )?;

    let (dyn_buf, num_heads, has_dyn) = match dynamic_taps {
        Some((db, nh)) => {
            if nh == 0 || !channels.is_multiple_of(nh) {
                return Err(GpuError::Encode(format!(
                    "ShortConv channels ({channels}) must be divisible by num_heads ({nh})"
                )));
            }
            check_buf_bytes(
                db,
                checked_f32_bytes(total_tokens, nh * kernel_size, "ShortConv tree dyn")?,
                "ShortConv tree dyn",
            )?;
            (db, nh, 1u32)
        }
        None => (static_weights, 1usize, 0u32),
    };

    for l in lanes {
        if l.rows == 0
            || l.rows > MAX_SHORTCONV_BATCHED_ROWS
            || l.rows > max_rows_stride
            || l.ring_slots < kernel_size.saturating_sub(1).saturating_add(l.rows)
            || l.row_offset.saturating_add(l.rows) > total_tokens
        {
            return Err(GpuError::Encode(
                "invalid ShortConvLaneSlice bounds for causal tree".into(),
            ));
        }
        check_buf_bytes(
            l.ring,
            checked_f32_bytes(l.ring_slots, channels, "ShortConv tree ring")?,
            "ShortConv tree ring",
        )?;
    }

    let params = ShortConvTreeBatchedParams {
        channels: channels as u32,
        kernel_size: kernel_size as u32,
        num_heads: num_heads as u32,
        has_dyn,
        plain_scale: u32::from(plain_scale),
        add_residual: u32::from(residual.is_some()),
        num_lanes: lanes.len() as u32,
        max_rows_stride: max_rows_stride as u32,
    };

    let lane_meta = BatchedLaneMeta::from_shortconv_lanes(lanes);

    encoder.bind(0, x);
    encoder.bind(1, static_weights);
    encoder.bind(2, dyn_buf);
    encoder.bind(3, residual.unwrap_or(x));
    encoder.bind(4, out);
    let fb_ring = lanes[0].ring;
    for idx in 0..MAX_BATCHED_STATE_LANES {
        encoder.bind(5 + idx, lanes.get(idx).map_or(fb_ring, |l| l.ring));
    }
    encoder.bind(13, tree_slots);
    encoder.set_bytes(14, params.as_bytes());
    encoder.set_bytes(15, lane_meta.as_bytes_for(lanes.len()));
    let head_dim = channels / num_heads;
    let use_vec4 = channels.is_multiple_of(4)
        && kernel_size == 4
        && head_dim.is_multiple_of(4)
        && encoder
            .device
            .pipelines
            .contains_key(SHORTCONV_TREE_VEC4_BATCHED_F32_KERNEL);
    if use_vec4 {
        let d4 = channels / 4;
        encoder.dispatch_threadgroups(
            SHORTCONV_TREE_VEC4_BATCHED_F32_KERNEL,
            d4.div_ceil(64),
            lanes.len(),
            64,
        )
    } else {
        encoder.dispatch_threadgroups(
            SHORTCONV_TREE_BATCHED_F32_KERNEL,
            channels.div_ceil(256),
            lanes.len(),
            256,
        )
    }
}

/// Paired `K + V` multi-lane (`1..=8`) causal-tree `ShortConv` + ring update + optional dynamic taps.
#[allow(clippy::too_many_arguments)]
pub fn encode_shortconv_kv_pair_tree_batched(
    encoder: &Encoder<'_>,
    total_tokens: usize,
    channels: usize,
    kernel_size: usize,
    plain_scale: bool,
    k_in: &Buffer,
    v_in: &Buffer,
    k_static_weights: &Buffer,
    v_static_weights: &Buffer,
    dynamic_taps: Option<(&Buffer, &Buffer, usize)>,
    k_out: &Buffer,
    v_out: &Buffer,
    k_lanes: &[ShortConvLaneSlice<'_>],
    v_lanes: &[ShortConvLaneSlice<'_>],
    tree_slots: &Buffer,
    max_rows_stride: usize,
) -> Result<(), GpuError> {
    if !encoder
        .device
        .pipelines
        .contains_key(SHORTCONV_KV_PAIR_TREE_BATCHED_F32_KERNEL)
    {
        encode_shortconv_tree_batched(
            encoder,
            total_tokens,
            channels,
            kernel_size,
            plain_scale,
            k_in,
            k_static_weights,
            dynamic_taps.map(|(kd, _, nh)| (kd, nh)),
            None,
            k_out,
            k_lanes,
            tree_slots,
            max_rows_stride,
        )?;
        return encode_shortconv_tree_batched(
            encoder,
            total_tokens,
            channels,
            kernel_size,
            plain_scale,
            v_in,
            v_static_weights,
            dynamic_taps.map(|(_, vd, nh)| (vd, nh)),
            None,
            v_out,
            v_lanes,
            tree_slots,
            max_rows_stride,
        );
    }

    if k_lanes.is_empty()
        || k_lanes.len() != v_lanes.len()
        || k_lanes.len() > MAX_BATCHED_STATE_LANES
        || total_tokens == 0
        || channels == 0
        || kernel_size == 0
        || kernel_size > 4
        || max_rows_stride == 0
    {
        return Err(GpuError::Encode(
            "invalid encode_shortconv_kv_pair_tree_batched dimensions or lane count".into(),
        ));
    }
    let io_bytes = checked_f32_bytes(total_tokens, channels, "ShortConv tree KV pair io")?;
    let sw_bytes = checked_f32_bytes(channels, kernel_size, "ShortConv tree KV pair static_w")?;
    check_buf_bytes(k_in, io_bytes, "ShortConv tree k_in")?;
    check_buf_bytes(v_in, io_bytes, "ShortConv tree v_in")?;
    check_buf_bytes(k_out, io_bytes, "ShortConv tree k_out")?;
    check_buf_bytes(v_out, io_bytes, "ShortConv tree v_out")?;
    check_buf_bytes(k_static_weights, sw_bytes, "ShortConv tree k_static_w")?;
    check_buf_bytes(v_static_weights, sw_bytes, "ShortConv tree v_static_w")?;
    check_buf_bytes(
        tree_slots,
        k_lanes
            .len()
            .checked_mul(max_rows_stride)
            .and_then(|n| n.checked_mul(16))
            .ok_or_else(|| GpuError::Encode("tree_slots byte overflow".into()))?,
        "ShortConv tree_slots",
    )?;

    let (k_dyn, v_dyn, num_heads, has_dyn) = match dynamic_taps {
        Some((kdb, vdb, nh)) => {
            if nh == 0 || !channels.is_multiple_of(nh) {
                return Err(GpuError::Encode(format!(
                    "ShortConv channels ({channels}) must be divisible by num_heads ({nh})"
                )));
            }
            let dt_bytes =
                checked_f32_bytes(total_tokens, nh * kernel_size, "ShortConv tree KV pair dyn")?;
            check_buf_bytes(kdb, dt_bytes, "ShortConv tree k_dyn")?;
            check_buf_bytes(vdb, dt_bytes, "ShortConv tree v_dyn")?;
            (kdb, vdb, nh, 1u32)
        }
        None => (k_static_weights, v_static_weights, 1usize, 0u32),
    };

    for slice_set in [k_lanes, v_lanes] {
        for l in slice_set {
            if l.rows == 0
                || l.rows > MAX_SHORTCONV_BATCHED_ROWS
                || l.rows > max_rows_stride
                || l.ring_slots < kernel_size.saturating_sub(1).saturating_add(l.rows)
                || l.row_offset.saturating_add(l.rows) > total_tokens
            {
                return Err(GpuError::Encode(
                    "invalid ShortConvLaneSlice bounds for causal tree KV pair".into(),
                ));
            }
            check_buf_bytes(
                l.ring,
                checked_f32_bytes(l.ring_slots, channels, "ShortConv tree lane ring")?,
                "ShortConv tree lane ring",
            )?;
        }
    }

    let head_dim = channels / num_heads;
    let use_vec4 = channels.is_multiple_of(4) && kernel_size == 4 && head_dim.is_multiple_of(4);
    let params = ShortConvTreeBatchedParams {
        channels: channels as u32,
        kernel_size: kernel_size as u32,
        num_heads: num_heads as u32,
        has_dyn,
        plain_scale: u32::from(plain_scale),
        add_residual: u32::from(use_vec4), // `add_residual` slot encodes `use_vec4`
        num_lanes: k_lanes.len() as u32,
        max_rows_stride: max_rows_stride as u32,
    };

    let k_meta = BatchedLaneMeta::from_shortconv_lanes(k_lanes);
    let v_meta = BatchedLaneMeta::from_shortconv_lanes(v_lanes);

    encoder.bind(0, k_in);
    encoder.bind(1, v_in);
    encoder.bind(2, k_static_weights);
    encoder.bind(3, v_static_weights);
    encoder.bind(4, k_dyn);
    encoder.bind(5, v_dyn);
    encoder.bind(6, k_out);
    encoder.bind(7, v_out);
    let k_fb = k_lanes[0].ring;
    let v_fb = v_lanes[0].ring;
    for idx in 0..MAX_BATCHED_STATE_LANES {
        encoder.bind(8 + idx, k_lanes.get(idx).map_or(k_fb, |l| l.ring));
        encoder.bind(16 + idx, v_lanes.get(idx).map_or(v_fb, |l| l.ring));
    }
    encoder.bind(24, tree_slots);
    encoder.set_bytes(25, params.as_bytes());
    encoder.set_bytes(26, k_meta.as_bytes_for(k_lanes.len()));
    encoder.set_bytes(27, v_meta.as_bytes_for(v_lanes.len()));
    if use_vec4 {
        let d4 = channels / 4;
        encoder.dispatch_threadgroups(
            SHORTCONV_KV_PAIR_TREE_BATCHED_F32_KERNEL,
            d4.div_ceil(64),
            k_lanes.len() * 2,
            64,
        )
    } else {
        encoder.dispatch_threadgroups(
            SHORTCONV_KV_PAIR_TREE_BATCHED_F32_KERNEL,
            channels.div_ceil(256),
            k_lanes.len() * 2,
            256,
        )
    }
}

/// Compact accepted tree ring entries `base_step + accepted_rows[i] -> base_step + i`
/// across all `kv_rings + d_rings` `ShortConv` rings of a session's contiguous `arena`.
///
/// No-op when `accepted_rows.len() <= 1` or `accepted_rows[i] == i` for all `i`.
#[allow(clippy::too_many_arguments)]
pub fn encode_shortconv_compact_tree(
    encoder: &Encoder<'_>,
    arena: &Buffer,
    kv_rings: usize,
    kv_channels: usize,
    d_rings: usize,
    d_channels: usize,
    ring_slots: usize,
    base_step: usize,
    accepted_rows: &[usize],
) -> Result<(), GpuError> {
    let total_rings = kv_rings.saturating_add(d_rings);
    if total_rings == 0 || accepted_rows.len() <= 1 {
        return Ok(());
    }
    if accepted_rows.len() > MAX_SHORTCONV_BATCHED_ROWS {
        return Err(GpuError::Encode(format!(
            "shortconv_compact_tree accepted_rows ({}) exceeds {MAX_SHORTCONV_BATCHED_ROWS}",
            accepted_rows.len()
        )));
    }
    if accepted_rows[0] != 0 || accepted_rows.windows(2).any(|w| w[0] >= w[1]) {
        return Err(GpuError::Encode(format!(
            "shortconv_compact_tree requires strictly increasing accepted_rows starting at 0, got {accepted_rows:?}"
        )));
    }
    if accepted_rows.iter().enumerate().all(|(i, &r)| r == i) {
        return Ok(());
    }
    if ring_slots == 0 {
        return Err(GpuError::Encode("ring_slots must be non-zero".into()));
    }
    let max_row = *accepted_rows.last().unwrap_or(&0);
    if max_row >= ring_slots {
        return Err(GpuError::Encode(format!(
            "accepted tree row ({max_row}) >= ring_slots ({ring_slots})"
        )));
    }
    let kv_section_floats = kv_rings
        .checked_mul(ring_slots)
        .and_then(|n| n.checked_mul(kv_channels))
        .ok_or_else(|| GpuError::Encode("kv_section_floats overflow".into()))?;
    let d_section_floats = d_rings
        .checked_mul(ring_slots)
        .and_then(|n| n.checked_mul(d_channels))
        .ok_or_else(|| GpuError::Encode("d_section_floats overflow".into()))?;
    let total_floats = kv_section_floats
        .checked_add(d_section_floats)
        .ok_or_else(|| GpuError::Encode("arena float count overflow".into()))?;
    check_buf_bytes(
        arena,
        checked_f32_bytes(total_floats, 1, "ShortConv arena")?,
        "ShortConv arena",
    )?;
    let d_off_u32 = u32::try_from(kv_section_floats)
        .map_err(|_| GpuError::Encode("kv_section_floats exceeds u32".into()))?;

    let params = ShortConvTreeCompactParams {
        kv_rings: kv_rings as u32,
        kv_channels: kv_channels as u32,
        d_rings: d_rings as u32,
        d_channels: d_channels as u32,
        ring_slots: ring_slots as u32,
        base_step: base_step as u32,
        accepted_count: accepted_rows.len() as u32,
        d_section_offset_floats: d_off_u32,
    };

    let mut accepted_rows_arr = [0u32; MAX_SHORTCONV_BATCHED_ROWS];
    for (dst, &src) in accepted_rows_arr.iter_mut().zip(accepted_rows.iter()) {
        *dst = src as u32;
    }
    let rows_params = ShortConvCompactRowsParams {
        accepted_rows: accepted_rows_arr,
    };

    let max_ch = kv_channels.max(d_channels);
    encoder.bind(0, arena);
    encoder.set_bytes(1, params.as_bytes());
    encoder.set_bytes(2, rows_params.as_bytes());
    encoder.dispatch_threadgroups(
        SHORTCONV_COMPACT_TREE_F32_KERNEL,
        max_ch.div_ceil(256),
        total_rings,
        256,
    )
}

/// Unpadded `[0..count)` `FP32 -> BF16` copy (`0 B` tail padding, safe for sub-slices).
pub fn encode_copy_f32_to_bf16_unpadded(
    encoder: &Encoder<'_>,
    src: &Buffer,
    dst: &Buffer,
    count: usize,
) -> Result<(), GpuError> {
    if count == 0 {
        return Err(GpuError::Encode("copy count must be non-zero".into()));
    }
    check_buf_bytes(
        src,
        checked_f32_bytes(count, 1, "f32_to_bf16 src")?,
        "f32_to_bf16 src",
    )?;
    check_buf_bytes(
        dst,
        checked_f16_bytes(count, 1, "f32_to_bf16 dst")?,
        "f32_to_bf16 dst",
    )?;
    let cnt_u32 = u32::try_from(count).map_err(|_| GpuError::Encode("count exceeds u32".into()))?;
    encoder.bind(0, src);
    encoder.bind(1, dst);
    encoder.set_u32(2, cnt_u32);
    encoder.dispatch_threadgroups(
        COPY_F32_TO_BF16_VEC4_KERNEL,
        count.div_ceil(4).div_ceil(256),
        1,
        256,
    )
}

/// Unpadded `[0..count)` `BF16 -> BF16` copy (`2x` lower DRAM traffic than `copy_vec4_f32`).
pub fn encode_copy_bf16_unpadded(
    encoder: &Encoder<'_>,
    src: &Buffer,
    dst: &Buffer,
    count: usize,
) -> Result<(), GpuError> {
    if count == 0 {
        return Err(GpuError::Encode("copy count must be non-zero".into()));
    }
    let bytes = checked_f16_bytes(count, 1, "copy_bf16")?;
    check_buf_bytes(src, bytes, "copy_bf16 src")?;
    check_buf_bytes(dst, bytes, "copy_bf16 dst")?;
    let cnt_u32 = u32::try_from(count).map_err(|_| GpuError::Encode("count exceeds u32".into()))?;
    encoder.bind(0, src);
    encoder.bind(1, dst);
    encoder.set_u32(2, cnt_u32);
    encoder.dispatch_threadgroups(
        COPY_BF16_VEC4_KERNEL,
        count.div_ceil(4).div_ceil(256),
        1,
        256,
    )
}

/// Paired `K + V` multi-lane (`1..=8`) shift-register `ShortConv` (`rows <= 16`, `kernel_size <= 9`).
#[allow(clippy::too_many_arguments)]
pub fn encode_shortconv_kv_pair_batched(
    encoder: &Encoder<'_>,
    total_tokens: usize,
    channels: usize,
    kernel_size: usize,
    plain_scale: bool,
    k_in: &Buffer,
    v_in: &Buffer,
    k_static_weights: &Buffer,
    v_static_weights: &Buffer,
    dynamic_taps: Option<(&Buffer, &Buffer, usize)>,
    k_out: &Buffer,
    v_out: &Buffer,
    k_lanes: &[ShortConvLaneSlice<'_>],
    v_lanes: &[ShortConvLaneSlice<'_>],
) -> Result<(), GpuError> {
    if k_lanes.is_empty()
        || k_lanes.len() != v_lanes.len()
        || k_lanes.len() > MAX_BATCHED_STATE_LANES
        || total_tokens == 0
        || channels == 0
        || kernel_size == 0
        || kernel_size > 9
    {
        return Err(GpuError::Encode(
            "invalid encode_shortconv_kv_pair_batched dimensions or lane count".into(),
        ));
    }
    let io_bytes = checked_f32_bytes(total_tokens, channels, "ShortConv KV pair io")?;
    let sw_bytes = checked_f32_bytes(channels, kernel_size, "ShortConv KV pair static_w")?;
    check_buf_bytes(k_in, io_bytes, "ShortConv k_in")?;
    check_buf_bytes(v_in, io_bytes, "ShortConv v_in")?;
    check_buf_bytes(k_out, io_bytes, "ShortConv k_out")?;
    check_buf_bytes(v_out, io_bytes, "ShortConv v_out")?;
    check_buf_bytes(k_static_weights, sw_bytes, "ShortConv k_static_w")?;
    check_buf_bytes(v_static_weights, sw_bytes, "ShortConv v_static_w")?;

    let (k_dyn, v_dyn, num_heads, has_dyn) = match dynamic_taps {
        Some((kdb, vdb, nh)) => {
            if nh == 0 || !channels.is_multiple_of(nh) {
                return Err(GpuError::Encode(format!(
                    "ShortConv channels ({channels}) must be divisible by num_heads ({nh})"
                )));
            }
            let dt_bytes =
                checked_f32_bytes(total_tokens, nh * kernel_size, "ShortConv KV pair dyn")?;
            check_buf_bytes(kdb, dt_bytes, "ShortConv k_dyn")?;
            check_buf_bytes(vdb, dt_bytes, "ShortConv v_dyn")?;
            (kdb, vdb, nh, 1u32)
        }
        None => (k_static_weights, v_static_weights, 1usize, 0u32),
    };

    for slice_set in [k_lanes, v_lanes] {
        for l in slice_set {
            if l.rows == 0
                || l.rows > MAX_SHORTCONV_BATCHED_ROWS
                || l.ring_slots < kernel_size
                || l.row_offset.saturating_add(l.rows) > total_tokens
            {
                return Err(GpuError::Encode("invalid ShortConvLaneSlice bounds".into()));
            }
            check_buf_bytes(
                l.ring,
                checked_f32_bytes(l.ring_slots, channels, "ShortConv lane ring")?,
                "ShortConv lane ring",
            )?;
            let end_step = l
                .step_offset
                .checked_add(l.rows)
                .ok_or_else(|| GpuError::Encode("ShortConv step_offset overflow".into()))?;
            let _ = u32::try_from(end_step)
                .map_err(|_| GpuError::Encode("ShortConv step_offset exceeds u32".into()))?;
        }
    }

    let head_dim = channels / num_heads;
    let use_vec4 = channels.is_multiple_of(4) && kernel_size == 4 && head_dim.is_multiple_of(4);
    let params = ShortConvBatchedParams {
        channels: channels as u32,
        kernel_size: kernel_size as u32,
        num_heads: num_heads as u32,
        has_dyn,
        plain_scale: u32::from(plain_scale),
        add_residual: 0,
        num_lanes: k_lanes.len() as u32,
        use_vec4: u32::from(use_vec4),
    };

    let k_meta = BatchedLaneMeta::from_shortconv_lanes(k_lanes);
    let v_meta = BatchedLaneMeta::from_shortconv_lanes(v_lanes);

    encoder.bind(0, k_in);
    encoder.bind(1, v_in);
    encoder.bind(2, k_static_weights);
    encoder.bind(3, v_static_weights);
    encoder.bind(4, k_dyn);
    encoder.bind(5, v_dyn);
    encoder.bind(6, k_out);
    encoder.bind(7, v_out);
    let k_fb = k_lanes[0].ring;
    let v_fb = v_lanes[0].ring;
    for idx in 0..MAX_BATCHED_STATE_LANES {
        encoder.bind(8 + idx, k_lanes.get(idx).map_or(k_fb, |l| l.ring));
        encoder.bind(16 + idx, v_lanes.get(idx).map_or(v_fb, |l| l.ring));
    }
    encoder.set_bytes(24, params.as_bytes());
    encoder.set_bytes(25, k_meta.as_bytes_for(k_lanes.len()));
    encoder.set_bytes(26, v_meta.as_bytes_for(v_lanes.len()));
    if use_vec4 {
        let d4 = channels / 4;
        encoder.dispatch_threadgroups(
            SHORTCONV_KV_PAIR_BATCHED_F32_KERNEL,
            d4.div_ceil(32),
            k_lanes.len() * 2,
            32,
        )
    } else {
        encoder.dispatch_threadgroups(
            SHORTCONV_KV_PAIR_BATCHED_F32_KERNEL,
            channels.div_ceil(256),
            k_lanes.len() * 2,
            256,
        )
    }
}

/// Mix `AttnRes` depth states with half-bandwidth `BF16` `blocks` (`[num_blocks, rows, hidden_size]`
/// `u16`) + exact `FP32` `cur` (`[rows, hidden_size]`), optionally fusing post-mix `RMSNorm`
/// (`fused_rms_gamma`) when `num_queries == 1`.
#[allow(clippy::too_many_arguments)]
pub fn encode_attn_res_mix_bf16_blocks_with_scratch(
    encoder: &Encoder<'_>,
    blocks_bf16: Option<&Buffer>,
    num_blocks: usize,
    cur: &Buffer,
    queries: &Buffer,
    scratch: &Buffer,
    out: &Buffer,
    rows: usize,
    hidden_size: usize,
    num_queries: usize,
    normalize_values: bool,
    eps: f32,
    q_major: bool,
    fused_rms_gamma: Option<&Buffer>,
) -> Result<(), GpuError> {
    if rows == 0 || hidden_size == 0 || num_queries == 0 {
        return Err(GpuError::Encode(
            "AttnRes rows, hidden_size, and num_queries must be non-zero".into(),
        ));
    }
    if num_blocks + 1 > MAX_ATTN_RES_STATES || num_queries > MAX_ATTN_RES_QUERIES {
        return Err(GpuError::Encode(
            "AttnRes states or queries exceed limit".into(),
        ));
    }
    if !eps.is_finite() || eps <= 0.0 {
        return Err(GpuError::Encode(
            "AttnRes eps must be finite and positive".into(),
        ));
    }
    if fused_rms_gamma.is_some() && num_queries != 1 {
        return Err(GpuError::Encode(
            "fused_rms_gamma requires num_queries == 1".into(),
        ));
    }

    let cur_bytes = checked_f32_bytes(rows, hidden_size, "AttnRes cur")?;
    let q_bytes = checked_f32_bytes(num_queries, hidden_size, "AttnRes queries")?;
    let out_bytes = checked_f32_bytes(rows, num_queries * hidden_size, "AttnRes out")?;
    check_buf_bytes(cur, cur_bytes, "AttnRes cur")?;
    check_buf_bytes(queries, q_bytes, "AttnRes queries")?;
    check_buf_bytes(out, out_bytes, "AttnRes out")?;
    if let Some(g) = fused_rms_gamma {
        check_buf_bytes(
            g,
            checked_f32_bytes(hidden_size, 1, "AttnRes gamma")?,
            "AttnRes gamma",
        )?;
    }

    let blocks_buf = if num_blocks > 0 {
        let b = blocks_bf16.ok_or_else(|| {
            GpuError::Encode("AttnRes blocks_bf16 buffer required when num_blocks > 0".into())
        })?;
        check_buf_bytes(
            b,
            checked_f16_bytes(num_blocks, rows * hidden_size, "AttnRes blocks_bf16")?,
            "AttnRes blocks_bf16",
        )?;
        b
    } else {
        cur
    };

    let threads = rmsnorm_lanes(hidden_size).min(256);
    let can_fuse_rms_in_mix = fused_rms_gamma.is_some()
        && hidden_size.is_multiple_of(4)
        && (hidden_size / 4) <= threads * 8;
    let can_single_read_reg_mix = rows > 32
        && ((num_queries == 1 && num_blocks < MAX_ATTN_RES_STATES)
            || ((2..=4).contains(&num_queries) && num_blocks < 32))
        && hidden_size.is_multiple_of(4)
        && (hidden_size / 4) <= threads * 3;

    let use_two_pass = fused_rms_gamma.is_none()
        && !can_single_read_reg_mix
        && rows <= 16
        && num_blocks >= 4
        && hidden_size >= 512
        && hidden_size.is_multiple_of(4)
        && scratch.len() >= rows * ATTN_RES_SPLIT_SCRATCH_FLOATS_PER_ROW * 4;

    if use_two_pass {
        let params = AttnResParams {
            rows: rows as u32,
            hidden_size: hidden_size as u32,
            num_blocks: num_blocks as u32,
            num_queries: num_queries as u32,
            normalize_values: u32::from(normalize_values),
            eps,
            q_major: u32::from(q_major),
            fuse_flags: 0,
        };

        encoder.bind(0, blocks_buf);
        encoder.bind(1, cur);
        encoder.bind(2, queries);
        encoder.bind(3, scratch);
        encoder.set_bytes(4, params.as_bytes());
        encoder.dispatch_threadgroups(
            ATTN_RES_SCORES_BF16_F32_KERNEL,
            num_blocks + 1,
            rows,
            128,
        )?;

        encoder.bind(0, blocks_buf);
        encoder.bind(1, cur);
        encoder.bind(2, scratch);
        encoder.bind(3, out);
        encoder.set_bytes(4, params.as_bytes());
        return encoder.dispatch_threadgroups(
            ATTN_RES_COMBINE_BF16_F32_KERNEL,
            (hidden_size / 4).div_ceil(64),
            rows,
            64,
        );
    }

    let params = AttnResParams {
        rows: rows as u32,
        hidden_size: hidden_size as u32,
        num_blocks: num_blocks as u32,
        num_queries: num_queries as u32,
        normalize_values: u32::from(normalize_values),
        eps,
        q_major: u32::from(q_major),
        fuse_flags: u32::from(can_fuse_rms_in_mix),
    };

    encoder.bind(0, blocks_buf);
    encoder.bind(1, cur);
    encoder.bind(2, queries);
    encoder.bind(3, out);
    encoder.bind(4, fused_rms_gamma.unwrap_or(queries));
    encoder.set_bytes(5, params.as_bytes());
    encoder.dispatch_threadgroups(ATTN_RES_MIX_BF16_F32_KERNEL, rows, 1, threads)?;

    if let Some(gamma) = fused_rms_gamma.filter(|_| !can_fuse_rms_in_mix) {
        super::encode_rmsnorm(encoder, out, gamma, out, hidden_size, rows, eps)?;
    }
    Ok(())
}

/// Mix exact `FP32` `AttnRes` depth states (`blocks` + `cur`), fusing post-mix `RMSNorm`
/// (`fused_rms_gamma`) in-register when `num_queries == 1` and `fused_rms_gamma.is_some()`.
#[allow(clippy::too_many_arguments)]
pub fn encode_attn_res_mix_f32_with_optional_rmsnorm(
    encoder: &Encoder<'_>,
    blocks: Option<&Buffer>,
    num_blocks: usize,
    cur: &Buffer,
    queries: &Buffer,
    scratch: &Buffer,
    out: &Buffer,
    rows: usize,
    hidden_size: usize,
    num_queries: usize,
    normalize_values: bool,
    eps: f32,
    q_major: bool,
    fused_rms_gamma: Option<&Buffer>,
) -> Result<(), GpuError> {
    let Some(gamma) = fused_rms_gamma else {
        return super::loop_ops::encode_attn_res_mix_with_scratch(
            encoder,
            blocks,
            num_blocks,
            cur,
            queries,
            scratch,
            out,
            rows,
            hidden_size,
            num_queries,
            normalize_values,
            eps,
            q_major,
        );
    };

    if rows == 0 || hidden_size == 0 || num_queries != 1 {
        return Err(GpuError::Encode(
            "encode_attn_res_mix_f32_with_optional_rmsnorm fused RMSNorm requires rows > 0, hidden_size > 0, num_queries == 1".into(),
        ));
    }
    if num_blocks + 1 > MAX_ATTN_RES_STATES {
        return Err(GpuError::Encode("AttnRes states exceed limit".into()));
    }
    if !eps.is_finite() || eps <= 0.0 {
        return Err(GpuError::Encode(
            "AttnRes eps must be finite and positive".into(),
        ));
    }

    let io_bytes = checked_f32_bytes(rows, hidden_size, "AttnRes io")?;
    let g_bytes = checked_f32_bytes(hidden_size, 1, "AttnRes gamma")?;
    check_buf_bytes(cur, io_bytes, "AttnRes cur")?;
    check_buf_bytes(queries, g_bytes, "AttnRes queries")?;
    check_buf_bytes(out, io_bytes, "AttnRes out")?;
    check_buf_bytes(gamma, g_bytes, "AttnRes gamma")?;

    let blocks_buf = if num_blocks > 0 {
        let b = blocks.ok_or_else(|| {
            GpuError::Encode("AttnRes blocks buffer required when num_blocks > 0".into())
        })?;
        check_buf_bytes(
            b,
            checked_f32_bytes(num_blocks, rows * hidden_size, "AttnRes blocks")?,
            "AttnRes blocks",
        )?;
        b
    } else {
        cur
    };

    let threads = rmsnorm_lanes(hidden_size).min(256);
    let can_fuse_rms_in_mix = hidden_size.is_multiple_of(4) && (hidden_size / 4) <= threads * 8;
    let pad1 = 2u32 | u32::from(can_fuse_rms_in_mix);

    let params = AttnResParams {
        rows: rows as u32,
        hidden_size: hidden_size as u32,
        num_blocks: num_blocks as u32,
        num_queries: 1,
        normalize_values: u32::from(normalize_values),
        eps,
        q_major: u32::from(q_major),
        fuse_flags: pad1,
    };

    encoder.bind(0, blocks_buf);
    encoder.bind(1, cur);
    encoder.bind(2, queries);
    encoder.bind(3, out);
    encoder.bind(4, gamma);
    encoder.set_bytes(5, params.as_bytes());
    encoder.dispatch_threadgroups(ATTN_RES_MIX_BF16_F32_KERNEL, rows, 1, threads)?;

    if !can_fuse_rms_in_mix {
        super::encode_rmsnorm(encoder, out, gamma, out, hidden_size, rows, eps)?;
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// 3. Batched 3-Way BF16 Loop Controllers & Batched RMSNorm
// ---------------------------------------------------------------------------

/// Fused 3-dispatch (`rms_concat_batched -> down_batched -> mix_batched`) execution of
/// `gates` (`1..=4`, typically `3` for `(attn, k, v)`) BF16 loop controllers using exact FP32
/// activations on `w_down`.
#[allow(clippy::too_many_arguments)]
pub fn encode_loop_controllers_bf16_batched(
    encoder: &Encoder<'_>,
    cur: &Buffer,
    msg: &Buffer,
    concat_scratch: &Buffer,
    gate_scratch: &Buffer,
    w_down: &Buffer,
    w_forget: &Buffer,
    w_gain: &Buffer,
    out: &Buffer,
    rows: usize,
    hidden_size: usize,
    rank: usize,
    gates: usize,
    shared_cur: bool,
    eps: f32,
) -> Result<(), GpuError> {
    encode_loop_controllers_bf16_batched_with_f16_down(
        encoder,
        cur,
        msg,
        concat_scratch,
        gate_scratch,
        w_down,
        w_forget,
        w_gain,
        out,
        rows,
        hidden_size,
        rank,
        gates,
        shared_cur,
        eps,
        false,
    )
}

/// Like [`encode_loop_controllers_bf16_batched`], optionally enabling fused FP16
/// `loop_rms_concat_batched_f16` + Apple10 Metal 4 TensorOps `loop_down_bf16_f16a_batched_tensor`
/// when `allow_f16_down` is `true` and `rows >= 16`.
#[allow(clippy::too_many_arguments)]
pub fn encode_loop_controllers_bf16_batched_with_f16_down(
    encoder: &Encoder<'_>,
    cur: &Buffer,
    msg: &Buffer,
    concat_scratch: &Buffer,
    gate_scratch: &Buffer,
    w_down: &Buffer,
    w_forget: &Buffer,
    w_gain: &Buffer,
    out: &Buffer,
    rows: usize,
    hidden_size: usize,
    rank: usize,
    gates: usize,
    shared_cur: bool,
    eps: f32,
    allow_f16_down: bool,
) -> Result<(), GpuError> {
    if rows == 0
        || hidden_size == 0
        || rank == 0
        || rank > MAX_LOOP_CTRL_RANK
        || gates == 0
        || gates > 4
        || !eps.is_finite()
        || eps <= 0.0
    {
        return Err(GpuError::Encode(
            "invalid encode_loop_controllers_bf16_batched parameters".into(),
        ));
    }
    let single_io = checked_f32_bytes(rows, hidden_size, "batched ctrl single_io")?;
    let multi_io = checked_f32_bytes(gates * rows, hidden_size, "batched ctrl multi_io")?;
    let concat_bytes = checked_f32_bytes(gates * rows, 2 * hidden_size, "batched ctrl concat")?;
    let gate_bytes = checked_f32_bytes(gates * rows, rank, "batched ctrl gate")?;
    let wd_bytes = checked_f16_bytes(gates * rank, 2 * hidden_size, "batched ctrl w_down")?;
    let wfg_bytes = checked_f16_bytes(gates * hidden_size, rank, "batched ctrl w_fg")?;

    check_buf_bytes(
        cur,
        if shared_cur { single_io } else { multi_io },
        "batched ctrl cur",
    )?;
    check_buf_bytes(msg, multi_io, "batched ctrl msg")?;
    check_buf_bytes(concat_scratch, concat_bytes, "batched ctrl concat_scratch")?;
    check_buf_bytes(gate_scratch, gate_bytes, "batched ctrl gate_scratch")?;
    check_buf_bytes(w_down, wd_bytes, "batched ctrl w_down")?;
    check_buf_bytes(w_forget, wfg_bytes, "batched ctrl w_forget")?;
    check_buf_bytes(w_gain, wfg_bytes, "batched ctrl w_gain")?;
    check_buf_bytes(out, multi_io, "batched ctrl out")?;

    // 1. Batched RMSNorm + concat (`[gates, rows, 2 * hidden_size]`):
    let two_d = 2 * hidden_size;
    let use_tensor_mix = allow_f16_down
        && rows >= 2
        && encoder.device.supports_bf16_f16a_tensor_matmul()
        && encoder
            .device
            .pipelines
            .contains_key(LOOP_DOWN_BF16_F16A_BATCHED_ROW_F16OUT_KERNEL)
        && encoder
            .device
            .pipelines
            .contains_key(LOOP_DOWN_BF16_F16A_BATCHED_F16OUT_TENSOR_KERNEL)
        && encoder
            .device
            .pipelines
            .contains_key(LOOP_CONTROLLER_MIX_BF16_F16A_BATCHED_TENSOR_KERNEL)
        && encoder
            .device
            .pipelines
            .contains_key(LOOP_CONTROLLER_MIX_BF16_F16A_BATCHED_TENSOR_M16_KERNEL);
    let use_tensor_down = use_tensor_mix
        || (allow_f16_down
            && rows >= 16
            && two_d > 128
            && encoder.device.supports_bf16_f16a_tensor_matmul());
    let shared_cur_mode: u32 = if !shared_cur {
        0
    } else if rows <= 16 {
        2
    } else {
        1
    };
    let rms_params = LoopRmsConcatBatchedParams {
        rows: rows as u32,
        hidden_size: hidden_size as u32,
        gates: gates as u32,
        shared_cur: shared_cur_mode,
        eps,
        pad0: 0,
        pad1: 0,
        pad2: 0,
    };

    encoder.bind(0, cur);
    encoder.bind(1, msg);
    encoder.bind(2, concat_scratch);
    encoder.set_bytes(3, rms_params.as_bytes());
    encoder.dispatch_threadgroups(
        if use_tensor_down {
            LOOP_RMS_CONCAT_BATCHED_F16_KERNEL
        } else {
            LOOP_RMS_CONCAT_BATCHED_F32_KERNEL
        },
        rows,
        if shared_cur_mode == 1 { 1 } else { gates },
        rmsnorm_lanes(hidden_size),
    )?;

    // 2. Batched BF16 `down` (`[gates, rows, 2 * hidden_size] -> [gates, rows, rank]`):
    encoder.bind(0, concat_scratch);
    encoder.bind(1, w_down);
    encoder.bind(2, gate_scratch);
    encoder.set_u32x4(3, [rows as u32, rank as u32, two_d as u32, gates as u32]);
    if use_tensor_mix {
        let m16_tgs = rank.div_ceil(32) * rows.div_ceil(16) * gates;
        if rows > 128 && rank >= 32 {
            encoder.dispatch_threadgroups3d(
                LOOP_DOWN_BF16_F16A_BATCHED_F16OUT_TENSOR_KERNEL,
                rank.div_ceil(32),
                rows.div_ceil(64),
                gates,
                128,
            )?;
        } else if rows > 32 && rank >= 32 && m16_tgs >= 18 {
            encoder.dispatch_threadgroups3d(
                LOOP_DOWN_BF16_F16A_BATCHED_F16OUT_TENSOR_M16_KERNEL,
                rank.div_ceil(32),
                rows.div_ceil(16),
                gates,
                32,
            )?;
        } else if (4..=32).contains(&rows)
            && rank >= 8
            && two_d >= 512
            && encoder
                .device
                .pipelines
                .contains_key(LOOP_DOWN_BF16_F16A_BATCHED_F16OUT_TENSOR_SK4_M16_KERNEL)
        {
            let sk_tgs = rank.div_ceil(8) * rows.div_ceil(16) * gates;
            let use_sk8 = sk_tgs <= 64
                && two_d >= 1024
                && encoder
                    .device
                    .pipelines
                    .contains_key(LOOP_DOWN_BF16_F16A_BATCHED_F16OUT_TENSOR_SK8_M16_KERNEL);
            encoder.dispatch_threadgroups3d(
                if use_sk8 {
                    LOOP_DOWN_BF16_F16A_BATCHED_F16OUT_TENSOR_SK8_M16_KERNEL
                } else {
                    LOOP_DOWN_BF16_F16A_BATCHED_F16OUT_TENSOR_SK4_M16_KERNEL
                },
                rank.div_ceil(8),
                rows.div_ceil(16),
                gates,
                if use_sk8 { 256 } else { 128 },
            )?;
        } else {
            let split_k = rank < 256 && two_d >= 256;
            let gx = if split_k { rank } else { rank.div_ceil(4) };
            encoder.dispatch_threadgroups3d(
                LOOP_DOWN_BF16_F16A_BATCHED_ROW_F16OUT_KERNEL,
                gx,
                rows.div_ceil(8),
                gates,
                128,
            )?;
        }
    } else if use_tensor_down {
        if rows <= 32 || rank <= 32 {
            encoder.dispatch_threadgroups3d(
                LOOP_DOWN_BF16_F16A_BATCHED_TENSOR_M16_KERNEL,
                rank.div_ceil(32),
                rows.div_ceil(16),
                gates,
                32,
            )?;
        } else {
            encoder.dispatch_threadgroups3d(
                LOOP_DOWN_BF16_F16A_BATCHED_TENSOR_KERNEL,
                rank.div_ceil(64),
                rows.div_ceil(32),
                gates,
                128,
            )?;
        }
    } else if rows <= 16 || (rank.div_ceil(16) * rows.div_ceil(16) * gates) < 16 {
        let split_k = rank < 256 && two_d >= 256;
        let gx = if split_k { rank } else { rank.div_ceil(4) };
        encoder.dispatch_threadgroups3d(
            LOOP_DOWN_BF16_BATCHED_ROW_F32_KERNEL,
            gx,
            rows.div_ceil(8),
            gates,
            128,
        )?;
    } else {
        encoder.dispatch_threadgroups3d(
            LOOP_DOWN_BF16_BATCHED_F32_MMA_KERNEL,
            rank.div_ceil(16),
            rows.div_ceil(16),
            gates,
            128,
        )?;
    }

    // 3. Batched BF16 `forget + gain + tanh mix`:
    let mix_params = LoopControllerMixBatchedParams {
        rows: rows as u32,
        hidden_size: hidden_size as u32,
        rank: rank as u32,
        gates: gates as u32,
        shared_cur: u32::from(shared_cur),
        pad0: 0,
        pad1: 0,
        pad2: 0,
    };

    encoder.bind(0, cur);
    encoder.bind(1, msg);
    encoder.bind(2, gate_scratch);
    encoder.bind(3, w_forget);
    encoder.bind(4, w_gain);
    encoder.bind(5, out);
    encoder.set_bytes(6, mix_params.as_bytes());
    if use_tensor_mix {
        if rows <= 32 || hidden_size <= 32 {
            encoder.dispatch_threadgroups3d(
                LOOP_CONTROLLER_MIX_BF16_F16A_BATCHED_TENSOR_M16_KERNEL,
                hidden_size.div_ceil(32),
                rows.div_ceil(16),
                gates,
                32,
            )
        } else {
            encoder.dispatch_threadgroups3d(
                LOOP_CONTROLLER_MIX_BF16_F16A_BATCHED_TENSOR_KERNEL,
                hidden_size.div_ceil(64),
                rows.div_ceil(32),
                gates,
                128,
            )
        }
    } else if rows == 1 && rank.is_multiple_of(8) {
        encoder.dispatch_threadgroups3d(
            LOOP_CONTROLLER_MIX_BF16_BATCHED_R1_KERNEL,
            hidden_size.div_ceil(16),
            1,
            gates,
            128,
        )
    } else if rows <= 16 {
        encoder.dispatch_threadgroups3d(
            LOOP_CONTROLLER_MIX_BF16_BATCHED_MMA_R8_KERNEL,
            hidden_size.div_ceil(32),
            rows.div_ceil(8),
            gates,
            128,
        )
    } else {
        encoder.dispatch_threadgroups3d(
            LOOP_CONTROLLER_MIX_BF16_BATCHED_MMA_KERNEL,
            hidden_size.div_ceil(32),
            rows.div_ceil(32),
            gates,
            128,
        )
    }
}

#[derive(Clone, Copy)]
struct AffineSgTensorKernels {
    bits: usize,
    op_label: &'static str,
    sk4_r8: &'static str,
    sk8_r8: &'static str,
    sk4_m16: &'static str,
    sk8_m16: &'static str,
    sk4_m32: &'static str,
    sk4_r32: &'static str,
    sk8_r32: &'static str,
    legacy_m32: Option<&'static str>,
}

const Q4_SG_TENSOR_KERNELS: AffineSgTensorKernels = AffineSgTensorKernels {
    bits: 4,
    op_label: "q4_matmul_tensor",
    sk4_r8: Q4_MATMUL_SG_TENSOR_SK4_R8_KERNEL,
    sk8_r8: Q4_MATMUL_SG_TENSOR_SK8_R8_KERNEL,
    sk4_m16: Q4_MATMUL_SG_TENSOR_SK4_M16_KERNEL,
    sk8_m16: Q4_MATMUL_SG_TENSOR_SK8_M16_KERNEL,
    sk4_m32: Q4_MATMUL_SG_TENSOR_SK4_M32_KERNEL,
    sk4_r32: Q4_MATMUL_SG_TENSOR_SK4_R32_KERNEL,
    sk8_r32: Q4_MATMUL_SG_TENSOR_SK8_R32_KERNEL,
    legacy_m32: None,
};

const Q5_SG_TENSOR_KERNELS: AffineSgTensorKernels = AffineSgTensorKernels {
    bits: 5,
    op_label: "q5_matmul_tensor",
    sk4_r8: Q5_MATMUL_SG_TENSOR_SK4_R8_KERNEL,
    sk8_r8: Q5_MATMUL_SG_TENSOR_SK8_R8_KERNEL,
    sk4_m16: Q5_MATMUL_SG_TENSOR_SK4_M16_KERNEL,
    sk8_m16: Q5_MATMUL_SG_TENSOR_SK8_M16_KERNEL,
    sk4_m32: Q5_MATMUL_SG_TENSOR_SK4_M32_KERNEL,
    sk4_r32: Q5_MATMUL_SG_TENSOR_SK4_R32_KERNEL,
    sk8_r32: Q5_MATMUL_SG_TENSOR_SK8_R32_KERNEL,
    legacy_m32: None,
};

const Q6_SG_TENSOR_KERNELS: AffineSgTensorKernels = AffineSgTensorKernels {
    bits: 6,
    op_label: "q6_matmul_tensor",
    sk4_r8: Q6_MATMUL_SG_TENSOR_SK4_R8_KERNEL,
    sk8_r8: Q6_MATMUL_SG_TENSOR_SK8_R8_KERNEL,
    sk4_m16: Q6_MATMUL_SG_TENSOR_SK4_M16_KERNEL,
    sk8_m16: Q6_MATMUL_SG_TENSOR_SK8_M16_KERNEL,
    sk4_m32: Q6_MATMUL_SG_TENSOR_SK4_M32_KERNEL,
    sk4_r32: Q6_MATMUL_SG_TENSOR_SK4_R32_KERNEL,
    sk8_r32: Q6_MATMUL_SG_TENSOR_SK8_R32_KERNEL,
    legacy_m32: Some(Q6_MATMUL_SG_TENSOR_M32_KERNEL),
};

const Q8_SG_TENSOR_KERNELS: AffineSgTensorKernels = AffineSgTensorKernels {
    bits: 8,
    op_label: "q8_matmul_tensor",
    sk4_r8: Q8_MATMUL_SG_TENSOR_SK4_R8_KERNEL,
    sk8_r8: Q8_MATMUL_SG_TENSOR_SK8_R8_KERNEL,
    sk4_m16: Q8_MATMUL_SG_TENSOR_SK4_M16_KERNEL,
    sk8_m16: Q8_MATMUL_SG_TENSOR_SK8_M16_KERNEL,
    sk4_m32: Q8_MATMUL_SG_TENSOR_SK4_M32_KERNEL,
    sk4_r32: Q8_MATMUL_SG_TENSOR_SK4_R32_KERNEL,
    sk8_r32: Q8_MATMUL_SG_TENSOR_SK8_R32_KERNEL,
    legacy_m32: Some(Q8_MATMUL_SG_TENSOR_M32_KERNEL),
};

fn has_any_affine_sg_tensor(
    encoder: &Encoder<'_>,
    spec: AffineSgTensorKernels,
    rows: usize,
) -> bool {
    let p = &encoder.device.pipelines;
    let has_m32 = p.contains_key(spec.sk4_m32)
        || spec.legacy_m32.is_some_and(|k| p.contains_key(k))
        || ((17..=32).contains(&rows)
            && (p.contains_key(spec.sk4_r32) || p.contains_key(spec.sk8_r32)));
    let has_m16 = rows <= 16 && (p.contains_key(spec.sk4_m16) || p.contains_key(spec.sk8_m16));
    let has_r8 = rows <= 8 && (p.contains_key(spec.sk4_r8) || p.contains_key(spec.sk8_r8));
    has_r8 || has_m16 || has_m32
}

#[allow(clippy::too_many_arguments)]
fn encode_affine_g64_cooperative_tensor_f16(
    encoder: &Encoder<'_>,
    bits: usize,
    shape: super::TensorMatmulShape,
    x_half: &Buffer,
    packed: &Buffer,
    scales: &Buffer,
    biases: &Buffer,
    out: &Buffer,
) -> Result<(), GpuError> {
    match bits {
        4 => {
            super::encode_q4_matmul_tensor_f16(encoder, shape, x_half, packed, scales, biases, out)
        }
        5 => super::relpos_prefill::encode_q5_matmul_tensor_f16(
            encoder, shape, x_half, packed, scales, biases, out,
        ),
        6 => {
            super::encode_q6_matmul_tensor_f16(encoder, shape, x_half, packed, scales, biases, out)
        }
        8 => {
            super::encode_q8_matmul_tensor_f16(encoder, shape, x_half, packed, scales, biases, out)
        }
        _ => unreachable!(),
    }
}

fn check_buf_align(buf: &Buffer, align: usize, name: &str, op: &str) -> Result<(), GpuError> {
    if !buf.span.start().is_multiple_of(align) {
        return Err(GpuError::Encode(format!(
            "{op} {name} needs a {align}-byte aligned offset"
        )));
    }
    Ok(())
}

const fn affine_packed_align(bits: usize) -> usize {
    match bits {
        8 => 16, // `device const uint4*` in `nn_linear_tensor.metal`
        4 => 8,  // `device const uint2*` in `nn_linear_tensor.metal`
        _ => 4,  // `device const uint*` (`Q5G64` / `Q6G64`)
    }
}

#[allow(clippy::too_many_arguments)]
fn encode_affine_g64_matmul_tensor_f16_fast_inner(
    encoder: &Encoder<'_>,
    spec: AffineSgTensorKernels,
    shape: super::TensorMatmulShape,
    x_half: &Buffer,
    zero_padded_rows: Option<usize>,
    packed: &Buffer,
    scales: &Buffer,
    biases: &Buffer,
    out: &Buffer,
) -> Result<(), GpuError> {
    check_buf_align(x_half, 8, "x_half", spec.op_label)?;
    check_buf_align(
        packed,
        affine_packed_align(spec.bits),
        "packed",
        spec.op_label,
    )?;
    check_buf_align(scales, size_of::<u16>(), "scales", spec.op_label)?;
    check_buf_align(biases, size_of::<u16>(), "biases", spec.op_label)?;
    let out_align = if shape.out_features.is_multiple_of(4) {
        16
    } else {
        size_of::<f32>()
    };
    check_buf_align(out, out_align, "out", spec.op_label)?;
    let x_needed = shape
        .rows
        .checked_mul(shape.in_features)
        .and_then(|n| n.checked_mul(2))
        .ok_or_else(|| GpuError::Encode(format!("{} x_half byte overflow", spec.op_label)))?;
    check_buf_bytes(x_half, x_needed, spec.op_label)?;
    let w_needed = shape
        .out_features
        .checked_mul((shape.in_features / 64) * (spec.bits * 8))
        .ok_or_else(|| GpuError::Encode(format!("{} packed byte overflow", spec.op_label)))?;
    check_buf_bytes(packed, w_needed, spec.op_label)?;
    let sb_needed = shape
        .out_features
        .checked_mul(shape.in_features / 64)
        .and_then(|n| n.checked_mul(2))
        .ok_or_else(|| GpuError::Encode(format!("{} scales byte overflow", spec.op_label)))?;
    check_buf_bytes(scales, sb_needed, spec.op_label)?;
    check_buf_bytes(biases, sb_needed, spec.op_label)?;
    check_buf_bytes(
        out,
        checked_f32_bytes(shape.rows, shape.out_features, spec.op_label)?,
        spec.op_label,
    )?;

    if shape.rows <= 8 {
        let use_sk8 = shape.out_features <= 2560
            && (shape.in_features / 64) >= 16
            && encoder.device.pipelines.contains_key(spec.sk8_r8);
        if use_sk8 || encoder.device.pipelines.contains_key(spec.sk4_r8) {
            let (kernel, threads) = if use_sk8 {
                (spec.sk8_r8, 256)
            } else {
                (spec.sk4_r8, 128)
            };
            encoder.bind(0, x_half);
            encoder.bind(1, packed);
            encoder.bind(2, scales);
            encoder.bind(3, biases);
            encoder.bind(4, out);
            encoder.set_u32x4(5, shape.config());
            return encoder.dispatch_threadgroups(
                kernel,
                shape.out_features.div_ceil(32),
                1,
                threads,
            );
        }
    }
    if shape.rows <= 16 {
        let use_sk8 = shape.out_features <= 2560
            && (shape.in_features / 64) >= 16
            && encoder.device.pipelines.contains_key(spec.sk8_m16);
        let has_sk4_m16 = encoder.device.pipelines.contains_key(spec.sk4_m16)
            && (spec.legacy_m32 != Some(Q8_MATMUL_SG_TENSOR_M32_KERNEL)
                || shape.in_features >= 1024
                || !encoder
                    .device
                    .pipelines
                    .contains_key(Q8_MATMUL_SG_TENSOR_M32_KERNEL));
        if use_sk8 || has_sk4_m16 {
            let (kernel, threads) = if use_sk8 {
                (spec.sk8_m16, 256)
            } else {
                (spec.sk4_m16, 128)
            };
            encoder.bind(0, x_half);
            encoder.bind(1, packed);
            encoder.bind(2, scales);
            encoder.bind(3, biases);
            encoder.bind(4, out);
            encoder.set_u32x4(5, shape.config());
            return encoder.dispatch_threadgroups(
                kernel,
                shape.out_features.div_ceil(32),
                1,
                threads,
            );
        }
    }
    if (17..=32).contains(&shape.rows) {
        let use_sk8_r32 = shape.out_features <= 2560
            && (shape.in_features / 64) >= 16
            && encoder.device.pipelines.contains_key(spec.sk8_r32);
        if use_sk8_r32 || encoder.device.pipelines.contains_key(spec.sk4_r32) {
            let (kernel, threads) = if use_sk8_r32 {
                (spec.sk8_r32, 256)
            } else {
                (spec.sk4_r32, 128)
            };
            encoder.bind(0, x_half);
            encoder.bind(1, packed);
            encoder.bind(2, scales);
            encoder.bind(3, biases);
            encoder.bind(4, out);
            encoder.set_u32x4(5, shape.config());
            return encoder.dispatch_threadgroups(
                kernel,
                shape.out_features.div_ceil(32),
                1,
                threads,
            );
        }
    }
    if shape.rows <= 32 && encoder.device.pipelines.contains_key(spec.sk4_m32) {
        let m_tiles = shape.rows.div_ceil(16).max(1);
        encoder.bind(0, x_half);
        encoder.bind(1, packed);
        encoder.bind(2, scales);
        encoder.bind(3, biases);
        encoder.bind(4, out);
        encoder.set_u32x4(5, shape.config());
        return encoder.dispatch_threadgroups(
            spec.sk4_m32,
            shape.out_features.div_ceil(32) * m_tiles,
            1,
            128,
        );
    }
    if shape.rows <= 32 {
        if let Some(legacy_m32) = spec
            .legacy_m32
            .filter(|&k| encoder.device.pipelines.contains_key(k))
        {
            let threads = if shape.rows <= 16 { 64 } else { 128 };
            encoder.bind(0, x_half);
            encoder.bind(1, packed);
            encoder.bind(2, scales);
            encoder.bind(3, biases);
            encoder.bind(4, out);
            encoder.set_u32x4(5, shape.config());
            return encoder.dispatch_threadgroups(
                legacy_m32,
                shape.out_features.div_ceil(64),
                1,
                threads,
            );
        }
    }

    let rem = shape.rows % 128;
    let needs_unpadded_tail_split =
        zero_padded_rows.is_some_and(|zp| zp < super::q4_tensor_padded_rows(shape.rows));
    if shape.rows > 128
        && (1..=32).contains(&rem)
        && (shape.out_features >= 4096 || needs_unpadded_tail_split)
        && has_any_affine_sg_tensor(encoder, spec, rem)
    {
        let full_rows = shape.rows - rem;
        let full_shape =
            super::TensorMatmulShape::new(full_rows, shape.out_features, shape.in_features)?;
        encode_affine_g64_cooperative_tensor_f16(
            encoder, spec.bits, full_shape, x_half, packed, scales, biases, out,
        )?;
        let x_tail = x_half.byte_slice(
            full_rows * shape.in_features * 2,
            rem * shape.in_features * 2,
        )?;
        let out_tail = out.byte_slice(
            full_rows * shape.out_features * 4,
            rem * shape.out_features * 4,
        )?;
        let rem_shape = super::TensorMatmulShape::new(rem, shape.out_features, shape.in_features)?;
        return encode_affine_g64_matmul_tensor_f16_fast_inner(
            encoder,
            spec,
            rem_shape,
            &x_tail,
            Some(rem),
            packed,
            scales,
            biases,
            &out_tail,
        );
    }

    if let Some(zp) = zero_padded_rows {
        let min_padded = super::q4_tensor_padded_rows(shape.rows);
        if zp < min_padded {
            return Err(GpuError::Encode(format!(
                "RawF16Act has zero_padded_rows={zp} < required {min_padded}"
            )));
        }
    }
    encode_affine_g64_cooperative_tensor_f16(
        encoder, spec.bits, shape, x_half, packed, scales, biases, out,
    )
}

/// Dispatch Apple10 small-M (`rows <= 32` or `rows > 128` `1..=32` tail) `q4_matmul_sg_tensor_sk*`
/// when compiled, otherwise delegating to [`super::encode_q4_matmul_tensor_f16`].
#[allow(clippy::too_many_arguments)]
pub fn encode_q4_matmul_tensor_f16_fast(
    encoder: &Encoder<'_>,
    shape: super::TensorMatmulShape,
    x_half: &Buffer,
    packed: &Buffer,
    scales: &Buffer,
    biases: &Buffer,
    out: &Buffer,
) -> Result<(), GpuError> {
    encode_affine_g64_matmul_tensor_f16_fast_inner(
        encoder,
        Q4_SG_TENSOR_KERNELS,
        shape,
        x_half,
        None,
        packed,
        scales,
        biases,
        out,
    )
}

/// Typed [`super::activation::RawF16Act`] wrapper around [`encode_q4_matmul_tensor_f16_fast`],
/// requiring only `x_half.rows()` for `sg_tensor` (`rows <= 32` and `128 * k + (1..=32)` tail splits)
/// while enforcing `q4_tensor_padded_rows(rows)` on cooperative `matmul_tensor` fallbacks.
#[allow(clippy::too_many_arguments)]
pub fn encode_q4_matmul_tensor_f16_fast_typed(
    encoder: &Encoder<'_>,
    out_features: usize,
    x_half: &super::activation::RawF16Act,
    packed: &Buffer,
    scales: &Buffer,
    biases: &Buffer,
    out: &Buffer,
) -> Result<(), GpuError> {
    let shape = super::TensorMatmulShape::new(x_half.rows(), out_features, x_half.cols())?;
    encode_affine_g64_matmul_tensor_f16_fast_inner(
        encoder,
        Q4_SG_TENSOR_KERNELS,
        shape,
        x_half.buf(),
        Some(x_half.zero_padded_rows()),
        packed,
        scales,
        biases,
        out,
    )
}

/// Dispatch Apple10 small-M (`rows <= 32` or `rows > 128` `1..=32` tail) `q5_matmul_sg_tensor_sk*`
/// when compiled, otherwise delegating to [`super::relpos_prefill::encode_q5_matmul_tensor_f16`].
#[allow(clippy::too_many_arguments)]
pub fn encode_q5_matmul_tensor_f16_fast(
    encoder: &Encoder<'_>,
    shape: super::TensorMatmulShape,
    x_half: &Buffer,
    packed: &Buffer,
    scales: &Buffer,
    biases: &Buffer,
    out: &Buffer,
) -> Result<(), GpuError> {
    encode_affine_g64_matmul_tensor_f16_fast_inner(
        encoder,
        Q5_SG_TENSOR_KERNELS,
        shape,
        x_half,
        None,
        packed,
        scales,
        biases,
        out,
    )
}

/// Typed [`super::activation::RawF16Act`] wrapper around [`encode_q5_matmul_tensor_f16_fast`],
/// requiring only `x_half.rows()` for `sg_tensor` (`rows <= 32` and `128 * k + (1..=32)` tail splits)
/// while enforcing `q4_tensor_padded_rows(rows)` on cooperative `matmul_tensor` fallbacks.
#[allow(clippy::too_many_arguments)]
pub fn encode_q5_matmul_tensor_f16_fast_typed(
    encoder: &Encoder<'_>,
    out_features: usize,
    x_half: &super::activation::RawF16Act,
    packed: &Buffer,
    scales: &Buffer,
    biases: &Buffer,
    out: &Buffer,
) -> Result<(), GpuError> {
    let shape = super::TensorMatmulShape::new(x_half.rows(), out_features, x_half.cols())?;
    encode_affine_g64_matmul_tensor_f16_fast_inner(
        encoder,
        Q5_SG_TENSOR_KERNELS,
        shape,
        x_half.buf(),
        Some(x_half.zero_padded_rows()),
        packed,
        scales,
        biases,
        out,
    )
}

/// Dispatch Apple10 small-M (`rows <= 32` or `rows > 128` `1..=32` tail) `q6_matmul_sg_tensor_*`
/// when compiled, otherwise delegating to [`super::encode_q6_matmul_tensor_f16`] (`_m32` / `_m64` / `m128`).
#[allow(clippy::too_many_arguments)]
pub fn encode_q6_matmul_tensor_f16_fast(
    encoder: &Encoder<'_>,
    shape: super::TensorMatmulShape,
    x_half: &Buffer,
    packed: &Buffer,
    scales: &Buffer,
    biases: &Buffer,
    out: &Buffer,
) -> Result<(), GpuError> {
    encode_affine_g64_matmul_tensor_f16_fast_inner(
        encoder,
        Q6_SG_TENSOR_KERNELS,
        shape,
        x_half,
        None,
        packed,
        scales,
        biases,
        out,
    )
}

/// Typed [`super::activation::RawF16Act`] wrapper around [`encode_q6_matmul_tensor_f16_fast`],
/// requiring only `x_half.rows()` for `sg_tensor` (`rows <= 32` and `128 * k + (1..=32)` tail splits)
/// while enforcing `q4_tensor_padded_rows(rows)` on cooperative `matmul_tensor` fallbacks.
#[allow(clippy::too_many_arguments)]
pub fn encode_q6_matmul_tensor_f16_fast_typed(
    encoder: &Encoder<'_>,
    out_features: usize,
    x_half: &super::activation::RawF16Act,
    packed: &Buffer,
    scales: &Buffer,
    biases: &Buffer,
    out: &Buffer,
) -> Result<(), GpuError> {
    let shape = super::TensorMatmulShape::new(x_half.rows(), out_features, x_half.cols())?;
    encode_affine_g64_matmul_tensor_f16_fast_inner(
        encoder,
        Q6_SG_TENSOR_KERNELS,
        shape,
        x_half.buf(),
        Some(x_half.zero_padded_rows()),
        packed,
        scales,
        biases,
        out,
    )
}

/// Dispatch zero-SRAM `q6_matmul_sg_tensor_split5_m32` (`rows <= 32`) when compiled on Apple10+,
/// otherwise delegating to [`super::encode_q6_matmul_tensor_split5_f16`] (`_m32` / `_m64` / `m128`).
#[allow(clippy::too_many_arguments)]
pub fn encode_q6_matmul_tensor_split5_f16_fast(
    encoder: &Encoder<'_>,
    shape: super::TensorMatmulShape,
    x_half: &Buffer,
    packed: &Buffer,
    scales: &Buffer,
    biases: &Buffer,
    outputs: &[(&Buffer, usize)],
) -> Result<(), GpuError> {
    let x_needed = shape
        .rows
        .checked_mul(shape.in_features)
        .and_then(|n| n.checked_mul(2))
        .ok_or_else(|| GpuError::Encode("q6_matmul_tensor_split5 x_half byte overflow".into()))?;
    check_buf_bytes(x_half, x_needed, "q6_matmul_tensor_split5 x_half")?;
    let w_needed = shape
        .out_features
        .checked_mul((shape.in_features / 4) * 3)
        .ok_or_else(|| GpuError::Encode("q6_matmul_tensor_split5 packed byte overflow".into()))?;
    check_buf_bytes(packed, w_needed, "q6_matmul_tensor_split5 packed")?;
    let sb_needed = shape
        .out_features
        .checked_mul(shape.in_features / 64)
        .and_then(|n| n.checked_mul(2))
        .ok_or_else(|| GpuError::Encode("q6_matmul_tensor_split5 scales byte overflow".into()))?;
    check_buf_bytes(scales, sb_needed, "q6_matmul_tensor_split5 scales")?;
    check_buf_bytes(biases, sb_needed, "q6_matmul_tensor_split5 biases")?;
    if shape.rows > 128
        && shape.out_features >= 4096
        && (1..=32).contains(&(shape.rows % 128))
        && (encoder
            .device
            .pipelines
            .contains_key(super::relpos_attention_split::Q6_MATMUL_SG_TENSOR_SPLIT5_SK4_M32_KERNEL)
            || encoder
                .device
                .pipelines
                .contains_key(Q6_MATMUL_SG_TENSOR_SPLIT5_M32_KERNEL))
    {
        let rem = shape.rows % 128;
        let full_rows = shape.rows - rem;
        let full_shape =
            super::TensorMatmulShape::new(full_rows, shape.out_features, shape.in_features)?;
        super::encode_q6_matmul_tensor_split5_f16(
            encoder, full_shape, x_half, packed, scales, biases, outputs,
        )?;
        let x_tail = x_half.byte_slice(
            full_rows * shape.in_features * 2,
            rem * shape.in_features * 2,
        )?;
        let mut tail_bufs = Vec::with_capacity(outputs.len());
        for &(buf, width) in outputs {
            tail_bufs.push((
                buf.byte_slice(full_rows * width * 4, rem * width * 4)?,
                width,
            ));
        }
        let tail_refs: Vec<(&Buffer, usize)> = tail_bufs.iter().map(|(b, w)| (b, *w)).collect();
        let rem_shape = super::TensorMatmulShape::new(rem, shape.out_features, shape.in_features)?;
        return encode_q6_matmul_tensor_split5_f16_fast(
            encoder, rem_shape, &x_tail, packed, scales, biases, &tail_refs,
        );
    }
    if shape.rows <= 32
        && (encoder
            .device
            .pipelines
            .contains_key(Q6_MATMUL_SG_TENSOR_SPLIT5_SK4_R8_KERNEL)
            || encoder.device.pipelines.contains_key(
                super::relpos_attention_split::Q6_MATMUL_SG_TENSOR_SPLIT5_SK4_M32_KERNEL,
            )
            || encoder
                .device
                .pipelines
                .contains_key(Q6_MATMUL_SG_TENSOR_SPLIT5_M32_KERNEL))
    {
        if outputs.is_empty() || outputs.len() > 5 {
            return Err(GpuError::Encode(format!(
                "q6_matmul_tensor_split5 requires 1..=5 outputs, got {}",
                outputs.len()
            )));
        }
        let mut ends = [0u32; 5];
        let mut cursor = 0usize;
        for (idx, &(buf, width)) in outputs.iter().enumerate() {
            if width == 0 || !width.is_multiple_of(64) {
                return Err(GpuError::Encode(format!(
                    "q6_matmul_tensor_split5 output[{idx}] width ({width}) must be a non-zero multiple of 64"
                )));
            }
            let needed = checked_f32_bytes(shape.rows, width, "q6_matmul_tensor_split5 out")?;
            check_buf_bytes(buf, needed, "q6_matmul_tensor_split5 out")?;
            cursor += width;
            ends[idx] = cursor as u32;
        }
        if cursor != shape.out_features {
            return Err(GpuError::Encode(format!(
                "q6_matmul_tensor_split5 widths sum to {cursor}, expected out_features={}",
                shape.out_features
            )));
        }
        ends[outputs.len()..].fill(cursor as u32);
        let params = Q6Split5Params {
            rows: shape.rows as u32,
            total_out: shape.out_features as u32,
            in_features: shape.in_features as u32,
            end0: ends[0],
            end1: ends[1],
            end2: ends[2],
            end3: ends[3],
            end4: ends[4],
        };
        encoder.bind(0, x_half);
        encoder.bind(1, packed);
        encoder.bind(2, scales);
        encoder.bind(3, biases);
        let fallback_buf = outputs[0].0;
        for slot in 0..5 {
            encoder.bind(4 + slot, outputs.get(slot).map_or(fallback_buf, |o| o.0));
        }
        encoder.set_bytes(9, params.as_bytes());
        if shape.rows <= 8
            && encoder
                .device
                .pipelines
                .contains_key(Q6_MATMUL_SG_TENSOR_SPLIT5_SK4_R8_KERNEL)
        {
            return encoder.dispatch_threadgroups(
                Q6_MATMUL_SG_TENSOR_SPLIT5_SK4_R8_KERNEL,
                shape.out_features.div_ceil(32),
                1,
                128,
            );
        }
        if (17..=32).contains(&shape.rows)
            && encoder.device.pipelines.contains_key(
                super::relpos_attention_split::Q6_MATMUL_SG_TENSOR_SPLIT5_SK4_R32_KERNEL,
            )
        {
            return encoder.dispatch_threadgroups(
                super::relpos_attention_split::Q6_MATMUL_SG_TENSOR_SPLIT5_SK4_R32_KERNEL,
                shape.out_features.div_ceil(32),
                1,
                128,
            );
        }
        if encoder
            .device
            .pipelines
            .contains_key(super::relpos_attention_split::Q6_MATMUL_SG_TENSOR_SPLIT5_SK4_M32_KERNEL)
        {
            let m_tiles = shape.rows.div_ceil(16).max(1);
            return encoder.dispatch_threadgroups(
                super::relpos_attention_split::Q6_MATMUL_SG_TENSOR_SPLIT5_SK4_M32_KERNEL,
                shape.out_features.div_ceil(32) * m_tiles,
                1,
                128,
            );
        }
        let threads = if shape.rows <= 16 { 64 } else { 128 };
        return encoder.dispatch_threadgroups(
            Q6_MATMUL_SG_TENSOR_SPLIT5_M32_KERNEL,
            shape.out_features.div_ceil(64),
            1,
            threads,
        );
    }
    super::encode_q6_matmul_tensor_split5_f16(
        encoder, shape, x_half, packed, scales, biases, outputs,
    )
}

/// Dispatch Apple10 small-M (`rows <= 32` or `rows > 128` `1..=32` tail) `q8_matmul_sg_tensor_*`
/// when compiled, otherwise delegating to [`super::encode_q8_matmul_tensor_f16`] (`_m32` / `_m64` / `m128`).
#[allow(clippy::too_many_arguments)]
pub fn encode_q8_matmul_tensor_f16_fast(
    encoder: &Encoder<'_>,
    shape: super::TensorMatmulShape,
    x_half: &Buffer,
    packed: &Buffer,
    scales: &Buffer,
    biases: &Buffer,
    out: &Buffer,
) -> Result<(), GpuError> {
    encode_affine_g64_matmul_tensor_f16_fast_inner(
        encoder,
        Q8_SG_TENSOR_KERNELS,
        shape,
        x_half,
        None,
        packed,
        scales,
        biases,
        out,
    )
}

/// Typed [`super::activation::RawF16Act`] wrapper around [`encode_q8_matmul_tensor_f16_fast`],
/// requiring only `x_half.rows()` for `sg_tensor` (`rows <= 32` and `128 * k + (1..=32)` tail splits)
/// while enforcing `q4_tensor_padded_rows(rows)` on cooperative `matmul_tensor` fallbacks.
#[allow(clippy::too_many_arguments)]
pub fn encode_q8_matmul_tensor_f16_fast_typed(
    encoder: &Encoder<'_>,
    out_features: usize,
    x_half: &super::activation::RawF16Act,
    packed: &Buffer,
    scales: &Buffer,
    biases: &Buffer,
    out: &Buffer,
) -> Result<(), GpuError> {
    let shape = super::TensorMatmulShape::new(x_half.rows(), out_features, x_half.cols())?;
    encode_affine_g64_matmul_tensor_f16_fast_inner(
        encoder,
        Q8_SG_TENSOR_KERNELS,
        shape,
        x_half.buf(),
        Some(x_half.zero_padded_rows()),
        packed,
        scales,
        biases,
        out,
    )
}

#[allow(clippy::too_many_arguments)]
fn encode_affine_g64_matmul_sg_tensor_sk8_part_inner(
    encoder: &Encoder<'_>,
    bits: usize,
    kernel: &'static str,
    min_rows: usize,
    max_rows: usize,
    rows: usize,
    out_features: usize,
    in_features: usize,
    out_stride: usize,
    x_half: &Buffer,
    packed: &Buffer,
    scales: &Buffer,
    biases: &Buffer,
    out_partials: &Buffer,
) -> Result<(), GpuError> {
    if rows < min_rows
        || rows > max_rows
        || out_features == 0
        || in_features == 0
        || !in_features.is_multiple_of(64)
        || out_stride < out_features
    {
        return Err(GpuError::Encode(format!(
            "{kernel} invalid shape ({rows}, {out_features}, {in_features}, stride={out_stride})"
        )));
    }
    check_buf_align(x_half, 8, "x_half", kernel)?;
    check_buf_align(packed, affine_packed_align(bits), "packed", kernel)?;
    check_buf_align(scales, size_of::<u16>(), "scales", kernel)?;
    check_buf_align(biases, size_of::<u16>(), "biases", kernel)?;
    let part_align = if out_stride.is_multiple_of(4) {
        16
    } else {
        size_of::<f32>()
    };
    check_buf_align(out_partials, part_align, "out_partials", kernel)?;
    let x_bytes = rows
        .checked_mul(in_features)
        .and_then(|n| n.checked_mul(size_of::<u16>()))
        .ok_or_else(|| GpuError::Encode(format!("{kernel} x_half byte overflow")))?;
    check_buf_bytes(x_half, x_bytes, kernel)?;
    let w_bytes = out_features
        .checked_mul((in_features / 64) * (bits * 8))
        .ok_or_else(|| GpuError::Encode(format!("{kernel} packed byte overflow")))?;
    check_buf_bytes(packed, w_bytes, kernel)?;
    let sb_bytes = out_features
        .checked_mul(in_features / 64)
        .and_then(|n| n.checked_mul(size_of::<u16>()))
        .ok_or_else(|| GpuError::Encode(format!("{kernel} scales byte overflow")))?;
    check_buf_bytes(scales, sb_bytes, kernel)?;
    check_buf_bytes(biases, sb_bytes, kernel)?;
    let part_bytes = 8usize
        .checked_mul(rows)
        .and_then(|n| n.checked_mul(out_stride))
        .and_then(|n| n.checked_mul(size_of::<f32>()))
        .ok_or_else(|| GpuError::Encode(format!("{kernel} out_partials byte overflow")))?;
    check_buf_bytes(out_partials, part_bytes, kernel)?;
    encoder.bind(0, x_half);
    encoder.bind(1, packed);
    encoder.bind(2, scales);
    encoder.bind(3, biases);
    encoder.bind(4, out_partials);
    encoder.set_u32x4(
        5,
        [
            rows as u32,
            out_features as u32,
            in_features as u32,
            out_stride as u32,
        ],
    );
    encoder.dispatch_threadgroups(kernel, out_features.div_ceil(32), 8, 128)
}

#[allow(clippy::too_many_arguments)]
fn encode_affine_g64_matmul_sg_tensor_m16_sk8_part_inner(
    encoder: &Encoder<'_>,
    bits: usize,
    kernel: &'static str,
    rows: usize,
    out_features: usize,
    in_features: usize,
    out_stride: usize,
    x_half: &Buffer,
    packed: &Buffer,
    scales: &Buffer,
    biases: &Buffer,
    out_partials: &Buffer,
) -> Result<(), GpuError> {
    encode_affine_g64_matmul_sg_tensor_sk8_part_inner(
        encoder,
        bits,
        kernel,
        1,
        16,
        rows,
        out_features,
        in_features,
        out_stride,
        x_half,
        packed,
        scales,
        biases,
        out_partials,
    )
}

#[allow(clippy::too_many_arguments)]
fn encode_affine_g64_matmul_sg_tensor_r32_sk8_part_inner(
    encoder: &Encoder<'_>,
    bits: usize,
    kernel: &'static str,
    rows: usize,
    out_features: usize,
    in_features: usize,
    out_stride: usize,
    x_half: &Buffer,
    packed: &Buffer,
    scales: &Buffer,
    biases: &Buffer,
    out_partials: &Buffer,
) -> Result<(), GpuError> {
    encode_affine_g64_matmul_sg_tensor_sk8_part_inner(
        encoder,
        bits,
        kernel,
        17,
        32,
        rows,
        out_features,
        in_features,
        out_stride,
        x_half,
        packed,
        scales,
        biases,
        out_partials,
    )
}

/// Dispatch 2D Cross-TG (`8`-way) x Intra-TG (`4`-way) `Q8G64` TensorOps matmul
/// (`q8_matmul_sg_tensor_m16_sk8_part`) writing `[8, rows, out_stride]` FP32 partials.
#[allow(clippy::too_many_arguments)]
pub fn encode_q8_matmul_sg_tensor_m16_sk8_part(
    encoder: &Encoder<'_>,
    rows: usize,
    out_features: usize,
    in_features: usize,
    out_stride: usize,
    x_half: &Buffer,
    packed: &Buffer,
    scales: &Buffer,
    biases: &Buffer,
    out_partials: &Buffer,
) -> Result<(), GpuError> {
    encode_affine_g64_matmul_sg_tensor_m16_sk8_part_inner(
        encoder,
        8,
        Q8_MATMUL_SG_TENSOR_M16_SK8_PART_KERNEL,
        rows,
        out_features,
        in_features,
        out_stride,
        x_half,
        packed,
        scales,
        biases,
        out_partials,
    )
}

/// Dispatch single-read `M = 17..=32` 2D Cross-TG (`8`-way) x Intra-TG (`4`-way) `Q8G64` TensorOps
/// matmul (`q8_matmul_sg_tensor_r32_sk8_part`) writing `[8, rows, out_stride]` FP32 partials.
#[allow(clippy::too_many_arguments)]
pub fn encode_q8_matmul_sg_tensor_r32_sk8_part(
    encoder: &Encoder<'_>,
    rows: usize,
    out_features: usize,
    in_features: usize,
    out_stride: usize,
    x_half: &Buffer,
    packed: &Buffer,
    scales: &Buffer,
    biases: &Buffer,
    out_partials: &Buffer,
) -> Result<(), GpuError> {
    encode_affine_g64_matmul_sg_tensor_r32_sk8_part_inner(
        encoder,
        8,
        Q8_MATMUL_SG_TENSOR_R32_SK8_PART_KERNEL,
        rows,
        out_features,
        in_features,
        out_stride,
        x_half,
        packed,
        scales,
        biases,
        out_partials,
    )
}

#[allow(clippy::too_many_arguments)]
fn encode_hc_up_gated_mix_affine_g64_inner(
    encoder: &Encoder<'_>,
    bits: usize,
    kernel: &'static str,
    row_tile: usize,
    rows: usize,
    hidden_size: usize,
    lowrank: usize,
    inv_num_streams: f32,
    down_half: &Buffer,
    packed: &Buffer,
    scales: &Buffer,
    biases: &Buffer,
    normed: &Buffer,
    mixed_out: &Buffer,
    mixed_half: Option<&Buffer>,
) -> Result<(), GpuError> {
    if rows == 0
        || hidden_size == 0
        || !hidden_size.is_multiple_of(32)
        || lowrank == 0
        || !lowrank.is_multiple_of(64)
        || !inv_num_streams.is_finite()
    {
        return Err(GpuError::Encode(format!(
            "{kernel} invalid shape ({rows}, {hidden_size}, {lowrank})"
        )));
    }
    check_buf_align(down_half, 8, "down_half", kernel)?;
    check_buf_align(packed, affine_packed_align(bits), "packed", kernel)?;
    check_buf_align(scales, size_of::<u16>(), "scales", kernel)?;
    check_buf_align(biases, size_of::<u16>(), "biases", kernel)?;
    check_buf_align(normed, 16, "normed", kernel)?;
    check_buf_align(mixed_out, 16, "mixed_out", kernel)?;
    let total_out = 4usize
        .checked_mul(hidden_size)
        .ok_or_else(|| GpuError::Encode(format!("{kernel} total_out overflow")))?;
    let down_bytes = rows
        .checked_mul(lowrank)
        .and_then(|n| n.checked_mul(size_of::<u16>()))
        .ok_or_else(|| GpuError::Encode(format!("{kernel} down_half byte overflow")))?;
    check_buf_bytes(down_half, down_bytes, kernel)?;
    let w_bytes = total_out
        .checked_mul((lowrank / 64) * (bits * 8))
        .ok_or_else(|| GpuError::Encode(format!("{kernel} packed byte overflow")))?;
    check_buf_bytes(packed, w_bytes, kernel)?;
    let sb_bytes = total_out
        .checked_mul(lowrank / 64)
        .and_then(|n| n.checked_mul(size_of::<u16>()))
        .ok_or_else(|| GpuError::Encode(format!("{kernel} scales byte overflow")))?;
    check_buf_bytes(scales, sb_bytes, kernel)?;
    check_buf_bytes(biases, sb_bytes, kernel)?;
    let normed_bytes = rows
        .checked_mul(total_out)
        .and_then(|n| n.checked_mul(size_of::<f32>()))
        .ok_or_else(|| GpuError::Encode(format!("{kernel} normed byte overflow")))?;
    check_buf_bytes(normed, normed_bytes, kernel)?;
    let mixed_bytes = rows
        .checked_mul(hidden_size)
        .and_then(|n| n.checked_mul(size_of::<f32>()))
        .ok_or_else(|| GpuError::Encode(format!("{kernel} mixed_out byte overflow")))?;
    check_buf_bytes(mixed_out, mixed_bytes, kernel)?;
    let flags = if let Some(mh) = mixed_half {
        check_buf_align(mh, 8, "mixed_half", kernel)?;
        let mh_bytes = rows
            .checked_mul(hidden_size)
            .and_then(|n| n.checked_mul(size_of::<u16>()))
            .ok_or_else(|| GpuError::Encode(format!("{kernel} mixed_half byte overflow")))?;
        check_buf_bytes(mh, mh_bytes, kernel)?;
        1u32
    } else {
        0u32
    };
    encoder.bind(0, down_half);
    encoder.bind(1, packed);
    encoder.bind(2, scales);
    encoder.bind(3, biases);
    encoder.bind(4, normed);
    encoder.bind(5, mixed_out);
    encoder.bind(6, mixed_half.unwrap_or(mixed_out));
    encoder.set_u32x4(7, [rows as u32, hidden_size as u32, lowrank as u32, flags]);
    encoder.set_f32(8, inv_num_streams);
    encoder.dispatch_threadgroups(kernel, hidden_size / 32, rows.div_ceil(row_tile), 128)
}

/// Dispatch fused 4-stream `Q8G64` HC `input_mix_up` + `sigmoid`-gated stream reduction
/// (`hc_up_gated_mix_q8_g64_m16`), writing FP32 `mixed_out` and optionally contiguous raw FP16
/// `mixed_half` (`[rows, hidden_size]`).
#[allow(clippy::too_many_arguments)]
pub fn encode_hc_up_gated_mix_q8_g64_m16(
    encoder: &Encoder<'_>,
    rows: usize,
    hidden_size: usize,
    lowrank: usize,
    inv_num_streams: f32,
    down_half: &Buffer,
    packed: &Buffer,
    scales: &Buffer,
    biases: &Buffer,
    normed: &Buffer,
    mixed_out: &Buffer,
    mixed_half: Option<&Buffer>,
) -> Result<(), GpuError> {
    encode_hc_up_gated_mix_affine_g64_inner(
        encoder,
        8,
        HC_UP_GATED_MIX_Q8_G64_M16_KERNEL,
        16,
        rows,
        hidden_size,
        lowrank,
        inv_num_streams,
        down_half,
        packed,
        scales,
        biases,
        normed,
        mixed_out,
        mixed_half,
    )
}

/// Dispatch fused 4-stream `Q8G64` HC `input_mix_up` + `sigmoid`-gated stream reduction
/// (`hc_up_gated_mix_q8_g64_r32`, `M_BLOCKS = 2`, `BM = 32`, single-pass weight read for
/// `rows in 17..=32`), writing FP32 `mixed_out` and optionally contiguous raw FP16 `mixed_half`.
#[allow(clippy::too_many_arguments)]
pub fn encode_hc_up_gated_mix_q8_g64_r32(
    encoder: &Encoder<'_>,
    rows: usize,
    hidden_size: usize,
    lowrank: usize,
    inv_num_streams: f32,
    down_half: &Buffer,
    packed: &Buffer,
    scales: &Buffer,
    biases: &Buffer,
    normed: &Buffer,
    mixed_out: &Buffer,
    mixed_half: Option<&Buffer>,
) -> Result<(), GpuError> {
    encode_hc_up_gated_mix_affine_g64_inner(
        encoder,
        8,
        HC_UP_GATED_MIX_Q8_G64_R32_KERNEL,
        32,
        rows,
        hidden_size,
        lowrank,
        inv_num_streams,
        down_half,
        packed,
        scales,
        biases,
        normed,
        mixed_out,
        mixed_half,
    )
}

#[allow(clippy::too_many_arguments)]
fn encode_affine_g64_matmul_gate_up_swiglu_sg_tensor_sk8_m16_to_f16_inner(
    encoder: &Encoder<'_>,
    bits: usize,
    kernel: &'static str,
    rows: usize,
    out_features: usize,
    in_features: usize,
    x_half: &Buffer,
    gate_packed: &Buffer,
    gate_scales: &Buffer,
    gate_biases: &Buffer,
    up_packed: &Buffer,
    up_scales: &Buffer,
    up_biases: &Buffer,
    out_half: &Buffer,
) -> Result<(), GpuError> {
    if rows == 0
        || rows > 32
        || out_features == 0
        || in_features == 0
        || !in_features.is_multiple_of(64)
    {
        return Err(GpuError::Encode(format!(
            "{kernel} invalid shape ({rows}, {out_features}, {in_features})"
        )));
    }
    let packed_align = affine_packed_align(bits);
    check_buf_align(x_half, 8, "x_half", kernel)?;
    check_buf_align(gate_packed, packed_align, "gate_packed", kernel)?;
    check_buf_align(gate_scales, size_of::<u16>(), "gate_scales", kernel)?;
    check_buf_align(gate_biases, size_of::<u16>(), "gate_biases", kernel)?;
    check_buf_align(up_packed, packed_align, "up_packed", kernel)?;
    check_buf_align(up_scales, size_of::<u16>(), "up_scales", kernel)?;
    check_buf_align(up_biases, size_of::<u16>(), "up_biases", kernel)?;
    check_buf_align(out_half, size_of::<u16>(), "out_half", kernel)?;
    let x_bytes = rows
        .checked_mul(in_features)
        .and_then(|n| n.checked_mul(size_of::<u16>()))
        .ok_or_else(|| GpuError::Encode(format!("{kernel} x_half byte overflow")))?;
    check_buf_bytes(x_half, x_bytes, kernel)?;
    let w_bytes = out_features
        .checked_mul((in_features / 64) * (bits * 8))
        .ok_or_else(|| GpuError::Encode(format!("{kernel} packed byte overflow")))?;
    let sb_bytes = out_features
        .checked_mul(in_features / 64)
        .and_then(|n| n.checked_mul(size_of::<u16>()))
        .ok_or_else(|| GpuError::Encode(format!("{kernel} scales byte overflow")))?;
    check_buf_bytes(gate_packed, w_bytes, kernel)?;
    check_buf_bytes(gate_scales, sb_bytes, kernel)?;
    check_buf_bytes(gate_biases, sb_bytes, kernel)?;
    check_buf_bytes(up_packed, w_bytes, kernel)?;
    check_buf_bytes(up_scales, sb_bytes, kernel)?;
    check_buf_bytes(up_biases, sb_bytes, kernel)?;
    let out_bytes = rows
        .checked_mul(out_features)
        .and_then(|n| n.checked_mul(size_of::<u16>()))
        .ok_or_else(|| GpuError::Encode(format!("{kernel} out_half byte overflow")))?;
    check_buf_bytes(out_half, out_bytes, kernel)?;
    encoder.bind(0, x_half);
    encoder.bind(1, gate_packed);
    encoder.bind(2, gate_scales);
    encoder.bind(3, gate_biases);
    encoder.bind(4, up_packed);
    encoder.bind(5, up_scales);
    encoder.bind(6, up_biases);
    encoder.bind(7, out_half);
    encoder.set_u32x4(8, [rows as u32, out_features as u32, in_features as u32, 0]);
    encoder.dispatch_threadgroups(kernel, out_features.div_ceil(16), rows.div_ceil(16), 256)
}

/// Dispatch fused `Q6G64` `gate + up + SwiGLU` -> contiguous row-major raw FP16 (`half4`)
/// (`q6_matmul_gate_up_swiglu_sg_tensor_sk8_m16_to_f16`, `rows in 1..=32`, `in_features % 64 == 0`).
#[allow(clippy::too_many_arguments)]
pub fn encode_q6_matmul_gate_up_swiglu_sg_tensor_sk8_m16_to_f16(
    encoder: &Encoder<'_>,
    rows: usize,
    out_features: usize,
    in_features: usize,
    x_half: &Buffer,
    gate_packed: &Buffer,
    gate_scales: &Buffer,
    gate_biases: &Buffer,
    up_packed: &Buffer,
    up_scales: &Buffer,
    up_biases: &Buffer,
    out_half: &Buffer,
) -> Result<(), GpuError> {
    encode_affine_g64_matmul_gate_up_swiglu_sg_tensor_sk8_m16_to_f16_inner(
        encoder,
        6,
        Q6_MATMUL_GATE_UP_SWIGLU_SG_TENSOR_SK8_M16_TO_F16_KERNEL,
        rows,
        out_features,
        in_features,
        x_half,
        gate_packed,
        gate_scales,
        gate_biases,
        up_packed,
        up_scales,
        up_biases,
        out_half,
    )
}

/// Batched (`1..=4` gates) `RMSNorm` over `x[gates, rows, hidden_size]` -> `out[gates, rows, hidden_size]`.
///
/// When `shared_gamma` is `true`, `gamma` has `[hidden_size]`; otherwise `[gates, hidden_size]`.
#[allow(clippy::too_many_arguments)]
pub fn encode_rmsnorm_batched(
    encoder: &Encoder<'_>,
    x: &Buffer,
    gamma: &Buffer,
    out: &Buffer,
    rows: usize,
    hidden_size: usize,
    gates: usize,
    shared_gamma: bool,
    eps: f32,
) -> Result<(), GpuError> {
    if rows == 0 || hidden_size == 0 || gates == 0 || gates > 4 || !eps.is_finite() || eps <= 0.0 {
        return Err(GpuError::Encode(
            "invalid encode_rmsnorm_batched parameters".into(),
        ));
    }
    let io_bytes = checked_f32_bytes(gates * rows, hidden_size, "rmsnorm_batched io")?;
    let g_bytes = checked_f32_bytes(
        if shared_gamma { 1 } else { gates },
        hidden_size,
        "rmsnorm_batched gamma",
    )?;
    check_buf_bytes(x, io_bytes, "rmsnorm_batched x")?;
    check_buf_bytes(out, io_bytes, "rmsnorm_batched out")?;
    check_buf_bytes(gamma, g_bytes, "rmsnorm_batched gamma")?;

    let params = RmsNormBatchedParams {
        rows: rows as u32,
        hidden_size: hidden_size as u32,
        gates: gates as u32,
        shared_gamma: u32::from(shared_gamma),
        eps,
        pad0: 0,
        pad1: 0,
        pad2: 0,
    };

    encoder.bind(0, x);
    encoder.bind(1, gamma);
    encoder.bind(2, out);
    encoder.set_bytes(3, params.as_bytes());
    encoder.dispatch_threadgroups(
        RMSNORM_BATCHED_F32_KERNEL,
        rows,
        gates,
        rmsnorm_lanes(hidden_size),
    )
}

/// Batched (`1..=4` gates) `RMSNorm` over `x[gates, rows, hidden_size]` writing zero-padded `half`
/// `out_f16[gates, padded_rows, hidden_size]` and optional `float` `out_f32[gates, rows, hidden_size]`.
#[allow(clippy::too_many_arguments)]
pub fn encode_rmsnorm_batched_f16_padded(
    encoder: &Encoder<'_>,
    x: &Buffer,
    gamma: &Buffer,
    out_f16: &Buffer,
    out_f32: Option<&Buffer>,
    rows: usize,
    padded_rows: usize,
    hidden_size: usize,
    gates: usize,
    shared_gamma: bool,
    eps: f32,
) -> Result<(), GpuError> {
    if rows == 0
        || padded_rows < rows
        || hidden_size == 0
        || gates == 0
        || gates > 4
        || !eps.is_finite()
        || eps <= 0.0
    {
        return Err(GpuError::Encode(
            "invalid encode_rmsnorm_batched_f16_padded parameters".into(),
        ));
    }
    let in_bytes = checked_f32_bytes(gates * rows, hidden_size, "rmsnorm_batched_f16 x")?;
    let h_bytes = checked_f16_bytes(gates * padded_rows, hidden_size, "rmsnorm_batched_f16 out")?;
    let g_bytes = checked_f32_bytes(
        if shared_gamma { 1 } else { gates },
        hidden_size,
        "rmsnorm_batched_f16 gamma",
    )?;
    check_buf_bytes(x, in_bytes, "rmsnorm_batched_f16 x")?;
    check_buf_bytes(out_f16, h_bytes, "rmsnorm_batched_f16 out_f16")?;
    check_buf_bytes(gamma, g_bytes, "rmsnorm_batched_f16 gamma")?;
    if let Some(o32) = out_f32 {
        check_buf_bytes(o32, in_bytes, "rmsnorm_batched_f16 out_f32")?;
    }

    let params = RmsNormBatchedParams {
        rows: rows as u32,
        hidden_size: hidden_size as u32,
        gates: gates as u32,
        shared_gamma: u32::from(shared_gamma),
        eps,
        pad0: padded_rows as u32,
        pad1: u32::from(out_f32.is_some()),
        pad2: 0,
    };

    encoder.bind(0, x);
    encoder.bind(1, gamma);
    encoder.bind(2, out_f16);
    encoder.bind(3, out_f32.unwrap_or(x));
    encoder.set_bytes(4, params.as_bytes());
    encoder.dispatch_threadgroups(
        RMSNORM_BATCHED_F16_PADDED_KERNEL,
        padded_rows,
        gates,
        rmsnorm_lanes(hidden_size),
    )
}

/// Typed [`super::activation::RawF16Act`] wrapper around `q4_matmul_sg_tensor_m16_sk8_part`.
#[allow(clippy::too_many_arguments)]
pub fn encode_q4_matmul_sg_tensor_m16_sk8_part_typed(
    encoder: &Encoder<'_>,
    out_features: usize,
    out_stride: usize,
    x_half: &super::activation::RawF16Act,
    packed: &Buffer,
    scales: &Buffer,
    biases: &Buffer,
    out_partials: &Buffer,
) -> Result<(), GpuError> {
    encode_affine_g64_matmul_sg_tensor_m16_sk8_part_inner(
        encoder,
        4,
        Q4_MATMUL_SG_TENSOR_M16_SK8_PART_KERNEL,
        x_half.rows(),
        out_features,
        x_half.cols(),
        out_stride,
        x_half.buf(),
        packed,
        scales,
        biases,
        out_partials,
    )
}

/// Typed [`super::activation::RawF16Act`] wrapper around `q5_matmul_sg_tensor_m16_sk8_part`.
#[allow(clippy::too_many_arguments)]
pub fn encode_q5_matmul_sg_tensor_m16_sk8_part_typed(
    encoder: &Encoder<'_>,
    out_features: usize,
    out_stride: usize,
    x_half: &super::activation::RawF16Act,
    packed: &Buffer,
    scales: &Buffer,
    biases: &Buffer,
    out_partials: &Buffer,
) -> Result<(), GpuError> {
    encode_affine_g64_matmul_sg_tensor_m16_sk8_part_inner(
        encoder,
        5,
        Q5_MATMUL_SG_TENSOR_M16_SK8_PART_KERNEL,
        x_half.rows(),
        out_features,
        x_half.cols(),
        out_stride,
        x_half.buf(),
        packed,
        scales,
        biases,
        out_partials,
    )
}

/// Typed [`super::activation::RawF16Act`] wrapper around `q6_matmul_sg_tensor_m16_sk8_part`.
#[allow(clippy::too_many_arguments)]
pub fn encode_q6_matmul_sg_tensor_m16_sk8_part_typed(
    encoder: &Encoder<'_>,
    out_features: usize,
    out_stride: usize,
    x_half: &super::activation::RawF16Act,
    packed: &Buffer,
    scales: &Buffer,
    biases: &Buffer,
    out_partials: &Buffer,
) -> Result<(), GpuError> {
    encode_affine_g64_matmul_sg_tensor_m16_sk8_part_inner(
        encoder,
        6,
        Q6_MATMUL_SG_TENSOR_M16_SK8_PART_KERNEL,
        x_half.rows(),
        out_features,
        x_half.cols(),
        out_stride,
        x_half.buf(),
        packed,
        scales,
        biases,
        out_partials,
    )
}

/// Typed [`super::activation::RawF16Act`] wrapper around
/// [`encode_q8_matmul_sg_tensor_m16_sk8_part`].
#[allow(clippy::too_many_arguments)]
pub fn encode_q8_matmul_sg_tensor_m16_sk8_part_typed(
    encoder: &Encoder<'_>,
    out_features: usize,
    out_stride: usize,
    x_half: &super::activation::RawF16Act,
    packed: &Buffer,
    scales: &Buffer,
    biases: &Buffer,
    out_partials: &Buffer,
) -> Result<(), GpuError> {
    encode_affine_g64_matmul_sg_tensor_m16_sk8_part_inner(
        encoder,
        8,
        Q8_MATMUL_SG_TENSOR_M16_SK8_PART_KERNEL,
        x_half.rows(),
        out_features,
        x_half.cols(),
        out_stride,
        x_half.buf(),
        packed,
        scales,
        biases,
        out_partials,
    )
}

/// Typed [`super::activation::RawF16Act`] wrapper around `q4_matmul_sg_tensor_r32_sk8_part`.
#[allow(clippy::too_many_arguments)]
pub fn encode_q4_matmul_sg_tensor_r32_sk8_part_typed(
    encoder: &Encoder<'_>,
    out_features: usize,
    out_stride: usize,
    x_half: &super::activation::RawF16Act,
    packed: &Buffer,
    scales: &Buffer,
    biases: &Buffer,
    out_partials: &Buffer,
) -> Result<(), GpuError> {
    encode_affine_g64_matmul_sg_tensor_r32_sk8_part_inner(
        encoder,
        4,
        Q4_MATMUL_SG_TENSOR_R32_SK8_PART_KERNEL,
        x_half.rows(),
        out_features,
        x_half.cols(),
        out_stride,
        x_half.buf(),
        packed,
        scales,
        biases,
        out_partials,
    )
}

/// Typed [`super::activation::RawF16Act`] wrapper around `q5_matmul_sg_tensor_r32_sk8_part`.
#[allow(clippy::too_many_arguments)]
pub fn encode_q5_matmul_sg_tensor_r32_sk8_part_typed(
    encoder: &Encoder<'_>,
    out_features: usize,
    out_stride: usize,
    x_half: &super::activation::RawF16Act,
    packed: &Buffer,
    scales: &Buffer,
    biases: &Buffer,
    out_partials: &Buffer,
) -> Result<(), GpuError> {
    encode_affine_g64_matmul_sg_tensor_r32_sk8_part_inner(
        encoder,
        5,
        Q5_MATMUL_SG_TENSOR_R32_SK8_PART_KERNEL,
        x_half.rows(),
        out_features,
        x_half.cols(),
        out_stride,
        x_half.buf(),
        packed,
        scales,
        biases,
        out_partials,
    )
}

/// Typed [`super::activation::RawF16Act`] wrapper around `q6_matmul_sg_tensor_r32_sk8_part`.
#[allow(clippy::too_many_arguments)]
pub fn encode_q6_matmul_sg_tensor_r32_sk8_part_typed(
    encoder: &Encoder<'_>,
    out_features: usize,
    out_stride: usize,
    x_half: &super::activation::RawF16Act,
    packed: &Buffer,
    scales: &Buffer,
    biases: &Buffer,
    out_partials: &Buffer,
) -> Result<(), GpuError> {
    encode_affine_g64_matmul_sg_tensor_r32_sk8_part_inner(
        encoder,
        6,
        Q6_MATMUL_SG_TENSOR_R32_SK8_PART_KERNEL,
        x_half.rows(),
        out_features,
        x_half.cols(),
        out_stride,
        x_half.buf(),
        packed,
        scales,
        biases,
        out_partials,
    )
}

/// Typed [`super::activation::RawF16Act`] wrapper around
/// [`encode_q8_matmul_sg_tensor_r32_sk8_part`].
#[allow(clippy::too_many_arguments)]
pub fn encode_q8_matmul_sg_tensor_r32_sk8_part_typed(
    encoder: &Encoder<'_>,
    out_features: usize,
    out_stride: usize,
    x_half: &super::activation::RawF16Act,
    packed: &Buffer,
    scales: &Buffer,
    biases: &Buffer,
    out_partials: &Buffer,
) -> Result<(), GpuError> {
    encode_affine_g64_matmul_sg_tensor_r32_sk8_part_inner(
        encoder,
        8,
        Q8_MATMUL_SG_TENSOR_R32_SK8_PART_KERNEL,
        x_half.rows(),
        out_features,
        x_half.cols(),
        out_stride,
        x_half.buf(),
        packed,
        scales,
        biases,
        out_partials,
    )
}

/// Typed [`super::activation::RawF16Act`] wrapper around `hc_up_gated_mix_q4_g64_m16`,
/// returning `Option<RawF16Act>` (`zero_padded_rows = rows`) when `mixed_half_out` is supplied.
#[allow(clippy::too_many_arguments)]
pub fn encode_hc_up_gated_mix_q4_g64_m16_typed(
    encoder: &Encoder<'_>,
    hidden_size: usize,
    inv_num_streams: f32,
    down_half: &super::activation::RawF16Act,
    packed: &Buffer,
    scales: &Buffer,
    biases: &Buffer,
    normed: &Buffer,
    mixed_out: &Buffer,
    mixed_half_out: Option<&Buffer>,
) -> Result<Option<super::activation::RawF16Act>, GpuError> {
    let rows = down_half.rows();
    let lowrank = down_half.cols();
    let out_act = mixed_half_out
        .map(|mh| super::activation::RawF16Act::unpadded(mh.clone(), rows, hidden_size))
        .transpose()?;
    encode_hc_up_gated_mix_affine_g64_inner(
        encoder,
        4,
        HC_UP_GATED_MIX_Q4_G64_M16_KERNEL,
        16,
        rows,
        hidden_size,
        lowrank,
        inv_num_streams,
        down_half.buf(),
        packed,
        scales,
        biases,
        normed,
        mixed_out,
        mixed_half_out,
    )?;
    Ok(out_act)
}

/// Typed [`super::activation::RawF16Act`] wrapper around `hc_up_gated_mix_q5_g64_m16`,
/// returning `Option<RawF16Act>` (`zero_padded_rows = rows`) when `mixed_half_out` is supplied.
#[allow(clippy::too_many_arguments)]
pub fn encode_hc_up_gated_mix_q5_g64_m16_typed(
    encoder: &Encoder<'_>,
    hidden_size: usize,
    inv_num_streams: f32,
    down_half: &super::activation::RawF16Act,
    packed: &Buffer,
    scales: &Buffer,
    biases: &Buffer,
    normed: &Buffer,
    mixed_out: &Buffer,
    mixed_half_out: Option<&Buffer>,
) -> Result<Option<super::activation::RawF16Act>, GpuError> {
    let rows = down_half.rows();
    let lowrank = down_half.cols();
    let out_act = mixed_half_out
        .map(|mh| super::activation::RawF16Act::unpadded(mh.clone(), rows, hidden_size))
        .transpose()?;
    encode_hc_up_gated_mix_affine_g64_inner(
        encoder,
        5,
        HC_UP_GATED_MIX_Q5_G64_M16_KERNEL,
        16,
        rows,
        hidden_size,
        lowrank,
        inv_num_streams,
        down_half.buf(),
        packed,
        scales,
        biases,
        normed,
        mixed_out,
        mixed_half_out,
    )?;
    Ok(out_act)
}

/// Typed [`super::activation::RawF16Act`] wrapper around `hc_up_gated_mix_q6_g64_m16`,
/// returning `Option<RawF16Act>` (`zero_padded_rows = rows`) when `mixed_half_out` is supplied.
#[allow(clippy::too_many_arguments)]
pub fn encode_hc_up_gated_mix_q6_g64_m16_typed(
    encoder: &Encoder<'_>,
    hidden_size: usize,
    inv_num_streams: f32,
    down_half: &super::activation::RawF16Act,
    packed: &Buffer,
    scales: &Buffer,
    biases: &Buffer,
    normed: &Buffer,
    mixed_out: &Buffer,
    mixed_half_out: Option<&Buffer>,
) -> Result<Option<super::activation::RawF16Act>, GpuError> {
    let rows = down_half.rows();
    let lowrank = down_half.cols();
    let out_act = mixed_half_out
        .map(|mh| super::activation::RawF16Act::unpadded(mh.clone(), rows, hidden_size))
        .transpose()?;
    encode_hc_up_gated_mix_affine_g64_inner(
        encoder,
        6,
        HC_UP_GATED_MIX_Q6_G64_M16_KERNEL,
        16,
        rows,
        hidden_size,
        lowrank,
        inv_num_streams,
        down_half.buf(),
        packed,
        scales,
        biases,
        normed,
        mixed_out,
        mixed_half_out,
    )?;
    Ok(out_act)
}

/// Typed [`super::activation::RawF16Act`] wrapper around [`encode_hc_up_gated_mix_q8_g64_m16`],
/// returning `Option<RawF16Act>` (`zero_padded_rows = rows`) when `mixed_half_out` is supplied.
#[allow(clippy::too_many_arguments)]
pub fn encode_hc_up_gated_mix_q8_g64_m16_typed(
    encoder: &Encoder<'_>,
    hidden_size: usize,
    inv_num_streams: f32,
    down_half: &super::activation::RawF16Act,
    packed: &Buffer,
    scales: &Buffer,
    biases: &Buffer,
    normed: &Buffer,
    mixed_out: &Buffer,
    mixed_half_out: Option<&Buffer>,
) -> Result<Option<super::activation::RawF16Act>, GpuError> {
    let rows = down_half.rows();
    let lowrank = down_half.cols();
    let out_act = mixed_half_out
        .map(|mh| super::activation::RawF16Act::unpadded(mh.clone(), rows, hidden_size))
        .transpose()?;
    encode_hc_up_gated_mix_affine_g64_inner(
        encoder,
        8,
        HC_UP_GATED_MIX_Q8_G64_M16_KERNEL,
        16,
        rows,
        hidden_size,
        lowrank,
        inv_num_streams,
        down_half.buf(),
        packed,
        scales,
        biases,
        normed,
        mixed_out,
        mixed_half_out,
    )?;
    Ok(out_act)
}

/// Typed [`super::activation::RawF16Act`] wrapper around [`encode_hc_up_gated_mix_q8_g64_r32`],
/// returning `Option<RawF16Act>` (`zero_padded_rows = rows`) when `mixed_half_out` is supplied.
#[allow(clippy::too_many_arguments)]
pub fn encode_hc_up_gated_mix_q8_g64_r32_typed(
    encoder: &Encoder<'_>,
    hidden_size: usize,
    inv_num_streams: f32,
    down_half: &super::activation::RawF16Act,
    packed: &Buffer,
    scales: &Buffer,
    biases: &Buffer,
    normed: &Buffer,
    mixed_out: &Buffer,
    mixed_half_out: Option<&Buffer>,
) -> Result<Option<super::activation::RawF16Act>, GpuError> {
    let rows = down_half.rows();
    let lowrank = down_half.cols();
    let out_act = mixed_half_out
        .map(|mh| super::activation::RawF16Act::unpadded(mh.clone(), rows, hidden_size))
        .transpose()?;
    encode_hc_up_gated_mix_affine_g64_inner(
        encoder,
        8,
        HC_UP_GATED_MIX_Q8_G64_R32_KERNEL,
        32,
        rows,
        hidden_size,
        lowrank,
        inv_num_streams,
        down_half.buf(),
        packed,
        scales,
        biases,
        normed,
        mixed_out,
        mixed_half_out,
    )?;
    Ok(out_act)
}

/// Typed [`super::activation::RawF16Act`] wrapper around
/// `q4_matmul_gate_up_swiglu_sg_tensor_sk8_m16_to_f16`, returning an unpadded
/// `RawF16Act` (`zero_padded_rows = rows`).
#[allow(clippy::too_many_arguments)]
pub fn encode_q4_matmul_gate_up_swiglu_sg_tensor_sk8_m16_to_f16_into(
    encoder: &Encoder<'_>,
    out_features: usize,
    x_half: &super::activation::RawF16Act,
    gate_packed: &Buffer,
    gate_scales: &Buffer,
    gate_biases: &Buffer,
    up_packed: &Buffer,
    up_scales: &Buffer,
    up_biases: &Buffer,
    out_half: &Buffer,
) -> Result<super::activation::RawF16Act, GpuError> {
    let rows = x_half.rows();
    let in_features = x_half.cols();
    let dst = super::activation::RawF16Act::unpadded(out_half.clone(), rows, out_features)?;
    encode_affine_g64_matmul_gate_up_swiglu_sg_tensor_sk8_m16_to_f16_inner(
        encoder,
        4,
        Q4_MATMUL_GATE_UP_SWIGLU_SG_TENSOR_SK8_M16_TO_F16_KERNEL,
        rows,
        out_features,
        in_features,
        x_half.buf(),
        gate_packed,
        gate_scales,
        gate_biases,
        up_packed,
        up_scales,
        up_biases,
        out_half,
    )?;
    Ok(dst)
}

/// Typed [`super::activation::RawF16Act`] wrapper around
/// `q5_matmul_gate_up_swiglu_sg_tensor_sk8_m16_to_f16`, returning an unpadded
/// `RawF16Act` (`zero_padded_rows = rows`).
#[allow(clippy::too_many_arguments)]
pub fn encode_q5_matmul_gate_up_swiglu_sg_tensor_sk8_m16_to_f16_into(
    encoder: &Encoder<'_>,
    out_features: usize,
    x_half: &super::activation::RawF16Act,
    gate_packed: &Buffer,
    gate_scales: &Buffer,
    gate_biases: &Buffer,
    up_packed: &Buffer,
    up_scales: &Buffer,
    up_biases: &Buffer,
    out_half: &Buffer,
) -> Result<super::activation::RawF16Act, GpuError> {
    let rows = x_half.rows();
    let in_features = x_half.cols();
    let dst = super::activation::RawF16Act::unpadded(out_half.clone(), rows, out_features)?;
    encode_affine_g64_matmul_gate_up_swiglu_sg_tensor_sk8_m16_to_f16_inner(
        encoder,
        5,
        Q5_MATMUL_GATE_UP_SWIGLU_SG_TENSOR_SK8_M16_TO_F16_KERNEL,
        rows,
        out_features,
        in_features,
        x_half.buf(),
        gate_packed,
        gate_scales,
        gate_biases,
        up_packed,
        up_scales,
        up_biases,
        out_half,
    )?;
    Ok(dst)
}

/// Typed [`super::activation::RawF16Act`] wrapper around
/// [`encode_q6_matmul_gate_up_swiglu_sg_tensor_sk8_m16_to_f16`], returning an unpadded
/// `RawF16Act` (`zero_padded_rows = rows`).
#[allow(clippy::too_many_arguments)]
pub fn encode_q6_matmul_gate_up_swiglu_sg_tensor_sk8_m16_to_f16_into(
    encoder: &Encoder<'_>,
    out_features: usize,
    x_half: &super::activation::RawF16Act,
    gate_packed: &Buffer,
    gate_scales: &Buffer,
    gate_biases: &Buffer,
    up_packed: &Buffer,
    up_scales: &Buffer,
    up_biases: &Buffer,
    out_half: &Buffer,
) -> Result<super::activation::RawF16Act, GpuError> {
    let rows = x_half.rows();
    let in_features = x_half.cols();
    let dst = super::activation::RawF16Act::unpadded(out_half.clone(), rows, out_features)?;
    encode_affine_g64_matmul_gate_up_swiglu_sg_tensor_sk8_m16_to_f16_inner(
        encoder,
        6,
        Q6_MATMUL_GATE_UP_SWIGLU_SG_TENSOR_SK8_M16_TO_F16_KERNEL,
        rows,
        out_features,
        in_features,
        x_half.buf(),
        gate_packed,
        gate_scales,
        gate_biases,
        up_packed,
        up_scales,
        up_biases,
        out_half,
    )?;
    Ok(dst)
}

/// Typed [`super::activation::RawF16Act`] wrapper around
/// `q8_matmul_gate_up_swiglu_sg_tensor_sk8_m16_to_f16`, returning an unpadded
/// `RawF16Act` (`zero_padded_rows = rows`).
#[allow(clippy::too_many_arguments)]
pub fn encode_q8_matmul_gate_up_swiglu_sg_tensor_sk8_m16_to_f16_into(
    encoder: &Encoder<'_>,
    out_features: usize,
    x_half: &super::activation::RawF16Act,
    gate_packed: &Buffer,
    gate_scales: &Buffer,
    gate_biases: &Buffer,
    up_packed: &Buffer,
    up_scales: &Buffer,
    up_biases: &Buffer,
    out_half: &Buffer,
) -> Result<super::activation::RawF16Act, GpuError> {
    let rows = x_half.rows();
    let in_features = x_half.cols();
    let dst = super::activation::RawF16Act::unpadded(out_half.clone(), rows, out_features)?;
    encode_affine_g64_matmul_gate_up_swiglu_sg_tensor_sk8_m16_to_f16_inner(
        encoder,
        8,
        Q8_MATMUL_GATE_UP_SWIGLU_SG_TENSOR_SK8_M16_TO_F16_KERNEL,
        rows,
        out_features,
        in_features,
        x_half.buf(),
        gate_packed,
        gate_scales,
        gate_biases,
        up_packed,
        up_scales,
        up_biases,
        out_half,
    )?;
    Ok(dst)
}

/// Typed single-gate (`gates == 1`) wrapper around [`encode_rmsnorm_batched_f16_padded`],
/// returning `RawF16Act` with `zero_padded_rows = padded_rows`.
#[allow(clippy::too_many_arguments)]
pub fn encode_rmsnorm_f16_padded_into(
    encoder: &Encoder<'_>,
    x: &Buffer,
    gamma: &Buffer,
    out_f16: &Buffer,
    out_f32: Option<&Buffer>,
    rows: usize,
    padded_rows: usize,
    hidden_size: usize,
    eps: f32,
) -> Result<super::activation::RawF16Act, GpuError> {
    let dst = super::activation::RawF16Act::new(out_f16.clone(), rows, padded_rows, hidden_size)?;
    encode_rmsnorm_batched_f16_padded(
        encoder,
        x,
        gamma,
        out_f16,
        out_f32,
        rows,
        padded_rows,
        hidden_size,
        1,
        true,
        eps,
    )?;
    Ok(dst)
}

// ---------------------------------------------------------------------------
// 4. Format- & Tree-Parameterized Paged KV Prep & RelPos Attention
// ---------------------------------------------------------------------------

struct ValidatedPagedFmtAttn<'a> {
    paged_fmt_params: RelPosPagedFmtAttnParams,
    flags: u32,
    r_queries: &'a Buffer,
    rel_proj: &'a Buffer,
    q_scale: &'a Buffer,
    r_scale: &'a Buffer,
    sinks: &'a Buffer,
    attn_gate: &'a Buffer,
}

fn validate_relpos_paged_fmt_attention<'a>(
    cfg: RelPosPagedAttentionLaunch<'a>,
    pad0: u32,
    pad1: u32,
) -> Result<ValidatedPagedFmtAttn<'a>, GpuError> {
    if cfg.attn_layer >= cfg.layout.num_attn_layers {
        return Err(GpuError::Encode(format!(
            "attn_layer ({}) out of range for pool layout ({})",
            cfg.attn_layer, cfg.layout.num_attn_layers
        )));
    }
    if cfg.layout.kv_heads != cfg.num_kv_heads || cfg.layout.head_dim != cfg.head_dim {
        return Err(GpuError::Encode(
            "KvPoolLayout (kv_heads, head_dim) mismatch with RelPosPagedAttentionLaunch".into(),
        ));
    }
    if cfg.num_queries == 0 || cfg.num_q_heads == 0 || cfg.num_kv_heads == 0 || cfg.head_dim == 0 {
        return Err(GpuError::Encode(
            "paged attention dimensions must be non-zero".into(),
        ));
    }
    if !cfg.num_q_heads.is_multiple_of(cfg.num_kv_heads) {
        return Err(GpuError::Encode(format!(
            "num_q_heads ({}) must be a multiple of num_kv_heads ({})",
            cfg.num_q_heads, cfg.num_kv_heads
        )));
    }
    if cfg.head_dim > MAX_RELPOS_HEAD_DIM {
        return Err(GpuError::Encode(format!(
            "head_dim ({}) exceeds MAX_RELPOS_HEAD_DIM ({MAX_RELPOS_HEAD_DIM})",
            cfg.head_dim
        )));
    }
    if let Some(0) = cfg.window_size {
        return Err(GpuError::Encode("SWA window_size must be non-zero".into()));
    }
    if cfg.pool.len() < cfg.layout.slot_bytes() {
        return Err(GpuError::Encode(
            "KV pool buffer smaller than 1 slot".into(),
        ));
    }
    let req_pages = (cfg.start_pos + cfg.num_queries).div_ceil(cfg.layout.page_size);
    if cfg.max_pages < req_pages {
        return Err(GpuError::Encode(format!(
            "paged attention max_pages ({}) < required pages ({req_pages})",
            cfg.max_pages
        )));
    }
    check_buf_bytes(
        cfg.page_table,
        checked_f32_bytes(cfg.max_pages, 1, "page_table")?,
        "page_table",
    )?;

    let q_dim = cfg.num_q_heads * cfg.head_dim;
    let q_bytes = checked_f32_bytes(cfg.num_queries, q_dim, "paged attention q")?;
    check_buf_bytes(cfg.q, q_bytes, "paged attention q")?;
    check_buf_bytes(cfg.out, q_bytes, "paged attention out")?;

    let dummy = cfg.q;
    let mut flags = if cfg.layout.format == KvFormat::Bf16 {
        ATTN_FLAG_BF16_KV
    } else {
        0
    };
    let mut qk_th = 1.0f32;
    let mut q_scale_buf = dummy;
    if let Some((th, qsc_opt, clip_keys)) = cfg.qk_clip {
        if !th.is_finite() || th <= 0.0 {
            return Err(GpuError::Encode(
                "qk_clip threshold must be finite and positive".into(),
            ));
        }
        flags |= ATTN_FLAG_Q_CLIP;
        qk_th = th;
        if clip_keys {
            flags |= ATTN_FLAG_CLIP_KEYS;
        }
        if let Some(qsc) = qsc_opt {
            check_buf_bytes(qsc, checked_f32_bytes(q_dim, 1, "q_scale")?, "q_scale")?;
            flags |= ATTN_FLAG_Q_SCALE;
            q_scale_buf = qsc;
        }
    }

    let mut v_eps = 1.0e-6f32;
    if let Some(eps) = cfg.value_rms_norm_eps {
        if !eps.is_finite() || eps <= 0.0 {
            return Err(GpuError::Encode(
                "value_rms_norm_eps must be finite and positive".into(),
            ));
        }
        flags |= ATTN_FLAG_NORM_V;
        v_eps = eps;
    }

    let mut d_rel = 0usize;
    let mut rel_extent = 0usize;
    let mut rel_th = 1.0f32;
    let mut r_queries_buf = dummy;
    let mut rel_proj_buf = dummy;
    let mut r_scale_buf = dummy;
    if let Some(rp_cfg) = cfg.rel_pos {
        let dr = rp_cfg.rel_dim;
        let re = rp_cfg.rel_extent;
        if dr == 0 || re == 0 || dr > MAX_RELPOS_DIM {
            return Err(GpuError::Encode(format!(
                "invalid rel_pos dimensions d_rel={dr} (max {MAX_RELPOS_DIM}), rel_extent={re}"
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
        d_rel = dr;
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

    let paged_fmt_params = RelPosPagedFmtAttnParams {
        num_queries: cfg.num_queries as u32,
        num_q_heads: cfg.num_q_heads as u32,
        num_kv_heads: cfg.num_kv_heads as u32,
        head_dim: cfg.head_dim as u32,
        start_pos: cfg.start_pos as u32,
        window_size: cfg.window_size.unwrap_or(0) as u32,
        d_rel: d_rel as u32,
        rel_extent: rel_extent as u32,
        flags,
        log_n_floor,
        log_alpha,
        qk_clip_threshold: qk_th,
        rel_clip_threshold: rel_th,
        v_rms_eps: v_eps,
        pad0,
        pad1,
        slot_bytes: cfg.layout.slot_bytes() as u64,
        k_offset: cfg.layout.k_offset(cfg.attn_layer),
        k_scale_offset: cfg.layout.k_scale_offset(cfg.attn_layer),
        v_offset: cfg.layout.v_offset(cfg.attn_layer),
        v_scale_offset: cfg.layout.v_scale_offset(cfg.attn_layer),
        page_size: cfg.layout.page_size as u32,
        max_pages: cfg.max_pages as u32,
    };

    Ok(ValidatedPagedFmtAttn {
        paged_fmt_params,
        flags,
        r_queries: r_queries_buf,
        rel_proj: rel_proj_buf,
        q_scale: q_scale_buf,
        r_scale: r_scale_buf,
        sinks: sinks_buf,
        attn_gate: gate_buf,
    })
}

/// Try dispatching the fused `K + V` causal-tree 4-tap `ShortConv` + `K` L2 clip + `V` RMSNorm +
/// direct paged `Int8`/`Bf16` pool write kernel (`1..=4` lanes, `head_dim == 128`).
///
/// Returns `Ok(true)` when the fused kernel was dispatched and `Ok(false)` when callers should fall
/// back to separate `encode_shortconv_kv_pair_tree_batched` + `encode_kv_prep_paged_batched_fmt`.
#[allow(clippy::too_many_arguments)]
pub fn try_encode_shortconv_kv_pair_tree_kv_prep_paged_b4(
    encoder: &Encoder<'_>,
    total_tokens: usize,
    kernel_size: usize,
    plain_scale: bool,
    k_in: &Buffer,
    v_in: &Buffer,
    k_static_weights: &Buffer,
    v_static_weights: &Buffer,
    dynamic_taps: Option<(&Buffer, &Buffer, usize)>,
    pool: &Buffer,
    layout: KvPoolLayout,
    attn_layer: usize,
    k_clip_threshold: f32,
    v_rms_eps: f32,
    k_lanes: &[ShortConvLaneSlice<'_>],
    v_lanes: &[ShortConvLaneSlice<'_>],
    paged_lanes: &[RelPosPagedLaneSlice<'_>],
    tree_slots: &Buffer,
    max_rows_stride: usize,
) -> Result<bool, GpuError> {
    let kernel = match layout.format {
        KvFormat::Int8 => SHORTCONV_KV_PAIR_TREE_KV_PREP_PAGED_B4_INT8_KERNEL,
        KvFormat::Bf16 => SHORTCONV_KV_PAIR_TREE_KV_PREP_PAGED_B4_BF16_KERNEL,
        KvFormat::Fp32 | KvFormat::HqK4V3 => return Ok(false),
    };
    if !encoder.device.pipelines.contains_key(kernel) {
        return Ok(false);
    }
    if kernel_size != 4
        || layout.head_dim != 128
        || layout.kv_heads == 0
        || total_tokens == 0
        || attn_layer >= layout.num_attn_layers
        || paged_lanes.is_empty()
        || paged_lanes.len() > 4
        || k_lanes.len() != paged_lanes.len()
        || v_lanes.len() != paged_lanes.len()
        || max_rows_stride == 0
    {
        return Ok(false);
    }
    if ((layout.slot_bytes()
        | layout.k_offset(attn_layer) as usize
        | layout.v_offset(attn_layer) as usize)
        & 15)
        != 0
    {
        return Ok(false);
    }
    if !k_clip_threshold.is_finite()
        || k_clip_threshold <= 0.0
        || !v_rms_eps.is_finite()
        || v_rms_eps <= 0.0
    {
        return Err(GpuError::Encode(
            "KV prep clip_threshold and v_rms_eps must be finite and positive".into(),
        ));
    }

    let kv_dim = layout.kv_heads * layout.head_dim;
    let in_bytes = checked_f32_bytes(total_tokens, kv_dim, "fused KV shortconv+prep in")?;
    check_buf_bytes(k_in, in_bytes, "fused KV shortconv+prep k_in")?;
    check_buf_bytes(v_in, in_bytes, "fused KV shortconv+prep v_in")?;
    let sw_bytes = checked_f32_bytes(kv_dim, kernel_size, "fused KV shortconv static_w")?;
    check_buf_bytes(k_static_weights, sw_bytes, "fused KV shortconv k_static_w")?;
    check_buf_bytes(v_static_weights, sw_bytes, "fused KV shortconv v_static_w")?;
    if pool.len() < layout.slot_bytes() {
        return Err(GpuError::Encode(
            "KV pool buffer smaller than 1 slot".into(),
        ));
    }
    let slots_bytes = paged_lanes
        .len()
        .checked_mul(max_rows_stride)
        .and_then(|n| n.checked_mul(16))
        .ok_or_else(|| GpuError::Encode("tree_slots size overflow".into()))?;
    check_buf_bytes(tree_slots, slots_bytes, "fused KV shortconv tree_slots")?;

    let (has_dyn, k_dyn_buf, v_dyn_buf) = match dynamic_taps {
        Some((kd, vd, num_heads)) => {
            if num_heads != layout.kv_heads {
                return Ok(false);
            }
            let dyn_bytes = checked_f32_bytes(
                total_tokens,
                num_heads * kernel_size,
                "fused KV shortconv dyn_taps",
            )?;
            check_buf_bytes(kd, dyn_bytes, "fused KV shortconv k_dyn")?;
            check_buf_bytes(vd, dyn_bytes, "fused KV shortconv v_dyn")?;
            (1u32, kd, vd)
        }
        None => (0u32, k_static_weights, v_static_weights),
    };

    for idx in 0..paged_lanes.len() {
        let kl = &k_lanes[idx];
        let vl = &v_lanes[idx];
        let pl = &paged_lanes[idx];
        if kl.row_offset != pl.row_offset
            || vl.row_offset != pl.row_offset
            || kl.rows != pl.rows
            || vl.rows != pl.rows
            || pl.rows == 0
            || pl.rows > max_rows_stride
            || pl.row_offset.saturating_add(pl.rows) > total_tokens
        {
            return Ok(false);
        }
        let k_ring_bytes = checked_f32_bytes(kl.ring_slots, kv_dim, "fused KV shortconv k_ring")?;
        let v_ring_bytes = checked_f32_bytes(vl.ring_slots, kv_dim, "fused KV shortconv v_ring")?;
        check_buf_bytes(kl.ring, k_ring_bytes, "fused KV shortconv k_ring")?;
        check_buf_bytes(vl.ring, v_ring_bytes, "fused KV shortconv v_ring")?;
        let req_pages = (pl.start_pos + pl.rows).div_ceil(layout.page_size);
        if pl.max_pages < req_pages {
            return Err(GpuError::Encode(format!(
                "lane max_pages ({}) < required pages ({req_pages})",
                pl.max_pages
            )));
        }
        check_buf_bytes(
            pl.page_table,
            checked_f32_bytes(pl.max_pages, 1, "lane page_table")?,
            "lane page_table",
        )?;
    }

    let lane_meta = BatchedLaneMeta::from_paged_kv_lanes(paged_lanes);
    let params = ShortConvKvPrepPagedB4Params {
        slot_bytes: layout.slot_bytes() as u64,
        k_offset: layout.k_offset(attn_layer),
        k_scale_offset: layout.k_scale_offset(attn_layer),
        v_offset: layout.v_offset(attn_layer),
        v_scale_offset: layout.v_scale_offset(attn_layer),
        page_size: layout.page_size as u32,
        num_kv_heads: layout.kv_heads as u32,
        num_lanes: paged_lanes.len() as u32,
        max_rows_stride: max_rows_stride as u32,
        has_dyn,
        plain_scale: u32::from(plain_scale),
        k_clip_threshold,
        v_rms_eps,
    };

    encoder.bind(0, k_in);
    encoder.bind(1, v_in);
    encoder.bind(2, k_static_weights);
    encoder.bind(3, v_static_weights);
    encoder.bind(4, k_dyn_buf);
    encoder.bind(5, v_dyn_buf);
    encoder.bind(6, pool);
    encoder.bind(7, tree_slots);
    let fb_kr = k_lanes[0].ring;
    let fb_vr = v_lanes[0].ring;
    let fb_pt = paged_lanes[0].page_table;
    for idx in 0..4 {
        encoder.bind(8 + idx, k_lanes.get(idx).map_or(fb_kr, |l| l.ring));
    }
    for idx in 0..4 {
        encoder.bind(12 + idx, v_lanes.get(idx).map_or(fb_vr, |l| l.ring));
    }
    for idx in 0..4 {
        encoder.bind(
            16 + idx,
            paged_lanes.get(idx).map_or(fb_pt, |l| l.page_table),
        );
    }
    encoder.set_bytes(20, params.as_bytes());
    encoder.set_bytes(21, lane_meta.as_bytes_for(paged_lanes.len()));
    encoder.dispatch_threadgroups(kernel, layout.kv_heads, paged_lanes.len(), 32)?;
    Ok(true)
}

/// Multi-lane (`>= 1`, chunked in groups of `8`) fused `K` L2 clip + `V` RMSNorm +
/// direct `KvFormat::{Fp32, Bf16, Int8}` write into `pool` (`KvPagePool`).
#[allow(clippy::too_many_arguments)]
pub fn encode_kv_prep_paged_batched_fmt(
    encoder: &Encoder<'_>,
    k_in: &Buffer,
    v_in: &Buffer,
    pool: &Buffer,
    layout: KvPoolLayout,
    attn_layer: usize,
    total_tokens: usize,
    k_clip_threshold: f32,
    v_rms_eps: f32,
    lanes: &[RelPosPagedLaneSlice<'_>],
) -> Result<(), GpuError> {
    if layout.format == KvFormat::Bf16 {
        return encode_kv_prep_paged_batched_bf16(
            encoder,
            k_in,
            v_in,
            pool,
            layout,
            attn_layer,
            total_tokens,
            k_clip_threshold,
            v_rms_eps,
            lanes,
        );
    }
    if lanes.is_empty() || total_tokens == 0 {
        return Err(GpuError::Encode(
            "encode_kv_prep_paged_batched_fmt requires non-empty lanes and tokens".into(),
        ));
    }
    if attn_layer >= layout.num_attn_layers {
        return Err(GpuError::Encode(
            "attn_layer out of range for KvPoolLayout".into(),
        ));
    }
    if layout.head_dim > MAX_RELPOS_HEAD_DIM {
        return Err(GpuError::Encode(format!(
            "head_dim ({}) exceeds MAX_RELPOS_HEAD_DIM ({MAX_RELPOS_HEAD_DIM})",
            layout.head_dim
        )));
    }
    if !k_clip_threshold.is_finite()
        || k_clip_threshold <= 0.0
        || !v_rms_eps.is_finite()
        || v_rms_eps <= 0.0
    {
        return Err(GpuError::Encode(
            "KV prep clip_threshold and v_rms_eps must be finite and positive".into(),
        ));
    }
    let kv_dim = layout.kv_heads * layout.head_dim;
    let in_bytes = checked_f32_bytes(total_tokens, kv_dim, "paged KV prep in")?;
    check_buf_bytes(k_in, in_bytes, "paged KV prep k_in")?;
    check_buf_bytes(v_in, in_bytes, "paged KV prep v_in")?;
    if pool.len() < layout.slot_bytes() {
        return Err(GpuError::Encode(
            "KV pool buffer smaller than 1 slot".into(),
        ));
    }

    let kernel = match layout.format {
        KvFormat::Fp32 => KV_PREP_PAGED_BATCHED_FP32_KERNEL,
        KvFormat::Int8 => KV_PREP_PAGED_BATCHED_INT8_KERNEL,
        KvFormat::Bf16 => unreachable!(),
        KvFormat::HqK4V3 => {
            return Err(GpuError::Encode(
                "relpos kv_prep_paged_batched does not support KvFormat::HqK4V3".into(),
            ));
        }
    };

    for chunk in lanes.chunks(MAX_BATCHED_STATE_LANES) {
        let mut max_lane_rows = 0usize;
        for l in chunk {
            if l.rows == 0 || l.row_offset.saturating_add(l.rows) > total_tokens {
                return Err(GpuError::Encode(
                    "invalid RelPosPagedLaneSlice bounds".into(),
                ));
            }
            let req_pages = (l.start_pos + l.rows).div_ceil(layout.page_size);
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
            max_lane_rows = max_lane_rows.max(l.rows);
        }

        let params = KvPrepPagedFmtBatchedParams {
            slot_bytes: layout.slot_bytes() as u64,
            k_offset: layout.k_offset(attn_layer),
            k_scale_offset: layout.k_scale_offset(attn_layer),
            v_offset: layout.v_offset(attn_layer),
            v_scale_offset: layout.v_scale_offset(attn_layer),
            page_size: layout.page_size as u32,
            num_kv_heads: layout.kv_heads as u32,
            head_dim: layout.head_dim as u32,
            num_lanes: chunk.len() as u32,
            max_lane_rows: max_lane_rows as u32,
            k_clip_threshold,
            v_rms_eps,
            pad0: 0,
        };

        let lane_meta = BatchedLaneMeta::from_paged_kv_lanes(chunk);

        encoder.bind(0, k_in);
        encoder.bind(1, v_in);
        encoder.bind(2, pool);
        let fb_pt = chunk[0].page_table;
        for idx in 0..MAX_BATCHED_STATE_LANES {
            encoder.bind(3 + idx, chunk.get(idx).map_or(fb_pt, |l| l.page_table));
        }
        encoder.set_bytes(11, params.as_bytes());
        encoder.set_bytes(12, lane_meta.as_bytes_for(chunk.len()));
        encoder.dispatch_threadgroups(kernel, layout.kv_heads, chunk.len() * max_lane_rows, 32)?;
    }
    Ok(())
}

/// Dispatch general 8-simdgroup paged relative-position attention (`Fp32`, `Bf16`, or `Int8` KV).
pub fn encode_relpos_paged_attention_fmt(
    encoder: &Encoder<'_>,
    mut cfg: RelPosPagedAttentionLaunch<'_>,
) -> Result<(), GpuError> {
    if cfg.layout.format == KvFormat::Bf16 {
        return encode_relpos_paged_attention_bf16_kv(encoder, cfg);
    }
    let mut k_batch_buf = cfg.q;
    let mut v_batch_buf = cfg.q;
    let mut has_f32_batch = 0u32;
    if let Some((kb, vb, v_eps)) = cfg.f32_batch_kv {
        if !v_eps.is_finite() || v_eps <= 0.0 {
            return Err(GpuError::Encode(
                "f32_batch_kv v_rms_eps must be finite and positive".into(),
            ));
        }
        let kv_bytes = checked_f32_bytes(
            cfg.num_queries,
            cfg.num_kv_heads.saturating_mul(cfg.head_dim),
            "paged attention f32_batch_kv",
        )?;
        check_buf_bytes(kb, kv_bytes, "f32_batch_kv k")?;
        check_buf_bytes(vb, kv_bytes, "f32_batch_kv v")?;
        k_batch_buf = kb;
        v_batch_buf = vb;
        has_f32_batch = 1;
        if cfg.value_rms_norm_eps.is_none() {
            cfg.value_rms_norm_eps = Some(v_eps);
        }
    }
    let mut v = validate_relpos_paged_fmt_attention(cfg, has_f32_batch, 0)?;
    if has_f32_batch != 0 && cfg.value_rms_norm_eps.is_some() {
        v.paged_fmt_params.flags = v.flags & !ATTN_FLAG_NORM_V;
    }

    let kernel = match cfg.layout.format {
        KvFormat::Fp32 => ATTN_RELPOS_PAGED_FP32_KV_KERNEL,
        KvFormat::Int8 => ATTN_RELPOS_PAGED_INT8_KV_KERNEL,
        KvFormat::Bf16 => unreachable!(),
        KvFormat::HqK4V3 => {
            return Err(GpuError::Encode(
                "relpos paged attention does not support KvFormat::HqK4V3".into(),
            ));
        }
    };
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
    encoder.bind(10, k_batch_buf);
    encoder.bind(11, v_batch_buf);
    encoder.set_bytes(12, v.paged_fmt_params.as_bytes());
    encoder.dispatch_threadgroups(kernel, cfg.num_q_heads, cfg.num_queries, 256)
}

/// Dispatch single-lane GQA-shared Split-KV paged attention (`Fp32`, `Bf16`, or `Int8` KV),
/// falling back to [`encode_relpos_paged_attention_fmt`] on non-128 `head_dim`.
pub fn encode_relpos_paged_attention_split_fmt(
    encoder: &Encoder<'_>,
    cfg: RelPosPagedAttentionLaunch<'_>,
    scratch: RelPosAttnSplitScratch<'_>,
) -> Result<(), GpuError> {
    if cfg.layout.format == KvFormat::Bf16 {
        return encode_relpos_paged_attention_bf16_kv_split(encoder, cfg, scratch);
    }
    if cfg.layout.format == KvFormat::Fp32 {
        let lane = RelPosPagedLaneSlice {
            row_offset: 0,
            rows: cfg.num_queries,
            start_pos: cfg.start_pos,
            window_size: cfg.window_size,
            page_table: cfg.page_table,
            max_pages: cfg.max_pages,
        };
        let n_rep = cfg.num_q_heads.checked_div(cfg.num_kv_heads).unwrap_or(0);
        if cfg.head_dim == 128
            && (1..=4).contains(&n_rep)
            && cfg.value_rms_norm_eps.is_none()
            && !cfg.qk_clip.is_some_and(|(_, _, ck)| ck)
            && cfg.f32_batch_kv.is_none()
        {
            return encode_relpos_paged_attention_split_batched_fmt(
                encoder,
                cfg,
                &[lane],
                scratch,
                None,
            );
        }
        return encode_relpos_paged_attention_fmt(encoder, cfg);
    }

    let probe = validate_relpos_paged_fmt_attention(cfg, 1, 1)?;
    let n_rep = cfg.num_q_heads / cfg.num_kv_heads;
    let eligible = cfg.head_dim == 128
        && (1..=4).contains(&n_rep)
        && cfg.f32_batch_kv.is_none()
        && (probe.flags & (ATTN_FLAG_CLIP_KEYS | ATTN_FLAG_NORM_V)) == 0;
    if !eligible {
        return encode_relpos_paged_attention_fmt(encoder, cfg);
    }

    let max_splits_from_scratch = (scratch.max_slots_per_head / cfg.num_queries).max(1);
    let pos_last = cfg.start_pos + cfg.num_queries - 1;
    let k_end_last = pos_last + 1;
    let max_visible = match cfg.window_size {
        Some(w) => k_end_last.min(w),
        None => k_end_last,
    };

    let want_splits = if max_visible < 128 {
        1
    } else if cfg.num_queries == 1 {
        384usize
            .div_ceil(cfg.num_kv_heads)
            .clamp(1, 48)
            .min(max_visible.div_ceil(32))
            .min(max_splits_from_scratch)
    } else {
        768usize
            .div_ceil(cfg.num_kv_heads * cfg.num_queries)
            .clamp(1, 12)
            .min(max_visible.div_ceil(32))
            .min(max_splits_from_scratch)
    }
    .max(1);
    let chunk_keys = max_visible.div_ceil(want_splits).div_ceil(32) * 32;
    let splits = max_visible.div_ceil(chunk_keys).max(1);

    let total_slots = cfg
        .num_queries
        .checked_mul(splits)
        .ok_or_else(|| GpuError::Encode("split-KV slot count overflow".into()))?;
    if splits > 1 {
        check_buf_bytes(
            scratch.partial_v,
            checked_f32_bytes(total_slots, cfg.num_q_heads * 128, "split partial_v")?,
            "split partial_v",
        )?;
        check_buf_bytes(
            scratch.partial_ml,
            checked_f32_bytes(total_slots, cfg.num_q_heads * 2, "split partial_ml")?,
            "split partial_ml",
        )?;
    }

    let v = validate_relpos_paged_fmt_attention(cfg, splits as u32, chunk_keys as u32)?;
    encoder.bind(0, cfg.q);
    encoder.bind(1, cfg.pool);
    encoder.bind(2, cfg.page_table);
    encoder.bind(3, v.r_queries);
    encoder.bind(4, v.rel_proj);
    encoder.bind(5, v.q_scale);
    encoder.bind(6, v.r_scale);
    encoder.bind(7, v.sinks);
    encoder.bind(8, v.attn_gate);
    encoder.bind(9, scratch.partial_v);
    encoder.bind(10, scratch.partial_ml);
    encoder.bind(11, cfg.out);
    encoder.set_bytes(12, v.paged_fmt_params.as_bytes());
    encoder.dispatch_threadgroups(
        ATTN_RELPOS_PAGED_INT8_KV_GQA_SPLIT_KERNEL,
        cfg.num_kv_heads * splits,
        cfg.num_queries,
        32,
    )?;

    if splits > 1 {
        encoder.bind(0, scratch.partial_v);
        encoder.bind(1, scratch.partial_ml);
        encoder.bind(2, v.sinks);
        encoder.bind(3, v.attn_gate);
        encoder.bind(4, cfg.out);
        encoder.set_bytes(5, v.paged_fmt_params.base_params().as_bytes());
        encoder.dispatch_threadgroups(
            ATTN_RELPOS_BF16_KV_REDUCE_KERNEL,
            cfg.num_q_heads,
            cfg.num_queries,
            32,
        )?;
    }
    Ok(())
}

/// Dispatch multi-lane (`1..=8`) GQA-shared Split-KV paged attention (`Fp32`, `Bf16`, or `Int8` KV),
/// optionally applying per-lane branching tree masks (`tree_meta: [lanes.len(), 32]` `uint2(depth, anc_mask)`).
pub fn encode_relpos_paged_attention_split_batched_fmt(
    encoder: &Encoder<'_>,
    base_cfg: RelPosPagedAttentionLaunch<'_>,
    lanes: &[RelPosPagedLaneSlice<'_>],
    scratch: RelPosAttnSplitScratch<'_>,
    tree_meta: Option<&Buffer>,
) -> Result<(), GpuError> {
    encode_relpos_paged_attention_split_batched_fmt_t16_opt(
        encoder, base_cfg, lanes, scratch, tree_meta, None,
    )
}

/// Dispatch multi-lane (`1..=8`) GQA-shared Split-KV paged attention (`Fp32`, `Bf16`, or `Int8` KV),
/// optionally applying per-lane branching tree masks and using transposed `[rel_extent, 16]`
/// `rel_proj_t` on Apple10+ Metal 4 `Bf16` Split-KV paths.
pub fn encode_relpos_paged_attention_split_batched_fmt_t16_opt(
    encoder: &Encoder<'_>,
    base_cfg: RelPosPagedAttentionLaunch<'_>,
    lanes: &[RelPosPagedLaneSlice<'_>],
    scratch: RelPosAttnSplitScratch<'_>,
    tree_meta: Option<&Buffer>,
    rel_proj_t: Option<&Buffer>,
) -> Result<(), GpuError> {
    // Apple10 Metal 4 direct-DMA `bfloat` Split-KV GQA-shared attention across `1..=8` lanes
    // (`page_size == 32`, `HD == 128`, `1 <= GQA <= 4`, `1 <= lane.rows <= 32`, causal & tree):
    // dispatching per-lane Metal 4 Tensor Split-KV outperforms scalar `b8` on multi-lane
    // long-context verify while slicing `tree_meta` at `lane_idx * 32 * 8` bytes.
    if base_cfg.layout.format == KvFormat::Bf16
        && base_cfg.layout.page_size == 32
        && base_cfg.head_dim == 128
        && !lanes.is_empty()
        && lanes.len() <= MAX_BATCHED_STATE_LANES
        && base_cfg.value_rms_norm_eps.is_none()
        && !base_cfg.qk_clip.is_some_and(|(_, _, clip_keys)| clip_keys)
        && base_cfg
            .rel_pos
            .is_none_or(|r| r.rel_dim <= MAX_RELPOS_FLASH_DIM)
    {
        let n_rep = base_cfg
            .num_q_heads
            .checked_div(base_cfg.num_kv_heads)
            .unwrap_or(0);
        let tensor_kernel = if tree_meta.is_some() {
            super::relpos_prefill::ATTN_RELPOS_PAGED_TREE_TENSOR_GQA_SPLIT_HD128_KERNEL
        } else {
            super::relpos_prefill::ATTN_RELPOS_PAGED_TENSOR_GQA_SPLIT_HD128_KERNEL
        };
        if (1..=4).contains(&n_rep)
            && encoder
                .device()
                .max_threads_per_threadgroup(tensor_kernel)
                .is_some()
            && lanes.iter().all(|l| (1..=32).contains(&l.rows))
            && lanes.iter().any(|l| {
                let k_end = l.start_pos + l.rows;
                let vis = match l.window_size {
                    Some(w) => k_end.min(w),
                    None => k_end,
                };
                l.rows >= 2 && (vis > 256 || l.rows < 16)
            })
        {
            if let Some(tm) = tree_meta {
                let req_tm = if lanes.len() == 1
                    && lanes[0].row_offset == 0
                    && lanes[0].rows == base_cfg.num_queries
                {
                    lanes[0].rows.checked_mul(8)
                } else {
                    lanes.len().checked_mul(32 * 8)
                }
                .ok_or_else(|| GpuError::Encode("tree_meta byte overflow".into()))?;
                check_buf_bytes(tm, req_tm, "paged attention tree_meta")?;
            }
            let q_dim = base_cfg.num_q_heads * base_cfg.head_dim;
            for (li, l) in lanes.iter().enumerate() {
                if l.rows == 0 || l.row_offset.saturating_add(l.rows) > base_cfg.num_queries {
                    return Err(GpuError::Encode(
                        "invalid RelPosPagedLaneSlice bounds".into(),
                    ));
                }
                if let Some(0) = l.window_size {
                    return Err(GpuError::Encode("SWA window_size must be non-zero".into()));
                }
                let q_l = base_cfg.q.f32_rows(l.row_offset, l.rows, q_dim)?;
                let r_q_l = match base_cfg.rel_pos {
                    Some(rp) if rp.rel_dim > 0 => Some(rp.r_queries.f32_rows(
                        l.row_offset,
                        l.rows,
                        base_cfg.num_q_heads * rp.rel_dim,
                    )?),
                    _ => None,
                };
                let sinks_l = match base_cfg.sinks {
                    Some(s) => Some(s.f32_rows(l.row_offset, l.rows, base_cfg.num_q_heads)?),
                    None => None,
                };
                let gate_l = match base_cfg.attn_gate {
                    Some(g) => Some(g.f32_rows(l.row_offset, l.rows, q_dim)?),
                    None => None,
                };
                let out_l = base_cfg.out.f32_rows(l.row_offset, l.rows, q_dim)?;
                let rel_pos_l = base_cfg
                    .rel_pos
                    .map(|rp| super::loop_ops::RelPosBiasLaunch {
                        r_queries: r_q_l.as_ref().unwrap_or(rp.r_queries),
                        ..rp
                    });
                let lane_cfg = RelPosPagedAttentionLaunch {
                    num_queries: l.rows,
                    start_pos: l.start_pos,
                    window_size: l.window_size,
                    page_table: l.page_table,
                    max_pages: l.max_pages,
                    q: &q_l,
                    rel_pos: rel_pos_l,
                    sinks: sinks_l.as_ref(),
                    attn_gate: gate_l.as_ref(),
                    out: &out_l,
                    ..base_cfg
                };
                if l.rows == 1 {
                    encode_relpos_paged_attention_bf16_kv_split(encoder, lane_cfg, scratch)?;
                } else {
                    let tm_l = match tree_meta {
                        Some(tm) => {
                            let byte_off = if lanes.len() == 1 { 0 } else { li * 32 * 8 };
                            Some(tm.byte_slice(byte_off, l.rows * 8)?)
                        }
                        None => None,
                    };
                    super::relpos_prefill::encode_relpos_paged_attention_tensor_gqa_split_t16_opt(
                        encoder,
                        lane_cfg,
                        scratch,
                        tm_l.as_ref(),
                        rel_proj_t,
                    )?;
                }
            }
            return Ok(());
        }
    }
    if tree_meta.is_none() && base_cfg.layout.format == KvFormat::Bf16 {
        return encode_relpos_paged_attention_bf16_kv_split_batched(
            encoder, base_cfg, lanes, scratch,
        );
    }
    if lanes.is_empty() || lanes.len() > MAX_BATCHED_STATE_LANES {
        return Err(GpuError::Encode(format!(
            "encode_relpos_paged_attention_split_batched_fmt requires 1..={MAX_BATCHED_STATE_LANES} lanes, got {}",
            lanes.len()
        )));
    }
    let n_rep = base_cfg
        .num_q_heads
        .checked_div(base_cfg.num_kv_heads)
        .unwrap_or(0);
    if base_cfg.head_dim != 128
        || !(1..=4).contains(&n_rep)
        || base_cfg.value_rms_norm_eps.is_some()
        || base_cfg.qk_clip.is_some_and(|(_, _, clip_keys)| clip_keys)
    {
        return Err(GpuError::Encode(
            "encode_relpos_paged_attention_split_batched_fmt requires HD=128, 1<=GQA<=4, pre-clipped K, and pre-normalized V".into(),
        ));
    }

    let mut max_lane_rows = 0usize;
    let mut max_visible = 1usize;
    for l in lanes {
        if l.rows == 0 || l.row_offset.saturating_add(l.rows) > base_cfg.num_queries {
            return Err(GpuError::Encode(
                "invalid RelPosPagedLaneSlice bounds".into(),
            ));
        }
        if tree_meta.is_some() && l.rows > 32 {
            return Err(GpuError::Encode(
                "tree paged attention requires lane.rows <= 32".into(),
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
        let scan_end = l.start_pos + l.rows;
        let vis = match l.window_size {
            // In tree mode, physical scan starts at `min(k_start, start_pos)`, so at most
            // `window_size + lane.rows` physical slots are scanned.
            Some(w) if tree_meta.is_some() => scan_end.min(w.saturating_add(l.rows)),
            Some(w) => scan_end.min(w),
            None => scan_end,
        };
        max_visible = max_visible.max(vis);
        max_lane_rows = max_lane_rows.max(l.rows);
    }

    if let Some(tm) = tree_meta {
        check_buf_bytes(
            tm,
            lanes
                .len()
                .checked_mul(32 * 8)
                .ok_or_else(|| GpuError::Encode("tree_meta byte overflow".into()))?,
            "paged attention tree_meta",
        )?;
    }

    let max_splits_from_scratch = (scratch.max_slots_per_head / base_cfg.num_queries).max(1);
    let want_splits = if max_visible < 128 {
        1
    } else if base_cfg.num_queries == 1 {
        384usize
            .div_ceil(base_cfg.num_kv_heads)
            .clamp(1, 48)
            .min(max_visible.div_ceil(32))
            .min(max_splits_from_scratch)
    } else {
        768usize
            .div_ceil(base_cfg.num_kv_heads * base_cfg.num_queries)
            .clamp(1, 16)
            .min(max_visible.div_ceil(32))
            .min(max_splits_from_scratch)
    }
    .max(1);
    let chunk_keys = max_visible.div_ceil(want_splits).div_ceil(32) * 32;
    let splits = max_visible.div_ceil(chunk_keys).max(1);

    let total_slots = base_cfg
        .num_queries
        .checked_mul(splits)
        .ok_or_else(|| GpuError::Encode("split-KV slot count overflow".into()))?;
    if splits > 1 {
        check_buf_bytes(
            scratch.partial_v,
            checked_f32_bytes(total_slots, base_cfg.num_q_heads * 128, "split partial_v")?,
            "split partial_v",
        )?;
        check_buf_bytes(
            scratch.partial_ml,
            checked_f32_bytes(total_slots, base_cfg.num_q_heads * 2, "split partial_ml")?,
            "split partial_ml",
        )?;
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
    let v = validate_relpos_paged_fmt_attention(val_cfg, splits as u32, chunk_keys as u32)?;

    let use_tree_entry = tree_meta.is_some() || base_cfg.layout.format == KvFormat::Fp32;
    let bparams = v.paged_fmt_params.into_batched(
        lanes.len() as u32,
        max_lane_rows as u32,
        u32::from(tree_meta.is_some()),
    );

    let lane_meta = BatchedLaneMeta::from_paged_attn_lanes(lanes);
    let lane_max_pages = BatchedLaneMaxPages::from_paged_lanes(lanes);

    encoder.bind(0, base_cfg.q);
    encoder.bind(1, base_cfg.pool);
    encoder.bind(2, v.r_queries);
    encoder.bind(3, v.rel_proj);
    encoder.bind(4, v.q_scale);
    encoder.bind(5, v.r_scale);
    encoder.bind(6, v.sinks);
    encoder.bind(7, v.attn_gate);
    encoder.bind(8, scratch.partial_v);
    encoder.bind(9, scratch.partial_ml);
    encoder.bind(10, base_cfg.out);
    let fb_pt = lanes[0].page_table;
    for idx in 0..MAX_BATCHED_STATE_LANES {
        encoder.bind(11 + idx, lanes.get(idx).map_or(fb_pt, |l| l.page_table));
    }

    if use_tree_entry {
        let kernel = match base_cfg.layout.format {
            KvFormat::Bf16 => ATTN_RELPOS_PAGED_TREE_BF16_KV_GQA_SPLIT_B8_KERNEL,
            KvFormat::Int8 => ATTN_RELPOS_PAGED_TREE_INT8_KV_GQA_SPLIT_B8_KERNEL,
            KvFormat::Fp32 => ATTN_RELPOS_PAGED_TREE_FP32_KV_GQA_SPLIT_B8_KERNEL,
            KvFormat::HqK4V3 => {
                return Err(GpuError::Encode(
                    "relpos paged tree attention does not support KvFormat::HqK4V3".into(),
                ));
            }
        };
        encoder.bind(19, tree_meta.unwrap_or(fb_pt));
        encoder.set_bytes(20, bparams.as_bytes());
        encoder.set_bytes(21, lane_meta.as_bytes_for(lanes.len()));
        encoder.set_bytes(22, lane_max_pages.as_bytes_for(lanes.len()));
        encoder.dispatch_threadgroups(
            kernel,
            base_cfg.num_kv_heads * splits,
            lanes.len() * max_lane_rows,
            32,
        )?;
    } else {
        encoder.set_bytes(19, bparams.as_bytes());
        encoder.set_bytes(20, lane_meta.as_bytes_for(lanes.len()));
        encoder.set_bytes(21, lane_max_pages.as_bytes_for(lanes.len()));
        encoder.dispatch_threadgroups(
            ATTN_RELPOS_PAGED_INT8_KV_GQA_SPLIT_B8_KERNEL,
            base_cfg.num_kv_heads * splits,
            lanes.len() * max_lane_rows,
            32,
        )?;
    }

    if splits > 1 {
        encoder.bind(0, scratch.partial_v);
        encoder.bind(1, scratch.partial_ml);
        encoder.bind(2, v.sinks);
        encoder.bind(3, v.attn_gate);
        encoder.bind(4, base_cfg.out);
        encoder.set_bytes(5, v.paged_fmt_params.base_params().as_bytes());
        encoder.dispatch_threadgroups(
            ATTN_RELPOS_BF16_KV_REDUCE_KERNEL,
            base_cfg.num_q_heads,
            base_cfg.num_queries,
            32,
        )?;
    }
    Ok(())
}

fn check_paged_flash_hd128_fmt_invariants(
    cfg: RelPosPagedAttentionLaunch<'_>,
) -> Result<(), GpuError> {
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

/// Dispatch universal Apple7-Apple10+ `simdgroup_half8x8` paged FlashAttention-2
/// (`Bf16`, `Int8`, or `Fp32` KV).
pub fn encode_relpos_paged_attention_mma_hd128_fmt(
    encoder: &Encoder<'_>,
    cfg: RelPosPagedAttentionLaunch<'_>,
) -> Result<(), GpuError> {
    if cfg.layout.format == KvFormat::Bf16 {
        return encode_relpos_paged_attention_mma_hd128(encoder, cfg);
    }
    check_paged_flash_hd128_fmt_invariants(cfg)?;
    let v = validate_relpos_paged_fmt_attention(cfg, 0, 0)?;
    let kernel = match cfg.layout.format {
        KvFormat::Int8 => ATTN_RELPOS_PAGED_MMA_INT8_HD128_KERNEL,
        KvFormat::Fp32 => ATTN_RELPOS_PAGED_MMA_FP32_HD128_KERNEL,
        KvFormat::Bf16 => unreachable!(),
        KvFormat::HqK4V3 => {
            return Err(GpuError::Encode(
                "relpos paged MMA attention does not support KvFormat::HqK4V3".into(),
            ));
        }
    };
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
    encoder.set_bytes(10, v.paged_fmt_params.as_bytes());
    encoder.dispatch_threadgroups(kernel, cfg.num_q_heads, cfg.num_queries.div_ceil(64), 256)
}

/// Dispatch Apple10 Metal 4 `matmul2d` paged FlashAttention-2 (`Bf16` or `Int8` KV;
/// falls back to `mma_fp32_hd128` for `Fp32`).
pub fn encode_relpos_paged_attention_tensor_hd128_fmt(
    encoder: &Encoder<'_>,
    cfg: RelPosPagedAttentionLaunch<'_>,
) -> Result<(), GpuError> {
    encode_relpos_paged_attention_tensor_hd128_fmt_with_scratch(encoder, cfg, None)
}

/// Dispatch Apple10 Metal 4 `matmul2d` paged FlashAttention-2 (`Bf16` or `Int8` KV),
/// promoting `GQA in 2..=4` directly onto TG-SRAM `attn_relpos_paged_tensor_gqa2_{hd128,int8_hd128}`.
pub fn encode_relpos_paged_attention_tensor_hd128_fmt_with_scratch(
    encoder: &Encoder<'_>,
    cfg: RelPosPagedAttentionLaunch<'_>,
    q_packed_scratch: Option<&Buffer>,
) -> Result<(), GpuError> {
    match cfg.layout.format {
        KvFormat::Bf16 => {
            super::relpos_prefill::encode_relpos_paged_attention_tensor_hd128_with_scratch(
                encoder,
                cfg,
                q_packed_scratch,
            )
        }
        KvFormat::Fp32 => encode_relpos_paged_attention_mma_hd128_fmt(encoder, cfg),
        KvFormat::HqK4V3 => Err(GpuError::Encode(
            "relpos paged tensor attention does not support KvFormat::HqK4V3".into(),
        )),
        KvFormat::Int8 => {
            if !encoder.supports_relpos_paged_attention_tensor_int8_hd128() {
                return encode_relpos_paged_attention_mma_hd128_fmt(encoder, cfg);
            }
            check_paged_flash_hd128_fmt_invariants(cfg)?;
            let v = validate_relpos_paged_fmt_attention(cfg, 0, 0)?;
            if let Some(q_packed) = q_packed_scratch {
                if cfg.num_queries >= 17
                    && encoder.supports_relpos_paged_attention_tensor_gqa_int8_hd128()
                {
                    if let Some((_, num_q_tiles, scratch_bytes)) =
                        super::relpos_prefill::relpos_gqa_tensor_scratch_plan(
                            cfg.num_queries,
                            cfg.num_q_heads,
                            cfg.num_kv_heads,
                        )
                    {
                        if q_packed.len() >= scratch_bytes {
                            encoder.bind(0, cfg.q);
                            encoder.bind(1, v.q_scale);
                            encoder.bind(2, q_packed);
                            encoder.set_bytes(3, v.paged_fmt_params.base_params().as_bytes());
                            encoder.dispatch_threadgroups(
                                super::relpos_prefill::RELPOS_PREP_Q_GQA_F16_KERNEL,
                                cfg.num_kv_heads,
                                num_q_tiles,
                                256,
                            )?;

                            encoder.bind(0, q_packed);
                            encoder.bind(1, cfg.pool);
                            encoder.bind(2, cfg.page_table);
                            encoder.bind(3, v.r_queries);
                            encoder.bind(4, v.rel_proj);
                            encoder.bind(5, v.r_scale);
                            encoder.bind(6, v.sinks);
                            encoder.bind(7, v.attn_gate);
                            encoder.bind(8, cfg.out);
                            encoder.set_bytes(9, v.paged_fmt_params.as_bytes());
                            return encoder.dispatch_threadgroups(
                                ATTN_RELPOS_PAGED_TENSOR_GQA_INT8_HD128_KERNEL,
                                cfg.num_kv_heads,
                                num_q_tiles,
                                128,
                            );
                        }
                    }
                }
            }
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
            encoder.set_bytes(10, v.paged_fmt_params.as_bytes());
            if let Some(num_q_tiles) = super::relpos_prefill::relpos_gqa2_num_q_tiles(
                cfg.num_queries,
                cfg.num_q_heads,
                cfg.num_kv_heads,
            ) {
                if encoder.supports_relpos_paged_attention_tensor_gqa2_int8_hd128() {
                    return encoder.dispatch_threadgroups(
                        ATTN_RELPOS_PAGED_TENSOR_GQA2_INT8_HD128_KERNEL,
                        cfg.num_kv_heads,
                        num_q_tiles,
                        128,
                    );
                }
            }
            encoder.dispatch_threadgroups(
                ATTN_RELPOS_PAGED_TENSOR_INT8_HD128_KERNEL,
                cfg.num_q_heads,
                cfg.num_queries.div_ceil(32),
                128,
            )
        }
    }
}

/// Dispatch TG-SRAM `attn_relpos_paged_tensor_gqa2_{hd128,int8_hd128}` (`GQA in 2..=4`) writing
/// saturated `FP16` directly into `out_half` (zero-padded through `padded_rows`).
pub fn encode_relpos_paged_attention_tensor_hd128_fmt_f16_out(
    encoder: &Encoder<'_>,
    cfg: RelPosPagedAttentionLaunch<'_>,
    out_half: &Buffer,
    padded_rows: usize,
) -> Result<(), GpuError> {
    match cfg.layout.format {
        KvFormat::Bf16 => {
            super::relpos_prefill::encode_relpos_paged_attention_tensor_hd128_f16_out(
                encoder,
                cfg,
                out_half,
                padded_rows,
            )
        }
        KvFormat::Int8 => {
            if padded_rows < cfg.num_queries {
                return Err(GpuError::Encode(
                    "padded_rows must be >= num_queries for f16_out Int8 paged attention".into(),
                ));
            }
            let Some(num_q_tiles) = super::relpos_prefill::relpos_gqa2_num_q_tiles(
                cfg.num_queries,
                cfg.num_q_heads,
                cfg.num_kv_heads,
            ) else {
                return Err(GpuError::Encode(
                    "f16_out Int8 paged tensor attention requires GQA in 2..=4".into(),
                ));
            };
            if !encoder.supports_relpos_paged_attention_tensor_gqa2_int8_hd128() {
                return Err(GpuError::Encode(
                    "device does not support attn_relpos_paged_tensor_gqa2_int8_hd128".into(),
                ));
            }
            check_paged_flash_hd128_fmt_invariants(cfg)?;
            let q_dim = cfg.num_q_heads * cfg.head_dim;
            check_buf_bytes(
                out_half,
                checked_f16_bytes(padded_rows, q_dim, "paged attention out_half")?,
                "paged attention out_half",
            )?;
            let mut v = validate_relpos_paged_fmt_attention(
                RelPosPagedAttentionLaunch { out: cfg.q, ..cfg },
                padded_rows as u32,
                0,
            )?;
            v.paged_fmt_params.flags = v.flags | super::relpos_prefill::ATTN_FLAG_OUT_F16;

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
            encoder.set_bytes(10, v.paged_fmt_params.as_bytes());
            encoder.dispatch_threadgroups(
                ATTN_RELPOS_PAGED_TENSOR_GQA2_INT8_HD128_KERNEL,
                cfg.num_kv_heads,
                num_q_tiles,
                128,
            )
        }
        KvFormat::Fp32 | KvFormat::HqK4V3 => Err(GpuError::Encode(
            "f16_out paged tensor attention does not support Fp32 or HqK4V3 KV".into(),
        )),
    }
}

/// Dispatch `M = 64, N = 32` (`4` SGs = `128` threads) `relpos_prep_q_gqa_f16` +
/// `attn_relpos_paged_tensor_gqa_int8_hd128` writing `FP32` directly into `cfg.out`.
pub fn encode_relpos_paged_attention_tensor_gqa64_int8_hd128(
    encoder: &Encoder<'_>,
    cfg: RelPosPagedAttentionLaunch<'_>,
    q_packed_scratch: &Buffer,
) -> Result<(), GpuError> {
    if cfg.layout.format != KvFormat::Int8 {
        return Err(GpuError::Encode(format!(
            "gqa64 Int8 paged tensor attention requires KvFormat::Int8, got {:?}",
            cfg.layout.format
        )));
    }
    let Some((_, num_q_tiles, scratch_bytes)) =
        super::relpos_prefill::relpos_gqa_tensor_scratch_plan(
            cfg.num_queries,
            cfg.num_q_heads,
            cfg.num_kv_heads,
        )
    else {
        return Err(GpuError::Encode(
            "gqa64 Int8 paged tensor attention requires GQA in 2..=4".into(),
        ));
    };
    if !encoder.supports_relpos_paged_attention_tensor_gqa_int8_hd128() {
        return Err(GpuError::Encode(
            "device does not support attn_relpos_paged_tensor_gqa_int8_hd128".into(),
        ));
    }
    check_paged_flash_hd128_fmt_invariants(cfg)?;
    check_buf_bytes(q_packed_scratch, scratch_bytes, "relpos q_packed_scratch")?;
    let v = validate_relpos_paged_fmt_attention(cfg, 0, 0)?;

    encoder.bind(0, cfg.q);
    encoder.bind(1, v.q_scale);
    encoder.bind(2, q_packed_scratch);
    encoder.set_bytes(3, v.paged_fmt_params.base_params().as_bytes());
    encoder.dispatch_threadgroups(
        super::relpos_prefill::RELPOS_PREP_Q_GQA_F16_KERNEL,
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
    encoder.bind(8, cfg.out);
    encoder.set_bytes(9, v.paged_fmt_params.as_bytes());
    encoder.dispatch_threadgroups(
        ATTN_RELPOS_PAGED_TENSOR_GQA_INT8_HD128_KERNEL,
        cfg.num_kv_heads,
        num_q_tiles,
        128,
    )
}

/// Dispatch `M = 64, N = 64` (`8` SGs = `256` threads) `relpos_prep_q_gqa_f16` +
/// `attn_relpos_paged_tensor_gqa_{hd128,int8_hd128}` writing saturated `FP16` directly into `out_half`.
pub fn encode_relpos_paged_attention_tensor_gqa64_hd128_fmt_f16_out(
    encoder: &Encoder<'_>,
    cfg: RelPosPagedAttentionLaunch<'_>,
    q_packed_scratch: &Buffer,
    out_half: &Buffer,
    padded_rows: usize,
) -> Result<(), GpuError> {
    match cfg.layout.format {
        KvFormat::Bf16 => {
            super::relpos_prefill::encode_relpos_paged_attention_tensor_gqa64_hd128_f16_out(
                encoder,
                cfg,
                q_packed_scratch,
                out_half,
                padded_rows,
            )
        }
        KvFormat::Int8 => {
            if padded_rows < cfg.num_queries {
                return Err(GpuError::Encode(
                    "padded_rows must be >= num_queries for gqa64 Int8 f16_out paged attention"
                        .into(),
                ));
            }
            let Some((_, num_q_tiles, scratch_bytes)) =
                super::relpos_prefill::relpos_gqa_tensor_scratch_plan(
                    cfg.num_queries,
                    cfg.num_q_heads,
                    cfg.num_kv_heads,
                )
            else {
                return Err(GpuError::Encode(
                    "gqa64 Int8 f16_out paged tensor attention requires GQA in 2..=4".into(),
                ));
            };
            if !encoder.supports_relpos_paged_attention_tensor_gqa_int8_hd128() {
                return Err(GpuError::Encode(
                    "device does not support attn_relpos_paged_tensor_gqa_int8_hd128".into(),
                ));
            }
            check_paged_flash_hd128_fmt_invariants(cfg)?;
            check_buf_bytes(q_packed_scratch, scratch_bytes, "relpos q_packed_scratch")?;
            let q_dim = cfg.num_q_heads * cfg.head_dim;
            check_buf_bytes(
                out_half,
                checked_f16_bytes(padded_rows, q_dim, "paged attention out_half")?,
                "paged attention out_half",
            )?;
            let mut v = validate_relpos_paged_fmt_attention(
                RelPosPagedAttentionLaunch { out: cfg.q, ..cfg },
                padded_rows as u32,
                0,
            )?;
            v.paged_fmt_params.flags = v.flags | super::relpos_prefill::ATTN_FLAG_OUT_F16;

            encoder.bind(0, cfg.q);
            encoder.bind(1, v.q_scale);
            encoder.bind(2, q_packed_scratch);
            encoder.set_bytes(3, v.paged_fmt_params.base_params().as_bytes());
            encoder.dispatch_threadgroups(
                super::relpos_prefill::RELPOS_PREP_Q_GQA_F16_KERNEL,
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
            encoder.set_bytes(9, v.paged_fmt_params.as_bytes());
            encoder.dispatch_threadgroups(
                ATTN_RELPOS_PAGED_TENSOR_GQA_INT8_HD128_KERNEL,
                cfg.num_kv_heads,
                num_q_tiles,
                128,
            )
        }
        KvFormat::Fp32 | KvFormat::HqK4V3 => Err(GpuError::Encode(
            "gqa64 f16_out paged tensor attention does not support Fp32 or HqK4V3 KV".into(),
        )),
    }
}

/// Dispatch multi-lane (`1..=8`) GQA-shared `BQ = 8` `simdgroup_half8x8` paged FlashAttention-2
/// (`Bf16` or `Int8` KV; falls back to per-lane `mma_fp32_hd128` on `Fp32` KV).
pub fn encode_relpos_paged_attention_mma_gqa_bq8_batched_fmt(
    encoder: &Encoder<'_>,
    base_cfg: RelPosPagedAttentionLaunch<'_>,
    lanes: &[RelPosPagedLaneSlice<'_>],
) -> Result<(), GpuError> {
    match base_cfg.layout.format {
        KvFormat::Bf16 => {
            encode_relpos_paged_attention_mma_gqa_bq8_batched(encoder, base_cfg, lanes)
        }
        KvFormat::Fp32 => {
            let q_dim = base_cfg.num_q_heads * base_cfg.head_dim;
            let r_dim = base_cfg
                .rel_pos
                .map_or(0, |rp| base_cfg.num_q_heads * rp.rel_dim);
            for l in lanes {
                let mut lcfg = base_cfg;
                lcfg.num_queries = l.rows;
                lcfg.start_pos = l.start_pos;
                lcfg.window_size = l.window_size;
                lcfg.page_table = l.page_table;
                lcfg.max_pages = l.max_pages;
                let q_sub = base_cfg.q.f32_rows(l.row_offset, l.rows, q_dim)?;
                let out_sub = base_cfg.out.f32_rows(l.row_offset, l.rows, q_dim)?;
                let gate_sub = match base_cfg.attn_gate {
                    Some(g) => Some(g.f32_rows(l.row_offset, l.rows, q_dim)?),
                    None => None,
                };
                let sinks_sub = match base_cfg.sinks {
                    Some(s) => Some(s.f32_rows(l.row_offset, l.rows, base_cfg.num_q_heads)?),
                    None => None,
                };
                let r_sub = match base_cfg.rel_pos {
                    Some(rp) => Some((rp, rp.r_queries.f32_rows(l.row_offset, l.rows, r_dim)?)),
                    None => None,
                };
                lcfg.q = &q_sub;
                lcfg.out = &out_sub;
                lcfg.attn_gate = gate_sub.as_ref();
                lcfg.sinks = sinks_sub.as_ref();
                if let Some((mut rp, ref rq)) = r_sub {
                    rp.r_queries = rq;
                    lcfg.rel_pos = Some(rp);
                }
                encode_relpos_paged_attention_mma_hd128_fmt(encoder, lcfg)?;
            }
            Ok(())
        }
        KvFormat::Int8 => {
            if lanes.is_empty() || lanes.len() > MAX_BATCHED_STATE_LANES {
                return Err(GpuError::Encode(format!(
                    "encode_relpos_paged_attention_mma_gqa_bq8_batched_fmt requires 1..={MAX_BATCHED_STATE_LANES} lanes, got {}",
                    lanes.len()
                )));
            }
            check_paged_flash_hd128_fmt_invariants(base_cfg)?;
            let n_rep = base_cfg
                .num_q_heads
                .checked_div(base_cfg.num_kv_heads)
                .unwrap_or(0);
            if !(1..=4).contains(&n_rep) {
                return Err(GpuError::Encode(format!(
                    "attn_relpos_paged_mma_gqa_bq8_b8_int8_hd128 requires 1 <= GQA <= 4, got {n_rep}"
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
            let v = validate_relpos_paged_fmt_attention(val_cfg, 0, 0)?;

            let bparams = v
                .paged_fmt_params
                .into_prefill_batched(lanes.len() as u32, max_q_blocks8 as u32);

            let lane_meta = BatchedLaneMeta::from_paged_attn_lanes(lanes);
            let lane_max_pages = BatchedLaneMaxPages::from_paged_lanes(lanes);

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
                ATTN_RELPOS_PAGED_MMA_GQA_BQ8_B8_INT8_HD128_KERNEL,
                base_cfg.num_kv_heads,
                lanes.len() * max_q_blocks8,
                128,
            )
        }
        KvFormat::HqK4V3 => Err(GpuError::Encode(
            "relpos paged MMA batched attention does not support KvFormat::HqK4V3".into(),
        )),
    }
}

metal_params! {
    /// Mirrors `struct MoeBlockCoresetParams` in `crates/metal/kernels/nn_moe_grouped.metal`.
    pub(crate) struct MoeBlockCoresetParams {
        pub num_blocks: u32,
        pub block_len: u32,
        pub num_experts: u32,
        pub top_k: u32,
        pub top_p: f32,
        pub eps: f32,
        pub flags: u32,
        pub pad0: u32,
        pub inline_valid_masks: [u32; MAX_MOE_CORESET_INLINE_BLOCKS],
    }
}
const _: () = assert!(std::mem::size_of::<MoeBlockCoresetParams>() == 64);

/// Launch descriptor and buffers for [`encode_moe_block_coreset_mask`].
#[derive(Clone, Copy)]
pub struct MoeBlockCoresetLaunch<'a> {
    /// Input router logits `[num_blocks * block_len, num_experts]` `f32` (may alias `out_logits`).
    pub in_logits: &'a Buffer,
    /// Output masked router logits `[num_blocks * block_len, num_experts]` `f32` (may alias `in_logits`).
    pub out_logits: &'a Buffer,
    /// Per-block slot validity bitmasks (`num_blocks = valid_masks.len() >= 1`).
    pub valid_masks: &'a [u32],
    /// Optional device buffer `[num_blocks]` `u32` (required when `valid_masks.len() > 8`).
    pub extra_valid_masks_buf: Option<&'a Buffer>,
    /// Uniform padded block width per block (`1..=MAX_MOE_CORESET_BLOCK_TOKENS`).
    pub block_len: usize,
    /// Total expert count (`1..=MAX_MOE_EXPERTS`).
    pub num_experts: usize,
    /// Experts selected per token (`1..=min(num_experts, MAX_MOE_CORESET_TOPK)`).
    pub top_k: usize,
    /// Cumulative routing-mass threshold in `[0.0, 1.0]` (`>= 1.0` keeps all experts).
    pub top_p: f32,
    /// Denominator floor `eps > 0.0` (typically `DEFAULT_MOE_CORESET_EPS = 1e-9`).
    pub eps: f32,
}

/// Encode block-level cumulative top-k routing-mass `top_p` coreset logit masking
/// (`moe_block_coreset_mask_f32`), preserving at least rank-0 per block and feeding
/// downstream `nn_moe_grouped` routers unchanged.
pub fn encode_moe_block_coreset_mask(
    encoder: &Encoder<'_>,
    launch: &MoeBlockCoresetLaunch<'_>,
) -> Result<(), GpuError> {
    let num_blocks = launch.valid_masks.len();
    if num_blocks == 0 || u32::try_from(num_blocks).is_err() {
        return Err(GpuError::Encode(format!(
            "moe_block_coreset_mask invalid num_blocks={num_blocks}"
        )));
    }
    if launch.block_len == 0 || launch.block_len > MAX_MOE_CORESET_BLOCK_TOKENS {
        return Err(GpuError::Encode(format!(
            "moe_block_coreset_mask block_len {} must be in 1..={MAX_MOE_CORESET_BLOCK_TOKENS}",
            launch.block_len
        )));
    }
    if launch.num_experts == 0 || launch.num_experts > MAX_MOE_EXPERTS {
        return Err(GpuError::Encode(format!(
            "moe_block_coreset_mask num_experts {} must be in 1..={MAX_MOE_EXPERTS}",
            launch.num_experts
        )));
    }
    let max_k = launch.num_experts.min(MAX_MOE_CORESET_TOPK);
    if launch.top_k == 0 || launch.top_k > max_k {
        return Err(GpuError::Encode(format!(
            "moe_block_coreset_mask top_k {} must be in 1..={max_k}",
            launch.top_k
        )));
    }
    if !launch.top_p.is_finite() || !(0.0..=1.0).contains(&launch.top_p) {
        return Err(GpuError::Encode(format!(
            "moe_block_coreset_mask top_p must be finite in [0.0, 1.0], got {}",
            launch.top_p
        )));
    }
    if !launch.eps.is_finite() || launch.eps <= 0.0 {
        return Err(GpuError::Encode(format!(
            "moe_block_coreset_mask eps must be finite and > 0, got {}",
            launch.eps
        )));
    }

    let total_rows = num_blocks
        .checked_mul(launch.block_len)
        .ok_or_else(|| GpuError::Encode("moe_block_coreset_mask total_rows overflow".to_owned()))?;
    let logits_bytes = checked_f32_bytes(total_rows, launch.num_experts, "moe_block_coreset_mask")?;
    for (label, buf) in [
        ("moe_block_coreset_mask.in_logits", launch.in_logits),
        ("moe_block_coreset_mask.out_logits", launch.out_logits),
    ] {
        if !buf.span_offset().is_multiple_of(std::mem::size_of::<f32>()) {
            return Err(GpuError::Encode(format!(
                "{label} offset ({}) must be 4-byte aligned",
                buf.span_offset()
            )));
        }
        if buf.len() < logits_bytes {
            return Err(GpuError::RangeOutOfBounds {
                offset: 0,
                len: logits_bytes,
                available: buf.len(),
            });
        }
    }

    let mut inline_valid_masks = [0u32; MAX_MOE_CORESET_INLINE_BLOCKS];
    let (mask_buf, flags) = if let Some(extra) = launch.extra_valid_masks_buf {
        let mask_bytes = num_blocks
            .checked_mul(std::mem::size_of::<u32>())
            .ok_or_else(|| GpuError::Encode("valid_masks byte length overflow".to_owned()))?;
        if !extra
            .span_offset()
            .is_multiple_of(std::mem::size_of::<u32>())
        {
            return Err(GpuError::Encode(format!(
                "moe_block_coreset_mask.extra_valid_masks_buf offset ({}) must be 4-byte aligned",
                extra.span_offset()
            )));
        }
        if extra.len() < mask_bytes {
            return Err(GpuError::RangeOutOfBounds {
                offset: 0,
                len: mask_bytes,
                available: extra.len(),
            });
        }
        (extra, MOE_CORESET_FLAG_USE_MASK_BUF)
    } else {
        if num_blocks > MAX_MOE_CORESET_INLINE_BLOCKS {
            return Err(GpuError::Encode(format!(
                "moe_block_coreset_mask requires extra_valid_masks_buf when num_blocks={num_blocks} > {MAX_MOE_CORESET_INLINE_BLOCKS}"
            )));
        }
        inline_valid_masks[..num_blocks].copy_from_slice(launch.valid_masks);
        (launch.in_logits, 0u32)
    };

    let params = MoeBlockCoresetParams {
        num_blocks: num_blocks as u32,
        block_len: launch.block_len as u32,
        num_experts: launch.num_experts as u32,
        top_k: launch.top_k as u32,
        top_p: launch.top_p,
        eps: launch.eps,
        flags,
        pad0: 0,
        inline_valid_masks,
    };

    // Always dispatch 256 threads (8 simdgroups): Apple8 caps register-heavy
    // threadgroups below 512 (`maxTotalThreadsPerThreadgroup = 384`), and
    // `moe_block_coreset_mask_impl<512>` processes 2 elements per thread.
    let threads = MAX_MOE_EXPERTS_BASE;

    encoder.bind(0, launch.in_logits);
    encoder.bind(1, launch.out_logits);
    encoder.bind(2, mask_buf);
    encoder.set_bytes(3, params.as_bytes());
    encoder.dispatch_threadgroups(MOE_BLOCK_CORESET_MASK_F32_KERNEL, num_blocks, 1, threads)
}

// ===========================================================================
// GGML IQ1/IQ2 Sparse-MoE & PreClampedSwiGLU Encoders (`nn_ggml_moe.metal`)
// ===========================================================================

/// Standalone elementwise pre-clamped SwiGLU kernel (`silu(min(gate, limit)) * clamp(up, -limit, limit)`).
pub const PRE_CLAMPED_SWIGLU_F32_KERNEL: &str = "pre_clamped_swiglu_f32";
/// Prefix-scan kernel emitting 64-row grouped HMMA tile descriptors (`<= 256` experts).
pub const GGML_MOE_SCAN_M64_KERNEL: &str = "ggml_moe_scan_m64";
/// Prefix-scan kernel emitting 64-row grouped HMMA tile descriptors (`256 < E <= 512` experts).
pub const GGML_MOE_SCAN_M64_E512_KERNEL: &str = "ggml_moe_scan_m64_e512";
/// Helper kernel reconstructing `assign_to_grouped` after planners that omit it
/// (`moe_route_remap_plan_e512_f32`).
pub const GGML_MOE_POPULATE_ASSIGN_U32_KERNEL: &str = "ggml_moe_populate_assign_u32";

const GGML_IQ_SUPERBLOCK_ELEMS: usize = 256;
const GGML_Q1_0_BLOCK_ELEMS: usize = 128;
const GGML_Q2_0_BLOCK_ELEMS: usize = 64;
const GGML_BLOCK32_ELEMS: usize = 32;

/// Compute indirect GEMV threadgroup-X tiles per active expert (`out_features.div_ceil(8)`).
pub const fn ggml_moe_gemv_tiles_per_expert(out_features: usize) -> usize {
    out_features.div_ceil(8)
}

impl super::loop_ops::MoeActivationKind {
    /// Returns `true` when this activation consumes a single `up` tensor (`ClampedSquaredRelu` or `Silu`)
    /// rather than a dual `(gate, up)` pair.
    pub const fn is_single_matrix(self) -> bool {
        matches!(self, Self::ClampedSquaredRelu { .. } | Self::Silu)
    }
}

/// Supported GGML quantized weight formats for sparse MoE experts.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GgmlMoeFormat {
    Iq1S,
    Iq1M,
    Iq2Xxs,
    Iq2Xs,
    Iq2S,
    Iq3Xxs,
    Iq3S,
    Iq4Xs,
    Iq4Nl,
    Q2_0,
    Q1_0,
    Mxfp4,
}

impl GgmlMoeFormat {
    /// Every supported GGML MoE format in canonical order.
    pub const ALL: [GgmlMoeFormat; 12] = [
        Self::Iq1S,
        Self::Iq1M,
        Self::Iq2Xxs,
        Self::Iq2Xs,
        Self::Iq2S,
        Self::Iq3Xxs,
        Self::Iq3S,
        Self::Iq4Xs,
        Self::Iq4Nl,
        Self::Q2_0,
        Self::Q1_0,
        Self::Mxfp4,
    ];

    /// Elements per GGML quantization block
    /// (`256` super-block, `128` for `Q1_0`, `64` for `Q2_0`, `32` for `IQ4_NL`/`MXFP4`).
    pub const fn block_elems(self) -> usize {
        match self {
            Self::Iq1S
            | Self::Iq1M
            | Self::Iq2Xxs
            | Self::Iq2Xs
            | Self::Iq2S
            | Self::Iq3Xxs
            | Self::Iq3S
            | Self::Iq4Xs => GGML_IQ_SUPERBLOCK_ELEMS,
            Self::Q1_0 => GGML_Q1_0_BLOCK_ELEMS,
            Self::Q2_0 => GGML_Q2_0_BLOCK_ELEMS,
            Self::Iq4Nl | Self::Mxfp4 => GGML_BLOCK32_ELEMS,
        }
    }

    /// Bytes per GGML quantization block.
    pub const fn block_bytes(self) -> usize {
        match self {
            Self::Iq1S => 50,
            Self::Iq1M => 56,
            Self::Iq2Xxs => 66,
            Self::Iq2Xs => 74,
            Self::Iq2S => 82,
            Self::Iq3Xxs => 98,
            Self::Iq3S => 110,
            Self::Iq4Xs => 136,
            Self::Iq4Nl => 18,
            Self::Q2_0 => 18,
            Self::Q1_0 => 18,
            Self::Mxfp4 => 17,
        }
    }

    /// Minimum required byte alignment for base offsets, row strides, and expert strides.
    pub const fn min_alignment(self) -> usize {
        match self {
            Self::Iq1S
            | Self::Iq1M
            | Self::Iq2Xxs
            | Self::Iq2Xs
            | Self::Iq2S
            | Self::Iq3Xxs
            | Self::Iq3S
            | Self::Iq4Xs
            | Self::Iq4Nl
            | Self::Q2_0
            | Self::Q1_0 => 2,
            Self::Mxfp4 => 1,
        }
    }

    /// Dense row stride in bytes for `cols` input features (must be a non-zero multiple of [`Self::block_elems`]).
    pub fn row_stride_bytes(self, cols: usize) -> Result<usize, GpuError> {
        let blk_elems = self.block_elems();
        if cols == 0 || !cols.is_multiple_of(blk_elems) {
            return Err(GpuError::Encode(format!(
                "GGML {self:?} cols ({cols}) must be a non-zero multiple of {blk_elems}"
            )));
        }
        (cols / blk_elems)
            .checked_mul(self.block_bytes())
            .ok_or_else(|| GpuError::Encode("GGML row_stride_bytes overflow".into()))
    }

    /// Canonical indirect GEMV `gate_up` kernel name (`M <= 16`).
    pub const fn gemv_gate_up_kernel(self) -> &'static str {
        match self {
            Self::Iq1S => "ggml_moe_gemv_gate_up_iq1s_f32_r16",
            Self::Iq1M => "ggml_moe_gemv_gate_up_iq1m_f32_r16",
            Self::Iq2Xxs => "ggml_moe_gemv_gate_up_iq2xxs_f32_r16",
            Self::Iq2Xs => "ggml_moe_gemv_gate_up_iq2xs_f32_r16",
            Self::Iq2S => "ggml_moe_gemv_gate_up_iq2s_f32_r16",
            Self::Iq3Xxs => "ggml_moe_gemv_gate_up_iq3xxs_f32_r16",
            Self::Iq3S => "ggml_moe_gemv_gate_up_iq3s_f32_r16",
            Self::Iq4Xs => "ggml_moe_gemv_gate_up_iq4xs_f32_r16",
            Self::Iq4Nl => "ggml_moe_gemv_gate_up_iq4nl_f32_r16",
            Self::Q2_0 => "ggml_moe_gemv_gate_up_q2_0_f32_r16",
            Self::Q1_0 => "ggml_moe_gemv_gate_up_q1_0_f32_r16",
            Self::Mxfp4 => "ggml_moe_gemv_gate_up_mxfp4_f32_r16",
        }
    }

    /// Canonical 2-matrix indirect GEMV `up` kernel name (`M <= 16`).
    pub const fn gemv_up_kernel(self) -> &'static str {
        match self {
            Self::Iq1S => "ggml_moe_gemv_up_iq1s_f32_r16",
            Self::Iq1M => "ggml_moe_gemv_up_iq1m_f32_r16",
            Self::Iq2Xxs => "ggml_moe_gemv_up_iq2xxs_f32_r16",
            Self::Iq2Xs => "ggml_moe_gemv_up_iq2xs_f32_r16",
            Self::Iq2S => "ggml_moe_gemv_up_iq2s_f32_r16",
            Self::Iq3Xxs => "ggml_moe_gemv_up_iq3xxs_f32_r16",
            Self::Iq3S => "ggml_moe_gemv_up_iq3s_f32_r16",
            Self::Iq4Xs => "ggml_moe_gemv_up_iq4xs_f32_r16",
            Self::Iq4Nl => "ggml_moe_gemv_up_iq4nl_f32_r16",
            Self::Q2_0 => "ggml_moe_gemv_up_q2_0_f32_r16",
            Self::Q1_0 => "ggml_moe_gemv_up_q1_0_f32_r16",
            Self::Mxfp4 => "ggml_moe_gemv_up_mxfp4_f32_r16",
        }
    }

    /// Canonical indirect GEMV `down` kernel name (`M <= 16`).
    pub const fn gemv_down_kernel(self) -> &'static str {
        match self {
            Self::Iq1S => "ggml_moe_gemv_down_iq1s_f32_r16",
            Self::Iq1M => "ggml_moe_gemv_down_iq1m_f32_r16",
            Self::Iq2Xxs => "ggml_moe_gemv_down_iq2xxs_f32_r16",
            Self::Iq2Xs => "ggml_moe_gemv_down_iq2xs_f32_r16",
            Self::Iq2S => "ggml_moe_gemv_down_iq2s_f32_r16",
            Self::Iq3Xxs => "ggml_moe_gemv_down_iq3xxs_f32_r16",
            Self::Iq3S => "ggml_moe_gemv_down_iq3s_f32_r16",
            Self::Iq4Xs => "ggml_moe_gemv_down_iq4xs_f32_r16",
            Self::Iq4Nl => "ggml_moe_gemv_down_iq4nl_f32_r16",
            Self::Q2_0 => "ggml_moe_gemv_down_q2_0_f32_r16",
            Self::Q1_0 => "ggml_moe_gemv_down_q1_0_f32_r16",
            Self::Mxfp4 => "ggml_moe_gemv_down_mxfp4_f32_r16",
        }
    }

    /// Canonical grouped HMMA `gate_up` kernel name (`T > 16`, `bk32_constlut_m64`).
    pub const fn grouped_gate_up_kernel(self) -> &'static str {
        match self {
            Self::Iq1S => "ggml_moe_grouped_gate_up_iq1s_f16_bk32_constlut_m64",
            Self::Iq1M => "ggml_moe_grouped_gate_up_iq1m_f16_bk32_constlut_m64",
            Self::Iq2Xxs => "ggml_moe_grouped_gate_up_iq2xxs_f16_bk32_constlut_m64",
            Self::Iq2Xs => "ggml_moe_grouped_gate_up_iq2xs_f16_bk32_constlut_m64",
            Self::Iq2S => "ggml_moe_grouped_gate_up_iq2s_f16_bk32_constlut_m64",
            Self::Iq3Xxs => "ggml_moe_grouped_gate_up_iq3xxs_f16_bk32_constlut_m64",
            Self::Iq3S => "ggml_moe_grouped_gate_up_iq3s_f16_bk32_constlut_m64",
            Self::Iq4Xs => "ggml_moe_grouped_gate_up_iq4xs_f16_bk32_constlut_m64",
            Self::Iq4Nl => "ggml_moe_grouped_gate_up_iq4nl_f16_bk32_constlut_m64",
            Self::Q2_0 => "ggml_moe_grouped_gate_up_q2_0_f16_bk32_constlut_m64",
            Self::Q1_0 => "ggml_moe_grouped_gate_up_q1_0_f16_bk32_constlut_m64",
            Self::Mxfp4 => "ggml_moe_grouped_gate_up_mxfp4_f16_bk32_constlut_m64",
        }
    }

    /// Canonical 2-matrix grouped HMMA `up` kernel name (`T > 16`, `bk32_constlut_m64`).
    pub const fn grouped_up_kernel(self) -> &'static str {
        match self {
            Self::Iq1S => "ggml_moe_grouped_up_iq1s_f16_bk32_constlut_m64",
            Self::Iq1M => "ggml_moe_grouped_up_iq1m_f16_bk32_constlut_m64",
            Self::Iq2Xxs => "ggml_moe_grouped_up_iq2xxs_f16_bk32_constlut_m64",
            Self::Iq2Xs => "ggml_moe_grouped_up_iq2xs_f16_bk32_constlut_m64",
            Self::Iq2S => "ggml_moe_grouped_up_iq2s_f16_bk32_constlut_m64",
            Self::Iq3Xxs => "ggml_moe_grouped_up_iq3xxs_f16_bk32_constlut_m64",
            Self::Iq3S => "ggml_moe_grouped_up_iq3s_f16_bk32_constlut_m64",
            Self::Iq4Xs => "ggml_moe_grouped_up_iq4xs_f16_bk32_constlut_m64",
            Self::Iq4Nl => "ggml_moe_grouped_up_iq4nl_f16_bk32_constlut_m64",
            Self::Q2_0 => "ggml_moe_grouped_up_q2_0_f16_bk32_constlut_m64",
            Self::Q1_0 => "ggml_moe_grouped_up_q1_0_f16_bk32_constlut_m64",
            Self::Mxfp4 => "ggml_moe_grouped_up_mxfp4_f16_bk32_constlut_m64",
        }
    }

    /// Canonical grouped HMMA `down` kernel name (`T > 16`, `bk32_constlut_m64`).
    pub const fn grouped_down_kernel(self) -> &'static str {
        match self {
            Self::Iq1S => "ggml_moe_grouped_down_iq1s_f16_bk32_constlut_m64",
            Self::Iq1M => "ggml_moe_grouped_down_iq1m_f16_bk32_constlut_m64",
            Self::Iq2Xxs => "ggml_moe_grouped_down_iq2xxs_f16_bk32_constlut_m64",
            Self::Iq2Xs => "ggml_moe_grouped_down_iq2xs_f16_bk32_constlut_m64",
            Self::Iq2S => "ggml_moe_grouped_down_iq2s_f16_bk32_constlut_m64",
            Self::Iq3Xxs => "ggml_moe_grouped_down_iq3xxs_f16_bk32_constlut_m64",
            Self::Iq3S => "ggml_moe_grouped_down_iq3s_f16_bk32_constlut_m64",
            Self::Iq4Xs => "ggml_moe_grouped_down_iq4xs_f16_bk32_constlut_m64",
            Self::Iq4Nl => "ggml_moe_grouped_down_iq4nl_f16_bk32_constlut_m64",
            Self::Q2_0 => "ggml_moe_grouped_down_q2_0_f16_bk32_constlut_m64",
            Self::Q1_0 => "ggml_moe_grouped_down_q1_0_f16_bk32_constlut_m64",
            Self::Mxfp4 => "ggml_moe_grouped_down_mxfp4_f16_bk32_constlut_m64",
        }
    }

    /// Apple10+ Metal 4 `matmul2d` grouped `gate_up` kernel name (`nn_ggml_moe_tensor.metal`).
    pub const fn grouped_gate_up_tensor_kernel(self) -> &'static str {
        match self {
            Self::Iq1S => "ggml_moe_grouped_gate_up_iq1s_f16_tensor_m64",
            Self::Iq1M => "ggml_moe_grouped_gate_up_iq1m_f16_tensor_m64",
            Self::Iq2Xxs => "ggml_moe_grouped_gate_up_iq2xxs_f16_tensor_m64",
            Self::Iq2Xs => "ggml_moe_grouped_gate_up_iq2xs_f16_tensor_m64",
            Self::Iq2S => "ggml_moe_grouped_gate_up_iq2s_f16_tensor_m64",
            Self::Iq3Xxs => "ggml_moe_grouped_gate_up_iq3xxs_f16_tensor_m64",
            Self::Iq3S => "ggml_moe_grouped_gate_up_iq3s_f16_tensor_m64",
            Self::Iq4Xs => "ggml_moe_grouped_gate_up_iq4xs_f16_tensor_m64",
            Self::Iq4Nl => "ggml_moe_grouped_gate_up_iq4nl_f16_tensor_m64",
            Self::Q2_0 => "ggml_moe_grouped_gate_up_q2_0_f16_tensor_m64",
            Self::Q1_0 => "ggml_moe_grouped_gate_up_q1_0_f16_tensor_m64",
            Self::Mxfp4 => "ggml_moe_grouped_gate_up_mxfp4_f16_tensor_m64",
        }
    }

    /// Apple10+ Metal 4 `matmul2d` 2-matrix grouped `up` kernel name (`nn_ggml_moe_tensor.metal`).
    pub const fn grouped_up_tensor_kernel(self) -> &'static str {
        match self {
            Self::Iq1S => "ggml_moe_grouped_up_iq1s_f16_tensor_m64",
            Self::Iq1M => "ggml_moe_grouped_up_iq1m_f16_tensor_m64",
            Self::Iq2Xxs => "ggml_moe_grouped_up_iq2xxs_f16_tensor_m64",
            Self::Iq2Xs => "ggml_moe_grouped_up_iq2xs_f16_tensor_m64",
            Self::Iq2S => "ggml_moe_grouped_up_iq2s_f16_tensor_m64",
            Self::Iq3Xxs => "ggml_moe_grouped_up_iq3xxs_f16_tensor_m64",
            Self::Iq3S => "ggml_moe_grouped_up_iq3s_f16_tensor_m64",
            Self::Iq4Xs => "ggml_moe_grouped_up_iq4xs_f16_tensor_m64",
            Self::Iq4Nl => "ggml_moe_grouped_up_iq4nl_f16_tensor_m64",
            Self::Q2_0 => "ggml_moe_grouped_up_q2_0_f16_tensor_m64",
            Self::Q1_0 => "ggml_moe_grouped_up_q1_0_f16_tensor_m64",
            Self::Mxfp4 => "ggml_moe_grouped_up_mxfp4_f16_tensor_m64",
        }
    }

    /// Apple10+ Metal 4 `matmul2d` grouped `down` kernel name (`nn_ggml_moe_tensor.metal`).
    pub const fn grouped_down_tensor_kernel(self) -> &'static str {
        match self {
            Self::Iq1S => "ggml_moe_grouped_down_iq1s_f16_tensor_m64",
            Self::Iq1M => "ggml_moe_grouped_down_iq1m_f16_tensor_m64",
            Self::Iq2Xxs => "ggml_moe_grouped_down_iq2xxs_f16_tensor_m64",
            Self::Iq2Xs => "ggml_moe_grouped_down_iq2xs_f16_tensor_m64",
            Self::Iq2S => "ggml_moe_grouped_down_iq2s_f16_tensor_m64",
            Self::Iq3Xxs => "ggml_moe_grouped_down_iq3xxs_f16_tensor_m64",
            Self::Iq3S => "ggml_moe_grouped_down_iq3s_f16_tensor_m64",
            Self::Iq4Xs => "ggml_moe_grouped_down_iq4xs_f16_tensor_m64",
            Self::Iq4Nl => "ggml_moe_grouped_down_iq4nl_f16_tensor_m64",
            Self::Q2_0 => "ggml_moe_grouped_down_q2_0_f16_tensor_m64",
            Self::Q1_0 => "ggml_moe_grouped_down_q1_0_f16_tensor_m64",
            Self::Mxfp4 => "ggml_moe_grouped_down_mxfp4_f16_tensor_m64",
        }
    }
}

/// Byte-addressed 3D `[num_experts, rows_per_expert, cols]` weight slice with 64-bit offsets.
#[derive(Clone, Copy)]
pub struct GgmlMoeWeightSlice<'a> {
    pub buffer: &'a Buffer,
    pub format: GgmlMoeFormat,
    pub base_byte_offset: u64,
    pub expert_stride_bytes: u64,
    pub row_stride_bytes: usize,
}

impl<'a> GgmlMoeWeightSlice<'a> {
    /// Construct a densely packed weight slice starting at `base_byte_offset = 0`.
    pub fn new(
        buffer: &'a Buffer,
        format: GgmlMoeFormat,
        rows_per_expert: usize,
        cols: usize,
    ) -> Result<Self, GpuError> {
        if rows_per_expert == 0 {
            return Err(GpuError::Encode(
                "GGML MoE rows_per_expert must be non-zero".into(),
            ));
        }
        let row_stride_bytes = format.row_stride_bytes(cols)?;
        let expert_stride_bytes = (rows_per_expert as u64)
            .checked_mul(row_stride_bytes as u64)
            .ok_or_else(|| GpuError::Encode("GGML expert_stride_bytes overflow".into()))?;
        Ok(Self {
            buffer,
            format,
            base_byte_offset: 0,
            expert_stride_bytes,
            row_stride_bytes,
        })
    }

    /// Set a byte offset (must be 2-byte aligned).
    pub const fn with_offset(mut self, base_byte_offset: u64) -> Self {
        self.base_byte_offset = base_byte_offset;
        self
    }

    /// Override byte offset and explicit row/expert strides (all must be 2-byte aligned).
    pub const fn with_strides(
        mut self,
        base_byte_offset: u64,
        expert_stride_bytes: u64,
        row_stride_bytes: usize,
    ) -> Self {
        self.base_byte_offset = base_byte_offset;
        self.expert_stride_bytes = expert_stride_bytes;
        self.row_stride_bytes = row_stride_bytes;
        self
    }

    fn validate(
        &self,
        num_experts: usize,
        rows_per_expert: usize,
        cols: usize,
        label: &str,
    ) -> Result<(), GpuError> {
        let min_row_stride = self.format.row_stride_bytes(cols)?;
        let min_align = self.format.min_alignment();
        let min_align_u64 = min_align as u64;
        if min_align > 1
            && (!self.base_byte_offset.is_multiple_of(min_align_u64)
                || !self.expert_stride_bytes.is_multiple_of(min_align_u64)
                || !self.row_stride_bytes.is_multiple_of(min_align))
        {
            return Err(GpuError::Encode(format!(
                "{label}: GGML {:?} offsets and strides must be {min_align}-byte aligned",
                self.format
            )));
        }
        if self.row_stride_bytes < min_row_stride {
            return Err(GpuError::Encode(format!(
                "{label}: row_stride_bytes ({}) < dense row bytes ({min_row_stride})",
                self.row_stride_bytes
            )));
        }
        if rows_per_expert == 0 || num_experts == 0 {
            return Err(GpuError::Encode(format!(
                "{label}: num_experts and rows_per_expert must be non-zero"
            )));
        }
        let min_expert_bytes = (rows_per_expert as u64)
            .checked_mul(self.row_stride_bytes as u64)
            .ok_or_else(|| GpuError::Encode(format!("{label}: expert matrix size overflow")))?;
        if self.expert_stride_bytes < min_expert_bytes {
            return Err(GpuError::Encode(format!(
                "{label}: expert_stride_bytes ({}) < rows * row_stride ({min_expert_bytes})",
                self.expert_stride_bytes
            )));
        }
        let required_end = self
            .base_byte_offset
            .checked_add(
                ((num_experts - 1) as u64)
                    .checked_mul(self.expert_stride_bytes)
                    .and_then(|s| s.checked_add(min_expert_bytes))
                    .ok_or_else(|| GpuError::Encode(format!("{label}: byte span overflow")))?,
            )
            .ok_or_else(|| GpuError::Encode(format!("{label}: end byte offset overflow")))?;
        let avail = self.buffer.len() as u64;
        if required_end > avail {
            return Err(GpuError::Encode(format!(
                "{label} (64-bit byte slice) buffer too small: need {required_end} bytes, available {avail} bytes"
            )));
        }
        let _ = u32::try_from(self.row_stride_bytes)
            .map_err(|_| GpuError::Encode(format!("{label}: row_stride_bytes exceeds u32")))?;
        Ok(())
    }
}

/// Optional fused router launch descriptor for GGML MoE dispatchers.
#[derive(Clone, Copy)]
pub struct GgmlMoeRouterLaunch<'a> {
    pub logits: &'a Buffer,
    pub bias: Option<&'a Buffer>,
    pub config: super::loop_ops::MoeRouterConfig,
}

metal_params! {
    /// Mirrors `struct GgmlMoeGateUpParams` in `crates/metal/kernels/nn_ggml_moe.metal`.
    struct GgmlMoeGateUpParams {
        gate_base_byte_offset: u64,
        up_base_byte_offset: u64,
        expert_stride_bytes: u64,
        row_stride_bytes: u32,
        hidden_size: u32,
        intermediate_size: u32,
        act_kind: u32,
        gate_softcap: f32,
        up_softcap: f32,
    }
}
const _: () = assert!(std::mem::size_of::<GgmlMoeGateUpParams>() == 48);

metal_params! {
    /// Mirrors `struct GgmlMoeDownParams` in `crates/metal/kernels/nn_ggml_moe.metal`.
    struct GgmlMoeDownParams {
        base_byte_offset: u64,
        expert_stride_bytes: u64,
        row_stride_bytes: u32,
        intermediate_size: u32,
        hidden_size: u32,
        pad0: u32,
    }
}
const _: () = assert!(std::mem::size_of::<GgmlMoeDownParams>() == 32);

metal_params! {
    /// Mirrors `struct GgmlMoeUpParams` in `crates/metal/kernels/nn_ggml_moe.metal`.
    struct GgmlMoeUpParams {
        up_base_byte_offset: u64,
        expert_stride_bytes: u64,
        row_stride_bytes: u32,
        hidden_size: u32,
        intermediate_size: u32,
        act_kind: u32,
        clamp_scale: f32,
        pad0: u32,
    }
}
const _: () = assert!(std::mem::size_of::<GgmlMoeUpParams>() == 40);

metal_params! {
    /// Mirrors `struct GgmlMoePopulateAssignParams` in `crates/metal/kernels/nn_ggml_moe.metal`.
    struct GgmlMoePopulateAssignParams {
        num_tokens: u32,
        top_k: u32,
        pad0: u32,
        pad1: u32,
    }
}
const _: () = assert!(std::mem::size_of::<GgmlMoePopulateAssignParams>() == 16);

metal_params! {
    /// Mirrors `struct PreClampedSwiGluParams` in `crates/metal/kernels/nn_ggml_moe.metal`.
    struct PreClampedSwiGluParams {
        count: u32,
        limit: f32,
        pad0: u32,
        pad1: u32,
    }
}
const _: () = assert!(std::mem::size_of::<PreClampedSwiGluParams>() == 16);

/// Return all Metal kernel names needed for end-to-end GGML IQ1/IQ2 MoE execution
/// (`nn_ggml_moe.metal` + routers + planners + `f32_to_f16` + combine).
pub fn required_ggml_moe_kernels() -> Vec<&'static str> {
    let mut names = Vec::with_capacity(
        crate::metallib::GGML_MOE_KERNELS.len()
            + crate::metallib::GGML_MOE_TENSOR_KERNELS.len()
            + 18,
    );
    names.extend_from_slice(crate::metallib::GGML_MOE_KERNELS);
    names.extend_from_slice(crate::metallib::GGML_MOE_TENSOR_KERNELS);
    for &extra in &[
        "moe_route_topk_f32",
        super::loop_ops::MOE_ROUTE_TOPK_E512_F32_KERNEL,
        super::loop_ops::MOE_ROUTE_REMAP_PLAN_E512_F32_KERNEL,
        "moe_plan_indirect_gemv",
        MOE_PLAN_INDIRECT_GEMV_E512_KERNEL,
        MOE_ROUTE_TOPK_PLAN_INDIRECT_GEMV_F32_KERNEL,
        MOE_ROUTE_TOPK_PLAN_INDIRECT_GEMV_E512_F32_KERNEL,
        MOE_ROUTE_TOPK_PLAN_TENSOR_4B_SMALL_F32_KERNEL,
        MOE_ROUTE_TOPK_PLAN_TENSOR_4B_SMALL_E512_F32_KERNEL,
        MOE_HIST_EXPERTS_KERNEL,
        MOE_PLACE_TOKENS_KERNEL,
        super::relpos_prefill::MOE_GATHER_X_HALF_KERNEL,
        "moe_f32_to_f16_sat",
        "moe_combine_topk_f32",
        super::loop_ops::MOE_SCATTER_WAVE_Y_F32_KERNEL,
    ] {
        if !names.contains(&extra) {
            names.push(extra);
        }
    }
    names
}

/// Dispatch elementwise `pre_clamped_swiglu_f32`:
/// `out[i] = silu(min(gate[i], limit)) * clamp(up[i], -limit, limit)`.
pub fn encode_pre_clamped_swiglu(
    encoder: &Encoder<'_>,
    gate: &Buffer,
    up: &Buffer,
    out: &Buffer,
    count: usize,
    limit: f32,
) -> Result<(), GpuError> {
    if count == 0 || !limit.is_finite() || limit <= 0.0 {
        return Err(GpuError::Encode(
            "invalid pre_clamped_swiglu configuration".into(),
        ));
    }
    let bytes = checked_f32_bytes(count, 1, "pre_clamped_swiglu")?;
    check_buf_bytes(gate, bytes, "pre_clamped_swiglu gate")?;
    check_buf_bytes(up, bytes, "pre_clamped_swiglu up")?;
    check_buf_bytes(out, bytes, "pre_clamped_swiglu out")?;

    let params = PreClampedSwiGluParams {
        count: u32::try_from(count)
            .map_err(|_| GpuError::Encode("pre_clamped_swiglu count exceeds u32".into()))?,
        limit,
        pad0: 0,
        pad1: 0,
    };

    encoder.bind(0, gate);
    encoder.bind(1, up);
    encoder.bind(2, out);
    encoder.set_bytes(3, params.as_bytes());
    encoder.dispatch_1d(PRE_CLAMPED_SWIGLU_F32_KERNEL, count)
}

/// Encode `moe_route_topk_plan_tensor_4b_small_{f32,e512_f32}` using an extended [`MoeRouterConfig`].
#[allow(clippy::too_many_arguments)]
pub fn encode_ggml_moe_route_and_plan_4b_small(
    encoder: &Encoder<'_>,
    router: GgmlMoeRouterLaunch<'_>,
    ws: &MoeGroupedWorkspace,
    scratch: &MoeTensorPrefillScratch,
    num_tokens: usize,
    num_experts: usize,
    top_k: usize,
    hidden_size: usize,
    intermediate_size: usize,
) -> Result<(), GpuError> {
    let total_assign = num_tokens.checked_mul(top_k).ok_or_else(|| {
        GpuError::Encode("moe_route_topk_plan_4b_small assign count overflow".into())
    })?;
    if num_tokens == 0
        || num_experts == 0
        || num_experts > MAX_MOE_EXPERTS
        || top_k == 0
        || top_k > super::loop_ops::MAX_MOE_TOPK
        || top_k > num_experts
        || total_assign > 512
        || !router.config.route_scale.is_finite()
        || router.config.route_scale <= 0.0
    {
        return Err(GpuError::Encode(
            "invalid moe_route_topk_plan_4b_small configuration".into(),
        ));
    }
    let packed_pad0 = if let Some(noaux) = router.config.noaux_tc {
        noaux.validate(num_experts)?;
        noaux.pack_into_pad0_upper(0)
    } else {
        0
    };
    check_buf_bytes(
        router.logits,
        checked_f32_bytes(num_tokens, num_experts, "router logits")?,
        "router logits",
    )?;
    let out_bytes = checked_f32_bytes(num_tokens, top_k, "router topk")?;
    check_buf_bytes(&ws.topk_ids, out_bytes, "topk_ids")?;
    check_buf_bytes(&ws.topk_weights, out_bytes, "topk_weights")?;
    let (bias_buf, has_bias) = match router.bias {
        Some(b) => {
            check_buf_bytes(
                b,
                checked_f32_bytes(num_experts, 1, "router bias")?,
                "router bias",
            )?;
            (b, 1u32)
        }
        None => (router.logits, 0u32),
    };
    let (fused_k, fused_threads) = moe_route_plan_4b_small_kernel(num_experts);
    let w13_gx = intermediate_size.div_ceil(64) as u32;
    let w2_gx = hidden_size.div_ceil(64) as u32;
    let rp = MoeRoutePlan4bParams {
        num_tokens: num_tokens as u32,
        num_experts: num_experts as u32,
        top_k: top_k as u32,
        scoring: router.config.routing.as_raw(),
        has_bias,
        norm_topk_prob: u32::from(router.config.norm_topk_prob),
        route_scale: router.config.route_scale,
        hidden_size: hidden_size as u32,
        intermediate_size: intermediate_size as u32,
        w13_groups_x: w13_gx,
        w2_groups_x: w2_gx,
        m128_cut: 128,
        m64_cut: 64,
        w13_m128_groups_x: w13_gx,
        w2_m128_groups_x: w2_gx,
        pad0: packed_pad0,
    };

    encoder.bind(0, router.logits);
    encoder.bind(1, bias_buf);
    encoder.bind(2, &ws.topk_ids);
    encoder.bind(3, &ws.topk_weights);
    encoder.bind(4, &ws.expert_offsets);
    encoder.bind(5, &ws.grouped_tokens);
    encoder.bind(6, &ws.grouped_weights);
    encoder.bind(7, &ws.assign_to_grouped);
    encoder.bind(8, &scratch.tiles_128);
    encoder.bind(9, &ws.tiles_64);
    encoder.bind(10, &ws.tiles_32);
    encoder.bind(11, &ws.tiles_16);
    encoder.bind(12, &ws.indirect_args);
    encoder.bind(13, &scratch.indirect_args_128);
    encoder.set_bytes(14, rp.as_bytes());
    encoder.dispatch_threadgroups(fused_k, 1, 1, fused_threads)
}

struct ValidatedGgmlMoeParams {
    gate_up: GgmlMoeGateUpParams,
    down: GgmlMoeDownParams,
}

struct ValidatedGgmlMoeSingleParams {
    up: GgmlMoeUpParams,
    down: GgmlMoeDownParams,
}

#[allow(clippy::too_many_arguments)]
fn validate_ggml_moe_workspace_common(
    x: &Buffer,
    ws: &MoeGroupedWorkspace,
    num_tokens: usize,
    num_experts: usize,
    top_k: usize,
    hidden_size: usize,
    intermediate_size: usize,
    is_wave: bool,
) -> Result<(), GpuError> {
    // On wave dispatches (`is_wave == true`), `num_experts` is `slot_count`
    // (the remapped active-slot capacity, which may legitimately be `< top_k`;
    // callers pre-remap `topk_ids` into `0..slot_count` with `SLOT_ABSENT = u32::MAX`).
    if num_tokens == 0
        || num_tokens > ws.max_tokens()
        || num_experts == 0
        || num_experts > MAX_MOE_EXPERTS
        || top_k == 0
        || top_k > super::loop_ops::MAX_MOE_TOPK
        || (!is_wave && top_k > num_experts)
        || hidden_size == 0
        || intermediate_size == 0
    {
        return Err(GpuError::Encode("invalid GGML MoE dimensions".into()));
    }

    let total_assign = num_tokens
        .checked_mul(top_k)
        .ok_or_else(|| GpuError::Encode("GGML MoE total_assign overflow".into()))?;
    check_buf_bytes(
        x,
        checked_f32_bytes(num_tokens, hidden_size, "ggml moe x")?,
        "ggml moe x",
    )?;
    check_buf_bytes(
        &ws.topk_ids,
        checked_f32_bytes(num_tokens, top_k, "ggml topk_ids")?,
        "ggml topk_ids",
    )?;
    check_buf_bytes(
        &ws.topk_weights,
        checked_f32_bytes(num_tokens, top_k, "ggml topk_weights")?,
        "ggml topk_weights",
    )?;
    check_buf_bytes(
        &ws.inter_buf,
        checked_f32_bytes(total_assign, intermediate_size, "ggml inter_buf")?,
        "ggml inter_buf",
    )?;
    check_buf_bytes(
        &ws.expert_y,
        checked_f32_bytes(total_assign, hidden_size, "ggml expert_y")?,
        "ggml expert_y",
    )?;
    check_buf_bytes(
        &ws.active_experts,
        checked_f32_bytes(num_experts, 1, "ggml active_experts")?,
        "ggml active_experts",
    )?;
    check_buf_bytes(
        &ws.expert_offsets,
        checked_f32_bytes(num_experts + 1, 1, "ggml expert_offsets")?,
        "ggml expert_offsets",
    )?;
    check_buf_bytes(
        &ws.expert_counts,
        checked_f32_bytes(num_experts, 1, "ggml expert_counts")?,
        "ggml expert_counts",
    )?;
    let grouped_u32_bytes = checked_f32_bytes(total_assign, 1, "ggml grouped")?;
    check_buf_bytes(&ws.grouped_tokens, grouped_u32_bytes, "ggml grouped_tokens")?;
    check_buf_bytes(
        &ws.grouped_weights,
        grouped_u32_bytes,
        "ggml grouped_weights",
    )?;
    check_buf_bytes(
        &ws.assign_to_grouped,
        grouped_u32_bytes,
        "ggml assign_to_grouped",
    )?;
    let min_tiles_64 = (total_assign / 64) + num_experts + 1;
    check_buf_bytes(
        &ws.tiles_64,
        min_tiles_64
            .checked_mul(std::mem::size_of::<[u32; 4]>())
            .ok_or_else(|| GpuError::Encode("ggml tiles_64 byte overflow".into()))?,
        "ggml tiles_64",
    )?;
    check_buf_bytes(
        &ws.indirect_args,
        6 * std::mem::size_of::<u32>(),
        "ggml indirect_args",
    )?;
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn validate_ggml_moe_launch(
    x: &Buffer,
    gate: GgmlMoeWeightSlice<'_>,
    up: GgmlMoeWeightSlice<'_>,
    down: GgmlMoeWeightSlice<'_>,
    ws: &MoeGroupedWorkspace,
    num_tokens: usize,
    num_experts: usize,
    top_k: usize,
    hidden_size: usize,
    intermediate_size: usize,
    activation: MoeActivationKind,
    is_wave: bool,
) -> Result<ValidatedGgmlMoeParams, GpuError> {
    if activation.is_single_matrix() {
        return Err(GpuError::Encode(
            "GGML 3-matrix MoE requires dual-matrix activation (SwiGlu, Situ, ClampedSwiGlu, or PreClampedSwiGlu)".into(),
        ));
    }
    if gate.format != up.format
        || gate.row_stride_bytes != up.row_stride_bytes
        || gate.expert_stride_bytes != up.expert_stride_bytes
    {
        return Err(GpuError::Encode(
            "GGML MoE gate and up slices must share format and strides".into(),
        ));
    }
    let (act_kind, gate_softcap, up_softcap) = activation.as_raw()?;
    validate_ggml_moe_workspace_common(
        x,
        ws,
        num_tokens,
        num_experts,
        top_k,
        hidden_size,
        intermediate_size,
        is_wave,
    )?;
    gate.validate(num_experts, intermediate_size, hidden_size, "ggml gate")?;
    up.validate(num_experts, intermediate_size, hidden_size, "ggml up")?;
    down.validate(num_experts, hidden_size, intermediate_size, "ggml down")?;

    let gate_up = GgmlMoeGateUpParams {
        gate_base_byte_offset: gate.base_byte_offset,
        up_base_byte_offset: up.base_byte_offset,
        expert_stride_bytes: gate.expert_stride_bytes,
        row_stride_bytes: gate.row_stride_bytes as u32,
        hidden_size: hidden_size as u32,
        intermediate_size: intermediate_size as u32,
        act_kind,
        gate_softcap,
        up_softcap,
    };
    let down = GgmlMoeDownParams {
        base_byte_offset: down.base_byte_offset,
        expert_stride_bytes: down.expert_stride_bytes,
        row_stride_bytes: down.row_stride_bytes as u32,
        intermediate_size: intermediate_size as u32,
        hidden_size: hidden_size as u32,
        pad0: 0,
    };

    Ok(ValidatedGgmlMoeParams { gate_up, down })
}

#[allow(clippy::too_many_arguments)]
fn validate_ggml_moe_single_launch(
    x: &Buffer,
    up: GgmlMoeWeightSlice<'_>,
    down: GgmlMoeWeightSlice<'_>,
    ws: &MoeGroupedWorkspace,
    num_tokens: usize,
    num_experts: usize,
    top_k: usize,
    hidden_size: usize,
    intermediate_size: usize,
    activation: MoeActivationKind,
    is_wave: bool,
) -> Result<ValidatedGgmlMoeSingleParams, GpuError> {
    if !activation.is_single_matrix() {
        return Err(GpuError::Encode(
            "GGML 2-matrix MoE requires single-matrix activation (ClampedSquaredRelu or Silu)"
                .into(),
        ));
    }
    let (act_kind, clamp_scale, _) = activation.as_raw()?;
    validate_ggml_moe_workspace_common(
        x,
        ws,
        num_tokens,
        num_experts,
        top_k,
        hidden_size,
        intermediate_size,
        is_wave,
    )?;
    up.validate(
        num_experts,
        intermediate_size,
        hidden_size,
        "ggml single up",
    )?;
    down.validate(
        num_experts,
        hidden_size,
        intermediate_size,
        "ggml single down",
    )?;

    let up_params = GgmlMoeUpParams {
        up_base_byte_offset: up.base_byte_offset,
        expert_stride_bytes: up.expert_stride_bytes,
        row_stride_bytes: up.row_stride_bytes as u32,
        hidden_size: hidden_size as u32,
        intermediate_size: intermediate_size as u32,
        act_kind,
        clamp_scale,
        pad0: 0,
    };
    let down_params = GgmlMoeDownParams {
        base_byte_offset: down.base_byte_offset,
        expert_stride_bytes: down.expert_stride_bytes,
        row_stride_bytes: down.row_stride_bytes as u32,
        intermediate_size: intermediate_size as u32,
        hidden_size: hidden_size as u32,
        pad0: 0,
    };

    Ok(ValidatedGgmlMoeSingleParams {
        up: up_params,
        down: down_params,
    })
}

#[allow(clippy::too_many_arguments)]
fn encode_ggml_moe_route_for_indirect_gemv(
    encoder: &Encoder<'_>,
    router: Option<GgmlMoeRouterLaunch<'_>>,
    ws: &MoeGroupedWorkspace,
    num_tokens: usize,
    num_experts: usize,
    top_k: usize,
    w13_gx: usize,
    w2_gx: usize,
) -> Result<(), GpuError> {
    if let Some(router) = router {
        if !router.config.route_scale.is_finite() || router.config.route_scale <= 0.0 {
            return Err(GpuError::Encode(
                "invalid GGML MoE router configuration".into(),
            ));
        }
        let noaux_packed = if let Some(noaux) = router.config.noaux_tc {
            noaux.validate(num_experts)?;
            noaux.pack_u16_pair()
        } else {
            0
        };
        check_buf_bytes(
            router.logits,
            checked_f32_bytes(num_tokens, num_experts, "router logits")?,
            "router logits",
        )?;
        let (bias_buf, has_bias) = match router.bias {
            Some(b) => {
                check_buf_bytes(
                    b,
                    checked_f32_bytes(num_experts, 1, "router bias")?,
                    "router bias",
                )?;
                (b, 1u32)
            }
            None => (router.logits, 0u32),
        };
        let (fused_kernel, fused_threads) = moe_route_plan_indirect_gemv_kernel(num_experts);
        let rp = MoeRoutePlanGemvParams {
            num_tokens: num_tokens as u32,
            num_experts: num_experts as u32,
            top_k: top_k as u32,
            scoring: router.config.routing.as_raw(),
            has_bias,
            norm_topk_prob: u32::from(router.config.norm_topk_prob),
            route_scale: router.config.route_scale,
            w13_groups_x: w13_gx as u32,
            w2_groups_x: w2_gx as u32,
            max_tile_tokens: 0,
            shared_mode: 0,
            pad2: noaux_packed,
        };
        encoder.bind(0, router.logits);
        encoder.bind(1, bias_buf);
        encoder.bind(2, &ws.topk_ids);
        encoder.bind(3, &ws.topk_weights);
        encoder.bind(4, &ws.active_experts);
        encoder.bind(5, &ws.expert_offsets);
        encoder.bind(6, &ws.grouped_tokens);
        encoder.bind(7, &ws.grouped_weights);
        encoder.bind(8, &ws.assign_to_grouped);
        encoder.bind(9, &ws.indirect_args);
        encoder.set_bytes(10, rp.as_bytes());
        encoder.dispatch_threadgroups(fused_kernel, 1, 1, fused_threads)
    } else {
        let plan_params = MoePlanParams {
            num_tokens: num_tokens as u32,
            num_experts: num_experts as u32,
            top_k: top_k as u32,
            hidden_size: 0,
            intermediate_size: 0,
            w13_groups_x: w13_gx as u32,
            w2_groups_x: w2_gx as u32,
            max_tile_tokens: 0,
        };
        let (plan_kernel, plan_threads) = moe_plan_indirect_gemv_kernel(num_experts);
        encoder.bind(0, &ws.topk_ids);
        encoder.bind(1, &ws.topk_weights);
        encoder.bind(2, &ws.active_experts);
        encoder.bind(3, &ws.expert_offsets);
        encoder.bind(4, &ws.grouped_tokens);
        encoder.bind(5, &ws.grouped_weights);
        encoder.bind(6, &ws.assign_to_grouped);
        encoder.bind(7, &ws.indirect_args);
        encoder.set_bytes(8, plan_params.as_bytes());
        encoder.dispatch_threadgroups(plan_kernel, 1, 1, plan_threads)
    }
}

/// Encode GGML IQ1/IQ2 Indirect GEMV MoE (`1 <= num_tokens <= 16`) with FP32 activations and accumulation.
///
/// When `router` is `Some`, uses the fused single-TG router+planner (`moe_route_topk_plan_indirect_gemv_*`);
/// otherwise plans from pre-populated `ws.topk_ids` and `ws.topk_weights`.
#[allow(clippy::too_many_arguments)]
pub fn encode_ggml_moe_indirect_gemv(
    encoder: &Encoder<'_>,
    router: Option<GgmlMoeRouterLaunch<'_>>,
    x: &Buffer,
    gate: GgmlMoeWeightSlice<'_>,
    up: GgmlMoeWeightSlice<'_>,
    down: GgmlMoeWeightSlice<'_>,
    ws: &MoeGroupedWorkspace,
    num_tokens: usize,
    num_experts: usize,
    top_k: usize,
    hidden_size: usize,
    intermediate_size: usize,
    activation: MoeActivationKind,
    epilogue: MoeCombineEpilogue<'_>,
) -> Result<(), GpuError> {
    if num_tokens > MAX_MOE_INDIRECT_GEMV_TOKENS {
        return Err(GpuError::Encode(format!(
            "ggml_moe_indirect_gemv supports num_tokens <= {MAX_MOE_INDIRECT_GEMV_TOKENS}, got {num_tokens}"
        )));
    }
    let validated = validate_ggml_moe_launch(
        x,
        gate,
        up,
        down,
        ws,
        num_tokens,
        num_experts,
        top_k,
        hidden_size,
        intermediate_size,
        activation,
        false,
    )?;

    let w13_gx = intermediate_size.div_ceil(8);
    let w2_gx = hidden_size.div_ceil(8);
    encode_ggml_moe_route_for_indirect_gemv(
        encoder,
        router,
        ws,
        num_tokens,
        num_experts,
        top_k,
        w13_gx,
        w2_gx,
    )?;

    encoder.bind(0, x);
    encoder.bind(1, gate.buffer);
    encoder.bind(2, up.buffer);
    encoder.bind(3, &ws.active_experts);
    encoder.bind(4, &ws.expert_offsets);
    encoder.bind(5, &ws.grouped_tokens);
    encoder.bind(6, &ws.inter_buf);
    encoder.set_bytes(7, validated.gate_up.as_bytes());
    encoder.dispatch_threadgroups_indirect(
        gate.format.gemv_gate_up_kernel(),
        &ws.indirect_args,
        0,
        128,
    )?;

    encoder.bind(0, &ws.inter_buf);
    encoder.bind(1, down.buffer);
    encoder.bind(2, &ws.active_experts);
    encoder.bind(3, &ws.expert_offsets);
    encoder.bind(4, &ws.grouped_weights);
    encoder.bind(5, &ws.expert_y);
    encoder.set_bytes(6, validated.down.as_bytes());
    encoder.dispatch_threadgroups_indirect(
        down.format.gemv_down_kernel(),
        &ws.indirect_args,
        12,
        128,
    )?;

    encode_moe_combine_epilogue(encoder, ws, num_tokens, hidden_size, top_k, false, epilogue)
}

/// Encode GGML Grouped MoE for batched/prefill tokens.
///
/// Routes additively to Apple10+ Metal 4 `matmul2d` (`nn_ggml_moe_tensor.metal`)
/// when `encoder.supports_ggml_moe_tensor()` is true, and falls back unchanged
/// to Metal 3.1 `bk32_constlut_m64` on Apple7–Apple9.
#[allow(clippy::too_many_arguments)]
pub fn encode_ggml_moe_grouped_hmma(
    encoder: &Encoder<'_>,
    router: Option<GgmlMoeRouterLaunch<'_>>,
    x: &Buffer,
    gate: GgmlMoeWeightSlice<'_>,
    up: GgmlMoeWeightSlice<'_>,
    down: GgmlMoeWeightSlice<'_>,
    ws: &MoeGroupedWorkspace,
    num_tokens: usize,
    num_experts: usize,
    top_k: usize,
    hidden_size: usize,
    intermediate_size: usize,
    activation: MoeActivationKind,
    epilogue: MoeCombineEpilogue<'_>,
) -> Result<(), GpuError> {
    encode_ggml_moe_grouped_inner(
        encoder,
        router,
        x,
        gate,
        up,
        down,
        ws,
        num_tokens,
        num_experts,
        top_k,
        hidden_size,
        intermediate_size,
        activation,
        epilogue,
        encoder.supports_ggml_moe_tensor(),
    )
}

/// Encode GGML Grouped HMMA MoE strictly using the universal Metal 3.1
/// `bk32_constlut_m64` kernels (for Apple7–Apple9 and same-process Apple10
/// Roofline comparisons against Metal 4 `matmul2d`).
#[allow(clippy::too_many_arguments)]
pub fn encode_ggml_moe_grouped_hmma_metal3(
    encoder: &Encoder<'_>,
    router: Option<GgmlMoeRouterLaunch<'_>>,
    x: &Buffer,
    gate: GgmlMoeWeightSlice<'_>,
    up: GgmlMoeWeightSlice<'_>,
    down: GgmlMoeWeightSlice<'_>,
    ws: &MoeGroupedWorkspace,
    num_tokens: usize,
    num_experts: usize,
    top_k: usize,
    hidden_size: usize,
    intermediate_size: usize,
    activation: MoeActivationKind,
    epilogue: MoeCombineEpilogue<'_>,
) -> Result<(), GpuError> {
    encode_ggml_moe_grouped_inner(
        encoder,
        router,
        x,
        gate,
        up,
        down,
        ws,
        num_tokens,
        num_experts,
        top_k,
        hidden_size,
        intermediate_size,
        activation,
        epilogue,
        false,
    )
}

#[allow(clippy::too_many_arguments)]
fn encode_ggml_moe_grouped_inner(
    encoder: &Encoder<'_>,
    router: Option<GgmlMoeRouterLaunch<'_>>,
    x: &Buffer,
    gate: GgmlMoeWeightSlice<'_>,
    up: GgmlMoeWeightSlice<'_>,
    down: GgmlMoeWeightSlice<'_>,
    ws: &MoeGroupedWorkspace,
    num_tokens: usize,
    num_experts: usize,
    top_k: usize,
    hidden_size: usize,
    intermediate_size: usize,
    activation: MoeActivationKind,
    epilogue: MoeCombineEpilogue<'_>,
    use_tensor: bool,
) -> Result<(), GpuError> {
    let validated = validate_ggml_moe_launch(
        x,
        gate,
        up,
        down,
        ws,
        num_tokens,
        num_experts,
        top_k,
        hidden_size,
        intermediate_size,
        activation,
        false,
    )?;
    if !use_tensor {
        check_buf_bytes(
            &ws.x_half,
            checked_f16_bytes(num_tokens, hidden_size, "ggml x_half")?,
            "ggml x_half",
        )?;
    }

    if let Some(router) = router {
        super::loop_ops::encode_moe_route_topk_configured(
            encoder,
            router.logits,
            router.bias,
            &ws.topk_ids,
            &ws.topk_weights,
            num_tokens,
            num_experts,
            top_k,
            router.config,
        )?;
        encoder.memory_barrier_buffers();
    }

    let w13_gx = intermediate_size.div_ceil(64) as u32;
    let w2_gx = hidden_size.div_ceil(64) as u32;
    let plan_params = MoePlanParams {
        num_tokens: num_tokens as u32,
        num_experts: num_experts as u32,
        top_k: top_k as u32,
        hidden_size: hidden_size as u32,
        intermediate_size: intermediate_size as u32,
        w13_groups_x: w13_gx,
        w2_groups_x: w2_gx,
        max_tile_tokens: 64,
    };

    encoder.bind(0, &ws.topk_ids);
    encoder.bind(1, &ws.expert_counts);
    encoder.set_bytes(2, plan_params.as_bytes());
    encoder.dispatch_threadgroups(MOE_HIST_EXPERTS_KERNEL, num_experts, 1, 128)?;
    encoder.memory_barrier_buffers();

    let (scan_kernel, scan_threads) = if num_experts <= MAX_MOE_EXPERTS_BASE {
        (GGML_MOE_SCAN_M64_KERNEL, 256)
    } else {
        (GGML_MOE_SCAN_M64_E512_KERNEL, 512)
    };
    encoder.bind(0, &ws.expert_counts);
    encoder.bind(1, &ws.expert_offsets);
    encoder.bind(2, &ws.tiles_64);
    encoder.bind(3, &ws.indirect_args);
    encoder.set_bytes(4, plan_params.as_bytes());
    encoder.dispatch_threadgroups(scan_kernel, 1, 1, scan_threads)?;
    encoder.memory_barrier_buffers();

    encoder.bind(0, &ws.topk_ids);
    encoder.bind(1, &ws.topk_weights);
    encoder.bind(2, &ws.expert_offsets);
    encoder.bind(3, &ws.grouped_tokens);
    encoder.bind(4, &ws.grouped_weights);
    encoder.bind(5, &ws.assign_to_grouped);
    encoder.set_bytes(6, plan_params.as_bytes());
    encoder.dispatch_threadgroups(MOE_PLACE_TOKENS_KERNEL, num_experts, 1, 32)?;
    encoder.memory_barrier_buffers();

    encode_ggml_moe_grouped_stages(
        encoder,
        x,
        gate,
        up,
        down,
        ws,
        &validated,
        num_tokens,
        num_tokens * top_k,
        hidden_size,
        use_tensor,
    )?;

    encode_moe_combine_epilogue(encoder, ws, num_tokens, hidden_size, top_k, false, epilogue)
}

/// Shared grouped GGML MoE compute stages (`gate_up` + `down`) for both
/// full-resident (`encode_ggml_moe_grouped_inner`) and streamed-wave
/// (`encode_ggml_moe_grouped_hmma_wave`) paths, ending with a buffer memory
/// barrier over `ws.expert_y`.
#[allow(clippy::too_many_arguments)]
fn encode_ggml_moe_grouped_stages(
    encoder: &Encoder<'_>,
    x: &Buffer,
    gate: GgmlMoeWeightSlice<'_>,
    up: GgmlMoeWeightSlice<'_>,
    down: GgmlMoeWeightSlice<'_>,
    ws: &MoeGroupedWorkspace,
    validated: &ValidatedGgmlMoeParams,
    num_tokens: usize,
    assign_rows: usize,
    hidden_size: usize,
    use_tensor: bool,
) -> Result<(), GpuError> {
    if use_tensor {
        // Reuse `ws.expert_y` (`assign_rows * hidden_size * 4 B`) as contiguous
        // FP16 `x_grouped_half` (`assign_rows * hidden_size * 2 B`) during `gate_up`;
        // `down` overwrites `ws.expert_y` cleanly after `gate_up` completes.
        super::relpos_prefill::encode_moe_gather_x_half(
            encoder,
            x,
            &ws.grouped_tokens,
            &ws.expert_y,
            assign_rows,
            hidden_size,
        )?;
        encoder.memory_barrier_buffers();

        encoder.bind(0, &ws.expert_y);
        encoder.bind(1, gate.buffer);
        encoder.bind(2, up.buffer);
        encoder.bind(3, &ws.tiles_64);
        encoder.bind(4, &ws.inter_buf);
        encoder.set_bytes(5, validated.gate_up.as_bytes());
        encoder.dispatch_threadgroups_indirect(
            gate.format.grouped_gate_up_tensor_kernel(),
            &ws.indirect_args,
            0,
            128,
        )?;
        encoder.memory_barrier_buffers();

        encoder.bind(0, &ws.inter_buf);
        encoder.bind(1, down.buffer);
        encoder.bind(2, &ws.tiles_64);
        encoder.bind(3, &ws.grouped_weights);
        encoder.bind(4, &ws.expert_y);
        encoder.set_bytes(5, validated.down.as_bytes());
        encoder.dispatch_threadgroups_indirect(
            down.format.grouped_down_tensor_kernel(),
            &ws.indirect_args,
            12,
            128,
        )?;
    } else {
        let x_elems = num_tokens * hidden_size;
        encoder.bind(0, x);
        encoder.bind(1, &ws.x_half);
        encoder.set_u32(2, x_elems as u32);
        encoder.dispatch_1d("moe_f32_to_f16_sat", x_elems.div_ceil(4))?;
        encoder.memory_barrier_buffers();

        encoder.bind(0, &ws.x_half);
        encoder.bind(1, gate.buffer);
        encoder.bind(2, up.buffer);
        encoder.bind(3, &ws.tiles_64);
        encoder.bind(4, &ws.grouped_tokens);
        encoder.bind(5, &ws.inter_buf);
        encoder.set_bytes(6, validated.gate_up.as_bytes());
        encoder.dispatch_threadgroups_indirect(
            gate.format.grouped_gate_up_kernel(),
            &ws.indirect_args,
            0,
            128,
        )?;
        encoder.memory_barrier_buffers();

        encoder.bind(0, &ws.inter_buf);
        encoder.bind(1, down.buffer);
        encoder.bind(2, &ws.tiles_64);
        encoder.bind(3, &ws.grouped_weights);
        encoder.bind(4, &ws.expert_y);
        encoder.set_bytes(5, validated.down.as_bytes());
        encoder.dispatch_threadgroups_indirect(
            down.format.grouped_down_kernel(),
            &ws.indirect_args,
            12,
            128,
        )?;
    }
    encoder.memory_barrier_buffers();
    Ok(())
}

/// Encode GGML IQ1/IQ2 MoE, dispatching indirect GEMV for `num_tokens <= 16` and grouped HMMA for `num_tokens > 16`.
#[allow(clippy::too_many_arguments)]
pub fn encode_ggml_moe(
    encoder: &Encoder<'_>,
    router: Option<GgmlMoeRouterLaunch<'_>>,
    x: &Buffer,
    gate: GgmlMoeWeightSlice<'_>,
    up: GgmlMoeWeightSlice<'_>,
    down: GgmlMoeWeightSlice<'_>,
    ws: &MoeGroupedWorkspace,
    num_tokens: usize,
    num_experts: usize,
    top_k: usize,
    hidden_size: usize,
    intermediate_size: usize,
    activation: MoeActivationKind,
    epilogue: MoeCombineEpilogue<'_>,
) -> Result<(), GpuError> {
    if num_tokens <= MAX_MOE_INDIRECT_GEMV_TOKENS {
        encode_ggml_moe_indirect_gemv(
            encoder,
            router,
            x,
            gate,
            up,
            down,
            ws,
            num_tokens,
            num_experts,
            top_k,
            hidden_size,
            intermediate_size,
            activation,
            epilogue,
        )
    } else {
        encode_ggml_moe_grouped_hmma(
            encoder,
            router,
            x,
            gate,
            up,
            down,
            ws,
            num_tokens,
            num_experts,
            top_k,
            hidden_size,
            intermediate_size,
            activation,
            epilogue,
        )
    }
}

/// Encode one partial wave of GGML IQ1/IQ2 Indirect GEMV MoE (`num_tokens <= 16`)
/// using remapped `topk_ids_buf` (`0..slot_count`, `SLOT_ABSENT = u32::MAX` for
/// out-of-wave assignments) without running final combine.
///
/// The caller scatters active rows from `ws.expert_y` (FP32) via
/// `MoeStreamWorkspace::encode_scatter_wave_y(..., expert_y_bf16 = false)` and
/// finishes after all waves with `encode_moe_combine_canonical`.
#[allow(clippy::too_many_arguments)]
pub fn encode_ggml_moe_indirect_gemv_wave(
    encoder: &Encoder<'_>,
    topk_ids_buf: &Buffer,
    x: &Buffer,
    gate: GgmlMoeWeightSlice<'_>,
    up: GgmlMoeWeightSlice<'_>,
    down: GgmlMoeWeightSlice<'_>,
    ws: &MoeGroupedWorkspace,
    num_tokens: usize,
    slot_count: usize,
    top_k: usize,
    wave_assign: usize,
    hidden_size: usize,
    intermediate_size: usize,
    activation: MoeActivationKind,
) -> Result<(), GpuError> {
    if wave_assign == 0 {
        return Ok(());
    }
    if wave_assign > num_tokens.saturating_mul(top_k) {
        return Err(GpuError::Encode(format!(
            "ggml_moe_indirect_gemv_wave wave_assign ({wave_assign}) exceeds num_tokens * top_k ({})",
            num_tokens.saturating_mul(top_k)
        )));
    }
    if num_tokens > MAX_MOE_INDIRECT_GEMV_TOKENS {
        return Err(GpuError::Encode(format!(
            "ggml_moe_indirect_gemv_wave supports num_tokens <= {MAX_MOE_INDIRECT_GEMV_TOKENS}, got {num_tokens}"
        )));
    }
    let validated = validate_ggml_moe_launch(
        x,
        gate,
        up,
        down,
        ws,
        num_tokens,
        slot_count,
        top_k,
        hidden_size,
        intermediate_size,
        activation,
        true,
    )?;
    check_buf_bytes(
        topk_ids_buf,
        checked_f32_bytes(num_tokens, top_k, "ggml wave topk_ids")?,
        "ggml wave topk_ids",
    )?;

    let w13_gx = intermediate_size.div_ceil(8);
    let w2_gx = hidden_size.div_ceil(8);
    let plan_params = MoePlanParams {
        num_tokens: num_tokens as u32,
        num_experts: slot_count as u32,
        top_k: top_k as u32,
        hidden_size: 0,
        intermediate_size: 0,
        w13_groups_x: w13_gx as u32,
        w2_groups_x: w2_gx as u32,
        max_tile_tokens: 0,
    };
    let (plan_kernel, plan_threads) = moe_plan_indirect_gemv_kernel(slot_count);
    encoder.bind(0, topk_ids_buf);
    encoder.bind(1, &ws.topk_weights);
    encoder.bind(2, &ws.active_experts);
    encoder.bind(3, &ws.expert_offsets);
    encoder.bind(4, &ws.grouped_tokens);
    encoder.bind(5, &ws.grouped_weights);
    encoder.bind(6, &ws.assign_to_grouped);
    encoder.bind(7, &ws.indirect_args);
    encoder.set_bytes(8, plan_params.as_bytes());
    encoder.dispatch_threadgroups(plan_kernel, 1, 1, plan_threads)?;

    encoder.bind(0, x);
    encoder.bind(1, gate.buffer);
    encoder.bind(2, up.buffer);
    encoder.bind(3, &ws.active_experts);
    encoder.bind(4, &ws.expert_offsets);
    encoder.bind(5, &ws.grouped_tokens);
    encoder.bind(6, &ws.inter_buf);
    encoder.set_bytes(7, validated.gate_up.as_bytes());
    encoder.dispatch_threadgroups_indirect(
        gate.format.gemv_gate_up_kernel(),
        &ws.indirect_args,
        0,
        128,
    )?;

    encoder.bind(0, &ws.inter_buf);
    encoder.bind(1, down.buffer);
    encoder.bind(2, &ws.active_experts);
    encoder.bind(3, &ws.expert_offsets);
    encoder.bind(4, &ws.grouped_weights);
    encoder.bind(5, &ws.expert_y);
    encoder.set_bytes(6, validated.down.as_bytes());
    encoder.dispatch_threadgroups_indirect(
        down.format.gemv_down_kernel(),
        &ws.indirect_args,
        12,
        128,
    )
}

/// Encode one partial wave of GGML IQ1/IQ2 Grouped MoE using remapped
/// `topk_ids_buf` (`0..slot_count`, `SLOT_ABSENT = u32::MAX`) without running
/// final combine. Routes additively to Apple10+ Metal 4 `matmul2d` when
/// `encoder.supports_ggml_moe_tensor()` is true.
#[allow(clippy::too_many_arguments)]
pub fn encode_ggml_moe_grouped_hmma_wave(
    encoder: &Encoder<'_>,
    topk_ids_buf: &Buffer,
    x: &Buffer,
    gate: GgmlMoeWeightSlice<'_>,
    up: GgmlMoeWeightSlice<'_>,
    down: GgmlMoeWeightSlice<'_>,
    ws: &MoeGroupedWorkspace,
    num_tokens: usize,
    slot_count: usize,
    top_k: usize,
    wave_assign: usize,
    hidden_size: usize,
    intermediate_size: usize,
    activation: MoeActivationKind,
) -> Result<(), GpuError> {
    if wave_assign == 0 {
        return Ok(());
    }
    let max_assign = num_tokens.saturating_mul(top_k);
    if wave_assign > max_assign {
        return Err(GpuError::Encode(format!(
            "ggml moe wave_assign ({wave_assign}) exceeds num_tokens * top_k ({max_assign})"
        )));
    }
    let use_tensor = encoder.supports_ggml_moe_tensor();
    let validated = validate_ggml_moe_launch(
        x,
        gate,
        up,
        down,
        ws,
        num_tokens,
        slot_count,
        top_k,
        hidden_size,
        intermediate_size,
        activation,
        true,
    )?;
    check_buf_bytes(
        topk_ids_buf,
        checked_f32_bytes(num_tokens, top_k, "ggml wave topk_ids")?,
        "ggml wave topk_ids",
    )?;
    if !use_tensor {
        check_buf_bytes(
            &ws.x_half,
            checked_f16_bytes(num_tokens, hidden_size, "ggml x_half")?,
            "ggml x_half",
        )?;
    }

    let w13_gx = intermediate_size.div_ceil(64) as u32;
    let w2_gx = hidden_size.div_ceil(64) as u32;
    let plan_params = MoePlanParams {
        num_tokens: num_tokens as u32,
        num_experts: slot_count as u32,
        top_k: top_k as u32,
        hidden_size: hidden_size as u32,
        intermediate_size: intermediate_size as u32,
        w13_groups_x: w13_gx,
        w2_groups_x: w2_gx,
        max_tile_tokens: 64,
    };

    encoder.bind(0, topk_ids_buf);
    encoder.bind(1, &ws.expert_counts);
    encoder.set_bytes(2, plan_params.as_bytes());
    encoder.dispatch_threadgroups(MOE_HIST_EXPERTS_KERNEL, slot_count, 1, 128)?;
    encoder.memory_barrier_buffers();

    let (scan_kernel, scan_threads) = if slot_count <= MAX_MOE_EXPERTS_BASE {
        (GGML_MOE_SCAN_M64_KERNEL, 256)
    } else {
        (GGML_MOE_SCAN_M64_E512_KERNEL, 512)
    };
    encoder.bind(0, &ws.expert_counts);
    encoder.bind(1, &ws.expert_offsets);
    encoder.bind(2, &ws.tiles_64);
    encoder.bind(3, &ws.indirect_args);
    encoder.set_bytes(4, plan_params.as_bytes());
    encoder.dispatch_threadgroups(scan_kernel, 1, 1, scan_threads)?;
    encoder.memory_barrier_buffers();

    encoder.bind(0, topk_ids_buf);
    encoder.bind(1, &ws.topk_weights);
    encoder.bind(2, &ws.expert_offsets);
    encoder.bind(3, &ws.grouped_tokens);
    encoder.bind(4, &ws.grouped_weights);
    encoder.bind(5, &ws.assign_to_grouped);
    encoder.set_bytes(6, plan_params.as_bytes());
    encoder.dispatch_threadgroups(MOE_PLACE_TOKENS_KERNEL, slot_count, 1, 32)?;
    encoder.memory_barrier_buffers();

    encode_ggml_moe_grouped_stages(
        encoder,
        x,
        gate,
        up,
        down,
        ws,
        &validated,
        num_tokens,
        wave_assign,
        hidden_size,
        use_tensor,
    )
}

/// Encode one partial wave of GGML IQ1/IQ2 MoE (`indirect_gemv_wave` for `num_tokens <= 16`,
/// `grouped_hmma_wave` for `num_tokens > 16`) without running final combine.
#[allow(clippy::too_many_arguments)]
pub fn encode_ggml_moe_wave(
    encoder: &Encoder<'_>,
    topk_ids_buf: &Buffer,
    x: &Buffer,
    gate: GgmlMoeWeightSlice<'_>,
    up: GgmlMoeWeightSlice<'_>,
    down: GgmlMoeWeightSlice<'_>,
    ws: &MoeGroupedWorkspace,
    num_tokens: usize,
    slot_count: usize,
    top_k: usize,
    wave_assign: usize,
    hidden_size: usize,
    intermediate_size: usize,
    activation: MoeActivationKind,
) -> Result<(), GpuError> {
    if num_tokens <= MAX_MOE_INDIRECT_GEMV_TOKENS {
        encode_ggml_moe_indirect_gemv_wave(
            encoder,
            topk_ids_buf,
            x,
            gate,
            up,
            down,
            ws,
            num_tokens,
            slot_count,
            top_k,
            wave_assign,
            hidden_size,
            intermediate_size,
            activation,
        )
    } else {
        encode_ggml_moe_grouped_hmma_wave(
            encoder,
            topk_ids_buf,
            x,
            gate,
            up,
            down,
            ws,
            num_tokens,
            slot_count,
            top_k,
            wave_assign,
            hidden_size,
            intermediate_size,
            activation,
        )
    }
}

/// Encode pre-planned 2-matrix (`up` + `down`, no `gate`) GGML Indirect GEMV MoE
/// (`1 <= num_tokens <= 16`) followed by [`MoeCombineEpilogue`] from a prior planner
/// (such as [`encode_moe_route_remap_plan_e512_ws`]).
#[allow(clippy::too_many_arguments)]
pub fn encode_ggml_moe_single_indirect_gemv_planned_combine(
    encoder: &Encoder<'_>,
    x: &Buffer,
    up: GgmlMoeWeightSlice<'_>,
    down: GgmlMoeWeightSlice<'_>,
    ws: &MoeGroupedWorkspace,
    num_tokens: usize,
    slot_count: usize,
    top_k: usize,
    hidden_size: usize,
    intermediate_size: usize,
    activation: MoeActivationKind,
    epilogue: MoeCombineEpilogue<'_>,
) -> Result<(), GpuError> {
    if num_tokens > MAX_MOE_INDIRECT_GEMV_TOKENS {
        return Err(GpuError::Encode(format!(
            "ggml_moe_single_indirect_gemv_planned_combine supports num_tokens <= {MAX_MOE_INDIRECT_GEMV_TOKENS}, got {num_tokens}"
        )));
    }
    validate_moe_epilogue(epilogue, num_tokens, hidden_size)?;
    let validated = validate_ggml_moe_single_launch(
        x,
        up,
        down,
        ws,
        num_tokens,
        slot_count,
        top_k,
        hidden_size,
        intermediate_size,
        activation,
        true,
    )?;

    encoder.memory_barrier_buffers();

    encoder.bind(0, x);
    encoder.bind(1, up.buffer);
    encoder.bind(2, &ws.active_experts);
    encoder.bind(3, &ws.expert_offsets);
    encoder.bind(4, &ws.grouped_tokens);
    encoder.bind(5, &ws.inter_buf);
    encoder.set_bytes(6, validated.up.as_bytes());
    encoder.dispatch_threadgroups_indirect(
        up.format.gemv_up_kernel(),
        &ws.indirect_args,
        0,
        128,
    )?;

    let populate_params = GgmlMoePopulateAssignParams {
        num_tokens: num_tokens as u32,
        top_k: top_k as u32,
        pad0: 0,
        pad1: 0,
    };
    encoder.bind(0, &ws.grouped_tokens);
    encoder.bind(1, &ws.expert_offsets);
    encoder.bind(2, &ws.indirect_args);
    encoder.bind(3, &ws.assign_to_grouped);
    encoder.set_bytes(4, populate_params.as_bytes());
    encoder.dispatch_threadgroups(GGML_MOE_POPULATE_ASSIGN_U32_KERNEL, 1, 1, 128)?;

    encoder.memory_barrier_buffers();

    encoder.bind(0, &ws.inter_buf);
    encoder.bind(1, down.buffer);
    encoder.bind(2, &ws.active_experts);
    encoder.bind(3, &ws.expert_offsets);
    encoder.bind(4, &ws.grouped_weights);
    encoder.bind(5, &ws.expert_y);
    encoder.set_bytes(6, validated.down.as_bytes());
    encoder.dispatch_threadgroups_indirect(
        down.format.gemv_down_kernel(),
        &ws.indirect_args,
        12,
        128,
    )?;
    encoder.memory_barrier_buffers();

    encode_moe_combine_epilogue(encoder, ws, num_tokens, hidden_size, top_k, false, epilogue)
}

/// Encode 2-matrix (`up` + `down`, no `gate`) GGML Indirect GEMV MoE (`1 <= num_tokens <= 16`)
/// with FP32 activations and accumulation.
#[allow(clippy::too_many_arguments)]
pub fn encode_ggml_moe_single_indirect_gemv(
    encoder: &Encoder<'_>,
    router: Option<GgmlMoeRouterLaunch<'_>>,
    x: &Buffer,
    up: GgmlMoeWeightSlice<'_>,
    down: GgmlMoeWeightSlice<'_>,
    ws: &MoeGroupedWorkspace,
    num_tokens: usize,
    num_experts: usize,
    top_k: usize,
    hidden_size: usize,
    intermediate_size: usize,
    activation: MoeActivationKind,
    epilogue: MoeCombineEpilogue<'_>,
) -> Result<(), GpuError> {
    if num_tokens > MAX_MOE_INDIRECT_GEMV_TOKENS {
        return Err(GpuError::Encode(format!(
            "ggml_moe_single_indirect_gemv supports num_tokens <= {MAX_MOE_INDIRECT_GEMV_TOKENS}, got {num_tokens}"
        )));
    }
    validate_moe_epilogue(epilogue, num_tokens, hidden_size)?;
    let validated = validate_ggml_moe_single_launch(
        x,
        up,
        down,
        ws,
        num_tokens,
        num_experts,
        top_k,
        hidden_size,
        intermediate_size,
        activation,
        false,
    )?;

    let w1_gx = ggml_moe_gemv_tiles_per_expert(intermediate_size);
    let w2_gx = ggml_moe_gemv_tiles_per_expert(hidden_size);
    encode_ggml_moe_route_for_indirect_gemv(
        encoder,
        router,
        ws,
        num_tokens,
        num_experts,
        top_k,
        w1_gx,
        w2_gx,
    )?;

    encoder.bind(0, x);
    encoder.bind(1, up.buffer);
    encoder.bind(2, &ws.active_experts);
    encoder.bind(3, &ws.expert_offsets);
    encoder.bind(4, &ws.grouped_tokens);
    encoder.bind(5, &ws.inter_buf);
    encoder.set_bytes(6, validated.up.as_bytes());
    encoder.dispatch_threadgroups_indirect(
        up.format.gemv_up_kernel(),
        &ws.indirect_args,
        0,
        128,
    )?;

    encoder.bind(0, &ws.inter_buf);
    encoder.bind(1, down.buffer);
    encoder.bind(2, &ws.active_experts);
    encoder.bind(3, &ws.expert_offsets);
    encoder.bind(4, &ws.grouped_weights);
    encoder.bind(5, &ws.expert_y);
    encoder.set_bytes(6, validated.down.as_bytes());
    encoder.dispatch_threadgroups_indirect(
        down.format.gemv_down_kernel(),
        &ws.indirect_args,
        12,
        128,
    )?;

    encode_moe_combine_epilogue(encoder, ws, num_tokens, hidden_size, top_k, false, epilogue)
}

/// Encode 2-matrix (`up` + `down`, no `gate`) GGML Grouped MoE for batched/prefill tokens.
///
/// Routes additively to Apple10+ Metal 4 `matmul2d` (`nn_ggml_moe_tensor.metal`) when
/// `encoder.supports_ggml_moe_tensor()` is true, and falls back to Metal 3.1 on Apple7–Apple9.
#[allow(clippy::too_many_arguments)]
pub fn encode_ggml_moe_single_grouped_hmma(
    encoder: &Encoder<'_>,
    router: Option<GgmlMoeRouterLaunch<'_>>,
    x: &Buffer,
    up: GgmlMoeWeightSlice<'_>,
    down: GgmlMoeWeightSlice<'_>,
    ws: &MoeGroupedWorkspace,
    num_tokens: usize,
    num_experts: usize,
    top_k: usize,
    hidden_size: usize,
    intermediate_size: usize,
    activation: MoeActivationKind,
    epilogue: MoeCombineEpilogue<'_>,
) -> Result<(), GpuError> {
    encode_ggml_moe_single_grouped_inner(
        encoder,
        router,
        x,
        up,
        down,
        ws,
        num_tokens,
        num_experts,
        top_k,
        hidden_size,
        intermediate_size,
        activation,
        epilogue,
        encoder.supports_ggml_moe_tensor(),
    )
}

/// Encode 2-matrix (`up` + `down`, no `gate`) GGML Grouped HMMA MoE strictly using the
/// universal Metal 3.1 `bk32_constlut_m64` kernels.
#[allow(clippy::too_many_arguments)]
pub fn encode_ggml_moe_single_grouped_hmma_metal3(
    encoder: &Encoder<'_>,
    router: Option<GgmlMoeRouterLaunch<'_>>,
    x: &Buffer,
    up: GgmlMoeWeightSlice<'_>,
    down: GgmlMoeWeightSlice<'_>,
    ws: &MoeGroupedWorkspace,
    num_tokens: usize,
    num_experts: usize,
    top_k: usize,
    hidden_size: usize,
    intermediate_size: usize,
    activation: MoeActivationKind,
    epilogue: MoeCombineEpilogue<'_>,
) -> Result<(), GpuError> {
    encode_ggml_moe_single_grouped_inner(
        encoder,
        router,
        x,
        up,
        down,
        ws,
        num_tokens,
        num_experts,
        top_k,
        hidden_size,
        intermediate_size,
        activation,
        epilogue,
        false,
    )
}

#[allow(clippy::too_many_arguments)]
fn encode_ggml_moe_single_grouped_inner(
    encoder: &Encoder<'_>,
    router: Option<GgmlMoeRouterLaunch<'_>>,
    x: &Buffer,
    up: GgmlMoeWeightSlice<'_>,
    down: GgmlMoeWeightSlice<'_>,
    ws: &MoeGroupedWorkspace,
    num_tokens: usize,
    num_experts: usize,
    top_k: usize,
    hidden_size: usize,
    intermediate_size: usize,
    activation: MoeActivationKind,
    epilogue: MoeCombineEpilogue<'_>,
    use_tensor: bool,
) -> Result<(), GpuError> {
    validate_moe_epilogue(epilogue, num_tokens, hidden_size)?;
    let validated = validate_ggml_moe_single_launch(
        x,
        up,
        down,
        ws,
        num_tokens,
        num_experts,
        top_k,
        hidden_size,
        intermediate_size,
        activation,
        false,
    )?;
    if !use_tensor {
        check_buf_bytes(
            &ws.x_half,
            checked_f16_bytes(num_tokens, hidden_size, "ggml single x_half")?,
            "ggml single x_half",
        )?;
    }

    if let Some(router) = router {
        super::loop_ops::encode_moe_route_topk_configured(
            encoder,
            router.logits,
            router.bias,
            &ws.topk_ids,
            &ws.topk_weights,
            num_tokens,
            num_experts,
            top_k,
            router.config,
        )?;
        encoder.memory_barrier_buffers();
    }

    let w1_gx = intermediate_size.div_ceil(64) as u32;
    let w2_gx = hidden_size.div_ceil(64) as u32;
    let plan_params = MoePlanParams {
        num_tokens: num_tokens as u32,
        num_experts: num_experts as u32,
        top_k: top_k as u32,
        hidden_size: hidden_size as u32,
        intermediate_size: intermediate_size as u32,
        w13_groups_x: w1_gx,
        w2_groups_x: w2_gx,
        max_tile_tokens: 64,
    };

    encoder.bind(0, &ws.topk_ids);
    encoder.bind(1, &ws.expert_counts);
    encoder.set_bytes(2, plan_params.as_bytes());
    encoder.dispatch_threadgroups(MOE_HIST_EXPERTS_KERNEL, num_experts, 1, 128)?;
    encoder.memory_barrier_buffers();

    let (scan_kernel, scan_threads) = if num_experts <= MAX_MOE_EXPERTS_BASE {
        (GGML_MOE_SCAN_M64_KERNEL, 256)
    } else {
        (GGML_MOE_SCAN_M64_E512_KERNEL, 512)
    };
    encoder.bind(0, &ws.expert_counts);
    encoder.bind(1, &ws.expert_offsets);
    encoder.bind(2, &ws.tiles_64);
    encoder.bind(3, &ws.indirect_args);
    encoder.set_bytes(4, plan_params.as_bytes());
    encoder.dispatch_threadgroups(scan_kernel, 1, 1, scan_threads)?;
    encoder.memory_barrier_buffers();

    encoder.bind(0, &ws.topk_ids);
    encoder.bind(1, &ws.topk_weights);
    encoder.bind(2, &ws.expert_offsets);
    encoder.bind(3, &ws.grouped_tokens);
    encoder.bind(4, &ws.grouped_weights);
    encoder.bind(5, &ws.assign_to_grouped);
    encoder.set_bytes(6, plan_params.as_bytes());
    encoder.dispatch_threadgroups(MOE_PLACE_TOKENS_KERNEL, num_experts, 1, 32)?;
    encoder.memory_barrier_buffers();

    encode_ggml_moe_single_grouped_stages(
        encoder,
        x,
        up,
        down,
        ws,
        &validated,
        num_tokens,
        num_tokens * top_k,
        hidden_size,
        use_tensor,
    )?;

    encode_moe_combine_epilogue(encoder, ws, num_tokens, hidden_size, top_k, false, epilogue)
}

#[allow(clippy::too_many_arguments)]
fn encode_ggml_moe_single_grouped_stages(
    encoder: &Encoder<'_>,
    x: &Buffer,
    up: GgmlMoeWeightSlice<'_>,
    down: GgmlMoeWeightSlice<'_>,
    ws: &MoeGroupedWorkspace,
    validated: &ValidatedGgmlMoeSingleParams,
    num_tokens: usize,
    assign_rows: usize,
    hidden_size: usize,
    use_tensor: bool,
) -> Result<(), GpuError> {
    if use_tensor {
        super::relpos_prefill::encode_moe_gather_x_half(
            encoder,
            x,
            &ws.grouped_tokens,
            &ws.expert_y,
            assign_rows,
            hidden_size,
        )?;
        encoder.memory_barrier_buffers();

        encoder.bind(0, &ws.expert_y);
        encoder.bind(1, up.buffer);
        encoder.bind(2, &ws.tiles_64);
        encoder.bind(3, &ws.inter_buf);
        encoder.set_bytes(4, validated.up.as_bytes());
        encoder.dispatch_threadgroups_indirect(
            up.format.grouped_up_tensor_kernel(),
            &ws.indirect_args,
            0,
            128,
        )?;
        encoder.memory_barrier_buffers();

        encoder.bind(0, &ws.inter_buf);
        encoder.bind(1, down.buffer);
        encoder.bind(2, &ws.tiles_64);
        encoder.bind(3, &ws.grouped_weights);
        encoder.bind(4, &ws.expert_y);
        encoder.set_bytes(5, validated.down.as_bytes());
        encoder.dispatch_threadgroups_indirect(
            down.format.grouped_down_tensor_kernel(),
            &ws.indirect_args,
            12,
            128,
        )?;
    } else {
        let x_elems = num_tokens * hidden_size;
        encoder.bind(0, x);
        encoder.bind(1, &ws.x_half);
        encoder.set_u32(2, x_elems as u32);
        encoder.dispatch_1d("moe_f32_to_f16_sat", x_elems.div_ceil(4))?;
        encoder.memory_barrier_buffers();

        encoder.bind(0, &ws.x_half);
        encoder.bind(1, up.buffer);
        encoder.bind(2, &ws.tiles_64);
        encoder.bind(3, &ws.grouped_tokens);
        encoder.bind(4, &ws.inter_buf);
        encoder.set_bytes(5, validated.up.as_bytes());
        encoder.dispatch_threadgroups_indirect(
            up.format.grouped_up_kernel(),
            &ws.indirect_args,
            0,
            128,
        )?;
        encoder.memory_barrier_buffers();

        encoder.bind(0, &ws.inter_buf);
        encoder.bind(1, down.buffer);
        encoder.bind(2, &ws.tiles_64);
        encoder.bind(3, &ws.grouped_weights);
        encoder.bind(4, &ws.expert_y);
        encoder.set_bytes(5, validated.down.as_bytes());
        encoder.dispatch_threadgroups_indirect(
            down.format.grouped_down_kernel(),
            &ws.indirect_args,
            12,
            128,
        )?;
    }
    encoder.memory_barrier_buffers();
    Ok(())
}

/// Encode 2-matrix (`up` + `down`, no `gate`) GGML MoE, dispatching indirect GEMV for
/// `num_tokens <= 16` and grouped HMMA (Metal 4 on Apple10+, Metal 3.1 otherwise) for `num_tokens > 16`.
#[allow(clippy::too_many_arguments)]
pub fn encode_ggml_moe_single(
    encoder: &Encoder<'_>,
    router: Option<GgmlMoeRouterLaunch<'_>>,
    x: &Buffer,
    up: GgmlMoeWeightSlice<'_>,
    down: GgmlMoeWeightSlice<'_>,
    ws: &MoeGroupedWorkspace,
    num_tokens: usize,
    num_experts: usize,
    top_k: usize,
    hidden_size: usize,
    intermediate_size: usize,
    activation: MoeActivationKind,
    epilogue: MoeCombineEpilogue<'_>,
) -> Result<(), GpuError> {
    if num_tokens <= MAX_MOE_INDIRECT_GEMV_TOKENS {
        encode_ggml_moe_single_indirect_gemv(
            encoder,
            router,
            x,
            up,
            down,
            ws,
            num_tokens,
            num_experts,
            top_k,
            hidden_size,
            intermediate_size,
            activation,
            epilogue,
        )
    } else {
        encode_ggml_moe_single_grouped_hmma(
            encoder,
            router,
            x,
            up,
            down,
            ws,
            num_tokens,
            num_experts,
            top_k,
            hidden_size,
            intermediate_size,
            activation,
            epilogue,
        )
    }
}

/// Encode one partial wave of 2-matrix GGML Indirect GEMV MoE (`num_tokens <= 16`)
/// without running final combine.
#[allow(clippy::too_many_arguments)]
pub fn encode_ggml_moe_single_indirect_gemv_wave(
    encoder: &Encoder<'_>,
    topk_ids_buf: &Buffer,
    x: &Buffer,
    up: GgmlMoeWeightSlice<'_>,
    down: GgmlMoeWeightSlice<'_>,
    ws: &MoeGroupedWorkspace,
    num_tokens: usize,
    slot_count: usize,
    top_k: usize,
    wave_assign: usize,
    hidden_size: usize,
    intermediate_size: usize,
    activation: MoeActivationKind,
) -> Result<(), GpuError> {
    if wave_assign == 0 {
        return Ok(());
    }
    if wave_assign > num_tokens.saturating_mul(top_k) {
        return Err(GpuError::Encode(format!(
            "ggml_moe_single_indirect_gemv_wave wave_assign ({wave_assign}) exceeds num_tokens * top_k ({})",
            num_tokens.saturating_mul(top_k)
        )));
    }
    if num_tokens > MAX_MOE_INDIRECT_GEMV_TOKENS {
        return Err(GpuError::Encode(format!(
            "ggml_moe_single_indirect_gemv_wave supports num_tokens <= {MAX_MOE_INDIRECT_GEMV_TOKENS}, got {num_tokens}"
        )));
    }
    let validated = validate_ggml_moe_single_launch(
        x,
        up,
        down,
        ws,
        num_tokens,
        slot_count,
        top_k,
        hidden_size,
        intermediate_size,
        activation,
        true,
    )?;
    check_buf_bytes(
        topk_ids_buf,
        checked_f32_bytes(num_tokens, top_k, "ggml single wave topk_ids")?,
        "ggml single wave topk_ids",
    )?;

    let w1_gx = ggml_moe_gemv_tiles_per_expert(intermediate_size);
    let w2_gx = ggml_moe_gemv_tiles_per_expert(hidden_size);
    let plan_params = MoePlanParams {
        num_tokens: num_tokens as u32,
        num_experts: slot_count as u32,
        top_k: top_k as u32,
        hidden_size: 0,
        intermediate_size: 0,
        w13_groups_x: w1_gx as u32,
        w2_groups_x: w2_gx as u32,
        max_tile_tokens: 0,
    };
    let (plan_kernel, plan_threads) = moe_plan_indirect_gemv_kernel(slot_count);
    encoder.bind(0, topk_ids_buf);
    encoder.bind(1, &ws.topk_weights);
    encoder.bind(2, &ws.active_experts);
    encoder.bind(3, &ws.expert_offsets);
    encoder.bind(4, &ws.grouped_tokens);
    encoder.bind(5, &ws.grouped_weights);
    encoder.bind(6, &ws.assign_to_grouped);
    encoder.bind(7, &ws.indirect_args);
    encoder.set_bytes(8, plan_params.as_bytes());
    encoder.dispatch_threadgroups(plan_kernel, 1, 1, plan_threads)?;

    encoder.bind(0, x);
    encoder.bind(1, up.buffer);
    encoder.bind(2, &ws.active_experts);
    encoder.bind(3, &ws.expert_offsets);
    encoder.bind(4, &ws.grouped_tokens);
    encoder.bind(5, &ws.inter_buf);
    encoder.set_bytes(6, validated.up.as_bytes());
    encoder.dispatch_threadgroups_indirect(
        up.format.gemv_up_kernel(),
        &ws.indirect_args,
        0,
        128,
    )?;

    encoder.bind(0, &ws.inter_buf);
    encoder.bind(1, down.buffer);
    encoder.bind(2, &ws.active_experts);
    encoder.bind(3, &ws.expert_offsets);
    encoder.bind(4, &ws.grouped_weights);
    encoder.bind(5, &ws.expert_y);
    encoder.set_bytes(6, validated.down.as_bytes());
    encoder.dispatch_threadgroups_indirect(
        down.format.gemv_down_kernel(),
        &ws.indirect_args,
        12,
        128,
    )
}

#[allow(clippy::too_many_arguments)]
fn encode_ggml_moe_single_grouped_hmma_wave_inner(
    encoder: &Encoder<'_>,
    topk_ids_buf: &Buffer,
    x: &Buffer,
    up: GgmlMoeWeightSlice<'_>,
    down: GgmlMoeWeightSlice<'_>,
    ws: &MoeGroupedWorkspace,
    num_tokens: usize,
    slot_count: usize,
    top_k: usize,
    wave_assign: usize,
    hidden_size: usize,
    intermediate_size: usize,
    activation: MoeActivationKind,
    use_tensor: bool,
) -> Result<(), GpuError> {
    if wave_assign == 0 {
        return Ok(());
    }
    let max_assign = num_tokens.saturating_mul(top_k);
    if wave_assign > max_assign {
        return Err(GpuError::Encode(format!(
            "ggml single moe wave_assign ({wave_assign}) exceeds num_tokens * top_k ({max_assign})"
        )));
    }
    let validated = validate_ggml_moe_single_launch(
        x,
        up,
        down,
        ws,
        num_tokens,
        slot_count,
        top_k,
        hidden_size,
        intermediate_size,
        activation,
        true,
    )?;
    check_buf_bytes(
        topk_ids_buf,
        checked_f32_bytes(num_tokens, top_k, "ggml single wave topk_ids")?,
        "ggml single wave topk_ids",
    )?;
    if !use_tensor {
        check_buf_bytes(
            &ws.x_half,
            checked_f16_bytes(num_tokens, hidden_size, "ggml single x_half")?,
            "ggml single x_half",
        )?;
    }

    let w1_gx = intermediate_size.div_ceil(64) as u32;
    let w2_gx = hidden_size.div_ceil(64) as u32;
    let plan_params = MoePlanParams {
        num_tokens: num_tokens as u32,
        num_experts: slot_count as u32,
        top_k: top_k as u32,
        hidden_size: hidden_size as u32,
        intermediate_size: intermediate_size as u32,
        w13_groups_x: w1_gx,
        w2_groups_x: w2_gx,
        max_tile_tokens: 64,
    };

    encoder.bind(0, topk_ids_buf);
    encoder.bind(1, &ws.expert_counts);
    encoder.set_bytes(2, plan_params.as_bytes());
    encoder.dispatch_threadgroups(MOE_HIST_EXPERTS_KERNEL, slot_count, 1, 128)?;
    encoder.memory_barrier_buffers();

    let (scan_kernel, scan_threads) = if slot_count <= MAX_MOE_EXPERTS_BASE {
        (GGML_MOE_SCAN_M64_KERNEL, 256)
    } else {
        (GGML_MOE_SCAN_M64_E512_KERNEL, 512)
    };
    encoder.bind(0, &ws.expert_counts);
    encoder.bind(1, &ws.expert_offsets);
    encoder.bind(2, &ws.tiles_64);
    encoder.bind(3, &ws.indirect_args);
    encoder.set_bytes(4, plan_params.as_bytes());
    encoder.dispatch_threadgroups(scan_kernel, 1, 1, scan_threads)?;
    encoder.memory_barrier_buffers();

    encoder.bind(0, topk_ids_buf);
    encoder.bind(1, &ws.topk_weights);
    encoder.bind(2, &ws.expert_offsets);
    encoder.bind(3, &ws.grouped_tokens);
    encoder.bind(4, &ws.grouped_weights);
    encoder.bind(5, &ws.assign_to_grouped);
    encoder.set_bytes(6, plan_params.as_bytes());
    encoder.dispatch_threadgroups(MOE_PLACE_TOKENS_KERNEL, slot_count, 1, 32)?;
    encoder.memory_barrier_buffers();

    encode_ggml_moe_single_grouped_stages(
        encoder,
        x,
        up,
        down,
        ws,
        &validated,
        num_tokens,
        wave_assign,
        hidden_size,
        use_tensor,
    )
}

/// Encode one partial wave of 2-matrix GGML Grouped MoE without running final combine.
/// Routes additively to Apple10+ Metal 4 `matmul2d` when `encoder.supports_ggml_moe_tensor()` is true.
#[allow(clippy::too_many_arguments)]
pub fn encode_ggml_moe_single_grouped_hmma_wave(
    encoder: &Encoder<'_>,
    topk_ids_buf: &Buffer,
    x: &Buffer,
    up: GgmlMoeWeightSlice<'_>,
    down: GgmlMoeWeightSlice<'_>,
    ws: &MoeGroupedWorkspace,
    num_tokens: usize,
    slot_count: usize,
    top_k: usize,
    wave_assign: usize,
    hidden_size: usize,
    intermediate_size: usize,
    activation: MoeActivationKind,
) -> Result<(), GpuError> {
    encode_ggml_moe_single_grouped_hmma_wave_inner(
        encoder,
        topk_ids_buf,
        x,
        up,
        down,
        ws,
        num_tokens,
        slot_count,
        top_k,
        wave_assign,
        hidden_size,
        intermediate_size,
        activation,
        encoder.supports_ggml_moe_tensor(),
    )
}

/// Encode one partial wave of 2-matrix GGML Grouped HMMA MoE strictly using Metal 3.1 kernels.
#[allow(clippy::too_many_arguments)]
pub fn encode_ggml_moe_single_grouped_hmma_metal3_wave(
    encoder: &Encoder<'_>,
    topk_ids_buf: &Buffer,
    x: &Buffer,
    up: GgmlMoeWeightSlice<'_>,
    down: GgmlMoeWeightSlice<'_>,
    ws: &MoeGroupedWorkspace,
    num_tokens: usize,
    slot_count: usize,
    top_k: usize,
    wave_assign: usize,
    hidden_size: usize,
    intermediate_size: usize,
    activation: MoeActivationKind,
) -> Result<(), GpuError> {
    encode_ggml_moe_single_grouped_hmma_wave_inner(
        encoder,
        topk_ids_buf,
        x,
        up,
        down,
        ws,
        num_tokens,
        slot_count,
        top_k,
        wave_assign,
        hidden_size,
        intermediate_size,
        activation,
        false,
    )
}

/// Encode one partial wave of 2-matrix GGML MoE (`indirect_gemv_wave` for `num_tokens <= 16`,
/// `grouped_hmma_wave` for `num_tokens > 16`) without running final combine.
#[allow(clippy::too_many_arguments)]
pub fn encode_ggml_moe_single_wave(
    encoder: &Encoder<'_>,
    topk_ids_buf: &Buffer,
    x: &Buffer,
    up: GgmlMoeWeightSlice<'_>,
    down: GgmlMoeWeightSlice<'_>,
    ws: &MoeGroupedWorkspace,
    num_tokens: usize,
    slot_count: usize,
    top_k: usize,
    wave_assign: usize,
    hidden_size: usize,
    intermediate_size: usize,
    activation: MoeActivationKind,
) -> Result<(), GpuError> {
    if num_tokens <= MAX_MOE_INDIRECT_GEMV_TOKENS {
        encode_ggml_moe_single_indirect_gemv_wave(
            encoder,
            topk_ids_buf,
            x,
            up,
            down,
            ws,
            num_tokens,
            slot_count,
            top_k,
            wave_assign,
            hidden_size,
            intermediate_size,
            activation,
        )
    } else {
        encode_ggml_moe_single_grouped_hmma_wave(
            encoder,
            topk_ids_buf,
            x,
            up,
            down,
            ws,
            num_tokens,
            slot_count,
            top_k,
            wave_assign,
            hidden_size,
            intermediate_size,
            activation,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::nn::loop_ops::{
        encode_bf16_matmul_f32_mma, encode_loop_controller_mix, encode_loop_rms_concat,
        encode_moe_indirect_gemv, encode_moe_route_topk, encode_shortconv_batched,
        required_loop_ops_kernels, MoeScoringKind, RelPosBiasLaunch,
    };
    use crate::nn::Device;

    fn f32_to_bf16_bits(v: f32) -> u16 {
        let bits = v.to_bits();
        let lsb = (bits >> 16) & 1;
        ((bits.wrapping_add(0x7FFF + lsb)) >> 16) as u16
    }

    fn buf_f32(device: &Device, vals: &[f32]) -> Buffer {
        let mut bytes = Vec::with_capacity(vals.len() * 4);
        for &v in vals {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        device.buffer_from_bytes(&bytes).unwrap()
    }

    fn buf_u16(device: &Device, vals: &[u16]) -> Buffer {
        let mut bytes = Vec::with_capacity(vals.len() * 2);
        for &v in vals {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        device.buffer_from_bytes(&bytes).unwrap()
    }

    fn buf_u32(device: &Device, vals: &[u32]) -> Buffer {
        let mut bytes = Vec::with_capacity(vals.len() * 4);
        for &v in vals {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        device.buffer_from_bytes(&bytes).unwrap()
    }

    #[test]
    fn required_kernels_compile_and_batched_loop_controllers_match_individual() {
        let Ok(device) = Device::open(&required_loop_ops_kernels()) else {
            return;
        };
        for &rows in &[1usize, 5, 24, 48] {
            let d = 128usize;
            let rank = if rows > 32 { 48usize } else { 16usize };
            let gates = 3usize;
            let eps = 1.0e-6f32;

            let cur_host: Vec<f32> = (0..rows * d)
                .map(|i| ((i * 17 + 3) % 97) as f32 * 0.03 - 1.4)
                .collect();
            let msg_host: Vec<f32> = (0..gates * rows * d)
                .map(|i| ((i * 29 + 11) % 89) as f32 * 0.025 - 1.1)
                .collect();
            let wd_bf16: Vec<u16> = (0..gates * rank * 2 * d)
                .map(|i| f32_to_bf16_bits(((i * 13 + 7) % 67) as f32 * 0.01 - 0.33))
                .collect();
            let wf_bf16: Vec<u16> = (0..gates * d * rank)
                .map(|i| f32_to_bf16_bits(((i * 19 + 5) % 71) as f32 * 0.02 - 0.7))
                .collect();
            let wg_bf16: Vec<u16> = (0..gates * d * rank)
                .map(|i| f32_to_bf16_bits(((i * 23 + 9) % 73) as f32 * 0.02 - 0.7))
                .collect();

            let cur = buf_f32(&device, &cur_host);
            let msg = buf_f32(&device, &msg_host);
            let concat_sc = device.buffer(gates * rows * 2 * d * 4).unwrap();
            let gate_sc = device.buffer(gates * rows * rank * 4).unwrap();
            let wd = buf_u16(&device, &wd_bf16);
            let wf = buf_u16(&device, &wf_bf16);
            let wg = buf_u16(&device, &wg_bf16);
            let out_batched = device.buffer(gates * rows * d * 4).unwrap();
            let out_batched_f16 = device.buffer(gates * rows * d * 4).unwrap();
            let out_ref = device.buffer(gates * rows * d * 4).unwrap();

            let enc = device.encode().unwrap();
            encode_loop_controllers_bf16_batched(
                &enc,
                &cur,
                &msg,
                &concat_sc,
                &gate_sc,
                &wd,
                &wf,
                &wg,
                &out_batched,
                rows,
                d,
                rank,
                gates,
                true,
                eps,
            )
            .unwrap();
            encode_loop_controllers_bf16_batched_with_f16_down(
                &enc,
                &cur,
                &msg,
                &concat_sc,
                &gate_sc,
                &wd,
                &wf,
                &wg,
                &out_batched_f16,
                rows,
                d,
                rank,
                gates,
                true,
                eps,
                true,
            )
            .unwrap();

            for g in 0..gates {
                let msg_g = msg.f32_rows(g * rows, rows, d).unwrap();
                let cat_g = concat_sc.f32_rows(g * rows, rows, 2 * d).unwrap();
                let gate_g = gate_sc.f32_rows(g * rows, rows, rank).unwrap();
                let wd_g = wd
                    .byte_slice(g * rank * 2 * d * 2, rank * 2 * d * 2)
                    .unwrap();
                let wf_g = wf.byte_slice(g * d * rank * 2, d * rank * 2).unwrap();
                let wg_g = wg.byte_slice(g * d * rank * 2, d * rank * 2).unwrap();
                let out_g = out_ref.f32_rows(g * rows, rows, d).unwrap();
                encode_loop_rms_concat(&enc, &cur, &msg_g, &cat_g, rows, d, eps).unwrap();
                encode_bf16_matmul_f32_mma(&enc, rows, rank, 2 * d, &cat_g, &wd_g, &gate_g)
                    .unwrap();
                encode_loop_controller_mix(
                    &enc, &cur, &msg_g, &gate_g, &wf_g, &wg_g, &out_g, rows, d, rank, true,
                )
                .unwrap();
            }
            enc.finish().unwrap();

            let got = out_batched.read_f32().unwrap();
            let got_f16 = out_batched_f16.read_f32().unwrap();
            let exp = out_ref.read_f32().unwrap();
            let max_abs = got
                .iter()
                .zip(exp.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                max_abs <= 1.0e-5,
                "rows={rows}: batched loop controller mismatch max_abs={max_abs} (ref: individual loop_controller_mix, tol=1e-5)"
            );
            let max_abs_f16 = got_f16
                .iter()
                .zip(exp.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                max_abs_f16 <= 1.5e-2,
                "rows={rows}: batched f16a TensorOps loop controller mismatch max_abs={max_abs_f16} (ref: FP32 loop_controller_mix, tol=1.5e-2)"
            );
        }
    }

    #[test]
    fn fused_moe_combine_shortconv_matches_unfused_and_rejects_bad_lanes() {
        let Ok(device) = Device::open(&required_loop_ops_kernels()) else {
            return;
        };
        let tokens = 6usize;
        let d = 64usize;
        let inter = 64usize;
        let experts = 8usize;
        let top_k = 4usize;
        let ring_slots = 12usize;

        let x_host: Vec<f32> = (0..tokens * d)
            .map(|i| ((i * 11 + 5) % 53) as f32 * 0.04 - 1.0)
            .collect();
        let logits_host: Vec<f32> = (0..tokens * experts)
            .map(|i| ((i * 7 + 3) % 31) as f32 * 0.1 - 1.5)
            .collect();
        let w13_f32: Vec<f32> = (0..experts * 2 * inter * d)
            .map(|i| ((i * 13 + 1) % 41) as f32 * 0.01 - 0.2)
            .collect();
        let w2_f32: Vec<f32> = (0..experts * d * inter)
            .map(|i| ((i * 17 + 9) % 43) as f32 * 0.01 - 0.2)
            .collect();
        let sw_host: Vec<f32> = (0..d * 4)
            .map(|i| ((i * 5 + 2) % 19) as f32 * 0.05 - 0.45)
            .collect();
        let res_host: Vec<f32> = (0..tokens * d).map(|i| i as f32 * 0.002).collect();
        let init_ring: Vec<f32> = (0..ring_slots * d)
            .map(|i| ((i * 3 + 1) % 29) as f32 * 0.03 - 0.4)
            .collect();

        let x = buf_f32(&device, &x_host);
        let logits = buf_f32(&device, &logits_host);
        let w13 = buf_f32(&device, &w13_f32);
        let w2 = buf_f32(&device, &w2_f32);
        let sw = buf_f32(&device, &sw_host);
        let res = buf_f32(&device, &res_host);
        let ring_a0 = buf_f32(&device, &init_ring);
        let ring_a1 = buf_f32(&device, &init_ring);
        let ring_b0 = buf_f32(&device, &init_ring);
        let ring_b1 = buf_f32(&device, &init_ring);
        let moe_tmp = device.buffer(tokens * d * 4).unwrap();
        let out_unfused = device.buffer(tokens * d * 4).unwrap();
        let out_fused = device.buffer(tokens * d * 4).unwrap();
        let ws = MoeGroupedWorkspace::allocate(&device, 16, experts, top_k, d, inter).unwrap();

        let lanes_a = [
            ShortConvLaneSlice {
                row_offset: 0,
                rows: 4,
                ring_slots,
                step_offset: 5,
                ring: &ring_a0,
            },
            ShortConvLaneSlice {
                row_offset: 4,
                rows: 2,
                ring_slots,
                step_offset: 2,
                ring: &ring_a1,
            },
        ];
        let lanes_b = [
            ShortConvLaneSlice {
                row_offset: 0,
                rows: 4,
                ring_slots,
                step_offset: 5,
                ring: &ring_b0,
            },
            ShortConvLaneSlice {
                row_offset: 4,
                rows: 2,
                ring_slots,
                step_offset: 2,
                ring: &ring_b1,
            },
        ];

        // Negative control: non-covering lanes must fail immediately.
        let bad_lanes = [ShortConvLaneSlice {
            row_offset: 0,
            rows: 3,
            ring_slots,
            step_offset: 5,
            ring: &ring_b0,
        }];
        {
            let enc = device.encode().unwrap();
            let err = encode_moe_indirect_gemv_with_epilogue(
                &enc,
                &x,
                MoeExpertWeights::F32 { weight: &w13 },
                MoeExpertWeights::F32 { weight: &w2 },
                &ws,
                tokens,
                experts,
                top_k,
                d,
                inter,
                MoeActivationKind::Situ {
                    gate_softcap: 10.0,
                    up_softcap: 10.0,
                },
                MoeCombineEpilogue::FusedShortConv {
                    static_weights: &sw,
                    kernel_size: 4,
                    plain_scale: true,
                    residual: Some(&res),
                    out: &out_fused,
                    lanes: &bad_lanes,
                    tree_slots: None,
                },
            );
            assert!(err.is_err(), "must reject non-covering ShortConv lanes");
            enc.finish().unwrap();
        }

        let enc = device.encode().unwrap();
        encode_moe_route_topk(
            &enc,
            &logits,
            None,
            &ws.topk_ids,
            &ws.topk_weights,
            tokens,
            experts,
            top_k,
            MoeScoringKind::Sigmoid,
            1.0,
            true,
        )
        .unwrap();
        encode_moe_indirect_gemv(
            &enc,
            &x,
            MoeExpertWeights::F32 { weight: &w13 },
            MoeExpertWeights::F32 { weight: &w2 },
            &ws,
            &moe_tmp,
            tokens,
            MoeActivationKind::Situ {
                gate_softcap: 10.0,
                up_softcap: 10.0,
            },
        )
        .unwrap();
        encode_shortconv_batched(
            &enc,
            tokens,
            d,
            4,
            true,
            &moe_tmp,
            &sw,
            None,
            Some(&res),
            &out_unfused,
            &lanes_a,
        )
        .unwrap();

        encode_moe_indirect_gemv_with_epilogue(
            &enc,
            &x,
            MoeExpertWeights::F32 { weight: &w13 },
            MoeExpertWeights::F32 { weight: &w2 },
            &ws,
            tokens,
            experts,
            top_k,
            d,
            inter,
            MoeActivationKind::Situ {
                gate_softcap: 10.0,
                up_softcap: 10.0,
            },
            MoeCombineEpilogue::FusedShortConv {
                static_weights: &sw,
                kernel_size: 4,
                plain_scale: true,
                residual: Some(&res),
                out: &out_fused,
                lanes: &lanes_b,
                tree_slots: None,
            },
        )
        .unwrap();
        enc.finish().unwrap();

        let got = out_fused.read_f32().unwrap();
        let exp = out_unfused.read_f32().unwrap();
        for i in 0..got.len() {
            assert!(
                (got[i] - exp[i]).abs() <= 1.0e-5,
                "out[{i}] mismatch: got={} exp={} (tol=1e-5)",
                got[i],
                exp[i]
            );
        }
        assert_eq!(ring_a0.read_f32().unwrap(), ring_b0.read_f32().unwrap());
    }

    #[test]
    fn int8_paged_relpos_and_tree_attention_match_fp32_reference() {
        let Ok(device) = Device::open(&required_loop_ops_kernels()) else {
            return;
        };
        let q_heads = 6usize;
        let kv_heads = 2usize;
        let hd = 128usize;
        let rel_dim = 16usize;
        let rel_ext = 64usize;
        let hist_len = 40usize;
        let tree_rows = 4usize; // Node 0 (root d=0), Node 1 (child of 0, d=1), Node 2 (child of 1, d=2), Node 3 (alt child of 0, d=1)
        let total_rows = hist_len + tree_rows;

        let layout_i8 = KvPoolLayout::new(KvFormat::Int8, 1, 32, kv_heads, hd).unwrap();
        let layout_f32 = KvPoolLayout::new(KvFormat::Fp32, 1, 32, kv_heads, hd).unwrap();
        let max_pages = total_rows.div_ceil(32);

        let pool_i8 = device.buffer(max_pages * layout_i8.slot_bytes()).unwrap();
        let pool_f32 = device.buffer(max_pages * layout_f32.slot_bytes()).unwrap();
        let pt_vec: Vec<u32> = (0..max_pages as u32).collect();
        let pt = buf_u32(&device, &pt_vec);

        let k_all: Vec<f32> = (0..total_rows * kv_heads * hd)
            .map(|i| ((i * 19 + 3) % 83) as f32 * 0.03 - 1.2)
            .collect();
        let v_all: Vec<f32> = (0..total_rows * kv_heads * hd)
            .map(|i| ((i * 23 + 7) % 89) as f32 * 0.03 - 1.3)
            .collect();
        let q_tree: Vec<f32> = (0..tree_rows * q_heads * hd)
            .map(|i| ((i * 17 + 11) % 79) as f32 * 0.03 - 1.1)
            .collect();
        let rq_tree: Vec<f32> = (0..tree_rows * q_heads * rel_dim)
            .map(|i| ((i * 13 + 5) % 61) as f32 * 0.02 - 0.6)
            .collect();
        let rproj: Vec<f32> = (0..rel_dim * rel_ext)
            .map(|i| ((i * 7 + 1) % 53) as f32 * 0.01 - 0.25)
            .collect();

        let k_buf = buf_f32(&device, &k_all);
        let v_buf = buf_f32(&device, &v_all);
        let q_buf = buf_f32(&device, &q_tree);
        let rq_buf = buf_f32(&device, &rq_tree);
        let rp_buf = buf_f32(&device, &rproj);
        let out_i8 = device.buffer(tree_rows * q_heads * hd * 4).unwrap();
        let out_f32 = device.buffer(tree_rows * q_heads * hd * 4).unwrap();
        let pv = device.buffer(tree_rows * 16 * q_heads * hd * 4).unwrap();
        let pml = device.buffer(tree_rows * 16 * q_heads * 2 * 4).unwrap();

        let mut tm_u32 = vec![0u32; 64];
        for (i, (depth, mask)) in [(0u32, 0b0001u32), (1, 0b0011), (2, 0b0111), (1, 0b1001)]
            .into_iter()
            .enumerate()
        {
            tm_u32[i * 2] = depth;
            tm_u32[i * 2 + 1] = mask;
        }
        let tm_buf = buf_u32(&device, &tm_u32);

        let prep_lane = [RelPosPagedLaneSlice {
            row_offset: 0,
            rows: total_rows,
            start_pos: 0,
            window_size: None,
            page_table: &pt,
            max_pages,
        }];
        let attn_lane = [RelPosPagedLaneSlice {
            row_offset: 0,
            rows: tree_rows,
            start_pos: hist_len,
            window_size: None,
            page_table: &pt,
            max_pages,
        }];
        let scratch = RelPosAttnSplitScratch {
            partial_v: &pv,
            partial_ml: &pml,
            max_slots_per_head: tree_rows * 16,
        };

        let enc = device.encode().unwrap();
        encode_kv_prep_paged_batched_fmt(
            &enc, &k_buf, &v_buf, &pool_i8, layout_i8, 0, total_rows, 50.0, 1.0e-6, &prep_lane,
        )
        .unwrap();
        encode_kv_prep_paged_batched_fmt(
            &enc, &k_buf, &v_buf, &pool_f32, layout_f32, 0, total_rows, 50.0, 1.0e-6, &prep_lane,
        )
        .unwrap();

        for (layout, pool, out) in [
            (layout_i8, &pool_i8, &out_i8),
            (layout_f32, &pool_f32, &out_f32),
        ] {
            let cfg = RelPosPagedAttentionLaunch {
                num_queries: tree_rows,
                num_q_heads: q_heads,
                num_kv_heads: kv_heads,
                head_dim: hd,
                start_pos: hist_len,
                window_size: None,
                layout,
                attn_layer: 0,
                pool,
                page_table: &pt,
                max_pages,
                q: &q_buf,
                f32_batch_kv: None,
                qk_clip: Some((50.0, None, false)),
                value_rms_norm_eps: None,
                rel_pos: Some(RelPosBiasLaunch {
                    r_queries: &rq_buf,
                    rel_proj: &rp_buf,
                    rel_dim,
                    rel_extent: rel_ext,
                    clip_threshold: Some(50.0),
                    clip_scale: None,
                }),
                sinks: None,
                attn_gate: None,
                log_scale: None,
                out,
            };
            encode_relpos_paged_attention_split_batched_fmt(
                &enc,
                cfg,
                &attn_lane,
                scratch,
                Some(&tm_buf),
            )
            .unwrap();
        }
        enc.finish().unwrap();

        let got_i8 = out_i8.read_f32().unwrap();
        let got_f32 = out_f32.read_f32().unwrap();
        let max_diff = got_i8
            .iter()
            .zip(got_f32.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_diff <= 0.02,
            "Int8 vs Fp32 paged tree RelPos attention max_diff={max_diff} exceeds tol=0.02"
        );
    }

    #[test]
    fn shortconv_compact_tree_compacts_non_contiguous_branch() {
        let Ok(device) = Device::open(&required_loop_ops_kernels()) else {
            return;
        };
        let kv_rings = 2usize;
        let kv_ch = 8usize;
        let d_rings = 2usize;
        let d_ch = 16usize;
        let slots = 10usize;
        let base_step = 8usize; // wraps around slots=10!

        let total_floats = kv_rings * slots * kv_ch + d_rings * slots * d_ch;
        let init: Vec<f32> = (0..total_floats).map(|i| (i + 1) as f32).collect();
        let arena = buf_f32(&device, &init);

        let accepted = [0usize, 3, 5]; // slot (8+3)%10=1 -> (8+1)%10=9, slot (8+5)%10=3 -> (8+2)%10=0
        let enc = device.encode().unwrap();
        encode_shortconv_compact_tree(
            &enc, &arena, kv_rings, kv_ch, d_rings, d_ch, slots, base_step, &accepted,
        )
        .unwrap();
        enc.finish().unwrap();

        let after = arena.read_f32().unwrap();
        // Verify ring 0 (kv) and ring 3 (d):
        for c in 0..kv_ch {
            assert_eq!(after[9 * kv_ch + c], init[kv_ch + c]);
            assert_eq!(after[c], init[3 * kv_ch + c]);
        }
        let d_base = kv_rings * slots * kv_ch + slots * d_ch;
        for c in 0..d_ch {
            assert_eq!(after[d_base + 9 * d_ch + c], init[d_base + d_ch + c]);
            assert_eq!(after[d_base + c], init[d_base + 3 * d_ch + c]);
        }
    }

    #[test]
    fn q4_sg2_tensor_m64_and_m128_match_grouped_gemm_reference() {
        let Ok(device) = Device::open(&required_loop_ops_kernels()) else {
            return;
        };
        if !device.supports_moe_tensor_gemm() {
            return;
        }
        let d = 128usize;
        let inter = 128usize;
        let experts = 4usize;
        let top_k = 2usize;

        let pack_q4 = |rows: usize, cols: usize, seed: usize| -> (Buffer, Buffer, Buffer) {
            let groups = cols / 64;
            let mut packed = vec![0u32; rows * groups * 8];
            let mut scales = vec![0u16; rows * groups];
            let mut biases = vec![0u16; rows * groups];
            for r in 0..rows {
                for g in 0..groups {
                    scales[r * groups + g] = f32_to_bf16_bits(0.02);
                    biases[r * groups + g] = f32_to_bf16_bits(-0.15);
                    for w in 0..8 {
                        let mut word = 0u32;
                        for n in 0..8 {
                            let nib = ((r * 13 + g * 7 + w * 3 + n + seed) % 16) as u32;
                            word |= nib << (n * 4);
                        }
                        packed[(r * groups + g) * 8 + w] = word;
                    }
                }
            }
            (
                buf_u32(&device, &packed),
                buf_u16(&device, &scales),
                buf_u16(&device, &biases),
            )
        };

        let (w13_p, w13_s, w13_b) = pack_q4(experts * 2 * inter, d, 3);
        let (w2_p, w2_s, w2_b) = pack_q4(experts * d, inter, 11);

        for &tokens in &[96usize, 160] {
            let x_host: Vec<f32> = (0..tokens * d)
                .map(|i| ((i * 17 + 5) % 67) as f32 * 0.03 - 1.0)
                .collect();
            // Skew routing so expert 0 receives > 64 tokens (`m128`), expert 1 receives 33..64 (`m64`),
            // expert 2 receives 17..32 (`m32`), and expert 3 receives <= 16 (`m16`).
            let mut logits_host = vec![-2.0f32; tokens * experts];
            for t in 0..tokens {
                logits_host[t * experts] = 4.0;
                let second = if t < 44 {
                    1
                } else if t < 68 {
                    2
                } else if t < 78 {
                    3
                } else {
                    1
                };
                logits_host[t * experts + second] = 3.0;
            }
            let x = buf_f32(&device, &x_host);
            let logits = buf_f32(&device, &logits_host);
            let ws_ref =
                MoeGroupedWorkspace::allocate(&device, tokens, experts, top_k, d, inter).unwrap();
            let ws_ten =
                MoeGroupedWorkspace::allocate(&device, tokens, experts, top_k, d, inter).unwrap();
            let scratch =
                MoeTensorPrefillScratch::allocate_with_inter(&device, tokens, top_k, d, inter)
                    .unwrap();
            let out_ref = device.buffer(tokens * d * 4).unwrap();
            let out_ten = device.buffer(tokens * d * 4).unwrap();
            let act = MoeActivationKind::Situ {
                gate_softcap: 12.0,
                up_softcap: 12.0,
            };

            let enc = device.encode().unwrap();
            for ws in [&ws_ref, &ws_ten] {
                encode_moe_route_topk(
                    &enc,
                    &logits,
                    None,
                    &ws.topk_ids,
                    &ws.topk_weights,
                    tokens,
                    experts,
                    top_k,
                    MoeScoringKind::Sigmoid,
                    1.0,
                    true,
                )
                .unwrap();
            }
            encode_moe_bucketed_gemm_with_epilogue(
                &enc,
                &x,
                MoeExpertWeights::Affine {
                    bits: 4,
                    packed: &w13_p,
                    scales: &w13_s,
                    biases: &w13_b,
                },
                MoeExpertWeights::Affine {
                    bits: 4,
                    packed: &w2_p,
                    scales: &w2_s,
                    biases: &w2_b,
                },
                &ws_ref,
                tokens,
                experts,
                top_k,
                d,
                inter,
                act,
                MoeCombineEpilogue::PlainOut(&out_ref),
            )
            .unwrap();
            encode_moe_bucketed_gemm_tensor_with_epilogue(
                &enc,
                &x,
                MoeExpertWeights::Affine {
                    bits: 4,
                    packed: &w13_p,
                    scales: &w13_s,
                    biases: &w13_b,
                },
                MoeExpertWeights::Affine {
                    bits: 4,
                    packed: &w2_p,
                    scales: &w2_s,
                    biases: &w2_b,
                },
                &ws_ten,
                &scratch,
                tokens,
                experts,
                top_k,
                d,
                inter,
                act,
                MoeCombineEpilogue::PlainOut(&out_ten),
            )
            .unwrap();
            enc.finish().unwrap();

            let got = out_ten.read_f32().unwrap();
            let exp = out_ref.read_f32().unwrap();
            let max_diff = got
                .iter()
                .zip(exp.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                max_diff <= 0.02,
                "tokens={tokens}: q4_sg2_tensor m64/m128 mismatch max_diff={max_diff} (ref: half8x8 grouped GEMM, tol=0.02)"
            );
        }
    }

    #[test]
    fn q4_indirect_mma_r8_matches_bucketed_gemm_across_tok_counts_and_negative_control() {
        let Ok(device) = Device::open(&required_loop_ops_kernels()) else {
            return;
        };
        let d = 128usize;
        let inter = 128usize;
        let experts = 4usize;
        let top_k = 2usize;

        let pack_q4 = |rows: usize, cols: usize, seed: usize| -> (Buffer, Buffer, Buffer) {
            let groups = cols / 64;
            let mut packed = vec![0u32; rows * groups * 8];
            let mut scales = vec![0u16; rows * groups];
            let mut biases = vec![0u16; rows * groups];
            for r in 0..rows {
                for g in 0..groups {
                    scales[r * groups + g] = f32_to_bf16_bits(0.025);
                    biases[r * groups + g] = f32_to_bf16_bits(-0.18);
                    for w in 0..8 {
                        let mut word = 0u32;
                        for n in 0..8 {
                            let nib = ((r * 11 + g * 5 + w * 3 + n + seed) % 16) as u32;
                            word |= nib << (n * 4);
                        }
                        packed[(r * groups + g) * 8 + w] = word;
                    }
                }
            }
            (
                buf_u32(&device, &packed),
                buf_u16(&device, &scales),
                buf_u16(&device, &biases),
            )
        };

        let (w13_p, w13_s, w13_b) = pack_q4(experts * 2 * inter, d, 7);
        let (w2_p, w2_s, w2_b) = pack_q4(experts * d, inter, 19);

        for &tokens in &[1usize, 2, 5, 8, 12] {
            let x_host: Vec<f32> = (0..tokens * d)
                .map(|i| ((i * 19 + 3) % 71) as f32 * 0.03 - 1.05)
                .collect();
            // Exercise `tok_cnt == 1`, `tok_cnt == 2`, and `tok_cnt >= 3` simultaneously on `tokens == 8`:
            // expert 0 gets all `tokens` (`8`), expert 1 gets `2`, expert 2 gets `1`, expert 3 gets rest.
            let mut logits_host = vec![-3.0f32; tokens * experts];
            for t in 0..tokens {
                logits_host[t * experts] = 5.0;
                let second = match t {
                    0 | 1 => 1,
                    2 => 2,
                    _ => 3,
                };
                logits_host[t * experts + second] = 4.0;
            }
            let x = buf_f32(&device, &x_host);
            let logits = buf_f32(&device, &logits_host);
            let ws_gemv =
                MoeGroupedWorkspace::allocate(&device, tokens, experts, top_k, d, inter).unwrap();
            let ws_ref =
                MoeGroupedWorkspace::allocate(&device, tokens, experts, top_k, d, inter).unwrap();
            let out_gemv = device.buffer(tokens * d * 4).unwrap();
            let out_ref = device.buffer(tokens * d * 4).unwrap();
            let act = MoeActivationKind::Situ {
                gate_softcap: 12.0,
                up_softcap: 12.0,
            };

            let enc = device.encode().unwrap();
            for ws in [&ws_gemv, &ws_ref] {
                encode_moe_route_topk(
                    &enc,
                    &logits,
                    None,
                    &ws.topk_ids,
                    &ws.topk_weights,
                    tokens,
                    experts,
                    top_k,
                    MoeScoringKind::Sigmoid,
                    1.0,
                    true,
                )
                .unwrap();
            }
            encode_moe_indirect_gemv_with_epilogue(
                &enc,
                &x,
                MoeExpertWeights::Affine {
                    bits: 4,
                    packed: &w13_p,
                    scales: &w13_s,
                    biases: &w13_b,
                },
                MoeExpertWeights::Affine {
                    bits: 4,
                    packed: &w2_p,
                    scales: &w2_s,
                    biases: &w2_b,
                },
                &ws_gemv,
                tokens,
                experts,
                top_k,
                d,
                inter,
                act,
                MoeCombineEpilogue::PlainOut(&out_gemv),
            )
            .unwrap();
            encode_moe_bucketed_gemm_with_epilogue(
                &enc,
                &x,
                MoeExpertWeights::Affine {
                    bits: 4,
                    packed: &w13_p,
                    scales: &w13_s,
                    biases: &w13_b,
                },
                MoeExpertWeights::Affine {
                    bits: 4,
                    packed: &w2_p,
                    scales: &w2_s,
                    biases: &w2_b,
                },
                &ws_ref,
                tokens,
                experts,
                top_k,
                d,
                inter,
                act,
                MoeCombineEpilogue::PlainOut(&out_ref),
            )
            .unwrap();
            enc.finish().unwrap();

            let got = out_gemv.read_f32().unwrap();
            let exp = out_ref.read_f32().unwrap();
            let max_diff = got
                .iter()
                .zip(exp.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                max_diff <= 0.02,
                "tokens={tokens}: q4_indirect_mma_r8/c2_r16 mismatch max_diff={max_diff} (ref: half8x8 grouped GEMM, tol=0.02)"
            );
            // Negative control: perturbing an output element must fail tolerance.
            assert!((got[0] + 0.05 - exp[0]).abs() > 0.02);
        }
    }

    #[test]
    #[ignore = "hardware benchmark sweep on Apple M5 Max"]
    fn bench_q4_fp16_m128_cutoff_sweep_m5_max() {
        use super::super::loop_ops::{encode_moe_route_topk, required_loop_ops_kernels};
        let kernels = required_loop_ops_kernels();
        let device = Device::open(&kernels).unwrap();
        if !device.supports_moe_tensor_gemm() {
            return;
        }
        let d = 2304usize;
        let inter = 1024usize;
        let experts = 128usize;
        let top_k = 8usize;
        let max_t = 1088usize;
        let w13_p = device.buffer(experts * 2 * inter * (d / 8) * 4).unwrap();
        let w13_s = device.buffer(experts * 2 * inter * (d / 64) * 2).unwrap();
        let w13_b = device.buffer(experts * 2 * inter * (d / 64) * 2).unwrap();
        let w2_p = device.buffer(experts * d * (inter / 8) * 4).unwrap();
        let w2_s = device.buffer(experts * d * (inter / 64) * 2).unwrap();
        let w2_b = device.buffer(experts * d * (inter / 64) * 2).unwrap();
        let x = device.buffer(max_t * d * 4).unwrap();
        let xh = device.buffer((max_t + 128) * d * 2).unwrap();
        let out = device.buffer(max_t * d * 4).unwrap();
        let logits_vec: Vec<f32> = (0..max_t * experts)
            .map(|i| (((i.wrapping_mul(2_654_435_761)) >> 16) & 0xFFFF) as f32 / 32768.0 - 1.0)
            .collect();
        let logits = buf_f32(&device, &logits_vec);
        let ws = MoeGroupedWorkspace::allocate(&device, max_t, experts, top_k, d, inter).unwrap();
        let scratch =
            MoeTensorPrefillScratch::allocate_with_inter(&device, max_t, top_k, d, inter).unwrap();
        let act = MoeActivationKind::Situ {
            gate_softcap: 12.0,
            up_softcap: 12.0,
        };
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
        for &tokens in &[733usize, 1055, 1088] {
            let enc = device.encode().unwrap();
            encode_moe_route_topk(
                &enc,
                &logits,
                None,
                &ws.topk_ids,
                &ws.topk_weights,
                tokens,
                experts,
                top_k,
                MoeScoringKind::Sigmoid,
                1.0,
                true,
            )
            .unwrap();
            enc.finish().unwrap();
            for &cut in &[64u32, 88, u32::MAX] {
                for _ in 0..2 {
                    let enc = device.encode_plain().unwrap();
                    for _ in 0..16 {
                        encode_moe_bucketed_gemm_tensor_inner(
                            &enc,
                            &x,
                            Some(&xh),
                            MoeW13Weights::Interleaved(w13),
                            w2,
                            &ws,
                            &scratch,
                            tokens,
                            experts,
                            top_k,
                            d,
                            inter,
                            act,
                            MoeCombineEpilogue::PlainOut(&out),
                            Some(cut),
                        )
                        .unwrap();
                    }
                    enc.finish().unwrap();
                }
                let enc = device.encode_plain().unwrap();
                for _ in 0..48 {
                    encode_moe_bucketed_gemm_tensor_inner(
                        &enc,
                        &x,
                        Some(&xh),
                        MoeW13Weights::Interleaved(w13),
                        w2,
                        &ws,
                        &scratch,
                        tokens,
                        experts,
                        top_k,
                        d,
                        inter,
                        act,
                        MoeCombineEpilogue::PlainOut(&out),
                        Some(cut),
                    )
                    .unwrap();
                }
                let t = enc.finish_timed().unwrap();
                let ms = (t.gpu_end_seconds - t.gpu_start_seconds) * 1000.0;
                eprintln!("[SWEEP T={tokens:4} x 48L] m128_cut={cut:10} -> {ms:6.2} ms");
            }
        }
    }

    #[test]
    fn moe_512_experts_router_and_clamped_swiglu_gemv_gemm_tensor_parity() {
        use super::super::loop_ops::{
            encode_moe_bucketed_gemm, encode_moe_indirect_gemv, encode_moe_route_topk,
            required_loop_ops_kernels, MOE_E512_KERNELS,
        };

        let kernels = required_loop_ops_kernels();
        for &k in MOE_E512_KERNELS {
            assert!(
                kernels.contains(&k),
                "required_loop_ops_kernels missing {k}"
            );
        }
        let Ok(device) = Device::open(&kernels) else {
            return;
        };

        let num_experts = 512usize;
        let top_k = 16usize;
        let d = 64usize;
        let inter = 64usize;
        let limit = 10.0f32;
        let route_scale = 3.998f32;
        let clamped_act = MoeActivationKind::ClampedSwiGlu { limit };

        // Error-path validation for invalid ClampedSwiGlu limits and >512 experts.
        assert!(MoeActivationKind::ClampedSwiGlu { limit: 0.0 }
            .as_raw()
            .is_err());
        assert!(MoeActivationKind::ClampedSwiGlu { limit: -2.0 }
            .as_raw()
            .is_err());
        assert!(MoeActivationKind::ClampedSwiGlu { limit: f32::NAN }
            .as_raw()
            .is_err());
        assert!(MoeGroupedWorkspace::allocate(&device, 4, 513, 16, d, inter).is_err());

        // Helper: deterministic PRNG and FP16 conversion for exact Q4G64 dequant reference.
        let mut rng = 0x1234_5678_9ABC_DEF0u64;
        let mut next_f32 = |scale: f32| -> f32 {
            rng ^= rng >> 12;
            rng ^= rng << 25;
            rng ^= rng >> 27;
            let u = rng.wrapping_mul(0x2545_F491_4F6C_DD1D);
            let unit = ((u >> 40) as f32) / ((1u32 << 24) as f32);
            (unit * 2.0 - 1.0) * scale
        };
        let bf16_to_f32 = |bits: u16| -> f32 { f32::from_bits(u32::from(bits) << 16) };
        let f32_to_bf16 = |val: f32| -> u16 {
            let bits = val.to_bits();
            let rounding = 0x7FFF + ((bits >> 16) & 1);
            (bits.wrapping_add(rounding) >> 16) as u16
        };

        // Build deterministic Q4G64 weights (BF16 scales/biases) for all 512 experts with large scale on w13
        // so silu(gate) > 10.0 and |up| > 10.0 trigger ClampedSwiGlu on every token!
        let make_q4_weights = |out_f: usize, in_f: usize, scale_amp: f32, seed_xor: u64| {
            let groups = in_f / 64;
            let total_rows = num_experts * out_f;
            let mut packed = vec![0u32; total_rows * groups * 8];
            let mut scales_u16 = vec![0u16; total_rows * groups];
            let mut biases_u16 = vec![0u16; total_rows * groups];
            let mut dequant = vec![0.0f64; total_rows * in_f];
            let mut st = seed_xor ^ 0xA5A5_5A5A_1357_2468u64;
            for r in 0..total_rows {
                for g in 0..groups {
                    st = st.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
                    let sc_raw = scale_amp * (0.5 + (((st >> 32) & 0xFF) as f32) / 255.0);
                    let sc_b = f32_to_bf16(sc_raw);
                    let bi_b = f32_to_bf16(-7.5 * sc_raw);
                    scales_u16[r * groups + g] = sc_b;
                    biases_u16[r * groups + g] = bi_b;
                    let sc = f64::from(bf16_to_f32(sc_b));
                    let bi = f64::from(bf16_to_f32(bi_b));
                    for w in 0..8 {
                        st = st.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
                        let word = (st >> 16) as u32;
                        packed[(r * groups + g) * 8 + w] = word;
                        for n in 0..8 {
                            let q = ((word >> (n * 4)) & 0xF) as f64;
                            dequant[r * in_f + g * 64 + w * 8 + n] = q * sc + bi;
                        }
                    }
                }
            }
            let p_bytes: Vec<u8> = packed.iter().flat_map(|w| w.to_le_bytes()).collect();
            let s_bytes: Vec<u8> = scales_u16.iter().flat_map(|w| w.to_le_bytes()).collect();
            let b_bytes: Vec<u8> = biases_u16.iter().flat_map(|w| w.to_le_bytes()).collect();
            let mut bp = device.buffer(p_bytes.len()).unwrap();
            let mut bs = device.buffer(s_bytes.len()).unwrap();
            let mut bb = device.buffer(b_bytes.len()).unwrap();
            bp.write_bytes(&p_bytes).unwrap();
            bs.write_bytes(&s_bytes).unwrap();
            bb.write_bytes(&b_bytes).unwrap();
            (bp, bs, bb, dequant)
        };

        // Large w13 scale (0.35) pushes dot products past +-25 so clamping at 10.0 is heavily active.
        let (w13_p, w13_s, w13_b, w13_ref) = make_q4_weights(2 * inter, d, 0.35, 0x11);
        let (w2_p, w2_s, w2_b, w2_ref) = make_q4_weights(d, inter, 0.04, 0x22);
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

        let max_t = 140usize; // exercises > 128 (3-pass hist + scan_4b_e512 + place) and <= 128 (plan_4b_small_e512)
        let ws =
            MoeGroupedWorkspace::allocate(&device, max_t, num_experts, top_k, d, inter).unwrap();
        let scratch =
            MoeTensorPrefillScratch::allocate_with_inter(&device, max_t, top_k, d, inter).unwrap();

        let bias_host: Vec<f32> = (0..num_experts).map(|_| next_f32(0.15)).collect();
        let bias_buf = buf_f32(&device, &bias_host);

        // FP64 reference router + MoE forward (supports clamped and unclamped SwiGLU).
        let cpu_route_and_moe = |x_host: &[f32],
                                 logits_host: &[f32],
                                 tokens: usize,
                                 scoring: MoeScoringKind,
                                 clamp_lim: Option<f64>|
         -> (Vec<u32>, Vec<f32>, Vec<f32>) {
            let mut ids = Vec::with_capacity(tokens * top_k);
            let mut wts = Vec::with_capacity(tokens * top_k);
            let mut out = vec![0.0f32; tokens * d];
            for tok in 0..tokens {
                let row = &logits_host[tok * num_experts..(tok + 1) * num_experts];
                let probs: Vec<f64> = match scoring {
                    MoeScoringKind::Sigmoid => row
                        .iter()
                        .map(|&z| 1.0 / (1.0 + (-f64::from(z)).exp()))
                        .collect(),
                    MoeScoringKind::Softmax => {
                        let m = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                        let exps: Vec<f64> =
                            row.iter().map(|&z| (f64::from(z - m)).exp()).collect();
                        let s: f64 = exps.iter().sum();
                        exps.into_iter().map(|e| e / s).collect()
                    }
                };
                let mut pairs: Vec<(usize, f64, f64)> = probs
                    .iter()
                    .enumerate()
                    .map(|(e, &p)| (e, p + f64::from(bias_host[e]), p))
                    .collect();
                pairs.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
                let chosen = &pairs[..top_k];
                let wsum: f64 = chosen.iter().map(|c| c.2).sum();
                let sc = f64::from(route_scale) / wsum.max(1e-20);

                let mut tok_acc = vec![0.0f64; d];
                for &(eid, _, pr) in chosen {
                    let wt = pr * sc;
                    ids.push(eid as u32);
                    wts.push(wt as f32);
                    let mut h = vec![0.0f64; inter];
                    for (c, hc) in h.iter_mut().enumerate() {
                        let rg = (eid * 2 * inter + 2 * c) * d;
                        let ru = rg + d;
                        let mut g_acc = 0.0f64;
                        let mut u_acc = 0.0f64;
                        for k in 0..d {
                            let xv = f64::from(x_host[tok * d + k]);
                            g_acc += xv * w13_ref[rg + k];
                            u_acc += xv * w13_ref[ru + k];
                        }
                        let silu = g_acc / (1.0 + (-g_acc).exp());
                        *hc = match clamp_lim {
                            Some(lim) => silu.min(lim) * u_acc.clamp(-lim, lim),
                            None => silu * u_acc,
                        };
                    }
                    for (col, acc_col) in tok_acc.iter_mut().enumerate() {
                        let r2 = (eid * d + col) * inter;
                        let mut acc = 0.0f64;
                        for (k, &hk) in h.iter().enumerate() {
                            acc += hk * w2_ref[r2 + k];
                        }
                        *acc_col += acc * wt;
                    }
                }
                for col in 0..d {
                    out[tok * d + col] = tok_acc[col] as f32;
                }
            }
            (ids, wts, out)
        };

        // 1. Router exact parity on E=512, top_k=16 (Sigmoid + Softmax, including explicit ties > 256).
        for scoring in [MoeScoringKind::Sigmoid, MoeScoringKind::Softmax] {
            let t_r = 5usize;
            let mut logits_host: Vec<f32> = (0..t_r * num_experts).map(|_| next_f32(2.5)).collect();
            // Inject explicit tie among high expert IDs (300, 412, 511) on token 0 to check deterministic tie-break.
            logits_host[300] = 9.0;
            logits_host[412] = 9.0;
            logits_host[511] = 9.0;
            let logits_buf = buf_f32(&device, &logits_host);
            let enc = device.encode().unwrap();
            encode_moe_route_topk(
                &enc,
                &logits_buf,
                Some(&bias_buf),
                &ws.topk_ids,
                &ws.topk_weights,
                t_r,
                num_experts,
                top_k,
                scoring,
                route_scale,
                true,
            )
            .unwrap();
            enc.finish().unwrap();

            let (exp_ids, exp_wts, _) =
                cpu_route_and_moe(&vec![0.0; t_r * d], &logits_host, t_r, scoring, Some(10.0));
            let got_ids = ws.topk_ids.read_u32().unwrap();
            let got_wts = ws.topk_weights.read_f32().unwrap();
            assert_eq!(
                &got_ids[..t_r * top_k],
                &exp_ids[..],
                "512-expert router topk_ids mismatch ({scoring:?})"
            );
            let max_w_diff = got_wts[..t_r * top_k]
                .iter()
                .zip(exp_wts.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                max_w_diff < 1e-5,
                "512-expert router weights mismatch max_diff={max_w_diff} ({scoring:?})"
            );
            // Verify high experts (> 256) were genuinely selected.
            assert!(
                exp_ids.iter().any(|&e| e >= 256),
                "test fixture must select experts >= 256"
            );
        }

        let check_parity = |got: &[f32],
                            reference: &[f32],
                            max_rel_l2: f64,
                            min_cos: f64,
                            label: &str| {
            let mut dot = 0.0f64;
            let mut na = 0.0f64;
            let mut nb = 0.0f64;
            let mut err_sq = 0.0f64;
            let mut max_abs = 0.0f64;
            for (&a, &b) in got.iter().zip(reference.iter()) {
                let af = f64::from(a);
                let bf = f64::from(b);
                dot += af * bf;
                na += af * af;
                nb += bf * bf;
                let diff = (af - bf).abs();
                err_sq += diff * diff;
                max_abs = max_abs.max(diff);
            }
            let cos = dot / (na.sqrt() * nb.sqrt());
            let rel_l2 = err_sq.sqrt() / nb.sqrt().max(1e-12);
            assert!(
                    rel_l2 <= max_rel_l2 && cos >= min_cos,
                    "{label}: rel_l2={rel_l2:.6} max_abs={max_abs:.6} cos={cos:.6} (max_rel_l2={max_rel_l2}, min_cos={min_cos})"
                );
        };

        // 2. Decode/small-batch GEMV (M = 1, 5, 13): both fused router+plan_e512 and separate plan_e512.
        for &tokens in &[1usize, 5usize, 13usize] {
            let x_host: Vec<f32> = (0..tokens * d).map(|_| next_f32(3.0)).collect();
            let logits_host: Vec<f32> = (0..tokens * num_experts).map(|_| next_f32(2.0)).collect();
            let x_buf = buf_f32(&device, &x_host);
            let logits_buf = buf_f32(&device, &logits_host);
            let (_, _, ref_clamped) = cpu_route_and_moe(
                &x_host,
                &logits_host,
                tokens,
                MoeScoringKind::Sigmoid,
                Some(f64::from(limit)),
            );
            let (_, _, ref_unclamped) =
                cpu_route_and_moe(&x_host, &logits_host, tokens, MoeScoringKind::Sigmoid, None);
            // Confirm clamp is actively exercised on this fixture!
            let clamp_delta = ref_clamped
                .iter()
                .zip(ref_unclamped.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                clamp_delta > 1.0,
                "fixture must exercise ClampedSwiGlu clamping (delta={clamp_delta})"
            );

            // 2a. Fused router + plan_e512 + indirect GEMV (both_q4_fast writes BF16 expert_y).
            let out_fused = device.buffer(tokens * d * 4).unwrap();
            let enc = device.encode().unwrap();
            encode_moe_route_and_indirect_gemv_with_epilogue(
                &enc,
                &logits_buf,
                Some(&bias_buf),
                MoeScoringKind::Sigmoid,
                route_scale,
                true,
                &x_buf,
                w13,
                w2,
                &ws,
                tokens,
                num_experts,
                top_k,
                d,
                inter,
                clamped_act,
                MoeCombineEpilogue::PlainOut(&out_fused),
            )
            .unwrap();
            enc.finish().unwrap();
            let got_fused = out_fused.read_f32().unwrap();
            check_parity(
                &got_fused,
                &ref_clamped,
                5.0e-3,
                0.9999,
                &format!("E=512 fused GEMV ClampedSwiGlu M={tokens}"),
            );
            // Negative control: unclamped SwiGLU reference must NOT pass tolerance!
            let unclamped_diff = got_fused
                .iter()
                .zip(ref_unclamped.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(unclamped_diff > 1.0, "negative control failed");

            // 2b. Standalone `encode_moe_indirect_gemv` (FP32 expert_y, exercises `moe_plan_indirect_gemv_e512`).
            let out_plain = device.buffer(tokens * d * 4).unwrap();
            let enc = device.encode().unwrap();
            encode_moe_indirect_gemv(&enc, &x_buf, w13, w2, &ws, &out_plain, tokens, clamped_act)
                .unwrap();
            enc.finish().unwrap();
            let got_plain = out_plain.read_f32().unwrap();
            check_parity(
                &got_plain,
                &ref_clamped,
                5.0e-5,
                0.999_999,
                &format!("E=512 plain FP32 GEMV ClampedSwiGlu M={tokens}"),
            );
        }

        // 3. Prefill Bucketed GEMM (M = 24 <= 128 AND M = 140 > 128):
        //    - Universal half8x8 (`moe_scan_and_emit_buckets_e512`)
        //    - Apple10 TensorOps FP16 (`moe_plan_tensor_4b_small_e512` at M=24 & `moe_scan_and_emit_buckets_4b_e512` at M=140)
        //    - Apple10 TensorOps W4A8 (`nn_tensor_eval_pair` ClampedSwiGlu)
        for &tokens in &[24usize, 140usize] {
            let x_host: Vec<f32> = (0..tokens * d).map(|_| next_f32(3.0)).collect();
            let logits_host: Vec<f32> = (0..tokens * num_experts).map(|_| next_f32(2.0)).collect();
            let x_buf = buf_f32(&device, &x_host);
            let logits_buf = buf_f32(&device, &logits_host);
            let (_, _, ref_clamped) = cpu_route_and_moe(
                &x_host,
                &logits_host,
                tokens,
                MoeScoringKind::Sigmoid,
                Some(f64::from(limit)),
            );

            let enc = device.encode().unwrap();
            encode_moe_route_topk(
                &enc,
                &logits_buf,
                Some(&bias_buf),
                &ws.topk_ids,
                &ws.topk_weights,
                tokens,
                num_experts,
                top_k,
                MoeScoringKind::Sigmoid,
                route_scale,
                true,
            )
            .unwrap();
            let out_gemm = device.buffer(tokens * d * 4).unwrap();
            encode_moe_bucketed_gemm(&enc, &x_buf, w13, w2, &ws, &out_gemm, tokens, clamped_act)
                .unwrap();
            enc.finish().unwrap();
            let got_gemm = out_gemm.read_f32().unwrap();
            check_parity(
                &got_gemm,
                &ref_clamped,
                5.0e-3,
                0.9999,
                &format!("E=512 half8x8 GEMM ClampedSwiGlu M={tokens}"),
            );
            // Negative control: unclamped SwiGLU reference must NOT pass GEMM tolerance.
            let (_, _, ref_unclamped_gemm) =
                cpu_route_and_moe(&x_host, &logits_host, tokens, MoeScoringKind::Sigmoid, None);
            let unclamped_gemm_diff = got_gemm
                .iter()
                .zip(ref_unclamped_gemm.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                unclamped_gemm_diff > 1.0,
                "GEMM negative control failed (diff={unclamped_gemm_diff})"
            );

            if device.supports_moe_tensor_gemm() {
                let out_tensor = device.buffer(tokens * d * 4).unwrap();
                let enc = device.encode().unwrap();
                encode_moe_bucketed_gemm_tensor_with_epilogue(
                    &enc,
                    &x_buf,
                    w13,
                    w2,
                    &ws,
                    &scratch,
                    tokens,
                    num_experts,
                    top_k,
                    d,
                    inter,
                    clamped_act,
                    MoeCombineEpilogue::PlainOut(&out_tensor),
                )
                .unwrap();
                enc.finish().unwrap();
                let got_tensor = out_tensor.read_f32().unwrap();
                check_parity(
                    &got_tensor,
                    &ref_clamped,
                    5.0e-3,
                    0.9999,
                    &format!("E=512 TensorOps FP16 GEMM ClampedSwiGlu M={tokens}"),
                );

                if device.supports_w4a8_tensor_matmul() {
                    let out_w4a8 = device.buffer(tokens * d * 4).unwrap();
                    let enc = device.encode().unwrap();
                    encode_moe_bucketed_gemm_tensor_w4a8_with_epilogue(
                        &enc,
                        &x_buf,
                        w13,
                        w2,
                        &ws,
                        &scratch,
                        tokens,
                        num_experts,
                        top_k,
                        d,
                        inter,
                        clamped_act,
                        MoeCombineEpilogue::PlainOut(&out_w4a8),
                    )
                    .unwrap();
                    enc.finish().unwrap();
                    let got_w4a8 = out_w4a8.read_f32().unwrap();
                    check_parity(
                        &got_w4a8,
                        &ref_clamped,
                        6.0e-2,
                        0.995,
                        &format!("E=512 TensorOps W4A8 GEMM ClampedSwiGlu M={tokens}"),
                    );
                }
            }
        }
    }

    #[test]
    fn split_gate_up_and_unaligned_w2_match_interleaved_reference_across_precisions() {
        use super::super::loop_ops::{
            encode_moe_route_topk, required_loop_ops_kernels, MoeScoringKind,
        };
        use super::super::{encode_f32_to_f16, q4_tensor_padded_rows, Device};

        const TOLERANCE_ABS: f32 = 1e-4;
        const UNALIGNED_OFFSET: usize = 9;

        let mut kernels = required_loop_ops_kernels();
        if !kernels.contains(&crate::nn::F32_TO_F16_KERNEL) {
            kernels.push(crate::nn::F32_TO_F16_KERNEL);
        }
        for &k in crate::metallib::MOE_SPLIT_GROUPED_KERNELS {
            if !kernels.contains(&k) {
                kernels.push(k);
            }
        }
        for &k in crate::nn::relpos_attention_split::RELPOS_ATTENTION_SPLIT_TENSOR_KERNELS {
            if !kernels.contains(&k) {
                kernels.push(k);
            }
        }
        let Ok(device) = Device::open(&kernels) else {
            return;
        };
        assert!(
            device.supports_split_moe(),
            "device opened with MOE_SPLIT_GROUPED_KERNELS must report supports_split_moe()"
        );

        fn make_unaligned_view(device: &Device, data: &[u8]) -> Buffer {
            let mut padded = vec![0xA5u8; UNALIGNED_OFFSET + data.len() + 7];
            padded[UNALIGNED_OFFSET..UNALIGNED_OFFSET + data.len()].copy_from_slice(data);
            let backing = device.buffer_from_bytes(&padded).unwrap();
            let view = device
                .buffer_view(&backing, UNALIGNED_OFFSET, data.len())
                .unwrap();
            assert_eq!(
                view.gpu_address() % 16,
                UNALIGNED_OFFSET as u64,
                "unaligned view must preserve mod16=9 offset"
            );
            view
        }

        fn interleave_rows(
            gate: &[u8],
            up: &[u8],
            num_experts: usize,
            half_rows: usize,
            row_bytes: usize,
        ) -> Vec<u8> {
            let mut out = Vec::with_capacity(gate.len() + up.len());
            let exp_bytes = half_rows * row_bytes;
            for e in 0..num_experts {
                let ge = &gate[e * exp_bytes..(e + 1) * exp_bytes];
                let ue = &up[e * exp_bytes..(e + 1) * exp_bytes];
                for r in 0..half_rows {
                    let s = r * row_bytes;
                    out.extend_from_slice(&ge[s..s + row_bytes]);
                    out.extend_from_slice(&ue[s..s + row_bytes]);
                }
            }
            out
        }

        fn quantize_affine_bytes(
            rows: usize,
            in_features: usize,
            bits: u32,
            seed: &mut u64,
        ) -> (Vec<u8>, Vec<u8>, Vec<u8>) {
            let groups = in_features / 64;
            let group_words = match bits {
                4 => 8usize,
                5 => 10usize,
                6 => 12usize,
                8 => 16usize,
                _ => unreachable!(),
            };
            let max_q = ((1u32 << bits) - 1) as f32;
            let mut packed = Vec::with_capacity(rows * groups * group_words * 4);
            let mut scales = Vec::with_capacity(rows * groups * 2);
            let mut biases = Vec::with_capacity(rows * groups * 2);
            let next_f = |s: &mut u64| -> f32 {
                *s = s
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                let u = ((*s >> 40) as f32) / ((1u32 << 24) as f32);
                (u * 2.0 - 1.0) * 0.25
            };
            for _ in 0..rows {
                for _ in 0..groups {
                    let mut vals = [0.0f32; 64];
                    let mut vmin = f32::INFINITY;
                    let mut vmax = f32::NEG_INFINITY;
                    for v in &mut vals {
                        *v = next_f(seed);
                        vmin = vmin.min(*v);
                        vmax = vmax.max(*v);
                    }
                    let sc = ((vmax - vmin) / max_q).max(1e-5);
                    let sc_bf16 = (sc.to_bits() >> 16) as u16;
                    let bi_bf16 = (vmin.to_bits() >> 16) as u16;
                    scales.extend_from_slice(&sc_bf16.to_le_bytes());
                    biases.extend_from_slice(&bi_bf16.to_le_bytes());
                    let sc_q = f32::from_bits((sc_bf16 as u32) << 16);
                    let bi_q = f32::from_bits((bi_bf16 as u32) << 16);
                    let mut words = vec![0u32; group_words];
                    for (i, &v) in vals.iter().enumerate() {
                        let q = (((v - bi_q) / sc_q).round().clamp(0.0, max_q)) as u32;
                        let bit_pos = i * bits as usize;
                        let w_idx = bit_pos / 32;
                        let shift = bit_pos % 32;
                        words[w_idx] |= q << shift;
                        if shift + bits as usize > 32 {
                            words[w_idx + 1] |= q >> (32 - shift);
                        }
                    }
                    for w in words {
                        packed.extend_from_slice(&w.to_le_bytes());
                    }
                }
            }
            (packed, scales, biases)
        }

        fn make_bf16_bytes(count: usize, seed: &mut u64) -> Vec<u8> {
            let mut out = Vec::with_capacity(count * 2);
            for _ in 0..count {
                *seed = seed
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                let u = ((*seed >> 40) as f32) / ((1u32 << 24) as f32);
                let v = (u * 2.0 - 1.0) * 0.25;
                let bf = (v.to_bits() >> 16) as u16;
                out.extend_from_slice(&bf.to_le_bytes());
            }
            out
        }

        fn make_f32_bytes(count: usize, seed: &mut u64) -> Vec<u8> {
            let mut out = Vec::with_capacity(count * 4);
            for _ in 0..count {
                *seed = seed
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                let u = ((*seed >> 40) as f32) / ((1u32 << 24) as f32);
                let v = (u * 2.0 - 1.0) * 0.25;
                out.extend_from_slice(&v.to_le_bytes());
            }
            out
        }

        fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
            assert_eq!(a.len(), b.len());
            a.iter()
                .zip(b.iter())
                .map(|(x, y)| (x - y).abs())
                .fold(0.0f32, f32::max)
        }

        let num_experts = 8usize;
        let top_k = 2usize;
        let d = 128usize;
        let inter = 128usize;
        let max_tokens = 140usize;
        let act = MoeActivationKind::Situ {
            gate_softcap: 6.0,
            up_softcap: 6.0,
        };

        let ws = MoeGroupedWorkspace::allocate(&device, max_tokens, num_experts, top_k, d, inter)
            .unwrap();
        let scratch = if device.supports_moe_tensor_gemm() {
            Some(
                MoeTensorPrefillScratch::allocate_with_inter(&device, max_tokens, top_k, d, inter)
                    .unwrap(),
            )
        } else {
            None
        };

        let mut seed = 0x51A7_900Du64;
        let mut x_host = Vec::with_capacity(max_tokens * d);
        for _ in 0..(max_tokens * d) {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let u = ((seed >> 40) as f32) / ((1u32 << 24) as f32);
            x_host.push((u * 2.0 - 1.0) * 0.5);
        }
        // Skew routing so expert 0 receives > 64 tokens at M = 140 (hitting m128) while
        // other experts hit m64, m32, and m16 buckets simultaneously.
        let mut logits_host = vec![-2.0f32; max_tokens * num_experts];
        for tok in 0..max_tokens {
            let base = tok * num_experts;
            let e0 = if tok < 90 {
                0
            } else {
                (tok % (num_experts - 1)) + 1
            };
            let e1 = if tok < 40 {
                1
            } else if tok < 62 {
                2
            } else {
                ((tok * 3 + 1) % (num_experts - 1)) + 1
            };
            logits_host[base + e0] = 3.0;
            logits_host[base + if e1 == e0 { (e0 + 1) % num_experts } else { e1 }] = 2.0;
        }
        let f32_to_bytes = |vals: &[f32]| -> Vec<u8> {
            let mut b = Vec::with_capacity(vals.len() * 4);
            for &v in vals {
                b.extend_from_slice(&v.to_le_bytes());
            }
            b
        };
        let x_all = device.buffer_from_bytes(&f32_to_bytes(&x_host)).unwrap();
        let x_half_all = device
            .buffer(q4_tensor_padded_rows(max_tokens) * d * 2)
            .unwrap();
        if scratch.is_some() {
            let enc = device.encode().unwrap();
            encode_f32_to_f16(&enc, &x_all, &x_half_all, max_tokens, d).unwrap();
            enc.finish().unwrap();
        }
        let logits_all = device
            .buffer_from_bytes(&f32_to_bytes(&logits_host))
            .unwrap();

        #[derive(Clone, Copy)]
        enum CaseKind {
            Affine(u32),
            Bf16,
            F32,
        }

        for &(label, kind) in &[
            ("Q4G64", CaseKind::Affine(4)),
            ("Q5G64", CaseKind::Affine(5)),
            ("Q6G64", CaseKind::Affine(6)),
            ("Q8G64", CaseKind::Affine(8)),
            ("BF16", CaseKind::Bf16),
            ("F32", CaseKind::F32),
        ] {
            struct WeightFixture {
                w13_int_p: Buffer,
                w13_int_s: Option<Buffer>,
                w13_int_b: Option<Buffer>,
                g_p_al: Buffer,
                g_s_al: Option<Buffer>,
                g_b_al: Option<Buffer>,
                u_p_al: Buffer,
                u_s_al: Option<Buffer>,
                u_b_al: Option<Buffer>,
                g_p_un: Buffer,
                g_s_un: Option<Buffer>,
                g_b_un: Option<Buffer>,
                u_p_un: Buffer,
                u_s_un: Option<Buffer>,
                u_b_un: Option<Buffer>,
                w2_p_al: Buffer,
                w2_s_al: Option<Buffer>,
                w2_b_al: Option<Buffer>,
                w2_p_un: Buffer,
                w2_s_un: Option<Buffer>,
                w2_b_un: Option<Buffer>,
            }

            let fix = match kind {
                CaseKind::Affine(bits) => {
                    let (gp, gs, gb) =
                        quantize_affine_bytes(num_experts * inter, d, bits, &mut seed);
                    let (up, us, ub) =
                        quantize_affine_bytes(num_experts * inter, d, bits, &mut seed);
                    let p_row = (d / 64)
                        * match bits {
                            4 => 32,
                            5 => 40,
                            6 => 48,
                            8 => 64,
                            _ => unreachable!(),
                        };
                    let sb_row = (d / 64) * 2;
                    let w13_p = interleave_rows(&gp, &up, num_experts, inter, p_row);
                    let w13_s = interleave_rows(&gs, &us, num_experts, inter, sb_row);
                    let w13_b = interleave_rows(&gb, &ub, num_experts, inter, sb_row);
                    let (w2p, w2s, w2b) =
                        quantize_affine_bytes(num_experts * d, inter, bits, &mut seed);
                    WeightFixture {
                        w13_int_p: device.buffer_from_bytes(&w13_p).unwrap(),
                        w13_int_s: Some(device.buffer_from_bytes(&w13_s).unwrap()),
                        w13_int_b: Some(device.buffer_from_bytes(&w13_b).unwrap()),
                        g_p_al: device.buffer_from_bytes(&gp).unwrap(),
                        g_s_al: Some(device.buffer_from_bytes(&gs).unwrap()),
                        g_b_al: Some(device.buffer_from_bytes(&gb).unwrap()),
                        u_p_al: device.buffer_from_bytes(&up).unwrap(),
                        u_s_al: Some(device.buffer_from_bytes(&us).unwrap()),
                        u_b_al: Some(device.buffer_from_bytes(&ub).unwrap()),
                        g_p_un: make_unaligned_view(&device, &gp),
                        g_s_un: Some(make_unaligned_view(&device, &gs)),
                        g_b_un: Some(make_unaligned_view(&device, &gb)),
                        u_p_un: make_unaligned_view(&device, &up),
                        u_s_un: Some(make_unaligned_view(&device, &us)),
                        u_b_un: Some(make_unaligned_view(&device, &ub)),
                        w2_p_al: device.buffer_from_bytes(&w2p).unwrap(),
                        w2_s_al: Some(device.buffer_from_bytes(&w2s).unwrap()),
                        w2_b_al: Some(device.buffer_from_bytes(&w2b).unwrap()),
                        w2_p_un: make_unaligned_view(&device, &w2p),
                        w2_s_un: Some(make_unaligned_view(&device, &w2s)),
                        w2_b_un: Some(make_unaligned_view(&device, &w2b)),
                    }
                }
                CaseKind::Bf16 => {
                    let g = make_bf16_bytes(num_experts * inter * d, &mut seed);
                    let u = make_bf16_bytes(num_experts * inter * d, &mut seed);
                    let w13 = interleave_rows(&g, &u, num_experts, inter, d * 2);
                    let w2 = make_bf16_bytes(num_experts * d * inter, &mut seed);
                    WeightFixture {
                        w13_int_p: device.buffer_from_bytes(&w13).unwrap(),
                        w13_int_s: None,
                        w13_int_b: None,
                        g_p_al: device.buffer_from_bytes(&g).unwrap(),
                        g_s_al: None,
                        g_b_al: None,
                        u_p_al: device.buffer_from_bytes(&u).unwrap(),
                        u_s_al: None,
                        u_b_al: None,
                        g_p_un: make_unaligned_view(&device, &g),
                        g_s_un: None,
                        g_b_un: None,
                        u_p_un: make_unaligned_view(&device, &u),
                        u_s_un: None,
                        u_b_un: None,
                        w2_p_al: device.buffer_from_bytes(&w2).unwrap(),
                        w2_s_al: None,
                        w2_b_al: None,
                        w2_p_un: make_unaligned_view(&device, &w2),
                        w2_s_un: None,
                        w2_b_un: None,
                    }
                }
                CaseKind::F32 => {
                    let g = make_f32_bytes(num_experts * inter * d, &mut seed);
                    let u = make_f32_bytes(num_experts * inter * d, &mut seed);
                    let w13 = interleave_rows(&g, &u, num_experts, inter, d * 4);
                    let w2 = make_f32_bytes(num_experts * d * inter, &mut seed);
                    WeightFixture {
                        w13_int_p: device.buffer_from_bytes(&w13).unwrap(),
                        w13_int_s: None,
                        w13_int_b: None,
                        g_p_al: device.buffer_from_bytes(&g).unwrap(),
                        g_s_al: None,
                        g_b_al: None,
                        u_p_al: device.buffer_from_bytes(&u).unwrap(),
                        u_s_al: None,
                        u_b_al: None,
                        g_p_un: make_unaligned_view(&device, &g),
                        g_s_un: None,
                        g_b_un: None,
                        u_p_un: make_unaligned_view(&device, &u),
                        u_s_un: None,
                        u_b_un: None,
                        w2_p_al: device.buffer_from_bytes(&w2).unwrap(),
                        w2_s_al: None,
                        w2_b_al: None,
                        w2_p_un: make_unaligned_view(&device, &w2),
                        w2_s_un: None,
                        w2_b_un: None,
                    }
                }
            };

            let (w13_ref, w13_split_al, w13_split_un, w2_al, w2_un) = match kind {
                CaseKind::Affine(bits) => (
                    MoeW13Weights::Interleaved(MoeExpertWeights::Affine {
                        bits,
                        packed: &fix.w13_int_p,
                        scales: fix.w13_int_s.as_ref().unwrap(),
                        biases: fix.w13_int_b.as_ref().unwrap(),
                    }),
                    MoeW13Weights::SplitAffine {
                        bits,
                        gate_packed: &fix.g_p_al,
                        gate_scales: fix.g_s_al.as_ref().unwrap(),
                        gate_biases: fix.g_b_al.as_ref().unwrap(),
                        up_packed: &fix.u_p_al,
                        up_scales: fix.u_s_al.as_ref().unwrap(),
                        up_biases: fix.u_b_al.as_ref().unwrap(),
                    },
                    MoeW13Weights::SplitAffine {
                        bits,
                        gate_packed: &fix.g_p_un,
                        gate_scales: fix.g_s_un.as_ref().unwrap(),
                        gate_biases: fix.g_b_un.as_ref().unwrap(),
                        up_packed: &fix.u_p_un,
                        up_scales: fix.u_s_un.as_ref().unwrap(),
                        up_biases: fix.u_b_un.as_ref().unwrap(),
                    },
                    MoeExpertWeights::Affine {
                        bits,
                        packed: &fix.w2_p_al,
                        scales: fix.w2_s_al.as_ref().unwrap(),
                        biases: fix.w2_b_al.as_ref().unwrap(),
                    },
                    MoeExpertWeights::Affine {
                        bits,
                        packed: &fix.w2_p_un,
                        scales: fix.w2_s_un.as_ref().unwrap(),
                        biases: fix.w2_b_un.as_ref().unwrap(),
                    },
                ),
                CaseKind::Bf16 => (
                    MoeW13Weights::Interleaved(MoeExpertWeights::Bf16 {
                        weight: &fix.w13_int_p,
                    }),
                    MoeW13Weights::SplitBf16 {
                        gate: &fix.g_p_al,
                        up: &fix.u_p_al,
                    },
                    MoeW13Weights::SplitBf16 {
                        gate: &fix.g_p_un,
                        up: &fix.u_p_un,
                    },
                    MoeExpertWeights::Bf16 {
                        weight: &fix.w2_p_al,
                    },
                    MoeExpertWeights::Bf16 {
                        weight: &fix.w2_p_un,
                    },
                ),
                CaseKind::F32 => (
                    MoeW13Weights::Interleaved(MoeExpertWeights::F32 {
                        weight: &fix.w13_int_p,
                    }),
                    MoeW13Weights::SplitF32 {
                        gate: &fix.g_p_al,
                        up: &fix.u_p_al,
                    },
                    MoeW13Weights::SplitF32 {
                        gate: &fix.g_p_un,
                        up: &fix.u_p_un,
                    },
                    MoeExpertWeights::F32 {
                        weight: &fix.w2_p_al,
                    },
                    MoeExpertWeights::F32 {
                        weight: &fix.w2_p_un,
                    },
                ),
            };
            assert!(w2_is_aligned(w2_al));
            assert!(!w2_is_aligned(w2_un));

            // 1. Decode / Verify Indirect GEMV (`M = 1, 2, 8, 12, 16`)
            for &tokens in &[1usize, 2, 8, 12, 16] {
                let x = x_all.byte_slice(0, tokens * d * 4).unwrap();
                let logits = logits_all.byte_slice(0, tokens * num_experts * 4).unwrap();
                let out_ref = device.buffer(tokens * d * 4).unwrap();
                let out_al = device.buffer(tokens * d * 4).unwrap();
                let out_un = device.buffer(tokens * d * 4).unwrap();
                let enc = device.encode().unwrap();
                encode_moe_route_and_indirect_gemv_w13_with_epilogue(
                    &enc,
                    &logits,
                    None,
                    MoeScoringKind::Sigmoid,
                    1.0,
                    true,
                    &x,
                    w13_ref,
                    w2_al,
                    &ws,
                    tokens,
                    num_experts,
                    top_k,
                    d,
                    inter,
                    act,
                    MoeCombineEpilogue::PlainOut(&out_ref),
                )
                .unwrap();
                encode_moe_route_and_indirect_gemv_w13_with_epilogue(
                    &enc,
                    &logits,
                    None,
                    MoeScoringKind::Sigmoid,
                    1.0,
                    true,
                    &x,
                    w13_split_al,
                    w2_al,
                    &ws,
                    tokens,
                    num_experts,
                    top_k,
                    d,
                    inter,
                    act,
                    MoeCombineEpilogue::PlainOut(&out_al),
                )
                .unwrap();
                encode_moe_route_and_indirect_gemv_w13_with_epilogue(
                    &enc,
                    &logits,
                    None,
                    MoeScoringKind::Sigmoid,
                    1.0,
                    true,
                    &x,
                    w13_split_un,
                    w2_un,
                    &ws,
                    tokens,
                    num_experts,
                    top_k,
                    d,
                    inter,
                    act,
                    MoeCombineEpilogue::PlainOut(&out_un),
                )
                .unwrap();
                enc.finish().unwrap();
                let ref_v = out_ref.read_f32().unwrap();
                let d_al = max_abs_diff(&out_al.read_f32().unwrap(), &ref_v);
                let d_un = max_abs_diff(&out_un.read_f32().unwrap(), &ref_v);
                // `Q4G64` (`both_q4_fast`) stages per-expert `w2` outputs in BF16 and
                // unpacks `w13_split_al` via `half2` (`moeg_q4_dot8_h2`), so a 1-ULP
                // FP32 tie crossing shifts one BF16 mantissa bit (`2^-10 = 9.765625e-4`);
                // all other formats accumulate and combine in FP32 (`<= 1e-4`).
                let gemv_tol = if matches!(kind, CaseKind::Affine(4)) {
                    1.5e-3
                } else {
                    TOLERANCE_ABS
                };
                assert!(
                    d_al <= gemv_tol,
                    "{label} GEMV M={tokens} split-aligned diff={d_al} > {gemv_tol}"
                );
                assert!(
                    d_un <= gemv_tol,
                    "{label} GEMV M={tokens} split-unaligned diff={d_un} > {gemv_tol}"
                );
            }

            // 2. Universal 3-bucket HMMA / F32 Prefill GEMM (`M = 32, 64, 128`)
            for &tokens in &[32usize, 64, 128] {
                let x = x_all.byte_slice(0, tokens * d * 4).unwrap();
                let logits = logits_all.byte_slice(0, tokens * num_experts * 4).unwrap();
                let out_ref = device.buffer(tokens * d * 4).unwrap();
                let out_un = device.buffer(tokens * d * 4).unwrap();
                let enc = device.encode().unwrap();
                encode_moe_route_topk(
                    &enc,
                    &logits,
                    None,
                    &ws.topk_ids,
                    &ws.topk_weights,
                    tokens,
                    num_experts,
                    top_k,
                    MoeScoringKind::Sigmoid,
                    1.0,
                    true,
                )
                .unwrap();
                encode_moe_bucketed_gemm_w13_with_epilogue(
                    &enc,
                    &x,
                    w13_ref,
                    w2_al,
                    &ws,
                    tokens,
                    num_experts,
                    top_k,
                    d,
                    inter,
                    act,
                    MoeCombineEpilogue::PlainOut(&out_ref),
                )
                .unwrap();
                encode_moe_bucketed_gemm_w13_with_epilogue(
                    &enc,
                    &x,
                    w13_split_un,
                    w2_un,
                    &ws,
                    tokens,
                    num_experts,
                    top_k,
                    d,
                    inter,
                    act,
                    MoeCombineEpilogue::PlainOut(&out_un),
                )
                .unwrap();
                enc.finish().unwrap();
                let d_un = max_abs_diff(&out_un.read_f32().unwrap(), &out_ref.read_f32().unwrap());
                assert!(
                    d_un <= TOLERANCE_ABS,
                    "{label} HMMA GEMM M={tokens} split-unaligned diff={d_un} > {TOLERANCE_ABS}"
                );
            }

            // 3. TensorOps FP16 & W4A8 Prefill (`M = 16, 32, 64, 140`)
            if let Some(ts) = scratch.as_ref() {
                if !matches!(kind, CaseKind::F32) {
                    for &tokens in &[16usize, 32, 64, 140] {
                        let x = x_all.byte_slice(0, tokens * d * 4).unwrap();
                        let xh = x_half_all.byte_slice(0, tokens * d * 2).unwrap();
                        let logits = logits_all.byte_slice(0, tokens * num_experts * 4).unwrap();
                        for &use_pre_half in &[false, true] {
                            let out_ref = device.buffer(tokens * d * 4).unwrap();
                            let out_un = device.buffer(tokens * d * 4).unwrap();
                            let enc = device.encode().unwrap();
                            encode_moe_route_topk(
                                &enc,
                                &logits,
                                None,
                                &ws.topk_ids,
                                &ws.topk_weights,
                                tokens,
                                num_experts,
                                top_k,
                                MoeScoringKind::Sigmoid,
                                1.0,
                                true,
                            )
                            .unwrap();
                            let xh_act = use_pre_half.then(|| {
                                crate::nn::RawF16Act::unpadded(xh.clone(), tokens, d).unwrap()
                            });
                            encode_moe_bucketed_gemm_tensor_w13_with_x_half_act_epilogue(
                                &enc,
                                &x,
                                xh_act.clone(),
                                w13_ref,
                                w2_al,
                                &ws,
                                ts,
                                tokens,
                                num_experts,
                                top_k,
                                d,
                                inter,
                                act,
                                MoeCombineEpilogue::PlainOut(&out_ref),
                            )
                            .unwrap();
                            encode_moe_bucketed_gemm_tensor_w13_with_x_half_act_epilogue(
                                &enc,
                                &x,
                                xh_act,
                                w13_split_un,
                                w2_un,
                                &ws,
                                ts,
                                tokens,
                                num_experts,
                                top_k,
                                d,
                                inter,
                                act,
                                MoeCombineEpilogue::PlainOut(&out_un),
                            )
                            .unwrap();
                            enc.finish().unwrap();
                            let d_un = max_abs_diff(
                                &out_un.read_f32().unwrap(),
                                &out_ref.read_f32().unwrap(),
                            );
                            assert!(
                                d_un <= TOLERANCE_ABS,
                                "{label} TensorOps FP16 M={tokens} pre_half={use_pre_half} split-unaligned diff={d_un} > {TOLERANCE_ABS}"
                            );
                        }

                        if matches!(kind, CaseKind::Affine(4))
                            && device.supports_w4a8_tensor_matmul()
                        {
                            let out_ref = device.buffer(tokens * d * 4).unwrap();
                            let out_un = device.buffer(tokens * d * 4).unwrap();
                            let enc = device.encode().unwrap();
                            encode_moe_route_topk(
                                &enc,
                                &logits,
                                None,
                                &ws.topk_ids,
                                &ws.topk_weights,
                                tokens,
                                num_experts,
                                top_k,
                                MoeScoringKind::Sigmoid,
                                1.0,
                                true,
                            )
                            .unwrap();
                            encode_moe_bucketed_gemm_tensor_w4a8_w13_with_epilogue(
                                &enc,
                                &x,
                                w13_ref,
                                w2_al,
                                &ws,
                                ts,
                                tokens,
                                num_experts,
                                top_k,
                                d,
                                inter,
                                act,
                                MoeCombineEpilogue::PlainOut(&out_ref),
                            )
                            .unwrap();
                            encode_moe_bucketed_gemm_tensor_w4a8_w13_with_epilogue(
                                &enc,
                                &x,
                                w13_split_un,
                                w2_un,
                                &ws,
                                ts,
                                tokens,
                                num_experts,
                                top_k,
                                d,
                                inter,
                                act,
                                MoeCombineEpilogue::PlainOut(&out_un),
                            )
                            .unwrap();
                            enc.finish().unwrap();
                            let d_un = max_abs_diff(
                                &out_un.read_f32().unwrap(),
                                &out_ref.read_f32().unwrap(),
                            );
                            assert!(
                                d_un <= TOLERANCE_ABS,
                                "{label} TensorOps W4A8 M={tokens} split-unaligned diff={d_un} > {TOLERANCE_ABS}"
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    #[ignore = "manual Apple10 GPU microbenchmark for small-M Q6 skinny vs split5 tensor and BF16 AttnRes"]
    fn microbench_part_b_q6_skinny_vs_split5_and_attn_res() {
        use crate::nn::loop_ops::encode_split_rows_5way_f32;
        use crate::nn::{
            encode_f32_to_f16, encode_q6_matmul_skinny, q4_tensor_padded_rows, TensorMatmulShape,
            Q6_SKINNY_KERNEL, Q6_TENSOR_KERNEL, Q6_TENSOR_M32_KERNEL, Q6_TENSOR_M64_KERNEL,
            Q6_TENSOR_SPLIT5_KERNEL, Q6_TENSOR_SPLIT5_M32_KERNEL, Q6_TENSOR_SPLIT5_M64_KERNEL,
        };

        let mut kernels = vec![
            Q6_SKINNY_KERNEL,
            Q6_TENSOR_KERNEL,
            Q6_TENSOR_M64_KERNEL,
            Q6_TENSOR_M32_KERNEL,
            Q6_TENSOR_SPLIT5_KERNEL,
            Q6_TENSOR_SPLIT5_M64_KERNEL,
            Q6_TENSOR_SPLIT5_M32_KERNEL,
            Q6_MATMUL_SG_TENSOR_M32_KERNEL,
            Q6_MATMUL_SG_TENSOR_SPLIT5_M32_KERNEL,
            crate::nn::relpos_attention_split::Q6_MATMUL_SG_TENSOR_SK4_M32_KERNEL,
            crate::nn::relpos_attention_split::Q6_MATMUL_SG_TENSOR_SPLIT5_SK4_M32_KERNEL,
            Q6_MATMUL_SG_TENSOR_SK4_R8_KERNEL,
            Q6_MATMUL_SG_TENSOR_SK8_R8_KERNEL,
            Q6_MATMUL_SG_TENSOR_SPLIT5_SK4_R8_KERNEL,
            "f32_to_f16",
            "split_rows_5way_f32",
            "rmsnorm",
            ATTN_RES_MIX_BF16_F32_KERNEL,
            ATTN_RES_SCORES_BF16_F32_KERNEL,
            ATTN_RES_COMBINE_BF16_F32_KERNEL,
        ];
        kernels.dedup();
        let Ok(device) = Device::open(&kernels) else {
            return;
        };
        if !device.supports_q6_tensor_matmul() {
            return;
        }

        // Allocate 26 distinct physical layer weight sets (24 backbone + 2 auxiliary = 152 dispatches
        // across 50 virtual visits) so total Q6 weight footprint (~420 MB) exceeds SLC and reflects
        // realistic cold-DRAM bandwidth.
        let hidden_size = 2304usize;
        let q_dim = 3072usize;
        let kv_dim = 1024usize;
        let r_dim = 384usize;
        let fused5_out = q_dim + r_dim + q_dim + kv_dim + kv_dim; // 8576
        let fused3_out = q_dim + r_dim + q_dim; // 6528

        struct PhysQ6Layer {
            w_fused5: (Buffer, Buffer, Buffer),
            w_fused3: (Buffer, Buffer, Buffer),
            w_k: (Buffer, Buffer, Buffer),
            w_v: (Buffer, Buffer, Buffer),
            w_o: (Buffer, Buffer, Buffer),
        }

        let alloc_q6 = |out_f: usize, in_f: usize| -> (Buffer, Buffer, Buffer) {
            let p = device.buffer(out_f * (in_f / 4) * 3).unwrap();
            let s = device.buffer(out_f * (in_f / 64) * 2).unwrap();
            let b = device.buffer(out_f * (in_f / 64) * 2).unwrap();
            (p, s, b)
        };

        let phys_layers: Vec<PhysQ6Layer> = (0..26)
            .map(|_| PhysQ6Layer {
                w_fused5: alloc_q6(fused5_out, hidden_size),
                w_fused3: alloc_q6(fused3_out, hidden_size),
                w_k: alloc_q6(kv_dim, hidden_size),
                w_v: alloc_q6(kv_dim, hidden_size),
                w_o: alloc_q6(hidden_size, q_dim),
            })
            .collect();

        // Schedule matching 152 dispatches: 24 full5 visits + 26 split3+k+v visits = 24*2 + 26*4 = 152 dispatches.
        let max_rows = 16usize;
        let pad_rows = q4_tensor_padded_rows(max_rows);
        let x_f32 = device.buffer(max_rows * q_dim * 4).unwrap();
        let x_h = device.buffer(pad_rows * q_dim * 2).unwrap();
        let x_h2 = device.buffer(pad_rows * q_dim * 2).unwrap();
        let qkv_fused_tmp = device.buffer(max_rows * fused5_out * 4).unwrap();
        let out_q = device.buffer(max_rows * q_dim * 4).unwrap();
        let out_r = device.buffer(max_rows * r_dim * 4).unwrap();
        let out_g = device.buffer(max_rows * q_dim * 4).unwrap();
        let out_k = device.buffer(max_rows * kv_dim * 4).unwrap();
        let out_v = device.buffer(max_rows * kv_dim * 4).unwrap();
        let out_o = device.buffer(max_rows * hidden_size * 4).unwrap();

        let q6_bytes_per_el = 0.8125f64;
        let total_weight_elems = 24 * (fused5_out * hidden_size + hidden_size * q_dim)
            + 26 * (fused3_out * hidden_size + 2 * kv_dim * hidden_size + hidden_size * q_dim);
        let total_weight_bytes = (total_weight_elems as f64) * q6_bytes_per_el;

        // Thorough GPU + fabric DVFS warmup across all 26 layers.
        for _ in 0..16 {
            let enc = device.encode().unwrap();
            for l in &phys_layers {
                encode_q6_matmul_skinny(
                    &enc,
                    8,
                    fused5_out,
                    hidden_size,
                    [
                        &x_f32,
                        &l.w_fused5.0,
                        &l.w_fused5.1,
                        &l.w_fused5.2,
                        &qkv_fused_tmp,
                    ],
                )
                .unwrap();
            }
            enc.finish().unwrap();
        }

        println!(
            "=== 152-Dispatch Small-M Q6 Schedule ({:.2} MB weights) ===",
            total_weight_bytes / 1e6
        );
        for rows in [2usize, 4, 6, 8] {
            let mut skinny_runs = Vec::with_capacity(9);
            for _ in 0..9 {
                let enc = device.encode().unwrap();
                for l in phys_layers.iter().take(24) {
                    encode_q6_matmul_skinny(
                        &enc,
                        rows,
                        fused5_out,
                        hidden_size,
                        [
                            &x_f32,
                            &l.w_fused5.0,
                            &l.w_fused5.1,
                            &l.w_fused5.2,
                            &qkv_fused_tmp,
                        ],
                    )
                    .unwrap();
                    let outs5 = [
                        (&out_q, q_dim),
                        (&out_r, r_dim),
                        (&out_g, q_dim),
                        (&out_k, kv_dim),
                        (&out_v, kv_dim),
                    ];
                    encode_split_rows_5way_f32(&enc, &qkv_fused_tmp, rows, &outs5).unwrap();
                    encode_q6_matmul_skinny(
                        &enc,
                        rows,
                        hidden_size,
                        q_dim,
                        [&x_f32, &l.w_o.0, &l.w_o.1, &l.w_o.2, &out_o],
                    )
                    .unwrap();
                }
                for l in phys_layers.iter().take(26) {
                    encode_q6_matmul_skinny(
                        &enc,
                        rows,
                        fused3_out,
                        hidden_size,
                        [
                            &x_f32,
                            &l.w_fused3.0,
                            &l.w_fused3.1,
                            &l.w_fused3.2,
                            &qkv_fused_tmp,
                        ],
                    )
                    .unwrap();
                    let outs3 = [(&out_q, q_dim), (&out_r, r_dim), (&out_g, q_dim)];
                    encode_split_rows_5way_f32(&enc, &qkv_fused_tmp, rows, &outs3).unwrap();
                    encode_q6_matmul_skinny(
                        &enc,
                        rows,
                        kv_dim,
                        hidden_size,
                        [&x_f32, &l.w_k.0, &l.w_k.1, &l.w_k.2, &out_k],
                    )
                    .unwrap();
                    encode_q6_matmul_skinny(
                        &enc,
                        rows,
                        kv_dim,
                        hidden_size,
                        [&x_f32, &l.w_v.0, &l.w_v.1, &l.w_v.2, &out_v],
                    )
                    .unwrap();
                    encode_q6_matmul_skinny(
                        &enc,
                        rows,
                        hidden_size,
                        q_dim,
                        [&x_f32, &l.w_o.0, &l.w_o.1, &l.w_o.2, &out_o],
                    )
                    .unwrap();
                }
                let t = enc.finish_timed().unwrap();
                skinny_runs.push((t.gpu_end_seconds - t.gpu_start_seconds) * 1000.0);
            }
            skinny_runs.sort_by(|a, b| a.total_cmp(b));

            for (label, f16_convs) in [
                ("r8_fast(xhalf_ready)", 0usize),
                ("r8_fast(+24xf16)", 24usize),
            ] {
                let mut tensor_runs = Vec::with_capacity(9);
                for _ in 0..9 {
                    let enc = device.encode().unwrap();
                    let sh_f5 = TensorMatmulShape::new(rows, fused5_out, hidden_size).unwrap();
                    let sh_f3 = TensorMatmulShape::new(rows, fused3_out, hidden_size).unwrap();
                    let sh_kv = TensorMatmulShape::new(rows, kv_dim, hidden_size).unwrap();
                    let sh_o = TensorMatmulShape::new(rows, hidden_size, q_dim).unwrap();
                    for (v, l) in phys_layers.iter().enumerate().take(24) {
                        if v < f16_convs {
                            encode_f32_to_f16(&enc, &x_f32, &x_h, rows, hidden_size).unwrap();
                        }
                        let outs5 = [
                            (&out_q, q_dim),
                            (&out_r, r_dim),
                            (&out_g, q_dim),
                            (&out_k, kv_dim),
                            (&out_v, kv_dim),
                        ];
                        encode_q6_matmul_tensor_split5_f16_fast(
                            &enc,
                            sh_f5,
                            &x_h,
                            &l.w_fused5.0,
                            &l.w_fused5.1,
                            &l.w_fused5.2,
                            &outs5,
                        )
                        .unwrap();
                        encode_q6_matmul_tensor_f16_fast(
                            &enc, sh_o, &x_h, &l.w_o.0, &l.w_o.1, &l.w_o.2, &out_o,
                        )
                        .unwrap();
                    }
                    for l in phys_layers.iter().take(26) {
                        let outs3 = [(&out_q, q_dim), (&out_r, r_dim), (&out_g, q_dim)];
                        encode_q6_matmul_tensor_split5_f16_fast(
                            &enc,
                            sh_f3,
                            &x_h,
                            &l.w_fused3.0,
                            &l.w_fused3.1,
                            &l.w_fused3.2,
                            &outs3,
                        )
                        .unwrap();
                        encode_q6_matmul_tensor_f16_fast(
                            &enc, sh_kv, &x_h, &l.w_k.0, &l.w_k.1, &l.w_k.2, &out_k,
                        )
                        .unwrap();
                        encode_q6_matmul_tensor_f16_fast(
                            &enc, sh_kv, &x_h2, &l.w_v.0, &l.w_v.1, &l.w_v.2, &out_v,
                        )
                        .unwrap();
                        encode_q6_matmul_tensor_f16_fast(
                            &enc, sh_o, &x_h, &l.w_o.0, &l.w_o.1, &l.w_o.2, &out_o,
                        )
                        .unwrap();
                    }
                    let t = enc.finish_timed().unwrap();
                    tensor_runs.push((t.gpu_end_seconds - t.gpu_start_seconds) * 1000.0);
                }
                tensor_runs.sort_by(|a, b| a.total_cmp(b));
                if f16_convs == 0 {
                    println!(
                        "  rows={rows}: skinny+split={:.3} ms ({:.1} GB/s) | {label}={:.3} ms ({:.1} GB/s)",
                        skinny_runs[4],
                        (total_weight_bytes / 1e9) / (skinny_runs[4] / 1e3),
                        tensor_runs[4],
                        (total_weight_bytes / 1e9) / (tensor_runs[4] / 1e3),
                    );
                } else {
                    println!(
                        "          {label}={:.3} ms ({:.1} GB/s)",
                        tensor_runs[4],
                        (total_weight_bytes / 1e9) / (tensor_runs[4] / 1e3),
                    );
                }
            }
        }

        // Part B.2: 48-layer `attn_res_mix_bf16_f32` microbenchmark across rows={4,8,16}, hidden={2048,2304}, blocks={8,12,16}.
        println!("=== 48L attn_res_mix_bf16_f32 ===");
        for hidden in [2048usize, 2304] {
            let b_blocks = device.buffer(16 * 16 * hidden * 2).unwrap();
            let b_cur = device.buffer(16 * hidden * 4).unwrap();
            let q_vals = vec![0.02f32; 4 * hidden];
            let q_bytes: Vec<u8> = q_vals.iter().flat_map(|v| v.to_le_bytes()).collect();
            let b_queries = device.buffer_from_bytes(&q_bytes).unwrap();
            let g_vals = vec![1.0f32; hidden];
            let g_bytes: Vec<u8> = g_vals.iter().flat_map(|v| v.to_le_bytes()).collect();
            let b_gamma = device.buffer_from_bytes(&g_bytes).unwrap();
            let b_scratch = device
                .buffer(16 * ATTN_RES_SPLIT_SCRATCH_FLOATS_PER_ROW * 4)
                .unwrap();
            let b_res_out = device.buffer(16 * 4 * hidden * 4).unwrap();

            for rows in [4usize, 8, 16] {
                for num_blocks in [8usize, 12, 16] {
                    // Measure both fused-RMSNorm (`n_q=1`, `fused_rms_gamma=Some`) and plain (`n_q=1`, `None`) across 48 layers.
                    for (mode, gamma_opt) in [("fused_rms", Some(&b_gamma)), ("plain", None)] {
                        let mut runs = Vec::with_capacity(7);
                        for _ in 0..7 {
                            let enc = device.encode().unwrap();
                            for _ in 0..48 {
                                encode_attn_res_mix_bf16_blocks_with_scratch(
                                    &enc,
                                    Some(&b_blocks),
                                    num_blocks,
                                    &b_cur,
                                    &b_queries,
                                    &b_scratch,
                                    &b_res_out,
                                    rows,
                                    hidden,
                                    1,
                                    true,
                                    1e-6,
                                    false,
                                    gamma_opt,
                                )
                                .unwrap();
                            }
                            let t = enc.finish_timed().unwrap();
                            runs.push((t.gpu_end_seconds - t.gpu_start_seconds) * 1000.0);
                        }
                        runs.sort_by(|a, b| a.total_cmp(b));
                        println!(
                            "  hidden={hidden} rows={rows:2} blocks={num_blocks:2} ({mode:9}): 48L={:.3} ms (min={:.3})",
                            runs[3], runs[0]
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn q6_r8_and_attn_res_bf16_parity_and_rejection() {
        use crate::nn::{
            encode_f32_to_f16, encode_q6_matmul_skinny, encode_q6_matmul_tensor_f16,
            q4_tensor_padded_rows, TensorMatmulShape, Q6_SKINNY_KERNEL, Q6_TENSOR_KERNEL,
            Q6_TENSOR_M32_KERNEL, Q6_TENSOR_M64_KERNEL, Q6_TENSOR_SPLIT5_KERNEL,
            Q6_TENSOR_SPLIT5_M32_KERNEL, Q6_TENSOR_SPLIT5_M64_KERNEL,
        };

        const ATTN_RES_TOLERANCE_ABS: f32 = 1.0e-4;
        const Q6_TENSOR_REF_TOLERANCE_ABS: f32 = 5.0e-4;
        const Q6_SKINNY_REF_TOLERANCE_ABS: f32 = 1.5e-2;

        let mut kernels = vec![
            Q6_SKINNY_KERNEL,
            Q6_TENSOR_KERNEL,
            Q6_TENSOR_M64_KERNEL,
            Q6_TENSOR_M32_KERNEL,
            Q6_TENSOR_SPLIT5_KERNEL,
            Q6_TENSOR_SPLIT5_M64_KERNEL,
            Q6_TENSOR_SPLIT5_M32_KERNEL,
            Q6_MATMUL_SG_TENSOR_M32_KERNEL,
            Q6_MATMUL_SG_TENSOR_SPLIT5_M32_KERNEL,
            Q6_MATMUL_SG_TENSOR_SK4_R8_KERNEL,
            Q6_MATMUL_SG_TENSOR_SK8_R8_KERNEL,
            Q6_MATMUL_SG_TENSOR_SPLIT5_SK4_R8_KERNEL,
            "f32_to_f16",
            "rmsnorm",
            ATTN_RES_MIX_BF16_F32_KERNEL,
            ATTN_RES_SCORES_BF16_F32_KERNEL,
            ATTN_RES_COMBINE_BF16_F32_KERNEL,
        ];
        kernels.dedup();
        let Ok(device) = Device::open(&kernels) else {
            return;
        };

        let mut seed = 0x9e37_79b9_u32;
        let mut next_u32 = || -> u32 {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            seed
        };

        // 1. `attn_res_mix_bf16_f32` (+ two-pass `scores`/`combine`) parity < 1e-4 vs FP64 CPU reference
        // across `rows = 4, 8, 16`, `hidden = 2048, 2304`, `blocks = 8, 12, 16, 40`, `n_q = 1, 3, 4`.
        let bf16_round = |v: f32| -> (u16, f64) {
            let bits = (v.to_bits().wrapping_add(0x8000)) >> 16;
            let u = bits as u16;
            let f = f32::from_bits((u as u32) << 16) as f64;
            (u, f)
        };

        for &hidden in &[2048usize, 2304] {
            let max_b = 40usize;
            let max_r = 16usize;
            let mut blocks_u16 = Vec::with_capacity(max_b * max_r * hidden);
            let mut blocks_f64 = Vec::with_capacity(max_b * max_r * hidden);
            for _ in 0..max_b * max_r * hidden {
                let raw = (((next_u32() >> 8) % 2001) as f32 - 1000.0) * 0.002;
                let (u, f) = bf16_round(raw);
                blocks_u16.push(u);
                blocks_f64.push(f);
            }
            let cur_f32: Vec<f32> = (0..max_r * hidden)
                .map(|_| (((next_u32() >> 8) % 2001) as f32 - 1000.0) * 0.002)
                .collect();
            let queries_f32: Vec<f32> = (0..4 * hidden)
                .map(|_| (((next_u32() >> 8) % 2001) as f32 - 1000.0) * 0.0015)
                .collect();
            let gamma_f32: Vec<f32> = (0..hidden)
                .map(|i| 0.75 + ((i % 19) as f32) * 0.03)
                .collect();

            let b_blocks_bytes: Vec<u8> = blocks_u16.iter().flat_map(|u| u.to_le_bytes()).collect();
            let b_blocks = device.buffer_from_bytes(&b_blocks_bytes).unwrap();
            let b_cur = device
                .buffer_from_bytes(
                    &cur_f32
                        .iter()
                        .flat_map(|v| v.to_le_bytes())
                        .collect::<Vec<u8>>(),
                )
                .unwrap();
            let b_queries = device
                .buffer_from_bytes(
                    &queries_f32
                        .iter()
                        .flat_map(|v| v.to_le_bytes())
                        .collect::<Vec<u8>>(),
                )
                .unwrap();
            let b_gamma = device
                .buffer_from_bytes(
                    &gamma_f32
                        .iter()
                        .flat_map(|v| v.to_le_bytes())
                        .collect::<Vec<u8>>(),
                )
                .unwrap();
            let b_scratch = device
                .buffer(max_r * ATTN_RES_SPLIT_SCRATCH_FLOATS_PER_ROW * 4)
                .unwrap();
            let b_out = device.buffer(max_r * 4 * hidden * 4).unwrap();

            // Negative control: reject invalid `num_blocks + 1 > MAX_ATTN_RES_STATES`.
            let bad_enc = device.encode().unwrap();
            assert!(encode_attn_res_mix_bf16_blocks_with_scratch(
                &bad_enc,
                Some(&b_blocks),
                MAX_ATTN_RES_STATES,
                &b_cur,
                &b_queries,
                &b_scratch,
                &b_out,
                4,
                hidden,
                1,
                true,
                1e-6,
                false,
                Some(&b_gamma),
            )
            .is_err());
            let _ = bad_enc.finish();

            let eps = 1e-6f32;
            let inv_sqrt_d = (hidden as f64).sqrt().recip();
            for &(rows, num_blocks, n_q, fuse_rms, q_major) in &[
                (4usize, 8usize, 1usize, true, false),
                (4, 12, 1, true, false),
                (4, 16, 1, true, false),
                (8, 12, 1, true, false),
                (8, 16, 1, true, false),
                (16, 16, 1, true, false),
                (4, 40, 1, true, false),
                (8, 16, 1, false, false),
                (4, 2, 3, false, true),
                (8, 2, 4, false, false),
                (8, 12, 3, false, true),
                (4, 16, 4, false, false),
            ] {
                let q_slice = b_queries.byte_slice(0, n_q * hidden * 4).unwrap();
                let out_slice = b_out.byte_slice(0, rows * n_q * hidden * 4).unwrap();
                let blk_slice = b_blocks
                    .byte_slice(0, num_blocks * rows * hidden * 2)
                    .unwrap();
                let cur_slice = b_cur.byte_slice(0, rows * hidden * 4).unwrap();

                let enc = device.encode().unwrap();
                encode_attn_res_mix_bf16_blocks_with_scratch(
                    &enc,
                    Some(&blk_slice),
                    num_blocks,
                    &cur_slice,
                    &q_slice,
                    &b_scratch,
                    &out_slice,
                    rows,
                    hidden,
                    n_q,
                    true,
                    eps,
                    q_major,
                    fuse_rms.then_some(&b_gamma),
                )
                .unwrap();
                enc.finish().unwrap();

                let got = out_slice.read_f32().unwrap();
                let n_states = num_blocks + 1;
                let mut max_diff = 0.0f32;
                for r in 0..rows {
                    let mut inv_rms = vec![0.0f64; n_states];
                    let mut scores = vec![vec![0.0f64; n_states]; n_q];
                    for s in 0..n_states {
                        let mut sq = 0.0f64;
                        for i in 0..hidden {
                            let v = if s < num_blocks {
                                blocks_f64[(s * rows + r) * hidden + i]
                            } else {
                                cur_f32[r * hidden + i] as f64
                            };
                            sq += v * v;
                        }
                        let ir = (sq / (hidden as f64) + (eps as f64)).sqrt().recip();
                        inv_rms[s] = ir;
                        for qi in 0..n_q {
                            let mut dt = 0.0f64;
                            for i in 0..hidden {
                                let v = if s < num_blocks {
                                    blocks_f64[(s * rows + r) * hidden + i]
                                } else {
                                    cur_f32[r * hidden + i] as f64
                                };
                                dt += v * (queries_f32[qi * hidden + i] as f64);
                            }
                            scores[qi][s] = dt * ir * inv_sqrt_d;
                        }
                    }

                    for (qi, score_row) in scores.iter().enumerate().take(n_q) {
                        let max_sc = score_row.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                        let exps: Vec<f64> =
                            score_row.iter().map(|&sc| (sc - max_sc).exp()).collect();
                        let sum_e: f64 = exps.iter().sum();
                        let mut mixed = vec![0.0f64; hidden];
                        for s in 0..n_states {
                            let w_eff = (exps[s] / sum_e) * inv_rms[s];
                            for i in 0..hidden {
                                let v = if s < num_blocks {
                                    blocks_f64[(s * rows + r) * hidden + i]
                                } else {
                                    cur_f32[r * hidden + i] as f64
                                };
                                mixed[i] += w_eff * v;
                            }
                        }
                        if fuse_rms {
                            let sq_m: f64 = mixed.iter().map(|&v| v * v).sum();
                            let out_ir = (sq_m / (hidden as f64) + (eps as f64)).sqrt().recip();
                            for i in 0..hidden {
                                mixed[i] = mixed[i] * out_ir * (gamma_f32[i] as f64);
                            }
                        }
                        let out_row = if q_major { qi * rows + r } else { r * n_q + qi };
                        for i in 0..hidden {
                            let d = (got[out_row * hidden + i] - (mixed[i] as f32)).abs();
                            max_diff = max_diff.max(d);
                        }
                    }
                }
                assert!(
                    max_diff < ATTN_RES_TOLERANCE_ABS,
                    "AttnRes BF16 parity failed (hidden={hidden}, rows={rows}, blocks={num_blocks}, n_q={n_q}, fuse={fuse_rms}, q_major={q_major}): max_diff={max_diff} >= {ATTN_RES_TOLERANCE_ABS}"
                );
            }
        }

        // 2. Small-M `Q6G64` TensorOps (`sk8_r8`, `sk4_r8`, `split5_sk4_r8`) parity vs `q6_matmul_skinny`
        // across `rows = 2, 4, 6, 8` on narrow (`1024`, `1000`, `2304`) and wide (`6528`, `8576`) shapes.
        if !device.supports_q6_tensor_matmul() {
            return;
        }
        for &(out_f, in_f) in &[
            (1024usize, 2304usize),
            (1000, 2304),
            (2304, 3072),
            (6528, 2304),
            (8576, 2304),
        ] {
            let packed_u32: Vec<u32> = (0..out_f * (in_f / 16) * 3).map(|_| next_u32()).collect();
            let scales_u16: Vec<u16> = (0..out_f * (in_f / 64))
                .map(|_| bf16_round(0.004 + ((next_u32() % 17) as f32) * 0.0005).0)
                .collect();
            let biases_u16: Vec<u16> = (0..out_f * (in_f / 64))
                .map(|_| bf16_round(-0.12 + ((next_u32() % 23) as f32) * 0.01).0)
                .collect();

            let b_packed = device
                .buffer_from_bytes(
                    &packed_u32
                        .iter()
                        .flat_map(|w| w.to_le_bytes())
                        .collect::<Vec<u8>>(),
                )
                .unwrap();
            let b_scales = device
                .buffer_from_bytes(
                    &scales_u16
                        .iter()
                        .flat_map(|u| u.to_le_bytes())
                        .collect::<Vec<u8>>(),
                )
                .unwrap();
            let b_biases = device
                .buffer_from_bytes(
                    &biases_u16
                        .iter()
                        .flat_map(|u| u.to_le_bytes())
                        .collect::<Vec<u8>>(),
                )
                .unwrap();

            for &rows in &[2usize, 4, 6, 8] {
                let x_vals: Vec<f32> = (0..rows * in_f)
                    .map(|_| (((next_u32() >> 8) % 2001) as f32 - 1000.0) * 0.001)
                    .collect();
                let b_x = device
                    .buffer_from_bytes(
                        &x_vals
                            .iter()
                            .flat_map(|v| v.to_le_bytes())
                            .collect::<Vec<u8>>(),
                    )
                    .unwrap();
                let b_xh = device
                    .buffer(q4_tensor_padded_rows(rows) * in_f * 2)
                    .unwrap();
                let b_ref_skinny = device.buffer(rows * out_f * 4).unwrap();
                let b_ref_tensor = device.buffer(rows * out_f * 4).unwrap();
                let b_got = device.buffer(rows * out_f * 4).unwrap();

                let shape = TensorMatmulShape::new(rows, out_f, in_f).unwrap();
                let enc = device.encode().unwrap();
                encode_q6_matmul_skinny(
                    &enc,
                    rows,
                    out_f,
                    in_f,
                    [&b_x, &b_packed, &b_scales, &b_biases, &b_ref_skinny],
                )
                .unwrap();
                encode_f32_to_f16(&enc, &b_x, &b_xh, rows, in_f).unwrap();
                encode_q6_matmul_tensor_f16(
                    &enc,
                    shape,
                    &b_xh,
                    &b_packed,
                    &b_scales,
                    &b_biases,
                    &b_ref_tensor,
                )
                .unwrap();
                encode_q6_matmul_tensor_f16_fast(
                    &enc, shape, &b_xh, &b_packed, &b_scales, &b_biases, &b_got,
                )
                .unwrap();
                enc.finish().unwrap();

                let ref_skinny = b_ref_skinny.read_f32().unwrap();
                let ref_tensor = b_ref_tensor.read_f32().unwrap();
                let got_out = b_got.read_f32().unwrap();
                let max_tensor_err = ref_tensor
                    .iter()
                    .zip(&got_out)
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0f32, f32::max);
                let max_skinny_err = ref_skinny
                    .iter()
                    .zip(&got_out)
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0f32, f32::max);
                assert!(
                    max_tensor_err < Q6_TENSOR_REF_TOLERANCE_ABS,
                    "q6 r8 vs q6_matmul_tensor_m32 parity failed for ({rows}, {out_f}, {in_f}): max_err={max_tensor_err} >= {Q6_TENSOR_REF_TOLERANCE_ABS}"
                );
                assert!(
                    max_skinny_err < Q6_SKINNY_REF_TOLERANCE_ABS,
                    "q6 r8 vs q6_matmul_skinny parity failed for ({rows}, {out_f}, {in_f}): max_err={max_skinny_err} >= {Q6_SKINNY_REF_TOLERANCE_ABS}"
                );

                if out_f == 8576 {
                    let o0 = device.buffer(rows * 3072 * 4).unwrap();
                    let o1 = device.buffer(rows * 384 * 4).unwrap();
                    let o2 = device.buffer(rows * 3072 * 4).unwrap();
                    let o3 = device.buffer(rows * 1024 * 4).unwrap();
                    let o4 = device.buffer(rows * 1024 * 4).unwrap();
                    let outs5 = [
                        (&o0, 3072),
                        (&o1, 384),
                        (&o2, 3072),
                        (&o3, 1024),
                        (&o4, 1024),
                    ];
                    let enc2 = device.encode().unwrap();
                    encode_q6_matmul_tensor_split5_f16_fast(
                        &enc2, shape, &b_xh, &b_packed, &b_scales, &b_biases, &outs5,
                    )
                    .unwrap();
                    enc2.finish().unwrap();

                    let s0 = o0.read_f32().unwrap();
                    let s1 = o1.read_f32().unwrap();
                    let s2 = o2.read_f32().unwrap();
                    let s3 = o3.read_f32().unwrap();
                    let s4 = o4.read_f32().unwrap();
                    for r in 0..rows {
                        let base = &got_out[r * out_f..(r + 1) * out_f];
                        assert_eq!(&s0[r * 3072..(r + 1) * 3072], &base[..3072]);
                        assert_eq!(&s1[r * 384..(r + 1) * 384], &base[3072..3456]);
                        assert_eq!(&s2[r * 3072..(r + 1) * 3072], &base[3456..6528]);
                        assert_eq!(&s3[r * 1024..(r + 1) * 1024], &base[6528..7552]);
                        assert_eq!(&s4[r * 1024..(r + 1) * 1024], &base[7552..8576]);
                    }

                    // Negative control: reject non-64-aligned split width.
                    let bad_outs = [(&o0, 3000usize), (&o1, 5576usize)];
                    let enc_bad = device.encode().unwrap();
                    assert!(encode_q6_matmul_tensor_split5_f16_fast(
                        &enc_bad, shape, &b_xh, &b_packed, &b_scales, &b_biases, &bad_outs,
                    )
                    .is_err());
                    let _ = enc_bad.finish();
                }
            }
        }
    }

    #[test]
    fn moe_p4_split_shared_piggyback_and_combine_add_rmsnorm_match_cpu_reference() {
        let mut kernels: Vec<&'static str> = required_loop_ops_kernels();
        kernels.extend_from_slice(crate::metallib::MOE_SPLIT_GROUPED_KERNELS);
        kernels.sort_unstable();
        kernels.dedup();
        let Ok(device) = Device::open(&kernels) else {
            return;
        };

        fn bf16_to_f32(u: u16) -> f32 {
            f32::from_bits((u as u32) << 16)
        }
        fn make_q4_bufs_with_pad4(
            device: &Device,
            rows: usize,
            in_f: usize,
            seed: usize,
        ) -> (Buffer, Buffer, Buffer, Buffer, Buffer, Buffer, Vec<f32>) {
            let groups = in_f / 64;
            let words_per_row = in_f / 8;
            let mut packed = vec![0u32; 1]; // 4-byte prefix forces GPU address % 16 == 4
            packed.reserve(rows * words_per_row);
            let mut scales = vec![0u16; 1]; // 2-byte prefix forces GPU address % 16 == 2
            scales.reserve(rows * groups);
            let mut biases = vec![0u16; 1];
            biases.reserve(rows * groups);
            let mut dequant = vec![0.0f32; rows * in_f];
            for r in 0..rows {
                for g in 0..groups {
                    let sb =
                        f32_to_bf16_bits(0.04 + (((r * 13 + g * 7 + seed) % 17) as f32) * 0.004);
                    let bb =
                        f32_to_bf16_bits(-0.32 + (((r * 11 + g * 5 + seed) % 15) as f32) * 0.035);
                    scales.push(sb);
                    biases.push(bb);
                    let s = bf16_to_f32(sb);
                    let b = bf16_to_f32(bb);
                    for w in 0..8 {
                        let mut word = 0u32;
                        for n in 0..8 {
                            let col = g * 64 + w * 8 + n;
                            let q = ((r * 29 + col * 19 + seed * 7) % 16) as u32;
                            word |= q << (n * 4);
                            dequant[r * in_f + col] = (q as f32) * s + b;
                        }
                        packed.push(word);
                    }
                }
            }
            let p_own = buf_u32(device, &packed);
            let s_own = buf_u16(device, &scales);
            let b_own = buf_u16(device, &biases);
            let p_view = device
                .buffer_view(&p_own, 4, rows * words_per_row * 4)
                .unwrap();
            let s_view = device.buffer_view(&s_own, 2, rows * groups * 2).unwrap();
            let b_view = device.buffer_view(&b_own, 2, rows * groups * 2).unwrap();
            (p_own, s_own, b_own, p_view, s_view, b_view, dequant)
        }
        fn dot_f64(a: &[f32], b: &[f32]) -> f32 {
            a.iter()
                .zip(b)
                .map(|(&x, &y)| (x as f64) * (y as f64))
                .sum::<f64>() as f32
        }

        let num_experts = 16usize;
        let top_k = 8usize;
        let hidden_size = 576usize; // exercises 512 + 64 tail in p4 kernels
        let inter_size = 128usize;
        let route_scale = 2.5f32;
        let eps = 1.0e-5f32;

        let (_gp_o, _gs_o, _gb_o, gp, gs, gb, g_dq) =
            make_q4_bufs_with_pad4(&device, num_experts * inter_size, hidden_size, 1);
        let (_up_o, _us_o, _ub_o, up, us, ub, u_dq) =
            make_q4_bufs_with_pad4(&device, num_experts * inter_size, hidden_size, 2);
        let (_dp_o, _ds_o, _db_o, dp, ds, db, d_dq) =
            make_q4_bufs_with_pad4(&device, num_experts * hidden_size, inter_size, 3);
        let (_sgp_o, _sgs_o, _sgb_o, sgp, sgs, sgb, sg_dq) =
            make_q4_bufs_with_pad4(&device, inter_size, hidden_size, 4);
        let (_sup_o, _sus_o, _sub_o, sup, sus, sub, su_dq) =
            make_q4_bufs_with_pad4(&device, inter_size, hidden_size, 5);
        let (_sdp_o, _sds_o, _sdb_o, sdp, sds, sdb, sd_dq) =
            make_q4_bufs_with_pad4(&device, hidden_size, inter_size, 6);

        let w13 = MoeW13Weights::SplitAffine {
            bits: 4,
            gate_packed: &gp,
            gate_scales: &gs,
            gate_biases: &gb,
            up_packed: &up,
            up_scales: &us,
            up_biases: &ub,
        };
        let w2 = MoeExpertWeights::Affine {
            bits: 4,
            packed: &dp,
            scales: &ds,
            biases: &db,
        };
        let shared = MoeSharedQ4Weights {
            gate_packed: &sgp,
            gate_scales: &sgs,
            gate_biases: &sgb,
            up_packed: &sup,
            up_scales: &sus,
            up_biases: &sub,
            down_packed: &sdp,
            down_scales: &sds,
            down_biases: &sdb,
        };
        let ws =
            MoeGroupedWorkspace::allocate(&device, 8, num_experts, top_k, hidden_size, inter_size)
                .unwrap();
        let bias_host: Vec<f32> = (0..num_experts).map(|e| (e as f32) * 0.02 - 0.15).collect();
        let bias_buf = buf_f32(&device, &bias_host);
        let norm_w_host: Vec<f32> = (0..hidden_size)
            .map(|i| 0.8 + ((i * 7) % 19) as f32 * 0.02)
            .collect();
        let norm_w_buf = buf_f32(&device, &norm_w_host);

        for &num_tokens in &[1usize, 4usize] {
            let x_host: Vec<f32> = (0..num_tokens * hidden_size)
                .map(|i| (((i * 23 + 3) % 79) as f32) * 0.02 - 0.78)
                .collect();
            let logits_host: Vec<f32> = (0..num_tokens * num_experts)
                .map(|i| (((i * 37 + 11) % 67) as f32) * 0.05 - 1.6)
                .collect();
            let res_init: Vec<f32> = (0..num_tokens * hidden_size)
                .map(|i| (((i * 17 + 5) % 53) as f32) * 0.03 - 0.75)
                .collect();

            let x_buf = buf_f32(&device, &x_host);
            let logits_buf = buf_f32(&device, &logits_host);
            let res_add_buf = buf_f32(&device, &res_init);
            let res_norm_buf = buf_f32(&device, &res_init);
            let norm_out_buf = device.buffer(num_tokens * hidden_size * 4).unwrap();

            // CPU reference for routed experts + optional shared expert.
            let mut ref_routed = res_init.clone();
            let mut ref_with_shared = res_init.clone();
            for t in 0..num_tokens {
                let x_row = &x_host[t * hidden_size..(t + 1) * hidden_size];
                let mut scores: Vec<(usize, f32, f32)> = (0..num_experts)
                    .map(|e| {
                        let z = logits_host[t * num_experts + e];
                        let p = 1.0f32 / (1.0f32 + (-z).exp());
                        (e, p + bias_host[e], p)
                    })
                    .collect();
                scores.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
                let chosen = &scores[..top_k];
                let wsum: f32 = chosen.iter().map(|c| c.2).sum();
                let mut tok_sum = vec![0.0f32; hidden_size];
                for &(eid, _, prob) in chosen {
                    let wt = prob * route_scale / wsum.max(1.0e-20);
                    let mut inter = vec![0.0f32; inter_size];
                    for i in 0..inter_size {
                        let g_row = &g_dq[(eid * inter_size + i) * hidden_size..][..hidden_size];
                        let u_row = &u_dq[(eid * inter_size + i) * hidden_size..][..hidden_size];
                        let g = dot_f64(x_row, g_row);
                        let u = dot_f64(x_row, u_row);
                        inter[i] = (g / (1.0 + (-g).exp())) * u;
                    }
                    for h in 0..hidden_size {
                        let d_row = &d_dq[(eid * hidden_size + h) * inter_size..][..inter_size];
                        tok_sum[h] += dot_f64(&inter, d_row) * wt;
                    }
                }
                for h in 0..hidden_size {
                    ref_routed[t * hidden_size + h] += tok_sum[h];
                    ref_with_shared[t * hidden_size + h] += tok_sum[h];
                }
                if num_tokens == 1 {
                    let mut s_inter = vec![0.0f32; inter_size];
                    for i in 0..inter_size {
                        let g = dot_f64(x_row, &sg_dq[i * hidden_size..][..hidden_size]);
                        let u = dot_f64(x_row, &su_dq[i * hidden_size..][..hidden_size]);
                        s_inter[i] = (g / (1.0 + (-g).exp())) * u;
                    }
                    for h in 0..hidden_size {
                        ref_with_shared[h] +=
                            dot_f64(&s_inter, &sd_dq[h * inter_size..][..inter_size]);
                    }
                }
            }

            // 1. Routed MoE (`p4_r1` for M=1, `p4_r8` for M=4) + ResidualAdd.
            let enc = device.encode().unwrap();
            encode_moe_route_and_indirect_gemv_w13_with_epilogue(
                &enc,
                &logits_buf,
                Some(&bias_buf),
                MoeScoringKind::Sigmoid,
                route_scale,
                true,
                &x_buf,
                w13,
                w2,
                &ws,
                num_tokens,
                num_experts,
                top_k,
                hidden_size,
                inter_size,
                MoeActivationKind::SwiGlu,
                MoeCombineEpilogue::ResidualAdd(&res_add_buf),
            )
            .unwrap();
            enc.finish().unwrap();
            let got_add = res_add_buf.read_f32().unwrap();
            let max_add_err = got_add
                .iter()
                .zip(&ref_routed)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                max_add_err < 0.08,
                "moe p4 ResidualAdd mismatch (M={num_tokens}): max_err={max_add_err}"
            );

            // 2. For M=1, also verify piggybacked shared expert + ResidualAddRmsNorm.
            if num_tokens == 1 {
                let enc2 = device.encode().unwrap();
                assert!(can_piggyback_moe_shared_q4_r1(
                    &enc2,
                    w13,
                    w2,
                    shared,
                    &ws,
                    num_experts,
                    top_k,
                    hidden_size,
                    inter_size,
                ));
                encode_moe_route_and_indirect_gemv_w13_with_shared_and_epilogue(
                    &enc2,
                    &logits_buf,
                    Some(&bias_buf),
                    MoeScoringKind::Sigmoid,
                    route_scale,
                    true,
                    &x_buf,
                    w13,
                    w2,
                    shared,
                    &ws,
                    num_experts,
                    top_k,
                    hidden_size,
                    inter_size,
                    MoeActivationKind::SwiGlu,
                    MoeCombineEpilogue::ResidualAddRmsNorm {
                        residual: &res_norm_buf,
                        weight: &norm_w_buf,
                        norm_out: &norm_out_buf,
                        eps,
                    },
                )
                .unwrap();
                enc2.finish().unwrap();

                let got_res = res_norm_buf.read_f32().unwrap();
                let got_norm = norm_out_buf.read_f32().unwrap();
                let mean_sq: f64 = ref_with_shared
                    .iter()
                    .map(|&v| (v as f64) * (v as f64))
                    .sum::<f64>()
                    / (hidden_size as f64);
                let inv_rms = 1.0f32 / ((mean_sq as f32) + eps).sqrt();
                let max_res_err = got_res
                    .iter()
                    .zip(&ref_with_shared)
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0f32, f32::max);
                let max_norm_err = got_norm
                    .iter()
                    .enumerate()
                    .map(|(i, &g)| (g - ref_with_shared[i] * inv_rms * norm_w_host[i]).abs())
                    .fold(0.0f32, f32::max);
                assert!(
                    max_res_err < 0.09,
                    "moe p4 shared piggyback residual mismatch: max_err={max_res_err}"
                );
                assert!(
                    max_norm_err < 0.03,
                    "moe p4 shared piggyback rmsnorm mismatch: max_err={max_norm_err}"
                );

                // Negative control: invalid eps in ResidualAddRmsNorm must be rejected.
                let enc_bad = device.encode().unwrap();
                assert!(
                    encode_moe_route_and_indirect_gemv_w13_with_shared_and_epilogue(
                        &enc_bad,
                        &logits_buf,
                        Some(&bias_buf),
                        MoeScoringKind::Sigmoid,
                        route_scale,
                        true,
                        &x_buf,
                        w13,
                        w2,
                        shared,
                        &ws,
                        num_experts,
                        top_k,
                        hidden_size,
                        inter_size,
                        MoeActivationKind::SwiGlu,
                        MoeCombineEpilogue::ResidualAddRmsNorm {
                            residual: &res_norm_buf,
                            weight: &norm_w_buf,
                            norm_out: &norm_out_buf,
                            eps: -1.0,
                        },
                    )
                    .is_err()
                );
                let _ = enc_bad.finish();
            }
        }
    }

    #[test]
    fn moe_q5_p4_kernel_constants_and_naming_contract() {
        assert_eq!(
            MOE_GEMV_SPLIT_Q5_P4_R1_KERNEL,
            "moe_gemv_split_gate_up_situ_q5_p4_r1"
        );
        assert_eq!(
            MOE_GEMV_SPLIT_Q5_P4_R8_KERNEL,
            "moe_gemv_split_gate_up_situ_q5_p4_r8"
        );
        assert_eq!(
            MOE_GEMV_W2_Q5_QW_P4_BF16_R1_KERNEL,
            "moe_gemv_w2_q5_qw_p4_bf16_r1"
        );
        assert_eq!(
            MOE_GEMV_W2_Q5_QW_P4_BF16_R8_KERNEL,
            "moe_gemv_w2_q5_qw_p4_bf16_r8"
        );
        assert_eq!(MOE_SPLIT_Q5_P4_KERNELS.len(), 4);
        for &k in MOE_SPLIT_Q5_P4_KERNELS {
            assert!(
                k.ends_with("_r1") || k.ends_with("_r8"),
                "kernel {k} must use _r<rows> naming"
            );
            assert!(
                !k.contains("_m1") && !k.contains("_m8"),
                "kernel {k} must never use _m1/_m8 for row counts"
            );
        }
    }

    #[test]
    fn moe_q5_p4_indirect_gemv_matches_fp64_reference_and_fallback() {
        fn bf16_to_f32(u: u16) -> f32 {
            f32::from_bits((u as u32) << 16)
        }
        struct Q5Fixture {
            _p_own: Buffer,
            _s_own: Buffer,
            _b_own: Buffer,
            packed: Buffer,
            scales: Buffer,
            biases: Buffer,
            dequant: Vec<f32>,
        }
        fn make_q5_fixture(
            device: &Device,
            rows: usize,
            in_f: usize,
            seed: usize,
            unaligned_4b: bool,
        ) -> Q5Fixture {
            assert!(in_f.is_multiple_of(64));
            let groups = in_f / 64;
            let words_per_row = groups * 10;
            let pad_u32 = usize::from(unaligned_4b);
            let pad_u16 = usize::from(unaligned_4b);
            let mut packed = Vec::with_capacity(pad_u32 + rows * words_per_row);
            packed.resize(pad_u32, 0u32);
            let mut scales = Vec::with_capacity(pad_u16 + rows * groups);
            scales.resize(pad_u16, 0u16);
            let mut biases = Vec::with_capacity(pad_u16 + rows * groups);
            biases.resize(pad_u16, 0u16);
            let mut dequant = vec![0.0f32; rows * in_f];

            for r in 0..rows {
                for g in 0..groups {
                    let s_raw = 0.008 + (((r * 13 + g * 7 + seed * 3) % 19) as f32) * 0.0012;
                    let sb = f32_to_bf16_bits(s_raw);
                    let s = bf16_to_f32(sb);
                    // Center biases around `-15.5 * s` so dequantized weights are zero-mean
                    // and `gate`/`up` pre-activations span both negative and positive SiLU/SiTU regions.
                    let b_delta = (((r * 11 + g * 5 + seed * 7) % 17) as f32 - 8.0) * 0.006;
                    let bb = f32_to_bf16_bits(-15.5 * s + b_delta);
                    scales.push(sb);
                    biases.push(bb);
                    let b = bf16_to_f32(bb);

                    let mut bytes = [0u8; 40];
                    for blk in 0..8 {
                        let mut q = [0u32; 8];
                        for (i, slot) in q.iter_mut().enumerate() {
                            let col = g * 64 + blk * 8 + i;
                            let code = ((r * 31 + col * 17 + seed * 13) % 32) as u32;
                            *slot = code;
                            dequant[r * in_f + col] = (code as f32) * s + b;
                        }
                        let o = blk * 5;
                        bytes[o] = (q[0] | ((q[1] & 0x07) << 5)) as u8;
                        bytes[o + 1] = ((q[1] >> 3) | (q[2] << 2) | ((q[3] & 0x01) << 7)) as u8;
                        bytes[o + 2] = ((q[3] >> 1) | ((q[4] & 0x0F) << 4)) as u8;
                        bytes[o + 3] = ((q[4] >> 4) | (q[5] << 1) | ((q[6] & 0x03) << 6)) as u8;
                        bytes[o + 4] = ((q[6] >> 2) | (q[7] << 3)) as u8;
                    }
                    for w in 0..10 {
                        packed.push(u32::from_le_bytes([
                            bytes[w * 4],
                            bytes[w * 4 + 1],
                            bytes[w * 4 + 2],
                            bytes[w * 4 + 3],
                        ]));
                    }
                }
            }
            let p_own = buf_u32(device, &packed);
            let s_own = buf_u16(device, &scales);
            let b_own = buf_u16(device, &biases);
            let p_view = device
                .buffer_view(&p_own, pad_u32 * 4, rows * words_per_row * 4)
                .unwrap();
            let s_view = device
                .buffer_view(&s_own, pad_u16 * 2, rows * groups * 2)
                .unwrap();
            let b_view = device
                .buffer_view(&b_own, pad_u16 * 2, rows * groups * 2)
                .unwrap();
            if unaligned_4b {
                assert_eq!(p_view.gpu_address() % 16, 4);
                assert_eq!(s_view.gpu_address() % 16, 2);
                assert_eq!(b_view.gpu_address() % 16, 2);
            } else {
                assert_eq!(p_view.gpu_address() % 16, 0);
            }
            Q5Fixture {
                _p_own: p_own,
                _s_own: s_own,
                _b_own: b_own,
                packed: p_view,
                scales: s_view,
                biases: b_view,
                dequant,
            }
        }
        fn dot_f64(a: &[f32], b: &[f32]) -> f64 {
            a.iter()
                .zip(b)
                .map(|(&x, &y)| (x as f64) * (y as f64))
                .sum()
        }
        fn eval_act_f64(gate: f64, up: f64, act: MoeActivationKind) -> f64 {
            let sig = 1.0 / (1.0 + (-gate).exp());
            match act {
                MoeActivationKind::SwiGlu => (gate * sig) * up,
                MoeActivationKind::Situ {
                    gate_softcap,
                    up_softcap,
                } => {
                    let gs = gate_softcap as f64;
                    let us = up_softcap as f64;
                    (gs * (gate / gs).tanh() * sig) * (us * (up / us).tanh())
                }
                MoeActivationKind::ClampedSwiGlu { limit } => {
                    let lim = limit as f64;
                    let sg = (gate * sig).min(lim);
                    let uc = up.clamp(-lim, lim);
                    sg * uc
                }
                MoeActivationKind::PreClampedSwiGlu { limit } => {
                    let lim = limit as f64;
                    let gc = gate.min(lim);
                    let sig_gc = 1.0 / (1.0 + (-gc).exp());
                    let uc = up.clamp(-lim, lim);
                    (gc * sig_gc) * uc
                }
                MoeActivationKind::ClampedSquaredRelu { tanh_clamp_scale } => {
                    let s = tanh_clamp_scale as f64;
                    if gate <= 0.0 {
                        0.0
                    } else {
                        let v = s * (gate / s).tanh();
                        v * v
                    }
                }
                MoeActivationKind::Silu => gate * sig,
            }
        }
        fn build_skewed_logits(num_tokens: usize, num_experts: usize, top_k: usize) -> Vec<f32> {
            // Force skewed expert multiplicities covering `tok_cnt in {1, 2, 3..8}`:
            // - every token picks expert 0 (`tok_cnt = M`, covering 1, 2, 5, 8)
            // - second slot distributes across experts 1 (tok 0 -> cnt 1),
            //   2 (toks 1..=2 -> cnt 2), and 3 (toks 3.. -> cnt up to 5).
            assert!(num_experts >= 4 && top_k == 2);
            let mut logits = vec![-6.0f32; num_tokens * num_experts];
            for t in 0..num_tokens {
                logits[t * num_experts] = 3.2 - (t as f32) * 0.05;
                let second = match t {
                    0 => 1,
                    1 | 2 => 2,
                    _ => 3,
                };
                logits[t * num_experts + second] = 2.4 + (t as f32) * 0.04;
            }
            logits
        }
        #[allow(clippy::too_many_arguments)]
        fn cpu_moe_ref_f64(
            x_host: &[f32],
            logits_host: &[f32],
            g_dq: &[f32],
            u_dq: &[f32],
            d_dq: &[f32],
            res_init: Option<&[f32]>,
            num_tokens: usize,
            num_experts: usize,
            top_k: usize,
            hidden_size: usize,
            inter_size: usize,
            route_scale: f32,
            act: MoeActivationKind,
        ) -> Vec<f32> {
            let mut out = res_init
                .map(|r| r.to_vec())
                .unwrap_or_else(|| vec![0.0f32; num_tokens * hidden_size]);
            for t in 0..num_tokens {
                let x_row = &x_host[t * hidden_size..(t + 1) * hidden_size];
                let mut scores: Vec<(usize, f64)> = (0..num_experts)
                    .map(|e| {
                        let z = logits_host[t * num_experts + e] as f64;
                        let p = 1.0 / (1.0 + (-z).exp());
                        (e, p)
                    })
                    .collect();
                scores.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
                let chosen = &scores[..top_k];
                let wsum: f64 = chosen.iter().map(|c| c.1).sum();
                let mut tok_sum = vec![0.0f64; hidden_size];
                for &(eid, prob) in chosen {
                    let wt = prob * (route_scale as f64) / wsum.max(1.0e-20);
                    let mut inter = vec![0.0f32; inter_size];
                    for (i, slot) in inter.iter_mut().enumerate() {
                        let g_row = &g_dq[(eid * inter_size + i) * hidden_size..][..hidden_size];
                        let u_row = &u_dq[(eid * inter_size + i) * hidden_size..][..hidden_size];
                        let g = dot_f64(x_row, g_row);
                        let u = dot_f64(x_row, u_row);
                        *slot = eval_act_f64(g, u, act) as f32;
                    }
                    for (h, acc) in tok_sum.iter_mut().enumerate() {
                        let d_row = &d_dq[(eid * hidden_size + h) * inter_size..][..inter_size];
                        *acc += dot_f64(&inter, d_row) * wt;
                    }
                }
                for (h, &v) in tok_sum.iter().enumerate() {
                    out[t * hidden_size + h] += v as f32;
                }
            }
            out
        }
        fn check_parity(got: &[f32], reference: &[f32], label: &str) {
            assert_eq!(got.len(), reference.len());
            let mut diff_sq = 0.0f64;
            let mut ref_sq = 0.0f64;
            let mut got_sq = 0.0f64;
            let mut dot = 0.0f64;
            for (&g, &r) in got.iter().zip(reference) {
                assert!(g.is_finite(), "{label}: non-finite GPU output {g}");
                let gf = g as f64;
                let rf = r as f64;
                diff_sq += (gf - rf) * (gf - rf);
                ref_sq += rf * rf;
                got_sq += gf * gf;
                dot += gf * rf;
            }
            let rel_l2 = (diff_sq.sqrt()) / ref_sq.sqrt().max(1.0e-12);
            let cos_sim = dot / (got_sq.sqrt() * ref_sq.sqrt()).max(1.0e-12);
            assert!(
                rel_l2 < 8.0e-3 && cos_sim > 0.9998,
                "{label}: rel_l2={rel_l2:.6} cos_sim={cos_sim:.6}"
            );
        }

        // Open device with all split MoE kernels plus the 4 new Q5 p4 kernels.
        let mut kernels: Vec<&'static str> = required_loop_ops_kernels();
        kernels.extend_from_slice(crate::metallib::MOE_SPLIT_GROUPED_KERNELS);
        kernels.extend_from_slice(MOE_SPLIT_Q5_P4_KERNELS);
        kernels.sort_unstable();
        kernels.dedup();
        let Ok(device) = Device::open(&kernels) else {
            return;
        };
        for &k in MOE_SPLIT_Q5_P4_KERNELS {
            assert!(
                device.pipelines.contains_key(k),
                "expected Q5 p4 pipeline {k} to be loaded"
            );
        }

        struct Q5Case {
            hidden_size: usize,
            inter_size: usize,
            num_experts: usize,
            token_counts: &'static [usize],
            unaligned_4b: bool,
            act: MoeActivationKind,
            use_residual: bool,
        }
        let route_scale = 1.25f32;
        let cases = [
            Q5Case {
                hidden_size: 2048,
                inter_size: 256,
                num_experts: 6,
                token_counts: &[1, 2, 3, 7, 8],
                unaligned_4b: false,
                act: MoeActivationKind::SwiGlu,
                use_residual: false,
            },
            Q5Case {
                hidden_size: 2048,
                inter_size: 512,
                num_experts: 6,
                token_counts: &[1, 2, 3, 7, 8],
                unaligned_4b: false,
                act: MoeActivationKind::SwiGlu,
                use_residual: false,
            },
            Q5Case {
                hidden_size: 2048,
                inter_size: 512,
                num_experts: 6,
                token_counts: &[1, 2, 3, 7, 8],
                unaligned_4b: true,
                act: MoeActivationKind::SwiGlu,
                use_residual: true,
            },
            // `% 1024 != 0` hidden tail (`2112 = 2*1024 + 64`) and partial 3rd tile
            // intermediate tail (`576 = 2*256 + 64`), both 16 B aligned and 4 B misaligned.
            Q5Case {
                hidden_size: 2112,
                inter_size: 576,
                num_experts: 6,
                token_counts: &[1, 2, 3, 7, 8],
                unaligned_4b: false,
                act: MoeActivationKind::SwiGlu,
                use_residual: false,
            },
            Q5Case {
                hidden_size: 2112,
                inter_size: 576,
                num_experts: 6,
                token_counts: &[1, 2, 3, 7, 8],
                unaligned_4b: true,
                act: MoeActivationKind::Situ {
                    gate_softcap: 30.0,
                    up_softcap: 30.0,
                },
                use_residual: true,
            },
            Q5Case {
                hidden_size: 2304,
                inter_size: 1152,
                num_experts: 4,
                token_counts: &[1, 2, 3, 8],
                unaligned_4b: true,
                act: MoeActivationKind::Situ {
                    gate_softcap: 30.0,
                    up_softcap: 30.0,
                },
                use_residual: false,
            },
            // Fallback when `I < 256` (must take legacy Q5 FP32 path cleanly).
            Q5Case {
                hidden_size: 256,
                inter_size: 128,
                num_experts: 6,
                token_counts: &[1, 4],
                unaligned_4b: true,
                act: MoeActivationKind::SwiGlu,
                use_residual: false,
            },
        ];

        for &Q5Case {
            hidden_size,
            inter_size,
            num_experts,
            token_counts,
            unaligned_4b,
            act,
            use_residual,
        } in &cases
        {
            let top_k = 2usize;
            let g_fix = make_q5_fixture(
                &device,
                num_experts * inter_size,
                hidden_size,
                1,
                unaligned_4b,
            );
            let u_fix = make_q5_fixture(
                &device,
                num_experts * inter_size,
                hidden_size,
                2,
                unaligned_4b,
            );
            let d_fix = make_q5_fixture(
                &device,
                num_experts * hidden_size,
                inter_size,
                3,
                unaligned_4b,
            );
            let w13 = MoeW13Weights::SplitAffine {
                bits: 5,
                gate_packed: &g_fix.packed,
                gate_scales: &g_fix.scales,
                gate_biases: &g_fix.biases,
                up_packed: &u_fix.packed,
                up_scales: &u_fix.scales,
                up_biases: &u_fix.biases,
            };
            let w2 = MoeExpertWeights::Affine {
                bits: 5,
                packed: &d_fix.packed,
                scales: &d_fix.scales,
                biases: &d_fix.biases,
            };
            let max_m = *token_counts.iter().max().unwrap();
            let ws = MoeGroupedWorkspace::allocate(
                &device,
                max_m.max(10),
                num_experts,
                top_k,
                hidden_size,
                inter_size,
            )
            .unwrap();

            for &num_tokens in token_counts {
                let x_host: Vec<f32> = (0..num_tokens * hidden_size)
                    .map(|i| (((i * 23 + 3) % 79) as f32) * 0.014 - 0.54)
                    .collect();
                let logits_host = build_skewed_logits(num_tokens, num_experts, top_k);
                let res_init: Vec<f32> = (0..num_tokens * hidden_size)
                    .map(|i| (((i * 17 + 5) % 53) as f32) * 0.02 - 0.5)
                    .collect();

                let x_buf = buf_f32(&device, &x_host);
                let logits_buf = buf_f32(&device, &logits_host);
                let out_buf = if use_residual {
                    buf_f32(&device, &res_init)
                } else {
                    device.buffer(num_tokens * hidden_size * 4).unwrap()
                };

                let enc = device.encode().unwrap();
                let ep = if use_residual {
                    MoeCombineEpilogue::ResidualAdd(&out_buf)
                } else {
                    MoeCombineEpilogue::PlainOut(&out_buf)
                };
                encode_moe_route_and_indirect_gemv_w13_with_epilogue(
                    &enc,
                    &logits_buf,
                    None,
                    MoeScoringKind::Sigmoid,
                    route_scale,
                    true,
                    &x_buf,
                    w13,
                    w2,
                    &ws,
                    num_tokens,
                    num_experts,
                    top_k,
                    hidden_size,
                    inter_size,
                    act,
                    ep,
                )
                .unwrap();
                enc.finish().unwrap();

                let got = out_buf.read_f32().unwrap();
                let reference = cpu_moe_ref_f64(
                    &x_host,
                    &logits_host,
                    &g_fix.dequant,
                    &u_fix.dequant,
                    &d_fix.dequant,
                    use_residual.then_some(res_init.as_slice()),
                    num_tokens,
                    num_experts,
                    top_k,
                    hidden_size,
                    inter_size,
                    route_scale,
                    act,
                );
                let label = format!(
                    "q5_p4 H={hidden_size} I={inter_size} M={num_tokens} unaligned={unaligned_4b}"
                );
                check_parity(&got, &reference, &label);

                // Real GPU negative control: swapping `gate` and `up` weights on
                // `H=2048, I=256, M=1` must break parity against the unswapped FP64 reference.
                if hidden_size == 2048 && inter_size == 256 && num_tokens == 1 {
                    let swapped_w13 = MoeW13Weights::SplitAffine {
                        bits: 5,
                        gate_packed: &u_fix.packed,
                        gate_scales: &u_fix.scales,
                        gate_biases: &u_fix.biases,
                        up_packed: &g_fix.packed,
                        up_scales: &g_fix.scales,
                        up_biases: &g_fix.biases,
                    };
                    let bad_out = device.buffer(num_tokens * hidden_size * 4).unwrap();
                    let enc_bad = device.encode().unwrap();
                    encode_moe_route_and_indirect_gemv_w13_with_epilogue(
                        &enc_bad,
                        &logits_buf,
                        None,
                        MoeScoringKind::Sigmoid,
                        route_scale,
                        true,
                        &x_buf,
                        swapped_w13,
                        w2,
                        &ws,
                        num_tokens,
                        num_experts,
                        top_k,
                        hidden_size,
                        inter_size,
                        act,
                        MoeCombineEpilogue::PlainOut(&bad_out),
                    )
                    .unwrap();
                    enc_bad.finish().unwrap();
                    let got_bad = bad_out.read_f32().unwrap();
                    let diff_sq: f64 = got_bad
                        .iter()
                        .zip(&reference)
                        .map(|(&a, &b)| {
                            let d = (a as f64) - (b as f64);
                            d * d
                        })
                        .sum();
                    let ref_sq: f64 = reference.iter().map(|&b| (b as f64) * (b as f64)).sum();
                    let rel_l2 = diff_sq.sqrt() / ref_sq.sqrt().max(1.0e-12);
                    assert!(
                        rel_l2 > 8.0e-3,
                        "negative control failed: swapped gate/up rel_l2={rel_l2}"
                    );
                }
            }

            // Also verify tiled `_r8` (`M = 10`, `force_tile_r8 = true`) on `H=2048, I=256`.
            if hidden_size == 2048 && inter_size == 256 {
                let num_tokens = 10usize;
                let x_host: Vec<f32> = (0..num_tokens * hidden_size)
                    .map(|i| (((i * 19 + 7) % 73) as f32) * 0.014 - 0.5)
                    .collect();
                let logits_host = build_skewed_logits(num_tokens, num_experts, top_k);
                let x_buf = buf_f32(&device, &x_host);
                let logits_buf = buf_f32(&device, &logits_host);
                let out_buf = device.buffer(num_tokens * hidden_size * 4).unwrap();
                let enc = device.encode().unwrap();
                encode_moe_route_and_tiled_r8_indirect_gemv_w13_with_epilogue(
                    &enc,
                    &logits_buf,
                    None,
                    MoeScoringKind::Sigmoid,
                    route_scale,
                    true,
                    &x_buf,
                    w13,
                    w2,
                    &ws,
                    num_tokens,
                    num_experts,
                    top_k,
                    hidden_size,
                    inter_size,
                    act,
                    MoeCombineEpilogue::PlainOut(&out_buf),
                )
                .unwrap();
                enc.finish().unwrap();
                let got = out_buf.read_f32().unwrap();
                let reference = cpu_moe_ref_f64(
                    &x_host,
                    &logits_host,
                    &g_fix.dequant,
                    &u_fix.dequant,
                    &d_fix.dequant,
                    None,
                    num_tokens,
                    num_experts,
                    top_k,
                    hidden_size,
                    inter_size,
                    route_scale,
                    act,
                );
                check_parity(&got, &reference, "q5_p4 tiled_r8 H=2048 I=256 M=10");
            }
        }

        // Verify graceful fallback when the 4 new Q5 p4 pipelines are NOT loaded.
        let mut legacy_kernels: Vec<&'static str> = required_loop_ops_kernels();
        legacy_kernels.extend(
            crate::metallib::MOE_SPLIT_GROUPED_KERNELS
                .iter()
                .copied()
                .filter(|k| !MOE_SPLIT_Q5_P4_KERNELS.contains(k)),
        );
        legacy_kernels.sort_unstable();
        legacy_kernels.dedup();
        if let Ok(legacy_dev) = Device::open(&legacy_kernels) {
            let (hidden_size, inter_size, num_experts, top_k) =
                (256usize, 256usize, 4usize, 2usize);
            let g_fix =
                make_q5_fixture(&legacy_dev, num_experts * inter_size, hidden_size, 11, true);
            let u_fix =
                make_q5_fixture(&legacy_dev, num_experts * inter_size, hidden_size, 12, true);
            let d_fix =
                make_q5_fixture(&legacy_dev, num_experts * hidden_size, inter_size, 13, true);
            let w13 = MoeW13Weights::SplitAffine {
                bits: 5,
                gate_packed: &g_fix.packed,
                gate_scales: &g_fix.scales,
                gate_biases: &g_fix.biases,
                up_packed: &u_fix.packed,
                up_scales: &u_fix.scales,
                up_biases: &u_fix.biases,
            };
            let w2 = MoeExpertWeights::Affine {
                bits: 5,
                packed: &d_fix.packed,
                scales: &d_fix.scales,
                biases: &d_fix.biases,
            };
            let ws = MoeGroupedWorkspace::allocate(
                &legacy_dev,
                4,
                num_experts,
                top_k,
                hidden_size,
                inter_size,
            )
            .unwrap();
            for &num_tokens in &[1usize, 4usize] {
                let x_host: Vec<f32> = (0..num_tokens * hidden_size)
                    .map(|i| (((i * 29 + 1) % 61) as f32) * 0.015 - 0.45)
                    .collect();
                let logits_host = build_skewed_logits(num_tokens, num_experts, top_k);
                let x_buf = buf_f32(&legacy_dev, &x_host);
                let logits_buf = buf_f32(&legacy_dev, &logits_host);
                let out_buf = legacy_dev.buffer(num_tokens * hidden_size * 4).unwrap();
                let enc = legacy_dev.encode().unwrap();
                encode_moe_route_and_indirect_gemv_w13_with_epilogue(
                    &enc,
                    &logits_buf,
                    None,
                    MoeScoringKind::Sigmoid,
                    route_scale,
                    true,
                    &x_buf,
                    w13,
                    w2,
                    &ws,
                    num_tokens,
                    num_experts,
                    top_k,
                    hidden_size,
                    inter_size,
                    MoeActivationKind::SwiGlu,
                    MoeCombineEpilogue::PlainOut(&out_buf),
                )
                .unwrap();
                enc.finish().unwrap();
                let got = out_buf.read_f32().unwrap();
                let reference = cpu_moe_ref_f64(
                    &x_host,
                    &logits_host,
                    &g_fix.dequant,
                    &u_fix.dequant,
                    &d_fix.dequant,
                    None,
                    num_tokens,
                    num_experts,
                    top_k,
                    hidden_size,
                    inter_size,
                    route_scale,
                    MoeActivationKind::SwiGlu,
                );
                check_parity(
                    &got,
                    &reference,
                    &format!("q5_p4 missing-pipeline fallback M={num_tokens}"),
                );
            }
        }
    }

    #[cfg(feature = "device-tests")]
    #[test]
    fn hc_up_gated_mix_q8_g64_r32_matches_fp64_reference_with_nan_tail_poisoning() {
        let Ok(device) = Device::open(&[
            HC_UP_GATED_MIX_Q8_G64_M16_KERNEL,
            HC_UP_GATED_MIX_Q8_G64_R32_KERNEL,
        ]) else {
            return;
        };
        if !device
            .pipelines
            .contains_key(HC_UP_GATED_MIX_Q8_G64_R32_KERNEL)
        {
            return;
        }
        assert!(
            device
                .max_threads_per_threadgroup(HC_UP_GATED_MIX_Q8_G64_R32_KERNEL)
                .unwrap_or(0)
                >= 128,
            "hc_up_gated_mix_q8_g64_r32 must support >= 128 threads/TG"
        );

        fn f32_to_f16_bits(v: f32) -> u16 {
            let bits = v.to_bits();
            let sign = ((bits >> 16) & 0x8000) as u16;
            let exp = ((bits >> 23) & 0xff) as i32 - 127;
            let mant = bits & 0x007f_ffff;
            if exp > 15 {
                return sign | 0x7bff;
            }
            if exp < -14 {
                return sign;
            }
            sign | (((exp + 15) as u16) << 10) | ((mant >> 13) as u16)
        }
        fn f16_to_f64(bits: u16) -> f64 {
            let sign = if (bits & 0x8000) != 0 { -1.0 } else { 1.0 };
            let exp = ((bits >> 10) & 0x1f) as i32;
            let mant = u32::from(bits & 0x03ff);
            if exp == 0 {
                sign * (f64::from(mant) / 1024.0) * 2.0f64.powi(-14)
            } else if exp == 31 {
                if mant == 0 {
                    sign * f64::INFINITY
                } else {
                    f64::NAN
                }
            } else {
                sign * (1.0 + f64::from(mant) / 1024.0) * 2.0f64.powi(exp - 15)
            }
        }
        fn bf16_to_f64(bits: u16) -> f64 {
            f64::from(f32::from_bits(u32::from(bits) << 16))
        }

        let hidden_size = 256usize;
        let lowrank = 128usize;
        let total_out = 4 * hidden_size;
        let groups = lowrank / 64;
        let words_per_row = groups * 16;
        let inv_num_streams = 0.25f32;

        let mut packed_host = vec![0u32; total_out * words_per_row];
        let mut scales_host = vec![0u16; total_out * groups];
        let mut biases_host = vec![0u16; total_out * groups];
        let mut dequant_w = vec![0.0f64; total_out * lowrank];
        let mut rng = 0x88_feed_cafe_0001u64;
        let mut next_u32 = || {
            rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1);
            (rng >> 32) as u32
        };

        for o in 0..total_out {
            for g in 0..groups {
                let sc_f = 0.002 + ((next_u32() % 17) as f32) * 0.0005;
                let bi_f = -0.25 + ((next_u32() % 31) as f32) * 0.016;
                let sc_b = f32_to_bf16_bits(sc_f);
                let bi_b = f32_to_bf16_bits(bi_f);
                scales_host[o * groups + g] = sc_b;
                biases_host[o * groups + g] = bi_b;
                let sc = bf16_to_f64(sc_b);
                let bi = bf16_to_f64(bi_b);
                for w in 0..16 {
                    let word = next_u32();
                    packed_host[o * words_per_row + g * 16 + w] = word;
                    for b in 0..4 {
                        let q = ((word >> (b * 8)) & 0xff) as f64;
                        dequant_w[o * lowrank + g * 64 + w * 4 + b] = q * sc + bi;
                    }
                }
            }
        }
        let packed_buf = buf_u32(&device, &packed_host);
        let scales_buf = buf_u16(&device, &scales_host);
        let biases_buf = buf_u16(&device, &biases_host);

        for &rows in &[17usize, 23, 31, 32] {
            // Allocate 32 rows and poison rows `rows..32` with FP16 quiet NaN (`0x7E00`).
            let mut down_h = vec![0x7E00u16; 32 * lowrank];
            for v in down_h.iter_mut().take(rows * lowrank) {
                let f = ((next_u32() % 2001) as f32 - 1000.0) * 0.001;
                *v = f32_to_f16_bits(f);
            }
            let normed_host: Vec<f32> = (0..rows * total_out)
                .map(|_| ((next_u32() % 2001) as f32 - 1000.0) * 0.001)
                .collect();

            let down_buf = buf_u16(&device, &down_h);
            let normed_buf = buf_f32(&device, &normed_host);

            let mut ref_mixed = vec![0.0f64; rows * hidden_size];
            for r in 0..rows {
                for c in 0..hidden_size {
                    let mut sum = 0.0f64;
                    for s in 0..4 {
                        let o = s * hidden_size + c;
                        let mut dot = 0.0f64;
                        for k in 0..lowrank {
                            dot += f16_to_f64(down_h[r * lowrank + k]) * dequant_w[o * lowrank + k];
                        }
                        let gate = 1.0f64 / (1.0f64 + (-dot).exp());
                        let n_val = f64::from(normed_host[(r * 4 + s) * hidden_size + c]);
                        sum += gate * n_val;
                    }
                    ref_mixed[r * hidden_size + c] = sum * f64::from(inv_num_streams);
                }
            }

            for with_half in [false, true] {
                let mixed_out = device.buffer(rows * hidden_size * 4).unwrap();
                let mixed_half = with_half.then(|| device.buffer(rows * hidden_size * 2).unwrap());
                let enc = device.encode().unwrap();
                encode_hc_up_gated_mix_q8_g64_r32(
                    &enc,
                    rows,
                    hidden_size,
                    lowrank,
                    inv_num_streams,
                    &down_buf,
                    &packed_buf,
                    &scales_buf,
                    &biases_buf,
                    &normed_buf,
                    &mixed_out,
                    mixed_half.as_ref(),
                )
                .unwrap();
                enc.finish().unwrap();

                let got = mixed_out.read_f32().unwrap();
                for (i, (&g, &w)) in got.iter().zip(ref_mixed.iter()).enumerate() {
                    assert!(
                        g.is_finite(),
                        "hc_up_gated_mix_q8_g64_r32(rows={rows},half={with_half})[{i}] non-finite: {g}"
                    );
                    let err = (f64::from(g) - w).abs();
                    assert!(
                        err <= 2e-3 + 2e-3 * w.abs(),
                        "hc_up_gated_mix_q8_g64_r32(rows={rows},half={with_half})[{i}] got={g} ref={w} err={err}"
                    );
                }
                if let Some(mh_buf) = &mixed_half {
                    let bytes = mh_buf.read_range(0, rows * hidden_size * 2).unwrap();
                    for (i, chunk) in bytes.as_chunks::<2>().0.iter().enumerate() {
                        let g = f16_to_f64(u16::from_le_bytes(*chunk));
                        let w = ref_mixed[i];
                        assert!(
                            g.is_finite(),
                            "hc_up_gated_mix_q8_g64_r32 half(rows={rows})[{i}] non-finite: {g}"
                        );
                        assert!(
                            (g - w).abs() <= 3e-3 + 3e-3 * w.abs(),
                            "hc_up_gated_mix_q8_g64_r32 half(rows={rows})[{i}] got={g} ref={w}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn moe_route_topk_plan_tensor_4b_small_fuses_32_tokens_top8() {
        let mut kernels: Vec<&'static str> = required_loop_ops_kernels();
        kernels.extend_from_slice(EXTRA_SMALL_M_KERNELS);
        kernels.sort_unstable();
        kernels.dedup();
        let Ok(device) = Device::open(&kernels) else {
            return;
        };
        if !device.supports_moe_tensor_gemm()
            || !device
                .pipelines
                .contains_key(MOE_ROUTE_TOPK_PLAN_TENSOR_4B_SMALL_F32_KERNEL)
        {
            return;
        }

        let num_tokens = 32usize;
        let num_experts = 16usize;
        let top_k = 8usize;
        let hidden_size = 128usize;
        let inter_size = 64usize;
        let route_scale = 1.25f32;

        let mut rng = 0x32_0008_face_9999u64;
        let mut next_f32 = |scale: f32| -> f32 {
            rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1);
            let u = ((rng >> 33) as u32) as f32 / (u32::MAX as f32 * 0.5);
            (u - 1.0) * scale
        };
        let quantize_q4 = |rows: usize, cols: usize, next_f32: &mut dyn FnMut(f32) -> f32| {
            let groups = cols / 64;
            let words_per_row = groups * 8;
            let mut packed = vec![0u32; rows * words_per_row];
            let mut scales = vec![0u16; rows * groups];
            let mut biases = vec![0u16; rows * groups];
            let mut dequant = vec![0.0f64; rows * cols];
            for r in 0..rows {
                for g in 0..groups {
                    let sc_b = f32_to_bf16_bits(0.02 + next_f32(0.01).abs());
                    let bi_b = f32_to_bf16_bits(-0.15 + next_f32(0.05));
                    scales[r * groups + g] = sc_b;
                    biases[r * groups + g] = bi_b;
                    let sc = f64::from(f32::from_bits(u32::from(sc_b) << 16));
                    let bi = f64::from(f32::from_bits(u32::from(bi_b) << 16));
                    for w in 0..8 {
                        let mut word = 0u32;
                        for n in 0..8 {
                            let q = (((r * 7 + g * 13 + w * 5 + n * 3) % 16) as u32) & 0xf;
                            word |= q << (n * 4);
                            dequant[r * cols + g * 64 + w * 8 + n] = f64::from(q) * sc + bi;
                        }
                        packed[r * words_per_row + g * 8 + w] = word;
                    }
                }
            }
            (
                buf_u32(&device, &packed),
                buf_u16(&device, &scales),
                buf_u16(&device, &biases),
                dequant,
            )
        };

        let (w13_p, w13_s, w13_b, w13_dq) =
            quantize_q4(num_experts * 2 * inter_size, hidden_size, &mut next_f32);
        let (w2_p, w2_s, w2_b, w2_dq) =
            quantize_q4(num_experts * hidden_size, inter_size, &mut next_f32);

        let x_host: Vec<f32> = (0..num_tokens * hidden_size)
            .map(|_| next_f32(0.5))
            .collect();
        let logits_host: Vec<f32> = (0..num_tokens * num_experts)
            .map(|_| next_f32(2.0))
            .collect();
        let x_buf = buf_f32(&device, &x_host);
        let logits_buf = buf_f32(&device, &logits_host);
        let out_buf = device.buffer(num_tokens * hidden_size * 4).unwrap();

        let ws = MoeGroupedWorkspace::allocate(
            &device,
            num_tokens,
            num_experts,
            top_k,
            hidden_size,
            inter_size,
        )
        .unwrap();
        let scratch =
            MoeTensorPrefillScratch::allocate(&device, num_tokens, top_k, hidden_size).unwrap();

        let w13 = MoeW13Weights::Interleaved(MoeExpertWeights::Affine {
            bits: 4,
            packed: &w13_p,
            scales: &w13_s,
            biases: &w13_b,
        });
        let w2 = MoeExpertWeights::Affine {
            bits: 4,
            packed: &w2_p,
            scales: &w2_s,
            biases: &w2_b,
        };

        let instrument = std::sync::Arc::new(crate::attribution::Instrument::new());
        let setting = crate::attribution::Setting {
            instrument: instrument.clone(),
            split: crate::attribution::Split::Off,
            wait_each: false,
        };
        crate::attribution::with_setting(setting, || {
            let enc = device.encode().unwrap();
            encode_moe_route_and_bucketed_gemm_tensor_w13_with_x_half_act_epilogue(
                &enc,
                &logits_buf,
                None,
                MoeScoringKind::Softmax,
                route_scale,
                true,
                &x_buf,
                None,
                w13,
                w2,
                &ws,
                &scratch,
                num_tokens,
                num_experts,
                top_k,
                hidden_size,
                inter_size,
                MoeActivationKind::SwiGlu,
                MoeCombineEpilogue::PlainOut(&out_buf),
            )
            .unwrap();
            enc.finish().unwrap();
        });

        let forwards = instrument.take_forwards();
        let dispatches = &forwards[0].kernel_dispatches;
        assert_eq!(
            dispatches
                .get(MOE_ROUTE_TOPK_PLAN_TENSOR_4B_SMALL_F32_KERNEL)
                .copied()
                .unwrap_or(0),
            1,
            "num_tokens=32 top_k=8 (total_assign=256<=512) must dispatch fused route+plan: {dispatches:?}"
        );
        assert_eq!(
            dispatches
                .get(MOE_PLAN_TENSOR_4B_SMALL_KERNEL)
                .copied()
                .unwrap_or(0),
            0,
            "fused route+plan must NOT also dispatch standalone moe_plan_tensor_4b_small: {dispatches:?}"
        );

        // FP64 CPU reference for softmax top-k routing + SwiGLU MoE.
        let mut expected = vec![0.0f64; num_tokens * hidden_size];
        for t in 0..num_tokens {
            let row = &logits_host[t * num_experts..(t + 1) * num_experts];
            let max_l = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let exps: Vec<f64> = row.iter().map(|&z| f64::from((z - max_l).exp())).collect();
            let inv_sum = 1.0 / exps.iter().sum::<f64>();
            let probs: Vec<f64> = exps.iter().map(|&e| e * inv_sum).collect();
            let mut order: Vec<usize> = (0..num_experts).collect();
            order.sort_by(|&a, &b| probs[b].total_cmp(&probs[a]).then_with(|| a.cmp(&b)));
            let top = &order[..top_k];
            let wsum: f64 = top.iter().map(|&e| probs[e]).sum();
            for &e in top {
                let w_e = probs[e] * f64::from(route_scale) / wsum.max(1.0e-20);
                let mut act = vec![0.0f64; inter_size];
                for (i, slot) in act.iter_mut().enumerate() {
                    let mut g = 0.0f64;
                    let mut u = 0.0f64;
                    let g_row = (e * 2 * inter_size + 2 * i) * hidden_size;
                    let u_row = g_row + hidden_size;
                    for k in 0..hidden_size {
                        let xv = f64::from(x_host[t * hidden_size + k]);
                        g += xv * w13_dq[g_row + k];
                        u += xv * w13_dq[u_row + k];
                    }
                    *slot = (g / (1.0 + (-g).exp())) * u;
                }
                for h in 0..hidden_size {
                    let d_row = (e * hidden_size + h) * inter_size;
                    let mut y = 0.0f64;
                    for (i, &a) in act.iter().enumerate() {
                        y += a * w2_dq[d_row + i];
                    }
                    expected[t * hidden_size + h] += w_e * y;
                }
            }
        }

        let got = out_buf.read_f32().unwrap();
        let max_ref = expected.iter().map(|v| v.abs()).fold(1.0f64, f64::max);
        let mut max_rel = 0.0f64;
        for (i, (&g, &w)) in got.iter().zip(expected.iter()).enumerate() {
            assert!(
                g.is_finite(),
                "moe fused route+plan M=32[{i}] non-finite: {g}"
            );
            let rel = (f64::from(g) - w).abs() / max_ref;
            if rel > max_rel {
                max_rel = rel;
            }
        }
        assert!(
            max_rel <= 5e-3,
            "moe fused route+plan M=32 top_k=8 max_rel={max_rel:.4e} > 5e-3"
        );
    }

    #[test]
    fn moe_block_coreset_params_and_validation_enforced() {
        assert_eq!(std::mem::size_of::<MoeBlockCoresetParams>(), 64);
        let Ok(dev) = Device::open(&[MOE_BLOCK_CORESET_MASK_F32_KERNEL]) else {
            return;
        };
        let block_len = 16usize;
        let num_experts = 256usize;
        let logits = dev
            .buffer(block_len * num_experts * std::mem::size_of::<f32>())
            .unwrap();
        let tiny = dev.buffer(8).unwrap();
        let masks_ok = [0xFFFFu32];
        let base = MoeBlockCoresetLaunch {
            in_logits: &logits,
            out_logits: &logits,
            valid_masks: &masks_ok,
            extra_valid_masks_buf: None,
            block_len,
            num_experts,
            top_k: 8,
            top_p: 0.9,
            eps: DEFAULT_MOE_CORESET_EPS,
        };
        let enc = dev.encode().unwrap();
        assert!(encode_moe_block_coreset_mask(
            &enc,
            &MoeBlockCoresetLaunch {
                valid_masks: &[],
                ..base
            }
        )
        .is_err());
        assert!(encode_moe_block_coreset_mask(
            &enc,
            &MoeBlockCoresetLaunch {
                block_len: 0,
                ..base
            }
        )
        .is_err());
        assert!(encode_moe_block_coreset_mask(
            &enc,
            &MoeBlockCoresetLaunch {
                block_len: 33,
                ..base
            }
        )
        .is_err());
        assert!(encode_moe_block_coreset_mask(
            &enc,
            &MoeBlockCoresetLaunch {
                top_p: 1.01,
                ..base
            }
        )
        .is_err());
        assert!(encode_moe_block_coreset_mask(
            &enc,
            &MoeBlockCoresetLaunch {
                top_p: f32::NAN,
                ..base
            }
        )
        .is_err());
        assert!(encode_moe_block_coreset_mask(
            &enc,
            &MoeBlockCoresetLaunch {
                valid_masks: &[0xFFFF; 9],
                ..base
            }
        )
        .is_err());
        assert!(matches!(
            encode_moe_block_coreset_mask(
                &enc,
                &MoeBlockCoresetLaunch {
                    out_logits: &tiny,
                    ..base
                }
            ),
            Err(GpuError::RangeOutOfBounds { .. })
        ));
        drop(enc);

        let max_tg = dev
            .max_threads_per_threadgroup(MOE_BLOCK_CORESET_MASK_F32_KERNEL)
            .expect("missing moe_block_coreset_mask_f32 PSO");
        assert!(max_tg >= 256);
    }

    #[test]
    fn test_moe_w4a8_m64_m128_bit_exact_determinism() {
        const NUM_EXPERTS: usize = 256;
        const TOP_K: usize = 8;
        const HIDDEN_SIZE: usize = 2048;
        const INTER_SIZE: usize = 512;
        const MAX_TOKENS: usize = 2048;
        const ITERS: usize = 32;

        let Ok(device) = Device::open(&required_loop_ops_kernels()) else {
            return;
        };
        if !device.supports_moe_tensor_gemm() || !device.supports_w4a8_tensor_matmul() {
            return;
        }

        let make_q4_bufs = |rows: usize, in_f: usize, seed: u64, scale_amp: f32| {
            let groups = in_f / 64;
            let mut packed = vec![0u32; rows * groups * 8];
            let mut scales = vec![0u16; rows * groups];
            let mut biases = vec![0u16; rows * groups];
            let mut st = seed ^ 0x9E37_79B9_7F4A_7C15u64;
            for r in 0..rows {
                for g in 0..groups {
                    st = st.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
                    let sc = scale_amp * (0.5 + (((st >> 32) & 0xFF) as f32) / 255.0);
                    scales[r * groups + g] = f32_to_bf16_bits(sc);
                    biases[r * groups + g] = f32_to_bf16_bits(-7.5 * sc);
                    let p_base = (r * groups + g) * 8;
                    for w in 0..8 {
                        st = st.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
                        packed[p_base + w] = (st >> 16) as u32;
                    }
                }
            }
            (
                buf_u32(&device, &packed),
                buf_u16(&device, &scales),
                buf_u16(&device, &biases),
            )
        };

        let (w2_p, w2_s, w2_b) = make_q4_bufs(NUM_EXPERTS * HIDDEN_SIZE, INTER_SIZE, 0x33, 0.03);
        let w2 = MoeExpertWeights::Affine {
            bits: 4,
            packed: &w2_p,
            scales: &w2_s,
            biases: &w2_b,
        };

        let mut ws = MoeGroupedWorkspace::allocate(
            &device,
            MAX_TOKENS,
            NUM_EXPERTS,
            TOP_K,
            HIDDEN_SIZE,
            INTER_SIZE,
        )
        .unwrap();
        let scratch = MoeTensorPrefillScratch::allocate_with_inter(
            &device,
            MAX_TOKENS,
            TOP_K,
            HIDDEN_SIZE,
            INTER_SIZE,
        )
        .unwrap();

        let mut x_host = vec![0.0f32; MAX_TOKENS * HIDDEN_SIZE];
        let mut st = 0xD1B5_4A32_D192_ED03u64;
        for v in &mut x_host {
            st = st.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
            let unit = (((st >> 40) & 0xFF_FFFF) as f32) / ((1u32 << 24) as f32);
            *v = (unit * 2.0 - 1.0) * 1.5;
        }
        let x_buf = buf_f32(&device, &x_host);
        let out_buf = device.buffer(MAX_TOKENS * HIDDEN_SIZE * 4).unwrap();

        // Cover m64_partial (40 rows/expert x 256 tiles), m64_full (64 rows/expert x 256 tiles),
        // m128_partial (80 rows/expert x 128 tiles), and m128_full (128 rows/expert x 128 tiles).
        let regimes: &[(&str, usize, usize)] = &[
            ("m64_partial", 1280, 256),
            ("m64_full", 2048, 256),
            ("m128_partial", 1280, 128),
            ("m128_full", 2048, 128),
        ];

        let mut run_determinism = |layout_name: &str, w13: MoeW13Weights<'_>| {
            for &(regime_name, num_tokens, active_experts) in regimes {
                let total_assign = num_tokens * TOP_K;
                let mut topk_ids = vec![0u32; total_assign];
                let mut topk_wts = vec![0.0f32; total_assign];
                for tok in 0..num_tokens {
                    for k in 0..TOP_K {
                        topk_ids[tok * TOP_K + k] = ((tok * TOP_K + k) % active_experts) as u32;
                        topk_wts[tok * TOP_K + k] = 1.0 / (TOP_K as f32);
                    }
                }
                let ids_bytes: Vec<u8> = topk_ids.iter().flat_map(|v| v.to_le_bytes()).collect();
                let wts_bytes: Vec<u8> = topk_wts.iter().flat_map(|v| v.to_le_bytes()).collect();
                ws.topk_ids.write_range(0, &ids_bytes).unwrap();
                ws.topk_weights.write_range(0, &wts_bytes).unwrap();

                let out_bytes = num_tokens * HIDDEN_SIZE * 4;
                let inter_bytes = total_assign * INTER_SIZE * 2;
                let mut ref_out: Vec<u8> = Vec::new();
                let mut ref_inter: Vec<u8> = Vec::new();

                for iter in 0..ITERS {
                    let enc = device.encode().unwrap();
                    encode_moe_bucketed_gemm_tensor_w4a8_w13_with_epilogue(
                        &enc,
                        &x_buf,
                        w13,
                        w2,
                        &ws,
                        &scratch,
                        num_tokens,
                        NUM_EXPERTS,
                        TOP_K,
                        HIDDEN_SIZE,
                        INTER_SIZE,
                        MoeActivationKind::SwiGlu,
                        MoeCombineEpilogue::PlainOut(&out_buf),
                    )
                    .unwrap();
                    enc.finish().unwrap();

                    let cur_inter = ws.inter_buf.read_range(0, inter_bytes).unwrap();
                    let cur_out = out_buf.read_range(0, out_bytes).unwrap();
                    if iter == 0 {
                        ref_inter = cur_inter;
                        ref_out = cur_out;
                    } else {
                        if cur_inter != ref_inter {
                            let diff_bytes = cur_inter
                                .iter()
                                .zip(ref_inter.iter())
                                .filter(|(a, b)| a != b)
                                .count();
                            panic!(
                                "{layout_name} {regime_name} (M={num_tokens}) non-deterministic inter_buf on iter {iter}: {diff_bytes}/{} bytes differ",
                                ref_inter.len()
                            );
                        }
                        if cur_out != ref_out {
                            let diff_bytes = cur_out
                                .iter()
                                .zip(ref_out.iter())
                                .filter(|(a, b)| a != b)
                                .count();
                            panic!(
                                "{layout_name} {regime_name} (M={num_tokens}) non-deterministic out on iter {iter}: {diff_bytes}/{} bytes differ",
                                ref_out.len()
                            );
                        }
                    }
                }
            }
        };

        {
            let (gp, gs, gb) = make_q4_bufs(NUM_EXPERTS * INTER_SIZE, HIDDEN_SIZE, 0x11, 0.04);
            let (up, us, ub) = make_q4_bufs(NUM_EXPERTS * INTER_SIZE, HIDDEN_SIZE, 0x22, 0.04);
            let w13_split = MoeW13Weights::SplitAffine {
                bits: 4,
                gate_packed: &gp,
                gate_scales: &gs,
                gate_biases: &gb,
                up_packed: &up,
                up_scales: &us,
                up_biases: &ub,
            };
            run_determinism("SplitAffine", w13_split);
        }

        {
            let (w13_p, w13_s, w13_b) =
                make_q4_bufs(NUM_EXPERTS * 2 * INTER_SIZE, HIDDEN_SIZE, 0x44, 0.04);
            let w13_inter = MoeW13Weights::Interleaved(MoeExpertWeights::Affine {
                bits: 4,
                packed: &w13_p,
                scales: &w13_s,
                biases: &w13_b,
            });
            run_determinism("Interleaved", w13_inter);
        }
    }

    #[test]
    fn default_moe_q4_fp16_m128_cut_is_invariant_across_pool_slot_counts() {
        // On narrow-intermediate sparse MoE (`E = 256, top_k = 8, inter = 512`), `w13_gx = 16 <= 16`.
        // At `M = 158`, layer-wide `total_assign = 1264 < 256 * 24 = 6144`, so `FullResident`
        // disables `m128` (`u32::MAX`). Computing the cutoff from `logical_num_experts = 256`
        // keeps `m128` off regardless of pool slot count; using a tiny `slot_count = 8` without
        // `logical_num_experts` would erroneously drop `m128_cut` to `64`.
        assert_eq!(default_moe_q4_fp16_m128_cut(158, 256, 8, 512), u32::MAX);
        assert_eq!(default_moe_q4_fp16_m128_cut(158, 8, 8, 512), 64);
        assert_eq!(default_moe_q4_fp16_m128_cut(158, 61, 8, 512), u32::MAX);
        // Once layer-wide average tokens/expert reaches >= 24 (`M >= 768` at `E=256, k=8`),
        // `m128` engages (`88` for `M >= 700`) consistently for both resident and streamed pools.
        assert_eq!(default_moe_q4_fp16_m128_cut(768, 256, 8, 512), 88);
        // Wider intermediate (`inter = 1024 -> w13_gx = 32 > 16`) always uses `m128 = 64`.
        assert_eq!(default_moe_q4_fp16_m128_cut(158, 256, 8, 1024), 64);
    }

    #[test]
    fn streamed_wave_tensor_q4_options_match_resident_bit_exact() {
        let Ok(device) = Device::open(&required_loop_ops_kernels()) else {
            return;
        };
        if !device.supports_moe_tensor_gemm() {
            return;
        }
        let has_chained_r8 = device
            .pipelines
            .contains_key(MOE_SPLIT_Q4_CHAINED_TENSOR_SK4_R8_KERNEL);

        let num_experts = 16usize;
        let logical_experts = 256usize;
        let slot_count = 8usize; // tight `slot_count == top_k`
        let top_k = 8usize;
        let hidden = 256usize;
        let inter = 512usize;
        let max_tokens = 96usize;

        let x_host: Vec<f32> = (0..max_tokens * hidden)
            .map(|i| (((i * 37 + 13) % 997) as f32 / 997.0) * 4.0 - 2.0)
            .collect();
        let x_full = buf_f32(&device, &x_host);

        let pack_q4 = |rows: usize, cols: usize, seed: u32| -> (Buffer, Buffer, Buffer) {
            let g = cols / 64;
            let p: Vec<u32> = (0..rows * g * 8)
                .map(|i| (i as u32).wrapping_mul(0x9e37_79b9).wrapping_add(seed))
                .collect();
            let s: Vec<u16> = (0..rows * g)
                .map(|i| f32_to_bf16_bits(0.01 + ((i % 7) as f32) * 0.003))
                .collect();
            let b: Vec<u16> = (0..rows * g)
                .map(|i| f32_to_bf16_bits(-0.04 - ((i % 5) as f32) * 0.01))
                .collect();
            (
                buf_u32(&device, &p),
                buf_u16(&device, &s),
                buf_u16(&device, &b),
            )
        };
        let (gp, gs, gb) = pack_q4(num_experts * inter, hidden, 1);
        let (up, us, ub) = pack_q4(num_experts * inter, hidden, 2);
        let (dp, ds, db) = pack_q4(num_experts * hidden, inter, 3);

        let expert_w13_packed_bytes = inter * (hidden / 64) * 32;
        let expert_w13_sb_bytes = inter * (hidden / 64) * 2;
        let expert_w2_packed_bytes = hidden * (inter / 64) * 32;
        let expert_w2_sb_bytes = hidden * (inter / 64) * 2;

        // Slice out Wave 0 (`experts 0..8`) and Wave 1 (`experts 8..16`) into 8-slot buffers.
        let slice_wave = |wave_idx: usize| {
            let e0 = wave_idx * slot_count;
            let w13_p_off = e0 * expert_w13_packed_bytes;
            let w13_sb_off = e0 * expert_w13_sb_bytes;
            let w2_p_off = e0 * expert_w2_packed_bytes;
            let w2_sb_off = e0 * expert_w2_sb_bytes;
            (
                device
                    .buffer_view(&gp, w13_p_off, slot_count * expert_w13_packed_bytes)
                    .unwrap(),
                device
                    .buffer_view(&gs, w13_sb_off, slot_count * expert_w13_sb_bytes)
                    .unwrap(),
                device
                    .buffer_view(&gb, w13_sb_off, slot_count * expert_w13_sb_bytes)
                    .unwrap(),
                device
                    .buffer_view(&up, w13_p_off, slot_count * expert_w13_packed_bytes)
                    .unwrap(),
                device
                    .buffer_view(&us, w13_sb_off, slot_count * expert_w13_sb_bytes)
                    .unwrap(),
                device
                    .buffer_view(&ub, w13_sb_off, slot_count * expert_w13_sb_bytes)
                    .unwrap(),
                device
                    .buffer_view(&dp, w2_p_off, slot_count * expert_w2_packed_bytes)
                    .unwrap(),
                device
                    .buffer_view(&ds, w2_sb_off, slot_count * expert_w2_sb_bytes)
                    .unwrap(),
                device
                    .buffer_view(&db, w2_sb_off, slot_count * expert_w2_sb_bytes)
                    .unwrap(),
            )
        };
        let w0_bufs = slice_wave(0);
        let w1_bufs = slice_wave(1);
        let full_w13 = MoeW13Weights::SplitAffine {
            bits: 4,
            gate_packed: &gp,
            gate_scales: &gs,
            gate_biases: &gb,
            up_packed: &up,
            up_scales: &us,
            up_biases: &ub,
        };
        let full_w2 = MoeExpertWeights::Affine {
            bits: 4,
            packed: &dp,
            scales: &ds,
            biases: &db,
        };

        let ws_res =
            MoeGroupedWorkspace::allocate(&device, max_tokens, num_experts, top_k, hidden, inter)
                .unwrap();
        let ws_wave =
            MoeGroupedWorkspace::allocate(&device, max_tokens, slot_count, top_k, hidden, inter)
                .unwrap();
        let scratch =
            MoeTensorPrefillScratch::allocate_with_inter(&device, max_tokens, top_k, hidden, inter)
                .unwrap();
        let mut stream_ws =
            crate::nn::moe_pool::MoeStreamWorkspace::allocate(&device, max_tokens, top_k, hidden)
                .unwrap();
        let counters_bytes = moe_chained_r8_counters_bytes(num_experts, hidden).unwrap();
        let counters = buf_u32(&device, &vec![0u32; counters_bytes / 4]);

        // Exercise 3 regimes:
        // 1. `M = 96` (skewed router-sink > 64 rows on expert 0 -> tests `logical_num_experts`
        //    keeping `m128` off across `slot_count = 8` waves).
        // 2. `M = 48` (in `33..=63` -> tests `allow_only_m16_up_to_63`).
        // 3. `M = 8`  (in `2..=8` with mixed `row_count = 1..=8` -> tests `chained_r8` wave
        //    parity and counter self-reset).
        for &(tokens, allow_only_m16, use_chained) in &[
            (96usize, false, false),
            (48, true, false),
            (8, true, has_chained_r8),
        ] {
            let total_assign = tokens * top_k;
            let mut topk_ids = Vec::with_capacity(total_assign);
            let mut topk_wts = Vec::with_capacity(total_assign);
            for t in 0..tokens {
                // Expert 0 gets all `tokens` rows (`96 > 64` router-sink!); remaining 7 slots
                // span both Wave 0 (`0..8`) and Wave 1 (`8..16`).
                let row_eids = [
                    0u32,
                    1 + (t % 7) as u32,
                    8 + (t % 8) as u32,
                    ((t + 2) % 7 + 1) as u32,
                    8 + ((t + 3) % 8) as u32,
                    ((t + 5) % 7 + 1) as u32,
                    8 + ((t + 5) % 8) as u32,
                    ((t + 6) % 7 + 1) as u32,
                ];
                // Ensure distinct experts per token.
                let mut seen = [false; 16];
                let mut picked = Vec::with_capacity(top_k);
                for &e in &row_eids {
                    if !seen[e as usize] {
                        seen[e as usize] = true;
                        picked.push(e);
                    }
                }
                for e in 0..num_experts as u32 {
                    if picked.len() == top_k {
                        break;
                    }
                    if !seen[e as usize] {
                        seen[e as usize] = true;
                        picked.push(e);
                    }
                }
                for (k, &e) in picked.iter().enumerate() {
                    topk_ids.push(e);
                    topk_wts.push((k + 1) as f32 / 36.0);
                }
            }

            let x_view = device
                .buffer_view(&x_full, 0, tokens * hidden * size_of::<f32>())
                .unwrap();
            ws_res.topk_ids.clone().write_u32(&topk_ids).unwrap();
            ws_res.topk_weights.clone().write_f32(&topk_wts).unwrap();
            ws_wave.topk_weights.clone().write_f32(&topk_wts).unwrap();

            let out_res = device.buffer(tokens * hidden * size_of::<f32>()).unwrap();
            let out_wave = device.buffer(tokens * hidden * size_of::<f32>()).unwrap();

            let opts = MoeTensorDispatchOptions {
                logical_num_experts: Some(logical_experts),
                allow_only_m16_up_to_63: allow_only_m16,
                chained_counters: use_chained.then_some(&counters),
            };

            // Resident single-pass reference (with matching `logical_num_experts` / `only_m16` /
            // `chained_r8` schedule).
            let enc = device.encode().unwrap();
            encode_moe_bucketed_gemm_tensor_w13_with_options(
                &enc,
                &x_view,
                None,
                full_w13,
                full_w2,
                &ws_res,
                &scratch,
                tokens,
                num_experts,
                top_k,
                hidden,
                inter,
                MoeActivationKind::SwiGlu,
                MoeCombineEpilogue::PlainOut(&out_res),
                opts,
            )
            .unwrap();
            enc.finish().unwrap();

            // Multi-wave streamed path across 2 waves of `slot_count = 8` slots.
            let enc = device.encode_plain().unwrap();
            let mut ey_bf16 = false;
            for (w_idx, bufs) in [(0usize, &w0_bufs), (1usize, &w1_bufs)] {
                let lo = (w_idx * slot_count) as u32;
                let hi = lo + slot_count as u32;
                let mut w_slots = Vec::with_capacity(total_assign);
                let mut w_assign = 0usize;
                for &eid in &topk_ids {
                    if eid >= lo && eid < hi {
                        w_slots.push(eid - lo);
                        w_assign += 1;
                    } else {
                        w_slots.push(crate::nn::moe_pool::SLOT_ABSENT);
                    }
                }
                stream_ws.write_wave_topk_ids(w_idx, &w_slots).unwrap();
                let w_topk = stream_ws.wave_topk_buffer(w_idx);
                let w13_w = MoeW13Weights::SplitAffine {
                    bits: 4,
                    gate_packed: &bufs.0,
                    gate_scales: &bufs.1,
                    gate_biases: &bufs.2,
                    up_packed: &bufs.3,
                    up_scales: &bufs.4,
                    up_biases: &bufs.5,
                };
                let w2_w = MoeExpertWeights::Affine {
                    bits: 4,
                    packed: &bufs.6,
                    scales: &bufs.7,
                    biases: &bufs.8,
                };
                ey_bf16 = encode_moe_bucketed_gemm_tensor_w13_wave_with_options(
                    &enc,
                    w_topk,
                    &x_view,
                    None,
                    w13_w,
                    w2_w,
                    &ws_wave,
                    &scratch,
                    tokens,
                    slot_count,
                    top_k,
                    w_assign,
                    hidden,
                    inter,
                    MoeActivationKind::SwiGlu,
                    opts,
                )
                .unwrap();
                if w_assign > 0 {
                    stream_ws
                        .encode_scatter_wave_y(
                            &enc,
                            w_topk,
                            &ws_wave.assign_to_grouped,
                            &ws_wave.expert_y,
                            total_assign,
                            hidden,
                            ey_bf16,
                        )
                        .unwrap();
                }
            }
            encode_moe_combine_canonical(
                &enc,
                &stream_ws.wave_expert_y,
                &stream_ws.identity_assign_to_grouped,
                tokens,
                hidden,
                top_k,
                ey_bf16,
                MoeCombineEpilogue::PlainOut(&out_wave),
            )
            .unwrap();
            enc.finish().unwrap();

            let res_vals = out_res.read_f32().unwrap();
            let wave_vals = out_wave.read_f32().unwrap();
            let bit_diffs = res_vals
                .iter()
                .zip(wave_vals.iter())
                .filter(|(a, b)| a.to_bits() != b.to_bits())
                .count();
            assert_eq!(
                bit_diffs, 0,
                "multi-wave streamed vs resident bit mismatch at M={tokens} allow_only_m16={allow_only_m16} use_chained={use_chained}: {bit_diffs}/{}",
                res_vals.len()
            );
            if use_chained {
                let ctrs = counters.read_u32().unwrap();
                assert!(
                    ctrs.iter().all(|&v| v == 0),
                    "chained_r8 counters must self-reset to 0 after multi-wave execution"
                );
            }
        }
    }

    #[test]
    fn router_topk_standalone_matches_all_fused_softmax_kernels_bit_exact() {
        let Ok(device) = Device::open(&required_loop_ops_kernels()) else {
            return;
        };
        if !device.supports_moe_tensor_gemm() {
            return;
        }
        let num_experts = 256usize;
        let top_k = 8usize;
        let tokens = 32usize;
        // Include realistic wide-dynamic-range router logits spanning [-18, +14] with irrational
        // spacings to catch any `precise::exp` vs fast-math `exp` or summation-order 1-ULP drift.
        let logits_host: Vec<f32> = (0..tokens * num_experts)
            .map(|i| {
                let x = (i as f32) * 0.618_034 + ((i % 29) as f32) * 0.137_91;
                x.sin() * 14.0 - 2.0 + ((i % 13) as f32) * 0.11
            })
            .collect();
        let logits = buf_f32(&device, &logits_host);
        let logits_m8 = buf_f32(&device, &logits_host[..8 * num_experts]);
        let logits_r1 = buf_f32(&device, &logits_host[..num_experts]);
        let ws_standalone =
            MoeGroupedWorkspace::allocate(&device, tokens, num_experts, top_k, 128, 128).unwrap();
        let ws_fused_tensor =
            MoeGroupedWorkspace::allocate(&device, tokens, num_experts, top_k, 128, 128).unwrap();
        let ws_fused_gemv =
            MoeGroupedWorkspace::allocate(&device, 8, num_experts, top_k, 128, 128).unwrap();
        let ws_fused_r1 =
            MoeGroupedWorkspace::allocate(&device, 1, num_experts, top_k, 128, 128).unwrap();
        let scratch =
            MoeTensorPrefillScratch::allocate_with_inter(&device, tokens, top_k, 128, 128).unwrap();
        let x = buf_f32(&device, &vec![0.1f32; tokens * 128]);
        let x_m8 = buf_f32(&device, &vec![0.1f32; 8 * 128]);
        let x_r1 = buf_f32(&device, &vec![0.1f32; 128]);
        let pack_q4 = |rows: usize, cols: usize| -> (Buffer, Buffer, Buffer) {
            let g = cols / 64;
            (
                buf_u32(&device, &vec![0x1234_5678u32; rows * g * 8]),
                buf_u16(&device, &vec![f32_to_bf16_bits(0.01); rows * g]),
                buf_u16(&device, &vec![f32_to_bf16_bits(-0.05); rows * g]),
            )
        };
        let (w13_p, w13_s, w13_b) = pack_q4(num_experts * 256, 128);
        let (dp, ds, db) = pack_q4(num_experts * 128, 128);
        let w13 = MoeW13Weights::Interleaved(MoeExpertWeights::Affine {
            bits: 4,
            packed: &w13_p,
            scales: &w13_s,
            biases: &w13_b,
        });
        let w2 = MoeExpertWeights::Affine {
            bits: 4,
            packed: &dp,
            scales: &ds,
            biases: &db,
        };
        let out_tensor = device.buffer(tokens * 128 * 4).unwrap();
        let out_gemv = device.buffer(8 * 128 * 4).unwrap();
        let out_r1 = device.buffer(128 * 4).unwrap();

        let enc = device.encode().unwrap();
        encode_moe_route_topk(
            &enc,
            &logits,
            None,
            &ws_standalone.topk_ids,
            &ws_standalone.topk_weights,
            tokens,
            num_experts,
            top_k,
            MoeScoringKind::Softmax,
            1.0,
            true,
        )
        .unwrap();
        encode_moe_route_and_only_m16_gemm_tensor_w13_with_x_half_act_chained_epilogue(
            &enc,
            &logits,
            None,
            MoeScoringKind::Softmax,
            1.0,
            true,
            &x,
            None,
            w13,
            w2,
            &ws_fused_tensor,
            &scratch,
            None,
            None,
            tokens,
            num_experts,
            top_k,
            128,
            128,
            MoeActivationKind::SwiGlu,
            MoeCombineEpilogue::PlainOut(&out_tensor),
        )
        .unwrap();
        encode_moe_route_and_indirect_gemv_w13_with_epilogue(
            &enc,
            &logits_m8,
            None,
            MoeScoringKind::Softmax,
            1.0,
            true,
            &x_m8,
            w13,
            w2,
            &ws_fused_gemv,
            8,
            num_experts,
            top_k,
            128,
            128,
            MoeActivationKind::SwiGlu,
            MoeCombineEpilogue::PlainOut(&out_gemv),
        )
        .unwrap();
        encode_moe_route_and_indirect_gemv_w13_with_epilogue(
            &enc,
            &logits_r1,
            None,
            MoeScoringKind::Softmax,
            1.0,
            true,
            &x_r1,
            w13,
            w2,
            &ws_fused_r1,
            1,
            num_experts,
            top_k,
            128,
            128,
            MoeActivationKind::SwiGlu,
            MoeCombineEpilogue::PlainOut(&out_r1),
        )
        .unwrap();
        enc.finish().unwrap();

        let ref_ids = ws_standalone.topk_ids.read_u32().unwrap();
        let ref_wts = ws_standalone.topk_weights.read_f32().unwrap();

        for (label, ids, wts, count) in [
            (
                "moe_route_topk_plan_tensor_4b_small_f32",
                ws_fused_tensor.topk_ids.read_u32().unwrap(),
                ws_fused_tensor.topk_weights.read_f32().unwrap(),
                tokens * top_k,
            ),
            (
                "moe_route_topk_plan_indirect_gemv_f32",
                ws_fused_gemv.topk_ids.read_u32().unwrap(),
                ws_fused_gemv.topk_weights.read_f32().unwrap(),
                8 * top_k,
            ),
            (
                "moe_route_topk_plan_indirect_gemv_r1_f32",
                ws_fused_r1.topk_ids.read_u32().unwrap(),
                ws_fused_r1.topk_weights.read_f32().unwrap(),
                top_k,
            ),
        ] {
            assert_eq!(
                &ids[..count],
                &ref_ids[..count],
                "{label} topk_ids mismatch"
            );
            let wt_bit_diffs = wts[..count]
                .iter()
                .zip(ref_wts[..count].iter())
                .filter(|(a, b)| a.to_bits() != b.to_bits())
                .count();
            assert_eq!(
                wt_bit_diffs, 0,
                "{label} topk_weights must be 0-bit exact with standalone moe_route_topk_f32"
            );
        }
    }

    #[test]
    fn moe_route_remap_plan_e512_remaps_slots_and_trips_abort_on_miss() {
        use crate::nn::loop_ops::{MoeScoringKind, MOE_E512_KERNELS};
        let mut kernels: Vec<&'static str> = Vec::new();
        kernels.extend_from_slice(MOE_E512_KERNELS);
        let Ok(device) = Device::open(&kernels) else {
            return;
        };
        let num_experts = 512usize;
        let top_k = 10usize;
        let rows = 3usize;
        let mut logits = vec![-10.0f32; rows * num_experts];
        // Token 0 picks high experts 496..506; token 1 overlaps 496..501 & 10..15; token 2 picks 20..30.
        for j in 0..top_k {
            logits[496 + j] = 8.0 - 0.1 * (j as f32);
            let e1 = if j < 5 { 496 + j } else { 10 + j };
            logits[num_experts + e1] = 7.5 - 0.1 * (j as f32);
            logits[2 * num_experts + 20 + j] = 7.0 - 0.1 * (j as f32);
        }
        let bias: Vec<f32> = (0..num_experts).map(|i| (i as f32) * 1e-4).collect();
        let logits_b = device
            .buffer_from_bytes(
                &logits
                    .iter()
                    .flat_map(|v| v.to_le_bytes())
                    .collect::<Vec<_>>(),
            )
            .unwrap();
        let bias_b = device
            .buffer_from_bytes(
                &bias
                    .iter()
                    .flat_map(|v| v.to_le_bytes())
                    .collect::<Vec<_>>(),
            )
            .unwrap();

        let mut map_hit = vec![0xFFFF_FFFFu32; num_experts];
        let mut next_slot = 0u32;
        for (idx, slot) in map_hit.iter_mut().enumerate() {
            if (496..506).contains(&idx) || (15..20).contains(&idx) || (20..30).contains(&idx) {
                *slot = next_slot * 3 + 1;
                next_slot += 1;
            }
        }
        let map_hit_b = device
            .buffer_from_bytes(
                &map_hit
                    .iter()
                    .flat_map(|v| v.to_le_bytes())
                    .collect::<Vec<_>>(),
            )
            .unwrap();
        let abort_b = device.buffer_from_bytes(&0u32.to_le_bytes()).unwrap();
        let raw_ids_b = device
            .buffer(rows * top_k * std::mem::size_of::<u32>())
            .unwrap();
        let ws =
            MoeGroupedWorkspace::allocate(&device, rows, num_experts, top_k, 128, 128).unwrap();

        {
            let enc = device.encode().unwrap();
            encode_moe_route_remap_plan_e512_ws(
                &enc,
                &logits_b,
                Some(&bias_b),
                &map_hit_b,
                &abort_b,
                &raw_ids_b,
                &ws,
                rows,
                num_experts,
                top_k,
                MoeScoringKind::Sigmoid,
                true,
                1.0,
                8,
                16,
                17,
            )
            .unwrap();
            enc.finish().unwrap();
        }
        assert_eq!(abort_b.read_u32().unwrap()[0], 0);
        let raw = raw_ids_b.read_u32().unwrap();
        let remapped = ws.topk_ids.read_u32().unwrap();
        for (&eid, &slot) in raw[..rows * top_k]
            .iter()
            .zip(remapped[..rows * top_k].iter())
        {
            assert_eq!(slot, map_hit[eid as usize], "eid={eid} must remap cleanly");
        }
        let ind = ws.indirect_args.read_u32().unwrap();
        assert_eq!(ind[0], 8);
        assert!(ind[1] > 0);
        assert_eq!(ind[2], 1);
        assert_eq!(ind[3], 16);
        assert_eq!(ind[4], ind[1]);
        assert_eq!(ind[5], 1);
        let active = ws.active_experts.read_u32().unwrap();
        for &slot in &active[..ind[1] as usize] {
            assert_ne!(slot, 0xFFFF_FFFF);
        }

        // Case 2: One missing expert (expert 500 -> u32::MAX) trips abort_layer = layer_tag and zeroes indirect args.
        let mut map_miss = map_hit;
        map_miss[500] = 0xFFFF_FFFF;
        let map_miss_b = device
            .buffer_from_bytes(
                &map_miss
                    .iter()
                    .flat_map(|v| v.to_le_bytes())
                    .collect::<Vec<_>>(),
            )
            .unwrap();
        {
            let enc = device.encode().unwrap();
            encode_moe_route_remap_plan_e512_ws(
                &enc,
                &logits_b,
                Some(&bias_b),
                &map_miss_b,
                &abort_b,
                &raw_ids_b,
                &ws,
                rows,
                num_experts,
                top_k,
                MoeScoringKind::Sigmoid,
                true,
                1.0,
                8,
                16,
                17,
            )
            .unwrap();
            enc.finish().unwrap();
        }
        assert_eq!(abort_b.read_u32().unwrap()[0], 17);
        let ind_miss = ws.indirect_args.read_u32().unwrap();
        assert_eq!(&ind_miss[..6], &[0, 0, 0, 0, 0, 0]);

        // Case 3: Subsequent layer with pre-set abort_layer stays latched at 17 and zeroes indirect args immediately.
        {
            let enc = device.encode().unwrap();
            encode_moe_route_remap_plan_e512_ws(
                &enc,
                &logits_b,
                Some(&bias_b),
                &map_hit_b,
                &abort_b,
                &raw_ids_b,
                &ws,
                rows,
                num_experts,
                top_k,
                MoeScoringKind::Sigmoid,
                true,
                1.0,
                8,
                16,
                18,
            )
            .unwrap();
            enc.finish().unwrap();
        }
        assert_eq!(abort_b.read_u32().unwrap()[0], 17);
        assert_eq!(
            &ws.indirect_args.read_u32().unwrap()[..6],
            &[0, 0, 0, 0, 0, 0]
        );
    }
}
