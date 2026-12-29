//! Model-agnostic host dispatch wrappers for grouped RMSNorm, gated
//! multi-stream hyper-connections, signed-sqrt broadcast gating, dilated
//! causal depthwise Conv1d + SiLU, scalar-gated residual add, and compressed
//! block-sparse GQA attention (`nn_gated_hc.metal`).

#![forbid(unsafe_code)]

use std::mem::size_of;

use crate::kv_pool::KvFormat;

use super::activation::{ensure_disjoint_buffers, F32Act, RawBf16Act};
use super::quant_tensor::{mxu_q4_bytes, MxuGroupSize, MxuQ4Weight};
use super::{Buffer, Encoder, GpuError, SIMDGROUP_WIDTH};

/// Library stem for gated hyper-connection and block-sparse GQA kernels (`genie.metallib`).
pub const GATED_HC_KERNEL_STEM: &str = "nn_gated_hc";

/// Library stem for Apple10+ Metal 4 TensorOps block-sparse GQA kernels
/// (`genie-tensor.metallib`).
pub const BLOCK_SPARSE_TENSOR_KERNEL_STEM: &str = "nn_block_sparse_tensor";

/// Maximum rolling history length `(kernel_size - 1) * dilation` supported by
/// [`DILATED_CONV1D_SILU_ADD_KERNEL`].
pub const MAX_DILATED_CONV_STATE_LEN: usize = 32;

/// Maximum attention head dimension supported by [`BLOCK_SPARSE_GQA_KERNEL`].
pub const MAX_BLOCK_SPARSE_HEAD_DIM: usize = 256;

/// Maximum Split-KV split count supported by [`BLOCK_SPARSE_GQA_SPLIT_COMBINE_KERNEL`].
pub const BLOCK_SPARSE_MAX_SPLITS: usize = 128;

/// Threadgroup width (`8` simdgroups) used by [`BLOCK_SPARSE_GQA_KERNEL`] and
/// [`BLOCK_INDEXER_TOPK_KERNEL`].
const BLOCK_SPARSE_TG_THREADS: usize = 256;

/// Flag for [`BlockIndexerTopkShape`] skipping score reads in the dense regime.
const BLOCK_TOPK_FLAG_DENSE_ONLY: u32 = 1;

pub const GROUPED_RMSNORM_KERNEL: &str = "grouped_rmsnorm_f32";
pub const HC_SILU_SCALE_KERNEL: &str = "hc_silu_scale_f32";
pub const HC_INJECT_GATE_KERNEL: &str = "hc_inject_gate_f32";
pub const HC_GATED_MIX_KERNEL: &str = "hc_gated_mix_f32";
pub const HC_INJECT_SCALE_ADD_KERNEL: &str = "hc_inject_scale_add_f32";
pub const GATED_BROADCAST_MUL_KERNEL: &str = "gated_broadcast_mul_f32";
pub const DILATED_CONV1D_SILU_ADD_KERNEL: &str = "dilated_conv1d_silu_add_f32";
pub const DILATED_CONV1D_SILU_ADD_TREE_KERNEL: &str = "dilated_conv1d_silu_add_tree_f32";
pub const SCALAR_SIGMOID_GATE_ADD_KERNEL: &str = "scalar_sigmoid_gate_add_f32";
pub const BLOCK_POOL_MEAN_KERNEL: &str = "block_pool_mean_f32";
pub const BLOCK_INDEXER_SCORE_KERNEL: &str = "block_indexer_score_f32";
pub const BLOCK_INDEXER_TOPK_KERNEL: &str = "block_indexer_topk_i32";
pub const BLOCK_INDEXER_TOPK_BATCHED8_KERNEL: &str = "block_indexer_topk_batched8";
pub const BLOCK_SPARSE_GQA_KERNEL: &str = "block_sparse_gqa_f32";
pub const BLOCK_SPARSE_GQA_SPLIT_FP32_KERNEL: &str = "block_sparse_gqa_split_fp32";
pub const BLOCK_SPARSE_GQA_SPLIT_BF16_KERNEL: &str = "block_sparse_gqa_split_bf16";
pub const BLOCK_SPARSE_GQA_SPLIT_INT8_KERNEL: &str = "block_sparse_gqa_split_int8";
pub const BLOCK_SPARSE_GQA_TREE_SPLIT_FP32_KERNEL: &str = "block_sparse_gqa_tree_split_fp32";
pub const BLOCK_SPARSE_GQA_TREE_SPLIT_BF16_KERNEL: &str = "block_sparse_gqa_tree_split_bf16";
pub const BLOCK_SPARSE_GQA_TREE_SPLIT_INT8_KERNEL: &str = "block_sparse_gqa_tree_split_int8";
pub const BLOCK_SPARSE_GQA_TREE_BUF_SPLIT_FP32_KERNEL: &str =
    "block_sparse_gqa_tree_buf_split_fp32";
pub const BLOCK_SPARSE_GQA_TREE_BUF_SPLIT_BF16_KERNEL: &str =
    "block_sparse_gqa_tree_buf_split_bf16";
pub const BLOCK_SPARSE_GQA_TREE_BUF_SPLIT_INT8_KERNEL: &str =
    "block_sparse_gqa_tree_buf_split_int8";
pub const BLOCK_SPARSE_GQA_SPLIT_COMBINE_KERNEL: &str = "block_sparse_gqa_split_combine";
pub const BLOCK_SPARSE_GQA_SPLIT_COMBINE_BATCHED8_KERNEL: &str =
    "block_sparse_gqa_split_combine_batched8";
pub const HC_SPLIT_SILU_INJECT_GATE_KERNEL: &str = "hc_split_silu_inject_gate_f32";
pub const HC_GATED_MIX_VEC4_KERNEL: &str = "hc_gated_mix_vec4_f32";
pub const HC_INJECT_SCALE_ADD_RMSNORM_KERNEL: &str = "hc_inject_scale_add_rmsnorm_f32";
pub const HC_UP_GATED_MIX_Q4_G64_R1_KERNEL: &str = "hc_up_gated_mix_q4_g64_r1_f32";
pub const HC_DOWN_INJECT_Q4_G64_R1_KERNEL: &str = "hc_down_inject_q4_g64_r1_f32";
pub const HC_UP_GATED_MIX_Q8_G64_R1_KERNEL: &str = "hc_up_gated_mix_q8_g64_r1_f32";
pub const HC_DOWN_INJECT_Q8_G64_R1_KERNEL: &str = "hc_down_inject_q8_g64_r1_f32";
pub const HC_DOWN_INJECT_Q4_MXU_PART_G64_R1_KERNEL: &str = "hc_down_inject_q4_mxu_part_g64_r1_f32";
pub const HC_UP_GATED_MIX_Q4_MXU_G64_R1_KERNEL: &str = "hc_up_gated_mix_q4_mxu_g64_r1_f32";
pub const HC_INJECT_SCALE_ADD_RMSNORM_F16_G64_KERNEL: &str = "hc_inject_scale_add_rmsnorm_f16_g64";
pub const HC_INJECT_SCALE_ADD_RMSNORM_F16_KERNEL: &str = "hc_inject_scale_add_rmsnorm_f16";
pub const HC_SPLIT_SILU_INJECT_TO_F16_G64_KERNEL: &str = "hc_split_silu_inject_to_f16_g64";
pub const HC_SPLIT_SILU_INJECT_TO_F16_KERNEL: &str = "hc_split_silu_inject_to_f16";
pub const HC_GATED_MIX_TO_F16_G64_KERNEL: &str = "hc_gated_mix_to_f16_g64";
pub const GDN_DECODE_PREP_KERNEL: &str = "gdn_decode_prep_f32";
pub const GDN_DECODE_PREP_BF16_STRIDED_KERNEL: &str = "gdn_decode_prep_bf16_strided_f32";
pub const GDN_DECODE_PREP_BF16_BATCHED8_KERNEL: &str = "gdn_decode_prep_bf16_batched8_f32";
pub const GDN_STEP_BATCHED8_R1_KERNEL: &str = "gdn_step_batched8_r1_f32";
pub const QSA_DECODE_PREP_BF16_BATCHED4_KERNEL: &str = "qsa_decode_prep_bf16_batched4_f32";
pub const GDN_NORM_SIGMOID_KERNEL: &str = "gdn_norm_sigmoid_f32";
pub const GDN_NORM_SIGMOID_TO_F16_KERNEL: &str = "gdn_norm_sigmoid_to_f16";
pub const BF16_ROUTER_SHARED_GATE_F16X_KERNEL: &str = "bf16_router_shared_gate_f16x_f32";
pub const BF16_ROUTER_SHARED_GATE_F16X_R16_KERNEL: &str = "bf16_router_shared_gate_f16x_r16_f32";
pub const BF16_ROUTER_SHARED_GATE_MMA_F32_KERNEL: &str = "bf16_router_shared_gate_mma_f32";
pub const QSA_MULTIROW_PREP_BF16_BATCHED4_KERNEL: &str = "qsa_multirow_prep_bf16_batched4_f32";
pub const QSA_MULTIROW_PREP_INT8_BATCHED4_KERNEL: &str = "qsa_multirow_prep_int8_batched4_f32";
pub const QSA_COMPACT_TREE_KV_KERNEL: &str = "qsa_compact_tree_kv";
pub const CAPTURE_COMPACT_TREE_ROWS_BATCHED8_KERNEL: &str = "capture_compact_tree_rows_batched8";
pub const GDN_COMPACT_TREE_PENDING_BATCHED30_KERNEL: &str = "gdn_compact_tree_pending_batched30";
pub const QSA_COMPACT_TREE_KV_BATCHED10_KERNEL: &str = "qsa_compact_tree_kv_batched10";
pub const GDN_DEFERRED_PREP_BF16_BATCHED8_KERNEL: &str = "gdn_deferred_prep_bf16_batched8_f32";
pub const GDN_DEFERRED_PREP_F32_BATCHED8_KERNEL: &str = "gdn_deferred_prep_f32_batched8_f32";
pub const GDN_DEFERRED_PREP_TREE_BF16_KERNEL: &str = "gdn_deferred_prep_tree_bf16_f32";
pub const GDN_DEFERRED_PREP_TREE_F32_BATCHED8_KERNEL: &str = "gdn_deferred_prep_tree_f32_batched8";
pub const GDN_STEP_DEFERRED_BATCHED8_KERNEL: &str = "gdn_step_deferred_batched8_f32";
pub const GDN_STEP_TREE_WY_DEFERRED_BATCHED8_KERNEL: &str = "gdn_step_tree_wy_deferred_batched8";
pub const GDN_DECODE_DEFERRED_F32_BATCHED8_SG8_KERNEL: &str =
    "gdn_decode_deferred_f32_batched8_sg8";
pub const GDN_DECODE_DEFERRED_F32_BATCHED8_SG16_KERNEL: &str =
    "gdn_decode_deferred_f32_batched8_sg16";
pub const GDN_DECODE_TREE_WY_DEFERRED_F32_BATCHED8_SG8_KERNEL: &str =
    "gdn_decode_tree_wy_deferred_f32_batched8_sg8";
pub const GDN_DECODE_TREE_WY_DEFERRED_F32_BATCHED8_SG16_KERNEL: &str =
    "gdn_decode_tree_wy_deferred_f32_batched8_sg16";
pub const NGRAM_HASH_SPLITMIX64_U32_KERNEL: &str = "ngram_hash_splitmix64_u32";
pub const ROW_CACHE_GATHER_Q4G64_F32_KERNEL: &str = "row_cache_gather_q4g64_f32";
pub const ROW_CACHE_GATHER_AFFINE_G64_F32_KERNEL: &str = "row_cache_gather_affine_g64_f32";
pub const TREE_VERIFY_PREP_GPU_KERNEL: &str = "tree_verify_prep_gpu";

/// Maximum n-gram window size supported by [`NGRAM_HASH_SPLITMIX64_U32_KERNEL`].
pub const NGRAM_HASH_MAX_SIZE: usize = 8;
/// Maximum n-gram heads supported by [`NGRAM_HASH_SPLITMIX64_U32_KERNEL`].
pub const NGRAM_HASH_MAX_HEADS: usize = 32;
/// Sentinel slot index that [`ROW_CACHE_GATHER_Q4G64_F32_KERNEL`] zero-fills safely.
pub const ROW_CACHE_SENTINEL_SLOT: u32 = u32::MAX;

pub const BLOCK_INDEXER_SCORE_TENSOR_KERNEL: &str = "block_indexer_score_tensor_f32";
pub const BLOCK_INDEXER_SCORE_BF16_KERNEL: &str = "block_indexer_score_bf16";
pub const BLOCK_INDEXER_SCORE_BF16_BATCHED8_KERNEL: &str = "block_indexer_score_bf16_batched8";
pub const BLOCK_INDEXER_SCORE_TENSOR_BF16_KERNEL: &str = "block_indexer_score_tensor_bf16";
pub const BLOCK_POOL_RMSNORM_MROPE_BF16_KERNEL: &str = "block_pool_rmsnorm_mrope_bf16";
pub const BLOCK_INDEXER_Q_RMSNORM_MROPE_BF16_KERNEL: &str = "block_indexer_q_rmsnorm_mrope_bf16";
pub const BLOCK_INDEXER_Q_F32_RMSNORM_MROPE_BF16_KERNEL: &str =
    "block_indexer_q_f32_rmsnorm_mrope_bf16";
pub const BLOCK_INDEXER_Q_F32_MROPE_BF16_BATCHED8_KERNEL: &str =
    "block_indexer_q_f32_mrope_bf16_batched8";
pub const BLOCK_SPARSE_GQA_TENSOR_HD256_BF16_KERNEL: &str = "block_sparse_gqa_tensor_hd256_bf16";
pub const BLOCK_SPARSE_GQA_TENSOR_HD256_INT8_KERNEL: &str = "block_sparse_gqa_tensor_hd256_int8";
pub const BLOCK_SPARSE_GQA_TENSOR_HD256_BF16_R8_KERNEL: &str =
    "block_sparse_gqa_tensor_hd256_bf16_r8";
pub const BLOCK_SPARSE_GQA_TENSOR_HD256_INT8_R8_KERNEL: &str =
    "block_sparse_gqa_tensor_hd256_int8_r8";
pub const BLOCK_SPARSE_Q_BF16_R8_KERNEL: &str = "block_sparse_q_bf16_r8";
pub const BLOCK_SPARSE_Q_BF16_R8_BATCHED8_KERNEL: &str = "block_sparse_q_bf16_r8_batched8";
pub const BLOCK_SPARSE_TILE_LIST_R8_KERNEL: &str = "block_sparse_tile_list_r8";
pub const BLOCK_SPARSE_TILE_LIST_R8_BATCHED8_KERNEL: &str = "block_sparse_tile_list_r8_batched8";
pub const BLOCK_SPARSE_GQA_TENSOR_HD128_BF16_KERNEL: &str = "block_sparse_gqa_tensor_hd128_bf16";
pub const BLOCK_SPARSE_GQA_TENSOR_HD128_INT8_KERNEL: &str = "block_sparse_gqa_tensor_hd128_int8";

/// Physical query-row tile width (`M_tok = 8`) for
/// [`BLOCK_SPARSE_GQA_TENSOR_HD256_BF16_R8_KERNEL`] and
/// [`BLOCK_SPARSE_GQA_TENSOR_HD256_INT8_R8_KERNEL`].
pub const BLOCK_SPARSE_TENSOR_R8_TILE_ROWS: usize = 8;

/// GQA query-head group width (`8` heads x `8` tokens = `64` fused Q-rows/TG)
/// for 8-row tile-union block-sparse GQA.
pub const BLOCK_SPARSE_TENSOR_R8_GQA_GROUP: usize = 8;

/// Threadgroup thread count (`8` simdgroups) for 8-row tile-union block-sparse GQA.
pub const BLOCK_SPARSE_TENSOR_R8_TG_THREADS: usize = 256;

/// Keys processed per `execution_simdgroups<8>` `matmul2d` step (`64 x 32 x 256`).
pub const BLOCK_SPARSE_TENSOR_R8_STEP_KEYS: usize = 32;

/// Hardware threadgroup residency per Apple10 GPU core at `28,992 B <= 32,768 B`
/// (`28.31 KiB` static SRAM, `~74` VGPRs with `device bfloat` tile `Q`).
pub const BLOCK_SPARSE_TENSOR_R8_TGS_PER_CORE: usize = 1;

/// Single-wave threadgroup target (`40` cores x `BLOCK_SPARSE_TENSOR_R8_TGS_PER_CORE`)
/// for Apple10 8-row tile-union block-sparse GQA Split-KV planning.
pub const BLOCK_SPARSE_TENSOR_R8_WAVE_TGS: usize = BLOCK_SPARSE_TENSOR_R8_TGS_PER_CORE * 40;

/// Exact byte-geometry Split-KV floor (`128` keys x `256` BF16 = `64 KiB` KV ==
/// `64` fused Q-rows x `256` FP32 = `64 KiB` partial output; finer splits move
/// more partial bytes than KV bytes).
pub const BLOCK_SPARSE_TENSOR_R8_MIN_SPLIT_KEYS: usize = 128;
pub const BLOCK_SPARSE_GQA_TREE_TENSOR_HD256_BF16_KERNEL: &str =
    "block_sparse_gqa_tree_tensor_hd256_bf16";
pub const BLOCK_SPARSE_GQA_TREE_TENSOR_HD256_INT8_KERNEL: &str =
    "block_sparse_gqa_tree_tensor_hd256_int8";
pub const BLOCK_SPARSE_GQA_TREE_TENSOR_HD128_BF16_KERNEL: &str =
    "block_sparse_gqa_tree_tensor_hd128_bf16";
pub const BLOCK_SPARSE_GQA_TREE_TENSOR_HD128_INT8_KERNEL: &str =
    "block_sparse_gqa_tree_tensor_hd128_int8";
pub const BLOCK_SPARSE_GQA_TREE_BUF_TENSOR_HD256_BF16_KERNEL: &str =
    "block_sparse_gqa_tree_buf_tensor_hd256_bf16";
pub const BLOCK_SPARSE_GQA_TREE_BUF_TENSOR_HD256_INT8_KERNEL: &str =
    "block_sparse_gqa_tree_buf_tensor_hd256_int8";
pub const BLOCK_SPARSE_GQA_TREE_BUF_TENSOR_HD256_BF16_R8_KERNEL: &str =
    "block_sparse_gqa_tree_buf_tensor_hd256_bf16_r8";
pub const BLOCK_SPARSE_GQA_TREE_BUF_TENSOR_HD256_INT8_R8_KERNEL: &str =
    "block_sparse_gqa_tree_buf_tensor_hd256_int8_r8";
pub const BLOCK_SPARSE_GQA_TREE_BUF_TENSOR_HD256_BF16_R8_BATCHED8_KERNEL: &str =
    "block_sparse_gqa_tree_buf_tensor_hd256_bf16_r8_batched8";
pub const BLOCK_SPARSE_GQA_TREE_BUF_TENSOR_HD256_INT8_R8_BATCHED8_KERNEL: &str =
    "block_sparse_gqa_tree_buf_tensor_hd256_int8_r8_batched8";
pub const BLOCK_SPARSE_GQA_TREE_BUF_TENSOR_HD128_BF16_KERNEL: &str =
    "block_sparse_gqa_tree_buf_tensor_hd128_bf16";
pub const BLOCK_SPARSE_GQA_TREE_BUF_TENSOR_HD128_INT8_KERNEL: &str =
    "block_sparse_gqa_tree_buf_tensor_hd128_int8";

/// Every MSL entry point compiled from `nn_gated_hc.metal`.
pub const GATED_HC_KERNELS: &[&str] = &[
    GROUPED_RMSNORM_KERNEL,
    HC_SILU_SCALE_KERNEL,
    HC_INJECT_GATE_KERNEL,
    HC_GATED_MIX_KERNEL,
    HC_INJECT_SCALE_ADD_KERNEL,
    GATED_BROADCAST_MUL_KERNEL,
    DILATED_CONV1D_SILU_ADD_KERNEL,
    DILATED_CONV1D_SILU_ADD_TREE_KERNEL,
    SCALAR_SIGMOID_GATE_ADD_KERNEL,
    BLOCK_POOL_MEAN_KERNEL,
    BLOCK_INDEXER_SCORE_KERNEL,
    BLOCK_INDEXER_TOPK_KERNEL,
    BLOCK_INDEXER_TOPK_BATCHED8_KERNEL,
    BLOCK_SPARSE_GQA_KERNEL,
    BLOCK_SPARSE_GQA_SPLIT_FP32_KERNEL,
    BLOCK_SPARSE_GQA_SPLIT_BF16_KERNEL,
    BLOCK_SPARSE_GQA_SPLIT_INT8_KERNEL,
    BLOCK_SPARSE_GQA_TREE_SPLIT_FP32_KERNEL,
    BLOCK_SPARSE_GQA_TREE_SPLIT_BF16_KERNEL,
    BLOCK_SPARSE_GQA_TREE_SPLIT_INT8_KERNEL,
    BLOCK_SPARSE_GQA_TREE_BUF_SPLIT_FP32_KERNEL,
    BLOCK_SPARSE_GQA_TREE_BUF_SPLIT_BF16_KERNEL,
    BLOCK_SPARSE_GQA_TREE_BUF_SPLIT_INT8_KERNEL,
    BLOCK_SPARSE_GQA_SPLIT_COMBINE_KERNEL,
    BLOCK_SPARSE_GQA_SPLIT_COMBINE_BATCHED8_KERNEL,
    HC_SPLIT_SILU_INJECT_GATE_KERNEL,
    HC_GATED_MIX_VEC4_KERNEL,
    HC_INJECT_SCALE_ADD_RMSNORM_KERNEL,
    HC_UP_GATED_MIX_Q4_G64_R1_KERNEL,
    HC_DOWN_INJECT_Q4_G64_R1_KERNEL,
    HC_UP_GATED_MIX_Q8_G64_R1_KERNEL,
    HC_DOWN_INJECT_Q8_G64_R1_KERNEL,
    HC_DOWN_INJECT_Q4_MXU_PART_G64_R1_KERNEL,
    HC_UP_GATED_MIX_Q4_MXU_G64_R1_KERNEL,
    HC_INJECT_SCALE_ADD_RMSNORM_F16_G64_KERNEL,
    HC_INJECT_SCALE_ADD_RMSNORM_F16_KERNEL,
    HC_SPLIT_SILU_INJECT_TO_F16_G64_KERNEL,
    HC_SPLIT_SILU_INJECT_TO_F16_KERNEL,
    HC_GATED_MIX_TO_F16_G64_KERNEL,
    GDN_DECODE_PREP_KERNEL,
    GDN_DECODE_PREP_BF16_STRIDED_KERNEL,
    GDN_DECODE_PREP_BF16_BATCHED8_KERNEL,
    GDN_STEP_BATCHED8_R1_KERNEL,
    QSA_DECODE_PREP_BF16_BATCHED4_KERNEL,
    GDN_NORM_SIGMOID_KERNEL,
    GDN_NORM_SIGMOID_TO_F16_KERNEL,
    BF16_ROUTER_SHARED_GATE_F16X_KERNEL,
    BF16_ROUTER_SHARED_GATE_F16X_R16_KERNEL,
    BF16_ROUTER_SHARED_GATE_MMA_F32_KERNEL,
    QSA_MULTIROW_PREP_BF16_BATCHED4_KERNEL,
    QSA_MULTIROW_PREP_INT8_BATCHED4_KERNEL,
    QSA_COMPACT_TREE_KV_KERNEL,
    CAPTURE_COMPACT_TREE_ROWS_BATCHED8_KERNEL,
    GDN_COMPACT_TREE_PENDING_BATCHED30_KERNEL,
    QSA_COMPACT_TREE_KV_BATCHED10_KERNEL,
    GDN_DEFERRED_PREP_BF16_BATCHED8_KERNEL,
    GDN_DEFERRED_PREP_F32_BATCHED8_KERNEL,
    GDN_DEFERRED_PREP_TREE_BF16_KERNEL,
    GDN_DEFERRED_PREP_TREE_F32_BATCHED8_KERNEL,
    GDN_STEP_DEFERRED_BATCHED8_KERNEL,
    GDN_STEP_TREE_WY_DEFERRED_BATCHED8_KERNEL,
    GDN_DECODE_DEFERRED_F32_BATCHED8_SG8_KERNEL,
    GDN_DECODE_DEFERRED_F32_BATCHED8_SG16_KERNEL,
    GDN_DECODE_TREE_WY_DEFERRED_F32_BATCHED8_SG8_KERNEL,
    GDN_DECODE_TREE_WY_DEFERRED_F32_BATCHED8_SG16_KERNEL,
    NGRAM_HASH_SPLITMIX64_U32_KERNEL,
    ROW_CACHE_GATHER_Q4G64_F32_KERNEL,
    ROW_CACHE_GATHER_AFFINE_G64_F32_KERNEL,
    TREE_VERIFY_PREP_GPU_KERNEL,
];

/// Every Apple10+ Metal 4 entry point compiled from `nn_block_sparse_tensor.metal`.
pub const BLOCK_SPARSE_TENSOR_KERNELS: &[&str] = &[
    BLOCK_INDEXER_SCORE_TENSOR_KERNEL,
    BLOCK_INDEXER_SCORE_BF16_KERNEL,
    BLOCK_INDEXER_SCORE_BF16_BATCHED8_KERNEL,
    BLOCK_INDEXER_SCORE_TENSOR_BF16_KERNEL,
    BLOCK_POOL_RMSNORM_MROPE_BF16_KERNEL,
    BLOCK_INDEXER_Q_RMSNORM_MROPE_BF16_KERNEL,
    BLOCK_INDEXER_Q_F32_RMSNORM_MROPE_BF16_KERNEL,
    BLOCK_INDEXER_Q_F32_MROPE_BF16_BATCHED8_KERNEL,
    BLOCK_SPARSE_GQA_TENSOR_HD256_BF16_KERNEL,
    BLOCK_SPARSE_GQA_TENSOR_HD256_INT8_KERNEL,
    BLOCK_SPARSE_GQA_TENSOR_HD256_BF16_R8_KERNEL,
    BLOCK_SPARSE_GQA_TENSOR_HD256_INT8_R8_KERNEL,
    BLOCK_SPARSE_Q_BF16_R8_KERNEL,
    BLOCK_SPARSE_Q_BF16_R8_BATCHED8_KERNEL,
    BLOCK_SPARSE_TILE_LIST_R8_KERNEL,
    BLOCK_SPARSE_TILE_LIST_R8_BATCHED8_KERNEL,
    BLOCK_SPARSE_GQA_TENSOR_HD128_BF16_KERNEL,
    BLOCK_SPARSE_GQA_TENSOR_HD128_INT8_KERNEL,
    BLOCK_SPARSE_GQA_TREE_TENSOR_HD256_BF16_KERNEL,
    BLOCK_SPARSE_GQA_TREE_TENSOR_HD256_INT8_KERNEL,
    BLOCK_SPARSE_GQA_TREE_TENSOR_HD128_BF16_KERNEL,
    BLOCK_SPARSE_GQA_TREE_TENSOR_HD128_INT8_KERNEL,
    BLOCK_SPARSE_GQA_TREE_BUF_TENSOR_HD256_BF16_KERNEL,
    BLOCK_SPARSE_GQA_TREE_BUF_TENSOR_HD256_INT8_KERNEL,
    BLOCK_SPARSE_GQA_TREE_BUF_TENSOR_HD256_BF16_R8_KERNEL,
    BLOCK_SPARSE_GQA_TREE_BUF_TENSOR_HD256_INT8_R8_KERNEL,
    BLOCK_SPARSE_GQA_TREE_BUF_TENSOR_HD256_BF16_R8_BATCHED8_KERNEL,
    BLOCK_SPARSE_GQA_TREE_BUF_TENSOR_HD256_INT8_R8_BATCHED8_KERNEL,
    BLOCK_SPARSE_GQA_TREE_BUF_TENSOR_HD128_BF16_KERNEL,
    BLOCK_SPARSE_GQA_TREE_BUF_TENSOR_HD128_INT8_KERNEL,
];

/// Collect all gated hyper-connection, dilated Conv1d, and block-sparse GQA
/// kernels (including Apple10+ Metal 4 TensorOps variants, which [`super::Device::open`]
/// omits automatically on non-TensorOps families).
pub fn required_gated_hc_kernels() -> Vec<&'static str> {
    let mut out = Vec::with_capacity(GATED_HC_KERNELS.len() + BLOCK_SPARSE_TENSOR_KERNELS.len());
    out.extend_from_slice(GATED_HC_KERNELS);
    out.extend_from_slice(BLOCK_SPARSE_TENSOR_KERNELS);
    out
}

fn check_min_bytes(buf: &Buffer, min_bytes: usize, label: &str) -> Result<(), GpuError> {
    if buf.len() < min_bytes {
        return Err(GpuError::Encode(format!(
            "{label} buffer holds {} bytes, need at least {min_bytes}",
            buf.len()
        )));
    }
    Ok(())
}

fn check_span_align(buf: &Buffer, align: usize, label: &str) -> Result<(), GpuError> {
    if !buf.span.start().is_multiple_of(align) {
        return Err(GpuError::Encode(format!(
            "{label} buffer span start {} is not {align}-byte aligned",
            buf.span.start()
        )));
    }
    Ok(())
}

fn indexer_prep_tg_threads(head_dim: usize) -> usize {
    head_dim
        .next_power_of_two()
        .clamp(SIMDGROUP_WIDTH, MAX_BLOCK_SPARSE_HEAD_DIM)
}

fn reduction_threads(width: usize) -> usize {
    let simdgroups = width.div_ceil(SIMDGROUP_WIDTH * 4).clamp(1, 8);
    simdgroups * SIMDGROUP_WIDTH
}

metal_params! {
    #[allow(dead_code)]
    struct GroupedRmsNormParams {
        tokens: u32,
        num_groups: u32,
        group_dim: u32,
        eps: f32,
    }
}

/// Shape descriptor for [`encode_grouped_rmsnorm`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GroupedRmsNormShape {
    pub tokens: usize,
    pub num_groups: usize,
    pub group_dim: usize,
    pub eps: f32,
}

impl GroupedRmsNormShape {
    pub fn new(
        tokens: usize,
        num_groups: usize,
        group_dim: usize,
        eps: f32,
    ) -> Result<Self, GpuError> {
        if tokens == 0 || num_groups == 0 || group_dim == 0 || !eps.is_finite() || eps <= 0.0 {
            return Err(GpuError::Encode(
                "GroupedRmsNormShape requires non-zero dims and positive finite eps".to_owned(),
            ));
        }
        Ok(Self {
            tokens,
            num_groups,
            group_dim,
            eps,
        })
    }

    fn to_params(self) -> GroupedRmsNormParams {
        GroupedRmsNormParams {
            tokens: self.tokens as u32,
            num_groups: self.num_groups as u32,
            group_dim: self.group_dim as u32,
            eps: self.eps,
        }
    }
}

metal_params! {
    #[allow(dead_code)]
    struct StridedUnaryScaleParams {
        tokens: u32,
        width: u32,
        src_stride: u32,
        col_offset: u32,
        inv_scale: f32,
    }
}

/// Shape descriptor for [`encode_hc_silu_scale`] and [`encode_hc_inject_gate`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct StridedUnaryScaleShape {
    pub tokens: usize,
    pub width: usize,
    pub src_stride: usize,
    pub col_offset: usize,
    pub inv_scale: f32,
}

impl StridedUnaryScaleShape {
    pub fn new(
        tokens: usize,
        width: usize,
        src_stride: usize,
        col_offset: usize,
        inv_scale: f32,
    ) -> Result<Self, GpuError> {
        if tokens == 0
            || width == 0
            || col_offset.saturating_add(width) > src_stride
            || !inv_scale.is_finite()
        {
            return Err(GpuError::Encode(
                "StridedUnaryScaleShape has invalid dimensions or non-finite inv_scale".to_owned(),
            ));
        }
        Ok(Self {
            tokens,
            width,
            src_stride,
            col_offset,
            inv_scale,
        })
    }

    fn to_params(self) -> StridedUnaryScaleParams {
        StridedUnaryScaleParams {
            tokens: self.tokens as u32,
            width: self.width as u32,
            src_stride: self.src_stride as u32,
            col_offset: self.col_offset as u32,
            inv_scale: self.inv_scale,
        }
    }
}

metal_params! {
    #[allow(dead_code)]
    struct HcGatedMixParams {
        tokens: u32,
        num_streams: u32,
        hidden_size: u32,
        inv_num_streams: f32,
        branch_bf16_rows: u32,
    }
}

/// Shape descriptor for [`encode_hc_gated_mix`] and [`encode_hc_inject_scale_add`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HcGatedMixShape {
    pub tokens: usize,
    pub num_streams: usize,
    pub hidden_size: usize,
}

impl HcGatedMixShape {
    pub fn new(tokens: usize, num_streams: usize, hidden_size: usize) -> Result<Self, GpuError> {
        if tokens == 0 || num_streams == 0 || hidden_size == 0 {
            return Err(GpuError::Encode(
                "HcGatedMixShape requires non-zero tokens, num_streams, and hidden_size".to_owned(),
            ));
        }
        Ok(Self {
            tokens,
            num_streams,
            hidden_size,
        })
    }

    fn to_params(self) -> HcGatedMixParams {
        self.to_params_with_bf16_rows(0)
    }

    fn to_params_with_bf16_rows(self, branch_bf16_rows: usize) -> HcGatedMixParams {
        HcGatedMixParams {
            tokens: self.tokens as u32,
            num_streams: self.num_streams as u32,
            hidden_size: self.hidden_size as u32,
            inv_num_streams: 1.0f32 / self.num_streams as f32,
            branch_bf16_rows: branch_bf16_rows as u32,
        }
    }
}

metal_params! {
    #[allow(dead_code)]
    struct GatedBroadcastMulParams {
        tokens: u32,
        num_streams: u32,
        hidden_size: u32,
        inv_sqrt_dim: f32,
        gate_eps: f32,
    }
}

/// Shape descriptor for [`encode_gated_broadcast_mul`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GatedBroadcastMulShape {
    pub tokens: usize,
    pub num_streams: usize,
    pub hidden_size: usize,
    pub gate_eps: f32,
}

impl GatedBroadcastMulShape {
    pub fn new(
        tokens: usize,
        num_streams: usize,
        hidden_size: usize,
        gate_eps: f32,
    ) -> Result<Self, GpuError> {
        if tokens == 0
            || num_streams == 0
            || hidden_size == 0
            || !gate_eps.is_finite()
            || gate_eps <= 0.0
        {
            return Err(GpuError::Encode(
                "GatedBroadcastMulShape requires non-zero dims and positive finite gate_eps"
                    .to_owned(),
            ));
        }
        Ok(Self {
            tokens,
            num_streams,
            hidden_size,
            gate_eps,
        })
    }

    fn to_params(self) -> GatedBroadcastMulParams {
        GatedBroadcastMulParams {
            tokens: self.tokens as u32,
            num_streams: self.num_streams as u32,
            hidden_size: self.hidden_size as u32,
            inv_sqrt_dim: 1.0f32 / (self.hidden_size as f32).sqrt(),
            gate_eps: self.gate_eps,
        }
    }
}

metal_params! {
    #[allow(dead_code)]
    struct DilatedConvParams {
        tokens: u32,
        channels: u32,
        kernel_size: u32,
        dilation: u32,
        state_len: u32,
    }
}

/// Shape descriptor for [`encode_dilated_conv1d_silu_add`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DilatedConvShape {
    pub tokens: usize,
    pub channels: usize,
    pub kernel_size: usize,
    pub dilation: usize,
}

impl DilatedConvShape {
    pub fn new(
        tokens: usize,
        channels: usize,
        kernel_size: usize,
        dilation: usize,
    ) -> Result<Self, GpuError> {
        if tokens == 0 || channels == 0 || kernel_size == 0 || dilation == 0 {
            return Err(GpuError::Encode(
                "DilatedConvShape requires non-zero tokens, channels, kernel_size, and dilation"
                    .to_owned(),
            ));
        }
        let state_len = (kernel_size - 1).saturating_mul(dilation);
        if state_len > MAX_DILATED_CONV_STATE_LEN {
            return Err(GpuError::Encode(format!(
                "DilatedConvShape state_len {state_len} exceeds MAX_DILATED_CONV_STATE_LEN ({MAX_DILATED_CONV_STATE_LEN})"
            )));
        }
        Ok(Self {
            tokens,
            channels,
            kernel_size,
            dilation,
        })
    }

    /// Number of rolling history rows required in the `state` buffer.
    pub const fn state_len(self) -> usize {
        (self.kernel_size - 1) * self.dilation
    }

    fn to_params(self) -> DilatedConvParams {
        DilatedConvParams {
            tokens: self.tokens as u32,
            channels: self.channels as u32,
            kernel_size: self.kernel_size as u32,
            dilation: self.dilation as u32,
            state_len: self.state_len() as u32,
        }
    }
}

metal_params! {
    #[allow(dead_code)]
    struct BlockPoolMeanParams {
        num_blocks: u32,
        block_size: u32,
        dim: u32,
        raw_start_token: u32,
        dst_start_block: u32,
    }
}

/// Shape descriptor for [`encode_block_pool_mean`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BlockPoolMeanShape {
    pub num_blocks: usize,
    pub block_size: usize,
    pub dim: usize,
    pub raw_start_token: usize,
    pub dst_start_block: usize,
}

impl BlockPoolMeanShape {
    pub fn new(
        num_blocks: usize,
        block_size: usize,
        dim: usize,
        raw_start_token: usize,
        dst_start_block: usize,
    ) -> Result<Self, GpuError> {
        if num_blocks == 0 || block_size == 0 || dim == 0 {
            return Err(GpuError::Encode(
                "BlockPoolMeanShape requires non-zero num_blocks, block_size, and dim".to_owned(),
            ));
        }
        Ok(Self {
            num_blocks,
            block_size,
            dim,
            raw_start_token,
            dst_start_block,
        })
    }

    fn to_params(self) -> BlockPoolMeanParams {
        BlockPoolMeanParams {
            num_blocks: self.num_blocks as u32,
            block_size: self.block_size as u32,
            dim: self.dim as u32,
            raw_start_token: self.raw_start_token as u32,
            dst_start_block: self.dst_start_block as u32,
        }
    }
}

metal_params! {
    #[allow(dead_code)]
    struct BlockPoolRmsNormMropeParams {
        num_blocks: u32,
        block_size: u32,
        head_dim: u32,
        rotary_dim: u32,
        raw_start_token: u32,
        dst_start_block: u32,
        pos_start_block: u32,
        eps: f32,
        theta_base: f32,
        pad0: u32,
    }
}

/// Shape descriptor for fused BF16 [`encode_block_pool_rmsnorm_mrope_bf16`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BlockPoolRmsNormMropeShape {
    pub num_blocks: usize,
    pub block_size: usize,
    pub head_dim: usize,
    pub rotary_dim: usize,
    pub raw_start_token: usize,
    pub dst_start_block: usize,
    pub pos_start_block: usize,
    pub eps: f32,
    pub theta_base: f32,
}

impl BlockPoolRmsNormMropeShape {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        num_blocks: usize,
        block_size: usize,
        head_dim: usize,
        rotary_dim: usize,
        raw_start_token: usize,
        dst_start_block: usize,
        pos_start_block: usize,
        eps: f32,
        theta_base: f32,
    ) -> Result<Self, GpuError> {
        if num_blocks == 0
            || block_size == 0
            || head_dim == 0
            || head_dim > MAX_BLOCK_SPARSE_HEAD_DIM
            || rotary_dim == 0
            || !rotary_dim.is_multiple_of(2)
            || rotary_dim > head_dim
            || !eps.is_finite()
            || eps <= 0.0
            || !theta_base.is_finite()
            || theta_base <= 0.0
        {
            return Err(GpuError::Encode(
                "BlockPoolRmsNormMropeShape has invalid dimensions, rotary_dim, eps, or theta_base"
                    .to_owned(),
            ));
        }
        Ok(Self {
            num_blocks,
            block_size,
            head_dim,
            rotary_dim,
            raw_start_token,
            dst_start_block,
            pos_start_block,
            eps,
            theta_base,
        })
    }

    fn to_params(self) -> BlockPoolRmsNormMropeParams {
        BlockPoolRmsNormMropeParams {
            num_blocks: self.num_blocks as u32,
            block_size: self.block_size as u32,
            head_dim: self.head_dim as u32,
            rotary_dim: self.rotary_dim as u32,
            raw_start_token: self.raw_start_token as u32,
            dst_start_block: self.dst_start_block as u32,
            pos_start_block: self.pos_start_block as u32,
            eps: self.eps,
            theta_base: self.theta_base,
            pad0: 0,
        }
    }
}

metal_params! {
    #[allow(dead_code)]
    struct BlockIndexerQPrepParams {
        tokens: u32,
        num_heads: u32,
        head_dim: u32,
        rotary_dim: u32,
        pos_offset: u32,
        weight_head_stride: u32,
        apply_norm: u32,
        eps: f32,
        theta_base: f32,
        pad0: u32,
    }
}

/// Shape descriptor for fused BF16 [`encode_block_indexer_q_rmsnorm_mrope_bf16`] and
/// [`encode_block_indexer_q_f32_rmsnorm_mrope_bf16`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BlockIndexerQPrepShape {
    pub tokens: usize,
    pub num_heads: usize,
    pub head_dim: usize,
    pub rotary_dim: usize,
    pub pos_offset: usize,
    pub tiled_norm_weight: bool,
    pub apply_norm: bool,
    pub eps: f32,
    pub theta_base: f32,
}

impl BlockIndexerQPrepShape {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        tokens: usize,
        num_heads: usize,
        head_dim: usize,
        rotary_dim: usize,
        pos_offset: usize,
        tiled_norm_weight: bool,
        apply_norm: bool,
        eps: f32,
        theta_base: f32,
    ) -> Result<Self, GpuError> {
        if tokens == 0
            || num_heads == 0
            || head_dim == 0
            || head_dim > MAX_BLOCK_SPARSE_HEAD_DIM
            || rotary_dim == 0
            || !rotary_dim.is_multiple_of(2)
            || rotary_dim > head_dim
            || !eps.is_finite()
            || eps <= 0.0
            || !theta_base.is_finite()
            || theta_base <= 0.0
        {
            return Err(GpuError::Encode(
                "BlockIndexerQPrepShape has invalid dimensions, rotary_dim, eps, or theta_base"
                    .to_owned(),
            ));
        }
        Ok(Self {
            tokens,
            num_heads,
            head_dim,
            rotary_dim,
            pos_offset,
            tiled_norm_weight,
            apply_norm,
            eps,
            theta_base,
        })
    }

    fn to_params(self) -> BlockIndexerQPrepParams {
        let weight_stride = if self.tiled_norm_weight {
            self.head_dim as u32
        } else {
            0
        };
        BlockIndexerQPrepParams {
            tokens: self.tokens as u32,
            num_heads: self.num_heads as u32,
            head_dim: self.head_dim as u32,
            rotary_dim: self.rotary_dim as u32,
            pos_offset: self.pos_offset as u32,
            weight_head_stride: weight_stride,
            apply_norm: u32::from(self.apply_norm),
            eps: self.eps,
            theta_base: self.theta_base,
            pad0: 0,
        }
    }
}

metal_params! {
    #[allow(dead_code)]
    struct BlockIndexerScoreParams {
        tokens: u32,
        num_heads: u32,
        head_dim: u32,
        num_blocks: u32,
        block_size: u32,
        query_offset: u32,
        inv_sqrt_dim: f32,
    }
}

/// Shape descriptor for [`encode_block_indexer_score`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BlockIndexerScoreShape {
    pub tokens: usize,
    pub num_heads: usize,
    pub head_dim: usize,
    pub num_blocks: usize,
    pub block_size: usize,
    pub query_offset: usize,
}

impl BlockIndexerScoreShape {
    pub fn new(
        tokens: usize,
        num_heads: usize,
        head_dim: usize,
        num_blocks: usize,
        block_size: usize,
        query_offset: usize,
    ) -> Result<Self, GpuError> {
        if tokens == 0 || num_heads == 0 || head_dim == 0 || num_blocks == 0 || block_size == 0 {
            return Err(GpuError::Encode(
                "BlockIndexerScoreShape requires non-zero dimensions".to_owned(),
            ));
        }
        Ok(Self {
            tokens,
            num_heads,
            head_dim,
            num_blocks,
            block_size,
            query_offset,
        })
    }

    fn to_params(self) -> BlockIndexerScoreParams {
        BlockIndexerScoreParams {
            tokens: self.tokens as u32,
            num_heads: self.num_heads as u32,
            head_dim: self.head_dim as u32,
            num_blocks: self.num_blocks as u32,
            block_size: self.block_size as u32,
            query_offset: self.query_offset as u32,
            inv_sqrt_dim: 1.0f32 / (self.head_dim as f32).sqrt(),
        }
    }
}

metal_params! {
    #[allow(dead_code)]
    struct BlockIndexerTopkParams {
        tokens: u32,
        num_blocks: u32,
        topk_blocks: u32,
        block_size: u32,
        query_offset: u32,
        flags: u32,
        pad0: u32,
        pad1: u32,
    }
}

/// Shape descriptor for [`encode_block_indexer_topk`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BlockIndexerTopkShape {
    pub tokens: usize,
    pub num_blocks: usize,
    pub topk_blocks: usize,
    pub block_size: usize,
    pub query_offset: usize,
    pub dense_only: bool,
}

impl BlockIndexerTopkShape {
    pub fn new(
        tokens: usize,
        num_blocks: usize,
        topk_blocks: usize,
        block_size: usize,
        query_offset: usize,
        dense_only: bool,
    ) -> Result<Self, GpuError> {
        if tokens == 0 || topk_blocks == 0 || block_size == 0 {
            return Err(GpuError::Encode(
                "BlockIndexerTopkShape requires non-zero tokens, topk_blocks, and block_size"
                    .to_owned(),
            ));
        }
        if !dense_only && num_blocks == 0 {
            return Err(GpuError::Encode(
                "BlockIndexerTopkShape requires non-zero num_blocks when dense_only is false"
                    .to_owned(),
            ));
        }
        Ok(Self {
            tokens,
            num_blocks,
            topk_blocks,
            block_size,
            query_offset,
            dense_only,
        })
    }

    fn to_params(self) -> BlockIndexerTopkParams {
        let flags = if self.dense_only {
            BLOCK_TOPK_FLAG_DENSE_ONLY
        } else {
            0
        };
        BlockIndexerTopkParams {
            tokens: self.tokens as u32,
            num_blocks: self.num_blocks as u32,
            topk_blocks: self.topk_blocks as u32,
            block_size: self.block_size as u32,
            query_offset: self.query_offset as u32,
            flags,
            pad0: 0,
            pad1: 0,
        }
    }
}

metal_params! {
    #[allow(dead_code)]
    struct BlockSparseGqaSplitParams {
        tokens: u32,
        num_q_heads: u32,
        num_kv_heads: u32,
        head_dim: u32,
        topk_blocks: u32,
        block_size: u32,
        cache_len: u32,
        kv_row_bytes: u32,
        kv_scales_offset: u32,
        splits: u32,
        blocks_per_split: u32,
        scale: f32,
    }
}

/// Shape descriptor for direct-KV (`Fp32` / `Bf16` / `Int8`) Split-KV and
/// Metal 4 TensorOps block-sparse causal GQA attention.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BlockSparseGqaDirectShape {
    pub tokens: usize,
    pub num_q_heads: usize,
    pub num_kv_heads: usize,
    pub head_dim: usize,
    pub topk_blocks: usize,
    pub block_size: usize,
    pub cache_len: usize,
    pub kv_format: KvFormat,
    pub kv_row_bytes: usize,
    pub kv_scales_offset: usize,
    pub scale: f32,
}

impl BlockSparseGqaDirectShape {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        tokens: usize,
        num_q_heads: usize,
        num_kv_heads: usize,
        head_dim: usize,
        topk_blocks: usize,
        block_size: usize,
        cache_len: usize,
        kv_format: KvFormat,
        kv_row_bytes: usize,
        kv_scales_offset: usize,
        scale: f32,
    ) -> Result<Self, GpuError> {
        if tokens == 0
            || num_q_heads == 0
            || num_kv_heads == 0
            || !num_q_heads.is_multiple_of(num_kv_heads)
            || head_dim == 0
            || !head_dim.is_multiple_of(SIMDGROUP_WIDTH)
            || head_dim > MAX_BLOCK_SPARSE_HEAD_DIM
            || block_size == 0
            || cache_len == 0
            || kv_row_bytes == 0
            || !scale.is_finite()
        {
            return Err(GpuError::Encode(
                "BlockSparseGqaDirectShape has invalid dimensions, stride, or scale".to_owned(),
            ));
        }
        let kv_dim = num_kv_heads * head_dim;
        let min_row_bytes = match kv_format {
            KvFormat::Fp32 => kv_dim * size_of::<f32>(),
            KvFormat::Bf16 => kv_dim * size_of::<u16>(),
            KvFormat::Int8 => {
                if !kv_dim.is_multiple_of(32) || kv_scales_offset < kv_dim {
                    return Err(GpuError::Encode(
                        "BlockSparseGqaDirectShape Int8 requires kv_dim % 32 == 0 and valid scales_offset".to_owned(),
                    ));
                }
                kv_scales_offset + (kv_dim / 32) * size_of::<u16>()
            }
            KvFormat::HqK4V3 => {
                return Err(GpuError::Encode(
                    "BlockSparseGqaDirectShape does not support KvFormat::HqK4V3".to_owned(),
                ));
            }
        };
        if kv_row_bytes < min_row_bytes {
            return Err(GpuError::Encode(format!(
                "BlockSparseGqaDirectShape kv_row_bytes ({kv_row_bytes}) < required ({min_row_bytes})"
            )));
        }
        Ok(Self {
            tokens,
            num_q_heads,
            num_kv_heads,
            head_dim,
            topk_blocks,
            block_size,
            cache_len,
            kv_format,
            kv_row_bytes,
            kv_scales_offset,
            scale,
        })
    }

    fn to_params(self, splits: usize, blocks_per_split: usize) -> BlockSparseGqaSplitParams {
        BlockSparseGqaSplitParams {
            tokens: self.tokens as u32,
            num_q_heads: self.num_q_heads as u32,
            num_kv_heads: self.num_kv_heads as u32,
            head_dim: self.head_dim as u32,
            topk_blocks: self.topk_blocks as u32,
            block_size: self.block_size as u32,
            cache_len: self.cache_len as u32,
            kv_row_bytes: self.kv_row_bytes as u32,
            kv_scales_offset: self.kv_scales_offset as u32,
            splits: splits as u32,
            blocks_per_split: blocks_per_split as u32,
            scale: self.scale,
        }
    }
}

/// Plan Split-KV split count and blocks-per-split for direct block-sparse GQA.
///
/// Targets `~128` threadgroups to saturate 40-core Apple Silicon during decode
/// and small-batch steps (`tokens * num_kv_heads < 64`), while keeping
/// `splits == 1` (zero combine overhead) for prefill batches.
pub fn plan_block_sparse_splits(
    shape: BlockSparseGqaDirectShape,
    q_group_width: usize,
    max_splits: usize,
) -> (usize, usize) {
    let gqa = shape.num_q_heads / shape.num_kv_heads;
    let q_groups = gqa.div_ceil(q_group_width.max(1));
    let base_tgs = shape.tokens * shape.num_kv_heads * q_groups;
    let split_cap = max_splits.clamp(1, BLOCK_SPARSE_MAX_SPLITS);
    let cache_blocks = shape.cache_len.div_ceil(shape.block_size.max(1)).max(1);
    let active_blocks = shape.topk_blocks.min(cache_blocks);
    if base_tgs >= 64 || active_blocks <= 8 || split_cap == 1 {
        return (1, shape.topk_blocks.max(1));
    }
    let target_tgs = 128usize;
    let desired = target_tgs.div_ceil(base_tgs);
    let max_by_blocks = active_blocks.div_ceil(8).max(1);
    let splits = desired.min(max_by_blocks).min(split_cap).max(1);
    let blocks_per_split = shape.topk_blocks.div_ceil(splits).max(1);
    (splits, blocks_per_split)
}

/// Minimum query-row count at which [`plan_block_sparse_splits_r8`] saturates
/// one Apple10 wave (`base_tgs >= BLOCK_SPARSE_TENSOR_R8_WAVE_TGS`) and
/// executes single-split (`splits == 1`) with zero combine overhead.
pub fn block_sparse_r8_single_split_min_rows(num_q_heads: usize, num_kv_heads: usize) -> usize {
    let kv_heads = num_kv_heads.max(1);
    let gqa = (num_q_heads / kv_heads).max(1);
    let q_groups = gqa.div_ceil(BLOCK_SPARSE_TENSOR_R8_GQA_GROUP);
    let tgs_per_tile = kv_heads.saturating_mul(q_groups).max(1);
    let tiles_for_wave = BLOCK_SPARSE_TENSOR_R8_WAVE_TGS.div_ceil(tgs_per_tile);
    tiles_for_wave
        .saturating_sub(1)
        .saturating_mul(BLOCK_SPARSE_TENSOR_R8_TILE_ROWS)
        .saturating_add(1)
}

/// Plan Split-KV split count and step-count hint for 8-row tile-union Metal 4
/// TensorOps block-sparse GQA (`block_sparse_gqa_tensor_hd256_{bf16,int8}_r8`).
///
/// Sizing is derived strictly from hardware residency (`1` TG/core at `28.31 KiB`
/// static SRAM -> `40` TGs per `40`-core Apple10 wave) and the exact partial-vs-KV
/// byte crossover (`BLOCK_SPARSE_TENSOR_R8_MIN_SPLIT_KEYS = 128` keys: `64 KiB`
/// BF16 KV == `64 KiB` FP32 partial output per split).
pub fn plan_block_sparse_splits_r8(
    shape: BlockSparseGqaDirectShape,
    max_splits: usize,
) -> (usize, usize) {
    let gqa = shape.num_q_heads / shape.num_kv_heads;
    let q_groups = gqa.div_ceil(BLOCK_SPARSE_TENSOR_R8_GQA_GROUP);
    let num_tiles = shape.tokens.div_ceil(BLOCK_SPARSE_TENSOR_R8_TILE_ROWS);
    let base_tgs = num_tiles * shape.num_kv_heads * q_groups;
    let split_cap = max_splits.clamp(1, BLOCK_SPARSE_MAX_SPLITS);
    let expected_tile_keys = shape
        .cache_len
        .min((shape.topk_blocks + 1) * shape.block_size.max(1))
        .max(1);
    let expected_steps = expected_tile_keys
        .div_ceil(BLOCK_SPARSE_TENSOR_R8_STEP_KEYS)
        .max(1);
    let max_by_byte_crossover = expected_tile_keys / BLOCK_SPARSE_TENSOR_R8_MIN_SPLIT_KEYS;
    if base_tgs >= BLOCK_SPARSE_TENSOR_R8_WAVE_TGS || split_cap <= 1 || max_by_byte_crossover <= 1 {
        return (1, expected_steps);
    }
    let desired = BLOCK_SPARSE_TENSOR_R8_WAVE_TGS.div_ceil(base_tgs);
    let splits = desired.min(max_by_byte_crossover).min(split_cap).max(1);
    let steps_per_split = expected_steps.div_ceil(splits).max(1);
    (splits, steps_per_split)
}

/// Sub-buffer byte offsets `(q_bf16_off, lists_off, counts_off, list_stride, total_bytes)`
/// inside `partial` for [`encode_block_sparse_gqa_tensor_r8`].
///
/// When `splits == 1`, `r8` writes final normalized FP32 outputs directly to `out`
/// and uses `partial[0..total_bytes]` for tile-packed BF16 `Q`, pre-unioned
/// per-tile block lists (`stride = 8 * (topk_blocks + 1)`, zero overflow), and
/// per-tile union counts. When `splits > 1`, Split-KV FP32 partials occupy
/// `partial[0..q_bf16_off]` and the pre-pass workspace follows immediately at
/// 16-byte-aligned offsets.
pub fn block_sparse_r8_workspace_layout(
    shape: BlockSparseGqaDirectShape,
    splits: usize,
) -> (usize, usize, usize, usize, usize) {
    let split_partials_bytes = if splits <= 1 {
        0
    } else {
        block_sparse_split_partial_bytes(splits * shape.tokens * shape.num_q_heads, shape.head_dim)
            .next_multiple_of(16)
    };
    let num_tiles = shape.tokens.div_ceil(BLOCK_SPARSE_TENSOR_R8_TILE_ROWS);
    let gqa = shape.num_q_heads / shape.num_kv_heads;
    let q_groups = gqa.div_ceil(BLOCK_SPARSE_TENSOR_R8_GQA_GROUP);
    let fused_m = BLOCK_SPARSE_TENSOR_R8_TILE_ROWS * BLOCK_SPARSE_TENSOR_R8_GQA_GROUP;

    let q_bf16_off = split_partials_bytes;
    let q_bf16_bytes =
        (num_tiles * shape.num_kv_heads * q_groups * fused_m * shape.head_dim * size_of::<u16>())
            .next_multiple_of(16);

    let lists_off = q_bf16_off + q_bf16_bytes;
    let list_stride = BLOCK_SPARSE_TENSOR_R8_TILE_ROWS * (shape.topk_blocks + 1);
    let lists_bytes = (num_tiles * list_stride * size_of::<u32>()).next_multiple_of(16);

    let counts_off = lists_off + lists_bytes;
    let counts_bytes = (num_tiles * size_of::<u32>()).next_multiple_of(16);

    let total_bytes = counts_off + counts_bytes;
    (q_bf16_off, lists_off, counts_off, list_stride, total_bytes)
}

/// Minimum `partial` buffer byte capacity required by [`encode_block_sparse_gqa_tensor_r8`]
/// for a given [`BlockSparseGqaDirectShape`] and `splits` count.
pub fn block_sparse_r8_partial_bytes(shape: BlockSparseGqaDirectShape, splits: usize) -> usize {
    block_sparse_r8_workspace_layout(shape, splits).4
}

/// Sub-buffer byte offsets `(q_bf16_off, lists_off, counts_off, list_stride, total_bytes)`
/// inside `partial` for [`encode_block_sparse_gqa_tree_buf_tensor_r8`].
///
/// Reserves enough tile-list capacity for `8 * topk_blocks` selected prefix blocks plus
/// all blocks spanning the `[tree_base .. tree_base + 16)` speculative tree tail (`>= 1`
/// block size, zero union overflow).
pub fn block_sparse_tree_r8_workspace_layout(
    shape: BlockSparseGqaDirectShape,
    splits: usize,
) -> (usize, usize, usize, usize, usize) {
    let split_partials_bytes = if splits <= 1 {
        0
    } else {
        block_sparse_split_partial_bytes(splits * shape.tokens * shape.num_q_heads, shape.head_dim)
            .next_multiple_of(16)
    };
    let num_tiles = shape.tokens.div_ceil(BLOCK_SPARSE_TENSOR_R8_TILE_ROWS);
    let gqa = shape.num_q_heads / shape.num_kv_heads;
    let q_groups = gqa.div_ceil(BLOCK_SPARSE_TENSOR_R8_GQA_GROUP);
    let fused_m = BLOCK_SPARSE_TENSOR_R8_TILE_ROWS * BLOCK_SPARSE_TENSOR_R8_GQA_GROUP;

    let q_bf16_off = split_partials_bytes;
    let q_bf16_bytes =
        (num_tiles * shape.num_kv_heads * q_groups * fused_m * shape.head_dim * size_of::<u16>())
            .next_multiple_of(16);

    let lists_off = q_bf16_off + q_bf16_bytes;
    let tail_slack =
        (16usize.div_ceil(shape.block_size.max(1)) + 1).max(BLOCK_SPARSE_TENSOR_R8_TILE_ROWS);
    let list_stride = BLOCK_SPARSE_TENSOR_R8_TILE_ROWS * shape.topk_blocks + tail_slack;
    let lists_bytes = (num_tiles * list_stride * size_of::<u32>()).next_multiple_of(16);

    let counts_off = lists_off + lists_bytes;
    let counts_bytes = (num_tiles * size_of::<u32>()).next_multiple_of(16);

    let total_bytes = counts_off + counts_bytes;
    (q_bf16_off, lists_off, counts_off, list_stride, total_bytes)
}

/// Minimum `partial` buffer byte capacity required by
/// [`encode_block_sparse_gqa_tree_buf_tensor_r8`] for a given
/// [`BlockSparseGqaDirectShape`] and `splits` count.
pub fn block_sparse_tree_r8_partial_bytes(
    shape: BlockSparseGqaDirectShape,
    splits: usize,
) -> usize {
    block_sparse_tree_r8_workspace_layout(shape, splits).4
}

/// Minimum partial-output buffer size in bytes for Split-KV block-sparse GQA.
pub const fn block_sparse_split_partial_bytes(max_split_slots: usize, head_dim: usize) -> usize {
    max_split_slots * head_dim * size_of::<f32>()
}

/// Minimum metadata buffer size in bytes (`float2(max, sum)`) for Split-KV
/// block-sparse GQA.
pub const fn block_sparse_split_meta_bytes(max_split_slots: usize) -> usize {
    max_split_slots * 2 * size_of::<f32>()
}

metal_params! {
    #[allow(dead_code)]
    struct BlockSparseGqaParams {
        tokens: u32,
        num_q_heads: u32,
        num_kv_heads: u32,
        head_dim: u32,
        topk_blocks: u32,
        block_size: u32,
        cache_len: u32,
        scale: f32,
    }
}

/// Shape descriptor for [`encode_block_sparse_gqa`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BlockSparseGqaShape {
    pub tokens: usize,
    pub num_q_heads: usize,
    pub num_kv_heads: usize,
    pub head_dim: usize,
    pub topk_blocks: usize,
    pub block_size: usize,
    pub cache_len: usize,
    pub scale: f32,
}

impl BlockSparseGqaShape {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        tokens: usize,
        num_q_heads: usize,
        num_kv_heads: usize,
        head_dim: usize,
        topk_blocks: usize,
        block_size: usize,
        cache_len: usize,
        scale: f32,
    ) -> Result<Self, GpuError> {
        if tokens == 0
            || num_q_heads == 0
            || num_kv_heads == 0
            || !num_q_heads.is_multiple_of(num_kv_heads)
            || head_dim == 0
            || !head_dim.is_multiple_of(SIMDGROUP_WIDTH)
            || head_dim > MAX_BLOCK_SPARSE_HEAD_DIM
            || block_size == 0
            || cache_len == 0
            || !scale.is_finite()
        {
            return Err(GpuError::Encode(
                "BlockSparseGqaShape has invalid dimensions or scale".to_owned(),
            ));
        }
        Ok(Self {
            tokens,
            num_q_heads,
            num_kv_heads,
            head_dim,
            topk_blocks,
            block_size,
            cache_len,
            scale,
        })
    }

    fn to_params(self) -> BlockSparseGqaParams {
        BlockSparseGqaParams {
            tokens: self.tokens as u32,
            num_q_heads: self.num_q_heads as u32,
            num_kv_heads: self.num_kv_heads as u32,
            head_dim: self.head_dim as u32,
            topk_blocks: self.topk_blocks as u32,
            block_size: self.block_size as u32,
            cache_len: self.cache_len as u32,
            scale: self.scale,
        }
    }
}

/// Encode per-group RMSNorm over `[tokens, num_groups, group_dim]` with
/// per-group weights `[num_groups, group_dim]`.
pub fn encode_grouped_rmsnorm(
    encoder: &Encoder<'_>,
    shape: GroupedRmsNormShape,
    x: &Buffer,
    weight: &Buffer,
    out: &Buffer,
) -> Result<(), GpuError> {
    let io_bytes = shape.tokens * shape.num_groups * shape.group_dim * size_of::<f32>();
    let w_bytes = shape.num_groups * shape.group_dim * size_of::<f32>();
    check_min_bytes(x, io_bytes, "grouped_rmsnorm.x")?;
    check_min_bytes(weight, w_bytes, "grouped_rmsnorm.weight")?;
    check_min_bytes(out, io_bytes, "grouped_rmsnorm.out")?;

    let params = shape.to_params();
    let threads = reduction_threads(shape.group_dim);
    encoder.bind(0, x);
    encoder.bind(1, weight);
    encoder.bind(2, out);
    encoder.set_bytes(3, params.as_bytes());
    encoder.dispatch_threadgroups(
        GROUPED_RMSNORM_KERNEL,
        shape.tokens * shape.num_groups,
        1,
        threads,
    )
}

/// Encode `out[t, c] = silu(src[t, col_offset + c] * inv_scale)`.
pub fn encode_hc_silu_scale(
    encoder: &Encoder<'_>,
    shape: StridedUnaryScaleShape,
    src: &Buffer,
    out: &Buffer,
) -> Result<(), GpuError> {
    check_min_bytes(
        src,
        shape.tokens * shape.src_stride * size_of::<f32>(),
        "hc_silu_scale.src",
    )?;
    check_min_bytes(
        out,
        shape.tokens * shape.width * size_of::<f32>(),
        "hc_silu_scale.out",
    )?;
    let params = shape.to_params();
    encoder.bind(0, src);
    encoder.bind(1, out);
    encoder.set_bytes(2, params.as_bytes());
    encoder.dispatch_1d(HC_SILU_SCALE_KERNEL, shape.tokens * shape.width)
}

/// Encode `out[t, c] = 2 * sigmoid(src[t, col_offset + c] * inv_scale)`.
pub fn encode_hc_inject_gate(
    encoder: &Encoder<'_>,
    shape: StridedUnaryScaleShape,
    src: &Buffer,
    out: &Buffer,
) -> Result<(), GpuError> {
    check_min_bytes(
        src,
        shape.tokens * shape.src_stride * size_of::<f32>(),
        "hc_inject_gate.src",
    )?;
    check_min_bytes(
        out,
        shape.tokens * shape.width * size_of::<f32>(),
        "hc_inject_gate.out",
    )?;
    let params = shape.to_params();
    encoder.bind(0, src);
    encoder.bind(1, out);
    encoder.set_bytes(2, params.as_bytes());
    encoder.dispatch_1d(HC_INJECT_GATE_KERNEL, shape.tokens * shape.width)
}

/// Encode `out[t, d] = (1 / num_streams) * sum_s(sigmoid(up_gate[t, s, d]) * normed[t, s, d])`.
pub fn encode_hc_gated_mix(
    encoder: &Encoder<'_>,
    shape: HcGatedMixShape,
    normed: &Buffer,
    up_gate: &Buffer,
    out: &Buffer,
) -> Result<(), GpuError> {
    let stream_bytes = shape.tokens * shape.num_streams * shape.hidden_size * size_of::<f32>();
    let out_bytes = shape.tokens * shape.hidden_size * size_of::<f32>();
    check_min_bytes(normed, stream_bytes, "hc_gated_mix.normed")?;
    check_min_bytes(up_gate, stream_bytes, "hc_gated_mix.up_gate")?;
    check_min_bytes(out, out_bytes, "hc_gated_mix.out")?;
    let params = shape.to_params();
    encoder.bind(0, normed);
    encoder.bind(1, up_gate);
    encoder.bind(2, out);
    encoder.set_bytes(3, params.as_bytes());
    if shape.hidden_size.is_multiple_of(4)
        && normed.span.start().is_multiple_of(16)
        && up_gate.span.start().is_multiple_of(16)
        && out.span.start().is_multiple_of(16)
        && encoder
            .device
            .pipelines
            .contains_key(HC_GATED_MIX_VEC4_KERNEL)
    {
        encoder.dispatch_1d(
            HC_GATED_MIX_VEC4_KERNEL,
            shape.tokens * (shape.hidden_size / 4),
        )
    } else {
        encoder.dispatch_1d(HC_GATED_MIX_KERNEL, shape.tokens * shape.hidden_size)
    }
}

/// Encode `out[t, s, d] = hyper[t, s, d] + branch[t, d] * inject_w[t, s]`.
/// `out` may alias `hyper`.
pub fn encode_hc_inject_scale_add(
    encoder: &Encoder<'_>,
    shape: HcGatedMixShape,
    hyper: &Buffer,
    branch: &Buffer,
    inject_w: &Buffer,
    out: &Buffer,
) -> Result<(), GpuError> {
    encode_hc_inject_scale_add_bf16_rows(encoder, shape, 0, hyper, branch, inject_w, out)
}

/// Like [`encode_hc_inject_scale_add`], optionally reducing `branch_bf16_rows`
/// (`> 0`, `shape.tokens == 1`) pre-weighted BF16 rows from `branch` directly in registers.
pub fn encode_hc_inject_scale_add_bf16_rows(
    encoder: &Encoder<'_>,
    shape: HcGatedMixShape,
    branch_bf16_rows: usize,
    hyper: &Buffer,
    branch: &Buffer,
    inject_w: &Buffer,
    out: &Buffer,
) -> Result<(), GpuError> {
    if branch_bf16_rows > 0 && shape.tokens != 1 {
        return Err(GpuError::Encode(
            "hc_inject_scale_add branch_bf16_rows > 0 requires tokens == 1".to_owned(),
        ));
    }
    let stream_bytes = shape.tokens * shape.num_streams * shape.hidden_size * size_of::<f32>();
    let branch_bytes = if branch_bf16_rows > 0 {
        branch_bf16_rows * shape.hidden_size * size_of::<u16>()
    } else {
        shape.tokens * shape.hidden_size * size_of::<f32>()
    };
    let w_bytes = shape.tokens * shape.num_streams * size_of::<f32>();
    check_min_bytes(hyper, stream_bytes, "hc_inject_scale_add.hyper")?;
    check_min_bytes(branch, branch_bytes, "hc_inject_scale_add.branch")?;
    check_min_bytes(inject_w, w_bytes, "hc_inject_scale_add.inject_w")?;
    check_min_bytes(out, stream_bytes, "hc_inject_scale_add.out")?;
    let params = shape.to_params_with_bf16_rows(branch_bf16_rows);
    encoder.bind(0, hyper);
    encoder.bind(1, branch);
    encoder.bind(2, inject_w);
    encoder.bind(3, out);
    encoder.set_bytes(4, params.as_bytes());
    encoder.dispatch_1d(
        HC_INJECT_SCALE_ADD_KERNEL,
        shape.tokens * shape.num_streams * shape.hidden_size,
    )
}

/// Encode signed-sqrt per-stream dot gate multiplied with broadcast value.
pub fn encode_gated_broadcast_mul(
    encoder: &Encoder<'_>,
    shape: GatedBroadcastMulShape,
    keys: &Buffer,
    queries: &Buffer,
    values: &Buffer,
    out: &Buffer,
) -> Result<(), GpuError> {
    let stream_bytes = shape.tokens * shape.num_streams * shape.hidden_size * size_of::<f32>();
    let value_bytes = shape.tokens * shape.hidden_size * size_of::<f32>();
    check_min_bytes(keys, stream_bytes, "gated_broadcast_mul.keys")?;
    check_min_bytes(queries, stream_bytes, "gated_broadcast_mul.queries")?;
    check_min_bytes(values, value_bytes, "gated_broadcast_mul.values")?;
    check_min_bytes(out, stream_bytes, "gated_broadcast_mul.out")?;

    let params = shape.to_params();
    let threads = reduction_threads(shape.hidden_size);
    encoder.bind(0, keys);
    encoder.bind(1, queries);
    encoder.bind(2, values);
    encoder.bind(3, out);
    encoder.set_bytes(4, params.as_bytes());
    encoder.dispatch_threadgroups(
        GATED_BROADCAST_MUL_KERNEL,
        shape.tokens * shape.num_streams,
        1,
        threads,
    )
}

/// Encode depthwise causal dilated Conv1d + SiLU + residual add with in-place
/// rolling `state` update.
#[allow(clippy::too_many_arguments)]
pub fn encode_dilated_conv1d_silu_add(
    encoder: &Encoder<'_>,
    shape: DilatedConvShape,
    x: &Buffer,
    weight: &Buffer,
    state: &Buffer,
    residual_a: &Buffer,
    residual_b: &Buffer,
    out: &Buffer,
) -> Result<(), GpuError> {
    let io_bytes = shape.tokens * shape.channels * size_of::<f32>();
    let w_bytes = shape.channels * shape.kernel_size * size_of::<f32>();
    let state_bytes = shape.state_len() * shape.channels * size_of::<f32>();
    check_min_bytes(x, io_bytes, "dilated_conv1d.x")?;
    check_min_bytes(weight, w_bytes, "dilated_conv1d.weight")?;
    if state_bytes > 0 {
        check_min_bytes(state, state_bytes, "dilated_conv1d.state")?;
    }
    check_min_bytes(residual_a, io_bytes, "dilated_conv1d.residual_a")?;
    check_min_bytes(residual_b, io_bytes, "dilated_conv1d.residual_b")?;
    check_min_bytes(out, io_bytes, "dilated_conv1d.out")?;

    let params = shape.to_params();
    encoder.bind(0, x);
    encoder.bind(1, weight);
    encoder.bind(2, state);
    encoder.bind(3, residual_a);
    encoder.bind(4, residual_b);
    encoder.bind(5, out);
    encoder.set_bytes(6, params.as_bytes());
    encoder.dispatch_1d(DILATED_CONV1D_SILU_ADD_KERNEL, shape.channels)
}

/// Encode non-mutating tree depthwise dilated Conv1d + SiLU + two-operand residual add
/// (`dilated_conv1d_silu_add_tree_f32`) for speculative tree verification.
#[allow(clippy::too_many_arguments)]
pub fn encode_dilated_conv1d_silu_add_tree(
    encoder: &Encoder<'_>,
    shape: DilatedConvShape,
    x: &Buffer,
    weight: &Buffer,
    state: &Buffer,
    residual_a: &Buffer,
    residual_b: &Buffer,
    conv_idx: &Buffer,
    out: &Buffer,
) -> Result<(), GpuError> {
    let io_bytes = shape.tokens * shape.channels * size_of::<f32>();
    let w_bytes = shape.channels * shape.kernel_size * size_of::<f32>();
    let state_bytes = shape.state_len() * shape.channels * size_of::<f32>();
    let idx_bytes = shape.tokens * shape.kernel_size * size_of::<i32>();
    check_min_bytes(x, io_bytes, "dilated_conv1d_tree.x")?;
    check_min_bytes(weight, w_bytes, "dilated_conv1d_tree.weight")?;
    if state_bytes > 0 {
        check_min_bytes(state, state_bytes, "dilated_conv1d_tree.state")?;
    }
    check_min_bytes(residual_a, io_bytes, "dilated_conv1d_tree.residual_a")?;
    check_min_bytes(residual_b, io_bytes, "dilated_conv1d_tree.residual_b")?;
    check_min_bytes(conv_idx, idx_bytes, "dilated_conv1d_tree.conv_idx")?;
    check_min_bytes(out, io_bytes, "dilated_conv1d_tree.out")?;

    let params = shape.to_params();
    encoder.bind(0, x);
    encoder.bind(1, weight);
    encoder.bind(2, state);
    encoder.bind(3, residual_a);
    encoder.bind(4, residual_b);
    encoder.bind(5, conv_idx);
    encoder.bind(6, out);
    encoder.set_bytes(7, params.as_bytes());
    encoder.dispatch_1d(DILATED_CONV1D_SILU_ADD_TREE_KERNEL, shape.channels)
}

metal_params! {
    #[allow(dead_code)]
    struct ScalarGateAddParams {
        tokens: u32,
        width: u32,
    }
}

/// Encode `dst[t, d] += src[t, d] * sigmoid(gate[t])`.
pub fn encode_scalar_sigmoid_gate_add(
    encoder: &Encoder<'_>,
    tokens: usize,
    width: usize,
    dst: &Buffer,
    src: &Buffer,
    gate: &Buffer,
) -> Result<(), GpuError> {
    if tokens == 0 || width == 0 {
        return Err(GpuError::Encode(
            "encode_scalar_sigmoid_gate_add requires non-zero tokens and width".to_owned(),
        ));
    }
    let io_bytes = tokens * width * size_of::<f32>();
    check_min_bytes(dst, io_bytes, "scalar_sigmoid_gate_add.dst")?;
    check_min_bytes(src, io_bytes, "scalar_sigmoid_gate_add.src")?;
    check_min_bytes(
        gate,
        tokens * size_of::<f32>(),
        "scalar_sigmoid_gate_add.gate",
    )?;
    let params = ScalarGateAddParams {
        tokens: tokens as u32,
        width: width as u32,
    };
    encoder.bind(0, dst);
    encoder.bind(1, src);
    encoder.bind(2, gate);
    encoder.set_bytes(3, params.as_bytes());
    encoder.dispatch_1d(SCALAR_SIGMOID_GATE_ADD_KERNEL, tokens * width)
}

/// Encode block mean pooling of raw indexer keys.
pub fn encode_block_pool_mean(
    encoder: &Encoder<'_>,
    shape: BlockPoolMeanShape,
    raw_keys: &Buffer,
    pooled_keys: &Buffer,
) -> Result<(), GpuError> {
    let raw_end_tok = shape.raw_start_token + shape.num_blocks * shape.block_size;
    let dst_end_blk = shape.dst_start_block + shape.num_blocks;
    check_min_bytes(
        raw_keys,
        raw_end_tok * shape.dim * size_of::<f32>(),
        "block_pool_mean.raw_keys",
    )?;
    check_min_bytes(
        pooled_keys,
        dst_end_blk * shape.dim * size_of::<f32>(),
        "block_pool_mean.pooled_keys",
    )?;
    let params = shape.to_params();
    encoder.bind(0, raw_keys);
    encoder.bind(1, pooled_keys);
    encoder.set_bytes(2, params.as_bytes());
    encoder.dispatch_1d(BLOCK_POOL_MEAN_KERNEL, shape.num_blocks * shape.dim)
}

/// Encode fused BF16 block mean-pooling + RMSNorm + split-half 3D interleaved
/// MRoPE (`block_pool_rmsnorm_mrope_bf16`), reading BF16 [`RawBf16Act`] raw
/// indexer keys and writing rotated BF16 [`RawBf16Act`] pooled block keys with
/// zero intermediate scratch buffers.
pub fn encode_block_pool_rmsnorm_mrope_bf16(
    encoder: &Encoder<'_>,
    shape: BlockPoolRmsNormMropeShape,
    raw_keys: &RawBf16Act,
    k_norm_weight: &Buffer,
    block_positions: &Buffer,
    mrope_selector: &Buffer,
    pooled_keys: &RawBf16Act,
) -> Result<(), GpuError> {
    if !encoder.supports_block_sparse_tensor() {
        return Err(GpuError::Encode(
            "block_pool_rmsnorm_mrope_bf16 requires Apple10+ Metal 4 block_sparse_tensor support"
                .to_owned(),
        ));
    }
    ensure_disjoint_buffers(
        raw_keys.buf(),
        "block_pool_rmsnorm_mrope_bf16.raw_keys",
        pooled_keys.buf(),
        "block_pool_rmsnorm_mrope_bf16.pooled_keys",
    )?;
    check_span_align(raw_keys.buf(), 16, "block_pool_rmsnorm_mrope_bf16.raw_keys")?;
    check_span_align(
        k_norm_weight,
        4,
        "block_pool_rmsnorm_mrope_bf16.k_norm_weight",
    )?;
    check_span_align(
        block_positions,
        4,
        "block_pool_rmsnorm_mrope_bf16.block_positions",
    )?;
    check_span_align(
        pooled_keys.buf(),
        16,
        "block_pool_rmsnorm_mrope_bf16.pooled_keys",
    )?;
    let raw_end_tok = shape
        .raw_start_token
        .checked_add(
            shape
                .num_blocks
                .checked_mul(shape.block_size)
                .ok_or_else(|| GpuError::Encode("block_pool raw_end_tok overflow".to_owned()))?,
        )
        .ok_or_else(|| GpuError::Encode("block_pool raw_end_tok overflow".to_owned()))?;
    let dst_end_blk = shape
        .dst_start_block
        .checked_add(shape.num_blocks)
        .ok_or_else(|| GpuError::Encode("block_pool dst_end_blk overflow".to_owned()))?;
    let pos_end_blk = shape
        .pos_start_block
        .checked_add(shape.num_blocks)
        .ok_or_else(|| GpuError::Encode("block_pool pos_end_blk overflow".to_owned()))?;
    if raw_keys.cols() != shape.head_dim || raw_keys.rows() < raw_end_tok {
        return Err(GpuError::Encode(format!(
            "block_pool_rmsnorm_mrope_bf16.raw_keys shape [{} x {}] < required [{} x {}]",
            raw_keys.rows(),
            raw_keys.cols(),
            raw_end_tok,
            shape.head_dim
        )));
    }
    if pooled_keys.cols() != shape.head_dim || pooled_keys.rows() < dst_end_blk {
        return Err(GpuError::Encode(format!(
            "block_pool_rmsnorm_mrope_bf16.pooled_keys shape [{} x {}] < required [{} x {}]",
            pooled_keys.rows(),
            pooled_keys.cols(),
            dst_end_blk,
            shape.head_dim
        )));
    }
    check_min_bytes(
        k_norm_weight,
        shape.head_dim * size_of::<f32>(),
        "block_pool_rmsnorm_mrope_bf16.k_norm_weight",
    )?;
    check_min_bytes(
        block_positions,
        pos_end_blk * 3 * size_of::<i32>(),
        "block_pool_rmsnorm_mrope_bf16.block_positions",
    )?;
    check_min_bytes(
        mrope_selector,
        shape.rotary_dim / 2,
        "block_pool_rmsnorm_mrope_bf16.mrope_selector",
    )?;

    let params = shape.to_params();
    encoder.bind(0, raw_keys.buf());
    encoder.bind(1, k_norm_weight);
    encoder.bind(2, block_positions);
    encoder.bind(3, mrope_selector);
    encoder.bind(4, pooled_keys.buf());
    encoder.set_bytes(5, params.as_bytes());
    encoder.dispatch_threadgroups(
        BLOCK_POOL_RMSNORM_MROPE_BF16_KERNEL,
        shape.num_blocks,
        1,
        indexer_prep_tg_threads(shape.head_dim),
    )
}

#[allow(clippy::too_many_arguments)]
fn validate_and_encode_indexer_q_prep_bf16(
    encoder: &Encoder<'_>,
    kernel: &'static str,
    shape: BlockIndexerQPrepShape,
    q_in_buf: &Buffer,
    q_in_rows: usize,
    q_in_cols: usize,
    q_norm_weight: &Buffer,
    positions: &Buffer,
    mrope_selector: &Buffer,
    q_out: &RawBf16Act,
) -> Result<(), GpuError> {
    if !encoder.supports_block_sparse_tensor() {
        return Err(GpuError::Encode(format!(
            "{kernel} requires Apple10+ Metal 4 block_sparse_tensor support"
        )));
    }
    ensure_disjoint_buffers(
        q_in_buf,
        "indexer_q_prep.q_in",
        q_out.buf(),
        "indexer_q_prep.q_out",
    )?;
    check_span_align(q_in_buf, 16, "indexer_q_prep.q_in")?;
    check_span_align(q_norm_weight, 4, "indexer_q_prep.q_norm_weight")?;
    check_span_align(positions, 4, "indexer_q_prep.positions")?;
    check_span_align(q_out.buf(), 16, "indexer_q_prep.q_out")?;

    let expected_cols = shape.num_heads * shape.head_dim;
    if q_in_rows < shape.tokens || q_in_cols != expected_cols {
        return Err(GpuError::Encode(format!(
            "{kernel}.q_in shape [{q_in_rows} x {q_in_cols}] mismatch with required [{} x {expected_cols}]",
            shape.tokens
        )));
    }
    if q_out.rows() < shape.tokens || q_out.cols() != expected_cols {
        return Err(GpuError::Encode(format!(
            "{kernel}.q_out shape [{} x {}] mismatch with required [{} x {expected_cols}]",
            q_out.rows(),
            q_out.cols(),
            shape.tokens
        )));
    }
    if shape.apply_norm {
        let req_w_elems = if shape.tiled_norm_weight {
            expected_cols
        } else {
            shape.head_dim
        };
        check_min_bytes(
            q_norm_weight,
            req_w_elems * size_of::<f32>(),
            "indexer_q_prep.q_norm_weight",
        )?;
    }
    let pos_end = shape
        .pos_offset
        .checked_add(shape.tokens)
        .ok_or_else(|| GpuError::Encode("indexer_q_prep pos_end overflow".to_owned()))?;
    check_min_bytes(
        positions,
        pos_end * 3 * size_of::<i32>(),
        "indexer_q_prep.positions",
    )?;
    check_min_bytes(
        mrope_selector,
        shape.rotary_dim / 2,
        "indexer_q_prep.mrope_selector",
    )?;

    let params = shape.to_params();
    encoder.bind(0, q_in_buf);
    encoder.bind(1, q_norm_weight);
    encoder.bind(2, positions);
    encoder.bind(3, mrope_selector);
    encoder.bind(4, q_out.buf());
    encoder.set_bytes(5, params.as_bytes());
    encoder.dispatch_threadgroups(
        kernel,
        shape.num_heads,
        shape.tokens,
        indexer_prep_tg_threads(shape.head_dim),
    )
}

/// Encode fused BF16 query per-head RMSNorm (optional) + split-half 3D
/// interleaved MRoPE (`block_indexer_q_rmsnorm_mrope_bf16`) from [`RawBf16Act`]
/// input into [`RawBf16Act`] output.
pub fn encode_block_indexer_q_rmsnorm_mrope_bf16(
    encoder: &Encoder<'_>,
    shape: BlockIndexerQPrepShape,
    q_in: &RawBf16Act,
    q_norm_weight: &Buffer,
    positions: &Buffer,
    mrope_selector: &Buffer,
    q_out: &RawBf16Act,
) -> Result<(), GpuError> {
    validate_and_encode_indexer_q_prep_bf16(
        encoder,
        BLOCK_INDEXER_Q_RMSNORM_MROPE_BF16_KERNEL,
        shape,
        q_in.buf(),
        q_in.rows(),
        q_in.cols(),
        q_norm_weight,
        positions,
        mrope_selector,
        q_out,
    )
}

/// Encode fused FP32->BF16 query per-head RMSNorm (optional) + split-half 3D
/// interleaved MRoPE (`block_indexer_q_f32_rmsnorm_mrope_bf16`) from [`F32Act`]
/// input into [`RawBf16Act`] output.
pub fn encode_block_indexer_q_f32_rmsnorm_mrope_bf16(
    encoder: &Encoder<'_>,
    shape: BlockIndexerQPrepShape,
    q_in: &F32Act,
    q_norm_weight: &Buffer,
    positions: &Buffer,
    mrope_selector: &Buffer,
    q_out: &RawBf16Act,
) -> Result<(), GpuError> {
    validate_and_encode_indexer_q_prep_bf16(
        encoder,
        BLOCK_INDEXER_Q_F32_RMSNORM_MROPE_BF16_KERNEL,
        shape,
        q_in.buf(),
        q_in.rows(),
        q_in.cols(),
        q_norm_weight,
        positions,
        mrope_selector,
        q_out,
    )
}

/// Encode ReLU-summed BF16->FP32 block indexer scoring over [`RawBf16Act`]
/// rotated queries and [`RawBf16Act`] pooled block keys.
pub fn encode_block_indexer_score_bf16(
    encoder: &Encoder<'_>,
    shape: BlockIndexerScoreShape,
    q: &RawBf16Act,
    pooled_k: &RawBf16Act,
    scores: &Buffer,
) -> Result<(), GpuError> {
    if !encoder.supports_block_sparse_tensor() {
        return Err(GpuError::Encode(
            "block_indexer_score_bf16 requires Apple10+ Metal 4 block_sparse_tensor support"
                .to_owned(),
        ));
    }
    check_span_align(q.buf(), 16, "block_indexer_score_bf16.q")?;
    check_span_align(pooled_k.buf(), 16, "block_indexer_score_bf16.pooled_k")?;
    check_span_align(scores, 4, "block_indexer_score_bf16.scores")?;
    let expected_q_cols = shape.num_heads * shape.head_dim;
    if q.rows() < shape.tokens || q.cols() != expected_q_cols {
        return Err(GpuError::Encode(format!(
            "block_indexer_score_bf16.q shape [{} x {}] < required [{} x {expected_q_cols}]",
            q.rows(),
            q.cols(),
            shape.tokens
        )));
    }
    if pooled_k.rows() < shape.num_blocks || pooled_k.cols() != shape.head_dim {
        return Err(GpuError::Encode(format!(
            "block_indexer_score_bf16.pooled_k shape [{} x {}] < required [{} x {}]",
            pooled_k.rows(),
            pooled_k.cols(),
            shape.num_blocks,
            shape.head_dim
        )));
    }
    check_min_bytes(
        scores,
        shape.tokens * shape.num_blocks * size_of::<f32>(),
        "block_indexer_score_bf16.scores",
    )?;
    let params = shape.to_params();
    encoder.bind(0, q.buf());
    encoder.bind(1, pooled_k.buf());
    encoder.bind(2, scores);
    encoder.set_bytes(3, params.as_bytes());
    let use_tensor = shape.num_heads == 4
        && shape.head_dim == 128
        && shape.tokens >= 2
        && shape.num_blocks >= 64;
    if use_tensor {
        encoder.dispatch_threadgroups(
            BLOCK_INDEXER_SCORE_TENSOR_BF16_KERNEL,
            shape.num_blocks.div_ceil(64),
            shape.tokens.div_ceil(16),
            128,
        )
    } else {
        // SLOW PATH (tokens == 1, num_blocks < 64, or non-4x128 geometry):
        // 1-simdgroup BF16 dot-product scorer avoids 16x64 matmul2d tile padding waste.
        encoder.dispatch_threadgroups(
            BLOCK_INDEXER_SCORE_BF16_KERNEL,
            shape.num_blocks.div_ceil(4),
            shape.tokens,
            SIMDGROUP_WIDTH,
        )
    }
}

/// Encode ReLU-summed FP32 block indexer scoring.
pub fn encode_block_indexer_score(
    encoder: &Encoder<'_>,
    shape: BlockIndexerScoreShape,
    q: &Buffer,
    pooled_k: &Buffer,
    scores: &Buffer,
) -> Result<(), GpuError> {
    check_min_bytes(
        q,
        shape.tokens * shape.num_heads * shape.head_dim * size_of::<f32>(),
        "block_indexer_score.q",
    )?;
    check_min_bytes(
        pooled_k,
        shape.num_blocks * shape.head_dim * size_of::<f32>(),
        "block_indexer_score.pooled_k",
    )?;
    check_min_bytes(
        scores,
        shape.tokens * shape.num_blocks * size_of::<f32>(),
        "block_indexer_score.scores",
    )?;
    let params = shape.to_params();
    encoder.bind(0, q);
    encoder.bind(1, pooled_k);
    encoder.bind(2, scores);
    encoder.set_bytes(3, params.as_bytes());
    let use_tensor = shape.num_heads == 4
        && shape.head_dim == 128
        && shape.tokens >= 2
        && shape.num_blocks >= 64
        && q.span.start().is_multiple_of(16)
        && pooled_k.span.start().is_multiple_of(16)
        && encoder
            .device()
            .max_threads_per_threadgroup(BLOCK_INDEXER_SCORE_TENSOR_KERNEL)
            .is_some_and(|m| m >= 128);
    if use_tensor {
        encoder.dispatch_threadgroups(
            BLOCK_INDEXER_SCORE_TENSOR_KERNEL,
            shape.num_blocks.div_ceil(64),
            shape.tokens.div_ceil(16),
            128,
        )
    } else {
        encoder.dispatch_threadgroups(
            BLOCK_INDEXER_SCORE_KERNEL,
            shape.num_blocks.div_ceil(4),
            shape.tokens,
            SIMDGROUP_WIDTH,
        )
    }
}

/// Encode zero-sync GPU top-K causal block selection (`block_indexer_topk_i32`).
///
/// Writes strictly ascending selected block indices into `block_indices`
/// (`[tokens, topk_blocks]`, `-1` padding) and exclusive causal upper bounds
/// `query_offset + t + 1` into `query_ends` (`[tokens]`). When `shape.dense_only`
/// is `true`, `scores` is not read (any valid buffer suffices).
pub fn encode_block_indexer_topk(
    encoder: &Encoder<'_>,
    shape: BlockIndexerTopkShape,
    scores: &Buffer,
    block_indices: &Buffer,
    query_ends: &Buffer,
) -> Result<(), GpuError> {
    if !shape.dense_only {
        check_min_bytes(
            scores,
            shape.tokens * shape.num_blocks * size_of::<f32>(),
            "block_indexer_topk.scores",
        )?;
    }
    check_min_bytes(
        block_indices,
        shape.tokens * shape.topk_blocks * size_of::<i32>(),
        "block_indexer_topk.block_indices",
    )?;
    check_min_bytes(
        query_ends,
        shape.tokens * size_of::<i32>(),
        "block_indexer_topk.query_ends",
    )?;
    let params = shape.to_params();
    encoder.bind(0, scores);
    encoder.bind(1, block_indices);
    encoder.bind(2, query_ends);
    encoder.set_bytes(3, params.as_bytes());
    encoder.dispatch_threadgroups(
        BLOCK_INDEXER_TOPK_KERNEL,
        shape.tokens,
        1,
        BLOCK_SPARSE_TG_THREADS,
    )
}

metal_params! {
    #[allow(dead_code)]
    struct BlockSparseGqaCombineParams {
        tokens: u32,
        num_q_heads: u32,
        head_dim: u32,
        splits: u32,
    }
}

#[allow(clippy::too_many_arguments)]
fn encode_block_sparse_gqa_combine(
    encoder: &Encoder<'_>,
    tokens: usize,
    num_q_heads: usize,
    head_dim: usize,
    splits: usize,
    partial: &Buffer,
    meta: &Buffer,
    out: &Buffer,
) -> Result<(), GpuError> {
    let params = BlockSparseGqaCombineParams {
        tokens: tokens as u32,
        num_q_heads: num_q_heads as u32,
        head_dim: head_dim as u32,
        splits: splits as u32,
    };
    encoder.bind(0, partial);
    encoder.bind(1, meta);
    encoder.bind(2, out);
    encoder.set_bytes(3, params.as_bytes());
    encoder.dispatch_threadgroups(
        BLOCK_SPARSE_GQA_SPLIT_COMBINE_KERNEL,
        num_q_heads,
        tokens,
        SIMDGROUP_WIDTH,
    )
}

/// Encode direct-KV (`Fp32` / `Bf16` / `Int8`) GQA-shared Split-KV SIMD
/// block-sparse causal attention (`block_sparse_gqa_split_{fp32,bf16,int8}` +
/// optional `block_sparse_gqa_split_combine`).
///
/// When `splits == 1`, `partial` and `meta` are not written (any valid buffers
/// suffice, e.g. `out`).
#[allow(clippy::too_many_arguments)]
pub fn encode_block_sparse_gqa_split(
    encoder: &Encoder<'_>,
    shape: BlockSparseGqaDirectShape,
    q: &Buffer,
    k_cache: &Buffer,
    v_cache: &Buffer,
    block_indices: &Buffer,
    query_ends: &Buffer,
    out: &Buffer,
    partial: &Buffer,
    meta: &Buffer,
    splits: usize,
    blocks_per_split: usize,
) -> Result<(), GpuError> {
    if splits == 0 || splits > BLOCK_SPARSE_MAX_SPLITS {
        return Err(GpuError::Encode(format!(
            "block_sparse_gqa_split requires splits in 1..={BLOCK_SPARSE_MAX_SPLITS}, got {splits}"
        )));
    }
    let q_bytes = shape.tokens * shape.num_q_heads * shape.head_dim * size_of::<f32>();
    let kv_bytes = shape.cache_len * shape.kv_row_bytes;
    let blk_bytes = shape.tokens * shape.topk_blocks * size_of::<i32>();
    let qe_bytes = shape.tokens * size_of::<i32>();
    check_min_bytes(q, q_bytes, "block_sparse_gqa_split.q")?;
    check_min_bytes(k_cache, kv_bytes, "block_sparse_gqa_split.k_cache")?;
    check_min_bytes(v_cache, kv_bytes, "block_sparse_gqa_split.v_cache")?;
    if blk_bytes > 0 {
        check_min_bytes(
            block_indices,
            blk_bytes,
            "block_sparse_gqa_split.block_indices",
        )?;
    }
    check_min_bytes(query_ends, qe_bytes, "block_sparse_gqa_split.query_ends")?;
    check_min_bytes(out, q_bytes, "block_sparse_gqa_split.out")?;
    if splits > 1 {
        let split_slots = splits * shape.tokens * shape.num_q_heads;
        check_min_bytes(
            partial,
            block_sparse_split_partial_bytes(split_slots, shape.head_dim),
            "block_sparse_gqa_split.partial",
        )?;
        check_min_bytes(
            meta,
            block_sparse_split_meta_bytes(split_slots),
            "block_sparse_gqa_split.meta",
        )?;
    }

    let kernel = match shape.kv_format {
        KvFormat::Fp32 => BLOCK_SPARSE_GQA_SPLIT_FP32_KERNEL,
        KvFormat::Bf16 => BLOCK_SPARSE_GQA_SPLIT_BF16_KERNEL,
        KvFormat::Int8 => BLOCK_SPARSE_GQA_SPLIT_INT8_KERNEL,
        KvFormat::HqK4V3 => {
            return Err(GpuError::Encode(
                "block_sparse_gqa_split does not support KvFormat::HqK4V3".into(),
            ));
        }
    };
    let gqa = shape.num_q_heads / shape.num_kv_heads;
    let q_groups = gqa.div_ceil(8);
    let tg_threads = gqa.min(8) * SIMDGROUP_WIDTH;
    let params = shape.to_params(splits, blocks_per_split);

    encoder.bind(0, q);
    encoder.bind(1, k_cache);
    encoder.bind(2, v_cache);
    encoder.bind(3, block_indices);
    encoder.bind(4, query_ends);
    encoder.bind(5, if splits == 1 { out } else { partial });
    encoder.bind(6, meta);
    encoder.set_bytes(7, params.as_bytes());
    encoder.dispatch_threadgroups(
        kernel,
        shape.num_kv_heads * q_groups,
        shape.tokens * splits,
        tg_threads,
    )?;

    if splits > 1 {
        encode_block_sparse_gqa_combine(
            encoder,
            shape.tokens,
            shape.num_q_heads,
            shape.head_dim,
            splits,
            partial,
            meta,
            out,
        )?;
    }
    Ok(())
}

/// Encode Apple10+ Metal 4 `mpp::tensor_ops::matmul2d` block-sparse causal GQA
/// (`block_sparse_gqa_tensor_hd{128,256}_{bf16,int8}`) with optional Split-KV
/// combine.
#[allow(clippy::too_many_arguments)]
pub fn encode_block_sparse_gqa_tensor(
    encoder: &Encoder<'_>,
    shape: BlockSparseGqaDirectShape,
    q: &Buffer,
    k_cache: &Buffer,
    v_cache: &Buffer,
    block_indices: &Buffer,
    query_ends: &Buffer,
    out: &Buffer,
    partial: &Buffer,
    meta: &Buffer,
    splits: usize,
    blocks_per_split: usize,
) -> Result<(), GpuError> {
    if splits == 0 || splits > BLOCK_SPARSE_MAX_SPLITS {
        return Err(GpuError::Encode(format!(
            "block_sparse_gqa_tensor requires splits in 1..={BLOCK_SPARSE_MAX_SPLITS}, got {splits}"
        )));
    }
    let (kernel, tg_threads) = match (shape.head_dim, shape.kv_format) {
        (256, KvFormat::Bf16) => (BLOCK_SPARSE_GQA_TENSOR_HD256_BF16_KERNEL, 128usize),
        (256, KvFormat::Int8) => (BLOCK_SPARSE_GQA_TENSOR_HD256_INT8_KERNEL, 128usize),
        (128, KvFormat::Bf16) => (BLOCK_SPARSE_GQA_TENSOR_HD128_BF16_KERNEL, 64usize),
        (128, KvFormat::Int8) => (BLOCK_SPARSE_GQA_TENSOR_HD128_INT8_KERNEL, 64usize),
        _ => {
            return Err(GpuError::Encode(format!(
                "block_sparse_gqa_tensor does not support head_dim={}, kv_format={:?}",
                shape.head_dim, shape.kv_format
            )));
        }
    };
    if !shape.kv_row_bytes.is_multiple_of(16) {
        return Err(GpuError::Encode(format!(
            "block_sparse_gqa_tensor requires 16-byte aligned kv_row_bytes, got {}",
            shape.kv_row_bytes
        )));
    }
    check_span_align(k_cache, 16, "block_sparse_gqa_tensor.k_cache")?;
    check_span_align(v_cache, 16, "block_sparse_gqa_tensor.v_cache")?;
    let q_bytes = shape.tokens * shape.num_q_heads * shape.head_dim * size_of::<f32>();
    let kv_bytes = shape.cache_len * shape.kv_row_bytes;
    let blk_bytes = shape.tokens * shape.topk_blocks * size_of::<i32>();
    let qe_bytes = shape.tokens * size_of::<i32>();
    check_min_bytes(q, q_bytes, "block_sparse_gqa_tensor.q")?;
    check_min_bytes(k_cache, kv_bytes, "block_sparse_gqa_tensor.k_cache")?;
    check_min_bytes(v_cache, kv_bytes, "block_sparse_gqa_tensor.v_cache")?;
    if blk_bytes > 0 {
        check_min_bytes(
            block_indices,
            blk_bytes,
            "block_sparse_gqa_tensor.block_indices",
        )?;
    }
    check_min_bytes(query_ends, qe_bytes, "block_sparse_gqa_tensor.query_ends")?;
    check_min_bytes(out, q_bytes, "block_sparse_gqa_tensor.out")?;
    if splits > 1 {
        let split_slots = splits * shape.tokens * shape.num_q_heads;
        check_min_bytes(
            partial,
            block_sparse_split_partial_bytes(split_slots, shape.head_dim),
            "block_sparse_gqa_tensor.partial",
        )?;
        check_min_bytes(
            meta,
            block_sparse_split_meta_bytes(split_slots),
            "block_sparse_gqa_tensor.meta",
        )?;
    }

    let gqa = shape.num_q_heads / shape.num_kv_heads;
    let q_groups = gqa.div_ceil(16);
    let params = shape.to_params(splits, blocks_per_split);

    encoder.bind(0, q);
    encoder.bind(1, k_cache);
    encoder.bind(2, v_cache);
    encoder.bind(3, block_indices);
    encoder.bind(4, query_ends);
    encoder.bind(5, if splits == 1 { out } else { partial });
    encoder.bind(6, meta);
    encoder.set_bytes(7, params.as_bytes());
    encoder.dispatch_threadgroups(
        kernel,
        shape.num_kv_heads * q_groups,
        shape.tokens * splits,
        tg_threads,
    )?;

    if splits > 1 {
        encode_block_sparse_gqa_combine(
            encoder,
            shape.tokens,
            shape.num_q_heads,
            shape.head_dim,
            splits,
            partial,
            meta,
            out,
        )?;
    }
    Ok(())
}

metal_params! {
    #[allow(dead_code)]
    struct BlockSparseQPackR8Params {
        tokens: u32,
        num_q_heads: u32,
        num_kv_heads: u32,
        head_dim: u32,
        q_groups: u32,
    }
}

metal_params! {
    #[allow(dead_code)]
    struct BlockSparseTileListR8Params {
        tokens: u32,
        topk_blocks: u32,
        block_size: u32,
        cache_len: u32,
        list_stride: u32,
        tree_base_plus1: u32,
    }
}

metal_params! {
    #[allow(dead_code)]
    struct BlockSparseGqaR8Params {
        tokens: u32,
        num_q_heads: u32,
        num_kv_heads: u32,
        head_dim: u32,
        block_size: u32,
        cache_len: u32,
        kv_row_bytes: u32,
        kv_scales_offset: u32,
        splits: u32,
        q_groups: u32,
        list_stride: u32,
        scale: f32,
    }
}

/// Encode Apple10+ Metal 4 8-row tile-union `mpp::tensor_ops::matmul2d`
/// block-sparse causal GQA (`block_sparse_gqa_tensor_hd256_{bf16,int8}_r8`)
/// with optional Split-KV combine.
///
/// Unions top-k selected blocks + non-empty causal trailing blocks across `8`
/// consecutive query rows, loads each unioned KV block once, runs `matmul2d`
/// across all `8` query rows x `8` GQA heads (`64` fused Q-rows), and masks
/// non-selected blocks per query row inside FP32 online softmax.
#[allow(clippy::too_many_arguments)]
pub fn encode_block_sparse_gqa_tensor_r8(
    encoder: &Encoder<'_>,
    shape: BlockSparseGqaDirectShape,
    q: &Buffer,
    k_cache: &Buffer,
    v_cache: &Buffer,
    block_indices: &Buffer,
    query_ends: &Buffer,
    out: &Buffer,
    partial: &Buffer,
    meta: &Buffer,
    splits: usize,
    _blocks_per_split: usize,
) -> Result<(), GpuError> {
    if splits == 0 || splits > BLOCK_SPARSE_MAX_SPLITS {
        return Err(GpuError::Encode(format!(
            "block_sparse_gqa_tensor_r8 requires splits in 1..={BLOCK_SPARSE_MAX_SPLITS}, got {splits}"
        )));
    }
    let kernel = match (shape.head_dim, shape.kv_format) {
        (256, KvFormat::Bf16) => BLOCK_SPARSE_GQA_TENSOR_HD256_BF16_R8_KERNEL,
        (256, KvFormat::Int8) => BLOCK_SPARSE_GQA_TENSOR_HD256_INT8_R8_KERNEL,
        _ => {
            return Err(GpuError::Encode(format!(
                "block_sparse_gqa_tensor_r8 requires head_dim=256 and Bf16/Int8 KV (got head_dim={}, kv_format={:?})",
                shape.head_dim, shape.kv_format
            )));
        }
    };
    if !encoder.supports_block_sparse_tensor() {
        return Err(GpuError::Encode(format!(
            "{kernel} requires Apple10+ Metal 4 block_sparse_tensor support"
        )));
    }
    ensure_disjoint_buffers(
        q,
        "block_sparse_gqa_tensor_r8.q",
        out,
        "block_sparse_gqa_tensor_r8.out",
    )?;
    ensure_disjoint_buffers(
        q,
        "block_sparse_gqa_tensor_r8.q",
        partial,
        "block_sparse_gqa_tensor_r8.partial",
    )?;
    ensure_disjoint_buffers(
        out,
        "block_sparse_gqa_tensor_r8.out",
        partial,
        "block_sparse_gqa_tensor_r8.partial",
    )?;
    if !shape.kv_row_bytes.is_multiple_of(16) {
        return Err(GpuError::Encode(format!(
            "block_sparse_gqa_tensor_r8 requires 16-byte aligned kv_row_bytes, got {}",
            shape.kv_row_bytes
        )));
    }
    check_span_align(q, 16, "block_sparse_gqa_tensor_r8.q")?;
    check_span_align(k_cache, 16, "block_sparse_gqa_tensor_r8.k_cache")?;
    check_span_align(v_cache, 16, "block_sparse_gqa_tensor_r8.v_cache")?;
    check_span_align(block_indices, 4, "block_sparse_gqa_tensor_r8.block_indices")?;
    check_span_align(query_ends, 4, "block_sparse_gqa_tensor_r8.query_ends")?;
    check_span_align(out, 16, "block_sparse_gqa_tensor_r8.out")?;
    check_span_align(partial, 16, "block_sparse_gqa_tensor_r8.partial")?;
    if splits > 1 {
        check_span_align(meta, 8, "block_sparse_gqa_tensor_r8.meta")?;
    }

    let (q_bf16_off, lists_off, counts_off, list_stride, total_partial_bytes) =
        block_sparse_r8_workspace_layout(shape, splits);

    let q_bytes = shape.tokens * shape.num_q_heads * shape.head_dim * size_of::<f32>();
    let kv_bytes = shape.cache_len * shape.kv_row_bytes;
    let blk_bytes = shape.tokens * shape.topk_blocks * size_of::<i32>();
    let qe_bytes = shape.tokens * size_of::<i32>();
    check_min_bytes(q, q_bytes, "block_sparse_gqa_tensor_r8.q")?;
    check_min_bytes(k_cache, kv_bytes, "block_sparse_gqa_tensor_r8.k_cache")?;
    check_min_bytes(v_cache, kv_bytes, "block_sparse_gqa_tensor_r8.v_cache")?;
    if blk_bytes > 0 {
        check_min_bytes(
            block_indices,
            blk_bytes,
            "block_sparse_gqa_tensor_r8.block_indices",
        )?;
    }
    check_min_bytes(
        query_ends,
        qe_bytes,
        "block_sparse_gqa_tensor_r8.query_ends",
    )?;
    check_min_bytes(out, q_bytes, "block_sparse_gqa_tensor_r8.out")?;
    check_min_bytes(
        partial,
        total_partial_bytes,
        "block_sparse_gqa_tensor_r8.partial",
    )?;
    if splits > 1 {
        let split_slots = splits * shape.tokens * shape.num_q_heads;
        check_min_bytes(
            meta,
            block_sparse_split_meta_bytes(split_slots),
            "block_sparse_gqa_tensor_r8.meta",
        )?;
    }

    let gqa = shape.num_q_heads / shape.num_kv_heads;
    let q_groups = gqa.div_ceil(BLOCK_SPARSE_TENSOR_R8_GQA_GROUP);
    let num_tiles = shape.tokens.div_ceil(BLOCK_SPARSE_TENSOR_R8_TILE_ROWS);
    let kv_groups = shape.num_kv_heads * q_groups;

    // 1. Pack FP32 `q` into tile-contiguous RNE BF16 `[num_tiles, kv_groups, 64, 256]`.
    let qpack_params = BlockSparseQPackR8Params {
        tokens: shape.tokens as u32,
        num_q_heads: shape.num_q_heads as u32,
        num_kv_heads: shape.num_kv_heads as u32,
        head_dim: shape.head_dim as u32,
        q_groups: q_groups as u32,
    };
    encoder.bind(0, q);
    encoder.bind_at(1, partial, q_bf16_off);
    encoder.set_bytes(2, qpack_params.as_bytes());
    encoder.dispatch_threadgroups(
        BLOCK_SPARSE_Q_BF16_R8_KERNEL,
        kv_groups,
        num_tiles,
        BLOCK_SPARSE_TENSOR_R8_TG_THREADS,
    )?;

    // 2. Union top-k block selections + partial tail blocks once per 8-row tile
    //    into `(block_id << 9) | (unmasked << 8) | row_mask` (`list_stride = 8*(topk+1)`).
    let list_params = BlockSparseTileListR8Params {
        tokens: shape.tokens as u32,
        topk_blocks: shape.topk_blocks as u32,
        block_size: shape.block_size as u32,
        cache_len: shape.cache_len as u32,
        list_stride: list_stride as u32,
        tree_base_plus1: 0,
    };
    encoder.bind(0, block_indices);
    encoder.bind(1, query_ends);
    encoder.bind_at(2, partial, lists_off);
    encoder.bind_at(3, partial, counts_off);
    encoder.set_bytes(4, list_params.as_bytes());
    encoder.dispatch_threadgroups(
        BLOCK_SPARSE_TILE_LIST_R8_KERNEL,
        num_tiles,
        1,
        BLOCK_SPARSE_TENSOR_R8_TG_THREADS,
    )?;

    // 3. Execute `execution_simdgroups<8>` `64 x 32 x 256` sparse GQA (`28.31 KiB`
    //    disjoint `kv_tile` / `scores` / `smem_p`, `4` barriers per `32` keys, `0`
    //    register `Q`) with `group.x = split * kv_groups + kvg` co-scheduling
    //    sibling KV heads on SLC.
    let dst_buf = if splits == 1 { out } else { partial };
    let r8_params = BlockSparseGqaR8Params {
        tokens: shape.tokens as u32,
        num_q_heads: shape.num_q_heads as u32,
        num_kv_heads: shape.num_kv_heads as u32,
        head_dim: shape.head_dim as u32,
        block_size: shape.block_size as u32,
        cache_len: shape.cache_len as u32,
        kv_row_bytes: shape.kv_row_bytes as u32,
        kv_scales_offset: shape.kv_scales_offset as u32,
        splits: splits as u32,
        q_groups: q_groups as u32,
        list_stride: list_stride as u32,
        scale: shape.scale,
    };

    encoder.bind_at(0, partial, q_bf16_off);
    encoder.bind(1, k_cache);
    encoder.bind(2, v_cache);
    encoder.bind_at(3, partial, lists_off);
    encoder.bind_at(4, partial, counts_off);
    encoder.bind(5, query_ends);
    encoder.bind(6, dst_buf);
    encoder.bind(7, meta);
    encoder.set_bytes(8, r8_params.as_bytes());
    encoder.dispatch_threadgroups(
        kernel,
        splits * kv_groups,
        num_tiles,
        BLOCK_SPARSE_TENSOR_R8_TG_THREADS,
    )?;

    if splits > 1 {
        encode_block_sparse_gqa_combine(
            encoder,
            shape.tokens,
            shape.num_q_heads,
            shape.head_dim,
            splits,
            partial,
            meta,
            out,
        )?;
    }
    Ok(())
}

/// Dispatch direct-KV (`Fp32` / `Bf16` / `Int8`) block-sparse causal GQA using
/// Apple10 Metal 4 TensorOps (`BF16`/`Int8`, `HD ∈ {128, 256}`, `gqa >= 4`)
/// across both decode (Split-KV) and prefill (`rows >= 8` 8-row tile-union on
/// `HD = 256`) when available, and zero-barrier GQA-shared Split-KV SIMD for
/// `Fp32`, narrow GQA, other head dimensions, and non-TensorOps families.
#[allow(clippy::too_many_arguments)]
pub fn encode_block_sparse_gqa_direct(
    encoder: &Encoder<'_>,
    shape: BlockSparseGqaDirectShape,
    q: &Buffer,
    k_cache: &Buffer,
    v_cache: &Buffer,
    block_indices: &Buffer,
    query_ends: &Buffer,
    out: &Buffer,
    partial: &Buffer,
    meta: &Buffer,
    max_split_slots: usize,
) -> Result<(), GpuError> {
    let gqa = shape.num_q_heads / shape.num_kv_heads;
    let tensor_supported = matches!(
        (shape.head_dim, shape.kv_format),
        (256 | 128, KvFormat::Bf16 | KvFormat::Int8)
    );
    // On Apple10, zero-barrier GQA-shared SIMD Split-KV beats TensorOps for tiny-batch
    // BF16 decode (`tokens <= 4`, `gqa <= 8`: 0.51 vs 0.58 ms on 16K 10L) while TensorOps
    // wins for all Int8 workloads (dequantized once per 16-key tile instead of per Q-head)
    // and for BF16 `tokens > 4 || gqa > 8` (`1.8x` faster at `tokens = 512`).
    let prefer_simd_bf16_decode =
        shape.kv_format == KvFormat::Bf16 && shape.tokens <= 4 && gqa <= 8;
    let use_tensor = gqa >= 4
        && tensor_supported
        && !prefer_simd_bf16_decode
        && shape.kv_row_bytes.is_multiple_of(16)
        && k_cache.span.start().is_multiple_of(16)
        && v_cache.span.start().is_multiple_of(16)
        && encoder.supports_block_sparse_tensor();

    let qh_slots = shape.tokens * shape.num_q_heads;
    let max_splits = max_split_slots.checked_div(qh_slots).unwrap_or(1).max(1);

    if use_tensor {
        let dst_disjoint = ensure_disjoint_buffers(q, "q", out, "out").is_ok();
        let partial_disjoint = ensure_disjoint_buffers(q, "q", partial, "partial").is_ok();
        let out_partial_disjoint = ensure_disjoint_buffers(out, "out", partial, "partial").is_ok();
        let r8_aligned = dst_disjoint
            && partial_disjoint
            && out_partial_disjoint
            && q.span.start().is_multiple_of(16)
            && k_cache.span.start().is_multiple_of(16)
            && v_cache.span.start().is_multiple_of(16)
            && block_indices.span.start().is_multiple_of(4)
            && query_ends.span.start().is_multiple_of(4)
            && out.span.start().is_multiple_of(16)
            && partial.span.start().is_multiple_of(16)
            && meta.span.start().is_multiple_of(8);
        let r8_ws_only = if shape.head_dim == 256 {
            block_sparse_r8_partial_bytes(shape, 1)
        } else {
            usize::MAX
        };
        if shape.head_dim == 256
            && shape.tokens >= BLOCK_SPARSE_TENSOR_R8_TILE_ROWS
            && r8_aligned
            && partial.len() >= r8_ws_only
        {
            let per_split_bytes = block_sparse_split_partial_bytes(qh_slots, shape.head_dim)
                .next_multiple_of(16)
                .max(1);
            let max_splits_by_partial = if partial.len() > r8_ws_only {
                ((partial.len() - r8_ws_only) / per_split_bytes).max(1)
            } else {
                1
            };
            let eff_max_splits = max_splits.min(max_splits_by_partial).max(1);
            let (mut splits, steps_per_split) = plan_block_sparse_splits_r8(shape, eff_max_splits);
            if splits > 1 && block_sparse_r8_partial_bytes(shape, splits) > partial.len() {
                splits = 1;
            }
            encode_block_sparse_gqa_tensor_r8(
                encoder,
                shape,
                q,
                k_cache,
                v_cache,
                block_indices,
                query_ends,
                out,
                partial,
                meta,
                splits,
                steps_per_split,
            )
        } else {
            // SLOW PATH (rows < BLOCK_SPARSE_TENSOR_R8_TILE_ROWS, HD != 256, unaligned view,
            // or caller partial scratch smaller than tile-Q/list workspace):
            // M_tok = 1 single-query dispatch cannot amortize KV block loads across an 8-row tile.
            let (splits, blocks_per_split) = plan_block_sparse_splits(shape, 16, max_splits);
            encode_block_sparse_gqa_tensor(
                encoder,
                shape,
                q,
                k_cache,
                v_cache,
                block_indices,
                query_ends,
                out,
                partial,
                meta,
                splits,
                blocks_per_split,
            )
        }
    } else {
        // SLOW PATH (non-TensorOps device, Fp32 KV, tiny BF16 decode, or narrow GQA < 4):
        // GQA-shared Split-KV SIMD loop without matrix-unit acceleration.
        let (splits, blocks_per_split) = plan_block_sparse_splits(shape, 8, max_splits);
        encode_block_sparse_gqa_split(
            encoder,
            shape,
            q,
            k_cache,
            v_cache,
            block_indices,
            query_ends,
            out,
            partial,
            meta,
            splits,
            blocks_per_split,
        )
    }
}

metal_params! {
    #[allow(dead_code)]
    struct BlockSparseGqaTreeParams {
        tokens: u32,
        num_q_heads: u32,
        num_kv_heads: u32,
        head_dim: u32,
        topk_blocks: u32,
        block_size: u32,
        cache_len: u32,
        kv_row_bytes: u32,
        kv_scales_offset: u32,
        splits: u32,
        blocks_per_split: u32,
        scale: f32,
        tree_base: u32,
        anc_masks: [u32; 16],
    }
}

/// Dispatch tree-masked direct-KV (`Fp32` / `Bf16` / `Int8`) block-sparse GQA
/// (`tokens <= 16`) for speculative tree verification.
///
/// Tokens strictly before `tree_base` are unconditionally visible (via selected
/// complete blocks and the `< tree_base` prefix of the tail), while tokens at
/// `kp = tree_base + rel` (`rel < 16`) are visible to query node `t` iff
/// `(anc_masks[t] >> rel) & 1 != 0`.
#[allow(clippy::too_many_arguments)]
pub fn encode_block_sparse_gqa_tree_direct(
    encoder: &Encoder<'_>,
    shape: BlockSparseGqaDirectShape,
    tree_base: usize,
    anc_masks: &[u32],
    q: &Buffer,
    k_cache: &Buffer,
    v_cache: &Buffer,
    block_indices: &Buffer,
    query_ends: &Buffer,
    out: &Buffer,
    partial: &Buffer,
    meta: &Buffer,
    max_split_slots: usize,
) -> Result<(), GpuError> {
    if shape.tokens == 0 || shape.tokens > 16 || anc_masks.len() < shape.tokens {
        return Err(GpuError::Encode(format!(
            "block_sparse_gqa_tree requires 1..=16 tokens and matching anc_masks (tokens={}, masks={})",
            shape.tokens,
            anc_masks.len()
        )));
    }
    let q_bytes = shape.tokens * shape.num_q_heads * shape.head_dim * size_of::<f32>();
    let kv_bytes = shape.cache_len * shape.kv_row_bytes;
    let bi_bytes = shape.tokens * shape.topk_blocks * size_of::<i32>();
    let qe_bytes = shape.tokens * size_of::<i32>();
    check_min_bytes(q, q_bytes, "block_sparse_gqa_tree.q")?;
    check_min_bytes(k_cache, kv_bytes, "block_sparse_gqa_tree.k_cache")?;
    check_min_bytes(v_cache, kv_bytes, "block_sparse_gqa_tree.v_cache")?;
    check_min_bytes(
        block_indices,
        bi_bytes,
        "block_sparse_gqa_tree.block_indices",
    )?;
    check_min_bytes(query_ends, qe_bytes, "block_sparse_gqa_tree.query_ends")?;
    check_min_bytes(out, q_bytes, "block_sparse_gqa_tree.out")?;

    let gqa = shape.num_q_heads / shape.num_kv_heads;
    let tensor_kernel = match (shape.head_dim, shape.kv_format) {
        (256, KvFormat::Bf16) => Some(BLOCK_SPARSE_GQA_TREE_TENSOR_HD256_BF16_KERNEL),
        (256, KvFormat::Int8) => Some(BLOCK_SPARSE_GQA_TREE_TENSOR_HD256_INT8_KERNEL),
        (128, KvFormat::Bf16) => Some(BLOCK_SPARSE_GQA_TREE_TENSOR_HD128_BF16_KERNEL),
        (128, KvFormat::Int8) => Some(BLOCK_SPARSE_GQA_TREE_TENSOR_HD128_INT8_KERNEL),
        _ => None,
    };
    let use_tensor = gqa >= 4
        && tensor_kernel.is_some_and(|k| {
            encoder
                .device()
                .max_threads_per_threadgroup(k)
                .is_some_and(|m| m >= 128)
        })
        && encoder.supports_block_sparse_tensor();

    let qh_slots = shape.tokens * shape.num_q_heads;
    let max_splits = max_split_slots.checked_div(qh_slots).unwrap_or(1).max(1);
    let (splits, blocks_per_split) =
        plan_block_sparse_splits(shape, if use_tensor { 16 } else { 8 }, max_splits);

    if splits > 1 {
        let slots = splits * qh_slots;
        check_min_bytes(
            partial,
            block_sparse_split_partial_bytes(slots, shape.head_dim),
            "block_sparse_gqa_tree.partial",
        )?;
        check_min_bytes(
            meta,
            block_sparse_split_meta_bytes(slots),
            "block_sparse_gqa_tree.meta",
        )?;
    }

    let mut masks = [0u32; 16];
    for (dst, &m) in masks.iter_mut().zip(anc_masks.iter()) {
        *dst = m;
    }
    let params = BlockSparseGqaTreeParams {
        tokens: shape.tokens as u32,
        num_q_heads: shape.num_q_heads as u32,
        num_kv_heads: shape.num_kv_heads as u32,
        head_dim: shape.head_dim as u32,
        topk_blocks: shape.topk_blocks as u32,
        block_size: shape.block_size as u32,
        cache_len: shape.cache_len as u32,
        kv_row_bytes: shape.kv_row_bytes as u32,
        kv_scales_offset: shape.kv_scales_offset as u32,
        splits: splits as u32,
        blocks_per_split: blocks_per_split as u32,
        scale: shape.scale,
        tree_base: tree_base as u32,
        anc_masks: masks,
    };

    let dst_buf = if splits == 1 { out } else { partial };
    encoder.bind(0, q);
    encoder.bind(1, k_cache);
    encoder.bind(2, v_cache);
    encoder.bind(3, block_indices);
    encoder.bind(4, query_ends);
    encoder.bind(5, dst_buf);
    encoder.bind(6, meta);
    encoder.set_bytes(7, params.as_bytes());

    if use_tensor {
        let kernel = tensor_kernel.expect("checked Some above");
        let q_groups = gqa.div_ceil(16);
        let threads = (shape.head_dim / 64) * SIMDGROUP_WIDTH;
        encoder.dispatch_threadgroups(
            kernel,
            shape.num_kv_heads * q_groups,
            shape.tokens * splits,
            threads,
        )?;
    } else {
        let kernel = match shape.kv_format {
            KvFormat::Fp32 => BLOCK_SPARSE_GQA_TREE_SPLIT_FP32_KERNEL,
            KvFormat::Bf16 => BLOCK_SPARSE_GQA_TREE_SPLIT_BF16_KERNEL,
            KvFormat::Int8 => BLOCK_SPARSE_GQA_TREE_SPLIT_INT8_KERNEL,
            KvFormat::HqK4V3 => {
                return Err(GpuError::Encode(
                    "block_sparse_gqa_tree_split does not support KvFormat::HqK4V3".into(),
                ));
            }
        };
        let q_groups = gqa.div_ceil(8);
        encoder.dispatch_threadgroups(
            kernel,
            shape.num_kv_heads * q_groups,
            shape.tokens * splits,
            256,
        )?;
    }

    if splits > 1 {
        encode_block_sparse_gqa_combine(
            encoder,
            shape.tokens,
            shape.num_q_heads,
            shape.head_dim,
            splits,
            partial,
            meta,
            out,
        )?;
    }
    Ok(())
}

metal_params! {
    #[allow(dead_code)]
    struct QsaCompactTreeKvParams {
        old_len: u32,
        accepted_count: u32,
        kv_row_words: u32,
        idx_row_words: u32,
        path: [u32; 16],
    }
}

/// In-place compaction of a speculative tree's accepted QSA KV + `indexer_raw_keys`
/// rows (`old_len + path[i] -> old_len + i`, `i = 0..path.len()`) for strictly
/// increasing `path` (`<= 16` nodes).
#[allow(clippy::too_many_arguments)]
pub fn encode_qsa_compact_tree_kv(
    encoder: &Encoder<'_>,
    old_len: usize,
    path: &[usize],
    kv_row_bytes: usize,
    idx_row_bytes: usize,
    k_cache: &Buffer,
    v_cache: &Buffer,
    idx_raw_keys: &Buffer,
) -> Result<(), GpuError> {
    if path.is_empty() {
        return Ok(());
    }
    if path.len() > 16 || !kv_row_bytes.is_multiple_of(4) || !idx_row_bytes.is_multiple_of(4) {
        return Err(GpuError::Encode(format!(
            "qsa_compact_tree_kv invalid args (len={}, kv_row_bytes={kv_row_bytes}, idx_row_bytes={idx_row_bytes})",
            path.len()
        )));
    }
    let mut prev: Option<usize> = None;
    let mut max_node = 0usize;
    let mut needs_move = false;
    for (i, &node) in path.iter().enumerate() {
        if let Some(p) = prev {
            if node <= p {
                return Err(GpuError::Encode(
                    "qsa_compact_tree_kv requires strictly increasing path indices".to_owned(),
                ));
            }
        }
        prev = Some(node);
        max_node = max_node.max(node);
        if node != i {
            needs_move = true;
        }
    }
    if !needs_move {
        return Ok(());
    }
    let end_pos = old_len + max_node + 1;
    check_min_bytes(
        k_cache,
        end_pos * kv_row_bytes,
        "qsa_compact_tree_kv.k_cache",
    )?;
    check_min_bytes(
        v_cache,
        end_pos * kv_row_bytes,
        "qsa_compact_tree_kv.v_cache",
    )?;
    check_min_bytes(
        idx_raw_keys,
        end_pos * idx_row_bytes,
        "qsa_compact_tree_kv.idx_raw_keys",
    )?;

    let kv_row_words = kv_row_bytes / 4;
    let idx_row_words = idx_row_bytes / 4;
    let mut path_u32 = [0u32; 16];
    for (dst, &node) in path_u32.iter_mut().zip(path.iter()) {
        *dst = node as u32;
    }
    let params = QsaCompactTreeKvParams {
        old_len: old_len as u32,
        accepted_count: path.len() as u32,
        kv_row_words: kv_row_words as u32,
        idx_row_words: idx_row_words as u32,
        path: path_u32,
    };
    encoder.bind(0, k_cache);
    encoder.bind(1, v_cache);
    encoder.bind(2, idx_raw_keys);
    encoder.set_bytes(3, params.as_bytes());
    encoder.dispatch_1d(QSA_COMPACT_TREE_KV_KERNEL, kv_row_words.max(idx_row_words))
}

/// Encode block-sparse causal GQA attention over selected block indices plus
/// the incomplete trailing block.
#[allow(clippy::too_many_arguments)]
pub fn encode_block_sparse_gqa(
    encoder: &Encoder<'_>,
    shape: BlockSparseGqaShape,
    q: &Buffer,
    k_cache: &Buffer,
    v_cache: &Buffer,
    block_indices: &Buffer,
    query_ends: &Buffer,
    out: &Buffer,
) -> Result<(), GpuError> {
    let q_bytes = shape.tokens * shape.num_q_heads * shape.head_dim * size_of::<f32>();
    let kv_bytes = shape.cache_len * shape.num_kv_heads * shape.head_dim * size_of::<f32>();
    let blk_bytes = shape.tokens * shape.topk_blocks * size_of::<i32>();
    let qe_bytes = shape.tokens * size_of::<i32>();
    check_min_bytes(q, q_bytes, "block_sparse_gqa.q")?;
    check_min_bytes(k_cache, kv_bytes, "block_sparse_gqa.k_cache")?;
    check_min_bytes(v_cache, kv_bytes, "block_sparse_gqa.v_cache")?;
    if blk_bytes > 0 {
        check_min_bytes(block_indices, blk_bytes, "block_sparse_gqa.block_indices")?;
    }
    check_min_bytes(query_ends, qe_bytes, "block_sparse_gqa.query_ends")?;
    check_min_bytes(out, q_bytes, "block_sparse_gqa.out")?;

    let params = shape.to_params();
    encoder.bind(0, q);
    encoder.bind(1, k_cache);
    encoder.bind(2, v_cache);
    encoder.bind(3, block_indices);
    encoder.bind(4, query_ends);
    encoder.bind(5, out);
    encoder.set_bytes(6, params.as_bytes());
    encoder.dispatch_threadgroups(
        BLOCK_SPARSE_GQA_KERNEL,
        shape.num_q_heads,
        shape.tokens,
        BLOCK_SPARSE_TG_THREADS,
    )
}

metal_params! {
    #[allow(dead_code)]
    struct HcSplitSiluInjectParams {
        tokens: u32,
        lowrank: u32,
        num_streams: u32,
        src_stride: u32,
        inv_scale: f32,
    }
}

/// Shape descriptor for [`encode_hc_split_silu_inject_gate`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HcSplitSiluInjectShape {
    pub tokens: usize,
    pub lowrank: usize,
    pub num_streams: usize,
    pub src_stride: usize,
    pub inv_scale: f32,
}

impl HcSplitSiluInjectShape {
    pub fn new(
        tokens: usize,
        lowrank: usize,
        num_streams: usize,
        src_stride: usize,
        inv_scale: f32,
    ) -> Result<Self, GpuError> {
        if tokens == 0
            || lowrank == 0
            || num_streams == 0
            || src_stride < lowrank.saturating_add(num_streams)
            || !inv_scale.is_finite()
        {
            return Err(GpuError::Encode(
                "HcSplitSiluInjectShape has invalid dimensions or non-finite inv_scale".to_owned(),
            ));
        }
        Ok(Self {
            tokens,
            lowrank,
            num_streams,
            src_stride,
            inv_scale,
        })
    }

    fn to_params(self) -> HcSplitSiluInjectParams {
        HcSplitSiluInjectParams {
            tokens: self.tokens as u32,
            lowrank: self.lowrank as u32,
            num_streams: self.num_streams as u32,
            src_stride: self.src_stride as u32,
            inv_scale: self.inv_scale,
        }
    }
}

/// Encode fused folded `[tokens, lowrank + num_streams]` SiLU down-scale + `2 * sigmoid`
/// injection gates in a single pass.
pub fn encode_hc_split_silu_inject_gate(
    encoder: &Encoder<'_>,
    shape: HcSplitSiluInjectShape,
    src: &Buffer,
    down_out: &Buffer,
    inject_out: &Buffer,
) -> Result<(), GpuError> {
    let row_out = shape.lowrank + shape.num_streams;
    let src_bytes = ((shape.tokens - 1) * shape.src_stride + row_out) * size_of::<f32>();
    let down_bytes = shape.tokens * shape.lowrank * size_of::<f32>();
    let inject_bytes = shape.tokens * shape.num_streams * size_of::<f32>();
    check_min_bytes(src, src_bytes, "hc_split_silu_inject_gate.src")?;
    check_min_bytes(down_out, down_bytes, "hc_split_silu_inject_gate.down_out")?;
    check_min_bytes(
        inject_out,
        inject_bytes,
        "hc_split_silu_inject_gate.inject_out",
    )?;
    let params = shape.to_params();
    encoder.bind(0, src);
    encoder.bind(1, down_out);
    encoder.bind(2, inject_out);
    encoder.set_bytes(3, params.as_bytes());
    encoder.dispatch_1d(HC_SPLIT_SILU_INJECT_GATE_KERNEL, shape.tokens * row_out)
}

metal_params! {
    #[allow(dead_code)]
    struct HcInjectRmsNormParams {
        tokens: u32,
        num_streams: u32,
        hidden_size: u32,
        eps: f32,
        branch_bf16_rows: u32,
    }
}

/// Shape descriptor for [`encode_hc_inject_scale_add_rmsnorm`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HcInjectRmsNormShape {
    pub tokens: usize,
    pub num_streams: usize,
    pub hidden_size: usize,
    pub eps: f32,
}

impl HcInjectRmsNormShape {
    pub fn new(
        tokens: usize,
        num_streams: usize,
        hidden_size: usize,
        eps: f32,
    ) -> Result<Self, GpuError> {
        if tokens == 0 || num_streams == 0 || hidden_size == 0 || !eps.is_finite() || eps <= 0.0 {
            return Err(GpuError::Encode(
                "HcInjectRmsNormShape requires non-zero dims and positive finite eps".to_owned(),
            ));
        }
        Ok(Self {
            tokens,
            num_streams,
            hidden_size,
            eps,
        })
    }

    fn to_params_with_bf16_rows(self, branch_bf16_rows: usize) -> HcInjectRmsNormParams {
        HcInjectRmsNormParams {
            tokens: self.tokens as u32,
            num_streams: self.num_streams as u32,
            hidden_size: self.hidden_size as u32,
            eps: self.eps,
            branch_bf16_rows: branch_bf16_rows as u32,
        }
    }
}

/// Encode fused `hc_inject_scale_add` + next sublayer `grouped_rmsnorm` in one pass.
/// `hyper_out` may alias `hyper_in`.
#[allow(clippy::too_many_arguments)]
pub fn encode_hc_inject_scale_add_rmsnorm(
    encoder: &Encoder<'_>,
    shape: HcInjectRmsNormShape,
    hyper_in: &Buffer,
    branch: &Buffer,
    inject_w: &Buffer,
    norm_weight: &Buffer,
    hyper_out: &Buffer,
    norm_out: &Buffer,
) -> Result<(), GpuError> {
    encode_hc_inject_scale_add_rmsnorm_bf16_rows(
        encoder,
        shape,
        0,
        hyper_in,
        branch,
        inject_w,
        norm_weight,
        hyper_out,
        norm_out,
    )
}

/// Like [`encode_hc_inject_scale_add_rmsnorm`], optionally reducing `branch_bf16_rows`
/// (`> 0`, `shape.tokens == 1`) pre-weighted BF16 rows from `branch` directly in registers.
#[allow(clippy::too_many_arguments)]
pub fn encode_hc_inject_scale_add_rmsnorm_bf16_rows(
    encoder: &Encoder<'_>,
    shape: HcInjectRmsNormShape,
    branch_bf16_rows: usize,
    hyper_in: &Buffer,
    branch: &Buffer,
    inject_w: &Buffer,
    norm_weight: &Buffer,
    hyper_out: &Buffer,
    norm_out: &Buffer,
) -> Result<(), GpuError> {
    if branch_bf16_rows > 0 && shape.tokens != 1 {
        return Err(GpuError::Encode(
            "hc_inject_rmsnorm branch_bf16_rows > 0 requires tokens == 1".to_owned(),
        ));
    }
    let stream_bytes = shape.tokens * shape.num_streams * shape.hidden_size * size_of::<f32>();
    let branch_bytes = if branch_bf16_rows > 0 {
        branch_bf16_rows * shape.hidden_size * size_of::<u16>()
    } else {
        shape.tokens * shape.hidden_size * size_of::<f32>()
    };
    let w_bytes = shape.tokens * shape.num_streams * size_of::<f32>();
    let nw_bytes = shape.num_streams * shape.hidden_size * size_of::<f32>();
    check_min_bytes(hyper_in, stream_bytes, "hc_inject_rmsnorm.hyper_in")?;
    check_min_bytes(branch, branch_bytes, "hc_inject_rmsnorm.branch")?;
    check_min_bytes(inject_w, w_bytes, "hc_inject_rmsnorm.inject_w")?;
    check_min_bytes(norm_weight, nw_bytes, "hc_inject_rmsnorm.norm_weight")?;
    check_min_bytes(hyper_out, stream_bytes, "hc_inject_rmsnorm.hyper_out")?;
    check_min_bytes(norm_out, stream_bytes, "hc_inject_rmsnorm.norm_out")?;

    let branch_aligned = if branch_bf16_rows > 0 {
        branch.span.start().is_multiple_of(8)
    } else {
        branch.span.start().is_multiple_of(16)
    };
    let vec4_ok = shape.hidden_size.is_multiple_of(4)
        && shape.hidden_size <= 4096
        && hyper_in.span.start().is_multiple_of(16)
        && branch_aligned
        && norm_weight.span.start().is_multiple_of(16)
        && hyper_out.span.start().is_multiple_of(16)
        && norm_out.span.start().is_multiple_of(16);
    let threads = if vec4_ok {
        256
    } else {
        reduction_threads(shape.hidden_size).min(128)
    };
    let params = shape.to_params_with_bf16_rows(branch_bf16_rows);
    encoder.bind(0, hyper_in);
    encoder.bind(1, branch);
    encoder.bind(2, inject_w);
    encoder.bind(3, norm_weight);
    encoder.bind(4, hyper_out);
    encoder.bind(5, norm_out);
    encoder.set_bytes(6, params.as_bytes());
    encoder.dispatch_threadgroups(
        HC_INJECT_SCALE_ADD_RMSNORM_KERNEL,
        shape.tokens * shape.num_streams,
        1,
        threads,
    )
}

metal_params! {
    #[allow(dead_code)]
    struct HcUpGatedMixQ4Params {
        num_streams: u32,
        hidden_size: u32,
        lowrank: u32,
        inv_num_streams: f32,
    }
}

/// Shape descriptor for [`encode_hc_up_gated_mix_q4_g64_r1`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HcUpGatedMixQ4Shape {
    pub num_streams: usize,
    pub hidden_size: usize,
    pub lowrank: usize,
}

impl HcUpGatedMixQ4Shape {
    pub fn new(num_streams: usize, hidden_size: usize, lowrank: usize) -> Result<Self, GpuError> {
        if num_streams == 0
            || num_streams > 8
            || hidden_size == 0
            || lowrank == 0
            || !lowrank.is_multiple_of(64)
        {
            return Err(GpuError::Encode(
                "HcUpGatedMixQ4Shape requires num_streams in 1..=8, hidden_size > 0, and 64-aligned lowrank".to_owned(),
            ));
        }
        Ok(Self {
            num_streams,
            hidden_size,
            lowrank,
        })
    }

    fn to_params(self) -> HcUpGatedMixQ4Params {
        HcUpGatedMixQ4Params {
            num_streams: self.num_streams as u32,
            hidden_size: self.hidden_size as u32,
            lowrank: self.lowrank as u32,
            inv_num_streams: 1.0f32 / self.num_streams as f32,
        }
    }
}

/// Encode single-token (`M = 1`) fused Q4G64 `input_mix_up` + `hc_gated_mix`.
#[allow(clippy::too_many_arguments)]
pub fn encode_hc_up_gated_mix_q4_g64_r1(
    encoder: &Encoder<'_>,
    shape: HcUpGatedMixQ4Shape,
    down_act: &Buffer,
    normed: &Buffer,
    packed: &Buffer,
    scales: &Buffer,
    biases: &Buffer,
    out: &Buffer,
) -> Result<(), GpuError> {
    if !down_act.span.start().is_multiple_of(16) {
        return Err(GpuError::Encode(
            "hc_up_gated_mix_q4_g64_r1 requires 16-byte aligned down_act".to_owned(),
        ));
    }
    let out_rows = shape.num_streams * shape.hidden_size;
    check_min_bytes(
        down_act,
        shape.lowrank * size_of::<f32>(),
        "hc_up_gated_mix.down_act",
    )?;
    check_min_bytes(
        normed,
        out_rows * size_of::<f32>(),
        "hc_up_gated_mix.normed",
    )?;
    check_min_bytes(
        packed,
        out_rows * (shape.lowrank / 8) * size_of::<u32>(),
        "hc_up_gated_mix.packed",
    )?;
    check_min_bytes(
        scales,
        out_rows * (shape.lowrank / 64) * size_of::<u16>(),
        "hc_up_gated_mix.scales",
    )?;
    check_min_bytes(
        biases,
        out_rows * (shape.lowrank / 64) * size_of::<u16>(),
        "hc_up_gated_mix.biases",
    )?;
    check_min_bytes(
        out,
        shape.hidden_size * size_of::<f32>(),
        "hc_up_gated_mix.out",
    )?;

    let params = shape.to_params();
    encoder.bind(0, down_act);
    encoder.bind(1, normed);
    encoder.bind(2, packed);
    encoder.bind(3, scales);
    encoder.bind(4, biases);
    encoder.bind(5, out);
    encoder.set_bytes(6, params.as_bytes());
    encoder.dispatch_threadgroups(
        HC_UP_GATED_MIX_Q4_G64_R1_KERNEL,
        shape.hidden_size.div_ceil(4),
        1,
        128,
    )
}

/// Shape descriptor for [`encode_hc_up_gated_mix_q8_g64_r1`].
pub type HcUpGatedMixQ8Shape = HcUpGatedMixQ4Shape;

/// Encode single-token (`M = 1`) fused Q8G64 `input_mix_up` + `hc_gated_mix`.
#[allow(clippy::too_many_arguments)]
pub fn encode_hc_up_gated_mix_q8_g64_r1(
    encoder: &Encoder<'_>,
    shape: HcUpGatedMixQ8Shape,
    down_act: &Buffer,
    normed: &Buffer,
    packed: &Buffer,
    scales: &Buffer,
    biases: &Buffer,
    out: &Buffer,
) -> Result<(), GpuError> {
    if !down_act.span.start().is_multiple_of(16)
        || !(down_act.gpu_address() as usize).is_multiple_of(16)
    {
        return Err(GpuError::Encode(
            "hc_up_gated_mix_q8_g64_r1 requires 16-byte aligned down_act".to_owned(),
        ));
    }
    if !packed.span.start().is_multiple_of(8) || !(packed.gpu_address() as usize).is_multiple_of(8)
    {
        return Err(GpuError::Encode(
            "hc_up_gated_mix_q8_g64_r1 requires 8-byte aligned packed weights".to_owned(),
        ));
    }
    let out_rows = shape.num_streams * shape.hidden_size;
    check_min_bytes(
        down_act,
        shape.lowrank * size_of::<f32>(),
        "hc_up_gated_mix_q8.down_act",
    )?;
    check_min_bytes(
        normed,
        out_rows * size_of::<f32>(),
        "hc_up_gated_mix_q8.normed",
    )?;
    check_min_bytes(
        packed,
        out_rows * (shape.lowrank / 4) * size_of::<u32>(),
        "hc_up_gated_mix_q8.packed",
    )?;
    check_min_bytes(
        scales,
        out_rows * (shape.lowrank / 64) * size_of::<u16>(),
        "hc_up_gated_mix_q8.scales",
    )?;
    check_min_bytes(
        biases,
        out_rows * (shape.lowrank / 64) * size_of::<u16>(),
        "hc_up_gated_mix_q8.biases",
    )?;
    check_min_bytes(
        out,
        shape.hidden_size * size_of::<f32>(),
        "hc_up_gated_mix_q8.out",
    )?;

    let params = shape.to_params();
    encoder.bind(0, down_act);
    encoder.bind(1, normed);
    encoder.bind(2, packed);
    encoder.bind(3, scales);
    encoder.bind(4, biases);
    encoder.bind(5, out);
    encoder.set_bytes(6, params.as_bytes());
    encoder.dispatch_threadgroups(
        HC_UP_GATED_MIX_Q8_G64_R1_KERNEL,
        shape.hidden_size.div_ceil(4),
        1,
        128,
    )
}

metal_params! {
    #[allow(dead_code)]
    struct GdnDecodePrepParams {
        conv_dim: u32,
        num_v_heads: u32,
        num_k_heads: u32,
        k_head_dim: u32,
        inv_scale: f32,
        eps: f32,
    }
}

/// Shape descriptor for [`encode_gdn_decode_prep_f32`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GdnDecodePrepShape {
    pub conv_dim: usize,
    pub num_v_heads: usize,
    pub num_k_heads: usize,
    pub k_head_dim: usize,
    pub eps: f32,
}

impl GdnDecodePrepShape {
    pub fn new(
        conv_dim: usize,
        num_v_heads: usize,
        num_k_heads: usize,
        k_head_dim: usize,
        eps: f32,
    ) -> Result<Self, GpuError> {
        if conv_dim == 0
            || !conv_dim.is_multiple_of(4)
            || num_v_heads == 0
            || num_k_heads == 0
            || k_head_dim != 128
            || 2 * num_k_heads * k_head_dim > conv_dim
            || !eps.is_finite()
            || eps <= 0.0
        {
            return Err(GpuError::Encode(
                "GdnDecodePrepShape requires 4-aligned conv_dim, k_head_dim=128, and valid head counts".to_owned(),
            ));
        }
        Ok(Self {
            conv_dim,
            num_v_heads,
            num_k_heads,
            k_head_dim,
            eps,
        })
    }

    fn to_params(self) -> GdnDecodePrepParams {
        let inv_scale = 1.0f32 / (self.k_head_dim as f32).sqrt();
        GdnDecodePrepParams {
            conv_dim: self.conv_dim as u32,
            num_v_heads: self.num_v_heads as u32,
            num_k_heads: self.num_k_heads as u32,
            k_head_dim: self.k_head_dim as u32,
            inv_scale,
            eps: self.eps,
        }
    }
}

/// Encode single-token (`M = 1`) exact FP32 GDN prep (`conv1d_silu + normalize_qk + gdn_gates`).
#[allow(clippy::too_many_arguments)]
pub fn encode_gdn_decode_prep_f32(
    encoder: &Encoder<'_>,
    shape: GdnDecodePrepShape,
    qkv: &Buffer,
    a: &Buffer,
    b: &Buffer,
    conv_weight: &Buffer,
    a_log: &Buffer,
    dt_bias: &Buffer,
    conv_out: &Buffer,
    conv_state: &Buffer,
    g_out: &Buffer,
    beta_out: &Buffer,
) -> Result<(), GpuError> {
    if !qkv.span.start().is_multiple_of(16)
        || !conv_out.span.start().is_multiple_of(16)
        || !conv_state.span.start().is_multiple_of(16)
    {
        return Err(GpuError::Encode(
            "gdn_decode_prep_f32 requires 16-byte aligned qkv, conv_out, and conv_state".to_owned(),
        ));
    }
    check_min_bytes(
        qkv,
        shape.conv_dim * size_of::<f32>(),
        "gdn_decode_prep.qkv",
    )?;
    check_min_bytes(a, shape.num_v_heads * size_of::<f32>(), "gdn_decode_prep.a")?;
    check_min_bytes(b, shape.num_v_heads * size_of::<f32>(), "gdn_decode_prep.b")?;
    check_min_bytes(
        conv_weight,
        shape.conv_dim * 4 * size_of::<u16>(),
        "gdn_decode_prep.conv_weight",
    )?;
    check_min_bytes(
        a_log,
        shape.num_v_heads * size_of::<f32>(),
        "gdn_decode_prep.a_log",
    )?;
    check_min_bytes(
        dt_bias,
        shape.num_v_heads * size_of::<f32>(),
        "gdn_decode_prep.dt_bias",
    )?;
    check_min_bytes(
        conv_out,
        shape.conv_dim * size_of::<f32>(),
        "gdn_decode_prep.conv_out",
    )?;
    check_min_bytes(
        conv_state,
        3 * shape.conv_dim * size_of::<f32>(),
        "gdn_decode_prep.conv_state",
    )?;
    check_min_bytes(
        g_out,
        shape.num_v_heads * size_of::<f32>(),
        "gdn_decode_prep.g_out",
    )?;
    check_min_bytes(
        beta_out,
        shape.num_v_heads * size_of::<f32>(),
        "gdn_decode_prep.beta_out",
    )?;

    let params = shape.to_params();
    let conv_groups = (shape.conv_dim / 4).div_ceil(128);
    let gate_groups = shape.num_v_heads.div_ceil(128);
    encoder.bind(0, qkv);
    encoder.bind(1, a);
    encoder.bind(2, b);
    encoder.bind(3, conv_weight);
    encoder.bind(4, a_log);
    encoder.bind(5, dt_bias);
    encoder.bind(6, conv_out);
    encoder.bind(7, conv_state);
    encoder.bind(8, g_out);
    encoder.bind(9, beta_out);
    encoder.set_bytes(10, params.as_bytes());
    encoder.dispatch_threadgroups(GDN_DECODE_PREP_KERNEL, conv_groups + gate_groups, 1, 128)
}

metal_params! {
    #[allow(dead_code)]
    struct GdnNormSigmoidParams {
        rows: u32,
        heads: u32,
        head_dim: u32,
        eps: f32,
        z_col_offset: u32,
        z_bf16_stride: u32,
    }
}

/// Encode fused per-head `RMSNorm(delta_out, norm_weight, eps) * sigmoid(z)` -> FP32 `out`
/// (`head_dim == 128`). Supports dense FP32 `z` (`z_bf16_cfg = None`) or strided BF16 `z`
/// (`z_bf16_cfg = Some((z_col_offset, z_row_stride))`).
#[allow(clippy::too_many_arguments)]
pub fn encode_gdn_norm_sigmoid_f32(
    encoder: &Encoder<'_>,
    rows: usize,
    heads: usize,
    head_dim: usize,
    eps: f32,
    delta_out: &Buffer,
    z: &Buffer,
    z_bf16_cfg: Option<(usize, usize)>,
    norm_weight: &Buffer,
    out: &Buffer,
) -> Result<(), GpuError> {
    if rows == 0 || heads == 0 || head_dim != 128 || !eps.is_finite() || eps <= 0.0 {
        return Err(GpuError::Encode(
            "gdn_norm_sigmoid_f32 requires rows>0, heads>0, head_dim=128, and positive eps"
                .to_owned(),
        ));
    }
    if !delta_out.span.start().is_multiple_of(16)
        || !norm_weight.span.start().is_multiple_of(16)
        || !out.span.start().is_multiple_of(16)
    {
        return Err(GpuError::Encode(
            "gdn_norm_sigmoid_f32 requires 16-byte aligned delta_out, norm_weight, and out"
                .to_owned(),
        ));
    }
    let cols = heads * head_dim;
    let (z_col_off, z_stride, z_bytes) = match z_bf16_cfg {
        Some((col_off, stride)) => {
            if !col_off.is_multiple_of(4) || !stride.is_multiple_of(4) || col_off + cols > stride {
                return Err(GpuError::Encode(
                    "gdn_norm_sigmoid_f32 invalid strided BF16 z bounds".to_owned(),
                ));
            }
            (
                col_off as u32,
                stride as u32,
                rows * stride * size_of::<u16>(),
            )
        }
        None => {
            if !z.span.start().is_multiple_of(16) {
                return Err(GpuError::Encode(
                    "gdn_norm_sigmoid_f32 requires 16-byte aligned dense FP32 z".to_owned(),
                ));
            }
            (0u32, 0u32, rows * cols * size_of::<f32>())
        }
    };
    check_min_bytes(
        delta_out,
        rows * cols * size_of::<f32>(),
        "gdn_norm_sigmoid.delta_out",
    )?;
    check_min_bytes(z, z_bytes, "gdn_norm_sigmoid.z")?;
    check_min_bytes(
        norm_weight,
        head_dim * size_of::<f32>(),
        "gdn_norm_sigmoid.norm_weight",
    )?;
    check_min_bytes(out, rows * cols * size_of::<f32>(), "gdn_norm_sigmoid.out")?;

    let params = GdnNormSigmoidParams {
        rows: rows as u32,
        heads: heads as u32,
        head_dim: head_dim as u32,
        eps,
        z_col_offset: z_col_off,
        z_bf16_stride: z_stride,
    };
    encoder.bind(0, delta_out);
    encoder.bind(1, z);
    encoder.bind(2, norm_weight);
    encoder.bind(3, out);
    encoder.set_bytes(4, params.as_bytes());
    encoder.dispatch_threadgroups(GDN_NORM_SIGMOID_KERNEL, heads.div_ceil(4), rows, 128)
}

/// Encode fused per-head `RMSNorm(delta_out, norm_weight, eps) * sigmoid(z)` writing contiguous
/// row-major raw FP16 (`half4`) into `out_half` for non-MXU TensorOps consumers (`Q6`/`Q8`/`BF16`).
#[allow(clippy::too_many_arguments)]
pub fn encode_gdn_norm_sigmoid_to_f16(
    encoder: &Encoder<'_>,
    rows: usize,
    heads: usize,
    head_dim: usize,
    eps: f32,
    delta_out: &Buffer,
    z: &Buffer,
    z_bf16_cfg: Option<(usize, usize)>,
    norm_weight: &Buffer,
    out_half: &Buffer,
) -> Result<(), GpuError> {
    if rows == 0 || heads == 0 || head_dim != 128 || !eps.is_finite() || eps <= 0.0 {
        return Err(GpuError::Encode(
            "gdn_norm_sigmoid_to_f16 requires rows>0, heads>0, head_dim=128, and positive eps"
                .to_owned(),
        ));
    }
    if !delta_out.span.start().is_multiple_of(16)
        || !norm_weight.span.start().is_multiple_of(16)
        || !out_half.span.start().is_multiple_of(8)
    {
        return Err(GpuError::Encode(
            "gdn_norm_sigmoid_to_f16 requires aligned delta_out, norm_weight, and out_half"
                .to_owned(),
        ));
    }
    let cols = heads * head_dim;
    let (z_col_off, z_stride, z_bytes) = match z_bf16_cfg {
        Some((col_off, stride)) => {
            if !col_off.is_multiple_of(4) || !stride.is_multiple_of(4) || col_off + cols > stride {
                return Err(GpuError::Encode(
                    "gdn_norm_sigmoid_to_f16 invalid strided BF16 z bounds".to_owned(),
                ));
            }
            (
                col_off as u32,
                stride as u32,
                rows * stride * size_of::<u16>(),
            )
        }
        None => {
            if !z.span.start().is_multiple_of(16) {
                return Err(GpuError::Encode(
                    "gdn_norm_sigmoid_to_f16 requires 16-byte aligned dense FP32 z".to_owned(),
                ));
            }
            (0u32, 0u32, rows * cols * size_of::<f32>())
        }
    };
    check_min_bytes(
        delta_out,
        rows * cols * size_of::<f32>(),
        "gdn_norm_sigmoid_to_f16.delta_out",
    )?;
    check_min_bytes(z, z_bytes, "gdn_norm_sigmoid_to_f16.z")?;
    check_min_bytes(
        norm_weight,
        head_dim * size_of::<f32>(),
        "gdn_norm_sigmoid_to_f16.norm_weight",
    )?;
    check_min_bytes(
        out_half,
        rows * cols * size_of::<u16>(),
        "gdn_norm_sigmoid_to_f16.out_half",
    )?;

    let params = GdnNormSigmoidParams {
        rows: rows as u32,
        heads: heads as u32,
        head_dim: head_dim as u32,
        eps,
        z_col_offset: z_col_off,
        z_bf16_stride: z_stride,
    };
    encoder.bind(0, delta_out);
    encoder.bind(1, z);
    encoder.bind(2, norm_weight);
    encoder.bind(3, out_half);
    encoder.set_bytes(4, params.as_bytes());
    encoder.dispatch_threadgroups(GDN_NORM_SIGMOID_TO_F16_KERNEL, heads.div_ceil(4), rows, 128)
}

/// Typed [`super::activation::RawF16Act`] wrapper around [`encode_gdn_norm_sigmoid_to_f16`]
/// returning an unpadded `RawF16Act` (`zero_padded_rows = rows`, `cols = heads * head_dim`).
#[allow(clippy::too_many_arguments)]
pub fn encode_gdn_norm_sigmoid_to_f16_into(
    encoder: &Encoder<'_>,
    rows: usize,
    heads: usize,
    head_dim: usize,
    eps: f32,
    delta_out: &Buffer,
    z: &Buffer,
    z_bf16_cfg: Option<(usize, usize)>,
    norm_weight: &Buffer,
    out_half: &Buffer,
) -> Result<super::activation::RawF16Act, GpuError> {
    let cols = heads
        .checked_mul(head_dim)
        .ok_or_else(|| GpuError::Encode("gdn_norm_sigmoid_to_f16 cols overflow".into()))?;
    let dst = super::activation::RawF16Act::unpadded(out_half.clone(), rows, cols)?;
    encode_gdn_norm_sigmoid_to_f16(
        encoder,
        rows,
        heads,
        head_dim,
        eps,
        delta_out,
        z,
        z_bf16_cfg,
        norm_weight,
        out_half,
    )?;
    Ok(dst)
}

metal_params! {
    #[allow(dead_code)]
    struct HcDownInjectQ4Params {
        lowrank: u32,
        inject_rows: u32,
        in_features: u32,
        inv_scale: f32,
    }
}

/// Encode single-token (`M = 1`) 4-row register-shared x `SK = 4` Q4G64 `down_and_inject`
/// (or `MixOnly` `down` when `inject_out.is_none()`) GEMV + SiLU + `2 * sigmoid` gates.
#[allow(clippy::too_many_arguments)]
pub fn encode_hc_down_inject_q4_g64_r1(
    encoder: &Encoder<'_>,
    lowrank: usize,
    inject_rows: usize,
    in_features: usize,
    inv_scale: f32,
    normed: &Buffer,
    packed: &Buffer,
    scales: &Buffer,
    biases: &Buffer,
    down_out: &Buffer,
    inject_out: Option<&Buffer>,
) -> Result<(), GpuError> {
    if lowrank == 0 || in_features == 0 || !in_features.is_multiple_of(64) || !inv_scale.is_finite()
    {
        return Err(GpuError::Encode(
            "hc_down_inject_q4_g64_r1 requires lowrank > 0, 64-aligned in_features, and finite inv_scale"
                .to_owned(),
        ));
    }
    if !normed.span.start().is_multiple_of(16) {
        return Err(GpuError::Encode(
            "hc_down_inject_q4_g64_r1 requires 16-byte aligned normed buffer".to_owned(),
        ));
    }
    if inject_rows > 0 && inject_out.is_none() {
        return Err(GpuError::Encode(
            "hc_down_inject_q4_g64_r1 requires inject_out when inject_rows > 0".to_owned(),
        ));
    }
    let total_out = lowrank + inject_rows;
    let groups = in_features / 64;
    check_min_bytes(
        normed,
        in_features * size_of::<f32>(),
        "hc_down_inject_q4.normed",
    )?;
    check_min_bytes(
        packed,
        total_out * (in_features / 8) * size_of::<u32>(),
        "hc_down_inject_q4.packed",
    )?;
    check_min_bytes(
        scales,
        total_out * groups * size_of::<u16>(),
        "hc_down_inject_q4.scales",
    )?;
    check_min_bytes(
        biases,
        total_out * groups * size_of::<u16>(),
        "hc_down_inject_q4.biases",
    )?;
    check_min_bytes(
        down_out,
        lowrank * size_of::<f32>(),
        "hc_down_inject_q4.down_out",
    )?;
    if let Some(inj) = inject_out {
        check_min_bytes(
            inj,
            inject_rows * size_of::<f32>(),
            "hc_down_inject_q4.inject_out",
        )?;
    }

    let params = HcDownInjectQ4Params {
        lowrank: lowrank as u32,
        inject_rows: inject_rows as u32,
        in_features: in_features as u32,
        inv_scale,
    };
    encoder.bind(0, normed);
    encoder.bind(1, packed);
    encoder.bind(2, scales);
    encoder.bind(3, biases);
    encoder.bind(4, down_out);
    encoder.bind(5, inject_out.unwrap_or(down_out));
    encoder.set_bytes(6, params.as_bytes());
    encoder.dispatch_threadgroups(
        HC_DOWN_INJECT_Q4_G64_R1_KERNEL,
        total_out.div_ceil(4),
        1,
        128,
    )
}

metal_params! {
    #[allow(dead_code)]
    struct HcDownInjectQ8Params {
        lowrank: u32,
        inject_rows: u32,
        in_features: u32,
        inv_scale: f32,
        inject_is_bf16: u32,
    }
}

/// Encode single-token (`M = 1`) 4-row register-shared x `SK = 4` Q8G64 `down_and_inject`
/// (`Folded`), Q8G64 `down` + BF16 `inject` (`Separate` when `inject_bf16.is_some()`),
/// or `MixOnly` `down` (`inject_rows == 0`) GEMV + SiLU + `2 * sigmoid` gates.
#[allow(clippy::too_many_arguments)]
pub fn encode_hc_down_inject_q8_g64_r1(
    encoder: &Encoder<'_>,
    lowrank: usize,
    inject_rows: usize,
    in_features: usize,
    inv_scale: f32,
    normed: &Buffer,
    packed: &Buffer,
    scales: &Buffer,
    biases: &Buffer,
    inject_bf16: Option<&Buffer>,
    down_out: &Buffer,
    inject_out: Option<&Buffer>,
) -> Result<(), GpuError> {
    if lowrank == 0 || in_features == 0 || !in_features.is_multiple_of(64) || !inv_scale.is_finite()
    {
        return Err(GpuError::Encode(
            "hc_down_inject_q8_g64_r1 requires lowrank > 0, 64-aligned in_features, and finite inv_scale"
                .to_owned(),
        ));
    }
    if !normed.span.start().is_multiple_of(16)
        || !(normed.gpu_address() as usize).is_multiple_of(16)
    {
        return Err(GpuError::Encode(
            "hc_down_inject_q8_g64_r1 requires 16-byte aligned normed buffer".to_owned(),
        ));
    }
    if !packed.span.start().is_multiple_of(8) || !(packed.gpu_address() as usize).is_multiple_of(8)
    {
        return Err(GpuError::Encode(
            "hc_down_inject_q8_g64_r1 requires 8-byte aligned packed weights".to_owned(),
        ));
    }
    if inject_rows > 0 && inject_out.is_none() {
        return Err(GpuError::Encode(
            "hc_down_inject_q8_g64_r1 requires inject_out when inject_rows > 0".to_owned(),
        ));
    }
    if inject_rows == 0 && inject_bf16.is_some() {
        return Err(GpuError::Encode(
            "hc_down_inject_q8_g64_r1 cannot bind inject_bf16 when inject_rows == 0".to_owned(),
        ));
    }
    let total_out = lowrank + inject_rows;
    let q8_rows = if inject_bf16.is_some() {
        lowrank
    } else {
        total_out
    };
    let groups = in_features / 64;
    check_min_bytes(
        normed,
        in_features * size_of::<f32>(),
        "hc_down_inject_q8.normed",
    )?;
    check_min_bytes(
        packed,
        q8_rows * (in_features / 4) * size_of::<u32>(),
        "hc_down_inject_q8.packed",
    )?;
    check_min_bytes(
        scales,
        q8_rows * groups * size_of::<u16>(),
        "hc_down_inject_q8.scales",
    )?;
    check_min_bytes(
        biases,
        q8_rows * groups * size_of::<u16>(),
        "hc_down_inject_q8.biases",
    )?;
    if let Some(inj_w) = inject_bf16 {
        if !inj_w.span.start().is_multiple_of(8)
            || !(inj_w.gpu_address() as usize).is_multiple_of(8)
        {
            return Err(GpuError::Encode(
                "hc_down_inject_q8_g64_r1 requires 8-byte aligned inject_bf16 buffer".to_owned(),
            ));
        }
        check_min_bytes(
            inj_w,
            inject_rows * in_features * size_of::<u16>(),
            "hc_down_inject_q8.inject_bf16",
        )?;
    }
    check_min_bytes(
        down_out,
        lowrank * size_of::<f32>(),
        "hc_down_inject_q8.down_out",
    )?;
    if let Some(inj) = inject_out {
        check_min_bytes(
            inj,
            inject_rows * size_of::<f32>(),
            "hc_down_inject_q8.inject_out",
        )?;
    }

    let params = HcDownInjectQ8Params {
        lowrank: lowrank as u32,
        inject_rows: inject_rows as u32,
        in_features: in_features as u32,
        inv_scale,
        inject_is_bf16: u32::from(inject_bf16.is_some()),
    };
    encoder.bind(0, normed);
    encoder.bind(1, packed);
    encoder.bind(2, scales);
    encoder.bind(3, biases);
    encoder.bind(4, inject_bf16.unwrap_or(scales));
    encoder.bind(5, down_out);
    encoder.bind(6, inject_out.unwrap_or(down_out));
    encoder.set_bytes(7, params.as_bytes());
    encoder.dispatch_threadgroups(
        HC_DOWN_INJECT_Q8_G64_R1_KERNEL,
        total_out.div_ceil(4),
        1,
        128,
    )
}

metal_params! {
    #[allow(dead_code)]
    struct HcDownInjectMxuPartParams {
        out_features: u32,
        in_features: u32,
        k_groups_total: u32,
        k_splits: u32,
        flags: u32,
    }
}

metal_params! {
    #[allow(dead_code)]
    struct HcUpGatedMixMxuParams {
        num_streams: u32,
        hidden_size: u32,
        lowrank: u32,
        inject_rows: u32,
        k_splits: u32,
        k_groups_total: u32,
        flags: u32,
        inv_down_scale: f32,
        inv_num_streams: f32,
    }
}

/// Minimum scratch byte capacity required for `part_buf` in [`encode_hc_mxu_g64_r1`].
pub const fn hc_mxu_r1_part_bytes(lowrank: usize, inject_rows: usize) -> usize {
    let part_stride = (lowrank + inject_rows).next_multiple_of(32);
    8 * part_stride * size_of::<f32>()
}

/// Encode single-token (`M = 1`) 2-launch MXU-repacked `down_and_inject` (`2D` Split-K
/// `uint4` coalesced partial GEMV) + fused Split-K reduction + SiLU/inject-gate +
/// MXU-repacked `input_mix_up` + `hc_gated_mix`.
#[allow(clippy::too_many_arguments)]
pub fn encode_hc_mxu_g64_r1(
    encoder: &Encoder<'_>,
    num_streams: usize,
    hidden_size: usize,
    lowrank: usize,
    inject_rows: usize,
    inv_down_scale: f32,
    normed: &Buffer,
    down_mxu: &MxuQ4Weight,
    up_mxu: &MxuQ4Weight,
    part_buf: &Buffer,
    mixed_out: &Buffer,
    inject_out: Option<&Buffer>,
) -> Result<(), GpuError> {
    let total_down_out = lowrank + inject_rows;
    let hc_hidden = num_streams * hidden_size;
    if num_streams == 0
        || num_streams > 4
        || hidden_size == 0
        || !hidden_size.is_multiple_of(32)
        || lowrank == 0
        || !lowrank.is_multiple_of(64)
        || lowrank > 512
        || !hc_hidden.is_multiple_of(64)
        || !inv_down_scale.is_finite()
    {
        return Err(GpuError::Encode(
            "hc_mxu_g64_r1 requires num_streams in 1..=4, 32-aligned hidden_size, and 64-aligned lowrank <= 512".to_owned(),
        ));
    }
    if down_mxu.group_size != MxuGroupSize::G64
        || up_mxu.group_size != MxuGroupSize::G64
        || down_mxu.out_features != total_down_out
        || down_mxu.in_features < hc_hidden
        || up_mxu.out_features != hc_hidden
        || up_mxu.in_features < lowrank
    {
        return Err(GpuError::Encode(
            "hc_mxu_g64_r1 MxuQ4Weight geometry mismatch".to_owned(),
        ));
    }
    if !normed.span.start().is_multiple_of(16)
        || !down_mxu.packed.span.start().is_multiple_of(16)
        || !up_mxu.packed.span.start().is_multiple_of(16)
    {
        return Err(GpuError::Encode(
            "hc_mxu_g64_r1 requires 16-byte aligned normed and MXU weight buffers".to_owned(),
        ));
    }
    if inject_rows > 0 && inject_out.is_none() {
        return Err(GpuError::Encode(
            "hc_mxu_g64_r1 requires inject_out when inject_rows > 0".to_owned(),
        ));
    }
    let (down_pk_b, down_mt_b) = mxu_q4_bytes(
        down_mxu.out_features,
        down_mxu.in_features,
        MxuGroupSize::G64,
    )?;
    let (up_pk_b, up_mt_b) =
        mxu_q4_bytes(up_mxu.out_features, up_mxu.in_features, MxuGroupSize::G64)?;
    check_min_bytes(&down_mxu.packed, down_pk_b, "hc_mxu_r1.down_packed")?;
    check_min_bytes(&down_mxu.meta, down_mt_b, "hc_mxu_r1.down_meta")?;
    check_min_bytes(&up_mxu.packed, up_pk_b, "hc_mxu_r1.up_packed")?;
    check_min_bytes(&up_mxu.meta, up_mt_b, "hc_mxu_r1.up_meta")?;
    check_min_bytes(normed, hc_hidden * size_of::<f32>(), "hc_mxu_r1.normed")?;
    check_min_bytes(
        mixed_out,
        hidden_size * size_of::<f32>(),
        "hc_mxu_r1.mixed_out",
    )?;
    if let Some(inj) = inject_out {
        check_min_bytes(inj, inject_rows * size_of::<f32>(), "hc_mxu_r1.inject_out")?;
    }

    let down_k_groups = hc_hidden / 64;
    let k_splits = down_k_groups.div_ceil(16).clamp(1, 8);
    let part_stride = total_down_out.next_multiple_of(32);
    check_min_bytes(
        part_buf,
        k_splits * part_stride * size_of::<f32>(),
        "hc_mxu_r1.part_buf",
    )?;

    let down_k_total = down_mxu.in_features / 64;
    let down_flags = if down_mxu.zero_point { 2u32 } else { 0u32 };
    let p_down = HcDownInjectMxuPartParams {
        out_features: total_down_out as u32,
        in_features: hc_hidden as u32,
        k_groups_total: down_k_total as u32,
        k_splits: k_splits as u32,
        flags: down_flags,
    };
    encoder.bind(0, normed);
    encoder.bind(1, &down_mxu.packed);
    encoder.bind(2, &down_mxu.meta);
    encoder.bind(3, part_buf);
    encoder.set_bytes(4, p_down.as_bytes());
    let down_half_blocks =
        2 * total_down_out.div_ceil(32) - usize::from((1..=4).contains(&(total_down_out % 32)));
    encoder.dispatch_threadgroups(
        HC_DOWN_INJECT_Q4_MXU_PART_G64_R1_KERNEL,
        down_half_blocks,
        k_splits,
        256,
    )?;

    let up_k_total = up_mxu.in_features / 64;
    let up_flags = if up_mxu.zero_point { 2u32 } else { 0u32 };
    let inv_streams = 1.0f32 / (num_streams as f32);
    let p_up = HcUpGatedMixMxuParams {
        num_streams: num_streams as u32,
        hidden_size: hidden_size as u32,
        lowrank: lowrank as u32,
        inject_rows: inject_rows as u32,
        k_splits: k_splits as u32,
        k_groups_total: up_k_total as u32,
        flags: up_flags,
        inv_down_scale,
        inv_num_streams: inv_streams,
    };
    encoder.bind(0, part_buf);
    encoder.bind(1, normed);
    encoder.bind(2, &up_mxu.packed);
    encoder.bind(3, &up_mxu.meta);
    encoder.bind(4, mixed_out);
    encoder.bind(5, inject_out.unwrap_or(mixed_out));
    encoder.set_bytes(6, p_up.as_bytes());
    encoder.dispatch_threadgroups(
        HC_UP_GATED_MIX_Q4_MXU_G64_R1_KERNEL,
        hidden_size / 16,
        1,
        256,
    )
}

metal_params! {
    #[allow(dead_code)]
    struct GdnDecodePrepBf16Params {
        row_idx: u32,
        conv_dim: u32,
        z_cols: u32,
        row_stride: u32,
        num_v_heads: u32,
        num_k_heads: u32,
        k_head_dim: u32,
        inv_scale: f32,
        eps: f32,
    }
}

/// Encode per-lane single-token GDN decode prep reading directly from row `row_idx`
/// of a strided BF16 `qzba` buffer (`[qkv, z, b, a]`, `row_stride = conv_dim + z_cols + 2 * num_v_heads`).
#[allow(clippy::too_many_arguments)]
pub fn encode_gdn_decode_prep_bf16_strided_f32(
    encoder: &Encoder<'_>,
    shape: GdnDecodePrepShape,
    row_idx: usize,
    total_rows: usize,
    z_cols: usize,
    qzba_bf16: &Buffer,
    conv_weight: &Buffer,
    a_log: &Buffer,
    dt_bias: &Buffer,
    conv_out: &Buffer,
    conv_state: &Buffer,
    g_out: &Buffer,
    beta_out: &Buffer,
) -> Result<(), GpuError> {
    let row_stride = shape.conv_dim + z_cols + 2 * shape.num_v_heads;
    if total_rows == 0
        || row_idx >= total_rows
        || !z_cols.is_multiple_of(4)
        || !row_stride.is_multiple_of(4)
    {
        return Err(GpuError::Encode(
            "gdn_decode_prep_bf16_strided_f32 invalid row bounds or stride".to_owned(),
        ));
    }
    if !qzba_bf16.span.start().is_multiple_of(8)
        || !conv_out.span.start().is_multiple_of(16)
        || !conv_state.span.start().is_multiple_of(16)
    {
        return Err(GpuError::Encode(
            "gdn_decode_prep_bf16_strided_f32 requires aligned qzba_bf16, conv_out, and conv_state"
                .to_owned(),
        ));
    }
    check_min_bytes(
        qzba_bf16,
        total_rows * row_stride * size_of::<u16>(),
        "gdn_decode_prep_bf16.qzba_bf16",
    )?;
    check_min_bytes(
        conv_weight,
        shape.conv_dim * 4 * size_of::<u16>(),
        "gdn_decode_prep_bf16.conv_weight",
    )?;
    check_min_bytes(
        a_log,
        shape.num_v_heads * size_of::<f32>(),
        "gdn_decode_prep_bf16.a_log",
    )?;
    check_min_bytes(
        dt_bias,
        shape.num_v_heads * size_of::<f32>(),
        "gdn_decode_prep_bf16.dt_bias",
    )?;
    check_min_bytes(
        conv_out,
        total_rows * shape.conv_dim * size_of::<f32>(),
        "gdn_decode_prep_bf16.conv_out",
    )?;
    check_min_bytes(
        conv_state,
        3 * shape.conv_dim * size_of::<f32>(),
        "gdn_decode_prep_bf16.conv_state",
    )?;
    check_min_bytes(
        g_out,
        total_rows * shape.num_v_heads * size_of::<f32>(),
        "gdn_decode_prep_bf16.g_out",
    )?;
    check_min_bytes(
        beta_out,
        total_rows * shape.num_v_heads * size_of::<f32>(),
        "gdn_decode_prep_bf16.beta_out",
    )?;

    let inv_scale = 1.0f32 / (shape.k_head_dim as f32).sqrt();
    let params = GdnDecodePrepBf16Params {
        row_idx: row_idx as u32,
        conv_dim: shape.conv_dim as u32,
        z_cols: z_cols as u32,
        row_stride: row_stride as u32,
        num_v_heads: shape.num_v_heads as u32,
        num_k_heads: shape.num_k_heads as u32,
        k_head_dim: shape.k_head_dim as u32,
        inv_scale,
        eps: shape.eps,
    };

    let conv_groups = (shape.conv_dim / 4).div_ceil(128);
    let gate_groups = shape.num_v_heads.div_ceil(128);
    encoder.bind(0, qzba_bf16);
    encoder.bind(1, conv_weight);
    encoder.bind(2, a_log);
    encoder.bind(3, dt_bias);
    encoder.bind(4, conv_out);
    encoder.bind(5, conv_state);
    encoder.bind(6, g_out);
    encoder.bind(7, beta_out);
    encoder.set_bytes(8, params.as_bytes());
    encoder.dispatch_threadgroups(
        GDN_DECODE_PREP_BF16_STRIDED_KERNEL,
        conv_groups + gate_groups,
        1,
        128,
    )
}

/// Maximum concurrent decode lanes batched by [`encode_gdn_decode_prep_bf16_batched8_f32`]
/// and [`encode_gdn_step_batched8_r1_f32`].
pub const MAX_GDN_BATCHED_DECODE_LANES: usize = 8;

metal_params! {
    #[allow(dead_code)]
    struct GdnDecodePrepBf16Batched8Params {
        num_lanes: u32,
        conv_dim: u32,
        z_cols: u32,
        row_stride: u32,
        num_v_heads: u32,
        num_k_heads: u32,
        k_head_dim: u32,
        inv_scale: f32,
        eps: f32,
        row_indices: [u32; MAX_GDN_BATCHED_DECODE_LANES],
    }
}

/// Encode up to 8 concurrent single-token GDN decode prep lanes reading from strided BF16
/// `qzba` rows (`row_indices[lane]`) and updating independent per-lane `conv_states[lane]`
/// buffers in one 2D dispatch.
#[allow(clippy::too_many_arguments)]
pub fn encode_gdn_decode_prep_bf16_batched8_f32(
    encoder: &Encoder<'_>,
    shape: GdnDecodePrepShape,
    row_indices: &[usize],
    total_rows: usize,
    z_cols: usize,
    qzba_bf16: &Buffer,
    conv_weight: &Buffer,
    a_log: &Buffer,
    dt_bias: &Buffer,
    conv_states: &[&Buffer],
    conv_out: &Buffer,
    g_out: &Buffer,
    beta_out: &Buffer,
) -> Result<(), GpuError> {
    let num_lanes = row_indices.len();
    let row_stride = shape.conv_dim + z_cols + 2 * shape.num_v_heads;
    if num_lanes == 0
        || num_lanes > MAX_GDN_BATCHED_DECODE_LANES
        || conv_states.len() != num_lanes
        || total_rows == 0
        || !z_cols.is_multiple_of(4)
        || !row_stride.is_multiple_of(4)
    {
        return Err(GpuError::Encode(
            "gdn_decode_prep_bf16_batched8_f32 invalid lane count or stride".to_owned(),
        ));
    }
    for (i, &r) in row_indices.iter().enumerate() {
        if r >= total_rows || row_indices[..i].contains(&r) {
            return Err(GpuError::Encode(
                "gdn_decode_prep_bf16_batched8_f32 requires distinct in-range row_indices"
                    .to_owned(),
            ));
        }
    }
    if !qzba_bf16.span.start().is_multiple_of(8) || !conv_out.span.start().is_multiple_of(16) {
        return Err(GpuError::Encode(
            "gdn_decode_prep_bf16_batched8_f32 requires aligned qzba_bf16 and conv_out".to_owned(),
        ));
    }
    check_min_bytes(
        qzba_bf16,
        total_rows * row_stride * size_of::<u16>(),
        "gdn_decode_prep_bf16_batched8.qzba_bf16",
    )?;
    check_min_bytes(
        conv_weight,
        shape.conv_dim * 4 * size_of::<u16>(),
        "gdn_decode_prep_bf16_batched8.conv_weight",
    )?;
    check_min_bytes(
        a_log,
        shape.num_v_heads * size_of::<f32>(),
        "gdn_decode_prep_bf16_batched8.a_log",
    )?;
    check_min_bytes(
        dt_bias,
        shape.num_v_heads * size_of::<f32>(),
        "gdn_decode_prep_bf16_batched8.dt_bias",
    )?;
    check_min_bytes(
        conv_out,
        total_rows * shape.conv_dim * size_of::<f32>(),
        "gdn_decode_prep_bf16_batched8.conv_out",
    )?;
    check_min_bytes(
        g_out,
        total_rows * shape.num_v_heads * size_of::<f32>(),
        "gdn_decode_prep_bf16_batched8.g_out",
    )?;
    check_min_bytes(
        beta_out,
        total_rows * shape.num_v_heads * size_of::<f32>(),
        "gdn_decode_prep_bf16_batched8.beta_out",
    )?;
    let min_state_bytes = 3 * shape.conv_dim * size_of::<f32>();
    for st in conv_states {
        if !st.span.start().is_multiple_of(16) {
            return Err(GpuError::Encode(
                "gdn_decode_prep_bf16_batched8_f32 requires 16-byte aligned conv_state".to_owned(),
            ));
        }
        check_min_bytes(
            st,
            min_state_bytes,
            "gdn_decode_prep_bf16_batched8.conv_state",
        )?;
    }

    let inv_scale = 1.0f32 / (shape.k_head_dim as f32).sqrt();
    let mut lane_rows = [0u32; MAX_GDN_BATCHED_DECODE_LANES];
    for (slot, dst) in lane_rows.iter_mut().enumerate() {
        *dst = row_indices.get(slot).copied().unwrap_or(row_indices[0]) as u32;
    }
    let params = GdnDecodePrepBf16Batched8Params {
        num_lanes: num_lanes as u32,
        conv_dim: shape.conv_dim as u32,
        z_cols: z_cols as u32,
        row_stride: row_stride as u32,
        num_v_heads: shape.num_v_heads as u32,
        num_k_heads: shape.num_k_heads as u32,
        k_head_dim: shape.k_head_dim as u32,
        inv_scale,
        eps: shape.eps,
        row_indices: lane_rows,
    };

    let conv_groups = (shape.conv_dim / 4).div_ceil(128);
    let gate_groups = shape.num_v_heads.div_ceil(128);
    encoder.bind(0, qzba_bf16);
    encoder.bind(1, conv_weight);
    encoder.bind(2, a_log);
    encoder.bind(3, dt_bias);
    for slot in 0..MAX_GDN_BATCHED_DECODE_LANES {
        encoder.bind(
            4 + slot,
            conv_states.get(slot).copied().unwrap_or(conv_states[0]),
        );
    }
    encoder.bind(12, conv_out);
    encoder.bind(13, g_out);
    encoder.bind(14, beta_out);
    encoder.set_bytes(15, params.as_bytes());
    encoder.dispatch_threadgroups(
        GDN_DECODE_PREP_BF16_BATCHED8_KERNEL,
        conv_groups + gate_groups,
        num_lanes,
        128,
    )
}

metal_params! {
    #[allow(dead_code)]
    struct GdnStepBatched8Params {
        num_lanes: u32,
        value_heads: u32,
        value_dim: u32,
        key_dim: u32,
        key_heads: u32,
        key_total: u32,
        row_indices: [u32; MAX_GDN_BATCHED_DECODE_LANES],
    }
}

/// Encode up to 8 concurrent single-token (`shape.tokens == 1`) gated delta recurrence lanes
/// in one 3D dispatch (`gdn_step_batched8_r1_f32`).
#[allow(clippy::too_many_arguments)]
pub fn encode_gdn_step_batched8_r1_f32(
    encoder: &Encoder<'_>,
    shape: super::GdnStepShape,
    row_indices: &[usize],
    total_rows: usize,
    conv: &Buffer,
    g: &Buffer,
    beta: &Buffer,
    states: &[&Buffer],
    out: &Buffer,
) -> Result<(), GpuError> {
    super::validate_gdn_key_heads(shape.key_heads)?;
    let num_lanes = row_indices.len();
    if shape.tokens != 1
        || num_lanes == 0
        || num_lanes > MAX_GDN_BATCHED_DECODE_LANES
        || states.len() != num_lanes
        || total_rows == 0
    {
        return Err(GpuError::Encode(
            "gdn_step_batched8_r1_f32 requires tokens == 1 and 1..=8 lanes".to_owned(),
        ));
    }
    for (i, &r) in row_indices.iter().enumerate() {
        if r >= total_rows || row_indices[..i].contains(&r) {
            return Err(GpuError::Encode(
                "gdn_step_batched8_r1_f32 requires distinct in-range row_indices".to_owned(),
            ));
        }
    }

    let value_total = shape.rows();
    let conv_stride = 2 * shape.key_total + value_total;
    check_min_bytes(
        conv,
        total_rows * conv_stride * size_of::<f32>(),
        "gdn_step_batched8.conv",
    )?;
    check_min_bytes(
        g,
        total_rows * shape.value_heads * size_of::<f32>(),
        "gdn_step_batched8.g",
    )?;
    check_min_bytes(
        beta,
        total_rows * shape.value_heads * size_of::<f32>(),
        "gdn_step_batched8.beta",
    )?;
    check_min_bytes(
        out,
        total_rows * value_total * size_of::<f32>(),
        "gdn_step_batched8.out",
    )?;
    let use_multirow = shape.state_width == 128 && shape.value_dim.is_multiple_of(16);
    if use_multirow
        && (!conv.span.start().is_multiple_of(16)
            || !out.span.start().is_multiple_of(16)
            || !conv_stride.is_multiple_of(4))
    {
        return Err(GpuError::Encode(
            "gdn_step_batched8_r1_f32 multirow path requires 16-byte aligned conv and out"
                .to_owned(),
        ));
    }
    let min_state_bytes = shape.state_elements() * size_of::<f32>();
    for st in states {
        check_min_bytes(st, min_state_bytes, "gdn_step_batched8.state")?;
    }

    let mut lane_rows = [0u32; MAX_GDN_BATCHED_DECODE_LANES];
    for (slot, dst) in lane_rows.iter_mut().enumerate() {
        *dst = row_indices.get(slot).copied().unwrap_or(row_indices[0]) as u32;
    }
    let params = GdnStepBatched8Params {
        num_lanes: num_lanes as u32,
        value_heads: shape.value_heads as u32,
        value_dim: shape.value_dim as u32,
        key_dim: shape.state_width as u32,
        key_heads: super::encode_gdn_key_heads(shape.key_heads, shape.tiled_kv_heads),
        key_total: shape.key_total as u32,
        row_indices: lane_rows,
    };

    encoder.bind(0, conv);
    encoder.bind(1, g);
    encoder.bind(2, beta);
    encoder.bind(3, out);
    for slot in 0..MAX_GDN_BATCHED_DECODE_LANES {
        encoder.bind(4 + slot, states.get(slot).copied().unwrap_or(states[0]));
    }
    encoder.set_bytes(12, params.as_bytes());
    if use_multirow {
        encoder.dispatch_threadgroups_3d(
            GDN_STEP_BATCHED8_R1_KERNEL,
            shape.value_heads,
            shape.value_dim / 16,
            num_lanes,
            128,
        )
    } else {
        encoder.dispatch_threadgroups_3d(
            GDN_STEP_BATCHED8_R1_KERNEL,
            value_total,
            1,
            num_lanes,
            SIMDGROUP_WIDTH,
        )
    }
}

/// Maximum concurrent decode lanes batched by [`encode_qsa_decode_prep_bf16_batched4_f32`]
/// (`108`-byte inline constant payload within Metal's 128-byte wide-slot cap).
pub const MAX_QSA_BATCHED_DECODE_LANES: usize = 4;

metal_params! {
    #[allow(dead_code)]
    struct QsaDecodePrepBf16Batched4Params {
        num_lanes: u32,
        num_q_heads: u32,
        num_kv_heads: u32,
        head_dim: u32,
        rotary_dim: u32,
        idx_head_dim: u32,
        theta_base: f32,
        row_indices: [u32; MAX_QSA_BATCHED_DECODE_LANES],
        old_lens: [u32; MAX_QSA_BATCHED_DECODE_LANES],
        positions_xyz: [[i32; 3]; MAX_QSA_BATCHED_DECODE_LANES],
        idx_bf16: u32,
    }
}

/// Geometry descriptor for [`encode_qsa_decode_prep_bf16_batched4_f32`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct QsaDecodePrepShape {
    pub num_q_heads: usize,
    pub num_kv_heads: usize,
    pub head_dim: usize,
    pub rotary_dim: usize,
    pub idx_head_dim: usize,
    pub theta_base: f32,
}

impl QsaDecodePrepShape {
    pub fn new(
        num_q_heads: usize,
        num_kv_heads: usize,
        head_dim: usize,
        rotary_dim: usize,
        idx_head_dim: usize,
        theta_base: f32,
    ) -> Result<Self, GpuError> {
        if num_q_heads == 0
            || num_kv_heads == 0
            || head_dim == 0
            || rotary_dim == 0
            || !rotary_dim.is_multiple_of(2)
            || rotary_dim > head_dim
            || !(num_kv_heads * head_dim).is_multiple_of(4)
            || !idx_head_dim.is_multiple_of(4)
            || !theta_base.is_finite()
            || theta_base <= 0.0
        {
            return Err(GpuError::Encode(
                "QsaDecodePrepShape has invalid head, rotary, or indexer dimensions".to_owned(),
            ));
        }
        Ok(Self {
            num_q_heads,
            num_kv_heads,
            head_dim,
            rotary_dim,
            idx_head_dim,
            theta_base,
        })
    }
}

/// Encode up to 4 concurrent single-token (`rows == 1`) `KvFormat::Bf16` QSA decode prep lanes
/// (`mrope_q` + `mrope_k -> bf16` + `v -> bf16` + `idx_k` FP32 copy) in one 2D dispatch.
#[allow(clippy::too_many_arguments)]
pub fn encode_qsa_decode_prep_bf16_batched4_f32(
    encoder: &Encoder<'_>,
    shape: QsaDecodePrepShape,
    row_indices: &[usize],
    old_lens: &[usize],
    positions_xyz: &[[i32; 3]],
    total_rows: usize,
    q_normed: &Buffer,
    k_normed: &Buffer,
    v_raw: &Buffer,
    idx_k_raw: &Buffer,
    selector: &Buffer,
    q_rot: &Buffer,
    k_caches: &[&Buffer],
    v_caches: &[&Buffer],
    idx_raw_caches: &[&Buffer],
) -> Result<(), GpuError> {
    encode_qsa_decode_prep_bf16_batched4_with_idx_format(
        encoder,
        shape,
        row_indices,
        old_lens,
        positions_xyz,
        total_rows,
        q_normed,
        k_normed,
        v_raw,
        idx_k_raw,
        selector,
        q_rot,
        k_caches,
        v_caches,
        idx_raw_caches,
        false,
    )
}

/// Like [`encode_qsa_decode_prep_bf16_batched4_f32`], optionally storing raw
/// indexer keys in BF16 (`idx_bf16 = true`, 2 B/elem) instead of FP32 (`4 B/elem`).
#[allow(clippy::too_many_arguments)]
pub fn encode_qsa_decode_prep_bf16_batched4_with_idx_format(
    encoder: &Encoder<'_>,
    shape: QsaDecodePrepShape,
    row_indices: &[usize],
    old_lens: &[usize],
    positions_xyz: &[[i32; 3]],
    total_rows: usize,
    q_normed: &Buffer,
    k_normed: &Buffer,
    v_raw: &Buffer,
    idx_k_raw: &Buffer,
    selector: &Buffer,
    q_rot: &Buffer,
    k_caches: &[&Buffer],
    v_caches: &[&Buffer],
    idx_raw_caches: &[&Buffer],
    idx_bf16: bool,
) -> Result<(), GpuError> {
    let num_lanes = row_indices.len();
    if num_lanes == 0
        || num_lanes > MAX_QSA_BATCHED_DECODE_LANES
        || old_lens.len() != num_lanes
        || positions_xyz.len() != num_lanes
        || k_caches.len() != num_lanes
        || v_caches.len() != num_lanes
        || idx_raw_caches.len() != num_lanes
        || total_rows == 0
    {
        return Err(GpuError::Encode(
            "qsa_decode_prep_bf16_batched4_f32 requires 1..=4 matching lane slices".to_owned(),
        ));
    }
    for (i, &r) in row_indices.iter().enumerate() {
        if r >= total_rows || row_indices[..i].contains(&r) {
            return Err(GpuError::Encode(
                "qsa_decode_prep_bf16_batched4_f32 requires distinct in-range row_indices"
                    .to_owned(),
            ));
        }
    }
    if !v_raw.span.start().is_multiple_of(16) || !idx_k_raw.span.start().is_multiple_of(16) {
        return Err(GpuError::Encode(
            "qsa_decode_prep_bf16_batched4_f32 requires 16-byte aligned v_raw and idx_k_raw"
                .to_owned(),
        ));
    }

    let q_dim = shape.num_q_heads * shape.head_dim;
    let kv_dim = shape.num_kv_heads * shape.head_dim;
    check_min_bytes(
        q_normed,
        total_rows * q_dim * size_of::<f32>(),
        "qsa_decode_prep.q_normed",
    )?;
    check_min_bytes(
        q_rot,
        total_rows * q_dim * size_of::<f32>(),
        "qsa_decode_prep.q_rot",
    )?;
    check_min_bytes(
        k_normed,
        total_rows * kv_dim * size_of::<f32>(),
        "qsa_decode_prep.k_normed",
    )?;
    check_min_bytes(
        v_raw,
        total_rows * kv_dim * size_of::<f32>(),
        "qsa_decode_prep.v_raw",
    )?;
    check_min_bytes(
        idx_k_raw,
        total_rows * shape.idx_head_dim * size_of::<f32>(),
        "qsa_decode_prep.idx_k_raw",
    )?;
    check_min_bytes(selector, shape.rotary_dim / 2, "qsa_decode_prep.selector")?;

    let idx_elem_bytes = if idx_bf16 {
        size_of::<u16>()
    } else {
        size_of::<f32>()
    };
    let idx_align = if idx_bf16 { 8 } else { 16 };
    for lane in 0..num_lanes {
        let min_rows = old_lens[lane] + 1;
        let kv_bytes = min_rows * kv_dim * size_of::<u16>();
        let idx_bytes = min_rows * shape.idx_head_dim * idx_elem_bytes;
        if !v_caches[lane].span.start().is_multiple_of(8)
            || !idx_raw_caches[lane].span.start().is_multiple_of(idx_align)
        {
            return Err(GpuError::Encode(
                "qsa_decode_prep_bf16_batched4_f32 requires aligned v_cache and idx_raw_cache"
                    .to_owned(),
            ));
        }
        check_min_bytes(k_caches[lane], kv_bytes, "qsa_decode_prep.k_cache")?;
        check_min_bytes(v_caches[lane], kv_bytes, "qsa_decode_prep.v_cache")?;
        check_min_bytes(
            idx_raw_caches[lane],
            idx_bytes,
            "qsa_decode_prep.idx_raw_cache",
        )?;
    }

    let mut lane_rows = [0u32; MAX_QSA_BATCHED_DECODE_LANES];
    let mut lane_old_lens = [0u32; MAX_QSA_BATCHED_DECODE_LANES];
    let mut lane_positions = [[0i32; 3]; MAX_QSA_BATCHED_DECODE_LANES];
    for slot in 0..MAX_QSA_BATCHED_DECODE_LANES {
        lane_rows[slot] = row_indices.get(slot).copied().unwrap_or(row_indices[0]) as u32;
        lane_old_lens[slot] = old_lens.get(slot).copied().unwrap_or(old_lens[0]) as u32;
        lane_positions[slot] = positions_xyz.get(slot).copied().unwrap_or(positions_xyz[0]);
    }
    let params = QsaDecodePrepBf16Batched4Params {
        num_lanes: num_lanes as u32,
        num_q_heads: shape.num_q_heads as u32,
        num_kv_heads: shape.num_kv_heads as u32,
        head_dim: shape.head_dim as u32,
        rotary_dim: shape.rotary_dim as u32,
        idx_head_dim: shape.idx_head_dim as u32,
        theta_base: shape.theta_base,
        row_indices: lane_rows,
        old_lens: lane_old_lens,
        positions_xyz: lane_positions,
        idx_bf16: u32::from(idx_bf16),
    };

    encoder.bind(0, q_normed);
    encoder.bind(1, k_normed);
    encoder.bind(2, v_raw);
    encoder.bind(3, idx_k_raw);
    encoder.bind(4, selector);
    encoder.bind(5, q_rot);
    for slot in 0..MAX_QSA_BATCHED_DECODE_LANES {
        encoder.bind(6 + slot, k_caches.get(slot).copied().unwrap_or(k_caches[0]));
        encoder.bind(
            10 + slot,
            v_caches.get(slot).copied().unwrap_or(v_caches[0]),
        );
        encoder.bind(
            14 + slot,
            idx_raw_caches
                .get(slot)
                .copied()
                .unwrap_or(idx_raw_caches[0]),
        );
    }
    encoder.set_bytes(18, params.as_bytes());

    let per_head = (shape.rotary_dim / 2) + (shape.head_dim - shape.rotary_dim);
    let total_work = shape.num_q_heads * per_head
        + shape.num_kv_heads * per_head
        + (kv_dim / 4)
        + (shape.idx_head_dim / 4);
    encoder.dispatch_threadgroups(
        QSA_DECODE_PREP_BF16_BATCHED4_KERNEL,
        total_work.div_ceil(128),
        num_lanes,
        128,
    )
}

metal_params! {
    #[allow(dead_code)]
    struct HcInjectRmsNormF16Params {
        tokens: u32,
        num_streams: u32,
        hidden_size: u32,
        storage_rows: u32,
        eps: f32,
    }
}

/// Encode fused `hc_inject_scale_add` + `grouped_rmsnorm` + MXU `(norm_half, norm_scales)`
/// quantizer (`hidden_size <= 2048`, `hidden_size % 64 == 0`).
#[allow(clippy::too_many_arguments)]
pub fn encode_hc_inject_scale_add_rmsnorm_f16_g64(
    encoder: &Encoder<'_>,
    shape: HcInjectRmsNormShape,
    hyper_in: &Buffer,
    branch: &Buffer,
    inject_w: &Buffer,
    norm_weight: &Buffer,
    hyper_out: &Buffer,
    norm_out: &Buffer,
    norm_half: &Buffer,
    norm_scales: &Buffer,
) -> Result<(), GpuError> {
    if !shape.hidden_size.is_multiple_of(64) || shape.hidden_size > 2048 {
        return Err(GpuError::Encode(
            "hc_inject_scale_add_rmsnorm_f16_g64 requires 64-aligned hidden_size <= 2048"
                .to_owned(),
        ));
    }
    for (label, b) in [
        ("hyper_in", hyper_in),
        ("branch", branch),
        ("norm_weight", norm_weight),
        ("hyper_out", hyper_out),
        ("norm_out", norm_out),
        ("norm_half", norm_half),
        ("norm_scales", norm_scales),
    ] {
        if !b.span.start().is_multiple_of(16) {
            return Err(GpuError::Encode(format!(
                "hc_inject_scale_add_rmsnorm_f16_g64 requires 16-byte aligned {label}"
            )));
        }
    }
    let total_cols = shape.num_streams * shape.hidden_size;
    let storage_rows = super::w4a8_storage_rows(shape.tokens);
    let stream_bytes = shape.tokens * total_cols * size_of::<f32>();
    check_min_bytes(hyper_in, stream_bytes, "hc_inject_rmsnorm_f16.hyper_in")?;
    check_min_bytes(
        branch,
        shape.tokens * shape.hidden_size * size_of::<f32>(),
        "hc_inject_rmsnorm_f16.branch",
    )?;
    check_min_bytes(
        inject_w,
        shape.tokens * shape.num_streams * size_of::<f32>(),
        "hc_inject_rmsnorm_f16.inject_w",
    )?;
    check_min_bytes(
        norm_weight,
        total_cols * size_of::<f32>(),
        "hc_inject_rmsnorm_f16.norm_weight",
    )?;
    check_min_bytes(hyper_out, stream_bytes, "hc_inject_rmsnorm_f16.hyper_out")?;
    check_min_bytes(norm_out, stream_bytes, "hc_inject_rmsnorm_f16.norm_out")?;
    check_min_bytes(
        norm_half,
        shape.tokens * total_cols * size_of::<u16>(),
        "hc_inject_rmsnorm_f16.norm_half",
    )?;
    check_min_bytes(
        norm_scales,
        super::w4a8_scales_bytes(shape.tokens, total_cols),
        "hc_inject_rmsnorm_f16.norm_scales",
    )?;

    let params = HcInjectRmsNormF16Params {
        tokens: shape.tokens as u32,
        num_streams: shape.num_streams as u32,
        hidden_size: shape.hidden_size as u32,
        storage_rows: storage_rows as u32,
        eps: shape.eps,
    };
    encoder.bind(0, hyper_in);
    encoder.bind(1, branch);
    encoder.bind(2, inject_w);
    encoder.bind(3, norm_weight);
    encoder.bind(4, hyper_out);
    encoder.bind(5, norm_out);
    encoder.bind(6, norm_half);
    encoder.bind(7, norm_scales);
    encoder.set_bytes(8, params.as_bytes());
    encoder.dispatch_threadgroups(
        HC_INJECT_SCALE_ADD_RMSNORM_F16_G64_KERNEL,
        shape.tokens * shape.num_streams,
        1,
        256,
    )
}

/// Typed [`super::activation::MxuF16G64Act`] wrapper around
/// [`encode_hc_inject_scale_add_rmsnorm_f16_g64`], validating bounds and non-overlapping spans
/// before GPU dispatch.
#[allow(clippy::too_many_arguments)]
pub fn encode_hc_inject_scale_add_rmsnorm_f16_g64_into(
    encoder: &Encoder<'_>,
    shape: HcInjectRmsNormShape,
    hyper_in: &Buffer,
    branch: &Buffer,
    inject_w: &Buffer,
    norm_weight: &Buffer,
    hyper_out: &Buffer,
    norm_out: &Buffer,
    norm_half: &Buffer,
    norm_scales: &Buffer,
) -> Result<super::activation::MxuF16G64Act, GpuError> {
    let cols = shape
        .num_streams
        .checked_mul(shape.hidden_size)
        .ok_or_else(|| GpuError::Encode("hc_inject_rmsnorm_f16_g64 cols overflow".into()))?;
    let dst = super::activation::MxuF16G64Act::new(
        norm_half.clone(),
        norm_scales.clone(),
        shape.tokens,
        cols,
    )?;
    encode_hc_inject_scale_add_rmsnorm_f16_g64(
        encoder,
        shape,
        hyper_in,
        branch,
        inject_w,
        norm_weight,
        hyper_out,
        norm_out,
        norm_half,
        norm_scales,
    )?;
    Ok(dst)
}

#[allow(clippy::too_many_arguments)]
fn encode_hc_inject_scale_add_rmsnorm_f16_inner(
    encoder: &Encoder<'_>,
    shape: HcInjectRmsNormShape,
    hyper_in: &Buffer,
    branch: &Buffer,
    inject_w: &Buffer,
    norm_weight: &Buffer,
    hyper_out: &Buffer,
    norm_out: &Buffer,
    norm_half: &Buffer,
    write_norm_f32: bool,
) -> Result<(), GpuError> {
    if !shape.hidden_size.is_multiple_of(64) || shape.hidden_size > 2048 {
        return Err(GpuError::Encode(
            "hc_inject_scale_add_rmsnorm_f16 requires 64-aligned hidden_size <= 2048".to_owned(),
        ));
    }
    for (label, b) in [
        ("hyper_in", hyper_in),
        ("branch", branch),
        ("norm_weight", norm_weight),
        ("hyper_out", hyper_out),
        ("norm_out", norm_out),
        ("norm_half", norm_half),
    ] {
        if !b.span.start().is_multiple_of(16) {
            return Err(GpuError::Encode(format!(
                "hc_inject_scale_add_rmsnorm_f16 requires 16-byte aligned {label}"
            )));
        }
    }
    let total_cols = shape.num_streams * shape.hidden_size;
    let stream_bytes = shape.tokens * total_cols * size_of::<f32>();
    check_min_bytes(hyper_in, stream_bytes, "hc_inject_rmsnorm_raw_f16.hyper_in")?;
    check_min_bytes(
        branch,
        shape.tokens * shape.hidden_size * size_of::<f32>(),
        "hc_inject_rmsnorm_raw_f16.branch",
    )?;
    check_min_bytes(
        inject_w,
        shape.tokens * shape.num_streams * size_of::<f32>(),
        "hc_inject_rmsnorm_raw_f16.inject_w",
    )?;
    check_min_bytes(
        norm_weight,
        total_cols * size_of::<f32>(),
        "hc_inject_rmsnorm_raw_f16.norm_weight",
    )?;
    check_min_bytes(
        hyper_out,
        stream_bytes,
        "hc_inject_rmsnorm_raw_f16.hyper_out",
    )?;
    if write_norm_f32 {
        check_min_bytes(norm_out, stream_bytes, "hc_inject_rmsnorm_raw_f16.norm_out")?;
    }
    check_min_bytes(
        norm_half,
        shape.tokens * total_cols * size_of::<u16>(),
        "hc_inject_rmsnorm_raw_f16.norm_half",
    )?;

    let storage_rows_word =
        (shape.tokens as u32) | if write_norm_f32 { 0u32 } else { 0x8000_0000u32 };
    let params = HcInjectRmsNormF16Params {
        tokens: shape.tokens as u32,
        num_streams: shape.num_streams as u32,
        hidden_size: shape.hidden_size as u32,
        storage_rows: storage_rows_word,
        eps: shape.eps,
    };
    encoder.bind(0, hyper_in);
    encoder.bind(1, branch);
    encoder.bind(2, inject_w);
    encoder.bind(3, norm_weight);
    encoder.bind(4, hyper_out);
    encoder.bind(5, norm_out);
    encoder.bind(6, norm_half);
    encoder.set_bytes(7, params.as_bytes());
    encoder.dispatch_threadgroups(
        HC_INJECT_SCALE_ADD_RMSNORM_F16_KERNEL,
        shape.tokens * shape.num_streams,
        1,
        256,
    )
}

/// Like [`encode_hc_inject_scale_add_rmsnorm_f16_g64`], writing contiguous row-major
/// raw FP16 (`half4`) into `norm_half` for non-MXU TensorOps consumers.
#[allow(clippy::too_many_arguments)]
pub fn encode_hc_inject_scale_add_rmsnorm_f16(
    encoder: &Encoder<'_>,
    shape: HcInjectRmsNormShape,
    hyper_in: &Buffer,
    branch: &Buffer,
    inject_w: &Buffer,
    norm_weight: &Buffer,
    hyper_out: &Buffer,
    norm_out: &Buffer,
    norm_half: &Buffer,
) -> Result<(), GpuError> {
    encode_hc_inject_scale_add_rmsnorm_f16_inner(
        encoder,
        shape,
        hyper_in,
        branch,
        inject_w,
        norm_weight,
        hyper_out,
        norm_out,
        norm_half,
        true,
    )
}

/// Typed [`super::activation::RawF16Act`] wrapper around [`encode_hc_inject_scale_add_rmsnorm_f16`],
/// returning an unpadded `RawF16Act` (`zero_padded_rows = shape.tokens`).
#[allow(clippy::too_many_arguments)]
pub fn encode_hc_inject_scale_add_rmsnorm_f16_into(
    encoder: &Encoder<'_>,
    shape: HcInjectRmsNormShape,
    hyper_in: &Buffer,
    branch: &Buffer,
    inject_w: &Buffer,
    norm_weight: &Buffer,
    hyper_out: &Buffer,
    norm_out: &Buffer,
    norm_half: &Buffer,
) -> Result<super::activation::RawF16Act, GpuError> {
    let cols = shape
        .num_streams
        .checked_mul(shape.hidden_size)
        .ok_or_else(|| GpuError::Encode("hc_inject_rmsnorm_f16 cols overflow".into()))?;
    let dst = super::activation::RawF16Act::unpadded(norm_half.clone(), shape.tokens, cols)?;
    encode_hc_inject_scale_add_rmsnorm_f16_inner(
        encoder,
        shape,
        hyper_in,
        branch,
        inject_w,
        norm_weight,
        hyper_out,
        norm_out,
        norm_half,
        true,
    )?;
    Ok(dst)
}

/// Like [`encode_hc_inject_scale_add_rmsnorm_f16_into`], but skips writing unused FP32 `norm_out`
/// when downstream planar `Q8` `_r8` HC kernels consume `norm_half` directly.
#[allow(clippy::too_many_arguments)]
pub fn encode_hc_inject_scale_add_rmsnorm_f16_only_into(
    encoder: &Encoder<'_>,
    shape: HcInjectRmsNormShape,
    hyper_in: &Buffer,
    branch: &Buffer,
    inject_w: &Buffer,
    norm_weight: &Buffer,
    hyper_out: &Buffer,
    norm_out: &Buffer,
    norm_half: &Buffer,
) -> Result<super::activation::RawF16Act, GpuError> {
    let cols = shape
        .num_streams
        .checked_mul(shape.hidden_size)
        .ok_or_else(|| GpuError::Encode("hc_inject_rmsnorm_f16 cols overflow".into()))?;
    let dst = super::activation::RawF16Act::unpadded(norm_half.clone(), shape.tokens, cols)?;
    encode_hc_inject_scale_add_rmsnorm_f16_inner(
        encoder,
        shape,
        hyper_in,
        branch,
        inject_w,
        norm_weight,
        hyper_out,
        norm_out,
        norm_half,
        false,
    )?;
    Ok(dst)
}

metal_params! {
    #[allow(dead_code)]
    struct HcSplitSiluInjectF16Params {
        tokens: u32,
        lowrank: u32,
        num_streams: u32,
        src_stride: u32,
        storage_rows: u32,
        inv_scale: f32,
        k_splits: u32,
    }
}

/// Encode fused folded HC `[tokens, lowrank + num_streams]` SiLU down-scale ->
/// MXU `(down_half, down_scales)` + optional `2 * sigmoid` `inject_out` (`num_streams == 0` skips inject).
#[allow(clippy::too_many_arguments)]
pub fn encode_hc_split_silu_inject_to_f16_g64(
    encoder: &Encoder<'_>,
    tokens: usize,
    lowrank: usize,
    num_streams: usize,
    src_stride: usize,
    inv_scale: f32,
    src: &Buffer,
    down_half: &Buffer,
    down_scales: &Buffer,
    inject_out: Option<&Buffer>,
) -> Result<(), GpuError> {
    encode_hc_split_silu_inject_to_f16_g64_splitk(
        encoder,
        tokens,
        lowrank,
        num_streams,
        src_stride,
        1,
        inv_scale,
        src,
        down_half,
        down_scales,
        inject_out,
    )
}

/// Like [`encode_hc_split_silu_inject_to_f16_g64`], reducing `k_splits` (`1..=8`)
/// cross-threadgroup Split-K partial slabs `[k_splits, tokens, src_stride]` in registers.
#[allow(clippy::too_many_arguments)]
pub fn encode_hc_split_silu_inject_to_f16_g64_splitk(
    encoder: &Encoder<'_>,
    tokens: usize,
    lowrank: usize,
    num_streams: usize,
    src_stride: usize,
    k_splits: usize,
    inv_scale: f32,
    src: &Buffer,
    down_half: &Buffer,
    down_scales: &Buffer,
    inject_out: Option<&Buffer>,
) -> Result<(), GpuError> {
    if tokens == 0
        || lowrank == 0
        || !lowrank.is_multiple_of(64)
        || num_streams > 16
        || src_stride < lowrank + num_streams
        || k_splits == 0
        || k_splits > 8
        || !inv_scale.is_finite()
    {
        return Err(GpuError::Encode(
            "hc_split_silu_inject_to_f16_g64 invalid shape".to_owned(),
        ));
    }
    if !down_half.span.start().is_multiple_of(16) || !down_scales.span.start().is_multiple_of(16) {
        return Err(GpuError::Encode(
            "hc_split_silu_inject_to_f16_g64 requires 16-byte aligned output buffers".to_owned(),
        ));
    }
    if num_streams > 0 && inject_out.is_none() {
        return Err(GpuError::Encode(
            "hc_split_silu_inject_to_f16_g64 requires inject_out when num_streams > 0".to_owned(),
        ));
    }
    let storage_rows = super::w4a8_storage_rows(tokens);
    let src_elems = if k_splits == 1 {
        (tokens - 1) * src_stride + lowrank + num_streams
    } else {
        (k_splits - 1) * tokens * src_stride + (tokens - 1) * src_stride + lowrank + num_streams
    };
    check_min_bytes(src, src_elems * size_of::<f32>(), "hc_split_silu_f16.src")?;
    check_min_bytes(
        down_half,
        tokens * lowrank * size_of::<u16>(),
        "hc_split_silu_f16.down_half",
    )?;
    check_min_bytes(
        down_scales,
        super::w4a8_scales_bytes(tokens, lowrank),
        "hc_split_silu_f16.down_scales",
    )?;
    if let Some(inj) = inject_out {
        check_min_bytes(
            inj,
            tokens * num_streams * size_of::<f32>(),
            "hc_split_silu_f16.inject_out",
        )?;
    }

    let params = HcSplitSiluInjectF16Params {
        tokens: tokens as u32,
        lowrank: lowrank as u32,
        num_streams: num_streams as u32,
        src_stride: src_stride as u32,
        storage_rows: storage_rows as u32,
        inv_scale,
        k_splits: k_splits as u32,
    };
    encoder.bind(0, src);
    encoder.bind(1, down_half);
    encoder.bind(2, down_scales);
    encoder.bind(3, inject_out.unwrap_or(src));
    encoder.set_bytes(4, params.as_bytes());
    encoder.dispatch_threadgroups(
        HC_SPLIT_SILU_INJECT_TO_F16_G64_KERNEL,
        lowrank / 64,
        tokens,
        32,
    )
}

/// Typed [`super::activation::MxuF16G64Act`] wrapper around
/// [`encode_hc_split_silu_inject_to_f16_g64`].
#[allow(clippy::too_many_arguments)]
pub fn encode_hc_split_silu_inject_to_f16_g64_into(
    encoder: &Encoder<'_>,
    tokens: usize,
    lowrank: usize,
    num_streams: usize,
    src_stride: usize,
    inv_scale: f32,
    src: &Buffer,
    down_half: &Buffer,
    down_scales: &Buffer,
    inject_out: Option<&Buffer>,
) -> Result<super::activation::MxuF16G64Act, GpuError> {
    encode_hc_split_silu_inject_to_f16_g64_splitk_into(
        encoder,
        tokens,
        lowrank,
        num_streams,
        src_stride,
        1,
        inv_scale,
        src,
        down_half,
        down_scales,
        inject_out,
    )
}

/// Typed [`super::activation::MxuF16G64Act`] wrapper around
/// [`encode_hc_split_silu_inject_to_f16_g64_splitk`].
#[allow(clippy::too_many_arguments)]
pub fn encode_hc_split_silu_inject_to_f16_g64_splitk_into(
    encoder: &Encoder<'_>,
    tokens: usize,
    lowrank: usize,
    num_streams: usize,
    src_stride: usize,
    k_splits: usize,
    inv_scale: f32,
    src: &Buffer,
    down_half: &Buffer,
    down_scales: &Buffer,
    inject_out: Option<&Buffer>,
) -> Result<super::activation::MxuF16G64Act, GpuError> {
    let dst = super::activation::MxuF16G64Act::new(
        down_half.clone(),
        down_scales.clone(),
        tokens,
        lowrank,
    )?;
    encode_hc_split_silu_inject_to_f16_g64_splitk(
        encoder,
        tokens,
        lowrank,
        num_streams,
        src_stride,
        k_splits,
        inv_scale,
        src,
        down_half,
        down_scales,
        inject_out,
    )?;
    Ok(dst)
}

/// Like [`encode_hc_split_silu_inject_to_f16_g64_splitk`], writing contiguous row-major
/// raw FP16 (`half4`) into `down_half` for non-MXU TensorOps consumers (`hc_up_gated_mix_q8_g64_m16`).
#[allow(clippy::too_many_arguments)]
pub fn encode_hc_split_silu_inject_to_f16_splitk(
    encoder: &Encoder<'_>,
    tokens: usize,
    lowrank: usize,
    num_streams: usize,
    src_stride: usize,
    k_splits: usize,
    inv_scale: f32,
    src: &Buffer,
    down_half: &Buffer,
    inject_out: Option<&Buffer>,
) -> Result<(), GpuError> {
    if tokens == 0
        || lowrank == 0
        || !lowrank.is_multiple_of(64)
        || num_streams > 16
        || src_stride < lowrank + num_streams
        || k_splits == 0
        || k_splits > 8
        || !inv_scale.is_finite()
    {
        return Err(GpuError::Encode(
            "hc_split_silu_inject_to_f16 invalid shape".to_owned(),
        ));
    }
    if !down_half.span.start().is_multiple_of(16) {
        return Err(GpuError::Encode(
            "hc_split_silu_inject_to_f16 requires 16-byte aligned down_half".to_owned(),
        ));
    }
    if num_streams > 0 && inject_out.is_none() {
        return Err(GpuError::Encode(
            "hc_split_silu_inject_to_f16 requires inject_out when num_streams > 0".to_owned(),
        ));
    }
    let src_elems = if k_splits == 1 {
        (tokens - 1) * src_stride + lowrank + num_streams
    } else {
        (k_splits - 1) * tokens * src_stride + (tokens - 1) * src_stride + lowrank + num_streams
    };
    check_min_bytes(
        src,
        src_elems * size_of::<f32>(),
        "hc_split_silu_raw_f16.src",
    )?;
    check_min_bytes(
        down_half,
        tokens * lowrank * size_of::<u16>(),
        "hc_split_silu_raw_f16.down_half",
    )?;
    if let Some(inj) = inject_out {
        check_min_bytes(
            inj,
            tokens * num_streams * size_of::<f32>(),
            "hc_split_silu_raw_f16.inject_out",
        )?;
    }

    let params = HcSplitSiluInjectF16Params {
        tokens: tokens as u32,
        lowrank: lowrank as u32,
        num_streams: num_streams as u32,
        src_stride: src_stride as u32,
        storage_rows: tokens as u32,
        inv_scale,
        k_splits: k_splits as u32,
    };
    encoder.bind(0, src);
    encoder.bind(1, down_half);
    encoder.bind(2, inject_out.unwrap_or(src));
    encoder.set_bytes(3, params.as_bytes());
    encoder.dispatch_threadgroups(HC_SPLIT_SILU_INJECT_TO_F16_KERNEL, lowrank / 64, tokens, 32)
}

/// Typed [`super::activation::RawF16Act`] wrapper around [`encode_hc_split_silu_inject_to_f16_splitk`],
/// returning an unpadded `RawF16Act` (`zero_padded_rows = tokens`, `cols = lowrank`).
#[allow(clippy::too_many_arguments)]
pub fn encode_hc_split_silu_inject_to_f16_splitk_into(
    encoder: &Encoder<'_>,
    tokens: usize,
    lowrank: usize,
    num_streams: usize,
    src_stride: usize,
    k_splits: usize,
    inv_scale: f32,
    src: &Buffer,
    down_half: &Buffer,
    inject_out: Option<&Buffer>,
) -> Result<super::activation::RawF16Act, GpuError> {
    let dst = super::activation::RawF16Act::unpadded(down_half.clone(), tokens, lowrank)?;
    encode_hc_split_silu_inject_to_f16_splitk(
        encoder,
        tokens,
        lowrank,
        num_streams,
        src_stride,
        k_splits,
        inv_scale,
        src,
        down_half,
        inject_out,
    )?;
    Ok(dst)
}

metal_params! {
    #[allow(dead_code)]
    struct HcGatedMixF16Params {
        tokens: u32,
        num_streams: u32,
        hidden_size: u32,
        storage_rows: u32,
        inv_num_streams: f32,
        up_is_bf16: u32,
    }
}

/// Encode fused `hc_gated_mix` -> FP32 `mixed_out` + MXU `(mixed_half, mixed_scales)`
/// (`hidden_size % 64 == 0`).
pub fn encode_hc_gated_mix_to_f16_g64(
    encoder: &Encoder<'_>,
    shape: HcGatedMixShape,
    normed: &Buffer,
    up_gate: &Buffer,
    mixed_out: &Buffer,
    mixed_half: &Buffer,
    mixed_scales: &Buffer,
) -> Result<(), GpuError> {
    if !shape.hidden_size.is_multiple_of(64) {
        return Err(GpuError::Encode(
            "hc_gated_mix_to_f16_g64 requires 64-aligned hidden_size".to_owned(),
        ));
    }
    for (label, b) in [
        ("normed", normed),
        ("up_gate", up_gate),
        ("mixed_out", mixed_out),
        ("mixed_half", mixed_half),
        ("mixed_scales", mixed_scales),
    ] {
        if !b.span.start().is_multiple_of(16) {
            return Err(GpuError::Encode(format!(
                "hc_gated_mix_to_f16_g64 requires 16-byte aligned {label}"
            )));
        }
    }
    let storage_rows = super::w4a8_storage_rows(shape.tokens);
    let in_bytes = shape.tokens * shape.num_streams * shape.hidden_size * size_of::<f32>();
    check_min_bytes(normed, in_bytes, "hc_gated_mix_f16.normed")?;
    check_min_bytes(up_gate, in_bytes, "hc_gated_mix_f16.up_gate")?;
    check_min_bytes(
        mixed_out,
        shape.tokens * shape.hidden_size * size_of::<f32>(),
        "hc_gated_mix_f16.mixed_out",
    )?;
    check_min_bytes(
        mixed_half,
        shape.tokens * shape.hidden_size * size_of::<u16>(),
        "hc_gated_mix_f16.mixed_half",
    )?;
    check_min_bytes(
        mixed_scales,
        super::w4a8_scales_bytes(shape.tokens, shape.hidden_size),
        "hc_gated_mix_f16.mixed_scales",
    )?;

    let inv_streams = 1.0f32 / (shape.num_streams as f32);
    let params = HcGatedMixF16Params {
        tokens: shape.tokens as u32,
        num_streams: shape.num_streams as u32,
        hidden_size: shape.hidden_size as u32,
        storage_rows: storage_rows as u32,
        inv_num_streams: inv_streams,
        up_is_bf16: 0,
    };
    encoder.bind(0, normed);
    encoder.bind(1, up_gate);
    encoder.bind(2, mixed_out);
    encoder.bind(3, mixed_half);
    encoder.bind(4, mixed_scales);
    encoder.set_bytes(5, params.as_bytes());
    encoder.dispatch_threadgroups(
        HC_GATED_MIX_TO_F16_G64_KERNEL,
        (shape.hidden_size / 64).div_ceil(8),
        shape.tokens.div_ceil(4),
        128,
    )
}

/// Typed [`super::activation::MxuF16G64Act`] wrapper around [`encode_hc_gated_mix_to_f16_g64`].
pub fn encode_hc_gated_mix_to_f16_g64_into(
    encoder: &Encoder<'_>,
    shape: HcGatedMixShape,
    normed: &Buffer,
    up_gate: &Buffer,
    mixed_out: &Buffer,
    mixed_half: &Buffer,
    mixed_scales: &Buffer,
) -> Result<super::activation::MxuF16G64Act, GpuError> {
    let dst = super::activation::MxuF16G64Act::new(
        mixed_half.clone(),
        mixed_scales.clone(),
        shape.tokens,
        shape.hidden_size,
    )?;
    encode_hc_gated_mix_to_f16_g64(
        encoder,
        shape,
        normed,
        up_gate,
        mixed_out,
        mixed_half,
        mixed_scales,
    )?;
    Ok(dst)
}

/// Encode fused exact-FP32-input `[num_experts + 1, in_features]` BF16 router + shared-expert
/// scalar gate projection (`simdgroup_matrix<float, 8, 8>` with 4-way intra-TG Split-K) plus
/// optional saturated row-major `FP32 -> FP16` (`[-65504, 65504]`) `x_half_out` conversion.
#[allow(clippy::too_many_arguments)]
pub fn encode_bf16_router_shared_gate_f16x(
    encoder: &Encoder<'_>,
    rows: usize,
    num_experts: usize,
    in_features: usize,
    x: &Buffer,
    router_and_shared_w_bf16: &Buffer,
    router_out: &Buffer,
    shared_gate_out: &Buffer,
    x_half_out: Option<&Buffer>,
) -> Result<(), GpuError> {
    if rows == 0 || num_experts == 0 || in_features == 0 || !in_features.is_multiple_of(4) {
        return Err(GpuError::Encode(
            "bf16_router_shared_gate_f16x_f32 requires non-zero rows/num_experts and 4-aligned in_features"
                .to_owned(),
        ));
    }
    let total_out = num_experts + 1;
    check_min_bytes(
        x,
        rows * in_features * size_of::<f32>(),
        "bf16_router_shared_gate.x",
    )?;
    check_min_bytes(
        router_and_shared_w_bf16,
        total_out * in_features * size_of::<u16>(),
        "bf16_router_shared_gate.w_bf16",
    )?;
    check_min_bytes(
        router_out,
        rows * num_experts * size_of::<f32>(),
        "bf16_router_shared_gate.router_out",
    )?;
    check_min_bytes(
        shared_gate_out,
        rows * size_of::<f32>(),
        "bf16_router_shared_gate.shared_gate_out",
    )?;
    if (2..=16).contains(&rows)
        && in_features.is_multiple_of(64)
        && x.span.start().is_multiple_of(16)
        && router_and_shared_w_bf16.span.start().is_multiple_of(16)
        && encoder
            .device()
            .max_threads_per_threadgroup(BF16_ROUTER_SHARED_GATE_MMA_F32_KERNEL)
            .is_some_and(|t| t >= 256)
    {
        let (flags, xh_buf, xh_tiles) = if let Some(xh) = x_half_out {
            check_min_bytes(
                xh,
                rows * in_features * size_of::<u16>(),
                "bf16_router_shared_gate.x_half_out",
            )?;
            let tiles = (rows * in_features).div_ceil(4).div_ceil(256);
            (1u32, xh, tiles)
        } else {
            (0u32, router_out, 0usize)
        };
        let col_tiles = total_out.div_ceil(8);
        encoder.bind(0, x);
        encoder.bind(1, router_and_shared_w_bf16);
        encoder.bind(2, router_out);
        encoder.bind(3, shared_gate_out);
        encoder.bind(4, xh_buf);
        encoder.set_u32x4(
            5,
            [rows as u32, num_experts as u32, in_features as u32, flags],
        );
        return encoder.dispatch_threadgroups(
            BF16_ROUTER_SHARED_GATE_MMA_F32_KERNEL,
            col_tiles + xh_tiles,
            1,
            256,
        );
    }
    if rows <= 32 && in_features.is_multiple_of(8) {
        if let Some(max_threads) = encoder
            .device()
            .max_threads_per_threadgroup(BF16_ROUTER_SHARED_GATE_F16X_R16_KERNEL)
        {
            let use_256 = max_threads >= 256;
            if use_256 || rows <= 16 {
                let threads = if use_256 { 256usize } else { 128usize };
                let cols_per_tg = if use_256 { 2usize } else { 4usize };
                let (flags, xh_buf, xh_tiles) = if let Some(xh) = x_half_out {
                    check_min_bytes(
                        xh,
                        rows * in_features * size_of::<u16>(),
                        "bf16_router_shared_gate.x_half_out",
                    )?;
                    let tiles = (rows * in_features).div_ceil(4).div_ceil(threads);
                    (1u32, xh, tiles)
                } else {
                    (0u32, router_out, 0usize)
                };
                let col_tiles = total_out.div_ceil(cols_per_tg);
                encoder.bind(0, x);
                encoder.bind(1, router_and_shared_w_bf16);
                encoder.bind(2, router_out);
                encoder.bind(3, shared_gate_out);
                encoder.bind(4, xh_buf);
                encoder.set_u32x4(
                    5,
                    [rows as u32, num_experts as u32, in_features as u32, flags],
                );
                return encoder.dispatch_threadgroups(
                    BF16_ROUTER_SHARED_GATE_F16X_R16_KERNEL,
                    col_tiles + xh_tiles,
                    1,
                    threads,
                );
            }
        }
    }

    let (flags, xh_buf, xh_tiles) = if let Some(xh) = x_half_out {
        check_min_bytes(
            xh,
            rows * in_features * size_of::<u16>(),
            "bf16_router_shared_gate.x_half_out",
        )?;
        let tiles_per_row8 = (8 * in_features / 4).div_ceil(128);
        (1u32, xh, tiles_per_row8)
    } else {
        (0u32, router_out, 0usize)
    };
    let col_tiles = total_out.div_ceil(8);
    let row_tiles = rows.div_ceil(8);
    encoder.bind(0, x);
    encoder.bind(1, router_and_shared_w_bf16);
    encoder.bind(2, router_out);
    encoder.bind(3, shared_gate_out);
    encoder.bind(4, xh_buf);
    encoder.set_u32x4(
        5,
        [rows as u32, num_experts as u32, in_features as u32, flags],
    );
    encoder.dispatch_threadgroups(
        BF16_ROUTER_SHARED_GATE_F16X_KERNEL,
        col_tiles + xh_tiles,
        row_tiles,
        128,
    )
}

/// Typed [`super::activation::RawF16Act`] wrapper around
/// [`encode_bf16_router_shared_gate_f16x`], returning `Option<RawF16Act>` (`zero_padded_rows = rows`)
/// when `x_half_out` is supplied.
#[allow(clippy::too_many_arguments)]
pub fn encode_bf16_router_shared_gate_f16x_into(
    encoder: &Encoder<'_>,
    rows: usize,
    num_experts: usize,
    in_features: usize,
    x: &Buffer,
    router_and_shared_w_bf16: &Buffer,
    router_out: &Buffer,
    shared_gate_out: &Buffer,
    x_half_out: Option<&Buffer>,
) -> Result<Option<super::activation::RawF16Act>, GpuError> {
    let dst = x_half_out
        .map(|xh| super::activation::RawF16Act::unpadded(xh.clone(), rows, in_features))
        .transpose()?;
    encode_bf16_router_shared_gate_f16x(
        encoder,
        rows,
        num_experts,
        in_features,
        x,
        router_and_shared_w_bf16,
        router_out,
        shared_gate_out,
        x_half_out,
    )?;
    Ok(dst)
}

/// Per-lane slice metadata for [`encode_qsa_multirow_prep_bf16_batched4_f32`].
#[derive(Clone, Copy)]
pub struct QsaMultirowLaneArg<'a> {
    pub row_offset: usize,
    pub rows: usize,
    pub old_len: usize,
    pub positions_buf: &'a Buffer,
    pub k_cache: &'a Buffer,
    pub v_cache: &'a Buffer,
    pub idx_raw_cache: &'a Buffer,
}

metal_params! {
    #[allow(dead_code)]
    struct QsaMultirowPrepBf16Batched4Params {
        num_lanes: u32,
        max_lane_rows: u32,
        num_q_heads: u32,
        num_kv_heads: u32,
        head_dim: u32,
        rotary_dim: u32,
        idx_head_dim: u32,
        theta_base: f32,
        row_offsets: [u32; MAX_QSA_BATCHED_DECODE_LANES],
        rows: [u32; MAX_QSA_BATCHED_DECODE_LANES],
        old_lens: [u32; MAX_QSA_BATCHED_DECODE_LANES],
        idx_bf16: u32,
    }
}

/// Encode up to 4 concurrent multi-row (`rows >= 1`) `KvFormat::Bf16` QSA prep lanes
/// (`mrope_q` + `mrope_k -> bf16` + `v -> bf16` + `idx_k` FP32 copy) in one 2D dispatch.
#[allow(clippy::too_many_arguments)]
pub fn encode_qsa_multirow_prep_bf16_batched4_f32(
    encoder: &Encoder<'_>,
    shape: QsaDecodePrepShape,
    lanes: &[QsaMultirowLaneArg<'_>],
    total_rows: usize,
    q_normed: &Buffer,
    k_normed: &Buffer,
    v_raw: &Buffer,
    idx_k_raw: &Buffer,
    selector: &Buffer,
    q_rot: &Buffer,
) -> Result<(), GpuError> {
    encode_qsa_multirow_prep_bf16_batched4_with_idx_format(
        encoder, shape, lanes, total_rows, q_normed, k_normed, v_raw, idx_k_raw, selector, q_rot,
        false,
    )
}

/// Like [`encode_qsa_multirow_prep_bf16_batched4_f32`], optionally storing raw
/// indexer keys in BF16 (`idx_bf16 = true`, 2 B/elem) instead of FP32 (`4 B/elem`).
#[allow(clippy::too_many_arguments)]
pub fn encode_qsa_multirow_prep_bf16_batched4_with_idx_format(
    encoder: &Encoder<'_>,
    shape: QsaDecodePrepShape,
    lanes: &[QsaMultirowLaneArg<'_>],
    total_rows: usize,
    q_normed: &Buffer,
    k_normed: &Buffer,
    v_raw: &Buffer,
    idx_k_raw: &Buffer,
    selector: &Buffer,
    q_rot: &Buffer,
    idx_bf16: bool,
) -> Result<(), GpuError> {
    let num_lanes = lanes.len();
    if num_lanes == 0 || num_lanes > MAX_QSA_BATCHED_DECODE_LANES || total_rows == 0 {
        return Err(GpuError::Encode(
            "qsa_multirow_prep_bf16_batched4_f32 requires 1..=4 lanes and non-zero total_rows"
                .to_owned(),
        ));
    }
    if !v_raw.span.start().is_multiple_of(16) || !idx_k_raw.span.start().is_multiple_of(16) {
        return Err(GpuError::Encode(
            "qsa_multirow_prep_bf16_batched4_f32 requires 16-byte aligned v_raw and idx_k_raw"
                .to_owned(),
        ));
    }

    let q_dim = shape.num_q_heads * shape.head_dim;
    let kv_dim = shape.num_kv_heads * shape.head_dim;
    check_min_bytes(
        q_normed,
        total_rows * q_dim * size_of::<f32>(),
        "qsa_multirow_prep.q_normed",
    )?;
    check_min_bytes(
        q_rot,
        total_rows * q_dim * size_of::<f32>(),
        "qsa_multirow_prep.q_rot",
    )?;
    check_min_bytes(
        k_normed,
        total_rows * kv_dim * size_of::<f32>(),
        "qsa_multirow_prep.k_normed",
    )?;
    check_min_bytes(
        v_raw,
        total_rows * kv_dim * size_of::<f32>(),
        "qsa_multirow_prep.v_raw",
    )?;
    check_min_bytes(
        idx_k_raw,
        total_rows * shape.idx_head_dim * size_of::<f32>(),
        "qsa_multirow_prep.idx_k_raw",
    )?;
    check_min_bytes(selector, shape.rotary_dim / 2, "qsa_multirow_prep.selector")?;

    let idx_elem_bytes = if idx_bf16 {
        size_of::<u16>()
    } else {
        size_of::<f32>()
    };
    let idx_align = if idx_bf16 { 8 } else { 16 };
    let mut max_lane_rows = 0usize;
    for (i, lane) in lanes.iter().enumerate() {
        if lane.rows == 0 || lane.row_offset.saturating_add(lane.rows) > total_rows {
            return Err(GpuError::Encode(
                "qsa_multirow_prep_bf16_batched4_f32 lane rows out of range".to_owned(),
            ));
        }
        for prev in &lanes[..i] {
            let a0 = prev.row_offset;
            let a1 = prev.row_offset + prev.rows;
            let b0 = lane.row_offset;
            let b1 = lane.row_offset + lane.rows;
            if a0 < b1 && b0 < a1 {
                return Err(GpuError::Encode(
                    "qsa_multirow_prep_bf16_batched4_f32 requires non-overlapping lane row slices"
                        .to_owned(),
                ));
            }
        }
        if !lane.v_cache.span.start().is_multiple_of(8)
            || !lane.idx_raw_cache.span.start().is_multiple_of(idx_align)
        {
            return Err(GpuError::Encode(
                "qsa_multirow_prep_bf16_batched4_f32 requires aligned v_cache and idx_raw_cache"
                    .to_owned(),
            ));
        }
        let end_pos = lane.old_len.saturating_add(lane.rows);
        check_min_bytes(
            lane.positions_buf,
            end_pos * 3 * size_of::<i32>(),
            "qsa_multirow_prep.positions_buf",
        )?;
        let kv_bytes = end_pos * kv_dim * size_of::<u16>();
        check_min_bytes(lane.k_cache, kv_bytes, "qsa_multirow_prep.k_cache")?;
        check_min_bytes(lane.v_cache, kv_bytes, "qsa_multirow_prep.v_cache")?;
        check_min_bytes(
            lane.idx_raw_cache,
            end_pos * shape.idx_head_dim * idx_elem_bytes,
            "qsa_multirow_prep.idx_raw_cache",
        )?;
        max_lane_rows = max_lane_rows.max(lane.rows);
    }

    let mut row_offsets = [0u32; MAX_QSA_BATCHED_DECODE_LANES];
    let mut lane_rows = [0u32; MAX_QSA_BATCHED_DECODE_LANES];
    let mut old_lens = [0u32; MAX_QSA_BATCHED_DECODE_LANES];
    for slot in 0..MAX_QSA_BATCHED_DECODE_LANES {
        let l = lanes.get(slot).copied().unwrap_or(lanes[0]);
        row_offsets[slot] = l.row_offset as u32;
        lane_rows[slot] = l.rows as u32;
        old_lens[slot] = l.old_len as u32;
    }
    let params = QsaMultirowPrepBf16Batched4Params {
        num_lanes: num_lanes as u32,
        max_lane_rows: max_lane_rows as u32,
        num_q_heads: shape.num_q_heads as u32,
        num_kv_heads: shape.num_kv_heads as u32,
        head_dim: shape.head_dim as u32,
        rotary_dim: shape.rotary_dim as u32,
        idx_head_dim: shape.idx_head_dim as u32,
        theta_base: shape.theta_base,
        row_offsets,
        rows: lane_rows,
        old_lens,
        idx_bf16: u32::from(idx_bf16),
    };

    encoder.bind(0, q_normed);
    encoder.bind(1, k_normed);
    encoder.bind(2, v_raw);
    encoder.bind(3, idx_k_raw);
    encoder.bind(4, selector);
    encoder.bind(5, q_rot);
    for slot in 0..MAX_QSA_BATCHED_DECODE_LANES {
        let l = lanes.get(slot).copied().unwrap_or(lanes[0]);
        encoder.bind(6 + slot, l.positions_buf);
        encoder.bind(10 + slot, l.k_cache);
        encoder.bind(14 + slot, l.v_cache);
        encoder.bind(18 + slot, l.idx_raw_cache);
    }
    encoder.set_bytes(22, params.as_bytes());

    let per_head = (shape.rotary_dim / 2) + (shape.head_dim - shape.rotary_dim);
    let total_work = shape.num_q_heads * per_head
        + shape.num_kv_heads * per_head
        + (kv_dim / 4)
        + (shape.idx_head_dim / 4);
    encoder.dispatch_threadgroups(
        QSA_MULTIROW_PREP_BF16_BATCHED4_KERNEL,
        total_work.div_ceil(128),
        num_lanes * max_lane_rows,
        128,
    )
}

metal_params! {
    #[allow(dead_code)]
    struct QsaMultirowPrepInt8Batched4Params {
        num_lanes: u32,
        max_lane_rows: u32,
        num_q_heads: u32,
        num_kv_heads: u32,
        head_dim: u32,
        rotary_dim: u32,
        idx_head_dim: u32,
        kv_row_bytes: u32,
        kv_scales_offset: u32,
        theta_base: f32,
        /// Per-lane `[row_offset, rows, old_len]` tuples.
        lane_triples: [[u32; 3]; MAX_QSA_BATCHED_DECODE_LANES],
        idx_bf16: u32,
    }
}

/// Encode up to 4 concurrent multi-row (`rows >= 1`) `KvFormat::Int8` QSA prep lanes
/// (`mrope_q` + `mrope_k -> block-32 INT8` + `v -> block-32 INT8` + `idx_k` FP32 copy) in one 2D dispatch.
#[allow(clippy::too_many_arguments)]
pub fn encode_qsa_multirow_prep_int8_batched4_f32(
    encoder: &Encoder<'_>,
    shape: QsaDecodePrepShape,
    kv_row_bytes: usize,
    kv_scales_offset: usize,
    lanes: &[QsaMultirowLaneArg<'_>],
    total_rows: usize,
    q_normed: &Buffer,
    k_normed: &Buffer,
    v_raw: &Buffer,
    idx_k_raw: &Buffer,
    selector: &Buffer,
    q_rot: &Buffer,
) -> Result<(), GpuError> {
    encode_qsa_multirow_prep_int8_batched4_with_idx_format(
        encoder,
        shape,
        kv_row_bytes,
        kv_scales_offset,
        lanes,
        total_rows,
        q_normed,
        k_normed,
        v_raw,
        idx_k_raw,
        selector,
        q_rot,
        false,
    )
}

/// Like [`encode_qsa_multirow_prep_int8_batched4_f32`], optionally storing raw
/// indexer keys in BF16 (`idx_bf16 = true`, 2 B/elem) instead of FP32 (`4 B/elem`).
#[allow(clippy::too_many_arguments)]
pub fn encode_qsa_multirow_prep_int8_batched4_with_idx_format(
    encoder: &Encoder<'_>,
    shape: QsaDecodePrepShape,
    kv_row_bytes: usize,
    kv_scales_offset: usize,
    lanes: &[QsaMultirowLaneArg<'_>],
    total_rows: usize,
    q_normed: &Buffer,
    k_normed: &Buffer,
    v_raw: &Buffer,
    idx_k_raw: &Buffer,
    selector: &Buffer,
    q_rot: &Buffer,
    idx_bf16: bool,
) -> Result<(), GpuError> {
    let num_lanes = lanes.len();
    if num_lanes == 0 || num_lanes > MAX_QSA_BATCHED_DECODE_LANES || total_rows == 0 {
        return Err(GpuError::Encode(
            "qsa_multirow_prep_int8_batched4_f32 requires 1..=4 lanes and non-zero total_rows"
                .to_owned(),
        ));
    }
    let q_dim = shape.num_q_heads * shape.head_dim;
    let kv_dim = shape.num_kv_heads * shape.head_dim;
    if !shape.head_dim.is_multiple_of(32) || !shape.idx_head_dim.is_multiple_of(4) {
        return Err(GpuError::Encode(
            "qsa_multirow_prep_int8_batched4_f32 requires head_dim % 32 == 0 and idx_head_dim % 4 == 0"
                .to_owned(),
        ));
    }
    let min_row_bytes = kv_scales_offset + (kv_dim / 32) * size_of::<u16>();
    if kv_scales_offset < kv_dim
        || !kv_scales_offset.is_multiple_of(2)
        || kv_row_bytes < min_row_bytes
        || !kv_row_bytes.is_multiple_of(2)
    {
        return Err(GpuError::Encode(format!(
            "qsa_multirow_prep_int8_batched4_f32 invalid Int8 KV layout (row_bytes={kv_row_bytes}, scales_offset={kv_scales_offset}, kv_dim={kv_dim})"
        )));
    }
    if !idx_k_raw.span.start().is_multiple_of(16) {
        return Err(GpuError::Encode(
            "qsa_multirow_prep_int8_batched4_f32 requires 16-byte aligned idx_k_raw".to_owned(),
        ));
    }

    check_min_bytes(
        q_normed,
        total_rows * q_dim * size_of::<f32>(),
        "qsa_multirow_prep_int8.q_normed",
    )?;
    check_min_bytes(
        q_rot,
        total_rows * q_dim * size_of::<f32>(),
        "qsa_multirow_prep_int8.q_rot",
    )?;
    check_min_bytes(
        k_normed,
        total_rows * kv_dim * size_of::<f32>(),
        "qsa_multirow_prep_int8.k_normed",
    )?;
    check_min_bytes(
        v_raw,
        total_rows * kv_dim * size_of::<f32>(),
        "qsa_multirow_prep_int8.v_raw",
    )?;
    check_min_bytes(
        idx_k_raw,
        total_rows * shape.idx_head_dim * size_of::<f32>(),
        "qsa_multirow_prep_int8.idx_k_raw",
    )?;
    check_min_bytes(
        selector,
        shape.rotary_dim / 2,
        "qsa_multirow_prep_int8.selector",
    )?;

    let idx_elem_bytes = if idx_bf16 {
        size_of::<u16>()
    } else {
        size_of::<f32>()
    };
    let idx_align = if idx_bf16 { 8 } else { 16 };
    let mut max_lane_rows = 0usize;
    for (i, lane) in lanes.iter().enumerate() {
        if lane.rows == 0 || lane.row_offset.saturating_add(lane.rows) > total_rows {
            return Err(GpuError::Encode(
                "qsa_multirow_prep_int8_batched4_f32 lane rows out of range".to_owned(),
            ));
        }
        for prev in &lanes[..i] {
            let a0 = prev.row_offset;
            let a1 = prev.row_offset + prev.rows;
            let b0 = lane.row_offset;
            let b1 = lane.row_offset + lane.rows;
            if a0 < b1 && b0 < a1 {
                return Err(GpuError::Encode(
                    "qsa_multirow_prep_int8_batched4_f32 requires non-overlapping lane row slices"
                        .to_owned(),
                ));
            }
        }
        if !lane.k_cache.span.start().is_multiple_of(2)
            || !lane.v_cache.span.start().is_multiple_of(2)
            || !lane.idx_raw_cache.span.start().is_multiple_of(idx_align)
        {
            return Err(GpuError::Encode(
                "qsa_multirow_prep_int8_batched4_f32 requires aligned k_cache, v_cache, and idx_raw_cache"
                    .to_owned(),
            ));
        }
        let end_pos = lane.old_len.saturating_add(lane.rows);
        check_min_bytes(
            lane.positions_buf,
            end_pos * 3 * size_of::<i32>(),
            "qsa_multirow_prep_int8.positions_buf",
        )?;
        let kv_bytes = end_pos * kv_row_bytes;
        check_min_bytes(lane.k_cache, kv_bytes, "qsa_multirow_prep_int8.k_cache")?;
        check_min_bytes(lane.v_cache, kv_bytes, "qsa_multirow_prep_int8.v_cache")?;
        check_min_bytes(
            lane.idx_raw_cache,
            end_pos * shape.idx_head_dim * idx_elem_bytes,
            "qsa_multirow_prep_int8.idx_raw_cache",
        )?;
        max_lane_rows = max_lane_rows.max(lane.rows);
    }

    let mut lane_triples = [[0u32; 3]; MAX_QSA_BATCHED_DECODE_LANES];
    for (slot, dst) in lane_triples.iter_mut().enumerate() {
        let l = lanes.get(slot).copied().unwrap_or(lanes[0]);
        *dst = [l.row_offset as u32, l.rows as u32, l.old_len as u32];
    }
    let params = QsaMultirowPrepInt8Batched4Params {
        num_lanes: num_lanes as u32,
        max_lane_rows: max_lane_rows as u32,
        num_q_heads: shape.num_q_heads as u32,
        num_kv_heads: shape.num_kv_heads as u32,
        head_dim: shape.head_dim as u32,
        rotary_dim: shape.rotary_dim as u32,
        idx_head_dim: shape.idx_head_dim as u32,
        kv_row_bytes: kv_row_bytes as u32,
        kv_scales_offset: kv_scales_offset as u32,
        theta_base: shape.theta_base,
        lane_triples,
        idx_bf16: u32::from(idx_bf16),
    };

    encoder.bind(0, q_normed);
    encoder.bind(1, k_normed);
    encoder.bind(2, v_raw);
    encoder.bind(3, idx_k_raw);
    encoder.bind(4, selector);
    encoder.bind(5, q_rot);
    for slot in 0..MAX_QSA_BATCHED_DECODE_LANES {
        let l = lanes.get(slot).copied().unwrap_or(lanes[0]);
        encoder.bind(6 + slot, l.positions_buf);
        encoder.bind(10 + slot, l.k_cache);
        encoder.bind(14 + slot, l.v_cache);
        encoder.bind(18 + slot, l.idx_raw_cache);
    }
    encoder.set_bytes(22, params.as_bytes());

    let per_head = (shape.rotary_dim / 2) + (shape.head_dim - shape.rotary_dim);
    let q_tgs = (shape.num_q_heads * per_head).div_ceil(128);
    let kv_tgs = (kv_dim / 32).div_ceil(4);
    let idx_tgs = (shape.idx_head_dim / 4).div_ceil(128);
    let total_tgs = q_tgs + 2 * kv_tgs + idx_tgs;
    encoder.dispatch_threadgroups(
        QSA_MULTIROW_PREP_INT8_BATCHED4_KERNEL,
        total_tgs,
        num_lanes * max_lane_rows,
        128,
    )
}

/// Per-lane slice metadata for [`encode_gdn_deferred_prep_bf16_batched8`] and
/// [`encode_gdn_step_deferred_batched8`].
#[derive(Clone, Copy)]
pub struct GdnDeferredLaneArg<'a> {
    pub row_offset: usize,
    pub tokens: usize,
    pub pending_tokens: usize,
    pub cap_rows: usize,
    pub cur_slot: usize,
    pub conv_state: &'a Buffer,
    pub recurrent_state: &'a Buffer,
    pub pending_slab: &'a Buffer,
}

/// Byte size of one contiguous ping-pong `pending_slab` buffer (`2` slots of `[qkv, conv, g, beta]`)
/// consumed by [`encode_gdn_deferred_prep_bf16_batched8`] and [`encode_gdn_step_deferred_batched8`].
pub const fn gdn_deferred_slab_bytes(cap_rows: usize, conv_dim: usize, v_heads: usize) -> usize {
    2 * cap_rows * (2 * conv_dim + 2 * v_heads) * size_of::<f32>()
}

metal_params! {
    #[allow(dead_code)]
    struct GdnDeferredPrepBatched8Params {
        num_lanes: u32,
        conv_dim: u32,
        z_cols: u32,
        v_heads: u32,
        k_heads: u32,
        cur_slot_mask: u32,
        lane_pack: [u32; MAX_GDN_BATCHED_DECODE_LANES],
        cap_rows: [u32; MAX_GDN_BATCHED_DECODE_LANES],
    }
}

/// Encode up to 8 concurrent speculative-verify GDN deferred prep lanes (`tokens <= 16`)
/// over per-lane contiguous ping-pong slabs in one 2D dispatch.
#[allow(clippy::too_many_arguments)]
pub fn encode_gdn_deferred_prep_bf16_batched8(
    encoder: &Encoder<'_>,
    lanes: &[GdnDeferredLaneArg<'_>],
    total_rows: usize,
    conv_dim: usize,
    z_cols: usize,
    v_heads: usize,
    k_heads: usize,
    k_head_dim: usize,
    qzba_bf16: &Buffer,
    conv_weight_bf16: &Buffer,
    a_log: &Buffer,
    dt_bias: &Buffer,
) -> Result<(), GpuError> {
    let num_lanes = lanes.len();
    if num_lanes == 0
        || num_lanes > MAX_GDN_BATCHED_DECODE_LANES
        || conv_dim == 0
        || !conv_dim.is_multiple_of(4)
        || v_heads == 0
        || (k_heads > 0 && (k_head_dim != 128 || 2 * k_heads * k_head_dim > conv_dim))
    {
        return Err(GpuError::Encode(
            "gdn_deferred_prep_bf16_batched8_f32 invalid shape or lane count".to_owned(),
        ));
    }
    let row_stride = conv_dim + z_cols + 2 * v_heads;
    if total_rows > 0 {
        check_min_bytes(
            qzba_bf16,
            total_rows * row_stride * size_of::<u16>(),
            "gdn_deferred_prep_b8.qzba_bf16",
        )?;
    }
    check_min_bytes(
        conv_weight_bf16,
        conv_dim * 4 * size_of::<u16>(),
        "gdn_deferred_prep_b8.conv_weight",
    )?;
    check_min_bytes(
        a_log,
        v_heads * size_of::<f32>(),
        "gdn_deferred_prep_b8.a_log",
    )?;
    check_min_bytes(
        dt_bias,
        v_heads * size_of::<f32>(),
        "gdn_deferred_prep_b8.dt_bias",
    )?;

    let mut cur_slot_mask = 0u32;

    for (i, l) in lanes.iter().enumerate() {
        if l.tokens > 16
            || l.row_offset > 0xFFFF
            || l.pending_tokens > 0xFF
            || l.cur_slot > 1
            || l.cap_rows < l.tokens.max(l.pending_tokens).max(1)
            || !l.cap_rows.is_multiple_of(4)
            || l.row_offset.saturating_add(l.tokens) > total_rows
        {
            return Err(GpuError::Encode(
                "gdn_deferred_prep_bf16_batched8_f32 invalid lane slice parameters".to_owned(),
            ));
        }
        if !l.conv_state.span.start().is_multiple_of(16)
            || !l.pending_slab.span.start().is_multiple_of(16)
        {
            return Err(GpuError::Encode(
                "gdn_deferred_prep_bf16_batched8_f32 requires 16-byte aligned conv_state and pending_slab"
                    .to_owned(),
            ));
        }
        check_min_bytes(
            l.conv_state,
            3 * conv_dim * size_of::<f32>(),
            "gdn_deferred_prep_b8.conv_state",
        )?;
        check_min_bytes(
            l.pending_slab,
            gdn_deferred_slab_bytes(l.cap_rows, conv_dim, v_heads),
            "gdn_deferred_prep_b8.pending_slab",
        )?;
        if l.cur_slot == 1 {
            cur_slot_mask |= 1u32 << i;
        }
    }
    let mut lane_pack = [0u32; MAX_GDN_BATCHED_DECODE_LANES];
    let mut cap_rows = [0u32; MAX_GDN_BATCHED_DECODE_LANES];
    for slot in 0..MAX_GDN_BATCHED_DECODE_LANES {
        let l = lanes.get(slot).copied().unwrap_or(lanes[0]);
        lane_pack[slot] =
            (l.row_offset as u32) | ((l.tokens as u32) << 16) | ((l.pending_tokens as u32) << 24);
        cap_rows[slot] = l.cap_rows as u32;
    }
    let params = GdnDeferredPrepBatched8Params {
        num_lanes: num_lanes as u32,
        conv_dim: conv_dim as u32,
        z_cols: z_cols as u32,
        v_heads: v_heads as u32,
        k_heads: k_heads as u32,
        cur_slot_mask,
        lane_pack,
        cap_rows,
    };

    encoder.bind(0, qzba_bf16);
    encoder.bind(1, conv_weight_bf16);
    encoder.bind(2, a_log);
    encoder.bind(3, dt_bias);
    for slot in 0..MAX_GDN_BATCHED_DECODE_LANES {
        let l = lanes.get(slot).copied().unwrap_or(lanes[0]);
        encoder.bind(4 + slot, l.conv_state);
        encoder.bind(12 + slot, l.pending_slab);
    }
    encoder.set_bytes(20, params.as_bytes());

    let conv_groups = (conv_dim / 4).div_ceil(128);
    let gate_groups = v_heads.div_ceil(128);
    encoder.dispatch_threadgroups(
        GDN_DEFERRED_PREP_BF16_BATCHED8_KERNEL,
        conv_groups + gate_groups,
        num_lanes,
        128,
    )
}

/// Encode up to 8 concurrent speculative-verify GDN deferred prep lanes (`tokens <= 16`)
/// reading separate contiguous FP32 `qkv`, `a`, `b` buffers directly into per-lane ping-pong
/// `pending_slab` buffers for [`encode_gdn_step_deferred_batched8`].
#[allow(clippy::too_many_arguments)]
pub fn encode_gdn_deferred_prep_f32_batched8(
    encoder: &Encoder<'_>,
    lanes: &[GdnDeferredLaneArg<'_>],
    total_rows: usize,
    conv_dim: usize,
    v_heads: usize,
    k_heads: usize,
    k_head_dim: usize,
    qkv_f32: &Buffer,
    a_f32: &Buffer,
    b_f32: &Buffer,
    conv_weight_bf16: &Buffer,
    a_log: &Buffer,
    dt_bias: &Buffer,
) -> Result<(), GpuError> {
    let num_lanes = lanes.len();
    if num_lanes == 0
        || num_lanes > MAX_GDN_BATCHED_DECODE_LANES
        || conv_dim == 0
        || !conv_dim.is_multiple_of(4)
        || v_heads == 0
        || (k_heads > 0 && (k_head_dim != 128 || 2 * k_heads * k_head_dim > conv_dim))
    {
        return Err(GpuError::Encode(
            "gdn_deferred_prep_f32_batched8_f32 invalid shape or lane count".to_owned(),
        ));
    }
    if !qkv_f32.span.start().is_multiple_of(16) {
        return Err(GpuError::Encode(
            "gdn_deferred_prep_f32_batched8_f32 requires 16-byte aligned qkv_f32".to_owned(),
        ));
    }
    if total_rows > 0 {
        check_min_bytes(
            qkv_f32,
            total_rows * conv_dim * size_of::<f32>(),
            "gdn_deferred_prep_f32_b8.qkv_f32",
        )?;
        check_min_bytes(
            a_f32,
            total_rows * v_heads * size_of::<f32>(),
            "gdn_deferred_prep_f32_b8.a_f32",
        )?;
        check_min_bytes(
            b_f32,
            total_rows * v_heads * size_of::<f32>(),
            "gdn_deferred_prep_f32_b8.b_f32",
        )?;
    }
    check_min_bytes(
        conv_weight_bf16,
        conv_dim * 4 * size_of::<u16>(),
        "gdn_deferred_prep_f32_b8.conv_weight",
    )?;
    check_min_bytes(
        a_log,
        v_heads * size_of::<f32>(),
        "gdn_deferred_prep_f32_b8.a_log",
    )?;
    check_min_bytes(
        dt_bias,
        v_heads * size_of::<f32>(),
        "gdn_deferred_prep_f32_b8.dt_bias",
    )?;

    let mut cur_slot_mask = 0u32;

    for (i, l) in lanes.iter().enumerate() {
        if l.tokens > 16
            || l.row_offset > 0xFFFF
            || l.pending_tokens > 0xFF
            || l.cur_slot > 1
            || l.cap_rows < l.tokens.max(l.pending_tokens).max(1)
            || !l.cap_rows.is_multiple_of(4)
            || l.row_offset.saturating_add(l.tokens) > total_rows
        {
            return Err(GpuError::Encode(
                "gdn_deferred_prep_f32_batched8_f32 invalid lane slice parameters".to_owned(),
            ));
        }
        if !l.conv_state.span.start().is_multiple_of(16)
            || !l.pending_slab.span.start().is_multiple_of(16)
        {
            return Err(GpuError::Encode(
                "gdn_deferred_prep_f32_batched8_f32 requires 16-byte aligned conv_state and pending_slab"
                    .to_owned(),
            ));
        }
        check_min_bytes(
            l.conv_state,
            3 * conv_dim * size_of::<f32>(),
            "gdn_deferred_prep_f32_b8.conv_state",
        )?;
        check_min_bytes(
            l.pending_slab,
            gdn_deferred_slab_bytes(l.cap_rows, conv_dim, v_heads),
            "gdn_deferred_prep_f32_b8.pending_slab",
        )?;
        if l.cur_slot == 1 {
            cur_slot_mask |= 1u32 << i;
        }
    }
    let mut lane_pack = [0u32; MAX_GDN_BATCHED_DECODE_LANES];
    let mut cap_rows = [0u32; MAX_GDN_BATCHED_DECODE_LANES];
    for slot in 0..MAX_GDN_BATCHED_DECODE_LANES {
        let l = lanes.get(slot).copied().unwrap_or(lanes[0]);
        lane_pack[slot] =
            (l.row_offset as u32) | ((l.tokens as u32) << 16) | ((l.pending_tokens as u32) << 24);
        cap_rows[slot] = l.cap_rows as u32;
    }
    let params = GdnDeferredPrepBatched8Params {
        num_lanes: num_lanes as u32,
        conv_dim: conv_dim as u32,
        z_cols: 0,
        v_heads: v_heads as u32,
        k_heads: k_heads as u32,
        cur_slot_mask,
        lane_pack,
        cap_rows,
    };

    encoder.bind(0, qkv_f32);
    encoder.bind(1, a_f32);
    encoder.bind(2, b_f32);
    encoder.bind(3, conv_weight_bf16);
    encoder.bind(4, a_log);
    encoder.bind(5, dt_bias);
    for slot in 0..MAX_GDN_BATCHED_DECODE_LANES {
        let l = lanes.get(slot).copied().unwrap_or(lanes[0]);
        encoder.bind(6 + slot, l.conv_state);
        encoder.bind(14 + slot, l.pending_slab);
    }
    encoder.set_bytes(22, params.as_bytes());

    let conv_groups = (conv_dim / 4).div_ceil(128);
    let gate_groups = v_heads.div_ceil(128);
    encoder.dispatch_threadgroups(
        GDN_DEFERRED_PREP_F32_BATCHED8_KERNEL,
        conv_groups + gate_groups,
        num_lanes,
        128,
    )
}

metal_params! {
    #[allow(dead_code)]
    struct GdnDeferredPrepTreeParams {
        row_offset: u32,
        tokens: u32,
        pending_tokens: u32,
        cap_rows: u32,
        cur_slot: u32,
        conv_dim: u32,
        z_cols: u32,
        v_heads: u32,
        k_heads: u32,
        pad0: u32,
        pad1: u32,
        pad2: u32,
    }
}

/// Encode single-lane speculative-tree fused GDN deferred prep (`conv1d` tree +
/// SiLU + optional L2 QK norm + decay/beta gates) directly from strided
/// `qzba_bf16` into a contiguous ping-pong `pending_slab`.
#[allow(clippy::too_many_arguments)]
pub fn encode_gdn_deferred_prep_tree_bf16(
    encoder: &Encoder<'_>,
    lane: GdnDeferredLaneArg<'_>,
    total_rows: usize,
    conv_dim: usize,
    z_cols: usize,
    v_heads: usize,
    k_heads: usize,
    k_head_dim: usize,
    qzba_bf16: &Buffer,
    conv_weight_bf16: &Buffer,
    a_log: &Buffer,
    dt_bias: &Buffer,
    conv_idx: &Buffer,
) -> Result<(), GpuError> {
    if conv_dim == 0
        || !conv_dim.is_multiple_of(4)
        || v_heads == 0
        || (k_heads > 0 && (k_head_dim != 128 || 2 * k_heads * k_head_dim > conv_dim))
        || lane.tokens > 16
        || lane.cur_slot > 1
        || lane.cap_rows < lane.tokens.max(lane.pending_tokens).max(1)
        || !lane.cap_rows.is_multiple_of(4)
        || lane.row_offset.saturating_add(lane.tokens) > total_rows
    {
        return Err(GpuError::Encode(
            "gdn_deferred_prep_tree_bf16_f32 invalid shape or lane parameters".to_owned(),
        ));
    }
    if !lane.conv_state.span.start().is_multiple_of(16)
        || !lane.pending_slab.span.start().is_multiple_of(16)
    {
        return Err(GpuError::Encode(
            "gdn_deferred_prep_tree_bf16_f32 requires 16-byte aligned conv_state and pending_slab"
                .to_owned(),
        ));
    }
    let row_stride = conv_dim + z_cols + 2 * v_heads;
    if total_rows > 0 {
        check_min_bytes(
            qzba_bf16,
            total_rows * row_stride * size_of::<u16>(),
            "gdn_deferred_prep_tree.qzba_bf16",
        )?;
    }
    check_min_bytes(
        conv_weight_bf16,
        conv_dim * 4 * size_of::<u16>(),
        "gdn_deferred_prep_tree.conv_weight",
    )?;
    check_min_bytes(
        a_log,
        v_heads * size_of::<f32>(),
        "gdn_deferred_prep_tree.a_log",
    )?;
    check_min_bytes(
        dt_bias,
        v_heads * size_of::<f32>(),
        "gdn_deferred_prep_tree.dt_bias",
    )?;
    check_min_bytes(
        lane.conv_state,
        3 * conv_dim * size_of::<f32>(),
        "gdn_deferred_prep_tree.conv_state",
    )?;
    check_min_bytes(
        lane.pending_slab,
        gdn_deferred_slab_bytes(lane.cap_rows, conv_dim, v_heads),
        "gdn_deferred_prep_tree.pending_slab",
    )?;
    if lane.tokens > 0 {
        check_min_bytes(
            conv_idx,
            lane.tokens * 4 * size_of::<i32>(),
            "gdn_deferred_prep_tree.conv_idx",
        )?;
    }

    let params = GdnDeferredPrepTreeParams {
        row_offset: lane.row_offset as u32,
        tokens: lane.tokens as u32,
        pending_tokens: lane.pending_tokens as u32,
        cap_rows: lane.cap_rows as u32,
        cur_slot: lane.cur_slot as u32,
        conv_dim: conv_dim as u32,
        z_cols: z_cols as u32,
        v_heads: v_heads as u32,
        k_heads: k_heads as u32,
        pad0: 0,
        pad1: 0,
        pad2: 0,
    };

    encoder.bind(0, qzba_bf16);
    encoder.bind(1, conv_weight_bf16);
    encoder.bind(2, a_log);
    encoder.bind(3, dt_bias);
    encoder.bind(4, lane.conv_state);
    encoder.bind(5, lane.pending_slab);
    encoder.bind(6, conv_idx);
    encoder.set_bytes(7, params.as_bytes());

    let conv_groups = (conv_dim / 4).div_ceil(128);
    let gate_groups = v_heads.div_ceil(128);
    encoder.dispatch_threadgroups(
        GDN_DEFERRED_PREP_TREE_BF16_KERNEL,
        conv_groups + gate_groups,
        1,
        128,
    )
}

metal_params! {
    #[allow(dead_code)]
    struct GdnStepDeferredBatched8Params {
        num_lanes: u32,
        value_heads: u32,
        value_dim: u32,
        key_dim: u32,
        key_heads: u32,
        key_total: u32,
        cur_slot_mask: u32,
        pad0: u32,
        lane_pack: [u32; MAX_GDN_BATCHED_DECODE_LANES],
        cap_rows: [u32; MAX_GDN_BATCHED_DECODE_LANES],
    }
}

/// Head and row geometry for batched deferred GDN recurrence dispatches
/// ([`encode_gdn_step_deferred_batched8_with_shape`] and
/// [`encode_gdn_step_tree_wy_deferred_batched8_with_shape`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GdnBatchedStepShape {
    pub total_rows: usize,
    pub value_heads: usize,
    pub value_dim: usize,
    pub key_dim: usize,
    pub key_heads: usize,
    /// When `true`, value head `vh` pairs with tiled key head `vh % key_heads`;
    /// when `false` (default), grouped layout `vh / (value_heads / key_heads)`.
    pub tiled_kv_heads: bool,
}

impl GdnBatchedStepShape {
    /// Validate head and dimension geometry for batched deferred GDN recurrence.
    pub fn new(
        total_rows: usize,
        value_heads: usize,
        value_dim: usize,
        key_dim: usize,
        key_heads: usize,
    ) -> Result<Self, GpuError> {
        if value_heads == 0
            || value_dim == 0
            || key_dim == 0
            || key_dim > 256
            || key_heads == 0
            || key_heads >= super::GDN_TILED_KV_FLAG as usize
            || !value_heads.is_multiple_of(key_heads)
        {
            return Err(GpuError::Encode(
                "gdn_step_deferred_batched8_f32 invalid head/dim geometry or lane count".to_owned(),
            ));
        }
        Ok(Self {
            total_rows,
            value_heads,
            value_dim,
            key_dim,
            key_heads,
            tiled_kv_heads: false,
        })
    }

    /// Select tiled (`vh % key_heads`) vs grouped (`vh / key_repeat`) KV head broadcast.
    pub const fn with_tiled_kv_heads(mut self, tiled_kv_heads: bool) -> Self {
        self.tiled_kv_heads = tiled_kv_heads;
        self
    }
}

/// Encode up to 8 concurrent speculative-verify GDN deferred step lanes over per-lane
/// contiguous ping-pong slabs in one 3D dispatch.
#[allow(clippy::too_many_arguments)]
pub fn encode_gdn_step_deferred_batched8(
    encoder: &Encoder<'_>,
    lanes: &[GdnDeferredLaneArg<'_>],
    total_rows: usize,
    value_heads: usize,
    value_dim: usize,
    key_dim: usize,
    key_heads: usize,
    out: &Buffer,
) -> Result<(), GpuError> {
    let shape = GdnBatchedStepShape::new(total_rows, value_heads, value_dim, key_dim, key_heads)?;
    encode_gdn_step_deferred_batched8_with_shape(encoder, lanes, shape, out)
}

/// Shape-configured variant of [`encode_gdn_step_deferred_batched8`] supporting
/// `shape.tiled_kv_heads`.
pub fn encode_gdn_step_deferred_batched8_with_shape(
    encoder: &Encoder<'_>,
    lanes: &[GdnDeferredLaneArg<'_>],
    shape: GdnBatchedStepShape,
    out: &Buffer,
) -> Result<(), GpuError> {
    let GdnBatchedStepShape {
        total_rows,
        value_heads,
        value_dim,
        key_dim,
        key_heads,
        tiled_kv_heads,
    } = shape;
    let num_lanes = lanes.len();
    if num_lanes == 0
        || num_lanes > MAX_GDN_BATCHED_DECODE_LANES
        || value_heads == 0
        || value_dim == 0
        || key_dim == 0
        || key_dim > 256
        || key_heads == 0
        || key_heads >= super::GDN_TILED_KV_FLAG as usize
        || !value_heads.is_multiple_of(key_heads)
    {
        return Err(GpuError::Encode(
            "gdn_step_deferred_batched8_f32 invalid head/dim geometry or lane count".to_owned(),
        ));
    }
    let key_total = key_heads * key_dim;
    let value_total = value_heads * value_dim;
    let conv_dim = 2 * key_total + value_total;
    if total_rows > 0 {
        check_min_bytes(
            out,
            total_rows * value_total * size_of::<f32>(),
            "gdn_step_deferred_b8.out",
        )?;
    }
    let use_multirow = key_dim == 128 && value_dim.is_multiple_of(16);
    if use_multirow && !out.span.start().is_multiple_of(16) {
        return Err(GpuError::Encode(
            "gdn_step_deferred_batched8_f32 multirow path requires 16-byte aligned out".to_owned(),
        ));
    }

    let min_state_bytes = value_heads * value_dim * key_dim * size_of::<f32>();
    let mut cur_slot_mask = 0u32;
    for (i, l) in lanes.iter().enumerate() {
        if l.tokens > 16
            || l.row_offset > 0xFFFF
            || l.pending_tokens > 0xFF
            || l.cur_slot > 1
            || l.cap_rows < l.tokens.max(l.pending_tokens).max(1)
            || !l.cap_rows.is_multiple_of(4)
            || l.row_offset.saturating_add(l.tokens) > total_rows
        {
            return Err(GpuError::Encode(
                "gdn_step_deferred_batched8_f32 invalid lane slice parameters".to_owned(),
            ));
        }
        for prev in &lanes[..i] {
            let a0 = prev.row_offset;
            let a1 = prev.row_offset + prev.tokens;
            let b0 = l.row_offset;
            let b1 = l.row_offset + l.tokens;
            if l.tokens > 0 && prev.tokens > 0 && a0 < b1 && b0 < a1 {
                return Err(GpuError::Encode(
                    "gdn_step_deferred_batched8_f32 requires non-overlapping lane row slices"
                        .to_owned(),
                ));
            }
        }
        if use_multirow && !l.pending_slab.span.start().is_multiple_of(16) {
            return Err(GpuError::Encode(
                "gdn_step_deferred_batched8_f32 requires 16-byte aligned pending_slab".to_owned(),
            ));
        }
        check_min_bytes(
            l.recurrent_state,
            min_state_bytes,
            "gdn_step_deferred_b8.state",
        )?;
        check_min_bytes(
            l.pending_slab,
            gdn_deferred_slab_bytes(l.cap_rows, conv_dim, value_heads),
            "gdn_step_deferred_b8.pending_slab",
        )?;
        if l.cur_slot == 1 {
            cur_slot_mask |= 1u32 << i;
        }
    }

    let mut lane_pack = [0u32; MAX_GDN_BATCHED_DECODE_LANES];
    let mut cap_rows = [0u32; MAX_GDN_BATCHED_DECODE_LANES];
    for slot in 0..MAX_GDN_BATCHED_DECODE_LANES {
        let l = lanes.get(slot).copied().unwrap_or(lanes[0]);
        lane_pack[slot] =
            (l.row_offset as u32) | ((l.tokens as u32) << 16) | ((l.pending_tokens as u32) << 24);
        cap_rows[slot] = l.cap_rows as u32;
    }
    let params = GdnStepDeferredBatched8Params {
        num_lanes: num_lanes as u32,
        value_heads: value_heads as u32,
        value_dim: value_dim as u32,
        key_dim: key_dim as u32,
        key_heads: super::encode_gdn_key_heads(key_heads, tiled_kv_heads),
        key_total: key_total as u32,
        cur_slot_mask,
        pad0: 0,
        lane_pack,
        cap_rows,
    };

    encoder.bind(0, out);
    for slot in 0..MAX_GDN_BATCHED_DECODE_LANES {
        let l = lanes.get(slot).copied().unwrap_or(lanes[0]);
        encoder.bind(1 + slot, l.recurrent_state);
        encoder.bind(9 + slot, l.pending_slab);
    }
    encoder.set_bytes(17, params.as_bytes());
    if use_multirow {
        encoder.dispatch_threadgroups_3d(
            GDN_STEP_DEFERRED_BATCHED8_KERNEL,
            value_heads,
            value_dim / 16,
            num_lanes,
            128,
        )
    } else {
        encoder.dispatch_threadgroups_3d(
            GDN_STEP_DEFERRED_BATCHED8_KERNEL,
            value_total,
            1,
            num_lanes,
            SIMDGROUP_WIDTH,
        )
    }
}

/// Per-lane descriptors for batched tree-or-chain speculative GDN deferred prep
/// and WY recurrence ([`encode_gdn_deferred_prep_tree_f32_batched8`],
/// [`encode_gdn_step_tree_wy_deferred_batched8`]).
#[derive(Clone, Copy)]
pub struct GdnDeferredTreeLaneArg<'a> {
    pub lane: GdnDeferredLaneArg<'a>,
    /// Optional `[tokens, 4]` `i32` tree conv1d gather indices (`None` for linear chain).
    pub conv_idx: Option<&'a Buffer>,
    /// Optional `[tokens]` `i32` topological parent indices (`None` for linear chain).
    pub parents: Option<&'a Buffer>,
}

metal_params! {
    #[allow(dead_code)]
    struct GdnDeferredPrepTreeBatched8Params {
        num_lanes: u32,
        conv_dim: u32,
        tree_lane_mask: u32,
        v_heads: u32,
        k_heads: u32,
        cur_slot_mask: u32,
        lane_pack: [u32; MAX_GDN_BATCHED_DECODE_LANES],
        cap_rows: [u32; MAX_GDN_BATCHED_DECODE_LANES],
    }
}

/// Encode up to 8 concurrent speculative-verify GDN deferred prep lanes (mixed tree and
/// linear-chain, `tokens <= 16`) reading separate contiguous FP32 `qkv`, `a`, `b` buffers
/// directly into per-lane ping-pong `pending_slab` buffers for
/// [`encode_gdn_step_tree_wy_deferred_batched8`].
#[allow(clippy::too_many_arguments)]
pub fn encode_gdn_deferred_prep_tree_f32_batched8(
    encoder: &Encoder<'_>,
    lanes: &[GdnDeferredTreeLaneArg<'_>],
    total_rows: usize,
    conv_dim: usize,
    v_heads: usize,
    k_heads: usize,
    k_head_dim: usize,
    qkv_f32: &Buffer,
    a_f32: &Buffer,
    b_f32: &Buffer,
    conv_weight_bf16: &Buffer,
    a_log: &Buffer,
    dt_bias: &Buffer,
) -> Result<(), GpuError> {
    let num_lanes = lanes.len();
    if num_lanes == 0
        || num_lanes > MAX_GDN_BATCHED_DECODE_LANES
        || conv_dim == 0
        || !conv_dim.is_multiple_of(4)
        || v_heads == 0
        || (k_heads > 0 && (k_head_dim != 128 || 2 * k_heads * k_head_dim > conv_dim))
    {
        return Err(GpuError::Encode(
            "gdn_deferred_prep_tree_f32_batched8 invalid shape or lane count".to_owned(),
        ));
    }
    if !qkv_f32.span.start().is_multiple_of(16) {
        return Err(GpuError::Encode(
            "gdn_deferred_prep_tree_f32_batched8 requires 16-byte aligned qkv_f32".to_owned(),
        ));
    }
    if !conv_weight_bf16.span.start().is_multiple_of(8) {
        return Err(GpuError::Encode(
            "gdn_deferred_prep_tree_f32_batched8 requires 8-byte aligned conv_weight".to_owned(),
        ));
    }
    if total_rows > 0 {
        check_min_bytes(
            qkv_f32,
            total_rows * conv_dim * size_of::<f32>(),
            "gdn_deferred_prep_tree_f32_b8.qkv_f32",
        )?;
        check_min_bytes(
            a_f32,
            total_rows * v_heads * size_of::<f32>(),
            "gdn_deferred_prep_tree_f32_b8.a_f32",
        )?;
        check_min_bytes(
            b_f32,
            total_rows * v_heads * size_of::<f32>(),
            "gdn_deferred_prep_tree_f32_b8.b_f32",
        )?;
    }
    check_min_bytes(
        conv_weight_bf16,
        conv_dim * 4 * size_of::<u16>(),
        "gdn_deferred_prep_tree_f32_b8.conv_weight",
    )?;
    check_min_bytes(
        a_log,
        v_heads * size_of::<f32>(),
        "gdn_deferred_prep_tree_f32_b8.a_log",
    )?;
    check_min_bytes(
        dt_bias,
        v_heads * size_of::<f32>(),
        "gdn_deferred_prep_tree_f32_b8.dt_bias",
    )?;

    let mut cur_slot_mask = 0u32;
    let mut tree_lane_mask = 0u32;
    for (i, entry) in lanes.iter().enumerate() {
        let l = entry.lane;
        if l.tokens > 16
            || l.row_offset > 0xFFFF
            || l.pending_tokens > 0xFF
            || l.cur_slot > 1
            || l.cap_rows < l.tokens.max(l.pending_tokens).max(1)
            || !l.cap_rows.is_multiple_of(4)
            || l.row_offset.saturating_add(l.tokens) > total_rows
        {
            return Err(GpuError::Encode(
                "gdn_deferred_prep_tree_f32_batched8 invalid lane slice parameters".to_owned(),
            ));
        }
        if !l.conv_state.span.start().is_multiple_of(16)
            || !l.pending_slab.span.start().is_multiple_of(16)
        {
            return Err(GpuError::Encode(
                "gdn_deferred_prep_tree_f32_batched8 requires 16-byte aligned conv_state and pending_slab"
                    .to_owned(),
            ));
        }
        check_min_bytes(
            l.conv_state,
            3 * conv_dim * size_of::<f32>(),
            "gdn_deferred_prep_tree_f32_b8.conv_state",
        )?;
        check_min_bytes(
            l.pending_slab,
            gdn_deferred_slab_bytes(l.cap_rows, conv_dim, v_heads),
            "gdn_deferred_prep_tree_f32_b8.pending_slab",
        )?;
        if let Some(conv_idx) = entry.conv_idx {
            if !conv_idx.span.start().is_multiple_of(4) {
                return Err(GpuError::Encode(
                    "gdn_deferred_prep_tree_f32_batched8 requires 4-byte aligned conv_idx"
                        .to_owned(),
                ));
            }
            if l.tokens > 0 {
                check_min_bytes(
                    conv_idx,
                    l.tokens * 4 * size_of::<i32>(),
                    "gdn_deferred_prep_tree_f32_b8.conv_idx",
                )?;
            }
            tree_lane_mask |= 1u32 << i;
        }
        if l.cur_slot == 1 {
            cur_slot_mask |= 1u32 << i;
        }
    }

    let mut lane_pack = [0u32; MAX_GDN_BATCHED_DECODE_LANES];
    let mut cap_rows = [0u32; MAX_GDN_BATCHED_DECODE_LANES];
    for slot in 0..MAX_GDN_BATCHED_DECODE_LANES {
        let entry = lanes.get(slot).copied().unwrap_or(lanes[0]);
        let l = entry.lane;
        lane_pack[slot] =
            (l.row_offset as u32) | ((l.tokens as u32) << 16) | ((l.pending_tokens as u32) << 24);
        cap_rows[slot] = l.cap_rows as u32;
    }
    let params = GdnDeferredPrepTreeBatched8Params {
        num_lanes: num_lanes as u32,
        conv_dim: conv_dim as u32,
        tree_lane_mask,
        v_heads: v_heads as u32,
        k_heads: k_heads as u32,
        cur_slot_mask,
        lane_pack,
        cap_rows,
    };

    encoder.bind(0, qkv_f32);
    encoder.bind(1, a_f32);
    encoder.bind(2, b_f32);
    encoder.bind(3, conv_weight_bf16);
    encoder.bind(4, a_log);
    encoder.bind(5, dt_bias);
    for slot in 0..MAX_GDN_BATCHED_DECODE_LANES {
        let entry = lanes.get(slot).copied().unwrap_or(lanes[0]);
        encoder.bind(6 + slot, entry.lane.conv_state);
        encoder.bind(14 + slot, entry.lane.pending_slab);
        encoder.bind(22 + slot, entry.conv_idx.unwrap_or(entry.lane.conv_state));
    }
    encoder.set_bytes(30, params.as_bytes());

    let conv_groups = (conv_dim / 4).div_ceil(128);
    let gate_groups = v_heads.div_ceil(128);
    encoder.dispatch_threadgroups(
        GDN_DEFERRED_PREP_TREE_F32_BATCHED8_KERNEL,
        conv_groups + gate_groups,
        num_lanes,
        128,
    )
}

metal_params! {
    #[allow(dead_code)]
    struct GdnStepTreeWyDeferredBatched8Params {
        num_lanes: u32,
        value_heads: u32,
        value_dim: u32,
        key_dim: u32,
        key_heads: u32,
        key_total: u32,
        cur_slot_mask: u32,
        tree_lane_mask: u32,
        lane_pack: [u32; MAX_GDN_BATCHED_DECODE_LANES],
        cap_rows: [u32; MAX_GDN_BATCHED_DECODE_LANES],
    }
}

/// Encode up to 8 concurrent speculative-verify WY deferred gated delta recurrence lanes
/// (mixed tree and linear-chain, `tokens <= 16`) over per-lane contiguous ping-pong slabs
/// in one 3D dispatch `(value_heads, value_dim / 32, num_lanes)` (`160` threads/TG).
#[allow(clippy::too_many_arguments)]
pub fn encode_gdn_step_tree_wy_deferred_batched8(
    encoder: &Encoder<'_>,
    lanes: &[GdnDeferredTreeLaneArg<'_>],
    total_rows: usize,
    value_heads: usize,
    value_dim: usize,
    key_dim: usize,
    key_heads: usize,
    out: &Buffer,
) -> Result<(), GpuError> {
    let shape = GdnBatchedStepShape::new(total_rows, value_heads, value_dim, key_dim, key_heads)?;
    encode_gdn_step_tree_wy_deferred_batched8_with_shape(encoder, lanes, shape, out)
}

/// Shape-configured variant of [`encode_gdn_step_tree_wy_deferred_batched8`] supporting
/// `shape.tiled_kv_heads`.
pub fn encode_gdn_step_tree_wy_deferred_batched8_with_shape(
    encoder: &Encoder<'_>,
    lanes: &[GdnDeferredTreeLaneArg<'_>],
    shape: GdnBatchedStepShape,
    out: &Buffer,
) -> Result<(), GpuError> {
    let GdnBatchedStepShape {
        total_rows,
        value_heads,
        value_dim,
        key_dim,
        key_heads,
        tiled_kv_heads,
    } = shape;
    let num_lanes = lanes.len();
    if num_lanes == 0
        || num_lanes > MAX_GDN_BATCHED_DECODE_LANES
        || value_heads == 0
        || value_dim == 0
        || !value_dim.is_multiple_of(32)
        || key_dim != 128
        || key_heads == 0
        || key_heads >= super::GDN_TILED_KV_FLAG as usize
        || !value_heads.is_multiple_of(key_heads)
    {
        return Err(GpuError::Encode(
            "gdn_step_tree_wy_deferred_batched8 invalid head/dim geometry or lane count".to_owned(),
        ));
    }
    let key_total = key_heads * key_dim;
    let value_total = value_heads * value_dim;
    let conv_dim = 2 * key_total + value_total;
    if total_rows > 0 {
        check_min_bytes(
            out,
            total_rows * value_total * size_of::<f32>(),
            "gdn_step_tree_wy_deferred_b8.out",
        )?;
    }
    if !out.span.start().is_multiple_of(16) {
        return Err(GpuError::Encode(
            "gdn_step_tree_wy_deferred_batched8 requires 16-byte aligned out".to_owned(),
        ));
    }

    let min_state_bytes = value_heads * value_dim * key_dim * size_of::<f32>();
    let mut cur_slot_mask = 0u32;
    let mut tree_lane_mask = 0u32;
    for (i, entry) in lanes.iter().enumerate() {
        let l = entry.lane;
        if l.tokens > 16
            || l.row_offset > 0xFFFF
            || l.pending_tokens > 0xFF
            || l.cur_slot > 1
            || l.cap_rows < l.tokens.max(l.pending_tokens).max(1)
            || !l.cap_rows.is_multiple_of(4)
            || l.row_offset.saturating_add(l.tokens) > total_rows
        {
            return Err(GpuError::Encode(
                "gdn_step_tree_wy_deferred_batched8 invalid lane slice parameters".to_owned(),
            ));
        }
        for prev in &lanes[..i] {
            let p = prev.lane;
            let a0 = p.row_offset;
            let a1 = p.row_offset + p.tokens;
            let b0 = l.row_offset;
            let b1 = l.row_offset + l.tokens;
            if l.tokens > 0 && p.tokens > 0 && a0 < b1 && b0 < a1 {
                return Err(GpuError::Encode(
                    "gdn_step_tree_wy_deferred_batched8 requires non-overlapping lane row slices"
                        .to_owned(),
                ));
            }
        }
        if !l.recurrent_state.span.start().is_multiple_of(16)
            || !l.pending_slab.span.start().is_multiple_of(16)
        {
            return Err(GpuError::Encode(
                "gdn_step_tree_wy_deferred_batched8 requires 16-byte aligned state and pending_slab"
                    .to_owned(),
            ));
        }
        check_min_bytes(
            l.recurrent_state,
            min_state_bytes,
            "gdn_step_tree_wy_deferred_b8.state",
        )?;
        check_min_bytes(
            l.pending_slab,
            gdn_deferred_slab_bytes(l.cap_rows, conv_dim, value_heads),
            "gdn_step_tree_wy_deferred_b8.pending_slab",
        )?;
        if let Some(parents) = entry.parents {
            if !parents.span.start().is_multiple_of(4) {
                return Err(GpuError::Encode(
                    "gdn_step_tree_wy_deferred_batched8 requires 4-byte aligned parents".to_owned(),
                ));
            }
            if l.tokens > 0 {
                check_min_bytes(
                    parents,
                    l.tokens * size_of::<i32>(),
                    "gdn_step_tree_wy_deferred_b8.parents",
                )?;
            }
            tree_lane_mask |= 1u32 << i;
        }
        if l.cur_slot == 1 {
            cur_slot_mask |= 1u32 << i;
        }
    }

    let mut lane_pack = [0u32; MAX_GDN_BATCHED_DECODE_LANES];
    let mut cap_rows = [0u32; MAX_GDN_BATCHED_DECODE_LANES];
    for slot in 0..MAX_GDN_BATCHED_DECODE_LANES {
        let entry = lanes.get(slot).copied().unwrap_or(lanes[0]);
        let l = entry.lane;
        lane_pack[slot] =
            (l.row_offset as u32) | ((l.tokens as u32) << 16) | ((l.pending_tokens as u32) << 24);
        cap_rows[slot] = l.cap_rows as u32;
    }
    let params = GdnStepTreeWyDeferredBatched8Params {
        num_lanes: num_lanes as u32,
        value_heads: value_heads as u32,
        value_dim: value_dim as u32,
        key_dim: key_dim as u32,
        key_heads: super::encode_gdn_key_heads(key_heads, tiled_kv_heads),
        key_total: key_total as u32,
        cur_slot_mask,
        tree_lane_mask,
        lane_pack,
        cap_rows,
    };

    encoder.bind(0, out);
    for slot in 0..MAX_GDN_BATCHED_DECODE_LANES {
        let entry = lanes.get(slot).copied().unwrap_or(lanes[0]);
        encoder.bind(1 + slot, entry.lane.recurrent_state);
        encoder.bind(9 + slot, entry.lane.pending_slab);
        encoder.bind(17 + slot, entry.parents.unwrap_or(entry.lane.pending_slab));
    }
    encoder.set_bytes(25, params.as_bytes());
    encoder.dispatch_threadgroups_3d(
        GDN_STEP_TREE_WY_DEFERRED_BATCHED8_KERNEL,
        value_heads,
        value_dim / 32,
        num_lanes,
        160,
    )
}

/// Byte size of one double-buffered (`2` ping-pong slots x `3` carry taps x `conv_dim`)
/// FP32 GDN `conv_state` slab consumed by the single-dispatch fused GDN decode kernels.
pub const fn gdn_conv_state_slab_bytes(conv_dim: usize) -> usize {
    2 * 3 * conv_dim * size_of::<f32>()
}

/// Warp schedule selector for single-dispatch TG-SRAM GDN decode (`S7b`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GdnDecodeWarpSchedule {
    /// Select `_sg16` (`512` threads = `16` warps, `8` state rows/warp) when `lanes.len() == 1`
    /// and the PSO supports `>= 512` threads/TG; select `_sg8` (`256` threads = `8` warps,
    /// `16` state rows/warp) when `lanes.len() >= 2`.
    Auto,
    /// Force `_sg8` (`256` threads/TG).
    Sg8,
    /// Force `_sg16` (`512` threads/TG).
    Sg16,
}

/// Per-lane descriptor for [`encode_gdn_decode_deferred_f32_batched8_into`].
#[derive(Clone, Copy)]
pub struct GdnDecodeDeferredLaneArg<'a> {
    pub row_offset: usize,
    pub tokens: usize,
    pub pending_tokens: usize,
    pub cap_rows: usize,
    /// Active ping-pong slot (`0` or `1`) in `pending_slab`.
    pub cur_slot: usize,
    /// Active ping-pong slot (`0` or `1`) in double-buffered `conv_state_slab`.
    pub cur_conv_slot: usize,
    /// Contiguous 2-slot FP32 `conv_state` buffer (`gdn_conv_state_slab_bytes(conv_dim)`).
    pub conv_state_slab: &'a Buffer,
    /// FP32 `[value_heads, 128, 128]` recurrent state buffer.
    pub recurrent_state: &'a Buffer,
    /// Contiguous 2-slot FP32 pending slab (`gdn_deferred_slab_bytes(cap_rows, conv_dim, v_heads)`).
    pub pending_slab: &'a Buffer,
}

/// Per-lane descriptor for [`encode_gdn_decode_tree_wy_deferred_f32_batched8_into`]
/// (supports mixed tree and linear-chain lanes in one dispatch).
#[derive(Clone, Copy)]
pub struct GdnDecodeDeferredTreeLaneArg<'a> {
    pub lane: GdnDecodeDeferredLaneArg<'a>,
    /// Optional `[tokens, 4]` `i32` tree conv1d gather indices (`None` for linear chain).
    pub conv_idx: Option<&'a Buffer>,
    /// Optional `[tokens]` `i32` topological parent indices (`None` for linear chain).
    pub parents: Option<&'a Buffer>,
}

metal_params! {
    #[allow(dead_code)]
    struct GdnDecodeDeferredBatched8Params {
        num_lanes: u32,
        conv_dim: u32,
        value_heads: u32,
        key_heads: u32,
        cur_slot_mask: u32,
        cur_conv_slot_mask: u32,
        tree_lane_mask: u32,
        eps: f32,
        lane_pack: [u32; MAX_GDN_BATCHED_DECODE_LANES],
        cap_rows: [u32; MAX_GDN_BATCHED_DECODE_LANES],
        conv_state: [u64; MAX_GDN_BATCHED_DECODE_LANES],
        state: [u64; MAX_GDN_BATCHED_DECODE_LANES],
        slab: [u64; MAX_GDN_BATCHED_DECODE_LANES],
        conv_idx: [u64; MAX_GDN_BATCHED_DECODE_LANES],
        parent: [u64; MAX_GDN_BATCHED_DECODE_LANES],
    }
}

/// Shape descriptor for single-dispatch TG-SRAM fused GDN speculative decode
/// ([`encode_gdn_decode_deferred_f32_batched8_with_shape_into`] and
/// [`encode_gdn_decode_tree_wy_deferred_f32_batched8_with_shape_into`]).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GdnDecodeDeferredShape {
    pub schedule: GdnDecodeWarpSchedule,
    pub total_rows: usize,
    pub conv_dim: usize,
    pub value_heads: usize,
    pub key_heads: usize,
    pub eps: f32,
    /// When `true`, value head `vh` pairs with tiled key head `vh % key_heads`
    /// and `shared_writer = (vh == key_head)`; when `false` (default), grouped layout
    /// `vh / (value_heads / key_heads)` and `shared_writer = (vh == key_head * key_repeat)`.
    pub tiled_kv_heads: bool,
}

impl GdnDecodeDeferredShape {
    /// Validate geometry for single-dispatch TG-SRAM fused GDN speculative decode.
    pub fn new(
        schedule: GdnDecodeWarpSchedule,
        total_rows: usize,
        conv_dim: usize,
        value_heads: usize,
        key_heads: usize,
        eps: f32,
    ) -> Result<Self, GpuError> {
        let key_total = key_heads.checked_mul(128).ok_or_else(|| {
            GpuError::Encode("gdn_decode_deferred_f32_batched8 key_total overflow".to_owned())
        })?;
        let val_total = value_heads.checked_mul(128).ok_or_else(|| {
            GpuError::Encode("gdn_decode_deferred_f32_batched8 val_total overflow".to_owned())
        })?;
        let expected_conv_dim = 2usize
            .checked_mul(key_total)
            .and_then(|v| v.checked_add(val_total))
            .ok_or_else(|| {
                GpuError::Encode("gdn_decode_deferred_f32_batched8 conv_dim overflow".to_owned())
            })?;
        if total_rows == 0
            || total_rows > u16::MAX as usize
            || key_heads == 0
            || key_heads >= super::GDN_TILED_KV_FLAG as usize
            || value_heads == 0
            || !value_heads.is_multiple_of(key_heads)
            || conv_dim != expected_conv_dim
            || !conv_dim.is_multiple_of(4)
            || !(eps.is_finite() && eps > 0.0)
        {
            return Err(GpuError::Encode(
                "gdn_decode_deferred_f32_batched8 invalid shape, eps, or lane count".to_owned(),
            ));
        }
        Ok(Self {
            schedule,
            total_rows,
            conv_dim,
            value_heads,
            key_heads,
            eps,
            tiled_kv_heads: false,
        })
    }

    /// Select tiled (`vh % key_heads`) vs grouped (`vh / key_repeat`) KV head broadcast.
    pub const fn with_tiled_kv_heads(mut self, tiled_kv_heads: bool) -> Self {
        self.tiled_kv_heads = tiled_kv_heads;
        self
    }
}

#[allow(clippy::too_many_arguments)]
fn encode_gdn_decode_deferred_batched8_common(
    encoder: &Encoder<'_>,
    lanes: &[GdnDecodeDeferredTreeLaneArg<'_>],
    is_tree_kernel: bool,
    shape: GdnDecodeDeferredShape,
    qkv_f32: &Buffer,
    z_f32: &Buffer,
    a_f32: &Buffer,
    b_f32: &Buffer,
    conv_weight_bf16: &Buffer,
    a_log: &Buffer,
    dt_bias: &Buffer,
    norm_weight: &Buffer,
    out_half: &Buffer,
) -> Result<super::activation::RawF16Act, GpuError> {
    let GdnDecodeDeferredShape {
        schedule,
        total_rows,
        conv_dim,
        value_heads: v_heads,
        key_heads: k_heads,
        eps,
        tiled_kv_heads,
    } = shape;
    let num_lanes = lanes.len();
    let key_total = k_heads.checked_mul(128).ok_or_else(|| {
        GpuError::Encode("gdn_decode_deferred_f32_batched8 key_total overflow".to_owned())
    })?;
    let val_total = v_heads.checked_mul(128).ok_or_else(|| {
        GpuError::Encode("gdn_decode_deferred_f32_batched8 val_total overflow".to_owned())
    })?;
    let expected_conv_dim = 2usize
        .checked_mul(key_total)
        .and_then(|v| v.checked_add(val_total))
        .ok_or_else(|| {
            GpuError::Encode("gdn_decode_deferred_f32_batched8 conv_dim overflow".to_owned())
        })?;
    if num_lanes == 0
        || num_lanes > MAX_GDN_BATCHED_DECODE_LANES
        || total_rows == 0
        || total_rows > u16::MAX as usize
        || k_heads == 0
        || k_heads >= super::GDN_TILED_KV_FLAG as usize
        || v_heads == 0
        || !v_heads.is_multiple_of(k_heads)
        || conv_dim != expected_conv_dim
        || !conv_dim.is_multiple_of(4)
        || !(eps.is_finite() && eps > 0.0)
    {
        return Err(GpuError::Encode(
            "gdn_decode_deferred_f32_batched8 invalid shape, eps, or lane count".to_owned(),
        ));
    }
    if !qkv_f32.span.start().is_multiple_of(16)
        || !(qkv_f32.gpu_address() as usize).is_multiple_of(16)
        || !z_f32.span.start().is_multiple_of(16)
        || !(z_f32.gpu_address() as usize).is_multiple_of(16)
        || !norm_weight.span.start().is_multiple_of(16)
        || !(norm_weight.gpu_address() as usize).is_multiple_of(16)
        || !conv_weight_bf16.span.start().is_multiple_of(8)
        || !(conv_weight_bf16.gpu_address() as usize).is_multiple_of(8)
        || !out_half.span.start().is_multiple_of(8)
        || !(out_half.gpu_address() as usize).is_multiple_of(8)
    {
        return Err(GpuError::Encode(
            "gdn_decode_deferred_f32_batched8 requires aligned qkv/z/norm/conv_weight/out_half"
                .to_owned(),
        ));
    }
    check_min_bytes(
        qkv_f32,
        total_rows * conv_dim * size_of::<f32>(),
        "gdn_decode_deferred.qkv_f32",
    )?;
    check_min_bytes(
        z_f32,
        total_rows * val_total * size_of::<f32>(),
        "gdn_decode_deferred.z_f32",
    )?;
    check_min_bytes(
        a_f32,
        total_rows * v_heads * size_of::<f32>(),
        "gdn_decode_deferred.a_f32",
    )?;
    check_min_bytes(
        b_f32,
        total_rows * v_heads * size_of::<f32>(),
        "gdn_decode_deferred.b_f32",
    )?;
    check_min_bytes(
        conv_weight_bf16,
        conv_dim * 4 * size_of::<u16>(),
        "gdn_decode_deferred.conv_weight",
    )?;
    check_min_bytes(
        a_log,
        v_heads * size_of::<f32>(),
        "gdn_decode_deferred.a_log",
    )?;
    check_min_bytes(
        dt_bias,
        v_heads * size_of::<f32>(),
        "gdn_decode_deferred.dt_bias",
    )?;
    check_min_bytes(
        norm_weight,
        128 * size_of::<f32>(),
        "gdn_decode_deferred.norm_weight",
    )?;
    check_min_bytes(
        out_half,
        total_rows * val_total * size_of::<u16>(),
        "gdn_decode_deferred.out_half",
    )?;

    let conv_slab_min = gdn_conv_state_slab_bytes(conv_dim);
    let state_min = v_heads * 128 * 128 * size_of::<f32>();
    let mut cur_slot_mask = 0u32;
    let mut cur_conv_slot_mask = 0u32;
    let mut tree_lane_mask = 0u32;
    let mut spans: [(usize, usize); MAX_GDN_BATCHED_DECODE_LANES] =
        [(0, 0); MAX_GDN_BATCHED_DECODE_LANES];

    for (slot, entry) in lanes.iter().enumerate() {
        let l = &entry.lane;
        if l.tokens > 16
            || l.cap_rows == 0
            || l.tokens > l.cap_rows
            || l.pending_tokens > l.cap_rows
            || l.pending_tokens > u8::MAX as usize
            || l.cur_slot > 1
            || l.cur_conv_slot > 1
            || l.row_offset
                .checked_add(l.tokens)
                .is_none_or(|end| end > total_rows)
        {
            return Err(GpuError::Encode(
                "gdn_decode_deferred_f32_batched8 invalid lane slice parameters".to_owned(),
            ));
        }
        let end = l.row_offset + l.tokens;
        for &(prev_start, prev_end) in &spans[..slot] {
            if l.row_offset < prev_end && prev_start < end {
                return Err(GpuError::Encode(
                    "gdn_decode_deferred_f32_batched8 requires non-overlapping lane row slices"
                        .to_owned(),
                ));
            }
        }
        spans[slot] = (l.row_offset, end);

        if !l.conv_state_slab.span.start().is_multiple_of(16)
            || !(l.conv_state_slab.gpu_address() as usize).is_multiple_of(16)
            || !l.recurrent_state.span.start().is_multiple_of(16)
            || !(l.recurrent_state.gpu_address() as usize).is_multiple_of(16)
            || !l.pending_slab.span.start().is_multiple_of(16)
            || !(l.pending_slab.gpu_address() as usize).is_multiple_of(16)
        {
            return Err(GpuError::Encode(
                "gdn_decode_deferred_f32_batched8 requires 16-byte aligned state/conv/slab buffers"
                    .to_owned(),
            ));
        }
        check_min_bytes(
            l.conv_state_slab,
            conv_slab_min,
            "gdn_decode_deferred.conv_state_slab",
        )?;
        check_min_bytes(
            l.recurrent_state,
            state_min,
            "gdn_decode_deferred.recurrent_state",
        )?;
        check_min_bytes(
            l.pending_slab,
            gdn_deferred_slab_bytes(l.cap_rows, conv_dim, v_heads),
            "gdn_decode_deferred.pending_slab",
        )?;

        match (entry.conv_idx, entry.parents) {
            (Some(ci), Some(pa)) => {
                if !is_tree_kernel {
                    return Err(GpuError::Encode(
                        "linear gdn_decode_deferred_f32_batched8 does not accept tree buffers"
                            .to_owned(),
                    ));
                }
                if !ci.span.start().is_multiple_of(4) || !pa.span.start().is_multiple_of(4) {
                    return Err(GpuError::Encode(
                        "gdn_decode_tree_wy_deferred requires 4-byte aligned conv_idx and parents"
                            .to_owned(),
                    ));
                }
                if l.tokens > 0 {
                    check_min_bytes(
                        ci,
                        l.tokens * 4 * size_of::<i32>(),
                        "gdn_decode_tree_wy_deferred.conv_idx",
                    )?;
                    check_min_bytes(
                        pa,
                        l.tokens * size_of::<i32>(),
                        "gdn_decode_tree_wy_deferred.parents",
                    )?;
                }
                tree_lane_mask |= 1u32 << slot;
            }
            (None, None) => {}
            _ => {
                return Err(GpuError::Encode(
                    "gdn_decode_tree_wy_deferred requires conv_idx and parents together".to_owned(),
                ));
            }
        }
        if l.cur_slot == 1 {
            cur_slot_mask |= 1u32 << slot;
        }
        if l.cur_conv_slot == 1 {
            cur_conv_slot_mask |= 1u32 << slot;
        }
    }

    let (sg8_kernel, sg16_kernel) = if is_tree_kernel {
        (
            GDN_DECODE_TREE_WY_DEFERRED_F32_BATCHED8_SG8_KERNEL,
            GDN_DECODE_TREE_WY_DEFERRED_F32_BATCHED8_SG16_KERNEL,
        )
    } else {
        (
            GDN_DECODE_DEFERRED_F32_BATCHED8_SG8_KERNEL,
            GDN_DECODE_DEFERRED_F32_BATCHED8_SG16_KERNEL,
        )
    };
    let (kernel, threads) = match schedule {
        GdnDecodeWarpSchedule::Sg16 => {
            let max_t = encoder
                .device()
                .max_threads_per_threadgroup(sg16_kernel)
                .unwrap_or(0);
            if max_t < 512 {
                return Err(GpuError::Encode(format!(
                    "{sg16_kernel} requires 512 threads/TG, but device maxTotalThreadsPerThreadgroup is {max_t}"
                )));
            }
            (sg16_kernel, 512usize)
        }
        GdnDecodeWarpSchedule::Sg8 => (sg8_kernel, 256usize),
        GdnDecodeWarpSchedule::Auto => {
            if num_lanes == 1
                && encoder
                    .device()
                    .max_threads_per_threadgroup(sg16_kernel)
                    .is_some_and(|m| m >= 512)
            {
                (sg16_kernel, 512usize)
            } else {
                (sg8_kernel, 256usize)
            }
        }
    };

    let mut lane_pack = [0u32; MAX_GDN_BATCHED_DECODE_LANES];
    let mut cap_rows = [0u32; MAX_GDN_BATCHED_DECODE_LANES];
    let mut conv_state = [0u64; MAX_GDN_BATCHED_DECODE_LANES];
    let mut state = [0u64; MAX_GDN_BATCHED_DECODE_LANES];
    let mut slab = [0u64; MAX_GDN_BATCHED_DECODE_LANES];
    let mut conv_idx = [0u64; MAX_GDN_BATCHED_DECODE_LANES];
    let mut parent = [0u64; MAX_GDN_BATCHED_DECODE_LANES];

    for (slot, entry) in lanes.iter().enumerate() {
        let l = &entry.lane;
        lane_pack[slot] =
            (l.row_offset as u32) | ((l.tokens as u32) << 16) | ((l.pending_tokens as u32) << 24);
        cap_rows[slot] = l.cap_rows as u32;
        conv_state[slot] = l.conv_state_slab.gpu_address();
        state[slot] = l.recurrent_state.gpu_address();
        slab[slot] = l.pending_slab.gpu_address();
        if let Some(ci) = entry.conv_idx {
            conv_idx[slot] = ci.gpu_address();
            encoder.use_resource_read(ci);
        }
        if let Some(pa) = entry.parents {
            parent[slot] = pa.gpu_address();
            encoder.use_resource_read(pa);
        }
        encoder.use_resource_read_write(l.conv_state_slab);
        encoder.use_resource_read_write(l.recurrent_state);
        encoder.use_resource_read_write(l.pending_slab);
    }

    let params = GdnDecodeDeferredBatched8Params {
        num_lanes: num_lanes as u32,
        conv_dim: conv_dim as u32,
        value_heads: v_heads as u32,
        key_heads: super::encode_gdn_key_heads(k_heads, tiled_kv_heads),
        cur_slot_mask,
        cur_conv_slot_mask,
        tree_lane_mask,
        eps,
        lane_pack,
        cap_rows,
        conv_state,
        state,
        slab,
        conv_idx,
        parent,
    };

    let dst = super::activation::RawF16Act::unpadded(out_half.clone(), total_rows, val_total)?;
    encoder.bind(0, qkv_f32);
    encoder.bind(1, z_f32);
    encoder.bind(2, a_f32);
    encoder.bind(3, b_f32);
    encoder.bind(4, conv_weight_bf16);
    encoder.bind(5, a_log);
    encoder.bind(6, dt_bias);
    encoder.bind(7, norm_weight);
    encoder.bind(8, out_half);
    encoder.set_inline_bytes(9, params.as_bytes());
    encoder.dispatch_threadgroups(kernel, v_heads, num_lanes, threads)?;
    Ok(dst)
}

/// Single-dispatch TG-SRAM fused linear GDN speculative decode (`S7b`) writing
/// `half4` directly into `out_half` (`RawF16Act`) for `out_proj`.
///
/// Updates double-buffered `conv_state_slab` (`cur_conv_slot` -> `1 - cur_conv_slot`)
/// so `key_repeat > 1` TGs execute race-free. Caller must flip `cur_conv_slot ^= 1`
/// once the enclosing command buffer completes.
#[allow(clippy::too_many_arguments)]
pub fn encode_gdn_decode_deferred_f32_batched8_into(
    encoder: &Encoder<'_>,
    lanes: &[GdnDecodeDeferredLaneArg<'_>],
    schedule: GdnDecodeWarpSchedule,
    total_rows: usize,
    conv_dim: usize,
    v_heads: usize,
    k_heads: usize,
    eps: f32,
    qkv_f32: &Buffer,
    z_f32: &Buffer,
    a_f32: &Buffer,
    b_f32: &Buffer,
    conv_weight_bf16: &Buffer,
    a_log: &Buffer,
    dt_bias: &Buffer,
    norm_weight: &Buffer,
    out_half: &Buffer,
) -> Result<super::activation::RawF16Act, GpuError> {
    let shape = GdnDecodeDeferredShape::new(schedule, total_rows, conv_dim, v_heads, k_heads, eps)?;
    encode_gdn_decode_deferred_f32_batched8_with_shape_into(
        encoder,
        lanes,
        shape,
        qkv_f32,
        z_f32,
        a_f32,
        b_f32,
        conv_weight_bf16,
        a_log,
        dt_bias,
        norm_weight,
        out_half,
    )
}

/// Shape-configured variant of [`encode_gdn_decode_deferred_f32_batched8_into`]
/// supporting `shape.tiled_kv_heads`.
#[allow(clippy::too_many_arguments)]
pub fn encode_gdn_decode_deferred_f32_batched8_with_shape_into(
    encoder: &Encoder<'_>,
    lanes: &[GdnDecodeDeferredLaneArg<'_>],
    shape: GdnDecodeDeferredShape,
    qkv_f32: &Buffer,
    z_f32: &Buffer,
    a_f32: &Buffer,
    b_f32: &Buffer,
    conv_weight_bf16: &Buffer,
    a_log: &Buffer,
    dt_bias: &Buffer,
    norm_weight: &Buffer,
    out_half: &Buffer,
) -> Result<super::activation::RawF16Act, GpuError> {
    let mut wrapped: Vec<GdnDecodeDeferredTreeLaneArg<'_>> = Vec::with_capacity(lanes.len());
    for &lane in lanes {
        wrapped.push(GdnDecodeDeferredTreeLaneArg {
            lane,
            conv_idx: None,
            parents: None,
        });
    }
    encode_gdn_decode_deferred_batched8_common(
        encoder,
        &wrapped,
        false,
        shape,
        qkv_f32,
        z_f32,
        a_f32,
        b_f32,
        conv_weight_bf16,
        a_log,
        dt_bias,
        norm_weight,
        out_half,
    )
}

/// Single-dispatch TG-SRAM fused tree/mixed WY GDN speculative decode (`S7b`)
/// writing `half4` directly into `out_half` (`RawF16Act`) for `out_proj`.
///
/// Solves `KK^T`, `QK^T`, and `T^{-1}` once per `(value_head, lane)` and updates
/// double-buffered `conv_state_slab` (`cur_conv_slot` -> `1 - cur_conv_slot`).
/// Caller must flip `cur_conv_slot ^= 1` once the enclosing command buffer completes.
#[allow(clippy::too_many_arguments)]
pub fn encode_gdn_decode_tree_wy_deferred_f32_batched8_into(
    encoder: &Encoder<'_>,
    lanes: &[GdnDecodeDeferredTreeLaneArg<'_>],
    schedule: GdnDecodeWarpSchedule,
    total_rows: usize,
    conv_dim: usize,
    v_heads: usize,
    k_heads: usize,
    eps: f32,
    qkv_f32: &Buffer,
    z_f32: &Buffer,
    a_f32: &Buffer,
    b_f32: &Buffer,
    conv_weight_bf16: &Buffer,
    a_log: &Buffer,
    dt_bias: &Buffer,
    norm_weight: &Buffer,
    out_half: &Buffer,
) -> Result<super::activation::RawF16Act, GpuError> {
    let shape = GdnDecodeDeferredShape::new(schedule, total_rows, conv_dim, v_heads, k_heads, eps)?;
    encode_gdn_decode_tree_wy_deferred_f32_batched8_with_shape_into(
        encoder,
        lanes,
        shape,
        qkv_f32,
        z_f32,
        a_f32,
        b_f32,
        conv_weight_bf16,
        a_log,
        dt_bias,
        norm_weight,
        out_half,
    )
}

/// Shape-configured variant of [`encode_gdn_decode_tree_wy_deferred_f32_batched8_into`]
/// supporting `shape.tiled_kv_heads`.
#[allow(clippy::too_many_arguments)]
pub fn encode_gdn_decode_tree_wy_deferred_f32_batched8_with_shape_into(
    encoder: &Encoder<'_>,
    lanes: &[GdnDecodeDeferredTreeLaneArg<'_>],
    shape: GdnDecodeDeferredShape,
    qkv_f32: &Buffer,
    z_f32: &Buffer,
    a_f32: &Buffer,
    b_f32: &Buffer,
    conv_weight_bf16: &Buffer,
    a_log: &Buffer,
    dt_bias: &Buffer,
    norm_weight: &Buffer,
    out_half: &Buffer,
) -> Result<super::activation::RawF16Act, GpuError> {
    encode_gdn_decode_deferred_batched8_common(
        encoder,
        lanes,
        true,
        shape,
        qkv_f32,
        z_f32,
        a_f32,
        b_f32,
        conv_weight_bf16,
        a_log,
        dt_bias,
        norm_weight,
        out_half,
    )
}

/// Like [`encode_hc_gated_mix_to_f16_g64`], reading `up_gate_bf16` from packed
/// `BF16` (`u16`) to halve `up` projection write + read DRAM traffic on prefill.
#[allow(clippy::too_many_arguments)]
pub fn encode_hc_gated_mix_bf16_to_f16_g64(
    encoder: &Encoder<'_>,
    shape: HcGatedMixShape,
    normed: &Buffer,
    up_gate_bf16: &Buffer,
    mixed_out: &Buffer,
    mixed_half: &Buffer,
    mixed_scales: &Buffer,
) -> Result<(), GpuError> {
    if !shape.hidden_size.is_multiple_of(64) {
        return Err(GpuError::Encode(
            "hc_gated_mix_bf16_to_f16_g64 requires 64-aligned hidden_size".to_owned(),
        ));
    }
    for (label, b) in [
        ("normed", normed),
        ("up_gate_bf16", up_gate_bf16),
        ("mixed_out", mixed_out),
        ("mixed_half", mixed_half),
        ("mixed_scales", mixed_scales),
    ] {
        if !b.span.start().is_multiple_of(16) {
            return Err(GpuError::Encode(format!(
                "hc_gated_mix_bf16_to_f16_g64 requires 16-byte aligned {label}"
            )));
        }
    }
    let storage_rows = super::w4a8_storage_rows(shape.tokens);
    let stream_elems = shape.tokens * shape.num_streams * shape.hidden_size;
    check_min_bytes(
        normed,
        stream_elems * size_of::<f32>(),
        "hc_gated_mix_bf16_f16.normed",
    )?;
    check_min_bytes(
        up_gate_bf16,
        stream_elems * size_of::<u16>(),
        "hc_gated_mix_bf16_f16.up_gate_bf16",
    )?;
    check_min_bytes(
        mixed_out,
        shape.tokens * shape.hidden_size * size_of::<f32>(),
        "hc_gated_mix_bf16_f16.mixed_out",
    )?;
    check_min_bytes(
        mixed_half,
        shape.tokens * shape.hidden_size * size_of::<u16>(),
        "hc_gated_mix_bf16_f16.mixed_half",
    )?;
    check_min_bytes(
        mixed_scales,
        super::w4a8_scales_bytes(shape.tokens, shape.hidden_size),
        "hc_gated_mix_bf16_f16.mixed_scales",
    )?;

    let inv_streams = 1.0f32 / (shape.num_streams as f32);
    let params = HcGatedMixF16Params {
        tokens: shape.tokens as u32,
        num_streams: shape.num_streams as u32,
        hidden_size: shape.hidden_size as u32,
        storage_rows: storage_rows as u32,
        inv_num_streams: inv_streams,
        up_is_bf16: 1,
    };
    encoder.bind(0, normed);
    encoder.bind(1, up_gate_bf16);
    encoder.bind(2, mixed_out);
    encoder.bind(3, mixed_half);
    encoder.bind(4, mixed_scales);
    encoder.set_bytes(5, params.as_bytes());
    encoder.dispatch_threadgroups(
        HC_GATED_MIX_TO_F16_G64_KERNEL,
        (shape.hidden_size / 64).div_ceil(8),
        shape.tokens.div_ceil(4),
        128,
    )
}

/// Typed [`super::activation::MxuF16G64Act`] wrapper around
/// [`encode_hc_gated_mix_bf16_to_f16_g64`].
pub fn encode_hc_gated_mix_bf16_to_f16_g64_into(
    encoder: &Encoder<'_>,
    shape: HcGatedMixShape,
    normed: &Buffer,
    up_gate_bf16: &Buffer,
    mixed_out: &Buffer,
    mixed_half: &Buffer,
    mixed_scales: &Buffer,
) -> Result<super::activation::MxuF16G64Act, GpuError> {
    let dst = super::activation::MxuF16G64Act::new(
        mixed_half.clone(),
        mixed_scales.clone(),
        shape.tokens,
        shape.hidden_size,
    )?;
    encode_hc_gated_mix_bf16_to_f16_g64(
        encoder,
        shape,
        normed,
        up_gate_bf16,
        mixed_out,
        mixed_half,
        mixed_scales,
    )?;
    Ok(dst)
}

metal_params! {
    #[allow(dead_code)]
    struct NgramHashLaneDescParams {
        token_offset: u32,
        out_row_offset: u32,
        token_count: u32,
        pad0: u32,
        prior_tokens: [i64; NGRAM_HASH_MAX_SIZE],
    }
}

metal_params! {
    #[allow(dead_code)]
    struct NgramHashParams {
        lane_count: u32,
        ngram_size: u32,
        heads_per_ngram: u32,
        ngram_heads: u32,
        flags: u32,
        pad0: u32,
        eos_token_id: i64,
        layer_multipliers: [i64; NGRAM_HASH_MAX_SIZE],
        head_vocab_sizes: [i64; NGRAM_HASH_MAX_HEADS],
        head_offsets: [i64; NGRAM_HASH_MAX_HEADS],
    }
}

/// Per-lane token slice and rolling prior context for [`encode_ngram_hash_splitmix64_u32`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct NgramHashLaneDesc {
    /// Start element index inside `tokens_u32` (and `parents_i32` when tree mode is set).
    pub token_offset: u32,
    /// Start output token row inside `out_rows` (and `out_packed_tokens` when packing is set).
    pub out_row_offset: u32,
    /// Number of tokens in this lane (`W_i`).
    pub token_count: u32,
    /// Rolling prior context (`ngram_size - 1` entries, oldest first; unused entries ignored).
    pub prior_tokens: [i64; NGRAM_HASH_MAX_SIZE],
}

impl NgramHashLaneDesc {
    /// Serialized byte size matching `NgramHashLaneDesc` in `nn_gated_hc.metal`.
    pub const BYTES: usize = size_of::<NgramHashLaneDescParams>();

    /// Construct a lane descriptor from a rolling prior-context slice.
    pub fn new(
        token_offset: usize,
        out_row_offset: usize,
        token_count: usize,
        prior_context: &[i64],
    ) -> Result<Self, GpuError> {
        if prior_context.len() > NGRAM_HASH_MAX_SIZE {
            return Err(GpuError::Encode(format!(
                "NgramHashLaneDesc prior_context len {} exceeds max {NGRAM_HASH_MAX_SIZE}",
                prior_context.len()
            )));
        }
        let mut prior_tokens = [0i64; NGRAM_HASH_MAX_SIZE];
        prior_tokens[..prior_context.len()].copy_from_slice(prior_context);
        Ok(Self {
            token_offset: u32::try_from(token_offset)
                .map_err(|_| GpuError::Encode("NgramHashLaneDesc token_offset overflow".into()))?,
            out_row_offset: u32::try_from(out_row_offset).map_err(|_| {
                GpuError::Encode("NgramHashLaneDesc out_row_offset overflow".into())
            })?,
            token_count: u32::try_from(token_count)
                .map_err(|_| GpuError::Encode("NgramHashLaneDesc token_count overflow".into()))?,
            prior_tokens,
        })
    }

    fn write_bytes(&self, dst: &mut Vec<u8>) {
        let raw = NgramHashLaneDescParams {
            token_offset: self.token_offset,
            out_row_offset: self.out_row_offset,
            token_count: self.token_count,
            pad0: 0,
            prior_tokens: self.prior_tokens,
        };
        dst.extend_from_slice(raw.as_bytes());
    }
}

/// Shape and hash specification for [`encode_ngram_hash_splitmix64_u32`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NgramHashShape {
    pub ngram_size: usize,
    pub heads_per_ngram: usize,
    pub ngram_heads: usize,
    pub eos_token_id: i64,
    pub layer_multipliers: Vec<i64>,
    pub head_vocab_sizes: Vec<i64>,
    pub head_offsets: Vec<i64>,
    pub use_tree_parents: bool,
    pub pack_tokens: bool,
}

impl NgramHashShape {
    /// Serialized byte size matching `NgramHashParams` in `nn_gated_hc.metal`.
    pub const PARAMS_BYTES: usize = size_of::<NgramHashParams>();

    fn validate_and_build(&self, lane_count: usize) -> Result<NgramHashParams, GpuError> {
        if lane_count == 0
            || self.ngram_size < 2
            || self.ngram_size > NGRAM_HASH_MAX_SIZE
            || self.heads_per_ngram == 0
            || self.ngram_heads == 0
            || self.ngram_heads > NGRAM_HASH_MAX_HEADS
            || self.ngram_heads != (self.ngram_size - 1) * self.heads_per_ngram
            || self.layer_multipliers.len() != self.ngram_size
            || self.head_vocab_sizes.len() != self.ngram_heads
            || self.head_offsets.len() != self.ngram_heads
            || self.head_vocab_sizes.iter().any(|&v| v <= 0)
            || self.head_offsets.iter().any(|&o| o < 0)
        {
            return Err(GpuError::Encode(
                "invalid NgramHashShape parameters".to_owned(),
            ));
        }
        let flags = u32::from(self.use_tree_parents) | (u32::from(self.pack_tokens) << 1);
        let mut layer_multipliers = [0i64; NGRAM_HASH_MAX_SIZE];
        for (dst, &val) in layer_multipliers
            .iter_mut()
            .zip(self.layer_multipliers.iter())
        {
            *dst = val;
        }
        let mut head_vocab_sizes = [1i64; NGRAM_HASH_MAX_HEADS];
        for (dst, &val) in head_vocab_sizes
            .iter_mut()
            .zip(self.head_vocab_sizes.iter())
        {
            *dst = val;
        }
        let mut head_offsets = [0i64; NGRAM_HASH_MAX_HEADS];
        for (dst, &val) in head_offsets.iter_mut().zip(self.head_offsets.iter()) {
            *dst = val;
        }
        Ok(NgramHashParams {
            lane_count: lane_count as u32,
            ngram_size: self.ngram_size as u32,
            heads_per_ngram: self.heads_per_ngram as u32,
            ngram_heads: self.ngram_heads as u32,
            flags,
            pad0: 0,
            eos_token_id: self.eos_token_id,
            layer_multipliers,
            head_vocab_sizes,
            head_offsets,
        })
    }
}

/// Dispatch [`NGRAM_HASH_SPLITMIX64_U32_KERNEL`] to hash per-lane GPU token buffers
/// (linear chains or parent-indexed trees) into `[total_rows * ngram_heads]` `(local_row, global_row)`
/// `u32` pairs (`8 bytes` per lookup), optionally packing per-lane tokens into `out_packed_tokens`.
pub fn encode_ngram_hash_splitmix64_u32(
    encoder: &Encoder<'_>,
    shape: &NgramHashShape,
    lanes: &[NgramHashLaneDesc],
    tokens_u32: &Buffer,
    parents_i32: Option<&Buffer>,
    out_rows: &Buffer,
    out_packed_tokens: Option<&Buffer>,
) -> Result<(), GpuError> {
    if lanes.is_empty() || lanes.len() > 48 {
        return Err(GpuError::Encode(format!(
            "ngram_hash_splitmix64_u32 requires 1..=48 lanes, got {}",
            lanes.len()
        )));
    }
    let params = shape.validate_and_build(lanes.len())?;
    let mut max_tok_end = 0usize;
    let mut max_out_end = 0usize;
    let mut max_lane_tokens = 0usize;
    let mut lane_bytes = Vec::with_capacity(lanes.len() * NgramHashLaneDesc::BYTES);
    for lane in lanes {
        let tok_end = (lane.token_offset as usize)
            .checked_add(lane.token_count as usize)
            .ok_or_else(|| GpuError::Encode("ngram_hash token_offset overflow".into()))?;
        let out_end = (lane.out_row_offset as usize)
            .checked_add(lane.token_count as usize)
            .ok_or_else(|| GpuError::Encode("ngram_hash out_row_offset overflow".into()))?;
        max_tok_end = max_tok_end.max(tok_end);
        max_out_end = max_out_end.max(out_end);
        max_lane_tokens = max_lane_tokens.max(lane.token_count as usize);
        lane.write_bytes(&mut lane_bytes);
    }
    if max_lane_tokens == 0 {
        return Ok(());
    }
    check_min_bytes(
        tokens_u32,
        max_tok_end * size_of::<u32>(),
        "ngram_hash.tokens_u32",
    )?;
    let parents_buf = if shape.use_tree_parents {
        let p = parents_i32.ok_or_else(|| {
            GpuError::Encode("ngram_hash tree mode requires parents_i32 buffer".into())
        })?;
        check_min_bytes(p, max_tok_end * size_of::<i32>(), "ngram_hash.parents_i32")?;
        p
    } else {
        tokens_u32
    };
    let out_rows_bytes = max_out_end
        .checked_mul(shape.ngram_heads)
        .and_then(|v| v.checked_mul(2 * size_of::<u32>()))
        .ok_or_else(|| GpuError::Encode("ngram_hash out_rows size overflow".into()))?;
    check_min_bytes(out_rows, out_rows_bytes, "ngram_hash.out_rows")?;
    let packed_buf = if shape.pack_tokens {
        let pb = out_packed_tokens.ok_or_else(|| {
            GpuError::Encode("ngram_hash pack_tokens mode requires out_packed_tokens buffer".into())
        })?;
        check_min_bytes(
            pb,
            max_out_end * size_of::<u32>(),
            "ngram_hash.out_packed_tokens",
        )?;
        pb
    } else {
        out_rows
    };

    encoder.bind(0, tokens_u32);
    encoder.bind(1, parents_buf);
    encoder.set_inline_bytes(2, &lane_bytes);
    encoder.bind(3, out_rows);
    encoder.bind(4, packed_buf);
    encoder.set_inline_bytes(5, params.as_bytes());
    encoder.dispatch_threadgroups(
        NGRAM_HASH_SPLITMIX64_U32_KERNEL,
        max_lane_tokens.div_ceil(SIMDGROUP_WIDTH),
        lanes.len(),
        SIMDGROUP_WIDTH,
    )
}

/// Scale/bias element dtype for 2-buffer SoA raw affine `G64` row-cache slabs.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum RowCacheScaleDtype {
    Bf16,
    F16,
}

/// Shape descriptor for [`encode_row_cache_gather_q4g64_f32`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RowCacheGatherQ4G64Shape {
    pub num_lookups: usize,
    pub row_width: usize,
    pub allocated_slots: usize,
    pub scale_dtype: RowCacheScaleDtype,
}

impl RowCacheGatherQ4G64Shape {
    /// Validate dimensions (`row_width` must be non-zero and divisible by `64`).
    pub fn new(
        num_lookups: usize,
        row_width: usize,
        allocated_slots: usize,
        scale_dtype: RowCacheScaleDtype,
    ) -> Result<Self, GpuError> {
        if row_width == 0 || !row_width.is_multiple_of(64) {
            return Err(GpuError::Encode(format!(
                "RowCacheGatherQ4G64Shape requires non-zero row_width divisible by 64, got {row_width}"
            )));
        }
        Ok(Self {
            num_lookups,
            row_width,
            allocated_slots,
            scale_dtype,
        })
    }

    /// Packed nibble bytes per row (`row_width / 2`; `64 B` for `row_width = 128`).
    pub const fn packed_bytes_per_row(row_width: usize) -> usize {
        row_width / 2
    }

    /// Interleaved `(scale_u16, bias_u16)` metadata bytes per row (`(row_width / 64) * 4`; `8 B` for `row_width = 128`).
    pub const fn meta_bytes_per_row(row_width: usize) -> usize {
        (row_width / 64) * 4
    }
}

metal_params! {
    #[allow(dead_code)]
    struct RowCacheGatherParams {
        num_lookups: u32,
        row_width: u32,
        allocated_slots: u32,
        flags: u32,
    }
}

/// Dispatch [`ROW_CACHE_GATHER_Q4G64_F32_KERNEL`] to gather-dequantize `num_lookups`
/// rows from a 2-buffer SoA raw `Q4G64` `StorageModeShared` slab into exact `FP32`.
///
/// Any slot index equal to [`ROW_CACHE_SENTINEL_SLOT`] or `>= allocated_slots` is
/// safely zero-filled in the kernel without touching the slab buffers.
pub fn encode_row_cache_gather_q4g64_f32(
    encoder: &Encoder<'_>,
    shape: RowCacheGatherQ4G64Shape,
    slot_ids: &Buffer,
    slab_packed: &Buffer,
    slab_meta: &Buffer,
    out_f32: &Buffer,
) -> Result<(), GpuError> {
    if shape.num_lookups == 0 {
        return Ok(());
    }
    if !out_f32.span.start().is_multiple_of(16) {
        return Err(GpuError::Encode(
            "row_cache_gather_q4g64_f32 requires 16-byte aligned out_f32".to_owned(),
        ));
    }
    check_min_bytes(
        slot_ids,
        shape.num_lookups * size_of::<u32>(),
        "row_cache_gather.slot_ids",
    )?;
    let need_packed = shape
        .allocated_slots
        .checked_mul(RowCacheGatherQ4G64Shape::packed_bytes_per_row(
            shape.row_width,
        ))
        .ok_or_else(|| GpuError::Encode("row_cache_gather slab_packed size overflow".into()))?;
    let need_meta = shape
        .allocated_slots
        .checked_mul(RowCacheGatherQ4G64Shape::meta_bytes_per_row(
            shape.row_width,
        ))
        .ok_or_else(|| GpuError::Encode("row_cache_gather slab_meta size overflow".into()))?;
    let need_out = shape
        .num_lookups
        .checked_mul(shape.row_width)
        .and_then(|v| v.checked_mul(size_of::<f32>()))
        .ok_or_else(|| GpuError::Encode("row_cache_gather out_f32 size overflow".into()))?;
    check_min_bytes(slab_packed, need_packed, "row_cache_gather.slab_packed")?;
    check_min_bytes(slab_meta, need_meta, "row_cache_gather.slab_meta")?;
    check_min_bytes(out_f32, need_out, "row_cache_gather.out_f32")?;

    let flags = match shape.scale_dtype {
        RowCacheScaleDtype::Bf16 => 1u32,
        RowCacheScaleDtype::F16 => 0u32,
    };
    let params = RowCacheGatherParams {
        num_lookups: shape.num_lookups as u32,
        row_width: shape.row_width as u32,
        allocated_slots: shape.allocated_slots as u32,
        flags,
    };

    encoder.bind(0, slot_ids);
    encoder.bind(1, slab_packed);
    encoder.bind(2, slab_meta);
    encoder.bind(3, out_f32);
    encoder.set_bytes(4, params.as_bytes());
    encoder.dispatch_threadgroups(
        ROW_CACHE_GATHER_Q4G64_F32_KERNEL,
        shape.num_lookups,
        1,
        SIMDGROUP_WIDTH,
    )
}

/// Quantization bit width for 2-buffer SoA raw affine `group_size = 64`
/// row-cache slabs (`Q4G64`, `Q5G64`, `Q6G64`, `Q8G64`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum RowCacheAffineBits {
    Q4,
    Q5,
    Q6,
    Q8,
}

impl RowCacheAffineBits {
    /// Quantization bit width (`4`, `5`, `6`, or `8`).
    pub const fn bits(self) -> u8 {
        match self {
            Self::Q4 => 4,
            Self::Q5 => 5,
            Self::Q6 => 6,
            Self::Q8 => 8,
        }
    }

    /// Parse a quantization bit width (`4`, `5`, `6`, or `8`).
    pub const fn from_bits(bits: u8) -> Option<Self> {
        match bits {
            4 => Some(Self::Q4),
            5 => Some(Self::Q5),
            6 => Some(Self::Q6),
            8 => Some(Self::Q8),
            _ => None,
        }
    }

    /// Packed `u32` words per 64-element quantization group (`8`, `10`, `12`, or `16`).
    pub const fn words_per_group(self) -> usize {
        (self.bits() as usize) * 2
    }

    /// Packed payload bytes per row for a `64`-aligned `row_width`.
    pub const fn packed_bytes_per_row(self, row_width: usize) -> usize {
        (row_width / 64) * self.words_per_group() * size_of::<u32>()
    }
}

/// Unified format descriptor for 2-buffer SoA raw affine `group_size = 64`
/// row-cache slabs (`Q4G64`, `Q5G64`, `Q6G64`, `Q8G64` with `BF16` or `F16`
/// scales/biases).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct RowCacheAffineG64Format {
    pub bits: RowCacheAffineBits,
    pub scale_dtype: RowCacheScaleDtype,
}

impl RowCacheAffineG64Format {
    /// Construct a format descriptor from bit width and scale/bias dtype.
    pub const fn new(bits: RowCacheAffineBits, scale_dtype: RowCacheScaleDtype) -> Self {
        Self { bits, scale_dtype }
    }

    /// Construct a `Q4G64` format descriptor.
    pub const fn q4(scale_dtype: RowCacheScaleDtype) -> Self {
        Self {
            bits: RowCacheAffineBits::Q4,
            scale_dtype,
        }
    }

    /// Whether scales and biases are stored as `BF16` (`false` means `F16`).
    pub const fn scale_is_bf16(self) -> bool {
        matches!(self.scale_dtype, RowCacheScaleDtype::Bf16)
    }

    /// Packed quantized payload bytes per row (`(row_width / 64) * bits * 8`).
    pub const fn packed_bytes_per_row(self, row_width: usize) -> usize {
        self.bits.packed_bytes_per_row(row_width)
    }

    /// Interleaved `(scale_u16, bias_u16)` metadata bytes per row (`(row_width / 64) * 4`).
    pub const fn meta_bytes_per_row(self, row_width: usize) -> usize {
        (row_width / 64) * 4
    }

    /// Total interleaved row stride in bytes (`packed + meta`).
    pub const fn row_stride_bytes(self, row_width: usize) -> usize {
        self.packed_bytes_per_row(row_width) + self.meta_bytes_per_row(row_width)
    }
}

/// Shape descriptor for [`encode_row_cache_gather_affine_g64_f32`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RowCacheGatherAffineG64Shape {
    pub num_lookups: usize,
    pub row_width: usize,
    pub allocated_slots: usize,
    pub format: RowCacheAffineG64Format,
}

impl RowCacheGatherAffineG64Shape {
    /// Validate dimensions (`row_width` must be non-zero and divisible by `64`).
    pub fn new(
        num_lookups: usize,
        row_width: usize,
        allocated_slots: usize,
        format: RowCacheAffineG64Format,
    ) -> Result<Self, GpuError> {
        if row_width == 0 || !row_width.is_multiple_of(64) {
            return Err(GpuError::Encode(format!(
                "RowCacheGatherAffineG64Shape requires non-zero row_width divisible by 64, got {row_width}"
            )));
        }
        Ok(Self {
            num_lookups,
            row_width,
            allocated_slots,
            format,
        })
    }

    /// Packed quantized payload bytes per row for `format` and `row_width`.
    pub const fn packed_bytes_per_row(format: RowCacheAffineG64Format, row_width: usize) -> usize {
        format.packed_bytes_per_row(row_width)
    }

    /// Interleaved `(scale_u16, bias_u16)` metadata bytes per row (`(row_width / 64) * 4`).
    pub const fn meta_bytes_per_row(row_width: usize) -> usize {
        (row_width / 64) * 4
    }
}

/// Dispatch raw affine `G64` row-cache gather into exact `FP32`.
///
/// Routes [`RowCacheAffineBits::Q4`] directly to [`encode_row_cache_gather_q4g64_f32`]
/// so `Q4G64` keeps its untouched fast kernel, and dispatches
/// [`ROW_CACHE_GATHER_AFFINE_G64_F32_KERNEL`] for `Q5G64`, `Q6G64`, and `Q8G64`.
/// Any slot index equal to [`ROW_CACHE_SENTINEL_SLOT`] or `>= allocated_slots` is
/// safely zero-filled in the kernel without touching the slab buffers.
pub fn encode_row_cache_gather_affine_g64_f32(
    encoder: &Encoder<'_>,
    shape: RowCacheGatherAffineG64Shape,
    slot_ids: &Buffer,
    slab_packed: &Buffer,
    slab_meta: &Buffer,
    out_f32: &Buffer,
) -> Result<(), GpuError> {
    if shape.row_width == 0 || !shape.row_width.is_multiple_of(64) {
        return Err(GpuError::Encode(format!(
            "encode_row_cache_gather_affine_g64_f32 requires non-zero row_width divisible by 64, got {}",
            shape.row_width
        )));
    }
    if shape.format.bits == RowCacheAffineBits::Q4 {
        let q4_shape = RowCacheGatherQ4G64Shape::new(
            shape.num_lookups,
            shape.row_width,
            shape.allocated_slots,
            shape.format.scale_dtype,
        )?;
        return encode_row_cache_gather_q4g64_f32(
            encoder,
            q4_shape,
            slot_ids,
            slab_packed,
            slab_meta,
            out_f32,
        );
    }
    if shape.num_lookups == 0 {
        return Ok(());
    }
    check_span_align(slot_ids, 4, "row_cache_gather_affine.slot_ids")?;
    check_span_align(slab_packed, 4, "row_cache_gather_affine.slab_packed")?;
    check_span_align(slab_meta, 4, "row_cache_gather_affine.slab_meta")?;
    if !out_f32.span.start().is_multiple_of(16) {
        return Err(GpuError::Encode(
            "row_cache_gather_affine_g64_f32 requires 16-byte aligned out_f32".to_owned(),
        ));
    }
    check_min_bytes(
        slot_ids,
        shape.num_lookups * size_of::<u32>(),
        "row_cache_gather_affine.slot_ids",
    )?;
    let need_packed = shape
        .allocated_slots
        .checked_mul(shape.format.packed_bytes_per_row(shape.row_width))
        .ok_or_else(|| {
            GpuError::Encode("row_cache_gather_affine slab_packed size overflow".into())
        })?;
    let need_meta = shape
        .allocated_slots
        .checked_mul(shape.format.meta_bytes_per_row(shape.row_width))
        .ok_or_else(|| {
            GpuError::Encode("row_cache_gather_affine slab_meta size overflow".into())
        })?;
    let need_out = shape
        .num_lookups
        .checked_mul(shape.row_width)
        .and_then(|v| v.checked_mul(size_of::<f32>()))
        .ok_or_else(|| GpuError::Encode("row_cache_gather_affine out_f32 size overflow".into()))?;
    check_min_bytes(
        slab_packed,
        need_packed,
        "row_cache_gather_affine.slab_packed",
    )?;
    check_min_bytes(slab_meta, need_meta, "row_cache_gather_affine.slab_meta")?;
    check_min_bytes(out_f32, need_out, "row_cache_gather_affine.out_f32")?;

    let scale_flag = match shape.format.scale_dtype {
        RowCacheScaleDtype::Bf16 => 1u32,
        RowCacheScaleDtype::F16 => 0u32,
    };
    let flags = scale_flag | (u32::from(shape.format.bits.bits()) << 8);
    let params = RowCacheGatherParams {
        num_lookups: shape.num_lookups as u32,
        row_width: shape.row_width as u32,
        allocated_slots: shape.allocated_slots as u32,
        flags,
    };

    encoder.bind(0, slot_ids);
    encoder.bind(1, slab_packed);
    encoder.bind(2, slab_meta);
    encoder.bind(3, out_f32);
    encoder.set_bytes(4, params.as_bytes());
    encoder.dispatch_threadgroups(
        ROW_CACHE_GATHER_AFFINE_G64_F32_KERNEL,
        shape.num_lookups,
        1,
        SIMDGROUP_WIDTH,
    )
}

metal_params! {
    #[allow(dead_code)]
    struct BlockSparseGqaTreeBufR8Params {
        tokens: u32,
        num_q_heads: u32,
        num_kv_heads: u32,
        head_dim: u32,
        block_size: u32,
        cache_len: u32,
        kv_row_bytes: u32,
        kv_scales_offset: u32,
        splits: u32,
        q_groups: u32,
        list_stride: u32,
        scale: f32,
        tree_base: u32,
        anc_mask_offset: u32,
        pad0: u32,
        pad1: u32,
    }
}

/// Encode Apple10+ Metal 4 8-row tile-union `mpp::tensor_ops::matmul2d`
/// speculative-tree block-sparse GQA
/// (`block_sparse_gqa_tree_buf_tensor_hd256_{bf16,int8}_r8`) with optional
/// Split-KV combine.
///
/// Unions top-k selected prefix blocks + speculative tree tail blocks across up
/// to `8` query rows per tile, loads each unioned KV block once, and masks both
/// non-selected prefix blocks and per-row `anc_masks_buf` bits on
/// `[tree_base .. tree_base + 16)` inside FP32 online softmax.
#[allow(clippy::too_many_arguments)]
pub fn encode_block_sparse_gqa_tree_buf_tensor_r8(
    encoder: &Encoder<'_>,
    shape: BlockSparseGqaDirectShape,
    tree_base: usize,
    anc_masks_buf: &Buffer,
    anc_mask_offset: usize,
    q: &Buffer,
    k_cache: &Buffer,
    v_cache: &Buffer,
    block_indices: &Buffer,
    query_ends: &Buffer,
    out: &Buffer,
    partial: &Buffer,
    meta: &Buffer,
    splits: usize,
) -> Result<(), GpuError> {
    if shape.tokens == 0 || shape.tokens > 16 {
        return Err(GpuError::Encode(format!(
            "block_sparse_gqa_tree_buf_tensor_r8 requires 1..=16 tokens, got {}",
            shape.tokens
        )));
    }
    if splits == 0 || splits > BLOCK_SPARSE_MAX_SPLITS {
        return Err(GpuError::Encode(format!(
            "block_sparse_gqa_tree_buf_tensor_r8 requires splits in 1..={BLOCK_SPARSE_MAX_SPLITS}, got {splits}"
        )));
    }
    let tree_base_plus1 = u32::try_from(tree_base)
        .ok()
        .and_then(|v| v.checked_add(1))
        .ok_or_else(|| {
            GpuError::Encode("block_sparse_gqa_tree_buf_tensor_r8 tree_base overflow".to_owned())
        })?;
    let kernel = match (shape.head_dim, shape.kv_format) {
        (256, KvFormat::Bf16) => BLOCK_SPARSE_GQA_TREE_BUF_TENSOR_HD256_BF16_R8_KERNEL,
        (256, KvFormat::Int8) => BLOCK_SPARSE_GQA_TREE_BUF_TENSOR_HD256_INT8_R8_KERNEL,
        _ => {
            return Err(GpuError::Encode(format!(
                "block_sparse_gqa_tree_buf_tensor_r8 requires head_dim=256 and Bf16/Int8 KV (got head_dim={}, kv_format={:?})",
                shape.head_dim, shape.kv_format
            )));
        }
    };
    if !encoder.supports_block_sparse_tensor() {
        return Err(GpuError::Encode(format!(
            "{kernel} requires Apple10+ Metal 4 block_sparse_tensor support"
        )));
    }
    ensure_disjoint_buffers(
        q,
        "block_sparse_gqa_tree_buf_tensor_r8.q",
        out,
        "block_sparse_gqa_tree_buf_tensor_r8.out",
    )?;
    ensure_disjoint_buffers(
        q,
        "block_sparse_gqa_tree_buf_tensor_r8.q",
        partial,
        "block_sparse_gqa_tree_buf_tensor_r8.partial",
    )?;
    ensure_disjoint_buffers(
        out,
        "block_sparse_gqa_tree_buf_tensor_r8.out",
        partial,
        "block_sparse_gqa_tree_buf_tensor_r8.partial",
    )?;
    if !shape.kv_row_bytes.is_multiple_of(16) {
        return Err(GpuError::Encode(format!(
            "block_sparse_gqa_tree_buf_tensor_r8 requires 16-byte aligned kv_row_bytes, got {}",
            shape.kv_row_bytes
        )));
    }
    check_span_align(q, 16, "block_sparse_gqa_tree_buf_tensor_r8.q")?;
    check_span_align(k_cache, 16, "block_sparse_gqa_tree_buf_tensor_r8.k_cache")?;
    check_span_align(v_cache, 16, "block_sparse_gqa_tree_buf_tensor_r8.v_cache")?;
    check_span_align(
        block_indices,
        4,
        "block_sparse_gqa_tree_buf_tensor_r8.block_indices",
    )?;
    check_span_align(
        query_ends,
        4,
        "block_sparse_gqa_tree_buf_tensor_r8.query_ends",
    )?;
    check_span_align(
        anc_masks_buf,
        4,
        "block_sparse_gqa_tree_buf_tensor_r8.anc_masks_buf",
    )?;
    check_span_align(out, 16, "block_sparse_gqa_tree_buf_tensor_r8.out")?;
    check_span_align(partial, 16, "block_sparse_gqa_tree_buf_tensor_r8.partial")?;
    if splits > 1 {
        check_span_align(meta, 8, "block_sparse_gqa_tree_buf_tensor_r8.meta")?;
    }

    let (q_bf16_off, lists_off, counts_off, list_stride, total_partial_bytes) =
        block_sparse_tree_r8_workspace_layout(shape, splits);

    let q_bytes = shape.tokens * shape.num_q_heads * shape.head_dim * size_of::<f32>();
    let kv_bytes = shape.cache_len * shape.kv_row_bytes;
    let blk_bytes = shape.tokens * shape.topk_blocks * size_of::<i32>();
    let qe_bytes = shape.tokens * size_of::<i32>();
    let mask_bytes = (anc_mask_offset + shape.tokens) * size_of::<u32>();
    check_min_bytes(q, q_bytes, "block_sparse_gqa_tree_buf_tensor_r8.q")?;
    check_min_bytes(
        k_cache,
        kv_bytes,
        "block_sparse_gqa_tree_buf_tensor_r8.k_cache",
    )?;
    check_min_bytes(
        v_cache,
        kv_bytes,
        "block_sparse_gqa_tree_buf_tensor_r8.v_cache",
    )?;
    if blk_bytes > 0 {
        check_min_bytes(
            block_indices,
            blk_bytes,
            "block_sparse_gqa_tree_buf_tensor_r8.block_indices",
        )?;
    }
    check_min_bytes(
        query_ends,
        qe_bytes,
        "block_sparse_gqa_tree_buf_tensor_r8.query_ends",
    )?;
    check_min_bytes(
        anc_masks_buf,
        mask_bytes,
        "block_sparse_gqa_tree_buf_tensor_r8.anc_masks_buf",
    )?;
    check_min_bytes(out, q_bytes, "block_sparse_gqa_tree_buf_tensor_r8.out")?;
    check_min_bytes(
        partial,
        total_partial_bytes,
        "block_sparse_gqa_tree_buf_tensor_r8.partial",
    )?;
    if splits > 1 {
        let split_slots = splits * shape.tokens * shape.num_q_heads;
        check_min_bytes(
            meta,
            block_sparse_split_meta_bytes(split_slots),
            "block_sparse_gqa_tree_buf_tensor_r8.meta",
        )?;
    }

    let gqa = shape.num_q_heads / shape.num_kv_heads;
    let q_groups = gqa.div_ceil(BLOCK_SPARSE_TENSOR_R8_GQA_GROUP);
    let num_tiles = shape.tokens.div_ceil(BLOCK_SPARSE_TENSOR_R8_TILE_ROWS);
    let kv_groups = shape.num_kv_heads * q_groups;

    // 1. Pack FP32 `q` into tile-contiguous RNE BF16 `[num_tiles, kv_groups, 64, 256]`.
    let qpack_params = BlockSparseQPackR8Params {
        tokens: shape.tokens as u32,
        num_q_heads: shape.num_q_heads as u32,
        num_kv_heads: shape.num_kv_heads as u32,
        head_dim: shape.head_dim as u32,
        q_groups: q_groups as u32,
    };
    encoder.bind(0, q);
    encoder.bind_at(1, partial, q_bf16_off);
    encoder.set_bytes(2, qpack_params.as_bytes());
    encoder.dispatch_threadgroups(
        BLOCK_SPARSE_Q_BF16_R8_KERNEL,
        kv_groups,
        num_tiles,
        BLOCK_SPARSE_TENSOR_R8_TG_THREADS,
    )?;

    // 2. Union top-k prefix blocks + speculative tree tail blocks per 8-row tile.
    let list_params = BlockSparseTileListR8Params {
        tokens: shape.tokens as u32,
        topk_blocks: shape.topk_blocks as u32,
        block_size: shape.block_size as u32,
        cache_len: shape.cache_len as u32,
        list_stride: list_stride as u32,
        tree_base_plus1,
    };
    encoder.bind(0, block_indices);
    encoder.bind(1, query_ends);
    encoder.bind_at(2, partial, lists_off);
    encoder.bind_at(3, partial, counts_off);
    encoder.set_bytes(4, list_params.as_bytes());
    encoder.dispatch_threadgroups(
        BLOCK_SPARSE_TILE_LIST_R8_KERNEL,
        num_tiles,
        1,
        BLOCK_SPARSE_TENSOR_R8_TG_THREADS,
    )?;

    // 3. Execute `execution_simdgroups<8>` `64 x 32 x 256` tree-masked sparse GQA.
    let dst_buf = if splits == 1 { out } else { partial };
    let r8_params = BlockSparseGqaTreeBufR8Params {
        tokens: shape.tokens as u32,
        num_q_heads: shape.num_q_heads as u32,
        num_kv_heads: shape.num_kv_heads as u32,
        head_dim: shape.head_dim as u32,
        block_size: shape.block_size as u32,
        cache_len: shape.cache_len as u32,
        kv_row_bytes: shape.kv_row_bytes as u32,
        kv_scales_offset: shape.kv_scales_offset as u32,
        splits: splits as u32,
        q_groups: q_groups as u32,
        list_stride: list_stride as u32,
        scale: shape.scale,
        tree_base: tree_base as u32,
        anc_mask_offset: anc_mask_offset as u32,
        pad0: 0,
        pad1: 0,
    };

    encoder.bind_at(0, partial, q_bf16_off);
    encoder.bind(1, k_cache);
    encoder.bind(2, v_cache);
    encoder.bind_at(3, partial, lists_off);
    encoder.bind_at(4, partial, counts_off);
    encoder.bind(5, query_ends);
    encoder.bind(6, dst_buf);
    encoder.bind(7, meta);
    encoder.set_bytes(8, r8_params.as_bytes());
    encoder.bind(9, anc_masks_buf);
    encoder.dispatch_threadgroups(
        kernel,
        splits * kv_groups,
        num_tiles,
        BLOCK_SPARSE_TENSOR_R8_TG_THREADS,
    )?;

    if splits > 1 {
        encode_block_sparse_gqa_combine(
            encoder,
            shape.tokens,
            shape.num_q_heads,
            shape.head_dim,
            splits,
            partial,
            meta,
            out,
        )?;
    }
    Ok(())
}

metal_params! {
    #[allow(dead_code)]
    struct BlockSparseGqaTreeBufParams {
        tokens: u32,
        num_q_heads: u32,
        num_kv_heads: u32,
        head_dim: u32,
        topk_blocks: u32,
        block_size: u32,
        cache_len: u32,
        kv_row_bytes: u32,
        kv_scales_offset: u32,
        splits: u32,
        blocks_per_split: u32,
        scale: f32,
        tree_base: u32,
        anc_mask_offset: u32,
        pad0: u32,
        pad1: u32,
    }
}

/// GPU-buffer ancestor-mask variant of [`encode_block_sparse_gqa_tree_direct`]
/// reading `anc_masks_buf[anc_mask_offset..anc_mask_offset + shape.tokens]`
/// directly on GPU for `1-sync` speculative tree verification.
#[allow(clippy::too_many_arguments)]
pub fn encode_block_sparse_gqa_tree_buf_direct(
    encoder: &Encoder<'_>,
    shape: BlockSparseGqaDirectShape,
    tree_base: usize,
    anc_masks_buf: &Buffer,
    anc_mask_offset: usize,
    q: &Buffer,
    k_cache: &Buffer,
    v_cache: &Buffer,
    block_indices: &Buffer,
    query_ends: &Buffer,
    out: &Buffer,
    partial: &Buffer,
    meta: &Buffer,
    max_split_slots: usize,
) -> Result<(), GpuError> {
    if shape.tokens == 0 || shape.tokens > 16 {
        return Err(GpuError::Encode(format!(
            "block_sparse_gqa_tree_buf requires 1..=16 tokens, got {}",
            shape.tokens
        )));
    }
    let q_bytes = shape.tokens * shape.num_q_heads * shape.head_dim * size_of::<f32>();
    let kv_bytes = shape.cache_len * shape.kv_row_bytes;
    let bi_bytes = shape.tokens * shape.topk_blocks * size_of::<i32>();
    let qe_bytes = shape.tokens * size_of::<i32>();
    let mask_bytes = (anc_mask_offset + shape.tokens) * size_of::<u32>();
    check_min_bytes(q, q_bytes, "block_sparse_gqa_tree_buf.q")?;
    check_min_bytes(k_cache, kv_bytes, "block_sparse_gqa_tree_buf.k_cache")?;
    check_min_bytes(v_cache, kv_bytes, "block_sparse_gqa_tree_buf.v_cache")?;
    check_min_bytes(
        block_indices,
        bi_bytes,
        "block_sparse_gqa_tree_buf.block_indices",
    )?;
    check_min_bytes(query_ends, qe_bytes, "block_sparse_gqa_tree_buf.query_ends")?;
    check_min_bytes(out, q_bytes, "block_sparse_gqa_tree_buf.out")?;
    check_min_bytes(
        anc_masks_buf,
        mask_bytes,
        "block_sparse_gqa_tree_buf.anc_masks_buf",
    )?;

    let gqa = shape.num_q_heads / shape.num_kv_heads;
    let qh_slots = shape.tokens * shape.num_q_heads;
    let max_splits = max_split_slots.checked_div(qh_slots).unwrap_or(1).max(1);

    // 8-row tile-union `r8` Metal 4 TensorOps tree verify (`tokens >= 2`, `HD = 256`,
    // `Bf16`/`Int8`): unions prefix KV blocks across up to `8` tree query rows so Int8/BF16
    // KV is read & dequantized once per tile instead of `M_tok` times.
    let r8_kernel = match (shape.head_dim, shape.kv_format) {
        (256, KvFormat::Bf16) => Some(BLOCK_SPARSE_GQA_TREE_BUF_TENSOR_HD256_BF16_R8_KERNEL),
        (256, KvFormat::Int8) => Some(BLOCK_SPARSE_GQA_TREE_BUF_TENSOR_HD256_INT8_R8_KERNEL),
        _ => None,
    };
    if shape.tokens >= 2
        && gqa >= 4
        && encoder.supports_block_sparse_tensor()
        && shape.kv_row_bytes.is_multiple_of(16)
        && u32::try_from(tree_base)
            .ok()
            .and_then(|v| v.checked_add(1))
            .is_some()
        && r8_kernel.is_some_and(|k| {
            let dev = encoder.device();
            dev.max_threads_per_threadgroup(k)
                .is_some_and(|m| m >= BLOCK_SPARSE_TENSOR_R8_TG_THREADS)
                && dev
                    .max_threads_per_threadgroup(BLOCK_SPARSE_Q_BF16_R8_KERNEL)
                    .is_some_and(|m| m >= BLOCK_SPARSE_TENSOR_R8_TG_THREADS)
                && dev
                    .max_threads_per_threadgroup(BLOCK_SPARSE_TILE_LIST_R8_KERNEL)
                    .is_some_and(|m| m >= BLOCK_SPARSE_TENSOR_R8_TG_THREADS)
        })
    {
        let r8_aligned = ensure_disjoint_buffers(q, "q", out, "out").is_ok()
            && ensure_disjoint_buffers(q, "q", partial, "partial").is_ok()
            && ensure_disjoint_buffers(out, "out", partial, "partial").is_ok()
            && q.span.start().is_multiple_of(16)
            && k_cache.span.start().is_multiple_of(16)
            && v_cache.span.start().is_multiple_of(16)
            && block_indices.span.start().is_multiple_of(4)
            && query_ends.span.start().is_multiple_of(4)
            && anc_masks_buf.span.start().is_multiple_of(4)
            && out.span.start().is_multiple_of(16)
            && partial.span.start().is_multiple_of(16);
        let r8_ws_only = block_sparse_tree_r8_partial_bytes(shape, 1);
        if r8_aligned && partial.len() >= r8_ws_only {
            let per_split_bytes = block_sparse_split_partial_bytes(qh_slots, shape.head_dim)
                .next_multiple_of(16)
                .max(1);
            let max_splits_by_partial = if partial.len() > r8_ws_only {
                ((partial.len() - r8_ws_only) / per_split_bytes).max(1)
            } else {
                1
            };
            let max_splits_by_meta = if meta.span.start().is_multiple_of(8) {
                let per_split_meta = block_sparse_split_meta_bytes(qh_slots).max(1);
                (meta.len() / per_split_meta).max(1)
            } else {
                1
            };
            let eff_max_splits = max_splits
                .min(max_splits_by_partial)
                .min(max_splits_by_meta)
                .max(1);
            let (mut splits, _) = plan_block_sparse_splits_r8(shape, eff_max_splits);
            if splits > 1
                && (block_sparse_tree_r8_partial_bytes(shape, splits) > partial.len()
                    || !meta.span.start().is_multiple_of(8)
                    || meta.len() < block_sparse_split_meta_bytes(splits * qh_slots))
            {
                splits = 1;
            }
            return encode_block_sparse_gqa_tree_buf_tensor_r8(
                encoder,
                shape,
                tree_base,
                anc_masks_buf,
                anc_mask_offset,
                q,
                k_cache,
                v_cache,
                block_indices,
                query_ends,
                out,
                partial,
                meta,
                splits,
            );
        }
    }

    let tensor_kernel = match (shape.head_dim, shape.kv_format) {
        (256, KvFormat::Bf16) => Some(BLOCK_SPARSE_GQA_TREE_BUF_TENSOR_HD256_BF16_KERNEL),
        (256, KvFormat::Int8) => Some(BLOCK_SPARSE_GQA_TREE_BUF_TENSOR_HD256_INT8_KERNEL),
        (128, KvFormat::Bf16) => Some(BLOCK_SPARSE_GQA_TREE_BUF_TENSOR_HD128_BF16_KERNEL),
        (128, KvFormat::Int8) => Some(BLOCK_SPARSE_GQA_TREE_BUF_TENSOR_HD128_INT8_KERNEL),
        _ => None,
    };
    let use_tensor = gqa >= 4
        && shape.kv_row_bytes.is_multiple_of(16)
        && k_cache.span.start().is_multiple_of(16)
        && v_cache.span.start().is_multiple_of(16)
        && tensor_kernel.is_some_and(|k| {
            encoder
                .device()
                .max_threads_per_threadgroup(k)
                .is_some_and(|m| m >= 128)
        })
        && encoder.supports_block_sparse_tensor();

    let (splits, blocks_per_split) =
        plan_block_sparse_splits(shape, if use_tensor { 16 } else { 8 }, max_splits);

    if splits > 1 {
        let slots = splits * qh_slots;
        check_min_bytes(
            partial,
            block_sparse_split_partial_bytes(slots, shape.head_dim),
            "block_sparse_gqa_tree_buf.partial",
        )?;
        check_min_bytes(
            meta,
            block_sparse_split_meta_bytes(slots),
            "block_sparse_gqa_tree_buf.meta",
        )?;
    }

    let params = BlockSparseGqaTreeBufParams {
        tokens: shape.tokens as u32,
        num_q_heads: shape.num_q_heads as u32,
        num_kv_heads: shape.num_kv_heads as u32,
        head_dim: shape.head_dim as u32,
        topk_blocks: shape.topk_blocks as u32,
        block_size: shape.block_size as u32,
        cache_len: shape.cache_len as u32,
        kv_row_bytes: shape.kv_row_bytes as u32,
        kv_scales_offset: shape.kv_scales_offset as u32,
        splits: splits as u32,
        blocks_per_split: blocks_per_split as u32,
        scale: shape.scale,
        tree_base: tree_base as u32,
        anc_mask_offset: anc_mask_offset as u32,
        pad0: 0,
        pad1: 0,
    };

    let dst_buf = if splits == 1 { out } else { partial };
    encoder.bind(0, q);
    encoder.bind(1, k_cache);
    encoder.bind(2, v_cache);
    encoder.bind(3, block_indices);
    encoder.bind(4, query_ends);
    encoder.bind(5, dst_buf);
    encoder.bind(6, meta);
    encoder.set_bytes(7, params.as_bytes());
    encoder.bind(8, anc_masks_buf);

    if use_tensor {
        let kernel = tensor_kernel.expect("checked Some above");
        let q_groups = gqa.div_ceil(16);
        let threads = (shape.head_dim / 64) * SIMDGROUP_WIDTH;
        encoder.dispatch_threadgroups(
            kernel,
            shape.num_kv_heads * q_groups,
            shape.tokens * splits,
            threads,
        )?;
    } else {
        let kernel = match shape.kv_format {
            KvFormat::Fp32 => BLOCK_SPARSE_GQA_TREE_BUF_SPLIT_FP32_KERNEL,
            KvFormat::Bf16 => BLOCK_SPARSE_GQA_TREE_BUF_SPLIT_BF16_KERNEL,
            KvFormat::Int8 => BLOCK_SPARSE_GQA_TREE_BUF_SPLIT_INT8_KERNEL,
            KvFormat::HqK4V3 => {
                return Err(GpuError::Encode(
                    "block_sparse_gqa_tree_buf_split does not support KvFormat::HqK4V3".into(),
                ));
            }
        };
        encoder.dispatch_threadgroups(
            kernel,
            shape.num_q_heads,
            shape.tokens * splits,
            BLOCK_SPARSE_TG_THREADS,
        )?;
    }

    if splits > 1 {
        encode_block_sparse_gqa_combine(
            encoder,
            shape.tokens,
            shape.num_q_heads,
            shape.head_dim,
            splits,
            partial,
            meta,
            out,
        )?;
    }

    Ok(())
}

metal_params! {
    #[allow(dead_code)]
    struct TreeVerifyPrepParams {
        src_offset: u32,
        tokens: u32,
        old_seq_len: u32,
        ple_kernel_size: u32,
        ple_dilation: u32,
        ple_state_len: u32,
        pad0: u32,
        pad1: u32,
    }
}

/// Parameters for [`encode_tree_verify_prep_gpu`].
#[derive(Debug, Clone, Copy)]
pub struct TreeVerifyPrepShape {
    pub src_offset: usize,
    pub tokens: usize,
    pub old_seq_len: usize,
    pub ple_kernel_size: usize,
    pub ple_dilation: usize,
    pub ple_state_len: usize,
}

/// Prepare per-lane GPU tree-verify metadata (`parents`, 3D MRoPE `positions`,
/// 4-tap GDN causal conv indices, and optional dilated PLE causal conv indices)
/// directly from GPU-resident `verify_parent` and `verify_depths` buffers.
#[allow(clippy::too_many_arguments)]
pub fn encode_tree_verify_prep_gpu(
    encoder: &Encoder<'_>,
    shape: TreeVerifyPrepShape,
    src_parents: &Buffer,
    src_depths: &Buffer,
    dst_parents: &Buffer,
    dst_positions: &Buffer,
    dst_gdn_conv_idx: &Buffer,
    dst_ple_conv_idx: &Buffer,
) -> Result<(), GpuError> {
    if shape.tokens == 0 || shape.tokens > 16 {
        return Err(GpuError::Encode(format!(
            "tree_verify_prep_gpu requires 1..=16 tokens, got {}",
            shape.tokens
        )));
    }
    let src_need = (shape.src_offset + shape.tokens) * size_of::<u32>();
    check_min_bytes(src_parents, src_need, "tree_verify_prep_gpu.src_parents")?;
    check_min_bytes(src_depths, src_need, "tree_verify_prep_gpu.src_depths")?;
    check_min_bytes(
        dst_parents,
        shape.tokens * size_of::<i32>(),
        "tree_verify_prep_gpu.dst_parents",
    )?;
    check_min_bytes(
        dst_positions,
        (shape.old_seq_len + shape.tokens) * 3 * size_of::<i32>(),
        "tree_verify_prep_gpu.dst_positions",
    )?;
    check_min_bytes(
        dst_gdn_conv_idx,
        shape.tokens * 4 * size_of::<i32>(),
        "tree_verify_prep_gpu.dst_gdn_conv_idx",
    )?;
    if shape.ple_kernel_size > 0 {
        check_min_bytes(
            dst_ple_conv_idx,
            shape.tokens * shape.ple_kernel_size * size_of::<i32>(),
            "tree_verify_prep_gpu.dst_ple_conv_idx",
        )?;
    }

    let params = TreeVerifyPrepParams {
        src_offset: shape.src_offset as u32,
        tokens: shape.tokens as u32,
        old_seq_len: shape.old_seq_len as u32,
        ple_kernel_size: shape.ple_kernel_size as u32,
        ple_dilation: shape.ple_dilation as u32,
        ple_state_len: shape.ple_state_len as u32,
        pad0: 0,
        pad1: 0,
    };

    encoder.bind(0, src_parents);
    encoder.bind(1, src_depths);
    encoder.bind(2, dst_parents);
    encoder.bind(3, dst_positions);
    encoder.bind(4, dst_gdn_conv_idx);
    encoder.bind(5, dst_ple_conv_idx);
    encoder.set_bytes(6, params.as_bytes());
    encoder.dispatch_threadgroups(TREE_VERIFY_PREP_GPU_KERNEL, 1, 1, SIMDGROUP_WIDTH)
}

/// Maximum concurrent lanes handled by multi-lane batched QSA verify kernels.
pub const MAX_QSA_BATCHED_VERIFY_LANES: usize = 8;

/// Maximum GDN pending slabs compacted in one `gdn_compact_tree_pending_batched30` launch.
pub const MAX_GDN_COMPACT_BATCHED_SLABS: usize = 30;

/// Maximum QSA layers compacted in one `qsa_compact_tree_kv_batched10` launch.
pub const MAX_QSA_COMPACT_BATCHED_LAYERS: usize = 10;

/// Per-lane descriptor for [`encode_block_indexer_q_f32_mrope_bf16_batched8`].
pub struct BlockIndexerQPrepLane<'a> {
    pub row_offset: usize,
    pub tokens: usize,
    pub pos_offset: usize,
    pub positions: &'a Buffer,
}

metal_params! {
    #[allow(dead_code)]
    struct BlockIndexerQPrepBatched8Params {
        num_lanes: u32,
        num_heads: u32,
        head_dim: u32,
        rotary_dim: u32,
        theta_base: f32,
        pad0: u32,
        /// Per-lane `[row_offset, tokens, pos_offset, pad0]` matching `BlockIndexerQPrepLaneDesc`.
        lanes: [[u32; 4]; MAX_QSA_BATCHED_VERIFY_LANES],
    }
}

/// Encode batched multi-lane (`<= 8` lanes) prenormed FP32 -> BF16 interleaved 3D MRoPE
/// for block-indexer queries (`block_indexer_q_f32_mrope_bf16_batched8`).
#[allow(clippy::too_many_arguments)]
pub fn encode_block_indexer_q_f32_mrope_bf16_batched8(
    encoder: &Encoder<'_>,
    num_heads: usize,
    head_dim: usize,
    rotary_dim: usize,
    theta_base: f32,
    q_norm: &super::activation::F32Act,
    mrope_selector: &Buffer,
    q_out: &super::activation::RawBf16Act,
    lanes: &[BlockIndexerQPrepLane<'_>],
) -> Result<(), GpuError> {
    if lanes.is_empty() || lanes.len() > MAX_QSA_BATCHED_VERIFY_LANES {
        return Err(GpuError::Encode(format!(
            "block_indexer_q_f32_mrope_bf16_batched8 requires 1..={MAX_QSA_BATCHED_VERIFY_LANES} lanes, got {}",
            lanes.len()
        )));
    }
    if !encoder.supports_block_sparse_tensor() {
        return Err(GpuError::Encode(
            "block_indexer_q_f32_mrope_bf16_batched8 requires Apple10+ Metal 4 block_sparse_tensor support"
                .to_owned(),
        ));
    }
    if num_heads == 0
        || head_dim == 0
        || head_dim > 256
        || rotary_dim > head_dim
        || !rotary_dim.is_multiple_of(2)
    {
        return Err(GpuError::Encode(format!(
            "block_indexer_q_f32_mrope_bf16_batched8 invalid head geometry (num_heads={num_heads}, head_dim={head_dim}, rotary_dim={rotary_dim})"
        )));
    }
    let expected_cols = num_heads * head_dim;
    if q_norm.cols() != expected_cols || q_out.cols() != expected_cols {
        return Err(GpuError::Encode(format!(
            "block_indexer_q_f32_mrope_bf16_batched8 col mismatch (q_norm={}, q_out={}, expected={expected_cols})",
            q_norm.cols(),
            q_out.cols()
        )));
    }
    ensure_disjoint_buffers(
        q_norm.buf(),
        "block_indexer_q_f32_mrope_bf16_batched8.q_norm",
        q_out.buf(),
        "block_indexer_q_f32_mrope_bf16_batched8.q_out",
    )?;
    check_span_align(
        q_norm.buf(),
        4,
        "block_indexer_q_f32_mrope_bf16_batched8.q_norm",
    )?;
    check_span_align(
        q_out.buf(),
        2,
        "block_indexer_q_f32_mrope_bf16_batched8.q_out",
    )?;
    check_min_bytes(
        mrope_selector,
        rotary_dim / 2,
        "block_indexer_q_f32_mrope_bf16_batched8.mrope_selector",
    )?;

    let mut lane_descs = [[0u32; 4]; MAX_QSA_BATCHED_VERIFY_LANES];
    let mut max_tokens = 0usize;
    for (i, lane) in lanes.iter().enumerate() {
        let end_row = lane.row_offset.checked_add(lane.tokens).ok_or_else(|| {
            GpuError::Encode("block_indexer_q_f32_mrope_bf16_batched8 row overflow".to_owned())
        })?;
        if end_row > q_norm.rows() || end_row > q_out.rows() {
            return Err(GpuError::Encode(format!(
                "block_indexer_q_f32_mrope_bf16_batched8 lane {i} rows [{}, {end_row}) out of bounds",
                lane.row_offset
            )));
        }
        if lane.tokens > 0 {
            check_min_bytes(
                lane.positions,
                (lane.pos_offset + lane.tokens) * 3 * size_of::<i32>(),
                "block_indexer_q_f32_mrope_bf16_batched8.positions",
            )?;
        }
        max_tokens = max_tokens.max(lane.tokens);
        lane_descs[i] = [
            lane.row_offset as u32,
            lane.tokens as u32,
            lane.pos_offset as u32,
            0,
        ];
    }
    if max_tokens == 0 {
        return Ok(());
    }
    let params = BlockIndexerQPrepBatched8Params {
        num_lanes: lanes.len() as u32,
        num_heads: num_heads as u32,
        head_dim: head_dim as u32,
        rotary_dim: rotary_dim as u32,
        theta_base,
        pad0: 0,
        lanes: lane_descs,
    };

    encoder.bind(0, q_norm.buf());
    encoder.bind(1, mrope_selector);
    encoder.bind(2, q_out.buf());
    for i in 0..MAX_QSA_BATCHED_VERIFY_LANES {
        let pos_buf = lanes.get(i).map_or(lanes[0].positions, |l| l.positions);
        encoder.bind(3 + i, pos_buf);
    }
    encoder.set_inline_bytes(11, params.as_bytes());
    let tg_threads = head_dim
        .clamp(SIMDGROUP_WIDTH, 256)
        .next_power_of_two()
        .min(256);
    encoder.dispatch_threadgroups_3d(
        BLOCK_INDEXER_Q_F32_MROPE_BF16_BATCHED8_KERNEL,
        num_heads,
        max_tokens,
        lanes.len(),
        tg_threads,
    )
}

/// Per-lane descriptor for [`encode_block_indexer_score_bf16_batched8`].
pub struct BlockIndexerScoreBf16Lane<'a> {
    pub row_offset: usize,
    pub tokens: usize,
    pub num_blocks: usize,
    pub query_offset: usize,
    pub pooled_k: &'a super::activation::RawBf16Act,
}

metal_params! {
    #[allow(dead_code)]
    struct BlockIndexerScoreBatched8Params {
        num_lanes: u32,
        num_heads: u32,
        head_dim: u32,
        block_size: u32,
        score_stride: u32,
        inv_sqrt_dim: f32,
        /// Per-lane `[row_offset, tokens, num_blocks, query_offset]` matching `BlockIndexerScoreLaneDesc`.
        lanes: [[u32; 4]; MAX_QSA_BATCHED_VERIFY_LANES],
    }
}

/// Encode batched multi-lane (`<= 8` lanes) BF16 block indexer scoring
/// (`block_indexer_score_bf16_batched8`).
#[allow(clippy::too_many_arguments)]
pub fn encode_block_indexer_score_bf16_batched8(
    encoder: &Encoder<'_>,
    num_heads: usize,
    head_dim: usize,
    block_size: usize,
    score_stride: usize,
    q: &super::activation::RawBf16Act,
    scores_out: &Buffer,
    lanes: &[BlockIndexerScoreBf16Lane<'_>],
) -> Result<(), GpuError> {
    if lanes.is_empty() || lanes.len() > MAX_QSA_BATCHED_VERIFY_LANES {
        return Err(GpuError::Encode(format!(
            "block_indexer_score_bf16_batched8 requires 1..={MAX_QSA_BATCHED_VERIFY_LANES} lanes, got {}",
            lanes.len()
        )));
    }
    if !encoder.supports_block_sparse_tensor() {
        return Err(GpuError::Encode(
            "block_indexer_score_bf16_batched8 requires Apple10+ Metal 4 block_sparse_tensor support"
                .to_owned(),
        ));
    }
    if num_heads == 0 || head_dim == 0 || block_size == 0 {
        return Err(GpuError::Encode(
            "block_indexer_score_bf16_batched8 invalid zero geometry".to_owned(),
        ));
    }
    check_span_align(q.buf(), 16, "block_indexer_score_bf16_batched8.q")?;
    check_span_align(scores_out, 4, "block_indexer_score_bf16_batched8.scores")?;
    let expected_q_cols = num_heads * head_dim;
    if q.cols() != expected_q_cols {
        return Err(GpuError::Encode(format!(
            "block_indexer_score_bf16_batched8.q cols {} != {expected_q_cols}",
            q.cols()
        )));
    }

    let inv_sqrt_dim = 1.0f32 / (head_dim as f32).sqrt();
    let mut lane_descs = [[0u32; 4]; MAX_QSA_BATCHED_VERIFY_LANES];
    let mut max_tokens = 0usize;
    let mut max_blocks = 0usize;
    let mut max_end_row = 0usize;
    for (i, lane) in lanes.iter().enumerate() {
        if lane.num_blocks > score_stride {
            return Err(GpuError::Encode(format!(
                "block_indexer_score_bf16_batched8 lane {i} num_blocks ({}) > score_stride ({score_stride})",
                lane.num_blocks
            )));
        }
        let end_row = lane.row_offset + lane.tokens;
        if end_row > q.rows() {
            return Err(GpuError::Encode(format!(
                "block_indexer_score_bf16_batched8 lane {i} rows [{}, {end_row}) exceed q.rows() {}",
                lane.row_offset,
                q.rows()
            )));
        }
        check_span_align(
            lane.pooled_k.buf(),
            16,
            "block_indexer_score_bf16_batched8.pooled_k",
        )?;
        if lane.num_blocks > 0
            && (lane.pooled_k.rows() < lane.num_blocks || lane.pooled_k.cols() < head_dim)
        {
            return Err(GpuError::Encode(format!(
                "block_indexer_score_bf16_batched8 lane {i} pooled_k shape [{} x {}] < [{} x {head_dim}]",
                lane.pooled_k.rows(),
                lane.pooled_k.cols(),
                lane.num_blocks
            )));
        }
        max_tokens = max_tokens.max(lane.tokens);
        max_blocks = max_blocks.max(lane.num_blocks);
        max_end_row = max_end_row.max(end_row);
        lane_descs[i] = [
            lane.row_offset as u32,
            lane.tokens as u32,
            lane.num_blocks as u32,
            lane.query_offset as u32,
        ];
    }
    if max_tokens == 0 || max_blocks == 0 {
        return Ok(());
    }
    check_min_bytes(
        scores_out,
        max_end_row * score_stride * size_of::<f32>(),
        "block_indexer_score_bf16_batched8.scores",
    )?;
    let params = BlockIndexerScoreBatched8Params {
        num_lanes: lanes.len() as u32,
        num_heads: num_heads as u32,
        head_dim: head_dim as u32,
        block_size: block_size as u32,
        score_stride: score_stride as u32,
        inv_sqrt_dim,
        lanes: lane_descs,
    };

    encoder.bind(0, q.buf());
    encoder.bind(1, scores_out);
    for i in 0..MAX_QSA_BATCHED_VERIFY_LANES {
        let pk_buf = lanes
            .get(i)
            .map_or(lanes[0].pooled_k.buf(), |l| l.pooled_k.buf());
        encoder.bind(2 + i, pk_buf);
    }
    encoder.set_inline_bytes(10, params.as_bytes());
    encoder.dispatch_threadgroups_3d(
        BLOCK_INDEXER_SCORE_BF16_BATCHED8_KERNEL,
        max_blocks.div_ceil(4),
        max_tokens,
        lanes.len(),
        SIMDGROUP_WIDTH,
    )
}

/// Per-lane descriptor for [`encode_block_indexer_topk_batched8`].
#[derive(Debug, Clone, Copy)]
pub struct BlockIndexerTopkLane {
    pub row_offset: usize,
    pub tokens: usize,
    pub num_blocks: usize,
    pub topk_blocks: usize,
    pub query_offset: usize,
    pub dense_only: bool,
}

metal_params! {
    #[allow(dead_code)]
    struct BlockIndexerTopkBatched8Params {
        num_lanes: u32,
        block_size: u32,
        score_stride: u32,
        topk_stride: u32,
        /// Per-lane `[row_offset, tokens, num_blocks, topk_blocks, query_offset, flags]` matching `BlockIndexerTopkLaneDesc`.
        lanes: [[u32; 6]; MAX_QSA_BATCHED_VERIFY_LANES],
    }
}

/// Encode batched multi-lane (`<= 8` lanes) zero-sync GPU top-K causal block selection
/// (`block_indexer_topk_batched8`).
#[allow(clippy::too_many_arguments)]
pub fn encode_block_indexer_topk_batched8(
    encoder: &Encoder<'_>,
    block_size: usize,
    score_stride: usize,
    topk_stride: usize,
    scores: &Buffer,
    block_indices_out: &Buffer,
    query_ends_out: &Buffer,
    lanes: &[BlockIndexerTopkLane],
) -> Result<(), GpuError> {
    if lanes.is_empty() || lanes.len() > MAX_QSA_BATCHED_VERIFY_LANES {
        return Err(GpuError::Encode(format!(
            "block_indexer_topk_batched8 requires 1..={MAX_QSA_BATCHED_VERIFY_LANES} lanes, got {}",
            lanes.len()
        )));
    }
    if block_size == 0 || topk_stride == 0 {
        return Err(GpuError::Encode(
            "block_indexer_topk_batched8 requires non-zero block_size and topk_stride".to_owned(),
        ));
    }
    let mut lane_descs = [[0u32; 6]; MAX_QSA_BATCHED_VERIFY_LANES];
    let mut max_tokens = 0usize;
    let mut max_end_row = 0usize;
    let mut any_sparse = false;
    for (i, lane) in lanes.iter().enumerate() {
        if lane.topk_blocks == 0 || lane.topk_blocks > topk_stride {
            return Err(GpuError::Encode(format!(
                "block_indexer_topk_batched8 lane {i} invalid topk_blocks={} (stride={topk_stride})",
                lane.topk_blocks
            )));
        }
        if !lane.dense_only && lane.num_blocks > score_stride {
            return Err(GpuError::Encode(format!(
                "block_indexer_topk_batched8 lane {i} num_blocks={} > score_stride={score_stride}",
                lane.num_blocks
            )));
        }
        let end_row = lane.row_offset + lane.tokens;
        max_tokens = max_tokens.max(lane.tokens);
        max_end_row = max_end_row.max(end_row);
        if !lane.dense_only && lane.num_blocks > 0 {
            any_sparse = true;
        }
        let flags = if lane.dense_only { 1u32 } else { 0u32 };
        lane_descs[i] = [
            lane.row_offset as u32,
            lane.tokens as u32,
            lane.num_blocks as u32,
            lane.topk_blocks as u32,
            lane.query_offset as u32,
            flags,
        ];
    }
    if max_tokens == 0 {
        return Ok(());
    }
    if any_sparse {
        check_min_bytes(
            scores,
            max_end_row * score_stride * size_of::<f32>(),
            "block_indexer_topk_batched8.scores",
        )?;
    }
    check_min_bytes(
        block_indices_out,
        max_end_row * topk_stride * size_of::<i32>(),
        "block_indexer_topk_batched8.block_indices",
    )?;
    check_min_bytes(
        query_ends_out,
        max_end_row * size_of::<i32>(),
        "block_indexer_topk_batched8.query_ends",
    )?;
    let params = BlockIndexerTopkBatched8Params {
        num_lanes: lanes.len() as u32,
        block_size: block_size as u32,
        score_stride: score_stride as u32,
        topk_stride: topk_stride as u32,
        lanes: lane_descs,
    };

    encoder.bind(0, scores);
    encoder.bind(1, block_indices_out);
    encoder.bind(2, query_ends_out);
    encoder.set_inline_bytes(3, params.as_bytes());
    encoder.dispatch_threadgroups(
        BLOCK_INDEXER_TOPK_BATCHED8_KERNEL,
        max_tokens,
        lanes.len(),
        256,
    )
}

/// Per-lane descriptor for [`encode_block_sparse_gqa_tree_buf_tensor_r8_batched8`].
pub struct BlockSparseTreeBufR8Lane<'a> {
    pub row_offset: usize,
    pub tokens: usize,
    /// Prefix blocks to read from `block_indices` (`0` when `active_blocks == 0`).
    pub topk_blocks: usize,
    pub cache_len: usize,
    pub tree_base: usize,
    pub anc_mask_offset: usize,
    pub k_cache: &'a Buffer,
    pub v_cache: &'a Buffer,
    pub anc_masks_buf: &'a Buffer,
}

/// Shared geometry for [`encode_block_sparse_gqa_tree_buf_tensor_r8_batched8`].
#[derive(Debug, Clone, Copy)]
pub struct BlockSparseTreeBufR8Batched8Config {
    pub num_q_heads: usize,
    pub num_kv_heads: usize,
    pub head_dim: usize,
    pub block_size: usize,
    pub topk_stride: usize,
    pub kv_format: KvFormat,
    pub kv_row_bytes: usize,
    pub kv_scales_offset: usize,
    pub scale: f32,
}

/// Workspace byte offsets inside `partial` for
/// [`encode_block_sparse_gqa_tree_buf_tensor_r8_batched8`].
pub struct BlockSparseTreeR8Batched8Workspace {
    pub total_split_slots: usize,
    pub lane_partial_slot_bases: [usize; MAX_QSA_BATCHED_VERIFY_LANES],
    pub lane_tile_q_elems: usize,
    pub max_tiles_per_lane: usize,
    pub list_stride: usize,
    pub q_bf16_off: usize,
    pub lists_off: usize,
    pub counts_off: usize,
    pub total_partial_bytes: usize,
}

/// Compute non-overlapping 16-byte-aligned workspace offsets inside `partial` for
/// [`encode_block_sparse_gqa_tree_buf_tensor_r8_batched8`].
pub fn block_sparse_tree_r8_batched8_workspace_layout(
    cfg: BlockSparseTreeBufR8Batched8Config,
    lanes: &[BlockSparseTreeBufR8Lane<'_>],
    splits: usize,
) -> BlockSparseTreeR8Batched8Workspace {
    let gqa = cfg.num_q_heads / cfg.num_kv_heads.max(1);
    let q_groups = gqa.div_ceil(BLOCK_SPARSE_TENSOR_R8_GQA_GROUP);
    let kv_groups = cfg.num_kv_heads * q_groups;
    let mut max_tiles_per_lane = 1usize;
    let mut max_list_stride = 1usize;
    let mut lane_partial_slot_bases = [0usize; MAX_QSA_BATCHED_VERIFY_LANES];
    let mut total_split_slots = 0usize;
    for (i, lane) in lanes.iter().enumerate() {
        let tiles = lane
            .tokens
            .div_ceil(BLOCK_SPARSE_TENSOR_R8_TILE_ROWS)
            .max(1);
        max_tiles_per_lane = max_tiles_per_lane.max(tiles);
        let tile_cap = lane
            .topk_blocks
            .saturating_mul(BLOCK_SPARSE_TENSOR_R8_TILE_ROWS)
            .saturating_add(16usize.div_ceil(cfg.block_size.max(1)))
            .saturating_add(BLOCK_SPARSE_TENSOR_R8_TILE_ROWS);
        let cache_blocks = lane.cache_len.div_ceil(cfg.block_size.max(1));
        max_list_stride = max_list_stride.max(tile_cap.min(cache_blocks).max(1));
        lane_partial_slot_bases[i] = total_split_slots;
        if splits > 1 {
            total_split_slots += splits * lane.tokens * cfg.num_q_heads;
        }
    }
    let partial_bytes = if splits > 1 {
        block_sparse_split_partial_bytes(total_split_slots, cfg.head_dim)
    } else {
        0
    };
    let lane_tile_q_elems = max_tiles_per_lane * kv_groups * 64 * cfg.head_dim;
    let q_bf16_off = partial_bytes.next_multiple_of(16);
    let q_bf16_bytes = lanes.len() * lane_tile_q_elems * size_of::<u16>();
    let lists_off = (q_bf16_off + q_bf16_bytes).next_multiple_of(16);
    let lists_bytes = lanes.len() * max_tiles_per_lane * max_list_stride * size_of::<u32>();
    let counts_off = (lists_off + lists_bytes).next_multiple_of(16);
    let counts_bytes = lanes.len() * max_tiles_per_lane * size_of::<u32>();
    let total_partial_bytes = (counts_off + counts_bytes).next_multiple_of(16);
    BlockSparseTreeR8Batched8Workspace {
        total_split_slots,
        lane_partial_slot_bases,
        lane_tile_q_elems,
        max_tiles_per_lane,
        list_stride: max_list_stride,
        q_bf16_off,
        lists_off,
        counts_off,
        total_partial_bytes,
    }
}

/// Choose hardware-derived Split-KV count for multi-lane batched `r8` tree verify
/// (`<= 8` lanes) fitting strictly within `partial` and `meta` scratch budgets.
pub fn select_block_sparse_tree_r8_batched8_splits(
    cfg: BlockSparseTreeBufR8Batched8Config,
    lanes: &[BlockSparseTreeBufR8Lane<'_>],
    partial_len: usize,
    meta_len: usize,
) -> usize {
    if lanes.is_empty() {
        return 1;
    }
    let gqa = cfg.num_q_heads / cfg.num_kv_heads.max(1);
    let q_groups = gqa.div_ceil(BLOCK_SPARSE_TENSOR_R8_GQA_GROUP);
    let kv_groups = cfg.num_kv_heads * q_groups;
    let total_tiles: usize = lanes
        .iter()
        .map(|l| l.tokens.div_ceil(BLOCK_SPARSE_TENSOR_R8_TILE_ROWS).max(1))
        .sum();
    let max_active_keys: usize = lanes
        .iter()
        .map(|l| {
            let topk_keys = l.topk_blocks.saturating_mul(cfg.block_size);
            let tail_keys = l.tokens.saturating_add(cfg.block_size);
            topk_keys.saturating_add(tail_keys).min(l.cache_len)
        })
        .max()
        .unwrap_or(0);
    let max_by_keys = (max_active_keys / BLOCK_SPARSE_TENSOR_R8_MIN_SPLIT_KEYS).max(1);
    const APPLE10_MAX_CORES: usize = 40;
    let target_tgs = APPLE10_MAX_CORES * BLOCK_SPARSE_TENSOR_R8_TGS_PER_CORE;
    let base_tgs = (total_tiles * kv_groups).max(1);
    let target_splits = target_tgs.div_ceil(base_tgs).max(1);
    let mut splits = target_splits.min(max_by_keys).min(BLOCK_SPARSE_MAX_SPLITS);
    while splits > 1 {
        let ws = block_sparse_tree_r8_batched8_workspace_layout(cfg, lanes, splits);
        let meta_need = block_sparse_split_meta_bytes(ws.total_split_slots);
        if ws.total_partial_bytes <= partial_len && meta_need <= meta_len {
            break;
        }
        splits -= 1;
    }
    splits.max(1)
}

metal_params! {
    #[allow(dead_code)]
    struct BlockSparseQPackR8Batched8Params {
        num_lanes: u32,
        num_q_heads: u32,
        num_kv_heads: u32,
        head_dim: u32,
        q_groups: u32,
        lane_tile_q_elems: u32,
        /// Per-lane `[row_offset, tokens]` matching `BlockSparseQPackR8LaneDesc`.
        lanes: [[u32; 2]; MAX_QSA_BATCHED_VERIFY_LANES],
    }
}

metal_params! {
    #[allow(dead_code)]
    struct BlockSparseTileListR8Batched8Params {
        num_lanes: u32,
        topk_stride: u32,
        block_size: u32,
        list_stride: u32,
        max_tiles_per_lane: u32,
        pad0: u32,
        /// Per-lane `[row_offset, tokens, topk_blocks, cache_len, tree_base_plus1, pad0]` matching `BlockSparseTileListR8LaneDesc`.
        lanes: [[u32; 6]; MAX_QSA_BATCHED_VERIFY_LANES],
    }
}

metal_params! {
    #[allow(dead_code)]
    struct BlockSparseGqaTreeBufR8Batched8Params {
        num_lanes: u32,
        num_q_heads: u32,
        num_kv_heads: u32,
        head_dim: u32,
        block_size: u32,
        kv_row_bytes: u32,
        kv_scales_offset: u32,
        splits: u32,
        q_groups: u32,
        list_stride: u32,
        max_tiles_per_lane: u32,
        lane_tile_q_elems: u32,
        scale: f32,
        pad0: u32,
        /// Per-lane `[row_offset, tokens, cache_len, tree_base, anc_mask_offset, partial_slot_base]` matching `BlockSparseGqaTreeBufR8LaneDesc`.
        lanes: [[u32; 6]; MAX_QSA_BATCHED_VERIFY_LANES],
    }
}

metal_params! {
    #[allow(dead_code)]
    struct BlockSparseGqaCombineBatched8Params {
        num_lanes: u32,
        num_q_heads: u32,
        head_dim: u32,
        splits: u32,
        /// Per-lane `[row_offset, tokens, partial_slot_base, pad0]` matching `BlockSparseGqaCombineLaneDesc`.
        lanes: [[u32; 4]; MAX_QSA_BATCHED_VERIFY_LANES],
    }
}

/// Encode batched multi-lane (`<= 8` lanes) Apple10 Metal 4 TensorOps `r8` tree-masked
/// block-sparse GQA (`q_bf16_r8_batched8` + `tile_list_r8_batched8` +
/// `block_sparse_gqa_tree_buf_tensor_hd256_{bf16,int8}_r8_batched8` + optional
/// `block_sparse_gqa_split_combine_batched8`).
#[allow(clippy::too_many_arguments)]
pub fn encode_block_sparse_gqa_tree_buf_tensor_r8_batched8(
    encoder: &Encoder<'_>,
    cfg: BlockSparseTreeBufR8Batched8Config,
    lanes: &[BlockSparseTreeBufR8Lane<'_>],
    q: &Buffer,
    block_indices: &Buffer,
    query_ends: &Buffer,
    out: &Buffer,
    partial: &Buffer,
    meta: &Buffer,
    splits: usize,
) -> Result<(), GpuError> {
    if lanes.is_empty() || lanes.len() > MAX_QSA_BATCHED_VERIFY_LANES {
        return Err(GpuError::Encode(format!(
            "block_sparse_gqa_tree_buf_tensor_r8_batched8 requires 1..={MAX_QSA_BATCHED_VERIFY_LANES} lanes, got {}",
            lanes.len()
        )));
    }
    if splits == 0 || splits > BLOCK_SPARSE_MAX_SPLITS {
        return Err(GpuError::Encode(format!(
            "block_sparse_gqa_tree_buf_tensor_r8_batched8 requires splits in 1..={BLOCK_SPARSE_MAX_SPLITS}, got {splits}"
        )));
    }
    let kernel = match (cfg.head_dim, cfg.kv_format) {
        (256, KvFormat::Bf16) => BLOCK_SPARSE_GQA_TREE_BUF_TENSOR_HD256_BF16_R8_BATCHED8_KERNEL,
        (256, KvFormat::Int8) => BLOCK_SPARSE_GQA_TREE_BUF_TENSOR_HD256_INT8_R8_BATCHED8_KERNEL,
        _ => {
            return Err(GpuError::Encode(format!(
                "block_sparse_gqa_tree_buf_tensor_r8_batched8 requires head_dim=256 and Bf16/Int8 KV (got head_dim={}, kv_format={:?})",
                cfg.head_dim, cfg.kv_format
            )));
        }
    };
    if !encoder.supports_block_sparse_tensor() {
        return Err(GpuError::Encode(format!(
            "{kernel} requires Apple10+ Metal 4 block_sparse_tensor support"
        )));
    }
    if !cfg.kv_row_bytes.is_multiple_of(16)
        || cfg.num_kv_heads == 0
        || !cfg.num_q_heads.is_multiple_of(cfg.num_kv_heads)
    {
        return Err(GpuError::Encode(
            "block_sparse_gqa_tree_buf_tensor_r8_batched8 invalid head or kv_row_bytes alignment"
                .to_owned(),
        ));
    }
    ensure_disjoint_buffers(q, "r8_batched8.q", out, "r8_batched8.out")?;
    ensure_disjoint_buffers(q, "r8_batched8.q", partial, "r8_batched8.partial")?;
    ensure_disjoint_buffers(out, "r8_batched8.out", partial, "r8_batched8.partial")?;
    check_span_align(q, 16, "r8_batched8.q")?;
    check_span_align(block_indices, 4, "r8_batched8.block_indices")?;
    check_span_align(query_ends, 4, "r8_batched8.query_ends")?;
    check_span_align(out, 16, "r8_batched8.out")?;
    check_span_align(partial, 16, "r8_batched8.partial")?;
    if splits > 1 {
        check_span_align(meta, 8, "r8_batched8.meta")?;
    }

    let ws = block_sparse_tree_r8_batched8_workspace_layout(cfg, lanes, splits);
    check_min_bytes(partial, ws.total_partial_bytes, "r8_batched8.partial")?;
    if splits > 1 {
        check_min_bytes(
            meta,
            block_sparse_split_meta_bytes(ws.total_split_slots),
            "r8_batched8.meta",
        )?;
    }

    let gqa = cfg.num_q_heads / cfg.num_kv_heads;
    let q_groups = gqa.div_ceil(BLOCK_SPARSE_TENSOR_R8_GQA_GROUP);
    let kv_groups = cfg.num_kv_heads * q_groups;

    let mut max_end_row = 0usize;
    let mut max_tokens = 0usize;
    let mut any_topk = false;
    for (i, lane) in lanes.iter().enumerate() {
        if lane.tokens == 0 || lane.tokens > 16 {
            return Err(GpuError::Encode(format!(
                "r8_batched8 lane {i} requires 1..=16 tokens, got {}",
                lane.tokens
            )));
        }
        if lane.topk_blocks > cfg.topk_stride {
            return Err(GpuError::Encode(format!(
                "r8_batched8 lane {i} topk_blocks ({}) > topk_stride ({})",
                lane.topk_blocks, cfg.topk_stride
            )));
        }
        check_span_align(lane.k_cache, 16, "r8_batched8.k_cache")?;
        check_span_align(lane.v_cache, 16, "r8_batched8.v_cache")?;
        check_span_align(lane.anc_masks_buf, 4, "r8_batched8.anc_masks_buf")?;
        check_min_bytes(
            lane.k_cache,
            lane.cache_len * cfg.kv_row_bytes,
            "r8_batched8.k_cache",
        )?;
        check_min_bytes(
            lane.v_cache,
            lane.cache_len * cfg.kv_row_bytes,
            "r8_batched8.v_cache",
        )?;
        check_min_bytes(
            lane.anc_masks_buf,
            (lane.anc_mask_offset + lane.tokens) * size_of::<u32>(),
            "r8_batched8.anc_masks_buf",
        )?;
        max_end_row = max_end_row.max(lane.row_offset + lane.tokens);
        max_tokens = max_tokens.max(lane.tokens);
        if lane.topk_blocks > 0 {
            any_topk = true;
        }
    }
    let q_bytes = max_end_row * cfg.num_q_heads * cfg.head_dim * size_of::<f32>();
    check_min_bytes(q, q_bytes, "r8_batched8.q")?;
    check_min_bytes(out, q_bytes, "r8_batched8.out")?;
    check_min_bytes(
        query_ends,
        max_end_row * size_of::<i32>(),
        "r8_batched8.query_ends",
    )?;
    if any_topk {
        check_min_bytes(
            block_indices,
            max_end_row * cfg.topk_stride * size_of::<i32>(),
            "r8_batched8.block_indices",
        )?;
    }

    // 1. Batched RNE BF16 query packing (`block_sparse_q_bf16_r8_batched8`).
    let mut qpack_lanes = [[0u32; 2]; MAX_QSA_BATCHED_VERIFY_LANES];
    for (i, lane) in lanes.iter().enumerate() {
        qpack_lanes[i] = [lane.row_offset as u32, lane.tokens as u32];
    }
    let qpack_params = BlockSparseQPackR8Batched8Params {
        num_lanes: lanes.len() as u32,
        num_q_heads: cfg.num_q_heads as u32,
        num_kv_heads: cfg.num_kv_heads as u32,
        head_dim: cfg.head_dim as u32,
        q_groups: q_groups as u32,
        lane_tile_q_elems: ws.lane_tile_q_elems as u32,
        lanes: qpack_lanes,
    };
    encoder.bind(0, q);
    encoder.bind_at(1, partial, ws.q_bf16_off);
    encoder.set_inline_bytes(2, qpack_params.as_bytes());
    encoder.dispatch_threadgroups_3d(
        BLOCK_SPARSE_Q_BF16_R8_BATCHED8_KERNEL,
        kv_groups,
        ws.max_tiles_per_lane,
        lanes.len(),
        BLOCK_SPARSE_TENSOR_R8_TG_THREADS,
    )?;

    // 2. Batched tile block-list union (`block_sparse_tile_list_r8_batched8`).
    let mut list_lanes = [[0u32; 6]; MAX_QSA_BATCHED_VERIFY_LANES];
    for (i, lane) in lanes.iter().enumerate() {
        let tree_base_plus1 = u32::try_from(lane.tree_base)
            .ok()
            .and_then(|v| v.checked_add(1))
            .ok_or_else(|| GpuError::Encode("r8_batched8 tree_base overflow".to_owned()))?;
        list_lanes[i] = [
            lane.row_offset as u32,
            lane.tokens as u32,
            lane.topk_blocks as u32,
            lane.cache_len as u32,
            tree_base_plus1,
            0,
        ];
    }
    let list_params = BlockSparseTileListR8Batched8Params {
        num_lanes: lanes.len() as u32,
        topk_stride: cfg.topk_stride as u32,
        block_size: cfg.block_size as u32,
        list_stride: ws.list_stride as u32,
        max_tiles_per_lane: ws.max_tiles_per_lane as u32,
        pad0: 0,
        lanes: list_lanes,
    };
    encoder.bind(0, block_indices);
    encoder.bind(1, query_ends);
    encoder.bind_at(2, partial, ws.lists_off);
    encoder.bind_at(3, partial, ws.counts_off);
    encoder.set_inline_bytes(4, list_params.as_bytes());
    encoder.dispatch_threadgroups(
        BLOCK_SPARSE_TILE_LIST_R8_BATCHED8_KERNEL,
        ws.max_tiles_per_lane,
        lanes.len(),
        BLOCK_SPARSE_TENSOR_R8_TG_THREADS,
    )?;

    // 3. Batched Metal 4 TensorOps `r8` tree-masked sparse GQA.
    let dst_buf = if splits == 1 { out } else { partial };
    let mut r8_lanes = [[0u32; 6]; MAX_QSA_BATCHED_VERIFY_LANES];
    for (i, lane) in lanes.iter().enumerate() {
        r8_lanes[i] = [
            lane.row_offset as u32,
            lane.tokens as u32,
            lane.cache_len as u32,
            lane.tree_base as u32,
            lane.anc_mask_offset as u32,
            ws.lane_partial_slot_bases[i] as u32,
        ];
    }
    let r8_params = BlockSparseGqaTreeBufR8Batched8Params {
        num_lanes: lanes.len() as u32,
        num_q_heads: cfg.num_q_heads as u32,
        num_kv_heads: cfg.num_kv_heads as u32,
        head_dim: cfg.head_dim as u32,
        block_size: cfg.block_size as u32,
        kv_row_bytes: cfg.kv_row_bytes as u32,
        kv_scales_offset: cfg.kv_scales_offset as u32,
        splits: splits as u32,
        q_groups: q_groups as u32,
        list_stride: ws.list_stride as u32,
        max_tiles_per_lane: ws.max_tiles_per_lane as u32,
        lane_tile_q_elems: ws.lane_tile_q_elems as u32,
        scale: cfg.scale,
        pad0: 0,
        lanes: r8_lanes,
    };
    encoder.bind_at(0, partial, ws.q_bf16_off);
    encoder.bind_at(1, partial, ws.lists_off);
    encoder.bind_at(2, partial, ws.counts_off);
    encoder.bind(3, query_ends);
    encoder.bind(4, dst_buf);
    encoder.bind(5, meta);
    encoder.set_inline_bytes(6, r8_params.as_bytes());
    for i in 0..MAX_QSA_BATCHED_VERIFY_LANES {
        let lane = lanes.get(i).unwrap_or(&lanes[0]);
        encoder.bind(7 + i, lane.k_cache);
        encoder.bind(15 + i, lane.v_cache);
        encoder.bind(23 + i, lane.anc_masks_buf);
    }
    encoder.dispatch_threadgroups_3d(
        kernel,
        splits * kv_groups,
        ws.max_tiles_per_lane,
        lanes.len(),
        BLOCK_SPARSE_TENSOR_R8_TG_THREADS,
    )?;

    // 4. Batched Split-KV combine (`block_sparse_gqa_split_combine_batched8`).
    if splits > 1 {
        let mut combine_lanes = [[0u32; 4]; MAX_QSA_BATCHED_VERIFY_LANES];
        for (i, lane) in lanes.iter().enumerate() {
            combine_lanes[i] = [
                lane.row_offset as u32,
                lane.tokens as u32,
                ws.lane_partial_slot_bases[i] as u32,
                0,
            ];
        }
        let combine_params = BlockSparseGqaCombineBatched8Params {
            num_lanes: lanes.len() as u32,
            num_q_heads: cfg.num_q_heads as u32,
            head_dim: cfg.head_dim as u32,
            splits: splits as u32,
            lanes: combine_lanes,
        };
        encoder.bind(0, partial);
        encoder.bind(1, meta);
        encoder.bind(2, out);
        encoder.set_inline_bytes(3, combine_params.as_bytes());
        encoder.dispatch_threadgroups_3d(
            BLOCK_SPARSE_GQA_SPLIT_COMBINE_BATCHED8_KERNEL,
            cfg.num_q_heads,
            max_tokens,
            lanes.len(),
            SIMDGROUP_WIDTH,
        )?;
    }
    Ok(())
}

/// Per-lane descriptor for [`encode_capture_compact_tree_rows_batched8`].
pub struct CaptureCompactTreeLane<'a> {
    pub row_offset: usize,
    pub path: &'a [usize],
}

fn validate_strictly_increasing_tree_path(label: &str, path: &[usize]) -> Result<(), GpuError> {
    if path.is_empty() || path.len() > 16 {
        return Err(GpuError::Encode(format!(
            "{label} requires 1..=16 path entries, got {}",
            path.len()
        )));
    }
    let mut prev = None;
    for (dst, &src) in path.iter().enumerate() {
        if src < dst || prev.is_some_and(|p| src <= p) {
            return Err(GpuError::Encode(format!(
                "{label} requires strictly increasing path indices with src >= dst"
            )));
        }
        prev = Some(src);
    }
    Ok(())
}

metal_params! {
    #[allow(dead_code)]
    struct CaptureCompactTreeBatched8Params {
        num_slots: u32,
        num_lanes: u32,
        hidden_size: u32,
        pad0: u32,
        /// Per-lane `[row_offset, accepted_count, path[0..16]]` matching `CaptureCompactTreeLaneDesc`.
        lanes: [[u32; 18]; 8],
    }
}

/// Encode batched in-place Phase-0 compaction of up to 8 capture-slot buffers across
/// up to 8 lanes (`capture_compact_tree_rows_batched8`).
pub fn encode_capture_compact_tree_rows_batched8(
    encoder: &Encoder<'_>,
    hidden_size: usize,
    slots: &[&Buffer],
    lanes: &[CaptureCompactTreeLane<'_>],
) -> Result<(), GpuError> {
    if slots.is_empty()
        || slots.len() > 8
        || lanes.is_empty()
        || lanes.len() > 8
        || hidden_size == 0
    {
        return Err(GpuError::Encode(format!(
            "capture_compact_tree_rows_batched8 invalid args (slots={}, lanes={}, hidden_size={hidden_size})",
            slots.len(),
            lanes.len()
        )));
    }
    let mut lane_descs = [[0u32; 18]; 8];
    let mut max_row_end = 0usize;
    for (i, lane) in lanes.iter().enumerate() {
        validate_strictly_increasing_tree_path("capture_compact_tree_rows_batched8", lane.path)?;
        let max_src = lane.path.iter().copied().max().unwrap_or(0);
        max_row_end = max_row_end.max(lane.row_offset + max_src + 1);
        lane_descs[i][0] = lane.row_offset as u32;
        lane_descs[i][1] = lane.path.len() as u32;
        for (j, &node) in lane.path.iter().enumerate() {
            lane_descs[i][2 + j] = node as u32;
        }
    }
    let min_bytes = max_row_end * hidden_size * size_of::<f32>();
    for (i, slot) in slots.iter().enumerate() {
        check_span_align(slot, 4, "capture_compact_tree_rows_batched8.slot")?;
        check_min_bytes(
            slot,
            min_bytes,
            &format!("capture_compact_tree_rows_batched8.slot[{i}]"),
        )?;
    }
    let params = CaptureCompactTreeBatched8Params {
        num_slots: slots.len() as u32,
        num_lanes: lanes.len() as u32,
        hidden_size: hidden_size as u32,
        pad0: 0,
        lanes: lane_descs,
    };
    for i in 0..8 {
        encoder.bind(i, slots.get(i).copied().unwrap_or(slots[0]));
    }
    encoder.set_inline_bytes(8, params.as_bytes());
    let groups_x = hidden_size.div_ceil(4).div_ceil(256);
    encoder.dispatch_threadgroups_3d(
        CAPTURE_COMPACT_TREE_ROWS_BATCHED8_KERNEL,
        groups_x,
        slots.len(),
        lanes.len(),
        256,
    )
}

metal_params! {
    #[allow(dead_code)]
    struct GdnCompactTreePendingBatched30Params {
        num_slabs: u32,
        conv_dim: u32,
        v_heads: u32,
        num_paths: u32,
        /// Per-slab `[cap_rows, cur_slot, path_idx, pad0]` matching `GdnCompactTreeSlabEntry`.
        entries: [[u32; 4]; MAX_GDN_COMPACT_BATCHED_SLABS],
        /// Per-path `[accepted_count, path[0..16]]` matching `TreeCompactPathDesc`.
        paths: [[u32; 17]; 8],
    }
}

/// Per-slab descriptor for [`encode_gdn_compact_tree_pending_batched30`].
pub struct GdnCompactTreeSlabArg<'a> {
    pub slab: &'a Buffer,
    pub cap_rows: usize,
    pub cur_slot: usize,
    pub path_idx: usize,
}

/// Encode batched in-place Phase-0 compaction of up to 30 GDN deferred pending slabs
/// (`gdn_compact_tree_pending_batched30`).
pub fn encode_gdn_compact_tree_pending_batched30(
    encoder: &Encoder<'_>,
    conv_dim: usize,
    v_heads: usize,
    slabs: &[GdnCompactTreeSlabArg<'_>],
    paths: &[&[usize]],
) -> Result<(), GpuError> {
    if slabs.is_empty()
        || slabs.len() > MAX_GDN_COMPACT_BATCHED_SLABS
        || paths.is_empty()
        || paths.len() > 8
        || (conv_dim == 0 && v_heads == 0)
    {
        return Err(GpuError::Encode(format!(
            "gdn_compact_tree_pending_batched30 invalid args (slabs={}, paths={}, conv_dim={conv_dim}, v_heads={v_heads})",
            slabs.len(),
            paths.len()
        )));
    }
    let mut path_descs = [[0u32; 17]; 8];
    for (pi, path) in paths.iter().enumerate() {
        validate_strictly_increasing_tree_path("gdn_compact_tree_pending_batched30", path)?;
        path_descs[pi][0] = path.len() as u32;
        for (j, &node) in path.iter().enumerate() {
            path_descs[pi][1 + j] = node as u32;
        }
    }
    let mut entry_descs = [[0u32; 4]; MAX_GDN_COMPACT_BATCHED_SLABS];
    for (i, arg) in slabs.iter().enumerate() {
        if arg.cur_slot > 1 || arg.path_idx >= paths.len() {
            return Err(GpuError::Encode(format!(
                "gdn_compact_tree_pending_batched30 slab {i} invalid cur_slot={} or path_idx={}",
                arg.cur_slot, arg.path_idx
            )));
        }
        let max_node = paths[arg.path_idx].iter().copied().max().unwrap_or(0);
        if max_node >= arg.cap_rows {
            return Err(GpuError::Encode(format!(
                "gdn_compact_tree_pending_batched30 slab {i} max_node={max_node} >= cap_rows={}",
                arg.cap_rows
            )));
        }
        let need_bytes = gdn_deferred_slab_bytes(arg.cap_rows, conv_dim, v_heads);
        check_span_align(arg.slab, 4, "gdn_compact_tree_pending_batched30.slab")?;
        check_min_bytes(
            arg.slab,
            need_bytes,
            "gdn_compact_tree_pending_batched30.slab",
        )?;
        entry_descs[i] = [
            arg.cap_rows as u32,
            arg.cur_slot as u32,
            arg.path_idx as u32,
            0,
        ];
    }
    let params = GdnCompactTreePendingBatched30Params {
        num_slabs: slabs.len() as u32,
        conv_dim: conv_dim as u32,
        v_heads: v_heads as u32,
        num_paths: paths.len() as u32,
        entries: entry_descs,
        paths: path_descs,
    };
    for i in 0..MAX_GDN_COMPACT_BATCHED_SLABS {
        let buf = slabs.get(i).map_or(slabs[0].slab, |s| s.slab);
        encoder.bind(i, buf);
    }
    encoder.set_inline_bytes(30, params.as_bytes());
    let groups_x = conv_dim.max(v_heads).div_ceil(4).div_ceil(256);
    encoder.dispatch_threadgroups(
        GDN_COMPACT_TREE_PENDING_BATCHED30_KERNEL,
        groups_x,
        slabs.len(),
        256,
    )
}

metal_params! {
    #[allow(dead_code)]
    struct QsaCompactTreeKvBatched10Params {
        num_entries: u32,
        num_paths: u32,
        pad0: u32,
        pad1: u32,
        /// Per-entry `[old_len, kv_row_words, idx_row_words, path_idx]` matching `QsaCompactTreeKvEntry`.
        entries: [[u32; 4]; MAX_QSA_COMPACT_BATCHED_LAYERS],
        /// Per-path `[accepted_count, path[0..16]]` matching `TreeCompactPathDesc`.
        paths: [[u32; 17]; 8],
    }
}

/// Per-layer descriptor for [`encode_qsa_compact_tree_kv_batched10`].
pub struct QsaCompactTreeKvLayerArg<'a> {
    pub old_len: usize,
    pub kv_row_bytes: usize,
    pub idx_row_bytes: usize,
    pub path_idx: usize,
    pub k_cache: &'a Buffer,
    pub v_cache: &'a Buffer,
    pub idx_raw_keys: &'a Buffer,
}

/// Encode batched in-place Phase-0 compaction of up to 10 QSA layers' `(k, v, idx_raw_keys)`
/// (`qsa_compact_tree_kv_batched10`).
pub fn encode_qsa_compact_tree_kv_batched10(
    encoder: &Encoder<'_>,
    entries: &[QsaCompactTreeKvLayerArg<'_>],
    paths: &[&[usize]],
) -> Result<(), GpuError> {
    if entries.is_empty()
        || entries.len() > MAX_QSA_COMPACT_BATCHED_LAYERS
        || paths.is_empty()
        || paths.len() > 8
    {
        return Err(GpuError::Encode(format!(
            "qsa_compact_tree_kv_batched10 invalid args (entries={}, paths={})",
            entries.len(),
            paths.len()
        )));
    }
    let mut path_descs = [[0u32; 17]; 8];
    for (pi, path) in paths.iter().enumerate() {
        validate_strictly_increasing_tree_path("qsa_compact_tree_kv_batched10", path)?;
        path_descs[pi][0] = path.len() as u32;
        for (j, &node) in path.iter().enumerate() {
            path_descs[pi][1 + j] = node as u32;
        }
    }
    let mut entry_descs = [[0u32; 4]; MAX_QSA_COMPACT_BATCHED_LAYERS];
    let mut max_words = 0usize;
    for (i, ent) in entries.iter().enumerate() {
        if ent.path_idx >= paths.len()
            || !ent.kv_row_bytes.is_multiple_of(4)
            || !ent.idx_row_bytes.is_multiple_of(4)
        {
            return Err(GpuError::Encode(format!(
                "qsa_compact_tree_kv_batched10 entry {i} invalid path_idx or row alignment"
            )));
        }
        let max_node = paths[ent.path_idx].iter().copied().max().unwrap_or(0);
        let req_rows = ent.old_len + max_node + 1;
        check_span_align(ent.k_cache, 4, "qsa_compact_tree_kv_batched10.k_cache")?;
        check_span_align(ent.v_cache, 4, "qsa_compact_tree_kv_batched10.v_cache")?;
        check_span_align(
            ent.idx_raw_keys,
            4,
            "qsa_compact_tree_kv_batched10.idx_raw_keys",
        )?;
        check_min_bytes(
            ent.k_cache,
            req_rows * ent.kv_row_bytes,
            "qsa_compact_tree_kv_batched10.k_cache",
        )?;
        check_min_bytes(
            ent.v_cache,
            req_rows * ent.kv_row_bytes,
            "qsa_compact_tree_kv_batched10.v_cache",
        )?;
        check_min_bytes(
            ent.idx_raw_keys,
            req_rows * ent.idx_row_bytes,
            "qsa_compact_tree_kv_batched10.idx_raw_keys",
        )?;
        let kv_words = ent.kv_row_bytes / 4;
        let idx_words = ent.idx_row_bytes / 4;
        max_words = max_words.max(kv_words).max(idx_words);
        entry_descs[i] = [
            ent.old_len as u32,
            kv_words as u32,
            idx_words as u32,
            ent.path_idx as u32,
        ];
    }
    if max_words == 0 {
        return Ok(());
    }
    let params = QsaCompactTreeKvBatched10Params {
        num_entries: entries.len() as u32,
        num_paths: paths.len() as u32,
        pad0: 0,
        pad1: 0,
        entries: entry_descs,
        paths: path_descs,
    };
    for i in 0..MAX_QSA_COMPACT_BATCHED_LAYERS {
        let ent = entries.get(i).unwrap_or(&entries[0]);
        encoder.bind(i, ent.k_cache);
        encoder.bind(10 + i, ent.v_cache);
        encoder.bind(20 + i, ent.idx_raw_keys);
    }
    encoder.set_inline_bytes(30, params.as_bytes());
    let groups_x = max_words.div_ceil(256);
    encoder.dispatch_threadgroups(
        QSA_COMPACT_TREE_KV_BATCHED10_KERNEL,
        groups_x,
        entries.len(),
        256,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::nn::activation::{F32Act, RawBf16Act};
    use crate::nn::state_codec::{
        encode_state_codec_f32_to_bf16, encode_state_codec_quantize_i8_b32,
        state_codec_i8_b32_scales_offset, StateCodecShape,
    };
    use crate::nn::{
        encode_gdn_compact_tree_pending, encode_gdn_copy_f32, encode_gdn_gather_rows_f32, Device,
    };
    use std::time::Instant;

    fn det_f32(n: usize, seed: u64, scale: f32) -> Vec<f32> {
        let mut x = seed ^ 0x9e37_79b9_7f4a_7c15;
        (0..n)
            .map(|_| {
                x = x
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                let u = ((x >> 33) as f32) / (u32::MAX as f32);
                (u * 2.0 - 1.0) * scale
            })
            .collect()
    }

    fn f32_to_bf16_bits(v: f32) -> u16 {
        let bits = v.to_bits();
        let rounding = 0x7fffu32 + ((bits >> 16) & 1);
        (bits.wrapping_add(rounding) >> 16) as u16
    }

    fn write_i32_buf(dev: &Device, vals: &[i32]) -> Buffer {
        let bytes: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
        dev.buffer_from_bytes(&bytes).unwrap()
    }

    fn write_u16_buf(dev: &Device, vals: &[u16]) -> Buffer {
        let bytes: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
        dev.buffer_from_bytes(&bytes).unwrap()
    }

    fn write_u32_buf(dev: &Device, vals: &[u32]) -> Buffer {
        let bytes: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
        dev.buffer_from_bytes(&bytes).unwrap()
    }

    fn write_f32_buf(dev: &Device, vals: &[f32]) -> Buffer {
        let bytes: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
        dev.buffer_from_bytes(&bytes).unwrap()
    }

    fn read_i32_buf(buf: &Buffer, count: usize) -> Vec<i32> {
        let bytes = buf.read_range(0, count * 4).unwrap();
        bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&c| i32::from_le_bytes(c))
            .collect()
    }

    fn open_gated_hc_device() -> Device {
        let probe = Device::open(&[]).expect("open Metal device");
        let mut names: Vec<&'static str> = Vec::new();
        for &k in GATED_HC_KERNELS {
            names.push(k);
        }
        if probe.supports_block_sparse_tensor() {
            for &k in BLOCK_SPARSE_TENSOR_KERNELS {
                names.push(k);
            }
        }
        for &k in crate::nn::state_codec::STATE_CODEC_KERNELS {
            names.push(k);
        }
        names.push("gdn_gather_rows_f32");
        names.push("gdn_copy_f32");
        names.push("gdn_compact_tree_pending");
        names.sort_unstable();
        names.dedup();
        Device::open(&names).expect("open Metal device for gated_hc tests")
    }

    #[test]
    fn batched8_qsa_verify_matches_single_lane_reference() {
        let dev = open_gated_hc_device();
        if !dev.supports_block_sparse_tensor() {
            return;
        }
        let nq = 16usize;
        let nkv = 2usize;
        let hd = 256usize;
        let kv_dim = nkv * hd;
        let idx_heads = 4usize;
        let idx_hd = 128usize;
        let idx_q_cols = idx_heads * idx_hd;
        let idx_rot = 64usize;
        let block_size = 16usize;
        let topk_blocks = 8usize;
        let theta = 10_000_000.0f32;
        let scale = 1.0f32 / (hd as f32).sqrt();

        // Lane 0: sparse (`old_len = 256 -> 16 blocks > topk=8`, `tokens = 8`)
        // Lane 1: dense (`old_len = 96 -> 6 blocks <= topk=8`, `tokens = 5`)
        let lane_tokens = [8usize, 5usize];
        let lane_old_lens = [256usize, 96usize];
        let lane_active_blocks = [lane_old_lens[0] / block_size, lane_old_lens[1] / block_size];
        let lane_sparse = [
            lane_active_blocks[0] > topk_blocks,
            lane_active_blocks[1] > topk_blocks,
        ];
        let total_rows = lane_tokens[0] + lane_tokens[1];
        let max_ctx = 320usize;
        let max_blocks = max_ctx / block_size;
        let score_stride = lane_active_blocks[0].max(lane_active_blocks[1]);

        let mut selector_host = [0i32; 32];
        for (i, s) in selector_host.iter_mut().enumerate() {
            *s = (i % 3) as i32;
        }
        let selector_buf = write_i32_buf(&dev, &selector_host);

        let q_idx_norm_host = det_f32(total_rows * idx_q_cols, 11, 0.5);
        let q_idx_norm_buf = write_f32_buf(&dev, &q_idx_norm_host);
        let q_idx_norm_act = F32Act::new(q_idx_norm_buf.clone(), total_rows, idx_q_cols).unwrap();

        let q_attn_host = det_f32(total_rows * nq * hd, 22, 0.25);
        let q_attn_buf = write_f32_buf(&dev, &q_attn_host);

        let anc0_buf = write_u32_buf(
            &dev,
            &[
                0b0000_0001,
                0b0000_0011,
                0b0000_0111,
                0b0000_1011,
                0b0001_0001,
                0b0011_0001,
                0b0111_0001,
                0b1011_0001,
            ],
        );
        let anc1_buf = write_u32_buf(
            &dev,
            &[
                0b0000_0001,
                0b0000_0011,
                0b0000_0101,
                0b0000_1101,
                0b0001_0011,
            ],
        );

        let mut pos_bufs = Vec::new();
        let mut pooled_bufs = Vec::new();
        let mut k_f32_host = Vec::new();
        let mut v_f32_host = Vec::new();
        for lane in 0..2 {
            let mut pos = vec![0i32; max_ctx * 3];
            for r in 0..max_ctx {
                pos[r * 3] = (r + lane * 17) as i32;
                pos[r * 3 + 1] = (r + lane * 17) as i32;
                pos[r * 3 + 2] = (r + lane * 17) as i32;
            }
            pos_bufs.push(write_i32_buf(&dev, &pos));

            let pk_f32 = det_f32(max_blocks * idx_hd, 100 + lane as u64, 0.5);
            let pk_bf16: Vec<u16> = pk_f32.iter().map(|&v| f32_to_bf16_bits(v)).collect();
            pooled_bufs.push(write_u16_buf(&dev, &pk_bf16));

            k_f32_host.push(det_f32(
                (lane_old_lens[lane] + lane_tokens[lane]) * kv_dim,
                200 + lane as u64,
                0.3,
            ));
            v_f32_host.push(det_f32(
                (lane_old_lens[lane] + lane_tokens[lane]) * kv_dim,
                300 + lane as u64,
                0.3,
            ));
        }

        for kv_format in [KvFormat::Bf16, KvFormat::Int8] {
            let (kv_row_bytes, kv_scales_offset) = match kv_format {
                KvFormat::Bf16 => (kv_dim * 2, 0usize),
                KvFormat::Int8 => (
                    kv_dim + (kv_dim / 32) * 4,
                    state_codec_i8_b32_scales_offset(kv_dim),
                ),
                KvFormat::Fp32 | KvFormat::HqK4V3 => unreachable!(),
            };

            let mut k_caches = Vec::new();
            let mut v_caches = Vec::new();
            for lane in 0..2 {
                let rows = lane_old_lens[lane] + lane_tokens[lane];
                let kf_buf = write_f32_buf(&dev, &k_f32_host[lane]);
                let vf_buf = write_f32_buf(&dev, &v_f32_host[lane]);
                let kc = dev.buffer(rows * kv_row_bytes).unwrap();
                let vc = dev.buffer(rows * kv_row_bytes).unwrap();
                let enc = dev.encode_plain().unwrap();
                match kv_format {
                    KvFormat::Bf16 => {
                        let s = StateCodecShape::packed_bf16(rows, kv_dim).unwrap();
                        encode_state_codec_f32_to_bf16(&enc, s, &kf_buf, 0, &kc, 0).unwrap();
                        encode_state_codec_f32_to_bf16(&enc, s, &vf_buf, 0, &vc, 0).unwrap();
                    }
                    KvFormat::Int8 => {
                        let s = StateCodecShape {
                            layers: rows,
                            elements_per_layer: kv_dim,
                            state_layer_bytes: kv_dim * 4,
                            encoded_layer_bytes: kv_row_bytes,
                        };
                        encode_state_codec_quantize_i8_b32(&enc, s, &kf_buf, 0, &kc, 0).unwrap();
                        encode_state_codec_quantize_i8_b32(&enc, s, &vf_buf, 0, &vc, 0).unwrap();
                    }
                    KvFormat::Fp32 | KvFormat::HqK4V3 => unreachable!(),
                }
                enc.finish().unwrap();
                k_caches.push(kc);
                v_caches.push(vc);
            }

            let q_idx_rot_batched_buf = dev.buffer(total_rows * idx_q_cols * 2).unwrap();
            let q_idx_rot_batched =
                RawBf16Act::unpadded(q_idx_rot_batched_buf.clone(), total_rows, idx_q_cols)
                    .unwrap();
            let scores_batched = dev.buffer(total_rows * score_stride * 4).unwrap();
            let topk_batched = dev.buffer(total_rows * topk_blocks * 4).unwrap();
            let qends_batched = dev.buffer(total_rows * 4).unwrap();
            let out_batched = dev.buffer(total_rows * nq * hd * 4).unwrap();

            let cfg = BlockSparseTreeBufR8Batched8Config {
                num_q_heads: nq,
                num_kv_heads: nkv,
                head_dim: hd,
                block_size,
                topk_stride: topk_blocks,
                kv_format,
                kv_row_bytes,
                kv_scales_offset,
                scale,
            };
            let attn_lanes = [
                BlockSparseTreeBufR8Lane {
                    row_offset: 0,
                    tokens: lane_tokens[0],
                    topk_blocks: if lane_sparse[0] {
                        topk_blocks
                    } else {
                        lane_active_blocks[0]
                    },
                    cache_len: lane_old_lens[0] + lane_tokens[0],
                    tree_base: lane_old_lens[0],
                    anc_mask_offset: 0,
                    k_cache: &k_caches[0],
                    v_cache: &v_caches[0],
                    anc_masks_buf: &anc0_buf,
                },
                BlockSparseTreeBufR8Lane {
                    row_offset: lane_tokens[0],
                    tokens: lane_tokens[1],
                    topk_blocks: if lane_sparse[1] {
                        topk_blocks
                    } else {
                        lane_active_blocks[1]
                    },
                    cache_len: lane_old_lens[1] + lane_tokens[1],
                    tree_base: lane_old_lens[1],
                    anc_mask_offset: 0,
                    k_cache: &k_caches[1],
                    v_cache: &v_caches[1],
                    anc_masks_buf: &anc1_buf,
                },
            ];
            let partial_cap = 8 * 1024 * 1024usize;
            let meta_cap = 512 * 1024usize;
            let partial_batched = dev.buffer(partial_cap).unwrap();
            let meta_batched = dev.buffer(meta_cap).unwrap();
            let splits = select_block_sparse_tree_r8_batched8_splits(
                cfg,
                &attn_lanes,
                partial_cap,
                meta_cap,
            );
            assert!(splits >= 1);

            {
                let enc = dev.encode_plain().unwrap();
                encode_block_indexer_q_f32_mrope_bf16_batched8(
                    &enc,
                    idx_heads,
                    idx_hd,
                    idx_rot,
                    theta,
                    &q_idx_norm_act,
                    &selector_buf,
                    &q_idx_rot_batched,
                    &[
                        BlockIndexerQPrepLane {
                            row_offset: 0,
                            tokens: lane_tokens[0],
                            pos_offset: lane_old_lens[0],
                            positions: &pos_bufs[0],
                        },
                        BlockIndexerQPrepLane {
                            row_offset: lane_tokens[0],
                            tokens: lane_tokens[1],
                            pos_offset: lane_old_lens[1],
                            positions: &pos_bufs[1],
                        },
                    ],
                )
                .unwrap();
                let pooled_acts: Vec<RawBf16Act> = pooled_bufs
                    .iter()
                    .map(|b| RawBf16Act::unpadded(b.clone(), max_blocks, idx_hd).unwrap())
                    .collect();
                encode_block_indexer_score_bf16_batched8(
                    &enc,
                    idx_heads,
                    idx_hd,
                    block_size,
                    score_stride,
                    &q_idx_rot_batched,
                    &scores_batched,
                    &[
                        BlockIndexerScoreBf16Lane {
                            row_offset: 0,
                            tokens: lane_tokens[0],
                            num_blocks: lane_active_blocks[0],
                            query_offset: lane_old_lens[0],
                            pooled_k: &pooled_acts[0],
                        },
                        BlockIndexerScoreBf16Lane {
                            row_offset: lane_tokens[0],
                            tokens: lane_tokens[1],
                            num_blocks: 0,
                            query_offset: lane_old_lens[1],
                            pooled_k: &pooled_acts[1],
                        },
                    ],
                )
                .unwrap();
                encode_block_indexer_topk_batched8(
                    &enc,
                    block_size,
                    score_stride,
                    topk_blocks,
                    &scores_batched,
                    &topk_batched,
                    &qends_batched,
                    &[
                        BlockIndexerTopkLane {
                            row_offset: 0,
                            tokens: lane_tokens[0],
                            num_blocks: lane_active_blocks[0],
                            topk_blocks,
                            query_offset: lane_old_lens[0],
                            dense_only: false,
                        },
                        BlockIndexerTopkLane {
                            row_offset: lane_tokens[0],
                            tokens: lane_tokens[1],
                            num_blocks: 0,
                            topk_blocks: lane_active_blocks[1],
                            query_offset: lane_old_lens[1],
                            dense_only: true,
                        },
                    ],
                )
                .unwrap();
                encode_block_sparse_gqa_tree_buf_tensor_r8_batched8(
                    &enc,
                    cfg,
                    &attn_lanes,
                    &q_attn_buf,
                    &topk_batched,
                    &qends_batched,
                    &out_batched,
                    &partial_batched,
                    &meta_batched,
                    splits,
                )
                .unwrap();
                enc.finish().unwrap();
            }

            let out_batched_host = out_batched.read_f32().unwrap();
            let qends_batched_host = read_i32_buf(&qends_batched, total_rows);
            let topk_batched_host = read_i32_buf(&topk_batched, total_rows * topk_blocks);

            let row_offsets = [0usize, lane_tokens[0]];
            let ancs = [&anc0_buf, &anc1_buf];
            for lane in 0..2 {
                let rows = lane_tokens[lane];
                let old_len = lane_old_lens[lane];
                let active_blocks = lane_active_blocks[lane];
                let eff_topk = if lane_sparse[lane] {
                    topk_blocks
                } else {
                    active_blocks
                };

                let q_norm_lane = dev
                    .buffer_view(
                        &q_idx_norm_buf,
                        row_offsets[lane] * idx_q_cols * 4,
                        rows * idx_q_cols * 4,
                    )
                    .unwrap();
                let q_rot_ref_buf = dev.buffer(rows * idx_q_cols * 2).unwrap();
                let scores_ref = dev.buffer(rows * active_blocks.max(1) * 4).unwrap();
                let topk_ref = dev.buffer(rows * eff_topk * 4).unwrap();
                let qends_ref = dev.buffer(rows * 4).unwrap();
                let q_attn_lane = dev
                    .buffer_view(
                        &q_attn_buf,
                        row_offsets[lane] * nq * hd * 4,
                        rows * nq * hd * 4,
                    )
                    .unwrap();
                let out_ref = dev.buffer(rows * nq * hd * 4).unwrap();
                let partial_ref = dev.buffer(partial_cap).unwrap();
                let meta_ref = dev.buffer(meta_cap).unwrap();

                let enc = dev.encode_plain().unwrap();
                if lane_sparse[lane] {
                    let q_norm_act = F32Act::new(q_norm_lane, rows, idx_q_cols).unwrap();
                    let q_rot_act =
                        RawBf16Act::unpadded(q_rot_ref_buf.clone(), rows, idx_q_cols).unwrap();
                    encode_block_indexer_q_f32_mrope_bf16_batched8(
                        &enc,
                        idx_heads,
                        idx_hd,
                        idx_rot,
                        theta,
                        &q_norm_act,
                        &selector_buf,
                        &q_rot_act,
                        &[BlockIndexerQPrepLane {
                            row_offset: 0,
                            tokens: rows,
                            pos_offset: old_len,
                            positions: &pos_bufs[lane],
                        }],
                    )
                    .unwrap();
                    let pooled_act =
                        RawBf16Act::unpadded(pooled_bufs[lane].clone(), max_blocks, idx_hd)
                            .unwrap();
                    let score_shape = BlockIndexerScoreShape::new(
                        rows,
                        idx_heads,
                        idx_hd,
                        active_blocks,
                        block_size,
                        old_len,
                    )
                    .unwrap();
                    encode_block_indexer_score_bf16(
                        &enc,
                        score_shape,
                        &q_rot_act,
                        &pooled_act,
                        &scores_ref,
                    )
                    .unwrap();
                    let topk_shape = BlockIndexerTopkShape::new(
                        rows,
                        active_blocks,
                        eff_topk,
                        block_size,
                        old_len,
                        false,
                    )
                    .unwrap();
                    encode_block_indexer_topk(&enc, topk_shape, &scores_ref, &topk_ref, &qends_ref)
                        .unwrap();
                } else {
                    let topk_shape =
                        BlockIndexerTopkShape::new(rows, 0, eff_topk, block_size, old_len, true)
                            .unwrap();
                    encode_block_indexer_topk(&enc, topk_shape, &scores_ref, &topk_ref, &qends_ref)
                        .unwrap();
                }

                let direct_shape = BlockSparseGqaDirectShape::new(
                    rows,
                    nq,
                    nkv,
                    hd,
                    eff_topk,
                    block_size,
                    old_len + rows,
                    kv_format,
                    kv_row_bytes,
                    kv_scales_offset,
                    scale,
                )
                .unwrap();
                let ref_splits =
                    plan_block_sparse_splits_r8(direct_shape, BLOCK_SPARSE_MAX_SPLITS).0;
                encode_block_sparse_gqa_tree_buf_tensor_r8(
                    &enc,
                    direct_shape,
                    old_len,
                    ancs[lane],
                    0,
                    &q_attn_lane,
                    &k_caches[lane],
                    &v_caches[lane],
                    &topk_ref,
                    &qends_ref,
                    &out_ref,
                    &partial_ref,
                    &meta_ref,
                    ref_splits,
                )
                .unwrap();
                enc.finish().unwrap();

                let qends_ref_host = read_i32_buf(&qends_ref, rows);
                assert_eq!(
                    &qends_batched_host[row_offsets[lane]..row_offsets[lane] + rows],
                    &qends_ref_host[..],
                    "lane {lane} query_ends mismatch"
                );
                let topk_ref_host = read_i32_buf(&topk_ref, rows * eff_topk);
                for r in 0..rows {
                    let b_row = &topk_batched_host[(row_offsets[lane] + r) * topk_blocks
                        ..(row_offsets[lane] + r) * topk_blocks + eff_topk];
                    let r_row = &topk_ref_host[r * eff_topk..(r + 1) * eff_topk];
                    assert_eq!(b_row, r_row, "lane {lane} row {r} topk mismatch");
                }
                let out_ref_host = out_ref.read_f32().unwrap();
                let out_b_slice = &out_batched_host
                    [row_offsets[lane] * nq * hd..(row_offsets[lane] + rows) * nq * hd];
                let mut max_abs = 0.0f32;
                for (&a, &b) in out_b_slice.iter().zip(out_ref_host.iter()) {
                    assert!(a.is_finite() && b.is_finite());
                    max_abs = max_abs.max((a - b).abs());
                }
                assert!(
                    max_abs <= 1e-3,
                    "kv_format={kv_format:?} lane={lane} max_abs={max_abs}"
                );
            }
        }
    }

    #[test]
    fn batched_phase0_tree_compaction_matches_single_lane_reference() {
        let dev = open_gated_hc_device();
        let path0: &[usize] = &[0, 2, 4, 6];
        let path1: &[usize] = &[0, 1, 3, 5, 7];
        let paths: [&[usize]; 2] = [path0, path1];

        let hidden = 2048usize;
        let max_rows = 24usize;
        let cap_offs = [0usize, 10usize];
        let mut cap_slots_batched = Vec::new();
        let mut cap_slots_ref = Vec::new();
        for s in 0..5 {
            let init = det_f32(max_rows * hidden, 10 + s as u64, 1.0);
            cap_slots_batched.push(write_f32_buf(&dev, &init));
            cap_slots_ref.push(write_f32_buf(&dev, &init));
        }
        let slot_refs: Vec<&Buffer> = cap_slots_batched.iter().collect();
        let cap_lanes = [
            CaptureCompactTreeLane {
                row_offset: cap_offs[0],
                path: path0,
            },
            CaptureCompactTreeLane {
                row_offset: cap_offs[1],
                path: path1,
            },
        ];
        {
            let enc = dev.encode_plain().unwrap();
            encode_capture_compact_tree_rows_batched8(&enc, hidden, &slot_refs, &cap_lanes)
                .unwrap();
            enc.finish().unwrap();
        }
        let tmp_cap = dev.buffer(8 * hidden * 4).unwrap();
        for (lane, path) in paths.iter().enumerate() {
            let path_i32: Vec<i32> = path.iter().map(|&x| x as i32).collect();
            let pbuf = write_i32_buf(&dev, &path_i32);
            let max_node = path.iter().copied().max().unwrap();
            let row_bytes = hidden * 4;
            let enc = dev.encode_plain().unwrap();
            for slot in &cap_slots_ref {
                let src = dev
                    .buffer_view(slot, cap_offs[lane] * row_bytes, (max_node + 1) * row_bytes)
                    .unwrap();
                let dst = dev
                    .buffer_view(slot, cap_offs[lane] * row_bytes, path.len() * row_bytes)
                    .unwrap();
                encode_gdn_gather_rows_f32(&enc, &src, &tmp_cap, &pbuf, path.len(), hidden)
                    .unwrap();
                encode_gdn_copy_f32(&enc, &tmp_cap, &dst, path.len() * hidden).unwrap();
            }
            enc.finish().unwrap();
        }
        for s in 0..5 {
            assert_eq!(
                cap_slots_batched[s].read_f32().unwrap(),
                cap_slots_ref[s].read_f32().unwrap(),
                "capture slot {s} mismatch"
            );
        }

        let conv_dim = 6144usize;
        let hv = 32usize;
        let cap_rows = 16usize;
        let conv_elems = cap_rows * conv_dim;
        let gate_elems = cap_rows * hv;
        let slot_elems = 2 * conv_elems + 2 * gate_elems;
        let mut gdn_slabs_batched = Vec::new();
        let mut gdn_slabs_ref = Vec::new();
        let slab_active_slot = [0usize, 1usize, 1usize, 0usize];
        let slab_path_idx = [0usize, 0usize, 1usize, 1usize];
        for i in 0..4 {
            let init = det_f32(2 * slot_elems, 50 + i as u64, 1.0);
            gdn_slabs_batched.push(write_f32_buf(&dev, &init));
            gdn_slabs_ref.push(write_f32_buf(&dev, &init));
        }
        let gdn_args: Vec<GdnCompactTreeSlabArg<'_>> = (0..4)
            .map(|i| GdnCompactTreeSlabArg {
                slab: &gdn_slabs_batched[i],
                cap_rows,
                cur_slot: slab_active_slot[i],
                path_idx: slab_path_idx[i],
            })
            .collect();
        {
            let enc = dev.encode_plain().unwrap();
            encode_gdn_compact_tree_pending_batched30(&enc, conv_dim, hv, &gdn_args, &paths)
                .unwrap();
            enc.finish().unwrap();
        }
        for i in 0..4 {
            let path = paths[slab_path_idx[i]];
            let path_i32: Vec<i32> = path.iter().map(|&x| x as i32).collect();
            let pbuf = write_i32_buf(&dev, &path_i32);
            let base = slab_active_slot[i] * slot_elems * 4;
            let qkv = dev
                .buffer_view(&gdn_slabs_ref[i], base, conv_elems * 4)
                .unwrap();
            let conv = dev
                .buffer_view(&gdn_slabs_ref[i], base + conv_elems * 4, conv_elems * 4)
                .unwrap();
            let g = dev
                .buffer_view(&gdn_slabs_ref[i], base + 2 * conv_elems * 4, gate_elems * 4)
                .unwrap();
            let beta = dev
                .buffer_view(
                    &gdn_slabs_ref[i],
                    base + (2 * conv_elems + gate_elems) * 4,
                    gate_elems * 4,
                )
                .unwrap();
            let enc = dev.encode_plain().unwrap();
            encode_gdn_compact_tree_pending(
                &enc,
                &qkv,
                &qkv,
                &conv,
                &conv,
                &g,
                &g,
                &beta,
                &beta,
                &pbuf,
                path.len(),
                conv_dim,
                hv,
            )
            .unwrap();
            enc.finish().unwrap();
            assert_eq!(
                gdn_slabs_batched[i].read_f32().unwrap(),
                gdn_slabs_ref[i].read_f32().unwrap(),
                "gdn slab {i} mismatch"
            );
        }

        let old_lens = [32usize, 32usize, 48usize, 48usize];
        let kv_row_bytes_arr = [576usize, 576usize, 1024usize, 1024usize];
        let idx_row_bytes = 256usize;
        let qsa_rows = 64usize;
        let mut qsa_k_b = Vec::new();
        let mut qsa_v_b = Vec::new();
        let mut qsa_i_b = Vec::new();
        let mut qsa_k_r = Vec::new();
        let mut qsa_v_r = Vec::new();
        let mut qsa_i_r = Vec::new();
        for (i, &kv_rb) in kv_row_bytes_arr.iter().enumerate() {
            let kw = qsa_rows * (kv_rb / 4);
            let iw = qsa_rows * (idx_row_bytes / 4);
            let kh: Vec<u32> = (0..kw).map(|x| (x as u32) ^ (i as u32 * 997)).collect();
            let vh: Vec<u32> = (0..kw)
                .map(|x| (x as u32).wrapping_add(12345 + i as u32))
                .collect();
            let ih: Vec<u32> = (0..iw)
                .map(|x| (x as u32).wrapping_mul(31 + i as u32))
                .collect();
            qsa_k_b.push(write_u32_buf(&dev, &kh));
            qsa_k_r.push(write_u32_buf(&dev, &kh));
            qsa_v_b.push(write_u32_buf(&dev, &vh));
            qsa_v_r.push(write_u32_buf(&dev, &vh));
            qsa_i_b.push(write_u32_buf(&dev, &ih));
            qsa_i_r.push(write_u32_buf(&dev, &ih));
        }
        let qsa_args: Vec<QsaCompactTreeKvLayerArg<'_>> = (0..4)
            .map(|i| QsaCompactTreeKvLayerArg {
                old_len: old_lens[i],
                kv_row_bytes: kv_row_bytes_arr[i],
                idx_row_bytes,
                path_idx: slab_path_idx[i],
                k_cache: &qsa_k_b[i],
                v_cache: &qsa_v_b[i],
                idx_raw_keys: &qsa_i_b[i],
            })
            .collect();
        {
            let enc = dev.encode_plain().unwrap();
            encode_qsa_compact_tree_kv_batched10(&enc, &qsa_args, &paths).unwrap();
            enc.finish().unwrap();
        }
        for i in 0..4 {
            let enc = dev.encode_plain().unwrap();
            encode_qsa_compact_tree_kv(
                &enc,
                old_lens[i],
                paths[slab_path_idx[i]],
                kv_row_bytes_arr[i],
                idx_row_bytes,
                &qsa_k_r[i],
                &qsa_v_r[i],
                &qsa_i_r[i],
            )
            .unwrap();
            enc.finish().unwrap();
            assert_eq!(
                qsa_k_b[i].read_u32().unwrap(),
                qsa_k_r[i].read_u32().unwrap(),
                "qsa k {i}"
            );
            assert_eq!(
                qsa_v_b[i].read_u32().unwrap(),
                qsa_v_r[i].read_u32().unwrap(),
                "qsa v {i}"
            );
            assert_eq!(
                qsa_i_b[i].read_u32().unwrap(),
                qsa_i_r[i].read_u32().unwrap(),
                "qsa idx {i}"
            );
        }
    }

    #[test]
    fn batched8_qsa_and_phase0_asymmetric_pooled_w16_parity() {
        let dev = open_gated_hc_device();
        if !dev.supports_block_sparse_tensor() {
            return;
        }
        let nq = 16usize;
        let nkv = 2usize;
        let hd = 256usize;
        let kv_dim = nkv * hd;
        let idx_heads = 4usize;
        let idx_hd = 128usize;
        let idx_q_cols = idx_heads * idx_hd;
        let idx_rot = 64usize;
        let block_size = 16usize;
        let topk_blocks = 8usize;
        let theta = 10_000_000.0f32;
        let scale = 1.0f32 / (hd as f32).sqrt();

        let mut selector_host = [0i32; 32];
        for (i, s) in selector_host.iter_mut().enumerate() {
            *s = (i % 3) as i32;
        }
        let selector_buf = write_i32_buf(&dev, &selector_host);

        // Build deterministic valid tree ancestor masks for up to 16 nodes:
        // node 0 is root, nodes 1..15 branch across depths 1..7 with ancestor < node.
        let build_tree_anc_masks = |w: usize, alt: bool| -> Vec<u32> {
            let parents: [i32; 16] = if !alt {
                [-1, 0, 1, 2, 0, 4, 5, 1, 7, 2, 9, 4, 11, 6, 8, 10]
            } else {
                [-1, 0, 0, 1, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]
            };
            let mut masks = vec![0u32; w];
            for i in 0..w {
                let mut m = 1u32 << i;
                let mut cur = parents[i];
                while cur >= 0 {
                    m |= 1u32 << (cur as u32);
                    cur = parents[cur as usize];
                }
                masks[i] = m;
            }
            masks
        };

        // Verify all pooled asymmetric `(W_0, W_1)` pairs exercising `W > 8` (`tile_idx = 1`),
        // `W = 1` degenerate companion lane, and full `M32` (`16 + 16 = 32`).
        for &(lane_tokens, lane_old_lens) in &[
            ([12usize, 4usize], [256usize, 96usize]),
            ([15usize, 1usize], [256usize, 64usize]),
            ([16usize, 16usize], [256usize, 272usize]),
        ] {
            let lane_active_blocks = [lane_old_lens[0] / block_size, lane_old_lens[1] / block_size];
            let lane_sparse = [
                lane_active_blocks[0] > topk_blocks,
                lane_active_blocks[1] > topk_blocks,
            ];
            let total_rows = lane_tokens[0] + lane_tokens[1];
            let max_ctx = 320usize;
            let max_blocks = max_ctx / block_size;
            let score_stride = lane_active_blocks[0].max(lane_active_blocks[1]);

            let q_idx_norm_host = det_f32(total_rows * idx_q_cols, 41 + total_rows as u64, 0.5);
            let q_idx_norm_buf = write_f32_buf(&dev, &q_idx_norm_host);
            let q_idx_norm_act =
                F32Act::new(q_idx_norm_buf.clone(), total_rows, idx_q_cols).unwrap();
            let q_attn_host = det_f32(total_rows * nq * hd, 73 + total_rows as u64, 0.25);
            let q_attn_buf = write_f32_buf(&dev, &q_attn_host);

            // Pack both lanes' ancestor masks into one shared buffer at `i * 16` stride,
            // matching `forward_speculative_lanes_1sync_tree_with`'s `DRAFT_SELECT_MAX_WIDTH` layout.
            let mut shared_anc = vec![0u32; 32];
            let m0 = build_tree_anc_masks(lane_tokens[0], false);
            let m1 = build_tree_anc_masks(lane_tokens[1], true);
            shared_anc[..lane_tokens[0]].copy_from_slice(&m0);
            shared_anc[16..16 + lane_tokens[1]].copy_from_slice(&m1);
            let shared_anc_buf = write_u32_buf(&dev, &shared_anc);

            let mut pos_bufs = Vec::new();
            let mut pooled_bufs = Vec::new();
            let mut k_f32_host = Vec::new();
            let mut v_f32_host = Vec::new();
            for lane in 0..2 {
                let mut pos = vec![0i32; max_ctx * 3];
                for r in 0..max_ctx {
                    let p = (r + lane * 13) as i32;
                    pos[r * 3] = p;
                    pos[r * 3 + 1] = p;
                    pos[r * 3 + 2] = p;
                }
                pos_bufs.push(write_i32_buf(&dev, &pos));

                let pk_f32 = det_f32(max_blocks * idx_hd, 140 + lane as u64, 0.5);
                let pk_bf16: Vec<u16> = pk_f32.iter().map(|&v| f32_to_bf16_bits(v)).collect();
                pooled_bufs.push(write_u16_buf(&dev, &pk_bf16));

                let rows = lane_old_lens[lane] + lane_tokens[lane];
                k_f32_host.push(det_f32(rows * kv_dim, 240 + lane as u64, 0.3));
                v_f32_host.push(det_f32(rows * kv_dim, 340 + lane as u64, 0.3));
            }

            for kv_format in [KvFormat::Bf16, KvFormat::Int8] {
                let (kv_row_bytes, kv_scales_offset) = match kv_format {
                    KvFormat::Bf16 => (kv_dim * 2, 0usize),
                    KvFormat::Int8 => (
                        kv_dim + (kv_dim / 32) * 4,
                        state_codec_i8_b32_scales_offset(kv_dim),
                    ),
                    KvFormat::Fp32 | KvFormat::HqK4V3 => unreachable!(),
                };

                let mut k_caches = Vec::new();
                let mut v_caches = Vec::new();
                for lane in 0..2 {
                    let rows = lane_old_lens[lane] + lane_tokens[lane];
                    let kf_buf = write_f32_buf(&dev, &k_f32_host[lane]);
                    let vf_buf = write_f32_buf(&dev, &v_f32_host[lane]);
                    let kc = dev.buffer(rows * kv_row_bytes).unwrap();
                    let vc = dev.buffer(rows * kv_row_bytes).unwrap();
                    let enc = dev.encode_plain().unwrap();
                    match kv_format {
                        KvFormat::Bf16 => {
                            let s = StateCodecShape::packed_bf16(rows, kv_dim).unwrap();
                            encode_state_codec_f32_to_bf16(&enc, s, &kf_buf, 0, &kc, 0).unwrap();
                            encode_state_codec_f32_to_bf16(&enc, s, &vf_buf, 0, &vc, 0).unwrap();
                        }
                        KvFormat::Int8 => {
                            let s = StateCodecShape {
                                layers: rows,
                                elements_per_layer: kv_dim,
                                state_layer_bytes: kv_dim * 4,
                                encoded_layer_bytes: kv_row_bytes,
                            };
                            encode_state_codec_quantize_i8_b32(&enc, s, &kf_buf, 0, &kc, 0)
                                .unwrap();
                            encode_state_codec_quantize_i8_b32(&enc, s, &vf_buf, 0, &vc, 0)
                                .unwrap();
                        }
                        KvFormat::Fp32 | KvFormat::HqK4V3 => unreachable!(),
                    }
                    enc.finish().unwrap();
                    k_caches.push(kc);
                    v_caches.push(vc);
                }

                let q_idx_rot_batched_buf = dev.buffer(total_rows * idx_q_cols * 2).unwrap();
                let q_idx_rot_batched =
                    RawBf16Act::unpadded(q_idx_rot_batched_buf.clone(), total_rows, idx_q_cols)
                        .unwrap();
                let scores_batched = dev.buffer(total_rows * score_stride * 4).unwrap();
                let topk_batched = dev.buffer(total_rows * topk_blocks * 4).unwrap();
                let qends_batched = dev.buffer(total_rows * 4).unwrap();
                let out_batched = dev.buffer(total_rows * nq * hd * 4).unwrap();

                let cfg = BlockSparseTreeBufR8Batched8Config {
                    num_q_heads: nq,
                    num_kv_heads: nkv,
                    head_dim: hd,
                    block_size,
                    topk_stride: topk_blocks,
                    kv_format,
                    kv_row_bytes,
                    kv_scales_offset,
                    scale,
                };
                let attn_lanes = [
                    BlockSparseTreeBufR8Lane {
                        row_offset: 0,
                        tokens: lane_tokens[0],
                        topk_blocks: if lane_sparse[0] {
                            topk_blocks
                        } else {
                            lane_active_blocks[0]
                        },
                        cache_len: lane_old_lens[0] + lane_tokens[0],
                        tree_base: lane_old_lens[0],
                        anc_mask_offset: 0,
                        k_cache: &k_caches[0],
                        v_cache: &v_caches[0],
                        anc_masks_buf: &shared_anc_buf,
                    },
                    BlockSparseTreeBufR8Lane {
                        row_offset: lane_tokens[0],
                        tokens: lane_tokens[1],
                        topk_blocks: if lane_sparse[1] {
                            topk_blocks
                        } else {
                            lane_active_blocks[1]
                        },
                        cache_len: lane_old_lens[1] + lane_tokens[1],
                        tree_base: lane_old_lens[1],
                        anc_mask_offset: 16,
                        k_cache: &k_caches[1],
                        v_cache: &v_caches[1],
                        anc_masks_buf: &shared_anc_buf,
                    },
                ];
                let partial_cap = 16 * 1024 * 1024usize;
                let meta_cap = 512 * 1024usize;
                let partial_batched = dev.buffer(partial_cap).unwrap();
                let meta_batched = dev.buffer(meta_cap).unwrap();
                let splits = select_block_sparse_tree_r8_batched8_splits(
                    cfg,
                    &attn_lanes,
                    partial_cap,
                    meta_cap,
                );
                assert!(splits >= 1);

                {
                    let enc = dev.encode_plain().unwrap();
                    encode_block_indexer_q_f32_mrope_bf16_batched8(
                        &enc,
                        idx_heads,
                        idx_hd,
                        idx_rot,
                        theta,
                        &q_idx_norm_act,
                        &selector_buf,
                        &q_idx_rot_batched,
                        &[
                            BlockIndexerQPrepLane {
                                row_offset: 0,
                                tokens: lane_tokens[0],
                                pos_offset: lane_old_lens[0],
                                positions: &pos_bufs[0],
                            },
                            BlockIndexerQPrepLane {
                                row_offset: lane_tokens[0],
                                tokens: lane_tokens[1],
                                pos_offset: lane_old_lens[1],
                                positions: &pos_bufs[1],
                            },
                        ],
                    )
                    .unwrap();
                    let pooled_acts: Vec<RawBf16Act> = pooled_bufs
                        .iter()
                        .map(|b| RawBf16Act::unpadded(b.clone(), max_blocks, idx_hd).unwrap())
                        .collect();
                    encode_block_indexer_score_bf16_batched8(
                        &enc,
                        idx_heads,
                        idx_hd,
                        block_size,
                        score_stride,
                        &q_idx_rot_batched,
                        &scores_batched,
                        &[
                            BlockIndexerScoreBf16Lane {
                                row_offset: 0,
                                tokens: lane_tokens[0],
                                num_blocks: if lane_sparse[0] {
                                    lane_active_blocks[0]
                                } else {
                                    0
                                },
                                query_offset: lane_old_lens[0],
                                pooled_k: &pooled_acts[0],
                            },
                            BlockIndexerScoreBf16Lane {
                                row_offset: lane_tokens[0],
                                tokens: lane_tokens[1],
                                num_blocks: if lane_sparse[1] {
                                    lane_active_blocks[1]
                                } else {
                                    0
                                },
                                query_offset: lane_old_lens[1],
                                pooled_k: &pooled_acts[1],
                            },
                        ],
                    )
                    .unwrap();
                    encode_block_indexer_topk_batched8(
                        &enc,
                        block_size,
                        score_stride,
                        topk_blocks,
                        &scores_batched,
                        &topk_batched,
                        &qends_batched,
                        &[
                            BlockIndexerTopkLane {
                                row_offset: 0,
                                tokens: lane_tokens[0],
                                num_blocks: if lane_sparse[0] {
                                    lane_active_blocks[0]
                                } else {
                                    0
                                },
                                topk_blocks: if lane_sparse[0] {
                                    topk_blocks
                                } else {
                                    lane_active_blocks[0].max(1)
                                },
                                query_offset: lane_old_lens[0],
                                dense_only: !lane_sparse[0],
                            },
                            BlockIndexerTopkLane {
                                row_offset: lane_tokens[0],
                                tokens: lane_tokens[1],
                                num_blocks: if lane_sparse[1] {
                                    lane_active_blocks[1]
                                } else {
                                    0
                                },
                                topk_blocks: if lane_sparse[1] {
                                    topk_blocks
                                } else {
                                    lane_active_blocks[1].max(1)
                                },
                                query_offset: lane_old_lens[1],
                                dense_only: !lane_sparse[1],
                            },
                        ],
                    )
                    .unwrap();
                    encode_block_sparse_gqa_tree_buf_tensor_r8_batched8(
                        &enc,
                        cfg,
                        &attn_lanes,
                        &q_attn_buf,
                        &topk_batched,
                        &qends_batched,
                        &out_batched,
                        &partial_batched,
                        &meta_batched,
                        splits,
                    )
                    .unwrap();
                    enc.finish().unwrap();
                }

                let out_batched_host = out_batched.read_f32().unwrap();
                let row_offsets = [0usize, lane_tokens[0]];
                let anc_offsets = [0usize, 16usize];
                for lane in 0..2 {
                    let rows = lane_tokens[lane];
                    let old_len = lane_old_lens[lane];
                    let active_blocks = lane_active_blocks[lane];
                    let eff_topk = if lane_sparse[lane] {
                        topk_blocks
                    } else {
                        active_blocks
                    };
                    let q_norm_lane = dev
                        .buffer_view(
                            &q_idx_norm_buf,
                            row_offsets[lane] * idx_q_cols * 4,
                            rows * idx_q_cols * 4,
                        )
                        .unwrap();
                    let q_rot_ref_buf = dev.buffer(rows * idx_q_cols * 2).unwrap();
                    let scores_ref = dev.buffer(rows * active_blocks.max(1) * 4).unwrap();
                    let topk_ref = dev.buffer(rows * eff_topk.max(1) * 4).unwrap();
                    let qends_ref = dev.buffer(rows * 4).unwrap();
                    let q_attn_lane = dev
                        .buffer_view(
                            &q_attn_buf,
                            row_offsets[lane] * nq * hd * 4,
                            rows * nq * hd * 4,
                        )
                        .unwrap();
                    let out_ref = dev.buffer(rows * nq * hd * 4).unwrap();
                    let partial_ref = dev.buffer(partial_cap).unwrap();
                    let meta_ref = dev.buffer(meta_cap).unwrap();

                    let enc = dev.encode_plain().unwrap();
                    if lane_sparse[lane] {
                        let q_norm_act = F32Act::new(q_norm_lane, rows, idx_q_cols).unwrap();
                        let q_rot_act =
                            RawBf16Act::unpadded(q_rot_ref_buf.clone(), rows, idx_q_cols).unwrap();
                        encode_block_indexer_q_f32_mrope_bf16_batched8(
                            &enc,
                            idx_heads,
                            idx_hd,
                            idx_rot,
                            theta,
                            &q_norm_act,
                            &selector_buf,
                            &q_rot_act,
                            &[BlockIndexerQPrepLane {
                                row_offset: 0,
                                tokens: rows,
                                pos_offset: old_len,
                                positions: &pos_bufs[lane],
                            }],
                        )
                        .unwrap();
                        let pooled_act =
                            RawBf16Act::unpadded(pooled_bufs[lane].clone(), max_blocks, idx_hd)
                                .unwrap();
                        let score_shape = BlockIndexerScoreShape::new(
                            rows,
                            idx_heads,
                            idx_hd,
                            active_blocks,
                            block_size,
                            old_len,
                        )
                        .unwrap();
                        encode_block_indexer_score_bf16(
                            &enc,
                            score_shape,
                            &q_rot_act,
                            &pooled_act,
                            &scores_ref,
                        )
                        .unwrap();
                        let topk_shape = BlockIndexerTopkShape::new(
                            rows,
                            active_blocks,
                            eff_topk,
                            block_size,
                            old_len,
                            false,
                        )
                        .unwrap();
                        encode_block_indexer_topk(
                            &enc,
                            topk_shape,
                            &scores_ref,
                            &topk_ref,
                            &qends_ref,
                        )
                        .unwrap();
                    } else {
                        let topk_shape = BlockIndexerTopkShape::new(
                            rows,
                            0,
                            eff_topk.max(1),
                            block_size,
                            old_len,
                            true,
                        )
                        .unwrap();
                        encode_block_indexer_topk(
                            &enc,
                            topk_shape,
                            &scores_ref,
                            &topk_ref,
                            &qends_ref,
                        )
                        .unwrap();
                    }
                    let direct_shape = BlockSparseGqaDirectShape::new(
                        rows,
                        nq,
                        nkv,
                        hd,
                        eff_topk,
                        block_size,
                        old_len + rows,
                        kv_format,
                        kv_row_bytes,
                        kv_scales_offset,
                        scale,
                    )
                    .unwrap();
                    let ref_splits =
                        plan_block_sparse_splits_r8(direct_shape, BLOCK_SPARSE_MAX_SPLITS).0;
                    encode_block_sparse_gqa_tree_buf_tensor_r8(
                        &enc,
                        direct_shape,
                        old_len,
                        &shared_anc_buf,
                        anc_offsets[lane],
                        &q_attn_lane,
                        &k_caches[lane],
                        &v_caches[lane],
                        &topk_ref,
                        &qends_ref,
                        &out_ref,
                        &partial_ref,
                        &meta_ref,
                        ref_splits,
                    )
                    .unwrap();
                    enc.finish().unwrap();

                    let out_ref_host = out_ref.read_f32().unwrap();
                    let out_b_slice = &out_batched_host
                        [row_offsets[lane] * nq * hd..(row_offsets[lane] + rows) * nq * hd];
                    let mut max_abs = 0.0f32;
                    for (&a, &b) in out_b_slice.iter().zip(out_ref_host.iter()) {
                        assert!(a.is_finite() && b.is_finite());
                        max_abs = max_abs.max((a - b).abs());
                    }
                    assert!(
                        max_abs <= 1e-3,
                        "widths={lane_tokens:?} kv_format={kv_format:?} lane={lane} max_abs={max_abs}"
                    );
                }
            }
        }

        // Verify batched Phase-0 tree compaction on asymmetric W<=16 paths reaching node 15.
        let path_w15: &[usize] = &[0, 2, 5, 9, 12, 14];
        let path_w16: &[usize] = &[0, 1, 4, 8, 11, 13, 15];
        let paths: [&[usize]; 2] = [path_w15, path_w16];
        let hidden = 512usize;
        let max_rows = 32usize;
        let cap_offs = [0usize, 16usize];
        let init_cap = det_f32(max_rows * hidden, 901, 1.0);
        let cap_batched = write_f32_buf(&dev, &init_cap);
        let cap_ref = write_f32_buf(&dev, &init_cap);
        {
            let enc = dev.encode_plain().unwrap();
            encode_capture_compact_tree_rows_batched8(
                &enc,
                hidden,
                &[&cap_batched],
                &[
                    CaptureCompactTreeLane {
                        row_offset: cap_offs[0],
                        path: path_w15,
                    },
                    CaptureCompactTreeLane {
                        row_offset: cap_offs[1],
                        path: path_w16,
                    },
                ],
            )
            .unwrap();
            enc.finish().unwrap();
        }
        let tmp_cap = dev.buffer(16 * hidden * 4).unwrap();
        for (lane, path) in paths.iter().enumerate() {
            let path_i32: Vec<i32> = path.iter().map(|&x| x as i32).collect();
            let pbuf = write_i32_buf(&dev, &path_i32);
            let max_node = path.iter().copied().max().unwrap();
            let row_bytes = hidden * 4;
            let enc = dev.encode_plain().unwrap();
            let src = dev
                .buffer_view(
                    &cap_ref,
                    cap_offs[lane] * row_bytes,
                    (max_node + 1) * row_bytes,
                )
                .unwrap();
            let dst = dev
                .buffer_view(&cap_ref, cap_offs[lane] * row_bytes, path.len() * row_bytes)
                .unwrap();
            encode_gdn_gather_rows_f32(&enc, &src, &tmp_cap, &pbuf, path.len(), hidden).unwrap();
            encode_gdn_copy_f32(&enc, &tmp_cap, &dst, path.len() * hidden).unwrap();
            enc.finish().unwrap();
        }
        assert_eq!(cap_batched.read_f32().unwrap(), cap_ref.read_f32().unwrap());

        let old_lens = [32usize, 48usize];
        let kv_rb = 576usize;
        let idx_rb = 256usize;
        let qsa_rows = 80usize;
        let mut qk_b = Vec::new();
        let mut qv_b = Vec::new();
        let mut qi_b = Vec::new();
        let mut qk_r = Vec::new();
        let mut qv_r = Vec::new();
        let mut qi_r = Vec::new();
        for i in 0..2 {
            let kw = qsa_rows * (kv_rb / 4);
            let iw = qsa_rows * (idx_rb / 4);
            let kh: Vec<u32> = (0..kw).map(|x| (x as u32) ^ (i as u32 * 733)).collect();
            let vh: Vec<u32> = (0..kw)
                .map(|x| (x as u32).wrapping_add(77 + i as u32))
                .collect();
            let ih: Vec<u32> = (0..iw)
                .map(|x| (x as u32).wrapping_mul(17 + i as u32))
                .collect();
            qk_b.push(write_u32_buf(&dev, &kh));
            qk_r.push(write_u32_buf(&dev, &kh));
            qv_b.push(write_u32_buf(&dev, &vh));
            qv_r.push(write_u32_buf(&dev, &vh));
            qi_b.push(write_u32_buf(&dev, &ih));
            qi_r.push(write_u32_buf(&dev, &ih));
        }
        let qsa_args: Vec<QsaCompactTreeKvLayerArg<'_>> = (0..2)
            .map(|i| QsaCompactTreeKvLayerArg {
                old_len: old_lens[i],
                kv_row_bytes: kv_rb,
                idx_row_bytes: idx_rb,
                path_idx: i,
                k_cache: &qk_b[i],
                v_cache: &qv_b[i],
                idx_raw_keys: &qi_b[i],
            })
            .collect();
        {
            let enc = dev.encode_plain().unwrap();
            encode_qsa_compact_tree_kv_batched10(&enc, &qsa_args, &paths).unwrap();
            enc.finish().unwrap();
        }
        for i in 0..2 {
            let enc = dev.encode_plain().unwrap();
            encode_qsa_compact_tree_kv(
                &enc,
                old_lens[i],
                paths[i],
                kv_rb,
                idx_rb,
                &qk_r[i],
                &qv_r[i],
                &qi_r[i],
            )
            .unwrap();
            enc.finish().unwrap();
            assert_eq!(qk_b[i].read_u32().unwrap(), qk_r[i].read_u32().unwrap());
            assert_eq!(qv_b[i].read_u32().unwrap(), qv_r[i].read_u32().unwrap());
            assert_eq!(qi_b[i].read_u32().unwrap(), qi_r[i].read_u32().unwrap());
        }
    }

    #[test]
    #[ignore]
    fn bench_batched8_qsa_and_phase0_compaction_m5_max() {
        let dev = open_gated_hc_device();
        if !dev.supports_block_sparse_tensor() {
            return;
        }
        let n_layers = 10usize;
        let n_lanes = 2usize;
        let nq = 16usize;
        let nkv = 2usize;
        let hd = 256usize;
        let kv_dim = nkv * hd;
        let idx_heads = 4usize;
        let idx_hd = 128usize;
        let idx_q_cols = idx_heads * idx_hd;
        let block_size = 16usize;
        let topk_blocks = 512usize;
        let kv_len = 32768usize;
        let active_blocks = kv_len / block_size;
        let tokens = 8usize;
        let total_rows = tokens * n_lanes;
        let kv_row_bytes = kv_dim + (kv_dim / 32) * 4;
        let kv_scales_offset = state_codec_i8_b32_scales_offset(kv_dim);
        let scale = 1.0f32 / (hd as f32).sqrt();

        let selector_buf = write_i32_buf(&dev, &[0; 32]);
        let q_idx_norm_buf = dev.buffer(total_rows * idx_q_cols * 4).unwrap();
        let q_idx_norm_act = F32Act::new(q_idx_norm_buf.clone(), total_rows, idx_q_cols).unwrap();
        let q_idx_rot_buf = dev.buffer(total_rows * idx_q_cols * 2).unwrap();
        let q_idx_rot_act =
            RawBf16Act::unpadded(q_idx_rot_buf.clone(), total_rows, idx_q_cols).unwrap();
        let q_attn_buf = dev.buffer(total_rows * nq * hd * 4).unwrap();
        let scores_buf = dev.buffer(total_rows * active_blocks * 4).unwrap();
        let topk_buf = dev.buffer(total_rows * topk_blocks * 4).unwrap();
        let qends_buf = dev.buffer(total_rows * 4).unwrap();
        let out_buf = dev.buffer(total_rows * nq * hd * 4).unwrap();
        let partial_cap = 32 * 1024 * 1024usize;
        let meta_cap = 512 * 1024usize;
        let partial_buf = dev.buffer(partial_cap).unwrap();
        let meta_buf = dev.buffer(meta_cap).unwrap();

        let mut pos_bufs = Vec::new();
        let mut anc_bufs = Vec::new();
        for _ in 0..n_lanes {
            pos_bufs.push(dev.buffer((kv_len + tokens) * 12).unwrap());
            anc_bufs.push(write_u32_buf(&dev, &[1, 3, 7, 11, 17, 49, 113, 177]));
        }
        let mut k_caches = Vec::new();
        let mut v_caches = Vec::new();
        let mut pooled_caches = Vec::new();
        for _ in 0..(n_layers * n_lanes) {
            k_caches.push(dev.buffer((kv_len + tokens) * kv_row_bytes).unwrap());
            v_caches.push(dev.buffer((kv_len + tokens) * kv_row_bytes).unwrap());
            pooled_caches.push(dev.buffer(active_blocks * idx_hd * 2).unwrap());
        }

        let cfg = BlockSparseTreeBufR8Batched8Config {
            num_q_heads: nq,
            num_kv_heads: nkv,
            head_dim: hd,
            block_size,
            topk_stride: topk_blocks,
            kv_format: KvFormat::Int8,
            kv_row_bytes,
            kv_scales_offset,
            scale,
        };
        let direct_shape = BlockSparseGqaDirectShape::new(
            tokens,
            nq,
            nkv,
            hd,
            topk_blocks,
            block_size,
            kv_len + tokens,
            KvFormat::Int8,
            kv_row_bytes,
            kv_scales_offset,
            scale,
        )
        .unwrap();
        let serial_splits = plan_block_sparse_splits_r8(direct_shape, BLOCK_SPARSE_MAX_SPLITS).0;
        let sample_lanes = [
            BlockSparseTreeBufR8Lane {
                row_offset: 0,
                tokens,
                topk_blocks,
                cache_len: kv_len + tokens,
                tree_base: kv_len,
                anc_mask_offset: 0,
                k_cache: &k_caches[0],
                v_cache: &v_caches[0],
                anc_masks_buf: &anc_bufs[0],
            },
            BlockSparseTreeBufR8Lane {
                row_offset: tokens,
                tokens,
                topk_blocks,
                cache_len: kv_len + tokens,
                tree_base: kv_len,
                anc_mask_offset: 0,
                k_cache: &k_caches[1],
                v_cache: &v_caches[1],
                anc_masks_buf: &anc_bufs[1],
            },
        ];
        let batched_splits =
            select_block_sparse_tree_r8_batched8_splits(cfg, &sample_lanes, partial_cap, meta_cap);

        let warmup = 3;
        let iters = 10;
        let mut serial_times = Vec::new();
        for it in 0..(warmup + iters) {
            let t0 = Instant::now();
            let enc = dev.encode_plain().unwrap();
            for l in 0..n_layers {
                for lane in 0..n_lanes {
                    let idx = l * n_lanes + lane;
                    let qn = dev
                        .buffer_view(
                            &q_idx_norm_buf,
                            lane * tokens * idx_q_cols * 4,
                            tokens * idx_q_cols * 4,
                        )
                        .unwrap();
                    let qn_act = F32Act::new(qn, tokens, idx_q_cols).unwrap();
                    let qr =
                        RawBf16Act::unpadded(q_idx_rot_buf.clone(), tokens, idx_q_cols).unwrap();
                    encode_block_indexer_q_f32_mrope_bf16_batched8(
                        &enc,
                        idx_heads,
                        idx_hd,
                        64,
                        10_000_000.0,
                        &qn_act,
                        &selector_buf,
                        &qr,
                        &[BlockIndexerQPrepLane {
                            row_offset: 0,
                            tokens,
                            pos_offset: kv_len,
                            positions: &pos_bufs[lane],
                        }],
                    )
                    .unwrap();
                    let pk =
                        RawBf16Act::unpadded(pooled_caches[idx].clone(), active_blocks, idx_hd)
                            .unwrap();
                    encode_block_indexer_score_bf16(
                        &enc,
                        BlockIndexerScoreShape::new(
                            tokens,
                            idx_heads,
                            idx_hd,
                            active_blocks,
                            block_size,
                            kv_len,
                        )
                        .unwrap(),
                        &qr,
                        &pk,
                        &scores_buf,
                    )
                    .unwrap();
                    encode_block_indexer_topk(
                        &enc,
                        BlockIndexerTopkShape::new(
                            tokens,
                            active_blocks,
                            topk_blocks,
                            block_size,
                            kv_len,
                            false,
                        )
                        .unwrap(),
                        &scores_buf,
                        &topk_buf,
                        &qends_buf,
                    )
                    .unwrap();
                    let qa = dev
                        .buffer_view(
                            &q_attn_buf,
                            lane * tokens * nq * hd * 4,
                            tokens * nq * hd * 4,
                        )
                        .unwrap();
                    let oa = dev
                        .buffer_view(&out_buf, lane * tokens * nq * hd * 4, tokens * nq * hd * 4)
                        .unwrap();
                    encode_block_sparse_gqa_tree_buf_tensor_r8(
                        &enc,
                        direct_shape,
                        kv_len,
                        &anc_bufs[lane],
                        0,
                        &qa,
                        &k_caches[idx],
                        &v_caches[idx],
                        &topk_buf,
                        &qends_buf,
                        &oa,
                        &partial_buf,
                        &meta_buf,
                        serial_splits,
                    )
                    .unwrap();
                }
            }
            enc.finish().unwrap();
            if it >= warmup {
                serial_times.push(t0.elapsed().as_secs_f64() * 1e3);
            }
        }

        let mut batched_times = Vec::new();
        for it in 0..(warmup + iters) {
            let t0 = Instant::now();
            let enc = dev.encode_plain().unwrap();
            for l in 0..n_layers {
                let i0 = l * n_lanes;
                let i1 = i0 + 1;
                encode_block_indexer_q_f32_mrope_bf16_batched8(
                    &enc,
                    idx_heads,
                    idx_hd,
                    64,
                    10_000_000.0,
                    &q_idx_norm_act,
                    &selector_buf,
                    &q_idx_rot_act,
                    &[
                        BlockIndexerQPrepLane {
                            row_offset: 0,
                            tokens,
                            pos_offset: kv_len,
                            positions: &pos_bufs[0],
                        },
                        BlockIndexerQPrepLane {
                            row_offset: tokens,
                            tokens,
                            pos_offset: kv_len,
                            positions: &pos_bufs[1],
                        },
                    ],
                )
                .unwrap();
                let pk0 =
                    RawBf16Act::unpadded(pooled_caches[i0].clone(), active_blocks, idx_hd).unwrap();
                let pk1 =
                    RawBf16Act::unpadded(pooled_caches[i1].clone(), active_blocks, idx_hd).unwrap();
                encode_block_indexer_score_bf16_batched8(
                    &enc,
                    idx_heads,
                    idx_hd,
                    block_size,
                    active_blocks,
                    &q_idx_rot_act,
                    &scores_buf,
                    &[
                        BlockIndexerScoreBf16Lane {
                            row_offset: 0,
                            tokens,
                            num_blocks: active_blocks,
                            query_offset: kv_len,
                            pooled_k: &pk0,
                        },
                        BlockIndexerScoreBf16Lane {
                            row_offset: tokens,
                            tokens,
                            num_blocks: active_blocks,
                            query_offset: kv_len,
                            pooled_k: &pk1,
                        },
                    ],
                )
                .unwrap();
                encode_block_indexer_topk_batched8(
                    &enc,
                    block_size,
                    active_blocks,
                    topk_blocks,
                    &scores_buf,
                    &topk_buf,
                    &qends_buf,
                    &[
                        BlockIndexerTopkLane {
                            row_offset: 0,
                            tokens,
                            num_blocks: active_blocks,
                            topk_blocks,
                            query_offset: kv_len,
                            dense_only: false,
                        },
                        BlockIndexerTopkLane {
                            row_offset: tokens,
                            tokens,
                            num_blocks: active_blocks,
                            topk_blocks,
                            query_offset: kv_len,
                            dense_only: false,
                        },
                    ],
                )
                .unwrap();
                let lanes = [
                    BlockSparseTreeBufR8Lane {
                        row_offset: 0,
                        tokens,
                        topk_blocks,
                        cache_len: kv_len + tokens,
                        tree_base: kv_len,
                        anc_mask_offset: 0,
                        k_cache: &k_caches[i0],
                        v_cache: &v_caches[i0],
                        anc_masks_buf: &anc_bufs[0],
                    },
                    BlockSparseTreeBufR8Lane {
                        row_offset: tokens,
                        tokens,
                        topk_blocks,
                        cache_len: kv_len + tokens,
                        tree_base: kv_len,
                        anc_mask_offset: 0,
                        k_cache: &k_caches[i1],
                        v_cache: &v_caches[i1],
                        anc_masks_buf: &anc_bufs[1],
                    },
                ];
                encode_block_sparse_gqa_tree_buf_tensor_r8_batched8(
                    &enc,
                    cfg,
                    &lanes,
                    &q_attn_buf,
                    &topk_buf,
                    &qends_buf,
                    &out_buf,
                    &partial_buf,
                    &meta_buf,
                    batched_splits,
                )
                .unwrap();
            }
            enc.finish().unwrap();
            if it >= warmup {
                batched_times.push(t0.elapsed().as_secs_f64() * 1e3);
            }
        }
        serial_times.sort_by(|a, b| a.total_cmp(b));
        batched_times.sort_by(|a, b| a.total_cmp(b));
        let s_med = serial_times[serial_times.len() / 2];
        let b_med = batched_times[batched_times.len() / 2];
        eprintln!(
            "[QSA 10L c=2 W=8 32K Int8] serial(splits={serial_splits}): {s_med:.3} ms | batched8(splits={batched_splits}): {b_med:.3} ms | delta: {:.1}%",
            (b_med - s_med) / s_med * 100.0
        );

        let hidden = 2048usize;
        let conv_dim = 6144usize;
        let hv = 32usize;
        let cap_rows = 16usize;
        let conv_elems = cap_rows * conv_dim;
        let gate_elems = cap_rows * hv;
        let slot_elems = 2 * conv_elems + 2 * gate_elems;
        let path0: &[usize] = &[0, 2, 4, 6];
        let path1: &[usize] = &[0, 1, 3, 5];
        let paths: [&[usize]; 2] = [path0, path1];

        let p0_buf = write_i32_buf(&dev, &[0, 2, 4, 6]);
        let p1_buf = write_i32_buf(&dev, &[0, 1, 3, 5]);
        let cap_slots: Vec<Buffer> = (0..5)
            .map(|_| dev.buffer(32 * hidden * 4).unwrap())
            .collect();
        let cap_tmp = dev.buffer(16 * hidden * 4).unwrap();
        let gdn_slabs: Vec<Buffer> = (0..60)
            .map(|_| dev.buffer(2 * slot_elems * 4).unwrap())
            .collect();
        let qsa_idx_caches: Vec<Buffer> = (0..20)
            .map(|_| dev.buffer((kv_len + tokens) * idx_hd * 2).unwrap())
            .collect();

        let mut p0_serial = Vec::new();
        for it in 0..(warmup + iters) {
            let t0 = Instant::now();
            let enc = dev.encode_plain().unwrap();
            for lane in 0..2 {
                let pbuf = if lane == 0 { &p0_buf } else { &p1_buf };
                let path = paths[lane];
                let cap_off = lane * 16;
                for slot in &cap_slots {
                    let src = dev
                        .buffer_view(slot, cap_off * hidden * 4, 8 * hidden * 4)
                        .unwrap();
                    let dst = dev
                        .buffer_view(slot, cap_off * hidden * 4, path.len() * hidden * 4)
                        .unwrap();
                    encode_gdn_gather_rows_f32(&enc, &src, &cap_tmp, pbuf, path.len(), hidden)
                        .unwrap();
                    encode_gdn_copy_f32(&enc, &cap_tmp, &dst, path.len() * hidden).unwrap();
                }
                for l in 0..30 {
                    let slab = &gdn_slabs[lane * 30 + l];
                    let qkv = dev.buffer_view(slab, 0, conv_elems * 4).unwrap();
                    let conv = dev
                        .buffer_view(slab, conv_elems * 4, conv_elems * 4)
                        .unwrap();
                    let g = dev
                        .buffer_view(slab, 2 * conv_elems * 4, gate_elems * 4)
                        .unwrap();
                    let beta = dev
                        .buffer_view(slab, (2 * conv_elems + gate_elems) * 4, gate_elems * 4)
                        .unwrap();
                    encode_gdn_compact_tree_pending(
                        &enc,
                        &qkv,
                        &qkv,
                        &conv,
                        &conv,
                        &g,
                        &g,
                        &beta,
                        &beta,
                        pbuf,
                        path.len(),
                        conv_dim,
                        hv,
                    )
                    .unwrap();
                }
                for l in 0..10 {
                    let idx = l * 2 + lane;
                    encode_qsa_compact_tree_kv(
                        &enc,
                        kv_len,
                        path,
                        kv_row_bytes,
                        idx_hd * 2,
                        &k_caches[idx],
                        &v_caches[idx],
                        &qsa_idx_caches[idx],
                    )
                    .unwrap();
                }
            }
            enc.finish().unwrap();
            if it >= warmup {
                p0_serial.push(t0.elapsed().as_secs_f64() * 1e6);
            }
        }

        let cap_slot_refs: Vec<&Buffer> = cap_slots.iter().collect();
        let cap_lanes = [
            CaptureCompactTreeLane {
                row_offset: 0,
                path: path0,
            },
            CaptureCompactTreeLane {
                row_offset: 16,
                path: path1,
            },
        ];
        let gdn_args: Vec<GdnCompactTreeSlabArg<'_>> = (0..60)
            .map(|i| GdnCompactTreeSlabArg {
                slab: &gdn_slabs[i],
                cap_rows,
                cur_slot: 0,
                path_idx: i / 30,
            })
            .collect();
        let qsa_args: Vec<QsaCompactTreeKvLayerArg<'_>> = (0..20)
            .map(|i| QsaCompactTreeKvLayerArg {
                old_len: kv_len,
                kv_row_bytes,
                idx_row_bytes: idx_hd * 2,
                path_idx: i % 2,
                k_cache: &k_caches[i],
                v_cache: &v_caches[i],
                idx_raw_keys: &qsa_idx_caches[i],
            })
            .collect();

        let mut p0_batched = Vec::new();
        for it in 0..(warmup + iters) {
            let t0 = Instant::now();
            let enc = dev.encode_plain().unwrap();
            enc.with_concurrent(|| -> Result<(), GpuError> {
                encode_capture_compact_tree_rows_batched8(
                    &enc,
                    hidden,
                    &cap_slot_refs,
                    &cap_lanes,
                )?;
                for chunk in gdn_args.chunks(MAX_GDN_COMPACT_BATCHED_SLABS) {
                    encode_gdn_compact_tree_pending_batched30(&enc, conv_dim, hv, chunk, &paths)?;
                }
                for chunk in qsa_args.chunks(MAX_QSA_COMPACT_BATCHED_LAYERS) {
                    encode_qsa_compact_tree_kv_batched10(&enc, chunk, &paths)?;
                }
                Ok(())
            })
            .unwrap();
            enc.finish().unwrap();
            if it >= warmup {
                p0_batched.push(t0.elapsed().as_secs_f64() * 1e6);
            }
        }
        p0_serial.sort_by(|a, b| a.total_cmp(b));
        p0_batched.sort_by(|a, b| a.total_cmp(b));
        let p0_s = p0_serial[p0_serial.len() / 2];
        let p0_b = p0_batched[p0_batched.len() / 2];
        eprintln!(
            "[Phase-0 Compaction c=2 (5 cap + 30L GDN + 10L QSA)] serial: {p0_s:.1} us | batched+concurrent: {p0_b:.1} us | delta: {:.1}%",
            (p0_b - p0_s) / p0_s * 100.0
        );
    }

    #[test]
    fn row_cache_affine_g64_format_and_shape_geometry() {
        let cases = [
            (RowCacheAffineBits::Q4, 4u8, 8usize, 64usize, 88usize - 16),
            (RowCacheAffineBits::Q5, 5, 10, 80, 88),
            (RowCacheAffineBits::Q6, 6, 12, 96, 104),
            (RowCacheAffineBits::Q8, 8, 16, 128, 136),
        ];
        for (bits, raw_bits, words_per_group, packed_128, stride_128) in cases {
            assert_eq!(bits.bits(), raw_bits);
            assert_eq!(RowCacheAffineBits::from_bits(raw_bits), Some(bits));
            assert_eq!(bits.words_per_group(), words_per_group);
            let fmt = RowCacheAffineG64Format::new(bits, RowCacheScaleDtype::Bf16);
            assert!(fmt.scale_is_bf16());
            assert_eq!(fmt.packed_bytes_per_row(128), packed_128);
            assert_eq!(fmt.meta_bytes_per_row(128), 8);
            assert_eq!(fmt.row_stride_bytes(128), stride_128);
            assert_eq!(fmt.packed_bytes_per_row(192), packed_128 * 3 / 2);
            assert_eq!(fmt.meta_bytes_per_row(192), 12);
            assert!(RowCacheGatherAffineG64Shape::new(4, 192, 8, fmt).is_ok());
            assert!(RowCacheGatherAffineG64Shape::new(4, 0, 8, fmt).is_err());
            assert!(RowCacheGatherAffineG64Shape::new(4, 96, 8, fmt).is_err());
        }
        assert_eq!(RowCacheAffineBits::from_bits(3), None);
        assert_eq!(RowCacheAffineBits::from_bits(7), None);
        assert!(!RowCacheAffineG64Format::q4(RowCacheScaleDtype::F16).scale_is_bf16());
    }

    fn bf16_bits_to_f32(bits: u16) -> f32 {
        f32::from_bits(u32::from(bits) << 16)
    }

    fn f16_bits_to_f32(bits: u16) -> f32 {
        let sign = u32::from((bits >> 15) & 1) << 31;
        let exp = u32::from((bits >> 10) & 0x1f);
        let mant = u32::from(bits & 0x03ff);
        if exp == 0 {
            if mant == 0 {
                f32::from_bits(sign)
            } else {
                let mut m = mant;
                let mut e = -14i32;
                while (m & 0x0400) == 0 {
                    m <<= 1;
                    e -= 1;
                }
                m &= 0x03ff;
                let f_exp = ((e + 127) as u32) << 23;
                f32::from_bits(sign | f_exp | (m << 13))
            }
        } else if exp == 0x1f {
            f32::from_bits(sign | 0x7f80_0000 | (mant << 13))
        } else {
            let f_exp = (exp + 112) << 23;
            f32::from_bits(sign | f_exp | (mant << 13))
        }
    }

    #[test]
    fn bf16_router_shared_gate_f16x_r16_matches_fp64_reference() {
        const TOLERANCE_ABS: f64 = 1e-3;
        const TOLERANCE_REL: f64 = 2e-4;

        let dev = Device::open(&[
            BF16_ROUTER_SHARED_GATE_F16X_KERNEL,
            BF16_ROUTER_SHARED_GATE_F16X_R16_KERNEL,
        ])
        .expect("open Metal device for bf16_router_shared_gate_f16x_r16 test");

        let max_t = dev.max_threads_per_threadgroup(BF16_ROUTER_SHARED_GATE_F16X_R16_KERNEL);
        assert!(
            max_t.is_some_and(|m| m >= 256),
            "bf16_router_shared_gate_f16x_r16_f32 must support at least 256 threads/TG, got {max_t:?}"
        );
        if crate::nn::HardwareTier::from_device(&dev) == crate::nn::HardwareTier::TensorOps {
            assert_eq!(
                max_t,
                Some(1024),
                "bf16_router_shared_gate_f16x_r16_f32 must stay below VGPR cliff (maxTotalThreadsPerThreadgroup == 1024)"
            );
        }

        // Cover 256-thread 2-col/TG split-K across `rows in {1, 8, 9, 15, 16, 24, 32}`,
        // `num_experts` in `{128, 256}`, `x_half_out` None/Some, aligned and 4B-misaligned views,
        // plus short (`256`), exact 1-pass (`2048`), and multi-pass (`2112`) `in_features`.
        let cases: &[(usize, usize, usize, bool, bool)] = &[
            (1, 128, 2048, false, true),
            (8, 256, 2048, false, true),
            (8, 256, 2112, true, false),
            (9, 128, 2048, false, true),
            (15, 128, 256, true, false),
            (16, 256, 2048, true, true),
            (16, 256, 2112, false, false),
            (24, 128, 2048, true, true),
            (24, 256, 2112, false, false),
            (32, 256, 2048, true, true),
            (32, 128, 2048, false, false),
            (32, 256, 2112, true, true),
        ];

        for &(rows, num_experts, in_features, with_x_half, aligned16) in cases {
            let total_out = num_experts + 1;
            let seed = ((rows as u64) << 32) ^ ((num_experts as u64) << 16) ^ (in_features as u64);
            let x_vals = det_f32(rows * in_features, seed ^ 0x11, 1.25);
            let w_f32 = det_f32(total_out * in_features, seed ^ 0x22, 0.35);
            let w_bf16: Vec<u16> = w_f32.iter().map(|&v| f32_to_bf16_bits(v)).collect();

            let x_buf = if aligned16 {
                write_f32_buf(&dev, &x_vals)
            } else {
                let mut padded = Vec::with_capacity(x_vals.len() + 1);
                padded.push(0.0f32);
                padded.extend_from_slice(&x_vals);
                let raw = write_f32_buf(&dev, &padded);
                raw.byte_slice(4, x_vals.len() * size_of::<f32>()).unwrap()
            };
            let w_buf = if aligned16 {
                write_u16_buf(&dev, &w_bf16)
            } else {
                let mut padded = Vec::with_capacity(w_bf16.len() + 2);
                padded.push(0u16);
                padded.push(0u16);
                padded.extend_from_slice(&w_bf16);
                let raw = write_u16_buf(&dev, &padded);
                raw.byte_slice(4, w_bf16.len() * size_of::<u16>()).unwrap()
            };

            let router_out = dev.buffer(rows * num_experts * size_of::<f32>()).unwrap();
            let shared_gate_out = dev.buffer(rows * size_of::<f32>()).unwrap();
            let x_half_out = with_x_half.then(|| {
                if aligned16 {
                    dev.buffer(rows * in_features * size_of::<u16>()).unwrap()
                } else {
                    let raw = dev
                        .buffer(4 + rows * in_features * size_of::<u16>())
                        .unwrap();
                    raw.byte_slice(4, rows * in_features * size_of::<u16>())
                        .unwrap()
                }
            });

            let enc = dev.encode_plain().unwrap();
            encode_bf16_router_shared_gate_f16x(
                &enc,
                rows,
                num_experts,
                in_features,
                &x_buf,
                &w_buf,
                &router_out,
                &shared_gate_out,
                x_half_out.as_ref(),
            )
            .unwrap();
            enc.finish().unwrap();

            let got_router = router_out.read_f32().unwrap();
            let got_shared = shared_gate_out.read_f32().unwrap();

            for r in 0..rows {
                let x_row = &x_vals[r * in_features..(r + 1) * in_features];
                for c in 0..total_out {
                    let w_row = &w_bf16[c * in_features..(c + 1) * in_features];
                    let mut ref_sum = 0.0f64;
                    for k in 0..in_features {
                        ref_sum += f64::from(x_row[k]) * f64::from(bf16_bits_to_f32(w_row[k]));
                    }
                    let got = if c < num_experts {
                        f64::from(got_router[r * num_experts + c])
                    } else {
                        f64::from(got_shared[r])
                    };
                    let err = (got - ref_sum).abs();
                    let limit = TOLERANCE_ABS + TOLERANCE_REL * ref_sum.abs();
                    assert!(
                        err <= limit,
                        "bf16_router_shared_gate mismatch (rows={rows}, E={num_experts}, K={in_features}, xh={with_x_half}, aligned16={aligned16}, r={r}, c={c}): got={got} ref={ref_sum} err={err} limit={limit}"
                    );
                }
            }

            if let Some(xh_buf) = &x_half_out {
                let bytes = xh_buf
                    .read_range(0, rows * in_features * size_of::<u16>())
                    .unwrap();
                for (i, chunk) in bytes.as_chunks::<2>().0.iter().enumerate() {
                    let got = f16_bits_to_f32(u16::from_le_bytes(*chunk));
                    let expected = x_vals[i].clamp(-65504.0, 65504.0);
                    let err = (got - expected).abs();
                    assert!(
                        err <= 2e-3 + 2e-3 * expected.abs(),
                        "bf16_router_shared_gate x_half mismatch (rows={rows}, E={num_experts}, K={in_features}, aligned16={aligned16}, idx={i}): got={got} expected={expected} err={err}"
                    );
                }
            }
        }
    }

    #[test]
    fn gated_hc_gdn_tiled_kv_heads_parity_and_shared_writer() {
        let key_heads = 2usize;
        let value_heads = 4usize;
        let key_repeat = value_heads / key_heads;
        let dk = 128usize;
        let dv = 128usize;
        let key_total = key_heads * dk;
        let val_total = value_heads * dv;
        let conv_dim = 2 * key_total + val_total;
        let eps = 1e-6f32;

        // Validation: bit-31 overflow rejected cleanly.
        assert!(GdnBatchedStepShape::new(1, 1usize << 31, dv, dk, 1usize << 31).is_err());
        assert!(GdnDecodeDeferredShape::new(
            GdnDecodeWarpSchedule::Auto,
            1,
            conv_dim,
            1usize << 31,
            1usize << 31,
            eps,
        )
        .is_err());

        let Ok(dev) = Device::open(&[
            GDN_STEP_BATCHED8_R1_KERNEL,
            GDN_STEP_DEFERRED_BATCHED8_KERNEL,
            GDN_STEP_TREE_WY_DEFERRED_BATCHED8_KERNEL,
            GDN_DECODE_DEFERRED_F32_BATCHED8_SG8_KERNEL,
            GDN_DECODE_DEFERRED_F32_BATCHED8_SG16_KERNEL,
            GDN_DECODE_TREE_WY_DEFERRED_F32_BATCHED8_SG8_KERNEL,
            GDN_DECODE_TREE_WY_DEFERRED_F32_BATCHED8_SG16_KERNEL,
        ]) else {
            return;
        };

        let tiled_to_grouped = |vh_t: usize| (vh_t % key_heads) * key_repeat + (vh_t / key_heads);
        let mut seed = 0x55AA_33CC_7788_1122u64;
        let mut next_f32 = |scale: f32| -> f32 {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let bits = ((seed >> 40) as f32) / ((1u32 << 24) as f32);
            (bits * 2.0 - 1.0) * scale
        };
        let f32_to_bf16 = |v: f32| -> u16 { (v.to_bits() >> 16) as u16 };
        let write_u16_buf = |vals: &[u16]| {
            let mut bytes = Vec::with_capacity(vals.len() * 2);
            for &v in vals {
                bytes.extend_from_slice(&v.to_le_bytes());
            }
            dev.buffer_from_bytes(&bytes).unwrap()
        };
        let write_i32_buf = |vals: &[i32]| {
            let mut bytes = Vec::with_capacity(vals.len() * 4);
            for &v in vals {
                bytes.extend_from_slice(&v.to_le_bytes());
            }
            dev.buffer_from_bytes(&bytes).unwrap()
        };
        let read_f16_as_f32 = |buf: &Buffer, count: usize| -> Vec<f32> {
            let bytes = buf.read_range(0, count * 2).unwrap();
            bytes
                .as_chunks::<2>()
                .0
                .iter()
                .map(|c| f16_bits_to_f32(u16::from_le_bytes(*c)))
                .collect()
        };

        let permute_conv_rows = |rows: usize, src: &[f32]| -> Vec<f32> {
            let mut dst = src.to_vec();
            for r in 0..rows {
                let s = &src[r * conv_dim..(r + 1) * conv_dim];
                let d = &mut dst[r * conv_dim..(r + 1) * conv_dim];
                for vh_t in 0..value_heads {
                    let vh_g = tiled_to_grouped(vh_t);
                    d[2 * key_total + vh_t * dv..2 * key_total + (vh_t + 1) * dv].copy_from_slice(
                        &s[2 * key_total + vh_g * dv..2 * key_total + (vh_g + 1) * dv],
                    );
                }
            }
            dst
        };
        let permute_vh_rows = |rows: usize, src: &[f32]| -> Vec<f32> {
            let mut dst = vec![0.0f32; src.len()];
            for r in 0..rows {
                for vh_t in 0..value_heads {
                    dst[r * value_heads + vh_t] = src[r * value_heads + tiled_to_grouped(vh_t)];
                }
            }
            dst
        };
        let permute_val_rows = |rows: usize, src: &[f32]| -> Vec<f32> {
            let mut dst = vec![0.0f32; src.len()];
            for r in 0..rows {
                for vh_t in 0..value_heads {
                    let vh_g = tiled_to_grouped(vh_t);
                    dst[(r * value_heads + vh_t) * dv..(r * value_heads + vh_t + 1) * dv]
                        .copy_from_slice(
                            &src[(r * value_heads + vh_g) * dv..(r * value_heads + vh_g + 1) * dv],
                        );
                }
            }
            dst
        };
        let permute_state = |src: &[f32]| -> Vec<f32> {
            let mut dst = vec![0.0f32; src.len()];
            for vh_t in 0..value_heads {
                let vh_g = tiled_to_grouped(vh_t);
                dst[vh_t * dv * dk..(vh_t + 1) * dv * dk]
                    .copy_from_slice(&src[vh_g * dv * dk..(vh_g + 1) * dv * dk]);
            }
            dst
        };

        // 1. `encode_gdn_step_batched8_r1_f32` (2 lanes).
        {
            let total_rows = 2usize;
            let mut conv_g = vec![0.0f32; total_rows * conv_dim];
            for r in 0..total_rows {
                let row = &mut conv_g[r * conv_dim..(r + 1) * conv_dim];
                for kh in 0..key_heads {
                    let bias = if kh == 0 { 0.3 } else { -0.3 };
                    for d in 0..dk {
                        row[kh * dk + d] = (next_f32(0.2) + bias) * 0.1;
                        row[key_total + kh * dk + d] = (next_f32(0.2) - bias) * 0.1;
                    }
                }
                for vh in 0..value_heads {
                    for d in 0..dv {
                        row[2 * key_total + vh * dv + d] = next_f32(0.3) + (vh as f32) * 0.1;
                    }
                }
            }
            let g_g: Vec<f32> = (0..total_rows * value_heads)
                .map(|i| 0.75 + 0.04 * (i % value_heads) as f32)
                .collect();
            let b_g: Vec<f32> = (0..total_rows * value_heads)
                .map(|i| 0.2 + 0.1 * (i % value_heads) as f32)
                .collect();
            let s0_g: Vec<f32> = (0..value_heads * dv * dk).map(|_| next_f32(0.15)).collect();
            let s1_g: Vec<f32> = (0..value_heads * dv * dk).map(|_| next_f32(0.15)).collect();

            let conv_t = permute_conv_rows(total_rows, &conv_g);
            let g_t = permute_vh_rows(total_rows, &g_g);
            let b_t = permute_vh_rows(total_rows, &b_g);
            let s0_t = permute_state(&s0_g);
            let s1_t = permute_state(&s1_g);

            let shape_g =
                crate::nn::GdnStepShape::new(1, value_heads, dv, dk, key_heads, key_total).unwrap();
            let shape_t = shape_g.with_tiled_kv_heads(true);

            let buf_cg = write_f32_buf(&dev, &conv_g);
            let buf_gg = write_f32_buf(&dev, &g_g);
            let buf_bg = write_f32_buf(&dev, &b_g);
            let buf_s0g = write_f32_buf(&dev, &s0_g);
            let buf_s1g = write_f32_buf(&dev, &s1_g);
            let buf_og = dev.buffer(total_rows * val_total * 4).unwrap();

            let buf_ct = write_f32_buf(&dev, &conv_t);
            let buf_gt = write_f32_buf(&dev, &g_t);
            let buf_bt = write_f32_buf(&dev, &b_t);
            let buf_s0t = write_f32_buf(&dev, &s0_t);
            let buf_s1t = write_f32_buf(&dev, &s1_t);
            let buf_ot = dev.buffer(total_rows * val_total * 4).unwrap();

            let enc = dev.encode().unwrap();
            encode_gdn_step_batched8_r1_f32(
                &enc,
                shape_g,
                &[0, 1],
                total_rows,
                &buf_cg,
                &buf_gg,
                &buf_bg,
                &[&buf_s0g, &buf_s1g],
                &buf_og,
            )
            .unwrap();
            encode_gdn_step_batched8_r1_f32(
                &enc,
                shape_t,
                &[0, 1],
                total_rows,
                &buf_ct,
                &buf_gt,
                &buf_bt,
                &[&buf_s0t, &buf_s1t],
                &buf_ot,
            )
            .unwrap();
            enc.finish().unwrap();

            let out_g = buf_og.read_f32().unwrap();
            let out_t = buf_ot.read_f32().unwrap();
            let out_g_perm = permute_val_rows(total_rows, &out_g);
            let max_out = out_t
                .iter()
                .zip(out_g_perm.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            let max_s0 = buf_s0t
                .read_f32()
                .unwrap()
                .iter()
                .zip(permute_state(&buf_s0g.read_f32().unwrap()).iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            let max_s1 = buf_s1t
                .read_f32()
                .unwrap()
                .iter()
                .zip(permute_state(&buf_s1g.read_f32().unwrap()).iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                max_out <= 1e-5 && max_s0 <= 1e-5 && max_s1 <= 1e-5,
                "gdn_step_batched8_r1_f32 tiled parity failed: max_out={max_out}, max_s0={max_s0}, max_s1={max_s1}"
            );
        }

        // 2. `encode_gdn_step_deferred_batched8_with_shape` and
        //    `encode_gdn_step_tree_wy_deferred_batched8_with_shape`.
        {
            let cap_rows = 8usize;
            let pending_tokens = 2usize;
            let tokens = 4usize;
            let slot_floats = cap_rows * (2 * conv_dim + 2 * value_heads);
            let mut slab_g = vec![0.0f32; 2 * slot_floats];
            let fill_slot = |slot: &mut [f32],
                             rows: usize,
                             next_f32: &mut dyn FnMut(f32) -> f32| {
                let conv_off = cap_rows * conv_dim;
                let g_off = 2 * cap_rows * conv_dim;
                let beta_off = g_off + cap_rows * value_heads;
                for r in 0..rows {
                    {
                        let row = &mut slot[conv_off + r * conv_dim..conv_off + (r + 1) * conv_dim];
                        for kh in 0..key_heads {
                            let bias = if kh == 0 { 0.25 } else { -0.25 };
                            for d in 0..dk {
                                row[kh * dk + d] = (next_f32(0.2) + bias) * 0.1;
                                row[key_total + kh * dk + d] = (next_f32(0.2) - bias) * 0.1;
                            }
                        }
                        for vh in 0..value_heads {
                            for d in 0..dv {
                                row[2 * key_total + vh * dv + d] =
                                    next_f32(0.25) + (vh as f32 + 1.0) * 0.12;
                            }
                        }
                    }
                    for vh in 0..value_heads {
                        slot[g_off + r * value_heads + vh] = 0.8 + 0.03 * vh as f32;
                        slot[beta_off + r * value_heads + vh] = 0.25 + 0.08 * vh as f32;
                    }
                }
            };
            fill_slot(&mut slab_g[..slot_floats], pending_tokens, &mut next_f32);
            fill_slot(&mut slab_g[slot_floats..], tokens, &mut next_f32);

            let permute_slab = |src: &[f32]| -> Vec<f32> {
                let mut dst = src.to_vec();
                for s in 0..2 {
                    let ss = &src[s * slot_floats..(s + 1) * slot_floats];
                    let ds = &mut dst[s * slot_floats..(s + 1) * slot_floats];
                    let conv_off = cap_rows * conv_dim;
                    let g_off = 2 * cap_rows * conv_dim;
                    let beta_off = g_off + cap_rows * value_heads;
                    let pq = permute_conv_rows(cap_rows, &ss[..conv_off]);
                    ds[..conv_off].copy_from_slice(&pq);
                    let pc = permute_conv_rows(cap_rows, &ss[conv_off..g_off]);
                    ds[conv_off..g_off].copy_from_slice(&pc);
                    let pg = permute_vh_rows(cap_rows, &ss[g_off..beta_off]);
                    ds[g_off..beta_off].copy_from_slice(&pg);
                    let pb = permute_vh_rows(cap_rows, &ss[beta_off..]);
                    ds[beta_off..].copy_from_slice(&pb);
                }
                dst
            };
            let slab_t = permute_slab(&slab_g);
            let state_g: Vec<f32> = (0..value_heads * dv * dk).map(|_| next_f32(0.15)).collect();
            let state_t = permute_state(&state_g);
            let parents: [i32; 4] = [-1, 0, 0, 1];
            let buf_parents = write_i32_buf(&parents);

            let shape_g = GdnBatchedStepShape::new(tokens, value_heads, dv, dk, key_heads).unwrap();
            let shape_t = shape_g.with_tiled_kv_heads(true);

            // Linear deferred batched8
            {
                let b_slab_g = write_f32_buf(&dev, &slab_g);
                let b_slab_t = write_f32_buf(&dev, &slab_t);
                let b_sg = write_f32_buf(&dev, &state_g);
                let b_st = write_f32_buf(&dev, &state_t);
                let b_og = dev.buffer(tokens * val_total * 4).unwrap();
                let b_ot = dev.buffer(tokens * val_total * 4).unwrap();
                let lane_g = GdnDeferredLaneArg {
                    row_offset: 0,
                    tokens,
                    pending_tokens,
                    cap_rows,
                    cur_slot: 0,
                    conv_state: &b_slab_g,
                    recurrent_state: &b_sg,
                    pending_slab: &b_slab_g,
                };
                let lane_t = GdnDeferredLaneArg {
                    conv_state: &b_slab_t,
                    recurrent_state: &b_st,
                    pending_slab: &b_slab_t,
                    ..lane_g
                };
                let enc = dev.encode().unwrap();
                encode_gdn_step_deferred_batched8_with_shape(&enc, &[lane_g], shape_g, &b_og)
                    .unwrap();
                encode_gdn_step_deferred_batched8_with_shape(&enc, &[lane_t], shape_t, &b_ot)
                    .unwrap();
                enc.finish().unwrap();
                let max_out = b_ot
                    .read_f32()
                    .unwrap()
                    .iter()
                    .zip(permute_val_rows(tokens, &b_og.read_f32().unwrap()).iter())
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0f32, f32::max);
                let max_st = b_st
                    .read_f32()
                    .unwrap()
                    .iter()
                    .zip(permute_state(&b_sg.read_f32().unwrap()).iter())
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0f32, f32::max);
                assert!(
                    max_out <= 1e-5 && max_st <= 1e-5,
                    "gdn_step_deferred_batched8 tiled parity failed: max_out={max_out}, max_st={max_st}"
                );
            }

            // Tree WY deferred batched8
            {
                let b_slab_g = write_f32_buf(&dev, &slab_g);
                let b_slab_t = write_f32_buf(&dev, &slab_t);
                let b_sg = write_f32_buf(&dev, &state_g);
                let b_st = write_f32_buf(&dev, &state_t);
                let b_og = dev.buffer(tokens * val_total * 4).unwrap();
                let b_ot = dev.buffer(tokens * val_total * 4).unwrap();
                let lane_g = GdnDeferredTreeLaneArg {
                    lane: GdnDeferredLaneArg {
                        row_offset: 0,
                        tokens,
                        pending_tokens,
                        cap_rows,
                        cur_slot: 0,
                        conv_state: &b_slab_g,
                        recurrent_state: &b_sg,
                        pending_slab: &b_slab_g,
                    },
                    conv_idx: None,
                    parents: Some(&buf_parents),
                };
                let lane_t = GdnDeferredTreeLaneArg {
                    lane: GdnDeferredLaneArg {
                        conv_state: &b_slab_t,
                        recurrent_state: &b_st,
                        pending_slab: &b_slab_t,
                        ..lane_g.lane
                    },
                    conv_idx: None,
                    parents: Some(&buf_parents),
                };
                let enc = dev.encode().unwrap();
                encode_gdn_step_tree_wy_deferred_batched8_with_shape(
                    &enc,
                    &[lane_g],
                    shape_g,
                    &b_og,
                )
                .unwrap();
                encode_gdn_step_tree_wy_deferred_batched8_with_shape(
                    &enc,
                    &[lane_t],
                    shape_t,
                    &b_ot,
                )
                .unwrap();
                enc.finish().unwrap();
                let max_out = b_ot
                    .read_f32()
                    .unwrap()
                    .iter()
                    .zip(permute_val_rows(tokens, &b_og.read_f32().unwrap()).iter())
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0f32, f32::max);
                let max_st = b_st
                    .read_f32()
                    .unwrap()
                    .iter()
                    .zip(permute_state(&b_sg.read_f32().unwrap()).iter())
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0f32, f32::max);
                assert!(
                    max_out <= 1e-5 && max_st <= 1e-5,
                    "gdn_step_tree_wy_deferred_batched8 tiled parity failed: max_out={max_out}, max_st={max_st}"
                );
            }
        }

        // 3. Single-dispatch fused `encode_gdn_decode_deferred_f32_batched8_with_shape_into` and
        //    `encode_gdn_decode_tree_wy_deferred_f32_batched8_with_shape_into`: verifies both
        //    Q/K head matching AND `shared_writer` conv_state & pending_slab writeback!
        {
            let cap_rows = 8usize;
            let pending_tokens = 2usize;
            let tokens = 4usize;
            let slot_floats = cap_rows * (2 * conv_dim + 2 * value_heads);

            let mut qkv_g = vec![0.0f32; tokens * conv_dim];
            for r in 0..tokens {
                let row = &mut qkv_g[r * conv_dim..(r + 1) * conv_dim];
                for kh in 0..key_heads {
                    let bias = if kh == 0 { 0.4 } else { -0.4 };
                    for d in 0..dk {
                        row[kh * dk + d] = next_f32(0.3) + bias;
                        row[key_total + kh * dk + d] = next_f32(0.3) - bias;
                    }
                }
                for vh in 0..value_heads {
                    for d in 0..dv {
                        row[2 * key_total + vh * dv + d] = next_f32(0.3) + (vh as f32) * 0.2;
                    }
                }
            }
            let z_g: Vec<f32> = (0..tokens * val_total).map(|_| next_f32(0.6)).collect();
            let a_g: Vec<f32> = (0..tokens * value_heads).map(|_| next_f32(0.5)).collect();
            let b_g: Vec<f32> = (0..tokens * value_heads).map(|_| next_f32(0.5)).collect();
            let conv_w_g: Vec<u16> = (0..conv_dim * 4)
                .map(|_| f32_to_bf16(next_f32(0.4)))
                .collect();
            let a_log_g: Vec<f32> = (0..value_heads).map(|vh| -2.0 + 0.3 * vh as f32).collect();
            let dt_bias_g: Vec<f32> = (0..value_heads).map(|vh| -0.5 + 0.2 * vh as f32).collect();
            let norm_w: Vec<f32> = (0..dv).map(|_| 1.0 + next_f32(0.2)).collect();

            let conv_state_g: Vec<f32> = (0..2 * 3 * conv_dim).map(|_| next_f32(0.25)).collect();
            let state_g: Vec<f32> = (0..value_heads * dv * dk).map(|_| next_f32(0.15)).collect();
            let mut slab_g = vec![0.0f32; 2 * slot_floats];
            // Populate pending slot 0 with distinct conv/g/beta values.
            {
                let conv_off = cap_rows * conv_dim;
                let g_off = 2 * cap_rows * conv_dim;
                let beta_off = g_off + cap_rows * value_heads;
                for r in 0..pending_tokens {
                    {
                        let row =
                            &mut slab_g[conv_off + r * conv_dim..conv_off + (r + 1) * conv_dim];
                        for kh in 0..key_heads {
                            let bias = if kh == 0 { 0.2 } else { -0.2 };
                            for d in 0..dk {
                                row[kh * dk + d] = (next_f32(0.2) + bias) * 0.1;
                                row[key_total + kh * dk + d] = (next_f32(0.2) - bias) * 0.1;
                            }
                        }
                        for vh in 0..value_heads {
                            for d in 0..dv {
                                row[2 * key_total + vh * dv + d] =
                                    next_f32(0.2) + (vh as f32) * 0.1;
                            }
                        }
                    }
                    for vh in 0..value_heads {
                        slab_g[g_off + r * value_heads + vh] = 0.8 + 0.03 * vh as f32;
                        slab_g[beta_off + r * value_heads + vh] = 0.25 + 0.08 * vh as f32;
                    }
                }
            }

            // Build tiled-permuted equivalents.
            let qkv_t = permute_conv_rows(tokens, &qkv_g);
            let z_t = permute_val_rows(tokens, &z_g);
            let a_t = permute_vh_rows(tokens, &a_g);
            let b_t = permute_vh_rows(tokens, &b_g);
            let a_log_t = permute_vh_rows(1, &a_log_g);
            let dt_bias_t = permute_vh_rows(1, &dt_bias_g);
            let mut conv_w_t = conv_w_g.clone();
            for vh_t in 0..value_heads {
                let vh_g = tiled_to_grouped(vh_t);
                let src_c0 = (2 * key_total + vh_g * dv) * 4;
                let dst_c0 = (2 * key_total + vh_t * dv) * 4;
                conv_w_t[dst_c0..dst_c0 + dv * 4]
                    .copy_from_slice(&conv_w_g[src_c0..src_c0 + dv * 4]);
            }
            let conv_state_t = permute_conv_rows(6, &conv_state_g);
            let state_t = permute_state(&state_g);
            let mut slab_t = slab_g.clone();
            {
                let conv_off = cap_rows * conv_dim;
                let g_off = 2 * cap_rows * conv_dim;
                let beta_off = g_off + cap_rows * value_heads;
                let pq = permute_conv_rows(cap_rows, &slab_g[..conv_off]);
                slab_t[..conv_off].copy_from_slice(&pq);
                let pc = permute_conv_rows(cap_rows, &slab_g[conv_off..g_off]);
                slab_t[conv_off..g_off].copy_from_slice(&pc);
                let pg = permute_vh_rows(cap_rows, &slab_g[g_off..beta_off]);
                slab_t[g_off..beta_off].copy_from_slice(&pg);
                let pb = permute_vh_rows(cap_rows, &slab_g[beta_off..slot_floats]);
                slab_t[beta_off..slot_floats].copy_from_slice(&pb);
            }

            let parents: [i32; 4] = [-1, 0, 0, 1];
            let conv_idx: [i32; 16] = [
                0, 1, 2, 3, // node 0: taps s0, s1, s2, qkv[0]
                1, 2, 3, 4, // node 1: parent 0
                1, 2, 3, 5, // node 2: parent 0
                2, 3, 4, 6, // node 3: parent 1
            ];
            let buf_parents = write_i32_buf(&parents);
            let buf_conv_idx = write_i32_buf(&conv_idx);
            let buf_norm_w = write_f32_buf(&dev, &norm_w);

            let buf_qkv_g = write_f32_buf(&dev, &qkv_g);
            let buf_z_g = write_f32_buf(&dev, &z_g);
            let buf_a_g = write_f32_buf(&dev, &a_g);
            let buf_b_g = write_f32_buf(&dev, &b_g);
            let buf_cw_g = write_u16_buf(&conv_w_g);
            let buf_al_g = write_f32_buf(&dev, &a_log_g);
            let buf_dt_g = write_f32_buf(&dev, &dt_bias_g);

            let buf_qkv_t = write_f32_buf(&dev, &qkv_t);
            let buf_z_t = write_f32_buf(&dev, &z_t);
            let buf_a_t = write_f32_buf(&dev, &a_t);
            let buf_b_t = write_f32_buf(&dev, &b_t);
            let buf_cw_t = write_u16_buf(&conv_w_t);
            let buf_al_t = write_f32_buf(&dev, &a_log_t);
            let buf_dt_t = write_f32_buf(&dev, &dt_bias_t);

            for is_tree in [false, true] {
                for schedule in [GdnDecodeWarpSchedule::Sg8, GdnDecodeWarpSchedule::Sg16] {
                    if schedule == GdnDecodeWarpSchedule::Sg16 {
                        let sg16_kernel = if is_tree {
                            GDN_DECODE_TREE_WY_DEFERRED_F32_BATCHED8_SG16_KERNEL
                        } else {
                            GDN_DECODE_DEFERRED_F32_BATCHED8_SG16_KERNEL
                        };
                        if dev.max_threads_per_threadgroup(sg16_kernel).unwrap_or(0) < 512 {
                            continue;
                        }
                    }
                    let shape_g = GdnDecodeDeferredShape::new(
                        schedule,
                        tokens,
                        conv_dim,
                        value_heads,
                        key_heads,
                        eps,
                    )
                    .unwrap();
                    let shape_t = shape_g.with_tiled_kv_heads(true);

                    let b_cs_g = write_f32_buf(&dev, &conv_state_g);
                    let b_st_g = write_f32_buf(&dev, &state_g);
                    let b_sl_g = write_f32_buf(&dev, &slab_g);
                    let b_out_g = dev.buffer(tokens * val_total * 2).unwrap();

                    let b_cs_t = write_f32_buf(&dev, &conv_state_t);
                    let b_st_t = write_f32_buf(&dev, &state_t);
                    let b_sl_t = write_f32_buf(&dev, &slab_t);
                    let b_out_t = dev.buffer(tokens * val_total * 2).unwrap();

                    // Negative control: grouped (`tiled=false`) on tiled inputs must diverge.
                    let b_cs_neg = write_f32_buf(&dev, &conv_state_t);
                    let b_st_neg = write_f32_buf(&dev, &state_t);
                    let b_sl_neg = write_f32_buf(&dev, &slab_t);
                    let b_out_neg = dev.buffer(tokens * val_total * 2).unwrap();

                    let lane_g = GdnDecodeDeferredLaneArg {
                        row_offset: 0,
                        tokens,
                        pending_tokens,
                        cap_rows,
                        cur_slot: 0,
                        cur_conv_slot: 0,
                        conv_state_slab: &b_cs_g,
                        recurrent_state: &b_st_g,
                        pending_slab: &b_sl_g,
                    };
                    let lane_t = GdnDecodeDeferredLaneArg {
                        conv_state_slab: &b_cs_t,
                        recurrent_state: &b_st_t,
                        pending_slab: &b_sl_t,
                        ..lane_g
                    };
                    let lane_neg = GdnDecodeDeferredLaneArg {
                        conv_state_slab: &b_cs_neg,
                        recurrent_state: &b_st_neg,
                        pending_slab: &b_sl_neg,
                        ..lane_g
                    };

                    let enc = dev.encode().unwrap();
                    if is_tree {
                        let tlane_g = GdnDecodeDeferredTreeLaneArg {
                            lane: lane_g,
                            conv_idx: Some(&buf_conv_idx),
                            parents: Some(&buf_parents),
                        };
                        let tlane_t = GdnDecodeDeferredTreeLaneArg {
                            lane: lane_t,
                            conv_idx: Some(&buf_conv_idx),
                            parents: Some(&buf_parents),
                        };
                        let tlane_neg = GdnDecodeDeferredTreeLaneArg {
                            lane: lane_neg,
                            conv_idx: Some(&buf_conv_idx),
                            parents: Some(&buf_parents),
                        };
                        encode_gdn_decode_tree_wy_deferred_f32_batched8_with_shape_into(
                            &enc,
                            &[tlane_g],
                            shape_g,
                            &buf_qkv_g,
                            &buf_z_g,
                            &buf_a_g,
                            &buf_b_g,
                            &buf_cw_g,
                            &buf_al_g,
                            &buf_dt_g,
                            &buf_norm_w,
                            &b_out_g,
                        )
                        .unwrap();
                        encode_gdn_decode_tree_wy_deferred_f32_batched8_with_shape_into(
                            &enc,
                            &[tlane_t],
                            shape_t,
                            &buf_qkv_t,
                            &buf_z_t,
                            &buf_a_t,
                            &buf_b_t,
                            &buf_cw_t,
                            &buf_al_t,
                            &buf_dt_t,
                            &buf_norm_w,
                            &b_out_t,
                        )
                        .unwrap();
                        encode_gdn_decode_tree_wy_deferred_f32_batched8_with_shape_into(
                            &enc,
                            &[tlane_neg],
                            shape_g,
                            &buf_qkv_t,
                            &buf_z_t,
                            &buf_a_t,
                            &buf_b_t,
                            &buf_cw_t,
                            &buf_al_t,
                            &buf_dt_t,
                            &buf_norm_w,
                            &b_out_neg,
                        )
                        .unwrap();
                    } else {
                        encode_gdn_decode_deferred_f32_batched8_with_shape_into(
                            &enc,
                            &[lane_g],
                            shape_g,
                            &buf_qkv_g,
                            &buf_z_g,
                            &buf_a_g,
                            &buf_b_g,
                            &buf_cw_g,
                            &buf_al_g,
                            &buf_dt_g,
                            &buf_norm_w,
                            &b_out_g,
                        )
                        .unwrap();
                        encode_gdn_decode_deferred_f32_batched8_with_shape_into(
                            &enc,
                            &[lane_t],
                            shape_t,
                            &buf_qkv_t,
                            &buf_z_t,
                            &buf_a_t,
                            &buf_b_t,
                            &buf_cw_t,
                            &buf_al_t,
                            &buf_dt_t,
                            &buf_norm_w,
                            &b_out_t,
                        )
                        .unwrap();
                        encode_gdn_decode_deferred_f32_batched8_with_shape_into(
                            &enc,
                            &[lane_neg],
                            shape_g,
                            &buf_qkv_t,
                            &buf_z_t,
                            &buf_a_t,
                            &buf_b_t,
                            &buf_cw_t,
                            &buf_al_t,
                            &buf_dt_t,
                            &buf_norm_w,
                            &b_out_neg,
                        )
                        .unwrap();
                    }
                    enc.finish().unwrap();

                    let out_g = read_f16_as_f32(&b_out_g, tokens * val_total);
                    let out_t = read_f16_as_f32(&b_out_t, tokens * val_total);
                    let out_neg = read_f16_as_f32(&b_out_neg, tokens * val_total);
                    let out_g_perm = permute_val_rows(tokens, &out_g);
                    let max_out = out_t
                        .iter()
                        .zip(out_g_perm.iter())
                        .map(|(a, b)| (a - b).abs())
                        .fold(0.0f32, f32::max);
                    let max_st = b_st_t
                        .read_f32()
                        .unwrap()
                        .iter()
                        .zip(permute_state(&b_st_g.read_f32().unwrap()).iter())
                        .map(|(a, b)| (a - b).abs())
                        .fold(0.0f32, f32::max);
                    // Verify `shared_writer` wrote identical next conv_state (slot 1, Q/K + permuted V)
                    // and next pending_slab (slot 1, Q/K + permuted V/g/beta)!
                    let cs_g_after = b_cs_g.read_f32().unwrap();
                    let cs_t_after = b_cs_t.read_f32().unwrap();
                    let cs_g_perm = permute_conv_rows(6, &cs_g_after);
                    let max_cs = cs_t_after
                        .iter()
                        .zip(cs_g_perm.iter())
                        .map(|(a, b)| (a - b).abs())
                        .fold(0.0f32, f32::max);

                    let sl_g_after = b_sl_g.read_f32().unwrap();
                    let sl_t_after = b_sl_t.read_f32().unwrap();
                    let s1_g = &sl_g_after[slot_floats..];
                    let s1_t = &sl_t_after[slot_floats..];
                    let conv_off = cap_rows * conv_dim;
                    let g_off = 2 * cap_rows * conv_dim;
                    let beta_off = g_off + cap_rows * value_heads;
                    let max_sl_qkv = s1_t[..tokens * conv_dim]
                        .iter()
                        .zip(permute_conv_rows(tokens, &s1_g[..tokens * conv_dim]).iter())
                        .map(|(a, b)| (a - b).abs())
                        .fold(0.0f32, f32::max);
                    let max_sl_conv = s1_t[conv_off..conv_off + tokens * conv_dim]
                        .iter()
                        .zip(
                            permute_conv_rows(
                                tokens,
                                &s1_g[conv_off..conv_off + tokens * conv_dim],
                            )
                            .iter(),
                        )
                        .map(|(a, b)| (a - b).abs())
                        .fold(0.0f32, f32::max);
                    let max_sl_g = s1_t[g_off..g_off + tokens * value_heads]
                        .iter()
                        .zip(
                            permute_vh_rows(tokens, &s1_g[g_off..g_off + tokens * value_heads])
                                .iter(),
                        )
                        .map(|(a, b)| (a - b).abs())
                        .fold(0.0f32, f32::max);
                    let max_sl_b = s1_t[beta_off..beta_off + tokens * value_heads]
                        .iter()
                        .zip(
                            permute_vh_rows(
                                tokens,
                                &s1_g[beta_off..beta_off + tokens * value_heads],
                            )
                            .iter(),
                        )
                        .map(|(a, b)| (a - b).abs())
                        .fold(0.0f32, f32::max);

                    assert!(
                        max_out <= 1e-5
                            && max_st <= 1e-5
                            && max_cs <= 1e-5
                            && max_sl_qkv <= 1e-5
                            && max_sl_conv <= 1e-5
                            && max_sl_g <= 1e-5
                            && max_sl_b <= 1e-5,
                        "fused gdn_decode(tree={is_tree}, sched={schedule:?}) tiled parity failed: \
                         out={max_out} st={max_st} cs={max_cs} qkv={max_sl_qkv} conv={max_sl_conv} g={max_sl_g} b={max_sl_b}"
                    );
                    let neg_diff = out_t
                        .iter()
                        .zip(out_neg.iter())
                        .map(|(a, b)| (a - b).abs())
                        .fold(0.0f32, f32::max);
                    assert!(
                        neg_diff > 1e-3,
                        "fused gdn_decode(tree={is_tree}, sched={schedule:?}) negative control failed: diff={neg_diff}"
                    );
                }
            }
        }
    }
}
