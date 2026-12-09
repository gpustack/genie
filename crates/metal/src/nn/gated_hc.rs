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
pub const HC_SPLIT_SILU_INJECT_GATE_KERNEL: &str = "hc_split_silu_inject_gate_f32";
pub const HC_GATED_MIX_VEC4_KERNEL: &str = "hc_gated_mix_vec4_f32";
pub const HC_INJECT_SCALE_ADD_RMSNORM_KERNEL: &str = "hc_inject_scale_add_rmsnorm_f32";
pub const HC_UP_GATED_MIX_Q4_G64_R1_KERNEL: &str = "hc_up_gated_mix_q4_g64_r1_f32";
pub const HC_DOWN_INJECT_Q4_G64_R1_KERNEL: &str = "hc_down_inject_q4_g64_r1_f32";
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
pub const QSA_MULTIROW_PREP_BF16_BATCHED4_KERNEL: &str = "qsa_multirow_prep_bf16_batched4_f32";
pub const QSA_MULTIROW_PREP_INT8_BATCHED4_KERNEL: &str = "qsa_multirow_prep_int8_batched4_f32";
pub const QSA_COMPACT_TREE_KV_KERNEL: &str = "qsa_compact_tree_kv";
pub const GDN_DEFERRED_PREP_BF16_BATCHED8_KERNEL: &str = "gdn_deferred_prep_bf16_batched8_f32";
pub const GDN_DEFERRED_PREP_F32_BATCHED8_KERNEL: &str = "gdn_deferred_prep_f32_batched8_f32";
pub const GDN_DEFERRED_PREP_TREE_BF16_KERNEL: &str = "gdn_deferred_prep_tree_bf16_f32";
pub const GDN_DEFERRED_PREP_TREE_F32_BATCHED8_KERNEL: &str = "gdn_deferred_prep_tree_f32_batched8";
pub const GDN_STEP_DEFERRED_BATCHED8_KERNEL: &str = "gdn_step_deferred_batched8_f32";
pub const GDN_STEP_TREE_WY_DEFERRED_BATCHED8_KERNEL: &str = "gdn_step_tree_wy_deferred_batched8";
pub const NGRAM_HASH_SPLITMIX64_U32_KERNEL: &str = "ngram_hash_splitmix64_u32";
pub const ROW_CACHE_GATHER_Q4G64_F32_KERNEL: &str = "row_cache_gather_q4g64_f32";
pub const TREE_VERIFY_PREP_GPU_KERNEL: &str = "tree_verify_prep_gpu";

/// Maximum n-gram window size supported by [`NGRAM_HASH_SPLITMIX64_U32_KERNEL`].
pub const NGRAM_HASH_MAX_SIZE: usize = 8;
/// Maximum n-gram heads supported by [`NGRAM_HASH_SPLITMIX64_U32_KERNEL`].
pub const NGRAM_HASH_MAX_HEADS: usize = 32;
/// Sentinel slot index that [`ROW_CACHE_GATHER_Q4G64_F32_KERNEL`] zero-fills safely.
pub const ROW_CACHE_SENTINEL_SLOT: u32 = u32::MAX;

pub const BLOCK_INDEXER_SCORE_TENSOR_KERNEL: &str = "block_indexer_score_tensor_f32";
pub const BLOCK_INDEXER_SCORE_BF16_KERNEL: &str = "block_indexer_score_bf16";
pub const BLOCK_INDEXER_SCORE_TENSOR_BF16_KERNEL: &str = "block_indexer_score_tensor_bf16";
pub const BLOCK_POOL_RMSNORM_MROPE_BF16_KERNEL: &str = "block_pool_rmsnorm_mrope_bf16";
pub const BLOCK_INDEXER_Q_RMSNORM_MROPE_BF16_KERNEL: &str = "block_indexer_q_rmsnorm_mrope_bf16";
pub const BLOCK_INDEXER_Q_F32_RMSNORM_MROPE_BF16_KERNEL: &str =
    "block_indexer_q_f32_rmsnorm_mrope_bf16";
pub const BLOCK_SPARSE_GQA_TENSOR_HD256_BF16_KERNEL: &str = "block_sparse_gqa_tensor_hd256_bf16";
pub const BLOCK_SPARSE_GQA_TENSOR_HD256_INT8_KERNEL: &str = "block_sparse_gqa_tensor_hd256_int8";
pub const BLOCK_SPARSE_GQA_TENSOR_HD256_BF16_R8_KERNEL: &str =
    "block_sparse_gqa_tensor_hd256_bf16_r8";
pub const BLOCK_SPARSE_GQA_TENSOR_HD256_INT8_R8_KERNEL: &str =
    "block_sparse_gqa_tensor_hd256_int8_r8";
pub const BLOCK_SPARSE_Q_BF16_R8_KERNEL: &str = "block_sparse_q_bf16_r8";
pub const BLOCK_SPARSE_TILE_LIST_R8_KERNEL: &str = "block_sparse_tile_list_r8";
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
    HC_SPLIT_SILU_INJECT_GATE_KERNEL,
    HC_GATED_MIX_VEC4_KERNEL,
    HC_INJECT_SCALE_ADD_RMSNORM_KERNEL,
    HC_UP_GATED_MIX_Q4_G64_R1_KERNEL,
    HC_DOWN_INJECT_Q4_G64_R1_KERNEL,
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
    QSA_MULTIROW_PREP_BF16_BATCHED4_KERNEL,
    QSA_MULTIROW_PREP_INT8_BATCHED4_KERNEL,
    QSA_COMPACT_TREE_KV_KERNEL,
    GDN_DEFERRED_PREP_BF16_BATCHED8_KERNEL,
    GDN_DEFERRED_PREP_F32_BATCHED8_KERNEL,
    GDN_DEFERRED_PREP_TREE_BF16_KERNEL,
    GDN_DEFERRED_PREP_TREE_F32_BATCHED8_KERNEL,
    GDN_STEP_DEFERRED_BATCHED8_KERNEL,
    GDN_STEP_TREE_WY_DEFERRED_BATCHED8_KERNEL,
    NGRAM_HASH_SPLITMIX64_U32_KERNEL,
    ROW_CACHE_GATHER_Q4G64_F32_KERNEL,
    TREE_VERIFY_PREP_GPU_KERNEL,
];

/// Every Apple10+ Metal 4 entry point compiled from `nn_block_sparse_tensor.metal`.
pub const BLOCK_SPARSE_TENSOR_KERNELS: &[&str] = &[
    BLOCK_INDEXER_SCORE_TENSOR_KERNEL,
    BLOCK_INDEXER_SCORE_BF16_KERNEL,
    BLOCK_INDEXER_SCORE_TENSOR_BF16_KERNEL,
    BLOCK_POOL_RMSNORM_MROPE_BF16_KERNEL,
    BLOCK_INDEXER_Q_RMSNORM_MROPE_BF16_KERNEL,
    BLOCK_INDEXER_Q_F32_RMSNORM_MROPE_BF16_KERNEL,
    BLOCK_SPARSE_GQA_TENSOR_HD256_BF16_KERNEL,
    BLOCK_SPARSE_GQA_TENSOR_HD256_INT8_KERNEL,
    BLOCK_SPARSE_GQA_TENSOR_HD256_BF16_R8_KERNEL,
    BLOCK_SPARSE_GQA_TENSOR_HD256_INT8_R8_KERNEL,
    BLOCK_SPARSE_Q_BF16_R8_KERNEL,
    BLOCK_SPARSE_TILE_LIST_R8_KERNEL,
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

    fn to_bytes(self) -> [u8; 16] {
        let mut out = [0u8; 16];
        out[0..4].copy_from_slice(&(self.tokens as u32).to_le_bytes());
        out[4..8].copy_from_slice(&(self.num_groups as u32).to_le_bytes());
        out[8..12].copy_from_slice(&(self.group_dim as u32).to_le_bytes());
        out[12..16].copy_from_slice(&self.eps.to_le_bytes());
        out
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

    fn to_bytes(self) -> [u8; 20] {
        let mut out = [0u8; 20];
        out[0..4].copy_from_slice(&(self.tokens as u32).to_le_bytes());
        out[4..8].copy_from_slice(&(self.width as u32).to_le_bytes());
        out[8..12].copy_from_slice(&(self.src_stride as u32).to_le_bytes());
        out[12..16].copy_from_slice(&(self.col_offset as u32).to_le_bytes());
        out[16..20].copy_from_slice(&self.inv_scale.to_le_bytes());
        out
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

    fn to_bytes(self) -> [u8; 20] {
        self.to_bytes_with_bf16_rows(0)
    }

    fn to_bytes_with_bf16_rows(self, branch_bf16_rows: usize) -> [u8; 20] {
        let mut out = [0u8; 20];
        out[0..4].copy_from_slice(&(self.tokens as u32).to_le_bytes());
        out[4..8].copy_from_slice(&(self.num_streams as u32).to_le_bytes());
        out[8..12].copy_from_slice(&(self.hidden_size as u32).to_le_bytes());
        out[12..16].copy_from_slice(&(1.0f32 / self.num_streams as f32).to_le_bytes());
        out[16..20].copy_from_slice(&(branch_bf16_rows as u32).to_le_bytes());
        out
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

    fn to_bytes(self) -> [u8; 20] {
        let mut out = [0u8; 20];
        out[0..4].copy_from_slice(&(self.tokens as u32).to_le_bytes());
        out[4..8].copy_from_slice(&(self.num_streams as u32).to_le_bytes());
        out[8..12].copy_from_slice(&(self.hidden_size as u32).to_le_bytes());
        out[12..16].copy_from_slice(&(1.0f32 / (self.hidden_size as f32).sqrt()).to_le_bytes());
        out[16..20].copy_from_slice(&self.gate_eps.to_le_bytes());
        out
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

    fn to_bytes(self) -> [u8; 20] {
        let mut out = [0u8; 20];
        out[0..4].copy_from_slice(&(self.tokens as u32).to_le_bytes());
        out[4..8].copy_from_slice(&(self.channels as u32).to_le_bytes());
        out[8..12].copy_from_slice(&(self.kernel_size as u32).to_le_bytes());
        out[12..16].copy_from_slice(&(self.dilation as u32).to_le_bytes());
        out[16..20].copy_from_slice(&(self.state_len() as u32).to_le_bytes());
        out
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

    fn to_bytes(self) -> [u8; 20] {
        let mut out = [0u8; 20];
        out[0..4].copy_from_slice(&(self.num_blocks as u32).to_le_bytes());
        out[4..8].copy_from_slice(&(self.block_size as u32).to_le_bytes());
        out[8..12].copy_from_slice(&(self.dim as u32).to_le_bytes());
        out[12..16].copy_from_slice(&(self.raw_start_token as u32).to_le_bytes());
        out[16..20].copy_from_slice(&(self.dst_start_block as u32).to_le_bytes());
        out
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

    fn to_bytes(self) -> [u8; 40] {
        let mut out = [0u8; 40];
        out[0..4].copy_from_slice(&(self.num_blocks as u32).to_le_bytes());
        out[4..8].copy_from_slice(&(self.block_size as u32).to_le_bytes());
        out[8..12].copy_from_slice(&(self.head_dim as u32).to_le_bytes());
        out[12..16].copy_from_slice(&(self.rotary_dim as u32).to_le_bytes());
        out[16..20].copy_from_slice(&(self.raw_start_token as u32).to_le_bytes());
        out[20..24].copy_from_slice(&(self.dst_start_block as u32).to_le_bytes());
        out[24..28].copy_from_slice(&(self.pos_start_block as u32).to_le_bytes());
        out[28..32].copy_from_slice(&self.eps.to_le_bytes());
        out[32..36].copy_from_slice(&self.theta_base.to_le_bytes());
        out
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

    fn to_bytes(self) -> [u8; 40] {
        let mut out = [0u8; 40];
        let weight_stride = if self.tiled_norm_weight {
            self.head_dim as u32
        } else {
            0
        };
        out[0..4].copy_from_slice(&(self.tokens as u32).to_le_bytes());
        out[4..8].copy_from_slice(&(self.num_heads as u32).to_le_bytes());
        out[8..12].copy_from_slice(&(self.head_dim as u32).to_le_bytes());
        out[12..16].copy_from_slice(&(self.rotary_dim as u32).to_le_bytes());
        out[16..20].copy_from_slice(&(self.pos_offset as u32).to_le_bytes());
        out[20..24].copy_from_slice(&weight_stride.to_le_bytes());
        out[24..28].copy_from_slice(&u32::from(self.apply_norm).to_le_bytes());
        out[28..32].copy_from_slice(&self.eps.to_le_bytes());
        out[32..36].copy_from_slice(&self.theta_base.to_le_bytes());
        out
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

    fn to_bytes(self) -> [u8; 28] {
        let mut out = [0u8; 28];
        out[0..4].copy_from_slice(&(self.tokens as u32).to_le_bytes());
        out[4..8].copy_from_slice(&(self.num_heads as u32).to_le_bytes());
        out[8..12].copy_from_slice(&(self.head_dim as u32).to_le_bytes());
        out[12..16].copy_from_slice(&(self.num_blocks as u32).to_le_bytes());
        out[16..20].copy_from_slice(&(self.block_size as u32).to_le_bytes());
        out[20..24].copy_from_slice(&(self.query_offset as u32).to_le_bytes());
        out[24..28].copy_from_slice(&(1.0f32 / (self.head_dim as f32).sqrt()).to_le_bytes());
        out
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

    fn to_bytes(self) -> [u8; 32] {
        let mut out = [0u8; 32];
        out[0..4].copy_from_slice(&(self.tokens as u32).to_le_bytes());
        out[4..8].copy_from_slice(&(self.num_blocks as u32).to_le_bytes());
        out[8..12].copy_from_slice(&(self.topk_blocks as u32).to_le_bytes());
        out[12..16].copy_from_slice(&(self.block_size as u32).to_le_bytes());
        out[16..20].copy_from_slice(&(self.query_offset as u32).to_le_bytes());
        let flags = if self.dense_only {
            BLOCK_TOPK_FLAG_DENSE_ONLY
        } else {
            0
        };
        out[20..24].copy_from_slice(&flags.to_le_bytes());
        out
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

    fn to_bytes(self, splits: usize, blocks_per_split: usize) -> [u8; 48] {
        let mut out = [0u8; 48];
        out[0..4].copy_from_slice(&(self.tokens as u32).to_le_bytes());
        out[4..8].copy_from_slice(&(self.num_q_heads as u32).to_le_bytes());
        out[8..12].copy_from_slice(&(self.num_kv_heads as u32).to_le_bytes());
        out[12..16].copy_from_slice(&(self.head_dim as u32).to_le_bytes());
        out[16..20].copy_from_slice(&(self.topk_blocks as u32).to_le_bytes());
        out[20..24].copy_from_slice(&(self.block_size as u32).to_le_bytes());
        out[24..28].copy_from_slice(&(self.cache_len as u32).to_le_bytes());
        out[28..32].copy_from_slice(&(self.kv_row_bytes as u32).to_le_bytes());
        out[32..36].copy_from_slice(&(self.kv_scales_offset as u32).to_le_bytes());
        out[36..40].copy_from_slice(&(splits as u32).to_le_bytes());
        out[40..44].copy_from_slice(&(blocks_per_split as u32).to_le_bytes());
        out[44..48].copy_from_slice(&self.scale.to_le_bytes());
        out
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
    const APPLE10_MAX_CORES: usize = 40;
    const WAVE_TGS: usize = BLOCK_SPARSE_TENSOR_R8_TGS_PER_CORE * APPLE10_MAX_CORES;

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
    if base_tgs >= WAVE_TGS || split_cap <= 1 || max_by_byte_crossover <= 1 {
        return (1, expected_steps);
    }
    let desired = WAVE_TGS.div_ceil(base_tgs);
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

    fn to_bytes(self) -> [u8; 32] {
        let mut out = [0u8; 32];
        out[0..4].copy_from_slice(&(self.tokens as u32).to_le_bytes());
        out[4..8].copy_from_slice(&(self.num_q_heads as u32).to_le_bytes());
        out[8..12].copy_from_slice(&(self.num_kv_heads as u32).to_le_bytes());
        out[12..16].copy_from_slice(&(self.head_dim as u32).to_le_bytes());
        out[16..20].copy_from_slice(&(self.topk_blocks as u32).to_le_bytes());
        out[20..24].copy_from_slice(&(self.block_size as u32).to_le_bytes());
        out[24..28].copy_from_slice(&(self.cache_len as u32).to_le_bytes());
        out[28..32].copy_from_slice(&self.scale.to_le_bytes());
        out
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

    let params = shape.to_bytes();
    let threads = reduction_threads(shape.group_dim);
    encoder.bind(0, x);
    encoder.bind(1, weight);
    encoder.bind(2, out);
    encoder.set_bytes(3, &params);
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
    let params = shape.to_bytes();
    encoder.bind(0, src);
    encoder.bind(1, out);
    encoder.set_bytes(2, &params);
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
    let params = shape.to_bytes();
    encoder.bind(0, src);
    encoder.bind(1, out);
    encoder.set_bytes(2, &params);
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
    let params = shape.to_bytes();
    encoder.bind(0, normed);
    encoder.bind(1, up_gate);
    encoder.bind(2, out);
    encoder.set_bytes(3, &params);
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
    let params = shape.to_bytes_with_bf16_rows(branch_bf16_rows);
    encoder.bind(0, hyper);
    encoder.bind(1, branch);
    encoder.bind(2, inject_w);
    encoder.bind(3, out);
    encoder.set_bytes(4, &params);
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

    let params = shape.to_bytes();
    let threads = reduction_threads(shape.hidden_size);
    encoder.bind(0, keys);
    encoder.bind(1, queries);
    encoder.bind(2, values);
    encoder.bind(3, out);
    encoder.set_bytes(4, &params);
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

    let params = shape.to_bytes();
    encoder.bind(0, x);
    encoder.bind(1, weight);
    encoder.bind(2, state);
    encoder.bind(3, residual_a);
    encoder.bind(4, residual_b);
    encoder.bind(5, out);
    encoder.set_bytes(6, &params);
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

    let params = shape.to_bytes();
    encoder.bind(0, x);
    encoder.bind(1, weight);
    encoder.bind(2, state);
    encoder.bind(3, residual_a);
    encoder.bind(4, residual_b);
    encoder.bind(5, conv_idx);
    encoder.bind(6, out);
    encoder.set_bytes(7, &params);
    encoder.dispatch_1d(DILATED_CONV1D_SILU_ADD_TREE_KERNEL, shape.channels)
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
    let mut params = [0u8; 8];
    params[0..4].copy_from_slice(&(tokens as u32).to_le_bytes());
    params[4..8].copy_from_slice(&(width as u32).to_le_bytes());
    encoder.bind(0, dst);
    encoder.bind(1, src);
    encoder.bind(2, gate);
    encoder.set_bytes(3, &params);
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
    let params = shape.to_bytes();
    encoder.bind(0, raw_keys);
    encoder.bind(1, pooled_keys);
    encoder.set_bytes(2, &params);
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

    let params = shape.to_bytes();
    encoder.bind(0, raw_keys.buf());
    encoder.bind(1, k_norm_weight);
    encoder.bind(2, block_positions);
    encoder.bind(3, mrope_selector);
    encoder.bind(4, pooled_keys.buf());
    encoder.set_bytes(5, &params);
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

    let params = shape.to_bytes();
    encoder.bind(0, q_in_buf);
    encoder.bind(1, q_norm_weight);
    encoder.bind(2, positions);
    encoder.bind(3, mrope_selector);
    encoder.bind(4, q_out.buf());
    encoder.set_bytes(5, &params);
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
    let params = shape.to_bytes();
    encoder.bind(0, q.buf());
    encoder.bind(1, pooled_k.buf());
    encoder.bind(2, scores);
    encoder.set_bytes(3, &params);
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
    let params = shape.to_bytes();
    encoder.bind(0, q);
    encoder.bind(1, pooled_k);
    encoder.bind(2, scores);
    encoder.set_bytes(3, &params);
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
    let params = shape.to_bytes();
    encoder.bind(0, scores);
    encoder.bind(1, block_indices);
    encoder.bind(2, query_ends);
    encoder.set_bytes(3, &params);
    encoder.dispatch_threadgroups(
        BLOCK_INDEXER_TOPK_KERNEL,
        shape.tokens,
        1,
        BLOCK_SPARSE_TG_THREADS,
    )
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
    let mut params = [0u8; 16];
    params[0..4].copy_from_slice(&(tokens as u32).to_le_bytes());
    params[4..8].copy_from_slice(&(num_q_heads as u32).to_le_bytes());
    params[8..12].copy_from_slice(&(head_dim as u32).to_le_bytes());
    params[12..16].copy_from_slice(&(splits as u32).to_le_bytes());
    encoder.bind(0, partial);
    encoder.bind(1, meta);
    encoder.bind(2, out);
    encoder.set_bytes(3, &params);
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
    };
    let gqa = shape.num_q_heads / shape.num_kv_heads;
    let q_groups = gqa.div_ceil(8);
    let tg_threads = gqa.min(8) * SIMDGROUP_WIDTH;
    let params = shape.to_bytes(splits, blocks_per_split);

    encoder.bind(0, q);
    encoder.bind(1, k_cache);
    encoder.bind(2, v_cache);
    encoder.bind(3, block_indices);
    encoder.bind(4, query_ends);
    encoder.bind(5, if splits == 1 { out } else { partial });
    encoder.bind(6, meta);
    encoder.set_bytes(7, &params);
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
    let params = shape.to_bytes(splits, blocks_per_split);

    encoder.bind(0, q);
    encoder.bind(1, k_cache);
    encoder.bind(2, v_cache);
    encoder.bind(3, block_indices);
    encoder.bind(4, query_ends);
    encoder.bind(5, if splits == 1 { out } else { partial });
    encoder.bind(6, meta);
    encoder.set_bytes(7, &params);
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
    let mut qpack_params = [0u8; 20];
    qpack_params[0..4].copy_from_slice(&(shape.tokens as u32).to_le_bytes());
    qpack_params[4..8].copy_from_slice(&(shape.num_q_heads as u32).to_le_bytes());
    qpack_params[8..12].copy_from_slice(&(shape.num_kv_heads as u32).to_le_bytes());
    qpack_params[12..16].copy_from_slice(&(shape.head_dim as u32).to_le_bytes());
    qpack_params[16..20].copy_from_slice(&(q_groups as u32).to_le_bytes());
    encoder.bind(0, q);
    encoder.bind_at(1, partial, q_bf16_off);
    encoder.set_bytes(2, &qpack_params);
    encoder.dispatch_threadgroups(
        BLOCK_SPARSE_Q_BF16_R8_KERNEL,
        kv_groups,
        num_tiles,
        BLOCK_SPARSE_TENSOR_R8_TG_THREADS,
    )?;

    // 2. Union top-k block selections + partial tail blocks once per 8-row tile
    //    into `(block_id << 9) | (unmasked << 8) | row_mask` (`list_stride = 8*(topk+1)`).
    let mut list_params = [0u8; 24];
    list_params[0..4].copy_from_slice(&(shape.tokens as u32).to_le_bytes());
    list_params[4..8].copy_from_slice(&(shape.topk_blocks as u32).to_le_bytes());
    list_params[8..12].copy_from_slice(&(shape.block_size as u32).to_le_bytes());
    list_params[12..16].copy_from_slice(&(shape.cache_len as u32).to_le_bytes());
    list_params[16..20].copy_from_slice(&(list_stride as u32).to_le_bytes());
    encoder.bind(0, block_indices);
    encoder.bind(1, query_ends);
    encoder.bind_at(2, partial, lists_off);
    encoder.bind_at(3, partial, counts_off);
    encoder.set_bytes(4, &list_params);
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
    let mut r8_params = [0u8; 48];
    r8_params[0..4].copy_from_slice(&(shape.tokens as u32).to_le_bytes());
    r8_params[4..8].copy_from_slice(&(shape.num_q_heads as u32).to_le_bytes());
    r8_params[8..12].copy_from_slice(&(shape.num_kv_heads as u32).to_le_bytes());
    r8_params[12..16].copy_from_slice(&(shape.head_dim as u32).to_le_bytes());
    r8_params[16..20].copy_from_slice(&(shape.block_size as u32).to_le_bytes());
    r8_params[20..24].copy_from_slice(&(shape.cache_len as u32).to_le_bytes());
    r8_params[24..28].copy_from_slice(&(shape.kv_row_bytes as u32).to_le_bytes());
    r8_params[28..32].copy_from_slice(&(shape.kv_scales_offset as u32).to_le_bytes());
    r8_params[32..36].copy_from_slice(&(splits as u32).to_le_bytes());
    r8_params[36..40].copy_from_slice(&(q_groups as u32).to_le_bytes());
    r8_params[40..44].copy_from_slice(&(list_stride as u32).to_le_bytes());
    r8_params[44..48].copy_from_slice(&shape.scale.to_le_bytes());

    encoder.bind_at(0, partial, q_bf16_off);
    encoder.bind(1, k_cache);
    encoder.bind(2, v_cache);
    encoder.bind_at(3, partial, lists_off);
    encoder.bind_at(4, partial, counts_off);
    encoder.bind(5, query_ends);
    encoder.bind(6, dst_buf);
    encoder.bind(7, meta);
    encoder.set_bytes(8, &r8_params);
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

    let base_bytes = shape.to_bytes(splits, blocks_per_split);
    let mut params = [0u8; 48 + 4 + 64];
    params[0..48].copy_from_slice(&base_bytes);
    params[48..52].copy_from_slice(&(tree_base as u32).to_le_bytes());
    for (i, &m) in anc_masks.iter().take(16).enumerate() {
        let off = 52 + i * 4;
        params[off..off + 4].copy_from_slice(&m.to_le_bytes());
    }

    let dst_buf = if splits == 1 { out } else { partial };
    encoder.bind(0, q);
    encoder.bind(1, k_cache);
    encoder.bind(2, v_cache);
    encoder.bind(3, block_indices);
    encoder.bind(4, query_ends);
    encoder.bind(5, dst_buf);
    encoder.bind(6, meta);
    encoder.set_bytes(7, &params);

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
    let mut params = [0u8; 16 + 64];
    params[0..4].copy_from_slice(&(old_len as u32).to_le_bytes());
    params[4..8].copy_from_slice(&(path.len() as u32).to_le_bytes());
    params[8..12].copy_from_slice(&(kv_row_words as u32).to_le_bytes());
    params[12..16].copy_from_slice(&(idx_row_words as u32).to_le_bytes());
    for (i, &node) in path.iter().enumerate() {
        let off = 16 + i * 4;
        params[off..off + 4].copy_from_slice(&(node as u32).to_le_bytes());
    }
    encoder.bind(0, k_cache);
    encoder.bind(1, v_cache);
    encoder.bind(2, idx_raw_keys);
    encoder.set_bytes(3, &params);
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

    let params = shape.to_bytes();
    encoder.bind(0, q);
    encoder.bind(1, k_cache);
    encoder.bind(2, v_cache);
    encoder.bind(3, block_indices);
    encoder.bind(4, query_ends);
    encoder.bind(5, out);
    encoder.set_bytes(6, &params);
    encoder.dispatch_threadgroups(
        BLOCK_SPARSE_GQA_KERNEL,
        shape.num_q_heads,
        shape.tokens,
        BLOCK_SPARSE_TG_THREADS,
    )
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

    fn to_bytes(self) -> [u8; 20] {
        let mut out = [0u8; 20];
        out[0..4].copy_from_slice(&(self.tokens as u32).to_le_bytes());
        out[4..8].copy_from_slice(&(self.lowrank as u32).to_le_bytes());
        out[8..12].copy_from_slice(&(self.num_streams as u32).to_le_bytes());
        out[12..16].copy_from_slice(&(self.src_stride as u32).to_le_bytes());
        out[16..20].copy_from_slice(&self.inv_scale.to_le_bytes());
        out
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
    let params = shape.to_bytes();
    encoder.bind(0, src);
    encoder.bind(1, down_out);
    encoder.bind(2, inject_out);
    encoder.set_bytes(3, &params);
    encoder.dispatch_1d(HC_SPLIT_SILU_INJECT_GATE_KERNEL, shape.tokens * row_out)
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

    fn to_bytes_with_bf16_rows(self, branch_bf16_rows: usize) -> [u8; 20] {
        let mut out = [0u8; 20];
        out[0..4].copy_from_slice(&(self.tokens as u32).to_le_bytes());
        out[4..8].copy_from_slice(&(self.num_streams as u32).to_le_bytes());
        out[8..12].copy_from_slice(&(self.hidden_size as u32).to_le_bytes());
        out[12..16].copy_from_slice(&self.eps.to_le_bytes());
        out[16..20].copy_from_slice(&(branch_bf16_rows as u32).to_le_bytes());
        out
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
        && shape.hidden_size <= 2048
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
    let params = shape.to_bytes_with_bf16_rows(branch_bf16_rows);
    encoder.bind(0, hyper_in);
    encoder.bind(1, branch);
    encoder.bind(2, inject_w);
    encoder.bind(3, norm_weight);
    encoder.bind(4, hyper_out);
    encoder.bind(5, norm_out);
    encoder.set_bytes(6, &params);
    encoder.dispatch_threadgroups(
        HC_INJECT_SCALE_ADD_RMSNORM_KERNEL,
        shape.tokens * shape.num_streams,
        1,
        threads,
    )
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

    fn to_bytes(self) -> [u8; 16] {
        let mut out = [0u8; 16];
        out[0..4].copy_from_slice(&(self.num_streams as u32).to_le_bytes());
        out[4..8].copy_from_slice(&(self.hidden_size as u32).to_le_bytes());
        out[8..12].copy_from_slice(&(self.lowrank as u32).to_le_bytes());
        out[12..16].copy_from_slice(&(1.0f32 / self.num_streams as f32).to_le_bytes());
        out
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

    let params = shape.to_bytes();
    encoder.bind(0, down_act);
    encoder.bind(1, normed);
    encoder.bind(2, packed);
    encoder.bind(3, scales);
    encoder.bind(4, biases);
    encoder.bind(5, out);
    encoder.set_bytes(6, &params);
    encoder.dispatch_threadgroups(
        HC_UP_GATED_MIX_Q4_G64_R1_KERNEL,
        shape.hidden_size.div_ceil(4),
        1,
        128,
    )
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

    fn to_bytes(self) -> [u8; 24] {
        let mut out = [0u8; 24];
        let inv_scale = 1.0f32 / (self.k_head_dim as f32).sqrt();
        out[0..4].copy_from_slice(&(self.conv_dim as u32).to_le_bytes());
        out[4..8].copy_from_slice(&(self.num_v_heads as u32).to_le_bytes());
        out[8..12].copy_from_slice(&(self.num_k_heads as u32).to_le_bytes());
        out[12..16].copy_from_slice(&(self.k_head_dim as u32).to_le_bytes());
        out[16..20].copy_from_slice(&inv_scale.to_le_bytes());
        out[20..24].copy_from_slice(&self.eps.to_le_bytes());
        out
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

    let params = shape.to_bytes();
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
    encoder.set_bytes(10, &params);
    encoder.dispatch_threadgroups(GDN_DECODE_PREP_KERNEL, conv_groups + gate_groups, 1, 128)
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

    let mut params = [0u8; 24];
    params[0..4].copy_from_slice(&(rows as u32).to_le_bytes());
    params[4..8].copy_from_slice(&(heads as u32).to_le_bytes());
    params[8..12].copy_from_slice(&(head_dim as u32).to_le_bytes());
    params[12..16].copy_from_slice(&eps.to_le_bytes());
    params[16..20].copy_from_slice(&z_col_off.to_le_bytes());
    params[20..24].copy_from_slice(&z_stride.to_le_bytes());
    encoder.bind(0, delta_out);
    encoder.bind(1, z);
    encoder.bind(2, norm_weight);
    encoder.bind(3, out);
    encoder.set_bytes(4, &params);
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

    let mut params = [0u8; 24];
    params[0..4].copy_from_slice(&(rows as u32).to_le_bytes());
    params[4..8].copy_from_slice(&(heads as u32).to_le_bytes());
    params[8..12].copy_from_slice(&(head_dim as u32).to_le_bytes());
    params[12..16].copy_from_slice(&eps.to_le_bytes());
    params[16..20].copy_from_slice(&z_col_off.to_le_bytes());
    params[20..24].copy_from_slice(&z_stride.to_le_bytes());
    encoder.bind(0, delta_out);
    encoder.bind(1, z);
    encoder.bind(2, norm_weight);
    encoder.bind(3, out_half);
    encoder.set_bytes(4, &params);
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

    let mut params = [0u8; 16];
    params[0..4].copy_from_slice(&(lowrank as u32).to_le_bytes());
    params[4..8].copy_from_slice(&(inject_rows as u32).to_le_bytes());
    params[8..12].copy_from_slice(&(in_features as u32).to_le_bytes());
    params[12..16].copy_from_slice(&inv_scale.to_le_bytes());
    encoder.bind(0, normed);
    encoder.bind(1, packed);
    encoder.bind(2, scales);
    encoder.bind(3, biases);
    encoder.bind(4, down_out);
    encoder.bind(5, inject_out.unwrap_or(down_out));
    encoder.set_bytes(6, &params);
    encoder.dispatch_threadgroups(
        HC_DOWN_INJECT_Q4_G64_R1_KERNEL,
        total_out.div_ceil(4),
        1,
        128,
    )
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
    let mut p_down = [0u8; 20];
    p_down[0..4].copy_from_slice(&(total_down_out as u32).to_le_bytes());
    p_down[4..8].copy_from_slice(&(hc_hidden as u32).to_le_bytes());
    p_down[8..12].copy_from_slice(&(down_k_total as u32).to_le_bytes());
    p_down[12..16].copy_from_slice(&(k_splits as u32).to_le_bytes());
    p_down[16..20].copy_from_slice(&down_flags.to_le_bytes());
    encoder.bind(0, normed);
    encoder.bind(1, &down_mxu.packed);
    encoder.bind(2, &down_mxu.meta);
    encoder.bind(3, part_buf);
    encoder.set_bytes(4, &p_down);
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
    let mut p_up = [0u8; 36];
    p_up[0..4].copy_from_slice(&(num_streams as u32).to_le_bytes());
    p_up[4..8].copy_from_slice(&(hidden_size as u32).to_le_bytes());
    p_up[8..12].copy_from_slice(&(lowrank as u32).to_le_bytes());
    p_up[12..16].copy_from_slice(&(inject_rows as u32).to_le_bytes());
    p_up[16..20].copy_from_slice(&(k_splits as u32).to_le_bytes());
    p_up[20..24].copy_from_slice(&(up_k_total as u32).to_le_bytes());
    p_up[24..28].copy_from_slice(&up_flags.to_le_bytes());
    p_up[28..32].copy_from_slice(&inv_down_scale.to_le_bytes());
    p_up[32..36].copy_from_slice(&inv_streams.to_le_bytes());
    encoder.bind(0, part_buf);
    encoder.bind(1, normed);
    encoder.bind(2, &up_mxu.packed);
    encoder.bind(3, &up_mxu.meta);
    encoder.bind(4, mixed_out);
    encoder.bind(5, inject_out.unwrap_or(mixed_out));
    encoder.set_bytes(6, &p_up);
    encoder.dispatch_threadgroups(
        HC_UP_GATED_MIX_Q4_MXU_G64_R1_KERNEL,
        hidden_size / 16,
        1,
        256,
    )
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
    let mut params = [0u8; 36];
    params[0..4].copy_from_slice(&(row_idx as u32).to_le_bytes());
    params[4..8].copy_from_slice(&(shape.conv_dim as u32).to_le_bytes());
    params[8..12].copy_from_slice(&(z_cols as u32).to_le_bytes());
    params[12..16].copy_from_slice(&(row_stride as u32).to_le_bytes());
    params[16..20].copy_from_slice(&(shape.num_v_heads as u32).to_le_bytes());
    params[20..24].copy_from_slice(&(shape.num_k_heads as u32).to_le_bytes());
    params[24..28].copy_from_slice(&(shape.k_head_dim as u32).to_le_bytes());
    params[28..32].copy_from_slice(&inv_scale.to_le_bytes());
    params[32..36].copy_from_slice(&shape.eps.to_le_bytes());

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
    encoder.set_bytes(8, &params);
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
    let mut params = [0u8; 68];
    params[0..4].copy_from_slice(&(num_lanes as u32).to_le_bytes());
    params[4..8].copy_from_slice(&(shape.conv_dim as u32).to_le_bytes());
    params[8..12].copy_from_slice(&(z_cols as u32).to_le_bytes());
    params[12..16].copy_from_slice(&(row_stride as u32).to_le_bytes());
    params[16..20].copy_from_slice(&(shape.num_v_heads as u32).to_le_bytes());
    params[20..24].copy_from_slice(&(shape.num_k_heads as u32).to_le_bytes());
    params[24..28].copy_from_slice(&(shape.k_head_dim as u32).to_le_bytes());
    params[28..32].copy_from_slice(&inv_scale.to_le_bytes());
    params[32..36].copy_from_slice(&shape.eps.to_le_bytes());
    for slot in 0..MAX_GDN_BATCHED_DECODE_LANES {
        let r = row_indices.get(slot).copied().unwrap_or(row_indices[0]) as u32;
        let off = 36 + slot * 4;
        params[off..off + 4].copy_from_slice(&r.to_le_bytes());
    }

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
    encoder.set_bytes(15, &params);
    encoder.dispatch_threadgroups(
        GDN_DECODE_PREP_BF16_BATCHED8_KERNEL,
        conv_groups + gate_groups,
        num_lanes,
        128,
    )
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

    let mut params = [0u8; 56];
    params[0..4].copy_from_slice(&(num_lanes as u32).to_le_bytes());
    params[4..8].copy_from_slice(&(shape.value_heads as u32).to_le_bytes());
    params[8..12].copy_from_slice(&(shape.value_dim as u32).to_le_bytes());
    params[12..16].copy_from_slice(&(shape.state_width as u32).to_le_bytes());
    params[16..20].copy_from_slice(&(shape.key_heads as u32).to_le_bytes());
    params[20..24].copy_from_slice(&(shape.key_total as u32).to_le_bytes());
    for slot in 0..MAX_GDN_BATCHED_DECODE_LANES {
        let r = row_indices.get(slot).copied().unwrap_or(row_indices[0]) as u32;
        let off = 24 + slot * 4;
        params[off..off + 4].copy_from_slice(&r.to_le_bytes());
    }

    encoder.bind(0, conv);
    encoder.bind(1, g);
    encoder.bind(2, beta);
    encoder.bind(3, out);
    for slot in 0..MAX_GDN_BATCHED_DECODE_LANES {
        encoder.bind(4 + slot, states.get(slot).copied().unwrap_or(states[0]));
    }
    encoder.set_bytes(12, &params);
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

    let mut params = [0u8; 112];
    params[0..4].copy_from_slice(&(num_lanes as u32).to_le_bytes());
    params[4..8].copy_from_slice(&(shape.num_q_heads as u32).to_le_bytes());
    params[8..12].copy_from_slice(&(shape.num_kv_heads as u32).to_le_bytes());
    params[12..16].copy_from_slice(&(shape.head_dim as u32).to_le_bytes());
    params[16..20].copy_from_slice(&(shape.rotary_dim as u32).to_le_bytes());
    params[20..24].copy_from_slice(&(shape.idx_head_dim as u32).to_le_bytes());
    params[24..28].copy_from_slice(&shape.theta_base.to_le_bytes());
    for slot in 0..MAX_QSA_BATCHED_DECODE_LANES {
        let r = row_indices.get(slot).copied().unwrap_or(row_indices[0]) as u32;
        let ol = old_lens.get(slot).copied().unwrap_or(old_lens[0]) as u32;
        let pos = positions_xyz.get(slot).copied().unwrap_or(positions_xyz[0]);
        let r_off = 28 + slot * 4;
        let ol_off = 44 + slot * 4;
        let p_off = 60 + slot * 12;
        params[r_off..r_off + 4].copy_from_slice(&r.to_le_bytes());
        params[ol_off..ol_off + 4].copy_from_slice(&ol.to_le_bytes());
        params[p_off..p_off + 4].copy_from_slice(&pos[0].to_le_bytes());
        params[p_off + 4..p_off + 8].copy_from_slice(&pos[1].to_le_bytes());
        params[p_off + 8..p_off + 12].copy_from_slice(&pos[2].to_le_bytes());
    }
    params[108..112].copy_from_slice(&u32::from(idx_bf16).to_le_bytes());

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
    encoder.set_bytes(18, &params);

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

    let mut params = [0u8; 20];
    params[0..4].copy_from_slice(&(shape.tokens as u32).to_le_bytes());
    params[4..8].copy_from_slice(&(shape.num_streams as u32).to_le_bytes());
    params[8..12].copy_from_slice(&(shape.hidden_size as u32).to_le_bytes());
    params[12..16].copy_from_slice(&(storage_rows as u32).to_le_bytes());
    params[16..20].copy_from_slice(&shape.eps.to_le_bytes());
    encoder.bind(0, hyper_in);
    encoder.bind(1, branch);
    encoder.bind(2, inject_w);
    encoder.bind(3, norm_weight);
    encoder.bind(4, hyper_out);
    encoder.bind(5, norm_out);
    encoder.bind(6, norm_half);
    encoder.bind(7, norm_scales);
    encoder.set_bytes(8, &params);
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
    check_min_bytes(norm_out, stream_bytes, "hc_inject_rmsnorm_raw_f16.norm_out")?;
    check_min_bytes(
        norm_half,
        shape.tokens * total_cols * size_of::<u16>(),
        "hc_inject_rmsnorm_raw_f16.norm_half",
    )?;

    let mut params = [0u8; 20];
    params[0..4].copy_from_slice(&(shape.tokens as u32).to_le_bytes());
    params[4..8].copy_from_slice(&(shape.num_streams as u32).to_le_bytes());
    params[8..12].copy_from_slice(&(shape.hidden_size as u32).to_le_bytes());
    params[12..16].copy_from_slice(&(shape.tokens as u32).to_le_bytes());
    params[16..20].copy_from_slice(&shape.eps.to_le_bytes());
    encoder.bind(0, hyper_in);
    encoder.bind(1, branch);
    encoder.bind(2, inject_w);
    encoder.bind(3, norm_weight);
    encoder.bind(4, hyper_out);
    encoder.bind(5, norm_out);
    encoder.bind(6, norm_half);
    encoder.set_bytes(7, &params);
    encoder.dispatch_threadgroups(
        HC_INJECT_SCALE_ADD_RMSNORM_F16_KERNEL,
        shape.tokens * shape.num_streams,
        1,
        256,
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
    encode_hc_inject_scale_add_rmsnorm_f16(
        encoder,
        shape,
        hyper_in,
        branch,
        inject_w,
        norm_weight,
        hyper_out,
        norm_out,
        norm_half,
    )?;
    Ok(dst)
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

    let mut params = [0u8; 28];
    params[0..4].copy_from_slice(&(tokens as u32).to_le_bytes());
    params[4..8].copy_from_slice(&(lowrank as u32).to_le_bytes());
    params[8..12].copy_from_slice(&(num_streams as u32).to_le_bytes());
    params[12..16].copy_from_slice(&(src_stride as u32).to_le_bytes());
    params[16..20].copy_from_slice(&(storage_rows as u32).to_le_bytes());
    params[20..24].copy_from_slice(&inv_scale.to_le_bytes());
    params[24..28].copy_from_slice(&(k_splits as u32).to_le_bytes());
    encoder.bind(0, src);
    encoder.bind(1, down_half);
    encoder.bind(2, down_scales);
    encoder.bind(3, inject_out.unwrap_or(src));
    encoder.set_bytes(4, &params);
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

    let mut params = [0u8; 28];
    params[0..4].copy_from_slice(&(tokens as u32).to_le_bytes());
    params[4..8].copy_from_slice(&(lowrank as u32).to_le_bytes());
    params[8..12].copy_from_slice(&(num_streams as u32).to_le_bytes());
    params[12..16].copy_from_slice(&(src_stride as u32).to_le_bytes());
    params[16..20].copy_from_slice(&(tokens as u32).to_le_bytes());
    params[20..24].copy_from_slice(&inv_scale.to_le_bytes());
    params[24..28].copy_from_slice(&(k_splits as u32).to_le_bytes());
    encoder.bind(0, src);
    encoder.bind(1, down_half);
    encoder.bind(2, inject_out.unwrap_or(src));
    encoder.set_bytes(3, &params);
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
    let mut params = [0u8; 24];
    params[0..4].copy_from_slice(&(shape.tokens as u32).to_le_bytes());
    params[4..8].copy_from_slice(&(shape.num_streams as u32).to_le_bytes());
    params[8..12].copy_from_slice(&(shape.hidden_size as u32).to_le_bytes());
    params[12..16].copy_from_slice(&(storage_rows as u32).to_le_bytes());
    params[16..20].copy_from_slice(&inv_streams.to_le_bytes());
    params[20..24].copy_from_slice(&0u32.to_le_bytes());
    encoder.bind(0, normed);
    encoder.bind(1, up_gate);
    encoder.bind(2, mixed_out);
    encoder.bind(3, mixed_half);
    encoder.bind(4, mixed_scales);
    encoder.set_bytes(5, &params);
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
    if rows <= 16
        && in_features.is_multiple_of(8)
        && encoder
            .device()
            .max_threads_per_threadgroup(BF16_ROUTER_SHARED_GATE_F16X_R16_KERNEL)
            .is_some()
    {
        let (flags, xh_buf, xh_tiles) = if let Some(xh) = x_half_out {
            check_min_bytes(
                xh,
                rows * in_features * size_of::<u16>(),
                "bf16_router_shared_gate.x_half_out",
            )?;
            let tiles = (rows * in_features / 4).div_ceil(128);
            (1u32, xh, tiles)
        } else {
            (0u32, router_out, 0usize)
        };
        let col_tiles = total_out.div_ceil(4);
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
            128,
        );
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

    let mut params = [0u8; 84];
    params[0..4].copy_from_slice(&(num_lanes as u32).to_le_bytes());
    params[4..8].copy_from_slice(&(max_lane_rows as u32).to_le_bytes());
    params[8..12].copy_from_slice(&(shape.num_q_heads as u32).to_le_bytes());
    params[12..16].copy_from_slice(&(shape.num_kv_heads as u32).to_le_bytes());
    params[16..20].copy_from_slice(&(shape.head_dim as u32).to_le_bytes());
    params[20..24].copy_from_slice(&(shape.rotary_dim as u32).to_le_bytes());
    params[24..28].copy_from_slice(&(shape.idx_head_dim as u32).to_le_bytes());
    params[28..32].copy_from_slice(&shape.theta_base.to_le_bytes());
    for slot in 0..MAX_QSA_BATCHED_DECODE_LANES {
        let l = lanes.get(slot).copied().unwrap_or(lanes[0]);
        let ro_off = 32 + slot * 4;
        let rw_off = 48 + slot * 4;
        let ol_off = 64 + slot * 4;
        params[ro_off..ro_off + 4].copy_from_slice(&(l.row_offset as u32).to_le_bytes());
        params[rw_off..rw_off + 4].copy_from_slice(&(l.rows as u32).to_le_bytes());
        params[ol_off..ol_off + 4].copy_from_slice(&(l.old_len as u32).to_le_bytes());
    }
    params[80..84].copy_from_slice(&u32::from(idx_bf16).to_le_bytes());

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
    encoder.set_bytes(22, &params);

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

    let mut params = [0u8; 92];
    params[0..4].copy_from_slice(&(num_lanes as u32).to_le_bytes());
    params[4..8].copy_from_slice(&(max_lane_rows as u32).to_le_bytes());
    params[8..12].copy_from_slice(&(shape.num_q_heads as u32).to_le_bytes());
    params[12..16].copy_from_slice(&(shape.num_kv_heads as u32).to_le_bytes());
    params[16..20].copy_from_slice(&(shape.head_dim as u32).to_le_bytes());
    params[20..24].copy_from_slice(&(shape.rotary_dim as u32).to_le_bytes());
    params[24..28].copy_from_slice(&(shape.idx_head_dim as u32).to_le_bytes());
    params[28..32].copy_from_slice(&(kv_row_bytes as u32).to_le_bytes());
    params[32..36].copy_from_slice(&(kv_scales_offset as u32).to_le_bytes());
    params[36..40].copy_from_slice(&shape.theta_base.to_le_bytes());
    for slot in 0..MAX_QSA_BATCHED_DECODE_LANES {
        let l = lanes.get(slot).copied().unwrap_or(lanes[0]);
        let base = 40 + slot * 12;
        params[base..base + 4].copy_from_slice(&(l.row_offset as u32).to_le_bytes());
        params[base + 4..base + 8].copy_from_slice(&(l.rows as u32).to_le_bytes());
        params[base + 8..base + 12].copy_from_slice(&(l.old_len as u32).to_le_bytes());
    }
    params[88..92].copy_from_slice(&u32::from(idx_bf16).to_le_bytes());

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
    encoder.set_bytes(22, &params);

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
    let mut params = [0u8; 88];
    params[0..4].copy_from_slice(&(num_lanes as u32).to_le_bytes());
    params[4..8].copy_from_slice(&(conv_dim as u32).to_le_bytes());
    params[8..12].copy_from_slice(&(z_cols as u32).to_le_bytes());
    params[12..16].copy_from_slice(&(v_heads as u32).to_le_bytes());
    params[16..20].copy_from_slice(&(k_heads as u32).to_le_bytes());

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
    params[20..24].copy_from_slice(&cur_slot_mask.to_le_bytes());
    for slot in 0..MAX_GDN_BATCHED_DECODE_LANES {
        let l = lanes.get(slot).copied().unwrap_or(lanes[0]);
        let pack =
            (l.row_offset as u32) | ((l.tokens as u32) << 16) | ((l.pending_tokens as u32) << 24);
        let p_off = 24 + slot * 4;
        let c_off = 56 + slot * 4;
        params[p_off..p_off + 4].copy_from_slice(&pack.to_le_bytes());
        params[c_off..c_off + 4].copy_from_slice(&(l.cap_rows as u32).to_le_bytes());
    }

    encoder.bind(0, qzba_bf16);
    encoder.bind(1, conv_weight_bf16);
    encoder.bind(2, a_log);
    encoder.bind(3, dt_bias);
    for slot in 0..MAX_GDN_BATCHED_DECODE_LANES {
        let l = lanes.get(slot).copied().unwrap_or(lanes[0]);
        encoder.bind(4 + slot, l.conv_state);
        encoder.bind(12 + slot, l.pending_slab);
    }
    encoder.set_bytes(20, &params);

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
    let mut params = [0u8; 88];
    params[0..4].copy_from_slice(&(num_lanes as u32).to_le_bytes());
    params[4..8].copy_from_slice(&(conv_dim as u32).to_le_bytes());
    params[8..12].copy_from_slice(&0u32.to_le_bytes());
    params[12..16].copy_from_slice(&(v_heads as u32).to_le_bytes());
    params[16..20].copy_from_slice(&(k_heads as u32).to_le_bytes());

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
    params[20..24].copy_from_slice(&cur_slot_mask.to_le_bytes());
    for slot in 0..MAX_GDN_BATCHED_DECODE_LANES {
        let l = lanes.get(slot).copied().unwrap_or(lanes[0]);
        let pack =
            (l.row_offset as u32) | ((l.tokens as u32) << 16) | ((l.pending_tokens as u32) << 24);
        let p_off = 24 + slot * 4;
        let c_off = 56 + slot * 4;
        params[p_off..p_off + 4].copy_from_slice(&pack.to_le_bytes());
        params[c_off..c_off + 4].copy_from_slice(&(l.cap_rows as u32).to_le_bytes());
    }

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
    encoder.set_bytes(22, &params);

    let conv_groups = (conv_dim / 4).div_ceil(128);
    let gate_groups = v_heads.div_ceil(128);
    encoder.dispatch_threadgroups(
        GDN_DEFERRED_PREP_F32_BATCHED8_KERNEL,
        conv_groups + gate_groups,
        num_lanes,
        128,
    )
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

    let mut params = [0u8; 48];
    params[0..4].copy_from_slice(&(lane.row_offset as u32).to_le_bytes());
    params[4..8].copy_from_slice(&(lane.tokens as u32).to_le_bytes());
    params[8..12].copy_from_slice(&(lane.pending_tokens as u32).to_le_bytes());
    params[12..16].copy_from_slice(&(lane.cap_rows as u32).to_le_bytes());
    params[16..20].copy_from_slice(&(lane.cur_slot as u32).to_le_bytes());
    params[20..24].copy_from_slice(&(conv_dim as u32).to_le_bytes());
    params[24..28].copy_from_slice(&(z_cols as u32).to_le_bytes());
    params[28..32].copy_from_slice(&(v_heads as u32).to_le_bytes());
    params[32..36].copy_from_slice(&(k_heads as u32).to_le_bytes());

    encoder.bind(0, qzba_bf16);
    encoder.bind(1, conv_weight_bf16);
    encoder.bind(2, a_log);
    encoder.bind(3, dt_bias);
    encoder.bind(4, lane.conv_state);
    encoder.bind(5, lane.pending_slab);
    encoder.bind(6, conv_idx);
    encoder.set_bytes(7, &params);

    let conv_groups = (conv_dim / 4).div_ceil(128);
    let gate_groups = v_heads.div_ceil(128);
    encoder.dispatch_threadgroups(
        GDN_DEFERRED_PREP_TREE_BF16_KERNEL,
        conv_groups + gate_groups,
        1,
        128,
    )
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
    let num_lanes = lanes.len();
    if num_lanes == 0
        || num_lanes > MAX_GDN_BATCHED_DECODE_LANES
        || value_heads == 0
        || value_dim == 0
        || key_dim == 0
        || key_dim > 256
        || key_heads == 0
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

    let mut params = [0u8; 96];
    params[0..4].copy_from_slice(&(num_lanes as u32).to_le_bytes());
    params[4..8].copy_from_slice(&(value_heads as u32).to_le_bytes());
    params[8..12].copy_from_slice(&(value_dim as u32).to_le_bytes());
    params[12..16].copy_from_slice(&(key_dim as u32).to_le_bytes());
    params[16..20].copy_from_slice(&(key_heads as u32).to_le_bytes());
    params[20..24].copy_from_slice(&(key_total as u32).to_le_bytes());
    params[24..28].copy_from_slice(&cur_slot_mask.to_le_bytes());
    params[28..32].copy_from_slice(&0u32.to_le_bytes());
    for slot in 0..MAX_GDN_BATCHED_DECODE_LANES {
        let l = lanes.get(slot).copied().unwrap_or(lanes[0]);
        let pack =
            (l.row_offset as u32) | ((l.tokens as u32) << 16) | ((l.pending_tokens as u32) << 24);
        let p_off = 32 + slot * 4;
        let c_off = 64 + slot * 4;
        params[p_off..p_off + 4].copy_from_slice(&pack.to_le_bytes());
        params[c_off..c_off + 4].copy_from_slice(&(l.cap_rows as u32).to_le_bytes());
    }

    encoder.bind(0, out);
    for slot in 0..MAX_GDN_BATCHED_DECODE_LANES {
        let l = lanes.get(slot).copied().unwrap_or(lanes[0]);
        encoder.bind(1 + slot, l.recurrent_state);
        encoder.bind(9 + slot, l.pending_slab);
    }
    encoder.set_bytes(17, &params);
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

    let mut params = [0u8; 88];
    params[0..4].copy_from_slice(&(num_lanes as u32).to_le_bytes());
    params[4..8].copy_from_slice(&(conv_dim as u32).to_le_bytes());
    params[8..12].copy_from_slice(&tree_lane_mask.to_le_bytes());
    params[12..16].copy_from_slice(&(v_heads as u32).to_le_bytes());
    params[16..20].copy_from_slice(&(k_heads as u32).to_le_bytes());
    params[20..24].copy_from_slice(&cur_slot_mask.to_le_bytes());
    for slot in 0..MAX_GDN_BATCHED_DECODE_LANES {
        let entry = lanes.get(slot).copied().unwrap_or(lanes[0]);
        let l = entry.lane;
        let pack =
            (l.row_offset as u32) | ((l.tokens as u32) << 16) | ((l.pending_tokens as u32) << 24);
        let p_off = 24 + slot * 4;
        let c_off = 56 + slot * 4;
        params[p_off..p_off + 4].copy_from_slice(&pack.to_le_bytes());
        params[c_off..c_off + 4].copy_from_slice(&(l.cap_rows as u32).to_le_bytes());
    }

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
    encoder.set_bytes(30, &params);

    let conv_groups = (conv_dim / 4).div_ceil(128);
    let gate_groups = v_heads.div_ceil(128);
    encoder.dispatch_threadgroups(
        GDN_DEFERRED_PREP_TREE_F32_BATCHED8_KERNEL,
        conv_groups + gate_groups,
        num_lanes,
        128,
    )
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
    let num_lanes = lanes.len();
    if num_lanes == 0
        || num_lanes > MAX_GDN_BATCHED_DECODE_LANES
        || value_heads == 0
        || value_dim == 0
        || !value_dim.is_multiple_of(32)
        || key_dim != 128
        || key_heads == 0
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

    let mut params = [0u8; 96];
    params[0..4].copy_from_slice(&(num_lanes as u32).to_le_bytes());
    params[4..8].copy_from_slice(&(value_heads as u32).to_le_bytes());
    params[8..12].copy_from_slice(&(value_dim as u32).to_le_bytes());
    params[12..16].copy_from_slice(&(key_dim as u32).to_le_bytes());
    params[16..20].copy_from_slice(&(key_heads as u32).to_le_bytes());
    params[20..24].copy_from_slice(&(key_total as u32).to_le_bytes());
    params[24..28].copy_from_slice(&cur_slot_mask.to_le_bytes());
    params[28..32].copy_from_slice(&tree_lane_mask.to_le_bytes());
    for slot in 0..MAX_GDN_BATCHED_DECODE_LANES {
        let entry = lanes.get(slot).copied().unwrap_or(lanes[0]);
        let l = entry.lane;
        let pack =
            (l.row_offset as u32) | ((l.tokens as u32) << 16) | ((l.pending_tokens as u32) << 24);
        let p_off = 32 + slot * 4;
        let c_off = 64 + slot * 4;
        params[p_off..p_off + 4].copy_from_slice(&pack.to_le_bytes());
        params[c_off..c_off + 4].copy_from_slice(&(l.cap_rows as u32).to_le_bytes());
    }

    encoder.bind(0, out);
    for slot in 0..MAX_GDN_BATCHED_DECODE_LANES {
        let entry = lanes.get(slot).copied().unwrap_or(lanes[0]);
        encoder.bind(1 + slot, entry.lane.recurrent_state);
        encoder.bind(9 + slot, entry.lane.pending_slab);
        encoder.bind(17 + slot, entry.parents.unwrap_or(entry.lane.pending_slab));
    }
    encoder.set_bytes(25, &params);
    encoder.dispatch_threadgroups_3d(
        GDN_STEP_TREE_WY_DEFERRED_BATCHED8_KERNEL,
        value_heads,
        value_dim / 32,
        num_lanes,
        160,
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
    let mut params = [0u8; 24];
    params[0..4].copy_from_slice(&(shape.tokens as u32).to_le_bytes());
    params[4..8].copy_from_slice(&(shape.num_streams as u32).to_le_bytes());
    params[8..12].copy_from_slice(&(shape.hidden_size as u32).to_le_bytes());
    params[12..16].copy_from_slice(&(storage_rows as u32).to_le_bytes());
    params[16..20].copy_from_slice(&inv_streams.to_le_bytes());
    params[20..24].copy_from_slice(&1u32.to_le_bytes());
    encoder.bind(0, normed);
    encoder.bind(1, up_gate_bf16);
    encoder.bind(2, mixed_out);
    encoder.bind(3, mixed_half);
    encoder.bind(4, mixed_scales);
    encoder.set_bytes(5, &params);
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
    pub const BYTES: usize = 80;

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
        dst.extend_from_slice(&self.token_offset.to_le_bytes());
        dst.extend_from_slice(&self.out_row_offset.to_le_bytes());
        dst.extend_from_slice(&self.token_count.to_le_bytes());
        dst.extend_from_slice(&0u32.to_le_bytes());
        for &tok in &self.prior_tokens {
            dst.extend_from_slice(&tok.to_le_bytes());
        }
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
    pub const PARAMS_BYTES: usize = 608;

    fn validate_and_serialize(
        &self,
        lane_count: usize,
    ) -> Result<[u8; Self::PARAMS_BYTES], GpuError> {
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
        let mut out = [0u8; Self::PARAMS_BYTES];
        let mut off = 0usize;
        let mut push = |bytes: &[u8]| {
            out[off..off + bytes.len()].copy_from_slice(bytes);
            off += bytes.len();
        };
        push(&(lane_count as u32).to_le_bytes());
        push(&(self.ngram_size as u32).to_le_bytes());
        push(&(self.heads_per_ngram as u32).to_le_bytes());
        push(&(self.ngram_heads as u32).to_le_bytes());
        push(&flags.to_le_bytes());
        push(&0u32.to_le_bytes());
        push(&self.eos_token_id.to_le_bytes());
        for i in 0..NGRAM_HASH_MAX_SIZE {
            push(
                &self
                    .layer_multipliers
                    .get(i)
                    .copied()
                    .unwrap_or(0)
                    .to_le_bytes(),
            );
        }
        for i in 0..NGRAM_HASH_MAX_HEADS {
            push(
                &self
                    .head_vocab_sizes
                    .get(i)
                    .copied()
                    .unwrap_or(1)
                    .to_le_bytes(),
            );
        }
        for i in 0..NGRAM_HASH_MAX_HEADS {
            push(&self.head_offsets.get(i).copied().unwrap_or(0).to_le_bytes());
        }
        debug_assert_eq!(off, Self::PARAMS_BYTES);
        Ok(out)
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
    let params = shape.validate_and_serialize(lanes.len())?;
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
    encoder.set_inline_bytes(5, &params);
    encoder.dispatch_threadgroups(
        NGRAM_HASH_SPLITMIX64_U32_KERNEL,
        max_lane_tokens.div_ceil(SIMDGROUP_WIDTH),
        lanes.len(),
        SIMDGROUP_WIDTH,
    )
}

/// Scale/bias element dtype for 2-buffer SoA raw `Q4G64` row-cache slabs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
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
    let mut params = [0u8; 16];
    params[0..4].copy_from_slice(&(shape.num_lookups as u32).to_le_bytes());
    params[4..8].copy_from_slice(&(shape.row_width as u32).to_le_bytes());
    params[8..12].copy_from_slice(&(shape.allocated_slots as u32).to_le_bytes());
    params[12..16].copy_from_slice(&flags.to_le_bytes());

    encoder.bind(0, slot_ids);
    encoder.bind(1, slab_packed);
    encoder.bind(2, slab_meta);
    encoder.bind(3, out_f32);
    encoder.set_bytes(4, &params);
    encoder.dispatch_threadgroups(
        ROW_CACHE_GATHER_Q4G64_F32_KERNEL,
        shape.num_lookups,
        1,
        SIMDGROUP_WIDTH,
    )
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
    let mut qpack_params = [0u8; 20];
    qpack_params[0..4].copy_from_slice(&(shape.tokens as u32).to_le_bytes());
    qpack_params[4..8].copy_from_slice(&(shape.num_q_heads as u32).to_le_bytes());
    qpack_params[8..12].copy_from_slice(&(shape.num_kv_heads as u32).to_le_bytes());
    qpack_params[12..16].copy_from_slice(&(shape.head_dim as u32).to_le_bytes());
    qpack_params[16..20].copy_from_slice(&(q_groups as u32).to_le_bytes());
    encoder.bind(0, q);
    encoder.bind_at(1, partial, q_bf16_off);
    encoder.set_bytes(2, &qpack_params);
    encoder.dispatch_threadgroups(
        BLOCK_SPARSE_Q_BF16_R8_KERNEL,
        kv_groups,
        num_tiles,
        BLOCK_SPARSE_TENSOR_R8_TG_THREADS,
    )?;

    // 2. Union top-k prefix blocks + speculative tree tail blocks per 8-row tile.
    let mut list_params = [0u8; 24];
    list_params[0..4].copy_from_slice(&(shape.tokens as u32).to_le_bytes());
    list_params[4..8].copy_from_slice(&(shape.topk_blocks as u32).to_le_bytes());
    list_params[8..12].copy_from_slice(&(shape.block_size as u32).to_le_bytes());
    list_params[12..16].copy_from_slice(&(shape.cache_len as u32).to_le_bytes());
    list_params[16..20].copy_from_slice(&(list_stride as u32).to_le_bytes());
    list_params[20..24].copy_from_slice(&tree_base_plus1.to_le_bytes());
    encoder.bind(0, block_indices);
    encoder.bind(1, query_ends);
    encoder.bind_at(2, partial, lists_off);
    encoder.bind_at(3, partial, counts_off);
    encoder.set_bytes(4, &list_params);
    encoder.dispatch_threadgroups(
        BLOCK_SPARSE_TILE_LIST_R8_KERNEL,
        num_tiles,
        1,
        BLOCK_SPARSE_TENSOR_R8_TG_THREADS,
    )?;

    // 3. Execute `execution_simdgroups<8>` `64 x 32 x 256` tree-masked sparse GQA.
    let dst_buf = if splits == 1 { out } else { partial };
    let mut r8_params = [0u8; 64];
    r8_params[0..4].copy_from_slice(&(shape.tokens as u32).to_le_bytes());
    r8_params[4..8].copy_from_slice(&(shape.num_q_heads as u32).to_le_bytes());
    r8_params[8..12].copy_from_slice(&(shape.num_kv_heads as u32).to_le_bytes());
    r8_params[12..16].copy_from_slice(&(shape.head_dim as u32).to_le_bytes());
    r8_params[16..20].copy_from_slice(&(shape.block_size as u32).to_le_bytes());
    r8_params[20..24].copy_from_slice(&(shape.cache_len as u32).to_le_bytes());
    r8_params[24..28].copy_from_slice(&(shape.kv_row_bytes as u32).to_le_bytes());
    r8_params[28..32].copy_from_slice(&(shape.kv_scales_offset as u32).to_le_bytes());
    r8_params[32..36].copy_from_slice(&(splits as u32).to_le_bytes());
    r8_params[36..40].copy_from_slice(&(q_groups as u32).to_le_bytes());
    r8_params[40..44].copy_from_slice(&(list_stride as u32).to_le_bytes());
    r8_params[44..48].copy_from_slice(&shape.scale.to_le_bytes());
    r8_params[48..52].copy_from_slice(&(tree_base as u32).to_le_bytes());
    r8_params[52..56].copy_from_slice(&(anc_mask_offset as u32).to_le_bytes());

    encoder.bind_at(0, partial, q_bf16_off);
    encoder.bind(1, k_cache);
    encoder.bind(2, v_cache);
    encoder.bind_at(3, partial, lists_off);
    encoder.bind_at(4, partial, counts_off);
    encoder.bind(5, query_ends);
    encoder.bind(6, dst_buf);
    encoder.bind(7, meta);
    encoder.set_bytes(8, &r8_params);
    encoder.bind(9, anc_masks_buf);
    encoder.dispatch_threadgroups(
        kernel,
        splits * kv_groups,
        num_tiles,
        BLOCK_SPARSE_TENSOR_R8_TG_THREADS,
    )?;

    if splits > 1 {
        let mut combine_params = [0u8; 16];
        combine_params[0..4].copy_from_slice(&(shape.tokens as u32).to_le_bytes());
        combine_params[4..8].copy_from_slice(&(shape.num_q_heads as u32).to_le_bytes());
        combine_params[8..12].copy_from_slice(&(shape.head_dim as u32).to_le_bytes());
        combine_params[12..16].copy_from_slice(&(splits as u32).to_le_bytes());
        encoder.bind(0, partial);
        encoder.bind(1, meta);
        encoder.bind(2, out);
        encoder.set_bytes(3, &combine_params);
        encoder.dispatch_threadgroups(
            BLOCK_SPARSE_GQA_SPLIT_COMBINE_KERNEL,
            shape.num_q_heads,
            shape.tokens,
            SIMDGROUP_WIDTH,
        )?;
    }
    Ok(())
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

    let base_bytes = shape.to_bytes(splits, blocks_per_split);
    let mut params = [0u8; 48 + 16];
    params[0..48].copy_from_slice(&base_bytes);
    params[48..52].copy_from_slice(&(tree_base as u32).to_le_bytes());
    params[52..56].copy_from_slice(&(anc_mask_offset as u32).to_le_bytes());

    let dst_buf = if splits == 1 { out } else { partial };
    encoder.bind(0, q);
    encoder.bind(1, k_cache);
    encoder.bind(2, v_cache);
    encoder.bind(3, block_indices);
    encoder.bind(4, query_ends);
    encoder.bind(5, dst_buf);
    encoder.bind(6, meta);
    encoder.set_bytes(7, &params);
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
        };
        encoder.dispatch_threadgroups(
            kernel,
            shape.num_q_heads,
            shape.tokens * splits,
            BLOCK_SPARSE_TG_THREADS,
        )?;
    }

    if splits > 1 {
        let mut cparams = [0u8; 16];
        cparams[0..4].copy_from_slice(&(shape.tokens as u32).to_le_bytes());
        cparams[4..8].copy_from_slice(&(shape.num_q_heads as u32).to_le_bytes());
        cparams[8..12].copy_from_slice(&(shape.head_dim as u32).to_le_bytes());
        cparams[12..16].copy_from_slice(&(splits as u32).to_le_bytes());
        encoder.bind(0, partial);
        encoder.bind(1, meta);
        encoder.bind(2, out);
        encoder.set_bytes(3, &cparams);
        encoder.dispatch_threadgroups(
            BLOCK_SPARSE_GQA_SPLIT_COMBINE_KERNEL,
            shape.num_q_heads,
            shape.tokens,
            SIMDGROUP_WIDTH,
        )?;
    }

    Ok(())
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

    let mut params = [0u8; 32];
    params[0..4].copy_from_slice(&(shape.src_offset as u32).to_le_bytes());
    params[4..8].copy_from_slice(&(shape.tokens as u32).to_le_bytes());
    params[8..12].copy_from_slice(&(shape.old_seq_len as u32).to_le_bytes());
    params[12..16].copy_from_slice(&(shape.ple_kernel_size as u32).to_le_bytes());
    params[16..20].copy_from_slice(&(shape.ple_dilation as u32).to_le_bytes());
    params[20..24].copy_from_slice(&(shape.ple_state_len as u32).to_le_bytes());

    encoder.bind(0, src_parents);
    encoder.bind(1, src_depths);
    encoder.bind(2, dst_parents);
    encoder.bind(3, dst_positions);
    encoder.bind(4, dst_gdn_conv_idx);
    encoder.bind(5, dst_ple_conv_idx);
    encoder.set_bytes(6, &params);
    encoder.dispatch_threadgroups(TREE_VERIFY_PREP_GPU_KERNEL, 1, 1, SIMDGROUP_WIDTH)
}
