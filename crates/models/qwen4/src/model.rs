#![forbid(unsafe_code)]

//! Metal GPU runtime for `Qwen4-35B-A3B` (`qwen4_moe` / `qwen4_moe_text`).
//!
//! Composes the crate's 4-stream gated hyper-connections (`hc`), lazy
//! mmap-backed Layer-1 Per-Layer N-gram Embeddings (`ple`), Gated DeltaNet
//! (`linear_attention`), Qwen Sparse Attention (`qsa`), 256-expert top-k MoE
//! plus sigmoid-gated shared expert, and optional 27-layer ViT vision encoder
//! (`vision`) into a single Metal runtime with prefix-cache snapshots and
//! multi-lane batched decode.

use std::cell::RefCell;
use std::fmt;
use std::mem::size_of;
use std::path::Path;
use std::sync::{Arc, Mutex};

use metal::kv_pool::{
    KvFormat, PagedArenaBuffer, PagedArenaLease, PagedArenaPool, PagedArenaPoolStats,
    DEFAULT_PAGED_ARENA_PAGE_TOKENS,
};
use metal::metallib::{MOE_GROUPED_KERNEL_FUNCTIONS, MOE_SPLIT_GROUPED_KERNELS};
use metal::nn::gated_hc::{
    block_sparse_split_meta_bytes, block_sparse_split_partial_bytes,
    block_sparse_tree_r8_batched8_workspace_layout, encode_bf16_router_shared_gate_f16x_into,
    encode_block_indexer_q_f32_mrope_bf16_batched8, encode_block_indexer_score_bf16_batched8,
    encode_block_indexer_topk_batched8, encode_block_sparse_gqa_tree_buf_tensor_r8_batched8,
    encode_capture_compact_tree_rows_batched8, encode_gdn_compact_tree_pending_batched30,
    encode_gdn_decode_deferred_f32_batched8_into, encode_gdn_decode_prep_bf16_batched8_f32,
    encode_gdn_decode_prep_f32, encode_gdn_decode_tree_wy_deferred_f32_batched8_into,
    encode_gdn_deferred_prep_bf16_batched8, encode_gdn_deferred_prep_f32_batched8,
    encode_gdn_deferred_prep_tree_bf16, encode_gdn_deferred_prep_tree_f32_batched8,
    encode_gdn_norm_sigmoid_f32, encode_gdn_norm_sigmoid_to_f16_into,
    encode_gdn_step_batched8_r1_f32, encode_gdn_step_deferred_batched8,
    encode_gdn_step_tree_wy_deferred_batched8, encode_grouped_rmsnorm, encode_hc_inject_scale_add,
    encode_ngram_hash_splitmix64_u32, encode_qsa_compact_tree_kv,
    encode_qsa_compact_tree_kv_batched10, encode_qsa_decode_prep_bf16_batched4_with_idx_format,
    encode_qsa_multirow_prep_bf16_batched4_with_idx_format,
    encode_qsa_multirow_prep_int8_batched4_with_idx_format, encode_row_cache_gather_affine_g64_f32,
    encode_scalar_sigmoid_gate_add, encode_tree_verify_prep_gpu, gdn_deferred_slab_bytes,
    select_block_sparse_tree_r8_batched8_splits, BlockIndexerQPrepLane, BlockIndexerScoreBf16Lane,
    BlockIndexerTopkLane, BlockSparseTreeBufR8Batched8Config, BlockSparseTreeBufR8Lane,
    CaptureCompactTreeLane, GdnCompactTreeSlabArg, GdnDecodeDeferredLaneArg,
    GdnDecodeDeferredTreeLaneArg, GdnDecodePrepShape, GdnDecodeWarpSchedule, GdnDeferredLaneArg,
    GdnDeferredTreeLaneArg, GroupedRmsNormShape, HcGatedMixShape, NgramHashLaneDesc,
    NgramHashShape, QsaCompactTreeKvLayerArg, QsaDecodePrepShape, QsaMultirowLaneArg,
    RowCacheGatherAffineG64Shape, TreeVerifyPrepShape, BF16_ROUTER_SHARED_GATE_F16X_KERNEL,
    BLOCK_INDEXER_Q_F32_MROPE_BF16_BATCHED8_KERNEL, BLOCK_INDEXER_Q_F32_RMSNORM_MROPE_BF16_KERNEL,
    BLOCK_INDEXER_Q_RMSNORM_MROPE_BF16_KERNEL, BLOCK_INDEXER_SCORE_BF16_BATCHED8_KERNEL,
    BLOCK_INDEXER_SCORE_BF16_KERNEL, BLOCK_INDEXER_TOPK_BATCHED8_KERNEL,
    BLOCK_POOL_RMSNORM_MROPE_BF16_KERNEL,
    BLOCK_SPARSE_GQA_TREE_BUF_TENSOR_HD256_BF16_R8_BATCHED8_KERNEL,
    BLOCK_SPARSE_GQA_TREE_BUF_TENSOR_HD256_INT8_R8_BATCHED8_KERNEL,
    CAPTURE_COMPACT_TREE_ROWS_BATCHED8_KERNEL, GDN_COMPACT_TREE_PENDING_BATCHED30_KERNEL,
    GDN_DECODE_DEFERRED_F32_BATCHED8_SG16_KERNEL, GDN_DECODE_DEFERRED_F32_BATCHED8_SG8_KERNEL,
    GDN_DECODE_TREE_WY_DEFERRED_F32_BATCHED8_SG16_KERNEL,
    GDN_DECODE_TREE_WY_DEFERRED_F32_BATCHED8_SG8_KERNEL, GDN_DEFERRED_PREP_BF16_BATCHED8_KERNEL,
    GDN_DEFERRED_PREP_F32_BATCHED8_KERNEL, GDN_DEFERRED_PREP_TREE_BF16_KERNEL,
    GDN_DEFERRED_PREP_TREE_F32_BATCHED8_KERNEL, GDN_NORM_SIGMOID_TO_F16_KERNEL,
    GDN_STEP_DEFERRED_BATCHED8_KERNEL, GDN_STEP_TREE_WY_DEFERRED_BATCHED8_KERNEL,
    MAX_GDN_BATCHED_DECODE_LANES, MAX_GDN_COMPACT_BATCHED_SLABS, MAX_QSA_BATCHED_DECODE_LANES,
    MAX_QSA_BATCHED_VERIFY_LANES, MAX_QSA_COMPACT_BATCHED_LAYERS, NGRAM_HASH_SPLITMIX64_U32_KERNEL,
    QSA_COMPACT_TREE_KV_BATCHED10_KERNEL, QSA_MULTIROW_PREP_BF16_BATCHED4_KERNEL,
    QSA_MULTIROW_PREP_INT8_BATCHED4_KERNEL, ROW_CACHE_GATHER_AFFINE_G64_F32_KERNEL,
    ROW_CACHE_GATHER_Q4G64_F32_KERNEL,
};
use metal::nn::host_step::{HostStepGpuMode, DEFAULT_HOST_STEP_AWAKE_SPIN_ITERS};
use metal::nn::linear_dispatch::{required_moe_kernels, MoeWeightFormat};
use metal::nn::loop_ops::{
    encode_bf16_matmul_f32_mma, encode_bf16_matmul_row_f32, encode_copy_f32, encode_moe_route_topk,
    required_loop_ops_kernels, MoeActivationKind, MoeExpertWeights, MoeGroupedWorkspace,
    MoeScoringKind, BF16_MATMUL_F32_MMA_KERNEL, COPY_F32_KERNEL, COPY_VEC4_F32_KERNEL,
    MAX_MOE_INDIRECT_GEMV_TOKENS, MOE_ROUTE_TOPK_E512_F32_KERNEL,
};
use metal::nn::moe::{
    can_piggyback_moe_shared_q4_r1, encode_copy_bf16_unpadded,
    encode_moe_bucketed_gemm_tensor_w4a8_w13_with_epilogue,
    encode_moe_bucketed_gemm_w13_with_epilogue, encode_moe_indirect_gemv_w13_with_epilogue,
    encode_moe_route_and_bucketed_gemm_tensor_w13_with_x_half_act_epilogue,
    encode_moe_route_and_indirect_gemv_w13_with_epilogue,
    encode_moe_route_and_indirect_gemv_w13_with_sigmoid_gated_shared_deferred_combine,
    encode_moe_route_and_only_m16_gemm_tensor_w13_with_x_half_act_chained_epilogue,
    encode_moe_route_and_only_m16_gemm_tensor_w13_with_x_half_act_concurrent_chained,
    encode_moe_route_and_tiled_r8_indirect_gemv_w13_with_epilogue,
    encode_q6_matmul_gate_up_swiglu_sg_tensor_sk8_m16_to_f16_into,
    encode_q6_matmul_tensor_f16_fast_typed,
    encode_q8_matmul_gate_up_swiglu_sg_tensor_sk8_m16_to_f16_into,
    encode_q8_matmul_tensor_f16_fast_typed, moe_chained_r8_counters_bytes, MoeCombineEpilogue,
    MoeSharedQ4Weights, MoeW13Weights, COPY_BF16_VEC4_KERNEL, EXTRA_SMALL_M_KERNELS,
    MOE_SPLIT_Q5_P4_KERNELS, Q6_MATMUL_GATE_UP_SWIGLU_SG_TENSOR_SK8_M16_TO_F16_KERNEL,
    Q8_MATMUL_GATE_UP_SWIGLU_SG_TENSOR_SK8_M16_TO_F16_KERNEL,
};
use metal::nn::quant_tensor::{
    bf16_planar_sibling_m16_schedule_and_kernel, encode_bf16_planar_gate_up_swiglu_gated_f16a_into,
    encode_bf16_planar_gemv_r1_f32, encode_bf16_planar_matmul_f16a_m16_typed,
    encode_bf16_planar_sibling_gemv_r1_f32, encode_bf16_to_i8_g64_typed,
    encode_planar_gate_up_swiglu_bf16a_typed, encode_planar_siblings_bf16a_typed,
    encode_planar_siblings_f16a_m16_typed, encode_q6_planar_matmul_f16a_m16_typed,
    encode_q6_planar_matmul_tensor_w6a8_typed, encode_q8_planar_matmul_f16a_m16_typed,
    encode_q8_planar_matmul_tensor_w8a8_typed, PlanarAffineWeight, PlanarM16Schedule,
    PlanarSiblingLeg, PlanarSiblingWeight,
    BF16_PLANAR_GATE_UP_SWIGLU_GATED_TENSOR_F16A_SK8_M16_TO_F16_KERNEL,
    BF16_PLANAR_GATE_UP_SWIGLU_GATED_TENSOR_F16A_SK8_R32_TO_F16_KERNEL,
    BF16_PLANAR_GEMV_R1_F32_KERNEL, BF16_PLANAR_MATMUL_TENSOR_F16A_SK4_M16_KERNEL,
    BF16_PLANAR_MATMUL_TENSOR_F16A_SK4_R32_KERNEL, BF16_PLANAR_MATMUL_TENSOR_F16A_SK4_R8_KERNEL,
    BF16_PLANAR_MATMUL_TENSOR_F16A_SK8_M16_KERNEL, BF16_PLANAR_MATMUL_TENSOR_F16A_SK8_R32_KERNEL,
    BF16_PLANAR_MATMUL_TENSOR_F16A_SK8_R8_KERNEL, BF16_PLANAR_SIBLING_GEMV_R1_F32_KERNEL,
    PLANAR_GATE_UP_SWIGLU_TENSOR_BF16A_BF16_M64_KERNEL,
    PLANAR_SIBLING_MATMUL_TENSOR_BF16A_BF16_M64_KERNEL,
    PLANAR_SIBLING_MATMUL_TENSOR_BF16A_M64_KERNEL,
    PLANAR_SIBLING_MATMUL_TENSOR_F16A_SK4_M16_KERNEL,
    PLANAR_SIBLING_MATMUL_TENSOR_F16A_SK4_R32_KERNEL,
    PLANAR_SIBLING_MATMUL_TENSOR_F16A_SK4_R8_KERNEL, PLANAR_W8A8_TENSOR_KERNELS,
    Q6_PLANAR_MATMUL_TENSOR_F16A_SK4_M16_KERNEL, Q6_PLANAR_MATMUL_TENSOR_F16A_SK8_R8_KERNEL,
    Q8_PLANAR_MATMUL_TENSOR_F16A_SK8_R8_KERNEL,
};
use metal::nn::relpos_prefill::{MoeTensorPrefillScratch, MOE_TENSOR_KERNELS};
use metal::nn::state_codec::{
    encode_state_codec_dequantize_i8_b32, encode_state_codec_f32_to_bf16,
    encode_state_codec_quantize_i8_b32, state_codec_i8_b32_layer_bytes,
    state_codec_i8_b32_scales_offset, StateCodecShape, STATE_CODEC_BLOCK, STATE_CODEC_KERNELS,
};
use metal::nn::{
    build_interleaved_mrope_selector,
    encode_bf16_f16a_matmul_gate_up_swiglu_gated_tensor_sk8_m16_to_f16_into,
    encode_bf16_f16a_matmul_tensor_f16, encode_bf16_matmul_row_pair, encode_bf16_matmul_row_quad,
    encode_bf16_matmul_row_triple, encode_conv1d_silu, encode_conv1d_silu_deferred,
    encode_conv1d_silu_tree_deferred, encode_embed_gather, encode_f32_to_f16_g64_into,
    encode_f32_to_f16_into, encode_f32_to_i8_g64_into, encode_gdn_bf16_strided_prep_norm_zskip,
    encode_gdn_compact_tree_pending, encode_gdn_gather_rows_f32,
    encode_gdn_norm_sigmoid_to_bf16_into, encode_gdn_norm_sigmoid_to_f16_g64_zstrided,
    encode_gdn_norm_sigmoid_to_i8_g64_zstrided, encode_gdn_step, encode_gdn_step_deferred,
    encode_gdn_step_tree_deferred, encode_gdn_wy_prefill, encode_gdn_wy_tensor_prefill_ext,
    encode_linear_typed, encode_mrope_k, encode_mrope_q, encode_mul_sigmoid_to_bf16_into,
    encode_mul_sigmoid_to_f16, encode_mul_sigmoid_to_f16_g64, encode_mul_sigmoid_to_i8_g64,
    encode_normalize_qk_warp_any_rows, encode_q4_decode_g64_f32,
    encode_q4_decode_g64_gate_up_swiglu_f32, encode_q4_gemv_mxu, encode_q4_matmul_w4a16_mxu,
    encode_q4_matmul_w4a16_mxu_gate_up_swiglu_f16, encode_q4_matmul_w4a8_mxu,
    encode_q8_matmul_pair, encode_q8_matmul_quad, encode_q8_matmul_triple,
    encode_qgate_split_qknorm_any_rows_f32, encode_split4_bf16_to_f32,
    encode_swiglu_concat_bf16_gated_to_f16_g64, encode_swiglu_concat_bf16_to_f16_g64,
    encode_swiglu_concat_bf16_to_i8_g64, gdn_wy_workspace_bytes, q4_tensor_padded_rows,
    required_embed_kernels, required_linear_kernels, supports_gdn_wy_tensor_prefill,
    w4a8_codes_bytes, w4a8_scales_bytes, ActivationFormat, Buffer, Device, EmbedWeight,
    EmbedWeightFormat, Encoder, F32Act, GdnDeferredShape, GdnStepShape, GdnTreeDeferredShape,
    GpuError, HardwareTier, HostBufferMutView, HostBufferView, HostStepError, HostStepRunner,
    LinearInput, LinearParams, LinearScratch, LinearWeight, MropeError, MropeShape, MxuEpilogue,
    MxuF16G64Act, MxuQ4Weight, MxuSchedule, OutputFormat, RawBf16Act, RawF16Act, W4A8Int8Act,
    WeightFormat, BF16_F16A_GATE_UP_SWIGLU_GATED_TENSOR_SK8_M16_TO_F16_KERNEL,
    BF16_F16A_TENSOR_M64_KERNEL, BF16_F16A_TENSOR_SK4_M16_KERNEL,
    BF16_F16A_TENSOR_SK4_N32_M16_KERNEL, BF16_F16A_TENSOR_SK4_R8_KERNEL,
    BF16_F16A_TENSOR_SK8_N32_M16_KERNEL, BF16_F16A_TENSOR_SK8_R8_KERNEL, BF16_ROW_KERNELS,
    CONV1D_SILU_DEFERRED_KERNEL, CONV1D_SILU_TREE_DEFERRED_KERNEL, GDN_COMPACT_TREE_PENDING_KERNEL,
    GDN_GATHER_ROWS_F32_KERNEL, GDN_NORM_SIGMOID_TO_BF16_KERNEL, GDN_STEP_DEFERRED_KERNEL,
    GDN_STEP_TREE_DEFERRED_KERNEL, GDN_STEP_TREE_DEFERRED_W16_KERNEL,
    GDN_STEP_TREE_WY_DEFERRED_W16_KERNEL, GDN_WY_KERNELS, HC_INJECT_SCALE_ADD_RMSNORM_BF16_KERNEL,
    MROPE_THETA, MUL_SIGMOID_TO_BF16_KERNEL, MUL_SIGMOID_TO_F16_KERNEL,
    MUL_SIGMOID_TO_I8_G64_KERNEL, MXU_OUT_BLOCK, Q4_DECODE_G64_KERNELS, Q8_MULTI_PROJ_KERNELS,
    QUANT_TENSOR_KERNELS,
};

use crate::config::{
    OutputGateType, Qwen4Config, Qwen4LayerType, Qwen4TextConfig, QUANT_GROUP_128, QUANT_GROUP_64,
};
use crate::hc::{
    as_bf16_projection, as_planar_bf16, as_planar_sibling_weight, as_q4g64_slices,
    as_q8_projection, buffer_from_f32, encode_hc_inject_and_rmsnorm,
    encode_hc_inject_and_rmsnorm_ext, encode_hc_inject_bf16_rows,
    encode_hc_mix_prefill_with_options, encode_hc_mix_with_options, encode_repack_q4_slices_to_mxu,
    f32_to_le_bytes, one_centered_norm_weights, read_buffer_f32, repack_linear_to_mxu_in_place,
    required_hc_kernels, HcError, HcGpuScratch, HcGpuWeights, HcNormF16Target, StagedAct,
};
use crate::ple::{
    encode_ple_residual_gpu, encode_ple_residual_gpu_segmented, encode_ple_residual_tree_gpu,
    PackedPleTable, PleError, PleGpuScratch, PleGpuSlab, PleGpuWeights, PleHashSpec, PleHeadLookup,
    PlePrefetchTicket, PleReadaheadTicket, PleRowCache, PleState, DEFAULT_PLE_CACHE_ROWS,
};
use crate::qsa::{
    encode_qsa_attention_direct_gpu, encode_qsa_attention_tree_buf_direct_gpu,
    encode_qsa_attention_tree_direct_gpu, encode_qsa_indexer_score_bf16_gpu,
    encode_qsa_indexer_score_f32q_bf16_gpu, encode_qsa_indexer_score_gpu,
    encode_qsa_indexer_score_prenormed_f32q_bf16_gpu, encode_qsa_indexer_score_prenormed_gpu,
    encode_qsa_pool_blocks_bf16_gpu, encode_qsa_pool_blocks_gpu, encode_qsa_topk_gpu_with_limit,
    required_qsa_kernels, QsaError, QsaIndexerBf16State, QsaIndexerConfig, QsaIndexerState,
    QSA_BF16_STATE_MAGIC, QSA_STATE_MAGIC,
};
use crate::vision::{
    required_vision_kernels, Qwen4VisionError, Qwen4VisionScratchArena, Qwen4VisionTower,
    VisionGrid,
};
use crate::weights::{
    bf16_to_f32, cast_metadata_to_bf16, dequantize_affine_row_f32,
    expand_g128_metadata_to_g64_bf16, f32_to_bf16_rne, Dtype, GpuAffineWeight, GpuLinearWeight,
    HcSlotKind, LinearFormat, LoadedLinearBytes, MoeExpertLayout, PlanarRepackBatch,
    PlanarRepackBudget, PleMmapTable, QuantBits, Qwen4UploadContext, Qwen4WeightError,
    Qwen4Weights, StackedLinearSpec, SCALE_BUFFER_ALIGNMENT, WEIGHT_BUFFER_ALIGNMENT,
};

// ---------------------------------------------------------------------------
// Kernel manifest constants
// ---------------------------------------------------------------------------

const CONV1D_SILU_KERNEL: &str = "conv1d_silu";
const CONV1D_SILU_PREFILL_KERNEL: &str = "conv1d_silu_prefill";
const CONV1D_STATE_UPDATE_KERNEL: &str = "conv1d_state_update";
const GDN_GATES_KERNEL: &str = "gdn_gates";
const NORMALIZE_QK_KERNEL: &str = "normalize_qk";
const GDN_STEP_KERNEL: &str = "gdn_step";
const GDN_NORM_GATE_KERNEL: &str = "gdn_norm_gate";
const SPLIT_QGATE_KERNEL: &str = "split_qgate";
const MUL_SIGMOID_KERNEL: &str = "mul_sigmoid";
const SWIGLU_MUL_KERNEL: &str = "swiglu_mul";

const Q4_AUX_KERNELS: &[&str] = &[
    CONV1D_SILU_KERNEL,
    CONV1D_SILU_DEFERRED_KERNEL,
    CONV1D_SILU_PREFILL_KERNEL,
    CONV1D_STATE_UPDATE_KERNEL,
    GDN_GATES_KERNEL,
    NORMALIZE_QK_KERNEL,
    GDN_STEP_KERNEL,
    GDN_STEP_DEFERRED_KERNEL,
    GDN_NORM_GATE_KERNEL,
    SPLIT_QGATE_KERNEL,
    MUL_SIGMOID_KERNEL,
    MUL_SIGMOID_TO_I8_G64_KERNEL,
    SWIGLU_MUL_KERNEL,
    COPY_F32_KERNEL,
    COPY_VEC4_F32_KERNEL,
    COPY_BF16_VEC4_KERNEL,
    MOE_ROUTE_TOPK_E512_F32_KERNEL,
];

const SNAPSHOT_MAGIC: [u8; 4] = *b"Q4CK";
const SNAPSHOT_VERSION: u32 = 1;
const INITIAL_SCRATCH_TOKENS: usize = 64;
const INITIAL_LOGIT_ROWS: usize = 16;

// ---------------------------------------------------------------------------
// Errors & public configuration types
// ---------------------------------------------------------------------------

/// Errors returned by [`Qwen4Model`], [`Qwen4Session`], and [`Qwen4SessionSnapshot`].
#[derive(Debug)]
pub enum Qwen4ModelError {
    Weight(Qwen4WeightError),
    Hc(HcError),
    Ple(PleError),
    Qsa(QsaError),
    Vision(Qwen4VisionError),
    Gpu(GpuError),
    Mrope(MropeError),
    InvalidShape {
        context: &'static str,
        detail: String,
    },
    InvalidSession(String),
    InvalidSnapshot(String),
}

impl fmt::Display for Qwen4ModelError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Weight(e) => write!(f, "qwen4 weight error: {e}"),
            Self::Hc(e) => write!(f, "qwen4 hc error: {e}"),
            Self::Ple(e) => write!(f, "qwen4 ple error: {e}"),
            Self::Qsa(e) => write!(f, "qwen4 qsa error: {e}"),
            Self::Vision(e) => write!(f, "qwen4 vision error: {e}"),
            Self::Gpu(e) => write!(f, "qwen4 gpu error: {e}"),
            Self::Mrope(e) => write!(f, "qwen4 mrope error: {e}"),
            Self::InvalidShape { context, detail } => {
                write!(f, "qwen4 invalid shape in {context}: {detail}")
            }
            Self::InvalidSession(msg) => write!(f, "qwen4 session error: {msg}"),
            Self::InvalidSnapshot(msg) => write!(f, "qwen4 snapshot error: {msg}"),
        }
    }
}

impl std::error::Error for Qwen4ModelError {}

impl From<Qwen4WeightError> for Qwen4ModelError {
    fn from(err: Qwen4WeightError) -> Self {
        Self::Weight(err)
    }
}

impl From<HcError> for Qwen4ModelError {
    fn from(err: HcError) -> Self {
        Self::Hc(err)
    }
}

impl From<PleError> for Qwen4ModelError {
    fn from(err: PleError) -> Self {
        Self::Ple(err)
    }
}

impl From<QsaError> for Qwen4ModelError {
    fn from(err: QsaError) -> Self {
        Self::Qsa(err)
    }
}

impl From<Qwen4VisionError> for Qwen4ModelError {
    fn from(err: Qwen4VisionError) -> Self {
        Self::Vision(err)
    }
}

impl From<GpuError> for Qwen4ModelError {
    fn from(err: GpuError) -> Self {
        Self::Gpu(err)
    }
}

impl From<HostStepError> for Qwen4ModelError {
    fn from(err: HostStepError) -> Self {
        Self::Gpu(GpuError::from(err))
    }
}

impl From<MropeError> for Qwen4ModelError {
    fn from(err: MropeError) -> Self {
        Self::Mrope(err)
    }
}

/// Runtime options controlling KV storage precision, prefill activation format,
/// host PLE LRU sizing, and vision tower loading.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Qwen4RuntimeOptions {
    pub kv_format: KvFormat,
    pub activation_format: ActivationFormat,
    pub ple_cache_rows: usize,
    pub load_vision: bool,
    pub disable_async_schedule: bool,
    /// When `true`, keep `self.lm_head` in native row-major `Bf16` / `AffineG64`
    /// storage (skipping Apple10 MXU and planar load-time repacking) so decision
    /// heads can gather lexical option rows via [`Qwen4Model::encode_lm_head_gather`]
    /// without running full-vocabulary `lm_head` matmuls or duplicating zero-copy shards.
    pub skip_lm_head_repack: bool,
    pub extra_kernels: &'static [&'static str],
}

impl Default for Qwen4RuntimeOptions {
    fn default() -> Self {
        Self {
            kv_format: KvFormat::Bf16,
            activation_format: ActivationFormat::Bf16,
            ple_cache_rows: DEFAULT_PLE_CACHE_ROWS,
            load_vision: true,
            disable_async_schedule: false,
            skip_lm_head_repack: false,
            extra_kernels: &[],
        }
    }
}

impl Qwen4RuntimeOptions {
    pub const fn with_kv_format(mut self, kv_format: KvFormat) -> Self {
        self.kv_format = kv_format;
        self
    }

    pub const fn with_activation_format(mut self, activation_format: ActivationFormat) -> Self {
        self.activation_format = activation_format;
        self
    }

    pub const fn with_ple_cache_rows(mut self, ple_cache_rows: usize) -> Self {
        self.ple_cache_rows = ple_cache_rows;
        self
    }

    pub const fn with_load_vision(mut self, load_vision: bool) -> Self {
        self.load_vision = load_vision;
        self
    }

    pub const fn with_disable_async_schedule(mut self, disable_async_schedule: bool) -> Self {
        self.disable_async_schedule = disable_async_schedule;
        self
    }

    pub const fn with_skip_lm_head_repack(mut self, skip_lm_head_repack: bool) -> Self {
        self.skip_lm_head_repack = skip_lm_head_repack;
        self
    }

    pub const fn with_extra_kernels(mut self, extra_kernels: &'static [&'static str]) -> Self {
        self.extra_kernels = extra_kernels;
        self
    }
}

/// Borrowed target `lm_head` weight descriptor exposed for speculative drafters.
#[derive(Clone, Copy)]
pub enum Qwen4VocabHead<'a> {
    Linear(LinearWeight<'a>),
    MxuQ4(&'a MxuQ4Weight),
}

/// Borrowed target embedding + `lm_head` descriptors exposed for speculative drafters.
#[derive(Clone, Copy)]
pub struct Qwen4VocabularyParts<'a> {
    pub device: &'a Device,
    pub vocab_size: usize,
    pub head_vocab_size: usize,
    pub hidden_size: usize,
    pub embed: EmbedWeight<'a>,
    pub head: Qwen4VocabHead<'a>,
    pub linear_scratch: LinearScratch<'a>,
    pub is_direct_q4_head: bool,
}

/// Speculative draft-tree topology (`W <= 16` nodes, canonical `parents[t] < t`)
/// for [`Qwen4SpecLaneInput`].
#[derive(Debug, Clone, Copy)]
pub struct Qwen4SpecTreeSpec<'a> {
    pub parents: &'a [i32],
    pub ancestor_masks: &'a [u32],
    /// `[tokens * 4]` GDN conv1d gather indices (`DraftTree::conv_indices(4)`).
    pub conv_indices: &'a [i32],
}

/// One lane's multi-token candidate batch for [`Qwen4Model::forward_speculative_lanes_with`].
pub struct Qwen4SpecLaneInput<'a> {
    pub session: &'a mut Qwen4Session,
    pub token_ids: &'a [u32],
    pub positions: Option<&'a [[i32; 3]]>,
    pub tree: Option<Qwen4SpecTreeSpec<'a>>,
}

/// Per-lane input for [`Qwen4Model::forward_speculative_lanes_1sync_with`] where
/// verify token IDs are produced directly on GPU (e.g. by `draft_select_tree_gpu`)
/// and read without a host readback before target verification.
pub struct Qwen4Spec1SyncLane<'a> {
    pub session: &'a mut Qwen4Session,
    /// Pre-budgeted verification width `W_i` (`1..=16`) for this lane.
    pub width: usize,
    /// Element offset of this lane's tokens inside `gpu_tokens_u32` (e.g. `lane_idx * 16`).
    pub token_offset: usize,
}

/// GPU-resident speculative tree buffers produced by `draft_select_tree_gpu`
/// for `1-sync` tree verification inside [`Qwen4Model::forward_speculative_lanes_1sync_tree_with`].
#[derive(Clone, Copy)]
pub struct Qwen4GpuTreeBuffers<'a> {
    pub parents_i32: &'a Buffer,
    pub depths_u32: &'a Buffer,
    pub anc_masks_u32: &'a Buffer,
}

/// Resident memory breakdown for [`Qwen4Model`].
///
/// `ple_disk_bytes` is tracked separately and excluded from [`Self::gpu_total`]
/// so offloaded mmap PLE tables never inflate UMA GPU auto-context budgeting.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Qwen4ResidentBytes {
    pub gpu_weight_bytes: u64,
    pub scratch_bytes: u64,
    pub ple_disk_bytes: u64,
}

impl Qwen4ResidentBytes {
    /// Total GPU-resident bytes (weights + reusable scratch), excluding PLE disk bytes.
    pub const fn gpu_total(&self) -> u64 {
        self.gpu_weight_bytes.saturating_add(self.scratch_bytes)
    }
}

/// Optional visual token embedding injection for multimodal prefill.
///
/// Each entry `token_indices[i]` names the token position inside `input_ids`
/// whose gathered embedding is replaced by `embeddings[i * hidden..(i + 1) * hidden]`.
#[derive(Debug, Clone, Copy)]
pub struct VisionInjection<'a> {
    pub token_indices: &'a [usize],
    pub embeddings: &'a [f32],
}

/// Contiguous run of GPU-resident merged visual token embeddings (`[rows, hidden_size]` FP32)
/// copied directly into `embed_out[dst_token_offset .. dst_token_offset + rows]` on GPU.
#[derive(Debug, Clone, Copy)]
pub struct GpuVisionSpan<'a> {
    /// GPU buffer holding `[total_merged_rows, hidden_size]` FP32 visual features
    /// (e.g. from [`Qwen4VisionTower::encode_patches_to_buffer_with_arena`] or `VisualEngineCache`).
    pub features: &'a Buffer,
    /// Starting row index inside `features` (`0`-based).
    pub feature_row_offset: usize,
    /// Starting token index inside the current prefill chunk (`0..chunk_tokens.len()`).
    pub dst_token_offset: usize,
    /// Number of contiguous `<|image_pad|>` rows in this span (`>= 1`).
    pub rows: usize,
}

/// Multimodal visual embedding source for Qwen4 prefill calls.
#[derive(Debug, Clone, Copy)]
pub enum Qwen4VisionInput<'a> {
    /// Host FP32 slice injection (existing compatibility path).
    Host(VisionInjection<'a>),
    /// Zero-copy GPU-resident visual feature spans (used by `ClefEngine` + `VisualEngineCache`).
    GpuSpans(&'a [GpuVisionSpan<'a>]),
}

/// Maximum recommended prefill chunk size (`2048` tokens) matching Qwen4's
/// `QWEN4_KV_CHUNK_TOKENS` and `indexer_budget` physical boundaries.
pub const QWEN4_PREFILL_CHUNK_TOKENS: usize = 2048;

/// Return the deduplicated list of Metal kernels required by [`Qwen4Model`].
pub fn required_qwen4_kernels(
    tier: HardwareTier,
    include_vision: bool,
    include_w4a8: bool,
) -> Vec<&'static str> {
    let mut out = Vec::with_capacity(192);
    let mut push_unique = |name: &'static str| {
        if !out.contains(&name) {
            out.push(name);
        }
    };

    for k in required_linear_kernels(
        &[
            WeightFormat::Bf16,
            WeightFormat::Q4G64,
            WeightFormat::Q5G64,
            WeightFormat::Q6G64,
            WeightFormat::Q8G64,
        ],
        tier,
        include_w4a8,
    ) {
        push_unique(k);
    }
    for k in required_embed_kernels(&[
        EmbedWeightFormat::Bf16,
        EmbedWeightFormat::Q4G64,
        EmbedWeightFormat::Q5G64,
        EmbedWeightFormat::Q6G64,
        EmbedWeightFormat::Q8G64,
        EmbedWeightFormat::F32,
    ]) {
        push_unique(k);
    }
    for k in required_moe_kernels(
        &[
            MoeWeightFormat::Bf16,
            MoeWeightFormat::Q4G64,
            MoeWeightFormat::Q5G64,
            MoeWeightFormat::Q6G64,
            MoeWeightFormat::Q8G64,
        ],
        tier,
    ) {
        push_unique(k);
    }
    for k in required_loop_ops_kernels() {
        push_unique(k);
    }
    for k in required_hc_kernels() {
        push_unique(k);
    }
    for k in required_qsa_kernels() {
        push_unique(k);
    }
    for &k in Q4_AUX_KERNELS {
        push_unique(k);
    }
    for &k in Q4_DECODE_G64_KERNELS {
        push_unique(k);
    }
    for &k in GDN_WY_KERNELS {
        push_unique(k);
    }
    for k in [
        CONV1D_SILU_TREE_DEFERRED_KERNEL,
        GDN_STEP_TREE_DEFERRED_KERNEL,
        GDN_STEP_TREE_DEFERRED_W16_KERNEL,
        GDN_STEP_TREE_WY_DEFERRED_W16_KERNEL,
        GDN_COMPACT_TREE_PENDING_KERNEL,
        GDN_GATHER_ROWS_F32_KERNEL,
        NGRAM_HASH_SPLITMIX64_U32_KERNEL,
        ROW_CACHE_GATHER_Q4G64_F32_KERNEL,
        ROW_CACHE_GATHER_AFFINE_G64_F32_KERNEL,
        MUL_SIGMOID_TO_F16_KERNEL,
    ] {
        push_unique(k);
    }
    for &k in BF16_ROW_KERNELS {
        push_unique(k);
    }
    for &k in QUANT_TENSOR_KERNELS {
        push_unique(k);
    }
    for &k in Q8_MULTI_PROJ_KERNELS {
        push_unique(k);
    }
    for &k in STATE_CODEC_KERNELS {
        push_unique(k);
    }
    for &k in MOE_GROUPED_KERNEL_FUNCTIONS {
        push_unique(k);
    }
    for &k in MOE_SPLIT_GROUPED_KERNELS {
        push_unique(k);
    }
    for &k in MOE_SPLIT_Q5_P4_KERNELS {
        push_unique(k);
    }
    if tier == HardwareTier::TensorOps {
        for &k in MOE_TENSOR_KERNELS {
            push_unique(k);
        }
        for &k in EXTRA_SMALL_M_KERNELS {
            push_unique(k);
        }
        for &k in PLANAR_W8A8_TENSOR_KERNELS {
            push_unique(k);
        }
        for k in [
            BF16_F16A_TENSOR_SK4_R8_KERNEL,
            BF16_F16A_TENSOR_SK4_N32_M16_KERNEL,
            BF16_F16A_TENSOR_SK8_R8_KERNEL,
            BF16_F16A_TENSOR_SK8_N32_M16_KERNEL,
            BF16_F16A_GATE_UP_SWIGLU_GATED_TENSOR_SK8_M16_TO_F16_KERNEL,
        ] {
            push_unique(k);
        }
    }
    if include_vision {
        for k in required_vision_kernels(tier) {
            push_unique(k);
        }
    }
    out
}

// ---------------------------------------------------------------------------
// Internal GPU weight containers
// ---------------------------------------------------------------------------

struct LayerPleGpu {
    hash_spec: PleHashSpec,
    weights: PleGpuWeights,
    row_cache: Arc<Mutex<PleRowCache<PackedPleTable<PleMmapTable>>>>,
    gpu_slab: Option<PleGpuSlab>,
}

struct GdnGpuWeights {
    in_proj_qkv: GpuLinearWeight,
    in_proj_z: GpuLinearWeight,
    in_proj_a: GpuLinearWeight,
    in_proj_b: GpuLinearWeight,
    in_proj_qkv_planar: Option<PlanarAffineWeight>,
    in_proj_z_planar: Option<PlanarAffineWeight>,
    in_proj_a_planar: Option<PlanarAffineWeight>,
    in_proj_b_planar: Option<PlanarAffineWeight>,
    /// Optional concatenated `[in_proj_qkv, in_proj_z, in_proj_b, in_proj_a]` MXU weight.
    qzba_mxu: Option<MxuQ4Weight>,
    out_proj: GpuLinearWeight,
    out_proj_planar: Option<PlanarAffineWeight>,
    /// `[conv_dim, 4]` stored as packed BF16 (`ushort`) for `conv1d_silu`.
    conv1d_weight_bf16: Buffer,
    /// `[num_value_heads]` FP32.
    a_log: Buffer,
    /// `[num_value_heads]` FP32.
    dt_bias: Buffer,
    /// `[value_head_dim]` FP32 one-centered (for `gdn_norm_gate` / `gdn_norm_sigmoid`).
    norm_weight: Buffer,
    /// `[num_value_heads * value_head_dim]` FP32 one-centered (fallback for `grouped_rmsnorm`).
    norm_weight_tiled: Buffer,
}

struct QsaGpuWeights {
    q_proj: GpuLinearWeight,
    k_proj: GpuLinearWeight,
    v_proj: GpuLinearWeight,
    q_proj_planar: Option<PlanarAffineWeight>,
    k_proj_planar: Option<PlanarAffineWeight>,
    v_proj_planar: Option<PlanarAffineWeight>,
    /// Optional concatenated `[q_proj, k_proj, v_proj, index_k_proj]` MXU weight.
    qkv_idx_mxu: Option<MxuQ4Weight>,
    o_proj: GpuLinearWeight,
    o_proj_planar: Option<PlanarAffineWeight>,
    /// `[head_dim]` FP32 pre-shifted `1 + w` (for fused `qgate_split_qknorm_f32`).
    q_norm_one_centered: Buffer,
    /// `[head_dim]` FP32 pre-shifted `1 + w` (for fused `qgate_split_qknorm_f32`).
    k_norm_one_centered: Buffer,
    /// `[num_q_heads * head_dim]` FP32 pre-shifted `1 + w`.
    q_norm_tiled_one_centered: Buffer,
    /// `[num_kv_heads * head_dim]` FP32 pre-shifted `1 + w`.
    k_norm_tiled_one_centered: Buffer,
    indexer_cfg: QsaIndexerConfig,
    /// Zero-copy leading rows `[0 .. idx_q_heads * idx_hd]` of `index_qk_proj`.
    index_q_proj: GpuLinearWeight,
    /// Zero-copy trailing rows `[idx_q_heads * idx_hd .. (idx_q_heads + 1) * idx_hd]` of `index_qk_proj`.
    index_k_proj: GpuLinearWeight,
    index_q_proj_planar: Option<PlanarAffineWeight>,
    index_k_proj_planar: Option<PlanarAffineWeight>,
    /// `[idx_q_heads * idx_hd]` FP32 pre-shifted `1 + w`.
    index_q_norm_tiled_one_centered: Buffer,
    /// `[idx_hd]` FP32 pre-shifted `1 + w`.
    index_k_norm_one_centered: Buffer,
}

#[allow(clippy::large_enum_variant)]
enum LayerAttnGpuWeights {
    Gdn(GdnGpuWeights),
    Qsa(QsaGpuWeights),
}

enum StackedExpertsW13 {
    SplitBf16 {
        gate: Buffer,
        up: Buffer,
    },
    SplitAffine {
        bits: u32,
        gate_packed: Buffer,
        gate_scales: Buffer,
        gate_biases: Buffer,
        up_packed: Buffer,
        up_scales: Buffer,
        up_biases: Buffer,
    },
}

impl StackedExpertsW13 {
    fn as_moe_w13(&self) -> MoeW13Weights<'_> {
        match self {
            Self::SplitBf16 { gate, up } => MoeW13Weights::SplitBf16 { gate, up },
            Self::SplitAffine {
                bits,
                gate_packed,
                gate_scales,
                gate_biases,
                up_packed,
                up_scales,
                up_biases,
            } => MoeW13Weights::SplitAffine {
                bits: *bits,
                gate_packed,
                gate_scales,
                gate_biases,
                up_packed,
                up_scales,
                up_biases,
            },
        }
    }
}

enum StackedExpertsW2 {
    Bf16 {
        weight: Buffer,
    },
    Affine {
        bits: u32,
        packed: Buffer,
        scales: Buffer,
        biases: Buffer,
    },
}

impl StackedExpertsW2 {
    fn as_moe_w2(&self) -> MoeExpertWeights<'_> {
        match self {
            Self::Bf16 { weight } => MoeExpertWeights::Bf16 { weight },
            Self::Affine {
                bits,
                packed,
                scales,
                biases,
            } => MoeExpertWeights::Affine {
                bits: *bits,
                packed,
                scales,
                biases,
            },
        }
    }
}

struct MoeGpuWeights {
    router_gate: GpuLinearWeight,
    /// Fused `[num_experts + 1, hidden_size]` BF16 (`router_gate` + `shared_expert_gate`).
    router_and_shared_gate_bf16: Option<Buffer>,
    experts_w13: StackedExpertsW13,
    experts_w2: StackedExpertsW2,
    shared_gate_proj: GpuLinearWeight,
    shared_up_proj: GpuLinearWeight,
    shared_down_proj: GpuLinearWeight,
    shared_gate_proj_planar: Option<PlanarAffineWeight>,
    shared_up_proj_planar: Option<PlanarAffineWeight>,
    shared_down_proj_planar: Option<PlanarAffineWeight>,
    shared_gate_up_mxu: Option<MxuQ4Weight>,
    shared_down_mxu: Option<MxuQ4Weight>,
    shared_expert_gate: GpuLinearWeight,
}

struct DecoderLayerGpuWeights {
    ple: Option<LayerPleGpu>,
    attn_hc: HcGpuWeights,
    attn: LayerAttnGpuWeights,
    mlp_hc: HcGpuWeights,
    mlp: MoeGpuWeights,
}

// ---------------------------------------------------------------------------
// Reusable GPU scratch buffers
// ---------------------------------------------------------------------------

/// Independently growable QSA KV-length-dependent scratch buffers so growing
/// `max_qsa_cache_tokens` across `2K -> 64K+` never reallocates the ~32 token,
/// HC, MoE, and GDN scratch buffers in [`Qwen4GpuScratch`].
struct QsaCacheScratch {
    max_qsa_cache_tokens: usize,
    qsa_idx_pool_raw: Buffer,
    qsa_idx_pool_norm: Buffer,
    qsa_scores: Buffer,
}

impl QsaCacheScratch {
    fn allocate(
        device: &Device,
        cfg: &Qwen4TextConfig,
        max_tokens: usize,
        max_qsa_cache_tokens: usize,
    ) -> Result<Self, Qwen4ModelError> {
        let max_tokens = max_tokens.max(1);
        let max_qsa_cache_tokens = max_qsa_cache_tokens.max(cfg.indexer_compress_ratio);
        let max_qsa_blocks = max_qsa_cache_tokens
            .div_ceil(cfg.indexer_compress_ratio)
            .max(1);
        let idx_hd = cfg.indexer_head_dim;
        Ok(Self {
            max_qsa_cache_tokens,
            qsa_idx_pool_raw: device.buffer(max_qsa_blocks * idx_hd * size_of::<f32>())?,
            qsa_idx_pool_norm: device.buffer(max_qsa_blocks * idx_hd * size_of::<f32>())?,
            qsa_scores: device.buffer(max_tokens * max_qsa_blocks * size_of::<f32>())?,
        })
    }

    fn resident_bytes(&self) -> u64 {
        (self.qsa_idx_pool_raw.len() + self.qsa_idx_pool_norm.len() + self.qsa_scores.len()) as u64
    }
}

struct Qwen4GpuScratch {
    max_tokens: usize,
    max_logit_rows: usize,

    tokens_u32: Buffer,
    embed_out: Buffer,
    hc_zeros: Buffer,
    hc_ones: Buffer,
    hyper_a: Buffer,
    hyper_b: Buffer,
    mixed: Buffer,
    mixed_bf16: Buffer,
    inject_w: Buffer,
    attn_branch: Buffer,
    mlp_branch: Buffer,

    hc_scratch: HcGpuScratch,
    ple_scratch: Option<PleGpuScratch>,
    ple_emb_slots: Vec<Option<Buffer>>,
    ple_hashed_rows_buf: Vec<Option<Buffer>>,
    ple_slot_ids_buf: Vec<Option<Buffer>>,
    ple_host_bytes: Vec<u8>,

    // Shared linear staging
    linear_activation: Buffer,
    linear_row_sums: Buffer,
    w4a8_codes: Option<Buffer>,
    w4a8_scales: Option<Buffer>,

    // GDN scratch
    gdn_qzba_row1: Buffer,
    gdn_qzba_bf16: Buffer,
    gdn_wy_workspace: Buffer,
    gdn_qkv: Buffer,
    gdn_conv_out: Buffer,
    gdn_z: Buffer,
    gdn_a: Buffer,
    gdn_b: Buffer,
    gdn_g: Buffer,
    gdn_beta: Buffer,
    gdn_delta_out: Buffer,
    gdn_normed: Buffer,
    gdn_gated: Buffer,

    // QSA scratch
    qsa_qkv_idx_row1: Buffer,
    qsa_q_and_gate: Buffer,
    qsa_q_raw: Buffer,
    qsa_gate: Buffer,
    qsa_q_normed: Buffer,
    qsa_q_rot: Buffer,
    qsa_k_raw: Buffer,
    qsa_k_normed: Buffer,
    qsa_k_rot_tmp: Buffer,
    qsa_v_raw: Buffer,
    qsa_attn_out: Buffer,
    qsa_gated: Buffer,
    qsa_idx_q_raw: Buffer,
    qsa_idx_q_norm: Buffer,
    qsa_idx_q_rot: Buffer,
    qsa_idx_k_raw_tmp: Buffer,
    qsa_cache: QsaCacheScratch,
    qsa_block_indices: Buffer,
    qsa_tree_empty_blocks: Buffer,
    qsa_linear_anc_masks: Buffer,
    qsa_query_ends: Buffer,
    qsa_split_partial: Buffer,
    qsa_split_meta: Buffer,
    qsa_max_split_slots: usize,

    // MoE + shared expert scratch
    router_and_shared_row1: Buffer,
    router_logits: Buffer,
    moe_ws: MoeGroupedWorkspace,
    moe_tensor_scratch: Option<MoeTensorPrefillScratch>,
    moe_chained_counters: Option<Buffer>,
    shared_gate: Buffer,
    shared_up: Buffer,
    shared_act: Buffer,
    shared_act_scales: Buffer,
    shared_out: Buffer,
    shared_scalar_gate: Buffer,

    // Final logits scratch
    logits_out: Buffer,
}

impl Qwen4GpuScratch {
    fn allocate(
        device: &Device,
        cfg: &Qwen4TextConfig,
        max_tokens: usize,
        max_qsa_cache_tokens: usize,
        max_logit_rows: usize,
        enable_w4a8: bool,
    ) -> Result<Self, Qwen4ModelError> {
        let max_tokens = max_tokens.max(1);
        let max_logit_rows = max_logit_rows.max(1);
        let qsa_cache = QsaCacheScratch::allocate(device, cfg, max_tokens, max_qsa_cache_tokens)?;

        let h = cfg.hidden_size;
        let hc_count = cfg.hc_count;
        let hc_hidden = cfg.hc_hidden_size();
        let conv_dim = cfg.gdn_conv_dim().max(1);
        let val_dim = cfg.gdn_value_dim().max(1);
        let hk = cfg.linear_num_key_heads.max(1);
        let hv = cfg.linear_num_value_heads.max(1);
        let dk = cfg.linear_key_head_dim.max(1);
        let dv = cfg.linear_value_head_dim.max(1);
        let nq = cfg.num_attention_heads;
        let nkv = cfg.num_key_value_heads;
        let hd = cfg.head_dim;
        let q_dim = nq * hd;
        let kv_dim = nkv * hd;
        let idx_q_dim = cfg.indexer_num_heads * cfg.indexer_head_dim;
        let idx_hd = cfg.indexer_head_dim;
        let block_topk = (cfg.indexer_budget / cfg.indexer_compress_ratio.max(1)).max(1);
        // Sized for a full 40-core Apple10 `r8` multi-lane split-KV wave (`16` rows × `16` splits × `nq`).
        let qsa_max_split_slots = (256 * nq).max(max_tokens * nq);
        let shared_inter = cfg.shared_expert_intermediate_size;

        let max_k = h
            .max(hc_hidden)
            .max(val_dim)
            .max(q_dim)
            .max(shared_inter)
            .max(cfg.ple_embed_dim);
        let padded_rows = max_tokens.next_multiple_of(64);
        let padded_k = max_k.next_multiple_of(64);
        let groups = max_k.div_ceil(64).max(1);

        let mut hc_zeros = device.buffer(max_tokens * hc_hidden * size_of::<f32>())?;
        hc_zeros.zero();
        let hc_ones = buffer_from_f32(device, &vec![1.0f32; max_tokens * hc_count])?;

        let ple_scratch = if cfg.ple_layer_ids.is_empty() {
            None
        } else {
            Some(PleGpuScratch::new(
                device,
                max_tokens,
                hc_count,
                h,
                cfg.ple_embed_dim,
            )?)
        };
        let ple_slot_bytes = (max_tokens * cfg.ple_embed_dim * size_of::<f32>()).max(64);
        let ple_ngram_heads = cfg.ngram_heads().max(1);
        let ple_hash_bytes = (max_tokens * ple_ngram_heads * 2 * size_of::<u32>()).max(64);
        let ple_ids_bytes = (max_tokens * ple_ngram_heads * size_of::<u32>()).max(64);
        let mut ple_emb_slots = Vec::with_capacity(cfg.num_hidden_layers);
        let mut ple_hashed_rows_buf = Vec::with_capacity(cfg.num_hidden_layers);
        let mut ple_slot_ids_buf = Vec::with_capacity(cfg.num_hidden_layers);
        for layer_idx in 0..cfg.num_hidden_layers {
            if cfg.is_ple_layer(layer_idx) {
                ple_emb_slots.push(Some(device.buffer(ple_slot_bytes)?));
                ple_hashed_rows_buf.push(Some(device.buffer(ple_hash_bytes)?));
                ple_slot_ids_buf.push(Some(device.buffer(ple_ids_bytes)?));
            } else {
                ple_emb_slots.push(None);
                ple_hashed_rows_buf.push(None);
                ple_slot_ids_buf.push(None);
            }
        }
        let ple_host_bytes = if cfg.ple_layer_ids.is_empty() {
            Vec::new()
        } else {
            vec![0u8; max_tokens * cfg.ple_embed_dim * size_of::<f32>()]
        };

        let (w4a8_codes, w4a8_scales) = if enable_w4a8 {
            (
                Some(device.buffer(w4a8_codes_bytes(max_tokens, max_k).max(64))?),
                Some(device.buffer(w4a8_scales_bytes(max_tokens, max_k).max(64))?),
            )
        } else {
            (None, None)
        };

        let moe_ws = MoeGroupedWorkspace::allocate(
            device,
            max_tokens.max(2),
            cfg.num_experts,
            cfg.num_experts_per_tok,
            h,
            cfg.moe_intermediate_size,
        )?;
        let moe_tensor_scratch = if device.supports_moe_tensor_gemm() {
            Some(MoeTensorPrefillScratch::allocate_with_inter(
                device,
                max_tokens,
                cfg.num_experts_per_tok,
                h,
                cfg.moe_intermediate_size,
            )?)
        } else {
            None
        };
        let moe_chained_counters = if moe_tensor_scratch.is_some() {
            let max_live_tiles = cfg
                .num_experts
                .min(8usize.saturating_mul(cfg.num_experts_per_tok));
            moe_chained_r8_counters_bytes(max_live_tiles, h)
                .map(|bytes| {
                    let mut buf = device.buffer(bytes)?;
                    buf.zero();
                    Ok::<Buffer, GpuError>(buf)
                })
                .transpose()?
        } else {
            None
        };

        let wy_f32 = if cfg.linear_key_head_dim.is_multiple_of(16)
            && cfg.linear_value_head_dim.is_multiple_of(8)
        {
            gdn_wy_workspace_bytes(max_tokens, hv, dv, dk, hk, hk * dk).unwrap_or(0)
        } else {
            0
        };
        let num_wy_chunks = max_tokens.div_ceil(64).max(1);
        let wy_q = (num_wy_chunks * hk * 64 * 128 * size_of::<u16>()).next_multiple_of(256);
        let wy_qk = (num_wy_chunks * hv * 64 * 64 * size_of::<u16>()).next_multiple_of(256);
        let wy_g = (num_wy_chunks * hv * 64 * size_of::<f32>()).next_multiple_of(256);
        let wy_tensor_bytes = 3 * wy_q + 2 * wy_qk + wy_g;
        let gdn_wy_bytes = wy_f32.max(wy_tensor_bytes).max(256);
        let qzba_cols = conv_dim + val_dim + 2 * hv;
        let qsa_qkv_idx_cols = 2 * q_dim + 2 * kv_dim + idx_hd;
        let row_sums_bytes = (max_tokens * groups * size_of::<f32>())
            .max(w4a8_scales_bytes(max_tokens, padded_k))
            .max(64);
        let shared_inter_padded = shared_inter.next_multiple_of(64).max(64);
        let shared_act_bytes = (max_tokens * shared_inter * size_of::<f32>())
            .max(padded_rows * shared_inter_padded * size_of::<u16>())
            .max(64);
        let shared_act_scales_bytes = w4a8_scales_bytes(max_tokens, shared_inter_padded).max(64);

        Ok(Self {
            max_tokens,
            max_logit_rows,
            tokens_u32: device.buffer(max_tokens * size_of::<u32>())?,
            embed_out: device.buffer(max_tokens * h * size_of::<f32>())?,
            hc_zeros,
            hc_ones,
            hyper_a: device.buffer(max_tokens * hc_hidden * size_of::<f32>())?,
            hyper_b: device.buffer(max_tokens * hc_hidden * size_of::<f32>())?,
            mixed: device.buffer(max_tokens * h * size_of::<f32>())?,
            mixed_bf16: device.buffer(padded_rows * h * size_of::<u16>())?,
            inject_w: device.buffer(max_tokens * hc_count * size_of::<f32>())?,
            attn_branch: device.buffer(max_tokens * h * size_of::<f32>())?,
            mlp_branch: device.buffer(max_tokens * h * size_of::<f32>())?,
            hc_scratch: HcGpuScratch::new(device, max_tokens, hc_count, h, cfg.hc_lowrank)?,
            ple_scratch,
            ple_emb_slots,
            ple_hashed_rows_buf,
            ple_slot_ids_buf,
            ple_host_bytes,
            linear_activation: device.buffer(padded_rows * padded_k * size_of::<u16>())?,
            linear_row_sums: device.buffer(row_sums_bytes)?,
            w4a8_codes,
            w4a8_scales,
            gdn_qzba_row1: device.buffer((qzba_cols * size_of::<f32>()).max(64))?,
            gdn_qzba_bf16: device.buffer(
                (max_tokens * qzba_cols.max(qsa_qkv_idx_cols) * size_of::<u16>()).max(64),
            )?,
            gdn_wy_workspace: device.buffer(gdn_wy_bytes)?,
            gdn_qkv: device.buffer(max_tokens * conv_dim * size_of::<f32>())?,
            gdn_conv_out: device.buffer(max_tokens * conv_dim * size_of::<f32>())?,
            gdn_z: device.buffer(max_tokens * val_dim * size_of::<f32>())?,
            gdn_a: device.buffer(max_tokens * hv * size_of::<f32>())?,
            gdn_b: device.buffer(max_tokens * hv * size_of::<f32>())?,
            gdn_g: device.buffer(max_tokens * hv * size_of::<f32>())?,
            gdn_beta: device.buffer(max_tokens * hv * size_of::<f32>())?,
            gdn_delta_out: device.buffer(max_tokens * val_dim * size_of::<f32>())?,
            gdn_normed: device.buffer(max_tokens * val_dim * size_of::<f32>())?,
            gdn_gated: device.buffer(max_tokens * val_dim * size_of::<f32>())?,
            qsa_qkv_idx_row1: device.buffer((qsa_qkv_idx_cols * size_of::<f32>()).max(64))?,
            qsa_q_and_gate: device.buffer(max_tokens * 2 * q_dim * size_of::<f32>())?,
            qsa_q_raw: device.buffer(max_tokens * q_dim * size_of::<f32>())?,
            qsa_gate: device.buffer(max_tokens * q_dim * size_of::<f32>())?,
            qsa_q_normed: device.buffer(max_tokens * q_dim * size_of::<f32>())?,
            qsa_q_rot: device.buffer(max_tokens * q_dim * size_of::<f32>())?,
            qsa_k_raw: device.buffer(max_tokens * kv_dim * size_of::<f32>())?,
            qsa_k_normed: device.buffer(max_tokens * kv_dim * size_of::<f32>())?,
            qsa_k_rot_tmp: device.buffer(max_tokens * kv_dim * size_of::<f32>())?,
            qsa_v_raw: device.buffer(max_tokens * kv_dim * size_of::<f32>())?,
            qsa_attn_out: device.buffer(max_tokens * q_dim * size_of::<f32>())?,
            qsa_gated: device.buffer(max_tokens * q_dim * size_of::<f32>())?,
            qsa_idx_q_raw: device.buffer(max_tokens * idx_q_dim * size_of::<f32>())?,
            qsa_idx_q_norm: device.buffer(max_tokens * idx_q_dim * size_of::<f32>())?,
            qsa_idx_q_rot: device.buffer(max_tokens * idx_q_dim * size_of::<f32>())?,
            qsa_idx_k_raw_tmp: device.buffer(max_tokens * idx_hd * size_of::<f32>())?,
            qsa_cache,
            qsa_block_indices: device.buffer(max_tokens * block_topk * size_of::<i32>())?,
            qsa_tree_empty_blocks: {
                let mut b = device.buffer(16 * size_of::<i32>())?;
                b.write_range(0, &i32_slice_to_le_bytes(&[-1i32; 16]))?;
                b
            },
            qsa_linear_anc_masks: {
                let mut masks = [0u32; 16];
                for (r, slot) in masks.iter_mut().enumerate() {
                    *slot = (1u32 << (r + 1)) - 1;
                }
                let mut b = device.buffer(16 * size_of::<u32>())?;
                b.write_range(0, &u32_slice_to_le_bytes(&masks))?;
                b
            },
            qsa_query_ends: device.buffer(max_tokens * size_of::<i32>())?,
            qsa_split_partial: device
                .buffer(block_sparse_split_partial_bytes(qsa_max_split_slots, hd))?,
            qsa_split_meta: device.buffer(block_sparse_split_meta_bytes(qsa_max_split_slots))?,
            qsa_max_split_slots,
            router_and_shared_row1: device
                .buffer(((cfg.num_experts + 1) * size_of::<f32>()).max(64))?,
            router_logits: device.buffer(max_tokens * cfg.num_experts * size_of::<f32>())?,
            moe_ws,
            moe_tensor_scratch,
            moe_chained_counters,
            shared_gate: device.buffer(max_tokens * shared_inter * size_of::<f32>())?,
            shared_up: device.buffer(max_tokens * shared_inter * size_of::<f32>())?,
            shared_act: device.buffer(shared_act_bytes)?,
            shared_act_scales: device.buffer(shared_act_scales_bytes)?,
            shared_out: device.buffer(max_tokens * h * size_of::<f32>())?,
            shared_scalar_gate: device.buffer(max_tokens * size_of::<f32>())?,
            logits_out: device.buffer(max_logit_rows * cfg.vocab_size * size_of::<f32>())?,
        })
    }

    fn resident_bytes(&self) -> u64 {
        let mut total = 0u64;
        for b in [
            &self.tokens_u32,
            &self.embed_out,
            &self.hc_zeros,
            &self.hc_ones,
            &self.hyper_a,
            &self.hyper_b,
            &self.mixed,
            &self.mixed_bf16,
            &self.inject_w,
            &self.attn_branch,
            &self.mlp_branch,
            &self.hc_scratch.normed,
            &self.hc_scratch.down_raw,
            &self.hc_scratch.down_act,
            &self.hc_scratch.up_raw,
            &self.hc_scratch.inject_raw,
            &self.hc_scratch.linear_activation,
            &self.hc_scratch.linear_row_sums,
            &self.linear_activation,
            &self.linear_row_sums,
            &self.gdn_qzba_row1,
            &self.gdn_qzba_bf16,
            &self.gdn_wy_workspace,
            &self.gdn_qkv,
            &self.gdn_conv_out,
            &self.gdn_z,
            &self.gdn_a,
            &self.gdn_b,
            &self.gdn_g,
            &self.gdn_beta,
            &self.gdn_delta_out,
            &self.gdn_normed,
            &self.gdn_gated,
            &self.qsa_qkv_idx_row1,
            &self.qsa_q_and_gate,
            &self.qsa_q_raw,
            &self.qsa_gate,
            &self.qsa_q_normed,
            &self.qsa_q_rot,
            &self.qsa_k_raw,
            &self.qsa_k_normed,
            &self.qsa_k_rot_tmp,
            &self.qsa_v_raw,
            &self.qsa_attn_out,
            &self.qsa_gated,
            &self.qsa_idx_q_raw,
            &self.qsa_idx_q_norm,
            &self.qsa_idx_q_rot,
            &self.qsa_idx_k_raw_tmp,
            &self.qsa_cache.qsa_idx_pool_raw,
            &self.qsa_cache.qsa_idx_pool_norm,
            &self.qsa_cache.qsa_scores,
            &self.qsa_block_indices,
            &self.qsa_linear_anc_masks,
            &self.qsa_query_ends,
            &self.qsa_split_partial,
            &self.qsa_split_meta,
            &self.router_and_shared_row1,
            &self.router_logits,
            &self.shared_gate,
            &self.shared_up,
            &self.shared_act,
            &self.shared_act_scales,
            &self.shared_out,
            &self.shared_scalar_gate,
            &self.logits_out,
        ] {
            total = total.saturating_add(b.len() as u64);
        }
        if let Some(p) = &self.ple_scratch {
            for b in [
                &p.keys_raw,
                &p.keys_normed,
                &p.queries_normed,
                &p.values,
                &p.gated,
                &p.normed_conv,
                &p.linear_activation,
                &p.linear_row_sums,
            ] {
                total = total.saturating_add(b.len() as u64);
            }
        }
        for slot in self.ple_emb_slots.iter().flatten() {
            total = total.saturating_add(slot.len() as u64);
        }
        for slot in self.ple_hashed_rows_buf.iter().flatten() {
            total = total.saturating_add(slot.len() as u64);
        }
        for slot in self.ple_slot_ids_buf.iter().flatten() {
            total = total.saturating_add(slot.len() as u64);
        }
        if let Some(b) = &self.w4a8_codes {
            total = total.saturating_add(b.len() as u64);
        }
        if let Some(b) = &self.w4a8_scales {
            total = total.saturating_add(b.len() as u64);
        }
        if let Some(m) = &self.moe_tensor_scratch {
            for b in [
                &m.x_grouped_half,
                &m.inter_padded_half,
                &m.tiles_128,
                &m.indirect_args_128,
                &m.x_codes,
                &m.x_scales,
                &m.inter_codes,
                &m.inter_scales,
            ] {
                total = total.saturating_add(b.len() as u64);
            }
        }
        if let Some(b) = &self.moe_chained_counters {
            total = total.saturating_add(b.len() as u64);
        }
        total
    }
}

// ---------------------------------------------------------------------------
// Session state & prefix-cache snapshot
// ---------------------------------------------------------------------------

struct GdnDeferredBuffers {
    cap_rows: usize,
    slab: Buffer,
    qkv: [Buffer; 2],
    conv: [Buffer; 2],
    g: [Buffer; 2],
    beta: [Buffer; 2],
}

struct GdnSessionState {
    /// Contiguous double-buffered FP32 `conv_state` slab (`[slot 0 | slot 1]`),
    /// enabling race-free ping-pong reads/writes in single-dispatch GDN decode (`S7b`).
    conv_state_slab: Buffer,
    /// Per-slot views slicing `conv_state_slab` (`slot 0` and `slot 1`).
    conv_state_slots: [Buffer; 2],
    /// Active ping-pong slot (`0` or `1`) holding the committed `conv_state`.
    conv_slot: usize,
    conv_state_len: usize,
    conv_dim: usize,
    recurrent_state: Buffer,
    recurrent_elems: usize,
    pending: Option<GdnDeferredBuffers>,
}

impl GdnSessionState {
    fn new(
        device: &Device,
        conv_state_len: usize,
        conv_dim: usize,
        recurrent_elems: usize,
    ) -> Result<Self, Qwen4ModelError> {
        let slot_bytes = (conv_state_len * conv_dim * size_of::<f32>())
            .max(size_of::<f32>())
            .next_multiple_of(16);
        let mut conv_state_slab = device.buffer(2 * slot_bytes)?;
        conv_state_slab.zero();
        let slot0 = device.buffer_view(&conv_state_slab, 0, slot_bytes)?;
        let slot1 = device.buffer_view(&conv_state_slab, slot_bytes, slot_bytes)?;
        let mut recurrent_state = device.buffer(recurrent_elems.max(1) * size_of::<f32>())?;
        recurrent_state.zero();
        Ok(Self {
            conv_state_slab,
            conv_state_slots: [slot0, slot1],
            conv_slot: 0,
            conv_state_len,
            conv_dim,
            recurrent_state,
            recurrent_elems,
            pending: None,
        })
    }

    #[inline]
    fn active_conv_state(&self) -> &Buffer {
        &self.conv_state_slots[self.conv_slot & 1]
    }

    fn zero_conv_state(&mut self) {
        self.conv_state_slab.zero();
        self.conv_slot = 0;
    }

    fn write_conv_state_f32(&mut self, values: &[f32]) -> Result<(), GpuError> {
        self.conv_slot = 0;
        if !values.is_empty() {
            self.conv_state_slots[0].write_f32(values)?;
        }
        Ok(())
    }
}

/// Element precision of a QSA session's GPU block-indexer raw and pooled key buffers.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum QsaIndexerFormat {
    /// FP32 raw and pooled indexer keys (`4 B/elem`).
    Fp32,
    /// BF16 raw and pooled indexer keys (`2 B/elem`, Apple10+ Metal 4 fused BF16 indexer).
    Bf16,
}

impl QsaIndexerFormat {
    /// Byte width per scalar element in raw and pooled indexer key buffers.
    pub const fn elem_bytes(self) -> usize {
        match self {
            Self::Fp32 => size_of::<f32>(),
            Self::Bf16 => size_of::<u16>(),
        }
    }

    /// Short canonical label for prefix-cache layout tags and diagnostics.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Fp32 => "fp32",
            Self::Bf16 => "bf16",
        }
    }
}

impl fmt::Display for QsaIndexerFormat {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Serialized QSA block-indexer state stored inside [`QsaSnapshotEntry`].
#[derive(Debug, Clone, PartialEq)]
pub enum QsaIndexerSnapshotState {
    /// FP32 raw and pooled indexer keys (`4 B/elem`, codec magic `Q4QS`).
    Fp32(QsaIndexerState),
    /// BF16 raw and pooled indexer keys (`2 B/elem`, codec magic `Q4QB`).
    Bf16(QsaIndexerBf16State),
}

impl QsaIndexerSnapshotState {
    /// Element precision represented by this snapshot entry.
    pub const fn format(&self) -> QsaIndexerFormat {
        match self {
            Self::Fp32(_) => QsaIndexerFormat::Fp32,
            Self::Bf16(_) => QsaIndexerFormat::Bf16,
        }
    }

    /// Approximate host memory footprint in bytes.
    pub fn byte_size(&self) -> usize {
        match self {
            Self::Fp32(s) => {
                (s.raw_keys.len() + s.pooled_keys.len()) * size_of::<f32>() + s.positions.len() * 12
            }
            Self::Bf16(s) => {
                (s.raw_keys.len() + s.pooled_keys.len()) * size_of::<u16>() + s.positions.len() * 12
            }
        }
    }

    /// Serialize using the underlying FP32 (`Q4QS`) or BF16 (`Q4QB`) codec.
    pub fn to_bytes(&self) -> Vec<u8> {
        match self {
            Self::Fp32(s) => s.to_bytes(),
            Self::Bf16(s) => s.to_bytes(),
        }
    }

    /// Deserialize from either FP32 (`Q4QS`) or BF16 (`Q4QB`) encoded bytes.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, Qwen4ModelError> {
        if bytes.len() < 4 {
            return Err(Qwen4ModelError::InvalidSnapshot(
                "QSA indexer state payload too short".to_owned(),
            ));
        }
        if bytes[0..4] == QSA_STATE_MAGIC {
            Ok(Self::Fp32(QsaIndexerState::from_bytes(bytes)?))
        } else if bytes[0..4] == QSA_BF16_STATE_MAGIC {
            Ok(Self::Bf16(QsaIndexerBf16State::from_bytes(bytes)?))
        } else {
            Err(Qwen4ModelError::InvalidSnapshot(
                "unknown QSA indexer state magic".to_owned(),
            ))
        }
    }
}

struct QsaSessionState {
    k_cache: PagedArenaBuffer,
    v_cache: PagedArenaBuffer,
    kv_row_bytes: usize,
    indexer_format: QsaIndexerFormat,
    indexer_raw_keys: PagedArenaBuffer,
    indexer_pooled_keys: PagedArenaBuffer,
    indexer_head_dim: usize,
    indexer_compress_ratio: usize,
    indexer_complete_blocks: usize,
}

#[allow(clippy::large_enum_variant)]
enum LayerSessionState {
    Gdn(GdnSessionState),
    Qsa(QsaSessionState),
}

struct PleSpecBackup {
    cap_rows: usize,
    saved_token_context: Vec<i64>,
    step_tokens: Vec<u32>,
    saved_conv_state: Buffer,
    staged_normed_conv: Buffer,
    pending_rewind_keep: Option<usize>,
}

struct PleSessionState {
    token_context: Vec<i64>,
    conv_state: Buffer,
    conv_state_len: usize,
    channels: usize,
    eos_token_id: u32,
    spec_backup: Option<PleSpecBackup>,
}

/// Per-sequence GPU + host inference state for [`Qwen4Model`].
///
/// Holds GDN FP32 recurrent + conv1d states, paged demand-allocated QSA KV
/// cache (`KvFormat`) + compressed block indexer states, Layer-1 PLE token
/// context + dilated conv1d state, and 3D MRoPE position history.
pub struct Qwen4Session {
    device: Arc<Device>,
    max_context: usize,
    kv_lease: PagedArenaLease,
    kv_format: KvFormat,
    indexer_format: QsaIndexerFormat,
    seq_len: usize,
    compress_ratio: usize,
    positions: Vec<[i32; 3]>,
    positions_buf: PagedArenaBuffer,
    block_positions_buf: PagedArenaBuffer,
    layers: Vec<LayerSessionState>,
    ple_states: Vec<Option<PleSessionState>>,
    spec_gdn_pending_rows: usize,
    spec_gdn_active: usize,
    spec_inflight_rows: usize,
    spec_step_positions: Vec<[i32; 3]>,
    tree_meta: Option<SessionTreeMetaBuffers>,
    pending_tree_compaction: Option<PendingTreeCompaction>,
    /// Prefix-chained 128-bit identities for each complete `QWEN4_KV_CHUNK_TOKENS`
    /// chunk currently resident in this session's GPU QSA KV / pooled-indexer buffers.
    resident_chunk_ids: Vec<[u64; 2]>,
    /// Reusable per-session Metal staging buffer for zero-clone, in-graph INT8 GDN
    /// recurrent-state dequantization (`stage_chunked_i8_gdn_restore`).
    i8_gdn_restore_buf: Option<Buffer>,
    /// Pending `(layer_idx, staging_byte_offset, encoded_stride_bytes)` entries to
    /// dequantize on GPU at the start of the session's next Metal `Encoder`.
    pending_i8_gdn_restore: Vec<(usize, usize, usize)>,
}

#[derive(Debug, Clone, Copy)]
struct GdnCaptureSpan {
    layer_idx: usize,
    conv_elem_offset: usize,
    conv_elems: usize,
    rec_elem_offset: usize,
    rec_elems: usize,
    rec_i8_byte_offset: usize,
    rec_i8_bytes: usize,
    rec_i8_stride_bytes: usize,
}

#[derive(Debug, Clone, Copy)]
struct PleCaptureSpan {
    layer_idx: usize,
    conv_elem_offset: usize,
    conv_elems: usize,
    conv_state_len: usize,
    channels: usize,
}

#[derive(Debug, Clone, Copy)]
struct QsaLayerCaptureSpan {
    k_dst_offset: usize,
    k_src_offset: usize,
    k_bytes: usize,
    k_skew: usize,
    v_dst_offset: usize,
    v_src_offset: usize,
    v_bytes: usize,
    v_skew: usize,
    pooled_dst_offset: usize,
    pooled_src_offset: usize,
    pooled_bytes: usize,
    pooled_skew: usize,
    raw_dst_offset: usize,
    raw_src_offset: usize,
    raw_bytes: usize,
    raw_skew: usize,
    kv_row_bytes: usize,
    idx_row_bytes: usize,
    indexer_head_dim: usize,
}

#[derive(Debug, Clone)]
struct QsaCapturePlan {
    start_tok: usize,
    end_tok: usize,
    start_blk: usize,
    tail_raw_rows: usize,
    kv_format: KvFormat,
    indexer_format: QsaIndexerFormat,
    compress_ratio: usize,
    layers: Vec<QsaLayerCaptureSpan>,
}

/// Host-only metadata paired with a completed [`Qwen4GpuStateCapture`] so a
/// background worker thread can materialize a [`Qwen4ChunkedSnapshot`] without
/// accessing any live [`Qwen4Session`] buffers.
#[derive(Debug, Clone)]
pub struct Qwen4GpuCaptureHostMeta {
    pub seq_len: usize,
    pub kv_format: KvFormat,
    pub indexer_format: QsaIndexerFormat,
    pub num_layers: usize,
    pub compress_ratio: usize,
    pub positions: Vec<[i32; 3]>,
    pub ple_token_contexts: Vec<(usize, Vec<i64>)>,
    pub chunk_ids: Vec<[u64; 2]>,
    pub existing_full: Vec<([u64; 2], Arc<QsaKvChunk>)>,
}

/// One checkpoint captured inside a single unsplit prefill pass
/// ([`Qwen4Model::forward_prefill_with_checkpoints_graph`]).
///
/// Dense, MoE, HC, and QSA projections execute once across the full chunk;
/// only PLE dilated Conv1d and GDN recurrence segment at `row_end` boundaries
/// to snapshot exact intermediate recurrent states, and QSA KV/indexer ranges
/// `[start_tok .. kv_before + row_end)` are copied at the end of the pass.
pub struct Qwen4InLoopCheckpoint<'a> {
    /// Relative token count within the current prefill chunk (`1 <= row_end <= input_ids.len()`).
    pub row_end: usize,
    /// Target GPU capture slot (with `prepare_qsa_capture(device, session, start_tok, kv_before + row_end)`
    /// armed when QSA GPU capture is desired).
    pub capture: &'a Qwen4GpuStateCapture,
}

/// Reusable contiguous GPU staging buffer for single-graph prefix-checkpoint
/// state capture of all GDN recurrent/conv states, PLE dilated conv states,
/// and (when armed via [`Self::prepare_qsa_capture`]) un-snapshotted QSA KV +
/// indexer spans.
///
/// Encoding [`Qwen4Session::encode_gpu_state_capture`] inside the same Metal
/// `Encoder` as target prefill captures recurrent and QSA states directly on GPU
/// (optionally quantized directly to block-32 `int8` + `bf16` scales) without
/// extra command buffers or synchronous host readback stalls.
pub struct Qwen4GpuStateCapture {
    staging_buf: Buffer,
    total_elems: usize,
    gdn_i8_buf: Option<Buffer>,
    gdn_i8_total_bytes: usize,
    gdn_spans: Vec<GdnCaptureSpan>,
    ple_spans: Vec<PleCaptureSpan>,
    qsa_staging_buf: Option<Buffer>,
    qsa_plan: Option<QsaCapturePlan>,
}

impl fmt::Debug for Qwen4GpuStateCapture {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Qwen4GpuStateCapture")
            .field("total_elems", &self.total_elems)
            .field("gdn_i8_total_bytes", &self.gdn_i8_total_bytes)
            .field("gdn_layers", &self.gdn_spans.len())
            .field("ple_layers", &self.ple_spans.len())
            .field(
                "qsa_staging_bytes",
                &self.qsa_staging_buf.as_ref().map_or(0, Buffer::len),
            )
            .finish()
    }
}

impl Qwen4GpuStateCapture {
    /// Total FP32 elements staged per capture.
    pub const fn total_elems(&self) -> usize {
        self.total_elems
    }

    /// Whether GDN recurrent states are quantized directly to block-32 INT8 on GPU.
    pub const fn is_gdn_i8(&self) -> bool {
        self.gdn_i8_buf.is_some()
    }

    /// Whether a QSA GPU capture plan is currently armed on this capture slot.
    pub const fn has_qsa_capture(&self) -> bool {
        self.qsa_plan.is_some()
    }

    /// Clear any armed QSA capture plan without freeing the reusable staging buffer.
    pub fn clear_qsa_capture(&mut self) {
        self.qsa_plan = None;
    }

    /// Total bytes of the underlying GPU staging buffers.
    pub fn byte_len(&self) -> usize {
        self.staging_buf.len()
            + self.gdn_i8_buf.as_ref().map_or(0, Buffer::len)
            + self.qsa_staging_buf.as_ref().map_or(0, Buffer::len)
    }

    /// Prepare (and lazily allocate/grow) the contiguous `StorageModeShared`
    /// QSA staging buffer for capturing all QSA KV, pooled indexer, and raw
    /// indexer tail spans covering `[start_tok..end_tok)` inside the next
    /// [`Qwen4Session::encode_gpu_state_capture`] call.
    pub fn prepare_qsa_capture(
        &mut self,
        device: &Device,
        session: &Qwen4Session,
        start_tok: usize,
        end_tok: usize,
    ) -> Result<(), Qwen4ModelError> {
        if start_tok > end_tok
            || !start_tok.is_multiple_of(QWEN4_KV_CHUNK_TOKENS)
            || end_tok > session.max_context
        {
            return Err(Qwen4ModelError::InvalidSnapshot(format!(
                "invalid QSA GPU capture token span [{start_tok}..{end_tok}) for max_context {}",
                session.max_context
            )));
        }
        let compress_ratio = session.compress_ratio;
        let tok_count = end_tok - start_tok;
        let start_blk = start_tok / compress_ratio;
        let end_blk = end_tok / compress_ratio;
        let blk_count = end_blk.saturating_sub(start_blk);
        let tail_raw_start = end_blk * compress_ratio;
        let tail_raw_rows = end_tok.saturating_sub(tail_raw_start);

        let mut layers = Vec::new();
        let mut cursor = 0usize;
        let mut plan_span = |src_offset: usize,
                             len: usize|
         -> Result<(usize, usize), Qwen4ModelError> {
            if len == 0 {
                return Ok((cursor, 0));
            }
            if !len.is_multiple_of(2) || !src_offset.is_multiple_of(2) {
                return Err(Qwen4ModelError::InvalidSnapshot(format!(
                        "QSA GPU capture requires even byte offset/length, got offset={src_offset}, len={len}"
                    )));
            }
            let skew = src_offset % 8;
            let dst_offset = cursor;
            cursor = cursor
                .checked_add(len + skew)
                .ok_or_else(|| {
                    Qwen4ModelError::InvalidSnapshot("QSA capture size overflow".into())
                })?
                .next_multiple_of(16);
            Ok((dst_offset, skew))
        };

        for layer in &session.layers {
            let LayerSessionState::Qsa(qsa) = layer else {
                continue;
            };
            let idx_row_bytes = qsa.indexer_head_dim * session.indexer_format.elem_bytes();
            let k_src_offset = start_tok * qsa.kv_row_bytes;
            let k_bytes = tok_count * qsa.kv_row_bytes;
            let (k_dst_offset, k_skew) = plan_span(k_src_offset, k_bytes)?;

            let v_src_offset = k_src_offset;
            let v_bytes = k_bytes;
            let (v_dst_offset, v_skew) = plan_span(v_src_offset, v_bytes)?;

            let pooled_src_offset = start_blk * idx_row_bytes;
            let pooled_bytes = blk_count * idx_row_bytes;
            let (pooled_dst_offset, pooled_skew) = plan_span(pooled_src_offset, pooled_bytes)?;

            let raw_src_offset = tail_raw_start * idx_row_bytes;
            let raw_bytes = tail_raw_rows * idx_row_bytes;
            let (raw_dst_offset, raw_skew) = plan_span(raw_src_offset, raw_bytes)?;

            layers.push(QsaLayerCaptureSpan {
                k_dst_offset,
                k_src_offset,
                k_bytes,
                k_skew,
                v_dst_offset,
                v_src_offset,
                v_bytes,
                v_skew,
                pooled_dst_offset,
                pooled_src_offset,
                pooled_bytes,
                pooled_skew,
                raw_dst_offset,
                raw_src_offset,
                raw_bytes,
                raw_skew,
                kv_row_bytes: qsa.kv_row_bytes,
                idx_row_bytes,
                indexer_head_dim: qsa.indexer_head_dim,
            });
        }

        let needed_bytes = cursor.max(64);
        let need_alloc = self
            .qsa_staging_buf
            .as_ref()
            .is_none_or(|buf| buf.len() < needed_bytes);
        if need_alloc {
            self.qsa_staging_buf = Some(device.buffer(needed_bytes)?);
        }
        self.qsa_plan = Some(QsaCapturePlan {
            start_tok,
            end_tok,
            start_blk,
            tail_raw_rows,
            kv_format: session.kv_format,
            indexer_format: session.indexer_format,
            compress_ratio,
            layers,
        });
        Ok(())
    }

    /// Materialize a complete [`Qwen4ChunkedSnapshot`] (plus optional GPU-encoded
    /// block-32 INT8 GDN recurrent states) strictly from this capture slot's
    /// `StorageModeShared` buffers and host metadata — safe to run on a
    /// background worker thread with zero access to any live [`Qwen4Session`].
    pub fn materialize_chunked(
        &self,
        meta: &Qwen4GpuCaptureHostMeta,
    ) -> Result<(Qwen4ChunkedSnapshot, Option<Vec<GdnInt8SnapshotEntry>>), Qwen4ModelError> {
        let Some(plan) = self.qsa_plan.as_ref() else {
            return Err(Qwen4ModelError::InvalidSession(
                "Qwen4GpuStateCapture has no armed QSA capture plan".to_owned(),
            ));
        };
        let Some(qsa_buf) = self.qsa_staging_buf.as_ref() else {
            return Err(Qwen4ModelError::InvalidSession(
                "Qwen4GpuStateCapture is missing QSA staging buffer".to_owned(),
            ));
        };
        if plan.end_tok != meta.seq_len
            || plan.kv_format != meta.kv_format
            || plan.indexer_format != meta.indexer_format
            || plan.compress_ratio != meta.compress_ratio
        {
            return Err(Qwen4ModelError::InvalidSnapshot(format!(
                "QSA GPU capture plan mismatch: plan end_tok={} vs meta seq_len={}",
                plan.end_tok, meta.seq_len
            )));
        }
        let full_count = meta.seq_len / QWEN4_KV_CHUNK_TOKENS;
        if meta.chunk_ids.len() < full_count {
            return Err(Qwen4ModelError::InvalidSnapshot(format!(
                "chunk_ids length {} < full_count {full_count}",
                meta.chunk_ids.len()
            )));
        }

        let (gdn_layers, gdn_i8) = if let Some(i8_buf) = self.gdn_i8_buf.as_ref() {
            let mut gdn_i8_layers = Vec::with_capacity(self.gdn_spans.len());
            for span in &self.gdn_spans {
                let conv_state = if span.conv_elems == 0 {
                    Vec::new()
                } else {
                    self.staging_buf
                        .read_range_f32(span.conv_elem_offset * size_of::<f32>(), span.conv_elems)?
                };
                let recurrent_i8_b32 = if span.rec_i8_bytes == 0 {
                    Vec::new()
                } else {
                    i8_buf.read_range(span.rec_i8_byte_offset, span.rec_i8_bytes)?
                };
                gdn_i8_layers.push(GdnInt8SnapshotEntry {
                    layer_idx: span.layer_idx,
                    conv_state,
                    recurrent_elems: span.rec_elems,
                    recurrent_i8_b32,
                });
            }
            (Vec::new(), Some(gdn_i8_layers))
        } else {
            let mut gdn_fp32_layers = Vec::with_capacity(self.gdn_spans.len());
            for span in &self.gdn_spans {
                let conv_state = if span.conv_elems == 0 {
                    Vec::new()
                } else {
                    self.staging_buf
                        .read_range_f32(span.conv_elem_offset * size_of::<f32>(), span.conv_elems)?
                };
                let recurrent_state = if span.rec_elems == 0 {
                    Vec::new()
                } else {
                    self.staging_buf
                        .read_range_f32(span.rec_elem_offset * size_of::<f32>(), span.rec_elems)?
                };
                gdn_fp32_layers.push(GdnSnapshotEntry {
                    layer_idx: span.layer_idx,
                    conv_state,
                    recurrent_state,
                });
            }
            (gdn_fp32_layers, None)
        };

        let mut ple_layers = Vec::with_capacity(self.ple_spans.len());
        for span in &self.ple_spans {
            let token_context = meta
                .ple_token_contexts
                .iter()
                .find(|(idx, _)| *idx == span.layer_idx)
                .map(|(_, ctx)| ctx.clone())
                .ok_or_else(|| {
                    Qwen4ModelError::InvalidSession(format!(
                        "missing PLE host token context at layer {} for GPU state capture",
                        span.layer_idx
                    ))
                })?;
            let conv_state = if span.conv_elems == 0 {
                Vec::new()
            } else {
                self.staging_buf
                    .read_range_f32(span.conv_elem_offset * size_of::<f32>(), span.conv_elems)?
            };
            ple_layers.push(PleSnapshotEntry {
                layer_idx: span.layer_idx,
                state: PleState {
                    token_context,
                    conv_state,
                    conv_state_len: span.conv_state_len,
                    channels: span.channels,
                },
            });
        }

        let read_captured_qsa_span =
            |abs_start_tok: usize, tok_count: usize| -> Result<QsaKvChunk, Qwen4ModelError> {
                if abs_start_tok < plan.start_tok || abs_start_tok + tok_count > plan.end_tok {
                    return Err(Qwen4ModelError::InvalidSnapshot(format!(
                    "requested QSA span [{abs_start_tok}..{}) outside captured [{start}..{end})",
                    abs_start_tok + tok_count,
                    start = plan.start_tok,
                    end = plan.end_tok,
                )));
                }
                let rel_tok = abs_start_tok - plan.start_tok;
                let abs_start_blk = abs_start_tok / plan.compress_ratio;
                let abs_end_blk = (abs_start_tok + tok_count) / plan.compress_ratio;
                let rel_blk = abs_start_blk - plan.start_blk;
                let blk_count = abs_end_blk.saturating_sub(abs_start_blk);

                let mut k_layers = Vec::with_capacity(plan.layers.len());
                let mut v_layers = Vec::with_capacity(plan.layers.len());
                let mut pooled_layers = Vec::with_capacity(plan.layers.len());
                for span in &plan.layers {
                    let kv_rel_off = rel_tok * span.kv_row_bytes;
                    let kv_len = tok_count * span.kv_row_bytes;
                    k_layers.push(
                        qsa_buf.read_range(span.k_dst_offset + span.k_skew + kv_rel_off, kv_len)?,
                    );
                    v_layers.push(
                        qsa_buf.read_range(span.v_dst_offset + span.v_skew + kv_rel_off, kv_len)?,
                    );
                    let p_len = blk_count * span.idx_row_bytes;
                    if p_len > 0 {
                        let p_rel_off = rel_blk * span.idx_row_bytes;
                        pooled_layers.push(qsa_buf.read_range(
                            span.pooled_dst_offset + span.pooled_skew + p_rel_off,
                            p_len,
                        )?);
                    } else {
                        pooled_layers.push(Vec::new());
                    }
                }
                Ok(QsaKvChunk {
                    token_count: tok_count,
                    kv_format: plan.kv_format,
                    indexer_format: plan.indexer_format,
                    k_layers,
                    v_layers,
                    pooled_layers,
                })
            };

        let captured_start_chunk = plan.start_tok / QWEN4_KV_CHUNK_TOKENS;
        let mut full_chunks = Vec::with_capacity(full_count);
        for (c, &cid) in meta.chunk_ids.iter().take(full_count).enumerate() {
            if c < captured_start_chunk {
                if let Some((ex_id, ex_arc)) = meta.existing_full.get(c) {
                    if *ex_id == cid
                        && ex_arc.token_count == QWEN4_KV_CHUNK_TOKENS
                        && ex_arc.kv_format == plan.kv_format
                        && ex_arc.indexer_format == plan.indexer_format
                    {
                        full_chunks.push((cid, Arc::clone(ex_arc)));
                        continue;
                    }
                }
                return Err(Qwen4ModelError::InvalidSnapshot(format!(
                    "missing reusable existing_full chunk {c} below captured start_tok {}",
                    plan.start_tok
                )));
            }
            let chunk = read_captured_qsa_span(c * QWEN4_KV_CHUNK_TOKENS, QWEN4_KV_CHUNK_TOKENS)?;
            full_chunks.push((cid, Arc::new(chunk)));
        }

        let tail_start = full_count * QWEN4_KV_CHUNK_TOKENS;
        let tail_tokens = meta.seq_len.saturating_sub(tail_start);
        let tail_chunk = if tail_tokens > 0 {
            Some(read_captured_qsa_span(tail_start, tail_tokens)?)
        } else {
            None
        };

        let mut qsa_tail_raw_keys = Vec::with_capacity(plan.layers.len());
        for span in &plan.layers {
            if plan.tail_raw_rows == 0 {
                qsa_tail_raw_keys.push(Vec::new());
            } else {
                let raw_bytes =
                    qsa_buf.read_range(span.raw_dst_offset + span.raw_skew, span.raw_bytes)?;
                let mut vals = Vec::with_capacity(plan.tail_raw_rows * span.indexer_head_dim);
                match plan.indexer_format {
                    QsaIndexerFormat::Fp32 => {
                        for b in raw_bytes.as_chunks::<4>().0 {
                            vals.push(f32::from_le_bytes(*b));
                        }
                    }
                    QsaIndexerFormat::Bf16 => {
                        for b in raw_bytes.as_chunks::<2>().0 {
                            vals.push(bf16_to_f32(u16::from_le_bytes(*b)));
                        }
                    }
                }
                qsa_tail_raw_keys.push(vals);
            }
        }

        let snap = Qwen4ChunkedSnapshot {
            seq_len: meta.seq_len,
            kv_format: meta.kv_format,
            indexer_format: meta.indexer_format,
            num_layers: meta.num_layers,
            compress_ratio: meta.compress_ratio,
            positions: meta.positions.clone(),
            gdn_layers,
            ple_layers,
            full_chunks,
            tail_chunk,
            qsa_tail_raw_keys,
        };
        Ok((snap, gdn_i8))
    }
}

fn encode_copy_bytes_aligned(
    enc: &Encoder<'_>,
    src: &Buffer,
    src_offset: usize,
    dst: &Buffer,
    dst_offset: usize,
    len: usize,
    skew: usize,
) -> Result<(), GpuError> {
    if len == 0 {
        return Ok(());
    }
    let aligned_src = src_offset
        .checked_sub(skew)
        .ok_or_else(|| GpuError::Encode(format!("aligned_src underflow: {src_offset} - {skew}")))?;
    let aligned_len = len + skew;
    let src_view = src.byte_slice(aligned_src, aligned_len)?;
    let dst_view = dst.byte_slice(dst_offset, aligned_len)?;
    encode_copy_bf16_unpadded(enc, &src_view, &dst_view, aligned_len / 2)
}

struct SessionTreeMetaBuffers {
    parents_buf: Buffer,
    gdn_conv_idx_buf: Buffer,
    ple_conv_idx_buf: Buffer,
    compact_path_buf: Buffer,
}

struct PendingTreeCompaction {
    old_len: usize,
    new_len: usize,
    path: Vec<usize>,
    capture_row_offset: Option<usize>,
}

impl fmt::Debug for Qwen4Session {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Qwen4Session")
            .field("seq_len", &self.seq_len)
            .field("max_context", &self.max_context)
            .field("kv_format", &self.kv_format)
            .field("num_layers", &self.layers.len())
            .finish()
    }
}

/// Snapshot of one GDN layer's FP32 conv1d + recurrent states.
#[derive(Debug, Clone, PartialEq)]
pub struct GdnSnapshotEntry {
    pub layer_idx: usize,
    pub conv_state: Vec<f32>,
    pub recurrent_state: Vec<f32>,
}

/// Snapshot of one GDN layer with FP32 conv1d state and block-32 INT8 + BF16
/// scale encoded recurrent state (produced and restored directly on Metal GPU).
#[derive(Debug, Clone, PartialEq)]
pub struct GdnInt8SnapshotEntry {
    pub layer_idx: usize,
    pub conv_state: Vec<f32>,
    pub recurrent_elems: usize,
    pub recurrent_i8_b32: Vec<u8>,
}

/// Borrowed zero-clone view of one GDN layer's FP32 conv1d state and block-32
/// INT8 + BF16 scale encoded recurrent state for [`Qwen4Session::stage_chunked_i8_gdn_restore`].
#[derive(Debug, Clone, Copy)]
pub struct GdnInt8RestoreSlice<'a> {
    pub layer_idx: usize,
    pub conv_state: &'a [f32],
    pub recurrent_elems: usize,
    pub recurrent_i8_b32: &'a [u8],
}

/// Snapshot of one QSA layer's KV cache bytes (`kv_format`) and indexer state.
#[derive(Debug, Clone, PartialEq)]
pub struct QsaSnapshotEntry {
    pub layer_idx: usize,
    pub k_bytes: Vec<u8>,
    pub v_bytes: Vec<u8>,
    pub indexer: QsaIndexerSnapshotState,
}

/// Snapshot of one PLE layer's n-gram token context and dilated conv1d state.
#[derive(Debug, Clone, PartialEq)]
pub struct PleSnapshotEntry {
    pub layer_idx: usize,
    pub state: PleState,
}

/// Immutable, serializable snapshot of [`Qwen4Session`] for RAM prefix caching
/// and SSD cold-tier persistence.
#[derive(Debug, Clone, PartialEq)]
pub struct Qwen4SessionSnapshot {
    pub seq_len: usize,
    pub kv_format: KvFormat,
    pub num_layers: usize,
    pub positions: Vec<[i32; 3]>,
    pub gdn_layers: Vec<GdnSnapshotEntry>,
    pub qsa_layers: Vec<QsaSnapshotEntry>,
    pub ple_layers: Vec<PleSnapshotEntry>,
}

/// Alias matching the bring-up specification's checkpoint name.
pub type Qwen4Checkpoint = Qwen4SessionSnapshot;

/// Fixed token span for shared immutable QSA KV / pooled-indexer prefix chunks.
/// Divisible by both `indexer_compress_ratio = 4` and default `page_size = 32`.
pub const QWEN4_KV_CHUNK_TOKENS: usize = 1024;

const CHUNKED_SNAPSHOT_MAGIC: [u8; 4] = *b"Q4CK";
const CHUNKED_SNAPSHOT_VERSION: u32 = 1;
const CHUNKED_SNAPSHOT_VERSION_REF: u32 = 2;
const QSA_CHUNK_MAGIC: [u8; 4] = *b"Q4CH";
const QSA_CHUNK_VERSION: u32 = 1;

/// Compute deterministic prefix-chained 128-bit identities for each complete
/// [`QWEN4_KV_CHUNK_TOKENS`] span in `tokens`.
pub fn compute_chunk_prefix_ids(namespace_hash: u64, tokens: &[u32]) -> Vec<[u64; 2]> {
    let full_count = tokens.len() / QWEN4_KV_CHUNK_TOKENS;
    let mut out = Vec::with_capacity(full_count);
    let mut h0 = namespace_hash ^ 0x9E37_79B9_7F4A_7C15;
    let mut h1 = namespace_hash.rotate_left(29) ^ 0xBF58_476D_1CE4_E5B9;
    for chunk in tokens.as_chunks::<QWEN4_KV_CHUNK_TOKENS>().0 {
        for &tok in chunk {
            let v = u64::from(tok).wrapping_add(1);
            h0 = crate::ple::splitmix64(h0 ^ v.wrapping_mul(0x9E37_79B9_7F4A_7C15));
            h1 =
                crate::ple::splitmix64(h1.wrapping_add(v.wrapping_mul(0x94D0_49BB_1331_11EB)) ^ h0);
        }
        out.push([h0, h1]);
    }
    out
}

/// Immutable QSA KV + pooled-indexer slice covering `token_count` tokens across
/// all QSA layers (shared via `Arc` across checkpoints along a conversation).
#[derive(Debug, Clone, PartialEq)]
pub struct QsaKvChunk {
    pub token_count: usize,
    pub kv_format: KvFormat,
    pub indexer_format: QsaIndexerFormat,
    /// Per-QSA-layer K cache bytes (`token_count * kv_row_bytes`).
    pub k_layers: Vec<Vec<u8>>,
    /// Per-QSA-layer V cache bytes (`token_count * kv_row_bytes`).
    pub v_layers: Vec<Vec<u8>>,
    /// Per-QSA-layer pooled indexer key bytes
    /// (`(token_count / compress_ratio) * idx_hd * indexer_format.elem_bytes()`).
    pub pooled_layers: Vec<Vec<u8>>,
}

impl QsaKvChunk {
    /// Total host bytes held by this chunk.
    pub fn byte_size(&self) -> usize {
        let mut total = 0usize;
        for b in &self.k_layers {
            total += b.len();
        }
        for b in &self.v_layers {
            total += b.len();
        }
        for b in &self.pooled_layers {
            total += b.len();
        }
        total
    }

    /// Exact serialized byte length produced by [`Self::to_bytes`].
    pub fn encoded_byte_len(&self) -> usize {
        let mut len = 4 + 4 + 4 + 4 + 4;
        for ((k, v), pooled) in self
            .k_layers
            .iter()
            .zip(self.v_layers.iter())
            .zip(self.pooled_layers.iter())
        {
            len += 24 + k.len() + v.len() + pooled.len();
        }
        len
    }

    /// Serialize this standalone chunk in deterministic `Q4CH` v1 format for
    /// content-addressed SSD cold storage.
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(self.encoded_byte_len());
        out.extend_from_slice(&QSA_CHUNK_MAGIC);
        out.extend_from_slice(&QSA_CHUNK_VERSION.to_le_bytes());
        out.extend_from_slice(&[
            kv_format_to_u8(self.kv_format),
            indexer_format_to_u8(self.indexer_format),
            0u8,
            0u8,
        ]);
        out.extend_from_slice(&(self.token_count as u32).to_le_bytes());
        out.extend_from_slice(&(self.k_layers.len() as u32).to_le_bytes());
        for ((k, v), pooled) in self
            .k_layers
            .iter()
            .zip(self.v_layers.iter())
            .zip(self.pooled_layers.iter())
        {
            out.extend_from_slice(&(k.len() as u64).to_le_bytes());
            out.extend_from_slice(&(v.len() as u64).to_le_bytes());
            out.extend_from_slice(&(pooled.len() as u64).to_le_bytes());
            out.extend_from_slice(k);
            out.extend_from_slice(v);
            out.extend_from_slice(pooled);
        }
        out
    }

    /// Deserialize a standalone chunk produced by [`Self::to_bytes`].
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, Qwen4ModelError> {
        let mut cursor = ByteCursor::new(bytes);
        if cursor.read_exact(4)? != QSA_CHUNK_MAGIC {
            return Err(Qwen4ModelError::InvalidSnapshot(
                "invalid QSA chunk magic".to_owned(),
            ));
        }
        let version = cursor.read_u32()?;
        if version != QSA_CHUNK_VERSION {
            return Err(Qwen4ModelError::InvalidSnapshot(format!(
                "unsupported QSA chunk version {version}"
            )));
        }
        let kv_format = kv_format_from_u8(cursor.read_exact(1)?[0])?;
        let indexer_format = indexer_format_from_u8(cursor.read_exact(1)?[0])?;
        let _reserved = cursor.read_exact(2)?;
        let token_count = cursor.read_u32()? as usize;
        let qsa_layers = cursor.read_u32()? as usize;
        let mut k_layers = Vec::with_capacity(qsa_layers);
        let mut v_layers = Vec::with_capacity(qsa_layers);
        let mut pooled_layers = Vec::with_capacity(qsa_layers);
        for _ in 0..qsa_layers {
            let k_len = usize::try_from(cursor.read_u64()?)
                .map_err(|_| Qwen4ModelError::InvalidSnapshot("chunk k_len overflow".to_owned()))?;
            let v_len = usize::try_from(cursor.read_u64()?)
                .map_err(|_| Qwen4ModelError::InvalidSnapshot("chunk v_len overflow".to_owned()))?;
            let p_len = usize::try_from(cursor.read_u64()?).map_err(|_| {
                Qwen4ModelError::InvalidSnapshot("chunk pooled_len overflow".to_owned())
            })?;
            k_layers.push(cursor.read_exact(k_len)?.to_vec());
            v_layers.push(cursor.read_exact(v_len)?.to_vec());
            pooled_layers.push(cursor.read_exact(p_len)?.to_vec());
        }
        if cursor.remaining() != 0 {
            return Err(Qwen4ModelError::InvalidSnapshot(
                "trailing bytes in QSA chunk payload".to_owned(),
            ));
        }
        Ok(Self {
            token_count,
            kv_format,
            indexer_format,
            k_layers,
            v_layers,
            pooled_layers,
        })
    }
}

/// Compact, chunk-shared [`Qwen4Session`] snapshot for low-RSS RAM prefix
/// caching and fast delta restore.
///
/// Strips dead `indexer.raw_keys` for already-pooled blocks (`0..complete_blocks*compress_ratio`)
/// and per-layer duplicated `indexer.positions`, and shares immutable full
/// [`QWEN4_KV_CHUNK_TOKENS`] chunks via `Arc` across turns.
#[derive(Debug, Clone, PartialEq)]
pub struct Qwen4ChunkedSnapshot {
    pub seq_len: usize,
    pub kv_format: KvFormat,
    pub indexer_format: QsaIndexerFormat,
    pub num_layers: usize,
    pub compress_ratio: usize,
    pub positions: Vec<[i32; 3]>,
    pub gdn_layers: Vec<GdnSnapshotEntry>,
    pub ple_layers: Vec<PleSnapshotEntry>,
    pub full_chunks: Vec<([u64; 2], Arc<QsaKvChunk>)>,
    pub tail_chunk: Option<QsaKvChunk>,
    /// Per-QSA-layer unpooled indexer raw keys for only the trailing
    /// `seq_len % compress_ratio` (`0..compress_ratio-1`) tokens.
    pub qsa_tail_raw_keys: Vec<Vec<f32>>,
}

impl Qwen4ChunkedSnapshot {
    /// Total bytes including all referenced chunks (for cold/standalone sizing).
    pub fn total_byte_size(&self) -> usize {
        let mut total = self.non_shared_byte_size();
        for (_, chunk) in &self.full_chunks {
            total += chunk.byte_size();
        }
        total
    }

    /// Bytes unique to this snapshot excluding `Arc`-shared `full_chunks`.
    pub fn non_shared_byte_size(&self) -> usize {
        let mut total = self.positions.len() * 12;
        for g in &self.gdn_layers {
            total += (g.conv_state.len() + g.recurrent_state.len()) * size_of::<f32>();
        }
        for p in &self.ple_layers {
            total += p.state.token_context.len() * size_of::<i64>()
                + p.state.conv_state.len() * size_of::<f32>();
        }
        if let Some(tail) = &self.tail_chunk {
            total += tail.byte_size();
        }
        for raw in &self.qsa_tail_raw_keys {
            total += raw.len() * size_of::<f32>();
        }
        total
    }

    fn write_with_mode(&self, external_full_chunks: bool, sink: &mut dyn FnMut(&[u8])) {
        let version = if external_full_chunks {
            CHUNKED_SNAPSHOT_VERSION_REF
        } else {
            CHUNKED_SNAPSHOT_VERSION
        };
        sink(&CHUNKED_SNAPSHOT_MAGIC);
        sink(&version.to_le_bytes());
        sink(&[
            kv_format_to_u8(self.kv_format),
            indexer_format_to_u8(self.indexer_format),
            0u8,
            0u8,
        ]);
        sink(&(self.seq_len as u32).to_le_bytes());
        sink(&(self.num_layers as u32).to_le_bytes());
        sink(&(self.compress_ratio as u32).to_le_bytes());
        sink(&(self.gdn_layers.len() as u32).to_le_bytes());
        sink(&(self.ple_layers.len() as u32).to_le_bytes());
        sink(&(self.full_chunks.len() as u32).to_le_bytes());
        sink(&[u8::from(self.tail_chunk.is_some())]);
        sink(&(self.qsa_tail_raw_keys.len() as u32).to_le_bytes());

        let mut scratch = Vec::with_capacity(64 * 1024);
        let flush_scratch = |buf: &mut Vec<u8>, sink: &mut dyn FnMut(&[u8])| {
            if !buf.is_empty() {
                sink(buf);
                buf.clear();
            }
        };

        for pos in &self.positions {
            for &coord in pos {
                scratch.extend_from_slice(&coord.to_le_bytes());
            }
            if scratch.len() >= 60 * 1024 {
                flush_scratch(&mut scratch, sink);
            }
        }
        flush_scratch(&mut scratch, sink);

        for g in &self.gdn_layers {
            sink(&(g.layer_idx as u32).to_le_bytes());
            sink(&(g.conv_state.len() as u32).to_le_bytes());
            sink(&(g.recurrent_state.len() as u32).to_le_bytes());
            for &v in &g.conv_state {
                scratch.extend_from_slice(&v.to_le_bytes());
                if scratch.len() >= 60 * 1024 {
                    flush_scratch(&mut scratch, sink);
                }
            }
            for &v in &g.recurrent_state {
                scratch.extend_from_slice(&v.to_le_bytes());
                if scratch.len() >= 60 * 1024 {
                    flush_scratch(&mut scratch, sink);
                }
            }
            flush_scratch(&mut scratch, sink);
        }

        for p in &self.ple_layers {
            let ple_bytes = p.state.to_bytes();
            sink(&(p.layer_idx as u32).to_le_bytes());
            sink(&(ple_bytes.len() as u64).to_le_bytes());
            sink(&ple_bytes);
        }

        let write_chunk = |chunk: &QsaKvChunk, sink: &mut dyn FnMut(&[u8])| {
            sink(&(chunk.token_count as u32).to_le_bytes());
            sink(&(chunk.k_layers.len() as u32).to_le_bytes());
            for ((k, v), pooled) in chunk
                .k_layers
                .iter()
                .zip(chunk.v_layers.iter())
                .zip(chunk.pooled_layers.iter())
            {
                sink(&(k.len() as u64).to_le_bytes());
                sink(&(v.len() as u64).to_le_bytes());
                sink(&(pooled.len() as u64).to_le_bytes());
                sink(k);
                sink(v);
                sink(pooled);
            }
        };

        for (id, chunk) in &self.full_chunks {
            sink(&id[0].to_le_bytes());
            sink(&id[1].to_le_bytes());
            if !external_full_chunks {
                write_chunk(chunk, sink);
            }
        }

        if let Some(tail) = &self.tail_chunk {
            write_chunk(tail, sink);
        }

        for raw in &self.qsa_tail_raw_keys {
            sink(&(raw.len() as u32).to_le_bytes());
            for &v in raw {
                scratch.extend_from_slice(&v.to_le_bytes());
                if scratch.len() >= 60 * 1024 {
                    flush_scratch(&mut scratch, sink);
                }
            }
            flush_scratch(&mut scratch, sink);
        }
    }

    /// Stream this snapshot in exact `Q4CK` v1 wire format (inline full chunks)
    /// into `sink` without allocating an intermediate contiguous buffer.
    pub fn write_to(&self, sink: &mut dyn FnMut(&[u8])) {
        self.write_with_mode(false, sink);
    }

    /// Stream this snapshot in compact `Q4CK` v2 manifest wire format (storing
    /// only 16-byte chunk IDs for `full_chunks` backed by external SSD chunk
    /// files) into `sink`.
    pub fn write_manifest_to(&self, sink: &mut dyn FnMut(&[u8])) {
        self.write_with_mode(true, sink);
    }

    fn encoded_byte_len_with_mode(&self, external_full_chunks: bool) -> usize {
        let mut len = 4 + 4 + 4 + 4 * 6 + 1 + 4;
        len += self.positions.len() * 12;
        for g in &self.gdn_layers {
            len += 12 + (g.conv_state.len() + g.recurrent_state.len()) * 4;
        }
        for p in &self.ple_layers {
            len += 12 + p.state.to_bytes().len();
        }
        let chunk_encoded = |c: &QsaKvChunk| -> usize {
            let mut n = 8;
            for ((k, v), pooled) in c
                .k_layers
                .iter()
                .zip(c.v_layers.iter())
                .zip(c.pooled_layers.iter())
            {
                n += 24 + k.len() + v.len() + pooled.len();
            }
            n
        };
        if external_full_chunks {
            len += self.full_chunks.len() * 16;
        } else {
            for (_, chunk) in &self.full_chunks {
                len += 16 + chunk_encoded(chunk);
            }
        }
        if let Some(tail) = &self.tail_chunk {
            len += chunk_encoded(tail);
        }
        for raw in &self.qsa_tail_raw_keys {
            len += 4 + raw.len() * 4;
        }
        len
    }

    /// Exact serialized byte length produced by [`Self::write_to`] / [`Self::to_bytes`].
    pub fn encoded_byte_len(&self) -> usize {
        self.encoded_byte_len_with_mode(false)
    }

    /// Exact serialized byte length produced by [`Self::write_manifest_to`].
    pub fn manifest_encoded_byte_len(&self) -> usize {
        self.encoded_byte_len_with_mode(true)
    }

    /// Serialize to a deterministic versioned byte buffer (`Q4CK` v1).
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(self.encoded_byte_len());
        self.write_to(&mut |slice| out.extend_from_slice(slice));
        out
    }

    /// Deserialize from bytes produced by [`Self::to_bytes`] (`Q4CK` v1).
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, Qwen4ModelError> {
        Self::from_manifest_bytes(bytes, |_| {
            Err(Qwen4ModelError::InvalidSnapshot(
                "external chunk loader required for Q4CK v2 manifest".to_owned(),
            ))
        })
    }

    /// Deserialize from either inline (`Q4CK` v1) or chunk-referenced (`Q4CK` v2)
    /// bytes, resolving external full chunks through `load_chunk`.
    pub fn from_manifest_bytes<F>(bytes: &[u8], mut load_chunk: F) -> Result<Self, Qwen4ModelError>
    where
        F: FnMut([u64; 2]) -> Result<Arc<QsaKvChunk>, Qwen4ModelError>,
    {
        let mut cursor = ByteCursor::new(bytes);
        let magic = cursor.read_exact(4)?;
        if magic != CHUNKED_SNAPSHOT_MAGIC {
            return Err(Qwen4ModelError::InvalidSnapshot(
                "invalid Qwen4 chunked snapshot magic".to_owned(),
            ));
        }
        let version = cursor.read_u32()?;
        let external_full_chunks = match version {
            CHUNKED_SNAPSHOT_VERSION => false,
            CHUNKED_SNAPSHOT_VERSION_REF => true,
            _ => {
                return Err(Qwen4ModelError::InvalidSnapshot(format!(
                    "unsupported Qwen4 chunked snapshot version {version}"
                )));
            }
        };
        let fmt_tag = cursor.read_exact(1)?[0];
        let kv_format = kv_format_from_u8(fmt_tag)?;
        let indexer_format = indexer_format_from_u8(cursor.read_exact(1)?[0])?;
        let _reserved = cursor.read_exact(2)?;
        let seq_len = cursor.read_u32()? as usize;
        let num_layers = cursor.read_u32()? as usize;
        let compress_ratio = cursor.read_u32()? as usize;
        let gdn_count = cursor.read_u32()? as usize;
        let ple_count = cursor.read_u32()? as usize;
        let full_chunk_count = cursor.read_u32()? as usize;
        let has_tail = cursor.read_exact(1)?[0] != 0;
        let qsa_tail_count = cursor.read_u32()? as usize;

        let pos_bytes = seq_len.checked_mul(12).ok_or_else(|| {
            Qwen4ModelError::InvalidSnapshot("chunked snapshot positions overflow".to_owned())
        })?;
        let raw_pos = cursor.read_exact(pos_bytes)?;
        let mut positions = Vec::with_capacity(seq_len);
        for chunk in raw_pos.as_chunks::<12>().0 {
            positions.push([
                i32::from_le_bytes(chunk[0..4].try_into().unwrap()),
                i32::from_le_bytes(chunk[4..8].try_into().unwrap()),
                i32::from_le_bytes(chunk[8..12].try_into().unwrap()),
            ]);
        }

        let mut gdn_layers = Vec::with_capacity(gdn_count);
        for _ in 0..gdn_count {
            let layer_idx = cursor.read_u32()? as usize;
            let conv_len = cursor.read_u32()? as usize;
            let rec_len = cursor.read_u32()? as usize;
            let conv_state = cursor.read_f32_vec(conv_len)?;
            let recurrent_state = cursor.read_f32_vec(rec_len)?;
            gdn_layers.push(GdnSnapshotEntry {
                layer_idx,
                conv_state,
                recurrent_state,
            });
        }

        let mut ple_layers = Vec::with_capacity(ple_count);
        for _ in 0..ple_count {
            let layer_idx = cursor.read_u32()? as usize;
            let ple_len = usize::try_from(cursor.read_u64()?).map_err(|_| {
                Qwen4ModelError::InvalidSnapshot("chunked PLE length overflow".to_owned())
            })?;
            let ple_bytes = cursor.read_exact(ple_len)?;
            let state = PleState::from_bytes(ple_bytes)
                .map_err(|err| Qwen4ModelError::InvalidSnapshot(err.to_string()))?;
            ple_layers.push(PleSnapshotEntry { layer_idx, state });
        }

        let read_chunk = |cur: &mut ByteCursor<'_>| -> Result<QsaKvChunk, Qwen4ModelError> {
            let token_count = cur.read_u32()? as usize;
            let qsa_layers = cur.read_u32()? as usize;
            let mut k_layers = Vec::with_capacity(qsa_layers);
            let mut v_layers = Vec::with_capacity(qsa_layers);
            let mut pooled_layers = Vec::with_capacity(qsa_layers);
            for _ in 0..qsa_layers {
                let k_len = usize::try_from(cur.read_u64()?).map_err(|_| {
                    Qwen4ModelError::InvalidSnapshot("chunk k_len overflow".to_owned())
                })?;
                let v_len = usize::try_from(cur.read_u64()?).map_err(|_| {
                    Qwen4ModelError::InvalidSnapshot("chunk v_len overflow".to_owned())
                })?;
                let p_len = usize::try_from(cur.read_u64()?).map_err(|_| {
                    Qwen4ModelError::InvalidSnapshot("chunk pooled_len overflow".to_owned())
                })?;
                k_layers.push(cur.read_exact(k_len)?.to_vec());
                v_layers.push(cur.read_exact(v_len)?.to_vec());
                pooled_layers.push(cur.read_exact(p_len)?.to_vec());
            }
            Ok(QsaKvChunk {
                token_count,
                kv_format,
                indexer_format,
                k_layers,
                v_layers,
                pooled_layers,
            })
        };

        let mut full_chunks = Vec::with_capacity(full_chunk_count);
        for _ in 0..full_chunk_count {
            let id0 = cursor.read_u64()?;
            let id1 = cursor.read_u64()?;
            let id = [id0, id1];
            let chunk = if external_full_chunks {
                let loaded = load_chunk(id)?;
                if loaded.kv_format != kv_format || loaded.indexer_format != indexer_format {
                    return Err(Qwen4ModelError::InvalidSnapshot(
                        "external QSA chunk kv_format or indexer_format mismatch".to_owned(),
                    ));
                }
                loaded
            } else {
                Arc::new(read_chunk(&mut cursor)?)
            };
            full_chunks.push((id, chunk));
        }

        let tail_chunk = if has_tail {
            Some(read_chunk(&mut cursor)?)
        } else {
            None
        };

        let mut qsa_tail_raw_keys = Vec::with_capacity(qsa_tail_count);
        for _ in 0..qsa_tail_count {
            let raw_len = cursor.read_u32()? as usize;
            qsa_tail_raw_keys.push(cursor.read_f32_vec(raw_len)?);
        }

        if cursor.remaining() != 0 {
            return Err(Qwen4ModelError::InvalidSnapshot(format!(
                "trailing {} bytes in Qwen4 chunked snapshot",
                cursor.remaining()
            )));
        }

        Ok(Self {
            seq_len,
            kv_format,
            indexer_format,
            num_layers,
            compress_ratio,
            positions,
            gdn_layers,
            ple_layers,
            full_chunks,
            tail_chunk,
            qsa_tail_raw_keys,
        })
    }
}

fn kv_row_bytes(kv_format: KvFormat, kv_dim: usize) -> Result<usize, Qwen4ModelError> {
    match kv_format {
        KvFormat::Fp32 => Ok(kv_dim * size_of::<f32>()),
        KvFormat::Bf16 => {
            if !kv_dim.is_multiple_of(2) {
                return Err(Qwen4ModelError::InvalidShape {
                    context: "kv_row_bytes",
                    detail: format!("BF16 KV requires even kv_dim, got {kv_dim}"),
                });
            }
            Ok(kv_dim * size_of::<u16>())
        }
        KvFormat::Int8 => {
            if !kv_dim.is_multiple_of(STATE_CODEC_BLOCK) {
                return Err(Qwen4ModelError::InvalidShape {
                    context: "kv_row_bytes",
                    detail: format!(
                        "Int8 KV requires kv_dim ({kv_dim}) divisible by {STATE_CODEC_BLOCK}"
                    ),
                });
            }
            Ok(state_codec_i8_b32_layer_bytes(kv_dim).next_multiple_of(4))
        }
    }
}

fn kv_format_to_u8(fmt: KvFormat) -> u8 {
    match fmt {
        KvFormat::Fp32 => 0,
        KvFormat::Bf16 => 1,
        KvFormat::Int8 => 2,
    }
}

fn kv_format_from_u8(tag: u8) -> Result<KvFormat, Qwen4ModelError> {
    match tag {
        0 => Ok(KvFormat::Fp32),
        1 => Ok(KvFormat::Bf16),
        2 => Ok(KvFormat::Int8),
        other => Err(Qwen4ModelError::InvalidSnapshot(format!(
            "unknown kv_format tag {other}"
        ))),
    }
}

const fn indexer_format_to_u8(fmt: QsaIndexerFormat) -> u8 {
    match fmt {
        QsaIndexerFormat::Fp32 => 0,
        QsaIndexerFormat::Bf16 => 1,
    }
}

fn indexer_format_from_u8(tag: u8) -> Result<QsaIndexerFormat, Qwen4ModelError> {
    match tag {
        0 => Ok(QsaIndexerFormat::Fp32),
        1 => Ok(QsaIndexerFormat::Bf16),
        other => Err(Qwen4ModelError::InvalidSnapshot(format!(
            "unknown indexer_format tag {other}"
        ))),
    }
}

fn read_buffer_u16(buf: &Buffer, count: usize) -> Result<Vec<u16>, GpuError> {
    let raw = buf.read_range(0, count * size_of::<u16>())?;
    let mut out = Vec::with_capacity(count);
    for c in raw.as_chunks::<2>().0 {
        out.push(u16::from_le_bytes(*c));
    }
    Ok(out)
}

fn u16_to_le_bytes(vals: &[u16]) -> Vec<u8> {
    let mut out = Vec::with_capacity(std::mem::size_of_val(vals));
    for &v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

impl Qwen4Session {
    /// Current number of tokens stored in this session.
    pub const fn seq_len(&self) -> usize {
        self.seq_len
    }

    /// Maximum sequence length allocated for this session.
    pub const fn max_context(&self) -> usize {
        self.max_context
    }

    /// KV cache storage precision used by this session's QSA layers.
    pub const fn kv_format(&self) -> KvFormat {
        self.kv_format
    }

    /// Block-indexer key storage precision used by this session's QSA layers.
    pub const fn indexer_format(&self) -> QsaIndexerFormat {
        self.indexer_format
    }

    /// Recorded 3D `(t, h, w)` positions for tokens `0..seq_len`.
    pub fn positions(&self) -> &[[i32; 3]] {
        &self.positions
    }

    /// Whether deferred GDN, QSA tree compaction, or PLE speculative state needs
    /// flushing before plain forward/snapshot.
    pub fn has_pending_speculative_state(&self) -> bool {
        self.spec_gdn_pending_rows > 0
            || self.pending_tree_compaction.is_some()
            || self.ple_states.iter().flatten().any(|p| {
                p.spec_backup
                    .as_ref()
                    .is_some_and(|b| b.pending_rewind_keep.is_some())
            })
    }

    /// Returns `true` when this session holds a deferred non-contiguous tree
    /// compaction that reads/updates the model's shared `external_capture` buffer.
    /// Contiguous linear-chain speculative decode only defers private session GDN
    /// and PLE updates and does NOT require a synchronous flush before contended prefill.
    pub fn has_pending_capture_compaction(&self) -> bool {
        self.pending_tree_compaction
            .as_ref()
            .is_some_and(|p| p.capture_row_offset.is_some())
    }

    /// Seed synthetic zeroed KV and indexer block positions of length `kv_len`
    /// for startup PSO warmup (e.g., `kv_len = indexer_budget` so a 32-row
    /// warmup pass compiles sparse-QSA kernels without prefilling 2K tokens).
    pub fn seed_warmup_kv_len(&mut self, kv_len: usize) -> Result<(), Qwen4ModelError> {
        self.reset();
        if kv_len == 0 {
            return Ok(());
        }
        self.ensure_capacity(kv_len)?;
        self.seq_len = kv_len;
        self.positions = (0..kv_len as i32).map(|p| [p, p, p]).collect();
        let pos_bytes = positions_to_le_bytes(&self.positions);
        self.positions_buf.write_range(0, &pos_bytes)?;
        let complete_blocks = kv_len / self.compress_ratio;
        if complete_blocks > 0 {
            let blk_pos: Vec<[i32; 3]> = (0..complete_blocks)
                .map(|b| self.positions[b * self.compress_ratio])
                .collect();
            let blk_bytes = positions_to_le_bytes(&blk_pos);
            self.block_positions_buf.write_range(0, &blk_bytes)?;
        }
        for layer in &mut self.layers {
            if let LayerSessionState::Qsa(qsa) = layer {
                qsa.indexer_complete_blocks = complete_blocks;
            }
        }
        Ok(())
    }

    /// Discard uncommitted speculative tail bookkeeping when recycling a
    /// finished session into the pool while preserving `resident_chunk_ids`
    /// for all immutable full chunks strictly below any speculative write range.
    pub fn discard_pending_speculative_state(&mut self) {
        if let Some(pending) = self.pending_tree_compaction.take() {
            self.invalidate_resident_chunks_from(pending.old_len);
            self.seq_len = self.seq_len.min(pending.old_len);
            self.positions.truncate(self.seq_len);
        }
        self.invalidate_resident_chunks_from(self.seq_len);
        self.spec_gdn_pending_rows = 0;
        self.spec_gdn_active = 0;
        self.spec_inflight_rows = 0;
        self.spec_step_positions.clear();
        for ple in self.ple_states.iter_mut().flatten() {
            if let Some(backup) = ple.spec_backup.as_mut() {
                backup.pending_rewind_keep = None;
                backup.step_tokens.clear();
            }
        }
    }

    /// Number of leading complete `QWEN4_KV_CHUNK_TOKENS` chunks whose GPU KV
    /// and pooled-indexer contents already match `chunk_ids`.
    pub fn matching_resident_chunks(&self, chunk_ids: &[[u64; 2]]) -> usize {
        self.resident_chunk_ids
            .iter()
            .zip(chunk_ids.iter())
            .take_while(|(a, b)| a == b)
            .count()
    }

    /// Record verified prefix-chunk identities currently resident in this
    /// session's GPU QSA buffers (`chunk_ids.len() <= seq_len / QWEN4_KV_CHUNK_TOKENS`).
    pub fn record_resident_chunks(&mut self, chunk_ids: &[[u64; 2]]) {
        let max_full = self.seq_len / QWEN4_KV_CHUNK_TOKENS;
        let keep = chunk_ids.len().min(max_full);
        self.resident_chunk_ids.clear();
        self.resident_chunk_ids
            .extend_from_slice(&chunk_ids[..keep]);
    }

    /// Invalidate any resident chunk whose token range overlaps `token_pos..`.
    fn invalidate_resident_chunks_from(&mut self, token_pos: usize) {
        let keep = token_pos / QWEN4_KV_CHUNK_TOKENS;
        if self.resident_chunk_ids.len() > keep {
            self.resident_chunk_ids.truncate(keep);
        }
    }

    /// Number of fixed-size QSA KV pages currently leased from the shared pool.
    pub fn committed_pages(&self) -> usize {
        self.kv_lease.committed_pages()
    }

    /// Logical token capacity backed by currently leased QSA KV pages.
    pub fn committed_capacity_tokens(&self) -> usize {
        self.kv_lease.committed_tokens().min(self.max_context)
    }

    /// Whether the QSA KV and position arenas are demand-paged anonymous VM buffers.
    pub fn qsa_buffers_demand_paged(&self) -> bool {
        self.layers.iter().any(|l| match l {
            LayerSessionState::Qsa(qsa) => qsa.k_cache.is_demand_paged(),
            LayerSessionState::Gdn(_) => false,
        })
    }

    fn ensure_capacity(&mut self, needed_len: usize) -> Result<(), Qwen4ModelError> {
        if needed_len > self.max_context {
            return Err(Qwen4ModelError::InvalidSession(format!(
                "needed_len {needed_len} exceeds session max_context {}",
                self.max_context
            )));
        }
        if needed_len == 0 {
            return Ok(());
        }
        // Acquire only the delta fixed-size pages from the shared `PagedArenaPool`
        // (linear page growth; zero buffer reallocation or CPU copy cliff at 65K+).
        let _ = self.kv_lease.ensure_tokens(needed_len)?;
        Ok(())
    }

    fn release_pages_above(&mut self, keep_tokens: usize) {
        let (start_tok, released_toks) = self.kv_lease.release_above_tokens(keep_tokens);
        if released_toks == 0 {
            return;
        }
        let mut reclaimed_bytes = 0usize;
        reclaimed_bytes += self
            .positions_buf
            .advise_release_rows(start_tok, released_toks);
        let start_blk = start_tok.div_ceil(self.compress_ratio);
        let end_blk = start_tok
            .saturating_add(released_toks)
            .min(self.max_context)
            .div_ceil(self.compress_ratio);
        let released_blks = end_blk.saturating_sub(start_blk);
        reclaimed_bytes += self
            .block_positions_buf
            .advise_release_rows(start_blk, released_blks);
        for layer in &self.layers {
            if let LayerSessionState::Qsa(qsa) = layer {
                reclaimed_bytes += qsa.k_cache.advise_release_rows(start_tok, released_toks);
                reclaimed_bytes += qsa.v_cache.advise_release_rows(start_tok, released_toks);
                reclaimed_bytes += qsa
                    .indexer_raw_keys
                    .advise_release_rows(start_tok, released_toks);
                reclaimed_bytes += qsa
                    .indexer_pooled_keys
                    .advise_release_rows(start_blk, released_blks);
            }
        }
        self.kv_lease.pool().record_reclaimed_bytes(reclaimed_bytes);
    }

    /// Release any leased QSA KV pages strictly beyond currently recorded
    /// `resident_chunk_ids` back to the shared pool and advise macOS VM that
    /// those pages are reusable, preserving zero-copy delta-restore chunks.
    pub fn release_non_resident_pages(&mut self) {
        let keep_tokens = self.resident_chunk_ids.len() * QWEN4_KV_CHUNK_TOKENS;
        self.release_pages_above(keep_tokens);
    }

    /// Reset all recurrent, KV, indexer, and PLE states back to an empty sequence,
    /// releasing all leased QSA KV pages back to the shared pool and advising
    /// macOS VM that released pages are reusable.
    pub fn reset(&mut self) {
        self.seq_len = 0;
        self.positions.clear();
        self.resident_chunk_ids.clear();
        self.pending_i8_gdn_restore.clear();
        self.spec_gdn_pending_rows = 0;
        self.spec_gdn_active = 0;
        self.spec_inflight_rows = 0;
        self.spec_step_positions.clear();
        self.pending_tree_compaction = None;
        self.release_pages_above(0);
        for layer in &mut self.layers {
            match layer {
                LayerSessionState::Gdn(gdn) => {
                    gdn.zero_conv_state();
                    gdn.recurrent_state.zero();
                }
                LayerSessionState::Qsa(qsa) => {
                    qsa.indexer_complete_blocks = 0;
                }
            }
        }
        for ple in self.ple_states.iter_mut().flatten() {
            ple.token_context.fill(i64::from(ple.eos_token_id));
            ple.conv_state.zero();
            if let Some(backup) = ple.spec_backup.as_mut() {
                backup.pending_rewind_keep = None;
                backup.step_tokens.clear();
            }
        }
    }

    /// Encode GPU-to-GPU copies of all GDN conv/recurrent states, PLE dilated
    /// conv states, and any armed QSA capture plan into `dst` inside an active
    /// Metal [`Encoder`].
    pub fn encode_gpu_state_capture(
        &self,
        enc: &Encoder<'_>,
        dst: &Qwen4GpuStateCapture,
    ) -> Result<(), Qwen4ModelError> {
        self.encode_gpu_state_capture_at(enc, dst, self.seq_len)
    }

    fn encode_gpu_gdn_layer_capture_at(
        &self,
        enc: &Encoder<'_>,
        layer_idx: usize,
        dst: &Qwen4GpuStateCapture,
    ) -> Result<(), Qwen4ModelError> {
        let Some(span) = dst.gdn_spans.iter().find(|s| s.layer_idx == layer_idx) else {
            return Ok(());
        };
        let Some(LayerSessionState::Gdn(gdn)) = self.layers.get(layer_idx) else {
            return Err(Qwen4ModelError::InvalidSession(format!(
                "GPU state capture GDN layer mismatch at layer {layer_idx}"
            )));
        };
        if span.conv_elems > 0 {
            let dst_conv = self.device.buffer_view(
                &dst.staging_buf,
                span.conv_elem_offset * size_of::<f32>(),
                span.conv_elems * size_of::<f32>(),
            )?;
            encode_copy_f32(enc, gdn.active_conv_state(), &dst_conv, span.conv_elems)?;
        }
        if span.rec_elems > 0 {
            if let Some(i8_buf) = dst.gdn_i8_buf.as_ref() {
                if span.rec_i8_bytes > 0 {
                    let shape = StateCodecShape {
                        layers: 1,
                        elements_per_layer: span.rec_elems,
                        state_layer_bytes: span.rec_elems * size_of::<f32>(),
                        encoded_layer_bytes: span.rec_i8_stride_bytes,
                    };
                    encode_state_codec_quantize_i8_b32(
                        enc,
                        shape,
                        &gdn.recurrent_state,
                        0,
                        i8_buf,
                        span.rec_i8_byte_offset,
                    )?;
                }
            } else {
                let dst_rec = self.device.buffer_view(
                    &dst.staging_buf,
                    span.rec_elem_offset * size_of::<f32>(),
                    span.rec_elems * size_of::<f32>(),
                )?;
                encode_copy_f32(enc, &gdn.recurrent_state, &dst_rec, span.rec_elems)?;
            }
        }
        Ok(())
    }

    fn encode_gpu_ple_layer_capture_at(
        &self,
        enc: &Encoder<'_>,
        layer_idx: usize,
        dst: &Qwen4GpuStateCapture,
    ) -> Result<(), Qwen4ModelError> {
        let Some(span) = dst.ple_spans.iter().find(|s| s.layer_idx == layer_idx) else {
            return Ok(());
        };
        let Some(Some(ple)) = self.ple_states.get(layer_idx) else {
            return Err(Qwen4ModelError::InvalidSession(format!(
                "GPU state capture PLE layer mismatch at layer {layer_idx}"
            )));
        };
        if span.conv_elems > 0 {
            let dst_conv = self.device.buffer_view(
                &dst.staging_buf,
                span.conv_elem_offset * size_of::<f32>(),
                span.conv_elems * size_of::<f32>(),
            )?;
            encode_copy_f32(enc, &ple.conv_state, &dst_conv, span.conv_elems)?;
        }
        Ok(())
    }

    fn encode_gpu_qsa_capture_at(
        &self,
        enc: &Encoder<'_>,
        dst: &Qwen4GpuStateCapture,
        expected_seq_len: usize,
    ) -> Result<(), Qwen4ModelError> {
        if let (Some(plan), Some(qsa_buf)) = (dst.qsa_plan.as_ref(), dst.qsa_staging_buf.as_ref()) {
            if plan.end_tok != expected_seq_len
                || plan.kv_format != self.kv_format
                || plan.indexer_format != self.indexer_format
                || plan.compress_ratio != self.compress_ratio
            {
                return Err(Qwen4ModelError::InvalidSession(format!(
                    "QSA GPU capture plan mismatch at encode: plan end_tok={} vs expected seq_len={expected_seq_len}",
                    plan.end_tok
                )));
            }
            let mut qsa_idx = 0usize;
            for layer in &self.layers {
                let LayerSessionState::Qsa(qsa) = layer else {
                    continue;
                };
                let Some(span) = plan.layers.get(qsa_idx) else {
                    return Err(Qwen4ModelError::InvalidSession(
                        "QSA GPU capture layer count mismatch".to_owned(),
                    ));
                };
                qsa_idx += 1;
                encode_copy_bytes_aligned(
                    enc,
                    qsa.k_cache.buffer(),
                    span.k_src_offset,
                    qsa_buf,
                    span.k_dst_offset,
                    span.k_bytes,
                    span.k_skew,
                )?;
                encode_copy_bytes_aligned(
                    enc,
                    qsa.v_cache.buffer(),
                    span.v_src_offset,
                    qsa_buf,
                    span.v_dst_offset,
                    span.v_bytes,
                    span.v_skew,
                )?;
                encode_copy_bytes_aligned(
                    enc,
                    qsa.indexer_pooled_keys.buffer(),
                    span.pooled_src_offset,
                    qsa_buf,
                    span.pooled_dst_offset,
                    span.pooled_bytes,
                    span.pooled_skew,
                )?;
                encode_copy_bytes_aligned(
                    enc,
                    qsa.indexer_raw_keys.buffer(),
                    span.raw_src_offset,
                    qsa_buf,
                    span.raw_dst_offset,
                    span.raw_bytes,
                    span.raw_skew,
                )?;
            }
            if qsa_idx != plan.layers.len() {
                return Err(Qwen4ModelError::InvalidSession(
                    "QSA GPU capture layer count mismatch".to_owned(),
                ));
            }
        }
        Ok(())
    }

    fn encode_gpu_state_capture_at(
        &self,
        enc: &Encoder<'_>,
        dst: &Qwen4GpuStateCapture,
        expected_seq_len: usize,
    ) -> Result<(), Qwen4ModelError> {
        self.encode_pending_i8_gdn_restore_ref(enc)?;
        for span in &dst.gdn_spans {
            self.encode_gpu_gdn_layer_capture_at(enc, span.layer_idx, dst)?;
        }
        for span in &dst.ple_spans {
            self.encode_gpu_ple_layer_capture_at(enc, span.layer_idx, dst)?;
        }
        self.encode_gpu_qsa_capture_at(enc, dst, expected_seq_len)
    }

    /// Capture lightweight host-only metadata at an interior or terminal prefix
    /// depth `depth <= self.seq_len` (paired with an in-loop checkpoint captured
    /// by [`Qwen4Model::forward_prefill_with_checkpoints_graph`]).
    ///
    /// `prefix_tokens` must carry the full token sequence `0..depth` so each PLE
    /// layer's rolling `token_context` at `depth` is reconstructed deterministically.
    pub fn capture_gpu_host_meta_at(
        &self,
        depth: usize,
        prefix_tokens: &[u32],
        chunk_ids: Vec<[u64; 2]>,
        existing_full: Vec<([u64; 2], Arc<QsaKvChunk>)>,
    ) -> Result<Qwen4GpuCaptureHostMeta, Qwen4ModelError> {
        if self.spec_inflight_rows > 0 || self.has_pending_speculative_state() {
            return Err(Qwen4ModelError::InvalidSession(
                "flush pending speculative state before taking a Qwen4Session chunked snapshot"
                    .to_owned(),
            ));
        }
        if depth > self.seq_len || depth > self.positions.len() {
            return Err(Qwen4ModelError::InvalidSnapshot(format!(
                "interior checkpoint depth {depth} exceeds session seq_len {}",
                self.seq_len
            )));
        }
        if prefix_tokens.len() < depth {
            return Err(Qwen4ModelError::InvalidSnapshot(format!(
                "prefix_tokens length {} < interior checkpoint depth {depth}",
                prefix_tokens.len()
            )));
        }
        let full_count = depth / QWEN4_KV_CHUNK_TOKENS;
        if chunk_ids.len() < full_count {
            return Err(Qwen4ModelError::InvalidSnapshot(format!(
                "chunk_ids length {} < full_count {full_count}",
                chunk_ids.len()
            )));
        }
        let mut ple_token_contexts = Vec::new();
        for (layer_idx, ple_opt) in self.ple_states.iter().enumerate() {
            if let Some(ple) = ple_opt {
                let ctx_len = ple.token_context.len();
                let mut ctx = vec![i64::from(ple.eos_token_id); ctx_len];
                if ctx_len > 0 && depth > 0 {
                    let take = depth.min(ctx_len);
                    let src = &prefix_tokens[depth - take..depth];
                    for (dst_slot, &tok) in ctx[ctx_len - take..].iter_mut().zip(src) {
                        *dst_slot = i64::from(tok);
                    }
                }
                ple_token_contexts.push((layer_idx, ctx));
            }
        }
        Ok(Qwen4GpuCaptureHostMeta {
            seq_len: depth,
            kv_format: self.kv_format,
            indexer_format: self.indexer_format,
            num_layers: self.layers.len(),
            compress_ratio: self.compress_ratio,
            positions: self.positions[..depth].to_vec(),
            ple_token_contexts,
            chunk_ids,
            existing_full,
        })
    }

    /// Capture lightweight host-only metadata needed to materialize a completed
    /// [`Qwen4GpuStateCapture`] on a background worker thread without reading
    /// any GPU buffers on the scheduler thread.
    pub fn capture_gpu_host_meta(
        &self,
        chunk_ids: Vec<[u64; 2]>,
        existing_full: Vec<([u64; 2], Arc<QsaKvChunk>)>,
    ) -> Result<Qwen4GpuCaptureHostMeta, Qwen4ModelError> {
        if self.spec_inflight_rows > 0 || self.has_pending_speculative_state() {
            return Err(Qwen4ModelError::InvalidSession(
                "flush pending speculative state before taking a Qwen4Session chunked snapshot"
                    .to_owned(),
            ));
        }
        let full_count = self.seq_len / QWEN4_KV_CHUNK_TOKENS;
        if chunk_ids.len() < full_count {
            return Err(Qwen4ModelError::InvalidSnapshot(format!(
                "chunk_ids length {} < full_count {full_count}",
                chunk_ids.len()
            )));
        }
        let mut ple_token_contexts = Vec::new();
        for (layer_idx, ple_opt) in self.ple_states.iter().enumerate() {
            if let Some(ple) = ple_opt {
                ple_token_contexts.push((layer_idx, ple.token_context.clone()));
            }
        }
        Ok(Qwen4GpuCaptureHostMeta {
            seq_len: self.seq_len,
            kv_format: self.kv_format,
            indexer_format: self.indexer_format,
            num_layers: self.layers.len(),
            compress_ratio: self.compress_ratio,
            positions: self.positions.clone(),
            ple_token_contexts,
            chunk_ids,
            existing_full,
        })
    }

    /// Materialize a [`Qwen4ChunkedSnapshot`] using GDN and PLE states already
    /// captured on GPU into `capture` during the enclosing prefill graph.
    pub fn snapshot_chunked_from_gpu_capture(
        &self,
        capture: &Qwen4GpuStateCapture,
        chunk_ids: &[[u64; 2]],
        existing_full: &[([u64; 2], Arc<QsaKvChunk>)],
    ) -> Result<Qwen4ChunkedSnapshot, Qwen4ModelError> {
        if self.spec_inflight_rows > 0 || self.has_pending_speculative_state() {
            return Err(Qwen4ModelError::InvalidSession(
                "flush pending speculative state before taking a Qwen4Session chunked snapshot"
                    .to_owned(),
            ));
        }
        let full_count = self.seq_len / QWEN4_KV_CHUNK_TOKENS;
        if chunk_ids.len() < full_count {
            return Err(Qwen4ModelError::InvalidSnapshot(format!(
                "chunk_ids length {} < full_count {full_count}",
                chunk_ids.len()
            )));
        }

        let staged = if capture.total_elems == 0 {
            Vec::new()
        } else {
            read_buffer_f32(&capture.staging_buf, capture.total_elems)?
        };

        let mut gdn_layers = Vec::with_capacity(capture.gdn_spans.len());
        for span in &capture.gdn_spans {
            let conv_state = if span.conv_elems == 0 {
                Vec::new()
            } else {
                staged[span.conv_elem_offset..span.conv_elem_offset + span.conv_elems].to_vec()
            };
            let recurrent_state = if span.rec_elems == 0 {
                Vec::new()
            } else {
                staged[span.rec_elem_offset..span.rec_elem_offset + span.rec_elems].to_vec()
            };
            gdn_layers.push(GdnSnapshotEntry {
                layer_idx: span.layer_idx,
                conv_state,
                recurrent_state,
            });
        }

        let mut ple_layers = Vec::with_capacity(capture.ple_spans.len());
        for span in &capture.ple_spans {
            let ple = self
                .ple_states
                .get(span.layer_idx)
                .and_then(Option::as_ref)
                .ok_or_else(|| {
                    Qwen4ModelError::InvalidSession(format!(
                        "missing PLE state at layer {} for GPU state capture",
                        span.layer_idx
                    ))
                })?;
            let conv_state = if span.conv_elems == 0 {
                Vec::new()
            } else {
                staged[span.conv_elem_offset..span.conv_elem_offset + span.conv_elems].to_vec()
            };
            ple_layers.push(PleSnapshotEntry {
                layer_idx: span.layer_idx,
                state: PleState {
                    token_context: ple.token_context.clone(),
                    conv_state,
                    conv_state_len: span.conv_state_len,
                    channels: span.channels,
                },
            });
        }

        self.snapshot_qsa_chunks_into(gdn_layers, ple_layers, chunk_ids, existing_full)
    }

    /// Materialize a [`Qwen4ChunkedSnapshot`] (with `gdn_layers` empty) plus
    /// GPU-quantized block-32 INT8 GDN recurrent entries directly from an
    /// INT8-enabled [`Qwen4GpuStateCapture`], avoiding both 62.9 MiB FP32
    /// readback and single-threaded CPU `quantize_i8_b32_layer`.
    pub fn snapshot_chunked_i8_from_gpu_capture(
        &self,
        capture: &Qwen4GpuStateCapture,
        chunk_ids: &[[u64; 2]],
        existing_full: &[([u64; 2], Arc<QsaKvChunk>)],
    ) -> Result<(Qwen4ChunkedSnapshot, Vec<GdnInt8SnapshotEntry>), Qwen4ModelError> {
        let Some(i8_buf) = capture.gdn_i8_buf.as_ref() else {
            return Err(Qwen4ModelError::InvalidSession(
                "GPU state capture is not configured for INT8 GDN quantization".to_owned(),
            ));
        };
        if self.spec_inflight_rows > 0 || self.has_pending_speculative_state() {
            return Err(Qwen4ModelError::InvalidSession(
                "flush pending speculative state before taking a Qwen4Session chunked snapshot"
                    .to_owned(),
            ));
        }
        let full_count = self.seq_len / QWEN4_KV_CHUNK_TOKENS;
        if chunk_ids.len() < full_count {
            return Err(Qwen4ModelError::InvalidSnapshot(format!(
                "chunk_ids length {} < full_count {full_count}",
                chunk_ids.len()
            )));
        }

        let staged = if capture.total_elems == 0 {
            Vec::new()
        } else {
            read_buffer_f32(&capture.staging_buf, capture.total_elems)?
        };
        let staged_i8 = if capture.gdn_i8_total_bytes == 0 {
            Vec::new()
        } else {
            i8_buf.read_range(0, capture.gdn_i8_total_bytes)?
        };

        let mut gdn_i8_layers = Vec::with_capacity(capture.gdn_spans.len());
        for span in &capture.gdn_spans {
            let conv_state = if span.conv_elems == 0 {
                Vec::new()
            } else {
                staged[span.conv_elem_offset..span.conv_elem_offset + span.conv_elems].to_vec()
            };
            let recurrent_i8_b32 = if span.rec_i8_bytes == 0 {
                Vec::new()
            } else {
                staged_i8[span.rec_i8_byte_offset..span.rec_i8_byte_offset + span.rec_i8_bytes]
                    .to_vec()
            };
            gdn_i8_layers.push(GdnInt8SnapshotEntry {
                layer_idx: span.layer_idx,
                conv_state,
                recurrent_elems: span.rec_elems,
                recurrent_i8_b32,
            });
        }

        let mut ple_layers = Vec::with_capacity(capture.ple_spans.len());
        for span in &capture.ple_spans {
            let ple = self
                .ple_states
                .get(span.layer_idx)
                .and_then(Option::as_ref)
                .ok_or_else(|| {
                    Qwen4ModelError::InvalidSession(format!(
                        "missing PLE state at layer {} for GPU state capture",
                        span.layer_idx
                    ))
                })?;
            let conv_state = if span.conv_elems == 0 {
                Vec::new()
            } else {
                staged[span.conv_elem_offset..span.conv_elem_offset + span.conv_elems].to_vec()
            };
            ple_layers.push(PleSnapshotEntry {
                layer_idx: span.layer_idx,
                state: PleState {
                    token_context: ple.token_context.clone(),
                    conv_state,
                    conv_state_len: span.conv_state_len,
                    channels: span.channels,
                },
            });
        }

        let snap =
            self.snapshot_qsa_chunks_into(Vec::new(), ple_layers, chunk_ids, existing_full)?;
        Ok((snap, gdn_i8_layers))
    }

    /// Capture an immutable CPU snapshot of all GDN, QSA KV/indexer, and PLE states.
    pub fn snapshot(&self) -> Result<Qwen4SessionSnapshot, Qwen4ModelError> {
        if self.spec_inflight_rows > 0 || self.has_pending_speculative_state() {
            return Err(Qwen4ModelError::InvalidSession(
                "flush pending speculative state before taking a Qwen4Session snapshot".to_owned(),
            ));
        }
        self.flush_pending_i8_gdn_restore_ref()?;
        let mut gdn_layers = Vec::new();
        let mut qsa_layers = Vec::new();
        let mut ple_layers = Vec::new();

        for (layer_idx, layer) in self.layers.iter().enumerate() {
            match layer {
                LayerSessionState::Gdn(gdn) => {
                    let conv_elems = gdn.conv_state_len * gdn.conv_dim;
                    let conv_state = if conv_elems == 0 {
                        Vec::new()
                    } else {
                        read_buffer_f32(gdn.active_conv_state(), conv_elems)?
                    };
                    let recurrent_state =
                        read_buffer_f32(&gdn.recurrent_state, gdn.recurrent_elems)?;
                    gdn_layers.push(GdnSnapshotEntry {
                        layer_idx,
                        conv_state,
                        recurrent_state,
                    });
                }
                LayerSessionState::Qsa(qsa) => {
                    let active_kv_bytes = self.seq_len * qsa.kv_row_bytes;
                    let k_bytes = if active_kv_bytes == 0 {
                        Vec::new()
                    } else {
                        qsa.k_cache.read_range(0, active_kv_bytes)?
                    };
                    let v_bytes = if active_kv_bytes == 0 {
                        Vec::new()
                    } else {
                        qsa.v_cache.read_range(0, active_kv_bytes)?
                    };
                    let indexer = match qsa.indexer_format {
                        QsaIndexerFormat::Fp32 => {
                            let raw_keys = if self.seq_len == 0 {
                                Vec::new()
                            } else {
                                read_buffer_f32(
                                    qsa.indexer_raw_keys.buffer(),
                                    self.seq_len * qsa.indexer_head_dim,
                                )?
                            };
                            let pooled_keys = if qsa.indexer_complete_blocks == 0 {
                                Vec::new()
                            } else {
                                read_buffer_f32(
                                    qsa.indexer_pooled_keys.buffer(),
                                    qsa.indexer_complete_blocks * qsa.indexer_head_dim,
                                )?
                            };
                            QsaIndexerSnapshotState::Fp32(QsaIndexerState {
                                head_dim: qsa.indexer_head_dim,
                                compress_ratio: qsa.indexer_compress_ratio,
                                raw_keys,
                                positions: self.positions.clone(),
                                pooled_keys,
                            })
                        }
                        QsaIndexerFormat::Bf16 => {
                            let raw_keys = if self.seq_len == 0 {
                                Vec::new()
                            } else {
                                read_buffer_u16(
                                    qsa.indexer_raw_keys.buffer(),
                                    self.seq_len * qsa.indexer_head_dim,
                                )?
                            };
                            let pooled_keys = if qsa.indexer_complete_blocks == 0 {
                                Vec::new()
                            } else {
                                read_buffer_u16(
                                    qsa.indexer_pooled_keys.buffer(),
                                    qsa.indexer_complete_blocks * qsa.indexer_head_dim,
                                )?
                            };
                            QsaIndexerSnapshotState::Bf16(QsaIndexerBf16State {
                                head_dim: qsa.indexer_head_dim,
                                compress_ratio: qsa.indexer_compress_ratio,
                                raw_keys,
                                positions: self.positions.clone(),
                                pooled_keys,
                            })
                        }
                    };
                    qsa_layers.push(QsaSnapshotEntry {
                        layer_idx,
                        k_bytes,
                        v_bytes,
                        indexer,
                    });
                }
            }
        }

        for (layer_idx, ple_opt) in self.ple_states.iter().enumerate() {
            if let Some(ple) = ple_opt {
                let conv_elems = ple.conv_state_len * ple.channels;
                let conv_state = if conv_elems == 0 {
                    Vec::new()
                } else {
                    read_buffer_f32(&ple.conv_state, conv_elems)?
                };
                ple_layers.push(PleSnapshotEntry {
                    layer_idx,
                    state: PleState {
                        token_context: ple.token_context.clone(),
                        conv_state,
                        conv_state_len: ple.conv_state_len,
                        channels: ple.channels,
                    },
                });
            }
        }

        Ok(Qwen4SessionSnapshot {
            seq_len: self.seq_len,
            kv_format: self.kv_format,
            num_layers: self.layers.len(),
            positions: self.positions.clone(),
            gdn_layers,
            qsa_layers,
            ple_layers,
        })
    }

    /// Restore all GPU and host states from `snap`.
    pub fn restore(&mut self, snap: &Qwen4SessionSnapshot) -> Result<(), Qwen4ModelError> {
        if snap.num_layers != self.layers.len() {
            return Err(Qwen4ModelError::InvalidSnapshot(format!(
                "layer count mismatch: snapshot has {}, session has {}",
                snap.num_layers,
                self.layers.len()
            )));
        }
        if snap.kv_format != self.kv_format {
            return Err(Qwen4ModelError::InvalidSnapshot(format!(
                "kv_format mismatch: snapshot is {}, session is {}",
                snap.kv_format.as_str(),
                self.kv_format.as_str()
            )));
        }
        if snap.seq_len > self.max_context {
            return Err(Qwen4ModelError::InvalidSnapshot(format!(
                "snapshot seq_len {} exceeds session max_context {}",
                snap.seq_len, self.max_context
            )));
        }
        if snap.positions.len() != snap.seq_len {
            return Err(Qwen4ModelError::InvalidSnapshot(format!(
                "snapshot positions length {} != seq_len {}",
                snap.positions.len(),
                snap.seq_len
            )));
        }

        // Validate every entry before mutating session state.
        let mut expected_gdn = 0usize;
        let mut expected_qsa = 0usize;
        for layer in &self.layers {
            match layer {
                LayerSessionState::Gdn(_) => expected_gdn += 1,
                LayerSessionState::Qsa(_) => expected_qsa += 1,
            }
        }
        let expected_ple = self.ple_states.iter().filter(|p| p.is_some()).count();
        if snap.gdn_layers.len() != expected_gdn
            || snap.qsa_layers.len() != expected_qsa
            || snap.ple_layers.len() != expected_ple
        {
            return Err(Qwen4ModelError::InvalidSnapshot(
                "snapshot layer entry counts do not match session architecture".to_owned(),
            ));
        }

        for entry in &snap.gdn_layers {
            match self.layers.get(entry.layer_idx) {
                Some(LayerSessionState::Gdn(gdn)) => {
                    if entry.conv_state.len() != gdn.conv_state_len * gdn.conv_dim
                        || entry.recurrent_state.len() != gdn.recurrent_elems
                    {
                        return Err(Qwen4ModelError::InvalidSnapshot(format!(
                            "GDN state size mismatch at layer {}",
                            entry.layer_idx
                        )));
                    }
                }
                _ => {
                    return Err(Qwen4ModelError::InvalidSnapshot(format!(
                        "snapshot GDN entry at non-GDN layer {}",
                        entry.layer_idx
                    )));
                }
            }
        }
        for entry in &snap.qsa_layers {
            match self.layers.get(entry.layer_idx) {
                Some(LayerSessionState::Qsa(qsa)) => {
                    let need_kv = snap.seq_len * qsa.kv_row_bytes;
                    let expected_blocks = snap.seq_len / qsa.indexer_compress_ratio;
                    let idx_matches = match (&entry.indexer, qsa.indexer_format) {
                        (QsaIndexerSnapshotState::Fp32(st), QsaIndexerFormat::Fp32) => {
                            st.head_dim == qsa.indexer_head_dim
                                && st.compress_ratio == qsa.indexer_compress_ratio
                                && st.raw_keys.len() == snap.seq_len * qsa.indexer_head_dim
                                && st.pooled_keys.len() == expected_blocks * qsa.indexer_head_dim
                        }
                        (QsaIndexerSnapshotState::Bf16(st), QsaIndexerFormat::Bf16) => {
                            st.head_dim == qsa.indexer_head_dim
                                && st.compress_ratio == qsa.indexer_compress_ratio
                                && st.raw_keys.len() == snap.seq_len * qsa.indexer_head_dim
                                && st.pooled_keys.len() == expected_blocks * qsa.indexer_head_dim
                        }
                        _ => false,
                    };
                    if entry.k_bytes.len() != need_kv
                        || entry.v_bytes.len() != need_kv
                        || !idx_matches
                    {
                        return Err(Qwen4ModelError::InvalidSnapshot(format!(
                            "QSA state size or indexer format mismatch at layer {}",
                            entry.layer_idx
                        )));
                    }
                }
                _ => {
                    return Err(Qwen4ModelError::InvalidSnapshot(format!(
                        "snapshot QSA entry at non-QSA layer {}",
                        entry.layer_idx
                    )));
                }
            }
        }
        for entry in &snap.ple_layers {
            match self
                .ple_states
                .get(entry.layer_idx)
                .and_then(Option::as_ref)
            {
                Some(ple) => {
                    if entry.state.token_context.len() != ple.token_context.len()
                        || entry.state.conv_state_len != ple.conv_state_len
                        || entry.state.channels != ple.channels
                        || entry.state.conv_state.len() != ple.conv_state_len * ple.channels
                    {
                        return Err(Qwen4ModelError::InvalidSnapshot(format!(
                            "PLE state size mismatch at layer {}",
                            entry.layer_idx
                        )));
                    }
                }
                None => {
                    return Err(Qwen4ModelError::InvalidSnapshot(format!(
                        "snapshot PLE entry at non-PLE layer {}",
                        entry.layer_idx
                    )));
                }
            }
        }

        // All checks passed; reset released pages, lease required pages, and write states cleanly.
        self.reset();
        self.ensure_capacity(snap.seq_len)?;
        self.seq_len = snap.seq_len;
        self.positions = snap.positions.clone();

        if !self.positions.is_empty() {
            let pos_bytes = positions_to_le_bytes(&self.positions);
            self.positions_buf.write_range(0, &pos_bytes)?;

            let complete_blocks = self.seq_len / self.compress_ratio;
            if complete_blocks > 0 {
                let blk_pos: Vec<[i32; 3]> = (0..complete_blocks)
                    .map(|b| self.positions[b * self.compress_ratio])
                    .collect();
                let blk_bytes = positions_to_le_bytes(&blk_pos);
                self.block_positions_buf.write_range(0, &blk_bytes)?;
            }
        }

        for entry in &snap.gdn_layers {
            if let LayerSessionState::Gdn(gdn) = &mut self.layers[entry.layer_idx] {
                gdn.write_conv_state_f32(&entry.conv_state)?;
                gdn.recurrent_state.write_f32(&entry.recurrent_state)?;
            }
        }
        for entry in &snap.qsa_layers {
            if let LayerSessionState::Qsa(qsa) = &mut self.layers[entry.layer_idx] {
                if !entry.k_bytes.is_empty() {
                    qsa.k_cache.write_range(0, &entry.k_bytes)?;
                    qsa.v_cache.write_range(0, &entry.v_bytes)?;
                }
                match &entry.indexer {
                    QsaIndexerSnapshotState::Fp32(st) => {
                        if !st.raw_keys.is_empty() {
                            qsa.indexer_raw_keys
                                .write_range(0, &f32_to_le_bytes(&st.raw_keys))?;
                        }
                        if !st.pooled_keys.is_empty() {
                            qsa.indexer_pooled_keys
                                .write_range(0, &f32_to_le_bytes(&st.pooled_keys))?;
                        }
                    }
                    QsaIndexerSnapshotState::Bf16(st) => {
                        if !st.raw_keys.is_empty() {
                            qsa.indexer_raw_keys
                                .write_range(0, &u16_to_le_bytes(&st.raw_keys))?;
                        }
                        if !st.pooled_keys.is_empty() {
                            qsa.indexer_pooled_keys
                                .write_range(0, &u16_to_le_bytes(&st.pooled_keys))?;
                        }
                    }
                }
                qsa.indexer_complete_blocks = snap.seq_len / qsa.indexer_compress_ratio;
            }
        }
        for entry in &snap.ple_layers {
            if let Some(ple) = self.ple_states[entry.layer_idx].as_mut() {
                ple.token_context
                    .copy_from_slice(&entry.state.token_context);
                if !entry.state.conv_state.is_empty() {
                    ple.conv_state.write_f32(&entry.state.conv_state)?;
                }
            }
        }
        Ok(())
    }

    /// Capture an incremental, chunk-shared snapshot of this session.
    ///
    /// Complete [`QWEN4_KV_CHUNK_TOKENS`] chunks whose 128-bit prefix ID matches
    /// `existing_full[c].0` are shared via `Arc::clone` without reading GPU memory.
    pub fn snapshot_chunked(
        &self,
        chunk_ids: &[[u64; 2]],
        existing_full: &[([u64; 2], Arc<QsaKvChunk>)],
    ) -> Result<Qwen4ChunkedSnapshot, Qwen4ModelError> {
        if self.spec_inflight_rows > 0 || self.has_pending_speculative_state() {
            return Err(Qwen4ModelError::InvalidSession(
                "flush pending speculative state before taking a Qwen4Session chunked snapshot"
                    .to_owned(),
            ));
        }
        self.flush_pending_i8_gdn_restore_ref()?;
        let full_count = self.seq_len / QWEN4_KV_CHUNK_TOKENS;
        if chunk_ids.len() < full_count {
            return Err(Qwen4ModelError::InvalidSnapshot(format!(
                "chunk_ids length {} < full_count {full_count}",
                chunk_ids.len()
            )));
        }

        let mut gdn_layers = Vec::new();
        for (layer_idx, layer) in self.layers.iter().enumerate() {
            if let LayerSessionState::Gdn(gdn) = layer {
                let conv_elems = gdn.conv_state_len * gdn.conv_dim;
                let conv_state = if conv_elems == 0 {
                    Vec::new()
                } else {
                    read_buffer_f32(gdn.active_conv_state(), conv_elems)?
                };
                let recurrent_state = read_buffer_f32(&gdn.recurrent_state, gdn.recurrent_elems)?;
                gdn_layers.push(GdnSnapshotEntry {
                    layer_idx,
                    conv_state,
                    recurrent_state,
                });
            }
        }

        let mut ple_layers = Vec::new();
        for (layer_idx, ple_opt) in self.ple_states.iter().enumerate() {
            if let Some(ple) = ple_opt {
                let conv_elems = ple.conv_state_len * ple.channels;
                let conv_state = if conv_elems == 0 {
                    Vec::new()
                } else {
                    read_buffer_f32(&ple.conv_state, conv_elems)?
                };
                ple_layers.push(PleSnapshotEntry {
                    layer_idx,
                    state: PleState {
                        token_context: ple.token_context.clone(),
                        conv_state,
                        conv_state_len: ple.conv_state_len,
                        channels: ple.channels,
                    },
                });
            }
        }

        self.snapshot_qsa_chunks_into(gdn_layers, ple_layers, chunk_ids, existing_full)
    }

    fn snapshot_qsa_chunks_into(
        &self,
        gdn_layers: Vec<GdnSnapshotEntry>,
        ple_layers: Vec<PleSnapshotEntry>,
        chunk_ids: &[[u64; 2]],
        existing_full: &[([u64; 2], Arc<QsaKvChunk>)],
    ) -> Result<Qwen4ChunkedSnapshot, Qwen4ModelError> {
        let full_count = self.seq_len / QWEN4_KV_CHUNK_TOKENS;
        let qsa_refs: Vec<&QsaSessionState> = self
            .layers
            .iter()
            .filter_map(|layer| match layer {
                LayerSessionState::Qsa(qsa) => Some(qsa),
                LayerSessionState::Gdn(_) => None,
            })
            .collect();

        let read_qsa_span =
            |start_tok: usize, tok_count: usize| -> Result<QsaKvChunk, Qwen4ModelError> {
                let mut k_layers = Vec::with_capacity(qsa_refs.len());
                let mut v_layers = Vec::with_capacity(qsa_refs.len());
                let mut pooled_layers = Vec::with_capacity(qsa_refs.len());
                let start_blk = start_tok / self.compress_ratio;
                let end_blk = (start_tok + tok_count) / self.compress_ratio;
                let blk_count = end_blk.saturating_sub(start_blk);
                for qsa in &qsa_refs {
                    let kv_off = start_tok * qsa.kv_row_bytes;
                    let kv_len = tok_count * qsa.kv_row_bytes;
                    k_layers.push(qsa.k_cache.read_range(kv_off, kv_len)?);
                    v_layers.push(qsa.v_cache.read_range(kv_off, kv_len)?);
                    let blk_row_bytes = qsa.indexer_head_dim * self.indexer_format.elem_bytes();
                    let p_off = start_blk * blk_row_bytes;
                    let p_len = blk_count * blk_row_bytes;
                    if p_len > 0 {
                        pooled_layers.push(qsa.indexer_pooled_keys.read_range(p_off, p_len)?);
                    } else {
                        pooled_layers.push(Vec::new());
                    }
                }
                Ok(QsaKvChunk {
                    token_count: tok_count,
                    kv_format: self.kv_format,
                    indexer_format: self.indexer_format,
                    k_layers,
                    v_layers,
                    pooled_layers,
                })
            };

        let mut full_chunks = Vec::with_capacity(full_count);
        for (c, &cid) in chunk_ids.iter().take(full_count).enumerate() {
            if let Some((ex_id, ex_arc)) = existing_full.get(c) {
                if *ex_id == cid
                    && ex_arc.token_count == QWEN4_KV_CHUNK_TOKENS
                    && ex_arc.kv_format == self.kv_format
                    && ex_arc.indexer_format == self.indexer_format
                {
                    full_chunks.push((cid, Arc::clone(ex_arc)));
                    continue;
                }
            }
            let chunk = read_qsa_span(c * QWEN4_KV_CHUNK_TOKENS, QWEN4_KV_CHUNK_TOKENS)?;
            full_chunks.push((cid, Arc::new(chunk)));
        }

        let tail_start = full_count * QWEN4_KV_CHUNK_TOKENS;
        let tail_tokens = self.seq_len.saturating_sub(tail_start);
        let tail_chunk = if tail_tokens > 0 {
            Some(read_qsa_span(tail_start, tail_tokens)?)
        } else {
            None
        };

        let complete_blocks = self.seq_len / self.compress_ratio;
        let tail_raw_start = complete_blocks * self.compress_ratio;
        let tail_raw_rows = self.seq_len.saturating_sub(tail_raw_start);
        let mut qsa_tail_raw_keys = Vec::with_capacity(qsa_refs.len());
        for qsa in &qsa_refs {
            if tail_raw_rows == 0 {
                qsa_tail_raw_keys.push(Vec::new());
            } else {
                let row_bytes = qsa.indexer_head_dim * self.indexer_format.elem_bytes();
                let raw_bytes = qsa
                    .indexer_raw_keys
                    .read_range(tail_raw_start * row_bytes, tail_raw_rows * row_bytes)?;
                let mut vals = Vec::with_capacity(tail_raw_rows * qsa.indexer_head_dim);
                match self.indexer_format {
                    QsaIndexerFormat::Fp32 => {
                        for b in raw_bytes.as_chunks::<4>().0 {
                            vals.push(f32::from_le_bytes(*b));
                        }
                    }
                    QsaIndexerFormat::Bf16 => {
                        for b in raw_bytes.as_chunks::<2>().0 {
                            vals.push(bf16_to_f32(u16::from_le_bytes(*b)));
                        }
                    }
                }
                qsa_tail_raw_keys.push(vals);
            }
        }

        Ok(Qwen4ChunkedSnapshot {
            seq_len: self.seq_len,
            kv_format: self.kv_format,
            indexer_format: self.indexer_format,
            num_layers: self.layers.len(),
            compress_ratio: self.compress_ratio,
            positions: self.positions.clone(),
            gdn_layers,
            ple_layers,
            full_chunks,
            tail_chunk,
            qsa_tail_raw_keys,
        })
    }

    /// Delta-restore GPU and host states from a [`Qwen4ChunkedSnapshot`].
    ///
    /// Leading complete chunks already matching `self.resident_chunk_ids` are
    /// skipped with zero GPU/host copies. When `gdn_override` is `Some`, it is
    /// written in place of `snap.gdn_layers` (avoiding cloning `snap` for INT8
    /// GDN decompression).
    pub fn restore_chunked(
        &mut self,
        snap: &Qwen4ChunkedSnapshot,
        gdn_override: Option<&[GdnSnapshotEntry]>,
    ) -> Result<(), Qwen4ModelError> {
        if snap.num_layers != self.layers.len() {
            return Err(Qwen4ModelError::InvalidSnapshot(format!(
                "layer count mismatch: snapshot has {}, session has {}",
                snap.num_layers,
                self.layers.len()
            )));
        }
        if snap.kv_format != self.kv_format {
            return Err(Qwen4ModelError::InvalidSnapshot(format!(
                "kv_format mismatch: snapshot is {}, session is {}",
                snap.kv_format.as_str(),
                self.kv_format.as_str()
            )));
        }
        if snap.indexer_format != self.indexer_format {
            return Err(Qwen4ModelError::InvalidSnapshot(format!(
                "indexer_format mismatch: snapshot is {}, session is {}",
                snap.indexer_format.as_str(),
                self.indexer_format.as_str()
            )));
        }
        if snap.compress_ratio != self.compress_ratio {
            return Err(Qwen4ModelError::InvalidSnapshot(format!(
                "compress_ratio mismatch: snapshot {}, session {}",
                snap.compress_ratio, self.compress_ratio
            )));
        }
        if snap.seq_len > self.max_context {
            return Err(Qwen4ModelError::InvalidSnapshot(format!(
                "snapshot seq_len {} exceeds session max_context {}",
                snap.seq_len, self.max_context
            )));
        }
        if snap.positions.len() != snap.seq_len {
            return Err(Qwen4ModelError::InvalidSnapshot(format!(
                "snapshot positions length {} != seq_len {}",
                snap.positions.len(),
                snap.seq_len
            )));
        }

        let gdn_slice = gdn_override.unwrap_or(&snap.gdn_layers);
        let mut expected_gdn = 0usize;
        let mut expected_qsa = 0usize;
        for layer in &self.layers {
            match layer {
                LayerSessionState::Gdn(_) => expected_gdn += 1,
                LayerSessionState::Qsa(_) => expected_qsa += 1,
            }
        }
        let expected_ple = self.ple_states.iter().filter(|p| p.is_some()).count();
        if gdn_slice.len() != expected_gdn
            || snap.ple_layers.len() != expected_ple
            || snap.qsa_tail_raw_keys.len() != expected_qsa
        {
            return Err(Qwen4ModelError::InvalidSnapshot(
                "chunked snapshot layer entry counts do not match session architecture".to_owned(),
            ));
        }

        let expected_full = snap.seq_len / QWEN4_KV_CHUNK_TOKENS;
        let expected_tail = snap.seq_len % QWEN4_KV_CHUNK_TOKENS;
        if snap.full_chunks.len() != expected_full
            || snap.tail_chunk.as_ref().map_or(0, |t| t.token_count) != expected_tail
        {
            return Err(Qwen4ModelError::InvalidSnapshot(
                "chunked snapshot chunk token totals do not match seq_len".to_owned(),
            ));
        }

        // Validate GDN, PLE, and QSA chunk dimensions before mutating session state.
        for entry in gdn_slice {
            match self.layers.get(entry.layer_idx) {
                Some(LayerSessionState::Gdn(gdn)) => {
                    if entry.conv_state.len() != gdn.conv_state_len * gdn.conv_dim
                        || entry.recurrent_state.len() != gdn.recurrent_elems
                    {
                        return Err(Qwen4ModelError::InvalidSnapshot(format!(
                            "GDN state size mismatch at layer {}",
                            entry.layer_idx
                        )));
                    }
                }
                _ => {
                    return Err(Qwen4ModelError::InvalidSnapshot(format!(
                        "chunked snapshot GDN entry at non-GDN layer {}",
                        entry.layer_idx
                    )));
                }
            }
        }
        for entry in &snap.ple_layers {
            match self
                .ple_states
                .get(entry.layer_idx)
                .and_then(Option::as_ref)
            {
                Some(ple) => {
                    if entry.state.token_context.len() != ple.token_context.len()
                        || entry.state.conv_state_len != ple.conv_state_len
                        || entry.state.channels != ple.channels
                        || entry.state.conv_state.len() != ple.conv_state_len * ple.channels
                    {
                        return Err(Qwen4ModelError::InvalidSnapshot(format!(
                            "PLE state size mismatch at layer {}",
                            entry.layer_idx
                        )));
                    }
                }
                None => {
                    return Err(Qwen4ModelError::InvalidSnapshot(format!(
                        "chunked snapshot PLE entry at non-PLE layer {}",
                        entry.layer_idx
                    )));
                }
            }
        }
        let validate_chunk =
            |chunk: &QsaKvChunk, start_tok: usize| -> Result<(), Qwen4ModelError> {
                if chunk.kv_format != self.kv_format
                    || chunk.indexer_format != self.indexer_format
                    || chunk.k_layers.len() != expected_qsa
                    || chunk.v_layers.len() != expected_qsa
                    || chunk.pooled_layers.len() != expected_qsa
                {
                    return Err(Qwen4ModelError::InvalidSnapshot(
                        "QSA chunk layer count, kv_format, or indexer_format mismatch".to_owned(),
                    ));
                }
                let blk_count = ((start_tok + chunk.token_count) / self.compress_ratio)
                    .saturating_sub(start_tok / self.compress_ratio);
                let mut q_idx = 0usize;
                for layer in &self.layers {
                    if let LayerSessionState::Qsa(qsa) = layer {
                        let need_kv = chunk.token_count * qsa.kv_row_bytes;
                        let need_pooled =
                            blk_count * qsa.indexer_head_dim * self.indexer_format.elem_bytes();
                        if chunk.k_layers[q_idx].len() != need_kv
                            || chunk.v_layers[q_idx].len() != need_kv
                            || chunk.pooled_layers[q_idx].len() != need_pooled
                        {
                            return Err(Qwen4ModelError::InvalidSnapshot(format!(
                                "QSA chunk byte mismatch at qsa_idx {q_idx}"
                            )));
                        }
                        q_idx += 1;
                    }
                }
                Ok(())
            };
        for (c, (_, chunk)) in snap.full_chunks.iter().enumerate() {
            if chunk.token_count != QWEN4_KV_CHUNK_TOKENS {
                return Err(Qwen4ModelError::InvalidSnapshot(format!(
                    "full chunk {c} has token_count {} != {QWEN4_KV_CHUNK_TOKENS}",
                    chunk.token_count
                )));
            }
            validate_chunk(chunk, c * QWEN4_KV_CHUNK_TOKENS)?;
        }
        if let Some(tail) = &snap.tail_chunk {
            validate_chunk(tail, expected_full * QWEN4_KV_CHUNK_TOKENS)?;
        }
        let tail_raw_rows = snap.seq_len % self.compress_ratio;
        {
            let mut q_idx = 0usize;
            for layer in &self.layers {
                if let LayerSessionState::Qsa(qsa) = layer {
                    if snap.qsa_tail_raw_keys[q_idx].len() != tail_raw_rows * qsa.indexer_head_dim {
                        return Err(Qwen4ModelError::InvalidSnapshot(format!(
                            "QSA tail raw_keys mismatch at qsa_idx {q_idx}"
                        )));
                    }
                    q_idx += 1;
                }
            }
        }

        // Grow capacity if needed while preserving matching resident chunks!
        self.ensure_capacity(snap.seq_len)?;

        // Compute longest matching prefix of full chunks already resident in GPU memory.
        let matched_full = self
            .resident_chunk_ids
            .iter()
            .zip(snap.full_chunks.iter())
            .take_while(|(res_id, (snap_id, _))| *res_id == snap_id)
            .count();
        let matched_tokens = matched_full * QWEN4_KV_CHUNK_TOKENS;

        // Clear lightweight speculative bookkeeping (never zeroes 128K QSA buffers!).
        self.pending_i8_gdn_restore.clear();
        self.spec_gdn_pending_rows = 0;
        self.spec_gdn_active = 0;
        self.spec_inflight_rows = 0;
        self.spec_step_positions.clear();
        self.pending_tree_compaction = None;
        for ple in self.ple_states.iter_mut().flatten() {
            if let Some(backup) = ple.spec_backup.as_mut() {
                backup.pending_rewind_keep = None;
                backup.step_tokens.clear();
            }
        }

        self.seq_len = snap.seq_len;
        self.positions.clear();
        self.positions.extend_from_slice(&snap.positions);

        if snap.seq_len > matched_tokens {
            let pos_bytes = positions_to_le_bytes(&self.positions[matched_tokens..snap.seq_len]);
            self.positions_buf
                .write_range(matched_tokens * 12, &pos_bytes)?;

            let matched_blocks = matched_tokens / self.compress_ratio;
            let complete_blocks = snap.seq_len / self.compress_ratio;
            if complete_blocks > matched_blocks {
                let blk_pos: Vec<[i32; 3]> = (matched_blocks..complete_blocks)
                    .map(|b| self.positions[b * self.compress_ratio])
                    .collect();
                let blk_bytes = positions_to_le_bytes(&blk_pos);
                self.block_positions_buf
                    .write_range(matched_blocks * 12, &blk_bytes)?;
            }
        }

        for entry in gdn_slice {
            if let LayerSessionState::Gdn(gdn) = &mut self.layers[entry.layer_idx] {
                gdn.write_conv_state_f32(&entry.conv_state)?;
                gdn.recurrent_state.write_f32(&entry.recurrent_state)?;
            }
        }

        let complete_blocks = snap.seq_len / self.compress_ratio;
        let tail_raw_start = complete_blocks * self.compress_ratio;
        let idx_elem_bytes = self.indexer_format.elem_bytes();
        let mut q_idx = 0usize;
        for layer in &mut self.layers {
            if let LayerSessionState::Qsa(qsa) = layer {
                // Copy ONLY mismatched full chunks (`matched_full..full_chunks.len()`).
                for (c, (_, chunk)) in snap.full_chunks.iter().enumerate().skip(matched_full) {
                    let tok_off = c * QWEN4_KV_CHUNK_TOKENS;
                    let kv_off = tok_off * qsa.kv_row_bytes;
                    qsa.k_cache.write_range(kv_off, &chunk.k_layers[q_idx])?;
                    qsa.v_cache.write_range(kv_off, &chunk.v_layers[q_idx])?;
                    let blk_off =
                        (tok_off / self.compress_ratio) * qsa.indexer_head_dim * idx_elem_bytes;
                    if !chunk.pooled_layers[q_idx].is_empty() {
                        qsa.indexer_pooled_keys
                            .write_range(blk_off, &chunk.pooled_layers[q_idx])?;
                    }
                }
                if let Some(tail) = &snap.tail_chunk {
                    let tok_off = expected_full * QWEN4_KV_CHUNK_TOKENS;
                    let kv_off = tok_off * qsa.kv_row_bytes;
                    qsa.k_cache.write_range(kv_off, &tail.k_layers[q_idx])?;
                    qsa.v_cache.write_range(kv_off, &tail.v_layers[q_idx])?;
                    if !tail.pooled_layers[q_idx].is_empty() {
                        let blk_off =
                            (tok_off / self.compress_ratio) * qsa.indexer_head_dim * idx_elem_bytes;
                        qsa.indexer_pooled_keys
                            .write_range(blk_off, &tail.pooled_layers[q_idx])?;
                    }
                }
                if !snap.qsa_tail_raw_keys[q_idx].is_empty() {
                    let raw_off = tail_raw_start * qsa.indexer_head_dim * idx_elem_bytes;
                    match self.indexer_format {
                        QsaIndexerFormat::Fp32 => {
                            qsa.indexer_raw_keys.write_range(
                                raw_off,
                                &f32_to_le_bytes(&snap.qsa_tail_raw_keys[q_idx]),
                            )?;
                        }
                        QsaIndexerFormat::Bf16 => {
                            let bf16_vals: Vec<u16> = snap.qsa_tail_raw_keys[q_idx]
                                .iter()
                                .map(|&v| f32_to_bf16_rne(v))
                                .collect();
                            qsa.indexer_raw_keys
                                .write_range(raw_off, &u16_to_le_bytes(&bf16_vals))?;
                        }
                    }
                }
                qsa.indexer_complete_blocks = complete_blocks;
                q_idx += 1;
            }
        }

        for entry in &snap.ple_layers {
            if let Some(ple) = self.ple_states[entry.layer_idx].as_mut() {
                ple.token_context
                    .copy_from_slice(&entry.state.token_context);
                if !entry.state.conv_state.is_empty() {
                    ple.conv_state.write_f32(&entry.state.conv_state)?;
                }
            }
        }

        self.resident_chunk_ids.clear();
        self.resident_chunk_ids
            .extend(snap.full_chunks.iter().map(|(id, _)| *id));
        self.release_pages_above(snap.seq_len);
        Ok(())
    }

    /// Returns `true` when this session has staged block-32 INT8 GDN recurrent
    /// blobs waiting to be dequantized on GPU at the start of the next forward pass.
    pub fn has_pending_i8_gdn_restore(&self) -> bool {
        !self.pending_i8_gdn_restore.is_empty()
    }

    fn encode_pending_i8_gdn_restore_ref(&self, enc: &Encoder<'_>) -> Result<(), Qwen4ModelError> {
        if self.pending_i8_gdn_restore.is_empty() {
            return Ok(());
        }
        let Some(staging_ref) = self.i8_gdn_restore_buf.as_ref() else {
            return Err(Qwen4ModelError::InvalidSession(
                "pending INT8 GDN restore missing staging buffer".to_owned(),
            ));
        };
        enc.with_concurrent(|| -> Result<(), GpuError> {
            for &(layer_idx, off, stride) in &self.pending_i8_gdn_restore {
                if let LayerSessionState::Gdn(gdn) = &self.layers[layer_idx] {
                    if gdn.recurrent_elems > 0 {
                        let shape = StateCodecShape {
                            layers: 1,
                            elements_per_layer: gdn.recurrent_elems,
                            state_layer_bytes: gdn.recurrent_elems * size_of::<f32>(),
                            encoded_layer_bytes: stride,
                        };
                        encode_state_codec_dequantize_i8_b32(
                            enc,
                            shape,
                            staging_ref,
                            off,
                            &gdn.recurrent_state,
                            0,
                        )?;
                    }
                }
            }
            Ok(())
        })?;
        Ok(())
    }

    fn flush_pending_i8_gdn_restore_ref(&self) -> Result<(), Qwen4ModelError> {
        if self.pending_i8_gdn_restore.is_empty() {
            return Ok(());
        }
        let enc = self.device.encode()?;
        self.encode_pending_i8_gdn_restore_ref(&enc)?;
        enc.finish()?;
        Ok(())
    }

    /// Encode any staged block-32 INT8 GDN recurrent-state dequantization dispatches
    /// directly into `enc` (concurrent across all GDN layers) and mark them consumed.
    pub fn encode_pending_i8_gdn_restore(
        &mut self,
        enc: &Encoder<'_>,
    ) -> Result<(), Qwen4ModelError> {
        if self.pending_i8_gdn_restore.is_empty() {
            return Ok(());
        }
        self.encode_pending_i8_gdn_restore_ref(enc)?;
        self.pending_i8_gdn_restore.clear();
        Ok(())
    }

    /// Synchronously flush any staged block-32 INT8 GDN recurrent-state restore.
    pub fn flush_pending_i8_gdn_restore(&mut self) -> Result<(), Qwen4ModelError> {
        if self.pending_i8_gdn_restore.is_empty() {
            return Ok(());
        }
        self.flush_pending_i8_gdn_restore_ref()?;
        self.pending_i8_gdn_restore.clear();
        Ok(())
    }

    /// Delta-restore GPU and host states from a [`Qwen4ChunkedSnapshot`] using
    /// compact block-32 INT8 GDN recurrent blobs dequantized directly on Metal
    /// GPU via `encode_state_codec_dequantize_i8_b32`, eliminating single-threaded
    /// CPU `dequantize_i8_b32_layer` and 62.9 MiB FP32 uploads.
    pub fn restore_chunked_i8_gdn(
        &mut self,
        snap: &Qwen4ChunkedSnapshot,
        gdn_i8: &[GdnInt8SnapshotEntry],
        _staging_capture: Option<&mut Qwen4GpuStateCapture>,
    ) -> Result<(), Qwen4ModelError> {
        let slices: Vec<GdnInt8RestoreSlice<'_>> = gdn_i8
            .iter()
            .map(|e| GdnInt8RestoreSlice {
                layer_idx: e.layer_idx,
                conv_state: &e.conv_state,
                recurrent_elems: e.recurrent_elems,
                recurrent_i8_b32: &e.recurrent_i8_b32,
            })
            .collect();
        self.stage_chunked_i8_gdn_restore(snap, &slices)?;
        self.flush_pending_i8_gdn_restore()
    }

    /// Zero-clone delta-restore of GPU and host states from a [`Qwen4ChunkedSnapshot`]
    /// and borrowed block-32 INT8 GDN slices, staging the compact INT8 blobs into this
    /// session's reusable Metal staging buffer so `encode_state_codec_dequantize_i8_b32`
    /// runs in-graph at the start of the request's first prefill [`Encoder`] without a
    /// standalone `enc.finish()` command buffer or CPU heap `Vec<u8>` clone.
    pub fn stage_chunked_i8_gdn_restore(
        &mut self,
        snap: &Qwen4ChunkedSnapshot,
        gdn_i8: &[GdnInt8RestoreSlice<'_>],
    ) -> Result<(), Qwen4ModelError> {
        if snap.num_layers != self.layers.len() {
            return Err(Qwen4ModelError::InvalidSnapshot(format!(
                "layer count mismatch: snapshot has {}, session has {}",
                snap.num_layers,
                self.layers.len()
            )));
        }
        if snap.kv_format != self.kv_format {
            return Err(Qwen4ModelError::InvalidSnapshot(format!(
                "kv_format mismatch: snapshot is {}, session is {}",
                snap.kv_format.as_str(),
                self.kv_format.as_str()
            )));
        }
        if snap.indexer_format != self.indexer_format {
            return Err(Qwen4ModelError::InvalidSnapshot(format!(
                "indexer_format mismatch: snapshot is {}, session is {}",
                snap.indexer_format.as_str(),
                self.indexer_format.as_str()
            )));
        }
        if snap.compress_ratio != self.compress_ratio {
            return Err(Qwen4ModelError::InvalidSnapshot(format!(
                "compress_ratio mismatch: snapshot {}, session {}",
                snap.compress_ratio, self.compress_ratio
            )));
        }
        if snap.seq_len > self.max_context {
            return Err(Qwen4ModelError::InvalidSnapshot(format!(
                "snapshot seq_len {} exceeds session max_context {}",
                snap.seq_len, self.max_context
            )));
        }
        if snap.positions.len() != snap.seq_len {
            return Err(Qwen4ModelError::InvalidSnapshot(format!(
                "snapshot positions length {} != seq_len {}",
                snap.positions.len(),
                snap.seq_len
            )));
        }

        let mut expected_gdn = 0usize;
        let mut expected_qsa = 0usize;
        for layer in &self.layers {
            match layer {
                LayerSessionState::Gdn(_) => expected_gdn += 1,
                LayerSessionState::Qsa(_) => expected_qsa += 1,
            }
        }
        let expected_ple = self.ple_states.iter().filter(|p| p.is_some()).count();
        if gdn_i8.len() != expected_gdn
            || snap.ple_layers.len() != expected_ple
            || snap.qsa_tail_raw_keys.len() != expected_qsa
        {
            return Err(Qwen4ModelError::InvalidSnapshot(
                "chunked snapshot layer entry counts do not match session architecture".to_owned(),
            ));
        }

        let expected_full = snap.seq_len / QWEN4_KV_CHUNK_TOKENS;
        let expected_tail = snap.seq_len % QWEN4_KV_CHUNK_TOKENS;
        if snap.full_chunks.len() != expected_full
            || snap.tail_chunk.as_ref().map_or(0, |t| t.token_count) != expected_tail
        {
            return Err(Qwen4ModelError::InvalidSnapshot(
                "chunked snapshot chunk token totals do not match seq_len".to_owned(),
            ));
        }

        let mut total_i8_staging_bytes = 0usize;
        let mut i8_offsets = Vec::with_capacity(gdn_i8.len());
        for entry in gdn_i8 {
            match self.layers.get(entry.layer_idx) {
                Some(LayerSessionState::Gdn(gdn)) => {
                    let expected_bytes = if gdn.recurrent_elems.is_multiple_of(STATE_CODEC_BLOCK) {
                        state_codec_i8_b32_layer_bytes(gdn.recurrent_elems)
                    } else {
                        return Err(Qwen4ModelError::InvalidSnapshot(format!(
                            "GDN recurrent_elems {} at layer {} is not divisible by {STATE_CODEC_BLOCK}",
                            gdn.recurrent_elems, entry.layer_idx
                        )));
                    };
                    if entry.conv_state.len() != gdn.conv_state_len * gdn.conv_dim
                        || entry.recurrent_elems != gdn.recurrent_elems
                        || entry.recurrent_i8_b32.len() != expected_bytes
                    {
                        return Err(Qwen4ModelError::InvalidSnapshot(format!(
                            "GDN INT8 state size mismatch at layer {}",
                            entry.layer_idx
                        )));
                    }
                    let stride = expected_bytes.next_multiple_of(4);
                    i8_offsets.push((total_i8_staging_bytes, stride));
                    total_i8_staging_bytes += stride;
                }
                _ => {
                    return Err(Qwen4ModelError::InvalidSnapshot(format!(
                        "chunked snapshot GDN entry at non-GDN layer {}",
                        entry.layer_idx
                    )));
                }
            }
        }
        for entry in &snap.ple_layers {
            match self
                .ple_states
                .get(entry.layer_idx)
                .and_then(Option::as_ref)
            {
                Some(ple) => {
                    if entry.state.token_context.len() != ple.token_context.len()
                        || entry.state.conv_state_len != ple.conv_state_len
                        || entry.state.channels != ple.channels
                        || entry.state.conv_state.len() != ple.conv_state_len * ple.channels
                    {
                        return Err(Qwen4ModelError::InvalidSnapshot(format!(
                            "PLE state size mismatch at layer {}",
                            entry.layer_idx
                        )));
                    }
                }
                None => {
                    return Err(Qwen4ModelError::InvalidSnapshot(format!(
                        "chunked snapshot PLE entry at non-PLE layer {}",
                        entry.layer_idx
                    )));
                }
            }
        }
        let validate_chunk =
            |chunk: &QsaKvChunk, start_tok: usize| -> Result<(), Qwen4ModelError> {
                if chunk.kv_format != self.kv_format
                    || chunk.indexer_format != self.indexer_format
                    || chunk.k_layers.len() != expected_qsa
                    || chunk.v_layers.len() != expected_qsa
                    || chunk.pooled_layers.len() != expected_qsa
                {
                    return Err(Qwen4ModelError::InvalidSnapshot(
                        "QSA chunk layer count, kv_format, or indexer_format mismatch".to_owned(),
                    ));
                }
                let blk_count = ((start_tok + chunk.token_count) / self.compress_ratio)
                    .saturating_sub(start_tok / self.compress_ratio);
                let mut q_idx = 0usize;
                for layer in &self.layers {
                    if let LayerSessionState::Qsa(qsa) = layer {
                        let need_kv = chunk.token_count * qsa.kv_row_bytes;
                        let need_pooled =
                            blk_count * qsa.indexer_head_dim * self.indexer_format.elem_bytes();
                        if chunk.k_layers[q_idx].len() != need_kv
                            || chunk.v_layers[q_idx].len() != need_kv
                            || chunk.pooled_layers[q_idx].len() != need_pooled
                        {
                            return Err(Qwen4ModelError::InvalidSnapshot(format!(
                                "QSA chunk byte mismatch at qsa_idx {q_idx}"
                            )));
                        }
                        q_idx += 1;
                    }
                }
                Ok(())
            };
        for (c, (_, chunk)) in snap.full_chunks.iter().enumerate() {
            if chunk.token_count != QWEN4_KV_CHUNK_TOKENS {
                return Err(Qwen4ModelError::InvalidSnapshot(format!(
                    "full chunk {c} has token_count {} != {QWEN4_KV_CHUNK_TOKENS}",
                    chunk.token_count
                )));
            }
            validate_chunk(chunk, c * QWEN4_KV_CHUNK_TOKENS)?;
        }
        if let Some(tail) = &snap.tail_chunk {
            validate_chunk(tail, expected_full * QWEN4_KV_CHUNK_TOKENS)?;
        }
        let tail_raw_rows = snap.seq_len % self.compress_ratio;
        {
            let mut q_idx = 0usize;
            for layer in &self.layers {
                if let LayerSessionState::Qsa(qsa) = layer {
                    if snap.qsa_tail_raw_keys[q_idx].len() != tail_raw_rows * qsa.indexer_head_dim {
                        return Err(Qwen4ModelError::InvalidSnapshot(format!(
                            "QSA tail raw_keys mismatch at qsa_idx {q_idx}"
                        )));
                    }
                    q_idx += 1;
                }
            }
        }

        self.ensure_capacity(snap.seq_len)?;

        let matched_full = self
            .resident_chunk_ids
            .iter()
            .zip(snap.full_chunks.iter())
            .take_while(|(res_id, (snap_id, _))| *res_id == snap_id)
            .count();
        let matched_tokens = matched_full * QWEN4_KV_CHUNK_TOKENS;

        self.pending_i8_gdn_restore.clear();
        self.spec_gdn_pending_rows = 0;
        self.spec_gdn_active = 0;
        self.spec_inflight_rows = 0;
        self.spec_step_positions.clear();
        self.pending_tree_compaction = None;
        for ple in self.ple_states.iter_mut().flatten() {
            if let Some(backup) = ple.spec_backup.as_mut() {
                backup.pending_rewind_keep = None;
                backup.step_tokens.clear();
            }
        }

        self.seq_len = snap.seq_len;
        self.positions.clear();
        self.positions.extend_from_slice(&snap.positions);

        if snap.seq_len > matched_tokens {
            let pos_bytes = positions_to_le_bytes(&self.positions[matched_tokens..snap.seq_len]);
            self.positions_buf
                .write_range(matched_tokens * 12, &pos_bytes)?;

            let matched_blocks = matched_tokens / self.compress_ratio;
            let complete_blocks = snap.seq_len / self.compress_ratio;
            if complete_blocks > matched_blocks {
                let blk_pos: Vec<[i32; 3]> = (matched_blocks..complete_blocks)
                    .map(|b| self.positions[b * self.compress_ratio])
                    .collect();
                let blk_bytes = positions_to_le_bytes(&blk_pos);
                self.block_positions_buf
                    .write_range(matched_blocks * 12, &blk_bytes)?;
            }
        }

        // Stage compact INT8+BF16 GDN blobs directly from borrowed slices into this
        // session's reusable GPU staging buffer; dequantization runs in-graph at the
        // start of the request's first prefill Encoder.
        if total_i8_staging_bytes > 0 {
            let need_alloc = self
                .i8_gdn_restore_buf
                .as_ref()
                .is_none_or(|b| b.len() < total_i8_staging_bytes);
            if need_alloc {
                self.i8_gdn_restore_buf = Some(self.device.buffer(total_i8_staging_bytes.max(64))?);
            }
            let staging_buf = self.i8_gdn_restore_buf.as_mut().expect("allocated above");
            for (entry, &(off, stride)) in gdn_i8.iter().zip(i8_offsets.iter()) {
                if !entry.recurrent_i8_b32.is_empty() {
                    staging_buf.write_range(off, entry.recurrent_i8_b32)?;
                    self.pending_i8_gdn_restore
                        .push((entry.layer_idx, off, stride));
                }
            }
        }

        for entry in gdn_i8 {
            if let LayerSessionState::Gdn(gdn) = &mut self.layers[entry.layer_idx] {
                gdn.write_conv_state_f32(entry.conv_state)?;
            }
        }

        let complete_blocks = snap.seq_len / self.compress_ratio;
        let tail_raw_start = complete_blocks * self.compress_ratio;
        let idx_elem_bytes = self.indexer_format.elem_bytes();
        let mut q_idx = 0usize;
        for layer in &mut self.layers {
            if let LayerSessionState::Qsa(qsa) = layer {
                for (c, (_, chunk)) in snap.full_chunks.iter().enumerate().skip(matched_full) {
                    let tok_off = c * QWEN4_KV_CHUNK_TOKENS;
                    let kv_off = tok_off * qsa.kv_row_bytes;
                    qsa.k_cache.write_range(kv_off, &chunk.k_layers[q_idx])?;
                    qsa.v_cache.write_range(kv_off, &chunk.v_layers[q_idx])?;
                    let blk_off =
                        (tok_off / self.compress_ratio) * qsa.indexer_head_dim * idx_elem_bytes;
                    if !chunk.pooled_layers[q_idx].is_empty() {
                        qsa.indexer_pooled_keys
                            .write_range(blk_off, &chunk.pooled_layers[q_idx])?;
                    }
                }
                if let Some(tail) = &snap.tail_chunk {
                    let tok_off = expected_full * QWEN4_KV_CHUNK_TOKENS;
                    let kv_off = tok_off * qsa.kv_row_bytes;
                    qsa.k_cache.write_range(kv_off, &tail.k_layers[q_idx])?;
                    qsa.v_cache.write_range(kv_off, &tail.v_layers[q_idx])?;
                    if !tail.pooled_layers[q_idx].is_empty() {
                        let blk_off =
                            (tok_off / self.compress_ratio) * qsa.indexer_head_dim * idx_elem_bytes;
                        qsa.indexer_pooled_keys
                            .write_range(blk_off, &tail.pooled_layers[q_idx])?;
                    }
                }
                if !snap.qsa_tail_raw_keys[q_idx].is_empty() {
                    let raw_off = tail_raw_start * qsa.indexer_head_dim * idx_elem_bytes;
                    match self.indexer_format {
                        QsaIndexerFormat::Fp32 => {
                            qsa.indexer_raw_keys.write_range(
                                raw_off,
                                &f32_to_le_bytes(&snap.qsa_tail_raw_keys[q_idx]),
                            )?;
                        }
                        QsaIndexerFormat::Bf16 => {
                            let bf16_vals: Vec<u16> = snap.qsa_tail_raw_keys[q_idx]
                                .iter()
                                .map(|&v| f32_to_bf16_rne(v))
                                .collect();
                            qsa.indexer_raw_keys
                                .write_range(raw_off, &u16_to_le_bytes(&bf16_vals))?;
                        }
                    }
                }
                qsa.indexer_complete_blocks = complete_blocks;
                q_idx += 1;
            }
        }

        for entry in &snap.ple_layers {
            if let Some(ple) = self.ple_states[entry.layer_idx].as_mut() {
                ple.token_context
                    .copy_from_slice(&entry.state.token_context);
                if !entry.state.conv_state.is_empty() {
                    ple.conv_state.write_f32(&entry.state.conv_state)?;
                }
            }
        }

        self.resident_chunk_ids.clear();
        self.resident_chunk_ids
            .extend(snap.full_chunks.iter().map(|(id, _)| *id));
        self.release_pages_above(snap.seq_len);
        Ok(())
    }
}

impl Qwen4SessionSnapshot {
    /// Approximate resident payload size in bytes (for RAM prefix-cache accounting).
    pub fn byte_size(&self) -> usize {
        let mut total = self.positions.len() * 12;
        for g in &self.gdn_layers {
            total += (g.conv_state.len() + g.recurrent_state.len()) * size_of::<f32>();
        }
        for q in &self.qsa_layers {
            total += q.k_bytes.len() + q.v_bytes.len() + q.indexer.byte_size();
        }
        for p in &self.ple_layers {
            total += p.state.token_context.len() * size_of::<i64>()
                + p.state.conv_state.len() * size_of::<f32>();
        }
        total
    }

    /// Serialize to a deterministic, versioned byte buffer for prefix-cache or
    /// SSD cold-tier storage.
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(self.byte_size() + 256);
        out.extend_from_slice(&SNAPSHOT_MAGIC);
        out.extend_from_slice(&SNAPSHOT_VERSION.to_le_bytes());
        out.push(kv_format_to_u8(self.kv_format));
        out.extend_from_slice(&[0u8; 3]);
        out.extend_from_slice(&(self.seq_len as u32).to_le_bytes());
        out.extend_from_slice(&(self.num_layers as u32).to_le_bytes());
        out.extend_from_slice(&(self.gdn_layers.len() as u32).to_le_bytes());
        out.extend_from_slice(&(self.qsa_layers.len() as u32).to_le_bytes());
        out.extend_from_slice(&(self.ple_layers.len() as u32).to_le_bytes());

        for pos in &self.positions {
            for &coord in pos {
                out.extend_from_slice(&coord.to_le_bytes());
            }
        }

        for g in &self.gdn_layers {
            out.extend_from_slice(&(g.layer_idx as u32).to_le_bytes());
            out.extend_from_slice(&(g.conv_state.len() as u32).to_le_bytes());
            out.extend_from_slice(&(g.recurrent_state.len() as u32).to_le_bytes());
            for &v in &g.conv_state {
                out.extend_from_slice(&v.to_le_bytes());
            }
            for &v in &g.recurrent_state {
                out.extend_from_slice(&v.to_le_bytes());
            }
        }

        for q in &self.qsa_layers {
            let idx_bytes = q.indexer.to_bytes();
            out.extend_from_slice(&(q.layer_idx as u32).to_le_bytes());
            out.extend_from_slice(&(q.k_bytes.len() as u64).to_le_bytes());
            out.extend_from_slice(&(q.v_bytes.len() as u64).to_le_bytes());
            out.extend_from_slice(&(idx_bytes.len() as u64).to_le_bytes());
            out.extend_from_slice(&q.k_bytes);
            out.extend_from_slice(&q.v_bytes);
            out.extend_from_slice(&idx_bytes);
        }

        for p in &self.ple_layers {
            let ple_bytes = p.state.to_bytes();
            out.extend_from_slice(&(p.layer_idx as u32).to_le_bytes());
            out.extend_from_slice(&(ple_bytes.len() as u64).to_le_bytes());
            out.extend_from_slice(&ple_bytes);
        }

        out
    }

    /// Deserialize from bytes produced by [`Self::to_bytes`], strictly checking
    /// magic, version, and every sub-record length.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, Qwen4ModelError> {
        let mut cursor = ByteCursor::new(bytes);
        let magic = cursor.read_exact(4)?;
        if magic != SNAPSHOT_MAGIC {
            return Err(Qwen4ModelError::InvalidSnapshot(
                "invalid Qwen4 snapshot magic".to_owned(),
            ));
        }
        let version = cursor.read_u32()?;
        if version != SNAPSHOT_VERSION {
            return Err(Qwen4ModelError::InvalidSnapshot(format!(
                "unsupported Qwen4 snapshot version {version}"
            )));
        }
        let fmt_tag = cursor.read_exact(1)?[0];
        let kv_format = kv_format_from_u8(fmt_tag)?;
        let _reserved = cursor.read_exact(3)?;
        let seq_len = cursor.read_u32()? as usize;
        let num_layers = cursor.read_u32()? as usize;
        let gdn_count = cursor.read_u32()? as usize;
        let qsa_count = cursor.read_u32()? as usize;
        let ple_count = cursor.read_u32()? as usize;

        let pos_bytes = seq_len.checked_mul(12).ok_or_else(|| {
            Qwen4ModelError::InvalidSnapshot("positions size overflow".to_owned())
        })?;
        let raw_pos = cursor.read_exact(pos_bytes)?;
        let mut positions = Vec::with_capacity(seq_len);
        for chunk in raw_pos.as_chunks::<12>().0 {
            positions.push([
                i32::from_le_bytes(chunk[0..4].try_into().unwrap()),
                i32::from_le_bytes(chunk[4..8].try_into().unwrap()),
                i32::from_le_bytes(chunk[8..12].try_into().unwrap()),
            ]);
        }

        let mut gdn_layers = Vec::with_capacity(gdn_count);
        for _ in 0..gdn_count {
            let layer_idx = cursor.read_u32()? as usize;
            let conv_len = cursor.read_u32()? as usize;
            let rec_len = cursor.read_u32()? as usize;
            let conv_state = cursor.read_f32_vec(conv_len)?;
            let recurrent_state = cursor.read_f32_vec(rec_len)?;
            gdn_layers.push(GdnSnapshotEntry {
                layer_idx,
                conv_state,
                recurrent_state,
            });
        }

        let mut qsa_layers = Vec::with_capacity(qsa_count);
        for _ in 0..qsa_count {
            let layer_idx = cursor.read_u32()? as usize;
            let k_len = usize::try_from(cursor.read_u64()?).map_err(|_| {
                Qwen4ModelError::InvalidSnapshot("QSA k_bytes length overflow".to_owned())
            })?;
            let v_len = usize::try_from(cursor.read_u64()?).map_err(|_| {
                Qwen4ModelError::InvalidSnapshot("QSA v_bytes length overflow".to_owned())
            })?;
            let idx_len = usize::try_from(cursor.read_u64()?).map_err(|_| {
                Qwen4ModelError::InvalidSnapshot("QSA indexer length overflow".to_owned())
            })?;
            let k_bytes = cursor.read_exact(k_len)?.to_vec();
            let v_bytes = cursor.read_exact(v_len)?.to_vec();
            let idx_raw = cursor.read_exact(idx_len)?;
            let indexer = QsaIndexerSnapshotState::from_bytes(idx_raw)?;
            qsa_layers.push(QsaSnapshotEntry {
                layer_idx,
                k_bytes,
                v_bytes,
                indexer,
            });
        }

        let mut ple_layers = Vec::with_capacity(ple_count);
        for _ in 0..ple_count {
            let layer_idx = cursor.read_u32()? as usize;
            let ple_len = usize::try_from(cursor.read_u64()?).map_err(|_| {
                Qwen4ModelError::InvalidSnapshot("PLE state length overflow".to_owned())
            })?;
            let ple_raw = cursor.read_exact(ple_len)?;
            let state = PleState::from_bytes(ple_raw)?;
            ple_layers.push(PleSnapshotEntry { layer_idx, state });
        }

        if cursor.remaining() != 0 {
            return Err(Qwen4ModelError::InvalidSnapshot(format!(
                "trailing {} bytes in Qwen4 snapshot",
                cursor.remaining()
            )));
        }

        Ok(Self {
            seq_len,
            kv_format,
            num_layers,
            positions,
            gdn_layers,
            qsa_layers,
            ple_layers,
        })
    }
}

struct ByteCursor<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> ByteCursor<'a> {
    const fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0 }
    }

    const fn remaining(&self) -> usize {
        self.data.len().saturating_sub(self.pos)
    }

    fn read_exact(&mut self, len: usize) -> Result<&'a [u8], Qwen4ModelError> {
        let end = self.pos.checked_add(len).ok_or_else(|| {
            Qwen4ModelError::InvalidSnapshot("snapshot cursor offset overflow".to_owned())
        })?;
        if end > self.data.len() {
            return Err(Qwen4ModelError::InvalidSnapshot(format!(
                "unexpected EOF in snapshot: needed {len} bytes at {}, only {} available",
                self.pos,
                self.remaining()
            )));
        }
        let slice = &self.data[self.pos..end];
        self.pos = end;
        Ok(slice)
    }

    fn read_u32(&mut self) -> Result<u32, Qwen4ModelError> {
        let raw = self.read_exact(4)?;
        Ok(u32::from_le_bytes(raw.try_into().unwrap()))
    }

    fn read_u64(&mut self) -> Result<u64, Qwen4ModelError> {
        let raw = self.read_exact(8)?;
        Ok(u64::from_le_bytes(raw.try_into().unwrap()))
    }

    fn read_f32_vec(&mut self, count: usize) -> Result<Vec<f32>, Qwen4ModelError> {
        let byte_len = count.checked_mul(size_of::<f32>()).ok_or_else(|| {
            Qwen4ModelError::InvalidSnapshot("f32 vector length overflow".to_owned())
        })?;
        let raw = self.read_exact(byte_len)?;
        let mut out = Vec::with_capacity(count);
        for &chunk in raw.as_chunks::<4>().0 {
            out.push(f32::from_le_bytes(chunk));
        }
        Ok(out)
    }
}

// ---------------------------------------------------------------------------
// Qwen4Model — Metal GPU Runtime
// ---------------------------------------------------------------------------

struct Qwen4ExternalCapture {
    layer_ids: Vec<usize>,
    max_rows: usize,
    slots: Vec<Buffer>,
    enabled: bool,
}

/// Metal GPU runtime for `Qwen4-35B-A3B` (`qwen4_moe` / `qwen4_moe_text`).
pub struct Qwen4Model {
    device: Arc<Device>,
    config: Qwen4Config,
    options: Qwen4RuntimeOptions,
    weight_identity: String,
    gpu_weight_bytes: u64,
    ple_disk_bytes: u64,
    embed_tokens: GpuLinearWeight,
    layers: Vec<DecoderLayerGpuWeights>,
    hyper_connection_mixer: HcGpuWeights,
    lm_head: GpuLinearWeight,
    mrope_selector: Buffer,
    vision: Option<Qwen4VisionTower>,
    scratch: Qwen4GpuScratch,
    external_capture: Option<Qwen4ExternalCapture>,
    host_step_runner: HostStepRunner,
    qsa_kv_pool: Arc<PagedArenaPool>,
    pending_ple_readahead_tokens: Option<Vec<u32>>,
    active_ple_readahead: Option<Vec<Option<PleReadaheadTicket>>>,
    #[cfg(test)]
    full_scratch_alloc_count: usize,
    #[cfg(test)]
    qsa_cache_scratch_alloc_count: usize,
}

impl fmt::Debug for Qwen4Model {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Qwen4Model")
            .field("num_layers", &self.layers.len())
            .field("hidden_size", &self.config.text.hidden_size)
            .field("vocab_size", &self.config.text.vocab_size)
            .field("kv_format", &self.options.kv_format)
            .field("activation_format", &self.options.activation_format)
            .field("skip_lm_head_repack", &self.options.skip_lm_head_repack)
            .field("has_vision", &self.vision.is_some())
            .finish()
    }
}

impl Qwen4Model {
    /// Open a Qwen4 checkpoint directory, upload non-PLE weights onto Metal GPU
    /// (zero-copy for native `BF16`/`G64` and 2x metadata expansion for `G128`),
    /// and initialize lazy mmap PLE tables + optional vision tower.
    pub fn open(dir: &Path, options: Qwen4RuntimeOptions) -> Result<Self, Qwen4ModelError> {
        Self::open_with_kernels(dir, options, &[])
    }

    /// Open a Qwen4 checkpoint directory while compiling `extra_kernels` into the
    /// shared Metal [`Device`] alongside [`required_qwen4_kernels`].
    pub fn open_with_kernels(
        dir: &Path,
        options: Qwen4RuntimeOptions,
        extra_kernels: &[&'static str],
    ) -> Result<Self, Qwen4ModelError> {
        let weights = Qwen4Weights::open(dir)?;
        Self::from_weights_with_kernels(&weights, options, extra_kernels)
    }

    /// Construct a Metal GPU [`Qwen4Model`] from an already-opened [`Qwen4Weights`].
    pub fn from_weights(
        weights: &Qwen4Weights,
        options: Qwen4RuntimeOptions,
    ) -> Result<Self, Qwen4ModelError> {
        Self::from_weights_with_kernels(weights, options, &[])
    }

    /// Construct a Metal GPU [`Qwen4Model`] with additional kernels compiled on its [`Device`].
    pub fn from_weights_with_kernels(
        weights: &Qwen4Weights,
        options: Qwen4RuntimeOptions,
        extra_kernels: &[&'static str],
    ) -> Result<Self, Qwen4ModelError> {
        let config = weights.config().clone();
        let text = &config.text;
        if let Some(warn) = weights.norm_weight_centering_warning() {
            metal::log_warn!(
                metal::log::LogDomain::Engine,
                model = crate::MODEL_TYPE,
                "{}",
                warn.trim_start_matches("genie: warning: ")
            );
        }
        let has_vision =
            options.load_vision && config.vision.is_some() && weights.vision_prefix().is_some();

        let probe = Device::open(&[])?;
        let tier = HardwareTier::from_device(&probe);
        let enable_w4a8 = options.activation_format.uses_w4a8_prefill();
        let mut kernels = required_qwen4_kernels(tier, has_vision, enable_w4a8);
        for &k in options.extra_kernels.iter().chain(extra_kernels.iter()) {
            if !kernels.contains(&k) {
                kernels.push(k);
            }
        }
        let device = Arc::new(Device::open(&kernels)?);
        let ctx = weights
            .upload_context(&device)
            .with_private_weights(2 * 1024 * 1024);

        // 1. Embeddings & LM head.
        let embed_spec =
            weights.resolve_text_linear("embed_tokens", text.vocab_size, text.hidden_size)?;
        let embed_tokens = ctx.upload_linear(&embed_spec)?;

        let lm_head_spec = weights.resolve_lm_head_linear()?;
        let mut lm_head = ctx.upload_linear(&lm_head_spec)?;

        let mut planar_state = (device.supports_w4a8_mxu()
            && options.activation_format != ActivationFormat::Fp32)
            .then(|| {
                (
                    ctx.planar_repack_batch(),
                    PlanarRepackBudget::from_device(&device),
                )
            });

        // 2. Final MixOnly hyper-connection mixer (no standalone final_norm).
        let final_hc_spec = weights.resolve_final_hc()?;
        let mut hyper_connection_mixer = HcGpuWeights::upload(
            &device,
            weights,
            &ctx,
            &final_hc_spec,
            text.hc_count,
            text.hidden_size,
            text.hc_lowrank,
            text.rms_norm_eps,
        )?;
        if let Some((ref mut batch, ref mut budget)) = planar_state {
            hyper_connection_mixer.repack_to_planar_nocache(batch, &final_hc_spec, budget)?;
        }

        // 3. Interleaved 3D MRoPE selector.
        let rotary_dim = text
            .rope_parameters
            .rotary_dim(text.head_dim)
            .map_err(|e| Qwen4ModelError::InvalidShape {
                context: "Qwen4Model::from_weights.rotary_dim",
                detail: e.to_string(),
            })?;
        let mrope_section = [
            text.rope_parameters.mrope_section[0] as u32,
            text.rope_parameters.mrope_section[1] as u32,
            text.rope_parameters.mrope_section[2] as u32,
        ];
        let selector_bytes = build_interleaved_mrope_selector(mrope_section, rotary_dim)?;
        let mrope_selector = device.buffer_from_bytes(&selector_bytes)?;

        // 4. Decoder layers (streaming BF16/Q6/Q8 planar repacks via `F_NOCACHE` directly into
        //    `StorageModePrivate` without faulting `MAP_PRIVATE` shard pages into CPU `pmap`).
        let mut layers = Vec::with_capacity(text.num_hidden_layers);
        for layer_idx in 0..text.num_hidden_layers {
            let ple = if text.is_ple_layer(layer_idx) {
                Some(load_ple_layer(
                    &device,
                    weights,
                    &ctx,
                    text,
                    layer_idx,
                    options.ple_cache_rows,
                    planar_state.as_mut(),
                )?)
            } else {
                None
            };

            let attn_hc_spec = weights.resolve_hc_layer(layer_idx, HcSlotKind::Attn)?;
            let mut attn_hc = HcGpuWeights::upload(
                &device,
                weights,
                &ctx,
                &attn_hc_spec,
                text.hc_count,
                text.hidden_size,
                text.hc_lowrank,
                text.rms_norm_eps,
            )?;
            if let Some((ref mut batch, ref mut budget)) = planar_state {
                attn_hc.repack_to_planar_nocache(batch, &attn_hc_spec, budget)?;
            }

            let attn = match text.layer_types[layer_idx] {
                Qwen4LayerType::LinearAttention => LayerAttnGpuWeights::Gdn(load_gdn_layer(
                    &device,
                    weights,
                    &ctx,
                    text,
                    layer_idx,
                    planar_state.as_mut(),
                )?),
                Qwen4LayerType::QwenSparseAttention => LayerAttnGpuWeights::Qsa(load_qsa_layer(
                    &device,
                    weights,
                    &ctx,
                    text,
                    layer_idx,
                    planar_state.as_mut(),
                )?),
            };

            let mlp_hc_spec = weights.resolve_hc_layer(layer_idx, HcSlotKind::Mlp)?;
            let mut mlp_hc = HcGpuWeights::upload(
                &device,
                weights,
                &ctx,
                &mlp_hc_spec,
                text.hc_count,
                text.hidden_size,
                text.hc_lowrank,
                text.rms_norm_eps,
            )?;
            if let Some((ref mut batch, ref mut budget)) = planar_state {
                mlp_hc.repack_to_planar_nocache(batch, &mlp_hc_spec, budget)?;
            }

            let mlp = load_moe_layer(
                &device,
                weights,
                &ctx,
                text,
                layer_idx,
                planar_state.as_mut(),
            )?;

            layers.push(DecoderLayerGpuWeights {
                ple,
                attn_hc,
                attn,
                mlp_hc,
                mlp,
            });
        }

        let mut planar_allocated_bytes = 0u64;
        if let Some((batch, budget)) = planar_state.take() {
            batch.finish()?;
            planar_allocated_bytes = budget.allocated_extra_bytes();
        }
        drop(planar_state);
        drop(ctx);

        // 5. Repack dense Q4G64 trunk projections into Apple10 MXU layout in small
        //    8-layer batches so retired AffineG64 buffers free immediately (zero RSS spike).
        if device.supports_w4a8_mxu() && options.activation_format != ActivationFormat::Fp32 {
            {
                let mut retired = Vec::new();
                let enc = device.encode()?;
                hyper_connection_mixer.repack_to_mxu(&device, &enc, &mut retired)?;
                if !options.skip_lm_head_repack {
                    repack_linear_to_mxu_in_place(&device, &enc, &mut lm_head, &mut retired)?;
                }
                enc.finish()?;
                drop(retired);
            }
            for chunk in layers.chunks_mut(8) {
                let mut retired = Vec::new();
                let enc = device.encode()?;
                for layer in chunk {
                    if let Some(ple) = layer.ple.as_mut() {
                        repack_linear_to_mxu_in_place(
                            &device,
                            &enc,
                            &mut ple.weights.key_proj,
                            &mut retired,
                        )?;
                        repack_linear_to_mxu_in_place(
                            &device,
                            &enc,
                            &mut ple.weights.value_proj,
                            &mut retired,
                        )?;
                    }
                    layer.attn_hc.repack_to_mxu(&device, &enc, &mut retired)?;
                    layer.mlp_hc.repack_to_mxu(&device, &enc, &mut retired)?;
                    match &mut layer.attn {
                        LayerAttnGpuWeights::Gdn(gdn) => {
                            repack_gdn_to_mxu(&device, &enc, gdn, &mut retired)?;
                        }
                        LayerAttnGpuWeights::Qsa(qsa) => {
                            repack_qsa_to_mxu(&device, &enc, qsa, &mut retired)?;
                        }
                    }
                    repack_moe_shared_to_mxu(&device, &enc, &mut layer.mlp, &mut retired)?;
                }
                enc.finish()?;
                drop(retired);
            }
        }

        // 6. Optional 27-layer ViT vision tower.
        let vision = if has_vision {
            Some(Qwen4VisionTower::from_weights(&device, weights)?)
        } else {
            None
        };

        let scratch = Qwen4GpuScratch::allocate(
            &device,
            text,
            INITIAL_SCRATCH_TOKENS,
            INITIAL_SCRATCH_TOKENS.max(text.indexer_budget),
            INITIAL_LOGIT_ROWS,
            enable_w4a8,
        )?;

        let host_step_runner = if !options.disable_async_schedule {
            let awake_mode = HostStepGpuMode::Awake {
                max_spin_iters: DEFAULT_HOST_STEP_AWAKE_SPIN_ITERS,
            };
            HostStepRunner::new_with_gpu_mode(&device, awake_mode)
                .or_else(|_| HostStepRunner::new(&device))?
        } else {
            HostStepRunner::disabled()
        };
        let qsa_kv_pool = PagedArenaPool::new(DEFAULT_PAGED_ARENA_PAGE_TOKENS, None)?;

        Ok(Self {
            device,
            config,
            options,
            weight_identity: weights.weight_identity().to_owned(),
            gpu_weight_bytes: weights
                .gpu_weight_bytes()
                .saturating_add(planar_allocated_bytes),
            ple_disk_bytes: weights.ple_disk_bytes(),
            embed_tokens,
            layers,
            hyper_connection_mixer,
            lm_head,
            mrope_selector,
            vision,
            scratch,
            external_capture: None,
            host_step_runner,
            qsa_kv_pool,
            pending_ple_readahead_tokens: None,
            active_ple_readahead: None,
            #[cfg(test)]
            full_scratch_alloc_count: 0,
            #[cfg(test)]
            qsa_cache_scratch_alloc_count: 0,
        })
    }

    pub fn config(&self) -> &Qwen4Config {
        &self.config
    }

    pub fn text_config(&self) -> &Qwen4TextConfig {
        &self.config.text
    }

    pub const fn options(&self) -> Qwen4RuntimeOptions {
        self.options
    }

    pub const fn kv_format(&self) -> KvFormat {
        self.options.kv_format
    }

    pub const fn activation_format(&self) -> ActivationFormat {
        self.options.activation_format
    }

    pub fn device(&self) -> &Device {
        &self.device
    }

    pub fn weight_identity(&self) -> &str {
        &self.weight_identity
    }

    pub fn vision(&self) -> Option<&Qwen4VisionTower> {
        self.vision.as_ref()
    }

    /// Whether the persistent mid-graph [`HostStepRunner`] worker thread is active.
    pub const fn host_step_enabled(&self) -> bool {
        self.host_step_runner.is_enabled()
    }

    /// Current GPU coordination policy used for mid-graph PLE host steps.
    pub fn host_step_gpu_mode(&self) -> HostStepGpuMode {
        self.host_step_runner.gpu_mode()
    }

    /// Snapshot of cross-lane QSA paged KV pool usage and recycling telemetry.
    pub fn qsa_kv_pool_stats(&self) -> PagedArenaPoolStats {
        self.qsa_kv_pool.stats()
    }

    /// Opt Qwen4's Metal device into the unattached `MTLResidencySet` 10-second
    /// heartbeat so resident weights stay wired without disturbing non-Qwen4 models.
    pub fn enable_residency_heartbeat(&self) -> Result<bool, Qwen4ModelError> {
        Ok(self.device.start_unattached_residency_heartbeat()?)
    }

    /// Allocate a reusable contiguous GPU staging buffer for single-graph
    /// prefix-checkpoint capture of all GDN and PLE states (FP32 GDN staging).
    pub fn allocate_gpu_state_capture(&self) -> Result<Qwen4GpuStateCapture, Qwen4ModelError> {
        self.allocate_gpu_state_capture_with_gdn_i8(false)
    }

    /// Allocate a reusable contiguous GPU staging buffer for single-graph
    /// prefix-checkpoint capture of all GDN and PLE states. When
    /// `quantize_gdn_i8` is `true` and GDN recurrent state elements are
    /// divisible by [`STATE_CODEC_BLOCK`] (`32`), GDN recurrent states are
    /// quantized directly to compact block-32 INT8 + BF16 scales on GPU.
    pub fn allocate_gpu_state_capture_with_gdn_i8(
        &self,
        quantize_gdn_i8: bool,
    ) -> Result<Qwen4GpuStateCapture, Qwen4ModelError> {
        let text = &self.config.text;
        let conv_state_len = text.linear_conv_kernel_dim.saturating_sub(1);
        let conv_dim = text.gdn_conv_dim();
        let gdn_conv_elems = conv_state_len * conv_dim;
        let gdn_rec_elems =
            text.linear_num_value_heads * text.linear_value_head_dim * text.linear_key_head_dim;
        let use_i8 =
            quantize_gdn_i8 && gdn_rec_elems > 0 && gdn_rec_elems.is_multiple_of(STATE_CODEC_BLOCK);
        let rec_i8_bytes = if use_i8 {
            state_codec_i8_b32_layer_bytes(gdn_rec_elems)
        } else {
            0
        };
        let rec_i8_stride_bytes = rec_i8_bytes.next_multiple_of(4);
        let ple_conv_state_len = (text.ple_conv_kernel_size - 1) * text.ngram_size;
        let ple_channels = text.hc_hidden_size();
        let ple_conv_elems = ple_conv_state_len * ple_channels;

        let mut offset = 0usize;
        let mut i8_byte_offset = 0usize;
        let mut gdn_spans = Vec::new();
        let mut ple_spans = Vec::new();
        for (layer_idx, layer_type) in text.layer_types.iter().enumerate() {
            if matches!(layer_type, Qwen4LayerType::LinearAttention) {
                let conv_elem_offset = offset;
                offset += gdn_conv_elems;
                let rec_elem_offset = if use_i8 {
                    0
                } else {
                    let off = offset;
                    offset += gdn_rec_elems;
                    off
                };
                let rec_i8_byte_offset = if use_i8 {
                    let off = i8_byte_offset;
                    i8_byte_offset += rec_i8_stride_bytes;
                    off
                } else {
                    0
                };
                gdn_spans.push(GdnCaptureSpan {
                    layer_idx,
                    conv_elem_offset,
                    conv_elems: gdn_conv_elems,
                    rec_elem_offset,
                    rec_elems: gdn_rec_elems,
                    rec_i8_byte_offset,
                    rec_i8_bytes,
                    rec_i8_stride_bytes,
                });
            }
            if text.is_ple_layer(layer_idx) {
                let conv_elem_offset = offset;
                offset += ple_conv_elems;
                ple_spans.push(PleCaptureSpan {
                    layer_idx,
                    conv_elem_offset,
                    conv_elems: ple_conv_elems,
                    conv_state_len: ple_conv_state_len,
                    channels: ple_channels,
                });
            }
        }
        let bytes = (offset * size_of::<f32>()).max(64);
        let staging_buf = self.device.buffer(bytes)?;
        let gdn_i8_buf = if use_i8 {
            Some(self.device.buffer(i8_byte_offset.max(64))?)
        } else {
            None
        };
        Ok(Qwen4GpuStateCapture {
            staging_buf,
            total_elems: offset,
            gdn_i8_buf,
            gdn_i8_total_bytes: i8_byte_offset,
            gdn_spans,
            ple_spans,
            qsa_staging_buf: None,
            qsa_plan: None,
        })
    }

    /// Pre-compile the GPU INT8 GDN state-codec dequantize PSO at startup using
    /// one GDN layer inside `capture` and `session`.
    pub fn warmup_state_codec_dequantize(
        &self,
        capture: &Qwen4GpuStateCapture,
        session: &mut Qwen4Session,
    ) -> Result<(), Qwen4ModelError> {
        let Some(i8_buf) = capture.gdn_i8_buf.as_ref() else {
            return Ok(());
        };
        let Some(span) = capture.gdn_spans.first() else {
            return Ok(());
        };
        if span.rec_elems == 0 || span.rec_i8_bytes == 0 {
            return Ok(());
        }
        let Some(LayerSessionState::Gdn(gdn)) = session.layers.get(span.layer_idx) else {
            return Ok(());
        };
        let enc = self.device.encode()?;
        let shape = StateCodecShape {
            layers: 1,
            elements_per_layer: span.rec_elems,
            state_layer_bytes: span.rec_elems * size_of::<f32>(),
            encoded_layer_bytes: span.rec_i8_stride_bytes,
        };
        encode_state_codec_dequantize_i8_b32(
            &enc,
            shape,
            i8_buf,
            span.rec_i8_byte_offset,
            &gdn.recurrent_state,
            0,
        )?;
        enc.finish()?;
        Ok(())
    }

    /// Estimate the incremental GPU scratch byte footprint required to pre-size
    /// token scratch to `max_tokens` (derived strictly from tensor geometry).
    pub fn estimate_prefill_scratch_bytes(&self, max_tokens: usize) -> u64 {
        let cur = self.scratch.max_tokens.max(1) as u64;
        let target = max_tokens.next_power_of_two().max(self.scratch.max_tokens) as u64;
        if target <= cur {
            return 0;
        }
        let non_cache_bytes = self
            .scratch
            .resident_bytes()
            .saturating_sub(self.scratch.qsa_cache.resident_bytes());
        non_cache_bytes
            .saturating_mul(target)
            .div_ceil(cur)
            .saturating_add(self.scratch.qsa_cache.resident_bytes())
    }

    /// Pre-size token scratch to `max_tokens` once at startup so the first
    /// long cold prefill avoids mid-request scratch reallocations.
    pub fn preallocate_prefill_scratch(
        &mut self,
        max_tokens: usize,
    ) -> Result<(), Qwen4ModelError> {
        let qsa_cache = self.scratch.qsa_cache.max_qsa_cache_tokens;
        let logit_rows = self.scratch.max_logit_rows;
        self.ensure_scratch(max_tokens.max(1), qsa_cache, logit_rows)
    }

    /// Whether this model can run the `1-sync` speculative pipeline with GPU raw
    /// `Q4G64` PLE row-cache gather (or has no PLE layers).
    pub fn can_use_1sync_ple_gpu_gather(&self) -> bool {
        if !self.host_step_runner.is_enabled() {
            return false;
        }
        self.layers
            .iter()
            .filter_map(|l| l.ple.as_ref())
            .all(|p| p.gpu_slab.is_some())
    }

    fn ensure_ple_headroom(&mut self, max_tokens: usize) -> Result<(), Qwen4ModelError> {
        for layer in &mut self.layers {
            if let Some(ple_gpu) = layer.ple.as_mut() {
                if let Some(gpu_slab) = ple_gpu.gpu_slab.as_mut() {
                    let max_new = max_tokens * ple_gpu.hash_spec.ngram_heads;
                    let mut cache = ple_gpu
                        .row_cache
                        .lock()
                        .unwrap_or_else(|poisoned| poisoned.into_inner());
                    cache.ensure_headroom(&self.device, gpu_slab, max_new)?;
                }
            }
        }
        Ok(())
    }

    /// Borrow target embedding + `lm_head` GPU descriptors for speculative drafters.
    pub fn vocabulary_parts(&self) -> Qwen4VocabularyParts<'_> {
        let embed = gpu_linear_as_embed(&self.embed_tokens);
        let (head, head_vocab_size, is_direct_q4_head) = match &self.lm_head {
            GpuLinearWeight::Bf16 {
                out_features,
                weight,
                ..
            } => (
                Qwen4VocabHead::Linear(LinearWeight::Bf16 { weight }),
                *out_features,
                false,
            ),
            GpuLinearWeight::AffineG64(aff) => {
                let lw = match aff.bits {
                    QuantBits::Q4 => LinearWeight::Q4G64 {
                        packed: &aff.weight,
                        scales: &aff.scales,
                        biases: &aff.biases,
                    },
                    QuantBits::Q5 => LinearWeight::Q5G64 {
                        packed: &aff.weight,
                        scales: &aff.scales,
                        biases: &aff.biases,
                    },
                    QuantBits::Q6 => LinearWeight::Q6G64 {
                        packed: &aff.weight,
                        scales: &aff.scales,
                        biases: &aff.biases,
                    },
                    QuantBits::Q8 => LinearWeight::Q8G64 {
                        packed: &aff.weight,
                        scales: &aff.scales,
                        biases: &aff.biases,
                    },
                };
                (
                    Qwen4VocabHead::Linear(lw),
                    aff.out_features,
                    aff.bits == QuantBits::Q4,
                )
            }
            GpuLinearWeight::MxuQ4(mxu) => (Qwen4VocabHead::MxuQ4(mxu), mxu.out_features, true),
            GpuLinearWeight::PlanarBf16(w) => (
                Qwen4VocabHead::Linear(LinearWeight::Bf16Planar(w)),
                w.out_features,
                false,
            ),
        };
        Qwen4VocabularyParts {
            device: &self.device,
            vocab_size: self.config.text.vocab_size,
            head_vocab_size,
            hidden_size: self.config.text.hidden_size,
            embed,
            head,
            linear_scratch: LinearScratch::new()
                .with_activation(Some(&self.scratch.linear_activation))
                .with_skinny_row_sums(Some(&self.scratch.linear_row_sums))
                .with_w4a8_codes(self.scratch.w4a8_codes.as_ref())
                .with_mxu_or_w4a8_scales(
                    self.scratch
                        .w4a8_scales
                        .as_ref()
                        .or(Some(&self.scratch.linear_row_sums)),
                ),
            is_direct_q4_head,
        }
    }

    /// Bind external per-layer `[max_rows, hidden_size]` FP32 capture buffers for
    /// speculative drafters (populated from `layers[L + 1].attn_hc` mixed hidden states,
    /// or `hyper_connection_mixer` when `L + 1 == num_layers`).
    pub fn configure_external_capture_slots(
        &mut self,
        layer_ids: &[usize],
        max_rows: usize,
        slots: Vec<Buffer>,
    ) -> Result<(), Qwen4ModelError> {
        if layer_ids.len() != slots.len() {
            return Err(Qwen4ModelError::InvalidShape {
                context: "Qwen4Model::configure_external_capture_slots",
                detail: format!(
                    "layer_ids.len() ({}) != slots.len() ({})",
                    layer_ids.len(),
                    slots.len()
                ),
            });
        }
        let num_layers = self.layers.len();
        let min_bytes = max_rows
            .saturating_mul(self.config.text.hidden_size)
            .saturating_mul(size_of::<f32>());
        for (idx, (&lid, slot)) in layer_ids.iter().zip(slots.iter()).enumerate() {
            if lid >= num_layers {
                return Err(Qwen4ModelError::InvalidShape {
                    context: "Qwen4Model::configure_external_capture_slots",
                    detail: format!("capture layer_ids[{idx}] = {lid} >= num_layers {num_layers}"),
                });
            }
            if slot.len() < min_bytes {
                return Err(Qwen4ModelError::InvalidShape {
                    context: "Qwen4Model::configure_external_capture_slots",
                    detail: format!(
                        "capture slot[{idx}] holds {} bytes, need >= {min_bytes}",
                        slot.len()
                    ),
                });
            }
        }
        self.external_capture = Some(Qwen4ExternalCapture {
            layer_ids: layer_ids.to_vec(),
            max_rows,
            slots,
            enabled: true,
        });
        Ok(())
    }

    /// Enable or temporarily pause external hidden-state tap capture.
    pub fn set_external_capture_enabled(&mut self, enabled: bool) {
        if let Some(cap) = self.external_capture.as_mut() {
            cap.enabled = enabled;
        }
    }

    /// Resident GPU weight + scratch bytes alongside offloaded PLE disk bytes.
    pub fn resident_bytes(&self) -> Qwen4ResidentBytes {
        Qwen4ResidentBytes {
            gpu_weight_bytes: self.gpu_weight_bytes,
            scratch_bytes: self.scratch.resident_bytes(),
            ple_disk_bytes: self.ple_disk_bytes,
        }
    }

    /// Returns `true` when `self.lm_head` was repacked into a non-row-major layout
    /// (`MxuQ4` or `PlanarBf16`) and cannot serve [`Self::encode_lm_head_gather`].
    pub const fn is_lm_head_repacked(&self) -> bool {
        matches!(
            self.lm_head,
            GpuLinearWeight::MxuQ4(_) | GpuLinearWeight::PlanarBf16(_)
        )
    }

    /// Returns `true` when the final `MixOnly` `hyper_connection_mixer` was
    /// repacked into Apple10 MXU storage.
    pub fn is_hyper_connection_mixer_mxu(&self) -> bool {
        self.hyper_connection_mixer.as_down_mxu().is_some()
    }

    /// Current row capacity allocated for `self.scratch.logits_out`.
    pub const fn scratch_logit_rows(&self) -> usize {
        self.scratch.max_logit_rows
    }

    /// Gather `rows` lexical option token vectors from `self.lm_head` into `out`
    /// (`[rows, hidden_size]` FP32) via `embed_q4` / `embed_gather_{q5,q6,q8,bf16}`
    /// without running a full-vocabulary `lm_head` matmul.
    ///
    /// Requires `Qwen4Model` to be opened with
    /// [`Qwen4RuntimeOptions::with_skip_lm_head_repack`]`(true)` on Apple10 MXU
    /// devices so `self.lm_head` remains in native row-major storage.
    pub fn encode_lm_head_gather(
        &self,
        encoder: &Encoder<'_>,
        tokens: &Buffer,
        out: &Buffer,
        rows: usize,
    ) -> Result<(), GpuError> {
        let hidden = self.config.text.hidden_size;
        let (vocab, embed_weight) = match &self.lm_head {
            GpuLinearWeight::Bf16 {
                out_features,
                in_features,
                weight,
            } => {
                if *in_features != hidden {
                    return Err(GpuError::Encode(format!(
                        "lm_head in_features ({in_features}) != hidden_size ({hidden})"
                    )));
                }
                (*out_features, EmbedWeight::Bf16 { table: weight })
            }
            GpuLinearWeight::AffineG64(aff) => {
                if aff.in_features != hidden || aff.group_size != QUANT_GROUP_64 {
                    return Err(GpuError::Encode(format!(
                        "lm_head affine geometry ({}x{}, g={}) incompatible with G64 hidden_size={hidden}",
                        aff.out_features, aff.in_features, aff.group_size
                    )));
                }
                let ew = match aff.bits {
                    QuantBits::Q4 => EmbedWeight::Q4G64 {
                        packed: &aff.weight,
                        scales: &aff.scales,
                        biases: &aff.biases,
                    },
                    QuantBits::Q5 => EmbedWeight::Q5G64 {
                        packed: &aff.weight,
                        scales: &aff.scales,
                        biases: &aff.biases,
                    },
                    QuantBits::Q6 => EmbedWeight::Q6G64 {
                        packed: &aff.weight,
                        scales: &aff.scales,
                        biases: &aff.biases,
                    },
                    QuantBits::Q8 => EmbedWeight::Q8G64 {
                        packed: &aff.weight,
                        scales: &aff.scales,
                        biases: &aff.biases,
                    },
                };
                (aff.out_features, ew)
            }
            GpuLinearWeight::MxuQ4(_) | GpuLinearWeight::PlanarBf16(_) => {
                return Err(GpuError::Encode(
                    "encode_lm_head_gather requires row-major lm_head storage; open Qwen4Model with Qwen4RuntimeOptions::with_skip_lm_head_repack(true)".to_owned(),
                ));
            }
        };
        let _ = encode_embed_gather(encoder, rows, vocab, hidden, embed_weight, tokens, out)?;
        Ok(())
    }

    /// Encode visual patches through the loaded 27-layer ViT vision tower.
    pub fn encode_vision_patches(
        &self,
        patches: &[f32],
        grids: &[VisionGrid],
    ) -> Result<Vec<f32>, Qwen4ModelError> {
        let tower = self.vision.as_ref().ok_or_else(|| {
            Qwen4ModelError::InvalidSession("vision tower is not loaded".to_owned())
        })?;
        Ok(tower.encode_patches(&self.device, patches, grids)?)
    }

    /// Encode visual patches through the loaded 27-layer ViT vision tower using
    /// a reusable [`Qwen4VisionScratchArena`], writing `[merged_rows, out_hidden_size]`
    /// FP32 visual features into `dst_out` starting at row `dst_row_offset`
    /// without copying visual features back to host memory.
    pub fn encode_vision_patches_into_with_arena(
        &self,
        arena: &mut Qwen4VisionScratchArena,
        patches: &[f32],
        grids: &[VisionGrid],
        dst_out: &Buffer,
        dst_row_offset: usize,
    ) -> Result<usize, Qwen4ModelError> {
        let tower = self.vision.as_ref().ok_or_else(|| {
            Qwen4ModelError::InvalidSession("vision tower is not loaded".to_owned())
        })?;
        Ok(tower.encode_patches_into_with_arena(
            &self.device,
            arena,
            patches,
            grids,
            dst_out,
            dst_row_offset,
        )?)
    }

    /// Encode visual patches through the loaded 27-layer ViT vision tower using
    /// a reusable [`Qwen4VisionScratchArena`], returning a freshly allocated
    /// tight GPU [`Buffer`] (`[merged_rows, out_hidden_size]` FP32) and
    /// `merged_rows` without copying visual features back to host memory.
    pub fn encode_vision_patches_to_buffer_with_arena(
        &self,
        arena: &mut Qwen4VisionScratchArena,
        patches: &[f32],
        grids: &[VisionGrid],
    ) -> Result<(Buffer, usize), Qwen4ModelError> {
        let tower = self.vision.as_ref().ok_or_else(|| {
            Qwen4ModelError::InvalidSession("vision tower is not loaded".to_owned())
        })?;
        Ok(tower.encode_patches_to_buffer_with_arena(&self.device, arena, patches, grids)?)
    }

    /// Active QSA block-indexer key storage precision resolved from device
    /// capabilities, runtime activation format, and indexer head geometry.
    pub fn indexer_format(&self) -> QsaIndexerFormat {
        let text = &self.config.text;
        let bf16_ok = self.options.activation_format != ActivationFormat::Fp32
            && self.device.supports_block_sparse_tensor()
            && self
                .device
                .max_threads_per_threadgroup(BLOCK_POOL_RMSNORM_MROPE_BF16_KERNEL)
                .is_some()
            && self
                .device
                .max_threads_per_threadgroup(BLOCK_INDEXER_Q_RMSNORM_MROPE_BF16_KERNEL)
                .is_some()
            && self
                .device
                .max_threads_per_threadgroup(BLOCK_INDEXER_Q_F32_RMSNORM_MROPE_BF16_KERNEL)
                .is_some()
            && self
                .device
                .max_threads_per_threadgroup(BLOCK_INDEXER_SCORE_BF16_KERNEL)
                .is_some()
            && text.indexer_head_dim > 0
            && text.indexer_head_dim <= 256
            && text.indexer_head_dim.is_multiple_of(8)
            && QsaIndexerConfig::from_text_config(text).is_ok_and(|c| {
                c.rotary_dim > 0 && c.rotary_dim.is_multiple_of(2) && c.rotary_dim <= c.head_dim
            });
        if bf16_ok {
            QsaIndexerFormat::Bf16
        } else {
            QsaIndexerFormat::Fp32
        }
    }

    /// Allocate a fresh inference session with capacity for `max_context` tokens.
    pub fn create_session(&self, max_context: usize) -> Result<Qwen4Session, Qwen4ModelError> {
        let text = &self.config.text;
        if max_context == 0 || max_context > text.max_position_embeddings {
            return Err(Qwen4ModelError::InvalidShape {
                context: "Qwen4Model::create_session",
                detail: format!(
                    "max_context ({max_context}) must be in 1..={}",
                    text.max_position_embeddings
                ),
            });
        }
        let kv_dim = text.num_key_value_heads * text.head_dim;
        let row_bytes = kv_row_bytes(self.options.kv_format, kv_dim)?;
        let indexer_format = self.indexer_format();
        let compress_ratio = text.indexer_compress_ratio;
        let max_blocks = max_context.div_ceil(compress_ratio).max(1);
        let eos = text.primary_eos_token_id().unwrap_or(0);

        let mut layers = Vec::with_capacity(text.num_hidden_layers);
        let mut ple_states = Vec::with_capacity(text.num_hidden_layers);

        for (layer_idx, layer_type) in text.layer_types.iter().enumerate() {
            match layer_type {
                Qwen4LayerType::LinearAttention => {
                    let conv_state_len = text.linear_conv_kernel_dim.saturating_sub(1);
                    let conv_dim = text.gdn_conv_dim();
                    let rec_elems = text.linear_num_value_heads
                        * text.linear_value_head_dim
                        * text.linear_key_head_dim;
                    layers.push(LayerSessionState::Gdn(GdnSessionState::new(
                        &self.device,
                        conv_state_len,
                        conv_dim,
                        rec_elems,
                    )?));
                }
                Qwen4LayerType::QwenSparseAttention => {
                    let k_cache = PagedArenaBuffer::new(&self.device, max_context, row_bytes)?;
                    let v_cache = PagedArenaBuffer::new(&self.device, max_context, row_bytes)?;
                    let idx_row_bytes = text.indexer_head_dim * indexer_format.elem_bytes();
                    let indexer_raw_keys =
                        PagedArenaBuffer::new(&self.device, max_context, idx_row_bytes)?;
                    let indexer_pooled_keys =
                        PagedArenaBuffer::new(&self.device, max_blocks, idx_row_bytes)?;
                    layers.push(LayerSessionState::Qsa(QsaSessionState {
                        k_cache,
                        v_cache,
                        kv_row_bytes: row_bytes,
                        indexer_format,
                        indexer_raw_keys,
                        indexer_pooled_keys,
                        indexer_head_dim: text.indexer_head_dim,
                        indexer_compress_ratio: compress_ratio,
                        indexer_complete_blocks: 0,
                    }));
                }
            }

            if text.is_ple_layer(layer_idx) {
                let context_len = text.ngram_size - 1;
                let conv_state_len = (text.ple_conv_kernel_size - 1) * text.ngram_size;
                let channels = text.hc_hidden_size();
                let mut conv_state = self
                    .device
                    .buffer((conv_state_len * channels).max(1) * size_of::<f32>())?;
                conv_state.zero();
                ple_states.push(Some(PleSessionState {
                    token_context: vec![i64::from(eos); context_len],
                    conv_state,
                    conv_state_len,
                    channels,
                    eos_token_id: eos,
                    spec_backup: None,
                }));
            } else {
                ple_states.push(None);
            }
        }

        let positions_buf = PagedArenaBuffer::new(&self.device, max_context, 3 * size_of::<u32>())?;
        let block_positions_buf =
            PagedArenaBuffer::new(&self.device, max_blocks, 3 * size_of::<u32>())?;

        Ok(Qwen4Session {
            device: Arc::clone(&self.device),
            max_context,
            kv_lease: self.qsa_kv_pool.acquire_lease(),
            kv_format: self.options.kv_format,
            indexer_format,
            seq_len: 0,
            compress_ratio,
            positions: Vec::new(),
            positions_buf,
            block_positions_buf,
            layers,
            ple_states,
            spec_gdn_pending_rows: 0,
            spec_gdn_active: 0,
            spec_inflight_rows: 0,
            spec_step_positions: Vec::new(),
            tree_meta: None,
            pending_tree_compaction: None,
            resident_chunk_ids: Vec::new(),
            i8_gdn_restore_buf: None,
            pending_i8_gdn_restore: Vec::new(),
        })
    }

    /// Run a prefill pass over `input_ids`, returning `[input_ids.len(), vocab_size]`
    /// FP32 logits and advancing `session` in place.
    pub fn forward_prefill(
        &mut self,
        session: &mut Qwen4Session,
        input_ids: &[u32],
        positions: Option<&[[i32; 3]]>,
        vision: Option<VisionInjection<'_>>,
    ) -> Result<Vec<f32>, Qwen4ModelError> {
        self.forward_single(session, input_ids, positions, vision, false)
    }

    /// Like [`Self::forward_prefill`], projecting `lm_head` only for the final
    /// token and returning `[vocab_size]` FP32 logits.
    pub fn forward_prefill_last(
        &mut self,
        session: &mut Qwen4Session,
        input_ids: &[u32],
        positions: Option<&[[i32; 3]]>,
        vision: Option<VisionInjection<'_>>,
    ) -> Result<Vec<f32>, Qwen4ModelError> {
        self.forward_single(session, input_ids, positions, vision, true)
    }

    /// Execute one prefill chunk inside a single Metal command graph:
    ///
    /// - Optionally skips `lm_head` on intermediate chunks (`compute_last_logits == false`)
    ///   while still populating any enabled external capture slots,
    /// - Optionally encodes GPU-side GDN + PLE checkpoint state copies into
    ///   `state_capture` inside the same encoder,
    /// - Launches any scheduled cross-chunk PLE read-ahead (`schedule_next_chunk_ple_readahead`)
    ///   as soon as chunk `k`'s PLE layers are submitted to the GPU, and
    /// - Invokes `tail(&encoder)` inside the exact same encoder (e.g., to fold
    ///   DFlash2 prefill context commits with zero mid-prefill host stalls).
    #[allow(clippy::too_many_arguments)]
    pub fn forward_prefill_with_graph<F>(
        &mut self,
        session: &mut Qwen4Session,
        input_ids: &[u32],
        positions: Option<&[[i32; 3]]>,
        vision: Option<VisionInjection<'_>>,
        compute_last_logits: bool,
        state_capture: Option<&Qwen4GpuStateCapture>,
        tail: F,
    ) -> Result<Option<Vec<f32>>, Qwen4ModelError>
    where
        F: FnOnce(&Encoder<'_>) -> Result<(), GpuError>,
    {
        self.forward_single_with_options(
            session,
            input_ids,
            positions,
            vision,
            true,
            !compute_last_logits,
            state_capture,
            |enc, _| tail(enc),
        )?;
        if compute_last_logits {
            Ok(Some(read_buffer_f32(
                &self.scratch.logits_out,
                self.config.text.vocab_size,
            )?))
        } else {
            Ok(None)
        }
    }

    /// Zero-split multi-checkpoint prefill (`S7a`): executes all dense, MoE, HC,
    /// and QSA projections **once** across `input_ids`, while segmenting only
    /// stateful PLE dilated Conv1d and GDN recurrence at strictly ascending
    /// `checkpoints[i].row_end` boundaries (`1 <= row_end <= input_ids.len()`)
    /// and copying QSA KV/indexer ranges `[start_tok .. kv_before + row_end)`
    /// at the end of the pass.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_prefill_with_checkpoints_graph<F>(
        &mut self,
        session: &mut Qwen4Session,
        input_ids: &[u32],
        positions: Option<&[[i32; 3]]>,
        vision: Option<VisionInjection<'_>>,
        compute_last_logits: bool,
        checkpoints: &[Qwen4InLoopCheckpoint<'_>],
        tail: F,
    ) -> Result<Option<Vec<f32>>, Qwen4ModelError>
    where
        F: FnOnce(&Encoder<'_>) -> Result<(), GpuError>,
    {
        let mut prev_end = 0usize;
        for ckpt in checkpoints {
            if ckpt.row_end <= prev_end || ckpt.row_end > input_ids.len() {
                return Err(Qwen4ModelError::InvalidShape {
                    context: "Qwen4Model::forward_prefill_with_checkpoints_graph",
                    detail: format!(
                        "checkpoint row_end {} must be strictly ascending within 1..={}",
                        ckpt.row_end,
                        input_ids.len()
                    ),
                });
            }
            prev_end = ckpt.row_end;
        }
        self.forward_single_with_checkpoints_options(
            session,
            input_ids,
            positions,
            vision.map(Qwen4VisionInput::Host),
            true,
            !compute_last_logits,
            None,
            checkpoints,
            |enc, _| tail(enc),
        )?;
        if compute_last_logits {
            Ok(Some(read_buffer_f32(
                &self.scratch.logits_out,
                self.config.text.vocab_size,
            )?))
        } else {
            Ok(None)
        }
    }

    /// Execute one prefill chunk (`1..=input_ids.len()` tokens) through all Qwen4
    /// decoder layers and the final `MixOnly` `hyper_connection_mixer`, writing
    /// `[input_ids.len(), hidden_size]` **FP32** hidden states directly into
    /// `dst_hidden_f32` starting at `dst_row_offset`, completely skipping the
    /// `lm_head` matmul and invoking `tail(&encoder, &dst_view)` inside the **same**
    /// Metal command buffer / compute encoder.
    ///
    /// Order of GPU work encoded into the single `Encoder`:
    /// 1. `embed_tokens` gather + optional `vision` (`Host` or `GpuSpans`) copy into `embed_out`.
    /// 2. 4-stream HC expand + all hybrid `(PLE, GDN / QSA, MoE)` layers.
    /// 3. Final `MixOnly` `self.hyper_connection_mixer` writing `[rows, hidden_size]`
    ///    FP32 directly into `dst_view` (`dst_hidden_f32[dst_row_offset .. dst_row_offset + rows]`).
    /// 4. Optional `state_capture` GPU-to-GPU state copies (`GDN`, `PLE`, and any armed `QSA` range).
    /// 5. Caller `tail(&encoder, &dst_view)`.
    /// 6. Cross-chunk async PLE read-ahead launch (if queued via `schedule_next_chunk_ple_readahead`)
    ///    followed by `encoder.finish()`.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_prefill_post_hc_with_tail<F>(
        &mut self,
        session: &mut Qwen4Session,
        input_ids: &[u32],
        positions: Option<&[[i32; 3]]>,
        vision: Option<Qwen4VisionInput<'_>>,
        dst_hidden_f32: &Buffer,
        dst_row_offset: usize,
        state_capture: Option<&Qwen4GpuStateCapture>,
        tail: F,
    ) -> Result<(), Qwen4ModelError>
    where
        F: FnOnce(&Encoder<'_>, &Buffer) -> Result<(), GpuError>,
    {
        let single_ckpt = state_capture.map(|capture| {
            [Qwen4InLoopCheckpoint {
                row_end: input_ids.len(),
                capture,
            }]
        });
        let ckpt_slice = single_ckpt.as_ref().map_or(&[][..], |a| &a[..]);
        self.forward_prefill_post_hc_with_checkpoints_and_tail(
            session,
            input_ids,
            positions,
            vision,
            dst_hidden_f32,
            dst_row_offset,
            ckpt_slice,
            tail,
        )
    }

    /// Multi-checkpoint companion to [`Self::forward_prefill_post_hc_with_tail`]
    /// supporting zero-split in-loop GDN/PLE + terminal QSA state captures at
    /// strictly ascending `checkpoints[i].row_end` boundaries (`1 <= row_end <= input_ids.len()`).
    #[allow(clippy::too_many_arguments)]
    pub fn forward_prefill_post_hc_with_checkpoints_and_tail<F>(
        &mut self,
        session: &mut Qwen4Session,
        input_ids: &[u32],
        positions: Option<&[[i32; 3]]>,
        vision: Option<Qwen4VisionInput<'_>>,
        dst_hidden_f32: &Buffer,
        dst_row_offset: usize,
        checkpoints: &[Qwen4InLoopCheckpoint<'_>],
        tail: F,
    ) -> Result<(), Qwen4ModelError>
    where
        F: FnOnce(&Encoder<'_>, &Buffer) -> Result<(), GpuError>,
    {
        let tokens = input_ids.len();
        if tokens == 0 {
            return Err(Qwen4ModelError::InvalidShape {
                context: "Qwen4Model::forward_prefill_post_hc_with_tail",
                detail: "input_ids must be non-empty".to_owned(),
            });
        }
        let mut prev_end = 0usize;
        for ckpt in checkpoints {
            if ckpt.row_end <= prev_end || ckpt.row_end > tokens {
                return Err(Qwen4ModelError::InvalidShape {
                    context: "Qwen4Model::forward_prefill_post_hc_with_checkpoints_and_tail",
                    detail: format!(
                        "checkpoint row_end {} must be strictly ascending within 1..={tokens}",
                        ckpt.row_end
                    ),
                });
            }
            prev_end = ckpt.row_end;
        }
        let h = self.config.text.hidden_size;
        let row_bytes =
            h.checked_mul(size_of::<f32>())
                .ok_or_else(|| Qwen4ModelError::InvalidShape {
                    context: "Qwen4Model::forward_prefill_post_hc_with_tail",
                    detail: "hidden_size * size_of::<f32>() overflow".to_owned(),
                })?;
        let offset_bytes =
            dst_row_offset
                .checked_mul(row_bytes)
                .ok_or_else(|| Qwen4ModelError::InvalidShape {
                    context: "Qwen4Model::forward_prefill_post_hc_with_tail",
                    detail: "dst_row_offset byte offset overflow".to_owned(),
                })?;
        let len_bytes =
            tokens
                .checked_mul(row_bytes)
                .ok_or_else(|| Qwen4ModelError::InvalidShape {
                    context: "Qwen4Model::forward_prefill_post_hc_with_tail",
                    detail: "dst_hidden_f32 length overflow".to_owned(),
                })?;
        let end_bytes =
            offset_bytes
                .checked_add(len_bytes)
                .ok_or_else(|| Qwen4ModelError::InvalidShape {
                    context: "Qwen4Model::forward_prefill_post_hc_with_tail",
                    detail: "dst_hidden_f32 end offset overflow".to_owned(),
                })?;
        if end_bytes > dst_hidden_f32.len() {
            return Err(Qwen4ModelError::InvalidShape {
                context: "Qwen4Model::forward_prefill_post_hc_with_tail",
                detail: format!(
                    "dst_hidden_f32 holds {} bytes, need {end_bytes} for offset={dst_row_offset} rows={tokens} hidden={h}",
                    dst_hidden_f32.len()
                ),
            });
        }
        let dst_view = self
            .device
            .buffer_view(dst_hidden_f32, offset_bytes, len_bytes)?;
        if !dst_view.gpu_address().is_multiple_of(16) {
            return Err(Qwen4ModelError::InvalidShape {
                context: "Qwen4Model::forward_prefill_post_hc_with_tail",
                detail: format!(
                    "dst_hidden_f32 view gpu_address {:#x} must be 16-byte aligned",
                    dst_view.gpu_address()
                ),
            });
        }
        self.forward_single_with_checkpoints_options(
            session,
            input_ids,
            positions,
            vision,
            false,
            true,
            Some(&dst_view),
            checkpoints,
            tail,
        )
    }

    /// Like [`Self::forward_prefill_last`], invoking `tail` on `[1, vocab_size]` GPU
    /// logits inside the same Metal command buffer without copying logits to CPU.
    pub fn forward_prefill_last_with<F>(
        &mut self,
        session: &mut Qwen4Session,
        input_ids: &[u32],
        positions: Option<&[[i32; 3]]>,
        vision: Option<VisionInjection<'_>>,
        tail: F,
    ) -> Result<(), Qwen4ModelError>
    where
        F: FnOnce(&Encoder<'_>, &Buffer) -> Result<(), GpuError>,
    {
        self.forward_single_with(session, input_ids, positions, vision, true, tail)
    }

    /// Run a batched text-only prefill pass across `lanes.len() >= 1` independent
    /// sessions in one Metal submission, projecting `lm_head` only for the final
    /// token of each lane and returning `[lanes.len(), vocab_size]` FP32 logits.
    pub fn forward_prefill_lanes_last(
        &mut self,
        lanes: &mut [Qwen4SpecLaneInput<'_>],
    ) -> Result<Vec<f32>, Qwen4ModelError> {
        if lanes.is_empty() {
            return Err(Qwen4ModelError::InvalidShape {
                context: "Qwen4Model::forward_prefill_lanes_last",
                detail: "lanes must not be empty".to_owned(),
            });
        }
        if lanes.len() == 1 {
            return self.forward_prefill_last(
                lanes[0].session,
                lanes[0].token_ids,
                lanes[0].positions,
                None,
            );
        }

        {
            let mut flush_refs: Vec<&mut Qwen4Session> =
                lanes.iter_mut().map(|l| &mut *l.session).collect();
            self.flush_speculative_sessions(&mut flush_refs)?;
        }

        let mut total_rows = 0usize;
        let mut max_new_len = 0usize;
        for (l_idx, lane) in lanes.iter().enumerate() {
            let w = lane.token_ids.len();
            if w == 0 {
                return Err(Qwen4ModelError::InvalidShape {
                    context: "Qwen4Model::forward_prefill_lanes_last",
                    detail: format!("lane {l_idx} token_ids must not be empty"),
                });
            }
            if let Some(pos) = lane.positions {
                if pos.len() != w {
                    return Err(Qwen4ModelError::InvalidShape {
                        context: "Qwen4Model::forward_prefill_lanes_last",
                        detail: format!(
                            "lane {l_idx} positions.len() ({}) != token_ids.len() ({w})",
                            pos.len()
                        ),
                    });
                }
            }
            if lane.session.seq_len + w > lane.session.max_context {
                return Err(Qwen4ModelError::InvalidSession(format!(
                    "lane {l_idx} context overflow: {} + {w} > {}",
                    lane.session.seq_len, lane.session.max_context
                )));
            }
            if lane.session.kv_format != self.options.kv_format {
                return Err(Qwen4ModelError::InvalidSession(format!(
                    "lane {l_idx} kv_format {} != model kv_format {}",
                    lane.session.kv_format.as_str(),
                    self.options.kv_format.as_str()
                )));
            }
            total_rows += w;
            max_new_len = max_new_len.max(lane.session.seq_len + w);
        }

        let num_lanes = lanes.len();
        self.ensure_scratch(total_rows, max_new_len, num_lanes)?;
        for lane in lanes.iter_mut() {
            lane.session
                .ensure_capacity(lane.session.seq_len + lane.token_ids.len())?;
        }

        let mut all_tokens = Vec::with_capacity(total_rows);
        let mut lane_specs = Vec::with_capacity(num_lanes);
        let mut per_lane_positions: Vec<Vec<[i32; 3]>> = Vec::with_capacity(num_lanes);
        let mut row_offset = 0usize;
        for (l_idx, lane) in lanes.iter_mut().enumerate() {
            let w = lane.token_ids.len();
            let old_len = lane.session.seq_len;
            lane.session.invalidate_resident_chunks_from(old_len);
            let new_len = old_len + w;
            let step_positions: Vec<[i32; 3]> = match lane.positions {
                Some(p) => p.to_vec(),
                None => (0..w)
                    .map(|t| {
                        let p = (old_len + t) as i32;
                        [p, p, p]
                    })
                    .collect(),
            };
            lane.session
                .positions_buf
                .write_range(old_len * 12, &positions_to_le_bytes(&step_positions))?;
            let old_blocks = old_len / lane.session.compress_ratio;
            let new_blocks = new_len / lane.session.compress_ratio;
            if new_blocks > old_blocks {
                let mut blk_pos = Vec::with_capacity(new_blocks - old_blocks);
                for b in old_blocks..new_blocks {
                    let start_tok = b * lane.session.compress_ratio;
                    let p = if start_tok < old_len {
                        lane.session.positions[start_tok]
                    } else {
                        step_positions[start_tok - old_len]
                    };
                    blk_pos.push(p);
                }
                lane.session
                    .block_positions_buf
                    .write_range(old_blocks * 12, &positions_to_le_bytes(&blk_pos))?;
            }
            let step_pos = if w == 1 {
                Some(step_positions[0])
            } else {
                None
            };
            per_lane_positions.push(step_positions);
            all_tokens.extend_from_slice(lane.token_ids);
            lane_specs.push(LaneRunSpec {
                lane_idx: l_idx,
                row_offset,
                rows: w,
                old_seq_len: old_len,
                step_pos,
                tree_anc_masks: None,
            });
            row_offset += w;
        }

        self.cancel_ple_chunk_readahead();
        let mut ple_tickets = Vec::with_capacity(self.layers.len());
        for (layer_idx, layer) in self.layers.iter_mut().enumerate() {
            if let Some(ple_gpu) = layer.ple.as_mut() {
                let ngram_heads = ple_gpu.hash_spec.ngram_heads;
                let mut all_lookups: Vec<PleHeadLookup> =
                    Vec::with_capacity(total_rows * ngram_heads);
                for lane in lanes.iter_mut() {
                    let ple_state =
                        lane.session.ple_states[layer_idx].as_mut().ok_or_else(|| {
                            Qwen4ModelError::InvalidSession(format!(
                                "missing PLE state at layer {layer_idx}"
                            ))
                        })?;
                    let lane_lookups = ple_gpu
                        .hash_spec
                        .hash_tokens(lane.token_ids, &mut ple_state.token_context)?;
                    all_lookups.extend_from_slice(&lane_lookups);
                }
                if let Some(gpu_slab) = ple_gpu.gpu_slab.as_mut() {
                    let mut cache = ple_gpu
                        .row_cache
                        .lock()
                        .unwrap_or_else(|poisoned| poisoned.into_inner());
                    cache.ensure_headroom(&self.device, gpu_slab, total_rows * ngram_heads)?;
                }
                let ticket = ple_gpu
                    .row_cache
                    .lock()
                    .unwrap_or_else(|poisoned| poisoned.into_inner())
                    .prefetch_embeddings(total_rows, ngram_heads, &all_lookups)?;
                ple_tickets.push(Some(ticket));
            } else {
                ple_tickets.push(None);
            }
        }

        self.scratch
            .tokens_u32
            .write_range(0, &u32_slice_to_le_bytes(&all_tokens))?;

        {
            let mut sess_refs: Vec<&mut Qwen4Session> =
                lanes.iter_mut().map(|l| &mut *l.session).collect();
            self.execute_forward_graph_with(
                &mut sess_refs,
                &lane_specs,
                total_rows,
                None,
                &mut ple_tickets,
                true,
                false,
                false,
                None,
                &[],
                |_, _| Ok(()),
            )?;
        }

        for (lane, step_positions) in lanes.iter_mut().zip(per_lane_positions.iter()) {
            let old_len = lane.session.seq_len;
            lane.session.invalidate_resident_chunks_from(old_len);
            let new_len = old_len + lane.token_ids.len();
            let new_blocks = new_len / lane.session.compress_ratio;
            lane.session.positions.extend_from_slice(step_positions);
            lane.session.seq_len = new_len;
            for layer in &mut lane.session.layers {
                if let LayerSessionState::Qsa(qsa) = layer {
                    qsa.indexer_complete_blocks = new_blocks;
                }
            }
        }

        Ok(read_buffer_f32(
            &self.scratch.logits_out,
            num_lanes * self.config.text.vocab_size,
        )?)
    }

    /// Run a single-token decode step, returning `[vocab_size]` FP32 logits.
    pub fn forward_decode(
        &mut self,
        session: &mut Qwen4Session,
        token_id: u32,
        position: Option<[i32; 3]>,
    ) -> Result<Vec<f32>, Qwen4ModelError> {
        let pos_arr = position.map(|p| [p]);
        self.forward_single(
            session,
            &[token_id],
            pos_arr.as_ref().map(|a| a.as_slice()),
            None,
            false,
        )
    }

    /// Run a batched single-token decode step across `sessions.len() >= 1`
    /// independent lanes, returning `[lanes, vocab_size]` FP32 logits.
    pub fn forward_decode_batch(
        &mut self,
        sessions: &mut [&mut Qwen4Session],
        token_ids: &[u32],
        positions: Option<&[[i32; 3]]>,
    ) -> Result<Vec<f32>, Qwen4ModelError> {
        let lanes = sessions.len();
        self.forward_decode_batch_with(sessions, token_ids, positions, |_, _| Ok(()))?;
        Ok(read_buffer_f32(
            &self.scratch.logits_out,
            lanes * self.config.text.vocab_size,
        )?)
    }

    /// Like [`Self::forward_decode_batch`], invoking `tail` on `[lanes, vocab_size]`
    /// GPU logits in the same Metal command buffer without reading logits back to CPU.
    pub fn forward_decode_batch_with<F>(
        &mut self,
        sessions: &mut [&mut Qwen4Session],
        token_ids: &[u32],
        positions: Option<&[[i32; 3]]>,
        tail: F,
    ) -> Result<(), Qwen4ModelError>
    where
        F: FnOnce(&Encoder<'_>, &Buffer) -> Result<(), GpuError>,
    {
        let lanes = sessions.len();
        if lanes == 0 {
            return Err(Qwen4ModelError::InvalidShape {
                context: "Qwen4Model::forward_decode_batch",
                detail: "sessions must be non-empty".to_owned(),
            });
        }
        if token_ids.len() != lanes {
            return Err(Qwen4ModelError::InvalidShape {
                context: "Qwen4Model::forward_decode_batch",
                detail: format!("expected {lanes} token_ids, got {}", token_ids.len()),
            });
        }
        if let Some(pos) = positions {
            if pos.len() != lanes {
                return Err(Qwen4ModelError::InvalidShape {
                    context: "Qwen4Model::forward_decode_batch",
                    detail: format!("expected {lanes} positions, got {}", pos.len()),
                });
            }
        }
        let vocab_size = self.config.text.vocab_size;
        for (lane, (&tok, sess)) in token_ids.iter().zip(sessions.iter()).enumerate() {
            if (tok as usize) >= vocab_size {
                return Err(Qwen4ModelError::InvalidShape {
                    context: "Qwen4Model::forward_decode_batch",
                    detail: format!("lane {lane} token {tok} >= vocab_size {vocab_size}"),
                });
            }
            if sess.seq_len + 1 > sess.max_context {
                return Err(Qwen4ModelError::InvalidSession(format!(
                    "lane {lane} seq_len {} + 1 exceeds max_context {}",
                    sess.seq_len, sess.max_context
                )));
            }
            if sess.kv_format != self.options.kv_format {
                return Err(Qwen4ModelError::InvalidSession(format!(
                    "lane {lane} kv_format {} != model kv_format {}",
                    sess.kv_format.as_str(),
                    self.options.kv_format.as_str()
                )));
            }
        }

        self.flush_speculative_sessions(sessions)?;

        let max_new_len = sessions.iter().map(|s| s.seq_len + 1).max().unwrap_or(1);
        for sess in sessions.iter_mut() {
            sess.ensure_capacity(sess.seq_len + 1)?;
        }
        self.ensure_scratch(lanes, max_new_len, lanes)?;

        // Prepare per-lane 3D positions and write them into each session's GPU position buffers.
        let mut lane_positions: Vec<[i32; 3]> = Vec::with_capacity(lanes);
        for (lane, sess) in sessions.iter_mut().enumerate() {
            let pos = match positions {
                Some(p) => p[lane],
                None => {
                    let p = sess.seq_len as i32;
                    [p, p, p]
                }
            };
            lane_positions.push(pos);
            let old_len = sess.seq_len;
            let new_len = old_len + 1;
            sess.positions_buf
                .write_range(old_len * 12, &positions_to_le_bytes(&[pos]))?;
            let old_blocks = old_len / sess.compress_ratio;
            let new_blocks = new_len / sess.compress_ratio;
            if new_blocks > old_blocks {
                let blk_start_tok = old_blocks * sess.compress_ratio;
                let blk_pos = if blk_start_tok < old_len {
                    sess.positions[blk_start_tok]
                } else {
                    pos
                };
                sess.block_positions_buf
                    .write_range(old_blocks * 12, &positions_to_le_bytes(&[blk_pos]))?;
            }
        }

        // Dispatch parallel NVMe `pread` prefetch for PLE layers before opening the GPU command buffer.
        let mut ple_tickets = self.start_ple_batch_prefetch(sessions, token_ids)?;

        // Upload token ids.
        self.scratch
            .tokens_u32
            .write_range(0, &u32_slice_to_le_bytes(token_ids))?;

        let lane_specs: Vec<LaneRunSpec> = (0..lanes)
            .map(|lane| LaneRunSpec {
                lane_idx: lane,
                row_offset: lane,
                rows: 1,
                old_seq_len: sessions[lane].seq_len,
                step_pos: Some(lane_positions[lane]),
                tree_anc_masks: None,
            })
            .collect();

        self.execute_forward_graph_with(
            sessions,
            &lane_specs,
            lanes,
            None,
            &mut ple_tickets,
            false,
            false,
            false,
            None,
            &[],
            tail,
        )?;

        // Commit host-side session metadata after GPU completion.
        for (lane, sess) in sessions.iter_mut().enumerate() {
            let old_len = sess.seq_len;
            sess.invalidate_resident_chunks_from(old_len);
            sess.positions.push(lane_positions[lane]);
            sess.seq_len += 1;
            let new_blocks = sess.seq_len / sess.compress_ratio;
            for layer in &mut sess.layers {
                if let LayerSessionState::Qsa(qsa) = layer {
                    qsa.indexer_complete_blocks = new_blocks;
                }
            }
        }

        Ok(())
    }

    /// Flush any deferred GDN or PLE speculative state on `session` so `conv_state`
    /// and `recurrent_state` reflect all previously accepted speculative tokens.
    pub fn flush_speculative_state(
        &self,
        session: &mut Qwen4Session,
    ) -> Result<(), Qwen4ModelError> {
        let mut refs = [session];
        self.flush_speculative_sessions(&mut refs)
    }

    /// Batch-flush deferred GDN and PLE speculative states across `sessions` in one
    /// Metal command buffer (no-op when no session has pending speculative state).
    pub fn flush_speculative_sessions(
        &self,
        sessions: &mut [&mut Qwen4Session],
    ) -> Result<(), Qwen4ModelError> {
        if !sessions.iter().any(|s| s.has_pending_speculative_state()) {
            return Ok(());
        }
        let text = &self.config.text;
        let hk = text.linear_num_key_heads;
        let hv = text.linear_num_value_heads;
        let dk = text.linear_key_head_dim;
        let dv = text.linear_value_head_dim;
        let key_dim = hk * dk;
        let conv_dim = text.gdn_conv_dim();

        let encoder = self.device.encode()?;
        self.encode_pending_tree_compactions(&encoder, sessions)?;
        self.encode_pending_ple_rewinds(&encoder, sessions)?;

        for sess in sessions.iter_mut() {
            let p_rows = sess.spec_gdn_pending_rows;
            if p_rows == 0 {
                continue;
            }
            let cur = sess.spec_gdn_active;
            for (layer_idx, layer) in self.layers.iter().enumerate() {
                let LayerAttnGpuWeights::Gdn(gdn) = &layer.attn else {
                    continue;
                };
                let LayerSessionState::Gdn(gdn_state) = &sess.layers[layer_idx] else {
                    return Err(Qwen4ModelError::InvalidSession(format!(
                        "layer {layer_idx} session state mismatch (expected GDN)"
                    )));
                };
                let pending = gdn_state.pending.as_ref().ok_or_else(|| {
                    Qwen4ModelError::InvalidSession(
                        "missing GDN speculative buffers during flush".to_owned(),
                    )
                })?;
                encode_conv1d_silu_deferred(
                    &encoder,
                    p_rows,
                    0,
                    conv_dim,
                    &pending.qkv[cur],
                    &pending.qkv[cur],
                    &gdn.conv1d_weight_bf16,
                    &self.scratch.gdn_conv_out,
                    gdn_state.active_conv_state(),
                )?;
                let def_shape = GdnDeferredShape::new(p_rows, 0, hv, dv, dk, hk, key_dim)?;
                encode_gdn_step_deferred(
                    &encoder,
                    def_shape,
                    &pending.conv[cur],
                    &pending.g[cur],
                    &pending.beta[cur],
                    &pending.conv[cur],
                    &pending.g[cur],
                    &pending.beta[cur],
                    &gdn_state.recurrent_state,
                    &self.scratch.gdn_delta_out,
                )?;
            }
            sess.spec_gdn_pending_rows = 0;
        }

        encoder.finish()?;
        Ok(())
    }

    /// Evaluate multi-token speculative verification blocks across `lanes`, returning
    /// concatenated `[sum(lane.token_ids.len()), vocab_size]` FP32 logits.
    ///
    /// Call [`Self::finish_speculative_lane`] on each lane afterwards with the exact
    /// accepted row count `0..=lane.token_ids.len()`.
    pub fn forward_speculative_lanes(
        &mut self,
        lanes: &mut [Qwen4SpecLaneInput<'_>],
    ) -> Result<Vec<f32>, Qwen4ModelError> {
        let total_rows: usize = lanes.iter().map(|l| l.token_ids.len()).sum();
        self.forward_speculative_lanes_with(lanes, |_, _| Ok(()))?;
        Ok(read_buffer_f32(
            &self.scratch.logits_out,
            total_rows * self.config.text.vocab_size,
        )?)
    }

    /// Evaluate multi-token speculative verification blocks across `lanes` and invoke
    /// `tail` on `[total_rows, vocab_size]` GPU logits inside the same Metal command
    /// buffer (avoiding host logit readback).
    pub fn forward_speculative_lanes_with<F>(
        &mut self,
        lanes: &mut [Qwen4SpecLaneInput<'_>],
        tail: F,
    ) -> Result<(), Qwen4ModelError>
    where
        F: FnOnce(&Encoder<'_>, &Buffer) -> Result<(), GpuError>,
    {
        if lanes.is_empty() {
            return Err(Qwen4ModelError::InvalidShape {
                context: "Qwen4Model::forward_speculative_lanes_with",
                detail: "lanes must be non-empty".to_owned(),
            });
        }
        let text = &self.config.text;
        let vocab_size = text.vocab_size;
        let mut total_rows = 0usize;
        let mut max_new_len = 1usize;

        for (l_idx, lane) in lanes.iter().enumerate() {
            let w = lane.token_ids.len();
            if w == 0 {
                return Err(Qwen4ModelError::InvalidShape {
                    context: "Qwen4Model::forward_speculative_lanes_with",
                    detail: format!("lane {l_idx} token_ids must be non-empty"),
                });
            }
            if lane.session.spec_inflight_rows > 0 {
                return Err(Qwen4ModelError::InvalidSession(format!(
                    "lane {l_idx} already has {} unfinalized speculative rows",
                    lane.session.spec_inflight_rows
                )));
            }
            for (t_idx, &tok) in lane.token_ids.iter().enumerate() {
                if (tok as usize) >= vocab_size {
                    return Err(Qwen4ModelError::InvalidShape {
                        context: "Qwen4Model::forward_speculative_lanes_with",
                        detail: format!(
                            "lane {l_idx} token_ids[{t_idx}] = {tok} >= vocab_size {vocab_size}"
                        ),
                    });
                }
            }
            if let Some(pos) = lane.positions {
                if pos.len() != w {
                    return Err(Qwen4ModelError::InvalidShape {
                        context: "Qwen4Model::forward_speculative_lanes_with",
                        detail: format!("lane {l_idx} expected {w} positions, got {}", pos.len()),
                    });
                }
            }
            if lane.session.seq_len + w > lane.session.max_context {
                return Err(Qwen4ModelError::InvalidSession(format!(
                    "lane {l_idx} seq_len {} + {w} exceeds max_context {}",
                    lane.session.seq_len, lane.session.max_context
                )));
            }
            if lane.session.kv_format != self.options.kv_format {
                return Err(Qwen4ModelError::InvalidSession(format!(
                    "lane {l_idx} kv_format {} != model kv_format {}",
                    lane.session.kv_format.as_str(),
                    self.options.kv_format.as_str()
                )));
            }
            total_rows += w;
            max_new_len = max_new_len.max(lane.session.seq_len + w);
        }

        self.ensure_scratch(total_rows, max_new_len, total_rows)?;
        for lane in lanes.iter_mut() {
            lane.session
                .ensure_capacity(lane.session.seq_len + lane.token_ids.len())?;
            self.ensure_session_spec_buffers(lane.session, lane.token_ids.len())?;
        }

        let mut all_tokens = Vec::with_capacity(total_rows);
        let mut lane_specs = Vec::with_capacity(lanes.len());
        let mut row_offset = 0usize;
        let ple_kernel = self.config.text.ple_conv_kernel_size;
        let ple_dilation = self.config.text.ngram_size;
        let ple_state_len = ple_kernel.saturating_sub(1) * ple_dilation;
        for (l_idx, lane) in lanes.iter_mut().enumerate() {
            let w = lane.token_ids.len();
            let old_len = lane.session.seq_len;
            lane.session.invalidate_resident_chunks_from(old_len);
            let new_len = old_len + w;
            let step_positions: Vec<[i32; 3]> = match lane.positions {
                Some(p) => p.to_vec(),
                None => (0..w)
                    .map(|t| {
                        let p = (old_len + t) as i32;
                        [p, p, p]
                    })
                    .collect(),
            };
            lane.session
                .positions_buf
                .write_range(old_len * 12, &positions_to_le_bytes(&step_positions))?;
            let tree_anc_masks = if let Some(tree) = lane.tree {
                if w > 16
                    || tree.parents.len() != w
                    || tree.ancestor_masks.len() != w
                    || tree.conv_indices.len() != w * 4
                {
                    return Err(Qwen4ModelError::InvalidShape {
                        context: "Qwen4Model::forward_speculative_lanes_with",
                        detail: format!(
                            "invalid tree spec for lane {l_idx} (w={w}, parents={}, masks={}, conv_idx={})",
                            tree.parents.len(),
                            tree.ancestor_masks.len(),
                            tree.conv_indices.len()
                        ),
                    });
                }
                let meta = lane.session.tree_meta.as_mut().ok_or_else(|| {
                    Qwen4ModelError::InvalidSession(format!(
                        "missing tree metadata buffers on lane {l_idx}"
                    ))
                })?;
                meta.parents_buf
                    .write_range(0, &i32_slice_to_le_bytes(tree.parents))?;
                meta.gdn_conv_idx_buf
                    .write_range(0, &i32_slice_to_le_bytes(tree.conv_indices))?;
                if ple_kernel > 0 {
                    let ple_idx = build_ple_tree_conv_indices(
                        tree.parents,
                        ple_kernel,
                        ple_dilation,
                        ple_state_len,
                    );
                    meta.ple_conv_idx_buf
                        .write_range(0, &i32_slice_to_le_bytes(&ple_idx))?;
                }
                let mut masks = [0u32; 16];
                masks[..w].copy_from_slice(tree.ancestor_masks);
                Some(LaneTreeMasks::Inline(masks))
            } else {
                let old_blocks = old_len / lane.session.compress_ratio;
                let new_blocks = new_len / lane.session.compress_ratio;
                if new_blocks > old_blocks {
                    let mut blk_pos = Vec::with_capacity(new_blocks - old_blocks);
                    for b in old_blocks..new_blocks {
                        let start_tok = b * lane.session.compress_ratio;
                        let p = if start_tok < old_len {
                            lane.session.positions[start_tok]
                        } else {
                            step_positions[start_tok - old_len]
                        };
                        blk_pos.push(p);
                    }
                    lane.session
                        .block_positions_buf
                        .write_range(old_blocks * 12, &positions_to_le_bytes(&blk_pos))?;
                }
                None
            };
            let step_pos = if w == 1 && tree_anc_masks.is_none() {
                Some(step_positions[0])
            } else {
                None
            };
            lane.session.spec_step_positions = step_positions;
            all_tokens.extend_from_slice(lane.token_ids);
            lane_specs.push(LaneRunSpec {
                lane_idx: l_idx,
                row_offset,
                rows: w,
                old_seq_len: old_len,
                step_pos,
                tree_anc_masks,
            });
            row_offset += w;
        }

        let mut ple_tickets = self.start_ple_speculative_prefetch(lanes, total_rows)?;
        self.scratch
            .tokens_u32
            .write_range(0, &u32_slice_to_le_bytes(&all_tokens))?;

        let mut sess_refs: Vec<&mut Qwen4Session> =
            lanes.iter_mut().map(|l| &mut *l.session).collect();
        self.execute_forward_graph_with(
            &mut sess_refs,
            &lane_specs,
            total_rows,
            None,
            &mut ple_tickets,
            false,
            true,
            false,
            None,
            &[],
            tail,
        )?;

        for (spec, sess) in lane_specs.iter().zip(sess_refs) {
            sess.spec_inflight_rows = spec.rows;
        }
        Ok(())
    }

    /// Execute a fused `1-sync` speculative round across `lanes`:
    ///
    /// 1. `pre_verify_encode` encodes drafting + GPU token selection into `gpu_tokens_u32`,
    /// 2. `ngram_hash_splitmix64_u32` hashes all PLE layers on GPU and compacts per-lane
    ///    tokens into contiguous `tokens_u32`,
    /// 3. `HostStepRunner` stages PLE cache slot indices (and raw `Q4G64` misses) via
    ///    `HostStepMode::Beside` overlapped with `embed_q4` + Layer 0 (or `HostStepMode::Inline`
    ///    if Layer 0 is itself a PLE layer),
    /// 4. `row_cache_gather_q4g64_f32` dequantizes exact `FP32` PLE rows on GPU,
    /// 5. Remaining decoder layers, `lm_head`, and `tail` execute inside the same submission,
    ///    ending in a single host `waitUntilCompleted` sync and `HostStepTicket::finish` check.
    ///
    /// Callers MUST finalize each lane with [`Self::finish_speculative_lane_with_tokens`]
    /// so `ple_state.token_context` advances unconditionally on both partial and full
    /// acceptance.
    pub fn forward_speculative_lanes_1sync_with<P, T>(
        &mut self,
        lanes: &mut [Qwen4Spec1SyncLane<'_>],
        gpu_tokens_u32: &Buffer,
        pre_verify_encode: P,
        tail: T,
    ) -> Result<(), Qwen4ModelError>
    where
        P: FnOnce(&Self, &Encoder<'_>) -> Result<(), GpuError>,
        T: FnOnce(&Encoder<'_>, &Buffer) -> Result<(), GpuError>,
    {
        self.forward_speculative_lanes_1sync_tree_with(
            lanes,
            gpu_tokens_u32,
            None,
            pre_verify_encode,
            tail,
        )
    }

    /// Execute a fused `1-sync` speculative round (linear chain when `gpu_tree` is
    /// `None`, or GPU-resident speculative tree when `gpu_tree` is `Some`).
    pub fn forward_speculative_lanes_1sync_tree_with<P, T>(
        &mut self,
        lanes: &mut [Qwen4Spec1SyncLane<'_>],
        gpu_tokens_u32: &Buffer,
        gpu_tree: Option<Qwen4GpuTreeBuffers<'_>>,
        pre_verify_encode: P,
        tail: T,
    ) -> Result<(), Qwen4ModelError>
    where
        P: FnOnce(&Self, &Encoder<'_>) -> Result<(), GpuError>,
        T: FnOnce(&Encoder<'_>, &Buffer) -> Result<(), GpuError>,
    {
        self.forward_speculative_lanes_1sync_tree_with_tail(
            lanes,
            gpu_tokens_u32,
            gpu_tree,
            pre_verify_encode,
            tail,
            |_| Ok(()),
        )
    }

    /// Like [`Self::forward_speculative_lanes_1sync_tree_with`], committing `CB1`
    /// asynchronously via [`Encoder::commit_async`] and invoking
    /// `after_commit_tail(self)` (e.g., to encode and commit `CB2` `draft_ahead`)
    /// **before** awaiting `CB1`'s completion ticket.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_speculative_lanes_1sync_tree_with_tail<P, T, A, R>(
        &mut self,
        lanes: &mut [Qwen4Spec1SyncLane<'_>],
        gpu_tokens_u32: &Buffer,
        gpu_tree: Option<Qwen4GpuTreeBuffers<'_>>,
        pre_verify_encode: P,
        tail: T,
        after_commit_tail: A,
    ) -> Result<R, Qwen4ModelError>
    where
        P: FnOnce(&Self, &Encoder<'_>) -> Result<(), GpuError>,
        T: FnOnce(&Encoder<'_>, &Buffer) -> Result<(), GpuError>,
        A: FnOnce(&Self) -> Result<R, GpuError>,
    {
        if lanes.is_empty() {
            return Err(Qwen4ModelError::InvalidShape {
                context: "Qwen4Model::forward_speculative_lanes_1sync_with",
                detail: "lanes must be non-empty".to_owned(),
            });
        }
        if !self.can_use_1sync_ple_gpu_gather() {
            return Err(Qwen4ModelError::InvalidSession(
                "1-sync speculative forward requires enabled HostStepRunner and uniform Q4G64 PLE tables"
                    .to_owned(),
            ));
        }

        let mut total_rows = 0usize;
        let mut max_new_len = 1usize;
        for (l_idx, lane) in lanes.iter().enumerate() {
            let w = lane.width;
            if w == 0 {
                return Err(Qwen4ModelError::InvalidShape {
                    context: "Qwen4Model::forward_speculative_lanes_1sync_with",
                    detail: format!("lane {l_idx} width must be non-zero"),
                });
            }
            if lane.session.spec_inflight_rows > 0 {
                return Err(Qwen4ModelError::InvalidSession(format!(
                    "lane {l_idx} already has {} unfinalized speculative rows",
                    lane.session.spec_inflight_rows
                )));
            }
            if lane.session.seq_len + w > lane.session.max_context {
                return Err(Qwen4ModelError::InvalidSession(format!(
                    "lane {l_idx} seq_len {} + {w} exceeds max_context {}",
                    lane.session.seq_len, lane.session.max_context
                )));
            }
            if lane.session.kv_format != self.options.kv_format {
                return Err(Qwen4ModelError::InvalidSession(format!(
                    "lane {l_idx} kv_format {} != model kv_format {}",
                    lane.session.kv_format.as_str(),
                    self.options.kv_format.as_str()
                )));
            }
            let tok_end_bytes = (lane.token_offset + w) * size_of::<u32>();
            if gpu_tokens_u32.len() < tok_end_bytes {
                return Err(Qwen4ModelError::InvalidShape {
                    context: "Qwen4Model::forward_speculative_lanes_1sync_with",
                    detail: format!(
                        "gpu_tokens_u32 holds {} bytes, need {tok_end_bytes}",
                        gpu_tokens_u32.len()
                    ),
                });
            }
            total_rows += w;
            max_new_len = max_new_len.max(lane.session.seq_len + w);
        }

        // Main-thread pre-growth strictly before CB0/CB1 binds ANY GPU buffers.
        self.ensure_scratch(total_rows, max_new_len, total_rows)?;
        self.ensure_ple_headroom(total_rows)?;
        for lane in lanes.iter_mut() {
            lane.session
                .ensure_capacity(lane.session.seq_len + lane.width)?;
            self.ensure_session_spec_buffers(lane.session, lane.width)?;
        }

        let mut lane_specs = Vec::with_capacity(lanes.len());
        let mut lane_token_offsets = Vec::with_capacity(lanes.len());
        let mut row_offset = 0usize;
        for (l_idx, lane) in lanes.iter_mut().enumerate() {
            let w = lane.width;
            let old_len = lane.session.seq_len;
            lane.session.invalidate_resident_chunks_from(old_len);
            let new_len = old_len + w;
            let (step_pos, tree_anc_masks) = if let Some(tree) = gpu_tree {
                lane.session.spec_step_positions.clear();
                (
                    None,
                    Some(LaneTreeMasks::GpuBuf {
                        buf: tree.anc_masks_u32.clone(),
                        offset: lane.token_offset,
                    }),
                )
            } else {
                let step_positions: Vec<[i32; 3]> = (0..w)
                    .map(|t| {
                        let p = (old_len + t) as i32;
                        [p, p, p]
                    })
                    .collect();
                lane.session
                    .positions_buf
                    .write_range(old_len * 12, &positions_to_le_bytes(&step_positions))?;
                let old_blocks = old_len / lane.session.compress_ratio;
                let new_blocks = new_len / lane.session.compress_ratio;
                if new_blocks > old_blocks {
                    let mut blk_pos = Vec::with_capacity(new_blocks - old_blocks);
                    for b in old_blocks..new_blocks {
                        let start_tok = b * lane.session.compress_ratio;
                        let p = if start_tok < old_len {
                            lane.session.positions[start_tok]
                        } else {
                            step_positions[start_tok - old_len]
                        };
                        blk_pos.push(p);
                    }
                    lane.session
                        .block_positions_buf
                        .write_range(old_blocks * 12, &positions_to_le_bytes(&blk_pos))?;
                }
                let step_pos = if w == 1 {
                    Some(step_positions[0])
                } else {
                    None
                };
                lane.session.spec_step_positions = step_positions;
                (step_pos, None)
            };
            lane_token_offsets.push(lane.token_offset);
            lane_specs.push(LaneRunSpec {
                lane_idx: l_idx,
                row_offset,
                rows: w,
                old_seq_len: old_len,
                step_pos,
                tree_anc_masks,
            });
            row_offset += w;
        }

        // Snapshot each PLE layer's `saved_token_context` and assemble GPU hash descriptors.
        let mut ple_layer_indices: Vec<usize> = Vec::new();
        let mut ple_hash_shapes: Vec<(usize, NgramHashShape, Vec<NgramHashLaneDesc>)> = Vec::new();
        for (layer_idx, layer) in self.layers.iter().enumerate() {
            let Some(ple_gpu) = layer.ple.as_ref() else {
                continue;
            };
            let pack_tokens = ple_layer_indices.is_empty();
            ple_layer_indices.push(layer_idx);
            let mut descs = Vec::with_capacity(lanes.len());
            for (l_idx, lane) in lanes.iter_mut().enumerate() {
                let ple_state = lane.session.ple_states[layer_idx].as_mut().ok_or_else(|| {
                    Qwen4ModelError::InvalidSession(format!(
                        "missing PLE state at layer {layer_idx}"
                    ))
                })?;
                let backup = ple_state.spec_backup.as_mut().ok_or_else(|| {
                    Qwen4ModelError::InvalidSession(format!(
                        "missing PLE speculative backup at layer {layer_idx}"
                    ))
                })?;
                backup
                    .saved_token_context
                    .copy_from_slice(&ple_state.token_context);
                backup.step_tokens.clear();
                descs.push(NgramHashLaneDesc::new(
                    lane_token_offsets[l_idx],
                    lane_specs[l_idx].row_offset,
                    lane_specs[l_idx].rows,
                    &ple_state.token_context,
                )?);
            }
            let shape = NgramHashShape {
                ngram_size: ple_gpu.hash_spec.ngram_size,
                heads_per_ngram: ple_gpu.hash_spec.heads_per_ngram,
                ngram_heads: ple_gpu.hash_spec.ngram_heads,
                eos_token_id: ple_gpu.hash_spec.eos_token_id,
                layer_multipliers: ple_gpu.hash_spec.layer_multipliers.clone(),
                head_vocab_sizes: ple_gpu.hash_spec.head_vocab_sizes.clone(),
                head_offsets: ple_gpu.hash_spec.head_offsets.clone(),
                use_tree_parents: gpu_tree.is_some(),
                pack_tokens,
            };
            ple_hash_shapes.push((layer_idx, shape, descs));
        }

        self.cancel_ple_chunk_readahead();
        let mut sess_refs: Vec<&mut Qwen4Session> =
            lanes.iter_mut().map(|l| &mut *l.session).collect();

        let device = Arc::clone(&self.device);
        let h = self.config.text.hidden_size;
        let hc_count = self.config.text.hc_count;
        let vocab_size = self.config.text.vocab_size;
        let rms_norm_eps = self.config.text.rms_norm_eps;
        let num_layers = self.layers.len();
        let prefer_w4a8 = self.options.activation_format.uses_w4a8_prefill();
        let use_hc_f16 = total_rows > 1;

        let encoder = device.encode()?;
        for sess in sess_refs.iter_mut() {
            sess.encode_pending_i8_gdn_restore(&encoder)?;
        }
        // Phase 0 (CB0): Compact previous-round non-contiguous tree state (including
        // external capture slots BEFORE drafter commit reads them), then draft + GPU
        // select/sample, then prepare GPU tree metadata & n-gram hashes.
        self.encode_pending_tree_compactions(&encoder, &mut sess_refs)?;
        self.encode_pending_ple_rewinds(&encoder, &mut sess_refs)?;
        pre_verify_encode(self, &encoder)?;

        if let Some(tree) = gpu_tree {
            let ple_k = self.config.text.ple_conv_kernel_size;
            let ple_dil = self.config.text.ngram_size;
            let ple_state_len = ple_k.saturating_sub(1) * ple_dil;
            for (l_idx, spec) in lane_specs.iter().enumerate() {
                let sess = &sess_refs[spec.lane_idx];
                let meta = sess.tree_meta.as_ref().ok_or_else(|| {
                    Qwen4ModelError::InvalidSession(format!(
                        "missing tree_meta on lane {l_idx} for 1-sync tree verify"
                    ))
                })?;
                encode_tree_verify_prep_gpu(
                    &encoder,
                    TreeVerifyPrepShape {
                        src_offset: lane_token_offsets[l_idx],
                        tokens: spec.rows,
                        old_seq_len: spec.old_seq_len,
                        ple_kernel_size: ple_k,
                        ple_dilation: ple_dil,
                        ple_state_len,
                    },
                    tree.parents_i32,
                    tree.depths_u32,
                    &meta.parents_buf,
                    sess.positions_buf.buffer(),
                    &meta.gdn_conv_idx_buf,
                    &meta.ple_conv_idx_buf,
                )?;
            }
        }

        if ple_hash_shapes.is_empty() {
            for (l_idx, spec) in lane_specs.iter().enumerate() {
                let src_v = device.buffer_view(
                    gpu_tokens_u32,
                    lane_token_offsets[l_idx] * size_of::<u32>(),
                    spec.rows * size_of::<u32>(),
                )?;
                let dst_v = device.buffer_view(
                    &self.scratch.tokens_u32,
                    spec.row_offset * size_of::<u32>(),
                    spec.rows * size_of::<u32>(),
                )?;
                encode_copy_f32(&encoder, &src_v, &dst_v, spec.rows)?;
            }
        } else {
            for (layer_idx, shape, descs) in &ple_hash_shapes {
                let out_rows_buf = self.scratch.ple_hashed_rows_buf[*layer_idx]
                    .as_ref()
                    .ok_or_else(|| {
                        Qwen4ModelError::InvalidSession(format!(
                            "missing ple_hashed_rows_buf at layer {layer_idx}"
                        ))
                    })?;
                encode_ngram_hash_splitmix64_u32(
                    &encoder,
                    shape,
                    descs,
                    gpu_tokens_u32,
                    gpu_tree.map(|t| t.parents_i32),
                    out_rows_buf,
                    shape.pack_tokens.then_some(&self.scratch.tokens_u32),
                )?;
            }
        }

        let mut hyper_in_b = false;
        let mut normed_ready = false;
        let mut norm_f16: Option<StagedAct> = None;
        let mut dense_qsa_topk_ready = false;
        let mut fused_gdn_conv_flip_layers: Vec<usize> = Vec::new();
        let mut host_step_ticket = None;
        let mut start_layer = 0usize;

        let encode_embed_and_expand = |enc: &Encoder<'_>,
                                       normed: &mut bool,
                                       norm_f16_slot: &mut Option<StagedAct>|
         -> Result<(), Qwen4ModelError> {
            encode_embed_gather(
                enc,
                total_rows,
                vocab_size,
                h,
                gpu_linear_as_embed(&self.embed_tokens),
                &self.scratch.tokens_u32,
                &self.scratch.embed_out,
            )?;
            if !self.layers.is_empty() && self.layers[0].ple.is_none() {
                let norm_f16_target = use_hc_f16
                    .then(|| {
                        self.layers[0].attn_hc.preferred_norm_f16_target(
                            total_rows,
                            &self.scratch.hc_scratch.linear_activation,
                            &self.scratch.hc_scratch.linear_row_sums,
                        )
                    })
                    .flatten();
                *norm_f16_slot = encode_hc_inject_and_rmsnorm(
                    enc,
                    total_rows,
                    hc_count,
                    h,
                    rms_norm_eps,
                    &self.scratch.hc_zeros,
                    &self.scratch.embed_out,
                    &self.scratch.hc_ones,
                    &self.layers[0].attn_hc.hc_norm_one_centered,
                    &self.scratch.hyper_a,
                    &self.scratch.hc_scratch.normed,
                    norm_f16_target,
                )?;
                *normed = true;
            } else {
                let expand_shape = HcGatedMixShape::new(total_rows, hc_count, h)?;
                encode_hc_inject_scale_add(
                    enc,
                    expand_shape,
                    &self.scratch.hc_zeros,
                    &self.scratch.embed_out,
                    &self.scratch.hc_ones,
                    &self.scratch.hyper_a,
                )?;
                *normed = false;
                *norm_f16_slot = None;
            }
            Ok(())
        };

        if !ple_layer_indices.is_empty() {
            // Prepare Send+Sync HostStep staging tasks covering ALL PLE layers in one round.
            let mut stage_tasks = Vec::with_capacity(ple_layer_indices.len());
            for &layer_idx in &ple_layer_indices {
                let ple_gpu = self.layers[layer_idx]
                    .ple
                    .as_ref()
                    .expect("checked PLE layer");
                let ngram_heads = ple_gpu.hash_spec.ngram_heads;
                let num_lookups = total_rows * ngram_heads;
                let hashed_buf = self.scratch.ple_hashed_rows_buf[layer_idx]
                    .as_ref()
                    .expect("checked ple_hashed_rows_buf");
                let slots_buf = self.scratch.ple_slot_ids_buf[layer_idx]
                    .as_ref()
                    .ok_or_else(|| {
                        Qwen4ModelError::InvalidSession(format!(
                            "missing ple_slot_ids_buf at layer {layer_idx}"
                        ))
                    })?;
                let hashed_view = HostBufferView::from_buffer(hashed_buf, 0, num_lookups * 8)?;
                let slots_view = HostBufferMutView::from_buffer(slots_buf, 0, num_lookups * 4)?;
                stage_tasks.push((
                    Arc::clone(&ple_gpu.row_cache),
                    hashed_view,
                    num_lookups,
                    ngram_heads,
                    slots_view,
                ));
            }

            let host_fn = move || -> Result<(), String> {
                for (cache_arc, hashed_view, num_lookups, ngram_heads, mut slots_view) in
                    stage_tasks
                {
                    let mut cache = cache_arc
                        .lock()
                        .unwrap_or_else(|poisoned| poisoned.into_inner());
                    cache
                        .stage_hashed_rows_into_gpu_slots(
                            &hashed_view,
                            num_lookups,
                            ngram_heads,
                            &mut slots_view,
                        )
                        .map_err(|e| e.to_string())?;
                }
                Ok(())
            };

            let layer0_has_ple = !self.layers.is_empty() && self.layers[0].ple.is_some();
            if layer0_has_ple || num_layers == 0 {
                // Layer 0 itself needs PLE embeddings -> HostStepMode::Inline before Layer 0.
                let ticket = encoder.host_step_inline(&self.host_step_runner, host_fn)?;
                host_step_ticket = Some(ticket);
                encode_embed_and_expand(&encoder, &mut normed_ready, &mut norm_f16)?;
            } else {
                // Standard Qwen4 layout (`ple_layer_ids = [1]`): HostStepMode::Beside
                // overlaps PLE slot staging + cold NVMe pread with `embed_q4` + Layer 0!
                let ((), ticket) = encoder.host_step_beside(
                    &self.host_step_runner,
                    host_fn,
                    |enc| -> Result<(), Qwen4ModelError> {
                        encode_embed_and_expand(enc, &mut normed_ready, &mut norm_f16)?;
                        self.encode_decoder_layer_body(
                            enc,
                            0,
                            &sess_refs,
                            &lane_specs,
                            total_rows,
                            prefer_w4a8,
                            use_hc_f16,
                            false,
                            false,
                            true,
                            &mut hyper_in_b,
                            &mut normed_ready,
                            &mut norm_f16,
                            &mut dense_qsa_topk_ready,
                            &[],
                            &mut fused_gdn_conv_flip_layers,
                        )?;
                        Ok(())
                    },
                )?;
                host_step_ticket = Some(ticket);
                start_layer = 1;
            }
        } else {
            encode_embed_and_expand(&encoder, &mut normed_ready, &mut norm_f16)?;
        }

        // Remaining decoder layers (with GPU raw Q4G64 gather at every PLE layer).
        for layer_idx in start_layer..num_layers {
            if let Some(ple_gpu) = self.layers[layer_idx].ple.as_ref() {
                let gpu_slab = ple_gpu.gpu_slab.as_ref().ok_or_else(|| {
                    Qwen4ModelError::InvalidSession(format!(
                        "missing PleGpuSlab at layer {layer_idx}"
                    ))
                })?;
                let slot_ids_buf = self.scratch.ple_slot_ids_buf[layer_idx]
                    .as_ref()
                    .ok_or_else(|| {
                        Qwen4ModelError::InvalidSession(format!(
                            "missing ple_slot_ids_buf at layer {layer_idx}"
                        ))
                    })?;
                let ple_emb_buf =
                    self.scratch.ple_emb_slots[layer_idx]
                        .as_ref()
                        .ok_or_else(|| {
                            Qwen4ModelError::InvalidSession(format!(
                                "missing ple_emb_slots at layer {layer_idx}"
                            ))
                        })?;
                let gather_shape = RowCacheGatherAffineG64Shape::new(
                    total_rows * ple_gpu.hash_spec.ngram_heads,
                    ple_gpu.hash_spec.ple_head_dim,
                    gpu_slab.allocated_slots(),
                    gpu_slab.format(),
                )?;
                encode_row_cache_gather_affine_g64_f32(
                    &encoder,
                    gather_shape,
                    slot_ids_buf,
                    gpu_slab.packed().ok_or_else(|| {
                        Qwen4ModelError::InvalidSession("unallocated PleGpuSlab packed".to_owned())
                    })?,
                    gpu_slab.meta().ok_or_else(|| {
                        Qwen4ModelError::InvalidSession("unallocated PleGpuSlab meta".to_owned())
                    })?,
                    ple_emb_buf,
                )?;
                self.encode_ple_residual_for_lanes(
                    &encoder,
                    layer_idx,
                    ple_gpu,
                    &sess_refs,
                    &lane_specs,
                    true,
                    &[],
                    &mut hyper_in_b,
                    &mut normed_ready,
                    &mut norm_f16,
                )?;
            }

            self.encode_decoder_layer_body(
                &encoder,
                layer_idx,
                &sess_refs,
                &lane_specs,
                total_rows,
                prefer_w4a8,
                use_hc_f16,
                false,
                false,
                true,
                &mut hyper_in_b,
                &mut normed_ready,
                &mut norm_f16,
                &mut dense_qsa_topk_ready,
                &[],
                &mut fused_gdn_conv_flip_layers,
            )?;

            if (total_rows < 32 && (layer_idx == 3 || layer_idx == 18))
                || (total_rows >= 32
                    && (layer_idx + 1).is_multiple_of(10)
                    && layer_idx + 1 < num_layers)
            {
                encoder.flush_command_buffer()?;
            }
        }

        // Final MixOnly HC mixer -> lm_head -> caller rejection/sampling tail.
        {
            let h_cur = if hyper_in_b {
                &self.scratch.hyper_b
            } else {
                &self.scratch.hyper_a
            };
            let mixed_f16_dst = if use_hc_f16 {
                Some((
                    &self.scratch.linear_activation,
                    &self.scratch.linear_row_sums,
                ))
            } else {
                None
            };
            let final_mixed_act = encode_hc_mix_with_options(
                &encoder,
                &self.hyper_connection_mixer,
                total_rows,
                h_cur,
                &self.scratch.mixed,
                None,
                &self.scratch.hc_scratch,
                normed_ready,
                norm_f16.take(),
                None,
                mixed_f16_dst,
            )?;
            if let Some(cap) = self
                .external_capture
                .as_ref()
                .filter(|c| c.enabled && total_rows <= c.max_rows)
            {
                let bytes = total_rows * h * size_of::<f32>();
                for (slot_idx, &cap_layer) in cap.layer_ids.iter().enumerate() {
                    if cap_layer + 1 == num_layers {
                        let src_view = device.buffer_view(&self.scratch.mixed, 0, bytes)?;
                        let dst_view = device.buffer_view(&cap.slots[slot_idx], 0, bytes)?;
                        encode_copy_f32(&encoder, &src_view, &dst_view, total_rows * h)?;
                    }
                }
            }
            self.encode_model_linear_staged(
                &encoder,
                total_rows,
                &self.lm_head,
                &self.scratch.mixed,
                &self.scratch.logits_out,
                prefer_w4a8,
                final_mixed_act,
            )?;
            tail(&encoder, &self.scratch.logits_out)?;
        }

        // Commit CB1 asynchronously, enqueue caller's tail command buffer (`CB2`
        // `draft_ahead`) onto the serial queue, then await ONLY CB1 while CB2
        // overlaps with CPU verification and SSE streaming.
        let cb1_ticket = encoder.commit_async()?;
        let tail_result = after_commit_tail(self);
        let cb1_wait = cb1_ticket.wait_idle();
        let host_step_result = host_step_ticket.map(|ticket| ticket.finish()).transpose();
        // A failed `CB1` device execution leaves GPU session buffers undefined and
        // invalidates the session (callers fail and recycle the lane); once `CB1`
        // completes cleanly, reconcile all CB1-coupled host state (`conv_slot`
        // ping-pong + `spec_inflight_rows`) atomically before propagating any
        // host-step or `CB2` tail error.
        cb1_wait?;
        for &layer_idx in &fused_gdn_conv_flip_layers {
            for spec in &lane_specs {
                if let LayerSessionState::Gdn(gdn) = &mut sess_refs[spec.lane_idx].layers[layer_idx]
                {
                    gdn.conv_slot ^= 1;
                }
            }
        }
        for (spec, sess) in lane_specs.iter().zip(sess_refs) {
            sess.spec_inflight_rows = spec.rows;
        }
        host_step_result?;
        let tail_value = tail_result?;
        Ok(tail_value)
    }

    /// Commit `accepted_tokens` (`len <= inflight_rows`) of a `1-sync` (or `2-sync`)
    /// speculative verification pass on `session`, advancing `ple_state.token_context`
    /// unconditionally from `saved_token_context` on both partial and full acceptance
    /// (`accepted_rows == inflight`) while preserving `conv1d` rollback on partial
    /// acceptance.
    pub fn finish_speculative_lane_with_tokens(
        &self,
        session: &mut Qwen4Session,
        accepted_tokens: &[u32],
    ) -> Result<(), Qwen4ModelError> {
        let inflight = session.spec_inflight_rows;
        if inflight == 0 {
            return Err(Qwen4ModelError::InvalidSession(
                "finish_speculative_lane_with_tokens called with no inflight speculative forward"
                    .to_owned(),
            ));
        }
        let accepted_rows = accepted_tokens.len();
        if accepted_rows > inflight {
            return Err(Qwen4ModelError::InvalidShape {
                context: "Qwen4Model::finish_speculative_lane_with_tokens",
                detail: format!("accepted_rows ({accepted_rows}) > inflight ({inflight})"),
            });
        }

        let old_len = session.seq_len;
        session.invalidate_resident_chunks_from(old_len);
        session
            .positions
            .extend_from_slice(&session.spec_step_positions[..accepted_rows]);
        session.seq_len += accepted_rows;
        let accepted_blocks = session.seq_len / session.compress_ratio;
        for layer in &mut session.layers {
            if let LayerSessionState::Qsa(qsa) = layer {
                qsa.indexer_complete_blocks = accepted_blocks;
            }
        }

        if accepted_rows > 0 {
            session.spec_gdn_active ^= 1;
            session.spec_gdn_pending_rows = accepted_rows;
        } else {
            session.spec_gdn_pending_rows = 0;
        }

        // Unconditionally advance `ple_state.token_context` from `saved_token_context`
        // across BOTH partial and full acceptance (`accepted_rows == inflight`).
        for (layer_idx, layer) in self.layers.iter().enumerate() {
            let Some(ple_gpu) = layer.ple.as_ref() else {
                continue;
            };
            let Some(ple_state) = session.ple_states[layer_idx].as_mut() else {
                continue;
            };
            let backup = ple_state.spec_backup.as_mut().ok_or_else(|| {
                Qwen4ModelError::InvalidSession(format!(
                    "missing PLE speculative backup at layer {layer_idx}"
                ))
            })?;
            ple_state
                .token_context
                .copy_from_slice(&backup.saved_token_context);
            if accepted_rows > 0 {
                let _ = ple_gpu
                    .hash_spec
                    .hash_tokens(accepted_tokens, &mut ple_state.token_context)?;
            }
            if accepted_rows < inflight && ple_state.conv_state_len > 0 {
                backup.pending_rewind_keep = Some(accepted_rows);
            }
        }

        session.spec_inflight_rows = 0;
        session.spec_step_positions.clear();
        Ok(())
    }

    /// Commit `accepted_rows` (`0..=inflight_rows`) of the most recent speculative
    /// verification pass on `session` and roll back any rejected trailing rows across
    /// GDN, QSA KV/indexer, and Layer-1 PLE states.
    pub fn finish_speculative_lane(
        &self,
        session: &mut Qwen4Session,
        accepted_rows: usize,
    ) -> Result<(), Qwen4ModelError> {
        let inflight = session.spec_inflight_rows;
        if inflight == 0 {
            return Err(Qwen4ModelError::InvalidSession(
                "finish_speculative_lane called with no inflight speculative forward".to_owned(),
            ));
        }
        if accepted_rows > inflight {
            return Err(Qwen4ModelError::InvalidShape {
                context: "Qwen4Model::finish_speculative_lane",
                detail: format!("accepted_rows ({accepted_rows}) > inflight ({inflight})"),
            });
        }

        let old_len = session.seq_len;
        session.invalidate_resident_chunks_from(old_len);
        session
            .positions
            .extend_from_slice(&session.spec_step_positions[..accepted_rows]);
        session.seq_len += accepted_rows;
        let accepted_blocks = session.seq_len / session.compress_ratio;
        for layer in &mut session.layers {
            if let LayerSessionState::Qsa(qsa) = layer {
                qsa.indexer_complete_blocks = accepted_blocks;
            }
        }

        if accepted_rows > 0 {
            session.spec_gdn_active ^= 1;
            session.spec_gdn_pending_rows = accepted_rows;
        } else {
            session.spec_gdn_pending_rows = 0;
        }

        if accepted_rows < inflight {
            for (layer_idx, layer) in self.layers.iter().enumerate() {
                let Some(ple_gpu) = layer.ple.as_ref() else {
                    continue;
                };
                let Some(ple_state) = session.ple_states[layer_idx].as_mut() else {
                    continue;
                };
                let backup = ple_state.spec_backup.as_mut().ok_or_else(|| {
                    Qwen4ModelError::InvalidSession(format!(
                        "missing PLE speculative backup at layer {layer_idx}"
                    ))
                })?;
                ple_state
                    .token_context
                    .copy_from_slice(&backup.saved_token_context);
                if accepted_rows > 0 {
                    let _ = ple_gpu.hash_spec.hash_tokens(
                        &backup.step_tokens[..accepted_rows],
                        &mut ple_state.token_context,
                    )?;
                }
                if ple_state.conv_state_len > 0 {
                    backup.pending_rewind_keep = Some(accepted_rows);
                }
            }
        }

        session.spec_inflight_rows = 0;
        session.spec_step_positions.clear();
        Ok(())
    }

    /// Commit the winning root-to-node path `accepted_nodes` (`len <= 16`, strictly
    /// increasing node indices) of a speculative tree verification pass on `session`.
    ///
    /// GPU compaction across GDN pending slots, QSA KV / indexer buffers, newly
    /// completed QSA block pooling, and Layer-1 PLE conv state is deferred cleanly
    /// to the top of the next forward / flush inside the same command buffer (zero
    /// extra GPU sync).
    pub fn finish_speculative_tree_lane(
        &self,
        session: &mut Qwen4Session,
        accepted_nodes: &[usize],
        accepted_tokens: &[u32],
    ) -> Result<(), Qwen4ModelError> {
        self.finish_speculative_tree_lane_with_depths(
            session,
            accepted_nodes,
            None,
            accepted_tokens,
            None,
        )
    }

    /// Finalize a speculative tree verification lane with explicit per-node depths
    /// (for `1-sync` GPU tree rounds where `spec_step_positions` was generated on GPU)
    /// and an optional `capture_row_offset` so non-contiguous accepted paths compact
    /// `external_capture` slots cleanly before the next round's drafter commit.
    pub fn finish_speculative_tree_lane_with_depths(
        &self,
        session: &mut Qwen4Session,
        accepted_nodes: &[usize],
        accepted_depths: Option<&[u32]>,
        accepted_tokens: &[u32],
        capture_row_offset: Option<usize>,
    ) -> Result<(), Qwen4ModelError> {
        let inflight = session.spec_inflight_rows;
        if inflight == 0 {
            return Err(Qwen4ModelError::InvalidSession(
                "finish_speculative_tree_lane called with no inflight speculative forward"
                    .to_owned(),
            ));
        }
        if accepted_nodes.len() != accepted_tokens.len() || accepted_nodes.len() > inflight {
            return Err(Qwen4ModelError::InvalidShape {
                context: "Qwen4Model::finish_speculative_tree_lane",
                detail: format!(
                    "accepted_nodes ({}) / accepted_tokens ({}) invalid for inflight ({inflight})",
                    accepted_nodes.len(),
                    accepted_tokens.len()
                ),
            });
        }
        let mut prev: Option<usize> = None;
        for &node in accepted_nodes {
            if node >= inflight || prev.is_some_and(|p| node <= p) {
                return Err(Qwen4ModelError::InvalidShape {
                    context: "Qwen4Model::finish_speculative_tree_lane",
                    detail: format!(
                        "accepted_nodes must be strictly increasing in 0..{inflight}, got {accepted_nodes:?}"
                    ),
                });
            }
            prev = Some(node);
        }

        let old_len = session.seq_len;
        let k = accepted_nodes.len();
        let new_len = old_len + k;
        session.invalidate_resident_chunks_from(old_len);

        let compacted_pos: Vec<[i32; 3]> = if let Some(depths) = accepted_depths {
            if depths.len() != k {
                return Err(Qwen4ModelError::InvalidShape {
                    context: "Qwen4Model::finish_speculative_tree_lane_with_depths",
                    detail: format!("accepted_depths ({}) != accepted_nodes ({k})", depths.len()),
                });
            }
            depths
                .iter()
                .map(|&d| {
                    let p = (old_len + d as usize) as i32;
                    [p, p, p]
                })
                .collect()
        } else {
            accepted_nodes
                .iter()
                .map(|&n| session.spec_step_positions[n])
                .collect()
        };
        if k > 0 {
            session
                .positions_buf
                .write_range(old_len * 12, &positions_to_le_bytes(&compacted_pos))?;
        }
        session.positions.extend_from_slice(&compacted_pos);
        session.seq_len = new_len;

        let old_blocks = old_len / session.compress_ratio;
        let new_blocks = new_len / session.compress_ratio;
        if new_blocks > old_blocks {
            let mut blk_pos = Vec::with_capacity(new_blocks - old_blocks);
            for b in old_blocks..new_blocks {
                blk_pos.push(session.positions[b * session.compress_ratio]);
            }
            session
                .block_positions_buf
                .write_range(old_blocks * 12, &positions_to_le_bytes(&blk_pos))?;
        }
        for layer in &mut session.layers {
            if let LayerSessionState::Qsa(qsa) = layer {
                qsa.indexer_complete_blocks = new_blocks;
            }
        }

        if k > 0 {
            session.spec_gdn_active ^= 1;
            session.spec_gdn_pending_rows = k;
        } else {
            session.spec_gdn_pending_rows = 0;
        }

        for (layer_idx, layer) in self.layers.iter().enumerate() {
            let Some(ple_gpu) = layer.ple.as_ref() else {
                continue;
            };
            let Some(ple_state) = session.ple_states[layer_idx].as_mut() else {
                continue;
            };
            let backup = ple_state.spec_backup.as_mut().ok_or_else(|| {
                Qwen4ModelError::InvalidSession(format!(
                    "missing PLE speculative backup at layer {layer_idx}"
                ))
            })?;
            ple_state
                .token_context
                .copy_from_slice(&backup.saved_token_context);
            if k > 0 {
                let _ = ple_gpu
                    .hash_spec
                    .hash_tokens(accepted_tokens, &mut ple_state.token_context)?;
            }
            backup.pending_rewind_keep = None;
        }

        if let Some(meta) = session.tree_meta.as_mut() {
            if k > 0 {
                let path_i32: Vec<i32> = accepted_nodes.iter().map(|&n| n as i32).collect();
                meta.compact_path_buf
                    .write_range(0, &i32_slice_to_le_bytes(&path_i32))?;
            }
        }
        session.pending_tree_compaction = Some(PendingTreeCompaction {
            old_len,
            new_len,
            path: accepted_nodes.to_vec(),
            capture_row_offset,
        });

        session.spec_inflight_rows = 0;
        session.spec_step_positions.clear();
        Ok(())
    }

    fn ensure_session_spec_buffers(
        &self,
        session: &mut Qwen4Session,
        needed_rows: usize,
    ) -> Result<(), Qwen4ModelError> {
        let cap_rows = needed_rows.max(16).next_power_of_two();
        let hv = self.config.text.linear_num_value_heads.max(1);
        for layer in &mut session.layers {
            if let LayerSessionState::Gdn(gdn) = layer {
                let needs_alloc = gdn
                    .pending
                    .as_ref()
                    .is_none_or(|p| p.cap_rows < needed_rows);
                if needs_alloc {
                    if session.spec_gdn_pending_rows > 0 {
                        return Err(Qwen4ModelError::InvalidSession(
                            "cannot resize GDN speculative buffers while pending rows > 0"
                                .to_owned(),
                        ));
                    }
                    let conv_bytes = cap_rows * gdn.conv_dim * size_of::<f32>();
                    let gate_bytes = cap_rows * hv * size_of::<f32>();
                    let slot_bytes = 2 * conv_bytes + 2 * gate_bytes;
                    let slab =
                        self.device
                            .buffer(gdn_deferred_slab_bytes(cap_rows, gdn.conv_dim, hv))?;
                    let qkv0 = self.device.buffer_view(&slab, 0, conv_bytes)?;
                    let conv0 = self.device.buffer_view(&slab, conv_bytes, conv_bytes)?;
                    let g0 = self.device.buffer_view(&slab, 2 * conv_bytes, gate_bytes)?;
                    let beta0 =
                        self.device
                            .buffer_view(&slab, 2 * conv_bytes + gate_bytes, gate_bytes)?;
                    let qkv1 = self.device.buffer_view(&slab, slot_bytes, conv_bytes)?;
                    let conv1 =
                        self.device
                            .buffer_view(&slab, slot_bytes + conv_bytes, conv_bytes)?;
                    let g1 =
                        self.device
                            .buffer_view(&slab, slot_bytes + 2 * conv_bytes, gate_bytes)?;
                    let beta1 = self.device.buffer_view(
                        &slab,
                        slot_bytes + 2 * conv_bytes + gate_bytes,
                        gate_bytes,
                    )?;
                    gdn.pending = Some(GdnDeferredBuffers {
                        cap_rows,
                        slab,
                        qkv: [qkv0, qkv1],
                        conv: [conv0, conv1],
                        g: [g0, g1],
                        beta: [beta0, beta1],
                    });
                }
            }
        }
        for ple in session.ple_states.iter_mut().flatten() {
            let needs_alloc = ple
                .spec_backup
                .as_ref()
                .is_none_or(|b| b.cap_rows < needed_rows);
            if needs_alloc {
                if ple
                    .spec_backup
                    .as_ref()
                    .is_some_and(|b| b.pending_rewind_keep.is_some())
                {
                    return Err(Qwen4ModelError::InvalidSession(
                        "cannot resize PLE speculative backup while rewind is pending".to_owned(),
                    ));
                }
                let state_bytes = (ple.conv_state_len * ple.channels).max(1) * size_of::<f32>();
                let staged_bytes = (cap_rows * ple.channels).max(1) * size_of::<f32>();
                ple.spec_backup = Some(PleSpecBackup {
                    cap_rows,
                    saved_token_context: vec![0; ple.token_context.len()],
                    step_tokens: Vec::with_capacity(cap_rows),
                    saved_conv_state: self.device.buffer(state_bytes)?,
                    staged_normed_conv: self.device.buffer(staged_bytes)?,
                    pending_rewind_keep: None,
                });
            }
        }
        if session.tree_meta.is_none() {
            session.tree_meta = Some(SessionTreeMetaBuffers {
                parents_buf: self.device.buffer(16 * size_of::<i32>())?,
                gdn_conv_idx_buf: self.device.buffer(16 * 4 * size_of::<i32>())?,
                ple_conv_idx_buf: self.device.buffer(16 * 8 * size_of::<i32>())?,
                compact_path_buf: self.device.buffer(16 * size_of::<i32>())?,
            });
        }
        Ok(())
    }

    fn encode_pending_tree_compactions(
        &self,
        enc: &Encoder<'_>,
        sessions: &mut [&mut Qwen4Session],
    ) -> Result<(), Qwen4ModelError> {
        let text = &self.config.text;
        let conv_dim = text.gdn_conv_dim();
        let hv = text.linear_num_value_heads;
        let idx_hd = text.indexer_head_dim;
        let compress_ratio = text.indexer_compress_ratio;
        let idx_cfg = QsaIndexerConfig::from_text_config(text)?;

        let mut pending_jobs: Vec<(usize, PendingTreeCompaction)> = Vec::new();
        for (sess_idx, sess) in sessions.iter_mut().enumerate() {
            if let Some(comp) = sess.pending_tree_compaction.take() {
                pending_jobs.push((sess_idx, comp));
            }
        }
        if pending_jobs.is_empty() {
            return Ok(());
        }

        let can_batch_phase0 = self
            .device
            .max_threads_per_threadgroup(CAPTURE_COMPACT_TREE_ROWS_BATCHED8_KERNEL)
            .is_some()
            && self
                .device
                .max_threads_per_threadgroup(GDN_COMPACT_TREE_PENDING_BATCHED30_KERNEL)
                .is_some()
            && self
                .device
                .max_threads_per_threadgroup(QSA_COMPACT_TREE_KV_BATCHED10_KERNEL)
                .is_some()
            && pending_jobs.iter().all(|(_, comp)| comp.path.len() <= 16);

        if can_batch_phase0 {
            // Phase 0A: Batch all in-place capture, 30-layer GDN slab, and 10-layer QSA KV
            // tree compactions across active lanes inside one concurrent dispatch block.
            for job_chunk in pending_jobs.chunks(8) {
                let mut move_paths: Vec<&[usize]> = Vec::new();
                let mut job_path_idx: Vec<Option<usize>> = Vec::with_capacity(job_chunk.len());
                for (_, comp) in job_chunk {
                    let k = comp.path.len();
                    let needs_move = comp.path.iter().enumerate().any(|(i, &n)| n != i);
                    if k > 0 && needs_move {
                        let pi = move_paths.len();
                        move_paths.push(&comp.path);
                        job_path_idx.push(Some(pi));
                    } else {
                        job_path_idx.push(None);
                    }
                }
                if !move_paths.is_empty() {
                    let h = text.hidden_size;
                    let mut cap_lanes: Vec<CaptureCompactTreeLane<'_>> = Vec::new();
                    let mut gdn_slabs: Vec<GdnCompactTreeSlabArg<'_>> = Vec::new();
                    let mut qsa_entries: Vec<QsaCompactTreeKvLayerArg<'_>> = Vec::new();

                    for (ji, &(sess_idx, ref comp)) in job_chunk.iter().enumerate() {
                        let Some(path_idx) = job_path_idx[ji] else {
                            continue;
                        };
                        let sess = &sessions[sess_idx];
                        if let (Some(cap_off), Some(cap)) =
                            (comp.capture_row_offset, self.external_capture.as_ref())
                        {
                            let max_node = comp.path.iter().copied().max().unwrap_or(0);
                            if cap_off + max_node < cap.max_rows {
                                cap_lanes.push(CaptureCompactTreeLane {
                                    row_offset: cap_off,
                                    path: &comp.path,
                                });
                            }
                        }
                        let cur_slot = sess.spec_gdn_active;
                        let idx_row_bytes = idx_hd * sess.indexer_format.elem_bytes();
                        for (layer_idx, layer) in self.layers.iter().enumerate() {
                            match (&layer.attn, &sess.layers[layer_idx]) {
                                (
                                    LayerAttnGpuWeights::Gdn(_),
                                    LayerSessionState::Gdn(gdn_state),
                                ) => {
                                    let pending = gdn_state.pending.as_ref().ok_or_else(|| {
                                        Qwen4ModelError::InvalidSession(format!(
                                            "missing GDN pending buffers at layer {layer_idx}"
                                        ))
                                    })?;
                                    gdn_slabs.push(GdnCompactTreeSlabArg {
                                        slab: &pending.slab,
                                        cap_rows: pending.cap_rows,
                                        cur_slot,
                                        path_idx,
                                    });
                                }
                                (
                                    LayerAttnGpuWeights::Qsa(_),
                                    LayerSessionState::Qsa(qsa_state),
                                ) => {
                                    qsa_entries.push(QsaCompactTreeKvLayerArg {
                                        old_len: comp.old_len,
                                        kv_row_bytes: qsa_state.kv_row_bytes,
                                        idx_row_bytes,
                                        path_idx,
                                        k_cache: qsa_state.k_cache.buffer(),
                                        v_cache: qsa_state.v_cache.buffer(),
                                        idx_raw_keys: qsa_state.indexer_raw_keys.buffer(),
                                    });
                                }
                                _ => {}
                            }
                        }
                    }

                    enc.with_concurrent(|| -> Result<(), GpuError> {
                        if !cap_lanes.is_empty() {
                            if let Some(cap) = self.external_capture.as_ref() {
                                let slot_refs: Vec<&Buffer> = cap.slots.iter().collect();
                                for slot_chunk in slot_refs.chunks(8) {
                                    encode_capture_compact_tree_rows_batched8(
                                        enc, h, slot_chunk, &cap_lanes,
                                    )?;
                                }
                            }
                        }
                        for slab_chunk in gdn_slabs.chunks(MAX_GDN_COMPACT_BATCHED_SLABS) {
                            encode_gdn_compact_tree_pending_batched30(
                                enc,
                                conv_dim,
                                hv,
                                slab_chunk,
                                &move_paths,
                            )?;
                        }
                        for qsa_chunk in qsa_entries.chunks(MAX_QSA_COMPACT_BATCHED_LAYERS) {
                            encode_qsa_compact_tree_kv_batched10(enc, qsa_chunk, &move_paths)?;
                        }
                        Ok(())
                    })?;
                }
            }

            // Phase 0B: Pool newly completed QSA blocks (BF16 pooling writes disjoint per-layer
            // buffers with zero shared scratch so all active layers/lanes run concurrently).
            let mut has_bf16_pool = false;
            let mut has_fp32_pool = false;
            for &(sess_idx, ref comp) in &pending_jobs {
                let k = comp.path.len();
                let old_blocks = comp.old_len / compress_ratio;
                let new_blocks = comp.new_len / compress_ratio;
                if k > 0 && new_blocks > old_blocks {
                    match sessions[sess_idx].indexer_format {
                        QsaIndexerFormat::Bf16 => has_bf16_pool = true,
                        QsaIndexerFormat::Fp32 => has_fp32_pool = true,
                    }
                }
            }
            if has_bf16_pool {
                enc.with_concurrent(|| -> Result<(), GpuError> {
                    for &(sess_idx, ref comp) in &pending_jobs {
                        let k = comp.path.len();
                        let old_blocks = comp.old_len / compress_ratio;
                        let new_blocks = comp.new_len / compress_ratio;
                        if k == 0 || new_blocks <= old_blocks {
                            continue;
                        }
                        let sess = &sessions[sess_idx];
                        let max_blocks = sess.max_context.div_ceil(compress_ratio).max(1);
                        for (layer_idx, layer) in self.layers.iter().enumerate() {
                            let LayerAttnGpuWeights::Qsa(qsa) = &layer.attn else {
                                continue;
                            };
                            let LayerSessionState::Qsa(qsa_state) = &sess.layers[layer_idx] else {
                                continue;
                            };
                            if qsa_state.indexer_format != QsaIndexerFormat::Bf16 {
                                continue;
                            }
                            let raw_bf16 = RawBf16Act::unpadded(
                                qsa_state.indexer_raw_keys.buffer().clone(),
                                sess.max_context,
                                idx_hd,
                            )?;
                            let pooled_bf16 = RawBf16Act::unpadded(
                                qsa_state.indexer_pooled_keys.buffer().clone(),
                                max_blocks,
                                idx_hd,
                            )?;
                            encode_qsa_pool_blocks_bf16_gpu(
                                enc,
                                &idx_cfg,
                                new_blocks - old_blocks,
                                old_blocks * compress_ratio,
                                old_blocks,
                                &raw_bf16,
                                &qsa.index_k_norm_one_centered,
                                sess.block_positions_buf.buffer(),
                                &self.mrope_selector,
                                &pooled_bf16,
                            )
                            .map_err(|e| GpuError::Encode(e.to_string()))?;
                        }
                    }
                    Ok(())
                })?;
            }
            if has_fp32_pool {
                for &(sess_idx, ref comp) in &pending_jobs {
                    let k = comp.path.len();
                    let old_blocks = comp.old_len / compress_ratio;
                    let new_blocks = comp.new_len / compress_ratio;
                    if k == 0 || new_blocks <= old_blocks {
                        continue;
                    }
                    let sess = &sessions[sess_idx];
                    let max_blocks = sess.max_context.div_ceil(compress_ratio).max(1);
                    for (layer_idx, layer) in self.layers.iter().enumerate() {
                        let LayerAttnGpuWeights::Qsa(qsa) = &layer.attn else {
                            continue;
                        };
                        let LayerSessionState::Qsa(qsa_state) = &sess.layers[layer_idx] else {
                            continue;
                        };
                        if qsa_state.indexer_format != QsaIndexerFormat::Fp32 {
                            continue;
                        }
                        encode_qsa_pool_blocks_gpu(
                            enc,
                            &idx_cfg,
                            new_blocks - old_blocks,
                            old_blocks * compress_ratio,
                            old_blocks,
                            max_blocks,
                            qsa_state.indexer_raw_keys.buffer(),
                            &qsa.index_k_norm_one_centered,
                            sess.block_positions_buf.buffer(),
                            &self.mrope_selector,
                            &self.scratch.qsa_cache.qsa_idx_pool_raw,
                            &self.scratch.qsa_cache.qsa_idx_pool_norm,
                            qsa_state.indexer_pooled_keys.buffer(),
                        )?;
                    }
                }
            }

            // Phase 0C: Advance Layer-1 PLE `conv_state` with `[saved_conv_state, staged_normed_conv[path]]`.
            for &(sess_idx, ref comp) in &pending_jobs {
                let k = comp.path.len();
                let sess = &mut sessions[sess_idx];
                for ple in sess.ple_states.iter_mut().flatten() {
                    let state_len = ple.conv_state_len;
                    let channels = ple.channels;
                    let Some(backup) = ple.spec_backup.as_ref() else {
                        continue;
                    };
                    if state_len == 0 || channels == 0 || k == 0 {
                        continue;
                    }
                    let row_bytes = channels * size_of::<f32>();
                    if k >= state_len {
                        for (dst_idx, &node) in comp.path[k - state_len..].iter().enumerate() {
                            let src = self.device.buffer_view(
                                &backup.staged_normed_conv,
                                node * row_bytes,
                                row_bytes,
                            )?;
                            let dst = self.device.buffer_view(
                                &ple.conv_state,
                                dst_idx * row_bytes,
                                row_bytes,
                            )?;
                            encode_copy_f32(enc, &src, &dst, channels)?;
                        }
                    } else {
                        let tail_old = state_len - k;
                        let src_old = self.device.buffer_view(
                            &backup.saved_conv_state,
                            k * row_bytes,
                            tail_old * row_bytes,
                        )?;
                        let dst_old =
                            self.device
                                .buffer_view(&ple.conv_state, 0, tail_old * row_bytes)?;
                        encode_copy_f32(enc, &src_old, &dst_old, tail_old * channels)?;
                        for (i, &node) in comp.path.iter().enumerate() {
                            let src = self.device.buffer_view(
                                &backup.staged_normed_conv,
                                node * row_bytes,
                                row_bytes,
                            )?;
                            let dst = self.device.buffer_view(
                                &ple.conv_state,
                                (tail_old + i) * row_bytes,
                                row_bytes,
                            )?;
                            encode_copy_f32(enc, &src, &dst, channels)?;
                        }
                    }
                }
            }
            return Ok(());
        }

        for (sess_idx, comp) in pending_jobs {
            let sess = &mut sessions[sess_idx];
            let k = comp.path.len();
            let needs_move = comp.path.iter().enumerate().any(|(i, &n)| n != i);
            let old_blocks = comp.old_len / compress_ratio;
            let new_blocks = comp.new_len / compress_ratio;
            let max_blocks = sess.max_context.div_ceil(compress_ratio).max(1);

            if k > 0 && needs_move {
                let path_buf = &sess
                    .tree_meta
                    .as_ref()
                    .ok_or_else(|| {
                        Qwen4ModelError::InvalidSession(
                            "missing tree_meta during tree compaction".to_owned(),
                        )
                    })?
                    .compact_path_buf;
                if let (Some(cap_off), Some(cap)) =
                    (comp.capture_row_offset, self.external_capture.as_ref())
                {
                    let h = text.hidden_size;
                    let row_bytes = h * size_of::<f32>();
                    let max_node = comp.path.iter().copied().max().unwrap_or(0);
                    if cap_off + max_node < cap.max_rows
                        && self.scratch.embed_out.len() >= k * row_bytes
                    {
                        let src_rows = max_node + 1;
                        let dst_bytes = k * row_bytes;
                        let tmp_view =
                            self.device
                                .buffer_view(&self.scratch.embed_out, 0, dst_bytes)?;
                        for slot in &cap.slots {
                            let src_view = self.device.buffer_view(
                                slot,
                                cap_off * row_bytes,
                                src_rows * row_bytes,
                            )?;
                            let dst_view =
                                self.device
                                    .buffer_view(slot, cap_off * row_bytes, dst_bytes)?;
                            encode_gdn_gather_rows_f32(enc, &src_view, &tmp_view, path_buf, k, h)?;
                            encode_copy_f32(enc, &tmp_view, &dst_view, k * h)?;
                        }
                    }
                }
                let cur_slot = sess.spec_gdn_active;
                for (layer_idx, layer) in self.layers.iter().enumerate() {
                    if let LayerAttnGpuWeights::Gdn(_) = &layer.attn {
                        if let LayerSessionState::Gdn(gdn_state) = &sess.layers[layer_idx] {
                            let pending = gdn_state.pending.as_ref().ok_or_else(|| {
                                Qwen4ModelError::InvalidSession(format!(
                                    "missing GDN pending buffers at layer {layer_idx}"
                                ))
                            })?;
                            encode_gdn_compact_tree_pending(
                                enc,
                                &pending.qkv[cur_slot],
                                &pending.qkv[cur_slot],
                                &pending.conv[cur_slot],
                                &pending.conv[cur_slot],
                                &pending.g[cur_slot],
                                &pending.g[cur_slot],
                                &pending.beta[cur_slot],
                                &pending.beta[cur_slot],
                                path_buf,
                                k,
                                conv_dim,
                                hv,
                            )?;
                        }
                    }
                }
            }

            if k > 0 && (needs_move || new_blocks > old_blocks) {
                let idx_row_bytes = idx_hd * sess.indexer_format.elem_bytes();
                for (layer_idx, layer) in self.layers.iter().enumerate() {
                    let LayerAttnGpuWeights::Qsa(qsa) = &layer.attn else {
                        continue;
                    };
                    let LayerSessionState::Qsa(qsa_state) = &sess.layers[layer_idx] else {
                        continue;
                    };
                    if needs_move {
                        encode_qsa_compact_tree_kv(
                            enc,
                            comp.old_len,
                            &comp.path,
                            qsa_state.kv_row_bytes,
                            idx_row_bytes,
                            qsa_state.k_cache.buffer(),
                            qsa_state.v_cache.buffer(),
                            qsa_state.indexer_raw_keys.buffer(),
                        )?;
                    }
                    if new_blocks > old_blocks {
                        match qsa_state.indexer_format {
                            QsaIndexerFormat::Bf16 => {
                                let raw_bf16 = RawBf16Act::unpadded(
                                    qsa_state.indexer_raw_keys.buffer().clone(),
                                    sess.max_context,
                                    idx_hd,
                                )?;
                                let pooled_bf16 = RawBf16Act::unpadded(
                                    qsa_state.indexer_pooled_keys.buffer().clone(),
                                    max_blocks,
                                    idx_hd,
                                )?;
                                encode_qsa_pool_blocks_bf16_gpu(
                                    enc,
                                    &idx_cfg,
                                    new_blocks - old_blocks,
                                    old_blocks * compress_ratio,
                                    old_blocks,
                                    &raw_bf16,
                                    &qsa.index_k_norm_one_centered,
                                    sess.block_positions_buf.buffer(),
                                    &self.mrope_selector,
                                    &pooled_bf16,
                                )?;
                            }
                            QsaIndexerFormat::Fp32 => {
                                encode_qsa_pool_blocks_gpu(
                                    enc,
                                    &idx_cfg,
                                    new_blocks - old_blocks,
                                    old_blocks * compress_ratio,
                                    old_blocks,
                                    max_blocks,
                                    qsa_state.indexer_raw_keys.buffer(),
                                    &qsa.index_k_norm_one_centered,
                                    sess.block_positions_buf.buffer(),
                                    &self.mrope_selector,
                                    &self.scratch.qsa_cache.qsa_idx_pool_raw,
                                    &self.scratch.qsa_cache.qsa_idx_pool_norm,
                                    qsa_state.indexer_pooled_keys.buffer(),
                                )?;
                            }
                        }
                    }
                }
            }

            // Advance Layer-1 PLE `conv_state` with `[saved_conv_state, staged_normed_conv[path]]`.
            for ple in sess.ple_states.iter_mut().flatten() {
                let state_len = ple.conv_state_len;
                let channels = ple.channels;
                let Some(backup) = ple.spec_backup.as_ref() else {
                    continue;
                };
                if state_len == 0 || channels == 0 || k == 0 {
                    continue;
                }
                let row_bytes = channels * size_of::<f32>();
                if k >= state_len {
                    for (dst_idx, &node) in comp.path[k - state_len..].iter().enumerate() {
                        let src = self.device.buffer_view(
                            &backup.staged_normed_conv,
                            node * row_bytes,
                            row_bytes,
                        )?;
                        let dst = self.device.buffer_view(
                            &ple.conv_state,
                            dst_idx * row_bytes,
                            row_bytes,
                        )?;
                        encode_copy_f32(enc, &src, &dst, channels)?;
                    }
                } else {
                    let tail_old = state_len - k;
                    let src_old = self.device.buffer_view(
                        &backup.saved_conv_state,
                        k * row_bytes,
                        tail_old * row_bytes,
                    )?;
                    let dst_old =
                        self.device
                            .buffer_view(&ple.conv_state, 0, tail_old * row_bytes)?;
                    encode_copy_f32(enc, &src_old, &dst_old, tail_old * channels)?;
                    for (i, &node) in comp.path.iter().enumerate() {
                        let src = self.device.buffer_view(
                            &backup.staged_normed_conv,
                            node * row_bytes,
                            row_bytes,
                        )?;
                        let dst = self.device.buffer_view(
                            &ple.conv_state,
                            (tail_old + i) * row_bytes,
                            row_bytes,
                        )?;
                        encode_copy_f32(enc, &src, &dst, channels)?;
                    }
                }
            }
        }
        Ok(())
    }

    fn encode_pending_ple_rewinds(
        &self,
        enc: &Encoder<'_>,
        sessions: &mut [&mut Qwen4Session],
    ) -> Result<(), Qwen4ModelError> {
        for sess in sessions.iter_mut() {
            for ple in sess.ple_states.iter_mut().flatten() {
                let state_len = ple.conv_state_len;
                let channels = ple.channels;
                let Some(backup) = ple.spec_backup.as_mut() else {
                    continue;
                };
                let Some(keep) = backup.pending_rewind_keep.take() else {
                    continue;
                };
                if state_len == 0 || channels == 0 {
                    continue;
                }
                let row_bytes = channels * size_of::<f32>();
                if keep == 0 {
                    encode_copy_f32(
                        enc,
                        &backup.saved_conv_state,
                        &ple.conv_state,
                        state_len * channels,
                    )?;
                } else if keep >= state_len {
                    let src = self.device.buffer_view(
                        &backup.staged_normed_conv,
                        (keep - state_len) * row_bytes,
                        state_len * row_bytes,
                    )?;
                    encode_copy_f32(enc, &src, &ple.conv_state, state_len * channels)?;
                } else {
                    let tail_old = state_len - keep;
                    let src_old = self.device.buffer_view(
                        &backup.saved_conv_state,
                        keep * row_bytes,
                        tail_old * row_bytes,
                    )?;
                    let dst_old =
                        self.device
                            .buffer_view(&ple.conv_state, 0, tail_old * row_bytes)?;
                    encode_copy_f32(enc, &src_old, &dst_old, tail_old * channels)?;

                    let src_new =
                        self.device
                            .buffer_view(&backup.staged_normed_conv, 0, keep * row_bytes)?;
                    let dst_new = self.device.buffer_view(
                        &ple.conv_state,
                        tail_old * row_bytes,
                        keep * row_bytes,
                    )?;
                    encode_copy_f32(enc, &src_new, &dst_new, keep * channels)?;
                }
            }
        }
        Ok(())
    }

    fn forward_single(
        &mut self,
        session: &mut Qwen4Session,
        input_ids: &[u32],
        positions: Option<&[[i32; 3]]>,
        vision: Option<VisionInjection<'_>>,
        last_only: bool,
    ) -> Result<Vec<f32>, Qwen4ModelError> {
        let out_rows = if last_only { 1 } else { input_ids.len() };
        self.forward_single_with(session, input_ids, positions, vision, last_only, |_, _| {
            Ok(())
        })?;
        Ok(read_buffer_f32(
            &self.scratch.logits_out,
            out_rows * self.config.text.vocab_size,
        )?)
    }

    fn forward_single_with<F>(
        &mut self,
        session: &mut Qwen4Session,
        input_ids: &[u32],
        positions: Option<&[[i32; 3]]>,
        vision: Option<VisionInjection<'_>>,
        last_only: bool,
        tail: F,
    ) -> Result<(), Qwen4ModelError>
    where
        F: FnOnce(&Encoder<'_>, &Buffer) -> Result<(), GpuError>,
    {
        self.forward_single_with_options(
            session, input_ids, positions, vision, last_only, false, None, tail,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_single_with_options<F>(
        &mut self,
        session: &mut Qwen4Session,
        input_ids: &[u32],
        positions: Option<&[[i32; 3]]>,
        vision: Option<VisionInjection<'_>>,
        last_only: bool,
        skip_lm_head: bool,
        state_capture: Option<&Qwen4GpuStateCapture>,
        tail: F,
    ) -> Result<(), Qwen4ModelError>
    where
        F: FnOnce(&Encoder<'_>, &Buffer) -> Result<(), GpuError>,
    {
        let single_ckpt = state_capture.map(|capture| {
            [Qwen4InLoopCheckpoint {
                row_end: input_ids.len(),
                capture,
            }]
        });
        let ckpt_slice = single_ckpt.as_ref().map_or(&[][..], |a| &a[..]);
        self.forward_single_with_checkpoints_options(
            session,
            input_ids,
            positions,
            vision.map(Qwen4VisionInput::Host),
            last_only,
            skip_lm_head,
            None,
            ckpt_slice,
            tail,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_single_with_checkpoints_options<F>(
        &mut self,
        session: &mut Qwen4Session,
        input_ids: &[u32],
        positions: Option<&[[i32; 3]]>,
        vision: Option<Qwen4VisionInput<'_>>,
        last_only: bool,
        skip_lm_head: bool,
        post_hc_dst: Option<&Buffer>,
        checkpoints: &[Qwen4InLoopCheckpoint<'_>],
        tail: F,
    ) -> Result<(), Qwen4ModelError>
    where
        F: FnOnce(&Encoder<'_>, &Buffer) -> Result<(), GpuError>,
    {
        let tokens = input_ids.len();
        if tokens == 0 {
            return Err(Qwen4ModelError::InvalidShape {
                context: "Qwen4Model::forward_single",
                detail: "input_ids must be non-empty".to_owned(),
            });
        }
        if session.spec_inflight_rows > 0 {
            return Err(Qwen4ModelError::InvalidSession(format!(
                "session has {} unfinalized speculative rows",
                session.spec_inflight_rows
            )));
        }
        self.flush_speculative_state(session)?;
        let text = &self.config.text;
        for (idx, &tok) in input_ids.iter().enumerate() {
            if (tok as usize) >= text.vocab_size {
                return Err(Qwen4ModelError::InvalidShape {
                    context: "Qwen4Model::forward_single",
                    detail: format!("input_ids[{idx}] = {tok} >= vocab_size {}", text.vocab_size),
                });
            }
        }
        if session.seq_len + tokens > session.max_context {
            return Err(Qwen4ModelError::InvalidSession(format!(
                "seq_len {} + {tokens} exceeds max_context {}",
                session.seq_len, session.max_context
            )));
        }
        if session.kv_format != self.options.kv_format {
            return Err(Qwen4ModelError::InvalidSession(format!(
                "session kv_format {} != model kv_format {}",
                session.kv_format.as_str(),
                self.options.kv_format.as_str()
            )));
        }
        let step_positions: Vec<[i32; 3]> = match positions {
            Some(p) => {
                if p.len() != tokens {
                    return Err(Qwen4ModelError::InvalidShape {
                        context: "Qwen4Model::forward_single.positions",
                        detail: format!("expected {tokens} positions, got {}", p.len()),
                    });
                }
                p.to_vec()
            }
            None => (0..tokens)
                .map(|t| {
                    let p = (session.seq_len + t) as i32;
                    [p, p, p]
                })
                .collect(),
        };
        if let Some(vis) = vision {
            match vis {
                Qwen4VisionInput::Host(inj) => {
                    if inj.embeddings.len() != inj.token_indices.len() * text.hidden_size {
                        return Err(Qwen4ModelError::InvalidShape {
                            context: "Qwen4Model::forward_single.vision",
                            detail: format!(
                                "expected {} vision elements for {} indices, got {}",
                                inj.token_indices.len() * text.hidden_size,
                                inj.token_indices.len(),
                                inj.embeddings.len()
                            ),
                        });
                    }
                    for &tok_idx in inj.token_indices {
                        if tok_idx >= tokens {
                            return Err(Qwen4ModelError::InvalidShape {
                                context: "Qwen4Model::forward_single.vision",
                                detail: format!("vision token index {tok_idx} >= tokens {tokens}"),
                            });
                        }
                    }
                }
                Qwen4VisionInput::GpuSpans(spans) => {
                    let row_bytes =
                        text.hidden_size
                            .checked_mul(size_of::<f32>())
                            .ok_or_else(|| Qwen4ModelError::InvalidShape {
                                context: "Qwen4Model::forward_single.vision",
                                detail: "hidden_size * size_of::<f32>() overflow".to_owned(),
                            })?;
                    let mut prev_dst_end = 0usize;
                    for (span_idx, span) in spans.iter().enumerate() {
                        if span.rows == 0 {
                            return Err(Qwen4ModelError::InvalidShape {
                                context: "Qwen4Model::forward_single.vision",
                                detail: format!("vision span[{span_idx}] rows must be >= 1"),
                            });
                        }
                        if span.dst_token_offset < prev_dst_end {
                            return Err(Qwen4ModelError::InvalidShape {
                                context: "Qwen4Model::forward_single.vision",
                                detail: format!(
                                    "vision span[{span_idx}] dst_token_offset {} overlaps or is out of order with previous end {prev_dst_end}",
                                    span.dst_token_offset
                                ),
                            });
                        }
                        let dst_end =
                            span.dst_token_offset
                                .checked_add(span.rows)
                                .ok_or_else(|| Qwen4ModelError::InvalidShape {
                                    context: "Qwen4Model::forward_single.vision",
                                    detail: format!(
                                        "vision span[{span_idx}] dst_token_offset + rows overflow"
                                    ),
                                })?;
                        if dst_end > tokens {
                            return Err(Qwen4ModelError::InvalidShape {
                                context: "Qwen4Model::forward_single.vision",
                                detail: format!(
                                    "vision span[{span_idx}] dst range {}..{dst_end} exceeds tokens {tokens}",
                                    span.dst_token_offset
                                ),
                            });
                        }
                        let feat_end_rows = span
                            .feature_row_offset
                            .checked_add(span.rows)
                            .ok_or_else(|| Qwen4ModelError::InvalidShape {
                                context: "Qwen4Model::forward_single.vision",
                                detail: format!(
                                    "vision span[{span_idx}] feature_row_offset + rows overflow"
                                ),
                            })?;
                        let feat_end_bytes =
                            feat_end_rows.checked_mul(row_bytes).ok_or_else(|| {
                                Qwen4ModelError::InvalidShape {
                                    context: "Qwen4Model::forward_single.vision",
                                    detail: format!(
                                        "vision span[{span_idx}] feature byte end overflow"
                                    ),
                                }
                            })?;
                        if feat_end_bytes > span.features.len() {
                            return Err(Qwen4ModelError::InvalidShape {
                                context: "Qwen4Model::forward_single.vision",
                                detail: format!(
                                    "vision span[{span_idx}] needs {feat_end_bytes} bytes in features buffer (len {})",
                                    span.features.len()
                                ),
                            });
                        }
                        prev_dst_end = dst_end;
                    }
                }
            }
        }

        let old_len = session.seq_len;
        let new_len = old_len + tokens;
        let needed_logit_rows = if skip_lm_head || last_only { 1 } else { tokens };
        session.ensure_capacity(new_len)?;
        self.ensure_scratch(tokens, new_len, needed_logit_rows)?;

        // Upload step positions + newly completed block start positions.
        session
            .positions_buf
            .write_range(old_len * 12, &positions_to_le_bytes(&step_positions))?;
        let old_blocks = old_len / session.compress_ratio;
        let new_blocks = new_len / session.compress_ratio;
        if new_blocks > old_blocks {
            let mut blk_pos = Vec::with_capacity(new_blocks - old_blocks);
            for b in old_blocks..new_blocks {
                let start_tok = b * session.compress_ratio;
                let p = if start_tok < old_len {
                    session.positions[start_tok]
                } else {
                    step_positions[start_tok - old_len]
                };
                blk_pos.push(p);
            }
            session
                .block_positions_buf
                .write_range(old_blocks * 12, &positions_to_le_bytes(&blk_pos))?;
        }

        // Dispatch parallel NVMe `pread` prefetch for PLE layers before opening GPU command buffer.
        let mut ple_tickets = self.start_ple_single_prefetch(session, input_ids)?;

        self.scratch
            .tokens_u32
            .write_range(0, &u32_slice_to_le_bytes(input_ids))?;

        let lane_spec = [LaneRunSpec {
            lane_idx: 0,
            row_offset: 0,
            rows: tokens,
            old_seq_len: old_len,
            step_pos: if tokens == 1 {
                Some(step_positions[0])
            } else {
                None
            },
            tree_anc_masks: None,
        }];
        let mut sess_refs = [session];
        self.execute_forward_graph_with(
            &mut sess_refs,
            &lane_spec,
            tokens,
            vision,
            &mut ple_tickets,
            last_only,
            false,
            skip_lm_head,
            post_hc_dst,
            checkpoints,
            tail,
        )?;

        let sess = &mut sess_refs[0];
        let old_len = sess.seq_len;
        sess.invalidate_resident_chunks_from(old_len);
        sess.positions.extend_from_slice(&step_positions);
        sess.seq_len = new_len;
        for layer in &mut sess.layers {
            if let LayerSessionState::Qsa(qsa) = layer {
                qsa.indexer_complete_blocks = new_blocks;
            }
        }

        Ok(())
    }

    fn ensure_scratch(
        &mut self,
        needed_tokens: usize,
        needed_qsa_cache: usize,
        needed_logit_rows: usize,
    ) -> Result<(), Qwen4ModelError> {
        let need_grow_tok = needed_tokens > self.scratch.max_tokens;
        let need_grow_cache = needed_qsa_cache > self.scratch.qsa_cache.max_qsa_cache_tokens;
        let need_grow_logits = needed_logit_rows > self.scratch.max_logit_rows;
        if !need_grow_tok && !need_grow_cache && !need_grow_logits {
            return Ok(());
        }
        let next_cache = if need_grow_cache {
            needed_qsa_cache
                .next_power_of_two()
                .max(self.scratch.qsa_cache.max_qsa_cache_tokens)
        } else {
            self.scratch.qsa_cache.max_qsa_cache_tokens
        };
        let next_logit_rows = if need_grow_logits {
            needed_logit_rows
                .next_power_of_two()
                .max(self.scratch.max_logit_rows)
        } else {
            self.scratch.max_logit_rows
        };
        if need_grow_tok {
            let next_tokens = needed_tokens
                .next_power_of_two()
                .max(self.scratch.max_tokens);
            self.scratch = Qwen4GpuScratch::allocate(
                &self.device,
                &self.config.text,
                next_tokens,
                next_cache,
                next_logit_rows,
                self.options.activation_format.uses_w4a8_prefill(),
            )?;
            #[cfg(test)]
            {
                self.full_scratch_alloc_count += 1;
            }
            return Ok(());
        }
        if need_grow_cache {
            self.scratch.qsa_cache = QsaCacheScratch::allocate(
                &self.device,
                &self.config.text,
                self.scratch.max_tokens,
                next_cache,
            )?;
            #[cfg(test)]
            {
                self.qsa_cache_scratch_alloc_count += 1;
            }
        }
        if need_grow_logits {
            self.scratch.logits_out = self
                .device
                .buffer(next_logit_rows * self.config.text.vocab_size * size_of::<f32>())?;
            self.scratch.max_logit_rows = next_logit_rows;
        }
        Ok(())
    }

    /// Queue `next_chunk_tokens` for cross-chunk async PLE read-ahead so
    /// background reader threads begin prefetching chunk `k + 1` PLE rows as
    /// soon as chunk `k` is submitted to the GPU (before awaiting GPU finish).
    ///
    /// Passing an empty slice clears any pending request (no-op for single-chunk
    /// prompts).
    pub fn schedule_next_chunk_ple_readahead(&mut self, next_chunk_tokens: &[u32]) {
        if next_chunk_tokens.is_empty() || !self.layers.iter().any(|l| l.ple.is_some()) {
            self.pending_ple_readahead_tokens = None;
        } else {
            self.pending_ple_readahead_tokens = Some(next_chunk_tokens.to_vec());
        }
    }

    /// Immediately launch non-mutating background PLE read-ahead for
    /// `next_chunk_tokens` against `session`'s current PLE token context.
    pub fn start_ple_chunk_readahead(
        &mut self,
        session: &Qwen4Session,
        next_chunk_tokens: &[u32],
    ) -> Result<(), Qwen4ModelError> {
        self.cancel_ple_chunk_readahead();
        if next_chunk_tokens.is_empty() || !self.layers.iter().any(|l| l.ple.is_some()) {
            return Ok(());
        }
        self.launch_ple_chunk_readahead_for_tokens(session, next_chunk_tokens)
    }

    fn harvest_ple_readahead_tickets(&mut self, tickets: Vec<Option<PleReadaheadTicket>>) {
        for (layer_idx, ticket_opt) in tickets.into_iter().enumerate() {
            let Some(ticket) = ticket_opt else {
                continue;
            };
            if let Some(Some(ple_gpu)) = self.layers.get_mut(layer_idx).map(|l| l.ple.as_mut()) {
                let mut cache = ple_gpu
                    .row_cache
                    .lock()
                    .unwrap_or_else(|poisoned| poisoned.into_inner());
                let _ = cache.harvest_chunk_readahead(ticket);
            } else {
                ticket.cancel();
            }
        }
    }

    /// Cancel any queued or in-flight cross-chunk PLE read-ahead work immediately,
    /// harvesting any already-completed rows into each layer's [`PleRowCache`].
    pub fn cancel_ple_chunk_readahead(&mut self) {
        self.pending_ple_readahead_tokens = None;
        if let Some(tickets) = self.active_ple_readahead.take() {
            self.harvest_ple_readahead_tickets(tickets);
        }
    }

    /// Returns `true` when at least one PLE layer has an active cross-chunk
    /// read-ahead ticket ready to be consumed by the next chunk.
    pub fn has_active_ple_readahead(&self) -> bool {
        self.active_ple_readahead
            .as_ref()
            .is_some_and(|tickets| tickets.iter().any(Option::is_some))
    }

    fn launch_ple_chunk_readahead_for_tokens(
        &mut self,
        session: &Qwen4Session,
        next_chunk_tokens: &[u32],
    ) -> Result<(), Qwen4ModelError> {
        if let Some(prev) = self.active_ple_readahead.take() {
            self.harvest_ple_readahead_tickets(prev);
        }
        let mut out = Vec::with_capacity(self.layers.len());
        let mut any_ple = false;
        for (layer_idx, layer) in self.layers.iter_mut().enumerate() {
            if let Some(ple_gpu) = layer.ple.as_mut() {
                any_ple = true;
                let ple_state = session.ple_states[layer_idx].as_ref().ok_or_else(|| {
                    Qwen4ModelError::InvalidSession(format!(
                        "missing PLE state at layer {layer_idx}"
                    ))
                })?;
                let need_rows = next_chunk_tokens.len() * ple_gpu.hash_spec.ngram_heads;
                let mut cache = ple_gpu
                    .row_cache
                    .lock()
                    .unwrap_or_else(|poisoned| poisoned.into_inner());
                if let Some(gpu_slab) = ple_gpu.gpu_slab.as_mut() {
                    cache.ensure_headroom(&self.device, gpu_slab, need_rows)?;
                } else {
                    cache.prefault_slab_headroom(need_rows);
                }
                let ra_ticket = cache.prefetch_chunk_readahead(
                    &ple_gpu.hash_spec,
                    &ple_state.token_context,
                    next_chunk_tokens,
                )?;
                out.push(Some(ra_ticket));
            } else {
                out.push(None);
            }
        }
        if any_ple {
            self.active_ple_readahead = Some(out);
        }
        Ok(())
    }

    fn start_ple_single_prefetch(
        &mut self,
        session: &mut Qwen4Session,
        input_ids: &[u32],
    ) -> Result<Vec<Option<PlePrefetchTicket>>, Qwen4ModelError> {
        let mut readahead = self.active_ple_readahead.take();
        if let Some(tickets) = readahead.as_ref() {
            let mut all_match = tickets.len() == self.layers.len();
            if all_match {
                for (layer_idx, layer) in self.layers.iter().enumerate() {
                    if layer.ple.is_some() {
                        let matched = match (
                            tickets[layer_idx].as_ref(),
                            session.ple_states[layer_idx].as_ref(),
                        ) {
                            (Some(ra), Some(st)) => ra.matches(&st.token_context, input_ids),
                            _ => false,
                        };
                        if !matched {
                            all_match = false;
                            break;
                        }
                    }
                }
            }
            if !all_match {
                if let Some(stale) = readahead.take() {
                    self.harvest_ple_readahead_tickets(stale);
                }
            }
        }

        let mut out = Vec::with_capacity(self.layers.len());
        for (layer_idx, layer) in self.layers.iter_mut().enumerate() {
            if let Some(ple_gpu) = layer.ple.as_mut() {
                let ple_state = session.ple_states[layer_idx].as_mut().ok_or_else(|| {
                    Qwen4ModelError::InvalidSession(format!(
                        "missing PLE state at layer {layer_idx}"
                    ))
                })?;
                let need_rows = input_ids.len() * ple_gpu.hash_spec.ngram_heads;
                let consumed_ticket = if let Some(ra_ticket) =
                    readahead.as_mut().and_then(|vec| vec[layer_idx].take())
                {
                    let mut cache = ple_gpu
                        .row_cache
                        .lock()
                        .unwrap_or_else(|poisoned| poisoned.into_inner());
                    if let Some(gpu_slab) = ple_gpu.gpu_slab.as_mut() {
                        cache.ensure_headroom(&self.device, gpu_slab, need_rows)?;
                    } else {
                        cache.prefault_slab_headroom(need_rows);
                    }
                    cache.consume_chunk_readahead(
                        ra_ticket,
                        &mut ple_state.token_context,
                        input_ids,
                    )?
                } else {
                    None
                };

                let ticket = if let Some(hit_ticket) = consumed_ticket {
                    hit_ticket
                } else {
                    let lookups = ple_gpu
                        .hash_spec
                        .hash_tokens(input_ids, &mut ple_state.token_context)?;
                    let mut cache = ple_gpu
                        .row_cache
                        .lock()
                        .unwrap_or_else(|poisoned| poisoned.into_inner());
                    if let Some(gpu_slab) = ple_gpu.gpu_slab.as_mut() {
                        cache.ensure_headroom(&self.device, gpu_slab, need_rows)?;
                    } else {
                        cache.prefault_slab_headroom(need_rows);
                    }
                    cache.prefetch_embeddings(
                        input_ids.len(),
                        ple_gpu.hash_spec.ngram_heads,
                        &lookups,
                    )?
                };
                out.push(Some(ticket));
            } else {
                out.push(None);
            }
        }
        Ok(out)
    }

    fn start_ple_batch_prefetch(
        &mut self,
        sessions: &mut [&mut Qwen4Session],
        token_ids: &[u32],
    ) -> Result<Vec<Option<PlePrefetchTicket>>, Qwen4ModelError> {
        self.cancel_ple_chunk_readahead();
        let mut out = Vec::with_capacity(self.layers.len());
        let lanes = sessions.len();
        for (layer_idx, layer) in self.layers.iter_mut().enumerate() {
            if let Some(ple_gpu) = layer.ple.as_mut() {
                let ngram_heads = ple_gpu.hash_spec.ngram_heads;
                let mut all_lookups: Vec<PleHeadLookup> = Vec::with_capacity(lanes * ngram_heads);
                for (lane, sess) in sessions.iter_mut().enumerate() {
                    let ple_state = sess.ple_states[layer_idx].as_mut().ok_or_else(|| {
                        Qwen4ModelError::InvalidSession(format!(
                            "missing PLE state at layer {layer_idx}"
                        ))
                    })?;
                    let lane_lookups = ple_gpu
                        .hash_spec
                        .hash_tokens(&[token_ids[lane]], &mut ple_state.token_context)?;
                    all_lookups.extend_from_slice(&lane_lookups);
                }
                if let Some(gpu_slab) = ple_gpu.gpu_slab.as_mut() {
                    let mut cache = ple_gpu
                        .row_cache
                        .lock()
                        .unwrap_or_else(|poisoned| poisoned.into_inner());
                    cache.ensure_headroom(&self.device, gpu_slab, lanes * ngram_heads)?;
                }
                let ticket = ple_gpu
                    .row_cache
                    .lock()
                    .unwrap_or_else(|poisoned| poisoned.into_inner())
                    .prefetch_embeddings(lanes, ngram_heads, &all_lookups)?;
                out.push(Some(ticket));
            } else {
                out.push(None);
            }
        }
        Ok(out)
    }

    /// Non-mutating background PLE prefetch for speculative anchor tokens so NVMe
    /// reads for row 0 of every active lane overlap with GPU drafter execution.
    pub fn start_ple_anchor_warmup(
        &mut self,
        items: &[(&Qwen4Session, u32)],
    ) -> Result<Vec<Option<PlePrefetchTicket>>, Qwen4ModelError> {
        if items.is_empty() {
            return Ok(Vec::new());
        }
        let mut out = Vec::with_capacity(self.layers.len());
        for (layer_idx, layer) in self.layers.iter_mut().enumerate() {
            if let Some(ple_gpu) = layer.ple.as_mut() {
                let ngram_heads = ple_gpu.hash_spec.ngram_heads;
                let mut all_lookups: Vec<PleHeadLookup> =
                    Vec::with_capacity(items.len() * ngram_heads);
                for &(sess, anchor) in items {
                    let ple_state = sess.ple_states[layer_idx].as_ref().ok_or_else(|| {
                        Qwen4ModelError::InvalidSession(format!(
                            "missing PLE state at layer {layer_idx}"
                        ))
                    })?;
                    let mut tmp_ctx = ple_state.token_context.clone();
                    let lane_lookups = ple_gpu.hash_spec.hash_tokens(&[anchor], &mut tmp_ctx)?;
                    all_lookups.extend_from_slice(&lane_lookups);
                }
                if let Some(gpu_slab) = ple_gpu.gpu_slab.as_mut() {
                    let mut cache = ple_gpu
                        .row_cache
                        .lock()
                        .unwrap_or_else(|poisoned| poisoned.into_inner());
                    cache.ensure_headroom(&self.device, gpu_slab, items.len() * ngram_heads)?;
                }
                let ticket = ple_gpu
                    .row_cache
                    .lock()
                    .unwrap_or_else(|poisoned| poisoned.into_inner())
                    .prefetch_embeddings(items.len(), ngram_heads, &all_lookups)?;
                out.push(Some(ticket));
            } else {
                out.push(None);
            }
        }
        Ok(out)
    }

    /// Complete background anchor PLE warmup started by [`Self::start_ple_anchor_warmup`],
    /// inserting fetched rows into each PLE layer's `PleRowCache`.
    pub fn finish_ple_anchor_warmup(
        &mut self,
        tickets: Vec<Option<PlePrefetchTicket>>,
    ) -> Result<(), Qwen4ModelError> {
        for (layer_idx, maybe_ticket) in tickets.into_iter().enumerate() {
            if let Some(ticket) = maybe_ticket {
                if let Some(ple_gpu) = self.layers.get_mut(layer_idx).and_then(|l| l.ple.as_mut()) {
                    ple_gpu
                        .row_cache
                        .lock()
                        .unwrap_or_else(|poisoned| poisoned.into_inner())
                        .finish_prefetch_warmup(ticket)?;
                }
            }
        }
        Ok(())
    }

    fn start_ple_speculative_prefetch(
        &mut self,
        lanes: &mut [Qwen4SpecLaneInput<'_>],
        total_rows: usize,
    ) -> Result<Vec<Option<PlePrefetchTicket>>, Qwen4ModelError> {
        self.cancel_ple_chunk_readahead();
        let mut out = Vec::with_capacity(self.layers.len());
        for (layer_idx, layer) in self.layers.iter_mut().enumerate() {
            if let Some(ple_gpu) = layer.ple.as_mut() {
                let ngram_heads = ple_gpu.hash_spec.ngram_heads;
                let mut all_lookups: Vec<PleHeadLookup> =
                    Vec::with_capacity(total_rows * ngram_heads);
                for lane in lanes.iter_mut() {
                    let ple_state =
                        lane.session.ple_states[layer_idx].as_mut().ok_or_else(|| {
                            Qwen4ModelError::InvalidSession(format!(
                                "missing PLE state at layer {layer_idx}"
                            ))
                        })?;
                    let backup = ple_state.spec_backup.as_mut().ok_or_else(|| {
                        Qwen4ModelError::InvalidSession(format!(
                            "missing PLE speculative backup at layer {layer_idx}"
                        ))
                    })?;
                    backup
                        .saved_token_context
                        .copy_from_slice(&ple_state.token_context);
                    backup.step_tokens.clear();
                    backup.step_tokens.extend_from_slice(lane.token_ids);
                    let lane_lookups = if let Some(tree) = lane.tree {
                        ple_gpu.hash_spec.hash_tokens_tree(
                            lane.token_ids,
                            tree.parents,
                            &ple_state.token_context,
                        )?
                    } else {
                        ple_gpu
                            .hash_spec
                            .hash_tokens(lane.token_ids, &mut ple_state.token_context)?
                    };
                    all_lookups.extend_from_slice(&lane_lookups);
                }
                if let Some(gpu_slab) = ple_gpu.gpu_slab.as_mut() {
                    let mut cache = ple_gpu
                        .row_cache
                        .lock()
                        .unwrap_or_else(|poisoned| poisoned.into_inner());
                    cache.ensure_headroom(&self.device, gpu_slab, total_rows * ngram_heads)?;
                }
                let ticket = ple_gpu
                    .row_cache
                    .lock()
                    .unwrap_or_else(|poisoned| poisoned.into_inner())
                    .prefetch_embeddings(total_rows, ngram_heads, &all_lookups)?;
                out.push(Some(ticket));
            } else {
                out.push(None);
            }
        }
        Ok(out)
    }

    #[allow(clippy::too_many_arguments)]
    fn execute_forward_graph_with<F>(
        &mut self,
        sessions: &mut [&mut Qwen4Session],
        lane_specs: &[LaneRunSpec],
        total_rows: usize,
        vision: Option<Qwen4VisionInput<'_>>,
        ple_tickets: &mut [Option<PlePrefetchTicket>],
        last_only: bool,
        speculative_deferred: bool,
        skip_lm_head: bool,
        post_hc_dst: Option<&Buffer>,
        in_loop_checkpoints: &[Qwen4InLoopCheckpoint<'_>],
        tail: F,
    ) -> Result<(), Qwen4ModelError>
    where
        F: FnOnce(&Encoder<'_>, &Buffer) -> Result<(), GpuError>,
    {
        let use_in_loop_capture = !speculative_deferred
            && lane_specs.len() == 1
            && in_loop_checkpoints.iter().any(|c| c.row_end < total_rows);
        let active_in_loop: &[Qwen4InLoopCheckpoint<'_>] = if use_in_loop_capture {
            in_loop_checkpoints
        } else {
            &[]
        };
        let mut pending_next_chunk = self.pending_ple_readahead_tokens.take();
        let last_ple_layer = ple_tickets
            .iter()
            .enumerate()
            .take(self.layers.len())
            .rev()
            .find_map(|(idx, ticket)| ticket.is_some().then_some(idx));
        let device = Arc::clone(&self.device);
        let h = self.config.text.hidden_size;
        let hc_count = self.config.text.hc_count;
        let hc_hidden = self.config.text.hc_hidden_size();
        let vocab_size = self.config.text.vocab_size;
        let rms_norm_eps = self.config.text.rms_norm_eps;
        let ple_embed_dim = self.config.text.ple_embed_dim;
        let num_layers = self.layers.len();
        let out_rows = if last_only {
            lane_specs.len()
        } else {
            total_rows
        };
        let prefer_w4a8 = self.options.activation_format.uses_w4a8_prefill();
        // Keep 4-stream Hyper-Connection residual-stream routing projections in W4A16 (FP16
        // activations) on M <= 64 decode/verify/short-prefill (below the BM = 64 physical tile
        // boundary of `bf16_matmul_tensor` / `q8_planar_matmul_tensor_w8a8_bf16_m64`), and
        // switch to single-output BF16 inter-op activations (`RawBf16Act` + planar Q6/Q8 / W8A8)
        // on M > 64 prefill.
        let use_hc_f16 = total_rows > 1;
        let use_bf16_pipeline = !speculative_deferred
            && total_rows > 64
            && self.options.activation_format != ActivationFormat::Fp32
            && self.device.supports_w4a8_mxu()
            && self
                .device
                .max_threads_per_threadgroup(HC_INJECT_SCALE_ADD_RMSNORM_BF16_KERNEL)
                .is_some();

        // Keep temporary buffers alive until the enclosing command buffer commits.
        let mut keepalive: Vec<Buffer> = Vec::new();
        let encoder = device.encode()?;
        for sess in sessions.iter_mut() {
            sess.encode_pending_i8_gdn_restore(&encoder)?;
        }
        let mut normed_ready = false;
        let mut norm_f16: Option<StagedAct> = None;
        let mut dense_qsa_topk_ready = false;
        let mut fused_gdn_conv_flip_layers: Vec<usize> = Vec::new();

        if speculative_deferred {
            self.encode_pending_tree_compactions(&encoder, sessions)?;
            self.encode_pending_ple_rewinds(&encoder, sessions)?;
        }

        // 1. Token embedding gather -> optional vision embedding injection -> 4-stream HC expand.
        {
            let enc = &encoder;
            encode_embed_gather(
                enc,
                total_rows,
                vocab_size,
                h,
                gpu_linear_as_embed(&self.embed_tokens),
                &self.scratch.tokens_u32,
                &self.scratch.embed_out,
            )?;

            if let Some(vis) = vision {
                let row_bytes = h * size_of::<f32>();
                match vis {
                    Qwen4VisionInput::Host(inj) => {
                        if !inj.token_indices.is_empty() {
                            let vis_buf = buffer_from_f32(&device, inj.embeddings)?;
                            let mut i = 0usize;
                            while i < inj.token_indices.len() {
                                let start_slot = i;
                                let start_tok = inj.token_indices[i];
                                let mut run_len = 1usize;
                                while i + run_len < inj.token_indices.len()
                                    && inj.token_indices[i + run_len] == start_tok + run_len
                                {
                                    run_len += 1;
                                }
                                let src_view = device.buffer_view(
                                    &vis_buf,
                                    start_slot * row_bytes,
                                    run_len * row_bytes,
                                )?;
                                let dst_view = device.buffer_view(
                                    &self.scratch.embed_out,
                                    start_tok * row_bytes,
                                    run_len * row_bytes,
                                )?;
                                encode_copy_f32(enc, &src_view, &dst_view, run_len * h)?;
                                i += run_len;
                            }
                            keepalive.push(vis_buf);
                        }
                    }
                    Qwen4VisionInput::GpuSpans(spans) => {
                        for span in spans {
                            let src_view = device.buffer_view(
                                span.features,
                                span.feature_row_offset * row_bytes,
                                span.rows * row_bytes,
                            )?;
                            let dst_view = device.buffer_view(
                                &self.scratch.embed_out,
                                span.dst_token_offset * row_bytes,
                                span.rows * row_bytes,
                            )?;
                            encode_copy_f32(enc, &src_view, &dst_view, span.rows * h)?;
                        }
                    }
                }
            }

            if !self.layers.is_empty() && self.layers[0].ple.is_none() {
                let has_w4a8_scratch =
                    self.scratch.w4a8_codes.is_some() && self.scratch.w4a8_scales.is_some();
                let norm_f16_target = use_hc_f16
                    .then(|| {
                        self.layers[0].attn_hc.preferred_norm_target(
                            total_rows,
                            use_bf16_pipeline,
                            prefer_w4a8,
                            has_w4a8_scratch,
                            enc,
                            &self.scratch.hc_scratch,
                        )
                    })
                    .flatten();
                norm_f16 = encode_hc_inject_and_rmsnorm_ext(
                    enc,
                    total_rows,
                    hc_count,
                    h,
                    rms_norm_eps,
                    0,
                    false,
                    &self.scratch.hc_zeros,
                    &self.scratch.embed_out,
                    &self.scratch.hc_ones,
                    &self.layers[0].attn_hc.hc_norm_one_centered,
                    &self.scratch.hyper_a,
                    &self.scratch.hc_scratch.normed,
                    norm_f16_target,
                )?;
                normed_ready = true;
            } else {
                let expand_shape = HcGatedMixShape::new(total_rows, hc_count, h)?;
                encode_hc_inject_scale_add(
                    enc,
                    expand_shape,
                    &self.scratch.hc_zeros,
                    &self.scratch.embed_out,
                    &self.scratch.hc_ones,
                    &self.scratch.hyper_a,
                )?;
            }
        }

        // Track ping-pong between `hyper_a` (`false`) and `hyper_b` (`true`).
        let mut hyper_in_b = false;

        // 2. Hybrid decoder layers.
        for (layer_idx, ple_ticket_slot) in ple_tickets.iter_mut().enumerate().take(num_layers) {
            // 2a. Optional PLE residual block: flush early layers non-blockingly so GPU
            // execution overlaps with finishing background NVMe `pread`s, then stage into
            // the pre-allocated `ple_emb_slots[layer_idx]` buffer.
            if let Some(ticket) = ple_ticket_slot.take() {
                if layer_idx > 0 && ticket.has_pending_io() {
                    encoder.flush_nonblocking()?;
                }
                let need_bytes = total_rows * ple_embed_dim * size_of::<f32>();
                {
                    let ple_gpu = self.layers[layer_idx].ple.as_mut().ok_or_else(|| {
                        Qwen4ModelError::InvalidSession(format!(
                            "missing PLE weights at layer {layer_idx}"
                        ))
                    })?;
                    let scratch = &mut self.scratch;
                    ple_gpu
                        .row_cache
                        .lock()
                        .unwrap_or_else(|poisoned| poisoned.into_inner())
                        .finish_prefetch_into_le_bytes(
                            ticket,
                            &mut scratch.ple_host_bytes[..need_bytes],
                        )?;
                    let dst_buf = scratch.ple_emb_slots[layer_idx].as_mut().ok_or_else(|| {
                        Qwen4ModelError::InvalidSession(format!(
                            "missing PLE embedding buffer at layer {layer_idx}"
                        ))
                    })?;
                    dst_buf.write_range(0, &scratch.ple_host_bytes[..need_bytes])?;
                }

                let ple_gpu = self.layers[layer_idx]
                    .ple
                    .as_ref()
                    .expect("checked Some above");
                self.encode_ple_residual_for_lanes(
                    &encoder,
                    layer_idx,
                    ple_gpu,
                    sessions,
                    lane_specs,
                    speculative_deferred,
                    active_in_loop,
                    &mut hyper_in_b,
                    &mut normed_ready,
                    &mut norm_f16,
                )?;
                if Some(layer_idx) == last_ple_layer && sessions.len() == 1 {
                    if let Some(next_chunk_tokens) = pending_next_chunk.take() {
                        if !next_chunk_tokens.is_empty() {
                            // Submit early layers non-blockingly and launch chunk k+1
                            // PLE NVMe read-ahead immediately so it overlaps with all
                            // remaining decoder layers of chunk k.
                            encoder.flush_nonblocking()?;
                            self.launch_ple_chunk_readahead_for_tokens(
                                sessions[0],
                                &next_chunk_tokens,
                            )?;
                        }
                    }
                }
            }

            if let Err(err) = self.encode_decoder_layer_body(
                &encoder,
                layer_idx,
                sessions,
                lane_specs,
                total_rows,
                prefer_w4a8,
                use_hc_f16,
                use_bf16_pipeline,
                last_only,
                speculative_deferred,
                &mut hyper_in_b,
                &mut normed_ready,
                &mut norm_f16,
                &mut dense_qsa_topk_ready,
                active_in_loop,
                &mut fused_gdn_conv_flip_layers,
            ) {
                self.cancel_ple_chunk_readahead();
                return Err(err);
            }

            // Overlap host command encoding + firmware compilation with GPU execution:
            // flush early at layer 3 so the GPU starts within ~60 us of host encoding, then
            // once more mid-stack at layer 18 so CB commit overhead stays minimal.
            if (total_rows < 32 && (layer_idx == 3 || layer_idx == 18))
                || (total_rows >= 32
                    && (layer_idx + 1).is_multiple_of(10)
                    && layer_idx + 1 < self.layers.len())
            {
                if let Err(err) = encoder.flush_command_buffer() {
                    self.cancel_ple_chunk_readahead();
                    return Err(err.into());
                }
            }
        }

        // 3. Final MixOnly hyper-connection mixer -> optional lm_head -> GPU state capture -> tail.
        let post_layers = (|| -> Result<(), Qwen4ModelError> {
            let h_cur = if hyper_in_b {
                &self.scratch.hyper_b
            } else {
                &self.scratch.hyper_a
            };
            let enc = &encoder;
            if skip_lm_head {
                if let Some(dst_view) = post_hc_dst {
                    let hc_w4a8_scratch = prefer_w4a8
                        .then(|| {
                            self.scratch
                                .w4a8_codes
                                .as_ref()
                                .zip(self.scratch.w4a8_scales.as_ref())
                        })
                        .flatten();
                    let _ = encode_hc_mix_prefill_with_options(
                        enc,
                        &self.hyper_connection_mixer,
                        total_rows,
                        h_cur,
                        dst_view,
                        None,
                        &self.scratch.hc_scratch,
                        normed_ready,
                        norm_f16.take(),
                        prefer_w4a8,
                        hc_w4a8_scratch,
                        None,
                        use_bf16_pipeline.then_some((&self.scratch.mixed_bf16, true)),
                    )?;
                    if let Some(cap) = self
                        .external_capture
                        .as_ref()
                        .filter(|c| c.enabled && total_rows <= c.max_rows)
                    {
                        let bytes = total_rows * h * size_of::<f32>();
                        for (slot_idx, &cap_layer) in cap.layer_ids.iter().enumerate() {
                            if cap_layer + 1 == num_layers {
                                let cap_dst_view =
                                    device.buffer_view(&cap.slots[slot_idx], 0, bytes)?;
                                encode_copy_f32(enc, dst_view, &cap_dst_view, total_rows * h)?;
                            }
                        }
                    }
                } else if let Some(cap) = self
                    .external_capture
                    .as_ref()
                    .filter(|c| c.enabled && total_rows <= c.max_rows)
                {
                    let bytes = total_rows * h * size_of::<f32>();
                    for (slot_idx, &cap_layer) in cap.layer_ids.iter().enumerate() {
                        if cap_layer + 1 == num_layers {
                            let dst_view = device.buffer_view(&cap.slots[slot_idx], 0, bytes)?;
                            let _ = encode_hc_mix_with_options(
                                enc,
                                &self.hyper_connection_mixer,
                                total_rows,
                                h_cur,
                                &dst_view,
                                None,
                                &self.scratch.hc_scratch,
                                false,
                                None,
                                None,
                                None,
                            )?;
                        }
                    }
                }
            } else if last_only && total_rows > 1 {
                if let Some(cap) = self
                    .external_capture
                    .as_ref()
                    .filter(|c| c.enabled && total_rows <= c.max_rows)
                {
                    let bytes = total_rows * h * size_of::<f32>();
                    for (slot_idx, &cap_layer) in cap.layer_ids.iter().enumerate() {
                        if cap_layer + 1 == num_layers {
                            let dst_view = device.buffer_view(&cap.slots[slot_idx], 0, bytes)?;
                            let _ = encode_hc_mix_with_options(
                                enc,
                                &self.hyper_connection_mixer,
                                total_rows,
                                h_cur,
                                &dst_view,
                                None,
                                &self.scratch.hc_scratch,
                                false,
                                None,
                                None,
                                None,
                            )?;
                        }
                    }
                }
                if lane_specs.len() == 1 {
                    let last_h_view = device.buffer_view(
                        h_cur,
                        (total_rows - 1) * hc_hidden * size_of::<f32>(),
                        hc_hidden * size_of::<f32>(),
                    )?;
                    let last_h_idx = keepalive.len();
                    keepalive.push(last_h_view);
                    let _ = encode_hc_mix_with_options(
                        enc,
                        &self.hyper_connection_mixer,
                        1,
                        &keepalive[last_h_idx],
                        &self.scratch.mixed,
                        None,
                        &self.scratch.hc_scratch,
                        false,
                        None,
                        None,
                        None,
                    )?;
                    self.encode_model_linear(
                        enc,
                        1,
                        &self.lm_head,
                        &self.scratch.mixed,
                        &self.scratch.logits_out,
                        prefer_w4a8,
                    )?;
                } else {
                    let h_gather = if hyper_in_b {
                        &self.scratch.hyper_a
                    } else {
                        &self.scratch.hyper_b
                    };
                    let hc_row_bytes = hc_hidden * size_of::<f32>();
                    for (l, spec) in lane_specs.iter().enumerate() {
                        let last_row = spec.row_offset + spec.rows - 1;
                        let src_v =
                            device.buffer_view(h_cur, last_row * hc_row_bytes, hc_row_bytes)?;
                        let dst_v = device.buffer_view(h_gather, l * hc_row_bytes, hc_row_bytes)?;
                        encode_copy_f32(enc, &src_v, &dst_v, hc_hidden)?;
                    }
                    let mixed_f16_dst = if use_hc_f16 {
                        Some((
                            &self.scratch.linear_activation,
                            &self.scratch.linear_row_sums,
                        ))
                    } else {
                        None
                    };
                    let final_mixed_act = encode_hc_mix_with_options(
                        enc,
                        &self.hyper_connection_mixer,
                        out_rows,
                        h_gather,
                        &self.scratch.mixed,
                        None,
                        &self.scratch.hc_scratch,
                        false,
                        None,
                        None,
                        mixed_f16_dst,
                    )?;
                    self.encode_model_linear_staged(
                        enc,
                        out_rows,
                        &self.lm_head,
                        &self.scratch.mixed,
                        &self.scratch.logits_out,
                        prefer_w4a8,
                        final_mixed_act,
                    )?;
                }
            } else {
                let mixed_f16_dst = if use_hc_f16 && !last_only {
                    Some((
                        &self.scratch.linear_activation,
                        &self.scratch.linear_row_sums,
                    ))
                } else {
                    None
                };
                let hc_w4a8_scratch = prefer_w4a8
                    .then(|| {
                        self.scratch
                            .w4a8_codes
                            .as_ref()
                            .zip(self.scratch.w4a8_scales.as_ref())
                    })
                    .flatten();
                let final_mixed_act = encode_hc_mix_prefill_with_options(
                    enc,
                    &self.hyper_connection_mixer,
                    total_rows,
                    h_cur,
                    &self.scratch.mixed,
                    None,
                    &self.scratch.hc_scratch,
                    normed_ready,
                    norm_f16.take(),
                    prefer_w4a8,
                    hc_w4a8_scratch,
                    mixed_f16_dst,
                    (use_bf16_pipeline && !last_only).then_some((&self.scratch.mixed_bf16, true)),
                )?;
                if let Some(cap) = self
                    .external_capture
                    .as_ref()
                    .filter(|c| c.enabled && total_rows <= c.max_rows)
                {
                    let bytes = total_rows * h * size_of::<f32>();
                    for (slot_idx, &cap_layer) in cap.layer_ids.iter().enumerate() {
                        if cap_layer + 1 == num_layers {
                            let src_view = device.buffer_view(&self.scratch.mixed, 0, bytes)?;
                            let dst_view = device.buffer_view(&cap.slots[slot_idx], 0, bytes)?;
                            encode_copy_f32(enc, &src_view, &dst_view, total_rows * h)?;
                        }
                    }
                }
                self.encode_model_linear_staged(
                    enc,
                    out_rows,
                    &self.lm_head,
                    &self.scratch.mixed,
                    &self.scratch.logits_out,
                    prefer_w4a8,
                    final_mixed_act,
                )?;
            }
            if sessions.len() == 1 {
                if use_in_loop_capture {
                    // GDN and PLE states were already captured in-loop at each
                    // `ckpt.row_end` boundary; copy the immutable QSA KV/indexer
                    // prefix ranges `[start_tok .. old_seq_len + ckpt.row_end)`.
                    for ckpt in in_loop_checkpoints {
                        let depth = lane_specs[0].old_seq_len + ckpt.row_end;
                        sessions[0].encode_gpu_qsa_capture_at(enc, ckpt.capture, depth)?;
                    }
                } else if let Some(ckpt) = in_loop_checkpoints.first() {
                    let post_seq_len = lane_specs[0].old_seq_len + lane_specs[0].rows;
                    sessions[0].encode_gpu_state_capture_at(enc, ckpt.capture, post_seq_len)?;
                }
            }
            tail(enc, post_hc_dst.unwrap_or(&self.scratch.logits_out))?;
            Ok(())
        })();
        if let Err(err) = post_layers {
            self.cancel_ple_chunk_readahead();
            return Err(err);
        }

        if let Some(next_chunk_tokens) = pending_next_chunk {
            if sessions.len() == 1 && !next_chunk_tokens.is_empty() {
                if let Err(err) = encoder.flush_nonblocking() {
                    self.cancel_ple_chunk_readahead();
                    return Err(err.into());
                }
                if let Err(err) =
                    self.launch_ple_chunk_readahead_for_tokens(sessions[0], &next_chunk_tokens)
                {
                    self.cancel_ple_chunk_readahead();
                    return Err(err);
                }
            }
        }

        if let Err(err) = encoder.finish() {
            self.cancel_ple_chunk_readahead();
            return Err(err.into());
        }
        for &layer_idx in &fused_gdn_conv_flip_layers {
            for spec in lane_specs {
                if let LayerSessionState::Gdn(gdn) = &mut sessions[spec.lane_idx].layers[layer_idx]
                {
                    gdn.conv_slot ^= 1;
                }
            }
        }
        drop(keepalive);
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_ple_residual_for_lanes(
        &self,
        enc: &Encoder<'_>,
        layer_idx: usize,
        ple_gpu: &LayerPleGpu,
        sessions: &[&mut Qwen4Session],
        lane_specs: &[LaneRunSpec],
        speculative_deferred: bool,
        in_loop_checkpoints: &[Qwen4InLoopCheckpoint<'_>],
        hyper_in_b: &mut bool,
        normed_ready: &mut bool,
        norm_f16: &mut Option<StagedAct>,
    ) -> Result<(), Qwen4ModelError> {
        let hc_hidden = self.config.text.hc_hidden_size();
        let ple_embed_dim = self.config.text.ple_embed_dim;
        let ple_emb_buf = self.scratch.ple_emb_slots[layer_idx]
            .as_ref()
            .ok_or_else(|| {
                Qwen4ModelError::InvalidSession(format!(
                    "missing PLE embedding buffer at layer {layer_idx}"
                ))
            })?;
        let ple_scratch = self.scratch.ple_scratch.as_ref().ok_or_else(|| {
            Qwen4ModelError::InvalidSession("PLE scratch not allocated".to_owned())
        })?;
        let (h_in, h_out) = if *hyper_in_b {
            (&self.scratch.hyper_b, &self.scratch.hyper_a)
        } else {
            (&self.scratch.hyper_a, &self.scratch.hyper_b)
        };
        let hc_row_bytes = hc_hidden * size_of::<f32>();
        let ple_row_bytes = ple_embed_dim * size_of::<f32>();
        for spec in lane_specs {
            let ple_state = sessions[spec.lane_idx].ple_states[layer_idx]
                .as_ref()
                .ok_or_else(|| {
                    Qwen4ModelError::InvalidSession(format!(
                        "missing PLE state at layer {layer_idx}"
                    ))
                })?;
            let in_view = self.device.buffer_view(
                h_in,
                spec.row_offset * hc_row_bytes,
                spec.rows * hc_row_bytes,
            )?;
            let out_view = self.device.buffer_view(
                h_out,
                spec.row_offset * hc_row_bytes,
                spec.rows * hc_row_bytes,
            )?;
            let emb_view = self.device.buffer_view(
                ple_emb_buf,
                spec.row_offset * ple_row_bytes,
                spec.rows * ple_row_bytes,
            )?;
            if speculative_deferred && ple_state.conv_state_len > 0 {
                let backup = ple_state.spec_backup.as_ref().ok_or_else(|| {
                    Qwen4ModelError::InvalidSession(format!(
                        "missing PLE speculative backup at layer {layer_idx}"
                    ))
                })?;
                encode_copy_f32(
                    enc,
                    &ple_state.conv_state,
                    &backup.saved_conv_state,
                    ple_state.conv_state_len * ple_state.channels,
                )?;
            }
            if spec.tree_anc_masks.is_some() {
                let tree_meta = sessions[spec.lane_idx].tree_meta.as_ref().ok_or_else(|| {
                    Qwen4ModelError::InvalidSession(format!(
                        "missing tree metadata buffers at PLE layer {layer_idx}"
                    ))
                })?;
                encode_ple_residual_tree_gpu(
                    enc,
                    &ple_gpu.weights,
                    spec.rows,
                    &in_view,
                    &emb_view,
                    &ple_state.conv_state,
                    &tree_meta.ple_conv_idx_buf,
                    &out_view,
                    ple_scratch,
                )?;
            } else if !speculative_deferred
                && lane_specs.len() == 1
                && !in_loop_checkpoints.is_empty()
            {
                let boundaries: Vec<usize> =
                    in_loop_checkpoints.iter().map(|c| c.row_end).collect();
                let mut capture_err: Option<Qwen4ModelError> = None;
                encode_ple_residual_gpu_segmented(
                    enc,
                    &ple_gpu.weights,
                    spec.rows,
                    &in_view,
                    &emb_view,
                    &ple_state.conv_state,
                    &out_view,
                    ple_scratch,
                    &boundaries,
                    |row_end, enc_seg, _| {
                        if capture_err.is_some() {
                            return Ok(());
                        }
                        if let Some(ckpt) =
                            in_loop_checkpoints.iter().find(|c| c.row_end == row_end)
                        {
                            if let Err(err) = sessions[spec.lane_idx]
                                .encode_gpu_ple_layer_capture_at(enc_seg, layer_idx, ckpt.capture)
                            {
                                capture_err = Some(err);
                            }
                        }
                        Ok(())
                    },
                )?;
                if let Some(err) = capture_err {
                    return Err(err);
                }
            } else {
                encode_ple_residual_gpu(
                    enc,
                    &ple_gpu.weights,
                    spec.rows,
                    &in_view,
                    &emb_view,
                    &ple_state.conv_state,
                    &out_view,
                    ple_scratch,
                )?;
            }
            if speculative_deferred && ple_state.conv_state_len > 0 {
                let backup = ple_state.spec_backup.as_ref().ok_or_else(|| {
                    Qwen4ModelError::InvalidSession(format!(
                        "missing PLE speculative backup at layer {layer_idx}"
                    ))
                })?;
                let src_nc = self.device.buffer_view(
                    &ple_scratch.normed_conv,
                    0,
                    spec.rows * hc_row_bytes,
                )?;
                let dst_nc = self.device.buffer_view(
                    &backup.staged_normed_conv,
                    0,
                    spec.rows * hc_row_bytes,
                )?;
                encode_copy_f32(enc, &src_nc, &dst_nc, spec.rows * hc_hidden)?;
            }
        }
        *hyper_in_b = !*hyper_in_b;
        *normed_ready = false;
        *norm_f16 = None;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_decoder_layer_body(
        &self,
        enc: &Encoder<'_>,
        layer_idx: usize,
        sessions: &[&mut Qwen4Session],
        lane_specs: &[LaneRunSpec],
        total_rows: usize,
        prefer_w4a8: bool,
        use_hc_f16: bool,
        use_bf16_pipeline: bool,
        last_only: bool,
        speculative_deferred: bool,
        hyper_in_b: &mut bool,
        normed_ready: &mut bool,
        norm_f16: &mut Option<StagedAct>,
        dense_qsa_topk_ready: &mut bool,
        in_loop_checkpoints: &[Qwen4InLoopCheckpoint<'_>],
        fused_gdn_conv_flip_layers: &mut Vec<usize>,
    ) -> Result<(), Qwen4ModelError> {
        let h = self.config.text.hidden_size;
        let hc_count = self.config.text.hc_count;
        let rms_norm_eps = self.config.text.rms_norm_eps;
        let mixed_f16_dst = if use_hc_f16 {
            Some((
                &self.scratch.linear_activation,
                &self.scratch.linear_row_sums,
            ))
        } else {
            None
        };
        let hc_w4a8_scratch = prefer_w4a8
            .then(|| {
                self.scratch
                    .w4a8_codes
                    .as_ref()
                    .zip(self.scratch.w4a8_scales.as_ref())
            })
            .flatten();
        let layer = &self.layers[layer_idx];

        let need_attn_mixed_f32 = self.attn_needs_f32_mixed(
            &layer.attn,
            layer_idx,
            lane_specs,
            total_rows,
            prefer_w4a8,
            use_bf16_pipeline,
            speculative_deferred,
            enc,
        );
        // Attention HC mix (single-output BF16 on M > 16 prefill when supported, W4A16 on M <= 16).
        let attn_mixed_act = {
            let h_cur = if *hyper_in_b {
                &self.scratch.hyper_b
            } else {
                &self.scratch.hyper_a
            };
            encode_hc_mix_prefill_with_options(
                enc,
                &layer.attn_hc,
                total_rows,
                h_cur,
                &self.scratch.mixed,
                Some(&self.scratch.inject_w),
                &self.scratch.hc_scratch,
                *normed_ready,
                norm_f16.take(),
                prefer_w4a8,
                hc_w4a8_scratch,
                mixed_f16_dst,
                use_bf16_pipeline.then_some((&self.scratch.mixed_bf16, need_attn_mixed_f32)),
            )?
        };
        if let Some(cap) = self
            .external_capture
            .as_ref()
            .filter(|c| c.enabled && total_rows <= c.max_rows)
        {
            let bytes = total_rows * h * size_of::<f32>();
            for (slot_idx, &cap_layer) in cap.layer_ids.iter().enumerate() {
                if cap_layer + 1 == layer_idx {
                    let src_view = self.device.buffer_view(&self.scratch.mixed, 0, bytes)?;
                    let dst_view = self.device.buffer_view(&cap.slots[slot_idx], 0, bytes)?;
                    encode_copy_f32(enc, &src_view, &dst_view, total_rows * h)?;
                }
            }
        }

        // Pre-resolve the MLP HC norm target so `attn_branch` is only emitted in BF16 when
        // `hc_inject_scale_add_rmsnorm_bf16` will immediately consume it.
        let mlp_norm_target = use_hc_f16
            .then(|| {
                layer.mlp_hc.preferred_norm_target(
                    total_rows,
                    use_bf16_pipeline,
                    prefer_w4a8,
                    hc_w4a8_scratch.is_some(),
                    enc,
                    &self.scratch.hc_scratch,
                )
            })
            .flatten();
        let want_bf16_attn_branch =
            matches!(mlp_norm_target, Some(HcNormF16Target::RawBf16 { .. }));

        // Attention branch (GDN or QSA) — zero GPU->CPU syncs across all layers.
        let attn_branch_is_bf16 = match &layer.attn {
            LayerAttnGpuWeights::Gdn(gdn) => self.encode_gdn_layer(
                enc,
                gdn,
                sessions,
                layer_idx,
                lane_specs,
                total_rows,
                prefer_w4a8,
                speculative_deferred,
                attn_mixed_act,
                want_bf16_attn_branch,
                in_loop_checkpoints,
                fused_gdn_conv_flip_layers,
            )?,
            LayerAttnGpuWeights::Qsa(qsa) => self.encode_qsa_layer(
                enc,
                qsa,
                sessions,
                layer_idx,
                lane_specs,
                total_rows,
                prefer_w4a8,
                speculative_deferred,
                attn_mixed_act,
                dense_qsa_topk_ready,
                want_bf16_attn_branch,
            )?,
        };

        // Attention HC inject fused with MLP HC grouped_rmsnorm.
        {
            let (h_in, h_out) = if *hyper_in_b {
                (&self.scratch.hyper_b, &self.scratch.hyper_a)
            } else {
                (&self.scratch.hyper_a, &self.scratch.hyper_b)
            };
            *norm_f16 = encode_hc_inject_and_rmsnorm_ext(
                enc,
                total_rows,
                hc_count,
                h,
                rms_norm_eps,
                0,
                attn_branch_is_bf16,
                h_in,
                &self.scratch.attn_branch,
                &self.scratch.inject_w,
                &layer.mlp_hc.hc_norm_one_centered,
                h_out,
                &self.scratch.hc_scratch.normed,
                mlp_norm_target,
            )?;
            *hyper_in_b = !*hyper_in_b;
            *normed_ready = true;
        }

        // MLP HC mix (keep FP32 `mixed` populated for routed MoE experts while emitting `mixed_bf16`
        // for router + shared expert in the same pass).
        let mlp_mixed_act = {
            let h_cur = if *hyper_in_b {
                &self.scratch.hyper_b
            } else {
                &self.scratch.hyper_a
            };
            encode_hc_mix_prefill_with_options(
                enc,
                &layer.mlp_hc,
                total_rows,
                h_cur,
                &self.scratch.mixed,
                Some(&self.scratch.inject_w),
                &self.scratch.hc_scratch,
                *normed_ready,
                norm_f16.take(),
                prefer_w4a8,
                hc_w4a8_scratch,
                mixed_f16_dst,
                use_bf16_pipeline.then_some((&self.scratch.mixed_bf16, true)),
            )?
        };

        // MoE + sigmoid-gated shared expert.
        let mlp_bf16_rows = self.encode_moe_layer(
            enc,
            &layer.mlp,
            total_rows,
            prefer_w4a8,
            speculative_deferred,
            mlp_mixed_act,
        )?;

        // MLP HC inject fused with next layer's attn_hc (or final mixer) norm when no PLE intervenes.
        {
            let (h_in, h_out) = if *hyper_in_b {
                (&self.scratch.hyper_b, &self.scratch.hyper_a)
            } else {
                (&self.scratch.hyper_a, &self.scratch.hyper_b)
            };
            let mlp_src = if mlp_bf16_rows > 0 {
                &self.scratch.moe_ws.expert_y
            } else {
                &self.scratch.mlp_branch
            };
            let next_hc: Option<&HcGpuWeights> = if layer_idx + 1 < self.layers.len() {
                if self.layers[layer_idx + 1].ple.is_some() {
                    None
                } else {
                    Some(&self.layers[layer_idx + 1].attn_hc)
                }
            } else if last_only && total_rows > 1 {
                None
            } else {
                Some(&self.hyper_connection_mixer)
            };
            if let Some(nhc) = next_hc {
                let norm_f16_target = use_hc_f16
                    .then(|| {
                        nhc.preferred_norm_target(
                            total_rows,
                            use_bf16_pipeline && mlp_bf16_rows == 0,
                            prefer_w4a8,
                            hc_w4a8_scratch.is_some(),
                            enc,
                            &self.scratch.hc_scratch,
                        )
                    })
                    .flatten();
                *norm_f16 = encode_hc_inject_and_rmsnorm_ext(
                    enc,
                    total_rows,
                    hc_count,
                    h,
                    rms_norm_eps,
                    mlp_bf16_rows,
                    false,
                    h_in,
                    mlp_src,
                    &self.scratch.inject_w,
                    &nhc.hc_norm_one_centered,
                    h_out,
                    &self.scratch.hc_scratch.normed,
                    norm_f16_target,
                )?;
                *normed_ready = true;
            } else {
                encode_hc_inject_bf16_rows(
                    enc,
                    total_rows,
                    hc_count,
                    h,
                    mlp_bf16_rows,
                    h_in,
                    mlp_src,
                    &self.scratch.inject_w,
                    h_out,
                )?;
                *normed_ready = false;
                *norm_f16 = None;
            }
            *hyper_in_b = !*hyper_in_b;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn attn_needs_f32_mixed(
        &self,
        attn: &LayerAttnGpuWeights,
        layer_idx: usize,
        lane_specs: &[LaneRunSpec],
        total_rows: usize,
        prefer_w4a8: bool,
        use_bf16_pipeline: bool,
        speculative_deferred: bool,
        enc: &Encoder<'_>,
    ) -> bool {
        if !use_bf16_pipeline || speculative_deferred || total_rows <= 16 {
            return true;
        }
        if self.external_capture.as_ref().is_some_and(|c| {
            c.enabled
                && total_rows <= c.max_rows
                && c.layer_ids.iter().any(|&cap| cap + 1 == layer_idx)
        }) {
            return true;
        }
        let text = &self.config.text;
        let h = text.hidden_size;
        if !h.is_multiple_of(64) || !enc.supports_w4a8_mxu() {
            return true;
        }
        let has_w4a8 = self.scratch.w4a8_codes.is_some() && self.scratch.w4a8_scales.is_some();
        match attn {
            LayerAttnGpuWeights::Gdn(gdn) => {
                let dk = text.linear_key_head_dim;
                let dv = text.linear_value_head_dim;
                let hv = text.linear_num_value_heads;
                let val_dim = hv * dv;
                let conv_dim = text.gdn_conv_dim();
                let qzba_cols = conv_dim + val_dim + 2 * hv;
                let mxu_w4a8_ok = prefer_w4a8
                    && has_w4a8
                    && text.output_gate_type == OutputGateType::Sigmoid
                    && dk == 128
                    && dv == 128
                    && val_dim.is_multiple_of(64)
                    && qzba_cols.is_multiple_of(4)
                    && gdn.qzba_mxu.is_some()
                    && matches!(gdn.out_proj, GpuLinearWeight::MxuQ4(_));
                let planar_bf16_ok = text.output_gate_type == OutputGateType::Sigmoid
                    && dk == 128
                    && dv == 128
                    && val_dim.is_multiple_of(64)
                    && conv_dim.is_multiple_of(4)
                    && hv.is_multiple_of(4)
                    && self
                        .device
                        .max_threads_per_threadgroup(
                            PLANAR_SIBLING_MATMUL_TENSOR_BF16A_BF16_M64_KERNEL,
                        )
                        .is_some()
                    && self
                        .device
                        .max_threads_per_threadgroup(GDN_NORM_SIGMOID_TO_BF16_KERNEL)
                        .is_some()
                    && as_planar_sibling_weight(&gdn.in_proj_qkv, gdn.in_proj_qkv_planar.as_ref())
                        .is_some()
                    && as_planar_sibling_weight(&gdn.in_proj_z, gdn.in_proj_z_planar.as_ref())
                        .is_some()
                    && as_planar_sibling_weight(&gdn.in_proj_b, gdn.in_proj_b_planar.as_ref())
                        .is_some()
                    && as_planar_sibling_weight(&gdn.in_proj_a, gdn.in_proj_a_planar.as_ref())
                        .is_some()
                    && self.can_consume_raw_bf16(
                        &gdn.out_proj,
                        gdn.out_proj_planar.as_ref(),
                        total_rows,
                        prefer_w4a8,
                        false,
                        enc,
                    );
                !(mxu_w4a8_ok || planar_bf16_ok)
            }
            LayerAttnGpuWeights::Qsa(qsa) => {
                let block_topk = qsa.indexer_cfg.block_topk();
                let compress_ratio = qsa.indexer_cfg.compress_ratio;
                let any_sparse = lane_specs.iter().any(|sp| {
                    let ab = if sp.tree_anc_masks.is_some() {
                        sp.old_seq_len / compress_ratio
                    } else {
                        (sp.old_seq_len + sp.rows) / compress_ratio
                    };
                    ab > block_topk
                });
                let idx_q_bf16_ok = !any_sparse
                    || (lane_specs.len() == 1
                        && lane_specs[0].row_offset == 0
                        && lane_specs[0].rows == total_rows
                        && self.can_consume_raw_bf16(
                            &qsa.index_q_proj,
                            qsa.index_q_proj_planar.as_ref(),
                            total_rows,
                            prefer_w4a8,
                            false,
                            enc,
                        ));
                let mxu_w4a8_ok = total_rows >= 32
                    && prefer_w4a8
                    && has_w4a8
                    && qsa.qkv_idx_mxu.is_some()
                    && self
                        .device
                        .max_threads_per_threadgroup(metal::nn::SPLIT4_BF16_TO_F32_KERNEL)
                        .is_some();
                let planar_siblings_ok = self
                    .device
                    .max_threads_per_threadgroup(PLANAR_SIBLING_MATMUL_TENSOR_BF16A_M64_KERNEL)
                    .is_some()
                    && as_planar_sibling_weight(&qsa.q_proj, qsa.q_proj_planar.as_ref()).is_some()
                    && as_planar_sibling_weight(&qsa.k_proj, qsa.k_proj_planar.as_ref()).is_some()
                    && as_planar_sibling_weight(&qsa.v_proj, qsa.v_proj_planar.as_ref()).is_some()
                    && as_planar_sibling_weight(
                        &qsa.index_k_proj,
                        qsa.index_k_proj_planar.as_ref(),
                    )
                    .is_some();
                !(idx_q_bf16_ok && (mxu_w4a8_ok || planar_siblings_ok))
            }
        }
    }

    fn can_consume_raw_bf16(
        &self,
        weight: &GpuLinearWeight,
        planar: Option<&PlanarAffineWeight>,
        rows: usize,
        prefer_w4a8: bool,
        require_bf16_out: bool,
        enc: &Encoder<'_>,
    ) -> bool {
        if rows <= 16 || !enc.supports_w4a8_mxu() {
            return false;
        }
        if let Some(pl) = planar {
            return pl.shape().1.is_multiple_of(64);
        }
        let has_w4a8 = self.scratch.w4a8_codes.is_some() && self.scratch.w4a8_scales.is_some();
        match weight {
            GpuLinearWeight::AffineG64(a) => {
                a.bits == QuantBits::Q8
                    && prefer_w4a8
                    && rows > 32
                    && has_w4a8
                    && a.in_features.is_multiple_of(64)
            }
            GpuLinearWeight::Bf16 { in_features, .. } => {
                !require_bf16_out
                    && enc.supports_bf16_tensor_matmul()
                    && in_features.is_multiple_of(16)
            }
            GpuLinearWeight::MxuQ4(mxu) => {
                prefer_w4a8 && has_w4a8 && mxu.in_features.is_multiple_of(64)
            }
            GpuLinearWeight::PlanarBf16(w) => w.in_features.is_multiple_of(64),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_model_linear_raw_bf16(
        &self,
        enc: &Encoder<'_>,
        rows: usize,
        weight: &GpuLinearWeight,
        planar: Option<&PlanarAffineWeight>,
        bf16_act: &RawBf16Act,
        out: &Buffer,
        prefer_w4a8: bool,
        want_bf16_out: bool,
    ) -> Result<bool, Qwen4ModelError> {
        let w4a8_scratch = LinearScratch::new()
            .with_w4a8_codes(self.scratch.w4a8_codes.as_ref())
            .with_mxu_or_w4a8_scales(self.scratch.w4a8_scales.as_ref());
        if let Some(pl) = planar {
            let (out_f, in_f) = pl.shape();
            if in_f.is_multiple_of(64) && enc.supports_w4a8_mxu() {
                let lw = match pl {
                    PlanarAffineWeight::Q6(w) => LinearWeight::Q6G64Planar(w),
                    PlanarAffineWeight::Q8(w) => LinearWeight::Q8G64Planar(w),
                    PlanarAffineWeight::Bf16(w) => LinearWeight::Bf16Planar(w),
                };
                let output_format = if want_bf16_out {
                    OutputFormat::Bf16
                } else {
                    OutputFormat::F32
                };
                encode_linear_typed(
                    enc,
                    LinearParams {
                        rows,
                        out_features: out_f,
                        in_features: in_f,
                        output_format,
                        prefer_w4a8,
                    },
                    LinearInput::RawBf16(bf16_act.clone()),
                    lw,
                    out,
                    w4a8_scratch,
                )?;
                return Ok(want_bf16_out);
            }
        }
        match weight {
            GpuLinearWeight::AffineG64(a)
                if a.bits == QuantBits::Q8
                    && prefer_w4a8
                    && rows > 32
                    && a.in_features.is_multiple_of(64)
                    && self.scratch.w4a8_codes.is_some()
                    && self.scratch.w4a8_scales.is_some()
                    && enc.supports_w4a8_mxu() =>
            {
                let output_format = if want_bf16_out {
                    OutputFormat::Bf16
                } else {
                    OutputFormat::F32
                };
                encode_linear_typed(
                    enc,
                    LinearParams {
                        rows,
                        out_features: a.out_features,
                        in_features: a.in_features,
                        output_format,
                        prefer_w4a8: true,
                    },
                    LinearInput::RawBf16(bf16_act.clone()),
                    LinearWeight::Q8G64 {
                        packed: &a.weight,
                        scales: &a.scales,
                        biases: &a.biases,
                    },
                    out,
                    w4a8_scratch,
                )?;
                Ok(want_bf16_out)
            }
            GpuLinearWeight::Bf16 {
                out_features,
                in_features,
                weight: w,
            } if rows > 1
                && enc.supports_bf16_tensor_matmul()
                && in_features.is_multiple_of(16)
                && bf16_act.zero_padded_rows() >= rows.div_ceil(64) * 64 =>
            {
                encode_linear_typed(
                    enc,
                    LinearParams::f32_out(rows, *out_features, *in_features),
                    LinearInput::RawBf16(bf16_act.clone()),
                    LinearWeight::Bf16 { weight: w },
                    out,
                    LinearScratch::new(),
                )?;
                Ok(false)
            }
            GpuLinearWeight::PlanarBf16(w)
                if w.in_features.is_multiple_of(64) && enc.supports_w4a8_mxu() =>
            {
                let output_format = if want_bf16_out {
                    OutputFormat::Bf16
                } else {
                    OutputFormat::F32
                };
                encode_linear_typed(
                    enc,
                    LinearParams {
                        rows,
                        out_features: w.out_features,
                        in_features: w.in_features,
                        output_format,
                        prefer_w4a8,
                    },
                    LinearInput::RawBf16(bf16_act.clone()),
                    LinearWeight::Bf16Planar(w),
                    out,
                    LinearScratch::new(),
                )?;
                Ok(want_bf16_out)
            }
            GpuLinearWeight::MxuQ4(mxu)
                if prefer_w4a8
                    && rows > 16
                    && mxu.in_features.is_multiple_of(64)
                    && self.scratch.w4a8_codes.is_some()
                    && self.scratch.w4a8_scales.is_some()
                    && enc.supports_w4a8_mxu() =>
            {
                let codes = self.scratch.w4a8_codes.as_ref().expect("checked Some");
                let scales = self.scratch.w4a8_scales.as_ref().expect("checked Some");
                let i8_act = encode_bf16_to_i8_g64_typed(enc, bf16_act, codes, scales)?;
                encode_q4_matmul_w4a8_mxu(
                    enc,
                    rows,
                    mxu.in_features,
                    i8_act.codes(),
                    i8_act.scales(),
                    mxu,
                    out,
                    0,
                    None,
                    if want_bf16_out {
                        MxuEpilogue::Bf16
                    } else {
                        MxuEpilogue::F32
                    },
                    MxuSchedule::Auto,
                )?;
                Ok(want_bf16_out)
            }
            _ => Err(Qwen4ModelError::InvalidShape {
                context: "encode_model_linear_raw_bf16",
                detail: "weight cannot consume RawBf16Act directly".to_owned(),
            }),
        }
    }

    /// Encode conv1d + Q/K norm + GDN recurrence for one contiguous segment
    /// `[seg_start .. seg_start + seg_rows)` from strided BF16 `gdn_qzba_bf16`
    /// into FP32 `gdn_delta_out`, handling both `seg_rows >= 16` (direct BF16
    /// strided prep) and short `1 <= seg_rows < 16` segments (`split4 + conv1d + gdn_step`).
    /// Return `true` when every non-empty segment in `0..total_rows`
    /// partitioned by `in_loop_checkpoints` has `seg_rows >= 64` (the physical
    /// `gdn_wy_scan_tensor_c64` block width), allowing segmented in-loop GDN
    /// prefill to write BF16 `gdn_delta_out` identically to unsplit prefill.
    fn all_in_loop_gdn_segments_support_wy_bf16(
        total_rows: usize,
        in_loop_checkpoints: &[Qwen4InLoopCheckpoint<'_>],
    ) -> bool {
        let mut seg_start = 0usize;
        for ckpt in in_loop_checkpoints {
            let seg_rows = ckpt.row_end.saturating_sub(seg_start);
            if seg_rows < 64 {
                return false;
            }
            seg_start = ckpt.row_end;
        }
        seg_start == total_rows || (total_rows - seg_start) >= 64
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_gdn_bf16_strided_segment_prep_and_step(
        &self,
        enc: &Encoder<'_>,
        gdn: &GdnGpuWeights,
        gdn_state: &GdnSessionState,
        seg_start: usize,
        seg_rows: usize,
        qzba_cols: usize,
        wy_bf16_out: bool,
    ) -> Result<(), Qwen4ModelError> {
        let text = &self.config.text;
        let hk = text.linear_num_key_heads;
        let hv = text.linear_num_value_heads;
        let dk = text.linear_key_head_dim;
        let dv = text.linear_value_head_dim;
        let key_dim = hk * dk;
        let val_dim = hv * dv;
        let conv_dim = text.gdn_conv_dim();

        let qzba_row_bytes = qzba_cols * size_of::<u16>();
        let conv_row_bytes = conv_dim * size_of::<f32>();
        let gate_row_bytes = hv * size_of::<f32>();
        let val_row_bytes = val_dim * size_of::<f32>();
        let delta_elem_bytes = if wy_bf16_out {
            size_of::<u16>()
        } else {
            size_of::<f32>()
        };
        let delta_row_bytes = val_dim * delta_elem_bytes;

        let qzba_v = self.device.buffer_view(
            &self.scratch.gdn_qzba_bf16,
            seg_start * qzba_row_bytes,
            seg_rows * qzba_row_bytes,
        )?;
        let conv_v = self.device.buffer_view(
            &self.scratch.gdn_conv_out,
            seg_start * conv_row_bytes,
            seg_rows * conv_row_bytes,
        )?;
        let g_v = self.device.buffer_view(
            &self.scratch.gdn_g,
            seg_start * gate_row_bytes,
            seg_rows * gate_row_bytes,
        )?;
        let b_v = self.device.buffer_view(
            &self.scratch.gdn_beta,
            seg_start * gate_row_bytes,
            seg_rows * gate_row_bytes,
        )?;
        let delta_v = self.device.buffer_view(
            &self.scratch.gdn_delta_out,
            seg_start * delta_row_bytes,
            seg_rows * delta_row_bytes,
        )?;

        if seg_rows >= 16 {
            let prep_ok = encode_gdn_bf16_strided_prep_norm_zskip(
                enc,
                seg_rows,
                conv_dim,
                val_dim,
                hv,
                hk,
                &qzba_v,
                &gdn.conv1d_weight_bf16,
                &gdn.a_log,
                &gdn.dt_bias,
                gdn_state.active_conv_state(),
                &conv_v,
                &g_v,
                &b_v,
            )?;
            if !prep_ok {
                return Err(Qwen4ModelError::InvalidShape {
                    context: "encode_gdn_bf16_strided_segment_prep_and_step",
                    detail: "gdn_bf16_strided_prep_norm_zskip rejected shape".to_owned(),
                });
            }
        } else {
            let qkv_v = self.device.buffer_view(
                &self.scratch.gdn_qkv,
                seg_start * conv_row_bytes,
                seg_rows * conv_row_bytes,
            )?;
            let z_v = self.device.buffer_view(
                &self.scratch.gdn_z,
                seg_start * val_row_bytes,
                seg_rows * val_row_bytes,
            )?;
            let b_raw_v = self.device.buffer_view(
                &self.scratch.gdn_b,
                seg_start * gate_row_bytes,
                seg_rows * gate_row_bytes,
            )?;
            let a_raw_v = self.device.buffer_view(
                &self.scratch.gdn_a,
                seg_start * gate_row_bytes,
                seg_rows * gate_row_bytes,
            )?;
            encode_split4_bf16_to_f32(
                enc,
                seg_rows,
                [conv_dim, val_dim, hv, hv],
                &qzba_v,
                [&qkv_v, &z_v, &b_raw_v, &a_raw_v],
            )?;
            enc.bind(0, &a_raw_v);
            enc.bind(1, &b_raw_v);
            enc.bind(2, &gdn.a_log);
            enc.bind(3, &gdn.dt_bias);
            enc.bind(4, &g_v);
            enc.bind(5, &b_v);
            enc.set_u32x2(6, [seg_rows as u32, hv as u32]);
            enc.dispatch(GDN_GATES_KERNEL, seg_rows * hv, 1, 1)?;

            encode_conv1d_silu(
                enc,
                &self.scratch.gdn_qkv,
                seg_start * conv_row_bytes,
                &gdn.conv1d_weight_bf16,
                &self.scratch.gdn_conv_out,
                seg_start * conv_row_bytes,
                gdn_state.active_conv_state(),
                seg_rows,
                conv_dim,
            )?;
            if !encode_normalize_qk_warp_any_rows(
                enc, &conv_v, seg_rows, hk, dk, conv_dim, key_dim,
            )? {
                enc.bind(0, &conv_v);
                enc.bind_at(1, &conv_v, key_dim * size_of::<f32>());
                enc.set_u32x4(2, [seg_rows as u32, hk as u32, dk as u32, conv_dim as u32]);
                enc.set_f32x2(3, [(dk as f32).powf(-0.5), 1e-6]);
                enc.dispatch(NORMALIZE_QK_KERNEL, seg_rows, hk, 1)?;
            }
        }

        let seg_shape = GdnStepShape::new(seg_rows, hv, dv, dk, hk, key_dim)?;
        if wy_bf16_out && (seg_rows < 64 || !supports_gdn_wy_tensor_prefill(seg_shape)) {
            return Err(Qwen4ModelError::InvalidShape {
                context: "encode_gdn_bf16_strided_segment_prep_and_step",
                detail: format!(
                    "wy_bf16_out requires seg_rows >= 64 and WY tensor prefill support, got seg_rows={seg_rows}"
                ),
            });
        }
        if seg_rows >= 64 && supports_gdn_wy_tensor_prefill(seg_shape) {
            encode_gdn_wy_tensor_prefill_ext(
                enc,
                seg_shape,
                &conv_v,
                &g_v,
                &b_v,
                &gdn_state.recurrent_state,
                &delta_v,
                wy_bf16_out,
                &self.scratch.gdn_wy_workspace,
            )?;
        } else {
            encode_gdn_step(
                enc,
                seg_shape,
                &conv_v,
                &g_v,
                &b_v,
                &gdn_state.recurrent_state,
                &delta_v,
            )?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_gdn_layer(
        &self,
        enc: &Encoder<'_>,
        gdn: &GdnGpuWeights,
        sessions: &[&mut Qwen4Session],
        layer_idx: usize,
        lane_specs: &[LaneRunSpec],
        total_rows: usize,
        prefer_w4a8: bool,
        speculative_deferred: bool,
        mixed_act: Option<StagedAct>,
        want_bf16_branch: bool,
        in_loop_checkpoints: &[Qwen4InLoopCheckpoint<'_>],
        fused_gdn_conv_flip_layers: &mut Vec<usize>,
    ) -> Result<bool, Qwen4ModelError> {
        let has_in_loop =
            !speculative_deferred && lane_specs.len() == 1 && !in_loop_checkpoints.is_empty();
        let text = &self.config.text;
        let h = text.hidden_size;
        let hk = text.linear_num_key_heads;
        let hv = text.linear_num_value_heads;
        let dk = text.linear_key_head_dim;
        let dv = text.linear_value_head_dim;
        let key_dim = hk * dk;
        let val_dim = hv * dv;
        let conv_dim = text.gdn_conv_dim();

        // Fast Path A: Single-token (`total_rows == 1`) fused decode.
        if !speculative_deferred
            && total_rows == 1
            && lane_specs.len() == 1
            && text.output_gate_type == OutputGateType::Sigmoid
            && dk == 128
            && dv == 128
            && conv_dim.is_multiple_of(4)
            && key_dim.is_multiple_of(4)
            && val_dim.is_multiple_of(4)
        {
            let gdn_state = match &sessions[lane_specs[0].lane_idx].layers[layer_idx] {
                LayerSessionState::Gdn(s) => s,
                LayerSessionState::Qsa(_) => {
                    return Err(Qwen4ModelError::InvalidSession(format!(
                        "layer {layer_idx} session state mismatch (expected GDN)"
                    )));
                }
            };
            let prep_shape = GdnDecodePrepShape::new(conv_dim, hv, hk, dk, 1e-6)?;
            let step_shape = GdnStepShape::new(1, hv, dv, dk, hk, key_dim)?;

            if let Some(ref qzba) = gdn.qzba_mxu {
                if hv.is_multiple_of(4) {
                    encode_q4_gemv_mxu(
                        enc,
                        1,
                        h,
                        &self.scratch.mixed,
                        qzba,
                        &self.scratch.gdn_qzba_row1,
                        0,
                        None,
                        MxuEpilogue::F32,
                    )?;
                    let qkv_bytes = conv_dim * size_of::<f32>();
                    let z_bytes = val_dim * size_of::<f32>();
                    let gate_bytes = hv * size_of::<f32>();
                    let qkv_view =
                        self.device
                            .buffer_view(&self.scratch.gdn_qzba_row1, 0, qkv_bytes)?;
                    let z_view =
                        self.device
                            .buffer_view(&self.scratch.gdn_qzba_row1, qkv_bytes, z_bytes)?;
                    let b_view = self.device.buffer_view(
                        &self.scratch.gdn_qzba_row1,
                        qkv_bytes + z_bytes,
                        gate_bytes,
                    )?;
                    let a_view = self.device.buffer_view(
                        &self.scratch.gdn_qzba_row1,
                        qkv_bytes + z_bytes + gate_bytes,
                        gate_bytes,
                    )?;
                    encode_gdn_decode_prep_f32(
                        enc,
                        prep_shape,
                        &qkv_view,
                        &a_view,
                        &b_view,
                        &gdn.conv1d_weight_bf16,
                        &gdn.a_log,
                        &gdn.dt_bias,
                        &self.scratch.gdn_conv_out,
                        gdn_state.active_conv_state(),
                        &self.scratch.gdn_g,
                        &self.scratch.gdn_beta,
                    )?;
                    if dk == 128 && dv.is_multiple_of(16) {
                        encode_gdn_step_batched8_r1_f32(
                            enc,
                            step_shape,
                            &[0],
                            1,
                            &self.scratch.gdn_conv_out,
                            &self.scratch.gdn_g,
                            &self.scratch.gdn_beta,
                            &[&gdn_state.recurrent_state],
                            &self.scratch.gdn_delta_out,
                        )?;
                    } else {
                        encode_gdn_step(
                            enc,
                            step_shape,
                            &self.scratch.gdn_conv_out,
                            &self.scratch.gdn_g,
                            &self.scratch.gdn_beta,
                            &gdn_state.recurrent_state,
                            &self.scratch.gdn_delta_out,
                        )?;
                    }
                    encode_gdn_norm_sigmoid_f32(
                        enc,
                        1,
                        hv,
                        dv,
                        text.rms_norm_eps,
                        &self.scratch.gdn_delta_out,
                        &z_view,
                        None,
                        &gdn.norm_weight,
                        &self.scratch.gdn_gated,
                    )?;
                    self.encode_model_linear(
                        enc,
                        1,
                        &gdn.out_proj,
                        &self.scratch.gdn_gated,
                        &self.scratch.attn_branch,
                        prefer_w4a8,
                    )?;
                    return Ok(false);
                }
            }

            self.encode_model_linear_siblings(
                enc,
                1,
                &self.scratch.mixed,
                &[
                    (&gdn.in_proj_qkv, &self.scratch.gdn_qkv),
                    (&gdn.in_proj_z, &self.scratch.gdn_z),
                    (&gdn.in_proj_a, &self.scratch.gdn_a),
                    (&gdn.in_proj_b, &self.scratch.gdn_b),
                ],
                prefer_w4a8,
            )?;
            encode_gdn_decode_prep_f32(
                enc,
                prep_shape,
                &self.scratch.gdn_qkv,
                &self.scratch.gdn_a,
                &self.scratch.gdn_b,
                &gdn.conv1d_weight_bf16,
                &gdn.a_log,
                &gdn.dt_bias,
                &self.scratch.gdn_conv_out,
                gdn_state.active_conv_state(),
                &self.scratch.gdn_g,
                &self.scratch.gdn_beta,
            )?;
            if dk == 128 && dv.is_multiple_of(16) {
                encode_gdn_step_batched8_r1_f32(
                    enc,
                    step_shape,
                    &[0],
                    1,
                    &self.scratch.gdn_conv_out,
                    &self.scratch.gdn_g,
                    &self.scratch.gdn_beta,
                    &[&gdn_state.recurrent_state],
                    &self.scratch.gdn_delta_out,
                )?;
            } else {
                encode_gdn_step(
                    enc,
                    step_shape,
                    &self.scratch.gdn_conv_out,
                    &self.scratch.gdn_g,
                    &self.scratch.gdn_beta,
                    &gdn_state.recurrent_state,
                    &self.scratch.gdn_delta_out,
                )?;
            }
            encode_gdn_norm_sigmoid_f32(
                enc,
                1,
                hv,
                dv,
                text.rms_norm_eps,
                &self.scratch.gdn_delta_out,
                &self.scratch.gdn_z,
                None,
                &gdn.norm_weight,
                &self.scratch.gdn_gated,
            )?;
            self.encode_model_linear(
                enc,
                1,
                &gdn.out_proj,
                &self.scratch.gdn_gated,
                &self.scratch.attn_branch,
                prefer_w4a8,
            )?;
            return Ok(false);
        }

        // Fast Path A2: Multi-lane single-token batched decode (`total_rows >= 2`, `spec.rows == 1`)
        // using fused `qzba_mxu` + strided BF16 `gdn_decode_prep` + `gdn_norm_sigmoid_to_f16_g64_zstrided`.
        if !speculative_deferred
            && total_rows >= 2
            && lane_specs.iter().all(|s| s.rows == 1)
            && text.output_gate_type == OutputGateType::Sigmoid
            && dk == 128
            && dv == 128
            && h.is_multiple_of(64)
            && val_dim.is_multiple_of(64)
            && conv_dim.is_multiple_of(4)
            && enc.supports_w4a8_mxu()
        {
            if let (Some(ref qzba), GpuLinearWeight::MxuQ4(ref out_mxu)) =
                (&gdn.qzba_mxu, &gdn.out_proj)
            {
                let qzba_cols = conv_dim + val_dim + 2 * hv;
                if qzba_cols.is_multiple_of(4) {
                    let prep_shape = GdnDecodePrepShape::new(conv_dim, hv, hk, dk, 1e-6)?;
                    let step_shape = GdnStepShape::new(1, hv, dv, dk, hk, key_dim)?;
                    let mxu_act = match mixed_act {
                        Some(StagedAct::MxuG64(act))
                            if act.rows() == total_rows && act.cols() == h =>
                        {
                            act
                        }
                        _ => encode_f32_to_f16_g64_into(
                            enc,
                            total_rows,
                            h,
                            &self.scratch.mixed,
                            &self.scratch.linear_activation,
                            &self.scratch.linear_row_sums,
                        )?,
                    };
                    encode_q4_matmul_w4a16_mxu(
                        enc,
                        total_rows,
                        h,
                        mxu_act.half(),
                        mxu_act.scales(),
                        qzba,
                        &self.scratch.gdn_qzba_bf16,
                        0,
                        None,
                        MxuEpilogue::Bf16,
                    )?;
                    for batch in lane_specs.chunks(MAX_GDN_BATCHED_DECODE_LANES) {
                        let mut row_indices = [0usize; MAX_GDN_BATCHED_DECODE_LANES];
                        let mut conv_states: Vec<&Buffer> = Vec::with_capacity(batch.len());
                        let mut rec_states: Vec<&Buffer> = Vec::with_capacity(batch.len());
                        for (idx, spec) in batch.iter().enumerate() {
                            let gdn_state = match &sessions[spec.lane_idx].layers[layer_idx] {
                                LayerSessionState::Gdn(s) => s,
                                LayerSessionState::Qsa(_) => {
                                    return Err(Qwen4ModelError::InvalidSession(format!(
                                        "layer {layer_idx} session state mismatch (expected GDN)"
                                    )));
                                }
                            };
                            row_indices[idx] = spec.row_offset;
                            conv_states.push(gdn_state.active_conv_state());
                            rec_states.push(&gdn_state.recurrent_state);
                        }
                        encode_gdn_decode_prep_bf16_batched8_f32(
                            enc,
                            prep_shape,
                            &row_indices[..batch.len()],
                            total_rows,
                            val_dim,
                            &self.scratch.gdn_qzba_bf16,
                            &gdn.conv1d_weight_bf16,
                            &gdn.a_log,
                            &gdn.dt_bias,
                            &conv_states,
                            &self.scratch.gdn_conv_out,
                            &self.scratch.gdn_g,
                            &self.scratch.gdn_beta,
                        )?;
                        encode_gdn_step_batched8_r1_f32(
                            enc,
                            step_shape,
                            &row_indices[..batch.len()],
                            total_rows,
                            &self.scratch.gdn_conv_out,
                            &self.scratch.gdn_g,
                            &self.scratch.gdn_beta,
                            &rec_states,
                            &self.scratch.gdn_delta_out,
                        )?;
                    }
                    encode_gdn_norm_sigmoid_to_f16_g64_zstrided(
                        enc,
                        total_rows,
                        hv,
                        dv,
                        text.rms_norm_eps,
                        &self.scratch.gdn_delta_out,
                        false,
                        &self.scratch.gdn_qzba_bf16,
                        Some((conv_dim, qzba_cols)),
                        &gdn.norm_weight,
                        &self.scratch.linear_activation,
                        &self.scratch.linear_row_sums,
                    )?;
                    encode_q4_matmul_w4a16_mxu(
                        enc,
                        total_rows,
                        val_dim,
                        &self.scratch.linear_activation,
                        &self.scratch.linear_row_sums,
                        out_mxu,
                        &self.scratch.attn_branch,
                        0,
                        None,
                        MxuEpilogue::F32,
                    )?;
                    return Ok(false);
                }
            }
        }

        // Fast Path S: Speculative deferred verify (`speculative_deferred == true`, `total_rows >= 2`,
        // `spec.rows in 1..=16`, chain AND tree) using fused `qzba_mxu` + fused deferred prep
        // (writing directly into `pending.{qkv,conv,g,beta}[nxt]` with zero intermediate copies)
        // + deferred GDN step (`gdn_step_deferred_batched8` for chain, Apple10 `gdn_step_tree_wy_deferred_w16`
        // for tree) + `gdn_norm_sigmoid_to_f16_g64_zstrided` -> `out_mxu`.
        let any_tree = lane_specs.iter().any(|s| s.tree_anc_masks.is_some());
        if speculative_deferred
            && total_rows >= 2
            && lane_specs.iter().all(|s| (1..=16).contains(&s.rows))
            && text.output_gate_type == OutputGateType::Sigmoid
            && dk == 128
            && dv == 128
            && h.is_multiple_of(64)
            && val_dim.is_multiple_of(64)
            && conv_dim.is_multiple_of(4)
            && enc.supports_w4a8_mxu()
        {
            if let (Some(ref qzba), GpuLinearWeight::MxuQ4(ref out_mxu)) =
                (&gdn.qzba_mxu, &gdn.out_proj)
            {
                let qzba_cols = conv_dim + val_dim + 2 * hv;
                let prep_ok = (!any_tree
                    || self
                        .device
                        .max_threads_per_threadgroup(GDN_DEFERRED_PREP_TREE_BF16_KERNEL)
                        .is_some())
                    && self
                        .device
                        .max_threads_per_threadgroup(GDN_DEFERRED_PREP_BF16_BATCHED8_KERNEL)
                        .is_some()
                    && self
                        .device
                        .max_threads_per_threadgroup(GDN_STEP_DEFERRED_BATCHED8_KERNEL)
                        .is_some();
                if qzba_cols.is_multiple_of(4) && prep_ok {
                    let mxu_act = match mixed_act {
                        Some(StagedAct::MxuG64(act))
                            if act.rows() == total_rows && act.cols() == h =>
                        {
                            act
                        }
                        _ => encode_f32_to_f16_g64_into(
                            enc,
                            total_rows,
                            h,
                            &self.scratch.mixed,
                            &self.scratch.linear_activation,
                            &self.scratch.linear_row_sums,
                        )?,
                    };
                    encode_q4_matmul_w4a16_mxu(
                        enc,
                        total_rows,
                        h,
                        mxu_act.half(),
                        mxu_act.scales(),
                        qzba,
                        &self.scratch.gdn_qzba_bf16,
                        0,
                        None,
                        MxuEpilogue::Bf16,
                    )?;
                    if !any_tree {
                        for batch in lane_specs.chunks(MAX_GDN_BATCHED_DECODE_LANES) {
                            let mut gdn_lanes: Vec<GdnDeferredLaneArg<'_>> =
                                Vec::with_capacity(batch.len());
                            for spec in batch {
                                let sess = &sessions[spec.lane_idx];
                                let gdn_state = match &sess.layers[layer_idx] {
                                    LayerSessionState::Gdn(s) => s,
                                    LayerSessionState::Qsa(_) => {
                                        return Err(Qwen4ModelError::InvalidSession(format!(
                                            "layer {layer_idx} session state mismatch (expected GDN)"
                                        )));
                                    }
                                };
                                let pending = gdn_state.pending.as_ref().ok_or_else(|| {
                                    Qwen4ModelError::InvalidSession(format!(
                                        "missing GDN speculative buffers at layer {layer_idx}"
                                    ))
                                })?;
                                gdn_lanes.push(GdnDeferredLaneArg {
                                    row_offset: spec.row_offset,
                                    tokens: spec.rows,
                                    pending_tokens: sess.spec_gdn_pending_rows,
                                    cap_rows: pending.cap_rows,
                                    cur_slot: sess.spec_gdn_active,
                                    conv_state: gdn_state.active_conv_state(),
                                    recurrent_state: &gdn_state.recurrent_state,
                                    pending_slab: &pending.slab,
                                });
                            }
                            encode_gdn_deferred_prep_bf16_batched8(
                                enc,
                                &gdn_lanes,
                                total_rows,
                                conv_dim,
                                val_dim,
                                hv,
                                hk,
                                dk,
                                &self.scratch.gdn_qzba_bf16,
                                &gdn.conv1d_weight_bf16,
                                &gdn.a_log,
                                &gdn.dt_bias,
                            )?;
                            encode_gdn_step_deferred_batched8(
                                enc,
                                &gdn_lanes,
                                total_rows,
                                hv,
                                dv,
                                dk,
                                hk,
                                &self.scratch.gdn_delta_out,
                            )?;
                        }
                    } else {
                        let val_row_bytes = val_dim * size_of::<f32>();
                        for spec in lane_specs {
                            let sess = &sessions[spec.lane_idx];
                            let gdn_state = match &sess.layers[layer_idx] {
                                LayerSessionState::Gdn(s) => s,
                                LayerSessionState::Qsa(_) => {
                                    return Err(Qwen4ModelError::InvalidSession(format!(
                                        "layer {layer_idx} session state mismatch (expected GDN)"
                                    )));
                                }
                            };
                            let pending = gdn_state.pending.as_ref().ok_or_else(|| {
                                Qwen4ModelError::InvalidSession(format!(
                                    "missing GDN speculative buffers at layer {layer_idx}"
                                ))
                            })?;
                            let cur = sess.spec_gdn_active;
                            let nxt = cur ^ 1;
                            let lane_arg = GdnDeferredLaneArg {
                                row_offset: spec.row_offset,
                                tokens: spec.rows,
                                pending_tokens: sess.spec_gdn_pending_rows,
                                cap_rows: pending.cap_rows,
                                cur_slot: cur,
                                conv_state: gdn_state.active_conv_state(),
                                recurrent_state: &gdn_state.recurrent_state,
                                pending_slab: &pending.slab,
                            };
                            if spec.tree_anc_masks.is_some() {
                                let tree_meta = sess.tree_meta.as_ref().ok_or_else(|| {
                                    Qwen4ModelError::InvalidSession(format!(
                                        "missing tree metadata buffers at GDN layer {layer_idx}"
                                    ))
                                })?;
                                encode_gdn_deferred_prep_tree_bf16(
                                    enc,
                                    lane_arg,
                                    total_rows,
                                    conv_dim,
                                    val_dim,
                                    hv,
                                    hk,
                                    dk,
                                    &self.scratch.gdn_qzba_bf16,
                                    &gdn.conv1d_weight_bf16,
                                    &gdn.a_log,
                                    &gdn.dt_bias,
                                    &tree_meta.gdn_conv_idx_buf,
                                )?;
                                let delta_view = self.device.buffer_view(
                                    &self.scratch.gdn_delta_out,
                                    spec.row_offset * val_row_bytes,
                                    spec.rows * val_row_bytes,
                                )?;
                                let tree_shape = GdnTreeDeferredShape::new(
                                    sess.spec_gdn_pending_rows,
                                    spec.rows,
                                    hv,
                                    dv,
                                    dk,
                                    hk,
                                    key_dim,
                                )?;
                                encode_gdn_step_tree_deferred(
                                    enc,
                                    tree_shape,
                                    &pending.conv[cur],
                                    &pending.g[cur],
                                    &pending.beta[cur],
                                    &pending.conv[nxt],
                                    &pending.g[nxt],
                                    &pending.beta[nxt],
                                    &tree_meta.parents_buf,
                                    &gdn_state.recurrent_state,
                                    &delta_view,
                                )?;
                            } else {
                                let single = [lane_arg];
                                encode_gdn_deferred_prep_bf16_batched8(
                                    enc,
                                    &single,
                                    total_rows,
                                    conv_dim,
                                    val_dim,
                                    hv,
                                    hk,
                                    dk,
                                    &self.scratch.gdn_qzba_bf16,
                                    &gdn.conv1d_weight_bf16,
                                    &gdn.a_log,
                                    &gdn.dt_bias,
                                )?;
                                encode_gdn_step_deferred_batched8(
                                    enc,
                                    &single,
                                    total_rows,
                                    hv,
                                    dv,
                                    dk,
                                    hk,
                                    &self.scratch.gdn_delta_out,
                                )?;
                            }
                        }
                    }
                    encode_gdn_norm_sigmoid_to_f16_g64_zstrided(
                        enc,
                        total_rows,
                        hv,
                        dv,
                        text.rms_norm_eps,
                        &self.scratch.gdn_delta_out,
                        false,
                        &self.scratch.gdn_qzba_bf16,
                        Some((conv_dim, qzba_cols)),
                        &gdn.norm_weight,
                        &self.scratch.linear_activation,
                        &self.scratch.linear_row_sums,
                    )?;
                    encode_q4_matmul_w4a16_mxu(
                        enc,
                        total_rows,
                        val_dim,
                        &self.scratch.linear_activation,
                        &self.scratch.linear_row_sums,
                        out_mxu,
                        &self.scratch.attn_branch,
                        0,
                        None,
                        MxuEpilogue::F32,
                    )?;
                    return Ok(false);
                }
            }
        }

        // Fast Path B: Apple10 MXU + Metal 4 TensorOps WY / step prefill (`total_rows >= 16`,
        // single-lane or multi-lane `forward_prefill_lanes_last`).
        if !speculative_deferred
            && total_rows >= 16
            && text.output_gate_type == OutputGateType::Sigmoid
            && dk == 128
            && dv == 128
            && h.is_multiple_of(64)
            && val_dim.is_multiple_of(64)
            && enc.supports_w4a8_mxu()
        {
            if let (Some(ref qzba), GpuLinearWeight::MxuQ4(ref out_mxu)) =
                (&gdn.qzba_mxu, &gdn.out_proj)
            {
                let qzba_cols = conv_dim + val_dim + 2 * hv;
                if qzba_cols.is_multiple_of(4) {
                    let w4a8_pair = if prefer_w4a8 {
                        match (&self.scratch.w4a8_codes, &self.scratch.w4a8_scales) {
                            (Some(c), Some(s)) => Some((c, s)),
                            _ => None,
                        }
                    } else {
                        None
                    };
                    if let Some((codes, scales)) = w4a8_pair {
                        let w4a8_act = match &mixed_act {
                            Some(StagedAct::RawBf16(bf16_act))
                                if bf16_act.rows() == total_rows && bf16_act.cols() == h =>
                            {
                                encode_bf16_to_i8_g64_typed(enc, bf16_act, codes, scales)?
                            }
                            _ => encode_f32_to_i8_g64_into(
                                enc,
                                total_rows,
                                h,
                                &self.scratch.mixed,
                                codes,
                                scales,
                            )?,
                        };
                        encode_q4_matmul_w4a8_mxu(
                            enc,
                            total_rows,
                            h,
                            w4a8_act.codes(),
                            w4a8_act.scales(),
                            qzba,
                            &self.scratch.gdn_qzba_bf16,
                            0,
                            None,
                            MxuEpilogue::Bf16,
                            MxuSchedule::Auto,
                        )?;
                    } else {
                        let mxu_act = match mixed_act {
                            Some(StagedAct::MxuG64(act))
                                if act.rows() == total_rows && act.cols() == h =>
                            {
                                act
                            }
                            _ => encode_f32_to_f16_g64_into(
                                enc,
                                total_rows,
                                h,
                                &self.scratch.mixed,
                                &self.scratch.linear_activation,
                                &self.scratch.linear_row_sums,
                            )?,
                        };
                        encode_q4_matmul_w4a16_mxu(
                            enc,
                            total_rows,
                            h,
                            mxu_act.half(),
                            mxu_act.scales(),
                            qzba,
                            &self.scratch.gdn_qzba_bf16,
                            0,
                            None,
                            MxuEpilogue::Bf16,
                        )?;
                    }
                    let wy_tensor_supported = lane_specs.len() == 1 && total_rows >= 48 && {
                        let full_shape = GdnStepShape::new(total_rows, hv, dv, dk, hk, key_dim)?;
                        supports_gdn_wy_tensor_prefill(full_shape)
                    };
                    let wy_bf16_out = wy_tensor_supported
                        && (!has_in_loop
                            || Self::all_in_loop_gdn_segments_support_wy_bf16(
                                total_rows,
                                in_loop_checkpoints,
                            ));
                    let qzba_row_bytes = qzba_cols * size_of::<u16>();
                    let conv_row_bytes = conv_dim * size_of::<f32>();
                    let gate_row_bytes = hv * size_of::<f32>();
                    let val_row_bytes = val_dim * size_of::<f32>();
                    if has_in_loop {
                        let spec = &lane_specs[0];
                        let gdn_state = match &sessions[spec.lane_idx].layers[layer_idx] {
                            LayerSessionState::Gdn(s) => s,
                            LayerSessionState::Qsa(_) => {
                                return Err(Qwen4ModelError::InvalidSession(format!(
                                    "layer {layer_idx} session state mismatch (expected GDN)"
                                )));
                            }
                        };
                        let mut seg_start = 0usize;
                        for ckpt in in_loop_checkpoints {
                            let seg_rows = ckpt.row_end - seg_start;
                            self.encode_gdn_bf16_strided_segment_prep_and_step(
                                enc,
                                gdn,
                                gdn_state,
                                seg_start,
                                seg_rows,
                                qzba_cols,
                                wy_bf16_out,
                            )?;
                            sessions[spec.lane_idx].encode_gpu_gdn_layer_capture_at(
                                enc,
                                layer_idx,
                                ckpt.capture,
                            )?;
                            seg_start = ckpt.row_end;
                        }
                        if seg_start < total_rows {
                            self.encode_gdn_bf16_strided_segment_prep_and_step(
                                enc,
                                gdn,
                                gdn_state,
                                seg_start,
                                total_rows - seg_start,
                                qzba_cols,
                                wy_bf16_out,
                            )?;
                        }
                    } else {
                        for spec in lane_specs {
                            let gdn_state = match &sessions[spec.lane_idx].layers[layer_idx] {
                                LayerSessionState::Gdn(s) => s,
                                LayerSessionState::Qsa(_) => {
                                    return Err(Qwen4ModelError::InvalidSession(format!(
                                        "layer {layer_idx} session state mismatch (expected GDN)"
                                    )));
                                }
                            };
                            let qzba_v = self.device.buffer_view(
                                &self.scratch.gdn_qzba_bf16,
                                spec.row_offset * qzba_row_bytes,
                                spec.rows * qzba_row_bytes,
                            )?;
                            let conv_v = self.device.buffer_view(
                                &self.scratch.gdn_conv_out,
                                spec.row_offset * conv_row_bytes,
                                spec.rows * conv_row_bytes,
                            )?;
                            let g_v = self.device.buffer_view(
                                &self.scratch.gdn_g,
                                spec.row_offset * gate_row_bytes,
                                spec.rows * gate_row_bytes,
                            )?;
                            let b_v = self.device.buffer_view(
                                &self.scratch.gdn_beta,
                                spec.row_offset * gate_row_bytes,
                                spec.rows * gate_row_bytes,
                            )?;
                            let prep_ok = encode_gdn_bf16_strided_prep_norm_zskip(
                                enc,
                                spec.rows,
                                conv_dim,
                                val_dim,
                                hv,
                                hk,
                                &qzba_v,
                                &gdn.conv1d_weight_bf16,
                                &gdn.a_log,
                                &gdn.dt_bias,
                                gdn_state.active_conv_state(),
                                &conv_v,
                                &g_v,
                                &b_v,
                            )?;
                            if !prep_ok {
                                return Err(Qwen4ModelError::InvalidShape {
                                    context: "encode_gdn_layer.bf16_strided_prep",
                                    detail: "gdn_bf16_strided_prep_norm_zskip rejected shape"
                                        .to_owned(),
                                });
                            }
                            let lane_shape = GdnStepShape::new(spec.rows, hv, dv, dk, hk, key_dim)?;
                            if wy_bf16_out {
                                encode_gdn_wy_tensor_prefill_ext(
                                    enc,
                                    lane_shape,
                                    &conv_v,
                                    &g_v,
                                    &b_v,
                                    &gdn_state.recurrent_state,
                                    &self.scratch.gdn_delta_out,
                                    true,
                                    &self.scratch.gdn_wy_workspace,
                                )?;
                            } else {
                                let delta_v = self.device.buffer_view(
                                    &self.scratch.gdn_delta_out,
                                    spec.row_offset * val_row_bytes,
                                    spec.rows * val_row_bytes,
                                )?;
                                if spec.rows >= 64 && supports_gdn_wy_tensor_prefill(lane_shape) {
                                    encode_gdn_wy_tensor_prefill_ext(
                                        enc,
                                        lane_shape,
                                        &conv_v,
                                        &g_v,
                                        &b_v,
                                        &gdn_state.recurrent_state,
                                        &delta_v,
                                        false,
                                        &self.scratch.gdn_wy_workspace,
                                    )?;
                                } else {
                                    encode_gdn_step(
                                        enc,
                                        lane_shape,
                                        &conv_v,
                                        &g_v,
                                        &b_v,
                                        &gdn_state.recurrent_state,
                                        &delta_v,
                                    )?;
                                }
                            }
                        }
                    }
                    let delta_bf16 = wy_bf16_out;
                    let out_epilogue = if want_bf16_branch {
                        MxuEpilogue::Bf16
                    } else {
                        MxuEpilogue::F32
                    };
                    if let Some((codes, scales)) = w4a8_pair {
                        encode_gdn_norm_sigmoid_to_i8_g64_zstrided(
                            enc,
                            total_rows,
                            hv,
                            dv,
                            text.rms_norm_eps,
                            &self.scratch.gdn_delta_out,
                            delta_bf16,
                            &self.scratch.gdn_qzba_bf16,
                            conv_dim,
                            qzba_cols,
                            &gdn.norm_weight,
                            codes,
                            scales,
                        )?;
                        encode_q4_matmul_w4a8_mxu(
                            enc,
                            total_rows,
                            val_dim,
                            codes,
                            scales,
                            out_mxu,
                            &self.scratch.attn_branch,
                            0,
                            None,
                            out_epilogue,
                            MxuSchedule::Auto,
                        )?;
                    } else {
                        encode_gdn_norm_sigmoid_to_f16_g64_zstrided(
                            enc,
                            total_rows,
                            hv,
                            dv,
                            text.rms_norm_eps,
                            &self.scratch.gdn_delta_out,
                            delta_bf16,
                            &self.scratch.gdn_qzba_bf16,
                            Some((conv_dim, qzba_cols)),
                            &gdn.norm_weight,
                            &self.scratch.linear_activation,
                            &self.scratch.linear_row_sums,
                        )?;
                        encode_q4_matmul_w4a16_mxu(
                            enc,
                            total_rows,
                            val_dim,
                            &self.scratch.linear_activation,
                            &self.scratch.linear_row_sums,
                            out_mxu,
                            &self.scratch.attn_branch,
                            0,
                            None,
                            out_epilogue,
                        )?;
                    }
                    return Ok(want_bf16_branch);
                }
            }
        }

        // Fast Path B-Planar/BF16: Planar Q6/Q8 + W6A8/W8A8 + sibling-fused `qkv|z|b|a`
        // directly into strided BF16 `gdn_qzba_bf16` -> Metal 4 TensorOps WY prefill (FP32 state)
        // -> `gdn_norm_sigmoid_to_bf16` -> planar/W8A8 `out_proj` -> BF16 `attn_branch`.
        if !speculative_deferred
            && total_rows > 16
            && text.output_gate_type == OutputGateType::Sigmoid
            && dk == 128
            && dv == 128
            && h.is_multiple_of(64)
            && val_dim.is_multiple_of(64)
            && conv_dim.is_multiple_of(4)
            && hv.is_multiple_of(4)
            && enc.supports_w4a8_mxu()
            && self
                .device
                .max_threads_per_threadgroup(PLANAR_SIBLING_MATMUL_TENSOR_BF16A_BF16_M64_KERNEL)
                .is_some()
            && self
                .device
                .max_threads_per_threadgroup(GDN_NORM_SIGMOID_TO_BF16_KERNEL)
                .is_some()
        {
            if let Some(StagedAct::RawBf16(ref mixed_bf16)) = mixed_act {
                if mixed_bf16.rows() == total_rows && mixed_bf16.cols() == h {
                    if let (Some(qkv_w), Some(z_w), Some(b_w), Some(a_w)) = (
                        as_planar_sibling_weight(&gdn.in_proj_qkv, gdn.in_proj_qkv_planar.as_ref()),
                        as_planar_sibling_weight(&gdn.in_proj_z, gdn.in_proj_z_planar.as_ref()),
                        as_planar_sibling_weight(&gdn.in_proj_b, gdn.in_proj_b_planar.as_ref()),
                        as_planar_sibling_weight(&gdn.in_proj_a, gdn.in_proj_a_planar.as_ref()),
                    ) {
                        if self.can_consume_raw_bf16(
                            &gdn.out_proj,
                            gdn.out_proj_planar.as_ref(),
                            total_rows,
                            prefer_w4a8,
                            false,
                            enc,
                        ) {
                            let qzba_cols = conv_dim + val_dim + 2 * hv;
                            let b_byte_off = (conv_dim + val_dim) * size_of::<u16>();
                            let a_byte_off = (conv_dim + val_dim + hv) * size_of::<u16>();
                            let w4a8_pair = (prefer_w4a8 && total_rows > 32)
                                .then(|| {
                                    self.scratch
                                        .w4a8_codes
                                        .as_ref()
                                        .zip(self.scratch.w4a8_scales.as_ref())
                                })
                                .flatten();
                            if let (Some((codes, scales)), Some(qkv_pl), Some(z_pl)) = (
                                w4a8_pair,
                                gdn.in_proj_qkv_planar
                                    .as_ref()
                                    .filter(|p| !matches!(p, PlanarAffineWeight::Bf16(_))),
                                gdn.in_proj_z_planar
                                    .as_ref()
                                    .filter(|p| !matches!(p, PlanarAffineWeight::Bf16(_))),
                            ) {
                                let i8_act =
                                    encode_bf16_to_i8_g64_typed(enc, mixed_bf16, codes, scales)?;
                                encode_planar_w_a8_typed(
                                    enc,
                                    &i8_act,
                                    qkv_pl,
                                    &self.scratch.gdn_qzba_bf16,
                                    qzba_cols,
                                    true,
                                )?;
                                let z_byte_off = conv_dim * size_of::<u16>();
                                let z_view = self.device.buffer_view(
                                    &self.scratch.gdn_qzba_bf16,
                                    z_byte_off,
                                    self.scratch.gdn_qzba_bf16.len() - z_byte_off,
                                )?;
                                encode_planar_w_a8_typed(
                                    enc, &i8_act, z_pl, &z_view, qzba_cols, true,
                                )?;
                                let _ = encode_planar_siblings_bf16a_typed(
                                    enc,
                                    mixed_bf16,
                                    &[
                                        PlanarSiblingLeg {
                                            weight: b_w,
                                            out: &self.scratch.gdn_qzba_bf16,
                                            out_byte_offset: b_byte_off,
                                            out_stride: qzba_cols,
                                        },
                                        PlanarSiblingLeg {
                                            weight: a_w,
                                            out: &self.scratch.gdn_qzba_bf16,
                                            out_byte_offset: a_byte_off,
                                            out_stride: qzba_cols,
                                        },
                                    ],
                                    true,
                                )?;
                            } else {
                                let _ = encode_planar_siblings_bf16a_typed(
                                    enc,
                                    mixed_bf16,
                                    &[
                                        PlanarSiblingLeg {
                                            weight: qkv_w,
                                            out: &self.scratch.gdn_qzba_bf16,
                                            out_byte_offset: 0,
                                            out_stride: qzba_cols,
                                        },
                                        PlanarSiblingLeg {
                                            weight: z_w,
                                            out: &self.scratch.gdn_qzba_bf16,
                                            out_byte_offset: conv_dim * size_of::<u16>(),
                                            out_stride: qzba_cols,
                                        },
                                        PlanarSiblingLeg {
                                            weight: b_w,
                                            out: &self.scratch.gdn_qzba_bf16,
                                            out_byte_offset: b_byte_off,
                                            out_stride: qzba_cols,
                                        },
                                        PlanarSiblingLeg {
                                            weight: a_w,
                                            out: &self.scratch.gdn_qzba_bf16,
                                            out_byte_offset: a_byte_off,
                                            out_stride: qzba_cols,
                                        },
                                    ],
                                    true,
                                )?;
                            }
                            let wy_tensor_supported =
                                lane_specs.len() == 1 && total_rows >= 48 && {
                                    let full_shape =
                                        GdnStepShape::new(total_rows, hv, dv, dk, hk, key_dim)?;
                                    supports_gdn_wy_tensor_prefill(full_shape)
                                };
                            let wy_bf16_out = wy_tensor_supported
                                && (!has_in_loop
                                    || Self::all_in_loop_gdn_segments_support_wy_bf16(
                                        total_rows,
                                        in_loop_checkpoints,
                                    ));
                            let qzba_row_bytes = qzba_cols * size_of::<u16>();
                            let conv_row_bytes = conv_dim * size_of::<f32>();
                            let gate_row_bytes = hv * size_of::<f32>();
                            let val_row_bytes = val_dim * size_of::<f32>();
                            if has_in_loop {
                                let spec = &lane_specs[0];
                                let gdn_state = match &sessions[spec.lane_idx].layers[layer_idx] {
                                    LayerSessionState::Gdn(s) => s,
                                    LayerSessionState::Qsa(_) => {
                                        return Err(Qwen4ModelError::InvalidSession(format!(
                                            "layer {layer_idx} session state mismatch (expected GDN)"
                                        )));
                                    }
                                };
                                let mut seg_start = 0usize;
                                for ckpt in in_loop_checkpoints {
                                    let seg_rows = ckpt.row_end - seg_start;
                                    self.encode_gdn_bf16_strided_segment_prep_and_step(
                                        enc,
                                        gdn,
                                        gdn_state,
                                        seg_start,
                                        seg_rows,
                                        qzba_cols,
                                        wy_bf16_out,
                                    )?;
                                    sessions[spec.lane_idx].encode_gpu_gdn_layer_capture_at(
                                        enc,
                                        layer_idx,
                                        ckpt.capture,
                                    )?;
                                    seg_start = ckpt.row_end;
                                }
                                if seg_start < total_rows {
                                    self.encode_gdn_bf16_strided_segment_prep_and_step(
                                        enc,
                                        gdn,
                                        gdn_state,
                                        seg_start,
                                        total_rows - seg_start,
                                        qzba_cols,
                                        wy_bf16_out,
                                    )?;
                                }
                            } else {
                                for spec in lane_specs {
                                    let gdn_state = match &sessions[spec.lane_idx].layers[layer_idx]
                                    {
                                        LayerSessionState::Gdn(s) => s,
                                        LayerSessionState::Qsa(_) => {
                                            return Err(Qwen4ModelError::InvalidSession(format!(
                                            "layer {layer_idx} session state mismatch (expected GDN)"
                                        )));
                                        }
                                    };
                                    let qzba_v = self.device.buffer_view(
                                        &self.scratch.gdn_qzba_bf16,
                                        spec.row_offset * qzba_row_bytes,
                                        spec.rows * qzba_row_bytes,
                                    )?;
                                    let conv_v = self.device.buffer_view(
                                        &self.scratch.gdn_conv_out,
                                        spec.row_offset * conv_row_bytes,
                                        spec.rows * conv_row_bytes,
                                    )?;
                                    let g_v = self.device.buffer_view(
                                        &self.scratch.gdn_g,
                                        spec.row_offset * gate_row_bytes,
                                        spec.rows * gate_row_bytes,
                                    )?;
                                    let b_v = self.device.buffer_view(
                                        &self.scratch.gdn_beta,
                                        spec.row_offset * gate_row_bytes,
                                        spec.rows * gate_row_bytes,
                                    )?;
                                    let prep_ok = encode_gdn_bf16_strided_prep_norm_zskip(
                                        enc,
                                        spec.rows,
                                        conv_dim,
                                        val_dim,
                                        hv,
                                        hk,
                                        &qzba_v,
                                        &gdn.conv1d_weight_bf16,
                                        &gdn.a_log,
                                        &gdn.dt_bias,
                                        gdn_state.active_conv_state(),
                                        &conv_v,
                                        &g_v,
                                        &b_v,
                                    )?;
                                    if !prep_ok {
                                        return Err(Qwen4ModelError::InvalidShape {
                                            context: "encode_gdn_layer.bf16_strided_prep",
                                            detail:
                                                "gdn_bf16_strided_prep_norm_zskip rejected shape"
                                                    .to_owned(),
                                        });
                                    }
                                    let lane_shape =
                                        GdnStepShape::new(spec.rows, hv, dv, dk, hk, key_dim)?;
                                    if wy_bf16_out {
                                        encode_gdn_wy_tensor_prefill_ext(
                                            enc,
                                            lane_shape,
                                            &conv_v,
                                            &g_v,
                                            &b_v,
                                            &gdn_state.recurrent_state,
                                            &self.scratch.gdn_delta_out,
                                            true,
                                            &self.scratch.gdn_wy_workspace,
                                        )?;
                                    } else {
                                        let delta_v = self.device.buffer_view(
                                            &self.scratch.gdn_delta_out,
                                            spec.row_offset * val_row_bytes,
                                            spec.rows * val_row_bytes,
                                        )?;
                                        if spec.rows >= 64
                                            && supports_gdn_wy_tensor_prefill(lane_shape)
                                        {
                                            encode_gdn_wy_tensor_prefill_ext(
                                                enc,
                                                lane_shape,
                                                &conv_v,
                                                &g_v,
                                                &b_v,
                                                &gdn_state.recurrent_state,
                                                &delta_v,
                                                false,
                                                &self.scratch.gdn_wy_workspace,
                                            )?;
                                        } else {
                                            encode_gdn_step(
                                                enc,
                                                lane_shape,
                                                &conv_v,
                                                &g_v,
                                                &b_v,
                                                &gdn_state.recurrent_state,
                                                &delta_v,
                                            )?;
                                        }
                                    }
                                }
                            }
                            let padded_rows = total_rows.div_ceil(64) * 64;
                            let gated_bf16 = encode_gdn_norm_sigmoid_to_bf16_into(
                                enc,
                                total_rows,
                                padded_rows,
                                hv,
                                dv,
                                text.rms_norm_eps,
                                &self.scratch.gdn_delta_out,
                                wy_bf16_out,
                                &self.scratch.gdn_qzba_bf16,
                                Some((conv_dim, qzba_cols)),
                                &gdn.norm_weight,
                                &self.scratch.linear_activation,
                            )?;
                            let wrote_bf16 = self.encode_model_linear_raw_bf16(
                                enc,
                                total_rows,
                                &gdn.out_proj,
                                gdn.out_proj_planar.as_ref(),
                                &gated_bf16,
                                &self.scratch.attn_branch,
                                prefer_w4a8,
                                want_bf16_branch,
                            )?;
                            return Ok(wrote_bf16);
                        }
                    }
                }
            }
        }

        // General / multi-lane path (`Decode 8x`, short prompts `< 64`, mixed-quant checkpoints).
        let (gdn_raw_f16, gdn_other_act) = match mixed_act {
            Some(StagedAct::RawF16(raw_f16)) => (Some(raw_f16), None),
            other => (None, other),
        };
        if let Some(raw_f16) = gdn_raw_f16 {
            let mut used_planar = false;
            if (2..=32).contains(&total_rows)
                && matches!(
                    &gdn.in_proj_qkv,
                    GpuLinearWeight::Bf16 { .. } | GpuLinearWeight::PlanarBf16(_)
                )
                && h.is_multiple_of(64)
                && raw_f16.rows() == total_rows
                && raw_f16.cols() == h
            {
                if let (Some(qkv_w), Some(z_w), Some(a_w), Some(b_w)) = (
                    as_planar_sibling_weight(&gdn.in_proj_qkv, gdn.in_proj_qkv_planar.as_ref()),
                    as_planar_sibling_weight(&gdn.in_proj_z, gdn.in_proj_z_planar.as_ref()),
                    as_planar_sibling_weight(&gdn.in_proj_a, gdn.in_proj_a_planar.as_ref()),
                    as_planar_sibling_weight(&gdn.in_proj_b, gdn.in_proj_b_planar.as_ref()),
                ) {
                    let all_bf16 = matches!(qkv_w, PlanarSiblingWeight::PlanarBf16(_))
                        && matches!(z_w, PlanarSiblingWeight::PlanarBf16(_))
                        && matches!(a_w, PlanarSiblingWeight::PlanarBf16(_))
                        && matches!(b_w, PlanarSiblingWeight::PlanarBf16(_));
                    let (schedule, req_kernel) = if all_bf16 {
                        bf16_planar_sibling_m16_schedule_and_kernel(total_rows, h)
                    } else if total_rows <= 8 {
                        (
                            PlanarM16Schedule::Sk4M16,
                            PLANAR_SIBLING_MATMUL_TENSOR_F16A_SK4_R8_KERNEL,
                        )
                    } else if total_rows <= 16 {
                        (
                            PlanarM16Schedule::Sk4M16,
                            PLANAR_SIBLING_MATMUL_TENSOR_F16A_SK4_M16_KERNEL,
                        )
                    } else {
                        (
                            PlanarM16Schedule::Sk4R32,
                            PLANAR_SIBLING_MATMUL_TENSOR_F16A_SK4_R32_KERNEL,
                        )
                    };
                    if self
                        .device
                        .max_threads_per_threadgroup(req_kernel)
                        .is_some()
                    {
                        let _ = encode_planar_siblings_f16a_m16_typed(
                            enc,
                            &raw_f16,
                            &[
                                PlanarSiblingLeg {
                                    weight: qkv_w,
                                    out: &self.scratch.gdn_qkv,
                                    out_byte_offset: 0,
                                    out_stride: conv_dim,
                                },
                                PlanarSiblingLeg {
                                    weight: z_w,
                                    out: &self.scratch.gdn_z,
                                    out_byte_offset: 0,
                                    out_stride: val_dim,
                                },
                                PlanarSiblingLeg {
                                    weight: a_w,
                                    out: &self.scratch.gdn_a,
                                    out_byte_offset: 0,
                                    out_stride: hv,
                                },
                                PlanarSiblingLeg {
                                    weight: b_w,
                                    out: &self.scratch.gdn_b,
                                    out_byte_offset: 0,
                                    out_stride: hv,
                                },
                            ],
                            false,
                            schedule,
                        )?;
                        used_planar = true;
                    }
                }
            }
            if !used_planar {
                let _ = self.encode_model_linear_siblings_raw_f16(
                    enc,
                    total_rows,
                    &self.scratch.mixed,
                    &[
                        (&gdn.in_proj_qkv, &self.scratch.gdn_qkv),
                        (&gdn.in_proj_z, &self.scratch.gdn_z),
                        (&gdn.in_proj_a, &self.scratch.gdn_a),
                        (&gdn.in_proj_b, &self.scratch.gdn_b),
                    ],
                    prefer_w4a8,
                    None,
                    Some(raw_f16),
                )?;
            }
        } else {
            let _ = self.encode_model_linear_siblings_ext(
                enc,
                total_rows,
                &self.scratch.mixed,
                &[
                    (&gdn.in_proj_qkv, &self.scratch.gdn_qkv),
                    (&gdn.in_proj_z, &self.scratch.gdn_z),
                    (&gdn.in_proj_a, &self.scratch.gdn_a),
                    (&gdn.in_proj_b, &self.scratch.gdn_b),
                ],
                prefer_w4a8,
                gdn_other_act.and_then(StagedAct::into_mxu),
            )?;
        }

        let conv_row_bytes = conv_dim * size_of::<f32>();
        let gate_row_bytes = hv * size_of::<f32>();
        let val_row_bytes = val_dim * size_of::<f32>();

        // Output norm + gate (`sigmoid` for Qwen4, `silu` fallback) -> `out_proj` eligibility.
        // Computed ahead of GDN recurrence so single-dispatch TG-SRAM GDN decode (`S7b`) can
        // write `half4` directly into `self.scratch.linear_activation` when eligible.
        let out_proj_raw_f16 = text.output_gate_type == OutputGateType::Sigmoid
            && dv == 128
            && ((2..=32).contains(&total_rows) || total_rows == q4_tensor_padded_rows(total_rows))
            && enc.supports_q6_tensor_matmul()
            && self
                .device
                .max_threads_per_threadgroup(GDN_NORM_SIGMOID_TO_F16_KERNEL)
                .is_some()
            && match &gdn.out_proj {
                GpuLinearWeight::AffineG64(a) => {
                    matches!(a.bits, QuantBits::Q6 | QuantBits::Q8)
                        && a.in_features == val_dim
                        && a.in_features >= 1024
                        && a.in_features.is_multiple_of(64)
                        && a.out_features >= 256
                }
                GpuLinearWeight::Bf16 {
                    out_features,
                    in_features,
                    ..
                } => {
                    *in_features == val_dim
                        && *in_features >= 1024
                        && *out_features >= 256
                        && (matches!(gdn.out_proj_planar, Some(PlanarAffineWeight::Bf16(_)))
                            || ((2..=32).contains(&total_rows)
                                && self
                                    .device
                                    .max_threads_per_threadgroup(BF16_F16A_TENSOR_SK4_R8_KERNEL)
                                    .is_some()
                                && self
                                    .device
                                    .max_threads_per_threadgroup(BF16_F16A_TENSOR_SK4_M16_KERNEL)
                                    .is_some()))
                }
                GpuLinearWeight::PlanarBf16(w) => {
                    w.in_features == val_dim && w.in_features >= 1024 && w.out_features >= 256
                }
                GpuLinearWeight::MxuQ4(_) => false,
            }
            && self.scratch.linear_activation.len()
                >= q4_tensor_padded_rows(total_rows) * val_dim * size_of::<u16>();

        let fused_s7b_common = speculative_deferred
            && out_proj_raw_f16
            && lane_specs.iter().all(|s| (1..=16).contains(&s.rows))
            && text.output_gate_type == OutputGateType::Sigmoid
            && dk == 128
            && dv == 128
            && hk > 0
            && hv.is_multiple_of(hk)
            && conv_dim == 2 * key_dim + val_dim
            && conv_dim.is_multiple_of(4);
        let fused_s7b_linear = fused_s7b_common
            && !any_tree
            && self
                .device
                .max_threads_per_threadgroup(GDN_DECODE_DEFERRED_F32_BATCHED8_SG8_KERNEL)
                .is_some_and(|m| m >= 256)
            && self
                .device
                .max_threads_per_threadgroup(GDN_DECODE_DEFERRED_F32_BATCHED8_SG16_KERNEL)
                .is_some_and(|m| m >= 512);
        let fused_s7b_tree = fused_s7b_common
            && any_tree
            && self
                .device
                .max_threads_per_threadgroup(GDN_DECODE_TREE_WY_DEFERRED_F32_BATCHED8_SG8_KERNEL)
                .is_some_and(|m| m >= 256)
            && self
                .device
                .max_threads_per_threadgroup(GDN_DECODE_TREE_WY_DEFERRED_F32_BATCHED8_SG16_KERNEL)
                .is_some_and(|m| m >= 512);

        let batched_f32_deferred = speculative_deferred
            && !any_tree
            && lane_specs.iter().all(|s| (1..=16).contains(&s.rows))
            && dk == 128
            && dv == 128
            && conv_dim.is_multiple_of(4)
            && self
                .device
                .max_threads_per_threadgroup(GDN_DEFERRED_PREP_F32_BATCHED8_KERNEL)
                .is_some()
            && self
                .device
                .max_threads_per_threadgroup(GDN_STEP_DEFERRED_BATCHED8_KERNEL)
                .is_some();

        let batched_tree_f32_deferred = speculative_deferred
            && any_tree
            && lane_specs.iter().all(|s| (1..=16).contains(&s.rows))
            && dk == 128
            && dv == 128
            && conv_dim.is_multiple_of(4)
            && self
                .device
                .max_threads_per_threadgroup(GDN_DEFERRED_PREP_TREE_F32_BATCHED8_KERNEL)
                .is_some()
            && self
                .device
                .max_threads_per_threadgroup(GDN_STEP_TREE_WY_DEFERRED_BATCHED8_KERNEL)
                .is_some();

        let mut fused_raw_f16_out: Option<RawF16Act> = None;

        if fused_s7b_linear {
            let mut last_raw = None;
            for batch in lane_specs.chunks(MAX_GDN_BATCHED_DECODE_LANES) {
                let mut gdn_lanes: Vec<GdnDecodeDeferredLaneArg<'_>> =
                    Vec::with_capacity(batch.len());
                for spec in batch {
                    let sess = &sessions[spec.lane_idx];
                    let gdn_state = match &sess.layers[layer_idx] {
                        LayerSessionState::Gdn(s) => s,
                        LayerSessionState::Qsa(_) => {
                            return Err(Qwen4ModelError::InvalidSession(format!(
                                "layer {layer_idx} session state mismatch (expected GDN)"
                            )));
                        }
                    };
                    let pending = gdn_state.pending.as_ref().ok_or_else(|| {
                        Qwen4ModelError::InvalidSession(format!(
                            "missing GDN speculative buffers at layer {layer_idx}"
                        ))
                    })?;
                    gdn_lanes.push(GdnDecodeDeferredLaneArg {
                        row_offset: spec.row_offset,
                        tokens: spec.rows,
                        pending_tokens: sess.spec_gdn_pending_rows,
                        cap_rows: pending.cap_rows,
                        cur_slot: sess.spec_gdn_active,
                        cur_conv_slot: gdn_state.conv_slot,
                        conv_state_slab: &gdn_state.conv_state_slab,
                        recurrent_state: &gdn_state.recurrent_state,
                        pending_slab: &pending.slab,
                    });
                }
                last_raw = Some(encode_gdn_decode_deferred_f32_batched8_into(
                    enc,
                    &gdn_lanes,
                    GdnDecodeWarpSchedule::Auto,
                    total_rows,
                    conv_dim,
                    hv,
                    hk,
                    text.rms_norm_eps,
                    &self.scratch.gdn_qkv,
                    &self.scratch.gdn_z,
                    &self.scratch.gdn_a,
                    &self.scratch.gdn_b,
                    &gdn.conv1d_weight_bf16,
                    &gdn.a_log,
                    &gdn.dt_bias,
                    &gdn.norm_weight,
                    &self.scratch.linear_activation,
                )?);
            }
            fused_gdn_conv_flip_layers.push(layer_idx);
            fused_raw_f16_out = last_raw;
        } else if fused_s7b_tree {
            let mut last_raw = None;
            for batch in lane_specs.chunks(MAX_GDN_BATCHED_DECODE_LANES) {
                let mut tree_lanes: Vec<GdnDecodeDeferredTreeLaneArg<'_>> =
                    Vec::with_capacity(batch.len());
                for spec in batch {
                    let sess = &sessions[spec.lane_idx];
                    let gdn_state = match &sess.layers[layer_idx] {
                        LayerSessionState::Gdn(s) => s,
                        LayerSessionState::Qsa(_) => {
                            return Err(Qwen4ModelError::InvalidSession(format!(
                                "layer {layer_idx} session state mismatch (expected GDN)"
                            )));
                        }
                    };
                    let pending = gdn_state.pending.as_ref().ok_or_else(|| {
                        Qwen4ModelError::InvalidSession(format!(
                            "missing GDN speculative buffers at layer {layer_idx}"
                        ))
                    })?;
                    let (conv_idx, parents) = if spec.tree_anc_masks.is_some() {
                        let tree_meta = sess.tree_meta.as_ref().ok_or_else(|| {
                            Qwen4ModelError::InvalidSession(format!(
                                "missing tree metadata buffers at GDN layer {layer_idx}"
                            ))
                        })?;
                        (
                            Some(&tree_meta.gdn_conv_idx_buf),
                            Some(&tree_meta.parents_buf),
                        )
                    } else {
                        (None, None)
                    };
                    tree_lanes.push(GdnDecodeDeferredTreeLaneArg {
                        lane: GdnDecodeDeferredLaneArg {
                            row_offset: spec.row_offset,
                            tokens: spec.rows,
                            pending_tokens: sess.spec_gdn_pending_rows,
                            cap_rows: pending.cap_rows,
                            cur_slot: sess.spec_gdn_active,
                            cur_conv_slot: gdn_state.conv_slot,
                            conv_state_slab: &gdn_state.conv_state_slab,
                            recurrent_state: &gdn_state.recurrent_state,
                            pending_slab: &pending.slab,
                        },
                        conv_idx,
                        parents,
                    });
                }
                last_raw = Some(encode_gdn_decode_tree_wy_deferred_f32_batched8_into(
                    enc,
                    &tree_lanes,
                    GdnDecodeWarpSchedule::Auto,
                    total_rows,
                    conv_dim,
                    hv,
                    hk,
                    text.rms_norm_eps,
                    &self.scratch.gdn_qkv,
                    &self.scratch.gdn_z,
                    &self.scratch.gdn_a,
                    &self.scratch.gdn_b,
                    &gdn.conv1d_weight_bf16,
                    &gdn.a_log,
                    &gdn.dt_bias,
                    &gdn.norm_weight,
                    &self.scratch.linear_activation,
                )?);
            }
            fused_gdn_conv_flip_layers.push(layer_idx);
            fused_raw_f16_out = last_raw;
        } else if batched_f32_deferred {
            for batch in lane_specs.chunks(MAX_GDN_BATCHED_DECODE_LANES) {
                let mut gdn_lanes: Vec<GdnDeferredLaneArg<'_>> = Vec::with_capacity(batch.len());
                for spec in batch {
                    let sess = &sessions[spec.lane_idx];
                    let gdn_state = match &sess.layers[layer_idx] {
                        LayerSessionState::Gdn(s) => s,
                        LayerSessionState::Qsa(_) => {
                            return Err(Qwen4ModelError::InvalidSession(format!(
                                "layer {layer_idx} session state mismatch (expected GDN)"
                            )));
                        }
                    };
                    let pending = gdn_state.pending.as_ref().ok_or_else(|| {
                        Qwen4ModelError::InvalidSession(format!(
                            "missing GDN speculative buffers at layer {layer_idx}"
                        ))
                    })?;
                    gdn_lanes.push(GdnDeferredLaneArg {
                        row_offset: spec.row_offset,
                        tokens: spec.rows,
                        pending_tokens: sess.spec_gdn_pending_rows,
                        cap_rows: pending.cap_rows,
                        cur_slot: sess.spec_gdn_active,
                        conv_state: gdn_state.active_conv_state(),
                        recurrent_state: &gdn_state.recurrent_state,
                        pending_slab: &pending.slab,
                    });
                }
                encode_gdn_deferred_prep_f32_batched8(
                    enc,
                    &gdn_lanes,
                    total_rows,
                    conv_dim,
                    hv,
                    hk,
                    dk,
                    &self.scratch.gdn_qkv,
                    &self.scratch.gdn_a,
                    &self.scratch.gdn_b,
                    &gdn.conv1d_weight_bf16,
                    &gdn.a_log,
                    &gdn.dt_bias,
                )?;
                encode_gdn_step_deferred_batched8(
                    enc,
                    &gdn_lanes,
                    total_rows,
                    hv,
                    dv,
                    dk,
                    hk,
                    &self.scratch.gdn_delta_out,
                )?;
            }
        } else if batched_tree_f32_deferred {
            for batch in lane_specs.chunks(MAX_GDN_BATCHED_DECODE_LANES) {
                let mut tree_lanes: Vec<GdnDeferredTreeLaneArg<'_>> =
                    Vec::with_capacity(batch.len());
                for spec in batch {
                    let sess = &sessions[spec.lane_idx];
                    let gdn_state = match &sess.layers[layer_idx] {
                        LayerSessionState::Gdn(s) => s,
                        LayerSessionState::Qsa(_) => {
                            return Err(Qwen4ModelError::InvalidSession(format!(
                                "layer {layer_idx} session state mismatch (expected GDN)"
                            )));
                        }
                    };
                    let pending = gdn_state.pending.as_ref().ok_or_else(|| {
                        Qwen4ModelError::InvalidSession(format!(
                            "missing GDN speculative buffers at layer {layer_idx}"
                        ))
                    })?;
                    let (conv_idx, parents) = if spec.tree_anc_masks.is_some() {
                        let tree_meta = sess.tree_meta.as_ref().ok_or_else(|| {
                            Qwen4ModelError::InvalidSession(format!(
                                "missing tree metadata buffers at GDN layer {layer_idx}"
                            ))
                        })?;
                        (
                            Some(&tree_meta.gdn_conv_idx_buf),
                            Some(&tree_meta.parents_buf),
                        )
                    } else {
                        (None, None)
                    };
                    tree_lanes.push(GdnDeferredTreeLaneArg {
                        lane: GdnDeferredLaneArg {
                            row_offset: spec.row_offset,
                            tokens: spec.rows,
                            pending_tokens: sess.spec_gdn_pending_rows,
                            cap_rows: pending.cap_rows,
                            cur_slot: sess.spec_gdn_active,
                            conv_state: gdn_state.active_conv_state(),
                            recurrent_state: &gdn_state.recurrent_state,
                            pending_slab: &pending.slab,
                        },
                        conv_idx,
                        parents,
                    });
                }
                encode_gdn_deferred_prep_tree_f32_batched8(
                    enc,
                    &tree_lanes,
                    total_rows,
                    conv_dim,
                    hv,
                    hk,
                    dk,
                    &self.scratch.gdn_qkv,
                    &self.scratch.gdn_a,
                    &self.scratch.gdn_b,
                    &gdn.conv1d_weight_bf16,
                    &gdn.a_log,
                    &gdn.dt_bias,
                )?;
                encode_gdn_step_tree_wy_deferred_batched8(
                    enc,
                    &tree_lanes,
                    total_rows,
                    hv,
                    dv,
                    dk,
                    hk,
                    &self.scratch.gdn_delta_out,
                )?;
            }
        } else {
            // SLOW PATH (unbatched GDN fallback): runs standalone `gdn_gates` plus a per-lane serial
            // `copy_f32` + `conv1d_silu_deferred` + `normalize_qk_warp` + 3x `copy_f32` +
            // `gdn_step_deferred` loop (~12x more dispatches and serialized multi-lane execution).
            // Only intended for speculative tree masks, `rows > 16`, non-128 head dims, or non-deferred
            // prefill; linear-chain speculative verify must hit Fast Path S (MXU) or `batched_f32_deferred`.
            enc.bind(0, &self.scratch.gdn_a);
            enc.bind(1, &self.scratch.gdn_b);
            enc.bind(2, &gdn.a_log);
            enc.bind(3, &gdn.dt_bias);
            enc.bind(4, &self.scratch.gdn_g);
            enc.bind(5, &self.scratch.gdn_beta);
            enc.set_u32x2(6, [total_rows as u32, hv as u32]);
            enc.dispatch(GDN_GATES_KERNEL, total_rows * hv, 1, 1)?;

            if speculative_deferred {
                for spec in lane_specs {
                    let sess = &sessions[spec.lane_idx];
                    let gdn_state = match &sess.layers[layer_idx] {
                        LayerSessionState::Gdn(s) => s,
                        LayerSessionState::Qsa(_) => {
                            return Err(Qwen4ModelError::InvalidSession(format!(
                                "layer {layer_idx} session state mismatch (expected GDN)"
                            )));
                        }
                    };
                    let qkv_off = spec.row_offset * conv_row_bytes;
                    let conv_view = self.device.buffer_view(
                        &self.scratch.gdn_conv_out,
                        qkv_off,
                        spec.rows * conv_row_bytes,
                    )?;
                    let g_view = self.device.buffer_view(
                        &self.scratch.gdn_g,
                        spec.row_offset * gate_row_bytes,
                        spec.rows * gate_row_bytes,
                    )?;
                    let beta_view = self.device.buffer_view(
                        &self.scratch.gdn_beta,
                        spec.row_offset * gate_row_bytes,
                        spec.rows * gate_row_bytes,
                    )?;
                    let delta_view = self.device.buffer_view(
                        &self.scratch.gdn_delta_out,
                        spec.row_offset * val_row_bytes,
                        spec.rows * val_row_bytes,
                    )?;

                    let pending = gdn_state.pending.as_ref().ok_or_else(|| {
                        Qwen4ModelError::InvalidSession(format!(
                            "missing GDN speculative buffers at layer {layer_idx}"
                        ))
                    })?;
                    let cur = sess.spec_gdn_active;
                    let nxt = cur ^ 1;
                    let p_rows = sess.spec_gdn_pending_rows;
                    let qkv_src = self.device.buffer_view(
                        &self.scratch.gdn_qkv,
                        qkv_off,
                        spec.rows * conv_row_bytes,
                    )?;
                    let qkv_dst = self.device.buffer_view(
                        &pending.qkv[nxt],
                        0,
                        spec.rows * conv_row_bytes,
                    )?;
                    encode_copy_f32(enc, &qkv_src, &qkv_dst, spec.rows * conv_dim)?;

                    if spec.tree_anc_masks.is_some() {
                        let tree_meta = sess.tree_meta.as_ref().ok_or_else(|| {
                            Qwen4ModelError::InvalidSession(format!(
                                "missing tree metadata buffers at GDN layer {layer_idx}"
                            ))
                        })?;
                        encode_conv1d_silu_tree_deferred(
                            enc,
                            p_rows,
                            spec.rows,
                            conv_dim,
                            &pending.qkv[cur],
                            &qkv_src,
                            &gdn.conv1d_weight_bf16,
                            &tree_meta.gdn_conv_idx_buf,
                            &conv_view,
                            gdn_state.active_conv_state(),
                        )?;
                    } else {
                        encode_conv1d_silu_deferred(
                            enc,
                            p_rows,
                            spec.rows,
                            conv_dim,
                            &pending.qkv[cur],
                            &qkv_src,
                            &gdn.conv1d_weight_bf16,
                            &conv_view,
                            gdn_state.active_conv_state(),
                        )?;
                    }

                    if !encode_normalize_qk_warp_any_rows(
                        enc, &conv_view, spec.rows, hk, dk, conv_dim, key_dim,
                    )? {
                        enc.bind(0, &conv_view);
                        enc.bind_at(1, &conv_view, key_dim * size_of::<f32>());
                        enc.set_u32x4(2, [spec.rows as u32, hk as u32, dk as u32, conv_dim as u32]);
                        enc.set_f32x2(3, [(dk as f32).powf(-0.5), 1e-6]);
                        enc.dispatch(NORMALIZE_QK_KERNEL, spec.rows, hk, 1)?;
                    }

                    let conv_dst = self.device.buffer_view(
                        &pending.conv[nxt],
                        0,
                        spec.rows * conv_row_bytes,
                    )?;
                    let g_dst =
                        self.device
                            .buffer_view(&pending.g[nxt], 0, spec.rows * gate_row_bytes)?;
                    let beta_dst = self.device.buffer_view(
                        &pending.beta[nxt],
                        0,
                        spec.rows * gate_row_bytes,
                    )?;
                    encode_copy_f32(enc, &conv_view, &conv_dst, spec.rows * conv_dim)?;
                    encode_copy_f32(enc, &g_view, &g_dst, spec.rows * hv)?;
                    encode_copy_f32(enc, &beta_view, &beta_dst, spec.rows * hv)?;

                    if spec.tree_anc_masks.is_some() {
                        let tree_meta = sess.tree_meta.as_ref().ok_or_else(|| {
                            Qwen4ModelError::InvalidSession(format!(
                                "missing tree metadata buffers at GDN layer {layer_idx}"
                            ))
                        })?;
                        let tree_shape =
                            GdnTreeDeferredShape::new(p_rows, spec.rows, hv, dv, dk, hk, key_dim)?;
                        encode_gdn_step_tree_deferred(
                            enc,
                            tree_shape,
                            &pending.conv[cur],
                            &pending.g[cur],
                            &pending.beta[cur],
                            &conv_view,
                            &g_view,
                            &beta_view,
                            &tree_meta.parents_buf,
                            &gdn_state.recurrent_state,
                            &delta_view,
                        )?;
                    } else {
                        let def_shape =
                            GdnDeferredShape::new(p_rows, spec.rows, hv, dv, dk, hk, key_dim)?;
                        encode_gdn_step_deferred(
                            enc,
                            def_shape,
                            &pending.conv[cur],
                            &pending.g[cur],
                            &pending.beta[cur],
                            &conv_view,
                            &g_view,
                            &beta_view,
                            &gdn_state.recurrent_state,
                            &delta_view,
                        )?;
                    }
                }
            } else if has_in_loop {
                let spec = &lane_specs[0];
                let gdn_state = match &sessions[spec.lane_idx].layers[layer_idx] {
                    LayerSessionState::Gdn(s) => s,
                    LayerSessionState::Qsa(_) => {
                        return Err(Qwen4ModelError::InvalidSession(format!(
                            "layer {layer_idx} session state mismatch (expected GDN)"
                        )));
                    }
                };
                let mut segs: Vec<(usize, usize, Option<&Qwen4GpuStateCapture>)> =
                    Vec::with_capacity(in_loop_checkpoints.len() + 1);
                let mut seg_start = 0usize;
                for ckpt in in_loop_checkpoints {
                    segs.push((seg_start, ckpt.row_end, Some(ckpt.capture)));
                    seg_start = ckpt.row_end;
                }
                if seg_start < total_rows {
                    segs.push((seg_start, total_rows, None));
                }
                for (s0, s1, cap_opt) in segs {
                    let seg_rows = s1 - s0;
                    let qkv_off = s0 * conv_row_bytes;
                    encode_conv1d_silu(
                        enc,
                        &self.scratch.gdn_qkv,
                        qkv_off,
                        &gdn.conv1d_weight_bf16,
                        &self.scratch.gdn_conv_out,
                        qkv_off,
                        gdn_state.active_conv_state(),
                        seg_rows,
                        conv_dim,
                    )?;
                    let conv_view = self.device.buffer_view(
                        &self.scratch.gdn_conv_out,
                        qkv_off,
                        seg_rows * conv_row_bytes,
                    )?;
                    if !encode_normalize_qk_warp_any_rows(
                        enc, &conv_view, seg_rows, hk, dk, conv_dim, key_dim,
                    )? {
                        enc.bind(0, &conv_view);
                        enc.bind_at(1, &conv_view, key_dim * size_of::<f32>());
                        enc.set_u32x4(2, [seg_rows as u32, hk as u32, dk as u32, conv_dim as u32]);
                        enc.set_f32x2(3, [(dk as f32).powf(-0.5), 1e-6]);
                        enc.dispatch(NORMALIZE_QK_KERNEL, seg_rows, hk, 1)?;
                    }
                    let g_view = self.device.buffer_view(
                        &self.scratch.gdn_g,
                        s0 * gate_row_bytes,
                        seg_rows * gate_row_bytes,
                    )?;
                    let beta_view = self.device.buffer_view(
                        &self.scratch.gdn_beta,
                        s0 * gate_row_bytes,
                        seg_rows * gate_row_bytes,
                    )?;
                    let delta_view = self.device.buffer_view(
                        &self.scratch.gdn_delta_out,
                        s0 * val_row_bytes,
                        seg_rows * val_row_bytes,
                    )?;
                    let step_shape = GdnStepShape::new(seg_rows, hv, dv, dk, hk, key_dim)?;
                    if seg_rows <= 16 {
                        encode_gdn_step(
                            enc,
                            step_shape,
                            &conv_view,
                            &g_view,
                            &beta_view,
                            &gdn_state.recurrent_state,
                            &delta_view,
                        )?;
                    } else if enc.supports_w4a8_mxu() && supports_gdn_wy_tensor_prefill(step_shape)
                    {
                        encode_gdn_wy_tensor_prefill_ext(
                            enc,
                            step_shape,
                            &conv_view,
                            &g_view,
                            &beta_view,
                            &gdn_state.recurrent_state,
                            &delta_view,
                            false,
                            &self.scratch.gdn_wy_workspace,
                        )?;
                    } else if dk.is_multiple_of(16) && dv.is_multiple_of(8) {
                        encode_gdn_wy_prefill(
                            enc,
                            step_shape,
                            &conv_view,
                            &g_view,
                            &beta_view,
                            &gdn_state.recurrent_state,
                            &delta_view,
                            &self.scratch.gdn_wy_workspace,
                        )?;
                    } else {
                        encode_gdn_step(
                            enc,
                            step_shape,
                            &conv_view,
                            &g_view,
                            &beta_view,
                            &gdn_state.recurrent_state,
                            &delta_view,
                        )?;
                    }
                    if let Some(cap) = cap_opt {
                        sessions[spec.lane_idx]
                            .encode_gpu_gdn_layer_capture_at(enc, layer_idx, cap)?;
                    }
                }
            } else {
                for spec in lane_specs {
                    let gdn_state = match &sessions[spec.lane_idx].layers[layer_idx] {
                        LayerSessionState::Gdn(s) => s,
                        LayerSessionState::Qsa(_) => {
                            return Err(Qwen4ModelError::InvalidSession(format!(
                                "layer {layer_idx} session state mismatch (expected GDN)"
                            )));
                        }
                    };
                    let qkv_off = spec.row_offset * conv_row_bytes;
                    encode_conv1d_silu(
                        enc,
                        &self.scratch.gdn_qkv,
                        qkv_off,
                        &gdn.conv1d_weight_bf16,
                        &self.scratch.gdn_conv_out,
                        qkv_off,
                        gdn_state.active_conv_state(),
                        spec.rows,
                        conv_dim,
                    )?;
                }

                // Batched L2 q/k normalization across all rows in one dispatch.
                if !encode_normalize_qk_warp_any_rows(
                    enc,
                    &self.scratch.gdn_conv_out,
                    total_rows,
                    hk,
                    dk,
                    conv_dim,
                    key_dim,
                )? {
                    enc.bind(0, &self.scratch.gdn_conv_out);
                    enc.bind_at(1, &self.scratch.gdn_conv_out, key_dim * size_of::<f32>());
                    enc.set_u32x4(
                        2,
                        [total_rows as u32, hk as u32, dk as u32, conv_dim as u32],
                    );
                    enc.set_f32x2(3, [(dk as f32).powf(-0.5), 1e-6]);
                    enc.dispatch(NORMALIZE_QK_KERNEL, total_rows, hk, 1)?;
                }

                for spec in lane_specs {
                    let gdn_state = match &sessions[spec.lane_idx].layers[layer_idx] {
                        LayerSessionState::Gdn(s) => s,
                        LayerSessionState::Qsa(_) => unreachable!("validated above"),
                    };
                    let qkv_off = spec.row_offset * conv_row_bytes;
                    let conv_view = self.device.buffer_view(
                        &self.scratch.gdn_conv_out,
                        qkv_off,
                        spec.rows * conv_row_bytes,
                    )?;
                    let g_view = self.device.buffer_view(
                        &self.scratch.gdn_g,
                        spec.row_offset * gate_row_bytes,
                        spec.rows * gate_row_bytes,
                    )?;
                    let beta_view = self.device.buffer_view(
                        &self.scratch.gdn_beta,
                        spec.row_offset * gate_row_bytes,
                        spec.rows * gate_row_bytes,
                    )?;
                    let delta_view = self.device.buffer_view(
                        &self.scratch.gdn_delta_out,
                        spec.row_offset * val_row_bytes,
                        spec.rows * val_row_bytes,
                    )?;
                    let step_shape = GdnStepShape::new(spec.rows, hv, dv, dk, hk, key_dim)?;
                    let small_single_lane = (1..=16).contains(&total_rows) && lane_specs.len() == 1;
                    if small_single_lane {
                        encode_gdn_step(
                            enc,
                            step_shape,
                            &conv_view,
                            &g_view,
                            &beta_view,
                            &gdn_state.recurrent_state,
                            &delta_view,
                        )?;
                    } else if spec.rows >= 16
                        && enc.supports_w4a8_mxu()
                        && supports_gdn_wy_tensor_prefill(step_shape)
                    {
                        encode_gdn_wy_tensor_prefill_ext(
                            enc,
                            step_shape,
                            &conv_view,
                            &g_view,
                            &beta_view,
                            &gdn_state.recurrent_state,
                            &delta_view,
                            false,
                            &self.scratch.gdn_wy_workspace,
                        )?;
                    } else if spec.rows >= 4 && dk.is_multiple_of(16) && dv.is_multiple_of(8) {
                        encode_gdn_wy_prefill(
                            enc,
                            step_shape,
                            &conv_view,
                            &g_view,
                            &beta_view,
                            &gdn_state.recurrent_state,
                            &delta_view,
                            &self.scratch.gdn_wy_workspace,
                        )?;
                    } else {
                        encode_gdn_step(
                            enc,
                            step_shape,
                            &conv_view,
                            &g_view,
                            &beta_view,
                            &gdn_state.recurrent_state,
                            &delta_view,
                        )?;
                    }
                }
            }
        }

        // Output norm + gate (`sigmoid` for Qwen4, `silu` fallback) -> `out_proj`.
        if out_proj_raw_f16 {
            let out_raw = match fused_raw_f16_out {
                Some(raw) => raw,
                None => encode_gdn_norm_sigmoid_to_f16_into(
                    enc,
                    total_rows,
                    hv,
                    dv,
                    text.rms_norm_eps,
                    &self.scratch.gdn_delta_out,
                    &self.scratch.gdn_z,
                    None,
                    &gdn.norm_weight,
                    &self.scratch.linear_activation,
                )?,
            };
            if let Some(pl_bf16) = as_planar_bf16(&gdn.out_proj, gdn.out_proj_planar.as_ref()) {
                if total_rows <= 32 {
                    let (sched, req_kernel) =
                        bf16_planar_m16_schedule_and_kernel(total_rows, pl_bf16.out_features);
                    if self
                        .device
                        .max_threads_per_threadgroup(req_kernel)
                        .is_some()
                    {
                        let _ = encode_bf16_planar_matmul_f16a_m16_typed(
                            enc,
                            &out_raw,
                            pl_bf16,
                            &self.scratch.attn_branch,
                            pl_bf16.out_features,
                            false,
                            sched,
                        )?;
                        return Ok(false);
                    }
                } else if enc.supports_w4a8_mxu() {
                    let _ = encode_linear_typed(
                        enc,
                        LinearParams::f32_out(
                            total_rows,
                            pl_bf16.out_features,
                            pl_bf16.in_features,
                        ),
                        LinearInput::RawF16(out_raw),
                        LinearWeight::Bf16Planar(pl_bf16),
                        &self.scratch.attn_branch,
                        LinearScratch::new(),
                    )?;
                    return Ok(false);
                }
            }
            if total_rows <= 8
                && self
                    .device
                    .max_threads_per_threadgroup(Q8_PLANAR_MATMUL_TENSOR_F16A_SK8_R8_KERNEL)
                    .is_some()
            {
                if let Some(PlanarAffineWeight::Q8(ref pl8)) = gdn.out_proj_planar {
                    let _ = encode_q8_planar_matmul_f16a_m16_typed(
                        enc,
                        &out_raw,
                        pl8,
                        &self.scratch.attn_branch,
                        pl8.out_features,
                        false,
                        PlanarM16Schedule::Sk8M16,
                    )?;
                    return Ok(false);
                }
            }
            let _ = self.encode_model_linear_raw_f16(
                enc,
                total_rows,
                &gdn.out_proj,
                &self.scratch.gdn_gated,
                &self.scratch.attn_branch,
                prefer_w4a8,
                Some(out_raw),
            )?;
            return Ok(false);
        }

        // SLOW PATH (unfused GDN output gate + separate `f32_to_f16`): writes intermediate FP32
        // `[rows, val_dim]` to `gdn_gated` before `out_proj` re-reads and converts it. On `rows in
        // 2..=32` with `Sigmoid` gate, `dv == 128`, and `Q6`/`Q8` `out_proj`, `out_proj_raw_f16`
        // above (`gdn_norm_sigmoid_to_f16`) must handle the projection instead.
        match text.output_gate_type {
            OutputGateType::Sigmoid => {
                if dv == 128 {
                    encode_gdn_norm_sigmoid_f32(
                        enc,
                        total_rows,
                        hv,
                        dv,
                        text.rms_norm_eps,
                        &self.scratch.gdn_delta_out,
                        &self.scratch.gdn_z,
                        None,
                        &gdn.norm_weight,
                        &self.scratch.gdn_gated,
                    )?;
                } else {
                    let norm_shape =
                        GroupedRmsNormShape::new(total_rows, hv, dv, text.rms_norm_eps)?;
                    encode_grouped_rmsnorm(
                        enc,
                        norm_shape,
                        &self.scratch.gdn_delta_out,
                        &gdn.norm_weight_tiled,
                        &self.scratch.gdn_normed,
                    )?;
                    enc.bind(0, &self.scratch.gdn_normed);
                    enc.bind(1, &self.scratch.gdn_z);
                    enc.bind(2, &self.scratch.gdn_gated);
                    enc.dispatch(MUL_SIGMOID_KERNEL, total_rows * val_dim, 1, 1)?;
                }
            }
            OutputGateType::Silu => {
                enc.bind(0, &self.scratch.gdn_delta_out);
                enc.bind(1, &self.scratch.gdn_z);
                enc.bind(2, &gdn.norm_weight);
                enc.bind(3, &self.scratch.gdn_gated);
                enc.set_u32x3(4, [total_rows as u32, hv as u32, dv as u32]);
                enc.set_f32(5, text.rms_norm_eps);
                enc.dispatch(GDN_NORM_GATE_KERNEL, total_rows, hv, 1)?;
            }
        }

        self.encode_model_linear(
            enc,
            total_rows,
            &gdn.out_proj,
            &self.scratch.gdn_gated,
            &self.scratch.attn_branch,
            prefer_w4a8,
        )?;
        Ok(false)
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_qsa_layer(
        &self,
        enc: &Encoder<'_>,
        qsa: &QsaGpuWeights,
        sessions: &[&mut Qwen4Session],
        layer_idx: usize,
        lane_specs: &[LaneRunSpec],
        total_rows: usize,
        prefer_w4a8: bool,
        _speculative_deferred: bool,
        mixed_act: Option<StagedAct>,
        dense_qsa_topk_ready: &mut bool,
        want_bf16_branch: bool,
    ) -> Result<bool, Qwen4ModelError> {
        let (mut qsa_mxu_act, mixed_raw_act, mixed_bf16_act) = match mixed_act {
            Some(StagedAct::MxuG64(act)) => (Some(act), None, None),
            Some(StagedAct::RawF16(act)) => (None, Some(act), None),
            Some(StagedAct::RawBf16(act)) => (None, None, Some(act)),
            None => (None, None, None),
        };
        let text = &self.config.text;
        let nq = text.num_attention_heads;
        let nkv = text.num_key_value_heads;
        let hd = text.head_dim;
        let q_dim = nq * hd;
        let kv_dim = nkv * hd;
        let idx_cfg = &qsa.indexer_cfg;
        let idx_hd = idx_cfg.head_dim;
        let block_topk = idx_cfg.block_topk();
        let compress_ratio = idx_cfg.compress_ratio;
        let rotary_dim = idx_cfg.rotary_dim;
        let attn_scale = 1.0f32 / (hd as f32).sqrt();

        // 1. Batched Q+gate, K, V, and raw indexer K projections + fused split/norms.
        let mut row1_views: Option<(Buffer, Buffer, Buffer, Buffer)> = None;
        if total_rows == 1 && q_dim.is_multiple_of(4) && kv_dim.is_multiple_of(4) {
            if let Some(ref qkv_idx) = qsa.qkv_idx_mxu {
                encode_q4_gemv_mxu(
                    enc,
                    1,
                    text.hidden_size,
                    &self.scratch.mixed,
                    qkv_idx,
                    &self.scratch.qsa_qkv_idx_row1,
                    0,
                    None,
                    MxuEpilogue::F32,
                )?;
                let qg_bytes = 2 * q_dim * size_of::<f32>();
                let kv_bytes = kv_dim * size_of::<f32>();
                let ik_bytes = idx_hd * size_of::<f32>();
                let qg_v = self
                    .device
                    .buffer_view(&self.scratch.qsa_qkv_idx_row1, 0, qg_bytes)?;
                let k_v =
                    self.device
                        .buffer_view(&self.scratch.qsa_qkv_idx_row1, qg_bytes, kv_bytes)?;
                let v_v = self.device.buffer_view(
                    &self.scratch.qsa_qkv_idx_row1,
                    qg_bytes + kv_bytes,
                    kv_bytes,
                )?;
                let ik_v = self.device.buffer_view(
                    &self.scratch.qsa_qkv_idx_row1,
                    qg_bytes + 2 * kv_bytes,
                    ik_bytes,
                )?;
                row1_views = Some((qg_v, k_v, v_v, ik_v));
            }
        }
        let mut used_fused_qkv_idx = false;
        let mut precomputed_sparse_idx_q = false;
        let any_sparse = lane_specs.iter().any(|sp| {
            let ab = if sp.tree_anc_masks.is_some() {
                sp.old_seq_len / compress_ratio
            } else {
                (sp.old_seq_len + sp.rows) / compress_ratio
            };
            ab > block_topk
        });
        if row1_views.is_none()
            && total_rows >= 2
            && text.hidden_size.is_multiple_of(64)
            && enc.supports_w4a8_mxu()
            && self
                .device
                .max_threads_per_threadgroup(metal::nn::SPLIT4_BF16_TO_F32_KERNEL)
                .is_some()
        {
            if let Some(ref qkv_idx) = qsa.qkv_idx_mxu {
                let use_w4a8 = total_rows >= 32
                    && prefer_w4a8
                    && self.scratch.w4a8_codes.is_some()
                    && self.scratch.w4a8_scales.is_some();
                let overlap_idx_q = !use_w4a8
                    && any_sparse
                    && matches!(qsa.index_q_proj, GpuLinearWeight::MxuQ4(_));
                if use_w4a8 {
                    let codes = self.scratch.w4a8_codes.as_ref().expect("checked Some");
                    let scales = self.scratch.w4a8_scales.as_ref().expect("checked Some");
                    let w4a8_act = match mixed_bf16_act.as_ref() {
                        Some(bf16_act)
                            if bf16_act.rows() == total_rows
                                && bf16_act.cols() == text.hidden_size =>
                        {
                            encode_bf16_to_i8_g64_typed(enc, bf16_act, codes, scales)?
                        }
                        _ => encode_f32_to_i8_g64_into(
                            enc,
                            total_rows,
                            text.hidden_size,
                            &self.scratch.mixed,
                            codes,
                            scales,
                        )?,
                    };
                    encode_q4_matmul_w4a8_mxu(
                        enc,
                        total_rows,
                        text.hidden_size,
                        w4a8_act.codes(),
                        w4a8_act.scales(),
                        qkv_idx,
                        &self.scratch.gdn_qzba_bf16,
                        0,
                        None,
                        MxuEpilogue::Bf16,
                        MxuSchedule::Auto,
                    )?;
                    encode_split4_bf16_to_f32(
                        enc,
                        total_rows,
                        [2 * q_dim, kv_dim, kv_dim, idx_hd],
                        &self.scratch.gdn_qzba_bf16,
                        [
                            &self.scratch.qsa_q_and_gate,
                            &self.scratch.qsa_k_raw,
                            &self.scratch.qsa_v_raw,
                            &self.scratch.qsa_idx_k_raw_tmp,
                        ],
                    )?;
                } else {
                    let mxu_act = match qsa_mxu_act.take() {
                        Some(act) if act.rows() == total_rows && act.cols() == text.hidden_size => {
                            act
                        }
                        _ => encode_f32_to_f16_g64_into(
                            enc,
                            total_rows,
                            text.hidden_size,
                            &self.scratch.mixed,
                            &self.scratch.linear_activation,
                            &self.scratch.linear_row_sums,
                        )?,
                    };
                    if overlap_idx_q {
                        let GpuLinearWeight::MxuQ4(ref idx_q_mxu) = qsa.index_q_proj else {
                            unreachable!("checked MxuQ4 above");
                        };
                        let idx_norm_shape = GroupedRmsNormShape::new(
                            total_rows,
                            idx_cfg.num_heads,
                            idx_cfg.head_dim,
                            idx_cfg.rms_norm_eps,
                        )?;
                        enc.with_concurrent(|| {
                            // Wave 1: fused QKV+idxK projection || narrow index_q_proj (16 TGs).
                            encode_q4_matmul_w4a16_mxu(
                                enc,
                                total_rows,
                                text.hidden_size,
                                mxu_act.half(),
                                mxu_act.scales(),
                                qkv_idx,
                                &self.scratch.gdn_qzba_bf16,
                                0,
                                None,
                                MxuEpilogue::Bf16,
                            )?;
                            encode_q4_matmul_w4a16_mxu(
                                enc,
                                total_rows,
                                text.hidden_size,
                                mxu_act.half(),
                                mxu_act.scales(),
                                idx_q_mxu,
                                &self.scratch.qsa_idx_q_raw,
                                0,
                                None,
                                MxuEpilogue::F32,
                            )?;
                            enc.memory_barrier_buffers();

                            // Wave 2: split4 BF16->F32 || index_q grouped RMSNorm.
                            encode_split4_bf16_to_f32(
                                enc,
                                total_rows,
                                [2 * q_dim, kv_dim, kv_dim, idx_hd],
                                &self.scratch.gdn_qzba_bf16,
                                [
                                    &self.scratch.qsa_q_and_gate,
                                    &self.scratch.qsa_k_raw,
                                    &self.scratch.qsa_v_raw,
                                    &self.scratch.qsa_idx_k_raw_tmp,
                                ],
                            )?;
                            encode_grouped_rmsnorm(
                                enc,
                                idx_norm_shape,
                                &self.scratch.qsa_idx_q_raw,
                                &qsa.index_q_norm_tiled_one_centered,
                                &self.scratch.qsa_idx_q_norm,
                            )
                        })?;
                        precomputed_sparse_idx_q = true;
                    } else {
                        encode_q4_matmul_w4a16_mxu(
                            enc,
                            total_rows,
                            text.hidden_size,
                            mxu_act.half(),
                            mxu_act.scales(),
                            qkv_idx,
                            &self.scratch.gdn_qzba_bf16,
                            0,
                            None,
                            MxuEpilogue::Bf16,
                        )?;
                        encode_split4_bf16_to_f32(
                            enc,
                            total_rows,
                            [2 * q_dim, kv_dim, kv_dim, idx_hd],
                            &self.scratch.gdn_qzba_bf16,
                            [
                                &self.scratch.qsa_q_and_gate,
                                &self.scratch.qsa_k_raw,
                                &self.scratch.qsa_v_raw,
                                &self.scratch.qsa_idx_k_raw_tmp,
                            ],
                        )?;
                    }
                    qsa_mxu_act = Some(mxu_act);
                }
                used_fused_qkv_idx = true;
            }
        }
        if row1_views.is_none() && !used_fused_qkv_idx {
            let mut used_planar_qkv = false;
            if total_rows > 16
                && text.hidden_size.is_multiple_of(64)
                && enc.supports_w4a8_mxu()
                && self
                    .device
                    .max_threads_per_threadgroup(PLANAR_SIBLING_MATMUL_TENSOR_BF16A_M64_KERNEL)
                    .is_some()
            {
                if let Some(ref bf16_act) = mixed_bf16_act {
                    if bf16_act.rows() == total_rows && bf16_act.cols() == text.hidden_size {
                        let w4a8_pair = (prefer_w4a8 && total_rows > 32)
                            .then(|| {
                                self.scratch
                                    .w4a8_codes
                                    .as_ref()
                                    .zip(self.scratch.w4a8_scales.as_ref())
                            })
                            .flatten();
                        if let (
                            Some((codes, scales)),
                            Some(q_pl),
                            Some(k_pl),
                            Some(v_pl),
                            Some(ik_pl),
                        ) = (
                            w4a8_pair,
                            qsa.q_proj_planar
                                .as_ref()
                                .filter(|p| !matches!(p, PlanarAffineWeight::Bf16(_))),
                            qsa.k_proj_planar
                                .as_ref()
                                .filter(|p| !matches!(p, PlanarAffineWeight::Bf16(_))),
                            qsa.v_proj_planar
                                .as_ref()
                                .filter(|p| !matches!(p, PlanarAffineWeight::Bf16(_))),
                            qsa.index_k_proj_planar
                                .as_ref()
                                .filter(|p| !matches!(p, PlanarAffineWeight::Bf16(_))),
                        ) {
                            let i8_act = encode_bf16_to_i8_g64_typed(enc, bf16_act, codes, scales)?;
                            encode_planar_w_a8_typed(
                                enc,
                                &i8_act,
                                q_pl,
                                &self.scratch.qsa_q_and_gate,
                                2 * q_dim,
                                false,
                            )?;
                            encode_planar_w_a8_typed(
                                enc,
                                &i8_act,
                                k_pl,
                                &self.scratch.qsa_k_raw,
                                kv_dim,
                                false,
                            )?;
                            encode_planar_w_a8_typed(
                                enc,
                                &i8_act,
                                v_pl,
                                &self.scratch.qsa_v_raw,
                                kv_dim,
                                false,
                            )?;
                            encode_planar_w_a8_typed(
                                enc,
                                &i8_act,
                                ik_pl,
                                &self.scratch.qsa_idx_k_raw_tmp,
                                idx_hd,
                                false,
                            )?;
                            qsa_mxu_act = None;
                            used_planar_qkv = true;
                        } else if let (Some(q_w), Some(k_w), Some(v_w), Some(ik_w)) = (
                            as_planar_sibling_weight(&qsa.q_proj, qsa.q_proj_planar.as_ref()),
                            as_planar_sibling_weight(&qsa.k_proj, qsa.k_proj_planar.as_ref()),
                            as_planar_sibling_weight(&qsa.v_proj, qsa.v_proj_planar.as_ref()),
                            as_planar_sibling_weight(
                                &qsa.index_k_proj,
                                qsa.index_k_proj_planar.as_ref(),
                            ),
                        ) {
                            let _ = encode_planar_siblings_bf16a_typed(
                                enc,
                                bf16_act,
                                &[
                                    PlanarSiblingLeg {
                                        weight: q_w,
                                        out: &self.scratch.qsa_q_and_gate,
                                        out_byte_offset: 0,
                                        out_stride: 2 * q_dim,
                                    },
                                    PlanarSiblingLeg {
                                        weight: k_w,
                                        out: &self.scratch.qsa_k_raw,
                                        out_byte_offset: 0,
                                        out_stride: kv_dim,
                                    },
                                    PlanarSiblingLeg {
                                        weight: v_w,
                                        out: &self.scratch.qsa_v_raw,
                                        out_byte_offset: 0,
                                        out_stride: kv_dim,
                                    },
                                    PlanarSiblingLeg {
                                        weight: ik_w,
                                        out: &self.scratch.qsa_idx_k_raw_tmp,
                                        out_byte_offset: 0,
                                        out_stride: idx_hd,
                                    },
                                ],
                                false,
                            )?;
                            qsa_mxu_act = None;
                            used_planar_qkv = true;
                        }
                    }
                }
            }
            if !used_planar_qkv {
                let qsa_small_raw_f16 = match mixed_raw_act {
                    Some(raw_f16) => Some(raw_f16),
                    None if (2..=32).contains(&total_rows)
                        && as_planar_bf16(&qsa.q_proj, qsa.q_proj_planar.as_ref()).is_some()
                        && text.hidden_size.is_multiple_of(64)
                        && self.scratch.linear_activation.len()
                            >= total_rows * text.hidden_size * size_of::<u16>()
                        && self
                            .device
                            .max_threads_per_threadgroup(
                                if as_planar_bf16(&qsa.k_proj, qsa.k_proj_planar.as_ref()).is_some()
                                    && as_planar_bf16(&qsa.v_proj, qsa.v_proj_planar.as_ref())
                                        .is_some()
                                    && as_planar_bf16(
                                        &qsa.index_k_proj,
                                        qsa.index_k_proj_planar.as_ref(),
                                    )
                                    .is_some()
                                {
                                    bf16_planar_sibling_m16_schedule_and_kernel(
                                        total_rows,
                                        text.hidden_size,
                                    )
                                    .1
                                } else if total_rows <= 8 {
                                    PLANAR_SIBLING_MATMUL_TENSOR_F16A_SK4_R8_KERNEL
                                } else if total_rows <= 16 {
                                    PLANAR_SIBLING_MATMUL_TENSOR_F16A_SK4_M16_KERNEL
                                } else {
                                    PLANAR_SIBLING_MATMUL_TENSOR_F16A_SK4_R32_KERNEL
                                },
                            )
                            .is_some() =>
                    {
                        Some(encode_f32_to_f16_into(
                            enc,
                            &self.scratch.mixed,
                            &self.scratch.linear_activation,
                            total_rows,
                            text.hidden_size,
                        )?)
                    }
                    None => None,
                };
                if let Some(raw_f16) = qsa_small_raw_f16 {
                    let mut used_planar_small = false;
                    if (2..=32).contains(&total_rows)
                        && text.hidden_size.is_multiple_of(64)
                        && raw_f16.rows() == total_rows
                        && raw_f16.cols() == text.hidden_size
                    {
                        if let (Some(q_w), Some(k_w), Some(v_w), Some(ik_w)) = (
                            as_planar_sibling_weight(&qsa.q_proj, qsa.q_proj_planar.as_ref()),
                            as_planar_sibling_weight(&qsa.k_proj, qsa.k_proj_planar.as_ref()),
                            as_planar_sibling_weight(&qsa.v_proj, qsa.v_proj_planar.as_ref()),
                            as_planar_sibling_weight(
                                &qsa.index_k_proj,
                                qsa.index_k_proj_planar.as_ref(),
                            ),
                        ) {
                            let all_bf16 = matches!(q_w, PlanarSiblingWeight::PlanarBf16(_))
                                && matches!(k_w, PlanarSiblingWeight::PlanarBf16(_))
                                && matches!(v_w, PlanarSiblingWeight::PlanarBf16(_))
                                && matches!(ik_w, PlanarSiblingWeight::PlanarBf16(_));
                            let (schedule, req_kernel) = if all_bf16 {
                                bf16_planar_sibling_m16_schedule_and_kernel(
                                    total_rows,
                                    text.hidden_size,
                                )
                            } else if total_rows <= 8 {
                                (
                                    PlanarM16Schedule::Sk4M16,
                                    PLANAR_SIBLING_MATMUL_TENSOR_F16A_SK4_R8_KERNEL,
                                )
                            } else if total_rows <= 16 {
                                (
                                    PlanarM16Schedule::Sk4M16,
                                    PLANAR_SIBLING_MATMUL_TENSOR_F16A_SK4_M16_KERNEL,
                                )
                            } else {
                                (
                                    PlanarM16Schedule::Sk4R32,
                                    PLANAR_SIBLING_MATMUL_TENSOR_F16A_SK4_R32_KERNEL,
                                )
                            };
                            if self
                                .device
                                .max_threads_per_threadgroup(req_kernel)
                                .is_some()
                            {
                                let _ = encode_planar_siblings_f16a_m16_typed(
                                    enc,
                                    &raw_f16,
                                    &[
                                        PlanarSiblingLeg {
                                            weight: q_w,
                                            out: &self.scratch.qsa_q_and_gate,
                                            out_byte_offset: 0,
                                            out_stride: 2 * q_dim,
                                        },
                                        PlanarSiblingLeg {
                                            weight: k_w,
                                            out: &self.scratch.qsa_k_raw,
                                            out_byte_offset: 0,
                                            out_stride: kv_dim,
                                        },
                                        PlanarSiblingLeg {
                                            weight: v_w,
                                            out: &self.scratch.qsa_v_raw,
                                            out_byte_offset: 0,
                                            out_stride: kv_dim,
                                        },
                                        PlanarSiblingLeg {
                                            weight: ik_w,
                                            out: &self.scratch.qsa_idx_k_raw_tmp,
                                            out_byte_offset: 0,
                                            out_stride: idx_hd,
                                        },
                                    ],
                                    false,
                                    schedule,
                                )?;
                                qsa_mxu_act = None;
                                used_planar_small = true;
                            }
                        }
                    }
                    if !used_planar_small {
                        let _ = self.encode_model_linear_siblings_raw_f16(
                            enc,
                            total_rows,
                            &self.scratch.mixed,
                            &[
                                (&qsa.q_proj, &self.scratch.qsa_q_and_gate),
                                (&qsa.k_proj, &self.scratch.qsa_k_raw),
                                (&qsa.v_proj, &self.scratch.qsa_v_raw),
                                (&qsa.index_k_proj, &self.scratch.qsa_idx_k_raw_tmp),
                            ],
                            prefer_w4a8,
                            None,
                            Some(raw_f16),
                        )?;
                        qsa_mxu_act = None;
                    }
                } else {
                    qsa_mxu_act = self.encode_model_linear_siblings_ext(
                        enc,
                        total_rows,
                        &self.scratch.mixed,
                        &[
                            (&qsa.q_proj, &self.scratch.qsa_q_and_gate),
                            (&qsa.k_proj, &self.scratch.qsa_k_raw),
                            (&qsa.v_proj, &self.scratch.qsa_v_raw),
                            (&qsa.index_k_proj, &self.scratch.qsa_idx_k_raw_tmp),
                        ],
                        prefer_w4a8,
                        qsa_mxu_act.take(),
                    )?;
                }
            }
        }
        let (qg_buf, k_raw_buf, v_raw_buf, idx_k_raw_buf) = match row1_views.as_ref() {
            Some((qg, k, v, ik)) => (qg, k, v, ik),
            None => (
                &self.scratch.qsa_q_and_gate,
                &self.scratch.qsa_k_raw,
                &self.scratch.qsa_v_raw,
                &self.scratch.qsa_idx_k_raw_tmp,
            ),
        };

        let fused_qknorm = encode_qgate_split_qknorm_any_rows_f32(
            enc,
            total_rows,
            nq,
            nkv,
            hd,
            text.rms_norm_eps,
            qg_buf,
            k_raw_buf,
            &qsa.q_norm_one_centered,
            &qsa.k_norm_one_centered,
            &self.scratch.qsa_q_normed,
            &self.scratch.qsa_gate,
        )?;
        if !fused_qknorm {
            enc.bind(0, qg_buf);
            enc.bind(1, &self.scratch.qsa_q_raw);
            enc.bind(2, &self.scratch.qsa_gate);
            enc.set_u32x3(3, [total_rows as u32, nq as u32, hd as u32]);
            enc.dispatch(SPLIT_QGATE_KERNEL, total_rows * q_dim, 1, 1)?;

            encode_grouped_rmsnorm(
                enc,
                GroupedRmsNormShape::new(total_rows, nq, hd, text.rms_norm_eps)?,
                &self.scratch.qsa_q_raw,
                &qsa.q_norm_tiled_one_centered,
                &self.scratch.qsa_q_normed,
            )?;
            encode_grouped_rmsnorm(
                enc,
                GroupedRmsNormShape::new(total_rows, nkv, hd, text.rms_norm_eps)?,
                k_raw_buf,
                &qsa.k_norm_tiled_one_centered,
                &self.scratch.qsa_k_normed,
            )?;
        }
        let k_norm_base = if fused_qknorm {
            k_raw_buf
        } else {
            &self.scratch.qsa_k_normed
        };

        // 2. Per-lane MRoPE, KV cache append, indexer pooling/scoring, and block-sparse GQA.
        let q_row_bytes = q_dim * size_of::<f32>();
        let kv_row_f32_bytes = kv_dim * size_of::<f32>();
        let idx_k_row_bytes = idx_hd * size_of::<f32>();
        let h_row_bytes = text.hidden_size * size_of::<f32>();

        let first_idx_fmt = lane_specs
            .first()
            .map(|sp| sessions[sp.lane_idx].indexer_format);
        let homogeneous_idx_fmt = first_idx_fmt.is_some_and(|fmt| {
            lane_specs
                .iter()
                .all(|sp| sessions[sp.lane_idx].indexer_format == fmt)
        });
        let batched_idx_bf16 = first_idx_fmt == Some(QsaIndexerFormat::Bf16);
        let qsa_bf16_geom_ok = !lane_specs.is_empty()
            && homogeneous_idx_fmt
            && q_dim.is_multiple_of(2)
            && kv_dim.is_multiple_of(4)
            && idx_hd.is_multiple_of(4)
            && rotary_dim > 0
            && rotary_dim.is_multiple_of(2)
            && rotary_dim <= hd;
        let batched_bf16_prep = qsa_bf16_geom_ok
            && lane_specs.iter().all(|sp| {
                sp.rows == 1
                    && sp.step_pos.is_some()
                    && sessions[sp.lane_idx].kv_format == KvFormat::Bf16
            });
        let multirow_bf16_prep = !batched_bf16_prep
            && qsa_bf16_geom_ok
            && self
                .device
                .max_threads_per_threadgroup(QSA_MULTIROW_PREP_BF16_BATCHED4_KERNEL)
                .is_some()
            && lane_specs.iter().all(|sp| {
                sp.rows > 0
                    && sp.rows <= 32_768
                    && sessions[sp.lane_idx].kv_format == KvFormat::Bf16
            });
        let multirow_int8_prep = !batched_bf16_prep
            && !multirow_bf16_prep
            && qsa_bf16_geom_ok
            && hd.is_multiple_of(32)
            && self
                .device
                .max_threads_per_threadgroup(QSA_MULTIROW_PREP_INT8_BATCHED4_KERNEL)
                .is_some()
            && lane_specs.iter().all(|sp| {
                sp.rows > 0
                    && sp.rows <= 32_768
                    && sessions[sp.lane_idx].kv_format == KvFormat::Int8
            });
        if batched_bf16_prep {
            let prep_shape = QsaDecodePrepShape::new(nq, nkv, hd, rotary_dim, idx_hd, MROPE_THETA)?;
            for batch in lane_specs.chunks(MAX_QSA_BATCHED_DECODE_LANES) {
                let mut row_indices = [0usize; MAX_QSA_BATCHED_DECODE_LANES];
                let mut old_lens = [0usize; MAX_QSA_BATCHED_DECODE_LANES];
                let mut pos_xyz = [[0i32; 3]; MAX_QSA_BATCHED_DECODE_LANES];
                let mut k_caches: Vec<&Buffer> = Vec::with_capacity(batch.len());
                let mut v_caches: Vec<&Buffer> = Vec::with_capacity(batch.len());
                let mut idx_caches: Vec<&Buffer> = Vec::with_capacity(batch.len());
                for (i, sp) in batch.iter().enumerate() {
                    let qsa_state = match &sessions[sp.lane_idx].layers[layer_idx] {
                        LayerSessionState::Qsa(s) => s,
                        LayerSessionState::Gdn(_) => {
                            return Err(Qwen4ModelError::InvalidSession(format!(
                                "layer {layer_idx} session state mismatch (expected QSA)"
                            )));
                        }
                    };
                    row_indices[i] = sp.row_offset;
                    old_lens[i] = sp.old_seq_len;
                    pos_xyz[i] = sp.step_pos.expect("checked Some above");
                    k_caches.push(qsa_state.k_cache.buffer());
                    v_caches.push(qsa_state.v_cache.buffer());
                    idx_caches.push(qsa_state.indexer_raw_keys.buffer());
                }
                encode_qsa_decode_prep_bf16_batched4_with_idx_format(
                    enc,
                    prep_shape,
                    &row_indices[..batch.len()],
                    &old_lens[..batch.len()],
                    &pos_xyz[..batch.len()],
                    total_rows,
                    &self.scratch.qsa_q_normed,
                    k_norm_base,
                    v_raw_buf,
                    idx_k_raw_buf,
                    &self.mrope_selector,
                    &self.scratch.qsa_q_rot,
                    &k_caches,
                    &v_caches,
                    &idx_caches,
                    batched_idx_bf16,
                )?;
            }
        } else if multirow_bf16_prep {
            let prep_shape = QsaDecodePrepShape::new(nq, nkv, hd, rotary_dim, idx_hd, MROPE_THETA)?;
            for batch in lane_specs.chunks(MAX_QSA_BATCHED_DECODE_LANES) {
                let mut qsa_lanes: Vec<QsaMultirowLaneArg<'_>> = Vec::with_capacity(batch.len());
                for sp in batch {
                    let sess = &sessions[sp.lane_idx];
                    let qsa_state = match &sess.layers[layer_idx] {
                        LayerSessionState::Qsa(s) => s,
                        LayerSessionState::Gdn(_) => {
                            return Err(Qwen4ModelError::InvalidSession(format!(
                                "layer {layer_idx} session state mismatch (expected QSA)"
                            )));
                        }
                    };
                    qsa_lanes.push(QsaMultirowLaneArg {
                        row_offset: sp.row_offset,
                        rows: sp.rows,
                        old_len: sp.old_seq_len,
                        positions_buf: sess.positions_buf.buffer(),
                        k_cache: qsa_state.k_cache.buffer(),
                        v_cache: qsa_state.v_cache.buffer(),
                        idx_raw_cache: qsa_state.indexer_raw_keys.buffer(),
                    });
                }
                encode_qsa_multirow_prep_bf16_batched4_with_idx_format(
                    enc,
                    prep_shape,
                    &qsa_lanes,
                    total_rows,
                    &self.scratch.qsa_q_normed,
                    k_norm_base,
                    v_raw_buf,
                    idx_k_raw_buf,
                    &self.mrope_selector,
                    &self.scratch.qsa_q_rot,
                    batched_idx_bf16,
                )?;
            }
        } else if multirow_int8_prep {
            let prep_shape = QsaDecodePrepShape::new(nq, nkv, hd, rotary_dim, idx_hd, MROPE_THETA)?;
            let kv_scales_offset = state_codec_i8_b32_scales_offset(kv_dim);
            let kv_row_bytes = kv_row_bytes(KvFormat::Int8, kv_dim)?;
            for batch in lane_specs.chunks(MAX_QSA_BATCHED_DECODE_LANES) {
                let mut qsa_lanes: Vec<QsaMultirowLaneArg<'_>> = Vec::with_capacity(batch.len());
                for sp in batch {
                    let sess = &sessions[sp.lane_idx];
                    let qsa_state = match &sess.layers[layer_idx] {
                        LayerSessionState::Qsa(s) => s,
                        LayerSessionState::Gdn(_) => {
                            return Err(Qwen4ModelError::InvalidSession(format!(
                                "layer {layer_idx} session state mismatch (expected QSA)"
                            )));
                        }
                    };
                    qsa_lanes.push(QsaMultirowLaneArg {
                        row_offset: sp.row_offset,
                        rows: sp.rows,
                        old_len: sp.old_seq_len,
                        positions_buf: sess.positions_buf.buffer(),
                        k_cache: qsa_state.k_cache.buffer(),
                        v_cache: qsa_state.v_cache.buffer(),
                        idx_raw_cache: qsa_state.indexer_raw_keys.buffer(),
                    });
                }
                encode_qsa_multirow_prep_int8_batched4_with_idx_format(
                    enc,
                    prep_shape,
                    kv_row_bytes,
                    kv_scales_offset,
                    &qsa_lanes,
                    total_rows,
                    &self.scratch.qsa_q_normed,
                    k_norm_base,
                    v_raw_buf,
                    idx_k_raw_buf,
                    &self.mrope_selector,
                    &self.scratch.qsa_q_rot,
                    batched_idx_bf16,
                )?;
            }
        }

        let single_lane = lane_specs.len() == 1;
        let idx_q_row_bytes = idx_cfg.num_heads * idx_cfg.head_dim * size_of::<f32>();
        let batched_sparse_idx_q = precomputed_sparse_idx_q || (!single_lane && any_sparse);
        if batched_sparse_idx_q && !precomputed_sparse_idx_q {
            let _ = self.encode_model_linear_ext(
                enc,
                total_rows,
                &qsa.index_q_proj,
                &self.scratch.mixed,
                &self.scratch.qsa_idx_q_raw,
                prefer_w4a8,
                qsa_mxu_act.take(),
            )?;
            encode_grouped_rmsnorm(
                enc,
                GroupedRmsNormShape::new(
                    total_rows,
                    idx_cfg.num_heads,
                    idx_cfg.head_dim,
                    idx_cfg.rms_norm_eps,
                )?,
                &self.scratch.qsa_idx_q_raw,
                &qsa.index_q_norm_tiled_one_centered,
                &self.scratch.qsa_idx_q_norm,
            )?;
        }

        // Multi-lane batched QSA tree verify (`2..=8` lanes on Apple10+):
        // fuses BF16 indexer Q-prep, BF16 block scoring, 4-pass radix top-K, and
        // TensorOps `r8` tree-masked block-sparse GQA across all active lanes in 1 launch
        // per stage per layer (halving serial dispatches and doubling GPU core occupancy at c>=2).
        let can_batched8_qsa_verify = (batched_bf16_prep
            || multirow_bf16_prep
            || multirow_int8_prep)
            && lane_specs.len() >= 2
            && lane_specs.len() <= MAX_QSA_BATCHED_VERIFY_LANES
            && enc.supports_block_sparse_tensor()
            && hd == 256
            && self
                .device
                .max_threads_per_threadgroup(BLOCK_INDEXER_TOPK_BATCHED8_KERNEL)
                .is_some()
            && self
                .device
                .max_threads_per_threadgroup(
                    BLOCK_SPARSE_GQA_TREE_BUF_TENSOR_HD256_BF16_R8_BATCHED8_KERNEL,
                )
                .is_some()
            && self
                .device
                .max_threads_per_threadgroup(
                    BLOCK_SPARSE_GQA_TREE_BUF_TENSOR_HD256_INT8_R8_BATCHED8_KERNEL,
                )
                .is_some()
            && (!any_sparse
                || (batched_sparse_idx_q
                    && self
                        .device
                        .max_threads_per_threadgroup(BLOCK_INDEXER_Q_F32_MROPE_BF16_BATCHED8_KERNEL)
                        .is_some()
                    && self
                        .device
                        .max_threads_per_threadgroup(BLOCK_INDEXER_SCORE_BF16_BATCHED8_KERNEL)
                        .is_some()));

        let mut handled_batched8 = false;
        if can_batched8_qsa_verify {
            let first_sess = &sessions[lane_specs[0].lane_idx];
            let first_kv_fmt = first_sess.kv_format;
            let first_kv_row_bytes = match &first_sess.layers[layer_idx] {
                LayerSessionState::Qsa(s) => s.kv_row_bytes,
                LayerSessionState::Gdn(_) => 0,
            };
            let idx_q_cols = idx_cfg.num_heads * idx_cfg.head_dim;
            let mut all_lanes_ok = matches!(first_kv_fmt, KvFormat::Bf16 | KvFormat::Int8)
                && first_kv_row_bytes > 0
                && self.scratch.qsa_block_indices.len()
                    >= total_rows * block_topk * size_of::<i32>()
                && self.scratch.qsa_query_ends.len() >= total_rows * size_of::<i32>();
            let mut score_stride = 0usize;
            for sp in lane_specs {
                let sess = &sessions[sp.lane_idx];
                let LayerSessionState::Qsa(qsa_state) = &sess.layers[layer_idx] else {
                    all_lanes_ok = false;
                    break;
                };
                if sp.rows == 0
                    || sp.rows > 16
                    || sess.kv_format != first_kv_fmt
                    || qsa_state.kv_row_bytes != first_kv_row_bytes
                    || matches!(sp.tree_anc_masks, Some(LaneTreeMasks::Inline(_)))
                {
                    all_lanes_ok = false;
                    break;
                }
                let active_blocks = if sp.tree_anc_masks.is_some() {
                    sp.old_seq_len / compress_ratio
                } else {
                    (sp.old_seq_len + sp.rows) / compress_ratio
                };
                if active_blocks > block_topk {
                    if qsa_state.indexer_format != QsaIndexerFormat::Bf16 {
                        all_lanes_ok = false;
                        break;
                    }
                    score_stride = score_stride.max(active_blocks);
                }
            }
            if all_lanes_ok
                && any_sparse
                && (self.scratch.qsa_cache.qsa_scores.len()
                    < total_rows * score_stride * size_of::<f32>()
                    || self.scratch.qsa_idx_q_rot.len()
                        < total_rows * idx_q_cols * size_of::<u16>())
            {
                all_lanes_ok = false;
            }

            if all_lanes_ok {
                let kv_scales_offset = match first_kv_fmt {
                    KvFormat::Int8 => state_codec_i8_b32_scales_offset(kv_dim),
                    KvFormat::Fp32 | KvFormat::Bf16 => 0,
                };
                let cfg = BlockSparseTreeBufR8Batched8Config {
                    num_q_heads: nq,
                    num_kv_heads: nkv,
                    head_dim: hd,
                    block_size: compress_ratio,
                    topk_stride: block_topk,
                    kv_format: first_kv_fmt,
                    kv_row_bytes: first_kv_row_bytes,
                    kv_scales_offset,
                    scale: attn_scale,
                };
                let mut attn_lanes: Vec<BlockSparseTreeBufR8Lane<'_>> =
                    Vec::with_capacity(lane_specs.len());
                let mut topk_lanes: Vec<BlockIndexerTopkLane> =
                    Vec::with_capacity(lane_specs.len());
                for sp in lane_specs {
                    let sess = &sessions[sp.lane_idx];
                    let LayerSessionState::Qsa(qsa_state) = &sess.layers[layer_idx] else {
                        unreachable!();
                    };
                    let (anc_masks_buf, anc_mask_offset) = match sp.tree_anc_masks.as_ref() {
                        Some(LaneTreeMasks::GpuBuf { buf, offset }) => (buf, *offset),
                        None => (&self.scratch.qsa_linear_anc_masks, 0usize),
                        Some(LaneTreeMasks::Inline(_)) => unreachable!(),
                    };
                    let old_len = sp.old_seq_len;
                    let new_len = old_len + sp.rows;
                    let active_blocks = if sp.tree_anc_masks.is_some() {
                        old_len / compress_ratio
                    } else {
                        new_len / compress_ratio
                    };
                    let is_sparse = active_blocks > block_topk;
                    let topk_for_attn = if is_sparse { block_topk } else { active_blocks };
                    let topk_for_sel = if is_sparse {
                        block_topk
                    } else {
                        active_blocks.max(1)
                    };
                    topk_lanes.push(BlockIndexerTopkLane {
                        row_offset: sp.row_offset,
                        tokens: sp.rows,
                        num_blocks: if is_sparse { active_blocks } else { 0 },
                        topk_blocks: topk_for_sel,
                        query_offset: old_len,
                        dense_only: !is_sparse,
                    });
                    attn_lanes.push(BlockSparseTreeBufR8Lane {
                        row_offset: sp.row_offset,
                        tokens: sp.rows,
                        topk_blocks: topk_for_attn,
                        cache_len: new_len,
                        tree_base: old_len,
                        anc_mask_offset,
                        k_cache: qsa_state.k_cache.buffer(),
                        v_cache: qsa_state.v_cache.buffer(),
                        anc_masks_buf,
                    });
                }

                let splits = select_block_sparse_tree_r8_batched8_splits(
                    cfg,
                    &attn_lanes,
                    self.scratch.qsa_split_partial.len(),
                    self.scratch.qsa_split_meta.len(),
                );
                let ws = block_sparse_tree_r8_batched8_workspace_layout(cfg, &attn_lanes, splits);
                if ws.total_partial_bytes <= self.scratch.qsa_split_partial.len()
                    && (splits <= 1
                        || block_sparse_split_meta_bytes(ws.total_split_slots)
                            <= self.scratch.qsa_split_meta.len())
                {
                    // Linear-chain lanes (`tree_anc_masks.is_none()`) pool any newly completed
                    // indexer blocks eagerly so `indexer_pooled_keys` stays synchronized with
                    // `indexer_complete_blocks` and sparse scoring observes complete blocks.
                    for sp in lane_specs {
                        if sp.tree_anc_masks.is_some() {
                            continue;
                        }
                        let old_blocks = sp.old_seq_len / compress_ratio;
                        let new_blocks = (sp.old_seq_len + sp.rows) / compress_ratio;
                        if new_blocks <= old_blocks {
                            continue;
                        }
                        let sess = &sessions[sp.lane_idx];
                        let LayerSessionState::Qsa(qsa_state) = &sess.layers[layer_idx] else {
                            unreachable!();
                        };
                        let max_blocks = sess.max_context.div_ceil(compress_ratio).max(1);
                        if qsa_state.indexer_format == QsaIndexerFormat::Bf16 {
                            let raw_bf16 = RawBf16Act::unpadded(
                                qsa_state.indexer_raw_keys.buffer().clone(),
                                sess.max_context,
                                idx_hd,
                            )?;
                            let pooled_bf16 = RawBf16Act::unpadded(
                                qsa_state.indexer_pooled_keys.buffer().clone(),
                                max_blocks,
                                idx_hd,
                            )?;
                            encode_qsa_pool_blocks_bf16_gpu(
                                enc,
                                idx_cfg,
                                new_blocks - old_blocks,
                                old_blocks * compress_ratio,
                                old_blocks,
                                &raw_bf16,
                                &qsa.index_k_norm_one_centered,
                                sess.block_positions_buf.buffer(),
                                &self.mrope_selector,
                                &pooled_bf16,
                            )?;
                        } else {
                            encode_qsa_pool_blocks_gpu(
                                enc,
                                idx_cfg,
                                new_blocks - old_blocks,
                                old_blocks * compress_ratio,
                                old_blocks,
                                max_blocks,
                                qsa_state.indexer_raw_keys.buffer(),
                                &qsa.index_k_norm_one_centered,
                                sess.block_positions_buf.buffer(),
                                &self.mrope_selector,
                                &self.scratch.qsa_cache.qsa_idx_pool_raw,
                                &self.scratch.qsa_cache.qsa_idx_pool_norm,
                                qsa_state.indexer_pooled_keys.buffer(),
                            )?;
                        }
                    }

                    if any_sparse {
                        *dense_qsa_topk_ready = false;
                        let q_norm_act = F32Act::new(
                            self.scratch.qsa_idx_q_norm.clone(),
                            total_rows,
                            idx_q_cols,
                        )?;
                        let q_rot_bf16 = RawBf16Act::unpadded(
                            self.scratch.qsa_idx_q_rot.clone(),
                            total_rows,
                            idx_q_cols,
                        )?;
                        let mut q_prep_lanes: Vec<BlockIndexerQPrepLane<'_>> =
                            Vec::with_capacity(lane_specs.len());
                        let mut pooled_acts: Vec<RawBf16Act> = Vec::with_capacity(lane_specs.len());
                        for sp in lane_specs {
                            let sess = &sessions[sp.lane_idx];
                            let LayerSessionState::Qsa(qsa_state) = &sess.layers[layer_idx] else {
                                unreachable!();
                            };
                            let max_blocks = sess.max_context.div_ceil(compress_ratio).max(1);
                            pooled_acts.push(RawBf16Act::unpadded(
                                qsa_state.indexer_pooled_keys.buffer().clone(),
                                max_blocks,
                                idx_hd,
                            )?);
                            q_prep_lanes.push(BlockIndexerQPrepLane {
                                row_offset: sp.row_offset,
                                tokens: sp.rows,
                                pos_offset: sp.old_seq_len,
                                positions: sess.positions_buf.buffer(),
                            });
                        }
                        encode_block_indexer_q_f32_mrope_bf16_batched8(
                            enc,
                            idx_cfg.num_heads,
                            idx_cfg.head_dim,
                            idx_cfg.rotary_dim,
                            MROPE_THETA,
                            &q_norm_act,
                            &self.mrope_selector,
                            &q_rot_bf16,
                            &q_prep_lanes,
                        )?;
                        let mut score_lanes: Vec<BlockIndexerScoreBf16Lane<'_>> =
                            Vec::with_capacity(lane_specs.len());
                        for (i, sp) in lane_specs.iter().enumerate() {
                            let active_blocks = if sp.tree_anc_masks.is_some() {
                                sp.old_seq_len / compress_ratio
                            } else {
                                (sp.old_seq_len + sp.rows) / compress_ratio
                            };
                            let is_sparse = active_blocks > block_topk;
                            score_lanes.push(BlockIndexerScoreBf16Lane {
                                row_offset: sp.row_offset,
                                tokens: sp.rows,
                                num_blocks: if is_sparse { active_blocks } else { 0 },
                                query_offset: sp.old_seq_len,
                                pooled_k: &pooled_acts[i],
                            });
                        }
                        encode_block_indexer_score_bf16_batched8(
                            enc,
                            idx_cfg.num_heads,
                            idx_cfg.head_dim,
                            compress_ratio,
                            score_stride,
                            &q_rot_bf16,
                            &self.scratch.qsa_cache.qsa_scores,
                            &score_lanes,
                        )?;
                        encode_block_indexer_topk_batched8(
                            enc,
                            compress_ratio,
                            score_stride,
                            block_topk,
                            &self.scratch.qsa_cache.qsa_scores,
                            &self.scratch.qsa_block_indices,
                            &self.scratch.qsa_query_ends,
                            &topk_lanes,
                        )?;
                    } else if !*dense_qsa_topk_ready {
                        encode_block_indexer_topk_batched8(
                            enc,
                            compress_ratio,
                            1,
                            block_topk,
                            &self.scratch.qsa_cache.qsa_scores,
                            &self.scratch.qsa_block_indices,
                            &self.scratch.qsa_query_ends,
                            &topk_lanes,
                        )?;
                        *dense_qsa_topk_ready = true;
                    }

                    encode_block_sparse_gqa_tree_buf_tensor_r8_batched8(
                        enc,
                        cfg,
                        &attn_lanes,
                        &self.scratch.qsa_q_rot,
                        &self.scratch.qsa_block_indices,
                        &self.scratch.qsa_query_ends,
                        &self.scratch.qsa_attn_out,
                        &self.scratch.qsa_split_partial,
                        &self.scratch.qsa_split_meta,
                        splits,
                    )?;
                    handled_batched8 = true;
                }
            }
        }

        if !handled_batched8 {
            for spec in lane_specs {
                let sess = &sessions[spec.lane_idx];
                let qsa_state = match &sess.layers[layer_idx] {
                    LayerSessionState::Qsa(s) => s,
                    LayerSessionState::Gdn(_) => {
                        return Err(Qwen4ModelError::InvalidSession(format!(
                            "layer {layer_idx} session state mismatch (expected QSA)"
                        )));
                    }
                };
                let old_len = spec.old_seq_len;
                let new_len = old_len + spec.rows;
                let old_blocks = old_len / compress_ratio;
                let new_blocks = new_len / compress_ratio;
                let max_blocks = sess.max_context.div_ceil(compress_ratio).max(1);
                let is_tree = spec.tree_anc_masks.is_some();
                // Tree verify defers pooling of `[old_len..old_len+W)` until the winning
                // path is compacted, so all `W` tree nodes attend over `old_blocks` complete
                // prefix blocks plus the tree-masked tail `[old_blocks*compress_ratio .. new_len)`.
                let active_blocks = if is_tree { old_blocks } else { new_blocks };
                let is_sparse = active_blocks > block_topk;
                let effective_topk = if is_sparse {
                    block_topk
                } else {
                    active_blocks.max(1)
                };

                let q_rot_view = self.device.buffer_view(
                    &self.scratch.qsa_q_rot,
                    spec.row_offset * q_row_bytes,
                    spec.rows * q_row_bytes,
                )?;
                let attn_out_view = self.device.buffer_view(
                    &self.scratch.qsa_attn_out,
                    spec.row_offset * q_row_bytes,
                    spec.rows * q_row_bytes,
                )?;

                let idx_is_bf16 = qsa_state.indexer_format == QsaIndexerFormat::Bf16;
                if batched_bf16_prep || multirow_bf16_prep || multirow_int8_prep {
                    if !is_tree && new_blocks > old_blocks {
                        if idx_is_bf16 {
                            let raw_bf16 = RawBf16Act::unpadded(
                                qsa_state.indexer_raw_keys.buffer().clone(),
                                sess.max_context,
                                idx_hd,
                            )?;
                            let pooled_bf16 = RawBf16Act::unpadded(
                                qsa_state.indexer_pooled_keys.buffer().clone(),
                                max_blocks,
                                idx_hd,
                            )?;
                            encode_qsa_pool_blocks_bf16_gpu(
                                enc,
                                idx_cfg,
                                new_blocks - old_blocks,
                                old_blocks * compress_ratio,
                                old_blocks,
                                &raw_bf16,
                                &qsa.index_k_norm_one_centered,
                                sess.block_positions_buf.buffer(),
                                &self.mrope_selector,
                                &pooled_bf16,
                            )?;
                        } else {
                            encode_qsa_pool_blocks_gpu(
                                enc,
                                idx_cfg,
                                new_blocks - old_blocks,
                                old_blocks * compress_ratio,
                                old_blocks,
                                max_blocks,
                                qsa_state.indexer_raw_keys.buffer(),
                                &qsa.index_k_norm_one_centered,
                                sess.block_positions_buf.buffer(),
                                &self.mrope_selector,
                                &self.scratch.qsa_cache.qsa_idx_pool_raw,
                                &self.scratch.qsa_cache.qsa_idx_pool_norm,
                                qsa_state.indexer_pooled_keys.buffer(),
                            )?;
                        }
                    }
                } else {
                    let q_norm_view = self.device.buffer_view(
                        &self.scratch.qsa_q_normed,
                        spec.row_offset * q_row_bytes,
                        spec.rows * q_row_bytes,
                    )?;
                    let k_norm_view = self.device.buffer_view(
                        k_norm_base,
                        spec.row_offset * kv_row_f32_bytes,
                        spec.rows * kv_row_f32_bytes,
                    )?;
                    let v_raw_view = self.device.buffer_view(
                        v_raw_buf,
                        spec.row_offset * kv_row_f32_bytes,
                        spec.rows * kv_row_f32_bytes,
                    )?;
                    let idx_k_src = self.device.buffer_view(
                        idx_k_raw_buf,
                        spec.row_offset * idx_k_row_bytes,
                        spec.rows * idx_k_row_bytes,
                    )?;
                    if idx_is_bf16 {
                        let enc_shape = StateCodecShape::packed_bf16(spec.rows, idx_hd)?;
                        let idx_bf16_row_bytes = idx_hd * size_of::<u16>();
                        encode_state_codec_f32_to_bf16(
                            enc,
                            enc_shape,
                            &idx_k_src,
                            0,
                            qsa_state.indexer_raw_keys.buffer(),
                            old_len * idx_bf16_row_bytes,
                        )?;
                    } else {
                        let idx_k_dst = self.device.buffer_view(
                            qsa_state.indexer_raw_keys.buffer(),
                            old_len * idx_k_row_bytes,
                            spec.rows * idx_k_row_bytes,
                        )?;
                        encode_copy_f32(enc, &idx_k_src, &idx_k_dst, spec.rows * idx_hd)?;
                    }

                    if !is_tree && new_blocks > old_blocks {
                        if idx_is_bf16 {
                            let raw_bf16 = RawBf16Act::unpadded(
                                qsa_state.indexer_raw_keys.buffer().clone(),
                                sess.max_context,
                                idx_hd,
                            )?;
                            let pooled_bf16 = RawBf16Act::unpadded(
                                qsa_state.indexer_pooled_keys.buffer().clone(),
                                max_blocks,
                                idx_hd,
                            )?;
                            encode_qsa_pool_blocks_bf16_gpu(
                                enc,
                                idx_cfg,
                                new_blocks - old_blocks,
                                old_blocks * compress_ratio,
                                old_blocks,
                                &raw_bf16,
                                &qsa.index_k_norm_one_centered,
                                sess.block_positions_buf.buffer(),
                                &self.mrope_selector,
                                &pooled_bf16,
                            )?;
                        } else {
                            encode_qsa_pool_blocks_gpu(
                                enc,
                                idx_cfg,
                                new_blocks - old_blocks,
                                old_blocks * compress_ratio,
                                old_blocks,
                                max_blocks,
                                qsa_state.indexer_raw_keys.buffer(),
                                &qsa.index_k_norm_one_centered,
                                sess.block_positions_buf.buffer(),
                                &self.mrope_selector,
                                &self.scratch.qsa_cache.qsa_idx_pool_raw,
                                &self.scratch.qsa_cache.qsa_idx_pool_norm,
                                qsa_state.indexer_pooled_keys.buffer(),
                            )?;
                        }
                    }

                    // Rotate Q with interleaved 3D MRoPE.
                    let q_mrope_shape = MropeShape::new(
                        spec.rows,
                        nq,
                        nkv,
                        hd,
                        rotary_dim,
                        old_len,
                        new_len,
                        sess.max_context,
                    )?;
                    encode_mrope_q(
                        enc,
                        q_mrope_shape,
                        &q_norm_view,
                        sess.positions_buf.buffer(),
                        &self.mrope_selector,
                        &q_rot_view,
                    )?;

                    // Rotate K + store K/V into session cache according to KvFormat.
                    match sess.kv_format {
                        KvFormat::Fp32 => {
                            encode_mrope_k(
                                enc,
                                q_mrope_shape,
                                &k_norm_view,
                                sess.positions_buf.buffer(),
                                &self.mrope_selector,
                                qsa_state.k_cache.buffer(),
                            )?;
                            let v_dst = self.device.buffer_view(
                                qsa_state.v_cache.buffer(),
                                old_len * kv_row_f32_bytes,
                                spec.rows * kv_row_f32_bytes,
                            )?;
                            encode_copy_f32(enc, &v_raw_view, &v_dst, spec.rows * kv_dim)?;
                        }
                        KvFormat::Bf16 => {
                            let pos_step_view = self.device.buffer_view(
                                sess.positions_buf.buffer(),
                                old_len * 12,
                                spec.rows * 12,
                            )?;
                            let k_tmp_shape = MropeShape::new(
                                spec.rows, nq, nkv, hd, rotary_dim, 0, spec.rows, spec.rows,
                            )?;
                            encode_mrope_k(
                                enc,
                                k_tmp_shape,
                                &k_norm_view,
                                &pos_step_view,
                                &self.mrope_selector,
                                &self.scratch.qsa_k_rot_tmp,
                            )?;
                            let enc_shape = StateCodecShape::packed_bf16(spec.rows, kv_dim)?;
                            encode_state_codec_f32_to_bf16(
                                enc,
                                enc_shape,
                                &self.scratch.qsa_k_rot_tmp,
                                0,
                                qsa_state.k_cache.buffer(),
                                old_len * qsa_state.kv_row_bytes,
                            )?;
                            encode_state_codec_f32_to_bf16(
                                enc,
                                enc_shape,
                                &v_raw_view,
                                0,
                                qsa_state.v_cache.buffer(),
                                old_len * qsa_state.kv_row_bytes,
                            )?;
                        }
                        KvFormat::Int8 => {
                            let pos_step_view = self.device.buffer_view(
                                sess.positions_buf.buffer(),
                                old_len * 12,
                                spec.rows * 12,
                            )?;
                            let k_tmp_shape = MropeShape::new(
                                spec.rows, nq, nkv, hd, rotary_dim, 0, spec.rows, spec.rows,
                            )?;
                            encode_mrope_k(
                                enc,
                                k_tmp_shape,
                                &k_norm_view,
                                &pos_step_view,
                                &self.mrope_selector,
                                &self.scratch.qsa_k_rot_tmp,
                            )?;
                            let enc_shape = StateCodecShape {
                                layers: spec.rows,
                                elements_per_layer: kv_dim,
                                state_layer_bytes: kv_row_f32_bytes,
                                encoded_layer_bytes: qsa_state.kv_row_bytes,
                            };
                            encode_state_codec_quantize_i8_b32(
                                enc,
                                enc_shape,
                                &self.scratch.qsa_k_rot_tmp,
                                0,
                                qsa_state.k_cache.buffer(),
                                old_len * qsa_state.kv_row_bytes,
                            )?;
                            encode_state_codec_quantize_i8_b32(
                                enc,
                                enc_shape,
                                &v_raw_view,
                                0,
                                qsa_state.v_cache.buffer(),
                                old_len * qsa_state.kv_row_bytes,
                            )?;
                        }
                    }
                }

                // Select block indices directly on GPU (reusing dense indices across QSA layers on single-lane passes).
                if !is_sparse {
                    if !single_lane || !*dense_qsa_topk_ready {
                        encode_qsa_topk_gpu_with_limit(
                            enc,
                            idx_cfg,
                            effective_topk,
                            spec.rows,
                            0,
                            old_len,
                            true,
                            &self.scratch.qsa_cache.qsa_scores,
                            &self.scratch.qsa_block_indices,
                            &self.scratch.qsa_query_ends,
                        )?;
                        if single_lane {
                            *dense_qsa_topk_ready = true;
                        }
                    }
                } else {
                    *dense_qsa_topk_ready = false;
                    // Sparse regime (`new_blocks > block_topk`): project indexer queries, score on GPU,
                    // and run 4-pass 8-bit radix top-K directly into GPU scratch buffers.
                    let idx_q_cols = idx_cfg.num_heads * idx_cfg.head_dim;
                    if batched_sparse_idx_q {
                        let q_norm_view = self.device.buffer_view(
                            &self.scratch.qsa_idx_q_norm,
                            spec.row_offset * idx_q_row_bytes,
                            spec.rows * idx_q_row_bytes,
                        )?;
                        if idx_is_bf16 {
                            let q_norm_act = F32Act::new(q_norm_view, spec.rows, idx_q_cols)?;
                            let q_rot_bf16 = RawBf16Act::unpadded(
                                self.scratch.qsa_idx_q_rot.clone(),
                                spec.rows,
                                idx_q_cols,
                            )?;
                            let pooled_bf16 = RawBf16Act::unpadded(
                                qsa_state.indexer_pooled_keys.buffer().clone(),
                                max_blocks,
                                idx_hd,
                            )?;
                            encode_qsa_indexer_score_prenormed_f32q_bf16_gpu(
                                enc,
                                idx_cfg,
                                spec.rows,
                                active_blocks,
                                old_len,
                                &q_norm_act,
                                sess.positions_buf.buffer(),
                                &self.mrope_selector,
                                &q_rot_bf16,
                                &pooled_bf16,
                                &self.scratch.qsa_cache.qsa_scores,
                            )?;
                        } else {
                            encode_qsa_indexer_score_prenormed_gpu(
                                enc,
                                idx_cfg,
                                spec.rows,
                                active_blocks,
                                old_len,
                                new_len,
                                &q_norm_view,
                                sess.positions_buf.buffer(),
                                &self.mrope_selector,
                                &self.scratch.qsa_idx_q_rot,
                                qsa_state.indexer_pooled_keys.buffer(),
                                &self.scratch.qsa_cache.qsa_scores,
                            )?;
                        }
                    } else {
                        let mut idx_q_raw_is_bf16 = false;
                        let used_bf16_idx_q = if spec.row_offset == 0 && spec.rows == total_rows {
                            if let Some(ref bf16_act) = mixed_bf16_act {
                                if bf16_act.rows() == total_rows
                                    && bf16_act.cols() == text.hidden_size
                                    && self.can_consume_raw_bf16(
                                        &qsa.index_q_proj,
                                        qsa.index_q_proj_planar.as_ref(),
                                        spec.rows,
                                        prefer_w4a8,
                                        false,
                                        enc,
                                    )
                                {
                                    idx_q_raw_is_bf16 = self.encode_model_linear_raw_bf16(
                                        enc,
                                        spec.rows,
                                        &qsa.index_q_proj,
                                        qsa.index_q_proj_planar.as_ref(),
                                        bf16_act,
                                        &self.scratch.qsa_idx_q_raw,
                                        prefer_w4a8,
                                        idx_is_bf16,
                                    )?;
                                    true
                                } else {
                                    false
                                }
                            } else {
                                false
                            }
                        } else {
                            false
                        };
                        if !used_bf16_idx_q {
                            let mixed_view = self.device.buffer_view(
                                &self.scratch.mixed,
                                spec.row_offset * h_row_bytes,
                                spec.rows * h_row_bytes,
                            )?;
                            let reuse_mxu = if spec.row_offset == 0 && spec.rows == total_rows {
                                qsa_mxu_act.clone()
                            } else {
                                None
                            };
                            let _ = self.encode_model_linear_ext(
                                enc,
                                spec.rows,
                                &qsa.index_q_proj,
                                &mixed_view,
                                &self.scratch.qsa_idx_q_raw,
                                prefer_w4a8,
                                reuse_mxu,
                            )?;
                        }
                        if idx_is_bf16 {
                            let q_rot_bf16 = RawBf16Act::unpadded(
                                self.scratch.qsa_idx_q_rot.clone(),
                                spec.rows,
                                idx_q_cols,
                            )?;
                            let pooled_bf16 = RawBf16Act::unpadded(
                                qsa_state.indexer_pooled_keys.buffer().clone(),
                                max_blocks,
                                idx_hd,
                            )?;
                            if idx_q_raw_is_bf16 {
                                let q_raw_bf16 = RawBf16Act::unpadded(
                                    self.scratch.qsa_idx_q_raw.clone(),
                                    spec.rows,
                                    idx_q_cols,
                                )?;
                                encode_qsa_indexer_score_bf16_gpu(
                                    enc,
                                    idx_cfg,
                                    spec.rows,
                                    active_blocks,
                                    old_len,
                                    &q_raw_bf16,
                                    &qsa.index_q_norm_tiled_one_centered,
                                    true,
                                    sess.positions_buf.buffer(),
                                    &self.mrope_selector,
                                    &q_rot_bf16,
                                    &pooled_bf16,
                                    &self.scratch.qsa_cache.qsa_scores,
                                )?;
                            } else {
                                let q_raw_f32 = F32Act::new(
                                    self.scratch.qsa_idx_q_raw.clone(),
                                    spec.rows,
                                    idx_q_cols,
                                )?;
                                encode_qsa_indexer_score_f32q_bf16_gpu(
                                    enc,
                                    idx_cfg,
                                    spec.rows,
                                    active_blocks,
                                    old_len,
                                    &q_raw_f32,
                                    &qsa.index_q_norm_tiled_one_centered,
                                    true,
                                    sess.positions_buf.buffer(),
                                    &self.mrope_selector,
                                    &q_rot_bf16,
                                    &pooled_bf16,
                                    &self.scratch.qsa_cache.qsa_scores,
                                )?;
                            }
                        } else {
                            encode_qsa_indexer_score_gpu(
                                enc,
                                idx_cfg,
                                spec.rows,
                                active_blocks,
                                old_len,
                                new_len,
                                &self.scratch.qsa_idx_q_raw,
                                &qsa.index_q_norm_tiled_one_centered,
                                sess.positions_buf.buffer(),
                                &self.mrope_selector,
                                &self.scratch.qsa_idx_q_norm,
                                &self.scratch.qsa_idx_q_rot,
                                qsa_state.indexer_pooled_keys.buffer(),
                                &self.scratch.qsa_cache.qsa_scores,
                            )?;
                        }
                    }
                    encode_qsa_topk_gpu_with_limit(
                        enc,
                        idx_cfg,
                        effective_topk,
                        spec.rows,
                        active_blocks,
                        old_len,
                        false,
                        &self.scratch.qsa_cache.qsa_scores,
                        &self.scratch.qsa_block_indices,
                        &self.scratch.qsa_query_ends,
                    )?;
                }

                // Direct-KV (`Fp32` / `Bf16` / `Int8`) block-sparse GQA — reads only the
                // selected `<= effective_topk * compress_ratio` KV tokens (zero O(KV) decode!).
                let kv_scales_offset = match sess.kv_format {
                    KvFormat::Int8 => state_codec_i8_b32_scales_offset(kv_dim),
                    KvFormat::Fp32 | KvFormat::Bf16 => 0,
                };
                if let Some(ref tree_masks) = spec.tree_anc_masks {
                    let tree_blocks_buf = if active_blocks == 0 {
                        &self.scratch.qsa_tree_empty_blocks
                    } else {
                        &self.scratch.qsa_block_indices
                    };
                    match tree_masks {
                        LaneTreeMasks::Inline(anc_masks) => {
                            encode_qsa_attention_tree_direct_gpu(
                                enc,
                                spec.rows,
                                nq,
                                nkv,
                                hd,
                                effective_topk,
                                compress_ratio,
                                new_len,
                                old_len,
                                &anc_masks[..spec.rows],
                                sess.kv_format,
                                qsa_state.kv_row_bytes,
                                kv_scales_offset,
                                attn_scale,
                                &q_rot_view,
                                qsa_state.k_cache.buffer(),
                                qsa_state.v_cache.buffer(),
                                tree_blocks_buf,
                                &self.scratch.qsa_query_ends,
                                &attn_out_view,
                                &self.scratch.qsa_split_partial,
                                &self.scratch.qsa_split_meta,
                                self.scratch.qsa_max_split_slots,
                            )?;
                        }
                        LaneTreeMasks::GpuBuf { buf, offset } => {
                            encode_qsa_attention_tree_buf_direct_gpu(
                                enc,
                                spec.rows,
                                nq,
                                nkv,
                                hd,
                                effective_topk,
                                compress_ratio,
                                new_len,
                                old_len,
                                buf,
                                *offset,
                                sess.kv_format,
                                qsa_state.kv_row_bytes,
                                kv_scales_offset,
                                attn_scale,
                                &q_rot_view,
                                qsa_state.k_cache.buffer(),
                                qsa_state.v_cache.buffer(),
                                tree_blocks_buf,
                                &self.scratch.qsa_query_ends,
                                &attn_out_view,
                                &self.scratch.qsa_split_partial,
                                &self.scratch.qsa_split_meta,
                                self.scratch.qsa_max_split_slots,
                            )?;
                        }
                    }
                } else {
                    encode_qsa_attention_direct_gpu(
                        enc,
                        spec.rows,
                        nq,
                        nkv,
                        hd,
                        effective_topk,
                        compress_ratio,
                        new_len,
                        sess.kv_format,
                        qsa_state.kv_row_bytes,
                        kv_scales_offset,
                        attn_scale,
                        &q_rot_view,
                        qsa_state.k_cache.buffer(),
                        qsa_state.v_cache.buffer(),
                        &self.scratch.qsa_block_indices,
                        &self.scratch.qsa_query_ends,
                        &attn_out_view,
                        &self.scratch.qsa_split_partial,
                        &self.scratch.qsa_split_meta,
                        self.scratch.qsa_max_split_slots,
                    )?;
                }
            }
        }

        // 3. Batched sigmoid output gate + `o_proj`.
        if total_rows > 1 && q_dim.is_multiple_of(64) {
            if let GpuLinearWeight::MxuQ4(ref o_mxu) = qsa.o_proj {
                let out_epilogue = if want_bf16_branch {
                    MxuEpilogue::Bf16
                } else {
                    MxuEpilogue::F32
                };
                if total_rows > 16 && prefer_w4a8 {
                    if let (Some(codes), Some(scales)) =
                        (&self.scratch.w4a8_codes, &self.scratch.w4a8_scales)
                    {
                        encode_mul_sigmoid_to_i8_g64(
                            enc,
                            total_rows,
                            q_dim,
                            &self.scratch.qsa_attn_out,
                            &self.scratch.qsa_gate,
                            codes,
                            scales,
                        )?;
                        encode_q4_matmul_w4a8_mxu(
                            enc,
                            total_rows,
                            q_dim,
                            codes,
                            scales,
                            o_mxu,
                            &self.scratch.attn_branch,
                            0,
                            None,
                            out_epilogue,
                            MxuSchedule::Auto,
                        )?;
                        return Ok(want_bf16_branch);
                    }
                }
                encode_mul_sigmoid_to_f16_g64(
                    enc,
                    total_rows,
                    q_dim,
                    &self.scratch.qsa_attn_out,
                    &self.scratch.qsa_gate,
                    &self.scratch.linear_activation,
                    &self.scratch.linear_row_sums,
                )?;
                encode_q4_matmul_w4a16_mxu(
                    enc,
                    total_rows,
                    q_dim,
                    &self.scratch.linear_activation,
                    &self.scratch.linear_row_sums,
                    o_mxu,
                    &self.scratch.attn_branch,
                    0,
                    None,
                    out_epilogue,
                )?;
                return Ok(want_bf16_branch);
            }
            if total_rows > 32
                && enc.supports_w4a8_mxu()
                && self
                    .device
                    .max_threads_per_threadgroup(MUL_SIGMOID_TO_BF16_KERNEL)
                    .is_some()
                && self.can_consume_raw_bf16(
                    &qsa.o_proj,
                    qsa.o_proj_planar.as_ref(),
                    total_rows,
                    prefer_w4a8,
                    false,
                    enc,
                )
            {
                let padded_rows = total_rows.div_ceil(64) * 64;
                let gated_bf16 = encode_mul_sigmoid_to_bf16_into(
                    enc,
                    total_rows,
                    padded_rows,
                    q_dim,
                    &self.scratch.qsa_attn_out,
                    &self.scratch.qsa_gate,
                    &self.scratch.linear_activation,
                )?;
                let wrote_bf16 = self.encode_model_linear_raw_bf16(
                    enc,
                    total_rows,
                    &qsa.o_proj,
                    qsa.o_proj_planar.as_ref(),
                    &gated_bf16,
                    &self.scratch.attn_branch,
                    prefer_w4a8,
                    want_bf16_branch,
                )?;
                return Ok(wrote_bf16);
            }
        }

        if (2..=32).contains(&total_rows)
            && self
                .device
                .max_threads_per_threadgroup(MUL_SIGMOID_TO_F16_KERNEL)
                .is_some()
        {
            if let Some(pl_bf16) = as_planar_bf16(&qsa.o_proj, qsa.o_proj_planar.as_ref()) {
                let (sched, req_kernel) =
                    bf16_planar_m16_schedule_and_kernel(total_rows, pl_bf16.out_features);
                let padded_rows = q4_tensor_padded_rows(total_rows);
                if pl_bf16.in_features == q_dim
                    && self
                        .device
                        .max_threads_per_threadgroup(req_kernel)
                        .is_some()
                    && self.scratch.linear_activation.len()
                        >= padded_rows * q_dim * size_of::<u16>()
                {
                    encode_mul_sigmoid_to_f16(
                        enc,
                        total_rows,
                        q_dim,
                        padded_rows,
                        &self.scratch.qsa_attn_out,
                        &self.scratch.qsa_gate,
                        &self.scratch.linear_activation,
                    )?;
                    let gated_f16 = RawF16Act::new(
                        self.scratch.linear_activation.clone(),
                        total_rows,
                        padded_rows,
                        q_dim,
                    )?;
                    let _ = encode_bf16_planar_matmul_f16a_m16_typed(
                        enc,
                        &gated_f16,
                        pl_bf16,
                        &self.scratch.attn_branch,
                        pl_bf16.out_features,
                        false,
                        sched,
                    )?;
                    return Ok(false);
                }
            }
            if self
                .device
                .max_threads_per_threadgroup(BF16_F16A_TENSOR_SK4_R8_KERNEL)
                .is_some()
            {
                if let GpuLinearWeight::Bf16 {
                    out_features,
                    in_features,
                    weight: o_weight,
                } = &qsa.o_proj
                {
                    let padded_rows = q4_tensor_padded_rows(total_rows);
                    if *in_features == q_dim
                        && *in_features >= 512
                        && *out_features >= 256
                        && self.scratch.linear_activation.len()
                            >= padded_rows * q_dim * size_of::<u16>()
                    {
                        encode_mul_sigmoid_to_f16(
                            enc,
                            total_rows,
                            q_dim,
                            padded_rows,
                            &self.scratch.qsa_attn_out,
                            &self.scratch.qsa_gate,
                            &self.scratch.linear_activation,
                        )?;
                        encode_bf16_f16a_matmul_tensor_f16(
                            enc,
                            total_rows,
                            *out_features,
                            *in_features,
                            &self.scratch.linear_activation,
                            o_weight,
                            &self.scratch.attn_branch,
                        )?;
                        return Ok(false);
                    }
                }
            }
        }

        enc.bind(0, &self.scratch.qsa_attn_out);
        enc.bind(1, &self.scratch.qsa_gate);
        enc.bind(2, &self.scratch.qsa_gated);
        enc.dispatch(MUL_SIGMOID_KERNEL, total_rows * q_dim, 1, 1)?;

        self.encode_model_linear(
            enc,
            total_rows,
            &qsa.o_proj,
            &self.scratch.qsa_gated,
            &self.scratch.attn_branch,
            prefer_w4a8,
        )?;

        Ok(false)
    }

    fn encode_moe_layer(
        &self,
        enc: &Encoder<'_>,
        moe: &MoeGpuWeights,
        total_rows: usize,
        prefer_w4a8: bool,
        speculative_deferred: bool,
        mixed_act: Option<StagedAct>,
    ) -> Result<usize, Qwen4ModelError> {
        let (mut mxu_act, mixed_raw_act, mixed_bf16_act) = match mixed_act {
            Some(StagedAct::MxuG64(act)) => (Some(act), None, None),
            Some(StagedAct::RawF16(act)) => (None, Some(act), None),
            Some(StagedAct::RawBf16(act)) => (None, None, Some(act)),
            None => (None, None, None),
        };
        let text = &self.config.text;
        let h = text.hidden_size;
        let num_experts = text.num_experts;
        let top_k = text.num_experts_per_tok;
        let moe_inter = text.moe_intermediate_size;
        let shared_inter = text.shared_expert_intermediate_size;
        let w13 = moe.experts_w13.as_moe_w13();
        let w2 = moe.experts_w2.as_moe_w2();
        let epilogue = MoeCombineEpilogue::PlainOut(&self.scratch.mlp_branch);

        // Single-token (`total_rows == 1`) fused router + shared-expert piggyback fast path.
        if total_rows == 1 && moe_inter == shared_inter {
            if let (
                Some(ref rg_shared_bf16),
                Some((_, _, gp, gs, gb)),
                Some((_, _, up_p, up_s, up_b)),
                Some((_, _, dp, ds, db)),
            ) = (
                &moe.router_and_shared_gate_bf16,
                as_q4g64_slices(&moe.shared_gate_proj),
                as_q4g64_slices(&moe.shared_up_proj),
                as_q4g64_slices(&moe.shared_down_proj),
            ) {
                let shared_q4 = MoeSharedQ4Weights {
                    gate_packed: gp,
                    gate_scales: gs,
                    gate_biases: gb,
                    up_packed: up_p,
                    up_scales: up_s,
                    up_biases: up_b,
                    down_packed: dp,
                    down_scales: ds,
                    down_biases: db,
                };
                if can_piggyback_moe_shared_q4_r1(
                    enc,
                    w13,
                    w2,
                    shared_q4,
                    &self.scratch.moe_ws,
                    num_experts,
                    top_k,
                    h,
                    moe_inter,
                ) {
                    encode_bf16_matmul_row_f32(
                        enc,
                        1,
                        num_experts + 1,
                        h,
                        &self.scratch.mixed,
                        rg_shared_bf16,
                        &self.scratch.router_and_shared_row1,
                    )?;
                    encode_moe_route_and_indirect_gemv_w13_with_sigmoid_gated_shared_deferred_combine(
                        enc,
                        &self.scratch.router_and_shared_row1,
                        None,
                        MoeScoringKind::Softmax,
                        1.0,
                        text.norm_topk_prob,
                        &self.scratch.mixed,
                        w13,
                        w2,
                        shared_q4,
                        &self.scratch.moe_ws,
                        num_experts,
                        top_k,
                        h,
                        moe_inter,
                        MoeActivationKind::SwiGlu,
                    )?;
                    return Ok(top_k + 1);
                }
            }
        }

        // Single-token non-piggyback Q4 shared-expert SwiGLU fusion (e.g. mixed Q8/Q4 checkpoints).
        if total_rows == 1
            && shared_inter.is_multiple_of(4)
            && h.is_multiple_of(64)
            && enc
                .device()
                .max_threads_per_threadgroup("q4_decode_g64_gate_up_swiglu_f32")
                .is_some()
        {
            if let (Some((_, _, gp, gs, gb)), Some((_, _, up_p, up_s, up_b))) = (
                as_q4g64_slices(&moe.shared_gate_proj),
                as_q4g64_slices(&moe.shared_up_proj),
            ) {
                self.encode_model_linear_siblings(
                    enc,
                    1,
                    &self.scratch.mixed,
                    &[
                        (&moe.router_gate, &self.scratch.router_logits),
                        (&moe.shared_expert_gate, &self.scratch.shared_scalar_gate),
                    ],
                    prefer_w4a8,
                )?;
                encode_moe_route_and_indirect_gemv_w13_with_epilogue(
                    enc,
                    &self.scratch.router_logits,
                    None,
                    MoeScoringKind::Softmax,
                    1.0,
                    text.norm_topk_prob,
                    &self.scratch.mixed,
                    w13,
                    w2,
                    &self.scratch.moe_ws,
                    1,
                    num_experts,
                    top_k,
                    h,
                    moe_inter,
                    MoeActivationKind::SwiGlu,
                    epilogue,
                )?;
                encode_q4_decode_g64_gate_up_swiglu_f32(
                    enc,
                    shared_inter,
                    h,
                    &self.scratch.mixed,
                    gp,
                    gs,
                    gb,
                    up_p,
                    up_s,
                    up_b,
                    &self.scratch.shared_act,
                )?;
                if let Some(ref down_mxu) = moe.shared_down_mxu {
                    encode_q4_gemv_mxu(
                        enc,
                        1,
                        shared_inter,
                        &self.scratch.shared_act,
                        down_mxu,
                        &self.scratch.shared_out,
                        0,
                        None,
                        MxuEpilogue::F32,
                    )?;
                } else {
                    self.encode_model_linear(
                        enc,
                        1,
                        &moe.shared_down_proj,
                        &self.scratch.shared_act,
                        &self.scratch.shared_out,
                        prefer_w4a8,
                    )?;
                }
                encode_scalar_sigmoid_gate_add(
                    enc,
                    1,
                    h,
                    &self.scratch.mlp_branch,
                    &self.scratch.shared_out,
                    &self.scratch.shared_scalar_gate,
                )?;
                return Ok(0);
            }
        }

        // Multi-row (`total_rows > 1`) Apple10 MXU shared expert + Metal 4 TensorOps MoE path.
        if total_rows > 1 && h.is_multiple_of(64) && shared_inter.is_multiple_of(64) {
            if let (Some(ref gate_up_mxu), Some(ref down_mxu)) =
                (&moe.shared_gate_up_mxu, &moe.shared_down_mxu)
            {
                let use_only_m16 = (2..=63).contains(&total_rows)
                    && num_experts >= 128
                    && self.scratch.moe_tensor_scratch.is_some();
                let want_x_half = (use_only_m16
                    || (total_rows > 8
                        && self.scratch.moe_tensor_scratch.is_some()
                        && !(prefer_w4a8
                            && total_rows >= 128
                            && matches!(w13, MoeW13Weights::SplitAffine { bits: 4, .. })
                            && matches!(w2, MoeExpertWeights::Affine { bits: 4, .. }))))
                    && self.scratch.moe_ws.x_half.len() >= total_rows * h * size_of::<u16>();
                if use_only_m16
                    && total_rows <= 16
                    && want_x_half
                    && (shared_inter / 64) * total_rows.div_ceil(16) < 32
                    && enc
                        .device()
                        .max_threads_per_threadgroup(
                            metal::nn::SWIGLU_CONCAT_BF16_GATED_TO_F16_G64_KERNEL,
                        )
                        .is_some()
                {
                    if let Some(rg_shared_bf16) =
                        moe.router_and_shared_gate_bf16.as_ref().filter(|_| {
                            h.is_multiple_of(4)
                                && enc
                                    .device()
                                    .max_threads_per_threadgroup(
                                        BF16_ROUTER_SHARED_GATE_F16X_KERNEL,
                                    )
                                    .is_some()
                        })
                    {
                        let mxu_in = match mxu_act.take() {
                            Some(act) if act.rows() == total_rows && act.cols() == h => act,
                            _ => encode_f32_to_f16_g64_into(
                                enc,
                                total_rows,
                                h,
                                &self.scratch.mixed,
                                &self.scratch.linear_activation,
                                &self.scratch.linear_row_sums,
                            )?,
                        };
                        let tensor_scratch = self.scratch.moe_tensor_scratch.as_ref().unwrap();
                        enc.with_concurrent(|| {
                            // Wave 1: BF16 router + shared-gate + x_half || shared_expert gate_up.
                            let x_pre_half_act = encode_bf16_router_shared_gate_f16x_into(
                                enc,
                                total_rows,
                                num_experts,
                                h,
                                &self.scratch.mixed,
                                rg_shared_bf16,
                                &self.scratch.router_logits,
                                &self.scratch.shared_scalar_gate,
                                Some(&self.scratch.moe_ws.x_half),
                            )?;
                            encode_q4_matmul_w4a16_mxu(
                                enc,
                                total_rows,
                                h,
                                mxu_in.half(),
                                mxu_in.scales(),
                                gate_up_mxu,
                                &self.scratch.shared_gate,
                                0,
                                None,
                                MxuEpilogue::Bf16,
                            )?;
                            enc.memory_barrier_buffers();

                            // Wave 2: route_plan (1 TG) || shared_expert SwiGLU (4 TGs).
                            let shared_mxu_slot: RefCell<Option<MxuF16G64Act>> = RefCell::new(None);
                            let mut swiglu_hook = |e: &Encoder<'_>| {
                                let act = MxuF16G64Act::new(
                                    self.scratch.shared_act.clone(),
                                    self.scratch.shared_act_scales.clone(),
                                    total_rows,
                                    shared_inter,
                                )?;
                                encode_swiglu_concat_bf16_gated_to_f16_g64(
                                    e,
                                    total_rows,
                                    shared_inter,
                                    &self.scratch.shared_gate,
                                    &self.scratch.shared_scalar_gate,
                                    act.half(),
                                    act.scales(),
                                )?;
                                *shared_mxu_slot.borrow_mut() = Some(act);
                                Ok(())
                            };
                            // Wave 3: MoE w13 || shared_expert down -> mlp_branch, then
                            // Wave 4 (MoE w2) -> Wave 5 (combine += mlp_branch).
                            let mut shared_down_hook = |e: &Encoder<'_>| {
                                let act = shared_mxu_slot.borrow_mut().take().ok_or_else(|| {
                                    GpuError::Encode(
                                        "shared_down_hook missing staged MxuF16G64Act".to_owned(),
                                    )
                                })?;
                                encode_q4_matmul_w4a16_mxu(
                                    e,
                                    total_rows,
                                    shared_inter,
                                    act.half(),
                                    act.scales(),
                                    down_mxu,
                                    &self.scratch.mlp_branch,
                                    0,
                                    None,
                                    MxuEpilogue::F32,
                                )
                            };
                            encode_moe_route_and_only_m16_gemm_tensor_w13_with_x_half_act_concurrent_chained(
                                enc,
                                &self.scratch.router_logits,
                                None,
                                MoeScoringKind::Softmax,
                                1.0,
                                text.norm_topk_prob,
                                &self.scratch.mixed,
                                x_pre_half_act,
                                w13,
                                w2,
                                &self.scratch.moe_ws,
                                tensor_scratch,
                                self.scratch.moe_chained_counters.as_ref(),
                                total_rows,
                                num_experts,
                                top_k,
                                h,
                                moe_inter,
                                MoeActivationKind::SwiGlu,
                                MoeCombineEpilogue::ResidualAdd(&self.scratch.mlp_branch),
                                Some(&mut swiglu_hook),
                                Some(&mut shared_down_hook),
                            )
                        })?;
                        return Ok(0);
                    }
                }

                let x_pre_half_act = if let Some(rg_shared_bf16) =
                    moe.router_and_shared_gate_bf16.as_ref().filter(|_| {
                        total_rows <= 64
                            && h.is_multiple_of(4)
                            && enc
                                .device()
                                .max_threads_per_threadgroup(BF16_ROUTER_SHARED_GATE_F16X_KERNEL)
                                .is_some()
                    }) {
                    encode_bf16_router_shared_gate_f16x_into(
                        enc,
                        total_rows,
                        num_experts,
                        h,
                        &self.scratch.mixed,
                        rg_shared_bf16,
                        &self.scratch.router_logits,
                        &self.scratch.shared_scalar_gate,
                        want_x_half.then_some(&self.scratch.moe_ws.x_half),
                    )?
                } else {
                    match &moe.router_gate {
                        GpuLinearWeight::Bf16 {
                            out_features,
                            in_features,
                            weight,
                        } => {
                            if speculative_deferred
                                && total_rows <= 64
                                && enc
                                    .device()
                                    .max_threads_per_threadgroup(BF16_MATMUL_F32_MMA_KERNEL)
                                    .is_some()
                            {
                                encode_bf16_matmul_f32_mma(
                                    enc,
                                    total_rows,
                                    *out_features,
                                    *in_features,
                                    &self.scratch.mixed,
                                    weight,
                                    &self.scratch.router_logits,
                                )?;
                            } else if total_rows <= 8 {
                                encode_bf16_matmul_row_f32(
                                    enc,
                                    total_rows,
                                    *out_features,
                                    *in_features,
                                    &self.scratch.mixed,
                                    weight,
                                    &self.scratch.router_logits,
                                )?;
                            } else {
                                // Stage BF16 activation conversion into `hc_scratch.linear_activation`
                                // so `self.scratch.linear_activation` preserves MXU `f16_g64` `mixed`.
                                let bf16_scratch = LinearScratch::new().with_activation(Some(
                                    &self.scratch.hc_scratch.linear_activation,
                                ));
                                encode_linear_typed(
                                    enc,
                                    LinearParams::f32_out(total_rows, *out_features, *in_features),
                                    LinearInput::F32(F32Act::new(
                                        self.scratch.mixed.clone(),
                                        total_rows,
                                        *in_features,
                                    )?),
                                    LinearWeight::Bf16 { weight },
                                    &self.scratch.router_logits,
                                    bf16_scratch,
                                )?;
                            }
                        }
                        other => {
                            mxu_act = self.encode_model_linear_ext(
                                enc,
                                total_rows,
                                other,
                                &self.scratch.mixed,
                                &self.scratch.router_logits,
                                prefer_w4a8,
                                mxu_act.take(),
                            )?;
                        }
                    }
                    match &moe.shared_expert_gate {
                        GpuLinearWeight::Bf16 {
                            out_features,
                            in_features,
                            weight,
                        } if speculative_deferred && *out_features <= 4 && total_rows <= 64 => {
                            encode_bf16_matmul_row_f32(
                                enc,
                                total_rows,
                                *out_features,
                                *in_features,
                                &self.scratch.mixed,
                                weight,
                                &self.scratch.shared_scalar_gate,
                            )?;
                        }
                        other => {
                            mxu_act = self.encode_model_linear_ext(
                                enc,
                                total_rows,
                                other,
                                &self.scratch.mixed,
                                &self.scratch.shared_scalar_gate,
                                prefer_w4a8,
                                mxu_act.take(),
                            )?;
                        }
                    }
                    None
                };

                if use_only_m16 {
                    let tensor_scratch = self.scratch.moe_tensor_scratch.as_ref().unwrap();
                    encode_moe_route_and_only_m16_gemm_tensor_w13_with_x_half_act_chained_epilogue(
                        enc,
                        &self.scratch.router_logits,
                        None,
                        MoeScoringKind::Softmax,
                        1.0,
                        text.norm_topk_prob,
                        &self.scratch.mixed,
                        x_pre_half_act,
                        w13,
                        w2,
                        &self.scratch.moe_ws,
                        tensor_scratch,
                        self.scratch.moe_chained_counters.as_ref(),
                        None,
                        total_rows,
                        num_experts,
                        top_k,
                        h,
                        moe_inter,
                        MoeActivationKind::SwiGlu,
                        epilogue,
                    )?;
                } else if total_rows <= 8 {
                    encode_moe_route_and_indirect_gemv_w13_with_epilogue(
                        enc,
                        &self.scratch.router_logits,
                        None,
                        MoeScoringKind::Softmax,
                        1.0,
                        text.norm_topk_prob,
                        &self.scratch.mixed,
                        w13,
                        w2,
                        &self.scratch.moe_ws,
                        total_rows,
                        num_experts,
                        top_k,
                        h,
                        moe_inter,
                        MoeActivationKind::SwiGlu,
                        epilogue,
                    )?;
                } else if let Some(ref tensor_scratch) = self.scratch.moe_tensor_scratch {
                    if prefer_w4a8
                        && total_rows >= 128
                        && matches!(w13, MoeW13Weights::SplitAffine { bits: 4, .. })
                        && matches!(w2, MoeExpertWeights::Affine { bits: 4, .. })
                    {
                        encode_moe_route_topk(
                            enc,
                            &self.scratch.router_logits,
                            None,
                            &self.scratch.moe_ws.topk_ids,
                            &self.scratch.moe_ws.topk_weights,
                            total_rows,
                            num_experts,
                            top_k,
                            MoeScoringKind::Softmax,
                            1.0,
                            text.norm_topk_prob,
                        )?;
                        encode_moe_bucketed_gemm_tensor_w4a8_w13_with_epilogue(
                            enc,
                            &self.scratch.mixed,
                            w13,
                            w2,
                            &self.scratch.moe_ws,
                            tensor_scratch,
                            total_rows,
                            num_experts,
                            top_k,
                            h,
                            moe_inter,
                            MoeActivationKind::SwiGlu,
                            epilogue,
                        )?;
                    } else {
                        encode_moe_route_and_bucketed_gemm_tensor_w13_with_x_half_act_epilogue(
                            enc,
                            &self.scratch.router_logits,
                            None,
                            MoeScoringKind::Softmax,
                            1.0,
                            text.norm_topk_prob,
                            &self.scratch.mixed,
                            x_pre_half_act,
                            w13,
                            w2,
                            &self.scratch.moe_ws,
                            tensor_scratch,
                            total_rows,
                            num_experts,
                            top_k,
                            h,
                            moe_inter,
                            MoeActivationKind::SwiGlu,
                            epilogue,
                        )?;
                    }
                // Cap tiled_r8 indirect GEMV at `M <= 32` (`1x..4x W=8` verify); route `M > 32` prefill to bucketed GEMM.
                } else if num_experts >= 128 && total_rows <= 32 {
                    encode_moe_route_and_tiled_r8_indirect_gemv_w13_with_epilogue(
                        enc,
                        &self.scratch.router_logits,
                        None,
                        MoeScoringKind::Softmax,
                        1.0,
                        text.norm_topk_prob,
                        &self.scratch.mixed,
                        w13,
                        w2,
                        &self.scratch.moe_ws,
                        total_rows,
                        num_experts,
                        top_k,
                        h,
                        moe_inter,
                        MoeActivationKind::SwiGlu,
                        epilogue,
                    )?;
                } else if total_rows <= MAX_MOE_INDIRECT_GEMV_TOKENS {
                    encode_moe_route_and_indirect_gemv_w13_with_epilogue(
                        enc,
                        &self.scratch.router_logits,
                        None,
                        MoeScoringKind::Softmax,
                        1.0,
                        text.norm_topk_prob,
                        &self.scratch.mixed,
                        w13,
                        w2,
                        &self.scratch.moe_ws,
                        total_rows,
                        num_experts,
                        top_k,
                        h,
                        moe_inter,
                        MoeActivationKind::SwiGlu,
                        epilogue,
                    )?;
                } else {
                    encode_moe_route_topk(
                        enc,
                        &self.scratch.router_logits,
                        None,
                        &self.scratch.moe_ws.topk_ids,
                        &self.scratch.moe_ws.topk_weights,
                        total_rows,
                        num_experts,
                        top_k,
                        MoeScoringKind::Softmax,
                        1.0,
                        text.norm_topk_prob,
                    )?;
                    encode_moe_bucketed_gemm_w13_with_epilogue(
                        enc,
                        &self.scratch.mixed,
                        w13,
                        w2,
                        &self.scratch.moe_ws,
                        total_rows,
                        num_experts,
                        top_k,
                        h,
                        moe_inter,
                        MoeActivationKind::SwiGlu,
                        epilogue,
                    )?;
                }

                // Fused MXU shared expert (`gate_up -> SwiGLU -> down`).
                // Only route through `m16_sk4` when its `(shared_inter / 64, ceil(rows / 16))` grid
                // launches enough threadgroups (`>= 32`) to keep the GPU cores busy; for narrow
                // `shared_inter == 512` (`8` TGs), `m16_sk8` (`32` TGs) + `swiglu_concat` is ~2x faster.
                if total_rows <= 16 && (shared_inter / 64) * total_rows.div_ceil(16) >= 32 {
                    let mxu_in = match mxu_act.take() {
                        Some(act) if act.rows() == total_rows && act.cols() == h => act,
                        _ => encode_f32_to_f16_g64_into(
                            enc,
                            total_rows,
                            h,
                            &self.scratch.mixed,
                            &self.scratch.linear_activation,
                            &self.scratch.linear_row_sums,
                        )?,
                    };
                    encode_q4_matmul_w4a16_mxu_gate_up_swiglu_f16(
                        enc,
                        total_rows,
                        shared_inter,
                        h,
                        mxu_in.half(),
                        mxu_in.scales(),
                        gate_up_mxu,
                        &self.scratch.shared_act,
                        &self.scratch.shared_act_scales,
                        false,
                    )?;
                    encode_q4_matmul_w4a16_mxu(
                        enc,
                        total_rows,
                        shared_inter,
                        &self.scratch.shared_act,
                        &self.scratch.shared_act_scales,
                        down_mxu,
                        &self.scratch.shared_out,
                        0,
                        None,
                        MxuEpilogue::F32,
                    )?;
                } else if total_rows > 16
                    && prefer_w4a8
                    && self.scratch.w4a8_codes.is_some()
                    && self.scratch.w4a8_scales.is_some()
                {
                    let codes = self.scratch.w4a8_codes.as_ref().unwrap();
                    let scales = self.scratch.w4a8_scales.as_ref().unwrap();
                    let w4a8_act = match mixed_bf16_act.as_ref() {
                        Some(bf16_act) if bf16_act.rows() == total_rows && bf16_act.cols() == h => {
                            encode_bf16_to_i8_g64_typed(enc, bf16_act, codes, scales)?
                        }
                        _ => encode_f32_to_i8_g64_into(
                            enc,
                            total_rows,
                            h,
                            &self.scratch.mixed,
                            codes,
                            scales,
                        )?,
                    };
                    encode_q4_matmul_w4a8_mxu(
                        enc,
                        total_rows,
                        h,
                        w4a8_act.codes(),
                        w4a8_act.scales(),
                        gate_up_mxu,
                        &self.scratch.shared_gate,
                        0,
                        None,
                        MxuEpilogue::Bf16,
                        MxuSchedule::Auto,
                    )?;
                    encode_swiglu_concat_bf16_to_i8_g64(
                        enc,
                        total_rows,
                        shared_inter,
                        &self.scratch.shared_gate,
                        codes,
                        scales,
                    )?;
                    encode_q4_matmul_w4a8_mxu(
                        enc,
                        total_rows,
                        shared_inter,
                        codes,
                        scales,
                        down_mxu,
                        &self.scratch.shared_out,
                        0,
                        None,
                        MxuEpilogue::F32,
                        MxuSchedule::Auto,
                    )?;
                } else if enc
                    .device()
                    .max_threads_per_threadgroup(
                        metal::nn::SWIGLU_CONCAT_BF16_GATED_TO_F16_G64_KERNEL,
                    )
                    .is_some()
                {
                    let mxu_in = match mxu_act.take() {
                        Some(act) if act.rows() == total_rows && act.cols() == h => act,
                        _ => encode_f32_to_f16_g64_into(
                            enc,
                            total_rows,
                            h,
                            &self.scratch.mixed,
                            &self.scratch.linear_activation,
                            &self.scratch.linear_row_sums,
                        )?,
                    };
                    encode_q4_matmul_w4a16_mxu(
                        enc,
                        total_rows,
                        h,
                        mxu_in.half(),
                        mxu_in.scales(),
                        gate_up_mxu,
                        &self.scratch.shared_gate,
                        0,
                        None,
                        MxuEpilogue::Bf16,
                    )?;
                    encode_swiglu_concat_bf16_gated_to_f16_g64(
                        enc,
                        total_rows,
                        shared_inter,
                        &self.scratch.shared_gate,
                        &self.scratch.shared_scalar_gate,
                        &self.scratch.linear_activation,
                        &self.scratch.linear_row_sums,
                    )?;
                    encode_q4_matmul_w4a16_mxu(
                        enc,
                        total_rows,
                        shared_inter,
                        &self.scratch.linear_activation,
                        &self.scratch.linear_row_sums,
                        down_mxu,
                        &self.scratch.mlp_branch,
                        0,
                        None,
                        MxuEpilogue::AddF32,
                    )?;
                    return Ok(0);
                } else {
                    let mxu_in = match mxu_act.take() {
                        Some(act) if act.rows() == total_rows && act.cols() == h => act,
                        _ => encode_f32_to_f16_g64_into(
                            enc,
                            total_rows,
                            h,
                            &self.scratch.mixed,
                            &self.scratch.linear_activation,
                            &self.scratch.linear_row_sums,
                        )?,
                    };
                    encode_q4_matmul_w4a16_mxu(
                        enc,
                        total_rows,
                        h,
                        mxu_in.half(),
                        mxu_in.scales(),
                        gate_up_mxu,
                        &self.scratch.shared_gate,
                        0,
                        None,
                        MxuEpilogue::Bf16,
                    )?;
                    encode_swiglu_concat_bf16_to_f16_g64(
                        enc,
                        total_rows,
                        shared_inter,
                        &self.scratch.shared_gate,
                        &self.scratch.linear_activation,
                        &self.scratch.linear_row_sums,
                    )?;
                    encode_q4_matmul_w4a16_mxu(
                        enc,
                        total_rows,
                        shared_inter,
                        &self.scratch.linear_activation,
                        &self.scratch.linear_row_sums,
                        down_mxu,
                        &self.scratch.shared_out,
                        0,
                        None,
                        MxuEpilogue::F32,
                    )?;
                }

                encode_scalar_sigmoid_gate_add(
                    enc,
                    total_rows,
                    h,
                    &self.scratch.mlp_branch,
                    &self.scratch.shared_out,
                    &self.scratch.shared_scalar_gate,
                )?;
                return Ok(0);
            }
        }

        // General path (`Bf16`, `Q6G64`, `Q8G64`, `Fp32` activation format, or non-Apple10 hardware).
        let use_only_m16 = (2..=63).contains(&total_rows)
            && num_experts >= 128
            && self.scratch.moe_tensor_scratch.is_some();
        let has_q6_gate_up_swiglu = enc.supports_q6_tensor_matmul()
            && self
                .device
                .max_threads_per_threadgroup(
                    Q6_MATMUL_GATE_UP_SWIGLU_SG_TENSOR_SK8_M16_TO_F16_KERNEL,
                )
                .is_some();
        let has_q8_gate_up_swiglu = enc.supports_q8_tensor_matmul()
            && self
                .device
                .max_threads_per_threadgroup(
                    Q8_MATMUL_GATE_UP_SWIGLU_SG_TENSOR_SK8_M16_TO_F16_KERNEL,
                )
                .is_some();
        let fused_q68_shared_overlap = use_only_m16
            && (2..=32).contains(&total_rows)
            && h.is_multiple_of(64)
            && shared_inter.is_multiple_of(64)
            && matches!(
                (&moe.shared_gate_proj, &moe.shared_up_proj, &moe.shared_down_proj),
                (
                    GpuLinearWeight::AffineG64(g),
                    GpuLinearWeight::AffineG64(u),
                    GpuLinearWeight::AffineG64(d),
                ) if ((g.bits == QuantBits::Q6 && u.bits == QuantBits::Q6 && has_q6_gate_up_swiglu)
                    || (g.bits == QuantBits::Q8
                        && u.bits == QuantBits::Q8
                        && has_q8_gate_up_swiglu))
                    && match d.bits {
                        QuantBits::Q6 => enc.supports_q6_tensor_matmul(),
                        QuantBits::Q8 => enc.supports_q8_tensor_matmul(),
                        _ => false,
                    }
                    && g.out_features == shared_inter
                    && u.out_features == shared_inter
                    && g.in_features == h
                    && u.in_features == h
                    && d.in_features == shared_inter
                    && d.out_features == h
            )
            && self.scratch.linear_activation.len()
                >= q4_tensor_padded_rows(total_rows) * h * size_of::<u16>()
            && self.scratch.hc_scratch.linear_activation.len()
                >= total_rows * shared_inter * size_of::<u16>();

        if fused_q68_shared_overlap {
            // Critical-path schedule:
            // 1. Run only `router_gate` + `shared_expert_gate` concurrently (~10 us) so
            //    `moe_route_topk_plan` starts immediately without waiting on shared MLP.
            // 2. Overlap fused `Q6G64`/`Q8G64` `shared_{gate,up}+SwiGLU -> raw FP16` (32 TGs) with
            //    single-TG `moe_route_topk_plan` (~16.5 us) via `alongside_route_plan`.
            // 3. Overlap `shared_down_proj` (reading raw FP16 directly) with routed MoE `w13`
            //    via `alongside_w13`.
            let raw_f16_act = self.encode_model_linear_siblings_raw_f16(
                enc,
                total_rows,
                &self.scratch.mixed,
                &[
                    (&moe.router_gate, &self.scratch.router_logits),
                    (&moe.shared_expert_gate, &self.scratch.shared_scalar_gate),
                ],
                prefer_w4a8,
                mxu_act.take(),
                mixed_raw_act,
            )?;
            let x_raw_f16 = match raw_f16_act {
                Some(act) => act,
                None => encode_f32_to_f16_into(
                    enc,
                    &self.scratch.mixed,
                    &self.scratch.linear_activation,
                    total_rows,
                    h,
                )?,
            };
            let tensor_scratch = self.scratch.moe_tensor_scratch.as_ref().unwrap();
            let (gate_aff, up_aff, down_aff) = match (
                &moe.shared_gate_proj,
                &moe.shared_up_proj,
                &moe.shared_down_proj,
            ) {
                (
                    GpuLinearWeight::AffineG64(g),
                    GpuLinearWeight::AffineG64(u),
                    GpuLinearWeight::AffineG64(d),
                ) => (g, u, d),
                _ => unreachable!(),
            };
            let shared_f16_slot: RefCell<Option<RawF16Act>> = RefCell::new(None);
            let mut run_shared_gate_up_swiglu = |e: &Encoder<'_>| {
                let act = match gate_aff.bits {
                    QuantBits::Q6 => encode_q6_matmul_gate_up_swiglu_sg_tensor_sk8_m16_to_f16_into(
                        e,
                        shared_inter,
                        &x_raw_f16,
                        &gate_aff.weight,
                        &gate_aff.scales,
                        &gate_aff.biases,
                        &up_aff.weight,
                        &up_aff.scales,
                        &up_aff.biases,
                        &self.scratch.hc_scratch.linear_activation,
                    )?,
                    QuantBits::Q8 => encode_q8_matmul_gate_up_swiglu_sg_tensor_sk8_m16_to_f16_into(
                        e,
                        shared_inter,
                        &x_raw_f16,
                        &gate_aff.weight,
                        &gate_aff.scales,
                        &gate_aff.biases,
                        &up_aff.weight,
                        &up_aff.scales,
                        &up_aff.biases,
                        &self.scratch.hc_scratch.linear_activation,
                    )?,
                    _ => unreachable!(),
                };
                *shared_f16_slot.borrow_mut() = Some(act);
                Ok(())
            };
            let shared_down_planar = moe.shared_down_proj_planar.as_ref();
            let has_planar_down_r8 = self
                .device
                .max_threads_per_threadgroup(Q6_PLANAR_MATMUL_TENSOR_F16A_SK8_R8_KERNEL)
                .is_some()
                && self
                    .device
                    .max_threads_per_threadgroup(Q8_PLANAR_MATMUL_TENSOR_F16A_SK8_R8_KERNEL)
                    .is_some();
            let has_planar_down_m16 = self
                .device
                .max_threads_per_threadgroup(Q6_PLANAR_MATMUL_TENSOR_F16A_SK4_M16_KERNEL)
                .is_some();
            let mut run_shared_down = |e: &Encoder<'_>| {
                let f16_act = shared_f16_slot.borrow_mut().take().ok_or_else(|| {
                    GpuError::Encode("run_shared_down missing staged RawF16Act".to_owned())
                })?;
                if let Some(down_pl) = shared_down_planar {
                    // M5 Max measured wins for narrow `in_features <= 1024` shared `down_proj`:
                    // `rows <= 8` (`Sk8M16` -> `_r8` `-6.3%..-7.2%`) and `rows in 17..=32` (`Sk4M16` `-4.0%`).
                    let planar_sched = if total_rows <= 8 && has_planar_down_r8 {
                        Some(PlanarM16Schedule::Sk8M16)
                    } else if (17..=32).contains(&total_rows)
                        && down_aff.in_features <= 1024
                        && has_planar_down_m16
                        && matches!(down_pl, PlanarAffineWeight::Q6(_))
                    {
                        Some(PlanarM16Schedule::Sk4M16)
                    } else {
                        None
                    };
                    if let Some(sched) = planar_sched {
                        return match down_pl {
                            PlanarAffineWeight::Q6(pl6) => encode_q6_planar_matmul_f16a_m16_typed(
                                e,
                                &f16_act,
                                pl6,
                                &self.scratch.shared_out,
                                pl6.out_features,
                                false,
                                sched,
                            )
                            .map(|_| ()),
                            PlanarAffineWeight::Q8(pl8) => encode_q8_planar_matmul_f16a_m16_typed(
                                e,
                                &f16_act,
                                pl8,
                                &self.scratch.shared_out,
                                pl8.out_features,
                                false,
                                sched,
                            )
                            .map(|_| ()),
                            PlanarAffineWeight::Bf16(pl_bf16) => {
                                encode_bf16_planar_matmul_f16a_m16_typed(
                                    e,
                                    &f16_act,
                                    pl_bf16,
                                    &self.scratch.shared_out,
                                    pl_bf16.out_features,
                                    false,
                                    sched,
                                )
                                .map(|_| ())
                            }
                        };
                    }
                }
                match down_aff.bits {
                    QuantBits::Q6 => encode_q6_matmul_tensor_f16_fast_typed(
                        e,
                        down_aff.out_features,
                        &f16_act,
                        &down_aff.weight,
                        &down_aff.scales,
                        &down_aff.biases,
                        &self.scratch.shared_out,
                    ),
                    QuantBits::Q8 => encode_q8_matmul_tensor_f16_fast_typed(
                        e,
                        down_aff.out_features,
                        &f16_act,
                        &down_aff.weight,
                        &down_aff.scales,
                        &down_aff.biases,
                        &self.scratch.shared_out,
                    ),
                    _ => unreachable!(),
                }
            };
            encode_moe_route_and_only_m16_gemm_tensor_w13_with_x_half_act_concurrent_chained(
                enc,
                &self.scratch.router_logits,
                None,
                MoeScoringKind::Softmax,
                1.0,
                text.norm_topk_prob,
                &self.scratch.mixed,
                Some(x_raw_f16.clone()),
                w13,
                w2,
                &self.scratch.moe_ws,
                tensor_scratch,
                self.scratch.moe_chained_counters.as_ref(),
                total_rows,
                num_experts,
                top_k,
                h,
                moe_inter,
                MoeActivationKind::SwiGlu,
                epilogue,
                Some(&mut run_shared_gate_up_swiglu),
                Some(&mut run_shared_down),
            )?;
            encode_scalar_sigmoid_gate_add(
                enc,
                total_rows,
                h,
                &self.scratch.mlp_branch,
                &self.scratch.shared_out,
                &self.scratch.shared_scalar_gate,
            )?;
            return Ok(0);
        }

        let planar_bf16_gate_up = match (
            as_planar_bf16(&moe.shared_gate_proj, moe.shared_gate_proj_planar.as_ref()),
            as_planar_bf16(&moe.shared_up_proj, moe.shared_up_proj_planar.as_ref()),
        ) {
            (Some(g), Some(u)) => {
                let req = if total_rows > 16 {
                    BF16_PLANAR_GATE_UP_SWIGLU_GATED_TENSOR_F16A_SK8_R32_TO_F16_KERNEL
                } else {
                    BF16_PLANAR_GATE_UP_SWIGLU_GATED_TENSOR_F16A_SK8_M16_TO_F16_KERNEL
                };
                self.device
                    .max_threads_per_threadgroup(req)
                    .is_some()
                    .then_some((g, u))
            }
            _ => None,
        };
        let planar_bf16_down =
            match as_planar_bf16(&moe.shared_down_proj, moe.shared_down_proj_planar.as_ref()) {
                Some(d) => {
                    let (sched, req) =
                        bf16_planar_m16_schedule_and_kernel(total_rows, d.out_features);
                    self.device
                        .max_threads_per_threadgroup(req)
                        .is_some()
                        .then_some((d, sched))
                }
                None => None,
            };

        let dense_bf16_gate_up = match (&moe.shared_gate_proj, &moe.shared_up_proj) {
            (
                GpuLinearWeight::Bf16 {
                    out_features: g_out,
                    in_features: g_in,
                    weight: g,
                },
                GpuLinearWeight::Bf16 {
                    out_features: u_out,
                    in_features: u_in,
                    weight: u,
                },
            ) if *g_out == shared_inter && *u_out == shared_inter && *g_in == h && *u_in == h => {
                Some((g, u))
            }
            _ => None,
        };
        let dense_bf16_down = match &moe.shared_down_proj {
            GpuLinearWeight::Bf16 {
                out_features: d_out,
                in_features: d_in,
                weight: d,
            } if *d_in == shared_inter && *d_out == h => Some(d),
            _ => None,
        };
        let shared_shapes_ok = moe.shared_gate_proj.shape() == (shared_inter, h)
            && moe.shared_up_proj.shape() == (shared_inter, h)
            && moe.shared_down_proj.shape() == (h, shared_inter);

        let fused_bf16_shared_overlap = use_only_m16
            && (2..=32).contains(&total_rows)
            && shared_inter >= 64
            && shared_inter.is_multiple_of(16)
            && h >= 512
            && shared_shapes_ok
            && (planar_bf16_gate_up.is_some()
                || (dense_bf16_gate_up.is_some() && enc.supports_bf16_f16a_gate_up_swiglu_gated()))
            && (planar_bf16_down.is_some()
                || (dense_bf16_down.is_some()
                    && self
                        .device
                        .max_threads_per_threadgroup(BF16_F16A_TENSOR_SK4_R8_KERNEL)
                        .is_some()
                    && self
                        .device
                        .max_threads_per_threadgroup(BF16_F16A_TENSOR_M64_KERNEL)
                        .is_some()))
            && self.scratch.hc_scratch.linear_activation.len()
                >= total_rows * shared_inter * size_of::<u16>()
            && self.scratch.moe_ws.x_half.len() >= total_rows * h * size_of::<u16>()
            && self.scratch.linear_activation.len()
                >= q4_tensor_padded_rows(total_rows) * h * size_of::<u16>();

        if fused_bf16_shared_overlap {
            let x_raw_f16 = if let Some(rg_shared_bf16) =
                moe.router_and_shared_gate_bf16.as_ref().filter(|_| {
                    h.is_multiple_of(4)
                        && enc
                            .device()
                            .max_threads_per_threadgroup(BF16_ROUTER_SHARED_GATE_F16X_KERNEL)
                            .is_some()
                }) {
                if let Some(existing) =
                    mixed_raw_act.filter(|a| a.rows() == total_rows && a.cols() == h)
                {
                    let _ = encode_bf16_router_shared_gate_f16x_into(
                        enc,
                        total_rows,
                        num_experts,
                        h,
                        &self.scratch.mixed,
                        rg_shared_bf16,
                        &self.scratch.router_logits,
                        &self.scratch.shared_scalar_gate,
                        None,
                    )?;
                    existing
                } else {
                    encode_bf16_router_shared_gate_f16x_into(
                        enc,
                        total_rows,
                        num_experts,
                        h,
                        &self.scratch.mixed,
                        rg_shared_bf16,
                        &self.scratch.router_logits,
                        &self.scratch.shared_scalar_gate,
                        Some(&self.scratch.moe_ws.x_half),
                    )?
                    .expect("Some(x_half) always returns RawF16Act")
                }
            } else {
                let raw_f16_act = self.encode_model_linear_siblings_raw_f16(
                    enc,
                    total_rows,
                    &self.scratch.mixed,
                    &[
                        (&moe.router_gate, &self.scratch.router_logits),
                        (&moe.shared_expert_gate, &self.scratch.shared_scalar_gate),
                    ],
                    prefer_w4a8,
                    mxu_act.take(),
                    mixed_raw_act,
                )?;
                match raw_f16_act {
                    Some(act) => act,
                    None => encode_f32_to_f16_into(
                        enc,
                        &self.scratch.mixed,
                        &self.scratch.linear_activation,
                        total_rows,
                        h,
                    )?,
                }
            };
            let tensor_scratch = self.scratch.moe_tensor_scratch.as_ref().unwrap();
            let shared_f16_slot: RefCell<Option<RawF16Act>> = RefCell::new(None);
            let mut run_shared_gate_up_swiglu = |e: &Encoder<'_>| {
                let act = if let Some((gate_pl, up_pl)) = planar_bf16_gate_up {
                    encode_bf16_planar_gate_up_swiglu_gated_f16a_into(
                        e,
                        &x_raw_f16,
                        gate_pl,
                        up_pl,
                        Some(&self.scratch.shared_scalar_gate),
                        &self.scratch.hc_scratch.linear_activation,
                    )?
                } else {
                    let (gate_w, up_w) = dense_bf16_gate_up.expect("checked Some");
                    encode_bf16_f16a_matmul_gate_up_swiglu_gated_tensor_sk8_m16_to_f16_into(
                        e,
                        shared_inter,
                        &x_raw_f16,
                        gate_w,
                        up_w,
                        Some(&self.scratch.shared_scalar_gate),
                        &self.scratch.hc_scratch.linear_activation,
                    )?
                };
                *shared_f16_slot.borrow_mut() = Some(act);
                Ok(())
            };
            let mut run_shared_down = |e: &Encoder<'_>| {
                let f16_act = shared_f16_slot.borrow_mut().take().ok_or_else(|| {
                    GpuError::Encode(
                        "fused_bf16_shared_overlap missing staged RawF16Act".to_owned(),
                    )
                })?;
                if let Some((down_pl, sched)) = planar_bf16_down {
                    return encode_bf16_planar_matmul_f16a_m16_typed(
                        e,
                        &f16_act,
                        down_pl,
                        &self.scratch.mlp_branch,
                        down_pl.out_features,
                        false,
                        sched,
                    )
                    .map(|_| ());
                }
                let down_w = dense_bf16_down.expect("checked Some");
                encode_bf16_f16a_matmul_tensor_f16(
                    e,
                    total_rows,
                    h,
                    shared_inter,
                    f16_act.buf(),
                    down_w,
                    &self.scratch.mlp_branch,
                )
            };
            encode_moe_route_and_only_m16_gemm_tensor_w13_with_x_half_act_concurrent_chained(
                enc,
                &self.scratch.router_logits,
                None,
                MoeScoringKind::Softmax,
                1.0,
                text.norm_topk_prob,
                &self.scratch.mixed,
                Some(x_raw_f16.clone()),
                w13,
                w2,
                &self.scratch.moe_ws,
                tensor_scratch,
                self.scratch.moe_chained_counters.as_ref(),
                total_rows,
                num_experts,
                top_k,
                h,
                moe_inter,
                MoeActivationKind::SwiGlu,
                MoeCombineEpilogue::ResidualAdd(&self.scratch.mlp_branch),
                Some(&mut run_shared_gate_up_swiglu),
                Some(&mut run_shared_down),
            )?;
            return Ok(0);
        }

        // SLOW PATH (non-fused general MoE + unfused shared expert): runs `router_gate`,
        // `shared_gate`, `shared_up`, and `shared_expert_gate` upfront before `moe_route_topk_plan`
        // and falls back to separate `swiglu_mul` + `shared_down_proj`. On `rows in 2..=32` with
        // `Q6G64`/`Q8G64` shared expert weights, `fused_q68_shared_overlap` above must handle the
        // layer by overlapping `q{6,8}_matmul_gate_up_swiglu_sg_tensor_sk8_m16_to_f16` with
        // `moe_route_topk_plan` and `shared_down_proj` with routed `w13`.
        let mut fused_planar_shared = false;
        let raw_f16_act = if total_rows > 16
            && h.is_multiple_of(64)
            && shared_inter.is_multiple_of(64)
            && enc.supports_w4a8_mxu()
            && self
                .device
                .max_threads_per_threadgroup(PLANAR_GATE_UP_SWIGLU_TENSOR_BF16A_BF16_M64_KERNEL)
                .is_some()
            && self
                .device
                .max_threads_per_threadgroup(PLANAR_SIBLING_MATMUL_TENSOR_BF16A_M64_KERNEL)
                .is_some()
            && mixed_bf16_act
                .as_ref()
                .is_some_and(|a| a.rows() == total_rows && a.cols() == h)
            && matches!(
                moe.shared_gate_proj_planar,
                Some(PlanarAffineWeight::Q6(_) | PlanarAffineWeight::Q8(_))
            )
            && matches!(
                moe.shared_up_proj_planar,
                Some(PlanarAffineWeight::Q6(_) | PlanarAffineWeight::Q8(_))
            )
            && moe.shared_down_proj_planar.is_some()
        {
            let bf16_act = mixed_bf16_act.as_ref().expect("checked Some");
            if let (Some(rg_w), Some(sg_w)) = (
                as_planar_sibling_weight(&moe.router_gate, None),
                as_planar_sibling_weight(&moe.shared_expert_gate, None),
            ) {
                let _ = encode_planar_siblings_bf16a_typed(
                    enc,
                    bf16_act,
                    &[
                        PlanarSiblingLeg {
                            weight: rg_w,
                            out: &self.scratch.router_logits,
                            out_byte_offset: 0,
                            out_stride: num_experts,
                        },
                        PlanarSiblingLeg {
                            weight: sg_w,
                            out: &self.scratch.shared_scalar_gate,
                            out_byte_offset: 0,
                            out_stride: 1,
                        },
                    ],
                    false,
                )?;
            } else {
                let _ = self.encode_model_linear_siblings_raw_f16(
                    enc,
                    total_rows,
                    &self.scratch.mixed,
                    &[
                        (&moe.router_gate, &self.scratch.router_logits),
                        (&moe.shared_expert_gate, &self.scratch.shared_scalar_gate),
                    ],
                    prefer_w4a8,
                    mxu_act.take(),
                    mixed_raw_act,
                )?;
            }
            fused_planar_shared = true;
            None
        } else if total_rows > 16
            && h.is_multiple_of(64)
            && enc.supports_w4a8_mxu()
            && self
                .device
                .max_threads_per_threadgroup(PLANAR_SIBLING_MATMUL_TENSOR_BF16A_M64_KERNEL)
                .is_some()
            && mixed_bf16_act
                .as_ref()
                .is_some_and(|a| a.rows() == total_rows && a.cols() == h)
            && as_planar_sibling_weight(&moe.router_gate, None).is_some()
            && as_planar_sibling_weight(&moe.shared_gate_proj, moe.shared_gate_proj_planar.as_ref())
                .is_some()
            && as_planar_sibling_weight(&moe.shared_up_proj, moe.shared_up_proj_planar.as_ref())
                .is_some()
            && as_planar_sibling_weight(&moe.shared_expert_gate, None).is_some()
        {
            let bf16_act = mixed_bf16_act.as_ref().expect("checked Some");
            let rg_w = as_planar_sibling_weight(&moe.router_gate, None).expect("checked Some");
            let g_w = as_planar_sibling_weight(
                &moe.shared_gate_proj,
                moe.shared_gate_proj_planar.as_ref(),
            )
            .expect("checked Some");
            let u_w =
                as_planar_sibling_weight(&moe.shared_up_proj, moe.shared_up_proj_planar.as_ref())
                    .expect("checked Some");
            let sg_w =
                as_planar_sibling_weight(&moe.shared_expert_gate, None).expect("checked Some");
            let _ = encode_planar_siblings_bf16a_typed(
                enc,
                bf16_act,
                &[
                    PlanarSiblingLeg {
                        weight: rg_w,
                        out: &self.scratch.router_logits,
                        out_byte_offset: 0,
                        out_stride: num_experts,
                    },
                    PlanarSiblingLeg {
                        weight: g_w,
                        out: &self.scratch.shared_gate,
                        out_byte_offset: 0,
                        out_stride: shared_inter,
                    },
                    PlanarSiblingLeg {
                        weight: u_w,
                        out: &self.scratch.shared_up,
                        out_byte_offset: 0,
                        out_stride: shared_inter,
                    },
                    PlanarSiblingLeg {
                        weight: sg_w,
                        out: &self.scratch.shared_scalar_gate,
                        out_byte_offset: 0,
                        out_stride: 1,
                    },
                ],
                false,
            )?;
            None
        } else if let Some(rg_shared_bf16) = moe.router_and_shared_gate_bf16.as_ref().filter(|_| {
            (2..=64).contains(&total_rows)
                && !enc.supports_q6_tensor_matmul()
                && h.is_multiple_of(4)
                && self
                    .device
                    .max_threads_per_threadgroup(BF16_ROUTER_SHARED_GATE_F16X_KERNEL)
                    .is_some()
        }) {
            let _ = encode_bf16_router_shared_gate_f16x_into(
                enc,
                total_rows,
                num_experts,
                h,
                &self.scratch.mixed,
                rg_shared_bf16,
                &self.scratch.router_logits,
                &self.scratch.shared_scalar_gate,
                None,
            )?;
            self.encode_model_linear_siblings_raw_f16(
                enc,
                total_rows,
                &self.scratch.mixed,
                &[
                    (&moe.shared_gate_proj, &self.scratch.shared_gate),
                    (&moe.shared_up_proj, &self.scratch.shared_up),
                ],
                prefer_w4a8,
                mxu_act.take(),
                mixed_raw_act,
            )?
        } else {
            self.encode_model_linear_siblings_raw_f16(
                enc,
                total_rows,
                &self.scratch.mixed,
                &[
                    (&moe.router_gate, &self.scratch.router_logits),
                    (&moe.shared_gate_proj, &self.scratch.shared_gate),
                    (&moe.shared_up_proj, &self.scratch.shared_up),
                    (&moe.shared_expert_gate, &self.scratch.shared_scalar_gate),
                ],
                prefer_w4a8,
                mxu_act.take(),
                mixed_raw_act,
            )?
        };
        let x_pre_half_act = raw_f16_act.filter(|_| total_rows <= 32);
        let mut shared_done = false;
        if use_only_m16 {
            let tensor_scratch = self.scratch.moe_tensor_scratch.as_ref().unwrap();
            let shared_down_q68 = !fused_planar_shared
                && matches!(
                    &moe.shared_down_proj,
                    GpuLinearWeight::AffineG64(a) if matches!(a.bits, QuantBits::Q6 | QuantBits::Q8)
                )
                && total_rows <= 32
                && shared_inter.is_multiple_of(64)
                && enc.supports_q6_tensor_matmul()
                && self.scratch.hc_scratch.linear_activation.len()
                    >= q4_tensor_padded_rows(total_rows) * shared_inter * size_of::<u16>();
            if shared_down_q68 {
                enc.bind(0, &self.scratch.shared_gate);
                enc.bind(1, &self.scratch.shared_up);
                enc.bind(2, &self.scratch.shared_act);
                enc.dispatch(SWIGLU_MUL_KERNEL, total_rows * shared_inter, 1, 1)?;
                let shared_f16_slot: RefCell<Option<RawF16Act>> = RefCell::new(None);
                let mut prep_shared_f16 = |e: &Encoder<'_>| {
                    let act = encode_f32_to_f16_into(
                        e,
                        &self.scratch.shared_act,
                        &self.scratch.hc_scratch.linear_activation,
                        total_rows,
                        shared_inter,
                    )?;
                    *shared_f16_slot.borrow_mut() = Some(act);
                    Ok(())
                };
                let mut run_shared_down = |e: &Encoder<'_>| match &moe.shared_down_proj {
                    GpuLinearWeight::AffineG64(aff) => {
                        let f16_act = shared_f16_slot.borrow_mut().take().ok_or_else(|| {
                            GpuError::Encode("shared_down_q68 missing staged RawF16Act".to_owned())
                        })?;
                        let linear_w = match aff.bits {
                            QuantBits::Q6 => LinearWeight::Q6G64 {
                                packed: &aff.weight,
                                scales: &aff.scales,
                                biases: &aff.biases,
                            },
                            QuantBits::Q8 => LinearWeight::Q8G64 {
                                packed: &aff.weight,
                                scales: &aff.scales,
                                biases: &aff.biases,
                            },
                            _ => unreachable!(),
                        };
                        let _ = encode_linear_typed(
                            e,
                            LinearParams::f32_out(total_rows, aff.out_features, aff.in_features),
                            LinearInput::RawF16(f16_act),
                            linear_w,
                            &self.scratch.shared_out,
                            LinearScratch::new(),
                        )?;
                        Ok(())
                    }
                    _ => unreachable!(),
                };
                encode_moe_route_and_only_m16_gemm_tensor_w13_with_x_half_act_concurrent_chained(
                    enc,
                    &self.scratch.router_logits,
                    None,
                    MoeScoringKind::Softmax,
                    1.0,
                    text.norm_topk_prob,
                    &self.scratch.mixed,
                    x_pre_half_act,
                    w13,
                    w2,
                    &self.scratch.moe_ws,
                    tensor_scratch,
                    self.scratch.moe_chained_counters.as_ref(),
                    total_rows,
                    num_experts,
                    top_k,
                    h,
                    moe_inter,
                    MoeActivationKind::SwiGlu,
                    epilogue,
                    Some(&mut prep_shared_f16),
                    Some(&mut run_shared_down),
                )?;
                shared_done = true;
            } else {
                encode_moe_route_and_only_m16_gemm_tensor_w13_with_x_half_act_chained_epilogue(
                    enc,
                    &self.scratch.router_logits,
                    None,
                    MoeScoringKind::Softmax,
                    1.0,
                    text.norm_topk_prob,
                    &self.scratch.mixed,
                    x_pre_half_act,
                    w13,
                    w2,
                    &self.scratch.moe_ws,
                    tensor_scratch,
                    self.scratch.moe_chained_counters.as_ref(),
                    None,
                    total_rows,
                    num_experts,
                    top_k,
                    h,
                    moe_inter,
                    MoeActivationKind::SwiGlu,
                    epilogue,
                )?;
            }
        } else if total_rows <= 8 {
            encode_moe_route_and_indirect_gemv_w13_with_epilogue(
                enc,
                &self.scratch.router_logits,
                None,
                MoeScoringKind::Softmax,
                1.0,
                text.norm_topk_prob,
                &self.scratch.mixed,
                w13,
                w2,
                &self.scratch.moe_ws,
                total_rows,
                num_experts,
                top_k,
                h,
                moe_inter,
                MoeActivationKind::SwiGlu,
                epilogue,
            )?;
        } else if let Some(ref tensor_scratch) = self.scratch.moe_tensor_scratch {
            if prefer_w4a8
                && total_rows >= 128
                && matches!(w13, MoeW13Weights::SplitAffine { bits: 4, .. })
                && matches!(w2, MoeExpertWeights::Affine { bits: 4, .. })
            {
                encode_moe_route_topk(
                    enc,
                    &self.scratch.router_logits,
                    None,
                    &self.scratch.moe_ws.topk_ids,
                    &self.scratch.moe_ws.topk_weights,
                    total_rows,
                    num_experts,
                    top_k,
                    MoeScoringKind::Softmax,
                    1.0,
                    text.norm_topk_prob,
                )?;
                encode_moe_bucketed_gemm_tensor_w4a8_w13_with_epilogue(
                    enc,
                    &self.scratch.mixed,
                    w13,
                    w2,
                    &self.scratch.moe_ws,
                    tensor_scratch,
                    total_rows,
                    num_experts,
                    top_k,
                    h,
                    moe_inter,
                    MoeActivationKind::SwiGlu,
                    epilogue,
                )?;
            } else {
                encode_moe_route_and_bucketed_gemm_tensor_w13_with_x_half_act_epilogue(
                    enc,
                    &self.scratch.router_logits,
                    None,
                    MoeScoringKind::Softmax,
                    1.0,
                    text.norm_topk_prob,
                    &self.scratch.mixed,
                    x_pre_half_act,
                    w13,
                    w2,
                    &self.scratch.moe_ws,
                    tensor_scratch,
                    total_rows,
                    num_experts,
                    top_k,
                    h,
                    moe_inter,
                    MoeActivationKind::SwiGlu,
                    epilogue,
                )?;
            }
        // Cap tiled_r8 indirect GEMV at `M <= 32` (`1x..4x W=8` verify); route `M > 32` prefill to bucketed GEMM.
        } else if num_experts >= 128 && total_rows <= 32 {
            encode_moe_route_and_tiled_r8_indirect_gemv_w13_with_epilogue(
                enc,
                &self.scratch.router_logits,
                None,
                MoeScoringKind::Softmax,
                1.0,
                text.norm_topk_prob,
                &self.scratch.mixed,
                w13,
                w2,
                &self.scratch.moe_ws,
                total_rows,
                num_experts,
                top_k,
                h,
                moe_inter,
                MoeActivationKind::SwiGlu,
                epilogue,
            )?;
        } else {
            encode_moe_route_topk(
                enc,
                &self.scratch.router_logits,
                None,
                &self.scratch.moe_ws.topk_ids,
                &self.scratch.moe_ws.topk_weights,
                total_rows,
                num_experts,
                top_k,
                MoeScoringKind::Softmax,
                1.0,
                text.norm_topk_prob,
            )?;
            if total_rows <= MAX_MOE_INDIRECT_GEMV_TOKENS {
                encode_moe_indirect_gemv_w13_with_epilogue(
                    enc,
                    &self.scratch.mixed,
                    w13,
                    w2,
                    &self.scratch.moe_ws,
                    total_rows,
                    num_experts,
                    top_k,
                    h,
                    moe_inter,
                    MoeActivationKind::SwiGlu,
                    epilogue,
                )?;
            } else {
                encode_moe_bucketed_gemm_w13_with_epilogue(
                    enc,
                    &self.scratch.mixed,
                    w13,
                    w2,
                    &self.scratch.moe_ws,
                    total_rows,
                    num_experts,
                    top_k,
                    h,
                    moe_inter,
                    MoeActivationKind::SwiGlu,
                    epilogue,
                )?;
            }
        }

        // Sigmoid-gated shared expert SwiGLU + residual add into `mlp_branch`.
        if fused_planar_shared {
            let bf16_act = mixed_bf16_act.as_ref().expect("checked Some");
            let gate_pl = moe.shared_gate_proj_planar.as_ref().expect("checked Some");
            let up_pl = moe.shared_up_proj_planar.as_ref().expect("checked Some");
            let down_pl = moe.shared_down_proj_planar.as_ref().expect("checked Some");
            let _ = encode_planar_gate_up_swiglu_bf16a_typed(
                enc,
                bf16_act,
                gate_pl,
                up_pl,
                &self.scratch.shared_act,
                shared_inter,
                true,
            )?;
            let shared_act_bf16 = RawBf16Act::new(
                self.scratch.shared_act.clone(),
                total_rows,
                total_rows,
                shared_inter,
            )?;
            let _ = self.encode_model_linear_raw_bf16(
                enc,
                total_rows,
                &moe.shared_down_proj,
                Some(down_pl),
                &shared_act_bf16,
                &self.scratch.shared_out,
                prefer_w4a8,
                false,
            )?;
        } else if !shared_done {
            enc.bind(0, &self.scratch.shared_gate);
            enc.bind(1, &self.scratch.shared_up);
            enc.bind(2, &self.scratch.shared_act);
            enc.dispatch(SWIGLU_MUL_KERNEL, total_rows * shared_inter, 1, 1)?;

            if let Some(down_pl) =
                as_planar_bf16(&moe.shared_down_proj, moe.shared_down_proj_planar.as_ref())
                    .filter(|_| total_rows > 1 && enc.supports_w4a8_mxu())
            {
                let needed_act_bytes =
                    total_rows.div_ceil(64) * 64 * shared_inter * size_of::<u16>();
                if self.scratch.linear_activation.len() >= needed_act_bytes {
                    let shared_act_f32 =
                        F32Act::new(self.scratch.shared_act.clone(), total_rows, shared_inter)?;
                    let _ = encode_linear_typed(
                        enc,
                        LinearParams::f32_out(
                            total_rows,
                            down_pl.out_features,
                            down_pl.in_features,
                        ),
                        LinearInput::F32(shared_act_f32),
                        LinearWeight::Bf16Planar(down_pl),
                        &self.scratch.shared_out,
                        self.default_linear_scratch(),
                    )?;
                } else {
                    self.encode_model_linear(
                        enc,
                        total_rows,
                        &moe.shared_down_proj,
                        &self.scratch.shared_act,
                        &self.scratch.shared_out,
                        prefer_w4a8,
                    )?;
                }
            } else {
                self.encode_model_linear(
                    enc,
                    total_rows,
                    &moe.shared_down_proj,
                    &self.scratch.shared_act,
                    &self.scratch.shared_out,
                    prefer_w4a8,
                )?;
            }
        }
        encode_scalar_sigmoid_gate_add(
            enc,
            total_rows,
            h,
            &self.scratch.mlp_branch,
            &self.scratch.shared_out,
            &self.scratch.shared_scalar_gate,
        )?;

        Ok(0)
    }

    fn default_linear_scratch(&self) -> LinearScratch<'_> {
        LinearScratch::new()
            .with_activation(Some(&self.scratch.linear_activation))
            .with_skinny_row_sums(Some(&self.scratch.linear_row_sums))
            .with_w4a8_codes(self.scratch.w4a8_codes.as_ref())
            .with_mxu_or_w4a8_scales(self.scratch.w4a8_scales.as_ref())
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_model_linear_staged(
        &self,
        enc: &Encoder<'_>,
        rows: usize,
        weight: &GpuLinearWeight,
        input: &Buffer,
        out: &Buffer,
        prefer_w4a8: bool,
        staged_act: Option<StagedAct>,
    ) -> Result<(), Qwen4ModelError> {
        match staged_act {
            Some(StagedAct::RawF16(raw_f16)) => {
                let _ = self.encode_model_linear_raw_f16(
                    enc,
                    rows,
                    weight,
                    input,
                    out,
                    prefer_w4a8,
                    Some(raw_f16),
                )?;
            }
            Some(StagedAct::RawBf16(raw_bf16))
                if self.can_consume_raw_bf16(weight, None, rows, prefer_w4a8, false, enc) =>
            {
                let _ = self.encode_model_linear_raw_bf16(
                    enc,
                    rows,
                    weight,
                    None,
                    &raw_bf16,
                    out,
                    prefer_w4a8,
                    false,
                )?;
            }
            other => {
                let _ = self.encode_model_linear_ext(
                    enc,
                    rows,
                    weight,
                    input,
                    out,
                    prefer_w4a8,
                    other.and_then(StagedAct::into_mxu),
                )?;
            }
        }
        Ok(())
    }

    /// Encode up to 4 sibling projections reading the same `input` buffer,
    /// fusing all `Q8G64` legs into one `q8_matmul_{row,skinny}_{pair,triple,quad}`
    /// dispatch on decode / skinny batches (`rows <= 8`) while seamlessly
    /// encoding any non-Q8 (`Bf16`, `Q4`, `Q5`, `Q6`) legs individually.
    fn encode_model_linear_siblings(
        &self,
        enc: &Encoder<'_>,
        rows: usize,
        input: &Buffer,
        legs: &[(&GpuLinearWeight, &Buffer)],
        prefer_w4a8: bool,
    ) -> Result<(), Qwen4ModelError> {
        let _ = self.encode_model_linear_siblings_ext(enc, rows, input, legs, prefer_w4a8, None)?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_model_linear_siblings_ext(
        &self,
        enc: &Encoder<'_>,
        rows: usize,
        input: &Buffer,
        legs: &[(&GpuLinearWeight, &Buffer)],
        prefer_w4a8: bool,
        mxu_act: Option<MxuF16G64Act>,
    ) -> Result<Option<MxuF16G64Act>, Qwen4ModelError> {
        debug_assert!(legs.len() <= 4);
        if rows <= 8 && enc.supports_q8_multi_proj() {
            let mut q8_in: Option<usize> = None;
            let mut q8_legs = Vec::with_capacity(legs.len());
            let mut other_legs = Vec::with_capacity(legs.len());

            for &(weight, out) in legs {
                match as_q8_projection(weight, out) {
                    Some((in_f, proj)) if q8_legs.len() < 4 => match q8_in {
                        None => {
                            q8_in = Some(in_f);
                            q8_legs.push((weight, out, proj));
                        }
                        Some(expected_in) if expected_in == in_f => {
                            q8_legs.push((weight, out, proj));
                        }
                        Some(_) => other_legs.push((weight, out)),
                    },
                    _ => other_legs.push((weight, out)),
                }
            }

            if let Some(in_f) = q8_in {
                match q8_legs.as_slice() {
                    [a, b, c, d] => {
                        encode_q8_matmul_quad(enc, rows, in_f, input, [a.2, b.2, c.2, d.2])?;
                        for (w, o) in other_legs {
                            self.encode_model_linear(enc, rows, w, input, o, prefer_w4a8)?;
                        }
                        return Ok(None);
                    }
                    [a, b, c] => {
                        encode_q8_matmul_triple(enc, rows, in_f, input, [a.2, b.2, c.2])?;
                        for (w, o) in other_legs {
                            self.encode_model_linear(enc, rows, w, input, o, prefer_w4a8)?;
                        }
                        return Ok(None);
                    }
                    [a, b] => {
                        encode_q8_matmul_pair(enc, rows, in_f, input, [a.2, b.2])?;
                        if !other_legs.is_empty() {
                            let _ = self.encode_model_linear_siblings_raw_f16(
                                enc,
                                rows,
                                input,
                                &other_legs,
                                prefer_w4a8,
                                None,
                                None,
                            )?;
                        }
                        return Ok(None);
                    }
                    _ => {}
                }
            }
        }

        if rows == 1
            && input.gpu_address().is_multiple_of(16)
            && enc
                .device()
                .max_threads_per_threadgroup(BF16_PLANAR_SIBLING_GEMV_R1_F32_KERNEL)
                .is_some()
        {
            let mut planar_in: Option<usize> = None;
            let mut planar_legs: Vec<PlanarSiblingLeg<'_>> = Vec::with_capacity(legs.len());
            let mut other_legs: Vec<(&GpuLinearWeight, &Buffer)> = Vec::with_capacity(legs.len());

            for &(weight, out) in legs {
                match weight {
                    GpuLinearWeight::PlanarBf16(w) if planar_legs.len() < 4 => match planar_in {
                        None => {
                            planar_in = Some(w.in_features);
                            planar_legs.push(PlanarSiblingLeg::contiguous(
                                PlanarSiblingWeight::PlanarBf16(w),
                                out,
                            ));
                        }
                        Some(expected_in) if expected_in == w.in_features => {
                            planar_legs.push(PlanarSiblingLeg::contiguous(
                                PlanarSiblingWeight::PlanarBf16(w),
                                out,
                            ));
                        }
                        Some(_) => other_legs.push((weight, out)),
                    },
                    _ => other_legs.push((weight, out)),
                }
            }

            if let Some(in_f) = planar_in {
                if planar_legs.len() >= 2 {
                    let _ = encode_bf16_planar_sibling_gemv_r1_f32(enc, in_f, input, &planar_legs)?;
                    if other_legs.len() >= 2 {
                        let _ = self.encode_model_linear_siblings_ext(
                            enc,
                            rows,
                            input,
                            &other_legs,
                            prefer_w4a8,
                            None,
                        )?;
                    } else {
                        for (w, o) in other_legs {
                            self.encode_model_linear(enc, rows, w, input, o, prefer_w4a8)?;
                        }
                    }
                    return Ok(None);
                }
            }
        }

        if rows == 1 && enc.supports_bf16_multi_proj() {
            let mut bf16_in: Option<usize> = None;
            let mut bf16_legs = Vec::with_capacity(legs.len());
            let mut other_legs = Vec::with_capacity(legs.len());

            for &(weight, out) in legs {
                match as_bf16_projection(weight, out) {
                    Some((in_f, proj)) if bf16_legs.len() < 4 => match bf16_in {
                        None => {
                            bf16_in = Some(in_f);
                            bf16_legs.push((weight, out, proj));
                        }
                        Some(expected_in) if expected_in == in_f => {
                            bf16_legs.push((weight, out, proj));
                        }
                        Some(_) => other_legs.push((weight, out)),
                    },
                    _ => other_legs.push((weight, out)),
                }
            }

            if let Some(in_f) = bf16_in {
                match bf16_legs.as_slice() {
                    [a, b, c, d] => {
                        encode_bf16_matmul_row_quad(enc, rows, in_f, input, [a.2, b.2, c.2, d.2])?;
                        for (w, o) in other_legs {
                            self.encode_model_linear(enc, rows, w, input, o, prefer_w4a8)?;
                        }
                        return Ok(None);
                    }
                    [a, b, c] => {
                        encode_bf16_matmul_row_triple(enc, rows, in_f, input, [a.2, b.2, c.2])?;
                        for (w, o) in other_legs {
                            self.encode_model_linear(enc, rows, w, input, o, prefer_w4a8)?;
                        }
                        return Ok(None);
                    }
                    [a, b] => {
                        encode_bf16_matmul_row_pair(enc, rows, in_f, input, [a.2, b.2])?;
                        for (w, o) in other_legs {
                            self.encode_model_linear(enc, rows, w, input, o, prefer_w4a8)?;
                        }
                        return Ok(None);
                    }
                    _ => {}
                }
            }
        }

        if rows > 1 {
            let mut mxu_in: Option<usize> = None;
            let mut mxu_legs = Vec::with_capacity(legs.len());
            let mut rest_legs = Vec::with_capacity(legs.len());
            for &(weight, out) in legs {
                match weight {
                    GpuLinearWeight::MxuQ4(mxu) => match mxu_in {
                        None => {
                            mxu_in = Some(mxu.in_features);
                            mxu_legs.push((mxu, out));
                        }
                        Some(exp_in) if exp_in == mxu.in_features => {
                            mxu_legs.push((mxu, out));
                        }
                        Some(_) => rest_legs.push((weight, out)),
                    },
                    _ => rest_legs.push((weight, out)),
                }
            }
            if let Some(in_f) = mxu_in {
                if mxu_legs.len() >= 2 {
                    if rows > 16 && prefer_w4a8 {
                        if let (Some(codes), Some(scales)) =
                            (&self.scratch.w4a8_codes, &self.scratch.w4a8_scales)
                        {
                            let w4a8_act =
                                encode_f32_to_i8_g64_into(enc, rows, in_f, input, codes, scales)?;
                            for &(mxu, out) in &mxu_legs {
                                encode_q4_matmul_w4a8_mxu(
                                    enc,
                                    rows,
                                    in_f,
                                    w4a8_act.codes(),
                                    w4a8_act.scales(),
                                    mxu,
                                    out,
                                    0,
                                    None,
                                    MxuEpilogue::F32,
                                    MxuSchedule::Auto,
                                )?;
                            }
                            for (w, o) in rest_legs {
                                self.encode_model_linear(enc, rows, w, input, o, prefer_w4a8)?;
                            }
                            return Ok(None);
                        }
                    }
                    let mxu_f16 = match mxu_act {
                        Some(act) if act.rows() == rows && act.cols() == in_f => act,
                        _ => encode_f32_to_f16_g64_into(
                            enc,
                            rows,
                            in_f,
                            input,
                            &self.scratch.linear_activation,
                            &self.scratch.linear_row_sums,
                        )?,
                    };
                    for &(mxu, out) in &mxu_legs {
                        encode_q4_matmul_w4a16_mxu(
                            enc,
                            rows,
                            in_f,
                            mxu_f16.half(),
                            mxu_f16.scales(),
                            mxu,
                            out,
                            0,
                            None,
                            MxuEpilogue::F32,
                        )?;
                    }
                    if rest_legs.is_empty() {
                        return Ok(Some(mxu_f16));
                    }
                    let mut still_mxu: Option<MxuF16G64Act> = None;
                    for (w, o) in rest_legs {
                        still_mxu = self.encode_model_linear_ext(
                            enc,
                            rows,
                            w,
                            input,
                            o,
                            prefer_w4a8,
                            None,
                        )?;
                    }
                    return Ok(still_mxu);
                }
            }
        }

        // When no MXU-Q4 legs were present, convert `input` to raw unscaled FP16 ONCE
        // for `rows >= 2` when at least one sibling uses `Q6`/`Q8` tensor kernels,
        // eliminating redundant per-leg `f32_to_f16` conversions on both verify and prefill.
        let has_q68_tensor_leg = rows >= 2
            && enc.supports_q6_tensor_matmul()
            && legs.iter().any(|&(w, _)| {
                matches!(
                    w,
                    GpuLinearWeight::AffineG64(a)
                        if matches!(a.bits, QuantBits::Q6 | QuantBits::Q8)
                            && a.in_features.is_multiple_of(64)
                )
            });
        if has_q68_tensor_leg {
            let _ = self.encode_model_linear_siblings_raw_f16(
                enc,
                rows,
                input,
                legs,
                prefer_w4a8,
                None,
                None,
            )?;
            return Ok(None);
        }
        let mut cur_mxu = mxu_act;
        for &(weight, out) in legs {
            cur_mxu =
                self.encode_model_linear_ext(enc, rows, weight, input, out, prefer_w4a8, cur_mxu)?;
        }
        Ok(cur_mxu)
    }

    /// Encode sibling projections sharing `input` by pre-converting `input` ONCE into
    /// raw unscaled FP16 (`self.scratch.linear_activation`) when `rows in 2..=32` and
    /// `Q6`/`Q8` sg_tensor or `bf16_f16a_sk4_m16` can consume it (skipping conversion when
    /// `raw_f16_act` is already staged by `hc_up_gated_mix_q8_g64_m16`). Dispatches all
    /// read-only sibling projections concurrently via `enc.with_concurrent`.
    #[allow(clippy::too_many_arguments)]
    fn encode_model_linear_siblings_raw_f16(
        &self,
        enc: &Encoder<'_>,
        rows: usize,
        input: &Buffer,
        legs: &[(&GpuLinearWeight, &Buffer)],
        prefer_w4a8: bool,
        mxu_act: Option<MxuF16G64Act>,
        raw_f16_act: Option<RawF16Act>,
    ) -> Result<Option<RawF16Act>, Qwen4ModelError> {
        if rows == 1 || (rows <= 8 && !enc.supports_q6_tensor_matmul()) {
            let _ = self.encode_model_linear_siblings_ext(
                enc,
                rows,
                input,
                legs,
                prefer_w4a8,
                mxu_act,
            )?;
            return Ok(None);
        }
        let weight_in = |w: &GpuLinearWeight| match w {
            GpuLinearWeight::Bf16 { in_features, .. } => *in_features,
            GpuLinearWeight::AffineG64(a) => a.in_features,
            GpuLinearWeight::MxuQ4(m) => m.in_features,
            GpuLinearWeight::PlanarBf16(p) => p.in_features,
        };
        let common_in = legs.first().map(|&(w, _)| weight_in(w)).unwrap_or(0);
        let all_same_in = common_in > 0
            && common_in.is_multiple_of(64)
            && legs.iter().all(|&(w, _)| weight_in(w) == common_in);
        let mut raw_f16 = raw_f16_act.filter(|act| {
            act.rows() == rows
                && act.cols() == common_in
                && ((2..=32).contains(&rows)
                    || act.zero_padded_rows() >= q4_tensor_padded_rows(rows))
        });
        let any_mxu = legs
            .iter()
            .any(|&(w, _)| matches!(w, GpuLinearWeight::MxuQ4(_)));
        let any_q68_or_bf16 = legs.iter().any(|&(w, _)| {
            matches!(
                w,
                GpuLinearWeight::AffineG64(a) if matches!(a.bits, QuantBits::Q6 | QuantBits::Q8)
            ) || matches!(
                w,
                GpuLinearWeight::Bf16 { .. } | GpuLinearWeight::PlanarBf16(_)
            )
        });
        let needed_half_bytes = q4_tensor_padded_rows(rows) * common_in * size_of::<u16>();
        if raw_f16.is_none()
            && rows >= 2
            && !any_mxu
            && all_same_in
            && any_q68_or_bf16
            && enc.supports_q6_tensor_matmul()
            && self.scratch.linear_activation.len() >= needed_half_bytes
        {
            raw_f16 = Some(encode_f32_to_f16_into(
                enc,
                input,
                &self.scratch.linear_activation,
                rows,
                common_in,
            )?);
        }
        if let Some(ref f16_act) = raw_f16 {
            let all_read_only_raw_f16 = rows <= 32
                && legs.len() >= 2
                && legs.iter().all(|&(w, _)| match w {
                    GpuLinearWeight::AffineG64(a) => {
                        matches!(a.bits, QuantBits::Q6 | QuantBits::Q8)
                    }
                    GpuLinearWeight::Bf16 { in_features, .. } => {
                        *in_features >= 512
                            && enc
                                .device()
                                .max_threads_per_threadgroup(BF16_F16A_TENSOR_SK4_M16_KERNEL)
                                .is_some()
                    }
                    GpuLinearWeight::PlanarBf16(w) => {
                        let (_, req) = bf16_planar_m16_schedule_and_kernel(rows, w.out_features);
                        enc.device().max_threads_per_threadgroup(req).is_some()
                    }
                    GpuLinearWeight::MxuQ4(_) => false,
                });
            if all_read_only_raw_f16 {
                enc.with_concurrent(|| {
                    for &(weight, out) in legs {
                        match weight {
                            GpuLinearWeight::Bf16 {
                                out_features,
                                in_features,
                                weight,
                            } => {
                                encode_bf16_f16a_matmul_tensor_f16(
                                    enc,
                                    rows,
                                    *out_features,
                                    *in_features,
                                    f16_act.buf(),
                                    weight,
                                    out,
                                )?;
                            }
                            GpuLinearWeight::PlanarBf16(w) => {
                                let (sched, _) =
                                    bf16_planar_m16_schedule_and_kernel(rows, w.out_features);
                                let _ = encode_bf16_planar_matmul_f16a_m16_typed(
                                    enc,
                                    f16_act,
                                    w,
                                    out,
                                    w.out_features,
                                    false,
                                    sched,
                                )?;
                            }
                            GpuLinearWeight::AffineG64(aff) => {
                                let linear_w = match aff.bits {
                                    QuantBits::Q6 => LinearWeight::Q6G64 {
                                        packed: &aff.weight,
                                        scales: &aff.scales,
                                        biases: &aff.biases,
                                    },
                                    QuantBits::Q8 => LinearWeight::Q8G64 {
                                        packed: &aff.weight,
                                        scales: &aff.scales,
                                        biases: &aff.biases,
                                    },
                                    _ => unreachable!(),
                                };
                                let params =
                                    LinearParams::f32_out(rows, aff.out_features, aff.in_features);
                                let _ = encode_linear_typed(
                                    enc,
                                    params,
                                    LinearInput::RawF16(f16_act.clone()),
                                    linear_w,
                                    out,
                                    self.default_linear_scratch(),
                                )?;
                            }
                            GpuLinearWeight::MxuQ4(_) => unreachable!(),
                        }
                    }
                    Ok(())
                })?;
                return Ok(raw_f16);
            }
        }
        // For `rows > 32` (prefill), run all `Q6`/`Q8` legs first so every one consumes the
        // shared zero-padded `linear_activation` without any non-Q6/Q8 leg (e.g. BF16 router)
        // clobbering it beforehand.
        if let Some(f16_act) = raw_f16.as_ref().filter(|_| rows > 32).cloned() {
            for &(weight, out) in legs {
                if matches!(
                    weight,
                    GpuLinearWeight::AffineG64(a) if matches!(a.bits, QuantBits::Q6 | QuantBits::Q8)
                ) {
                    let _ = self.encode_model_linear_raw_f16(
                        enc,
                        rows,
                        weight,
                        input,
                        out,
                        prefer_w4a8,
                        Some(f16_act.clone()),
                    )?;
                }
            }
            let mut kept = Some(f16_act);
            let mut cur_mxu = mxu_act;
            for &(weight, out) in legs {
                if !matches!(
                    weight,
                    GpuLinearWeight::AffineG64(a) if matches!(a.bits, QuantBits::Q6 | QuantBits::Q8)
                ) {
                    cur_mxu = self.encode_model_linear_ext(
                        enc,
                        rows,
                        weight,
                        input,
                        out,
                        prefer_w4a8,
                        cur_mxu,
                    )?;
                    kept = None;
                }
            }
            return Ok(kept);
        }
        // SLOW PATH (sequential unshared sibling linear fallback): reached only when siblings have
        // mismatched `in_features`, contain `MxuQ4`, or lack raw-FP16 TensorOps eligibility. Each
        // leg executes sequentially and converts `input` independently.
        let mut cur_mxu = mxu_act;
        for &(weight, out) in legs {
            if let Some(f16_act) = raw_f16.take() {
                raw_f16 = self.encode_model_linear_raw_f16(
                    enc,
                    rows,
                    weight,
                    input,
                    out,
                    prefer_w4a8,
                    Some(f16_act),
                )?;
            } else {
                cur_mxu = self.encode_model_linear_ext(
                    enc,
                    rows,
                    weight,
                    input,
                    out,
                    prefer_w4a8,
                    cur_mxu,
                )?;
            }
        }
        Ok(raw_f16)
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_model_linear_raw_f16(
        &self,
        enc: &Encoder<'_>,
        rows: usize,
        weight: &GpuLinearWeight,
        input: &Buffer,
        out: &Buffer,
        prefer_w4a8: bool,
        raw_f16_act: Option<RawF16Act>,
    ) -> Result<Option<RawF16Act>, Qwen4ModelError> {
        match weight {
            GpuLinearWeight::PlanarBf16(w) if (2..=32).contains(&rows) => {
                let (sched, req_kernel) = bf16_planar_m16_schedule_and_kernel(rows, w.out_features);
                if enc
                    .device()
                    .max_threads_per_threadgroup(req_kernel)
                    .is_some()
                {
                    if let Some(f16_act) =
                        raw_f16_act.filter(|a| a.rows() == rows && a.cols() == w.in_features)
                    {
                        let _ = encode_bf16_planar_matmul_f16a_m16_typed(
                            enc,
                            &f16_act,
                            w,
                            out,
                            w.out_features,
                            false,
                            sched,
                        )?;
                        return Ok(Some(f16_act));
                    }
                }
                let _ =
                    self.encode_model_linear_ext(enc, rows, weight, input, out, prefer_w4a8, None)?;
                Ok(None)
            }
            GpuLinearWeight::Bf16 {
                out_features,
                in_features,
                weight: bf16_weight,
            } if (2..=32).contains(&rows)
                && *in_features >= 512
                && enc
                    .device()
                    .max_threads_per_threadgroup(BF16_F16A_TENSOR_SK4_M16_KERNEL)
                    .is_some() =>
            {
                if let Some(f16_act) =
                    raw_f16_act.filter(|a| a.rows() == rows && a.cols() == *in_features)
                {
                    encode_bf16_f16a_matmul_tensor_f16(
                        enc,
                        rows,
                        *out_features,
                        *in_features,
                        f16_act.buf(),
                        bf16_weight,
                        out,
                    )?;
                    Ok(Some(f16_act))
                } else {
                    let _ = self.encode_model_linear_ext(
                        enc,
                        rows,
                        weight,
                        input,
                        out,
                        prefer_w4a8,
                        None,
                    )?;
                    Ok(None)
                }
            }
            GpuLinearWeight::AffineG64(aff)
                if rows >= 2 && matches!(aff.bits, QuantBits::Q6 | QuantBits::Q8) =>
            {
                let scratch = self.default_linear_scratch();
                let linear_w = match aff.bits {
                    QuantBits::Q6 => LinearWeight::Q6G64 {
                        packed: &aff.weight,
                        scales: &aff.scales,
                        biases: &aff.biases,
                    },
                    QuantBits::Q8 => LinearWeight::Q8G64 {
                        packed: &aff.weight,
                        scales: &aff.scales,
                        biases: &aff.biases,
                    },
                    _ => unreachable!(),
                };
                let params = LinearParams::f32_out(rows, aff.out_features, aff.in_features);
                let can_use_raw = match aff.bits {
                    QuantBits::Q6 => enc.supports_q6_tensor_matmul(),
                    QuantBits::Q8 => enc.supports_q8_tensor_matmul(),
                    _ => false,
                };
                if let Some(f16_act) = raw_f16_act.filter(|a| {
                    can_use_raw
                        && a.rows() == rows
                        && a.cols() == aff.in_features
                        && (rows <= 32 || a.zero_padded_rows() >= q4_tensor_padded_rows(rows))
                }) {
                    encode_linear_typed(
                        enc,
                        params,
                        LinearInput::RawF16(f16_act.clone()),
                        linear_w,
                        out,
                        scratch,
                    )?;
                    Ok(Some(f16_act))
                } else {
                    encode_linear_typed(
                        enc,
                        params,
                        LinearInput::F32(F32Act::new(input.clone(), rows, aff.in_features)?),
                        linear_w,
                        out,
                        scratch,
                    )?;
                    Ok(None)
                }
            }
            _ => {
                let _ =
                    self.encode_model_linear_ext(enc, rows, weight, input, out, prefer_w4a8, None)?;
                Ok(None)
            }
        }
    }

    fn encode_model_linear(
        &self,
        enc: &Encoder<'_>,
        rows: usize,
        weight: &GpuLinearWeight,
        input: &Buffer,
        out: &Buffer,
        prefer_w4a8: bool,
    ) -> Result<(), Qwen4ModelError> {
        let _ = self.encode_model_linear_ext(enc, rows, weight, input, out, prefer_w4a8, None)?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_model_linear_ext(
        &self,
        enc: &Encoder<'_>,
        rows: usize,
        weight: &GpuLinearWeight,
        input: &Buffer,
        out: &Buffer,
        prefer_w4a8: bool,
        mxu_act: Option<MxuF16G64Act>,
    ) -> Result<Option<MxuF16G64Act>, Qwen4ModelError> {
        if let GpuLinearWeight::MxuQ4(mxu) = weight {
            if rows == 1 {
                encode_q4_gemv_mxu(
                    enc,
                    1,
                    mxu.in_features,
                    input,
                    mxu,
                    out,
                    0,
                    None,
                    MxuEpilogue::F32,
                )?;
                return Ok(mxu_act);
            }
            if rows > 16 && prefer_w4a8 {
                if let (Some(codes), Some(scales)) =
                    (&self.scratch.w4a8_codes, &self.scratch.w4a8_scales)
                {
                    let w4a8_act = encode_f32_to_i8_g64_into(
                        enc,
                        rows,
                        mxu.in_features,
                        input,
                        codes,
                        scales,
                    )?;
                    encode_q4_matmul_w4a8_mxu(
                        enc,
                        rows,
                        mxu.in_features,
                        w4a8_act.codes(),
                        w4a8_act.scales(),
                        mxu,
                        out,
                        0,
                        None,
                        MxuEpilogue::F32,
                        MxuSchedule::Auto,
                    )?;
                    return Ok(mxu_act);
                }
            }
            let mxu_f16 = match mxu_act {
                Some(act) if act.rows() == rows && act.cols() == mxu.in_features => act,
                _ => encode_f32_to_f16_g64_into(
                    enc,
                    rows,
                    mxu.in_features,
                    input,
                    &self.scratch.linear_activation,
                    &self.scratch.linear_row_sums,
                )?,
            };
            encode_q4_matmul_w4a16_mxu(
                enc,
                rows,
                mxu.in_features,
                mxu_f16.half(),
                mxu_f16.scales(),
                mxu,
                out,
                0,
                None,
                MxuEpilogue::F32,
            )?;
            return Ok(Some(mxu_f16));
        }

        if let GpuLinearWeight::AffineG64(aff) = weight {
            if rows == 1
                && aff.bits == QuantBits::Q4
                && aff.out_features.is_multiple_of(4)
                && aff.in_features.is_multiple_of(64)
                && enc
                    .device()
                    .max_threads_per_threadgroup("q4_decode_g64_f32")
                    .is_some()
            {
                encode_q4_decode_g64_f32(
                    enc,
                    aff.out_features,
                    aff.in_features,
                    input,
                    &aff.weight,
                    &aff.scales,
                    &aff.biases,
                    out,
                )?;
                return Ok(mxu_act);
            }
        }

        let scratch = self.default_linear_scratch();
        match weight {
            GpuLinearWeight::Bf16 {
                out_features,
                in_features,
                weight,
            } => {
                encode_linear_typed(
                    enc,
                    LinearParams::f32_out(rows, *out_features, *in_features),
                    LinearInput::F32(F32Act::new(input.clone(), rows, *in_features)?),
                    LinearWeight::Bf16 { weight },
                    out,
                    scratch,
                )?;
            }
            GpuLinearWeight::AffineG64(aff) => {
                if (2..=8).contains(&rows)
                    && aff.bits == QuantBits::Q6
                    && aff.out_features * aff.in_features >= 2048 * 2048
                    && aff.in_features.is_multiple_of(64)
                    && enc.supports_q6_tensor_matmul()
                {
                    let raw_f16 = encode_f32_to_f16_into(
                        enc,
                        input,
                        &self.scratch.linear_activation,
                        rows,
                        aff.in_features,
                    )?;
                    encode_linear_typed(
                        enc,
                        LinearParams::f32_out(rows, aff.out_features, aff.in_features),
                        LinearInput::RawF16(raw_f16),
                        LinearWeight::Q6G64 {
                            packed: &aff.weight,
                            scales: &aff.scales,
                            biases: &aff.biases,
                        },
                        out,
                        LinearScratch::new(),
                    )?;
                    return Ok(None);
                }
                let linear_w = match aff.bits {
                    QuantBits::Q4 => LinearWeight::Q4G64 {
                        packed: &aff.weight,
                        scales: &aff.scales,
                        biases: &aff.biases,
                    },
                    QuantBits::Q5 => LinearWeight::Q5G64 {
                        packed: &aff.weight,
                        scales: &aff.scales,
                        biases: &aff.biases,
                    },
                    QuantBits::Q6 => LinearWeight::Q6G64 {
                        packed: &aff.weight,
                        scales: &aff.scales,
                        biases: &aff.biases,
                    },
                    QuantBits::Q8 => LinearWeight::Q8G64 {
                        packed: &aff.weight,
                        scales: &aff.scales,
                        biases: &aff.biases,
                    },
                };
                let params = LinearParams::with_w4a8(
                    rows,
                    aff.out_features,
                    aff.in_features,
                    prefer_w4a8 && aff.bits == QuantBits::Q4,
                );
                encode_linear_typed(
                    enc,
                    params,
                    LinearInput::F32(F32Act::new(input.clone(), rows, aff.in_features)?),
                    linear_w,
                    out,
                    scratch,
                )?;
            }
            GpuLinearWeight::PlanarBf16(w) => {
                if rows == 1
                    && input.gpu_address().is_multiple_of(16)
                    && enc
                        .device()
                        .max_threads_per_threadgroup(BF16_PLANAR_GEMV_R1_F32_KERNEL)
                        .is_some()
                {
                    let _ = encode_bf16_planar_gemv_r1_f32(enc, input, w, out)?;
                    return Ok(mxu_act);
                }
                encode_linear_typed(
                    enc,
                    LinearParams::f32_out(rows, w.out_features, w.in_features),
                    LinearInput::F32(F32Act::new(input.clone(), rows, w.in_features)?),
                    LinearWeight::Bf16Planar(w),
                    out,
                    scratch,
                )?;
            }
            GpuLinearWeight::MxuQ4(_) => unreachable!("handled above"),
        }
        Ok(None)
    }
}

#[derive(Clone)]
enum LaneTreeMasks {
    Inline([u32; 16]),
    GpuBuf { buf: Buffer, offset: usize },
}

#[derive(Clone)]
struct LaneRunSpec {
    lane_idx: usize,
    row_offset: usize,
    rows: usize,
    old_seq_len: usize,
    step_pos: Option<[i32; 3]>,
    tree_anc_masks: Option<LaneTreeMasks>,
}

fn build_ple_tree_conv_indices(
    parents: &[i32],
    kernel_size: usize,
    dilation: usize,
    state_len: usize,
) -> Vec<i32> {
    let tokens = parents.len();
    let mut out = vec![-1i32; tokens * kernel_size];
    for t in 0..tokens {
        for k in 0..kernel_size {
            let dist = (kernel_size - 1 - k) * dilation;
            let mut cur = t as i32;
            let mut past = 0usize;
            for _ in 0..dist {
                if cur >= 0 {
                    cur = parents[cur as usize];
                    if cur < 0 {
                        past = 1;
                    }
                } else {
                    past += 1;
                }
            }
            out[t * kernel_size + k] = if cur >= 0 {
                (state_len as i32) + cur
            } else {
                (state_len as i32) - (past as i32)
            };
        }
    }
    out
}

fn i32_slice_to_le_bytes(vals: &[i32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(std::mem::size_of_val(vals));
    for &v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

// ---------------------------------------------------------------------------
// Weight upload helpers
// ---------------------------------------------------------------------------

fn gpu_linear_as_embed(w: &GpuLinearWeight) -> EmbedWeight<'_> {
    match w {
        GpuLinearWeight::Bf16 { weight, .. } => EmbedWeight::Bf16 { table: weight },
        GpuLinearWeight::AffineG64(aff) => match aff.bits {
            QuantBits::Q4 => EmbedWeight::Q4G64 {
                packed: &aff.weight,
                scales: &aff.scales,
                biases: &aff.biases,
            },
            QuantBits::Q5 => EmbedWeight::Q5G64 {
                packed: &aff.weight,
                scales: &aff.scales,
                biases: &aff.biases,
            },
            QuantBits::Q6 => EmbedWeight::Q6G64 {
                packed: &aff.weight,
                scales: &aff.scales,
                biases: &aff.biases,
            },
            QuantBits::Q8 => EmbedWeight::Q8G64 {
                packed: &aff.weight,
                scales: &aff.scales,
                biases: &aff.biases,
            },
        },
        GpuLinearWeight::MxuQ4(_) => unreachable!("embedding table is never MXU-repacked"),
        GpuLinearWeight::PlanarBf16(_) => {
            unreachable!("embedding table is never planar-repacked")
        }
    }
}

fn upload_text_linear_planar_or_flexible(
    device: &Device,
    weights: &Qwen4Weights,
    ctx: &Qwen4UploadContext<'_>,
    suffix: &str,
    expected_out: usize,
    expected_in: usize,
    planar: Option<&mut (PlanarRepackBatch<'_>, PlanarRepackBudget)>,
) -> Result<(GpuLinearWeight, Option<PlanarAffineWeight>), Qwen4ModelError> {
    match weights.resolve_text_linear(suffix, expected_out, expected_in) {
        Ok(spec) => {
            if let Some((batch, budget)) = planar {
                if spec.format == LinearFormat::Bf16 {
                    if let Some(pl_bf16) = batch.repack_bf16_spec(&spec, budget)? {
                        return Ok((GpuLinearWeight::PlanarBf16(pl_bf16), None));
                    }
                } else {
                    let pl_aff = batch.repack_affine_spec(&spec, budget)?;
                    let linear = ctx.upload_linear(&spec)?;
                    return Ok((linear, pl_aff));
                }
            }
            Ok((ctx.upload_linear(&spec)?, None))
        }
        Err(Qwen4WeightError::DtypeMismatch { .. }) => {
            // Fallback for unquantized F32/F16 small projections (e.g. `shared_expert_gate`,
            // `mlp.gate`, `in_proj_a`/`in_proj_b`): cast to BF16 once at load time.
            let meta = weights
                .resolve_text_tensor(&format!("{suffix}.weight"))
                .ok_or_else(|| Qwen4WeightError::MissingTensor {
                    name: format!("{}{suffix}.weight", weights.text_prefix()),
                })?;
            if meta.shape != [expected_out, expected_in] {
                return Err(Qwen4WeightError::ShapeMismatch {
                    name: meta.name.clone(),
                    expected: format!("[{expected_out}, {expected_in}]"),
                    actual: meta.shape.clone(),
                }
                .into());
            }
            let vals = weights.read_tensor_f32(meta)?;
            let bf16 = f32_slice_to_bf16_le_bytes(&vals);
            if let Some((batch, budget)) = planar {
                if let Some(pl_bf16) =
                    batch.repack_bf16_bytes(expected_out, expected_in, &bf16, budget)?
                {
                    return Ok((GpuLinearWeight::PlanarBf16(pl_bf16), None));
                }
            }
            Ok((
                GpuLinearWeight::Bf16 {
                    out_features: expected_out,
                    in_features: expected_in,
                    weight: device.buffer_from_bytes(&bf16)?,
                },
                None,
            ))
        }
        Err(other) => Err(other.into()),
    }
}

fn upload_text_linear_flexible(
    device: &Device,
    weights: &Qwen4Weights,
    ctx: &Qwen4UploadContext<'_>,
    suffix: &str,
    expected_out: usize,
    expected_in: usize,
) -> Result<GpuLinearWeight, Qwen4ModelError> {
    match weights.resolve_text_linear(suffix, expected_out, expected_in) {
        Ok(spec) => Ok(ctx.upload_linear(&spec)?),
        Err(Qwen4WeightError::DtypeMismatch { .. }) => {
            // Fallback for unquantized F32/F16 small projections (e.g. `shared_expert_gate`,
            // `mlp.gate`, `in_proj_a`/`in_proj_b`): cast to BF16 once at load time.
            let meta = weights
                .resolve_text_tensor(&format!("{suffix}.weight"))
                .ok_or_else(|| Qwen4WeightError::MissingTensor {
                    name: format!("{}{suffix}.weight", weights.text_prefix()),
                })?;
            if meta.shape != [expected_out, expected_in] {
                return Err(Qwen4WeightError::ShapeMismatch {
                    name: meta.name.clone(),
                    expected: format!("[{expected_out}, {expected_in}]"),
                    actual: meta.shape.clone(),
                }
                .into());
            }
            let vals = weights.read_tensor_f32(meta)?;
            let bf16 = f32_slice_to_bf16_le_bytes(&vals);
            Ok(GpuLinearWeight::Bf16 {
                out_features: expected_out,
                in_features: expected_in,
                weight: device.buffer_from_bytes(&bf16)?,
            })
        }
        Err(other) => Err(other.into()),
    }
}

fn read_required_text_f32(
    weights: &Qwen4Weights,
    suffix: &str,
    expected_len: usize,
) -> Result<Vec<f32>, Qwen4ModelError> {
    let meta =
        weights
            .resolve_text_tensor(suffix)
            .ok_or_else(|| Qwen4WeightError::MissingTensor {
                name: format!("{}{suffix}", weights.text_prefix()),
            })?;
    let vals = weights.read_tensor_f32(meta)?;
    if vals.len() != expected_len {
        return Err(Qwen4ModelError::InvalidShape {
            context: "read_required_text_f32",
            detail: format!(
                "{}: expected {expected_len} elements, got {}",
                meta.name,
                vals.len()
            ),
        });
    }
    Ok(vals)
}

fn read_conv1d_weight_f32(
    weights: &Qwen4Weights,
    suffix: &str,
    channels: usize,
    kernel_size: usize,
) -> Result<Vec<f32>, Qwen4ModelError> {
    let meta =
        weights
            .resolve_text_tensor(suffix)
            .ok_or_else(|| Qwen4WeightError::MissingTensor {
                name: format!("{}{suffix}", weights.text_prefix()),
            })?;
    let vals = weights.read_tensor_f32(meta)?;
    if vals.len() != channels * kernel_size {
        return Err(Qwen4ModelError::InvalidShape {
            context: "read_conv1d_weight_f32",
            detail: format!(
                "{}: expected {} elements ([{channels}, {kernel_size}]), got {}",
                meta.name,
                channels * kernel_size,
                vals.len()
            ),
        });
    }
    // Check if stored transposed as `[kernel_size, channels]` or `[1, kernel_size, channels]`.
    let is_transposed = meta.shape == [kernel_size, channels]
        || meta.shape == [1, kernel_size, channels]
        || meta.shape == [kernel_size, 1, channels];
    if is_transposed && channels != kernel_size {
        let mut out = vec![0.0f32; channels * kernel_size];
        for k in 0..kernel_size {
            for c in 0..channels {
                out[c * kernel_size + k] = vals[k * channels + c];
            }
        }
        return Ok(out);
    }
    Ok(vals)
}

fn slice_buffer_aligned(
    device: &Device,
    buf: &Buffer,
    offset_bytes: usize,
    len_bytes: usize,
    alignment: usize,
) -> Result<Buffer, Qwen4ModelError> {
    if alignment == 0 || (buf.gpu_address() + offset_bytes as u64).is_multiple_of(alignment as u64)
    {
        return Ok(device.buffer_view(buf, offset_bytes, len_bytes)?);
    }
    let raw = buf.read_range(offset_bytes, len_bytes)?;
    Ok(device.buffer_from_bytes(&raw)?)
}

fn slice_linear_rows(
    device: &Device,
    weight: &GpuLinearWeight,
    row_start: usize,
    row_count: usize,
) -> Result<GpuLinearWeight, Qwen4ModelError> {
    match weight {
        GpuLinearWeight::Bf16 {
            out_features,
            in_features,
            weight: buf,
        } => {
            if row_start + row_count > *out_features {
                return Err(Qwen4ModelError::InvalidShape {
                    context: "slice_linear_rows",
                    detail: format!(
                        "rows {row_start}..{} out of bounds for {out_features}",
                        row_start + row_count
                    ),
                });
            }
            let row_bytes = in_features * size_of::<u16>();
            let sliced = slice_buffer_aligned(
                device,
                buf,
                row_start * row_bytes,
                row_count * row_bytes,
                WEIGHT_BUFFER_ALIGNMENT,
            )?;
            Ok(GpuLinearWeight::Bf16 {
                out_features: row_count,
                in_features: *in_features,
                weight: sliced,
            })
        }
        GpuLinearWeight::AffineG64(aff) => {
            if row_start + row_count > aff.out_features {
                return Err(Qwen4ModelError::InvalidShape {
                    context: "slice_linear_rows",
                    detail: format!(
                        "rows {row_start}..{} out of bounds for {}",
                        row_start + row_count,
                        aff.out_features
                    ),
                });
            }
            let w_row_bytes = aff.bits.packed_words(aff.in_features) * size_of::<u32>();
            let m_row_bytes = (aff.in_features / QUANT_GROUP_64) * size_of::<u16>();
            Ok(GpuLinearWeight::AffineG64(GpuAffineWeight {
                bits: aff.bits,
                group_size: aff.group_size,
                out_features: row_count,
                in_features: aff.in_features,
                weight: slice_buffer_aligned(
                    device,
                    &aff.weight,
                    row_start * w_row_bytes,
                    row_count * w_row_bytes,
                    WEIGHT_BUFFER_ALIGNMENT,
                )?,
                scales: slice_buffer_aligned(
                    device,
                    &aff.scales,
                    row_start * m_row_bytes,
                    row_count * m_row_bytes,
                    SCALE_BUFFER_ALIGNMENT,
                )?,
                biases: slice_buffer_aligned(
                    device,
                    &aff.biases,
                    row_start * m_row_bytes,
                    row_count * m_row_bytes,
                    SCALE_BUFFER_ALIGNMENT,
                )?,
                expanded_from_g128: aff.expanded_from_g128,
            }))
        }
        GpuLinearWeight::MxuQ4(mxu) => Ok(GpuLinearWeight::MxuQ4(
            mxu.slice_out_rows(device, row_start, row_count)?,
        )),
        GpuLinearWeight::PlanarBf16(_) => Err(Qwen4ModelError::InvalidShape {
            context: "slice_linear_rows",
            detail: "cannot row-slice an already repacked PlanarBf16Weight".to_owned(),
        }),
    }
}

fn load_ple_layer(
    device: &Device,
    weights: &Qwen4Weights,
    ctx: &Qwen4UploadContext<'_>,
    text: &Qwen4TextConfig,
    layer_idx: usize,
    ple_cache_rows: usize,
    mut planar: Option<&mut (PlanarRepackBatch<'_>, PlanarRepackBudget)>,
) -> Result<LayerPleGpu, Qwen4ModelError> {
    let table = weights.open_ple_table(layer_idx)?;
    let hash_spec = PleHashSpec::from_config_and_table(text, &table)?;
    let prefix = format!("layers.{layer_idx}.ple");
    let hc_hidden = text.hc_hidden_size();

    let (key_proj, _) = upload_text_linear_planar_or_flexible(
        device,
        weights,
        ctx,
        &format!("{prefix}.key_proj"),
        hc_hidden,
        text.ple_embed_dim,
        planar.as_deref_mut(),
    )?;
    let (value_proj, _) = upload_text_linear_planar_or_flexible(
        device,
        weights,
        ctx,
        &format!("{prefix}.value_proj"),
        text.hidden_size,
        text.ple_embed_dim,
        planar,
    )?;

    let norm_key =
        read_required_text_f32(weights, &format!("{prefix}.norm_key.weight"), hc_hidden)?;
    let norm_query =
        read_required_text_f32(weights, &format!("{prefix}.norm_query.weight"), hc_hidden)?;
    let norm_conv =
        read_required_text_f32(weights, &format!("{prefix}.norm_conv.weight"), hc_hidden)?;
    let conv1d = read_conv1d_weight_f32(
        weights,
        &format!("{prefix}.conv1d.weight"),
        hc_hidden,
        text.ple_conv_kernel_size,
    )?;

    let fold_one = weights.norm_weight_centering().needs_load_shift();
    let norm_key = if fold_one {
        one_centered_norm_weights(&norm_key)
    } else {
        norm_key
    };
    let norm_query = if fold_one {
        one_centered_norm_weights(&norm_query)
    } else {
        norm_query
    };
    let norm_conv = if fold_one {
        one_centered_norm_weights(&norm_conv)
    } else {
        norm_conv
    };

    let ple_weights = PleGpuWeights {
        hc_count: text.hc_count,
        hidden_size: text.hidden_size,
        ple_embed_dim: text.ple_embed_dim,
        ple_conv_kernel_size: text.ple_conv_kernel_size,
        ngram_size: text.ngram_size,
        rms_norm_eps: text.rms_norm_eps,
        key_proj,
        value_proj,
        norm_key_one_centered: buffer_from_f32(device, &norm_key)?,
        norm_query_one_centered: buffer_from_f32(device, &norm_query)?,
        norm_conv_one_centered: buffer_from_f32(device, &norm_conv)?,
        conv1d_weight: buffer_from_f32(device, &conv1d)?,
    };

    let affine_format = table.uniform_affine_g64_format();
    let row_width = table.row_width();
    let packed_table = PackedPleTable::open_or_build_default(
        table,
        weights.weight_identity(),
        hash_spec.ple_layer_index,
        layer_idx,
    );
    let row_cache = PleRowCache::new_raw_affine_g64_or_bf16(packed_table, ple_cache_rows);
    let gpu_slab = affine_format.map(|fmt| PleGpuSlab::new_affine(row_width, fmt));

    Ok(LayerPleGpu {
        hash_spec,
        weights: ple_weights,
        row_cache: Arc::new(Mutex::new(row_cache)),
        gpu_slab,
    })
}

fn load_gdn_layer(
    device: &Device,
    weights: &Qwen4Weights,
    ctx: &Qwen4UploadContext<'_>,
    text: &Qwen4TextConfig,
    layer_idx: usize,
    mut planar: Option<&mut (PlanarRepackBatch<'_>, PlanarRepackBudget)>,
) -> Result<GdnGpuWeights, Qwen4ModelError> {
    let prefix = format!("layers.{layer_idx}.linear_attn");
    let h = text.hidden_size;
    let conv_dim = text.gdn_conv_dim();
    let val_dim = text.gdn_value_dim();
    let hv = text.linear_num_value_heads;
    let dv = text.linear_value_head_dim;

    if text.linear_conv_kernel_dim != 4 {
        return Err(Qwen4ModelError::InvalidShape {
            context: "load_gdn_layer.conv_kernel_dim",
            detail: format!(
                "Metal GDN conv1d_silu requires kernel_dim == 4, got {}",
                text.linear_conv_kernel_dim
            ),
        });
    }

    let (in_proj_qkv, in_proj_qkv_planar) = upload_text_linear_planar_or_flexible(
        device,
        weights,
        ctx,
        &format!("{prefix}.in_proj_qkv"),
        conv_dim,
        h,
        planar.as_deref_mut(),
    )?;
    let (in_proj_z, in_proj_z_planar) = upload_text_linear_planar_or_flexible(
        device,
        weights,
        ctx,
        &format!("{prefix}.in_proj_z"),
        val_dim,
        h,
        planar.as_deref_mut(),
    )?;
    let (in_proj_a, in_proj_a_planar) = upload_text_linear_planar_or_flexible(
        device,
        weights,
        ctx,
        &format!("{prefix}.in_proj_a"),
        hv,
        h,
        planar.as_deref_mut(),
    )?;
    let (in_proj_b, in_proj_b_planar) = upload_text_linear_planar_or_flexible(
        device,
        weights,
        ctx,
        &format!("{prefix}.in_proj_b"),
        hv,
        h,
        planar.as_deref_mut(),
    )?;
    let (out_proj, out_proj_planar) = upload_text_linear_planar_or_flexible(
        device,
        weights,
        ctx,
        &format!("{prefix}.out_proj"),
        h,
        val_dim,
        planar,
    )?;

    let conv_f32 = read_conv1d_weight_f32(
        weights,
        &format!("{prefix}.conv1d.weight"),
        conv_dim,
        text.linear_conv_kernel_dim,
    )?;
    let conv1d_weight_bf16 = device.buffer_from_bytes(&f32_slice_to_bf16_le_bytes(&conv_f32))?;

    let a_log_vals = read_required_text_f32(weights, &format!("{prefix}.A_log"), hv)?;
    let dt_bias_vals = read_required_text_f32(weights, &format!("{prefix}.dt_bias"), hv)?;
    // GDN `linear_attn.norm.weight` is one-centered (`w`, NOT `1 + w`).
    let norm_vals = read_required_text_f32(weights, &format!("{prefix}.norm.weight"), dv)?;
    let mut norm_tiled = Vec::with_capacity(hv * dv);
    for _ in 0..hv {
        norm_tiled.extend_from_slice(&norm_vals);
    }

    Ok(GdnGpuWeights {
        in_proj_qkv,
        in_proj_z,
        in_proj_a,
        in_proj_b,
        in_proj_qkv_planar,
        in_proj_z_planar,
        in_proj_a_planar,
        in_proj_b_planar,
        qzba_mxu: None,
        out_proj,
        out_proj_planar,
        conv1d_weight_bf16,
        a_log: buffer_from_f32(device, &a_log_vals)?,
        dt_bias: buffer_from_f32(device, &dt_bias_vals)?,
        norm_weight: buffer_from_f32(device, &norm_vals)?,
        norm_weight_tiled: buffer_from_f32(device, &norm_tiled)?,
    })
}

fn load_qsa_layer(
    device: &Device,
    weights: &Qwen4Weights,
    ctx: &Qwen4UploadContext<'_>,
    text: &Qwen4TextConfig,
    layer_idx: usize,
    mut planar: Option<&mut (PlanarRepackBatch<'_>, PlanarRepackBudget)>,
) -> Result<QsaGpuWeights, Qwen4ModelError> {
    let prefix = format!("layers.{layer_idx}.self_attn");
    let h = text.hidden_size;
    let nq = text.num_attention_heads;
    let nkv = text.num_key_value_heads;
    let hd = text.head_dim;

    let (q_proj, q_proj_planar) = upload_text_linear_planar_or_flexible(
        device,
        weights,
        ctx,
        &format!("{prefix}.q_proj"),
        2 * nq * hd,
        h,
        planar.as_deref_mut(),
    )?;
    let (k_proj, k_proj_planar) = upload_text_linear_planar_or_flexible(
        device,
        weights,
        ctx,
        &format!("{prefix}.k_proj"),
        nkv * hd,
        h,
        planar.as_deref_mut(),
    )?;
    let (v_proj, v_proj_planar) = upload_text_linear_planar_or_flexible(
        device,
        weights,
        ctx,
        &format!("{prefix}.v_proj"),
        nkv * hd,
        h,
        planar.as_deref_mut(),
    )?;
    let (o_proj, o_proj_planar) = upload_text_linear_planar_or_flexible(
        device,
        weights,
        ctx,
        &format!("{prefix}.o_proj"),
        h,
        nq * hd,
        planar.as_deref_mut(),
    )?;

    let fold_one = weights.norm_weight_centering().needs_load_shift();
    let raw_q_norm = read_required_text_f32(weights, &format!("{prefix}.q_norm.weight"), hd)?;
    let q_norm = if fold_one {
        one_centered_norm_weights(&raw_q_norm)
    } else {
        raw_q_norm
    };
    let mut q_norm_tiled = Vec::with_capacity(nq * hd);
    for _ in 0..nq {
        q_norm_tiled.extend_from_slice(&q_norm);
    }

    let raw_k_norm = read_required_text_f32(weights, &format!("{prefix}.k_norm.weight"), hd)?;
    let k_norm = if fold_one {
        one_centered_norm_weights(&raw_k_norm)
    } else {
        raw_k_norm
    };
    let mut k_norm_tiled = Vec::with_capacity(nkv * hd);
    for _ in 0..nkv {
        k_norm_tiled.extend_from_slice(&k_norm);
    }

    let indexer_cfg = QsaIndexerConfig::from_text_config(text)?;
    let idx_hd = indexer_cfg.head_dim;
    let idx_q_rows = indexer_cfg.num_heads * idx_hd;
    let idx_total_rows = (indexer_cfg.num_heads + indexer_cfg.kv_heads) * idx_hd;

    // Support both `layers.{i}.self_attn.indexer.*` and flat `layers.{i}.self_attn.*`.
    let idx_prefix = if weights
        .resolve_text_tensor(&format!("{prefix}.indexer.index_qk_proj.weight"))
        .is_some()
    {
        format!("{prefix}.indexer")
    } else {
        prefix.clone()
    };

    let idx_qk_suffix = format!("{idx_prefix}.index_qk_proj");
    let (index_q_proj, index_k_proj, index_q_proj_planar, index_k_proj_planar) = if let (
        Ok(spec),
        Some((batch, budget)),
    ) = (
        weights.resolve_text_linear(&idx_qk_suffix, idx_total_rows, h),
        planar,
    ) {
        let slices = [(0usize, idx_q_rows), (idx_q_rows, idx_hd)];
        if spec.format == LinearFormat::Bf16 {
            if let Some(mut parts) = batch.repack_bf16_spec_sliced(&spec, &slices, budget)? {
                let k_pl = parts.pop().expect("two slices");
                let q_pl = parts.pop().expect("two slices");
                (
                    GpuLinearWeight::PlanarBf16(q_pl),
                    GpuLinearWeight::PlanarBf16(k_pl),
                    None,
                    None,
                )
            } else {
                let index_qk = ctx.upload_linear(&spec)?;
                (
                    slice_linear_rows(device, &index_qk, 0, idx_q_rows)?,
                    slice_linear_rows(device, &index_qk, idx_q_rows, idx_hd)?,
                    None,
                    None,
                )
            }
        } else {
            let (q_pl, k_pl) =
                if let Some(mut parts) = batch.repack_affine_spec_sliced(&spec, &slices, budget)? {
                    let k_p = parts.pop();
                    let q_p = parts.pop();
                    (q_p, k_p)
                } else {
                    (None, None)
                };
            let index_qk = ctx.upload_linear(&spec)?;
            (
                slice_linear_rows(device, &index_qk, 0, idx_q_rows)?,
                slice_linear_rows(device, &index_qk, idx_q_rows, idx_hd)?,
                q_pl,
                k_pl,
            )
        }
    } else {
        let index_qk =
            upload_text_linear_flexible(device, weights, ctx, &idx_qk_suffix, idx_total_rows, h)?;
        (
            slice_linear_rows(device, &index_qk, 0, idx_q_rows)?,
            slice_linear_rows(device, &index_qk, idx_q_rows, idx_hd)?,
            None,
            None,
        )
    };

    let raw_idx_q_norm =
        read_required_text_f32(weights, &format!("{idx_prefix}.q_layernorm.weight"), idx_hd)?;
    let idx_q_norm = if fold_one {
        one_centered_norm_weights(&raw_idx_q_norm)
    } else {
        raw_idx_q_norm
    };
    let mut idx_q_norm_tiled = Vec::with_capacity(idx_q_rows);
    for _ in 0..indexer_cfg.num_heads {
        idx_q_norm_tiled.extend_from_slice(&idx_q_norm);
    }
    let raw_idx_k_norm =
        read_required_text_f32(weights, &format!("{idx_prefix}.k_layernorm.weight"), idx_hd)?;
    let idx_k_norm = if fold_one {
        one_centered_norm_weights(&raw_idx_k_norm)
    } else {
        raw_idx_k_norm
    };

    Ok(QsaGpuWeights {
        q_proj,
        k_proj,
        v_proj,
        q_proj_planar,
        k_proj_planar,
        v_proj_planar,
        qkv_idx_mxu: None,
        o_proj,
        o_proj_planar,
        q_norm_one_centered: buffer_from_f32(device, &q_norm)?,
        k_norm_one_centered: buffer_from_f32(device, &k_norm)?,
        q_norm_tiled_one_centered: buffer_from_f32(device, &q_norm_tiled)?,
        k_norm_tiled_one_centered: buffer_from_f32(device, &k_norm_tiled)?,
        indexer_cfg,
        index_q_proj,
        index_k_proj,
        index_q_proj_planar,
        index_k_proj_planar,
        index_q_norm_tiled_one_centered: buffer_from_f32(device, &idx_q_norm_tiled)?,
        index_k_norm_one_centered: buffer_from_f32(device, &idx_k_norm)?,
    })
}

enum UploadedStacked {
    Bf16 {
        weight: Buffer,
    },
    Affine {
        bits: u32,
        packed: Buffer,
        scales: Buffer,
        biases: Buffer,
    },
}

fn upload_stacked_spec(
    device: &Device,
    _weights: &Qwen4Weights,
    ctx: &Qwen4UploadContext<'_>,
    spec: &StackedLinearSpec,
) -> Result<UploadedStacked, Qwen4ModelError> {
    match spec.format {
        LinearFormat::Bf16 => Ok(UploadedStacked::Bf16 {
            weight: ctx.upload_raw(&spec.weight, WEIGHT_BUFFER_ALIGNMENT)?,
        }),
        LinearFormat::Affine {
            bits,
            group_size,
            scale_dtype,
        } => {
            let s_meta = spec
                .scales
                .as_ref()
                .ok_or_else(|| Qwen4WeightError::MissingTensor {
                    name: format!("{}.scales", spec.module_key),
                })?;
            let b_meta = spec
                .biases
                .as_ref()
                .ok_or_else(|| Qwen4WeightError::MissingTensor {
                    name: format!("{}.biases", spec.module_key),
                })?;
            // Packed `U32` words are byte-identical between G64 and G128.
            let packed = ctx.upload_raw(&spec.weight, WEIGHT_BUFFER_ALIGNMENT)?;
            let (scales, biases) = match group_size {
                QUANT_GROUP_64 => {
                    if scale_dtype == Dtype::Bf16 {
                        (
                            ctx.upload_raw(s_meta, SCALE_BUFFER_ALIGNMENT)?,
                            ctx.upload_raw(b_meta, SCALE_BUFFER_ALIGNMENT)?,
                        )
                    } else {
                        let s_raw = ctx.read_tensor_bytes(s_meta)?;
                        let b_raw = ctx.read_tensor_bytes(b_meta)?;
                        let s_bf16 = cast_metadata_to_bf16(&s_raw, scale_dtype, s_meta.elements())?;
                        let b_bf16 = cast_metadata_to_bf16(&b_raw, scale_dtype, b_meta.elements())?;
                        (
                            device.buffer_from_bytes(&s_bf16)?,
                            device.buffer_from_bytes(&b_bf16)?,
                        )
                    }
                }
                QUANT_GROUP_128 => {
                    let total_rows = spec.num_experts * spec.out_features;
                    let groups_128 = spec.in_features / QUANT_GROUP_128;
                    let s_raw = ctx.read_tensor_bytes(s_meta)?;
                    let b_raw = ctx.read_tensor_bytes(b_meta)?;
                    let s_exp = expand_g128_metadata_to_g64_bf16(
                        &s_raw,
                        scale_dtype,
                        total_rows,
                        groups_128,
                    )?;
                    let b_exp = expand_g128_metadata_to_g64_bf16(
                        &b_raw,
                        scale_dtype,
                        total_rows,
                        groups_128,
                    )?;
                    (
                        device.buffer_from_bytes(&s_exp)?,
                        device.buffer_from_bytes(&b_exp)?,
                    )
                }
                other => {
                    return Err(Qwen4WeightError::UnsupportedQuant {
                        name: spec.module_key.clone(),
                        reason: format!("GPU MoE supports group_size 64 or 128, got {other}"),
                    }
                    .into());
                }
            };
            Ok(UploadedStacked::Affine {
                bits: bits.bits(),
                packed,
                scales,
                biases,
            })
        }
    }
}

fn upload_loaded_bytes(
    device: &Device,
    bytes: LoadedLinearBytes,
) -> Result<UploadedStacked, Qwen4ModelError> {
    match bytes {
        LoadedLinearBytes::Bf16 { weight } => Ok(UploadedStacked::Bf16 {
            weight: device.buffer_from_bytes(&weight)?,
        }),
        LoadedLinearBytes::AffineG64 {
            bits,
            weight,
            scales_bf16,
            biases_bf16,
            ..
        } => Ok(UploadedStacked::Affine {
            bits: bits.bits(),
            packed: device.buffer_from_bytes(&weight)?,
            scales: device.buffer_from_bytes(&scales_bf16)?,
            biases: device.buffer_from_bytes(&biases_bf16)?,
        }),
    }
}

fn stack_per_expert_specs(
    device: &Device,
    weights: &Qwen4Weights,
    specs: &[crate::weights::LinearTensorSpec],
) -> Result<UploadedStacked, Qwen4ModelError> {
    let first = weights.load_linear_g64_bytes(&specs[0])?;
    match first {
        LoadedLinearBytes::Bf16 { weight: mut w_all } => {
            w_all.reserve(w_all.len() * (specs.len() - 1));
            for spec in &specs[1..] {
                match weights.load_linear_g64_bytes(spec)? {
                    LoadedLinearBytes::Bf16 { weight } => w_all.extend_from_slice(&weight),
                    _ => {
                        return Err(Qwen4ModelError::InvalidShape {
                            context: "stack_per_expert_specs",
                            detail: "mixed BF16 and affine experts within one MoE layer".to_owned(),
                        });
                    }
                }
            }
            Ok(UploadedStacked::Bf16 {
                weight: device.buffer_from_bytes(&w_all)?,
            })
        }
        LoadedLinearBytes::AffineG64 {
            bits,
            weight: mut w_all,
            scales_bf16: mut s_all,
            biases_bf16: mut b_all,
            ..
        } => {
            w_all.reserve(w_all.len() * (specs.len() - 1));
            s_all.reserve(s_all.len() * (specs.len() - 1));
            b_all.reserve(b_all.len() * (specs.len() - 1));
            for spec in &specs[1..] {
                match weights.load_linear_g64_bytes(spec)? {
                    LoadedLinearBytes::AffineG64 {
                        bits: b2,
                        weight,
                        scales_bf16,
                        biases_bf16,
                        ..
                    } if b2 == bits => {
                        w_all.extend_from_slice(&weight);
                        s_all.extend_from_slice(&scales_bf16);
                        b_all.extend_from_slice(&biases_bf16);
                    }
                    _ => {
                        return Err(Qwen4ModelError::InvalidShape {
                            context: "stack_per_expert_specs",
                            detail: "inconsistent expert quantization within one MoE layer"
                                .to_owned(),
                        });
                    }
                }
            }
            Ok(UploadedStacked::Affine {
                bits: bits.bits(),
                packed: device.buffer_from_bytes(&w_all)?,
                scales: device.buffer_from_bytes(&s_all)?,
                biases: device.buffer_from_bytes(&b_all)?,
            })
        }
    }
}

fn combine_gate_up_w13(
    gate: UploadedStacked,
    up: UploadedStacked,
) -> Result<StackedExpertsW13, Qwen4ModelError> {
    match (gate, up) {
        (UploadedStacked::Bf16 { weight: g }, UploadedStacked::Bf16 { weight: u }) => {
            Ok(StackedExpertsW13::SplitBf16 { gate: g, up: u })
        }
        (
            UploadedStacked::Affine {
                bits: bg,
                packed: gp,
                scales: gs,
                biases: gb,
            },
            UploadedStacked::Affine {
                bits: bu,
                packed: up_p,
                scales: up_s,
                biases: up_b,
            },
        ) if bg == bu => Ok(StackedExpertsW13::SplitAffine {
            bits: bg,
            gate_packed: gp,
            gate_scales: gs,
            gate_biases: gb,
            up_packed: up_p,
            up_scales: up_s,
            up_biases: up_b,
        }),
        _ => Err(Qwen4ModelError::InvalidShape {
            context: "combine_gate_up_w13",
            detail: "MoE gate_proj and up_proj must share identical format and bit width"
                .to_owned(),
        }),
    }
}

fn uploaded_to_w2(down: UploadedStacked) -> StackedExpertsW2 {
    match down {
        UploadedStacked::Bf16 { weight } => StackedExpertsW2::Bf16 { weight },
        UploadedStacked::Affine {
            bits,
            packed,
            scales,
            biases,
        } => StackedExpertsW2::Affine {
            bits,
            packed,
            scales,
            biases,
        },
    }
}

fn load_moe_layer(
    device: &Device,
    weights: &Qwen4Weights,
    ctx: &Qwen4UploadContext<'_>,
    text: &Qwen4TextConfig,
    layer_idx: usize,
    mut planar: Option<&mut (PlanarRepackBatch<'_>, PlanarRepackBudget)>,
) -> Result<MoeGpuWeights, Qwen4ModelError> {
    let prefix = format!("layers.{layer_idx}.mlp");
    let h = text.hidden_size;
    let shared_inter = text.shared_expert_intermediate_size;

    let router_suffix = format!("{prefix}.gate");
    let shared_gate_suffix = format!("{prefix}.shared_expert_gate");
    let router_spec = weights
        .resolve_text_linear(&router_suffix, text.num_experts, h)
        .ok();
    let shared_gate_spec = weights.resolve_text_linear(&shared_gate_suffix, 1, h).ok();

    let mut router_gate = match &router_spec {
        Some(spec) => ctx.upload_linear(spec)?,
        None => {
            upload_text_linear_flexible(device, weights, ctx, &router_suffix, text.num_experts, h)?
        }
    };

    let layout = weights.resolve_moe_experts(layer_idx)?;
    let (experts_w13, experts_w2) = match layout {
        MoeExpertLayout::SwitchMlp { gate, up, down } => {
            let g = upload_stacked_spec(device, weights, ctx, &gate)?;
            let u = upload_stacked_spec(device, weights, ctx, &up)?;
            let d = upload_stacked_spec(device, weights, ctx, &down)?;
            (combine_gate_up_w13(g, u)?, uploaded_to_w2(d))
        }
        MoeExpertLayout::FusedGateUp { gate_up, down } => {
            let (g_bytes, u_bytes) = weights.split_fused_gate_up_g64_bytes(&gate_up)?;
            let g = upload_loaded_bytes(device, g_bytes)?;
            let u = upload_loaded_bytes(device, u_bytes)?;
            let d = upload_stacked_spec(device, weights, ctx, &down)?;
            (combine_gate_up_w13(g, u)?, uploaded_to_w2(d))
        }
        MoeExpertLayout::PerExpert { gate, up, down } => {
            let g = stack_per_expert_specs(device, weights, &gate)?;
            let u = stack_per_expert_specs(device, weights, &up)?;
            let d = stack_per_expert_specs(device, weights, &down)?;
            (combine_gate_up_w13(g, u)?, uploaded_to_w2(d))
        }
    };

    let (shared_gate_proj, shared_gate_proj_planar) = upload_text_linear_planar_or_flexible(
        device,
        weights,
        ctx,
        &format!("{prefix}.shared_expert.gate_proj"),
        shared_inter,
        h,
        planar.as_deref_mut(),
    )?;
    let (shared_up_proj, shared_up_proj_planar) = upload_text_linear_planar_or_flexible(
        device,
        weights,
        ctx,
        &format!("{prefix}.shared_expert.up_proj"),
        shared_inter,
        h,
        planar.as_deref_mut(),
    )?;
    let (shared_down_proj, shared_down_proj_planar) = upload_text_linear_planar_or_flexible(
        device,
        weights,
        ctx,
        &format!("{prefix}.shared_expert.down_proj"),
        h,
        shared_inter,
        planar,
    )?;
    let shared_expert_gate = match &shared_gate_spec {
        Some(spec) => ctx.upload_linear(spec)?,
        None => upload_text_linear_flexible(device, weights, ctx, &shared_gate_suffix, 1, h)?,
    };

    // Read BF16 router + shared_expert_gate via `F_NOCACHE` when available so building
    // the stacked `[num_experts + 1, h]` buffer never faults `MAP_PRIVATE` shard pages.
    let router_and_shared_gate_bf16 = if let (Some(r_spec), Some(s_spec)) = (
        router_spec
            .as_ref()
            .filter(|s| s.format == LinearFormat::Bf16),
        shared_gate_spec
            .as_ref()
            .filter(|s| s.format == LinearFormat::Bf16),
    ) {
        if (r_spec.out_features * r_spec.in_features * size_of::<u16>())
            .is_multiple_of(WEIGHT_BUFFER_ALIGNMENT)
            && s_spec.out_features == 1
            && s_spec.in_features == r_spec.in_features
        {
            let r_bytes = ctx.read_tensor_bytes(&r_spec.weight)?;
            let s_bytes = ctx.read_tensor_bytes(&s_spec.weight)?;
            let mut combined_bytes = Vec::with_capacity(r_bytes.len() + s_bytes.len());
            combined_bytes.extend_from_slice(&r_bytes);
            combined_bytes.extend_from_slice(&s_bytes);
            let combined_buf = device.buffer_from_bytes(&combined_bytes)?;
            let router_view = device.buffer_view(&combined_buf, 0, r_bytes.len())?;
            router_gate = GpuLinearWeight::Bf16 {
                out_features: r_spec.out_features,
                in_features: r_spec.in_features,
                weight: router_view,
            };
            Some(combined_buf)
        } else {
            try_build_router_and_shared_gate_bf16(device, &mut router_gate, &shared_expert_gate)?
        }
    } else {
        try_build_router_and_shared_gate_bf16(device, &mut router_gate, &shared_expert_gate)?
    };

    Ok(MoeGpuWeights {
        router_gate,
        router_and_shared_gate_bf16,
        experts_w13,
        experts_w2,
        shared_gate_proj,
        shared_up_proj,
        shared_down_proj,
        shared_gate_proj_planar,
        shared_up_proj_planar,
        shared_down_proj_planar,
        shared_gate_up_mxu: None,
        shared_down_mxu: None,
        shared_expert_gate,
    })
}

fn try_build_router_and_shared_gate_bf16(
    device: &Device,
    router_gate: &mut GpuLinearWeight,
    shared_expert_gate: &GpuLinearWeight,
) -> Result<Option<Buffer>, Qwen4ModelError> {
    let (num_e, h, r_bytes) = match router_gate {
        GpuLinearWeight::Bf16 {
            out_features,
            in_features,
            weight,
        } if (*out_features * *in_features * size_of::<u16>())
            .is_multiple_of(WEIGHT_BUFFER_ALIGNMENT) =>
        {
            let bytes = weight.read_range(0, *out_features * *in_features * size_of::<u16>())?;
            (*out_features, *in_features, bytes)
        }
        _ => return Ok(None),
    };

    let s_bytes = match shared_expert_gate {
        GpuLinearWeight::Bf16 {
            out_features: 1,
            in_features,
            weight,
        } if *in_features == h => weight.read_range(0, h * size_of::<u16>())?,
        GpuLinearWeight::AffineG64(aff)
            if aff.out_features == 1
                && aff.in_features == h
                && aff.group_size > 0
                && h > 0
                && h.is_multiple_of(aff.group_size)
                && h.is_multiple_of(32) =>
        {
            let packed_bytes = aff.bits.packed_words(h) * size_of::<u32>();
            let meta_bytes = (h / aff.group_size) * size_of::<u16>();
            if aff.weight.len() < packed_bytes
                || aff.scales.len() < meta_bytes
                || aff.biases.len() < meta_bytes
            {
                return Ok(None);
            }
            let w_raw = aff.weight.read_range(0, packed_bytes)?;
            let s_raw = aff.scales.read_range(0, meta_bytes)?;
            let b_raw = aff.biases.read_range(0, meta_bytes)?;
            let mut vals = vec![0.0f32; h];
            if dequantize_affine_row_f32(
                &w_raw,
                &s_raw,
                &b_raw,
                aff.bits,
                aff.group_size,
                Dtype::Bf16,
                &mut vals,
            )
            .is_err()
            {
                return Ok(None);
            }
            f32_slice_to_bf16_le_bytes(&vals)
        }
        _ => return Ok(None),
    };

    let mut combined_bytes = Vec::with_capacity(r_bytes.len() + s_bytes.len());
    combined_bytes.extend_from_slice(&r_bytes);
    combined_bytes.extend_from_slice(&s_bytes);
    let combined_buf = device.buffer_from_bytes(&combined_bytes)?;
    let router_view = device.buffer_view(&combined_buf, 0, r_bytes.len())?;
    *router_gate = GpuLinearWeight::Bf16 {
        out_features: num_e,
        in_features: h,
        weight: router_view,
    };
    Ok(Some(combined_buf))
}

fn repack_gdn_to_mxu(
    device: &Device,
    enc: &Encoder<'_>,
    gdn: &mut GdnGpuWeights,
    retired: &mut Vec<GpuLinearWeight>,
) -> Result<(), GpuError> {
    let can_concat = match (
        as_q4g64_slices(&gdn.in_proj_qkv),
        as_q4g64_slices(&gdn.in_proj_z),
        as_q4g64_slices(&gdn.in_proj_b),
        as_q4g64_slices(&gdn.in_proj_a),
    ) {
        (
            Some((qkv_o, qkv_i, qkv_p, qkv_s, qkv_b)),
            Some((z_o, z_i, z_p, z_s, z_b)),
            Some((b_o, b_i, b_p, b_s, b_b)),
            Some((a_o, a_i, a_p, a_s, a_b)),
        ) if qkv_i == z_i
            && qkv_i == b_i
            && qkv_i == a_i
            && qkv_o.is_multiple_of(MXU_OUT_BLOCK)
            && z_o.is_multiple_of(MXU_OUT_BLOCK)
            && b_o.is_multiple_of(MXU_OUT_BLOCK) =>
        {
            Some(encode_repack_q4_slices_to_mxu(
                device,
                enc,
                qkv_i,
                &[
                    (qkv_o, qkv_p, qkv_s, qkv_b),
                    (z_o, z_p, z_s, z_b),
                    (b_o, b_p, b_s, b_b),
                    (a_o, a_p, a_s, a_b),
                ],
            )?)
        }
        _ => None,
    };
    if let Some(qzba) = can_concat {
        let qkv_o = gdn.in_proj_qkv.shape().0;
        let z_o = gdn.in_proj_z.shape().0;
        let b_o = gdn.in_proj_b.shape().0;
        let a_o = gdn.in_proj_a.shape().0;
        let qkv_view = GpuLinearWeight::MxuQ4(qzba.slice_out_rows(device, 0, qkv_o)?);
        let z_view = GpuLinearWeight::MxuQ4(qzba.slice_out_rows(device, qkv_o, z_o)?);
        let b_view = GpuLinearWeight::MxuQ4(qzba.slice_out_rows(device, qkv_o + z_o, b_o)?);
        let a_view = GpuLinearWeight::MxuQ4(qzba.slice_out_rows(device, qkv_o + z_o + b_o, a_o)?);
        retired.push(std::mem::replace(&mut gdn.in_proj_qkv, qkv_view));
        retired.push(std::mem::replace(&mut gdn.in_proj_z, z_view));
        retired.push(std::mem::replace(&mut gdn.in_proj_b, b_view));
        retired.push(std::mem::replace(&mut gdn.in_proj_a, a_view));
        gdn.qzba_mxu = Some(qzba);
    } else {
        repack_linear_to_mxu_in_place(device, enc, &mut gdn.in_proj_qkv, retired)?;
        repack_linear_to_mxu_in_place(device, enc, &mut gdn.in_proj_z, retired)?;
        repack_linear_to_mxu_in_place(device, enc, &mut gdn.in_proj_a, retired)?;
        repack_linear_to_mxu_in_place(device, enc, &mut gdn.in_proj_b, retired)?;
    }
    repack_linear_to_mxu_in_place(device, enc, &mut gdn.out_proj, retired)?;
    Ok(())
}

fn repack_qsa_to_mxu(
    device: &Device,
    enc: &Encoder<'_>,
    qsa: &mut QsaGpuWeights,
    retired: &mut Vec<GpuLinearWeight>,
) -> Result<(), GpuError> {
    let can_concat = match (
        as_q4g64_slices(&qsa.q_proj),
        as_q4g64_slices(&qsa.k_proj),
        as_q4g64_slices(&qsa.v_proj),
        as_q4g64_slices(&qsa.index_k_proj),
    ) {
        (
            Some((qo, qi, qp, qs, qb)),
            Some((ko, ki, kp, ks, kb)),
            Some((vo, vi, vp, vs, vb)),
            Some((io, ii, ip, is_b, ib)),
        ) if qi == ki
            && qi == vi
            && qi == ii
            && qo.is_multiple_of(MXU_OUT_BLOCK)
            && ko.is_multiple_of(MXU_OUT_BLOCK)
            && vo.is_multiple_of(MXU_OUT_BLOCK) =>
        {
            Some(encode_repack_q4_slices_to_mxu(
                device,
                enc,
                qi,
                &[
                    (qo, qp, qs, qb),
                    (ko, kp, ks, kb),
                    (vo, vp, vs, vb),
                    (io, ip, is_b, ib),
                ],
            )?)
        }
        _ => None,
    };
    if let Some(qkv_idx) = can_concat {
        let qo = qsa.q_proj.shape().0;
        let ko = qsa.k_proj.shape().0;
        let vo = qsa.v_proj.shape().0;
        let io = qsa.index_k_proj.shape().0;
        let q_view = GpuLinearWeight::MxuQ4(qkv_idx.slice_out_rows(device, 0, qo)?);
        let k_view = GpuLinearWeight::MxuQ4(qkv_idx.slice_out_rows(device, qo, ko)?);
        let v_view = GpuLinearWeight::MxuQ4(qkv_idx.slice_out_rows(device, qo + ko, vo)?);
        let ik_view = GpuLinearWeight::MxuQ4(qkv_idx.slice_out_rows(device, qo + ko + vo, io)?);
        retired.push(std::mem::replace(&mut qsa.q_proj, q_view));
        retired.push(std::mem::replace(&mut qsa.k_proj, k_view));
        retired.push(std::mem::replace(&mut qsa.v_proj, v_view));
        retired.push(std::mem::replace(&mut qsa.index_k_proj, ik_view));
        qsa.qkv_idx_mxu = Some(qkv_idx);
    } else {
        repack_linear_to_mxu_in_place(device, enc, &mut qsa.q_proj, retired)?;
        repack_linear_to_mxu_in_place(device, enc, &mut qsa.k_proj, retired)?;
        repack_linear_to_mxu_in_place(device, enc, &mut qsa.v_proj, retired)?;
        repack_linear_to_mxu_in_place(device, enc, &mut qsa.index_k_proj, retired)?;
    }
    repack_linear_to_mxu_in_place(device, enc, &mut qsa.index_q_proj, retired)?;
    repack_linear_to_mxu_in_place(device, enc, &mut qsa.o_proj, retired)?;
    Ok(())
}

fn repack_moe_shared_to_mxu(
    device: &Device,
    enc: &Encoder<'_>,
    moe: &mut MoeGpuWeights,
    retired: &mut Vec<GpuLinearWeight>,
) -> Result<(), GpuError> {
    repack_linear_to_mxu_in_place(device, enc, &mut moe.router_gate, retired)?;
    repack_linear_to_mxu_in_place(device, enc, &mut moe.shared_expert_gate, retired)?;
    if let (Some((go, gi, gp, gs, gb)), Some((uo, ui, up_p, up_s, up_b))) = (
        as_q4g64_slices(&moe.shared_gate_proj),
        as_q4g64_slices(&moe.shared_up_proj),
    ) {
        if gi == ui && go == uo && go.is_multiple_of(QUANT_GROUP_64) {
            moe.shared_gate_up_mxu = Some(encode_repack_q4_slices_to_mxu(
                device,
                enc,
                gi,
                &[(go, gp, gs, gb), (uo, up_p, up_s, up_b)],
            )?);
        }
    }
    if let Some((do_f, di_f, dp, ds, db)) = as_q4g64_slices(&moe.shared_down_proj) {
        if di_f.is_multiple_of(QUANT_GROUP_64) {
            moe.shared_down_mxu = Some(encode_repack_q4_slices_to_mxu(
                device,
                enc,
                di_f,
                &[(do_f, dp, ds, db)],
            )?);
        }
    }
    Ok(())
}

fn bf16_planar_m16_schedule_and_kernel(
    rows: usize,
    out_features: usize,
) -> (PlanarM16Schedule, &'static str) {
    let sched = if rows > 16 {
        if out_features > 2560 {
            PlanarM16Schedule::Sk4R32
        } else {
            PlanarM16Schedule::Sk8R32
        }
    } else if out_features > 2560 {
        PlanarM16Schedule::Sk4M16
    } else {
        PlanarM16Schedule::Sk8M16
    };
    let kernel = match (sched, rows <= 8) {
        (PlanarM16Schedule::Sk4M16, true) => BF16_PLANAR_MATMUL_TENSOR_F16A_SK4_R8_KERNEL,
        (PlanarM16Schedule::Sk4M16, false) => BF16_PLANAR_MATMUL_TENSOR_F16A_SK4_M16_KERNEL,
        (PlanarM16Schedule::Sk8M16, true) => BF16_PLANAR_MATMUL_TENSOR_F16A_SK8_R8_KERNEL,
        (PlanarM16Schedule::Sk8M16, false) => BF16_PLANAR_MATMUL_TENSOR_F16A_SK8_M16_KERNEL,
        (PlanarM16Schedule::Sk4R32, _) => BF16_PLANAR_MATMUL_TENSOR_F16A_SK4_R32_KERNEL,
        (PlanarM16Schedule::Sk8R32, _) => BF16_PLANAR_MATMUL_TENSOR_F16A_SK8_R32_KERNEL,
    };
    (sched, kernel)
}

fn encode_planar_w_a8_typed(
    enc: &Encoder<'_>,
    x: &W4A8Int8Act,
    planar: &PlanarAffineWeight,
    out: &Buffer,
    out_stride: usize,
    bf16_out: bool,
) -> Result<(), GpuError> {
    match planar {
        PlanarAffineWeight::Q6(w) => {
            let _ =
                encode_q6_planar_matmul_tensor_w6a8_typed(enc, x, w, out, out_stride, bf16_out)?;
        }
        PlanarAffineWeight::Q8(w) => {
            let _ =
                encode_q8_planar_matmul_tensor_w8a8_typed(enc, x, w, out, out_stride, bf16_out)?;
        }
        PlanarAffineWeight::Bf16(_) => {
            return Err(GpuError::Encode(
                "encode_planar_w_a8_typed only supports Q6/Q8 planar weights".into(),
            ));
        }
    }
    Ok(())
}

fn f32_slice_to_bf16_le_bytes(vals: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 2);
    for &v in vals {
        out.extend_from_slice(&f32_to_bf16_rne(v).to_le_bytes());
    }
    out
}

fn u32_slice_to_le_bytes(vals: &[u32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 4);
    for &v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

fn positions_to_le_bytes(positions: &[[i32; 3]]) -> Vec<u8> {
    let mut out = Vec::with_capacity(positions.len() * 12);
    for pos in positions {
        for &coord in pos {
            out.extend_from_slice(&(coord as u32).to_le_bytes());
        }
    }
    out
}

// ---------------------------------------------------------------------------
// Device-free unit tests (codec & kernel list contracts)
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn snapshot_codec_round_trip_and_negative_controls() {
        let mut ple = PleState::new(3, 4, 32, 15).unwrap();
        ple.token_context = vec![7, 9];
        ple.conv_state[0] = 1.25;
        ple.conv_state[15] = -0.5;

        let mut indexer = QsaIndexerState::new(32, 4).unwrap();
        indexer.raw_keys = vec![0.25; 4 * 32];
        indexer.positions = vec![[0, 0, 0], [1, 1, 1], [2, 2, 2], [3, 3, 3]];
        indexer.pooled_keys = vec![-0.75; 32];

        let snap = Qwen4SessionSnapshot {
            seq_len: 4,
            kv_format: KvFormat::Bf16,
            num_layers: 4,
            positions: indexer.positions.clone(),
            gdn_layers: vec![GdnSnapshotEntry {
                layer_idx: 0,
                conv_state: vec![0.5; 3 * 16],
                recurrent_state: vec![-0.25; 64],
            }],
            qsa_layers: vec![QsaSnapshotEntry {
                layer_idx: 3,
                k_bytes: vec![0xAA; 4 * 64],
                v_bytes: vec![0x55; 4 * 64],
                indexer: QsaIndexerSnapshotState::Fp32(indexer),
            }],
            ple_layers: vec![PleSnapshotEntry {
                layer_idx: 1,
                state: ple,
            }],
        };

        let bytes = snap.to_bytes();
        let decoded = Qwen4SessionSnapshot::from_bytes(&bytes).unwrap();
        assert_eq!(decoded, snap);
        assert!(snap.byte_size() > 0);

        // Negative control 1: corrupt magic.
        let mut bad_magic = bytes.clone();
        bad_magic[0] ^= 0xFF;
        assert!(Qwen4SessionSnapshot::from_bytes(&bad_magic).is_err());

        // Negative control 2: unsupported version.
        let mut bad_ver = bytes.clone();
        bad_ver[4..8].copy_from_slice(&99u32.to_le_bytes());
        assert!(Qwen4SessionSnapshot::from_bytes(&bad_ver).is_err());

        // Negative control 3: truncated payload.
        assert!(Qwen4SessionSnapshot::from_bytes(&bytes[..bytes.len() - 5]).is_err());

        // Negative control 4: trailing garbage bytes.
        let mut trailing = bytes.clone();
        trailing.push(0x42);
        assert!(Qwen4SessionSnapshot::from_bytes(&trailing).is_err());

        // BF16 QSA indexer snapshot (`Q4QB`) round-trips cleanly and halves indexer key bytes.
        let mut idx_bf16 = QsaIndexerBf16State::new(32, 4).unwrap();
        idx_bf16.raw_keys = vec![f32_to_bf16_rne(0.25); 4 * 32];
        idx_bf16.positions = snap.positions.clone();
        idx_bf16.pooled_keys = vec![f32_to_bf16_rne(-0.75); 32];
        let mut snap_bf16 = snap.clone();
        snap_bf16.qsa_layers[0].indexer = QsaIndexerSnapshotState::Bf16(idx_bf16);
        let bytes_bf16 = snap_bf16.to_bytes();
        assert!(
            bytes_bf16.len() < bytes.len(),
            "BF16 indexer snapshot ({}) must be strictly smaller than FP32 ({})",
            bytes_bf16.len(),
            bytes.len()
        );
        let decoded_bf16 = Qwen4SessionSnapshot::from_bytes(&bytes_bf16).unwrap();
        assert_eq!(decoded_bf16, snap_bf16);
        assert_eq!(
            decoded_bf16.qsa_layers[0].indexer.format(),
            QsaIndexerFormat::Bf16
        );

        // Chunked snapshot + standalone QsaKvChunk preserve `indexer_format` and reject unknown tags.
        let chunk = QsaKvChunk {
            token_count: 4,
            kv_format: KvFormat::Bf16,
            indexer_format: QsaIndexerFormat::Bf16,
            k_layers: vec![vec![0x11; 4 * 64]],
            v_layers: vec![vec![0x22; 4 * 64]],
            pooled_layers: vec![vec![0x33; 32 * 2]],
        };
        let chunk_bytes = chunk.to_bytes();
        assert_eq!(QsaKvChunk::from_bytes(&chunk_bytes).unwrap(), chunk);
        let mut bad_chunk_idx_fmt = chunk_bytes.clone();
        bad_chunk_idx_fmt[9] = 7;
        assert!(QsaKvChunk::from_bytes(&bad_chunk_idx_fmt).is_err());

        let chunked_snap = Qwen4ChunkedSnapshot {
            seq_len: 5,
            kv_format: KvFormat::Bf16,
            indexer_format: QsaIndexerFormat::Bf16,
            num_layers: 4,
            compress_ratio: 4,
            positions: vec![[0, 0, 0], [1, 1, 1], [2, 2, 2], [3, 3, 3], [4, 4, 4]],
            gdn_layers: snap.gdn_layers.clone(),
            ple_layers: snap.ple_layers.clone(),
            full_chunks: Vec::new(),
            tail_chunk: Some(chunk),
            qsa_tail_raw_keys: vec![vec![0.5; 32]],
        };
        let chunked_bytes = chunked_snap.to_bytes();
        assert_eq!(
            Qwen4ChunkedSnapshot::from_bytes(&chunked_bytes).unwrap(),
            chunked_snap
        );
        let mut bad_chunked_idx_fmt = chunked_bytes.clone();
        bad_chunked_idx_fmt[9] = 5;
        assert!(Qwen4ChunkedSnapshot::from_bytes(&bad_chunked_idx_fmt).is_err());
    }

    #[test]
    fn required_kernels_cover_hc_qsa_gdn_moe_and_vision() {
        let kernels = required_qwen4_kernels(HardwareTier::HalfMma, true, false);
        for expected in [
            "grouped_rmsnorm_f32",
            "hc_gated_mix_f32",
            "hc_inject_scale_add_f32",
            "dilated_conv1d_silu_add_f32",
            "block_indexer_topk_i32",
            "block_sparse_gqa_f32",
            "block_sparse_gqa_split_fp32",
            "block_sparse_gqa_split_bf16",
            "block_sparse_gqa_split_int8",
            "block_sparse_gqa_split_combine",
            "scalar_sigmoid_gate_add_f32",
            "conv1d_silu",
            "gdn_gates",
            "normalize_qk",
            "gdn_step",
            "mul_sigmoid",
            "split_qgate",
            "swiglu_mul",
            "q8_matmul_row_pair",
            "q8_matmul_row_triple",
            "q8_matmul_row_quad",
            "q8_matmul_skinny_pair",
            "q8_matmul_skinny_triple",
            "q8_matmul_skinny_quad",
            "bf16_matmul_splitk_partial",
            "bf16_matmul_splitk_reduce",
            "moe_route_topk_f32",
            "bf16_router_shared_gate_mma_f32",
            "state_codec_encode_f32_to_bf16",
            "state_codec_quantize_f32_to_i8_b32",
        ] {
            assert!(
                kernels.contains(&expected),
                "missing required kernel {expected}"
            );
        }

        let tensor_kernels = required_qwen4_kernels(HardwareTier::TensorOps, false, false);
        for expected in [
            "bf16_matmul_splitk_partial",
            "bf16_matmul_splitk_reduce",
            BF16_F16A_TENSOR_SK8_R8_KERNEL,
            BF16_F16A_TENSOR_SK8_N32_M16_KERNEL,
            Q6_MATMUL_GATE_UP_SWIGLU_SG_TENSOR_SK8_M16_TO_F16_KERNEL,
            Q8_MATMUL_GATE_UP_SWIGLU_SG_TENSOR_SK8_M16_TO_F16_KERNEL,
            "bf16_repack_planar_g64",
            BF16_PLANAR_MATMUL_TENSOR_F16A_SK8_R8_KERNEL,
            BF16_PLANAR_MATMUL_TENSOR_F16A_SK8_M16_KERNEL,
            BF16_PLANAR_MATMUL_TENSOR_F16A_SK8_R32_KERNEL,
            BF16_PLANAR_MATMUL_TENSOR_F16A_SK4_R8_KERNEL,
            BF16_PLANAR_MATMUL_TENSOR_F16A_SK4_M16_KERNEL,
            BF16_PLANAR_MATMUL_TENSOR_F16A_SK4_R32_KERNEL,
            "bf16_planar_sibling_matmul_tensor_f16a_sk4_r8",
            "bf16_planar_sibling_matmul_tensor_f16a_sk4_m16",
            "bf16_planar_sibling_matmul_tensor_f16a_sk4_r32",
            "bf16_planar_sibling_matmul_tensor_f16a_sk8_r8",
            BF16_PLANAR_GATE_UP_SWIGLU_GATED_TENSOR_F16A_SK8_M16_TO_F16_KERNEL,
            BF16_PLANAR_GATE_UP_SWIGLU_GATED_TENSOR_F16A_SK8_R32_TO_F16_KERNEL,
            "q8_matmul_sg_tensor_r32_sk8_part",
            "gdn_decode_deferred_f32_batched8_sg8",
            "gdn_decode_deferred_f32_batched8_sg16",
            "gdn_decode_tree_wy_deferred_f32_batched8_sg8",
            "gdn_decode_tree_wy_deferred_f32_batched8_sg16",
            "hc_up_gated_mix_planar_q8_r8",
            "q8_planar_hc_down_silu_inject_tensor_r8_sk8",
            "moe_gemm_split_gate_up_situ_q4_idx_tensor_sk4_r8",
            "moe_gemm_split_q4_chained_tensor_sk4_r8",
            "moe_gemm_w2_q4_tensor_bf16_sk4_r8",
        ] {
            assert!(
                tensor_kernels.contains(&expected),
                "missing TensorOps required kernel {expected}"
            );
        }
    }

    #[cfg(feature = "device-tests")]
    #[test]
    fn slice_linear_rows_falls_back_to_aligned_copy_on_unaligned_row_offset() {
        let device = Device::open(&[]).expect("open Metal device");

        // BF16: row_bytes = 4 * 2 = 8 bytes, so row_start = 1 is 8 mod 16 (unaligned).
        let bf16_bytes: Vec<u8> = (0u8..32u8).collect();
        let bf16_w = GpuLinearWeight::Bf16 {
            out_features: 4,
            in_features: 4,
            weight: device.buffer_from_bytes(&bf16_bytes).unwrap(),
        };
        let sliced_bf16 = slice_linear_rows(&device, &bf16_w, 1, 2).unwrap();
        match sliced_bf16 {
            GpuLinearWeight::Bf16 {
                out_features,
                in_features,
                weight,
            } => {
                assert_eq!((out_features, in_features), (2, 4));
                assert_eq!(weight.gpu_address() % WEIGHT_BUFFER_ALIGNMENT as u64, 0);
                assert_eq!(weight.read_range(0, 16).unwrap(), &bf16_bytes[8..24]);
            }
            other => panic!("expected Bf16, got {other:?}"),
        }

        // Q5G64: w_row_bytes = 10 * 4 = 40 (8 mod 16) and m_row_bytes = 1 * 2 = 2 (2 mod 4).
        let w_bytes: Vec<u8> = (0..3 * 40).map(|i| (i % 251) as u8).collect();
        let s_bytes: Vec<u8> = (0..3 * 2).map(|i| (i + 10) as u8).collect();
        let b_bytes: Vec<u8> = (0..3 * 2).map(|i| (i + 40) as u8).collect();
        let q5_w = GpuLinearWeight::AffineG64(GpuAffineWeight {
            bits: QuantBits::Q5,
            group_size: QUANT_GROUP_64,
            out_features: 3,
            in_features: 64,
            weight: device.buffer_from_bytes(&w_bytes).unwrap(),
            scales: device.buffer_from_bytes(&s_bytes).unwrap(),
            biases: device.buffer_from_bytes(&b_bytes).unwrap(),
            expanded_from_g128: false,
        });
        let sliced_q5 = slice_linear_rows(&device, &q5_w, 1, 2).unwrap();
        match sliced_q5 {
            GpuLinearWeight::AffineG64(aff) => {
                assert_eq!(aff.weight.gpu_address() % WEIGHT_BUFFER_ALIGNMENT as u64, 0);
                assert_eq!(aff.scales.gpu_address() % SCALE_BUFFER_ALIGNMENT as u64, 0);
                assert_eq!(aff.biases.gpu_address() % SCALE_BUFFER_ALIGNMENT as u64, 0);
                assert_eq!(aff.weight.read_range(0, 80).unwrap(), &w_bytes[40..120]);
                assert_eq!(aff.scales.read_range(0, 4).unwrap(), &s_bytes[2..6]);
                assert_eq!(aff.biases.read_range(0, 4).unwrap(), &b_bytes[2..6]);
            }
            other => panic!("expected AffineG64, got {other:?}"),
        }
    }

    #[cfg(feature = "device-tests")]
    #[test]
    fn paged_qsa_session_grows_past_65k_without_reallocation_and_recycles_across_lanes() {
        let mut kernels = vec![COPY_F32_KERNEL];
        kernels.extend_from_slice(STATE_CODEC_KERNELS);
        let device = Arc::new(Device::open(&kernels).expect("open Metal device"));
        let pool = PagedArenaPool::new(DEFAULT_PAGED_ARENA_PAGE_TOKENS, None)
            .expect("create paged arena pool");
        let max_context = 131_072usize;
        let compress_ratio = 4usize;
        let max_blocks = max_context.div_ceil(compress_ratio);
        let row_bytes = kv_row_bytes(KvFormat::Int8, 512).unwrap();
        let idx_hd = 64usize;
        let idx_row_bytes = idx_hd * size_of::<f32>();

        let make_session = |pool: &Arc<PagedArenaPool>| -> Qwen4Session {
            let gdn_state = GdnSessionState::new(&device, 3, 64, 64).unwrap();
            let mut ple_conv = device.buffer(2 * 16 * size_of::<f32>()).unwrap();
            ple_conv.zero();
            Qwen4Session {
                device: Arc::clone(&device),
                max_context,
                kv_lease: pool.acquire_lease(),
                kv_format: KvFormat::Int8,
                indexer_format: QsaIndexerFormat::Fp32,
                seq_len: 0,
                compress_ratio,
                positions: Vec::new(),
                positions_buf: PagedArenaBuffer::new(&device, max_context, 3 * size_of::<u32>())
                    .unwrap(),
                block_positions_buf: PagedArenaBuffer::new(
                    &device,
                    max_blocks,
                    3 * size_of::<u32>(),
                )
                .unwrap(),
                layers: vec![
                    LayerSessionState::Gdn(gdn_state),
                    LayerSessionState::Qsa(QsaSessionState {
                        k_cache: PagedArenaBuffer::new(&device, max_context, row_bytes).unwrap(),
                        v_cache: PagedArenaBuffer::new(&device, max_context, row_bytes).unwrap(),
                        kv_row_bytes: row_bytes,
                        indexer_format: QsaIndexerFormat::Fp32,
                        indexer_raw_keys: PagedArenaBuffer::new(
                            &device,
                            max_context,
                            idx_row_bytes,
                        )
                        .unwrap(),
                        indexer_pooled_keys: PagedArenaBuffer::new(
                            &device,
                            max_blocks,
                            idx_row_bytes,
                        )
                        .unwrap(),
                        indexer_head_dim: idx_hd,
                        indexer_compress_ratio: compress_ratio,
                        indexer_complete_blocks: 0,
                    }),
                ],
                ple_states: vec![
                    None,
                    Some(PleSessionState {
                        token_context: vec![1i64, 2i64],
                        conv_state: ple_conv,
                        conv_state_len: 2,
                        channels: 16,
                        eos_token_id: 0,
                        spec_backup: None,
                    }),
                ],
                spec_gdn_pending_rows: 0,
                spec_gdn_active: 0,
                spec_inflight_rows: 0,
                spec_step_positions: Vec::new(),
                tree_meta: None,
                pending_tree_compaction: None,
                resident_chunk_ids: Vec::new(),
                i8_gdn_restore_buf: None,
                pending_i8_gdn_restore: Vec::new(),
            }
        };

        let mut sess_a = make_session(&pool);
        let mut sess_b = make_session(&pool);

        #[cfg(target_os = "macos")]
        assert!(sess_a.qsa_buffers_demand_paged());
        assert_eq!(sess_a.committed_pages(), 0);
        assert_eq!(sess_a.committed_capacity_tokens(), 0);

        // Capture initial virtual GPU addresses of QSA KV buffers before any growth.
        let (k_addr_0, v_addr_0, pos_addr_0) = match &sess_a.layers[1] {
            LayerSessionState::Qsa(qsa) => (
                qsa.k_cache.buffer().gpu_address(),
                qsa.v_cache.buffer().gpu_address(),
                sess_a.positions_buf.buffer().gpu_address(),
            ),
            LayerSessionState::Gdn(_) => unreachable!(),
        };

        // Grow smoothly across 512 -> 65,536 -> 65,537 -> 131,072 without any
        // buffer reallocation or power-of-two doubling cliff!
        sess_a.ensure_capacity(512).unwrap();
        assert_eq!(sess_a.committed_pages(), 1);
        assert_eq!(sess_a.committed_capacity_tokens(), 1024);

        sess_a.ensure_capacity(65_536).unwrap();
        assert_eq!(sess_a.committed_pages(), 64);
        assert_eq!(sess_a.committed_capacity_tokens(), 65_536);

        // Crossing 65K must lease ONLY 1 additional page (+1024 tokens), NOT double to 131K!
        sess_a.ensure_capacity(65_537).unwrap();
        assert_eq!(sess_a.committed_pages(), 65);
        assert_eq!(sess_a.committed_capacity_tokens(), 66_560);

        sess_a.ensure_capacity(131_072).unwrap();
        assert_eq!(sess_a.committed_pages(), 128);
        assert_eq!(sess_a.committed_capacity_tokens(), 131_072);

        // Exceeding max_context must still return an error cleanly.
        assert!(sess_a.ensure_capacity(131_073).is_err());

        // Underlying GPU buffer addresses stayed 100% invariant across 0 -> 131K!
        match &sess_a.layers[1] {
            LayerSessionState::Qsa(qsa) => {
                assert_eq!(qsa.k_cache.buffer().gpu_address(), k_addr_0);
                assert_eq!(qsa.v_cache.buffer().gpu_address(), v_addr_0);
                assert_eq!(sess_a.positions_buf.buffer().gpu_address(), pos_addr_0);
            }
            LayerSessionState::Gdn(_) => unreachable!(),
        }

        // Write sentinel GDN + PLE states and verify GPU state capture matches
        // `snapshot_chunked` bit-for-bit inside one encoder.
        let gdn_conv_vals: Vec<f32> = (0..3 * 64).map(|i| (i as f32) * 0.25 - 4.0).collect();
        let gdn_rec_vals: Vec<f32> = (0..64).map(|i| (i as f32) * -0.5 + 3.0).collect();
        let ple_conv_vals: Vec<f32> = (0..2 * 16).map(|i| (i as f32) * 0.125 + 1.0).collect();
        if let LayerSessionState::Gdn(gdn) = &mut sess_a.layers[0] {
            gdn.write_conv_state_f32(&gdn_conv_vals).unwrap();
            gdn.recurrent_state.write_f32(&gdn_rec_vals).unwrap();
        }
        if let Some(ple) = sess_a.ple_states[1].as_mut() {
            ple.conv_state.write_f32(&ple_conv_vals).unwrap();
        }
        sess_a.seq_len = 8;
        sess_a.positions = (0..8).map(|i| [i, i, i]).collect();
        if let LayerSessionState::Qsa(qsa) = &mut sess_a.layers[1] {
            qsa.k_cache
                .write_range(0, &vec![0x5Au8; 8 * row_bytes])
                .unwrap();
            qsa.v_cache
                .write_range(0, &vec![0xA5u8; 8 * row_bytes])
                .unwrap();
            qsa.indexer_complete_blocks = 2;
        }

        let total_elems = gdn_conv_vals.len() + gdn_rec_vals.len() + ple_conv_vals.len();
        let gpu_cap = Qwen4GpuStateCapture {
            staging_buf: device.buffer(total_elems * size_of::<f32>()).unwrap(),
            total_elems,
            gdn_i8_buf: None,
            gdn_i8_total_bytes: 0,
            gdn_spans: vec![GdnCaptureSpan {
                layer_idx: 0,
                conv_elem_offset: 0,
                conv_elems: gdn_conv_vals.len(),
                rec_elem_offset: gdn_conv_vals.len(),
                rec_elems: gdn_rec_vals.len(),
                rec_i8_byte_offset: 0,
                rec_i8_bytes: 0,
                rec_i8_stride_bytes: 0,
            }],
            ple_spans: vec![PleCaptureSpan {
                layer_idx: 1,
                conv_elem_offset: gdn_conv_vals.len() + gdn_rec_vals.len(),
                conv_elems: ple_conv_vals.len(),
                conv_state_len: 2,
                channels: 16,
            }],
            qsa_staging_buf: None,
            qsa_plan: None,
        };
        let enc = device.encode().unwrap();
        sess_a.encode_gpu_state_capture(&enc, &gpu_cap).unwrap();
        enc.finish().unwrap();

        let ref_snap = sess_a.snapshot_chunked(&[], &[]).unwrap();
        let gpu_snap = sess_a
            .snapshot_chunked_from_gpu_capture(&gpu_cap, &[], &[])
            .unwrap();
        assert_eq!(gpu_snap, ref_snap);

        // Resetting lane A must release all 128 pages back to the pool and advise
        // OS VM pages reusable so lane B recycles them immediately.
        sess_a.reset();
        assert_eq!(sess_a.committed_pages(), 0);
        let st_after_reset = pool.stats();
        assert_eq!(st_after_reset.used_pages, 0);
        assert_eq!(st_after_reset.free_pages, 128);
        #[cfg(target_os = "macos")]
        assert!(st_after_reset.reclaimed_bytes > 0);

        sess_b.ensure_capacity(65_536).unwrap();
        let st_recycled = pool.stats();
        assert_eq!(st_recycled.used_pages, 64);
        assert_eq!(st_recycled.free_pages, 64);
        assert_eq!(st_recycled.recycled_allocations, 64);
        assert_eq!(st_recycled.total_minted_pages, 128);
    }

    #[cfg(feature = "device-tests")]
    #[test]
    fn gpu_int8_gdn_state_capture_and_restore_parity() {
        let mut kernels = vec![COPY_F32_KERNEL];
        kernels.extend_from_slice(STATE_CODEC_KERNELS);
        let device = Arc::new(Device::open(&kernels).expect("open Metal device"));
        let pool = PagedArenaPool::new(DEFAULT_PAGED_ARENA_PAGE_TOKENS, None)
            .expect("create paged arena pool");
        let max_context = 4_096usize;
        let compress_ratio = 4usize;
        let max_blocks = max_context.div_ceil(compress_ratio);
        let row_bytes = kv_row_bytes(KvFormat::Int8, 512).unwrap();
        let idx_hd = 64usize;

        for indexer_format in [QsaIndexerFormat::Fp32, QsaIndexerFormat::Bf16] {
            let idx_row_bytes = idx_hd * indexer_format.elem_bytes();
            let make_session = |fmt: QsaIndexerFormat| -> Qwen4Session {
                let row_bytes_idx = idx_hd * fmt.elem_bytes();
                let gdn_state = GdnSessionState::new(&device, 3, 64, 256).unwrap();
                let mut ple_conv = device.buffer(2 * 16 * size_of::<f32>()).unwrap();
                ple_conv.zero();
                Qwen4Session {
                    device: Arc::clone(&device),
                    max_context,
                    kv_lease: pool.acquire_lease(),
                    kv_format: KvFormat::Int8,
                    indexer_format: fmt,
                    seq_len: 0,
                    compress_ratio,
                    positions: Vec::new(),
                    positions_buf: PagedArenaBuffer::new(
                        &device,
                        max_context,
                        3 * size_of::<u32>(),
                    )
                    .unwrap(),
                    block_positions_buf: PagedArenaBuffer::new(
                        &device,
                        max_blocks,
                        3 * size_of::<u32>(),
                    )
                    .unwrap(),
                    layers: vec![
                        LayerSessionState::Gdn(gdn_state),
                        LayerSessionState::Qsa(QsaSessionState {
                            k_cache: PagedArenaBuffer::new(&device, max_context, row_bytes)
                                .unwrap(),
                            v_cache: PagedArenaBuffer::new(&device, max_context, row_bytes)
                                .unwrap(),
                            kv_row_bytes: row_bytes,
                            indexer_raw_keys: PagedArenaBuffer::new(
                                &device,
                                max_context,
                                row_bytes_idx,
                            )
                            .unwrap(),
                            indexer_pooled_keys: PagedArenaBuffer::new(
                                &device,
                                max_blocks,
                                row_bytes_idx,
                            )
                            .unwrap(),
                            indexer_head_dim: idx_hd,
                            indexer_compress_ratio: compress_ratio,
                            indexer_complete_blocks: 0,
                            indexer_format: fmt,
                        }),
                    ],
                    ple_states: vec![
                        None,
                        Some(PleSessionState {
                            token_context: vec![1i64, 2i64],
                            conv_state: ple_conv,
                            conv_state_len: 2,
                            channels: 16,
                            eos_token_id: 0,
                            spec_backup: None,
                        }),
                    ],
                    spec_gdn_pending_rows: 0,
                    spec_gdn_active: 0,
                    spec_inflight_rows: 0,
                    spec_step_positions: Vec::new(),
                    tree_meta: None,
                    pending_tree_compaction: None,
                    resident_chunk_ids: Vec::new(),
                    i8_gdn_restore_buf: None,
                    pending_i8_gdn_restore: Vec::new(),
                }
            };

            let mut sess_a = make_session(indexer_format);
            let mut sess_b = make_session(indexer_format);
            let other_fmt = match indexer_format {
                QsaIndexerFormat::Fp32 => QsaIndexerFormat::Bf16,
                QsaIndexerFormat::Bf16 => QsaIndexerFormat::Fp32,
            };
            let mut sess_mismatch = make_session(other_fmt);
            // Use `seq_len = 10` (`2` complete blocks + `2` tail rows) so both
            // `pooled_layers` and `qsa_tail_raw_keys` are exercised end-to-end.
            let seq_len = 10usize;
            sess_a.ensure_capacity(16).unwrap();

            let gdn_conv_vals: Vec<f32> = (0..3 * 64).map(|i| (i as f32) * 0.25 - 4.0).collect();
            let gdn_rec_vals: Vec<f32> =
                (0..256).map(|i| ((i as f32) * 0.13).sin() * 3.5).collect();
            let ple_conv_vals: Vec<f32> = (0..2 * 16).map(|i| (i as f32) * 0.125 + 1.0).collect();
            if let LayerSessionState::Gdn(gdn) = &mut sess_a.layers[0] {
                gdn.write_conv_state_f32(&gdn_conv_vals).unwrap();
                gdn.recurrent_state.write_f32(&gdn_rec_vals).unwrap();
            }
            if let Some(ple) = sess_a.ple_states[1].as_mut() {
                ple.conv_state.write_f32(&ple_conv_vals).unwrap();
            }
            sess_a.seq_len = seq_len;
            sess_a.positions = (0..seq_len as i32).map(|i| [i, i, i]).collect();
            if let LayerSessionState::Qsa(qsa) = &mut sess_a.layers[1] {
                qsa.k_cache
                    .write_range(0, &vec![0x5Au8; seq_len * row_bytes])
                    .unwrap();
                qsa.v_cache
                    .write_range(0, &vec![0xA5u8; seq_len * row_bytes])
                    .unwrap();
                let pooled_vals: Vec<f32> = (0..2 * idx_hd)
                    .map(|i| (i as f32) * 0.03125 - 1.0)
                    .collect();
                let tail_raw_vals: Vec<f32> =
                    (0..2 * idx_hd).map(|i| (i as f32) * 0.0625 + 0.5).collect();
                match indexer_format {
                    QsaIndexerFormat::Fp32 => {
                        qsa.indexer_pooled_keys
                            .write_range(0, &f32_to_le_bytes(&pooled_vals))
                            .unwrap();
                        qsa.indexer_raw_keys
                            .write_range(8 * idx_row_bytes, &f32_to_le_bytes(&tail_raw_vals))
                            .unwrap();
                    }
                    QsaIndexerFormat::Bf16 => {
                        let pooled_bf16: Vec<u16> =
                            pooled_vals.iter().map(|&v| f32_to_bf16_rne(v)).collect();
                        let tail_bf16: Vec<u16> =
                            tail_raw_vals.iter().map(|&v| f32_to_bf16_rne(v)).collect();
                        qsa.indexer_pooled_keys
                            .write_range(0, &u16_to_le_bytes(&pooled_bf16))
                            .unwrap();
                        qsa.indexer_raw_keys
                            .write_range(8 * idx_row_bytes, &u16_to_le_bytes(&tail_bf16))
                            .unwrap();
                    }
                }
                qsa.indexer_complete_blocks = seq_len / compress_ratio;
            }

            let ref_snap = sess_a.snapshot_chunked(&[], &[]).unwrap();
            assert_eq!(ref_snap.indexer_format, indexer_format);
            let i8_bytes = state_codec_i8_b32_layer_bytes(gdn_rec_vals.len());
            let i8_stride = i8_bytes.next_multiple_of(4);
            let conv_ple_elems = gdn_conv_vals.len() + ple_conv_vals.len();
            let mut gpu_cap_i8 = Qwen4GpuStateCapture {
                staging_buf: device.buffer(conv_ple_elems * size_of::<f32>()).unwrap(),
                total_elems: conv_ple_elems,
                gdn_i8_buf: Some(device.buffer(i8_stride.max(64)).unwrap()),
                gdn_i8_total_bytes: i8_stride,
                gdn_spans: vec![GdnCaptureSpan {
                    layer_idx: 0,
                    conv_elem_offset: 0,
                    conv_elems: gdn_conv_vals.len(),
                    rec_elem_offset: 0,
                    rec_elems: gdn_rec_vals.len(),
                    rec_i8_byte_offset: 0,
                    rec_i8_bytes: i8_bytes,
                    rec_i8_stride_bytes: i8_stride,
                }],
                ple_spans: vec![PleCaptureSpan {
                    layer_idx: 1,
                    conv_elem_offset: gdn_conv_vals.len(),
                    conv_elems: ple_conv_vals.len(),
                    conv_state_len: 2,
                    channels: 16,
                }],
                qsa_staging_buf: None,
                qsa_plan: None,
            };

            let enc = device.encode().unwrap();
            sess_a.encode_gpu_state_capture(&enc, &gpu_cap_i8).unwrap();
            enc.finish().unwrap();

            let (i8_snap, gdn_i8_entries) = sess_a
                .snapshot_chunked_i8_from_gpu_capture(&gpu_cap_i8, &[], &[])
                .unwrap();
            assert!(i8_snap.gdn_layers.is_empty());
            assert_eq!(i8_snap.indexer_format, indexer_format);
            assert_eq!(gdn_i8_entries.len(), 1);
            assert_eq!(gdn_i8_entries[0].recurrent_i8_b32.len(), i8_bytes);

            // Negative control: mismatched `indexer_format` must be rejected.
            assert!(
                sess_mismatch
                    .restore_chunked_i8_gdn(&i8_snap, &gdn_i8_entries, Some(&mut gpu_cap_i8))
                    .is_err(),
                "restore_chunked_i8_gdn must reject mismatched indexer_format"
            );

            sess_b
                .restore_chunked_i8_gdn(&i8_snap, &gdn_i8_entries, Some(&mut gpu_cap_i8))
                .unwrap();
            let restored_snap = sess_b.snapshot_chunked(&[], &[]).unwrap();
            assert_eq!(restored_snap.seq_len, ref_snap.seq_len);
            assert_eq!(restored_snap.indexer_format, indexer_format);
            assert_eq!(restored_snap.tail_chunk, ref_snap.tail_chunk);
            assert_eq!(restored_snap.qsa_tail_raw_keys, ref_snap.qsa_tail_raw_keys);
            assert_eq!(restored_snap.gdn_layers[0].conv_state, gdn_conv_vals);
            assert_eq!(restored_snap.ple_layers, ref_snap.ple_layers);
            // Block-32 INT8 quantization tolerance for max amplitude 3.5: step ~ 3.5 / 127 = 0.0276.
            let max_err = restored_snap.gdn_layers[0]
                .recurrent_state
                .iter()
                .zip(gdn_rec_vals.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                max_err < 0.05,
                "GPU INT8 GDN capture+restore ({indexer_format}) max abs error {max_err} exceeded tolerance 0.05"
            );
        }
    }

    #[test]
    fn qsa_cache_scratch_decouples_kv_growth_from_main_token_scratch() {
        let device = Device::open(&[]).expect("open Metal device");
        let cfg_json = r#"{
            "architectures": ["Qwen4MoeForConditionalGeneration"],
            "model_type": "qwen4_moe",
            "text_config": {
                "model_type": "qwen4_moe_text",
                "hidden_size": 32,
                "num_hidden_layers": 4,
                "num_attention_heads": 4,
                "num_key_value_heads": 2,
                "head_dim": 16,
                "vocab_size": 64,
                "max_position_embeddings": 256,
                "rms_norm_eps": 1e-6,
                "full_attention_interval": 4,
                "layer_types": ["linear_attention", "linear_attention", "linear_attention", "full_attention"],
                "linear_num_key_heads": 2,
                "linear_num_value_heads": 4,
                "linear_key_head_dim": 16,
                "linear_value_head_dim": 16,
                "linear_conv_kernel_dim": 4,
                "indexer_n_heads": 2,
                "indexer_kv_heads": 1,
                "indexer_head_dim": 16,
                "indexer_budget": 8,
                "indexer_compress_ratio": 4,
                "num_experts": 8,
                "num_experts_per_tok": 2,
                "moe_intermediate_size": 24,
                "shared_expert_intermediate_size": 24,
                "norm_topk_prob": true,
                "hc_count": 4,
                "hc_lowrank": 16,
                "ple_layer_ids": [2],
                "ple_embed_dim": 32,
                "ple_conv_kernel_size": 4,
                "ngram_size": 3,
                "heads_per_ngram": 2,
                "ngram_vocab_size_base": 11,
                "make_ngram_vocab_size_divisible_by": 4,
                "split_ngram_parts": 2,
                "seed": 42,
                "output_gate_type": "sigmoid",
                "eos_token_id": [15],
                "rope_parameters": {
                    "rope_theta": 10000000.0,
                    "partial_rotary_factor": 0.5,
                    "mrope_section": [2, 1, 1],
                    "mrope_interleaved": true
                }
            }
        }"#;
        let cfg = Qwen4Config::from_json_str(cfg_json).unwrap().text;
        let mut scratch = Qwen4GpuScratch::allocate(&device, &cfg, 64, 2_048, 16, false)
            .expect("allocate initial scratch");
        let main_embed_addr = scratch.embed_out.gpu_address();
        let main_moe_addr = scratch.router_logits.gpu_address();
        let orig_scores_len = scratch.qsa_cache.qsa_scores.len();

        // Grow QSA KV cache capacity across 2K -> 4K -> 8K -> 16K -> 32K -> 64K
        // strictly inside `QsaCacheScratch`: main token/HC/MoE/GDN buffers must
        // keep their exact GPU addresses with zero reallocation.
        for target_kv in [4_096usize, 8_192, 16_384, 32_768, 65_536] {
            scratch.qsa_cache =
                QsaCacheScratch::allocate(&device, &cfg, scratch.max_tokens, target_kv)
                    .expect("grow QSA cache scratch");
            assert_eq!(scratch.qsa_cache.max_qsa_cache_tokens, target_kv);
            assert_eq!(scratch.embed_out.gpu_address(), main_embed_addr);
            assert_eq!(scratch.router_logits.gpu_address(), main_moe_addr);
        }
        assert!(scratch.qsa_cache.qsa_scores.len() > orig_scores_len);
    }

    #[cfg(feature = "device-tests")]
    #[test]
    fn gpu_state_capture_qsa_materialize_is_bit_exact_and_decoupled_from_session_reset() {
        let mut kernels = vec![COPY_F32_KERNEL, COPY_BF16_VEC4_KERNEL];
        kernels.extend_from_slice(STATE_CODEC_KERNELS);
        let device = Arc::new(Device::open(&kernels).expect("open Metal device"));
        let pool = PagedArenaPool::new(DEFAULT_PAGED_ARENA_PAGE_TOKENS, None)
            .expect("create paged arena pool");
        let max_context = 4_096usize;
        let compress_ratio = 4usize;
        let max_blocks = max_context.div_ceil(compress_ratio);
        let idx_hd = 16usize;

        for (kv_format, indexer_format) in [
            (KvFormat::Bf16, QsaIndexerFormat::Bf16),
            (KvFormat::Int8, QsaIndexerFormat::Fp32),
        ] {
            let row_bytes = kv_row_bytes(kv_format, 64).unwrap();
            let idx_row_bytes = idx_hd * indexer_format.elem_bytes();

            let mut gdn_state = GdnSessionState::new(&device, 3, 32, 256).unwrap();
            let mut ple_conv = device.buffer(2 * 16 * size_of::<f32>()).unwrap();
            let gdn_conv_vals: Vec<f32> = (0..3 * 32).map(|i| (i as f32) * 0.125 - 2.0).collect();
            let gdn_rec_vals: Vec<f32> =
                (0..256).map(|i| ((i % 29) as f32 - 14.0) * 0.25).collect();
            let ple_conv_vals: Vec<f32> = (0..2 * 16).map(|i| (i as f32) * -0.5 + 3.0).collect();
            gdn_state.write_conv_state_f32(&gdn_conv_vals).unwrap();
            gdn_state.recurrent_state.write_f32(&gdn_rec_vals).unwrap();
            ple_conv
                .write_range(
                    0,
                    &ple_conv_vals
                        .iter()
                        .flat_map(|v| v.to_le_bytes())
                        .collect::<Vec<_>>(),
                )
                .unwrap();

            let mut sess = Qwen4Session {
                device: Arc::clone(&device),
                max_context,
                kv_lease: pool.acquire_lease(),
                kv_format,
                indexer_format,
                seq_len: 0,
                compress_ratio,
                positions: Vec::new(),
                positions_buf: PagedArenaBuffer::new(&device, max_context, 3 * size_of::<u32>())
                    .unwrap(),
                block_positions_buf: PagedArenaBuffer::new(
                    &device,
                    max_blocks,
                    3 * size_of::<u32>(),
                )
                .unwrap(),
                layers: vec![
                    LayerSessionState::Gdn(gdn_state),
                    LayerSessionState::Qsa(QsaSessionState {
                        k_cache: PagedArenaBuffer::new(&device, max_context, row_bytes).unwrap(),
                        v_cache: PagedArenaBuffer::new(&device, max_context, row_bytes).unwrap(),
                        kv_row_bytes: row_bytes,
                        indexer_format,
                        indexer_raw_keys: PagedArenaBuffer::new(
                            &device,
                            max_context,
                            idx_row_bytes,
                        )
                        .unwrap(),
                        indexer_pooled_keys: PagedArenaBuffer::new(
                            &device,
                            max_blocks,
                            idx_row_bytes,
                        )
                        .unwrap(),
                        indexer_head_dim: idx_hd,
                        indexer_compress_ratio: compress_ratio,
                        indexer_complete_blocks: 0,
                    }),
                ],
                ple_states: vec![
                    None,
                    Some(PleSessionState {
                        token_context: vec![11, 22, 33],
                        conv_state: ple_conv,
                        conv_state_len: 2,
                        channels: 16,
                        eos_token_id: 0,
                        spec_backup: None,
                    }),
                ],
                spec_gdn_pending_rows: 0,
                spec_gdn_active: 0,
                spec_inflight_rows: 0,
                spec_step_positions: Vec::new(),
                tree_meta: None,
                pending_tree_compaction: None,
                resident_chunk_ids: Vec::new(),
                i8_gdn_restore_buf: None,
                pending_i8_gdn_restore: Vec::new(),
            };

            // Populate 1 full chunk (1024 tokens) + 19 tail tokens (4 complete blocks + 3 raw tail rows).
            let seq_len = QWEN4_KV_CHUNK_TOKENS + 19;
            sess.ensure_capacity(seq_len).unwrap();
            sess.seq_len = seq_len;
            sess.positions = (0..seq_len as i32).map(|i| [i, i, i]).collect();
            if let LayerSessionState::Qsa(qsa) = &mut sess.layers[1] {
                let k_bytes: Vec<u8> = (0..seq_len * row_bytes)
                    .map(|i| ((i * 37 + 13) & 0xff) as u8)
                    .collect();
                let v_bytes: Vec<u8> = (0..seq_len * row_bytes)
                    .map(|i| ((i * 53 + 7) & 0xff) as u8)
                    .collect();
                let pooled_blks = seq_len / compress_ratio;
                let pooled_bytes: Vec<u8> = (0..pooled_blks * idx_row_bytes)
                    .map(|i| ((i * 29 + 5) & 0xff) as u8)
                    .collect();
                let raw_bytes: Vec<u8> = (0..seq_len * idx_row_bytes)
                    .map(|i| ((i * 19 + 3) & 0xff) as u8)
                    .collect();
                qsa.k_cache.write_range(0, &k_bytes).unwrap();
                qsa.v_cache.write_range(0, &v_bytes).unwrap();
                qsa.indexer_pooled_keys
                    .write_range(0, &pooled_bytes)
                    .unwrap();
                qsa.indexer_raw_keys.write_range(0, &raw_bytes).unwrap();
                qsa.indexer_complete_blocks = pooled_blks;
            }

            let tokens: Vec<u32> = (0..seq_len as u32).map(|i| (i % 100) + 1).collect();
            let chunk_ids = compute_chunk_prefix_ids(0x1234_5678, &tokens);
            assert_eq!(chunk_ids.len(), 1);

            let i8_bytes = state_codec_i8_b32_layer_bytes(256);
            let i8_stride = i8_bytes.next_multiple_of(4);
            let total_elems = gdn_conv_vals.len() + ple_conv_vals.len();
            let mut gpu_cap = Qwen4GpuStateCapture {
                staging_buf: device.buffer(total_elems * size_of::<f32>()).unwrap(),
                total_elems,
                gdn_i8_buf: Some(device.buffer(i8_stride).unwrap()),
                gdn_i8_total_bytes: i8_stride,
                gdn_spans: vec![GdnCaptureSpan {
                    layer_idx: 0,
                    conv_elem_offset: 0,
                    conv_elems: gdn_conv_vals.len(),
                    rec_elem_offset: 0,
                    rec_elems: gdn_rec_vals.len(),
                    rec_i8_byte_offset: 0,
                    rec_i8_bytes: i8_bytes,
                    rec_i8_stride_bytes: i8_stride,
                }],
                ple_spans: vec![PleCaptureSpan {
                    layer_idx: 1,
                    conv_elem_offset: gdn_conv_vals.len(),
                    conv_elems: ple_conv_vals.len(),
                    conv_state_len: 2,
                    channels: 16,
                }],
                qsa_staging_buf: None,
                qsa_plan: None,
            };

            // 1. Full capture from start_tok = 0 (captures chunk 0 + tail + raw tail).
            gpu_cap
                .prepare_qsa_capture(&device, &sess, 0, seq_len)
                .unwrap();
            let enc = device.encode().unwrap();
            sess.encode_gpu_state_capture(&enc, &gpu_cap).unwrap();
            enc.finish().unwrap();

            let (ref_snap, ref_i8) = sess
                .snapshot_chunked_i8_from_gpu_capture(&gpu_cap, &chunk_ids, &[])
                .unwrap();
            let meta_full = sess
                .capture_gpu_host_meta(chunk_ids.clone(), Vec::new())
                .unwrap();
            let (mat_snap, mat_i8) = gpu_cap.materialize_chunked(&meta_full).unwrap();
            assert_eq!(mat_snap, ref_snap);
            assert_eq!(mat_i8.as_deref(), Some(ref_i8.as_slice()));

            // 2. Delta capture from start_tok = 1024 reusing chunk 0 via `existing_full`,
            //    followed by immediate `sess.reset()` BEFORE `materialize_chunked`!
            gpu_cap
                .prepare_qsa_capture(&device, &sess, QWEN4_KV_CHUNK_TOKENS, seq_len)
                .unwrap();
            let enc2 = device.encode().unwrap();
            sess.encode_gpu_state_capture(&enc2, &gpu_cap).unwrap();
            enc2.finish().unwrap();
            let meta_delta = sess
                .capture_gpu_host_meta(chunk_ids.clone(), ref_snap.full_chunks.clone())
                .unwrap();

            // Destroy and zero all live session buffers immediately after GPU capture.
            sess.reset();

            let (delta_snap, delta_i8) = gpu_cap.materialize_chunked(&meta_delta).unwrap();
            assert_eq!(delta_snap, ref_snap);
            assert_eq!(delta_i8.as_deref(), Some(ref_i8.as_slice()));
        }
    }

    #[cfg(feature = "device-tests")]
    #[test]
    fn router_and_shared_gate_bf16_fuses_q4_q5_q6_q8_and_matches_fp64_reference() {
        // Reference: independent FP64 CPU affine dequantization `q * scale + bias`
        // rounded to BF16 (tolerance: exact BF16 bit match, max_abs_err <= 1e-6 vs
        // BF16-rounded FP64 reference).
        const TOLERANCE_ABS: f64 = 1e-6;
        let device = Device::open(&[]).expect("open Metal device");
        let num_experts = 8usize;
        let h = 128usize;

        let router_vals: Vec<f32> = (0..num_experts * h)
            .map(|i| ((i as f32) * 0.013).sin() * 0.5)
            .collect();
        let router_bf16_bytes = f32_slice_to_bf16_le_bytes(&router_vals);

        for bits in [QuantBits::Q4, QuantBits::Q5, QuantBits::Q6, QuantBits::Q8] {
            for group_size in [32usize, 64, 128] {
                let b = bits.bits() as usize;
                let q_max = (1u32 << b) - 1;
                let groups = h / group_size;
                let words_per_row = bits.packed_words(h);

                let mut packed_words = vec![0u32; words_per_row];
                let mut scales_bytes = Vec::with_capacity(groups * 2);
                let mut biases_bytes = Vec::with_capacity(groups * 2);
                let mut ref_bf16_bits = Vec::with_capacity(h);

                for g in 0..groups {
                    let s_bf16 = f32_to_bf16_rne(0.03125 + (g as f32) * 0.0175);
                    let b_bf16 = f32_to_bf16_rne(-0.75 + (g as f32) * 0.21);
                    scales_bytes.extend_from_slice(&s_bf16.to_le_bytes());
                    biases_bytes.extend_from_slice(&b_bf16.to_le_bytes());
                    let scale_f64 = f64::from(bf16_to_f32(s_bf16));
                    let bias_f64 = f64::from(bf16_to_f32(b_bf16));

                    for i in 0..group_size {
                        let col = g * group_size + i;
                        let q = (col as u32 * 7 + g as u32 * 3 + b as u32) % (q_max + 1);
                        let bit_pos = col * b;
                        let word_idx = bit_pos >> 5;
                        let bit_off = bit_pos & 31;
                        packed_words[word_idx] |= q << bit_off;
                        if bit_off + b > 32 {
                            packed_words[word_idx + 1] |= q >> (32 - bit_off);
                        }
                        let ref_f64 = f64::from(q) * scale_f64 + bias_f64;
                        ref_bf16_bits.push(f32_to_bf16_rne(ref_f64 as f32));
                    }
                }

                let packed_bytes = u32_slice_to_le_bytes(&packed_words);
                let mut router_gate = GpuLinearWeight::Bf16 {
                    out_features: num_experts,
                    in_features: h,
                    weight: device.buffer_from_bytes(&router_bf16_bytes).unwrap(),
                };
                let shared_gate = GpuLinearWeight::AffineG64(GpuAffineWeight {
                    bits,
                    group_size,
                    out_features: 1,
                    in_features: h,
                    weight: device.buffer_from_bytes(&packed_bytes).unwrap(),
                    scales: device.buffer_from_bytes(&scales_bytes).unwrap(),
                    biases: device.buffer_from_bytes(&biases_bytes).unwrap(),
                    expanded_from_g128: false,
                });

                let combined =
                    try_build_router_and_shared_gate_bf16(&device, &mut router_gate, &shared_gate)
                        .expect("try_build_router_and_shared_gate_bf16 should succeed")
                        .unwrap_or_else(|| {
                            panic!(
                                "expected fused router+shared buffer for bits={bits:?} group_size={group_size}"
                            )
                        });

                let expected_total_bytes = (num_experts + 1) * h * size_of::<u16>();
                let got_all = combined.read_range(0, expected_total_bytes).unwrap();
                assert_eq!(
                    &got_all[..router_bf16_bytes.len()],
                    router_bf16_bytes.as_slice(),
                    "router rows must remain bit-exact for bits={bits:?} group_size={group_size}"
                );
                let got_shared = &got_all[router_bf16_bytes.len()..];
                for col in 0..h {
                    let got_bits =
                        u16::from_le_bytes([got_shared[2 * col], got_shared[2 * col + 1]]);
                    let exp_bits = ref_bf16_bits[col];
                    let err =
                        (f64::from(bf16_to_f32(got_bits)) - f64::from(bf16_to_f32(exp_bits))).abs();
                    assert!(
                        got_bits == exp_bits && err <= TOLERANCE_ABS,
                        "mismatch at bits={bits:?} group_size={group_size} col={col}: got=0x{got_bits:04x} exp=0x{exp_bits:04x} err={err}"
                    );
                }

                // Router gate handle was rebound to a view of the combined buffer.
                match &router_gate {
                    GpuLinearWeight::Bf16 {
                        out_features,
                        in_features,
                        weight,
                    } => {
                        assert_eq!((*out_features, *in_features), (num_experts, h));
                        assert_eq!(
                            weight.read_range(0, router_bf16_bytes.len()).unwrap(),
                            router_bf16_bytes
                        );
                    }
                    other => panic!("expected Bf16 router_gate view, got {other:?}"),
                }
            }
        }

        // Negative controls: unsupported layouts must fail open to Ok(None) without panicking.
        let make_router = || GpuLinearWeight::Bf16 {
            out_features: num_experts,
            in_features: h,
            weight: device.buffer_from_bytes(&router_bf16_bytes).unwrap(),
        };
        for (label, bad_group_size, bad_out, bad_in, trunc_weight) in [
            ("zero_group_size", 0usize, 1usize, h, false),
            ("indivisible_group_size", 48, 1, h, false),
            ("multi_row_shared_gate", 64, 2, h, false),
            ("mismatched_in_features", 64, 1, h - 64, false),
            ("truncated_weight_buffer", 64, 1, h, true),
        ] {
            let mut router_gate = make_router();
            let w_len = if trunc_weight {
                4
            } else {
                QuantBits::Q5.packed_words(bad_in) * size_of::<u32>() * bad_out
            };
            let groups = bad_in.checked_div(bad_group_size).unwrap_or(1).max(1);
            let bad_shared = GpuLinearWeight::AffineG64(GpuAffineWeight {
                bits: QuantBits::Q5,
                group_size: bad_group_size,
                out_features: bad_out,
                in_features: bad_in,
                weight: device.buffer(w_len.max(4)).unwrap(),
                scales: device.buffer(groups * bad_out * size_of::<u16>()).unwrap(),
                biases: device.buffer(groups * bad_out * size_of::<u16>()).unwrap(),
                expanded_from_g128: false,
            });
            let res = try_build_router_and_shared_gate_bf16(&device, &mut router_gate, &bad_shared)
                .unwrap_or_else(|err| panic!("{label}: expected Ok(None), got Err({err})"));
            assert!(
                res.is_none(),
                "{label}: expected Ok(None) for unsupported layout"
            );
        }
    }

    #[test]
    fn qsa_linear_anc_masks_and_in_graph_i8_gdn_restore_match_sync_bit_for_bit() {
        let device = Arc::new(
            Device::open(&required_qwen4_kernels(
                HardwareTier::BaselineMma,
                false,
                false,
            ))
            .expect("open Metal device for qwen4 model test"),
        );
        let cfg_json = r#"{
            "architectures": ["Qwen4MoeForConditionalGeneration"],
            "model_type": "qwen4_moe",
            "text_config": {
                "model_type": "qwen4_moe_text",
                "hidden_size": 128,
                "num_hidden_layers": 2,
                "num_attention_heads": 2,
                "num_key_value_heads": 2,
                "head_dim": 64,
                "vocab_size": 64,
                "max_position_embeddings": 256,
                "rms_norm_eps": 1e-6,
                "full_attention_interval": 2,
                "layer_types": ["linear_attention", "full_attention"],
                "linear_num_key_heads": 2,
                "linear_num_value_heads": 2,
                "linear_key_head_dim": 32,
                "linear_value_head_dim": 32,
                "linear_conv_kernel_dim": 4,
                "indexer_n_heads": 2,
                "indexer_kv_heads": 1,
                "indexer_head_dim": 32,
                "indexer_budget": 16,
                "indexer_compress_ratio": 4,
                "num_experts": 4,
                "num_experts_per_tok": 2,
                "moe_intermediate_size": 64,
                "shared_expert_intermediate_size": 64,
                "norm_topk_prob": true,
                "hc_count": 4,
                "hc_lowrank": 16,
                "ple_layer_ids": [],
                "ple_embed_dim": 32,
                "ple_conv_kernel_size": 4,
                "ngram_size": 3,
                "heads_per_ngram": 2,
                "ngram_vocab_size_base": 11,
                "make_ngram_vocab_size_divisible_by": 4,
                "split_ngram_parts": 2,
                "seed": 42,
                "output_gate_type": "sigmoid",
                "eos_token_id": [15],
                "rope_parameters": {
                    "rope_theta": 10000000.0,
                    "partial_rotary_factor": 0.5,
                    "mrope_section": [8, 4, 4],
                    "mrope_interleaved": true
                }
            }
        }"#;
        let cfg = Qwen4Config::from_json_str(cfg_json).unwrap().text;

        // 1. Verify pre-populated static 16-word causal-chain ancestor mask `[0x1, 0x3, ..., 0xFFFF]`.
        let scratch = Qwen4GpuScratch::allocate(&device, &cfg, 16, 64, 4, false)
            .expect("allocate Qwen4GpuScratch");
        let raw = scratch
            .qsa_linear_anc_masks
            .read_range(0, 16 * size_of::<u32>())
            .expect("read qsa_linear_anc_masks");
        for r in 0..16usize {
            let word = u32::from_le_bytes(raw[r * 4..(r + 1) * 4].try_into().unwrap());
            assert_eq!(
                word,
                (1u32 << (r + 1)) - 1,
                "linear causal ancestor mask mismatch at row {r}"
            );
        }

        // 2. Verify zero-clone `stage_chunked_i8_gdn_restore` defers GPU dequantize
        //    and produces exact bit-identical GDN recurrent state to synchronous restore.
        let max_context = 64usize;
        let kv_dim = cfg.num_key_value_heads * cfg.head_dim;
        let row_bytes = kv_dim * size_of::<u16>();
        let compress_ratio = cfg.indexer_compress_ratio;
        let max_blocks = max_context.div_ceil(compress_ratio);
        let idx_hd = cfg.indexer_head_dim;
        let idx_row_bytes = idx_hd * size_of::<u16>();
        let rec_elems = 256usize;
        let pool = PagedArenaPool::new(32, Some(64)).unwrap();
        let make_session = || -> Qwen4Session {
            let gdn_state = GdnSessionState::new(&device, 3, 32, rec_elems).unwrap();
            Qwen4Session {
                device: Arc::clone(&device),
                max_context,
                kv_lease: pool.acquire_lease(),
                kv_format: KvFormat::Bf16,
                indexer_format: QsaIndexerFormat::Bf16,
                seq_len: 0,
                compress_ratio,
                positions: Vec::new(),
                positions_buf: PagedArenaBuffer::new(&device, max_context, 3 * size_of::<u32>())
                    .unwrap(),
                block_positions_buf: PagedArenaBuffer::new(
                    &device,
                    max_blocks,
                    3 * size_of::<u32>(),
                )
                .unwrap(),
                layers: vec![
                    LayerSessionState::Gdn(gdn_state),
                    LayerSessionState::Qsa(QsaSessionState {
                        k_cache: PagedArenaBuffer::new(&device, max_context, row_bytes).unwrap(),
                        v_cache: PagedArenaBuffer::new(&device, max_context, row_bytes).unwrap(),
                        kv_row_bytes: row_bytes,
                        indexer_format: QsaIndexerFormat::Bf16,
                        indexer_raw_keys: PagedArenaBuffer::new(
                            &device,
                            max_context,
                            idx_row_bytes,
                        )
                        .unwrap(),
                        indexer_pooled_keys: PagedArenaBuffer::new(
                            &device,
                            max_blocks,
                            idx_row_bytes,
                        )
                        .unwrap(),
                        indexer_head_dim: idx_hd,
                        indexer_compress_ratio: compress_ratio,
                        indexer_complete_blocks: 0,
                    }),
                ],
                ple_states: vec![None, None],
                spec_gdn_pending_rows: 0,
                spec_gdn_active: 0,
                spec_inflight_rows: 0,
                spec_step_positions: Vec::new(),
                tree_meta: None,
                pending_tree_compaction: None,
                resident_chunk_ids: Vec::new(),
                i8_gdn_restore_buf: None,
                pending_i8_gdn_restore: Vec::new(),
            }
        };

        let mut src = make_session();
        let seq_len = 9usize;
        src.ensure_capacity(seq_len).unwrap();
        src.seq_len = seq_len;
        src.positions = (0..seq_len as i32).map(|i| [i, i, i]).collect();
        let rec_vals: Vec<f32> = (0..rec_elems)
            .map(|i| ((i as f32 * 0.137).sin()) * 2.5)
            .collect();
        let conv_vals: Vec<f32> = (0..96).map(|i| (i as f32) * 0.05 - 1.2).collect();
        if let LayerSessionState::Gdn(gdn) = &mut src.layers[0] {
            gdn.recurrent_state.write_f32(&rec_vals).unwrap();
            gdn.write_conv_state_f32(&conv_vals).unwrap();
        }
        let i8_bytes = state_codec_i8_b32_layer_bytes(rec_elems);
        let i8_buf = device.buffer(i8_bytes.next_multiple_of(4)).unwrap();
        if let LayerSessionState::Gdn(gdn) = &src.layers[0] {
            let enc = device.encode().unwrap();
            encode_state_codec_quantize_i8_b32(
                &enc,
                StateCodecShape {
                    layers: 1,
                    elements_per_layer: rec_elems,
                    state_layer_bytes: rec_elems * size_of::<f32>(),
                    encoded_layer_bytes: i8_bytes.next_multiple_of(4),
                },
                &gdn.recurrent_state,
                0,
                &i8_buf,
                0,
            )
            .unwrap();
            enc.finish().unwrap();
        }
        let encoded = i8_buf.read_range(0, i8_bytes).unwrap();
        let snap = src.snapshot_chunked(&[], &[]).unwrap();
        let gdn_entry = GdnInt8SnapshotEntry {
            layer_idx: 0,
            conv_state: conv_vals.clone(),
            recurrent_elems: rec_elems,
            recurrent_i8_b32: encoded.clone(),
        };

        let mut sess_sync = make_session();
        sess_sync
            .restore_chunked_i8_gdn(&snap, &[gdn_entry], None)
            .unwrap();
        assert!(!sess_sync.has_pending_i8_gdn_restore());

        let mut sess_staged = make_session();
        let borrowed = [GdnInt8RestoreSlice {
            layer_idx: 0,
            conv_state: &conv_vals,
            recurrent_elems: rec_elems,
            recurrent_i8_b32: &encoded,
        }];
        sess_staged
            .stage_chunked_i8_gdn_restore(&snap, &borrowed)
            .unwrap();
        assert!(
            sess_staged.has_pending_i8_gdn_restore(),
            "stage_chunked_i8_gdn_restore must defer dequantize until first forward Encoder"
        );
        let enc = device.encode().unwrap();
        sess_staged.encode_pending_i8_gdn_restore(&enc).unwrap();
        enc.finish().unwrap();
        assert!(!sess_staged.has_pending_i8_gdn_restore());

        let sync_rec = match &sess_sync.layers[0] {
            LayerSessionState::Gdn(g) => read_buffer_f32(&g.recurrent_state, rec_elems).unwrap(),
            _ => unreachable!(),
        };
        let staged_rec = match &sess_staged.layers[0] {
            LayerSessionState::Gdn(g) => read_buffer_f32(&g.recurrent_state, rec_elems).unwrap(),
            _ => unreachable!(),
        };
        assert_eq!(
            staged_rec, sync_rec,
            "in-graph INT8 GDN restore must match synchronous restore bit-for-bit"
        );
    }

    #[test]
    fn runtime_options_skip_lm_head_repack_builder_and_default() {
        let default_opts = Qwen4RuntimeOptions::default();
        assert!(!default_opts.skip_lm_head_repack);

        let toggled = default_opts.with_skip_lm_head_repack(true);
        assert!(toggled.skip_lm_head_repack);
        assert_eq!(toggled.kv_format, default_opts.kv_format);
        assert_eq!(toggled.activation_format, default_opts.activation_format);
        assert_eq!(toggled.ple_cache_rows, default_opts.ple_cache_rows);
        assert_eq!(toggled.load_vision, default_opts.load_vision);
        assert_eq!(
            toggled.disable_async_schedule,
            default_opts.disable_async_schedule
        );
        assert_eq!(toggled.extra_kernels, default_opts.extra_kernels);

        let toggled_back = toggled.with_skip_lm_head_repack(false);
        assert_eq!(toggled_back, default_opts);
    }
}
