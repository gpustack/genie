//! Device buffers, compute pipelines and command encoding for the inference
//! kernels.
//!
//! This is the whole device-access surface the engine needs: open a device,
//! compile one kernel per committed entry, allocate buffers, bind them, and
//! commit. Everything a kernel touches is a [`Buffer`], so the engine never
//! sees an address space.
//!
//! # Execution path, and its status
//!
//! Encoding goes through the classic `MTLCommandQueue` and
//! `MTLComputeCommandEncoder` rather than the Metal 4 encoder that
//! `runtime` builds. The Metal 4 encoder binds through an argument table
//! instead of positional `set_buffer`, which this round does not implement.
//! **This is a temporary debugging path, not a completed Metal 4 execution
//! chain**; the migration and indirect command buffers remain outstanding.
//!
//! # Argument slots
//!
//! Metal gives a by-value kernel argument a slot of its padded vector size, not
//! of its component count times the component size. `uint3` holds three `uint`
//! components but occupies sixteen bytes, because every Metal vector is padded
//! out to a sixteen-byte multiple. Binding twelve bytes to a `uint3` argument
//! leaves the kernel reading four bytes the host never wrote. The setters below
//! therefore take one closed type per slot shape the kernels actually declare,
//! and each one writes the full padded slot.

pub mod activation;
pub mod bd_gdn;
pub mod conformer;
pub mod cpu_coprefill;
pub mod cross_attn;
pub mod draft_select_tree;
pub mod dsa;
mod fused_mlp;
mod fwht32;
pub mod gated_hc;
pub mod gdp;
pub mod ggml_linear;
pub mod hc_bf16;
pub mod host_step;
pub mod ihc_engram;
mod keepalive;
pub mod linear_dispatch;
pub mod loop_ops;
pub mod mla;
pub mod moe;
pub mod moe_pool;
pub mod mxfp4;
pub mod norm_qk;
pub mod q3_moe;
pub mod quant_tensor;
pub mod relpos_attention_split;
pub mod relpos_prefill;
pub mod response_verify;
mod roofline;
pub mod state_codec;
pub mod swa_attn;
pub mod wide_residual;
pub use activation::{
    encode_f32_to_bf16_into, encode_f32_to_f16_g64_into, encode_f32_to_f16_into,
    encode_f32_to_i8_g64_into, encode_skinny_f32_to_f16_rowsums_into, ensure_disjoint_buffers,
    F32Act, LinearInput, MxuF16G64Act, RawBf16Act, RawF16Act, SkinnyF16Act, W4A8Int8Act,
};
pub use bd_gdn::{
    encode_bd_gdn_conv1d_silu, encode_bd_gdn_conv1d_silu_batched, encode_bd_gdn_local_memory,
    encode_bd_gdn_local_memory_batched, required_bd_gdn_kernels, BdGdnConv1dLaunch,
    BdGdnLocalMemoryLaunch, BdGdnLocalMemoryShape, BdGdnWeightDtype,
    BD_GDN_CONV1D_SILU_BATCHED8_F32_KERNEL, BD_GDN_CONV1D_SILU_F32_KERNEL,
    BD_GDN_CONV_FLAG_LEFT_F32, BD_GDN_CONV_FLAG_RIGHT_F32, BD_GDN_KERNELS, BD_GDN_KERNEL_STEM,
    BD_GDN_LOCAL_MEMORY_BATCHED8_F32_KERNEL, BD_GDN_LOCAL_MEMORY_F32_KERNEL,
    MAX_BD_GDN_BLOCK_TOKENS, MAX_BD_GDN_KEY_DIM, MAX_BD_GDN_LANES,
};
pub use conformer::{
    conv2d_k3s2p1_out_dim, encode_bias_add_scale_residual_f32, encode_bidir_attn_bf16,
    encode_bidir_attn_f32, encode_conformer_glu_dwconv1d_silu_f32, encode_conv1d_dilated_dense_f32,
    encode_conv2d_dw_k3s2p1_f32, encode_conv2d_pw_k1s1_f32, encode_conv2d_sub_k3s2p1_f32,
    encode_decode_causal_attn_online_f32, encode_decode_cross_attn_batched_f32,
    encode_decoder_self_qkv_prep_f32, encode_gather_strided_rows_f32,
    encode_log_softmax_gather_cols_f32, encode_masked_group_norm_f32, encode_qk_rmsnorm_rope_bf16,
    encode_qk_rmsnorm_rope_f32, encode_qkv_split_qk_rmsnorm_rope_f32,
    encode_self_kv_cache_write_f32, encode_swiglu_bias_f32, encode_swiglu_bias_interleaved_f32,
    encode_swiglu_bias_interleaved_to_f16, encode_swiglu_bias_to_f16,
    masked_group_norm_scratch_bytes, required_conformer_kernels, BiasResidualLaunch,
    BidirAttnLaunch, BidirAttnSchedule, ConformerConvLaunch, Conv2dPwLaunch, Conv2dSubLaunch,
    ConvActivation, DecodeCausalAttnLaunch, DecodeCrossAttnLaunch, DecoderSelfQkvPrepLaunch,
    DilatedDenseConv1dLaunch, LogSoftmaxGatherLaunch, MaskedGroupNormLaunch, ParamDtype,
    QkRmsNormRopeLaunch, QkvSplitQkRmsNormRopeLaunch, SelfKvCacheWriteLaunch,
    SwigluBiasInterleavedLaunch, SwigluBiasInterleavedToF16Launch, SwigluBiasLaunch,
    SwigluBiasToF16Launch, BIAS_ADD_SCALE_RESIDUAL_F32_KERNEL, BIDIR_ATTN_BF16_KERNEL,
    BIDIR_ATTN_F32_KERNEL, BIDIR_ATTN_KERNELS, BIDIR_ATTN_KERNEL_STEM,
    BIDIR_ATTN_MMA_D128_BF16_KERNEL, BIDIR_ATTN_MMA_D128_F32_KERNEL,
    BIDIR_ATTN_MMA_D160_BF16_KERNEL, BIDIR_ATTN_MMA_D160_F32_KERNEL,
    BIDIR_ATTN_MMA_D96_BF16_KERNEL, BIDIR_ATTN_MMA_D96_F32_KERNEL, BIDIR_ATTN_MMA_KERNELS,
    BIDIR_ATTN_TENSOR_D128_BF16_KERNEL, BIDIR_ATTN_TENSOR_D128_F32_KERNEL,
    BIDIR_ATTN_TENSOR_D160_BF16_KERNEL, BIDIR_ATTN_TENSOR_D160_F32_KERNEL,
    BIDIR_ATTN_TENSOR_D96_BF16_KERNEL, BIDIR_ATTN_TENSOR_D96_F32_KERNEL, BIDIR_ATTN_TENSOR_KERNELS,
    BIDIR_ATTN_TENSOR_KERNEL_STEM, CONFORMER_GLU_DWCONV1D_SILU_F32_KERNEL, CONFORMER_KERNELS,
    CONFORMER_KERNEL_STEM, CONV1D_DILATED_DENSE_F32_KERNEL, CONV2D_DW_K3S2P1_F32_KERNEL,
    CONV2D_KERNELS, CONV2D_KERNEL_STEM, CONV2D_PW_K1S1_F32_KERNEL, CONV2D_SUB_K3S2P1_F32_KERNEL,
    DECODER_SELF_QKV_PREP_F32_KERNEL, DECODE_CAUSAL_ATTN_ONLINE_F32_KERNEL,
    DECODE_CROSS_ATTN_BATCHED_F32_KERNEL, GATHER_STRIDED_ROWS_F32_KERNEL,
    LOG_SOFTMAX_GATHER_COLS_F32_KERNEL, MASKED_GROUP_NORM_F32_KERNEL,
    MASKED_GROUP_NORM_SCALE_F32_KERNEL, MASKED_GROUP_NORM_SUM_F32_KERNEL,
    MASKED_GROUP_NORM_T_BLOCK, MASKED_GROUP_NORM_VAR_F32_KERNEL,
    QKV_SPLIT_QK_RMSNORM_ROPE_F32_KERNEL, QK_RMSNORM_ROPE_BF16_KERNEL, QK_RMSNORM_ROPE_F32_KERNEL,
    SELF_KV_CACHE_WRITE_F32_KERNEL, SWIGLU_BIAS_F32_KERNEL, SWIGLU_BIAS_TO_F16_KERNEL,
};
pub use cross_attn::{
    encode_cross_attn_bf16, encode_cross_attn_f32, required_cross_attn_kernels, CrossAttnArgs,
    CROSS_ATTN_BF16_KERNEL, CROSS_ATTN_F32_KERNEL, CROSS_ATTN_KERNELS, CROSS_ATTN_KERNEL_STEM,
};
pub use draft_select_tree::{
    encode_draft_select_tree, encode_draft_select_tree_pool_rows, encode_lane_descs,
    required_draft_select_tree_kernels, DraftSelectPoolBuffers, DraftSelectPoolParams,
    DraftSelectSoftcapMode, DraftSelectTreeBuffers, DraftSelectTreeLaneDesc, DraftSelectTreeShape,
    DraftSelectTreeWorkspace, SpecTreeRejectMeta, DRAFT_SELECT_CALIBRATION_POSITIONS,
    DRAFT_SELECT_FLAG_ALLOW_WIDE_LOOKUP, DRAFT_SELECT_FLAG_DETERMINISTIC_ESTIMATES,
    DRAFT_SELECT_FLAG_LINEAR_CHAIN, DRAFT_SELECT_LANE_DESC_BYTES, DRAFT_SELECT_LOOKUP_AGREEMENTS,
    DRAFT_SELECT_LOOKUP_DEPTH_BUCKETS, DRAFT_SELECT_MAX_CHILDREN, DRAFT_SELECT_MAX_NODES,
    DRAFT_SELECT_MAX_POSITIONS, DRAFT_SELECT_MAX_SPEC_CANDS, DRAFT_SELECT_MAX_TOP_K,
    DRAFT_SELECT_MAX_WIDTH, DRAFT_SELECT_POOL_FLAG_EMIT_SPEC_META,
    DRAFT_SELECT_POOL_FLAG_WRITE_PACKED, DRAFT_SELECT_POOL_MAX_LANES,
    DRAFT_SELECT_POOL_MAX_TOTAL_ROWS, DRAFT_SELECT_POOL_PARAMS_BYTES, DRAFT_SELECT_TREE_KERNEL,
    DRAFT_SELECT_TREE_KERNELS, DRAFT_SELECT_TREE_KERNEL_STEM, DRAFT_SELECT_TREE_POOL_ROWS_KERNEL,
    SPEC_TREE_REJECT_META_BYTES, SPEC_TREE_REJECT_META_CAND_IDS_OFFSET,
    SPEC_TREE_REJECT_META_CAND_PROBS_OFFSET, SPEC_TREE_REJECT_META_EDGE_META_OFFSET,
    SPEC_TREE_REJECT_META_ROW_META_OFFSET, SPEC_TREE_REJECT_META_ROW_STEPS_OFFSET,
};
pub use dsa::{
    encode_dsa_idx_compact_kv_ivg, encode_dsa_idx_pool, encode_dsa_idx_pool_mrope,
    encode_dsa_idx_pool_tree, encode_dsa_idx_q_mrope, encode_dsa_idx_q_rope,
    encode_dsa_idx_q_rope_tree, encode_dsa_idx_score, encode_dsa_idx_score_tree,
    encode_dsa_idx_select, encode_dsa_idx_select_tree, encode_dsa_idx_store,
    encode_dsa_mqa_paged_hd256, encode_dsa_tok_k_norm_store,
    encode_dsa_tok_k_norm_store_predicated, encode_dsa_tok_layernorm,
    encode_dsa_tok_nope_score_and_select, encode_paged_gqa_sparse_tensor,
    encode_paged_gqa_sparse_tensor_with_scratch, paged_gqa_sparse_split_plan,
    paged_gqa_sparse_split_scratch_bytes, required_dsa_kernels, DsaMqaPagedLaunch, DsaPoolShape,
    DsaQRopeShape, DsaScoreShape, DsaSelectShape, DsaStoreShape, DsaTokNopeShape,
    PagedGqaSparseRowDesc, PagedGqaSparseTensorLaunch,
    ATTN_PAGED_GQA_SPARSE_SPLIT_COMBINE_HD128_F32_KERNEL,
    ATTN_PAGED_GQA_SPARSE_SPLIT_COMBINE_HD256_F32_KERNEL,
    ATTN_PAGED_GQA_SPARSE_TENSOR_HD128_BF16_KERNEL, ATTN_PAGED_GQA_SPARSE_TENSOR_HD128_INT8_KERNEL,
    ATTN_PAGED_GQA_SPARSE_TENSOR_HD256_BF16_KERNEL, ATTN_PAGED_GQA_SPARSE_TENSOR_HD256_INT8_KERNEL,
    DEFAULT_DSA_MAX_KEYS, DEFAULT_DSA_NUM_HEADS, DEFAULT_DSA_TOK_MICRO_BATCH,
    DEFAULT_DSA_TOP_POOLS, DSA_IDX_COMPACT_KV_IVG_KERNEL, DSA_IDX_DIM, DSA_IDX_POOL_KERNEL,
    DSA_IDX_POOL_MROPE_KERNEL, DSA_IDX_POOL_TREE_KERNEL, DSA_IDX_Q_MROPE_KERNEL,
    DSA_IDX_Q_ROPE_KERNEL, DSA_IDX_Q_ROPE_TREE_KERNEL, DSA_IDX_SCORE_KERNEL,
    DSA_IDX_SCORE_TREE_KERNEL, DSA_IDX_SELECT_KERNEL, DSA_IDX_SELECT_TREE_KERNEL,
    DSA_IDX_STORE_KERNEL, DSA_INDEXER_KERNELS, DSA_INDEXER_KERNEL_STEM, DSA_IVG_ROW_DIM,
    DSA_MQA_PAGED_HD256_BF16_KERNEL, DSA_MQA_PAGED_HD256_INT8_KERNEL, DSA_MQA_PAGED_KERNELS,
    DSA_POOL_RATIO, DSA_TOK_K_NORM_STORE_F16_KERNEL, DSA_TOK_LAYERNORM_F32_KERNEL,
    DSA_TOK_NOPE_SCORE_F32_KERNEL, DSA_TOK_SELECT_TOPK_I32_KERNEL, MAX_DSA_TOK_MICRO_BATCH,
    MAX_PAGED_GQA_SPARSE_SPLITS, MIN_DSA_TOK_MICRO_BATCH, PAGED_GQA_SPARSE_TENSOR_KERNELS,
    PAGED_GQA_SPARSE_TENSOR_KERNEL_STEM,
};
pub use fwht32::{
    encode_fwht32_bf16_swiglu_fwht32_to_i8_g64, encode_fwht32_in_f32, encode_fwht32_in_to_f16,
    encode_fwht32_in_to_f16_rowsums, encode_fwht32_in_to_i8_g64, encode_fwht32_in_to_tensor_f16,
    encode_fwht32_out_add_f32, encode_fwht32_out_f32, encode_fwht32_out_split_ba_f32,
    encode_fwht32_swiglu_fwht32_f32, encode_fwht32_swiglu_fwht32_to_f16,
    encode_fwht32_swiglu_fwht32_to_f16_rowsums, encode_mul_sigmoid_fwht32_in_to_f16_rowsums,
    encode_mul_sigmoid_fwht32_in_to_i8_g64, pack_fwht32_signs,
    FWHT32_BF16_SWIGLU_FWHT32_TO_I8_G64_KERNEL, FWHT32_BLOCK, FWHT32_IN_F32_KERNEL,
    FWHT32_IN_TO_F16_KERNEL, FWHT32_IN_TO_F16_ROWSUMS_KERNEL, FWHT32_IN_TO_I8_G64_KERNEL,
    FWHT32_KERNELS, FWHT32_OUT_ADD_F32_KERNEL, FWHT32_OUT_F32_KERNEL,
    FWHT32_OUT_SPLIT_BA_F32_KERNEL, FWHT32_SWIGLU_FWHT32_F32_KERNEL,
    FWHT32_SWIGLU_FWHT32_TO_F16_KERNEL, FWHT32_SWIGLU_FWHT32_TO_F16_ROWSUMS_KERNEL,
    MUL_SIGMOID_FWHT32_IN_TO_F16_ROWSUMS_KERNEL, MUL_SIGMOID_FWHT32_IN_TO_I8_G64_KERNEL,
};
pub use gated_hc::{
    block_sparse_split_meta_bytes, block_sparse_split_partial_bytes,
    block_sparse_tree_r8_batched8_workspace_layout, block_sparse_tree_r8_partial_bytes,
    encode_bf16_router_shared_gate_f16x, encode_bf16_router_shared_gate_f16x_into,
    encode_block_indexer_q_f32_mrope_bf16_batched8, encode_block_indexer_score,
    encode_block_indexer_score_bf16_batched8, encode_block_indexer_topk,
    encode_block_indexer_topk_batched8, encode_block_pool_mean, encode_block_sparse_gqa,
    encode_block_sparse_gqa_direct, encode_block_sparse_gqa_split, encode_block_sparse_gqa_tensor,
    encode_block_sparse_gqa_tree_buf_direct, encode_block_sparse_gqa_tree_buf_tensor_r8,
    encode_block_sparse_gqa_tree_buf_tensor_r8_batched8, encode_block_sparse_gqa_tree_direct,
    encode_capture_compact_tree_rows_batched8, encode_dilated_conv1d_silu_add,
    encode_dilated_conv1d_silu_add_tree, encode_gated_broadcast_mul,
    encode_gdn_compact_tree_pending_batched30, encode_gdn_decode_deferred_f32_batched8_into,
    encode_gdn_decode_deferred_f32_batched8_with_shape_into,
    encode_gdn_decode_prep_bf16_batched8_f32, encode_gdn_decode_prep_bf16_strided_f32,
    encode_gdn_decode_prep_f32, encode_gdn_decode_tree_wy_deferred_f32_batched8_into,
    encode_gdn_decode_tree_wy_deferred_f32_batched8_with_shape_into,
    encode_gdn_deferred_prep_bf16_batched8, encode_gdn_deferred_prep_f32_batched8,
    encode_gdn_deferred_prep_tree_bf16, encode_gdn_deferred_prep_tree_f32_batched8,
    encode_gdn_norm_sigmoid_f32, encode_gdn_norm_sigmoid_to_f16,
    encode_gdn_norm_sigmoid_to_f16_into, encode_gdn_step_batched8_r1_f32,
    encode_gdn_step_deferred_batched8, encode_gdn_step_deferred_batched8_with_shape,
    encode_gdn_step_tree_wy_deferred_batched8,
    encode_gdn_step_tree_wy_deferred_batched8_with_shape, encode_grouped_rmsnorm,
    encode_hc_down_inject_q4_g64_r1, encode_hc_down_inject_q8_g64_r1, encode_hc_gated_mix,
    encode_hc_gated_mix_bf16_to_f16_g64, encode_hc_gated_mix_bf16_to_f16_g64_into,
    encode_hc_gated_mix_to_f16_g64, encode_hc_gated_mix_to_f16_g64_into, encode_hc_inject_gate,
    encode_hc_inject_scale_add, encode_hc_inject_scale_add_bf16_rows,
    encode_hc_inject_scale_add_rmsnorm, encode_hc_inject_scale_add_rmsnorm_bf16_rows,
    encode_hc_inject_scale_add_rmsnorm_f16, encode_hc_inject_scale_add_rmsnorm_f16_g64,
    encode_hc_inject_scale_add_rmsnorm_f16_g64_into, encode_hc_inject_scale_add_rmsnorm_f16_into,
    encode_hc_mxu_g64_r1, encode_hc_silu_scale, encode_hc_split_silu_inject_gate,
    encode_hc_split_silu_inject_to_f16_g64, encode_hc_split_silu_inject_to_f16_g64_into,
    encode_hc_split_silu_inject_to_f16_g64_splitk,
    encode_hc_split_silu_inject_to_f16_g64_splitk_into, encode_hc_split_silu_inject_to_f16_splitk,
    encode_hc_split_silu_inject_to_f16_splitk_into, encode_hc_up_gated_mix_q4_g64_r1,
    encode_hc_up_gated_mix_q8_g64_r1, encode_ngram_hash_splitmix64_u32, encode_qsa_compact_tree_kv,
    encode_qsa_compact_tree_kv_batched10, encode_qsa_decode_prep_bf16_batched4_f32,
    encode_qsa_decode_prep_bf16_batched4_with_idx_format,
    encode_qsa_multirow_prep_bf16_batched4_f32,
    encode_qsa_multirow_prep_bf16_batched4_with_idx_format,
    encode_qsa_multirow_prep_int8_batched4_f32,
    encode_qsa_multirow_prep_int8_batched4_with_idx_format, encode_row_cache_gather_affine_g64_f32,
    encode_row_cache_gather_q4g64_f32, encode_scalar_sigmoid_gate_add, encode_tree_verify_prep_gpu,
    gdn_conv_state_slab_bytes, gdn_deferred_slab_bytes, hc_mxu_r1_part_bytes,
    plan_block_sparse_splits, required_gated_hc_kernels,
    select_block_sparse_tree_r8_batched8_splits, BlockIndexerQPrepLane, BlockIndexerScoreBf16Lane,
    BlockIndexerScoreShape, BlockIndexerTopkLane, BlockIndexerTopkShape, BlockPoolMeanShape,
    BlockSparseGqaDirectShape, BlockSparseGqaShape, BlockSparseTreeBufR8Batched8Config,
    BlockSparseTreeBufR8Lane, BlockSparseTreeR8Batched8Workspace, CaptureCompactTreeLane,
    DilatedConvShape, GatedBroadcastMulShape, GdnBatchedStepShape, GdnCompactTreeSlabArg,
    GdnDecodeDeferredLaneArg, GdnDecodeDeferredShape, GdnDecodeDeferredTreeLaneArg,
    GdnDecodePrepShape, GdnDecodeWarpSchedule, GdnDeferredLaneArg, GdnDeferredTreeLaneArg,
    GroupedRmsNormShape, HcGatedMixShape, HcInjectRmsNormShape, HcSplitSiluInjectShape,
    HcUpGatedMixQ4Shape, HcUpGatedMixQ8Shape, NgramHashLaneDesc, NgramHashShape,
    QsaCompactTreeKvLayerArg, QsaDecodePrepShape, QsaMultirowLaneArg, RowCacheAffineBits,
    RowCacheAffineG64Format, RowCacheGatherAffineG64Shape, RowCacheGatherQ4G64Shape,
    RowCacheScaleDtype, StridedUnaryScaleShape, TreeVerifyPrepShape,
    BF16_ROUTER_SHARED_GATE_F16X_KERNEL, BF16_ROUTER_SHARED_GATE_F16X_R16_KERNEL,
    BLOCK_INDEXER_Q_F32_MROPE_BF16_BATCHED8_KERNEL, BLOCK_INDEXER_Q_F32_RMSNORM_MROPE_BF16_KERNEL,
    BLOCK_INDEXER_Q_RMSNORM_MROPE_BF16_KERNEL, BLOCK_INDEXER_SCORE_BF16_BATCHED8_KERNEL,
    BLOCK_INDEXER_SCORE_BF16_KERNEL, BLOCK_INDEXER_SCORE_KERNEL,
    BLOCK_INDEXER_SCORE_TENSOR_BF16_KERNEL, BLOCK_INDEXER_SCORE_TENSOR_KERNEL,
    BLOCK_INDEXER_TOPK_BATCHED8_KERNEL, BLOCK_INDEXER_TOPK_KERNEL, BLOCK_POOL_MEAN_KERNEL,
    BLOCK_POOL_RMSNORM_MROPE_BF16_KERNEL, BLOCK_SPARSE_GQA_KERNEL,
    BLOCK_SPARSE_GQA_SPLIT_BF16_KERNEL, BLOCK_SPARSE_GQA_SPLIT_COMBINE_BATCHED8_KERNEL,
    BLOCK_SPARSE_GQA_SPLIT_COMBINE_KERNEL, BLOCK_SPARSE_GQA_SPLIT_FP32_KERNEL,
    BLOCK_SPARSE_GQA_SPLIT_INT8_KERNEL, BLOCK_SPARSE_GQA_TENSOR_HD128_BF16_KERNEL,
    BLOCK_SPARSE_GQA_TENSOR_HD128_INT8_KERNEL, BLOCK_SPARSE_GQA_TENSOR_HD256_BF16_KERNEL,
    BLOCK_SPARSE_GQA_TENSOR_HD256_INT8_KERNEL, BLOCK_SPARSE_GQA_TREE_BUF_SPLIT_BF16_KERNEL,
    BLOCK_SPARSE_GQA_TREE_BUF_SPLIT_FP32_KERNEL, BLOCK_SPARSE_GQA_TREE_BUF_SPLIT_INT8_KERNEL,
    BLOCK_SPARSE_GQA_TREE_BUF_TENSOR_HD128_BF16_KERNEL,
    BLOCK_SPARSE_GQA_TREE_BUF_TENSOR_HD128_INT8_KERNEL,
    BLOCK_SPARSE_GQA_TREE_BUF_TENSOR_HD256_BF16_KERNEL,
    BLOCK_SPARSE_GQA_TREE_BUF_TENSOR_HD256_BF16_R8_BATCHED8_KERNEL,
    BLOCK_SPARSE_GQA_TREE_BUF_TENSOR_HD256_BF16_R8_KERNEL,
    BLOCK_SPARSE_GQA_TREE_BUF_TENSOR_HD256_INT8_KERNEL,
    BLOCK_SPARSE_GQA_TREE_BUF_TENSOR_HD256_INT8_R8_BATCHED8_KERNEL,
    BLOCK_SPARSE_GQA_TREE_BUF_TENSOR_HD256_INT8_R8_KERNEL, BLOCK_SPARSE_GQA_TREE_SPLIT_BF16_KERNEL,
    BLOCK_SPARSE_GQA_TREE_SPLIT_FP32_KERNEL, BLOCK_SPARSE_GQA_TREE_SPLIT_INT8_KERNEL,
    BLOCK_SPARSE_GQA_TREE_TENSOR_HD128_BF16_KERNEL, BLOCK_SPARSE_GQA_TREE_TENSOR_HD128_INT8_KERNEL,
    BLOCK_SPARSE_GQA_TREE_TENSOR_HD256_BF16_KERNEL, BLOCK_SPARSE_GQA_TREE_TENSOR_HD256_INT8_KERNEL,
    BLOCK_SPARSE_MAX_SPLITS, BLOCK_SPARSE_Q_BF16_R8_BATCHED8_KERNEL, BLOCK_SPARSE_Q_BF16_R8_KERNEL,
    BLOCK_SPARSE_TENSOR_KERNELS, BLOCK_SPARSE_TENSOR_KERNEL_STEM,
    BLOCK_SPARSE_TILE_LIST_R8_BATCHED8_KERNEL, BLOCK_SPARSE_TILE_LIST_R8_KERNEL,
    CAPTURE_COMPACT_TREE_ROWS_BATCHED8_KERNEL, DILATED_CONV1D_SILU_ADD_KERNEL,
    DILATED_CONV1D_SILU_ADD_TREE_KERNEL, GATED_BROADCAST_MUL_KERNEL, GATED_HC_KERNELS,
    GATED_HC_KERNEL_STEM, GDN_COMPACT_TREE_PENDING_BATCHED30_KERNEL,
    GDN_DECODE_DEFERRED_F32_BATCHED8_SG16_KERNEL, GDN_DECODE_DEFERRED_F32_BATCHED8_SG8_KERNEL,
    GDN_DECODE_PREP_BF16_BATCHED8_KERNEL, GDN_DECODE_PREP_BF16_STRIDED_KERNEL,
    GDN_DECODE_PREP_KERNEL, GDN_DECODE_TREE_WY_DEFERRED_F32_BATCHED8_SG16_KERNEL,
    GDN_DECODE_TREE_WY_DEFERRED_F32_BATCHED8_SG8_KERNEL, GDN_DEFERRED_PREP_BF16_BATCHED8_KERNEL,
    GDN_DEFERRED_PREP_F32_BATCHED8_KERNEL, GDN_DEFERRED_PREP_TREE_BF16_KERNEL,
    GDN_DEFERRED_PREP_TREE_F32_BATCHED8_KERNEL, GDN_NORM_SIGMOID_KERNEL,
    GDN_NORM_SIGMOID_TO_F16_KERNEL, GDN_STEP_BATCHED8_R1_KERNEL, GDN_STEP_DEFERRED_BATCHED8_KERNEL,
    GDN_STEP_TREE_WY_DEFERRED_BATCHED8_KERNEL, GROUPED_RMSNORM_KERNEL,
    HC_DOWN_INJECT_Q4_G64_R1_KERNEL, HC_DOWN_INJECT_Q4_MXU_PART_G64_R1_KERNEL,
    HC_DOWN_INJECT_Q8_G64_R1_KERNEL, HC_GATED_MIX_KERNEL, HC_GATED_MIX_TO_F16_G64_KERNEL,
    HC_GATED_MIX_VEC4_KERNEL, HC_INJECT_GATE_KERNEL, HC_INJECT_SCALE_ADD_KERNEL,
    HC_INJECT_SCALE_ADD_RMSNORM_F16_G64_KERNEL, HC_INJECT_SCALE_ADD_RMSNORM_F16_KERNEL,
    HC_INJECT_SCALE_ADD_RMSNORM_KERNEL, HC_SILU_SCALE_KERNEL, HC_SPLIT_SILU_INJECT_GATE_KERNEL,
    HC_SPLIT_SILU_INJECT_TO_F16_G64_KERNEL, HC_SPLIT_SILU_INJECT_TO_F16_KERNEL,
    HC_UP_GATED_MIX_Q4_G64_R1_KERNEL, HC_UP_GATED_MIX_Q4_MXU_G64_R1_KERNEL,
    HC_UP_GATED_MIX_Q8_G64_R1_KERNEL, MAX_BLOCK_SPARSE_HEAD_DIM, MAX_DILATED_CONV_STATE_LEN,
    MAX_GDN_BATCHED_DECODE_LANES, MAX_GDN_COMPACT_BATCHED_SLABS, MAX_QSA_BATCHED_DECODE_LANES,
    MAX_QSA_BATCHED_VERIFY_LANES, MAX_QSA_COMPACT_BATCHED_LAYERS, NGRAM_HASH_MAX_HEADS,
    NGRAM_HASH_MAX_SIZE, NGRAM_HASH_SPLITMIX64_U32_KERNEL, QSA_COMPACT_TREE_KV_BATCHED10_KERNEL,
    QSA_COMPACT_TREE_KV_KERNEL, QSA_DECODE_PREP_BF16_BATCHED4_KERNEL,
    QSA_MULTIROW_PREP_BF16_BATCHED4_KERNEL, QSA_MULTIROW_PREP_INT8_BATCHED4_KERNEL,
    ROW_CACHE_GATHER_AFFINE_G64_F32_KERNEL, ROW_CACHE_GATHER_Q4G64_F32_KERNEL,
    ROW_CACHE_SENTINEL_SLOT, SCALAR_SIGMOID_GATE_ADD_KERNEL, TREE_VERIFY_PREP_GPU_KERNEL,
};
pub use gdp::{
    encode_gdp_commit_state, encode_gdp_conv1d_silu, encode_gdp_conv1d_silu_predicated,
    encode_gdp_step, encode_gdp_step_predicated, encode_gdp_step_tree,
    encode_gdp_step_tree_predicated, encode_gdp_wy_prefill, gdp_conv1d_silu_reference_f64,
    gdp_step_reference_f64, required_gdp_kernels, GdpBuffers, GdpConv1dShape, GdpShape,
    GDP_COMMIT_STATE_F32_KERNEL, GDP_CONV1D_SILU_F32_KERNEL, GDP_KERNELS, GDP_KERNEL_STEM,
    GDP_STEP_F32_KERNEL, GDP_STEP_TREE_F32_KERNEL, GDP_WY_PREFILL_F32_KERNEL, MAX_GDP_TREE_NODES,
};
pub use ggml_linear::{
    encode_ggml_dequant_f16_panel, encode_ggml_embed_gather, encode_ggml_f32_to_f16,
    encode_ggml_gate_up_swiglu, encode_ggml_gate_up_swiglu_f16, encode_ggml_linear,
    encode_ggml_linear_f16, encode_ggml_linear_f16_metal3, encode_ggml_linear_tensor_f16,
    encode_ggml_q5_k_grouped_gemv, encode_ggml_q5_k_grouped_gemv_r1, ggml_panel_cols,
    required_ggml_gate_up_swiglu_kernels, supports_ggml_gate_up_swiglu_pair, GgmlDequantParams,
    GgmlEmbedParams, GgmlGateUpSwigluParams, GgmlLinearBackend, GgmlLinearParams,
    GgmlLinearScratch, GgmlLinearShape, GgmlTensorTileM, GgmlWeight, GgmlWeightFormat,
    GGML_DEQUANT_KERNELS, GGML_DEQUANT_KERNEL_STEM, GGML_GATE_UP_SWIGLU_ACT_CLAMPED,
    GGML_GATE_UP_SWIGLU_ACT_PRE_CLAMPED, GGML_GATE_UP_SWIGLU_ACT_SWIGLU,
    GGML_GATE_UP_SWIGLU_IQ3_S_F16_SKINNY_R8_KERNEL, GGML_GATE_UP_SWIGLU_IQ3_S_F32_GEMV_R1_KERNEL,
    GGML_GATE_UP_SWIGLU_IQ4_NL_F32_GEMV_R1_KERNEL, GGML_GATE_UP_SWIGLU_IQ4_XS_F16_SKINNY_R8_KERNEL,
    GGML_GATE_UP_SWIGLU_IQ4_XS_F32_GEMV_R1_KERNEL, GGML_GATE_UP_SWIGLU_KERNELS,
    GGML_GATE_UP_SWIGLU_Q2_0_F32_GEMV_R1_KERNEL, GGML_GATE_UP_SWIGLU_Q4_K_F16_SKINNY_R8_KERNEL,
    GGML_GATE_UP_SWIGLU_Q4_K_F32_GEMV_R1_KERNEL, GGML_GATE_UP_SWIGLU_Q5_K_F16_SKINNY_R8_KERNEL,
    GGML_GATE_UP_SWIGLU_Q5_K_F32_GEMV_R1_KERNEL, GGML_GATE_UP_SWIGLU_Q6_K_F16_SKINNY_R8_KERNEL,
    GGML_GATE_UP_SWIGLU_Q6_K_F32_GEMV_R1_KERNEL, GGML_GATE_UP_SWIGLU_Q8_0_F32_GEMV_R1_KERNEL,
    GGML_GATE_UP_SWIGLU_SB256_MIXED_F16_SKINNY_R8_KERNEL,
    GGML_GATE_UP_SWIGLU_SB256_MIXED_F32_GEMV_R1_KERNEL, GGML_IQ3_S_BLOCK_BYTES,
    GGML_IQ3_S_BLOCK_ELEMS, GGML_IQ3_S_DEQUANT_F16_TILED_KERNEL,
    GGML_IQ3_S_EMBED_GATHER_F32_KERNEL, GGML_IQ3_S_F16_MATMUL_M64_KERNEL,
    GGML_IQ3_S_F16_MATMUL_TENSOR_M16_KERNEL, GGML_IQ3_S_F16_MATMUL_TENSOR_M32_KERNEL,
    GGML_IQ3_S_F16_MATMUL_TENSOR_M64_KERNEL, GGML_IQ3_S_F16_SKINNY_R8_KERNEL,
    GGML_IQ3_S_F32_GEMV_R1_KERNEL, GGML_IQ4_NL_BLOCK_BYTES, GGML_IQ4_NL_BLOCK_ELEMS,
    GGML_IQ4_NL_DEQUANT_F16_TILED_KERNEL, GGML_IQ4_NL_EMBED_GATHER_F32_KERNEL,
    GGML_IQ4_NL_F16_MATMUL_M64_KERNEL, GGML_IQ4_NL_F16_MATMUL_TENSOR_M16_KERNEL,
    GGML_IQ4_NL_F16_MATMUL_TENSOR_M32_KERNEL, GGML_IQ4_NL_F16_MATMUL_TENSOR_M64_KERNEL,
    GGML_IQ4_NL_F16_SKINNY_R8_KERNEL, GGML_IQ4_NL_F32_GEMV_R1_KERNEL,
    GGML_IQ4_NL_F32_GEMV_R4_KERNEL, GGML_IQ4_XS_BLOCK_BYTES, GGML_IQ4_XS_BLOCK_ELEMS,
    GGML_IQ4_XS_DEQUANT_F16_TILED_KERNEL, GGML_IQ4_XS_EMBED_GATHER_F32_KERNEL,
    GGML_IQ4_XS_F16_MATMUL_M64_KERNEL, GGML_IQ4_XS_F16_MATMUL_TENSOR_M16_KERNEL,
    GGML_IQ4_XS_F16_MATMUL_TENSOR_M32_KERNEL, GGML_IQ4_XS_F16_MATMUL_TENSOR_M64_KERNEL,
    GGML_IQ4_XS_F16_SKINNY_R8_KERNEL, GGML_IQ4_XS_F32_GEMV_R1_KERNEL, GGML_LINEAR_KERNELS,
    GGML_LINEAR_KERNEL_STEM, GGML_LINEAR_TENSOR_KERNELS, GGML_LINEAR_TENSOR_KERNEL_STEM,
    GGML_MAX_PANEL_BYTES, GGML_MAX_PANEL_COLS, GGML_Q2_0_BLOCK_BYTES, GGML_Q2_0_BLOCK_ELEMS,
    GGML_Q2_0_DEQUANT_F16_TILED_KERNEL, GGML_Q2_0_EMBED_GATHER_F32_KERNEL,
    GGML_Q2_0_F16_MATMUL_M64_KERNEL, GGML_Q2_0_F16_MATMUL_TENSOR_M16_KERNEL,
    GGML_Q2_0_F16_MATMUL_TENSOR_M32_KERNEL, GGML_Q2_0_F16_MATMUL_TENSOR_M64_KERNEL,
    GGML_Q2_0_F16_SKINNY_R8_KERNEL, GGML_Q2_0_F32_GEMV_R1_KERNEL, GGML_Q2_0_F32_GEMV_R4_KERNEL,
    GGML_Q4_K_BLOCK_BYTES, GGML_Q4_K_BLOCK_ELEMS, GGML_Q4_K_DEQUANT_F16_TILED_KERNEL,
    GGML_Q4_K_EMBED_GATHER_F32_KERNEL, GGML_Q4_K_F16_MATMUL_M64_KERNEL,
    GGML_Q4_K_F16_MATMUL_TENSOR_M16_KERNEL, GGML_Q4_K_F16_MATMUL_TENSOR_M32_KERNEL,
    GGML_Q4_K_F16_MATMUL_TENSOR_M64_KERNEL, GGML_Q4_K_F16_SKINNY_R8_KERNEL,
    GGML_Q4_K_F32_GEMV_R1_KERNEL, GGML_Q5_K_BLOCK_BYTES, GGML_Q5_K_BLOCK_ELEMS,
    GGML_Q5_K_DEQUANT_F16_TILED_KERNEL, GGML_Q5_K_EMBED_GATHER_F32_KERNEL,
    GGML_Q5_K_F16_MATMUL_M64_KERNEL, GGML_Q5_K_F16_MATMUL_TENSOR_M16_KERNEL,
    GGML_Q5_K_F16_MATMUL_TENSOR_M32_KERNEL, GGML_Q5_K_F16_MATMUL_TENSOR_M64_KERNEL,
    GGML_Q5_K_F16_SKINNY_R8_KERNEL, GGML_Q5_K_F32_GEMV_R1_KERNEL, GGML_Q5_K_F32_GEMV_R4_KERNEL,
    GGML_Q6_K_BLOCK_BYTES, GGML_Q6_K_BLOCK_ELEMS, GGML_Q6_K_DEQUANT_F16_TILED_KERNEL,
    GGML_Q6_K_EMBED_GATHER_F32_KERNEL, GGML_Q6_K_F16_MATMUL_M64_KERNEL,
    GGML_Q6_K_F16_MATMUL_TENSOR_M16_KERNEL, GGML_Q6_K_F16_MATMUL_TENSOR_M32_KERNEL,
    GGML_Q6_K_F16_MATMUL_TENSOR_M64_KERNEL, GGML_Q6_K_F16_SKINNY_R8_KERNEL,
    GGML_Q6_K_F32_GEMV_R1_KERNEL, GGML_Q8_0_BLOCK_BYTES, GGML_Q8_0_BLOCK_ELEMS,
    GGML_Q8_0_DEQUANT_F16_TILED_KERNEL, GGML_Q8_0_EMBED_GATHER_F32_KERNEL,
    GGML_Q8_0_F16_MATMUL_M64_KERNEL, GGML_Q8_0_F16_MATMUL_TENSOR_M16_KERNEL,
    GGML_Q8_0_F16_MATMUL_TENSOR_M32_KERNEL, GGML_Q8_0_F16_MATMUL_TENSOR_M64_KERNEL,
    GGML_Q8_0_F16_SKINNY_R8_KERNEL, GGML_Q8_0_F32_GEMV_R1_KERNEL, GGML_Q8_0_F32_GEMV_R4_KERNEL,
    GGML_TILED_DEQUANT_MIN_ROWS, GGML_TILE_COLS,
};
pub use hc_bf16::{
    encode_gdn_norm_sigmoid_to_bf16_into, encode_grouped_rmsnorm_bf16_into,
    encode_hc_gated_mix_bf16_into, encode_hc_inject_scale_add_rmsnorm_bf16_into,
    encode_hc_split_silu_inject_to_bf16_into, encode_mul_sigmoid_to_bf16_into,
    required_hc_bf16_kernels, GDN_NORM_SIGMOID_TO_BF16_KERNEL, GROUPED_RMSNORM_BF16_KERNEL,
    HC_BF16_KERNELS, HC_GATED_MIX_BF16_KERNEL, HC_INJECT_SCALE_ADD_RMSNORM_BF16_KERNEL,
    HC_SPLIT_SILU_INJECT_TO_BF16_KERNEL, MUL_SIGMOID_TO_BF16_KERNEL,
};
pub use host_step::{
    HostBufferMutView, HostBufferView, HostStepError, HostStepMode, HostStepRunner, HostStepTicket,
    SharedEventHandle, DEFAULT_HOST_STEP_TIMEOUT_MS,
};
pub use ihc_engram::{
    encode_ihc_expand_4stream, encode_ihc_head_reduce, encode_ihc_post_scatter,
    encode_ihc_pre_reduce, encode_ngram_gate_apply_4stream, encode_ngram_per_head_norm,
    required_ihc_engram_kernels, IhcShape, NgramGateShape, NgramNormShape, NgramRowDtype,
    DEFAULT_ENGRAM_HEAD_DIM, DEFAULT_ENGRAM_NUM_HEADS, ENGRAM_EPS, IHC_ENGRAM_KERNELS,
    IHC_ENGRAM_KERNEL_STEM, IHC_EXPAND_4STREAM_KERNEL, IHC_HEAD_REDUCE_KERNEL, IHC_NUM_STREAMS,
    IHC_POST_SCATTER_KERNEL, IHC_PRE_REDUCE_BLK4_KERNEL, IHC_PRE_REDUCE_KERNEL,
    NGRAM_GATE_APPLY_4STREAM_KERNEL, NGRAM_PER_HEAD_NORM_BF16_KERNEL,
    NGRAM_PER_HEAD_NORM_F32_KERNEL,
};
pub use linear_dispatch::{
    encode_embed_gather, encode_embed_gather_f32, encode_linear, encode_linear_typed,
    required_embed_kernels, required_ggml_embed_kernels, required_ggml_linear_kernels,
    required_linear_kernels, required_moe_kernels, resolve_embed_entry, resolve_ggml_embed_entry,
    resolve_ggml_linear_entry, resolve_linear_entry, resolve_moe_entry, EmbedDispatchEntry,
    EmbedWeight, EmbedWeightFormat, EntryStatus, GgmlEmbedDispatchEntry, GgmlLinearDispatchEntry,
    HardwareTier, LinearBackend, LinearDispatchEntry, LinearParams, LinearScratch, LinearWeight,
    MoeBackend, MoeDispatchEntry, MoeRegime, MoeWeightFormat, OutputFormat, RowRegime,
    WeightFormat, EMBED_DISPATCH_TABLE, EMBED_GATHER_F32_KERNEL, GGML_EMBED_DISPATCH_TABLE,
    GGML_LINEAR_DISPATCH_TABLE, LINEAR_DISPATCH_TABLE, MOE_DISPATCH_TABLE,
};
pub use mla::{
    build_interleaved_mrope_selector, choose_mla_splits, encode_mla_attend, encode_mla_attend_tree,
    encode_mla_attend_tree_with_backend, encode_mla_attend_with_backend,
    encode_mla_compact_kv_tree, encode_mla_prep_q, encode_mla_prep_q_mrope, encode_mla_prep_q_tree,
    encode_mla_prep_q_with_backend, encode_mla_vup_gate, encode_mla_vup_gate_with_backend,
    encode_mla_write_kv, encode_mla_write_kv_mrope, encode_mla_write_kv_tree,
    encode_mrope_trailing_interleaved_f16, encode_mrope_trailing_interleaved_f32,
    encode_rope_trailing_interleaved_f16, encode_rope_trailing_interleaved_f32,
    mla_splitk_workspace_bytes, required_mla_kernels, MlaAttendMode, MlaAttendShape, MlaBackend,
    MlaPrepQShape, MlaQuantWeight, MlaTreeSpec, MlaVupGateShape, MlaWriteKvShape,
    TrailingRopeShape, DEFAULT_TRAILING_MROPE_SECTION_64, MAX_MLA_TREE_NODES,
    MLA_ATTEND_FLASH_BM16_KERNEL, MLA_ATTEND_FLASH_BM16_SPLITK_PART_KERNEL,
    MLA_ATTEND_FLASH_BM16_SPLITK_PART_TREE_KERNEL, MLA_ATTEND_FLASH_BM16_TREE_KERNEL,
    MLA_ATTEND_GENERIC_KERNEL, MLA_ATTEND_SPLITK_REDUCE_KERNEL, MLA_ATTEND_TENSOR_KERNEL,
    MLA_ATTEND_TENSOR_SPLITK_PART_KERNEL, MLA_ATTEND_TENSOR_SPLITK_PART_TREE_KERNEL,
    MLA_ATTEND_TENSOR_TREE_KERNEL, MLA_COMPACT_KV_TREE_KERNEL, MLA_FAST_KV_LORA, MLA_FAST_KV_ROW,
    MLA_FAST_QK_ROPE, MLA_KERNELS, MLA_KERNEL_STEM, MLA_PREP_Q_BF16_DECODE_KERNEL,
    MLA_PREP_Q_BF16_MMA_KERNEL, MLA_PREP_Q_BF16_TENSOR_KERNEL, MLA_PREP_Q_Q4_DECODE_KERNEL,
    MLA_PREP_Q_Q4_MMA_KERNEL, MLA_PREP_Q_Q4_TENSOR_KERNEL, MLA_PREP_Q_Q8_DECODE_KERNEL,
    MLA_PREP_Q_Q8_MMA_KERNEL, MLA_PREP_Q_Q8_TENSOR_KERNEL, MLA_ROPE_Q_MROPE_KERNEL,
    MLA_ROPE_Q_TREE_KERNEL, MLA_SPLITK_FLOAT_STRIDE, MLA_TENSOR_KERNELS, MLA_TENSOR_KERNEL_STEM,
    MLA_VUP_GATE_BF16_DECODE_KERNEL, MLA_VUP_GATE_BF16_MMA_KERNEL, MLA_VUP_GATE_BF16_TENSOR_KERNEL,
    MLA_VUP_GATE_Q4_DECODE_KERNEL, MLA_VUP_GATE_Q4_MMA_KERNEL, MLA_VUP_GATE_Q4_TENSOR_KERNEL,
    MLA_VUP_GATE_Q8_DECODE_KERNEL, MLA_VUP_GATE_Q8_MMA_KERNEL, MLA_VUP_GATE_Q8_TENSOR_KERNEL,
    MLA_WRITE_KV_KERNEL, MLA_WRITE_KV_MROPE_KERNEL, MLA_WRITE_KV_TREE_KERNEL,
    MROPE_TRAILING_INTERLEAVED_F16_KERNEL, MROPE_TRAILING_INTERLEAVED_F32_KERNEL,
    ROPE_TRAILING_INTERLEAVED_F16_KERNEL, ROPE_TRAILING_INTERLEAVED_F32_KERNEL,
};
pub use mxfp4::{
    clamped_squared_relu_f64, encode_moe_mxfp4_single_bucketed_mma,
    encode_moe_mxfp4_single_bucketed_mma_with_ids, encode_moe_mxfp4_single_bucketed_tensor,
    encode_moe_mxfp4_single_bucketed_tensor_with_ids, encode_moe_mxfp4_single_indirect_gemv,
    encode_moe_mxfp4_single_indirect_gemv_planned_combine,
    encode_moe_mxfp4_single_indirect_gemv_planned_combine_buffers,
    encode_moe_mxfp4_single_indirect_gemv_with_ids, encode_mxfp4_matmul_f32,
    encode_mxfp4_matmul_tensor_f16, fp4_e2m1_to_f64, moe_mxfp4_w1_tiles_per_expert,
    moe_mxfp4_w2_combine_tiles_per_expert, mxfp4_matmul_reference_f64, required_mxfp4_kernels,
    ue8m0_to_f64, Mxfp4LinearShape, FP4_E2M1_LUT, MOE_GEMM_W1_SINGLE_MXFP4_M16_KERNEL,
    MOE_GEMM_W1_SINGLE_MXFP4_M32_KERNEL, MOE_GEMM_W1_SINGLE_MXFP4_M64_KERNEL,
    MOE_GEMM_W1_SINGLE_MXFP4_TENSOR_M16_KERNEL, MOE_GEMM_W1_SINGLE_MXFP4_TENSOR_M32_KERNEL,
    MOE_GEMM_W1_SINGLE_MXFP4_TENSOR_M64_KERNEL, MOE_GEMM_W2_MXFP4_M16_KERNEL,
    MOE_GEMM_W2_MXFP4_M32_KERNEL, MOE_GEMM_W2_MXFP4_M64_KERNEL,
    MOE_GEMM_W2_MXFP4_TENSOR_M16_KERNEL, MOE_GEMM_W2_MXFP4_TENSOR_M32_KERNEL,
    MOE_GEMM_W2_MXFP4_TENSOR_M64_KERNEL, MOE_GEMV_W1_SINGLE_MXFP4_KERNEL,
    MOE_GEMV_W1_SINGLE_MXFP4_R1_KERNEL, MOE_GEMV_W1_SINGLE_MXFP4_R4_KERNEL,
    MOE_GEMV_W1_SINGLE_MXFP4_R8_KERNEL, MOE_GEMV_W2_COMBINE_MXFP4_KERNEL,
    MOE_GEMV_W2_COMBINE_MXFP4_R1_KERNEL, MOE_GEMV_W2_COMBINE_MXFP4_R4_KERNEL,
    MOE_GEMV_W2_COMBINE_MXFP4_R8_KERNEL, MOE_GEMV_W2_MXFP4_KERNEL, MOE_GEMV_W2_MXFP4_R1_KERNEL,
    MOE_GEMV_W2_MXFP4_R8_KERNEL, MXFP4_GROUP_SIZE, MXFP4_KERNELS, MXFP4_KERNEL_STEM,
    MXFP4_MATMUL_MMA_BF16_KERNEL, MXFP4_MATMUL_MMA_KERNEL, MXFP4_MATMUL_R1_BF16_KERNEL,
    MXFP4_MATMUL_R1_KERNEL, MXFP4_MATMUL_SKINNY_KERNEL, MXFP4_MATMUL_TENSOR_BF16_KERNEL,
    MXFP4_MATMUL_TENSOR_BF16_M32_KERNEL, MXFP4_MATMUL_TENSOR_BF16_M64_KERNEL,
    MXFP4_MATMUL_TENSOR_KERNEL, MXFP4_MATMUL_TENSOR_M32_KERNEL, MXFP4_MATMUL_TENSOR_M64_KERNEL,
    MXFP4_TENSOR_KERNELS, MXFP4_TENSOR_KERNEL_STEM, MXFP4_ZERO_F32_KERNEL,
};
pub use norm_qk::{
    encode_k_rmsnorm_unit_scale_rope_paged, encode_logit_scale_softcap_f32,
    encode_mul_sigmoid_strided_f32, encode_mul_sigmoid_strided_to_f16,
    encode_qk_rmsnorm_unit_scale_rope_f32, encode_qk_rmsnorm_unit_scale_rope_positions_f32,
    encode_rmsnorm_post_add_f32, encode_rmsnorm_post_add_prenorm_f32,
    encode_rmsnorm_post_add_prenorm_to_f16_f32, encode_rmsnorm_post_add_prenorm_to_f16_g64,
    encode_rmsnorm_post_add_prenorm_to_i8_g64, encode_rmsnorm_unit_f32, required_norm_qk_kernels,
    LogitScaleSoftcapParams, MulSigmoidStridedParams, PagedKRmsNormUnitScaleRopeParams,
    PagedKUnitNormArgs, QkRmsNormUnitScaleRopeParams, RmsNormPostAddParams,
    RmsNormPostAddPrenormF16Params, RmsNormPostAddPrenormG64Params, RmsNormPostAddPrenormParams,
    RmsNormUnitParams, K_RMSNORM_UNIT_SCALE_ROPE_PAGED_BF16_KERNEL,
    K_RMSNORM_UNIT_SCALE_ROPE_PAGED_F32_KERNEL, K_RMSNORM_UNIT_SCALE_ROPE_PAGED_I8_KERNEL,
    LOGIT_SCALE_SOFTCAP_F32_KERNEL, LOGIT_SCALE_SOFTCAP_VEC4_F32_KERNEL,
    MUL_SIGMOID_STRIDED_F32_KERNEL, MUL_SIGMOID_STRIDED_TO_F16_KERNEL, NORM_QK_KERNELS,
    NORM_QK_KERNEL_STEM, QK_RMSNORM_UNIT_SCALE_ROPE_F32_KERNEL, QK_UNIT_NORM_FLAG_ROUND_BF16,
    QK_UNIT_NORM_FLAG_USE_DEPTHS, QK_UNIT_NORM_FLAG_USE_POSITIONS, RMSNORM_POST_ADD_F32_KERNEL,
    RMSNORM_POST_ADD_PRENORM_F32_KERNEL, RMSNORM_POST_ADD_PRENORM_TO_F16_F32_KERNEL,
    RMSNORM_POST_ADD_PRENORM_TO_F16_G64_KERNEL, RMSNORM_POST_ADD_PRENORM_TO_I8_G64_KERNEL,
    RMSNORM_UNIT_F32_KERNEL,
};
pub use q3_moe::{
    encode_moe_q3_g64_single_bucketed_mma, encode_moe_q3_g64_single_bucketed_mma_wave,
    encode_moe_q3_g64_single_bucketed_mma_with_ids, encode_moe_q3_g64_single_bucketed_tensor,
    encode_moe_q3_g64_single_bucketed_tensor_wave,
    encode_moe_q3_g64_single_bucketed_tensor_with_ids, encode_moe_q3_g64_single_indirect_gemv,
    encode_moe_q3_g64_single_indirect_gemv_planned_combine,
    encode_moe_q3_g64_single_indirect_gemv_planned_combine_buffers,
    encode_moe_q3_g64_single_indirect_gemv_wave, encode_moe_q3_g64_single_indirect_gemv_with_ids,
    eval_single_act_f64, moe_q3_g64_w1_tiles_per_expert, moe_q3_g64_w2_combine_tiles_per_expert,
    pack_q3_g64_group, q3_g64_matmul_reference_f64, required_moe_q3_single_kernels,
    unpack_q3_g64_group, MOE_GEMM_W1_SINGLE_Q3_G64_M16_KERNEL,
    MOE_GEMM_W1_SINGLE_Q3_G64_M32_KERNEL, MOE_GEMM_W1_SINGLE_Q3_G64_M64_KERNEL,
    MOE_GEMM_W1_SINGLE_Q3_G64_TENSOR_M16_KERNEL, MOE_GEMM_W1_SINGLE_Q3_G64_TENSOR_M32_KERNEL,
    MOE_GEMM_W1_SINGLE_Q3_G64_TENSOR_M64_KERNEL, MOE_GEMM_W2_Q3_G64_M16_KERNEL,
    MOE_GEMM_W2_Q3_G64_M32_KERNEL, MOE_GEMM_W2_Q3_G64_M64_KERNEL,
    MOE_GEMM_W2_Q3_G64_TENSOR_M16_KERNEL, MOE_GEMM_W2_Q3_G64_TENSOR_M32_KERNEL,
    MOE_GEMM_W2_Q3_G64_TENSOR_M64_KERNEL, MOE_GEMV_W1_SINGLE_Q3_G64_KERNEL,
    MOE_GEMV_W1_SINGLE_Q3_G64_R1_KERNEL, MOE_GEMV_W1_SINGLE_Q3_G64_R4_KERNEL,
    MOE_GEMV_W1_SINGLE_Q3_G64_R8_KERNEL, MOE_GEMV_W2_COMBINE_Q3_G64_KERNEL,
    MOE_GEMV_W2_COMBINE_Q3_G64_R1_KERNEL, MOE_GEMV_W2_COMBINE_Q3_G64_R4_KERNEL,
    MOE_GEMV_W2_COMBINE_Q3_G64_R8_KERNEL, MOE_GEMV_W2_Q3_G64_KERNEL, MOE_GEMV_W2_Q3_G64_R1_KERNEL,
    MOE_GEMV_W2_Q3_G64_R8_KERNEL, MOE_Q3_SINGLE_KERNELS, MOE_Q3_SINGLE_KERNEL_STEM,
    MOE_Q3_SINGLE_TENSOR_KERNELS, MOE_Q3_SINGLE_TENSOR_KERNEL_STEM, Q3_G64_GROUP_SIZE,
    Q3_G64_PACKED_BYTES_PER_GROUP, Q3_G64_WORDS_PER_GROUP, Q3_MOE_ZERO_F32_KERNEL,
};
pub use quant_tensor::{
    encode_add_rmsnorm_to_i8_g64, encode_bf16_add_rmsnorm_fwht32_in_to_i8_g64,
    encode_bf16_add_rmsnorm_to_f16_g64, encode_bf16_add_rmsnorm_to_i8_g64, encode_f32_to_f16_g64,
    encode_f32_to_i8_g32, encode_fwht32_in_to_i8_g32, encode_fwht32_out_split4_f32,
    encode_gdn_bf16_deferred_prep, encode_gdn_bf16_deferred_prep_zskip,
    encode_gdn_bf16_deferred_prep_zskip_at, encode_gdn_bf16_strided_prep,
    encode_gdn_bf16_strided_prep_norm, encode_gdn_bf16_strided_prep_norm_zskip,
    encode_gdn_norm_gate_fwht32_in_to_i8_g64_vec4,
    encode_gdn_norm_gate_fwht32_in_to_i8_g64_vec4_zstrided,
    encode_gdn_norm_gate_to_f16_g64_zstrided, encode_gdn_norm_gate_to_i8_g64,
    encode_gdn_norm_gate_to_i8_g64_zstrided, encode_gdn_norm_sigmoid_to_f16_g64_zstrided,
    encode_gdn_norm_sigmoid_to_i8_g64_zstrided, encode_gdn_wy_tensor_prefill,
    encode_gdn_wy_tensor_prefill_ext, encode_hc_up_gated_mix_w4a16_mxu_m16,
    encode_mul_sigmoid_fwht32_in_to_i8_g64_vec4, encode_mul_sigmoid_to_f16_g64,
    encode_normalize_qk_warp, encode_normalize_qk_warp_any_rows, encode_q4_gemv_mxu,
    encode_q4_gemv_mxu_ext, encode_q4_matmul_w4a16_mxu,
    encode_q4_matmul_w4a16_mxu_gate_up_swiglu_f16, encode_q4_matmul_w4a16_mxu_m16_sk8_part,
    encode_q4_matmul_w4a8_mxu, encode_q4_repack_w4a8_mxu_g32, encode_q4_repack_w4a8_mxu_g64,
    encode_q4_repack_w4a8_mxu_zp_g32, encode_q4_repack_w4a8_mxu_zp_g64,
    encode_q5_matmul_tensor_w5a8_typed, encode_q5_planar_matmul_tensor_w5a8_typed,
    encode_q5_repack_planar_g64, encode_q6_planar_matmul_tensor_w6a8_typed,
    encode_q8_matmul_tensor_w8a8_typed, encode_q8_planar_matmul_tensor_w8a8_typed,
    encode_qgate_split_qknorm_any_rows_f32, encode_qgate_split_qknorm_f32,
    encode_qgate_split_qknorm_rope_f32, encode_qkv_split_qgate_qknorm_bf16,
    encode_qkv_split_qgate_qknorm_rope_bf16, encode_rmsnorm_affine_to_i8_g32,
    encode_rmsnorm_fwht32_in_to_i8_g64_reg, encode_rmsnorm_to_f16_g64, encode_rmsnorm_to_i8_g64,
    encode_split3_bf16_to_f32, encode_split4_bf16_to_f32, encode_swiglu_bf16_to_f16_g64,
    encode_swiglu_concat_bf16_fwht32_in_to_i8_g32, encode_swiglu_concat_bf16_fwht32_in_to_i8_g64,
    encode_swiglu_concat_bf16_gated_to_f16_g64, encode_swiglu_concat_bf16_to_f16_g64,
    encode_swiglu_concat_bf16_to_i8_g64, mxu_q4_bytes, planar_q5_layout, repack_q4_slices_to_mxu,
    repack_q4_zp_slices_to_mxu, repack_q5_to_planar, repack_q6_to_planar, repack_q8_to_planar,
    supports_gdn_wy_tensor_prefill, w4a8_g32_scales_bytes, MxuEpilogue, MxuGroupSize,
    MxuNormShortcut, MxuQ4Weight, MxuSchedule, PlanarQ5Layout, PlanarQ5Weight, PlanarQ6Weight,
    PlanarQ8Weight, CONV1D_SILU_BF16_STRIDED_KERNEL, CONV1D_SILU_PREFILL_VEC4_KERNEL,
    GDN_BF16_DEFERRED_PREP_KERNEL, GDN_NORM_GATE_FWHT32_IN_TO_I8_G64_VEC4_KERNEL,
    GDN_STEP_TREE_WY_DEFERRED_W16_KERNEL, GDN_WY_PREP_TENSOR_C64_KERNEL,
    GDN_WY_SCAN_TENSOR_C64_KERNEL, HC_UP_GATED_MIX_W4A16_MXU_M16_KERNEL,
    MUL_SIGMOID_FWHT32_IN_TO_I8_G64_VEC4_KERNEL, MXU_OUT_BLOCK, NORMALIZE_QK_WARP_KERNEL,
    Q4_GROUP32, Q4_MATMUL_W4A16_MXU_M16_SK8_PART_KERNEL, Q5_MATMUL_TENSOR_W5A8_BF16_KERNEL,
    Q5_MATMUL_TENSOR_W5A8_BF16_M64_KERNEL, Q5_MATMUL_TENSOR_W5A8_KERNEL,
    Q5_MATMUL_TENSOR_W5A8_M64_KERNEL, Q5_PLANAR_MATMUL_TENSOR_W5A8_BF16_KERNEL,
    Q5_PLANAR_MATMUL_TENSOR_W5A8_BF16_M64_KERNEL, Q5_PLANAR_MATMUL_TENSOR_W5A8_KERNEL,
    Q5_PLANAR_MATMUL_TENSOR_W5A8_M64_KERNEL, Q5_REPACK_PLANAR_G64_KERNEL,
    Q6_PLANAR_MATMUL_TENSOR_W6A8_BF16_KERNEL, Q6_PLANAR_MATMUL_TENSOR_W6A8_BF16_M64_KERNEL,
    Q6_PLANAR_MATMUL_TENSOR_W6A8_KERNEL, Q6_PLANAR_MATMUL_TENSOR_W6A8_M64_KERNEL,
    Q6_REPACK_PLANAR_G64_KERNEL, Q8_MATMUL_TENSOR_W8A8_BF16_KERNEL,
    Q8_MATMUL_TENSOR_W8A8_BF16_M64_KERNEL, Q8_MATMUL_TENSOR_W8A8_KERNEL,
    Q8_MATMUL_TENSOR_W8A8_M64_KERNEL, Q8_PLANAR_MATMUL_TENSOR_W8A8_BF16_KERNEL,
    Q8_PLANAR_MATMUL_TENSOR_W8A8_BF16_M64_KERNEL, Q8_PLANAR_MATMUL_TENSOR_W8A8_KERNEL,
    Q8_PLANAR_MATMUL_TENSOR_W8A8_M64_KERNEL, Q8_REPACK_PLANAR_G64_KERNEL,
    QGATE_SPLIT_QKNORM_F32_KERNEL, QKV_SPLIT_QGATE_QKNORM_BF16_KERNEL, QUANT_TENSOR_KERNELS,
    QUANT_TENSOR_KERNEL_STEM, SPLIT3_BF16_TO_F32_KERNEL, SPLIT4_BF16_TO_F32_KERNEL,
    SPLIT_Z_GDN_GATES_BF16_KERNEL, SWIGLU_CONCAT_BF16_GATED_TO_F16_G64_KERNEL,
};
pub use roofline::{derive_spec_max_lanes, RooflineProfile};
pub use swa_attn::{
    encode_kv_compact_tree_ring, encode_kv_rmsnorm_unit_scale_rope_ring, encode_swa_ring_attn,
    encode_swa_ring_attn_prefill_mma_hd128, encode_swa_ring_attn_split_combine,
    encode_swa_ring_attn_split_tensor_bq16_hd128_bf16,
    encode_swa_ring_attn_split_tensor_hd128_bf16, encode_swa_ring_attn_tensor_hd128_bf16,
    encode_swa_ring_attn_tree, encode_swa_ring_attn_tree_auto_bf16,
    encode_swa_ring_attn_tree_split_tensor_hd128_bf16, encode_swa_ring_attn_tree_tensor_hd128_bf16,
    required_swa_attn_kernels, swa_ring_tensor_causal_split_plan, swa_ring_tensor_tree_split_plan,
    SwaRingAttnArgs, SwaRingAttnParams, SwaRingCompactTreeParams, SwaRingDtype, SwaRingKvPrepArgs,
    SwaRingKvPrepParams, SwaRingSplitCombineParams, SwaRingTreeAttnArgs, SwaRingTreeAttnParams,
    SwaRingTreeMasksParams, KV_COMPACT_TREE_RING_BF16_KERNEL, KV_COMPACT_TREE_RING_F32_KERNEL,
    KV_RMSNORM_UNIT_SCALE_ROPE_RING_BF16_KERNEL, KV_RMSNORM_UNIT_SCALE_ROPE_RING_F32_KERNEL,
    SWA_ATTN_KERNELS, SWA_ATTN_KERNEL_STEM, SWA_ATTN_TENSOR_KERNELS, SWA_ATTN_TENSOR_KERNEL_STEM,
    SWA_RING_ATTN_BF16_KERNEL, SWA_RING_ATTN_F32_KERNEL,
    SWA_RING_ATTN_PREFILL_MMA_HD128_BF16_KERNEL, SWA_RING_ATTN_PREFILL_MMA_HD128_F32_KERNEL,
    SWA_RING_ATTN_SPLIT_COMBINE_F32_KERNEL, SWA_RING_ATTN_SPLIT_COMBINE_TO_F16_KERNEL,
    SWA_RING_ATTN_SPLIT_TENSOR_BQ16_HD128_BF16_KERNEL,
    SWA_RING_ATTN_SPLIT_TENSOR_HD128_BF16_KERNEL, SWA_RING_ATTN_TENSOR_HD128_BF16_KERNEL,
    SWA_RING_ATTN_TREE_BF16_KERNEL, SWA_RING_ATTN_TREE_F32_KERNEL,
    SWA_RING_ATTN_TREE_SPLIT_TENSOR_HD128_BF16_KERNEL, SWA_RING_ATTN_TREE_TENSOR_HD128_BF16_KERNEL,
    SWA_RING_FLAG_ROUND_BF16, SWA_RING_FLAG_USE_DEPTHS, SWA_RING_MAX_SPLITS,
    SWA_RING_TENSOR_WAVE_TGS,
};
pub use wide_residual::{
    encode_wide_residual_read, encode_wide_residual_read_rmsnorm,
    encode_wide_residual_read_rmsnorm_to_f16, encode_wide_residual_write,
    encode_wide_residual_write_predicated, encode_wide_residual_write_read_rmsnorm,
    encode_wide_residual_write_read_rmsnorm_predicated, required_wide_residual_kernels,
    wide_residual_read_reference_f64, wide_residual_write_reference_f64, WideResidualShape,
    WIDE_RESIDUAL_KERNELS, WIDE_RESIDUAL_KERNEL_STEM, WIDE_RESIDUAL_READ_F32_KERNEL,
    WIDE_RESIDUAL_READ_RMSNORM_F32_KERNEL, WIDE_RESIDUAL_READ_RMSNORM_TO_F16_KERNEL,
    WIDE_RESIDUAL_WRITE_F32_KERNEL, WIDE_RESIDUAL_WRITE_READ_RMSNORM_F32_KERNEL,
};

pub use crate::kv_pool::{
    encode_cache_write_v_paged_strided_predicated, encode_rope_k_paged_predicated,
};
pub use fused_mlp::{DOWN_ADD_KERNEL, GATE_UP_ACT_KERNEL};
pub use keepalive::{
    ActiveWorkGuard, KEEPALIVE_COMMAND_BUFFER_LABEL, KEEPALIVE_INTERVAL, KEEPALIVE_KERNEL,
    KEEPALIVE_MIN_BUFFER_BYTES,
};
pub use loop_ops::{
    encode_bf16_matmul_f32_mma_r8, required_loop_ops_kernels, BF16_MATMUL_F32_MMA_R8_KERNEL,
};
pub use moe::{
    encode_moe_block_coreset_mask, encode_moe_route_remap_plan_e512,
    encode_moe_route_remap_plan_e512_ws, MoeBlockCoresetLaunch, MoeRouteRemapPlanParams,
    DEFAULT_MOE_CORESET_EPS, MAX_MOE_CORESET_BLOCK_TOKENS, MAX_MOE_CORESET_INLINE_BLOCKS,
    MAX_MOE_CORESET_TOPK, MOE_BLOCK_CORESET_MASK_F32_KERNEL, MOE_CORESET_FLAG_USE_MASK_BUF,
    MOE_ROUTE_REMAP_PLAN_E512_F32_KERNEL,
};
pub use relpos_attention_split::{
    choose_relpos_int8_tensor_splits, encode_relpos_paged_int8_tensor_gqa_split,
    encode_relpos_paged_int8_tensor_gqa_split_batched,
    encode_relpos_paged_int8_tensor_gqa_split_batched_t16_opt,
    encode_relpos_paged_int8_tensor_gqa_split_t16_opt,
    ATTN_RELPOS_PAGED_INT8_TENSOR_GQA_SPLIT_B8_HD128_KERNEL,
    ATTN_RELPOS_PAGED_INT8_TENSOR_GQA_SPLIT_HD128_KERNEL,
    ATTN_RELPOS_PAGED_TREE_INT8_TENSOR_GQA_SPLIT_B8_HD128_KERNEL,
    ATTN_RELPOS_PAGED_TREE_INT8_TENSOR_GQA_SPLIT_HD128_KERNEL, RELPOS_ATTENTION_SPLIT_KERNEL_STEM,
    RELPOS_ATTENTION_SPLIT_TENSOR_KERNELS,
};
pub use relpos_prefill::{
    encode_q5_matmul_tensor, encode_q5_matmul_tensor_f16, Q5_TENSOR_KERNEL, Q5_TENSOR_M64_KERNEL,
};
pub use response_verify::{
    encode_sample_response_penalties, encode_sample_verify_entropy,
    required_response_verify_kernels, verify_entropy_partial_scratch_bytes,
    verify_entropy_tile_count, ResponsePenaltyConfig, ResponsePenaltyLaunch, VerifyAcceptMode,
    VerifyEntropyLaunch, DEFAULT_VERIFY_ENTROPY_DELTA, DEFAULT_VERIFY_ENTROPY_RATIO,
    MAX_RESPONSE_PENALTY_ROWS, MAX_RESPONSE_STOP_TOKENS, MAX_VERIFY_ENTROPY_ROWS,
    MAX_VERIFY_ENTROPY_TILES, RESPONSE_TOKEN_NONE, RESPONSE_VERIFY_KERNELS,
    SAMPLE_RESPONSE_PENALTIES_F32_KERNEL, SAMPLE_VERIFY_ENTROPY_FINAL_F32_KERNEL,
    SAMPLE_VERIFY_ENTROPY_PARTIAL_F32_KERNEL, SAMPLING_KERNEL_STEM, VERIFY_ENTROPY_ELEMS_PER_TILE,
};
pub use state_codec::{
    encode_state_codec_bf16_to_f32, encode_state_codec_dequantize_i8_b32,
    encode_state_codec_f32_to_bf16, encode_state_codec_quantize_i8_b32,
    state_codec_i8_b32_layer_bytes, state_codec_i8_b32_scales_offset, StateCodecShape,
    STATE_CODEC_BLOCK, STATE_CODEC_COPY_F32_KERNEL, STATE_CODEC_DECODE_BF16_KERNEL,
    STATE_CODEC_DEQUANTIZE_I8_B32_KERNEL, STATE_CODEC_ENCODE_BF16_KERNEL, STATE_CODEC_KERNELS,
    STATE_CODEC_QUANTIZE_I8_B32_KERNEL, STATE_CODEC_THREAD_VALUES,
};

/// The padded size of every by-value argument slot these kernels declare.
///
/// Sixteen bytes covers `uint3` and `uint4`, the widest shapes in the kernel
/// library. Every setter below writes its slot through a stack buffer of this
/// size, so no setter can run past it.
const SLOT_BYTES: usize = 16;

/// The simdgroup width every Apple GPU reports.
///
/// A reduction that folds each simdgroup and then combines them only works when
/// the threadgroup is a whole number of them, so [`Encoder::dispatch_threadgroups`]
/// refuses a width that is not.
pub const SIMDGROUP_WIDTH: usize = 32;

/// The largest threadgroup Metal permits on Apple silicon.
pub const MAX_THREADGROUP: usize = 1024;

/// The argument slot a Metal by-value scalar or vector occupies.
///
/// These are Metal's padded slot sizes, not Rust's `size_of`. They differ for
/// three-component vectors: Metal pads `uint3` from twelve bytes to sixteen.
mod slot {
    /// A `uint` or `float` argument.
    pub const SCALAR: usize = 4;
    /// A `uint2` or `float2` argument.
    pub const PAIR: usize = 8;
    /// A `uint3` argument. Padded from twelve bytes.
    pub const TRIPLE: usize = 16;
    /// A `uint4` argument.
    pub const QUAD: usize = 16;
}

/// A stack slot for one by-value argument.
///
/// Sixteen bytes wide and sixteen-byte aligned, so the pointer handed to Metal
/// satisfies the alignment of the widest shape, `uint3`.
#[repr(align(16))]
struct Slot([u8; SLOT_BYTES]);

// `set_slot` hands Metal a pointer to a live, correctly aligned stack slot. It
// relies on Metal copying the bytes during the call, which is what the bound
// argument contract guarantees, so the one remaining `unsafe` in this crate is
// the `contents()` read below.
//
// # Safety
//
// One operation needs `unsafe`, confined to this module behind a checked
// wrapper:
//
// * [`Buffer::read_bytes`] turns Metal's `contents()` pointer into a slice. The
//   caller has waited for the command buffer, and the length is the allocation
//   the buffer was created with.
//
// Everything else is closed ownership. No pointer escapes this module, and
// the workspace `unsafe_code` ban stays in force everywhere else.

use std::cell::Cell;
use std::cell::Ref;
use std::cell::RefCell;
use std::collections::BTreeMap;
use std::collections::HashMap;
use std::ffi::c_void;
use std::ptr::NonNull;
use std::sync::Arc;

use mtl::prelude::{ProtocolObject, Retained};
use mtl::MTLEvent;
use mtl::{
    MTLBarrierScope, MTLBlitCommandEncoder, MTLBuffer, MTLCommandBuffer, MTLCommandBufferExt,
    MTLCommandBufferStatus, MTLCommandEncoder, MTLCommandQueue, MTLComputeCommandEncoder,
    MTLComputePipelineState, MTLDevice, MTLDeviceExt, MTLDispatchType, MTLFunction,
    MTLFunctionConstantValues, MTLLibrary, MTLLibraryExt, MTLResource, MTLResourceOptions,
    MTLResourceUsage, MTLSharedEvent, MTLSize, MTLStorageMode, MetalError,
};

use crate::attribution::{self, KernelFamily, Setting};
use crate::identity::{GpuFamily, GpuIdentity};
use crate::metallib::{
    HALF_MMA_KERNEL_STEM, KERNEL_METALLIB, ROW_KERNEL_STEM, TENSOR_KERNEL_FUNCTIONS,
    TENSOR_KERNEL_STEM, TENSOR_METALLIB,
};
use crate::routing::{
    self, DeviceFacts, KernelOverrides, PrefillAccelerationPlan, RoutingError, RoutingPlan,
};

/// Probe the system default Metal device once at startup and return its frozen
/// prefill acceleration plan.
///
/// Falls back to [`PrefillAccelerationPlan::None`] if no Metal device is
/// available or routing resolution fails.
pub fn system_prefill_acceleration(disable_ane_accelerate: bool) -> PrefillAccelerationPlan {
    if disable_ane_accelerate {
        return PrefillAccelerationPlan::None;
    }
    crate::runtime::ensure_agx_watchdog_env();
    let Some(metal) = <dyn MTLDevice>::system_default() else {
        return PrefillAccelerationPlan::None;
    };
    let identity = GpuIdentity::from_device(&metal).ok();
    routing::process_plan(DeviceFacts::from_identity(identity.as_ref()))
        .map_or(PrefillAccelerationPlan::None, |plan| {
            plan.prefill_acceleration(false)
        })
}

/// The label the debug layer carries on every command buffer.
pub const COMMAND_BUFFER_LABEL: &str = "genie.inference";

/// The label the debug layer carries on a buffer copy.
pub const COPY_COMMAND_BUFFER_LABEL: &str = "genie.copy";

/// What one completed buffer copy cost on the device.
#[derive(Debug, Clone, Copy)]
pub struct CopyTiming {
    /// The GPU start time the command buffer reports, in seconds.
    pub gpu_start_seconds: f64,
    /// The GPU end time the command buffer reports, in seconds.
    pub gpu_end_seconds: f64,
    /// The host wall-clock time around commit and completion, in seconds.
    pub host_seconds: f64,
}

/// Why a device operation could not be completed.
#[derive(Debug)]
pub enum GpuError {
    /// No default Metal device is available.
    NoDevice,
    /// The committed metallib could not be loaded.
    Library(MetalError),
    /// A named kernel is not in the committed library.
    MissingKernel(String),
    /// A kernel could not be compiled into a pipeline.
    Pipeline { kernel: String, source: MetalError },
    /// The device refused a buffer.
    Buffer(MetalError),
    /// The device failed to allocate or wrap a Metal buffer (typically UMA/GPU OOM).
    AllocationFailed { bytes: usize },
    /// The device refused a command queue or command buffer.
    Command(MetalError),
    /// A pipeline could not be encoded.
    Encode(String),
    /// A readback asked for more bytes than the buffer holds.
    ReadbackTooLarge { wanted: usize, available: usize },
    /// A write asked for more bytes than the buffer holds.
    WriteTooLarge { wanted: usize, available: usize },
    /// A byte range left the allocation it was addressed against.
    RangeOutOfBounds {
        offset: usize,
        len: usize,
        available: usize,
    },
    /// A sampling step masked out every candidate.
    NoCandidates,
    /// A threadgroup shape a kernel cannot be dispatched with.
    ThreadgroupShape { kernel: String, threads: usize },
    /// The routing could not be resolved.
    Routing(RoutingError),
}

impl std::fmt::Display for GpuError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::NoDevice => write!(formatter, "no default Metal device on this machine"),
            Self::Library(error) => write!(formatter, "cannot load the kernel library: {error}"),
            Self::MissingKernel(name) => write!(formatter, "the kernel library has no '{name}'"),
            Self::Pipeline { kernel, source } => {
                write!(formatter, "cannot compile kernel '{kernel}': {source}")
            }
            Self::Buffer(error) => write!(formatter, "cannot allocate a buffer: {error}"),
            Self::AllocationFailed { bytes } => write!(
                formatter,
                "cannot allocate a {bytes}-byte Metal buffer (insufficient GPU/UMA memory)"
            ),
            Self::Command(error) => write!(formatter, "cannot encode or commit work: {error}"),
            Self::Encode(reason) => write!(formatter, "cannot encode work: {reason}"),
            Self::ReadbackTooLarge { wanted, available } => write!(
                formatter,
                "readback wants {wanted} bytes but the buffer holds {available}"
            ),
            Self::WriteTooLarge { wanted, available } => write!(
                formatter,
                "write wants {wanted} bytes but the buffer holds {available}"
            ),
            Self::RangeOutOfBounds {
                offset,
                len,
                available,
            } => write!(
                formatter,
                "the range starting at {offset} and running {len} bytes leaves a \
                 buffer of {available} bytes"
            ),
            Self::NoCandidates => write!(
                formatter,
                "no token survived the banned set and the sampling filters"
            ),
            Self::ThreadgroupShape { kernel, threads } => write!(
                formatter,
                "kernel '{kernel}' needs a threadgroup of a non-zero multiple of {SIMDGROUP_WIDTH} \
                 threads up to {MAX_THREADGROUP}, got {threads}"
            ),
            Self::Routing(error) => {
                write!(formatter, "cannot resolve the routing: {error}")
            }
        }
    }
}

impl std::error::Error for GpuError {}

impl From<MetalError> for GpuError {
    fn from(error: MetalError) -> Self {
        Self::Buffer(error)
    }
}

/// A byte range that lies inside one allocation.
///
/// The check is separated from the buffer it guards so that a caller can reason
/// about overflow and out-of-bounds without a device: the rule is that
/// `start + len` must not overflow and must not exceed `available`, and that is
/// a fact about three integers rather than about Metal.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Range {
    start: usize,
    end: usize,
}

impl Range {
    /// Check `offset .. offset + len` against an allocation of `available`.
    ///
    /// # Errors
    ///
    /// Returns [`GpuError::RangeOutOfBounds`] when the addition would overflow
    /// or when the range would run past the allocation. Overflow is refused for
    /// its own sake: a wrapped sum is small enough to pass a bounds test and
    /// still point outside the buffer.
    pub fn check(offset: usize, len: usize, available: usize) -> Result<Self, GpuError> {
        let Some(end) = offset.checked_add(len) else {
            return Err(GpuError::RangeOutOfBounds {
                offset,
                len,
                available,
            });
        };
        if end > available {
            return Err(GpuError::RangeOutOfBounds {
                offset,
                len,
                available,
            });
        }
        Ok(Self { start: offset, end })
    }

    /// The first byte the range covers.
    pub fn start(&self) -> usize {
        self.start
    }

    /// One past the last byte the range covers.
    pub fn end(&self) -> usize {
        self.end
    }

    /// How many bytes the range covers.
    pub fn len(&self) -> usize {
        self.end - self.start
    }

    /// Whether the range covers nothing. A zero-length range is in bounds at
    /// any offset up to and including `available`.
    pub fn is_empty(&self) -> bool {
        self.start == self.end
    }
}

/// A device buffer or a bounded view of one.
#[derive(Clone)]
pub struct Buffer {
    inner: Retained<ProtocolObject<dyn MTLBuffer>>,
    span: Range,
    _keepalive: Option<Arc<keepalive::TrackedBuffer>>,
}

impl std::fmt::Debug for Buffer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Buffer")
            .field("offset", &self.span.start())
            .field("len", &self.span.len())
            .finish()
    }
}

impl Buffer {
    /// Whether this buffer uses `MTLResourceStorageModePrivate` (GPU-only,
    /// not CPU-mapped and excluded from host process RSS).
    pub fn is_private(&self) -> bool {
        self.inner.storage_mode() == MTLStorageMode::Private
    }

    /// Share a checked span of complete FP32 rows, relative to this buffer.
    ///
    /// A view aliases its parent. Host reads and writes, copies and bindings
    /// use the view's start. The usual synchronization rules apply to aliases.
    ///
    /// # Errors
    ///
    /// Returns an error for zero rows or width, arithmetic overflow, or a span
    /// that leaves this buffer.
    pub fn f32_rows(&self, first: usize, rows: usize, width: usize) -> Result<Self, GpuError> {
        Ok(Self {
            span: f32_row_span(self.span, first, rows, width)?,
            inner: self.inner.clone(),
            _keepalive: self._keepalive.clone(),
        })
    }

    /// Share a checked byte range relative to this buffer.
    pub fn byte_slice(&self, offset: usize, len: usize) -> Result<Self, GpuError> {
        let relative = Range::check(offset, len, self.span.len())?;
        Ok(Self {
            span: Range {
                start: self.span.start() + relative.start(),
                end: self.span.start() + relative.end(),
            },
            inner: self.inner.clone(),
            _keepalive: self._keepalive.clone(),
        })
    }

    fn contents(&self) -> *mut u8 {
        self.inner
            .contents()
            .as_ptr()
            .cast::<u8>()
            .wrapping_add(self.span.start())
    }

    /// Raw pointer to the start of this shared buffer view for intra-crate
    /// zero-copy page pool slicing.
    pub(crate) fn contents_ptr(&self) -> *mut u8 {
        self.contents()
    }

    /// Byte offset of this view from the start of [`Buffer::raw_buffer`].
    pub(crate) fn span_offset(&self) -> usize {
        self.span.start()
    }

    /// The raw buffer behind this view.
    ///
    /// The bitwise pins run a frozen metallib's function beside the
    /// committed one, and a frozen pipeline binds the same buffers through
    /// its own encoder. Everything else about a buffer stays behind this
    /// module's checked surface, so the pin's harness binds and the module
    /// still reads and writes.
    #[doc(hidden)]
    pub fn raw_buffer(&self) -> &ProtocolObject<dyn MTLBuffer> {
        &self.inner
    }

    /// Raw `MTLBuffer` pointer identity for `use_resource` deduplication.
    pub(crate) fn raw_ptr(&self) -> usize {
        Retained::as_ptr(&self.inner) as usize
    }

    /// The byte length exposed by this buffer.
    pub fn len(&self) -> usize {
        self.span.len()
    }

    /// The byte offset into the underlying Metal buffer allocation.
    pub(crate) fn byte_offset(&self) -> usize {
        self.span.start()
    }

    /// Whether the buffer holds no bytes at all.
    pub fn is_empty(&self) -> bool {
        self.span.is_empty()
    }

    /// Whether two buffer views alias overlapping byte ranges of the same `MTLBuffer`.
    pub fn overlaps(&self, other: &Self) -> bool {
        if self.raw_ptr() != other.raw_ptr() {
            return false;
        }
        let a_start = self.byte_offset();
        let a_end = a_start + self.len();
        let b_start = other.byte_offset();
        let b_end = b_start + other.len();
        a_start < b_end && b_start < a_end
    }

    /// Write little-endian `u32` values into the buffer's storage.
    ///
    /// A shared buffer's storage is host-visible, so the caller can fill it
    /// after encoding but before the command buffer is committed. The write is
    /// length-checked against the allocation, so it cannot run past the end.
    ///
    /// # Errors
    ///
    /// Returns [`GpuError::WriteTooLarge`] when the values do not fit.
    pub fn write_u32(&mut self, values: &[u32]) -> Result<(), GpuError> {
        if values.len() * 4 > self.len() {
            return Err(GpuError::WriteTooLarge {
                wanted: values.len() * 4,
                available: self.len(),
            });
        }
        let destination = self.contents();
        let mut written = 0usize;
        for value in values {
            let bytes = value.to_le_bytes();
            // SAFETY: `written + 4 <= values.len() * 4`, which the length check
            // above proved fits inside the buffer's span.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    bytes.as_ptr(),
                    destination.add(written),
                    bytes.len(),
                );
            }
            written += bytes.len();
        }
        Ok(())
    }

    /// Zero this buffer's span.
    ///
    /// The engine uses this to clear the caches between requests. The write
    /// is against the buffer's span, and no command buffer may be
    /// in flight, which is the case whenever a request is being reset.
    pub fn zero(&mut self) {
        let destination = self.contents();
        // SAFETY: `destination` starts the checked span of `self.len()` bytes.
        // Shared storage is host-writable, and the caller
        // resets only between requests, so the device is not reading it.
        unsafe {
            std::ptr::write_bytes(destination, 0, self.len());
        }
    }

    /// Write little-endian `f32` values into the buffer's storage.
    ///
    /// This is the counterpart of [`Buffer::write_u32`] for the buffers a
    /// kernel reads as floats, such as a seed or a bracket endpoint.
    ///
    /// # Errors
    ///
    /// Returns [`GpuError::WriteTooLarge`] when the values do not fit.
    pub fn write_f32(&mut self, values: &[f32]) -> Result<(), GpuError> {
        let byte_len = std::mem::size_of_val(values);
        if byte_len > self.len() {
            return Err(GpuError::WriteTooLarge {
                wanted: byte_len,
                available: self.len(),
            });
        }
        #[cfg(target_endian = "little")]
        {
            if byte_len > 0 {
                let destination = self.contents();
                // SAFETY: `values` is a valid contiguous slice of `byte_len`
                // little-endian bytes and `byte_len <= self.len()`.
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        values.as_ptr().cast::<u8>(),
                        destination,
                        byte_len,
                    );
                }
            }
            Ok(())
        }
        #[cfg(not(target_endian = "little"))]
        {
            let bytes: Vec<u8> = values
                .iter()
                .flat_map(|value| value.to_le_bytes())
                .collect();
            self.write_bytes(&bytes)
        }
    }

    /// Write raw bytes into the buffer's storage.
    ///
    /// A shared buffer's storage is host-visible, so the caller can fill it
    /// after encoding but before the command buffer is committed. The write is
    /// length-checked against the allocation, so it cannot run past the end.
    ///
    /// # Errors
    ///
    /// Returns [`GpuError::WriteTooLarge`] when the bytes do not fit.
    pub fn write_bytes(&mut self, bytes: &[u8]) -> Result<(), GpuError> {
        if self.is_private() {
            return Err(GpuError::Encode(
                "cannot CPU-write a StorageModePrivate Metal buffer".to_string(),
            ));
        }
        if bytes.len() > self.len() {
            return Err(GpuError::WriteTooLarge {
                wanted: bytes.len(),
                available: self.len(),
            });
        }
        let destination = self.contents();
        // SAFETY: The length check proves the write fits in the buffer's span.
        unsafe {
            std::ptr::copy_nonoverlapping(bytes.as_ptr(), destination, bytes.len());
        }
        Ok(())
    }

    /// Borrow the whole buffer's raw host-visible bytes without allocating.
    ///
    /// The caller must have committed and waited on any GPU work that writes
    /// this buffer before reading the returned slice.
    pub fn as_bytes(&self) -> &[u8] {
        assert!(
            !self.is_private(),
            "cannot CPU-read a StorageModePrivate Metal buffer"
        );
        // SAFETY: `contents` is the buffer's own storage, which outlives the
        // returned borrow because `&self` is held. Shared storage is
        // host-readable once the GPU command buffer completes.
        unsafe { std::slice::from_raw_parts(self.contents(), self.len()) }
    }

    /// Borrow the whole buffer's host-visible bytes mutably without allocating.
    ///
    /// # Errors
    ///
    /// Returns [`GpuError::Encode`] when called on a `StorageModePrivate` buffer.
    pub fn as_mut_bytes(&mut self) -> Result<&mut [u8], GpuError> {
        if self.is_private() {
            return Err(GpuError::Encode(
                "cannot CPU-write a StorageModePrivate Metal buffer".to_string(),
            ));
        }
        // SAFETY: `contents` points to `self.len()` host-visible bytes for a
        // non-private buffer, and `&mut self` guarantees exclusive CPU access.
        Ok(unsafe { std::slice::from_raw_parts_mut(self.contents(), self.len()) })
    }

    /// Read the whole buffer back as its raw bytes.
    ///
    /// The caller must have committed and waited. The slice covers this
    /// buffer's checked span.
    pub fn read_bytes(&self) -> Vec<u8> {
        self.as_bytes().to_vec()
    }

    /// Read one byte range relative to this buffer.
    ///
    /// A shared buffer's storage is host-visible, so a range of it can be read
    /// without a GPU round trip. That is what a prefix cache needs: a stored
    /// page is a range of a buffer that is far longer than the page, and
    /// reading the whole allocation instead would copy every token the context
    /// could ever hold.
    ///
    /// The caller must have committed and waited on any work that touches this
    /// buffer. The range is checked before any pointer arithmetic, so it can
    /// never read outside the allocation, and a zero-length range returns
    /// without forming a slice at all rather than forming one from a pointer
    /// that has no bytes behind it.
    ///
    /// # Errors
    ///
    /// Returns [`GpuError::RangeOutOfBounds`] when the range overflows its
    /// offset sum or runs past the end of the allocation.
    pub fn read_range(&self, offset: usize, len: usize) -> Result<Vec<u8>, GpuError> {
        if self.is_private() {
            return Err(GpuError::Encode(
                "cannot CPU-read a StorageModePrivate Metal buffer".to_string(),
            ));
        }
        let range = Range::check(offset, len, self.len())?;
        if range.is_empty() {
            return Ok(Vec::new());
        }
        let base = self.contents();
        // SAFETY: The non-empty range lies inside the buffer's checked span.
        // Shared storage is host-readable and the GPU has
        // flushed to it once the caller's command buffer completed, which the
        // caller guarantees before calling.
        let slice = unsafe { std::slice::from_raw_parts(base.add(range.start()), len) };
        Ok(slice.to_vec())
    }

    /// Write raw bytes into one byte range relative to this buffer.
    ///
    /// This is the counterpart of [`Buffer::read_range`], and it carries the
    /// same caller contract: the buffer is shared and host-writable, and the
    /// caller guarantees that no committed command buffer is still reading the
    /// range. The bytes are moved bit for bit; nothing interprets or combines
    /// them, because a payload that has to survive a round trip through host
    /// storage has to come back as the bytes that went in.
    ///
    /// # Errors
    ///
    /// Returns [`GpuError::RangeOutOfBounds`] when the range overflows its
    /// offset sum or runs past the end of the allocation.
    pub fn write_range(&mut self, offset: usize, bytes: &[u8]) -> Result<(), GpuError> {
        if self.is_private() {
            return Err(GpuError::Encode(
                "cannot CPU-write a StorageModePrivate Metal buffer".to_string(),
            ));
        }
        let range = Range::check(offset, bytes.len(), self.len())?;
        if range.is_empty() {
            return Ok(());
        }
        let destination = self.contents();
        // SAFETY: The write fits inside the buffer's checked span.
        // The two ranges cannot overlap because `bytes` is
        // a separate borrow the caller does not share with this buffer.
        unsafe {
            std::ptr::copy_nonoverlapping(
                bytes.as_ptr(),
                destination.add(range.start()),
                bytes.len(),
            );
        }
        Ok(())
    }

    /// Read the whole buffer back as `f32` values.
    ///
    /// The bytes are decoded one at a time, so no alignment assumption is made
    /// about Metal's storage and no bit pattern outside the real allocation is
    /// ever reinterpreted as a value.
    ///
    /// # Errors
    ///
    /// Returns [`GpuError::ReadbackTooLarge`] when the buffer's span is not a
    /// whole number of `f32` values.
    pub fn read_f32(&self) -> Result<Vec<f32>, GpuError> {
        let bytes = self.read_bytes();
        if !bytes.len().is_multiple_of(4) {
            return Err(GpuError::ReadbackTooLarge {
                wanted: bytes.len() - bytes.len() % 4,
                available: bytes.len(),
            });
        }
        Ok(bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|word| f32::from_le_bytes([word[0], word[1], word[2], word[3]]))
            .collect())
    }

    /// Read `count` `f32` elements starting at `offset_bytes` in a single copy
    /// without allocating an intermediate `Vec<u8>`.
    pub fn read_range_f32(&self, offset_bytes: usize, count: usize) -> Result<Vec<f32>, GpuError> {
        let byte_len = count
            .checked_mul(size_of::<f32>())
            .ok_or(GpuError::RangeOutOfBounds {
                offset: offset_bytes,
                len: usize::MAX,
                available: self.len(),
            })?;
        let range = Range::check(offset_bytes, byte_len, self.len())?;
        if range.is_empty() {
            return Ok(Vec::new());
        }
        let src = self.contents();
        #[cfg(target_endian = "little")]
        {
            let mut out: Vec<f32> = Vec::with_capacity(count);
            // SAFETY: `range` was checked against `self.len()`, `out` has capacity for
            // `count` `f32` elements (`byte_len` bytes), and `src` does not alias `out`.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    src.add(range.start()),
                    out.as_mut_ptr().cast::<u8>(),
                    byte_len,
                );
                out.set_len(count);
            }
            Ok(out)
        }
        #[cfg(not(target_endian = "little"))]
        {
            let mut out = vec![0.0f32; count];
            // SAFETY: `range` was checked against `self.len()`.
            let bytes = unsafe { std::slice::from_raw_parts(src.add(range.start()), byte_len) };
            for (dst, &chunk) in out.iter_mut().zip(bytes.as_chunks::<4>().0) {
                *dst = f32::from_le_bytes(chunk);
            }
            Ok(out)
        }
    }

    /// Read the whole buffer back as `u32` values.
    ///
    /// # Errors
    ///
    /// Returns [`GpuError::ReadbackTooLarge`] when the allocation is not a
    /// whole number of `u32` values.
    pub fn read_u32(&self) -> Result<Vec<u32>, GpuError> {
        let bytes = self.read_bytes();
        if !bytes.len().is_multiple_of(4) {
            return Err(GpuError::ReadbackTooLarge {
                wanted: bytes.len() - bytes.len() % 4,
                available: bytes.len(),
            });
        }
        Ok(bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|word| u32::from_le_bytes([word[0], word[1], word[2], word[3]]))
            .collect())
    }
}

fn f32_row_span(parent: Range, first: usize, rows: usize, width: usize) -> Result<Range, GpuError> {
    if rows == 0 || width == 0 {
        return Err(GpuError::Encode(
            "an FP32 row view needs nonzero rows and width".into(),
        ));
    }
    let overflow = || GpuError::Encode("FP32 row span overflow".into());
    let stride = width.checked_mul(size_of::<f32>()).ok_or_else(overflow)?;
    let offset = first.checked_mul(stride).ok_or_else(overflow)?;
    let len = rows.checked_mul(stride).ok_or_else(overflow)?;
    let relative = Range::check(offset, len, parent.len())?;
    // Both relative endpoints fit in the parent, including when nested.
    Ok(Range {
        start: parent.start() + relative.start(),
        end: parent.start() + relative.end(),
    })
}

/// The device, its command queue, and every kernel the engine dispatches.
pub struct Device {
    metal: Retained<ProtocolObject<dyn MTLDevice>>,
    queue: Retained<ProtocolObject<dyn MTLCommandQueue>>,
    library: Retained<ProtocolObject<dyn MTLLibrary>>,
    #[allow(clippy::type_complexity)]
    pipelines: HashMap<&'static str, Retained<ProtocolObject<dyn MTLComputePipelineState>>>,
    /// The device's identity, when it could be read.
    ///
    /// The identity carries the chip's own generation and the Metal version
    /// beside the family, and the routing asks for all three. It is absent
    /// when the identity could not be read, and a device without an identity
    /// is a device the routing resolves to the shipped kernels.
    identity: Option<GpuIdentity>,
    /// The routing plan, resolved once and held for the life of the process.
    ///
    /// The plan says which kernel file serves each family on this device. It
    /// is resolved when the device opens and is never resolved again, so
    /// every request the process serves is routed the same way.
    routing: &'static RoutingPlan,
    /// Chip-agnostic capability overrides from `GENIE_KERNEL_DISABLE`.
    overrides: KernelOverrides,
    /// Resident buffer registry and optional background GPU keep-alive thread.
    keepalive: keepalive::KeepAliveController,
    /// Lazily allocated Split-KV scratch `(partial_v, partial_ml)` for Metal 4
    /// `dflash_draft_attention_bf16_tensor_gqa4_split_hd128`.
    draft_attn_split_scratch: std::sync::OnceLock<(Buffer, Buffer)>,
    /// Grow-only cached Split-KV scratch `(partial_out, partial_stats)` for
    /// Metal 4 `attn_paged_gqa_sparse_tensor_hd{128,256}_{bf16,int8}`.
    paged_gqa_split_scratch: std::sync::Mutex<Option<(Buffer, Buffer)>>,
    /// Permanent 4-byte zero buffer (`0u32`) used as default no-abort flag for
    /// predicated state-mutating kernels.
    zero_u32_buf: Buffer,
}

#[cfg(feature = "acceptance")]
impl Device {
    /// The raw device handle, for a caller that needs a capability this module
    /// does not wrap.
    ///
    /// Acceptance-only, and only so raw Metal inspection can run without
    /// widening this module's public surface.
    pub fn raw(&self) -> &ProtocolObject<dyn MTLDevice> {
        &self.metal
    }
}

impl Device {
    /// What the device has allocated right now, in bytes (`MTLDevice::currentAllocatedSize`).
    ///
    /// **A current sample, never a peak.** `currentAllocatedSize` reports what is
    /// live at the moment it is read; allocations already released are gone from
    /// it. Used both for live wireable UMA headroom sensing and acceptance probes.
    pub fn current_allocated_bytes(&self) -> usize {
        self.metal.current_allocated_size()
    }

    /// Raw Metal device handle for crate-internal subsystems.
    pub(crate) fn raw_device(&self) -> &ProtocolObject<dyn MTLDevice> {
        &self.metal
    }

    /// Open the default device and compile the committed kernel library.
    ///
    /// Requested kernels and their dependencies compile eagerly, so a missing
    /// or broken entry is reported at load time.
    pub fn open(kernels: &[&'static str]) -> Result<Self, GpuError> {
        crate::runtime::ensure_agx_watchdog_env();
        let metal = <dyn MTLDevice>::system_default().ok_or(GpuError::NoDevice)?;
        let queue = metal.new_command_queue().ok_or(GpuError::NoDevice)?;
        let library = metal
            .new_library_with_data(KERNEL_METALLIB)
            .map_err(GpuError::Library)?;

        // The device's identity, read once. The selection table routes by the
        // chip and the Metal version, and the identity is what resolves a
        // device to them: it takes the highest family the device reports, the
        // highest architecture family, and the highest Metal version family.
        let identity = GpuIdentity::from_device(&metal).ok();

        // The routing is resolved here, once, and held for the life of the
        // process. The plan says which kernel file serves each family on this
        // device, and every request the process serves is routed the same way.
        //
        // The resolution is over the device's own facts, so a device the
        // selection table does not name resolves by the fallback rather than
        // by nothing.
        let routing = routing::process_plan(DeviceFacts::from_identity(identity.as_ref()))
            .map_err(GpuError::Routing)?;

        // The tensor library is loaded only by a device the routing resolves
        // to the kernel it carries. The kernel needs the Metal 4 tensor
        // operations, so a device without the M5's matrix units never loads a
        // library that holds it: the driver compiles a library's functions
        // when the library is loaded, and one it cannot compile could take the
        // whole library with it.
        let tensor_library = if routing.runs(TENSOR_KERNEL_STEM) {
            Some(
                metal
                    .new_library_with_data(TENSOR_METALLIB)
                    .map_err(GpuError::Library)?,
            )
        } else {
            None
        };

        // The half wrapper needs the scalar PSO for a one-row partial output
        // tile and the narrow PSO for a multi-row one. A kernel the caller
        // already asked for is not prepared twice.
        let mut wrapper_fallbacks: Vec<&'static str> = Vec::new();
        if kernels.contains(&Q4_HALF_MMA_KERNEL) || kernels.contains(&Q4_HALF_MMA_WIDE_KERNEL) {
            for name in [
                Q4_SCALAR_KERNEL,
                Q4_NARROW_KERNEL,
                MMA_F32_TO_F16_KERNEL,
                Q4_HALF_MMA_WIDE_KERNEL,
                Q4_HALF_MMA_WIDE_BF16_KERNEL,
            ] {
                if !kernels.contains(&name) {
                    wrapper_fallbacks.push(name);
                }
            }
        }
        if kernels.contains(&Q4_ROW_GROUP_KERNEL) {
            for &name in Q4_DECODE_PAIR_KERNELS {
                if !kernels.contains(&name) {
                    wrapper_fallbacks.push(name);
                }
            }
        }
        if kernels.contains(&Q4_ROW_KERNEL) || kernels.contains(&Q4_ROW_GROUP_KERNEL) {
            for &name in [Q4_ROW_KERNEL, Q4_ROW_GROUP_KERNEL]
                .iter()
                .chain(Q4_SKINNY_KERNELS.iter())
                .chain(Q4_DECODE_R2_KERNELS.iter())
            {
                if !kernels.contains(&name) && !wrapper_fallbacks.contains(&name) {
                    wrapper_fallbacks.push(name);
                }
            }
        }
        if kernels.contains(&RMSNORM_KERNEL) {
            for &name in &[
                RMSNORM_TO_F16_KERNEL,
                RMSNORM_TO_F16_ROWSUMS_KERNEL,
                ADD_RMSNORM_TO_F16_ROWSUMS_KERNEL,
                ADD_RMSNORM_SPLITK4_TO_F16_ROWSUMS_KERNEL,
                ADD_SPLITK4_KERNEL,
            ] {
                if !kernels.contains(&name) && !wrapper_fallbacks.contains(&name) {
                    wrapper_fallbacks.push(name);
                }
            }
        }
        if kernels.contains(&BF16_TILE_PARTIAL_KERNEL)
            || kernels.contains(&crate::dflash::BF16_KERNEL)
            || kernels.contains(&BF16_ROW_KERNEL)
        {
            for &name in &[
                BF16_ROW_KERNEL,
                BF16_ROW_PAIR_KERNEL,
                BF16_ROW_TRIPLE_KERNEL,
                BF16_ROW_QUAD_KERNEL,
                BF16_MMA_KERNEL,
                BF16_SPLITK_PARTIAL_KERNEL,
                BF16_SPLITK_REDUCE_KERNEL,
                BF16_TENSOR_KERNEL,
                BF16_TENSOR_M32_KERNEL,
                BF16_TENSOR_BIAS_BF16_KERNEL,
                BF16_TENSOR_BIAS_F32_KERNEL,
                BF16_TENSOR_BIAS_RESIDUAL_F32_KERNEL,
                BF16_TENSOR_BIAS_SCALED_RESIDUAL_F32_KERNEL,
                BF16_TENSOR_BIAS_GELU_TANH_BF16_KERNEL,
                BF16_TENSOR_BIAS_GELU_ERF_BF16_KERNEL,
                F32_TO_BF16_KERNEL,
            ] {
                if !kernels.contains(&name) && !wrapper_fallbacks.contains(&name) {
                    wrapper_fallbacks.push(name);
                }
            }
        }
        if kernels.contains(&Q4_TENSOR_KERNEL)
            || kernels.contains(&Q6_TENSOR_KERNEL)
            || kernels.contains(&Q8_TENSOR_KERNEL)
            || kernels.contains(&crate::dflash::BF16_KERNEL)
        {
            for &name in [
                Q4_TENSOR_KERNEL,
                Q4_TENSOR_BF16_KERNEL,
                Q4_TENSOR_M64_KERNEL,
                Q4_TENSOR_BF16_M64_KERNEL,
                Q4_TENSOR_M32_KERNEL,
                Q4_TENSOR_BF16_M32_KERNEL,
                relpos_prefill::Q5_TENSOR_KERNEL,
                relpos_prefill::Q5_TENSOR_M64_KERNEL,
                Q6_TENSOR_KERNEL,
                Q6_TENSOR_M64_KERNEL,
                Q6_TENSOR_M32_KERNEL,
                Q6_TENSOR_SPLIT5_KERNEL,
                Q6_TENSOR_SPLIT5_M64_KERNEL,
                Q6_TENSOR_SPLIT5_M32_KERNEL,
                Q6_TENSOR_W6A8_KERNEL,
                Q6_TENSOR_W6A8_SPLIT5_KERNEL,
                Q8_TENSOR_KERNEL,
                Q8_TENSOR_M64_KERNEL,
                Q8_TENSOR_M32_KERNEL,
                BF16_F16A_TENSOR_KERNEL,
                BF16_F16A_TENSOR_M64_KERNEL,
                BF16_F16A_TENSOR_SK4_M16_KERNEL,
                BF16_F16A_TENSOR_SK4_R8_KERNEL,
                BF16_F16A_TENSOR_SK4_N32_M16_KERNEL,
                BF16_F16A_TENSOR_SK4_N32_R32_KERNEL,
                BF16_F16A_TENSOR_SK8_R8_KERNEL,
                BF16_F16A_TENSOR_SK8_N32_M16_KERNEL,
                BF16_F16A_TENSOR_SK8_N32_R32_KERNEL,
                BF16_F16A_GATE_UP_SWIGLU_GATED_TENSOR_SK8_M16_TO_F16_KERNEL,
                moe::HC_UP_GATED_MIX_Q8_G64_R32_KERNEL,
                BF16_F32A_TENSOR_S16_KERNEL,
                BF16_TENSOR_KERNEL,
                BF16_TENSOR_M32_KERNEL,
                BF16_BFLOAT_MMA_KERNEL,
                F32_TO_F16_KERNEL,
                F32_TO_BF16_KERNEL,
                F32_TO_I8_G64_KERNEL,
                BF16_TO_I8_G64_KERNEL,
                SWIGLU_F32_TO_I8_G64_KERNEL,
                SWIGLU_BF16_TO_I8_G64_KERNEL,
                MUL_SIGMOID_TO_I8_G64_KERNEL,
                Q4_TENSOR_W4A8_KERNEL,
                Q4_TENSOR_W4A8_BF16_KERNEL,
                Q4_TENSOR_W4A8_M64_KERNEL,
                Q4_TENSOR_W4A8_BF16_M64_KERNEL,
                Q4_TENSOR_W4A8_M32_KERNEL,
                Q4_TENSOR_W4A8_BF16_M32_KERNEL,
            ]
            .iter()
            .chain(Q4_F16_FUSED_KERNELS.iter())
            .chain(PAGED_PREFILL_TENSOR_BF16_KERNELS.iter())
            .chain(QUANT_TENSOR_KERNELS.iter())
            {
                if !kernels.contains(&name) && !wrapper_fallbacks.contains(&name) {
                    wrapper_fallbacks.push(name);
                }
            }
        }
        if kernels.contains(&"attn_relpos_f32") {
            for &name in &[
                relpos_prefill::ATTN_RELPOS_MMA_HD128_KERNEL,
                relpos_prefill::ATTN_RELPOS_MMA_GQA_BQ8_B8_HD128_KERNEL,
                relpos_prefill::ATTN_RELPOS_PAGED_MMA_HD128_KERNEL,
                relpos_prefill::ATTN_RELPOS_PAGED_MMA_GQA_BQ8_B8_HD128_KERNEL,
                relpos_prefill::ATTN_RELPOS_TENSOR_HD128_KERNEL,
                relpos_prefill::ATTN_RELPOS_PAGED_TENSOR_HD128_KERNEL,
                relpos_prefill::ATTN_RELPOS_PAGED_TENSOR_GQA2_HD128_KERNEL,
                relpos_prefill::ATTN_RELPOS_PAGED_TENSOR_GQA_SPLIT_HD128_KERNEL,
                relpos_prefill::ATTN_RELPOS_PAGED_TREE_TENSOR_GQA_SPLIT_HD128_KERNEL,
                relpos_prefill::ATTN_RELPOS_PAGED_BF16_TENSOR_GQA_SPLIT_PREFIX_HD128_KERNEL,
                relpos_prefill::ATTN_RELPOS_PAGED_BF16_TENSOR_GQA64_SPLIT_HD128_KERNEL,
                relpos_prefill::ATTN_RELPOS_PAGED_TREE_BF16_TENSOR_GQA64_SPLIT_HD128_KERNEL,
                relpos_prefill::ATTN_RELPOS_PAGED_BF16_TENSOR_GQA64_SPLIT_PREFIX_HD128_KERNEL,
                relpos_prefill::ATTN_RELPOS_PAGED_BF16_TENSOR_GQA128_SPLIT_PREFIX_HD128_KERNEL,
                relpos_prefill::ATTN_RELPOS_PAGED_TENSOR_GQA_SPLIT_T16_HD128_KERNEL,
                relpos_prefill::ATTN_RELPOS_PAGED_TREE_TENSOR_GQA_SPLIT_T16_HD128_KERNEL,
                relpos_prefill::ATTN_RELPOS_PAGED_BF16_TENSOR_GQA64_SPLIT_T16_HD128_KERNEL,
                relpos_prefill::ATTN_RELPOS_PAGED_TREE_BF16_TENSOR_GQA64_SPLIT_T16_HD128_KERNEL,
                relpos_prefill::ATTN_RELPOS_PAGED_BF16_TENSOR_GQA_SPLIT_B8_T16_HD128_KERNEL,
                relpos_prefill::ATTN_RELPOS_PAGED_TREE_BF16_TENSOR_GQA_SPLIT_B8_T16_HD128_KERNEL,
                relpos_prefill::ATTN_RELPOS_PAGED_BF16_TENSOR_GQA_SPLIT_PREFIX_B8_HD128_KERNEL,
                relpos_prefill::ATTN_RELPOS_PAGED_BF16_TENSOR_GQA64_SPLIT_B8_T16_HD128_KERNEL,
                relpos_prefill::ATTN_RELPOS_PAGED_TREE_BF16_TENSOR_GQA64_SPLIT_B8_T16_HD128_KERNEL,
                relpos_prefill::ATTN_RELPOS_PAGED_BF16_TENSOR_GQA64_SPLIT_PREFIX_B8_HD128_KERNEL,
                relpos_prefill::RELPOS_PREQUANT_KV_BF16_TO_I8_HD128_KERNEL,
                relpos_prefill::ATTN_RELPOS_PAGED_BF16_TENSOR_GQA64_SPLIT_PREFIX_KV_I8_HD128_KERNEL,
                relpos_prefill::RELPOS_PREP_Q_GQA_F16_KERNEL,
                relpos_prefill::ATTN_RELPOS_PAGED_TENSOR_GQA_HD128_KERNEL,
                moe::ATTN_RELPOS_PAGED_MMA_INT8_HD128_KERNEL,
                moe::ATTN_RELPOS_PAGED_MMA_FP32_HD128_KERNEL,
                moe::ATTN_RELPOS_PAGED_MMA_GQA_BQ8_B8_INT8_HD128_KERNEL,
                moe::ATTN_RELPOS_PAGED_TENSOR_INT8_HD128_KERNEL,
                moe::ATTN_RELPOS_PAGED_TENSOR_GQA2_INT8_HD128_KERNEL,
                moe::ATTN_RELPOS_PAGED_TENSOR_GQA_INT8_HD128_KERNEL,
                relpos_attention_split::ATTN_RELPOS_PAGED_INT8_TENSOR_GQA_SPLIT_HD128_KERNEL,
                relpos_attention_split::ATTN_RELPOS_PAGED_TREE_INT8_TENSOR_GQA_SPLIT_HD128_KERNEL,
                relpos_attention_split::ATTN_RELPOS_PAGED_INT8_TENSOR_GQA_SPLIT_B8_HD128_KERNEL,
                relpos_attention_split::ATTN_RELPOS_PAGED_TREE_INT8_TENSOR_GQA_SPLIT_B8_HD128_KERNEL,
            ] {
                if !kernels.contains(&name) && !wrapper_fallbacks.contains(&name) {
                    wrapper_fallbacks.push(name);
                }
            }
        }
        if kernels.contains(&"moe_gemm_w13_situ_q4_m64")
            || kernels.contains(&"moe_gemm_w13_situ_q4_tensor_m64")
        {
            for &name in relpos_prefill::MOE_TENSOR_KERNELS.iter().chain(&[
                relpos_prefill::MOE_SCAN_4B_KERNEL,
                relpos_prefill::MOE_COMBINE_TOPK_BF16_KERNEL,
                loop_ops::MOE_SCATTER_WAVE_Y_F32_KERNEL,
                loop_ops::MOE_SCATTER_WAVE_Y_BF16_KERNEL,
                loop_ops::MOE_INTERLEAVE_W13_SLOTS_KERNEL,
                F32_TO_I8_G64_KERNEL,
                BF16_TO_I8_G64_KERNEL,
            ]) {
                if !kernels.contains(&name) && !wrapper_fallbacks.contains(&name) {
                    wrapper_fallbacks.push(name);
                }
            }
        }
        if kernels.contains(&"mul_sigmoid") {
            for &name in &[MUL_SIGMOID_TO_F16_ROWSUMS_KERNEL, MUL_SIGMOID_TO_F16_KERNEL] {
                if !kernels.contains(&name) && !wrapper_fallbacks.contains(&name) {
                    wrapper_fallbacks.push(name);
                }
            }
        }
        for &(row_k, skinny_k) in &[
            (Q5_ROW_KERNEL, Q5_SKINNY_KERNEL),
            (Q6_ROW_KERNEL, Q6_SKINNY_KERNEL),
            (Q8_ROW_KERNEL, Q8_SKINNY_KERNEL),
        ] {
            if kernels.contains(&row_k)
                && !kernels.contains(&skinny_k)
                && !wrapper_fallbacks.contains(&skinny_k)
            {
                wrapper_fallbacks.push(skinny_k);
            }
        }
        if kernels.contains(&Q8_ROW_KERNEL) {
            for &name in Q8_MULTI_PROJ_KERNELS {
                if !kernels.contains(&name) && !wrapper_fallbacks.contains(&name) {
                    wrapper_fallbacks.push(name);
                }
            }
        }
        if (kernels.contains(&Q8_ROW_KERNEL) || kernels.contains(&Q8_SKINNY_KERNEL))
            && routing.runs(ROW_KERNEL_STEM)
        {
            for &name in std::iter::once(&SKINNY_F32_TO_F16_ROWSUMS_KERNEL)
                .chain(Q8_SKINNY_F16_KERNELS.iter())
            {
                if !kernels.contains(&name) && !wrapper_fallbacks.contains(&name) {
                    wrapper_fallbacks.push(name);
                }
            }
        }
        if (kernels.contains(&Q6_ROW_KERNEL) || kernels.contains(&Q6_SKINNY_KERNEL))
            && routing.runs(ROW_KERNEL_STEM)
        {
            for &name in std::iter::once(&SKINNY_F32_TO_F16_ROWSUMS_KERNEL)
                .chain(Q6_SKINNY_F16_KERNELS.iter())
            {
                if !kernels.contains(&name) && !wrapper_fallbacks.contains(&name) {
                    wrapper_fallbacks.push(name);
                }
            }
        }
        if kernels.contains(&Q8_ROW_KERNEL)
            || kernels.contains(&Q8_SKINNY_KERNEL)
            || kernels.contains(&Q8_TENSOR_KERNEL)
        {
            for &name in Q2_DRAFT_LM_HEAD_KERNELS {
                if !kernels.contains(&name) && !wrapper_fallbacks.contains(&name) {
                    wrapper_fallbacks.push(name);
                }
            }
        }
        if kernels.contains(&EMBED_GATHER_Q4_KERNEL)
            || kernels.contains(&EMBED_GATHER_Q5_KERNEL)
            || kernels.contains(&EMBED_GATHER_Q6_KERNEL)
            || kernels.contains(&EMBED_GATHER_Q8_KERNEL)
            || kernels.contains(&EMBED_GATHER_BF16_KERNEL)
            || kernels.contains(&EMBED_GATHER_F32_KERNEL)
        {
            for &name in EMBED_GATHER_COPY_HIDDEN_KERNELS {
                if !kernels.contains(&name) && !wrapper_fallbacks.contains(&name) {
                    wrapper_fallbacks.push(name);
                }
            }
        }
        if kernels.contains(&GDN_STEP_KERNEL)
            || kernels.contains(&GDN_STEP_TREE_DEFERRED_W16_KERNEL)
        {
            for &name in GDN_WY_KERNELS
                .iter()
                .chain(&[
                    GDN_NORM_GATE_TO_F16_KERNEL,
                    GDN_SCAN_PREFILL_F32_D128_KERNEL,
                ])
                .chain(BD_GDN_KERNELS.iter())
            {
                if !kernels.contains(&name) && !wrapper_fallbacks.contains(&name) {
                    wrapper_fallbacks.push(name);
                }
            }
        }
        if kernels.contains(&"moe_route_topk_f32") {
            let name = moe::MOE_BLOCK_CORESET_MASK_F32_KERNEL;
            if !kernels.contains(&name) && !wrapper_fallbacks.contains(&name) {
                wrapper_fallbacks.push(name);
            }
        }
        if kernels.contains(&"sample_penalties") || kernels.contains(&"argmax_partial") {
            for &name in RESPONSE_VERIFY_KERNELS {
                if !kernels.contains(&name) && !wrapper_fallbacks.contains(&name) {
                    wrapper_fallbacks.push(name);
                }
            }
        }
        if kernels.contains(&VISION_LAYER_NORM_KERNEL) {
            for &name in &[
                VISION_LAYER_NORM_BF16_KERNEL,
                VISION_QKV_ROPE_BF16_KERNEL,
                VISION_QKV_ROPE_INTERLEAVED_BF16_KERNEL,
                VISION_AXIAL_ROPE_INTERLEAVED_KERNEL,
                VISION_SCALED_RESIDUAL_ADD_KERNEL,
                VISION_QKV_ROPE_PRECOMP_BF16_KERNEL,
                VISION_PATCHIFY_BF16_KERNEL,
                VISION_PREPARE_POSITIONS_F32_KERNEL,
            ] {
                if !kernels.contains(&name) && !wrapper_fallbacks.contains(&name) {
                    wrapper_fallbacks.push(name);
                }
            }
        }
        if kernels.contains(&crate::dflash::DRAFT_ATTENTION_KERNEL) {
            for &name in &[
                crate::dflash::DRAFT_ATTENTION_BF16_TENSOR_GQA4_SPLIT_HD128_KERNEL,
                crate::dflash::DRAFT_ATTENTION_SPLIT_REDUCE_HD128_KERNEL,
            ] {
                if !kernels.contains(&name) && !wrapper_fallbacks.contains(&name) {
                    wrapper_fallbacks.push(name);
                }
            }
        }
        if kernels.contains(&VISION_SEG_ATTENTION_KERNEL) {
            for &name in VISION_SEG_ATTENTION_MMA_KERNELS
                .iter()
                .chain(VISION_SEG_ATTENTION_TENSOR_KERNELS.iter())
                .chain(VISION_TENSOR_KERNELS.iter())
            {
                if !kernels.contains(&name) && !wrapper_fallbacks.contains(&name) {
                    wrapper_fallbacks.push(name);
                }
            }
        }
        if kernels.contains(&MLA_ATTEND_FLASH_BM16_KERNEL) || kernels.contains(&MLA_WRITE_KV_KERNEL)
        {
            for &name in MLA_KERNELS.iter().chain(MLA_TENSOR_KERNELS.iter()) {
                if !kernels.contains(&name) && !wrapper_fallbacks.contains(&name) {
                    wrapper_fallbacks.push(name);
                }
            }
        }
        if kernels.contains(&BLOCK_SPARSE_GQA_SPLIT_BF16_KERNEL)
            || kernels.contains(&BLOCK_SPARSE_GQA_SPLIT_INT8_KERNEL)
        {
            for &name in BLOCK_SPARSE_TENSOR_KERNELS {
                if !kernels.contains(&name) && !wrapper_fallbacks.contains(&name) {
                    wrapper_fallbacks.push(name);
                }
            }
        }
        if kernels.contains(&DSA_IDX_STORE_KERNEL) || kernels.contains(&DSA_IDX_SELECT_KERNEL) {
            for &name in DSA_INDEXER_KERNELS {
                if !kernels.contains(&name) && !wrapper_fallbacks.contains(&name) {
                    wrapper_fallbacks.push(name);
                }
            }
        }
        if kernels.iter().any(|k| {
            DSA_MQA_PAGED_KERNELS.contains(k) || PAGED_GQA_SPARSE_TENSOR_KERNELS.contains(k)
        }) {
            for &name in PAGED_GQA_SPARSE_TENSOR_KERNELS {
                if !kernels.contains(&name) && !wrapper_fallbacks.contains(&name) {
                    wrapper_fallbacks.push(name);
                }
            }
        }
        if kernels.contains(&IHC_PRE_REDUCE_KERNEL)
            || kernels.contains(&NGRAM_GATE_APPLY_4STREAM_KERNEL)
        {
            for &name in IHC_ENGRAM_KERNELS {
                if !kernels.contains(&name) && !wrapper_fallbacks.contains(&name) {
                    wrapper_fallbacks.push(name);
                }
            }
        }
        if kernels.contains(&BIDIR_ATTN_F32_KERNEL) || kernels.contains(&BIDIR_ATTN_BF16_KERNEL) {
            for &name in BIDIR_ATTN_KERNELS
                .iter()
                .chain(BIDIR_ATTN_TENSOR_KERNELS.iter())
            {
                if !kernels.contains(&name) && !wrapper_fallbacks.contains(&name) {
                    wrapper_fallbacks.push(name);
                }
            }
        }
        if kernels.iter().any(|k| SWA_ATTN_KERNELS.contains(k)) {
            for &name in SWA_ATTN_KERNELS
                .iter()
                .chain(SWA_ATTN_TENSOR_KERNELS.iter())
                .chain(std::iter::once(
                    &quant_tensor::ATTENTION_TENSOR_SPLIT_COMBINE_KERNEL,
                ))
            {
                if !kernels.contains(&name) && !wrapper_fallbacks.contains(&name) {
                    wrapper_fallbacks.push(name);
                }
            }
        }
        if kernels.contains(&LOGIT_SCALE_SOFTCAP_F32_KERNEL)
            && !kernels.contains(&LOGIT_SCALE_SOFTCAP_VEC4_F32_KERNEL)
            && !wrapper_fallbacks.contains(&LOGIT_SCALE_SOFTCAP_VEC4_F32_KERNEL)
        {
            wrapper_fallbacks.push(LOGIT_SCALE_SOFTCAP_VEC4_F32_KERNEL);
        }
        if kernels.iter().any(|k| {
            GGML_LINEAR_KERNELS.contains(k)
                || GGML_DEQUANT_KERNELS.contains(k)
                || GGML_LINEAR_TENSOR_KERNELS.contains(k)
        }) {
            for &name in GGML_LINEAR_KERNELS
                .iter()
                .chain(GGML_DEQUANT_KERNELS.iter())
                .chain(GGML_LINEAR_TENSOR_KERNELS.iter())
                .chain(&[MMA_F32_TO_F16_KERNEL, F16_MATMUL_MMA_TILED_KERNEL])
            {
                if !kernels.contains(&name) && !wrapper_fallbacks.contains(&name) {
                    wrapper_fallbacks.push(name);
                }
            }
        }
        if kernels.iter().any(|k| {
            crate::metallib::GGML_MOE_KERNELS.contains(k)
                || crate::metallib::GGML_MOE_TENSOR_KERNELS.contains(k)
        }) {
            for &name in crate::metallib::GGML_MOE_KERNELS
                .iter()
                .chain(crate::metallib::GGML_MOE_TENSOR_KERNELS.iter())
                .chain(std::iter::once(&relpos_prefill::MOE_GATHER_X_HALF_KERNEL))
            {
                if !kernels.contains(&name) && !wrapper_fallbacks.contains(&name) {
                    wrapper_fallbacks.push(name);
                }
            }
        }
        if kernels
            .iter()
            .any(|k| MXFP4_KERNELS.contains(k) || MXFP4_TENSOR_KERNELS.contains(k))
        {
            for &name in MXFP4_KERNELS
                .iter()
                .chain(MXFP4_TENSOR_KERNELS.iter())
                .chain(std::iter::once(&F32_TO_F16_KERNEL))
            {
                if !kernels.contains(&name) && !wrapper_fallbacks.contains(&name) {
                    wrapper_fallbacks.push(name);
                }
            }
        }
        if kernels
            .iter()
            .any(|k| MOE_Q3_SINGLE_KERNELS.contains(k) || MOE_Q3_SINGLE_TENSOR_KERNELS.contains(k))
        {
            for &name in MOE_Q3_SINGLE_KERNELS
                .iter()
                .chain(MOE_Q3_SINGLE_TENSOR_KERNELS.iter())
                .chain(std::iter::once(&F32_TO_F16_KERNEL))
            {
                if !kernels.contains(&name) && !wrapper_fallbacks.contains(&name) {
                    wrapper_fallbacks.push(name);
                }
            }
        }
        if kernels.iter().any(|k| GDP_KERNELS.contains(k)) {
            for &name in GDP_KERNELS {
                if !kernels.contains(&name) && !wrapper_fallbacks.contains(&name) {
                    wrapper_fallbacks.push(name);
                }
            }
        }
        if kernels.iter().any(|k| WIDE_RESIDUAL_KERNELS.contains(k)) {
            for &name in WIDE_RESIDUAL_KERNELS {
                if !kernels.contains(&name) && !wrapper_fallbacks.contains(&name) {
                    wrapper_fallbacks.push(name);
                }
            }
        }
        let mut pipelines = HashMap::with_capacity(kernels.len() + wrapper_fallbacks.len());
        for name in kernels.iter().chain(wrapper_fallbacks.iter()) {
            let function = if is_tensor_kernel_name(name) {
                // A tensor kernel the device cannot run is not built, and the
                // pipeline is simply absent. The caller asks the device
                // whether the tensor path is available and falls back when it
                // is not.
                let library = match &tensor_library {
                    Some(library) => library,
                    None => continue,
                };
                specialized_function(library, name)?
            } else {
                specialized_function(&library, name)?
            };
            let state = metal
                .new_compute_pipeline_state_with_function(&function)
                .map_err(|source| GpuError::Pipeline {
                    kernel: (*name).to_string(),
                    source,
                })?;
            pipelines.insert(*name, state);
        }

        let zero_u32_buf = {
            let inner = metal
                .new_buffer(size_of::<u32>(), MTLResourceOptions::STORAGE_MODE_SHARED)
                .ok_or(GpuError::AllocationFailed {
                    bytes: size_of::<u32>(),
                })?;
            // SAFETY: newly created shared Metal buffer of 4 bytes; initialize to 0u32.
            unsafe {
                std::ptr::write_bytes(inner.contents().as_ptr().cast::<u8>(), 0, size_of::<u32>());
            }
            Buffer {
                inner,
                span: Range {
                    start: 0,
                    end: size_of::<u32>(),
                },
                _keepalive: None,
            }
        };

        Ok(Self {
            metal,
            queue,
            library,
            pipelines,
            identity,
            routing,
            overrides: KernelOverrides::from_env(),
            keepalive: keepalive::KeepAliveController::new(),
            draft_attn_split_scratch: std::sync::OnceLock::new(),
            paged_gqa_split_scratch: std::sync::Mutex::new(None),
            zero_u32_buf,
        })
    }

    /// Permanent 4-byte zero buffer (`0u32`) used as the default non-aborted
    /// predicate for transactional state-mutating kernels.
    pub fn zero_u32_buffer(&self) -> &Buffer {
        &self.zero_u32_buf
    }

    /// Return grow-only cached Split-KV scratch `(partial_out, partial_stats)`
    /// sized to at least `(partial_out_bytes, partial_stats_bytes)` (16B-aligned).
    ///
    /// Both scratch buffers are allocated with default Metal hazard tracking
    /// (`MTLResourceOptions::STORAGE_MODE_SHARED`), so Metal automatically
    /// serializes accesses across separate command buffers committed to this
    /// device's `MTLCommandQueue` (including [`Encoder::flush_checkpoint`]).
    /// Callers encoding inside [`Encoder::with_concurrent`] must supply
    /// distinct explicit `split_scratch` buffers instead of sharing this cache.
    pub(crate) fn paged_gqa_split_scratch(
        &self,
        partial_out_bytes: usize,
        partial_stats_bytes: usize,
    ) -> Result<(Buffer, Buffer), GpuError> {
        let mut guard = self
            .paged_gqa_split_scratch
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let need_po = partial_out_bytes.max(16).div_ceil(16) * 16;
        let need_ps = partial_stats_bytes.max(16).div_ceil(16) * 16;
        if let Some((po, ps)) = guard.as_ref() {
            if po.len() >= need_po && ps.len() >= need_ps {
                return Ok((po.clone(), ps.clone()));
            }
        }
        let next_po = match guard.as_ref() {
            Some((po, _)) if po.len() >= need_po => po.clone(),
            _ => self.buffer(need_po)?,
        };
        let next_ps = match guard.as_ref() {
            Some((_, ps)) if ps.len() >= need_ps => ps.clone(),
            _ => self.buffer(need_ps)?,
        };
        *guard = Some((next_po.clone(), next_ps.clone()));
        Ok((next_po, next_ps))
    }

    /// Lazily allocate the Split-KV partial scratch `(partial_v, partial_ml)`
    /// for `dflash_draft_attention_bf16_tensor_gqa4_split_hd128`
    /// (`rows <= 32, qheads <= 64, splits <= 16`).
    pub(crate) fn draft_attn_split_scratch(&self) -> Result<(&Buffer, &Buffer), GpuError> {
        if let Some((v, ml)) = self.draft_attn_split_scratch.get() {
            return Ok((v, ml));
        }
        const MAX_SLOTS: usize = 32 * 64 * 16;
        let partial_v = self.buffer(MAX_SLOTS * 128 * size_of::<f32>())?;
        let partial_ml = self.buffer(MAX_SLOTS * 2 * size_of::<f32>())?;
        let _ = self.draft_attn_split_scratch.set((partial_v, partial_ml));
        let (v, ml) = self
            .draft_attn_split_scratch
            .get()
            .expect("draft_attn_split_scratch initialized");
        Ok((v, ml))
    }

    /// Start the background macOS GPU residency keep-alive thread for this device.
    ///
    /// Idempotent: calling more than once is a no-op. No thread is spawned
    /// unless this method is called, so one-shot CLI invocations and unit tests
    /// pay zero background cost.
    pub fn start_gpu_keepalive(&self) -> Result<(), GpuError> {
        self.keepalive
            .start(&self.metal, &self.queue, &self.library)
    }

    /// Record a real (non-keepalive) GPU command buffer commit.
    pub fn touch_real_commit(&self) {
        self.keepalive.shared().touch_real_commit();
    }

    /// Mark the start of an active inference scope so the keep-alive thread
    /// skips heartbeats while work is in flight.
    pub fn begin_active_work(&self) {
        self.keepalive.shared().begin_active_work();
    }

    /// Mark the end of an active inference scope.
    pub fn end_active_work(&self) {
        self.keepalive.shared().end_active_work();
    }

    /// Acquire an RAII guard marking active inference work on this device.
    ///
    /// Holds an internal `Arc` rather than borrowing `self`, so callers can
    /// mutably drive the model while the guard is in scope.
    pub fn active_work_guard(&self) -> ActiveWorkGuard {
        ActiveWorkGuard::new(Arc::clone(self.keepalive.shared()))
    }

    #[cfg(test)]
    pub(crate) fn keepalive_tracked_count(&self) -> usize {
        self.keepalive.shared().prune_and_count_tracked()
    }

    #[cfg(test)]
    pub(crate) fn keepalive_tick_count(&self) -> u64 {
        self.keepalive.shared().tick_count()
    }

    #[cfg(test)]
    pub(crate) fn set_overrides_for_test(&mut self, overrides: KernelOverrides) {
        self.overrides = overrides;
    }

    /// Whether single-token Gated DeltaNet decode optimizations are enabled.
    pub fn supports_gdn_decode_opt(&self) -> bool {
        !self.overrides.disable_gdn_decode_opt
    }

    /// Whether this device runs the tensor-operations affine 4-bit matmul.
    ///
    /// The answer is the device's, not the caller's: the routing resolved at
    /// startup says which kernel file serves the block family, and the tensor
    /// library is loaded only by a device the routing resolves to the kernel
    /// it carries. The pipeline is absent when the library was not loaded. A
    /// device without the M5's matrix units therefore answers false and the
    /// caller keeps the shipped kernel.
    pub fn supports_tensor_matmul(&self) -> bool {
        self.pipelines.contains_key(Q4_TENSOR_KERNEL) && self.routing.runs(TENSOR_KERNEL_STEM)
    }

    /// Whether this device compiled the Metal 4 tensor-operations affine 6-bit
    /// (`Q6G64`) matmul kernels (`q6_matmul_tensor`, `q6_matmul_tensor_m64`,
    /// `q6_matmul_tensor_m32`, `q6_matmul_tensor_split5*`, and `f32_to_f16`).
    pub fn supports_q6_tensor_matmul(&self) -> bool {
        self.pipelines.contains_key(Q6_TENSOR_KERNEL)
            && self.pipelines.contains_key(Q6_TENSOR_M64_KERNEL)
            && self.pipelines.contains_key(Q6_TENSOR_M32_KERNEL)
            && self.pipelines.contains_key(Q6_TENSOR_SPLIT5_KERNEL)
            && self.pipelines.contains_key(Q6_TENSOR_SPLIT5_M64_KERNEL)
            && self.pipelines.contains_key(Q6_TENSOR_SPLIT5_M32_KERNEL)
            && self.pipelines.contains_key(Q6_TENSOR_W6A8_KERNEL)
            && self.pipelines.contains_key(Q6_TENSOR_W6A8_SPLIT5_KERNEL)
            && self.pipelines.contains_key(F32_TO_I8_G64_KERNEL)
            && self.pipelines.contains_key(F32_TO_F16_KERNEL)
            && self.routing.runs(TENSOR_KERNEL_STEM)
    }

    /// Whether this device compiled the Metal 4 `bf16_f16a_matmul_tensor{,_m64}` and
    /// zero-SRAM `bf16_f32a_matmul_tensor_s16` pipelines (`10`-bit FP16 activation x BF16 weight -> FP32).
    pub fn supports_bf16_f16a_tensor_matmul(&self) -> bool {
        self.pipelines.contains_key(BF16_F16A_TENSOR_KERNEL)
            && self.pipelines.contains_key(BF16_F16A_TENSOR_M64_KERNEL)
            && self.pipelines.contains_key(BF16_F32A_TENSOR_S16_KERNEL)
            && self.pipelines.contains_key(F32_TO_F16_KERNEL)
            && self.routing.runs(TENSOR_KERNEL_STEM)
    }

    /// Whether this device compiled the Metal 4 tensor-operations affine 8-bit
    /// (`Q8G64`) matmul kernels (`q8_matmul_tensor`, `q8_matmul_tensor_m64`,
    /// `q8_matmul_tensor_m32`, and `f32_to_f16`).
    pub fn supports_q8_tensor_matmul(&self) -> bool {
        self.pipelines.contains_key(Q8_TENSOR_KERNEL)
            && self.pipelines.contains_key(Q8_TENSOR_M64_KERNEL)
            && self.pipelines.contains_key(Q8_TENSOR_M32_KERNEL)
            && self.pipelines.contains_key(F32_TO_F16_KERNEL)
            && self.routing.runs(TENSOR_KERNEL_STEM)
    }

    /// Whether this device compiled the Metal 4 `q5_matmul_tensor{,_m64}` pipelines.
    pub fn supports_q5_tensor_matmul(&self) -> bool {
        self.pipelines
            .contains_key(relpos_prefill::Q5_TENSOR_KERNEL)
            && self
                .pipelines
                .contains_key(relpos_prefill::Q5_TENSOR_M64_KERNEL)
            && self.pipelines.contains_key(F32_TO_F16_KERNEL)
            && self.routing.runs(TENSOR_KERNEL_STEM)
    }

    /// Whether this device compiled the `q5_matmul_skinny` (`M = 2..=8`) HMMA pipeline.
    pub fn supports_q5_skinny(&self) -> bool {
        self.pipelines.get(Q5_SKINNY_KERNEL).is_some_and(|pso| {
            pso.thread_execution_width() == SIMDGROUP_WIDTH
                && pso.max_total_threads_per_threadgroup() >= Q68_SKINNY_DENSE_THREADS
        })
    }

    /// Whether this device compiled the `q6_matmul_skinny` (`M = 2..=8`) HMMA pipeline.
    pub fn supports_q6_skinny(&self) -> bool {
        self.pipelines.get(Q6_SKINNY_KERNEL).is_some_and(|pso| {
            pso.thread_execution_width() == SIMDGROUP_WIDTH
                && pso.max_total_threads_per_threadgroup() >= Q68_SKINNY_DENSE_THREADS
        })
    }

    /// Whether this device compiled the `q8_matmul_skinny` (`M = 2..=8`) HMMA pipeline.
    pub fn supports_q8_skinny(&self) -> bool {
        self.pipelines.get(Q8_SKINNY_KERNEL).is_some_and(|pso| {
            pso.thread_execution_width() == SIMDGROUP_WIDTH
                && pso.max_total_threads_per_threadgroup() >= Q68_SKINNY_DENSE_THREADS
        })
    }

    /// Whether this device compiled the pre-converted `(x_half, row_sums)` `Q8G64` skinny HMMA
    /// pipelines (`skinny_f32_to_f16_rowsums` + `q8_matmul_skinny_f16_r1_n{1,2}_s4`).
    pub fn supports_q8_skinny_f16(&self) -> bool {
        self.routing.runs(ROW_KERNEL_STEM)
            && self
                .pipelines
                .get(SKINNY_F32_TO_F16_ROWSUMS_KERNEL)
                .is_some_and(|pso| {
                    pso.thread_execution_width() == SIMDGROUP_WIDTH
                        && pso.max_total_threads_per_threadgroup() >= SKINNY_PACK_LANES
                })
            && [Q8_SKINNY_F16_R1_N1_S4_KERNEL, Q8_SKINNY_F16_R1_N2_S4_KERNEL]
                .into_iter()
                .all(|kernel| {
                    self.pipelines.get(kernel).is_some_and(|pso| {
                        pso.thread_execution_width() == SIMDGROUP_WIDTH
                            && pso.max_total_threads_per_threadgroup() >= Q4_SKINNY_LANES
                    })
                })
    }

    /// Whether this device compiled the pre-converted `(x_half, row_sums)` `Q6G64` skinny HMMA
    /// pipelines (`skinny_f32_to_f16_rowsums` + `q6_matmul_skinny_f16_r1_n{1,2}_{s4,ks4}` +
    /// `q68_skinny_reduce_f32`).
    pub fn supports_q6_skinny_f16(&self) -> bool {
        self.routing.runs(ROW_KERNEL_STEM)
            && self
                .pipelines
                .get(SKINNY_F32_TO_F16_ROWSUMS_KERNEL)
                .is_some_and(|pso| {
                    pso.thread_execution_width() == SIMDGROUP_WIDTH
                        && pso.max_total_threads_per_threadgroup() >= SKINNY_PACK_LANES
                })
            && [
                Q6_SKINNY_F16_R1_N1_S4_KERNEL,
                Q6_SKINNY_F16_R1_N2_S4_KERNEL,
                Q6_SKINNY_F16_R1_N2_KS4_KERNEL,
                Q68_SKINNY_REDUCE_F32_KERNEL,
            ]
            .into_iter()
            .all(|kernel| {
                self.pipelines.get(kernel).is_some_and(|pso| {
                    pso.thread_execution_width() == SIMDGROUP_WIDTH
                        && pso.max_total_threads_per_threadgroup() >= Q4_SKINNY_LANES
                })
            })
    }

    /// Whether this device compiled the 2-stage `Q2G64 -> Q8G64` draft `lm_head` kernels.
    pub fn supports_q2_draft_lm_head(&self) -> bool {
        Q2_DRAFT_LM_HEAD_KERNELS
            .iter()
            .all(|kernel| self.pipelines.contains_key(kernel))
    }

    /// Whether this device compiled the multi-projection `q8_matmul_row_{pair,triple,quad}` pipelines.
    pub fn supports_q8_multi_proj(&self) -> bool {
        [Q8_ROW_PAIR_KERNEL, Q8_ROW_TRIPLE_KERNEL, Q8_ROW_QUAD_KERNEL]
            .into_iter()
            .all(|kernel| {
                self.pipelines.get(kernel).is_some_and(|pso| {
                    pso.thread_execution_width() == SIMDGROUP_WIDTH
                        && pso.max_total_threads_per_threadgroup() >= Q68_ROW_SPLIT_THREADS
                })
            })
    }

    /// Whether this device compiled the multi-projection `q8_matmul_skinny_{pair,triple,quad}` pipelines.
    pub fn supports_q8_skinny_multi_proj(&self) -> bool {
        [
            Q8_SKINNY_PAIR_KERNEL,
            Q8_SKINNY_TRIPLE_KERNEL,
            Q8_SKINNY_QUAD_KERNEL,
        ]
        .into_iter()
        .all(|kernel| {
            self.pipelines.get(kernel).is_some_and(|pso| {
                pso.thread_execution_width() == SIMDGROUP_WIDTH
                    && pso.max_total_threads_per_threadgroup() >= Q68_SKINNY_DENSE_THREADS
            })
        })
    }

    /// Whether this device compiled the Apple10 Metal 4 Grouped MoE GEMM pipelines.
    pub fn supports_moe_tensor_gemm(&self) -> bool {
        self.routing.runs(TENSOR_KERNEL_STEM)
            && self
                .pipelines
                .contains_key(relpos_prefill::MOE_SCAN_4B_KERNEL)
            && self
                .pipelines
                .contains_key(relpos_prefill::MOE_COMBINE_TOPK_BF16_KERNEL)
            && self.pipelines.contains_key(F32_TO_I8_G64_KERNEL)
            && self.pipelines.contains_key(BF16_TO_I8_G64_KERNEL)
            && relpos_prefill::MOE_TENSOR_KERNELS
                .iter()
                .all(|k| self.pipelines.contains_key(k))
    }

    /// Whether this device compiled the Apple10 Metal 4 `attn_relpos_tensor_hd128` pipeline.
    pub fn supports_relpos_attention_tensor_hd128(&self) -> bool {
        self.pipelines
            .contains_key(relpos_prefill::ATTN_RELPOS_TENSOR_HD128_KERNEL)
            && self.routing.runs(TENSOR_KERNEL_STEM)
    }

    /// Whether this device compiled the Apple10+ Metal 4 `nn_mla_tensor` pipelines.
    pub fn supports_mla_tensor(&self) -> bool {
        self.routing.runs(TENSOR_KERNEL_STEM)
            && MLA_TENSOR_KERNELS
                .iter()
                .all(|kernel| self.pipelines.contains_key(kernel))
    }

    /// Whether this device compiled the Apple10+ Metal 4 `nn_block_sparse_tensor` pipelines.
    pub fn supports_block_sparse_tensor(&self) -> bool {
        self.routing.runs(TENSOR_KERNEL_STEM)
            && BLOCK_SPARSE_TENSOR_KERNELS
                .iter()
                .all(|kernel| self.pipelines.contains_key(kernel))
    }

    /// Whether this device compiled the Apple10+ Metal 4 `nn_paged_gqa_sparse_tensor` pipelines.
    pub fn supports_paged_gqa_sparse_tensor(&self) -> bool {
        self.routing.runs(TENSOR_KERNEL_STEM)
            && PAGED_GQA_SPARSE_TENSOR_KERNELS
                .iter()
                .all(|kernel| self.pipelines.contains_key(kernel))
    }

    /// Whether this device compiled the Apple10+ Metal 4 `nn_ggml_linear_tensor`
    /// dense `Q8_0`/`Q5_K` `matmul2d` pipelines.
    pub fn supports_ggml_linear_tensor(&self) -> bool {
        self.routing.runs(TENSOR_KERNEL_STEM)
            && GGML_LINEAR_TENSOR_KERNELS
                .iter()
                .all(|kernel| self.pipelines.contains_key(kernel))
    }

    /// Whether this device compiled the Apple10+ Metal 4 `nn_bidir_attn_tensor` pipelines.
    pub fn supports_bidir_attn_tensor(&self) -> bool {
        self.routing.runs(TENSOR_KERNEL_STEM)
            && BIDIR_ATTN_TENSOR_KERNELS
                .iter()
                .all(|kernel| self.pipelines.contains_key(kernel))
    }

    /// Whether this device compiled the Apple10+ Metal 4 `nn_swa_attn_tensor` pipelines
    /// and the shared `attention_tensor_split_combine` reducer.
    pub fn supports_swa_attn_tensor(&self) -> bool {
        !self.overrides.disable_prefill_attn_mma
            && self.routing.runs(TENSOR_KERNEL_STEM)
            && SWA_ATTN_TENSOR_KERNELS
                .iter()
                .all(|kernel| self.pipelines.contains_key(kernel))
            && self
                .pipelines
                .contains_key(quant_tensor::ATTENTION_TENSOR_SPLIT_COMBINE_KERNEL)
    }

    /// Whether this device compiled the Apple10 Metal 4 `attn_relpos_paged_tensor_hd128` pipeline.
    pub fn supports_relpos_paged_attention_tensor_hd128(&self) -> bool {
        self.pipelines
            .contains_key(relpos_prefill::ATTN_RELPOS_PAGED_TENSOR_HD128_KERNEL)
            && self.routing.runs(TENSOR_KERNEL_STEM)
    }

    /// Whether this device compiled the Apple10 Metal 4 GQA-2 `attn_relpos_paged_tensor_gqa2_hd128` pipeline.
    pub fn supports_relpos_paged_attention_tensor_gqa2_hd128(&self) -> bool {
        self.pipelines
            .contains_key(relpos_prefill::ATTN_RELPOS_PAGED_TENSOR_GQA2_HD128_KERNEL)
            && self.routing.runs(TENSOR_KERNEL_STEM)
    }

    /// Whether this device compiled the Apple10 Metal 4 `attn_relpos_paged_tensor_int8_hd128` pipeline.
    pub fn supports_relpos_paged_attention_tensor_int8_hd128(&self) -> bool {
        self.pipelines
            .contains_key(moe::ATTN_RELPOS_PAGED_TENSOR_INT8_HD128_KERNEL)
            && self.routing.runs(TENSOR_KERNEL_STEM)
    }

    /// Whether this device compiled the Apple10 Metal 4 GQA-2 `attn_relpos_paged_tensor_gqa2_int8_hd128` pipeline.
    pub fn supports_relpos_paged_attention_tensor_gqa2_int8_hd128(&self) -> bool {
        self.pipelines
            .contains_key(moe::ATTN_RELPOS_PAGED_TENSOR_GQA2_INT8_HD128_KERNEL)
            && self.routing.runs(TENSOR_KERNEL_STEM)
    }

    /// Whether this device compiled the Apple10 Metal 4 GQA (`2..=4`) `attn_relpos_paged_tensor_gqa_hd128` pipeline.
    pub fn supports_relpos_paged_attention_tensor_gqa_hd128(&self) -> bool {
        self.pipelines
            .contains_key(relpos_prefill::RELPOS_PREP_Q_GQA_F16_KERNEL)
            && self
                .pipelines
                .contains_key(relpos_prefill::ATTN_RELPOS_PAGED_TENSOR_GQA_HD128_KERNEL)
            && self.routing.runs(TENSOR_KERNEL_STEM)
    }

    /// Whether this device compiled the Apple10 Metal 4 GQA (`2..=4`) `attn_relpos_paged_tensor_gqa_int8_hd128` pipeline.
    pub fn supports_relpos_paged_attention_tensor_gqa_int8_hd128(&self) -> bool {
        self.pipelines
            .contains_key(relpos_prefill::RELPOS_PREP_Q_GQA_F16_KERNEL)
            && self
                .pipelines
                .contains_key(moe::ATTN_RELPOS_PAGED_TENSOR_GQA_INT8_HD128_KERNEL)
            && self.routing.runs(TENSOR_KERNEL_STEM)
    }

    /// Whether this device compiled the Apple10 Metal 4 `bfloat` Split-KV GQA paged attention pipeline.
    pub fn supports_relpos_paged_attention_tensor_gqa_split_hd128(&self) -> bool {
        self.pipelines
            .contains_key(relpos_prefill::ATTN_RELPOS_PAGED_TENSOR_GQA_SPLIT_HD128_KERNEL)
            && self.routing.runs(TENSOR_KERNEL_STEM)
    }

    /// Whether this device compiled the Apple10 Metal 4 native
    /// `simdgroup_matrix<bfloat, 8, 8>` BF16 matmul kernel.
    pub fn supports_bf16_bfloat_mma(&self) -> bool {
        self.pipelines.contains_key(BF16_BFLOAT_MMA_KERNEL) && self.routing.runs(TENSOR_KERNEL_STEM)
    }

    /// Whether this device compiled the zero-staging Metal 4 `bf16_matmul_tensor{,_m32}`
    /// kernels and `f32_to_bf16` activation converter.
    pub fn supports_bf16_tensor_matmul(&self) -> bool {
        self.pipelines.contains_key(BF16_TENSOR_KERNEL)
            && self.pipelines.contains_key(BF16_TENSOR_M32_KERNEL)
            && self.pipelines.contains_key(F32_TO_BF16_KERNEL)
            && self.routing.runs(TENSOR_KERNEL_STEM)
    }

    /// Whether this device compiled the fused Metal 4 ViT BF16 pipeline
    /// (epilogue-fused BF16 `matmul2d`, `vision_layer_norm_bf16`, `vision_qkv_rope_bf16`,
    /// and `vision_seg_attention_tensor_d72`).
    pub fn supports_vision_tensor_fast_path(&self) -> bool {
        self.supports_bf16_tensor_matmul()
            && self.pipelines.contains_key(BF16_TENSOR_BIAS_BF16_KERNEL)
            && self.pipelines.contains_key(BF16_TENSOR_BIAS_F32_KERNEL)
            && self
                .pipelines
                .contains_key(BF16_TENSOR_BIAS_RESIDUAL_F32_KERNEL)
            && self
                .pipelines
                .contains_key(BF16_TENSOR_BIAS_GELU_TANH_BF16_KERNEL)
            && self
                .pipelines
                .contains_key(BF16_TENSOR_BIAS_GELU_ERF_BF16_KERNEL)
            && self.pipelines.contains_key(VISION_LAYER_NORM_BF16_KERNEL)
            && self.pipelines.contains_key(VISION_QKV_ROPE_BF16_KERNEL)
            && self
                .pipelines
                .contains_key("vision_seg_attention_tensor_d72")
    }

    /// Whether this device compiled the fused Metal 4 ViT BF16 pipeline for
    /// interleaved-pair 2D RoPE, LayerScale residual epilogue, and `d = 64` FlashAttention.
    pub fn supports_vision_interleaved_tensor_fast_path(&self) -> bool {
        self.supports_vision_tensor_fast_path()
            && self
                .pipelines
                .contains_key(BF16_TENSOR_BIAS_SCALED_RESIDUAL_F32_KERNEL)
            && self
                .pipelines
                .contains_key(VISION_QKV_ROPE_INTERLEAVED_BF16_KERNEL)
            && self
                .pipelines
                .contains_key("vision_seg_attention_tensor_d64")
    }

    /// Whether this device compiled the Metal 4 `nn_vision_tensor` (`BK=128, BN=128`)
    /// dense BF16 projections, fast bidirectional FlashAttention-2, and GPU
    /// patchify / position-preparation kernels.
    pub fn supports_vision_tensor_v2(&self) -> bool {
        self.routing.runs(TENSOR_KERNEL_STEM)
            && VISION_TENSOR_KERNELS
                .iter()
                .all(|k| self.pipelines.contains_key(k))
            && self.pipelines.contains_key(VISION_LAYER_NORM_BF16_KERNEL)
            && self
                .pipelines
                .contains_key(VISION_QKV_ROPE_PRECOMP_BF16_KERNEL)
            && self.pipelines.contains_key(VISION_PATCHIFY_BF16_KERNEL)
            && self
                .pipelines
                .contains_key(VISION_PREPARE_POSITIONS_F32_KERNEL)
    }

    /// Whether this device compiled the many-row `simdgroup_matrix` BF16
    /// projection (`bf16_matmul_mma`) with full 4-simdgroup capacity.
    pub fn supports_bf16_mma(&self) -> bool {
        self.pipelines.get(BF16_MMA_KERNEL).is_some_and(|pso| {
            pso.thread_execution_width() == SIMDGROUP_WIDTH
                && pso.max_total_threads_per_threadgroup() >= BF16_MMA_LANES
        })
    }

    /// Whether this device compiled the two-pass Split-K BF16 projection
    /// (`bf16_matmul_splitk_partial` + `bf16_matmul_splitk_reduce`) with full
    /// 4-simdgroup capacity.
    pub fn supports_bf16_splitk(&self) -> bool {
        self.pipelines
            .get(BF16_SPLITK_PARTIAL_KERNEL)
            .is_some_and(|pso| {
                pso.thread_execution_width() == SIMDGROUP_WIDTH
                    && pso.max_total_threads_per_threadgroup() >= BF16_SPLITK_LANES
            })
            && self.pipelines.contains_key(BF16_SPLITK_REDUCE_KERNEL)
    }

    /// Whether this device compiled the low-SRAM coalesced `bf16_matmul_row` pipeline.
    pub fn supports_bf16_row(&self) -> bool {
        self.pipelines.get(BF16_ROW_KERNEL).is_some_and(|pso| {
            pso.thread_execution_width() == SIMDGROUP_WIDTH
                && pso.max_total_threads_per_threadgroup() >= BF16_ROW_LANES
        })
    }

    /// Whether this device compiled the multi-projection `bf16_matmul_row_{pair,triple,quad}` pipelines.
    pub fn supports_bf16_multi_proj(&self) -> bool {
        [
            BF16_ROW_PAIR_KERNEL,
            BF16_ROW_TRIPLE_KERNEL,
            BF16_ROW_QUAD_KERNEL,
        ]
        .into_iter()
        .all(|kernel| {
            self.pipelines.get(kernel).is_some_and(|pso| {
                pso.thread_execution_width() == SIMDGROUP_WIDTH
                    && pso.max_total_threads_per_threadgroup() >= BF16_ROW_LANES
            })
        })
    }

    /// Whether this device compiled the fused dense BF16 `gate + up + SwiGLU`
    /// gated TensorOps kernel (`bf16_f16a_matmul_gate_up_swiglu_gated_tensor_sk8_m16_to_f16`).
    pub fn supports_bf16_f16a_gate_up_swiglu_gated(&self) -> bool {
        self.routing.runs(TENSOR_KERNEL_STEM)
            && self
                .pipelines
                .get(BF16_F16A_GATE_UP_SWIGLU_GATED_TENSOR_SK8_M16_TO_F16_KERNEL)
                .is_some_and(|pso| {
                    pso.thread_execution_width() == SIMDGROUP_WIDTH
                        && pso.max_total_threads_per_threadgroup() >= 256
                })
    }

    /// Whether this device compiled the Apple10 Metal 4 W4A8 (`int8 x int8 -> int32`)
    /// affine Q4G64 tensor matmul and dynamic per-64-group quantizers.
    pub fn supports_w4a8_tensor_matmul(&self) -> bool {
        self.pipelines.contains_key(Q4_TENSOR_W4A8_KERNEL)
            && self.pipelines.contains_key(Q4_TENSOR_W4A8_M64_KERNEL)
            && self.pipelines.contains_key(Q4_TENSOR_W4A8_M32_KERNEL)
            && self.pipelines.contains_key(F32_TO_I8_G64_KERNEL)
            && self.routing.runs(TENSOR_KERNEL_STEM)
    }

    /// Whether this device compiled the Apple10 fused-epilogue & split-K FP16 Q4G64
    /// tensor matmul suite (`q4_f16_prefill_*`, `q4_f16_staged_*`, `q4_matmul_tensor_*_m32*`).
    pub fn supports_q4_f16_fused(&self) -> bool {
        self.supports_tensor_matmul()
            && self.pipelines.contains_key(Q4_F16_PREFILL_M128_KERNEL)
            && self
                .pipelines
                .contains_key(Q4_F16_PREFILL_UP_SWIGLU_M128_KERNEL)
            && self.pipelines.contains_key(Q4_F16_STAGED_M48_KERNEL)
            && self
                .pipelines
                .contains_key(Q4_F16_STAGED_UP_SWIGLU_M64_KERNEL)
            && self.pipelines.contains_key(Q4_TENSOR_RESIDUAL_M32_KERNEL)
            && self.pipelines.contains_key(Q4_TENSOR_UP_SWIGLU_M32_KERNEL)
            && self.pipelines.contains_key(Q4_TENSOR_M32_SPLITK_KERNEL)
            && self
                .pipelines
                .contains_key(Q4_TENSOR_RESIDUAL_M32_SPLITK_KERNEL)
    }

    /// Whether this device compiled the fused FP32->padded-FP16 norm/gate bridge kernels.
    pub fn supports_f16_bridge_norms(&self) -> bool {
        self.pipelines.contains_key(RMSNORM_TO_F16_KERNEL)
            && self.pipelines.contains_key(MUL_SIGMOID_TO_F16_KERNEL)
            && self.pipelines.contains_key(GDN_NORM_GATE_TO_F16_KERNEL)
    }

    /// Whether this device compiled the 1-pass register-resident FP32 GDN prefill scan (`head_dim = 128`).
    pub fn supports_gdn_scan_prefill_f32_d128(&self) -> bool {
        self.pipelines
            .contains_key(GDN_SCAN_PREFILL_F32_D128_KERNEL)
    }

    /// Whether this device supports Apple10 Metal 4 TensorOps causal paged BF16 prefill attention.
    pub fn supports_paged_prefill_tensor_bf16(&self) -> bool {
        !self.overrides.disable_prefill_attn_mma
            && self.routing.runs(TENSOR_KERNEL_STEM)
            && PAGED_PREFILL_TENSOR_BF16_KERNELS
                .iter()
                .all(|&name| self.pipelines.contains_key(name))
    }

    /// Whether this device compiled the Apple10+ Metal 4 MXU-repacked W4A8
    /// (`nn_quant_tensor`) matmul, small-M split-K verify, GEMV, and repack kernels.
    pub fn supports_w4a8_mxu(&self) -> bool {
        self.supports_w4a8_tensor_matmul()
            && QUANT_TENSOR_KERNELS
                .iter()
                .all(|k| self.pipelines.contains_key(k))
    }

    /// Whether this device runs the simdgroup-per-row affine 4-bit matmul.
    ///
    /// The answer is the device's, not the caller's. The routing resolved at
    /// startup says which kernel file serves the decode family, and the
    /// kernel's own family sidecar had to admit the device as well, so a
    /// device the routing does not resolve to this kernel keeps the shipped
    /// one-row kernel.
    ///
    /// The kernel itself needs nothing the shipped kernel does not have, so
    /// the pipeline is built on every device and the routing decides who is
    /// routed to it. That is the difference from the tensor kernel, whose
    /// library a device without the matrix units cannot load at all.
    pub fn supports_row_matmul(&self) -> bool {
        self.pipelines.contains_key(Q4_ROW_KERNEL) && self.routing.runs(ROW_KERNEL_STEM)
    }

    /// Whether this device compiled the shape-generic contiguous factored
    /// single-token Q4G64 decode kernels (`q4_decode_g64_*`).
    pub fn supports_q4_decode_g64(&self) -> bool {
        self.routing.runs(ROW_KERNEL_STEM)
            && Q4_DECODE_G64_KERNELS
                .iter()
                .all(|k| self.pipelines.contains_key(*k))
    }

    /// Startup-frozen prefill acceleration plan for this device.
    pub fn prefill_acceleration(&self, disable_ane_accelerate: bool) -> PrefillAccelerationPlan {
        self.routing.prefill_acceleration(disable_ane_accelerate)
    }

    /// Whether this device supports the small-M (`M = 2..=16`)
    /// `simdgroup_matrix` affine 4-bit matmul (`skinny_qmm`).
    ///
    /// Enabled on Apple8 and Apple10 row-routed machines. Toggleable via
    /// `GENIE_KERNEL_DISABLE=skinny_qmm`.
    pub fn supports_skinny_qmm(&self) -> bool {
        skinny_qmm_eligible(
            self.supports_row_matmul(),
            self.overrides.disable_skinny_qmm,
            self.routing.supports_skinny_qmm(),
            |name, threads| {
                self.pipelines.get(name).is_some_and(|pso| {
                    pso.thread_execution_width() == SIMDGROUP_WIDTH
                        && pso.max_total_threads_per_threadgroup() >= threads
                })
            },
        )
    }

    /// Whether this device supports the small-M (`M = 2..=3`)
    /// register-tiled affine 4-bit decode matmul (`q4_decode_r2` / `r3`).
    ///
    /// Enabled on Apple8 and Apple10 row-routed machines. Toggleable via
    /// `GENIE_KERNEL_DISABLE=decode_r2`.
    pub fn supports_decode_r2(&self) -> bool {
        decode_r2_eligible(
            self.supports_row_matmul(),
            self.overrides.disable_decode_r2,
            self.routing.supports_decode_r2(),
            |name, threads| {
                self.pipelines.get(name).is_some_and(|pso| {
                    pso.thread_execution_width() == SIMDGROUP_WIDTH
                        && pso.max_total_threads_per_threadgroup() >= threads
                })
            },
        )
    }

    /// Whether this device supports paged multi-row (`q_len = 2..=16`) MMA
    /// attention (`multirow_attn`).
    ///
    /// Toggleable via `GENIE_KERNEL_DISABLE=multirow_attn`.
    pub fn supports_multirow_attn(&self) -> bool {
        multirow_attn_eligible(self.overrides.disable_multirow_attn, |name, min_threads| {
            self.pipelines.get(name).is_some_and(|pso| {
                pso.thread_execution_width() == SIMDGROUP_WIDTH
                    && pso.max_total_threads_per_threadgroup() >= min_threads
            })
        })
    }

    /// Whether this device supports single-pass tiled MMA causal paged prefill
    /// attention (`prefill_attn_mma`).
    ///
    /// Toggleable via `GENIE_KERNEL_DISABLE=prefill_attn_mma`.
    pub fn supports_prefill_attn_mma(&self) -> bool {
        prefill_attn_mma_eligible(
            self.overrides.disable_prefill_attn_mma,
            |name, min_threads| {
                self.pipelines.get(name).is_some_and(|pso| {
                    pso.thread_execution_width() == SIMDGROUP_WIDTH
                        && pso.max_total_threads_per_threadgroup() >= min_threads
                })
            },
        )
    }

    /// Maximum threads per threadgroup allowed by a compiled pipeline.
    pub fn max_threads_per_threadgroup(&self, kernel: &str) -> Option<usize> {
        self.pipelines
            .get(kernel)
            .map(|pso| pso.max_total_threads_per_threadgroup())
    }

    /// Return the paired single-token decode kernel and rows-per-group
    /// when this device, compiled row variant, and projection shape admit it.
    pub fn q4_decode_pair_for(
        &self,
        tokens: usize,
        out_features: usize,
        in_features: usize,
    ) -> Option<(&'static str, usize)> {
        if self.overrides.disable_q4_decode_pair
            || !q4_decode_pair_eligible(
                self.routing.supports_q4_decode_pair(),
                self.supports_row_matmul(),
                q4_row_consolidated(),
                Q4_ROW_LANES,
                row_splitk_factor(),
                row_fused(),
                gemv_p1_enabled(),
            )
        {
            return None;
        }
        let (kernel, rows_per_group) = q4_decode_pair_kernel(tokens, out_features, in_features)?;
        let fits = self.pipelines.get(kernel).is_some_and(|pso| {
            pso.thread_execution_width() == SIMDGROUP_WIDTH
                && pso.max_total_threads_per_threadgroup() >= Q4_DECODE_PAIR_LANES
        });
        fits.then_some((kernel, rows_per_group))
    }

    /// Whether the named paired single-token decode kernel is compiled and
    /// admitted by this device's routing policy.
    pub fn supports_q4_decode_pair_kernel(&self, kernel: &str) -> bool {
        if self.overrides.disable_q4_decode_pair
            || !q4_decode_pair_eligible(
                self.routing.supports_q4_decode_pair(),
                self.supports_row_matmul(),
                q4_row_consolidated(),
                Q4_ROW_LANES,
                row_splitk_factor(),
                row_fused(),
                gemv_p1_enabled(),
            )
        {
            return false;
        }
        self.pipelines.get(kernel).is_some_and(|pso| {
            pso.thread_execution_width() == SIMDGROUP_WIDTH
                && pso.max_total_threads_per_threadgroup() >= Q4_DECODE_PAIR_LANES
        })
    }

    /// Whether the ordinary PSOs can serve the Apple8 exact text block.
    pub fn supports_apple8_exact_block(&self) -> bool {
        apple8_exact_block_pipelines(
            self.architecture(),
            self.metal_version(),
            self.supports_row_matmul(),
            |name, threads| {
                self.pipelines.get(name).is_some_and(|pso| {
                    pso.thread_execution_width() == SIMDGROUP_WIDTH
                        && pso.max_total_threads_per_threadgroup() >= threads
                })
            },
        )
    }

    /// Whether this device can run the GQA prefill attention for one shape.
    ///
    /// The answer is the device's and the shape's together. Only an Apple8
    /// device with the pipeline compiled, and a threadgroup wide enough for
    /// the shape's whole query group, qualifies; and only a multi-token GQA
    /// call of the staged head width that stays inside its cache does. A
    /// decode, a non-GQA shape, or any other generation keeps the shipped
    /// kernels, so an M5 Max routes exactly as it did before this kernel
    /// existed.
    pub fn supports_attention_gqa(&self, shape: AttentionShape) -> bool {
        attention_gqa_serves(
            self.architecture(),
            shape,
            self.pipelines.get(ATTENTION_GQA_KERNEL).map(|pso| {
                (
                    pso.thread_execution_width(),
                    pso.max_total_threads_per_threadgroup(),
                )
            }),
        )
    }

    /// Whether this device runs the half-operand simdgroup-matrix matmul.
    ///
    /// The answer is the device's, not the caller's. The routing resolved at
    /// startup says which kernel file serves the block family, and the
    /// kernel's own family sidecar had to admit the device as well, so a
    /// device the routing does not resolve to this kernel keeps the shipped
    /// float32 kernel.
    ///
    /// The kernel itself needs nothing the shipped kernel does not have, so
    /// the pipeline is built on every device and the routing decides who is
    /// routed to it. That is the difference from the tensor kernel, whose
    /// library a device without the matrix units cannot load at all.
    pub fn supports_half_mma(&self) -> bool {
        self.pipelines.contains_key(Q4_HALF_MMA_KERNEL) && self.routing.runs(HALF_MMA_KERNEL_STEM)
    }

    /// Whether this device supports the Apple8 wide-M (`M >= 64`) prefill Q4
    /// GEMM (`mma_f32_to_f16` + `q4_matmul_mma_half_wide`).
    ///
    /// Strictly Apple8-only, hard-gated off on Apple10/M5+, and toggleable via
    /// `GENIE_KERNEL_DISABLE=wide_gemm`.
    pub fn supports_wide_gemm(&self) -> bool {
        wide_gemm_eligible(
            self.supports_half_mma(),
            self.supports_tensor_matmul(),
            self.overrides.disable_wide_gemm,
            self.routing.supports_wide_gemm(),
            |name, threads| {
                self.pipelines.get(name).is_some_and(|pso| {
                    pso.thread_execution_width() == SIMDGROUP_WIDTH
                        && pso.max_total_threads_per_threadgroup() >= threads
                })
            },
        )
    }

    /// Whether this device supports two-pass pre-tiled wide-M (`M >= 320`)
    /// `Q4G64` prefill GEMM (`q4_dequant_f16_tiled` + `f16_matmul_mma_tiled`).
    ///
    /// Strictly gated on [`Device::supports_wide_gemm`] and prepared tiled
    /// pipelines (disabled automatically on Apple10/M5+ and when
    /// `GENIE_KERNEL_DISABLE=wide_gemm` is set).
    pub fn supports_tiled_wide_gemm(&self) -> bool {
        if !self.supports_wide_gemm() {
            return false;
        }
        [
            Q4_DEQUANT_F16_TILED_KERNEL,
            F16_MATMUL_MMA_TILED_KERNEL,
            F16_MATMUL_MMA_TILED_BF16_KERNEL,
        ]
        .into_iter()
        .all(|name| {
            self.pipelines.get(name).is_some_and(|pso| {
                pso.thread_execution_width() == SIMDGROUP_WIDTH
                    && pso.max_total_threads_per_threadgroup() >= Q4_HALF_MMA_WIDE_LANES
            })
        })
    }

    /// Whether this device supports two-pass pre-tiled FP16 `simdgroup_matrix`
    /// matmul (`mma_f32_to_f16` + `f16_matmul_mma_tiled`), decoupled from
    /// Apple8-only [`Device::supports_wide_gemm`].
    ///
    /// Returns `true` across Apple7+ (`Apple7`, `Apple8`, `Apple9`, `Apple10+`)
    /// whenever the routing supports it and the required pipelines are prepared
    /// in baseline `genie.metallib`.
    pub fn supports_f16_matmul_mma_tiled(&self) -> bool {
        self.routing.supports_f16_matmul_mma_tiled()
            && self
                .pipelines
                .get(MMA_F32_TO_F16_KERNEL)
                .is_some_and(|pso| {
                    pso.thread_execution_width() == SIMDGROUP_WIDTH
                        && pso.max_total_threads_per_threadgroup() >= MMA_F32_TO_F16_LANES
                })
            && self
                .pipelines
                .get(F16_MATMUL_MMA_TILED_KERNEL)
                .is_some_and(|pso| {
                    pso.thread_execution_width() == SIMDGROUP_WIDTH
                        && pso.max_total_threads_per_threadgroup() >= Q4_HALF_MMA_WIDE_LANES
                })
    }

    /// Whether this device supports Apple10+ planar `Q5G64` `W5A8` repacking and
    /// coalesced `32x32x32` TensorOps matmuls (`q5_repack_planar_g64` +
    /// `q5_planar_matmul_tensor_w5a8*`).
    pub fn supports_planar_q5(&self) -> bool {
        let repack_ok = self
            .pipelines
            .get(Q5_REPACK_PLANAR_G64_KERNEL)
            .is_some_and(|pso| {
                pso.thread_execution_width() == SIMDGROUP_WIDTH
                    && pso.max_total_threads_per_threadgroup() >= 64
            });
        repack_ok
            && [
                Q5_PLANAR_MATMUL_TENSOR_W5A8_KERNEL,
                Q5_PLANAR_MATMUL_TENSOR_W5A8_BF16_KERNEL,
                Q5_PLANAR_MATMUL_TENSOR_W5A8_M64_KERNEL,
                Q5_PLANAR_MATMUL_TENSOR_W5A8_BF16_M64_KERNEL,
            ]
            .into_iter()
            .all(|name| {
                self.pipelines.get(name).is_some_and(|pso| {
                    pso.thread_execution_width() == SIMDGROUP_WIDTH
                        && pso.max_total_threads_per_threadgroup() >= 128
                })
            })
    }

    /// Whether this device supports Apple8 wide-M (`M >= 64`) `Q8G64` half-MMA
    /// GEMM (`mma_f32_to_f16` + `q8_matmul_mma_half_wide{,_bf16}`).
    pub fn supports_q8_wide_gemm(&self) -> bool {
        if !self.supports_wide_gemm() {
            return false;
        }
        [Q8_HALF_MMA_WIDE_KERNEL, Q8_HALF_MMA_WIDE_BF16_KERNEL]
            .into_iter()
            .all(|name| {
                self.pipelines.get(name).is_some_and(|pso| {
                    pso.thread_execution_width() == SIMDGROUP_WIDTH
                        && pso.max_total_threads_per_threadgroup() >= Q4_HALF_MMA_WIDE_LANES
                })
            })
    }

    /// Whether this device supports two-pass pre-tiled wide-M (`M >= 320`)
    /// `Q8G64` prefill GEMM (`q8_dequant_f16_tiled` + `f16_matmul_mma_tiled{,_bf16}`).
    pub fn supports_q8_tiled_wide_gemm(&self) -> bool {
        if !self.supports_wide_gemm() {
            return false;
        }
        [
            Q8_DEQUANT_F16_TILED_KERNEL,
            F16_MATMUL_MMA_TILED_KERNEL,
            F16_MATMUL_MMA_TILED_BF16_KERNEL,
        ]
        .into_iter()
        .all(|name| {
            self.pipelines.get(name).is_some_and(|pso| {
                pso.thread_execution_width() == SIMDGROUP_WIDTH
                    && pso.max_total_threads_per_threadgroup() >= Q4_HALF_MMA_WIDE_LANES
            })
        })
    }

    /// Whether this device compiled the portable single-threadgroup GPU draft
    /// tree selector (`draft_select_tree_gpu`).
    pub fn supports_draft_select_tree(&self) -> bool {
        self.pipelines
            .get(DRAFT_SELECT_TREE_KERNEL)
            .is_some_and(|pso| {
                pso.thread_execution_width() == SIMDGROUP_WIDTH
                    && pso.max_total_threads_per_threadgroup()
                        >= draft_select_tree::DRAFT_SELECT_TG_THREADS
            })
    }

    /// The routing plan this device runs with.
    ///
    /// The plan was resolved when the device opened and it is held for the
    /// life of the process. It says which kernel file serves each family on
    /// this device, and it is the same answer for every request.
    pub fn routing(&self) -> &RoutingPlan {
        self.routing
    }

    /// The name of the default device.
    pub fn name(&self) -> String {
        self.metal.name()
    }

    /// The GPU family the identity resolved to for this device.
    ///
    /// The selection table routes by family, so this is the fact a caller
    /// needs to know which kernels the table routes this device to. It is
    /// absent when the identity could not be read.
    pub fn family(&self) -> Option<GpuFamily> {
        self.identity.as_ref().map(|identity| identity.family())
    }

    /// The chip's own generation, when the identity could be read.
    ///
    /// This is the highest architecture family the device reports. It is the
    /// fact the per-machine selection table routes on, beside the Metal
    /// version, and it is absent when the device reports no architecture
    /// family.
    pub fn architecture(&self) -> Option<GpuFamily> {
        self.identity
            .as_ref()
            .and_then(|identity| identity.architecture())
    }

    /// The Metal version the device runs, when the identity could be read.
    pub fn metal_version(&self) -> Option<GpuFamily> {
        self.identity
            .as_ref()
            .and_then(|identity| identity.metal_version())
    }

    /// The device's recommended maximum working set size, in bytes.
    ///
    /// This is the figure the device publishes for the largest set of
    /// allocations it wants resident at once. A caller that allocates more
    /// than this is asking the device to spill.
    pub fn recommended_max_working_set_bytes(&self) -> u64 {
        self.metal.recommended_max_working_set_size()
    }

    /// Remaining recommended UMA working-set headroom in bytes.
    pub fn uma_headroom_bytes(&self) -> u64 {
        self.metal
            .recommended_max_working_set_size()
            .saturating_sub(self.metal.current_allocated_size() as u64)
    }

    /// Maximum single Metal buffer allocation supported by this device, in bytes.
    pub fn max_buffer_length(&self) -> usize {
        self.metal.max_buffer_length()
    }

    /// Copy `bytes` from one buffer into another and wait for the copy.
    ///
    /// The copy runs on the Metal 3 path: a command buffer, a blit command
    /// encoder, one buffer copy, commit, and wait. The Metal 4 path has no
    /// blit encoder, so a copy is encoded through the Metal 3 command queue
    /// this device holds.
    ///
    /// The timing comes from the same command buffer: the GPU start and end
    /// times it reports, and the host wall-clock time around commit and
    /// completion. The GPU times are what the copy itself cost; the host time
    /// also carries the scheduling and the wait.
    pub fn copy(
        &self,
        source: &Buffer,
        destination: &Buffer,
        bytes: usize,
    ) -> Result<CopyTiming, GpuError> {
        if bytes > source.len() || bytes > destination.len() {
            return Err(GpuError::RangeOutOfBounds {
                offset: 0,
                len: bytes,
                available: source.len().min(destination.len()),
            });
        }
        let command = self.queue.command_buffer().ok_or(GpuError::NoDevice)?;
        command.set_label(Some(COPY_COMMAND_BUFFER_LABEL));
        let encoder = command.blit_command_encoder().ok_or(GpuError::NoDevice)?;
        encoder.copy_buffer_to_buffer(
            &source.inner,
            source.span.start(),
            &destination.inner,
            destination.span.start(),
            bytes,
        );
        encoder.end_encoding();

        let host_start = std::time::Instant::now();
        self.touch_real_commit();
        command.commit();
        command.wait_until_completed();
        let host_seconds = host_start.elapsed().as_secs_f64();

        let status = command.status();
        if status != MTLCommandBufferStatus::Completed {
            let reason = command
                .error()
                .map(|error| error.to_string())
                .unwrap_or_else(|| "no device error was reported".to_string());
            return Err(GpuError::Encode(format!(
                "the copy finished with status {status:?}: {reason}"
            )));
        }
        Ok(CopyTiming {
            gpu_start_seconds: command.gpu_start_time(),
            gpu_end_seconds: command.gpu_end_time(),
            host_seconds,
        })
    }

    /// Allocate a zeroed buffer of `bytes` bytes.
    pub fn buffer(&self, bytes: usize) -> Result<Buffer, GpuError> {
        // Metal rejects a zero-length allocation, so an empty buffer still
        // gets one byte. No kernel dispatches over an empty range.
        let length = bytes.max(1);
        let inner = self
            .metal
            .new_buffer(length, MTLResourceOptions::STORAGE_MODE_SHARED)
            .ok_or(GpuError::AllocationFailed { bytes: length })?;
        let _keepalive = self.keepalive.shared().register_buffer(&inner, length);
        Ok(Buffer {
            inner,
            span: Range {
                start: 0,
                end: length,
            },
            _keepalive,
        })
    }

    /// Allocate a zeroed `StorageModeShared` buffer with
    /// `HAZARD_TRACKING_MODE_UNTRACKED` for GPU-read-only weight/slot pools.
    ///
    /// Uses native `MTLDevice::newBuffer` (`IOGPUMemory`, avoiding
    /// `newBufferWithBytesNoCopy` user-range `IOGeneralMemoryDescriptor` walks),
    /// skips per-command-buffer Metal read/write hazard tracking, and honors
    /// `include_in_residency` (`false` keeps the allocation excluded from the
    /// keep-alive heartbeat and unattached `MTLResidencySet` until promoted via
    /// [`Device::include_residency_buffer`]).
    ///
    /// Callers must never bind the returned buffer as a GPU shader write
    /// destination; host / `MTLIOCommandQueue` writes must be fenced externally.
    pub fn buffer_shared_readonly_with_residency(
        &self,
        bytes: usize,
        include_in_residency: bool,
    ) -> Result<Buffer, GpuError> {
        let length = bytes.max(1);
        let inner = self
            .metal
            .new_buffer(
                length,
                MTLResourceOptions::STORAGE_MODE_SHARED
                    | MTLResourceOptions::HAZARD_TRACKING_MODE_UNTRACKED,
            )
            .ok_or(GpuError::AllocationFailed { bytes: length })?;
        let _keepalive = self.keepalive.shared().register_buffer_with_residency(
            &inner,
            length,
            include_in_residency,
        );
        Ok(Buffer {
            inner,
            span: Range {
                start: 0,
                end: length,
            },
            _keepalive,
        })
    }

    /// Allocate a GPU-only (`StorageModePrivate`) buffer of `bytes` bytes.
    ///
    /// Private buffers have no CPU virtual mapping, so GPU-only model weights
    /// remain wired in device memory without inflating host process RSS.
    pub fn buffer_private(&self, bytes: usize) -> Result<Buffer, GpuError> {
        let length = bytes.max(1);
        let inner = self
            .metal
            .new_buffer(length, MTLResourceOptions::STORAGE_MODE_PRIVATE)
            .ok_or(GpuError::AllocationFailed { bytes: length })?;
        let _keepalive = self.keepalive.shared().register_buffer(&inner, length);
        Ok(Buffer {
            inner,
            span: Range {
                start: 0,
                end: length,
            },
            _keepalive,
        })
    }

    /// Upload `bytes` into a fresh `StorageModePrivate` GPU buffer using a
    /// reusable `StorageModeShared` `staging` buffer and Metal blit copies.
    pub fn upload_private_with_staging(
        &self,
        staging: &mut Buffer,
        bytes: &[u8],
    ) -> Result<Buffer, GpuError> {
        if staging.is_private() {
            return Err(GpuError::Encode(
                "upload_private_with_staging requires a StorageModeShared staging buffer"
                    .to_string(),
            ));
        }
        let dst = self.buffer_private(bytes.len())?;
        if bytes.is_empty() {
            return Ok(dst);
        }
        let chunk_cap = staging.len().max(1);
        let mut offset = 0usize;
        while offset < bytes.len() {
            let chunk = (bytes.len() - offset).min(chunk_cap);
            staging.write_range(0, &bytes[offset..offset + chunk])?;
            let command = self.queue.command_buffer().ok_or(GpuError::NoDevice)?;
            command.set_label(Some(COPY_COMMAND_BUFFER_LABEL));
            let encoder = command.blit_command_encoder().ok_or(GpuError::NoDevice)?;
            encoder.copy_buffer_to_buffer(
                &staging.inner,
                staging.span.start(),
                &dst.inner,
                dst.span.start() + offset,
                chunk,
            );
            encoder.end_encoding();
            self.touch_real_commit();
            command.commit();
            command.wait_until_completed();
            let status = command.status();
            if status != MTLCommandBufferStatus::Completed {
                let reason = command
                    .error()
                    .map(|error| error.to_string())
                    .unwrap_or_else(|| "no device error was reported".to_string());
                return Err(GpuError::Encode(format!(
                    "private buffer upload blit finished with status {status:?}: {reason}"
                )));
            }
            offset += chunk;
        }
        Ok(dst)
    }

    /// Upload `bytes` into a fresh `StorageModePrivate` GPU buffer using a
    /// transient untracked staging buffer.
    pub fn buffer_private_from_bytes(&self, bytes: &[u8]) -> Result<Buffer, GpuError> {
        let stage_len = bytes.len().clamp(1, 64 * 1024 * 1024);
        let mut staging = self.buffer_untracked(stage_len)?;
        self.upload_private_with_staging(&mut staging, bytes)
    }

    /// Allocate a zeroed shared buffer of `bytes` bytes without registering it
    /// in the resident keep-alive tracker.
    ///
    /// Transient and staging buffers use this constructor so they do not bloat
    /// keep-alive residency tracking.
    pub fn buffer_untracked(&self, bytes: usize) -> Result<Buffer, GpuError> {
        let length = bytes.max(1);
        let inner = self
            .metal
            .new_buffer(length, MTLResourceOptions::STORAGE_MODE_SHARED)
            .ok_or(GpuError::AllocationFailed { bytes: length })?;
        Ok(Buffer {
            inner,
            span: Range {
                start: 0,
                end: length,
            },
            _keepalive: None,
        })
    }

    /// Upload a byte slice into a fresh device buffer.
    pub fn buffer_from_bytes(&self, bytes: &[u8]) -> Result<Buffer, GpuError> {
        let buffer = self.buffer(bytes.len())?;
        if !bytes.is_empty() {
            // SAFETY: both pointers address `bytes.len()` readable bytes, and
            // `contents` addresses a fresh shared allocation of at least that
            // many bytes that nothing else references yet.
            unsafe {
                std::ptr::copy_nonoverlapping(bytes.as_ptr(), buffer.contents(), bytes.len());
            }
        }
        Ok(buffer)
    }

    /// A view of `buffer`'s bytes at `offset`, `len` long.
    ///
    /// The view is the same allocation by reference count: binding a view
    /// binds the parent's bytes at the view's own start. This is how the
    /// lane's verify reads a projection's trailing weight rows without a
    /// copy, and it refuses a range that leaves the parent.
    pub fn buffer_view(
        &self,
        buffer: &Buffer,
        offset_bytes: usize,
        len: usize,
    ) -> Result<Buffer, GpuError> {
        let start = buffer.span.start() + offset_bytes;
        let end = start.checked_add(len).ok_or(GpuError::RangeOutOfBounds {
            offset: offset_bytes,
            len,
            available: buffer.len(),
        })?;
        if end > buffer.span.start() + buffer.len() {
            return Err(GpuError::RangeOutOfBounds {
                offset: offset_bytes,
                len,
                available: buffer.len(),
            });
        }
        Ok(Buffer {
            inner: buffer.inner.clone(),
            span: Range { start, end },
            _keepalive: buffer._keepalive.clone(),
        })
    }

    /// Wrap memory Metal does not own as a shared buffer, without copying it.
    ///
    /// `ptr` must address `bytes` bytes that satisfy Metal's alignment and
    /// resource-option requirements and stay valid at a stable address until
    /// `deallocator` runs, which Metal calls when it releases the buffer. A
    /// caller whose memory is an IOSurface passes a deallocator that releases
    /// that surface, so the buffer owns the lifetime its kernels rely on.
    ///
    /// This serves the ANE lane, whose surfaces the service reads through
    /// IOSurface objects and the GPU reads through buffers: one allocation,
    /// two views.
    pub fn buffer_zero_copy<F>(
        &self,
        ptr: NonNull<c_void>,
        bytes: usize,
        deallocator: F,
    ) -> Result<Buffer, GpuError>
    where
        F: Fn(*mut c_void, usize) + Send + Sync + 'static,
    {
        self.buffer_zero_copy_with_residency(ptr, bytes, true, deallocator)
    }

    /// Internal zero-copy wrapper allowing demand-paged virtual arenas to opt out
    /// of eager `MTLResidencySet` registration before the allocation is tracked.
    pub(crate) fn buffer_zero_copy_with_residency<F>(
        &self,
        ptr: NonNull<c_void>,
        bytes: usize,
        include_in_residency: bool,
        deallocator: F,
    ) -> Result<Buffer, GpuError>
    where
        F: Fn(*mut c_void, usize) + Send + Sync + 'static,
    {
        let inner = self
            .metal
            .new_buffer_with_bytes_no_copy_with_deallocator(
                ptr,
                bytes,
                MTLResourceOptions::STORAGE_MODE_SHARED,
                deallocator,
            )
            .ok_or(GpuError::AllocationFailed { bytes })?;
        let _keepalive = self.keepalive.shared().register_buffer_with_residency(
            &inner,
            bytes,
            include_in_residency,
        );
        Ok(Buffer {
            inner,
            span: Range {
                start: 0,
                end: bytes,
            },
            _keepalive,
        })
    }

    /// Internal zero-copy wrapper for GPU-read-only demand-paged virtual arenas
    /// (such as Identity-Slot MoE pools), opting out of GPU write-hazard tracking
    /// and optionally deferring `MTLResidencySet` registration.
    ///
    /// Callers must never bind the returned buffer as a GPU shader write
    /// destination; host / `MTLIOCommandQueue` writes must be fenced externally.
    pub(crate) fn buffer_zero_copy_untracked_with_residency<F>(
        &self,
        ptr: NonNull<c_void>,
        bytes: usize,
        include_in_residency: bool,
        deallocator: F,
    ) -> Result<Buffer, GpuError>
    where
        F: Fn(*mut c_void, usize) + Send + Sync + 'static,
    {
        let inner = self
            .metal
            .new_buffer_with_bytes_no_copy_with_deallocator(
                ptr,
                bytes,
                MTLResourceOptions::STORAGE_MODE_SHARED
                    | MTLResourceOptions::HAZARD_TRACKING_MODE_UNTRACKED,
                deallocator,
            )
            .ok_or(GpuError::AllocationFailed { bytes })?;
        let _keepalive = self.keepalive.shared().register_buffer_with_residency(
            &inner,
            bytes,
            include_in_residency,
        );
        Ok(Buffer {
            inner,
            span: Range {
                start: 0,
                end: bytes,
            },
            _keepalive,
        })
    }

    /// Wrap immutable read-only memory (such as `mmap`'d weight shards) as a
    /// shared buffer without copying it and without GPU write-hazard tracking.
    ///
    /// Callers must never bind the returned buffer (or any view of it) as a
    /// GPU write destination.
    pub fn buffer_zero_copy_readonly<F>(
        &self,
        ptr: NonNull<c_void>,
        bytes: usize,
        deallocator: F,
    ) -> Result<Buffer, GpuError>
    where
        F: Fn(*mut c_void, usize) + Send + Sync + 'static,
    {
        let inner = self
            .metal
            .new_buffer_with_bytes_no_copy_with_deallocator(
                ptr,
                bytes,
                MTLResourceOptions::STORAGE_MODE_SHARED
                    | MTLResourceOptions::HAZARD_TRACKING_MODE_UNTRACKED,
                deallocator,
            )
            .ok_or(GpuError::AllocationFailed { bytes })?;
        let _keepalive = self.keepalive.shared().register_buffer(&inner, bytes);
        Ok(Buffer {
            inner,
            span: Range {
                start: 0,
                end: bytes,
            },
            _keepalive,
        })
    }

    /// Create a shared event, the ordering point GPU work and the ANE's
    /// service both raise and wait on.
    ///
    /// The GPU raises it through the compute encoder's event signal and waits
    /// through the encoder's event wait; the ANE's service shares it through
    /// its Mach port. The caller keeps the returned object for the lane's
    /// life: every value the lane ever names lives on this one event.
    pub fn new_shared_event(
        &self,
    ) -> Result<Retained<ProtocolObject<dyn MTLSharedEvent>>, GpuError> {
        self.metal.new_shared_event().ok_or(GpuError::NoDevice)
    }

    /// Copy several buffer ranges on one command buffer, and wait.
    ///
    /// Each pair copies `bytes` from `source` to `destination` from both
    /// buffers' starts. This is the gated-delta state's snapshot and its
    /// restore: many small buffers, one commit.
    pub fn copy_many(&self, pairs: &[(&Buffer, &Buffer, usize)]) -> Result<(), GpuError> {
        if pairs.is_empty() {
            return Ok(());
        }
        for (source, destination, bytes) in pairs {
            if *bytes > source.len() || *bytes > destination.len() {
                return Err(GpuError::RangeOutOfBounds {
                    offset: 0,
                    len: *bytes,
                    available: source.len().min(destination.len()),
                });
            }
        }
        let command = self.queue.command_buffer().ok_or(GpuError::NoDevice)?;
        let encoder = command.blit_command_encoder().ok_or(GpuError::NoDevice)?;
        for (source, destination, bytes) in pairs {
            encoder.copy_buffer_to_buffer(
                &source.inner,
                source.span.start(),
                &destination.inner,
                destination.span.start(),
                *bytes,
            );
        }
        encoder.end_encoding();
        self.touch_real_commit();
        command.commit();
        command.wait_until_completed();
        let status = command.status();
        if status != MTLCommandBufferStatus::Completed {
            let reason = command
                .error()
                .map(|error| error.to_string())
                .unwrap_or_else(|| "no device error was reported".to_string());
            return Err(GpuError::Encode(format!(
                "the copy finished with status {status:?}: {reason}"
            )));
        }
        Ok(())
    }

    /// Begin encoding a command buffer.
    ///
    /// The buffer comes from the queue's own `commandBuffer`, which is the typed
    /// accessor `mtl-rs` provides for this message. Nothing in this module
    /// sends an Objective-C message by hand.
    ///
    /// Under the attribution instrument the encoder may end this buffer and
    /// open another one when the next dispatch belongs to a different family;
    /// see [`crate::attribution`] for why.
    pub fn encode(&self) -> Result<Encoder<'_>, GpuError> {
        // The caller's setting wins over the process-wide one, so a caller
        // that names the forward's kind and row count is in charge of the
        // label; an ordinary run takes the process-wide setting and is
        // measured by it.
        let setting = attribution::current_setting().or_else(attribution::default_setting);
        if let Some(setting) = &setting {
            setting.instrument.begin_forward(setting.split);
        }
        let command = self.queue.command_buffer().ok_or(GpuError::NoDevice)?;
        command.set_label(Some(COMMAND_BUFFER_LABEL));
        let encoder = command
            .compute_command_encoder()
            .ok_or(GpuError::NoDevice)?;
        if let Some(setting) = &setting {
            setting.instrument.record_buffer();
        }
        Ok(Encoder {
            device: self,
            open: RefCell::new(Some(OpenBuffer {
                family: None,
                kernel: None,
                command,
                encoder,
                last_pipeline: Cell::new(0),
                concurrent: Cell::new(false),
            })),
            closed: RefCell::new(Vec::new()),
            setting,
            arguments: RefCell::new(BTreeMap::new()),
            used_resources: RefCell::new(BTreeMap::new()),
            commit_call_seconds: Cell::new(0.0),
            wait_seconds: Cell::new(0.0),
            host_step_committed: Arc::new(std::sync::atomic::AtomicBool::new(false)),
        })
    }

    /// Begin encoding a command buffer the attribution instrument never
    /// splits or waits inside.
    ///
    /// The ANE lane's command buffers hold event waits that only pass once
    /// the lane's evaluations have been enqueued after the commit, so an
    /// instrument that commits and waits at a rotation would deadlock them.
    /// A forward the lane runs encodes through this constructor instead: the
    /// instrument sees no forward for it, and the buffer runs whole.
    pub fn encode_plain(&self) -> Result<Encoder<'_>, GpuError> {
        let command = self.queue.command_buffer().ok_or(GpuError::NoDevice)?;
        command.set_label(Some(COMMAND_BUFFER_LABEL));
        let encoder = command
            .compute_command_encoder()
            .ok_or(GpuError::NoDevice)?;
        Ok(Encoder {
            device: self,
            open: RefCell::new(Some(OpenBuffer {
                family: None,
                kernel: None,
                command,
                encoder,
                last_pipeline: Cell::new(0),
                concurrent: Cell::new(false),
            })),
            closed: RefCell::new(Vec::new()),
            setting: None,
            arguments: RefCell::new(BTreeMap::new()),
            used_resources: RefCell::new(BTreeMap::new()),
            commit_call_seconds: Cell::new(0.0),
            wait_seconds: Cell::new(0.0),
            host_step_committed: Arc::new(std::sync::atomic::AtomicBool::new(false)),
        })
    }
}

/// The function `name` names, specialized on the constants it declares.
///
/// A function that declares a function constant cannot have a pipeline state
/// built from it until that constant has a value. Metal refuses the pipeline
/// outright rather than reporting an error, and the refusal ends the process,
/// so the constants are supplied here before the pipeline is built.
///
/// Whether `name` lives in `genie-tensor.metallib` (Metal 4.0 / Apple10+ only)
/// rather than the universal Metal 3.1 `genie.metallib`.
///
/// On Metal 3 devices (`routing.runs(TENSOR_KERNEL_STEM) == false`),
/// `Device::open` skips `TENSOR_METALLIB` completely and omits any kernel for
/// which this predicate returns `true` so no Metal 4 function is ever compiled
/// or required on macOS 14/15 or Apple7–Apple9 hardware.
pub fn is_tensor_kernel_name(name: &str) -> bool {
    TENSOR_KERNEL_FUNCTIONS.contains(&name)
        || TENSOR_KERNELS.contains(&name)
        || VISION_TENSOR_KERNELS.contains(&name)
        || QUANT_TENSOR_KERNELS.contains(&name)
        || MLA_TENSOR_KERNELS.contains(&name)
        || BLOCK_SPARSE_TENSOR_KERNELS.contains(&name)
        || PAGED_GQA_SPARSE_TENSOR_KERNELS.contains(&name)
        || RELPOS_ATTENTION_SPLIT_TENSOR_KERNELS.contains(&name)
        || BIDIR_ATTN_TENSOR_KERNELS.contains(&name)
        || SWA_ATTN_TENSOR_KERNELS.contains(&name)
        || MXFP4_TENSOR_KERNELS.contains(&name)
        || MOE_Q3_SINGLE_TENSOR_KERNELS.contains(&name)
        || GGML_LINEAR_TENSOR_KERNELS.contains(&name)
        || crate::metallib::GGML_MOE_TENSOR_KERNELS.contains(&name)
}

/// The values are the committed ones, so the pipeline runs the arithmetic the
/// validation gate's reference computes.
fn specialized_function(
    library: &ProtocolObject<dyn MTLLibrary>,
    name: &'static str,
) -> Result<Retained<ProtocolObject<dyn MTLFunction>>, GpuError> {
    let Some(constants) = crate::identity::constants_for(name) else {
        return library
            .new_function_with_name(name)
            .ok_or_else(|| GpuError::MissingKernel(name.to_string()));
    };

    let values = MTLFunctionConstantValues::new();
    for constant in constants {
        crate::pipeline::set_constant(&values, *constant);
    }
    library
        .new_function_with_name_constant_values(name, &values)
        .map_err(|source| GpuError::Pipeline {
            kernel: name.to_string(),
            source,
        })
}

/// The time the device was busy, and the span the buffers covered.
///
/// The busy time is the union of the intervals: the device may run buffers
/// that do not depend on each other at the same time, and the union is what
/// the device was actually working on. The span is from the first start to
/// the last end.
fn busy_and_span(intervals: &[(f64, f64)]) -> (f64, f64) {
    if intervals.is_empty() {
        return (0.0, 0.0);
    }
    let mut sorted: Vec<(f64, f64)> = intervals.to_vec();
    sorted.sort_by(|left, right| left.0.total_cmp(&right.0));
    let mut busy = 0.0;
    let mut current = sorted[0];
    for (start, end) in sorted.iter().skip(1) {
        if *start <= current.1 {
            current.1 = current.1.max(*end);
        } else {
            busy += current.1 - current.0;
            current = (*start, *end);
        }
    }
    busy += current.1 - current.0;
    let span = intervals
        .iter()
        .map(|(_, end)| *end)
        .fold(f64::MIN, f64::max)
        - intervals
            .iter()
            .map(|(start, _)| *start)
            .fold(f64::MAX, f64::min);
    (busy, span)
}

/// The command buffer being encoded.
struct OpenBuffer {
    /// The family the buffer carries, once a dispatch has said which it is.
    ///
    /// `None` until the first dispatch: a buffer with no dispatch has no
    /// family, and the split rule needs one before it can compare.
    family: Option<KernelFamily>,
    /// The kernel the buffer carries, when the split is at the kernel.
    ///
    /// `None` until the first dispatch, and `None` for the whole of a forward
    /// that is not split at the kernel: such a buffer carries a run of
    /// kernels, and no one kernel's name would describe it.
    kernel: Option<&'static str>,
    command: Retained<ProtocolObject<dyn MTLCommandBuffer>>,
    encoder: Retained<ProtocolObject<dyn MTLComputeCommandEncoder>>,
    /// Address of the most recently bound compute pipeline state on `encoder`
    /// (`0` when unbound), avoiding redundant Objective-C `setComputePipelineState:`
    /// calls across consecutive dispatches of the same kernel.
    last_pipeline: Cell<usize>,
    /// True while `encoder` was opened with `MTLDispatchType::Concurrent`.
    concurrent: Cell<bool>,
}

impl OpenBuffer {
    #[inline]
    pub(super) fn bind_pipeline(&self, pipeline: &ProtocolObject<dyn MTLComputePipelineState>) {
        let addr = std::ptr::from_ref(pipeline) as usize;
        if self.last_pipeline.get() != addr {
            self.encoder.set_compute_pipeline_state(pipeline);
            self.last_pipeline.set(addr);
        }
    }
}

/// Handle to a command buffer committed asynchronously via
/// [`Encoder::flush_checkpoint`] so the caller can encode and submit
/// independent GPU work before awaiting completion via
/// [`Encoder::wait_checkpoint`].
pub struct FlushCheckpoint {
    command: Option<Retained<ProtocolObject<dyn MTLCommandBuffer>>>,
}

/// A command buffer that was ended, waiting to be committed.
struct ClosedBuffer {
    family: KernelFamily,
    /// The kernel the buffer carried, when the split was at the kernel.
    kernel: Option<&'static str>,
    command: Retained<ProtocolObject<dyn MTLCommandBuffer>>,
}

/// One argument slot's value.
///
/// The argument buffer belongs to the encoder that owns it, and a new encoder
/// starts with an empty one. The split opens a new encoder at a family
/// boundary, so without this the dispatches after the boundary would read an
/// empty argument buffer: the kernel would take its pointers and its shape as
/// zero and would do no work at all. The encoder therefore keeps what was
/// bound, and replays it into the new encoder.
enum Argument {
    /// A buffer bound at an index, with the byte offset it starts at.
    Buffer { buffer: Buffer, offset: usize },
    /// Bytes copied into the slot.
    Bytes(Vec<u8>),
}

/// A command buffer being encoded.
///
/// The encoder owns its buffers. With no instrument it owns exactly one, and
/// the encoder behaves as it always has. Under the instrument it may own
/// several, one per family run, and each one's GPU time is that family's.
///
/// The buffers live behind a [`RefCell`] because every method here takes
/// `&self`: the model holds an `&Encoder` for the whole of a forward and
/// dispatches through it, so the encoder cannot ask for `&mut self`.
pub struct Encoder<'a> {
    device: &'a Device,
    /// The buffer being encoded.
    open: RefCell<Option<OpenBuffer>>,
    /// The buffers that were ended, in the order they were ended.
    closed: RefCell<Vec<ClosedBuffer>>,
    /// The instrument, when the forward runs under one.
    setting: Option<Setting>,
    /// What is bound at each argument index.
    ///
    /// The table is kept only when the instrument asked for the split, so an
    /// ordinary run pays nothing for it.
    arguments: RefCell<BTreeMap<usize, Argument>>,
    /// Indirectly referenced buffers declared via `use_resource`, replayed
    /// into rotated encoders under split attribution (deduplicated by `MTLBuffer`
    /// pointer identity, upgrading `Read` to `Read | Write`).
    used_resources: RefCell<BTreeMap<usize, (Buffer, MTLResourceUsage)>>,
    /// The host's time in the commit calls, in seconds.
    commit_call_seconds: Cell<f64>,
    /// The host's time waiting for the device, in seconds.
    ///
    /// The wait is the device's time, not the host's, and the table's host
    /// row leaves it out: the device's work is already in the families' rows.
    wait_seconds: Cell<f64>,
    /// Shared flag flipped to `true` as soon as the final CB1 is committed so
    /// [`HostStepTicket::finish`] refuses synchronous awaits before commit.
    pub(crate) host_step_committed: Arc<std::sync::atomic::AtomicBool>,
}

impl Encoder<'_> {
    /// The buffer being encoded.
    ///
    /// The encoder always has one: a buffer is created with the encoder and
    /// is only ever replaced inside [`Encoder::rotate`], which opens the
    /// replacement before it returns.
    fn open(&self) -> Ref<'_, OpenBuffer> {
        Ref::filter_map(self.open.borrow(), |open| open.as_ref())
            .unwrap_or_else(|_| panic!("the encoder always has an open command buffer"))
    }

    /// Record a dispatch and make sure the open buffer carries what it names.
    ///
    /// The first dispatch names the buffer's family. After that, the split
    /// decides when the buffer ends: at a family change when the split is at
    /// the family, and at a kernel change when the split is at the kernel. A
    /// kernel change is the finer rule, and it covers the family change too,
    /// because a kernel belongs to one family. Without a split the forward
    /// keeps its one buffer and the dispatch census still counts.
    fn note_dispatch(&self, family: KernelFamily, kernel: &'static str) -> Result<(), GpuError> {
        if let Some(setting) = &self.setting {
            setting.instrument.record_dispatch(family, kernel);
        }
        let split = self
            .setting
            .as_ref()
            .map(|setting| setting.split)
            .unwrap_or(attribution::Split::Off);
        let (current_family, current_kernel) = {
            let open = self.open.borrow();
            let current = open.as_ref();
            (
                current.and_then(|open| open.family),
                current.and_then(|open| open.kernel),
            )
        };
        let rotate = match split {
            attribution::Split::Off => false,
            attribution::Split::Family => current_family.is_some_and(|current| current != family),
            attribution::Split::Kernel => current_kernel.is_some_and(|current| current != kernel),
        };
        if rotate {
            return self.rotate(family, kernel);
        }
        let mut open = self.open.borrow_mut();
        if let Some(open) = open.as_mut() {
            if open.family.is_none() {
                open.family = Some(family);
            }
            // The kernel is only the buffer's when the split is at the kernel:
            // otherwise the buffer carries a run of kernels, and the name of
            // the first one would not describe it.
            if open.kernel.is_none() && split == attribution::Split::Kernel {
                open.kernel = Some(kernel);
            }
        }
        Ok(())
    }

    /// End the open buffer and open a new one for the family and the kernel.
    fn rotate(&self, family: KernelFamily, kernel: &'static str) -> Result<(), GpuError> {
        let closed = {
            let mut open = self.open.borrow_mut();
            let Some(buffer) = open.take() else {
                return Ok(());
            };
            buffer.encoder.end_encoding();
            buffer
        };
        // The buffer is committed here, not at the end of the forward. A
        // command queue holds a limited number of command buffers that have
        // been created but not committed, and a forward that ends one buffer
        // per family run runs out of them: the queue blocks when it is asked
        // for one more.
        self.commit(&closed.command);
        self.closed.borrow_mut().push(ClosedBuffer {
            family: closed.family.unwrap_or(family),
            kernel: closed.kernel,
            command: closed.command,
        });
        self.open_buffer(family, kernel)
    }

    /// Commit a buffer, and wait for it when the setting says to.
    ///
    /// The commit is the host's own work: handing the buffer to the device.
    /// The wait that follows is the device's, and the two are timed apart.
    ///
    /// The wait is taken here, at the rotation, when the setting asks for it:
    /// the device then runs the buffers in the order they were encoded, the
    /// way the dispatches inside the engine's one buffer run in order, and
    /// the device's idle at the boundaries is measurable.
    fn commit(&self, command: &Retained<ProtocolObject<dyn MTLCommandBuffer>>) {
        let started = std::time::Instant::now();
        self.device.touch_real_commit();
        command.commit();
        self.commit_call_seconds
            .set(self.commit_call_seconds.get() + started.elapsed().as_secs_f64());
        // The records file is written here, so a run that is killed part way
        // through a forward leaves what it measured behind. The write is the
        // instrument's own bookkeeping, and it is bounded, so it stays off the
        // forward's measured time.
        if let Some(setting) = &self.setting {
            setting.instrument.flush();
        }
        if self
            .setting
            .as_ref()
            .is_some_and(|setting| setting.wait_each)
        {
            self.wait(command);
        }
    }

    /// Wait for a committed buffer to complete.
    ///
    /// The wait is the device's time, and it is timed apart from the host's
    /// own work. A caller that wants the host's time takes the wall time
    /// less this.
    fn wait(&self, command: &Retained<ProtocolObject<dyn MTLCommandBuffer>>) {
        let started = std::time::Instant::now();
        command.wait_until_completed();
        self.wait_seconds
            .set(self.wait_seconds.get() + started.elapsed().as_secs_f64());
    }

    /// Open a command buffer for the family and the kernel.
    fn open_buffer(&self, family: KernelFamily, kernel: &'static str) -> Result<(), GpuError> {
        let command = self
            .device
            .queue
            .command_buffer()
            .ok_or(GpuError::NoDevice)?;
        command.set_label(Some(COMMAND_BUFFER_LABEL));
        let encoder = command
            .compute_command_encoder()
            .ok_or(GpuError::NoDevice)?;
        if let Some(setting) = &self.setting {
            setting.instrument.record_buffer();
        }
        let split = self
            .setting
            .as_ref()
            .map(|setting| setting.split)
            .unwrap_or(attribution::Split::Off);
        *self.open.borrow_mut() = Some(OpenBuffer {
            family: Some(family),
            kernel: if split == attribution::Split::Kernel {
                Some(kernel)
            } else {
                None
            },
            command,
            encoder,
            last_pipeline: Cell::new(0),
            concurrent: Cell::new(false),
        });
        // The new encoder starts with an empty argument buffer, so the
        // arguments the forward has already bound are given to it here.
        self.replay_arguments();
        Ok(())
    }

    /// The device this encoder records work for.
    pub fn device(&self) -> &Device {
        self.device
    }

    /// Whether this encoder is currently inside an active [`Self::with_concurrent`] scope.
    #[inline]
    pub(crate) fn is_concurrent(&self) -> bool {
        self.open
            .borrow()
            .as_ref()
            .is_some_and(|buffer| buffer.concurrent.get())
    }

    /// Issue a device-buffer memory barrier (`MTLBarrierScope::Buffers`) when
    /// encoding inside [`Self::with_concurrent`]; no-op in serial mode.
    #[inline]
    pub fn memory_barrier_buffers(&self) {
        let open = self.open.borrow();
        if let Some(buffer) = open.as_ref() {
            if buffer.concurrent.get() {
                buffer
                    .encoder
                    .memory_barrier_with_scope(MTLBarrierScope::Buffers);
            }
        }
    }

    /// Execute `f` inside a scoped `MTLDispatchType::Concurrent` compute pass on
    /// the current command buffer so independent dispatches overlap on idle GPU
    /// cores, separated only by explicit [`Self::memory_barrier_buffers`] calls.
    ///
    /// Under per-family / per-kernel attribution splitting (`setting.is_some()`),
    /// runs `f` directly in serial mode so split instrumentation stays intact.
    pub fn with_concurrent<R>(
        &self,
        f: impl FnOnce() -> Result<R, GpuError>,
    ) -> Result<R, GpuError> {
        if self.setting.is_some() {
            return f();
        }
        let already_concurrent = {
            let mut open = self.open.borrow_mut();
            let Some(buffer) = open.as_mut() else {
                return Err(GpuError::Encode(
                    "with_concurrent called on closed encoder".into(),
                ));
            };
            if buffer.concurrent.get() {
                true
            } else {
                buffer.encoder.end_encoding();
                let conc = buffer
                    .command
                    .compute_command_encoder_with_dispatch_type(MTLDispatchType::CONCURRENT)
                    .ok_or(GpuError::NoDevice)?;
                buffer.encoder = conc;
                buffer.last_pipeline.set(0);
                buffer.concurrent.set(true);
                false
            }
        };
        let res = f();
        if !already_concurrent {
            let mut open = self.open.borrow_mut();
            if let Some(buffer) = open.as_mut() {
                buffer.encoder.end_encoding();
                let serial = buffer
                    .command
                    .compute_command_encoder()
                    .ok_or(GpuError::NoDevice)?;
                buffer.encoder = serial;
                buffer.last_pipeline.set(0);
                buffer.concurrent.set(false);
            }
        }
        res
    }

    /// Number of closed split command buffers currently recorded on this encoder.
    #[cfg(all(test, feature = "device-tests"))]
    pub(crate) fn closed_count(&self) -> usize {
        self.closed.borrow().len()
    }

    /// Whether this device runs the tensor-operations affine 4-bit matmul.
    ///
    /// The answer is the device's, not the caller's: the routing resolved at
    /// startup says which kernel file serves the block family, and the tensor
    /// library is loaded only by a device the routing resolves to the kernel
    /// it carries. A device without the M5's matrix units therefore answers
    /// false and the caller keeps the shipped kernel.
    pub fn supports_tensor_matmul(&self) -> bool {
        self.device.supports_tensor_matmul()
    }

    /// Whether this device runs the Metal 4 tensor-operations affine 5-bit matmul.
    pub fn supports_q5_tensor_matmul(&self) -> bool {
        self.device.supports_q5_tensor_matmul()
    }

    /// Whether this device runs the Metal 4 tensor-operations affine 6-bit matmul.
    pub fn supports_q6_tensor_matmul(&self) -> bool {
        self.device.supports_q6_tensor_matmul()
    }

    /// Whether this device runs the Metal 4 tensor-operations affine 8-bit matmul.
    pub fn supports_q8_tensor_matmul(&self) -> bool {
        self.device.supports_q8_tensor_matmul()
    }

    /// Whether this device runs the Apple10 Metal 4 Grouped MoE GEMM pipelines.
    pub fn supports_moe_tensor_gemm(&self) -> bool {
        self.device.supports_moe_tensor_gemm()
    }

    /// Whether this device runs the Apple10 Metal 4 `attn_relpos_tensor_hd128` pipeline.
    pub fn supports_relpos_attention_tensor_hd128(&self) -> bool {
        self.device.supports_relpos_attention_tensor_hd128()
    }

    /// Whether this device runs the Apple10+ Metal 4 `nn_mla_tensor` pipelines.
    pub fn supports_mla_tensor(&self) -> bool {
        self.device.supports_mla_tensor()
    }

    /// Whether this device runs the Apple10+ Metal 4 `nn_block_sparse_tensor` pipelines.
    pub fn supports_block_sparse_tensor(&self) -> bool {
        self.device.supports_block_sparse_tensor()
    }

    /// Whether this device runs the Apple10+ Metal 4 `nn_paged_gqa_sparse_tensor` pipelines.
    pub fn supports_paged_gqa_sparse_tensor(&self) -> bool {
        self.device.supports_paged_gqa_sparse_tensor()
    }

    /// Whether this device runs the Apple10+ Metal 4 `nn_ggml_linear_tensor`
    /// dense `Q8_0`/`Q5_K` `matmul2d` pipelines.
    pub fn supports_ggml_linear_tensor(&self) -> bool {
        self.device.supports_ggml_linear_tensor()
    }

    /// Whether this device runs the Apple10+ Metal 4 `nn_bidir_attn_tensor` pipelines.
    pub fn supports_bidir_attn_tensor(&self) -> bool {
        self.device.supports_bidir_attn_tensor()
    }

    /// Whether this device runs the Apple10+ Metal 4 `nn_swa_attn_tensor` pipelines.
    pub fn supports_swa_attn_tensor(&self) -> bool {
        self.device.supports_swa_attn_tensor()
    }

    /// Whether this device runs the Apple10 Metal 4 `attn_relpos_paged_tensor_hd128` pipeline.
    pub fn supports_relpos_paged_attention_tensor_hd128(&self) -> bool {
        self.device.supports_relpos_paged_attention_tensor_hd128()
    }

    /// Whether this device runs the Apple10 Metal 4 GQA-2 `attn_relpos_paged_tensor_gqa2_hd128` pipeline.
    pub fn supports_relpos_paged_attention_tensor_gqa2_hd128(&self) -> bool {
        self.device
            .supports_relpos_paged_attention_tensor_gqa2_hd128()
    }

    /// Whether this device runs the Apple10 Metal 4 `attn_relpos_paged_tensor_int8_hd128` pipeline.
    pub fn supports_relpos_paged_attention_tensor_int8_hd128(&self) -> bool {
        self.device
            .supports_relpos_paged_attention_tensor_int8_hd128()
    }

    /// Whether this device runs the Apple10 Metal 4 GQA-2 `attn_relpos_paged_tensor_gqa2_int8_hd128` pipeline.
    pub fn supports_relpos_paged_attention_tensor_gqa2_int8_hd128(&self) -> bool {
        self.device
            .supports_relpos_paged_attention_tensor_gqa2_int8_hd128()
    }

    /// Whether this device runs the Apple10 Metal 4 GQA (`2..=4`) `attn_relpos_paged_tensor_gqa_hd128` pipeline.
    pub fn supports_relpos_paged_attention_tensor_gqa_hd128(&self) -> bool {
        self.device
            .supports_relpos_paged_attention_tensor_gqa_hd128()
    }

    /// Whether this device runs the Apple10 Metal 4 GQA (`2..=4`) `attn_relpos_paged_tensor_gqa_int8_hd128` pipeline.
    pub fn supports_relpos_paged_attention_tensor_gqa_int8_hd128(&self) -> bool {
        self.device
            .supports_relpos_paged_attention_tensor_gqa_int8_hd128()
    }

    /// Whether this device runs the Apple10 Metal 4 `bfloat` Split-KV GQA paged attention pipeline.
    pub fn supports_relpos_paged_attention_tensor_gqa_split_hd128(&self) -> bool {
        self.device
            .supports_relpos_paged_attention_tensor_gqa_split_hd128()
    }

    /// Whether this device compiled the Apple10 Metal 4 native
    /// `simdgroup_matrix<bfloat, 8, 8>` BF16 matmul kernel.
    pub fn supports_bf16_bfloat_mma(&self) -> bool {
        self.device.supports_bf16_bfloat_mma()
    }

    /// Whether this device runs the zero-staging Metal 4 BF16 tensor matmul.
    pub fn supports_bf16_tensor_matmul(&self) -> bool {
        self.device.supports_bf16_tensor_matmul()
    }

    /// Whether this device runs the zero-staging Metal 4 10-bit FP16-activation BF16 tensor matmul.
    pub fn supports_bf16_f16a_tensor_matmul(&self) -> bool {
        self.device.supports_bf16_f16a_tensor_matmul()
    }

    /// Whether this device compiled the fused Metal 4 ViT BF16 pipeline.
    pub fn supports_vision_tensor_fast_path(&self) -> bool {
        self.device.supports_vision_tensor_fast_path()
    }

    pub fn supports_vision_interleaved_tensor_fast_path(&self) -> bool {
        self.device.supports_vision_interleaved_tensor_fast_path()
    }

    /// Whether this device compiled the many-row `simdgroup_matrix` BF16 matmul.
    pub fn supports_bf16_mma(&self) -> bool {
        self.device.supports_bf16_mma()
    }

    /// Whether this device compiled the two-pass Split-K BF16 matmul.
    pub fn supports_bf16_splitk(&self) -> bool {
        self.device.supports_bf16_splitk()
    }

    /// Whether this device compiled the low-SRAM coalesced `bf16_matmul_row` pipeline.
    pub fn supports_bf16_row(&self) -> bool {
        self.device.supports_bf16_row()
    }

    /// Whether this device compiled the multi-projection `bf16_matmul_row_{pair,triple,quad}` pipelines.
    pub fn supports_bf16_multi_proj(&self) -> bool {
        self.device.supports_bf16_multi_proj()
    }

    /// Whether this device compiled the fused dense BF16 `gate + up + SwiGLU`
    /// gated TensorOps kernel (`bf16_f16a_matmul_gate_up_swiglu_gated_tensor_sk8_m16_to_f16`).
    pub fn supports_bf16_f16a_gate_up_swiglu_gated(&self) -> bool {
        self.device.supports_bf16_f16a_gate_up_swiglu_gated()
    }

    /// Whether this device compiled the `q5_matmul_skinny` (`M = 2..=8`) HMMA pipeline.
    pub fn supports_q5_skinny(&self) -> bool {
        self.device.supports_q5_skinny()
    }

    /// Whether this device compiled the `q6_matmul_skinny` (`M = 2..=8`) HMMA pipeline.
    pub fn supports_q6_skinny(&self) -> bool {
        self.device.supports_q6_skinny()
    }

    /// Whether this device compiled the `q8_matmul_skinny` (`M = 2..=8`) HMMA pipeline.
    pub fn supports_q8_skinny(&self) -> bool {
        self.device.supports_q8_skinny()
    }

    /// Whether this device compiled the pre-converted `(x_half, row_sums)` `Q8G64` skinny HMMA
    /// pipelines (`skinny_f32_to_f16_rowsums` + `q8_matmul_skinny_f16_r1_n{1,2}_s4`).
    pub fn supports_q8_skinny_f16(&self) -> bool {
        self.device.supports_q8_skinny_f16()
    }

    /// Whether this device compiled the multi-projection `q8_matmul_row_{pair,triple,quad}` pipelines.
    pub fn supports_q8_multi_proj(&self) -> bool {
        self.device.supports_q8_multi_proj()
    }

    /// Whether this device compiled the multi-projection `q8_matmul_skinny_{pair,triple,quad}` pipelines.
    pub fn supports_q8_skinny_multi_proj(&self) -> bool {
        self.device.supports_q8_skinny_multi_proj()
    }

    /// Whether single-token Gated DeltaNet decode optimizations are enabled.
    pub fn supports_gdn_decode_opt(&self) -> bool {
        self.device.supports_gdn_decode_opt()
    }

    /// Whether this device supports the fused single-token decode MLP suffix.
    pub fn supports_fused_mlp(&self) -> bool {
        self.device.supports_fused_mlp()
    }

    /// Whether this device supports the small-M (`M = 2..=16`) `simdgroup_matrix` Q4 matmul.
    pub fn supports_skinny_qmm(&self) -> bool {
        self.device.supports_skinny_qmm()
    }

    /// Whether this device supports the small-M (`M = 2..=3`) register-tiled Q4 decode matmul.
    pub fn supports_decode_r2(&self) -> bool {
        self.device.supports_decode_r2()
    }

    /// Whether this device supports paged multi-row (`q_len = 2..=16`) MMA attention.
    pub fn supports_multirow_attn(&self) -> bool {
        self.device.supports_multirow_attn()
    }

    /// Whether the named paired single-token decode kernel is compiled and admitted.
    pub fn supports_q4_decode_pair_kernel(&self, kernel: &str) -> bool {
        self.device.supports_q4_decode_pair_kernel(kernel)
    }

    /// Whether the ordinary PSOs can serve the Apple8 exact text block.
    pub fn supports_apple8_exact_block(&self) -> bool {
        self.device.supports_apple8_exact_block()
    }

    /// Whether this device can run the GQA prefill attention for one shape.
    pub fn supports_attention_gqa(&self, shape: AttentionShape) -> bool {
        self.device.supports_attention_gqa(shape)
    }

    /// Whether this device runs the Apple10 Metal 4 W4A8 (`int8 x int8 -> int32`)
    /// affine Q4G64 tensor matmul.
    pub fn supports_w4a8_tensor_matmul(&self) -> bool {
        self.device.supports_w4a8_tensor_matmul()
    }

    /// Whether this device runs the Apple10 fused-epilogue & split-K FP16 Q4G64 tensor matmuls.
    pub fn supports_q4_f16_fused(&self) -> bool {
        self.device.supports_q4_f16_fused()
    }

    /// Whether this device compiled the fused FP32->padded-FP16 norm/gate bridge kernels.
    pub fn supports_f16_bridge_norms(&self) -> bool {
        self.device.supports_f16_bridge_norms()
    }

    /// Whether this device compiled the 1-pass register-resident FP32 GDN prefill scan (`head_dim = 128`).
    pub fn supports_gdn_scan_prefill_f32_d128(&self) -> bool {
        self.device.supports_gdn_scan_prefill_f32_d128()
    }

    /// Whether this device supports Apple10 Metal 4 TensorOps causal paged BF16 prefill attention.
    pub fn supports_paged_prefill_tensor_bf16(&self) -> bool {
        self.device.supports_paged_prefill_tensor_bf16()
    }

    /// Whether this device runs the Apple10+ Metal 4 MXU-repacked W4A8 kernels.
    pub fn supports_w4a8_mxu(&self) -> bool {
        self.device.supports_w4a8_mxu()
    }

    /// Whether this device runs the simdgroup-per-row affine 4-bit matmul.
    ///
    /// The answer is the device's, not the caller's: the routing resolved at
    /// startup says which kernel file serves the decode family, and a device
    /// the routing does not resolve to this kernel keeps the shipped one-row
    /// kernel.
    pub fn supports_row_matmul(&self) -> bool {
        self.device.supports_row_matmul()
    }

    /// Whether this device runs the half-operand simdgroup-matrix matmul.
    ///
    /// The answer is the device's, not the caller's: the routing resolved at
    /// startup says which kernel file serves the block family, and a device
    /// the routing does not resolve to this kernel keeps the shipped float32
    /// kernel.
    pub fn supports_half_mma(&self) -> bool {
        self.device.supports_half_mma()
    }

    /// Whether this device supports the Apple8 wide-M (`M >= 64`) prefill Q4 GEMM.
    pub fn supports_wide_gemm(&self) -> bool {
        self.device.supports_wide_gemm()
    }

    /// Whether this device supports two-pass pre-tiled wide-M (`M >= 320`) Q4 prefill GEMM.
    pub fn supports_tiled_wide_gemm(&self) -> bool {
        self.device.supports_tiled_wide_gemm()
    }

    /// Whether this device supports two-pass pre-tiled FP16 `simdgroup_matrix`
    /// matmul (`mma_f32_to_f16` + `f16_matmul_mma_tiled`), decoupled from
    /// Apple8-only [`Self::supports_wide_gemm`].
    pub fn supports_f16_matmul_mma_tiled(&self) -> bool {
        self.device.supports_f16_matmul_mma_tiled()
    }

    /// Whether this device supports Apple10+ planar `Q5G64` `W5A8` repacking and matmuls.
    pub fn supports_planar_q5(&self) -> bool {
        self.device.supports_planar_q5()
    }

    /// Whether this device supports Apple8 wide-M (`M >= 64`) Q8 prefill GEMM.
    pub fn supports_q8_wide_gemm(&self) -> bool {
        self.device.supports_q8_wide_gemm()
    }

    /// Whether this device supports two-pass pre-tiled wide-M (`M >= 320`) Q8 prefill GEMM.
    pub fn supports_q8_tiled_wide_gemm(&self) -> bool {
        self.device.supports_q8_tiled_wide_gemm()
    }

    /// Whether this encoder's device supports single-pass tiled MMA causal paged
    /// prefill attention (`prefill_attn_mma`).
    pub fn supports_prefill_attn_mma(&self) -> bool {
        self.device.supports_prefill_attn_mma()
    }

    /// Whether this encoder's device supports GPU speculative draft tree
    /// selection (`draft_select_tree_gpu`).
    pub fn supports_draft_select_tree(&self) -> bool {
        self.device.supports_draft_select_tree()
    }

    /// Whether this encoder's device supports the shape-generic contiguous
    /// factored single-token Q4G64 decode kernels (`q4_decode_g64_*`).
    pub fn supports_q4_decode_g64(&self) -> bool {
        self.device.supports_q4_decode_g64()
    }

    /// Bind a kernel and dispatch it over a one-dimensional grid.
    pub fn dispatch_1d(&self, kernel: &'static str, threads: usize) -> Result<(), GpuError> {
        self.dispatch(kernel, threads, 1, 1)
    }

    /// Bind a kernel and dispatch it over a two-dimensional grid.
    ///
    /// Grid coordinates are `(x, y)`; `x` is the fast axis. A zero-sized
    /// grid is dropped rather than dispatched, because Metal rejects it.
    pub fn dispatch(
        &self,
        kernel: &'static str,
        x: usize,
        y: usize,
        z: usize,
    ) -> Result<(), GpuError> {
        if self.setting.is_some() {
            let family = match kernel {
                Q4_TENSOR_W4A8_KERNEL
                | Q4_TENSOR_W4A8_BF16_KERNEL
                | Q4_TENSOR_W4A8_M64_KERNEL
                | Q4_TENSOR_W4A8_BF16_M64_KERNEL
                | Q4_TENSOR_W4A8_M32_KERNEL
                | Q4_TENSOR_W4A8_BF16_M32_KERNEL
                | Q5_SKINNY_KERNEL
                | Q6_SKINNY_KERNEL
                | Q8_SKINNY_KERNEL
                | F32_TO_I8_G64_KERNEL
                | BF16_TO_I8_G64_KERNEL => KernelFamily::Matmul,
                MUL_SIGMOID_TO_I8_G64_KERNEL => KernelFamily::GatedDelta,
                _ => KernelFamily::classify(kernel),
            };
            self.note_dispatch(family, kernel)?;
        }
        let pipeline = self
            .device
            .pipelines
            .get(kernel)
            .ok_or_else(|| GpuError::MissingKernel(kernel.to_string()))?;
        let open = self.open();
        open.bind_pipeline(pipeline);

        let grid = MTLSize {
            width: x,
            height: y,
            depth: z,
        };
        // One thread per element keeps every kernel's arithmetic independent,
        // so the threadgroup size is a scheduling detail and never a
        // correctness one.
        let group = MTLSize {
            width: 64,
            height: 1,
            depth: 1,
        };
        if grid.width == 0 || grid.height == 0 || grid.depth == 0 {
            return Ok(());
        }
        open.encoder.dispatch_threads(grid, group);
        Ok(())
    }

    /// Bind a kernel and dispatch whole threadgroups.
    ///
    /// [`Encoder::dispatch`] cannot serve a kernel that synchronises its own
    /// threads. `dispatch_threads` covers a grid by splitting it into
    /// threadgroups, and the last threadgroup is short when the grid is not a
    /// multiple of the group width; a barrier in such a group is undefined and
    /// on some devices it hangs. `dispatch_threadgroups` sizes the grid in
    /// threadgroups instead, so every group dispatched is full.
    ///
    /// `threads` is threads per threadgroup and has to be a multiple of the
    /// simdgroup width, because a kernel using this reduction folds each
    /// simdgroup separately and then combines them.
    pub fn dispatch_threadgroups(
        &self,
        kernel: &'static str,
        groups_x: usize,
        groups_y: usize,
        threads: usize,
    ) -> Result<(), GpuError> {
        if threads == 0 || !threads.is_multiple_of(SIMDGROUP_WIDTH) || threads > MAX_THREADGROUP {
            return Err(GpuError::ThreadgroupShape {
                kernel: kernel.to_string(),
                threads,
            });
        }
        if self.setting.is_some() {
            let family = match kernel {
                Q4_TENSOR_W4A8_KERNEL
                | Q4_TENSOR_W4A8_BF16_KERNEL
                | Q4_TENSOR_W4A8_M64_KERNEL
                | Q4_TENSOR_W4A8_BF16_M64_KERNEL
                | Q4_TENSOR_W4A8_M32_KERNEL
                | Q4_TENSOR_W4A8_BF16_M32_KERNEL
                | Q5_SKINNY_KERNEL
                | Q6_SKINNY_KERNEL
                | Q8_SKINNY_KERNEL
                | F32_TO_I8_G64_KERNEL
                | BF16_TO_I8_G64_KERNEL => KernelFamily::Matmul,
                MUL_SIGMOID_TO_I8_G64_KERNEL => KernelFamily::GatedDelta,
                _ => KernelFamily::classify(kernel),
            };
            self.note_dispatch(family, kernel)?;
        }
        let pipeline = self
            .device
            .pipelines
            .get(kernel)
            .ok_or_else(|| GpuError::MissingKernel(kernel.to_string()))?;
        let open = self.open();
        open.bind_pipeline(pipeline);

        let groups = MTLSize {
            width: groups_x,
            height: groups_y,
            depth: 1,
        };
        let group = MTLSize {
            width: threads,
            height: 1,
            depth: 1,
        };
        if groups.width == 0 || groups.height == 0 {
            return Ok(());
        }
        open.encoder.dispatch_threadgroups(groups, group);
        Ok(())
    }

    /// Bind a kernel and dispatch whole threadgroups over a three-dimensional grid
    /// (`groups_x`, `groups_y`, `groups_z`) of one-dimensional threadgroups (`threads`).
    pub fn dispatch_threadgroups_3d(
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
            self.note_dispatch(KernelFamily::classify(kernel), kernel)?;
        }
        let pipeline = self
            .device
            .pipelines
            .get(kernel)
            .ok_or_else(|| GpuError::MissingKernel(kernel.to_string()))?;
        let open = self.open();
        open.bind_pipeline(pipeline);
        let groups = MTLSize {
            width: groups_x,
            height: groups_y,
            depth: groups_z,
        };
        let group = MTLSize {
            width: threads,
            height: 1,
            depth: 1,
        };
        if groups.width == 0 || groups.height == 0 || groups.depth == 0 {
            return Ok(());
        }
        open.encoder.dispatch_threadgroups(groups, group);
        Ok(())
    }

    /// Bind a kernel and dispatch whole threadgroups over a two-dimensional
    /// grid of two-dimensional threadgroups.
    ///
    /// [`Encoder::dispatch_threadgroups`] gives every threadgroup one row of
    /// lanes, which is all the engine's kernels want. The ANE lane's tile
    /// kernels stage a two-dimensional tile between threadgroup memory and
    /// registers, so their threadgroups are two-dimensional too: the grid is
    /// `(groups_x, groups_y)` threadgroups of `(threads_x, threads_y)`
    /// threads, and the kernel reads both coordinates off the tile. The
    /// threadgroup's width stays a whole number of simdgroups and inside the
    /// device's bound, the same rules the one-dimensional dispatch states.
    pub fn dispatch_threadgroups2d(
        &self,
        kernel: &'static str,
        groups_x: usize,
        groups_y: usize,
        threads_x: usize,
        threads_y: usize,
    ) -> Result<(), GpuError> {
        if threads_x == 0
            || threads_y == 0
            || !threads_x.is_multiple_of(SIMDGROUP_WIDTH)
            || threads_x * threads_y > MAX_THREADGROUP
        {
            return Err(GpuError::ThreadgroupShape {
                kernel: kernel.to_string(),
                threads: threads_x * threads_y,
            });
        }
        if self.setting.is_some() {
            let family = match kernel {
                Q4_TENSOR_W4A8_KERNEL
                | Q4_TENSOR_W4A8_BF16_KERNEL
                | Q4_TENSOR_W4A8_M64_KERNEL
                | Q4_TENSOR_W4A8_BF16_M64_KERNEL
                | Q4_TENSOR_W4A8_M32_KERNEL
                | Q4_TENSOR_W4A8_BF16_M32_KERNEL
                | Q5_SKINNY_KERNEL
                | Q6_SKINNY_KERNEL
                | Q8_SKINNY_KERNEL
                | F32_TO_I8_G64_KERNEL
                | BF16_TO_I8_G64_KERNEL => KernelFamily::Matmul,
                MUL_SIGMOID_TO_I8_G64_KERNEL => KernelFamily::GatedDelta,
                _ => KernelFamily::classify(kernel),
            };
            self.note_dispatch(family, kernel)?;
        }
        let pipeline = self
            .device
            .pipelines
            .get(kernel)
            .ok_or_else(|| GpuError::MissingKernel(kernel.to_string()))?;
        let open = self.open();
        open.bind_pipeline(pipeline);

        let groups = MTLSize {
            width: groups_x,
            height: groups_y,
            depth: 1,
        };
        let group = MTLSize {
            width: threads_x,
            height: threads_y,
            depth: 1,
        };
        if groups.width == 0 || groups.height == 0 {
            return Ok(());
        }
        open.encoder.dispatch_threadgroups(groups, group);
        Ok(())
    }

    /// Bind a buffer to an argument index.
    pub fn bind(&self, index: usize, buffer: &Buffer) {
        self.bind_at(index, buffer, 0);
    }

    /// Bind a byte offset relative to this buffer's start to an argument index.
    ///
    /// The offset is how one buffer serves as several kernel views: the gated
    /// delta convolution holds its query and key as adjacent blocks, and both
    /// are read as separate arguments.
    ///
    /// # Panics
    ///
    /// Panics if the offset exceeds the span of the buffer.
    pub fn bind_at(&self, index: usize, buffer: &Buffer, offset: usize) {
        assert!(
            offset <= buffer.len(),
            "an argument view must start inside its buffer"
        );
        let offset = buffer.span.start() + offset;
        if self
            .setting
            .as_ref()
            .is_some_and(|setting| setting.split.is_split())
        {
            self.record_argument(
                index,
                Argument::Buffer {
                    buffer: buffer.clone(),
                    offset,
                },
            );
        }
        self.open()
            .encoder
            .set_buffer(Some(&buffer.inner), offset, index);
    }

    /// Copy `bytes` into one argument slot and bind it at `index`.
    ///
    /// Every setter below funnels through here, so the stack buffer is always
    /// the padded slot size and a setter can never write past it.
    fn set_slot(&self, index: usize, bytes: &[u8]) {
        assert!(
            bytes.len() <= SLOT_BYTES,
            "an argument slot holds at most {SLOT_BYTES} bytes, got {}",
            bytes.len()
        );
        let mut slot = Slot([0u8; SLOT_BYTES]);
        slot.0[..bytes.len()].copy_from_slice(bytes);
        if self
            .setting
            .as_ref()
            .is_some_and(|setting| setting.split.is_split())
        {
            self.record_argument(index, Argument::Bytes(bytes.to_vec()));
        }
        self.open()
            .encoder
            .set_bytes(NonNull::from(&mut slot).cast(), bytes.len(), index);
    }

    /// Copy a struct argument wider than the scalar slot and bind it.
    ///
    /// The ANE lane's parameter blocks are plain `uint` fields, which Metal
    /// lays out back to back: the bytes go up in the kernel's own order. A
    /// slot of sixty-four bytes covers every block the lane declares, and the
    /// assert names anything wider before it can run past the stack buffer.
    pub fn set_bytes(&self, index: usize, bytes: &[u8]) {
        const WIDE_SLOT: usize = 128;
        assert!(
            bytes.len() <= WIDE_SLOT,
            "a wide argument slot holds at most {WIDE_SLOT} bytes, got {}",
            bytes.len()
        );
        #[repr(align(16))]
        struct WideSlot([u8; WIDE_SLOT]);
        let mut slot = WideSlot([0u8; WIDE_SLOT]);
        slot.0[..bytes.len()].copy_from_slice(bytes);
        if self
            .setting
            .as_ref()
            .is_some_and(|setting| setting.split.is_split())
        {
            self.record_argument(index, Argument::Bytes(bytes.to_vec()));
        }
        self.open()
            .encoder
            .set_bytes(NonNull::from(&mut slot).cast(), bytes.len(), index);
    }

    /// Copy an inline constant buffer up to Metal's 4 KiB `setBytes` limit.
    pub(crate) fn set_inline_bytes(&self, index: usize, bytes: &[u8]) {
        const INLINE_LIMIT: usize = 4096;
        assert!(
            bytes.len() <= INLINE_LIMIT,
            "an inline argument slot holds at most {INLINE_LIMIT} bytes, got {}",
            bytes.len()
        );
        #[repr(align(16))]
        struct InlineSlot([u8; INLINE_LIMIT]);
        let mut slot = InlineSlot([0u8; INLINE_LIMIT]);
        slot.0[..bytes.len()].copy_from_slice(bytes);
        if self
            .setting
            .as_ref()
            .is_some_and(|setting| setting.split.is_split())
        {
            self.record_argument(index, Argument::Bytes(bytes.to_vec()));
        }
        self.open()
            .encoder
            .set_bytes(NonNull::from(&mut slot).cast(), bytes.len(), index);
    }

    /// Keep what was bound at an index, so a new encoder can be given it.
    ///
    /// The table is kept only when the instrument asked for the split. An
    /// ordinary run never opens a second encoder, so it never needs the
    /// table, and it must not pay for keeping it.
    fn record_argument(&self, index: usize, argument: Argument) {
        if !self
            .setting
            .as_ref()
            .is_some_and(|setting| setting.split.is_split())
        {
            return;
        }
        self.arguments.borrow_mut().insert(index, argument);
    }

    /// Bind everything the table holds to the open encoder.
    ///
    /// This is what makes the split faithful: the new encoder starts with an
    /// empty argument buffer, and this gives it the arguments the forward had
    /// already bound. The dispatches after the boundary then read the same
    /// arguments the dispatches before it read.
    fn replay_arguments(&self) {
        let arguments = self.arguments.borrow();
        let open = self.open();
        for (index, argument) in arguments.iter() {
            match argument {
                Argument::Buffer { buffer, offset } => {
                    open.encoder
                        .set_buffer(Some(&buffer.inner), *offset, *index);
                }
                Argument::Bytes(bytes) => {
                    if let Some(ptr) = NonNull::new(bytes.as_ptr().cast::<c_void>().cast_mut()) {
                        open.encoder.set_bytes(ptr, bytes.len(), *index);
                    }
                }
            }
        }
        let used = self.used_resources.borrow();
        for (buffer, usage) in used.values() {
            let resource: &ProtocolObject<dyn MTLResource> =
                ProtocolObject::from_ref(&*buffer.inner);
            open.encoder.use_resource(resource, *usage);
        }
    }

    /// Declare an indirectly addressed buffer (passed via GPU address inside an
    /// inline constant struct) as resident and hazard-tracked for reads.
    pub fn use_resource_read(&self, buffer: &Buffer) {
        self.use_resource_with_usage(buffer, MTLResourceUsage::Read);
    }

    /// Declare an indirectly addressed buffer (passed via GPU address inside an
    /// inline constant struct) as resident and hazard-tracked for reads and writes.
    pub fn use_resource_read_write(&self, buffer: &Buffer) {
        self.use_resource_with_usage(buffer, MTLResourceUsage::Read | MTLResourceUsage::Write);
    }

    fn use_resource_with_usage(&self, buffer: &Buffer, usage: MTLResourceUsage) {
        if self
            .setting
            .as_ref()
            .is_some_and(|setting| setting.split.is_split())
        {
            let mut used = self.used_resources.borrow_mut();
            match used.entry(buffer.raw_ptr()) {
                std::collections::btree_map::Entry::Vacant(entry) => {
                    entry.insert((buffer.clone(), usage));
                }
                std::collections::btree_map::Entry::Occupied(mut entry) => {
                    let (_, existing_usage) = entry.get_mut();
                    *existing_usage |= usage;
                }
            }
        }
        let resource: &ProtocolObject<dyn MTLResource> = ProtocolObject::from_ref(&*buffer.inner);
        self.open().encoder.use_resource(resource, usage);
    }

    /// Bind a `uint` argument.
    pub fn set_u32(&self, index: usize, value: u32) {
        let bytes: [u8; slot::SCALAR] = value.to_le_bytes();
        self.set_slot(index, &bytes);
    }

    /// Bind a `float` argument.
    pub fn set_f32(&self, index: usize, value: f32) {
        let bytes: [u8; slot::SCALAR] = value.to_le_bytes();
        self.set_slot(index, &bytes);
    }

    /// Bind a `uint2` argument.
    pub fn set_u32x2(&self, index: usize, value: [u32; 2]) {
        let mut bytes = [0u8; slot::PAIR];
        for (part, word) in bytes.as_chunks_mut::<4>().0.iter_mut().zip(value) {
            part.copy_from_slice(&word.to_le_bytes());
        }
        self.set_slot(index, &bytes);
    }

    /// Bind a `float2` argument.
    pub fn set_f32x2(&self, index: usize, value: [f32; 2]) {
        let mut bytes = [0u8; slot::PAIR];
        for (part, word) in bytes.as_chunks_mut::<4>().0.iter_mut().zip(value) {
            part.copy_from_slice(&word.to_le_bytes());
        }
        self.set_slot(index, &bytes);
    }

    /// Bind a `uint3` argument.
    ///
    /// The slot is sixteen bytes, not twelve: Metal pads every vector out to a
    /// sixteen-byte multiple, so the kernel reads the full padded slot.
    pub fn set_u32x3(&self, index: usize, value: [u32; 3]) {
        let mut bytes = [0u8; slot::TRIPLE];
        for (part, word) in bytes.as_chunks_mut::<4>().0.iter_mut().zip(value) {
            part.copy_from_slice(&word.to_le_bytes());
        }
        self.set_slot(index, &bytes);
    }

    /// Bind a `uint4` argument.
    pub fn set_u32x4(&self, index: usize, value: [u32; 4]) {
        let mut bytes = [0u8; slot::QUAD];
        for (part, word) in bytes.as_chunks_mut::<4>().0.iter_mut().zip(value) {
            part.copy_from_slice(&word.to_le_bytes());
        }
        self.set_slot(index, &bytes);
    }

    /// Bind a `float3` argument.
    ///
    /// Metal pads a three-component vector out to twelve bytes, and the slot
    /// is sixteen, so the fourth word is written as zero.
    pub fn set_f32x3(&self, index: usize, value: [f32; 3]) {
        let mut bytes = [0u8; slot::TRIPLE];
        for (part, word) in bytes.as_chunks_mut::<4>().0.iter_mut().zip(value) {
            part.copy_from_slice(&word.to_le_bytes());
        }
        self.set_slot(index, &bytes);
    }

    /// Bind a `ulong` argument.
    ///
    /// The slot is eight bytes and is written from the little-endian halves,
    /// which is the layout Metal reads a 64-bit value in.
    pub fn set_u64(&self, index: usize, value: u64) {
        let mut bytes = [0u8; slot::PAIR];
        bytes[..8].copy_from_slice(&value.to_le_bytes());
        self.set_slot(index, &bytes);
    }

    /// End the encoder, commit it to the queue, and wait for the device.
    pub fn finish(self) -> Result<(), GpuError> {
        self.finish_timed().map(|_| ())
    }

    /// Commit the open command buffer asynchronously to the serial device queue
    /// and immediately open a fresh compute encoder so the GPU begins executing
    /// early dispatches while the host encodes the remainder of the forward pass.
    ///
    /// Callers must invoke this only at clean operator boundaries where subsequent
    /// dispatches bind all required buffer/byte slots explicitly. No-op when an
    /// attribution instrument is active so per-forward split accounting stays exact.
    pub fn flush_command_buffer(&self) -> Result<(), GpuError> {
        if self.setting.is_some() {
            return Ok(());
        }
        let closed = {
            let mut open = self.open.borrow_mut();
            let Some(buffer) = open.take() else {
                return Ok(());
            };
            buffer.encoder.end_encoding();
            let next_command = self
                .device
                .queue
                .command_buffer()
                .ok_or(GpuError::NoDevice)?;
            next_command.set_label(Some(COMMAND_BUFFER_LABEL));
            let next_encoder = next_command
                .compute_command_encoder()
                .ok_or(GpuError::NoDevice)?;
            *open = Some(OpenBuffer {
                family: None,
                kernel: None,
                command: next_command,
                encoder: next_encoder,
                last_pipeline: Cell::new(0),
                concurrent: Cell::new(false),
            });
            buffer
        };
        self.commit(&closed.command);
        self.closed.borrow_mut().push(ClosedBuffer {
            family: closed.family.unwrap_or(KernelFamily::Other),
            kernel: None,
            command: closed.command,
        });
        Ok(())
    }

    /// Commit the open command buffer asynchronously to the serial device queue
    /// without waiting for GPU completion, and open a fresh compute encoder so
    /// subsequent host work (such as parallel NVMe `pread`s or later layer
    /// encoding) overlaps with early GPU execution.
    ///
    /// Callers must invoke this only at dispatch boundaries where subsequent
    /// dispatches bind all required buffer and byte slots explicitly (argument
    /// replay is only active under per-family / per-kernel splitting, where
    /// this method is a no-op).
    ///
    /// Unlike [`Self::flush_command_buffer`], this remains active under unsplit
    /// attribution (`Split::Off`), recording the extra command buffer on the
    /// [`Instrument`](crate::attribution::Instrument) so `wall_seconds`,
    /// `gpu_seconds`, and `gap_seconds` reflect overlapped execution inside a
    /// single forward record.
    pub fn flush_nonblocking(&self) -> Result<(), GpuError> {
        if self
            .setting
            .as_ref()
            .is_some_and(|setting| setting.split.is_split())
        {
            return Ok(());
        }
        let closed = {
            let mut open = self.open.borrow_mut();
            if open.is_none() {
                return Ok(());
            }
            // Create the replacement command buffer and encoder before ending
            // the current buffer so a `NoDevice` failure never drops encoded
            // work or strands `self.open` as `None`.
            let next_command = self
                .device
                .queue
                .command_buffer()
                .ok_or(GpuError::NoDevice)?;
            next_command.set_label(Some(COMMAND_BUFFER_LABEL));
            let next_encoder = next_command
                .compute_command_encoder()
                .ok_or(GpuError::NoDevice)?;
            let buffer = open.take().expect("checked above");
            buffer.encoder.end_encoding();
            if let Some(setting) = &self.setting {
                setting.instrument.record_buffer();
            }
            *open = Some(OpenBuffer {
                family: None,
                kernel: None,
                command: next_command,
                encoder: next_encoder,
                last_pipeline: Cell::new(0),
                concurrent: Cell::new(false),
            });
            buffer
        };
        self.commit(&closed.command);
        self.closed.borrow_mut().push(ClosedBuffer {
            family: closed.family.unwrap_or(KernelFamily::Other),
            kernel: None,
            command: closed.command,
        });
        Ok(())
    }

    /// Commit the currently open command buffer asynchronously without waiting,
    /// open a fresh compute encoder immediately, and return a [`FlushCheckpoint`]
    /// that the caller can wait on after encoding/submitting independent GPU work.
    ///
    /// Falls back to [`Self::flush_and_wait`] when per-family/per-kernel split
    /// attribution or `wait_each` is active.
    pub fn flush_checkpoint(&self) -> Result<FlushCheckpoint, GpuError> {
        if self
            .setting
            .as_ref()
            .is_some_and(|setting| setting.split.is_split() || setting.wait_each)
        {
            self.flush_and_wait()?;
            return Ok(FlushCheckpoint { command: None });
        }
        let closed = {
            let mut open = self.open.borrow_mut();
            if open.is_none() {
                return Ok(FlushCheckpoint { command: None });
            }
            let was_concurrent = open.as_ref().is_some_and(|b| b.concurrent.get());
            let next_command = self
                .device
                .queue
                .command_buffer()
                .ok_or(GpuError::NoDevice)?;
            next_command.set_label(Some(COMMAND_BUFFER_LABEL));
            let next_encoder = if was_concurrent {
                next_command
                    .compute_command_encoder_with_dispatch_type(MTLDispatchType::CONCURRENT)
                    .ok_or(GpuError::NoDevice)?
            } else {
                next_command
                    .compute_command_encoder()
                    .ok_or(GpuError::NoDevice)?
            };
            let buffer = open.take().expect("checked above");
            buffer.encoder.end_encoding();
            if let Some(setting) = &self.setting {
                setting.instrument.record_buffer();
            }
            *open = Some(OpenBuffer {
                family: None,
                kernel: None,
                command: next_command,
                encoder: next_encoder,
                last_pipeline: Cell::new(0),
                concurrent: Cell::new(was_concurrent),
            });
            buffer
        };
        let handle = closed.command.clone();
        self.commit(&closed.command);
        self.closed.borrow_mut().push(ClosedBuffer {
            family: closed.family.unwrap_or(KernelFamily::Other),
            kernel: None,
            command: closed.command,
        });
        Ok(FlushCheckpoint {
            command: Some(handle),
        })
    }

    /// Wait for an earlier [`FlushCheckpoint`] committed on this encoder and
    /// validate `MTLCommandBufferStatus::Completed`.
    pub fn wait_checkpoint(&self, checkpoint: FlushCheckpoint) -> Result<(), GpuError> {
        let Some(command) = checkpoint.command else {
            return Ok(());
        };
        self.wait(&command);
        let status = command.status();
        if status != MTLCommandBufferStatus::Completed {
            let reason = command
                .error()
                .map(|error| error.to_string())
                .unwrap_or_else(|| "no device error was reported".to_string());
            return Err(GpuError::Encode(format!(
                "the checkpoint command buffer finished with status {status:?}: {reason}"
            )));
        }
        Ok(())
    }

    /// Commit the open command buffer to the serial device queue, wait for GPU
    /// completion (`MTLCommandBufferStatus::Completed`), and immediately open a
    /// fresh compute encoder without consuming `self` or setting
    /// `host_step_committed`.
    ///
    /// Safe to invoke inside `host_step_beside` or `&Encoder<'_>` readback
    /// boundaries so host code can inspect GPU-written `StorageModeShared`
    /// outputs and continue encoding on the same [`Encoder`].
    pub fn flush_and_wait(&self) -> Result<(), GpuError> {
        let closed = {
            let mut open = self.open.borrow_mut();
            if open.is_none() {
                drop(open);
                let closed = self.closed.borrow();
                if let Some(last) = closed.last() {
                    if !self
                        .setting
                        .as_ref()
                        .is_some_and(|setting| setting.wait_each)
                    {
                        self.wait(&last.command);
                    }
                    let status = last.command.status();
                    if status != MTLCommandBufferStatus::Completed {
                        let reason = last
                            .command
                            .error()
                            .map(|error| error.to_string())
                            .unwrap_or_else(|| "no device error was reported".to_string());
                        return Err(GpuError::Encode(format!(
                            "the command buffer finished with status {status:?}: {reason}"
                        )));
                    }
                }
                return Ok(());
            }
            // Create the replacement command buffer and encoder before ending
            // the current buffer so a `NoDevice` failure never drops encoded
            // work or strands `self.open` as `None`.
            let was_concurrent = open.as_ref().is_some_and(|b| b.concurrent.get());
            let next_command = self
                .device
                .queue
                .command_buffer()
                .ok_or(GpuError::NoDevice)?;
            next_command.set_label(Some(COMMAND_BUFFER_LABEL));
            let next_encoder = if was_concurrent {
                next_command
                    .compute_command_encoder_with_dispatch_type(MTLDispatchType::CONCURRENT)
                    .ok_or(GpuError::NoDevice)?
            } else {
                next_command
                    .compute_command_encoder()
                    .ok_or(GpuError::NoDevice)?
            };
            let buffer = open.take().expect("checked above");
            buffer.encoder.end_encoding();
            if let Some(setting) = &self.setting {
                setting.instrument.record_buffer();
            }
            *open = Some(OpenBuffer {
                family: None,
                kernel: None,
                command: next_command,
                encoder: next_encoder,
                last_pipeline: Cell::new(0),
                concurrent: Cell::new(was_concurrent),
            });
            buffer
        };
        self.commit(&closed.command);
        if !self
            .setting
            .as_ref()
            .is_some_and(|setting| setting.wait_each)
        {
            self.wait(&closed.command);
        }
        let status = closed.command.status();
        let command_err = if status != MTLCommandBufferStatus::Completed {
            let reason = closed
                .command
                .error()
                .map(|error| error.to_string())
                .unwrap_or_else(|| "no device error was reported".to_string());
            Some(GpuError::Encode(format!(
                "the command buffer finished with status {status:?}: {reason}"
            )))
        } else {
            None
        };
        self.closed.borrow_mut().push(ClosedBuffer {
            family: closed.family.unwrap_or(KernelFamily::Other),
            kernel: closed.kernel,
            command: closed.command,
        });
        if let Some(err) = command_err {
            return Err(err);
        }
        self.replay_arguments();
        Ok(())
    }

    /// End the encoder, commit it to the queue, and leave the wait to the
    /// caller.
    ///
    /// This is the ANE lane's own ending: the lane's evaluations are enqueued
    /// only after the command buffer is committed, and each of them waits for
    /// a value an earlier dispatch of this same buffer raises. Waiting here,
    /// before the enqueues, would hang on a value nothing had been told to
    /// raise. The caller enqueues the evaluations, then waits through
    /// [`DeferredCommit::wait`].
    pub fn finish_deferred(self) -> Result<DeferredCommit, GpuError> {
        let buffers = self.close_buffers();
        let Some(last) = buffers.last() else {
            return Ok(DeferredCommit {
                commands: Vec::new(),
            });
        };
        let started = std::time::Instant::now();
        self.device.touch_real_commit();
        last.command.commit();
        self.host_step_committed
            .store(true, std::sync::atomic::Ordering::Release);
        self.commit_call_seconds
            .set(self.commit_call_seconds.get() + started.elapsed().as_secs_f64());
        if let Some(setting) = &self.setting {
            setting
                .instrument
                .record_commit_calls(self.commit_call_seconds.get());
            setting.instrument.record_wait(self.wait_seconds.get());
        }
        Ok(DeferredCommit {
            commands: buffers.into_iter().map(|buffer| buffer.command).collect(),
        })
    }

    /// End the encoder, commit it asynchronously without waiting, and return a
    /// [`CommandTicket`] so the caller can overlap CPU work or enqueue a tail
    /// command buffer before awaiting completion via [`CommandTicket::wait_idle`].
    pub fn commit_async(self) -> Result<CommandTicket, GpuError> {
        self.finish_deferred()
    }

    /// End the encoder, commit it, wait for the device, and report what the
    /// device spent.
    ///
    /// The timing comes from the command buffer itself: the GPU start and end
    /// times it reports, and the host wall-clock time around commit and
    /// completion. The GPU times are what the work itself cost; the host time
    /// also carries the scheduling and the wait, which is what a caller that
    /// cares about a kernel rather than about a copy wants to leave out.
    ///
    /// Under the attribution instrument the encoder may hold several command
    /// buffers. They are committed in the order they were encoded, and the
    /// queue runs them in that order, so waiting for the last one waits for
    /// all of them. The reported GPU interval then spans the first buffer's
    /// start to the last buffer's end.
    pub fn finish_timed(self) -> Result<CopyTiming, GpuError> {
        let buffers = self.close_buffers();
        // The last buffer is committed here. The ones before it were
        // committed at the rotation that ended them: a command queue holds
        // only a limited number of command buffers that have been created but
        // not committed, and a split forward creates one per family run, so
        // holding them all until the end of the forward blocks the queue.
        //
        // The wait that follows is the device's time, and the host's own
        // time in the commit calls is timed apart from it: the table's host
        // row is the host's, and the device's work is already in the
        // families' rows.
        if let Some(last) = buffers.last() {
            self.commit(&last.command);
            self.host_step_committed
                .store(true, std::sync::atomic::Ordering::Release);
            self.wait(&last.command);
        } else {
            self.host_step_committed
                .store(true, std::sync::atomic::Ordering::Release);
        }
        let host_seconds = self.commit_call_seconds.get() + self.wait_seconds.get();
        if let Some(setting) = &self.setting {
            setting
                .instrument
                .record_commit_calls(self.commit_call_seconds.get());
            setting.instrument.record_wait(self.wait_seconds.get());
        }

        let mut gpu_start_seconds = 0.0;
        let mut gpu_end_seconds = 0.0;
        let mut gpu_seconds = 0.0;
        let mut intervals: Vec<(f64, f64)> = Vec::with_capacity(buffers.len());
        for (index, buffer) in buffers.iter().enumerate() {
            let command = &buffer.command;
            let status = command.status();
            if status != MTLCommandBufferStatus::Completed {
                // The device's own reason travels with the status, and it names the
                // fault rather than only reporting that one happened.
                let reason = command
                    .error()
                    .map(|error| error.to_string())
                    .unwrap_or_else(|| "no device error was reported".to_string());
                return Err(GpuError::Encode(format!(
                    "the command buffer finished with status {status:?}: {reason}"
                )));
            }
            let start = command.gpu_start_time();
            let end = command.gpu_end_time();
            if index == 0 {
                gpu_start_seconds = start;
            }
            gpu_end_seconds = end;
            let duration = (end - start).max(0.0);
            gpu_seconds += duration;
            // The family time is only read from a split forward. An unsplit
            // forward has one buffer that carries every family, and the
            // buffer's time is the forward's time, not one family's: reading
            // it as a family's would name the wrong family.
            if let Some(setting) = self
                .setting
                .as_ref()
                .filter(|setting| setting.split.is_split())
            {
                setting
                    .instrument
                    .record_family_gpu(buffer.family, duration);
                // The kernel time is only readable when the buffer carried one
                // kernel, which is the split at the kernel. A buffer that
                // carried a run of kernels has no kernel to name.
                if let Some(kernel) = buffer.kernel {
                    setting.instrument.record_kernel_gpu(kernel, duration);
                }
            }
            intervals.push((start, end));
        }
        if let Some(setting) = &self.setting {
            // The device's idle time: the span the buffers cover, less the
            // time the device was busy inside it. The busy time is the union
            // of the intervals, because the device may run buffers that do
            // not depend on each other at the same time.
            let (busy, span) = busy_and_span(&intervals);
            setting
                .instrument
                .record_gap((span - busy).max(0.0), buffers.len().saturating_sub(1));
            setting
                .instrument
                .finish_forward(gpu_seconds, span.max(gpu_seconds));
        }
        Ok(CopyTiming {
            gpu_start_seconds,
            gpu_end_seconds,
            host_seconds,
        })
    }

    /// End the open buffer and collect every buffer the encoder holds.
    ///
    /// The buffers come back in the order they were encoded, which is the
    /// order the queue runs them in.
    fn close_buffers(&self) -> Vec<ClosedBuffer> {
        let last = self.open.borrow_mut().take();
        let mut buffers: Vec<ClosedBuffer> = self.closed.borrow_mut().drain(..).collect();
        if let Some(last) = last {
            last.encoder.end_encoding();
            buffers.push(ClosedBuffer {
                family: last.family.unwrap_or(KernelFamily::Other),
                kernel: last.kernel,
                command: last.command,
            });
        }
        if let Some(setting) = &self.setting {
            setting.instrument.record_encoded();
        }
        self.used_resources.borrow_mut().clear();
        buffers
    }

    /// Raise a shared event to `value` and commit the current command buffer so
    /// the GPU signals the event as soon as the work encoded before it finishes,
    /// then open a fresh command buffer on the same queue for subsequent work.
    ///
    /// Committing at the signal boundary without waiting on the host lets the
    /// ANE wake on `value` while the GPU immediately executes the next command
    /// buffer's parallel FFN slice and hardware-waits on the completion value
    /// before the join.
    pub fn signal_event(
        &self,
        event: &ProtocolObject<dyn MTLSharedEvent>,
        value: u64,
    ) -> Result<(), GpuError> {
        let closed = {
            let mut open = self.open.borrow_mut();
            let Some(buffer) = open.take() else {
                return Err(GpuError::Encode(
                    "cannot signal event on a closed encoder".to_string(),
                ));
            };
            buffer.encoder.end_encoding();
            let as_event: &ProtocolObject<dyn MTLEvent> = ProtocolObject::from_ref(event);
            buffer.command.encode_signal_event_value(as_event, value);
            let next_command = self
                .device
                .queue
                .command_buffer()
                .ok_or(GpuError::NoDevice)?;
            next_command.set_label(Some(COMMAND_BUFFER_LABEL));
            let next_encoder = next_command
                .compute_command_encoder()
                .ok_or(GpuError::NoDevice)?;
            if let Some(setting) = &self.setting {
                setting.instrument.record_buffer();
            }
            *open = Some(OpenBuffer {
                family: None,
                kernel: None,
                command: next_command,
                encoder: next_encoder,
                last_pipeline: Cell::new(0),
                concurrent: Cell::new(false),
            });
            buffer
        };
        let started = std::time::Instant::now();
        self.device.touch_real_commit();
        closed.command.commit();
        self.commit_call_seconds
            .set(self.commit_call_seconds.get() + started.elapsed().as_secs_f64());
        if let Some(setting) = &self.setting {
            setting.instrument.flush();
        }
        self.closed.borrow_mut().push(ClosedBuffer {
            family: closed.family.unwrap_or(KernelFamily::Other),
            kernel: closed.kernel,
            command: closed.command,
        });
        self.replay_arguments();
        Ok(())
    }

    /// Wait inline on the current command buffer for a shared event to reach
    /// `value`.
    ///
    /// Ends the open compute encoder, encodes the hardware wait on the same
    /// command buffer, and opens a fresh compute encoder with the forward's
    /// arguments replayed.
    pub fn wait_event(
        &self,
        event: &ProtocolObject<dyn MTLSharedEvent>,
        value: u64,
    ) -> Result<(), GpuError> {
        {
            let mut open = self.open.borrow_mut();
            let Some(mut buffer) = open.take() else {
                return Err(GpuError::Encode(
                    "cannot wait on a closed encoder".to_string(),
                ));
            };
            buffer.encoder.end_encoding();
            let as_event: &ProtocolObject<dyn MTLEvent> = ProtocolObject::from_ref(event);
            buffer.command.encode_wait_for_event_value(as_event, value);
            buffer.encoder = buffer
                .command
                .compute_command_encoder()
                .ok_or(GpuError::NoDevice)?;
            buffer.last_pipeline.set(0);
            *open = Some(buffer);
        }
        self.replay_arguments();
        Ok(())
    }
}

impl Drop for Encoder<'_> {
    fn drop(&mut self) {
        // Every finalizing method (`close_buffers`, `rotate`, `flush_*`,
        // `signal_event`, `wait_event`) removes the `OpenBuffer` from
        // `self.open` before calling `end_encoding`. If an open encoder is
        // still present on drop (for example, an early `?` error return),
        // end it here so Metal does not abort with
        // `Command encoder released without endEncoding` (`SIGTRAP`).
        if let Some(open) = self.open.get_mut().take() {
            open.encoder.end_encoding();
        }
    }
}

/// A command buffer [`Encoder::finish_deferred`] committed but not waited on.
///
/// The ANE lane enqueues its evaluations between the commit and the wait, so
/// the wait is a separate step the caller takes once every evaluation is in
/// the service's hands.
/// Handle for an asynchronously committed command buffer chain returned by
/// [`Encoder::finish_deferred`] / [`Encoder::commit_async`].
pub type CommandTicket = DeferredCommit;

pub struct DeferredCommit {
    commands: Vec<Retained<ProtocolObject<dyn MTLCommandBuffer>>>,
}

impl std::fmt::Debug for DeferredCommit {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DeferredCommit")
            .field("command_buffers", &self.commands.len())
            .field("completed", &self.is_completed())
            .finish()
    }
}

impl DeferredCommit {
    /// Whether all committed command buffers have finished executing
    /// successfully on the GPU without blocking.
    pub fn is_completed(&self) -> bool {
        self.commands
            .iter()
            .all(|command| Self::status_counts_as_completed(command.status()))
    }

    const fn status_counts_as_completed(status: MTLCommandBufferStatus) -> bool {
        matches!(status, MTLCommandBufferStatus::Completed)
    }

    /// Wait until all committed command buffers settle on the GPU, checking for
    /// device errors. Alias for [`Self::wait`].
    pub fn wait_idle(self) -> Result<(), GpuError> {
        self.wait()
    }

    /// Wait for the committed buffer(s) to complete, and check their status.
    pub fn wait(self) -> Result<(), GpuError> {
        let Some(last) = self.commands.last() else {
            return Ok(());
        };
        last.wait_until_completed();
        for command in &self.commands {
            let status = command.status();
            if status != MTLCommandBufferStatus::Completed {
                let reason = command
                    .error()
                    .map(|error| error.to_string())
                    .unwrap_or_else(|| "no device error was reported".to_string());
                return Err(GpuError::Encode(format!(
                    "the command buffer finished with status {status:?}: {reason}"
                )));
            }
        }
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// The RMS norm
// ---------------------------------------------------------------------------

/// The kernel that normalises a row against its own root mean square.
pub const RMSNORM_KERNEL: &str = "rmsnorm";

/// Fused RMSNorm writing padded FP16 activations `[padded_rows, width]` and
/// per-group FP32 row sums `[width / 64, 16]` for `q4_matmul_skinny_f16`.
pub const RMSNORM_TO_F16_ROWSUMS_KERNEL: &str = "rmsnorm_to_f16_rowsums";
/// Fused RMSNorm writing tile-padded FP16 activations (`nn_core.metal`).
pub const RMSNORM_TO_F16_KERNEL: &str = "rmsnorm_to_f16";
/// Fused `plain * sigmoid(gate)` writing tile-padded FP16 activations (`nn_core.metal`).
pub const MUL_SIGMOID_TO_F16_KERNEL: &str = "mul_sigmoid_to_f16";
/// Fused `SiLU(gate) * rmsnorm(x, weight)` writing tile-padded FP16 activations (`nn_gdn.metal`).
pub const GDN_NORM_GATE_TO_F16_KERNEL: &str = "gdn_norm_gate_to_f16";

/// Fused in-place FP32 residual add (`x += residual`) + RMSNorm writing padded
/// FP16 activations and per-group FP32 row sums.
pub const ADD_RMSNORM_TO_F16_ROWSUMS_KERNEL: &str = "add_rmsnorm_to_f16_rowsums";

/// Fused in-place FP32 4-slice split-K residual add + RMSNorm writing padded
/// FP16 activations and per-group FP32 row sums.
pub const ADD_RMSNORM_SPLITK4_TO_F16_ROWSUMS_KERNEL: &str = "add_rmsnorm_splitk4_to_f16_rowsums";

/// Fused in-place FP32 4-slice split-K residual add (`x += sum_{s=0..3} partials[s]`).
pub const ADD_SPLITK4_KERNEL: &str = "add_splitk4";

/// Fused `plain * sigmoid(gate)` writing padded FP16 activations and per-group
/// FP32 row sums.
pub const MUL_SIGMOID_TO_F16_ROWSUMS_KERNEL: &str = "mul_sigmoid_to_f16_rowsums";

/// The threads one row is folded by, at the widest.
///
/// The row is folded by the whole threadgroup, so the threadgroup's width is
/// the number of lanes the row has. The width is the row's own width up to
/// this cap: a threadgroup wider than the row needs only adds idle lanes and
/// a wider barrier, and a narrower one leaves the row's fold to fewer lanes
/// than the device has.
pub const RMSNORM_MAX_LANES: usize = 512;

/// The threads one row of `width` is folded by.
///
/// The width is the row's own width, rounded up to a whole simdgroup and
/// capped at [`RMSNORM_MAX_LANES`]. A decode's single row is the wide case,
/// and the row count is the narrow one: the head norms are a head's width
/// wide and are folded by that many lanes.
///
/// The kernel reads the width it was dispatched with, so the host and the
/// kernel cannot drift apart without this rule and the kernel's stride moving
/// together.
pub fn rmsnorm_lanes(width: usize) -> usize {
    // A width no checkpoint could hold rounds to a width no threadgroup could
    // hold, and the cap answers it.
    let rounded = width
        .checked_next_multiple_of(SIMDGROUP_WIDTH)
        .unwrap_or(usize::MAX);
    rounded.clamp(SIMDGROUP_WIDTH, RMSNORM_MAX_LANES)
}

/// Bind and dispatch the RMS norm over `rows` rows of `width`.
///
/// One threadgroup owns one row, and the threadgroup is
/// [`rmsnorm_lanes(width)`] threads wide, so a row is folded by that many
/// lanes.
///
/// The kernel folds the row's terms in a different order than a single lane
/// would, so the result differs from a lane-per-row norm in the last bits.
/// The two agree to a tolerance rather than bit for bit, which is what the
/// user's ruling D-12 states.
pub fn encode_rmsnorm(
    encoder: &Encoder<'_>,
    x: &Buffer,
    weight: &Buffer,
    out: &Buffer,
    width: usize,
    rows: usize,
    eps: f32,
) -> Result<(), GpuError> {
    encoder.bind(0, x);
    encoder.bind(1, weight);
    encoder.bind(2, out);
    encoder.set_u32x2(3, [width as u32, rows as u32]);
    encoder.set_f32(4, eps);
    encoder.dispatch_threadgroups(RMSNORM_KERNEL, rows, 1, rmsnorm_lanes(width))?;
    Ok(())
}

// ---------------------------------------------------------------------------
// The few-row affine 4-bit matmul
// ---------------------------------------------------------------------------

/// The kernel that reduces one output row's weight tile across every block row.
pub const FEW_ROW_PARTIAL_KERNEL: &str = "q4_matmul_few_rows_partial";

/// The kernel that adds one output row's tiles together.
pub const FEW_ROW_REDUCE_KERNEL: &str = "q4_matmul_few_rows_reduce";

/// Threads per threadgroup the few-row path uses.
///
/// Two simdgroups, which is what makes the reduction a two-level fold rather
/// than one lane accumulating a whole tile. The kernel's tile arithmetic is
/// written against this width, so the host and the kernel cannot drift apart
/// without this constant moving in both.
pub const FEW_ROW_LANES: usize = 64;

/// The values each lane owns inside a weight tile.
pub const FEW_ROW_VALUES_PER_LANE: usize = 4;

/// The weight values one threadgroup loads and reuses across the block.
pub const FEW_ROW_TILE_VALUES: usize = FEW_ROW_LANES * FEW_ROW_VALUES_PER_LANE;

/// The affine 4-bit group width one scale and one bias cover.
pub const Q4_GROUP: usize = 64;

/// How many rows the few-row path's scratch is budgeted for.
///
/// This is a resource bound, not a performance claim. The few-row path trades a
/// `[out_features, tiles, rows]` float32 scratch for reading the weight once per
/// tile instead of once per row, and the row count that wins is a property of
/// the shape and the memory system rather than something this crate can decide.
/// Which path is faster for a given shape is measured on a device, and until
/// that has happened neither path may be called the fast one.
pub const FEW_ROW_BUDGETED_ROWS: usize = 32;

/// A shape the few-row path cannot tile or dispatch.
///
/// It wraps [`GpuError`] because an encode can fail on the device after the shape
/// has been checked, so it carries `Debug` rather than the equality the
/// shape-only refusals would otherwise want.
#[derive(Debug)]
pub enum FewRowError {
    /// The block has a single row, which is the one-row kernel's job.
    SingleRow,
    /// The block has more rows than the scratch is budgeted for.
    TooManyRows {
        /// The row count that was asked for.
        rows: usize,
        /// The row count the scratch is budgeted for.
        budget: usize,
    },
    /// A dimension was zero.
    Zero {
        /// Which dimension was zero.
        field: &'static str,
    },
    /// `in_features` does not tile into whole groups of 64.
    NotGrouped {
        /// The input width that was asked for.
        in_features: usize,
    },
    /// `in_features` is grouped but does not tile into whole weight tiles.
    ///
    /// The few-row kernels give one threadgroup a whole tile of one output row,
    /// so the last tile of a row that is not a multiple of
    /// [`FEW_ROW_TILE_VALUES`] would reach past the row. The kernels do not carry
    /// a tail-tile path, so such a shape is refused here rather than dispatched
    /// with the trailing lanes reading another output row's words.
    NotTiled {
        /// The input width that was asked for.
        in_features: usize,
    },
    /// A buffer is too small for the shape it was passed to.
    BufferTooSmall {
        /// The argument the buffer is bound to.
        argument: &'static str,
        /// The bytes the shape needs.
        needed: usize,
        /// The bytes the buffer has.
        available: usize,
    },
    /// A device call failed while the shape was fine.
    Gpu(GpuError),
}

impl std::fmt::Display for FewRowError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::SingleRow => write!(
                formatter,
                "one row is served by q4_matmul; the few-row path starts at two"
            ),
            Self::TooManyRows { rows, budget } => write!(
                formatter,
                "{rows} rows exceeds the few-row scratch budget of {budget} rows"
            ),
            Self::Zero { field } => {
                write!(formatter, "{field} must be greater than zero, got zero")
            }
            Self::NotGrouped { in_features } => write!(
                formatter,
                "in_features {in_features} is not a multiple of the group width {Q4_GROUP}"
            ),
            Self::NotTiled { in_features } => write!(
                formatter,
                "in_features {in_features} is not a multiple of the weight tile width \
                 {FEW_ROW_TILE_VALUES}; the few-row kernels have no tail tile"
            ),
            Self::BufferTooSmall {
                argument,
                needed,
                available,
            } => write!(
                formatter,
                "{argument} needs {needed} bytes for this shape, buffer holds {available}"
            ),
            Self::Gpu(error) => write!(formatter, "{error}"),
        }
    }
}

impl std::error::Error for FewRowError {}

impl From<GpuError> for FewRowError {
    fn from(error: GpuError) -> Self {
        Self::Gpu(error)
    }
}

/// The shape of a block of rows through the affine 4-bit projection.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FewRowShape {
    /// Rows in the block.
    pub rows: usize,
    /// The shared input width, a multiple of [`FEW_ROW_TILE_VALUES`].
    pub in_features: usize,
    /// Output features.
    pub out_features: usize,
}

impl FewRowShape {
    /// Check the shape.
    ///
    /// One row is refused because the one-row kernel serves it without any
    /// scratch and without splitting a reduction, and a caller that reached for
    /// the few-row path with a single row has asked for a slower path without
    /// being told. The upper bound is the scratch budget, and this names both
    /// numbers rather than silently clamping.
    ///
    /// `in_features` is checked against [`FEW_ROW_TILE_VALUES`] and not against
    /// [`Q4_GROUP`]. A tile is what one threadgroup owns, so the tile is the unit
    /// the kernels are written against; a width that groups cleanly but does not
    /// tile has no correct dispatch here.
    pub fn new(rows: usize, in_features: usize, out_features: usize) -> Result<Self, FewRowError> {
        if rows == 1 {
            return Err(FewRowError::SingleRow);
        }
        if rows == 0 {
            return Err(FewRowError::Zero { field: "rows" });
        }
        if in_features == 0 {
            return Err(FewRowError::Zero {
                field: "in_features",
            });
        }
        if out_features == 0 {
            return Err(FewRowError::Zero {
                field: "out_features",
            });
        }
        if !in_features.is_multiple_of(Q4_GROUP) {
            return Err(FewRowError::NotGrouped { in_features });
        }
        if !in_features.is_multiple_of(FEW_ROW_TILE_VALUES) {
            return Err(FewRowError::NotTiled { in_features });
        }
        if rows > FEW_ROW_BUDGETED_ROWS {
            return Err(FewRowError::TooManyRows {
                rows,
                budget: FEW_ROW_BUDGETED_ROWS,
            });
        }
        Ok(Self {
            rows,
            in_features,
            out_features,
        })
    }

    /// The number of weight tiles one output row is split into.
    pub fn tiles(&self) -> usize {
        self.in_features / FEW_ROW_TILE_VALUES
    }

    /// Bytes the packed weight buffer has to hold: one 4-bit value per byte of
    /// logical row, eight to a word.
    pub fn weight_bytes(&self) -> usize {
        self.out_features * (self.in_features / 8) * 4
    }

    /// Bytes one scale-and-bias buffer has to hold, as bfloat16.
    pub fn group_bytes(&self) -> usize {
        self.out_features * (self.in_features / Q4_GROUP) * 2
    }

    /// Bytes the activation buffer has to hold, as float32.
    pub fn input_bytes(&self) -> usize {
        self.rows * self.in_features * 4
    }

    /// Bytes the partial buffer has to hold, as float32.
    pub fn partial_bytes(&self) -> usize {
        self.out_features * self.tiles() * self.rows * 4
    }

    /// Bytes the output buffer has to hold, as float32.
    pub fn output_bytes(&self) -> usize {
        self.rows * self.out_features * 4
    }

    /// The `dims` argument the partial kernel takes.
    pub fn partial_config(&self) -> [u32; 4] {
        [
            self.out_features as u32,
            self.in_features as u32,
            self.rows as u32,
            self.tiles() as u32,
        ]
    }

    /// The `dims` argument the reduce kernel takes.
    pub fn reduce_config(&self) -> [u32; 3] {
        [
            self.out_features as u32,
            self.rows as u32,
            self.tiles() as u32,
        ]
    }
}

/// Which affine 4-bit path one call takes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Affine4Route {
    /// `q4_matmul`, unchanged. One row, or a width the few-row kernels cannot
    /// tile.
    OneRow,
    /// Two rows up to the scratch budget, on a width the few-row kernels can
    /// tile: the two-pass few-row path.
    FewRow,
    /// More rows than the few-row scratch is budgeted for: `q4_matmul`.
    OneRowOverBudget {
        /// The budget that was exceeded.
        budget: usize,
    },
    /// A width that groups but does not tile: `q4_matmul`.
    OneRowNotTiled {
        /// The width that does not tile.
        in_features: usize,
    },
}

/// The path one call of one shape takes.
///
/// This is a routing rule over the shape alone. It is deliberately not a speed
/// claim: which path is faster for a given shape is a measurement, and the
/// crossing point is not known until one has been made.
///
/// The width is part of the question because the few-row kernels have no tail
/// tile. A caller that routes on rows alone would pick the few-row path for a
/// width whose last tile runs past the row.
pub fn affine4_route(rows: usize, in_features: usize) -> Affine4Route {
    match FewRowShape::new(rows, in_features, 1) {
        Ok(_) => Affine4Route::FewRow,
        Err(FewRowError::SingleRow) | Err(FewRowError::Zero { .. }) => Affine4Route::OneRow,
        Err(FewRowError::TooManyRows { budget, .. }) => Affine4Route::OneRowOverBudget { budget },
        Err(FewRowError::NotTiled { in_features }) => Affine4Route::OneRowNotTiled { in_features },
        Err(_) => Affine4Route::OneRow,
    }
}

/// Logical weight bytes a whole block reads, by each affine 4-bit path.
///
/// **Both figures are for the whole block**, counting the packed weight, the
/// scales and the biases once each. Neither counts the activations or the
/// partials, which are not weight. To get a per-activation-row figure, divide by
/// the block's row count; the paths differ by that count, not by their tile
/// count.
///
/// This is arithmetic over the shape and the two kernels' address arithmetic. It
/// is not a measurement and it is not read off a device counter: the counters are
/// what would settle which path wins for a shape, and these figures only have to
/// agree with them.
pub struct WeightTraffic {
    /// Bytes `q4_matmul` reads for the whole block: the weight once per
    /// activation row.
    pub one_row_block: u64,
    /// Bytes the few-row path reads for the whole block: each weight tile is read
    /// once and reused by every activation row.
    pub few_row_block: u64,
}

/// The weight traffic the two affine 4-bit paths imply for a shape.
pub fn affine4_weight_traffic(shape: &FewRowShape) -> WeightTraffic {
    let matrix = (shape.out_features * (shape.in_features / 8) * 4) as u64
        + (shape.group_bytes() * 2) as u64;
    // The one-row kernel gives one lane per (output row, token) and that lane
    // walks the whole weight row, so every activation row pays for it. The
    // few-row kernel gives a threadgroup one tile of one output row and reuses
    // that tile for every row, so the whole matrix is paid once however many rows
    // the block has. Tiles do not change either figure; they only decide how the
    // few-row path is spread over threadgroups.
    WeightTraffic {
        one_row_block: matrix * shape.rows as u64,
        few_row_block: matrix,
    }
}

/// Bind and dispatch both passes of the few-row affine 4-bit matmul.
///
/// `partial` is the `[out_features, tiles, rows]` float32 scratch the two passes
/// share. Both buffers are checked against the shape before anything is bound.
#[allow(clippy::too_many_arguments)]
pub fn encode_q4_matmul_few_rows(
    encoder: &Encoder<'_>,
    shape: FewRowShape,
    x: &Buffer,
    packed: &Buffer,
    scales: &Buffer,
    biases: &Buffer,
    partial: &Buffer,
    out: &Buffer,
) -> Result<(), FewRowError> {
    let check = |argument: &'static str, needed: usize, buffer: &Buffer| {
        let available = buffer.len();
        if available < needed {
            return Err(FewRowError::BufferTooSmall {
                argument,
                needed,
                available,
            });
        }
        Ok(())
    };
    check("x", shape.input_bytes(), x)?;
    check("packed", shape.weight_bytes(), packed)?;
    check("scales", shape.group_bytes(), scales)?;
    check("biases", shape.group_bytes(), biases)?;
    check("partial", shape.partial_bytes(), partial)?;
    check("out", shape.output_bytes(), out)?;

    encoder.bind(0, x);
    encoder.bind(1, packed);
    encoder.bind(2, scales);
    encoder.bind(3, biases);
    encoder.bind(4, partial);
    encoder.set_u32x4(5, shape.partial_config());
    // One threadgroup per (output row, weight tile), and every threadgroup is
    // full, which is what lets the kernel barrier inside it.
    encoder.dispatch_threadgroups(
        FEW_ROW_PARTIAL_KERNEL,
        shape.out_features,
        shape.tiles(),
        FEW_ROW_LANES,
    )?;

    encoder.bind(0, partial);
    encoder.bind(1, out);
    encoder.set_u32x3(2, shape.reduce_config());
    encoder.dispatch(FEW_ROW_REDUCE_KERNEL, shape.out_features, shape.rows, 1)?;
    Ok(())
}

// ---------------------------------------------------------------------------
// The wide-load affine 4-bit matmul
// ---------------------------------------------------------------------------

/// The kernel that runs one wide-load affine 4-bit matmul.
///
/// The kernel gives one lane to each (output row, token) and reads the weight
/// sixteen bytes at a time. It folds the same terms in the same order as the
/// one-row kernel, so the two agree bit for bit.
pub const Q4_WIDE_KERNEL: &str = "q4_matmul_wide";

/// The input width the wide-load kernel needs.
///
/// The kernel reads the weight's words four at a time, the groups four at a
/// time and the activation four at a time, and each of those reads needs its
/// address aligned. A width that is a multiple of two hundred and fifty-six
/// gives all three: the words are a multiple of thirty-two, the groups a
/// multiple of four, and the columns a multiple of four.
pub const Q4_WIDE_WIDTH: usize = 256;

/// Whether a width can be served by the wide-load kernel.
///
/// The width has to be a whole number of groups of sixty-four for the
/// dequantisation to make sense at all, and a whole number of the wide kernel's
/// width for the wide loads to be aligned.
pub fn q4_wide_serves(in_features: usize) -> bool {
    in_features.is_multiple_of(Q4_WIDE_WIDTH)
}

/// Bind and dispatch one wide-load affine 4-bit matmul.
///
/// One lane per (output row, token), and the weight read sixteen bytes at a
/// time. The terms are folded in the order the one-row kernel folds them, so
/// the two agree bit for bit.
///
/// # Errors
///
/// Returns [`GpuError::Encode`] when the width is not a whole number of the
/// wide kernel's width, because the wide loads would not be aligned.
#[allow(clippy::too_many_arguments)]
pub fn encode_q4_matmul_wide(
    encoder: &Encoder<'_>,
    rows: usize,
    out_features: usize,
    in_features: usize,
    x: &Buffer,
    packed: &Buffer,
    scales: &Buffer,
    biases: &Buffer,
    out: &Buffer,
) -> Result<(), GpuError> {
    if !q4_wide_serves(in_features) {
        return Err(GpuError::Encode(format!(
            "a wide-load affine 4-bit matmul needs a width that is a multiple of {Q4_WIDE_WIDTH}, got \
             {in_features}"
        )));
    }
    encoder.bind(0, x);
    encoder.bind(1, packed);
    encoder.bind(2, scales);
    encoder.bind(3, biases);
    encoder.bind(4, out);
    encoder.set_u32x3(5, [rows as u32, out_features as u32, in_features as u32]);
    encoder.dispatch(Q4_WIDE_KERNEL, out_features, rows, 1)?;
    Ok(())
}

// ---------------------------------------------------------------------------
// The simdgroup-per-row affine 4-bit matmul
// ---------------------------------------------------------------------------

/// The kernel that folds one output row's reduction across a simdgroup.
///
/// The kernel gives one simdgroup to each output row. The thirty-two lanes
/// split the row's reduction, so a warp's load reaches one row's weight
/// instead of thirty-two rows' weights, and the reduction is thirty-two
/// chains the machine interleaves instead of one.
///
/// The sum's order is the simdgroup's rather than the input's, so this kernel
/// and the shipped one agree to a tolerance rather than bit for bit.
pub const Q4_ROW_KERNEL: &str = "q4_matmul_row";

/// The grouped simdgroup-per-row affine 4-bit matmul.
///
/// The kernel gives one threadgroup to a **group** of output rows instead of
/// to one row, so the activation is read once for the group and folded
/// against every row of it. The activation's traffic is the input's traffic
/// that a batched decode pays over and over, because a projection reads the
/// activation once for every output row, and the batched decode pays that
/// once per token.
///
/// The group's rows are the one-row kernel's rows, bit for bit: the lane
/// mapping, the dequantisation, the fold's order and the reduction are the
/// one-row kernel's.
pub const Q4_ROW_GROUP_KERNEL: &str = "q4_matmul_row_group";

/// Paired two-simdgroup single-token Q4 decode kernel for `K = 5120` (8 rows/TG).
pub const Q4_DECODE_PAIR_5120_KERNEL: &str = "q4_decode_pair_5120";

/// Paired two-simdgroup single-token Q4 decode kernel for `K = 6144` (8 rows/TG).
pub const Q4_DECODE_PAIR_6144_KERNEL: &str = "q4_decode_pair_6144";

/// Paired two-simdgroup single-token Q4 decode kernel for `K = 17408` (8 rows/TG).
pub const Q4_DECODE_PAIR_17408_KERNEL: &str = "q4_decode_pair_17408";

/// Paired two-simdgroup single-token Q4 narrow-row decode kernel for `K = 5120` (2 rows/TG).
pub const Q4_DECODE_ROW_PAIR_5120_KERNEL: &str = "q4_decode_row_pair_5120";

/// Paired two-simdgroup single-token Q4 narrow-row decode kernel for `K = 6144` (2 rows/TG).
pub const Q4_DECODE_ROW_PAIR_6144_KERNEL: &str = "q4_decode_row_pair_6144";

/// Paired two-simdgroup single-token Q4 narrow-row decode kernel for `K = 17408` (2 rows/TG).
pub const Q4_DECODE_ROW_PAIR_17408_KERNEL: &str = "q4_decode_row_pair_17408";

/// Every paired single-token Q4 decode kernel in `nn_linear_row.metal`.
pub const Q4_DECODE_PAIR_KERNELS: &[&str] = &[
    Q4_DECODE_PAIR_5120_KERNEL,
    Q4_DECODE_PAIR_6144_KERNEL,
    Q4_DECODE_PAIR_17408_KERNEL,
    Q4_DECODE_ROW_PAIR_5120_KERNEL,
    Q4_DECODE_ROW_PAIR_6144_KERNEL,
    Q4_DECODE_ROW_PAIR_17408_KERNEL,
];

/// Shape-generic contiguous factored single-token Q4G64 decode kernels (`in_features % 64 == 0`).
pub const Q4_DECODE_G64_F32_KERNEL: &str = "q4_decode_g64_f32";
pub const Q4_DECODE_G64_ADD_F32_KERNEL: &str = "q4_decode_g64_add_f32";
pub const Q4_DECODE_G64_FUSED3_F32_KERNEL: &str = "q4_decode_g64_fused3_f32";
pub const Q4_DECODE_G64_GATE_UP_SWIGLU_F32_KERNEL: &str = "q4_decode_g64_gate_up_swiglu_f32";

/// Complete list of shape-generic contiguous factored Q4G64 decode kernels.
pub const Q4_DECODE_G64_KERNELS: &[&str] = &[
    Q4_DECODE_G64_F32_KERNEL,
    Q4_DECODE_G64_ADD_F32_KERNEL,
    Q4_DECODE_G64_FUSED3_F32_KERNEL,
    Q4_DECODE_G64_GATE_UP_SWIGLU_F32_KERNEL,
];

/// Threads per threadgroup for the paired single-token Q4 decode kernels (two simdgroups).
pub const Q4_DECODE_PAIR_LANES: usize = 2 * SIMDGROUP_WIDTH;

/// Output rows folded by one `q4_decode_pair_*` threadgroup (four rows per simdgroup).
pub const Q4_DECODE_PAIR_ROWS_PER_GROUP: usize = 8;

/// Output rows folded by one `q4_decode_row_pair_*` threadgroup (one row per simdgroup).
pub const Q4_DECODE_ROW_PAIR_ROWS_PER_GROUP: usize = 2;

/// Output-row ceiling for selecting `q4_decode_row_pair_*` over `q4_decode_pair_*`.
///
/// At `O <= 256`, `q4_decode_pair_*` launches at most 32 threadgroups, which
/// under-fills wide Apple8 GPUs; `q4_decode_row_pair_*` launches `ceil(O / 2)`
/// threadgroups (up to 128 threadgroups / 256 simdgroups) with one accumulator
/// per lane while keeping exact per-lane reduction order.
pub const Q4_DECODE_ROW_PAIR_MAX_OUTPUT: usize = 256;

/// Apple8 small-M (`M = 2..=8`, `RT = 1`) wide `simdgroup_matrix` Q4 kernel (`NT = 4`, `S = 4`).
pub const Q4_SKINNY_R1_KERNEL: &str = "q4_matmul_skinny_r1";

/// Apple8 small-M (`M = 9..=16`, `RT = 2`) wide `simdgroup_matrix` Q4 kernel (`NT = 4`, `S = 4`).
pub const Q4_SKINNY_R2_KERNEL: &str = "q4_matmul_skinny_r2";

/// Apple8 small-M (`M = 2..=8`, `RT = 1`) narrow-output `simdgroup_matrix` Q4 kernel (`NT = 1`, `S = 4`).
pub const Q4_SKINNY_R1_N1_KERNEL: &str = "q4_matmul_skinny_r1_n1";

/// Apple8 small-M (`M = 9..=16`, `RT = 2`) narrow-output `simdgroup_matrix` Q4 kernel (`NT = 1`, `S = 4`).
pub const Q4_SKINNY_R2_N1_KERNEL: &str = "q4_matmul_skinny_r2_n1";

/// FP32 -> padded FP16 + per-group FP32 row-sums kernel for `q4_matmul_skinny_f16_*`.
pub const SKINNY_F32_TO_F16_ROWSUMS_KERNEL: &str = "skinny_f32_to_f16_rowsums";

/// Fused FP32 SwiGLU -> padded FP16 + per-group FP32 row-sums kernel.
pub const SWIGLU_F32_TO_F16_ROWSUMS_KERNEL: &str = "swiglu_f32_to_f16_rowsums";

/// Pre-converted FP16 `q4_matmul_skinny` (`RT = 1`, `NT = 4`, `S = 4`).
pub const Q4_SKINNY_F16_R1_KERNEL: &str = "q4_matmul_skinny_f16_r1";

/// Pre-converted FP16 `q4_matmul_skinny` (`RT = 2`, `NT = 4`, `S = 4`).
pub const Q4_SKINNY_F16_R2_KERNEL: &str = "q4_matmul_skinny_f16_r2";

/// Pre-converted FP16 `q4_matmul_skinny` (`RT = 1`, `NT = 2`, `S = 4`).
pub const Q4_SKINNY_F16_R1_N2_KERNEL: &str = "q4_matmul_skinny_f16_r1_n2";

/// Pre-converted FP16 `q4_matmul_skinny` (`RT = 2`, `NT = 2`, `S = 4`).
pub const Q4_SKINNY_F16_R2_N2_KERNEL: &str = "q4_matmul_skinny_f16_r2_n2";

/// Pre-converted FP16 `q4_matmul_skinny` (`RT = 1`, `NT = 1`, `S = 4`).
pub const Q4_SKINNY_F16_R1_N1_KERNEL: &str = "q4_matmul_skinny_f16_r1_n1";

/// Pre-converted FP16 `q4_matmul_skinny` (`RT = 2`, `NT = 1`, `S = 4`).
pub const Q4_SKINNY_F16_R2_N1_KERNEL: &str = "q4_matmul_skinny_f16_r2_n1";

/// Fused two-output wide FP16 `q4_matmul_skinny` (`RT = 1`, `NT = 4`, `S = 4`).
pub const Q4_SKINNY_F16_FUSED2_R1_KERNEL: &str = "q4_matmul_skinny_f16_fused2_r1";

/// Fused two-output wide FP16 `q4_matmul_skinny` (`RT = 2`, `NT = 4`, `S = 4`).
pub const Q4_SKINNY_F16_FUSED2_R2_KERNEL: &str = "q4_matmul_skinny_f16_fused2_r2";

/// Fused three-output wide FP16 `q4_matmul_skinny` (`RT = 1`, `NT = 4`, `S = 4`).
pub const Q4_SKINNY_F16_FUSED3_R1_KERNEL: &str = "q4_matmul_skinny_f16_fused3_r1";

/// Fused three-output wide FP16 `q4_matmul_skinny` (`RT = 2`, `NT = 4`, `S = 4`).
pub const Q4_SKINNY_F16_FUSED3_R2_KERNEL: &str = "q4_matmul_skinny_f16_fused3_r2";

/// Fused narrow two-output grid split-K FP16 `q4_matmul_skinny` (`RT = 1`, `S = 2`).
pub const Q4_SKINNY_F16_AB_SPLITK_R1_KERNEL: &str = "q4_matmul_skinny_f16_ab_splitk_r1";

/// Fused narrow two-output grid split-K FP16 `q4_matmul_skinny` (`RT = 2`, `S = 2`).
pub const Q4_SKINNY_F16_AB_SPLITK_R2_KERNEL: &str = "q4_matmul_skinny_f16_ab_splitk_r2";

/// Split-K partial reduction kernel for `q4_matmul_skinny_f16_ab_splitk_*`.
pub const Q4_SKINNY_AB_REDUCE_KERNEL: &str = "q4_matmul_skinny_ab_reduce";

/// Grid K-slices used by `q4_matmul_skinny_f16_ab_splitk_*`.
pub const Q4_SKINNY_AB_SPLIT_K: usize = 8;

/// Every small-M `simdgroup_matrix` Q4 kernel in `nn_linear_row.metal`.
pub const Q4_SKINNY_KERNELS: &[&str] = &[
    Q4_SKINNY_R1_KERNEL,
    Q4_SKINNY_R2_KERNEL,
    Q4_SKINNY_R1_N1_KERNEL,
    Q4_SKINNY_R2_N1_KERNEL,
    SKINNY_F32_TO_F16_ROWSUMS_KERNEL,
    SWIGLU_F32_TO_F16_ROWSUMS_KERNEL,
    Q4_SKINNY_F16_R1_KERNEL,
    Q4_SKINNY_F16_R2_KERNEL,
    Q4_SKINNY_F16_R1_N2_KERNEL,
    Q4_SKINNY_F16_R2_N2_KERNEL,
    Q4_SKINNY_F16_R1_N1_KERNEL,
    Q4_SKINNY_F16_R2_N1_KERNEL,
    "q4_matmul_skinny_f16_r1_n2_s8",
    "q4_matmul_skinny_f16_r1_n2_ks4",
    "q4_matmul_skinny_f16_r2_n2_ks4",
    Q4_SKINNY_F16_FUSED2_R1_KERNEL,
    Q4_SKINNY_F16_FUSED2_R2_KERNEL,
    Q4_SKINNY_F16_FUSED3_R1_KERNEL,
    Q4_SKINNY_F16_FUSED3_R2_KERNEL,
    Q4_SKINNY_F16_AB_SPLITK_R1_KERNEL,
    Q4_SKINNY_F16_AB_SPLITK_R2_KERNEL,
    Q4_SKINNY_AB_REDUCE_KERNEL,
];

/// Minimum activation rows served by `q4_matmul_skinny_*`.
pub const Q4_SKINNY_MIN_ROWS: usize = 2;

/// Maximum activation rows served by `q4_matmul_skinny_*`.
pub const Q4_SKINNY_MAX_ROWS: usize = 16;

/// Intra-threadgroup split-K simdgroup count for `q4_matmul_skinny_*`.
pub const Q4_SKINNY_SPLIT_K: usize = 4;

/// Threads per threadgroup for `q4_matmul_skinny_*` (`4` simdgroups = `128` lanes).
pub const Q4_SKINNY_LANES: usize = Q4_SKINNY_SPLIT_K * SIMDGROUP_WIDTH;

/// Output-feature ceiling for selecting `NT = 1` (`8` cols/TG) over wide `NT = 4`/`2`
/// so `O <= 1024` projections (e.g. `48`, `128`, `1024`) launch enough threadgroups
/// to fill Apple8's 60-76 GPU cores.
pub const Q4_SKINNY_NARROW_MAX_OUTPUT: usize = 1024;

/// Apple8 `M = 2` register-tiled Q4 decode kernel for general `K % 64 == 0` (4 rows/TG).
pub const Q4_DECODE_R2_KERNEL: &str = "q4_decode_r2";

/// Apple8 `M = 2` register-tiled Q4 decode kernel specialized for `K = 5120` (4 rows/TG).
pub const Q4_DECODE_R2_5120_KERNEL: &str = "q4_decode_r2_5120";

/// Apple8 `M = 2` register-tiled Q4 decode kernel specialized for `K = 6144` (4 rows/TG).
pub const Q4_DECODE_R2_6144_KERNEL: &str = "q4_decode_r2_6144";

/// Apple8 `M = 2` register-tiled Q4 decode kernel specialized for `K = 17408` (4 rows/TG).
pub const Q4_DECODE_R2_17408_KERNEL: &str = "q4_decode_r2_17408";

/// Apple8 `M = 2` narrow-output register-tiled Q4 decode kernel (`O <= 256`, 2 rows/TG).
pub const Q4_DECODE_R2_N1_KERNEL: &str = "q4_decode_r2_n1";

/// Apple8 `M = 3` register-tiled Q4 decode kernel for general `K % 64 == 0` (4 rows/TG).
pub const Q4_DECODE_R3_KERNEL: &str = "q4_decode_r3";

/// Apple8 `M = 3` register-tiled Q4 decode kernel specialized for `K = 5120` (4 rows/TG).
pub const Q4_DECODE_R3_5120_KERNEL: &str = "q4_decode_r3_5120";

/// Apple8 `M = 3` register-tiled Q4 decode kernel specialized for `K = 6144` (4 rows/TG).
pub const Q4_DECODE_R3_6144_KERNEL: &str = "q4_decode_r3_6144";

/// Apple8 `M = 3` register-tiled Q4 decode kernel specialized for `K = 17408` (4 rows/TG).
pub const Q4_DECODE_R3_17408_KERNEL: &str = "q4_decode_r3_17408";

/// Apple8 `M = 3` narrow-output register-tiled Q4 decode kernel (`O <= 256`, 2 rows/TG).
pub const Q4_DECODE_R3_N1_KERNEL: &str = "q4_decode_r3_n1";

/// Every `M = 2..=3` register-tiled Q4 decode kernel in `nn_linear_row.metal`.
pub const Q4_DECODE_R2_KERNELS: &[&str] = &[
    Q4_DECODE_R2_KERNEL,
    Q4_DECODE_R2_5120_KERNEL,
    Q4_DECODE_R2_6144_KERNEL,
    Q4_DECODE_R2_17408_KERNEL,
    Q4_DECODE_R2_N1_KERNEL,
    Q4_DECODE_R3_KERNEL,
    Q4_DECODE_R3_5120_KERNEL,
    Q4_DECODE_R3_6144_KERNEL,
    Q4_DECODE_R3_17408_KERNEL,
    Q4_DECODE_R3_N1_KERNEL,
];

/// Minimum activation rows served by `q4_decode_r2` / `q4_decode_r3`.
pub const Q4_DECODE_R2_MIN_ROWS: usize = 2;

/// Maximum activation rows served by `q4_decode_r2` / `q4_decode_r3`.
pub const Q4_DECODE_R2_MAX_ROWS: usize = 3;

/// Threads per threadgroup for `q4_decode_r2` / `q4_decode_r3` (two simdgroups).
pub const Q4_DECODE_R2_LANES: usize = 2 * SIMDGROUP_WIDTH;

/// Output rows folded by one wide `q4_decode_r2` / `r3` threadgroup (four rows per simdgroup).
pub const Q4_DECODE_R2_ROWS_PER_GROUP: usize = 8;

/// Output rows folded by one narrow `q4_decode_r2_n1` / `r3_n1` threadgroup (one row per simdgroup).
pub const Q4_DECODE_R2_N1_ROWS_PER_GROUP: usize = 2;

/// Output-feature ceiling for selecting `q4_decode_r{2,3}_n1` (2 rows/TG) over wide 4 rows/TG.
pub const Q4_DECODE_R2_NARROW_MAX_OUTPUT: usize = 256;

/// The output rows one threadgroup of the grouped kernel folds.
///
/// The kernel declares the same bound as its own `Q4_ROW_ROWS_PER_GROUP`.
///
/// Four is a register bound. The kernel holds one accumulator per token and
/// per row of the group, and it holds the group's dequantised words while it
/// folds the token loop, so the group's rows and the batch's tokens share the
/// lane's register file. Eight rows and eight tokens do not fit beside the
/// dequantised words: the measurement that chose the bound put an eight-row
/// group at 65 milliseconds for a single batched forward against 53 for a
/// four-row group, and the difference is the spill.
pub const Q4_ROW_ROWS_PER_GROUP: usize = 4;

/// The fewest threadgroups the grouped kernel is worth dispatching.
///
/// The grouped kernel's grid is one threadgroup per group of rows, so a
/// projection with few output rows has few threadgroups and the device is
/// left idle next to it. The one-row kernel gives every output row its own
/// threadgroup, so it fills the device better on a narrow projection, and the
/// host keeps a narrow projection there.
///
/// The number is a measurement of the device the round measures on: a device
/// holds a few hundred simdgroups, and a grid of a few hundred threadgroups
/// fills it. A projection with fewer rows than this stays on the one-row
/// kernel. The value is a row-variant input: the `consolidated` variant
/// lowers it so the grouped kernel engages for the decode's shapes.
pub const Q4_ROW_GROUP_MIN_THREADGROUPS: usize = NN_ROW_GROUP_MIN_THREADGROUPS;

/// The activation's bytes above which the grouped kernel pays for itself.
///
/// The grouped kernel's benefit is the activation's traffic: a projection
/// reads the activation once for every output row, and the batch pays that
/// once per token. While the activation fits in the device's cache, those
/// re-reads are cache hits and the traffic is cheap, and the one-row kernel's
/// grid fills the device better. Once the activation no longer fits, the
/// re-reads go to the slower cache and the grouped kernel's smaller traffic
/// is what pays.
///
/// The bound is the size of the device's cache for the activation: on the
/// converted model the two paths cross at a batch of seven tokens, whose
/// activation is a hundred and forty kilobytes while a batch of six is a
/// hundred and twenty.
pub const Q4_ROW_GROUP_MIN_ACTIVATION_BYTES: usize = NN_ROW_GROUP_MIN_ACTIVATION_BYTES;

/// The lanes one threadgroup of the row family holds.
///
/// The shipped shape is one simdgroup per threadgroup; a wider row variant
/// holds several, and the kernel's reduction adds the simdgroups' totals in
/// simdgroup order. The grid is one threadgroup per output row at any
/// variant, so this is the threadgroup's width too.
pub const Q4_ROW_LANES: usize = NN_ROW_LANES;

// The row shape variant the metallib beside this source was compiled with,
// by the same mechanism as the half variant's: `hack/build-metallib.sh`
// writes these constants from `NN_ROW_VARIANT` and compiles
// `nn_linear_row.metal` with the same `-D` macros, so the dispatch and the
// kernels are one decision. The names the include defines are the file's
// contract with the script: `NN_ROW_VARIANT_ID`, `NN_ROW_LANES`,
// `NN_ROW_GROUP_MIN_THREADGROUPS`, `NN_ROW_GROUP_MIN_ACTIVATION_BYTES`.
include!(concat!(env!("OUT_DIR"), "/kernels-build/nn_row_variant.rs"));

// The phase-one GEMV kernel's marker, the same contract with the script:
// the names the include defines are `P1_ENABLED`, `P1_TG_SIZE`,
// `P1_ROWS_PER_LANE`, `P1_U4_WIDTH`, `P1_K_SPLIT`, `P1_TOKENS`. The
// shipped build writes the kernel off; the constants name the knob values
// the sweep can set.
include!(concat!(env!("OUT_DIR"), "/kernels-build/nn_gemv_p1.rs"));

/// The row shape variant this build's metallib was compiled with.
///
/// The shipped default reads `consolidated` — the decode battle's winner,
/// adopted as the default: the grouped kernel engages on the one-token
/// decode. `l32w16` names the bare one-row kernel row, and a variant build
/// reads the id it was built with. A report that names which shape it measured
/// names this.
pub fn row_variant() -> &'static str {
    NN_ROW_VARIANT_ID
}

/// Whether the row family's consolidated variant is compiled in.
///
/// The consolidated variant routes the decode's one-row projections through
/// the grouped dispatch instead of the one-row kernel: the grouped kernel's
/// two gates (above) are compiled down to admit the decode's shapes, so a
/// projection's `out` one-row dispatches become `out / 4` grouped ones and
/// the activation is read once per group. The shipped default is this
/// variant, adopted from the decode battle; the `l32w16` row keeps the
/// one-row dispatch, which is the reference the grouped kernel is pinned
/// against.
pub fn q4_row_consolidated() -> bool {
    NN_ROW_VARIANT_ID == "consolidated"
}

/// Whether this build carries the fused row kernels.
///
/// `NN_ROW_FUSED=1` compiles `q4_matmul_row_fused2` and `q4_matmul_row_fused3`
/// — two and three of the family's weights per dispatch, for the MLP's gate
/// and up and the attention's q, k and v. The default build compiles none of
/// it, byte for byte the shipped library.
pub fn row_fused() -> bool {
    NN_ROW_FUSED
}

/// The kernel names the fused build adds to the device's pipeline list.
///
/// Empty in a build without the fused kernels; the model's open appends this
/// to its own list, exactly as it does the extra kernels a caller hands it.
pub fn row_fused_kernels() -> &'static [&'static str] {
    if NN_ROW_FUSED {
        &[Q4_ROW_FUSED2_KERNEL, Q4_ROW_FUSED3_KERNEL]
    } else {
        &[]
    }
}

/// The split-K factor this build compiled into the row family.
///
/// `1` means the build carries no split-K kernels (the default); `8` or `4`
/// means the split and reduce kernels exist and the dispatch asks for that
/// factor. The effective split of a projection is this factor capped by the
/// row's own block count, so a shallow row splits less than the factor
/// states.
pub fn row_splitk_factor() -> usize {
    NN_ROW_SPLITK_FACTOR
}

/// Whether this build carries the split-K row kernels.
pub fn row_splitk_enabled() -> bool {
    NN_ROW_SPLITK_FACTOR > 1
}

/// The kernel that folds one row's K slice: one threadgroup per (row, slice).
pub const Q4_ROW_SPLITK_KERNEL: &str = "q4_matmul_row_split";

/// The kernel that adds one row's slices in slice order.
pub const Q4_ROW_SPLITK_REDUCE_KERNEL: &str = "q4_matmul_row_split_reduce";

/// The kernel names the split-K build adds to the device's pipeline list.
///
/// Empty in a build without the split-K kernels; the model's open appends
/// this to its own list, exactly as it does the fused kernels' names.
/// The phase-one GEMV kernel's name, for a build that carries it.
pub const Q4_GEMV_P1_KERNEL: &str = "q4_gemv_p1";

/// Whether this build compiled the phase-one GEMV kernel in.
///
/// The shipped build does not: the kernel rides `NN_GEMV_P1=1` until it
/// wins on the machine that carries the default, and a build without the
/// flag is byte for byte the committed library.
pub fn gemv_p1_enabled() -> bool {
    P1_ENABLED
}

/// The threadgroup size the phase-one GEMV compiled with: the sweep knob
/// the Ultra's pure-stream probe called (256 was its worst streaming
/// geometry), landed on 128 for the primary build.
pub fn gemv_p1_tg_size() -> usize {
    P1_TG_SIZE
}

/// The output rows one lane of the phase-one GEMV owns: eight at the
/// primary build, four at the variant.
pub fn gemv_p1_rows_per_lane() -> usize {
    P1_ROWS_PER_LANE
}

/// Whether the phase-one GEMV's lane slices load 32 values (uint4) or 16
/// (uint2). The uint4 width is primary.
pub fn gemv_p1_uint4_width() -> bool {
    P1_U4_WIDTH
}

/// The K slices one threadgroup of the phase-one GEMV splits its simdgroups
/// into. One means every simdgroup walks the whole K on its own rows; more
/// means the slices share the rows and the reduction adds the slice
/// partials in slice order through the threadgroup's scratch.
pub fn gemv_p1_k_split() -> usize {
    P1_K_SPLIT
}

/// The token count the phase-one GEMV folds against one read of the weight.
pub fn gemv_p1_tokens() -> usize {
    P1_TOKENS
}

/// The output rows one threadgroup of the phase-one GEMV folds.
pub fn gemv_p1_rows_per_threadgroup() -> usize {
    (P1_TG_SIZE / 32 / P1_K_SPLIT) * P1_ROWS_PER_LANE
}

/// Whether the phase-one GEMV can serve this width.
///
/// The kernel walks whole scale groups, so the width is a multiple of
/// sixty-four; the tail slices are predicated, so no finer divisibility is
/// asked.
pub fn gemv_p1_serves(in_features: usize) -> bool {
    in_features > 0 && in_features.is_multiple_of(64)
}

/// The kernel names the phase-one GEMV build adds to the device's pipeline
/// list. Empty in a build without it, exactly as the fused kernels' names
/// are.
pub fn gemv_p1_kernels() -> &'static [&'static str] {
    if P1_ENABLED {
        &[Q4_GEMV_P1_KERNEL]
    } else {
        &[]
    }
}

/// Bind and dispatch the phase-one GEMV.
///
/// One dispatch per projection: the K split is intra-threadgroup, the
/// partials never leave the threadgroup, and the dispatch count the decode
/// runs stays at one kernel per projection. The grid covers every output
/// row; the kernel predicates the tail rows itself.
///
/// # Errors
///
/// Returns [`GpuError::Encode`] when the build carries no phase-one GEMV
/// kernel (the default), when the width is not a whole number of scale
/// groups, or when the token count leaves the build's bound.
#[allow(clippy::too_many_arguments)]
pub fn encode_q4_gemv_p1(
    encoder: &Encoder<'_>,
    tokens: usize,
    out_features: usize,
    in_features: usize,
    x: &Buffer,
    packed: &Buffer,
    scales: &Buffer,
    biases: &Buffer,
    out: &Buffer,
) -> Result<(), GpuError> {
    if !gemv_p1_enabled() {
        return Err(GpuError::Encode(
            "this build carries no phase-one GEMV kernel; build with NN_GEMV_P1=1".to_owned(),
        ));
    }
    let bound = gemv_p1_tokens();
    if tokens == 0 || tokens > bound {
        return Err(GpuError::Encode(format!(
            "the phase-one GEMV folds between one and {bound} tokens, got {tokens}"
        )));
    }
    if !gemv_p1_serves(in_features) {
        return Err(GpuError::Encode(format!(
            "the phase-one GEMV needs a width that is a multiple of 64, got {in_features}"
        )));
    }
    encoder.bind(0, x);
    encoder.bind(1, packed);
    encoder.bind(2, scales);
    encoder.bind(3, biases);
    encoder.bind(4, out);
    encoder.set_u32x3(5, [tokens as u32, out_features as u32, in_features as u32]);
    let groups = out_features.div_ceil(gemv_p1_rows_per_threadgroup());
    encoder.dispatch_threadgroups(Q4_GEMV_P1_KERNEL, groups, 1, gemv_p1_tg_size())?;
    Ok(())
}

pub fn row_splitk_kernels() -> &'static [&'static str] {
    if row_splitk_enabled() {
        &[Q4_ROW_SPLITK_KERNEL, Q4_ROW_SPLITK_REDUCE_KERNEL]
    } else {
        &[]
    }
}

/// The K slices one row of this width folds, under this build's factor.
///
/// The factor is capped by the row's own block count — a slice owns at least
/// one whole 256-value block, because the block is the scale group's unit —
/// and the answer is what the split dispatch actually runs.
pub fn q4_row_splitk_slices(in_features: usize) -> usize {
    let blocks = in_features / Q4_ROW_WIDTH;
    row_splitk_factor().min(blocks).max(1)
}

/// Whether a width is one the split-K pair serves: the build carries the
/// kernels and the width splits into at least two whole blocks.
pub fn q4_row_splitk_serves(in_features: usize) -> bool {
    row_splitk_enabled() && q4_row_splitk_slices(in_features) >= 2
}

/// The bytes one projection's split-K partials occupy.
///
/// The partials are `[slices, out_features, token bound]` floats, and the
/// token bound is the row kernel's own, so one buffer sized for the model's
/// widest output serves every projection.
pub fn q4_row_splitk_partial_bytes(out_features: usize) -> usize {
    row_splitk_factor().max(1) * out_features * Q4_ROW_MAX_TOKENS * 4
}

/// The input width the simdgroup-per-row kernel needs.
///
/// The width has to be a whole number of the kernel's two hundred and
/// fifty-six-value blocks, so the last step's tail is a lane group with no
/// block rather than a partial block. The kernel has no tail path, and the
/// host refuses a width that is not a whole number of blocks.
pub const Q4_ROW_WIDTH: usize = 256;

/// The most tokens the simdgroup-per-row kernel folds against one read of the
/// weight.
///
/// The bound is a register bound: the kernel holds one accumulator per token,
/// and the host refuses a larger token count rather than letting the kernel
/// refuse it. The kernel declares the same bound as its own
/// `Q4_ROW_MAX_TOKENS`.
pub const Q4_ROW_MAX_TOKENS: usize = 8;

/// Whether a width can be served by the simdgroup-per-row kernel.
///
/// The width has to be a whole number of the kernel's blocks for the
/// dequantisation to make sense at all, because one scale and one bias cover
/// each group of sixty-four values and the blocks hold four groups each.
pub fn q4_row_serves(in_features: usize) -> bool {
    in_features.is_multiple_of(Q4_ROW_WIDTH)
}

const Q4_SCALAR_KERNEL: &str = "q4_matmul";

fn apple8_exact_block_pipelines(
    architecture: Option<GpuFamily>,
    metal_version: Option<GpuFamily>,
    row_routed: bool,
    fits: impl Fn(&'static str, usize) -> bool,
) -> bool {
    architecture == Some(GpuFamily::Apple8)
        && metal_version == Some(GpuFamily::Metal4)
        && row_routed
        && q4_row_consolidated()
        && Q4_ROW_LANES == 32
        && Q4_ROW_GROUP_MIN_THREADGROUPS == 1
        && Q4_ROW_GROUP_MIN_ACTIVATION_BYTES == 0
        && row_splitk_factor() == 1
        && !row_fused()
        && !gemv_p1_enabled()
        && [
            (Q4_SCALAR_KERNEL, 64),
            (Q4_ROW_GROUP_KERNEL, Q4_ROW_LANES),
            (ATTENTION_KERNEL, ATTENTION_LANES),
            (ATTENTION_SPLIT_ONLINE_KERNEL, ATTENTION_SPLIT_LANES),
            (ATTENTION_COMBINE_KERNEL, ATTENTION_COMBINE_MAX_LANES),
        ]
        .into_iter()
        .all(|(name, threads)| fits(name, threads))
}

#[cfg(test)]
#[test]
fn apple8_exact_block_requires_actual_device_and_all_pipelines() {
    let apple8 = Some(GpuFamily::Apple8);
    let metal4 = Some(GpuFamily::Metal4);
    let all = |_, _| true;
    let shipped = q4_row_consolidated()
        && Q4_ROW_LANES == 32
        && Q4_ROW_GROUP_MIN_THREADGROUPS == 1
        && Q4_ROW_GROUP_MIN_ACTIVATION_BYTES == 0
        && row_splitk_factor() == 1
        && !row_fused()
        && !gemv_p1_enabled();
    assert_eq!(
        apple8_exact_block_pipelines(apple8, metal4, true, all),
        shipped
    );
    assert!(!apple8_exact_block_pipelines(
        Some(GpuFamily::Apple10),
        metal4,
        true,
        all
    ));
    assert!(!apple8_exact_block_pipelines(None, metal4, true, all));
    assert!(!apple8_exact_block_pipelines(
        apple8,
        Some(GpuFamily::Metal3),
        true,
        all
    ));
    assert!(!apple8_exact_block_pipelines(apple8, None, true, all));
    assert!(!apple8_exact_block_pipelines(apple8, metal4, false, all));
    for missing in [
        Q4_SCALAR_KERNEL,
        Q4_ROW_GROUP_KERNEL,
        ATTENTION_KERNEL,
        ATTENTION_SPLIT_ONLINE_KERNEL,
        ATTENTION_COMBINE_KERNEL,
    ] {
        assert!(!apple8_exact_block_pipelines(
            apple8,
            metal4,
            true,
            |pso, _| pso != missing
        ));
    }
}

/// Whether the row wrapper dispatches the grouped PSO for this shape.
pub fn q4_uses_grouped(tokens: usize, output: usize, input: usize) -> bool {
    (1..=Q4_ROW_MAX_TOKENS).contains(&tokens)
        && input != 0
        && q4_row_serves(input)
        && output.div_ceil(Q4_ROW_ROWS_PER_GROUP) >= Q4_ROW_GROUP_MIN_THREADGROUPS
        && tokens
            .checked_mul(input)
            .and_then(|values| values.checked_mul(size_of::<f32>()))
            .is_some_and(|bytes| bytes > Q4_ROW_GROUP_MIN_ACTIVATION_BYTES)
}

// The kernels index each plane with uint even on a 64-bit host.
fn q4_required_bytes(rows: usize, output: usize, input: usize) -> Result<[usize; 5], GpuError> {
    if rows == 0 || output == 0 || input == 0 || !input.is_multiple_of(Q4_GROUP) {
        return Err(GpuError::Encode(
            "invalid affine 4-bit projection dimensions".into(),
        ));
    }

    let bytes = |outer: usize, inner: usize, element_size: usize| {
        let elements = outer
            .checked_mul(inner)
            .filter(|&count| u32::try_from(count).is_ok())
            .ok_or_else(|| GpuError::Encode("affine 4-bit projection index exceeds uint".into()))?;
        elements
            .checked_mul(element_size)
            .ok_or_else(|| GpuError::Encode("affine 4-bit projection byte span overflow".into()))
    };
    let params = bytes(output, input / Q4_GROUP, size_of::<u16>())?;
    Ok([
        bytes(rows, input, size_of::<f32>())?,
        bytes(output, input / 8, size_of::<u32>())?,
        params,
        params,
        bytes(rows, output, size_of::<f32>())?,
    ])
}

/// Validate the activation, packed weights, scales, biases and output in
/// binding order before encoding an affine 4-bit projection.
///
/// # Errors
///
/// Returns an error for invalid dimensions, overflowing shader indices,
/// misaligned bindings, or a span too short for the projection.
pub fn check_q4_buffers(
    rows: usize,
    output: usize,
    input: usize,
    buffers: [&Buffer; 5],
) -> Result<(), GpuError> {
    check_q4_bindings(rows, output, input, buffers.map(|buffer| buffer.span))
}

/// Bind the scalar FP32 projection on the (output, token) grid.
///
/// # Errors
///
/// Returns an error if the dimensions or bindings are invalid or dispatch fails.
pub fn encode_q4_matmul_scalar(
    encoder: &Encoder<'_>,
    rows: usize,
    output: usize,
    input: usize,
    buffers: [&Buffer; 5],
) -> Result<(), GpuError> {
    check_q4_buffers(rows, output, input, buffers)?;
    for (slot, buffer) in buffers.into_iter().enumerate() {
        encoder.bind(slot, buffer);
    }
    encoder.set_u32x3(5, [rows as u32, output as u32, input as u32]);
    encoder.dispatch(Q4_SCALAR_KERNEL, output, rows, 1)
}

// ---------------------------------------------------------------------------
// Mixed-precision affine Q6G64 / Q8G64 matmul and Q4 / Q6 / Q8 / BF16 gather
// ---------------------------------------------------------------------------

/// Group width for affine 6-bit (`Q6G64`) weights.
pub const Q6_GROUP: usize = 64;

/// Group width for affine 5-bit (`Q5G64`) weights.
pub const Q5_GROUP: usize = 64;

/// Group width for affine 8-bit (`Q8G64`) weights.
pub const Q8_GROUP: usize = 64;

/// Simdgroup-reduced decode affine 5-bit matmul kernel.
pub const Q5_ROW_KERNEL: &str = "q5_matmul_row";

/// Weight-reusing `simdgroup_half8x8` skinny (`M = 2..=8`) affine 5-bit matmul kernel.
pub const Q5_SKINNY_KERNEL: &str = "q5_matmul_skinny";

/// Tiled FP16-operand `simdgroup_matrix` multi-row affine 5-bit matmul kernel.
pub const Q5_MMA_KERNEL: &str = "q5_matmul_mma";

/// Affine 5-bit embedding gather kernel.
pub const EMBED_GATHER_Q5_KERNEL: &str = "embed_gather_q5";

/// Scalar reference/fallback affine 6-bit matmul kernel.
pub const Q6_SCALAR_KERNEL: &str = "q6_matmul";

/// Simdgroup-reduced decode affine 6-bit matmul kernel.
pub const Q6_ROW_KERNEL: &str = "q6_matmul_row";

/// Weight-reusing `simdgroup_half8x8` skinny (`M = 2..=8`) affine 6-bit matmul kernel.
pub const Q6_SKINNY_KERNEL: &str = "q6_matmul_skinny";

/// Tiled FP32 `simdgroup_matrix` multi-row affine 6-bit matmul kernel.
pub const Q6_MMA_KERNEL: &str = "q6_matmul_mma";

/// Scalar reference/fallback affine 8-bit matmul kernel.
pub const Q8_SCALAR_KERNEL: &str = "q8_matmul";

/// Simdgroup-reduced decode affine 8-bit matmul kernel.
pub const Q8_ROW_KERNEL: &str = "q8_matmul_row";

/// Fused 2-projection decode affine 8-bit matmul kernel sharing input `x`.
pub const Q8_ROW_PAIR_KERNEL: &str = "q8_matmul_row_pair";

/// Fused 3-projection decode affine 8-bit matmul kernel sharing input `x`.
pub const Q8_ROW_TRIPLE_KERNEL: &str = "q8_matmul_row_triple";

/// Fused 4-projection decode affine 8-bit matmul kernel sharing input `x`.
pub const Q8_ROW_QUAD_KERNEL: &str = "q8_matmul_row_quad";

/// Weight-reusing `simdgroup_half8x8` skinny (`M = 2..=8`) affine 8-bit matmul kernel.
pub const Q8_SKINNY_KERNEL: &str = "q8_matmul_skinny";

/// Fused 2-projection `simdgroup_half8x8` skinny (`M = 2..=8`) affine 8-bit matmul kernel.
pub const Q8_SKINNY_PAIR_KERNEL: &str = "q8_matmul_skinny_pair";

/// Fused 3-projection `simdgroup_half8x8` skinny (`M = 2..=8`) affine 8-bit matmul kernel.
pub const Q8_SKINNY_TRIPLE_KERNEL: &str = "q8_matmul_skinny_triple";

/// Fused 4-projection `simdgroup_half8x8` skinny (`M = 2..=8`) affine 8-bit matmul kernel.
pub const Q8_SKINNY_QUAD_KERNEL: &str = "q8_matmul_skinny_quad";

/// All multi-projection `Q8G64` decode and skinny kernel names.
pub const Q8_MULTI_PROJ_KERNELS: &[&str] = &[
    Q8_ROW_PAIR_KERNEL,
    Q8_ROW_TRIPLE_KERNEL,
    Q8_ROW_QUAD_KERNEL,
    Q8_SKINNY_PAIR_KERNEL,
    Q8_SKINNY_TRIPLE_KERNEL,
    Q8_SKINNY_QUAD_KERNEL,
];

/// Tiled FP32 `simdgroup_matrix` multi-row affine 8-bit matmul kernel.
pub const Q8_MMA_KERNEL: &str = "q8_matmul_mma";

/// Affine 4-bit embedding gather kernel.
pub const EMBED_GATHER_Q4_KERNEL: &str = "embed_q4";

/// Affine 6-bit embedding gather kernel.
pub const EMBED_GATHER_Q6_KERNEL: &str = "embed_gather_q6";

/// Affine 8-bit embedding gather kernel.
pub const EMBED_GATHER_Q8_KERNEL: &str = "embed_gather_q8";

/// Unquantized BF16 embedding gather kernel.
pub const EMBED_GATHER_BF16_KERNEL: &str = "embed_gather_bf16";

const Q68_ROW_SIMDGROUPS: usize = 4;
const Q68_ROW_TILE_ROWS: usize = 8;
const Q68_ROW_SPLIT_THREADS: usize = Q68_ROW_SIMDGROUPS * SIMDGROUP_WIDTH;
const Q68_ROW_SPLIT_MAX_OUT: usize = 512;
const Q68_SKINNY_WIDE_THREADS: usize = 8 * SIMDGROUP_WIDTH;
const Q68_SKINNY_DENSE_THREADS: usize = 16 * SIMDGROUP_WIDTH;
const Q68_SKINNY_MED_MIN_OUT: usize = 1024;

const Q68_MMA_THREADS: usize = 128;
const Q68_MMA_NR1: usize = 64;
const Q68_MMA_NR0: usize = 32;

fn q68_plane_bytes(
    outer: usize,
    inner: usize,
    element_size: usize,
    label: &str,
) -> Result<usize, GpuError> {
    outer
        .checked_mul(inner)
        .and_then(|elements| elements.checked_mul(element_size))
        .ok_or_else(|| GpuError::Encode(format!("{label} byte span overflow")))
}

fn q6_required_bytes(rows: usize, output: usize, input: usize) -> Result<[usize; 5], GpuError> {
    if rows == 0 || output == 0 || input == 0 || !input.is_multiple_of(Q6_GROUP) {
        return Err(GpuError::Encode(
            "invalid affine 6-bit projection dimensions".into(),
        ));
    }
    if u32::try_from(rows).is_err()
        || u32::try_from(output).is_err()
        || u32::try_from(input).is_err()
    {
        return Err(GpuError::Encode(
            "affine 6-bit projection dimension exceeds uint".into(),
        ));
    }
    let groups = input / Q6_GROUP;
    let params = q68_plane_bytes(output, groups, size_of::<u16>(), "affine 6-bit")?;
    Ok([
        q68_plane_bytes(rows, input, size_of::<f32>(), "affine 6-bit")?,
        q68_plane_bytes(output, groups * 12, size_of::<u32>(), "affine 6-bit")?,
        params,
        params,
        q68_plane_bytes(rows, output, size_of::<f32>(), "affine 6-bit")?,
    ])
}

fn q8_required_bytes(rows: usize, output: usize, input: usize) -> Result<[usize; 5], GpuError> {
    if rows == 0 || output == 0 || input == 0 || !input.is_multiple_of(Q8_GROUP) {
        return Err(GpuError::Encode(
            "invalid affine 8-bit projection dimensions".into(),
        ));
    }
    if u32::try_from(rows).is_err()
        || u32::try_from(output).is_err()
        || u32::try_from(input).is_err()
    {
        return Err(GpuError::Encode(
            "affine 8-bit projection dimension exceeds uint".into(),
        ));
    }
    let groups = input / Q8_GROUP;
    let params = q68_plane_bytes(output, groups, size_of::<u16>(), "affine 8-bit")?;
    Ok([
        q68_plane_bytes(rows, input, size_of::<f32>(), "affine 8-bit")?,
        q68_plane_bytes(output, input / 4, size_of::<u32>(), "affine 8-bit")?,
        params,
        params,
        q68_plane_bytes(rows, output, size_of::<f32>(), "affine 8-bit")?,
    ])
}

fn check_q6_bindings(
    rows: usize,
    output: usize,
    input: usize,
    spans: [Range; 5],
) -> Result<(), GpuError> {
    let required = q6_required_bytes(rows, output, input)?;
    for (slot, alignment) in [16, 4, 2, 2, 4].into_iter().enumerate() {
        let span = spans[slot];
        if !span.start().is_multiple_of(alignment) {
            return Err(GpuError::Encode(format!(
                "affine 6-bit binding {slot} needs a {alignment}-byte aligned offset"
            )));
        }
        Range::check(0, required[slot], span.len())?;
    }
    Ok(())
}

fn check_q8_bindings(
    rows: usize,
    output: usize,
    input: usize,
    spans: [Range; 5],
) -> Result<(), GpuError> {
    let required = q8_required_bytes(rows, output, input)?;
    // `q8_matmul_row` loads `float4` activations and `uint4` packed weights.
    for (slot, alignment) in [16, 16, 2, 2, 4].into_iter().enumerate() {
        let span = spans[slot];
        if !span.start().is_multiple_of(alignment) {
            return Err(GpuError::Encode(format!(
                "affine 8-bit binding {slot} needs a {alignment}-byte aligned offset"
            )));
        }
        Range::check(0, required[slot], span.len())?;
    }
    Ok(())
}

/// Validate the activation, packed weights, scales, biases, and output in
/// binding order before encoding an affine 6-bit (`Q6G64`) projection.
pub fn check_q6_buffers(
    rows: usize,
    output: usize,
    input: usize,
    buffers: [&Buffer; 5],
) -> Result<(), GpuError> {
    check_q6_bindings(rows, output, input, buffers.map(|buffer| buffer.span))
}

/// Validate the activation, packed weights, scales, biases, and output in
/// binding order before encoding an affine 8-bit (`Q8G64`) projection.
pub fn check_q8_buffers(
    rows: usize,
    output: usize,
    input: usize,
    buffers: [&Buffer; 5],
) -> Result<(), GpuError> {
    check_q8_bindings(rows, output, input, buffers.map(|buffer| buffer.span))
}

fn q5_row_dispatch(rows: usize, output: usize, input: usize) -> (usize, usize, usize) {
    if input >= 256 && output <= Q68_ROW_SPLIT_MAX_OUT {
        (output, rows, Q68_ROW_SPLIT_THREADS)
    } else {
        (
            output.div_ceil(Q68_ROW_SIMDGROUPS),
            rows,
            Q68_ROW_SPLIT_THREADS,
        )
    }
}

fn q68_row_dispatch(rows: usize, output: usize, input: usize) -> (usize, usize, usize) {
    if input >= 256 && output <= Q68_ROW_SPLIT_MAX_OUT {
        (output, rows, Q68_ROW_SPLIT_THREADS)
    } else {
        (
            output.div_ceil(Q68_ROW_SIMDGROUPS * 2),
            rows,
            Q68_ROW_SPLIT_THREADS,
        )
    }
}

fn q68_skinny_dispatch(rows: usize, output: usize) -> (usize, usize, usize) {
    let groups_y = rows.div_ceil(Q68_ROW_TILE_ROWS);
    if output < Q68_SKINNY_MED_MIN_OUT {
        (output.div_ceil(8), groups_y, Q68_SKINNY_DENSE_THREADS)
    } else {
        (output.div_ceil(16), groups_y, Q68_SKINNY_WIDE_THREADS)
    }
}

const Q5_MMA_BM: usize = 64;
const Q5_MMA_BN: usize = 64;

fn q5_required_bytes(rows: usize, output: usize, input: usize) -> Result<[usize; 5], GpuError> {
    if rows == 0 || output == 0 || input == 0 || !input.is_multiple_of(Q5_GROUP) {
        return Err(GpuError::Encode(
            "invalid affine 5-bit projection dimensions".into(),
        ));
    }
    if u32::try_from(rows).is_err()
        || u32::try_from(output).is_err()
        || u32::try_from(input).is_err()
    {
        return Err(GpuError::Encode(
            "affine 5-bit projection dimension exceeds uint".into(),
        ));
    }
    let groups = input / Q5_GROUP;
    let params = q68_plane_bytes(output, groups, size_of::<u16>(), "affine 5-bit")?;
    Ok([
        q68_plane_bytes(rows, input, size_of::<f32>(), "affine 5-bit")?,
        q68_plane_bytes(output, groups * 10, size_of::<u32>(), "affine 5-bit")?,
        params,
        params,
        q68_plane_bytes(rows, output, size_of::<f32>(), "affine 5-bit")?,
    ])
}

fn check_q5_bindings(
    rows: usize,
    output: usize,
    input: usize,
    spans: [Range; 5],
) -> Result<(), GpuError> {
    let required = q5_required_bytes(rows, output, input)?;
    for (slot, alignment) in [16, 4, 2, 2, 4].into_iter().enumerate() {
        let span = spans[slot];
        if !span.start().is_multiple_of(alignment) {
            return Err(GpuError::Encode(format!(
                "affine 5-bit binding {slot} needs a {alignment}-byte aligned offset"
            )));
        }
        Range::check(0, required[slot], span.len())?;
    }
    Ok(())
}

/// Validate the activation, packed weights, scales, biases, and output in
/// binding order before encoding an affine 5-bit (`Q5G64`) projection.
pub fn check_q5_buffers(
    rows: usize,
    output: usize,
    input: usize,
    buffers: [&Buffer; 5],
) -> Result<(), GpuError> {
    check_q5_bindings(rows, output, input, buffers.map(|buffer| buffer.span))
}

/// Bind and dispatch the simdgroup-reduced `q5_matmul_row` kernel.
pub fn encode_q5_matmul_row(
    encoder: &Encoder<'_>,
    rows: usize,
    output: usize,
    input: usize,
    buffers: [&Buffer; 5],
) -> Result<(), GpuError> {
    check_q5_buffers(rows, output, input, buffers)?;
    for (slot, buffer) in buffers.into_iter().enumerate() {
        encoder.bind(slot, buffer);
    }
    encoder.set_u32x3(5, [rows as u32, output as u32, input as u32]);
    let (groups_x, groups_y, threads) = q5_row_dispatch(rows, output, input);
    encoder.dispatch_threadgroups(Q5_ROW_KERNEL, groups_x, groups_y, threads)
}

/// Bind and dispatch the weight-reusing `q5_matmul_skinny` (`M = 2..=8`) HMMA kernel.
pub fn encode_q5_matmul_skinny(
    encoder: &Encoder<'_>,
    rows: usize,
    output: usize,
    input: usize,
    buffers: [&Buffer; 5],
) -> Result<(), GpuError> {
    check_q5_buffers(rows, output, input, buffers)?;
    for (slot, buffer) in buffers.into_iter().enumerate() {
        encoder.bind(slot, buffer);
    }
    encoder.set_u32x3(5, [rows as u32, output as u32, input as u32]);
    let (groups_x, groups_y, threads) = q68_skinny_dispatch(rows, output);
    encoder.dispatch_threadgroups(Q5_SKINNY_KERNEL, groups_x, groups_y, threads)
}

/// Bind and dispatch the tiled `simdgroup_matrix` `q5_matmul_mma` kernel.
pub fn encode_q5_matmul_mma(
    encoder: &Encoder<'_>,
    rows: usize,
    output: usize,
    input: usize,
    buffers: [&Buffer; 5],
) -> Result<(), GpuError> {
    check_q5_buffers(rows, output, input, buffers)?;
    for (slot, buffer) in buffers.into_iter().enumerate() {
        encoder.bind(slot, buffer);
    }
    encoder.set_u32x4(5, [rows as u32, output as u32, input as u32, 0]);
    let groups_x = output.div_ceil(Q5_MMA_BN);
    let groups_y = rows.div_ceil(Q5_MMA_BM);
    encoder.dispatch_threadgroups(Q5_MMA_KERNEL, groups_x, groups_y, Q68_MMA_THREADS)
}

/// Bind and dispatch the best `Q5G64` projection kernel for `(rows, output, input)`.
///
/// Decode (`rows == 1`) uses `q5_matmul_row`, skinny batches (`2 <= rows <= 8`)
/// use `q5_matmul_skinny`, and larger prefill blocks (`rows > 8`) use `q5_matmul_mma`.
pub fn encode_q5_matmul(
    encoder: &Encoder<'_>,
    rows: usize,
    output: usize,
    input: usize,
    buffers: [&Buffer; 5],
) -> Result<(), GpuError> {
    if rows <= 1 {
        encode_q5_matmul_row(encoder, rows, output, input, buffers)
    } else if rows <= Q68_ROW_TILE_ROWS {
        if encoder.device().supports_q5_skinny() {
            encode_q5_matmul_skinny(encoder, rows, output, input, buffers)
        } else {
            encode_q5_matmul_row(encoder, rows, output, input, buffers)
        }
    } else {
        encode_q5_matmul_mma(encoder, rows, output, input, buffers)
    }
}

/// Bind and dispatch the scalar reference `q6_matmul` kernel on `(output, rows)`.
pub fn encode_q6_matmul_scalar(
    encoder: &Encoder<'_>,
    rows: usize,
    output: usize,
    input: usize,
    buffers: [&Buffer; 5],
) -> Result<(), GpuError> {
    check_q6_buffers(rows, output, input, buffers)?;
    for (slot, buffer) in buffers.into_iter().enumerate() {
        encoder.bind(slot, buffer);
    }
    encoder.set_u32x3(5, [rows as u32, output as u32, input as u32]);
    encoder.dispatch(Q6_SCALAR_KERNEL, output, rows, 1)
}

/// Bind and dispatch the simdgroup-reduced `q6_matmul_row` kernel.
pub fn encode_q6_matmul_row(
    encoder: &Encoder<'_>,
    rows: usize,
    output: usize,
    input: usize,
    buffers: [&Buffer; 5],
) -> Result<(), GpuError> {
    check_q6_buffers(rows, output, input, buffers)?;
    for (slot, buffer) in buffers.into_iter().enumerate() {
        encoder.bind(slot, buffer);
    }
    encoder.set_u32x3(5, [rows as u32, output as u32, input as u32]);
    let (groups_x, groups_y, threads) = q68_row_dispatch(rows, output, input);
    encoder.dispatch_threadgroups(Q6_ROW_KERNEL, groups_x, groups_y, threads)
}

/// Bind and dispatch the weight-reusing `q6_matmul_skinny` (`M = 2..=8`) HMMA kernel.
pub fn encode_q6_matmul_skinny(
    encoder: &Encoder<'_>,
    rows: usize,
    output: usize,
    input: usize,
    buffers: [&Buffer; 5],
) -> Result<(), GpuError> {
    check_q6_buffers(rows, output, input, buffers)?;
    for (slot, buffer) in buffers.into_iter().enumerate() {
        encoder.bind(slot, buffer);
    }
    encoder.set_u32x3(5, [rows as u32, output as u32, input as u32]);
    let (groups_x, groups_y, threads) = q68_skinny_dispatch(rows, output);
    encoder.dispatch_threadgroups(Q6_SKINNY_KERNEL, groups_x, groups_y, threads)
}

/// Bind and dispatch the tiled `simdgroup_matrix` `q6_matmul_mma` kernel.
pub fn encode_q6_matmul_mma(
    encoder: &Encoder<'_>,
    rows: usize,
    output: usize,
    input: usize,
    buffers: [&Buffer; 5],
) -> Result<(), GpuError> {
    check_q6_buffers(rows, output, input, buffers)?;
    for (slot, buffer) in buffers.into_iter().enumerate() {
        encoder.bind(slot, buffer);
    }
    encoder.set_u32x4(5, [rows as u32, output as u32, input as u32, 0]);
    let groups_x = output.div_ceil(Q68_MMA_NR0);
    let groups_y = rows.div_ceil(Q68_MMA_NR1);
    encoder.dispatch_threadgroups(Q6_MMA_KERNEL, groups_x, groups_y, Q68_MMA_THREADS)
}

/// Bind and dispatch the best `Q6G64` projection kernel for `(rows, output, input)`.
///
/// Decode (`rows == 1`) uses `q6_matmul_row`, skinny batches (`2 <= rows <= 8`)
/// use `q6_matmul_skinny`, and larger prefill blocks (`rows > 8`) use `q6_matmul_mma`.
pub fn encode_q6_matmul(
    encoder: &Encoder<'_>,
    rows: usize,
    output: usize,
    input: usize,
    buffers: [&Buffer; 5],
) -> Result<(), GpuError> {
    if rows <= 1 {
        encode_q6_matmul_row(encoder, rows, output, input, buffers)
    } else if rows <= Q68_ROW_TILE_ROWS {
        if encoder.device().supports_q6_skinny() {
            encode_q6_matmul_skinny(encoder, rows, output, input, buffers)
        } else {
            encode_q6_matmul_row(encoder, rows, output, input, buffers)
        }
    } else {
        encode_q6_matmul_mma(encoder, rows, output, input, buffers)
    }
}

/// Bind and dispatch the scalar reference `q8_matmul` kernel on `(output, rows)`.
pub fn encode_q8_matmul_scalar(
    encoder: &Encoder<'_>,
    rows: usize,
    output: usize,
    input: usize,
    buffers: [&Buffer; 5],
) -> Result<(), GpuError> {
    check_q8_buffers(rows, output, input, buffers)?;
    for (slot, buffer) in buffers.into_iter().enumerate() {
        encoder.bind(slot, buffer);
    }
    encoder.set_u32x3(5, [rows as u32, output as u32, input as u32]);
    encoder.dispatch(Q8_SCALAR_KERNEL, output, rows, 1)
}

/// Bind and dispatch the simdgroup-reduced `q8_matmul_row` kernel.
pub fn encode_q8_matmul_row(
    encoder: &Encoder<'_>,
    rows: usize,
    output: usize,
    input: usize,
    buffers: [&Buffer; 5],
) -> Result<(), GpuError> {
    check_q8_buffers(rows, output, input, buffers)?;
    for (slot, buffer) in buffers.into_iter().enumerate() {
        encoder.bind(slot, buffer);
    }
    encoder.set_u32x3(5, [rows as u32, output as u32, input as u32]);
    let (groups_x, groups_y, threads) = q68_row_dispatch(rows, output, input);
    encoder.dispatch_threadgroups(Q8_ROW_KERNEL, groups_x, groups_y, threads)
}

/// Bind and dispatch the weight-reusing `q8_matmul_skinny` (`M = 2..=8`) HMMA kernel.
pub fn encode_q8_matmul_skinny(
    encoder: &Encoder<'_>,
    rows: usize,
    output: usize,
    input: usize,
    buffers: [&Buffer; 5],
) -> Result<(), GpuError> {
    check_q8_buffers(rows, output, input, buffers)?;
    for (slot, buffer) in buffers.into_iter().enumerate() {
        encoder.bind(slot, buffer);
    }
    encoder.set_u32x3(5, [rows as u32, output as u32, input as u32]);
    let (groups_x, groups_y, threads) = q68_skinny_dispatch(rows, output);
    encoder.dispatch_threadgroups(Q8_SKINNY_KERNEL, groups_x, groups_y, threads)
}

/// Bind and dispatch the tiled `simdgroup_matrix` `q8_matmul_mma` kernel.
pub fn encode_q8_matmul_mma(
    encoder: &Encoder<'_>,
    rows: usize,
    output: usize,
    input: usize,
    buffers: [&Buffer; 5],
) -> Result<(), GpuError> {
    check_q8_buffers(rows, output, input, buffers)?;
    for (slot, buffer) in buffers.into_iter().enumerate() {
        encoder.bind(slot, buffer);
    }
    encoder.set_u32x4(5, [rows as u32, output as u32, input as u32, 0]);
    let groups_x = output.div_ceil(Q68_MMA_NR0);
    let groups_y = rows.div_ceil(Q68_MMA_NR1);
    encoder.dispatch_threadgroups(Q8_MMA_KERNEL, groups_x, groups_y, Q68_MMA_THREADS)
}

/// Bind and dispatch the best `Q8G64` projection kernel for `(rows, output, input)`.
///
/// Decode (`rows == 1`) uses `q8_matmul_row`, skinny batches (`2 <= rows <= 8`)
/// use `q8_matmul_skinny`, and larger prefill blocks (`rows > 8`) use `q8_matmul_mma`.
pub fn encode_q8_matmul(
    encoder: &Encoder<'_>,
    rows: usize,
    output: usize,
    input: usize,
    buffers: [&Buffer; 5],
) -> Result<(), GpuError> {
    if rows <= 1 {
        encode_q8_matmul_row(encoder, rows, output, input, buffers)
    } else if rows <= Q68_ROW_TILE_ROWS {
        if encoder.device().supports_q8_skinny() {
            encode_q8_matmul_skinny(encoder, rows, output, input, buffers)
        } else {
            encode_q8_matmul_row(encoder, rows, output, input, buffers)
        }
    } else {
        encode_q8_matmul_mma(encoder, rows, output, input, buffers)
    }
}

/// Borrowed buffers and output width for one leg of a multi-projection
/// `Q8G64` matmul sharing a common input activation tensor.
#[derive(Clone, Copy)]
pub struct Q8Projection<'a> {
    pub out_features: usize,
    pub packed: &'a Buffer,
    pub scales: &'a Buffer,
    pub biases: &'a Buffer,
    pub out: &'a Buffer,
}

metal_params! {
    /// Mirrors `struct Q8MultiProj2Params` in `crates/metal/kernels/nn_linear_q6_q8.metal`.
    struct Q8MultiProj2Params {
        rows: u32,
        in_features: u32,
        out0: u32,
        out1: u32,
        g0: u32,
        g1: u32,
        pad0: u32,
        pad1: u32,
    }
}

metal_params! {
    /// Mirrors `struct Q8MultiProj3Params` in `crates/metal/kernels/nn_linear_q6_q8.metal`.
    struct Q8MultiProj3Params {
        rows: u32,
        in_features: u32,
        out0: u32,
        out1: u32,
        out2: u32,
        g0: u32,
        g1: u32,
        g2: u32,
    }
}

metal_params! {
    /// Mirrors `struct Q8MultiProj4Params` in `crates/metal/kernels/nn_linear_q6_q8.metal`.
    struct Q8MultiProj4Params {
        rows: u32,
        in_features: u32,
        out0: u32,
        out1: u32,
        out2: u32,
        out3: u32,
        g0: u32,
        g1: u32,
        g2: u32,
        g3: u32,
        pad0: u32,
        pad1: u32,
    }
}

const _: () = {
    assert!(std::mem::size_of::<Q8MultiProj2Params>() == 32);
    assert!(std::mem::size_of::<Q8MultiProj3Params>() == 32);
    assert!(std::mem::size_of::<Q8MultiProj4Params>() == 48);
};

fn q8_multi_row_groups<const N: usize>(
    rows: usize,
    in_features: usize,
    x: &Buffer,
    projs: &[Q8Projection<'_>; N],
) -> Result<([u32; N], usize), GpuError> {
    let mut total_out = 0usize;
    for proj in projs {
        check_q8_buffers(
            rows,
            proj.out_features,
            in_features,
            [x, proj.packed, proj.scales, proj.biases, proj.out],
        )?;
        total_out = total_out.checked_add(proj.out_features).ok_or_else(|| {
            GpuError::Encode("affine 8-bit multi-projection output overflow".into())
        })?;
    }
    let mut groups = [0u32; N];
    let mut total_groups = 0usize;
    for (idx, proj) in projs.iter().enumerate() {
        let gx = if in_features >= 256
            && (total_out <= Q68_ROW_SPLIT_MAX_OUT || proj.out_features == 1)
        {
            proj.out_features
        } else {
            proj.out_features.div_ceil(Q68_ROW_SIMDGROUPS * 2)
        };
        let gx_u32 = u32::try_from(gx).map_err(|_| {
            GpuError::Encode("affine 8-bit multi-projection group count exceeds uint".into())
        })?;
        groups[idx] = gx_u32;
        total_groups = total_groups.checked_add(gx).ok_or_else(|| {
            GpuError::Encode("affine 8-bit multi-projection grid overflow".into())
        })?;
    }
    if u32::try_from(total_groups).is_err() {
        return Err(GpuError::Encode(
            "affine 8-bit multi-projection total groups exceed uint".into(),
        ));
    }
    Ok((groups, total_groups))
}

fn q8_multi_skinny_groups<const N: usize>(
    rows: usize,
    in_features: usize,
    x: &Buffer,
    projs: &[Q8Projection<'_>; N],
) -> Result<([u32; N], usize, usize, usize), GpuError> {
    let mut total_out = 0usize;
    for proj in projs {
        check_q8_buffers(
            rows,
            proj.out_features,
            in_features,
            [x, proj.packed, proj.scales, proj.biases, proj.out],
        )?;
        total_out = total_out.checked_add(proj.out_features).ok_or_else(|| {
            GpuError::Encode("affine 8-bit multi-projection output overflow".into())
        })?;
    }
    let (cols_per_tg, threads) = if total_out < Q68_SKINNY_MED_MIN_OUT {
        (8usize, Q68_SKINNY_DENSE_THREADS)
    } else {
        (16usize, Q68_SKINNY_WIDE_THREADS)
    };
    let mut groups = [0u32; N];
    let mut total_groups = 0usize;
    for (idx, proj) in projs.iter().enumerate() {
        let gx = proj.out_features.div_ceil(cols_per_tg);
        let gx_u32 = u32::try_from(gx).map_err(|_| {
            GpuError::Encode("affine 8-bit skinny multi-projection group count exceeds uint".into())
        })?;
        groups[idx] = gx_u32;
        total_groups = total_groups.checked_add(gx).ok_or_else(|| {
            GpuError::Encode("affine 8-bit skinny multi-projection grid overflow".into())
        })?;
    }
    if u32::try_from(total_groups).is_err() {
        return Err(GpuError::Encode(
            "affine 8-bit skinny multi-projection total groups exceed uint".into(),
        ));
    }
    let groups_y = rows.div_ceil(Q68_ROW_TILE_ROWS);
    Ok((groups, total_groups, groups_y, threads))
}

fn bind_q8_multi_projs<const N: usize>(
    encoder: &Encoder<'_>,
    x: &Buffer,
    projs: &[Q8Projection<'_>; N],
) {
    encoder.bind(0, x);
    for (idx, proj) in projs.iter().enumerate() {
        let base = 1 + idx * 4;
        encoder.bind(base, proj.packed);
        encoder.bind(base + 1, proj.scales);
        encoder.bind(base + 2, proj.biases);
        encoder.bind(base + 3, proj.out);
    }
}

/// Bind and dispatch the fused 2-output `q8_matmul_row_pair` kernel sharing `x`.
pub fn encode_q8_matmul_row_pair(
    encoder: &Encoder<'_>,
    rows: usize,
    in_features: usize,
    x: &Buffer,
    projs: [Q8Projection<'_>; 2],
) -> Result<(), GpuError> {
    let (groups, total_groups) = q8_multi_row_groups(rows, in_features, x, &projs)?;
    bind_q8_multi_projs(encoder, x, &projs);
    let params = Q8MultiProj2Params {
        rows: rows as u32,
        in_features: in_features as u32,
        out0: projs[0].out_features as u32,
        out1: projs[1].out_features as u32,
        g0: groups[0],
        g1: groups[1],
        pad0: 0,
        pad1: 0,
    };
    encoder.set_bytes(9, params.as_bytes());
    encoder.dispatch_threadgroups(
        Q8_ROW_PAIR_KERNEL,
        total_groups,
        rows,
        Q68_ROW_SPLIT_THREADS,
    )
}

/// Bind and dispatch the fused 3-output `q8_matmul_row_triple` kernel sharing `x`.
pub fn encode_q8_matmul_row_triple(
    encoder: &Encoder<'_>,
    rows: usize,
    in_features: usize,
    x: &Buffer,
    projs: [Q8Projection<'_>; 3],
) -> Result<(), GpuError> {
    let (groups, total_groups) = q8_multi_row_groups(rows, in_features, x, &projs)?;
    bind_q8_multi_projs(encoder, x, &projs);
    let params = Q8MultiProj3Params {
        rows: rows as u32,
        in_features: in_features as u32,
        out0: projs[0].out_features as u32,
        out1: projs[1].out_features as u32,
        out2: projs[2].out_features as u32,
        g0: groups[0],
        g1: groups[1],
        g2: groups[2],
    };
    encoder.set_bytes(13, params.as_bytes());
    encoder.dispatch_threadgroups(
        Q8_ROW_TRIPLE_KERNEL,
        total_groups,
        rows,
        Q68_ROW_SPLIT_THREADS,
    )
}

/// Bind and dispatch the fused 4-output `q8_matmul_row_quad` kernel sharing `x`.
pub fn encode_q8_matmul_row_quad(
    encoder: &Encoder<'_>,
    rows: usize,
    in_features: usize,
    x: &Buffer,
    projs: [Q8Projection<'_>; 4],
) -> Result<(), GpuError> {
    let (groups, total_groups) = q8_multi_row_groups(rows, in_features, x, &projs)?;
    bind_q8_multi_projs(encoder, x, &projs);
    let params = Q8MultiProj4Params {
        rows: rows as u32,
        in_features: in_features as u32,
        out0: projs[0].out_features as u32,
        out1: projs[1].out_features as u32,
        out2: projs[2].out_features as u32,
        out3: projs[3].out_features as u32,
        g0: groups[0],
        g1: groups[1],
        g2: groups[2],
        g3: groups[3],
        pad0: 0,
        pad1: 0,
    };
    encoder.set_bytes(17, params.as_bytes());
    encoder.dispatch_threadgroups(
        Q8_ROW_QUAD_KERNEL,
        total_groups,
        rows,
        Q68_ROW_SPLIT_THREADS,
    )
}

/// Bind and dispatch the fused 2-output `q8_matmul_skinny_pair` (`M = 2..=8`) HMMA kernel.
pub fn encode_q8_matmul_skinny_pair(
    encoder: &Encoder<'_>,
    rows: usize,
    in_features: usize,
    x: &Buffer,
    projs: [Q8Projection<'_>; 2],
) -> Result<(), GpuError> {
    let (groups, total_groups, groups_y, threads) =
        q8_multi_skinny_groups(rows, in_features, x, &projs)?;
    bind_q8_multi_projs(encoder, x, &projs);
    let params = Q8MultiProj2Params {
        rows: rows as u32,
        in_features: in_features as u32,
        out0: projs[0].out_features as u32,
        out1: projs[1].out_features as u32,
        g0: groups[0],
        g1: groups[1],
        pad0: 0,
        pad1: 0,
    };
    encoder.set_bytes(9, params.as_bytes());
    encoder.dispatch_threadgroups(Q8_SKINNY_PAIR_KERNEL, total_groups, groups_y, threads)
}

/// Bind and dispatch the fused 3-output `q8_matmul_skinny_triple` (`M = 2..=8`) HMMA kernel.
pub fn encode_q8_matmul_skinny_triple(
    encoder: &Encoder<'_>,
    rows: usize,
    in_features: usize,
    x: &Buffer,
    projs: [Q8Projection<'_>; 3],
) -> Result<(), GpuError> {
    let (groups, total_groups, groups_y, threads) =
        q8_multi_skinny_groups(rows, in_features, x, &projs)?;
    bind_q8_multi_projs(encoder, x, &projs);
    let params = Q8MultiProj3Params {
        rows: rows as u32,
        in_features: in_features as u32,
        out0: projs[0].out_features as u32,
        out1: projs[1].out_features as u32,
        out2: projs[2].out_features as u32,
        g0: groups[0],
        g1: groups[1],
        g2: groups[2],
    };
    encoder.set_bytes(13, params.as_bytes());
    encoder.dispatch_threadgroups(Q8_SKINNY_TRIPLE_KERNEL, total_groups, groups_y, threads)
}

/// Bind and dispatch the fused 4-output `q8_matmul_skinny_quad` (`M = 2..=8`) HMMA kernel.
pub fn encode_q8_matmul_skinny_quad(
    encoder: &Encoder<'_>,
    rows: usize,
    in_features: usize,
    x: &Buffer,
    projs: [Q8Projection<'_>; 4],
) -> Result<(), GpuError> {
    let (groups, total_groups, groups_y, threads) =
        q8_multi_skinny_groups(rows, in_features, x, &projs)?;
    bind_q8_multi_projs(encoder, x, &projs);
    let params = Q8MultiProj4Params {
        rows: rows as u32,
        in_features: in_features as u32,
        out0: projs[0].out_features as u32,
        out1: projs[1].out_features as u32,
        out2: projs[2].out_features as u32,
        out3: projs[3].out_features as u32,
        g0: groups[0],
        g1: groups[1],
        g2: groups[2],
        g3: groups[3],
        pad0: 0,
        pad1: 0,
    };
    encoder.set_bytes(17, params.as_bytes());
    encoder.dispatch_threadgroups(Q8_SKINNY_QUAD_KERNEL, total_groups, groups_y, threads)
}

/// Dispatch the optimal 2-projection fused `Q8G64` decode/skinny kernel for `rows <= 8`.
pub fn encode_q8_matmul_pair(
    encoder: &Encoder<'_>,
    rows: usize,
    in_features: usize,
    x: &Buffer,
    projs: [Q8Projection<'_>; 2],
) -> Result<(), GpuError> {
    if rows <= 1 || !encoder.supports_q8_skinny_multi_proj() {
        encode_q8_matmul_row_pair(encoder, rows, in_features, x, projs)
    } else if rows <= Q68_ROW_TILE_ROWS {
        encode_q8_matmul_skinny_pair(encoder, rows, in_features, x, projs)
    } else {
        Err(GpuError::Encode(format!(
            "encode_q8_matmul_pair expects rows <= {Q68_ROW_TILE_ROWS}, got {rows}"
        )))
    }
}

/// Dispatch the optimal 3-projection fused `Q8G64` decode/skinny kernel for `rows <= 8`.
pub fn encode_q8_matmul_triple(
    encoder: &Encoder<'_>,
    rows: usize,
    in_features: usize,
    x: &Buffer,
    projs: [Q8Projection<'_>; 3],
) -> Result<(), GpuError> {
    if rows <= 1 || !encoder.supports_q8_skinny_multi_proj() {
        encode_q8_matmul_row_triple(encoder, rows, in_features, x, projs)
    } else if rows <= Q68_ROW_TILE_ROWS {
        encode_q8_matmul_skinny_triple(encoder, rows, in_features, x, projs)
    } else {
        Err(GpuError::Encode(format!(
            "encode_q8_matmul_triple expects rows <= {Q68_ROW_TILE_ROWS}, got {rows}"
        )))
    }
}

/// Dispatch the optimal 4-projection fused `Q8G64` decode/skinny kernel for `rows <= 8`.
pub fn encode_q8_matmul_quad(
    encoder: &Encoder<'_>,
    rows: usize,
    in_features: usize,
    x: &Buffer,
    projs: [Q8Projection<'_>; 4],
) -> Result<(), GpuError> {
    if rows <= 1 || !encoder.supports_q8_skinny_multi_proj() {
        encode_q8_matmul_row_quad(encoder, rows, in_features, x, projs)
    } else if rows <= Q68_ROW_TILE_ROWS {
        encode_q8_matmul_skinny_quad(encoder, rows, in_features, x, projs)
    } else {
        Err(GpuError::Encode(format!(
            "encode_q8_matmul_quad expects rows <= {Q68_ROW_TILE_ROWS}, got {rows}"
        )))
    }
}

fn check_embed_affine_bindings(
    rows: usize,
    vocab: usize,
    hidden: usize,
    group_packed_bytes: usize,
    label: &str,
    spans: [Range; 5],
) -> Result<usize, GpuError> {
    if rows == 0 || vocab == 0 || hidden == 0 || !hidden.is_multiple_of(64) {
        return Err(GpuError::Encode(format!(
            "invalid {label} embedding dimensions"
        )));
    }
    let grid = rows
        .checked_mul(hidden)
        .filter(|&n| {
            u32::try_from(n).is_ok() && u32::try_from(rows).is_ok() && u32::try_from(hidden).is_ok()
        })
        .ok_or_else(|| GpuError::Encode(format!("{label} embedding grid exceeds uint")))?;
    let groups = hidden / 64;
    let params = q68_plane_bytes(vocab, groups, size_of::<u16>(), label)?;
    let required = [
        q68_plane_bytes(vocab, groups, group_packed_bytes, label)?,
        params,
        params,
        q68_plane_bytes(rows, 1, size_of::<u32>(), label)?,
        q68_plane_bytes(rows, hidden, size_of::<f32>(), label)?,
    ];
    for (slot, alignment) in [4, 2, 2, 4, 4].into_iter().enumerate() {
        let span = spans[slot];
        if !span.start().is_multiple_of(alignment) {
            return Err(GpuError::Encode(format!(
                "{label} embedding binding {slot} needs a {alignment}-byte aligned offset"
            )));
        }
        Range::check(0, required[slot], span.len())?;
    }
    Ok(grid)
}

/// Bind and dispatch `embed_q4` with full shape, alignment, and span checks.
#[allow(clippy::too_many_arguments)]
pub fn encode_embed_gather_q4(
    encoder: &Encoder<'_>,
    rows: usize,
    vocab: usize,
    hidden: usize,
    packed: &Buffer,
    scales: &Buffer,
    biases: &Buffer,
    tokens: &Buffer,
    out: &Buffer,
) -> Result<(), GpuError> {
    let grid = check_embed_affine_bindings(
        rows,
        vocab,
        hidden,
        32,
        "affine 4-bit",
        [packed.span, scales.span, biases.span, tokens.span, out.span],
    )?;
    encoder.bind(0, packed);
    encoder.bind(1, scales);
    encoder.bind(2, biases);
    encoder.bind(3, tokens);
    encoder.bind(4, out);
    encoder.set_u32x3(5, [rows as u32, hidden as u32, (hidden / 64) as u32]);
    encoder.dispatch(EMBED_GATHER_Q4_KERNEL, grid, 1, 1)
}

/// Bind and dispatch `embed_gather_q5` with full shape, alignment, and span checks.
#[allow(clippy::too_many_arguments)]
pub fn encode_embed_gather_q5(
    encoder: &Encoder<'_>,
    rows: usize,
    vocab: usize,
    hidden: usize,
    packed: &Buffer,
    scales: &Buffer,
    biases: &Buffer,
    tokens: &Buffer,
    out: &Buffer,
) -> Result<(), GpuError> {
    let grid = check_embed_affine_bindings(
        rows,
        vocab,
        hidden,
        40,
        "affine 5-bit",
        [packed.span, scales.span, biases.span, tokens.span, out.span],
    )?;
    encoder.bind(0, packed);
    encoder.bind(1, scales);
    encoder.bind(2, biases);
    encoder.bind(3, tokens);
    encoder.bind(4, out);
    encoder.set_u32x3(5, [rows as u32, hidden as u32, (hidden / 64) as u32]);
    encoder.dispatch(EMBED_GATHER_Q5_KERNEL, grid, 1, 1)
}

/// Bind and dispatch `embed_gather_q6` with full shape, alignment, and span checks.
#[allow(clippy::too_many_arguments)]
pub fn encode_embed_gather_q6(
    encoder: &Encoder<'_>,
    rows: usize,
    vocab: usize,
    hidden: usize,
    packed: &Buffer,
    scales: &Buffer,
    biases: &Buffer,
    tokens: &Buffer,
    out: &Buffer,
) -> Result<(), GpuError> {
    let grid = check_embed_affine_bindings(
        rows,
        vocab,
        hidden,
        48,
        "affine 6-bit",
        [packed.span, scales.span, biases.span, tokens.span, out.span],
    )?;
    encoder.bind(0, packed);
    encoder.bind(1, scales);
    encoder.bind(2, biases);
    encoder.bind(3, tokens);
    encoder.bind(4, out);
    encoder.set_u32x3(5, [rows as u32, hidden as u32, (hidden / 64) as u32]);
    encoder.dispatch(EMBED_GATHER_Q6_KERNEL, grid, 1, 1)
}

/// Bind and dispatch `embed_gather_q8` with full shape, alignment, and span checks.
#[allow(clippy::too_many_arguments)]
pub fn encode_embed_gather_q8(
    encoder: &Encoder<'_>,
    rows: usize,
    vocab: usize,
    hidden: usize,
    packed: &Buffer,
    scales: &Buffer,
    biases: &Buffer,
    tokens: &Buffer,
    out: &Buffer,
) -> Result<(), GpuError> {
    let grid = check_embed_affine_bindings(
        rows,
        vocab,
        hidden,
        64,
        "affine 8-bit",
        [packed.span, scales.span, biases.span, tokens.span, out.span],
    )?;
    encoder.bind(0, packed);
    encoder.bind(1, scales);
    encoder.bind(2, biases);
    encoder.bind(3, tokens);
    encoder.bind(4, out);
    encoder.set_u32x3(5, [rows as u32, hidden as u32, (hidden / 64) as u32]);
    encoder.dispatch(EMBED_GATHER_Q8_KERNEL, grid, 1, 1)
}

fn check_embed_bf16_bindings(
    rows: usize,
    vocab: usize,
    hidden: usize,
    spans: [Range; 3],
) -> Result<usize, GpuError> {
    if rows == 0 || vocab == 0 || hidden == 0 {
        return Err(GpuError::Encode("invalid BF16 embedding dimensions".into()));
    }
    let grid = rows
        .checked_mul(hidden)
        .filter(|&n| {
            u32::try_from(n).is_ok() && u32::try_from(rows).is_ok() && u32::try_from(hidden).is_ok()
        })
        .ok_or_else(|| GpuError::Encode("BF16 embedding grid exceeds uint".into()))?;
    let required = [
        q68_plane_bytes(vocab, hidden, size_of::<u16>(), "BF16 embedding")?,
        q68_plane_bytes(rows, 1, size_of::<u32>(), "BF16 embedding")?,
        q68_plane_bytes(rows, hidden, size_of::<f32>(), "BF16 embedding")?,
    ];
    for (slot, alignment) in [2, 4, 4].into_iter().enumerate() {
        let span = spans[slot];
        if !span.start().is_multiple_of(alignment) {
            return Err(GpuError::Encode(format!(
                "BF16 embedding binding {slot} needs a {alignment}-byte aligned offset"
            )));
        }
        Range::check(0, required[slot], span.len())?;
    }
    Ok(grid)
}

/// Bind and dispatch `embed_gather_bf16` with full shape, alignment, and span checks.
pub fn encode_embed_gather_bf16(
    encoder: &Encoder<'_>,
    rows: usize,
    vocab: usize,
    hidden: usize,
    table: &Buffer,
    tokens: &Buffer,
    out: &Buffer,
) -> Result<(), GpuError> {
    let grid = check_embed_bf16_bindings(rows, vocab, hidden, [table.span, tokens.span, out.span])?;
    encoder.bind(0, table);
    encoder.bind(1, tokens);
    encoder.bind(2, out);
    encoder.set_u32x2(3, [rows as u32, hidden as u32]);
    encoder.dispatch(EMBED_GATHER_BF16_KERNEL, grid, 1, 1)
}

pub const EMBED_GATHER_COPY_HIDDEN_Q8_R1_F32_KERNEL: &str = "embed_gather_copy_hidden_q8_r1_f32";
pub const EMBED_GATHER_COPY_HIDDEN_Q6_R1_F32_KERNEL: &str = "embed_gather_copy_hidden_q6_r1_f32";
pub const EMBED_GATHER_COPY_HIDDEN_Q5_R1_F32_KERNEL: &str = "embed_gather_copy_hidden_q5_r1_f32";
pub const EMBED_GATHER_COPY_HIDDEN_Q4_R1_F32_KERNEL: &str = "embed_gather_copy_hidden_q4_r1_f32";
pub const EMBED_GATHER_COPY_HIDDEN_BF16_R1_F32_KERNEL: &str =
    "embed_gather_copy_hidden_bf16_r1_f32";
pub const EMBED_GATHER_COPY_HIDDEN_F32_R1_F32_KERNEL: &str = "embed_gather_copy_hidden_f32_r1_f32";

/// All single-CB MTP GPU bridge kernels (`nn_core.metal`).
pub const EMBED_GATHER_COPY_HIDDEN_KERNELS: &[&str] = &[
    EMBED_GATHER_COPY_HIDDEN_Q8_R1_F32_KERNEL,
    EMBED_GATHER_COPY_HIDDEN_Q6_R1_F32_KERNEL,
    EMBED_GATHER_COPY_HIDDEN_Q5_R1_F32_KERNEL,
    EMBED_GATHER_COPY_HIDDEN_Q4_R1_F32_KERNEL,
    EMBED_GATHER_COPY_HIDDEN_BF16_R1_F32_KERNEL,
    EMBED_GATHER_COPY_HIDDEN_F32_R1_F32_KERNEL,
];

metal_params! {
    /// Mirrors `struct EmbedGatherCopyHiddenParams` in `crates/metal/kernels/nn_core.metal`.
    #[derive(Debug)]
    pub struct EmbedGatherCopyHiddenParams {
        pub vocab_size: u32,
        pub hidden_size: u32,
        pub groups_per_row: u32,
        pub src_tok_idx: u32,
        pub src_h_row: u32,
        pub dst_h_row: u32,
        pub draft_step_idx: u32,
        pub write_draft_tok: u32,
    }
}

/// Fused GPU draft-step bridge (`embed_gather_copy_hidden_*_r1_f32`): reads `tok =
/// sampled_tok_buf[src_tok_idx]`, gathers row `tok` of `weight` into `emb_out [1, hidden_size]`,
/// copies `h_src[src_h_row, ..] -> h_dst[dst_h_row, ..]`, and optionally records `tok` into
/// `draft_tokens_out[step_idx]`.
#[allow(clippy::too_many_arguments)]
pub fn encode_embed_gather_copy_hidden_r1(
    encoder: &Encoder<'_>,
    vocab_size: usize,
    hidden_size: usize,
    weight: EmbedWeight<'_>,
    sampled_tok_buf: &Buffer,
    src_tok_idx: usize,
    emb_out: &Buffer,
    h_src: &Buffer,
    src_h_row: usize,
    h_dst: &Buffer,
    dst_h_row: usize,
    draft_tokens_out: Option<(&Buffer, usize)>,
) -> Result<&'static str, GpuError> {
    if vocab_size == 0 || hidden_size == 0 {
        return Err(GpuError::Encode(
            "encode_embed_gather_copy_hidden_r1 requires non-zero vocab_size and hidden_size"
                .into(),
        ));
    }
    let f32b = size_of::<f32>();
    let u32b = size_of::<u32>();
    Range::check(0, (src_tok_idx + 1) * u32b, sampled_tok_buf.span.len())?;
    Range::check(0, hidden_size * f32b, emb_out.span.len())?;
    Range::check(0, (src_h_row + 1) * hidden_size * f32b, h_src.span.len())?;
    Range::check(0, (dst_h_row + 1) * hidden_size * f32b, h_dst.span.len())?;
    let (draft_buf, draft_step_idx, write_draft_tok) = match draft_tokens_out {
        Some((buf, step_idx)) => {
            Range::check(0, (step_idx + 1) * u32b, buf.span.len())?;
            (buf, step_idx, 1u32)
        }
        None => (encoder.device().zero_u32_buffer(), 0usize, 0u32),
    };

    let groups_per_row = match weight {
        EmbedWeight::Q4G64 { .. }
        | EmbedWeight::Q5G64 { .. }
        | EmbedWeight::Q6G64 { .. }
        | EmbedWeight::Q8G64 { .. } => {
            if !hidden_size.is_multiple_of(64) {
                return Err(GpuError::Encode(format!(
                    "quantized embed_gather_copy_hidden_r1 requires hidden_size ({hidden_size}) % 64 == 0"
                )));
            }
            hidden_size / 64
        }
        EmbedWeight::Bf16 { .. } | EmbedWeight::F32 { .. } => 0,
    };

    let params = EmbedGatherCopyHiddenParams {
        vocab_size: vocab_size as u32,
        hidden_size: hidden_size as u32,
        groups_per_row: groups_per_row as u32,
        src_tok_idx: src_tok_idx as u32,
        src_h_row: src_h_row as u32,
        dst_h_row: dst_h_row as u32,
        draft_step_idx: draft_step_idx as u32,
        write_draft_tok,
    };

    let groups = hidden_size.div_ceil(256);
    let kernel = match weight {
        EmbedWeight::Q8G64 {
            packed,
            scales,
            biases,
        } => {
            Range::check(0, vocab_size * hidden_size, packed.span.len())?;
            Range::check(
                0,
                vocab_size * groups_per_row * size_of::<u16>(),
                scales.span.len(),
            )?;
            Range::check(
                0,
                vocab_size * groups_per_row * size_of::<u16>(),
                biases.span.len(),
            )?;
            encoder.bind(0, packed);
            encoder.bind(1, scales);
            encoder.bind(2, biases);
            encoder.bind(3, sampled_tok_buf);
            encoder.bind(4, emb_out);
            encoder.bind(5, h_src);
            encoder.bind(6, h_dst);
            encoder.bind(7, draft_buf);
            encoder.set_bytes(8, params.as_bytes());
            EMBED_GATHER_COPY_HIDDEN_Q8_R1_F32_KERNEL
        }
        EmbedWeight::Q6G64 {
            packed,
            scales,
            biases,
        } => {
            Range::check(0, vocab_size * groups_per_row * 48, packed.span.len())?;
            Range::check(
                0,
                vocab_size * groups_per_row * size_of::<u16>(),
                scales.span.len(),
            )?;
            Range::check(
                0,
                vocab_size * groups_per_row * size_of::<u16>(),
                biases.span.len(),
            )?;
            encoder.bind(0, packed);
            encoder.bind(1, scales);
            encoder.bind(2, biases);
            encoder.bind(3, sampled_tok_buf);
            encoder.bind(4, emb_out);
            encoder.bind(5, h_src);
            encoder.bind(6, h_dst);
            encoder.bind(7, draft_buf);
            encoder.set_bytes(8, params.as_bytes());
            EMBED_GATHER_COPY_HIDDEN_Q6_R1_F32_KERNEL
        }
        EmbedWeight::Q5G64 {
            packed,
            scales,
            biases,
        } => {
            Range::check(0, vocab_size * groups_per_row * 40, packed.span.len())?;
            Range::check(
                0,
                vocab_size * groups_per_row * size_of::<u16>(),
                scales.span.len(),
            )?;
            Range::check(
                0,
                vocab_size * groups_per_row * size_of::<u16>(),
                biases.span.len(),
            )?;
            encoder.bind(0, packed);
            encoder.bind(1, scales);
            encoder.bind(2, biases);
            encoder.bind(3, sampled_tok_buf);
            encoder.bind(4, emb_out);
            encoder.bind(5, h_src);
            encoder.bind(6, h_dst);
            encoder.bind(7, draft_buf);
            encoder.set_bytes(8, params.as_bytes());
            EMBED_GATHER_COPY_HIDDEN_Q5_R1_F32_KERNEL
        }
        EmbedWeight::Q4G64 {
            packed,
            scales,
            biases,
        } => {
            Range::check(0, vocab_size * (hidden_size / 2), packed.span.len())?;
            Range::check(
                0,
                vocab_size * groups_per_row * size_of::<u16>(),
                scales.span.len(),
            )?;
            Range::check(
                0,
                vocab_size * groups_per_row * size_of::<u16>(),
                biases.span.len(),
            )?;
            encoder.bind(0, packed);
            encoder.bind(1, scales);
            encoder.bind(2, biases);
            encoder.bind(3, sampled_tok_buf);
            encoder.bind(4, emb_out);
            encoder.bind(5, h_src);
            encoder.bind(6, h_dst);
            encoder.bind(7, draft_buf);
            encoder.set_bytes(8, params.as_bytes());
            EMBED_GATHER_COPY_HIDDEN_Q4_R1_F32_KERNEL
        }
        EmbedWeight::Bf16 { table } => {
            Range::check(
                0,
                vocab_size * hidden_size * size_of::<u16>(),
                table.span.len(),
            )?;
            encoder.bind(0, table);
            encoder.bind(1, sampled_tok_buf);
            encoder.bind(2, emb_out);
            encoder.bind(3, h_src);
            encoder.bind(4, h_dst);
            encoder.bind(5, draft_buf);
            encoder.set_bytes(6, params.as_bytes());
            EMBED_GATHER_COPY_HIDDEN_BF16_R1_F32_KERNEL
        }
        EmbedWeight::F32 { table } => {
            Range::check(0, vocab_size * hidden_size * f32b, table.span.len())?;
            encoder.bind(0, table);
            encoder.bind(1, sampled_tok_buf);
            encoder.bind(2, emb_out);
            encoder.bind(3, h_src);
            encoder.bind(4, h_dst);
            encoder.bind(5, draft_buf);
            encoder.set_bytes(6, params.as_bytes());
            EMBED_GATHER_COPY_HIDDEN_F32_R1_F32_KERNEL
        }
    };
    encoder.dispatch_threadgroups(kernel, groups, 1, 256)?;
    Ok(kernel)
}

// ---------------------------------------------------------------------------
// The narrow-column multi-row affine 4-bit matmul
// ---------------------------------------------------------------------------

/// The kernel that folds a few activation rows against one narrow weight.
pub const Q4_NARROW_KERNEL: &str = "q4_matmul_narrow";

/// The activation rows one [`Q4_NARROW_KERNEL`] threadgroup folds.
///
/// The threadgroup folds the block as two halves of four rows, so one lane
/// still carries four named accumulators while the threadgroup carries
/// eight rows' worth of chains. The host and the kernel carry the same
/// number, so the two cannot drift apart without this constant moving in
/// both.
pub const Q4_NARROW_ROWS: usize = 8;

/// The threads one [`Q4_NARROW_KERNEL`] threadgroup holds.
///
/// Two simdgroup pairs: the first folds the block's first four rows, the
/// second the last four, against one staged tile.
pub const Q4_NARROW_THREADS: usize = 128;

/// The widest output width one [`Q4_NARROW_KERNEL`] threadgroup serves.
pub const Q4_NARROW_COLS: usize = 64;

/// Whether the narrow multi-row kernel serves one shape.
///
/// A block of several activation rows against an output width one threadgroup
/// covers: the threadgroup then stages its rows' inputs once and folds every
/// output column against the staged copy. One row keeps the scalar kernel,
/// which needs no staging and no barriers.
pub fn q4_narrow_serves(rows: usize, output: usize, input: usize) -> bool {
    rows > 1 && output > 0 && output <= Q4_NARROW_COLS && input.is_multiple_of(Q4_GROUP)
}

/// Bind and dispatch the narrow multi-row affine 4-bit matmul.
///
/// The grid is (output columns, blocks of [`Q4_NARROW_ROWS`] activation rows)
/// and a threadgroup is [`Q4_NARROW_COLS`] lanes wide. Every output element
/// is the scalar kernel's own fold, bit for bit: the staged activations are
/// copies and the fold is the same expression in the same order.
///
/// # Errors
///
/// Returns an error if the dimensions or bindings are invalid or dispatch
/// fails.
pub fn encode_q4_matmul_narrow(
    encoder: &Encoder<'_>,
    rows: usize,
    output: usize,
    input: usize,
    buffers: [&Buffer; 5],
) -> Result<(), GpuError> {
    check_q4_buffers(rows, output, input, buffers)?;
    for (slot, buffer) in buffers.into_iter().enumerate() {
        encoder.bind(slot, buffer);
    }
    encoder.set_u32x4(5, [rows as u32, output as u32, input as u32, 0]);
    encoder.dispatch_threadgroups(
        Q4_NARROW_KERNEL,
        output.div_ceil(Q4_NARROW_COLS),
        rows.div_ceil(Q4_NARROW_ROWS),
        Q4_NARROW_THREADS,
    )?;
    Ok(())
}

fn check_q4_bindings(
    rows: usize,
    output: usize,
    input: usize,
    spans: [Range; 5],
) -> Result<(), GpuError> {
    let required = q4_required_bytes(rows, output, input)?;
    // The row kernels load float4 activations and uint4 packed weights.
    for (slot, alignment) in [16, 16, 2, 2, 4].into_iter().enumerate() {
        let span = spans[slot];
        if !span.start().is_multiple_of(alignment) {
            return Err(GpuError::Encode(format!(
                "affine 4-bit binding {slot} needs a {alignment}-byte aligned offset"
            )));
        }
        Range::check(0, required[slot], span.len())?;
    }
    Ok(())
}

/// Bind and dispatch one simdgroup-per-row affine 4-bit matmul over `tokens`
/// tokens.
///
/// The weight is read once for the whole block of tokens: the kernel
/// dequantises each weight word once and applies it to every token's
/// accumulator, so the weight's traffic does not grow with the token count.
/// Each token's row is the one-token kernel's row, bit for bit.
///
/// The activation is read once for every output row, so the activation's
/// traffic grows with the token count as well. A batch whose activation no
/// longer fits in the device's cache is dispatched to the **grouped** kernel,
/// which gives one threadgroup to a group of output rows and reads the
/// activation once for the group. A batch whose activation still fits, and a
/// narrow projection, keep the one-row kernel: the one-row kernel's grid is
/// one threadgroup per output row and so fills the device better.
///
/// The activation is `[tokens, in_features]` floats and the output is
/// `[tokens, out_features]` floats.
///
/// # Errors
///
/// Returns an error when the token count is outside the kernel's bound,
/// the input width is not a whole number of row blocks, the bindings do
/// not fit the projection, or dispatch fails.
#[allow(clippy::too_many_arguments)]
pub fn encode_q4_matmul_rows(
    encoder: &Encoder<'_>,
    tokens: usize,
    out_features: usize,
    in_features: usize,
    x: &Buffer,
    packed: &Buffer,
    scales: &Buffer,
    biases: &Buffer,
    out: &Buffer,
) -> Result<(), GpuError> {
    if tokens == 0 || tokens > Q4_ROW_MAX_TOKENS {
        return Err(GpuError::Encode(format!(
            "a simdgroup-per-row affine 4-bit matmul needs between one and {Q4_ROW_MAX_TOKENS} \
             tokens, got {tokens}"
        )));
    }
    if !q4_row_serves(in_features) {
        return Err(GpuError::Encode(format!(
            "a simdgroup-per-row affine 4-bit matmul needs a width that is a multiple of \
             {Q4_ROW_WIDTH}, got {in_features}"
        )));
    }
    check_q4_buffers(
        tokens,
        out_features,
        in_features,
        [x, packed, scales, biases, out],
    )?;
    encoder.bind(0, x);
    encoder.bind(1, packed);
    encoder.bind(2, scales);
    encoder.bind(3, biases);
    encoder.bind(4, out);
    encoder.set_u32x3(5, [tokens as u32, out_features as u32, in_features as u32]);
    // The grouped kernel's grid is one threadgroup per group of rows, so a
    // narrow projection would leave the device idle. It keeps the one-row
    // kernel until its grid is wide enough to fill the device.
    //
    // The grouped kernel's other condition is the activation's size. While
    // the activation fits in the device's cache, its re-reads are cache hits
    // and the one-row kernel's wider grid is the better trade. Once it does
    // not fit, the grouped kernel's smaller traffic is what pays.
    if q4_uses_grouped(tokens, out_features, in_features) {
        if let Some((kernel, rows_per_group)) =
            encoder
                .device
                .q4_decode_pair_for(tokens, out_features, in_features)
        {
            let groups = out_features.div_ceil(rows_per_group);
            encoder.dispatch_threadgroups(kernel, groups, 1, Q4_DECODE_PAIR_LANES)?;
        } else {
            let groups = out_features.div_ceil(Q4_ROW_ROWS_PER_GROUP);
            encoder.dispatch_threadgroups(Q4_ROW_GROUP_KERNEL, groups, 1, Q4_ROW_LANES)?;
        }
    } else {
        encoder.dispatch_threadgroups(Q4_ROW_KERNEL, out_features, 1, Q4_ROW_LANES)?;
    }
    Ok(())
}

fn q4_decode_pair_eligible(
    route_offers: bool,
    row_routed: bool,
    consolidated: bool,
    lanes: usize,
    splitk_factor: usize,
    fused: bool,
    p1: bool,
) -> bool {
    route_offers
        && row_routed
        && consolidated
        && lanes == SIMDGROUP_WIDTH
        && splitk_factor == 1
        && !fused
        && !p1
}

/// Select the paired single-token Q4 decode kernel and its rows-per-threadgroup
/// for `(tokens, out_features, in_features)` when a specialized width exists.
pub fn q4_decode_pair_kernel(
    tokens: usize,
    out_features: usize,
    in_features: usize,
) -> Option<(&'static str, usize)> {
    if tokens != 1 || out_features == 0 {
        return None;
    }
    if out_features <= Q4_DECODE_ROW_PAIR_MAX_OUTPUT {
        match in_features {
            5120 => Some((
                Q4_DECODE_ROW_PAIR_5120_KERNEL,
                Q4_DECODE_ROW_PAIR_ROWS_PER_GROUP,
            )),
            6144 => Some((
                Q4_DECODE_ROW_PAIR_6144_KERNEL,
                Q4_DECODE_ROW_PAIR_ROWS_PER_GROUP,
            )),
            17408 => Some((
                Q4_DECODE_ROW_PAIR_17408_KERNEL,
                Q4_DECODE_ROW_PAIR_ROWS_PER_GROUP,
            )),
            _ => None,
        }
    } else {
        match in_features {
            5120 => Some((Q4_DECODE_PAIR_5120_KERNEL, Q4_DECODE_PAIR_ROWS_PER_GROUP)),
            6144 => Some((Q4_DECODE_PAIR_6144_KERNEL, Q4_DECODE_PAIR_ROWS_PER_GROUP)),
            17408 => Some((Q4_DECODE_PAIR_17408_KERNEL, Q4_DECODE_PAIR_ROWS_PER_GROUP)),
            _ => None,
        }
    }
}

fn q4_decode_pair_expected_shape(kernel: &str) -> Option<(usize, usize)> {
    match kernel {
        Q4_DECODE_PAIR_5120_KERNEL => Some((5120, Q4_DECODE_PAIR_ROWS_PER_GROUP)),
        Q4_DECODE_PAIR_6144_KERNEL => Some((6144, Q4_DECODE_PAIR_ROWS_PER_GROUP)),
        Q4_DECODE_PAIR_17408_KERNEL => Some((17408, Q4_DECODE_PAIR_ROWS_PER_GROUP)),
        Q4_DECODE_ROW_PAIR_5120_KERNEL => Some((5120, Q4_DECODE_ROW_PAIR_ROWS_PER_GROUP)),
        Q4_DECODE_ROW_PAIR_6144_KERNEL => Some((6144, Q4_DECODE_ROW_PAIR_ROWS_PER_GROUP)),
        Q4_DECODE_ROW_PAIR_17408_KERNEL => Some((17408, Q4_DECODE_ROW_PAIR_ROWS_PER_GROUP)),
        _ => None,
    }
}

/// Bind and dispatch the grouped row-matmul PSO directly (`q4_matmul_row_group`).
///
/// Used as the exact reference for single-token parity gates and by the opt-in
/// Apple8 exact-block diagnostic path, which keeps one grouped PSO across tiles.
///
/// # Errors
///
/// Returns an error if the token count, input width, or buffer bindings are
/// invalid or if dispatch fails.
#[allow(clippy::too_many_arguments)]
pub fn encode_q4_matmul_row_group(
    encoder: &Encoder<'_>,
    tokens: usize,
    out_features: usize,
    in_features: usize,
    x: &Buffer,
    packed: &Buffer,
    scales: &Buffer,
    biases: &Buffer,
    out: &Buffer,
) -> Result<(), GpuError> {
    if tokens == 0 || tokens > Q4_ROW_MAX_TOKENS {
        return Err(GpuError::Encode(format!(
            "a grouped affine 4-bit matmul needs between one and {Q4_ROW_MAX_TOKENS} \
             tokens, got {tokens}"
        )));
    }
    if !q4_row_serves(in_features) {
        return Err(GpuError::Encode(format!(
            "a grouped affine 4-bit matmul needs a width that is a multiple of \
             {Q4_ROW_WIDTH}, got {in_features}"
        )));
    }
    check_q4_buffers(
        tokens,
        out_features,
        in_features,
        [x, packed, scales, biases, out],
    )?;
    encoder.bind(0, x);
    encoder.bind(1, packed);
    encoder.bind(2, scales);
    encoder.bind(3, biases);
    encoder.bind(4, out);
    encoder.set_u32x3(5, [tokens as u32, out_features as u32, in_features as u32]);
    let groups = out_features.div_ceil(Q4_ROW_ROWS_PER_GROUP);
    encoder.dispatch_threadgroups(Q4_ROW_GROUP_KERNEL, groups, 1, Q4_ROW_LANES)
}

/// Bind and dispatch a paired two-simdgroup single-token Q4 decode kernel.
///
/// # Errors
///
/// Returns an error when `tokens != 1`, `kernel` does not match `in_features`
/// or `rows_per_group`, the buffer bindings fail validation, or dispatch fails.
#[allow(clippy::too_many_arguments)]
pub fn encode_q4_decode_pair(
    encoder: &Encoder<'_>,
    kernel: &'static str,
    rows_per_group: usize,
    tokens: usize,
    out_features: usize,
    in_features: usize,
    x: &Buffer,
    packed: &Buffer,
    scales: &Buffer,
    biases: &Buffer,
    out: &Buffer,
) -> Result<(), GpuError> {
    if tokens != 1 {
        return Err(GpuError::Encode(format!(
            "a paired single-token Q4 decode kernel needs 1 token, got {tokens}"
        )));
    }
    let Some((expected_in, expected_rows)) = q4_decode_pair_expected_shape(kernel) else {
        return Err(GpuError::Encode(format!(
            "'{kernel}' is not a paired single-token Q4 decode kernel"
        )));
    };
    if in_features != expected_in || rows_per_group != expected_rows {
        return Err(GpuError::Encode(format!(
            "kernel '{kernel}' expects K={expected_in} and {expected_rows} rows/group, \
             got K={in_features} and {rows_per_group} rows/group"
        )));
    }
    check_q4_buffers(
        tokens,
        out_features,
        in_features,
        [x, packed, scales, biases, out],
    )?;
    encoder.bind(0, x);
    encoder.bind(1, packed);
    encoder.bind(2, scales);
    encoder.bind(3, biases);
    encoder.bind(4, out);
    encoder.set_u32x3(5, [tokens as u32, out_features as u32, in_features as u32]);
    let groups = out_features.div_ceil(rows_per_group);
    encoder.dispatch_threadgroups(kernel, groups, 1, Q4_DECODE_PAIR_LANES)
}

/// Fused single-token `K=6144` Q4 decode projection + residual add (`residual += x @ W^T`).
#[allow(clippy::too_many_arguments)]
pub fn encode_q4_decode_pair_6144_add(
    encoder: &Encoder<'_>,
    out_features: usize,
    x: &Buffer,
    packed: &Buffer,
    scales: &Buffer,
    biases: &Buffer,
    residual: &Buffer,
) -> Result<(), GpuError> {
    check_q4_buffers(1, out_features, 6144, [x, packed, scales, biases, residual])?;
    encoder.bind(0, x);
    encoder.bind(1, packed);
    encoder.bind(2, scales);
    encoder.bind(3, biases);
    encoder.bind(4, residual);
    encoder.set_u32x3(5, [1u32, out_features as u32, 6144u32]);
    let groups = out_features.div_ceil(Q4_DECODE_PAIR_ROWS_PER_GROUP);
    encoder.dispatch_threadgroups("q4_decode_pair_6144_add", groups, 1, Q4_DECODE_PAIR_LANES)
}

/// Fused single-token 3-output `K=5120` Q4 decode (`q_proj` + `k_proj` + `v_proj`).
#[allow(clippy::too_many_arguments)]
pub fn encode_q4_decode_pair_fused3_5120(
    encoder: &Encoder<'_>,
    out0_features: usize,
    out1_features: usize,
    out2_features: usize,
    x: &Buffer,
    p0: &Buffer,
    s0: &Buffer,
    b0: &Buffer,
    o0: &Buffer,
    p1: &Buffer,
    s1: &Buffer,
    b1: &Buffer,
    o1: &Buffer,
    p2: &Buffer,
    s2: &Buffer,
    b2: &Buffer,
    o2: &Buffer,
) -> Result<(), GpuError> {
    check_q4_buffers(1, out0_features, 5120, [x, p0, s0, b0, o0])?;
    check_q4_buffers(1, out1_features, 5120, [x, p1, s1, b1, o1])?;
    check_q4_buffers(1, out2_features, 5120, [x, p2, s2, b2, o2])?;
    encoder.bind(0, x);
    encoder.bind(1, p0);
    encoder.bind(2, s0);
    encoder.bind(3, b0);
    encoder.bind(4, o0);
    encoder.bind(5, p1);
    encoder.bind(6, s1);
    encoder.bind(7, b1);
    encoder.bind(8, o1);
    encoder.bind(9, p2);
    encoder.bind(10, s2);
    encoder.bind(11, b2);
    encoder.bind(12, o2);
    encoder.set_u32x4(
        13,
        [
            out0_features as u32,
            out1_features as u32,
            out2_features as u32,
            5120u32,
        ],
    );
    let groups = out0_features.div_ceil(Q4_DECODE_PAIR_ROWS_PER_GROUP)
        + out1_features.div_ceil(Q4_DECODE_PAIR_ROWS_PER_GROUP)
        + out2_features.div_ceil(Q4_DECODE_PAIR_ROWS_PER_GROUP);
    encoder.dispatch_threadgroups(
        "q4_decode_pair_fused3_5120",
        groups,
        1,
        Q4_DECODE_PAIR_LANES,
    )
}

fn check_q4_decode_g64_dims(out_features: usize, in_features: usize) -> Result<(), GpuError> {
    if out_features == 0 || in_features == 0 || !in_features.is_multiple_of(Q4_GROUP) {
        return Err(GpuError::Encode(format!(
            "q4_decode_g64 requires non-zero out_features and 64-aligned in_features; got out={out_features}, in={in_features}"
        )));
    }
    Ok(())
}

/// Shape-generic single-token contiguous factored Q4G64 projection (`out = x @ W^T`).
#[allow(clippy::too_many_arguments)]
pub fn encode_q4_decode_g64_f32(
    encoder: &Encoder<'_>,
    out_features: usize,
    in_features: usize,
    x: &Buffer,
    packed: &Buffer,
    scales: &Buffer,
    biases: &Buffer,
    out: &Buffer,
) -> Result<(), GpuError> {
    check_q4_decode_g64_dims(out_features, in_features)?;
    check_q4_buffers(
        1,
        out_features,
        in_features,
        [x, packed, scales, biases, out],
    )?;
    encoder.bind(0, x);
    encoder.bind(1, packed);
    encoder.bind(2, scales);
    encoder.bind(3, biases);
    encoder.bind(4, out);
    encoder.set_u32x3(5, [1u32, out_features as u32, in_features as u32]);
    let groups = out_features.div_ceil(Q4_DECODE_PAIR_ROWS_PER_GROUP);
    encoder.dispatch_threadgroups(Q4_DECODE_G64_F32_KERNEL, groups, 1, Q4_DECODE_PAIR_LANES)
}

/// Shape-generic single-token contiguous factored Q4G64 projection with in-place
/// FP32 residual accumulation (`residual += x @ W^T`).
#[allow(clippy::too_many_arguments)]
pub fn encode_q4_decode_g64_add_f32(
    encoder: &Encoder<'_>,
    out_features: usize,
    in_features: usize,
    x: &Buffer,
    packed: &Buffer,
    scales: &Buffer,
    biases: &Buffer,
    residual: &Buffer,
) -> Result<(), GpuError> {
    check_q4_decode_g64_dims(out_features, in_features)?;
    check_q4_buffers(
        1,
        out_features,
        in_features,
        [x, packed, scales, biases, residual],
    )?;
    encoder.bind(0, x);
    encoder.bind(1, packed);
    encoder.bind(2, scales);
    encoder.bind(3, biases);
    encoder.bind(4, residual);
    encoder.set_u32x3(5, [1u32, out_features as u32, in_features as u32]);
    let groups = out_features.div_ceil(Q4_DECODE_PAIR_ROWS_PER_GROUP);
    encoder.dispatch_threadgroups(
        Q4_DECODE_G64_ADD_F32_KERNEL,
        groups,
        1,
        Q4_DECODE_PAIR_LANES,
    )
}

/// Shape-generic fused single-token 3-output Q4G64 decode (`o0, o1, o2 = x @ W_{0,1,2}^T`).
#[allow(clippy::too_many_arguments)]
pub fn encode_q4_decode_g64_fused3_f32(
    encoder: &Encoder<'_>,
    out0_features: usize,
    out1_features: usize,
    out2_features: usize,
    in_features: usize,
    x: &Buffer,
    p0: &Buffer,
    s0: &Buffer,
    b0: &Buffer,
    o0: &Buffer,
    p1: &Buffer,
    s1: &Buffer,
    b1: &Buffer,
    o1: &Buffer,
    p2: &Buffer,
    s2: &Buffer,
    b2: &Buffer,
    o2: &Buffer,
) -> Result<(), GpuError> {
    check_q4_decode_g64_dims(out0_features, in_features)?;
    check_q4_decode_g64_dims(out1_features, in_features)?;
    check_q4_decode_g64_dims(out2_features, in_features)?;
    check_q4_buffers(1, out0_features, in_features, [x, p0, s0, b0, o0])?;
    check_q4_buffers(1, out1_features, in_features, [x, p1, s1, b1, o1])?;
    check_q4_buffers(1, out2_features, in_features, [x, p2, s2, b2, o2])?;
    let g0 = out0_features.div_ceil(Q4_DECODE_PAIR_ROWS_PER_GROUP);
    let g1 = out1_features.div_ceil(Q4_DECODE_PAIR_ROWS_PER_GROUP);
    let g2 = out2_features.div_ceil(Q4_DECODE_PAIR_ROWS_PER_GROUP);
    let total_groups = g0 + g1 + g2;
    encoder.bind(0, x);
    encoder.bind(1, p0);
    encoder.bind(2, s0);
    encoder.bind(3, b0);
    encoder.bind(4, o0);
    encoder.bind(5, p1);
    encoder.bind(6, s1);
    encoder.bind(7, b1);
    encoder.bind(8, o1);
    encoder.bind(9, p2);
    encoder.bind(10, s2);
    encoder.bind(11, b2);
    encoder.bind(12, o2);
    encoder.set_u32x4(
        13,
        [
            out0_features as u32,
            out1_features as u32,
            out2_features as u32,
            in_features as u32,
        ],
    );
    encoder.set_u32x2(14, [g0 as u32, (g0 + g1) as u32]);
    encoder.dispatch_threadgroups(
        Q4_DECODE_G64_FUSED3_F32_KERNEL,
        total_groups,
        1,
        Q4_DECODE_PAIR_LANES,
    )
}

/// Shape-generic fused single-token Q4G64 `SiLU(x @ W_gate^T) * (x @ W_up^T)`.
#[allow(clippy::too_many_arguments)]
pub fn encode_q4_decode_g64_gate_up_swiglu_f32(
    encoder: &Encoder<'_>,
    intermediate: usize,
    in_features: usize,
    x: &Buffer,
    gate_packed: &Buffer,
    gate_scales: &Buffer,
    gate_biases: &Buffer,
    up_packed: &Buffer,
    up_scales: &Buffer,
    up_biases: &Buffer,
    act_out: &Buffer,
) -> Result<(), GpuError> {
    check_q4_decode_g64_dims(intermediate, in_features)?;
    check_q4_buffers(
        1,
        intermediate,
        in_features,
        [x, gate_packed, gate_scales, gate_biases, act_out],
    )?;
    check_q4_buffers(
        1,
        intermediate,
        in_features,
        [x, up_packed, up_scales, up_biases, act_out],
    )?;
    encoder.bind(0, x);
    encoder.bind(1, gate_packed);
    encoder.bind(2, gate_scales);
    encoder.bind(3, gate_biases);
    encoder.bind(4, up_packed);
    encoder.bind(5, up_scales);
    encoder.bind(6, up_biases);
    encoder.bind(7, act_out);
    encoder.set_u32x3(8, [1u32, intermediate as u32, in_features as u32]);
    let groups = intermediate.div_ceil(2);
    encoder.dispatch_threadgroups(
        Q4_DECODE_G64_GATE_UP_SWIGLU_F32_KERNEL,
        groups,
        1,
        SIMDGROUP_WIDTH,
    )
}

/// Fused single-token 4-output `K=5120` GDN Q4 decode (`in_proj_qkv` + `in_proj_z`
/// + `in_proj_a` + `in_proj_b`).
#[allow(clippy::too_many_arguments)]
pub fn encode_q4_decode_pair_gdn4_5120(
    encoder: &Encoder<'_>,
    out0_features: usize,
    out1_features: usize,
    out2_features: usize,
    out3_features: usize,
    x: &Buffer,
    p0: &Buffer,
    s0: &Buffer,
    b0: &Buffer,
    o0: &Buffer,
    p1: &Buffer,
    s1: &Buffer,
    b1: &Buffer,
    o1: &Buffer,
    p2: &Buffer,
    s2: &Buffer,
    b2: &Buffer,
    o2: &Buffer,
    p3: &Buffer,
    s3: &Buffer,
    b3: &Buffer,
    o3: &Buffer,
) -> Result<(), GpuError> {
    check_q4_buffers(1, out0_features, 5120, [x, p0, s0, b0, o0])?;
    check_q4_buffers(1, out1_features, 5120, [x, p1, s1, b1, o1])?;
    check_q4_buffers(1, out2_features, 5120, [x, p2, s2, b2, o2])?;
    check_q4_buffers(1, out3_features, 5120, [x, p3, s3, b3, o3])?;
    encoder.bind(0, x);
    encoder.bind(1, p0);
    encoder.bind(2, s0);
    encoder.bind(3, b0);
    encoder.bind(4, o0);
    encoder.bind(5, p1);
    encoder.bind(6, s1);
    encoder.bind(7, b1);
    encoder.bind(8, o1);
    encoder.bind(9, p2);
    encoder.bind(10, s2);
    encoder.bind(11, b2);
    encoder.bind(12, o2);
    encoder.bind(13, p3);
    encoder.bind(14, s3);
    encoder.bind(15, b3);
    encoder.bind(16, o3);
    encoder.set_u32x4(
        17,
        [
            out0_features as u32,
            out1_features as u32,
            out2_features as u32,
            out3_features as u32,
        ],
    );
    let groups = out0_features.div_ceil(Q4_DECODE_PAIR_ROWS_PER_GROUP)
        + out1_features.div_ceil(Q4_DECODE_PAIR_ROWS_PER_GROUP)
        + out2_features.div_ceil(Q4_DECODE_PAIR_ROWS_PER_GROUP)
        + out3_features.div_ceil(Q4_DECODE_PAIR_ROWS_PER_GROUP);
    encoder.dispatch_threadgroups("q4_decode_pair_gdn4_5120", groups, 1, Q4_DECODE_PAIR_LANES)
}

fn skinny_qmm_eligible(
    supports_row_matmul: bool,
    disable_skinny_qmm: bool,
    route_offers_skinny_qmm: bool,
    fits: impl Fn(&'static str, usize) -> bool,
) -> bool {
    supports_row_matmul
        && !disable_skinny_qmm
        && route_offers_skinny_qmm
        && Q4_SKINNY_KERNELS
            .iter()
            .all(|&name| fits(name, Q4_SKINNY_LANES))
}

/// Selected kernel and tile geometry for one `q4_matmul_skinny` dispatch.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SkinnyQmmPlan {
    /// Entry-point name in `nn_linear_row.metal`.
    pub kernel: &'static str,
    /// Number of 8-row activation tiles per threadgroup (`1` or `2`).
    pub rt: usize,
    /// Number of 8-column output tiles per simdgroup (`1`, `2`, or `4`).
    pub nt: usize,
    /// Intra-threadgroup split-K simdgroups (`8`).
    pub split_k: usize,
    /// Threadgroup count along `x` (output columns).
    pub groups_x: usize,
    /// Threadgroup count along `y` (activation row tiles).
    pub groups_y: usize,
    /// Threads per threadgroup (`256`).
    pub threads: usize,
}

/// Resolve the `q4_matmul_skinny` kernel and launch geometry for `(rows, out_features, in_features)`.
pub fn q4_skinny_plan(
    rows: usize,
    out_features: usize,
    in_features: usize,
) -> Result<SkinnyQmmPlan, GpuError> {
    if !(Q4_SKINNY_MIN_ROWS..=Q4_SKINNY_MAX_ROWS).contains(&rows) {
        return Err(GpuError::Encode(format!(
            "q4_matmul_skinny requires rows in {Q4_SKINNY_MIN_ROWS}..={Q4_SKINNY_MAX_ROWS}, got {rows}"
        )));
    }
    if out_features == 0 || u32::try_from(out_features).is_err() {
        return Err(GpuError::Encode(format!(
            "q4_matmul_skinny requires 1..=u32::MAX out_features, got {out_features}"
        )));
    }
    if in_features == 0
        || !in_features.is_multiple_of(Q4_GROUP)
        || u32::try_from(in_features).is_err()
    {
        return Err(GpuError::Encode(format!(
            "q4_matmul_skinny requires non-zero in_features divisible by {Q4_GROUP}, got {in_features}"
        )));
    }
    let narrow = out_features <= Q4_SKINNY_NARROW_MAX_OUTPUT;
    let (kernel, rt, nt) = if rows <= 8 {
        if narrow {
            (Q4_SKINNY_R1_N1_KERNEL, 1usize, 1usize)
        } else {
            (Q4_SKINNY_R1_KERNEL, 1usize, 2usize)
        }
    } else if narrow {
        (Q4_SKINNY_R2_N1_KERNEL, 2usize, 1usize)
    } else {
        (Q4_SKINNY_R2_KERNEL, 2usize, 2usize)
    };
    let cols_per_tg = 8 * nt;
    let rows_per_tg = 8 * rt;
    Ok(SkinnyQmmPlan {
        kernel,
        rt,
        nt,
        split_k: Q4_SKINNY_SPLIT_K,
        groups_x: out_features.div_ceil(cols_per_tg),
        groups_y: rows.div_ceil(rows_per_tg),
        threads: Q4_SKINNY_LANES,
    })
}

fn check_q4_skinny_buffers(
    rows: usize,
    output: usize,
    input: usize,
    buffers: [&Buffer; 5],
) -> Result<(), GpuError> {
    let bytes = |outer: usize, inner: usize, elem: usize| {
        outer
            .checked_mul(inner)
            .and_then(|count| count.checked_mul(elem))
            .ok_or_else(|| GpuError::Encode("q4_matmul_skinny byte span overflow".into()))
    };
    let params = bytes(output, input / Q4_GROUP, size_of::<u16>())?;
    let required = [
        bytes(rows, input, size_of::<f32>())?,
        bytes(output, input / 8, size_of::<u32>())?,
        params,
        params,
        bytes(rows, output, size_of::<f32>())?,
    ];
    // `x` loads `float4` (16B), `packed` loads `uint2` (8B), `scales`/`biases`
    // load `ushort` (2B), and `out` stores `float` (4B).
    for (slot, alignment) in [16usize, 8, 2, 2, 4].into_iter().enumerate() {
        let span = buffers[slot].span;
        if !span.start().is_multiple_of(alignment) {
            return Err(GpuError::Encode(format!(
                "q4_matmul_skinny binding {slot} needs a {alignment}-byte aligned offset"
            )));
        }
        Range::check(0, required[slot], span.len())?;
    }
    Ok(())
}

/// Bind and dispatch the small-M (`M = 2..=16`) `simdgroup_matrix` affine 4-bit
/// matmul (`q4_matmul_skinny_*`).
///
/// # Errors
///
/// Returns an error if `rows`, `out_features`, `in_features`, or buffer spans
/// fail validation, if the compiled pipeline's threadgroup ceiling cannot fit
/// [`Q4_SKINNY_LANES`], or if dispatch fails.
#[allow(clippy::too_many_arguments)]
pub fn encode_q4_matmul_skinny(
    encoder: &Encoder<'_>,
    rows: usize,
    out_features: usize,
    in_features: usize,
    x: &Buffer,
    packed: &Buffer,
    scales: &Buffer,
    biases: &Buffer,
    out: &Buffer,
) -> Result<(), GpuError> {
    let plan = q4_skinny_plan(rows, out_features, in_features)?;
    check_q4_skinny_buffers(
        rows,
        out_features,
        in_features,
        [x, packed, scales, biases, out],
    )?;
    let pso = encoder
        .device
        .pipelines
        .get(plan.kernel)
        .ok_or_else(|| GpuError::MissingKernel(plan.kernel.to_string()))?;
    if pso.thread_execution_width() != SIMDGROUP_WIDTH
        || pso.max_total_threads_per_threadgroup() < plan.threads
    {
        return Err(GpuError::ThreadgroupShape {
            kernel: plan.kernel.to_string(),
            threads: plan.threads,
        });
    }
    encoder.bind(0, x);
    encoder.bind(1, packed);
    encoder.bind(2, scales);
    encoder.bind(3, biases);
    encoder.bind(4, out);
    encoder.set_u32x3(5, [rows as u32, out_features as u32, in_features as u32]);
    encoder.dispatch_threadgroups(plan.kernel, plan.groups_x, plan.groups_y, plan.threads)
}

const SKINNY_ROWSUMS_STRIDE: usize = 16;
const SKINNY_PACK_LANES: usize = 64;
const SKINNY_PACK_GROUPS_PER_TG: usize = 4;
const SKINNY_AB_SPLITK_LANES: usize = 64;
const SKINNY_AB_REDUCE_LANES: usize = 128;

/// Padded activation rows (`8` for `rows <= 8`, `16` for `rows in 9..=16`) for
/// `q4_matmul_skinny_f16_*`.
pub const fn skinny_padded_rows(rows: usize) -> usize {
    if rows <= 8 {
        8
    } else {
        16
    }
}

/// Byte size of the `row_sums` scratch (`[max_in_features / 64, 16]` `f32`s).
pub const fn skinny_row_sums_bytes(max_in_features: usize) -> usize {
    (max_in_features / Q4_GROUP) * SKINNY_ROWSUMS_STRIDE * size_of::<f32>()
}

/// Byte size of the `ab_splitk` partials scratch (`[KS, R_pad, gx0 + gx1]` `f32`s).
pub const fn skinny_ab_partials_bytes(rows: usize, n0: usize, n1: usize) -> usize {
    let r_pad = if rows <= 8 { 8 } else { 16 };
    let gx0 = n0.div_ceil(8) * 8;
    let gx1 = n1.div_ceil(8) * 8;
    Q4_SKINNY_AB_SPLIT_K * r_pad * (gx0 + gx1) * size_of::<f32>()
}

fn check_skinny_f16_activation_buffers(
    rows: usize,
    cols: usize,
    padded_rows: usize,
    x_half: &Buffer,
    row_sums: &Buffer,
) -> Result<(), GpuError> {
    if !(Q4_SKINNY_MIN_ROWS..=Q4_SKINNY_MAX_ROWS).contains(&rows) {
        return Err(GpuError::Encode(format!(
            "skinny_f16 requires rows in {Q4_SKINNY_MIN_ROWS}..={Q4_SKINNY_MAX_ROWS}, got {rows}"
        )));
    }
    let expected_pad = skinny_padded_rows(rows);
    if padded_rows != expected_pad {
        return Err(GpuError::Encode(format!(
            "skinny_f16 requires padded_rows == {expected_pad} for rows={rows}, got {padded_rows}"
        )));
    }
    if cols == 0 || !cols.is_multiple_of(Q4_GROUP) || u32::try_from(cols).is_err() {
        return Err(GpuError::Encode(format!(
            "skinny_f16 requires non-zero cols divisible by {Q4_GROUP}, got {cols}"
        )));
    }
    let half_bytes = padded_rows
        .checked_mul(cols)
        .and_then(|n| n.checked_mul(size_of::<u16>()))
        .ok_or_else(|| GpuError::Encode("skinny_f16 x_half byte span overflow".into()))?;
    let sums_bytes = (cols / Q4_GROUP)
        .checked_mul(SKINNY_ROWSUMS_STRIDE)
        .and_then(|n| n.checked_mul(size_of::<f32>()))
        .ok_or_else(|| GpuError::Encode("skinny_f16 row_sums byte span overflow".into()))?;
    if !x_half.span.start().is_multiple_of(8) || x_half.len() < half_bytes {
        return Err(GpuError::Encode(format!(
            "skinny_f16 x_half buffer invalid (len={}, offset={}, needed={half_bytes})",
            x_half.len(),
            x_half.span.start()
        )));
    }
    if !row_sums.span.start().is_multiple_of(8) || row_sums.len() < sums_bytes {
        return Err(GpuError::Encode(format!(
            "skinny_f16 row_sums buffer invalid (len={}, offset={}, needed={sums_bytes})",
            row_sums.len(),
            row_sums.span.start()
        )));
    }
    Ok(())
}

fn check_q4_weight_and_out_buffers(
    rows: usize,
    output: usize,
    input: usize,
    packed: &Buffer,
    scales: &Buffer,
    biases: &Buffer,
    out: &Buffer,
) -> Result<(), GpuError> {
    if output == 0 || u32::try_from(output).is_err() {
        return Err(GpuError::Encode(format!(
            "skinny_f16 requires 1..=u32::MAX out_features, got {output}"
        )));
    }
    let bytes = |outer: usize, inner: usize, elem: usize| {
        outer
            .checked_mul(inner)
            .and_then(|count| count.checked_mul(elem))
            .ok_or_else(|| GpuError::Encode("skinny_f16 byte span overflow".into()))
    };
    let params = bytes(output, input / Q4_GROUP, size_of::<u16>())?;
    let req_packed = bytes(output, input / 8, size_of::<u32>())?;
    let req_out = bytes(rows, output, size_of::<f32>())?;
    for (buf, align, needed, label) in [
        (packed, 8usize, req_packed, "packed"),
        (scales, 2, params, "scales"),
        (biases, 2, params, "biases"),
        (out, 4, req_out, "out"),
    ] {
        if !buf.span.start().is_multiple_of(align) || buf.len() < needed {
            return Err(GpuError::Encode(format!(
                "skinny_f16 {label} buffer invalid (len={}, offset={}, needed={needed})",
                buf.len(),
                buf.span.start()
            )));
        }
    }
    Ok(())
}

/// Convert `[rows, cols]` FP32 activations into padded `[padded_rows, cols]` FP16
/// plus per-group FP32 `row_sums` (`[cols / 64, 16]`) for `q4_matmul_skinny_f16_*`.
pub fn encode_skinny_f32_to_f16_rowsums(
    encoder: &Encoder<'_>,
    rows: usize,
    cols: usize,
    x: &Buffer,
    out_half: &Buffer,
    row_sums: &Buffer,
) -> Result<(), GpuError> {
    let padded_rows = skinny_padded_rows(rows);
    check_skinny_f16_activation_buffers(rows, cols, padded_rows, out_half, row_sums)?;
    let in_bytes = rows
        .checked_mul(cols)
        .and_then(|n| n.checked_mul(size_of::<f32>()))
        .ok_or_else(|| GpuError::Encode("skinny_f32_to_f16_rowsums x overflow".into()))?;
    if !x.span.start().is_multiple_of(16) || x.len() < in_bytes {
        return Err(GpuError::Encode(format!(
            "skinny_f32_to_f16_rowsums x invalid (len={}, offset={}, needed={in_bytes})",
            x.len(),
            x.span.start()
        )));
    }
    let groups = cols / Q4_GROUP;
    encoder.bind(0, x);
    encoder.bind(1, out_half);
    encoder.bind(2, row_sums);
    encoder.set_u32x3(3, [rows as u32, cols as u32, padded_rows as u32]);
    encoder.dispatch_threadgroups(
        SKINNY_F32_TO_F16_ROWSUMS_KERNEL,
        groups.div_ceil(SKINNY_PACK_GROUPS_PER_TG),
        padded_rows,
        SKINNY_PACK_LANES,
    )
}

/// Fused `SiLU(gate) * linear` writing padded `[padded_rows, cols]` FP16 and
/// per-group FP32 `row_sums` (`[cols / 64, 16]`).
pub fn encode_swiglu_f32_to_f16_rowsums(
    encoder: &Encoder<'_>,
    rows: usize,
    cols: usize,
    gate_f32: &Buffer,
    linear_f32: &Buffer,
    out_half: &Buffer,
    row_sums: &Buffer,
) -> Result<(), GpuError> {
    let padded_rows = skinny_padded_rows(rows);
    check_skinny_f16_activation_buffers(rows, cols, padded_rows, out_half, row_sums)?;
    let in_bytes = rows
        .checked_mul(cols)
        .and_then(|n| n.checked_mul(size_of::<f32>()))
        .ok_or_else(|| GpuError::Encode("swiglu_f32_to_f16_rowsums input overflow".into()))?;
    for (buf, label) in [(gate_f32, "gate_f32"), (linear_f32, "linear_f32")] {
        if !buf.span.start().is_multiple_of(16) || buf.len() < in_bytes {
            return Err(GpuError::Encode(format!(
                "swiglu_f32_to_f16_rowsums {label} invalid (len={}, offset={}, needed={in_bytes})",
                buf.len(),
                buf.span.start()
            )));
        }
    }
    let groups = cols / Q4_GROUP;
    encoder.bind(0, gate_f32);
    encoder.bind(1, linear_f32);
    encoder.bind(2, out_half);
    encoder.bind(3, row_sums);
    encoder.set_u32x3(4, [rows as u32, cols as u32, padded_rows as u32]);
    encoder.dispatch_threadgroups(
        SWIGLU_F32_TO_F16_ROWSUMS_KERNEL,
        groups.div_ceil(SKINNY_PACK_GROUPS_PER_TG),
        padded_rows,
        SKINNY_PACK_LANES,
    )
}

/// Fused `plain * sigmoid(gate)` writing padded `[padded_rows, cols]` FP16 and
/// per-group FP32 `row_sums` (`[cols / 64, 16]`).
pub fn encode_mul_sigmoid_to_f16_rowsums(
    encoder: &Encoder<'_>,
    rows: usize,
    cols: usize,
    plain_f32: &Buffer,
    gate_f32: &Buffer,
    out_half: &Buffer,
    row_sums: &Buffer,
) -> Result<(), GpuError> {
    let padded_rows = skinny_padded_rows(rows);
    check_skinny_f16_activation_buffers(rows, cols, padded_rows, out_half, row_sums)?;
    let in_bytes = rows
        .checked_mul(cols)
        .and_then(|n| n.checked_mul(size_of::<f32>()))
        .ok_or_else(|| GpuError::Encode("mul_sigmoid_to_f16_rowsums input overflow".into()))?;
    for (buf, label) in [(plain_f32, "plain_f32"), (gate_f32, "gate_f32")] {
        if !buf.span.start().is_multiple_of(16) || buf.len() < in_bytes {
            return Err(GpuError::Encode(format!(
                "mul_sigmoid_to_f16_rowsums {label} invalid (len={}, offset={}, needed={in_bytes})",
                buf.len(),
                buf.span.start()
            )));
        }
    }
    let groups = cols / Q4_GROUP;
    encoder.bind(0, plain_f32);
    encoder.bind(1, gate_f32);
    encoder.bind(2, out_half);
    encoder.bind(3, row_sums);
    encoder.set_u32x3(4, [rows as u32, cols as u32, padded_rows as u32]);
    encoder.dispatch_threadgroups(
        MUL_SIGMOID_TO_F16_ROWSUMS_KERNEL,
        groups.div_ceil(SKINNY_PACK_GROUPS_PER_TG),
        padded_rows,
        SKINNY_PACK_LANES,
    )
}

/// Fused FP32 RMSNorm writing padded `[padded_rows, width]` FP16 and per-group
/// FP32 `row_sums` (`[width / 64, 16]`).
#[allow(clippy::too_many_arguments)]
pub fn encode_rmsnorm_to_f16_rowsums(
    encoder: &Encoder<'_>,
    x: &Buffer,
    weight: &Buffer,
    out_half: &Buffer,
    row_sums: &Buffer,
    width: usize,
    rows: usize,
    eps: f32,
) -> Result<(), GpuError> {
    let padded_rows = skinny_padded_rows(rows);
    check_skinny_f16_activation_buffers(rows, width, padded_rows, out_half, row_sums)?;
    let x_bytes = rows
        .checked_mul(width)
        .and_then(|n| n.checked_mul(size_of::<f32>()))
        .ok_or_else(|| GpuError::Encode("rmsnorm_to_f16_rowsums x overflow".into()))?;
    let w_bytes = width
        .checked_mul(size_of::<f32>())
        .ok_or_else(|| GpuError::Encode("rmsnorm_to_f16_rowsums weight overflow".into()))?;
    if !x.span.start().is_multiple_of(16) || x.len() < x_bytes {
        return Err(GpuError::Encode(
            "rmsnorm_to_f16_rowsums x buffer invalid".into(),
        ));
    }
    if !weight.span.start().is_multiple_of(16) || weight.len() < w_bytes {
        return Err(GpuError::Encode(
            "rmsnorm_to_f16_rowsums weight buffer invalid".into(),
        ));
    }
    encoder.bind(0, x);
    encoder.bind(1, weight);
    encoder.bind(2, out_half);
    encoder.bind(3, row_sums);
    encoder.set_u32x3(4, [width as u32, rows as u32, padded_rows as u32]);
    encoder.set_f32(5, eps);
    encoder.dispatch_threadgroups(
        RMSNORM_TO_F16_ROWSUMS_KERNEL,
        padded_rows,
        1,
        rmsnorm_lanes(width),
    )
}

/// Fused FP32 RMSNorm writing tile-padded FP16 `[padded_rows, width]` activations.
#[allow(clippy::too_many_arguments)]
pub fn encode_rmsnorm_to_f16(
    encoder: &Encoder<'_>,
    x: &Buffer,
    weight: &Buffer,
    out_half: &Buffer,
    width: usize,
    rows: usize,
    padded_rows: usize,
    eps: f32,
) -> Result<(), GpuError> {
    if rows == 0 || width == 0 {
        return Ok(());
    }
    encoder.bind(0, x);
    encoder.bind(1, weight);
    encoder.bind(2, out_half);
    encoder.set_u32x3(3, [width as u32, rows as u32, padded_rows as u32]);
    encoder.set_f32(4, eps);
    encoder.dispatch_threadgroups(RMSNORM_TO_F16_KERNEL, padded_rows, 1, rmsnorm_lanes(width))
}

/// Fused `plain * sigmoid(gate)` writing tile-padded FP16 `[padded_rows, cols]` activations.
pub fn encode_mul_sigmoid_to_f16(
    encoder: &Encoder<'_>,
    rows: usize,
    cols: usize,
    padded_rows: usize,
    plain_f32: &Buffer,
    gate_f32: &Buffer,
    out_half: &Buffer,
) -> Result<(), GpuError> {
    if rows == 0 || cols == 0 {
        return Ok(());
    }
    encoder.bind(0, plain_f32);
    encoder.bind(1, gate_f32);
    encoder.bind(2, out_half);
    encoder.set_u32x3(3, [rows as u32, cols as u32, padded_rows as u32]);
    encoder.dispatch_threadgroups(
        MUL_SIGMOID_TO_F16_KERNEL,
        cols.div_ceil(CONVERT_LANES * 4),
        padded_rows,
        CONVERT_LANES,
    )
}

/// Fused `SiLU(gate) * rmsnorm(x, weight)` writing tile-padded FP16 `[padded_rows, heads * value_dim]`.
#[allow(clippy::too_many_arguments)]
pub fn encode_gdn_norm_gate_to_f16(
    encoder: &Encoder<'_>,
    x: &Buffer,
    gate: &Buffer,
    weight: &Buffer,
    out_half: &Buffer,
    tokens: usize,
    heads: usize,
    value_dim: usize,
    padded_rows: usize,
    eps: f32,
) -> Result<(), GpuError> {
    if tokens == 0 || heads == 0 || value_dim == 0 {
        return Ok(());
    }
    encoder.bind(0, x);
    encoder.bind(1, gate);
    encoder.bind(2, weight);
    encoder.bind(3, out_half);
    encoder.set_u32x4(
        4,
        [
            tokens as u32,
            heads as u32,
            value_dim as u32,
            padded_rows as u32,
        ],
    );
    encoder.set_f32(5, eps);
    encoder.dispatch(GDN_NORM_GATE_TO_F16_KERNEL, padded_rows, heads, 1)
}

/// Fused in-place FP32 `x += residual` + FP32 RMSNorm writing padded FP16
/// `[padded_rows, width]` and per-group FP32 `row_sums` (`[width / 64, 16]`).
#[allow(clippy::too_many_arguments)]
pub fn encode_add_rmsnorm_to_f16_rowsums(
    encoder: &Encoder<'_>,
    x: &Buffer,
    residual: &Buffer,
    weight: &Buffer,
    out_half: &Buffer,
    row_sums: &Buffer,
    width: usize,
    rows: usize,
    eps: f32,
) -> Result<(), GpuError> {
    let padded_rows = skinny_padded_rows(rows);
    check_skinny_f16_activation_buffers(rows, width, padded_rows, out_half, row_sums)?;
    let x_bytes = rows
        .checked_mul(width)
        .and_then(|n| n.checked_mul(size_of::<f32>()))
        .ok_or_else(|| GpuError::Encode("add_rmsnorm_to_f16_rowsums x overflow".into()))?;
    let w_bytes = width
        .checked_mul(size_of::<f32>())
        .ok_or_else(|| GpuError::Encode("add_rmsnorm_to_f16_rowsums weight overflow".into()))?;
    for (buf, needed, label) in [
        (x, x_bytes, "x"),
        (residual, x_bytes, "residual"),
        (weight, w_bytes, "weight"),
    ] {
        if !buf.span.start().is_multiple_of(16) || buf.len() < needed {
            return Err(GpuError::Encode(format!(
                "add_rmsnorm_to_f16_rowsums {label} buffer invalid"
            )));
        }
    }
    encoder.bind(0, x);
    encoder.bind(1, residual);
    encoder.bind(2, weight);
    encoder.bind(3, out_half);
    encoder.bind(4, row_sums);
    encoder.set_u32x3(5, [width as u32, rows as u32, padded_rows as u32]);
    encoder.set_f32(6, eps);
    encoder.dispatch_threadgroups(
        ADD_RMSNORM_TO_F16_ROWSUMS_KERNEL,
        padded_rows,
        1,
        rmsnorm_lanes(width),
    )
}

/// Fused in-place FP32 `x += sum_{s=0..3} partials[s]` + FP32 RMSNorm writing
/// padded `[padded_rows, width]` FP16 and per-group FP32 `row_sums`.
#[allow(clippy::too_many_arguments)]
pub fn encode_add_rmsnorm_splitk4_to_f16_rowsums(
    encoder: &Encoder<'_>,
    x: &Buffer,
    partials: &Buffer,
    weight: &Buffer,
    out_half: &Buffer,
    row_sums: &Buffer,
    width: usize,
    rows: usize,
    eps: f32,
) -> Result<(), GpuError> {
    let padded_rows = skinny_padded_rows(rows);
    check_skinny_f16_activation_buffers(rows, width, padded_rows, out_half, row_sums)?;
    let x_bytes = rows
        .checked_mul(width)
        .and_then(|n| n.checked_mul(size_of::<f32>()))
        .ok_or_else(|| GpuError::Encode("add_rmsnorm_splitk4 x overflow".into()))?;
    let p_bytes = x_bytes
        .checked_mul(4)
        .ok_or_else(|| GpuError::Encode("add_rmsnorm_splitk4 partials overflow".into()))?;
    let w_bytes = width
        .checked_mul(size_of::<f32>())
        .ok_or_else(|| GpuError::Encode("add_rmsnorm_splitk4 weight overflow".into()))?;
    for (buf, needed, label) in [
        (x, x_bytes, "x"),
        (partials, p_bytes, "partials"),
        (weight, w_bytes, "weight"),
    ] {
        if !buf.span.start().is_multiple_of(16) || buf.len() < needed {
            return Err(GpuError::Encode(format!(
                "add_rmsnorm_splitk4 {label} buffer invalid"
            )));
        }
    }
    encoder.bind(0, x);
    encoder.bind(1, partials);
    encoder.bind(2, weight);
    encoder.bind(3, out_half);
    encoder.bind(4, row_sums);
    encoder.set_u32x3(5, [width as u32, rows as u32, padded_rows as u32]);
    encoder.set_f32(6, eps);
    encoder.dispatch_threadgroups(
        ADD_RMSNORM_SPLITK4_TO_F16_ROWSUMS_KERNEL,
        padded_rows,
        1,
        rmsnorm_lanes(width),
    )
}

/// Fused in-place FP32 `x[i] += sum_{s=0..3} partials[s * count + i]`.
pub fn encode_add_splitk4(
    encoder: &Encoder<'_>,
    count: usize,
    x: &Buffer,
    partials: &Buffer,
) -> Result<(), GpuError> {
    let x_bytes = count
        .checked_mul(size_of::<f32>())
        .ok_or_else(|| GpuError::Encode("add_splitk4 byte overflow".into()))?;
    let p_bytes = x_bytes
        .checked_mul(4)
        .ok_or_else(|| GpuError::Encode("add_splitk4 partials byte overflow".into()))?;
    if !x.span.start().is_multiple_of(4)
        || x.len() < x_bytes
        || !partials.span.start().is_multiple_of(4)
        || partials.len() < p_bytes
    {
        return Err(GpuError::Encode("add_splitk4 buffer invalid".into()));
    }
    encoder.bind(0, x);
    encoder.bind(1, partials);
    encoder.set_u32(2, count as u32);
    encoder.dispatch(ADD_SPLITK4_KERNEL, count, 1, 1)
}

/// Dispatch 4-slice grid split-K `q4_matmul_skinny_f16_r{1,2}_n2_ks4` writing
/// `[4, rows, out_features]` partials into `partials`.
#[allow(clippy::too_many_arguments)]
pub fn encode_q4_matmul_skinny_f16_ks4(
    encoder: &Encoder<'_>,
    rows: usize,
    out_features: usize,
    in_features: usize,
    x_half: &Buffer,
    row_sums: &Buffer,
    packed: &Buffer,
    scales: &Buffer,
    biases: &Buffer,
    partials: &Buffer,
) -> Result<(), GpuError> {
    let p_bytes = 4usize
        .checked_mul(rows)
        .and_then(|n| n.checked_mul(out_features))
        .and_then(|n| n.checked_mul(size_of::<f32>()))
        .ok_or_else(|| GpuError::Encode("ks4 partials overflow".into()))?;
    if !partials.span.start().is_multiple_of(16) || partials.len() < p_bytes {
        return Err(GpuError::Encode("ks4 partials buffer invalid".into()));
    }
    let dummy_view = encoder.device.buffer_view(partials, 0, p_bytes / 4)?;
    check_q4_weight_and_out_buffers(
        rows,
        out_features,
        in_features,
        packed,
        scales,
        biases,
        &dummy_view,
    )?;
    let padded_rows = skinny_padded_rows(rows);
    check_skinny_f16_activation_buffers(rows, in_features, padded_rows, x_half, row_sums)?;
    let kernel = if rows <= 8 {
        "q4_matmul_skinny_f16_r1_n2_ks4"
    } else {
        "q4_matmul_skinny_f16_r2_n2_ks4"
    };
    encoder.bind(0, x_half);
    encoder.bind(1, row_sums);
    encoder.bind(2, packed);
    encoder.bind(3, scales);
    encoder.bind(4, biases);
    encoder.bind(5, partials);
    encoder.set_u32x3(6, [rows as u32, out_features as u32, in_features as u32]);
    encoder.dispatch_threadgroups(kernel, out_features.div_ceil(16), 4, Q4_SKINNY_LANES)
}

/// Dispatch `q4_matmul_skinny_f16_*` with an explicit `nt_override` (`1`, `2`, or `4`),
/// or `None` for default geometry selection (`NT = 1` for `<= 1024`, `NT = 4` for wide).
#[allow(clippy::too_many_arguments)]
pub fn encode_q4_matmul_skinny_f16_nt(
    encoder: &Encoder<'_>,
    rows: usize,
    out_features: usize,
    in_features: usize,
    nt_override: Option<usize>,
    x_half: &Buffer,
    row_sums: &Buffer,
    packed: &Buffer,
    scales: &Buffer,
    biases: &Buffer,
    out: &Buffer,
) -> Result<(), GpuError> {
    let padded_rows = skinny_padded_rows(rows);
    check_skinny_f16_activation_buffers(rows, in_features, padded_rows, x_half, row_sums)?;
    check_q4_weight_and_out_buffers(rows, out_features, in_features, packed, scales, biases, out)?;
    let nt = nt_override.unwrap_or(if out_features <= Q4_SKINNY_NARROW_MAX_OUTPUT {
        1
    } else if rows <= 8
        && encoder
            .device()
            .max_threads_per_threadgroup("q4_matmul_skinny_f16_r1_n2_s8")
            .is_some_and(|m| m >= 256)
        && (encoder.supports_tensor_matmul() || out_features <= 8192)
    {
        82
    } else {
        2
    });
    let (kernel, rt, cols_per_tg, groups_y, threads) = match (rows <= 8, nt) {
        (true, 1) => (
            Q4_SKINNY_F16_R1_N1_KERNEL,
            1usize,
            8usize,
            rows.div_ceil(8),
            Q4_SKINNY_LANES,
        ),
        (true, 2) => (
            Q4_SKINNY_F16_R1_N2_KERNEL,
            1usize,
            16usize,
            rows.div_ceil(8),
            Q4_SKINNY_LANES,
        ),
        (true, 4) => (
            Q4_SKINNY_F16_R1_KERNEL,
            1usize,
            32usize,
            rows.div_ceil(8),
            Q4_SKINNY_LANES,
        ),
        (true, 82) => (
            "q4_matmul_skinny_f16_r1_n2_s8",
            1usize,
            16usize,
            rows.div_ceil(8),
            256usize,
        ),
        (true, 42) => (
            "q4_matmul_skinny_f16_r1_n2_ks4",
            1usize,
            16usize,
            4usize,
            Q4_SKINNY_LANES,
        ),
        (false, 1) => (
            Q4_SKINNY_F16_R2_N1_KERNEL,
            2usize,
            8usize,
            rows.div_ceil(16),
            Q4_SKINNY_LANES,
        ),
        (false, 2) => (
            Q4_SKINNY_F16_R2_N2_KERNEL,
            2usize,
            16usize,
            rows.div_ceil(16),
            Q4_SKINNY_LANES,
        ),
        (false, 4) => (
            Q4_SKINNY_F16_R2_KERNEL,
            2usize,
            32usize,
            rows.div_ceil(16),
            Q4_SKINNY_LANES,
        ),
        (false, 42) => (
            "q4_matmul_skinny_f16_r2_n2_ks4",
            2usize,
            16usize,
            4usize,
            Q4_SKINNY_LANES,
        ),
        _ => {
            return Err(GpuError::Encode(format!(
                "unsupported q4_matmul_skinny_f16 nt={nt}"
            )));
        }
    };
    let _ = rt;
    let groups_x = out_features.div_ceil(cols_per_tg);
    encoder.bind(0, x_half);
    encoder.bind(1, row_sums);
    encoder.bind(2, packed);
    encoder.bind(3, scales);
    encoder.bind(4, biases);
    encoder.bind(5, out);
    encoder.set_u32x3(6, [rows as u32, out_features as u32, in_features as u32]);
    encoder.dispatch_threadgroups(kernel, groups_x, groups_y, threads)
}

/// Dispatch `q4_matmul_skinny_f16_*` on pre-converted `(x_half, row_sums)`.
#[allow(clippy::too_many_arguments)]
pub fn encode_q4_matmul_skinny_f16(
    encoder: &Encoder<'_>,
    rows: usize,
    out_features: usize,
    in_features: usize,
    x_half: &Buffer,
    row_sums: &Buffer,
    packed: &Buffer,
    scales: &Buffer,
    biases: &Buffer,
    out: &Buffer,
) -> Result<(), GpuError> {
    encode_q4_matmul_skinny_f16_nt(
        encoder,
        rows,
        out_features,
        in_features,
        None,
        x_half,
        row_sums,
        packed,
        scales,
        biases,
        out,
    )
}

/// Dispatch fused two-output wide `q4_matmul_skinny_f16_fused2_*` (`NT = 4`)
/// sharing `(x_half, row_sums)`.
#[allow(clippy::too_many_arguments)]
pub fn encode_q4_matmul_skinny_f16_fused2(
    encoder: &Encoder<'_>,
    rows: usize,
    out0_features: usize,
    out1_features: usize,
    in_features: usize,
    x_half: &Buffer,
    row_sums: &Buffer,
    packed0: &Buffer,
    scales0: &Buffer,
    biases0: &Buffer,
    out0: &Buffer,
    packed1: &Buffer,
    scales1: &Buffer,
    biases1: &Buffer,
    out1: &Buffer,
) -> Result<(), GpuError> {
    let padded_rows = skinny_padded_rows(rows);
    check_skinny_f16_activation_buffers(rows, in_features, padded_rows, x_half, row_sums)?;
    check_q4_weight_and_out_buffers(
        rows,
        out0_features,
        in_features,
        packed0,
        scales0,
        biases0,
        out0,
    )?;
    check_q4_weight_and_out_buffers(
        rows,
        out1_features,
        in_features,
        packed1,
        scales1,
        biases1,
        out1,
    )?;
    let (kernel, rt, threads) = if rows <= 8 {
        if encoder.supports_tensor_matmul()
            && encoder
                .device()
                .max_threads_per_threadgroup("q4_matmul_skinny_f16_fused2_r1_s8")
                .is_some_and(|m| m >= 256)
        {
            ("q4_matmul_skinny_f16_fused2_r1_s8", 1usize, 256usize)
        } else {
            (Q4_SKINNY_F16_FUSED2_R1_KERNEL, 1usize, Q4_SKINNY_LANES)
        }
    } else {
        (Q4_SKINNY_F16_FUSED2_R2_KERNEL, 2usize, Q4_SKINNY_LANES)
    };
    let groups_x = out0_features.div_ceil(16) + out1_features.div_ceil(16);
    let groups_y = rows.div_ceil(8 * rt);
    encoder.bind(0, x_half);
    encoder.bind(1, row_sums);
    encoder.bind(2, packed0);
    encoder.bind(3, scales0);
    encoder.bind(4, biases0);
    encoder.bind(5, out0);
    encoder.bind(6, packed1);
    encoder.bind(7, scales1);
    encoder.bind(8, biases1);
    encoder.bind(9, out1);
    encoder.set_u32x4(
        10,
        [
            rows as u32,
            out0_features as u32,
            out1_features as u32,
            in_features as u32,
        ],
    );
    encoder.dispatch_threadgroups(kernel, groups_x, groups_y, threads)
}

/// Dispatch fused three-output wide `q4_matmul_skinny_f16_fused3_*` (`NT = 4`)
/// sharing `(x_half, row_sums)`.
#[allow(clippy::too_many_arguments)]
pub fn encode_q4_matmul_skinny_f16_fused3(
    encoder: &Encoder<'_>,
    rows: usize,
    out0_features: usize,
    out1_features: usize,
    out2_features: usize,
    in_features: usize,
    x_half: &Buffer,
    row_sums: &Buffer,
    packed0: &Buffer,
    scales0: &Buffer,
    biases0: &Buffer,
    out0: &Buffer,
    packed1: &Buffer,
    scales1: &Buffer,
    biases1: &Buffer,
    out1: &Buffer,
    packed2: &Buffer,
    scales2: &Buffer,
    biases2: &Buffer,
    out2: &Buffer,
) -> Result<(), GpuError> {
    let padded_rows = skinny_padded_rows(rows);
    check_skinny_f16_activation_buffers(rows, in_features, padded_rows, x_half, row_sums)?;
    check_q4_weight_and_out_buffers(
        rows,
        out0_features,
        in_features,
        packed0,
        scales0,
        biases0,
        out0,
    )?;
    check_q4_weight_and_out_buffers(
        rows,
        out1_features,
        in_features,
        packed1,
        scales1,
        biases1,
        out1,
    )?;
    check_q4_weight_and_out_buffers(
        rows,
        out2_features,
        in_features,
        packed2,
        scales2,
        biases2,
        out2,
    )?;
    let (kernel, rt, threads) = if rows <= 8 {
        if encoder.supports_tensor_matmul()
            && encoder
                .device()
                .max_threads_per_threadgroup("q4_matmul_skinny_f16_fused3_r1_s8")
                .is_some_and(|m| m >= 256)
        {
            ("q4_matmul_skinny_f16_fused3_r1_s8", 1usize, 256usize)
        } else {
            (Q4_SKINNY_F16_FUSED3_R1_KERNEL, 1usize, Q4_SKINNY_LANES)
        }
    } else {
        (Q4_SKINNY_F16_FUSED3_R2_KERNEL, 2usize, Q4_SKINNY_LANES)
    };
    let groups_x =
        out0_features.div_ceil(16) + out1_features.div_ceil(16) + out2_features.div_ceil(16);
    let groups_y = rows.div_ceil(8 * rt);
    encoder.bind(0, x_half);
    encoder.bind(1, row_sums);
    encoder.bind(2, packed0);
    encoder.bind(3, scales0);
    encoder.bind(4, biases0);
    encoder.bind(5, out0);
    encoder.bind(6, packed1);
    encoder.bind(7, scales1);
    encoder.bind(8, biases1);
    encoder.bind(9, out1);
    encoder.bind(10, packed2);
    encoder.bind(11, scales2);
    encoder.bind(12, biases2);
    encoder.bind(13, out2);
    encoder.set_u32x4(
        14,
        [
            rows as u32,
            out0_features as u32,
            out1_features as u32,
            out2_features as u32,
        ],
    );
    encoder.set_u32(15, in_features as u32);
    encoder.dispatch_threadgroups(kernel, groups_x, groups_y, threads)
}

/// Dispatch fused narrow two-output grid split-K (`q4_matmul_skinny_f16_ab_splitk_*`
/// + `q4_matmul_skinny_ab_reduce`) sharing `(x_half, row_sums)`.
#[allow(clippy::too_many_arguments)]
pub fn encode_q4_matmul_skinny_f16_ab_splitk(
    encoder: &Encoder<'_>,
    rows: usize,
    out0_features: usize,
    out1_features: usize,
    in_features: usize,
    x_half: &Buffer,
    row_sums: &Buffer,
    packed0: &Buffer,
    scales0: &Buffer,
    biases0: &Buffer,
    packed1: &Buffer,
    scales1: &Buffer,
    biases1: &Buffer,
    partials: &Buffer,
    out0: &Buffer,
    out1: &Buffer,
) -> Result<(), GpuError> {
    let padded_rows = skinny_padded_rows(rows);
    check_skinny_f16_activation_buffers(rows, in_features, padded_rows, x_half, row_sums)?;
    check_q4_weight_and_out_buffers(
        rows,
        out0_features,
        in_features,
        packed0,
        scales0,
        biases0,
        out0,
    )?;
    check_q4_weight_and_out_buffers(
        rows,
        out1_features,
        in_features,
        packed1,
        scales1,
        biases1,
        out1,
    )?;
    let ks = (in_features / Q4_GROUP).clamp(1, Q4_SKINNY_AB_SPLIT_K);
    let r_pad = if rows <= 8 { 8usize } else { 16usize };
    let gx0 = out0_features.div_ceil(8) * 8;
    let gx1 = out1_features.div_ceil(8) * 8;
    let needed_partials = ks
        .checked_mul(r_pad)
        .and_then(|n| n.checked_mul(gx0 + gx1))
        .and_then(|n| n.checked_mul(size_of::<f32>()))
        .ok_or_else(|| GpuError::Encode("ab_splitk partials byte span overflow".into()))?;
    if !partials.span.start().is_multiple_of(4) || partials.len() < needed_partials {
        return Err(GpuError::Encode(format!(
            "ab_splitk partials buffer invalid (len={}, offset={}, needed={needed_partials})",
            partials.len(),
            partials.span.start()
        )));
    }
    let split_kernel = if rows <= 8 {
        Q4_SKINNY_F16_AB_SPLITK_R1_KERNEL
    } else {
        Q4_SKINNY_F16_AB_SPLITK_R2_KERNEL
    };
    let tiles_x = out0_features.div_ceil(8) + out1_features.div_ceil(8);
    encoder.bind(0, x_half);
    encoder.bind(1, row_sums);
    encoder.bind(2, packed0);
    encoder.bind(3, scales0);
    encoder.bind(4, biases0);
    encoder.bind(5, packed1);
    encoder.bind(6, scales1);
    encoder.bind(7, biases1);
    encoder.bind(8, partials);
    encoder.set_u32x4(
        9,
        [
            rows as u32,
            out0_features as u32,
            out1_features as u32,
            in_features as u32,
        ],
    );
    encoder.set_u32(10, ks as u32);
    encoder.dispatch_threadgroups(split_kernel, tiles_x, ks, SKINNY_AB_SPLITK_LANES)?;
    encoder.memory_barrier_buffers();

    let total_elems = rows * (out0_features + out1_features);
    encoder.bind(0, partials);
    encoder.bind(1, out0);
    encoder.bind(2, out1);
    encoder.set_u32x4(
        3,
        [
            rows as u32,
            out0_features as u32,
            out1_features as u32,
            ks as u32,
        ],
    );
    encoder.dispatch_threadgroups(
        Q4_SKINNY_AB_REDUCE_KERNEL,
        total_elems.div_ceil(SKINNY_AB_REDUCE_LANES),
        1,
        SKINNY_AB_REDUCE_LANES,
    )
}

/// 128-thread (`NT = 1, S = 4`) `Q8G64` skinny HMMA on pre-converted `(x_half, row_sums)`.
pub const Q8_SKINNY_F16_R1_N1_S4_KERNEL: &str = "q8_matmul_skinny_f16_r1_n1_s4";
/// 128-thread (`NT = 2, S = 4`) `Q8G64` skinny HMMA on pre-converted `(x_half, row_sums)`.
pub const Q8_SKINNY_F16_R1_N2_S4_KERNEL: &str = "q8_matmul_skinny_f16_r1_n2_s4";
/// 256-thread (`NT = 2, S = 8`) `Q8G64` skinny HMMA on pre-converted `(x_half, row_sums)`.
pub const Q8_SKINNY_F16_R1_N2_S8_KERNEL: &str = "q8_matmul_skinny_f16_r1_n2_s8";
/// 4-slice grid Split-K (`NT = 2, S = 4, KS = 4`) `Q8G64` skinny HMMA partials kernel.
pub const Q8_SKINNY_F16_R1_N2_KS4_KERNEL: &str = "q8_matmul_skinny_f16_r1_n2_ks4";
/// Exact `[KS, rows, out_features]` Split-K reduction kernel for `Q8G64` skinny HMMA.
pub const Q8_SKINNY_SPLITK_REDUCE_KERNEL: &str = "q8_matmul_skinny_splitk_reduce";
/// Fused 2-output (`NT = 1, S = 4`) `Q8G64` skinny HMMA sharing `(x_half, row_sums)`.
pub const Q8_SKINNY_F16_FUSED2_R1_N1_S4_KERNEL: &str = "q8_matmul_skinny_f16_fused2_r1_n1_s4";
/// Fused 3-output (`NT = 1, S = 4`) `Q8G64` skinny HMMA sharing `(x_half, row_sums)`.
pub const Q8_SKINNY_F16_FUSED3_R1_N1_S4_KERNEL: &str = "q8_matmul_skinny_f16_fused3_r1_n1_s4";

/// All `Q8G64` pre-converted `(x_half, row_sums)` skinny HMMA kernels.
pub const Q8_SKINNY_F16_KERNELS: &[&str] = &[
    Q8_SKINNY_F16_R1_N1_S4_KERNEL,
    Q8_SKINNY_F16_R1_N2_S4_KERNEL,
    Q8_SKINNY_F16_R1_N2_S8_KERNEL,
    Q8_SKINNY_F16_R1_N2_KS4_KERNEL,
    Q8_SKINNY_SPLITK_REDUCE_KERNEL,
    Q8_SKINNY_F16_FUSED2_R1_N1_S4_KERNEL,
    Q8_SKINNY_F16_FUSED3_R1_N1_S4_KERNEL,
];

#[allow(clippy::too_many_arguments)]
fn check_q8_weight_and_out_buffers_labeled(
    op: &str,
    rows: usize,
    out_features: usize,
    in_features: usize,
    packed: &Buffer,
    scales: &Buffer,
    biases: &Buffer,
    out: &Buffer,
) -> Result<(), GpuError> {
    let required = q8_required_bytes(rows, out_features, in_features)?;
    for ((buf, req), (label, alignment)) in [
        (packed, required[1]),
        (scales, required[2]),
        (biases, required[3]),
        (out, required[4]),
    ]
    .into_iter()
    .zip([
        ("packed", 16usize),
        ("scales", 2),
        ("biases", 2),
        ("out", 4),
    ]) {
        if !buf.span.start().is_multiple_of(alignment) {
            return Err(GpuError::Encode(format!(
                "{op} {label} needs a {alignment}-byte aligned offset"
            )));
        }
        Range::check(0, req, buf.span.len())?;
    }
    Ok(())
}

fn check_q8_weight_and_out_buffers(
    rows: usize,
    out_features: usize,
    in_features: usize,
    packed: &Buffer,
    scales: &Buffer,
    biases: &Buffer,
    out: &Buffer,
) -> Result<(), GpuError> {
    check_q8_weight_and_out_buffers_labeled(
        "q8_matmul_skinny_f16",
        rows,
        out_features,
        in_features,
        packed,
        scales,
        biases,
        out,
    )
}

#[allow(clippy::too_many_arguments)]
pub(super) fn check_q8_tensor_buffers(
    op: &str,
    shape: TensorMatmulShape,
    min_x_half_rows: usize,
    x_half: &Buffer,
    packed: &Buffer,
    scales: &Buffer,
    biases: &Buffer,
    out: &Buffer,
) -> Result<(), GpuError> {
    check_q8_weight_and_out_buffers_labeled(
        op,
        shape.rows,
        shape.out_features,
        shape.in_features,
        packed,
        scales,
        biases,
        out,
    )?;
    if !x_half.span.start().is_multiple_of(size_of::<u16>()) {
        return Err(GpuError::Encode(format!(
            "{op} x_half needs a 2-byte aligned offset"
        )));
    }
    let min_x_half_bytes =
        q68_plane_bytes(min_x_half_rows, shape.in_features, size_of::<u16>(), op)?;
    Range::check(0, min_x_half_bytes, x_half.span.len())?;
    Ok(())
}

/// Dispatch 4-slice grid Split-K `q8_matmul_skinny_f16_r1_n2_ks4` (`1 <= rows <= 8`)
/// writing `[4, rows, out_features]` partials into `partials`, followed by exact
/// `q8_matmul_skinny_splitk_reduce` into `out`.
#[allow(clippy::too_many_arguments)]
pub fn encode_q8_matmul_skinny_f16_ks4(
    encoder: &Encoder<'_>,
    rows: usize,
    out_features: usize,
    in_features: usize,
    x_half: &Buffer,
    row_sums: &Buffer,
    packed: &Buffer,
    scales: &Buffer,
    biases: &Buffer,
    partials: &Buffer,
    out: &Buffer,
) -> Result<(), GpuError> {
    if rows == 0 || rows > 8 {
        return Err(GpuError::Encode(format!(
            "encode_q8_matmul_skinny_f16_ks4 requires 1..=8 rows, got {rows}"
        )));
    }
    let padded_rows = skinny_padded_rows(rows);
    check_skinny_f16_activation_buffers(rows, in_features, padded_rows, x_half, row_sums)?;
    check_q8_weight_and_out_buffers(rows, out_features, in_features, packed, scales, biases, out)?;
    let p_bytes = 4usize
        .checked_mul(rows)
        .and_then(|n| n.checked_mul(out_features))
        .and_then(|n| n.checked_mul(size_of::<f32>()))
        .ok_or_else(|| GpuError::Encode("q8 ks4 partials overflow".into()))?;
    if !partials.span.start().is_multiple_of(4) || partials.len() < p_bytes {
        return Err(GpuError::Encode(format!(
            "q8 ks4 partials buffer invalid (len={}, offset={}, needed={p_bytes})",
            partials.len(),
            partials.span.start()
        )));
    }

    encoder.bind(0, x_half);
    encoder.bind(1, row_sums);
    encoder.bind(2, packed);
    encoder.bind(3, scales);
    encoder.bind(4, biases);
    encoder.bind(5, partials);
    encoder.set_u32x3(6, [rows as u32, out_features as u32, in_features as u32]);
    encoder.dispatch_threadgroups(
        Q8_SKINNY_F16_R1_N2_KS4_KERNEL,
        out_features.div_ceil(16),
        4,
        Q4_SKINNY_LANES,
    )?;
    encoder.memory_barrier_buffers();

    let total_elems = rows * out_features;
    encoder.bind(0, partials);
    encoder.bind(1, out);
    encoder.set_u32x3(2, [rows as u32, out_features as u32, 4u32]);
    encoder.dispatch_threadgroups(
        Q8_SKINNY_SPLITK_REDUCE_KERNEL,
        total_elems.div_ceil(SKINNY_AB_REDUCE_LANES),
        1,
        SKINNY_AB_REDUCE_LANES,
    )
}

/// Dispatch `q8_matmul_skinny_f16_*` (`1 <= rows <= 16`) with an explicit `nt_override`
/// (`1` -> `n1_s4`, `2` -> `n2_s4`, `82` -> `n2_s8`), or `None` for shape-adaptive selection.
#[allow(clippy::too_many_arguments)]
pub fn encode_q8_matmul_skinny_f16_nt(
    encoder: &Encoder<'_>,
    rows: usize,
    out_features: usize,
    in_features: usize,
    nt_override: Option<usize>,
    x_half: &Buffer,
    row_sums: &Buffer,
    packed: &Buffer,
    scales: &Buffer,
    biases: &Buffer,
    out: &Buffer,
) -> Result<(), GpuError> {
    if rows == 0 || rows > 16 {
        return Err(GpuError::Encode(format!(
            "encode_q8_matmul_skinny_f16_nt requires 1..=16 rows, got {rows}"
        )));
    }
    let padded_rows = skinny_padded_rows(rows);
    check_skinny_f16_activation_buffers(rows, in_features, padded_rows, x_half, row_sums)?;
    check_q8_weight_and_out_buffers(rows, out_features, in_features, packed, scales, biases, out)?;

    let nt = nt_override.unwrap_or(if in_features < 2048 || out_features <= 4096 {
        1
    } else if out_features >= 16_384
        && encoder
            .device()
            .max_threads_per_threadgroup(Q8_SKINNY_F16_R1_N2_S8_KERNEL)
            .is_some_and(|m| m >= 256)
    {
        82
    } else {
        2
    });

    let (kernel, cols_per_tg, threads) = match nt {
        1 => (Q8_SKINNY_F16_R1_N1_S4_KERNEL, 8usize, Q4_SKINNY_LANES),
        2 => (Q8_SKINNY_F16_R1_N2_S4_KERNEL, 16usize, Q4_SKINNY_LANES),
        82 => (Q8_SKINNY_F16_R1_N2_S8_KERNEL, 16usize, 256usize),
        _ => {
            return Err(GpuError::Encode(format!(
                "unsupported q8_matmul_skinny_f16 nt={nt}"
            )));
        }
    };

    encoder.bind(0, x_half);
    encoder.bind(1, row_sums);
    encoder.bind(2, packed);
    encoder.bind(3, scales);
    encoder.bind(4, biases);
    encoder.bind(5, out);
    encoder.set_u32x3(6, [rows as u32, out_features as u32, in_features as u32]);
    encoder.dispatch_threadgroups(
        kernel,
        out_features.div_ceil(cols_per_tg),
        rows.div_ceil(8),
        threads,
    )
}

/// Dispatch shape-adaptive `q8_matmul_skinny_f16_*` on pre-converted `(x_half, row_sums)`,
/// automatically selecting 4-slice Split-K (`ks4` + `splitk_reduce`) for deep-K or narrow-deep
/// projections (`(in_features >= 16384 && out_features <= 4096) || (in_features >= 4096 && out_features <= 512)`)
/// when `partials` is provided.
#[allow(clippy::too_many_arguments)]
pub fn encode_q8_matmul_skinny_f16(
    encoder: &Encoder<'_>,
    rows: usize,
    out_features: usize,
    in_features: usize,
    x_half: &Buffer,
    row_sums: &Buffer,
    packed: &Buffer,
    scales: &Buffer,
    biases: &Buffer,
    partials: Option<&Buffer>,
    out: &Buffer,
) -> Result<(), GpuError> {
    if rows <= 8
        && ((in_features >= 16_384 && out_features <= 4096)
            || (in_features >= 4096 && out_features <= 512))
        && encoder
            .device
            .pipelines
            .contains_key(Q8_SKINNY_F16_R1_N2_KS4_KERNEL)
        && encoder
            .device
            .pipelines
            .contains_key(Q8_SKINNY_SPLITK_REDUCE_KERNEL)
    {
        if let Some(part_buf) = partials {
            let needed = 4usize
                .saturating_mul(rows)
                .saturating_mul(out_features)
                .saturating_mul(size_of::<f32>());
            if part_buf.len() >= needed && part_buf.span.start().is_multiple_of(4) {
                return encode_q8_matmul_skinny_f16_ks4(
                    encoder,
                    rows,
                    out_features,
                    in_features,
                    x_half,
                    row_sums,
                    packed,
                    scales,
                    biases,
                    part_buf,
                    out,
                );
            }
        }
    }
    encode_q8_matmul_skinny_f16_nt(
        encoder,
        rows,
        out_features,
        in_features,
        None,
        x_half,
        row_sums,
        packed,
        scales,
        biases,
        out,
    )
}

/// Dispatch fused two-output `q8_matmul_skinny_f16_fused2_r1_n1_s4` (`NT = 1, S = 4`)
/// sharing pre-converted `(x_half, row_sums)`.
#[allow(clippy::too_many_arguments)]
pub fn encode_q8_matmul_skinny_f16_fused2(
    encoder: &Encoder<'_>,
    rows: usize,
    out0_features: usize,
    out1_features: usize,
    in_features: usize,
    x_half: &Buffer,
    row_sums: &Buffer,
    packed0: &Buffer,
    scales0: &Buffer,
    biases0: &Buffer,
    out0: &Buffer,
    packed1: &Buffer,
    scales1: &Buffer,
    biases1: &Buffer,
    out1: &Buffer,
) -> Result<(), GpuError> {
    if rows == 0 || rows > 16 {
        return Err(GpuError::Encode(format!(
            "encode_q8_matmul_skinny_f16_fused2 requires 1..=16 rows, got {rows}"
        )));
    }
    let padded_rows = skinny_padded_rows(rows);
    check_skinny_f16_activation_buffers(rows, in_features, padded_rows, x_half, row_sums)?;
    check_q8_weight_and_out_buffers(
        rows,
        out0_features,
        in_features,
        packed0,
        scales0,
        biases0,
        out0,
    )?;
    check_q8_weight_and_out_buffers(
        rows,
        out1_features,
        in_features,
        packed1,
        scales1,
        biases1,
        out1,
    )?;
    let groups_x = out0_features.div_ceil(8) + out1_features.div_ceil(8);
    let groups_y = rows.div_ceil(8);
    encoder.bind(0, x_half);
    encoder.bind(1, row_sums);
    encoder.bind(2, packed0);
    encoder.bind(3, scales0);
    encoder.bind(4, biases0);
    encoder.bind(5, out0);
    encoder.bind(6, packed1);
    encoder.bind(7, scales1);
    encoder.bind(8, biases1);
    encoder.bind(9, out1);
    encoder.set_u32x4(
        10,
        [
            rows as u32,
            out0_features as u32,
            out1_features as u32,
            in_features as u32,
        ],
    );
    encoder.dispatch_threadgroups(
        Q8_SKINNY_F16_FUSED2_R1_N1_S4_KERNEL,
        groups_x,
        groups_y,
        Q4_SKINNY_LANES,
    )
}

/// Dispatch fused three-output `q8_matmul_skinny_f16_fused3_r1_n1_s4` (`NT = 1, S = 4`)
/// sharing pre-converted `(x_half, row_sums)`.
#[allow(clippy::too_many_arguments)]
pub fn encode_q8_matmul_skinny_f16_fused3(
    encoder: &Encoder<'_>,
    rows: usize,
    out0_features: usize,
    out1_features: usize,
    out2_features: usize,
    in_features: usize,
    x_half: &Buffer,
    row_sums: &Buffer,
    packed0: &Buffer,
    scales0: &Buffer,
    biases0: &Buffer,
    out0: &Buffer,
    packed1: &Buffer,
    scales1: &Buffer,
    biases1: &Buffer,
    out1: &Buffer,
    packed2: &Buffer,
    scales2: &Buffer,
    biases2: &Buffer,
    out2: &Buffer,
) -> Result<(), GpuError> {
    if rows == 0 || rows > 16 {
        return Err(GpuError::Encode(format!(
            "encode_q8_matmul_skinny_f16_fused3 requires 1..=16 rows, got {rows}"
        )));
    }
    let padded_rows = skinny_padded_rows(rows);
    check_skinny_f16_activation_buffers(rows, in_features, padded_rows, x_half, row_sums)?;
    check_q8_weight_and_out_buffers(
        rows,
        out0_features,
        in_features,
        packed0,
        scales0,
        biases0,
        out0,
    )?;
    check_q8_weight_and_out_buffers(
        rows,
        out1_features,
        in_features,
        packed1,
        scales1,
        biases1,
        out1,
    )?;
    check_q8_weight_and_out_buffers(
        rows,
        out2_features,
        in_features,
        packed2,
        scales2,
        biases2,
        out2,
    )?;
    let groups_x =
        out0_features.div_ceil(8) + out1_features.div_ceil(8) + out2_features.div_ceil(8);
    let groups_y = rows.div_ceil(8);
    encoder.bind(0, x_half);
    encoder.bind(1, row_sums);
    encoder.bind(2, packed0);
    encoder.bind(3, scales0);
    encoder.bind(4, biases0);
    encoder.bind(5, out0);
    encoder.bind(6, packed1);
    encoder.bind(7, scales1);
    encoder.bind(8, biases1);
    encoder.bind(9, out1);
    encoder.bind(10, packed2);
    encoder.bind(11, scales2);
    encoder.bind(12, biases2);
    encoder.bind(13, out2);
    encoder.set_u32x4(
        14,
        [
            rows as u32,
            out0_features as u32,
            out1_features as u32,
            out2_features as u32,
        ],
    );
    encoder.set_u32(15, in_features as u32);
    encoder.dispatch_threadgroups(
        Q8_SKINNY_F16_FUSED3_R1_N1_S4_KERNEL,
        groups_x,
        groups_y,
        Q4_SKINNY_LANES,
    )
}

/// 128-thread (`NT = 1, S = 4`) `Q6G64` skinny HMMA on pre-converted `(x_half, row_sums)`.
pub const Q6_SKINNY_F16_R1_N1_S4_KERNEL: &str = "q6_matmul_skinny_f16_r1_n1_s4";
/// 128-thread (`NT = 2, S = 4`) `Q6G64` skinny HMMA on pre-converted `(x_half, row_sums)`.
pub const Q6_SKINNY_F16_R1_N2_S4_KERNEL: &str = "q6_matmul_skinny_f16_r1_n2_s4";
/// 256-thread (`NT = 2, S = 8`) `Q6G64` skinny HMMA on pre-converted `(x_half, row_sums)`.
pub const Q6_SKINNY_F16_R1_N2_S8_KERNEL: &str = "q6_matmul_skinny_f16_r1_n2_s8";
/// 4-slice grid Split-K (`NT = 2, S = 4, KS = 4`) `Q6G64` skinny HMMA partials kernel.
pub const Q6_SKINNY_F16_R1_N2_KS4_KERNEL: &str = "q6_matmul_skinny_f16_r1_n2_ks4";
/// Exact `[KS, rows, out_features]` Split-K reduction kernel for `Q6G64` / `Q8G64` skinny HMMA.
pub const Q68_SKINNY_REDUCE_F32_KERNEL: &str = "q68_skinny_reduce_f32";

/// All `Q6G64` pre-converted `(x_half, row_sums)` skinny HMMA kernels.
pub const Q6_SKINNY_F16_KERNELS: &[&str] = &[
    Q6_SKINNY_F16_R1_N1_S4_KERNEL,
    Q6_SKINNY_F16_R1_N2_S4_KERNEL,
    Q6_SKINNY_F16_R1_N2_S8_KERNEL,
    Q6_SKINNY_F16_R1_N2_KS4_KERNEL,
    Q68_SKINNY_REDUCE_F32_KERNEL,
];

fn check_q6_weight_and_out_buffers(
    rows: usize,
    out_features: usize,
    in_features: usize,
    packed: &Buffer,
    scales: &Buffer,
    biases: &Buffer,
    out: &Buffer,
) -> Result<(), GpuError> {
    let required = q6_required_bytes(rows, out_features, in_features)?;
    for ((buf, req), (label, alignment)) in [
        (packed, required[1]),
        (scales, required[2]),
        (biases, required[3]),
        (out, required[4]),
    ]
    .into_iter()
    .zip([("packed", 4usize), ("scales", 2), ("biases", 2), ("out", 4)])
    {
        if !buf.span.start().is_multiple_of(alignment) {
            return Err(GpuError::Encode(format!(
                "q6_matmul_skinny_f16 {label} needs a {alignment}-byte aligned offset"
            )));
        }
        Range::check(0, req, buf.span.len())?;
    }
    Ok(())
}

/// Dispatch 4-slice grid Split-K `q6_matmul_skinny_f16_r1_n2_ks4` (`1 <= rows <= 8`)
/// writing `[4, rows, out_features]` partials into `partials`, followed by exact
/// `q68_skinny_reduce_f32` into `out`.
#[allow(clippy::too_many_arguments)]
pub fn encode_q6_matmul_skinny_f16_ks4(
    encoder: &Encoder<'_>,
    rows: usize,
    out_features: usize,
    in_features: usize,
    x_half: &Buffer,
    row_sums: &Buffer,
    packed: &Buffer,
    scales: &Buffer,
    biases: &Buffer,
    partials: &Buffer,
    out: &Buffer,
) -> Result<(), GpuError> {
    if rows == 0 || rows > 8 {
        return Err(GpuError::Encode(format!(
            "encode_q6_matmul_skinny_f16_ks4 requires 1..=8 rows, got {rows}"
        )));
    }
    let padded_rows = skinny_padded_rows(rows);
    check_skinny_f16_activation_buffers(rows, in_features, padded_rows, x_half, row_sums)?;
    check_q6_weight_and_out_buffers(rows, out_features, in_features, packed, scales, biases, out)?;
    let p_bytes = 4usize
        .checked_mul(rows)
        .and_then(|n| n.checked_mul(out_features))
        .and_then(|n| n.checked_mul(size_of::<f32>()))
        .ok_or_else(|| GpuError::Encode("q6 ks4 partials overflow".into()))?;
    if !partials.span.start().is_multiple_of(4) || partials.len() < p_bytes {
        return Err(GpuError::Encode(format!(
            "q6 ks4 partials buffer invalid (len={}, offset={}, needed={p_bytes})",
            partials.len(),
            partials.span.start()
        )));
    }

    encoder.bind(0, x_half);
    encoder.bind(1, row_sums);
    encoder.bind(2, packed);
    encoder.bind(3, scales);
    encoder.bind(4, biases);
    encoder.bind(5, partials);
    encoder.set_u32x3(6, [rows as u32, out_features as u32, in_features as u32]);
    encoder.dispatch_threadgroups(
        Q6_SKINNY_F16_R1_N2_KS4_KERNEL,
        out_features.div_ceil(16),
        4,
        Q4_SKINNY_LANES,
    )?;
    encoder.memory_barrier_buffers();

    let total_elems = rows * out_features;
    encoder.bind(0, partials);
    encoder.bind(1, out);
    encoder.set_u32x3(2, [rows as u32, out_features as u32, 4u32]);
    encoder.dispatch_threadgroups(
        Q68_SKINNY_REDUCE_F32_KERNEL,
        total_elems.div_ceil(SKINNY_AB_REDUCE_LANES),
        1,
        SKINNY_AB_REDUCE_LANES,
    )
}

/// Dispatch `q6_matmul_skinny_f16_*` (`1 <= rows <= 16`) with an explicit `nt_override`
/// (`1` -> `n1_s4`, `2` -> `n2_s4`, `82` -> `n2_s8`), or `None` for shape-adaptive selection.
#[allow(clippy::too_many_arguments)]
pub fn encode_q6_matmul_skinny_f16_nt(
    encoder: &Encoder<'_>,
    rows: usize,
    out_features: usize,
    in_features: usize,
    nt_override: Option<usize>,
    x_half: &Buffer,
    row_sums: &Buffer,
    packed: &Buffer,
    scales: &Buffer,
    biases: &Buffer,
    out: &Buffer,
) -> Result<(), GpuError> {
    if rows == 0 || rows > 16 {
        return Err(GpuError::Encode(format!(
            "encode_q6_matmul_skinny_f16_nt requires 1..=16 rows, got {rows}"
        )));
    }
    let padded_rows = skinny_padded_rows(rows);
    check_skinny_f16_activation_buffers(rows, in_features, padded_rows, x_half, row_sums)?;
    check_q6_weight_and_out_buffers(rows, out_features, in_features, packed, scales, biases, out)?;

    let nt = nt_override.unwrap_or(if in_features < 2048 || out_features <= 4096 {
        1
    } else if out_features >= 16_384
        && encoder
            .device()
            .max_threads_per_threadgroup(Q6_SKINNY_F16_R1_N2_S8_KERNEL)
            .is_some_and(|m| m >= 256)
    {
        82
    } else {
        2
    });

    let (kernel, cols_per_tg, threads) = match nt {
        1 => (Q6_SKINNY_F16_R1_N1_S4_KERNEL, 8usize, Q4_SKINNY_LANES),
        2 => (Q6_SKINNY_F16_R1_N2_S4_KERNEL, 16usize, Q4_SKINNY_LANES),
        82 => (Q6_SKINNY_F16_R1_N2_S8_KERNEL, 16usize, 256usize),
        _ => {
            return Err(GpuError::Encode(format!(
                "unsupported q6_matmul_skinny_f16 nt={nt}"
            )));
        }
    };

    encoder.bind(0, x_half);
    encoder.bind(1, row_sums);
    encoder.bind(2, packed);
    encoder.bind(3, scales);
    encoder.bind(4, biases);
    encoder.bind(5, out);
    encoder.set_u32x3(6, [rows as u32, out_features as u32, in_features as u32]);
    encoder.dispatch_threadgroups(
        kernel,
        out_features.div_ceil(cols_per_tg),
        rows.div_ceil(8),
        threads,
    )
}

/// Dispatch shape-adaptive `q6_matmul_skinny_f16_*` on pre-converted `(x_half, row_sums)`,
/// automatically selecting 4-slice Split-K (`ks4` + `q68_skinny_reduce_f32`) when `rows <= 8`,
/// `partials` is available, and GPU occupancy benefits (`out_features.div_ceil(16) < 512` or
/// deep-K projections).
#[allow(clippy::too_many_arguments)]
pub fn encode_q6_matmul_skinny_f16(
    encoder: &Encoder<'_>,
    rows: usize,
    out_features: usize,
    in_features: usize,
    x_half: &Buffer,
    row_sums: &Buffer,
    packed: &Buffer,
    scales: &Buffer,
    biases: &Buffer,
    partials: Option<&Buffer>,
    out: &Buffer,
) -> Result<(), GpuError> {
    if rows <= 8
        && (out_features.div_ceil(16) < 512
            || (in_features >= 16_384 && out_features <= 4096)
            || (in_features >= 4096 && out_features <= 512))
        && encoder
            .device
            .pipelines
            .contains_key(Q6_SKINNY_F16_R1_N2_KS4_KERNEL)
        && encoder
            .device
            .pipelines
            .contains_key(Q68_SKINNY_REDUCE_F32_KERNEL)
    {
        if let Some(part_buf) = partials {
            let needed = 4usize
                .saturating_mul(rows)
                .saturating_mul(out_features)
                .saturating_mul(size_of::<f32>());
            if part_buf.len() >= needed && part_buf.span.start().is_multiple_of(4) {
                return encode_q6_matmul_skinny_f16_ks4(
                    encoder,
                    rows,
                    out_features,
                    in_features,
                    x_half,
                    row_sums,
                    packed,
                    scales,
                    biases,
                    part_buf,
                    out,
                );
            }
        }
    }
    encode_q6_matmul_skinny_f16_nt(
        encoder,
        rows,
        out_features,
        in_features,
        None,
        x_half,
        row_sums,
        packed,
        scales,
        biases,
        out,
    )
}

// ---------------------------------------------------------------------------
// 2-Stage Coarse-to-Exact Draft `lm_head` (`Q2G64` -> `Q8G64`)
// ---------------------------------------------------------------------------

pub const QUANTIZE_Q8_G64_TO_Q2_G64_KERNEL: &str = "quantize_q8_g64_to_q2_g64";
pub const Q2_MATMUL_TILE_WINNERS_G64_R1_KERNEL: &str = "q2_matmul_tile_winners_g64_r1";
pub const Q2_MATMUL_TILE_WINNERS_G64_R2_KERNEL: &str = "q2_matmul_tile_winners_g64_r2";
pub const Q2_MATMUL_TILE_WINNERS_G64_R8_KERNEL: &str = "q2_matmul_tile_winners_g64_r8";
pub const Q8_MATMUL_INDEXED_ARGMAX_G64_R1_KERNEL: &str = "q8_matmul_indexed_argmax_g64_r1";
pub const Q8_INDEXED_ARGMAX_FINAL_F32_KERNEL: &str = "q8_indexed_argmax_final_f32";
pub const Q8_MATMUL_INDEXED_ARGMAX_G64_R8_KERNEL: &str = "q8_matmul_indexed_argmax_g64_r8";
pub const Q8_INDEXED_ARGMAX_FINAL_R8_KERNEL: &str = "q8_indexed_argmax_final_r8";
pub const Q8_MATMUL_INDEXED_SCORES_G64_R8_KERNEL: &str = "q8_matmul_indexed_scores_g64_r8";

/// All kernels required by [`Q2DraftLmHead`] (`nn_linear_q6_q8.metal`).
pub const Q2_DRAFT_LM_HEAD_KERNELS: &[&str] = &[
    QUANTIZE_Q8_G64_TO_Q2_G64_KERNEL,
    Q2_MATMUL_TILE_WINNERS_G64_R1_KERNEL,
    Q2_MATMUL_TILE_WINNERS_G64_R2_KERNEL,
    Q2_MATMUL_TILE_WINNERS_G64_R8_KERNEL,
    Q8_MATMUL_INDEXED_ARGMAX_G64_R1_KERNEL,
    Q8_INDEXED_ARGMAX_FINAL_F32_KERNEL,
    Q8_MATMUL_INDEXED_ARGMAX_G64_R8_KERNEL,
    Q8_INDEXED_ARGMAX_FINAL_R8_KERNEL,
    Q8_MATMUL_INDEXED_SCORES_G64_R8_KERNEL,
];

/// Vocabulary tile size (rows per tile) scanned by `q2_matmul_tile_winners_g64_*`.
pub const Q2_DRAFT_VOCAB_TILE_ROWS: usize = 128;

metal_params! {
    /// Mirrors `struct Q2TileWinnerParams` in `crates/metal/kernels/nn_linear_q6_q8.metal`.
    struct Q2TileWinnerParams {
        rows: u32,
        vocab_size: u32,
        in_features: u32,
        candidates_per_tile: u32,
    }
}

metal_params! {
    /// Mirrors `struct Q8IndexedEvalParams` in `crates/metal/kernels/nn_linear_q6_q8.metal`.
    struct Q8IndexedEvalParams {
        rows: u32,
        num_cands: u32,
        in_features: u32,
        vocab_size: u32,
    }
}

metal_params! {
    /// Mirrors `struct Q8IndexedArgmaxFinalParams` in `crates/metal/kernels/nn_linear_q6_q8.metal`.
    struct Q8IndexedArgmaxFinalParams {
        num_groups: u32,
        step_idx: u32,
        rows: u32,
        pad1: u32,
    }
}

/// GPU-resident 2-stage coarse-to-exact draft `lm_head` (`Q2G64` tile winner scan followed by
/// exact `Q8G64` rescore over the winning candidates).
pub struct Q2DraftLmHead {
    pub vocab_size: usize,
    pub in_features: usize,
    pub max_rows: usize,
    pub candidates_per_tile: usize,
    pub num_tiles: usize,
    pub num_candidates: usize,
    pub q2_packed: Buffer,
    pub q2_sb: Buffer,
    pub cand_ids: Buffer,
    pub cand_scores: Buffer,
    pub partial_scores: Buffer,
    pub partial_ids: Buffer,
}

impl Q2DraftLmHead {
    /// Allocate GPU storage for a `Q2G64` draft `lm_head` shadow and stage-2 candidate buffers.
    pub fn allocate(
        device: &Device,
        vocab_size: usize,
        in_features: usize,
        max_rows: usize,
        candidates_per_tile: usize,
    ) -> Result<Self, GpuError> {
        if vocab_size == 0
            || in_features == 0
            || !in_features.is_multiple_of(Q8_GROUP)
            || max_rows == 0
            || !(1..=2).contains(&candidates_per_tile)
        {
            return Err(GpuError::Encode(format!(
                "invalid Q2DraftLmHead geometry vocab={vocab_size} in={in_features} max_rows={max_rows} cand_per_tile={candidates_per_tile}"
            )));
        }
        let groups = in_features / Q8_GROUP;
        let num_tiles = vocab_size.div_ceil(Q2_DRAFT_VOCAB_TILE_ROWS);
        let num_candidates = num_tiles * candidates_per_tile;
        let partial_groups = num_candidates.div_ceil(8);
        Ok(Self {
            vocab_size,
            in_features,
            max_rows,
            candidates_per_tile,
            num_tiles,
            num_candidates,
            q2_packed: device.buffer(vocab_size * groups * 16)?,
            q2_sb: device.buffer(vocab_size * groups * size_of::<u32>())?,
            cand_ids: device.buffer(max_rows * num_candidates * size_of::<u32>())?,
            cand_scores: device.buffer(max_rows * num_candidates * size_of::<f32>())?,
            partial_scores: device.buffer(max_rows * partial_groups * size_of::<f32>())?,
            partial_ids: device.buffer(max_rows * partial_groups * size_of::<u32>())?,
        })
    }

    /// Allocate and convert an existing GPU `Q8G64` `lm_head` into a `Q2DraftLmHead` in one CB.
    #[allow(clippy::too_many_arguments)]
    pub fn from_q8(
        device: &Device,
        q8_packed: &Buffer,
        q8_scales: &Buffer,
        q8_biases: &Buffer,
        vocab_size: usize,
        in_features: usize,
        max_rows: usize,
        candidates_per_tile: usize,
    ) -> Result<Self, GpuError> {
        let head = Self::allocate(
            device,
            vocab_size,
            in_features,
            max_rows,
            candidates_per_tile,
        )?;
        let enc = device.encode()?;
        encode_quantize_q8_to_q2_g64(
            &enc,
            vocab_size,
            in_features,
            q8_packed,
            q8_scales,
            q8_biases,
            &head.q2_packed,
            &head.q2_sb,
        )?;
        enc.finish()?;
        Ok(head)
    }

    /// Total GPU bytes held by the `Q2G64` shadow + scratch buffers.
    pub fn total_bytes(&self) -> usize {
        self.q2_packed.len()
            + self.q2_sb.len()
            + self.cand_ids.len()
            + self.cand_scores.len()
            + self.partial_scores.len()
            + self.partial_ids.len()
    }
}

/// 1-shot GPU converter repacking `Q8G64 [vocab_size, in_features]` into `Q2G64`.
#[allow(clippy::too_many_arguments)]
pub fn encode_quantize_q8_to_q2_g64(
    encoder: &Encoder<'_>,
    vocab_size: usize,
    in_features: usize,
    q8_packed: &Buffer,
    q8_scales: &Buffer,
    q8_biases: &Buffer,
    q2_packed: &Buffer,
    q2_sb: &Buffer,
) -> Result<(), GpuError> {
    if vocab_size == 0 || in_features == 0 || !in_features.is_multiple_of(Q8_GROUP) {
        return Err(GpuError::Encode(
            "quantize_q8_g64_to_q2_g64 requires non-zero vocab_size and 64-aligned in_features"
                .into(),
        ));
    }
    let groups = in_features / Q8_GROUP;
    Range::check(0, vocab_size * in_features, q8_packed.span.len())?;
    Range::check(
        0,
        vocab_size * groups * size_of::<u16>(),
        q8_scales.span.len(),
    )?;
    Range::check(
        0,
        vocab_size * groups * size_of::<u16>(),
        q8_biases.span.len(),
    )?;
    Range::check(0, vocab_size * groups * 16, q2_packed.span.len())?;
    Range::check(0, vocab_size * groups * size_of::<u32>(), q2_sb.span.len())?;
    if !q8_packed.span.start().is_multiple_of(16) || !q2_packed.span.start().is_multiple_of(16) {
        return Err(GpuError::Encode(
            "quantize_q8_g64_to_q2_g64 requires 16-byte aligned q8_packed and q2_packed".into(),
        ));
    }

    let total_groups = vocab_size * groups;
    let total_threads = total_groups * 4;
    let groups_x = total_threads.div_ceil(256);
    encoder.bind(0, q8_packed);
    encoder.bind(1, q8_scales);
    encoder.bind(2, q8_biases);
    encoder.bind(3, q2_packed);
    encoder.bind(4, q2_sb);
    encoder.set_u32x2(5, [vocab_size as u32, in_features as u32]);
    encoder.dispatch_threadgroups(QUANTIZE_Q8_G64_TO_Q2_G64_KERNEL, groups_x, 1, 256)
}

/// 2-stage coarse-to-exact single-row (`M = 1`) draft `lm_head` argmax:
/// scans `Q2G64` tile winners -> rescores winning rows against exact `Q8G64` `lm_head` ->
/// writes exact winning token ID directly to `out_tok_buf[step_idx]`.
#[allow(clippy::too_many_arguments)]
pub fn encode_q2_q8_draft_argmax_r1(
    encoder: &Encoder<'_>,
    draft_head: &Q2DraftLmHead,
    x: &Buffer,
    q8_packed: &Buffer,
    q8_scales: &Buffer,
    q8_biases: &Buffer,
    out_tok_buf: &Buffer,
    step_idx: usize,
) -> Result<(), GpuError> {
    let f32b = size_of::<f32>();
    let u32b = size_of::<u32>();
    Range::check(0, draft_head.in_features * f32b, x.span.len())?;
    Range::check(0, (step_idx + 1) * u32b, out_tok_buf.span.len())?;
    if !x.span.start().is_multiple_of(16) {
        return Err(GpuError::Encode(
            "encode_q2_q8_draft_argmax_r1 requires 16-byte aligned x".into(),
        ));
    }
    let groups = draft_head.in_features / Q8_GROUP;
    Range::check(
        0,
        draft_head.vocab_size * draft_head.in_features,
        q8_packed.span.len(),
    )?;
    Range::check(
        0,
        draft_head.vocab_size * groups * size_of::<u16>(),
        q8_scales.span.len(),
    )?;
    Range::check(
        0,
        draft_head.vocab_size * groups * size_of::<u16>(),
        q8_biases.span.len(),
    )?;

    let s1_params = Q2TileWinnerParams {
        rows: 1,
        vocab_size: draft_head.vocab_size as u32,
        in_features: draft_head.in_features as u32,
        candidates_per_tile: draft_head.candidates_per_tile as u32,
    };
    encoder.bind(0, x);
    encoder.bind(1, &draft_head.q2_packed);
    encoder.bind(2, &draft_head.q2_sb);
    encoder.bind(3, &draft_head.cand_ids);
    encoder.set_bytes(4, s1_params.as_bytes());
    encoder.dispatch_threadgroups(
        Q2_MATMUL_TILE_WINNERS_G64_R1_KERNEL,
        draft_head.num_tiles,
        1,
        256,
    )?;
    encoder.memory_barrier_buffers();

    let rescore_groups = draft_head.num_candidates.div_ceil(8);
    let s2_params = Q8IndexedEvalParams {
        rows: 1,
        num_cands: draft_head.num_candidates as u32,
        in_features: draft_head.in_features as u32,
        vocab_size: draft_head.vocab_size as u32,
    };
    encoder.bind(0, x);
    encoder.bind(1, q8_packed);
    encoder.bind(2, q8_scales);
    encoder.bind(3, q8_biases);
    encoder.bind(4, &draft_head.cand_ids);
    encoder.bind(5, &draft_head.partial_scores);
    encoder.bind(6, &draft_head.partial_ids);
    encoder.set_bytes(7, s2_params.as_bytes());
    encoder.dispatch_threadgroups(
        Q8_MATMUL_INDEXED_ARGMAX_G64_R1_KERNEL,
        rescore_groups,
        1,
        256,
    )?;
    encoder.memory_barrier_buffers();

    let final_params = Q8IndexedArgmaxFinalParams {
        num_groups: rescore_groups as u32,
        step_idx: step_idx as u32,
        rows: 1,
        pad1: 0,
    };
    encoder.bind(0, &draft_head.partial_scores);
    encoder.bind(1, &draft_head.partial_ids);
    encoder.bind(2, out_tok_buf);
    encoder.set_bytes(3, final_params.as_bytes());
    encoder.dispatch_threadgroups(Q8_INDEXED_ARGMAX_FINAL_F32_KERNEL, 1, 1, 256)
}

/// 2-stage coarse-to-exact multi-row (`1 <= rows <= 8`) draft `lm_head` argmax:
/// scans `Q2G64` tile winners -> rescores winning rows against exact `Q8G64` `lm_head` ->
/// writes exact winning token IDs directly to `out_tok_buf[step_idx * rows .. (step_idx + 1) * rows]`.
#[allow(clippy::too_many_arguments)]
pub fn encode_q2_q8_draft_argmax_r8(
    encoder: &Encoder<'_>,
    draft_head: &Q2DraftLmHead,
    rows: usize,
    x: &Buffer,
    q8_packed: &Buffer,
    q8_scales: &Buffer,
    q8_biases: &Buffer,
    out_tok_buf: &Buffer,
    step_idx: usize,
) -> Result<(), GpuError> {
    if rows == 0 || rows > 8 || rows > draft_head.max_rows {
        return Err(GpuError::Encode(format!(
            "encode_q2_q8_draft_argmax_r8 requires rows in 1..={} (<= 8), got {rows}",
            draft_head.max_rows.min(8)
        )));
    }
    if rows == 1 {
        return encode_q2_q8_draft_argmax_r1(
            encoder,
            draft_head,
            x,
            q8_packed,
            q8_scales,
            q8_biases,
            out_tok_buf,
            step_idx,
        );
    }
    let f32b = size_of::<f32>();
    let u32b = size_of::<u32>();
    Range::check(0, rows * draft_head.in_features * f32b, x.span.len())?;
    Range::check(0, (step_idx + 1) * rows * u32b, out_tok_buf.span.len())?;
    if !x.span.start().is_multiple_of(16) {
        return Err(GpuError::Encode(
            "encode_q2_q8_draft_argmax_r8 requires 16-byte aligned x".into(),
        ));
    }
    let groups = draft_head.in_features / Q8_GROUP;
    Range::check(
        0,
        draft_head.vocab_size * draft_head.in_features,
        q8_packed.span.len(),
    )?;
    Range::check(
        0,
        draft_head.vocab_size * groups * size_of::<u16>(),
        q8_scales.span.len(),
    )?;
    Range::check(
        0,
        draft_head.vocab_size * groups * size_of::<u16>(),
        q8_biases.span.len(),
    )?;

    let s1_params = Q2TileWinnerParams {
        rows: rows as u32,
        vocab_size: draft_head.vocab_size as u32,
        in_features: draft_head.in_features as u32,
        candidates_per_tile: draft_head.candidates_per_tile as u32,
    };
    let s1_kernel = if rows == 2 {
        Q2_MATMUL_TILE_WINNERS_G64_R2_KERNEL
    } else {
        Q2_MATMUL_TILE_WINNERS_G64_R8_KERNEL
    };
    encoder.bind(0, x);
    encoder.bind(1, &draft_head.q2_packed);
    encoder.bind(2, &draft_head.q2_sb);
    encoder.bind(3, &draft_head.cand_ids);
    encoder.set_bytes(4, s1_params.as_bytes());
    encoder.dispatch_threadgroups(s1_kernel, draft_head.num_tiles, 1, 256)?;
    encoder.memory_barrier_buffers();

    let rescore_groups = draft_head.num_candidates.div_ceil(8);
    let s2_params = Q8IndexedEvalParams {
        rows: rows as u32,
        num_cands: draft_head.num_candidates as u32,
        in_features: draft_head.in_features as u32,
        vocab_size: draft_head.vocab_size as u32,
    };
    encoder.bind(0, x);
    encoder.bind(1, q8_packed);
    encoder.bind(2, q8_scales);
    encoder.bind(3, q8_biases);
    encoder.bind(4, &draft_head.cand_ids);
    encoder.bind(5, &draft_head.partial_scores);
    encoder.bind(6, &draft_head.partial_ids);
    encoder.set_bytes(7, s2_params.as_bytes());
    encoder.dispatch_threadgroups(
        Q8_MATMUL_INDEXED_ARGMAX_G64_R8_KERNEL,
        rescore_groups,
        rows,
        256,
    )?;
    encoder.memory_barrier_buffers();

    let final_params = Q8IndexedArgmaxFinalParams {
        num_groups: rescore_groups as u32,
        step_idx: step_idx as u32,
        rows: rows as u32,
        pad1: 0,
    };
    encoder.bind(0, &draft_head.partial_scores);
    encoder.bind(1, &draft_head.partial_ids);
    encoder.bind(2, out_tok_buf);
    encoder.set_bytes(3, final_params.as_bytes());
    encoder.dispatch_threadgroups(Q8_INDEXED_ARGMAX_FINAL_R8_KERNEL, 1, rows, 256)
}

/// 2-stage coarse-to-exact multi-row (`1 <= rows <= 8`) draft `lm_head` candidate rescoring:
/// scans `Q2G64` tile winners -> rescores winning candidate rows against exact `Q8G64` `lm_head`
/// into `cand_ids_out [rows, draft_head.num_candidates]` and `cand_scores_out [rows, draft_head.num_candidates]`.
#[allow(clippy::too_many_arguments)]
pub fn encode_q2_q8_draft_scores_r8(
    encoder: &Encoder<'_>,
    draft_head: &Q2DraftLmHead,
    rows: usize,
    x: &Buffer,
    q8_packed: &Buffer,
    q8_scales: &Buffer,
    q8_biases: &Buffer,
    cand_ids_out: &Buffer,
    cand_scores_out: &Buffer,
) -> Result<(), GpuError> {
    if rows == 0 || rows > 8 || rows > draft_head.max_rows {
        return Err(GpuError::Encode(format!(
            "encode_q2_q8_draft_scores_r8 requires rows in 1..={} (<= 8), got {rows}",
            draft_head.max_rows.min(8)
        )));
    }
    let f32b = size_of::<f32>();
    let u32b = size_of::<u32>();
    Range::check(0, rows * draft_head.in_features * f32b, x.span.len())?;
    if !x.span.start().is_multiple_of(16) {
        return Err(GpuError::Encode(
            "encode_q2_q8_draft_scores_r8 requires 16-byte aligned x".into(),
        ));
    }
    let groups = draft_head.in_features / Q8_GROUP;
    Range::check(
        0,
        draft_head.vocab_size * draft_head.in_features,
        q8_packed.span.len(),
    )?;
    Range::check(
        0,
        draft_head.vocab_size * groups * size_of::<u16>(),
        q8_scales.span.len(),
    )?;
    Range::check(
        0,
        draft_head.vocab_size * groups * size_of::<u16>(),
        q8_biases.span.len(),
    )?;
    Range::check(
        0,
        rows * draft_head.num_candidates * u32b,
        cand_ids_out.span.len(),
    )?;
    Range::check(
        0,
        rows * draft_head.num_candidates * f32b,
        cand_scores_out.span.len(),
    )?;

    let s1_params = Q2TileWinnerParams {
        rows: rows as u32,
        vocab_size: draft_head.vocab_size as u32,
        in_features: draft_head.in_features as u32,
        candidates_per_tile: draft_head.candidates_per_tile as u32,
    };
    let s1_kernel = match rows {
        1 => Q2_MATMUL_TILE_WINNERS_G64_R1_KERNEL,
        2 => Q2_MATMUL_TILE_WINNERS_G64_R2_KERNEL,
        _ => Q2_MATMUL_TILE_WINNERS_G64_R8_KERNEL,
    };
    encoder.bind(0, x);
    encoder.bind(1, &draft_head.q2_packed);
    encoder.bind(2, &draft_head.q2_sb);
    encoder.bind(3, cand_ids_out);
    encoder.set_bytes(4, s1_params.as_bytes());
    encoder.dispatch_threadgroups(s1_kernel, draft_head.num_tiles, 1, 256)?;
    encoder.memory_barrier_buffers();

    let rescore_groups = draft_head.num_candidates.div_ceil(8);
    let s2_params = Q8IndexedEvalParams {
        rows: rows as u32,
        num_cands: draft_head.num_candidates as u32,
        in_features: draft_head.in_features as u32,
        vocab_size: draft_head.vocab_size as u32,
    };
    encoder.bind(0, x);
    encoder.bind(1, q8_packed);
    encoder.bind(2, q8_scales);
    encoder.bind(3, q8_biases);
    encoder.bind(4, cand_ids_out);
    encoder.bind(5, cand_scores_out);
    encoder.set_bytes(6, s2_params.as_bytes());
    encoder.dispatch_threadgroups(
        Q8_MATMUL_INDEXED_SCORES_G64_R8_KERNEL,
        rescore_groups,
        rows,
        256,
    )
}

fn decode_r2_eligible(
    supports_row_matmul: bool,
    disable_decode_r2: bool,
    route_offers_decode_r2: bool,
    fits: impl Fn(&'static str, usize) -> bool,
) -> bool {
    supports_row_matmul
        && !disable_decode_r2
        && route_offers_decode_r2
        && Q4_DECODE_R2_KERNELS
            .iter()
            .all(|&name| fits(name, Q4_DECODE_R2_LANES))
}

/// Selected kernel and launch geometry for one `q4_decode_r2` / `q4_decode_r3` dispatch.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DecodeR2Plan {
    /// Entry-point name in `nn_linear_row.metal`.
    pub kernel: &'static str,
    /// Output rows computed per threadgroup (`2` for narrow `O <= 256`, `4` for wide).
    pub rows_per_group: usize,
    /// Threadgroup count along `x` (output rows).
    pub groups_x: usize,
    /// Threads per threadgroup (`64`, two simdgroups).
    pub threads: usize,
}

/// Resolve the `q4_decode_r2` / `q4_decode_r3` kernel and launch geometry for
/// `(rows, out_features, in_features)`.
pub fn q4_decode_r2_plan(
    rows: usize,
    out_features: usize,
    in_features: usize,
) -> Result<DecodeR2Plan, GpuError> {
    if !(Q4_DECODE_R2_MIN_ROWS..=Q4_DECODE_R2_MAX_ROWS).contains(&rows) {
        return Err(GpuError::Encode(format!(
            "q4_decode_r2 requires rows in {Q4_DECODE_R2_MIN_ROWS}..={Q4_DECODE_R2_MAX_ROWS}, got {rows}"
        )));
    }
    if out_features == 0 || u32::try_from(out_features).is_err() {
        return Err(GpuError::Encode(format!(
            "q4_decode_r2 requires 1..=u32::MAX out_features, got {out_features}"
        )));
    }
    if in_features == 0
        || !in_features.is_multiple_of(Q4_GROUP)
        || u32::try_from(in_features).is_err()
    {
        return Err(GpuError::Encode(format!(
            "q4_decode_r2 requires non-zero in_features divisible by {Q4_GROUP}, got {in_features}"
        )));
    }
    let narrow = out_features <= Q4_DECODE_R2_NARROW_MAX_OUTPUT;
    let (kernel, rows_per_group) = match (rows, narrow, in_features) {
        (2, true, _) => (Q4_DECODE_R2_N1_KERNEL, Q4_DECODE_R2_N1_ROWS_PER_GROUP),
        (2, false, 5120) => (Q4_DECODE_R2_5120_KERNEL, Q4_DECODE_R2_ROWS_PER_GROUP),
        (2, false, 6144) => (Q4_DECODE_R2_6144_KERNEL, Q4_DECODE_R2_ROWS_PER_GROUP),
        (2, false, 17408) => (Q4_DECODE_R2_17408_KERNEL, Q4_DECODE_R2_ROWS_PER_GROUP),
        (2, false, _) => (Q4_DECODE_R2_KERNEL, Q4_DECODE_R2_ROWS_PER_GROUP),
        (3, true, _) => (Q4_DECODE_R3_N1_KERNEL, Q4_DECODE_R2_N1_ROWS_PER_GROUP),
        (3, false, 5120) => (Q4_DECODE_R3_5120_KERNEL, Q4_DECODE_R2_ROWS_PER_GROUP),
        (3, false, 6144) => (Q4_DECODE_R3_6144_KERNEL, Q4_DECODE_R2_ROWS_PER_GROUP),
        (3, false, 17408) => (Q4_DECODE_R3_17408_KERNEL, Q4_DECODE_R2_ROWS_PER_GROUP),
        (3, false, _) => (Q4_DECODE_R3_KERNEL, Q4_DECODE_R2_ROWS_PER_GROUP),
        _ => unreachable!("rows validated in 2..=3"),
    };
    Ok(DecodeR2Plan {
        kernel,
        rows_per_group,
        groups_x: out_features.div_ceil(rows_per_group),
        threads: Q4_DECODE_R2_LANES,
    })
}

fn check_q4_decode_r2_buffers(
    rows: usize,
    output: usize,
    input: usize,
    buffers: [&Buffer; 5],
) -> Result<(), GpuError> {
    let bytes = |outer: usize, inner: usize, elem: usize| {
        outer
            .checked_mul(inner)
            .and_then(|count| count.checked_mul(elem))
            .ok_or_else(|| GpuError::Encode("q4_decode_r2 byte span overflow".into()))
    };
    let params = bytes(output, input / Q4_GROUP, size_of::<u16>())?;
    let required = [
        bytes(rows, input, size_of::<f32>())?,
        bytes(output, input / 8, size_of::<u32>())?,
        params,
        params,
        bytes(rows, output, size_of::<f32>())?,
    ];
    // `x` loads `float4` (16B), `packed` loads `uint4` (16B), `scales`/`biases`
    // load `ushort` (2B), and `out` stores `float` (4B).
    for (slot, alignment) in [16usize, 16, 2, 2, 4].into_iter().enumerate() {
        let span = buffers[slot].span;
        if !span.start().is_multiple_of(alignment) {
            return Err(GpuError::Encode(format!(
                "q4_decode_r2 binding {slot} needs a {alignment}-byte aligned offset"
            )));
        }
        Range::check(0, required[slot], span.len())?;
    }
    Ok(())
}

/// Bind and dispatch the register-tiled `M = 2..=3` affine 4-bit decode matmul
/// (`q4_decode_r2` / `q4_decode_r3`).
///
/// # Errors
///
/// Returns an error if `rows`, `out_features`, `in_features`, or buffer spans
/// fail validation, if the compiled pipeline cannot fit [`Q4_DECODE_R2_LANES`],
/// or if dispatch fails.
#[allow(clippy::too_many_arguments)]
pub fn encode_q4_decode_r2(
    encoder: &Encoder<'_>,
    rows: usize,
    out_features: usize,
    in_features: usize,
    x: &Buffer,
    packed: &Buffer,
    scales: &Buffer,
    biases: &Buffer,
    out: &Buffer,
) -> Result<(), GpuError> {
    let plan = q4_decode_r2_plan(rows, out_features, in_features)?;
    check_q4_decode_r2_buffers(
        rows,
        out_features,
        in_features,
        [x, packed, scales, biases, out],
    )?;
    let pso = encoder
        .device
        .pipelines
        .get(plan.kernel)
        .ok_or_else(|| GpuError::MissingKernel(plan.kernel.to_string()))?;
    if pso.thread_execution_width() != SIMDGROUP_WIDTH
        || pso.max_total_threads_per_threadgroup() < plan.threads
    {
        return Err(GpuError::ThreadgroupShape {
            kernel: plan.kernel.to_string(),
            threads: plan.threads,
        });
    }
    encoder.bind(0, x);
    encoder.bind(1, packed);
    encoder.bind(2, scales);
    encoder.bind(3, biases);
    encoder.bind(4, out);
    encoder.set_u32x3(5, [rows as u32, out_features as u32, in_features as u32]);
    encoder.dispatch_threadgroups(plan.kernel, plan.groups_x, 1, plan.threads)
}

fn multirow_attn_eligible(
    disable_multirow_attn: bool,
    mut fits: impl FnMut(&'static str, usize) -> bool,
) -> bool {
    if disable_multirow_attn {
        return false;
    }
    crate::kv_pool::PAGED_MULTIROW_KERNELS.iter().all(|&name| {
        let min_threads = if name == crate::kv_pool::PAGED_MULTIROW_COMBINE_KERNEL {
            256
        } else {
            128
        };
        fits(name, min_threads)
    })
}

/// Paged tiled MMA causal prefill attention kernels in `nn_attn_paged.metal`.
pub const PAGED_PREFILL_MMA_KERNELS: &[&str] = &[
    "attention_prefill_mma_paged_fp32",
    "attention_prefill_mma_paged_bf16",
    "attention_prefill_mma_paged_int8",
];

/// Metal 4 TensorOps causal paged BF16 prefill attention kernels in `nn_linear_tensor.metal`.
pub const PAGED_PREFILL_TENSOR_BF16_KERNELS: &[&str] = &[
    "attention_prefill_tensor_paged_bf16_d128_bq16",
    "attention_prefill_tensor_paged_bf16_d256_bq16",
];

/// Query block size (`BQ`) per threadgroup for `attention_prefill_mma_paged`.
const PREFILL_ATTN_MMA_BQ: usize = 32;
/// Minimum `q_len` routed to `attention_prefill_mma_paged` in model dispatch.
pub const PREFILL_ATTN_MMA_MIN_Q_LEN: usize = 16;
/// Threadgroup size for `head_dim == 128` (`DS = 1`, 4 simdgroups).
const PREFILL_ATTN_MMA_THREADS_HD128: usize = 4 * SIMDGROUP_WIDTH;
/// Threadgroup size for `head_dim == 256` (`DS = 2`, 8 simdgroups).
const PREFILL_ATTN_MMA_THREADS_HD256: usize = 8 * SIMDGROUP_WIDTH;

/// Whether `shape` satisfies the structural bounds for
/// `attention_prefill_mma_paged`.
pub const fn supports_attention_prefill_mma_paged(shape: AttentionShape) -> bool {
    shape.tokens >= PREFILL_ATTN_MMA_MIN_Q_LEN
        && (shape.head_dim == 128 || shape.head_dim == 256)
        && shape.kv_heads > 0
        && shape.qheads > 0
        && shape.qheads.is_multiple_of(shape.kv_heads)
}

metal_params! {
    /// Mirrors `struct PagedAttnParams` in `crates/metal/kernels/nn_attn_paged.metal` and
    /// `struct PrefillTensorPagedAttnParams` in `crates/metal/kernels/nn_linear_tensor.metal`.
    struct PrefillMmaPagedAttnParams {
        slot_bytes: u64,
        k_offset: u32,
        k_scale_offset: u32,
        v_offset: u32,
        v_scale_offset: u32,
        page_size: u32,
        tokens: u32,
        qheads: u32,
        kheads: u32,
        head_dim: u32,
        offset: u32,
        splits: u32,
        chunk: u32,
        scale: f32,
        _pad: u32,
    }
}

const _: () = assert!(std::mem::size_of::<PrefillMmaPagedAttnParams>() == 64);

fn prefill_attn_mma_kernel(format: crate::kv_pool::KvFormat) -> &'static str {
    match format {
        crate::kv_pool::KvFormat::Fp32 => "attention_prefill_mma_paged_fp32",
        crate::kv_pool::KvFormat::Bf16 => "attention_prefill_mma_paged_bf16",
        crate::kv_pool::KvFormat::Int8 => "attention_prefill_mma_paged_int8",
    }
}

/// Encode single-pass tiled MMA causal paged prefill attention.
#[allow(clippy::too_many_arguments)]
pub fn encode_attention_prefill_mma_paged(
    encoder: &Encoder<'_>,
    layout: crate::kv_pool::KvPoolLayout,
    attn_layer: usize,
    shape: AttentionShape,
    q: &Buffer,
    pool: &Buffer,
    page_table: &Buffer,
    out: &Buffer,
) -> Result<(), GpuError> {
    if !supports_attention_prefill_mma_paged(shape) {
        return Err(GpuError::Encode(format!(
            "unsupported prefill MMA paged attention shape: tokens={} qheads={} kv_heads={} head_dim={}",
            shape.tokens, shape.qheads, shape.kv_heads, shape.head_dim
        )));
    }
    let threads = if shape.head_dim == 256 {
        PREFILL_ATTN_MMA_THREADS_HD256
    } else {
        PREFILL_ATTN_MMA_THREADS_HD128
    };
    let kernel = prefill_attn_mma_kernel(layout.format);
    let params = PrefillMmaPagedAttnParams {
        slot_bytes: layout.slot_bytes() as u64,
        k_offset: layout.k_offset(attn_layer),
        k_scale_offset: layout.k_scale_offset(attn_layer),
        v_offset: layout.v_offset(attn_layer),
        v_scale_offset: layout.v_scale_offset(attn_layer),
        page_size: layout.page_size as u32,
        tokens: shape.tokens as u32,
        qheads: shape.qheads as u32,
        kheads: shape.kv_heads as u32,
        head_dim: shape.head_dim as u32,
        offset: shape.offset as u32,
        splits: 1,
        chunk: 0,
        scale: shape.scale,
        _pad: 0,
    };
    let q_blocks = shape.tokens.div_ceil(PREFILL_ATTN_MMA_BQ);
    encoder.bind(0, q);
    encoder.bind(1, pool);
    encoder.bind(2, page_table);
    encoder.bind(3, out);
    encoder.set_bytes(4, params.as_bytes());
    encoder.dispatch_threadgroups(kernel, shape.qheads, q_blocks, threads)
}

/// Whether `layout` and `shape` are eligible for Apple10 Metal 4 TensorOps
/// causal paged BF16 prefill attention (`attention_prefill_tensor_paged_bf16_*`).
pub const fn supports_attention_prefill_tensor_paged_bf16(
    layout: crate::kv_pool::KvPoolLayout,
    shape: AttentionShape,
) -> bool {
    matches!(layout.format, crate::kv_pool::KvFormat::Bf16)
        && layout.page_size >= 32
        && layout.page_size.is_multiple_of(32)
        && shape.tokens >= PREFILL_ATTN_MMA_MIN_Q_LEN
        && (shape.head_dim == 128 || shape.head_dim == 256)
        && shape.kv_heads > 0
        && shape.qheads > 0
        && shape.qheads.is_multiple_of(shape.kv_heads)
}

/// Encode Apple10 Metal 4 TensorOps causal paged BF16 prefill attention (`BQ = 16`, `11.125 KiB` TG SRAM).
#[allow(clippy::too_many_arguments)]
pub fn encode_attention_prefill_tensor_paged_bf16(
    encoder: &Encoder<'_>,
    layout: crate::kv_pool::KvPoolLayout,
    attn_layer: usize,
    shape: AttentionShape,
    q: &Buffer,
    pool: &Buffer,
    page_table: &Buffer,
    out: &Buffer,
) -> Result<(), GpuError> {
    if !supports_attention_prefill_tensor_paged_bf16(layout, shape) {
        return Err(GpuError::Encode(format!(
            "unsupported tensor prefill paged BF16 attention shape: tokens={} qheads={} kv_heads={} head_dim={} page_size={}",
            shape.tokens, shape.qheads, shape.kv_heads, shape.head_dim, layout.page_size
        )));
    }
    let kernel = match shape.head_dim {
        128 => "attention_prefill_tensor_paged_bf16_d128_bq16",
        256 => "attention_prefill_tensor_paged_bf16_d256_bq16",
        _ => {
            return Err(GpuError::Encode(format!(
                "unsupported head_dim={} for attention_prefill_tensor_paged_bf16",
                shape.head_dim
            )));
        }
    };
    let params = PrefillMmaPagedAttnParams {
        slot_bytes: layout.slot_bytes() as u64,
        k_offset: layout.k_offset(attn_layer),
        k_scale_offset: layout.k_scale_offset(attn_layer),
        v_offset: layout.v_offset(attn_layer),
        v_scale_offset: layout.v_scale_offset(attn_layer),
        page_size: layout.page_size as u32,
        tokens: shape.tokens as u32,
        qheads: shape.qheads as u32,
        kheads: shape.kv_heads as u32,
        head_dim: shape.head_dim as u32,
        offset: shape.offset as u32,
        splits: 1,
        chunk: 0,
        scale: shape.scale,
        _pad: 0,
    };
    let q_blocks = shape.tokens.div_ceil(16);
    encoder.bind(0, q);
    encoder.bind(1, pool);
    encoder.bind(2, page_table);
    encoder.bind(3, out);
    encoder.set_bytes(4, params.as_bytes());
    encoder.dispatch_threadgroups(kernel, shape.qheads, q_blocks, 128)
}

/// Maximum width (`W`) supported by speculative tree RoPE and attention kernels.
pub const TREE_ATTN_MAX_WIDTH: usize = 16;

/// Per-row scalar query RoPE kernel for speculative trees (`nn_core.metal`).
pub const ROPE_Q_TREE_KERNEL: &str = "rope_q_tree";

/// Every tree RoPE, tree-masked paged attention, and paged KV compaction kernel.
pub const PAGED_TREE_ATTN_KERNELS: &[&str] = &[
    ROPE_Q_TREE_KERNEL,
    "rope_k_paged_tree_fp32",
    "rope_k_paged_tree_bf16",
    "rope_k_paged_tree_int8",
    "attention_paged_tree_fp32",
    "attention_paged_tree_bf16",
    "attention_paged_tree_int8",
    "attention_multirow_paged_tree_ds1_fp32",
    "attention_multirow_paged_tree_ds1_bf16",
    "attention_multirow_paged_tree_ds1_int8",
    "attention_multirow_paged_tree_ds2_fp32",
    "attention_multirow_paged_tree_ds2_bf16",
    "attention_multirow_paged_tree_ds2_int8",
    "kv_compact_tree_paged_fp32",
    "kv_compact_tree_paged_bf16",
    "kv_compact_tree_paged_int8",
];

metal_params! {
    /// Mirrors `struct RopeQTreeParams` in `crates/metal/kernels/nn_core.metal`.
    struct RopeQTreeParams {
        heads: u32,
        head_dim: u32,
        tokens: u32,
        rotary_dim: u32,
        rotary_angle: u32,
        theta_base: f32,
        depths: [u32; TREE_ATTN_MAX_WIDTH],
    }
}

const _: () = assert!(std::mem::size_of::<RopeQTreeParams>() == 88);

metal_params! {
    /// Mirrors `struct PagedTreeKvWriteParams` in `crates/metal/kernels/nn_attn_paged.metal`.
    struct PagedTreeKvWriteParams {
        slot_bytes: u64,
        data_offset: u32,
        scale_offset: u32,
        page_size: u32,
        kheads: u32,
        head_dim: u32,
        tokens: u32,
        token_base: u32,
        rotary_dim: u32,
        rotary_angle: u32,
        theta_base: f32,
        depths: [u32; TREE_ATTN_MAX_WIDTH],
    }
}

const _: () = assert!(std::mem::size_of::<PagedTreeKvWriteParams>() == 112);

metal_params! {
    /// Mirrors `struct PagedTreeAttnParams` in `crates/metal/kernels/nn_attn_paged.metal`.
    struct PagedTreeAttnParams {
        slot_bytes: u64,
        k_offset: u32,
        k_scale_offset: u32,
        v_offset: u32,
        v_scale_offset: u32,
        page_size: u32,
        tokens: u32,
        qheads: u32,
        kheads: u32,
        head_dim: u32,
        offset: u32,
        splits: u32,
        chunk: u32,
        scale: f32,
        _pad: u32,
        anc_masks: [u32; TREE_ATTN_MAX_WIDTH],
    }
}

const _: () = assert!(std::mem::size_of::<PagedTreeAttnParams>() == 128);

metal_params! {
    /// Mirrors `struct PagedTreeMultirowAttnParams` in `crates/metal/kernels/nn_attn_paged.metal`.
    struct PagedTreeMultirowAttnParams {
        slot_bytes: u64,
        k_offset: u32,
        k_scale_offset: u32,
        v_offset: u32,
        v_scale_offset: u32,
        page_size: u32,
        qheads_qlen: u32,
        kheads_headdim: u32,
        offset: u32,
        splits: u32,
        chunk: u32,
        rg_rowspadded: u32,
        ds_nsg: u32,
        scale: f32,
        _pad: u32,
        anc_masks: [u32; TREE_ATTN_MAX_WIDTH],
    }
}

const _: () = assert!(std::mem::size_of::<PagedTreeMultirowAttnParams>() == 128);

/// Maximum accepted-tree row count supported by [`encode_kv_compact_tree_paged`].
pub const KV_COMPACT_TREE_MAX_WIDTH: usize = 32;

metal_params! {
    /// Mirrors `struct PagedTreeKvCompactParams` in `crates/metal/kernels/nn_attn_paged.metal`.
    struct PagedTreeKvCompactParams {
        slot_bytes: u64,
        layer_stride: u32,
        k_offset0: u32,
        k_scale_offset0: u32,
        v_offset0: u32,
        v_scale_offset0: u32,
        page_size: u32,
        num_layers: u32,
        kheads: u32,
        head_dim: u32,
        base_pos: u32,
        accepted_count: u32,
        _pad: u32,
        accepted_rows: [u8; KV_COMPACT_TREE_MAX_WIDTH],
    }
}

const _: () = assert!(std::mem::size_of::<PagedTreeKvCompactParams>() == 88);

const fn rope_k_paged_tree_kernel(format: crate::kv_pool::KvFormat) -> &'static str {
    match format {
        crate::kv_pool::KvFormat::Fp32 => "rope_k_paged_tree_fp32",
        crate::kv_pool::KvFormat::Bf16 => "rope_k_paged_tree_bf16",
        crate::kv_pool::KvFormat::Int8 => "rope_k_paged_tree_int8",
    }
}

const fn attention_paged_tree_kernel(format: crate::kv_pool::KvFormat) -> &'static str {
    match format {
        crate::kv_pool::KvFormat::Fp32 => "attention_paged_tree_fp32",
        crate::kv_pool::KvFormat::Bf16 => "attention_paged_tree_bf16",
        crate::kv_pool::KvFormat::Int8 => "attention_paged_tree_int8",
    }
}

const fn attention_multirow_paged_tree_kernel(
    format: crate::kv_pool::KvFormat,
    ds: usize,
) -> &'static str {
    match (format, ds) {
        (crate::kv_pool::KvFormat::Fp32, 1) => "attention_multirow_paged_tree_ds1_fp32",
        (crate::kv_pool::KvFormat::Bf16, 1) => "attention_multirow_paged_tree_ds1_bf16",
        (crate::kv_pool::KvFormat::Int8, 1) => "attention_multirow_paged_tree_ds1_int8",
        (crate::kv_pool::KvFormat::Fp32, _) => "attention_multirow_paged_tree_ds2_fp32",
        (crate::kv_pool::KvFormat::Bf16, _) => "attention_multirow_paged_tree_ds2_bf16",
        (crate::kv_pool::KvFormat::Int8, _) => "attention_multirow_paged_tree_ds2_int8",
    }
}

const fn kv_compact_tree_paged_kernel(format: crate::kv_pool::KvFormat) -> &'static str {
    match format {
        crate::kv_pool::KvFormat::Fp32 => "kv_compact_tree_paged_fp32",
        crate::kv_pool::KvFormat::Bf16 => "kv_compact_tree_paged_bf16",
        crate::kv_pool::KvFormat::Int8 => "kv_compact_tree_paged_int8",
    }
}

fn pack_tree_u32_8(values: &[u32], what: &str) -> Result<[u32; TREE_ATTN_MAX_WIDTH], GpuError> {
    if values.is_empty() || values.len() > TREE_ATTN_MAX_WIDTH {
        return Err(GpuError::Encode(format!(
            "{what} length {} must be in 1..={TREE_ATTN_MAX_WIDTH}",
            values.len()
        )));
    }
    let mut out = [0u32; TREE_ATTN_MAX_WIDTH];
    out[..values.len()].copy_from_slice(values);
    Ok(out)
}

/// Encode per-row query RoPE for a speculative tree (`tokens <= 8`), where
/// row `t` rotates at `rotary_angle + depths[t]`.
#[allow(clippy::too_many_arguments)]
pub fn encode_rope_q_tree(
    encoder: &Encoder<'_>,
    q_input: &Buffer,
    q_input_offset: usize,
    q_out: &Buffer,
    q_out_offset: usize,
    heads: usize,
    head_dim: usize,
    tokens: usize,
    rotary_dim: usize,
    rotary_angle: u32,
    theta_base: f32,
    depths: &[u32],
) -> Result<(), GpuError> {
    if depths.len() != tokens {
        return Err(GpuError::Encode(format!(
            "rope_q_tree depths length {} != tokens {tokens}",
            depths.len()
        )));
    }
    let depths_arr = pack_tree_u32_8(depths, "rope_q_tree depths")?;
    let params = RopeQTreeParams {
        heads: heads as u32,
        head_dim: head_dim as u32,
        tokens: tokens as u32,
        rotary_dim: rotary_dim as u32,
        rotary_angle,
        theta_base,
        depths: depths_arr,
    };
    encoder.bind_at(0, q_input, q_input_offset);
    encoder.bind_at(1, q_out, q_out_offset);
    encoder.set_bytes(2, params.as_bytes());
    encoder.dispatch(ROPE_Q_TREE_KERNEL, tokens * heads * head_dim, 1, 1)
}

/// Encode per-row key RoPE for a speculative tree (`tokens <= 8`) and store
/// into scratch paged KV slots `token_base + t` with rotary angle
/// `rotary_angle + depths[t]`.
#[allow(clippy::too_many_arguments)]
pub fn encode_rope_k_paged_tree(
    encoder: &Encoder<'_>,
    layout: crate::kv_pool::KvPoolLayout,
    attn_layer: usize,
    k_input: &Buffer,
    k_source_offset: usize,
    pool: &Buffer,
    page_table: &Buffer,
    tokens: usize,
    token_base: usize,
    rotary_dim: usize,
    rotary_angle: usize,
    theta_base: f32,
    depths: &[u32],
) -> Result<(), GpuError> {
    if depths.len() != tokens {
        return Err(GpuError::Encode(format!(
            "rope_k_paged_tree depths length {} != tokens {tokens}",
            depths.len()
        )));
    }
    let depths_arr = pack_tree_u32_8(depths, "rope_k_paged_tree depths")?;
    let params = PagedTreeKvWriteParams {
        slot_bytes: layout.slot_bytes() as u64,
        data_offset: layout.k_offset(attn_layer),
        scale_offset: layout.k_scale_offset(attn_layer),
        page_size: layout.page_size as u32,
        kheads: layout.kv_heads as u32,
        head_dim: layout.head_dim as u32,
        tokens: tokens as u32,
        token_base: token_base as u32,
        rotary_dim: rotary_dim as u32,
        rotary_angle: rotary_angle as u32,
        theta_base,
        depths: depths_arr,
    };
    encoder.bind_at(0, k_input, k_source_offset);
    encoder.bind(1, pool);
    encoder.bind(2, page_table);
    encoder.set_bytes(3, params.as_bytes());
    encoder.dispatch_threadgroups(
        rope_k_paged_tree_kernel(layout.format),
        tokens,
        layout.kv_heads,
        SIMDGROUP_WIDTH,
    )
}

/// Encode short-KV / generic unsplit paged attention masked by `anc_masks`.
#[allow(clippy::too_many_arguments)]
pub fn encode_attention_paged_tree(
    encoder: &Encoder<'_>,
    layout: crate::kv_pool::KvPoolLayout,
    attn_layer: usize,
    shape: AttentionShape,
    anc_masks: &[u32],
    q: &Buffer,
    pool: &Buffer,
    page_table: &Buffer,
    out: &Buffer,
) -> Result<(), GpuError> {
    if anc_masks.len() != shape.tokens {
        return Err(GpuError::Encode(format!(
            "attention_paged_tree anc_masks length {} != tokens {}",
            anc_masks.len(),
            shape.tokens
        )));
    }
    let masks_arr = pack_tree_u32_8(anc_masks, "attention_paged_tree anc_masks")?;
    let params = PagedTreeAttnParams {
        slot_bytes: layout.slot_bytes() as u64,
        k_offset: layout.k_offset(attn_layer),
        k_scale_offset: layout.k_scale_offset(attn_layer),
        v_offset: layout.v_offset(attn_layer),
        v_scale_offset: layout.v_scale_offset(attn_layer),
        page_size: layout.page_size as u32,
        tokens: shape.tokens as u32,
        qheads: shape.qheads as u32,
        kheads: shape.kv_heads as u32,
        head_dim: shape.head_dim as u32,
        offset: shape.offset as u32,
        splits: 1,
        chunk: 0,
        scale: shape.scale,
        _pad: 0,
        anc_masks: masks_arr,
    };
    encoder.bind(0, q);
    encoder.bind(1, pool);
    encoder.bind(2, page_table);
    encoder.bind(3, out);
    encoder.set_bytes(4, params.as_bytes());
    encoder.dispatch_threadgroups(
        attention_paged_tree_kernel(layout.format),
        shape.tokens,
        shape.qheads,
        SIMDGROUP_WIDTH,
    )
}

/// Encode long-KV paged multi-row (`q_len = 2..=8`) MMA attention masked by
/// `anc_masks`, including split-K combine when `splits > 1`.
#[allow(clippy::too_many_arguments)]
pub fn encode_attention_multirow_paged_tree(
    encoder: &Encoder<'_>,
    layout: crate::kv_pool::KvPoolLayout,
    attn_layer: usize,
    shape: AttentionShape,
    anc_masks: &[u32],
    q: &Buffer,
    pool: &Buffer,
    page_table: &Buffer,
    partial: &Buffer,
    meta: &Buffer,
    out: &Buffer,
) -> Result<(), GpuError> {
    if anc_masks.len() != shape.tokens {
        return Err(GpuError::Encode(format!(
            "attention_multirow_paged_tree anc_masks length {} != tokens {}",
            anc_masks.len(),
            shape.tokens
        )));
    }
    let masks_arr = pack_tree_u32_8(anc_masks, "attention_multirow_paged_tree anc_masks")?;
    let ds = if shape.head_dim >= 256 { 2 } else { 1 };
    let kernel = attention_multirow_paged_tree_kernel(layout.format, ds);
    let max_threads = encoder
        .device()
        .max_threads_per_threadgroup(kernel)
        .unwrap_or(512);
    let plan = crate::kv_pool::multirow_attn_plan(shape, max_threads)?;
    if plan.splits > 1
        && (partial.len() < plan.partial_floats() * 4 || meta.len() < plan.meta_floats() * 4)
    {
        return Err(GpuError::Encode(format!(
            "multirow tree paged attention scratch too small: need ({}, {}) bytes, got ({}, {})",
            plan.partial_floats() * 4,
            plan.meta_floats() * 4,
            partial.len(),
            meta.len(),
        )));
    }

    let params = PagedTreeMultirowAttnParams {
        slot_bytes: layout.slot_bytes() as u64,
        k_offset: layout.k_offset(attn_layer),
        k_scale_offset: layout.k_scale_offset(attn_layer),
        v_offset: layout.v_offset(attn_layer),
        v_scale_offset: layout.v_scale_offset(attn_layer),
        page_size: layout.page_size as u32,
        qheads_qlen: ((plan.qheads as u32) << 16) | (plan.q_len as u32),
        kheads_headdim: ((plan.kheads as u32) << 16) | (plan.head_dim as u32),
        offset: shape.offset as u32,
        splits: plan.splits as u32,
        chunk: plan.chunk as u32,
        rg_rowspadded: ((plan.row_groups as u32) << 16) | (plan.rows_padded as u32),
        ds_nsg: ((plan.ds as u32) << 16) | (plan.nsg as u32),
        scale: shape.scale,
        _pad: 0,
        anc_masks: masks_arr,
    };

    encoder.bind(0, q);
    encoder.bind(1, pool);
    encoder.bind(2, page_table);
    encoder.bind(3, partial);
    encoder.bind(4, meta);
    encoder.bind(5, out);
    encoder.set_bytes(6, params.as_bytes());
    encoder.dispatch_threadgroups2d(
        kernel,
        plan.kheads * plan.row_groups,
        plan.splits,
        plan.nsg * SIMDGROUP_WIDTH,
        1,
    )?;

    if plan.splits > 1 {
        encoder.bind(0, partial);
        encoder.bind(1, meta);
        encoder.bind(2, out);
        encoder.set_bytes(3, &params.as_bytes()[..64]);
        encoder.dispatch_threadgroups2d(
            crate::kv_pool::PAGED_MULTIROW_COMBINE_KERNEL,
            plan.rows,
            plan.kheads,
            plan.head_dim,
            1,
        )?;
    }

    Ok(())
}

/// Compact accepted tree KV rows `base_pos + accepted_rows[i]` into sequential
/// slots `base_pos + i` (`i = 1..accepted_rows.len()`) across all
/// `layout.num_attn_layers` full-attention layers in one kernel launch.
///
/// No-op when `layout.num_attn_layers == 0`, `accepted_rows.len() <= 1`, or
/// `accepted_rows` is already contiguous from `0` (`accepted_rows[i] == i`).
pub fn encode_kv_compact_tree_paged(
    encoder: &Encoder<'_>,
    layout: crate::kv_pool::KvPoolLayout,
    pool: &Buffer,
    page_table: &Buffer,
    base_pos: usize,
    accepted_rows: &[usize],
) -> Result<(), GpuError> {
    if layout.num_attn_layers == 0 || accepted_rows.len() <= 1 {
        return Ok(());
    }
    if accepted_rows.len() > KV_COMPACT_TREE_MAX_WIDTH {
        return Err(GpuError::Encode(format!(
            "kv_compact_tree_paged accepted_rows length {} exceeds {KV_COMPACT_TREE_MAX_WIDTH}",
            accepted_rows.len()
        )));
    }
    if accepted_rows[0] != 0
        || accepted_rows.windows(2).any(|w| w[0] >= w[1])
        || accepted_rows.iter().any(|&r| r > usize::from(u8::MAX))
    {
        return Err(GpuError::Encode(format!(
            "kv_compact_tree_paged requires strictly increasing accepted_rows starting at 0 (<= 255), got {accepted_rows:?}"
        )));
    }
    if accepted_rows.iter().enumerate().all(|(i, &r)| r == i) {
        return Ok(());
    }

    let mut rows_arr = [0u8; KV_COMPACT_TREE_MAX_WIDTH];
    for (i, &r) in accepted_rows.iter().enumerate() {
        rows_arr[i] = r as u8;
    }
    let layer_stride = if layout.num_attn_layers >= 2 {
        layout.k_offset(1) - layout.k_offset(0)
    } else {
        0
    };
    let params = PagedTreeKvCompactParams {
        slot_bytes: layout.slot_bytes() as u64,
        layer_stride,
        k_offset0: layout.k_offset(0),
        k_scale_offset0: layout.k_scale_offset(0),
        v_offset0: layout.v_offset(0),
        v_scale_offset0: layout.v_scale_offset(0),
        page_size: layout.page_size as u32,
        num_layers: layout.num_attn_layers as u32,
        kheads: layout.kv_heads as u32,
        head_dim: layout.head_dim as u32,
        base_pos: base_pos as u32,
        accepted_count: accepted_rows.len() as u32,
        _pad: 0,
        accepted_rows: rows_arr,
    };

    encoder.bind(0, pool);
    encoder.bind(1, page_table);
    encoder.set_bytes(2, params.as_bytes());
    encoder.dispatch_threadgroups(
        kv_compact_tree_paged_kernel(layout.format),
        layout.kv_heads,
        layout.num_attn_layers,
        SIMDGROUP_WIDTH,
    )
}

fn prefill_attn_mma_eligible(
    disable_prefill_attn_mma: bool,
    mut fits: impl FnMut(&'static str, usize) -> bool,
) -> bool {
    if disable_prefill_attn_mma {
        return false;
    }
    PAGED_PREFILL_MMA_KERNELS
        .iter()
        .all(|&name| fits(name, PREFILL_ATTN_MMA_THREADS_HD256))
}

#[cfg(test)]
mod prefill_attn_mma_unit_tests {
    use super::*;

    #[test]
    fn supports_prefill_attn_mma_respects_override_and_pipeline_requirements() {
        assert!(prefill_attn_mma_eligible(false, |_, _| true));
        assert!(!prefill_attn_mma_eligible(true, |_, _| true));
        for &missing in PAGED_PREFILL_MMA_KERNELS {
            assert!(!prefill_attn_mma_eligible(false, |name, _| name != missing));
        }
        assert!(!prefill_attn_mma_eligible(false, |_, min| 128 >= min));
        assert!(prefill_attn_mma_eligible(false, |_, min| 256 >= min));

        #[cfg(feature = "device-tests")]
        {
            let mut device = Device::open(PAGED_PREFILL_MMA_KERNELS).expect("Metal device");
            device.set_overrides_for_test(KernelOverrides::default());
            assert!(device.supports_prefill_attn_mma());
            {
                let encoder = device.encode().expect("Metal encoder");
                assert!(encoder.supports_prefill_attn_mma());
                encoder.finish().expect("finish encoder");
            }
            device.set_overrides_for_test(KernelOverrides::parse("prefill_attn_mma"));
            assert!(!device.supports_prefill_attn_mma());
            {
                let encoder = device.encode().expect("Metal encoder");
                assert!(!encoder.supports_prefill_attn_mma());
                encoder.finish().expect("finish encoder");
            }
        }
    }
}

#[cfg(test)]
mod multirow_attn_unit_tests {
    use super::*;

    #[test]
    fn supports_multirow_attn_respects_override_and_pipeline_requirements() {
        assert!(multirow_attn_eligible(false, |_, _| true));
        assert!(!multirow_attn_eligible(true, |_, _| true));
        for &missing in crate::kv_pool::PAGED_MULTIROW_KERNELS {
            assert!(!multirow_attn_eligible(false, |name, _| name != missing));
        }
        assert!(!multirow_attn_eligible(false, |name, min| {
            if name == crate::kv_pool::PAGED_MULTIROW_COMBINE_KERNEL {
                128 >= min
            } else {
                true
            }
        }));
        #[cfg(feature = "device-tests")]
        {
            let mut device = Device::open(crate::kv_pool::PAGED_KV_KERNELS).expect("Metal device");
            device.set_overrides_for_test(KernelOverrides::default());
            assert!(device.supports_multirow_attn());
            device.set_overrides_for_test(KernelOverrides::parse("multirow_attn"));
            assert!(!device.supports_multirow_attn());
        }
    }
}

#[cfg(test)]
mod skinny_qmm_unit_tests {
    use super::*;
    use crate::identity::GpuFamily::{Apple10, Apple7, Apple8, Apple9, Metal3, Metal4};

    #[test]
    fn supports_skinny_qmm_is_true_on_apple8_and_apple10_row_routed() {
        let all_fit = |_, _| true;
        for arch in [
            None,
            Some(Apple7),
            Some(Apple8),
            Some(Apple9),
            Some(Apple10),
        ] {
            for metal in [None, Some(Metal3), Some(Metal4)] {
                let plan = RoutingPlan::resolve(DeviceFacts {
                    architecture: arch,
                    metal_version: metal,
                })
                .expect("routing resolves");
                let supports_row = plan.runs(ROW_KERNEL_STEM);
                let expected = matches!(arch, Some(Apple8 | Apple10)) && supports_row;
                assert_eq!(
                    skinny_qmm_eligible(supports_row, false, plan.supports_skinny_qmm(), all_fit),
                    expected,
                    "arch={arch:?}, metal={metal:?}"
                );
                // `GENIE_KERNEL_DISABLE=skinny_qmm` disables it everywhere.
                assert!(!skinny_qmm_eligible(
                    supports_row,
                    true,
                    plan.supports_skinny_qmm(),
                    all_fit,
                ));
            }
        }
        // Missing or under-sized PSO rejects eligibility.
        for &missing in Q4_SKINNY_KERNELS {
            assert!(!skinny_qmm_eligible(true, false, true, |name, _| {
                name != missing
            }));
        }

        #[cfg(feature = "device-tests")]
        {
            let mut device =
                Device::open(&[Q4_ROW_KERNEL, Q4_TENSOR_KERNEL]).expect("Metal device");
            if matches!(device.architecture(), Some(Apple8 | Apple10))
                && device.supports_row_matmul()
            {
                device.set_overrides_for_test(KernelOverrides::default());
                assert!(device.supports_skinny_qmm());
                device.set_overrides_for_test(KernelOverrides::parse("skinny_qmm"));
                assert!(!device.supports_skinny_qmm());
            }
        }
    }

    #[test]
    fn supports_decode_r2_is_true_on_apple8_and_apple10_row_routed() {
        let all_fit = |_, _| true;
        for arch in [
            None,
            Some(Apple7),
            Some(Apple8),
            Some(Apple9),
            Some(Apple10),
        ] {
            for metal in [None, Some(Metal3), Some(Metal4)] {
                let plan = RoutingPlan::resolve(DeviceFacts {
                    architecture: arch,
                    metal_version: metal,
                })
                .expect("routing resolves");
                let supports_row = plan.runs(ROW_KERNEL_STEM);
                let expected = matches!(arch, Some(Apple8 | Apple10)) && supports_row;
                assert_eq!(
                    decode_r2_eligible(supports_row, false, plan.supports_decode_r2(), all_fit),
                    expected,
                    "arch={arch:?}, metal={metal:?}"
                );
                assert!(!decode_r2_eligible(
                    supports_row,
                    true,
                    plan.supports_decode_r2(),
                    all_fit,
                ));
            }
        }
        for &missing in Q4_DECODE_R2_KERNELS {
            assert!(!decode_r2_eligible(true, false, true, |name, _| {
                name != missing
            }));
        }

        #[cfg(feature = "device-tests")]
        {
            let mut device =
                Device::open(&[Q4_ROW_KERNEL, Q4_TENSOR_KERNEL]).expect("Metal device");
            if matches!(device.architecture(), Some(Apple8 | Apple10))
                && device.supports_row_matmul()
            {
                device.set_overrides_for_test(KernelOverrides::default());
                assert!(device.supports_decode_r2());
                device.set_overrides_for_test(KernelOverrides::parse("decode_r2"));
                assert!(!device.supports_decode_r2());
            }
        }
    }
}

/// Bind and dispatch one simdgroup-per-row affine 4-bit matmul.
///
/// One simdgroup per output row, and one token. The grid is a threadgroup per
/// output row, because the kernel's row is a threadgroup's row.
///
/// # Errors
///
/// Returns [`GpuError::Encode`] when the width is not a whole number of the
/// row kernel's blocks, because the kernel has no tail path and would read
/// past the row.
#[allow(clippy::too_many_arguments)]
pub fn encode_q4_matmul_row(
    encoder: &Encoder<'_>,
    out_features: usize,
    in_features: usize,
    x: &Buffer,
    packed: &Buffer,
    scales: &Buffer,
    biases: &Buffer,
    out: &Buffer,
) -> Result<(), GpuError> {
    if !q4_row_serves(in_features) {
        return Err(GpuError::Encode(format!(
            "a simdgroup-per-row affine 4-bit matmul needs a width that is a multiple of \
             {Q4_ROW_WIDTH}, got {in_features}"
        )));
    }
    encoder.bind(0, x);
    encoder.bind(1, packed);
    encoder.bind(2, scales);
    encoder.bind(3, biases);
    encoder.bind(4, out);
    encoder.set_u32x3(5, [1, out_features as u32, in_features as u32]);
    // The one-row kernel, and not the grouped one: this call is the one-row
    // path's own path, and it is the reference the grouped kernel is pinned
    // against.
    encoder.dispatch_threadgroups(Q4_ROW_KERNEL, out_features, 1, Q4_ROW_LANES)?;
    Ok(())
}

/// The kernel that folds two of the family's weights per dispatch: the MLP's
/// gate and up.
pub const Q4_ROW_FUSED2_KERNEL: &str = "q4_matmul_row_fused2";

/// The kernel that folds three of the family's weights per dispatch: the
/// attention's q, k and v.
pub const Q4_ROW_FUSED3_KERNEL: &str = "q4_matmul_row_fused3";

/// Bind and dispatch one fused row matmul over two weights.
///
/// One dispatch covers both projections' rows: the grid runs over the rows of
/// `a` and then the rows of `b`, and every row's fold is the one-row kernel's
/// own, bit for bit. The buffers stay separate — no weight is copied, and the
/// outputs land in the caller's own buffers, so every downstream consumer is
/// untouched.
///
/// # Errors
///
/// Returns [`GpuError::Encode`] when the build carries no fused kernels (the
/// default) or when a width is not a multiple of the row kernel's blocks.
#[allow(clippy::too_many_arguments)]
pub fn encode_q4_matmul_row_fused2(
    encoder: &Encoder<'_>,
    tokens: usize,
    out_features_a: usize,
    out_features_b: usize,
    in_features: usize,
    x: &Buffer,
    packed_a: &Buffer,
    scales_a: &Buffer,
    biases_a: &Buffer,
    out_a: &Buffer,
    packed_b: &Buffer,
    scales_b: &Buffer,
    biases_b: &Buffer,
    out_b: &Buffer,
) -> Result<(), GpuError> {
    if !row_fused() {
        return Err(GpuError::Encode(
            "this build carries no fused row kernels; build with NN_ROW_FUSED=1".to_owned(),
        ));
    }
    if !q4_row_serves(in_features) {
        return Err(GpuError::Encode(format!(
            "a fused row matmul needs a width that is a multiple of {Q4_ROW_WIDTH}, got \
             {in_features}"
        )));
    }
    if tokens == 0 || tokens > Q4_ROW_MAX_TOKENS {
        return Err(GpuError::Encode(format!(
            "a fused row matmul folds between one and {Q4_ROW_MAX_TOKENS} tokens, got {tokens}"
        )));
    }
    encoder.bind(0, x);
    encoder.bind(1, packed_a);
    encoder.bind(2, scales_a);
    encoder.bind(3, biases_a);
    encoder.bind(4, out_a);
    encoder.bind(5, packed_b);
    encoder.bind(6, scales_b);
    encoder.bind(7, biases_b);
    encoder.bind(8, out_b);
    encoder.set_u32x4(
        9,
        [
            tokens as u32,
            out_features_a as u32,
            out_features_b as u32,
            in_features as u32,
        ],
    );
    let rows = out_features_a + out_features_b;
    encoder.dispatch_threadgroups(Q4_ROW_FUSED2_KERNEL, rows, 1, Q4_ROW_LANES)?;
    Ok(())
}

/// Bind and dispatch one fused row matmul over three weights: the attention's
/// q, k and v in one dispatch.
///
/// One dispatch covers the three projections' rows; every row's fold is the
/// one-row kernel's own, bit for bit, and the outputs land in the caller's
/// own buffers.
///
/// # Errors
///
/// Returns [`GpuError::Encode`] when the build carries no fused kernels (the
/// default) or when a width is not a multiple of the row kernel's blocks.
#[allow(clippy::too_many_arguments)]
pub fn encode_q4_matmul_row_fused3(
    encoder: &Encoder<'_>,
    tokens: usize,
    out_features_a: usize,
    out_features_b: usize,
    out_features_c: usize,
    in_features: usize,
    x: &Buffer,
    packed_a: &Buffer,
    scales_a: &Buffer,
    biases_a: &Buffer,
    out_a: &Buffer,
    packed_b: &Buffer,
    scales_b: &Buffer,
    biases_b: &Buffer,
    out_b: &Buffer,
    packed_c: &Buffer,
    scales_c: &Buffer,
    biases_c: &Buffer,
    out_c: &Buffer,
) -> Result<(), GpuError> {
    if !row_fused() {
        return Err(GpuError::Encode(
            "this build carries no fused row kernels; build with NN_ROW_FUSED=1".to_owned(),
        ));
    }
    if !q4_row_serves(in_features) {
        return Err(GpuError::Encode(format!(
            "a fused row matmul needs a width that is a multiple of {Q4_ROW_WIDTH}, got \
             {in_features}"
        )));
    }
    if tokens == 0 || tokens > Q4_ROW_MAX_TOKENS {
        return Err(GpuError::Encode(format!(
            "a fused row matmul folds between one and {Q4_ROW_MAX_TOKENS} tokens, got {tokens}"
        )));
    }
    encoder.bind(0, x);
    encoder.bind(1, packed_a);
    encoder.bind(2, scales_a);
    encoder.bind(3, biases_a);
    encoder.bind(4, out_a);
    encoder.bind(5, packed_b);
    encoder.bind(6, scales_b);
    encoder.bind(7, biases_b);
    encoder.bind(8, out_b);
    encoder.bind(9, packed_c);
    encoder.bind(10, scales_c);
    encoder.bind(11, biases_c);
    encoder.bind(12, out_c);
    encoder.set_u32x4(
        13,
        [
            tokens as u32,
            out_features_a as u32,
            out_features_b as u32,
            out_features_c as u32,
        ],
    );
    encoder.set_u32x4(14, [in_features as u32, 0, 0, 0]);
    let rows = out_features_a + out_features_b + out_features_c;
    encoder.dispatch_threadgroups(Q4_ROW_FUSED3_KERNEL, rows, 1, Q4_ROW_LANES)?;
    Ok(())
}

/// Bind and dispatch one split-K row matmul: the split kernel folds each
/// (row, slice) into the partials scratch, and the reduce kernel adds the
/// slices in slice order. Two dispatches, one encoder.
///
/// The effective slice count is the build's factor capped by the width's own
/// block count, so a shallow row splits less than the factor states; the
/// caller checks [`q4_row_splitk_serves`] first.
///
/// # Errors
///
/// Returns [`GpuError::Encode`] when the build carries no split-K kernels
/// (the default), when the width is not a multiple of the row kernel's
/// blocks, when the width splits into fewer than two slices, or when the
/// token count leaves the row kernel's bound.
#[allow(clippy::too_many_arguments)]
pub fn encode_q4_matmul_row_splitk(
    encoder: &Encoder<'_>,
    tokens: usize,
    out_features: usize,
    in_features: usize,
    x: &Buffer,
    packed: &Buffer,
    scales: &Buffer,
    biases: &Buffer,
    partials: &Buffer,
    out: &Buffer,
) -> Result<(), GpuError> {
    if !row_splitk_enabled() {
        return Err(GpuError::Encode(
            "this build carries no split-K row kernels; build with NN_ROW_SPLITK=8 or 4".to_owned(),
        ));
    }
    if !q4_row_serves(in_features) {
        return Err(GpuError::Encode(format!(
            "a split-K row matmul needs a width that is a multiple of {Q4_ROW_WIDTH}, got \
             {in_features}"
        )));
    }
    let slices = q4_row_splitk_slices(in_features);
    if slices < 2 {
        return Err(GpuError::Encode(format!(
            "a split-K row matmul needs a width that splits into at least two blocks of \
             {Q4_ROW_WIDTH}, got {in_features}"
        )));
    }
    if tokens == 0 || tokens > Q4_ROW_MAX_TOKENS {
        return Err(GpuError::Encode(format!(
            "a split-K row matmul folds between one and {Q4_ROW_MAX_TOKENS} tokens, got {tokens}"
        )));
    }
    let blocks = in_features / Q4_ROW_WIDTH;
    let base = blocks / slices;
    let rem = blocks % slices;

    // The split: one threadgroup per (row, slice).
    encoder.bind(0, x);
    encoder.bind(1, packed);
    encoder.bind(2, scales);
    encoder.bind(3, biases);
    encoder.bind(4, partials);
    encoder.set_u32x4(
        5,
        [
            tokens as u32,
            out_features as u32,
            in_features as u32,
            slices as u32,
        ],
    );
    encoder.set_u32x2(6, [base as u32, rem as u32]);
    encoder.dispatch_threadgroups(Q4_ROW_SPLITK_KERNEL, out_features, slices, Q4_ROW_LANES)?;
    encoder.memory_barrier_buffers();

    // The reduce: one threadgroup per row, the slices added in slice order.
    encoder.bind(0, partials);
    encoder.bind(1, out);
    encoder.set_u32x4(
        2,
        [
            tokens as u32,
            out_features as u32,
            in_features as u32,
            slices as u32,
        ],
    );
    encoder.dispatch_threadgroups(Q4_ROW_SPLITK_REDUCE_KERNEL, out_features, 1, Q4_ROW_LANES)?;
    Ok(())
}

// ---------------------------------------------------------------------------
// The split affine 4-bit matmul
// ---------------------------------------------------------------------------

/// The kernel that folds one slice of the input's columns.
pub const Q4_SPLIT_KERNEL: &str = "q4_matmul_split";

/// The kernel that adds one output row's slices together.
pub const Q4_SPLIT_REDUCE_KERNEL: &str = "q4_matmul_split_reduce";

/// The most slices the split matmul may cut the input's columns into.
///
/// The bound is a resource bound and a measurement: the slices' partials are
/// `out_features * splits * rows` floats, and the measurement that chose the
/// split count turned over well below this.
pub const Q4_SPLIT_MAX_SLICES: usize = 16;

/// The most output rows the split matmul serves.
///
/// The one-row kernel gives one lane to each output row, so a projection of
/// at most this many rows is a grid of at most sixteen threadgroups, and the
/// device is idle next to it. The split gives each row's reduction to a slice
/// of the input's columns instead, which is worth eight to nine times on the
/// gated delta's forty-eight-row projections.
pub const Q4_SPLIT_MAX_OUTPUT_ROWS: usize = 1024;

/// Whether a projection's shape is one the split matmul serves.
///
/// The projection has to have few enough output rows for the one-row kernel to
/// starve, and the input's groups have to divide among the slices.
pub fn q4_split_serves(out_features: usize, in_features: usize) -> bool {
    out_features <= Q4_SPLIT_MAX_OUTPUT_ROWS
        && in_features.is_multiple_of(Q4_GROUP)
        && q4_split_count(in_features / Q4_GROUP, Q4_SPLIT_MAX_SLICES) > 1
}

/// How many slices the input's groups are cut into.
///
/// The count is the largest whole number of slices that divides the input's
/// groups evenly, so every slice owns the same number of groups and no thread
/// reads past the row's end.
pub fn q4_split_count(groups: usize, wanted: usize) -> usize {
    let mut best = 1;
    for candidate in 1..=wanted.min(groups) {
        if groups.is_multiple_of(candidate) && candidate > best {
            best = candidate;
        }
    }
    best
}

/// The shape of one split affine 4-bit matmul.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Q4SplitShape {
    /// How many rows the call folds.
    pub rows: usize,
    /// How many output rows the weight has.
    pub out_features: usize,
    /// How wide one input row is.
    pub in_features: usize,
    /// How many slices the input's columns are cut into.
    pub splits: usize,
}

impl Q4SplitShape {
    /// Check the shape.
    ///
    /// The width has to be a whole number of groups, because one scale and
    /// one bias cover each group of sixty-four values, and the groups have to
    /// divide among the slices evenly, so that every slice owns the same
    /// number of groups.
    ///
    /// # Errors
    ///
    /// Returns [`GpuError::Encode`] when the width is not a whole number of
    /// groups, when the groups do not divide among the slices, or when a
    /// dimension is zero.
    pub fn new(
        rows: usize,
        out_features: usize,
        in_features: usize,
        splits: usize,
    ) -> Result<Self, GpuError> {
        if rows == 0 || out_features == 0 || in_features == 0 {
            return Err(GpuError::Encode(
                "a split affine 4-bit matmul needs every dimension to be non-zero".to_owned(),
            ));
        }
        if !in_features.is_multiple_of(Q4_GROUP) {
            return Err(GpuError::Encode(format!(
                "a split affine 4-bit matmul needs a width that is a whole number of groups of \
                 {Q4_GROUP}, got {in_features}"
            )));
        }
        let groups = in_features / Q4_GROUP;
        if splits == 0 || !groups.is_multiple_of(splits) {
            return Err(GpuError::Encode(format!(
                "a split affine 4-bit matmul needs the {groups} groups of its width to divide \
                 among {splits} slices"
            )));
        }
        Ok(Self {
            rows,
            out_features,
            in_features,
            splits,
        })
    }

    /// The `dims` argument the kernel takes.
    pub fn config(&self) -> [u32; 4] {
        [
            self.out_features as u32,
            self.in_features as u32,
            self.rows as u32,
            self.splits as u32,
        ]
    }

    /// The `dims` argument the merge takes.
    pub fn reduce_config(&self) -> [u32; 3] {
        [
            self.out_features as u32,
            self.rows as u32,
            self.splits as u32,
        ]
    }

    /// The floats the call's partials hold.
    pub fn partial_floats(&self) -> usize {
        self.out_features * self.splits * self.rows
    }
}

/// Bind and dispatch one split affine 4-bit matmul.
///
/// The call is two dispatches: the slices' fold and the merge that adds them.
#[allow(clippy::too_many_arguments)]
pub fn encode_q4_matmul_split(
    encoder: &Encoder<'_>,
    shape: Q4SplitShape,
    x: &Buffer,
    packed: &Buffer,
    scales: &Buffer,
    biases: &Buffer,
    partial: &Buffer,
    out: &Buffer,
) -> Result<(), GpuError> {
    encoder.bind(0, x);
    encoder.bind(1, packed);
    encoder.bind(2, scales);
    encoder.bind(3, biases);
    encoder.bind(4, partial);
    encoder.set_u32x4(5, shape.config());
    encoder.dispatch(
        Q4_SPLIT_KERNEL,
        shape.out_features,
        shape.splits,
        shape.rows,
    )?;
    encoder.bind(0, partial);
    encoder.bind(1, out);
    encoder.set_u32x3(2, shape.reduce_config());
    encoder.dispatch(Q4_SPLIT_REDUCE_KERNEL, shape.out_features, shape.rows, 1)?;
    Ok(())
}

// ---------------------------------------------------------------------------
// The block affine 4-bit matmul
// ---------------------------------------------------------------------------

/// The kernel that runs one block affine 4-bit matmul.
pub const Q4_BLOCK_KERNEL: &str = "q4_matmul_block";

/// The rows one block affine 4-bit matmul may carry.
///
/// The bound is a compile-time ceiling in the kernel, because the kernel's
/// accumulator is an array and an array indexed by a runtime row count lives
/// in thread memory rather than in registers. The host and the kernel carry
/// the same number, so the two cannot drift apart without this constant moving
/// in both.
pub const Q4_BLOCK_MAX_ROWS: usize = 16;

/// The lanes one block affine 4-bit matmul's threadgroup holds.
///
/// The kernel gives one lane to each (output row, block row), so the threadgroup
/// holds [`Q4_BLOCK_ROWS_PER_GROUP`] output rows' worth of block rows. The
/// number is a multiple of the simdgroup width, because the kernel's staging
/// load has every lane of the threadgroup taking part.
pub const Q4_BLOCK_LANES: usize = 64;

/// The output rows one block affine 4-bit matmul's threadgroup holds.
///
/// The kernel's threadgroup is this many output rows wide, and the lanes of a
/// threadgroup are the product of this number and [`Q4_BLOCK_MAX_ROWS`]. The
/// host and the kernel carry the same number, so the two cannot drift apart
/// without this constant moving in both.
pub const Q4_BLOCK_ROWS_PER_GROUP: usize = Q4_BLOCK_LANES / Q4_BLOCK_MAX_ROWS;

/// The shape of one block affine 4-bit matmul.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BlockMatmulShape {
    /// How many rows the block carries.
    pub rows: usize,
    /// How many output rows the weight has.
    pub out_features: usize,
    /// How wide one input row is.
    pub in_features: usize,
}

impl BlockMatmulShape {
    /// Check the shape.
    ///
    /// The width has to be a whole number of groups, because one scale and
    /// one bias cover each group of sixty-four values, and the row count has
    /// to fit the kernel's register budget.
    ///
    /// # Errors
    ///
    /// Returns [`GpuError::Encode`] when the width is not a whole number of
    /// groups, when a dimension is zero, or when the row count is above the
    /// kernel's ceiling.
    pub fn new(rows: usize, out_features: usize, in_features: usize) -> Result<Self, GpuError> {
        if rows == 0 || out_features == 0 || in_features == 0 {
            return Err(GpuError::Encode(
                "a block affine 4-bit matmul needs every dimension to be non-zero".to_owned(),
            ));
        }
        if rows > Q4_BLOCK_MAX_ROWS {
            return Err(GpuError::Encode(format!(
                "a block affine 4-bit matmul carries at most {Q4_BLOCK_MAX_ROWS} rows, got {rows}"
            )));
        }
        if !in_features.is_multiple_of(Q4_GROUP) {
            return Err(GpuError::Encode(format!(
                "a block affine 4-bit matmul needs a width that is a whole number of groups of \
                 {Q4_GROUP}, got {in_features}"
            )));
        }
        Ok(Self {
            rows,
            out_features,
            in_features,
        })
    }

    /// The `dims` argument the kernel takes.
    pub fn config(&self) -> [u32; 4] {
        [
            self.rows as u32,
            self.out_features as u32,
            self.in_features as u32,
            Q4_BLOCK_MAX_ROWS as u32,
        ]
    }

    /// The threadgroups the grid holds.
    ///
    /// One threadgroup holds [`Q4_BLOCK_ROWS_PER_GROUP`] output rows, and the
    /// last one is short when the output does not divide by that. A short
    /// threadgroup is safe here because every lane of it reaches every barrier;
    /// the lanes past the last output row do their share of the staging and
    /// nothing else.
    pub fn dispatch_groups(&self) -> usize {
        self.out_features.div_ceil(Q4_BLOCK_ROWS_PER_GROUP)
    }
}

/// Bind and dispatch the block affine 4-bit matmul.
///
/// One lane owns one (output row, block row), so the block's rows are spread
/// across the grid rather than held in one lane's registers: a sixteen-row
/// block over a 5120-wide projection is 81920 lanes, where a threadgroup per
/// output row would be 5120. The weight is staged in threadgroup memory by a
/// coalesced load, so the block's rows share one read of it.
///
/// Each row's sum is folded in the order the one-row kernel folds it, so the
/// two agree bit for bit.
pub fn encode_q4_matmul_block(
    encoder: &Encoder<'_>,
    shape: BlockMatmulShape,
    x: &Buffer,
    packed: &Buffer,
    scales: &Buffer,
    biases: &Buffer,
    out: &Buffer,
) -> Result<(), GpuError> {
    encoder.bind(0, x);
    encoder.bind(1, packed);
    encoder.bind(2, scales);
    encoder.bind(3, biases);
    encoder.bind(4, out);
    encoder.set_u32x4(5, shape.config());
    // One threadgroup per group of output rows, and the weight is staged by
    // the whole group.
    encoder.dispatch_threadgroups(Q4_BLOCK_KERNEL, shape.dispatch_groups(), 1, Q4_BLOCK_LANES)?;
    Ok(())
}

// ---------------------------------------------------------------------------
// The simdgroup-matrix affine 4-bit matmul
// ---------------------------------------------------------------------------

/// The kernel that runs one simdgroup-matrix affine 4-bit matmul.
pub const Q4_MMA_KERNEL: &str = "q4_matmul_mma";

/// The lanes one simdgroup-matrix affine 4-bit matmul's threadgroup holds.
///
/// Four simdgroups of thirty-two. The kernel's fold is a simdgroup operation,
/// so the threadgroup's lanes are a whole number of simdgroups.
pub const Q4_MMA_LANES: usize = 128;

/// The activation rows one threadgroup of the simdgroup-matrix matmul holds.
///
/// The activation's rows are the grid's dimension, so this is the number of rows
/// that share one read of the weight. The weight's traffic is `rows / this`
/// rather than `rows`.
pub const Q4_MMA_ROWS_PER_GROUP: usize = 64;

/// The output columns one threadgroup of the simdgroup-matrix matmul holds.
pub const Q4_MMA_OUT_PER_GROUP: usize = 32;

/// The shape of one simdgroup-matrix affine 4-bit matmul.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MmaMatmulShape {
    /// How many rows the block carries.
    pub rows: usize,
    /// How many output rows the weight has.
    pub out_features: usize,
    /// How wide one input row is.
    pub in_features: usize,
}

impl MmaMatmulShape {
    /// Check the shape.
    ///
    /// The width has to be a whole number of groups, because one scale and one
    /// bias cover each group of sixty-four values.
    ///
    /// # Errors
    ///
    /// Returns [`GpuError::Encode`] when the width is not a whole number of
    /// groups or when a dimension is zero.
    pub fn new(rows: usize, out_features: usize, in_features: usize) -> Result<Self, GpuError> {
        if rows == 0 || out_features == 0 || in_features == 0 {
            return Err(GpuError::Encode(
                "a simdgroup-matrix affine 4-bit matmul needs every dimension to be non-zero"
                    .to_owned(),
            ));
        }
        if !in_features.is_multiple_of(Q4_GROUP) {
            return Err(GpuError::Encode(format!(
                "a simdgroup-matrix affine 4-bit matmul needs a width that is a whole number of \
                 groups of {Q4_GROUP}, got {in_features}"
            )));
        }
        Ok(Self {
            rows,
            out_features,
            in_features,
        })
    }

    /// The `dims` argument the kernel takes.
    pub fn config(&self) -> [u32; 4] {
        [
            self.rows as u32,
            self.out_features as u32,
            self.in_features as u32,
            0,
        ]
    }

    /// The threadgroups the grid holds, as (output columns, activation rows).
    ///
    /// The last threadgroup of either direction is short when the shape does not
    /// divide by that direction's tile. A short threadgroup is safe here because
    /// every lane of it reaches every barrier; the kernel stages the short tile
    /// and copies it out with bounds of its own.
    pub fn dispatch_groups(&self) -> (usize, usize) {
        (
            self.out_features.div_ceil(Q4_MMA_OUT_PER_GROUP),
            self.rows.div_ceil(Q4_MMA_ROWS_PER_GROUP),
        )
    }
}

/// Bind and dispatch the simdgroup-matrix affine 4-bit matmul.
///
/// The threadgroup holds [`Q4_MMA_ROWS_PER_GROUP`] activation rows and
/// [`Q4_MMA_OUT_PER_GROUP`] output columns. The weight for the threadgroup's
/// chunk is dequantised into threadgroup memory once and folded by the simdgroup
/// matrix unit, so the weight's traffic is the block's rows over
/// [`Q4_MMA_ROWS_PER_GROUP`] rather than the block's rows.
///
/// The fold is the matrix unit's, so this kernel agrees with the one-row kernel
/// to a tolerance rather than bit for bit.
pub fn encode_q4_matmul_mma(
    encoder: &Encoder<'_>,
    shape: MmaMatmulShape,
    x: &Buffer,
    packed: &Buffer,
    scales: &Buffer,
    biases: &Buffer,
    out: &Buffer,
) -> Result<(), GpuError> {
    encoder.bind(0, x);
    encoder.bind(1, packed);
    encoder.bind(2, scales);
    encoder.bind(3, biases);
    encoder.bind(4, out);
    encoder.set_u32x4(5, shape.config());
    let (columns, rows) = shape.dispatch_groups();
    encoder.dispatch_threadgroups(Q4_MMA_KERNEL, columns, rows, Q4_MMA_LANES)?;
    Ok(())
}

/// Intermediate activation storage precision for prefill projections.
///
/// The residual stream (`x`), RMSNorm reductions, and Gated DeltaNet recurrent
/// states always remain in `FP32` regardless of `ActivationFormat`.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ActivationFormat {
    /// Hardware-routed opt-in (`int8` W4A8 on Apple10 Metal 4 for `rows >= 32`
    /// wide Q4G64 projections; `bf16` elsewhere).
    Auto,
    /// Full FP32 intermediate activations (strict reference precision).
    Fp32,
    /// BF16/FP16 intermediate MLP/prefill activations (default; strictly non-W4A8
    /// for aligned BF16 benchmarks and exact greedy parity).
    #[default]
    Bf16,
    /// Dynamic per-row per-64-group INT8 activations (`W4A8` on Apple10 Metal 4
    /// for `rows >= 32` wide Q4G64 projections; falls back to `bf16` elsewhere).
    Int8,
}

impl ActivationFormat {
    /// Canonical lowercase CLI/config name.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Fp32 => "fp32",
            Self::Bf16 => "bf16",
            Self::Int8 => "int8",
        }
    }

    /// Whether this format admits Apple10 Metal 4 W4A8 prefill projections.
    pub const fn uses_w4a8_prefill(self) -> bool {
        matches!(self, Self::Auto | Self::Int8)
    }

    /// Whether this format admits BF16/FP16 prefill intermediate fusions on
    /// devices or shapes that do not take W4A8.
    pub const fn uses_bf16_prefill(self) -> bool {
        matches!(self, Self::Auto | Self::Bf16 | Self::Int8)
    }
}

impl std::fmt::Display for ActivationFormat {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

impl std::str::FromStr for ActivationFormat {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.trim().to_ascii_lowercase().as_str() {
            "auto" => Ok(Self::Auto),
            "fp32" | "f32" => Ok(Self::Fp32),
            "bf16" => Ok(Self::Bf16),
            "int8" | "i8" | "w4a8" => Ok(Self::Int8),
            other => Err(format!(
                "unsupported activation format {other:?}; expected one of: auto, int8, bf16, fp32"
            )),
        }
    }
}

/// Fused FP32 SwiGLU kernel writing directly into a padded FP16 activation buffer.
pub const SWIGLU_F32_TO_F16_KERNEL: &str = "swiglu_f32_to_f16";

/// Fused BF16 SwiGLU kernel writing directly into a padded FP16 activation buffer.
pub const SWIGLU_BF16_TO_F16_KERNEL: &str = "swiglu_bf16_to_f16";

const SWIGLU_FUSED_LANES: usize = 64;
const SWIGLU_FUSED_COLS_PER_GROUP: usize = SWIGLU_FUSED_LANES * 4;

/// Encode fused `SiLU(gate_f32) * linear_f32 -> half` into `[padded_rows, cols]`.
pub fn encode_swiglu_f32_to_f16(
    encoder: &Encoder<'_>,
    rows: usize,
    cols: usize,
    padded_rows: usize,
    gate_f32: &Buffer,
    linear_f32: &Buffer,
    out_half: &Buffer,
) -> Result<(), GpuError> {
    if rows == 0 || cols == 0 || padded_rows < rows {
        return Err(GpuError::Encode(
            "swiglu_f32_to_f16 requires non-zero rows/cols and padded_rows >= rows".into(),
        ));
    }
    let in_bytes = rows
        .checked_mul(cols)
        .and_then(|n| n.checked_mul(size_of::<f32>()))
        .ok_or_else(|| GpuError::Encode("swiglu_f32_to_f16 input byte size overflow".into()))?;
    let out_bytes = padded_rows
        .checked_mul(cols)
        .and_then(|n| n.checked_mul(size_of::<u16>()))
        .ok_or_else(|| GpuError::Encode("swiglu_f32_to_f16 output byte size overflow".into()))?;
    for (buf, align, needed, label) in [
        (gate_f32, size_of::<f32>(), in_bytes, "gate_f32"),
        (linear_f32, size_of::<f32>(), in_bytes, "linear_f32"),
        (out_half, size_of::<u16>(), out_bytes, "out_half"),
    ] {
        if !buf.span.start.is_multiple_of(align) || buf.len() < needed {
            return Err(GpuError::Encode(format!(
                "swiglu_f32_to_f16 {label} buffer invalid (len={}, offset={}, needed={needed})",
                buf.len(),
                buf.span.start
            )));
        }
    }
    encoder.bind(0, gate_f32);
    encoder.bind(1, linear_f32);
    encoder.bind(2, out_half);
    encoder.set_u32x3(3, [rows as u32, cols as u32, padded_rows as u32]);
    encoder.dispatch_threadgroups(
        SWIGLU_F32_TO_F16_KERNEL,
        cols.div_ceil(SWIGLU_FUSED_COLS_PER_GROUP),
        padded_rows,
        SWIGLU_FUSED_LANES,
    )
}

/// Encode fused `SiLU(gate_bf16) * linear_bf16 -> half` into `[padded_rows, cols]`.
///
/// Rows in `rows..padded_rows` are zero-filled so Metal 4 tensor tiles never
/// read uninitialized memory past the active block.
pub fn encode_swiglu_bf16_to_f16(
    encoder: &Encoder<'_>,
    rows: usize,
    cols: usize,
    padded_rows: usize,
    gate_bf16: &Buffer,
    linear_bf16: &Buffer,
    out_half: &Buffer,
) -> Result<(), GpuError> {
    if rows == 0 || cols == 0 || padded_rows < rows {
        return Err(GpuError::Encode(
            "swiglu_bf16_to_f16 requires non-zero rows/cols and padded_rows >= rows".into(),
        ));
    }
    let in_bytes = rows
        .checked_mul(cols)
        .and_then(|n| n.checked_mul(size_of::<u16>()))
        .ok_or_else(|| GpuError::Encode("swiglu_bf16_to_f16 input byte size overflow".into()))?;
    let out_bytes = padded_rows
        .checked_mul(cols)
        .and_then(|n| n.checked_mul(size_of::<u16>()))
        .ok_or_else(|| GpuError::Encode("swiglu_bf16_to_f16 output byte size overflow".into()))?;
    for (buf, needed, label) in [
        (gate_bf16, in_bytes, "gate_bf16"),
        (linear_bf16, in_bytes, "linear_bf16"),
        (out_half, out_bytes, "out_half"),
    ] {
        if !buf.span.start.is_multiple_of(size_of::<u16>()) || buf.len() < needed {
            return Err(GpuError::Encode(format!(
                "swiglu_bf16_to_f16 {label} buffer invalid (len={}, offset={}, needed={needed})",
                buf.len(),
                buf.span.start
            )));
        }
    }
    encoder.bind(0, gate_bf16);
    encoder.bind(1, linear_bf16);
    encoder.bind(2, out_half);
    encoder.set_u32x3(3, [rows as u32, cols as u32, padded_rows as u32]);
    encoder.dispatch_threadgroups(
        SWIGLU_BF16_TO_F16_KERNEL,
        cols.div_ceil(SWIGLU_FUSED_COLS_PER_GROUP),
        padded_rows,
        SWIGLU_FUSED_LANES,
    )
}

// ---------------------------------------------------------------------------
// The half-operand simdgroup-matrix affine 4-bit matmul
// ---------------------------------------------------------------------------

/// The kernel that runs one half-operand simdgroup-matrix affine 4-bit matmul.
pub const Q4_HALF_MMA_KERNEL: &str = "q4_matmul_mma_half";

/// The kernel that converts an FP32 activation block to FP16 for `wide_gemm`.
pub const MMA_F32_TO_F16_KERNEL: &str = "mma_f32_to_f16";

/// The kernel that runs the Apple8 wide-M FP16-activation Q4 GEMM (`wide_gemm`).
pub const Q4_HALF_MMA_WIDE_KERNEL: &str = "q4_matmul_mma_half_wide";

/// The kernel that runs `wide_gemm` and writes BF16 (`ushort`) outputs.
pub const Q4_HALF_MMA_WIDE_BF16_KERNEL: &str = "q4_matmul_mma_half_wide_bf16";

/// The kernel that dequantizes `Q4G64` weights into column-tiled `[out / 64, in, 64]` FP16.
pub const Q4_DEQUANT_F16_TILED_KERNEL: &str = "q4_dequant_f16_tiled";

/// The kernel that runs Apple8 wide-M FP16-activation `Q8G64` GEMM (`64x64x32`).
pub const Q8_HALF_MMA_WIDE_KERNEL: &str = "q8_matmul_mma_half_wide";

/// The kernel that runs Apple8 wide-M FP16-activation `Q8G64` GEMM writing BF16 outputs.
pub const Q8_HALF_MMA_WIDE_BF16_KERNEL: &str = "q8_matmul_mma_half_wide_bf16";

/// The kernel that dequantizes `Q8G64` weights into column-tiled `[out / 64, in, 64]` FP16.
pub const Q8_DEQUANT_F16_TILED_KERNEL: &str = "q8_dequant_f16_tiled";

/// The kernel that multiplies pre-converted FP16 activations by tiled FP16 weights (FP32 output).
pub const F16_MATMUL_MMA_TILED_KERNEL: &str = "f16_matmul_mma_tiled";

/// The kernel that multiplies pre-converted FP16 activations by tiled FP16 weights (BF16 output).
pub const F16_MATMUL_MMA_TILED_BF16_KERNEL: &str = "f16_matmul_mma_tiled_bf16";

/// Minimum row count where `wide_gemm` pre-converts activations to FP16 once
/// before dispatching [`Q4_HALF_MMA_WIDE_KERNEL`] / [`Q8_HALF_MMA_WIDE_KERNEL`].
pub const Q4_WIDE_GEMM_MIN_ROWS: usize = 64;

/// Minimum row count where two-pass pre-tiled weight dequantization
/// (`q{4,8}_dequant_f16_tiled` + `f16_matmul_mma_tiled`) beats fused `wide_gemm`
/// on Apple8 (`M2 Ultra` physical Roofline crossover rounded to `BM = 64`).
pub const Q4_TILED_WIDE_MIN_ROWS: usize = 320;

/// Alias for the Apple8 two-pass tiled dequantization row crossover (`320`).
pub const APPLE8_TILED_DEQUANT_MIN_ROWS: usize = Q4_TILED_WIDE_MIN_ROWS;

/// Threadgroup width of [`MMA_F32_TO_F16_KERNEL`].
const MMA_F32_TO_F16_LANES: usize = 256;

/// Threadgroup width of [`Q4_HALF_MMA_WIDE_KERNEL`].
pub const Q4_HALF_MMA_WIDE_LANES: usize = 128;

/// Tile dimensions of [`Q4_HALF_MMA_WIDE_KERNEL`].
const Q4_HALF_MMA_WIDE_TILE: usize = 64;

fn wide_gemm_eligible(
    supports_half_mma: bool,
    supports_tensor_matmul: bool,
    disable_wide_gemm: bool,
    routing_offers_wide_gemm: bool,
    mut pipeline_fits: impl FnMut(&'static str, usize) -> bool,
) -> bool {
    !disable_wide_gemm
        && supports_half_mma
        && !supports_tensor_matmul
        && routing_offers_wide_gemm
        && pipeline_fits(MMA_F32_TO_F16_KERNEL, MMA_F32_TO_F16_LANES)
        && pipeline_fits(Q4_HALF_MMA_WIDE_KERNEL, Q4_HALF_MMA_WIDE_LANES)
}

// The tile variant the metallib beside this source was compiled with.
//
// `hack/build-metallib.sh` writes these constants from `NN_HALF_VARIANT`, and
// the compile that produced `kernels/build/genie.metallib` took the same
// three numbers as `-D` macros, so the dispatch below and the kernel's own
// tile are one decision. The names the include defines are the file's
// contract with the script: `NN_HALF_VARIANT_ID`, `NN_HALF_COLS`,
// `NN_HALF_ROWS`, `NN_HALF_THREADS`.
include!(concat!(
    env!("OUT_DIR"),
    "/kernels-build/nn_half_variant.rs"
));

/// The lanes one half-operand simdgroup-matrix matmul's threadgroup holds.
///
/// A multiple of thirty-two, because the fold's lanes are simdgroups. The
/// shipped shape is four simdgroups, the direct-lane-load screen's winner
/// (`r64c64t128`).
pub const Q4_HALF_MMA_LANES: usize = NN_HALF_THREADS;

/// The activation rows one threadgroup of the half-operand matmul holds.
pub const Q4_HALF_MMA_ROWS_PER_GROUP: usize = NN_HALF_ROWS;

/// The output columns one threadgroup of the half-operand matmul holds.
///
/// The width is what sets the activation's traffic: the activation is read
/// once for every group of output columns the grid walks, and a wider group
/// reads it fewer times. The shipped width is sixty-four columns, which the
/// sweep measured and the direct-lane-load screen kept.
pub const Q4_HALF_MMA_OUT_PER_GROUP: usize = NN_HALF_COLS;

/// The tile variant this build's metallib was compiled with.
///
/// The shipped default reads its matrix id (`r64c64t128`); a variant build
/// reads the id it was built with. A report that names which shape it measured
/// names this.
pub fn half_mma_variant() -> &'static str {
    NN_HALF_VARIANT_ID
}

/// The shape of one half-operand simdgroup-matrix affine 4-bit matmul.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HalfMmaMatmulShape {
    /// How many rows the block carries.
    pub rows: usize,
    /// How many output rows the weight has.
    pub out_features: usize,
    /// How wide one input row is.
    pub in_features: usize,
}

impl HalfMmaMatmulShape {
    /// Check the shape.
    ///
    /// The width has to be a whole number of groups, because one scale and one
    /// bias cover each group of sixty-four values.
    ///
    /// # Errors
    ///
    /// Returns [`GpuError::Encode`] when the width is not a whole number of
    /// groups or when a dimension is zero.
    pub fn new(rows: usize, out_features: usize, in_features: usize) -> Result<Self, GpuError> {
        if rows == 0 || out_features == 0 || in_features == 0 {
            return Err(GpuError::Encode(
                "a half-operand simdgroup-matrix affine 4-bit matmul needs every dimension to be \
                 non-zero"
                    .to_owned(),
            ));
        }
        if !in_features.is_multiple_of(Q4_GROUP) {
            return Err(GpuError::Encode(format!(
                "a half-operand simdgroup-matrix affine 4-bit matmul needs a width that is a whole \
                 number of groups of {Q4_GROUP}, got {in_features}"
            )));
        }
        Ok(Self {
            rows,
            out_features,
            in_features,
        })
    }

    /// The `dims` argument the kernel takes.
    pub fn config(&self) -> [u32; 4] {
        [
            self.rows as u32,
            self.out_features as u32,
            self.in_features as u32,
            0,
        ]
    }

    /// Whether the output width is a whole number of output tiles.
    ///
    /// A narrow width keeps exact float32 operands: the GDN decay gates
    /// project to forty-eight columns, and the recurrence reads those
    /// products exactly, so the gate projections never take the half
    /// kernel's half-precision staging even though the half kernel's bounds
    /// would now serve them. The half kernel keeps its own column bounds as
    /// defense in depth. Which exact kernel a narrow width takes is the
    /// narrow route's own question: several rows take [`Q4_NARROW_KERNEL`],
    /// and one row keeps [`Q4_SCALAR_KERNEL`].
    fn has_full_output_tiles(&self) -> bool {
        self.out_features.is_multiple_of(Q4_HALF_MMA_OUT_PER_GROUP)
    }

    /// The threadgroups the grid holds, as (output columns, activation rows).
    ///
    /// The wrapper dispatches this grid only when the output width contains
    /// whole tiles. The kernel still stages the last tile's surplus columns
    /// as zero and bounds its loads and its stores, so the grid is well
    /// formed for a rounded-up width regardless. A short activation-row tile
    /// is bounded the same way.
    pub fn dispatch_groups(&self) -> (usize, usize) {
        (
            self.out_features.div_ceil(Q4_HALF_MMA_OUT_PER_GROUP),
            self.rows.div_ceil(Q4_HALF_MMA_ROWS_PER_GROUP),
        )
    }
}

/// Bind and dispatch the half-operand simdgroup-matrix affine 4-bit matmul.
///
/// The operands are staged as half and the accumulator is float32, so the
/// products are the products of half values and the kernel agrees with the
/// float32 reference to a tolerance rather than bit for bit. The tolerance is
/// pinned in `crates/metal/tests/test_affine4_half.rs`.
///
/// A whole-tile output width takes this kernel. A narrow width keeps exact
/// float32 operands — the GDN decay gates project to forty-eight columns and
/// the recurrence reads those products exactly — and takes
/// [`encode_q4_matmul_narrow`] when several activation rows fold together,
/// or the scalar float32 kernel when one row does.
///
/// # Errors
///
/// Returns an error if the shape or bindings are invalid, or dispatch fails.
pub fn encode_q4_matmul_mma_half(
    encoder: &Encoder<'_>,
    shape: HalfMmaMatmulShape,
    x: &Buffer,
    packed: &Buffer,
    scales: &Buffer,
    biases: &Buffer,
    out: &Buffer,
) -> Result<(), GpuError> {
    let buffers = [x, packed, scales, biases, out];
    if !shape.has_full_output_tiles() {
        if q4_narrow_serves(shape.rows, shape.out_features, shape.in_features) {
            return encode_q4_matmul_narrow(
                encoder,
                shape.rows,
                shape.out_features,
                shape.in_features,
                buffers,
            );
        }
        return encode_q4_matmul_scalar(
            encoder,
            shape.rows,
            shape.out_features,
            shape.in_features,
            buffers,
        );
    }
    check_q4_buffers(shape.rows, shape.out_features, shape.in_features, buffers)?;
    for (slot, buffer) in buffers.into_iter().enumerate() {
        encoder.bind(slot, buffer);
    }
    encoder.set_u32x4(5, shape.config());
    let (columns, rows) = shape.dispatch_groups();
    encoder.dispatch_threadgroups(Q4_HALF_MMA_KERNEL, columns, rows, Q4_HALF_MMA_LANES)?;
    Ok(())
}

/// Convert `[rows, in_features]` FP32 activations `x` to FP16 into `x_half`
/// for reuse across one or more [`encode_q4_matmul_mma_half_wide_f16`] calls.
///
/// # Errors
///
/// Returns an error if the dimensions overflow, `in_features` is not a whole
/// number of Q4 groups, or either buffer is misaligned or too short.
pub fn encode_mma_f32_to_f16(
    encoder: &Encoder<'_>,
    rows: usize,
    in_features: usize,
    x: &Buffer,
    x_half: &Buffer,
) -> Result<(), GpuError> {
    if rows == 0 || in_features == 0 || !in_features.is_multiple_of(Q4_GROUP) {
        return Err(GpuError::Encode(
            "mma_f32_to_f16 requires non-zero rows and a Q4-group-aligned input width".into(),
        ));
    }
    let elements = rows
        .checked_mul(in_features)
        .filter(|&count| u32::try_from(count).is_ok())
        .ok_or_else(|| GpuError::Encode("mma_f32_to_f16 activation index exceeds uint".into()))?;
    let needed_f32_bytes = elements
        .checked_mul(size_of::<f32>())
        .ok_or_else(|| GpuError::Encode("mma_f32_to_f16 f32 byte size overflow".into()))?;
    let needed_half_bytes = elements
        .checked_mul(size_of::<u16>())
        .ok_or_else(|| GpuError::Encode("wide_gemm half activation byte size overflow".into()))?;
    if !x.span.start.is_multiple_of(size_of::<f32>()) {
        return Err(GpuError::Encode(
            "mma_f32_to_f16 f32 activation buffer offset is misaligned".into(),
        ));
    }
    if x.len() < needed_f32_bytes {
        return Err(GpuError::Encode(format!(
            "mma_f32_to_f16 f32 activation buffer holds {} bytes, needs at least {needed_f32_bytes}",
            x.len()
        )));
    }
    if !x_half.span.start.is_multiple_of(size_of::<u16>()) {
        return Err(GpuError::Encode(
            "wide_gemm half activation buffer offset is misaligned".into(),
        ));
    }
    if x_half.len() < needed_half_bytes {
        return Err(GpuError::Encode(format!(
            "wide_gemm half activation buffer holds {} bytes, needs at least {needed_half_bytes}",
            x_half.len()
        )));
    }

    let count4 = elements / 4;
    encoder.bind(0, x);
    encoder.bind(1, x_half);
    encoder.set_u32(2, count4 as u32);
    encoder.dispatch_threadgroups(
        MMA_F32_TO_F16_KERNEL,
        count4.div_ceil(MMA_F32_TO_F16_LANES * 2),
        1,
        MMA_F32_TO_F16_LANES,
    )
}

/// Dispatch [`Q4_HALF_MMA_WIDE_KERNEL`] directly on a pre-converted FP16
/// activation buffer `x_half` (`[rows, in_features]`), avoiding redundant
/// [`MMA_F32_TO_F16_KERNEL`] dispatches when sibling projections share an input.
///
/// Requires `shape.has_full_output_tiles()` so narrow GDN decay gates never
/// take half-operand staging.
///
/// # Errors
///
/// Returns an error if the output width is not whole-tile aligned, buffer spans
/// or alignments are invalid, or dispatch fails.
pub fn encode_q4_matmul_mma_half_wide_f16(
    encoder: &Encoder<'_>,
    shape: HalfMmaMatmulShape,
    x_half: &Buffer,
    packed: &Buffer,
    scales: &Buffer,
    biases: &Buffer,
    out: &Buffer,
) -> Result<(), GpuError> {
    if !shape.has_full_output_tiles() {
        return Err(GpuError::Encode(format!(
            "wide_gemm requires whole {Q4_HALF_MMA_OUT_PER_GROUP}-column output tiles, got {}",
            shape.out_features
        )));
    }
    let [_, req_packed, req_scales, req_biases, req_out] =
        q4_required_bytes(shape.rows, shape.out_features, shape.in_features)?;
    let needed_half_bytes = shape
        .rows
        .checked_mul(shape.in_features)
        .and_then(|elems| elems.checked_mul(size_of::<u16>()))
        .ok_or_else(|| GpuError::Encode("wide_gemm half activation byte size overflow".into()))?;
    if !x_half.span.start.is_multiple_of(size_of::<u16>()) || x_half.len() < needed_half_bytes {
        return Err(GpuError::Encode(format!(
            "wide_gemm half activation buffer holds {} bytes (offset {}), needs {needed_half_bytes}",
            x_half.len(),
            x_half.span.start
        )));
    }
    for (buf, align, needed, label) in [
        (packed, size_of::<u32>(), req_packed, "packed"),
        (scales, size_of::<u16>(), req_scales, "scales"),
        (biases, size_of::<u16>(), req_biases, "biases"),
        (out, size_of::<f32>(), req_out, "out"),
    ] {
        if !buf.span.start.is_multiple_of(align) || buf.len() < needed {
            return Err(GpuError::Encode(format!(
                "wide_gemm {label} buffer invalid (len={}, offset={}, needed={needed})",
                buf.len(),
                buf.span.start
            )));
        }
    }

    encoder.bind(0, x_half);
    encoder.bind(1, packed);
    encoder.bind(2, scales);
    encoder.bind(3, biases);
    encoder.bind(4, out);
    encoder.set_u32x4(5, shape.config());
    encoder.dispatch_threadgroups(
        Q4_HALF_MMA_WIDE_KERNEL,
        shape.out_features.div_ceil(Q4_HALF_MMA_WIDE_TILE),
        shape.rows.div_ceil(Q4_HALF_MMA_WIDE_TILE),
        Q4_HALF_MMA_WIDE_LANES,
    )
}

/// Dispatch [`Q4_HALF_MMA_WIDE_BF16_KERNEL`] directly on a pre-converted FP16
/// activation buffer `x_half`, writing BF16 (`u16`) outputs into `out_bf16`.
#[allow(clippy::too_many_arguments)]
pub fn encode_q4_matmul_mma_half_wide_f16_bf16_out(
    encoder: &Encoder<'_>,
    shape: HalfMmaMatmulShape,
    x_half: &Buffer,
    packed: &Buffer,
    scales: &Buffer,
    biases: &Buffer,
    out_bf16: &Buffer,
) -> Result<(), GpuError> {
    if !shape.has_full_output_tiles() {
        return Err(GpuError::Encode(format!(
            "wide_gemm_bf16 requires whole {Q4_HALF_MMA_OUT_PER_GROUP}-column output tiles, got {}",
            shape.out_features
        )));
    }
    let [_, req_packed, req_scales, req_biases, _] =
        q4_required_bytes(shape.rows, shape.out_features, shape.in_features)?;
    let needed_half_bytes = shape
        .rows
        .checked_mul(shape.in_features)
        .and_then(|elems| elems.checked_mul(size_of::<u16>()))
        .ok_or_else(|| {
            GpuError::Encode("wide_gemm_bf16 half activation byte size overflow".into())
        })?;
    let needed_out_bytes = shape
        .rows
        .checked_mul(shape.out_features)
        .and_then(|elems| elems.checked_mul(size_of::<u16>()))
        .ok_or_else(|| GpuError::Encode("wide_gemm_bf16 output byte size overflow".into()))?;
    for (buf, align, needed, label) in [
        (x_half, size_of::<[u16; 8]>(), needed_half_bytes, "x_half"),
        (packed, size_of::<u32>(), req_packed, "packed"),
        (scales, size_of::<u16>(), req_scales, "scales"),
        (biases, size_of::<u16>(), req_biases, "biases"),
        (
            out_bf16,
            size_of::<[u16; 2]>(),
            needed_out_bytes,
            "out_bf16",
        ),
    ] {
        if !buf.span.start.is_multiple_of(align) || buf.len() < needed {
            return Err(GpuError::Encode(format!(
                "wide_gemm_bf16 {label} buffer invalid (len={}, offset={}, needed={needed})",
                buf.len(),
                buf.span.start
            )));
        }
    }

    encoder.bind(0, x_half);
    encoder.bind(1, packed);
    encoder.bind(2, scales);
    encoder.bind(3, biases);
    encoder.bind(4, out_bf16);
    encoder.set_u32x4(5, shape.config());
    encoder.dispatch_threadgroups(
        Q4_HALF_MMA_WIDE_BF16_KERNEL,
        shape.out_features.div_ceil(Q4_HALF_MMA_WIDE_TILE),
        shape.rows.div_ceil(Q4_HALF_MMA_WIDE_TILE),
        Q4_HALF_MMA_WIDE_LANES,
    )
}

/// Pre-convert `[rows, in_features]` activations to FP16 into `x_half` and
/// dispatch [`Q4_HALF_MMA_WIDE_KERNEL`].
///
/// Narrow output widths (`!shape.has_full_output_tiles()`) delegate to
/// [`encode_q4_matmul_mma_half`] so GDN decay gates retain exact FP32 operands.
///
/// # Errors
///
/// Returns an error if the shape or buffer spans are invalid, or dispatch fails.
#[allow(clippy::too_many_arguments)]
pub fn encode_q4_matmul_mma_half_wide(
    encoder: &Encoder<'_>,
    shape: HalfMmaMatmulShape,
    x: &Buffer,
    x_half: &Buffer,
    packed: &Buffer,
    scales: &Buffer,
    biases: &Buffer,
    out: &Buffer,
) -> Result<(), GpuError> {
    if !shape.has_full_output_tiles() {
        return encode_q4_matmul_mma_half(encoder, shape, x, packed, scales, biases, out);
    }
    check_q4_buffers(
        shape.rows,
        shape.out_features,
        shape.in_features,
        [x, packed, scales, biases, out],
    )?;
    encode_mma_f32_to_f16(encoder, shape.rows, shape.in_features, x, x_half)?;
    encoder.memory_barrier_buffers();
    encode_q4_matmul_mma_half_wide_f16(encoder, shape, x_half, packed, scales, biases, out)
}

/// Dequantize a whole-tile `Q4G64` weight `[out_features, in_features]` into
/// column-tiled `[out_features / 64, in_features, 64]` FP16 inside `w_tiled`.
///
/// # Errors
///
/// Returns an error if dimensions are not 64-aligned or any buffer is invalid.
pub fn encode_q4_dequant_f16_tiled(
    encoder: &Encoder<'_>,
    out_features: usize,
    in_features: usize,
    packed: &Buffer,
    scales: &Buffer,
    biases: &Buffer,
    w_tiled: &Buffer,
) -> Result<(), GpuError> {
    if out_features == 0
        || in_features == 0
        || !out_features.is_multiple_of(Q4_HALF_MMA_WIDE_TILE)
        || !in_features.is_multiple_of(Q4_GROUP)
    {
        return Err(GpuError::Encode(format!(
            "q4_dequant_f16_tiled requires 64-aligned non-zero (out, in), got ({out_features}, {in_features})"
        )));
    }
    let [_, req_packed, req_scales, req_biases, _] =
        q4_required_bytes(1, out_features, in_features)?;
    let req_tiled = out_features
        .checked_mul(in_features)
        .and_then(|elems| elems.checked_mul(size_of::<u16>()))
        .ok_or_else(|| GpuError::Encode("q4_dequant_f16_tiled byte size overflow".into()))?;
    for (buf, align, needed, label) in [
        (packed, size_of::<u32>(), req_packed, "packed"),
        (scales, size_of::<u16>(), req_scales, "scales"),
        (biases, size_of::<u16>(), req_biases, "biases"),
        (w_tiled, 16, req_tiled, "w_tiled"),
    ] {
        if !buf.span.start.is_multiple_of(align) || buf.len() < needed {
            return Err(GpuError::Encode(format!(
                "q4_dequant_f16_tiled {label} buffer invalid (len={}, offset={}, needed={needed})",
                buf.len(),
                buf.span.start
            )));
        }
    }
    encoder.bind(0, packed);
    encoder.bind(1, scales);
    encoder.bind(2, biases);
    encoder.bind(3, w_tiled);
    encoder.set_u32x4(4, [out_features as u32, in_features as u32, 0, 0]);
    encoder.dispatch_threadgroups(
        Q4_DEQUANT_F16_TILED_KERNEL,
        out_features / Q4_HALF_MMA_WIDE_TILE,
        in_features / Q4_GROUP,
        Q4_HALF_MMA_WIDE_LANES,
    )
}

/// Dispatch [`F16_MATMUL_MMA_TILED_KERNEL`] or [`F16_MATMUL_MMA_TILED_BF16_KERNEL`]
/// on pre-converted FP16 activations `x_half` and column-tiled FP16 weights `w_tiled`.
fn encode_f16_matmul_mma_tiled_inner(
    encoder: &Encoder<'_>,
    shape: HalfMmaMatmulShape,
    x_half: &Buffer,
    w_tiled: &Buffer,
    out: &Buffer,
    out_bf16: bool,
) -> Result<(), GpuError> {
    if !shape.has_full_output_tiles() {
        return Err(GpuError::Encode(format!(
            "f16_matmul_mma_tiled requires whole {Q4_HALF_MMA_WIDE_TILE}-column output tiles, got {}",
            shape.out_features
        )));
    }
    let req_half = shape
        .rows
        .checked_mul(shape.in_features)
        .and_then(|elems| elems.checked_mul(size_of::<u16>()))
        .ok_or_else(|| GpuError::Encode("f16_matmul_mma_tiled x_half size overflow".into()))?;
    let req_tiled = shape
        .out_features
        .checked_mul(shape.in_features)
        .and_then(|elems| elems.checked_mul(size_of::<u16>()))
        .ok_or_else(|| GpuError::Encode("f16_matmul_mma_tiled w_tiled size overflow".into()))?;
    let out_elem_bytes = if out_bf16 {
        size_of::<u16>()
    } else {
        size_of::<f32>()
    };
    let req_out = shape
        .rows
        .checked_mul(shape.out_features)
        .and_then(|elems| elems.checked_mul(out_elem_bytes))
        .ok_or_else(|| GpuError::Encode("f16_matmul_mma_tiled out size overflow".into()))?;
    let out_align = if out_bf16 {
        size_of::<[u16; 2]>()
    } else {
        size_of::<[f32; 2]>()
    };
    for (buf, align, needed, label) in [
        (x_half, size_of::<[u16; 8]>(), req_half, "x_half"),
        (w_tiled, size_of::<[u16; 8]>(), req_tiled, "w_tiled"),
        (out, out_align, req_out, "out"),
    ] {
        if !buf.span.start.is_multiple_of(align) || buf.len() < needed {
            return Err(GpuError::Encode(format!(
                "f16_matmul_mma_tiled {label} buffer invalid (len={}, offset={}, needed={needed})",
                buf.len(),
                buf.span.start
            )));
        }
    }
    encoder.bind(0, x_half);
    encoder.bind(1, w_tiled);
    encoder.bind(2, out);
    encoder.set_u32x4(3, shape.config());
    let kernel = if out_bf16 {
        F16_MATMUL_MMA_TILED_BF16_KERNEL
    } else {
        F16_MATMUL_MMA_TILED_KERNEL
    };
    encoder.dispatch_threadgroups(
        kernel,
        shape.out_features / Q4_HALF_MMA_WIDE_TILE,
        shape.rows.div_ceil(Q4_HALF_MMA_WIDE_TILE),
        Q4_HALF_MMA_WIDE_LANES,
    )
}

/// Two-pass pre-tiled `Q4G64` GEMM on pre-converted FP16 activations writing FP32 outputs.
///
/// Dequantizes the weight once via [`Q4_DEQUANT_F16_TILED_KERNEL`] into `w_tiled`
/// and runs [`F16_MATMUL_MMA_TILED_KERNEL`].
#[allow(clippy::too_many_arguments)]
pub fn encode_q4_matmul_mma_half_wide_tiled_f16(
    encoder: &Encoder<'_>,
    shape: HalfMmaMatmulShape,
    x_half: &Buffer,
    w_tiled: &Buffer,
    packed: &Buffer,
    scales: &Buffer,
    biases: &Buffer,
    out: &Buffer,
) -> Result<(), GpuError> {
    encode_q4_dequant_f16_tiled(
        encoder,
        shape.out_features,
        shape.in_features,
        packed,
        scales,
        biases,
        w_tiled,
    )?;
    encode_f16_matmul_mma_tiled_inner(encoder, shape, x_half, w_tiled, out, false)
}

/// Two-pass pre-tiled `Q4G64` GEMM on pre-converted FP16 activations writing BF16 outputs.
#[allow(clippy::too_many_arguments)]
pub fn encode_q4_matmul_mma_half_wide_tiled_f16_bf16_out(
    encoder: &Encoder<'_>,
    shape: HalfMmaMatmulShape,
    x_half: &Buffer,
    w_tiled: &Buffer,
    packed: &Buffer,
    scales: &Buffer,
    biases: &Buffer,
    out_bf16: &Buffer,
) -> Result<(), GpuError> {
    encode_q4_dequant_f16_tiled(
        encoder,
        shape.out_features,
        shape.in_features,
        packed,
        scales,
        biases,
        w_tiled,
    )?;
    encode_f16_matmul_mma_tiled_inner(encoder, shape, x_half, w_tiled, out_bf16, true)
}

/// Dispatch [`Q8_HALF_MMA_WIDE_KERNEL`] directly on a pre-converted FP16
/// activation buffer `x_half` (`[rows, in_features]`), writing FP32 outputs.
#[allow(clippy::too_many_arguments)]
pub fn encode_q8_matmul_mma_half_wide_f16(
    encoder: &Encoder<'_>,
    shape: HalfMmaMatmulShape,
    x_half: &Buffer,
    packed: &Buffer,
    scales: &Buffer,
    biases: &Buffer,
    out: &Buffer,
) -> Result<(), GpuError> {
    let [_, req_packed, req_scales, req_biases, req_out] =
        q8_required_bytes(shape.rows, shape.out_features, shape.in_features)?;
    let needed_half_bytes = shape
        .rows
        .checked_mul(shape.in_features)
        .and_then(|elems| elems.checked_mul(size_of::<u16>()))
        .ok_or_else(|| {
            GpuError::Encode("q8_matmul_mma_half_wide half activation byte size overflow".into())
        })?;
    for (buf, align, needed, label) in [
        (x_half, size_of::<[u16; 8]>(), needed_half_bytes, "x_half"),
        (packed, size_of::<u32>(), req_packed, "packed"),
        (scales, size_of::<u16>(), req_scales, "scales"),
        (biases, size_of::<u16>(), req_biases, "biases"),
        (out, size_of::<[f32; 2]>(), req_out, "out"),
    ] {
        if !buf.span.start.is_multiple_of(align) || buf.len() < needed {
            return Err(GpuError::Encode(format!(
                "q8_matmul_mma_half_wide {label} buffer invalid (len={}, offset={}, needed={needed})",
                buf.len(),
                buf.span.start
            )));
        }
    }
    encoder.bind(0, x_half);
    encoder.bind(1, packed);
    encoder.bind(2, scales);
    encoder.bind(3, biases);
    encoder.bind(4, out);
    encoder.set_u32x4(5, shape.config());
    encoder.dispatch_threadgroups(
        Q8_HALF_MMA_WIDE_KERNEL,
        shape.out_features.div_ceil(Q4_HALF_MMA_WIDE_TILE),
        shape.rows.div_ceil(Q4_HALF_MMA_WIDE_TILE),
        Q4_HALF_MMA_WIDE_LANES,
    )
}

/// Dispatch [`Q8_HALF_MMA_WIDE_BF16_KERNEL`] directly on a pre-converted FP16
/// activation buffer `x_half`, writing BF16 (`u16`) outputs into `out_bf16`.
#[allow(clippy::too_many_arguments)]
pub fn encode_q8_matmul_mma_half_wide_f16_bf16_out(
    encoder: &Encoder<'_>,
    shape: HalfMmaMatmulShape,
    x_half: &Buffer,
    packed: &Buffer,
    scales: &Buffer,
    biases: &Buffer,
    out_bf16: &Buffer,
) -> Result<(), GpuError> {
    let [_, req_packed, req_scales, req_biases, _] =
        q8_required_bytes(shape.rows, shape.out_features, shape.in_features)?;
    let needed_half_bytes = shape
        .rows
        .checked_mul(shape.in_features)
        .and_then(|elems| elems.checked_mul(size_of::<u16>()))
        .ok_or_else(|| {
            GpuError::Encode(
                "q8_matmul_mma_half_wide_bf16 half activation byte size overflow".into(),
            )
        })?;
    let needed_out_bytes = shape
        .rows
        .checked_mul(shape.out_features)
        .and_then(|elems| elems.checked_mul(size_of::<u16>()))
        .ok_or_else(|| {
            GpuError::Encode("q8_matmul_mma_half_wide_bf16 output byte size overflow".into())
        })?;
    for (buf, align, needed, label) in [
        (x_half, size_of::<[u16; 8]>(), needed_half_bytes, "x_half"),
        (packed, size_of::<u32>(), req_packed, "packed"),
        (scales, size_of::<u16>(), req_scales, "scales"),
        (biases, size_of::<u16>(), req_biases, "biases"),
        (
            out_bf16,
            size_of::<[u16; 2]>(),
            needed_out_bytes,
            "out_bf16",
        ),
    ] {
        if !buf.span.start.is_multiple_of(align) || buf.len() < needed {
            return Err(GpuError::Encode(format!(
                "q8_matmul_mma_half_wide_bf16 {label} buffer invalid (len={}, offset={}, needed={needed})",
                buf.len(),
                buf.span.start
            )));
        }
    }
    encoder.bind(0, x_half);
    encoder.bind(1, packed);
    encoder.bind(2, scales);
    encoder.bind(3, biases);
    encoder.bind(4, out_bf16);
    encoder.set_u32x4(5, shape.config());
    encoder.dispatch_threadgroups(
        Q8_HALF_MMA_WIDE_BF16_KERNEL,
        shape.out_features.div_ceil(Q4_HALF_MMA_WIDE_TILE),
        shape.rows.div_ceil(Q4_HALF_MMA_WIDE_TILE),
        Q4_HALF_MMA_WIDE_LANES,
    )
}

/// Pre-convert `[rows, in_features]` FP32 activations into `x_half` and dispatch
/// [`Q8_HALF_MMA_WIDE_KERNEL`].
#[allow(clippy::too_many_arguments)]
pub fn encode_q8_matmul_mma_half_wide(
    encoder: &Encoder<'_>,
    shape: HalfMmaMatmulShape,
    x: &Buffer,
    x_half: &Buffer,
    packed: &Buffer,
    scales: &Buffer,
    biases: &Buffer,
    out: &Buffer,
) -> Result<(), GpuError> {
    encode_mma_f32_to_f16(encoder, shape.rows, shape.in_features, x, x_half)?;
    encoder.memory_barrier_buffers();
    encode_q8_matmul_mma_half_wide_f16(encoder, shape, x_half, packed, scales, biases, out)
}

/// Dequantize a whole-tile `Q8G64` weight `[out_features, in_features]` into
/// column-tiled `[out_features / 64, in_features, 64]` FP16 inside `w_tiled`.
///
/// Uses exact FP32 `fma(float4(raw), float4(s), float4(b))` -> `half4` for
/// `0.0`-ULP bitwise weight parity with `q8_matmul_mma`.
pub fn encode_q8_dequant_f16_tiled(
    encoder: &Encoder<'_>,
    out_features: usize,
    in_features: usize,
    packed: &Buffer,
    scales: &Buffer,
    biases: &Buffer,
    w_tiled: &Buffer,
) -> Result<(), GpuError> {
    if out_features == 0
        || in_features == 0
        || !out_features.is_multiple_of(Q4_HALF_MMA_WIDE_TILE)
        || !in_features.is_multiple_of(Q4_GROUP)
    {
        return Err(GpuError::Encode(format!(
            "q8_dequant_f16_tiled requires 64-aligned non-zero (out, in), got ({out_features}, {in_features})"
        )));
    }
    let [_, req_packed, req_scales, req_biases, _] =
        q8_required_bytes(1, out_features, in_features)?;
    let req_tiled = out_features
        .checked_mul(in_features)
        .and_then(|elems| elems.checked_mul(size_of::<u16>()))
        .ok_or_else(|| GpuError::Encode("q8_dequant_f16_tiled byte size overflow".into()))?;
    for (buf, align, needed, label) in [
        (packed, size_of::<u32>(), req_packed, "packed"),
        (scales, size_of::<u16>(), req_scales, "scales"),
        (biases, size_of::<u16>(), req_biases, "biases"),
        (w_tiled, 16, req_tiled, "w_tiled"),
    ] {
        if !buf.span.start.is_multiple_of(align) || buf.len() < needed {
            return Err(GpuError::Encode(format!(
                "q8_dequant_f16_tiled {label} buffer invalid (len={}, offset={}, needed={needed})",
                buf.len(),
                buf.span.start
            )));
        }
    }
    encoder.bind(0, packed);
    encoder.bind(1, scales);
    encoder.bind(2, biases);
    encoder.bind(3, w_tiled);
    encoder.set_u32x4(4, [out_features as u32, in_features as u32, 0, 0]);
    encoder.dispatch_threadgroups(
        Q8_DEQUANT_F16_TILED_KERNEL,
        out_features / Q4_HALF_MMA_WIDE_TILE,
        in_features / Q4_GROUP,
        Q4_HALF_MMA_WIDE_LANES,
    )
}

/// Two-pass pre-tiled `Q8G64` GEMM on pre-converted FP16 activations writing FP32 outputs.
///
/// Dequantizes the weight once via [`Q8_DEQUANT_F16_TILED_KERNEL`] into `w_tiled`
/// and runs [`F16_MATMUL_MMA_TILED_KERNEL`].
#[allow(clippy::too_many_arguments)]
pub fn encode_q8_matmul_mma_half_wide_tiled_f16(
    encoder: &Encoder<'_>,
    shape: HalfMmaMatmulShape,
    x_half: &Buffer,
    w_tiled: &Buffer,
    packed: &Buffer,
    scales: &Buffer,
    biases: &Buffer,
    out: &Buffer,
) -> Result<(), GpuError> {
    encode_q8_dequant_f16_tiled(
        encoder,
        shape.out_features,
        shape.in_features,
        packed,
        scales,
        biases,
        w_tiled,
    )?;
    encode_f16_matmul_mma_tiled_inner(encoder, shape, x_half, w_tiled, out, false)
}

/// Two-pass pre-tiled `Q8G64` GEMM on pre-converted FP16 activations writing BF16 outputs.
#[allow(clippy::too_many_arguments)]
pub fn encode_q8_matmul_mma_half_wide_tiled_f16_bf16_out(
    encoder: &Encoder<'_>,
    shape: HalfMmaMatmulShape,
    x_half: &Buffer,
    w_tiled: &Buffer,
    packed: &Buffer,
    scales: &Buffer,
    biases: &Buffer,
    out_bf16: &Buffer,
) -> Result<(), GpuError> {
    encode_q8_dequant_f16_tiled(
        encoder,
        shape.out_features,
        shape.in_features,
        packed,
        scales,
        biases,
        w_tiled,
    )?;
    encode_f16_matmul_mma_tiled_inner(encoder, shape, x_half, w_tiled, out_bf16, true)
}

// ---------------------------------------------------------------------------
// The tensor-operations affine 4-bit matmul
// ---------------------------------------------------------------------------

/// The kernel that runs one tensor-operations affine 4-bit matmul.
pub const Q4_TENSOR_KERNEL: &str = "q4_matmul_tensor";

/// The kernel that runs one tensor-operations affine 4-bit matmul with BF16 output.
pub const Q4_TENSOR_BF16_KERNEL: &str = "q4_matmul_tensor_bf16";

/// Small-M (`rows <= 64`) tensor-operations affine 4-bit matmul (`64x64` tile).
pub const Q4_TENSOR_M64_KERNEL: &str = "q4_matmul_tensor_m64";

/// Small-M (`rows <= 64`) tensor-operations affine 4-bit matmul with BF16 output.
pub const Q4_TENSOR_BF16_M64_KERNEL: &str = "q4_matmul_tensor_bf16_m64";

/// Small-M (`rows <= 32`) tensor-operations affine 4-bit matmul (`32x32` tile).
pub const Q4_TENSOR_M32_KERNEL: &str = "q4_matmul_tensor_m32";

/// Small-M (`rows <= 32`) tensor-operations affine 4-bit matmul with BF16 output.
pub const Q4_TENSOR_BF16_M32_KERNEL: &str = "q4_matmul_tensor_bf16_m32";

/// Small-M zero-SRAM tensor-operations affine 4-bit matmul with fused FP32 residual (`out += x @ W^T`).
pub const Q4_TENSOR_RESIDUAL_M32_KERNEL: &str = "q4_matmul_tensor_residual_m32";

/// Small-M zero-SRAM tensor-operations affine 4-bit matmul with fused `SiLU(gate_bf16) * up -> padded FP16`.
pub const Q4_TENSOR_UP_SWIGLU_M32_KERNEL: &str = "q4_matmul_tensor_up_swiglu_m32";

/// Small-M zero-SRAM split-K tensor-operations affine 4-bit matmul (lock-free atomic reduction).
pub const Q4_TENSOR_M32_SPLITK_KERNEL: &str = "q4_matmul_tensor_m32_splitk";

/// Small-M zero-SRAM split-K tensor-operations affine 4-bit matmul with fused FP32 residual.
pub const Q4_TENSOR_RESIDUAL_M32_SPLITK_KERNEL: &str = "q4_matmul_tensor_residual_m32_splitk";

/// Single-buffered `8 KiB` swizzled per-simdgroup prefill Q4G64 TensorOps kernels (`BM=128`).
pub const Q4_F16_PREFILL_M128_KERNEL: &str = "q4_f16_prefill_m128";
pub const Q4_F16_PREFILL_BF16_M128_KERNEL: &str = "q4_f16_prefill_bf16_m128";
pub const Q4_F16_PREFILL_RESIDUAL_M128_KERNEL: &str = "q4_f16_prefill_residual_m128";
pub const Q4_F16_PREFILL_UP_SWIGLU_M128_KERNEL: &str = "q4_f16_prefill_up_swiglu_m128";

/// Independent per-simdgroup `8 KiB` double-buffered staged Q4G64 TensorOps kernels (`M = 33..=128`).
pub const Q4_F16_STAGED_M48_KERNEL: &str = "q4_f16_staged_m48";
pub const Q4_F16_STAGED_M64_KERNEL: &str = "q4_f16_staged_m64";
pub const Q4_F16_STAGED_BF16_M48_KERNEL: &str = "q4_f16_staged_bf16_m48";
pub const Q4_F16_STAGED_BF16_M64_KERNEL: &str = "q4_f16_staged_bf16_m64";
pub const Q4_F16_STAGED_RESIDUAL_M48_KERNEL: &str = "q4_f16_staged_residual_m48";
pub const Q4_F16_STAGED_RESIDUAL_M64_KERNEL: &str = "q4_f16_staged_residual_m64";
pub const Q4_F16_STAGED_UP_SWIGLU_M48_KERNEL: &str = "q4_f16_staged_up_swiglu_m48";
pub const Q4_F16_STAGED_UP_SWIGLU_M64_KERNEL: &str = "q4_f16_staged_up_swiglu_m64";

/// All fused-epilogue Apple10 Q4G64 TensorOps kernels.
pub const Q4_F16_FUSED_KERNELS: &[&str] = &[
    Q4_TENSOR_RESIDUAL_M32_KERNEL,
    Q4_TENSOR_UP_SWIGLU_M32_KERNEL,
    Q4_TENSOR_M32_SPLITK_KERNEL,
    Q4_TENSOR_RESIDUAL_M32_SPLITK_KERNEL,
    Q4_F16_PREFILL_M128_KERNEL,
    Q4_F16_PREFILL_BF16_M128_KERNEL,
    Q4_F16_PREFILL_RESIDUAL_M128_KERNEL,
    Q4_F16_PREFILL_UP_SWIGLU_M128_KERNEL,
    Q4_F16_STAGED_M48_KERNEL,
    Q4_F16_STAGED_M64_KERNEL,
    Q4_F16_STAGED_BF16_M48_KERNEL,
    Q4_F16_STAGED_BF16_M64_KERNEL,
    Q4_F16_STAGED_RESIDUAL_M48_KERNEL,
    Q4_F16_STAGED_RESIDUAL_M64_KERNEL,
    Q4_F16_STAGED_UP_SWIGLU_M48_KERNEL,
    Q4_F16_STAGED_UP_SWIGLU_M64_KERNEL,
];

/// The activation rows one tensor-operations affine 4-bit matmul's threadgroup
/// holds (standard `M > 64` tile).
///
/// The host and the kernel carry the same number and the two cannot drift
/// apart without this constant moving in both.
pub const Q4_TENSOR_ROWS_PER_GROUP: usize = 128;

/// The activation rows one medium-M (`32 < M <= 64`) tensor-operations threadgroup holds.
pub const Q4_TENSOR_M64_ROWS_PER_GROUP: usize = 64;

/// The activation rows / output columns one small-M (`M <= 32`) tensor-operations threadgroup holds.
pub const Q4_TENSOR_M32_ROWS_PER_GROUP: usize = 32;
pub const Q4_TENSOR_M32_OUT_PER_GROUP: usize = 64;
pub const Q4_TENSOR_M32_LANES: usize = 64;

/// Padded activation row count for Metal 4 tensor matmuls (`64` when `rows <= 64`,
/// otherwise rounded up to a multiple of `128`).
pub fn q4_tensor_padded_rows(rows: usize) -> usize {
    if rows <= Q4_TENSOR_M64_ROWS_PER_GROUP {
        Q4_TENSOR_M64_ROWS_PER_GROUP
    } else {
        rows.div_ceil(Q4_TENSOR_ROWS_PER_GROUP) * Q4_TENSOR_ROWS_PER_GROUP
    }
}

/// The output columns one tensor-operations affine 4-bit matmul's threadgroup
/// holds.
pub const Q4_TENSOR_OUT_PER_GROUP: usize = 64;

/// The lanes one tensor-operations affine 4-bit matmul's threadgroup holds.
///
/// The kernel folds four simdgroups, so the threadgroup holds four of them.
pub const Q4_TENSOR_LANES: usize = 128;

/// The shape of one tensor-operations affine 4-bit matmul.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TensorMatmulShape {
    /// How many rows the block carries.
    pub rows: usize,
    /// How many output rows the weight has.
    pub out_features: usize,
    /// How wide one input row is.
    pub in_features: usize,
    /// How wide the packed weight's rows are, when the reduction covers only
    /// the weight's leading columns and the weight is bound whole. Zero
    /// means "the reduction's own width".
    pub weight_in: usize,
}

impl TensorMatmulShape {
    /// Check the shape.
    ///
    /// The width has to be a whole number of groups, because one scale and one
    /// bias cover each group of sixty-four values. The kernel also walks the
    /// width in chunks of thirty-two, because that is the deepest reduction
    /// the tensor operation runs at on this device, and a width that is a
    /// whole number of groups is a whole number of chunks.
    ///
    /// # Errors
    ///
    /// Returns [`GpuError::Encode`] when the width is not a whole number of
    /// groups or when a dimension is zero.
    pub fn new(rows: usize, out_features: usize, in_features: usize) -> Result<Self, GpuError> {
        Self::new_with_weight_in(rows, out_features, in_features, 0)
    }

    /// Check a shape whose reduction covers only the leading columns of a
    /// weight bound whole: `weight_in` is the packed weight's own row width
    /// and must be at least the reduction's and a whole number of groups.
    ///
    /// # Errors
    ///
    /// As [`TensorMatmulShape::new`], plus a check on `weight_in`.
    pub fn new_with_weight_in(
        rows: usize,
        out_features: usize,
        in_features: usize,
        weight_in: usize,
    ) -> Result<Self, GpuError> {
        if rows == 0 || out_features == 0 || in_features == 0 {
            return Err(GpuError::Encode(
                "a tensor-operations affine 4-bit matmul needs every dimension to be non-zero"
                    .to_owned(),
            ));
        }
        if !in_features.is_multiple_of(Q4_GROUP) {
            return Err(GpuError::Encode(format!(
                "a tensor-operations affine 4-bit matmul needs a width that is a whole number of \
                 groups of {Q4_GROUP}, got {in_features}"
            )));
        }
        if weight_in != 0 && (weight_in < in_features || !weight_in.is_multiple_of(Q4_GROUP)) {
            return Err(GpuError::Encode(format!(
                "a tensor-operations affine 4-bit matmul needs the weight's own width to be at \
                 least the reduction's and a whole number of groups of {Q4_GROUP}, got {weight_in}"
            )));
        }
        Ok(Self {
            rows,
            out_features,
            in_features,
            weight_in,
        })
    }

    /// The `dims` argument the kernel takes.
    pub fn config(&self) -> [u32; 4] {
        [
            self.rows as u32,
            self.out_features as u32,
            self.in_features as u32,
            self.weight_in as u32,
        ]
    }

    /// The threadgroups the grid holds, as (output columns, activation rows).
    ///
    /// The last threadgroup of either direction is short when the shape does
    /// not divide by that direction's tile. A short threadgroup is safe here
    /// because every lane of it reaches every barrier; the kernel stages the
    /// short tile and copies it out with bounds of its own.
    ///
    /// The output columns come first, the way every other kernel in the tree
    /// lays its grid out. The measurement did not separate the two orders
    /// beyond the noise on this device, so the tree's own convention is kept
    /// rather than a difference the evidence does not carry.
    pub fn dispatch_groups(&self) -> (usize, usize) {
        (
            self.out_features.div_ceil(Q4_TENSOR_OUT_PER_GROUP),
            self.rows.div_ceil(Q4_TENSOR_ROWS_PER_GROUP),
        )
    }
}

/// The kernel that converts a float32 activation block into the half block
/// the tensor path reads.
pub const F32_TO_F16_KERNEL: &str = "f32_to_f16";

/// The lanes one conversion's threadgroup holds.
const CONVERT_LANES: usize = 64;

/// Convert a float32 activation block into the half block the matmul reads.
///
/// The matrix units are half-native, and the operation reads a device-memory
/// half operand far faster than it reads a threadgroup-memory one. The
/// conversion rounds exactly as the staging it replaces did, so the two
/// schedules form the same products of the same half values.
///
/// The block is padded to whole tiles of activation rows with zeros, because
/// the operation reads whole tiles and a short block's last tile would
/// otherwise read past the block.
///
/// `width` is the block's width and `rows` its row count. The caller owns the
/// half buffer, and it must hold `rows` padded to whole tiles by `width` half
/// values.
pub fn encode_f32_to_f16(
    encoder: &Encoder<'_>,
    x: &Buffer,
    out: &Buffer,
    rows: usize,
    width: usize,
) -> Result<(), GpuError> {
    if rows == 0 || width == 0 {
        return Ok(());
    }
    // The block is padded to whole tiles of activation rows (64 for small
    // blocks using `*_m64`, 128 otherwise), so the last tile is zero-padded.
    let padded_rows = q4_tensor_padded_rows(rows);
    let in_bytes = rows
        .checked_mul(width)
        .and_then(|n| n.checked_mul(size_of::<f32>()))
        .ok_or_else(|| GpuError::Encode("f32_to_f16 x byte overflow".into()))?;
    let out_bytes = padded_rows
        .checked_mul(width)
        .and_then(|n| n.checked_mul(size_of::<u16>()))
        .ok_or_else(|| GpuError::Encode("f32_to_f16 out byte overflow".into()))?;
    Range::check(0, in_bytes, x.span.len())?;
    Range::check(0, out_bytes, out.span.len())?;
    encoder.bind(0, x);
    encoder.bind(1, out);
    encoder.set_u32x2(6, [rows as u32, width as u32]);
    encoder.dispatch_threadgroups(
        F32_TO_F16_KERNEL,
        width.div_ceil(CONVERT_LANES * 4),
        padded_rows,
        CONVERT_LANES,
    )?;
    Ok(())
}

/// Bind and dispatch the tensor-operations affine 4-bit matmul.
///
/// The threadgroup holds [`Q4_TENSOR_ROWS_PER_GROUP`] activation rows and
/// [`Q4_TENSOR_OUT_PER_GROUP`] output columns (or [`Q4_TENSOR_M64_ROWS_PER_GROUP`]
/// when `shape.rows <= 64`). The weight is staged in threadgroup memory as half.
#[allow(clippy::too_many_arguments)]
pub fn encode_q4_matmul_tensor(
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
    encode_q4_matmul_tensor_f16(encoder, shape, x_half, packed, scales, biases, out)
}

/// Dispatch [`Q4_TENSOR_KERNEL`] (or shape-optimal zero-SRAM `m32` / `8 KiB` staged /
/// `8 KiB` swizzled `m128` when loaded) directly on a pre-converted, tile-padded FP16
/// activation buffer `x_half`, writing FP32 outputs into `out`.
#[allow(clippy::too_many_arguments)]
pub fn encode_q4_matmul_tensor_f16(
    encoder: &Encoder<'_>,
    shape: TensorMatmulShape,
    x_half: &Buffer,
    packed: &Buffer,
    scales: &Buffer,
    biases: &Buffer,
    out: &Buffer,
) -> Result<(), GpuError> {
    if encoder.supports_q4_f16_fused() {
        return encode_q4_f16_fused(encoder, shape, x_half, packed, scales, biases, out);
    }
    encoder.bind(0, x_half);
    encoder.bind(1, packed);
    encoder.bind(2, scales);
    encoder.bind(3, biases);
    encoder.bind(4, out);
    encoder.set_u32x4(5, shape.config());
    let (kernel, columns, rows, lanes) = if shape.rows <= Q4_TENSOR_M32_ROWS_PER_GROUP
        && encoder
            .device()
            .max_threads_per_threadgroup(Q4_TENSOR_M32_KERNEL)
            .is_some()
    {
        (
            Q4_TENSOR_M32_KERNEL,
            shape.out_features.div_ceil(Q4_TENSOR_M32_OUT_PER_GROUP),
            1usize,
            if shape.rows > 16 {
                Q4_TENSOR_LANES
            } else {
                Q4_TENSOR_M32_LANES
            },
        )
    } else if shape.rows <= Q4_TENSOR_M64_ROWS_PER_GROUP {
        let (columns, rows) = shape.dispatch_groups();
        (Q4_TENSOR_M64_KERNEL, columns, rows, Q4_TENSOR_LANES)
    } else {
        let (columns, rows) = shape.dispatch_groups();
        (Q4_TENSOR_KERNEL, columns, rows, Q4_TENSOR_LANES)
    };
    encoder.dispatch_threadgroups(kernel, columns, rows, lanes)?;
    Ok(())
}

/// Dispatch [`Q4_TENSOR_BF16_KERNEL`] (or shape-optimal fused BF16 schedule)
/// directly on a pre-converted, tile-padded FP16 activation buffer `x_half`,
/// writing BF16 (`u16`) outputs into `out_bf16`.
#[allow(clippy::too_many_arguments)]
pub fn encode_q4_matmul_tensor_f16_bf16_out(
    encoder: &Encoder<'_>,
    shape: TensorMatmulShape,
    x_half: &Buffer,
    packed: &Buffer,
    scales: &Buffer,
    biases: &Buffer,
    out_bf16: &Buffer,
) -> Result<(), GpuError> {
    if encoder.supports_q4_f16_fused() {
        return encode_q4_f16_fused_bf16(encoder, shape, x_half, packed, scales, biases, out_bf16);
    }
    encoder.bind(0, x_half);
    encoder.bind(1, packed);
    encoder.bind(2, scales);
    encoder.bind(3, biases);
    encoder.bind(4, out_bf16);
    encoder.set_u32x4(5, shape.config());
    let (kernel, columns, rows, lanes) = if shape.rows <= Q4_TENSOR_M32_ROWS_PER_GROUP
        && encoder
            .device()
            .max_threads_per_threadgroup(Q4_TENSOR_BF16_M32_KERNEL)
            .is_some()
    {
        (
            Q4_TENSOR_BF16_M32_KERNEL,
            shape.out_features.div_ceil(Q4_TENSOR_M32_OUT_PER_GROUP),
            1usize,
            if shape.rows > 16 {
                Q4_TENSOR_LANES
            } else {
                Q4_TENSOR_M32_LANES
            },
        )
    } else if shape.rows <= Q4_TENSOR_M64_ROWS_PER_GROUP {
        let (columns, rows) = shape.dispatch_groups();
        (Q4_TENSOR_BF16_M64_KERNEL, columns, rows, Q4_TENSOR_LANES)
    } else {
        let (columns, rows) = shape.dispatch_groups();
        (Q4_TENSOR_BF16_KERNEL, columns, rows, Q4_TENSOR_LANES)
    };
    encoder.dispatch_threadgroups(kernel, columns, rows, lanes)?;
    Ok(())
}

fn select_q4_f16_staged_grid(rows: usize, out_features: usize) -> (usize, usize, usize) {
    let cols = out_features.div_ceil(Q4_TENSOR_OUT_PER_GROUP);
    let row_groups = if rows <= 64 { 1 } else { 2 };
    let lanes = 64usize; // 2 simdgroups x 32 cols
    (cols, row_groups, lanes)
}

fn select_q4_m32_grid(rows: usize, out_features: usize, bn: usize) -> (usize, usize, usize) {
    let two_m = rows > 16;
    let bm = if two_m { 32 } else { 16 };
    let lanes = match (two_m, bn) {
        (false, 32) => 32,
        (false, _) => 64,
        (true, 32) => 64,
        (true, _) => 128,
    };
    (out_features.div_ceil(bn), rows.div_ceil(bm), lanes)
}

/// Hardware-verified M5 Max shape router for FP16 x Q4G64 TensorOps:
/// - `rows <= 32`: zero-SRAM `m32` (`BN=64`)
/// - `33 <= rows <= 64`: zero-SRAM multi-row `m32` (`BN=32` for `<=48`, `BN=64` for `49..64`)
///   when `out_features <= 8192` (`1.53x-2.01x` vs `m64`), else `8 KiB` staged `m48`/`m64`
/// - `65 <= rows <= 128`: zero-SRAM multi-row `m32` (`BN=32` for `out_features <= 1024`,
///   `BN=64` for `out_features <= 6144 && in_features >= 8192` (`1.19x-1.30x` on `mlp_down`)),
///   else `8 KiB` staged `m48`/`m64` (`1.14x-1.48x` vs `m128`)
/// - `rows > 128`: zero-SRAM multi-row `m32` (`BN=32`) when `out_features <= 128` (`2.18x` on
///   narrow `N=48` projections), else single-buffered `8 KiB` swizzled `q4_f16_prefill_*_m128`
fn select_q4_f16_fused_schedule(
    shape: TensorMatmulShape,
    m32_kernel: &'static str,
    staged_m48: &'static str,
    staged_m64: &'static str,
    prefill_m128: &'static str,
) -> (&'static str, usize, usize, usize) {
    if shape.rows <= 32 {
        let (gx, gy, lanes) = select_q4_m32_grid(shape.rows, shape.out_features, 64);
        (m32_kernel, gx, gy, lanes)
    } else if shape.rows <= 64 && shape.out_features <= 8192 {
        let bn = if shape.rows <= 48 { 32 } else { 64 };
        let (gx, gy, lanes) = select_q4_m32_grid(shape.rows, shape.out_features, bn);
        (m32_kernel, gx, gy, lanes)
    } else if shape.rows <= 128 && shape.out_features <= 1024 {
        let (gx, gy, lanes) = select_q4_m32_grid(shape.rows, shape.out_features, 32);
        (m32_kernel, gx, gy, lanes)
    } else if shape.rows <= 128 && shape.out_features <= 6144 && shape.in_features >= 8192 {
        let (gx, gy, lanes) = select_q4_m32_grid(shape.rows, shape.out_features, 64);
        (m32_kernel, gx, gy, lanes)
    } else if shape.rows <= 128 {
        let (gx, gy, lanes) = select_q4_f16_staged_grid(shape.rows, shape.out_features);
        let kernel = match shape.rows {
            33..=48 | 65..=96 => staged_m48,
            _ => staged_m64,
        };
        (kernel, gx, gy, lanes)
    } else if shape.out_features <= 128 {
        let (gx, gy, lanes) = select_q4_m32_grid(shape.rows, shape.out_features, 32);
        (m32_kernel, gx, gy, lanes)
    } else {
        let (gx, gy) = shape.dispatch_groups();
        (prefill_m128, gx, gy, Q4_TENSOR_LANES)
    }
}

/// Optimal zero-SRAM split-K factor for small/medium-M narrow or high-K projections on Apple10.
/// Returns `Some((bn, splits))` when split-K beats non-split dispatch on M5 Max without causing
/// L2-cache coherent-buffer thrashing across 64-layer multi-lane verify (`M = 32` wide down-proj).
pub const fn q4_m32_splitk_plan(shape: TensorMatmulShape) -> Option<(usize, usize)> {
    if shape.rows == 0 || shape.rows > 64 || shape.in_features < 2048 {
        return None;
    }
    if shape.out_features <= 64 && shape.in_features >= 2048 {
        return Some((32, 16));
    }
    if shape.out_features <= 1024 && shape.in_features >= 2048 {
        return Some((32, 4));
    }
    if shape.rows <= 16 && shape.out_features <= 6144 && shape.in_features >= 4096 {
        return Some((32, 4));
    }
    None
}

/// Dispatch zero-SRAM `q4_matmul_tensor_m32` with configurable `bn` (`32` or `64`) and multi-row `grid.y`.
#[allow(clippy::too_many_arguments)]
pub fn encode_q4_matmul_tensor_m32_bn(
    encoder: &Encoder<'_>,
    shape: TensorMatmulShape,
    bn: usize,
    x_half: &Buffer,
    packed: &Buffer,
    scales: &Buffer,
    biases: &Buffer,
    out: &Buffer,
) -> Result<(), GpuError> {
    let (gx, gy, lanes) = select_q4_m32_grid(shape.rows, shape.out_features, bn);
    encoder.bind(0, x_half);
    encoder.bind(1, packed);
    encoder.bind(2, scales);
    encoder.bind(3, biases);
    encoder.bind(4, out);
    encoder.set_u32x4(5, shape.config());
    encoder.dispatch_threadgroups(Q4_TENSOR_M32_KERNEL, gx, gy, lanes)
}

/// Dispatch zero-SRAM split-K `q4_matmul_tensor_m32_splitk` (`out = x @ W^T` or `out += x @ W^T`).
#[allow(clippy::too_many_arguments)]
pub fn encode_q4_matmul_tensor_m32_splitk(
    encoder: &Encoder<'_>,
    shape: TensorMatmulShape,
    bn: usize,
    splits: usize,
    add_residual: bool,
    x_half: &Buffer,
    packed: &Buffer,
    scales: &Buffer,
    biases: &Buffer,
    out: &Buffer,
    partials: &Buffer,
    counters: &Buffer,
) -> Result<(), GpuError> {
    let splits = splits.max(1);
    let (gx, gy, lanes) = select_q4_m32_grid(shape.rows, shape.out_features, bn);
    let kernel = if add_residual {
        Q4_TENSOR_RESIDUAL_M32_SPLITK_KERNEL
    } else {
        Q4_TENSOR_M32_SPLITK_KERNEL
    };
    encoder.bind(0, x_half);
    encoder.bind(1, packed);
    encoder.bind(2, scales);
    encoder.bind(3, biases);
    encoder.bind(4, out);
    encoder.set_u32x4(5, shape.config());
    encoder.bind(6, partials);
    encoder.bind(7, counters);
    encoder.dispatch_threadgroups_3d(kernel, gx, gy, splits, lanes)
}

/// Dispatch shape-optimal Apple10 Q4G64 TensorOps matmul (`F32` output).
#[allow(clippy::too_many_arguments)]
pub fn encode_q4_f16_fused(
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
    let (kernel, gx, gy, lanes) = select_q4_f16_fused_schedule(
        shape,
        Q4_TENSOR_M32_KERNEL,
        Q4_F16_STAGED_M48_KERNEL,
        Q4_F16_STAGED_M64_KERNEL,
        Q4_F16_PREFILL_M128_KERNEL,
    );
    encoder.dispatch_threadgroups(kernel, gx, gy, lanes)
}

/// Dispatch shape-optimal Apple10 Q4G64 TensorOps matmul (`F32` output) with automatic zero-SRAM split-K
/// when `splitk_bufs = Some((partials, counters))` has sufficient capacity.
#[allow(clippy::too_many_arguments)]
pub fn encode_q4_f16_fused_opt_splitk(
    encoder: &Encoder<'_>,
    shape: TensorMatmulShape,
    x_half: &Buffer,
    packed: &Buffer,
    scales: &Buffer,
    biases: &Buffer,
    out: &Buffer,
    splitk_bufs: Option<(&Buffer, &Buffer)>,
) -> Result<(), GpuError> {
    if let (Some((partials, counters)), Some((bn, splits))) =
        (splitk_bufs, q4_m32_splitk_plan(shape))
    {
        let (gx, gy, _) = select_q4_m32_grid(shape.rows, shape.out_features, bn);
        let need_partials = splits * shape.rows * shape.out_features * size_of::<f32>();
        let need_counters = gx * gy * size_of::<u32>();
        if partials.len() >= need_partials && counters.len() >= need_counters {
            return encode_q4_matmul_tensor_m32_splitk(
                encoder, shape, bn, splits, false, x_half, packed, scales, biases, out, partials,
                counters,
            );
        }
    }
    encode_q4_f16_fused(encoder, shape, x_half, packed, scales, biases, out)
}

/// Dispatch shape-optimal Apple10 Q4G64 TensorOps matmul writing BF16 output.
#[allow(clippy::too_many_arguments)]
pub fn encode_q4_f16_fused_bf16(
    encoder: &Encoder<'_>,
    shape: TensorMatmulShape,
    x_half: &Buffer,
    packed: &Buffer,
    scales: &Buffer,
    biases: &Buffer,
    out_bf16: &Buffer,
) -> Result<(), GpuError> {
    encoder.bind(0, x_half);
    encoder.bind(1, packed);
    encoder.bind(2, scales);
    encoder.bind(3, biases);
    encoder.bind(4, out_bf16);
    encoder.set_u32x4(5, shape.config());
    let (kernel, gx, gy, lanes) = select_q4_f16_fused_schedule(
        shape,
        Q4_TENSOR_BF16_M32_KERNEL,
        Q4_F16_STAGED_BF16_M48_KERNEL,
        Q4_F16_STAGED_BF16_M64_KERNEL,
        Q4_F16_PREFILL_BF16_M128_KERNEL,
    );
    encoder.dispatch_threadgroups(kernel, gx, gy, lanes)
}

/// Dispatch shape-optimal Apple10 Q4G64 TensorOps matmul with in-place FP32 residual (`out += x @ W^T`).
#[allow(clippy::too_many_arguments)]
pub fn encode_q4_f16_fused_residual(
    encoder: &Encoder<'_>,
    shape: TensorMatmulShape,
    x_half: &Buffer,
    packed: &Buffer,
    scales: &Buffer,
    biases: &Buffer,
    out_residual_f32: &Buffer,
) -> Result<(), GpuError> {
    encoder.bind(0, x_half);
    encoder.bind(1, packed);
    encoder.bind(2, scales);
    encoder.bind(3, biases);
    encoder.bind(4, out_residual_f32);
    encoder.set_u32x4(5, shape.config());
    let (kernel, gx, gy, lanes) = select_q4_f16_fused_schedule(
        shape,
        Q4_TENSOR_RESIDUAL_M32_KERNEL,
        Q4_F16_STAGED_RESIDUAL_M48_KERNEL,
        Q4_F16_STAGED_RESIDUAL_M64_KERNEL,
        Q4_F16_PREFILL_RESIDUAL_M128_KERNEL,
    );
    encoder.dispatch_threadgroups(kernel, gx, gy, lanes)
}

/// Dispatch shape-optimal Apple10 Q4G64 TensorOps matmul with in-place FP32 residual (`out += x @ W^T`)
/// and automatic zero-SRAM split-K when `splitk_bufs = Some((partials, counters))` fits.
#[allow(clippy::too_many_arguments)]
pub fn encode_q4_f16_fused_residual_opt_splitk(
    encoder: &Encoder<'_>,
    shape: TensorMatmulShape,
    x_half: &Buffer,
    packed: &Buffer,
    scales: &Buffer,
    biases: &Buffer,
    out_residual_f32: &Buffer,
    splitk_bufs: Option<(&Buffer, &Buffer)>,
) -> Result<(), GpuError> {
    if let (Some((partials, counters)), Some((bn, splits))) =
        (splitk_bufs, q4_m32_splitk_plan(shape))
    {
        let (gx, gy, _) = select_q4_m32_grid(shape.rows, shape.out_features, bn);
        let need_partials = splits * shape.rows * shape.out_features * size_of::<f32>();
        let need_counters = gx * gy * size_of::<u32>();
        if partials.len() >= need_partials && counters.len() >= need_counters {
            return encode_q4_matmul_tensor_m32_splitk(
                encoder,
                shape,
                bn,
                splits,
                true,
                x_half,
                packed,
                scales,
                biases,
                out_residual_f32,
                partials,
                counters,
            );
        }
    }
    encode_q4_f16_fused_residual(
        encoder,
        shape,
        x_half,
        packed,
        scales,
        biases,
        out_residual_f32,
    )
}

/// Minimum `out_half` byte length required by [`encode_q4_f16_fused_up_swiglu`]
/// (zero-padded to 64 rows for `rows <= 64`, or 128-row tiles above 64).
pub const fn q4_f16_fused_up_swiglu_min_out_bytes(rows: usize, out_features: usize) -> usize {
    let padded_rows = if rows <= 64 {
        64
    } else {
        rows.div_ceil(128) * 128
    };
    padded_rows * out_features * size_of::<u16>()
}

fn check_q4_f16_fused_up_swiglu_out(
    shape: TensorMatmulShape,
    out_half_bytes: usize,
) -> Result<(), GpuError> {
    let min_out_bytes = q4_f16_fused_up_swiglu_min_out_bytes(shape.rows, shape.out_features);
    if out_half_bytes < min_out_bytes {
        return Err(GpuError::Encode(format!(
            "encode_q4_f16_fused_up_swiglu out_half buffer too small: need {min_out_bytes} bytes \
             for rows={} x out_features={}, got {out_half_bytes}",
            shape.rows, shape.out_features,
        )));
    }
    Ok(())
}

/// Dispatch shape-optimal Apple10 Q4G64 TensorOps matmul with `SiLU(gate_bf16) * up -> padded FP16`.
#[allow(clippy::too_many_arguments)]
pub fn encode_q4_f16_fused_up_swiglu(
    encoder: &Encoder<'_>,
    shape: TensorMatmulShape,
    x_half: &Buffer,
    packed: &Buffer,
    scales: &Buffer,
    biases: &Buffer,
    gate_bf16: &Buffer,
    out_half: &Buffer,
) -> Result<(), GpuError> {
    check_q4_f16_fused_up_swiglu_out(shape, out_half.len())?;
    encoder.bind(0, x_half);
    encoder.bind(1, packed);
    encoder.bind(2, scales);
    encoder.bind(3, biases);
    encoder.bind(4, out_half);
    encoder.set_u32x4(5, shape.config());
    encoder.bind(6, gate_bf16);
    let (kernel, gx, gy, lanes) = select_q4_f16_fused_schedule(
        shape,
        Q4_TENSOR_UP_SWIGLU_M32_KERNEL,
        Q4_F16_STAGED_UP_SWIGLU_M48_KERNEL,
        Q4_F16_STAGED_UP_SWIGLU_M64_KERNEL,
        Q4_F16_PREFILL_UP_SWIGLU_M128_KERNEL,
    );
    encoder.dispatch_threadgroups(kernel, gx, gy, lanes)
}

/// The Metal 4 tensor-operations affine 6-bit (Q6G64) matmul kernel (`BM = 128`).
pub const Q6_TENSOR_KERNEL: &str = "q6_matmul_tensor";

/// Medium-M (`32 < rows <= 64`) Metal 4 tensor-operations affine 6-bit matmul kernel (`BM = 64`).
pub const Q6_TENSOR_M64_KERNEL: &str = "q6_matmul_tensor_m64";

/// Small-M (`rows <= 32`) Metal 4 tensor-operations affine 6-bit matmul kernel (`BM = 32`).
pub const Q6_TENSOR_M32_KERNEL: &str = "q6_matmul_tensor_m32";

/// Fused multi-output (`3..=5` 64-col-aligned slices) Metal 4 Q6G64 matmul kernel (`BM = 128`).
pub const Q6_TENSOR_SPLIT5_KERNEL: &str = "q6_matmul_tensor_split5";

/// Fused multi-output Metal 4 Q6G64 matmul kernel for `32 < rows <= 64` (`BM = 64`).
pub const Q6_TENSOR_SPLIT5_M64_KERNEL: &str = "q6_matmul_tensor_split5_m64";

/// Fused multi-output Metal 4 Q6G64 matmul kernel for `rows <= 32` (`BM = 32`).
pub const Q6_TENSOR_SPLIT5_M32_KERNEL: &str = "q6_matmul_tensor_split5_m32";

/// The Metal 4 tensor-operations affine 8-bit (Q8G64) matmul kernel (`BM = 128`).
pub const Q8_TENSOR_KERNEL: &str = "q8_matmul_tensor";

/// Medium-M (`32 < rows <= 64`) Metal 4 tensor-operations affine 8-bit matmul kernel (`BM = 64`).
pub const Q8_TENSOR_M64_KERNEL: &str = "q8_matmul_tensor_m64";

/// Small-M (`rows <= 32`) Metal 4 tensor-operations affine 8-bit matmul kernel (`BM = 32`).
pub const Q8_TENSOR_M32_KERNEL: &str = "q8_matmul_tensor_m32";

/// Zero-SRAM Apple10 W6A8 (`int8 x int8 -> int32`) Q6G64 TensorOps matmul kernel (`128 x 32`).
///
/// Retained and unit-tested, but currently unrouted on Apple10: across `1,216` dispatches of
/// `4,096 x {8576, 2304} x 2304` row-major `Q6G64`, measured `241.7 ms` pure + `~14 ms`
/// quantization (`255.7 ms` total) vs `230.92 ms` for cooperative FP16 `q6_matmul_tensor{,_split5}`
/// because per-warp 6-bit unpacking and per-64-group FP32 affine folding saturate scalar ALU.
/// Re-evaluate on future GPUs with higher scalar ALU ratios, hardware block-scaled `matmul2d`,
/// or larger quantization group sizes.
pub const Q6_TENSOR_W6A8_KERNEL: &str = "q6_matmul_tensor_w6a8";

/// Fused multi-output (`1..=5` 32-col-aligned slices) Apple10 W6A8 Q6G64 TensorOps matmul kernel.
///
/// See [`Q6_TENSOR_W6A8_KERNEL`] for Apple10 measured comparison against cooperative FP16.
pub const Q6_TENSOR_W6A8_SPLIT5_KERNEL: &str = "q6_matmul_tensor_w6a8_split5";

/// Metal 4 FP16-activation x BF16-weight -> FP32 cooperative tensor matmul kernel (`BM = 128`).
pub const BF16_F16A_TENSOR_KERNEL: &str = "bf16_f16a_matmul_tensor";

/// Medium/small-M (`rows <= 64`) FP16-activation x BF16-weight -> FP32 tensor matmul kernel (`BM = 64`).
pub const BF16_F16A_TENSOR_M64_KERNEL: &str = "bf16_f16a_matmul_tensor_m64";
/// Intra-TG Split-K (`SK = 4`, `BM = 16, BN = 16`) Metal 4 FP16-activation x BF16-weight matmul.
pub const BF16_F16A_TENSOR_SK4_M16_KERNEL: &str = "bf16_f16a_matmul_tensor_sk4_m16";

/// Full-width `BN = 32` intra-TG Split-K (`SK = 4`, `BM_DESC = 16, BM_ACTIVE = 8, BN = 32`)
/// Metal 4 FP16-activation x BF16-weight matmul (`rows <= 8, out_features >= 256, in_features >= 512`).
pub const BF16_F16A_TENSOR_SK4_R8_KERNEL: &str = "bf16_f16a_matmul_tensor_sk4_r8";

/// Full-width `BN = 32` intra-TG Split-K (`SK = 4`, `BM = 16, BN = 32`) Metal 4
/// FP16-activation x BF16-weight matmul (`9 <= rows <= 16, out_features > 512, in_features >= 512`).
pub const BF16_F16A_TENSOR_SK4_N32_M16_KERNEL: &str = "bf16_f16a_matmul_tensor_sk4_n32_m16";

/// Full-width `BN = 32` `128 B`-interleaved single-pass `M_BLOCKS = 2` intra-TG Split-K
/// (`SK = 4`, `BM = 32, BN = 32`, `128` threads/TG, `8.0 KiB` TG SRAM) Metal 4 FP16-activation x
/// BF16-weight matmul (`17 <= rows <= 32, out_features > 512, in_features >= 512, in_features % 64 == 0`).
pub const BF16_F16A_TENSOR_SK4_N32_R32_KERNEL: &str = "bf16_f16a_matmul_tensor_sk4_n32_r32";

/// Full-width `BN = 32` `128 B`-interleaved intra-TG Split-K (`SK = 8`, `BM_ACTIVE = 8, BN = 32`,
/// `256` threads/TG, `8.0 KiB` TG SRAM) Metal 4 FP16-activation x BF16-weight matmul
/// (`rows <= 8, 513 <= out_features <= 4096, in_features >= 512, in_features % 64 == 0`).
pub const BF16_F16A_TENSOR_SK8_R8_KERNEL: &str = "bf16_f16a_matmul_tensor_sk8_r8";

/// Full-width `BN = 32` `128 B`-interleaved intra-TG Split-K (`SK = 8`, `BM = 16, BN = 32`,
/// `256` threads/TG, `8.0 KiB` TG SRAM across two 8-row halves) Metal 4 FP16-activation x
/// BF16-weight matmul (`9 <= rows <= 16, 513 <= out_features <= 4096, in_features >= 512, in_features % 64 == 0`).
pub const BF16_F16A_TENSOR_SK8_N32_M16_KERNEL: &str = "bf16_f16a_matmul_tensor_sk8_n32_m16";

/// Full-width `BN = 32` `128 B`-interleaved single-pass `M_BLOCKS = 2` intra-TG Split-K
/// (`SK = 8`, `BM = 32, BN = 32`, `256` threads/TG, `8.0 KiB` TG SRAM reused across both 16-row
/// blocks) Metal 4 FP16-activation x BF16-weight matmul
/// (`17 <= rows <= 32, 513 <= out_features <= 4096, in_features >= 512, in_features % 64 == 0`).
pub const BF16_F16A_TENSOR_SK8_N32_R32_KERNEL: &str = "bf16_f16a_matmul_tensor_sk8_n32_r32";

/// Fused dense BF16 `gate + up + SwiGLU` (with optional per-row scalar sigmoid gate) -> raw FP16
/// Metal 4 TensorOps kernel (`BM = 16, BN = 16, SK = 8`, `256` threads/TG, `8.0 KiB` TG SRAM).
pub const BF16_F16A_GATE_UP_SWIGLU_GATED_TENSOR_SK8_M16_TO_F16_KERNEL: &str =
    "bf16_f16a_matmul_gate_up_swiglu_gated_tensor_sk8_m16_to_f16";

/// Zero-SRAM, zero-conversion narrow BF16 TensorOps matmul kernel (`BM = 16, BN = 32`, `32` threads/TG).
pub const BF16_F32A_TENSOR_S16_KERNEL: &str = "bf16_f32a_matmul_tensor_s16";

/// Zero-staging Metal 4 direct device-memory BF16 x BF16 -> FP32 matmul kernel.
pub const BF16_TENSOR_KERNEL: &str = "bf16_matmul_tensor";

/// Zero-staging Metal 4 `32 x 32` BF16 x BF16 -> FP32 matmul kernel for narrow `out_features <= 128`.
pub const BF16_TENSOR_M32_KERNEL: &str = "bf16_matmul_tensor_m32";
pub const BF16_TENSOR_BIAS_BF16_KERNEL: &str = "bf16_matmul_tensor_bias_bf16";
pub const BF16_TENSOR_BIAS_F32_KERNEL: &str = "bf16_matmul_tensor_bias_f32";
pub const BF16_TENSOR_BIAS_RESIDUAL_F32_KERNEL: &str = "bf16_matmul_tensor_bias_residual_f32";
pub const BF16_TENSOR_BIAS_SCALED_RESIDUAL_F32_KERNEL: &str =
    "bf16_matmul_tensor_bias_scaled_residual_f32";
pub const BF16_TENSOR_BIAS_GELU_TANH_BF16_KERNEL: &str = "bf16_matmul_tensor_bias_gelu_tanh_bf16";
pub const BF16_TENSOR_BIAS_GELU_ERF_BF16_KERNEL: &str = "bf16_matmul_tensor_bias_gelu_erf_bf16";

/// Apple10 Metal 4 native `simdgroup_matrix<bfloat, 8, 8>` BF16 matmul kernel.
pub const BF16_BFLOAT_MMA_KERNEL: &str = "bf16_matmul_bfloat_mma";

/// Convert FP32 activations into a 64-row-padded BF16 block for `bf16_matmul_tensor`.
pub const F32_TO_BF16_KERNEL: &str = "f32_to_bf16";

/// Dispatch `q6_matmul_tensor` (or `q6_matmul_tensor_m64`) on a float32
/// activation block using `x_half` scratch.
#[allow(clippy::too_many_arguments)]
pub fn encode_q6_matmul_tensor(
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
    encode_q6_matmul_tensor_f16(encoder, shape, x_half, packed, scales, biases, out)
}

/// Dispatch `q6_matmul_tensor` (`_m32` / `_m64` / `m128`) directly on a
/// pre-converted, tile-padded FP16 activation buffer `x_half`.
#[allow(clippy::too_many_arguments)]
pub fn encode_q6_matmul_tensor_f16(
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
    let (columns, default_rows) = shape.dispatch_groups();
    let (kernel, rows) = if shape.rows <= Q4_TENSOR_M32_ROWS_PER_GROUP {
        (
            Q6_TENSOR_M32_KERNEL,
            shape.rows.div_ceil(Q4_TENSOR_M32_ROWS_PER_GROUP),
        )
    } else if shape.rows <= Q4_TENSOR_M64_ROWS_PER_GROUP {
        (Q6_TENSOR_M64_KERNEL, default_rows)
    } else {
        (Q6_TENSOR_KERNEL, default_rows)
    };
    encoder.dispatch_threadgroups(kernel, columns, rows, Q4_TENSOR_LANES)?;
    Ok(())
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

const _: () = assert!(std::mem::size_of::<Q6Split5Params>() == 32);

/// Dispatch fused multi-output `q6_matmul_tensor_split5{,_m64,_m32}` writing up to 5
/// `64`-column-aligned output projections directly from cooperative tensor registers
/// (eliminating intermediate fused buffer writes and `split_rows_5way_f32` copies).
#[allow(clippy::too_many_arguments)]
pub fn encode_q6_matmul_tensor_split5_f16(
    encoder: &Encoder<'_>,
    shape: TensorMatmulShape,
    x_half: &Buffer,
    packed: &Buffer,
    scales: &Buffer,
    biases: &Buffer,
    outputs: &[(&Buffer, usize)],
) -> Result<(), GpuError> {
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
        let needed = shape
            .rows
            .checked_mul(width)
            .and_then(|n| n.checked_mul(size_of::<f32>()))
            .ok_or_else(|| GpuError::Encode("q6_matmul_tensor_split5 byte overflow".into()))?;
        if buf.len() < needed {
            return Err(GpuError::Encode(format!(
                "q6_matmul_tensor_split5 output[{idx}] needs {needed} bytes, buffer has {}",
                buf.len()
            )));
        }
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

    let (columns, default_rows) = shape.dispatch_groups();
    let (kernel, rows) = if shape.rows <= Q4_TENSOR_M32_ROWS_PER_GROUP {
        (
            Q6_TENSOR_SPLIT5_M32_KERNEL,
            shape.rows.div_ceil(Q4_TENSOR_M32_ROWS_PER_GROUP),
        )
    } else if shape.rows <= Q4_TENSOR_M64_ROWS_PER_GROUP {
        (Q6_TENSOR_SPLIT5_M64_KERNEL, default_rows)
    } else {
        (Q6_TENSOR_SPLIT5_KERNEL, default_rows)
    };
    encoder.dispatch_threadgroups(kernel, columns, rows, Q4_TENSOR_LANES)
}

/// Dispatch Apple10 W6A8 (`int8 x int8 -> int32`) `q6_matmul_tensor_w6a8` directly on
/// pre-quantized `(x_codes, x_scales)` (`f32_to_i8_g64`).
#[allow(clippy::too_many_arguments)]
pub fn encode_q6_matmul_tensor_w6a8_i8(
    encoder: &Encoder<'_>,
    shape: TensorMatmulShape,
    x_codes: &Buffer,
    x_scales: &Buffer,
    packed: &Buffer,
    scales: &Buffer,
    biases: &Buffer,
    out: &Buffer,
) -> Result<(), GpuError> {
    let storage_rows = w4a8_storage_rows(shape.rows);
    encoder.bind(0, x_codes);
    encoder.bind(1, x_scales);
    encoder.bind(2, packed);
    encoder.bind(3, scales);
    encoder.bind(4, biases);
    encoder.bind(5, out);
    encoder.set_u32x4(
        6,
        [
            shape.rows as u32,
            shape.out_features as u32,
            shape.in_features as u32,
            storage_rows as u32,
        ],
    );
    encoder.dispatch_threadgroups(
        Q6_TENSOR_W6A8_KERNEL,
        shape.out_features.div_ceil(32),
        shape.rows.div_ceil(128),
        Q4_TENSOR_LANES,
    )
}

metal_params! {
    /// Mirrors `struct Q6W6A8Split5Params` in `crates/metal/kernels/nn_linear_tensor.metal`.
    struct Q6W6A8Split5Params {
        rows: u32,
        total_out: u32,
        in_features: u32,
        storage_rows: u32,
        end0: u32,
        end1: u32,
        end2: u32,
        end3: u32,
        end4: u32,
        pad0: u32,
        pad1: u32,
        pad2: u32,
    }
}

const _: () = assert!(std::mem::size_of::<Q6W6A8Split5Params>() == 48);

/// Dispatch fused multi-output Apple10 W6A8 `q6_matmul_tensor_w6a8_split5` directly on
/// pre-quantized `(x_codes, x_scales)` into up to 5 `32`-column-aligned output buffers.
#[allow(clippy::too_many_arguments)]
pub fn encode_q6_matmul_tensor_w6a8_split5_i8(
    encoder: &Encoder<'_>,
    shape: TensorMatmulShape,
    x_codes: &Buffer,
    x_scales: &Buffer,
    packed: &Buffer,
    scales: &Buffer,
    biases: &Buffer,
    outputs: &[(&Buffer, usize)],
) -> Result<(), GpuError> {
    if outputs.is_empty() || outputs.len() > 5 {
        return Err(GpuError::Encode(format!(
            "q6_matmul_tensor_w6a8_split5 requires 1..=5 outputs, got {}",
            outputs.len()
        )));
    }
    let mut ends = [0u32; 5];
    let mut cursor = 0usize;
    for (idx, &(buf, width)) in outputs.iter().enumerate() {
        if width == 0 || !width.is_multiple_of(32) {
            return Err(GpuError::Encode(format!(
                "q6_matmul_tensor_w6a8_split5 output[{idx}] width ({width}) must be a non-zero multiple of 32"
            )));
        }
        let needed = shape
            .rows
            .checked_mul(width)
            .and_then(|n| n.checked_mul(size_of::<f32>()))
            .ok_or_else(|| GpuError::Encode("q6_matmul_tensor_w6a8_split5 byte overflow".into()))?;
        if buf.len() < needed {
            return Err(GpuError::Encode(format!(
                "q6_matmul_tensor_w6a8_split5 output[{idx}] needs {needed} bytes, buffer has {}",
                buf.len()
            )));
        }
        cursor += width;
        ends[idx] = cursor as u32;
    }
    if cursor != shape.out_features {
        return Err(GpuError::Encode(format!(
            "q6_matmul_tensor_w6a8_split5 widths sum to {cursor}, expected out_features={}",
            shape.out_features
        )));
    }
    ends[outputs.len()..].fill(cursor as u32);

    let storage_rows = w4a8_storage_rows(shape.rows) as u32;
    let params = Q6W6A8Split5Params {
        rows: shape.rows as u32,
        total_out: shape.out_features as u32,
        in_features: shape.in_features as u32,
        storage_rows,
        end0: ends[0],
        end1: ends[1],
        end2: ends[2],
        end3: ends[3],
        end4: ends[4],
        pad0: 0,
        pad1: 0,
        pad2: 0,
    };

    encoder.bind(0, x_codes);
    encoder.bind(1, x_scales);
    encoder.bind(2, packed);
    encoder.bind(3, scales);
    encoder.bind(4, biases);
    let fallback_buf = outputs[0].0;
    for slot in 0..5 {
        encoder.bind(5 + slot, outputs.get(slot).map_or(fallback_buf, |o| o.0));
    }
    encoder.set_bytes(10, params.as_bytes());
    encoder.dispatch_threadgroups(
        Q6_TENSOR_W6A8_SPLIT5_KERNEL,
        shape.out_features.div_ceil(32),
        shape.rows.div_ceil(128),
        Q4_TENSOR_LANES,
    )
}

/// Dispatch zero-staging Metal 4 `bf16_f16a_matmul_tensor{,_m64}` (`10`-bit FP16 activation x BF16
/// weight -> FP32) on a pre-converted FP16 activation buffer `x_half`.
pub fn encode_bf16_f16a_matmul_tensor_f16(
    encoder: &Encoder<'_>,
    rows: usize,
    out_features: usize,
    in_features: usize,
    x_half: &Buffer,
    weight_bf16: &Buffer,
    out: &Buffer,
) -> Result<(), GpuError> {
    if rows == 0 || out_features == 0 || in_features == 0 {
        return Err(GpuError::Encode(
            "bf16_f16a_matmul_tensor requires non-zero dimensions".into(),
        ));
    }
    encoder.bind(0, x_half);
    encoder.bind(1, weight_bf16);
    encoder.bind(2, out);
    encoder.set_u32x4(
        3,
        [
            rows as u32,
            out_features as u32,
            in_features as u32,
            out_features as u32,
        ],
    );
    let aligned_g64 = in_features.is_multiple_of(64)
        && x_half.span_offset().is_multiple_of(8)
        && (x_half.gpu_address() as usize).is_multiple_of(8)
        && weight_bf16.span_offset().is_multiple_of(8)
        && (weight_bf16.gpu_address() as usize).is_multiple_of(8)
        && out.span_offset().is_multiple_of(16)
        && (out.gpu_address() as usize).is_multiple_of(16);
    // Keep `out_features > 512` (`513..=4096`): `shared_down_proj [2048, 512]` gets `sk8`,
    // while narrow `router_gate [256, 2048]` (`out_features <= 512`) stays on `BN = 16` `sk4_m16`
    // (`16` TGs instead of starving to `8` TGs).
    let sk8_eligible = (513..=4096).contains(&out_features) && in_features >= 512 && aligned_g64;
    if rows <= 8
        && sk8_eligible
        && encoder
            .device
            .pipelines
            .contains_key(BF16_F16A_TENSOR_SK8_R8_KERNEL)
    {
        encoder.dispatch_threadgroups(
            BF16_F16A_TENSOR_SK8_R8_KERNEL,
            out_features.div_ceil(32),
            1,
            256,
        )
    } else if (9..=16).contains(&rows)
        && sk8_eligible
        && encoder
            .device
            .pipelines
            .contains_key(BF16_F16A_TENSOR_SK8_N32_M16_KERNEL)
    {
        encoder.dispatch_threadgroups(
            BF16_F16A_TENSOR_SK8_N32_M16_KERNEL,
            out_features.div_ceil(32),
            1,
            256,
        )
    } else if (17..=32).contains(&rows)
        && sk8_eligible
        && encoder
            .device
            .pipelines
            .contains_key(BF16_F16A_TENSOR_SK8_N32_R32_KERNEL)
    {
        encoder.dispatch_threadgroups(
            BF16_F16A_TENSOR_SK8_N32_R32_KERNEL,
            out_features.div_ceil(32),
            1,
            256,
        )
    } else if (17..=32).contains(&rows)
        && sk8_eligible
        && encoder
            .device
            .pipelines
            .contains_key(BF16_F16A_TENSOR_SK8_N32_M16_KERNEL)
    {
        encoder.dispatch_threadgroups(
            BF16_F16A_TENSOR_SK8_N32_M16_KERNEL,
            out_features.div_ceil(32),
            rows.div_ceil(16),
            256,
        )
    } else if rows <= 8
        && out_features > 512
        && in_features >= 512
        && encoder
            .device
            .pipelines
            .contains_key(BF16_F16A_TENSOR_SK4_R8_KERNEL)
    {
        encoder.dispatch_threadgroups(
            BF16_F16A_TENSOR_SK4_R8_KERNEL,
            out_features.div_ceil(32),
            1,
            Q4_TENSOR_LANES,
        )
    } else if (17..=32).contains(&rows)
        && out_features > 512
        && in_features >= 512
        && aligned_g64
        && encoder
            .device
            .pipelines
            .contains_key(BF16_F16A_TENSOR_SK4_N32_R32_KERNEL)
    {
        encoder.dispatch_threadgroups(
            BF16_F16A_TENSOR_SK4_N32_R32_KERNEL,
            out_features.div_ceil(32),
            1,
            Q4_TENSOR_LANES,
        )
    } else if (9..=32).contains(&rows)
        && out_features > 512
        && in_features >= 512
        && encoder
            .device
            .pipelines
            .contains_key(BF16_F16A_TENSOR_SK4_N32_M16_KERNEL)
    {
        encoder.dispatch_threadgroups(
            BF16_F16A_TENSOR_SK4_N32_M16_KERNEL,
            out_features.div_ceil(32),
            rows.div_ceil(16),
            Q4_TENSOR_LANES,
        )
    } else if rows <= 32
        && in_features >= 512
        && encoder
            .device
            .pipelines
            .contains_key(BF16_F16A_TENSOR_SK4_M16_KERNEL)
    {
        encoder.dispatch_threadgroups(
            BF16_F16A_TENSOR_SK4_M16_KERNEL,
            out_features.div_ceil(16),
            rows.div_ceil(16),
            Q4_TENSOR_LANES,
        )
    } else if out_features <= 32 || rows <= 32 {
        encoder.dispatch_threadgroups(
            BF16_F16A_TENSOR_M64_KERNEL,
            out_features.div_ceil(32),
            rows.div_ceil(16),
            SIMDGROUP_WIDTH,
        )
    } else {
        encoder.dispatch_threadgroups(
            BF16_F16A_TENSOR_KERNEL,
            out_features.div_ceil(64),
            rows.div_ceil(32),
            Q4_TENSOR_LANES,
        )
    }
}

/// Dispatch fused dense BF16 `gate + up + SwiGLU` (with optional per-row scalar sigmoid gate)
/// -> contiguous row-major raw FP16 (`bf16_f16a_matmul_gate_up_swiglu_gated_tensor_sk8_m16_to_f16`,
/// `rows in 1..=32`, `BM = 16, BN = 16, SK = 8`, `256` threads/TG).
///
/// When `shared_scalar_gate` is `Some(buf)` (`[rows]` FP32), multiplies each output row by
/// `sigmoid(shared_scalar_gate[row])`; when `None`, emits plain `silu(gate) * up`.
#[allow(clippy::too_many_arguments)]
pub fn encode_bf16_f16a_matmul_gate_up_swiglu_gated_tensor_sk8_m16_to_f16(
    encoder: &Encoder<'_>,
    rows: usize,
    out_features: usize,
    in_features: usize,
    x_half: &Buffer,
    gate_weight_bf16: &Buffer,
    up_weight_bf16: &Buffer,
    shared_scalar_gate: Option<&Buffer>,
    out_half: &Buffer,
) -> Result<(), GpuError> {
    let kernel = BF16_F16A_GATE_UP_SWIGLU_GATED_TENSOR_SK8_M16_TO_F16_KERNEL;
    if rows == 0 || rows > 32 || out_features == 0 || in_features == 0 {
        return Err(GpuError::Encode(format!(
            "{kernel} invalid shape ({rows}, {out_features}, {in_features})"
        )));
    }
    let rows_u32 = u32::try_from(rows)
        .map_err(|_| GpuError::Encode(format!("{kernel} rows overflow u32: {rows}")))?;
    let out_u32 = u32::try_from(out_features).map_err(|_| {
        GpuError::Encode(format!(
            "{kernel} out_features overflow u32: {out_features}"
        ))
    })?;
    let in_u32 = u32::try_from(in_features).map_err(|_| {
        GpuError::Encode(format!("{kernel} in_features overflow u32: {in_features}"))
    })?;
    let check_align = |buf: &Buffer, align: usize, label: &str| -> Result<(), GpuError> {
        if !buf.span_offset().is_multiple_of(align)
            || !(buf.gpu_address() as usize).is_multiple_of(align)
        {
            return Err(GpuError::Encode(format!(
                "{kernel} {label} must be {align}B-aligned (span_offset={}, gpu_address={:#x})",
                buf.span_offset(),
                buf.gpu_address()
            )));
        }
        Ok(())
    };
    check_align(x_half, size_of::<u16>(), "x_half")?;
    check_align(gate_weight_bf16, size_of::<u16>(), "gate_weight_bf16")?;
    check_align(up_weight_bf16, size_of::<u16>(), "up_weight_bf16")?;
    check_align(out_half, size_of::<u16>(), "out_half")?;
    let x_bytes = rows
        .checked_mul(in_features)
        .and_then(|n| n.checked_mul(size_of::<u16>()))
        .ok_or_else(|| GpuError::Encode(format!("{kernel} x_half byte overflow")))?;
    let w_bytes = out_features
        .checked_mul(in_features)
        .and_then(|n| n.checked_mul(size_of::<u16>()))
        .ok_or_else(|| GpuError::Encode(format!("{kernel} weight byte overflow")))?;
    let out_bytes = rows
        .checked_mul(out_features)
        .and_then(|n| n.checked_mul(size_of::<u16>()))
        .ok_or_else(|| GpuError::Encode(format!("{kernel} out_half byte overflow")))?;
    if x_half.len() < x_bytes
        || gate_weight_bf16.len() < w_bytes
        || up_weight_bf16.len() < w_bytes
        || out_half.len() < out_bytes
    {
        return Err(GpuError::Encode(format!(
            "{kernel} buffer too small (x_half {}/{x_bytes}, gate {}/{w_bytes}, up {}/{w_bytes}, out_half {}/{out_bytes})",
            x_half.len(),
            gate_weight_bf16.len(),
            up_weight_bf16.len(),
            out_half.len(),
        )));
    }
    let flags = if let Some(gate_buf) = shared_scalar_gate {
        check_align(gate_buf, size_of::<f32>(), "shared_scalar_gate")?;
        let gate_bytes = rows.checked_mul(size_of::<f32>()).ok_or_else(|| {
            GpuError::Encode(format!("{kernel} shared_scalar_gate byte overflow"))
        })?;
        if gate_buf.len() < gate_bytes {
            return Err(GpuError::Encode(format!(
                "{kernel} shared_scalar_gate buffer too small ({}/{gate_bytes})",
                gate_buf.len()
            )));
        }
        1u32
    } else {
        0u32
    };

    encoder.bind(0, x_half);
    encoder.bind(1, gate_weight_bf16);
    encoder.bind(2, up_weight_bf16);
    encoder.bind(3, shared_scalar_gate.unwrap_or(x_half));
    encoder.bind(4, out_half);
    encoder.set_u32x4(5, [rows_u32, out_u32, in_u32, flags]);
    encoder.dispatch_threadgroups(kernel, out_features.div_ceil(16), rows.div_ceil(16), 256)
}

/// Typed [`RawF16Act`] wrapper around
/// [`encode_bf16_f16a_matmul_gate_up_swiglu_gated_tensor_sk8_m16_to_f16`], returning
/// an unpadded `RawF16Act` (`zero_padded_rows = rows`).
#[allow(clippy::too_many_arguments)]
pub fn encode_bf16_f16a_matmul_gate_up_swiglu_gated_tensor_sk8_m16_to_f16_into(
    encoder: &Encoder<'_>,
    out_features: usize,
    x_half: &RawF16Act,
    gate_weight_bf16: &Buffer,
    up_weight_bf16: &Buffer,
    shared_scalar_gate: Option<&Buffer>,
    out_half: &Buffer,
) -> Result<RawF16Act, GpuError> {
    let rows = x_half.rows();
    let in_features = x_half.cols();
    let dst = RawF16Act::unpadded(out_half.clone(), rows, out_features)?;
    encode_bf16_f16a_matmul_gate_up_swiglu_gated_tensor_sk8_m16_to_f16(
        encoder,
        rows,
        out_features,
        in_features,
        x_half.buf(),
        gate_weight_bf16,
        up_weight_bf16,
        shared_scalar_gate,
        out_half,
    )?;
    Ok(dst)
}

/// Dispatch zero-SRAM, zero-conversion Apple10 `bf16_f32a_matmul_tensor_s16` (`BM = 16, BN = 32`,
/// `32` threads/TG) directly on an FP32 activation buffer `x` (`[rows, in_features]`) and BF16
/// `weight_bf16` (`[out_features, in_features]`), saturating all GPU cores on narrow `out_features <= 128`.
pub fn encode_bf16_f32a_matmul_tensor_s16(
    encoder: &Encoder<'_>,
    rows: usize,
    out_features: usize,
    in_features: usize,
    x: &Buffer,
    weight_bf16: &Buffer,
    out: &Buffer,
) -> Result<(), GpuError> {
    if rows == 0 || out_features == 0 || in_features == 0 {
        return Err(GpuError::Encode(
            "bf16_f32a_matmul_tensor_s16 requires non-zero dimensions".into(),
        ));
    }
    encoder.bind(0, x);
    encoder.bind(1, weight_bf16);
    encoder.bind(2, out);
    encoder.set_u32x4(
        3,
        [rows as u32, out_features as u32, in_features as u32, 0u32],
    );
    encoder.dispatch_threadgroups(
        BF16_F32A_TENSOR_S16_KERNEL,
        out_features.div_ceil(32),
        rows.div_ceil(16),
        SIMDGROUP_WIDTH,
    )
}

/// Dispatch zero-staging Metal 4 `bf16_matmul_tensor_m32` (`BM = 32, BN = 64, dynamic_extent`)
/// on a pre-converted 64-row-padded BF16 activation buffer `x_bf16`.
pub fn encode_bf16_matmul_tensor_m32(
    encoder: &Encoder<'_>,
    rows: usize,
    out_features: usize,
    in_features: usize,
    x_bf16: &Buffer,
    weight_bf16: &Buffer,
    out: &Buffer,
) -> Result<(), GpuError> {
    if rows == 0 || out_features == 0 || in_features == 0 {
        return Err(GpuError::Encode(
            "bf16_matmul_tensor_m32 requires non-zero dimensions".into(),
        ));
    }
    encoder.bind(0, x_bf16);
    encoder.bind(1, weight_bf16);
    encoder.bind(2, out);
    encoder.set_u32x4(
        3,
        [
            rows as u32,
            out_features as u32,
            in_features as u32,
            out_features as u32,
        ],
    );
    encoder.dispatch_threadgroups(
        BF16_TENSOR_M32_KERNEL,
        out_features.div_ceil(64),
        rows.div_ceil(32),
        Q4_TENSOR_LANES,
    )
}

/// Dispatch `q8_matmul_tensor` (or `q8_matmul_tensor_m64` / `_m32`) on a float32
/// activation block using `x_half` scratch.
#[allow(clippy::too_many_arguments)]
pub fn encode_q8_matmul_tensor(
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
    encode_q8_matmul_tensor_f16(encoder, shape, x_half, packed, scales, biases, out)
}

/// Dispatch `q8_matmul_tensor` (`_m32` / `_m64` / `m128`) directly on a
/// pre-converted, tile-padded FP16 activation buffer `x_half`.
#[allow(clippy::too_many_arguments)]
pub fn encode_q8_matmul_tensor_f16(
    encoder: &Encoder<'_>,
    shape: TensorMatmulShape,
    x_half: &Buffer,
    packed: &Buffer,
    scales: &Buffer,
    biases: &Buffer,
    out: &Buffer,
) -> Result<(), GpuError> {
    let (columns, default_rows) = shape.dispatch_groups();
    let (kernel, rows, min_x_half_rows) = if shape.rows <= Q4_TENSOR_M32_ROWS_PER_GROUP {
        let groups = shape.rows.div_ceil(Q4_TENSOR_M32_ROWS_PER_GROUP);
        (
            Q8_TENSOR_M32_KERNEL,
            groups,
            groups * Q4_TENSOR_M32_ROWS_PER_GROUP,
        )
    } else if shape.rows <= Q4_TENSOR_M64_ROWS_PER_GROUP {
        (
            Q8_TENSOR_M64_KERNEL,
            default_rows,
            Q4_TENSOR_M64_ROWS_PER_GROUP,
        )
    } else {
        (
            Q8_TENSOR_KERNEL,
            default_rows,
            default_rows * Q4_TENSOR_ROWS_PER_GROUP,
        )
    };
    check_q8_tensor_buffers(
        "q8_matmul_tensor",
        shape,
        min_x_half_rows,
        x_half,
        packed,
        scales,
        biases,
        out,
    )?;
    encoder.bind(0, x_half);
    encoder.bind(1, packed);
    encoder.bind(2, scales);
    encoder.bind(3, biases);
    encoder.bind(4, out);
    encoder.set_u32x4(5, shape.config());
    encoder.dispatch_threadgroups(kernel, columns, rows, Q4_TENSOR_LANES)?;
    Ok(())
}

/// Dispatch Apple10 small-M native `simdgroup_matrix<bfloat, 8, 8>` BF16 matmul
/// (`bf16_matmul_bfloat_mma`, requires `in_features % 32 == 0`).
pub fn encode_bf16_matmul_bfloat_mma(
    encoder: &Encoder<'_>,
    rows: usize,
    out_features: usize,
    in_features: usize,
    x: &Buffer,
    weight_bf16: &Buffer,
    out: &Buffer,
) -> Result<(), GpuError> {
    if rows == 0 || out_features == 0 || in_features == 0 || !in_features.is_multiple_of(32) {
        return Err(GpuError::Encode(
            "bf16_matmul_bfloat_mma requires non-zero dims and in_features % 32 == 0".into(),
        ));
    }
    encoder.bind(0, x);
    encoder.bind(1, weight_bf16);
    encoder.bind(2, out);
    encoder.set_u32x4(
        3,
        [
            rows as u32,
            out_features as u32,
            in_features as u32,
            out_features as u32,
        ],
    );
    encoder.dispatch_threadgroups(
        BF16_BFLOAT_MMA_KERNEL,
        out_features.div_ceil(16),
        rows.div_ceil(8),
        Q4_TENSOR_LANES,
    )?;
    Ok(())
}

/// Convert a float32 activation block into a 64-row-padded BF16 block.
pub fn encode_f32_to_bf16(
    encoder: &Encoder<'_>,
    x: &Buffer,
    out: &Buffer,
    rows: usize,
    width: usize,
) -> Result<(), GpuError> {
    encode_f32_to_bf16_at(encoder, x, 0, out, rows, width)
}

/// Convert a float32 activation slice starting at `x_byte_offset` into a
/// 64-row-padded BF16 block.
pub fn encode_f32_to_bf16_at(
    encoder: &Encoder<'_>,
    x: &Buffer,
    x_byte_offset: usize,
    out: &Buffer,
    rows: usize,
    width: usize,
) -> Result<(), GpuError> {
    if rows == 0 || width == 0 {
        return Ok(());
    }
    let padded_rows = rows.div_ceil(64) * 64;
    encoder.bind_at(0, x, x_byte_offset);
    encoder.bind(1, out);
    encoder.set_u32x2(6, [rows as u32, width as u32]);
    encoder.dispatch_threadgroups(
        F32_TO_BF16_KERNEL,
        width.div_ceil(CONVERT_LANES * 4),
        padded_rows,
        CONVERT_LANES,
    )?;
    Ok(())
}

// ---------------------------------------------------------------------------
// Apple10 Metal 4 W4A8 (`int8 x int8 -> int32`) affine Q4G64 prefill encoders
// ---------------------------------------------------------------------------

/// Dynamic per-row per-64-group FP32 -> INT8 quantizer kernel.
pub const F32_TO_I8_G64_KERNEL: &str = "f32_to_i8_g64";

/// Dynamic per-row per-64-group BF16 -> INT8 quantizer kernel.
pub const BF16_TO_I8_G64_KERNEL: &str = "bf16_to_i8_g64";

/// Fused FP32 SwiGLU -> per-64-group INT8 quantizer kernel.
pub const SWIGLU_F32_TO_I8_G64_KERNEL: &str = "swiglu_f32_to_i8_g64";

/// Fused BF16 SwiGLU -> per-64-group INT8 quantizer kernel.
pub const SWIGLU_BF16_TO_I8_G64_KERNEL: &str = "swiglu_bf16_to_i8_g64";

/// Fused `plain * sigmoid(gate)` -> per-64-group INT8 quantizer kernel.
pub const MUL_SIGMOID_TO_I8_G64_KERNEL: &str = "mul_sigmoid_to_i8_g64";

/// Primary `128x32` W4A8 Q4G64 TensorOps matmul -> FP32 kernel.
pub const Q4_TENSOR_W4A8_KERNEL: &str = "q4_matmul_tensor_w4a8";

/// Primary `128x32` W4A8 Q4G64 TensorOps matmul -> BF16 kernel.
pub const Q4_TENSOR_W4A8_BF16_KERNEL: &str = "q4_matmul_tensor_w4a8_bf16";

/// Medium-M `64x64` W4A8 Q4G64 TensorOps matmul -> FP32 kernel (`32 < rows <= 64`).
pub const Q4_TENSOR_W4A8_M64_KERNEL: &str = "q4_matmul_tensor_w4a8_m64";

/// Medium-M `64x64` W4A8 Q4G64 TensorOps matmul -> BF16 kernel (`32 < rows <= 64`).
pub const Q4_TENSOR_W4A8_BF16_M64_KERNEL: &str = "q4_matmul_tensor_w4a8_bf16_m64";

/// Short-M `32x64` W4A8 Q4G64 TensorOps matmul -> FP32 kernel (`rows <= 32`).
pub const Q4_TENSOR_W4A8_M32_KERNEL: &str = "q4_matmul_tensor_w4a8_m32";

/// Short-M `32x64` W4A8 Q4G64 TensorOps matmul -> BF16 kernel (`rows <= 32`).
pub const Q4_TENSOR_W4A8_BF16_M32_KERNEL: &str = "q4_matmul_tensor_w4a8_bf16_m32";

/// Every MSL function compiled into `genie-tensor.metallib` (`nn_linear_tensor.metal`).
pub const TENSOR_KERNELS: &[&str] = &[
    Q4_TENSOR_KERNEL,
    Q4_TENSOR_BF16_KERNEL,
    Q4_TENSOR_M64_KERNEL,
    Q4_TENSOR_BF16_M64_KERNEL,
    Q4_TENSOR_M32_KERNEL,
    Q4_TENSOR_BF16_M32_KERNEL,
    relpos_prefill::Q5_TENSOR_KERNEL,
    relpos_prefill::Q5_TENSOR_M64_KERNEL,
    Q6_TENSOR_KERNEL,
    Q6_TENSOR_M64_KERNEL,
    Q6_TENSOR_M32_KERNEL,
    Q6_TENSOR_SPLIT5_KERNEL,
    Q6_TENSOR_SPLIT5_M64_KERNEL,
    Q6_TENSOR_SPLIT5_M32_KERNEL,
    Q6_TENSOR_W6A8_KERNEL,
    Q6_TENSOR_W6A8_SPLIT5_KERNEL,
    Q8_TENSOR_KERNEL,
    Q8_TENSOR_M64_KERNEL,
    Q8_TENSOR_M32_KERNEL,
    BF16_F16A_TENSOR_KERNEL,
    BF16_F16A_TENSOR_M64_KERNEL,
    BF16_F16A_TENSOR_SK4_M16_KERNEL,
    BF16_F16A_TENSOR_SK4_R8_KERNEL,
    BF16_F16A_TENSOR_SK4_N32_M16_KERNEL,
    BF16_F16A_TENSOR_SK4_N32_R32_KERNEL,
    BF16_F16A_TENSOR_SK8_R8_KERNEL,
    BF16_F16A_TENSOR_SK8_N32_M16_KERNEL,
    BF16_F16A_TENSOR_SK8_N32_R32_KERNEL,
    BF16_F16A_GATE_UP_SWIGLU_GATED_TENSOR_SK8_M16_TO_F16_KERNEL,
    moe::HC_UP_GATED_MIX_Q8_G64_R32_KERNEL,
    BF16_F32A_TENSOR_S16_KERNEL,
    BF16_TENSOR_KERNEL,
    BF16_TENSOR_M32_KERNEL,
    BF16_BFLOAT_MMA_KERNEL,
    F32_TO_F16_KERNEL,
    F32_TO_BF16_KERNEL,
    F32_TO_I8_G64_KERNEL,
    BF16_TO_I8_G64_KERNEL,
    SWIGLU_F32_TO_I8_G64_KERNEL,
    SWIGLU_BF16_TO_I8_G64_KERNEL,
    MUL_SIGMOID_TO_I8_G64_KERNEL,
    Q4_TENSOR_W4A8_KERNEL,
    Q4_TENSOR_W4A8_BF16_KERNEL,
    Q4_TENSOR_W4A8_M64_KERNEL,
    Q4_TENSOR_W4A8_BF16_M64_KERNEL,
    Q4_TENSOR_W4A8_M32_KERNEL,
    Q4_TENSOR_W4A8_BF16_M32_KERNEL,
];

/// Minimum activation row count routed to W4A8 in model prefill.
pub const W4A8_MIN_ROWS: usize = 32;

/// Narrow projections (`out_features <= 64`, e.g., GDN `in_proj_a`/`in_proj_b`
/// decay gates with `O = 48`) stay on the non-W4A8 path.
pub const W4A8_MAX_EXACT_OUT_FEATURES: usize = 64;

/// Minimum reduction width (`in_features >= 512`) routed to W4A8 in model prefill,
/// keeping tiny synthetic test fixtures (`K <= 256`) on the non-W4A8 path while
/// serving every real model projection (`K >= 1024`).
pub const W4A8_MIN_IN_FEATURES: usize = 512;

const W4A8_QUANT_THREADS: usize = 128;
const W4A8_QUANT_ROWS_PER_TG: usize = 4;
const W4A8_QUANT_COLS_PER_GROUP: usize = (W4A8_QUANT_THREADS / 16) * Q4_GROUP;

/// Row stride (16-row = 128-byte aligned `float2`) for coalesced W4A8 `scales[g * storage_rows + m]`.
pub const fn w4a8_storage_rows(rows: usize) -> usize {
    rows.div_ceil(16) * 16
}

/// Required byte capacity for W4A8 `int8` activation codes `[rows, width]`,
/// padded to a 32-row tile boundary so Apple10+ `32x32x64` hardware tensor DMA
/// descriptors never read past the end of the buffer on ragged tail tiles.
pub const fn w4a8_codes_bytes(rows: usize, width: usize) -> usize {
    rows.div_ceil(32) * 32 * width
}

/// Required byte capacity for W4A8 `float2(s_x, sum_x)` metadata `[width / 64, storage_rows]`.
pub const fn w4a8_scales_bytes(rows: usize, width: usize) -> usize {
    (width / Q4_GROUP) * w4a8_storage_rows(rows) * 8
}

fn check_w4a8_quant_buffers(
    label: &str,
    rows: usize,
    cols: usize,
    in_elem_bytes: usize,
    inputs: &[(&Buffer, &str)],
    codes: &Buffer,
    scales: &Buffer,
) -> Result<usize, GpuError> {
    if rows == 0 || cols == 0 || !cols.is_multiple_of(Q4_GROUP) {
        return Err(GpuError::Encode(format!(
            "{label} requires non-zero rows and a {Q4_GROUP}-aligned column width (got rows={rows}, cols={cols})"
        )));
    }
    let storage_rows = w4a8_storage_rows(rows);
    let needed_in = rows
        .checked_mul(cols)
        .and_then(|n| n.checked_mul(in_elem_bytes))
        .ok_or_else(|| GpuError::Encode(format!("{label} input byte size overflow")))?;
    let needed_codes = rows
        .checked_mul(cols)
        .ok_or_else(|| GpuError::Encode(format!("{label} codes byte size overflow")))?;
    let needed_scales = (cols / Q4_GROUP)
        .checked_mul(storage_rows)
        .and_then(|n| n.checked_mul(8))
        .ok_or_else(|| GpuError::Encode(format!("{label} scales byte size overflow")))?;

    let in_align = in_elem_bytes * 4;
    for &(buf, name) in inputs {
        if !buf.span.start.is_multiple_of(in_align) || buf.len() < needed_in {
            return Err(GpuError::Encode(format!(
                "{label} {name} buffer invalid (len={}, offset={}, align={in_align}, needed={needed_in})",
                buf.len(),
                buf.span.start
            )));
        }
    }
    if !codes.span.start.is_multiple_of(4) || codes.len() < needed_codes {
        return Err(GpuError::Encode(format!(
            "{label} codes buffer invalid (len={}, offset={}, needed={needed_codes})",
            codes.len(),
            codes.span.start
        )));
    }
    if !scales.span.start.is_multiple_of(8) || scales.len() < needed_scales {
        return Err(GpuError::Encode(format!(
            "{label} scales buffer invalid (len={}, offset={}, needed={needed_scales})",
            scales.len(),
            scales.span.start
        )));
    }
    Ok(storage_rows)
}

/// Quantize FP32 activations `[rows, cols]` into per-64-group INT8 `codes` + `float2(s_x, sum_x)` `scales`.
pub fn encode_f32_to_i8_g64(
    encoder: &Encoder<'_>,
    rows: usize,
    cols: usize,
    x_f32: &Buffer,
    codes: &Buffer,
    scales: &Buffer,
) -> Result<(), GpuError> {
    let storage_rows = check_w4a8_quant_buffers(
        "f32_to_i8_g64",
        rows,
        cols,
        size_of::<f32>(),
        &[(x_f32, "x_f32")],
        codes,
        scales,
    )?;
    encoder.bind(0, x_f32);
    encoder.bind(1, codes);
    encoder.bind(2, scales);
    encoder.set_u32x3(3, [rows as u32, cols as u32, storage_rows as u32]);
    encoder.dispatch_threadgroups(
        F32_TO_I8_G64_KERNEL,
        cols.div_ceil(W4A8_QUANT_COLS_PER_GROUP),
        rows.div_ceil(W4A8_QUANT_ROWS_PER_TG),
        W4A8_QUANT_THREADS,
    )
}

/// Quantize BF16 activations `[rows, cols]` into per-64-group INT8 `codes` + `float2(s_x, sum_x)` `scales`.
pub fn encode_bf16_to_i8_g64(
    encoder: &Encoder<'_>,
    rows: usize,
    cols: usize,
    x_bf16: &Buffer,
    codes: &Buffer,
    scales: &Buffer,
) -> Result<(), GpuError> {
    let storage_rows = check_w4a8_quant_buffers(
        "bf16_to_i8_g64",
        rows,
        cols,
        size_of::<u16>(),
        &[(x_bf16, "x_bf16")],
        codes,
        scales,
    )?;
    encoder.bind(0, x_bf16);
    encoder.bind(1, codes);
    encoder.bind(2, scales);
    encoder.set_u32x3(3, [rows as u32, cols as u32, storage_rows as u32]);
    encoder.dispatch_threadgroups(
        BF16_TO_I8_G64_KERNEL,
        cols.div_ceil(W4A8_QUANT_COLS_PER_GROUP),
        rows.div_ceil(W4A8_QUANT_ROWS_PER_TG),
        W4A8_QUANT_THREADS,
    )
}

/// Encode fused `SiLU(gate_f32) * linear_f32` directly into per-64-group INT8 `codes` + `scales`.
pub fn encode_swiglu_f32_to_i8_g64(
    encoder: &Encoder<'_>,
    rows: usize,
    cols: usize,
    gate_f32: &Buffer,
    linear_f32: &Buffer,
    codes: &Buffer,
    scales: &Buffer,
) -> Result<(), GpuError> {
    let storage_rows = check_w4a8_quant_buffers(
        "swiglu_f32_to_i8_g64",
        rows,
        cols,
        size_of::<f32>(),
        &[(gate_f32, "gate_f32"), (linear_f32, "linear_f32")],
        codes,
        scales,
    )?;
    encoder.bind(0, gate_f32);
    encoder.bind(1, linear_f32);
    encoder.bind(2, codes);
    encoder.bind(3, scales);
    encoder.set_u32x3(4, [rows as u32, cols as u32, storage_rows as u32]);
    encoder.dispatch_threadgroups(
        SWIGLU_F32_TO_I8_G64_KERNEL,
        cols.div_ceil(W4A8_QUANT_COLS_PER_GROUP),
        rows.div_ceil(W4A8_QUANT_ROWS_PER_TG),
        W4A8_QUANT_THREADS,
    )
}

/// Encode fused `SiLU(gate_bf16) * linear_bf16` directly into per-64-group INT8 `codes` + `scales`.
pub fn encode_swiglu_bf16_to_i8_g64(
    encoder: &Encoder<'_>,
    rows: usize,
    cols: usize,
    gate_bf16: &Buffer,
    linear_bf16: &Buffer,
    codes: &Buffer,
    scales: &Buffer,
) -> Result<(), GpuError> {
    let storage_rows = check_w4a8_quant_buffers(
        "swiglu_bf16_to_i8_g64",
        rows,
        cols,
        size_of::<u16>(),
        &[(gate_bf16, "gate_bf16"), (linear_bf16, "linear_bf16")],
        codes,
        scales,
    )?;
    encoder.bind(0, gate_bf16);
    encoder.bind(1, linear_bf16);
    encoder.bind(2, codes);
    encoder.bind(3, scales);
    encoder.set_u32x3(4, [rows as u32, cols as u32, storage_rows as u32]);
    encoder.dispatch_threadgroups(
        SWIGLU_BF16_TO_I8_G64_KERNEL,
        cols.div_ceil(W4A8_QUANT_COLS_PER_GROUP),
        rows.div_ceil(W4A8_QUANT_ROWS_PER_TG),
        W4A8_QUANT_THREADS,
    )
}

/// Encode fused `plain * sigmoid(gate)` directly into per-64-group INT8 `codes` + `scales`.
pub fn encode_mul_sigmoid_to_i8_g64(
    encoder: &Encoder<'_>,
    rows: usize,
    cols: usize,
    plain_f32: &Buffer,
    gate_f32: &Buffer,
    codes: &Buffer,
    scales: &Buffer,
) -> Result<(), GpuError> {
    let storage_rows = check_w4a8_quant_buffers(
        "mul_sigmoid_to_i8_g64",
        rows,
        cols,
        size_of::<f32>(),
        &[(plain_f32, "plain_f32"), (gate_f32, "gate_f32")],
        codes,
        scales,
    )?;
    encoder.bind(0, plain_f32);
    encoder.bind(1, gate_f32);
    encoder.bind(2, codes);
    encoder.bind(3, scales);
    encoder.set_u32x3(4, [rows as u32, cols as u32, storage_rows as u32]);
    encoder.dispatch_threadgroups(
        MUL_SIGMOID_TO_I8_G64_KERNEL,
        cols.div_ceil(W4A8_QUANT_COLS_PER_GROUP),
        rows.div_ceil(W4A8_QUANT_ROWS_PER_TG),
        W4A8_QUANT_THREADS,
    )
}

#[allow(clippy::too_many_arguments)]
fn encode_q4_matmul_tensor_w4a8_common(
    encoder: &Encoder<'_>,
    shape: TensorMatmulShape,
    x_codes: &Buffer,
    x_scales: &Buffer,
    packed: &Buffer,
    w_scales: &Buffer,
    w_biases: &Buffer,
    out: &Buffer,
    bf16_out: bool,
) -> Result<(), GpuError> {
    let weight_in = if shape.weight_in == 0 {
        shape.in_features
    } else {
        shape.weight_in
    };
    let [_, req_packed, req_scales, req_biases, req_out_f32] =
        q4_required_bytes(shape.rows, shape.out_features, weight_in)?;
    let storage_rows = w4a8_storage_rows(shape.rows);
    let needed_codes = shape
        .rows
        .checked_mul(shape.in_features)
        .ok_or_else(|| GpuError::Encode("w4a8 codes byte size overflow".into()))?;
    let needed_x_scales = (shape.in_features / Q4_GROUP)
        .checked_mul(storage_rows)
        .and_then(|n| n.checked_mul(8))
        .ok_or_else(|| GpuError::Encode("w4a8 x_scales byte size overflow".into()))?;
    let (out_align, needed_out) = if bf16_out {
        (size_of::<u16>(), req_out_f32 / 2)
    } else {
        (size_of::<f32>(), req_out_f32)
    };
    for (buf, align, needed, label) in [
        (x_codes, 4usize, needed_codes, "x_codes"),
        (x_scales, 8usize, needed_x_scales, "x_scales"),
        (packed, size_of::<u32>(), req_packed, "packed"),
        (w_scales, size_of::<u16>(), req_scales, "w_scales"),
        (w_biases, size_of::<u16>(), req_biases, "w_biases"),
        (out, out_align, needed_out, "out"),
    ] {
        if !buf.span.start.is_multiple_of(align) || buf.len() < needed {
            return Err(GpuError::Encode(format!(
                "q4_matmul_tensor_w4a8 {label} buffer invalid (len={}, offset={}, align={align}, needed={needed})",
                buf.len(),
                buf.span.start
            )));
        }
    }

    encoder.bind(0, x_codes);
    encoder.bind(1, x_scales);
    encoder.bind(2, packed);
    encoder.bind(3, w_scales);
    encoder.bind(4, w_biases);
    encoder.bind(5, out);
    encoder.set_u32x4(6, shape.config());
    encoder.set_u32(7, storage_rows as u32);

    let (kernel, bm, bn, threads) = if shape.rows <= 32 {
        let k = if bf16_out {
            Q4_TENSOR_W4A8_BF16_M32_KERNEL
        } else {
            Q4_TENSOR_W4A8_M32_KERNEL
        };
        (k, 32usize, 64usize, 64usize)
    } else if shape.rows <= 64 {
        let k = if bf16_out {
            Q4_TENSOR_W4A8_BF16_M64_KERNEL
        } else {
            Q4_TENSOR_W4A8_M64_KERNEL
        };
        (k, 64usize, 64usize, Q4_TENSOR_LANES)
    } else {
        let k = if bf16_out {
            Q4_TENSOR_W4A8_BF16_KERNEL
        } else {
            Q4_TENSOR_W4A8_KERNEL
        };
        (k, 128usize, 32usize, Q4_TENSOR_LANES)
    };
    let total_tiles = shape.out_features.div_ceil(bn) * shape.rows.div_ceil(bm);
    let walk = 16usize;
    encoder.dispatch_threadgroups(kernel, walk, total_tiles.div_ceil(walk), threads)
}

/// Dispatch W4A8 Q4G64 TensorOps matmul on pre-quantized `(x_codes, x_scales)` -> FP32 `out`.
#[allow(clippy::too_many_arguments)]
pub fn encode_q4_matmul_tensor_w4a8_i8(
    encoder: &Encoder<'_>,
    shape: TensorMatmulShape,
    x_codes: &Buffer,
    x_scales: &Buffer,
    packed: &Buffer,
    w_scales: &Buffer,
    w_biases: &Buffer,
    out: &Buffer,
) -> Result<(), GpuError> {
    encode_q4_matmul_tensor_w4a8_common(
        encoder, shape, x_codes, x_scales, packed, w_scales, w_biases, out, false,
    )
}

/// Dispatch W4A8 Q4G64 TensorOps matmul on pre-quantized `(x_codes, x_scales)` -> BF16 `out_bf16`.
#[allow(clippy::too_many_arguments)]
pub fn encode_q4_matmul_tensor_w4a8_i8_bf16_out(
    encoder: &Encoder<'_>,
    shape: TensorMatmulShape,
    x_codes: &Buffer,
    x_scales: &Buffer,
    packed: &Buffer,
    w_scales: &Buffer,
    w_biases: &Buffer,
    out_bf16: &Buffer,
) -> Result<(), GpuError> {
    encode_q4_matmul_tensor_w4a8_common(
        encoder, shape, x_codes, x_scales, packed, w_scales, w_biases, out_bf16, true,
    )
}

/// Quantize FP32 `x` into `(x_codes, x_scales)` and dispatch W4A8 Q4G64 TensorOps matmul -> FP32 `out`.
#[allow(clippy::too_many_arguments)]
pub fn encode_q4_matmul_tensor_w4a8(
    encoder: &Encoder<'_>,
    shape: TensorMatmulShape,
    x: &Buffer,
    x_codes: &Buffer,
    x_scales: &Buffer,
    packed: &Buffer,
    w_scales: &Buffer,
    w_biases: &Buffer,
    out: &Buffer,
) -> Result<(), GpuError> {
    encode_f32_to_i8_g64(encoder, shape.rows, shape.in_features, x, x_codes, x_scales)?;
    encoder.memory_barrier_buffers();
    encode_q4_matmul_tensor_w4a8_i8(
        encoder, shape, x_codes, x_scales, packed, w_scales, w_biases, out,
    )
}

/// Quantize FP32 `x` into `(x_codes, x_scales)` and dispatch W4A8 Q4G64 TensorOps matmul -> BF16 `out_bf16`.
#[allow(clippy::too_many_arguments)]
pub fn encode_q4_matmul_tensor_w4a8_bf16_out(
    encoder: &Encoder<'_>,
    shape: TensorMatmulShape,
    x: &Buffer,
    x_codes: &Buffer,
    x_scales: &Buffer,
    packed: &Buffer,
    w_scales: &Buffer,
    w_biases: &Buffer,
    out_bf16: &Buffer,
) -> Result<(), GpuError> {
    encode_f32_to_i8_g64(encoder, shape.rows, shape.in_features, x, x_codes, x_scales)?;
    encoder.memory_barrier_buffers();
    encode_q4_matmul_tensor_w4a8_i8_bf16_out(
        encoder, shape, x_codes, x_scales, packed, w_scales, w_biases, out_bf16,
    )
}

/// Elementwise FP32 add (`out = lhs + rhs`), automatically selecting `add_vec4`
/// for aligned wide buffers (`count >= 4096 && count % 4 == 0`).
pub fn encode_add(
    encoder: &Encoder<'_>,
    lhs: &Buffer,
    rhs: &Buffer,
    out: &Buffer,
    count: usize,
) -> Result<(), GpuError> {
    if count == 0 {
        return Ok(());
    }
    encoder.bind(0, lhs);
    encoder.bind(1, rhs);
    encoder.bind(2, out);
    if count >= 4096
        && count.is_multiple_of(4)
        && lhs.span.start.is_multiple_of(16)
        && rhs.span.start.is_multiple_of(16)
        && out.span.start.is_multiple_of(16)
    {
        encoder.dispatch("add_vec4", count / 4, 1, 1)
    } else {
        encoder.dispatch("add", count, 1, 1)
    }
}

/// Causal depthwise Conv1D (width 4) + SiLU with rolling 3-row state update.
///
/// Uses the parallel 2D `conv1d_silu_prefill` + `conv1d_state_update` schedule
/// for long prefill blocks (`tokens > 16`, bit-exact identical to `conv1d_silu`),
/// and the single-pass `conv1d_silu` kernel for short decode/verify blocks.
#[allow(clippy::too_many_arguments)]
pub fn encode_conv1d_silu(
    encoder: &Encoder<'_>,
    qkv: &Buffer,
    qkv_byte_offset: usize,
    weight: &Buffer,
    out: &Buffer,
    out_byte_offset: usize,
    state: &Buffer,
    tokens: usize,
    channels: usize,
) -> Result<(), GpuError> {
    if tokens == 0 || channels == 0 {
        return Ok(());
    }
    if tokens > 16 {
        encoder.bind_at(0, qkv, qkv_byte_offset);
        encoder.bind(1, weight);
        encoder.bind_at(2, out, out_byte_offset);
        encoder.bind(3, state);
        encoder.set_u32x2(4, [tokens as u32, channels as u32]);
        if encoder.supports_w4a8_mxu()
            && channels.is_multiple_of(4)
            && qkv_byte_offset.is_multiple_of(16)
            && out_byte_offset.is_multiple_of(16)
            && state.span.start().is_multiple_of(16)
            && encoder
                .device()
                .max_threads_per_threadgroup(CONV1D_SILU_PREFILL_VEC4_KERNEL)
                .is_some()
        {
            encoder.dispatch_threadgroups(
                CONV1D_SILU_PREFILL_VEC4_KERNEL,
                (channels / 4).div_ceil(128),
                tokens.div_ceil(8),
                128,
            )?;
        } else {
            encoder.dispatch("conv1d_silu_prefill", channels, tokens.div_ceil(16), 1)?;
        }

        encoder.bind_at(0, qkv, qkv_byte_offset);
        encoder.bind(1, state);
        encoder.set_u32x2(2, [tokens as u32, channels as u32]);
        encoder.dispatch("conv1d_state_update", channels, 1, 1)
    } else {
        encoder.bind_at(0, qkv, qkv_byte_offset);
        encoder.bind(1, weight);
        encoder.bind_at(2, out, out_byte_offset);
        encoder.bind(3, state);
        encoder.set_u32x2(4, [tokens as u32, channels as u32]);
        encoder.dispatch("conv1d_silu", channels, 1, 1)
    }
}

/// Dispatch zero-staging Metal 4 `bf16_matmul_tensor` (`64x64` tiles, `dynamic_extent` K).
#[allow(clippy::too_many_arguments)]
pub fn encode_bf16_matmul_tensor_strided(
    encoder: &Encoder<'_>,
    rows: usize,
    out_features: usize,
    in_features: usize,
    x_bf16: &Buffer,
    weight_bf16: &Buffer,
    out: &Buffer,
    out_offset: usize,
    out_stride: usize,
) -> Result<(), GpuError> {
    let stride = out_stride.max(out_features);
    encoder.bind(0, x_bf16);
    encoder.bind(1, weight_bf16);
    encoder.bind_at(2, out, out_offset * 4);
    encoder.set_u32x4(
        3,
        [
            rows as u32,
            out_features as u32,
            in_features as u32,
            stride as u32,
        ],
    );
    encoder.dispatch_threadgroups(
        BF16_TENSOR_KERNEL,
        out_features.div_ceil(64),
        rows.div_ceil(64),
        Q4_TENSOR_LANES,
    )?;
    Ok(())
}

// ---------------------------------------------------------------------------
// The tiled affine 4-bit matmul
// ---------------------------------------------------------------------------

/// The kernel that runs one tiled affine 4-bit matmul.
pub const Q4_TILED_KERNEL: &str = "q4_matmul_tiled";

/// The output rows one tiled affine 4-bit matmul's threadgroup holds.
///
/// One threadgroup owns one simdgroup's worth of output rows, and the lanes
/// read the weight cooperatively, so the host and the kernel carry the same
/// number and the two cannot drift apart without this constant moving in
/// both.
pub const Q4_TILED_LANES: usize = 32;

/// The rows one tiled affine 4-bit matmul folds at a time.
///
/// The block's rows are folded in chunks of this many, and each chunk writes
/// its own rows of the output, so the kernel accepts a block of any size. The
/// weight is streamed once per chunk, so this number is also what decides how
/// much traffic a larger block costs.
pub const Q4_TILED_MAX_ROWS: usize = 16;

/// The shape of one tiled affine 4-bit matmul.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TiledMatmulShape {
    /// How many rows the block carries.
    pub rows: usize,
    /// How many output rows the weight has.
    pub out_features: usize,
    /// How wide one input row is.
    pub in_features: usize,
}

impl TiledMatmulShape {
    /// Check the shape.
    ///
    /// The width has to be a whole number of groups, because one scale and one
    /// bias cover each group of sixty-four values.
    ///
    /// # Errors
    ///
    /// Returns [`GpuError::Encode`] when the width is not a whole number of
    /// groups, or when a dimension is zero.
    pub fn new(rows: usize, out_features: usize, in_features: usize) -> Result<Self, GpuError> {
        if rows == 0 || out_features == 0 || in_features == 0 {
            return Err(GpuError::Encode(
                "a tiled affine 4-bit matmul needs every dimension to be non-zero".to_owned(),
            ));
        }
        if !in_features.is_multiple_of(Q4_GROUP) {
            return Err(GpuError::Encode(format!(
                "a tiled affine 4-bit matmul needs a width that is a whole number of groups of \
                 {Q4_GROUP}, got {in_features}"
            )));
        }
        Ok(Self {
            rows,
            out_features,
            in_features,
        })
    }

    /// The `dims` argument the kernel takes.
    pub fn config(&self) -> [u32; 4] {
        [
            self.rows as u32,
            self.out_features as u32,
            self.in_features as u32,
            Q4_TILED_MAX_ROWS as u32,
        ]
    }

    /// The threadgroups the grid holds.
    ///
    /// One threadgroup covers [`Q4_TILED_LANES`] output rows, and the last one
    /// is short when the output does not divide by that. A short threadgroup
    /// is safe here because every lane of it reaches every barrier; the lanes
    /// past the last output row do their share of the staging and nothing else.
    pub fn dispatch_groups(&self) -> usize {
        self.out_features.div_ceil(Q4_TILED_LANES)
    }
}

/// Bind and dispatch the tiled affine 4-bit matmul.
///
/// One lane owns one output row and every row of the chunk, and the weight is
/// staged in threadgroup memory by a coalesced read before it is folded, so a
/// warp's load reaches one cache line rather than thirty-two. Each row's sum
/// is folded in the order the one-row kernel folds it, so the two agree bit
/// for bit.
pub fn encode_q4_matmul_tiled(
    encoder: &Encoder<'_>,
    shape: TiledMatmulShape,
    x: &Buffer,
    packed: &Buffer,
    scales: &Buffer,
    biases: &Buffer,
    out: &Buffer,
) -> Result<(), GpuError> {
    encoder.bind(0, x);
    encoder.bind(1, packed);
    encoder.bind(2, scales);
    encoder.bind(3, biases);
    encoder.bind(4, out);
    encoder.set_u32x4(5, shape.config());
    // One threadgroup per simdgroup of output rows, and the weight is staged
    // by the whole group.
    encoder.dispatch_threadgroups(Q4_TILED_KERNEL, shape.dispatch_groups(), 1, Q4_TILED_LANES)?;
    Ok(())
}

// ---------------------------------------------------------------------------
// The gated delta recurrence
// ---------------------------------------------------------------------------

/// The kernel that runs one gated delta recurrence.
pub const GDN_STEP_KERNEL: &str = "gdn_step";

/// Deferred-commit causal depthwise convolution with SiLU for speculative verification.
pub const CONV1D_SILU_DEFERRED_KERNEL: &str = "conv1d_silu_deferred";

/// Deferred-commit gated delta recurrence for speculative verification.
pub const GDN_STEP_DEFERRED_KERNEL: &str = "gdn_step_deferred";

/// Device-side float32 copy inside the gated-delta family.
pub const GDN_COPY_F32_KERNEL: &str = "gdn_copy_f32";

/// Row-major last-dimension concatenation of two `[rows, width]` float32
/// tensors into `[rows, 2 * width]`.
pub const CONCAT2_F32_KERNEL: &str = "concat2_f32";

/// In-place FP32 Clamped Squared ReLU `(clamp_scale * tanh(max(x, 0) / clamp_scale))^2`.
pub const CLAMPED_SQUARED_RELU_F32_KERNEL: &str = "clamped_squared_relu_f32";

/// The lanes one state row is folded by.
///
/// The row is walked in a strided pattern, so this constant is the stride and
/// the simdgroup width at once. The host and the kernel carry the same number,
/// so the two cannot drift apart without this constant moving in both.
pub const GDN_LANES: usize = SIMDGROUP_WIDTH;

/// The most state elements one lane holds in registers across a multi-token
/// walk.
///
/// `GDN_STATE_REG_LIMIT * GDN_LANES` is the widest state row the register
/// path of [`GDN_STEP_KERNEL`] serves. The host and the kernel carry the same
/// number, so the two cannot drift apart without this constant moving in both.
pub const GDN_STATE_REG_LIMIT: usize = 8;

/// The state width the four-row register schedule serves.
///
/// A lane of the four-row schedule names its row's four elements one at a
/// time, so the schedule has no local array and nothing for Metal to keep in
/// thread-local memory. The host and the kernel carry the same number.
pub const GDN_MULTIROW_STATE_WIDTH: usize = 128;

/// The state rows one simdgroup owns in the four-row register schedule.
pub const GDN_MULTIROW_ROWS_PER_SIMDGROUP: usize = 4;

/// The simdgroups one four-row schedule threadgroup holds.
pub const GDN_MULTIROW_SIMDGROUPS: usize = 4;

/// The state rows one four-row schedule threadgroup owns.
pub const GDN_MULTIROW_ROWS_PER_GROUP: usize =
    GDN_MULTIROW_ROWS_PER_SIMDGROUP * GDN_MULTIROW_SIMDGROUPS;

/// The threads one four-row schedule threadgroup holds.
pub const GDN_MULTIROW_LANES: usize = GDN_MULTIROW_SIMDGROUPS * GDN_LANES;

/// High-bit flag packed into the Metal `key_heads` `uint` parameter slot to select
/// tiled KV head broadcast (`kh = vh % key_heads`) over grouped (`kh = vh / key_repeat`).
pub(crate) const GDN_TILED_KV_FLAG: u32 = 0x8000_0000;

/// Validate that a GDN `key_heads` count fits in the unflagged `31`-bit range (`1..2^31`).
pub(crate) fn validate_gdn_key_heads(key_heads: usize) -> Result<(), GpuError> {
    if key_heads == 0 || key_heads >= GDN_TILED_KV_FLAG as usize {
        return Err(GpuError::Encode(format!(
            "gdn key_heads ({key_heads}) must be in 1..{}",
            GDN_TILED_KV_FLAG
        )));
    }
    Ok(())
}

/// Pack validated `key_heads` and `tiled_kv_heads` into the Metal constant-buffer `u32`.
pub(crate) const fn encode_gdn_key_heads(key_heads: usize, tiled_kv_heads: bool) -> u32 {
    (key_heads as u32) | if tiled_kv_heads { GDN_TILED_KV_FLAG } else { 0 }
}

/// The shape of one gated delta recurrence.
///
/// The recurrence is over one layer's state: `value_heads` value heads, each
/// with `value_dim` rows, and each row `state_width` wide.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GdnStepShape {
    /// How many tokens the recurrence advances.
    pub tokens: usize,
    /// How many value heads the layer has.
    pub value_heads: usize,
    /// How many rows each value head has.
    pub value_dim: usize,
    /// How wide one state row is.
    pub state_width: usize,
    /// How many key heads the layer has.
    pub key_heads: usize,
    /// How wide the key block of one convolution row is.
    pub key_total: usize,
    /// When `true`, value head `vh` pairs with tiled key head `vh % key_heads`
    /// (`[key_repeat, key_heads, dv]`); when `false` (default), grouped layout
    /// `vh / (value_heads / key_heads)` (`[key_heads, key_repeat, dv]`).
    pub tiled_kv_heads: bool,
}

impl GdnStepShape {
    /// Check the shape.
    ///
    /// The value heads must be a whole number of key heads, because a value
    /// head shares its key head with `value_heads / key_heads` of its
    /// neighbours and a whole number is what makes the sharing exact.
    ///
    /// # Errors
    ///
    /// Returns [`GpuError::Encode`] when a dimension is zero or when the value
    /// heads are not a whole number of key heads.
    pub fn new(
        tokens: usize,
        value_heads: usize,
        value_dim: usize,
        state_width: usize,
        key_heads: usize,
        key_total: usize,
    ) -> Result<Self, GpuError> {
        if tokens == 0
            || value_heads == 0
            || value_dim == 0
            || state_width == 0
            || key_heads == 0
            || key_total == 0
        {
            return Err(GpuError::Encode(
                "a gated delta recurrence needs every dimension to be non-zero".to_owned(),
            ));
        }
        validate_gdn_key_heads(key_heads)?;
        if !value_heads.is_multiple_of(key_heads) {
            return Err(GpuError::Encode(format!(
                "a gated delta recurrence needs the value heads ({value_heads}) to be a whole \
                 number of key heads ({key_heads})"
            )));
        }
        Ok(Self {
            tokens,
            value_heads,
            value_dim,
            state_width,
            key_heads,
            key_total,
            tiled_kv_heads: false,
        })
    }

    /// Select tiled (`vh % key_heads`) vs grouped (`vh / key_repeat`) KV head broadcast.
    pub const fn with_tiled_kv_heads(mut self, tiled_kv_heads: bool) -> Self {
        self.tiled_kv_heads = tiled_kv_heads;
        self
    }

    /// How many state rows the layer holds.
    pub fn rows(&self) -> usize {
        self.value_heads * self.value_dim
    }

    /// How many floats the recurrent state holds.
    pub fn state_elements(&self) -> usize {
        self.rows() * self.state_width
    }

    /// The `cfg` argument the kernel takes.
    pub fn config(&self) -> [u32; 4] {
        [
            self.tokens as u32,
            self.value_heads as u32,
            self.state_width as u32,
            self.value_dim as u32,
        ]
    }

    /// The `cfg2` argument the kernel takes.
    pub fn config2(&self) -> [u32; 4] {
        [
            encode_gdn_key_heads(self.key_heads, self.tiled_kv_heads),
            self.state_width as u32,
            self.value_dim as u32,
            self.key_total as u32,
        ]
    }

    /// Whether the four-row register schedule serves this shape.
    ///
    /// The schedule is a multi-token walk whose lane can name every element
    /// of its row: a state width of [`GDN_MULTIROW_STATE_WIDTH`] and a value
    /// width that is a whole number of rows a threadgroup owns. A decode and
    /// any other shape keep the one-simdgroup dispatch, whose kernel path is
    /// the one this crate shipped first.
    pub fn multirow_serves(&self) -> bool {
        self.tokens > 1
            && self.state_width == GDN_MULTIROW_STATE_WIDTH
            && self.value_dim.is_multiple_of(GDN_MULTIROW_ROWS_PER_GROUP)
    }

    /// The dispatch the shape takes, as (groups x, groups y, threads).
    ///
    /// The four-row schedule's grid is one threadgroup per (value head,
    /// sixteen rows); every other shape keeps one threadgroup per row, one
    /// simdgroup wide.
    pub fn dispatch_groups(&self) -> (usize, usize, usize) {
        if self.multirow_serves() {
            (
                self.value_heads,
                self.value_dim / GDN_MULTIROW_ROWS_PER_GROUP,
                GDN_MULTIROW_LANES,
            )
        } else {
            (self.rows(), 1, GDN_LANES)
        }
    }
}

/// Bind and dispatch the gated delta recurrence.
///
/// One threadgroup owns one state row, and a threadgroup is one simdgroup
/// wide, so a row is folded by [`GDN_LANES`] lanes. A multi-token walk over a
/// state width the lanes can name one element at a time takes the four-row
/// schedule instead: four simdgroups a threadgroup, four rows a simdgroup,
/// and the same arithmetic either way.
pub fn encode_gdn_step(
    encoder: &Encoder<'_>,
    shape: GdnStepShape,
    conv: &Buffer,
    g: &Buffer,
    beta: &Buffer,
    state: &Buffer,
    out: &Buffer,
) -> Result<(), GpuError> {
    validate_gdn_key_heads(shape.key_heads)?;
    encoder.bind(0, conv);
    encoder.bind(1, g);
    encoder.bind(2, beta);
    encoder.bind(3, state);
    encoder.bind(4, out);
    encoder.set_u32x4(5, shape.config());
    encoder.set_u32x4(6, shape.config2());
    let (groups_x, groups_y, threads) = shape.dispatch_groups();
    encoder.dispatch_threadgroups(GDN_STEP_KERNEL, groups_x, groups_y, threads)?;
    Ok(())
}

/// Bind and dispatch `conv1d_silu_deferred` at explicit byte offsets.
///
/// Advances `state` (`[3, channels]`) across `pending_tokens` rows of
/// `pending_qkv` once when `pending_tokens > 0`, then evaluates `tokens`
/// candidate rows from `qkv` into `out` in registers without overwriting
/// `state`. When `tokens == 0`, performs a commit-only flush.
#[allow(clippy::too_many_arguments)]
pub fn encode_conv1d_silu_deferred(
    encoder: &Encoder<'_>,
    pending_tokens: usize,
    tokens: usize,
    channels: usize,
    pending_qkv: &Buffer,
    qkv: &Buffer,
    weight: &Buffer,
    out: &Buffer,
    state: &Buffer,
) -> Result<(), GpuError> {
    if channels == 0 || (pending_tokens == 0 && tokens == 0) {
        return Ok(());
    }
    encoder.bind(0, pending_qkv);
    encoder.bind(1, qkv);
    encoder.bind(2, weight);
    encoder.bind(3, out);
    encoder.bind(4, state);
    encoder.set_u32x3(5, [pending_tokens as u32, tokens as u32, channels as u32]);
    encoder.dispatch(CONV1D_SILU_DEFERRED_KERNEL, channels, 1, 1)
}

/// Shape of one deferred-commit gated delta recurrence (`gdn_step_deferred`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GdnDeferredShape {
    /// Surviving rows from the previous round to fold and commit first.
    pub pending_tokens: usize,
    /// Candidate rows to evaluate in registers without overwriting state.
    pub tokens: usize,
    /// Value head count.
    pub value_heads: usize,
    /// Value head dimension.
    pub value_dim: usize,
    /// Key head dimension (`state_width`).
    pub state_width: usize,
    /// Key head count.
    pub key_heads: usize,
    /// Total key width (`key_heads * state_width`).
    pub key_total: usize,
    /// When `true`, value head `vh` pairs with tiled key head `vh % key_heads`;
    /// when `false` (default), grouped layout `vh / (value_heads / key_heads)`.
    pub tiled_kv_heads: bool,
}

impl GdnDeferredShape {
    /// Validate a deferred GDN recurrence shape.
    pub fn new(
        pending_tokens: usize,
        tokens: usize,
        value_heads: usize,
        value_dim: usize,
        state_width: usize,
        key_heads: usize,
        key_total: usize,
    ) -> Result<Self, GpuError> {
        if value_heads == 0
            || value_dim == 0
            || state_width == 0
            || key_heads == 0
            || key_total == 0
        {
            return Err(GpuError::Encode(
                "a deferred gated delta recurrence needs every head dimension to be non-zero"
                    .to_owned(),
            ));
        }
        validate_gdn_key_heads(key_heads)?;
        if pending_tokens == 0 && tokens == 0 {
            return Err(GpuError::Encode(
                "a deferred gated delta recurrence needs pending_tokens or tokens to be non-zero"
                    .to_owned(),
            ));
        }
        if !value_heads.is_multiple_of(key_heads) {
            return Err(GpuError::Encode(format!(
                "a deferred gated delta recurrence needs value_heads ({value_heads}) to be a \
                 multiple of key_heads ({key_heads})"
            )));
        }
        if state_width > GDN_STATE_REG_LIMIT * GDN_LANES {
            return Err(GpuError::Encode(format!(
                "a deferred gated delta recurrence needs state_width ({state_width}) <= {}",
                GDN_STATE_REG_LIMIT * GDN_LANES
            )));
        }
        Ok(Self {
            pending_tokens,
            tokens,
            value_heads,
            value_dim,
            state_width,
            key_heads,
            key_total,
            tiled_kv_heads: false,
        })
    }

    /// Select tiled (`vh % key_heads`) vs grouped (`vh / key_repeat`) KV head broadcast.
    pub const fn with_tiled_kv_heads(mut self, tiled_kv_heads: bool) -> Self {
        self.tiled_kv_heads = tiled_kv_heads;
        self
    }

    /// State rows per layer (`value_heads * value_dim`).
    pub fn rows(&self) -> usize {
        self.value_heads * self.value_dim
    }

    /// `cfg` slot: `(tokens, value_heads, state_width, value_dim)`.
    pub fn config(&self) -> [u32; 4] {
        [
            self.tokens as u32,
            self.value_heads as u32,
            self.state_width as u32,
            self.value_dim as u32,
        ]
    }

    /// `cfg2` slot: `(key_heads, pending_tokens, value_dim, key_total)`.
    pub fn config2(&self) -> [u32; 4] {
        [
            encode_gdn_key_heads(self.key_heads, self.tiled_kv_heads),
            self.pending_tokens as u32,
            self.value_dim as u32,
            self.key_total as u32,
        ]
    }

    /// Whether the named-register four-row schedule serves this shape.
    ///
    /// Serves every `state_width == 128 && value_dim % 16 == 0` call (including
    /// `tokens == 0` commit-only flush and `tokens == 1`), keeping all state
    /// elements in named registers with zero thread-local array spill.
    pub fn multirow_serves(&self) -> bool {
        self.state_width == GDN_MULTIROW_STATE_WIDTH
            && self.value_dim.is_multiple_of(GDN_MULTIROW_ROWS_PER_GROUP)
    }

    /// Threadgroup dispatch geometry `(groups_x, groups_y, threads)`.
    pub fn dispatch_groups(&self) -> (usize, usize, usize) {
        if self.multirow_serves() {
            (
                self.value_heads,
                self.value_dim / GDN_MULTIROW_ROWS_PER_GROUP,
                GDN_MULTIROW_LANES,
            )
        } else {
            (self.rows(), 1, GDN_LANES)
        }
    }
}

/// Bind and dispatch `gdn_step_deferred`.
#[allow(clippy::too_many_arguments)]
pub fn encode_gdn_step_deferred(
    encoder: &Encoder<'_>,
    shape: GdnDeferredShape,
    pending_conv: &Buffer,
    pending_g: &Buffer,
    pending_beta: &Buffer,
    conv: &Buffer,
    g: &Buffer,
    beta: &Buffer,
    state: &Buffer,
    out: &Buffer,
) -> Result<(), GpuError> {
    validate_gdn_key_heads(shape.key_heads)?;
    encoder.bind(0, pending_conv);
    encoder.bind(1, pending_g);
    encoder.bind(2, pending_beta);
    encoder.bind(3, conv);
    encoder.bind(4, g);
    encoder.bind(5, beta);
    encoder.bind(6, state);
    encoder.bind(7, out);
    encoder.set_u32x4(8, shape.config());
    encoder.set_u32x4(9, shape.config2());
    let (groups_x, groups_y, threads) = shape.dispatch_groups();
    encoder.dispatch_threadgroups(GDN_STEP_DEFERRED_KERNEL, groups_x, groups_y, threads)
}

/// Copy `count` float32 values from `src` to `dst` inside the gated-delta
/// kernel family on an open compute encoder.
pub fn encode_gdn_copy_f32(
    encoder: &Encoder<'_>,
    src: &Buffer,
    dst: &Buffer,
    count: usize,
) -> Result<(), GpuError> {
    encode_gdn_copy_f32_at(encoder, src, 0, dst, count)
}

/// Concatenate two row-major `[rows, width]` float32 tensors into
/// `[rows, 2 * width]` (`[a | b]` per row) on an open compute encoder.
pub fn encode_concat2_f32(
    encoder: &Encoder<'_>,
    rows: usize,
    width: usize,
    a: &Buffer,
    b: &Buffer,
    out: &Buffer,
) -> Result<(), GpuError> {
    if rows == 0 || width == 0 {
        return Ok(());
    }
    let half_bytes = rows
        .checked_mul(width)
        .and_then(|n| n.checked_mul(size_of::<f32>()))
        .ok_or_else(|| GpuError::Encode("concat2_f32 size overflow".into()))?;
    let out_bytes = half_bytes
        .checked_mul(2)
        .ok_or_else(|| GpuError::Encode("concat2_f32 output size overflow".into()))?;
    if a.len() < half_bytes || b.len() < half_bytes || out.len() < out_bytes {
        return Err(GpuError::Encode(format!(
            "concat2_f32 buffer too small (need a/b >= {half_bytes} B, out >= {out_bytes} B)"
        )));
    }
    encoder.bind(0, a);
    encoder.bind(1, b);
    encoder.bind(2, out);
    encoder.set_u32x2(3, [rows as u32, width as u32]);
    encoder.dispatch(CONCAT2_F32_KERNEL, rows * width, 1, 1)
}

metal_params! {
    /// Mirrors `struct ClampedSquaredReluParams` in `crates/metal/kernels/nn_core.metal`.
    struct ClampedSquaredReluParams {
        len: u32,
        clamp_scale: f32,
        pad0: u32,
        pad1: u32,
    }
}

/// Apply in-place FP32 Clamped Squared ReLU `(clamp_scale * tanh(max(x, 0) / clamp_scale))^2`
/// to `len` contiguous float32 elements of `data` on an open compute encoder.
pub fn encode_clamped_squared_relu_f32(
    encoder: &Encoder<'_>,
    data: &Buffer,
    len: usize,
    clamp_scale: f32,
) -> Result<(), GpuError> {
    if len == 0 {
        return Ok(());
    }
    if !clamp_scale.is_finite() || clamp_scale <= 0.0 {
        return Err(GpuError::Encode(format!(
            "clamped_squared_relu_f32 requires finite positive clamp_scale, got {clamp_scale}"
        )));
    }
    let len_u32 = u32::try_from(len)
        .map_err(|_| GpuError::Encode(format!("clamped_squared_relu_f32 len overflow: {len}")))?;
    let need_bytes = len
        .checked_mul(size_of::<f32>())
        .ok_or_else(|| GpuError::Encode("clamped_squared_relu_f32 byte size overflow".into()))?;
    if data.len() < need_bytes {
        return Err(GpuError::Encode(format!(
            "clamped_squared_relu_f32 buffer too small: need {need_bytes} B, have {} B",
            data.len()
        )));
    }
    let params = ClampedSquaredReluParams {
        len: len_u32,
        clamp_scale,
        pad0: 0,
        pad1: 0,
    };
    encoder.bind(0, data);
    encoder.set_bytes(1, params.as_bytes());
    encoder.dispatch(CLAMPED_SQUARED_RELU_F32_KERNEL, len, 1, 1)
}

/// Device-side float4 vector copy from `src` at `src_byte_offset` into `dst`.
pub fn encode_gdn_copy_f32_at(
    encoder: &Encoder<'_>,
    src: &Buffer,
    src_byte_offset: usize,
    dst: &Buffer,
    count: usize,
) -> Result<(), GpuError> {
    encode_gdn_copy_f32_offsets(encoder, src, src_byte_offset, dst, 0, count)
}

/// Device-side float4 vector copy from `src` at `src_byte_offset` into `dst` at
/// `dst_byte_offset`. Both byte offsets must be 16-byte aligned.
pub fn encode_gdn_copy_f32_offsets(
    encoder: &Encoder<'_>,
    src: &Buffer,
    src_byte_offset: usize,
    dst: &Buffer,
    dst_byte_offset: usize,
    count: usize,
) -> Result<(), GpuError> {
    if count == 0 {
        return Ok(());
    }
    if !src_byte_offset.is_multiple_of(16) {
        return Err(GpuError::Encode(format!(
            "gdn_copy_f32 src_byte_offset ({src_byte_offset}) must be 16-byte aligned"
        )));
    }
    if !dst_byte_offset.is_multiple_of(16) {
        return Err(GpuError::Encode(format!(
            "gdn_copy_f32 dst_byte_offset ({dst_byte_offset}) must be 16-byte aligned"
        )));
    }
    let bytes = count
        .checked_mul(4)
        .ok_or_else(|| GpuError::Encode("gdn_copy_f32 byte count overflow".to_owned()))?;
    let src_end = src_byte_offset.checked_add(bytes).ok_or_else(|| {
        GpuError::Encode("gdn_copy_f32 src_byte_offset + bytes overflow".to_owned())
    })?;
    let dst_end = dst_byte_offset.checked_add(bytes).ok_or_else(|| {
        GpuError::Encode("gdn_copy_f32 dst_byte_offset + bytes overflow".to_owned())
    })?;
    if src_end > src.len() {
        return Err(GpuError::RangeOutOfBounds {
            offset: src_byte_offset,
            len: bytes,
            available: src.len(),
        });
    }
    if dst_end > dst.len() {
        return Err(GpuError::RangeOutOfBounds {
            offset: dst_byte_offset,
            len: bytes,
            available: dst.len(),
        });
    }
    encoder.bind_at(0, src, src_byte_offset);
    encoder.bind_at(1, dst, dst_byte_offset);
    encoder.set_u32(2, count as u32);
    encoder.dispatch(GDN_COPY_F32_KERNEL, count.div_ceil(4), 1, 1)
}

/// Device-side bit-exact IEEE RNE `f32 -> bf16` copy for GDN state checkpoints (`nn_gdn.metal`).
pub const GDN_COPY_F32_TO_BF16_KERNEL: &str = "gdn_copy_f32_to_bf16";

/// Encode a bit-exact `f32 -> bf16` device copy of `count` floats from `src` into `dst`.
pub fn encode_gdn_copy_f32_to_bf16(
    encoder: &Encoder<'_>,
    src: &Buffer,
    dst: &Buffer,
    count: usize,
) -> Result<(), GpuError> {
    if count == 0 {
        return Ok(());
    }
    let src_bytes = count
        .checked_mul(4)
        .ok_or_else(|| GpuError::Encode("gdn_copy_f32_to_bf16 src overflow".to_owned()))?;
    let dst_bytes = count
        .checked_mul(2)
        .ok_or_else(|| GpuError::Encode("gdn_copy_f32_to_bf16 dst overflow".to_owned()))?;
    if src_bytes > src.len() {
        return Err(GpuError::RangeOutOfBounds {
            offset: 0,
            len: src_bytes,
            available: src.len(),
        });
    }
    if dst_bytes > dst.len() {
        return Err(GpuError::RangeOutOfBounds {
            offset: 0,
            len: dst_bytes,
            available: dst.len(),
        });
    }
    encoder.bind(0, src);
    encoder.bind(1, dst);
    encoder.set_u32(2, count as u32);
    encoder.dispatch(GDN_COPY_F32_TO_BF16_KERNEL, count.div_ceil(4), 1, 1)
}

/// Deferred-commit tree causal depthwise convolution with SiLU (`nn_gdn.metal`).
pub const CONV1D_SILU_TREE_DEFERRED_KERNEL: &str = "conv1d_silu_tree_deferred";

/// Deferred-commit tree gated-delta recurrence (`nn_gdn.metal`, `W <= 8`, 8 KiB TG SRAM).
pub const GDN_STEP_TREE_DEFERRED_KERNEL: &str = "gdn_step_tree_deferred";

/// Deferred-commit wide tree gated-delta recurrence (`nn_gdn.metal`, `W <= 16`, 16 KiB TG SRAM).
pub const GDN_STEP_TREE_DEFERRED_W16_KERNEL: &str = "gdn_step_tree_deferred_w16";

/// Fused 1-dispatch compaction of all four deferred GDN pending buffers (`nn_gdn.metal`).
pub const GDN_COMPACT_TREE_PENDING_KERNEL: &str = "gdn_compact_tree_pending";

/// Coalesced float4 row gather / compaction inside the GDN family (`nn_gdn.metal`).
pub const GDN_GATHER_ROWS_F32_KERNEL: &str = "gdn_gather_rows_f32";

/// All four tree kernels in `nn_gdn.metal`.
pub const GDN_TREE_KERNELS: &[&str] = &[
    CONV1D_SILU_TREE_DEFERRED_KERNEL,
    GDN_STEP_TREE_DEFERRED_KERNEL,
    GDN_STEP_TREE_DEFERRED_W16_KERNEL,
    GDN_COMPACT_TREE_PENDING_KERNEL,
    GDN_GATHER_ROWS_F32_KERNEL,
];

/// Maximum tree verify width supported by `gdn_step_tree_deferred`.
pub const GDN_TREE_MAX_WIDTH: usize = 16;

/// Simdgroups per threadgroup (`NR = 2` value rows) in `gdn_step_tree_deferred`.
pub const GDN_TREE_MULTIROW_SIMDGROUPS: usize = 2;

/// Threads per threadgroup in `gdn_step_tree_deferred`'s 2-row schedule (`64`).
pub const GDN_TREE_MULTIROW_LANES: usize = GDN_TREE_MULTIROW_SIMDGROUPS * GDN_LANES;

/// Bind and dispatch `conv1d_silu_tree_deferred`.
///
/// Advances `state` (`[3, channels]`) across `pending_tokens` sequential rows
/// of `pending_qkv` once when `pending_tokens > 0`, then evaluates `tokens`
/// tree rows into `out` using `[tokens, 4]` gather indices `conv_idx` without
/// overwriting `state`.
#[allow(clippy::too_many_arguments)]
pub fn encode_conv1d_silu_tree_deferred(
    encoder: &Encoder<'_>,
    pending_tokens: usize,
    tokens: usize,
    channels: usize,
    pending_qkv: &Buffer,
    qkv: &Buffer,
    weight: &Buffer,
    conv_idx: &Buffer,
    out: &Buffer,
    state: &Buffer,
) -> Result<(), GpuError> {
    if channels == 0 || (pending_tokens == 0 && tokens == 0) {
        return Ok(());
    }
    if tokens > 0 && conv_idx.len() < tokens * 4 * 4 {
        return Err(GpuError::Encode(format!(
            "conv1d_silu_tree_deferred conv_idx buffer too small: need {} bytes, got {}",
            tokens * 4 * 4,
            conv_idx.len()
        )));
    }
    encoder.bind(0, pending_qkv);
    encoder.bind(1, qkv);
    encoder.bind(2, weight);
    encoder.bind(3, conv_idx);
    encoder.bind(4, out);
    encoder.bind(5, state);
    encoder.set_u32x3(6, [pending_tokens as u32, tokens as u32, channels as u32]);
    encoder.dispatch(CONV1D_SILU_TREE_DEFERRED_KERNEL, channels, 1, 1)
}

/// Shape of one deferred-commit tree gated-delta recurrence (`gdn_step_tree_deferred`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GdnTreeDeferredShape {
    /// Surviving sequential rows from the previous round to fold and commit first.
    pub pending_tokens: usize,
    /// Tree nodes to evaluate (`<= GDN_TREE_MAX_WIDTH`) without overwriting base state.
    pub tokens: usize,
    /// Value head count.
    pub value_heads: usize,
    /// Value head dimension.
    pub value_dim: usize,
    /// Key head dimension (`state_width`).
    pub state_width: usize,
    /// Key head count.
    pub key_heads: usize,
    /// Total key width (`key_heads * state_width`).
    pub key_total: usize,
    /// When `true`, value head `vh` pairs with tiled key head `vh % key_heads`;
    /// when `false` (default), grouped layout `vh / (value_heads / key_heads)`.
    pub tiled_kv_heads: bool,
}

impl GdnTreeDeferredShape {
    /// Validate a deferred tree GDN recurrence shape.
    pub fn new(
        pending_tokens: usize,
        tokens: usize,
        value_heads: usize,
        value_dim: usize,
        state_width: usize,
        key_heads: usize,
        key_total: usize,
    ) -> Result<Self, GpuError> {
        if tokens > GDN_TREE_MAX_WIDTH {
            return Err(GpuError::Encode(format!(
                "gdn_step_tree_deferred tokens ({tokens}) exceeds max width {GDN_TREE_MAX_WIDTH}"
            )));
        }
        let inner = GdnDeferredShape::new(
            pending_tokens,
            tokens,
            value_heads,
            value_dim,
            state_width,
            key_heads,
            key_total,
        )?;
        Ok(Self {
            pending_tokens: inner.pending_tokens,
            tokens: inner.tokens,
            value_heads: inner.value_heads,
            value_dim: inner.value_dim,
            state_width: inner.state_width,
            key_heads: inner.key_heads,
            key_total: inner.key_total,
            tiled_kv_heads: false,
        })
    }

    /// Select tiled (`vh % key_heads`) vs grouped (`vh / key_repeat`) KV head broadcast.
    pub const fn with_tiled_kv_heads(mut self, tiled_kv_heads: bool) -> Self {
        self.tiled_kv_heads = tiled_kv_heads;
        self
    }

    /// State rows per layer (`value_heads * value_dim`).
    pub fn rows(&self) -> usize {
        self.value_heads * self.value_dim
    }

    /// `cfg` slot: `(tokens, value_heads, state_width, value_dim)`.
    pub fn config(&self) -> [u32; 4] {
        [
            self.tokens as u32,
            self.value_heads as u32,
            self.state_width as u32,
            self.value_dim as u32,
        ]
    }

    /// `cfg2` slot: `(key_heads, pending_tokens, value_dim, key_total)`.
    pub fn config2(&self) -> [u32; 4] {
        [
            encode_gdn_key_heads(self.key_heads, self.tiled_kv_heads),
            self.pending_tokens as u32,
            self.value_dim as u32,
            self.key_total as u32,
        ]
    }

    /// Whether the 2-row-per-threadgroup (`NR = 2`, 8 KiB TG SRAM) fast path serves this shape.
    pub fn multirow_serves(&self) -> bool {
        self.state_width == GDN_MULTIROW_STATE_WIDTH
            && self.value_dim.is_multiple_of(GDN_TREE_MULTIROW_SIMDGROUPS)
    }

    /// Threadgroup dispatch geometry `(groups_x, groups_y, threads)`.
    pub fn dispatch_groups(&self) -> (usize, usize, usize) {
        if self.multirow_serves() {
            (
                self.value_heads,
                self.value_dim / GDN_TREE_MULTIROW_SIMDGROUPS,
                GDN_TREE_MULTIROW_LANES,
            )
        } else {
            (self.rows(), 1, GDN_LANES)
        }
    }
}

/// Bind and dispatch `gdn_step_tree_deferred`.
#[allow(clippy::too_many_arguments)]
pub fn encode_gdn_step_tree_deferred(
    encoder: &Encoder<'_>,
    shape: GdnTreeDeferredShape,
    pending_conv: &Buffer,
    pending_g: &Buffer,
    pending_beta: &Buffer,
    conv: &Buffer,
    g: &Buffer,
    beta: &Buffer,
    parent: &Buffer,
    state: &Buffer,
    out: &Buffer,
) -> Result<(), GpuError> {
    validate_gdn_key_heads(shape.key_heads)?;
    if shape.tokens > 0 && parent.len() < shape.tokens * 4 {
        return Err(GpuError::Encode(format!(
            "gdn_step_tree_deferred parent buffer too small: need {} bytes, got {}",
            shape.tokens * 4,
            parent.len()
        )));
    }
    encoder.bind(0, pending_conv);
    encoder.bind(1, pending_g);
    encoder.bind(2, pending_beta);
    encoder.bind(3, conv);
    encoder.bind(4, g);
    encoder.bind(5, beta);
    encoder.bind(6, parent);
    encoder.bind(7, state);
    encoder.bind(8, out);
    encoder.set_u32x4(9, shape.config());
    encoder.set_u32x4(10, shape.config2());
    if shape.tokens >= 2
        && shape.state_width == 128
        && shape.value_dim.is_multiple_of(32)
        && encoder.supports_w4a8_mxu()
        && encoder
            .device()
            .max_threads_per_threadgroup(GDN_STEP_TREE_WY_DEFERRED_W16_KERNEL)
            .is_some()
    {
        return encoder.dispatch_threadgroups(
            GDN_STEP_TREE_WY_DEFERRED_W16_KERNEL,
            shape.value_heads,
            shape.value_dim / 32,
            160,
        );
    }
    let kernel = if shape.tokens > 8 {
        GDN_STEP_TREE_DEFERRED_W16_KERNEL
    } else {
        GDN_STEP_TREE_DEFERRED_KERNEL
    };
    let (groups_x, groups_y, threads) = shape.dispatch_groups();
    encoder.dispatch_threadgroups(kernel, groups_x, groups_y, threads)
}

/// Gather/compact `accepted_count` float32 rows of width `stride` selected by
/// `row_indices` (`[accepted_count]` `i32`s) from `src` into `dst`.
///
/// Safe both out-of-place and in-place (`src == dst`) when `row_indices` is
/// strictly increasing and non-negative.
pub fn encode_gdn_gather_rows_f32(
    encoder: &Encoder<'_>,
    src: &Buffer,
    dst: &Buffer,
    row_indices: &Buffer,
    accepted_count: usize,
    stride: usize,
) -> Result<(), GpuError> {
    if accepted_count == 0 || stride == 0 {
        return Ok(());
    }
    if row_indices.len() < accepted_count * 4 {
        return Err(GpuError::Encode(format!(
            "gdn_gather_rows_f32 row_indices too small: need {} bytes, got {}",
            accepted_count * 4,
            row_indices.len()
        )));
    }
    let min_dst = accepted_count
        .checked_mul(stride)
        .and_then(|v| v.checked_mul(4))
        .ok_or_else(|| GpuError::Encode("gdn_gather_rows_f32 byte count overflow".into()))?;
    if dst.len() < min_dst {
        return Err(GpuError::Encode(format!(
            "gdn_gather_rows_f32 dst buffer too small: need {min_dst} bytes, got {}",
            dst.len()
        )));
    }
    encoder.bind(0, src);
    encoder.bind(1, dst);
    encoder.bind(2, row_indices);
    encoder.set_u32x2(3, [accepted_count as u32, stride as u32]);
    encoder.dispatch(GDN_GATHER_ROWS_F32_KERNEL, stride.div_ceil(4), 1, 1)
}

/// Fused 1-dispatch compaction of `(conv_in, conv_out, g, beta)` for one GDN
/// layer across `accepted_count` rows selected by `row_indices` (`i32`).
///
/// Safe both out-of-place and in-place (`src_* == dst_*`) for strictly
/// increasing `row_indices`.
#[allow(clippy::too_many_arguments)]
pub fn encode_gdn_compact_tree_pending(
    encoder: &Encoder<'_>,
    src_conv_in: &Buffer,
    dst_conv_in: &Buffer,
    src_conv_out: &Buffer,
    dst_conv_out: &Buffer,
    src_g: &Buffer,
    dst_g: &Buffer,
    src_beta: &Buffer,
    dst_beta: &Buffer,
    row_indices: &Buffer,
    accepted_count: usize,
    conv_dim: usize,
    v_heads: usize,
) -> Result<(), GpuError> {
    let max_stride = conv_dim.max(v_heads);
    if accepted_count == 0 || max_stride == 0 {
        return Ok(());
    }
    if row_indices.len() < accepted_count * 4 {
        return Err(GpuError::Encode(format!(
            "gdn_compact_tree_pending row_indices too small: need {} bytes, got {}",
            accepted_count * 4,
            row_indices.len()
        )));
    }
    encoder.bind(0, src_conv_in);
    encoder.bind(1, dst_conv_in);
    encoder.bind(2, src_conv_out);
    encoder.bind(3, dst_conv_out);
    encoder.bind(4, src_g);
    encoder.bind(5, dst_g);
    encoder.bind(6, src_beta);
    encoder.bind(7, dst_beta);
    encoder.bind(8, row_indices);
    encoder.set_u32x3(9, [accepted_count as u32, conv_dim as u32, v_heads as u32]);
    encoder.dispatch(
        GDN_COMPACT_TREE_PENDING_KERNEL,
        max_stride.div_ceil(4),
        1,
        1,
    )
}

// ---------------------------------------------------------------------------
// WY-chunked parallel FP32 gated delta recurrence (`gdn_wy_*`)
// ---------------------------------------------------------------------------

/// WY Stage-1 preparation kernel (`C = 32`).
pub const GDN_WY_PREP_C32_KERNEL: &str = "gdn_wy_prep_c32";

/// WY Stage-2 fused scan + readout kernel (`C = 32`, `key_dim = 128`).
pub const GDN_WY_SCAN_C32_KERNEL: &str = "gdn_wy_scan_c32";

/// WY Stage-2 fused scan + readout kernel (`C = 32`, generic `key_dim <= 128`).
pub const GDN_WY_SCAN_C32_GENERIC_KERNEL: &str = "gdn_wy_scan_c32_generic";

/// WY Stage-1 preparation kernel (`C = 64`).
pub const GDN_WY_PREP_C64_KERNEL: &str = "gdn_wy_prep_c64";

/// WY Stage-2 fused scan + readout kernel (`C = 64`, `key_dim = 128`).
pub const GDN_WY_SCAN_C64_KERNEL: &str = "gdn_wy_scan_c64";

/// WY Stage-2 fused scan + readout kernel (`C = 64`, generic `key_dim <= 128`).
pub const GDN_WY_SCAN_C64_GENERIC_KERNEL: &str = "gdn_wy_scan_c64_generic";

/// All WY-chunked FP32 GDN prefill kernels in `nn_gdn.metal`.
pub const GDN_WY_KERNELS: &[&str] = &[
    GDN_WY_PREP_C32_KERNEL,
    GDN_WY_SCAN_C32_KERNEL,
    GDN_WY_SCAN_C32_GENERIC_KERNEL,
    GDN_WY_PREP_C64_KERNEL,
    GDN_WY_SCAN_C64_KERNEL,
    GDN_WY_SCAN_C64_GENERIC_KERNEL,
];

/// 1-pass register-resident FP32 GDN prefill scan (`key_dim == 128`, `value_dim == 128`, `Block = 16`).
pub const GDN_SCAN_PREFILL_F32_D128_KERNEL: &str = "gdn_scan_prefill_f32_d128";

/// Maximum prefill row count where 1-pass register-resident `gdn_scan_prefill_f32_d128`
/// beats WY-chunked `gdn_wy_prep_c32 + gdn_wy_scan_c32` on M5 Max (`2.99x` at `T=76`, `1.45x` at `T=117`).
pub const GDN_SCAN_PREFILL_MAX_ROWS: usize = 255;

/// Dispatch 1-pass register-resident FP32 GDN prefill scan (`key_dim == 128`, `value_dim == 128`),
/// with optional inline mid-block checkpoint write-out at `ckpt_row` (`None` -> `0`).
#[allow(clippy::too_many_arguments)]
pub fn encode_gdn_scan_prefill_f32_d128(
    encoder: &Encoder<'_>,
    shape: GdnStepShape,
    conv: &Buffer,
    g: &Buffer,
    beta: &Buffer,
    state: &Buffer,
    out: &Buffer,
    ckpt_row_and_buf: Option<(usize, &Buffer)>,
) -> Result<(), GpuError> {
    if shape.state_width != 128
        || shape.value_dim != 128
        || shape.key_heads == 0
        || shape.key_heads >= GDN_TILED_KV_FLAG as usize
        || !shape.value_heads.is_multiple_of(shape.key_heads)
    {
        return Err(GpuError::Encode(
            "gdn_scan_prefill_f32_d128 requires key_dim == 128, value_dim == 128, and value_heads % key_heads == 0"
                .to_string(),
        ));
    }
    if shape.tokens == 0 {
        return Ok(());
    }
    let (ckpt_row, ckpt_buf) = match ckpt_row_and_buf {
        Some((r, buf)) => (r, buf),
        None => (0usize, state),
    };
    encoder.bind(0, conv);
    encoder.bind(1, g);
    encoder.bind(2, beta);
    encoder.bind(3, state);
    encoder.bind(4, out);
    encoder.bind(5, ckpt_buf);
    encoder.set_u32x4(
        6,
        [
            shape.tokens as u32,
            shape.value_heads as u32,
            encode_gdn_key_heads(shape.key_heads, shape.tiled_kv_heads),
            ckpt_row as u32,
        ],
    );
    let groups_per_head = 128 / 16;
    encoder.dispatch_threadgroups(
        GDN_SCAN_PREFILL_F32_D128_KERNEL,
        shape.value_heads * groups_per_head,
        1,
        128,
    )
}

/// Minimum prefill sequence length routed to WY-chunked parallel GDN (`32`).
pub const GDN_WY_MIN_ROWS: usize = 32;

/// Threads per threadgroup in `gdn_wy_prep_*` and `gdn_wy_scan_*` (`4` simdgroups).
pub const GDN_WY_THREADS: usize = 128;

/// Value-dimension rows owned per threadgroup in `gdn_wy_scan_*` (`4` simdgroups x `8` cols).
pub const GDN_WY_BV: usize = 32;

/// Supported WY chunk sizes (`32` or `64` tokens per chunk).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GdnWyChunk {
    /// 32-token WY chunks (`13.75 KiB` prep / `1.125 KiB` scan SRAM, `48` float regs).
    C32,
    /// 64-token WY chunks (`26.5 KiB` prep / `1.125 KiB` scan SRAM, `64` float regs).
    C64,
}

impl GdnWyChunk {
    /// Chunk width in tokens (`32` or `64`).
    pub const fn len(self) -> usize {
        match self {
            Self::C32 => 32,
            Self::C64 => 64,
        }
    }

    /// Whether this chunk width is zero (never).
    pub const fn is_empty(self) -> bool {
        false
    }

    /// `(prep_kernel, scan_kernel)` names for this chunk width and `state_width`.
    pub const fn kernels_for(self, state_width: usize) -> (&'static str, &'static str) {
        match (self, state_width == GDN_MULTIROW_STATE_WIDTH) {
            (Self::C32, true) => (GDN_WY_PREP_C32_KERNEL, GDN_WY_SCAN_C32_KERNEL),
            (Self::C32, false) => (GDN_WY_PREP_C32_KERNEL, GDN_WY_SCAN_C32_GENERIC_KERNEL),
            (Self::C64, true) => (GDN_WY_PREP_C64_KERNEL, GDN_WY_SCAN_C64_KERNEL),
            (Self::C64, false) => (GDN_WY_PREP_C64_KERNEL, GDN_WY_SCAN_C64_GENERIC_KERNEL),
        }
    }
}

/// Default WY chunk width selected for `rows` tokens.
pub const fn default_gdn_wy_chunk(rows: usize) -> GdnWyChunk {
    let _ = rows;
    GdnWyChunk::C32
}

impl GdnStepShape {
    /// Whether WY-chunked FP32 GDN prefill serves this shape.
    pub const fn wy_serves(&self) -> bool {
        self.tokens >= GDN_WY_MIN_ROWS
            && self.state_width <= GDN_MULTIROW_STATE_WIDTH
            && self.state_width.is_multiple_of(16)
            && self.value_dim.is_multiple_of(8)
    }
}

fn align_up_256(bytes: usize) -> Option<usize> {
    bytes.checked_add(255).map(|v| v & !255)
}

#[derive(Debug, Clone, Copy)]
struct GdnWyWorkspaceLayout {
    k_off: usize,
    q_off: usize,
    u_off: usize,
    m_off: usize,
    d_off: usize,
    kk_off: usize,
    total: usize,
}

fn gdn_wy_workspace_layout(
    shape: GdnStepShape,
    chunk: GdnWyChunk,
) -> Result<GdnWyWorkspaceLayout, GpuError> {
    let overflow = || GpuError::Encode("gdn_wy workspace byte layout overflow".into());
    let c = chunk.len();
    let num_chunks = shape.tokens.div_ceil(c);
    let padded_tokens = num_chunks.checked_mul(c).ok_or_else(overflow)?;
    let w_bytes = padded_tokens
        .checked_mul(shape.value_heads)
        .and_then(|v| v.checked_mul(shape.state_width))
        .and_then(|v| v.checked_mul(size_of::<f32>()))
        .and_then(align_up_256)
        .ok_or_else(overflow)?;
    let k_bytes = w_bytes;
    let q_bytes = w_bytes;
    let u_bytes = padded_tokens
        .checked_mul(shape.value_heads)
        .and_then(|v| v.checked_mul(shape.value_dim))
        .and_then(|v| v.checked_mul(size_of::<f32>()))
        .and_then(align_up_256)
        .ok_or_else(overflow)?;
    let m_bytes = num_chunks
        .checked_mul(shape.value_heads)
        .and_then(|v| v.checked_mul(c * c))
        .and_then(|v| v.checked_mul(size_of::<f32>()))
        .and_then(align_up_256)
        .ok_or_else(overflow)?;
    let d_bytes = num_chunks
        .checked_mul(shape.value_heads)
        .and_then(|v| v.checked_mul(size_of::<f32>()))
        .and_then(align_up_256)
        .ok_or_else(overflow)?;
    let kk_bytes = if chunk == GdnWyChunk::C64 {
        num_chunks
            .checked_mul(shape.key_heads)
            .and_then(|v| v.checked_mul(c * c))
            .and_then(|v| v.checked_mul(size_of::<f32>()))
            .and_then(align_up_256)
            .ok_or_else(overflow)?
    } else {
        256
    };

    let k_off = w_bytes;
    let q_off = k_off.checked_add(k_bytes).ok_or_else(overflow)?;
    let u_off = q_off.checked_add(q_bytes).ok_or_else(overflow)?;
    let m_off = u_off.checked_add(u_bytes).ok_or_else(overflow)?;
    let d_off = m_off.checked_add(m_bytes).ok_or_else(overflow)?;
    let kk_off = d_off.checked_add(d_bytes).ok_or_else(overflow)?;
    let total = kk_off.checked_add(kk_bytes).ok_or_else(overflow)?;
    Ok(GdnWyWorkspaceLayout {
        k_off,
        q_off,
        u_off,
        m_off,
        d_off,
        kk_off,
        total,
    })
}

/// Minimum scratch workspace byte capacity covering both `C = 32` and `C = 64`
/// WY-chunked FP32 GDN dispatches up to `max_tokens`.
pub fn gdn_wy_workspace_bytes(
    max_tokens: usize,
    value_heads: usize,
    value_dim: usize,
    state_width: usize,
    key_heads: usize,
    key_total: usize,
) -> Result<usize, GpuError> {
    if max_tokens == 0 {
        return Ok(0);
    }
    let shape = GdnStepShape::new(
        max_tokens,
        value_heads,
        value_dim,
        state_width,
        key_heads,
        key_total,
    )?;
    let bytes32 = gdn_wy_workspace_layout(shape, GdnWyChunk::C32)?.total;
    let bytes64 = gdn_wy_workspace_layout(shape, GdnWyChunk::C64)?.total;
    Ok(bytes32.max(bytes64))
}

/// Dispatch exact FP32 WY-chunked parallel GDN prefill with an explicit [`GdnWyChunk`].
#[allow(clippy::too_many_arguments)]
pub fn encode_gdn_wy_prefill_chunk(
    encoder: &Encoder<'_>,
    shape: GdnStepShape,
    chunk: GdnWyChunk,
    conv: &Buffer,
    g: &Buffer,
    beta: &Buffer,
    state: &Buffer,
    out: &Buffer,
    workspace: &Buffer,
) -> Result<(), GpuError> {
    if !shape.state_width.is_multiple_of(16)
        || shape.state_width > GDN_MULTIROW_STATE_WIDTH
        || !shape.value_dim.is_multiple_of(8)
    {
        return Err(GpuError::Encode(format!(
            "gdn_wy_prefill requires state_width in {{16,32,...,128}} and value_dim % 8 == 0, \
             got state_width={} value_dim={}",
            shape.state_width, shape.value_dim
        )));
    }
    let (prep_kernel, scan_kernel) = chunk.kernels_for(shape.state_width);
    for k in [prep_kernel, scan_kernel] {
        if encoder.device().max_threads_per_threadgroup(k).is_none() {
            return Err(GpuError::MissingKernel(k.to_string()));
        }
    }

    let overflow = || GpuError::Encode("gdn_wy buffer byte size overflow".into());
    let conv_stride = shape
        .key_total
        .checked_mul(2)
        .and_then(|v| v.checked_add(shape.rows()))
        .ok_or_else(overflow)?;
    let conv_bytes = shape
        .tokens
        .checked_mul(conv_stride)
        .and_then(|v| v.checked_mul(size_of::<f32>()))
        .ok_or_else(overflow)?;
    let gate_bytes = shape
        .tokens
        .checked_mul(shape.value_heads)
        .and_then(|v| v.checked_mul(size_of::<f32>()))
        .ok_or_else(overflow)?;
    let state_bytes = shape
        .state_elements()
        .checked_mul(size_of::<f32>())
        .ok_or_else(overflow)?;
    let out_bytes = shape
        .tokens
        .checked_mul(shape.rows())
        .and_then(|v| v.checked_mul(size_of::<f32>()))
        .ok_or_else(overflow)?;

    for (label, buf, needed) in [
        ("conv", conv, conv_bytes),
        ("g", g, gate_bytes),
        ("beta", beta, gate_bytes),
        ("state", state, state_bytes),
        ("out", out, out_bytes),
    ] {
        if buf.len() < needed {
            return Err(GpuError::Encode(format!(
                "gdn_wy_prefill {label} buffer too small: need {needed} bytes, got {}",
                buf.len()
            )));
        }
    }

    let ws = gdn_wy_workspace_layout(shape, chunk)?;
    if workspace.len() < ws.total || !workspace.span.start().is_multiple_of(16) {
        return Err(GpuError::Encode(format!(
            "gdn_wy_prefill workspace invalid (len={}, offset={}, needed={})",
            workspace.len(),
            workspace.span.start(),
            ws.total
        )));
    }

    validate_gdn_key_heads(shape.key_heads)?;
    let c = chunk.len();
    let num_chunks = shape.tokens.div_ceil(c);
    let cfg = shape.config();
    let cfg2 = [
        encode_gdn_key_heads(shape.key_heads, shape.tiled_kv_heads),
        num_chunks as u32,
        conv_stride as u32,
        shape.key_total as u32,
    ];

    // Stage 1: GQA-shared parallel WY block solve across `(key_heads, num_chunks)`.
    encoder.bind(0, conv);
    encoder.bind(1, g);
    encoder.bind(2, beta);
    encoder.bind_at(3, workspace, 0);
    encoder.bind_at(4, workspace, ws.k_off);
    encoder.bind_at(5, workspace, ws.q_off);
    encoder.bind_at(6, workspace, ws.u_off);
    encoder.bind_at(7, workspace, ws.m_off);
    encoder.bind_at(8, workspace, ws.d_off);
    encoder.bind_at(9, workspace, ws.kk_off);
    encoder.set_u32x4(10, cfg);
    encoder.set_u32x4(11, cfg2);
    encoder.dispatch_threadgroups(prep_kernel, shape.key_heads, num_chunks, GDN_WY_THREADS)?;

    // Stage 2: Barrier-free named-register scan + readout across `(value_heads, ceil(value_dim / 32))`.
    encoder.bind_at(0, workspace, 0);
    encoder.bind_at(1, workspace, ws.k_off);
    encoder.bind_at(2, workspace, ws.q_off);
    encoder.bind_at(3, workspace, ws.u_off);
    encoder.bind_at(4, workspace, ws.m_off);
    encoder.bind_at(5, workspace, ws.d_off);
    encoder.bind(6, state);
    encoder.bind(7, out);
    encoder.set_u32x4(8, cfg);
    encoder.set_u32x4(9, cfg2);
    encoder.dispatch_threadgroups(
        scan_kernel,
        shape.value_heads,
        shape.value_dim.div_ceil(GDN_WY_BV),
        GDN_WY_THREADS,
    )
}

/// Dispatch exact FP32 WY-chunked parallel GDN prefill using [`default_gdn_wy_chunk`].
#[allow(clippy::too_many_arguments)]
pub fn encode_gdn_wy_prefill(
    encoder: &Encoder<'_>,
    shape: GdnStepShape,
    conv: &Buffer,
    g: &Buffer,
    beta: &Buffer,
    state: &Buffer,
    out: &Buffer,
    workspace: &Buffer,
) -> Result<(), GpuError> {
    encode_gdn_wy_prefill_chunk(
        encoder,
        shape,
        default_gdn_wy_chunk(shape.tokens),
        conv,
        g,
        beta,
        state,
        out,
        workspace,
    )
}

// ---------------------------------------------------------------------------
// The causal attention over the KV cache
// ---------------------------------------------------------------------------

/// The kernel that runs causal attention over the KV cache.
pub const ATTENTION_KERNEL: &str = "attention";

/// The lanes one query head's dimensions are split by.
pub const ATTENTION_LANES: usize = SIMDGROUP_WIDTH;

/// The dims one lane may own.
///
/// The bound is a compile-time ceiling rather than a shape, so the kernel's
/// accumulator is an unrolled register array instead of a private-memory one.
/// A head narrower than the ceiling leaves the surplus lanes idle.
pub const ATTENTION_DIMS_PER_LANE: usize = 16;

/// The kernel that walks a slice of the KV cache.
pub const ATTENTION_SPLIT_KERNEL: &str = "attention_split";

/// The kernel that walks a slice of the KV cache in one pass.
pub const ATTENTION_SPLIT_ONLINE_KERNEL: &str = "attention_split_online";

/// The kernel that merges the slices' partials.
pub const ATTENTION_COMBINE_KERNEL: &str = "attention_combine";

/// The lanes one query head's dimensions are split by, in the split kernels.
pub const ATTENTION_SPLIT_LANES: usize = SIMDGROUP_WIDTH;

/// Maximum threads per threadgroup for `attention_combine` (8 simdgroups).
pub const ATTENTION_COMBINE_MAX_LANES: usize = 8 * SIMDGROUP_WIDTH;

/// The dims one lane owns inside one chunk of the head's dimensions.
///
/// Four is a `float4`, so the lane's read is sixteen bytes wide and the warp's
/// read of a chunk reaches half a kilobyte in one request.
pub const ATTENTION_SPLIT_DIMS_PER_LANE: usize = 4;

/// The dims one chunk of the head's dimensions covers.
///
/// The chunk is the unit the warp's read covers: thirty-two lanes of four
/// dimensions each.
pub const ATTENTION_SPLIT_CHUNK_DIMS: usize = ATTENTION_SPLIT_LANES * ATTENTION_SPLIT_DIMS_PER_LANE;

/// The chunks one head's dimensions may cover.
///
/// The bound is a compile-time ceiling in the kernel, because the kernel's
/// accumulators are an array. The host and the kernel carry the same number,
/// so the two cannot drift apart without this constant moving in both.
pub const ATTENTION_SPLIT_MAX_CHUNKS: usize = 4;

/// The most slices the split attention may cut the visible cache into.
///
/// The bound is a resource bound: the slices' partials are
/// `splits * qheads * head_dim` floats, and the merge reads all of them. The
/// measurement that chose it turned over at sixty-four slices and fell away
/// after that.
pub const ATTENTION_SPLIT_MAX_SLICES: usize = 64;

/// The rows one slice of the visible cache should hold.
///
/// The slice count follows from it: a slice is this many rows, and there are
/// at most [`ATTENTION_SPLIT_MAX_SLICES`] of them.
pub const ATTENTION_SPLIT_ROWS_PER_SLICE: usize = 32;

/// The shape of one causal attention call.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AttentionShape {
    /// How many query rows the call advances.
    pub tokens: usize,
    /// How many query heads the model has.
    pub qheads: usize,
    /// How wide one head is.
    pub head_dim: usize,
    /// How many key-value heads the model has.
    pub kv_heads: usize,
    /// How many cache rows are already filled.
    pub offset: usize,
    /// How many cache rows the cache holds.
    pub capacity: usize,
    /// The score scale.
    pub scale: f32,
}

impl AttentionShape {
    /// Check the shape.
    ///
    /// The head's width has to divide by the lane count, because the lanes
    /// split the head's columns, and the width has to fit in the lanes'
    /// register budget, because the kernel's accumulator is sized by the
    /// ceiling rather than by the shape.
    ///
    /// # Errors
    ///
    /// Returns [`GpuError::Encode`] when the head width does not divide by the
    /// lane count, when it does not fit the register budget, or when the query
    /// heads are not a whole number of key-value heads.
    pub fn new(
        tokens: usize,
        qheads: usize,
        head_dim: usize,
        kv_heads: usize,
        offset: usize,
        capacity: usize,
        scale: f32,
    ) -> Result<Self, GpuError> {
        if tokens == 0 || qheads == 0 || head_dim == 0 || kv_heads == 0 {
            return Err(GpuError::Encode(
                "an attention call needs every dimension to be non-zero".to_owned(),
            ));
        }
        if !head_dim.is_multiple_of(ATTENTION_LANES) {
            return Err(GpuError::Encode(format!(
                "an attention head of {head_dim} columns does not divide by the lane count \
                 {ATTENTION_LANES}"
            )));
        }
        if head_dim / ATTENTION_LANES > ATTENTION_DIMS_PER_LANE {
            return Err(GpuError::Encode(format!(
                "an attention head of {head_dim} columns needs more than the {ATTENTION_DIMS_PER_LANE} \
                 columns a lane may own"
            )));
        }
        if !qheads.is_multiple_of(kv_heads) {
            return Err(GpuError::Encode(format!(
                "an attention call needs the query heads ({qheads}) to be a whole number of \
                 key-value heads ({kv_heads})"
            )));
        }
        Ok(Self {
            tokens,
            qheads,
            head_dim,
            kv_heads,
            offset,
            capacity,
            scale,
        })
    }

    /// The `cfg` argument the kernel takes.
    pub fn config(&self) -> [u32; 4] {
        [
            self.tokens as u32,
            self.qheads as u32,
            self.head_dim as u32,
            self.offset as u32,
        ]
    }

    /// The `cfg2` argument the kernel takes.
    pub fn config2(&self) -> [u32; 2] {
        [self.kv_heads as u32, self.capacity as u32]
    }
}

/// Bind and dispatch the causal attention over the KV cache.
///
/// One threadgroup owns one query head, and a threadgroup is one simdgroup
/// wide, so a head's columns are folded by [`ATTENTION_LANES`] lanes.
pub fn encode_attention(
    encoder: &Encoder<'_>,
    shape: AttentionShape,
    q: &Buffer,
    keys: &Buffer,
    values: &Buffer,
    out: &Buffer,
) -> Result<(), GpuError> {
    encoder.bind(0, q);
    encoder.bind(1, keys);
    encoder.bind(2, values);
    encoder.bind(3, out);
    encoder.set_u32x4(4, shape.config());
    encoder.set_u32x2(5, shape.config2());
    encoder.set_f32(6, shape.scale);
    encoder.dispatch_threadgroups(
        ATTENTION_KERNEL,
        shape.tokens,
        shape.qheads,
        ATTENTION_LANES,
    )?;
    Ok(())
}

// ---------------------------------------------------------------------------
// The GQA prefill attention
// ---------------------------------------------------------------------------

/// The kernel that runs one query row's whole query group over the KV cache.
pub const ATTENTION_GQA_KERNEL: &str = "attention_gqa";

/// The head width the GQA prefill attention stages.
///
/// The kernel stages cache rows into threadgroup memory and indexes the tile
/// by whole rows of this width, so only a head of exactly this width can take
/// the kernel. The model this ships with has heads of this width.
pub const ATTENTION_GQA_HEAD_DIM: usize = 256;

/// Whether one attention shape can take the GQA prefill attention.
///
/// The kernel covers one query row and one key-value head's whole query
/// group per threadgroup, so the shape has to be a GQA shape whose head
/// width is the staged one, and the call has to stay inside the cache. A
/// one-token decode is refused outright: the decode's occupancy comes from
/// the shipped kernels, and this kernel would take it away.
fn attention_gqa_shape_serves(shape: AttentionShape) -> bool {
    shape.tokens > 1
        && shape.head_dim == ATTENTION_GQA_HEAD_DIM
        && shape.qheads > shape.kv_heads
        && shape.qheads.is_multiple_of(shape.kv_heads)
        && shape
            .offset
            .checked_add(shape.tokens)
            .is_some_and(|end| end <= shape.capacity)
}

/// The threads one GQA threadgroup runs with, when the shape admits one.
///
/// One threadgroup is one simdgroup per query head in the group. A group
/// wider than the largest threadgroup has no dispatch shape.
fn attention_gqa_threads(shape: AttentionShape) -> Option<usize> {
    if shape.kv_heads == 0 {
        return None;
    }
    let threads = (shape.qheads / shape.kv_heads).checked_mul(SIMDGROUP_WIDTH)?;
    (threads <= MAX_THREADGROUP).then_some(threads)
}

/// Whether one pipeline's geometry serves the GQA threadgroup.
///
/// The reduction folds each simdgroup and then combines them, so the
/// execution width has to be the simdgroup width, and every query head's
/// simdgroup has to fit inside the pipeline's threadgroup.
fn attention_gqa_pipeline_serves(
    shape: AttentionShape,
    execution_width: usize,
    max_threads: usize,
) -> bool {
    execution_width == SIMDGROUP_WIDTH
        && attention_gqa_threads(shape).is_some_and(|threads| threads <= max_threads)
}

/// Whether a device of `architecture` with `pipeline` serves one shape.
///
/// The architecture gate keeps every other generation on the shipped
/// kernels: the kernel is measured on, and routed for, the Apple8 machines
/// alone. The pipeline is `(execution width, largest threadgroup)`, and its
/// absence is the not-compiled case.
fn attention_gqa_serves(
    architecture: Option<GpuFamily>,
    shape: AttentionShape,
    pipeline: Option<(usize, usize)>,
) -> bool {
    architecture == Some(GpuFamily::Apple8)
        && attention_gqa_shape_serves(shape)
        && pipeline.is_some_and(|(width, max_threads)| {
            attention_gqa_pipeline_serves(shape, width, max_threads)
        })
}

/// Bind and dispatch the GQA prefill attention over the KV cache.
///
/// One threadgroup owns one query row and one key-value head's whole query
/// group, so the grid is (tokens, key-value heads) and a threadgroup is one
/// simdgroup per query head in the group.
///
/// The caller asks [`Device::supports_attention_gqa`] before encoding. This
/// function still refuses a shape the kernel cannot serve and a cache
/// binding the `float4` staging cannot read, so a routing bug fails the
/// dispatch instead of misreading the cache.
pub fn encode_attention_gqa(
    encoder: &Encoder<'_>,
    shape: AttentionShape,
    q: &Buffer,
    keys: &Buffer,
    values: &Buffer,
    out: &Buffer,
) -> Result<(), GpuError> {
    if !attention_gqa_shape_serves(shape) {
        return Err(GpuError::Encode(
            "the GQA prefill attention needs a multi-token GQA call of the staged head width \
             that stays inside the cache"
                .to_owned(),
        ));
    }
    let Some(threads) = attention_gqa_threads(shape) else {
        return Err(GpuError::Encode(
            "the GQA prefill attention needs a query group that fits one threadgroup".to_owned(),
        ));
    };
    if !keys.gpu_address().is_multiple_of(16) || !values.gpu_address().is_multiple_of(16) {
        return Err(GpuError::Encode(
            "the GQA prefill attention stages the cache as float4 vectors, so the key and value \
             bindings have to be sixteen-byte aligned"
                .to_owned(),
        ));
    }
    encoder.bind(0, q);
    encoder.bind(1, keys);
    encoder.bind(2, values);
    encoder.bind(3, out);
    encoder.set_u32x4(4, shape.config());
    encoder.set_u32x2(5, shape.config2());
    encoder.set_f32(6, shape.scale);
    encoder.dispatch_threadgroups(ATTENTION_GQA_KERNEL, shape.tokens, shape.kv_heads, threads)?;
    Ok(())
}

#[cfg(test)]
#[test]
fn attention_gqa_eligibility_refuses_each_gate() {
    let apple8 = Some(GpuFamily::Apple8);
    let served = Some((SIMDGROUP_WIDTH, MAX_THREADGROUP));
    let shape = |tokens, qheads, head_dim, kv_heads, offset, capacity| {
        AttentionShape::new(tokens, qheads, head_dim, kv_heads, offset, capacity, 1.0)
            .expect("the GQA attention fixture")
    };
    // The model's own prefill: four blocks of the shipped head geometry.
    let prefill = shape(512, 24, ATTENTION_GQA_HEAD_DIM, 4, 0, 2048);
    assert!(attention_gqa_serves(apple8, prefill, served));

    // A whole-group shape on one key-value head still fits one threadgroup;
    // one head wider does not and has no dispatch shape.
    assert!(attention_gqa_serves(
        apple8,
        shape(512, 32, ATTENTION_GQA_HEAD_DIM, 1, 0, 2048),
        served
    ));
    assert!(!attention_gqa_serves(
        apple8,
        shape(512, 33, ATTENTION_GQA_HEAD_DIM, 1, 0, 2048),
        served
    ));

    // A decode is never routed here: the single visible token keeps the
    // shipped kernels and their occupancy.
    assert!(!attention_gqa_serves(
        apple8,
        shape(1, 24, ATTENTION_GQA_HEAD_DIM, 4, 2047, 2048),
        served
    ));

    // Every other generation keeps the shipped attention, M5 Max included.
    for architecture in [None, Some(GpuFamily::Apple7), Some(GpuFamily::Apple10)] {
        assert!(!attention_gqa_serves(architecture, prefill, served));
    }

    // A pipeline that did not compile, or whose geometry cannot hold the
    // group's simdgroups or fold them, keeps the shipped attention.
    assert!(!attention_gqa_serves(apple8, prefill, None));
    assert!(!attention_gqa_serves(
        apple8,
        prefill,
        Some((16, MAX_THREADGROUP))
    ));
    assert!(!attention_gqa_serves(
        apple8,
        prefill,
        Some((SIMDGROUP_WIDTH, 191))
    ));

    // The staged head width is the only width the tile serves.
    for head_dim in [64, 128, 512] {
        assert!(!attention_gqa_serves(
            apple8,
            shape(512, 24, head_dim, 4, 0, 2048),
            served
        ));
    }

    // A shared key-value head is the decode's shape, and a ragged group has
    // no whole simdgroup per query head. The constructor refuses the ragged
    // shape outright, so the gate is checked against the struct literal it
    // exists to reject.
    assert!(!attention_gqa_serves(
        apple8,
        shape(512, 4, ATTENTION_GQA_HEAD_DIM, 4, 0, 2048),
        served
    ));
    let ragged = AttentionShape {
        tokens: 512,
        qheads: 25,
        head_dim: ATTENTION_GQA_HEAD_DIM,
        kv_heads: 4,
        offset: 0,
        capacity: 2048,
        scale: 1.0,
    };
    assert!(!attention_gqa_serves(apple8, ragged, served));

    // The staged rows have to stay inside the cache.
    assert!(!attention_gqa_serves(
        apple8,
        shape(512, 24, ATTENTION_GQA_HEAD_DIM, 4, 1600, 2048),
        served
    ));

    // The census counts the kernel's dispatches in the attention family,
    // which is what the routing proof reads.
    assert_eq!(
        KernelFamily::classify(ATTENTION_GQA_KERNEL),
        KernelFamily::Attention
    );
}

/// The vector fold reads the staged row at the scalar fold's positions.
///
/// The kernel's two passes used to read the staged tile one bound-checked
/// float at a time; they now read the lane's own eight columns as two
/// float4 vectors. The tile slots and the output columns the two folds
/// touch must be the same positions in the same per-row order, or the
/// kernel's outputs move. The host model of both enumerations has to
/// agree, and each vector's four scalar fused multiply-adds visit the
/// input's ascending order, which is the order the scalar loop folded in.
#[test]
fn gqa_vector_fold_reads_the_scalar_fold_positions_in_order() {
    // The kernel's own staged geometry: one staged row is
    // `ATTENTION_GQA_HEAD_DIM` floats, the lanes split it evenly, and the
    // staged tile holds whole float4 rows.
    let head_dim = ATTENTION_GQA_HEAD_DIM;
    let lanes = 32usize;
    let row_vectors = head_dim / 4;
    assert_eq!(head_dim % lanes, 0, "the staged width splits by the lanes");

    // One row's fold, as the scalar loop enumerated it: lane by lane, the
    // lane's own columns ascending. The positions are float indices into
    // the row.
    let mut scalar = Vec::new();
    for lane in 0..lanes {
        let first = lane * (head_dim / lanes);
        for i in 0..(head_dim / lanes) {
            scalar.push(first + i);
        }
    }

    // The same row's fold, as the vector loop enumerates it: the lane's
    // two float4 slots, components ascending. The positions are float
    // indices into the same row, so the staged slot's float index and the
    // output column are the scalar loop's own.
    let mut vector = Vec::new();
    for lane in 0..lanes {
        for half in 0..2usize {
            for component in 0..4usize {
                let slot = lane * 2 + half;
                vector.push(slot * 4 + component);
            }
        }
    }
    assert_eq!(scalar, vector, "the two folds disagree on row 0");

    // A staged tile of several rows: the vector slot arithmetic has to
    // resolve to the scalar tile's float positions for every staged row.
    for r in 0..8usize {
        let mut scalar_row = Vec::new();
        let mut vector_row = Vec::new();
        for lane in 0..lanes {
            let first = lane * (head_dim / lanes);
            for i in 0..(head_dim / lanes) {
                scalar_row.push(r * head_dim + first + i);
            }
            for half in 0..2usize {
                for component in 0..4usize {
                    let slot = r * row_vectors + lane * 2 + half;
                    vector_row.push(slot * 4 + component);
                }
            }
        }
        assert_eq!(scalar_row, vector_row, "the two folds disagree on row {r}");
    }
}

// ---------------------------------------------------------------------------
// The split attention over the KV cache
// ---------------------------------------------------------------------------

/// The shape of one split attention call.
///
/// The slices cut the visible cache, and each slice is one threadgroup's
/// work. The shape carries the slice count and the slice's row count, because
/// the kernel's grid is the slices and the token and the query head.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AttentionSplitShape {
    /// How many query rows the call advances.
    pub tokens: usize,
    /// How many query heads the model has.
    pub qheads: usize,
    /// How wide one head is.
    pub head_dim: usize,
    /// How many key-value heads the model has.
    pub kv_heads: usize,
    /// How many cache rows are already filled.
    pub offset: usize,
    /// How many cache rows the cache holds.
    pub capacity: usize,
    /// The score scale.
    pub scale: f32,
    /// How many slices the visible cache is cut into.
    pub splits: usize,
    /// How many cache rows one slice holds.
    pub chunk: usize,
}

impl AttentionSplitShape {
    /// Check the shape.
    ///
    /// The head's width has to be a whole number of chunks, because the lanes
    /// split the head's columns into chunks, and the width has to fit in the
    /// lanes' register budget, because the kernel's accumulators are sized by
    /// the ceiling rather than by the shape.
    ///
    /// # Errors
    ///
    /// Returns [`GpuError::Encode`] when the head width does not divide by the
    /// chunk width, when it does not fit the register budget, when the query
    /// heads are not a whole number of key-value heads, or when the slice
    /// count is zero.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        tokens: usize,
        qheads: usize,
        head_dim: usize,
        kv_heads: usize,
        offset: usize,
        capacity: usize,
        scale: f32,
        splits: usize,
    ) -> Result<Self, GpuError> {
        if tokens == 0 || qheads == 0 || head_dim == 0 || kv_heads == 0 {
            return Err(GpuError::Encode(
                "a split attention call needs every dimension to be non-zero".to_owned(),
            ));
        }
        if !head_dim.is_multiple_of(ATTENTION_SPLIT_CHUNK_DIMS) {
            return Err(GpuError::Encode(format!(
                "a split attention head of {head_dim} columns does not divide by the chunk width \
                 {ATTENTION_SPLIT_CHUNK_DIMS}"
            )));
        }
        if head_dim / ATTENTION_SPLIT_CHUNK_DIMS > ATTENTION_SPLIT_MAX_CHUNKS {
            return Err(GpuError::Encode(format!(
                "a split attention head of {head_dim} columns needs more than the \
                 {ATTENTION_SPLIT_MAX_CHUNKS} chunks a lane may own"
            )));
        }
        if !qheads.is_multiple_of(kv_heads) {
            return Err(GpuError::Encode(format!(
                "a split attention call needs the query heads ({qheads}) to be a whole number of \
                 key-value heads ({kv_heads})"
            )));
        }
        if splits == 0 {
            return Err(GpuError::Encode(
                "a split attention call needs at least one slice".to_owned(),
            ));
        }
        let visible = offset + tokens;
        let chunk = visible.div_ceil(splits);
        Ok(Self {
            tokens,
            qheads,
            head_dim,
            kv_heads,
            offset,
            capacity,
            scale,
            splits,
            chunk,
        })
    }

    /// The `cfg` argument the kernel takes.
    pub fn config(&self) -> [u32; 4] {
        [
            self.tokens as u32,
            self.qheads as u32,
            self.head_dim as u32,
            self.offset as u32,
        ]
    }

    /// The `cfg2` argument the kernel takes.
    pub fn config2(&self) -> [u32; 4] {
        [
            self.kv_heads as u32,
            self.capacity as u32,
            self.splits as u32,
            self.chunk as u32,
        ]
    }

    /// The `cfg` argument the merge takes.
    pub fn combine_config(&self) -> [u32; 4] {
        [
            self.tokens as u32,
            self.qheads as u32,
            self.head_dim as u32,
            self.splits as u32,
        ]
    }

    /// The floats one call's partials hold.
    ///
    /// The partials are `[tokens, qheads, splits, head_dim]` floats and the
    /// merge's own are `[tokens, qheads, splits, 2]`.
    pub fn partial_floats(&self) -> usize {
        self.tokens * self.qheads * self.splits * self.head_dim
    }

    /// The floats one call's merge metadata holds.
    pub fn meta_floats(&self) -> usize {
        self.tokens * self.qheads * self.splits * 2
    }
}

/// How many slices the visible cache is cut into.
///
/// The count follows from the measurement: a slice is
/// [`ATTENTION_SPLIT_ROWS_PER_SLICE`] rows, and there are at most
/// [`ATTENTION_SPLIT_MAX_SLICES`] of them. A cache too short to cut returns
/// one slice, which is the committed kernel's own work.
pub fn attention_split_count(visible: usize) -> usize {
    if visible <= ATTENTION_SPLIT_ROWS_PER_SLICE {
        return 1;
    }
    (visible / ATTENTION_SPLIT_ROWS_PER_SLICE).clamp(1, ATTENTION_SPLIT_MAX_SLICES)
}

/// Bind and dispatch one split attention over a slice of the KV cache.
///
/// The grid is (slices, tokens times query heads), and a threadgroup is one
/// simdgroup wide, so a head's columns are folded by
/// [`ATTENTION_SPLIT_LANES`] lanes.
///
/// The kernel named is [`ATTENTION_SPLIT_KERNEL`] or
/// [`ATTENTION_SPLIT_ONLINE_KERNEL`]; the two differ in the fold and not in
/// the grid, and the online fold reads the keys once where the other reads
/// them twice.
#[allow(clippy::too_many_arguments)]
pub fn encode_attention_split(
    encoder: &Encoder<'_>,
    kernel: &'static str,
    shape: AttentionSplitShape,
    q: &Buffer,
    keys: &Buffer,
    values: &Buffer,
    partial: &Buffer,
    meta: &Buffer,
) -> Result<(), GpuError> {
    if kernel != ATTENTION_SPLIT_KERNEL && kernel != ATTENTION_SPLIT_ONLINE_KERNEL {
        return Err(GpuError::Encode(format!(
            "the split attention runs {ATTENTION_SPLIT_KERNEL} or {ATTENTION_SPLIT_ONLINE_KERNEL}, \
             not {kernel}"
        )));
    }
    encoder.bind(0, q);
    encoder.bind(1, keys);
    encoder.bind(2, values);
    encoder.bind(3, partial);
    encoder.bind(4, meta);
    encoder.set_u32x4(5, shape.config());
    encoder.set_u32x4(6, shape.config2());
    encoder.set_f32(7, shape.scale);
    encoder.dispatch_threadgroups(
        kernel,
        shape.splits,
        shape.tokens * shape.qheads,
        ATTENTION_SPLIT_LANES,
    )?;
    Ok(())
}

/// Bind and dispatch the merge of the split attention's partials.
///
/// The grid partitions each `(token, query head)` across 128-column `float4`
/// chunks (`group.x = head_dim / 128`, `group.y = tokens * qheads`), and uses
/// up to 8 simdgroups per threadgroup to merge slice partials in parallel.
pub fn encode_attention_combine(
    encoder: &Encoder<'_>,
    shape: AttentionSplitShape,
    partial: &Buffer,
    meta: &Buffer,
    out: &Buffer,
) -> Result<(), GpuError> {
    let chunks = shape.head_dim / ATTENTION_SPLIT_CHUNK_DIMS;
    let simdgroups = if shape.splits <= 1 {
        1
    } else {
        shape.splits.next_power_of_two().min(8)
    };
    encoder.bind(0, partial);
    encoder.bind(1, meta);
    encoder.bind(2, out);
    encoder.set_u32x4(3, shape.combine_config());
    encoder.dispatch_threadgroups(
        ATTENTION_COMBINE_KERNEL,
        chunks,
        shape.tokens * shape.qheads,
        simdgroups * ATTENTION_SPLIT_LANES,
    )?;
    Ok(())
}

// ---------------------------------------------------------------------------
// The tiled many-row bfloat16 matmul
// ---------------------------------------------------------------------------

/// The kernel that reduces one output row's weight tile across the rows in a pass.
pub const BF16_TILE_PARTIAL_KERNEL: &str = "bf16_tile_matmul_partial";

/// The kernel that adds one output row's tiles together.
pub const BF16_TILE_REDUCE_KERNEL: &str = "bf16_tile_matmul_reduce";

/// Threads per threadgroup the tiled path uses.
///
/// Two simdgroups, which is what makes the reduction a two-level fold rather than
/// one lane accumulating a whole tile. The kernel's tile arithmetic is written
/// against this width, so the host and the kernel cannot drift apart without this
/// constant moving in both.
pub const BF16_TILE_LANES: usize = 64;

/// The values each lane owns inside a weight tile.
pub const BF16_TILE_VALUES_PER_LANE: usize = 4;

/// The weight values one threadgroup loads and reuses across a pass's rows.
pub const BF16_TILE_VALUES: usize = BF16_TILE_LANES * BF16_TILE_VALUES_PER_LANE;

/// How many rows the tiled path's scratch is budgeted for.
///
/// This is a resource bound, not a performance claim. The scratch is
/// `[out_features, tiles, BF16_TILE_ROW_BUDGET]`, and a block larger than the
/// budget needs `ceil(rows / budget)` passes, paying the matrix once per pass
/// against `rows` times for the one-row kernel. Which is faster for a given shape
/// is a device measurement and neither path may be called the fast one before one
/// has been made.
pub const BF16_TILE_ROW_BUDGET: usize = 64;

/// A shape the tiled path cannot check, size or dispatch.
#[derive(Debug)]
pub enum Bf16TileError {
    /// A dimension was zero.
    Zero {
        /// Which dimension was zero.
        field: &'static str,
    },
    /// A byte or offset product does not fit this platform's `usize`.
    DimOverflow {
        /// Which product overflowed.
        field: &'static str,
    },
    /// A value that reaches a shader `uint` argument does not fit it.
    NotRepresentable {
        /// Which value did not fit.
        field: &'static str,
        /// The value that was asked for.
        value: u64,
    },
    /// A buffer is too small for the shape it was passed to.
    BufferTooSmall {
        /// The argument the buffer is bound to.
        argument: &'static str,
        /// The bytes the shape needs.
        needed: usize,
        /// The bytes the buffer has.
        available: usize,
    },
    /// A device call failed while the shape was fine.
    Gpu(GpuError),
}

impl std::fmt::Display for Bf16TileError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Zero { field } => {
                write!(formatter, "{field} must be greater than zero, got zero")
            }
            Self::DimOverflow { field } => write!(
                formatter,
                "the byte count derived from {field} does not fit this platform's usize"
            ),
            Self::NotRepresentable { field, value } => write!(
                formatter,
                "{field} is {value}, which does not fit the 32-bit shader argument it is bound as"
            ),
            Self::BufferTooSmall {
                argument,
                needed,
                available,
            } => write!(
                formatter,
                "{argument} needs {needed} bytes for this shape, buffer holds {available}"
            ),
            Self::Gpu(error) => write!(formatter, "{error}"),
        }
    }
}

impl std::error::Error for Bf16TileError {}

impl From<GpuError> for Bf16TileError {
    fn from(error: GpuError) -> Self {
        Self::Gpu(error)
    }
}

/// The shape of a block of rows through the tiled bfloat16 projection.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Bf16TileShape {
    /// Rows in the block.
    pub rows: usize,
    /// The shared input width. Need not tile: the last tile is short.
    pub in_features: usize,
    /// Output features.
    pub out_features: usize,
    /// Byte offset inside the weight buffer the kernel reads from. Used by
    /// the visual tower to read three contiguous `[out_features,
    /// in_features]` slices of a fused `[3*out_features, in_features]`
    /// weight without a load-time split. Default is 0.
    pub weight_byte_offset: usize,
}

impl Bf16TileShape {
    /// Check the shape.
    ///
    /// One row is **accepted**, unlike [`FewRowShape`]. There is no competing
    /// one-row kernel for the tower — `dflash::bf16_matmul` is the drafter's — so
    /// refusing one row would leave the tower's smallest legal block with no
    /// kernel, and one row here costs the one-row kernel's own traffic.
    ///
    /// `in_features` is deliberately **not** required to tile. 4304 is a real
    /// tower width and a multiple of 16 and nothing wider, so refusing a short
    /// last tile would refuse the tower. The kernel handles the tail with a
    /// per-lane `count` guard that also keeps it from reading past the row.
    pub fn new(
        rows: usize,
        in_features: usize,
        out_features: usize,
    ) -> Result<Self, Bf16TileError> {
        Self::with_weight_offset(rows, in_features, out_features, 0)
    }

    /// Construct with an explicit weight byte offset.
    ///
    /// The offset lets one weight buffer serve as several kernel views:
    /// the fused QKV weight holds the three slices as adjacent row
    /// blocks of a single `[3 * slice_cols, VISION_HIDDEN]` BF16 buffer,
    /// and the encode path binds the same weight buffer three times at
    /// three different offsets. The matmul seam's **input** is read at
    /// the offset; the **output** lands in a separate per-arm buffer
    /// (`q_buf` / `k_buf` / `v_buf`), because the seam binds `out`
    /// whole and has no output-offset variant. The offset must be a
    /// multiple of `2` (BF16 element size), and
    /// `offset + weight_bytes()` must fit the bound buffer.
    pub fn with_weight_offset(
        rows: usize,
        in_features: usize,
        out_features: usize,
        weight_byte_offset: usize,
    ) -> Result<Self, Bf16TileError> {
        for (field, value) in [
            ("rows", rows),
            ("in_features", in_features),
            ("out_features", out_features),
        ] {
            if value == 0 {
                return Err(Bf16TileError::Zero { field });
            }
            if u32::try_from(value).is_err() {
                return Err(Bf16TileError::NotRepresentable {
                    field,
                    value: value as u64,
                });
            }
        }
        if !weight_byte_offset.is_multiple_of(2) {
            return Err(Bf16TileError::Zero {
                field: "weight_byte_offset",
            });
        }
        let shape = Self {
            rows,
            in_features,
            out_features,
            weight_byte_offset,
        };
        // Every derived quantity is computed once here, so a shape that is
        // accepted is a shape whose sizes are all known to fit.
        shape.input_bytes()?;
        shape.weight_bytes()?;
        shape.partial_bytes()?;
        shape.output_bytes()?;
        shape.partial_config()?;
        shape.reduce_config()?;
        // Host byte overflow first, so the existing `DimOverflow` reasons are
        // preserved for the shapes that are simply too large to size. What the
        // byte products cannot see is the shader's own arithmetic, which is
        // checked below.
        shape.shader_element_range()?;
        Ok(shape)
    }
    /// Reject a shape whose four shader-indexed ranges exceed `u32`.
    ///
    /// `nn_bf16.metal` addresses four different buffers, and each is computed
    /// from `uint` products. Their maximum element index is:
    ///
    /// | Buffer | Kernel expression | Maximum index |
    /// | --- | --- | --- |
    /// | input | `(row_offset + i) * in_features + j0` | `rows * in_features - 1` |
    /// | weight | `n * in_features + j0 + k` | `out_features * in_features - 1` |
    /// | partial | `(n * tiles + tile) * budget + i` | `out_features * tiles * budget - 1` |
    /// | output | `(row_offset + i) * out_features + n` | `rows * out_features - 1` |
    ///
    /// The limit is `u32::MAX + 1` elements, because that count puts the final
    /// valid index exactly on `u32::MAX`. Every intermediate product is below its
    /// own total, so bounding the four totals is sufficient and not merely
    /// necessary.
    ///
    /// The host byte checks cannot see any of this: the widest of the four
    /// ranges is `2^32` elements, which is 16 GiB as f32 and an ordinary
    /// product on a 64-bit `usize`.
    pub fn shader_element_range(&self) -> Result<(), Bf16TileError> {
        // The fields are public, so this can be called on a hand-built shape that
        // never went through `new` and whose dimensions are arbitrary `usize`.
        // Saturation keeps the products from wrapping: a product that saturates
        // is far past the limit either way, so it reports the same refusal
        // rather than wrapping into a value that looks acceptable.
        let rows = self.rows as u64;
        let in_features = self.in_features as u64;
        let out_features = self.out_features as u64;
        let tiles = self.tiles() as u64;
        let budget = BF16_TILE_ROW_BUDGET as u64;
        for (field, elements) in [
            (
                "the input range rows * in_features",
                rows.saturating_mul(in_features),
            ),
            (
                "the weight range out_features * in_features",
                out_features.saturating_mul(in_features),
            ),
            (
                "the partial-scratch range out_features * tiles * row budget",
                out_features.saturating_mul(tiles).saturating_mul(budget),
            ),
            (
                "the output range rows * out_features",
                rows.saturating_mul(out_features),
            ),
        ] {
            if elements > VISION_SHADER_ELEMENT_LIMIT as u64 {
                return Err(Bf16TileError::NotRepresentable {
                    field,
                    value: elements,
                });
            }
        }
        Ok(())
    }

    /// Re-run this shape's own validation.
    ///
    /// The fields are public and the public encoders take the shape by value, so
    /// a struct literal can build a shape that [`Self::new`] would have refused
    /// and hand it straight to an encoder. This is what stands between the two.
    ///
    /// It calls the constructor rather than repeating its checks, deliberately:
    /// the error types and the order they surface in are then identical by
    /// construction and cannot drift from [`Self::new`]. It is allocation-free —
    /// `new` computes byte counts and `dims` arrays and nothing else.
    fn revalidate(&self) -> Result<(), Bf16TileError> {
        Self::with_weight_offset(
            self.rows,
            self.in_features,
            self.out_features,
            self.weight_byte_offset,
        )
        .map(|_| ())
    }

    /// The number of weight tiles one output row is split into.
    pub fn tiles(&self) -> usize {
        self.in_features.div_ceil(BF16_TILE_VALUES)
    }

    /// How many passes over the row block this shape needs.
    ///
    /// One when the block fits the scratch budget, and `ceil(rows / budget)`
    /// beyond it. The figure does not by itself say which path is faster; it says
    /// how many times the matrix is paid for.
    pub fn passes(&self) -> usize {
        self.rows.div_ceil(BF16_TILE_ROW_BUDGET)
    }

    /// The `(row_offset, rows_here)` pairs the passes cover.
    ///
    /// Every row appears in exactly one pair, and `rows_here` never exceeds the
    /// budget, which is what makes a single scratch buffer large enough for every
    /// pass.
    pub fn pass_plan(&self) -> Vec<(usize, usize)> {
        let mut plan = Vec::with_capacity(self.passes());
        let mut offset = 0usize;
        while offset < self.rows {
            plan.push((offset, BF16_TILE_ROW_BUDGET.min(self.rows - offset)));
            offset += BF16_TILE_ROW_BUDGET;
        }
        plan
    }

    /// Bytes the activation buffer has to hold, as float32.
    pub fn input_bytes(&self) -> Result<usize, Bf16TileError> {
        self.rows
            .checked_mul(self.in_features)
            .and_then(|value| value.checked_mul(4))
            .ok_or(Bf16TileError::DimOverflow { field: "rows" })
    }

    /// Bytes the bfloat16 weight buffer has to hold.
    pub fn weight_bytes(&self) -> Result<usize, Bf16TileError> {
        self.out_features
            .checked_mul(self.in_features)
            .and_then(|value| value.checked_mul(2))
            .ok_or(Bf16TileError::DimOverflow {
                field: "out_features",
            })
    }

    /// Bytes the weight buffer has to hold starting at
    /// `weight_byte_offset` — `weight_byte_offset + weight_bytes()`,
    /// checked so a wraparound is reported as `DimOverflow` rather than
    /// as a satisfied comparison.
    ///
    /// The seam uses this to refuse a short buffer plus a large
    /// offset by name, the same way the bias seam refuses
    /// `bias_byte_offset + bias_bytes()` elsewhere.
    pub fn weight_needed_bytes(&self) -> Result<usize, Bf16TileError> {
        self.weight_byte_offset
            .checked_add(self.weight_bytes()?)
            .ok_or(Bf16TileError::DimOverflow {
                field: "weight_byte_offset + weight_bytes",
            })
    }

    /// Bytes one pass's partial scratch has to hold, as float32.
    ///
    /// The row stride is [`BF16_TILE_ROW_BUDGET`], not this pass's row count, so
    /// the buffer is the same size for every pass of every shape and the two
    /// kernels cannot disagree about a stride.
    pub fn partial_bytes(&self) -> Result<usize, Bf16TileError> {
        self.out_features
            .checked_mul(self.tiles())
            .and_then(|value| value.checked_mul(BF16_TILE_ROW_BUDGET))
            .and_then(|value| value.checked_mul(4))
            .ok_or(Bf16TileError::DimOverflow {
                field: "out_features",
            })
    }

    /// Bytes the output buffer has to hold, as float32.
    pub fn output_bytes(&self) -> Result<usize, Bf16TileError> {
        self.rows
            .checked_mul(self.out_features)
            .and_then(|value| value.checked_mul(4))
            .ok_or(Bf16TileError::DimOverflow { field: "rows" })
    }

    /// The `dims` argument the partial kernel takes.
    pub fn partial_config(&self) -> Result<[u32; 4], Bf16TileError> {
        let tiles = u32::try_from(self.tiles()).map_err(|_| Bf16TileError::NotRepresentable {
            field: "in_features",
            value: self.tiles() as u64,
        })?;
        Ok([
            self.out_features as u32,
            self.in_features as u32,
            self.rows as u32,
            tiles,
        ])
    }

    /// The `dims` argument the reduce kernel takes.
    pub fn reduce_config(&self) -> Result<[u32; 4], Bf16TileError> {
        let tiles = u32::try_from(self.tiles()).map_err(|_| Bf16TileError::NotRepresentable {
            field: "in_features",
            value: self.tiles() as u64,
        })?;
        Ok([
            self.out_features as u32,
            self.rows as u32,
            tiles,
            BF16_TILE_ROW_BUDGET as u32,
        ])
    }
}

/// Logical weight bytes the tiled path reads for a whole block.
///
/// This is arithmetic over the shape and the two kernels' address expressions: each
/// weight element is read once per pass and reused by every row in that pass, so
/// the figure is `passes * out_features * in_features`. It is **not** a
/// measurement and not read off a device counter — the counters are what would
/// settle which path wins for a shape, and this figure only has to agree with them.
///
/// It is not constant for arbitrary row counts. A block that fits one pass reads
/// the matrix once whatever its row count; a block of `rows` reads it
/// `ceil(rows / BF16_TILE_ROW_BUDGET)` times, against `rows` times for
/// [`FEW_ROW`]'s one-row `bf16_matmul`.
pub fn bf16_tile_weight_reads(
    rows: usize,
    in_features: usize,
    out_features: usize,
) -> Result<u64, Bf16TileError> {
    let shape = Bf16TileShape::new(rows, in_features, out_features)?;
    let matrix = (shape.out_features as u64)
        .checked_mul(shape.in_features as u64)
        .ok_or(Bf16TileError::DimOverflow {
            field: "out_features",
        })?;
    (shape.passes() as u64)
        .checked_mul(matrix)
        .ok_or(Bf16TileError::DimOverflow {
            field: "out_features",
        })
}

/// Low-SRAM coalesced decode BF16 projection (`nn_bf16.metal`).
pub const BF16_ROW_KERNEL: &str = "bf16_matmul_row";

/// Fused 2-output low-SRAM decode BF16 projection (`nn_bf16.metal`).
pub const BF16_ROW_PAIR_KERNEL: &str = "bf16_matmul_row_pair";

/// Fused 3-output low-SRAM decode BF16 projection (`nn_bf16.metal`).
pub const BF16_ROW_TRIPLE_KERNEL: &str = "bf16_matmul_row_triple";

/// Fused 4-output low-SRAM decode BF16 projection (`nn_bf16.metal`).
pub const BF16_ROW_QUAD_KERNEL: &str = "bf16_matmul_row_quad";

/// Kernel list for the low-SRAM coalesced decode BF16 projections (`nn_bf16.metal`).
pub const BF16_ROW_KERNELS: &[&str] = &[
    BF16_ROW_KERNEL,
    BF16_ROW_PAIR_KERNEL,
    BF16_ROW_TRIPLE_KERNEL,
    BF16_ROW_QUAD_KERNEL,
];

const BF16_ROW_SIMDGROUPS: usize = 4;
const BF16_ROW_SPLIT_MAX_OUT: usize = 512;
const BF16_ROW_MEDIUM_MAX_OUT: usize = 2048;
const BF16_ROW_MEDIUM_MIN_IN: usize = 1024;

/// Threads per threadgroup for [`BF16_ROW_KERNEL`] and sibling variants (four 32-lane simdgroups).
pub const BF16_ROW_LANES: usize = BF16_ROW_SIMDGROUPS * SIMDGROUP_WIDTH;

/// Borrowed buffers and output width for one leg of a multi-projection dense
/// `BF16` matmul sharing a common FP32 input activation tensor.
#[derive(Clone, Copy)]
pub struct Bf16Projection<'a> {
    pub out_features: usize,
    pub weight: &'a Buffer,
    pub out: &'a Buffer,
}

fn bf16_row_leg_groups(total_out: usize, out_features: usize, in_features: usize) -> usize {
    if in_features >= 256 && (total_out <= BF16_ROW_SPLIT_MAX_OUT || out_features == 1) {
        out_features
    } else if in_features >= BF16_ROW_MEDIUM_MIN_IN
        && total_out > BF16_ROW_SPLIT_MAX_OUT
        && total_out <= BF16_ROW_MEDIUM_MAX_OUT
        && out_features > BF16_ROW_SIMDGROUPS
    {
        out_features.div_ceil(BF16_ROW_SIMDGROUPS)
    } else {
        out_features.div_ceil(BF16_ROW_SIMDGROUPS * 2)
    }
}

fn bf16_row_dispatch(
    rows: usize,
    out_features: usize,
    in_features: usize,
) -> (usize, usize, usize) {
    (
        bf16_row_leg_groups(out_features, out_features, in_features),
        rows,
        BF16_ROW_LANES,
    )
}

fn check_bf16_row_buffers(
    rows: usize,
    out_features: usize,
    in_features: usize,
    x: &Buffer,
    weight: &Buffer,
    out: &Buffer,
    label: &str,
) -> Result<(), GpuError> {
    if rows == 0 || out_features == 0 || in_features == 0 {
        return Err(GpuError::Encode(format!(
            "{label} dimensions must be non-zero (got rows={rows}, out_features={out_features}, in_features={in_features})"
        )));
    }
    if u32::try_from(rows).is_err()
        || u32::try_from(out_features).is_err()
        || u32::try_from(in_features).is_err()
    {
        return Err(GpuError::Encode(format!(
            "{label} dimensions exceed u32 (rows={rows}, out_features={out_features}, in_features={in_features})"
        )));
    }
    let check_align = |buf: &Buffer, align: usize, name: &str| -> Result<(), GpuError> {
        if !buf.span_offset().is_multiple_of(align)
            || !(buf.gpu_address() as usize).is_multiple_of(align)
        {
            return Err(GpuError::Encode(format!(
                "{label} {name} must be {align}-byte aligned (span_offset={}, gpu_address={:#x})",
                buf.span_offset(),
                buf.gpu_address()
            )));
        }
        Ok(())
    };
    check_align(x, size_of::<f32>(), "x")?;
    check_align(weight, size_of::<u16>(), "weight")?;
    check_align(out, size_of::<f32>(), "out")?;

    let x_bytes = rows
        .checked_mul(in_features)
        .and_then(|n| n.checked_mul(size_of::<f32>()))
        .ok_or_else(|| GpuError::Encode(format!("{label} x byte size overflow")))?;
    let w_bytes = out_features
        .checked_mul(in_features)
        .and_then(|n| n.checked_mul(size_of::<u16>()))
        .ok_or_else(|| GpuError::Encode(format!("{label} weight byte size overflow")))?;
    let out_bytes = rows
        .checked_mul(out_features)
        .and_then(|n| n.checked_mul(size_of::<f32>()))
        .ok_or_else(|| GpuError::Encode(format!("{label} out byte size overflow")))?;
    if x.len() < x_bytes || weight.len() < w_bytes || out.len() < out_bytes {
        return Err(GpuError::Encode(format!(
            "{label} buffer too small (x {}/{x_bytes}, weight {}/{w_bytes}, out {}/{out_bytes})",
            x.len(),
            weight.len(),
            out.len(),
        )));
    }
    Ok(())
}

fn bf16_multi_row_groups<const N: usize>(
    rows: usize,
    in_features: usize,
    x: &Buffer,
    projs: &[Bf16Projection<'_>; N],
    label: &str,
) -> Result<([u32; N], usize), GpuError> {
    let mut total_out = 0usize;
    for proj in projs {
        check_bf16_row_buffers(
            rows,
            proj.out_features,
            in_features,
            x,
            proj.weight,
            proj.out,
            label,
        )?;
        total_out = total_out
            .checked_add(proj.out_features)
            .ok_or_else(|| GpuError::Encode(format!("{label} output width overflow")))?;
    }
    let mut groups = [0u32; N];
    let mut total_groups = 0usize;
    for (idx, proj) in projs.iter().enumerate() {
        let gx = bf16_row_leg_groups(total_out, proj.out_features, in_features);
        let gx_u32 = u32::try_from(gx)
            .map_err(|_| GpuError::Encode(format!("{label} group count exceeds uint")))?;
        groups[idx] = gx_u32;
        total_groups = total_groups
            .checked_add(gx)
            .ok_or_else(|| GpuError::Encode(format!("{label} grid overflow")))?;
    }
    if u32::try_from(total_groups).is_err() {
        return Err(GpuError::Encode(format!(
            "{label} total groups exceed uint"
        )));
    }
    Ok((groups, total_groups))
}

fn bind_bf16_multi_projs<const N: usize>(
    encoder: &Encoder<'_>,
    x: &Buffer,
    projs: &[Bf16Projection<'_>; N],
) {
    encoder.bind(0, x);
    for (idx, proj) in projs.iter().enumerate() {
        let base = 1 + idx * 2;
        encoder.bind(base, proj.weight);
        encoder.bind(base + 1, proj.out);
    }
}

/// Bind and dispatch the low-SRAM coalesced `bf16_matmul_row` kernel.
#[allow(clippy::too_many_arguments)]
pub fn encode_bf16_matmul_row(
    encoder: &Encoder<'_>,
    rows: usize,
    out_features: usize,
    in_features: usize,
    x: &Buffer,
    weight: &Buffer,
    out: &Buffer,
) -> Result<(), GpuError> {
    check_bf16_row_buffers(
        rows,
        out_features,
        in_features,
        x,
        weight,
        out,
        BF16_ROW_KERNEL,
    )?;
    encoder.bind(0, x);
    encoder.bind(1, weight);
    encoder.bind(2, out);
    encoder.set_u32x4(
        3,
        [
            rows as u32,
            out_features as u32,
            in_features as u32,
            out_features as u32,
        ],
    );
    let (groups_x, groups_y, threads) = bf16_row_dispatch(rows, out_features, in_features);
    encoder.dispatch_threadgroups(BF16_ROW_KERNEL, groups_x, groups_y, threads)
}

metal_params! {
    /// Mirrors `struct Bf16MultiProj2Params` in `crates/metal/kernels/nn_bf16.metal`.
    struct Bf16MultiProj2Params {
        rows: u32,
        in_features: u32,
        out0: u32,
        out1: u32,
        g0: u32,
        g1: u32,
        pad0: u32,
        pad1: u32,
    }
}

metal_params! {
    /// Mirrors `struct Bf16MultiProj3Params` in `crates/metal/kernels/nn_bf16.metal`.
    struct Bf16MultiProj3Params {
        rows: u32,
        in_features: u32,
        out0: u32,
        out1: u32,
        out2: u32,
        g0: u32,
        g1: u32,
        g2: u32,
    }
}

metal_params! {
    /// Mirrors `struct Bf16MultiProj4Params` in `crates/metal/kernels/nn_bf16.metal`.
    struct Bf16MultiProj4Params {
        rows: u32,
        in_features: u32,
        out0: u32,
        out1: u32,
        out2: u32,
        out3: u32,
        g0: u32,
        g1: u32,
        g2: u32,
        g3: u32,
        pad0: u32,
        pad1: u32,
    }
}

/// Bind and dispatch the fused 2-output `bf16_matmul_row_pair` kernel sharing `x`.
pub fn encode_bf16_matmul_row_pair(
    encoder: &Encoder<'_>,
    rows: usize,
    in_features: usize,
    x: &Buffer,
    projs: [Bf16Projection<'_>; 2],
) -> Result<(), GpuError> {
    let (groups, total_groups) =
        bf16_multi_row_groups(rows, in_features, x, &projs, BF16_ROW_PAIR_KERNEL)?;
    bind_bf16_multi_projs(encoder, x, &projs);
    let params = Bf16MultiProj2Params {
        rows: rows as u32,
        in_features: in_features as u32,
        out0: projs[0].out_features as u32,
        out1: projs[1].out_features as u32,
        g0: groups[0],
        g1: groups[1],
        pad0: 0,
        pad1: 0,
    };
    encoder.set_bytes(5, params.as_bytes());
    encoder.dispatch_threadgroups(BF16_ROW_PAIR_KERNEL, total_groups, rows, BF16_ROW_LANES)
}

/// Bind and dispatch the fused 3-output `bf16_matmul_row_triple` kernel sharing `x`.
pub fn encode_bf16_matmul_row_triple(
    encoder: &Encoder<'_>,
    rows: usize,
    in_features: usize,
    x: &Buffer,
    projs: [Bf16Projection<'_>; 3],
) -> Result<(), GpuError> {
    let (groups, total_groups) =
        bf16_multi_row_groups(rows, in_features, x, &projs, BF16_ROW_TRIPLE_KERNEL)?;
    bind_bf16_multi_projs(encoder, x, &projs);
    let params = Bf16MultiProj3Params {
        rows: rows as u32,
        in_features: in_features as u32,
        out0: projs[0].out_features as u32,
        out1: projs[1].out_features as u32,
        out2: projs[2].out_features as u32,
        g0: groups[0],
        g1: groups[1],
        g2: groups[2],
    };
    encoder.set_bytes(7, params.as_bytes());
    encoder.dispatch_threadgroups(BF16_ROW_TRIPLE_KERNEL, total_groups, rows, BF16_ROW_LANES)
}

/// Bind and dispatch the fused 4-output `bf16_matmul_row_quad` kernel sharing `x`.
pub fn encode_bf16_matmul_row_quad(
    encoder: &Encoder<'_>,
    rows: usize,
    in_features: usize,
    x: &Buffer,
    projs: [Bf16Projection<'_>; 4],
) -> Result<(), GpuError> {
    let (groups, total_groups) =
        bf16_multi_row_groups(rows, in_features, x, &projs, BF16_ROW_QUAD_KERNEL)?;
    bind_bf16_multi_projs(encoder, x, &projs);
    let params = Bf16MultiProj4Params {
        rows: rows as u32,
        in_features: in_features as u32,
        out0: projs[0].out_features as u32,
        out1: projs[1].out_features as u32,
        out2: projs[2].out_features as u32,
        out3: projs[3].out_features as u32,
        g0: groups[0],
        g1: groups[1],
        g2: groups[2],
        g3: groups[3],
        pad0: 0,
        pad1: 0,
    };
    encoder.set_bytes(9, params.as_bytes());
    encoder.dispatch_threadgroups(BF16_ROW_QUAD_KERNEL, total_groups, rows, BF16_ROW_LANES)
}

/// Many-row `simdgroup_matrix` BF16 projection (`nn_bf16.metal`).
pub const BF16_MMA_KERNEL: &str = "bf16_matmul_mma";

/// Threads per threadgroup for [`BF16_MMA_KERNEL`] (four 32-lane simdgroups).
pub const BF16_MMA_LANES: usize = 4 * SIMDGROUP_WIDTH;

/// Split-K narrow-N, wide-K BF16 projection partial kernel (`nn_bf16.metal`).
pub const BF16_SPLITK_PARTIAL_KERNEL: &str = "bf16_matmul_splitk_partial";

/// Split-K narrow-N, wide-K BF16 projection reduction kernel (`nn_bf16.metal`).
pub const BF16_SPLITK_REDUCE_KERNEL: &str = "bf16_matmul_splitk_reduce";

/// Kernel list for the two-pass Split-K BF16 projection (`nn_bf16.metal`).
pub const BF16_SPLITK_KERNELS: &[&str] = &[BF16_SPLITK_PARTIAL_KERNEL, BF16_SPLITK_REDUCE_KERNEL];

/// Threads per threadgroup for [`BF16_SPLITK_PARTIAL_KERNEL`] (four 32-lane simdgroups).
pub const BF16_SPLITK_LANES: usize = 4 * SIMDGROUP_WIDTH;

/// Compute the Split-K partition count for `in_features` in
/// [`encode_bf16_matmul_splitk`].
///
/// Returns `64` when `in_features >= 4096`, `32` when `in_features >= 1024`,
/// and `16` otherwise, capped at `ceil((in_features / 4) / 32).max(1)` so no
/// empty splits waste threadgroups.
pub fn bf16_matmul_splitk_splits(in_features: usize) -> usize {
    let target = if in_features >= 4096 {
        64
    } else if in_features >= 1024 {
        32
    } else {
        16
    };
    let max_useful = (in_features / 4).div_ceil(SIMDGROUP_WIDTH).max(1);
    target.min(max_useful)
}

/// Scratch byte capacity required for [`encode_bf16_matmul_splitk`] partials
/// (`[rows, out_features, k_splits]` FP32).
pub fn bf16_matmul_splitk_partials_bytes(
    rows: usize,
    out_features: usize,
    in_features: usize,
) -> usize {
    let k_splits = bf16_matmul_splitk_splits(in_features);
    k_splits * rows * out_features * size_of::<f32>()
}

/// Bind and dispatch the two-pass zero-barrier Split-K BF16 linear projection
/// (`bf16_matmul_splitk_partial` + `bf16_matmul_splitk_reduce`) for
/// `out[r, n] = sum_k x[r, k] * bf16(weight[n, k])`.
#[allow(clippy::too_many_arguments)]
pub fn encode_bf16_matmul_splitk(
    encoder: &Encoder<'_>,
    rows: usize,
    out_features: usize,
    in_features: usize,
    x: &Buffer,
    weight: &Buffer,
    partials: &Buffer,
    out: &Buffer,
    out_stride: usize,
) -> Result<(), GpuError> {
    if rows == 0 || out_features == 0 || in_features == 0 {
        return Err(GpuError::Encode(format!(
            "bf16_matmul_splitk dimensions must be non-zero (got rows={rows}, out_features={out_features}, in_features={in_features})"
        )));
    }
    if !in_features.is_multiple_of(4) {
        return Err(GpuError::Encode(format!(
            "bf16_matmul_splitk requires in_features % 4 == 0 (got {in_features})"
        )));
    }
    if out_stride < out_features {
        return Err(GpuError::Encode(format!(
            "bf16_matmul_splitk requires out_stride ({out_stride}) >= out_features ({out_features})"
        )));
    }

    let check_align = |buf: &Buffer, align: usize, label: &str| -> Result<(), GpuError> {
        if !buf.span_offset().is_multiple_of(align)
            || !(buf.gpu_address() as usize).is_multiple_of(align)
        {
            return Err(GpuError::Encode(format!(
                "bf16_matmul_splitk {label} must be {align}B-aligned (span_offset={}, gpu_address={:#x})",
                buf.span_offset(),
                buf.gpu_address()
            )));
        }
        Ok(())
    };
    check_align(x, 16, "x")?;
    check_align(weight, 8, "weight")?;
    check_align(partials, 4, "partials")?;
    check_align(out, 4, "out")?;

    let k_splits = bf16_matmul_splitk_splits(in_features);
    let rows_u32 = u32::try_from(rows)
        .map_err(|_| GpuError::Encode(format!("bf16_matmul_splitk rows overflow u32: {rows}")))?;
    let out_u32 = u32::try_from(out_features).map_err(|_| {
        GpuError::Encode(format!(
            "bf16_matmul_splitk out_features overflow u32: {out_features}"
        ))
    })?;
    let in_u32 = u32::try_from(in_features).map_err(|_| {
        GpuError::Encode(format!(
            "bf16_matmul_splitk in_features overflow u32: {in_features}"
        ))
    })?;
    let k_splits_u32 = u32::try_from(k_splits).map_err(|_| {
        GpuError::Encode(format!(
            "bf16_matmul_splitk k_splits overflow u32: {k_splits}"
        ))
    })?;
    let out_stride_u32 = u32::try_from(out_stride).map_err(|_| {
        GpuError::Encode(format!(
            "bf16_matmul_splitk out_stride overflow u32: {out_stride}"
        ))
    })?;
    let total = rows.checked_mul(out_features).ok_or_else(|| {
        GpuError::Encode("bf16_matmul_splitk rows * out_features overflow".into())
    })?;
    let _total_u32 = u32::try_from(total).map_err(|_| {
        GpuError::Encode(format!(
            "bf16_matmul_splitk rows * out_features overflow u32: {total}"
        ))
    })?;

    let x_bytes = rows
        .checked_mul(in_features)
        .and_then(|n| n.checked_mul(size_of::<f32>()))
        .ok_or_else(|| GpuError::Encode("bf16_matmul_splitk x byte size overflow".into()))?;
    let w_bytes = out_features
        .checked_mul(in_features)
        .and_then(|n| n.checked_mul(size_of::<u16>()))
        .ok_or_else(|| GpuError::Encode("bf16_matmul_splitk weight byte size overflow".into()))?;
    let partials_bytes = k_splits
        .checked_mul(total)
        .and_then(|n| n.checked_mul(size_of::<f32>()))
        .ok_or_else(|| GpuError::Encode("bf16_matmul_splitk partials byte size overflow".into()))?;
    let out_bytes = (rows - 1)
        .checked_mul(out_stride)
        .and_then(|n| n.checked_add(out_features))
        .and_then(|n| n.checked_mul(size_of::<f32>()))
        .ok_or_else(|| GpuError::Encode("bf16_matmul_splitk out byte size overflow".into()))?;

    let check_len = |buf: &Buffer, needed: usize, label: &str| -> Result<(), GpuError> {
        if buf.len() < needed {
            return Err(GpuError::Encode(format!(
                "bf16_matmul_splitk {label} buffer holds {} bytes, need at least {needed}",
                buf.len()
            )));
        }
        Ok(())
    };
    check_len(x, x_bytes, "x")?;
    check_len(weight, w_bytes, "weight")?;
    check_len(partials, partials_bytes, "partials")?;
    check_len(out, out_bytes, "out")?;

    ensure_disjoint_buffers(
        partials,
        "bf16_matmul_splitk partials",
        x,
        "bf16_matmul_splitk x",
    )?;
    ensure_disjoint_buffers(
        partials,
        "bf16_matmul_splitk partials",
        weight,
        "bf16_matmul_splitk weight",
    )?;
    ensure_disjoint_buffers(
        partials,
        "bf16_matmul_splitk partials",
        out,
        "bf16_matmul_splitk out",
    )?;

    encoder.bind(0, x);
    encoder.bind(1, weight);
    encoder.bind(2, partials);
    encoder.set_u32x4(3, [rows_u32, out_u32, in_u32, k_splits_u32]);
    encoder.dispatch_threadgroups_3d(
        BF16_SPLITK_PARTIAL_KERNEL,
        k_splits,
        out_features.div_ceil(4),
        rows.div_ceil(8),
        BF16_SPLITK_LANES,
    )?;
    encoder.memory_barrier_buffers();

    encoder.bind(0, partials);
    encoder.bind(1, out);
    encoder.set_u32x4(2, [rows_u32, out_u32, k_splits_u32, out_stride_u32]);
    encoder.dispatch_threadgroups(
        BF16_SPLITK_REDUCE_KERNEL,
        total.div_ceil(4),
        1,
        BF16_SPLITK_LANES,
    )?;
    Ok(())
}

/// Minimum row count routed to [`BF16_TENSOR_KERNEL`] / [`BF16_MMA_KERNEL`]
/// inside [`encode_bf16_tile_matmul`].
pub const BF16_MMA_MIN_ROWS: usize = 32;

/// Bind and dispatch [`BF16_MMA_KERNEL`] directly (`64x64x32` `simdgroup_half8x8`
/// with FP32 accumulation, handling arbitrary unaligned `M`, `N`, and `K` tails).
pub fn encode_bf16_matmul_mma(
    encoder: &Encoder<'_>,
    shape: Bf16TileShape,
    x: &Buffer,
    weight: &Buffer,
    out: &Buffer,
) -> Result<(), Bf16TileError> {
    shape.revalidate()?;
    if x.len() < shape.input_bytes()? {
        return Err(Bf16TileError::BufferTooSmall {
            argument: "x",
            needed: shape.input_bytes()?,
            available: x.len(),
        });
    }
    if weight.len() < shape.weight_needed_bytes()? {
        return Err(Bf16TileError::BufferTooSmall {
            argument: "weight",
            needed: shape.weight_needed_bytes()?,
            available: weight.len(),
        });
    }
    if out.len() < shape.output_bytes()? {
        return Err(Bf16TileError::BufferTooSmall {
            argument: "out",
            needed: shape.output_bytes()?,
            available: out.len(),
        });
    }
    encoder.bind(0, x);
    encoder.bind_at(1, weight, shape.weight_byte_offset);
    encoder.bind(2, out);
    encoder.set_u32x4(
        3,
        [
            shape.rows as u32,
            shape.out_features as u32,
            shape.in_features as u32,
            shape.out_features as u32,
        ],
    );
    encoder.dispatch_threadgroups(
        BF16_MMA_KERNEL,
        shape.out_features.div_ceil(64),
        shape.rows.div_ceil(64),
        BF16_MMA_LANES,
    )?;
    Ok(())
}

/// Bind and dispatch every pass of the tiled bfloat16 matmul.
///
/// `partial` is the one `[out_features, tiles, BF16_TILE_ROW_BUDGET]` float32
/// scratch all passes share. Every buffer is checked against the shape before
/// anything is bound, so a shape whose sizes do not fit is refused here rather
/// than dispatched and read past.
///
/// For `shape.rows >= 32`, routes to Apple10 Metal 4 `bf16_matmul_tensor`
/// (reusing `partial` as 64-row-padded BF16 activation scratch in chunks that
/// fit without extra allocation) or to `bf16_matmul_mma` (`simdgroup_matrix`)
/// on Apple7–Apple9.
pub fn encode_bf16_tile_matmul(
    encoder: &Encoder<'_>,
    shape: Bf16TileShape,
    x: &Buffer,
    weight: &Buffer,
    partial: &Buffer,
    out: &Buffer,
) -> Result<(), Bf16TileError> {
    // First. The shape's fields are public, so this one may have come from a
    // struct literal, and everything below assumes it is a shape `new` accepts:
    // the byte products overflow without `?`, and `pass_plan()` allocates a
    // vector with one entry per 64 rows, which for a huge row count is a large
    // allocation driven entirely by an unverified number.
    shape.revalidate()?;
    let check = |argument: &'static str, needed: usize, buffer: &Buffer| {
        let available = buffer.len();
        if available < needed {
            return Err(Bf16TileError::BufferTooSmall {
                argument,
                needed,
                available,
            });
        }
        Ok(())
    };
    check("x", shape.input_bytes()?, x)?;
    // The weight buffer is read at `shape.weight_byte_offset`, so the
    // refusal checks `weight_byte_offset + weight_bytes()` — a short
    // buffer with a large offset is refused by name here, the same way
    // the bias seam refuses `bias_byte_offset + bias_bytes()` at
    // `encode_vision_bias`. The arithmetic is checked so a wraparound
    // is reported as `Overflow`, not as a satisfied comparison. The
    // computation lives on `Bf16TileShape::weight_needed_bytes` so the
    // bounds check is reusable and the regression钉测族 covers the seam.
    check("weight", shape.weight_needed_bytes()?, weight)?;
    check("partial", shape.partial_bytes()?, partial)?;
    check("out", shape.output_bytes()?, out)?;

    if shape.rows >= BF16_MMA_MIN_ROWS {
        if encoder.device().supports_bf16_tensor_matmul() && shape.in_features.is_multiple_of(16) {
            let row_bytes_bf16 = shape.in_features * 2;
            let max_padded_rows = (partial.len() / row_bytes_bf16 / 64) * 64;
            if max_padded_rows >= 64 {
                let mut row_offset = 0usize;
                while row_offset < shape.rows {
                    let chunk_rows = (shape.rows - row_offset).min(max_padded_rows);
                    let padded_rows = chunk_rows.div_ceil(64) * 64;
                    encode_f32_to_bf16_at(
                        encoder,
                        x,
                        row_offset * shape.in_features * 4,
                        partial,
                        chunk_rows,
                        shape.in_features,
                    )?;
                    encoder.bind(0, partial);
                    encoder.bind_at(1, weight, shape.weight_byte_offset);
                    encoder.bind_at(2, out, row_offset * shape.out_features * 4);
                    encoder.set_u32x4(
                        3,
                        [
                            chunk_rows as u32,
                            shape.out_features as u32,
                            shape.in_features as u32,
                            shape.out_features as u32,
                        ],
                    );
                    encoder.dispatch_threadgroups(
                        BF16_TENSOR_KERNEL,
                        shape.out_features.div_ceil(64),
                        padded_rows / 64,
                        Q4_TENSOR_LANES,
                    )?;
                    row_offset += chunk_rows;
                }
                return Ok(());
            }
        }
        if encoder.device().supports_bf16_mma() {
            return encode_bf16_matmul_mma(encoder, shape, x, weight, out);
        }
    }

    let partial_dims = shape.partial_config()?;
    let reduce_dims = shape.reduce_config()?;
    // The weight buffer is read at `shape.weight_byte_offset`. The fused QKV
    // weight binds the same buffer three times at three offsets; everything
    // else uses the default 0.
    let weight_offset = shape.weight_byte_offset;

    for (row_offset, rows_here) in shape.pass_plan() {
        encoder.bind(0, x);
        encoder.bind_at(1, weight, weight_offset);
        encoder.bind(2, partial);
        encoder.set_u32x4(3, partial_dims);
        encoder.set_u32(4, row_offset as u32);
        // One threadgroup per (output row, weight tile), and every threadgroup is
        // full, which is what lets the kernel barrier inside it.
        encoder.dispatch_threadgroups(
            BF16_TILE_PARTIAL_KERNEL,
            shape.out_features,
            shape.tiles(),
            BF16_TILE_LANES,
        )?;

        encoder.bind(0, partial);
        encoder.bind(1, out);
        encoder.set_u32x4(2, reduce_dims);
        encoder.set_u32(3, row_offset as u32);
        encoder.dispatch(BF16_TILE_REDUCE_KERNEL, shape.out_features, rows_here, 1)?;
    }
    Ok(())
}

/// Dispatch three BF16 projections (`Q`, `K`, `V`) sharing one `x` activation
/// buffer and one `partial` scratch buffer.
///
/// On Apple10 Metal 4 TensorOps (`rows >= 32`), converts `x` (`FP32 -> BF16`)
/// into `partial` **once** per row chunk instead of three times per block.
#[allow(clippy::too_many_arguments)]
pub fn encode_bf16_tile_matmul_qkv3(
    encoder: &Encoder<'_>,
    shapes: [Bf16TileShape; 3],
    x: &Buffer,
    weight: &Buffer,
    partial: &Buffer,
    outs: [&Buffer; 3],
) -> Result<(), Bf16TileError> {
    let rows = shapes[0].rows;
    let in_features = shapes[0].in_features;
    let shared_shape = shapes[1].rows == rows
        && shapes[2].rows == rows
        && shapes[1].in_features == in_features
        && shapes[2].in_features == in_features;
    if shared_shape
        && rows >= BF16_MMA_MIN_ROWS
        && encoder.device().supports_bf16_tensor_matmul()
        && in_features.is_multiple_of(16)
    {
        for (arm, shape) in shapes.iter().enumerate() {
            shape.revalidate()?;
            if x.len() < shape.input_bytes()? {
                return Err(Bf16TileError::BufferTooSmall {
                    argument: "x",
                    needed: shape.input_bytes()?,
                    available: x.len(),
                });
            }
            if weight.len() < shape.weight_needed_bytes()? {
                return Err(Bf16TileError::BufferTooSmall {
                    argument: "weight",
                    needed: shape.weight_needed_bytes()?,
                    available: weight.len(),
                });
            }
            if partial.len() < shape.partial_bytes()? {
                return Err(Bf16TileError::BufferTooSmall {
                    argument: "partial",
                    needed: shape.partial_bytes()?,
                    available: partial.len(),
                });
            }
            if outs[arm].len() < shape.output_bytes()? {
                return Err(Bf16TileError::BufferTooSmall {
                    argument: "out",
                    needed: shape.output_bytes()?,
                    available: outs[arm].len(),
                });
            }
        }
        let row_bytes_bf16 = in_features * 2;
        let max_padded_rows = (partial.len() / row_bytes_bf16 / 64) * 64;
        if max_padded_rows >= 64 {
            let mut row_offset = 0usize;
            while row_offset < rows {
                let chunk_rows = (rows - row_offset).min(max_padded_rows);
                let padded_rows = chunk_rows.div_ceil(64) * 64;
                encode_f32_to_bf16_at(
                    encoder,
                    x,
                    row_offset * in_features * 4,
                    partial,
                    chunk_rows,
                    in_features,
                )?;
                for (arm, shape) in shapes.iter().enumerate() {
                    encoder.bind(0, partial);
                    encoder.bind_at(1, weight, shape.weight_byte_offset);
                    encoder.bind_at(2, outs[arm], row_offset * shape.out_features * 4);
                    encoder.set_u32x4(
                        3,
                        [
                            chunk_rows as u32,
                            shape.out_features as u32,
                            in_features as u32,
                            shape.out_features as u32,
                        ],
                    );
                    encoder.dispatch_threadgroups(
                        BF16_TENSOR_KERNEL,
                        shape.out_features.div_ceil(64),
                        padded_rows / 64,
                        Q4_TENSOR_LANES,
                    )?;
                }
                row_offset += chunk_rows;
            }
            return Ok(());
        }
    }
    for (arm, shape) in shapes.into_iter().enumerate() {
        encode_bf16_tile_matmul(encoder, shape, x, weight, partial, outs[arm])?;
    }
    Ok(())
}

#[cfg(test)]
mod range_tests {
    use super::{GpuError, Range};

    /// The rule this predicate exists to enforce, exercised without a device:
    /// a range that overflows its own sum must be refused even when the wrapped
    /// value would pass an ordinary bounds comparison.
    #[test]
    fn refuses_a_range_whose_end_overflows() {
        let error = Range::check(usize::MAX, 2, usize::MAX).expect_err("the sum overflows");
        assert!(
            matches!(
                error,
                GpuError::RangeOutOfBounds {
                    offset: usize::MAX,
                    len: 2,
                    ..
                }
            ),
            "got {error:?}"
        );
    }

    /// The wrapped sum of `usize::MAX + 1` is zero, which is inside any
    /// allocation, so a check written as a plain comparison would accept a range
    /// that points nowhere. The rule has to refuse before the wrap.
    #[test]
    fn refuses_a_range_the_wrapped_sum_would_accept() {
        let wrapped = usize::MAX.wrapping_add(1);
        assert_eq!(wrapped, 0, "the premise of this case is the wrap");
        assert!(
            Range::check(usize::MAX, 1, 4096).is_err(),
            "a range that overflows must not pass the wrapped bounds test"
        );
    }

    /// The other half of the rule: a range that genuinely leaves the allocation
    /// is refused, and the error carries the three numbers needed to see why.
    #[test]
    fn refuses_a_range_past_the_end_and_names_the_three_numbers() {
        let error = Range::check(30, 11, 40).expect_err("30 + 11 leaves a 40 byte allocation");
        assert!(
            matches!(
                error,
                GpuError::RangeOutOfBounds {
                    offset: 30,
                    len: 11,
                    available: 40
                }
            ),
            "got {error:?}"
        );
    }

    /// One byte past the end is still out of bounds, so a caller cannot read
    /// the first byte of the next allocation by asking for a length one too
    /// large.
    #[test]
    fn refuses_a_single_byte_past_the_end() {
        assert!(Range::check(0, 41, 40).is_err());
        assert!(Range::check(41, 0, 40).is_err());
    }

    /// A range that ends exactly at the end is the last in-bounds range, and a
    /// range that ends one byte earlier is the ordinary case.
    #[test]
    fn accepts_a_range_that_ends_exactly_at_the_end() {
        let exact = Range::check(0, 40, 40).expect("the whole allocation is in bounds");
        assert_eq!(exact.start(), 0);
        assert_eq!(exact.end(), 40);
        assert_eq!(exact.len(), 40);
        assert!(!exact.is_empty());

        let tail = Range::check(24, 16, 40).expect("the last sixteen bytes are in bounds");
        assert_eq!(tail.start(), 24);
        assert_eq!(tail.len(), 16);
    }

    /// An empty range is in bounds at any offset up to and including the end.
    /// The empty-at-the-end case is the one a kernel that dispatches zero
    /// threads produces, and it has to be accepted rather than refused.
    #[test]
    fn accepts_an_empty_range_anywhere_including_the_end() {
        for offset in [0, 1, 39, 40] {
            let range = Range::check(offset, 0, 40).expect("an empty range fits anywhere");
            assert!(range.is_empty());
            assert_eq!(range.len(), 0);
            assert_eq!(range.start(), offset);
            assert_eq!(range.end(), offset);
        }
    }

    /// An empty buffer accepts only its own single offset, which is what makes
    /// an empty allocation a legal thing to hand to this predicate at all.
    #[test]
    fn an_empty_allocation_accepts_only_offset_zero() {
        assert!(Range::check(0, 0, 0).expect("nothing to read").is_empty());
        assert!(Range::check(1, 0, 0).is_err());
        assert!(Range::check(0, 1, 0).is_err());
    }
}

/// The routing rule and the traffic model, exercised without a device.
///
/// Every assertion here is a shape or a byte count. Nothing in this module runs
/// on a GPU, and none of it says which path is faster.
#[cfg(test)]
mod few_row_tests {
    use super::{
        affine4_route, affine4_weight_traffic, Affine4Route, FewRowError, FewRowShape,
        FEW_ROW_BUDGETED_ROWS, FEW_ROW_TILE_VALUES, Q4_GROUP,
    };

    /// A row count the few-row path refuses, with both numbers named so the
    /// caller can tell a deliberate route to the one-row kernel from a bug.
    #[test]
    fn refuses_one_row_and_names_the_threshold() {
        assert!(matches!(
            FewRowShape::new(1, FEW_ROW_TILE_VALUES, 4).expect_err("one row is the one-row path"),
            FewRowError::SingleRow
        ));

        assert!(matches!(
            FewRowShape::new(
                FEW_ROW_BUDGETED_ROWS + 1,
                FEW_ROW_TILE_VALUES,
                4
            )
            .expect_err("one row past the budget"),
            FewRowError::TooManyRows {
                rows,
                budget
            } if rows == FEW_ROW_BUDGETED_ROWS + 1 && budget == FEW_ROW_BUDGETED_ROWS
        ));
    }

    /// Two rows is the smallest block the path serves, and it has to be accepted:
    /// a one-row refusal that also refused two rows would leave the path with no
    /// smallest case and no way to tell the two refusals apart.
    #[test]
    fn accepts_the_smallest_block_it_serves() {
        let shape =
            FewRowShape::new(2, FEW_ROW_TILE_VALUES, 4).expect("two rows is the smallest block");
        assert_eq!(shape.rows, 2);
    }

    /// The refusal list gets an input it must reject before it can be trusted, so
    /// each guard is fed an input that exercises it.
    #[test]
    fn each_guard_rejects_the_input_it_exists_for() {
        assert!(matches!(
            FewRowShape::new(0, FEW_ROW_TILE_VALUES, 4).expect_err("zero rows"),
            FewRowError::Zero { field: "rows" }
        ));
        assert!(matches!(
            FewRowShape::new(2, 0, 4).expect_err("zero in_features"),
            FewRowError::Zero {
                field: "in_features"
            }
        ));
        assert!(matches!(
            FewRowShape::new(2, FEW_ROW_TILE_VALUES, 0).expect_err("zero out_features"),
            FewRowError::Zero {
                field: "out_features"
            }
        ));
        // 65 is one value past a whole group, so the last channel has no scale.
        assert!(matches!(
            FewRowShape::new(2, Q4_GROUP + 1, 4).expect_err("65 does not tile into groups"),
            FewRowError::NotGrouped { in_features } if in_features == Q4_GROUP + 1
        ));
    }

    /// Grouping is not tiling, and the two are separate refusals.
    ///
    /// A width that is a whole number of 64-value groups but not a whole number
    /// of 256-value tiles is the input that distinguishes them: it passes the
    /// group check, so if the tile check were missing it would be accepted and
    /// the last tile's lanes would read past the row. This is the width the
    /// kernel's index arithmetic is written against, so the case is fed here
    /// rather than only the ones a real model happens to use.
    #[test]
    fn a_grouped_width_that_does_not_tile_is_refused_by_name() {
        assert_eq!(Q4_GROUP * 6, 384);
        assert_eq!(384 % FEW_ROW_TILE_VALUES, 128);
        assert!(matches!(
            FewRowShape::new(2, 384, 4).expect_err("384 groups cleanly but is 1.5 tiles"),
            FewRowError::NotTiled { in_features } if in_features == 384
        ));
        // The message names the width and the tile it would need.
        let message = FewRowShape::new(2, 384, 4)
            .expect_err("384 is not a whole number of tiles")
            .to_string();
        assert!(message.contains("384"), "{message}");
        assert!(
            message.contains(&FEW_ROW_TILE_VALUES.to_string()),
            "{message}"
        );
        // One tile either side of it is fine, so the guard is the tile and not
        // some nearby threshold.
        assert!(FewRowShape::new(2, FEW_ROW_TILE_VALUES, 4).is_ok());
        assert!(FewRowShape::new(2, FEW_ROW_TILE_VALUES * 2, 4).is_ok());
    }

    /// The tile count is the input width over the tile the kernel loads, and it
    /// has to divide so a tile is always whole. An input that is not a whole
    /// number of tiles is a bug in whoever formed the shape, and the tile count
    /// silently dropping the remainder is how it would show up.
    #[test]
    fn tile_count_is_the_input_over_the_whole_tile() {
        let shape = FewRowShape::new(4, FEW_ROW_TILE_VALUES * 2, 8).expect("two whole tiles");
        assert_eq!(FEW_ROW_TILE_VALUES, 256);
        assert_eq!(shape.tiles(), 2);
    }

    /// The kernel's grid is one threadgroup per output row per tile, so the
    /// partial scratch is exactly that many entries times the rows.
    #[test]
    fn partial_scratch_is_one_entry_per_row_tile_pair() {
        let shape = FewRowShape::new(4, FEW_ROW_TILE_VALUES, 6).expect("one whole tile");
        assert_eq!(shape.tiles(), 1);
        assert_eq!(
            shape.partial_bytes(),
            shape.out_features * shape.tiles() * shape.rows * 4
        );
        assert_eq!(shape.output_bytes(), shape.rows * shape.out_features * 4);
    }

    /// The traffic model has to show the reuse it claims, in the unit its
    /// documents.
    ///
    /// Both figures are for the whole block, so the difference between them is
    /// the block's row count and nothing else. A model that divided by the tile
    /// count instead would report a fall with the tile count, which is not what
    /// either kernel does: tiles only decide how the few-row path is spread
    /// over threadgroups.
    #[test]
    fn traffic_is_whole_block_bytes_and_differs_by_the_row_count() {
        let wide = FewRowShape::new(8, FEW_ROW_TILE_VALUES * 4, 4).expect("four tiles");
        let matrix = (wide.out_features * (wide.in_features / 8) * 4) as u64
            + (wide.group_bytes() * 2) as u64;
        let traffic = affine4_weight_traffic(&wide);
        assert_eq!(traffic.one_row_block, matrix * wide.rows as u64);
        assert_eq!(traffic.few_row_block, matrix);
        assert_eq!(
            traffic.one_row_block,
            traffic.few_row_block * wide.rows as u64
        );
    }

    /// Adding rows costs the one-row kernel the whole weight again and costs the
    /// few-row path nothing. That is the whole reason the path exists; if this
    /// stopped holding, the reuse would be gone.
    #[test]
    fn traffic_falls_with_the_row_count_only_for_the_one_row_kernel() {
        let mut few_row: Option<u64> = None;
        let mut previous_one_row = 0;
        for rows in 2..=8 {
            let shape = FewRowShape::new(rows, FEW_ROW_TILE_VALUES, 4).expect("one whole tile");
            let traffic = affine4_weight_traffic(&shape);
            match few_row {
                None => few_row = Some(traffic.few_row_block),
                Some(previous) => assert_eq!(
                    traffic.few_row_block, previous,
                    "adding a row changed the few-row whole-block traffic"
                ),
            }
            assert!(traffic.one_row_block > 0);
            if rows > 2 {
                assert!(
                    traffic.one_row_block > previous_one_row,
                    "adding a row did not raise the one-row whole-block traffic"
                );
            }
            previous_one_row = traffic.one_row_block;
        }
        assert!(few_row.expect("the loop ran") > 0);
    }

    /// More tiles widens the matrix, and both figures follow it.
    ///
    /// The old model divided the weight by the tile count, so widening the input
    /// made the few-row figure *fall*. That is the shape of the claim the
    /// coordinator rejected: amortising over tiles and amortising over rows are
    /// different things, and only the second is what the kernel does. Here the
    /// few-row figure rises with the matrix and the ratio between the two paths
    /// stays at the row count.
    #[test]
    fn tile_count_does_not_amortise_either_traffic_figure() {
        let tile = FEW_ROW_TILE_VALUES;
        let one = affine4_weight_traffic(&FewRowShape::new(8, tile, 4).expect("one tile"));
        let eight = affine4_weight_traffic(&FewRowShape::new(8, tile * 8, 4).expect("eight tiles"));
        // Eight tiles of an eight-times-wider input is eight times the matrix.
        assert_eq!(eight.one_row_block, one.one_row_block * 8);
        assert_eq!(eight.few_row_block, one.few_row_block * 8);
        // And the two paths still differ by the row count alone.
        assert_eq!(one.one_row_block, one.few_row_block * 8);
        assert_eq!(eight.one_row_block, eight.few_row_block * 8);
    }

    /// Routing is a statement about the shape, not about speed. The only claim
    /// it may make is which path a row count and width take.
    ///
    /// A single-row replay and an ordinary prefill are the calls that must keep
    /// reaching the one-row kernel, so both are named here rather than only the
    /// narrow refusals.
    #[test]
    fn routing_sends_one_row_prefill_and_untiled_widths_to_the_one_row_kernel() {
        let tile = FEW_ROW_TILE_VALUES;
        assert!(matches!(affine4_route(1, tile), Affine4Route::OneRow));
        assert!(matches!(affine4_route(0, tile), Affine4Route::OneRow));
        assert!(matches!(
            affine4_route(FEW_ROW_BUDGETED_ROWS + 1, tile),
            Affine4Route::OneRowOverBudget { budget } if budget == FEW_ROW_BUDGETED_ROWS
        ));
        // A prefill is many rows and is not a shape the few-row path serves.
        assert!(matches!(
            affine4_route(512, tile),
            Affine4Route::OneRowOverBudget { .. }
        ));
        // A width that groups but does not tile is refused for its width, not for
        // its row count, so a caller can tell the two apart.
        assert!(matches!(
            affine4_route(4, 384),
            Affine4Route::OneRowNotTiled { in_features } if in_features == 384
        ));
        assert!(matches!(affine4_route(2, tile), Affine4Route::FewRow));
        assert!(matches!(
            affine4_route(FEW_ROW_BUDGETED_ROWS, tile),
            Affine4Route::FewRow
        ));
    }
}

// ---------------------------------------------------------------------------
// The visual tower's primitives
// ---------------------------------------------------------------------------

/// `vision_layer_norm`, the visual norms.
pub const VISION_LAYER_NORM_KERNEL: &str = "vision_layer_norm";
/// `vision_layer_norm_bf16`, fused LayerNorm writing 64-row-padded BF16 output.
pub const VISION_LAYER_NORM_BF16_KERNEL: &str = "vision_layer_norm_bf16";
/// `vision_qkv_rope_bf16`, fused 2D axial RoPE + head-major BF16 Q/K/V scatter.
pub const VISION_QKV_ROPE_BF16_KERNEL: &str = "vision_qkv_rope_bf16";
/// `vision_qkv_rope_interleaved_bf16`, fused interleaved-pair 2D axial RoPE + BF16 Q/K/V scatter.
pub const VISION_QKV_ROPE_INTERLEAVED_BF16_KERNEL: &str = "vision_qkv_rope_interleaved_bf16";
/// `vision_axial_rope_interleaved`, FP32 interleaved-pair 2D axial RoPE.
pub const VISION_AXIAL_ROPE_INTERLEAVED_KERNEL: &str = "vision_axial_rope_interleaved";
/// `vision_scaled_residual_add`, per-channel FP32 LayerScale residual add.
pub const VISION_SCALED_RESIDUAL_ADD_KERNEL: &str = "vision_scaled_residual_add";
/// `vision_qkv_rope_precomp_bf16`, fused 2D axial RoPE + head-major BF16 Q/K/V scatter
/// consuming precomputed `[rows, half_dim]` cos/sin tables.
pub const VISION_QKV_ROPE_PRECOMP_BF16_KERNEL: &str = "vision_qkv_rope_precomp_bf16";
/// `vision_patchify_bf16`, GPU uint8 RGB to merge-group-major BF16 patch tensor.
pub const VISION_PATCHIFY_BF16_KERNEL: &str = "vision_patchify_bf16";
/// `vision_prepare_positions_f32`, GPU bilinear position interpolation + RoPE cos/sin precompute.
pub const VISION_PREPARE_POSITIONS_F32_KERNEL: &str = "vision_prepare_positions_f32";

/// Metal 4 `nn_vision_tensor` (`BM=64, BN=128, BK=128`) BF16 projection + bias -> BF16.
pub const VISION_BF16_TENSOR_BIAS_BF16_KERNEL: &str = "vision_bf16_matmul_tensor_bias_bf16";
/// Metal 4 `nn_vision_tensor` (`BM=64, BN=128, BK=128`) BF16 projection + bias -> FP32.
pub const VISION_BF16_TENSOR_BIAS_F32_KERNEL: &str = "vision_bf16_matmul_tensor_bias_f32";
/// Metal 4 `nn_vision_tensor` (`BM=64, BN=128, BK=128`) BF16 projection + bias + residual -> FP32.
pub const VISION_BF16_TENSOR_BIAS_RESIDUAL_F32_KERNEL: &str =
    "vision_bf16_matmul_tensor_bias_residual_f32";
/// Metal 4 `nn_vision_tensor` (`BM=64, BN=128, BK=128`) BF16 projection + bias + GELU_tanh -> BF16.
pub const VISION_BF16_TENSOR_BIAS_GELU_TANH_BF16_KERNEL: &str =
    "vision_bf16_matmul_tensor_bias_gelu_tanh_bf16";
/// Metal 4 `nn_vision_tensor` (`BM=64, BN=128, BK=128`) BF16 projection + bias + GELU_erf -> BF16.
pub const VISION_BF16_TENSOR_BIAS_GELU_ERF_BF16_KERNEL: &str =
    "vision_bf16_matmul_tensor_bias_gelu_erf_bf16";

/// Fast Metal 4 bidirectional FlashAttention-2 (`head_dim = 64`).
pub const VISION_SEG_ATTENTION_TENSOR_FAST_D64_KERNEL: &str =
    "vision_seg_attention_tensor_fast_d64";
/// Fast Metal 4 bidirectional FlashAttention-2 (`head_dim = 72`, `DQ = 80`).
pub const VISION_SEG_ATTENTION_TENSOR_FAST_D72_KERNEL: &str =
    "vision_seg_attention_tensor_fast_d72";

/// All Metal 4 kernels linked from `nn_vision_tensor.metal` into `genie-tensor.metallib`.
pub const VISION_TENSOR_KERNELS: &[&str] = &[
    VISION_BF16_TENSOR_BIAS_BF16_KERNEL,
    VISION_BF16_TENSOR_BIAS_F32_KERNEL,
    VISION_BF16_TENSOR_BIAS_RESIDUAL_F32_KERNEL,
    VISION_BF16_TENSOR_BIAS_GELU_TANH_BF16_KERNEL,
    VISION_BF16_TENSOR_BIAS_GELU_ERF_BF16_KERNEL,
    VISION_SEG_ATTENTION_TENSOR_FAST_D64_KERNEL,
    VISION_SEG_ATTENTION_TENSOR_FAST_D72_KERNEL,
];

fn vision_seg_attention_tensor_fast_kernel(head_dim: usize) -> Option<(&'static str, usize)> {
    match head_dim {
        64 => Some((VISION_SEG_ATTENTION_TENSOR_FAST_D64_KERNEL, 64)),
        72 => Some((VISION_SEG_ATTENTION_TENSOR_FAST_D72_KERNEL, 80)),
        _ => None,
    }
}
/// `vision_gelu_exact`, the merger's activation.
pub const VISION_GELU_EXACT_KERNEL: &str = "vision_gelu_exact";
/// `vision_gelu_tanh`, the block MLP's activation.
pub const VISION_GELU_TANH_KERNEL: &str = "vision_gelu_tanh";
/// `vision_axial_rope`, the tower's full-head 2D axial rotary.
pub const VISION_AXIAL_ROPE_KERNEL: &str = "vision_axial_rope";
/// `vision_seg_attention`, full bidirectional attention inside a segment.
pub const VISION_SEG_ATTENTION_KERNEL: &str = "vision_seg_attention";

/// Metal 4 `mpp::tensor_ops::matmul2d` bidirectional FlashAttention-2 specializations.
pub const VISION_SEG_ATTENTION_TENSOR_KERNELS: &[&str] = &[
    "vision_seg_attention_tensor_d64",
    "vision_seg_attention_tensor_d72",
];

fn vision_seg_attention_tensor_kernel(head_dim: usize) -> Option<(&'static str, usize)> {
    match head_dim {
        64 => Some(("vision_seg_attention_tensor_d64", 64)),
        72 => Some(("vision_seg_attention_tensor_d72", 80)),
        _ => None,
    }
}

/// `simdgroup_half8x8` FlashAttention-2 specializations for bidirectional
/// segment attention (`rows >= 64`, `head_dim in {64, 72, 80, 96, 128}`).
pub const VISION_SEG_ATTENTION_MMA_KERNELS: &[&str] = &[
    "vision_seg_attention_mma_d64",
    "vision_seg_attention_mma_d72",
    "vision_seg_attention_mma_d80",
    "vision_seg_attention_mma_d96",
    "vision_seg_attention_mma_d128",
];

fn vision_seg_attention_mma_kernel(head_dim: usize) -> Option<&'static str> {
    match head_dim {
        64 => Some("vision_seg_attention_mma_d64"),
        72 => Some("vision_seg_attention_mma_d72"),
        80 => Some("vision_seg_attention_mma_d80"),
        96 => Some("vision_seg_attention_mma_d96"),
        128 => Some("vision_seg_attention_mma_d128"),
        _ => None,
    }
}
/// `vision_bias`, row-broadcast bias add over a `[rows, cols]` f32 tensor.
pub const VISION_BIAS_KERNEL: &str = "vision_bias";

/// The visual norms' epsilon, pinned by F4 at `1e-6`.
///
/// It is a constant because every visual norm uses it, and a constant is what
/// stops the two conventions from drifting: the text path's RMSNorm has its own
/// epsilon and its `1 + w` rule, neither of which applies here.
pub const VISION_NORM_EPS: f32 = 1e-6;

/// The axial rotary's `theta`, pinned by the checkpoint configuration at 10000.0.
///
/// This is the tower's rotary, not the decoder's: F1 records `rope_theta` 10000.0
/// with `rope_type` "axial", while the decoder runs `rope_theta` 10000000 with a
/// partial rotary factor of 0.25.
pub const VISION_ROPE_THETA: f32 = 10000.0;

/// The widest row one `vision_layer_norm` lane will normalise.
///
/// The visual norms are 1152 wide, and the merger norm is 1152 before the merge,
/// so 1152 is the real figure and the cap is set above it rather than at it. The
/// cap exists because the kernel holds a whole row in one lane: a width past this
/// is refused here, named, rather than dispatched into a lane that cannot finish
/// it in registers.
pub const VISION_MERGER_WIDTH: usize = 8192;

/// The tower's hidden width, 1152.
pub const VISION_HIDDEN: usize = 1152;

/// What a vision primitive could refuse.
///
/// This is the same five refusals [`Bf16TileError`] carries, plus two the visual
/// kernels need: a head width the axial rotary cannot split, and a `cu_seqlens`
/// that does not describe the rows it was passed with. They are one enum rather
/// than five so that a caller composing several primitives handles one type.
// Only `Debug`: the enum carries a `GpuError`, so it cannot be `Clone` or `Eq`
// any more than [`FewRowError`] can. Callers match on it rather than compare it.
#[derive(Debug)]
pub enum VisionError {
    /// A dimension was zero.
    Zero {
        /// Which dimension was zero.
        field: &'static str,
    },
    /// A byte or offset product does not fit this platform's `usize`.
    DimOverflow {
        /// Which product overflowed.
        field: &'static str,
    },
    /// A value that reaches a shader `uint` argument does not fit it.
    NotRepresentable {
        /// Which value did not fit.
        field: &'static str,
        /// The value that was asked for.
        value: u64,
    },
    /// A normalised row is wider than one lane can hold.
    WidthOutOfRange {
        /// The width that was asked for.
        width: usize,
        /// The widest width the kernel accepts.
        limit: usize,
    },
    /// A head width the axial rotary cannot split into whole pairs per half.
    HeadDimUnsupported {
        /// The head dimension that was asked for.
        head_dim: usize,
    },
    /// `cu_seqlens` does not describe the rows it was passed with.
    SegmentsInvalid {
        /// What is wrong with it, in one clause.
        reason: &'static str,
    },
    /// A buffer is too small for the shape it was passed to.
    BufferTooSmall {
        /// The argument the buffer is bound to.
        argument: &'static str,
        /// The bytes the shape needs.
        needed: usize,
        /// The bytes the buffer has.
        available: usize,
    },
    /// A device call failed while the shape was fine.
    Gpu(GpuError),
}

impl std::fmt::Display for VisionError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Zero { field } => {
                write!(formatter, "{field} must be greater than zero, got zero")
            }
            Self::DimOverflow { field } => write!(
                formatter,
                "the byte count derived from {field} does not fit this platform's usize"
            ),
            Self::NotRepresentable { field, value } => write!(
                formatter,
                "{field} is {value}, which does not fit the 32-bit shader argument it is bound as"
            ),
            Self::WidthOutOfRange { width, limit } => write!(
                formatter,
                "a normalised row of {width} is past the {limit} one lane can hold"
            ),
            Self::HeadDimUnsupported { head_dim } => write!(
                formatter,
                "a head dimension of {head_dim} does not split into whole rotation pairs per half"
            ),
            Self::SegmentsInvalid { reason } => {
                write!(formatter, "cu_seqlens is not usable: {reason}")
            }
            Self::BufferTooSmall {
                argument,
                needed,
                available,
            } => write!(
                formatter,
                "{argument} needs {needed} bytes for this shape, buffer holds {available}"
            ),
            Self::Gpu(error) => write!(formatter, "{error}"),
        }
    }
}

impl std::error::Error for VisionError {}

impl From<GpuError> for VisionError {
    fn from(error: GpuError) -> Self {
        Self::Gpu(error)
    }
}

/// Reject a zero or non-`u32` dimension, in the order the kernels read them.
fn vision_dimension(field: &'static str, value: usize) -> Result<u32, VisionError> {
    if value == 0 {
        return Err(VisionError::Zero { field });
    }
    u32::try_from(value).map_err(|_| VisionError::NotRepresentable {
        field,
        value: value as u64,
    })
}

/// The largest element count whose last index still fits a shader `uint`.
///
/// `u32::MAX + 1` elements put the final valid index exactly at `u32::MAX`, so
/// that is the count past which the shader cannot address the tensor.
const VISION_SHADER_ELEMENT_LIMIT: usize = u32::MAX as usize + 1;

/// Reject a `[rows, heads, head_dim]` shape the vision shaders cannot address.
///
/// `vision_axial_rope` and `vision_seg_attention` both compute, in 32-bit
/// `uint`: a row stride `heads * head_dim`, and an element offset
/// `row * stride + head * head_dim`. **Two** separate products can leave the
/// range, and they fail at different shapes, so both are checked:
///
/// 1. the stride itself, which is the tighter bound whenever `rows` is small. A
///    shape of one row, `1 << 30` heads and width 4 has `2^32` float elements —
///    16 GiB, which every host `usize` byte check accepts — yet its stride is
///    exactly `2^32` and wraps to **zero** in the shader, so every row would
///    read the head at offset zero;
/// 2. the last element the kernel touches, `rows * heads * head_dim - 1`, which
///    is what `row * stride` overflows on for a wide, shallow shape.
///
/// Neither is visible to the host byte arithmetic: on 64-bit `usize` both are
/// ordinary products that fit. Rejecting here means the caller learns before a
/// buffer is allocated or a dispatch is encoded, rather than after the GPU has
/// quietly read the wrong addresses.
fn vision_check_shader_range(
    rows: usize,
    heads: usize,
    head_dim: usize,
) -> Result<(), VisionError> {
    let stride = heads
        .checked_mul(head_dim)
        .ok_or(VisionError::DimOverflow { field: "heads" })?;
    if stride > u32::MAX as usize {
        return Err(VisionError::NotRepresentable {
            field: "the row stride heads * head_dim",
            value: stride as u64,
        });
    }
    let elements = rows
        .checked_mul(stride)
        .ok_or(VisionError::DimOverflow { field: "rows" })?;
    if elements > VISION_SHADER_ELEMENT_LIMIT {
        return Err(VisionError::NotRepresentable {
            field: "the element range rows * heads * head_dim",
            value: elements as u64,
        });
    }
    Ok(())
}

/// The shape of a block of rows through one visual norm.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VisionNormShape {
    /// Rows in the block.
    pub rows: usize,
    /// Width of the normalised dimension. 1152 for every visual norm.
    pub width: usize,
}

impl VisionNormShape {
    /// Check the shape.
    ///
    /// The width cap is the kernel's own limit: the whole row lives in one lane,
    /// so a width past [`VISION_MERGER_WIDTH`] is refused by name here rather than
    /// dispatched. 1152 is well inside it.
    ///
    /// `vision_layer_norm` addresses its row as `x + row * width` in 32-bit
    /// `uint`, so the element range is bounded separately from the byte count.
    /// There is no second product to check here the way the rotary and attention
    /// shapes have one: the width cap already holds `width` at or below `2^13`, so
    /// `row * width` is always below the range that `rows * width` itself sets.
    pub fn new(rows: usize, width: usize) -> Result<Self, VisionError> {
        vision_dimension("rows", rows)?;
        vision_dimension("width", width)?;
        if width > VISION_MERGER_WIDTH {
            return Err(VisionError::WidthOutOfRange {
                width,
                limit: VISION_MERGER_WIDTH,
            });
        }
        let elements = rows
            .checked_mul(width)
            .ok_or(VisionError::DimOverflow { field: "rows" })?;
        // `2^32` elements put the last index exactly on `u32::MAX`, which the
        // shader can address, so the limit is one past `u32::MAX` and not
        // `u32::MAX` itself. The byte count cannot catch this: the width cap holds
        // it under `2^47`, so every such shape is an ordinary `usize` product.
        if elements > VISION_SHADER_ELEMENT_LIMIT {
            return Err(VisionError::NotRepresentable {
                field: "the element range rows * width",
                value: elements as u64,
            });
        }
        Ok(Self { rows, width })
    }

    /// Re-run this shape's own validation.
    ///
    /// The fields are public and the public encoders take the shape by value, so
    /// a struct literal can build a shape that [`Self::new`] would have refused.
    /// This is what stands between the two. It calls the constructor rather than
    /// repeating its checks, so the error types and their order are identical by
    /// construction, and it is allocation-free.
    fn revalidate(&self) -> Result<(), VisionError> {
        Self::new(self.rows, self.width).map(|_| ())
    }

    /// Elements the block holds, which is also the output length.
    pub fn element_count(&self) -> usize {
        self.rows * self.width
    }

    /// Bytes one `[rows, width]` float32 buffer holds.
    pub fn output_bytes(&self) -> usize {
        self.element_count() * 4
    }

    /// Bytes one float32 `[width]` affine vector holds.
    pub fn affine_bytes(&self) -> usize {
        self.width * 4
    }

    /// The `(width, rows)` shape the kernel takes.
    pub fn config(&self) -> [u32; 2] {
        [self.width as u32, self.rows as u32]
    }

    /// Threads to dispatch: one per row.
    pub fn threads(&self) -> usize {
        self.rows
    }
}

/// The shape of the patch projection.
///
/// The weight is `[out_features, channels, temporal_patch, patch, patch]` in
/// `NCDHW`, which is the checkpoint's own layout. `channels * temporal_patch *
/// patch * patch` is the input width after transposition, and
/// `crate::patches` in the vision crate already assembles rows in exactly that
/// order, so a checkpoint tensor is read with no transpose.
///
/// This is a shape and a validator, not a second matmul: the projection itself is
/// [`encode_bf16_tile_matmul`], which is the same bfloat16 projection T6 owns. A
/// second kernel doing the same arithmetic would be a second thing to keep
/// correct, and the only thing this primitive adds over the generic one is the
/// five-axis weight layout — which is what this type checks.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VisionPatchShape {
    /// Output features: the projection's first axis, 1152 in the tower.
    pub out_features: usize,
    /// Input channels, 3.
    pub channels: usize,
    /// Temporal patch size, 2.
    pub temporal_patch: usize,
    /// Spatial patch size, 16.
    pub patch: usize,
    /// Patch rows the projection consumes.
    pub rows: usize,
}

impl VisionPatchShape {
    /// Check the shape and every product derived from it.
    ///
    /// Nothing is allocated and the full weight is never counted into memory: the
    /// 1152-output weight is 3,538,944 bytes, and a caller that materialised it
    /// per row block would be the reason this returns a number instead.
    pub fn new(
        out_features: usize,
        channels: usize,
        temporal_patch: usize,
        patch: usize,
        rows: usize,
    ) -> Result<Self, VisionError> {
        vision_dimension("out_features", out_features)?;
        vision_dimension("channels", channels)?;
        vision_dimension("temporal_patch", temporal_patch)?;
        vision_dimension("patch", patch)?;
        vision_dimension("rows", rows)?;
        let shape = Self {
            out_features,
            channels,
            temporal_patch,
            patch,
            rows,
        };
        shape.columns()?; // Proves the input-width product fits before anything else.
                          // Every product a caller can ask for is proved here rather than at the
                          // point of use, so a shape that cannot be expressed in bytes never
                          // reaches a buffer check. The dimensions are individually inside `u32`,
                          // which is exactly why only the byte arithmetic catches the large ones.
        shape.input_bytes()?;
        shape.weight_bytes()?;
        shape.output_bytes()?;
        Ok(shape)
    }

    /// Every product that could overflow, in the order they matter.
    fn checked_weights(&self) -> Result<usize, VisionError> {
        self.out_features
            .checked_mul(self.columns()?)
            .ok_or(VisionError::DimOverflow {
                field: "out_features",
            })
    }

    /// The input width after transposition: `channels * temporal * patch * patch`.
    pub fn columns(&self) -> Result<usize, VisionError> {
        self.channels
            .checked_mul(self.temporal_patch)
            .and_then(|value| value.checked_mul(self.patch))
            .and_then(|value| value.checked_mul(self.patch))
            .ok_or(VisionError::DimOverflow { field: "channels" })
    }

    /// Bytes the bfloat16 weight holds. Counted, never built.
    pub fn weight_bytes(&self) -> Result<usize, VisionError> {
        self.checked_weights()?
            .checked_mul(2)
            .ok_or(VisionError::DimOverflow {
                field: "out_features",
            })
    }

    /// Bytes one `[rows, columns]` float32 activation block holds.
    pub fn input_bytes(&self) -> Result<usize, VisionError> {
        self.rows
            .checked_mul(self.columns()?)
            .and_then(|value| value.checked_mul(4))
            .ok_or(VisionError::DimOverflow { field: "rows" })
    }

    /// Bytes one `[rows, out_features]` float32 output block holds.
    ///
    /// Rows and `out_features` are each inside `u32`, so their product can reach
    /// `2^64` and this is the check that keeps it from wrapping into a buffer
    /// size that would accept an undersized allocation.
    pub fn output_bytes(&self) -> Result<usize, VisionError> {
        self.rows
            .checked_mul(self.out_features)
            .and_then(|value| value.checked_mul(4))
            .ok_or(VisionError::DimOverflow { field: "rows" })
    }

    /// The raw bytes a test fixture of this shape needs.
    ///
    /// `out_features` is the fixture's synthetic output channels, not the tower's
    /// 1152. The acceptance bounds the fixture at 24,608 bytes, which is what
    /// four output channels and two rows come to.
    pub fn fixture_bytes(
        &self,
        rows: usize,
        fixture_out_features: usize,
    ) -> Result<usize, VisionError> {
        let weights = fixture_out_features
            .checked_mul(self.columns()?)
            .and_then(|value| value.checked_mul(2))
            .ok_or(VisionError::DimOverflow {
                field: "out_features",
            })?;
        let activations = rows
            .checked_mul(self.columns()?)
            .and_then(|value| value.checked_mul(4))
            .ok_or(VisionError::DimOverflow { field: "rows" })?;
        let output = rows
            .checked_mul(fixture_out_features)
            .and_then(|value| value.checked_mul(4))
            .ok_or(VisionError::DimOverflow { field: "rows" })?;
        weights
            .checked_add(activations)
            .and_then(|value| value.checked_add(output))
            .ok_or(VisionError::DimOverflow { field: "rows" })
    }

    /// The tiled bfloat16 shape this projection dispatches through.
    ///
    /// The error is [`Bf16TileError`]'s rather than this type's, so a caller sees
    /// which dimension the tiled path refused instead of a flattened reason: the
    /// two shapes share no failure worth merging, and the projection is the
    /// tiled path's own question to answer.
    pub fn as_bf16_tile(&self) -> Result<Bf16TileShape, Bf16TileError> {
        Bf16TileShape::new(self.rows, self.columns().unwrap_or(0), self.out_features)
    }
}

/// The shape of one row block through the axial rotary.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VisionRopeShape {
    /// Rows in the block.
    pub rows: usize,
    /// Heads per row, 16 in the tower.
    pub heads: usize,
    /// Width of one head, 72 in the tower.
    pub head_dim: usize,
}

impl VisionRopeShape {
    /// Check the shape.
    ///
    /// The head width must split into whole rotation pairs in each half, so a
    /// multiple of four. 72 is; an odd width is not, and the kernel would have to
    /// leave a dimension unrotated, which is exactly the partial-rotary contract
    /// F4 rules out for the tower.
    ///
    /// The byte products are checked here rather than at the dispatch, because
    /// each of the three dimensions is individually inside `u32` and only their
    /// product overflows. The shader range is checked alongside them: the kernel
    /// multiplies the same three dimensions in 32-bit `uint`, which wraps on
    /// shapes whose byte count still fits `usize`.
    pub fn new(rows: usize, heads: usize, head_dim: usize) -> Result<Self, VisionError> {
        vision_dimension("rows", rows)?;
        vision_dimension("heads", heads)?;
        vision_dimension("head_dim", head_dim)?;
        if !head_dim.is_multiple_of(4) {
            return Err(VisionError::HeadDimUnsupported { head_dim });
        }
        let shape = Self {
            rows,
            heads,
            head_dim,
        };
        // Byte products first, then the shader range. A shape can fail both, and
        // when it does `DimOverflow` is the accurate description — the byte count
        // genuinely does not fit `usize` — so it is not masked by the narrower
        // shader bound. The order costs nothing: anything the byte check accepts
        // is still offered to the shader check below.
        shape.output_bytes()?;
        shape.position_bytes()?;
        vision_check_shader_range(rows, heads, head_dim)?;
        Ok(shape)
    }

    /// Re-run this shape's own validation.
    ///
    /// See [`Bf16TileShape::revalidate`]: the fields are public, the encoders
    /// take the shape by value, and calling the constructor keeps the error
    /// types and their order identical by construction.
    fn revalidate(&self) -> Result<(), VisionError> {
        Self::new(self.rows, self.heads, self.head_dim).map(|_| ())
    }

    /// Bytes one `[rows, heads, head_dim]` float32 tensor holds.
    pub fn output_bytes(&self) -> Result<usize, VisionError> {
        self.rows
            .checked_mul(self.heads)
            .and_then(|value| value.checked_mul(self.head_dim))
            .and_then(|value| value.checked_mul(4))
            .ok_or(VisionError::DimOverflow { field: "rows" })
    }

    /// Elements one row holds.
    pub fn row_elements(&self) -> usize {
        self.heads * self.head_dim
    }

    /// Threads one row dispatches: one per rotation **pair**, not per dimension.
    ///
    /// A pair is a dimension and the one `head_dim / 2` away, so a 72-wide head
    /// has 36 pairs and a row of 16 heads dispatches 576 threads. Dispatching per
    /// element would hand every pair two writers, which is the data race the
    /// kernel is written to avoid.
    pub fn pair_elements(&self) -> usize {
        self.heads * (self.head_dim / 2)
    }

    /// The `(x, y, z)` grid this shape dispatches, in the order
    /// `vision_axial_rope` reads its coordinates.
    ///
    /// `x` is the **row** and `y` is the rotation-pair index, because the shader
    /// reads `position.x` as `row` and `position.y` as `index` and rejects any
    /// thread outside `rows` or `heads * head_dim / 2`. The width is therefore the
    /// row count and the height is [`Self::pair_elements`], never the reverse.
    ///
    /// The order matters on every shape but is only *visible* on a non-square one:
    /// a transposed grid still dispatches `rows * pair_elements` threads, so
    /// nothing about the dispatch itself reports the mistake, but the shader's
    /// guards then reject nearly all of them and the pairs are left unwritten.
    /// When `rows == pair_elements` the two orderings coincide and a check that
    /// only uses a square shape cannot tell them apart at all.
    ///
    /// One thread still owns one pair, so the grid holds
    /// `rows * pair_elements` threads and every output dimension keeps exactly
    /// one writer.
    pub fn dispatch_grid(&self) -> (usize, usize, usize) {
        (self.rows, self.pair_elements(), 1)
    }

    /// Bytes the `cu_seqlens`-style position buffer holds: two `uint` per row.
    pub fn position_bytes(&self) -> Result<usize, VisionError> {
        self.rows
            .checked_mul(8)
            .ok_or(VisionError::DimOverflow { field: "rows" })
    }

    /// The `(heads, head_dim, rows)` shape the kernel takes.
    pub fn config(&self) -> [u32; 3] {
        [self.heads as u32, self.head_dim as u32, self.rows as u32]
    }
}

/// The shape of one row block through segment-bounded attention.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VisionAttentionShape {
    /// Rows in the block, which is the last entry of `cu_seqlens`.
    pub rows: usize,
    /// Heads per row, 16 in the tower.
    pub heads: usize,
    /// Width of one head, 72 in the tower.
    pub head_dim: usize,
    /// Segments `cu_seqlens` describes.
    pub segments: usize,
}

impl VisionAttentionShape {
    /// Check the shape.
    ///
    /// Nothing here is limited to a sane head width the way the rotary's is,
    /// because segment attention has no partial-rotary contract to honour, so the
    /// byte products are the only host bound left on these dimensions. The shader
    /// range is checked alongside them, since the kernel computes its stride and
    /// element offsets from the same three dimensions in 32-bit `uint`.
    pub fn new(
        rows: usize,
        heads: usize,
        head_dim: usize,
        segments: usize,
    ) -> Result<Self, VisionError> {
        vision_dimension("rows", rows)?;
        vision_dimension("heads", heads)?;
        vision_dimension("head_dim", head_dim)?;
        vision_dimension("segments", segments)?;
        let shape = Self {
            rows,
            heads,
            head_dim,
            segments,
        };
        // Byte products first, then the shader range, for the reason documented on
        // `VisionRopeShape::new`.
        shape.output_bytes()?;
        shape.cu_seqlens_bytes()?;
        vision_check_shader_range(rows, heads, head_dim)?;
        Ok(shape)
    }

    /// Bytes one `[rows, heads, head_dim]` float32 tensor holds.
    pub fn output_bytes(&self) -> Result<usize, VisionError> {
        self.rows
            .checked_mul(self.heads)
            .and_then(|value| value.checked_mul(self.head_dim))
            .and_then(|value| value.checked_mul(4))
            .ok_or(VisionError::DimOverflow { field: "rows" })
    }

    /// Bytes the `cu_seqlens` buffer holds: `segments + 1` `uint`s.
    pub fn cu_seqlens_bytes(&self) -> Result<usize, VisionError> {
        self.segments
            .checked_add(1)
            .and_then(|value| value.checked_mul(4))
            .ok_or(VisionError::DimOverflow { field: "segments" })
    }

    /// Re-run this shape's own validation.
    ///
    /// See [`Bf16TileShape::revalidate`]. This one is ordered before
    /// [`Self::encode_cu_seqlens`] as well as before any buffer work, because
    /// that call validates the sequence against a shape whose own dimensions are
    /// still unverified.
    fn revalidate(&self) -> Result<(), VisionError> {
        Self::new(self.rows, self.heads, self.head_dim, self.segments).map(|_| ())
    }

    /// The scale attention scores by, `1 / sqrt(head_dim)`.
    pub fn scale(&self) -> f32 {
        1.0 / (self.head_dim as f32).sqrt()
    }

    /// The `(rows, heads, head_dim, segments)` shape the kernel takes.
    pub fn config(&self) -> [u32; 4] {
        [
            self.rows as u32,
            self.heads as u32,
            self.head_dim as u32,
            self.segments as u32,
        ]
    }

    /// Check `cu_seqlens` against this shape.
    ///
    /// The rules are the kernel's, stated once: it must start at zero, be
    /// non-decreasing, cover the rows, and have exactly `segments + 1` entries.
    /// Checking here means a caller learns about a bad `cu_seqlens` before any
    /// buffer is bound, and the kernel's own guards become unreachable rather
    /// than load-bearing.
    pub fn check_cu_seqlens(&self, cu_seqlens: &[u32]) -> Result<(), VisionError> {
        if cu_seqlens.len() != self.segments + 1 {
            return Err(VisionError::SegmentsInvalid {
                reason: "it does not have one more entry than there are segments",
            });
        }
        if cu_seqlens[0] != 0 {
            return Err(VisionError::SegmentsInvalid {
                reason: "it does not start at zero",
            });
        }
        for window in cu_seqlens.windows(2) {
            if window[1] < window[0] {
                return Err(VisionError::SegmentsInvalid {
                    reason: "it decreases, so the segments do not partition the rows",
                });
            }
            if window[1] as usize > self.rows {
                return Err(VisionError::SegmentsInvalid {
                    reason: "it names a row past the end of the block",
                });
            }
        }
        if *cu_seqlens.last().unwrap_or(&0) as usize != self.rows {
            return Err(VisionError::SegmentsInvalid {
                reason: "it does not end at the row count",
            });
        }
        Ok(())
    }

    /// The validated `cu_seqlens` as the little-endian bytes the kernel reads.
    ///
    /// This is the only way a `cu_seqlens` reaches the device: validation runs
    /// first, and the byte image is built from the slice that passed rather than
    /// from anything a caller could have staged separately. The result is exactly
    /// [`Self::cu_seqlens_bytes`] long, which is why the dispatch needs no buffer
    /// size check for it.
    pub fn encode_cu_seqlens(&self, cu_seqlens: &[u32]) -> Result<Vec<u8>, VisionError> {
        self.check_cu_seqlens(cu_seqlens)?;
        let mut bytes = Vec::new();
        for value in cu_seqlens {
            bytes.extend_from_slice(&value.to_le_bytes());
        }
        debug_assert_eq!(bytes.len(), self.cu_seqlens_bytes()?);
        Ok(bytes)
    }

    /// Threads to dispatch: one per (row, head).
    pub fn threads_per_row(&self) -> usize {
        self.heads
    }
}

/// Pure length check: refuse a buffer that is smaller than `needed`
/// bytes, carrying the `argument` name so the error names the
/// offender. The `Buffer`-taking [`vision_check_buffer`] delegates
/// here so a CPU test can exercise the real refusal path without
/// holding a `Buffer`.
pub fn vision_check_len(
    argument: &'static str,
    needed: usize,
    available: usize,
) -> Result<(), VisionError> {
    if available < needed {
        return Err(VisionError::BufferTooSmall {
            argument,
            needed,
            available,
        });
    }
    Ok(())
}

/// Check a buffer against a shape before anything is bound.
fn vision_check_buffer(
    argument: &'static str,
    needed: usize,
    buffer: &Buffer,
) -> Result<(), VisionError> {
    vision_check_len(argument, needed, buffer.len())
}

/// Bind and dispatch one visual LayerNorm with bias.
///
/// `eps` is the caller's, not the constant's: F4 pins the visual norms at
/// [`VISION_NORM_EPS`] and a caller that passes something else is stating that it
/// is not the visual norm. Every buffer is checked against the shape before
/// anything is bound, so a mismatched buffer is refused here rather than read
/// past on the device.
pub fn encode_vision_layer_norm(
    encoder: &Encoder<'_>,
    shape: VisionNormShape,
    x: &Buffer,
    weight: &Buffer,
    bias: &Buffer,
    out: &Buffer,
    eps: f32,
) -> Result<(), VisionError> {
    // First. `element_count()` below is a plain multiply on public fields, so an
    // unverified shape would wrap it silently rather than report it.
    shape.revalidate()?;
    let elements = shape.element_count();
    vision_check_buffer("x", elements * 4, x)?;
    vision_check_buffer("weight", shape.affine_bytes(), weight)?;
    vision_check_buffer("bias", shape.affine_bytes(), bias)?;
    vision_check_buffer("out", shape.output_bytes(), out)?;

    encoder.bind(0, x);
    encoder.bind(1, weight);
    encoder.bind(2, bias);
    encoder.bind(3, out);
    encoder.set_u32x2(4, shape.config());
    encoder.set_f32(5, eps);
    encoder.dispatch_threadgroups(VISION_LAYER_NORM_KERNEL, shape.rows, 1, 128)?;
    Ok(())
}

/// Fused LayerNorm writing 64-row-padded BF16 directly for Metal 4 `matmul2d`.
pub fn encode_vision_layer_norm_bf16(
    encoder: &Encoder<'_>,
    shape: VisionNormShape,
    x: &Buffer,
    weight: &Buffer,
    bias: &Buffer,
    out_bf16: &Buffer,
    eps: f32,
) -> Result<(), VisionError> {
    shape.revalidate()?;
    let padded_rows = shape.rows.div_ceil(64) * 64;
    let in_bytes = shape.element_count() * 4;
    let out_bytes = padded_rows
        .checked_mul(shape.width)
        .and_then(|n| n.checked_mul(2))
        .ok_or(VisionError::DimOverflow { field: "out_bf16" })?;
    vision_check_buffer("x", in_bytes, x)?;
    vision_check_buffer("weight", shape.affine_bytes(), weight)?;
    vision_check_buffer("bias", shape.affine_bytes(), bias)?;
    vision_check_buffer("out", out_bytes, out_bf16)?;

    encoder.bind(0, x);
    encoder.bind(1, weight);
    encoder.bind(2, bias);
    encoder.bind(3, out_bf16);
    encoder.set_u32x2(4, shape.config());
    encoder.set_f32(5, eps);
    encoder.dispatch_threadgroups(VISION_LAYER_NORM_BF16_KERNEL, padded_rows, 1, 128)?;
    Ok(())
}

fn check_bf16_tensor_epilogue_buffer(
    label: &'static str,
    buf: &Buffer,
    needed_bytes: usize,
    align_bytes: usize,
) -> Result<(), GpuError> {
    if buf.len() < needed_bytes {
        return Err(GpuError::RangeOutOfBounds {
            offset: 0,
            len: needed_bytes,
            available: buf.len(),
        });
    }
    if !buf.span.start().is_multiple_of(align_bytes) {
        return Err(GpuError::Encode(format!(
            "bf16_matmul_tensor_epilogue {label} buffer offset ({}) must be {align_bytes}-byte aligned",
            buf.span.start()
        )));
    }
    Ok(())
}

/// Fused Metal 4 `bf16_matmul_tensor` with bias and optional GELU / residual epilogue.
///
/// `x_bf16` must be padded to `ceil(rows / 64) * 64` rows. For `_bf16` output kernels,
/// `out` must hold `ceil(rows / 64) * 64 * out_features * 2` bytes (`BN = 128`);
/// for `_f32` output kernels, `out` must hold `rows * out_features * 4` bytes (`BN = 64`).
/// `bias_f32` must hold `out_features * 4` bytes (F32).
#[allow(clippy::too_many_arguments)]
pub fn encode_bf16_matmul_tensor_epilogue(
    encoder: &Encoder<'_>,
    kernel: &'static str,
    rows: usize,
    out_features: usize,
    in_features: usize,
    x_bf16: &Buffer,
    weight_bf16: &Buffer,
    bias_f32: &Buffer,
    out: &Buffer,
) -> Result<(), GpuError> {
    if rows == 0 || out_features == 0 || in_features == 0 {
        return Err(GpuError::Encode(format!(
            "bf16_matmul_tensor_epilogue requires non-zero dimensions, got rows={rows} out_features={out_features} in_features={in_features}"
        )));
    }
    if u32::try_from(rows).is_err()
        || u32::try_from(out_features).is_err()
        || u32::try_from(in_features).is_err()
    {
        return Err(GpuError::Encode(format!(
            "bf16_matmul_tensor_epilogue dimensions exceed u32::MAX (rows={rows}, out_features={out_features}, in_features={in_features})"
        )));
    }
    let (bn, out_is_bf16) = match kernel {
        BF16_TENSOR_BIAS_BF16_KERNEL
        | BF16_TENSOR_BIAS_GELU_TANH_BF16_KERNEL
        | BF16_TENSOR_BIAS_GELU_ERF_BF16_KERNEL => (128usize, true),
        BF16_TENSOR_BIAS_F32_KERNEL | BF16_TENSOR_BIAS_RESIDUAL_F32_KERNEL => (64usize, false),
        _ => {
            return Err(GpuError::Encode(format!(
                "unsupported bf16_matmul_tensor_epilogue kernel '{kernel}'"
            )));
        }
    };
    let padded_rows = rows.checked_next_multiple_of(64).ok_or_else(|| {
        GpuError::Encode("bf16_matmul_tensor_epilogue padded_rows overflow".to_owned())
    })?;
    let x_needed = padded_rows
        .checked_mul(in_features)
        .and_then(|v| v.checked_mul(2))
        .ok_or_else(|| {
            GpuError::Encode("bf16_matmul_tensor_epilogue x_bf16 byte overflow".to_owned())
        })?;
    let w_needed = out_features
        .checked_mul(in_features)
        .and_then(|v| v.checked_mul(2))
        .ok_or_else(|| {
            GpuError::Encode("bf16_matmul_tensor_epilogue weight_bf16 byte overflow".to_owned())
        })?;
    let bias_needed = out_features.checked_mul(4).ok_or_else(|| {
        GpuError::Encode("bf16_matmul_tensor_epilogue bias_f32 byte overflow".to_owned())
    })?;
    let out_needed = if out_is_bf16 {
        padded_rows
            .checked_mul(out_features)
            .and_then(|v| v.checked_mul(2))
    } else {
        rows.checked_mul(out_features)
            .and_then(|v| v.checked_mul(4))
    }
    .ok_or_else(|| GpuError::Encode("bf16_matmul_tensor_epilogue out byte overflow".to_owned()))?;

    let out_align = if out_is_bf16 { 2 } else { 4 };
    check_bf16_tensor_epilogue_buffer("x_bf16", x_bf16, x_needed, 16)?;
    check_bf16_tensor_epilogue_buffer("weight_bf16", weight_bf16, w_needed, 16)?;
    check_bf16_tensor_epilogue_buffer("bias_f32", bias_f32, bias_needed, 4)?;
    check_bf16_tensor_epilogue_buffer("out", out, out_needed, out_align)?;

    encoder.bind(0, x_bf16);
    encoder.bind(1, weight_bf16);
    encoder.bind(2, bias_f32);
    encoder.bind(3, out);
    encoder.set_u32x4(
        4,
        [
            rows as u32,
            out_features as u32,
            in_features as u32,
            out_features as u32,
        ],
    );
    encoder.dispatch_threadgroups(kernel, out_features.div_ceil(bn), rows.div_ceil(64), 128)?;
    Ok(())
}

/// Fused Metal 4 `bf16_matmul_tensor` with bias, per-channel LayerScale, and FP32 residual add:
/// `out[r, c] += scale[c] * ((x @ weight^T)[r, c] + bias[c])`.
#[allow(clippy::too_many_arguments)]
pub fn encode_bf16_matmul_tensor_bias_scaled_residual_f32(
    encoder: &Encoder<'_>,
    rows: usize,
    out_features: usize,
    in_features: usize,
    x_bf16: &Buffer,
    weight_bf16: &Buffer,
    bias_f32: &Buffer,
    scale_f32: &Buffer,
    out_f32: &Buffer,
) -> Result<(), GpuError> {
    if rows == 0 || out_features == 0 || in_features == 0 {
        return Err(GpuError::Encode(format!(
            "bf16_matmul_tensor_bias_scaled_residual_f32 requires non-zero dimensions, got rows={rows} out_features={out_features} in_features={in_features}"
        )));
    }
    if u32::try_from(rows).is_err()
        || u32::try_from(out_features).is_err()
        || u32::try_from(in_features).is_err()
    {
        return Err(GpuError::Encode(format!(
            "bf16_matmul_tensor_bias_scaled_residual_f32 dimensions exceed u32::MAX (rows={rows}, out_features={out_features}, in_features={in_features})"
        )));
    }
    let padded_rows = rows.checked_next_multiple_of(64).ok_or_else(|| {
        GpuError::Encode(
            "bf16_matmul_tensor_bias_scaled_residual_f32 padded_rows overflow".to_owned(),
        )
    })?;
    let x_needed = padded_rows
        .checked_mul(in_features)
        .and_then(|v| v.checked_mul(2))
        .ok_or_else(|| {
            GpuError::Encode(
                "bf16_matmul_tensor_bias_scaled_residual_f32 x_bf16 byte overflow".to_owned(),
            )
        })?;
    let w_needed = out_features
        .checked_mul(in_features)
        .and_then(|v| v.checked_mul(2))
        .ok_or_else(|| {
            GpuError::Encode(
                "bf16_matmul_tensor_bias_scaled_residual_f32 weight_bf16 byte overflow".to_owned(),
            )
        })?;
    let vec_needed = out_features.checked_mul(4).ok_or_else(|| {
        GpuError::Encode(
            "bf16_matmul_tensor_bias_scaled_residual_f32 vector byte overflow".to_owned(),
        )
    })?;
    let out_needed = rows
        .checked_mul(out_features)
        .and_then(|v| v.checked_mul(4))
        .ok_or_else(|| {
            GpuError::Encode(
                "bf16_matmul_tensor_bias_scaled_residual_f32 out_f32 byte overflow".to_owned(),
            )
        })?;

    check_bf16_tensor_epilogue_buffer("x_bf16", x_bf16, x_needed, 16)?;
    check_bf16_tensor_epilogue_buffer("weight_bf16", weight_bf16, w_needed, 16)?;
    check_bf16_tensor_epilogue_buffer("bias_f32", bias_f32, vec_needed, 4)?;
    check_bf16_tensor_epilogue_buffer("scale_f32", scale_f32, vec_needed, 4)?;
    check_bf16_tensor_epilogue_buffer("out_f32", out_f32, out_needed, 4)?;

    encoder.bind(0, x_bf16);
    encoder.bind(1, weight_bf16);
    encoder.bind(2, bias_f32);
    encoder.bind(3, scale_f32);
    encoder.bind(4, out_f32);
    encoder.set_u32x4(
        5,
        [
            rows as u32,
            out_features as u32,
            in_features as u32,
            out_features as u32,
        ],
    );
    encoder.dispatch_threadgroups(
        BF16_TENSOR_BIAS_SCALED_RESIDUAL_F32_KERNEL,
        out_features.div_ceil(64),
        rows.div_ceil(64),
        128,
    )?;
    Ok(())
}

/// Fused interleaved-pair 2D axial RoPE + head-major BF16 Q/K/V plane scatter for Metal 4 ViT
/// FlashAttention (`positions[token] = (axis0, axis1)`).
#[allow(clippy::too_many_arguments)]
pub fn encode_vision_qkv_rope_interleaved_bf16(
    encoder: &Encoder<'_>,
    rows: usize,
    heads: usize,
    head_dim: usize,
    qkv_bf16: &Buffer,
    positions: &Buffer,
    q_planes: &Buffer,
    k_planes: &Buffer,
    v_planes: &Buffer,
) -> Result<(), VisionError> {
    let (_, dq) = vision_seg_attention_tensor_kernel(head_dim)
        .ok_or(VisionError::HeadDimUnsupported { head_dim })?;
    let padded_rows = rows.div_ceil(128) * 128;
    encoder.bind(0, qkv_bf16);
    encoder.bind(1, positions);
    encoder.bind(2, q_planes);
    encoder.bind(3, k_planes);
    encoder.bind(4, v_planes);
    encoder.set_u32x4(
        5,
        [
            rows as u32,
            padded_rows as u32,
            heads as u32,
            head_dim as u32,
        ],
    );
    encoder.set_u32(6, dq as u32);
    encoder.set_f32(7, VISION_ROPE_THETA);
    encoder.dispatch_threadgroups(VISION_QKV_ROPE_INTERLEAVED_BF16_KERNEL, padded_rows, 1, 256)?;
    Ok(())
}

/// Interleaved-pair 2D axial RoPE over FP32 `[rows, heads, head_dim]`.
pub fn encode_vision_axial_rope_interleaved(
    encoder: &Encoder<'_>,
    shape: VisionRopeShape,
    x: &Buffer,
    positions: &Buffer,
    out: &Buffer,
) -> Result<(), VisionError> {
    shape.revalidate()?;
    let bytes = shape.output_bytes()?;
    vision_check_buffer("x", bytes, x)?;
    vision_check_buffer("positions", shape.position_bytes()?, positions)?;
    vision_check_buffer("out", bytes, out)?;

    encoder.bind(0, x);
    encoder.bind(1, positions);
    encoder.bind(2, out);
    encoder.set_u32x3(3, shape.config());
    encoder.set_f32(4, VISION_ROPE_THETA);
    let (grid_x, grid_y, grid_z) = shape.dispatch_grid();
    encoder.dispatch(VISION_AXIAL_ROPE_INTERLEAVED_KERNEL, grid_x, grid_y, grid_z)?;
    Ok(())
}

/// Per-channel FP32 LayerScale residual add: `dst[r, c] += src[r, c] * scale[c]`.
pub fn encode_vision_scaled_residual_add(
    encoder: &Encoder<'_>,
    rows: usize,
    cols: usize,
    src: &Buffer,
    scale: &Buffer,
    dst: &Buffer,
) -> Result<(), VisionError> {
    let shape = VisionBiasShape::new(rows, cols)?;
    let bytes = shape.output_bytes()?;
    vision_check_buffer("src", bytes, src)?;
    vision_check_buffer("scale", cols * 4, scale)?;
    vision_check_buffer("dst", bytes, dst)?;

    encoder.bind(0, src);
    encoder.bind(1, scale);
    encoder.bind(2, dst);
    encoder.set_u32x2(3, [cols as u32, rows as u32]);
    encoder.dispatch(VISION_SCALED_RESIDUAL_ADD_KERNEL, cols, rows, 1)?;
    Ok(())
}

/// Fused 2D axial RoPE + head-major BF16 Q/K/V plane scatter for Metal 4 ViT FlashAttention.
#[allow(clippy::too_many_arguments)]
pub fn encode_vision_qkv_rope_bf16(
    encoder: &Encoder<'_>,
    rows: usize,
    heads: usize,
    head_dim: usize,
    qkv_bf16: &Buffer,
    positions: &Buffer,
    q_planes: &Buffer,
    k_planes: &Buffer,
    v_planes: &Buffer,
) -> Result<(), VisionError> {
    let (_, dq) = vision_seg_attention_tensor_kernel(head_dim)
        .ok_or(VisionError::HeadDimUnsupported { head_dim })?;
    let padded_rows = rows.div_ceil(128) * 128;
    encoder.bind(0, qkv_bf16);
    encoder.bind(1, positions);
    encoder.bind(2, q_planes);
    encoder.bind(3, k_planes);
    encoder.bind(4, v_planes);
    encoder.set_u32x4(
        5,
        [
            rows as u32,
            padded_rows as u32,
            heads as u32,
            head_dim as u32,
        ],
    );
    encoder.set_u32(6, dq as u32);
    encoder.set_f32(7, VISION_ROPE_THETA);
    encoder.dispatch_threadgroups(VISION_QKV_ROPE_BF16_KERNEL, padded_rows, 1, 256)?;
    Ok(())
}

/// Dispatch Metal 4 `matmul2d` bidirectional `cu_seqlens` FlashAttention-2 directly on
/// head-major BF16 `(q_planes, k_planes, v_planes)`, writing row-major `[padded_64, heads * D]`
/// BF16 into `out_bf16`.
#[allow(clippy::too_many_arguments)]
pub fn encode_vision_segment_attention_tensor(
    encoder: &Encoder<'_>,
    shape: VisionAttentionShape,
    q_planes: &Buffer,
    k_planes: &Buffer,
    v_planes: &Buffer,
    cu_seqlens: &[u32],
    out_bf16: &Buffer,
) -> Result<(), VisionError> {
    shape.revalidate()?;
    let (kernel, _dq) = vision_seg_attention_tensor_kernel(shape.head_dim).ok_or(
        VisionError::HeadDimUnsupported {
            head_dim: shape.head_dim,
        },
    )?;
    let cu_bytes = shape.encode_cu_seqlens(cu_seqlens)?;
    let _cu_buffer;
    let padded_rows = shape.rows.div_ceil(128) * 128;

    encoder.bind(0, q_planes);
    encoder.bind(1, k_planes);
    encoder.bind(2, v_planes);
    if cu_bytes.len() <= 128 {
        encoder.set_bytes(3, &cu_bytes);
    } else {
        _cu_buffer = encoder.device.buffer_from_bytes(&cu_bytes)?;
        encoder.bind(3, &_cu_buffer);
    }
    encoder.bind(4, out_bf16);
    encoder.set_u32x4(
        5,
        [
            shape.rows as u32,
            padded_rows as u32,
            shape.heads as u32,
            shape.segments as u32,
        ],
    );
    encoder.dispatch_threadgroups(kernel, shape.rows.div_ceil(32), shape.heads, 128)?;
    Ok(())
}

/// Dispatch Metal 4 `nn_vision_tensor` (`BM=64, BN=128, BK=128`) BF16 projection
/// with fused bias and optional GELU or FP32 residual epilogue.
#[allow(clippy::too_many_arguments)]
pub fn encode_vision_bf16_matmul_tensor(
    encoder: &Encoder<'_>,
    kernel: &'static str,
    rows: usize,
    out_features: usize,
    in_features: usize,
    x_bf16: &Buffer,
    weight_bf16: &Buffer,
    bias_f32: &Buffer,
    out: &Buffer,
) -> Result<(), GpuError> {
    const BN: usize = 128;
    encoder.bind(0, x_bf16);
    encoder.bind(1, weight_bf16);
    encoder.bind(2, bias_f32);
    encoder.bind(3, out);
    encoder.set_u32x4(
        4,
        [
            rows as u32,
            out_features as u32,
            in_features as u32,
            out_features as u32,
        ],
    );
    encoder.dispatch_threadgroups(kernel, out_features.div_ceil(BN), rows.div_ceil(64), 128)?;
    Ok(())
}

/// Dispatch fast Metal 4 `matmul2d` bidirectional `cu_seqlens` FlashAttention-2
/// using a caller-owned `cu_seqlens` buffer (avoiding per-block buffer allocation).
#[allow(clippy::too_many_arguments)]
pub fn encode_vision_segment_attention_tensor_fast(
    encoder: &Encoder<'_>,
    shape: VisionAttentionShape,
    q_planes: &Buffer,
    k_planes: &Buffer,
    v_planes: &Buffer,
    cu_seqlens_buf: &Buffer,
    out_bf16: &Buffer,
) -> Result<(), VisionError> {
    shape.revalidate()?;
    let (kernel, _dq) = vision_seg_attention_tensor_fast_kernel(shape.head_dim).ok_or(
        VisionError::HeadDimUnsupported {
            head_dim: shape.head_dim,
        },
    )?;
    let padded_rows = shape.rows.div_ceil(128) * 128;

    encoder.bind(0, q_planes);
    encoder.bind(1, k_planes);
    encoder.bind(2, v_planes);
    encoder.bind(3, cu_seqlens_buf);
    encoder.bind(4, out_bf16);
    encoder.set_u32x4(
        5,
        [
            shape.rows as u32,
            padded_rows as u32,
            shape.heads as u32,
            shape.segments as u32,
        ],
    );
    encoder.dispatch_threadgroups(kernel, shape.rows.div_ceil(32), shape.heads, 128)?;
    Ok(())
}

metal_params! {
    /// Mirrors `constant float4&` parameters in `crates/metal/kernels/nn_vision.metal`.
    struct Float4Param {
        values: [f32; 4],
    }
}

const _: () = assert!(std::mem::size_of::<Float4Param>() == 16);

/// GPU pixel patchify: uint8 interleaved RGB `[grid_h * patch, grid_w * patch, 3]` ->
/// `[padded_64, 3 * 2 * patch^2]` BF16 merge-group-major patch tensor.
#[allow(clippy::too_many_arguments)]
pub fn encode_vision_patchify_bf16(
    encoder: &Encoder<'_>,
    grid_h: usize,
    grid_w: usize,
    patch_size: usize,
    merge_size: usize,
    norm_scale: [f32; 3],
    norm_bias: [f32; 3],
    pixels_u8: &Buffer,
    out_patches_bf16: &Buffer,
) -> Result<(), VisionError> {
    let rows = grid_h
        .checked_mul(grid_w)
        .ok_or(VisionError::DimOverflow { field: "rows" })?;
    let padded_rows = rows.div_ceil(64) * 64;
    let scale_f4 = Float4Param {
        values: [norm_scale[0], norm_scale[1], norm_scale[2], 0.0f32],
    };
    let bias_f4 = Float4Param {
        values: [norm_bias[0], norm_bias[1], norm_bias[2], 0.0f32],
    };
    encoder.bind(0, pixels_u8);
    encoder.bind(1, out_patches_bf16);
    encoder.set_u32x4(
        2,
        [
            grid_h as u32,
            grid_w as u32,
            patch_size as u32,
            merge_size as u32,
        ],
    );
    encoder.set_bytes(3, scale_f4.as_bytes());
    encoder.set_bytes(4, bias_f4.as_bytes());
    encoder.dispatch_threadgroups(VISION_PATCHIFY_BF16_KERNEL, padded_rows, 1, 256)?;
    Ok(())
}

/// GPU bilinear position-embedding interpolation into `out_residual` (`[rows, hidden]` FP32)
/// + once-per-image 2D axial RoPE `cos`/`sin` precomputation (`[rows, half_dim]` FP32).
#[allow(clippy::too_many_arguments)]
pub fn encode_vision_prepare_positions_f32(
    encoder: &Encoder<'_>,
    grid_h: usize,
    grid_w: usize,
    merge_size: usize,
    src_grid: usize,
    hidden: usize,
    half_dim: usize,
    theta: f32,
    pos_table: &Buffer,
    out_residual: &Buffer,
    out_rope_cos: &Buffer,
    out_rope_sin: &Buffer,
) -> Result<(), VisionError> {
    let rows = grid_h
        .checked_mul(grid_w)
        .ok_or(VisionError::DimOverflow { field: "rows" })?;
    encoder.bind(0, pos_table);
    encoder.bind(1, out_residual);
    encoder.bind(2, out_rope_cos);
    encoder.bind(3, out_rope_sin);
    encoder.set_u32x4(
        4,
        [
            grid_h as u32,
            grid_w as u32,
            merge_size as u32,
            src_grid as u32,
        ],
    );
    encoder.set_u32x4(5, [hidden as u32, half_dim as u32, 0, 0]);
    encoder.set_f32(6, theta);
    encoder.dispatch_threadgroups(VISION_PREPARE_POSITIONS_F32_KERNEL, rows, 1, 256)?;
    Ok(())
}

/// Fused 2D axial RoPE + head-major BF16 Q/K/V plane scatter reading precomputed
/// `[rows, head_dim / 2]` `rope_cos` and `rope_sin` tables.
#[allow(clippy::too_many_arguments)]
pub fn encode_vision_qkv_rope_precomp_bf16(
    encoder: &Encoder<'_>,
    rows: usize,
    heads: usize,
    head_dim: usize,
    qkv_bf16: &Buffer,
    rope_cos: &Buffer,
    rope_sin: &Buffer,
    q_planes: &Buffer,
    k_planes: &Buffer,
    v_planes: &Buffer,
) -> Result<(), VisionError> {
    let (_, dq) = vision_seg_attention_tensor_fast_kernel(head_dim)
        .ok_or(VisionError::HeadDimUnsupported { head_dim })?;
    let padded_rows = rows.div_ceil(128) * 128;
    encoder.bind(0, qkv_bf16);
    encoder.bind(1, rope_cos);
    encoder.bind(2, rope_sin);
    encoder.bind(3, q_planes);
    encoder.bind(4, k_planes);
    encoder.bind(5, v_planes);
    encoder.set_u32x4(
        6,
        [
            rows as u32,
            padded_rows as u32,
            heads as u32,
            head_dim as u32,
        ],
    );
    encoder.set_u32(7, dq as u32);
    encoder.dispatch_threadgroups(VISION_QKV_ROPE_PRECOMP_BF16_KERNEL, padded_rows, 1, 256)?;
    Ok(())
}

/// Bind and dispatch one activation over a `[count]` block.
///
/// `kernel` is [`VISION_GELU_EXACT_KERNEL`] or [`VISION_GELU_TANH_KERNEL`]. They
/// are separate kernels rather than one with a flag so that a caller cannot
/// reach the merger's activation by passing a wrong integer, and the two are
/// within 1e-3 of each other, so a mistake would not otherwise show up.
pub fn encode_vision_gelu(
    encoder: &Encoder<'_>,
    kernel: &'static str,
    count: usize,
    x: &Buffer,
    out: &Buffer,
) -> Result<(), VisionError> {
    vision_dimension("count", count)?;
    let bytes = count
        .checked_mul(4)
        .ok_or(VisionError::DimOverflow { field: "count" })?;
    vision_check_buffer("x", bytes, x)?;
    vision_check_buffer("out", bytes, out)?;

    encoder.bind(0, x);
    encoder.bind(1, out);
    encoder.dispatch(kernel, count, 1, 1)?;
    Ok(())
}

/// Bind and dispatch the 2D axial rotary over the full head.
///
/// `positions` is two `uint`s per row, the token's grid row and grid column. The
/// tower owns the position table and builds this buffer; the kernel is a function
/// of the coordinates it is handed and computes nothing about them.
///
/// The grid comes from [`VisionRopeShape::dispatch_grid`]: `rows` wide by
/// [`VisionRopeShape::pair_elements`] tall, because the shader reads `position.x`
/// as the row and `position.y` as the pair index. The kernel's unit of work is a
/// rotation **pair**, not a dimension, so one thread owns both of a pair's
/// outputs and no output has a second writer.
pub fn encode_vision_axial_rope(
    encoder: &Encoder<'_>,
    shape: VisionRopeShape,
    x: &Buffer,
    positions: &Buffer,
    out: &Buffer,
) -> Result<(), VisionError> {
    // First, for the same reason as the other three: the fields are public.
    shape.revalidate()?;
    let bytes = shape.output_bytes()?;
    vision_check_buffer("x", bytes, x)?;
    vision_check_buffer("positions", shape.position_bytes()?, positions)?;
    vision_check_buffer("out", bytes, out)?;

    encoder.bind(0, x);
    encoder.bind(1, positions);
    encoder.bind(2, out);
    encoder.set_u32x3(3, shape.config());
    encoder.set_f32(4, VISION_ROPE_THETA);
    let (grid_x, grid_y, grid_z) = shape.dispatch_grid();
    encoder.dispatch(VISION_AXIAL_ROPE_KERNEL, grid_x, grid_y, grid_z)?;
    Ok(())
}

/// Bind and dispatch full bidirectional attention inside each `cu_seqlens`
/// segment.
///
/// `cu_seqlens` arrives as host values and is validated against `shape` **before
/// anything is bound**, so a sequence that does not partition the rows is refused
/// here with its reason rather than leaving rows unwritten and reporting success.
/// The buffer the kernel reads is then uploaded from the slice that passed, which
/// is what makes the host side authoritative: there is no `cu_seqlens` buffer in
/// this signature, so a caller cannot hand the kernel a sequence nothing checked.
pub fn encode_vision_segment_attention(
    encoder: &Encoder<'_>,
    shape: VisionAttentionShape,
    q: &Buffer,
    k: &Buffer,
    v: &Buffer,
    cu_seqlens: &[u32],
    out: &Buffer,
) -> Result<(), VisionError> {
    // First, and before `encode_cu_seqlens` below: that call checks the sequence
    // against this shape's `rows` and `segments`, so it must not run against
    // dimensions that came from a struct literal and have not been verified.
    shape.revalidate()?;
    // Then before a single buffer is bound or a byte is uploaded.
    let cu_bytes = shape.encode_cu_seqlens(cu_seqlens)?;

    let bytes = shape.output_bytes()?;
    vision_check_buffer("q", bytes, q)?;
    vision_check_buffer("k", bytes, k)?;
    vision_check_buffer("v", bytes, v)?;
    vision_check_buffer("out", bytes, out)?;

    // Named, not temporary: `bind` records the handle, so the buffer has to
    // outlive the encoder's completion.
    let cu_buffer = encoder.device.buffer_from_bytes(&cu_bytes)?;

    encoder.bind(0, q);
    encoder.bind(1, k);
    encoder.bind(2, v);
    encoder.bind(3, &cu_buffer);
    encoder.bind(4, out);
    encoder.set_u32x4(5, shape.config());
    if shape.rows >= 64 {
        if let Some(mma_kernel) = vision_seg_attention_mma_kernel(shape.head_dim) {
            if encoder.device.pipelines.contains_key(mma_kernel) {
                encoder.dispatch_threadgroups(
                    mma_kernel,
                    shape.heads,
                    shape.rows.div_ceil(64),
                    256,
                )?;
                return Ok(());
            }
        }
    }
    encoder.dispatch(
        VISION_SEG_ATTENTION_KERNEL,
        shape.rows,
        shape.threads_per_row(),
        1,
    )?;
    Ok(())
}

/// The shape of one row-broadcast bias add over a `[rows, cols]` f32 tensor.
///
/// The bias is a single `[cols]` vector added to every row, so a shape
/// carries exactly those two dimensions: the broadcast axis (`cols`) and the
/// count of rows it is broadcast over (`rows`). The kernel addresses both as
/// 32-bit `uint`, with one thread per `(row, col)`, and a thread outside
/// `[0, rows)` or `[0, cols)` returns without writing. The element count
/// `rows * cols` cannot exceed `u32::MAX + 1`, which the validator enforces
/// before any buffer is allocated.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VisionBiasShape {
    /// Rows in the block the bias is broadcast over.
    pub rows: usize,
    /// Width of one row and the bias vector.
    pub cols: usize,
    /// Byte offset inside the bias buffer the kernel reads from. Used by
    /// the visual tower to apply three contiguous `[slice_cols]` bias
    /// slices of a fused `[3 * slice_cols]` bias without a load-time
    /// split. Default is 0; the bias is float32, so the offset must be a
    /// multiple of `4`.
    pub bias_byte_offset: usize,
}

impl VisionBiasShape {
    /// Check the shape.
    ///
    /// `cols > 0` because a zero-length bias vector cannot exist as a
    /// `[cols]` row, and `rows > 0` because an empty block has nothing to add.
    /// The element range `rows * cols` is checked against `u32::MAX + 1`
    /// because the kernel threads index as `row * cols + col` in `uint`,
    /// the same shader range the rest of the vision primitives gate on.
    pub fn new(rows: usize, cols: usize) -> Result<Self, VisionError> {
        Self::with_bias_offset(rows, cols, 0)
    }

    /// Construct with an explicit bias byte offset.
    ///
    /// The offset lets one bias buffer serve as several kernel views: the
    /// fused QKV bias holds the three slices as adjacent element blocks,
    /// and the encode path binds the same buffer three times at three
    /// different offsets to drive three separate output column ranges.
    /// The offset must be a multiple of `4` (float32 element size), and
    /// `offset + bias_bytes()` must fit the bound buffer.
    pub fn with_bias_offset(
        rows: usize,
        cols: usize,
        bias_byte_offset: usize,
    ) -> Result<Self, VisionError> {
        vision_dimension("rows", rows)?;
        vision_dimension("cols", cols)?;
        let elements = rows
            .checked_mul(cols)
            .ok_or(VisionError::DimOverflow { field: "rows" })?;
        if elements > VISION_SHADER_ELEMENT_LIMIT {
            return Err(VisionError::NotRepresentable {
                field: "the element range rows * cols",
                value: elements as u64,
            });
        }
        if !bias_byte_offset.is_multiple_of(4) {
            return Err(VisionError::Zero {
                field: "bias_byte_offset",
            });
        }
        Ok(Self {
            rows,
            cols,
            bias_byte_offset,
        })
    }

    /// Re-run this shape's own validation.
    ///
    /// The fields are public and the public encoder takes the shape by value,
    /// so a struct literal can build a shape [`Self::new`] would have refused.
    /// This is what stands between the two, identical by construction.
    fn revalidate(&self) -> Result<(), VisionError> {
        Self::with_bias_offset(self.rows, self.cols, self.bias_byte_offset).map(|_| ())
    }

    /// Bytes one `[rows, cols]` float32 tensor holds.
    pub fn output_bytes(&self) -> Result<usize, VisionError> {
        self.rows
            .checked_mul(self.cols)
            .and_then(|value| value.checked_mul(4))
            .ok_or(VisionError::DimOverflow { field: "rows" })
    }

    /// Bytes the `[cols]` bias vector holds.
    pub fn bias_bytes(&self) -> usize {
        self.cols * 4
    }

    /// The `(cols, rows)` shape the kernel takes.
    pub fn config(&self) -> [u32; 2] {
        [self.cols as u32, self.rows as u32]
    }

    /// The dispatch grid: one thread per `(col, row)`.
    pub fn dispatch_grid(&self) -> (usize, usize, usize) {
        (self.cols, self.rows, 1)
    }
}

/// Bind and dispatch one row-broadcast bias add.
///
/// `x` and `out` may be the same buffer — the kernel reads each element
/// once and writes it once, so an in-place bind is safe and is the
/// convention the fused QKV path uses. Every buffer is checked against the
/// shape before anything is bound, so a mismatched buffer is refused here
/// rather than read past on the device.
pub fn encode_vision_bias(
    encoder: &Encoder<'_>,
    shape: VisionBiasShape,
    x: &Buffer,
    bias: &Buffer,
    out: &Buffer,
) -> Result<(), VisionError> {
    shape.revalidate()?;
    let bytes = shape.output_bytes()?;
    vision_check_buffer("x", bytes, x)?;
    // The bias buffer is read at `shape.bias_byte_offset`. The fused QKV
    // bias binds the same buffer three times at three offsets; everything
    // else uses the default 0. The bias element is f32, so the offset
    // alignment check sits in the shape constructor.
    let bias_offset = shape.bias_byte_offset;
    vision_check_buffer("bias", bias_offset + shape.bias_bytes(), bias)?;
    vision_check_buffer("out", bytes, out)?;

    encoder.bind(0, x);
    encoder.bind_at(1, bias, bias_offset);
    encoder.bind(2, out);
    encoder.set_u32x2(3, shape.config());
    let (grid_x, grid_y, grid_z) = shape.dispatch_grid();
    encoder.dispatch(VISION_BIAS_KERNEL, grid_x, grid_y, grid_z)?;
    Ok(())
}

// ---------------------------------------------------------------------------
// Decoder M-RoPE: per-row interleaved rotary for the query and key tensors
// ---------------------------------------------------------------------------
//
// The decoder's rope differs from the tower's in three ways the kernel must
// pick up at once. The geometry is the decoder's, with `head_dim` 256 and
// `rotary_dim` 64, so only the first 64 elements of a head rotate. The angle
// source is a per-row `[t, h, w]` position table, indexed by the interleaved
// frequency selector the [`crate::nn_mrope`] / `interleaved_position_selector`
// produces. And the position table covers the whole rendered row, so the
// kernel reads it at the absolute cache row `offset + t`, not at the local
// batch index.
//
// Pairing follows the existing `rope_q` / `rope_k` convention: element `i`
// pairs with element `i + rotary_dim / 2`, one thread per output element,
// the upper half written by its lower-half partner. The shape and the buffer
// checks are the encoder's responsibility; the kernel computes the angle and
// applies the rotation.

/// `mrope_q`, the decoder's interleaved query rotary.
pub const MROPE_Q_KERNEL: &str = "mrope_q";
/// `mrope_k`, the decoder's interleaved key rotary.
pub const MROPE_K_KERNEL: &str = "mrope_k";

/// The decoder's `rope_theta`, pinned by the checkpoint configuration at 1e7.
///
/// This is the decoder's rotary, not the tower's: F1 records `rope_theta` 1e7
/// for the language model and `rope_theta` 10000.0 for the visual tower, so
/// the two constants carry two different values and any shared kernel would
/// have to take one as a parameter. The M-RoPE kernels take it from the
/// caller so the value stays a property of `nn.rs` for the integration tests
/// to assert against.
pub const MROPE_THETA: f32 = 1.0e7;

/// Why an M-RoPE shape could not be built or accepted.
///
/// The error type is separate from [`VisionError`] because the M-RoPE shapes
/// carry their own buffer-count fields (`tokens`, `positions_rows`,
/// `capacity`) and their own device-side bounds. A single enum covering both
/// would either have to drop those fields or expose fields the vision shapes
/// never set.
///
/// Only `Debug`: the enum carries a [`GpuError`], so it cannot be `Clone`,
/// `PartialEq`, or `Eq` any more than [`VisionError`] can. Callers match on
/// it rather than compare it.
#[derive(Debug)]
pub enum MropeError {
    /// A dimension was zero.
    Zero {
        /// Which dimension was zero.
        field: &'static str,
    },
    /// A byte or offset product does not fit this platform's `usize`.
    DimOverflow {
        /// Which product overflowed.
        field: &'static str,
    },
    /// A value that reaches a shader `uint` argument does not fit it.
    NotRepresentable {
        /// Which value did not fit.
        field: &'static str,
        /// The value that was asked for.
        value: u64,
    },
    /// The head width is not even, or larger than `rotary_dim`.
    ///
    /// The M-RoPE kernel pairs element `i` with element `i + head_dim / 2` for
    /// `i < rotary_dim / 2`, and only the first `rotary_dim` elements rotate.
    /// A head width that is odd makes the half-bound `head_dim / 2` one off
    /// from `rotary_dim / 2` for the partner write; a width below
    /// `rotary_dim` would leave every rotation index past the head, which is
    /// the read-past-the-end the kernel's `i >= rotary_dim` guard prevents
    /// rather than recovers from.
    HeadDimUnsupported {
        /// The head dimension that was asked for.
        head_dim: usize,
        /// The rotary dimension that was asked for.
        rotary_dim: usize,
    },
    /// The rotary width is odd, leaving one element per head unwritten.
    ///
    /// The kernels compute `rot_half = rotary_dim / 2` and pair element
    /// `i < rot_half` with element `i + rot_half`. With an odd `rotary_dim`,
    /// threads write elements 0 through `rotary_dim - 2`, the `i >=
    /// rotary_dim` guard passes elements `rotary_dim` and beyond through
    /// unchanged, and element `rotary_dim - 1` (the lone middle element)
    /// has no writer. The shape is refused by name rather than dispatched
    /// to a kernel that silently leaves one float per head at its
    /// pre-rotation value.
    RotaryDimOdd {
        /// The rotary dimension that was asked for.
        rotary_dim: usize,
    },
    /// `positions_rows` does not reach the last absolute row the dispatch
    /// touches (`offset + tokens`).
    PositionsOutOfRange {
        /// The last row the kernel reads.
        required: usize,
        /// The row count the buffer holds.
        available: usize,
    },
    /// `offset + tokens` wraps in the kernel's `uint` arithmetic.
    OffsetOverflow {
        /// The `offset + tokens` value that did not fit.
        sum: u64,
    },
    /// A buffer is too small for the shape it was passed to.
    BufferTooSmall {
        /// The argument the buffer is bound to.
        argument: &'static str,
        /// The bytes the shape needs.
        needed: usize,
        /// The bytes the buffer has.
        available: usize,
    },
    /// A device call failed while the shape was fine.
    Gpu(GpuError),
}

impl std::fmt::Display for MropeError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Zero { field } => {
                write!(formatter, "{field} must be greater than zero, got zero")
            }
            Self::DimOverflow { field } => write!(
                formatter,
                "the byte count derived from {field} does not fit this platform's usize"
            ),
            Self::NotRepresentable { field, value } => write!(
                formatter,
                "{field} is {value}, which does not fit the 32-bit shader argument it is bound as"
            ),
            Self::HeadDimUnsupported { head_dim, rotary_dim } => write!(
                formatter,
                "a head dimension of {head_dim} cannot pair with a rotary dimension of {rotary_dim}: \
                 head_dim must be even and at least rotary_dim"
            ),
            Self::RotaryDimOdd { rotary_dim } => write!(
                formatter,
                "rotary dimension {rotary_dim} is odd: the kernels pair element i with i + rotary_dim / 2 \
                 and leave the middle element of every head unwritten; rotary_dim must be even"
            ),
            Self::PositionsOutOfRange { required, available } => write!(
                formatter,
                "the position table must reach absolute row {required}, holds {available} rows"
            ),
            Self::OffsetOverflow { sum } => write!(
                formatter,
                "offset + tokens = {sum} wraps in 32-bit shader arithmetic"
            ),
            Self::BufferTooSmall {
                argument,
                needed,
                available,
            } => write!(
                formatter,
                "{argument} needs {needed} bytes for this shape, buffer holds {available}"
            ),
            Self::Gpu(error) => write!(formatter, "{error}"),
        }
    }
}

impl std::error::Error for MropeError {}

impl From<GpuError> for MropeError {
    fn from(error: GpuError) -> Self {
        Self::Gpu(error)
    }
}

/// Reject a zero or non-`u32` dimension, in the order the kernels read them.
fn mrope_dimension(field: &'static str, value: usize) -> Result<u32, MropeError> {
    if value == 0 {
        return Err(MropeError::Zero { field });
    }
    u32::try_from(value).map_err(|_| MropeError::NotRepresentable {
        field,
        value: value as u64,
    })
}

/// Check that a product of two `u32`-shaped values fits the kernel's `uint`
/// arithmetic.
///
/// Each side is a value that has already passed [`mrope_dimension`], so
/// `a <= u32::MAX` and `b <= u32::MAX` as `usize`. The product can still
/// wrap: `16777216 * 256 == 2^32` and any larger `b` overflows. The byte
/// counts above catch the wider `usize` wrap, but on a 64-bit host
/// `usize::MAX = u64::MAX` so a product that fits `usize` does not imply
/// it fits `u32`. This check is the one that catches the wrap at the
/// kernel's width.
///
/// The error names the bound in `field` so a refusal points at the
/// single product that wrapped rather than at the byte count that
/// succeeded.
fn check_mrope_shader_index(a: usize, b: usize, field: &'static str) -> Result<(), MropeError> {
    let product = a.checked_mul(b).ok_or(MropeError::NotRepresentable {
        field,
        value: u64::try_from(a)
            .ok()
            .and_then(|left| {
                u64::try_from(b)
                    .ok()
                    .and_then(|right| left.checked_mul(right))
            })
            .unwrap_or(u64::MAX),
    })?;
    if product > u32::MAX as usize {
        return Err(MropeError::NotRepresentable {
            field,
            value: product as u64,
        });
    }
    Ok(())
}

/// The shape of one block of decoder rows through M-RoPE.
///
/// The Q and K shapes carry `q_heads` and `k_heads` separately rather than
/// one head count: the decoder's gated attention has more query heads than
/// key heads, and the two tensors use different strides in the same
/// `[tokens, heads, head_dim]` layout. Sharing the count between them would
/// either forbid the gated head layout or silently drop the difference.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MropeShape {
    /// Tokens in the block being rotated now.
    pub tokens: usize,
    /// Query heads per row.
    pub q_heads: usize,
    /// Key heads per row. May be smaller than `q_heads`.
    pub k_heads: usize,
    /// Width of one head. 256 for the decoder.
    pub head_dim: usize,
    /// Width of the rotary region. 64 for the decoder.
    pub rotary_dim: usize,
    /// Absolute row the first dispatched token occupies in the cache.
    pub offset: usize,
    /// How many rows the `positions` buffer covers.
    ///
    /// The buffer must reach at least `offset + tokens` so every coordinate
    /// the kernel reads is in range. Smaller is refused with both counts.
    pub positions_rows: usize,
    /// Rows the key cache can hold.
    ///
    /// The cache row the kernel writes is `offset + t`, which has to be inside
    /// `[0, capacity)`. Smaller is refused with both counts.
    pub capacity: usize,
}

impl MropeShape {
    /// Check the shape.
    ///
    /// Three products can wrap or run out, and they fail at different shapes,
    /// so all three are checked:
    ///
    /// 1. `tokens * q_heads * head_dim` and `tokens * k_heads * head_dim`,
    ///    the byte counts the kernel reads and writes;
    /// 2. `positions_rows * 3`, the byte count of the flat position table;
    /// 3. `offset + tokens`, the absolute last row the kernel touches for
    ///    either the position table or the cache. The sum is checked in 32-bit
    ///    `uint` arithmetic because that is what the kernel uses.
    ///
    /// The head-width check sits next to the byte checks: `head_dim` must be
    /// even (the partner write lives at `i + head_dim / 2` for `i <
    /// rotary_dim / 2`) and at least `rotary_dim` (otherwise the `i >=
    /// rotary_dim` guard rejects every index, which is a kernel that compiled
    /// and dispatched to do nothing). The rotary-width check is one line
    /// below: `rotary_dim` itself must be even, or the kernel pairs element
    /// `i` with `i + rotary_dim / 2` and leaves the middle element of every
    /// head with no writer, dispatching to a kernel that silently drops
    /// one float per head at its pre-rotation value.
    ///
    /// Four further products cannot wrap in `usize` on a 64-bit host but
    /// still wrap the kernel's `uint`: `(offset + tokens) * head_dim`, the
    /// row destination the cache write and the Q row base compute;
    /// `(offset + tokens) * 3`, the max `positions[row * 3 + axis]` index;
    /// `tokens * q_heads * head_dim` and `tokens * k_heads * head_dim`,
    /// the dispatch guards. Each is checked separately with the bound's
    /// name in the error so a refusal points at the one product that
    /// wrapped, not at the byte count that succeeded.
    ///
    /// A fifth product cannot wrap in `usize` but can still wrap the
    /// kernel's `uint`: `(offset + tokens) * k_heads * head_dim`, the
    /// destination base of the K cache write (`nn_mrope.metal:133`). Its
    /// `k_heads * head_dim` factor cannot itself wrap (`tokens >= 1` and
    /// the `tokens_k_heads_head_dim` check bounds the wider product), so
    /// only the outer product needs a separate gate.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        tokens: usize,
        q_heads: usize,
        k_heads: usize,
        head_dim: usize,
        rotary_dim: usize,
        offset: usize,
        positions_rows: usize,
        capacity: usize,
    ) -> Result<Self, MropeError> {
        mrope_dimension("tokens", tokens)?;
        mrope_dimension("q_heads", q_heads)?;
        mrope_dimension("k_heads", k_heads)?;
        mrope_dimension("head_dim", head_dim)?;
        mrope_dimension("rotary_dim", rotary_dim)?;
        if !head_dim.is_multiple_of(2) || head_dim < rotary_dim {
            return Err(MropeError::HeadDimUnsupported {
                head_dim,
                rotary_dim,
            });
        }
        if !rotary_dim.is_multiple_of(2) {
            return Err(MropeError::RotaryDimOdd { rotary_dim });
        }
        let shape = Self {
            tokens,
            q_heads,
            k_heads,
            head_dim,
            rotary_dim,
            offset,
            positions_rows,
            capacity,
        };
        shape.output_q_bytes()?;
        shape.output_k_bytes()?;
        shape.positions_bytes()?;
        shape.check_offset_plus_tokens()?;
        // Shader index products. `check_offset_plus_tokens` has already
        // verified `row_bound = offset + tokens` fits `u32`, so the bounds
        // here are the shader-computed products of two `u32`-shaped values.
        let row_bound = shape.offset + shape.tokens;
        check_mrope_shader_index(row_bound, shape.head_dim, "row_bound_times_head_dim")?;
        check_mrope_shader_index(row_bound, 3, "row_bound_times_three")?;
        // `tokens * q_heads` and `tokens * k_heads` already fit `usize`
        // (the byte count above verified the longer product), so they fit
        // here as the left operand of a `u32`-bounded product.
        let tokens_q_heads = shape.tokens * shape.q_heads;
        let tokens_k_heads = shape.tokens * shape.k_heads;
        check_mrope_shader_index(tokens_q_heads, shape.head_dim, "tokens_q_heads_head_dim")?;
        check_mrope_shader_index(tokens_k_heads, shape.head_dim, "tokens_k_heads_head_dim")?;
        // K cache destination: the kernel writes
        // `dst_base = (offset + t) * (k_heads * head_dim) + ...`
        // (`nn_mrope.metal:133`), so the largest element index the cache
        // write touches is `(offset + tokens) * k_heads * head_dim - 1`.
        // `k_heads * head_dim` cannot itself wrap (`tokens >= 1` and the
        // `tokens_k_heads_head_dim` check above already bounds the wider
        // product), so multiplying the `u32`-bounded `row_bound` by it
        // is the only product that needs a separate gate.
        let k_heads_times_head_dim = shape.k_heads * shape.head_dim;
        check_mrope_shader_index(
            row_bound,
            k_heads_times_head_dim,
            "row_bound_times_k_heads_times_head_dim",
        )?;
        // The position table and the cache both have to reach `offset + tokens`.
        // The constructor catches a shape whose `positions_rows` is short here
        // rather than leaving the encoder to repeat the check at bind time.
        if shape.positions_rows < shape.offset + shape.tokens {
            return Err(MropeError::PositionsOutOfRange {
                required: shape.offset + shape.tokens,
                available: shape.positions_rows,
            });
        }
        if shape.capacity < shape.offset + shape.tokens {
            return Err(MropeError::PositionsOutOfRange {
                required: shape.offset + shape.tokens,
                available: shape.capacity,
            });
        }
        Ok(shape)
    }

    /// Re-run this shape's own validation.
    ///
    /// See [`Bf16TileShape::revalidate`]: the fields are public, the encoders
    /// take the shape by value, and calling the constructor keeps the error
    /// types and their order identical by construction.
    fn revalidate(&self) -> Result<(), MropeError> {
        Self::new(
            self.tokens,
            self.q_heads,
            self.k_heads,
            self.head_dim,
            self.rotary_dim,
            self.offset,
            self.positions_rows,
            self.capacity,
        )
        .map(|_| ())
    }

    /// Bytes one `[tokens, q_heads, head_dim]` float32 tensor holds.
    pub fn output_q_bytes(&self) -> Result<usize, MropeError> {
        self.tokens
            .checked_mul(self.q_heads)
            .and_then(|value| value.checked_mul(self.head_dim))
            .and_then(|value| value.checked_mul(4))
            .ok_or(MropeError::DimOverflow { field: "tokens" })
    }

    /// Bytes one `[tokens, k_heads, head_dim]` float32 tensor holds.
    pub fn output_k_bytes(&self) -> Result<usize, MropeError> {
        self.tokens
            .checked_mul(self.k_heads)
            .and_then(|value| value.checked_mul(self.head_dim))
            .and_then(|value| value.checked_mul(4))
            .ok_or(MropeError::DimOverflow { field: "tokens" })
    }

    /// Bytes the `positions` buffer holds.
    ///
    /// Three `uint` per row, the per-row `[t, h, w]` triple. The host sees the
    /// number of rows the buffer covers; the kernel sees the last absolute
    /// row it must read. The two checks are separate.
    pub fn positions_bytes(&self) -> Result<usize, MropeError> {
        self.positions_rows
            .checked_mul(3)
            .and_then(|value| value.checked_mul(4))
            .ok_or(MropeError::DimOverflow {
                field: "positions_rows",
            })
    }

    /// Bytes the `selector` buffer holds: one `uchar` per frequency pair.
    pub fn selector_bytes(&self) -> Result<usize, MropeError> {
        let pairs = self.rotary_dim / 2;
        pairs.checked_mul(1).ok_or(MropeError::DimOverflow {
            field: "rotary_dim",
        })
    }

    /// Bytes one cache slice of `[capacity, k_heads, head_dim]` holds.
    pub fn cache_bytes(&self) -> Result<usize, MropeError> {
        self.capacity
            .checked_mul(self.k_heads)
            .and_then(|value| value.checked_mul(self.head_dim))
            .and_then(|value| value.checked_mul(4))
            .ok_or(MropeError::DimOverflow { field: "capacity" })
    }

    /// The last absolute row the kernel touches, `offset + tokens - 1`.
    ///
    /// The last absolute row is the row the kernel reads from the position
    /// table and writes to the key cache. Both buffers have to reach it.
    pub fn last_absolute_row(&self) -> Result<usize, MropeError> {
        let sum = self
            .offset
            .checked_add(self.tokens)
            .ok_or(MropeError::OffsetOverflow {
                sum: u64::try_from(self.offset)
                    .ok()
                    .and_then(|v| v.checked_add(self.tokens as u64))
                    .unwrap_or(u64::MAX),
            })?;
        // The kernel reads `positions[row * 3 + axis]` with `row < positions_rows`,
        // and writes `cache[(offset + t) * k_heads * head_dim + ...]` with
        // `offset + t < capacity`. Both bounds make `last_absolute_row` fit a
        // 32-bit shader index, so a sum past `u32::MAX` is a wrap the kernel
        // would not.
        if sum > u32::MAX as usize {
            return Err(MropeError::OffsetOverflow { sum: sum as u64 });
        }
        Ok(sum.saturating_sub(1))
    }

    /// Confirm `offset + tokens` fits the kernel's `uint` arithmetic.
    fn check_offset_plus_tokens(&self) -> Result<(), MropeError> {
        let sum = self
            .offset
            .checked_add(self.tokens)
            .ok_or(MropeError::OffsetOverflow {
                sum: u64::try_from(self.offset)
                    .ok()
                    .and_then(|v| v.checked_add(self.tokens as u64))
                    .unwrap_or(u64::MAX),
            })?;
        if sum > u32::MAX as usize {
            return Err(MropeError::OffsetOverflow { sum: sum as u64 });
        }
        Ok(())
    }

    /// The `(q_heads, head_dim, tokens)` shape the Q kernel takes.
    pub fn config_q(&self) -> [u32; 3] {
        [
            self.q_heads as u32,
            self.head_dim as u32,
            self.tokens as u32,
        ]
    }

    /// The `(k_heads, head_dim, tokens)` shape the K kernel takes.
    pub fn config_k(&self) -> [u32; 3] {
        [
            self.k_heads as u32,
            self.head_dim as u32,
            self.tokens as u32,
        ]
    }

    /// The `(rotary_dim, offset)` pair both kernels take.
    pub fn config2(&self) -> [u32; 2] {
        [self.rotary_dim as u32, self.offset as u32]
    }
}

/// Check a buffer against a shape before anything is bound.
fn mrope_check_buffer(
    argument: &'static str,
    needed: usize,
    buffer: &Buffer,
) -> Result<(), MropeError> {
    let available = buffer.len();
    if available < needed {
        return Err(MropeError::BufferTooSmall {
            argument,
            needed,
            available,
        });
    }
    Ok(())
}

/// Bind and dispatch the query rotary.
///
/// Every buffer is checked against the shape before anything is bound, so a
/// mismatched buffer is refused here rather than read past on the device. The
/// position table is checked against `offset + tokens`, the absolute last row
/// the kernel reads; the selector against its length; the input and output
/// against their tensor byte counts. The query heads shape drives the dispatch
/// size.
///
/// The shape's own constructor has already verified that `positions_rows` and
/// `capacity` both reach `offset + tokens`, so the encoder does not repeat
/// those checks.
pub fn encode_mrope_q(
    encoder: &Encoder<'_>,
    shape: MropeShape,
    x: &Buffer,
    positions: &Buffer,
    selector: &Buffer,
    out: &Buffer,
) -> Result<(), MropeError> {
    shape.revalidate()?;
    let q_bytes = shape.output_q_bytes()?;
    mrope_check_buffer("x", q_bytes, x)?;
    mrope_check_buffer("positions", shape.positions_bytes()?, positions)?;
    mrope_check_buffer("selector", shape.selector_bytes()?, selector)?;
    mrope_check_buffer("out", q_bytes, out)?;

    encoder.bind(0, x);
    encoder.bind(1, positions);
    encoder.bind(2, selector);
    encoder.bind(3, out);
    encoder.set_u32x3(4, shape.config_q());
    encoder.set_u32x2(5, shape.config2());
    encoder.set_f32(6, MROPE_THETA);
    encoder.dispatch(
        MROPE_Q_KERNEL,
        shape.tokens * shape.q_heads * shape.head_dim,
        1,
        1,
    )?;
    Ok(())
}

/// Bind and dispatch the key rotary, writing the rotated keys straight into
/// the cache at `offset`.
///
/// Every buffer is checked before a buffer is bound. The cache row the
/// kernel writes is `offset + t`, so the cache capacity is checked against
/// `last_absolute_row + 1`. The dispatch size uses `k_heads`, not `q_heads`:
/// the K tensor carries one row per key head, and dispatching `q_heads` would
/// read past the end of the input.
pub fn encode_mrope_k(
    encoder: &Encoder<'_>,
    shape: MropeShape,
    k: &Buffer,
    positions: &Buffer,
    selector: &Buffer,
    cache: &Buffer,
) -> Result<(), MropeError> {
    shape.revalidate()?;
    let k_bytes = shape.output_k_bytes()?;
    mrope_check_buffer("k", k_bytes, k)?;
    mrope_check_buffer("positions", shape.positions_bytes()?, positions)?;
    mrope_check_buffer("selector", shape.selector_bytes()?, selector)?;
    mrope_check_buffer("cache", shape.cache_bytes()?, cache)?;

    encoder.bind(0, k);
    encoder.bind(1, positions);
    encoder.bind(2, selector);
    encoder.bind(3, cache);
    encoder.set_u32x3(4, shape.config_k());
    encoder.set_u32x2(5, shape.config2());
    encoder.set_f32(6, MROPE_THETA);
    encoder.dispatch(
        MROPE_K_KERNEL,
        shape.tokens * shape.k_heads * shape.head_dim,
        1,
        1,
    )?;
    Ok(())
}

// ---------------------------------------------------------------------------
// Encoder boundary revalidation
// ---------------------------------------------------------------------------

#[cfg(test)]
mod encoder_shape_tests {
    use super::{
        Bf16TileError, Bf16TileShape, MropeError, MropeShape, VisionAttentionShape, VisionError,
        VisionNormShape, VisionRopeShape, BF16_TILE_ROW_BUDGET, BF16_TILE_VALUES, MROPE_THETA,
        VISION_HIDDEN, VISION_MERGER_WIDTH, VISION_ROPE_THETA,
    };

    /// Every public encoder revalidates its shape by calling this, so a test that
    /// calls `revalidate()` exercises the same path the encoders take. The
    /// encoders themselves need a live `Encoder`, and therefore a device, which
    /// these CPU-only checks are not allowed to open.
    ///
    /// Each case below builds its shape with a **struct literal** — the thing
    /// the constructor exists to prevent — and asserts that the encoder's own
    /// gate refuses it, with the same error the constructor would have returned.

    #[test]
    fn encoder_shape_revalidation_refuses_a_hand_built_bf16_tile_shape() {
        // The input range over `u32`. `new` refuses this; a literal does not.
        let literal = Bf16TileShape {
            rows: 4_194_305,
            in_features: 1024,
            out_features: 1,
            weight_byte_offset: 0,
        };
        let error = literal
            .revalidate()
            .expect_err("2^32 + 1024 input elements");
        assert!(
            matches!(error, Bf16TileError::NotRepresentable { .. }),
            "got {error:?}"
        );
        // The constructor reaches the same verdict, which is what makes the
        // encoder's refusal the constructor's refusal rather than a second one.
        assert_eq!(
            error.to_string(),
            Bf16TileShape::new(4_194_305, 1024, 1)
                .expect_err("the constructor agrees")
                .to_string(),
            "the encoder's gate and the constructor must agree"
        );

        // A weight range over `u32`.
        assert!(
            Bf16TileShape {
                rows: 1,
                in_features: 65_537,
                out_features: 65_536,
                weight_byte_offset: 0,
            }
            .revalidate()
            .is_err(),
            "2^32 + 65536 weight elements"
        );
        // A partial-scratch range over `u32`.
        assert!(
            Bf16TileShape {
                rows: 1,
                in_features: 1,
                out_features: 67_108_865,
                weight_byte_offset: 0,
            }
            .revalidate()
            .is_err(),
            "2^32 + 64 scratch elements"
        );
        // An output range over `u32`.
        assert!(
            Bf16TileShape {
                rows: 65_537,
                in_features: 1,
                out_features: 65_536,
                weight_byte_offset: 0,
            }
            .revalidate()
            .is_err(),
            "2^32 + 65536 output elements"
        );

        // A dimension that does not fit `uint` at all, refused by name.
        assert!(matches!(
            Bf16TileShape {
                rows: 2,
                in_features: u32::MAX as usize + 1,
                out_features: 4,
            weight_byte_offset: 0,
        }
            .revalidate(),
            Err(Bf16TileError::NotRepresentable { field, .. }) if field == "in_features"
        ));
        // A zero dimension.
        assert!(matches!(
            Bf16TileShape {
                rows: 0,
                in_features: 4,
                out_features: 4,
                weight_byte_offset: 0,
            }
            .revalidate(),
            Err(Bf16TileError::Zero { field: "rows" })
        ));
        // A byte product that overflows `usize`, still reported as before.
        assert!(matches!(
            Bf16TileShape {
                rows: u32::MAX as usize,
                in_features: u32::MAX as usize,
                out_features: 1,
                weight_byte_offset: 0,
            }
            .revalidate(),
            Err(Bf16TileError::DimOverflow { field: "rows" })
        ));

        // The tower's own shapes pass the gate the encoder applies.
        assert!(
            Bf16TileShape::new(32_768, 1536, 1152)
                .expect("the T7 patch projection")
                .revalidate()
                .is_ok(),
            "the patch projection at its row cap must still dispatch"
        );
        assert!(
            Bf16TileShape::new(1, 4304, 1152)
                .expect("the 4304 tower width")
                .revalidate()
                .is_ok(),
            "the wide tower input that needs no tiling must still dispatch"
        );
    }

    #[test]
    fn encoder_shape_revalidation_refuses_a_hand_built_norm_shape() {
        // `rows * width` past `u32`. The encoder reads `element_count()`, an
        // unchecked multiply on public fields, so this is the one that would
        // wrap silently rather than report.
        let error = VisionNormShape {
            rows: 524_289,
            width: VISION_MERGER_WIDTH,
        }
        .revalidate()
        .expect_err("2^32 + 8192 elements");
        assert!(
            matches!(error, VisionError::NotRepresentable { .. }),
            "got {error:?}"
        );
        assert_eq!(
            error.to_string(),
            VisionNormShape::new(524_289, VISION_MERGER_WIDTH)
                .expect_err("the constructor agrees")
                .to_string(),
            "the encoder's gate and the constructor must agree"
        );

        // A width past the lane cap is still a width error, not a range one.
        assert!(matches!(
            VisionNormShape {
                rows: 1,
                width: VISION_MERGER_WIDTH + 1,
            }
            .revalidate(),
            Err(VisionError::WidthOutOfRange { .. })
        ));
        // Zero dimensions keep their names.
        assert!(matches!(
            VisionNormShape { rows: 4, width: 0 }.revalidate(),
            Err(VisionError::Zero { field: "width" })
        ));

        // The merger norm passes.
        assert!(
            VisionNormShape::new(4096, VISION_HIDDEN)
                .expect("the merger norm")
                .revalidate()
                .is_ok(),
            "1152-wide merger rows must still dispatch"
        );
        // And so does the exact `2^32` boundary.
        assert!(
            VisionNormShape {
                rows: 524_288,
                width: VISION_MERGER_WIDTH,
            }
            .revalidate()
            .is_ok(),
            "a block whose last index is exactly u32::MAX is addressable"
        );
    }

    #[test]
    fn encoder_shape_revalidation_refuses_a_hand_built_rope_shape() {
        // The head stride over `u32`: `heads * head_dim` is `2^32`, which wraps to
        // zero in the shader.
        let error = VisionRopeShape {
            rows: 1,
            heads: 1 << 30,
            head_dim: 4,
        }
        .revalidate()
        .expect_err("a stride of 2^32 wraps to zero");
        assert!(
            matches!(error, VisionError::NotRepresentable { .. }),
            "got {error:?}"
        );
        assert!(
            error.to_string().contains("row stride"),
            "the reason names the stride: {error}"
        );

        // The element range over `u32`, with a stride that is fine.
        assert!(
            VisionRopeShape {
                rows: 1 << 21,
                heads: 1 << 10,
                head_dim: 4,
            }
            .revalidate()
            .is_err(),
            "2^33 elements"
        );
        // A head width that cannot split into whole pairs.
        assert!(matches!(
            VisionRopeShape {
                rows: 4,
                heads: 16,
                head_dim: 6,
            }
            .revalidate(),
            Err(VisionError::HeadDimUnsupported { head_dim: 6 })
        ));

        // The tower's rotary passes: one row at the pinned theta, and the whole
        // 16-head 72-wide head over many rows.
        assert!(
            VisionRopeShape::new(1, 16, 72)
                .expect("the tower head")
                .revalidate()
                .is_ok(),
            "the tower rotary must still dispatch"
        );
        assert!(
            VisionRopeShape::new(1 << 16, 16, 72)
                .expect("many rows of the tower head")
                .revalidate()
                .is_ok(),
            "65536 rows of the tower rotary must still dispatch"
        );
        assert_eq!(VISION_ROPE_THETA, 10000.0);
    }

    #[test]
    fn encoder_shape_revalidation_refuses_a_hand_built_attention_shape() {
        // This is the one that has to run before `encode_cu_seqlens`, which
        // validates a sequence against `rows` and `segments`.
        let error = VisionAttentionShape {
            rows: 1,
            heads: 1 << 31,
            head_dim: 2,
            segments: 1,
        }
        .revalidate()
        .expect_err("a stride of 2^32 wraps to zero");
        assert!(
            matches!(error, VisionError::NotRepresentable { .. }),
            "got {error:?}"
        );
        assert!(
            error.to_string().contains("row stride"),
            "the reason names the stride: {error}"
        );

        // `segments` is a caller dimension too, and it is refused by name.
        assert!(matches!(
            VisionAttentionShape {
                rows: 4,
                heads: 16,
                head_dim: 72,
                segments: 0,
            }
            .revalidate(),
            Err(VisionError::Zero { field: "segments" })
        ));

        // A valid shape still passes, and its sequence metadata is unchanged.
        let shape = VisionAttentionShape::new(5, 16, 72, 2).expect("the attention fixture");
        assert!(shape.revalidate().is_ok());
        assert_eq!(
            shape
                .encode_cu_seqlens(&[0, 2, 5])
                .expect("the covering sequence")
                .len(),
            (shape.segments + 1) * 4
        );
    }

    #[test]
    fn encoder_shape_revalidation_refuses_a_hand_built_mrope_shape() {
        // An odd `head_dim` makes the partner write live at `i + head_dim / 2`
        // for a non-divisible odd `i`, so the kernel would write the wrong
        // element. Refused by name.
        assert!(matches!(
            MropeShape {
                tokens: 4,
                q_heads: 8,
                k_heads: 2,
                head_dim: 255,
                rotary_dim: 64,
                offset: 0,
                positions_rows: 4,
                capacity: 16,
            }
            .revalidate(),
            Err(MropeError::HeadDimUnsupported {
                head_dim: 255,
                rotary_dim: 64,
            })
        ));

        // `head_dim < rotary_dim` means every rotation index is past the head,
        // which the kernel's `i >= rotary_dim` guard catches at runtime rather
        // than the constructor, so a shape the dispatch cannot do anything with
        // is refused here.
        assert!(matches!(
            MropeShape {
                tokens: 4,
                q_heads: 8,
                k_heads: 2,
                head_dim: 32,
                rotary_dim: 64,
                offset: 0,
                positions_rows: 4,
                capacity: 16,
            }
            .revalidate(),
            Err(MropeError::HeadDimUnsupported {
                head_dim: 32,
                rotary_dim: 64,
            })
        ));

        // A byte count that overflows `usize` on `tokens * q_heads * head_dim`.
        // Each dimension fits in `u32`, and `2^30 * 2^16 * 2^16 * 4 = 2^64`
        // wraps in `usize` on every 64-bit host. The check has to land here
        // rather than the dimension check, because otherwise a value that fits
        // `u32` would slip past.
        assert!(matches!(
            MropeShape {
                tokens: 1 << 30,
                q_heads: 1 << 16,
                k_heads: 1,
                head_dim: 1 << 16,
                rotary_dim: 64,
                offset: 0,
                positions_rows: 1 << 31,
                capacity: 1 << 31,
            }
            .revalidate(),
            Err(MropeError::DimOverflow { field: "tokens" })
        ));

        // A `positions_rows` product that overflows `usize`.
        assert!(matches!(
            MropeShape {
                tokens: 1,
                q_heads: 1,
                k_heads: 1,
                head_dim: 64,
                rotary_dim: 64,
                offset: 0,
                positions_rows: 1 << 62,
                capacity: 1,
            }
            .revalidate(),
            Err(MropeError::DimOverflow {
                field: "positions_rows",
            })
        ));

        // An `offset + tokens` that wraps in the kernel's `uint`.
        assert!(matches!(
            MropeShape {
                tokens: 2,
                q_heads: 1,
                k_heads: 1,
                head_dim: 64,
                rotary_dim: 64,
                offset: u32::MAX as usize,
                positions_rows: 4,
                capacity: 4,
            }
            .revalidate(),
            Err(MropeError::OffsetOverflow { .. })
        ));

        // An odd `rotary_dim`: the constructor gates `rotary_dim % 2 != 0`
        // next to the head-width check, so a literal built with an odd
        // `rotary_dim` and otherwise-valid fields must be refused by
        // `revalidate` with `RotaryDimOdd` — the encoder binds this shape
        // by value and the gate is the second line of defence against a
        // hand-built literal that bypassed `MropeShape::new`.
        assert!(matches!(
            MropeShape {
                tokens: 4,
                q_heads: 2,
                k_heads: 1,
                head_dim: 256,
                rotary_dim: 63,
                offset: 0,
                positions_rows: 4,
                capacity: 16,
            }
            .revalidate(),
            Err(MropeError::RotaryDimOdd { rotary_dim: 63 })
        ));

        // The decoder's real fixture still passes.
        let shape = MropeShape::new(4, 16, 4, 256, 64, 0, 4, 16).expect("the decoder fixture");
        assert!(shape.revalidate().is_ok());
        assert_eq!(MROPE_THETA, 1.0e7);
    }
    #[test]
    fn encoder_shape_revalidation_agrees_with_every_constructor() {
        // The gate is not a second opinion. For each shape type, a struct
        // literal built from the same dimensions must produce the same error as
        // the constructor would — otherwise the encoder would be reporting
        // something `new` never promised, and the two would drift apart while
        // both still looked correct.
        //
        // Spelled out per type rather than looped, because the four shapes have
        // different arities and different error types.
        let made = Bf16TileShape::new(4_194_305, 1024, 1)
            .map(|_| ())
            .map_err(|e| e.to_string());
        let literal = Bf16TileShape {
            rows: 4_194_305,
            in_features: 1024,
            out_features: 1,
            weight_byte_offset: 0,
        }
        .revalidate()
        .map_err(|e| e.to_string());
        assert_eq!(literal, made, "the BF16 gate and its constructor disagree");

        let made = VisionNormShape::new(524_289, VISION_MERGER_WIDTH)
            .map(|_| ())
            .map_err(|e| e.to_string());
        let literal = VisionNormShape {
            rows: 524_289,
            width: VISION_MERGER_WIDTH,
        }
        .revalidate()
        .map_err(|e| e.to_string());
        assert_eq!(literal, made, "the norm gate and its constructor disagree");

        let made = VisionRopeShape::new(1, 1 << 30, 4)
            .map(|_| ())
            .map_err(|e| e.to_string());
        let literal = VisionRopeShape {
            rows: 1,
            heads: 1 << 30,
            head_dim: 4,
        }
        .revalidate()
        .map_err(|e| e.to_string());
        assert_eq!(literal, made, "the rope gate and its constructor disagree");

        let made = VisionAttentionShape::new(1, 1 << 31, 2, 1)
            .map(|_| ())
            .map_err(|e| e.to_string());
        let literal = VisionAttentionShape {
            rows: 1,
            heads: 1 << 31,
            head_dim: 2,
            segments: 1,
        }
        .revalidate()
        .map_err(|e| e.to_string());
        assert_eq!(
            literal, made,
            "the attention gate and its constructor disagree"
        );

        let made = MropeShape::new(4, 16, 4, 256, 64, 0, 4, 16)
            .map(|_| ())
            .map_err(|e| e.to_string());
        let literal = MropeShape {
            tokens: 4,
            q_heads: 16,
            k_heads: 4,
            head_dim: 256,
            rotary_dim: 64,
            offset: 0,
            positions_rows: 4,
            capacity: 16,
        }
        .revalidate()
        .map_err(|e| e.to_string());
        assert_eq!(literal, made, "the mrope gate and its constructor agree");

        // The valid side of the same comparison: every tower shape passes both.
        // Compared with `is_ok` rather than `assert_eq(.., Ok(()))` because
        // neither error type derives `PartialEq`, and adding a derive to a
        // public error for the sake of a test is not a change worth making here.
        assert!(
            Bf16TileShape::new(32_768, 1536, 1152)
                .expect("valid")
                .revalidate()
                .is_ok(),
            "the patch projection must still pass the gate"
        );
        assert!(
            VisionNormShape::new(4096, VISION_HIDDEN)
                .expect("valid")
                .revalidate()
                .is_ok(),
            "the merger norm must still pass the gate"
        );
        assert!(
            VisionRopeShape::new(1 << 16, 16, 72)
                .expect("valid")
                .revalidate()
                .is_ok(),
            "the tower rotary must still pass the gate"
        );
        assert!(
            VisionAttentionShape::new(5, 16, 72, 2)
                .expect("valid")
                .revalidate()
                .is_ok(),
            "the attention fixture must still pass the gate"
        );
        assert!(
            MropeShape::new(4, 16, 4, 256, 64, 0, 4, 16)
                .expect("valid")
                .revalidate()
                .is_ok(),
            "the decoder rotary must still pass the gate"
        );

        // Constants the tests above depend on, pinned so a change to the tiling
        // geometry or the lane cap cannot quietly invalidate their arithmetic.
        assert_eq!(BF16_TILE_VALUES, 256);
        assert_eq!(BF16_TILE_ROW_BUDGET, 64);
        assert_eq!(VISION_MERGER_WIDTH, 8192);
    }
}

// ---------------------------------------------------------------------------
// Axial rotary dispatch grid
// ---------------------------------------------------------------------------

#[cfg(test)]
mod rope_dispatch_grid_tests {
    use super::VisionRopeShape;

    /// The tower's own head count and head width. Pinned here as literals
    /// because `nn.rs` carries no tower constants; the integration suite holds
    /// the same two numbers.
    const HEADS: usize = 16;
    const HEAD_DIM: usize = 72;

    /// How many times each `(row, pair)` a grid would have the shader write it.
    ///
    /// This is the `vision_axial_rope` coordinate contract transcribed onto the
    /// host: `row = position.x`, `index = position.y`, and a thread outside
    /// `rows` or `heads * head_dim / 2` returns without touching the output. A
    /// grid that reaches a pair zero times is a pair the kernel leaves unwritten,
    /// and a grid that reaches one twice is two writers on one output.
    ///
    /// It reads the dispatch order without a device, which is the whole reason
    /// this mistake could reach review at all: a transposed grid still launches
    /// the full thread count, so the dispatch itself reports nothing.
    fn write_counts(shape: VisionRopeShape, grid: (usize, usize, usize)) -> Vec<Vec<usize>> {
        let limit = shape.pair_elements();
        let mut counts = vec![vec![0usize; limit]; shape.rows];
        for x in 0..grid.0 {
            for y in 0..grid.1 {
                let (row, index) = (x, y);
                if row >= shape.rows || index >= limit {
                    continue;
                }
                counts[row][index] += 1;
            }
        }
        counts
    }

    /// The grid is `rows` wide and `pair_elements` tall, which is the order the
    /// shader reads `position.x` and `position.y`.
    #[test]
    fn vision_rope_dispatch_grid_is_row_major_over_pairs() {
        // Three rows against 576 pairs. The shape is deliberately non-square:
        // with `rows == pair_elements` the two orderings coincide, so a square
        // fixture would pass under either dispatch and prove nothing.
        let shape = VisionRopeShape::new(3, HEADS, HEAD_DIM).expect("the tower head fits");
        let (x, y, z) = shape.dispatch_grid();

        assert_eq!(shape.pair_elements(), HEADS * (HEAD_DIM / 2));
        assert_eq!((x, y, z), (shape.rows, shape.pair_elements(), 1));
        assert_ne!(
            x, y,
            "the fixture must stay non-square or a transposed grid would pass"
        );
    }

    /// Every row and every pair of the grid is written exactly once.
    #[test]
    fn vision_rope_dispatch_grid_covers_every_row_and_pair_exactly_once() {
        let shape = VisionRopeShape::new(3, HEADS, HEAD_DIM).expect("the tower head fits");
        let (x, y, _) = shape.dispatch_grid();
        let counts = write_counts(shape, shape.dispatch_grid());

        for (row, per_row) in counts.iter().enumerate() {
            assert_eq!(
                per_row.len(),
                shape.pair_elements(),
                "row {row} must hold one slot per pair"
            );
            for (index, &count) in per_row.iter().enumerate() {
                assert_eq!(
                    count, 1,
                    "row {row} pair {index} is written {count} times, not once"
                );
            }
        }

        // No thread is spent outside the guards: the grid is exactly one thread
        // per pair. A grid larger than this would hide a transposed dispatch
        // behind threads the kernel silently drops.
        assert_eq!(x * y, shape.rows * shape.pair_elements());
    }

    /// The transposed order this replaces is caught, not merely avoided.
    ///
    /// This is the negative control for the gate above. On the one-row tower
    /// fixture a `(pair_elements, rows)` grid leaves 575 of 576 pairs
    /// unwritten, which is the finding under review; if this assertion ever
    /// fails, the grid it models has stopped being the one the shader reads and
    /// the coverage tests above would be measuring the wrong thing.
    #[test]
    fn vision_rope_dispatch_grid_rejects_the_transposed_order() {
        let shape = VisionRopeShape::new(1, HEADS, HEAD_DIM).expect("the tower head fits");
        let transposed = (shape.pair_elements(), shape.rows, 1);

        let uncovered: usize = write_counts(shape, transposed)
            .iter()
            .flatten()
            .filter(|&&count| count == 0)
            .count();
        assert_eq!(
            uncovered,
            shape.pair_elements() - 1,
            "a transposed grid on one row leaves every pair but the first unwritten"
        );

        // The grid the encoder actually dispatches covers all of them.
        let corrected = write_counts(shape, shape.dispatch_grid());
        assert!(
            corrected.iter().flatten().all(|&count| count == 1),
            "the corrected grid writes every pair of the one-row fixture"
        );
    }
}

#[cfg(test)]
mod affine4_binding_tests {
    use super::*;

    #[test]
    fn f32_row_views_use_the_parent_span() {
        let root = Range::check(0, 4096, 4096).unwrap();
        let parent = f32_row_span(root, 1, 3, 128).unwrap();
        assert_eq!((parent.start(), parent.len()), (512, 1536));
        let tail = f32_row_span(parent, 2, 1, 128).unwrap();
        assert_eq!((tail.start(), tail.len(), tail.end()), (1536, 512, 2048));
        assert!(f32_row_span(parent, 2, 2, 128).is_err());
        assert!(f32_row_span(parent, 3, 1, 128).is_err());
        assert!(f32_row_span(parent, 0, 0, 128).is_err());
        assert!(f32_row_span(parent, 0, 1, 0).is_err());
    }

    #[test]
    fn f32_row_views_reject_offset_and_length_overflow() {
        let root = Range::check(0, usize::MAX, usize::MAX).unwrap();
        let large = usize::MAX / size_of::<f32>();
        assert!(f32_row_span(root, 0, 1, large + 1).is_err());
        assert!(f32_row_span(root, large + 1, 1, 1).is_err());
        assert!(f32_row_span(root, 0, large + 1, 1).is_err());
        assert!(matches!(
            f32_row_span(root, large, 1, 1),
            Err(GpuError::RangeOutOfBounds { .. })
        ));
    }

    #[test]
    fn projection_requires_all_five_view_lengths_and_alignments() {
        for (output, packed, params, out) in [
            (4, 512, 32, 128),
            (48, 6144, 384, 1536),
            (64, 8192, 512, 2048),
        ] {
            let lengths = [8192, packed, params, params, out];
            let offsets = [1024, 16, 2, 6, 12];
            let wrong_offsets = [1028, 20, 3, 7, 14];
            let spans = std::array::from_fn(|slot| {
                Range::check(offsets[slot], lengths[slot], 16384).unwrap()
            });
            assert_eq!(q4_required_bytes(8, output, 256).unwrap(), lengths);
            check_q4_bindings(8, output, 256, spans).unwrap();
            for slot in 0..spans.len() {
                let mut short = spans;
                short[slot] = Range::check(offsets[slot], lengths[slot] - 1, 16384).unwrap();
                assert!(
                    matches!(
                        check_q4_bindings(8, output, 256, short),
                        Err(GpuError::RangeOutOfBounds { .. })
                    ),
                    "short slot {slot} for O={output}"
                );

                let mut misaligned = spans;
                misaligned[slot] = Range::check(wrong_offsets[slot], lengths[slot], 16384).unwrap();
                assert!(
                    matches!(
                        check_q4_bindings(8, output, 256, misaligned),
                        Err(GpuError::Encode(_))
                    ),
                    "misaligned slot {slot} for O={output}"
                );
            }
        }
    }

    #[test]
    fn projection_rejects_invalid_dimensions_and_uint_index_overflow() {
        let max_uint = u32::MAX as usize;
        for (rows, output, input) in [
            (0, 4, 64),
            (1, 0, 64),
            (1, 4, 0),
            (1, 4, 65),
            (max_uint / 64 + 1, 4, 64),
            (1, max_uint / 8 + 1, 64),
            (1 << 24, 256, 64),
            (usize::MAX, 4, 64),
        ] {
            assert!(
                q4_required_bytes(rows, output, input).is_err(),
                "{rows}x{output}x{input}"
            );
        }
    }

    #[test]
    fn half_mma_requires_full_output_tiles_but_accepts_short_row_tiles() {
        // A narrow output width keeps exact float32 operands: the GDN decay
        // gates read those products exactly.
        for output in [4, 48, Q4_HALF_MMA_OUT_PER_GROUP + 4] {
            let shape = HalfMmaMatmulShape::new(8, output, 256).unwrap();
            assert!(!shape.has_full_output_tiles(), "O={output}");
        }
        for columns in [1, 2] {
            let output = columns * Q4_HALF_MMA_OUT_PER_GROUP;
            let shape =
                HalfMmaMatmulShape::new(Q4_HALF_MMA_ROWS_PER_GROUP + 1, output, 256).unwrap();
            assert!(shape.has_full_output_tiles());
            assert_eq!(shape.dispatch_groups(), (columns, 2));
        }
    }

    #[test]
    fn wide_gemm_eligibility_gates_strictly_to_apple8_and_respects_override() {
        use super::{wide_gemm_eligible, MMA_F32_TO_F16_LANES, Q4_HALF_MMA_WIDE_LANES};
        let fits = |_: &'static str, _: usize| true;
        assert!(wide_gemm_eligible(true, false, false, true, fits));
        assert!(!wide_gemm_eligible(true, false, true, true, fits));
        assert!(!wide_gemm_eligible(true, true, false, true, fits));
        assert!(!wide_gemm_eligible(false, false, false, true, fits));
        assert!(!wide_gemm_eligible(true, false, false, false, fits));
        assert!(!wide_gemm_eligible(true, false, false, true, |name, _| {
            name != super::MMA_F32_TO_F16_KERNEL
        }));
        assert!(!wide_gemm_eligible(
            true,
            false,
            false,
            true,
            |_, threads| threads > MMA_F32_TO_F16_LANES.max(Q4_HALF_MMA_WIDE_LANES)
        ));
    }
}

#[cfg(test)]
mod rmsnorm_lane_tests {
    use super::{rmsnorm_lanes, MAX_THREADGROUP, RMSNORM_MAX_LANES, SIMDGROUP_WIDTH};

    /// The rule the kernel's stride rests on: the threadgroup is a whole
    /// number of simdgroups, so the kernel can fold each simdgroup and then
    /// combine them.
    #[test]
    fn the_lane_count_is_a_whole_number_of_simdgroups() {
        for width in [1usize, 17, 32, 33, 128, 256, 5120, 65536] {
            let lanes = rmsnorm_lanes(width);
            assert!(
                lanes.is_multiple_of(SIMDGROUP_WIDTH),
                "the width {width} gave {lanes} lanes, which is not a whole number of simdgroups"
            );
        }
    }

    /// The rule the device's limit rests on: the threadgroup is never wider
    /// than the device allows, and never narrower than one simdgroup.
    ///
    /// The width comes out of a checkpoint, so the rule has to hold for a
    /// width no checkpoint could hold.
    #[test]
    fn the_lane_count_fits_a_threadgroup() {
        for width in [0usize, 1, 17, 5120, usize::MAX] {
            let lanes = rmsnorm_lanes(width);
            assert!(
                (SIMDGROUP_WIDTH..=MAX_THREADGROUP).contains(&lanes),
                "the width {width} gave {lanes} lanes, which is not a threadgroup the device allows"
            );
        }
    }

    /// The widths the model dispatches fold by the widths the measurement
    /// named: the decode's hidden row by the cap, a head's row by its own
    /// width, and a row narrower than a simdgroup by one simdgroup.
    #[test]
    fn the_models_widths_take_the_measured_widths() {
        assert_eq!(rmsnorm_lanes(5120), RMSNORM_MAX_LANES);
        assert_eq!(rmsnorm_lanes(256), 256);
        assert_eq!(rmsnorm_lanes(128), 128);
        assert_eq!(rmsnorm_lanes(17), SIMDGROUP_WIDTH);
    }
}

#[cfg(test)]
mod affine_q6_q8_binding_tests {
    use super::*;

    #[test]
    fn q6_and_q8_bindings_check_exact_byte_lengths_and_alignments() {
        // 8 rows, 48 outputs, 256 inputs (4 groups of 64):
        // x: 8 * 256 * 4 = 8192
        // Q6 packed: 48 * 4 * 48 = 9216
        // Q8 packed: 48 * 256 = 12288
        // scales/biases: 48 * 4 * 2 = 384
        // out: 8 * 48 * 4 = 1536
        let q6_lens = [8192, 9216, 384, 384, 1536];
        let q8_lens = [8192, 12288, 384, 384, 1536];
        assert_eq!(q6_required_bytes(8, 48, 256).unwrap(), q6_lens);
        assert_eq!(q8_required_bytes(8, 48, 256).unwrap(), q8_lens);

        let q6_offsets = [16, 4, 2, 6, 12];
        let q6_bad_offsets = [20, 2, 3, 7, 14];
        let q6_spans =
            std::array::from_fn(|s| Range::check(q6_offsets[s], q6_lens[s], 32768).unwrap());
        check_q6_bindings(8, 48, 256, q6_spans).unwrap();

        let q8_offsets = [16, 32, 2, 6, 12];
        let q8_bad_offsets = [20, 20, 3, 7, 14];
        let q8_spans =
            std::array::from_fn(|s| Range::check(q8_offsets[s], q8_lens[s], 32768).unwrap());
        check_q8_bindings(8, 48, 256, q8_spans).unwrap();

        for slot in 0..5 {
            let mut short6 = q6_spans;
            short6[slot] = Range::check(q6_offsets[slot], q6_lens[slot] - 1, 32768).unwrap();
            assert!(matches!(
                check_q6_bindings(8, 48, 256, short6),
                Err(GpuError::RangeOutOfBounds { .. })
            ));
            let mut bad6 = q6_spans;
            bad6[slot] = Range::check(q6_bad_offsets[slot], q6_lens[slot], 32768).unwrap();
            assert!(matches!(
                check_q6_bindings(8, 48, 256, bad6),
                Err(GpuError::Encode(_))
            ));

            let mut short8 = q8_spans;
            short8[slot] = Range::check(q8_offsets[slot], q8_lens[slot] - 1, 32768).unwrap();
            assert!(matches!(
                check_q8_bindings(8, 48, 256, short8),
                Err(GpuError::RangeOutOfBounds { .. })
            ));
            let mut bad8 = q8_spans;
            bad8[slot] = Range::check(q8_bad_offsets[slot], q8_lens[slot], 32768).unwrap();
            assert!(matches!(
                check_q8_bindings(8, 48, 256, bad8),
                Err(GpuError::Encode(_))
            ));
        }

        // Large vocabulary matrices (e.g. [248320, 5120]) fit without uint overflow.
        assert!(q8_required_bytes(1, 248_320, 5120).is_ok());
        assert!(q6_required_bytes(1, 248_320, 5120).is_ok());

        // Invalid dimensions and non-64 widths are rejected.
        for (r, o, i) in [(0, 4, 64), (1, 0, 64), (1, 4, 0), (1, 4, 65), (1, 4, 96)] {
            assert!(q6_required_bytes(r, o, i).is_err());
            assert!(q8_required_bytes(r, o, i).is_err());
        }
    }

    #[test]
    fn embed_gather_bindings_reject_bad_shapes_and_short_buffers() {
        let spans_q6 = [
            Range::check(0, 10 * 2 * 48, 4096).unwrap(),
            Range::check(0, 10 * 2 * 2, 4096).unwrap(),
            Range::check(0, 10 * 2 * 2, 4096).unwrap(),
            Range::check(0, 4 * 4, 4096).unwrap(),
            Range::check(0, 4 * 128 * 4, 4096).unwrap(),
        ];
        assert_eq!(
            check_embed_affine_bindings(4, 10, 128, 48, "q6", spans_q6).unwrap(),
            512
        );
        assert!(check_embed_affine_bindings(4, 10, 100, 48, "q6", spans_q6).is_err());

        let spans_bf16 = [
            Range::check(0, 10 * 100 * 2, 4096).unwrap(),
            Range::check(0, 4 * 4, 4096).unwrap(),
            Range::check(0, 4 * 100 * 4, 4096).unwrap(),
        ];
        assert_eq!(
            check_embed_bf16_bindings(4, 10, 100, spans_bf16).unwrap(),
            400
        );
        assert!(check_embed_bf16_bindings(0, 10, 100, spans_bf16).is_err());
    }

    #[test]
    fn q4_f16_fused_up_swiglu_rejects_unpadded_output_buffer() {
        let shape_small = TensorMatmulShape::new(6, 256, 128).unwrap();
        let need_small = q4_f16_fused_up_swiglu_min_out_bytes(6, 256);
        assert_eq!(need_small, 64 * 256 * 2);
        // Unpadded FP32-sized `6 * 256 * 4 = 6144` bytes must be rejected.
        assert!(check_q4_f16_fused_up_swiglu_out(shape_small, 6 * 256 * 4).is_err());
        assert!(check_q4_f16_fused_up_swiglu_out(shape_small, need_small - 2).is_err());
        assert!(check_q4_f16_fused_up_swiglu_out(shape_small, need_small).is_ok());

        let shape_large = TensorMatmulShape::new(130, 256, 128).unwrap();
        let need_large = q4_f16_fused_up_swiglu_min_out_bytes(130, 256);
        assert_eq!(need_large, 256 * 256 * 2);
        assert!(check_q4_f16_fused_up_swiglu_out(shape_large, need_large - 2).is_err());
        assert!(check_q4_f16_fused_up_swiglu_out(shape_large, need_large).is_ok());
    }

    #[test]
    fn metal3_baseline_kernels_are_not_classified_as_tensor_only() {
        // Core Metal 3.1 kernels across nn_linear, nn_linear_row, nn_moe_grouped,
        // nn_attn_paged, dflash, and nn_core must resolve from genie.metallib.
        for baseline in [
            "q4_matmul",
            "q4_matmul_mma",
            "q4_matmul_row",
            "q4_matmul_row_group",
            "moe_route_topk_f32",
            "moe_gemm_w13_situ_q4_m64",
            "attention_paged_bf16",
            "f8e4m3_block_matmul",
            "bf16_matmul",
            "rmsnorm",
            "gpu_keepalive_touch",
            BIDIR_ATTN_F32_KERNEL,
        ] {
            assert!(
                !is_tensor_kernel_name(baseline),
                "baseline Metal 3.1 kernel '{baseline}' must not require TENSOR_METALLIB"
            );
        }

        // Metal 4.0 tensor-ops kernels across all .tensor libraries must be
        // skipped cleanly when TENSOR_METALLIB is not loaded on Metal 3 devices.
        for tensor in [
            Q4_TENSOR_KERNEL,
            MLA_ATTEND_TENSOR_KERNEL,
            "vision_seg_attention_tensor_fast_d72",
            ATTN_RELPOS_PAGED_INT8_TENSOR_GQA_SPLIT_HD128_KERNEL,
            GDN_WY_SCAN_TENSOR_C64_KERNEL,
            BIDIR_ATTN_TENSOR_D160_BF16_KERNEL,
        ] {
            assert!(
                is_tensor_kernel_name(tensor),
                "Metal 4 tensor kernel '{tensor}' must be skipped when TENSOR_METALLIB is absent"
            );
        }
    }

    #[test]
    fn q4_decode_g64_kernels_match_cpu_reference_and_reject_invalid_dims() {
        let Ok(device) = Device::open(Q4_DECODE_G64_KERNELS) else {
            return;
        };
        if !device.supports_q4_decode_g64() {
            return;
        }

        fn bf16_bits(v: f32) -> u16 {
            let b = v.to_bits();
            let lsb = (b >> 16) & 1;
            ((b.wrapping_add(0x7FFF + lsb)) >> 16) as u16
        }
        fn bf16_to_f32(u: u16) -> f32 {
            f32::from_bits((u as u32) << 16)
        }
        fn make_q4_matrix(
            device: &Device,
            out_f: usize,
            in_f: usize,
            seed: usize,
        ) -> (Buffer, Buffer, Buffer, Vec<f32>) {
            let groups = in_f / Q4_GROUP;
            let words_per_row = in_f / 8;
            let mut packed = Vec::with_capacity(out_f * words_per_row);
            let mut scales = Vec::with_capacity(out_f * groups);
            let mut biases = Vec::with_capacity(out_f * groups);
            let mut dequant = vec![0.0f32; out_f * in_f];
            for r in 0..out_f {
                for g in 0..groups {
                    let s_bits = bf16_bits(0.05 + (((r * 13 + g * 7 + seed) % 19) as f32) * 0.005);
                    let b_bits = bf16_bits(-0.4 + (((r * 11 + g * 5 + seed) % 17) as f32) * 0.04);
                    scales.push(s_bits);
                    biases.push(b_bits);
                    let s = bf16_to_f32(s_bits);
                    let b = bf16_to_f32(b_bits);
                    for w in 0..8 {
                        let mut word = 0u32;
                        for n in 0..8 {
                            let col = g * Q4_GROUP + w * 8 + n;
                            let q = ((r * 31 + col * 17 + seed * 13) % 16) as u32;
                            word |= q << (n * 4);
                            dequant[r * in_f + col] = (q as f32) * s + b;
                        }
                        packed.push(word);
                    }
                }
            }
            let p_bytes: Vec<u8> = packed.iter().flat_map(|v| v.to_le_bytes()).collect();
            let s_bytes: Vec<u8> = scales.iter().flat_map(|v| v.to_le_bytes()).collect();
            let b_bytes: Vec<u8> = biases.iter().flat_map(|v| v.to_le_bytes()).collect();
            (
                device.buffer_from_bytes(&p_bytes).unwrap(),
                device.buffer_from_bytes(&s_bytes).unwrap(),
                device.buffer_from_bytes(&b_bytes).unwrap(),
                dequant,
            )
        }
        fn matvec_f64(x: &[f32], w: &[f32], out_f: usize, in_f: usize) -> Vec<f32> {
            (0..out_f)
                .map(|r| {
                    let row = &w[r * in_f..(r + 1) * in_f];
                    row.iter()
                        .zip(x)
                        .map(|(&wv, &xv)| (wv as f64) * (xv as f64))
                        .sum::<f64>() as f32
                })
                .collect()
        }

        // Cover tail-only (K=64), 512+tail (K=576), 1024+tail (K=1088), and
        // canonical 2048 paths, with both non-multiple-of-4 and aligned out_features.
        for &(out_f, in_f) in &[(17usize, 64usize), (65, 576), (33, 1088), (128, 2048)] {
            let x_host: Vec<f32> = (0..in_f)
                .map(|i| (((i * 23 + 5) % 83) as f32) * 0.02 - 0.8)
                .collect();
            let x_bytes: Vec<u8> = x_host.iter().flat_map(|v| v.to_le_bytes()).collect();
            let x_buf = device.buffer_from_bytes(&x_bytes).unwrap();

            let (p0, s0, b0, w0) = make_q4_matrix(&device, out_f, in_f, 1);
            let (p1, s1, b1, w1) = make_q4_matrix(&device, out_f, in_f, 2);
            let (p2, s2, b2, w2) = make_q4_matrix(&device, 19, in_f, 3);

            let ref0 = matvec_f64(&x_host, &w0, out_f, in_f);
            let ref1 = matvec_f64(&x_host, &w1, out_f, in_f);
            let ref2 = matvec_f64(&x_host, &w2, 19, in_f);

            let out0 = device.buffer(out_f * 4).unwrap();
            let init_res: Vec<f32> = (0..out_f).map(|i| (i as f32) * 0.125 - 1.0).collect();
            let res_bytes: Vec<u8> = init_res.iter().flat_map(|v| v.to_le_bytes()).collect();
            let res_buf = device.buffer_from_bytes(&res_bytes).unwrap();
            let f0 = device.buffer(out_f * 4).unwrap();
            let f1 = device.buffer(out_f * 4).unwrap();
            let f2 = device.buffer(19 * 4).unwrap();
            let swiglu_buf = device.buffer(out_f * 4).unwrap();

            let enc = device.encode().unwrap();
            encode_q4_decode_g64_f32(&enc, out_f, in_f, &x_buf, &p0, &s0, &b0, &out0).unwrap();
            encode_q4_decode_g64_add_f32(&enc, out_f, in_f, &x_buf, &p0, &s0, &b0, &res_buf)
                .unwrap();
            encode_q4_decode_g64_fused3_f32(
                &enc, out_f, out_f, 19, in_f, &x_buf, &p0, &s0, &b0, &f0, &p1, &s1, &b1, &f1, &p2,
                &s2, &b2, &f2,
            )
            .unwrap();
            encode_q4_decode_g64_gate_up_swiglu_f32(
                &enc,
                out_f,
                in_f,
                &x_buf,
                &p0,
                &s0,
                &b0,
                &p1,
                &s1,
                &b1,
                &swiglu_buf,
            )
            .unwrap();
            enc.finish().unwrap();

            let tol = 2.0e-3f32;
            let got0 = out0.read_f32().unwrap();
            let got_res = res_buf.read_f32().unwrap();
            let got_f0 = f0.read_f32().unwrap();
            let got_f1 = f1.read_f32().unwrap();
            let got_f2 = f2.read_f32().unwrap();
            let got_sw = swiglu_buf.read_f32().unwrap();

            for i in 0..out_f {
                assert!(
                    (got0[i] - ref0[i]).abs() < tol,
                    "q4_decode_g64_f32 mismatch ({out_f}x{in_f})[{i}]: got={} ref={}",
                    got0[i],
                    ref0[i]
                );
                let exp_res = init_res[i] + ref0[i];
                assert!(
                    (got_res[i] - exp_res).abs() < tol,
                    "q4_decode_g64_add_f32 mismatch ({out_f}x{in_f})[{i}]: got={} ref={exp_res}",
                    got_res[i]
                );
                assert!((got_f0[i] - ref0[i]).abs() < tol);
                assert!((got_f1[i] - ref1[i]).abs() < tol);
                let g = ref0[i];
                let silu = g / (1.0 + (-g).exp());
                let exp_sw = silu * ref1[i];
                assert!(
                    (got_sw[i] - exp_sw).abs() < tol * (1.0 + exp_sw.abs()),
                    "q4_decode_g64_gate_up_swiglu_f32 mismatch ({out_f}x{in_f})[{i}]: got={} ref={exp_sw}",
                    got_sw[i]
                );
            }
            for i in 0..19 {
                assert!((got_f2[i] - ref2[i]).abs() < tol);
            }
        }

        // Negative control: reject non-64-aligned in_features and zero out_features.
        let dummy = device.buffer(256).unwrap();
        let enc_bad = device.encode().unwrap();
        assert!(
            encode_q4_decode_g64_f32(&enc_bad, 16, 96, &dummy, &dummy, &dummy, &dummy, &dummy)
                .is_err()
        );
        assert!(encode_q4_decode_g64_add_f32(
            &enc_bad, 0, 64, &dummy, &dummy, &dummy, &dummy, &dummy
        )
        .is_err());
        let _ = enc_bad.finish();
    }

    #[cfg(feature = "device-tests")]
    #[test]
    fn encoder_drop_on_encode_error_ends_encoding_without_aborting() {
        let device = Device::open(&[Q8_ROW_KERNEL]).expect("open Metal device");
        let rows = 1usize;
        let out_features = 4usize;
        let in_features = 64usize;
        let x = device
            .buffer(rows * in_features * size_of::<f32>())
            .unwrap();
        // Allocate an extra 16 bytes so an 8-byte view violates 16-byte alignment.
        let packed_parent = device
            .buffer(out_features * (in_features / 4) * size_of::<u32>() + 16)
            .unwrap();
        let packed_unaligned = device
            .buffer_view(
                &packed_parent,
                8,
                out_features * (in_features / 4) * size_of::<u32>(),
            )
            .unwrap();
        let scales = device
            .buffer(out_features * (in_features / Q8_GROUP) * size_of::<u16>())
            .unwrap();
        let biases = device
            .buffer(out_features * (in_features / Q8_GROUP) * size_of::<u16>())
            .unwrap();
        let out = device
            .buffer(rows * out_features * size_of::<f32>())
            .unwrap();

        let err = (|| -> Result<(), GpuError> {
            let encoder = device.encode()?;
            encode_q8_matmul_row(
                &encoder,
                rows,
                out_features,
                in_features,
                [&x, &packed_unaligned, &scales, &biases, &out],
            )?;
            encoder.finish()
        })()
        .expect_err("unaligned Q8 packed buffer must return Err");
        assert!(
            matches!(err, GpuError::Encode(ref msg) if msg.contains("16-byte aligned")),
            "expected alignment error, got {err:?}"
        );

        // A subsequent valid encode + finish on the same device must still succeed.
        let packed_aligned = device
            .buffer_view(
                &packed_parent,
                0,
                out_features * (in_features / 4) * size_of::<u32>(),
            )
            .unwrap();
        let encoder = device.encode().unwrap();
        encode_q8_matmul_row(
            &encoder,
            rows,
            out_features,
            in_features,
            [&x, &packed_aligned, &scales, &biases, &out],
        )
        .unwrap();
        encoder.finish().unwrap();
    }

    #[cfg(feature = "device-tests")]
    #[test]
    fn encode_q8_matmul_tensor_f16_rejects_unaligned_packed_buffer() {
        let device = Device::open(&[]).expect("open Metal device");
        let shape = TensorMatmulShape::new(8, 64, 64).unwrap();
        let x_half = device
            .buffer(q4_tensor_padded_rows(shape.rows) * shape.in_features * size_of::<u16>())
            .unwrap();
        let packed_bytes = shape.out_features * (shape.in_features / 4) * size_of::<u32>();
        let packed_parent = device.buffer(packed_bytes + 16).unwrap();
        let packed_unaligned = device.buffer_view(&packed_parent, 8, packed_bytes).unwrap();
        let scales = device
            .buffer(shape.out_features * (shape.in_features / Q8_GROUP) * size_of::<u16>())
            .unwrap();
        let biases = device
            .buffer(shape.out_features * (shape.in_features / Q8_GROUP) * size_of::<u16>())
            .unwrap();
        let out = device
            .buffer(shape.rows * shape.out_features * size_of::<f32>())
            .unwrap();

        let err = (|| -> Result<(), GpuError> {
            let encoder = device.encode()?;
            encode_q8_matmul_tensor_f16(
                &encoder,
                shape,
                &x_half,
                &packed_unaligned,
                &scales,
                &biases,
                &out,
            )?;
            encoder.finish()
        })()
        .expect_err("unaligned Q8 tensor packed buffer must return Err");
        assert!(
            matches!(err, GpuError::Encode(ref msg) if msg.contains("16-byte aligned")),
            "expected alignment error, got {err:?}"
        );
    }

    #[cfg(feature = "device-tests")]
    #[test]
    fn q8_multi_proj_kernels_match_fp64_reference_and_reject_invalid_bindings() {
        let device = Device::open(&[Q8_ROW_KERNEL]).expect("open Metal device");
        assert!(device.supports_q8_multi_proj());
        assert!(device.supports_q8_skinny_multi_proj());

        fn f32_to_bf16_bits(v: f32) -> u16 {
            let bits = v.to_bits();
            let lsb = (bits >> 16) & 1;
            bits.wrapping_add(0x7FFF + lsb).checked_shr(16).unwrap_or(0) as u16
        }
        fn bf16_to_f64(bits: u16) -> f64 {
            f64::from(f32::from_bits(u32::from(bits) << 16))
        }

        struct TestQ8Proj {
            out_features: usize,
            in_features: usize,
            quants: Vec<u8>,
            scales: Vec<u16>,
            biases: Vec<u16>,
            packed_buf: Buffer,
            scales_buf: Buffer,
            biases_buf: Buffer,
        }

        impl TestQ8Proj {
            fn build(device: &Device, out_features: usize, in_features: usize, seed: u64) -> Self {
                let groups = in_features / Q8_GROUP;
                let mut state = seed ^ 0x9e37_79b9_7f4a_7c15;
                let mut next_u32 = || -> u32 {
                    state = state
                        .wrapping_mul(6364136223846793005)
                        .wrapping_add(1442695040888963407);
                    (state >> 32) as u32
                };
                let quants: Vec<u8> = (0..out_features * in_features)
                    .map(|_| (next_u32() & 0xFF) as u8)
                    .collect();
                let scales: Vec<u16> = (0..out_features * groups)
                    .map(|_| {
                        let unit = (next_u32() as f32) / (u32::MAX as f32);
                        f32_to_bf16_bits(0.001 + unit * 0.004)
                    })
                    .collect();
                let biases: Vec<u16> = scales
                    .iter()
                    .map(|&s_bits| {
                        let s = bf16_to_f64(s_bits) as f32;
                        let jitter = ((next_u32() as f32) / (u32::MAX as f32) - 0.5) * 0.02;
                        f32_to_bf16_bits(-127.5 * s + jitter)
                    })
                    .collect();
                let mut scale_bytes = Vec::with_capacity(scales.len() * 2);
                for &s in &scales {
                    scale_bytes.extend_from_slice(&s.to_le_bytes());
                }
                let mut bias_bytes = Vec::with_capacity(biases.len() * 2);
                for &b in &biases {
                    bias_bytes.extend_from_slice(&b.to_le_bytes());
                }
                Self {
                    out_features,
                    in_features,
                    packed_buf: device.buffer_from_bytes(&quants).unwrap(),
                    scales_buf: device.buffer_from_bytes(&scale_bytes).unwrap(),
                    biases_buf: device.buffer_from_bytes(&bias_bytes).unwrap(),
                    quants,
                    scales,
                    biases,
                }
            }

            fn ref_f64(&self, x: &[f32], rows: usize) -> Vec<f32> {
                let groups = self.in_features / Q8_GROUP;
                let mut out = vec![0.0f32; rows * self.out_features];
                for r in 0..rows {
                    let xr = &x[r * self.in_features..(r + 1) * self.in_features];
                    for n in 0..self.out_features {
                        let mut acc = 0.0f64;
                        for g in 0..groups {
                            let s = bf16_to_f64(self.scales[n * groups + g]);
                            let b = bf16_to_f64(self.biases[n * groups + g]);
                            let qbase = n * self.in_features + g * Q8_GROUP;
                            let xbase = g * Q8_GROUP;
                            for i in 0..Q8_GROUP {
                                let w = f64::from(self.quants[qbase + i]) * s + b;
                                acc += f64::from(xr[xbase + i]) * w;
                            }
                        }
                        out[r * self.out_features + n] = acc as f32;
                    }
                }
                out
            }

            fn leg<'a>(&'a self, out: &'a Buffer) -> Q8Projection<'a> {
                Q8Projection {
                    out_features: self.out_features,
                    packed: &self.packed_buf,
                    scales: &self.scales_buf,
                    biases: &self.biases_buf,
                    out,
                }
            }
        }

        // Cover:
        // 1. Narrow split-K regime (`total_out <= 512 && K >= 256`: e.g. HC Separate `[64, 4] x 2048`)
        // 2. Wide heterogeneous regime (`total_out > 512`: e.g. GDN-like `[640, 320, 32, 1] x 2048`)
        // 3. Single-group edge (`K = 64`, unaligned `out` `[19, 37, 7, 1]`)
        for &(in_f, outs) in &[
            (64usize, [19usize, 37, 7, 1]),
            (2048usize, [64usize, 4, 33, 1]),
            (2048usize, [640usize, 320, 32, 1]),
        ] {
            let projs: Vec<TestQ8Proj> = outs
                .iter()
                .enumerate()
                .map(|(i, &o)| {
                    TestQ8Proj::build(&device, o, in_f, 900 + (in_f as u64) * 7 + i as u64)
                })
                .collect();

            for &rows in &[1usize, 4, 8] {
                let x_vals: Vec<f32> = (0..rows * in_f)
                    .map(|i| (((i * 37 + 13) % 101) as f32 - 50.0) * 0.03)
                    .collect();
                let mut x_bytes = Vec::with_capacity(x_vals.len() * 4);
                for &v in &x_vals {
                    x_bytes.extend_from_slice(&v.to_le_bytes());
                }
                let x_buf = device.buffer_from_bytes(&x_bytes).unwrap();
                let refs: Vec<Vec<f32>> = projs.iter().map(|p| p.ref_f64(&x_vals, rows)).collect();

                let out_p: Vec<Buffer> = outs[..2]
                    .iter()
                    .map(|&o| device.buffer(rows * o * 4).unwrap())
                    .collect();
                let out_t: Vec<Buffer> = outs[..3]
                    .iter()
                    .map(|&o| device.buffer(rows * o * 4).unwrap())
                    .collect();
                let out_q: Vec<Buffer> = outs[..4]
                    .iter()
                    .map(|&o| device.buffer(rows * o * 4).unwrap())
                    .collect();

                let enc = device.encode().unwrap();
                encode_q8_matmul_pair(
                    &enc,
                    rows,
                    in_f,
                    &x_buf,
                    [projs[0].leg(&out_p[0]), projs[1].leg(&out_p[1])],
                )
                .unwrap();
                encode_q8_matmul_triple(
                    &enc,
                    rows,
                    in_f,
                    &x_buf,
                    [
                        projs[0].leg(&out_t[0]),
                        projs[1].leg(&out_t[1]),
                        projs[2].leg(&out_t[2]),
                    ],
                )
                .unwrap();
                encode_q8_matmul_quad(
                    &enc,
                    rows,
                    in_f,
                    &x_buf,
                    [
                        projs[0].leg(&out_q[0]),
                        projs[1].leg(&out_q[1]),
                        projs[2].leg(&out_q[2]),
                        projs[3].leg(&out_q[3]),
                    ],
                )
                .unwrap();
                enc.finish().unwrap();

                let tol_abs: f32 = if rows == 1 { 1.0e-4 } else { 2.0e-2 };
                let tol_rel: f32 = if rows == 1 { 1.0e-4 } else { 5.0e-3 };
                for (tag, set) in [("pair", &out_p), ("triple", &out_t), ("quad", &out_q)] {
                    for (leg_idx, buf) in set.iter().enumerate() {
                        let got = buf.read_f32().unwrap();
                        assert_eq!(got.len(), refs[leg_idx].len());
                        for (elem_idx, (&g, &r)) in got.iter().zip(&refs[leg_idx]).enumerate() {
                            let diff = (g - r).abs();
                            assert!(
                                diff <= tol_abs.max(tol_rel * r.abs()),
                                "{tag} leg {leg_idx} (r={rows}, in={in_f}, out={})[{elem_idx}]: got={g} ref={r} diff={diff}",
                                outs[leg_idx]
                            );
                        }
                    }
                }
            }
        }

        // Negative controls:
        // 1. Misaligned packed buffer (8-byte offset violates 16-byte `uint4` requirement) on leg 1.
        let p0 = TestQ8Proj::build(&device, 16, 64, 1);
        let p1 = TestQ8Proj::build(&device, 16, 64, 2);
        let x_ok = device.buffer(64 * 4).unwrap();
        let o0 = device.buffer(16 * 4).unwrap();
        let o1 = device.buffer(16 * 4).unwrap();
        let unaligned_parent = device.buffer(16 * 64 + 16).unwrap();
        let unaligned_packed = device.buffer_view(&unaligned_parent, 8, 16 * 64).unwrap();
        let bad_leg = Q8Projection {
            out_features: 16,
            packed: &unaligned_packed,
            scales: &p1.scales_buf,
            biases: &p1.biases_buf,
            out: &o1,
        };
        let enc_bad = device.encode().unwrap();
        let err_align = encode_q8_matmul_row_pair(&enc_bad, 1, 64, &x_ok, [p0.leg(&o0), bad_leg])
            .expect_err("misaligned packed buffer on leg 1 must fail");
        assert!(matches!(err_align, GpuError::Encode(ref msg) if msg.contains("16-byte aligned")));

        // 2. Misaligned input `x` buffer (8-byte offset violates 16-byte `float4` requirement).
        let x_parent = device.buffer(64 * 4 + 16).unwrap();
        let x_unaligned = device.buffer_view(&x_parent, 8, 64 * 4).unwrap();
        let err_x =
            encode_q8_matmul_row_pair(&enc_bad, 1, 64, &x_unaligned, [p0.leg(&o0), p1.leg(&o1)])
                .expect_err("misaligned x buffer must fail");
        assert!(matches!(err_x, GpuError::Encode(ref msg) if msg.contains("16-byte aligned")));

        // 3. Undersized output span on leg 1.
        let short_o1 = device.buffer(15 * 4).unwrap();
        assert!(encode_q8_matmul_row_pair(
            &enc_bad,
            1,
            64,
            &x_ok,
            [p0.leg(&o0), p1.leg(&short_o1)],
        )
        .is_err());

        // 4. Non-64-aligned `in_features` (96) and `rows > 8` on `encode_q8_matmul_pair`.
        assert!(
            encode_q8_matmul_row_pair(&enc_bad, 1, 96, &x_ok, [p0.leg(&o0), p1.leg(&o1)]).is_err()
        );
        assert!(encode_q8_matmul_pair(&enc_bad, 9, 64, &x_ok, [p0.leg(&o0), p1.leg(&o1)]).is_err());
        let _ = enc_bad.finish();
    }

    #[cfg(feature = "device-tests")]
    #[test]
    #[ignore = "hardware timing microbenchmark; run with --ignored --nocapture"]
    fn bench_q8_multi_proj_decode_and_skinny() {
        let device = Device::open(&[Q8_ROW_KERNEL]).expect("open Metal device");
        assert!(device.supports_q8_multi_proj());
        assert!(device.supports_q8_skinny_multi_proj());

        let in_f = 2048usize;
        let groups = in_f / Q8_GROUP;

        let alloc_weight = |out_f: usize, seed: u8| -> (Buffer, Buffer, Buffer) {
            let packed = vec![seed.wrapping_mul(17).wrapping_add(3); out_f * in_f];
            let scales = vec![0x3Cu8; out_f * groups * 2];
            let biases = vec![0u8; out_f * groups * 2];
            (
                device.buffer_from_bytes(&packed).unwrap(),
                device.buffer_from_bytes(&scales).unwrap(),
                device.buffer_from_bytes(&biases).unwrap(),
            )
        };

        // Allocate cold-DRAM distinct weight sets (> 380 MB total across 30 GDN + 10 QSA + 40 MoE
        // sibling projection groups, matching canonical 40-layer hybrid MoE geometry).
        let gdn_outs = [8192usize, 4096, 32, 32];
        let qsa_outs = [8192usize, 512, 512, 128];
        let moe_outs = [128usize, 512, 512, 1];

        let gdn_layers: Vec<[(Buffer, Buffer, Buffer); 4]> = (0..12usize)
            .map(|l| std::array::from_fn(|i| alloc_weight(gdn_outs[i], (l * 4 + i) as u8)))
            .collect();
        let qsa_layers: Vec<[(Buffer, Buffer, Buffer); 4]> = (0..4usize)
            .map(|l| std::array::from_fn(|i| alloc_weight(qsa_outs[i], (60 + l * 4 + i) as u8)))
            .collect();
        let moe_layers: Vec<[(Buffer, Buffer, Buffer); 4]> = (0..16usize)
            .map(|l| std::array::from_fn(|i| alloc_weight(moe_outs[i], (90 + l * 4 + i) as u8)))
            .collect();

        for &rows in &[1usize, 4usize] {
            let x = device.buffer(rows * in_f * 4).unwrap();
            let gdn_o: [Buffer; 4] =
                std::array::from_fn(|i| device.buffer(rows * gdn_outs[i] * 4).unwrap());
            let qsa_o: [Buffer; 4] =
                std::array::from_fn(|i| device.buffer(rows * qsa_outs[i] * 4).unwrap());
            let moe_o: [Buffer; 4] =
                std::array::from_fn(|i| device.buffer(rows * moe_outs[i] * 4).unwrap());

            let run_step = |fused: bool| {
                let enc = device.encode().unwrap();
                // Scale 12 GDN + 4 QSA + 16 MoE ring entries across 30 GDN + 10 QSA + 40 MoE visits
                // (= 320 separate dispatches vs 80 fused dispatches, ~680 MB weight streaming/step).
                for visit in 0..30usize {
                    let w = &gdn_layers[visit % gdn_layers.len()];
                    if fused {
                        let projs = std::array::from_fn(|i| Q8Projection {
                            out_features: gdn_outs[i],
                            packed: &w[i].0,
                            scales: &w[i].1,
                            biases: &w[i].2,
                            out: &gdn_o[i],
                        });
                        encode_q8_matmul_quad(&enc, rows, in_f, &x, projs).unwrap();
                    } else {
                        for i in 0..4 {
                            encode_q8_matmul(
                                &enc,
                                rows,
                                gdn_outs[i],
                                in_f,
                                [&x, &w[i].0, &w[i].1, &w[i].2, &gdn_o[i]],
                            )
                            .unwrap();
                        }
                    }
                }
                for visit in 0..10usize {
                    let w = &qsa_layers[visit % qsa_layers.len()];
                    if fused {
                        let projs = std::array::from_fn(|i| Q8Projection {
                            out_features: qsa_outs[i],
                            packed: &w[i].0,
                            scales: &w[i].1,
                            biases: &w[i].2,
                            out: &qsa_o[i],
                        });
                        encode_q8_matmul_quad(&enc, rows, in_f, &x, projs).unwrap();
                    } else {
                        for i in 0..4 {
                            encode_q8_matmul(
                                &enc,
                                rows,
                                qsa_outs[i],
                                in_f,
                                [&x, &w[i].0, &w[i].1, &w[i].2, &qsa_o[i]],
                            )
                            .unwrap();
                        }
                    }
                }
                for visit in 0..40usize {
                    let w = &moe_layers[visit % moe_layers.len()];
                    if fused {
                        let projs = std::array::from_fn(|i| Q8Projection {
                            out_features: moe_outs[i],
                            packed: &w[i].0,
                            scales: &w[i].1,
                            biases: &w[i].2,
                            out: &moe_o[i],
                        });
                        encode_q8_matmul_quad(&enc, rows, in_f, &x, projs).unwrap();
                    } else {
                        for i in 0..4 {
                            encode_q8_matmul(
                                &enc,
                                rows,
                                moe_outs[i],
                                in_f,
                                [&x, &w[i].0, &w[i].1, &w[i].2, &moe_o[i]],
                            )
                            .unwrap();
                        }
                    }
                }
                enc.finish().unwrap();
            };

            // Continuous DVFS warmup (>= 24 command buffers).
            for i in 0..24 {
                run_step(i % 2 == 0);
            }

            let iters = 25usize;
            let mut sep_ms = Vec::with_capacity(iters);
            let mut fus_ms = Vec::with_capacity(iters);
            for _ in 0..iters {
                let t0 = std::time::Instant::now();
                run_step(false);
                sep_ms.push(t0.elapsed().as_secs_f64() * 1000.0);

                let t1 = std::time::Instant::now();
                run_step(true);
                fus_ms.push(t1.elapsed().as_secs_f64() * 1000.0);
            }
            sep_ms.sort_by(|a, b| a.partial_cmp(b).unwrap());
            fus_ms.sort_by(|a, b| a.partial_cmp(b).unwrap());
            let med_sep = sep_ms[iters / 2];
            let med_fus = fus_ms[iters / 2];
            let saved_ms = med_sep - med_fus;
            let speedup = med_sep / med_fus;
            println!(
                "[bench_q8_multi_proj rows={rows}] separate(320 dispatches)={med_sep:.3} ms vs fused(80 dispatches)={med_fus:.3} ms | saved={saved_ms:.3} ms ({speedup:.3}x)"
            );
            assert!(
                med_fus < med_sep,
                "expected fused Q8 multi-projection to beat separate dispatches at rows={rows}: sep={med_sep:.3} ms vs fus={med_fus:.3} ms"
            );
        }
    }

    #[test]
    fn bf16_row_dispatch_geometry_splits_narrow_and_pairs_wide() {
        // Standalone narrow (`N <= 512 && K >= 256`): 1 output row per TG (4-warp split-K).
        assert_eq!(bf16_row_dispatch(1, 1, 2048), (1, 1, BF16_ROW_LANES));
        assert_eq!(bf16_row_dispatch(1, 32, 2048), (32, 1, BF16_ROW_LANES));
        assert_eq!(bf16_row_dispatch(1, 256, 2048), (256, 1, BF16_ROW_LANES));
        assert_eq!(bf16_row_dispatch(1, 512, 256), (512, 1, BF16_ROW_LANES));
        // Medium (`512 < N <= 2048 && K >= 1024`): 4 output rows per TG (zero-barrier 1 row/SG).
        assert_eq!(bf16_row_dispatch(1, 513, 2048), (129, 1, BF16_ROW_LANES));
        assert_eq!(bf16_row_dispatch(1, 2048, 2048), (512, 1, BF16_ROW_LANES));
        // Short K (`K < 1024` for medium, `K < 256` for narrow) or wide N (`N > 2048`): 8 rows/TG.
        assert_eq!(bf16_row_dispatch(1, 512, 64), (64, 1, BF16_ROW_LANES));
        assert_eq!(bf16_row_dispatch(1, 2048, 512), (256, 1, BF16_ROW_LANES));
        assert_eq!(bf16_row_dispatch(1, 2049, 2048), (257, 1, BF16_ROW_LANES));
        assert_eq!(bf16_row_dispatch(1, 8192, 2048), (1024, 1, BF16_ROW_LANES));
        // Multi-projection MoE quad `[256, 512, 512, 1] x 2048` (`total_out = 1281`):
        // medium 4 rows/TG on `> 4` legs + split-K on `out == 1` -> `64 + 128 + 128 + 1 = 321` TGs.
        let quad_legs = [256usize, 512, 512, 1];
        let total_out: usize = quad_legs.iter().sum();
        let groups: Vec<usize> = quad_legs
            .iter()
            .map(|&o| bf16_row_leg_groups(total_out, o, 2048))
            .collect();
        assert_eq!(groups, vec![64, 128, 128, 1]);
        assert_eq!(groups.iter().sum::<usize>(), 321);
        // Leg with `out_features <= 4` in a medium quad stays wide (avoids `div_ceil(4) == 1` ambiguity).
        assert_eq!(bf16_row_leg_groups(1281, 4, 2048), 1);
    }

    #[cfg(feature = "device-tests")]
    #[test]
    fn bf16_matmul_row_and_siblings_match_fp64_reference() {
        let device = Device::open(&[BF16_ROW_KERNEL]).expect("open Metal device");
        assert!(device.supports_bf16_row());
        assert!(device.supports_bf16_multi_proj());

        fn f32_to_bf16_bits(v: f32) -> u16 {
            let bits = v.to_bits();
            let lsb = (bits >> 16) & 1;
            bits.wrapping_add(0x7FFF + lsb).checked_shr(16).unwrap_or(0) as u16
        }
        fn bf16_to_f64(bits: u16) -> f64 {
            f64::from(f32::from_bits(u32::from(bits) << 16))
        }
        fn next_val(state: &mut u64, scale: f32) -> f32 {
            *state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let u = ((*state >> 40) as f32) / ((1u32 << 24) as f32);
            (u * 2.0 - 1.0) * scale
        }
        fn upload_f32(device: &Device, vals: &[f32]) -> Buffer {
            let mut bytes = Vec::with_capacity(vals.len() * 4);
            for &v in vals {
                bytes.extend_from_slice(&v.to_le_bytes());
            }
            device.buffer_from_bytes(&bytes).unwrap()
        }
        fn upload_u16(device: &Device, vals: &[u16]) -> Buffer {
            let mut bytes = Vec::with_capacity(vals.len() * 2);
            for &v in vals {
                bytes.extend_from_slice(&v.to_le_bytes());
            }
            device.buffer_from_bytes(&bytes).unwrap()
        }
        fn read_f32(buf: &Buffer, count: usize) -> Vec<f32> {
            buf.read_range_f32(0, count).unwrap()
        }
        fn cpu_bf16_matmul_f64(
            x: &[f32],
            w: &[u16],
            rows: usize,
            out_f: usize,
            in_f: usize,
        ) -> Vec<f64> {
            let mut out = vec![0.0f64; rows * out_f];
            for r in 0..rows {
                for n in 0..out_f {
                    let mut sum = 0.0f64;
                    for k in 0..in_f {
                        sum += f64::from(x[r * in_f + k]) * bf16_to_f64(w[n * in_f + k]);
                    }
                    out[r * out_f + n] = sum;
                }
            }
            out
        }
        fn assert_close(got: &[f32], want: &[f64], label: &str) {
            assert_eq!(got.len(), want.len(), "{label}: length mismatch");
            let max_ref = want.iter().map(|v| v.abs()).fold(1.0f64, f64::max);
            for (i, (&g, &w)) in got.iter().zip(want.iter()).enumerate() {
                assert!(g.is_finite(), "{label}[{i}] non-finite: {g}");
                let err = (f64::from(g) - w).abs();
                let tol = 1e-4 + 1e-4 * max_ref.max(w.abs());
                assert!(
                    err <= tol,
                    "{label}[{i}] mismatch: got={g} ref={w} err={err:.3e} tol={tol:.3e}"
                );
            }
        }

        // 1. Standalone `bf16_matmul_row` matrix across narrow split-K, wide 2-row/SG,
        //    odd `N`, `K % 8 != 0` (`2044`), `4304`, and short `K = 64`.
        let mut rng = 0x1234_5678_9abc_def0u64;
        let single_shapes: &[(usize, usize)] = &[
            (1, 64),
            (1, 2048),
            (32, 256),
            (32, 2044),
            (128, 512),
            (256, 2048),
            (512, 256),
            (512, 2044),
            (513, 2048),
            (513, 4304),
            (2048, 2048),
            (4096, 4096),
            (8192, 2048),
            (33, 65),
        ];
        for &(n, k) in single_shapes {
            let inv_s = 1.0f32 / (k as f32).sqrt();
            let x_vals: Vec<f32> = (0..k).map(|_| next_val(&mut rng, 1.0)).collect();
            let w_vals: Vec<u16> = (0..n * k)
                .map(|_| f32_to_bf16_bits(next_val(&mut rng, inv_s)))
                .collect();
            let x_buf = upload_f32(&device, &x_vals);
            let w_buf = upload_u16(&device, &w_vals);
            let o_buf = device.buffer(n * 4).unwrap();
            let enc = device.encode().unwrap();
            encode_bf16_matmul_row(&enc, 1, n, k, &x_buf, &w_buf, &o_buf).unwrap();
            enc.finish().unwrap();
            let got = read_f32(&o_buf, n);
            let want = cpu_bf16_matmul_f64(&x_vals, &w_vals, 1, n, k);
            assert_close(&got, &want, &format!("bf16_matmul_row(1x{n}x{k})"));
        }

        // 2. Sub-buffer offsets (`2B` unaligned weight offset, `4B` unaligned x offset,
        //    exercising both the `ushort4` 8B path and scalar fallback on narrow and wide N).
        for &(n, k, x_off_elems, w_off_elems) in &[
            (256usize, 2048usize, 1usize, 1usize),
            (513usize, 2048usize, 1usize, 1usize),
            (513usize, 2044usize, 0usize, 4usize),
            (128usize, 512usize, 2usize, 3usize),
        ] {
            let inv_s = 1.0f32 / (k as f32).sqrt();
            let mut x_parent = vec![0.0f32; x_off_elems + k];
            for v in &mut x_parent[x_off_elems..] {
                *v = next_val(&mut rng, 1.0);
            }
            let mut w_parent = vec![0u16; w_off_elems + n * k];
            for v in &mut w_parent[w_off_elems..] {
                *v = f32_to_bf16_bits(next_val(&mut rng, inv_s));
            }
            let x_full = upload_f32(&device, &x_parent);
            let w_full = upload_u16(&device, &w_parent);
            let x_view = device.buffer_view(&x_full, x_off_elems * 4, k * 4).unwrap();
            let w_view = device
                .buffer_view(&w_full, w_off_elems * 2, n * k * 2)
                .unwrap();
            let o_buf = device.buffer(n * 4).unwrap();
            let enc = device.encode().unwrap();
            encode_bf16_matmul_row(&enc, 1, n, k, &x_view, &w_view, &o_buf).unwrap();
            enc.finish().unwrap();
            let got = read_f32(&o_buf, n);
            let want =
                cpu_bf16_matmul_f64(&x_parent[x_off_elems..], &w_parent[w_off_elems..], 1, n, k);
            assert_close(
                &got,
                &want,
                &format!(
                    "bf16_matmul_row_subbuf(n={n},k={k},xoff={x_off_elems},woff={w_off_elems})"
                ),
            );
        }

        // 3. Multi-projection siblings: pair (PLE + narrow), triple, and quad (MoE `[256,512,512,1]`
        //    + GDN `[8192,4096,32,32]` + QSA `[8192,512,512,128]` + `K = 2044` unaligned).
        let run_siblings = |outs: &[usize], k: usize, rng: &mut u64| {
            let inv_s = 1.0f32 / (k as f32).sqrt();
            let x_vals: Vec<f32> = (0..k).map(|_| next_val(rng, 1.0)).collect();
            let x_buf = upload_f32(&device, &x_vals);
            let mut weights_host = Vec::with_capacity(outs.len());
            let mut weights_buf = Vec::with_capacity(outs.len());
            let mut outs_buf = Vec::with_capacity(outs.len());
            for &n in outs {
                let w: Vec<u16> = (0..n * k)
                    .map(|_| f32_to_bf16_bits(next_val(rng, inv_s)))
                    .collect();
                weights_buf.push(upload_u16(&device, &w));
                weights_host.push(w);
                outs_buf.push(device.buffer(n * 4).unwrap());
            }
            let enc = device.encode().unwrap();
            match outs.len() {
                2 => encode_bf16_matmul_row_pair(
                    &enc,
                    1,
                    k,
                    &x_buf,
                    [
                        Bf16Projection {
                            out_features: outs[0],
                            weight: &weights_buf[0],
                            out: &outs_buf[0],
                        },
                        Bf16Projection {
                            out_features: outs[1],
                            weight: &weights_buf[1],
                            out: &outs_buf[1],
                        },
                    ],
                )
                .unwrap(),
                3 => encode_bf16_matmul_row_triple(
                    &enc,
                    1,
                    k,
                    &x_buf,
                    [
                        Bf16Projection {
                            out_features: outs[0],
                            weight: &weights_buf[0],
                            out: &outs_buf[0],
                        },
                        Bf16Projection {
                            out_features: outs[1],
                            weight: &weights_buf[1],
                            out: &outs_buf[1],
                        },
                        Bf16Projection {
                            out_features: outs[2],
                            weight: &weights_buf[2],
                            out: &outs_buf[2],
                        },
                    ],
                )
                .unwrap(),
                4 => encode_bf16_matmul_row_quad(
                    &enc,
                    1,
                    k,
                    &x_buf,
                    [
                        Bf16Projection {
                            out_features: outs[0],
                            weight: &weights_buf[0],
                            out: &outs_buf[0],
                        },
                        Bf16Projection {
                            out_features: outs[1],
                            weight: &weights_buf[1],
                            out: &outs_buf[1],
                        },
                        Bf16Projection {
                            out_features: outs[2],
                            weight: &weights_buf[2],
                            out: &outs_buf[2],
                        },
                        Bf16Projection {
                            out_features: outs[3],
                            weight: &weights_buf[3],
                            out: &outs_buf[3],
                        },
                    ],
                )
                .unwrap(),
                _ => unreachable!(),
            }
            enc.finish().unwrap();
            for (i, &n) in outs.iter().enumerate() {
                let got = read_f32(&outs_buf[i], n);
                let want = cpu_bf16_matmul_f64(&x_vals, &weights_host[i], 1, n, k);
                assert_close(&got, &want, &format!("bf16_sibling({outs:?},k={k})[{i}]"));
            }
        };

        run_siblings(&[8192, 2048], 2048, &mut rng);
        run_siblings(&[128, 256], 512, &mut rng);
        run_siblings(&[513, 257, 1], 2044, &mut rng);
        run_siblings(&[256, 512, 512, 1], 2048, &mut rng);
        run_siblings(&[8192, 4096, 32, 32], 2048, &mut rng);
        run_siblings(&[8192, 512, 512, 128], 2048, &mut rng);
        run_siblings(&[64, 64, 64, 1], 64, &mut rng);
    }

    #[cfg(feature = "device-tests")]
    #[test]
    fn bf16_f16a_tensor_sk4_and_gate_up_swiglu_gated_match_fp64_reference() {
        let device = Device::open(&[
            BF16_F16A_TENSOR_KERNEL,
            BF16_F16A_TENSOR_M64_KERNEL,
            BF16_F16A_TENSOR_SK4_M16_KERNEL,
            BF16_F16A_TENSOR_SK4_R8_KERNEL,
            BF16_F16A_TENSOR_SK4_N32_M16_KERNEL,
            BF16_F16A_TENSOR_SK4_N32_R32_KERNEL,
            BF16_F16A_TENSOR_SK8_R8_KERNEL,
            BF16_F16A_TENSOR_SK8_N32_M16_KERNEL,
            BF16_F16A_TENSOR_SK8_N32_R32_KERNEL,
            BF16_F16A_GATE_UP_SWIGLU_GATED_TENSOR_SK8_M16_TO_F16_KERNEL,
        ])
        .expect("open Metal device");
        if !device.supports_bf16_f16a_tensor_matmul() {
            return;
        }
        assert!(device.supports_bf16_f16a_gate_up_swiglu_gated());

        fn f32_to_bf16_bits(v: f32) -> u16 {
            let bits = v.to_bits();
            let lsb = (bits >> 16) & 1;
            bits.wrapping_add(0x7FFF + lsb).checked_shr(16).unwrap_or(0) as u16
        }
        fn bf16_to_f64(bits: u16) -> f64 {
            f64::from(f32::from_bits(u32::from(bits) << 16))
        }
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
            let h_exp = ((exp + 15) as u16) << 10;
            let h_mant = (mant >> 13) as u16;
            sign | h_exp | h_mant
        }
        fn f16_to_f64(bits: u16) -> f64 {
            let sign = if (bits & 0x8000) != 0 {
                -1.0f64
            } else {
                1.0f64
            };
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
        fn next_val(state: &mut u64, scale: f32) -> f32 {
            *state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let u = ((*state >> 40) as f32) / ((1u32 << 24) as f32);
            (u * 2.0 - 1.0) * scale
        }
        fn upload_u16(device: &Device, vals: &[u16]) -> Buffer {
            let mut bytes = Vec::with_capacity(vals.len() * 2);
            for &v in vals {
                bytes.extend_from_slice(&v.to_le_bytes());
            }
            device.buffer_from_bytes(&bytes).unwrap()
        }
        fn upload_f32(device: &Device, vals: &[f32]) -> Buffer {
            let mut bytes = Vec::with_capacity(vals.len() * 4);
            for &v in vals {
                bytes.extend_from_slice(&v.to_le_bytes());
            }
            device.buffer_from_bytes(&bytes).unwrap()
        }
        fn read_f32(buf: &Buffer, count: usize) -> Vec<f32> {
            buf.read_range_f32(0, count).unwrap()
        }
        fn read_u16(buf: &Buffer, count: usize) -> Vec<u16> {
            let bytes = buf.read_range(0, count * 2).unwrap();
            bytes
                .as_chunks::<2>()
                .0
                .iter()
                .map(|&c| u16::from_le_bytes(c))
                .collect()
        }

        let mut rng = 0xfeed_face_cafe_beefu64;

        // 1. `bf16_f16a_matmul_tensor_sk4_r8` (`M in {2, 5, 8}`) and `sk4_n32_m16`
        //    (`M in {9, 16, 25, 32}`) across aligned and unaligned `N, K`.
        for &(m, n, k) in &[
            (2usize, 256usize, 512usize),
            (5, 513, 517),
            (8, 2048, 2048),
            (8, 273, 1024),
            (9, 256, 512),
            (16, 513, 517),
            (25, 1024, 2048),
            (32, 545, 1024),
        ] {
            let inv_s = 1.0f32 / (k as f32).sqrt();
            let x_h: Vec<u16> = (0..m * k)
                .map(|_| f32_to_f16_bits(next_val(&mut rng, 1.0)))
                .collect();
            let w_b: Vec<u16> = (0..n * k)
                .map(|_| f32_to_bf16_bits(next_val(&mut rng, inv_s)))
                .collect();
            let x_buf = upload_u16(&device, &x_h);
            let w_buf = upload_u16(&device, &w_b);
            let o_buf = device.buffer(m * n * 4).unwrap();

            let enc = device.encode().unwrap();
            encode_bf16_f16a_matmul_tensor_f16(&enc, m, n, k, &x_buf, &w_buf, &o_buf).unwrap();
            enc.finish().unwrap();

            let got = read_f32(&o_buf, m * n);
            let mut want = vec![0.0f64; m * n];
            for r in 0..m {
                for c in 0..n {
                    let mut sum = 0.0f64;
                    for kk in 0..k {
                        sum += f16_to_f64(x_h[r * k + kk]) * bf16_to_f64(w_b[c * k + kk]);
                    }
                    want[r * n + c] = sum;
                }
            }
            let max_ref = want.iter().map(|v| v.abs()).fold(1.0f64, f64::max);
            let mut max_rel = 0.0f64;
            for (i, (&g, &w)) in got.iter().zip(want.iter()).enumerate() {
                assert!(g.is_finite(), "bf16_f16a({m}x{n}x{k})[{i}] non-finite: {g}");
                let rel = (f64::from(g) - w).abs() / max_ref;
                if rel > max_rel {
                    max_rel = rel;
                }
            }
            assert!(
                max_rel <= 2e-3,
                "bf16_f16a_tensor({m}x{n}x{k}) max_rel={max_rel:.4e} > 2e-3"
            );
        }

        // 1b. `bf16_f16a_matmul_tensor_sk8_r8` (`M in {2, 5, 8}`) and `sk8_n32_m16`
        //     (`M in {9, 16, 25, 32}`) across `N in {256, 512, 2048, 4096}` and
        //     `K in {1024, 2048, 4096}` (plus unaligned `N = 513`).
        for &kernel in &[
            BF16_F16A_TENSOR_SK8_R8_KERNEL,
            BF16_F16A_TENSOR_SK8_N32_M16_KERNEL,
        ] {
            let max_tg = device
                .max_threads_per_threadgroup(kernel)
                .unwrap_or_else(|| panic!("missing pipeline for {kernel}"));
            assert!(
                max_tg >= 256,
                "{kernel} max_threads_per_threadgroup={max_tg} < 256"
            );
        }
        for &(m, n, k) in &[
            (2usize, 256usize, 1024usize),
            (5, 512, 2048),
            (8, 2048, 4096),
            (8, 4096, 1024),
            (8, 513, 1024),
            (9, 256, 1024),
            (16, 512, 2048),
            (25, 2048, 1024),
            (32, 4096, 4096),
        ] {
            let inv_s = 1.0f32 / (k as f32).sqrt();
            let x_h: Vec<u16> = (0..m * k)
                .map(|_| f32_to_f16_bits(next_val(&mut rng, 1.0)))
                .collect();
            let w_b: Vec<u16> = (0..n * k)
                .map(|_| f32_to_bf16_bits(next_val(&mut rng, inv_s)))
                .collect();
            let x_buf = upload_u16(&device, &x_h);
            let w_buf = upload_u16(&device, &w_b);
            let o_buf = device.buffer(m * n * 4).unwrap();

            let enc = device.encode().unwrap();
            encode_bf16_f16a_matmul_tensor_f16(&enc, m, n, k, &x_buf, &w_buf, &o_buf).unwrap();
            enc.finish().unwrap();

            let got = read_f32(&o_buf, m * n);
            let mut want = vec![0.0f64; m * n];
            for r in 0..m {
                for c in 0..n {
                    let mut sum = 0.0f64;
                    for kk in 0..k {
                        sum += f16_to_f64(x_h[r * k + kk]) * bf16_to_f64(w_b[c * k + kk]);
                    }
                    want[r * n + c] = sum;
                }
            }
            let max_ref = want.iter().map(|v| v.abs()).fold(1.0f64, f64::max);
            let mut max_rel = 0.0f64;
            for (i, (&g, &w)) in got.iter().zip(want.iter()).enumerate() {
                assert!(
                    g.is_finite(),
                    "bf16_f16a_sk8({m}x{n}x{k})[{i}] non-finite: {g}"
                );
                let rel = (f64::from(g) - w).abs() / max_ref;
                if rel > max_rel {
                    max_rel = rel;
                }
            }
            assert!(
                max_rel <= 2e-3,
                "bf16_f16a_sk8({m}x{n}x{k}) max_rel={max_rel:.4e} > 2e-3"
            );
        }

        // 2. `bf16_f16a_matmul_gate_up_swiglu_gated_tensor_sk8_m16_to_f16`
        //    with both `has_gate = true` and `has_gate = false` across aligned & unaligned `M, N, K`.
        for &(m, n, k) in &[
            (2usize, 64usize, 512usize),
            (5, 512, 2048),
            (8, 512, 2048),
            (9, 131, 517),
            (16, 512, 1024),
            (25, 273, 512),
            (32, 512, 2048),
        ] {
            let inv_s = 1.0f32 / (k as f32).sqrt();
            let x_h: Vec<u16> = (0..m * k)
                .map(|_| f32_to_f16_bits(next_val(&mut rng, 1.0)))
                .collect();
            let wg_b: Vec<u16> = (0..n * k)
                .map(|_| f32_to_bf16_bits(next_val(&mut rng, inv_s)))
                .collect();
            let wu_b: Vec<u16> = (0..n * k)
                .map(|_| f32_to_bf16_bits(next_val(&mut rng, inv_s)))
                .collect();
            let scalar_gate: Vec<f32> = (0..m).map(|_| next_val(&mut rng, 2.0)).collect();

            let x_buf = upload_u16(&device, &x_h);
            let wg_buf = upload_u16(&device, &wg_b);
            let wu_buf = upload_u16(&device, &wu_b);
            let sg_buf = upload_f32(&device, &scalar_gate);

            for has_gate in [false, true] {
                let o_buf = device.buffer(m * n * 2).unwrap();
                let enc = device.encode().unwrap();
                encode_bf16_f16a_matmul_gate_up_swiglu_gated_tensor_sk8_m16_to_f16(
                    &enc,
                    m,
                    n,
                    k,
                    &x_buf,
                    &wg_buf,
                    &wu_buf,
                    has_gate.then_some(&sg_buf),
                    &o_buf,
                )
                .unwrap();
                enc.finish().unwrap();

                let got_h = read_u16(&o_buf, m * n);
                let mut want = vec![0.0f64; m * n];
                for r in 0..m {
                    let row_gate = if has_gate {
                        1.0f64 / (1.0f64 + (-f64::from(scalar_gate[r])).exp())
                    } else {
                        1.0f64
                    };
                    for c in 0..n {
                        let mut g_sum = 0.0f64;
                        let mut u_sum = 0.0f64;
                        for kk in 0..k {
                            let xv = f16_to_f64(x_h[r * k + kk]);
                            g_sum += xv * bf16_to_f64(wg_b[c * k + kk]);
                            u_sum += xv * bf16_to_f64(wu_b[c * k + kk]);
                        }
                        let silu_g = g_sum / (1.0f64 + (-g_sum).exp());
                        want[r * n + c] = silu_g * u_sum * row_gate;
                    }
                }
                let max_ref = want.iter().map(|v| v.abs()).fold(1.0f64, f64::max);
                let mut max_rel = 0.0f64;
                for (i, (&gh, &w)) in got_h.iter().zip(want.iter()).enumerate() {
                    let g = f16_to_f64(gh);
                    assert!(
                        g.is_finite(),
                        "bf16_gate_up_swiglu(m={m},n={n},k={k},gate={has_gate})[{i}] non-finite: {g}"
                    );
                    let rel = (g - w).abs() / max_ref;
                    if rel > max_rel {
                        max_rel = rel;
                    }
                }
                assert!(
                    max_rel <= 2e-3,
                    "bf16_gate_up_swiglu(m={m},n={n},k={k},gate={has_gate}) max_rel={max_rel:.4e} > 2e-3"
                );
            }
        }
    }

    #[cfg(feature = "device-tests")]
    #[test]
    fn bf16_f16a_tensor_r32_and_sk8_k512_match_fp64_with_nan_tail_poisoning() {
        let device = Device::open(&[
            BF16_F16A_TENSOR_KERNEL,
            BF16_F16A_TENSOR_M64_KERNEL,
            BF16_F16A_TENSOR_SK4_M16_KERNEL,
            BF16_F16A_TENSOR_SK4_R8_KERNEL,
            BF16_F16A_TENSOR_SK4_N32_M16_KERNEL,
            BF16_F16A_TENSOR_SK4_N32_R32_KERNEL,
            BF16_F16A_TENSOR_SK8_R8_KERNEL,
            BF16_F16A_TENSOR_SK8_N32_M16_KERNEL,
            BF16_F16A_TENSOR_SK8_N32_R32_KERNEL,
        ])
        .expect("open Metal device");
        if !device.supports_bf16_f16a_tensor_matmul() {
            return;
        }
        assert!(
            device
                .max_threads_per_threadgroup(BF16_F16A_TENSOR_SK8_N32_R32_KERNEL)
                .unwrap_or(0)
                >= 256,
            "bf16_f16a_matmul_tensor_sk8_n32_r32 must support >= 256 threads/TG"
        );
        assert!(
            device
                .max_threads_per_threadgroup(BF16_F16A_TENSOR_SK4_N32_R32_KERNEL)
                .unwrap_or(0)
                >= 128,
            "bf16_f16a_matmul_tensor_sk4_n32_r32 must support >= 128 threads/TG"
        );

        fn f32_to_bf16_bits(v: f32) -> u16 {
            let bits = v.to_bits();
            let lsb = (bits >> 16) & 1;
            bits.wrapping_add(0x7FFF + lsb).checked_shr(16).unwrap_or(0) as u16
        }
        fn bf16_to_f64(bits: u16) -> f64 {
            f64::from(f32::from_bits(u32::from(bits) << 16))
        }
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
            let h_exp = ((exp + 15) as u16) << 10;
            let h_mant = (mant >> 13) as u16;
            sign | h_exp | h_mant
        }
        fn f16_to_f64(bits: u16) -> f64 {
            let sign = if (bits & 0x8000) != 0 {
                -1.0f64
            } else {
                1.0f64
            };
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
        fn next_val(state: &mut u64, scale: f32) -> f32 {
            *state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
            let u = ((*state >> 33) as u32) as f32 / (u32::MAX as f32 * 0.5);
            (u - 1.0) * scale
        }
        fn upload_u16(device: &Device, vals: &[u16]) -> Buffer {
            let mut bytes = Vec::with_capacity(vals.len() * 2);
            for &v in vals {
                bytes.extend_from_slice(&v.to_le_bytes());
            }
            device.buffer_from_bytes(&bytes).unwrap()
        }
        fn read_f32(buf: &Buffer, count: usize) -> Vec<f32> {
            let bytes = buf.read_range(0, count * 4).unwrap();
            bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|&c| f32::from_le_bytes(c))
                .collect()
        }

        let mut rng = 0x52_cafe_babe_1234u64;
        // Cover:
        // - `K = 512` `sk8_r8` (`shared_down_proj` `[2048, 512]`)
        // - `out_features = 256 <= 512` zero-regression guard (`router_gate` stays on `sk4_m16`)
        // - `rows in {17, 23, 31, 32}` for both `sk8_n32_r32` (`N in {513, 2048}`) and
        //   `sk4_n32_r32` (`N in {4128, 4129}`) across aligned & unaligned `N` with `0x7E00`
        //   FP16 quiet-NaN tail-row poisoning on rows `m..32`.
        let cases: &[(usize, usize, usize, &str)] = &[
            (8, 2048, 512, BF16_F16A_TENSOR_SK8_R8_KERNEL),
            (8, 256, 2048, BF16_F16A_TENSOR_SK4_M16_KERNEL),
            (17, 2048, 512, BF16_F16A_TENSOR_SK8_N32_R32_KERNEL),
            (23, 513, 512, BF16_F16A_TENSOR_SK8_N32_R32_KERNEL),
            (31, 513, 512, BF16_F16A_TENSOR_SK8_N32_R32_KERNEL),
            (32, 2048, 512, BF16_F16A_TENSOR_SK8_N32_R32_KERNEL),
            (17, 4129, 512, BF16_F16A_TENSOR_SK4_N32_R32_KERNEL),
            (23, 4128, 512, BF16_F16A_TENSOR_SK4_N32_R32_KERNEL),
            (31, 4129, 512, BF16_F16A_TENSOR_SK4_N32_R32_KERNEL),
            (32, 4128, 512, BF16_F16A_TENSOR_SK4_N32_R32_KERNEL),
        ];

        for &(m, n, k, expected_kernel) in cases {
            let inv_s = 1.0f32 / (k as f32).sqrt();
            // Allocate 32 rows and poison tail rows `m..32` with FP16 quiet NaN (`0x7E00`).
            let mut x_h = vec![0x7E00u16; 32 * k];
            for v in x_h.iter_mut().take(m * k) {
                *v = f32_to_f16_bits(next_val(&mut rng, 1.0));
            }
            let w_b: Vec<u16> = (0..n * k)
                .map(|_| f32_to_bf16_bits(next_val(&mut rng, inv_s)))
                .collect();
            let x_buf = upload_u16(&device, &x_h);
            let w_buf = upload_u16(&device, &w_b);
            let o_buf = device.buffer(m * n * 4).unwrap();

            let instrument = std::sync::Arc::new(crate::attribution::Instrument::new());
            let setting = crate::attribution::Setting {
                instrument: instrument.clone(),
                split: crate::attribution::Split::Off,
                wait_each: false,
            };
            crate::attribution::with_setting(setting, || {
                let enc = device.encode().unwrap();
                encode_bf16_f16a_matmul_tensor_f16(&enc, m, n, k, &x_buf, &w_buf, &o_buf).unwrap();
                enc.finish().unwrap();
            });
            let forwards = instrument.take_forwards();
            let dispatches = &forwards[0].kernel_dispatches;
            assert_eq!(
                dispatches.get(expected_kernel).copied().unwrap_or(0),
                1,
                "bf16_f16a({m}x{n}x{k}) expected {expected_kernel}, got {dispatches:?}"
            );

            let got = read_f32(&o_buf, m * n);
            let mut want = vec![0.0f64; m * n];
            for r in 0..m {
                for c in 0..n {
                    let mut sum = 0.0f64;
                    for kk in 0..k {
                        sum += f16_to_f64(x_h[r * k + kk]) * bf16_to_f64(w_b[c * k + kk]);
                    }
                    want[r * n + c] = sum;
                }
            }
            let max_ref = want.iter().map(|v| v.abs()).fold(1.0f64, f64::max);
            let mut max_rel = 0.0f64;
            for (i, (&g, &w)) in got.iter().zip(want.iter()).enumerate() {
                assert!(
                    g.is_finite(),
                    "bf16_f16a({m}x{n}x{k})[{i}] non-finite (NaN tail leak?): {g}"
                );
                let rel = (f64::from(g) - w).abs() / max_ref;
                if rel > max_rel {
                    max_rel = rel;
                }
            }
            assert!(
                max_rel <= 2e-3,
                "bf16_f16a({m}x{n}x{k}) via {expected_kernel} max_rel={max_rel:.4e} > 2e-3"
            );
        }
    }

    #[test]
    fn deferred_commit_is_completed_requires_completed_status() {
        assert!(DeferredCommit::status_counts_as_completed(
            MTLCommandBufferStatus::Completed
        ));
        for non_completed in [
            MTLCommandBufferStatus::NotEnqueued,
            MTLCommandBufferStatus::Enqueued,
            MTLCommandBufferStatus::Committed,
            MTLCommandBufferStatus::Scheduled,
            MTLCommandBufferStatus::Error,
        ] {
            assert!(
                !DeferredCommit::status_counts_as_completed(non_completed),
                "{non_completed:?} must not count as completed"
            );
        }
        let empty = DeferredCommit {
            commands: Vec::new(),
        };
        assert!(empty.is_completed());
        empty.wait().expect("empty deferred commit succeeds");
    }

    #[cfg(feature = "device-tests")]
    #[test]
    fn deferred_commit_and_used_resources_dedup_and_clear_on_device() {
        let device = Device::open(&[]).expect("open Metal device");

        let uncommitted = device.queue.command_buffer().expect("command buffer");
        let pending = DeferredCommit {
            commands: vec![uncommitted.clone()],
        };
        assert!(!pending.is_completed());

        let completed_enc = device.encode_plain().expect("plain encoder");
        let completed = completed_enc.finish_deferred().expect("finish_deferred");
        let completed_cb = completed.commands[0].clone();
        completed.wait().expect("wait completed cb");

        let all_done = DeferredCommit {
            commands: vec![completed_cb.clone()],
        };
        assert!(all_done.is_completed());
        all_done.wait().expect("completed chain succeeds");

        let mixed = DeferredCommit {
            commands: vec![completed_cb, uncommitted],
        };
        assert!(!mixed.is_completed());

        // Under split attribution, repeated `use_resource_*` calls on the same
        // underlying `MTLBuffer` (or views of it) deduplicate and upgrade `Read` -> `Read | Write`,
        // then clear when the encoder finishes.
        let instrument = Arc::new(crate::attribution::Instrument::new());
        let setting = crate::attribution::Setting {
            instrument,
            split: crate::attribution::Split::Kernel,
            wait_each: false,
        };
        let buf = device.buffer(64).expect("buffer");
        let alias = buf.byte_slice(16, 32).expect("byte_slice alias");
        let finished_cb = crate::attribution::with_setting(setting, || {
            let enc = device.encode().expect("split encoder");
            enc.use_resource_read(&buf);
            enc.use_resource_read(&alias);
            assert_eq!(enc.used_resources.borrow().len(), 1);
            assert_eq!(
                enc.used_resources.borrow().get(&buf.raw_ptr()).unwrap().1,
                MTLResourceUsage::Read
            );
            enc.use_resource_read_write(&alias);
            assert_eq!(enc.used_resources.borrow().len(), 1);
            assert_eq!(
                enc.used_resources.borrow().get(&buf.raw_ptr()).unwrap().1,
                MTLResourceUsage::Read | MTLResourceUsage::Write
            );
            let buffers = enc.close_buffers();
            assert!(enc.used_resources.borrow().is_empty());
            buffers
        });
        for b in finished_cb {
            b.command.commit();
            b.command.wait_until_completed();
        }
    }

    #[test]
    fn bf16_matmul_tensor_epilogue_rejects_undersized_buffers_and_bf16_sized_bias() {
        let Ok(device) = Device::open(&[]) else {
            return;
        };
        let rows = 10usize;
        let padded_rows = 64usize;
        let out_features = 128usize;
        let in_features = 64usize;

        let x_ok = device.buffer(padded_rows * in_features * 2).unwrap();
        let x_unpadded = device.buffer(rows * in_features * 2).unwrap();
        let w_ok = device.buffer(out_features * in_features * 2).unwrap();
        let w_small = device.buffer(out_features * in_features * 2 - 2).unwrap();
        let bias_f32_ok = device.buffer(out_features * 4).unwrap();
        let bias_bf16_too_small = device.buffer(out_features * 2).unwrap();
        let out_bf16_ok = device.buffer(padded_rows * out_features * 2).unwrap();
        let out_bf16_unpadded = device.buffer(rows * out_features * 2).unwrap();
        let out_f32_ok = device.buffer(rows * out_features * 4).unwrap();
        let out_f32_small = device.buffer(rows * out_features * 4 - 4).unwrap();

        let enc = device.encode().unwrap();
        // Zero dims & unknown kernel refused before binding.
        assert!(matches!(
            encode_bf16_matmul_tensor_epilogue(
                &enc,
                BF16_TENSOR_BIAS_F32_KERNEL,
                0,
                out_features,
                in_features,
                &x_ok,
                &w_ok,
                &bias_f32_ok,
                &out_f32_ok,
            ),
            Err(GpuError::Encode(_))
        ));
        assert!(matches!(
            encode_bf16_matmul_tensor_epilogue(
                &enc,
                "unknown_epilogue_kernel",
                rows,
                out_features,
                in_features,
                &x_ok,
                &w_ok,
                &bias_f32_ok,
                &out_f32_ok,
            ),
            Err(GpuError::Encode(_))
        ));
        // Unpadded x_bf16 rejected.
        assert!(matches!(
            encode_bf16_matmul_tensor_epilogue(
                &enc,
                BF16_TENSOR_BIAS_F32_KERNEL,
                rows,
                out_features,
                in_features,
                &x_unpadded,
                &w_ok,
                &bias_f32_ok,
                &out_f32_ok,
            ),
            Err(GpuError::RangeOutOfBounds { .. })
        ));
        // Undersized weight rejected.
        assert!(matches!(
            encode_bf16_matmul_tensor_epilogue(
                &enc,
                BF16_TENSOR_BIAS_F32_KERNEL,
                rows,
                out_features,
                in_features,
                &x_ok,
                &w_small,
                &bias_f32_ok,
                &out_f32_ok,
            ),
            Err(GpuError::RangeOutOfBounds { .. })
        ));
        // BF16-sized bias (2 B/elem instead of F32 4 B/elem) rejected.
        assert!(matches!(
            encode_bf16_matmul_tensor_epilogue(
                &enc,
                BF16_TENSOR_BIAS_F32_KERNEL,
                rows,
                out_features,
                in_features,
                &x_ok,
                &w_ok,
                &bias_bf16_too_small,
                &out_f32_ok,
            ),
            Err(GpuError::RangeOutOfBounds { .. })
        ));
        // Undersized F32 out rejected.
        assert!(matches!(
            encode_bf16_matmul_tensor_epilogue(
                &enc,
                BF16_TENSOR_BIAS_F32_KERNEL,
                rows,
                out_features,
                in_features,
                &x_ok,
                &w_ok,
                &bias_f32_ok,
                &out_f32_small,
            ),
            Err(GpuError::RangeOutOfBounds { .. })
        ));
        // Unpadded BF16 out rejected.
        assert!(matches!(
            encode_bf16_matmul_tensor_epilogue(
                &enc,
                BF16_TENSOR_BIAS_BF16_KERNEL,
                rows,
                out_features,
                in_features,
                &x_ok,
                &w_ok,
                &bias_f32_ok,
                &out_bf16_unpadded,
            ),
            Err(GpuError::RangeOutOfBounds { .. })
        ));
        // BF16-sized bias on BF16-out kernel also rejected.
        assert!(matches!(
            encode_bf16_matmul_tensor_epilogue(
                &enc,
                BF16_TENSOR_BIAS_GELU_ERF_BF16_KERNEL,
                rows,
                out_features,
                in_features,
                &x_ok,
                &w_ok,
                &bias_bf16_too_small,
                &out_bf16_ok,
            ),
            Err(GpuError::RangeOutOfBounds { .. })
        ));
    }

    #[test]
    fn q8_and_q4_half_wide_f16_reject_misaligned_vector_views() {
        let Ok(dev) = Device::open(&[
            Q8_HALF_MMA_WIDE_KERNEL,
            Q8_HALF_MMA_WIDE_BF16_KERNEL,
            Q4_HALF_MMA_WIDE_BF16_KERNEL,
            Q4_DEQUANT_F16_TILED_KERNEL,
            Q8_DEQUANT_F16_TILED_KERNEL,
            F16_MATMUL_MMA_TILED_KERNEL,
            F16_MATMUL_MMA_TILED_BF16_KERNEL,
        ]) else {
            return;
        };
        let shape = HalfMmaMatmulShape::new(32, 64, 64).expect("valid shape");
        let x_backing = dev
            .buffer(shape.rows * shape.in_features * size_of::<u16>() + 32)
            .unwrap();
        let x_aligned = dev
            .buffer_view(
                &x_backing,
                0,
                shape.rows * shape.in_features * size_of::<u16>(),
            )
            .unwrap();
        let x_misaligned = dev
            .buffer_view(
                &x_backing,
                8,
                shape.rows * shape.in_features * size_of::<u16>(),
            )
            .unwrap();

        let [_, req_q8_packed, req_q8_scales, req_q8_biases, req_q8_out] =
            q8_required_bytes(shape.rows, shape.out_features, shape.in_features).unwrap();
        let q8_packed = dev.buffer(req_q8_packed).unwrap();
        let q8_scales = dev.buffer(req_q8_scales).unwrap();
        let q8_biases = dev.buffer(req_q8_biases).unwrap();

        let out_f32_backing = dev.buffer(req_q8_out + 16).unwrap();
        let out_f32_aligned = dev.buffer_view(&out_f32_backing, 0, req_q8_out).unwrap();
        let out_f32_misaligned = dev.buffer_view(&out_f32_backing, 4, req_q8_out).unwrap();

        let bf16_bytes = shape.rows * shape.out_features * size_of::<u16>();
        let out_bf16_backing = dev.buffer(bf16_bytes + 16).unwrap();
        let out_bf16_aligned = dev.buffer_view(&out_bf16_backing, 0, bf16_bytes).unwrap();
        let out_bf16_misaligned = dev.buffer_view(&out_bf16_backing, 2, bf16_bytes).unwrap();

        let enc = dev.encode().unwrap();
        assert!(matches!(
            encode_q8_matmul_mma_half_wide_f16(
                &enc,
                shape,
                &x_misaligned,
                &q8_packed,
                &q8_scales,
                &q8_biases,
                &out_f32_aligned,
            ),
            Err(GpuError::Encode(_))
        ));
        assert!(matches!(
            encode_q8_matmul_mma_half_wide_f16(
                &enc,
                shape,
                &x_aligned,
                &q8_packed,
                &q8_scales,
                &q8_biases,
                &out_f32_misaligned,
            ),
            Err(GpuError::Encode(_))
        ));
        assert!(matches!(
            encode_q8_matmul_mma_half_wide_f16_bf16_out(
                &enc,
                shape,
                &x_misaligned,
                &q8_packed,
                &q8_scales,
                &q8_biases,
                &out_bf16_aligned,
            ),
            Err(GpuError::Encode(_))
        ));
        assert!(matches!(
            encode_q8_matmul_mma_half_wide_f16_bf16_out(
                &enc,
                shape,
                &x_aligned,
                &q8_packed,
                &q8_scales,
                &q8_biases,
                &out_bf16_misaligned,
            ),
            Err(GpuError::Encode(_))
        ));

        let [_, req_q4_packed, req_q4_scales, req_q4_biases, _] =
            q4_required_bytes(shape.rows, shape.out_features, shape.in_features).unwrap();
        let q4_packed = dev.buffer(req_q4_packed).unwrap();
        let q4_scales = dev.buffer(req_q4_scales).unwrap();
        let q4_biases = dev.buffer(req_q4_biases).unwrap();
        assert!(matches!(
            encode_q4_matmul_mma_half_wide_f16_bf16_out(
                &enc,
                shape,
                &x_misaligned,
                &q4_packed,
                &q4_scales,
                &q4_biases,
                &out_bf16_aligned,
            ),
            Err(GpuError::Encode(_))
        ));
        assert!(matches!(
            encode_q4_matmul_mma_half_wide_f16_bf16_out(
                &enc,
                shape,
                &x_aligned,
                &q4_packed,
                &q4_scales,
                &q4_biases,
                &out_bf16_misaligned,
            ),
            Err(GpuError::Encode(_))
        ));

        // Pre-tiled Q4/Q8 siblings (`encode_f16_matmul_mma_tiled_inner`) must
        // enforce the same 16B `x_half`, 8B FP32 `out`, and 4B BF16 `out` rules.
        let w_tiled = dev
            .buffer(shape.out_features * shape.in_features * size_of::<u16>())
            .unwrap();
        assert!(matches!(
            encode_q4_matmul_mma_half_wide_tiled_f16(
                &enc,
                shape,
                &x_misaligned,
                &w_tiled,
                &q4_packed,
                &q4_scales,
                &q4_biases,
                &out_f32_aligned,
            ),
            Err(GpuError::Encode(_))
        ));
        assert!(matches!(
            encode_q4_matmul_mma_half_wide_tiled_f16(
                &enc,
                shape,
                &x_aligned,
                &w_tiled,
                &q4_packed,
                &q4_scales,
                &q4_biases,
                &out_f32_misaligned,
            ),
            Err(GpuError::Encode(_))
        ));
        assert!(matches!(
            encode_q4_matmul_mma_half_wide_tiled_f16_bf16_out(
                &enc,
                shape,
                &x_misaligned,
                &w_tiled,
                &q4_packed,
                &q4_scales,
                &q4_biases,
                &out_bf16_aligned,
            ),
            Err(GpuError::Encode(_))
        ));
        assert!(matches!(
            encode_q4_matmul_mma_half_wide_tiled_f16_bf16_out(
                &enc,
                shape,
                &x_aligned,
                &w_tiled,
                &q4_packed,
                &q4_scales,
                &q4_biases,
                &out_bf16_misaligned,
            ),
            Err(GpuError::Encode(_))
        ));
        assert!(matches!(
            encode_q8_matmul_mma_half_wide_tiled_f16(
                &enc,
                shape,
                &x_misaligned,
                &w_tiled,
                &q8_packed,
                &q8_scales,
                &q8_biases,
                &out_f32_aligned,
            ),
            Err(GpuError::Encode(_))
        ));
        assert!(matches!(
            encode_q8_matmul_mma_half_wide_tiled_f16_bf16_out(
                &enc,
                shape,
                &x_aligned,
                &w_tiled,
                &q8_packed,
                &q8_scales,
                &q8_biases,
                &out_bf16_misaligned,
            ),
            Err(GpuError::Encode(_))
        ));
        drop(enc);
    }

    fn f32_to_bf16_bits_test(v: f32) -> u16 {
        (v.to_bits() >> 16) as u16
    }

    fn bf16_bits_to_f32_test(bits: u16) -> f32 {
        f32::from_bits(u32::from(bits) << 16)
    }

    fn f32_to_f16_bits_test(v: f32) -> u16 {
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
        let h_exp = ((exp + 15) as u16) << 10;
        let h_mant = (mant >> 13) as u16;
        sign | h_exp | h_mant
    }

    fn f16_bits_to_f32_test(bits: u16) -> f32 {
        let sign = u32::from(bits >> 15) << 31;
        let exp = u32::from((bits >> 10) & 0x1F);
        let mant = u32::from(bits & 0x03FF);
        if exp == 0 {
            if mant == 0 {
                f32::from_bits(sign)
            } else {
                let v = (mant as f32) * 2.0f32.powi(-24);
                if sign != 0 {
                    -v
                } else {
                    v
                }
            }
        } else if exp == 31 {
            f32::from_bits(sign | 0x7F80_0000 | (mant << 13))
        } else {
            f32::from_bits(sign | ((exp + 112) << 23) | (mant << 13))
        }
    }

    #[test]
    fn h3_embed_gather_copy_hidden_r1_matches_weight_and_hidden() {
        let mut kernels: Vec<&'static str> = Vec::new();
        kernels.extend_from_slice(EMBED_GATHER_COPY_HIDDEN_KERNELS);
        let Ok(dev) = Device::open(&kernels) else {
            return;
        };
        let vocab = 12usize;
        let hidden = 128usize;
        let groups = hidden / Q8_GROUP;

        let tok_buf = dev
            .buffer_from_bytes(
                &[3u32, 7u32]
                    .iter()
                    .flat_map(|v| v.to_le_bytes())
                    .collect::<Vec<_>>(),
            )
            .unwrap();
        let h_src_vals: Vec<f32> = (0..3 * hidden)
            .map(|i| (i as f32 * 0.07).sin() * 2.0)
            .collect();
        let h_src = dev
            .buffer_from_bytes(
                &h_src_vals
                    .iter()
                    .flat_map(|v| v.to_le_bytes())
                    .collect::<Vec<_>>(),
            )
            .unwrap();
        let h_dst = dev.buffer(2 * hidden * size_of::<f32>()).unwrap();
        let emb_out = dev.buffer(hidden * size_of::<f32>()).unwrap();
        let draft_toks = dev.buffer(4 * size_of::<u32>()).unwrap();

        // Q8G64 embedding weights (BF16 scale & bias)
        let q8_p: Vec<u8> = (0..vocab * hidden)
            .map(|i| ((i * 19 + 5) % 251) as u8)
            .collect();
        let q8_s: Vec<u16> = vec![f32_to_bf16_bits_test(0.05); vocab * groups];
        let q8_b: Vec<u16> = vec![f32_to_bf16_bits_test(-1.2); vocab * groups];
        let q8_pb = dev.buffer_from_bytes(&q8_p).unwrap();
        let q8_sb = dev
            .buffer_from_bytes(
                &q8_s
                    .iter()
                    .flat_map(|v| v.to_le_bytes())
                    .collect::<Vec<_>>(),
            )
            .unwrap();
        let q8_bb = dev
            .buffer_from_bytes(
                &q8_b
                    .iter()
                    .flat_map(|v| v.to_le_bytes())
                    .collect::<Vec<_>>(),
            )
            .unwrap();

        let enc = dev.encode().unwrap();
        encode_embed_gather_copy_hidden_r1(
            &enc,
            vocab,
            hidden,
            EmbedWeight::Q8G64 {
                packed: &q8_pb,
                scales: &q8_sb,
                biases: &q8_bb,
            },
            &tok_buf,
            1,
            &emb_out,
            &h_src,
            2,
            &h_dst,
            1,
            Some((&draft_toks, 2)),
        )
        .unwrap();
        enc.finish().unwrap();

        assert_eq!(draft_toks.read_u32().unwrap()[2], 7);
        let got_h = h_dst.read_f32().unwrap();
        assert_eq!(
            &got_h[hidden..2 * hidden],
            &h_src_vals[2 * hidden..3 * hidden]
        );
        let got_emb = emb_out.read_f32().unwrap();
        for d in 0..hidden {
            let g = d / Q8_GROUP;
            let s = bf16_bits_to_f32_test(q8_s[7 * groups + g]);
            let b = bf16_bits_to_f32_test(q8_b[7 * groups + g]);
            let want = s * (q8_p[7 * hidden + d] as f32) + b;
            assert!((got_emb[d] - want).abs() <= 1e-5, "emb@{d}");
        }
    }

    #[test]
    fn h3_q2_q8_draft_lm_head_argmax_and_scores_match_exact_q8() {
        let mut kernels: Vec<&'static str> = Vec::new();
        kernels.extend_from_slice(Q2_DRAFT_LM_HEAD_KERNELS);
        let Ok(dev) = Device::open(&kernels) else {
            return;
        };
        let vocab = 1024usize;
        let k_dim = 256usize;
        let groups = k_dim / Q8_GROUP;

        let mut w_f32 = vec![0.0f32; vocab * k_dim];
        let mut seed = 0xD2A7_0001u64;
        let mut rand_f32 = || -> f32 {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            let u1 = (((seed >> 32) as u32) as f32 + 1.0) / ((u32::MAX as f32) + 2.0);
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            let u2 = ((seed >> 32) as u32) as f32 / (u32::MAX as f32);
            (-2.0 * u1.ln()).sqrt() * (std::f32::consts::TAU * u2).cos() * 0.25
        };
        for r in 0..vocab {
            for d in 0..k_dim {
                w_f32[r * k_dim + d] = rand_f32();
            }
        }
        let mut q8_p = vec![0u8; vocab * k_dim];
        let mut q8_s_bits = vec![0u16; vocab * groups];
        let mut q8_b_bits = vec![0u16; vocab * groups];
        for r in 0..vocab {
            for g in 0..groups {
                let sl = &w_f32[r * k_dim + g * Q8_GROUP..r * k_dim + (g + 1) * Q8_GROUP];
                let mn = sl.iter().copied().fold(f32::INFINITY, f32::min);
                let mx = sl.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let s = ((mx - mn) / 255.0).max(1e-6);
                let s16 = f32_to_bf16_bits_test(s);
                let b16 = f32_to_bf16_bits_test(mn);
                q8_s_bits[r * groups + g] = s16;
                q8_b_bits[r * groups + g] = b16;
                let sf = bf16_bits_to_f32_test(s16);
                let bf = bf16_bits_to_f32_test(b16);
                for d in 0..Q8_GROUP {
                    q8_p[r * k_dim + g * Q8_GROUP + d] =
                        ((sl[d] - bf) / sf).round().clamp(0.0, 255.0) as u8;
                }
            }
        }
        let q8_pb = dev.buffer_from_bytes(&q8_p).unwrap();
        let q8_sb = dev
            .buffer_from_bytes(
                &q8_s_bits
                    .iter()
                    .flat_map(|v| v.to_le_bytes())
                    .collect::<Vec<_>>(),
            )
            .unwrap();
        let q8_bb = dev
            .buffer_from_bytes(
                &q8_b_bits
                    .iter()
                    .flat_map(|v| v.to_le_bytes())
                    .collect::<Vec<_>>(),
            )
            .unwrap();

        let draft = Q2DraftLmHead::from_q8(&dev, &q8_pb, &q8_sb, &q8_bb, vocab, k_dim, 8, 2)
            .expect("from_q8");

        let exact_row_dot = |x_row: &[f32], row: usize| -> f32 {
            let mut acc = 0.0f32;
            for g in 0..groups {
                let s = bf16_bits_to_f32_test(q8_s_bits[row * groups + g]);
                let b = bf16_bits_to_f32_test(q8_b_bits[row * groups + g]);
                for d in 0..Q8_GROUP {
                    let qv = q8_p[row * k_dim + g * Q8_GROUP + d] as f32;
                    acc += x_row[g * Q8_GROUP + d] * (s * qv + b);
                }
            }
            acc
        };

        let out_tok = dev.buffer(4 * size_of::<u32>()).unwrap();
        for (step, &target_row) in [17usize, 300, 619, 987].iter().enumerate() {
            let mut x_q: Vec<f32> = (0..k_dim)
                .map(|d| {
                    let g = d / Q8_GROUP;
                    let s = bf16_bits_to_f32_test(q8_s_bits[target_row * groups + g]);
                    let b = bf16_bits_to_f32_test(q8_b_bits[target_row * groups + g]);
                    s * (q8_p[target_row * k_dim + d] as f32) + b + 0.05 * rand_f32()
                })
                .collect();
            let xb = dev
                .buffer_from_bytes(&x_q.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>())
                .unwrap();
            let enc = dev.encode().unwrap();
            encode_q2_q8_draft_argmax_r1(&enc, &draft, &xb, &q8_pb, &q8_sb, &q8_bb, &out_tok, step)
                .unwrap();
            enc.finish().unwrap();
            let gpu_tok = out_tok.read_u32().unwrap()[step] as usize;
            let cpu_best = (0..vocab)
                .max_by(|&a, &b| exact_row_dot(&x_q, a).total_cmp(&exact_row_dot(&x_q, b)))
                .unwrap();
            assert_eq!(gpu_tok, cpu_best, "r1 argmax step={step}");
            let _ = &mut x_q;
        }

        let m_rows = 4usize;
        let x4: Vec<f32> = (0..m_rows * k_dim)
            .map(|i| ((i as f32) * 0.09).cos() * 0.5)
            .collect();
        let x4_b = dev
            .buffer_from_bytes(&x4.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>())
            .unwrap();
        let ids_out = dev
            .buffer(m_rows * draft.num_candidates * size_of::<u32>())
            .unwrap();
        let scores_out = dev
            .buffer(m_rows * draft.num_candidates * size_of::<f32>())
            .unwrap();
        {
            let enc = dev.encode().unwrap();
            encode_q2_q8_draft_scores_r8(
                &enc,
                &draft,
                m_rows,
                &x4_b,
                &q8_pb,
                &q8_sb,
                &q8_bb,
                &ids_out,
                &scores_out,
            )
            .unwrap();
            enc.finish().unwrap();
        }
        let c_ids = ids_out.read_u32().unwrap();
        let c_scores = scores_out.read_f32().unwrap();
        for r in 0..m_rows {
            let xr = &x4[r * k_dim..(r + 1) * k_dim];
            for c in 0..draft.num_candidates {
                let idx = r * draft.num_candidates + c;
                let vid = c_ids[idx] as usize;
                assert!(vid < vocab);
                let want = exact_row_dot(xr, vid);
                assert!(
                    (c_scores[idx] - want).abs() <= 1e-3,
                    "r8 score mismatch r={r} c={c} vid={vid} gpu={} want={want}",
                    c_scores[idx]
                );
            }
        }

        // Verify multi-row `encode_q2_q8_draft_argmax_r8` (`rows = 2` hitting `_r2`, and `rows = 4`
        // hitting `_r8`) across multiple step offsets directly into GPU `out_tok_buf`.
        for &batch_rows in &[2usize, 4usize] {
            let targets: Vec<usize> = (0..batch_rows).map(|r| (17 + r * 241) % vocab).collect();
            let mut x_batch: Vec<f32> = Vec::with_capacity(batch_rows * k_dim);
            for &target_row in &targets {
                for d in 0..k_dim {
                    let g = d / Q8_GROUP;
                    let s = bf16_bits_to_f32_test(q8_s_bits[target_row * groups + g]);
                    let b = bf16_bits_to_f32_test(q8_b_bits[target_row * groups + g]);
                    x_batch.push(s * (q8_p[target_row * k_dim + d] as f32) + b + 0.05 * rand_f32());
                }
            }
            let x_b = dev
                .buffer_from_bytes(
                    &x_batch
                        .iter()
                        .flat_map(|v| v.to_le_bytes())
                        .collect::<Vec<_>>(),
                )
                .unwrap();
            let out_multi = dev.buffer(3 * batch_rows * size_of::<u32>()).unwrap();
            let enc = dev.encode().unwrap();
            for step in 0..3usize {
                encode_q2_q8_draft_argmax_r8(
                    &enc, &draft, batch_rows, &x_b, &q8_pb, &q8_sb, &q8_bb, &out_multi, step,
                )
                .unwrap();
            }
            enc.finish().unwrap();
            let got = out_multi.read_u32().unwrap();
            for step in 0..3usize {
                for r in 0..batch_rows {
                    let xr = &x_batch[r * k_dim..(r + 1) * k_dim];
                    let want = (0..vocab)
                        .max_by(|&a, &b| exact_row_dot(xr, a).total_cmp(&exact_row_dot(xr, b)))
                        .unwrap();
                    assert_eq!(
                        got[step * batch_rows + r] as usize,
                        want,
                        "r8 argmax mismatch rows={batch_rows} step={step} r={r}"
                    );
                }
            }
        }
    }

    #[test]
    fn h3_q6_matmul_skinny_f16_and_ks4_match_fp64_reference() {
        let mut kernels: Vec<&'static str> = Vec::new();
        kernels.extend_from_slice(Q6_SKINNY_F16_KERNELS);
        kernels.push(SKINNY_F32_TO_F16_ROWSUMS_KERNEL);
        let Ok(dev) = Device::open(&kernels) else {
            return;
        };

        let out_f = 192usize;
        let in_f = 512usize;
        let groups = in_f / Q6_GROUP;
        let q6_raw: Vec<u8> = (0..out_f * in_f)
            .map(|i| ((i * 29 + 3) % 64) as u8)
            .collect();
        let mut packed = vec![0u8; out_f * groups * 48];
        for r in 0..out_f {
            for q4 in 0..(in_f / 4) {
                let b = &q6_raw[r * in_f + q4 * 4..r * in_f + q4 * 4 + 4];
                let v24 = u32::from(b[0])
                    | (u32::from(b[1]) << 6)
                    | (u32::from(b[2]) << 12)
                    | (u32::from(b[3]) << 18);
                let dst = r * (groups * 48) + q4 * 3;
                packed[dst] = (v24 & 0xFF) as u8;
                packed[dst + 1] = ((v24 >> 8) & 0xFF) as u8;
                packed[dst + 2] = ((v24 >> 16) & 0xFF) as u8;
            }
        }
        let scales: Vec<u16> = (0..out_f * groups)
            .map(|i| f32_to_bf16_bits_test(0.03 + 0.005 * ((i % 7) as f32)))
            .collect();
        let biases: Vec<u16> = (0..out_f * groups)
            .map(|i| f32_to_bf16_bits_test(-0.5 + 0.1 * ((i % 5) as f32)))
            .collect();

        let p_b = dev.buffer_from_bytes(&packed).unwrap();
        let s_b = dev
            .buffer_from_bytes(
                &scales
                    .iter()
                    .flat_map(|v| v.to_le_bytes())
                    .collect::<Vec<_>>(),
            )
            .unwrap();
        let b_b = dev
            .buffer_from_bytes(
                &biases
                    .iter()
                    .flat_map(|v| v.to_le_bytes())
                    .collect::<Vec<_>>(),
            )
            .unwrap();

        for &rows in &[2usize, 4, 8, 12] {
            let x_vals: Vec<f32> = (0..rows * in_f)
                .map(|i| ((i as f32 * 0.11).sin()) * 0.6)
                .collect();
            let x_b = dev
                .buffer_from_bytes(
                    &x_vals
                        .iter()
                        .flat_map(|v| v.to_le_bytes())
                        .collect::<Vec<_>>(),
                )
                .unwrap();
            let padded = skinny_padded_rows(rows);
            let x_half = dev.buffer(padded * in_f * size_of::<u16>()).unwrap();
            let row_sums = dev.buffer(skinny_row_sums_bytes(in_f)).unwrap();
            let partials = dev.buffer(4 * rows * out_f * size_of::<f32>()).unwrap();
            let out_b = dev.buffer(rows * out_f * size_of::<f32>()).unwrap();

            let enc = dev.encode().unwrap();
            encode_skinny_f32_to_f16_rowsums(&enc, rows, in_f, &x_b, &x_half, &row_sums).unwrap();
            encode_q6_matmul_skinny_f16(
                &enc,
                rows,
                out_f,
                in_f,
                &x_half,
                &row_sums,
                &p_b,
                &s_b,
                &b_b,
                Some(&partials),
                &out_b,
            )
            .unwrap();
            enc.finish().unwrap();

            let got = out_b.read_f32().unwrap();
            for r in 0..rows {
                let x_row: Vec<f64> = x_vals[r * in_f..(r + 1) * in_f]
                    .iter()
                    .map(|&v| f64::from(f16_bits_to_f32_test(f32_to_f16_bits_test(v))))
                    .collect();
                for o in 0..out_f {
                    let mut want = 0.0f64;
                    let w_row = o;
                    for g in 0..groups {
                        let sc = f64::from(bf16_bits_to_f32_test(scales[w_row * groups + g]));
                        let bs = f64::from(bf16_bits_to_f32_test(biases[w_row * groups + g]));
                        for d in 0..Q6_GROUP {
                            let idx = g * Q6_GROUP + d;
                            let q = f64::from(q6_raw[w_row * in_f + idx]);
                            want += x_row[idx] * (sc * q + bs);
                        }
                    }
                    let err = (got[r * out_f + o] - want as f32).abs();
                    assert!(
                        err <= 2e-2,
                        "q6_skinny_f16 rows={rows} ({r},{o}) gpu={} want={want} err={err}",
                        got[r * out_f + o]
                    );
                }
            }
        }
    }

    #[test]
    fn gdn_tiled_kv_heads_parity_and_negative_control() {
        let key_heads = 2usize;
        let value_heads = 4usize;
        let key_repeat = value_heads / key_heads;
        let dk = 128usize;
        let dv = 128usize;
        let key_total = key_heads * dk;
        let value_total = value_heads * dv;
        let conv_stride = 2 * key_total + value_total;

        // Validation: bit-31 overflow must be rejected cleanly.
        assert!(GdnStepShape::new(1, 1usize << 31, dv, dk, 1usize << 31, key_total).is_err());
        assert!(
            GdnDeferredShape::new(0, 1, 1usize << 31, dv, dk, 1usize << 31, key_total).is_err()
        );
        assert!(
            GdnTreeDeferredShape::new(0, 1, 1usize << 31, dv, dk, 1usize << 31, key_total).is_err()
        );

        let Ok(dev) = Device::open(&[
            GDN_STEP_KERNEL,
            GDN_STEP_DEFERRED_KERNEL,
            GDN_STEP_TREE_DEFERRED_KERNEL,
            GDN_WY_PREP_C32_KERNEL,
            GDN_WY_SCAN_C32_KERNEL,
            GDN_WY_PREP_C64_KERNEL,
            GDN_WY_SCAN_C64_KERNEL,
            GDN_SCAN_PREFILL_F32_D128_KERNEL,
        ]) else {
            return;
        };

        let tiled_to_grouped = |vh_tiled: usize| -> usize {
            let kh = vh_tiled % key_heads;
            let rep = vh_tiled / key_heads;
            kh * key_repeat + rep
        };
        let mut seed = 0x1357_9BDF_2468_ACE0u64;
        let mut next_f32 = |scale: f32| -> f32 {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let bits = ((seed >> 40) as f32) / ((1u32 << 24) as f32);
            (bits * 2.0 - 1.0) * scale
        };

        let make_inputs = |tokens: usize, next_f32: &mut dyn FnMut(f32) -> f32| {
            let mut conv_g = vec![0.0f32; tokens * conv_stride];
            for t in 0..tokens {
                let row = &mut conv_g[t * conv_stride..(t + 1) * conv_stride];
                // Distinct Q and K per key head so grouping vs tiling visibly diverges.
                for kh in 0..key_heads {
                    let bias = if kh == 0 { 0.25f32 } else { -0.25f32 };
                    for d in 0..dk {
                        row[kh * dk + d] = (next_f32(0.2) + bias) * 0.1;
                        row[key_total + kh * dk + d] = (next_f32(0.2) - bias) * 0.1;
                    }
                }
                for vh in 0..value_heads {
                    let vbias = (vh as f32 + 1.0) * 0.15;
                    for d in 0..dv {
                        row[2 * key_total + vh * dv + d] = next_f32(0.25) + vbias;
                    }
                }
            }
            let mut g_g = vec![0.0f32; tokens * value_heads];
            let mut beta_g = vec![0.0f32; tokens * value_heads];
            for t in 0..tokens {
                for vh in 0..value_heads {
                    g_g[t * value_heads + vh] = 0.75 + 0.05 * (vh as f32) + next_f32(0.02);
                    beta_g[t * value_heads + vh] = 0.25 + 0.1 * (vh as f32) + next_f32(0.02);
                }
            }
            let mut state_g = vec![0.0f32; value_heads * dv * dk];
            for v in &mut state_g {
                *v = next_f32(0.15);
            }

            let mut conv_t = conv_g.clone();
            let mut g_t = vec![0.0f32; g_g.len()];
            let mut beta_t = vec![0.0f32; beta_g.len()];
            let mut state_t = vec![0.0f32; state_g.len()];
            for t in 0..tokens {
                let src_row = &conv_g[t * conv_stride..(t + 1) * conv_stride];
                let dst_row = &mut conv_t[t * conv_stride..(t + 1) * conv_stride];
                for vh_t in 0..value_heads {
                    let vh_g = tiled_to_grouped(vh_t);
                    dst_row[2 * key_total + vh_t * dv..2 * key_total + (vh_t + 1) * dv]
                        .copy_from_slice(
                            &src_row[2 * key_total + vh_g * dv..2 * key_total + (vh_g + 1) * dv],
                        );
                    g_t[t * value_heads + vh_t] = g_g[t * value_heads + vh_g];
                    beta_t[t * value_heads + vh_t] = beta_g[t * value_heads + vh_g];
                }
            }
            for vh_t in 0..value_heads {
                let vh_g = tiled_to_grouped(vh_t);
                state_t[vh_t * dv * dk..(vh_t + 1) * dv * dk]
                    .copy_from_slice(&state_g[vh_g * dv * dk..(vh_g + 1) * dv * dk]);
            }
            (conv_g, g_g, beta_g, state_g, conv_t, g_t, beta_t, state_t)
        };

        let assert_permuted_parity = |label: &str,
                                      tokens: usize,
                                      out_g: &[f32],
                                      state_g: &[f32],
                                      out_t: &[f32],
                                      state_t: &[f32]| {
            let mut max_out = 0.0f32;
            for t in 0..tokens {
                for vh_t in 0..value_heads {
                    let vh_g = tiled_to_grouped(vh_t);
                    for d in 0..dv {
                        let a = out_t[(t * value_heads + vh_t) * dv + d];
                        let b = out_g[(t * value_heads + vh_g) * dv + d];
                        max_out = max_out.max((a - b).abs());
                    }
                }
            }
            let mut max_st = 0.0f32;
            for vh_t in 0..value_heads {
                let vh_g = tiled_to_grouped(vh_t);
                for i in 0..(dv * dk) {
                    let a = state_t[vh_t * dv * dk + i];
                    let b = state_g[vh_g * dv * dk + i];
                    max_st = max_st.max((a - b).abs());
                }
            }
            assert!(
                max_out <= 1e-5 && max_st <= 1e-5,
                "{label}: tiled vs grouped parity failed (max_out={max_out}, max_st={max_st})"
            );
        };

        let buf_f32 = |vals: &[f32]| {
            let bytes: &[u8] =
                unsafe { std::slice::from_raw_parts(vals.as_ptr().cast(), vals.len() * 4) };
            dev.buffer_from_bytes(bytes).unwrap()
        };

        // 1. `encode_gdn_step` (single-token `T = 1` + multi-token `T = 4`).
        for tokens in [1usize, 4usize] {
            let (conv_g, g_g, beta_g, state_g, conv_t, g_t, beta_t, state_t) =
                make_inputs(tokens, &mut next_f32);
            let shape_g =
                GdnStepShape::new(tokens, value_heads, dv, dk, key_heads, key_total).unwrap();
            let shape_t = shape_g.with_tiled_kv_heads(true);

            let b_cg = buf_f32(&conv_g);
            let b_gg = buf_f32(&g_g);
            let b_bg = buf_f32(&beta_g);
            let b_sg = buf_f32(&state_g);
            let b_og = dev.buffer(tokens * value_total * 4).unwrap();

            let b_ct = buf_f32(&conv_t);
            let b_gt = buf_f32(&g_t);
            let b_bt = buf_f32(&beta_t);
            let b_st = buf_f32(&state_t);
            let b_ot = dev.buffer(tokens * value_total * 4).unwrap();

            // Negative control: running grouped (`tiled=false`) on tiled inputs must diverge.
            let b_s_neg = buf_f32(&state_t);
            let b_o_neg = dev.buffer(tokens * value_total * 4).unwrap();

            let enc = dev.encode().unwrap();
            encode_gdn_step(&enc, shape_g, &b_cg, &b_gg, &b_bg, &b_sg, &b_og).unwrap();
            encode_gdn_step(&enc, shape_t, &b_ct, &b_gt, &b_bt, &b_st, &b_ot).unwrap();
            encode_gdn_step(&enc, shape_g, &b_ct, &b_gt, &b_bt, &b_s_neg, &b_o_neg).unwrap();
            enc.finish().unwrap();

            let out_g = b_og.read_f32().unwrap();
            let out_t = b_ot.read_f32().unwrap();
            let out_neg = b_o_neg.read_f32().unwrap();
            assert_permuted_parity(
                &format!("encode_gdn_step(T={tokens})"),
                tokens,
                &out_g,
                &b_sg.read_f32().unwrap(),
                &out_t,
                &b_st.read_f32().unwrap(),
            );
            let neg_diff = out_t
                .iter()
                .zip(out_neg.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                neg_diff > 1e-3,
                "negative control failed for encode_gdn_step(T={tokens}): tiled vs grouped diff={neg_diff}"
            );
        }

        // 2. `encode_gdn_wy_prefill` (C32 & C64) and `encode_gdn_scan_prefill_f32_d128`.
        {
            let tokens = 40usize;
            let (conv_g, g_g, beta_g, state_g, conv_t, g_t, beta_t, state_t) =
                make_inputs(tokens, &mut next_f32);
            let shape_g =
                GdnStepShape::new(tokens, value_heads, dv, dk, key_heads, key_total).unwrap();
            let shape_t = shape_g.with_tiled_kv_heads(true);
            let ws_bytes =
                gdn_wy_workspace_bytes(tokens, value_heads, dv, dk, key_heads, key_total).unwrap();
            let b_ws = dev.buffer(ws_bytes).unwrap();
            let b_cg = buf_f32(&conv_g);
            let b_gg = buf_f32(&g_g);
            let b_bg = buf_f32(&beta_g);
            let b_ct = buf_f32(&conv_t);
            let b_gt = buf_f32(&g_t);
            let b_bt = buf_f32(&beta_t);

            for chunk in [GdnWyChunk::C32, GdnWyChunk::C64] {
                let b_sg = buf_f32(&state_g);
                let b_og = dev.buffer(tokens * value_total * 4).unwrap();
                let b_st = buf_f32(&state_t);
                let b_ot = dev.buffer(tokens * value_total * 4).unwrap();
                let enc = dev.encode().unwrap();
                encode_gdn_wy_prefill_chunk(
                    &enc, shape_g, chunk, &b_cg, &b_gg, &b_bg, &b_sg, &b_og, &b_ws,
                )
                .unwrap();
                encode_gdn_wy_prefill_chunk(
                    &enc, shape_t, chunk, &b_ct, &b_gt, &b_bt, &b_st, &b_ot, &b_ws,
                )
                .unwrap();
                enc.finish().unwrap();
                assert_permuted_parity(
                    &format!("encode_gdn_wy_prefill({chunk:?})"),
                    tokens,
                    &b_og.read_f32().unwrap(),
                    &b_sg.read_f32().unwrap(),
                    &b_ot.read_f32().unwrap(),
                    &b_st.read_f32().unwrap(),
                );
            }

            let b_sg = buf_f32(&state_g);
            let b_og = dev.buffer(tokens * value_total * 4).unwrap();
            let b_st = buf_f32(&state_t);
            let b_ot = dev.buffer(tokens * value_total * 4).unwrap();
            let enc = dev.encode().unwrap();
            encode_gdn_scan_prefill_f32_d128(
                &enc, shape_g, &b_cg, &b_gg, &b_bg, &b_sg, &b_og, None,
            )
            .unwrap();
            encode_gdn_scan_prefill_f32_d128(
                &enc, shape_t, &b_ct, &b_gt, &b_bt, &b_st, &b_ot, None,
            )
            .unwrap();
            enc.finish().unwrap();
            assert_permuted_parity(
                "encode_gdn_scan_prefill_f32_d128",
                tokens,
                &b_og.read_f32().unwrap(),
                &b_sg.read_f32().unwrap(),
                &b_ot.read_f32().unwrap(),
                &b_st.read_f32().unwrap(),
            );
        }

        // 3. `encode_gdn_step_deferred` & `encode_gdn_step_tree_deferred`.
        {
            let pending = 2usize;
            let tokens = 5usize;
            let (pconv_g, pg_g, pbeta_g, state_g, pconv_t, pg_t, pbeta_t, state_t) =
                make_inputs(pending, &mut next_f32);
            let (conv_g, g_g, beta_g, _, conv_t, g_t, beta_t, _) =
                make_inputs(tokens, &mut next_f32);
            let parents: [i32; 5] = [-1, 0, 0, 1, 2];
            let pbytes: &[u8] =
                unsafe { std::slice::from_raw_parts(parents.as_ptr().cast(), parents.len() * 4) };
            let b_parent = dev.buffer_from_bytes(pbytes).unwrap();

            let b_pcg = buf_f32(&pconv_g);
            let b_pgg = buf_f32(&pg_g);
            let b_pbg = buf_f32(&pbeta_g);
            let b_cg = buf_f32(&conv_g);
            let b_gg = buf_f32(&g_g);
            let b_bg = buf_f32(&beta_g);
            let b_pct = buf_f32(&pconv_t);
            let b_pgt = buf_f32(&pg_t);
            let b_pbt = buf_f32(&pbeta_t);
            let b_ct = buf_f32(&conv_t);
            let b_gt = buf_f32(&g_t);
            let b_bt = buf_f32(&beta_t);

            // `encode_gdn_step_deferred`
            let def_g =
                GdnDeferredShape::new(pending, tokens, value_heads, dv, dk, key_heads, key_total)
                    .unwrap();
            let def_t = def_g.with_tiled_kv_heads(true);
            let b_sg = buf_f32(&state_g);
            let b_og = dev.buffer(tokens * value_total * 4).unwrap();
            let b_st = buf_f32(&state_t);
            let b_ot = dev.buffer(tokens * value_total * 4).unwrap();
            let enc = dev.encode().unwrap();
            encode_gdn_step_deferred(
                &enc, def_g, &b_pcg, &b_pgg, &b_pbg, &b_cg, &b_gg, &b_bg, &b_sg, &b_og,
            )
            .unwrap();
            encode_gdn_step_deferred(
                &enc, def_t, &b_pct, &b_pgt, &b_pbt, &b_ct, &b_gt, &b_bt, &b_st, &b_ot,
            )
            .unwrap();
            enc.finish().unwrap();
            assert_permuted_parity(
                "encode_gdn_step_deferred",
                tokens,
                &b_og.read_f32().unwrap(),
                &b_sg.read_f32().unwrap(),
                &b_ot.read_f32().unwrap(),
                &b_st.read_f32().unwrap(),
            );

            // `encode_gdn_step_tree_deferred` (exercises WY tree on Apple10 or tree deferred on Apple8)
            let tree_g = GdnTreeDeferredShape::new(
                pending,
                tokens,
                value_heads,
                dv,
                dk,
                key_heads,
                key_total,
            )
            .unwrap();
            let tree_t = tree_g.with_tiled_kv_heads(true);
            let b_sg = buf_f32(&state_g);
            let b_og = dev.buffer(tokens * value_total * 4).unwrap();
            let b_st = buf_f32(&state_t);
            let b_ot = dev.buffer(tokens * value_total * 4).unwrap();
            let enc = dev.encode().unwrap();
            encode_gdn_step_tree_deferred(
                &enc, tree_g, &b_pcg, &b_pgg, &b_pbg, &b_cg, &b_gg, &b_bg, &b_parent, &b_sg, &b_og,
            )
            .unwrap();
            encode_gdn_step_tree_deferred(
                &enc, tree_t, &b_pct, &b_pgt, &b_pbt, &b_ct, &b_gt, &b_bt, &b_parent, &b_st, &b_ot,
            )
            .unwrap();
            enc.finish().unwrap();
            assert_permuted_parity(
                "encode_gdn_step_tree_deferred",
                tokens,
                &b_og.read_f32().unwrap(),
                &b_sg.read_f32().unwrap(),
                &b_ot.read_f32().unwrap(),
                &b_st.read_f32().unwrap(),
            );
        }
    }
}
