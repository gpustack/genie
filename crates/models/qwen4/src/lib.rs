//! Configuration, zero-copy safetensors weight loading (with loader-side
//! `G128 -> G64` metadata expansion), mmap-backed Per-Layer N-gram Embedding
//! (`PLE`), 4-stream gated hyper-connections (`HC`), Qwen Sparse Attention
//! (`QSA`), 27-layer ViT vision encoder, tokenizer/chat/reasoning/tool parser,
//! and end-to-end CPU reference for `qwen4_moe` (`Qwen4-35B-A3B`).
//!
//! `unsafe` is strictly isolated inside [`mmap`]; every other module enforces
//! `#![forbid(unsafe_code)]`.

pub mod chat;
pub mod config;
pub mod hc;
pub(crate) mod mmap;
pub mod model;
pub mod ple;
pub mod qsa;
pub mod reference;
pub mod vision;
pub mod weights;

pub use blocks::gguf::{
    discover_compatible_mmproj, inspect_mmproj_gguf, MmprojDiscovery, MmprojHeaderMetadata,
    MmprojPrecision,
};
pub use blocks::moe_cache::{
    ExpertHotsetProfile, ExpertResidencyMode, ExpertResidencyPolicy, LayerHotset, MoeCacheError,
    StepPhase, UmaResidencyPlan,
};

pub use chat::{
    parse_xml_tool_call, resolve_reasoning_effort, ChatContent, ChatError, ChatMessage, ChatRole,
    ChatToolCall, ContentPart, ParsedToolCall, Qwen4ChatTemplate, Qwen4StreamParser,
    Qwen4Tokenizer, ReasoningEffort, RenderOptions, StreamEvent, TokenizerKind,
    DEFAULT_QWEN4_CHAT_TEMPLATE, DEFAULT_QWEN_SPLIT_PATTERN,
};
pub use config::{
    is_qwen4_directory, is_qwen4_gguf_architecture, is_qwen4_gguf_backbone_header, OutputGateType,
    Qwen4Config, Qwen4ConfigError, Qwen4GgufPleMetadata, Qwen4LayerType, Qwen4ModuleQuantization,
    Qwen4MtpConfig, Qwen4QuantizationConfig, Qwen4RopeConfig, Qwen4TextConfig, Qwen4VisionConfig,
    ARCHITECTURES, DEFAULT_IMAGE_TOKEN_ID, DEFAULT_VIDEO_TOKEN_ID, DEFAULT_VISION_END_TOKEN_ID,
    DEFAULT_VISION_START_TOKEN_ID, GGUF_ARCHITECTURE, MODEL_TYPE, QUANT_GROUP_128, QUANT_GROUP_32,
    QUANT_GROUP_64, QUANT_MODE, QWEN3VL_MERGER_PROJECTOR_TYPE, TEXT_MODEL_TYPE, VISION_MODEL_TYPE,
};
pub use hc::{
    encode_gpu_linear, encode_gpu_linear_ext, encode_gpu_linear_pair,
    encode_gpu_linear_pair_with_w_tiled, encode_gpu_linear_with_w_tiled, encode_hc_inject,
    encode_hc_mix, encode_hc_mix_prefill_with_options_and_w_tiled, expand_streams_cpu,
    hc_inject_cpu, hc_mix_cpu, one_centered_norm_weights, required_hc_kernels, HcCpuLayout,
    HcCpuWeights, HcError, HcGpuLayout, HcGpuScratch, HcGpuWeights, HcMixOutput,
};
pub use model::{
    compute_chunk_prefix_ids, required_qwen4_gguf_kernels, required_qwen4_kernels,
    GdnInt8SnapshotEntry, GdnSnapshotEntry, GpuVisionSpan, PerplexityReport, PleSnapshotEntry,
    QsaIndexerFormat, QsaIndexerSnapshotState, QsaKvChunk, QsaSnapshotEntry, Qwen4Checkpoint,
    Qwen4ChunkedSnapshot, Qwen4GpuCaptureHostMeta, Qwen4GpuStateCapture, Qwen4GpuTreeBuffers,
    Qwen4InLoopCheckpoint, Qwen4Model, Qwen4ModelError, Qwen4ResidentBytes, Qwen4RuntimeOptions,
    Qwen4Session, Qwen4SessionSnapshot, Qwen4Spec1SyncLane, Qwen4SpecLaneInput, Qwen4SpecTreeSpec,
    Qwen4VisionInput, Qwen4VocabHead, Qwen4VocabularyParts, VisionInjection,
    DEFAULT_EVAL_PPL_CHUNK_TOKENS, QWEN4_KV_CHUNK_TOKENS, QWEN4_PREFILL_CHUNK_TOKENS,
};
pub use ple::{
    build_layer_multipliers, dequant_iq4_nl_row_f32, encode_ple_iq4_nl_unpack_gpu,
    encode_ple_residual_gpu, find_nth_prime_after, iq4_nl_row_bytes, is_prime, ple_forward_cpu,
    ple_forward_cpu_with_vision_mask, ple_iq4_nl_unpack_kernel, ple_residual_forward_cpu,
    splitmix64, GgufIq4NlPleTensor, GgufNvmeIq4NlPleStore, GgufPleReadaheadTicket,
    InMemoryPleTable, PleBackendReadaheadTicket, PleCpuWeights, PleError, PleGpuScratch,
    PleGpuSlab, PleGpuWeights, PleHashSpec, PleHeadLookup, PleIq4NlBatchStats, PleRowCache,
    PleState, PleStateSnapshot, PleTableBackend, PleTableSource, DEFAULT_GGUF_PLE_CACHE_BYTES,
    DEFAULT_GGUF_PLE_PREAD_THREADS, DEFAULT_PLE_CACHE_ROWS, LAYER_SEED_PRIME, PLE_GATE_EPS,
    SPLITMIX_GAMMA, SPLITMIX_M1, SPLITMIX_M2,
};
pub use qsa::{
    apply_interleaved_mrope_cpu, dense_causal_gqa_cpu, encode_qsa_attention_direct_gpu,
    encode_qsa_attention_gpu, encode_qsa_indexer_score_bf16_gpu,
    encode_qsa_indexer_score_f32q_bf16_gpu, encode_qsa_indexer_score_gpu,
    encode_qsa_indexer_score_prenormed_bf16_gpu, encode_qsa_indexer_score_prenormed_f32q_bf16_gpu,
    encode_qsa_pool_blocks_bf16_gpu, encode_qsa_pool_blocks_gpu, encode_qsa_topk_gpu,
    qsa_block_sparse_gqa_cpu, qsa_indexer_select_bf16_cpu, qsa_indexer_select_cpu,
    required_qsa_kernels, select_topk_blocks_from_scores, QsaError, QsaIndexerBf16Snapshot,
    QsaIndexerBf16State, QsaIndexerConfig, QsaIndexerCpuWeights, QsaIndexerSnapshot,
    QsaIndexerState, QsaSelection,
};
pub use reference::{
    compare_logits, GdnCpuWeights, GdnLayerState, LayerAttnCpuWeights, LayerAttnState,
    LayerPleCpuBundle, MoeCpuWeights, QsaAttnCpuWeights, QsaLayerState, Qwen4CpuCache,
    Qwen4CpuCacheSnapshot, Qwen4CpuModel, Qwen4LayerCpuWeights, ReferenceError, SwigluCpuWeights,
};
pub use vision::{
    build_2d_axial_positions, build_cu_seqlens, gelu_exact, gelu_tanh, has_deepstack_features,
    interleave_mmproj_conv3d_bf16, interpolate_position_embedding, normalize_patch_embed_weight,
    required_vision_kernels, transpose_conv3d_channels_last_bf16, vision_forward_cpu,
    Qwen4VisionCpuWeights, Qwen4VisionError, Qwen4VisionScratchArena, Qwen4VisionTower,
    VisionBlockCpuWeights, VisionGrid, VISION_NORM_EPS,
};
pub use weights::{
    bf16_to_f32, cast_metadata_to_bf16, expand_g128_metadata_to_g64_bf16, f16_to_f32,
    f32_to_bf16_rne, ggml_type_to_moe_format, ggml_type_to_weight_format, ssm_a_to_a_log, Dtype,
    ExpertDiskSpans, ExpertProjectionSpans, GgufMoeSliceSpec, GpuAffineWeight, GpuLinearWeight,
    HcLayerSpec, HcProjectionLayout, HcSlotKind, LayerExpertDiskIndex, LinearFormat,
    LinearTensorSpec, LoadedLinearBytes, MoeExpertLayout, NormWeightCentering, PleMmapLayout,
    PleMmapTable, QuantBits, Qwen4GgufFormatSummary, Qwen4GgufUploadContext, Qwen4GgufWeights,
    Qwen4UploadContext, Qwen4WeightError, Qwen4Weights, StackedLinearSpec, TensorMeta, PAD_PREFIX,
    SCALE_BUFFER_ALIGNMENT, WEIGHT_BUFFER_ALIGNMENT,
};
