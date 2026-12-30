//! Configuration, mixed-precision zero-copy safetensors weight loading,
//! NVMe-streamed Engram BF16 slice reader, and tokenizer/chat framing for
//! `hy_v4_flash` (`Hy4-flash`) and its bundled `DFly2` (`hy_v4_flash_dfly`)
//! speculative drafter.
//!
//! `unsafe` is strictly isolated inside [`mmap`]; every other module enforces
//! `#![forbid(unsafe_code)]`.

pub mod chat;
pub mod config;
pub mod dfly2;
pub mod engram;
pub(crate) mod mmap;
pub mod model;
pub mod vision;
pub mod weights;

pub use chat::{
    expand_image_placeholders, ChatError, Hy4ChatMessage, Hy4ChatRenderOptions, Hy4ChatTemplate,
    Hy4ImagePlaceholderGrid, Hy4Tokenizer, IMAGE_SEED_BLOCK, TOK_ARG_KEY_BEGIN, TOK_ARG_KEY_END,
    TOK_ARG_VALUE_BEGIN, TOK_ARG_VALUE_END, TOK_DFLY_MASK, TOK_HY_END, TOK_HY_MIDDLE, TOK_HY_PAD,
    TOK_HY_START, TOK_IMAGE_END, TOK_IMAGE_NEWLINE, TOK_IMAGE_PAD, TOK_IMAGE_START,
    TOK_REASONING_MODE, TOK_THINK_BEGIN, TOK_THINK_END, TOK_TOOL_CALLS_BEGIN, TOK_TOOL_CALLS_END,
    TOK_TOOL_CALL_BEGIN, TOK_TOOL_CALL_END, TOK_TOOL_RESPONSE_BEGIN, TOK_TOOL_RESPONSE_END,
    TOK_VIDEO_END, TOK_VIDEO_PAD, TOK_VIDEO_START,
};
pub use config::{
    DeclaredStops, Dfly2Config, Dfly2CorrectionKind, Dfly2FusionMode, EngramStoreManifest,
    EngramTableEntry, EngramTableWeight, Hy4Config, Hy4ConfigError, Hy4EngramStorageRef,
    Hy4GenerationConfig, Hy4GgufEngramConfig, Hy4LayerAttentionKind, Hy4MlpKind,
    Hy4ModuleQuantization, Hy4QuantizationConfig, Hy4RopeParams, Hy4SpeculativeConfig,
    Hy4TextConfig, Hy4VisionConfig, ARCHITECTURES, DEFAULT_BOS_TOKEN_ID,
    DEFAULT_DFLY2_MASK_TOKEN_ID, DEFAULT_ENGRAM_NGRAM_SIZE, DEFAULT_EOS_TOKEN_ID,
    DEFAULT_PAD_TOKEN_ID, DFLY2_MODEL_TYPE, ENGRAM_ROW_DIM, HY4_DFLY_GGUF_ARCHITECTURE,
    HY4_GGUF_ARCHITECTURE, HY4_MMPROJ_PROJECTOR_TYPE, MAX_DFLY2_BLOCK_SIZE, MODEL_TYPE,
    QUANT_GROUP, QUANT_MODE,
};
pub use dfly2::{
    discover_dfly2_dir, discover_dfly2_gguf, Dfly2Discovery, Dfly2DraftOptions, Dfly2DraftTree,
    Dfly2Drafter, Dfly2GgufDiscovery, Dfly2ProposalInspection, DEFAULT_DFLY2_EARLY_CUT,
    DEFAULT_DFLY2_SHORTLIST_SIZE,
};
pub use engram::{
    EngramBatchStats, EngramCacheStats, EngramError, EngramPrefetchTicket, EngramPrefetcher,
    EngramRowSource, EngramStore, GgufBf16EngramSource, NvmeEngramSource,
    DEFAULT_ENGRAM_PREAD_THREADS, DEFAULT_GGUF_ENGRAM_CACHE_BYTES,
};
pub use model::{
    hy4_kv_bytes_per_token, hy4_swa_fixed_bytes_per_lane, required_hy4_kernels, Hy4Checkpoint,
    Hy4FlashModel, Hy4ForwardInspection, Hy4LayerTrace, Hy4LoadOptions, Hy4LogitMode,
    Hy4ModelError, Hy4MultimodalInput, Hy4OpenOptions, Hy4Session, Hy4VerifyCommit, Hy4VerifyLane,
    DEFAULT_ENGRAM_CACHE_ROWS, DEFAULT_HY4_MAX_BATCH_TOKENS, DEFAULT_HY4_MAX_CONTEXT_TOKENS,
    DEFAULT_HY4_MAX_LANES,
};
pub use vision::{
    apply_hy4_engram_vision_mask, build_hy4_engram_valid_mask, build_hy4_mrope_positions,
    build_hy4_mrope_selector, erf_f64, gelu_exact_f64, gelu_tanh_f64,
    interpolate_position_embedding, prepare_aligned_rgb_image, prepare_encoded_image,
    prepare_rgb_image, resolve_position_grid_layout, smart_resize, Hy4CpuVisionTower, Hy4ImageGrid,
    Hy4ImageSpan, Hy4MropePositions, Hy4VisionEncoder, Hy4VisionLayerCpuWeights,
    Hy4VisionReference, Hy4VisionSpecialTokens, Hy4VisionTrace, PreparedHy4Image, VisionError,
    DEFAULT_IMAGE_END_TOKEN_ID, DEFAULT_IMAGE_NEWLINE_TOKEN_ID, DEFAULT_IMAGE_START_TOKEN_ID,
    DEFAULT_IMAGE_TOKEN_ID, DEFAULT_MAX_PIXELS, DEFAULT_MIN_PIXELS, HY4_VISION_KERNELS,
    MAX_ASPECT_RATIO,
};
pub use weights::{
    dequantize_affine_block, ggml_type_to_moe_format, ggml_type_to_weight_format,
    required_hy4_flash_gguf_kernels, validate_gguf_norm_values, CheckpointPrecision, Dfly2Weights,
    DiskByteSpan, Dtype, ExpertLinear3d, ExpertW13Spans, ExpertWeightSpans,
    GgufLayerExpertDiskIndex, GgufNormClass, Hy4ExpertDiskIndex, Hy4GgufFormatSummary,
    Hy4GgufWeights, Hy4Weights, LayerExpertDiskIndex, Linear2d, Linear2dWithBias,
    MappedCompressedIndexerWeights, MappedDenseMlpWeights, MappedDfly2HiddenCorrection,
    MappedDfly2LayerWeights, MappedDfly2MtpFusion, MappedDfly2Weights, MappedHy4AttentionWeights,
    MappedHy4EngramLayerWeights, MappedHy4LayerWeights, MappedHy4MlpWeights,
    MappedHy4PerceiveWeights, MappedHy4VisionLayerWeights, MappedHy4VisionWeights,
    MappedHy4Weights, MappedIhcHead, MappedIhcLayer, MappedLatentMoeWeights, QuantBits,
    Quantized2d, Quantized3d, TensorMeta, WeightsError,
};
