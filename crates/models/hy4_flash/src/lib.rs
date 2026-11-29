//! Configuration, mixed-precision zero-copy safetensors weight loading,
//! NVMe-streamed Engram BF16 slice reader, and tokenizer/chat framing for
//! `hy_v4_flash` (`Hy4-flash`) and its bundled `DFly2` (`hy_v4_flash_dfly`)
//! speculative drafter.
//!
//! `unsafe` is strictly isolated inside [`mmap`]; every other module enforces
//! `#![forbid(unsafe_code)]`.

pub mod chat;
pub mod config;
pub mod engram;
pub(crate) mod mmap;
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
    DeclaredStops, Dfly2Config, EngramStoreManifest, EngramTableEntry, EngramTableWeight,
    Hy4Config, Hy4ConfigError, Hy4EngramStorageRef, Hy4GenerationConfig, Hy4LayerAttentionKind,
    Hy4MlpKind, Hy4ModuleQuantization, Hy4QuantizationConfig, Hy4RopeParams, Hy4SpeculativeConfig,
    Hy4TextConfig, Hy4VisionConfig, ARCHITECTURES, DEFAULT_BOS_TOKEN_ID,
    DEFAULT_DFLY2_MASK_TOKEN_ID, DEFAULT_EOS_TOKEN_ID, DEFAULT_PAD_TOKEN_ID, DFLY2_MODEL_TYPE,
    MODEL_TYPE, QUANT_GROUP, QUANT_MODE,
};
pub use engram::{
    EngramBatchStats, EngramCacheStats, EngramError, EngramPrefetcher, EngramRowSource,
    EngramStore, NvmeEngramSource,
};
pub use weights::{
    dequantize_affine_block, CheckpointPrecision, Dfly2Weights, DiskByteSpan, Dtype,
    ExpertLinear3d, ExpertW13Spans, ExpertWeightSpans, Hy4ExpertDiskIndex, Hy4Weights,
    LayerExpertDiskIndex, Linear2d, Linear2dWithBias, MappedCompressedIndexerWeights,
    MappedDenseMlpWeights, MappedDfly2HiddenCorrection, MappedDfly2LayerWeights,
    MappedDfly2MtpFusion, MappedDfly2Weights, MappedHy4AttentionWeights,
    MappedHy4EngramLayerWeights, MappedHy4LayerWeights, MappedHy4MlpWeights,
    MappedHy4PerceiveWeights, MappedHy4VisionLayerWeights, MappedHy4VisionWeights,
    MappedHy4Weights, MappedIhcHead, MappedIhcLayer, MappedLatentMoeWeights, QuantBits,
    Quantized2d, Quantized3d, TensorMeta, WeightsError,
};
