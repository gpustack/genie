//! `DeepSeek-V4.1-Flash` GGUF model crate: configuration, whole-shard
//! `MAP_PRIVATE` zero-copy weight binding, NVMe `IQ4_NL` Engram streaming,
//! authoritative `encoding.py` prompt formatting & `reasoning_effort` parser,
//! demand-paged KV/Indexer/SWA prefix snapshots, and 40-layer GPU runtime.
//!
//! `unsafe` is strictly isolated inside [`mmap`]; every other module enforces
//! `#![forbid(unsafe_code)]`.

pub mod cache;
pub mod config;
pub mod dspark;
pub mod encoding;
pub mod engram;
pub(crate) mod mmap;
pub mod model;
pub mod vision;
pub mod vision_preprocess;
pub mod weights;

pub use blocks::gguf::{
    discover_compatible_dspark, discover_compatible_mmproj, inspect_dspark_gguf,
    inspect_mmproj_gguf, DsparkDiscovery, DsparkHeaderMetadata, MmprojDiscovery,
    MmprojHeaderMetadata, MmprojPrecision,
};
pub use blocks::moe_cache::{
    plan_moe_residency, ExpertHotsetProfile, ExpertResidencyMode, ExpertResidencyPolicy,
    LayerExpertSpec, UmaResidencyInputs, UmaResidencyPlan,
};
pub use cache::{
    CompressedSourceSnapshot, CompressedSourceState, DeepSeekV4CacheError, DeepSeekV4FlashState,
    DeepSeekV4PrefixSnapshot, DsparkSwaSnapshot, DEFAULT_SWA_CHUNK_HEADROOM,
};
pub use config::{
    DeepSeekV4ConfigError, DeepSeekV4EngramConfig, DeepSeekV4FlashConfig, DeepSeekV4IndexerConfig,
    DeepSeekV4MhcConfig, DeepSeekV4MoeConfig, DeepSeekV4RopeConfig, DeepSeekV4VisionConfig,
    ARCHITECTURE, DEFAULT_CAND_PIN, DEFAULT_DSPARK_TAP_LAYERS, DEFAULT_MHC_EPS,
    DEFAULT_MHC_SINKHORN_ITERS, DEFAULT_MHC_STREAMS, DEFAULT_RMS_EPS, DEFAULT_SWIGLU_CLAMP,
    DEFAULT_VISION_ROPE_THETA, EXPERT_GATING_SQRTSOFTPLUS, VISION_PROJECTOR_TYPE,
};
pub use dspark::{
    is_dspark_sidecar_gguf, required_dspark_kernels, DsparkConfig, DsparkDraftDiagnostics,
    DsparkDraftOutput, DsparkDraftRequest, DsparkDraftState, DsparkDrafter, DsparkEncodedDraftPlan,
    DsparkError, DsparkInjectLane, DEFAULT_DSPARK_MAX_BLOCK_TOKENS, DEFAULT_DSPARK_MAX_LANES,
    DSPARK_ARCHITECTURE,
};
pub use encoding::{
    encode_case_json, encode_chat_prompt, parse_reasoning_effort, parse_reasoning_effort_json,
    resolve_reasoning_effort, ChatMessage, ChatRole, ChatToolCall, ChatToolFunction,
    EncodePromptOptions, EncodedPrompt, EncodingError, ReasoningEffort, ToolDefinition,
    ASSISTANT_TOKEN, BOS_TOKEN, DEFAULT_REASONING_EFFORT, DSML_TOKEN, EOS_TOKEN, IMAGE_PLACEHOLDER,
    INVOKE_CLOSE, INVOKE_OPEN_PREFIX, LATEST_REMINDER_TOKEN, MAX_REASONING_EFFORT,
    MIN_REASONING_EFFORT, PARAM_CLOSE, PARAM_OPEN_PREFIX, REASONING_EFFORT_ALIASES, SYSTEM_TOKEN,
    THINK_END_TOKEN, THINK_START_TOKEN, TOOL_CALLS_CLOSE, TOOL_CALLS_OPEN, TOOL_RESULT_CLOSE,
    TOOL_RESULT_OPEN, USER_TOKEN,
};
pub use engram::{
    EngramBatchStats, EngramPrefetchTicket, EngramStoreError, ExternalEngramTensor,
    NvmeIq4NlEngramStore, DEFAULT_ENGRAM_CACHE_BYTES, DEFAULT_ENGRAM_PREAD_THREADS,
    ENGRAM_DEAD_TOKEN,
};
pub use mmap::MmapError;
pub use model::{
    required_deepseek_v4_flash_kernels, DeepSeekV4FlashModel, DeepSeekV4ForwardOutput,
    DeepSeekV4InputSegment, DeepSeekV4LogitMode, DeepSeekV4ModelError, DeepSeekV4OpenOptions,
    PerplexityReport, DEFAULT_EVAL_PPL_CHUNK_TOKENS, DEFAULT_MAX_BATCH_TOKENS,
    DEFAULT_PREFILL_CHUNK_TOKENS,
};
pub use vision::{
    required_deepseek_v4_vision_kernels, DeepSeekV4VisionEncoder, DeepSeekV4VisionError,
};
pub use vision_preprocess::{
    plan_grid, preprocess_encoded_image, preprocess_rgb, round_f32_to_bf16_rne,
    DeepSeekV4ImageGrid, DeepSeekV4VisionPreprocessConfig, PreprocessedDeepSeekV4Image,
    VisionPreprocessError, DEFAULT_VISION_IMAGE_MEAN, DEFAULT_VISION_IMAGE_STD,
    DEFAULT_VISION_MAX_IMAGE_TOKENS, DEFAULT_VISION_MERGE_SIZE, DEFAULT_VISION_MIN_PIXELS,
    DEFAULT_VISION_PATCH_SIZE, PAD_GRAY_VALUE,
};
pub use weights::{
    DeepSeekV4FlashWeights, DeepSeekV4LayerWeights, DeepSeekV4MoeDiskIndex,
    DeepSeekV4MoeLayerDiskIndex, DeepSeekV4WeightsError, DenseLinearWeight, EngramLayerWeights,
    GgmlMoeTensorDiskSpan, IndexerSourceLayerWeights, KvSourceLayerWeights, RoutedExpertWeight,
};
