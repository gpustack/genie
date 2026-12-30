#![deny(unsafe_code)]

//! `muse_glimmer` (`Muse-Glimmer-1.5-30B`) text + ViT-G/14 multimodal runtime,
//! GGUF v3 zero-copy `MAP_PRIVATE` backbone & `mmproj` loader,
//! split-KV cache (`KvPagePool` for 13 global NoPE layers + per-sequence ring
//! buffers for 39 local SWA-2048 layers), alignment-safe `PreadTransport`
//! loader, `chat_template.jinja` framing, `AneFfnHost`, DFlash-2 capture/vocab
//! bridge, teacher-forced perplexity helper, and FP64 CPU reference oracle.
//!
//! `unsafe` is strictly isolated inside `mmap`; every other module enforces
//! `#![forbid(unsafe_code)]`.

pub mod chat;
pub mod config;
pub(crate) mod ggml_dequant;
pub(crate) mod mmap;
pub mod model;
pub mod vision;
pub mod weights;

pub use chat::{
    escape_control_sequences, expand_media_placeholders, ChatContent, ChatError, ChatMessage,
    ChatRole, ChatToolCall, ContentPart, DeferredRenderMode, MuseGlimmerChatTemplate,
    MuseGlimmerTokenizer, ReasoningEffort, RenderOptions, VideoPlaceholderSpec, BOS_TOKEN,
    DEFAULT_CUTOFF_DATE, DEFAULT_MUSE_GLIMMER_CHAT_TEMPLATE, EOM_TOKEN, EOTEXT_TOKEN, EOT_TOKEN,
    IMAGE_END_TOKEN, IMAGE_PLACEHOLDER_TOKEN, IMAGE_START_TOKEN, MESSAGE_TOKEN, START_TOKEN,
    VIDEO_END_TOKEN, VIDEO_FRAME_SEP_TOKEN, VIDEO_PLACEHOLDER_TOKEN, VIDEO_START_TOKEN,
};
pub use config::{
    is_muse_glimmer_directory, is_muse_glimmer_gguf_path, EosTokenIds, MuseGlimmerConfig,
    MuseGlimmerConfigError, MuseGlimmerGenerationConfig, MuseGlimmerLayerType,
    MuseGlimmerModuleQuantization, MuseGlimmerQuantizationConfig, MuseGlimmerRopeConfig,
    MuseGlimmerTextConfig, MuseGlimmerVisionConfig, MuseGlimmerVisionLayerType, ARCHITECTURE,
    DEFAULT_BOS_TOKEN_ID, DEFAULT_EOS_TOKEN_IDS, DEFAULT_EOTEXT_TOKEN_ID, DEFAULT_EOT_TOKEN_ID,
    DEFAULT_FINAL_LOGIT_SOFTCAPPING, DEFAULT_IMAGE_TOKEN_ID, DEFAULT_OUTPUT_MULTIPLIER,
    DEFAULT_PAD_TOKEN_ID, DEFAULT_POST_NORM_EPS, DEFAULT_QK_SCALE_FACTOR, DEFAULT_RMS_NORM_EPS,
    DEFAULT_TEXT_ROPE_THETA, DEFAULT_VIDEO_TOKEN_ID, DEFAULT_VISION_LAYER_NORM_EPS,
    DEFAULT_VISION_ROPE_THETA, EOM_TOKEN_ID, GGUF_ARCHITECTURE, GGUF_VISION_PROJECTOR_TYPE,
    MODEL_TYPE, QUANT_GROUP_64, QUANT_MODE, TEXT_MODEL_TYPE, VISION_MODEL_TYPE,
};
pub use model::{
    compare_logits, is_identity_prefix, required_muse_glimmer_gguf_kernels,
    required_muse_glimmer_kernels, rms_norm_fp16_accum_negative_control, LogitComparison,
    LogitMode, MuseGlimmerCapturePlan, MuseGlimmerCpuCache, MuseGlimmerCpuModel,
    MuseGlimmerCpuOutput, MuseGlimmerGgmlVocabWeight, MuseGlimmerGgmlVocabularyDescriptor,
    MuseGlimmerModel, MuseGlimmerModelError, MuseGlimmerRuntimeOptions, MuseGlimmerSession,
    MuseGlimmerSessionSnapshot, MuseGlimmerVerifyLane, MuseGlimmerVocabParts, OracleFaultMode,
    PerplexityReport, SwaLayerRing, VisionInjection, DEFAULT_DFLASH2_TARGET_LAYERS,
    DEFAULT_MAX_BATCH_TOKENS,
};
pub use vision::{
    build_full_cu_seqlens, build_vision_rope_positions, build_window_index, gelu_exact, gelu_tanh,
    interpolate_ij_position_embedding, merge_muse_glimmer_conv3d_slabs_f32, patchify_image,
    patchify_video, pixel_shuffle_channel_major, required_vision_ggml_kernels,
    required_vision_kernels, spatial_avg_pool_grid, vision_forward_cpu, MuseGlimmerVisionError,
    MuseGlimmerVisionTower, VisionBlockCpuWeights, VisionCpuWeights, VisionGrid,
};
pub use weights::{
    bf16_to_f32, bytes_to_f32_vec, check_layer_norm_centering, decode_bytes_to_f32,
    dequantize_affine_g64_to_f32, f16_to_f32, f32_slice_to_bytes, f32_to_bf16_rne,
    ggml_type_to_weight_format, round_f32_to_bf16_f32, validate_gguf_norm_values, Dtype,
    GgufNormClass, GpuLinearWeight, MuseGlimmerGgufFormatSummary, MuseGlimmerGgufVocabDtype,
    MuseGlimmerGgufVocabTensorDesc, MuseGlimmerGgufVocabularyDescriptor, MuseGlimmerGgufWeights,
    MuseGlimmerUploader, MuseGlimmerWeightError, MuseGlimmerWeights, QuantBits, ShardInfo,
    TensorMeta, TensorPrefixes, SCALE_BUFFER_ALIGNMENT, WEIGHT_BUFFER_ALIGNMENT,
};
