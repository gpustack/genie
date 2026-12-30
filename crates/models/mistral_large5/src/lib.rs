//! `mistral_large5` (`Mistral 5 Nano` / `NemoChonk-Nano-95B-A7B-Preview`)
//! runtime on Metal GPU with:
//! - Canonical HF/MLX `mistral_large5` and `nemochonk` GGUF v3 config validation
//!   (40-layer hybrid GDP / NoPE Sparse-MQA + DSA / 512-expert LatentMoE + 3-stream
//!   wide residual + optional native 3-token MoE-MTP + optional 30-layer Pixtral ViT),
//! - Alignment-safe `#![forbid(unsafe_code)]` safetensors and zero-copy `MAP_PRIVATE`
//!   GGUF v3 loaders (`IQ3_S`/`IQ3_XXS`/`IQ2_S`/`Q8_0`/`Q4_K`/`Q6_K`/`MXFP4`/`Affine`/`BF16`/`F32`)
//!   with isolated `mmap.rs`, boundary-safe pre-baked `hc_*` & `ssm_a` inverters,
//!   `WidePositiveScale` norm validation, and Context-First Default-Lazy
//!   `ExpertDiskIndex` (`0` cold routed-expert reads at `open()`),
//! - Exact `M = 1` FP32-state forward pass and chunked prefill (`WY` GDP,
//!   micro-batched token-level NoPE DSA, paged `KvPagePool` MQA, zero-copy `FullResident`
//!   and 2-matrix `SingleRaw` streamed `ClampedSquaredRelu` MoE),
//! - Lazy-loaded 30-layer Pixtral vision (`ensure_vision_encoder`, SafeTensors or
//!   `BF16`/`Q8_0` `mmproj` with `F32` `mm.patch_merger.weight` and zero-COW `NORM` 2D RoPE,
//!   `0 B` vision UMA during text-only runs),
//! - Native 3-token MoE-MTP with exact GDP + MQA/DSA state rollback,
//! - DFlash2 `block_readout` tap capture and GGML vocabulary descriptor export,
//! - Versioned UMA + SSD Cold Tier state snapshot codecs and teacher-forced NLL.

pub mod chat;
pub mod config;
pub(crate) mod ggml_dequant;
pub(crate) mod mmap;
pub mod model;
pub mod vision;
pub mod weights;

pub use blocks::moe_cache::{
    static_full_resident_moe_fits, ExpertHotsetProfile, ExpertHotsetTracker, ExpertResidencyMode,
    ExpertResidencyPolicy, LayerHotset, MoeCacheError, StepPhase, UmaResidencyPlan,
    DEFAULT_PLANNER_SCRATCH_RESERVE_BYTES,
};

pub use chat::{
    normalize_reasoning_effort, ChatContent, ChatError, ChatMessage, ChatRole, ChatToolCall,
    ContentPart, MistralLarge5ChatTemplate, ReasoningEffort, RenderOptions,
    DEFAULT_MISTRAL_LARGE5_CHAT_TEMPLATE,
};
pub use config::{
    is_mistral_large5_dir, is_mistral_large5_gguf_path, is_nemochonk_mtp_only_gguf, FfnLayerType,
    MistralLarge5Config, MistralLarge5ConfigError, MistralLarge5GenerationConfig,
    MistralLarge5LayerType, MistralLarge5ModuleQuantization, MistralLarge5MtpConfig,
    MistralLarge5QuantizationConfig, MistralLarge5TextConfig, MistralLarge5VisionConfig,
    ARCHITECTURE, DEFAULT_ACTIVATION_TANH_CLAMP_SCALE, DEFAULT_BOS_TOKEN_ID, DEFAULT_EOS_TOKEN_ID,
    DEFAULT_IMAGE_BREAK_TOKEN_ID, DEFAULT_IMAGE_END_TOKEN_ID, DEFAULT_IMAGE_TOKEN_ID,
    DEFAULT_INDEXER_NORM_EPS, DEFAULT_INDEX_HEAD_DIM, DEFAULT_INDEX_N_HEADS, DEFAULT_INDEX_TOPK,
    DEFAULT_LINEAR_CONV_KERNEL_DIM, DEFAULT_LINEAR_NUM_HOUSEHOLDER, DEFAULT_MTP_DEPTH,
    DEFAULT_NUM_RESIDUAL_STREAMS, DEFAULT_PAD_TOKEN_ID, DEFAULT_RMS_NORM_EPS,
    DEFAULT_ROUTED_SCALING_FACTOR, DEFAULT_VISION_ROPE_THETA, DEFAULT_WIDE_RESIDUAL_MAX_FORGET,
    MODEL_TYPE, MXFP4_BITS, MXFP4_GROUP_SIZE, MXFP4_QUANT_MODE, NEMOCHONK_GGUF_ARCHITECTURE,
    PIXTRAL_MMPROJ_PROJECTOR_TYPE, QUANT_GROUP_64, QUANT_MODE_AFFINE, TEXT_ONLY_ARCHITECTURE,
    VISION_MODEL_TYPE,
};
pub use model::{
    compare_logits, required_mistral_large5_gguf_kernels, required_mistral_large5_kernels,
    GdpLayerSnapshot, LogitComparison, LogitMode, MistralLarge5BlockReadoutPlan,
    MistralLarge5CpuCache, MistralLarge5CpuModel, MistralLarge5CpuOutput,
    MistralLarge5GgmlVocabWeight, MistralLarge5GgmlVocabularyDescriptor, MistralLarge5GpuTapTarget,
    MistralLarge5Model, MistralLarge5ModelError, MistralLarge5MtpDraftOut, MistralLarge5MtpState,
    MistralLarge5MtpVerifyOut, MistralLarge5PromptOutput, MistralLarge5RuntimeOptions,
    MistralLarge5SessionSnapshot, MistralLarge5SessionState, MistralLarge5TreeVerifyOut,
    MistralLarge5VocabParts, MtpLayerSnapshot, PerplexityReport, VisionInjection,
    DEFAULT_DFLASH2_TARGET_LAYERS, DEFAULT_MAX_BATCH_TOKENS, MAX_LOGITS_CHUNK_ROWS,
    MAX_PREFIX_GDP_CHECKPOINTS_RESERVE, STATE_CODEC_VERSION,
};
pub use vision::{
    apply_pixtral_2d_rope_cpu, apply_pixtral_2d_rope_gguf_norm_cpu, gelu_tanh_f32,
    patchify_pixtral_rgb, pixtral_merged_token_layout, prepare_pixtral_image,
    required_pixtral_vision_kernels, spatial_merge_channel_major, vision_forward_cpu,
    vision_forward_cpu_with_rope_layout, MistralLarge5VisionEncoder, MistralLarge5VisionError,
    PixtralImageInput, PixtralPreparedImage, PixtralRopeLayout, PixtralVisionBlockCpuWeights,
    PixtralVisionCpuWeights,
};
pub use weights::{
    bf16_to_f32, check_norm_centering_by_family, decode_bytes_to_f32, dequantize_affine_g64_to_f32,
    dequantize_mxfp4_to_f32, f16_to_f32, f32_slice_to_bytes, f32_to_bf16_rne, f32_to_f16_rne,
    ggml_type_to_moe_format, ggml_type_to_weight_format, invert_gguf_hc_mix_weights,
    invert_gguf_hc_read_weights, invert_gguf_hc_write_weights, invert_gguf_ssm_a_weights,
    unreorder_gguf_ssm_conv1d_weights, validate_nemochonk_text_norm_scale,
    validate_pixtral_mmproj_aggregate_norms, validate_pixtral_vit_norm_tensor, Dtype,
    ExpertBankFormat, ExpertBankSpans, ExpertDiskIndex, ExpertProjectionBytes,
    ExpertProjectionDiskSpan, GpuLinearWeight, MappedMistralLarge5Weights,
    MistralLarge5GgufTokenizer, MistralLarge5GgufVocabularyDescriptor,
    MistralLarge5GgufVocabularySpan, MistralLarge5GgufWeights, MistralLarge5Weights,
    MistralLarge5WeightsError, NormCenteringReport, PersistentWeightTransport, QuantBits,
    ShardInfo, TensorMeta, TensorPrefixes, PREBAKED_SIGMOID_SATURATION_LOGIT,
    SCALE_BUFFER_ALIGNMENT, WEIGHT_BUFFER_ALIGNMENT,
};
