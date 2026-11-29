//! Configuration, mixed-precision affine / `BF16` safetensors weight loading,
//! and composed CPU reference execution for the `Inkling2Loop` architecture.
//!
//! All core neural operators — virtual-to-physical loop schedules and rank-`R`
//! controllers, sliding-window attention rings, sparse `SITU` MoE routing and
//! grouped execution, causal short convolutions, and block depth attention
//! residuals — are composed directly from the model-agnostic [`blocks`] crate.

pub mod chat;
pub mod config;
pub(crate) mod mmap;
pub mod model;
pub mod reference;
pub mod vision;
pub mod weights;

pub use blocks::{
    ExpertResidencyMode, ExpertResidencyPolicy, MoeCacheError, UmaResidencyInputs, UmaResidencyPlan,
};
pub use chat::{
    expand_image_placeholder_tokens, render_chat_prompt, ChatContentPart, ChatError,
    ChatRenderOptions, ChatRole, ChatToolCall, ChatToolSpec, ChatTurn, ChatTurnContent,
    InklingSpecialTokenIds, InklingStreamAdapter, TOK_CONTENT_IMAGE, TOK_IMAGE_PLACEHOLDER,
};
pub use config::{
    ConfigError, DeclaredStops, Inkling2Config, Inkling2LoopConfig, Inkling2MtpConfig,
    Inkling2TextConfig, Inkling2VisionConfig, ARCHITECTURES, MODEL_TYPE, TEXT_MODEL_TYPE,
};
pub use model::{
    Inkling2BatchLane, Inkling2CapturePlan, Inkling2FullSnapshot, Inkling2GpuSession,
    Inkling2GpuSnapshot, Inkling2KvConfig, Inkling2Model, Inkling2OpenOptions,
    Inkling2ShortConvCheckpoint, Inkling2TreeCompaction, Inkling2TreeLane, Inkling2VisualOverride,
    Inkling2VocabRef, ModelError, SCONV_TREE_SPEC_CAPACITY,
};
pub use reference::{Inkling2Reference, Inkling2Session, Inkling2SessionSnapshot, ReferenceError};
pub use vision::{
    composite_rgba_on_checkerboard, inkling2_image_size, prepare_rgb_image, raw_image_digest,
    Inkling2ImageGrid, Inkling2VisionReference, Inkling2VisionTower, PreparedInklingImage,
    VisionError, DEFAULT_MAX_MERGED_TOKENS, INKLING_VISION_KERNELS,
};
pub use weights::{
    CheckpointPrecision, DiskByteSpan, Dtype, ExpertLinear3d, ExpertW13Spans, ExpertWeightSpans,
    Inkling2Weights, LayerExpertDiskIndex, LayerInputNorm, LayerKvShortConv, Linear2d,
    MappedInkling2Weights, MappedLayerControllers, MappedLayerWeights, MappedVisionBlockWeights,
    MappedVisionWeights, ModuleQuantization, QuantBits, Quantization, Quantized2d, Quantized3d,
    TensorMeta, WeightsError, QUANT_GROUP, QUANT_MODE,
};
