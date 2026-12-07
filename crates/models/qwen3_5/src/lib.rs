//! Model configuration, weight loading, and the Qwen3.5 text architecture.
//!
//! This crate owns everything about the model that is not device work: the
//! `config.json` the architecture is read from, the quantized weight directory
//! the converter produced, and the tensor names and shapes the engine needs.
//! It performs no compute and holds no device resource, so a test can check it
//! against a directory on disk with no GPU present.

pub mod capture;
pub mod chat;
pub mod config;
pub mod generation;
pub mod model;
pub mod prefix;
pub mod safetensors;
pub mod state_codec;
pub mod tokenizer;
pub mod uzu_weights;
pub mod vision;
pub mod weights;

// The Neural Engine lane's seam with the model. The module is pure
// declarations: a trait, the weight view the lane builds from, and an
// error type. No device work, so a default build carries it for free.
pub mod ane_ffn;

pub use ane_ffn::{
    AneFfnError, AneFfnExecutor, AneFfnLayerWeights, QuantizedTriple, SharedExecutor,
};
pub use capture::{CaptureError, CaptureGeometry, CapturePlan};
pub use chat::{
    RenderOptions, Role, Template, TemplateError, ToolCall, ToolChoice, ToolDefinition, Turn,
};
pub use config::{Config, ConfigError, RawConfig, RopeConfig, TextConfig};
pub use generation::{GenerationDefaults, GenerationDefaultsError, StopIds};
pub use model::{
    mtp::DEFAULT_MTP_DRAFT_TOKENS, Affine4, Model, ModelError, PositionError, QuantizedWeightRef,
    RequestState, ResidentBytes, RotaryOffset, VocabularyRef, DRAFTER_KERNELS,
};
pub use prefix::{GatedDelta, StateError, StateLayout};
pub use safetensors::{Dtype, Shard, ShardError, Tensor, ALIGNMENT, PAD_PREFIX};
pub use state_codec::CachedStateFormat;
pub use tokenizer::{Tokenizer, TokenizerError};
pub use weights::{
    Index, LinearLocation, LinearWeight, ModuleQuantization, NormWeightCentering, QuantBits,
    Quantization, Quantized, Weights, WeightsError,
};
