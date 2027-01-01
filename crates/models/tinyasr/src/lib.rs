#![forbid(unsafe_code)]

//! Configuration and weight metadata for TinyASR checkpoints.

pub mod config;
pub mod tokenizer;
pub mod weights;

pub use config::{
    is_tinyasr_directory, TinyAsrArchitecture, TinyAsrConfig, TinyAsrConfigError,
    TinyAsrQuantizationConfig, MODEL_TYPE,
};
pub use tokenizer::{TinyAsrTokenizer, TinyAsrTokenizerError};
pub use weights::{
    discover_weight_file, Dtype, ShardAlignmentSummary, TensorMeta, TinyAsrWeights,
    TinyAsrWeightsError, WEIGHT_BUFFER_ALIGNMENT,
};
