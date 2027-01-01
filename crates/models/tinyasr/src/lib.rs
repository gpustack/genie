#![forbid(unsafe_code)]

//! Configuration and weight metadata for TinyASR checkpoints.

pub mod audio;
pub mod config;
pub mod encoder;
pub(crate) mod gpu;
pub(crate) mod long_form;
pub mod tensor;
pub mod tokenizer;
pub mod weights;

pub use audio::{
    TinyAsrAudioError, TinyAsrFeatureExtractor, TinyAsrFeatures, TINYASR_BINS, TINYASR_FFT_SIZE,
    TINYASR_FRAME_LENGTH, TINYASR_HOP_LENGTH,
};
pub use config::{
    is_tinyasr_directory, TinyAsrArchitecture, TinyAsrConfig, TinyAsrConfigError,
    TinyAsrQuantizationConfig, MODEL_TYPE,
};
pub use encoder::{
    decoder::{decode, transcribe, transcribe_pcm},
    encoder_embed,
    layer::{encode, positions, zip_layer},
};
pub use tensor::{dequantize_u32, f16_to_f32, f32_to_f16, linear, Tensor, TensorError};
pub use tokenizer::{TinyAsrTokenizer, TinyAsrTokenizerError};
pub use weights::{
    discover_weight_file, Dtype, ShardAlignmentSummary, TensorData, TensorMeta, TinyAsrWeights,
    TinyAsrWeightsError, WEIGHT_BUFFER_ALIGNMENT,
};
