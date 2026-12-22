//! Configuration, zero-copy safetensors loading, BPE/Jinja chat framing,
//! exact FP64/FP32 CPU reference, and Metal GPU runtime for `minicpm5_moe`
//! (`MiniCPM5MoEForCausalLM`).
//!
//! `unsafe` is strictly isolated inside [`mmap`]; every other module enforces
//! `#![forbid(unsafe_code)]`.

pub mod chat;
pub mod config;
pub(crate) mod mmap;
pub mod model;
pub mod reference;
pub mod weights;

pub use chat::{
    MiniCpm5ChatError, MiniCpm5ChatMessage, MiniCpm5ChatRenderOptions, MiniCpm5ChatTemplate,
    MiniCpm5Tokenizer, DEFAULT_CHAT_TEMPLATE, TOK_BOS, TOK_EOS, TOK_IM_END, TOK_IM_START,
    TOK_THINK_END, TOK_THINK_START, TOK_TOOL_RESPONSE_END, TOK_TOOL_RESPONSE_START,
};
pub use config::{
    DeclaredStops, MiniCpm5Config, MiniCpm5ConfigError, MiniCpm5GenerationConfig, MiniCpm5MlpKind,
    MiniCpm5ModuleQuantization, MiniCpm5QuantizationConfig, ARCHITECTURES, DEFAULT_BOS_TOKEN_ID,
    DEFAULT_EOS_TOKEN_IDS, DEFAULT_IM_END_TOKEN_ID, DEFAULT_IM_START_TOKEN_ID,
    DEFAULT_PAD_TOKEN_ID, DEFAULT_THINK_END_TOKEN_ID, DEFAULT_THINK_START_TOKEN_ID, MODEL_TYPE,
    QUANT_GROUP, QUANT_MODE, SUPPORTED_QUANT_GROUPS,
};
pub use model::{
    minicpm5_kv_bytes_per_token, required_minicpm5_kernels, MiniCpm5Checkpoint, MiniCpm5KvConfig,
    MiniCpm5LogitMode, MiniCpm5Model, MiniCpm5ModelError, MiniCpm5OpenOptions,
    MiniCpm5ResidencyOptions, MiniCpm5Session, DEFAULT_MINICPM5_MAX_BATCH_TOKENS,
    DEFAULT_MINICPM5_MAX_CONTEXT_TOKENS, DEFAULT_MINICPM5_MAX_LANES, MOE_PREFILL_LOOKAHEAD_ENV,
};
pub use reference::{MiniCpm5Reference, MiniCpm5ReferenceSession};
pub use weights::{
    bf16_to_f32, dequantize_affine_matrix, dequantize_affine_matrix_with_meta,
    expand_affine_meta_to_g64_bf16, f32_slice_to_bytes, f32_to_bf16, quantize_affine_matrix,
    quantize_affine_matrix_g128_f32, DiskSpan, Dtype, ExpertLinear3d, ExpertProjDiskIndex,
    GpuExpertLinear3d, GpuLinear2d, Linear2d, MappedAttentionWeights, MappedDenseMlpWeights,
    MappedLayerWeights, MappedMiniCpm5Weights, MappedMlpWeights, MappedMoeWeights,
    MiniCpm5AttentionWeights, MiniCpm5DenseMlpWeights, MiniCpm5LayerExpertDiskIndex,
    MiniCpm5LayerWeights, MiniCpm5MlpWeights, MiniCpm5MoeWeights, MiniCpm5Weights,
    MiniCpm5WeightsError, QuantBits, TensorMeta,
};
