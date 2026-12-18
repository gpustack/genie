//! Configuration, alignment-safe safetensors weight loading, structural
//! RMSNorm convention detection, response-only penalty tracking, Metal GPU
//! forward pass (`AR`, `BD-GDN` preview, self-speculative verify/rollback,
//! NVMe `MoeSlotPool` streaming), prefix-cache codec, and FP64 CPU reference
//! oracle for `clover_moe` (`CloverMoeModelLM`).
//!
//! `unsafe` is strictly isolated inside [`mmap`]; every other module enforces
//! `#![forbid(unsafe_code)]`.

#![deny(unsafe_code)]

pub mod config;
pub(crate) mod mmap;
pub mod model;
pub mod penalty;
pub mod prefix;
pub mod reference;
pub mod weights;

pub use config::{
    is_clover_directory, CloverConfigError, CloverDenoisingConfig, CloverGenerationConfig,
    CloverLayerType, CloverModuleQuantization, CloverMoeConfig, CloverQuantizationConfig,
    CloverRopeConfig, ARCHITECTURES, DEFAULT_BLOCK_SIZE, DEFAULT_CORESET_TOP_P,
    DEFAULT_DENOISING_THRESHOLD, DEFAULT_MASK_TOKEN_ID, DEFAULT_THINK_END_TOKEN_ID, MODEL_TYPE,
    QUANT_GROUP_128, QUANT_GROUP_64, QUANT_MODE,
};
pub use model::{
    planning_bytes, required_clover_kernels, CloverArLane, CloverLogitMode, CloverModel,
    CloverModelError, CloverModelGeometry, CloverPlanningBytes, CloverPrefillLane,
    CloverResidentBytes, CloverRuntimeOptions, CloverSession, CloverSpecConfig, CloverSpecLane,
    CloverVerifyOutcome, CloverVerifySampling, MAX_BATCH_LANES, MAX_SPEC_WIDTH,
};
pub use penalty::{CloverPenaltyParams, CloverPenaltyState};
pub use prefix::{
    attach_physical_pages, capture_gdn_state, capture_physical_page, capture_snapshot,
    restore_gdn_state, restore_page, restore_snapshot, CloverCachedStateFormat, CloverGdnSnapshot,
    CloverPrefixError, CloverSessionSnapshot, CloverStateLayout, CLOVER_SNAPSHOT_MAGIC,
    CLOVER_SNAPSHOT_VERSION,
};
pub use reference::{
    apply_coreset_mask_inplace, CloverCpuCache, CloverCpuLayerState, CloverCpuModel,
    CloverCpuPreviewTrace, CloverReferenceError,
};
pub use weights::{
    bf16_to_f32, cast_metadata_to_bf16, dequantize_affine_row_f32,
    expand_g128_metadata_to_g64_bf16, f16_to_f32, f32_to_bf16_rne, CloverBdGdnConvLayout,
    CloverExpertDiskSpans, CloverFullAttnSpec, CloverLayerAttnSpec, CloverLayerSpec,
    CloverLinearAttnSpec, CloverLoadOptions, CloverMoeExpertLayout, CloverMoeLayerSpec,
    CloverMoeLayerStreamSpec, CloverUploadContext, CloverWeights, CloverWeightsError, DiskByteSpan,
    Dtype, GateUpSplitMode, GpuAffineWeight, GpuLinearWeight, LinearFormat, LinearTensorSpec,
    LoadedLinearBytes, NormWeightCentering, QuantBits, ShardAlignmentInfo, StackedLinearSpec,
    TensorMeta, PAD_PREFIX, SCALE_BUFFER_ALIGNMENT, WEIGHT_BUFFER_ALIGNMENT,
};
