#![deny(unsafe_code)]

//! Shared Apple Silicon Metal runtime for `cohere_asr_v2`
//! (`CohereAsrV2ForConditionalGeneration`, covering both `cohere-transcribe-2.0-nano`
//! and `cohere-transcribe-2.0`).

pub mod alignment;
pub mod config;
pub mod decoder;
pub mod encoder;
mod mmap;
pub mod model;
pub mod tokenizer;
pub mod weights;

pub use alignment::{
    align_chunk, align_chunk_mapped, align_chunk_mapped_gathered, align_text_across_chunks,
    align_text_across_chunks_mapped, align_text_across_chunks_mapped_gathered, build_segments,
    collect_unique_ctc_classes, ctc_forced_align, log_softmax_rows, merge_ctc_tokens,
    place_word_boundaries, round_2dp, AlignmentOutcome, CohereAlignmentError, SegmentTimestamp,
    WordTimestamp, MAX_CTC_BACKPTR_CELLS,
};
pub use config::{
    deserialize_clamped_max_length, is_cohere_asr_v2_directory, CohereAsrV2AlignmentHeadConfig,
    CohereAsrV2Config, CohereAsrV2DecoderConfig, CohereAsrV2EncoderConfig,
    CohereAsrV2GenerationConfig, CohereAsrV2ProcessorConfig, CohereAsrV2QuantizationConfig,
    CohereAsrV2TokenizerConfig, CohereConfigError, CohereFeatureExtractorConfig,
    CohereModuleQuantization, RopeParameters, TimestampResolution, TranscriptMode, ARCHITECTURE,
    DEFAULT_ALIGNMENT_HIDDEN_ACT, DEFAULT_MAX_LENGTH, DEFAULT_RMS_NORM_EPS, DEFAULT_ROPE_THETA,
    MODEL_TYPE,
};
pub use decoder::{
    decoder_fixed_overhead_bytes, decoder_per_chunk_workspace_bytes, decoder_workspace_bytes,
    DecodeBatchOutcome, DecodeChunkOutcome, DecoderWorkspace, PROMPT_TOKEN_LEN,
};
pub use encoder::{
    encoder_workspace_bytes, linear_scratch_bytes, EncoderBatchOutput, EncoderRunMode,
    EncoderWorkspace,
};
pub use model::{
    chunk_config_from_processor, log_mel_config_from_processor,
    prepare_audio_chunks_with_extractor, required_cohere_asr_v2_kernels, AlignOptions,
    AlignmentResult, CohereAsrV2Model, CohereModelError, CohereRuntimeOptions, PreparedAudioChunk,
    TranscribeOptions, TranscriptionResult, DEFAULT_MAX_BATCH_CHUNKS,
};
pub use tokenizer::{
    nfkc_casefold, CohereAsrV2AlignmentTokenizer, CohereAsrV2Tokenizer, CohereTokenizerError,
    MappedCtcLabels, PrecompiledNormalizer, SUPPORTED_LANGUAGES,
};
pub use weights::{
    bf16_to_f32, discover_shards, f16_to_f32, f32_to_bf16, fold_batch_norm_1d_fp64, planning_bytes,
    CohereAsrV2PlanningBytes, CohereAsrV2Weights, CohereWeightsError, Dtype, QuantBits,
    ShardAlignmentSummary, TensorMeta, BATCH_NORM_EPS, IGNORED_FP8_SCALES_FILENAME, PAD_PREFIX,
    WEIGHT_BUFFER_ALIGNMENT,
};
