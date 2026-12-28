//! Resident text inference for one model.
//!
//! This crate is the public surface a serving runtime codes against. Nothing
//! here exposes a Metal resource, so an HTTP runtime can hold these types for
//! its lifetime without ever holding a device, a buffer or an encoder. The
//! `Engine` handle is `Send + Sync + Clone`; the model and the sampler stay on
//! the execution thread that opened them.
//!
//! # Shape
//!
//! ```no_run
//! use std::path::Path;
//!
//! use engine::{
//!     Engine, EngineConfig, FinishReason, SamplingOverrides, StreamEvent,
//! };
//!
//! let engine = Engine::open(
//!     Path::new("/path/to/model-q4"),
//!     EngineConfig {
//!         context: 4096,
//!         queue_capacity: 8,
//!         max_concurrency: 8,
//!         ignore_model_generation_config: false,
//!         overrides: SamplingOverrides { top_k: Some(40), ..Default::default() },
//!         prefix_cache: None,
//!         speculative: None,
//!         disable_ane_accelerate: false,
//!         kv_format: engine::KvFormat::Bf16,
//!         kv_pool_bytes: None,
//!         activation_format: engine::ActivationFormat::Bf16,
//!         gpu_keepalive: false,
//!         max_images: engine::DEFAULT_MAX_IMAGES,
//!         extra_gguf_shards: Vec::new(),
//!         mmproj_path: None,
//!         disable_vision: false,
//!     },
//! )?;
//!
//! let stream = engine.submit(engine::GenerationRequest::from_user("Hello"))?;
//! while let Some(event) = stream.next_event() {
//!     match event {
//!         StreamEvent::Chunk { text } => print!("{text}"),
//!         StreamEvent::Done(outcome) => {
//!             assert_eq!(outcome.finish_reason, FinishReason::Eos);
//!             break;
//!         }
//!         StreamEvent::Failed(error) => return Err(error.into()),
//!     }
//! }
//! engine.shutdown();
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```
//!
//! # Ownership
//!
//! One model per engine. One execution thread per engine. Requests are served
//! in submission order, and a burst of them is served as one group: the
//! group shares one device step, so the weights are read once for the whole
//! group. The queue is bounded, and a submission past the bound is refused
//! with [`EngineError::QueueFull`] rather than queued.
//!
//! # Stopping a request
//!
//! Two ways, both at the next token boundary: drop the [`Stream`], or keep a
//! [`Cancel`] clone. Either frees the worker for the next request on the same
//! engine.
//!
//! # Prompt sources
//!
//! A request offers a conversation in [`GenerationRequest::messages`] or
//! already-rendered text in [`GenerationRequest::prompt`]. Exactly one is
//! accepted. Tool traffic is carried in the messages themselves: an assistant
//! turn holding [`Message::tool_calls`], and a [`Role::Tool`] turn naming the
//! [`Message::tool_call_id`] it answers.

#![warn(missing_docs)]

mod asr_resident;
mod clef_resident;
mod clover_resident;
mod config;
mod deepseek_v4_flash_resident;
mod engine;
mod error;
mod expert_hotset;
mod hy4_flash_resident;
mod info;
mod inkling_resident;
mod memory_guard;
mod minicpm5_resident;
mod mistral_large5_resident;
mod muse_glimmer_resident;
mod prefix_cache;
mod qwen3_5_resident;
mod qwen4_resident;
mod request;
mod sampling;
mod scheduler_policy;
mod speculative;
/// Unified structured startup entry logging for `serve` and `generate`.
pub mod startup_log;
mod stream;
pub mod thinking;
mod visual_cache;

/// The cold-restore session: the verification kit for the cold tier's wiring.
pub mod cold_session;

pub use asr_resident::{
    compute_max_batch_chunks, is_cohere_asr_v2_directory, AsrAlignRequest, AsrEngine,
    AsrEngineConfig, AsrEngineInfo, AsrError, AsrTranscribeRequest,
};
/// Audio decoding error re-exported so `genie` maps `AudioError` without direct codec coupling.
pub use audio::AudioError;
pub use clef_resident::{
    compute_visual_prefix_salt, detect_clef_directory, is_clef_directory, ClefEngine,
    DecisionAnswer, DecisionAsset, DecisionFailure, DecisionRequest, DecisionResponse,
};
pub use clover_resident::{
    is_clover_directory, CloverEngineConfig, CLOVER_ACCEPTANCE_ENV, CLOVER_PENALTIES_ENV,
    CLOVER_VERIFY_EXPERTS_ENV,
};
/// Speech transcription/alignment types re-exported for `genie` adapters and CLI.
pub use cohere_asr_v2::{
    AlignmentResult, SegmentTimestamp, TimestampResolution, TranscriptMode, TranscriptionResult,
    WordTimestamp,
};
pub use config::{
    CachedStateFormat, CloverAcceptanceMode, DecodeMlp, EngineConfig, EngineOpenOptions,
    ExpertResidencyPolicy, SpeculativeConfig, DEFAULT_MAX_IMAGES,
};
pub use deepseek_v4_flash_resident::{is_deepseek_v4_flash_directory, is_deepseek_v4_flash_path};
pub use engine::{detect_model_family, Engine, ModelFamily, EVENT_QUEUE_CAPACITY, GROUP_LIMIT};
pub use error::{EngineError, GenerationError};
pub use hy4_flash_resident::is_hy4_flash_directory;
pub use info::EngineInfo;
/// Decision schema types re-exported so `genie` and callers share one contract.
pub use joint_schema::{JointHeadConfig, JointHeadDetection, NoulCriteria, QuestionSpec};
pub use memory_guard::{
    MacOsMemoryPressure, MemoryGuard, MemoryPressureLevel, MemoryPressureSource, ShedAction,
};
/// Full-attention KV cache storage precision (`fp32`, `bf16`, `int8`).
pub use metal::kv_pool::KvFormat;
/// Intermediate prefill activation precision (`fp32`, `bf16`).
pub use metal::nn::ActivationFormat;
pub use minicpm5_resident::is_minicpm5_directory;
pub use mistral_large5_resident::is_mistral_large5_directory;
pub use muse_glimmer_resident::is_muse_glimmer_directory;
pub use prefix_cache::{
    GdnCodec, NamespaceFacts, PrefixCache, PrefixCacheConfig, PrefixCacheError, ReuseTelemetry,
    COLD_SCOPE_METADATA_FILENAME,
};
pub use qwen4_resident::{derive_qwen4_gguf_weights_key, is_qwen4_directory};
pub use request::{
    prepare_visuals, prepare_visuals_with_limits, Content, ContentPart, GenerationRequest, Message,
    PlannedAsset, PreparedVisuals, RawFrame, Role, TextPart, Tool, ToolCall, ToolChoice,
    VisualKind, VisualPart, VisualSlot, VisualSource, REASONING_EFFORTS,
};
pub use sampling::{
    resolve_sampling_seed, SamplingOverrides, SamplingParams, SamplingResolution, NEUTRAL,
    SUFFIX_REPETITION_ALL,
};
/// The speculative loop's own types, re-exported so a caller names one crate.
pub use spec::{Decision, Enablement, LookupWindow, Policy, PolicyError};
pub use stream::{Cancel, FinishReason, Outcome, Stream, StreamEvent};

#[cfg(test)]
mod engine_tests;

#[cfg(test)]
mod qwen3_5_group_tests;

#[cfg(test)]
mod qwen3_5_test_support;

/// Acceptance-only observation and injection.
///
/// Compiled only with the `acceptance` feature. A default build contains no
/// trace, no injector and no extra field: the module is not there and the decode
/// loop's call sites are not compiled.
#[cfg(feature = "acceptance")]
pub mod acceptance;
