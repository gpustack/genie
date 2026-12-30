#![forbid(unsafe_code)]

//! Configuration, weights metadata, and value reconstruction for the DFlash2
//! draft model.
//!
//! This crate is the drafter's front end, its block forward, and its candidate
//! selector. It reads the drafter's `config.json` and its safetensors header,
//! decides what every tensor is and which reader consumes it, and reconstructs
//! stored values on the host. The front end performs no device work and holds no
//! device resource, so a test can check it against a directory on disk with no
//! GPU present.
//!
//! # The boundary with the text model
//!
//! The drafter and the target share a file format and nothing else. The drafter
//! ships no `index.json`, its quantized weights are FP8 E4M3 with float32 block
//! scales, and the text model's loader is built around an index and one
//! quantization scheme. This crate therefore reads the header itself and keeps
//! its own dtype set, rather than widening the text model's. The two may change
//! apart, and the text model's loader is left exactly as it was.
//!
//! The one thing the drafter does borrow from the target is its vocabulary: the
//! drafter checkpoint carries no token table and no output head, so both come
//! from the target over a borrowed handle rather than being loaded twice.
//!
//! # What is derived and what is not
//!
//! Geometry comes from the checkpoint's own configuration: block size,
//! selector rank and width, capture layer ids, convolution group and kernel
//! sizes, and the quantization block. Nothing is inferred from a parameter
//! count, from the shape of one fixture, or from a producer's restatement of a
//! value. A sibling drafter with different layer counts, a different block size,
//! or shapes that do not divide the quantization block is expected to load
//! through this same code.

pub mod config;
pub mod ledger;
pub mod model;
pub mod quant;
pub mod selector;
pub mod uzu_speculator;

pub use config::{
    read, AttentionHeads, ConfigError, DflashConfig, DflashLayerType, DflashTapMode, Quantization,
    SelectorSoftcapMode, SCALE_SUFFIX,
};
pub use ledger::{Consumer, Dtype, Header, HeaderTensor, Ledger, LedgerEntry, LedgerError};
pub use model::{
    is_in_qwen_draft_subset, is_in_qwen_narrow_draft_subset, merge_qwen_draft_vocab_leading,
    qwen_draft_subset_holds_window, qwen_draft_vocab_leading_for_window,
    required_dflash2_ggml_vocab_kernels, required_dflash2_kernels, AttentionShape, AttentionSplit,
    CaptureSlotsRef, DraftAheadLaneInput, DraftAheadLaneReadback, DraftAheadState,
    DraftAheadTailConfig, DraftMode, Drafter, DrafterContext, DrafterContextSnapshot, DrafterError,
    DrafterGeometry, DrafterGpuStateCapture, DrafterScratch, DrafterWeight, DrafterWeights,
    LayerTensors, MetalVocabHead, MetalVocabularyRef, PlannedTensor, SelectorReadback,
    TargetVocabulary, UploadPlan, DFLASH_FULL_VOCAB_ENV, QWEN_DRAFT_VOCAB_FULL,
    QWEN_DRAFT_VOCAB_LEADING, QWEN_DRAFT_VOCAB_TRAILING_START, QWEN_DRAFT_VOCAB_WINDOW,
    QWEN_NARROW_DRAFT_VOCAB_LEADING, STANDALONE_DRAFTER_KERNELS,
};
pub use quant::{decode_e4m3, read_bf16, Fp8Block, QuantError};
pub use selector::{
    best_first_scored_tree, best_first_scored_tree_with_lookup, best_first_tree,
    best_first_tree_from_positions, combine_selector_scores, combine_selector_scores_with_softcap,
    fit_acceptance_calibration, log_softmax, lookup_prior_rate, sample_draft_chain_from_scores,
    AcceptanceCalibration, CalibrationLabel, CalibrationTracker, ConfidenceGate, DraftSampleConfig,
    DraftTree, LookupAgreement, LookupChain, PositionCandidates, SampledDraftChain,
    SampledDraftStep, SampledDraftTree, SampledTreeChild, SampledTreeNode, ScoredDraftTree,
    Selection, SelectorError, SelectorGeometry, Walk, CALIBRATION_POSITIONS,
    DEFAULT_CALIBRATION_INTERCEPTS, DEFAULT_CALIBRATION_SLOPE, LOOKUP_ACCEPTANCE_PRIOR,
};
