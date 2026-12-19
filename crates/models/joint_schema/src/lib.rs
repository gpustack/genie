//! Standalone backbone-agnostic `JointSchemaHead` runtime and SystemOne/Clef
//! record encoder for Apple Silicon Metal.
//!
//! Mirrors `crates/models/dflash2` in crate separation: the library depends only
//! on `metal`, `serde`, and `serde_json` with zero runtime coupling to any
//! specific backbone architecture.

pub mod config;
pub mod encode;
pub mod error;
pub mod head;
pub mod weights;

pub use config::{
    detect_joint_head, joint_head_weights_size_bytes, JointHeadConfig, JointHeadDetection,
    JOINT_HEAD_CONFIG_FILE, JOINT_HEAD_WEIGHTS_FILE, LAYER_NORM_EPS, NUM_QUESTION_TYPES,
};
pub use encode::{
    encode_record, logits_to_probabilities, question_options, render, AssetPlaceholder,
    EncodedQuestion, EncodedRecord, NoulCriteria, QuestionSpec, QuestionType, RecordInput,
    VisualPlaceholder, VisualSpan, DEFAULT_NOUL_FALSE_DESCRIPTION, DEFAULT_NOUL_TRUE_DESCRIPTION,
    MAX_CHOICE_OPTIONS, MAX_SCORE_LEVELS, MIN_CHOICE_OPTIONS, MIN_SCORE_LEVELS, SYSTEM_PROMPT,
};
pub use error::JointSchemaError;
pub use head::{
    collect_option_token_ids, pool_lexical_option_embeddings, pool_lexical_option_embeddings_into,
    required_joint_schema_kernels, DispatchMode, HeadScratchBytes, JointHeadArena, JointSchemaHead,
};
pub use weights::{bf16_to_f32, f32_to_bf16_rne};
