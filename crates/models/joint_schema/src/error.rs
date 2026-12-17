//! Error types for the standalone `joint_schema` decision-head crate.

use std::fmt;
use std::path::PathBuf;

use metal::nn::{Bf16TileError, GpuError, VisionError};

/// Fallible error returned by `joint_schema` configuration, weight loading,
/// record encoding, and Metal forward execution.
#[derive(Debug)]
pub enum JointSchemaError {
    /// Filesystem I/O failure when opening or reading a head file.
    Io {
        path: PathBuf,
        source: std::io::Error,
    },
    /// Malformed JSON in `joint_head_config.json` or a safetensors header.
    Json { path: PathBuf, message: String },
    /// Invalid or unsupported `joint_head_config.json` dimensions.
    InvalidConfig(String),
    /// Invalid, truncated, or schema-mismatched `joint_head.safetensors`.
    InvalidWeights(String),
    /// Malformed or unsupported decision record / question schema.
    InvalidRequest(String),
    /// Fixed prompt/schema/media tokens exceed the caller's `max_length` budget.
    PromptTooLong {
        fixed_tokens: usize,
        max_length: usize,
    },
    /// Tensor or buffer shape mismatch at runtime.
    ShapeMismatch(String),
    /// Underlying Metal GPU allocation or dispatch failure.
    Gpu(GpuError),
    /// Portable BF16 tile/MMA dispatch validation or execution error.
    TileMatmul(Bf16TileError),
    /// LayerNorm, bias, or GELU kernel validation or execution error.
    VisionOp(VisionError),
}

impl JointSchemaError {
    pub(crate) fn io(path: impl Into<PathBuf>, source: std::io::Error) -> Self {
        Self::Io {
            path: path.into(),
            source,
        }
    }

    pub(crate) fn json(path: impl Into<PathBuf>, message: impl Into<String>) -> Self {
        Self::Json {
            path: path.into(),
            message: message.into(),
        }
    }
}

impl fmt::Display for JointSchemaError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io { path, source } => {
                write!(f, "I/O error reading {}: {source}", path.display())
            }
            Self::Json { path, message } => {
                write!(f, "invalid JSON in {}: {message}", path.display())
            }
            Self::InvalidConfig(msg) => write!(f, "invalid joint head config: {msg}"),
            Self::InvalidWeights(msg) => write!(f, "invalid joint head weights: {msg}"),
            Self::InvalidRequest(msg) => write!(f, "invalid joint schema request: {msg}"),
            Self::PromptTooLong {
                fixed_tokens,
                max_length,
            } => write!(
                f,
                "schema and fixed media require {fixed_tokens} tokens before state; maximum is {max_length}"
            ),
            Self::ShapeMismatch(msg) => write!(f, "joint schema shape mismatch: {msg}"),
            Self::Gpu(err) => write!(f, "Metal GPU error: {err}"),
            Self::TileMatmul(err) => write!(f, "BF16 tile matmul error: {err}"),
            Self::VisionOp(err) => write!(f, "vision op kernel error: {err}"),
        }
    }
}

impl std::error::Error for JointSchemaError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Io { source, .. } => Some(source),
            Self::Gpu(err) => Some(err),
            Self::TileMatmul(err) => Some(err),
            Self::VisionOp(err) => Some(err),
            _ => None,
        }
    }
}

impl From<GpuError> for JointSchemaError {
    fn from(err: GpuError) -> Self {
        Self::Gpu(err)
    }
}

impl From<Bf16TileError> for JointSchemaError {
    fn from(err: Bf16TileError) -> Self {
        Self::TileMatmul(err)
    }
}

impl From<VisionError> for JointSchemaError {
    fn from(err: VisionError) -> Self {
        Self::VisionOp(err)
    }
}
