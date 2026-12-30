//! Pure-Rust (`#![forbid(unsafe_code)]`) GGUF v3 single- and multi-shard parser.
//!
//! Reads GGUF v3 headers, typed metadata key-value pairs, tensor descriptors,
//! `general.alignment` padding, and split-shard metadata (`split.no`,
//! `split.count`, `split.tensors.count`) without loading tensor payload bytes
//! into host memory. All block element counts, block byte widths, and active
//! `ggml_type` discriminants match `llama.cpp` (`4d2408eae`).

use std::collections::{BTreeMap, HashMap, HashSet};
use std::fmt;
use std::fs::{self, File};
use std::io::{BufReader, Cursor, Read};
use std::path::{Path, PathBuf};

/// Four-byte GGUF file magic (`"GGUF"`).
pub const GGUF_MAGIC: [u8; 4] = *b"GGUF";
/// Supported GGUF wire format version.
pub const GGUF_VERSION_3: u32 = 3;
/// Default byte alignment for GGUF tensor data sections (`general.alignment`).
pub const DEFAULT_GGUF_ALIGNMENT: u64 = 32;
/// Minimum accepted `general.alignment` (power-of-two, `>= 16` for GPU binding).
pub const MIN_GGUF_ALIGNMENT: u64 = 16;
/// Maximum tensor rank defined by GGML (`GGML_MAX_DIMS`).
pub const GGUF_MAX_DIMS: usize = 4;
/// Canonical tensor name for external per-layer token embeddings (PLE / Engram).
pub const PLE_TENSOR_NAME: &str = "per_layer_token_embd.weight";

const GENERAL_ALIGNMENT_KEY: &str = "general.alignment";
const GENERAL_ARCHITECTURE_KEY: &str = "general.architecture";
const GENERAL_ARCHITECTURE_DFLASH: &str = "dflash";
const GENERAL_ARCHITECTURE_DFLY: &str = "hy_v4_next_dfly";
const GENERAL_TYPE_KEY: &str = "general.type";
const GENERAL_TYPE_MMPROJ: &str = "mmproj";
const DFLASH_EMBEDDING_LENGTH_KEY: &str = "dflash.embedding_length";
const DFLASH_BLOCK_COUNT_KEY: &str = "dflash.block_count";
const DFLASH_BLOCK_SIZE_KEY: &str = "dflash.block_size";
const DFLASH_TARGET_LAYERS_KEY: &str = "dflash.target_layers";
const DFLASH_ATTENTION_COMPRESS_RATIOS_KEY: &str = "dflash.attention.compress_ratios";
const DFLASH_LEGACY_COMPRESS_RATIOS_KEY: &str = "dflash.compress_ratios";
const DFLASH_EXPERT_GATING_FUNC_KEY: &str = "dflash.expert_gating_func";
const DFLASH_HC_SINGLE_PASS_KEY: &str = "dflash.hyper_connection.single_pass";
const DFLASH_EXPERT_GATING_SQRTSOFTPLUS: u32 = 4;
const MAX_DSPARK_BLOCK_SIZE: usize = 16;
const DFLY_SCHEMA_VERSION_KEY: &str = "hy_v4_next_dfly.schema_version";
const DFLY_EMBEDDING_LENGTH_KEY: &str = "hy_v4_next_dfly.embedding_length";
const DFLY_BLOCK_COUNT_KEY: &str = "hy_v4_next_dfly.block_count";
const DFLY_BLOCK_SIZE_KEY: &str = "hy_v4_next_dfly.block_size";
const DFLY_TARGET_KV_LAYERS_KEY: &str = "hy_v4_next_dfly.target_kv_layers";
const DFLY_TARGET_INDEX_LAYERS_KEY: &str = "hy_v4_next_dfly.target_index_layers";
const DFLY_MTP_FUSION_KEY: &str = "hy_v4_next_dfly.mtp_fusion";
const DFLY_LOGIT_CORRECTION_RANK_KEY: &str = "hy_v4_next_dfly.logit_correction_rank";
const DFLY_HAS_CONFIDENCE_HEAD_KEY: &str = "hy_v4_next_dfly.has_confidence_head";
const MAX_DFLY_BLOCK_SIZE: usize = 16;
const CLIP_PROJECTOR_TYPE_KEY: &str = "clip.projector_type";
const CLIP_VISION_PROJECTOR_TYPE_KEY: &str = "clip.vision.projector_type";
const CLIP_HAS_VISION_ENCODER_KEY: &str = "clip.has_vision_encoder";
const CLIP_VISION_EMBEDDING_LENGTH_KEY: &str = "clip.vision.embedding_length";
const CLIP_VISION_BLOCK_COUNT_KEY: &str = "clip.vision.block_count";
const CLIP_VISION_HEAD_COUNT_KEY: &str = "clip.vision.attention.head_count";
const CLIP_VISION_FEED_FORWARD_LENGTH_KEY: &str = "clip.vision.feed_forward_length";
const CLIP_VISION_PATCH_SIZE_KEY: &str = "clip.vision.patch_size";
const CLIP_VISION_IMAGE_SIZE_KEY: &str = "clip.vision.image_size";
const CLIP_VISION_IMAGE_MIN_PIXELS_KEY: &str = "clip.vision.image_min_pixels";
const CLIP_VISION_IMAGE_MEAN_KEY: &str = "clip.vision.image_mean";
const CLIP_VISION_IMAGE_STD_KEY: &str = "clip.vision.image_std";
const CLIP_VISION_LAYER_NORM_EPSILON_KEY: &str = "clip.vision.attention.layer_norm_epsilon";
const CLIP_VISION_PROJECTOR_SCALE_FACTOR_KEY: &str = "clip.vision.projector.scale_factor";
const CLIP_VISION_SPATIAL_MERGE_SIZE_KEY: &str = "clip.vision.spatial_merge_size";
const CLIP_VISION_PROJECTION_DIM_KEY: &str = "clip.vision.projection_dim";
const CLIP_USE_SILU_KEY: &str = "clip.use_silu";
const SPLIT_NO_KEY: &str = "split.no";
const SPLIT_COUNT_KEY: &str = "split.count";
const SPLIT_TENSORS_COUNT_KEY: &str = "split.tensors.count";

const GGUF_MAX_STRING_BYTES: u64 = 1024 * 1024 * 1024;
const GGUF_MAX_ARRAY_ELEMENTS: u64 = 1024 * 1024 * 1024;
const GGUF_MAX_TENSOR_NAME_BYTES: usize = 64;
const GGUF_MAX_ARRAY_DEPTH: usize = 8;

/// Errors returned while parsing, validating, or discovering GGUF v3 files.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum GgufError {
    /// Filesystem or stream I/O error.
    Io {
        path: Option<PathBuf>,
        message: String,
    },
    /// File magic bytes did not equal `"GGUF"`.
    InvalidMagic([u8; 4]),
    /// GGUF version was not `3`.
    UnsupportedVersion(u32),
    /// Unexpected end of stream while reading header, metadata, or tensor descriptors.
    Truncated {
        context: &'static str,
        needed: u64,
        available: u64,
    },
    /// `general.alignment` was `< 16` or not a power of two.
    InvalidAlignment(u64),
    /// A metadata key had an unexpected GGUF value type.
    InvalidMetadataType {
        key: String,
        expected: GgufValueType,
        actual: GgufValueType,
    },
    /// Unknown GGUF KV value type tag.
    UnknownValueType(u32),
    /// Boolean value byte was neither `0` nor `1`.
    InvalidBool(u8),
    /// Key, tensor name, or string value was not valid UTF-8.
    InvalidUtf8 { context: &'static str },
    /// Metadata key or tensor name was empty, contained a NUL byte, or exceeded limits.
    InvalidIdentifier {
        context: &'static str,
        reason: &'static str,
    },
    /// A metadata key appeared more than once in the same GGUF file.
    DuplicateMetadataKey(String),
    /// A tensor name appeared more than once within a file or across shards.
    DuplicateTensor(String),
    /// Unrecognized or removed `ggml_type` enum discriminant.
    UnknownGgmlType(u32),
    /// Tensor rank exceeded [`GGUF_MAX_DIMS`].
    InvalidTensorRank { name: String, rank: u32 },
    /// Tensor dimension was negative when interpreted as GGML `int64_t`.
    InvalidTensorDim {
        name: String,
        dim_index: usize,
        value: i64,
    },
    /// Innermost dimension `ne[0]` was not divisible by the type's block size.
    RowNotDivisibleByBlock {
        name: String,
        ggml_type: GgmlType,
        ne0: u64,
        block_elements: usize,
    },
    /// Tensor relative offset was not a multiple of `general.alignment`.
    UnalignedTensorOffset {
        name: String,
        offset: u64,
        alignment: u64,
    },
    /// Checked `u64` / `i64` arithmetic overflowed while computing counts, sizes, or offsets.
    SizeOverflow { context: &'static str },
    /// Tensor byte span extended past the end of its shard file.
    TensorOutOfBounds {
        name: String,
        offset: u64,
        byte_len: u64,
        file_len: u64,
    },
    /// Header count, string length, array length, or nesting depth exceeded safety bounds.
    CountLimitExceeded {
        context: &'static str,
        count: u64,
        limit: u64,
    },
    /// Shard set constructor was given zero backbone shards.
    EmptyShardSet,
    /// An expected split shard file was missing on disk.
    MissingShard {
        expected_index: usize,
        expected_count: usize,
        path: PathBuf,
    },
    /// Split shard filename did not match `<prefix>-00001-of-<NNNNN>.gguf`.
    InvalidSplitPath { path: PathBuf, expected_count: u16 },
    /// Shard `split.no` did not match its expected zero-based shard position.
    InvalidSplitIndex {
        shard_position: usize,
        expected: u16,
        actual: Option<u16>,
    },
    /// Observed shard count disagreed with `split.count`.
    SplitCountMismatch { expected: usize, actual: usize },
    /// Sum of backbone shard tensors disagreed with `split.tensors.count`.
    TensorCountMismatch { expected: u64, actual: u64 },
    /// Directory discovery found no backbone `.gguf` files.
    NoBackboneFound { dir: PathBuf },
    /// Directory discovery found multiple backbone `.gguf` builds.
    AmbiguousBackbone {
        dir: PathBuf,
        candidates: Vec<PathBuf>,
    },
    /// Tensor uses a valid `ggml_type` that has no supported execution kernel for its role.
    UnsupportedKernelType { tensor: String, ggml_type: GgmlType },
    /// A required metadata key was absent from the GGUF header.
    MissingMetadataKey(String),
    /// A metadata key had an invalid value for its contract.
    InvalidMetadataValue { key: String, reason: String },
    /// An `mmproj` GGUF file contained no 2D `.weight` matrix tensors.
    MissingMmprojMatrixTensors { path: PathBuf },
}

impl fmt::Display for GgufError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io { path: Some(p), message } => {
                write!(f, "GGUF I/O error for '{}': {message}", p.display())
            }
            Self::Io { path: None, message } => write!(f, "GGUF I/O error: {message}"),
            Self::InvalidMagic(bytes) => {
                write!(f, "invalid GGUF magic {bytes:?}, expected {GGUF_MAGIC:?}")
            }
            Self::UnsupportedVersion(v) => {
                write!(f, "unsupported GGUF version {v}, expected {GGUF_VERSION_3}")
            }
            Self::Truncated {
                context,
                needed,
                available,
            } => write!(
                f,
                "truncated GGUF stream while reading {context}: needed {needed} bytes, only {available} available"
            ),
            Self::InvalidAlignment(a) => write!(
                f,
                "invalid GGUF general.alignment {a}: must be a power of two >= {MIN_GGUF_ALIGNMENT}"
            ),
            Self::InvalidMetadataType {
                key,
                expected,
                actual,
            } => write!(
                f,
                "GGUF metadata key '{key}' has type {actual:?}, expected {expected:?}"
            ),
            Self::UnknownValueType(tag) => write!(f, "unknown GGUF metadata value type {tag}"),
            Self::InvalidBool(b) => write!(f, "invalid GGUF bool byte {b}, expected 0 or 1"),
            Self::InvalidUtf8 { context } => write!(f, "invalid UTF-8 in GGUF {context}"),
            Self::InvalidIdentifier { context, reason } => {
                write!(f, "invalid GGUF {context}: {reason}")
            }
            Self::DuplicateMetadataKey(k) => write!(f, "duplicate GGUF metadata key '{k}'"),
            Self::DuplicateTensor(name) => write!(f, "duplicate GGUF tensor '{name}'"),
            Self::UnknownGgmlType(raw) => write!(f, "unknown or removed ggml_type id {raw}"),
            Self::InvalidTensorRank { name, rank } => write!(
                f,
                "GGUF tensor '{name}' has rank {rank}, exceeding max {GGUF_MAX_DIMS}"
            ),
            Self::InvalidTensorDim {
                name,
                dim_index,
                value,
            } => write!(
                f,
                "GGUF tensor '{name}' has negative dim[{dim_index}] = {value}"
            ),
            Self::RowNotDivisibleByBlock {
                name,
                ggml_type,
                ne0,
                block_elements,
            } => write!(
                f,
                "GGUF tensor '{name}' ({ggml_type}) row width {ne0} is not divisible by block size {block_elements}"
            ),
            Self::UnalignedTensorOffset {
                name,
                offset,
                alignment,
            } => write!(
                f,
                "GGUF tensor '{name}' offset {offset} is not aligned to {alignment} bytes"
            ),
            Self::SizeOverflow { context } => write!(f, "GGUF arithmetic overflow in {context}"),
            Self::TensorOutOfBounds {
                name,
                offset,
                byte_len,
                file_len,
            } => write!(
                f,
                "GGUF tensor '{name}' span [{offset}, {} ) exceeds file length {file_len}",
                offset.saturating_add(*byte_len)
            ),
            Self::CountLimitExceeded {
                context,
                count,
                limit,
            } => write!(f, "GGUF {context} count {count} exceeds limit {limit}"),
            Self::EmptyShardSet => write!(f, "GGUF shard set must contain at least one shard"),
            Self::MissingShard {
                expected_index,
                expected_count,
                path,
            } => write!(
                f,
                "missing GGUF split shard {}/{expected_count} at '{}'",
                expected_index + 1,
                path.display()
            ),
            Self::InvalidSplitPath {
                path,
                expected_count,
            } => write!(
                f,
                "cannot derive {expected_count} split shard paths from '{}'",
                path.display()
            ),
            Self::InvalidSplitIndex {
                shard_position,
                expected,
                actual,
            } => write!(
                f,
                "GGUF shard at position {shard_position} has split.no={actual:?}, expected {expected}"
            ),
            Self::SplitCountMismatch { expected, actual } => write!(
                f,
                "GGUF split shard count mismatch: expected {expected}, got {actual}"
            ),
            Self::TensorCountMismatch { expected, actual } => write!(
                f,
                "GGUF split.tensors.count mismatch: expected {expected}, found {actual}"
            ),
            Self::NoBackboneFound { dir } => {
                write!(f, "no backbone GGUF files found in '{}'", dir.display())
            }
            Self::AmbiguousBackbone { dir, candidates } => {
                let names: Vec<String> = candidates
                    .iter()
                    .map(|p| p.display().to_string())
                    .collect();
                write!(
                    f,
                    "multiple GGUF backbone builds found in '{}': {}",
                    dir.display(),
                    names.join(", ")
                )
            }
            Self::UnsupportedKernelType { tensor, ggml_type } => write!(
                f,
                "GGUF tensor '{tensor}' uses unsupported ggml_type {ggml_type}"
            ),
            Self::MissingMetadataKey(key) => {
                write!(f, "missing required GGUF metadata key '{key}'")
            }
            Self::InvalidMetadataValue { key, reason } => {
                write!(f, "invalid GGUF metadata value for '{key}': {reason}")
            }
            Self::MissingMmprojMatrixTensors { path } => write!(
                f,
                "mmproj GGUF '{}' contains no 2D .weight matrix tensors",
                path.display()
            ),
        }
    }
}

impl std::error::Error for GgufError {}

/// Active GGML tensor element / block quantization types from `llama.cpp` `4d2408eae`.
///
/// The `_K` suffix on super-block quant variants (`Q2_K`..`Q8_K`) mirrors GGML's
/// canonical block names (`block_q2_K`..`block_q8_K`).
#[allow(non_camel_case_types)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u32)]
pub enum GgmlType {
    F32 = 0,
    F16 = 1,
    Q4_0 = 2,
    Q4_1 = 3,
    Q5_0 = 6,
    Q5_1 = 7,
    Q8_0 = 8,
    Q8_1 = 9,
    Q2_K = 10,
    Q3_K = 11,
    Q4_K = 12,
    Q5_K = 13,
    Q6_K = 14,
    Q8_K = 15,
    Iq2Xxs = 16,
    Iq2Xs = 17,
    Iq3Xxs = 18,
    Iq1S = 19,
    Iq4Nl = 20,
    Iq3S = 21,
    Iq2S = 22,
    Iq4Xs = 23,
    I8 = 24,
    I16 = 25,
    I32 = 26,
    I64 = 27,
    F64 = 28,
    Iq1M = 29,
    Bf16 = 30,
    Tq1_0 = 34,
    Tq2_0 = 35,
    Mxfp4 = 39,
    Nvfp4 = 40,
    Q1_0 = 41,
    Q2_0 = 42,
    F8E4m3 = 43,
    Ptq1_0 = 143,
}

impl GgmlType {
    /// Every active `ggml_type` supported by `llama.cpp` `4d2408eae`.
    pub const ALL: &'static [Self] = &[
        Self::F32,
        Self::F16,
        Self::Q4_0,
        Self::Q4_1,
        Self::Q5_0,
        Self::Q5_1,
        Self::Q8_0,
        Self::Q8_1,
        Self::Q2_K,
        Self::Q3_K,
        Self::Q4_K,
        Self::Q5_K,
        Self::Q6_K,
        Self::Q8_K,
        Self::Iq2Xxs,
        Self::Iq2Xs,
        Self::Iq3Xxs,
        Self::Iq1S,
        Self::Iq4Nl,
        Self::Iq3S,
        Self::Iq2S,
        Self::Iq4Xs,
        Self::I8,
        Self::I16,
        Self::I32,
        Self::I64,
        Self::F64,
        Self::Iq1M,
        Self::Bf16,
        Self::Tq1_0,
        Self::Tq2_0,
        Self::Mxfp4,
        Self::Nvfp4,
        Self::Q1_0,
        Self::Q2_0,
        Self::F8E4m3,
        Self::Ptq1_0,
    ];

    /// Decode a wire `ggml_type` discriminant, rejecting removed or unknown IDs.
    pub const fn from_u32(raw: u32) -> Result<Self, GgufError> {
        match raw {
            0 => Ok(Self::F32),
            1 => Ok(Self::F16),
            2 => Ok(Self::Q4_0),
            3 => Ok(Self::Q4_1),
            6 => Ok(Self::Q5_0),
            7 => Ok(Self::Q5_1),
            8 => Ok(Self::Q8_0),
            9 => Ok(Self::Q8_1),
            10 => Ok(Self::Q2_K),
            11 => Ok(Self::Q3_K),
            12 => Ok(Self::Q4_K),
            13 => Ok(Self::Q5_K),
            14 => Ok(Self::Q6_K),
            15 => Ok(Self::Q8_K),
            16 => Ok(Self::Iq2Xxs),
            17 => Ok(Self::Iq2Xs),
            18 => Ok(Self::Iq3Xxs),
            19 => Ok(Self::Iq1S),
            20 => Ok(Self::Iq4Nl),
            21 => Ok(Self::Iq3S),
            22 => Ok(Self::Iq2S),
            23 => Ok(Self::Iq4Xs),
            24 => Ok(Self::I8),
            25 => Ok(Self::I16),
            26 => Ok(Self::I32),
            27 => Ok(Self::I64),
            28 => Ok(Self::F64),
            29 => Ok(Self::Iq1M),
            30 => Ok(Self::Bf16),
            34 => Ok(Self::Tq1_0),
            35 => Ok(Self::Tq2_0),
            39 => Ok(Self::Mxfp4),
            40 => Ok(Self::Nvfp4),
            41 => Ok(Self::Q1_0),
            42 => Ok(Self::Q2_0),
            43 => Ok(Self::F8E4m3),
            143 => Ok(Self::Ptq1_0),
            other => Err(GgufError::UnknownGgmlType(other)),
        }
    }

    /// Return the wire `ggml_type` enum ID.
    pub const fn as_u32(self) -> u32 {
        self as u32
    }

    /// Canonical GGML type name (`type_traits[t].type_name`).
    pub const fn name(self) -> &'static str {
        match self {
            Self::F32 => "f32",
            Self::F16 => "f16",
            Self::Q4_0 => "q4_0",
            Self::Q4_1 => "q4_1",
            Self::Q5_0 => "q5_0",
            Self::Q5_1 => "q5_1",
            Self::Q8_0 => "q8_0",
            Self::Q8_1 => "q8_1",
            Self::Q2_K => "q2_K",
            Self::Q3_K => "q3_K",
            Self::Q4_K => "q4_K",
            Self::Q5_K => "q5_K",
            Self::Q6_K => "q6_K",
            Self::Q8_K => "q8_K",
            Self::Iq2Xxs => "iq2_xxs",
            Self::Iq2Xs => "iq2_xs",
            Self::Iq3Xxs => "iq3_xxs",
            Self::Iq1S => "iq1_s",
            Self::Iq4Nl => "iq4_nl",
            Self::Iq3S => "iq3_s",
            Self::Iq2S => "iq2_s",
            Self::Iq4Xs => "iq4_xs",
            Self::I8 => "i8",
            Self::I16 => "i16",
            Self::I32 => "i32",
            Self::I64 => "i64",
            Self::F64 => "f64",
            Self::Iq1M => "iq1_m",
            Self::Bf16 => "bf16",
            Self::Tq1_0 => "tq1_0",
            Self::Tq2_0 => "tq2_0",
            Self::Mxfp4 => "mxfp4",
            Self::Nvfp4 => "nvfp4",
            Self::Q1_0 => "q1_0",
            Self::Q2_0 => "q2_0",
            Self::F8E4m3 => "f8_e4m3",
            Self::Ptq1_0 => "ptq1_0",
        }
    }

    /// Elements per GGML block (`blck_size` / `QK`).
    pub const fn block_elements(self) -> usize {
        match self {
            Self::F32
            | Self::F16
            | Self::I8
            | Self::I16
            | Self::I32
            | Self::I64
            | Self::F64
            | Self::Bf16
            | Self::F8E4m3 => 1,
            Self::Q4_0
            | Self::Q4_1
            | Self::Q5_0
            | Self::Q5_1
            | Self::Q8_0
            | Self::Q8_1
            | Self::Iq4Nl
            | Self::Mxfp4 => 32,
            Self::Nvfp4 | Self::Q2_0 => 64,
            Self::Q1_0 | Self::Ptq1_0 => 128,
            Self::Q2_K
            | Self::Q3_K
            | Self::Q4_K
            | Self::Q5_K
            | Self::Q6_K
            | Self::Q8_K
            | Self::Iq2Xxs
            | Self::Iq2Xs
            | Self::Iq3Xxs
            | Self::Iq1S
            | Self::Iq3S
            | Self::Iq2S
            | Self::Iq4Xs
            | Self::Iq1M
            | Self::Tq1_0
            | Self::Tq2_0 => 256,
        }
    }

    /// Encoded byte width per GGML block (`type_size` / `sizeof(block_*)`).
    pub const fn block_bytes(self) -> usize {
        match self {
            Self::I8 | Self::F8E4m3 => 1,
            Self::F16 | Self::I16 | Self::Bf16 => 2,
            Self::F32 | Self::I32 => 4,
            Self::I64 | Self::F64 => 8,
            Self::Mxfp4 => 17,
            Self::Q4_0 | Self::Iq4Nl | Self::Q1_0 | Self::Q2_0 => 18,
            Self::Q4_1 => 20,
            Self::Q5_0 => 22,
            Self::Q5_1 => 24,
            Self::Ptq1_0 => 28,
            Self::Q8_0 => 34,
            Self::Q8_1 | Self::Nvfp4 => 36,
            Self::Iq1S => 50,
            Self::Tq1_0 => 54,
            Self::Iq1M => 56,
            Self::Iq2Xxs | Self::Tq2_0 => 66,
            Self::Iq2Xs => 74,
            Self::Iq2S => 82,
            Self::Q2_K => 84,
            Self::Iq3Xxs => 98,
            Self::Q3_K | Self::Iq3S => 110,
            Self::Iq4Xs => 136,
            Self::Q4_K => 144,
            Self::Q5_K => 176,
            Self::Q6_K => 210,
            Self::Q8_K => 292,
        }
    }

    /// Whether this type stores block-quantized weights (`is_quantized`).
    pub const fn is_quantized(self) -> bool {
        self.block_elements() > 1
    }

    /// Exact byte length of one contiguous row with `ne0` elements.
    pub fn row_bytes(self, ne0: u64) -> Result<u64, GgufError> {
        self.row_bytes_named("", ne0)
    }

    fn row_bytes_named(self, name: &str, ne0: u64) -> Result<u64, GgufError> {
        let block_elements = self.block_elements();
        let block_el_u64 = block_elements as u64;
        if !ne0.is_multiple_of(block_el_u64) {
            return Err(GgufError::RowNotDivisibleByBlock {
                name: name.to_string(),
                ggml_type: self,
                ne0,
                block_elements,
            });
        }
        let blocks = ne0 / block_el_u64;
        blocks
            .checked_mul(self.block_bytes() as u64)
            .ok_or(GgufError::SizeOverflow {
                context: "tensor row bytes",
            })
    }

    /// Exact total byte length of a tensor with GGML inner-to-outer dimensions `dims`.
    pub fn tensor_bytes(self, dims: &[u64]) -> Result<u64, GgufError> {
        self.tensor_bytes_named("", dims)
    }

    fn tensor_bytes_named(self, name: &str, dims: &[u64]) -> Result<u64, GgufError> {
        let ne0 = dims.first().copied().unwrap_or(1);
        // Validate total element count does not overflow i64::MAX (GGML invariant).
        let mut elements = ne0;
        for &d in dims.iter().skip(1) {
            elements = elements.checked_mul(d).ok_or(GgufError::SizeOverflow {
                context: "tensor element count",
            })?;
            if elements > i64::MAX as u64 {
                return Err(GgufError::SizeOverflow {
                    context: "tensor element count",
                });
            }
        }
        if elements > i64::MAX as u64 {
            return Err(GgufError::SizeOverflow {
                context: "tensor element count",
            });
        }

        let mut bytes = self.row_bytes_named(name, ne0)?;
        for &d in dims.iter().skip(1) {
            bytes = bytes.checked_mul(d).ok_or(GgufError::SizeOverflow {
                context: "tensor byte size",
            })?;
        }
        Ok(bytes)
    }
}

impl fmt::Display for GgmlType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}

/// Wire type tag for GGUF metadata values (`enum gguf_type`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u32)]
pub enum GgufValueType {
    U8 = 0,
    I8 = 1,
    U16 = 2,
    I16 = 3,
    U32 = 4,
    I32 = 5,
    F32 = 6,
    Bool = 7,
    String = 8,
    Array = 9,
    U64 = 10,
    I64 = 11,
    F64 = 12,
}

impl GgufValueType {
    /// Decode a wire `gguf_type` discriminant.
    pub const fn from_u32(raw: u32) -> Result<Self, GgufError> {
        match raw {
            0 => Ok(Self::U8),
            1 => Ok(Self::I8),
            2 => Ok(Self::U16),
            3 => Ok(Self::I16),
            4 => Ok(Self::U32),
            5 => Ok(Self::I32),
            6 => Ok(Self::F32),
            7 => Ok(Self::Bool),
            8 => Ok(Self::String),
            9 => Ok(Self::Array),
            10 => Ok(Self::U64),
            11 => Ok(Self::I64),
            12 => Ok(Self::F64),
            other => Err(GgufError::UnknownValueType(other)),
        }
    }

    /// Return the wire `gguf_type` discriminant.
    pub const fn as_u32(self) -> u32 {
        self as u32
    }
}

/// Typed homogeneous GGUF metadata array.
#[derive(Debug, Clone, PartialEq)]
pub enum GgufMetadataArray {
    U8(Vec<u8>),
    I8(Vec<i8>),
    U16(Vec<u16>),
    I16(Vec<i16>),
    U32(Vec<u32>),
    I32(Vec<i32>),
    F32(Vec<f32>),
    Bool(Vec<bool>),
    String(Vec<String>),
    U64(Vec<u64>),
    I64(Vec<i64>),
    F64(Vec<f64>),
    Array(Vec<GgufMetadataArray>),
}

impl GgufMetadataArray {
    /// Wire element type of this array.
    pub const fn element_type(&self) -> GgufValueType {
        match self {
            Self::U8(_) => GgufValueType::U8,
            Self::I8(_) => GgufValueType::I8,
            Self::U16(_) => GgufValueType::U16,
            Self::I16(_) => GgufValueType::I16,
            Self::U32(_) => GgufValueType::U32,
            Self::I32(_) => GgufValueType::I32,
            Self::F32(_) => GgufValueType::F32,
            Self::Bool(_) => GgufValueType::Bool,
            Self::String(_) => GgufValueType::String,
            Self::U64(_) => GgufValueType::U64,
            Self::I64(_) => GgufValueType::I64,
            Self::F64(_) => GgufValueType::F64,
            Self::Array(_) => GgufValueType::Array,
        }
    }

    /// Number of elements in the array.
    pub fn len(&self) -> usize {
        match self {
            Self::U8(v) => v.len(),
            Self::I8(v) => v.len(),
            Self::U16(v) => v.len(),
            Self::I16(v) => v.len(),
            Self::U32(v) => v.len(),
            Self::I32(v) => v.len(),
            Self::F32(v) => v.len(),
            Self::Bool(v) => v.len(),
            Self::String(v) => v.len(),
            Self::U64(v) => v.len(),
            Self::I64(v) => v.len(),
            Self::F64(v) => v.len(),
            Self::Array(v) => v.len(),
        }
    }

    /// Whether the array has zero elements.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

/// Typed GGUF metadata key-value payload.
#[derive(Debug, Clone, PartialEq)]
pub enum GgufMetadataValue {
    U8(u8),
    I8(i8),
    U16(u16),
    I16(i16),
    U32(u32),
    I32(i32),
    F32(f32),
    Bool(bool),
    String(String),
    Array(GgufMetadataArray),
    U64(u64),
    I64(i64),
    F64(f64),
}

impl GgufMetadataValue {
    /// Wire type tag of this value.
    pub const fn value_type(&self) -> GgufValueType {
        match self {
            Self::U8(_) => GgufValueType::U8,
            Self::I8(_) => GgufValueType::I8,
            Self::U16(_) => GgufValueType::U16,
            Self::I16(_) => GgufValueType::I16,
            Self::U32(_) => GgufValueType::U32,
            Self::I32(_) => GgufValueType::I32,
            Self::F32(_) => GgufValueType::F32,
            Self::Bool(_) => GgufValueType::Bool,
            Self::String(_) => GgufValueType::String,
            Self::Array(_) => GgufValueType::Array,
            Self::U64(_) => GgufValueType::U64,
            Self::I64(_) => GgufValueType::I64,
            Self::F64(_) => GgufValueType::F64,
        }
    }

    pub const fn as_u8(&self) -> Option<u8> {
        match self {
            Self::U8(v) => Some(*v),
            _ => None,
        }
    }

    pub const fn as_i8(&self) -> Option<i8> {
        match self {
            Self::I8(v) => Some(*v),
            _ => None,
        }
    }

    pub const fn as_u16(&self) -> Option<u16> {
        match self {
            Self::U16(v) => Some(*v),
            _ => None,
        }
    }

    pub const fn as_i16(&self) -> Option<i16> {
        match self {
            Self::I16(v) => Some(*v),
            _ => None,
        }
    }

    pub const fn as_u32(&self) -> Option<u32> {
        match self {
            Self::U32(v) => Some(*v),
            _ => None,
        }
    }

    pub const fn as_i32(&self) -> Option<i32> {
        match self {
            Self::I32(v) => Some(*v),
            _ => None,
        }
    }

    pub const fn as_u64(&self) -> Option<u64> {
        match self {
            Self::U64(v) => Some(*v),
            _ => None,
        }
    }

    pub const fn as_i64(&self) -> Option<i64> {
        match self {
            Self::I64(v) => Some(*v),
            _ => None,
        }
    }

    pub const fn as_f32(&self) -> Option<f32> {
        match self {
            Self::F32(v) => Some(*v),
            _ => None,
        }
    }

    pub const fn as_f64(&self) -> Option<f64> {
        match self {
            Self::F64(v) => Some(*v),
            _ => None,
        }
    }

    pub const fn as_bool(&self) -> Option<bool> {
        match self {
            Self::Bool(v) => Some(*v),
            _ => None,
        }
    }

    pub fn as_str(&self) -> Option<&str> {
        match self {
            Self::String(s) => Some(s.as_str()),
            _ => None,
        }
    }

    pub const fn as_array(&self) -> Option<&GgufMetadataArray> {
        match self {
            Self::Array(arr) => Some(arr),
            _ => None,
        }
    }

    /// Borrow a string array payload if this value is `Array(String(_))`.
    pub fn as_string_array(&self) -> Option<&[String]> {
        match self {
            Self::Array(GgufMetadataArray::String(v)) => Some(v.as_slice()),
            _ => None,
        }
    }

    /// Borrow an `i32` array payload if this value is `Array(I32(_))`.
    pub fn as_i32_array(&self) -> Option<&[i32]> {
        match self {
            Self::Array(GgufMetadataArray::I32(v)) => Some(v.as_slice()),
            _ => None,
        }
    }

    /// Borrow a `u32` array payload if this value is `Array(U32(_))`.
    pub fn as_u32_array(&self) -> Option<&[u32]> {
        match self {
            Self::Array(GgufMetadataArray::U32(v)) => Some(v.as_slice()),
            _ => None,
        }
    }

    /// Borrow an `f32` array payload if this value is `Array(F32(_))`.
    pub fn as_f32_array(&self) -> Option<&[f32]> {
        match self {
            Self::Array(GgufMetadataArray::F32(v)) => Some(v.as_slice()),
            _ => None,
        }
    }

    /// Losslessly widen any non-negative integer metadata value to `u64`.
    pub fn as_u64_lossless(&self) -> Option<u64> {
        match *self {
            Self::U8(v) => Some(u64::from(v)),
            Self::U16(v) => Some(u64::from(v)),
            Self::U32(v) => Some(u64::from(v)),
            Self::U64(v) => Some(v),
            Self::I8(v) => u64::try_from(v).ok(),
            Self::I16(v) => u64::try_from(v).ok(),
            Self::I32(v) => u64::try_from(v).ok(),
            Self::I64(v) => u64::try_from(v).ok(),
            _ => None,
        }
    }

    /// Losslessly convert any non-negative integer metadata value to `usize`.
    pub fn as_usize(&self) -> Option<usize> {
        self.as_u64_lossless().and_then(|v| usize::try_from(v).ok())
    }
}

/// Descriptor for one tensor inside a GGUF shard.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GgufTensorInfo {
    /// Tensor name (unique within its shard and across a shard set).
    pub name: String,
    /// Dimensions in GGML inner-to-outer order (`[ne0, ne1, ...]`).
    pub dims: Vec<u64>,
    /// GGML element or quantization block type.
    pub ggml_type: GgmlType,
    /// Byte offset relative to the shard's `data_offset`.
    pub relative_offset: u64,
    /// Absolute byte offset from the start of the shard file.
    pub data_offset: u64,
    /// Exact payload size in bytes.
    pub byte_len: u64,
}

impl GgufTensorInfo {
    /// Total element count across all dimensions.
    pub fn element_count(&self) -> Result<u64, GgufError> {
        let mut total = self.dims.first().copied().unwrap_or(1);
        for &d in self.dims.iter().skip(1) {
            total = total.checked_mul(d).ok_or(GgufError::SizeOverflow {
                context: "tensor element count",
            })?;
        }
        Ok(total)
    }

    /// Byte width of one contiguous row (`dims[0]`).
    pub fn row_bytes(&self) -> Result<u64, GgufError> {
        let ne0 = self.dims.first().copied().unwrap_or(1);
        self.ggml_type.row_bytes_named(&self.name, ne0)
    }

    /// Dimensions padded with `1`s to GGML's fixed 4-element `ne` array.
    pub fn ne(&self) -> [u64; GGUF_MAX_DIMS] {
        let mut out = [1u64; GGUF_MAX_DIMS];
        for (dst, &src) in out.iter_mut().zip(self.dims.iter()) {
            *dst = src;
        }
        out
    }
}

/// Parsed GGUF v3 file header, metadata table, and tensor index.
#[derive(Debug, Clone)]
pub struct GgufFile {
    /// Source file path when opened from disk.
    pub path: Option<PathBuf>,
    /// GGUF format version (always [`GGUF_VERSION_3`]).
    pub version: u32,
    /// Validated tensor data alignment in bytes (power of two `>= 16`).
    pub alignment: u64,
    /// Absolute byte offset where the tensor data section begins.
    pub data_offset: u64,
    /// Total file or buffer size in bytes.
    pub file_len: u64,
    /// Metadata key-value pairs in deterministic sorted key order.
    pub metadata: BTreeMap<String, GgufMetadataValue>,
    /// Tensor descriptors in on-disk order.
    pub tensors: Vec<GgufTensorInfo>,
    tensor_index: HashMap<String, usize>,
}

impl GgufFile {
    /// Open and parse the metadata and tensor index of a GGUF v3 file on disk.
    ///
    /// Only the header, KV table, and tensor descriptors are read; tensor data
    /// bytes are not loaded into RAM, while every tensor's `[data_offset, data_offset + byte_len)`
    /// span is validated against the file's actual byte length.
    pub fn open(path: impl AsRef<Path>) -> Result<Self, GgufError> {
        let path_buf = path.as_ref().to_path_buf();
        let file = File::open(&path_buf).map_err(|err| GgufError::Io {
            path: Some(path_buf.clone()),
            message: err.to_string(),
        })?;
        let file_len = file
            .metadata()
            .map_err(|err| GgufError::Io {
                path: Some(path_buf.clone()),
                message: err.to_string(),
            })?
            .len();
        let reader = BufReader::new(file);
        let mut parsed = Self::from_reader_with_path(reader, file_len, Some(path_buf.clone()))?;
        parsed.path = Some(path_buf);
        Ok(parsed)
    }

    /// Parse a GGUF v3 buffer from memory.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, GgufError> {
        Self::from_reader(Cursor::new(bytes), bytes.len() as u64)
    }

    /// Parse a GGUF v3 header, KV table, and tensor descriptors from `reader`.
    pub fn from_reader<R: Read>(reader: R, total_len: u64) -> Result<Self, GgufError> {
        Self::from_reader_with_path(reader, total_len, None)
    }

    fn from_reader_with_path<R: Read>(
        reader: R,
        total_len: u64,
        path: Option<PathBuf>,
    ) -> Result<Self, GgufError> {
        let mut r = BoundedReader::new(reader, total_len, path);

        let magic = r.read_exact_array::<4>("header magic")?;
        if magic != GGUF_MAGIC {
            return Err(GgufError::InvalidMagic(magic));
        }

        let version = r.read_u32("header version")?;
        if version != GGUF_VERSION_3 {
            return Err(GgufError::UnsupportedVersion(version));
        }

        let tensor_count_u64 = r.read_u64("header tensor count")?;
        if tensor_count_u64 > i64::MAX as u64 {
            return Err(GgufError::SizeOverflow {
                context: "header tensor count",
            });
        }
        let kv_count_u64 = r.read_u64("header metadata count")?;
        if kv_count_u64 > i64::MAX as u64 {
            return Err(GgufError::SizeOverflow {
                context: "header metadata count",
            });
        }

        // Guard pre-allocation against forged counts larger than remaining file bytes.
        if kv_count_u64 > GGUF_MAX_ARRAY_ELEMENTS {
            return Err(GgufError::CountLimitExceeded {
                context: "metadata KV entries",
                count: kv_count_u64,
                limit: GGUF_MAX_ARRAY_ELEMENTS,
            });
        }
        if tensor_count_u64 > GGUF_MAX_ARRAY_ELEMENTS {
            return Err(GgufError::CountLimitExceeded {
                context: "tensor entries",
                count: tensor_count_u64,
                limit: GGUF_MAX_ARRAY_ELEMENTS,
            });
        }
        let tensor_count =
            usize::try_from(tensor_count_u64).map_err(|_| GgufError::SizeOverflow {
                context: "header tensor count",
            })?;

        let mut metadata = BTreeMap::new();
        for _ in 0..kv_count_u64 {
            let key = r.read_string("metadata key")?;
            if key.is_empty() {
                return Err(GgufError::InvalidIdentifier {
                    context: "metadata key",
                    reason: "must not be empty",
                });
            }
            if key.as_bytes().contains(&0) {
                return Err(GgufError::InvalidIdentifier {
                    context: "metadata key",
                    reason: "must not contain NUL bytes",
                });
            }
            if metadata.contains_key(&key) {
                return Err(GgufError::DuplicateMetadataKey(key));
            }
            let raw_type = r.read_u32("metadata value type")?;
            let value_type = GgufValueType::from_u32(raw_type)?;
            let value = r.read_value(value_type, 0)?;
            metadata.insert(key, value);
        }

        let alignment = match metadata.get(GENERAL_ALIGNMENT_KEY) {
            None => DEFAULT_GGUF_ALIGNMENT,
            Some(GgufMetadataValue::U32(a)) => {
                let align = u64::from(*a);
                if align < MIN_GGUF_ALIGNMENT || !align.is_power_of_two() {
                    return Err(GgufError::InvalidAlignment(align));
                }
                align
            }
            Some(other) => {
                return Err(GgufError::InvalidMetadataType {
                    key: GENERAL_ALIGNMENT_KEY.to_string(),
                    expected: GgufValueType::U32,
                    actual: other.value_type(),
                });
            }
        };

        struct RawTensor {
            name: String,
            dims: Vec<u64>,
            ggml_type: GgmlType,
            relative_offset: u64,
            byte_len: u64,
        }

        let cap = tensor_count.min((r.remaining() / 24) as usize);
        let mut raw_tensors = Vec::with_capacity(cap);
        let mut seen_names = HashSet::with_capacity(cap);

        for _ in 0..tensor_count {
            let name = r.read_string("tensor name")?;
            if name.is_empty() {
                return Err(GgufError::InvalidIdentifier {
                    context: "tensor name",
                    reason: "must not be empty",
                });
            }
            if name.as_bytes().contains(&0) {
                return Err(GgufError::InvalidIdentifier {
                    context: "tensor name",
                    reason: "must not contain NUL bytes",
                });
            }
            if name.len() >= GGUF_MAX_TENSOR_NAME_BYTES {
                return Err(GgufError::InvalidIdentifier {
                    context: "tensor name",
                    reason: "exceeds GGML_MAX_NAME (64 bytes)",
                });
            }
            if !seen_names.insert(name.clone()) {
                return Err(GgufError::DuplicateTensor(name));
            }

            let rank = r.read_u32("tensor rank")?;
            if rank as usize > GGUF_MAX_DIMS {
                return Err(GgufError::InvalidTensorRank { name, rank });
            }
            let mut dims = Vec::with_capacity(rank as usize);
            for dim_index in 0..rank as usize {
                let raw_dim = r.read_i64("tensor dimension")?;
                if raw_dim < 0 {
                    return Err(GgufError::InvalidTensorDim {
                        name,
                        dim_index,
                        value: raw_dim,
                    });
                }
                dims.push(raw_dim as u64);
            }

            let raw_type = r.read_u32("tensor ggml_type")?;
            let ggml_type = GgmlType::from_u32(raw_type)?;
            let byte_len = ggml_type.tensor_bytes_named(&name, &dims)?;
            let relative_offset = r.read_u64("tensor relative offset")?;
            if !relative_offset.is_multiple_of(alignment) {
                return Err(GgufError::UnalignedTensorOffset {
                    name,
                    offset: relative_offset,
                    alignment,
                });
            }

            raw_tensors.push(RawTensor {
                name,
                dims,
                ggml_type,
                relative_offset,
                byte_len,
            });
        }

        let header_end = r.pos();
        let data_offset = if raw_tensors.is_empty() {
            header_end
        } else {
            let aligned =
                align_up_checked(header_end, alignment).ok_or(GgufError::SizeOverflow {
                    context: "data section alignment",
                })?;
            if aligned > total_len {
                return Err(GgufError::Truncated {
                    context: "data section alignment padding",
                    needed: aligned - header_end,
                    available: total_len.saturating_sub(header_end),
                });
            }
            aligned
        };

        let mut tensors = Vec::with_capacity(raw_tensors.len());
        let mut tensor_index = HashMap::with_capacity(raw_tensors.len());
        for (idx, rt) in raw_tensors.into_iter().enumerate() {
            let abs_offset =
                data_offset
                    .checked_add(rt.relative_offset)
                    .ok_or(GgufError::SizeOverflow {
                        context: "tensor absolute byte offset",
                    })?;
            let end_offset =
                abs_offset
                    .checked_add(rt.byte_len)
                    .ok_or(GgufError::SizeOverflow {
                        context: "tensor end byte offset",
                    })?;
            if end_offset > total_len {
                return Err(GgufError::TensorOutOfBounds {
                    name: rt.name,
                    offset: abs_offset,
                    byte_len: rt.byte_len,
                    file_len: total_len,
                });
            }
            tensor_index.insert(rt.name.clone(), idx);
            tensors.push(GgufTensorInfo {
                name: rt.name,
                dims: rt.dims,
                ggml_type: rt.ggml_type,
                relative_offset: rt.relative_offset,
                data_offset: abs_offset,
                byte_len: rt.byte_len,
            });
        }

        Ok(Self {
            path: None,
            version,
            alignment,
            data_offset,
            file_len: total_len,
            metadata,
            tensors,
            tensor_index,
        })
    }

    /// Look up a metadata value by key.
    pub fn metadata(&self, key: &str) -> Option<&GgufMetadataValue> {
        self.metadata.get(key)
    }

    pub fn metadata_str(&self, key: &str) -> Option<&str> {
        self.metadata.get(key).and_then(GgufMetadataValue::as_str)
    }

    pub fn metadata_u16(&self, key: &str) -> Option<u16> {
        self.metadata.get(key).and_then(GgufMetadataValue::as_u16)
    }

    pub fn metadata_u32(&self, key: &str) -> Option<u32> {
        self.metadata.get(key).and_then(GgufMetadataValue::as_u32)
    }

    pub fn metadata_i32(&self, key: &str) -> Option<i32> {
        self.metadata.get(key).and_then(GgufMetadataValue::as_i32)
    }

    pub fn metadata_u64(&self, key: &str) -> Option<u64> {
        self.metadata.get(key).and_then(GgufMetadataValue::as_u64)
    }

    pub fn metadata_f32(&self, key: &str) -> Option<f32> {
        self.metadata.get(key).and_then(GgufMetadataValue::as_f32)
    }

    pub fn metadata_bool(&self, key: &str) -> Option<bool> {
        self.metadata.get(key).and_then(GgufMetadataValue::as_bool)
    }

    /// Look up a tensor descriptor by exact name.
    pub fn tensor(&self, name: &str) -> Option<&GgufTensorInfo> {
        self.tensor_index.get(name).map(|&idx| &self.tensors[idx])
    }

    /// Number of tensors in this file.
    pub fn tensor_count(&self) -> usize {
        self.tensors.len()
    }

    /// Sum of tensor payload bytes in this file.
    pub fn tensor_bytes(&self) -> u64 {
        self.tensors.iter().map(|t| t.byte_len).sum()
    }

    /// Read `split.no` if present.
    pub fn split_no(&self) -> Result<Option<u16>, GgufError> {
        read_optional_u16(&self.metadata, SPLIT_NO_KEY)
    }

    /// Read `split.count` if present.
    pub fn split_count(&self) -> Result<Option<u16>, GgufError> {
        read_optional_u16(&self.metadata, SPLIT_COUNT_KEY)
    }

    /// Read `split.tensors.count` if present.
    pub fn split_tensors_count(&self) -> Result<Option<u64>, GgufError> {
        match self.metadata.get(SPLIT_TENSORS_COUNT_KEY) {
            None => Ok(None),
            Some(val) => {
                val.as_u64_lossless()
                    .map(Some)
                    .ok_or_else(|| GgufError::InvalidMetadataType {
                        key: SPLIT_TENSORS_COUNT_KEY.to_string(),
                        expected: GgufValueType::I32,
                        actual: val.value_type(),
                    })
            }
        }
    }

    /// Whether this file is a standalone PLE/Engram-only shard containing solely
    /// [`PLE_TENSOR_NAME`] (`per_layer_token_embd.weight`).
    pub fn is_ple_only(&self) -> bool {
        self.tensors.len() == 1 && self.tensors[0].name == PLE_TENSOR_NAME
    }

    /// Whether this file declares `general.type = "mmproj"`.
    pub fn is_mmproj(&self) -> bool {
        self.metadata_str(GENERAL_TYPE_KEY) == Some(GENERAL_TYPE_MMPROJ)
    }

    /// Whether this file is a speculative drafter sidecar
    /// (`general.architecture = "dflash"` or `"hy_v4_next_dfly"`).
    pub fn is_speculator_draft(&self) -> bool {
        matches!(
            self.metadata_str(GENERAL_ARCHITECTURE_KEY),
            Some(GENERAL_ARCHITECTURE_DFLASH | GENERAL_ARCHITECTURE_DFLY)
        )
    }
}

/// Entry in a unified multi-shard tensor table.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GgufShardTensor {
    /// Zero-based index into [`GgufShardSet::shards`].
    pub shard_index: usize,
    /// Tensor metadata and byte offsets within `shards[shard_index]`.
    pub info: GgufTensorInfo,
    /// `true` when this tensor resides in an auxiliary shard (e.g. external PLE/Engram).
    pub is_auxiliary: bool,
}

/// Validated multi-shard GGUF v3 model set (backbone shards + optional auxiliary shards).
#[derive(Debug, Clone)]
pub struct GgufShardSet {
    shards: Vec<GgufFile>,
    backbone_shard_count: usize,
    tensors: HashMap<String, GgufShardTensor>,
    tensor_names: Vec<String>,
}

impl GgufShardSet {
    /// Open a single-file or multi-shard GGUF model from shard 1 (or the single `.gguf` file).
    ///
    /// When `split.count > 1`, sibling shards `<prefix>-00001-of-<NNNNN>.gguf` through
    /// `<prefix>-<NNNNN>-of-<NNNNN>.gguf` are resolved in the same directory and validated.
    pub fn open(first_or_single: impl AsRef<Path>) -> Result<Self, GgufError> {
        Self::open_with_auxiliary(first_or_single, &[])
    }

    /// Open a single-file or multi-shard GGUF model plus explicit auxiliary shards
    /// (such as an external PLE/Engram `per_layer_token_embd.weight` shard).
    pub fn open_with_auxiliary(
        first_or_single: impl AsRef<Path>,
        auxiliary_shards: &[PathBuf],
    ) -> Result<Self, GgufError> {
        let first_path = first_or_single.as_ref();
        let first = GgufFile::open(first_path)?;
        let backbone_paths = resolve_split_paths_from_first(first_path, &first)?;

        let mut aux_files = Vec::with_capacity(auxiliary_shards.len());
        for aux_path in auxiliary_shards {
            aux_files.push(GgufFile::open(aux_path)?);
        }
        let has_explicit_ple = aux_files.iter().any(GgufFile::is_ple_only);
        let declared_tensors = first.split_tensors_count()?;

        let mut backbone_files = Vec::with_capacity(backbone_paths.len());
        let mut loaded_tensors = first.tensor_count() as u64;
        backbone_files.push(first);
        for (idx, shard_path) in backbone_paths.iter().enumerate().skip(1) {
            if !shard_path.is_file() {
                let is_last_shard = idx + 1 == backbone_paths.len();
                let loaded_has_ple = backbone_files
                    .iter()
                    .any(|s| s.tensor(PLE_TENSOR_NAME).is_some());
                let trailing_ple_satisfied = is_trailing_ple_satisfied(
                    is_last_shard,
                    has_explicit_ple,
                    loaded_has_ple,
                    declared_tensors,
                    loaded_tensors,
                );
                if trailing_ple_satisfied {
                    break;
                }
                return Err(GgufError::MissingShard {
                    expected_index: idx,
                    expected_count: backbone_paths.len(),
                    path: shard_path.clone(),
                });
            }
            let shard = GgufFile::open(shard_path)?;
            loaded_tensors = loaded_tensors
                .checked_add(shard.tensor_count() as u64)
                .ok_or(GgufError::SizeOverflow {
                    context: "backbone tensor count",
                })?;
            backbone_files.push(shard);
        }

        Self::from_files(backbone_files, aux_files)
    }

    /// Open an explicit ordered list of backbone shards plus optional auxiliary shards.
    pub fn open_explicit(
        backbone_shards: &[PathBuf],
        auxiliary_shards: &[PathBuf],
    ) -> Result<Self, GgufError> {
        if backbone_shards.is_empty() {
            return Err(GgufError::EmptyShardSet);
        }
        let mut backbone_files = Vec::with_capacity(backbone_shards.len());
        for path in backbone_shards {
            backbone_files.push(GgufFile::open(path)?);
        }
        let mut aux_files = Vec::with_capacity(auxiliary_shards.len());
        for path in auxiliary_shards {
            aux_files.push(GgufFile::open(path)?);
        }
        Self::from_files(backbone_files, aux_files)
    }

    /// Validate and assemble a shard set from already-parsed [`GgufFile`] instances.
    pub fn from_files(
        backbone_shards: Vec<GgufFile>,
        auxiliary_shards: Vec<GgufFile>,
    ) -> Result<Self, GgufError> {
        if backbone_shards.is_empty() {
            return Err(GgufError::EmptyShardSet);
        }

        let primary = &backbone_shards[0];
        let declared_split_count = primary.split_count()?.unwrap_or(1);
        let declared_tensors = primary.split_tensors_count()?;
        let has_explicit_ple = auxiliary_shards.iter().any(GgufFile::is_ple_only);

        let mut split_tensor_total = 0u64;
        for shard in &backbone_shards {
            split_tensor_total = split_tensor_total
                .checked_add(shard.tensor_count() as u64)
                .ok_or(GgufError::SizeOverflow {
                    context: "backbone tensor count",
                })?;
        }
        let loaded_has_ple = backbone_shards
            .iter()
            .any(|s| s.tensor(PLE_TENSOR_NAME).is_some());
        let trailing_ple_satisfied = is_trailing_ple_satisfied(
            declared_split_count > 1
                && backbone_shards.len() + 1 == usize::from(declared_split_count),
            has_explicit_ple,
            loaded_has_ple,
            declared_tensors,
            split_tensor_total,
        );

        if declared_split_count > 1 {
            let first_no = primary.split_no()?;
            if first_no != Some(0) {
                return Err(GgufError::InvalidSplitIndex {
                    shard_position: 0,
                    expected: 0,
                    actual: first_no,
                });
            }
            if !trailing_ple_satisfied && backbone_shards.len() != usize::from(declared_split_count)
            {
                return Err(GgufError::SplitCountMismatch {
                    expected: usize::from(declared_split_count),
                    actual: backbone_shards.len(),
                });
            }
            for (pos, shard) in backbone_shards.iter().enumerate() {
                let expected_no = u16::try_from(pos).map_err(|_| GgufError::SizeOverflow {
                    context: "split shard index",
                })?;
                let actual_no = shard.split_no()?;
                if actual_no != Some(expected_no) {
                    return Err(GgufError::InvalidSplitIndex {
                        shard_position: pos,
                        expected: expected_no,
                        actual: actual_no,
                    });
                }
                if let Some(shard_count) = shard.split_count()? {
                    if shard_count != declared_split_count {
                        return Err(GgufError::SplitCountMismatch {
                            expected: usize::from(declared_split_count),
                            actual: usize::from(shard_count),
                        });
                    }
                }
            }
        } else {
            if let Some(first_no) = primary.split_no()? {
                if first_no != 0 {
                    return Err(GgufError::InvalidSplitIndex {
                        shard_position: 0,
                        expected: 0,
                        actual: Some(first_no),
                    });
                }
            }
            if backbone_shards.len() != 1 {
                return Err(GgufError::SplitCountMismatch {
                    expected: 1,
                    actual: backbone_shards.len(),
                });
            }
        }

        if !trailing_ple_satisfied {
            if let Some(expected_tensors) = declared_tensors {
                if split_tensor_total != expected_tensors {
                    return Err(GgufError::TensorCountMismatch {
                        expected: expected_tensors,
                        actual: split_tensor_total,
                    });
                }
            }
        }

        // Partition non-primary PLE-only split shards out of `backbone_shards()`
        // after validating `split.*` metadata over the full split set.
        let mut kept_backbone = Vec::with_capacity(backbone_shards.len());
        let mut split_ple_shards = Vec::new();
        for (pos, shard) in backbone_shards.into_iter().enumerate() {
            if pos > 0 && shard.is_ple_only() {
                split_ple_shards.push(shard);
            } else {
                kept_backbone.push(shard);
            }
        }

        // Reject duplicate PLE definitions within the split set before any
        // explicit `--ple` override is applied.
        if split_ple_shards.len() > 1
            || (!split_ple_shards.is_empty()
                && kept_backbone
                    .iter()
                    .any(|s| s.tensor(PLE_TENSOR_NAME).is_some()))
        {
            return Err(GgufError::DuplicateTensor(PLE_TENSOR_NAME.to_string()));
        }

        let backbone_shard_count = kept_backbone.len();
        let active_split_ple_len = if has_explicit_ple {
            0
        } else {
            split_ple_shards.len()
        };
        let mut shards = Vec::with_capacity(
            backbone_shard_count + active_split_ple_len + auxiliary_shards.len(),
        );
        shards.extend(kept_backbone);
        if !has_explicit_ple {
            shards.extend(split_ple_shards);
        }
        shards.extend(auxiliary_shards);

        let mut tensors: HashMap<String, GgufShardTensor> = HashMap::new();
        let mut tensor_names: Vec<String> = Vec::new();

        for (shard_index, shard) in shards.iter().enumerate() {
            let is_auxiliary = shard_index >= backbone_shard_count;
            let allow_ple_override = is_auxiliary && shard.is_ple_only();
            for info in &shard.tensors {
                if let Some(existing) = tensors.get(&info.name) {
                    // An auxiliary PLE-only shard may override an in-backbone PLE tensor
                    // (matching llama.cpp's `--ple` behavior), never another auxiliary shard.
                    if allow_ple_override && !existing.is_auxiliary {
                        tensors.insert(
                            info.name.clone(),
                            GgufShardTensor {
                                shard_index,
                                info: info.clone(),
                                is_auxiliary,
                            },
                        );
                        continue;
                    }
                    return Err(GgufError::DuplicateTensor(info.name.clone()));
                }
                tensor_names.push(info.name.clone());
                tensors.insert(
                    info.name.clone(),
                    GgufShardTensor {
                        shard_index,
                        info: info.clone(),
                        is_auxiliary,
                    },
                );
            }
        }

        Ok(Self {
            shards,
            backbone_shard_count,
            tensors,
            tensor_names,
        })
    }

    /// Primary metadata shard (shard 0).
    pub fn primary(&self) -> &GgufFile {
        &self.shards[0]
    }

    /// All loaded shards (backbone shards followed by auxiliary shards).
    pub fn shards(&self) -> &[GgufFile] {
        &self.shards
    }

    /// Backbone shards only (excluding appended auxiliary shards).
    pub fn backbone_shards(&self) -> &[GgufFile] {
        &self.shards[..self.backbone_shard_count]
    }

    /// Appended auxiliary shards only (such as external PLE/Engram shards).
    pub fn auxiliary_shards(&self) -> &[GgufFile] {
        &self.shards[self.backbone_shard_count..]
    }

    /// Look up a metadata key on the primary shard.
    pub fn metadata(&self, key: &str) -> Option<&GgufMetadataValue> {
        self.primary().metadata(key)
    }

    /// Look up a tensor across all shards.
    pub fn tensor(&self, name: &str) -> Option<&GgufShardTensor> {
        self.tensors.get(name)
    }

    /// Total number of unique tensors registered across all shards.
    pub fn tensor_count(&self) -> usize {
        self.tensors.len()
    }

    /// Deterministic tensor names in load order.
    pub fn tensor_names(&self) -> &[String] {
        &self.tensor_names
    }

    /// Sum of tensor payload bytes belonging to backbone (non-auxiliary) tensors.
    pub fn backbone_tensor_bytes(&self) -> u64 {
        self.tensors
            .values()
            .filter(|t| !t.is_auxiliary)
            .map(|t| t.info.byte_len)
            .sum()
    }

    /// Sum of tensor payload bytes across all registered tensors (backbone + auxiliary).
    pub fn total_tensor_bytes(&self) -> u64 {
        self.tensors.values().map(|t| t.info.byte_len).sum()
    }
}

/// Result of discovering GGUF backbone shards and any unambiguous PLE/Engram shard.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DiscoveredGgufShards {
    /// Ordered backbone `.gguf` shard paths (`0..split_count` or `[single]`).
    pub backbone_shards: Vec<PathBuf>,
    /// Auto-discovered PLE-only `.gguf` shard if unambiguously unique in the shard
    /// directory or its immediate parent directory.
    pub ple_shard: Option<PathBuf>,
}

/// Probe whether `path` is a valid GGUF v3 file whose sole tensor is
/// `per_layer_token_embd.weight`.
pub fn is_ple_only_shard(path: impl AsRef<Path>) -> Result<bool, GgufError> {
    let file = GgufFile::open(path)?;
    Ok(file.is_ple_only())
}

/// Return whether a GGUF filename represents a multimodal vision projector
/// (matching either a leading `mmproj*` prefix or a delimiter-bounded `mmproj`
/// token such as `DeepSeek-V4.1-mmproj-BF16.gguf`).
pub fn is_mmproj_filename_hint(name: &str) -> bool {
    let lower = name.to_ascii_lowercase();
    lower.starts_with("mmproj")
        || lower
            .split(|c: char| !c.is_ascii_alphanumeric())
            .any(|tok| tok == "mmproj")
}

/// Return whether a GGUF filename looks like a DSpark / DFlash speculative drafter
/// sidecar (matching leading `dspark*` / `dflash*` prefixes or delimiter-bounded tokens).
pub fn is_dspark_filename_hint(name: &str) -> bool {
    let lower = name.to_ascii_lowercase();
    lower.starts_with("dspark")
        || lower.starts_with("dflash")
        || lower
            .split(|c: char| !c.is_ascii_alphanumeric())
            .any(|tok| tok == "dspark" || tok == "dflash")
}

/// Return whether a GGUF filename looks like a DFly speculative drafter sidecar
/// (matching a leading `dfly*` prefix or delimiter-bounded `dfly` token).
pub fn is_dfly_filename_hint(name: &str) -> bool {
    let lower = name.to_ascii_lowercase();
    lower.starts_with("dfly")
        || lower
            .split(|c: char| !c.is_ascii_alphanumeric())
            .any(|tok| tok == "dfly")
}

/// Discover all shards of a GGUF model (backbone split shards plus optional
/// parent-root PLE-only shard) starting from either a `.gguf` file or a directory.
pub fn discover_gguf_shards(path: impl AsRef<Path>) -> Result<DiscoveredGgufShards, GgufError> {
    discover_gguf_shards_with_auxiliary(path, &[])
}

/// Discover all shards of a GGUF model starting from either a `.gguf` file or a
/// directory, honoring explicit auxiliary shards (such as `--ple <ple.gguf>`).
pub fn discover_gguf_shards_with_auxiliary(
    path: impl AsRef<Path>,
    auxiliary_shards: &[PathBuf],
) -> Result<DiscoveredGgufShards, GgufError> {
    let input = path.as_ref();
    if input.is_dir() {
        let mut gguf_files = list_gguf_files(input)?;
        gguf_files.sort();

        let mut backbone_entrypoints = Vec::new();
        for candidate in &gguf_files {
            let parsed = match GgufFile::open(candidate) {
                Ok(parsed) => parsed,
                // An unreadable or truncated `mmproj` or `dspark`/`dflash` sidecar
                // must not block text-only backbone discovery.
                Err(err) => {
                    let is_sidecar_name = candidate
                        .file_name()
                        .and_then(|n| n.to_str())
                        .is_some_and(|n| {
                            is_mmproj_filename_hint(n)
                                || is_dspark_filename_hint(n)
                                || is_dfly_filename_hint(n)
                        });
                    if is_sidecar_name {
                        continue;
                    }
                    return Err(err);
                }
            };
            if parsed.is_ple_only() || parsed.is_mmproj() || parsed.is_speculator_draft() {
                continue;
            }
            if parsed.split_no()?.unwrap_or(0) > 0 {
                continue;
            }
            backbone_entrypoints.push(candidate.clone());
        }

        return match backbone_entrypoints.len() {
            0 => Err(GgufError::NoBackboneFound {
                dir: input.to_path_buf(),
            }),
            1 => discover_from_file(&backbone_entrypoints[0], auxiliary_shards),
            _ => Err(GgufError::AmbiguousBackbone {
                dir: input.to_path_buf(),
                candidates: backbone_entrypoints,
            }),
        };
    }

    discover_from_file(input, auxiliary_shards)
}

fn is_trailing_ple_satisfied(
    is_last_shard: bool,
    has_explicit_ple: bool,
    loaded_has_ple: bool,
    declared_tensors: Option<u64>,
    loaded_tensors: u64,
) -> bool {
    is_last_shard
        && has_explicit_ple
        && !loaded_has_ple
        && declared_tensors.is_some()
        && declared_tensors == loaded_tensors.checked_add(1)
}

fn discover_from_file(
    file_path: &Path,
    auxiliary_shards: &[PathBuf],
) -> Result<DiscoveredGgufShards, GgufError> {
    let first = GgufFile::open(file_path)?;
    let resolved_shards = resolve_split_paths_from_first(file_path, &first)?;

    let mut has_explicit_ple = false;
    for aux_path in auxiliary_shards {
        let aux = GgufFile::open(aux_path).map_err(|err| match err {
            GgufError::Io { message, .. } => GgufError::Io {
                path: Some(aux_path.to_path_buf()),
                message: format!("explicit auxiliary shard: {message}"),
            },
            other => other,
        })?;
        if aux.is_ple_only() {
            has_explicit_ple = true;
            break;
        }
    }

    let declared_tensors = first.split_tensors_count()?;
    let mut loaded_tensors = first.tensor_count() as u64;
    let mut loaded_has_ple = first.tensor(PLE_TENSOR_NAME).is_some();
    let mut has_split_ple = false;
    let mut backbone_shards = Vec::with_capacity(resolved_shards.len());
    backbone_shards.push(resolved_shards[0].clone());

    for (idx, shard_path) in resolved_shards.iter().enumerate().skip(1) {
        if !shard_path.is_file() {
            let is_last_shard = idx + 1 == resolved_shards.len();
            if is_trailing_ple_satisfied(
                is_last_shard,
                has_explicit_ple,
                loaded_has_ple,
                declared_tensors,
                loaded_tensors,
            ) {
                break;
            }
            return Err(GgufError::MissingShard {
                expected_index: idx,
                expected_count: resolved_shards.len(),
                path: shard_path.clone(),
            });
        }
        let shard = GgufFile::open(shard_path)?;
        loaded_tensors = loaded_tensors
            .checked_add(shard.tensor_count() as u64)
            .ok_or(GgufError::SizeOverflow {
                context: "backbone tensor count",
            })?;
        if shard.tensor(PLE_TENSOR_NAME).is_some() {
            loaded_has_ple = true;
        }
        if shard.is_ple_only() {
            has_split_ple = true;
        }
        backbone_shards.push(shard_path.clone());
    }

    let ple_shard = if has_explicit_ple || has_split_ple {
        None
    } else {
        discover_unambiguous_ple_shard(file_path, &backbone_shards)?
    };
    Ok(DiscoveredGgufShards {
        backbone_shards,
        ple_shard,
    })
}

fn discover_unambiguous_ple_shard(
    backbone_file: &Path,
    backbone_shards: &[PathBuf],
) -> Result<Option<PathBuf>, GgufError> {
    let excluded: HashSet<&Path> = backbone_shards.iter().map(PathBuf::as_path).collect();
    let Some(sibling_dir) = backbone_file.parent() else {
        return Ok(None);
    };

    let sibling_ples = find_ple_shards_in_dir(sibling_dir, &excluded)?;
    if sibling_ples.len() == 1 {
        return Ok(Some(sibling_ples[0].clone()));
    }
    if sibling_ples.len() > 1 {
        return Ok(None);
    }

    if let Some(parent_dir) = sibling_dir.parent() {
        let parent_ples = find_ple_shards_in_dir(parent_dir, &excluded)?;
        if parent_ples.len() == 1 {
            return Ok(Some(parent_ples[0].clone()));
        }
    }

    Ok(None)
}

fn find_ple_shards_in_dir(
    dir: &Path,
    excluded: &HashSet<&Path>,
) -> Result<Vec<PathBuf>, GgufError> {
    let mut found = Vec::new();
    for candidate in list_gguf_files(dir)? {
        if excluded.contains(candidate.as_path()) {
            continue;
        }
        if matches!(is_ple_only_shard(&candidate), Ok(true)) {
            found.push(candidate);
        }
    }
    found.sort();
    Ok(found)
}

fn list_gguf_files(dir: &Path) -> Result<Vec<PathBuf>, GgufError> {
    let entries = fs::read_dir(dir).map_err(|err| GgufError::Io {
        path: Some(dir.to_path_buf()),
        message: err.to_string(),
    })?;
    let mut files = Vec::new();
    for entry in entries {
        let entry = entry.map_err(|err| GgufError::Io {
            path: Some(dir.to_path_buf()),
            message: err.to_string(),
        })?;
        let p = entry.path();
        let is_gguf = p
            .extension()
            .and_then(|ext| ext.to_str())
            .is_some_and(|ext| ext.eq_ignore_ascii_case("gguf"));
        if is_gguf && p.is_file() {
            files.push(p);
        }
    }
    files.sort();
    Ok(files)
}

fn resolve_split_paths_from_first(
    first_path: &Path,
    first: &GgufFile,
) -> Result<Vec<PathBuf>, GgufError> {
    let split_count = first.split_count()?.unwrap_or(1);
    if split_count <= 1 {
        if let Some(no) = first.split_no()? {
            if no != 0 {
                return Err(GgufError::InvalidSplitIndex {
                    shard_position: 0,
                    expected: 0,
                    actual: Some(no),
                });
            }
        }
        return Ok(vec![first_path.to_path_buf()]);
    }

    let first_no = first.split_no()?;
    if first_no != Some(0) {
        return Err(GgufError::InvalidSplitIndex {
            shard_position: 0,
            expected: 0,
            actual: first_no,
        });
    }

    let expected_suffix = format!("-00001-of-{split_count:05}.gguf");
    let file_name = first_path
        .file_name()
        .and_then(|n| n.to_str())
        .ok_or_else(|| GgufError::InvalidSplitPath {
            path: first_path.to_path_buf(),
            expected_count: split_count,
        })?;
    let prefix =
        file_name
            .strip_suffix(&expected_suffix)
            .ok_or_else(|| GgufError::InvalidSplitPath {
                path: first_path.to_path_buf(),
                expected_count: split_count,
            })?;
    let parent = first_path.parent().unwrap_or_else(|| Path::new(""));

    let mut paths = Vec::with_capacity(usize::from(split_count));
    for idx in 0..split_count {
        let name = format!("{prefix}-{:05}-of-{split_count:05}.gguf", idx + 1);
        paths.push(parent.join(name));
    }
    Ok(paths)
}

fn read_optional_u16(
    metadata: &BTreeMap<String, GgufMetadataValue>,
    key: &str,
) -> Result<Option<u16>, GgufError> {
    match metadata.get(key) {
        None => Ok(None),
        Some(val) => {
            let v = val
                .as_u64_lossless()
                .ok_or_else(|| GgufError::InvalidMetadataType {
                    key: key.to_string(),
                    expected: GgufValueType::U16,
                    actual: val.value_type(),
                })?;
            let narrowed = u16::try_from(v).map_err(|_| GgufError::SizeOverflow {
                context: "split metadata u16",
            })?;
            Ok(Some(narrowed))
        }
    }
}

fn align_up_checked(value: u64, alignment: u64) -> Option<u64> {
    debug_assert!(alignment.is_power_of_two());
    let mask = alignment - 1;
    value.checked_add(mask).map(|v| v & !mask)
}

struct BoundedReader<R> {
    inner: R,
    pos: u64,
    total_len: u64,
    path: Option<PathBuf>,
}

impl<R: Read> BoundedReader<R> {
    fn new(inner: R, total_len: u64, path: Option<PathBuf>) -> Self {
        Self {
            inner,
            pos: 0,
            total_len,
            path,
        }
    }

    fn pos(&self) -> u64 {
        self.pos
    }

    fn remaining(&self) -> u64 {
        self.total_len.saturating_sub(self.pos)
    }

    fn ensure_available(&self, needed: u64, context: &'static str) -> Result<(), GgufError> {
        let avail = self.remaining();
        if needed > avail {
            return Err(GgufError::Truncated {
                context,
                needed,
                available: avail,
            });
        }
        Ok(())
    }

    fn read_exact_bytes(&mut self, dst: &mut [u8], context: &'static str) -> Result<(), GgufError> {
        let needed = dst.len() as u64;
        self.ensure_available(needed, context)?;
        let mut offset = 0usize;
        while offset < dst.len() {
            let n = self
                .inner
                .read(&mut dst[offset..])
                .map_err(|err| GgufError::Io {
                    path: self.path.clone(),
                    message: err.to_string(),
                })?;
            if n == 0 {
                return Err(GgufError::Truncated {
                    context,
                    needed: (dst.len() - offset) as u64,
                    available: 0,
                });
            }
            offset += n;
            self.pos += n as u64;
        }
        Ok(())
    }

    fn read_exact_array<const N: usize>(
        &mut self,
        context: &'static str,
    ) -> Result<[u8; N], GgufError> {
        let mut buf = [0u8; N];
        self.read_exact_bytes(&mut buf, context)?;
        Ok(buf)
    }

    fn read_u8(&mut self, context: &'static str) -> Result<u8, GgufError> {
        Ok(self.read_exact_array::<1>(context)?[0])
    }

    fn read_i8(&mut self, context: &'static str) -> Result<i8, GgufError> {
        Ok(self.read_u8(context)? as i8)
    }

    fn read_u16(&mut self, context: &'static str) -> Result<u16, GgufError> {
        Ok(u16::from_le_bytes(self.read_exact_array::<2>(context)?))
    }

    fn read_i16(&mut self, context: &'static str) -> Result<i16, GgufError> {
        Ok(i16::from_le_bytes(self.read_exact_array::<2>(context)?))
    }

    fn read_u32(&mut self, context: &'static str) -> Result<u32, GgufError> {
        Ok(u32::from_le_bytes(self.read_exact_array::<4>(context)?))
    }

    fn read_i32(&mut self, context: &'static str) -> Result<i32, GgufError> {
        Ok(i32::from_le_bytes(self.read_exact_array::<4>(context)?))
    }

    fn read_u64(&mut self, context: &'static str) -> Result<u64, GgufError> {
        Ok(u64::from_le_bytes(self.read_exact_array::<8>(context)?))
    }

    fn read_i64(&mut self, context: &'static str) -> Result<i64, GgufError> {
        Ok(i64::from_le_bytes(self.read_exact_array::<8>(context)?))
    }

    fn read_f32(&mut self, context: &'static str) -> Result<f32, GgufError> {
        Ok(f32::from_le_bytes(self.read_exact_array::<4>(context)?))
    }

    fn read_f64(&mut self, context: &'static str) -> Result<f64, GgufError> {
        Ok(f64::from_le_bytes(self.read_exact_array::<8>(context)?))
    }

    fn read_bool(&mut self, context: &'static str) -> Result<bool, GgufError> {
        match self.read_u8(context)? {
            0 => Ok(false),
            1 => Ok(true),
            other => Err(GgufError::InvalidBool(other)),
        }
    }

    fn read_string(&mut self, context: &'static str) -> Result<String, GgufError> {
        let len = self.read_u64(context)?;
        if len > GGUF_MAX_STRING_BYTES {
            return Err(GgufError::CountLimitExceeded {
                context,
                count: len,
                limit: GGUF_MAX_STRING_BYTES,
            });
        }
        self.ensure_available(len, context)?;
        let len_usize = usize::try_from(len).map_err(|_| GgufError::SizeOverflow { context })?;
        let mut buf = vec![0u8; len_usize];
        self.read_exact_bytes(&mut buf, context)?;
        String::from_utf8(buf).map_err(|_| GgufError::InvalidUtf8 { context })
    }

    fn read_value(
        &mut self,
        ty: GgufValueType,
        depth: usize,
    ) -> Result<GgufMetadataValue, GgufError> {
        Ok(match ty {
            GgufValueType::U8 => GgufMetadataValue::U8(self.read_u8("metadata u8")?),
            GgufValueType::I8 => GgufMetadataValue::I8(self.read_i8("metadata i8")?),
            GgufValueType::U16 => GgufMetadataValue::U16(self.read_u16("metadata u16")?),
            GgufValueType::I16 => GgufMetadataValue::I16(self.read_i16("metadata i16")?),
            GgufValueType::U32 => GgufMetadataValue::U32(self.read_u32("metadata u32")?),
            GgufValueType::I32 => GgufMetadataValue::I32(self.read_i32("metadata i32")?),
            GgufValueType::F32 => GgufMetadataValue::F32(self.read_f32("metadata f32")?),
            GgufValueType::Bool => GgufMetadataValue::Bool(self.read_bool("metadata bool")?),
            GgufValueType::String => {
                GgufMetadataValue::String(self.read_string("metadata string")?)
            }
            GgufValueType::U64 => GgufMetadataValue::U64(self.read_u64("metadata u64")?),
            GgufValueType::I64 => GgufMetadataValue::I64(self.read_i64("metadata i64")?),
            GgufValueType::F64 => GgufMetadataValue::F64(self.read_f64("metadata f64")?),
            GgufValueType::Array => GgufMetadataValue::Array(self.read_array(depth)?),
        })
    }

    fn read_array(&mut self, depth: usize) -> Result<GgufMetadataArray, GgufError> {
        if depth >= GGUF_MAX_ARRAY_DEPTH {
            return Err(GgufError::CountLimitExceeded {
                context: "metadata array nesting depth",
                count: depth as u64,
                limit: GGUF_MAX_ARRAY_DEPTH as u64,
            });
        }
        let raw_elem_type = self.read_u32("metadata array element type")?;
        let elem_type = GgufValueType::from_u32(raw_elem_type)?;
        let count_u64 = self.read_u64("metadata array length")?;
        if count_u64 > GGUF_MAX_ARRAY_ELEMENTS {
            return Err(GgufError::CountLimitExceeded {
                context: "metadata array length",
                count: count_u64,
                limit: GGUF_MAX_ARRAY_ELEMENTS,
            });
        }
        let min_elem_bytes: u64 = match elem_type {
            GgufValueType::U8 | GgufValueType::I8 | GgufValueType::Bool => 1,
            GgufValueType::U16 | GgufValueType::I16 => 2,
            GgufValueType::U32 | GgufValueType::I32 | GgufValueType::F32 => 4,
            GgufValueType::U64
            | GgufValueType::I64
            | GgufValueType::F64
            | GgufValueType::String => 8,
            GgufValueType::Array => 12,
        };
        let min_bytes = count_u64
            .checked_mul(min_elem_bytes)
            .ok_or(GgufError::SizeOverflow {
                context: "metadata array byte size",
            })?;
        self.ensure_available(min_bytes, "metadata array payload")?;
        let count = usize::try_from(count_u64).map_err(|_| GgufError::SizeOverflow {
            context: "metadata array length",
        })?;

        Ok(match elem_type {
            GgufValueType::U8 => {
                let mut v = vec![0u8; count];
                self.read_exact_bytes(&mut v, "metadata u8 array")?;
                GgufMetadataArray::U8(v)
            }
            GgufValueType::I8 => {
                let mut v = Vec::with_capacity(count);
                for _ in 0..count {
                    v.push(self.read_i8("metadata i8 array")?);
                }
                GgufMetadataArray::I8(v)
            }
            GgufValueType::U16 => {
                let mut v = Vec::with_capacity(count);
                for _ in 0..count {
                    v.push(self.read_u16("metadata u16 array")?);
                }
                GgufMetadataArray::U16(v)
            }
            GgufValueType::I16 => {
                let mut v = Vec::with_capacity(count);
                for _ in 0..count {
                    v.push(self.read_i16("metadata i16 array")?);
                }
                GgufMetadataArray::I16(v)
            }
            GgufValueType::U32 => {
                let mut v = Vec::with_capacity(count);
                for _ in 0..count {
                    v.push(self.read_u32("metadata u32 array")?);
                }
                GgufMetadataArray::U32(v)
            }
            GgufValueType::I32 => {
                let mut v = Vec::with_capacity(count);
                for _ in 0..count {
                    v.push(self.read_i32("metadata i32 array")?);
                }
                GgufMetadataArray::I32(v)
            }
            GgufValueType::F32 => {
                let mut v = Vec::with_capacity(count);
                for _ in 0..count {
                    v.push(self.read_f32("metadata f32 array")?);
                }
                GgufMetadataArray::F32(v)
            }
            GgufValueType::Bool => {
                let mut v = Vec::with_capacity(count);
                for _ in 0..count {
                    v.push(self.read_bool("metadata bool array")?);
                }
                GgufMetadataArray::Bool(v)
            }
            GgufValueType::String => {
                let mut v = Vec::with_capacity(count);
                for _ in 0..count {
                    v.push(self.read_string("metadata string array")?);
                }
                GgufMetadataArray::String(v)
            }
            GgufValueType::U64 => {
                let mut v = Vec::with_capacity(count);
                for _ in 0..count {
                    v.push(self.read_u64("metadata u64 array")?);
                }
                GgufMetadataArray::U64(v)
            }
            GgufValueType::I64 => {
                let mut v = Vec::with_capacity(count);
                for _ in 0..count {
                    v.push(self.read_i64("metadata i64 array")?);
                }
                GgufMetadataArray::I64(v)
            }
            GgufValueType::F64 => {
                let mut v = Vec::with_capacity(count);
                for _ in 0..count {
                    v.push(self.read_f64("metadata f64 array")?);
                }
                GgufMetadataArray::F64(v)
            }
            GgufValueType::Array => {
                let mut v = Vec::with_capacity(count);
                for _ in 0..count {
                    v.push(self.read_array(depth + 1)?);
                }
                GgufMetadataArray::Array(v)
            }
        })
    }
}

/// Supported 2D matrix weight precision for `mmproj` GGUF vision projectors.
///
/// Ordered from lowest to highest preference (`Q8_0 < Bf16`) so auto-discovery
/// selects `Bf16` over `Q8_0` when both are compatible.
#[allow(non_camel_case_types)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum MmprojPrecision {
    Q8_0,
    Bf16,
}

impl MmprojPrecision {
    /// Canonical lowercase precision name (`"q8_0"` or `"bf16"`).
    pub const fn name(self) -> &'static str {
        match self {
            Self::Q8_0 => "q8_0",
            Self::Bf16 => "bf16",
        }
    }

    /// Corresponding [`GgmlType`] for this precision.
    pub const fn ggml_type(self) -> GgmlType {
        match self {
            Self::Q8_0 => GgmlType::Q8_0,
            Self::Bf16 => GgmlType::Bf16,
        }
    }
}

impl fmt::Display for MmprojPrecision {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}

/// Vision projector metadata parsed from an `mmproj` GGUF v3 header and tensor
/// descriptor table without reading tensor payload bytes.
#[derive(Debug, Clone, PartialEq)]
pub struct MmprojHeaderMetadata {
    /// `general.architecture` (for example `"clip"`).
    pub general_architecture: String,
    /// `general.type` (always `"mmproj"`).
    pub general_type: String,
    /// `clip.projector_type` (or fallback `clip.vision.projector_type`, for
    /// example `"deepseek41v"`, `"qwen3vl_merger"`, `"hy_v4_flash"`, `"pixtral"`,
    /// or `"muse-glimmer-1.5"`).
    pub projector_type: String,
    /// `clip.has_vision_encoder` (always `true`).
    pub has_vision_encoder: bool,
    /// `clip.vision.embedding_length` (for example `1024`).
    pub embedding_length: usize,
    /// `clip.vision.block_count` (for example `32`).
    pub block_count: usize,
    /// `clip.vision.attention.head_count` (for example `16`).
    pub head_count: usize,
    /// `clip.vision.feed_forward_length` (for example `2816`).
    pub feed_forward_length: usize,
    /// `clip.vision.patch_size` (for example `14`).
    pub patch_size: usize,
    /// `clip.vision.image_size` (for example `672`).
    pub image_size: usize,
    /// Optional `clip.vision.image_min_pixels` (`None` when absent from GGUF metadata).
    pub image_min_pixels: Option<u32>,
    /// `clip.vision.image_mean` RGB normalization means.
    pub image_mean: [f32; 3],
    /// `clip.vision.image_std` RGB normalization standard deviations (finite, `> 0`).
    pub image_std: [f32; 3],
    /// `clip.vision.attention.layer_norm_epsilon` (finite, `> 0`).
    pub layer_norm_epsilon: f32,
    /// Resolved spatial merge / projector scale factor (`clip.vision.projector.scale_factor`
    /// with fallback to `clip.vision.spatial_merge_size`).
    pub projector_scale_factor: usize,
    /// Explicit `clip.vision.spatial_merge_size` when declared in GGUF metadata.
    pub spatial_merge_size: Option<usize>,
    /// `clip.vision.projection_dim` (for example `5120`).
    pub projection_dim: usize,
    /// `clip.use_silu` (defaults to `false` when absent).
    pub use_silu: bool,
    /// Inferred precision across 2D `.weight` matrix tensors.
    pub precision: MmprojPrecision,
    /// File length in bytes.
    pub file_size_bytes: u64,
    /// Total tensor count declared in the GGUF header.
    pub tensor_count: usize,
}

impl MmprojHeaderMetadata {
    /// Effective minimum pixel area threshold, falling back to
    /// `image_size * image_size` when `clip.vision.image_min_pixels` is absent.
    pub fn effective_image_min_pixels(&self) -> usize {
        self.image_min_pixels.map_or_else(
            || self.image_size.saturating_mul(self.image_size),
            |v| v as usize,
        )
    }
}

/// Result of header-verified `mmproj` candidate discovery.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum MmprojDiscovery {
    /// Vision disabled explicitly or no compatible `mmproj` found.
    Disabled,
    /// Compatible `mmproj` GGUF file selected after header inspection.
    Selected {
        /// Path to the selected `mmproj` GGUF file.
        path: PathBuf,
        /// Inferred 2D matrix precision of the selected file.
        precision: MmprojPrecision,
        /// Number of compatible candidates considered before tie-breaking.
        auto_selected_from: usize,
    },
}

/// Parse and validate `mmproj` vision projector metadata from a GGUF v3 header
/// without reading tensor payload bytes.
pub fn inspect_mmproj_gguf(path: impl AsRef<Path>) -> Result<MmprojHeaderMetadata, GgufError> {
    let path = path.as_ref();
    if !path.is_file() {
        return Err(GgufError::Io {
            path: Some(path.to_path_buf()),
            message: "mmproj path does not exist or is not a regular file".to_string(),
        });
    }

    let file = GgufFile::open(path)?;

    let general_architecture = req_mmproj_str(&file, GENERAL_ARCHITECTURE_KEY)?.to_string();
    let general_type = req_mmproj_str(&file, GENERAL_TYPE_KEY)?.to_string();
    if general_type != GENERAL_TYPE_MMPROJ {
        return Err(GgufError::InvalidMetadataValue {
            key: GENERAL_TYPE_KEY.to_string(),
            reason: format!("expected '{GENERAL_TYPE_MMPROJ}', got '{general_type}'"),
        });
    }

    let projector_type = match (
        file.metadata(CLIP_PROJECTOR_TYPE_KEY),
        file.metadata(CLIP_VISION_PROJECTOR_TYPE_KEY),
    ) {
        (Some(_), Some(_)) => {
            let primary = req_mmproj_str(&file, CLIP_PROJECTOR_TYPE_KEY)?;
            let vision = req_mmproj_str(&file, CLIP_VISION_PROJECTOR_TYPE_KEY)?;
            if primary != vision {
                return Err(GgufError::InvalidMetadataValue {
                    key: CLIP_VISION_PROJECTOR_TYPE_KEY.to_string(),
                    reason: format!(
                        "conflicts with {CLIP_PROJECTOR_TYPE_KEY} ('{primary}' vs '{vision}')"
                    ),
                });
            }
            primary.to_string()
        }
        (Some(_), None) => req_mmproj_str(&file, CLIP_PROJECTOR_TYPE_KEY)?.to_string(),
        (None, Some(_)) => req_mmproj_str(&file, CLIP_VISION_PROJECTOR_TYPE_KEY)?.to_string(),
        (None, None) => {
            return Err(GgufError::MissingMetadataKey(
                CLIP_PROJECTOR_TYPE_KEY.to_string(),
            ));
        }
    };
    let has_vision_encoder = req_mmproj_bool(&file, CLIP_HAS_VISION_ENCODER_KEY)?;
    if !has_vision_encoder {
        return Err(GgufError::InvalidMetadataValue {
            key: CLIP_HAS_VISION_ENCODER_KEY.to_string(),
            reason: "mmproj must enable a vision encoder".to_string(),
        });
    }

    let embedding_length = req_mmproj_positive_usize(&file, CLIP_VISION_EMBEDDING_LENGTH_KEY)?;
    let block_count = req_mmproj_positive_usize(&file, CLIP_VISION_BLOCK_COUNT_KEY)?;
    let head_count = req_mmproj_positive_usize(&file, CLIP_VISION_HEAD_COUNT_KEY)?;
    if !embedding_length.is_multiple_of(head_count) {
        return Err(GgufError::InvalidMetadataValue {
            key: CLIP_VISION_HEAD_COUNT_KEY.to_string(),
            reason: format!(
                "embedding_length ({embedding_length}) is not divisible by head_count ({head_count})"
            ),
        });
    }
    let feed_forward_length =
        req_mmproj_positive_usize(&file, CLIP_VISION_FEED_FORWARD_LENGTH_KEY)?;
    let patch_size = req_mmproj_positive_usize(&file, CLIP_VISION_PATCH_SIZE_KEY)?;
    let image_size = req_mmproj_positive_usize(&file, CLIP_VISION_IMAGE_SIZE_KEY)?;
    let image_min_pixels = opt_mmproj_u32(&file, CLIP_VISION_IMAGE_MIN_PIXELS_KEY)?;
    let image_mean = req_mmproj_rgb_f32(&file, CLIP_VISION_IMAGE_MEAN_KEY, false)?;
    let image_std = req_mmproj_rgb_f32(&file, CLIP_VISION_IMAGE_STD_KEY, true)?;
    let layer_norm_epsilon = req_mmproj_positive_f32(&file, CLIP_VISION_LAYER_NORM_EPSILON_KEY)?;
    let spatial_merge_size = if file.metadata(CLIP_VISION_SPATIAL_MERGE_SIZE_KEY).is_some() {
        Some(req_mmproj_positive_usize(
            &file,
            CLIP_VISION_SPATIAL_MERGE_SIZE_KEY,
        )?)
    } else {
        None
    };
    let projector_scale_factor = if file
        .metadata(CLIP_VISION_PROJECTOR_SCALE_FACTOR_KEY)
        .is_some()
    {
        req_mmproj_positive_usize(&file, CLIP_VISION_PROJECTOR_SCALE_FACTOR_KEY)?
    } else if let Some(merge) = spatial_merge_size {
        merge
    } else {
        return Err(GgufError::MissingMetadataKey(
            CLIP_VISION_PROJECTOR_SCALE_FACTOR_KEY.to_string(),
        ));
    };
    let projection_dim = req_mmproj_positive_usize(&file, CLIP_VISION_PROJECTION_DIM_KEY)?;
    let use_silu = opt_mmproj_bool(&file, CLIP_USE_SILU_KEY, false)?;

    let q8_block_elems = GgmlType::Q8_0.block_elements() as u64;
    let mut matrix_count = 0usize;
    let mut has_q8_0 = false;
    let mut has_q8_0_non_merger_matrix = false;
    let mut first_unaligned_f16_matrix: Option<String> = None;
    for tensor in &file.tensors {
        if tensor.dims.len() == 2 && tensor.name.ends_with(".weight") {
            if is_mmproj_non_matrix_2d_tensor(&tensor.name) {
                match tensor.ggml_type {
                    GgmlType::F32 | GgmlType::F16 | GgmlType::Bf16 => {}
                    other => {
                        return Err(GgufError::UnsupportedKernelType {
                            tensor: tensor.name.clone(),
                            ggml_type: other,
                        });
                    }
                }
                continue;
            }
            if is_mmproj_f32_capable_merger_tensor(&tensor.name) {
                matrix_count += 1;
                match tensor.ggml_type {
                    GgmlType::F32 | GgmlType::F16 | GgmlType::Bf16 => {}
                    GgmlType::Q8_0 => {
                        has_q8_0 = true;
                    }
                    other => {
                        return Err(GgufError::UnsupportedKernelType {
                            tensor: tensor.name.clone(),
                            ggml_type: other,
                        });
                    }
                }
                continue;
            }
            matrix_count += 1;
            match tensor.ggml_type {
                GgmlType::Bf16 => {}
                GgmlType::Q8_0 => {
                    has_q8_0 = true;
                    has_q8_0_non_merger_matrix = true;
                }
                GgmlType::F16 if !tensor.dims[0].is_multiple_of(q8_block_elems) => {
                    // `llama-quantize` leaves 2D weights whose inner width `ne[0]`
                    // is not divisible by `Q8_0`'s 32-element block size (e.g.
                    // `4304 % 32 == 16`) as `F16` inside `Q8_0` mmproj checkpoints.
                    if first_unaligned_f16_matrix.is_none() {
                        first_unaligned_f16_matrix = Some(tensor.name.clone());
                    }
                }
                other => {
                    return Err(GgufError::UnsupportedKernelType {
                        tensor: tensor.name.clone(),
                        ggml_type: other,
                    });
                }
            }
        }
    }
    if !has_q8_0_non_merger_matrix {
        if let Some(tensor) = first_unaligned_f16_matrix {
            return Err(GgufError::UnsupportedKernelType {
                tensor,
                ggml_type: GgmlType::F16,
            });
        }
    }
    if matrix_count == 0 {
        return Err(GgufError::MissingMmprojMatrixTensors {
            path: path.to_path_buf(),
        });
    }
    let precision = if has_q8_0 {
        MmprojPrecision::Q8_0
    } else {
        MmprojPrecision::Bf16
    };

    Ok(MmprojHeaderMetadata {
        general_architecture,
        general_type,
        projector_type,
        has_vision_encoder,
        embedding_length,
        block_count,
        head_count,
        feed_forward_length,
        patch_size,
        image_size,
        image_min_pixels,
        image_mean,
        image_std,
        layer_norm_epsilon,
        projector_scale_factor,
        spatial_merge_size,
        projection_dim,
        use_silu,
        precision,
        file_size_bytes: file.file_len,
        tensor_count: file.tensor_count(),
    })
}

/// Discover the best header-verified compatible `mmproj*.gguf` file adjacent to
/// `backbone_path` (its directory and immediate parent directory).
pub fn discover_compatible_mmproj(
    backbone_path: impl AsRef<Path>,
    expected_projector_type: &str,
    expected_projection_dim: usize,
) -> Result<MmprojDiscovery, GgufError> {
    let backbone_path = backbone_path.as_ref();
    let base_dir = if backbone_path.is_dir() {
        backbone_path.to_path_buf()
    } else {
        match backbone_path.parent() {
            Some(parent) if !parent.as_os_str().is_empty() => parent.to_path_buf(),
            _ => PathBuf::from("."),
        }
    };

    let mut search_dirs = Vec::with_capacity(2);
    let mut seen_dirs = HashSet::with_capacity(2);
    let mut push_dir = |dir: PathBuf| {
        let key = fs::canonicalize(&dir).unwrap_or_else(|_| dir.clone());
        if seen_dirs.insert(key) {
            search_dirs.push(dir);
        }
    };
    push_dir(base_dir.clone());
    let parent_dir = base_dir
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .map(Path::to_path_buf)
        .or_else(|| {
            fs::canonicalize(&base_dir)
                .ok()
                .and_then(|abs| abs.parent().map(Path::to_path_buf))
        });
    if let Some(parent) = parent_dir {
        push_dir(parent);
    }

    let mut seen_candidates = HashSet::new();
    let mut compatible: Vec<(PathBuf, MmprojHeaderMetadata)> = Vec::new();

    for (dir_idx, dir) in search_dirs.iter().enumerate() {
        let entries = match fs::read_dir(dir) {
            Ok(entries) => entries,
            Err(err) if dir_idx == 0 => {
                return Err(GgufError::Io {
                    path: Some(dir.clone()),
                    message: err.to_string(),
                });
            }
            Err(_) => continue,
        };

        let mut dir_candidates = Vec::new();
        for entry in entries {
            let Ok(entry) = entry else {
                continue;
            };
            let entry_path = entry.path();
            let Some(file_name) = entry_path.file_name().and_then(|n| n.to_str()) else {
                continue;
            };
            let lower = file_name.to_ascii_lowercase();
            if !is_mmproj_filename_hint(&lower) || !lower.ends_with(".gguf") {
                continue;
            }
            // Follow symlinks (for Hugging Face Hub `snapshots/<rev>/` layouts)
            // while rejecting directories and dangling links.
            if !entry_path.is_file() {
                continue;
            }
            dir_candidates.push(entry_path);
        }
        dir_candidates.sort();

        for candidate in dir_candidates {
            let dedup_key = fs::canonicalize(&candidate).unwrap_or_else(|_| candidate.clone());
            if !seen_candidates.insert(dedup_key) {
                continue;
            }
            let Ok(meta) = inspect_mmproj_gguf(&candidate) else {
                continue;
            };
            if meta.projector_type != expected_projector_type {
                continue;
            }
            if meta.projection_dim != expected_projection_dim {
                continue;
            }
            compatible.push((candidate, meta));
        }
    }

    if compatible.is_empty() {
        return Ok(MmprojDiscovery::Disabled);
    }

    compatible.sort_by(|(path_a, meta_a), (path_b, meta_b)| {
        meta_b
            .precision
            .cmp(&meta_a.precision)
            .then_with(|| meta_b.file_size_bytes.cmp(&meta_a.file_size_bytes))
            .then_with(|| path_a.cmp(path_b))
    });

    let auto_selected_from = compatible.len();
    let Some((path, meta)) = compatible.into_iter().next() else {
        return Ok(MmprojDiscovery::Disabled);
    };

    Ok(MmprojDiscovery::Selected {
        path,
        precision: meta.precision,
        auto_selected_from,
    })
}

/// Header-validated metadata for a DSpark (`general.architecture = "dflash"`) GGUF
/// speculative drafter parsed without loading tensor payload bytes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DsparkHeaderMetadata {
    /// `general.architecture` (always `"dflash"`).
    pub general_architecture: String,
    /// `dflash.embedding_length` (must match backbone `hidden_size`).
    pub embedding_length: usize,
    /// `dflash.block_count` (canonical `3`).
    pub block_count: usize,
    /// `dflash.block_size` (canonical `5`).
    pub block_size: usize,
    /// `dflash.target_layers` tapped on the backbone (canonical `[37, 38, 39]`).
    pub target_layers: Vec<usize>,
    /// `dflash.hyper_connection.single_pass` (always `true` for v1.1).
    pub single_pass: bool,
    /// `dflash.expert_gating_func` (always `4` = `SqrtSoftplus` for v1.1).
    pub expert_gating_func: u32,
    /// File length in bytes.
    pub file_size_bytes: u64,
    /// Total tensor count declared in the GGUF header.
    pub tensor_count: usize,
}

/// Result of two-tier header-verified DSpark GGUF discovery.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DsparkDiscovery {
    /// No compatible DSpark GGUF drafter found.
    None,
    /// Unambiguous compatible DSpark GGUF drafter selected after header validation.
    Selected {
        path: PathBuf,
        meta: DsparkHeaderMetadata,
    },
    /// Multiple distinct compatible DSpark GGUF candidates found in the selected tier;
    /// callers fail open and advise passing an explicit `--speculative <path.gguf>`.
    Ambiguous {
        dir: PathBuf,
        candidates: Vec<PathBuf>,
    },
}

/// Parse and validate a DSpark (`general.architecture = "dflash"`) GGUF v3 header
/// and tensor descriptor table without loading tensor payload bytes.
pub fn inspect_dspark_gguf(path: impl AsRef<Path>) -> Result<DsparkHeaderMetadata, GgufError> {
    let path = path.as_ref();
    if !path.is_file() {
        return Err(GgufError::Io {
            path: Some(path.to_path_buf()),
            message: "dspark path does not exist or is not a regular file".to_string(),
        });
    }

    let file = GgufFile::open(path)?;
    let general_architecture = req_mmproj_str(&file, GENERAL_ARCHITECTURE_KEY)?.to_string();
    if general_architecture != GENERAL_ARCHITECTURE_DFLASH {
        return Err(GgufError::InvalidMetadataValue {
            key: GENERAL_ARCHITECTURE_KEY.to_string(),
            reason: format!(
                "expected '{GENERAL_ARCHITECTURE_DFLASH}', got '{general_architecture}'"
            ),
        });
    }

    let single_pass = req_mmproj_bool(&file, DFLASH_HC_SINGLE_PASS_KEY)?;
    if !single_pass {
        return Err(GgufError::InvalidMetadataValue {
            key: DFLASH_HC_SINGLE_PASS_KEY.to_string(),
            reason: "DSpark v1.1 requires dflash.hyper_connection.single_pass == true".to_string(),
        });
    }

    let embedding_length = req_mmproj_positive_usize(&file, DFLASH_EMBEDDING_LENGTH_KEY)?;
    let block_count = req_mmproj_positive_usize(&file, DFLASH_BLOCK_COUNT_KEY)?;
    let block_size = req_mmproj_positive_usize(&file, DFLASH_BLOCK_SIZE_KEY)?;
    if block_size > MAX_DSPARK_BLOCK_SIZE {
        return Err(GgufError::InvalidMetadataValue {
            key: DFLASH_BLOCK_SIZE_KEY.to_string(),
            reason: format!("DSpark block_size {block_size} exceeds limit {MAX_DSPARK_BLOCK_SIZE}"),
        });
    }

    let target_layers = req_non_negative_usize_array(&file, DFLASH_TARGET_LAYERS_KEY)?;
    if target_layers.is_empty() {
        return Err(GgufError::InvalidMetadataValue {
            key: DFLASH_TARGET_LAYERS_KEY.to_string(),
            reason: "target_layers must not be empty".to_string(),
        });
    }
    let mut seen_layers = HashSet::with_capacity(target_layers.len());
    for &layer in &target_layers {
        if !seen_layers.insert(layer) {
            return Err(GgufError::InvalidMetadataValue {
                key: DFLASH_TARGET_LAYERS_KEY.to_string(),
                reason: format!("target_layers contains duplicate layer index {layer}"),
            });
        }
    }

    for key in [
        DFLASH_ATTENTION_COMPRESS_RATIOS_KEY,
        DFLASH_LEGACY_COMPRESS_RATIOS_KEY,
    ] {
        if let Some(val) = file.metadata(key) {
            let ratios = parse_non_negative_usize_array(val, key)?;
            if ratios.iter().any(|&r| r != 0) {
                return Err(GgufError::InvalidMetadataValue {
                    key: key.to_string(),
                    reason: format!(
                        "DSpark v1.1 requires all compress_ratios == 0, got {ratios:?}"
                    ),
                });
            }
        }
    }

    let gating_raw = req_mmproj_positive_usize(&file, DFLASH_EXPERT_GATING_FUNC_KEY)?;
    let expert_gating_func =
        u32::try_from(gating_raw).map_err(|_| GgufError::InvalidMetadataValue {
            key: DFLASH_EXPERT_GATING_FUNC_KEY.to_string(),
            reason: format!("expert_gating_func {gating_raw} exceeds u32"),
        })?;
    if expert_gating_func != DFLASH_EXPERT_GATING_SQRTSOFTPLUS {
        return Err(GgufError::InvalidMetadataValue {
            key: DFLASH_EXPERT_GATING_FUNC_KEY.to_string(),
            reason: format!(
                "DSpark v1.1 requires expert_gating_func == {DFLASH_EXPERT_GATING_SQRTSOFTPLUS} (SqrtSoftplus), got {expert_gating_func}"
            ),
        });
    }

    for tensor in &file.tensors {
        match tensor.ggml_type {
            GgmlType::Mxfp4 | GgmlType::Bf16 | GgmlType::F32 => {}
            other => {
                return Err(GgufError::UnsupportedKernelType {
                    tensor: tensor.name.clone(),
                    ggml_type: other,
                });
            }
        }
    }

    Ok(DsparkHeaderMetadata {
        general_architecture,
        embedding_length,
        block_count,
        block_size,
        target_layers,
        single_pass,
        expert_gating_func,
        file_size_bytes: file.file_len,
        tensor_count: file.tensor_count(),
    })
}

/// Two-tier header-verified discovery for a compatible DSpark GGUF drafter:
/// 1. Scan the backbone directory first.
/// 2. Scan the immediate parent directory **only** if the backbone directory
///    contains zero compatible candidates.
///
/// Within the chosen tier, if multiple distinct compatible candidates exist
/// (after symlink canonicalization), return [`DsparkDiscovery::Ambiguous`]
/// rather than guessing.
pub fn discover_compatible_dspark(
    backbone_path: impl AsRef<Path>,
    expected_hidden_size: usize,
    backbone_num_layers: usize,
) -> Result<DsparkDiscovery, GgufError> {
    let backbone_path = backbone_path.as_ref();
    let base_dir = if backbone_path.is_dir() {
        backbone_path.to_path_buf()
    } else {
        match backbone_path.parent() {
            Some(parent) if !parent.as_os_str().is_empty() => parent.to_path_buf(),
            _ => PathBuf::from("."),
        }
    };

    let mut tiers = Vec::with_capacity(2);
    let mut seen_dirs = HashSet::with_capacity(2);
    let mut push_dir = |dir: PathBuf| {
        let key = fs::canonicalize(&dir).unwrap_or_else(|_| dir.clone());
        if seen_dirs.insert(key) {
            tiers.push(dir);
        }
    };
    push_dir(base_dir.clone());
    let parent_dir = base_dir
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .map(Path::to_path_buf)
        .or_else(|| {
            fs::canonicalize(&base_dir)
                .ok()
                .and_then(|abs| abs.parent().map(Path::to_path_buf))
        });
    if let Some(parent) = parent_dir {
        push_dir(parent);
    }

    for (tier_idx, dir) in tiers.into_iter().enumerate() {
        let entries = match fs::read_dir(&dir) {
            Ok(entries) => entries,
            Err(err) if tier_idx == 0 => {
                return Err(GgufError::Io {
                    path: Some(dir),
                    message: err.to_string(),
                });
            }
            Err(_) => continue,
        };

        let mut gguf_paths = Vec::new();
        for entry in entries {
            let Ok(entry) = entry else {
                continue;
            };
            let entry_path = entry.path();
            let Some(file_name) = entry_path.file_name().and_then(|n| n.to_str()) else {
                continue;
            };
            let lower = file_name.to_ascii_lowercase();
            if !lower.ends_with(".gguf") || is_mmproj_filename_hint(&lower) {
                continue;
            }
            if !entry_path.is_file() {
                continue;
            }
            gguf_paths.push(entry_path);
        }
        gguf_paths.sort();

        let mut seen_blobs = HashSet::new();
        let mut compatible: Vec<(PathBuf, DsparkHeaderMetadata)> = Vec::new();
        for candidate in gguf_paths {
            let dedup_key = fs::canonicalize(&candidate).unwrap_or_else(|_| candidate.clone());
            if !seen_blobs.insert(dedup_key) {
                continue;
            }
            let Ok(meta) = inspect_dspark_gguf(&candidate) else {
                continue;
            };
            if meta.embedding_length != expected_hidden_size {
                continue;
            }
            if meta.target_layers.iter().any(|&l| l >= backbone_num_layers) {
                continue;
            }
            compatible.push((candidate, meta));
        }

        match compatible.len() {
            0 => continue,
            1 => {
                let (path, meta) = compatible.into_iter().next().expect("checked len == 1");
                return Ok(DsparkDiscovery::Selected { path, meta });
            }
            _ => {
                let candidates = compatible.into_iter().map(|(p, _)| p).collect();
                return Ok(DsparkDiscovery::Ambiguous { dir, candidates });
            }
        }
    }

    Ok(DsparkDiscovery::None)
}

/// Header-validated metadata for a `DFly` (`general.architecture = "hy_v4_next_dfly"`)
/// GGUF speculative drafter parsed without loading tensor payload bytes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DflyHeaderMetadata {
    /// `general.architecture` (always `"hy_v4_next_dfly"`).
    pub general_architecture: String,
    /// `hy_v4_next_dfly.schema_version` (positive integer, canonical `2`).
    pub schema_version: u32,
    /// `hy_v4_next_dfly.embedding_length` (must match backbone `hidden_size`).
    pub embedding_length: usize,
    /// `hy_v4_next_dfly.block_count` (canonical `5`).
    pub block_count: usize,
    /// `hy_v4_next_dfly.block_size` (canonical `8`, `<= 16`).
    pub block_size: usize,
    /// `hy_v4_next_dfly.target_kv_layers` tapped on the backbone.
    pub target_kv_layers: Vec<usize>,
    /// `hy_v4_next_dfly.target_index_layers` tapped on the backbone (empty when absent).
    pub target_index_layers: Vec<usize>,
    /// `hy_v4_next_dfly.mtp_fusion` (for example `"fuse012"`).
    pub mtp_fusion: String,
    /// `hy_v4_next_dfly.logit_correction_rank` (canonical `128`, `0` when absent).
    pub logit_correction_rank: usize,
    /// `hy_v4_next_dfly.has_confidence_head` (`false` when absent).
    pub has_confidence_head: bool,
    /// Inferred 2D matrix weight type (`GgmlType::Bf16` or `GgmlType::Q8_0`).
    pub weight_type: GgmlType,
    /// File length in bytes.
    pub file_size_bytes: u64,
    /// Total tensor count declared in the GGUF header.
    pub tensor_count: usize,
}

/// Parse and validate a `DFly` (`general.architecture = "hy_v4_next_dfly"`) GGUF v3
/// header and tensor descriptor table without loading tensor payload bytes.
pub fn inspect_dfly_gguf(path: impl AsRef<Path>) -> Result<DflyHeaderMetadata, GgufError> {
    let path = path.as_ref();
    if !path.is_file() {
        return Err(GgufError::Io {
            path: Some(path.to_path_buf()),
            message: "dfly path does not exist or is not a regular file".to_string(),
        });
    }

    let file = GgufFile::open(path)?;
    let general_architecture = req_mmproj_str(&file, GENERAL_ARCHITECTURE_KEY)?.to_string();
    if general_architecture != GENERAL_ARCHITECTURE_DFLY {
        return Err(GgufError::InvalidMetadataValue {
            key: GENERAL_ARCHITECTURE_KEY.to_string(),
            reason: format!("expected '{GENERAL_ARCHITECTURE_DFLY}', got '{general_architecture}'"),
        });
    }

    let schema_raw = req_mmproj_positive_usize(&file, DFLY_SCHEMA_VERSION_KEY)?;
    let schema_version =
        u32::try_from(schema_raw).map_err(|_| GgufError::InvalidMetadataValue {
            key: DFLY_SCHEMA_VERSION_KEY.to_string(),
            reason: format!("schema_version {schema_raw} exceeds u32"),
        })?;

    let embedding_length = req_mmproj_positive_usize(&file, DFLY_EMBEDDING_LENGTH_KEY)?;
    let block_count = req_mmproj_positive_usize(&file, DFLY_BLOCK_COUNT_KEY)?;
    let block_size = req_mmproj_positive_usize(&file, DFLY_BLOCK_SIZE_KEY)?;
    if block_size > MAX_DFLY_BLOCK_SIZE {
        return Err(GgufError::InvalidMetadataValue {
            key: DFLY_BLOCK_SIZE_KEY.to_string(),
            reason: format!("DFly block_size {block_size} exceeds limit {MAX_DFLY_BLOCK_SIZE}"),
        });
    }

    let target_kv_layers = req_non_negative_usize_array(&file, DFLY_TARGET_KV_LAYERS_KEY)?;
    if target_kv_layers.len() != block_count {
        return Err(GgufError::InvalidMetadataValue {
            key: DFLY_TARGET_KV_LAYERS_KEY.to_string(),
            reason: format!(
                "expected {block_count} target_kv_layers entries matching block_count, got {}",
                target_kv_layers.len()
            ),
        });
    }
    let mut seen_kv = HashSet::with_capacity(target_kv_layers.len());
    for &layer in &target_kv_layers {
        if !seen_kv.insert(layer) {
            return Err(GgufError::InvalidMetadataValue {
                key: DFLY_TARGET_KV_LAYERS_KEY.to_string(),
                reason: format!("target_kv_layers contains duplicate layer index {layer}"),
            });
        }
    }

    let target_index_layers = if file.metadata(DFLY_TARGET_INDEX_LAYERS_KEY).is_some() {
        let layers = req_non_negative_usize_array(&file, DFLY_TARGET_INDEX_LAYERS_KEY)?;
        if layers.len() != block_count {
            return Err(GgufError::InvalidMetadataValue {
                key: DFLY_TARGET_INDEX_LAYERS_KEY.to_string(),
                reason: format!(
                    "expected {block_count} target_index_layers entries matching block_count, got {}",
                    layers.len()
                ),
            });
        }
        let mut seen_idx = HashSet::with_capacity(layers.len());
        for &layer in &layers {
            if !seen_idx.insert(layer) {
                return Err(GgufError::InvalidMetadataValue {
                    key: DFLY_TARGET_INDEX_LAYERS_KEY.to_string(),
                    reason: format!("target_index_layers contains duplicate layer index {layer}"),
                });
            }
        }
        layers
    } else {
        Vec::new()
    };

    let mtp_fusion = req_mmproj_str(&file, DFLY_MTP_FUSION_KEY)?.to_string();
    let logit_correction_rank =
        opt_mmproj_non_negative_usize(&file, DFLY_LOGIT_CORRECTION_RANK_KEY)?.unwrap_or(0);
    let has_confidence_head = opt_mmproj_bool(&file, DFLY_HAS_CONFIDENCE_HEAD_KEY, false)?;

    let mut has_q8_0 = false;
    let mut has_bf16 = false;
    let mut has_matrix = false;
    for tensor in &file.tensors {
        match tensor.ggml_type {
            GgmlType::Bf16 => {
                if tensor.dims.len() == 2 && tensor.name.ends_with(".weight") {
                    has_bf16 = true;
                    has_matrix = true;
                }
            }
            GgmlType::F16 => {
                if tensor.dims.len() == 2 && tensor.name.ends_with(".weight") {
                    has_matrix = true;
                }
            }
            GgmlType::Q8_0 => {
                has_q8_0 = true;
                if tensor.dims.len() == 2 && tensor.name.ends_with(".weight") {
                    has_matrix = true;
                }
            }
            GgmlType::F32 => {}
            other => {
                return Err(GgufError::UnsupportedKernelType {
                    tensor: tensor.name.clone(),
                    ggml_type: other,
                });
            }
        }
    }
    if !has_matrix {
        return Err(GgufError::InvalidMetadataValue {
            key: GENERAL_ARCHITECTURE_KEY.to_string(),
            reason: "DFly GGUF contains no BF16/F16/Q8_0 2D .weight matrix tensors".to_string(),
        });
    }
    let weight_type = if has_q8_0 {
        GgmlType::Q8_0
    } else if has_bf16 {
        GgmlType::Bf16
    } else {
        GgmlType::F16
    };

    Ok(DflyHeaderMetadata {
        general_architecture,
        schema_version,
        embedding_length,
        block_count,
        block_size,
        target_kv_layers,
        target_index_layers,
        mtp_fusion,
        logit_correction_rank,
        has_confidence_head,
        weight_type,
        file_size_bytes: file.file_len,
        tensor_count: file.tensor_count(),
    })
}

fn req_non_negative_usize_array(file: &GgufFile, key: &str) -> Result<Vec<usize>, GgufError> {
    let val = file
        .metadata(key)
        .ok_or_else(|| GgufError::MissingMetadataKey(key.to_string()))?;
    parse_non_negative_usize_array(val, key)
}

fn parse_non_negative_usize_array(
    val: &GgufMetadataValue,
    key: &str,
) -> Result<Vec<usize>, GgufError> {
    let arr = val
        .as_array()
        .ok_or_else(|| GgufError::InvalidMetadataType {
            key: key.to_string(),
            expected: GgufValueType::Array,
            actual: val.value_type(),
        })?;
    let mut out = Vec::with_capacity(arr.len());
    match arr {
        GgufMetadataArray::U32(vs) => {
            for &v in vs {
                out.push(v as usize);
            }
        }
        GgufMetadataArray::I32(vs) => {
            for &v in vs {
                let u = usize::try_from(v).map_err(|_| GgufError::InvalidMetadataValue {
                    key: key.to_string(),
                    reason: format!("contains negative element {v}"),
                })?;
                out.push(u);
            }
        }
        GgufMetadataArray::U64(vs) => {
            for &v in vs {
                let u = usize::try_from(v).map_err(|_| GgufError::InvalidMetadataValue {
                    key: key.to_string(),
                    reason: format!("element {v} exceeds usize"),
                })?;
                out.push(u);
            }
        }
        GgufMetadataArray::I64(vs) => {
            for &v in vs {
                let u = usize::try_from(v).map_err(|_| GgufError::InvalidMetadataValue {
                    key: key.to_string(),
                    reason: format!("contains negative or oversized element {v}"),
                })?;
                out.push(u);
            }
        }
        other => {
            return Err(GgufError::InvalidMetadataValue {
                key: key.to_string(),
                reason: format!(
                    "expected integer array (U32/I32/U64/I64), got {:?}",
                    other.element_type()
                ),
            });
        }
    }
    Ok(out)
}

fn is_mmproj_non_matrix_2d_tensor(name: &str) -> bool {
    matches!(
        name,
        "v.position_embd.weight" | "v.class_position_embd.weight" | "v.rope_freqs.weight"
    )
}

fn is_mmproj_f32_capable_merger_tensor(name: &str) -> bool {
    name == "mm.patch_merger.weight"
}

fn req_mmproj_str<'a>(file: &'a GgufFile, key: &str) -> Result<&'a str, GgufError> {
    let val = file
        .metadata(key)
        .ok_or_else(|| GgufError::MissingMetadataKey(key.to_string()))?;
    let s = val.as_str().ok_or_else(|| GgufError::InvalidMetadataType {
        key: key.to_string(),
        expected: GgufValueType::String,
        actual: val.value_type(),
    })?;
    if s.is_empty() {
        return Err(GgufError::InvalidMetadataValue {
            key: key.to_string(),
            reason: "must not be empty".to_string(),
        });
    }
    Ok(s)
}

fn req_mmproj_bool(file: &GgufFile, key: &str) -> Result<bool, GgufError> {
    let val = file
        .metadata(key)
        .ok_or_else(|| GgufError::MissingMetadataKey(key.to_string()))?;
    val.as_bool().ok_or_else(|| GgufError::InvalidMetadataType {
        key: key.to_string(),
        expected: GgufValueType::Bool,
        actual: val.value_type(),
    })
}

fn opt_mmproj_bool(file: &GgufFile, key: &str, default: bool) -> Result<bool, GgufError> {
    let Some(val) = file.metadata(key) else {
        return Ok(default);
    };
    val.as_bool().ok_or_else(|| GgufError::InvalidMetadataType {
        key: key.to_string(),
        expected: GgufValueType::Bool,
        actual: val.value_type(),
    })
}

fn parse_mmproj_usize(
    val: &GgufMetadataValue,
    key: &str,
    require_positive: bool,
) -> Result<usize, GgufError> {
    if !matches!(
        val,
        GgufMetadataValue::U8(_)
            | GgufMetadataValue::I8(_)
            | GgufMetadataValue::U16(_)
            | GgufMetadataValue::I16(_)
            | GgufMetadataValue::U32(_)
            | GgufMetadataValue::I32(_)
            | GgufMetadataValue::U64(_)
            | GgufMetadataValue::I64(_)
    ) {
        return Err(GgufError::InvalidMetadataType {
            key: key.to_string(),
            expected: GgufValueType::U32,
            actual: val.value_type(),
        });
    }
    let Some(raw) = val.as_u64_lossless() else {
        return Err(GgufError::InvalidMetadataValue {
            key: key.to_string(),
            reason: if require_positive {
                "must be a positive integer".to_string()
            } else {
                "must be a non-negative integer".to_string()
            },
        });
    };
    if require_positive && raw == 0 {
        return Err(GgufError::InvalidMetadataValue {
            key: key.to_string(),
            reason: "must be a positive integer".to_string(),
        });
    }
    usize::try_from(raw).map_err(|_| GgufError::SizeOverflow {
        context: "mmproj metadata integer",
    })
}

fn req_mmproj_positive_usize(file: &GgufFile, key: &str) -> Result<usize, GgufError> {
    let val = file
        .metadata(key)
        .ok_or_else(|| GgufError::MissingMetadataKey(key.to_string()))?;
    parse_mmproj_usize(val, key, true)
}

fn opt_mmproj_non_negative_usize(file: &GgufFile, key: &str) -> Result<Option<usize>, GgufError> {
    let Some(val) = file.metadata(key) else {
        return Ok(None);
    };
    parse_mmproj_usize(val, key, false).map(Some)
}

fn opt_mmproj_u32(file: &GgufFile, key: &str) -> Result<Option<u32>, GgufError> {
    let Some(raw) = opt_mmproj_non_negative_usize(file, key)? else {
        return Ok(None);
    };
    u32::try_from(raw)
        .map(Some)
        .map_err(|_| GgufError::SizeOverflow {
            context: "mmproj metadata u32",
        })
}

fn req_mmproj_positive_f32(file: &GgufFile, key: &str) -> Result<f32, GgufError> {
    let val = file
        .metadata(key)
        .ok_or_else(|| GgufError::MissingMetadataKey(key.to_string()))?;
    let v = val.as_f32().ok_or_else(|| GgufError::InvalidMetadataType {
        key: key.to_string(),
        expected: GgufValueType::F32,
        actual: val.value_type(),
    })?;
    if !v.is_finite() || v <= 0.0 {
        return Err(GgufError::InvalidMetadataValue {
            key: key.to_string(),
            reason: "must be finite and positive".to_string(),
        });
    }
    Ok(v)
}

fn req_mmproj_rgb_f32(
    file: &GgufFile,
    key: &str,
    require_positive: bool,
) -> Result<[f32; 3], GgufError> {
    let val = file
        .metadata(key)
        .ok_or_else(|| GgufError::MissingMetadataKey(key.to_string()))?;
    let arr = val
        .as_array()
        .ok_or_else(|| GgufError::InvalidMetadataType {
            key: key.to_string(),
            expected: GgufValueType::Array,
            actual: val.value_type(),
        })?;
    let GgufMetadataArray::F32(vs) = arr else {
        return Err(GgufError::InvalidMetadataType {
            key: key.to_string(),
            expected: GgufValueType::F32,
            actual: arr.element_type(),
        });
    };
    if vs.len() != 3 {
        return Err(GgufError::InvalidMetadataValue {
            key: key.to_string(),
            reason: format!("expected 3 RGB channels, got {}", vs.len()),
        });
    }
    for &channel in vs {
        if !channel.is_finite() {
            return Err(GgufError::InvalidMetadataValue {
                key: key.to_string(),
                reason: "must contain only finite values".to_string(),
            });
        }
        if require_positive && channel <= 0.0 {
            return Err(GgufError::InvalidMetadataValue {
                key: key.to_string(),
                reason: "must contain only strictly positive finite values".to_string(),
            });
        }
    }
    Ok([vs[0], vs[1], vs[2]])
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::time::{SystemTime, UNIX_EPOCH};

    static TEMP_COUNTER: AtomicU64 = AtomicU64::new(0);

    struct TestTempDir {
        path: PathBuf,
    }

    impl TestTempDir {
        fn new(prefix: &str) -> Self {
            let nanos = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .expect("system clock after epoch")
                .as_nanos();
            let seq = TEMP_COUNTER.fetch_add(1, Ordering::Relaxed);
            let pid = std::process::id();
            let path = std::env::temp_dir()
                .join(format!("genie-gguf-mmproj-{prefix}-{pid}-{nanos}-{seq}"));
            fs::create_dir_all(&path).expect("create temp dir");
            Self { path }
        }

        fn path(&self) -> &Path {
            &self.path
        }
    }

    impl Drop for TestTempDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.path);
        }
    }

    struct SynthTensor {
        name: String,
        dims: Vec<u64>,
        ty: GgmlType,
    }

    struct SynthGgufBuilder {
        kvs: Vec<(String, GgufMetadataValue)>,
        tensors: Vec<SynthTensor>,
    }

    impl SynthGgufBuilder {
        fn new() -> Self {
            Self {
                kvs: Vec::new(),
                tensors: Vec::new(),
            }
        }

        fn kv(mut self, key: impl Into<String>, val: GgufMetadataValue) -> Self {
            let key = key.into();
            if let Some(existing) = self.kvs.iter_mut().find(|(k, _)| k == &key) {
                existing.1 = val;
            } else {
                self.kvs.push((key, val));
            }
            self
        }

        fn remove_kv(mut self, key: &str) -> Self {
            self.kvs.retain(|(k, _)| k != key);
            self
        }

        fn tensor(mut self, name: impl Into<String>, dims: Vec<u64>, ty: GgmlType) -> Self {
            self.tensors.push(SynthTensor {
                name: name.into(),
                dims,
                ty,
            });
            self
        }

        fn build(self) -> Vec<u8> {
            let align = DEFAULT_GGUF_ALIGNMENT;
            let mut out = Vec::new();
            out.extend_from_slice(&GGUF_MAGIC);
            out.extend_from_slice(&GGUF_VERSION_3.to_le_bytes());
            out.extend_from_slice(&(self.tensors.len() as u64).to_le_bytes());
            out.extend_from_slice(&(self.kvs.len() as u64).to_le_bytes());

            for (key, value) in &self.kvs {
                write_test_str(&mut out, key);
                write_test_value(&mut out, value);
            }

            let mut next_offset = 0u64;
            let mut layout = Vec::with_capacity(self.tensors.len());
            for t in &self.tensors {
                let byte_len = t.ty.tensor_bytes(&t.dims).expect("valid tensor byte len");
                layout.push((next_offset, byte_len));
                next_offset = align_up_checked(next_offset + byte_len, align).expect("align");
            }

            for (t, &(offset, _)) in self.tensors.iter().zip(layout.iter()) {
                write_test_str(&mut out, &t.name);
                out.extend_from_slice(&(t.dims.len() as u32).to_le_bytes());
                for &d in &t.dims {
                    out.extend_from_slice(&d.to_le_bytes());
                }
                out.extend_from_slice(&t.ty.as_u32().to_le_bytes());
                out.extend_from_slice(&offset.to_le_bytes());
            }

            if !self.tensors.is_empty() {
                let data_start = align_up_checked(out.len() as u64, align).expect("align") as usize;
                let total_len = data_start + (next_offset as usize);
                out.resize(total_len, 0);
            }
            out
        }
    }

    fn write_test_str(out: &mut Vec<u8>, s: &str) {
        out.extend_from_slice(&(s.len() as u64).to_le_bytes());
        out.extend_from_slice(s.as_bytes());
    }

    fn write_test_value(out: &mut Vec<u8>, value: &GgufMetadataValue) {
        out.extend_from_slice(&value.value_type().as_u32().to_le_bytes());
        match value {
            GgufMetadataValue::U8(v) => out.push(*v),
            GgufMetadataValue::I8(v) => out.push(*v as u8),
            GgufMetadataValue::U16(v) => out.extend_from_slice(&v.to_le_bytes()),
            GgufMetadataValue::I16(v) => out.extend_from_slice(&v.to_le_bytes()),
            GgufMetadataValue::U32(v) => out.extend_from_slice(&v.to_le_bytes()),
            GgufMetadataValue::I32(v) => out.extend_from_slice(&v.to_le_bytes()),
            GgufMetadataValue::F32(v) => out.extend_from_slice(&v.to_le_bytes()),
            GgufMetadataValue::Bool(v) => out.push(u8::from(*v)),
            GgufMetadataValue::String(s) => write_test_str(out, s),
            GgufMetadataValue::U64(v) => out.extend_from_slice(&v.to_le_bytes()),
            GgufMetadataValue::I64(v) => out.extend_from_slice(&v.to_le_bytes()),
            GgufMetadataValue::F64(v) => out.extend_from_slice(&v.to_le_bytes()),
            GgufMetadataValue::Array(arr) => {
                out.extend_from_slice(&arr.element_type().as_u32().to_le_bytes());
                out.extend_from_slice(&(arr.len() as u64).to_le_bytes());
                match arr {
                    GgufMetadataArray::F32(vs) => {
                        for v in vs {
                            out.extend_from_slice(&v.to_le_bytes());
                        }
                    }
                    GgufMetadataArray::U32(vs) => {
                        for v in vs {
                            out.extend_from_slice(&v.to_le_bytes());
                        }
                    }
                    GgufMetadataArray::I32(vs) => {
                        for v in vs {
                            out.extend_from_slice(&v.to_le_bytes());
                        }
                    }
                    _ => panic!("unsupported array type in synthetic test builder"),
                }
            }
        }
    }

    fn base_deepseek41v_mmproj_builder(matrix_ty: GgmlType, extra_rows: u64) -> SynthGgufBuilder {
        SynthGgufBuilder::new()
            .kv(
                GENERAL_ARCHITECTURE_KEY,
                GgufMetadataValue::String("clip".to_string()),
            )
            .kv(
                GENERAL_TYPE_KEY,
                GgufMetadataValue::String(GENERAL_TYPE_MMPROJ.to_string()),
            )
            .kv(
                CLIP_PROJECTOR_TYPE_KEY,
                GgufMetadataValue::String("deepseek41v".to_string()),
            )
            .kv(CLIP_HAS_VISION_ENCODER_KEY, GgufMetadataValue::Bool(true))
            .kv(
                CLIP_VISION_EMBEDDING_LENGTH_KEY,
                GgufMetadataValue::U32(1024),
            )
            .kv(CLIP_VISION_BLOCK_COUNT_KEY, GgufMetadataValue::U32(32))
            .kv(CLIP_VISION_HEAD_COUNT_KEY, GgufMetadataValue::U32(16))
            .kv(
                CLIP_VISION_FEED_FORWARD_LENGTH_KEY,
                GgufMetadataValue::U32(2816),
            )
            .kv(CLIP_VISION_PATCH_SIZE_KEY, GgufMetadataValue::U32(14))
            .kv(CLIP_VISION_IMAGE_SIZE_KEY, GgufMetadataValue::U32(672))
            .kv(
                CLIP_VISION_IMAGE_MIN_PIXELS_KEY,
                GgufMetadataValue::U32(295_936),
            )
            .kv(
                CLIP_VISION_IMAGE_MEAN_KEY,
                GgufMetadataValue::Array(GgufMetadataArray::F32(vec![0.5, 0.5, 0.5])),
            )
            .kv(
                CLIP_VISION_IMAGE_STD_KEY,
                GgufMetadataValue::Array(GgufMetadataArray::F32(vec![0.5, 0.5, 0.5])),
            )
            .kv(
                CLIP_VISION_LAYER_NORM_EPSILON_KEY,
                GgufMetadataValue::F32(1e-6),
            )
            .kv(
                CLIP_VISION_PROJECTOR_SCALE_FACTOR_KEY,
                GgufMetadataValue::U32(3),
            )
            .kv(CLIP_VISION_PROJECTION_DIM_KEY, GgufMetadataValue::U32(5120))
            .kv(CLIP_USE_SILU_KEY, GgufMetadataValue::Bool(true))
            .tensor("v.patch_embd.weight", vec![14, 14, 3, 4], GgmlType::F32)
            .tensor("v.patch_embd.bias", vec![4], GgmlType::F32)
            .tensor("v.blk.0.ln1.weight", vec![32], GgmlType::F32)
            .tensor(
                "v.blk.0.attn_qkv.weight",
                vec![32, 32 + extra_rows],
                matrix_ty,
            )
            .tensor(
                "v.blk.0.attn_qkv.bias",
                vec![32 + extra_rows],
                GgmlType::F32,
            )
            .tensor("v.blk.0.attn_out.weight", vec![32, 32], matrix_ty)
            .tensor("mm.1.weight", vec![32, 32], matrix_ty)
            .tensor("mm.2.weight", vec![32, 32], matrix_ty)
            .tensor("v.post_ln.weight", vec![32], GgmlType::F32)
            .tensor("v.token_embd.img_start", vec![32], GgmlType::F32)
            .tensor("v.token_embd.img_end", vec![32], GgmlType::F32)
            .tensor("v.image_newline", vec![32], GgmlType::F32)
    }

    fn write_bytes(path: &Path, bytes: &[u8]) {
        fs::write(path, bytes).expect("write synthetic gguf");
    }

    #[test]
    fn inspect_mmproj_gguf_parses_valid_bf16_and_q8_0_headers() {
        let dir = TestTempDir::new("valid-headers");

        let bf16_path = dir.path().join("mmproj-DeepSeek-V4.1-Flash-BF16.gguf");
        let bf16_bytes = base_deepseek41v_mmproj_builder(GgmlType::Bf16, 0).build();
        write_bytes(&bf16_path, &bf16_bytes);

        let bf16_meta = inspect_mmproj_gguf(&bf16_path).expect("inspect bf16 mmproj");
        assert_eq!(bf16_meta.general_architecture, "clip");
        assert_eq!(bf16_meta.general_type, "mmproj");
        assert_eq!(bf16_meta.projector_type, "deepseek41v");
        assert!(bf16_meta.has_vision_encoder);
        assert_eq!(bf16_meta.embedding_length, 1024);
        assert_eq!(bf16_meta.block_count, 32);
        assert_eq!(bf16_meta.head_count, 16);
        assert_eq!(bf16_meta.feed_forward_length, 2816);
        assert_eq!(bf16_meta.patch_size, 14);
        assert_eq!(bf16_meta.image_size, 672);
        assert_eq!(bf16_meta.image_min_pixels, Some(295_936));
        assert_eq!(bf16_meta.effective_image_min_pixels(), 295_936);
        assert_eq!(bf16_meta.image_mean, [0.5, 0.5, 0.5]);
        assert_eq!(bf16_meta.image_std, [0.5, 0.5, 0.5]);
        assert_eq!(bf16_meta.layer_norm_epsilon, 1e-6);
        assert_eq!(bf16_meta.projector_scale_factor, 3);
        assert_eq!(bf16_meta.spatial_merge_size, None);
        assert_eq!(bf16_meta.projection_dim, 5120);
        assert!(bf16_meta.use_silu);
        assert_eq!(bf16_meta.precision, MmprojPrecision::Bf16);
        assert_eq!(bf16_meta.file_size_bytes, bf16_bytes.len() as u64);
        assert_eq!(bf16_meta.tensor_count, 12);
        assert!(MmprojPrecision::Bf16 > MmprojPrecision::Q8_0);
        assert_eq!(MmprojPrecision::Bf16.to_string(), "bf16");
        assert_eq!(MmprojPrecision::Q8_0.to_string(), "q8_0");
        assert_eq!(MmprojPrecision::Bf16.ggml_type(), GgmlType::Bf16);
        assert_eq!(MmprojPrecision::Q8_0.ggml_type(), GgmlType::Q8_0);

        // Pure Q8_0 2D matrices.
        let q8_path = dir.path().join("mmproj-DeepSeek-V4.1-Flash-Q8_0.gguf");
        let q8_bytes = base_deepseek41v_mmproj_builder(GgmlType::Q8_0, 0).build();
        write_bytes(&q8_path, &q8_bytes);
        let q8_meta = inspect_mmproj_gguf(&q8_path).expect("inspect pure q8_0 mmproj");
        assert_eq!(q8_meta.precision, MmprojPrecision::Q8_0);
        assert_eq!(q8_meta.file_size_bytes, q8_bytes.len() as u64);

        // Mixed Q8_0 + BF16 2D matrices (llama-quantize style where small layers remain BF16).
        let mixed_path = dir
            .path()
            .join("mmproj-DeepSeek-V4.1-Flash-Q8_0-mixed.gguf");
        let mixed_bytes = base_deepseek41v_mmproj_builder(GgmlType::Q8_0, 0)
            .tensor("mm.3.weight", vec![32, 32], GgmlType::Bf16)
            .build();
        write_bytes(&mixed_path, &mixed_bytes);
        let mixed_meta = inspect_mmproj_gguf(&mixed_path).expect("inspect mixed q8_0+bf16 mmproj");
        assert_eq!(mixed_meta.precision, MmprojPrecision::Q8_0);
        assert_eq!(mixed_meta.tensor_count, 13);

        // Optional defaults: clip.use_silu absent -> false, clip.vision.image_min_pixels absent -> None (effective image_size^2).
        let defaults_path = dir.path().join("mmproj-defaults.gguf");
        let defaults_bytes = base_deepseek41v_mmproj_builder(GgmlType::Bf16, 0)
            .remove_kv(CLIP_USE_SILU_KEY)
            .remove_kv(CLIP_VISION_IMAGE_MIN_PIXELS_KEY)
            .build();
        write_bytes(&defaults_path, &defaults_bytes);
        let defaults_meta = inspect_mmproj_gguf(&defaults_path).expect("inspect defaults mmproj");
        assert!(!defaults_meta.use_silu);
        assert_eq!(defaults_meta.image_min_pixels, None);
        assert_eq!(defaults_meta.effective_image_min_pixels(), 672 * 672);
    }

    #[test]
    fn inspect_mmproj_gguf_rejects_unsupported_dtypes_and_invalid_headers() {
        let dir = TestTempDir::new("invalid-headers");

        // Unsupported 2D matrix dtypes: F32, F16, Q4_K.
        for (label, bad_ty) in [
            ("f32", GgmlType::F32),
            ("f16", GgmlType::F16),
            ("q4_k", GgmlType::Q4_K),
        ] {
            let p = dir.path().join(format!("mmproj-{label}.gguf"));
            let bytes = base_deepseek41v_mmproj_builder(GgmlType::Bf16, 0)
                .tensor("v.blk.1.ffn_gate.weight", vec![256, 32], bad_ty)
                .build();
            write_bytes(&p, &bytes);
            assert_eq!(
                inspect_mmproj_gguf(&p),
                Err(GgufError::UnsupportedKernelType {
                    tensor: "v.blk.1.ffn_gate.weight".to_string(),
                    ggml_type: bad_ty,
                })
            );
        }

        // No 2D matrix .weight tensors at all (only 4D patch_embd and 1D norms/biases).
        let no_mat_path = dir.path().join("mmproj-no-matrices.gguf");
        let no_mat_bytes = SynthGgufBuilder::new()
            .kv(
                GENERAL_ARCHITECTURE_KEY,
                GgufMetadataValue::String("clip".to_string()),
            )
            .kv(
                GENERAL_TYPE_KEY,
                GgufMetadataValue::String(GENERAL_TYPE_MMPROJ.to_string()),
            )
            .kv(
                CLIP_PROJECTOR_TYPE_KEY,
                GgufMetadataValue::String("deepseek41v".to_string()),
            )
            .kv(CLIP_HAS_VISION_ENCODER_KEY, GgufMetadataValue::Bool(true))
            .kv(
                CLIP_VISION_EMBEDDING_LENGTH_KEY,
                GgufMetadataValue::U32(1024),
            )
            .kv(CLIP_VISION_BLOCK_COUNT_KEY, GgufMetadataValue::U32(32))
            .kv(CLIP_VISION_HEAD_COUNT_KEY, GgufMetadataValue::U32(16))
            .kv(
                CLIP_VISION_FEED_FORWARD_LENGTH_KEY,
                GgufMetadataValue::U32(2816),
            )
            .kv(CLIP_VISION_PATCH_SIZE_KEY, GgufMetadataValue::U32(14))
            .kv(CLIP_VISION_IMAGE_SIZE_KEY, GgufMetadataValue::U32(672))
            .kv(
                CLIP_VISION_IMAGE_MEAN_KEY,
                GgufMetadataValue::Array(GgufMetadataArray::F32(vec![0.5, 0.5, 0.5])),
            )
            .kv(
                CLIP_VISION_IMAGE_STD_KEY,
                GgufMetadataValue::Array(GgufMetadataArray::F32(vec![0.5, 0.5, 0.5])),
            )
            .kv(
                CLIP_VISION_LAYER_NORM_EPSILON_KEY,
                GgufMetadataValue::F32(1e-6),
            )
            .kv(
                CLIP_VISION_PROJECTOR_SCALE_FACTOR_KEY,
                GgufMetadataValue::U32(3),
            )
            .kv(CLIP_VISION_PROJECTION_DIM_KEY, GgufMetadataValue::U32(5120))
            .tensor("v.patch_embd.weight", vec![14, 14, 3, 4], GgmlType::F32)
            .tensor("v.post_ln.weight", vec![32], GgmlType::F32)
            .build();
        write_bytes(&no_mat_path, &no_mat_bytes);
        assert_eq!(
            inspect_mmproj_gguf(&no_mat_path),
            Err(GgufError::MissingMmprojMatrixTensors { path: no_mat_path })
        );

        // Missing general.type.
        let missing_type_path = dir.path().join("mmproj-missing-type.gguf");
        let missing_type_bytes = base_deepseek41v_mmproj_builder(GgmlType::Bf16, 0)
            .remove_kv(GENERAL_TYPE_KEY)
            .build();
        write_bytes(&missing_type_path, &missing_type_bytes);
        assert_eq!(
            inspect_mmproj_gguf(&missing_type_path),
            Err(GgufError::MissingMetadataKey(GENERAL_TYPE_KEY.to_string()))
        );

        // Wrong general.type ("model").
        let wrong_type_path = dir.path().join("mmproj-wrong-type.gguf");
        let wrong_type_bytes = base_deepseek41v_mmproj_builder(GgmlType::Bf16, 0)
            .kv(
                GENERAL_TYPE_KEY,
                GgufMetadataValue::String("model".to_string()),
            )
            .build();
        write_bytes(&wrong_type_path, &wrong_type_bytes);
        assert!(matches!(
            inspect_mmproj_gguf(&wrong_type_path),
            Err(GgufError::InvalidMetadataValue { ref key, .. }) if key == GENERAL_TYPE_KEY
        ));

        // clip.has_vision_encoder == false.
        let no_vision_path = dir.path().join("mmproj-no-vision.gguf");
        let no_vision_bytes = base_deepseek41v_mmproj_builder(GgmlType::Bf16, 0)
            .kv(CLIP_HAS_VISION_ENCODER_KEY, GgufMetadataValue::Bool(false))
            .build();
        write_bytes(&no_vision_path, &no_vision_bytes);
        assert!(matches!(
            inspect_mmproj_gguf(&no_vision_path),
            Err(GgufError::InvalidMetadataValue { ref key, .. }) if key == CLIP_HAS_VISION_ENCODER_KEY
        ));

        // Invalid image_std (zero and NaN).
        for (label, std_vals) in [
            ("zero", vec![0.5, 0.0, 0.5]),
            ("nan", vec![0.5, f32::NAN, 0.5]),
            ("neg", vec![-0.5, 0.5, 0.5]),
            ("short", vec![0.5, 0.5]),
        ] {
            let p = dir.path().join(format!("mmproj-std-{label}.gguf"));
            let bytes = base_deepseek41v_mmproj_builder(GgmlType::Bf16, 0)
                .kv(
                    CLIP_VISION_IMAGE_STD_KEY,
                    GgufMetadataValue::Array(GgufMetadataArray::F32(std_vals)),
                )
                .build();
            write_bytes(&p, &bytes);
            assert!(
                matches!(
                    inspect_mmproj_gguf(&p),
                    Err(GgufError::InvalidMetadataValue { ref key, .. }) if key == CLIP_VISION_IMAGE_STD_KEY
                ),
                "expected invalid image_std error for {label}"
            );
        }

        // Invalid embedding_length % head_count != 0.
        let bad_heads_path = dir.path().join("mmproj-bad-heads.gguf");
        let bad_heads_bytes = base_deepseek41v_mmproj_builder(GgmlType::Bf16, 0)
            .kv(CLIP_VISION_HEAD_COUNT_KEY, GgufMetadataValue::U32(15))
            .build();
        write_bytes(&bad_heads_path, &bad_heads_bytes);
        assert!(matches!(
            inspect_mmproj_gguf(&bad_heads_path),
            Err(GgufError::InvalidMetadataValue { ref key, .. }) if key == CLIP_VISION_HEAD_COUNT_KEY
        ));

        // Invalid image_mean (NaN) and wrong array element type (I32 array).
        let bad_mean_path = dir.path().join("mmproj-bad-mean.gguf");
        let bad_mean_bytes = base_deepseek41v_mmproj_builder(GgmlType::Bf16, 0)
            .kv(
                CLIP_VISION_IMAGE_MEAN_KEY,
                GgufMetadataValue::Array(GgufMetadataArray::F32(vec![0.5, f32::NAN, 0.5])),
            )
            .build();
        write_bytes(&bad_mean_path, &bad_mean_bytes);
        assert!(matches!(
            inspect_mmproj_gguf(&bad_mean_path),
            Err(GgufError::InvalidMetadataValue { ref key, .. }) if key == CLIP_VISION_IMAGE_MEAN_KEY
        ));

        let bad_mean_ty_path = dir.path().join("mmproj-bad-mean-ty.gguf");
        let bad_mean_ty_bytes = base_deepseek41v_mmproj_builder(GgmlType::Bf16, 0)
            .kv(
                CLIP_VISION_IMAGE_MEAN_KEY,
                GgufMetadataValue::Array(GgufMetadataArray::I32(vec![1, 2, 3])),
            )
            .build();
        write_bytes(&bad_mean_ty_path, &bad_mean_ty_bytes);
        assert_eq!(
            inspect_mmproj_gguf(&bad_mean_ty_path),
            Err(GgufError::InvalidMetadataType {
                key: CLIP_VISION_IMAGE_MEAN_KEY.to_string(),
                expected: GgufValueType::F32,
                actual: GgufValueType::I32,
            })
        );

        // Invalid layer_norm_epsilon (<= 0.0), negative integer, and wrong integer type.
        let bad_eps_path = dir.path().join("mmproj-bad-eps.gguf");
        let bad_eps_bytes = base_deepseek41v_mmproj_builder(GgmlType::Bf16, 0)
            .kv(
                CLIP_VISION_LAYER_NORM_EPSILON_KEY,
                GgufMetadataValue::F32(0.0),
            )
            .build();
        write_bytes(&bad_eps_path, &bad_eps_bytes);
        assert!(matches!(
            inspect_mmproj_gguf(&bad_eps_path),
            Err(GgufError::InvalidMetadataValue { ref key, .. })
                if key == CLIP_VISION_LAYER_NORM_EPSILON_KEY
        ));

        let neg_patch_path = dir.path().join("mmproj-neg-patch.gguf");
        let neg_patch_bytes = base_deepseek41v_mmproj_builder(GgmlType::Bf16, 0)
            .kv(CLIP_VISION_PATCH_SIZE_KEY, GgufMetadataValue::I32(-14))
            .build();
        write_bytes(&neg_patch_path, &neg_patch_bytes);
        assert!(matches!(
            inspect_mmproj_gguf(&neg_patch_path),
            Err(GgufError::InvalidMetadataValue { ref key, .. }) if key == CLIP_VISION_PATCH_SIZE_KEY
        ));

        let str_patch_path = dir.path().join("mmproj-str-patch.gguf");
        let str_patch_bytes = base_deepseek41v_mmproj_builder(GgmlType::Bf16, 0)
            .kv(
                CLIP_VISION_PATCH_SIZE_KEY,
                GgufMetadataValue::String("14".to_string()),
            )
            .build();
        write_bytes(&str_patch_path, &str_patch_bytes);
        assert_eq!(
            inspect_mmproj_gguf(&str_patch_path),
            Err(GgufError::InvalidMetadataType {
                key: CLIP_VISION_PATCH_SIZE_KEY.to_string(),
                expected: GgufValueType::U32,
                actual: GgufValueType::String,
            })
        );

        // Corrupt / truncated headers.
        let corrupt_path = dir.path().join("mmproj-corrupt.gguf");
        write_bytes(&corrupt_path, b"NOTG\x03\x00\x00\x00");
        assert!(matches!(
            inspect_mmproj_gguf(&corrupt_path),
            Err(GgufError::InvalidMagic(_))
        ));

        let truncated_path = dir.path().join("mmproj-truncated.gguf");
        let full_bytes = base_deepseek41v_mmproj_builder(GgmlType::Bf16, 0).build();
        write_bytes(&truncated_path, &full_bytes[..32]);
        assert!(matches!(
            inspect_mmproj_gguf(&truncated_path),
            Err(GgufError::Truncated { .. })
        ));

        // Directory and missing paths rejected with Io error.
        assert!(matches!(
            inspect_mmproj_gguf(dir.path()),
            Err(GgufError::Io { .. })
        ));
        assert!(matches!(
            inspect_mmproj_gguf(dir.path().join("does-not-exist.gguf")),
            Err(GgufError::Io { .. })
        ));
    }

    #[test]
    fn discover_compatible_mmproj_empty_dir_returns_disabled() {
        let dir = TestTempDir::new("discover-empty");
        let backbone = dir.path().join("model.gguf");
        write_bytes(&backbone, b"placeholder");

        let res = discover_compatible_mmproj(&backbone, "deepseek41v", 5120)
            .expect("discover in empty dir");
        assert_eq!(res, MmprojDiscovery::Disabled);
    }

    #[test]
    fn discover_compatible_mmproj_prefers_bf16_over_q8_0_and_breaks_ties_by_size_and_path() {
        let dir = TestTempDir::new("discover-priority");
        let backbone = dir.path().join("backbone.gguf");
        write_bytes(&backbone, b"placeholder");

        // Single compatible BF16.
        let bf16_path = dir.path().join("mmproj-bf16.gguf");
        write_bytes(
            &bf16_path,
            &base_deepseek41v_mmproj_builder(GgmlType::Bf16, 0).build(),
        );
        let single =
            discover_compatible_mmproj(&backbone, "deepseek41v", 5120).expect("discover single");
        assert_eq!(
            single,
            MmprojDiscovery::Selected {
                path: bf16_path.clone(),
                precision: MmprojPrecision::Bf16,
                auto_selected_from: 1,
            }
        );

        // Add a larger Q8_0 file: BF16 must still win because precision takes priority over size.
        let q8_big_path = dir.path().join("mmproj-q8-big.gguf");
        write_bytes(
            &q8_big_path,
            &base_deepseek41v_mmproj_builder(GgmlType::Q8_0, 512).build(),
        );
        let both =
            discover_compatible_mmproj(&backbone, "deepseek41v", 5120).expect("discover bf16+q8");
        assert_eq!(
            both,
            MmprojDiscovery::Selected {
                path: bf16_path.clone(),
                precision: MmprojPrecision::Bf16,
                auto_selected_from: 2,
            }
        );

        // Remove BF16 and add a smaller Q8_0 file: larger Q8_0 must win.
        fs::remove_file(&bf16_path).expect("remove bf16");
        let q8_small_path = dir.path().join("mmproj-q8-small.gguf");
        write_bytes(
            &q8_small_path,
            &base_deepseek41v_mmproj_builder(GgmlType::Q8_0, 0).build(),
        );
        let two_q8 =
            discover_compatible_mmproj(&backbone, "deepseek41v", 5120).expect("discover two q8");
        assert_eq!(
            two_q8,
            MmprojDiscovery::Selected {
                path: q8_big_path.clone(),
                precision: MmprojPrecision::Q8_0,
                auto_selected_from: 2,
            }
        );

        // Equal precision and equal size -> deterministic lexicographical path order.
        fs::remove_file(&q8_big_path).expect("remove big q8");
        let q8_equal_a = dir.path().join("mmproj-a-q8.gguf");
        write_bytes(
            &q8_equal_a,
            &base_deepseek41v_mmproj_builder(GgmlType::Q8_0, 0).build(),
        );
        let equal_tie =
            discover_compatible_mmproj(&backbone, "deepseek41v", 5120).expect("discover equal tie");
        assert_eq!(
            equal_tie,
            MmprojDiscovery::Selected {
                path: q8_equal_a,
                precision: MmprojPrecision::Q8_0,
                auto_selected_from: 2,
            }
        );
    }

    #[test]
    fn discover_compatible_mmproj_ignores_larger_incompatible_and_corrupt_candidates() {
        let dir = TestTempDir::new("discover-filter");
        let backbone = dir.path().join("backbone.gguf");
        write_bytes(&backbone, b"placeholder");

        // Larger incompatible projector_type ("qwen2vl").
        write_bytes(
            &dir.path().join("mmproj-qwen2vl-bf16.gguf"),
            &base_deepseek41v_mmproj_builder(GgmlType::Bf16, 1024)
                .kv(
                    CLIP_PROJECTOR_TYPE_KEY,
                    GgufMetadataValue::String("qwen2vl".to_string()),
                )
                .build(),
        );
        // Larger wrong projection_dim (4096 != 5120).
        write_bytes(
            &dir.path().join("mmproj-wrong-dim-bf16.gguf"),
            &base_deepseek41v_mmproj_builder(GgmlType::Bf16, 1024)
                .kv(CLIP_VISION_PROJECTION_DIM_KEY, GgufMetadataValue::U32(4096))
                .build(),
        );
        // Larger unsupported F32 matrix dtype.
        write_bytes(
            &dir.path().join("mmproj-f32.gguf"),
            &base_deepseek41v_mmproj_builder(GgmlType::F32, 1024).build(),
        );
        // Corrupt file starting with mmproj.
        write_bytes(&dir.path().join("mmproj-corrupt.gguf"), b"corrupt-bytes");
        // Directory named mmproj-*.gguf.
        fs::create_dir_all(dir.path().join("mmproj-subdir.gguf")).expect("create decoy dir");

        // Smaller compatible Q8_0 deepseek41v.
        let valid_q8 = dir.path().join("mmproj-deepseek41v-q8_0.gguf");
        write_bytes(
            &valid_q8,
            &base_deepseek41v_mmproj_builder(GgmlType::Q8_0, 0).build(),
        );

        let res = discover_compatible_mmproj(&backbone, "deepseek41v", 5120)
            .expect("discover filters incompatible candidates");
        assert_eq!(
            res,
            MmprojDiscovery::Selected {
                path: valid_q8,
                precision: MmprojPrecision::Q8_0,
                auto_selected_from: 1,
            }
        );
    }

    #[test]
    fn discover_compatible_mmproj_finds_candidate_in_parent_directory() {
        let root = TestTempDir::new("discover-parent");
        let quant_subdir = root.path().join("IQ1_M");
        fs::create_dir_all(&quant_subdir).expect("create quant subdir");
        let backbone = quant_subdir.join("DeepSeek-V4.1-Flash-IQ1_M-00001-of-00002.gguf");
        write_bytes(&backbone, b"placeholder");

        let parent_mmproj = root.path().join("MMPROJ-DeepSeek-V4.1-Flash-BF16.GGUF");
        write_bytes(
            &parent_mmproj,
            &base_deepseek41v_mmproj_builder(GgmlType::Bf16, 0).build(),
        );

        // From backbone file path inside subdir.
        let from_file = discover_compatible_mmproj(&backbone, "deepseek41v", 5120)
            .expect("discover from backbone file in subdir");
        assert_eq!(
            from_file,
            MmprojDiscovery::Selected {
                path: parent_mmproj.clone(),
                precision: MmprojPrecision::Bf16,
                auto_selected_from: 1,
            }
        );

        // From subdir directory path directly.
        let from_dir = discover_compatible_mmproj(&quant_subdir, "deepseek41v", 5120)
            .expect("discover from backbone dir");
        assert_eq!(
            from_dir,
            MmprojDiscovery::Selected {
                path: parent_mmproj,
                precision: MmprojPrecision::Bf16,
                auto_selected_from: 1,
            }
        );
    }

    #[cfg(unix)]
    #[test]
    fn discover_compatible_mmproj_follows_hf_snapshot_symlinks_and_deduplicates() {
        use std::os::unix::fs::symlink;

        let root = TestTempDir::new("discover-symlink");
        let blobs_dir = root.path().join("blobs");
        let snap_dir = root.path().join("snapshots").join("rev1");
        fs::create_dir_all(&blobs_dir).expect("create blobs dir");
        fs::create_dir_all(&snap_dir).expect("create snapshots dir");

        let blob_path = blobs_dir.join("sha256-abcdef");
        write_bytes(
            &blob_path,
            &base_deepseek41v_mmproj_builder(GgmlType::Bf16, 0).build(),
        );

        let symlink_path = snap_dir.join("mmproj-DeepSeek-V4.1-Flash-BF16.gguf");
        symlink(&blob_path, &symlink_path).expect("create mmproj symlink");

        // Also add a dangling mmproj symlink that must be ignored.
        let dangling = snap_dir.join("mmproj-dangling.gguf");
        symlink(blobs_dir.join("missing-blob"), &dangling).expect("create dangling symlink");

        // Also add a second symlink in parent pointing to the exact same blob to verify deduplication.
        let parent_dup = root.path().join("snapshots").join("mmproj-dup.gguf");
        symlink(&blob_path, &parent_dup).expect("create duplicate parent symlink");

        let backbone_blob = blobs_dir.join("sha256-backbone");
        write_bytes(&backbone_blob, b"placeholder");
        let backbone = snap_dir.join("DeepSeek-V4.1-Flash-IQ1_M.gguf");
        symlink(&backbone_blob, &backbone).expect("create backbone symlink");

        let res = discover_compatible_mmproj(&backbone, "deepseek41v", 5120)
            .expect("discover symlinked mmproj");
        assert_eq!(
            res,
            MmprojDiscovery::Selected {
                path: symlink_path,
                precision: MmprojPrecision::Bf16,
                auto_selected_from: 1,
            }
        );
    }

    #[test]
    fn discover_gguf_shards_skips_mmproj_files_in_directory() {
        let dir = TestTempDir::new("discover-shards-mmproj");
        let backbone_path = dir.path().join("model.gguf");
        let backbone_bytes = SynthGgufBuilder::new()
            .kv(
                GENERAL_ARCHITECTURE_KEY,
                GgufMetadataValue::String("deepseek41".to_string()),
            )
            .kv(
                GENERAL_TYPE_KEY,
                GgufMetadataValue::String("model".to_string()),
            )
            .tensor("token_embd.weight", vec![32, 32], GgmlType::Bf16)
            .build();
        write_bytes(&backbone_path, &backbone_bytes);

        let mmproj_path = dir.path().join("mmproj-DeepSeek-V4.1-Flash-BF16.gguf");
        write_bytes(
            &mmproj_path,
            &base_deepseek41v_mmproj_builder(GgmlType::Bf16, 0).build(),
        );
        // Truncated/corrupt mmproj sidecar alongside backbone must not break backbone discovery.
        let corrupt_mmproj = dir.path().join("mmproj-corrupt-partial.gguf");
        write_bytes(&corrupt_mmproj, b"NOT_GGUF_TRUNCATED");
        let infix_corrupt = dir.path().join("DeepSeek-V4.1-mmproj-broken.gguf");
        write_bytes(&infix_corrupt, b"BAD");

        let discovered =
            discover_gguf_shards(dir.path()).expect("discover backbone alongside mmproj");
        assert_eq!(discovered.backbone_shards, vec![backbone_path]);
        assert_eq!(discovered.ple_shard, None);
    }

    #[test]
    fn is_mmproj_filename_hint_matches_prefix_and_infix_tokens() {
        assert!(is_mmproj_filename_hint("mmproj-DeepSeek-V4.1-BF16.gguf"));
        assert!(is_mmproj_filename_hint("DeepSeek-V4.1-mmproj-BF16.gguf"));
        assert!(is_mmproj_filename_hint("MMPROJ_Q8_0.gguf"));
        assert!(!is_mmproj_filename_hint(
            "DeepSeek-V4.1-IQ1_M-00001-of-00005.gguf"
        ));
        assert!(!is_mmproj_filename_hint("model-xymmprojz.gguf"));
    }

    fn base_dspark_builder(
        embedding_length: u32,
        target_layers: Vec<i32>,
        single_pass: bool,
        gating_func: u32,
        moe_type: GgmlType,
    ) -> SynthGgufBuilder {
        SynthGgufBuilder::new()
            .kv(
                GENERAL_ARCHITECTURE_KEY,
                GgufMetadataValue::String("dflash".to_string()),
            )
            .kv(
                DFLASH_EMBEDDING_LENGTH_KEY,
                GgufMetadataValue::U32(embedding_length),
            )
            .kv(DFLASH_BLOCK_COUNT_KEY, GgufMetadataValue::U32(3))
            .kv(DFLASH_BLOCK_SIZE_KEY, GgufMetadataValue::U32(5))
            .kv(
                DFLASH_TARGET_LAYERS_KEY,
                GgufMetadataValue::Array(GgufMetadataArray::I32(target_layers)),
            )
            .kv(
                DFLASH_ATTENTION_COMPRESS_RATIOS_KEY,
                GgufMetadataValue::Array(GgufMetadataArray::U32(vec![0, 0, 0])),
            )
            .kv(
                DFLASH_EXPERT_GATING_FUNC_KEY,
                GgufMetadataValue::U32(gating_func),
            )
            .kv(
                DFLASH_HC_SINGLE_PASS_KEY,
                GgufMetadataValue::Bool(single_pass),
            )
            .tensor("dflash.fc.weight", vec![64, 32], GgmlType::Bf16)
            .tensor("blk.0.ffn_gate_exps.weight", vec![32, 32, 2], moe_type)
            .tensor("output_norm.weight", vec![32], GgmlType::F32)
    }

    #[test]
    fn is_dspark_filename_hint_matches_prefix_and_infix_tokens() {
        assert!(is_dspark_filename_hint(
            "dspark-DeepSeek-V4.1-Flash-1214-MXFP4.gguf"
        ));
        assert!(is_dspark_filename_hint("DSPARK_MXFP4.gguf"));
        assert!(is_dspark_filename_hint("DeepSeek-dspark-v1.gguf"));
        assert!(is_dspark_filename_hint("dflash-draft.gguf"));
        assert!(!is_dspark_filename_hint(
            "DeepSeek-V4.1-IQ1_M-00001-of-00005.gguf"
        ));
        assert!(!is_dspark_filename_hint("model-xdsparky.gguf"));
    }

    #[test]
    fn discover_gguf_shards_skips_dspark_draft_and_corrupt_sidecars() {
        let dir = TestTempDir::new("discover-shards-dspark");
        let backbone_path = dir.path().join("model.gguf");
        let backbone_bytes = SynthGgufBuilder::new()
            .kv(
                GENERAL_ARCHITECTURE_KEY,
                GgufMetadataValue::String("deepseek41".to_string()),
            )
            .kv(
                GENERAL_TYPE_KEY,
                GgufMetadataValue::String("model".to_string()),
            )
            .tensor("token_embd.weight", vec![32, 32], GgmlType::Bf16)
            .build();
        write_bytes(&backbone_path, &backbone_bytes);

        let dspark_path = dir
            .path()
            .join("dspark-DeepSeek-V4.1-Flash-1214-MXFP4.gguf");
        write_bytes(
            &dspark_path,
            &base_dspark_builder(5120, vec![37, 38, 39], true, 4, GgmlType::Mxfp4).build(),
        );
        let corrupt_dspark = dir.path().join("dspark-partial.gguf");
        write_bytes(&corrupt_dspark, b"TRUNCATED");
        let corrupt_dflash = dir.path().join("model-dflash-bad.gguf");
        write_bytes(&corrupt_dflash, b"BAD");

        let discovered =
            discover_gguf_shards(dir.path()).expect("discover backbone alongside dspark");
        assert_eq!(discovered.backbone_shards, vec![backbone_path]);
        assert_eq!(discovered.ple_shard, None);
    }

    #[test]
    fn inspect_dspark_gguf_validates_headers_and_rejects_incompatibilities() {
        let dir = TestTempDir::new("inspect-dspark");
        let good = dir.path().join("dspark-good.gguf");
        write_bytes(
            &good,
            &base_dspark_builder(5120, vec![37, 38, 39], true, 4, GgmlType::Mxfp4).build(),
        );
        let meta = inspect_dspark_gguf(&good).expect("valid dspark header");
        assert_eq!(meta.general_architecture, "dflash");
        assert_eq!(meta.embedding_length, 5120);
        assert_eq!(meta.block_count, 3);
        assert_eq!(meta.block_size, 5);
        assert_eq!(meta.target_layers, vec![37, 38, 39]);
        assert!(meta.single_pass);
        assert_eq!(meta.expert_gating_func, 4);

        // single_pass == false rejected
        let bad_sp = dir.path().join("dspark-bad-sp.gguf");
        write_bytes(
            &bad_sp,
            &base_dspark_builder(5120, vec![37, 38, 39], false, 4, GgmlType::Mxfp4).build(),
        );
        assert!(inspect_dspark_gguf(&bad_sp).is_err());

        // gating != 4 rejected
        let bad_gate = dir.path().join("dspark-bad-gate.gguf");
        write_bytes(
            &bad_gate,
            &base_dspark_builder(5120, vec![37, 38, 39], true, 2, GgmlType::Mxfp4).build(),
        );
        assert!(inspect_dspark_gguf(&bad_gate).is_err());

        // unsupported dtype Q4_0 rejected
        let bad_dtype = dir.path().join("dspark-bad-dtype.gguf");
        write_bytes(
            &bad_dtype,
            &base_dspark_builder(5120, vec![37, 38, 39], true, 4, GgmlType::Q4_0).build(),
        );
        assert!(matches!(
            inspect_dspark_gguf(&bad_dtype),
            Err(GgufError::UnsupportedKernelType { .. })
        ));
    }

    #[test]
    fn discover_compatible_dspark_tier_precedence_parent_fallback_and_ambiguity() {
        let root = TestTempDir::new("discover-dspark-tiers");
        let sub = root.path().join("IQ1_M");
        fs::create_dir_all(&sub).expect("create subdir");
        let backbone = sub.join("DeepSeek-V4.1-IQ1_M.gguf");
        write_bytes(&backbone, b"placeholder");

        // Parent has one compatible dspark.
        let parent_dspark = root.path().join("dspark-parent.gguf");
        write_bytes(
            &parent_dspark,
            &base_dspark_builder(5120, vec![37, 38, 39], true, 4, GgmlType::Mxfp4).build(),
        );
        // Subdir has an incompatible dspark (wrong hidden size) and one with out-of-range layer.
        write_bytes(
            &sub.join("dspark-wrong-h.gguf"),
            &base_dspark_builder(4096, vec![37, 38, 39], true, 4, GgmlType::Mxfp4).build(),
        );
        write_bytes(
            &sub.join("dspark-oob-layer.gguf"),
            &base_dspark_builder(5120, vec![37, 38, 40], true, 4, GgmlType::Mxfp4).build(),
        );

        // Falls back to parent dir when subdir has zero compatible candidates.
        let res = discover_compatible_dspark(&backbone, 5120, 40).expect("parent fallback");
        match res {
            DsparkDiscovery::Selected { path, .. } => assert_eq!(path, parent_dspark),
            other => panic!("expected parent Selected, got {other:?}"),
        }

        // Adding one compatible candidate in subdir overrides parent without ambiguity.
        let same_dir_a = sub.join("dspark-local-a.gguf");
        write_bytes(
            &same_dir_a,
            &base_dspark_builder(5120, vec![37, 38, 39], true, 4, GgmlType::Mxfp4).build(),
        );
        let res = discover_compatible_dspark(&backbone, 5120, 40).expect("same-dir precedence");
        match res {
            DsparkDiscovery::Selected { path, .. } => assert_eq!(path, same_dir_a),
            other => panic!("expected same-dir Selected, got {other:?}"),
        }

        // Adding a second distinct compatible candidate in subdir refuses auto-selection.
        let same_dir_b = sub.join("dspark-local-b.gguf");
        write_bytes(
            &same_dir_b,
            &base_dspark_builder(5120, vec![37, 38, 39], true, 4, GgmlType::Mxfp4).build(),
        );
        let res = discover_compatible_dspark(&backbone, 5120, 40).expect("ambiguity detection");
        match res {
            DsparkDiscovery::Ambiguous { dir, candidates } => {
                assert_eq!(dir, sub);
                assert_eq!(candidates, vec![same_dir_a, same_dir_b]);
            }
            other => panic!("expected Ambiguous, got {other:?}"),
        }
    }

    #[cfg(unix)]
    #[test]
    fn discover_compatible_dspark_deduplicates_hf_snapshot_symlinks() {
        use std::os::unix::fs::symlink;

        let root = TestTempDir::new("discover-dspark-symlink");
        let blobs = root.path().join("blobs");
        let snap = root.path().join("snapshots").join("rev1");
        fs::create_dir_all(&blobs).unwrap();
        fs::create_dir_all(&snap).unwrap();

        let blob = blobs.join("sha256-dspark");
        write_bytes(
            &blob,
            &base_dspark_builder(5120, vec![37, 38, 39], true, 4, GgmlType::Mxfp4).build(),
        );
        let link_a = snap.join("dspark-a.gguf");
        let link_b = snap.join("dspark-b.gguf");
        symlink(&blob, &link_a).unwrap();
        symlink(&blob, &link_b).unwrap();

        let backbone = snap.join("DeepSeek-V4.1-IQ1_M.gguf");
        write_bytes(&backbone, b"placeholder");

        // Two symlinks pointing to the identical blob deduplicate to 1 selected candidate.
        let res = discover_compatible_dspark(&backbone, 5120, 40).expect("symlink dedup");
        match res {
            DsparkDiscovery::Selected { path, .. } => assert_eq!(path, link_a),
            other => panic!("expected Selected after symlink dedup, got {other:?}"),
        }
    }

    #[test]
    fn inspect_dspark_gguf_rejects_nonzero_attention_compress_ratios() {
        let dir = TestTempDir::new("dspark-nonzero-compress");
        let path = dir.path().join("dspark-bad-compress.gguf");
        let bytes = base_dspark_builder(5120, vec![37, 38, 39], true, 4, GgmlType::Mxfp4)
            .kv(
                DFLASH_ATTENTION_COMPRESS_RATIOS_KEY,
                GgufMetadataValue::Array(GgufMetadataArray::U32(vec![0, 2, 0])),
            )
            .build();
        write_bytes(&path, &bytes);
        let err = inspect_dspark_gguf(&path).expect_err("non-zero compress_ratios must fail");
        assert!(
            err.to_string().contains("dflash.attention.compress_ratios"),
            "unexpected error: {err}"
        );

        let dup_path = dir.path().join("dspark-dup-layers.gguf");
        write_bytes(
            &dup_path,
            &base_dspark_builder(5120, vec![37, 37, 39], true, 4, GgmlType::Mxfp4).build(),
        );
        assert!(
            inspect_dspark_gguf(&dup_path).is_err(),
            "duplicate target_layers must fail"
        );

        let huge_blk_path = dir.path().join("dspark-huge-block.gguf");
        write_bytes(
            &huge_blk_path,
            &base_dspark_builder(5120, vec![37, 38, 39], true, 4, GgmlType::Mxfp4)
                .kv(DFLASH_BLOCK_SIZE_KEY, GgufMetadataValue::U32(99))
                .build(),
        );
        assert!(
            inspect_dspark_gguf(&huge_blk_path).is_err(),
            "oversized block_size must fail"
        );
    }
}
