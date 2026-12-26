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

        let mut backbone_files = Vec::with_capacity(backbone_paths.len());
        backbone_files.push(first);
        for (idx, shard_path) in backbone_paths.iter().enumerate().skip(1) {
            if !shard_path.is_file() {
                return Err(GgufError::MissingShard {
                    expected_index: idx,
                    expected_count: backbone_paths.len(),
                    path: shard_path.clone(),
                });
            }
            backbone_files.push(GgufFile::open(shard_path)?);
        }

        let mut aux_files = Vec::with_capacity(auxiliary_shards.len());
        for aux_path in auxiliary_shards {
            aux_files.push(GgufFile::open(aux_path)?);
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

        if declared_split_count > 1 {
            let first_no = primary.split_no()?;
            if first_no != Some(0) {
                return Err(GgufError::InvalidSplitIndex {
                    shard_position: 0,
                    expected: 0,
                    actual: first_no,
                });
            }
            if backbone_shards.len() != usize::from(declared_split_count) {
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

        let backbone_shard_count = backbone_shards.len();
        let mut backbone_tensor_total = 0u64;
        for shard in &backbone_shards {
            backbone_tensor_total = backbone_tensor_total
                .checked_add(shard.tensor_count() as u64)
                .ok_or(GgufError::SizeOverflow {
                    context: "backbone tensor count",
                })?;
        }
        if let Some(expected_tensors) = declared_tensors {
            if backbone_tensor_total != expected_tensors {
                return Err(GgufError::TensorCountMismatch {
                    expected: expected_tensors,
                    actual: backbone_tensor_total,
                });
            }
        }

        let mut shards = Vec::with_capacity(backbone_shard_count + auxiliary_shards.len());
        shards.extend(backbone_shards);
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

/// Discover backbone GGUF shard paths and an optional unambiguous sibling or
/// parent-root PLE-only shard starting from either a `.gguf` file or a directory.
pub fn discover_gguf_shards(path: impl AsRef<Path>) -> Result<DiscoveredGgufShards, GgufError> {
    let input = path.as_ref();
    if input.is_dir() {
        let mut gguf_files = list_gguf_files(input)?;
        gguf_files.sort();

        let mut backbone_entrypoints = Vec::new();
        for candidate in &gguf_files {
            let parsed = GgufFile::open(candidate)?;
            if parsed.is_ple_only() {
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
            1 => discover_from_file(&backbone_entrypoints[0]),
            _ => Err(GgufError::AmbiguousBackbone {
                dir: input.to_path_buf(),
                candidates: backbone_entrypoints,
            }),
        };
    }

    discover_from_file(input)
}

fn discover_from_file(file_path: &Path) -> Result<DiscoveredGgufShards, GgufError> {
    let first = GgufFile::open(file_path)?;
    let backbone_shards = resolve_split_paths_from_first(file_path, &first)?;
    for (idx, shard_path) in backbone_shards.iter().enumerate().skip(1) {
        if !shard_path.is_file() {
            return Err(GgufError::MissingShard {
                expected_index: idx,
                expected_count: backbone_shards.len(),
                path: shard_path.clone(),
            });
        }
    }

    let ple_shard = discover_unambiguous_ple_shard(file_path, &backbone_shards)?;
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
