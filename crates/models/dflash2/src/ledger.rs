//! The safetensors header, and the per-tensor ledger built from it.
//!
//! The drafter checkpoint ships no `index.json`, so this module reads
//! `config.json` and the safetensors header directly rather than borrowing the
//! text model's indexed weight contract. That boundary is deliberate: the two
//! checkpoints share a file format and nothing else, and widening the text
//! model's dtype enum to serve a different quantization scheme would couple two
//! things that are allowed to change apart.
//!
//! What this module guarantees is coverage. Every tensor in the header is
//! claimed by exactly one ledger entry, every quantized tensor is paired with
//! exactly one scale of the grid its shape implies, every scale is claimed, and
//! every byte range agrees with the header and with every other range. A total
//! that happens to add up is not treated as sufficient.

use std::collections::BTreeMap;
use std::fmt;
use std::path::{Path, PathBuf};

use crate::config::{DflashConfig, SCALE_SUFFIX, TENSOR_LEAF};

/// The largest header this crate will read, so a corrupt length prefix cannot
/// ask for an arbitrary allocation.
const MAX_HEADER_BYTES: u64 = 32 * 1024 * 1024;

/// The byte width of the length prefix that precedes the header.
const LENGTH_PREFIX_BYTES: u64 = 8;

/// The element types a drafter tensor may carry.
///
/// This is its own enum rather than an extension of the text model's: the
/// drafter's scale tensors are float32 while its ordinary weights are FP8
/// E4M3 or bfloat16, and the text model's set has no room for that.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum Dtype {
    F8E4M3,
    F32,
    Bf16,
}

impl Dtype {
    /// Parse the safetensors spelling of a dtype.
    fn parse(name: &str) -> Option<Self> {
        match name {
            "F8_E4M3" | "F8_E4M3FN" => Some(Self::F8E4M3),
            "F32" => Some(Self::F32),
            "BF16" => Some(Self::Bf16),
            _ => None,
        }
    }

    /// The byte width of one element.
    pub fn width(self) -> usize {
        match self {
            Self::F8E4M3 => 1,
            Self::F32 => 4,
            Self::Bf16 => 2,
        }
    }

    /// Whether this element type is a scale rather than an ordinary weight.
    fn is_scale(self) -> bool {
        matches!(self, Self::F32)
    }
}

/// A tensor exactly as the header declares it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HeaderTensor {
    pub dtype: Dtype,
    pub shape: Vec<usize>,
    /// The tensor's first byte, relative to the start of the payload.
    pub offset: usize,
    /// The tensor's byte length.
    pub length: usize,
}

impl HeaderTensor {
    /// The element count, refusing a shape whose product overflows.
    pub fn element_count(&self) -> Result<usize, LedgerError> {
        shape_element_count(&self.shape)
    }
}

fn shape_element_count(shape: &[usize]) -> Result<usize, LedgerError> {
    let mut total: usize = 1;
    for dim in shape {
        total = total.checked_mul(*dim).ok_or(LedgerError::ShapeOverflow {
            shape: shape.to_vec(),
        })?;
    }
    Ok(total)
}

/// The parsed header, kept as declared so the ledger can be checked against it.
#[derive(Debug, Clone, Default)]
pub struct Header {
    pub tensors: BTreeMap<String, HeaderTensor>,
    /// Bytes the header itself occupies, after the length prefix.
    pub header_bytes: usize,
}

/// The declared JSON shape of one header entry.
#[derive(Debug, serde::Deserialize)]
struct RawTensor {
    dtype: String,
    shape: Vec<usize>,
    data_offsets: [usize; 2],
}

#[derive(Debug, serde::Deserialize)]
struct RawHeader {
    #[serde(default)]
    __metadata__: Option<serde_json::Value>,
    #[serde(flatten)]
    tensors: BTreeMap<String, RawTensor>,
}

/// Which reader consumes a tensor.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Consumer {
    /// FP8 E4M3 with float32 block scales.
    Fp8Blockwise,
    /// bfloat16, read directly.
    Bf16,
}

/// One tensor, with everything the front end decided about it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LedgerEntry {
    pub name: String,
    pub dtype: Dtype,
    pub shape: Vec<usize>,
    /// The tensor's first byte, relative to the start of the payload.
    pub offset: usize,
    pub length: usize,
    pub consumer: Consumer,
    /// The scale grid a quantized tensor's scale must have. `None` for
    /// bfloat16 and for the scale tensors themselves.
    pub scale_grid: Option<Vec<usize>>,
    /// The name of the scale this tensor reads, for a quantized tensor.
    pub scale_name: Option<String>,
}

impl LedgerEntry {
    /// The element count, refusing a shape whose product overflows.
    pub fn element_count(&self) -> Result<usize, LedgerError> {
        shape_element_count(&self.shape)
    }
}

/// The validated per-tensor view of a checkpoint.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Ledger {
    entries: Vec<LedgerEntry>,
    payload_bytes: usize,
}

impl Ledger {
    /// An empty ledger for checkpoints with their own validated weight manifest (`UzuSpeculator`).
    pub(crate) fn empty() -> Self {
        Self {
            entries: Vec::new(),
            payload_bytes: 0,
        }
    }

    /// Build a ledger from a header and the configuration that describes it.
    ///
    /// Every check that can refuse does refuse here. Nothing is deferred to the
    /// point of use, because a wrong pairing or a range that leaves the payload
    /// would otherwise surface as a wrong number much later.
    pub fn build(header: &Header, config: &DflashConfig) -> Result<Self, LedgerError> {
        let mut entries: Vec<LedgerEntry> = Vec::with_capacity(header.tensors.len());
        // Name lookup for the pairing pass, and the inverse so an unclaimed
        // scale can be reported by name rather than by count.
        let mut by_name: BTreeMap<&str, usize> = BTreeMap::new();

        for (name, tensor) in &header.tensors {
            // The declared byte length must equal the declared element count
            // times the element width. This is the check that catches a shape
            // and a dtype that disagree, before any pairing is attempted.
            let expected = tensor
                .element_count()?
                .checked_mul(tensor.dtype.width())
                .ok_or(LedgerError::LengthOverflow { name: name.clone() })?;
            if expected != tensor.length {
                return Err(LedgerError::LengthDisagreement {
                    name: name.clone(),
                    declared: tensor.length,
                    expected,
                });
            }

            let classified = classify(name, tensor, config, header)?;

            let index = entries.len();
            if by_name.insert(name.as_str(), index).is_some() {
                return Err(LedgerError::DuplicateTensor { name: name.clone() });
            }
            entries.push(LedgerEntry {
                name: name.clone(),
                dtype: tensor.dtype,
                shape: tensor.shape.clone(),
                offset: tensor.offset,
                length: tensor.length,
                consumer: classified.consumer,
                scale_grid: classified.scale_grid,
                scale_name: classified.scale_name,
            });
        }

        validate_coverage(&entries, header)?;
        validate_ranges(&entries)?;

        let payload_bytes = entries
            .iter()
            .map(|entry| entry.offset.checked_add(entry.length))
            .collect::<Option<Vec<_>>>()
            .ok_or(LedgerError::PayloadOverflow)?
            .into_iter()
            .max()
            .unwrap_or(0);

        Ok(Self {
            entries,
            payload_bytes,
        })
    }

    /// Every entry, in name order.
    pub fn entries(&self) -> &[LedgerEntry] {
        &self.entries
    }

    /// The entry for a tensor name.
    pub fn tensor(&self, name: &str) -> Option<&LedgerEntry> {
        self.entries.iter().find(|entry| entry.name == name)
    }

    /// The payload's byte length, taken from the highest declared end.
    pub fn payload_bytes(&self) -> usize {
        self.payload_bytes
    }

    /// The summed payload of every tensor.
    pub fn resident_weight_bytes(&self) -> usize {
        self.entries.iter().map(|entry| entry.length).sum()
    }

    /// Check that the file on disk is exactly as long as its header declares.
    ///
    /// The expected length is `LENGTH_PREFIX_BYTES + header_bytes +
    /// payload_bytes`, summed with checked arithmetic so an overflowing
    /// expectation is refused rather than wrapping into a small number that
    /// would pass the comparison.
    ///
    /// This runs before any payload byte is read and so before any device
    /// upload. [`Header::from_bytes`] deliberately cannot do this: it is handed
    /// a header region with no file behind it, and a check it cannot make must
    /// not report as though it had.
    pub fn verify_file_size(&self, path: &Path, header_bytes: usize) -> Result<(), LedgerError> {
        let header = u64::try_from(header_bytes).map_err(|_| LedgerError::FileSizeMismatch {
            path: path.to_path_buf(),
            expected: u64::MAX,
            found: 0,
        })?;
        let payload =
            u64::try_from(self.payload_bytes).map_err(|_| LedgerError::FileSizeMismatch {
                path: path.to_path_buf(),
                expected: u64::MAX,
                found: 0,
            })?;
        let expected = LENGTH_PREFIX_BYTES
            .checked_add(header)
            .and_then(|sum| sum.checked_add(payload))
            .ok_or_else(|| LedgerError::FileSizeMismatch {
                path: path.to_path_buf(),
                expected: u64::MAX,
                found: 0,
            })?;
        let found = std::fs::metadata(path)
            .map_err(|source| LedgerError::Io {
                path: path.to_path_buf(),
                source,
            })?
            .len();
        if found != expected {
            return Err(LedgerError::FileSizeMismatch {
                path: path.to_path_buf(),
                expected,
                found,
            });
        }
        Ok(())
    }

    /// The largest single tensor, which is what staging must hold if a tensor
    /// is uploaded whole.
    pub fn largest_tensor(&self) -> Option<&LedgerEntry> {
        self.entries.iter().max_by_key(|entry| entry.length)
    }

    /// Read one tensor's raw bytes from the checkpoint on disk.
    ///
    /// The range is taken from the ledger rather than from the header a second
    /// time, and is checked against the file's size before any read, so a
    /// damaged header cannot ask for bytes outside the payload.
    pub fn read_tensor(&self, path: &Path, name: &str) -> Result<Vec<u8>, LedgerError> {
        use std::io::{Read, Seek, SeekFrom};

        let entry = self
            .tensor(name)
            .ok_or_else(|| LedgerError::UnknownTensor { name: name.into() })?;

        let mut file = std::fs::File::open(path).map_err(|source| LedgerError::Io {
            path: path.to_path_buf(),
            source,
        })?;
        let file_len = usize::try_from(
            file.metadata()
                .map_err(|source| LedgerError::Io {
                    path: path.to_path_buf(),
                    source,
                })?
                .len(),
        )
        .map_err(|_| LedgerError::PayloadOverflow)?;

        // Where the payload begins depends on the declared header length, which
        // is read from the file rather than assumed.
        let mut prefix = [0_u8; 8];
        file.read_exact(&mut prefix)
            .map_err(|source| LedgerError::Io {
                path: path.to_path_buf(),
                source,
            })?;
        let declared = u64::from_le_bytes(prefix);
        let payload_start = usize::try_from(
            LENGTH_PREFIX_BYTES
                .checked_add(declared)
                .ok_or(LedgerError::PayloadOverflow)?,
        )
        .map_err(|_| LedgerError::PayloadOverflow)?;

        let start = payload_start
            .checked_add(entry.offset)
            .ok_or(LedgerError::PayloadOverflow)?;
        let end = start
            .checked_add(entry.length)
            .ok_or(LedgerError::PayloadOverflow)?;
        if end > file_len {
            return Err(LedgerError::OffsetOutOfRange {
                name: name.into(),
                start,
                end,
                limit: file_len,
            });
        }

        file.seek(SeekFrom::Start(start as u64))
            .map_err(|source| LedgerError::Io {
                path: path.to_path_buf(),
                source,
            })?;
        let mut bytes = vec![0_u8; entry.length];
        file.read_exact(&mut bytes)
            .map_err(|source| LedgerError::Io {
                path: path.to_path_buf(),
                source,
            })?;
        Ok(bytes)
    }
}

/// What the classification pass concluded about one tensor.
struct Classified {
    consumer: Consumer,
    scale_grid: Option<Vec<usize>>,
    scale_name: Option<String>,
}

fn classify(
    name: &str,
    tensor: &HeaderTensor,
    config: &DflashConfig,
    header: &Header,
) -> Result<Classified, LedgerError> {
    if name.ends_with(SCALE_SUFFIX) {
        // A scale is a separate class of tensor. It is read as float32 and it
        // is claimed by a quantized weight; the claim itself is checked in the
        // coverage pass, where both directions are visible.
        if tensor.dtype != Dtype::F32 {
            return Err(LedgerError::ScaleDtype {
                name: name.to_string(),
                found: tensor.dtype,
            });
        }
        return Ok(Classified {
            consumer: Consumer::Bf16,
            scale_grid: None,
            scale_name: None,
        });
    }

    if tensor.dtype.is_scale() {
        return Err(LedgerError::UnexpectedDtype {
            name: name.to_string(),
            found: tensor.dtype,
        });
    }
    if tensor.dtype == Dtype::Bf16 {
        return Ok(Classified {
            consumer: Consumer::Bf16,
            scale_grid: None,
            scale_name: None,
        });
    }

    // The tensor is FP8. An unquantized BF16 checkpoint (no quantization_config)
    // must not carry FP8 tensors, and a module the configuration retains must
    // not have been quantized.
    if config.quant.is_unquantized() {
        return Err(LedgerError::UnexpectedDtype {
            name: name.to_string(),
            found: tensor.dtype,
        });
    }
    if config.quant.retains(name) {
        return Err(LedgerError::RetainedTensorQuantized {
            name: name.to_string(),
        });
    }
    let grid = config.quant.grid_for(&tensor.shape);
    // The pairing is derived from the name rather than from a list: a weight's
    // leaf is replaced by the scale suffix, so `layers.0.mlp.gate_proj.weight`
    // pairs with `layers.0.mlp.gate_proj.weight_scale_inv`.
    let scale_name = match name.strip_suffix(TENSOR_LEAF) {
        Some(stem) => format!("{stem}{SCALE_SUFFIX}"),
        None => format!("{name}{SCALE_SUFFIX}"),
    };
    let Some(scale) = header.tensors.get(&scale_name) else {
        return Err(LedgerError::MissingScale {
            name: name.to_string(),
            scale: scale_name,
        });
    };
    if scale.shape != grid {
        return Err(LedgerError::WrongGrid {
            name: name.to_string(),
            scale: scale_name,
            block: config.quant.weight_block_size,
            want: grid,
            found: scale.shape.clone(),
        });
    }
    Ok(Classified {
        consumer: Consumer::Fp8Blockwise,
        scale_grid: Some(grid),
        scale_name: Some(scale_name),
    })
}

fn validate_coverage(entries: &[LedgerEntry], header: &Header) -> Result<(), LedgerError> {
    // Every header entry is claimed by exactly one ledger entry, and no ledger
    // entry names a tensor the header does not declare.
    if entries.len() != header.tensors.len() {
        return Err(LedgerError::UnclaimedEntry {
            declared: header.tensors.len(),
            claimed: entries.len(),
        });
    }
    for entry in entries {
        let Some(declared) = header.tensors.get(&entry.name) else {
            return Err(LedgerError::UndeclaredTensor {
                name: entry.name.clone(),
            });
        };
        if declared.dtype != entry.dtype
            || declared.shape != entry.shape
            || declared.offset != entry.offset
            || declared.length != entry.length
        {
            return Err(LedgerError::EntryDisagreement {
                name: entry.name.clone(),
            });
        }
    }

    // Each quantized tensor claims exactly one scale, and each scale is claimed
    // by exactly one quantized tensor. Both directions are counted so an orphan
    // scale is named rather than merely counted.
    let mut claims: BTreeMap<&str, usize> = BTreeMap::new();
    for entry in entries {
        let Some(scale) = entry.scale_name.as_deref() else {
            continue;
        };
        *claims.entry(scale).or_default() += 1;
    }
    for entry in entries {
        if entry.consumer != Consumer::Fp8Blockwise {
            continue;
        }
        let scale = entry
            .scale_name
            .as_deref()
            .expect("quantized entry names a scale");
        match claims.get(scale) {
            Some(1) => {}
            Some(other) => {
                return Err(LedgerError::ScaleClaimCount {
                    scale: scale.to_string(),
                    count: *other,
                });
            }
            None => {
                return Err(LedgerError::MissingScale {
                    name: entry.name.clone(),
                    scale: scale.to_string(),
                });
            }
        }
    }
    for entry in entries {
        if entry.name.ends_with(SCALE_SUFFIX) && !claims.contains_key(entry.name.as_str()) {
            return Err(LedgerError::OrphanScale {
                name: entry.name.clone(),
            });
        }
    }
    Ok(())
}

fn validate_ranges(entries: &[LedgerEntry]) -> Result<(), LedgerError> {
    // Ranges are checked pairwise by sorting on start, which makes an overlap
    // visible as a range that starts before the previous one ended.
    let mut ordered: Vec<&LedgerEntry> = entries.iter().collect();
    ordered.sort_by_key(|entry| (entry.offset, entry.length));
    let mut previous: Option<(&LedgerEntry, usize)> = None;
    for entry in ordered {
        let end = entry
            .offset
            .checked_add(entry.length)
            .ok_or(LedgerError::PayloadOverflow)?;
        if let Some((before, before_end)) = previous {
            if entry.offset < before_end {
                return Err(LedgerError::OverlappingRanges {
                    first: before.name.clone(),
                    second: entry.name.clone(),
                });
            }
        }
        previous = Some((entry, end));
    }
    Ok(())
}

impl Header {
    /// Read the header of a safetensors file without reading any payload.
    ///
    /// Only the length prefix and the header region are read. The payload is
    /// never mapped or touched, so this is safe to call on a large checkpoint.
    pub fn read(path: &Path) -> Result<Self, LedgerError> {
        use std::io::Read;
        let mut file = std::fs::File::open(path).map_err(|source| LedgerError::Io {
            path: path.to_path_buf(),
            source,
        })?;
        let mut prefix = [0_u8; 8];
        file.read_exact(&mut prefix)
            .map_err(|source| LedgerError::Io {
                path: path.to_path_buf(),
                source,
            })?;
        let declared = u64::from_le_bytes(prefix);
        if declared > MAX_HEADER_BYTES {
            return Err(LedgerError::HeaderTooLarge { declared });
        }
        let mut bytes = vec![0_u8; declared as usize];
        file.read_exact(&mut bytes)
            .map_err(|source| LedgerError::Io {
                path: path.to_path_buf(),
                source,
            })?;
        Self::from_bytes(&bytes)
    }

    /// Parse a header region that has already been read into memory.
    ///
    /// This has no file behind it, so it cannot check that the file is as long
    /// as the header declares. A caller holding a real file calls
    /// [`Header::read`] and then [`Ledger::verify_file_size`].
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, LedgerError> {
        let raw: RawHeader =
            serde_json::from_slice(bytes).map_err(|error| LedgerError::MalformedHeader {
                message: error.to_string(),
            })?;
        let mut tensors = BTreeMap::new();
        for (name, declared) in raw.tensors {
            let Some(dtype) = Dtype::parse(&declared.dtype) else {
                return Err(LedgerError::UnknownDtype {
                    name: name.clone(),
                    found: declared.dtype,
                });
            };
            let [start, end] = declared.data_offsets;
            if end < start {
                return Err(LedgerError::ReversedRange { name: name.clone() });
            }
            tensors.insert(
                name.clone(),
                HeaderTensor {
                    dtype,
                    shape: declared.shape,
                    offset: start,
                    length: end - start,
                },
            );
        }
        Ok(Self {
            tensors,
            header_bytes: bytes.len(),
        })
    }

    /// Byte offset where the safetensors tensor payload begins (`8 + header_bytes`).
    pub fn payload_base(&self) -> usize {
        LENGTH_PREFIX_BYTES as usize + self.header_bytes
    }

    /// Whether the safetensors payload starts on a 16-byte SIMD/Metal alignment boundary.
    pub fn is_payload_aligned(&self) -> bool {
        self.payload_base()
            .is_multiple_of(std::mem::size_of::<[f32; 4]>())
    }
}

/// Why a checkpoint's header could not be turned into a ledger.
#[derive(Debug)]
pub enum LedgerError {
    Io {
        path: PathBuf,
        source: std::io::Error,
    },
    HeaderTooLarge {
        declared: u64,
    },
    /// The file is shorter or longer than its header says it is.
    ///
    /// Both directions are refused. A truncated file would fail later inside a
    /// tensor read and name a tensor rather than the truncation, and a file with
    /// trailing bytes is a different checkpoint from the one declared, so it is
    /// refused rather than half-read.
    FileSizeMismatch {
        path: PathBuf,
        /// What the header implies the file's length is.
        expected: u64,
        /// What the file actually is.
        found: u64,
    },
    MalformedHeader {
        message: String,
    },
    UnknownDtype {
        name: String,
        found: String,
    },
    ReversedRange {
        name: String,
    },
    DuplicateTensor {
        name: String,
    },
    UndeclaredTensor {
        name: String,
    },
    EntryDisagreement {
        name: String,
    },
    UnclaimedEntry {
        declared: usize,
        claimed: usize,
    },
    UnexpectedDtype {
        name: String,
        found: Dtype,
    },
    ScaleDtype {
        name: String,
        found: Dtype,
    },
    RetainedTensorQuantized {
        name: String,
    },
    MissingScale {
        name: String,
        scale: String,
    },
    OrphanScale {
        name: String,
    },
    ScaleClaimCount {
        scale: String,
        count: usize,
    },
    WrongGrid {
        name: String,
        scale: String,
        block: [usize; 2],
        want: Vec<usize>,
        found: Vec<usize>,
    },
    LengthDisagreement {
        name: String,
        declared: usize,
        expected: usize,
    },
    LengthOverflow {
        name: String,
    },
    ShapeOverflow {
        shape: Vec<usize>,
    },
    PayloadOverflow,
    OffsetOutOfRange {
        name: String,
        start: usize,
        end: usize,
        limit: usize,
    },
    OverlappingRanges {
        first: String,
        second: String,
    },
    UnknownTensor {
        name: String,
    },
}

impl fmt::Display for LedgerError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io { path, source } => {
                write!(formatter, "cannot read {}: {source}", path.display())
            }
            Self::FileSizeMismatch {
                path,
                expected,
                found,
            } => write!(
                formatter,
                "{} is {found} bytes where its header declares {expected}",
                path.display()
            ),
            Self::HeaderTooLarge { declared } => {
                write!(formatter, "header declares {declared} bytes, over the cap")
            }
            Self::MalformedHeader { message } => write!(formatter, "header is unusable: {message}"),
            Self::UnknownDtype { name, found } => {
                write!(
                    formatter,
                    "{name} has dtype {found}, which this front end cannot read"
                )
            }
            Self::ReversedRange { name } => {
                write!(
                    formatter,
                    "{name} declares a range that ends before it starts"
                )
            }
            Self::DuplicateTensor { name } => write!(formatter, "{name} is declared twice"),
            Self::UndeclaredTensor { name } => {
                write!(formatter, "{name} is in the ledger but not in the header")
            }
            Self::EntryDisagreement { name } => {
                write!(
                    formatter,
                    "{name} disagrees with the header it was built from"
                )
            }
            Self::UnclaimedEntry { declared, claimed } => write!(
                formatter,
                "header declares {declared} tensors but {claimed} were claimed"
            ),
            Self::UnexpectedDtype { name, found } => write!(
                formatter,
                "{name} is {found:?}, which is neither a quantized weight nor bfloat16"
            ),
            Self::ScaleDtype { name, found } => write!(
                formatter,
                "{name} is a scale but is {found:?} rather than float32"
            ),
            Self::RetainedTensorQuantized { name } => write!(
                formatter,
                "{name} is quantized although the configuration retains it"
            ),
            Self::MissingScale { name, scale } => {
                write!(formatter, "{name} is quantized but {scale} is absent")
            }
            Self::OrphanScale { name } => write!(formatter, "{name} is a scale nothing claims"),
            Self::ScaleClaimCount { scale, count } => {
                write!(
                    formatter,
                    "{scale} is claimed by {count} tensors rather than one"
                )
            }
            Self::WrongGrid {
                name,
                scale,
                block,
                want,
                found,
            } => write!(
                formatter,
                "{name} with a {:?} block needs {scale} of shape {want:?}, found {found:?}",
                block
            ),
            Self::LengthDisagreement {
                name,
                declared,
                expected,
            } => write!(
                formatter,
                "{name} declares {declared} bytes but its shape and dtype need {expected}"
            ),
            Self::LengthOverflow { name } => {
                write!(formatter, "{name} byte length overflows")
            }
            Self::ShapeOverflow { shape } => {
                write!(
                    formatter,
                    "shape {shape:?} has an element count that overflows"
                )
            }
            Self::PayloadOverflow => write!(formatter, "payload offset arithmetic overflows"),
            Self::OffsetOutOfRange {
                name,
                start,
                end,
                limit,
            } => write!(
                formatter,
                "{name} spans {start}..{end}, which leaves the {limit}-byte file"
            ),
            Self::OverlappingRanges { first, second } => {
                write!(formatter, "{first} and {second} claim overlapping bytes")
            }
            Self::UnknownTensor { name } => write!(formatter, "{name} is not in the ledger"),
        }
    }
}

impl std::error::Error for LedgerError {}
