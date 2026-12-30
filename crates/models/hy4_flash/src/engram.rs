#![forbid(unsafe_code)]

//! NVMe-streamed BF16 Engram table reader (`O_RDONLY` + `F_NOCACHE` + `F_RDAHEAD = 0` +
//! `pread`), persistent `QD = 16` parallel `pread` pool, bounded host-RAM LRU cache,
//! and multi-layer async prefetch helper.

use std::collections::{BTreeMap, HashMap, VecDeque};
use std::fmt;
use std::fs::File;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::JoinHandle;

#[cfg(unix)]
use std::os::unix::fs::FileExt;

use blocks::gguf::{GgmlType, GgufError, GgufFile, PLE_TENSOR_NAME};

use crate::config::{EngramStoreManifest, Hy4Config, Hy4ConfigError};
use crate::weights::{Dtype, Hy4Weights, InlineEngramEmbedding, TensorMeta};

/// Default persistent NVMe `pread` worker count (`QD = 16` saturates random 192 B NVMe IOPS).
pub const DEFAULT_ENGRAM_PREAD_THREADS: usize = 16;

/// Default host-RAM byte budget (`256 MiB` = `1,398,101` rows of `192 B`) for
/// streaming `Hy4.1-flash-Engram-BF16.gguf` without mapping it into GPU UMA.
pub const DEFAULT_GGUF_ENGRAM_CACHE_BYTES: usize = 256 * 1024 * 1024;

/// Minimum unique cache misses in a synchronous batch (`fetch_rows_into` / `warm_rows`)
/// before fanning out across [`EngramPreadPool`] instead of reading inline.
const MIN_PARALLEL_PREAD_MISSES: usize = 4;

/// Background completion workers in [`EngramPrefetcher`], allowing all four Engram
/// layers to submit and finalize concurrently without serializing behind one thread.
const DEFAULT_PREFETCH_WORKERS: usize = 4;

/// Errors returned by Engram table opening, `pread` slicing, caching, or prefetching.
#[derive(Debug)]
pub enum EngramError {
    /// Manifest validation failure.
    Config(Hy4ConfigError),
    /// Filesystem or `pread` failure.
    Io { path: PathBuf, reason: String },
    /// Referenced Engram layer is absent from `engram-store.json`.
    UnknownLayer { layer: usize },
    /// Table index is out of bounds for the configured source.
    InvalidTableIndex { index: usize, count: usize },
    /// Requested row index exceeds table height.
    RowOutOfBounds {
        layer: usize,
        row: u64,
        num_rows: u64,
    },
    /// Backing file is shorter than `offset + num_rows * row_bytes`.
    FileTooShort {
        path: PathBuf,
        expected_end: u64,
        file_len: u64,
    },
    /// Caller buffer length disagrees with row byte width (`dim * 2`).
    LengthMismatch { expected: usize, actual: usize },
    /// External Engram GGUF shard has wrong tensor shape, dtype, or truncated payload.
    InvalidShape { path: PathBuf, reason: String },
    /// Background prefetcher worker has shut down.
    PrefetchClosed,
}

impl From<Hy4ConfigError> for EngramError {
    fn from(err: Hy4ConfigError) -> Self {
        Self::Config(err)
    }
}

impl fmt::Display for EngramError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Config(err) => fmt::Display::fmt(err, formatter),
            Self::Io { path, reason } => write!(formatter, "{}: {reason}", path.display()),
            Self::UnknownLayer { layer } => write!(formatter, "unknown engram layer {layer}"),
            Self::InvalidTableIndex { index, count } => {
                write!(
                    formatter,
                    "engram table index {index} out of bounds 0..{count}"
                )
            }
            Self::RowOutOfBounds {
                layer,
                row,
                num_rows,
            } => write!(
                formatter,
                "engram row {row} out of bounds 0..{num_rows} for layer {layer}"
            ),
            Self::FileTooShort {
                path,
                expected_end,
                file_len,
            } => write!(
                formatter,
                "{}: file length {file_len} is smaller than required end offset {expected_end}",
                path.display()
            ),
            Self::LengthMismatch { expected, actual } => {
                write!(
                    formatter,
                    "engram buffer length mismatch: expected {expected}, got {actual}"
                )
            }
            Self::InvalidShape { path, reason } => {
                write!(
                    formatter,
                    "{}: invalid Engram table shape/layout: {reason}",
                    path.display()
                )
            }
            Self::PrefetchClosed => formatter.write_str("engram prefetcher worker has stopped"),
        }
    }
}

impl std::error::Error for EngramError {}

/// Abstract row-level reader for external Engram embedding tables.
///
/// Direct BF16 safetensors `pread` ([`NvmeEngramSource`]) implements this trait
/// now while keeping optional future quantized Engram formats additive.
pub trait EngramRowSource: Send + Sync {
    /// Number of declared Engram tables.
    fn table_count(&self) -> usize;

    /// Transformer layer ID bound to `table_index`.
    fn table_layer(&self, table_index: usize) -> Result<usize, EngramError>;

    /// Embedding vector width (`dim`, e.g. `96`) for `table_index`.
    fn table_dim(&self, table_index: usize) -> Result<usize, EngramError>;

    /// Total row count in `table_index`.
    fn table_rows(&self, table_index: usize) -> Result<u64, EngramError>;

    /// Encoded byte width per row (`192` bytes for BF16 `dim = 96`).
    fn row_bytes(&self, table_index: usize) -> Result<usize, EngramError>;

    /// Read one row into `dst` (which must have length `row_bytes(table_index)`).
    fn read_row_raw(&self, table_index: usize, row: u64, dst: &mut [u8])
        -> Result<(), EngramError>;
}

struct OpenedEngramTable {
    layer: usize,
    dim: usize,
    num_rows: u64,
    row_bytes: usize,
    base_offset: u64,
    path: PathBuf,
    file: File,
}

/// Page-cache-bypassing NVMe `pread` reader for `engrams/*.safetensors` BF16 slices.
pub struct NvmeEngramSource {
    tables: Vec<OpenedEngramTable>,
}

impl NvmeEngramSource {
    /// Open all tables declared in `manifest` under `checkpoint_dir` with
    /// `O_RDONLY`, `F_NOCACHE`, and `F_RDAHEAD = 0` on macOS.
    pub fn open(
        checkpoint_dir: &Path,
        manifest: &EngramStoreManifest,
    ) -> Result<Self, EngramError> {
        manifest.validate()?;
        let root = checkpoint_dir.join(&manifest.source_root);
        let mut tables = Vec::with_capacity(manifest.tables.len());
        for entry in &manifest.tables {
            let path = root.join(&entry.weight.file);
            let meta = std::fs::metadata(&path).map_err(|err| EngramError::Io {
                path: path.clone(),
                reason: err.to_string(),
            })?;
            if !meta.is_file() {
                return Err(EngramError::Io {
                    path,
                    reason: "engram table path is not a regular file".to_string(),
                });
            }
            let file_len = meta.len();
            let num_rows = u64::try_from(entry.weight.shape[0]).map_err(|_| EngramError::Io {
                path: path.clone(),
                reason: "row count overflows u64".to_string(),
            })?;
            let row_bytes = entry.dim.checked_mul(2).ok_or_else(|| EngramError::Io {
                path: path.clone(),
                reason: "row_bytes overflows usize".to_string(),
            })?;
            let payload_bytes =
                num_rows
                    .checked_mul(row_bytes as u64)
                    .ok_or_else(|| EngramError::Io {
                        path: path.clone(),
                        reason: "engram payload bytes overflow u64".to_string(),
                    })?;
            let expected_end = entry
                .weight
                .offset
                .checked_add(payload_bytes)
                .ok_or_else(|| EngramError::Io {
                    path: path.clone(),
                    reason: "engram end offset overflows u64".to_string(),
                })?;
            if file_len < expected_end {
                return Err(EngramError::FileTooShort {
                    path,
                    expected_end,
                    file_len,
                });
            }
            let file =
                crate::mmap::open_nocache_readonly(&path).map_err(|err| EngramError::Io {
                    path: path.clone(),
                    reason: err.to_string(),
                })?;
            tables.push(OpenedEngramTable {
                layer: entry.layer,
                dim: entry.dim,
                num_rows,
                row_bytes,
                base_offset: entry.weight.offset,
                path,
                file,
            });
        }
        Ok(Self { tables })
    }

    /// Open inline BF16 Engram tables indexed directly in `model.safetensors.index.json`
    /// (`model.layers.{L}.engram_layer.multi_head_embedding.embedding.weight`).
    pub fn open_inline_bf16(entries: &[(usize, PathBuf, TensorMeta)]) -> Result<Self, EngramError> {
        let mut tables = Vec::with_capacity(entries.len());
        for (layer, path, meta) in entries {
            if meta.dtype != Dtype::Bf16 || meta.shape.len() != 2 {
                return Err(EngramError::Io {
                    path: path.clone(),
                    reason: format!(
                        "inline BF16 engram table '{}' has invalid dtype/shape {:?} {:?}",
                        meta.name, meta.dtype, meta.shape
                    ),
                });
            }
            let num_rows = u64::try_from(meta.shape[0]).map_err(|_| EngramError::Io {
                path: path.clone(),
                reason: "row count overflows u64".to_string(),
            })?;
            let dim = meta.shape[1];
            let row_bytes = dim.checked_mul(2).ok_or_else(|| EngramError::Io {
                path: path.clone(),
                reason: "row_bytes overflows usize".to_string(),
            })?;
            let file_len = std::fs::metadata(path)
                .map_err(|err| EngramError::Io {
                    path: path.clone(),
                    reason: err.to_string(),
                })?
                .len();
            let expected_end = meta
                .file_offset
                .checked_add(num_rows.saturating_mul(row_bytes as u64))
                .ok_or_else(|| EngramError::Io {
                    path: path.clone(),
                    reason: "engram end offset overflows u64".to_string(),
                })?;
            if file_len < expected_end {
                return Err(EngramError::FileTooShort {
                    path: path.clone(),
                    expected_end,
                    file_len,
                });
            }
            let file = crate::mmap::open_nocache_readonly(path).map_err(|err| EngramError::Io {
                path: path.clone(),
                reason: err.to_string(),
            })?;
            tables.push(OpenedEngramTable {
                layer: *layer,
                dim,
                num_rows,
                row_bytes,
                base_offset: meta.file_offset,
                path: path.clone(),
                file,
            });
        }
        Ok(Self { tables })
    }

    fn table(&self, table_index: usize) -> Result<&OpenedEngramTable, EngramError> {
        self.tables
            .get(table_index)
            .ok_or(EngramError::InvalidTableIndex {
                index: table_index,
                count: self.tables.len(),
            })
    }
}

impl EngramRowSource for NvmeEngramSource {
    fn table_count(&self) -> usize {
        self.tables.len()
    }

    fn table_layer(&self, table_index: usize) -> Result<usize, EngramError> {
        Ok(self.table(table_index)?.layer)
    }

    fn table_dim(&self, table_index: usize) -> Result<usize, EngramError> {
        Ok(self.table(table_index)?.dim)
    }

    fn table_rows(&self, table_index: usize) -> Result<u64, EngramError> {
        Ok(self.table(table_index)?.num_rows)
    }

    fn row_bytes(&self, table_index: usize) -> Result<usize, EngramError> {
        Ok(self.table(table_index)?.row_bytes)
    }

    fn read_row_raw(
        &self,
        table_index: usize,
        row: u64,
        dst: &mut [u8],
    ) -> Result<(), EngramError> {
        let table = self.table(table_index)?;
        if dst.len() != table.row_bytes {
            return Err(EngramError::LengthMismatch {
                expected: table.row_bytes,
                actual: dst.len(),
            });
        }
        if row >= table.num_rows {
            return Err(EngramError::RowOutOfBounds {
                layer: table.layer,
                row,
                num_rows: table.num_rows,
            });
        }
        let rel = row
            .checked_mul(table.row_bytes as u64)
            .and_then(|off| table.base_offset.checked_add(off))
            .ok_or(EngramError::RowOutOfBounds {
                layer: table.layer,
                row,
                num_rows: table.num_rows,
            })?;
        #[cfg(unix)]
        table
            .file
            .read_exact_at(dst, rel)
            .map_err(|err| EngramError::Io {
                path: table.path.clone(),
                reason: err.to_string(),
            })?;
        #[cfg(not(unix))]
        {
            let _ = rel;
            return Err(EngramError::Io {
                path: table.path.clone(),
                reason: "NvmeEngramSource requires Unix FileExt::read_exact_at".to_string(),
            });
        }
        Ok(())
    }
}

/// Page-cache-bypassing NVMe `pread` reader for external GGUF `BF16` Engram
/// (`Hy4.1-flash-Engram-BF16.gguf`, `per_layer_token_embd.weight` `[row_dim, num_rows]`).
///
/// Opens independent `O_RDONLY` + `F_NOCACHE` + `F_RDAHEAD = 0` file descriptors
/// with zero `mmap` and zero GPU UMA mapping.
pub struct GgufBf16EngramSource {
    layers: Vec<usize>,
    row_dim: usize,
    row_bytes: usize,
    num_rows: u64,
    base_byte_offset: u64,
    path: PathBuf,
    files: Vec<File>,
    fd_cursor: AtomicUsize,
}

impl GgufBf16EngramSource {
    /// Open and validate `per_layer_token_embd.weight` inside an external `BF16`
    /// Engram GGUF file without mapping it into virtual memory or GPU UMA.
    pub fn open(
        path: &Path,
        layers_0based: &[usize],
        row_dim: usize,
        required_rows: u64,
    ) -> Result<Self, EngramError> {
        if layers_0based.is_empty() {
            return Err(EngramError::InvalidShape {
                path: path.to_path_buf(),
                reason: "layers_0based must not be empty".to_string(),
            });
        }
        if row_dim == 0 {
            return Err(EngramError::InvalidShape {
                path: path.to_path_buf(),
                reason: "row_dim must be non-zero".to_string(),
            });
        }
        let file = GgufFile::open(path).map_err(|err| match err {
            GgufError::Io { message, .. } => EngramError::Io {
                path: path.to_path_buf(),
                reason: message,
            },
            other => EngramError::InvalidShape {
                path: path.to_path_buf(),
                reason: other.to_string(),
            },
        })?;
        let tensor = file
            .tensor(PLE_TENSOR_NAME)
            .ok_or_else(|| EngramError::InvalidShape {
                path: path.to_path_buf(),
                reason: format!("missing required tensor '{PLE_TENSOR_NAME}'"),
            })?;
        if tensor.ggml_type != GgmlType::Bf16 {
            return Err(EngramError::InvalidShape {
                path: path.to_path_buf(),
                reason: format!(
                    "expected BF16 '{PLE_TENSOR_NAME}', got {}",
                    tensor.ggml_type
                ),
            });
        }
        if tensor.dims.len() != 2 || tensor.dims[0] != row_dim as u64 {
            return Err(EngramError::InvalidShape {
                path: path.to_path_buf(),
                reason: format!(
                    "expected 2D dims [{row_dim}, >= {required_rows}], got {:?}",
                    tensor.dims
                ),
            });
        }
        let num_rows = tensor.dims[1];
        if num_rows == 0 || num_rows < required_rows {
            return Err(EngramError::InvalidShape {
                path: path.to_path_buf(),
                reason: format!(
                    "table height {num_rows} is smaller than required_rows {required_rows}"
                ),
            });
        }
        let row_bytes = row_dim
            .checked_mul(2)
            .ok_or_else(|| EngramError::InvalidShape {
                path: path.to_path_buf(),
                reason: "row_bytes overflows usize".to_string(),
            })?;
        let payload_bytes =
            num_rows
                .checked_mul(row_bytes as u64)
                .ok_or_else(|| EngramError::InvalidShape {
                    path: path.to_path_buf(),
                    reason: "Engram payload size overflows u64".to_string(),
                })?;
        let base_byte_offset = tensor.data_offset;
        let expected_end = base_byte_offset.checked_add(payload_bytes).ok_or_else(|| {
            EngramError::InvalidShape {
                path: path.to_path_buf(),
                reason: "Engram end offset overflows u64".to_string(),
            }
        })?;
        if file.file_len < expected_end {
            return Err(EngramError::InvalidShape {
                path: path.to_path_buf(),
                reason: format!(
                    "truncated Engram shard: file_len {} < required end {expected_end}",
                    file.file_len
                ),
            });
        }

        let mut files = Vec::with_capacity(DEFAULT_ENGRAM_PREAD_THREADS);
        for _ in 0..DEFAULT_ENGRAM_PREAD_THREADS {
            let f = crate::mmap::open_nocache_readonly(path).map_err(|err| EngramError::Io {
                path: path.to_path_buf(),
                reason: err.to_string(),
            })?;
            files.push(f);
        }

        Ok(Self {
            layers: layers_0based.to_vec(),
            row_dim,
            row_bytes,
            num_rows,
            base_byte_offset,
            path: path.to_path_buf(),
            files,
            fd_cursor: AtomicUsize::new(0),
        })
    }

    /// Total external NVMe payload bytes (`num_rows * row_bytes`).
    pub const fn payload_bytes(&self) -> u64 {
        self.num_rows.saturating_mul(self.row_bytes as u64)
    }

    /// Backing file path on disk.
    pub fn path(&self) -> &Path {
        &self.path
    }
}

impl EngramRowSource for GgufBf16EngramSource {
    fn table_count(&self) -> usize {
        self.layers.len()
    }

    fn table_layer(&self, table_index: usize) -> Result<usize, EngramError> {
        self.layers
            .get(table_index)
            .copied()
            .ok_or(EngramError::InvalidTableIndex {
                index: table_index,
                count: self.layers.len(),
            })
    }

    fn table_dim(&self, table_index: usize) -> Result<usize, EngramError> {
        if table_index >= self.layers.len() {
            return Err(EngramError::InvalidTableIndex {
                index: table_index,
                count: self.layers.len(),
            });
        }
        Ok(self.row_dim)
    }

    fn table_rows(&self, table_index: usize) -> Result<u64, EngramError> {
        if table_index >= self.layers.len() {
            return Err(EngramError::InvalidTableIndex {
                index: table_index,
                count: self.layers.len(),
            });
        }
        Ok(self.num_rows)
    }

    fn row_bytes(&self, table_index: usize) -> Result<usize, EngramError> {
        if table_index >= self.layers.len() {
            return Err(EngramError::InvalidTableIndex {
                index: table_index,
                count: self.layers.len(),
            });
        }
        Ok(self.row_bytes)
    }

    fn read_row_raw(
        &self,
        table_index: usize,
        row: u64,
        dst: &mut [u8],
    ) -> Result<(), EngramError> {
        let layer = self.table_layer(table_index)?;
        if dst.len() != self.row_bytes {
            return Err(EngramError::LengthMismatch {
                expected: self.row_bytes,
                actual: dst.len(),
            });
        }
        if row >= self.num_rows {
            return Err(EngramError::RowOutOfBounds {
                layer,
                row,
                num_rows: self.num_rows,
            });
        }
        let rel = row
            .checked_mul(self.row_bytes as u64)
            .and_then(|off| self.base_byte_offset.checked_add(off))
            .ok_or(EngramError::RowOutOfBounds {
                layer,
                row,
                num_rows: self.num_rows,
            })?;
        let slot = self.fd_cursor.fetch_add(1, Ordering::Relaxed) % self.files.len();
        #[cfg(unix)]
        self.files[slot]
            .read_exact_at(dst, rel)
            .map_err(|err| EngramError::Io {
                path: self.path.clone(),
                reason: err.to_string(),
            })?;
        #[cfg(not(unix))]
        {
            let _ = (rel, slot);
            return Err(EngramError::Io {
                path: self.path.clone(),
                reason: "GgufBf16EngramSource requires Unix FileExt::read_exact_at".to_string(),
            });
        }
        Ok(())
    }
}

struct OpenedQuantizedEngramTable {
    layer: usize,
    dim: usize,
    num_rows: u64,
    bits: u32,
    group_size: usize,
    num_groups: usize,
    packed_row_bytes: usize,
    sb_dtype: Dtype,
    sb_row_bytes: usize,
    weight_offset: u64,
    scales_offset: u64,
    biases_offset: u64,
    path: PathBuf,
    file: File,
}

/// Page-cache-bypassing NVMe `pread` reader for inline affine-quantized Engram
/// tables (`model.layers.{L}.engram_layer.multi_head_embedding.embedding.{weight,scales,biases}`)
/// with on-the-fly row dequantization to BF16 (`dim * 2` bytes per row).
pub struct QuantizedAffineEngramSource {
    tables: Vec<OpenedQuantizedEngramTable>,
}

impl QuantizedAffineEngramSource {
    /// Open inline quantized Engram tables backed by safetensors shards using
    /// `O_RDONLY` + `F_NOCACHE` + `F_RDAHEAD = 0`.
    pub fn open(entries: &[InlineEngramEmbedding]) -> Result<Self, EngramError> {
        let mut tables = Vec::with_capacity(entries.len());
        for entry in entries {
            let InlineEngramEmbedding::QuantizedAffine {
                layer,
                path,
                weight,
                scales,
                biases,
                bits,
                group_size,
                dim,
            } = entry
            else {
                return Err(EngramError::Io {
                    path: PathBuf::from("engram"),
                    reason: "QuantizedAffineEngramSource requires quantized inline entries"
                        .to_string(),
                });
            };
            if scales.dtype != biases.dtype
                || !matches!(scales.dtype, Dtype::Bf16 | Dtype::F16 | Dtype::F32)
            {
                return Err(EngramError::Io {
                    path: path.clone(),
                    reason: format!(
                        "unsupported quantized engram scale/bias dtype {:?}/{:?}",
                        scales.dtype, biases.dtype
                    ),
                });
            }
            let num_rows = u64::try_from(weight.shape[0]).map_err(|_| EngramError::Io {
                path: path.clone(),
                reason: "row count overflows u64".to_string(),
            })?;
            let packed_row_bytes = weight.shape[1] * 4;
            let num_groups = scales.shape[1];
            let sb_elem_bytes = match scales.dtype {
                Dtype::Bf16 | Dtype::F16 => 2usize,
                Dtype::F32 => 4usize,
                _ => unreachable!(),
            };
            let sb_row_bytes = num_groups * sb_elem_bytes;
            let file_len = std::fs::metadata(path)
                .map_err(|err| EngramError::Io {
                    path: path.clone(),
                    reason: err.to_string(),
                })?
                .len();
            for (base, span_row) in [
                (weight.file_offset, packed_row_bytes as u64),
                (scales.file_offset, sb_row_bytes as u64),
                (biases.file_offset, sb_row_bytes as u64),
            ] {
                let expected_end = base
                    .checked_add(num_rows.saturating_mul(span_row))
                    .ok_or_else(|| EngramError::Io {
                        path: path.clone(),
                        reason: "quantized engram offset overflow".to_string(),
                    })?;
                if file_len < expected_end {
                    return Err(EngramError::FileTooShort {
                        path: path.clone(),
                        expected_end,
                        file_len,
                    });
                }
            }
            let file = crate::mmap::open_nocache_readonly(path).map_err(|err| EngramError::Io {
                path: path.clone(),
                reason: err.to_string(),
            })?;
            tables.push(OpenedQuantizedEngramTable {
                layer: *layer,
                dim: *dim,
                num_rows,
                bits: *bits,
                group_size: *group_size,
                num_groups,
                packed_row_bytes,
                sb_dtype: scales.dtype,
                sb_row_bytes,
                weight_offset: weight.file_offset,
                scales_offset: scales.file_offset,
                biases_offset: biases.file_offset,
                path: path.clone(),
                file,
            });
        }
        Ok(Self { tables })
    }

    fn table(&self, table_index: usize) -> Result<&OpenedQuantizedEngramTable, EngramError> {
        self.tables
            .get(table_index)
            .ok_or(EngramError::InvalidTableIndex {
                index: table_index,
                count: self.tables.len(),
            })
    }
}

fn decode_scalar(dtype: Dtype, bytes: &[u8]) -> f32 {
    match dtype {
        Dtype::Bf16 => {
            let bits = u16::from_le_bytes([bytes[0], bytes[1]]);
            f32::from_bits(u32::from(bits) << 16)
        }
        Dtype::F32 => f32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]),
        Dtype::F16 => {
            let h = u16::from_le_bytes([bytes[0], bytes[1]]);
            let sign = u32::from((h >> 15) & 1) << 31;
            let exp = u32::from((h >> 10) & 0x1F);
            let frac = u32::from(h & 0x3FF);
            let bits = if exp == 0 {
                if frac == 0 {
                    sign
                } else {
                    let mut m = frac;
                    let mut e = 127 - 14;
                    while (m & 0x400) == 0 {
                        m <<= 1;
                        e -= 1;
                    }
                    sign | (e << 23) | ((m & 0x3FF) << 13)
                }
            } else if exp == 31 {
                sign | (0xFF << 23) | (frac << 13)
            } else {
                sign | ((exp + 127 - 15) << 23) | (frac << 13)
            };
            f32::from_bits(bits)
        }
        _ => 0.0,
    }
}

fn f32_to_bf16_rne_engram(val: f32) -> u16 {
    let bits = val.to_bits();
    if (bits & 0x7FFF_FFFF) > 0x7F80_0000 {
        return ((bits >> 16) | 0x0040) as u16;
    }
    let lsb = (bits >> 16) & 1;
    let rounded = bits.wrapping_add(0x7FFF + lsb);
    (rounded >> 16) as u16
}

impl EngramRowSource for QuantizedAffineEngramSource {
    fn table_count(&self) -> usize {
        self.tables.len()
    }

    fn table_layer(&self, table_index: usize) -> Result<usize, EngramError> {
        Ok(self.table(table_index)?.layer)
    }

    fn table_dim(&self, table_index: usize) -> Result<usize, EngramError> {
        Ok(self.table(table_index)?.dim)
    }

    fn table_rows(&self, table_index: usize) -> Result<u64, EngramError> {
        Ok(self.table(table_index)?.num_rows)
    }

    fn row_bytes(&self, table_index: usize) -> Result<usize, EngramError> {
        Ok(self.table(table_index)?.dim * 2)
    }

    fn read_row_raw(
        &self,
        table_index: usize,
        row: u64,
        dst: &mut [u8],
    ) -> Result<(), EngramError> {
        let table = self.table(table_index)?;
        let expected_row_bytes = table.dim * 2;
        if dst.len() != expected_row_bytes {
            return Err(EngramError::LengthMismatch {
                expected: expected_row_bytes,
                actual: dst.len(),
            });
        }
        if row >= table.num_rows {
            return Err(EngramError::RowOutOfBounds {
                layer: table.layer,
                row,
                num_rows: table.num_rows,
            });
        }

        let mut packed_buf = vec![0u8; table.packed_row_bytes];
        let mut scales_buf = vec![0u8; table.sb_row_bytes];
        let mut biases_buf = vec![0u8; table.sb_row_bytes];

        let w_off = table.weight_offset + row * (table.packed_row_bytes as u64);
        let s_off = table.scales_offset + row * (table.sb_row_bytes as u64);
        let b_off = table.biases_offset + row * (table.sb_row_bytes as u64);

        #[cfg(unix)]
        {
            table
                .file
                .read_exact_at(&mut packed_buf, w_off)
                .map_err(|err| EngramError::Io {
                    path: table.path.clone(),
                    reason: err.to_string(),
                })?;
            table
                .file
                .read_exact_at(&mut scales_buf, s_off)
                .map_err(|err| EngramError::Io {
                    path: table.path.clone(),
                    reason: err.to_string(),
                })?;
            table
                .file
                .read_exact_at(&mut biases_buf, b_off)
                .map_err(|err| EngramError::Io {
                    path: table.path.clone(),
                    reason: err.to_string(),
                })?;
        }
        #[cfg(not(unix))]
        {
            let _ = (w_off, s_off, b_off);
            return Err(EngramError::Io {
                path: table.path.clone(),
                reason: "QuantizedAffineEngramSource requires Unix FileExt::read_exact_at"
                    .to_string(),
            });
        }

        let sb_stride = table.sb_row_bytes / table.num_groups;
        let vals_per_word = 32 / (table.bits as usize);
        let mask = (1u32 << table.bits) - 1;

        for j in 0..table.dim {
            let word_idx = j / vals_per_word;
            let lane = j % vals_per_word;
            let word = u32::from_le_bytes([
                packed_buf[word_idx * 4],
                packed_buf[word_idx * 4 + 1],
                packed_buf[word_idx * 4 + 2],
                packed_buf[word_idx * 4 + 3],
            ]);
            let q = ((word >> (lane * (table.bits as usize))) & mask) as f32;
            let g = j / table.group_size;
            let scale = decode_scalar(
                table.sb_dtype,
                &scales_buf[g * sb_stride..(g + 1) * sb_stride],
            );
            let bias = decode_scalar(
                table.sb_dtype,
                &biases_buf[g * sb_stride..(g + 1) * sb_stride],
            );
            let bf16 = f32_to_bf16_rne_engram(q * scale + bias).to_le_bytes();
            dst[j * 2] = bf16[0];
            dst[j * 2 + 1] = bf16[1];
        }
        Ok(())
    }
}

/// Statistics from a batch Engram lookup.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct EngramBatchStats {
    pub hits: usize,
    pub misses: usize,
}

/// Cumulative LRU cache telemetry.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct EngramCacheStats {
    pub hits: u64,
    pub misses: u64,
    pub evictions: u64,
    pub len: usize,
    pub capacity: usize,
}

#[derive(Debug)]
struct LruNode {
    key: (usize, u64),
    value: Arc<[u8]>,
    prev: Option<usize>,
    next: Option<usize>,
}

/// Pure safe Rust `O(1)` doubly-linked LRU cache keyed by `(table_index, row)`.
struct EngramLruCache {
    capacity: usize,
    nodes: Vec<Option<LruNode>>,
    free_slots: Vec<usize>,
    index: HashMap<(usize, u64), usize>,
    head: Option<usize>,
    tail: Option<usize>,
    hits: u64,
    misses: u64,
    evictions: u64,
}

impl EngramLruCache {
    fn new(capacity: usize) -> Self {
        Self {
            capacity,
            nodes: Vec::with_capacity(capacity.min(4096)),
            free_slots: Vec::new(),
            index: HashMap::with_capacity(capacity.min(4096)),
            head: None,
            tail: None,
            hits: 0,
            misses: 0,
            evictions: 0,
        }
    }

    fn contains(&self, key: (usize, u64)) -> bool {
        self.index.contains_key(&key)
    }

    fn get(&mut self, key: (usize, u64)) -> Option<Arc<[u8]>> {
        let Some(&slot) = self.index.get(&key) else {
            self.misses += 1;
            return None;
        };
        self.hits += 1;
        self.move_to_front(slot);
        Some(Arc::clone(
            &self.nodes[slot].as_ref().expect("valid slot").value,
        ))
    }

    fn insert(&mut self, key: (usize, u64), value: Arc<[u8]>) {
        if self.capacity == 0 {
            return;
        }
        if let Some(&slot) = self.index.get(&key) {
            if let Some(node) = self.nodes[slot].as_mut() {
                node.value = value;
            }
            self.move_to_front(slot);
            return;
        }
        if self.index.len() >= self.capacity {
            self.evict_tail();
        }
        let slot = if let Some(reused) = self.free_slots.pop() {
            reused
        } else {
            self.nodes.push(None);
            self.nodes.len() - 1
        };
        self.nodes[slot] = Some(LruNode {
            key,
            value,
            prev: None,
            next: self.head,
        });
        if let Some(old_head) = self.head {
            if let Some(node) = self.nodes[old_head].as_mut() {
                node.prev = Some(slot);
            }
        }
        self.head = Some(slot);
        if self.tail.is_none() {
            self.tail = Some(slot);
        }
        self.index.insert(key, slot);
    }

    fn move_to_front(&mut self, slot: usize) {
        if self.head == Some(slot) {
            return;
        }
        let (prev, next) = {
            let node = self.nodes[slot].as_ref().expect("valid slot");
            (node.prev, node.next)
        };
        if let Some(p) = prev {
            if let Some(p_node) = self.nodes[p].as_mut() {
                p_node.next = next;
            }
        }
        if let Some(n) = next {
            if let Some(n_node) = self.nodes[n].as_mut() {
                n_node.prev = prev;
            }
        }
        if self.tail == Some(slot) {
            self.tail = prev;
        }
        if let Some(old_head) = self.head {
            if let Some(h_node) = self.nodes[old_head].as_mut() {
                h_node.prev = Some(slot);
            }
        }
        if let Some(node) = self.nodes[slot].as_mut() {
            node.prev = None;
            node.next = self.head;
        }
        self.head = Some(slot);
        if self.tail.is_none() {
            self.tail = Some(slot);
        }
    }

    fn evict_tail(&mut self) {
        let Some(tail_slot) = self.tail else {
            return;
        };
        let removed = self.nodes[tail_slot].take().expect("valid tail slot");
        self.index.remove(&removed.key);
        self.tail = removed.prev;
        if let Some(new_tail) = self.tail {
            if let Some(t_node) = self.nodes[new_tail].as_mut() {
                t_node.next = None;
            }
        } else {
            self.head = None;
        }
        self.free_slots.push(tail_slot);
        self.evictions += 1;
    }

    fn stats(&self) -> EngramCacheStats {
        EngramCacheStats {
            hits: self.hits,
            misses: self.misses,
            evictions: self.evictions,
            len: self.index.len(),
            capacity: self.capacity,
        }
    }
}

type SharedRowBytes = Arc<[u8]>;
type PreadSlotOutcome = Option<Result<SharedRowBytes, EngramError>>;
type ResolvedRows = Vec<(u64, SharedRowBytes)>;
type ResolvedRowMap = HashMap<u64, SharedRowBytes>;
type TicketOutcome = Option<Result<ResolvedRowMap, EngramError>>;

#[derive(Clone, Copy)]
struct PreadMiss {
    table_idx: usize,
    row: u64,
    row_bytes: usize,
}

struct PreadJob {
    source: Arc<dyn EngramRowSource>,
    misses: Vec<PreadMiss>,
    next_idx: AtomicUsize,
    remaining: AtomicUsize,
    results: Vec<Mutex<PreadSlotOutcome>>,
    done_lock: Mutex<bool>,
    done_cv: Condvar,
}

impl PreadJob {
    fn new(source: Arc<dyn EngramRowSource>, misses: Vec<PreadMiss>) -> Arc<Self> {
        let count = misses.len();
        let mut results = Vec::with_capacity(count);
        for _ in 0..count {
            results.push(Mutex::new(None));
        }
        Arc::new(Self {
            source,
            misses,
            next_idx: AtomicUsize::new(0),
            remaining: AtomicUsize::new(count),
            results,
            done_lock: Mutex::new(count == 0),
            done_cv: Condvar::new(),
        })
    }

    fn execute_index(&self, idx: usize) {
        let miss = self.misses[idx];
        let mut buf = vec![0u8; miss.row_bytes];
        let outcome = self
            .source
            .read_row_raw(miss.table_idx, miss.row, &mut buf)
            .map(|()| SharedRowBytes::from(buf));
        if let Ok(mut slot) = self.results[idx].lock() {
            *slot = Some(outcome);
        }
        if self.remaining.fetch_sub(1, Ordering::AcqRel) == 1 {
            let mut done = self
                .done_lock
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            *done = true;
            self.done_cv.notify_all();
        }
    }

    fn wait_results(&self) -> Result<ResolvedRows, EngramError> {
        let mut done = self
            .done_lock
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        while !*done {
            done = self
                .done_cv
                .wait(done)
                .unwrap_or_else(|poisoned| poisoned.into_inner());
        }
        drop(done);

        let mut resolved = Vec::with_capacity(self.misses.len());
        for (idx, miss) in self.misses.iter().enumerate() {
            let maybe_res = self.results[idx]
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner())
                .take();
            match maybe_res {
                Some(Ok(bytes)) => resolved.push((miss.row, bytes)),
                Some(Err(err)) => return Err(err),
                None => return Err(EngramError::PrefetchClosed),
            }
        }
        Ok(resolved)
    }
}

struct PreadPoolQueue {
    jobs: VecDeque<Arc<PreadJob>>,
    shutdown: bool,
}

struct PreadPoolShared {
    queue: Mutex<PreadPoolQueue>,
    work_cv: Condvar,
}

/// Persistent bounded `pread` worker pool keeping NVMe queue depth continuously
/// saturated (`QD = 16` by default) across concurrent or back-to-back Engram batches.
struct EngramPreadPool {
    target_threads: usize,
    shared: Arc<PreadPoolShared>,
    workers: Mutex<Option<Vec<JoinHandle<()>>>>,
}

impl EngramPreadPool {
    fn new(num_threads: usize, start_eagerly: bool) -> Self {
        let pool = Self {
            target_threads: num_threads.max(1),
            shared: Arc::new(PreadPoolShared {
                queue: Mutex::new(PreadPoolQueue {
                    jobs: VecDeque::new(),
                    shutdown: false,
                }),
                work_cv: Condvar::new(),
            }),
            workers: Mutex::new(None),
        };
        if start_eagerly {
            let _ = pool.ensure_started();
        }
        pool
    }

    fn ensure_started(&self) -> usize {
        let mut guard = self
            .workers
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        if let Some(existing) = guard.as_ref() {
            return existing.len();
        }
        let mut handles = Vec::with_capacity(self.target_threads);
        for idx in 0..self.target_threads {
            let shared = Arc::clone(&self.shared);
            if let Ok(handle) = std::thread::Builder::new()
                .name(format!("hy4-engram-pread-{idx}"))
                .spawn(move || Self::worker_loop(shared))
            {
                handles.push(handle);
            }
        }
        let count = handles.len();
        *guard = Some(handles);
        count
    }

    fn worker_loop(shared: Arc<PreadPoolShared>) {
        loop {
            let claimed = {
                let mut guard = shared
                    .queue
                    .lock()
                    .unwrap_or_else(|poisoned| poisoned.into_inner());
                loop {
                    if let Some(job) = guard.jobs.front() {
                        let idx = job.next_idx.fetch_add(1, Ordering::Relaxed);
                        let len = job.misses.len();
                        if idx < len {
                            let job_clone = Arc::clone(job);
                            if idx + 1 >= len {
                                guard.jobs.pop_front();
                            }
                            break Some((job_clone, idx));
                        }
                        guard.jobs.pop_front();
                    } else if guard.shutdown {
                        break None;
                    } else {
                        guard = shared
                            .work_cv
                            .wait(guard)
                            .unwrap_or_else(|poisoned| poisoned.into_inner());
                    }
                }
            };
            let Some((job, idx)) = claimed else {
                break;
            };
            job.execute_index(idx);
        }
    }

    fn submit(&self, source: Arc<dyn EngramRowSource>, misses: Vec<PreadMiss>) -> Arc<PreadJob> {
        let count = misses.len();
        let job = PreadJob::new(source, misses);
        if count == 0 {
            return job;
        }
        let active_workers = self.ensure_started();
        if active_workers == 0 {
            for idx in 0..count {
                job.execute_index(idx);
            }
            return job;
        }
        let mut guard = self
            .shared
            .queue
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        if guard.shutdown {
            drop(guard);
            for idx in 0..count {
                job.execute_index(idx);
            }
            return job;
        }
        guard.jobs.push_back(Arc::clone(&job));
        drop(guard);
        if count == 1 {
            self.shared.work_cv.notify_one();
        } else {
            self.shared.work_cv.notify_all();
        }
        job
    }

    fn read_misses(
        &self,
        source: Arc<dyn EngramRowSource>,
        misses: Vec<PreadMiss>,
    ) -> Result<ResolvedRows, EngramError> {
        let job = self.submit(source, misses);
        job.wait_results()
    }
}

impl Drop for EngramPreadPool {
    fn drop(&mut self) {
        {
            let mut guard = self
                .shared
                .queue
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            guard.shutdown = true;
        }
        self.shared.work_cv.notify_all();
        if let Some(handles) = self
            .workers
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .take()
        {
            for handle in handles {
                let _ = handle.join();
            }
        }
    }
}

fn read_misses_inline(
    source: &dyn EngramRowSource,
    misses: &[PreadMiss],
) -> Result<ResolvedRows, EngramError> {
    let mut resolved = Vec::with_capacity(misses.len());
    for miss in misses {
        let mut buf = vec![0u8; miss.row_bytes];
        source.read_row_raw(miss.table_idx, miss.row, &mut buf)?;
        resolved.push((miss.row, Arc::from(buf)));
    }
    Ok(resolved)
}

/// Thread-safe Engram row store backed by an [`EngramRowSource`], a persistent
/// parallel `pread` pool, and a bounded host-RAM LRU cache.
pub struct EngramStore {
    source: Arc<dyn EngramRowSource>,
    layer_to_table: BTreeMap<usize, usize>,
    cache: Mutex<EngramLruCache>,
    pool: EngramPreadPool,
}

impl EngramStore {
    /// Open an NVMe-backed [`EngramStore`] from `checkpoint_dir` + `manifest`
    /// with [`DEFAULT_ENGRAM_PREAD_THREADS`] (`16`) persistent `pread` workers.
    pub fn open(
        checkpoint_dir: &Path,
        manifest: &EngramStoreManifest,
        cache_capacity_rows: usize,
    ) -> Result<Self, EngramError> {
        let source = Arc::new(NvmeEngramSource::open(checkpoint_dir, manifest)?);
        Self::build_internal(
            source,
            cache_capacity_rows,
            DEFAULT_ENGRAM_PREAD_THREADS,
            true,
        )
    }

    /// Auto-discover and open an NVMe-backed [`EngramStore`] for `checkpoint_dir`:
    ///
    /// 1. External manifest (`engram-store.json` or `engram_storage.manifest`),
    /// 2. Inline safetensors tables indexed in `model.safetensors.index.json`
    ///    (`model.layers.{L}.engram_layer.multi_head_embedding.embedding.*`),
    ///    supporting both BF16 and affine quantized (`Q4`/`Q8`) layouts.
    pub fn open_auto(
        checkpoint_dir: &Path,
        config: &Hy4Config,
        weights: &Hy4Weights,
        cache_capacity_rows: Option<usize>,
        default_cache_rows: usize,
    ) -> Result<Self, EngramError> {
        let manifest_rel = config
            .text
            .engram_storage
            .as_ref()
            .map_or("engram-store.json", |s| s.manifest.as_str());
        let manifest_path = checkpoint_dir.join(manifest_rel);
        if manifest_path.is_file() {
            let manifest = EngramStoreManifest::from_file(&manifest_path)?;
            let cfg_rows = config
                .text
                .engram_storage
                .as_ref()
                .map_or(0, |s| s.cache_rows)
                .max(manifest.cache_rows);
            let effective_rows = cache_capacity_rows.unwrap_or(if cfg_rows > 0 {
                cfg_rows
            } else {
                default_cache_rows
            });
            return Self::open(checkpoint_dir, &manifest, effective_rows);
        }

        let effective_rows = cache_capacity_rows.unwrap_or(default_cache_rows);
        let expected_dim = config.text.engram_n_embed_per_ngram.unwrap_or(768)
            / config.text.engram_n_head_per_ngram.unwrap_or(8).max(1);

        let mut bf16_entries = Vec::new();
        let mut quant_entries = Vec::new();
        for &declared_id in &config.text.engram_layer_ids {
            // Mirror `Hy4Weights::resolve_engram_layer`: checkpoints declare
            // 1-indexed `engram_layer_ids: [2, 12, 22, 32]` while storing
            // safetensors under 0-indexed `layers.{1, 11, 21, 31}.engram_layer.*`.
            let candidates: Vec<usize> = if declared_id > 0 {
                vec![declared_id - 1, declared_id]
            } else {
                vec![0]
            };
            let mut found = None;
            for cand in candidates {
                if let Some(entry) = weights
                    .resolve_inline_engram_embedding(cand, expected_dim)
                    .map_err(|err| EngramError::Io {
                        path: checkpoint_dir.to_path_buf(),
                        reason: err.to_string(),
                    })?
                {
                    found = Some(entry);
                    break;
                }
            }
            match found {
                Some(InlineEngramEmbedding::Bf16 {
                    layer,
                    path,
                    weight,
                }) => bf16_entries.push((layer, path, weight)),
                Some(entry @ InlineEngramEmbedding::QuantizedAffine { .. }) => {
                    quant_entries.push(entry);
                }
                None => {
                    // Fall back to returning the standard missing-manifest error so
                    // error messages stay consistent when neither layout is present.
                    let _ = EngramStoreManifest::from_file(&manifest_path)?;
                    return Err(EngramError::UnknownLayer { layer: declared_id });
                }
            }
        }

        let source: Arc<dyn EngramRowSource> =
            if !quant_entries.is_empty() && bf16_entries.is_empty() {
                Arc::new(QuantizedAffineEngramSource::open(&quant_entries)?)
            } else if !bf16_entries.is_empty() && quant_entries.is_empty() {
                Arc::new(NvmeEngramSource::open_inline_bf16(&bf16_entries)?)
            } else {
                return Err(EngramError::Io {
                    path: checkpoint_dir.to_path_buf(),
                    reason: "mixed BF16 and quantized inline Engram tables are not supported"
                        .to_string(),
                });
            };

        Self::build_internal(source, effective_rows, DEFAULT_ENGRAM_PREAD_THREADS, true)
    }

    /// Open an external `BF16` Engram GGUF shard (`Hy4.1-flash-Engram-BF16.gguf`)
    /// using `F_NOCACHE` `pread` and a host-RAM cache bounded by `cache_budget_bytes`
    /// (`0 B` GPU UMA).
    pub fn open_gguf_bf16(
        path: &Path,
        layers_0based: &[usize],
        row_dim: usize,
        required_rows: u64,
        cache_budget_bytes: usize,
    ) -> Result<Self, EngramError> {
        let source = Arc::new(GgufBf16EngramSource::open(
            path,
            layers_0based,
            row_dim,
            required_rows,
        )?);
        let row_bytes = row_dim
            .checked_mul(2)
            .ok_or_else(|| EngramError::InvalidShape {
                path: path.to_path_buf(),
                reason: "row_bytes overflows usize".to_string(),
            })?;
        let max_cached_rows = cache_budget_bytes / row_bytes.max(1);
        Self::build_internal(source, max_cached_rows, DEFAULT_ENGRAM_PREAD_THREADS, true)
    }

    /// Construct an [`EngramStore`] around any [`EngramRowSource`] implementation
    /// using [`DEFAULT_ENGRAM_PREAD_THREADS`] (`16`) parallel `pread` workers.
    pub fn with_source(
        source: Arc<dyn EngramRowSource>,
        cache_capacity_rows: usize,
    ) -> Result<Self, EngramError> {
        Self::build_internal(
            source,
            cache_capacity_rows,
            DEFAULT_ENGRAM_PREAD_THREADS,
            false,
        )
    }

    /// Construct an [`EngramStore`] with an explicit parallel `pread` worker count.
    pub fn with_source_and_threads(
        source: Arc<dyn EngramRowSource>,
        cache_capacity_rows: usize,
        pread_threads: usize,
    ) -> Result<Self, EngramError> {
        Self::build_internal(source, cache_capacity_rows, pread_threads, false)
    }

    fn build_internal(
        source: Arc<dyn EngramRowSource>,
        cache_capacity_rows: usize,
        pread_threads: usize,
        start_eagerly: bool,
    ) -> Result<Self, EngramError> {
        let mut layer_to_table = BTreeMap::new();
        for idx in 0..source.table_count() {
            let layer = source.table_layer(idx)?;
            layer_to_table.insert(layer, idx);
        }
        Ok(Self {
            source,
            layer_to_table,
            cache: Mutex::new(EngramLruCache::new(cache_capacity_rows)),
            pool: EngramPreadPool::new(pread_threads, start_eagerly),
        })
    }

    fn table_index_for_layer(&self, layer: usize) -> Result<usize, EngramError> {
        self.layer_to_table
            .get(&layer)
            .copied()
            .ok_or(EngramError::UnknownLayer { layer })
    }

    /// Embedding width (`dim`) for `layer`.
    pub fn layer_dim(&self, layer: usize) -> Result<usize, EngramError> {
        let idx = self.table_index_for_layer(layer)?;
        self.source.table_dim(idx)
    }

    /// Encoded byte width per row (`192` bytes for BF16 `dim = 96`) for `layer`.
    pub fn layer_row_bytes(&self, layer: usize) -> Result<usize, EngramError> {
        let idx = self.table_index_for_layer(layer)?;
        self.source.row_bytes(idx)
    }

    /// Total rows stored for `layer`.
    pub fn layer_num_rows(&self, layer: usize) -> Result<u64, EngramError> {
        let idx = self.table_index_for_layer(layer)?;
        self.source.table_rows(idx)
    }

    /// Check whether `(layer, row)` is currently resident in the host-RAM LRU cache.
    pub fn contains_cached(&self, layer: usize, row: u64) -> bool {
        let Ok(idx) = self.table_index_for_layer(layer) else {
            return false;
        };
        self.cache
            .lock()
            .map(|guard| guard.contains((idx, row)))
            .unwrap_or(false)
    }

    /// Snapshot cumulative LRU cache metrics.
    pub fn cache_stats(&self) -> EngramCacheStats {
        self.cache
            .lock()
            .map(|guard| guard.stats())
            .unwrap_or_default()
    }

    /// Fetch raw encoded row bytes (`dim * 2` for BF16) for `(layer, row)`,
    /// checking the bounded LRU cache before issuing `pread`.
    pub fn fetch_row_bytes(&self, layer: usize, row: u64) -> Result<Vec<u8>, EngramError> {
        let table_idx = self.table_index_for_layer(layer)?;
        let row_bytes = self.source.row_bytes(table_idx)?;
        if let Ok(mut guard) = self.cache.lock() {
            if let Some(hit) = guard.get((table_idx, row)) {
                return Ok(hit.to_vec());
            }
        }
        let mut buf = vec![0u8; row_bytes];
        self.source.read_row_raw(table_idx, row, &mut buf)?;
        if let Ok(mut guard) = self.cache.lock() {
            guard.insert((table_idx, row), Arc::from(buf.as_slice()));
        }
        Ok(buf)
    }

    /// Fetch a batch of rows for `layer` tightly packed into `dst`
    /// (`dst.len() == rows.len() * layer_row_bytes(layer)`).
    ///
    /// Deduplicates intra-batch misses so each unique `(table_idx, row)` is read
    /// from NVMe at most once, fans out across the persistent `QD = 16` pool when
    /// `unique_misses >= 4`, inserts all newly read rows into the LRU cache in a
    /// single lock acquisition, and scatters them into `dst`.
    pub fn fetch_rows_into(
        &self,
        layer: usize,
        rows: &[u64],
        dst: &mut [u8],
    ) -> Result<EngramBatchStats, EngramError> {
        let table_idx = self.table_index_for_layer(layer)?;
        let row_bytes = self.source.row_bytes(table_idx)?;
        let expected = rows
            .len()
            .checked_mul(row_bytes)
            .ok_or(EngramError::LengthMismatch {
                expected: usize::MAX,
                actual: dst.len(),
            })?;
        if dst.len() != expected {
            return Err(EngramError::LengthMismatch {
                expected,
                actual: dst.len(),
            });
        }
        if rows.is_empty() {
            return Ok(EngramBatchStats::default());
        }

        let mut stats = EngramBatchStats::default();
        let mut miss_index_by_row: HashMap<u64, usize> = HashMap::new();
        let mut unique_misses: Vec<PreadMiss> = Vec::new();
        let mut pending_scatter: Vec<(usize, usize)> = Vec::new();

        {
            let mut guard = self
                .cache
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            for (pos, &row) in rows.iter().enumerate() {
                if let Some(&miss_idx) = miss_index_by_row.get(&row) {
                    stats.hits += 1;
                    guard.hits += 1;
                    pending_scatter.push((pos, miss_idx));
                    continue;
                }
                if let Some(hit) = guard.get((table_idx, row)) {
                    dst[pos * row_bytes..(pos + 1) * row_bytes].copy_from_slice(&hit);
                    stats.hits += 1;
                } else {
                    let miss_idx = unique_misses.len();
                    miss_index_by_row.insert(row, miss_idx);
                    unique_misses.push(PreadMiss {
                        table_idx,
                        row,
                        row_bytes,
                    });
                    pending_scatter.push((pos, miss_idx));
                    stats.misses += 1;
                }
            }
        }

        if unique_misses.is_empty() {
            return Ok(stats);
        }

        let fetched = if unique_misses.len() >= MIN_PARALLEL_PREAD_MISSES {
            self.pool
                .read_misses(Arc::clone(&self.source), unique_misses)?
        } else {
            read_misses_inline(&*self.source, &unique_misses)?
        };

        for (pos, miss_idx) in pending_scatter {
            dst[pos * row_bytes..(pos + 1) * row_bytes].copy_from_slice(&fetched[miss_idx].1);
        }

        {
            let mut guard = self
                .cache
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            for (row, bytes) in fetched {
                guard.insert((table_idx, row), bytes);
            }
        }

        Ok(stats)
    }

    /// Fetch one row for `(layer, row)` and decode its BF16 payload into `dst` (`f32`).
    pub fn fetch_row_f32(
        &self,
        layer: usize,
        row: u64,
        dst: &mut [f32],
    ) -> Result<(), EngramError> {
        let dim = self.layer_dim(layer)?;
        if dst.len() != dim {
            return Err(EngramError::LengthMismatch {
                expected: dim,
                actual: dst.len(),
            });
        }
        let raw = self.fetch_row_bytes(layer, row)?;
        for (out, chunk) in dst.iter_mut().zip(raw.as_chunks::<2>().0) {
            let bits = u16::from_le_bytes(*chunk);
            *out = f32::from_bits(u32::from(bits) << 16);
        }
        Ok(())
    }

    /// Warm `(layer, row)` entries into the bounded LRU cache without copying out.
    ///
    /// Deduplicates intra-batch misses, dispatches across the `QD = 16` pool when
    /// `unique_misses >= 4`, and inserts all newly read rows under one lock acquisition.
    pub fn warm_rows(&self, layer: usize, rows: &[u64]) -> Result<EngramBatchStats, EngramError> {
        let table_idx = self.table_index_for_layer(layer)?;
        let row_bytes = self.source.row_bytes(table_idx)?;
        if rows.is_empty() {
            return Ok(EngramBatchStats::default());
        }

        let mut stats = EngramBatchStats::default();
        let mut miss_set: HashMap<u64, ()> = HashMap::new();
        let mut unique_misses: Vec<PreadMiss> = Vec::new();

        {
            let mut guard = self
                .cache
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            for &row in rows {
                if miss_set.contains_key(&row) {
                    stats.hits += 1;
                    guard.hits += 1;
                    continue;
                }
                if guard.get((table_idx, row)).is_some() {
                    stats.hits += 1;
                } else {
                    miss_set.insert(row, ());
                    unique_misses.push(PreadMiss {
                        table_idx,
                        row,
                        row_bytes,
                    });
                    stats.misses += 1;
                }
            }
        }

        if unique_misses.is_empty() {
            return Ok(stats);
        }

        let fetched = if unique_misses.len() >= MIN_PARALLEL_PREAD_MISSES {
            self.pool
                .read_misses(Arc::clone(&self.source), unique_misses)?
        } else {
            read_misses_inline(&*self.source, &unique_misses)?
        };

        {
            let mut guard = self
                .cache
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            for (row, bytes) in fetched {
                guard.insert((table_idx, row), bytes);
            }
        }

        Ok(stats)
    }

    fn begin_prefetch_batch(
        &self,
        layer: usize,
        rows: &[u64],
        capture_rows: bool,
    ) -> Result<PrefetchBatchStart, EngramError> {
        let table_idx = self.table_index_for_layer(layer)?;
        let row_bytes = self.source.row_bytes(table_idx)?;
        let mut resolved: ResolvedRowMap = if capture_rows {
            HashMap::with_capacity(rows.len())
        } else {
            HashMap::new()
        };
        let mut miss_seen: HashMap<u64, ()> = HashMap::new();
        let mut unique_misses: Vec<PreadMiss> = Vec::new();

        {
            let mut guard = self
                .cache
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            for &row in rows {
                if (capture_rows && resolved.contains_key(&row)) || miss_seen.contains_key(&row) {
                    guard.hits += 1;
                    continue;
                }
                if let Some(hit) = guard.get((table_idx, row)) {
                    if capture_rows {
                        resolved.insert(row, hit);
                    }
                } else {
                    miss_seen.insert(row, ());
                    unique_misses.push(PreadMiss {
                        table_idx,
                        row,
                        row_bytes,
                    });
                }
            }
        }

        if unique_misses.is_empty() {
            return Ok(PrefetchBatchStart {
                table_idx,
                row_bytes,
                resolved,
                job: None,
            });
        }

        let job = self.pool.submit(Arc::clone(&self.source), unique_misses);
        Ok(PrefetchBatchStart {
            table_idx,
            row_bytes,
            resolved,
            job: Some(job),
        })
    }

    fn finish_prefetch_batch(
        &self,
        table_idx: usize,
        mut resolved: ResolvedRowMap,
        capture_rows: bool,
        job: Arc<PreadJob>,
    ) -> Result<ResolvedRowMap, EngramError> {
        let fetched = job.wait_results()?;
        {
            let mut guard = self
                .cache
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            for (row, bytes) in fetched {
                if capture_rows {
                    resolved.insert(row, Arc::clone(&bytes));
                }
                guard.insert((table_idx, row), bytes);
            }
        }
        Ok(resolved)
    }
}

struct PrefetchBatchStart {
    table_idx: usize,
    row_bytes: usize,
    resolved: ResolvedRowMap,
    job: Option<Arc<PreadJob>>,
}

struct TicketShared {
    row_bytes: usize,
    outcome: Mutex<TicketOutcome>,
    done_cv: Condvar,
}

/// Handle to an in-flight per-layer Engram prefetch submitted via
/// [`EngramPrefetcher::prefetch_rows_ticket`].
///
/// Waiting on the ticket blocks only on this specific layer's `pread` completion
/// and scatters the prefetched rows directly into `dst`, preventing duplicate
/// NVMe reads when an early Engram layer executes while later layers are still
/// warming in the background.
pub struct EngramPrefetchTicket {
    shared: Arc<TicketShared>,
}

impl EngramPrefetchTicket {
    fn ready(row_bytes: usize, resolved: HashMap<u64, Arc<[u8]>>) -> Self {
        Self {
            shared: Arc::new(TicketShared {
                row_bytes,
                outcome: Mutex::new(Some(Ok(resolved))),
                done_cv: Condvar::new(),
            }),
        }
    }

    fn pending(row_bytes: usize) -> (Self, Arc<TicketShared>) {
        let shared = Arc::new(TicketShared {
            row_bytes,
            outcome: Mutex::new(None),
            done_cv: Condvar::new(),
        });
        let ticket = Self {
            shared: Arc::clone(&shared),
        };
        (ticket, shared)
    }

    /// Wait for this layer's prefetch to finish and scatter `rows` into `dst`.
    pub fn scatter_into(&self, rows: &[u64], dst: &mut [u8]) -> Result<(), EngramError> {
        let row_bytes = self.shared.row_bytes;
        let expected = rows
            .len()
            .checked_mul(row_bytes)
            .ok_or(EngramError::LengthMismatch {
                expected: usize::MAX,
                actual: dst.len(),
            })?;
        if dst.len() != expected {
            return Err(EngramError::LengthMismatch {
                expected,
                actual: dst.len(),
            });
        }
        let mut guard = self
            .shared
            .outcome
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        while guard.is_none() {
            guard = self
                .shared
                .done_cv
                .wait(guard)
                .unwrap_or_else(|poisoned| poisoned.into_inner());
        }
        match guard.as_ref() {
            Some(Ok(resolved)) => {
                for (pos, row) in rows.iter().enumerate() {
                    let bytes = resolved.get(row).ok_or(EngramError::PrefetchClosed)?;
                    dst[pos * row_bytes..(pos + 1) * row_bytes].copy_from_slice(bytes);
                }
                Ok(())
            }
            Some(Err(_)) => {
                let Some(Err(err)) = guard.replace(Err(EngramError::PrefetchClosed)) else {
                    return Err(EngramError::PrefetchClosed);
                };
                Err(err)
            }
            None => Err(EngramError::PrefetchClosed),
        }
    }
}

struct PrefetchJob {
    table_idx: usize,
    resolved: HashMap<u64, Arc<[u8]>>,
    capture_rows: bool,
    pread_job: Arc<PreadJob>,
    ticket: Option<Arc<TicketShared>>,
}

struct PrefetchQueue {
    jobs: VecDeque<PrefetchJob>,
    in_flight: usize,
    max_pending: usize,
    closed: bool,
}

struct PrefetchShared {
    store: Arc<EngramStore>,
    queue: Mutex<PrefetchQueue>,
    work_cv: Condvar,
    space_cv: Condvar,
    idle_cv: Condvar,
}

/// Asynchronous multi-worker background prefetcher warming [`EngramStore`]'s LRU
/// cache across all Engram layers concurrently via [`EngramStore`]'s `QD = 16` pool.
pub struct EngramPrefetcher {
    shared: Arc<PrefetchShared>,
    workers: Vec<JoinHandle<()>>,
}

impl EngramPrefetcher {
    /// Spawn background prefetch completion workers bound to `store`.
    pub fn new(store: Arc<EngramStore>, queue_depth: usize) -> Self {
        let max_pending = queue_depth.max(DEFAULT_PREFETCH_WORKERS);
        let shared = Arc::new(PrefetchShared {
            store,
            queue: Mutex::new(PrefetchQueue {
                jobs: VecDeque::with_capacity(max_pending),
                in_flight: 0,
                max_pending,
                closed: false,
            }),
            work_cv: Condvar::new(),
            space_cv: Condvar::new(),
            idle_cv: Condvar::new(),
        });
        let mut workers = Vec::with_capacity(DEFAULT_PREFETCH_WORKERS);
        for idx in 0..DEFAULT_PREFETCH_WORKERS {
            let worker_shared = Arc::clone(&shared);
            if let Ok(handle) = std::thread::Builder::new()
                .name(format!("hy4-engram-prefetch-{idx}"))
                .spawn(move || Self::worker_loop(worker_shared))
            {
                workers.push(handle);
            }
        }
        Self { shared, workers }
    }

    fn worker_loop(shared: Arc<PrefetchShared>) {
        loop {
            let job = {
                let mut guard = shared
                    .queue
                    .lock()
                    .unwrap_or_else(|poisoned| poisoned.into_inner());
                loop {
                    if let Some(job) = guard.jobs.pop_front() {
                        guard.in_flight += 1;
                        shared.space_cv.notify_one();
                        break Some(job);
                    } else if guard.closed {
                        break None;
                    } else {
                        guard = shared
                            .work_cv
                            .wait(guard)
                            .unwrap_or_else(|poisoned| poisoned.into_inner());
                    }
                }
            };
            let Some(job) = job else {
                break;
            };

            let outcome = shared.store.finish_prefetch_batch(
                job.table_idx,
                job.resolved,
                job.capture_rows,
                job.pread_job,
            );
            if let Some(ticket) = job.ticket {
                let mut t_guard = ticket
                    .outcome
                    .lock()
                    .unwrap_or_else(|poisoned| poisoned.into_inner());
                *t_guard = Some(outcome);
                ticket.done_cv.notify_all();
            }

            let mut guard = shared
                .queue
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            guard.in_flight -= 1;
            if guard.jobs.is_empty() && guard.in_flight == 0 {
                shared.idle_cv.notify_all();
            }
        }
    }

    /// Enqueue a background cache-warming batch for `layer` without waiting.
    ///
    /// Cache misses are immediately submitted to [`EngramStore`]'s persistent
    /// `QD = 16` `pread` pool in caller FIFO order so prefetching all four Engram
    /// layers overlaps across all 16 NVMe threads without serializing behind one worker.
    pub fn prefetch_rows(&self, layer: usize, rows: Vec<u64>) -> Result<(), EngramError> {
        if self.workers.is_empty() {
            return Err(EngramError::PrefetchClosed);
        }
        {
            let guard = self
                .shared
                .queue
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            if guard.closed {
                return Err(EngramError::PrefetchClosed);
            }
        }
        let batch = self
            .shared
            .store
            .begin_prefetch_batch(layer, &rows, false)?;
        let Some(pread_job) = batch.job else {
            return Ok(());
        };
        let mut guard = self
            .shared
            .queue
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        while !guard.closed && guard.jobs.len() >= guard.max_pending {
            guard = self
                .shared
                .space_cv
                .wait(guard)
                .unwrap_or_else(|poisoned| poisoned.into_inner());
        }
        if guard.closed {
            return Err(EngramError::PrefetchClosed);
        }
        guard.jobs.push_back(PrefetchJob {
            table_idx: batch.table_idx,
            resolved: batch.resolved,
            capture_rows: false,
            pread_job,
            ticket: None,
        });
        drop(guard);
        self.shared.work_cv.notify_one();
        Ok(())
    }

    /// Enqueue an asynchronous prefetch batch for `layer` and return an
    /// [`EngramPrefetchTicket`] that scatters the exact prefetched rows into `dst`
    /// once `layer`'s `pread`s finish, preventing duplicate NVMe reads.
    pub fn prefetch_rows_ticket(
        &self,
        layer: usize,
        rows: &[u64],
    ) -> Result<EngramPrefetchTicket, EngramError> {
        if self.workers.is_empty() {
            return Err(EngramError::PrefetchClosed);
        }
        {
            let guard = self
                .shared
                .queue
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            if guard.closed {
                return Err(EngramError::PrefetchClosed);
            }
        }
        let batch = self.shared.store.begin_prefetch_batch(layer, rows, true)?;
        let Some(pread_job) = batch.job else {
            return Ok(EngramPrefetchTicket::ready(batch.row_bytes, batch.resolved));
        };
        let (ticket, ticket_shared) = EngramPrefetchTicket::pending(batch.row_bytes);
        let mut guard = self
            .shared
            .queue
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        while !guard.closed && guard.jobs.len() >= guard.max_pending {
            guard = self
                .shared
                .space_cv
                .wait(guard)
                .unwrap_or_else(|poisoned| poisoned.into_inner());
        }
        if guard.closed {
            return Err(EngramError::PrefetchClosed);
        }
        guard.jobs.push_back(PrefetchJob {
            table_idx: batch.table_idx,
            resolved: batch.resolved,
            capture_rows: true,
            pread_job,
            ticket: Some(ticket_shared),
        });
        drop(guard);
        self.shared.work_cv.notify_one();
        Ok(ticket)
    }

    /// Block until all previously queued prefetch batches have finished warming.
    pub fn flush(&self) -> Result<(), EngramError> {
        if self.workers.is_empty() {
            return Err(EngramError::PrefetchClosed);
        }
        let mut guard = self
            .shared
            .queue
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        if guard.closed {
            return Err(EngramError::PrefetchClosed);
        }
        while !guard.jobs.is_empty() || guard.in_flight > 0 {
            guard = self
                .shared
                .idle_cv
                .wait(guard)
                .unwrap_or_else(|poisoned| poisoned.into_inner());
        }
        Ok(())
    }
}

impl Drop for EngramPrefetcher {
    fn drop(&mut self) {
        {
            let mut guard = self
                .shared
                .queue
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            guard.closed = true;
        }
        self.shared.work_cv.notify_all();
        self.shared.space_cv.notify_all();
        for handle in self.workers.drain(..) {
            let _ = handle.join();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    use std::sync::atomic::AtomicBool;
    use std::sync::Barrier;

    fn build_engram_fixture(
        dir: &Path,
        rows: usize,
        dim: usize,
        offset: u64,
    ) -> EngramStoreManifest {
        let engrams_dir = dir.join("engrams");
        std::fs::create_dir_all(&engrams_dir).unwrap();
        let file_path = engrams_dir.join("table-01.safetensors");
        let mut bytes = vec![0xAAu8; offset as usize];
        for r in 0..rows {
            for c in 0..dim {
                let val = ((r * 131 + c) & 0xffff) as u16;
                bytes.extend_from_slice(&val.to_le_bytes());
            }
        }
        std::fs::write(&file_path, bytes).unwrap();
        EngramStoreManifest::from_json(
            &json!({
                "version": 1,
                "source_root": "engrams",
                "cache_rows": 4,
                "tables": [{
                    "layer": 1,
                    "dim": dim,
                    "weight": {
                        "file": "table-01.safetensors",
                        "offset": offset,
                        "dtype": "BF16",
                        "shape": [rows, dim]
                    }
                }]
            })
            .to_string(),
        )
        .unwrap()
    }

    struct CountingEngramSource {
        layers: Vec<usize>,
        dim: usize,
        num_rows: u64,
        read_calls: AtomicUsize,
        in_flight: AtomicUsize,
        max_in_flight: AtomicUsize,
        barrier_armed: AtomicBool,
        barrier: Option<Arc<Barrier>>,
    }

    impl CountingEngramSource {
        fn new(
            layers: Vec<usize>,
            dim: usize,
            num_rows: u64,
            barrier: Option<Arc<Barrier>>,
            armed: bool,
        ) -> Self {
            Self {
                layers,
                dim,
                num_rows,
                read_calls: AtomicUsize::new(0),
                in_flight: AtomicUsize::new(0),
                max_in_flight: AtomicUsize::new(0),
                barrier_armed: AtomicBool::new(armed),
                barrier,
            }
        }

        fn expected_u16(table_index: usize, row: u64, col: usize) -> u16 {
            (((table_index as u64) * 997 + row * 131 + (col as u64)) & 0xffff) as u16
        }
    }

    impl EngramRowSource for CountingEngramSource {
        fn table_count(&self) -> usize {
            self.layers.len()
        }

        fn table_layer(&self, table_index: usize) -> Result<usize, EngramError> {
            self.layers
                .get(table_index)
                .copied()
                .ok_or(EngramError::InvalidTableIndex {
                    index: table_index,
                    count: self.layers.len(),
                })
        }

        fn table_dim(&self, _table_index: usize) -> Result<usize, EngramError> {
            Ok(self.dim)
        }

        fn table_rows(&self, _table_index: usize) -> Result<u64, EngramError> {
            Ok(self.num_rows)
        }

        fn row_bytes(&self, _table_index: usize) -> Result<usize, EngramError> {
            Ok(self.dim * 2)
        }

        fn read_row_raw(
            &self,
            table_index: usize,
            row: u64,
            dst: &mut [u8],
        ) -> Result<(), EngramError> {
            let layer = self.table_layer(table_index)?;
            if dst.len() != self.dim * 2 {
                return Err(EngramError::LengthMismatch {
                    expected: self.dim * 2,
                    actual: dst.len(),
                });
            }
            if row >= self.num_rows {
                return Err(EngramError::RowOutOfBounds {
                    layer,
                    row,
                    num_rows: self.num_rows,
                });
            }
            self.read_calls.fetch_add(1, Ordering::AcqRel);
            let cur = self.in_flight.fetch_add(1, Ordering::AcqRel) + 1;
            let mut prev = self.max_in_flight.load(Ordering::Acquire);
            while cur > prev {
                match self.max_in_flight.compare_exchange_weak(
                    prev,
                    cur,
                    Ordering::AcqRel,
                    Ordering::Acquire,
                ) {
                    Ok(_) => break,
                    Err(actual) => prev = actual,
                }
            }
            if self.barrier_armed.load(Ordering::Acquire) {
                if let Some(barrier) = &self.barrier {
                    barrier.wait();
                }
            }
            for c in 0..self.dim {
                let bytes = Self::expected_u16(table_index, row, c).to_le_bytes();
                dst[2 * c] = bytes[0];
                dst[2 * c + 1] = bytes[1];
            }
            self.in_flight.fetch_sub(1, Ordering::AcqRel);
            Ok(())
        }
    }

    #[test]
    fn pread_reads_exact_192_byte_rows_and_rejects_oob() {
        let dir = std::env::temp_dir().join(format!("genie-hy4-engram-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let manifest = build_engram_fixture(&dir, 8, 96, 195);

        let store = EngramStore::open(&dir, &manifest, 2).expect("EngramStore opens");
        assert_eq!(store.layer_dim(1).unwrap(), 96);
        assert_eq!(store.layer_row_bytes(1).unwrap(), 192);
        assert_eq!(store.layer_num_rows(1).unwrap(), 8);

        let row5 = store.fetch_row_bytes(1, 5).unwrap();
        assert_eq!(row5.len(), 192);
        for c in 0..96 {
            let got = u16::from_le_bytes([row5[2 * c], row5[2 * c + 1]]);
            assert_eq!(got, ((5 * 131 + c) & 0xffff) as u16);
        }

        // Row 5 hit on second lookup, then capacity=2 eviction check.
        let mut batch = vec![0u8; 192 * 2];
        let stats = store.fetch_rows_into(1, &[5, 2], &mut batch).unwrap();
        assert_eq!(stats, EngramBatchStats { hits: 1, misses: 1 });
        assert!(store.contains_cached(1, 5));
        assert!(store.contains_cached(1, 2));

        // Insert row 7 -> evicts LRU row 5.
        let _ = store.fetch_row_bytes(1, 7).unwrap();
        assert!(!store.contains_cached(1, 5));
        assert!(store.contains_cached(1, 2));
        assert!(store.contains_cached(1, 7));

        // OOB row and unknown layer rejections.
        assert!(matches!(
            store.fetch_row_bytes(1, 8),
            Err(EngramError::RowOutOfBounds {
                layer: 1,
                row: 8,
                num_rows: 8
            })
        ));
        assert!(matches!(
            store.fetch_row_bytes(99, 0),
            Err(EngramError::UnknownLayer { layer: 99 })
        ));
        let mut bad_buf = vec![0u8; 100];
        assert!(matches!(
            store.fetch_rows_into(1, &[0], &mut bad_buf),
            Err(EngramError::LengthMismatch {
                expected: 192,
                actual: 100
            })
        ));

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn rejects_truncated_engram_file_and_supports_async_prefetch() {
        let dir = std::env::temp_dir().join(format!("genie-hy4-engram-pf-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let manifest = build_engram_fixture(&dir, 6, 96, 196);

        let store = Arc::new(EngramStore::open(&dir, &manifest, 4).unwrap());
        let prefetcher = EngramPrefetcher::new(Arc::clone(&store), 4);
        prefetcher.prefetch_rows(1, vec![0, 3, 4]).unwrap();
        prefetcher.flush().unwrap();
        assert!(store.contains_cached(1, 0));
        assert!(store.contains_cached(1, 3));
        assert!(store.contains_cached(1, 4));

        // Truncate backing file -> open must fail with FileTooShort.
        let table_path = dir.join("engrams/table-01.safetensors");
        let truncated = std::fs::read(&table_path).unwrap();
        std::fs::write(&table_path, &truncated[..truncated.len() - 10]).unwrap();
        assert!(matches!(
            EngramStore::open(&dir, &manifest, 4),
            Err(EngramError::FileTooShort { .. })
        ));

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn parallel_qd16_pool_deduplicates_misses_and_preserves_lru() {
        // Prove genuine QD = 16 concurrency via a 16-party barrier inside `read_row_raw`.
        let barrier = Arc::new(Barrier::new(DEFAULT_ENGRAM_PREAD_THREADS));
        let source = Arc::new(CountingEngramSource::new(
            vec![1, 11, 21, 31],
            96,
            256,
            Some(barrier),
            false,
        ));
        let store =
            EngramStore::with_source(Arc::clone(&source) as Arc<dyn EngramRowSource>, 32).unwrap();

        // Warm 2 rows first (`[3, 9]`), then arm the 16-party barrier and request 16 unique
        // misses (`10..26`) WITH duplicates mixed in (`[3, 10, 11, 10, 9, 12..25, 25, 11]`).
        // The 16 unique misses must rendezvous simultaneously on all 16 worker threads
        // (would deadlock if concurrency < 16 or if duplicates consumed extra barrier slots).
        let _ = store.fetch_row_bytes(1, 3).unwrap();
        let _ = store.fetch_row_bytes(1, 9).unwrap();
        assert_eq!(source.read_calls.load(Ordering::Acquire), 2);
        source.barrier_armed.store(true, Ordering::Release);

        let mut query = vec![3u64, 10, 11, 10, 9];
        for r in 12..26 {
            query.push(r);
        }
        query.push(25);
        query.push(11);

        let row_bytes = 192;
        let mut dst = vec![0u8; query.len() * row_bytes];
        let stats = store.fetch_rows_into(1, &query, &mut dst).unwrap();

        // 16 unique misses (`10..26`), 5 hits (`3`, `9`, second `10`, second `25`, second `11`).
        assert_eq!(
            stats,
            EngramBatchStats {
                hits: 5,
                misses: 16
            }
        );
        assert_eq!(source.read_calls.load(Ordering::Acquire), 2 + 16);
        assert_eq!(
            source.max_in_flight.load(Ordering::Acquire),
            DEFAULT_ENGRAM_PREAD_THREADS
        );

        // Verify every scattered slot matches exact row payload (including duplicate slots).
        for (pos, &row) in query.iter().enumerate() {
            let slot = &dst[pos * row_bytes..(pos + 1) * row_bytes];
            for c in 0..96 {
                let got = u16::from_le_bytes([slot[2 * c], slot[2 * c + 1]]);
                assert_eq!(got, CountingEngramSource::expected_u16(0, row, c));
            }
        }

        // Repeat the exact batch -> 0 new NVMe reads, 100% cache hits.
        let mut dst2 = vec![0u8; query.len() * row_bytes];
        let stats2 = store.fetch_rows_into(1, &query, &mut dst2).unwrap();
        assert_eq!(
            stats2,
            EngramBatchStats {
                hits: query.len(),
                misses: 0
            }
        );
        assert_eq!(source.read_calls.load(Ordering::Acquire), 18);
        assert_eq!(dst, dst2);

        // Also verify parallel `warm_rows` deduplication across 16 new unique misses (`100..116`).
        let mut warm_query = vec![10u64, 100, 101, 100];
        for r in 102..116 {
            warm_query.push(r);
        }
        warm_query.push(115);
        let warm_stats = store.warm_rows(1, &warm_query).unwrap();
        assert_eq!(
            warm_stats,
            EngramBatchStats {
                hits: 3,
                misses: 16
            }
        );
        assert_eq!(source.read_calls.load(Ordering::Acquire), 18 + 16);

        // Negative control: parallel OOB row in a >=4-miss batch must fail cleanly.
        let mut bad_dst = vec![0u8; 6 * row_bytes];
        let no_barrier_src = Arc::new(CountingEngramSource::new(vec![1], 96, 64, None, false));
        let store_oob =
            EngramStore::with_source(no_barrier_src as Arc<dyn EngramRowSource>, 32).unwrap();
        assert!(matches!(
            store_oob.fetch_rows_into(1, &[40, 41, 42, 64, 43, 44], &mut bad_dst),
            Err(EngramError::RowOutOfBounds {
                layer: 1,
                row: 64,
                num_rows: 64
            })
        ));
    }

    #[test]
    fn multi_layer_prefetch_tickets_saturate_qd16_without_duplicate_reads() {
        // 4 Engram layers × 4 unique misses each = 16 total misses across layers `[1, 11, 21, 31]`.
        // A 16-party barrier proves that prefetching all 4 layers concurrently feeds all 16
        // `EngramPreadPool` threads simultaneously (would deadlock if `EngramPrefetcher`
        // serialized layer-by-layer at 4 misses per layer!).
        let barrier = Arc::new(Barrier::new(DEFAULT_ENGRAM_PREAD_THREADS));
        let source = Arc::new(CountingEngramSource::new(
            vec![1, 11, 21, 31],
            96,
            128,
            Some(barrier),
            true,
        ));
        let store = Arc::new(
            EngramStore::with_source(Arc::clone(&source) as Arc<dyn EngramRowSource>, 256).unwrap(),
        );
        let prefetcher = EngramPrefetcher::new(Arc::clone(&store), 8);

        let layer_queries: [(usize, Vec<u64>); 4] = [
            (1, vec![0, 1, 2, 3, 1, 0]),
            (11, vec![10, 11, 12, 13, 12]),
            (21, vec![20, 21, 22, 23, 20]),
            (31, vec![30, 31, 32, 33, 33]),
        ];

        let mut tickets = Vec::with_capacity(4);
        for (layer, rows) in &layer_queries {
            tickets.push(prefetcher.prefetch_rows_ticket(*layer, rows).unwrap());
        }

        for (table_idx, ((layer, rows), ticket)) in
            layer_queries.iter().zip(tickets.iter()).enumerate()
        {
            let mut dst = vec![0u8; rows.len() * 192];
            ticket.scatter_into(rows, &mut dst).unwrap();
            for (pos, &row) in rows.iter().enumerate() {
                let slot = &dst[pos * 192..(pos + 1) * 192];
                for c in 0..96 {
                    let got = u16::from_le_bytes([slot[2 * c], slot[2 * c + 1]]);
                    assert_eq!(got, CountingEngramSource::expected_u16(table_idx, row, c));
                }
                assert!(store.contains_cached(*layer, row));
            }
        }

        prefetcher.flush().unwrap();
        // Exactly 16 unique `(layer, row)` reads across all 4 tables, zero duplicate reads!
        assert_eq!(source.read_calls.load(Ordering::Acquire), 16);
        assert_eq!(
            source.max_in_flight.load(Ordering::Acquire),
            DEFAULT_ENGRAM_PREAD_THREADS
        );
    }

    fn write_test_safetensors(path: &Path, tensors: &[(&str, &str, &[usize], &[u8])]) {
        let mut header = serde_json::Map::new();
        let mut offset = 0usize;
        let mut body = Vec::new();
        for &(name, dtype, shape, data) in tensors {
            let start = offset;
            let end = start + data.len();
            offset = end;
            body.extend_from_slice(data);
            header.insert(
                name.to_string(),
                serde_json::json!({
                    "dtype": dtype,
                    "shape": shape,
                    "data_offsets": [start, end],
                }),
            );
        }
        let header_bytes = serde_json::to_vec(&serde_json::Value::Object(header)).unwrap();
        let mut raw = Vec::with_capacity(8 + header_bytes.len() + body.len());
        raw.extend_from_slice(&(header_bytes.len() as u64).to_le_bytes());
        raw.extend_from_slice(&header_bytes);
        raw.extend_from_slice(&body);
        std::fs::write(path, raw).unwrap();
    }

    fn minimal_engram_hy4_config_json() -> String {
        serde_json::json!({
            "model_type": "hy_v4_flash",
            "architectures": ["HYV4FlashForCausalLM"],
            "hidden_size": 128,
            "intermediate_size": 256,
            "moe_intermediate_size": 64,
            "num_hidden_layers": 3,
            "num_attention_heads": 2,
            "num_key_value_heads": 2,
            "head_dim": 64,
            "qk_nope_head_dim": 32,
            "qk_rope_head_dim": 32,
            "v_head_dim": 64,
            "q_lora_rank": 64,
            "kv_lora_rank": 64,
            "sliding_window": 128,
            "max_position_embeddings": 1024,
            "vocab_size": 256,
            "swa_pattern": [0, 0, 0],
            "layer_types": ["deepseek_sparse_attention", "deepseek_sparse_attention", "deepseek_sparse_attention"],
            "mlp_layer_types": ["dense", "sparse", "sparse"],
            "rope_parameters": {
                "deepseek_sparse_attention": {
                    "rope_theta": 10000000.0,
                    "mrope_interleaved": true,
                    "mrope_section": [6, 5, 5]
                }
            },
            "use_mla": true,
            "use_dsa": true,
            "gated_mla": true,
            "engram_layer_ids": [2],
            "engram_max_ngram_size": 3,
            "engram_n_embed_per_ngram": 768,
            "engram_n_head_per_ngram": 8,
            "engram_layer_head_vocab_sizes": { "2": [[2], [2]] },
            "n_routed_experts": 4,
            "num_experts_per_tok": 2
        })
        .to_string()
    }

    #[test]
    fn open_auto_reads_inline_bf16_and_quantized_q4g32_engram_tables() {
        let base = std::env::temp_dir().join(format!("genie-engram-inline-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&base);
        let cfg = Hy4Config::from_json(&minimal_engram_hy4_config_json()).unwrap();

        // 1. Inline BF16 layout (Mihai-LeanZero style: `model-engram-01.safetensors`).
        let bf16_dir = base.join("bf16");
        std::fs::create_dir_all(&bf16_dir).unwrap();
        let rows = 4usize;
        let dim = 96usize;
        let mut bf16_bytes = Vec::with_capacity(rows * dim * 2);
        for r in 0..rows {
            for c in 0..dim {
                let val = (r as f32) * 0.5 + (c as f32) * 0.01;
                bf16_bytes.extend_from_slice(&f32_to_bf16_rne_engram(val).to_le_bytes());
            }
        }
        let key = "model.layers.1.engram_layer.multi_head_embedding.embedding.weight";
        write_test_safetensors(
            &bf16_dir.join("model-engram-01.safetensors"),
            &[(key, "BF16", &[rows, dim], &bf16_bytes)],
        );
        let dummy_bytes = [0u8; 8];
        write_test_safetensors(
            &bf16_dir.join("model-00001.safetensors"),
            &[("model.norm.weight", "BF16", &[4], &dummy_bytes)],
        );
        std::fs::write(
            bf16_dir.join("model.safetensors.index.json"),
            serde_json::json!({
                "weight_map": {
                    key: "model-engram-01.safetensors",
                    "model.norm.weight": "model-00001.safetensors",
                }
            })
            .to_string(),
        )
        .unwrap();

        let weights_bf16 = Hy4Weights::open(&bf16_dir).unwrap();
        // Target GPU weight byte accounting excludes inline Engram tables.
        assert_eq!(weights_bf16.total_weight_bytes(), dummy_bytes.len());
        let store_bf16 =
            EngramStore::open_auto(&bf16_dir, &cfg, &weights_bf16, Some(8), 8).unwrap();
        let mut out = vec![0u8; 2 * dim * 2];
        store_bf16.fetch_rows_into(1, &[0, 3], &mut out).unwrap();
        assert_eq!(&out[0..dim * 2], &bf16_bytes[0..dim * 2]);
        assert_eq!(&out[dim * 2..], &bf16_bytes[3 * dim * 2..4 * dim * 2]);

        // 2. Inline affine Q4G32 layout (nace-ai style: `model-engram-L01.safetensors`).
        let q4_dir = base.join("q4g32");
        std::fs::create_dir_all(&q4_dir).unwrap();
        let packed_cols = 12usize; // 96 * 4 / 32
        let num_groups = 3usize; // 96 / 32
        let mut packed_bytes = Vec::with_capacity(rows * packed_cols * 4);
        let mut scales_bytes = Vec::with_capacity(rows * num_groups * 2);
        let mut biases_bytes = Vec::with_capacity(rows * num_groups * 2);
        for r in 0..rows {
            for w in 0..packed_cols {
                let mut word = 0u32;
                for lane in 0..8 {
                    let q = ((r + w + lane) & 0xF) as u32;
                    word |= q << (lane * 4);
                }
                packed_bytes.extend_from_slice(&word.to_le_bytes());
            }
            for g in 0..num_groups {
                let sc = 0.25 * (g as f32 + 1.0);
                let bi = -1.0 + 0.5 * (r as f32);
                scales_bytes.extend_from_slice(&f32_to_bf16_rne_engram(sc).to_le_bytes());
                biases_bytes.extend_from_slice(&f32_to_bf16_rne_engram(bi).to_le_bytes());
            }
        }
        let w_key = "model.layers.1.engram_layer.multi_head_embedding.embedding.weight";
        let s_key = "model.layers.1.engram_layer.multi_head_embedding.embedding.scales";
        let b_key = "model.layers.1.engram_layer.multi_head_embedding.embedding.biases";
        write_test_safetensors(
            &q4_dir.join("model-engram-L01.safetensors"),
            &[
                (b_key, "BF16", &[rows, num_groups], &biases_bytes),
                (s_key, "BF16", &[rows, num_groups], &scales_bytes),
                (w_key, "U32", &[rows, packed_cols], &packed_bytes),
            ],
        );
        std::fs::write(
            q4_dir.join("model.safetensors.index.json"),
            serde_json::json!({
                "weight_map": {
                    w_key: "model-engram-L01.safetensors",
                    s_key: "model-engram-L01.safetensors",
                    b_key: "model-engram-L01.safetensors",
                }
            })
            .to_string(),
        )
        .unwrap();

        let weights_q4 = Hy4Weights::open(&q4_dir).unwrap();
        assert_eq!(weights_q4.total_weight_bytes(), 0);
        let store_q4 = EngramStore::open_auto(&q4_dir, &cfg, &weights_q4, Some(8), 8).unwrap();
        let mut q4_out = vec![0u8; dim * 2];
        store_q4.fetch_rows_into(1, &[2], &mut q4_out).unwrap();
        for c in 0..dim {
            let word_idx = c / 8;
            let lane = c % 8;
            let q = ((2 + word_idx + lane) & 0xF) as f32;
            let g = c / 32;
            let expected = q * (0.25 * (g as f32 + 1.0)) + (-1.0 + 0.5 * 2.0);
            let got = decode_scalar(Dtype::Bf16, &q4_out[c * 2..c * 2 + 2]);
            assert!(
                (got - expected).abs() <= 1e-2,
                "row 2 col {c}: got {got}, expected {expected}"
            );
        }
        // Negative control: OOB row is rejected.
        assert!(matches!(
            store_q4.fetch_rows_into(1, &[rows as u64], &mut q4_out),
            Err(EngramError::RowOutOfBounds { .. })
        ));

        let _ = std::fs::remove_dir_all(&base);
    }
}
