//! A read-only safetensors reader over a memory map.
//!
//! The reader understands both the 64-byte-aligned layout `tools/convert`
//! writes and standard Hugging Face / `mlx-community` safetensors shards
//! (including an optional `"__metadata__"` header entry and unaligned tensor
//! offsets). Alignment padding under [`PAD_PREFIX`] is an ordinary indexed
//! entry, so the reader can see it and the caller filters it.
//!
//! Nothing here copies a tensor. A [`Tensor`] borrows the mapping, so the
//! caller decides when the bytes become a device buffer.

use std::fs::File;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use memmap2::{MmapMut, MmapOptions};
use serde::Deserialize;

/// The prefix the converter uses for its indexed alignment padding.
pub const PAD_PREFIX: &str = "__genie_align_";

/// The byte offset every real tensor starts on.
pub const ALIGNMENT: usize = 64;

/// The element types a tensor may carry.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Dtype {
    /// 32-bit unsigned integer, the packed 4-bit weight.
    U32,
    /// 32-bit IEEE float.
    F32,
    /// 16-bit IEEE float, carried as its raw 16-bit pattern.
    F16,
    /// bfloat16, carried as its raw 16-bit pattern.
    Bf16,
    /// 8-bit unsigned integer, the alignment padding.
    U8,
}

impl Dtype {
    /// The width of one element in bytes.
    pub fn width(self) -> usize {
        match self {
            Self::U32 | Self::F32 => 4,
            Self::F16 | Self::Bf16 => 2,
            Self::U8 => 1,
        }
    }

    /// Parse a safetensors dtype spelling.
    pub fn parse(name: &str) -> Option<Self> {
        match name {
            "U32" => Some(Self::U32),
            "F32" => Some(Self::F32),
            "F16" => Some(Self::F16),
            "BF16" => Some(Self::Bf16),
            "U8" => Some(Self::U8),
            _ => None,
        }
    }

    /// The number of elements a shape describes.
    pub fn elements(shape: &[usize]) -> usize {
        shape.iter().product()
    }
}

/// One header entry, before the mapping is consulted.
#[derive(Debug, Clone, Deserialize)]
struct HeaderEntry {
    dtype: String,
    shape: Vec<usize>,
    data_offsets: [usize; 2],
}

/// A borrow of one tensor's bytes inside a mapped shard.
#[derive(Debug, Clone, Copy)]
pub struct Tensor<'a> {
    /// The element type.
    pub dtype: Dtype,
    /// The logical shape.
    pub shape: &'a [usize],
    /// The raw little-endian payload.
    pub bytes: &'a [u8],
}

impl<'a> Tensor<'a> {
    /// The number of elements the tensor carries.
    pub fn elements(&self) -> usize {
        Dtype::elements(self.shape)
    }

    /// The bytes the tensor occupies.
    pub fn nbytes(&self) -> usize {
        self.bytes.len()
    }
}

/// Why a shard could not be read.
#[derive(Debug)]
pub enum ShardError {
    /// The shard file could not be opened.
    Io {
        path: PathBuf,
        source: std::io::Error,
    },
    /// The header length or the header JSON is malformed.
    Header { path: PathBuf, reason: String },
    /// A header entry declares an element type the engine does not use.
    UnknownDtype {
        path: PathBuf,
        name: String,
        key: String,
    },
    /// A header entry does not match its own byte count.
    ShapeMismatch { path: PathBuf, key: String },
    /// The data region runs past the end of the file.
    Truncated { path: PathBuf, key: String },
    /// The header is larger than the file it describes.
    HeaderTooLarge { path: PathBuf },
}

impl std::fmt::Display for ShardError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Io { path, source } => {
                write!(formatter, "cannot open {}: {source}", path.display())
            }
            Self::Header { path, reason } => write!(formatter, "{}: {reason}", path.display()),
            Self::UnknownDtype { path, name, key } => {
                write!(
                    formatter,
                    "{}: tensor '{key}' has dtype '{name}'",
                    path.display()
                )
            }
            Self::ShapeMismatch { path, key } => {
                write!(
                    formatter,
                    "{}: tensor '{key}' disagrees with its byte count",
                    path.display()
                )
            }
            Self::Truncated { path, key } => {
                write!(
                    formatter,
                    "{}: tensor '{key}' runs past the end of the file",
                    path.display()
                )
            }
            Self::HeaderTooLarge { path } => {
                write!(
                    formatter,
                    "{}: the header is larger than the file",
                    path.display()
                )
            }
        }
    }
}

impl std::error::Error for ShardError {}

/// Byte offset and length of one tensor inside its shard's mapped bytes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TensorSpan {
    /// Byte offset from the start of the shard mapping.
    pub offset: usize,
    /// Byte length of the tensor payload.
    pub len: usize,
}

/// Query the OS virtual memory page size in bytes.
#[allow(unsafe_code)]
fn os_page_size() -> usize {
    #[cfg(unix)]
    {
        extern "C" {
            fn getpagesize() -> std::ffi::c_int;
        }
        // SAFETY: `getpagesize` is a thread-safe POSIX/BSD query with no preconditions.
        let size = unsafe { getpagesize() };
        if size > 0 {
            return size as usize;
        }
    }
    if cfg!(target_arch = "aarch64") {
        16384
    } else {
        4096
    }
}

/// One mapped safetensors file.
pub struct Shard {
    path: PathBuf,
    map: Arc<MmapMut>,
    header_len: u64,
    header: std::collections::BTreeMap<String, HeaderEntry>,
}

impl Shard {
    /// Map a shard and parse its header.
    ///
    /// Every real tensor is checked here, so a later lookup cannot fail on a
    /// shape or a byte count that the header already declared.
    #[allow(unsafe_code)]
    pub fn open(path: &Path) -> Result<Self, ShardError> {
        let file = File::open(path).map_err(|source| ShardError::Io {
            path: path.to_path_buf(),
            source,
        })?;
        // SAFETY: `MmapOptions::map_copy` is unsafe because a mapping is only
        // sound while the file behind it keeps its length and contents. Both
        // hold here: the handle is opened read-only, `map_copy` creates a
        // private copy-on-write (`MAP_PRIVATE`, `PROT_READ | PROT_WRITE`)
        // mapping so nothing can modify the file on disk and Metal's
        // `STORAGE_MODE_SHARED` protection requirements are satisfied while
        // sharing clean file-backed pages, and `Shard` only exposes `&[u8]`.
        // The `Arc<MmapMut>` keeps the mapping alive until both `Shard` and
        // any zero-copy GPU buffers referencing it are dropped.
        let map = Arc::new(
            unsafe { MmapOptions::new().map_copy(&file) }.map_err(|source| ShardError::Io {
                path: path.to_path_buf(),
                source,
            })?,
        );

        if map.len() < 8 {
            return Err(ShardError::HeaderTooLarge {
                path: path.to_path_buf(),
            });
        }
        let mut length = [0u8; 8];
        length.copy_from_slice(&map[..8]);
        let header_len = u64::from_le_bytes(length);

        let start = 8usize;
        let end = start
            .checked_add(header_len as usize)
            .filter(|end| *end <= map.len())
            .ok_or_else(|| ShardError::HeaderTooLarge {
                path: path.to_path_buf(),
            })?;

        let raw: std::collections::BTreeMap<String, serde_json::Value> =
            serde_json::from_slice(&map[start..end]).map_err(|error| ShardError::Header {
                path: path.to_path_buf(),
                reason: format!("the header is not a tensor map: {error}"),
            })?;
        let mut document = std::collections::BTreeMap::new();
        for (key, value) in raw {
            if key == "__metadata__" {
                continue;
            }
            let entry: HeaderEntry =
                serde_json::from_value(value).map_err(|error| ShardError::Header {
                    path: path.to_path_buf(),
                    reason: format!("header entry '{key}' is malformed: {error}"),
                })?;
            document.insert(key, entry);
        }

        let shard = Self {
            path: path.to_path_buf(),
            map,
            header_len,
            header: document,
        };
        shard.check_header()?;
        Ok(shard)
    }

    /// The absolute offset the data region starts on.
    pub fn data_start(&self) -> usize {
        8 + self.header_len as usize
    }

    /// Check that every entry agrees with its own shape and byte count.
    fn check_header(&self) -> Result<(), ShardError> {
        let base = self.data_start();
        for (key, entry) in &self.header {
            let dtype = Dtype::parse(&entry.dtype).ok_or_else(|| ShardError::UnknownDtype {
                path: self.path.clone(),
                name: entry.dtype.clone(),
                key: key.clone(),
            })?;
            if entry.data_offsets[1] < entry.data_offsets[0] {
                return Err(ShardError::ShapeMismatch {
                    path: self.path.clone(),
                    key: key.clone(),
                });
            }
            let declared = Dtype::elements(&entry.shape) * dtype.width();
            let span = entry.data_offsets[1] - entry.data_offsets[0];
            if declared != span {
                return Err(ShardError::ShapeMismatch {
                    path: self.path.clone(),
                    key: key.clone(),
                });
            }
            let absolute = base + entry.data_offsets[1];
            if absolute > self.map.len() {
                return Err(ShardError::Truncated {
                    path: self.path.clone(),
                    key: key.clone(),
                });
            }
        }
        Ok(())
    }

    /// The tensor names the header declares, in name order.
    pub fn names(&self) -> Vec<String> {
        self.header.keys().cloned().collect()
    }

    /// Look up one tensor by name.
    pub fn tensor(&self, key: &str) -> Result<Option<Tensor<'_>>, ShardError> {
        Ok(self.tensor_with_span(key)?.map(|(tensor, _)| tensor))
    }

    /// Look up one tensor by name along with its byte offset and length in the mapping.
    pub fn tensor_with_span(
        &self,
        key: &str,
    ) -> Result<Option<(Tensor<'_>, TensorSpan)>, ShardError> {
        let Some(entry) = self.header.get(key) else {
            return Ok(None);
        };
        let dtype = Dtype::parse(&entry.dtype).ok_or_else(|| ShardError::UnknownDtype {
            path: self.path.clone(),
            name: entry.dtype.clone(),
            key: key.to_string(),
        })?;
        let base = self.data_start() + entry.data_offsets[0];
        let end = self.data_start() + entry.data_offsets[1];
        let tensor = Tensor {
            dtype,
            shape: &entry.shape,
            bytes: &self.map[base..end],
        };
        let span = TensorSpan {
            offset: base,
            len: end - base,
        };
        Ok(Some((tensor, span)))
    }

    /// Clone the `Arc` backing this shard's memory mapping.
    pub fn mapping_clone(&self) -> Arc<MmapMut> {
        Arc::clone(&self.map)
    }

    /// The mapping length rounded up to the OS page size.
    ///
    /// `mmap` allocates whole OS pages covering the file (zero-filling any
    /// trailing bytes past EOF), and Metal's `newBufferWithBytesNoCopy`
    /// requires a page-aligned byte length.
    pub fn aligned_mapping_len(&self) -> usize {
        self.map.len().next_multiple_of(os_page_size())
    }

    /// The path this shard was opened from.
    pub fn path(&self) -> &Path {
        &self.path
    }

    /// The whole mapping, header and data together.
    ///
    /// This is the bytes the device upload reads from, so a caller that needs to
    /// identify *these* weights hashes this view rather than reopening the file
    /// by path. Reopening would be a different content by definition: the file
    /// could change between the mapping and the read.
    ///
    /// The slice borrows the mapping, so nothing is copied and no second buffer
    /// of the shard's size ever exists.
    pub fn mapped_bytes(&self) -> &[u8] {
        &self.map
    }

    /// Iterate the mapping in bounded pieces, in address order.
    ///
    /// Digesting a multi-gigabyte shard through this iterator never holds more
    /// than `chunk` of its bytes at a time, and the pieces arrive in the order
    /// the mapping has, so the digest is the digest of the whole file.
    pub fn mapped_chunks(&self, chunk: usize) -> impl Iterator<Item = &[u8]> {
        let chunk = chunk.max(1);
        self.map.chunks(chunk)
    }
}

#[cfg(test)]
mod tests {
    use super::{Dtype, Shard, ShardError};

    fn write_shard(tag: &str, header: serde_json::Value, payload: &[u8]) -> std::path::PathBuf {
        let path = std::env::temp_dir().join(format!(
            "genie-safetensors-test-{}-{tag}.safetensors",
            std::process::id()
        ));
        let header_bytes = serde_json::to_vec(&header).expect("header serializes");
        let mut file = (header_bytes.len() as u64).to_le_bytes().to_vec();
        file.extend_from_slice(&header_bytes);
        file.extend_from_slice(payload);
        std::fs::write(&path, file).expect("shard writes");
        path
    }

    #[test]
    fn opens_mlx_shard_with_metadata_and_unaligned_offsets() {
        let header = serde_json::json!({
            "__metadata__": {"format": "mlx"},
            "a": {"dtype": "BF16", "shape": [1], "data_offsets": [0, 2]},
            "b": {"dtype": "F16", "shape": [2], "data_offsets": [2, 6]}
        });
        let path = write_shard("mlx-unaligned", header, &[1, 2, 3, 4, 5, 6]);
        let shard = Shard::open(&path).expect("mlx shard opens");
        assert_eq!(shard.names(), vec!["a".to_string(), "b".to_string()]);
        let a = shard.tensor("a").unwrap().unwrap();
        assert_eq!(a.dtype, Dtype::Bf16);
        assert_eq!(a.bytes, &[1, 2]);
        let b = shard.tensor("b").unwrap().unwrap();
        assert_eq!(b.dtype, Dtype::F16);
        assert_eq!(b.bytes, &[3, 4, 5, 6]);
        let _ = std::fs::remove_file(path);
    }

    #[test]
    fn refuses_reversed_data_offsets() {
        let header = serde_json::json!({
            "bad": {"dtype": "BF16", "shape": [0], "data_offsets": [4, 2]}
        });
        let path = write_shard("reversed", header, &[0; 8]);
        let err = Shard::open(&path)
            .err()
            .expect("reversed offsets must fail");
        assert!(matches!(err, ShardError::ShapeMismatch { ref key, .. } if key == "bad"));
        let _ = std::fs::remove_file(path);
    }
}
