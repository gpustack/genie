//! Copy-on-write whole-shard file mapping and Metal `maxBufferLength` validation.
//!
//! This small module isolates the crate's only `unsafe` blocks:
//! - opening a private copy-on-write (`MAP_PRIVATE`) file mapping via
//!   [`memmap2::MmapOptions::map_copy`],
//! - querying the OS virtual memory page size via POSIX `getpagesize`, and
//! - configuring macOS `F_NOCACHE` / `F_RDAHEAD` hints when reading shards.
//!
//! `MappedShard` exposes read-only slices ONLY (`0` dirty COW pages).
//! Every other module in `muse_glimmer` enforces `#![forbid(unsafe_code)]`.

use std::fmt;
use std::fs::File;
use std::path::{Path, PathBuf};
use std::ptr::NonNull;
use std::sync::{Arc, Mutex};

use memmap2::{MmapMut, MmapOptions};
use metal::nn::{Buffer, Device, GpuError};

#[cfg(target_os = "macos")]
const F_RDAHEAD: std::ffi::c_int = 45;

#[cfg(target_os = "macos")]
const F_NOCACHE: std::ffi::c_int = 48;

/// Errors returned while mapping a GGUF shard or wrapping it as a zero-copy Metal buffer.
#[derive(Debug)]
pub enum MmapError {
    /// Filesystem or `mmap` I/O failure.
    Io { path: PathBuf, reason: String },
    /// Mapped shard is empty (zero bytes).
    EmptyShard { path: PathBuf },
    /// Requested byte slice falls outside the mapped file length.
    SliceOutOfBounds {
        path: PathBuf,
        offset: u64,
        len: usize,
        file_len: usize,
    },
    /// Page-rounded shard length exceeds `MTLDevice.maxBufferLength`.
    ExceedsMaxBufferLength {
        path: PathBuf,
        aligned_bytes: usize,
        max_buffer_bytes: usize,
    },
    /// Underlying Metal zero-copy buffer creation failed.
    Gpu { path: PathBuf, source: GpuError },
}

impl fmt::Display for MmapError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io { path, reason } => write!(f, "{}: {reason}", path.display()),
            Self::EmptyShard { path } => write!(f, "{}: GGUF shard is empty", path.display()),
            Self::SliceOutOfBounds {
                path,
                offset,
                len,
                file_len,
            } => write!(
                f,
                "{}: slice [{offset}..+{len}) exceeds mapped shard length {file_len}",
                path.display()
            ),
            Self::ExceedsMaxBufferLength {
                path,
                aligned_bytes,
                max_buffer_bytes,
            } => write!(
                f,
                "{}: page-aligned shard length {aligned_bytes} bytes exceeds Metal maxBufferLength ({max_buffer_bytes} bytes)",
                path.display()
            ),
            Self::Gpu { path, source } => write!(
                f,
                "{}: zero-copy Metal buffer bind failed: {source}",
                path.display()
            ),
        }
    }
}

impl std::error::Error for MmapError {}

/// Query the OS virtual memory page size in bytes (`16 KiB` on Apple Silicon).
#[allow(unsafe_code)]
pub(crate) fn os_page_size() -> usize {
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
        16_384
    } else {
        4_096
    }
}

/// One `MAP_PRIVATE` memory-mapped GGUF shard ready for whole-shard
/// zero-copy Metal buffer binding with zero mutable access (`0` dirty COW pages).
pub(crate) struct MappedShard {
    path: PathBuf,
    map: Arc<MmapMut>,
    file_len: usize,
    aligned_len: usize,
}

impl MappedShard {
    /// Open `path` read-only and create a private copy-on-write (`MAP_PRIVATE`) mapping.
    #[allow(unsafe_code)]
    pub(crate) fn open(path: &Path) -> Result<Self, MmapError> {
        let file = File::open(path).map_err(|err| MmapError::Io {
            path: path.to_path_buf(),
            reason: err.to_string(),
        })?;
        #[cfg(target_os = "macos")]
        {
            use std::ffi::c_int;
            use std::os::fd::AsRawFd;

            extern "C" {
                fn fcntl(fd: c_int, cmd: c_int, ...) -> c_int;
            }
            let fd = file.as_raw_fd();
            // Best-effort Darwin page-cache hints; ignore failures on non-regular descriptors.
            // SAFETY: `fd` is a valid open file descriptor owned by `file`.
            let _ = unsafe { fcntl(fd, F_NOCACHE, 1 as c_int) };
            // SAFETY: Same contract as above for sequential read-ahead during mapping fault-in.
            let _ = unsafe { fcntl(fd, F_RDAHEAD, 1 as c_int) };
        }
        // SAFETY: `MmapOptions::map_copy` requires the underlying file to keep
        // its length and contents while mapped (same trust assumption as all
        // `mmap`-based loaders in Genie). `map_copy` creates a private
        // `MAP_PRIVATE` mapping satisfying Metal's `STORAGE_MODE_SHARED`
        // protection flags over clean page-cache pages, and `MappedShard`
        // never mutates mapped bytes (`0` dirty COW pages).
        let map = Arc::new(
            unsafe { MmapOptions::new().map_copy(&file) }.map_err(|err| MmapError::Io {
                path: path.to_path_buf(),
                reason: err.to_string(),
            })?,
        );
        let file_len = map.len();
        if file_len == 0 {
            return Err(MmapError::EmptyShard {
                path: path.to_path_buf(),
            });
        }
        let page = os_page_size();
        if !(map.as_ptr() as usize).is_multiple_of(page) {
            return Err(MmapError::Io {
                path: path.to_path_buf(),
                reason: format!(
                    "mmap base pointer {:p} is not {page}-byte aligned",
                    map.as_ptr()
                ),
            });
        }
        let aligned_len = file_len
            .checked_add(page - 1)
            .map(|n| (n / page) * page)
            .ok_or_else(|| MmapError::Io {
                path: path.to_path_buf(),
                reason: "page-aligned shard length overflow".to_string(),
            })?;
        Ok(Self {
            path: path.to_path_buf(),
            map,
            file_len,
            aligned_len,
        })
    }

    /// Exact on-disk shard byte length.
    pub(crate) fn file_len(&self) -> usize {
        self.file_len
    }

    /// Page-rounded mapping length required by `newBufferWithBytesNoCopy`.
    #[cfg(test)]
    pub(crate) fn aligned_mapping_len(&self) -> usize {
        self.aligned_len
    }

    /// Borrow a read-only byte slice `[offset .. offset + len)` inside this shard.
    pub(crate) fn slice(&self, offset: u64, len: usize) -> Result<&[u8], MmapError> {
        let start = usize::try_from(offset).map_err(|_| MmapError::SliceOutOfBounds {
            path: self.path.clone(),
            offset,
            len,
            file_len: self.file_len,
        })?;
        let end = start
            .checked_add(len)
            .ok_or_else(|| MmapError::SliceOutOfBounds {
                path: self.path.clone(),
                offset,
                len,
                file_len: self.file_len,
            })?;
        if end > self.file_len {
            return Err(MmapError::SliceOutOfBounds {
                path: self.path.clone(),
                offset,
                len,
                file_len: self.file_len,
            });
        }
        Ok(&self.map[start..end])
    }

    /// Wrap this whole shard as one read-only zero-copy Metal [`Buffer`], failing
    /// fast if `aligned_len > MTLDevice.maxBufferLength`.
    pub(crate) fn bind_zero_copy_readonly(&self, device: &Device) -> Result<Buffer, MmapError> {
        let max_buffer_bytes = device.max_buffer_length();
        if self.aligned_len > max_buffer_bytes {
            return Err(MmapError::ExceedsMaxBufferLength {
                path: self.path.clone(),
                aligned_bytes: self.aligned_len,
                max_buffer_bytes,
            });
        }
        let mapping = Arc::clone(&self.map);
        let ptr = NonNull::new(mapping.as_ptr() as *mut std::ffi::c_void).ok_or_else(|| {
            MmapError::Io {
                path: self.path.clone(),
                reason: "mmap returned null base pointer".to_string(),
            }
        })?;
        let slot = Mutex::new(Some(mapping));
        device
            .buffer_zero_copy_readonly(ptr, self.aligned_len, move |_, _| {
                if let Ok(mut guard) = slot.lock() {
                    *guard = None;
                }
            })
            .map_err(|source| MmapError::Gpu {
                path: self.path.clone(),
                source,
            })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    #[test]
    fn mapped_shard_rounds_length_and_slices_read_only() {
        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("shard.bin");
        let payload = vec![0x3Cu8; 512];
        {
            let mut f = File::create(&path).expect("create");
            f.write_all(&payload).expect("write");
        }
        let shard = MappedShard::open(&path).expect("open");
        assert_eq!(shard.file_len(), 512);
        assert_eq!(shard.aligned_mapping_len(), os_page_size());
        assert_eq!(shard.slice(64, 128).expect("slice"), &payload[64..192]);
        assert!(shard.slice(400, 200).is_err());
    }
}
