//! Copy-on-write whole-shard file mapping, Metal `maxBufferLength` validation,
//! and macOS `F_NOCACHE` + `F_RDAHEAD = 0` file opening.
//!
//! This small module isolates the crate's only `unsafe` blocks:
//! - opening a private copy-on-write (`MAP_PRIVATE`, `PROT_READ | PROT_WRITE`)
//!   file mapping via [`memmap2::MmapOptions::map_copy`],
//! - querying the OS virtual memory page size via POSIX `getpagesize`, and
//! - disabling unified buffer cache (`F_NOCACHE`) and kernel read-ahead
//!   (`F_RDAHEAD = 0`) on macOS for NVMe-streamed `IQ4_NL` Engram lookups.
//!
//! Every other module in `deepseek_v4_flash` enforces `#![forbid(unsafe_code)]`.

use std::fmt;
use std::fs::File;
use std::path::{Path, PathBuf};
use std::ptr::NonNull;
use std::sync::{Arc, Mutex};

use memmap2::{MmapMut, MmapOptions};
use metal::nn::{Buffer, Device, GpuError};
use mtl::{MTLDevice, MTLDeviceExt};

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
            Self::ExceedsMaxBufferLength {
                path,
                aligned_bytes,
                max_buffer_bytes,
            } => write!(
                f,
                "{}: page-aligned shard length {aligned_bytes} bytes exceeds Metal maxBufferLength ({max_buffer_bytes} bytes)",
                path.display()
            ),
            Self::Gpu { path, source } => {
                write!(f, "{}: zero-copy Metal buffer bind failed: {source}", path.display())
            }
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

/// One `MAP_PRIVATE` memory-mapped GGUF backbone shard ready for whole-shard
/// zero-copy Metal buffer binding.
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
        // SAFETY: `MmapOptions::map_copy` requires the underlying file to keep
        // its length and contents while mapped (same trust assumption as all
        // `mmap`-based loaders in Genie). `map_copy` creates a private
        // `MAP_PRIVATE` mapping so nothing can mutate the file on disk while
        // satisfying Metal's `STORAGE_MODE_SHARED` protection flags over clean
        // page-cache pages, and `MappedShard` exposes no mutable access.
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
    #[allow(dead_code)]
    pub(crate) fn file_len(&self) -> usize {
        self.file_len
    }

    /// Page-rounded mapping length required by `newBufferWithBytesNoCopy`.
    #[cfg(test)]
    pub(crate) fn aligned_mapping_len(&self) -> usize {
        self.aligned_len
    }

    /// Borrow the mapped bytes read-only (bounded to the actual file length).
    pub(crate) fn as_slice(&self) -> &[u8] {
        &self.map[..self.file_len]
    }

    /// Wrap this whole shard as one read-only zero-copy Metal [`Buffer`], failing
    /// fast if `aligned_mapping_len() > MTLDevice.maxBufferLength`.
    pub(crate) fn bind_zero_copy_readonly(&self, device: &Device) -> Result<Buffer, MmapError> {
        if let Some(mtl_dev) = <dyn MTLDevice>::system_default() {
            let max_buffer_bytes = mtl_dev.max_buffer_length();
            if self.aligned_len > max_buffer_bytes {
                return Err(MmapError::ExceedsMaxBufferLength {
                    path: self.path.clone(),
                    aligned_bytes: self.aligned_len,
                    max_buffer_bytes,
                });
            }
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

/// Open `path` read-only (`O_RDONLY`) and configure `F_NOCACHE = 1` +
/// `F_RDAHEAD = 0` on macOS so random `IQ4_NL` Engram `pread` lookups bypass
/// the unified buffer cache (`0 MiB` UBC growth).
#[allow(unsafe_code)]
pub(crate) fn open_nocache_readonly(path: &Path) -> std::io::Result<File> {
    let file = File::open(path)?;
    #[cfg(target_os = "macos")]
    {
        use std::ffi::c_int;
        use std::os::fd::AsRawFd;

        extern "C" {
            fn fcntl(fd: c_int, cmd: c_int, ...) -> c_int;
        }

        let fd = file.as_raw_fd();
        // SAFETY: `fd` is a valid open file descriptor owned by `file`. On Darwin
        // ARM64 `fcntl` is a C variadic function taking one `c_int` flag argument
        // for `F_NOCACHE` and `F_RDAHEAD`.
        if unsafe { fcntl(fd, F_NOCACHE, 1 as c_int) } == -1 {
            return Err(std::io::Error::last_os_error());
        }
        // SAFETY: Same contract as above for disabling kernel read-ahead.
        if unsafe { fcntl(fd, F_RDAHEAD, 0 as c_int) } == -1 {
            return Err(std::io::Error::last_os_error());
        }
    }
    Ok(file)
}

/// Safe positional exact read (`pread` loop on Unix) without mutating file cursor state.
pub(crate) fn pread_exact_at(file: &File, offset: u64, dst: &mut [u8]) -> std::io::Result<()> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::FileExt;
        file.read_exact_at(dst, offset)
    }
    #[cfg(not(unix))]
    {
        use std::io::{Read, Seek, SeekFrom};
        let mut cloned = file.try_clone()?;
        cloned.seek(SeekFrom::Start(offset))?;
        cloned.read_exact(dst)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    #[test]
    fn os_page_size_is_power_of_two_and_at_least_4k() {
        let p = os_page_size();
        assert!(p >= 4096 && p.is_power_of_two(), "unexpected page size {p}");
        if cfg!(target_os = "macos") && cfg!(target_arch = "aarch64") {
            assert_eq!(p, 16_384);
        }
    }

    #[test]
    fn mapped_shard_rounds_length_to_page_and_pread_reads_exact() {
        let path =
            std::env::temp_dir().join(format!("genie-dsv41-mmap-test-{}.bin", std::process::id()));
        let payload = vec![0x5Au8; 512];
        {
            let mut f = File::create(&path).unwrap();
            f.write_all(&payload).unwrap();
        }
        let mapped = MappedShard::open(&path).unwrap();
        assert_eq!(mapped.file_len(), 512);
        assert_eq!(mapped.aligned_mapping_len(), os_page_size());
        assert_eq!(mapped.as_slice(), payload.as_slice());

        let nocache = open_nocache_readonly(&path).unwrap();
        let mut read_back = vec![0u8; 64];
        pread_exact_at(&nocache, 128, &mut read_back).unwrap();
        assert_eq!(read_back, vec![0x5Au8; 64]);
        let _ = std::fs::remove_file(&path);
    }
}
