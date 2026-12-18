//! Copy-on-write file memory mapping and `F_NOCACHE` file opening.
//!
//! This small module isolates the crate's only `unsafe` blocks:
//! - opening a private copy-on-write (`MAP_PRIVATE`, `PROT_READ | PROT_WRITE`)
//!   file mapping via [`memmap2::MmapOptions::map_copy`],
//! - querying the OS page size via POSIX `getpagesize`, and
//! - disabling unified buffer cache (`F_NOCACHE`) and kernel read-ahead
//!   (`F_RDAHEAD = 0`) on macOS when callers opt into uncached random `pread`.
//!
//! Every other module in `clover` enforces `#![forbid(unsafe_code)]`.

use std::fs::File;
use std::path::Path;
use std::sync::Arc;

use memmap2::{MmapMut, MmapOptions};

#[cfg(target_os = "macos")]
const F_RDAHEAD: std::ffi::c_int = 45;

#[cfg(target_os = "macos")]
const F_NOCACHE: std::ffi::c_int = 48;

/// Query the OS virtual memory page size in bytes.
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
        16384
    } else {
        4096
    }
}

/// One memory-mapped safetensors shard ready for read-only byte slicing or
/// zero-copy Metal buffer views.
#[derive(Debug)]
pub(crate) struct MappedShard {
    map: Arc<MmapMut>,
    aligned_len: usize,
}

impl MappedShard {
    /// Open `path` read-only and create a private copy-on-write mapping.
    #[allow(unsafe_code)]
    pub(crate) fn open(path: &Path) -> std::io::Result<Self> {
        let file = File::open(path)?;
        // SAFETY: `MmapOptions::map_copy` requires the underlying file to keep
        // its length and contents while mapped (same trust assumption as all
        // `mmap`-based safetensors loaders in Genie). `map_copy` creates a
        // private `MAP_PRIVATE` mapping so nothing can mutate the file on disk
        // while satisfying Metal's `STORAGE_MODE_SHARED` protection flags over
        // clean page-cache pages, and `MappedShard` exposes no mutable access
        // to the mapped bytes. The `Arc<MmapMut>` stays alive inside Metal's
        // zero-copy buffer deallocator until the last view drops.
        let map = Arc::new(unsafe { MmapOptions::new().map_copy(&file) }?);
        let len = map.len();
        let aligned_len = if len == 0 {
            0
        } else {
            let page = os_page_size();
            len.div_ceil(page) * page
        };
        Ok(Self { map, aligned_len })
    }

    /// Page-rounded kernel mapping length required by `newBufferWithBytesNoCopy`.
    pub(crate) fn aligned_mapping_len(&self) -> usize {
        self.aligned_len
    }

    /// Clone the `Arc` backing this shard mapping for a Metal buffer deallocator.
    pub(crate) fn mapping_clone(&self) -> Arc<MmapMut> {
        Arc::clone(&self.map)
    }

    /// Borrow the mapped bytes as a read-only slice.
    pub(crate) fn as_slice(&self) -> &[u8] {
        &self.map
    }

    /// File byte length of this mapping.
    #[allow(dead_code)]
    pub(crate) fn len(&self) -> usize {
        self.map.len()
    }

    /// Whether the mapped file is empty.
    #[allow(dead_code)]
    pub(crate) fn is_empty(&self) -> bool {
        self.map.is_empty()
    }
}

/// Open `path` read-only (`O_RDONLY`) and configure `F_NOCACHE` + `F_RDAHEAD = 0`
/// on macOS so random `pread` lookups bypass the page cache.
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
