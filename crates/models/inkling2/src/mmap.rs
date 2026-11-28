//! Copy-on-write file memory mapping for zero-copy Metal weight loading.
//!
//! This small module isolates the crate's only `unsafe` blocks: opening a
//! private copy-on-write (`MAP_PRIVATE`, `PROT_READ | PROT_WRITE`) file
//! mapping via [`memmap2::MmapOptions::map_copy`] and querying the OS page
//! size via POSIX `getpagesize`. Sharing clean file-backed pages satisfies
//! Metal's `STORAGE_MODE_SHARED` protection rules without duplicating model
//! weights onto the heap.

use std::fs::File;
use std::path::Path;
use std::sync::Arc;

use memmap2::{MmapMut, MmapOptions};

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

/// One memory-mapped safetensors shard ready for zero-copy Metal buffer views.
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
        // its length and contents while mapped. The file handle is opened
        // read-only, `map_copy` uses `MAP_PRIVATE` so nothing can mutate the
        // file on disk while still satisfying Metal's `STORAGE_MODE_SHARED`
        // protection flags over shared clean page-cache pages, and `MappedShard`
        // never mutates the mapped bytes. The `Arc<MmapMut>` stays alive inside
        // Metal's zero-copy buffer deallocator until the last view drops.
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

    /// Mapping length rounded up to the OS page size for `newBufferWithBytesNoCopy`.
    pub(crate) fn aligned_mapping_len(&self) -> usize {
        self.aligned_len
    }

    /// Clone the `Arc` backing this shard mapping for a Metal buffer deallocator.
    pub(crate) fn mapping_clone(&self) -> Arc<MmapMut> {
        Arc::clone(&self.map)
    }
}
