//! Shared Darwin virtual-memory helpers for demand-paged Metal buffers and
//! OS-page-aligned `F_NOCACHE` I/O staging arenas.
//!
//! All `unsafe` Darwin VM FFI (`sysconf`, `mmap`, `munmap`, `madvise`) is
//! confined here so `kv_pool`, `io`, and `nn::moe_pool` share one checked
//! implementation.

use std::ffi::c_void;
use std::ptr::NonNull;

use crate::nn::{Buffer, Device, GpuError};

#[cfg(target_os = "macos")]
const PROT_READ: std::ffi::c_int = 0x01;
#[cfg(target_os = "macos")]
const PROT_WRITE: std::ffi::c_int = 0x02;
#[cfg(target_os = "macos")]
const MAP_PRIVATE: std::ffi::c_int = 0x0002;
#[cfg(target_os = "macos")]
const MAP_ANON: std::ffi::c_int = 0x1000;
#[cfg(target_os = "macos")]
const MADV_FREE_REUSABLE: std::ffi::c_int = 7;
/// macOS `<unistd.h>` `_SC_PAGESIZE` constant (`29`).
#[cfg(target_os = "macos")]
const SC_PAGESIZE: std::ffi::c_int = 29;

#[cfg(target_os = "macos")]
extern "C" {
    fn sysconf(name: std::ffi::c_int) -> std::ffi::c_long;
    fn mmap(
        addr: *mut c_void,
        len: usize,
        prot: std::ffi::c_int,
        flags: std::ffi::c_int,
        fd: std::ffi::c_int,
        offset: i64,
    ) -> *mut c_void;
    fn munmap(addr: *mut c_void, len: usize) -> std::ffi::c_int;
    fn madvise(addr: *mut c_void, len: usize, advice: std::ffi::c_int) -> std::ffi::c_int;
}

/// Physical upper bound on anonymous `newBufferWithBytesNoCopy` user-range
/// mappings (`16,384` OS pages = `256 MiB` at `16 KiB` pages on Apple Silicon,
/// or `64 MiB` at `4 KiB` pages), strictly half of the `32,768`-page
/// `IOGeneralMemoryDescriptor` / `IOGPU` single-segment descriptor cliff.
/// Allocations above this cap use native
/// `MTLDevice::newBuffer(STORAGE_MODE_SHARED | HAZARD_TRACKING_MODE_UNTRACKED)`.
pub const MAX_DEMAND_PAGED_NOCOPY_PAGES: usize = 16_384;

const fn fallback_page_size() -> usize {
    if cfg!(target_arch = "aarch64") {
        16_384
    } else {
        4_096
    }
}

/// Query the host OS virtual-memory page size via `sysconf(_SC_PAGESIZE)` with
/// a safe architecture fallback (`16384` on `aarch64`, `4096` otherwise).
pub(crate) fn os_page_size() -> usize {
    #[cfg(target_os = "macos")]
    {
        // SAFETY: `sysconf(_SC_PAGESIZE)` is a thread-safe POSIX query with no preconditions.
        let size = unsafe { sysconf(SC_PAGESIZE) };
        if size > 0 {
            if let Ok(parsed) = usize::try_from(size) {
                if parsed.is_power_of_two() {
                    return parsed;
                }
            }
        }
    }
    fallback_page_size()
}

/// Reserve a page-aligned anonymous virtual arena without faulting physical RAM.
pub(crate) fn reserve_anonymous(aligned_bytes: usize) -> Option<NonNull<c_void>> {
    if aligned_bytes == 0 || aligned_bytes > isize::MAX as usize {
        return None;
    }
    #[cfg(target_os = "macos")]
    {
        // SAFETY: `MAP_PRIVATE | MAP_ANON` with `fd = -1` creates a fresh private
        // demand-zero anonymous mapping owned exclusively by this caller.
        let raw = unsafe {
            mmap(
                std::ptr::null_mut(),
                aligned_bytes,
                PROT_READ | PROT_WRITE,
                MAP_PRIVATE | MAP_ANON,
                -1,
                0,
            )
        };
        let map_failed = !0usize as *mut c_void;
        if raw.is_null() || raw == map_failed {
            return None;
        }
        NonNull::new(raw)
    }
    #[cfg(not(target_os = "macos"))]
    {
        let _ = aligned_bytes;
        None
    }
}

/// Release an anonymous virtual arena reserved by [`reserve_anonymous`].
pub(crate) fn unmap_anonymous(ptr: *mut c_void, aligned_bytes: usize) {
    #[cfg(target_os = "macos")]
    if !ptr.is_null() && aligned_bytes > 0 {
        // SAFETY: `ptr` and `aligned_bytes` match the original `mmap` reservation
        // and are called once after all CPU/GPU references have been released.
        let _ = unsafe { munmap(ptr, aligned_bytes) };
    }
    #[cfg(not(target_os = "macos"))]
    {
        let _ = (ptr, aligned_bytes);
    }
}

/// Mark an exclusively owned, page-aligned byte subrange as reusable so macOS
/// drops its physical footprint without disturbing neighboring slots.
/// Returns the number of page-aligned bytes advised reusable.
pub(crate) fn advise_reusable(
    base: *mut u8,
    slot_start: usize,
    slot_bytes: usize,
    page: usize,
) -> usize {
    #[cfg(target_os = "macos")]
    {
        if base.is_null() || slot_bytes == 0 || page == 0 {
            return 0;
        }
        let Some(slot_end) = slot_start.checked_add(slot_bytes) else {
            return 0;
        };
        let aligned_start = slot_start.div_ceil(page).saturating_mul(page);
        let aligned_end = (slot_end / page) * page;
        if aligned_end <= aligned_start {
            return 0;
        }
        let len = aligned_end - aligned_start;
        // SAFETY: `[aligned_start..aligned_end)` is strictly contained within this
        // exclusively owned `[slot_start..slot_end)` slot inside the live anonymous
        // mapping, and is page-aligned for `madvise(MADV_FREE_REUSABLE)`.
        unsafe {
            let _ = madvise(
                base.add(aligned_start).cast::<c_void>(),
                len,
                MADV_FREE_REUSABLE,
            );
        }
        len
    }
    #[cfg(not(target_os = "macos"))]
    {
        let _ = (base, slot_start, slot_bytes, page);
        0
    }
}

/// Allocate a Metal buffer backed by demand-paged anonymous VM on macOS when
/// `alloc_bytes >= os_page_size()`, falling back to `device.buffer(alloc_bytes)`.
///
/// Returns `(buffer, is_demand_paged, page_size)`. When `include_in_residency`
/// is `false`, the returned buffer is excluded from both the keep-alive
/// heartbeat and any active unattached `MTLResidencySet` until promoted via
/// [`Device::include_residency_buffer`].
pub(crate) fn allocate_demand_paged_buffer(
    device: &Device,
    alloc_bytes: usize,
    include_in_residency: bool,
) -> Result<(Buffer, bool, usize), GpuError> {
    #[cfg(target_os = "macos")]
    {
        let page = os_page_size();
        if alloc_bytes >= page {
            if let Some(aligned_bytes) = alloc_bytes.checked_next_multiple_of(page) {
                if let Some(ptr) = reserve_anonymous(aligned_bytes) {
                    match device.buffer_zero_copy_with_residency(
                        ptr,
                        aligned_bytes,
                        include_in_residency,
                        |raw, len| {
                            unmap_anonymous(raw, len);
                        },
                    ) {
                        Ok(backing) => {
                            let view = device.buffer_view(&backing, 0, alloc_bytes)?;
                            return Ok((view, true, page));
                        }
                        Err(_) => {
                            unmap_anonymous(ptr.as_ptr(), aligned_bytes);
                        }
                    }
                }
            }
        }
    }
    let buffer = device.buffer(alloc_bytes)?;
    if !include_in_residency {
        device.exclude_residency_buffer(&buffer);
    }
    Ok((buffer, false, 0))
}

/// Allocate a GPU-read-only slot-pool buffer (`include_in_residency = false`,
/// `HAZARD_TRACKING_MODE_UNTRACKED`).
///
/// - When `prefer_demand_paged` is `true` (Identity-Slot lazy pools) and
///   `alloc_bytes` fits inside `MAX_DEMAND_PAGED_NOCOPY_PAGES * os_page_size()`
///   (`256 MiB` on Apple Silicon), backs the buffer with demand-paged
///   `MAP_PRIVATE | MAP_ANON` + `newBufferWithBytesNoCopy(STORAGE_MODE_SHARED |
///   HAZARD_TRACKING_MODE_UNTRACKED)` so untouched slots consume `0 B` of
///   physical RAM.
/// - For bounded streamed pools (`prefer_demand_paged == false`) OR any
///   allocation exceeding `MAX_DEMAND_PAGED_NOCOPY_PAGES * os_page_size()`,
///   allocates native `MTLDevice::newBuffer(STORAGE_MODE_SHARED |
///   HAZARD_TRACKING_MODE_UNTRACKED)` (`IOGPUMemory`, eliminating
///   `IOGeneralMemoryDescriptor` user-range walks on command-buffer commit).
pub(crate) fn allocate_readonly_slot_buffer(
    device: &Device,
    alloc_bytes: usize,
    prefer_demand_paged: bool,
) -> Result<(Buffer, bool, usize), GpuError> {
    #[cfg(target_os = "macos")]
    if prefer_demand_paged {
        let page = os_page_size();
        let max_nocopy_bytes = MAX_DEMAND_PAGED_NOCOPY_PAGES.saturating_mul(page);
        if alloc_bytes >= page && alloc_bytes <= max_nocopy_bytes {
            if let Some(aligned_bytes) = alloc_bytes.checked_next_multiple_of(page) {
                if let Some(ptr) = reserve_anonymous(aligned_bytes) {
                    match device.buffer_zero_copy_untracked_with_residency(
                        ptr,
                        aligned_bytes,
                        false,
                        |raw, len| {
                            unmap_anonymous(raw, len);
                        },
                    ) {
                        Ok(backing) => {
                            let view = device.buffer_view(&backing, 0, alloc_bytes)?;
                            return Ok((view, true, page));
                        }
                        Err(_) => {
                            unmap_anonymous(ptr.as_ptr(), aligned_bytes);
                        }
                    }
                }
            }
        }
    }
    let _ = prefer_demand_paged;
    let buffer = device.buffer_shared_readonly_with_residency(alloc_bytes, false)?;
    Ok((buffer, false, 0))
}
