//! Darwin-only OS FFI for `cold-bench`: C-variadic `F_NOCACHE` / `F_NOCACHE_EXT`,
//! `RusageInfoV4` physical memory footprint telemetry, and `mmap + mincore`
//! Unified Buffer Cache (UBC) page residency probing.
//!
//! Kept exclusively inside the `cold-bench` binary target so the `cache` library
//! crate retains `#![forbid(unsafe_code)]` and zero dependencies.

use std::fs::File;
use std::io;
use std::path::Path;

/// macOS `<sys/fcntl.h>` `F_NOCACHE` (`48`): disable UBC data caching on this fd.
#[cfg(target_os = "macos")]
const F_NOCACHE: std::ffi::c_int = 48;

/// macOS `<sys/fcntl.h>` `F_NOCACHE_EXT` (`112`): disable UBC data caching and
/// relax size/alignment restrictions on writes.
#[cfg(target_os = "macos")]
const F_NOCACHE_EXT: std::ffi::c_int = 112;

/// Page-cache bypass mode applied to `ColdTier` and `DirectReader` descriptors.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum NocacheMode {
    /// Default: apply per-fd `F_NOCACHE` (`48`) on macOS.
    #[default]
    NoCache,
    /// Experimental: apply per-fd `F_NOCACHE_EXT` (`112`) on macOS.
    NoCacheExt,
    /// Opt-out (`--allow-page-cache`): leave standard OS page caching enabled.
    AllowPageCache,
}

impl NocacheMode {
    /// Human-readable mode label for JSON reports.
    pub fn name(self) -> &'static str {
        match self {
            Self::NoCache => "f_nocache",
            Self::NoCacheExt => "f_nocache_ext",
            Self::AllowPageCache => "allow_page_cache",
        }
    }

    /// Whether this mode disables UBC caching on macOS descriptors.
    pub fn bypasses_page_cache(self) -> bool {
        cfg!(target_os = "macos") && !matches!(self, Self::AllowPageCache)
    }

    /// Function pointer suitable for `ColdConfigBuilder::file_prepare`, or
    /// `None` when page caching is allowed.
    pub fn file_prepare_hook(self) -> Option<fn(&File)> {
        match self {
            Self::NoCache => Some(configure_cold_file_nocache),
            Self::NoCacheExt => Some(configure_cold_file_nocache_ext),
            Self::AllowPageCache => None,
        }
    }

    /// Apply this mode's caching hint to an already-open file descriptor.
    pub fn apply(self, file: &File) {
        if let Some(hook) = self.file_prepare_hook() {
            hook(file);
        }
    }
}

/// Apply a Darwin `fcntl` caching hint (`F_NOCACHE` or `F_NOCACHE_EXT`) fail-open.
///
/// CRITICAL (Apple arm64 ABI): `fcntl` MUST be declared C-variadic (`...`) so
/// the third argument is passed on the stack rather than in register `x2`.
#[cfg(target_os = "macos")]
fn apply_fcntl_nocache(file: &File, cmd: std::ffi::c_int) {
    use std::ffi::c_int;
    use std::os::fd::AsRawFd;

    extern "C" {
        fn fcntl(fd: c_int, cmd: c_int, ...) -> c_int;
    }

    let fd = file.as_raw_fd();
    // SAFETY: `fd` is a valid open file descriptor owned by `file`. Darwin
    // `fcntl` is C-variadic and accepts a single `c_int` flag for `F_NOCACHE`
    // and `F_NOCACHE_EXT`. Fail-open on filesystems that decline the hint.
    let _ = unsafe { fcntl(fd, cmd, 1 as c_int) };
}

/// Apply Darwin `F_NOCACHE` (`fcntl(fd, 48, 1)`) fail-open on macOS.
#[cfg(target_os = "macos")]
pub fn configure_cold_file_nocache(file: &File) {
    apply_fcntl_nocache(file, F_NOCACHE);
}

/// Non-macOS no-op for [`configure_cold_file_nocache`].
#[cfg(not(target_os = "macos"))]
pub fn configure_cold_file_nocache(_file: &File) {}

/// Apply Darwin `F_NOCACHE_EXT` (`fcntl(fd, 112, 1)`) fail-open on macOS.
#[cfg(target_os = "macos")]
pub fn configure_cold_file_nocache_ext(file: &File) {
    apply_fcntl_nocache(file, F_NOCACHE_EXT);
}

/// Non-macOS no-op for [`configure_cold_file_nocache_ext`].
#[cfg(not(target_os = "macos"))]
pub fn configure_cold_file_nocache_ext(_file: &File) {}

/// Per-process physical memory footprint snapshot from `RUSAGE_INFO_V4`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ProcessMemoryFootprint {
    pub phys_footprint_bytes: u64,
    pub max_lifetime_phys_footprint_bytes: u64,
    pub max_interval_phys_footprint_bytes: u64,
    pub resident_bytes: u64,
    pub wired_bytes: u64,
}

/// Exact 1:1 mirror of macOS `<sys/resource.h>` `struct rusage_info_v4` (`296` bytes).
#[cfg(target_os = "macos")]
#[repr(C)]
struct RusageInfoV4 {
    ri_uuid: [u8; 16],
    ri_user_time: u64,
    ri_system_time: u64,
    ri_pkg_idle_wkups: u64,
    ri_interrupt_wkups: u64,
    ri_pageins: u64,
    ri_wired_size: u64,
    ri_resident_size: u64,
    ri_phys_footprint: u64,
    ri_proc_start_abstime: u64,
    ri_proc_exit_abstime: u64,
    ri_child_user_time: u64,
    ri_child_system_time: u64,
    ri_child_pkg_idle_wkups: u64,
    ri_child_interrupt_wkups: u64,
    ri_child_pageins: u64,
    ri_child_elapsed_abstime: u64,
    ri_diskio_bytesread: u64,
    ri_diskio_byteswritten: u64,
    ri_cpu_time_qos_default: u64,
    ri_cpu_time_qos_maintenance: u64,
    ri_cpu_time_qos_background: u64,
    ri_cpu_time_qos_utility: u64,
    ri_cpu_time_qos_legacy: u64,
    ri_cpu_time_qos_user_initiated: u64,
    ri_cpu_time_qos_user_interactive: u64,
    ri_billed_system_time: u64,
    ri_serviced_system_time: u64,
    ri_logical_writes: u64,
    ri_lifetime_max_phys_footprint: u64,
    ri_instructions: u64,
    ri_cycles: u64,
    ri_billed_energy: u64,
    ri_serviced_energy: u64,
    ri_interval_max_phys_footprint: u64,
    ri_runnable_time: u64,
}

#[cfg(target_os = "macos")]
const _: () = {
    assert!(std::mem::size_of::<RusageInfoV4>() == 296);
    assert!(std::mem::offset_of!(RusageInfoV4, ri_wired_size) == 56);
    assert!(std::mem::offset_of!(RusageInfoV4, ri_resident_size) == 64);
    assert!(std::mem::offset_of!(RusageInfoV4, ri_phys_footprint) == 72);
    assert!(std::mem::offset_of!(RusageInfoV4, ri_lifetime_max_phys_footprint) == 240);
    assert!(std::mem::offset_of!(RusageInfoV4, ri_interval_max_phys_footprint) == 280);
};

/// Query this process's physical memory footprint via Darwin
/// `proc_pid_rusage(pid, RUSAGE_INFO_V4)` without elevated privileges or Mach
/// task ports.
///
/// Mirrors `crates/metal/src/os.rs::pid_memory_footprint` for the current
/// same-UID process. Returns `None` if the kernel query fails or on non-macOS
/// targets.
#[cfg(target_os = "macos")]
pub fn self_memory_footprint() -> Option<ProcessMemoryFootprint> {
    const RUSAGE_INFO_V4: std::ffi::c_int = 4;

    extern "C" {
        fn proc_pid_rusage(
            pid: std::ffi::c_int,
            flavor: std::ffi::c_int,
            buffer: *mut std::ffi::c_void,
        ) -> std::ffi::c_int;
    }

    let pid = std::ffi::c_int::try_from(std::process::id()).ok()?;
    let mut info = std::mem::MaybeUninit::<RusageInfoV4>::zeroed();
    // SAFETY: `info` matches `<sys/resource.h>` `struct rusage_info_v4` (`296` bytes).
    let rc = unsafe { proc_pid_rusage(pid, RUSAGE_INFO_V4, info.as_mut_ptr().cast()) };
    if rc == 0 {
        // SAFETY: `proc_pid_rusage` succeeded and populated `info`.
        let info = unsafe { info.assume_init() };
        Some(ProcessMemoryFootprint {
            phys_footprint_bytes: info.ri_phys_footprint,
            max_lifetime_phys_footprint_bytes: info.ri_lifetime_max_phys_footprint,
            max_interval_phys_footprint_bytes: info.ri_interval_max_phys_footprint,
            resident_bytes: info.ri_resident_size,
            wired_bytes: info.ri_wired_size,
        })
    } else {
        None
    }
}

/// Non-macOS fallback for [`self_memory_footprint`].
#[cfg(not(target_os = "macos"))]
pub fn self_memory_footprint() -> Option<ProcessMemoryFootprint> {
    None
}

/// Reset this process's kernel-tracked `ri_interval_max_phys_footprint`
/// watermark back to its live `ri_phys_footprint`.
///
/// Uses Darwin's undocumented `proc_reset_footprint_interval(pid)` SPI
/// exported by `libsystem_kernel.tbd` (absent from public `<libproc.h>`).
/// Returns `false` gracefully when `rc != 0` (for example on permission
/// errors, invalid PIDs, or if a future OS release restricts the SPI), in
/// which case callers fall back to polled live `phys_footprint_bytes`.
#[cfg(target_os = "macos")]
pub fn reset_self_footprint_interval() -> bool {
    extern "C" {
        fn proc_reset_footprint_interval(pid: std::ffi::c_int) -> std::ffi::c_int;
    }

    let Ok(pid) = std::ffi::c_int::try_from(std::process::id()) else {
        return false;
    };
    // SAFETY: `pid` is the current process ID.
    unsafe { proc_reset_footprint_interval(pid) == 0 }
}

/// Non-macOS fallback for [`reset_self_footprint_interval`].
#[cfg(not(target_os = "macos"))]
pub fn reset_self_footprint_interval() -> bool {
    false
}

/// Page residency measurement for a file in the OS Unified Buffer Cache.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct FileResidency {
    pub resident_pages: usize,
    pub total_pages: usize,
}

impl FileResidency {
    /// Fraction of the file's OS pages currently resident in UBC (`0.0..=1.0`).
    pub fn fraction(self) -> f64 {
        if self.total_pages == 0 {
            0.0
        } else {
            self.resident_pages as f64 / self.total_pages as f64
        }
    }

    /// Percentage of the file's OS pages currently resident in UBC (`0.0..=100.0`).
    pub fn percent(self) -> f64 {
        self.fraction() * 100.0
    }
}

/// Inspect how many OS pages of `path` are resident in the macOS Unified
/// Buffer Cache at call time using read-only `mmap` + `mincore` without
/// faulting uncached pages into memory.
///
/// `harness.rs` probes residency both before and after each timed
/// `NoCacheAssumedCold` read so filesystems that decline fail-open `F_NOCACHE`
/// cannot silently repopulate UBC during a timed pass.
#[cfg(target_os = "macos")]
pub fn file_ubc_residency(path: &Path) -> io::Result<FileResidency> {
    use std::ffi::{c_char, c_int, c_long, c_void};
    use std::os::fd::AsRawFd;

    const PROT_READ: c_int = 0x01;
    const MAP_PRIVATE: c_int = 0x0002;
    const SC_PAGESIZE: c_int = 29;
    const MINCORE_INCORE: u8 = 0x1;

    extern "C" {
        fn sysconf(name: c_int) -> c_long;
        fn mmap(
            addr: *mut c_void,
            len: usize,
            prot: c_int,
            flags: c_int,
            fd: c_int,
            offset: i64,
        ) -> *mut c_void;
        fn munmap(addr: *mut c_void, len: usize) -> c_int;
        fn mincore(addr: *const c_void, len: usize, vec: *mut c_char) -> c_int;
    }

    let file = File::open(path)?;
    let len_u64 = file.metadata()?.len();
    if len_u64 == 0 {
        return Ok(FileResidency::default());
    }
    let len = usize::try_from(len_u64)
        .map_err(|_| io::Error::other("file length exceeds addressable usize"))?;
    // SAFETY: `sysconf(_SC_PAGESIZE)` is a thread-safe POSIX query.
    let raw_page_size = unsafe { sysconf(SC_PAGESIZE) };
    let page_size = usize::try_from(raw_page_size)
        .ok()
        .filter(|&n| n > 0)
        .unwrap_or(16_384);
    let total_pages = len.div_ceil(page_size);

    // SAFETY: `file` is open and valid; `mmap` creates a read-only private
    // mapping without touching or faulting pages into UBC.
    let mapped = unsafe {
        mmap(
            std::ptr::null_mut(),
            len,
            PROT_READ,
            MAP_PRIVATE,
            file.as_raw_fd(),
            0,
        )
    };
    let map_failed = !0usize as *mut c_void;
    if mapped.is_null() || mapped == map_failed {
        return Err(io::Error::last_os_error());
    }

    let mut vec = vec![0 as c_char; total_pages];
    // SAFETY: `mapped` covers `len` bytes and `vec` has `ceil(len / page_size)` entries.
    let rc = unsafe { mincore(mapped, len, vec.as_mut_ptr()) };
    let mincore_err = if rc == -1 {
        Some(io::Error::last_os_error())
    } else {
        None
    };
    // SAFETY: `mapped` and `len` match the preceding `mmap` call.
    let _ = unsafe { munmap(mapped, len) };

    if let Some(err) = mincore_err {
        return Err(err);
    }

    let resident_pages = vec
        .iter()
        .filter(|&&entry| ((entry as u8) & MINCORE_INCORE) != 0)
        .count();
    Ok(FileResidency {
        resident_pages,
        total_pages,
    })
}

/// Non-macOS fallback for [`file_ubc_residency`].
#[cfg(not(target_os = "macos"))]
pub fn file_ubc_residency(_path: &Path) -> io::Result<FileResidency> {
    Err(io::Error::new(
        io::ErrorKind::Unsupported,
        "mincore UBC residency probe is only supported on macOS",
    ))
}
