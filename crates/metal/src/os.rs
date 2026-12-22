//! The host OS build string, read from one bounded helper process.
//!
//! The namespace that isolates compiled pipelines is the tuple
//! `(metallib identity, OS build, GPU identity)`. `kern.osversion` is the
//! value that names a macOS build: `NSProcessInfo.operatingSystemVersion`
//! carries only major, minor, and patch, and several builds share those three.
//!
//! The host OS build string uses one bounded helper process with one fixed
//! absolute path and argument, while macOS memory-pressure, unified-memory,
//! and thread-QoS queries call documented `sysctlbyname` / `pthread` FFI
//! entry points in-process to avoid `fork`/`exec` overhead on hot paths.

use std::process::{Command, ExitStatus, Output};

/// The absolute path of the only program this module runs.
pub const SYSCTL_PATH: &str = "/usr/sbin/sysctl";

/// The one sysctl name this module queries.
pub const SYSCTL_NAME: &str = "kern.osversion";

/// Read this machine's OS build string.
///
/// Fails when the helper cannot be launched, when it reports a failure status,
/// or when it prints nothing that can be a build string. It never substitutes
/// a guess: a guessed build would file a compiled pipeline under a namespace
/// that does not describe the machine running it.
pub fn os_build() -> Result<String, OsBuildError> {
    let output = Command::new(SYSCTL_PATH)
        .arg("-n")
        .arg(SYSCTL_NAME)
        .output()
        .map_err(OsBuildError::Unavailable)?;
    os_build_from_output(&output)
}

/// Decide the OS build string from one child process result.
///
/// [`os_build`] runs the process and this function decides what its result
/// means. Splitting the decision out is what lets the refusal rule be pinned
/// on real results without a caller that chooses the command.
pub fn os_build_from_output(output: &Output) -> Result<String, OsBuildError> {
    if !output.status.success() {
        return Err(OsBuildError::Failed(output.status));
    }
    let build = String::from_utf8_lossy(&output.stdout);
    let build = build.trim();
    // A build string is one unbroken token. Whitespace inside it means the
    // helper printed something other than a build string, which is not a
    // reason to keep only part of it.
    if build.is_empty() || build.contains(char::is_whitespace) {
        return Err(OsBuildError::EmptyOutput);
    }
    Ok(build.to_owned())
}

/// Why the OS build string is unavailable.
#[derive(Debug)]
pub enum OsBuildError {
    /// The helper could not be launched at all.
    Unavailable(std::io::Error),
    /// The helper ran and reported a failure status.
    Failed(ExitStatus),
    /// The helper's output cannot be a build string.
    EmptyOutput,
}

impl std::fmt::Display for OsBuildError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Unavailable(error) => write!(
                formatter,
                "could not run {SYSCTL_PATH} -n {SYSCTL_NAME}: {error}"
            ),
            Self::Failed(status) => {
                write!(
                    formatter,
                    "{SYSCTL_PATH} -n {SYSCTL_NAME} exited with {status}"
                )
            }
            Self::EmptyOutput => write!(
                formatter,
                "{SYSCTL_PATH} -n {SYSCTL_NAME} produced no OS build string"
            ),
        }
    }
}

impl std::error::Error for OsBuildError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Unavailable(error) => Some(error),
            Self::Failed(_) | Self::EmptyOutput => None,
        }
    }
}

/// Read macOS `kern.memorystatus_vm_pressure_level` via `sysctlbyname`.
///
/// Returns `Some(level)` (`1` = Normal, `2` = Warn, `4` = Critical) on macOS,
/// or `None` if unavailable or on non-macOS targets.
#[cfg(target_os = "macos")]
pub fn vm_pressure_level() -> Option<u32> {
    use std::ffi::c_void;
    extern "C" {
        fn sysctlbyname(
            name: *const std::ffi::c_char,
            oldp: *mut c_void,
            oldlenp: *mut usize,
            newp: *const c_void,
            newlen: usize,
        ) -> i32;
    }
    const NAME: &[u8] = b"kern.memorystatus_vm_pressure_level\0";
    let mut level: i32 = 0;
    let mut size: usize = std::mem::size_of::<i32>();
    // SAFETY: `NAME` is NUL-terminated; `level` and `size` are valid stack
    // locations matching `sysctlbyname`'s int output parameter contract.
    let rc = unsafe {
        sysctlbyname(
            NAME.as_ptr().cast(),
            (&mut level as *mut i32).cast::<c_void>(),
            &mut size,
            std::ptr::null(),
            0,
        )
    };
    if rc == 0 && size == std::mem::size_of::<i32>() && level >= 0 {
        Some(level as u32)
    } else {
        None
    }
}

/// Non-macOS fallback for `vm_pressure_level`.
#[cfg(not(target_os = "macos"))]
pub fn vm_pressure_level() -> Option<u32> {
    None
}

/// Pin the calling thread to macOS `QOS_CLASS_USER_INTERACTIVE` so the OS
/// scheduler keeps command-buffer encoding on high-frequency performance cores
/// instead of demoting sustained inference loops to efficiency cores.
#[cfg(target_os = "macos")]
pub fn set_current_thread_user_interactive_qos() {
    const QOS_CLASS_USER_INTERACTIVE: u32 = 0x21;
    extern "C" {
        fn pthread_set_qos_class_self_np(qos_class: u32, relative_priority: i32) -> i32;
    }
    // SAFETY: `pthread_set_qos_class_self_np` operates only on the calling thread
    // with a documented macOS QoS class constant and zero relative priority.
    unsafe {
        let _ = pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
    }
}

/// Non-macOS no-op fallback for [`set_current_thread_user_interactive_qos`].
#[cfg(not(target_os = "macos"))]
pub fn set_current_thread_user_interactive_qos() {}

/// Set the calling thread to macOS `QOS_CLASS_USER_INITIATED` for latency-sensitive
/// background I/O (such as cold-tier prefix restore) without competing with
/// `USER_INTERACTIVE` GPU submission.
#[cfg(target_os = "macos")]
pub fn set_current_thread_user_initiated_qos() {
    const QOS_CLASS_USER_INITIATED: u32 = 0x19;
    extern "C" {
        fn pthread_set_qos_class_self_np(qos_class: u32, relative_priority: i32) -> i32;
    }
    // SAFETY: `pthread_set_qos_class_self_np` operates only on the calling thread
    // with a documented macOS QoS class constant and zero relative priority.
    unsafe {
        let _ = pthread_set_qos_class_self_np(QOS_CLASS_USER_INITIATED, 0);
    }
}

/// Non-macOS no-op fallback for [`set_current_thread_user_initiated_qos`].
#[cfg(not(target_os = "macos"))]
pub fn set_current_thread_user_initiated_qos() {}

/// Read total physical unified memory (`hw.memsize`) in bytes via `sysctlbyname`.
///
/// Returns `Some(bytes)` on macOS, or `None` if unavailable or on non-macOS targets.
#[cfg(target_os = "macos")]
pub fn total_memory_bytes() -> Option<u64> {
    use std::ffi::c_void;
    extern "C" {
        fn sysctlbyname(
            name: *const std::ffi::c_char,
            oldp: *mut c_void,
            oldlenp: *mut usize,
            newp: *const c_void,
            newlen: usize,
        ) -> i32;
    }
    const NAME: &[u8] = b"hw.memsize\0";
    let mut bytes: u64 = 0;
    let mut size: usize = std::mem::size_of::<u64>();
    // SAFETY: `NAME` is NUL-terminated; `bytes` and `size` are valid stack
    // locations matching `sysctlbyname`'s uint64_t output parameter contract.
    let rc = unsafe {
        sysctlbyname(
            NAME.as_ptr().cast(),
            (&mut bytes as *mut u64).cast::<c_void>(),
            &mut size,
            std::ptr::null(),
            0,
        )
    };
    if rc == 0 && size == std::mem::size_of::<u64>() && bytes > 0 {
        Some(bytes)
    } else {
        None
    }
}

/// Non-macOS fallback for `total_memory_bytes`.
#[cfg(not(target_os = "macos"))]
pub fn total_memory_bytes() -> Option<u64> {
    None
}

/// Read an unsigned 32-bit or 64-bit integer sysctl value in-process via
/// `sysctlbyname`, avoiding child-process `fork`/`exec` overhead.
#[cfg(target_os = "macos")]
fn sysctl_uint(name: &std::ffi::CStr) -> Option<u64> {
    use std::ffi::c_void;
    extern "C" {
        fn sysctlbyname(
            name: *const std::ffi::c_char,
            oldp: *mut c_void,
            oldlenp: *mut usize,
            newp: *const c_void,
            newlen: usize,
        ) -> i32;
    }
    let mut raw = [0u8; 8];
    let mut size: usize = raw.len();
    // SAFETY: `name` is a valid NUL-terminated `CStr`; `raw` and `size` are
    // valid writable stack locations matching `sysctlbyname`'s output contract.
    let rc = unsafe {
        sysctlbyname(
            name.as_ptr(),
            raw.as_mut_ptr().cast::<c_void>(),
            &mut size,
            std::ptr::null(),
            0,
        )
    };
    if rc != 0 {
        return None;
    }
    match size {
        4 => Some(u64::from(u32::from_ne_bytes([
            raw[0], raw[1], raw[2], raw[3],
        ]))),
        8 => Some(u64::from_ne_bytes(raw)),
        _ => None,
    }
}

/// Combine macOS VM page counters into an estimated available/reclaimable
/// unified memory byte count, clamped to `total_bytes` when provided.
fn compute_available_memory_bytes(
    page_size: u64,
    free_pages: u64,
    speculative_pages: u64,
    purgeable_pages: u64,
    purgeable_wired_pages: u64,
    external_pages: u64,
    total_bytes: Option<u64>,
) -> Option<u64> {
    if page_size == 0 {
        return None;
    }
    let reclaimable_purgeable = purgeable_pages.saturating_sub(purgeable_wired_pages);
    let available = free_pages
        .saturating_add(speculative_pages)
        .saturating_add(reclaimable_purgeable)
        .saturating_add(external_pages)
        .saturating_mul(page_size);
    Some(match total_bytes {
        Some(total) => available.min(total),
        None => available,
    })
}

/// Estimate immediately free and reclaimable unified memory in bytes on macOS
/// via in-process `sysctlbyname` calls (`hw.pagesize`, `vm.page_free_count`,
/// `vm.page_speculative_count`, `vm.page_purgeable_count`,
/// `vm.page_purgeable_wired_count`, `vm.page_pageable_external_count`),
/// clamped to `hw.memsize`.
///
/// Zero subprocess `fork`/`exec` overhead so memory-pressure checks never stall
/// multi-gigabyte Metal/IOGPU address spaces.
#[cfg(target_os = "macos")]
pub fn available_memory_bytes() -> Option<u64> {
    let page_size = sysctl_uint(c"hw.pagesize")?;
    let free_pages = sysctl_uint(c"vm.page_free_count")?;
    let speculative_pages = sysctl_uint(c"vm.page_speculative_count")?;
    let purgeable_pages = sysctl_uint(c"vm.page_purgeable_count")?;
    let purgeable_wired_pages = sysctl_uint(c"vm.page_purgeable_wired_count")?;
    let external_pages = sysctl_uint(c"vm.page_pageable_external_count")?;
    compute_available_memory_bytes(
        page_size,
        free_pages,
        speculative_pages,
        purgeable_pages,
        purgeable_wired_pages,
        external_pages,
        total_memory_bytes(),
    )
}

/// Non-macOS fallback for [`available_memory_bytes`].
#[cfg(not(target_os = "macos"))]
pub fn available_memory_bytes() -> Option<u64> {
    None
}

/// Read the current process's physical memory footprint (`task_vm_info.phys_footprint`)
/// in bytes via Mach `task_info(mach_task_self_, TASK_VM_INFO, ...)` on macOS.
///
/// Returns `Some(bytes)` on macOS, or `None` on non-macOS targets or if the
/// kernel query fails.
#[cfg(target_os = "macos")]
pub fn process_phys_footprint_bytes() -> Option<u64> {
    const TASK_VM_INFO: u32 = 22;
    const KERN_SUCCESS: i32 = 0;

    /// Prefix of macOS `<mach/task_info.h>` `struct task_vm_info` through `rev1` (`phys_footprint`).
    #[repr(C)]
    struct TaskVmInfoRev1 {
        virtual_size: u64,
        region_count: i32,
        page_size: i32,
        resident_size: u64,
        resident_size_peak: u64,
        device: u64,
        device_peak: u64,
        internal: u64,
        internal_peak: u64,
        external: u64,
        external_peak: u64,
        reusable: u64,
        reusable_peak: u64,
        purgeable_volatile_pmap: u64,
        purgeable_volatile_resident: u64,
        purgeable_volatile_virtual: u64,
        compressed: u64,
        compressed_peak: u64,
        compressed_lifetime: u64,
        phys_footprint: u64,
    }

    extern "C" {
        static mach_task_self_: u32;
        fn task_info(
            target_task: u32,
            flavor: u32,
            task_info_out: *mut i32,
            task_info_out_cnt: *mut u32,
        ) -> i32;
    }

    let mut info = std::mem::MaybeUninit::<TaskVmInfoRev1>::zeroed();
    let mut count = (std::mem::size_of::<TaskVmInfoRev1>() / std::mem::size_of::<u32>()) as u32;
    // SAFETY: `mach_task_self_` is the calling task's Mach port; `info` is a
    // zeroed `#[repr(C)]` `TaskVmInfoRev1` buffer whose size in `natural_t`
    // (`u32`) words matches `TASK_VM_INFO_REV1_COUNT`.
    let rc = unsafe {
        task_info(
            mach_task_self_,
            TASK_VM_INFO,
            info.as_mut_ptr().cast::<i32>(),
            &mut count,
        )
    };
    if rc == KERN_SUCCESS {
        // SAFETY: `task_info` succeeded and initialized the rev1 prefix.
        let info = unsafe { info.assume_init() };
        Some(info.phys_footprint)
    } else {
        None
    }
}

/// Non-macOS fallback for [`process_phys_footprint_bytes`].
#[cfg(not(target_os = "macos"))]
pub fn process_phys_footprint_bytes() -> Option<u64> {
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn compute_available_memory_bytes_combines_counters_and_clamps_to_total() {
        let expected = 2_470_000u64 * 16_384;
        assert_eq!(
            compute_available_memory_bytes(
                16_384,
                2_000_000,
                50_000,
                30_000,
                10_000,
                400_000,
                Some(64 * 1024 * 1024 * 1024),
            ),
            Some(expected)
        );
        // Clamps to total physical memory when counters exceed it.
        assert_eq!(
            compute_available_memory_bytes(
                16_384,
                2_000_000,
                50_000,
                30_000,
                10_000,
                400_000,
                Some(1024 * 1024),
            ),
            Some(1024 * 1024)
        );
        // Saturating subtraction when wired purgeable exceeds purgeable.
        assert_eq!(
            compute_available_memory_bytes(16_384, 100, 0, 10, 50, 20, None),
            Some(120 * 16_384)
        );
        // Negative control: zero page size is rejected.
        assert_eq!(compute_available_memory_bytes(0, 1, 2, 3, 4, 5, None), None);
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn total_memory_bytes_returns_positive_physical_ram_on_macos() {
        let bytes = total_memory_bytes().expect("hw.memsize must succeed on macOS");
        assert!(
            bytes >= 1024 * 1024 * 1024,
            "expected at least 1 GiB physical memory, got {bytes}"
        );
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn available_memory_bytes_returns_bounded_reclaimable_ram_on_macos() {
        let total = total_memory_bytes().expect("hw.memsize must succeed on macOS");
        let avail = available_memory_bytes().expect("in-process VM sysctlbyname must succeed");
        assert!(
            avail > 0,
            "expected positive available UMA bytes, got {avail}"
        );
        assert!(
            avail <= total,
            "available UMA bytes ({avail}) must not exceed total physical memory ({total})"
        );
    }
}
