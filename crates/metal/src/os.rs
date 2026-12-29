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

/// Read the real XNU managed physical memory pool (`vm.pages * hw.pagesize`)
/// in bytes via `sysctlbyname`, excluding Apple Silicon firmware and MTE
/// `tag-storage` carveouts that are never available to user or Metal pages.
///
/// Falls back to [`total_memory_bytes`] (`hw.memsize`) if `vm.pages` is
/// unavailable, or returns `None` on non-macOS targets.
#[cfg(target_os = "macos")]
pub fn managed_memory_bytes() -> Option<u64> {
    let total_bytes = total_memory_bytes()?;
    let managed = sysctl_uint(c"hw.pagesize")
        .filter(|&ps| ps > 0)
        .and_then(|ps| sysctl_uint(c"vm.pages").and_then(|pages| pages.checked_mul(ps)))
        .filter(|&bytes| bytes > 0 && bytes <= total_bytes);
    Some(managed.unwrap_or(total_bytes))
}

/// Non-macOS fallback for [`managed_memory_bytes`].
#[cfg(not(target_os = "macos"))]
pub fn managed_memory_bytes() -> Option<u64> {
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

/// Per-process physical memory footprint snapshot queried via Darwin
/// `proc_pid_rusage(pid, RUSAGE_INFO_V4)`.
///
/// Snapshots returned by [`pid_memory_footprint`] uphold the monotonic
/// invariant `phys_footprint_bytes <= max_interval_phys_footprint_bytes <=
/// max_lifetime_phys_footprint_bytes` by clamping watermarks up to the
/// observed live footprint when XNU's lock-free ledger reads race with
/// concurrent page faults.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ProcessMemoryFootprint {
    /// Current physical memory footprint (`ri_phys_footprint`) in bytes.
    pub phys_footprint_bytes: u64,
    /// Lifetime peak physical memory footprint (`ri_lifetime_max_phys_footprint`)
    /// in bytes, clamped to at least `max_interval_phys_footprint_bytes`.
    pub max_lifetime_phys_footprint_bytes: u64,
    /// Interval peak physical memory footprint (`ri_interval_max_phys_footprint`)
    /// in bytes, clamped to at least `phys_footprint_bytes`.
    pub max_interval_phys_footprint_bytes: u64,
    /// Current resident set size (`ri_resident_size`) in bytes.
    pub resident_bytes: u64,
    /// Current wired memory size (`ri_wired_size`) in bytes.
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

/// Query a same-UID process's physical memory footprint via Darwin
/// `proc_pid_rusage(pid, RUSAGE_INFO_V4)` without elevated privileges or Mach
/// task ports.
///
/// Returns `None` for invalid/exited PIDs, processes owned by another UID
/// (e.g. `launchd` PID `1` when unprivileged), or non-macOS targets.
#[cfg(target_os = "macos")]
pub fn pid_memory_footprint(pid: u32) -> Option<ProcessMemoryFootprint> {
    const RUSAGE_INFO_V4: std::ffi::c_int = 4;

    extern "C" {
        fn proc_pid_rusage(
            pid: std::ffi::c_int,
            flavor: std::ffi::c_int,
            buffer: *mut std::ffi::c_void,
        ) -> std::ffi::c_int;
    }

    if pid == 0 {
        return None;
    }
    let pid_i32 = std::ffi::c_int::try_from(pid).ok()?;
    let mut info = std::mem::MaybeUninit::<RusageInfoV4>::zeroed();
    // SAFETY: `info` is a zeroed `#[repr(C)]` `RusageInfoV4` whose `296`-byte
    // layout matches Darwin `<sys/resource.h>` `RUSAGE_INFO_V4` (verified by
    // compile-time size and field-offset assertions above).
    let rc = unsafe { proc_pid_rusage(pid_i32, RUSAGE_INFO_V4, info.as_mut_ptr().cast()) };
    if rc == 0 {
        // SAFETY: `proc_pid_rusage` succeeded and populated `info`.
        let info = unsafe { info.assume_init() };
        // XNU's `proc_pid_rusage` reads live footprint, interval peak, and
        // lifetime peak from the task ledger without a cross-field lock, so a
        // concurrent page fault on another thread can make `ri_phys_footprint`
        // momentarily exceed a watermark by a few pages. Clamp the watermarks
        // up to the observed live footprint so callers always observe a
        // monotonic `phys <= interval_max <= lifetime_max` snapshot.
        let phys_footprint_bytes = info.ri_phys_footprint;
        let max_interval_phys_footprint_bytes = info
            .ri_interval_max_phys_footprint
            .max(phys_footprint_bytes);
        let max_lifetime_phys_footprint_bytes = info
            .ri_lifetime_max_phys_footprint
            .max(max_interval_phys_footprint_bytes);
        Some(ProcessMemoryFootprint {
            phys_footprint_bytes,
            max_lifetime_phys_footprint_bytes,
            max_interval_phys_footprint_bytes,
            resident_bytes: info.ri_resident_size,
            wired_bytes: info.ri_wired_size,
        })
    } else {
        None
    }
}

/// Non-macOS fallback for [`pid_memory_footprint`].
#[cfg(not(target_os = "macos"))]
pub fn pid_memory_footprint(_pid: u32) -> Option<ProcessMemoryFootprint> {
    None
}

/// Reset a same-UID process's kernel-tracked `ri_interval_max_phys_footprint`
/// watermark back to its live `ri_phys_footprint`.
///
/// Uses Darwin's undocumented `proc_reset_footprint_interval(pid)` SPI
/// exported by `libsystem_kernel.tbd` (not declared in public `<libproc.h>`).
/// Returns `false` gracefully when `rc != 0` (for example on permission errors,
/// invalid PIDs, or if a future OS release restricts the SPI).
#[cfg(target_os = "macos")]
pub fn reset_pid_footprint_interval(pid: u32) -> bool {
    extern "C" {
        fn proc_reset_footprint_interval(pid: std::ffi::c_int) -> std::ffi::c_int;
    }

    if pid == 0 {
        return false;
    }
    let Ok(pid_i32) = std::ffi::c_int::try_from(pid) else {
        return false;
    };
    // SAFETY: `proc_reset_footprint_interval` takes a single `c_int` PID and
    // returns `0` on success or `-1` with `errno` on failure.
    unsafe { proc_reset_footprint_interval(pid_i32) == 0 }
}

/// Non-macOS fallback for [`reset_pid_footprint_interval`].
#[cfg(not(target_os = "macos"))]
pub fn reset_pid_footprint_interval(_pid: u32) -> bool {
    false
}

/// Snapshot of host unified-memory page classes from Darwin `host_statistics64`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HostVmSnapshot {
    pub page_size_bytes: u64,
    pub total_bytes: u64,
    /// XNU managed page pool (`vm.pages * page_size_bytes`), excluding firmware
    /// and MTE `tag-storage` carveouts (`<= total_bytes`).
    pub managed_ram_bytes: u64,
    pub wired_bytes: u64,
    pub compressor_bytes: u64,
    pub free_bytes: u64,
    pub external_file_bytes: u64,
    pub internal_anon_bytes: u64,
    pub purgeable_reclaimable_bytes: u64,
}

/// Read live host VM page-class statistics via Mach `host_statistics64`
/// (`HOST_VM_INFO64`, rev1 prefix) in-process with zero `fork`/`exec`.
///
/// Releases the `mach_host_self()` send right via `mach_port_deallocate` on
/// every call so long-lived server processes never leak Mach ports.
#[cfg(target_os = "macos")]
pub fn host_vm_snapshot() -> Option<HostVmSnapshot> {
    const HOST_VM_INFO64: i32 = 4;
    const KERN_SUCCESS: i32 = 0;

    /// Rev1 prefix of Darwin `<mach/vm_statistics.h>` `struct vm_statistics64`
    /// (`HOST_VM_INFO64_REV1_COUNT = 38` `natural_t` words, `152` bytes).
    #[repr(C)]
    struct VmStatistics64Rev1 {
        free_count: u32,
        active_count: u32,
        inactive_count: u32,
        wire_count: u32,
        zero_fill_count: u64,
        reactivations: u64,
        pageins: u64,
        pageouts: u64,
        faults: u64,
        cow_faults: u64,
        lookups: u64,
        hits: u64,
        purges: u64,
        purgeable_count: u32,
        speculative_count: u32,
        decompressions: u64,
        compressions: u64,
        swapins: u64,
        swapouts: u64,
        compressor_page_count: u32,
        throttled_count: u32,
        external_page_count: u32,
        internal_page_count: u32,
        total_uncompressed_pages_in_compressor: u64,
    }

    extern "C" {
        static mach_task_self_: u32;
        fn mach_host_self() -> u32;
        fn mach_port_deallocate(task: u32, name: u32) -> i32;
        fn host_statistics64(
            host_priv: u32,
            flavor: i32,
            host_info64_out: *mut i32,
            host_info64_out_cnt: *mut u32,
        ) -> i32;
    }

    let page_size_bytes = sysctl_uint(c"hw.pagesize")?;
    if page_size_bytes == 0 {
        return None;
    }
    let total_bytes = total_memory_bytes()?;

    let mut stats = std::mem::MaybeUninit::<VmStatistics64Rev1>::zeroed();
    let mut count = (std::mem::size_of::<VmStatistics64Rev1>() / std::mem::size_of::<u32>()) as u32;

    // SAFETY: `mach_host_self()` returns a send right for the host port that we
    // unconditionally release via `mach_port_deallocate` immediately after the
    // `host_statistics64` query; `stats` matches `HOST_VM_INFO64_REV1_COUNT`.
    let rc = unsafe {
        let host_port = mach_host_self();
        let status = host_statistics64(
            host_port,
            HOST_VM_INFO64,
            stats.as_mut_ptr().cast::<i32>(),
            &mut count,
        );
        let _ = mach_port_deallocate(mach_task_self_, host_port);
        status
    };
    if rc != KERN_SUCCESS {
        return None;
    }
    // SAFETY: `host_statistics64` returned `KERN_SUCCESS` and populated `stats`.
    let stats = unsafe { stats.assume_init() };
    let purgeable_wired_pages = sysctl_uint(c"vm.page_purgeable_wired_count").unwrap_or(0);
    let purgeable_reclaimable_pages =
        u64::from(stats.purgeable_count).saturating_sub(purgeable_wired_pages);
    let managed_ram_bytes = sysctl_uint(c"vm.pages")
        .and_then(|pages| pages.checked_mul(page_size_bytes))
        .filter(|&bytes| bytes > 0 && bytes <= total_bytes)
        .unwrap_or(total_bytes);

    Some(HostVmSnapshot {
        page_size_bytes,
        total_bytes,
        managed_ram_bytes,
        wired_bytes: u64::from(stats.wire_count).saturating_mul(page_size_bytes),
        compressor_bytes: u64::from(stats.compressor_page_count).saturating_mul(page_size_bytes),
        free_bytes: u64::from(stats.free_count).saturating_mul(page_size_bytes),
        external_file_bytes: u64::from(stats.external_page_count).saturating_mul(page_size_bytes),
        internal_anon_bytes: u64::from(stats.internal_page_count).saturating_mul(page_size_bytes),
        purgeable_reclaimable_bytes: purgeable_reclaimable_pages.saturating_mul(page_size_bytes),
    })
}

/// Non-macOS fallback for [`host_vm_snapshot`].
#[cfg(not(target_os = "macos"))]
pub fn host_vm_snapshot() -> Option<HostVmSnapshot> {
    None
}

/// Minimum UBC file-cache floor (`1 GiB`) used when bounding XNU's
/// `vm_page_filecache_min` reserve during active shard streaming.
const MIN_STREAMING_UBC_RESERVE_BYTES: u64 = 1 << 30;

/// Compute the maximum live wireable unified-memory ceiling available to Genie
/// from a [`HostVmSnapshot`] with explicit Metal working-set and shard-streaming
/// conservation:
///
/// - Uses XNU's real managed page pool (`managed_ram_bytes = vm.pages * page_size`,
///   falling back to `total_bytes` when `managed_ram_bytes == 0`) so firmware and
///   Apple10 MTE `tag-storage` carveouts are never treated as allocatable RAM.
/// - Subtracts other processes' non-purgeable footprint
///   `occupied_other = (wired + internal_anon + compressor).saturating_sub(already_wired_by_process_bytes)`.
/// - When `is_streaming_shards` is true, reserves XNU's protected VFS file-cache
///   floor `ubc_reserve = min(managed_ram_bytes / 10, max(external_file_bytes, 1 GiB))`
///   so cold shard reads do not drive `vm_page_free_count` into VM compressor / NVMe swap thrash.
/// - When `recommended_max_working_set_bytes` is supplied, also enforces the
///   system-wide IOGPU ceiling `recommended_max_working_set_bytes - wired_other`.
///
/// Returns `None` if `snapshot.total_bytes == 0` or `snapshot.page_size_bytes == 0`.
pub fn compute_live_wireable_genie_ceiling_for_device(
    snapshot: HostVmSnapshot,
    already_wired_by_process_bytes: u64,
    os_reserve_bytes: u64,
    recommended_max_working_set_bytes: Option<u64>,
    is_streaming_shards: bool,
) -> Option<u64> {
    if snapshot.total_bytes == 0 || snapshot.page_size_bytes == 0 {
        return None;
    }
    let managed_ram_bytes = if snapshot.managed_ram_bytes > 0 {
        snapshot.managed_ram_bytes.min(snapshot.total_bytes)
    } else {
        snapshot.total_bytes
    };
    let wired_other = snapshot
        .wired_bytes
        .saturating_sub(already_wired_by_process_bytes);
    let occupied_other = snapshot
        .wired_bytes
        .saturating_add(snapshot.internal_anon_bytes)
        .saturating_add(snapshot.compressor_bytes)
        .saturating_sub(already_wired_by_process_bytes);
    let ubc_reserve = if is_streaming_shards {
        (managed_ram_bytes / 10).min(
            snapshot
                .external_file_bytes
                .max(MIN_STREAMING_UBC_RESERVE_BYTES),
        )
    } else {
        0
    };
    let ram_safe = managed_ram_bytes
        .saturating_sub(occupied_other)
        .saturating_sub(ubc_reserve)
        .saturating_sub(os_reserve_bytes);
    let ceiling = match recommended_max_working_set_bytes.filter(|&ws| ws > 0) {
        Some(ws) => ram_safe.min(ws.saturating_sub(wired_other)),
        None => ram_safe,
    };
    Some(ceiling)
}

/// Compute the maximum live wireable unified-memory ceiling available to Genie
/// from a [`HostVmSnapshot`]:
///
/// `B_occupied_other = (B_wired + B_internal_anon + B_compressor).saturating_sub(already_wired_by_process_bytes)`
/// `B_live_genie_ceil = B_managed - B_occupied_other - os_reserve_bytes`
///
/// Backward-compatible wrapper around [`compute_live_wireable_genie_ceiling_for_device`]
/// without an IOGPU working-set cap or streaming UBC reserve.
pub fn compute_live_wireable_genie_ceiling_bytes(
    snapshot: HostVmSnapshot,
    already_wired_by_process_bytes: u64,
    os_reserve_bytes: u64,
) -> Option<u64> {
    compute_live_wireable_genie_ceiling_for_device(
        snapshot,
        already_wired_by_process_bytes,
        os_reserve_bytes,
        None,
        false,
    )
}

/// Query the live host VM state and compute the maximum wireable unified-memory
/// ceiling available to Genie with Metal device working-set and shard-streaming
/// UBC conservation.
pub fn live_wireable_genie_ceiling_for_device(
    already_wired_by_process_bytes: u64,
    os_reserve_bytes: u64,
    recommended_max_working_set_bytes: Option<u64>,
    is_streaming_shards: bool,
) -> Option<u64> {
    let snapshot = host_vm_snapshot()?;
    compute_live_wireable_genie_ceiling_for_device(
        snapshot,
        already_wired_by_process_bytes,
        os_reserve_bytes,
        recommended_max_working_set_bytes,
        is_streaming_shards,
    )
}

/// Query the live host VM state and compute the maximum wireable unified-memory
/// ceiling available to Genie (`B_managed - B_occupied_other - os_reserve_bytes`).
pub fn live_wireable_genie_ceiling_bytes(
    already_wired_by_process_bytes: u64,
    os_reserve_bytes: u64,
) -> Option<u64> {
    let snapshot = host_vm_snapshot()?;
    compute_live_wireable_genie_ceiling_bytes(
        snapshot,
        already_wired_by_process_bytes,
        os_reserve_bytes,
    )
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

    #[test]
    fn compute_live_wireable_genie_ceiling_clamps_monotonically_and_rejects_zero() {
        const GIB: u64 = 1024 * 1024 * 1024;
        let snap = HostVmSnapshot {
            page_size_bytes: 16_384,
            total_bytes: 64 * GIB,
            managed_ram_bytes: 64 * GIB,
            wired_bytes: 18 * GIB,
            compressor_bytes: 7 * GIB,
            free_bytes: 20 * GIB,
            external_file_bytes: 10 * GIB,
            internal_anon_bytes: 9 * GIB,
            purgeable_reclaimable_bytes: 0,
        };
        let os_reserve = 6 * GIB;
        // 64 - (18 + 9 + 7 - 0) - 6 = 24 GiB
        let c0 = compute_live_wireable_genie_ceiling_bytes(snap, 0, os_reserve).unwrap();
        assert_eq!(c0, 24 * GIB);

        // Process already allocated 5 GiB of the 34 GiB occupied -> occupied_other = 29 GiB -> ceiling = 29 GiB.
        let c_proc = compute_live_wireable_genie_ceiling_bytes(snap, 5 * GIB, os_reserve).unwrap();
        assert_eq!(c_proc, 29 * GIB);

        // Rising wired, internal_anon, or compressor memory monotonically reduces the ceiling.
        let more_wired = HostVmSnapshot {
            wired_bytes: 28 * GIB,
            ..snap
        };
        let c_wired = compute_live_wireable_genie_ceiling_bytes(more_wired, 0, os_reserve).unwrap();
        assert!(c_wired < c0);
        assert_eq!(c_wired, 14 * GIB);

        let more_anon = HostVmSnapshot {
            internal_anon_bytes: 19 * GIB,
            ..snap
        };
        let c_anon = compute_live_wireable_genie_ceiling_bytes(more_anon, 0, os_reserve).unwrap();
        assert!(c_anon < c0);
        assert_eq!(c_anon, 14 * GIB);

        let more_comp = HostVmSnapshot {
            compressor_bytes: 20 * GIB,
            ..snap
        };
        let c_comp = compute_live_wireable_genie_ceiling_bytes(more_comp, 0, os_reserve).unwrap();
        assert!(c_comp < c0);
        assert_eq!(c_comp, 11 * GIB);

        // Saturates cleanly to 0 when wired + compressor + reserve exceed total.
        let saturated = HostVmSnapshot {
            wired_bytes: 40 * GIB,
            compressor_bytes: 30 * GIB,
            ..snap
        };
        assert_eq!(
            compute_live_wireable_genie_ceiling_bytes(saturated, 0, os_reserve),
            Some(0)
        );

        // Negative controls: zero total or zero page size are rejected.
        assert_eq!(
            compute_live_wireable_genie_ceiling_bytes(
                HostVmSnapshot {
                    total_bytes: 0,
                    ..snap
                },
                0,
                os_reserve,
            ),
            None
        );
        assert_eq!(
            compute_live_wireable_genie_ceiling_bytes(
                HostVmSnapshot {
                    page_size_bytes: 0,
                    ..snap
                },
                0,
                os_reserve,
            ),
            None
        );
    }

    #[test]
    fn compute_live_wireable_genie_ceiling_for_device_models_m5_max_and_m2_ultra() {
        const MIB: u64 = 1024 * 1024;
        const GIB: u64 = 1024 * MIB;

        // 64 GiB M5 Max (Apple10): vm.pages = 62.53 GiB (excluding MTE tag-storage carveout),
        // recommendedMaxWorkingSetSize = 48 GiB, idle desktop wired + anon + compressor.
        let m5_managed = 4_098_212u64 * 16_384; // 62.5337 GiB
        let m5_snap = HostVmSnapshot {
            page_size_bytes: 16_384,
            total_bytes: 64 * GIB,
            managed_ram_bytes: m5_managed,
            wired_bytes: 5_837 * MIB,          // 5.70 GiB
            compressor_bytes: 2_540 * MIB,     // 2.48 GiB
            free_bytes: 22_804 * MIB,          // 22.27 GiB
            external_file_bytes: 20_541 * MIB, // 20.06 GiB
            internal_anon_bytes: 13_855 * MIB, // 13.53 GiB
            purgeable_reclaimable_bytes: 0,
        };
        let m5_os_reserve = m5_managed / 10;
        let m5_ceil_streaming = compute_live_wireable_genie_ceiling_for_device(
            m5_snap,
            0,
            m5_os_reserve,
            Some(48 * GIB),
            true,
        )
        .unwrap();
        // 62.53 - (5.70 + 13.53 + 2.48) - 6.25 (UBC) - 6.25 (OS) ~= 28.3 GiB
        // (leaving ~19-20 GiB MoE pool after ~8.5-9.2 GiB fixed trunk/KV/spec).
        assert!(
            (27 * GIB..=30 * GIB).contains(&m5_ceil_streaming),
            "expected M5 Max streaming ceiling in [27, 30] GiB, got {:.2} GiB",
            m5_ceil_streaming as f64 / GIB as f64
        );

        // When IOGPU working set minus wired_other is tighter than RAM safe ceiling,
        // `B_iogpu_safe` enforces the cap.
        let m5_heavy_wired = HostVmSnapshot {
            wired_bytes: 18 * GIB,
            internal_anon_bytes: 2 * GIB,
            compressor_bytes: 0,
            ..m5_snap
        };
        let iogpu_bound = compute_live_wireable_genie_ceiling_for_device(
            m5_heavy_wired,
            0,
            m5_os_reserve,
            Some(48 * GIB),
            false,
        )
        .unwrap();
        assert_eq!(iogpu_bound, 30 * GIB);

        // 192 GiB M2 Ultra: FullResident (~54 GiB total) easily fits inside ceiling (~132 GiB).
        let m2u_snap = HostVmSnapshot {
            page_size_bytes: 16_384,
            total_bytes: 192 * GIB,
            managed_ram_bytes: 190 * GIB,
            wired_bytes: 12 * GIB,
            compressor_bytes: 0,
            free_bytes: 120 * GIB,
            external_file_bytes: 40 * GIB,
            internal_anon_bytes: 15 * GIB,
            purgeable_reclaimable_bytes: 0,
        };
        let m2u_os_reserve = 19 * GIB;
        let m2u_ceil_full = compute_live_wireable_genie_ceiling_for_device(
            m2u_snap,
            0,
            m2u_os_reserve,
            Some(144 * GIB),
            false,
        )
        .unwrap();
        // ram_safe = 190 - 27 - 19 = 144 GiB, iogpu_safe = 144 - 12 = 132 GiB -> 132 GiB.
        assert_eq!(m2u_ceil_full, 132 * GIB);
        let m2u_ceil_streaming = compute_live_wireable_genie_ceiling_for_device(
            m2u_snap,
            0,
            m2u_os_reserve,
            Some(144 * GIB),
            true,
        )
        .unwrap();
        // ram_safe = 190 - 27 - 19 (UBC) - 19 (OS) = 125 GiB -> still >> 54 GiB checkpoint!
        assert_eq!(m2u_ceil_streaming, 125 * GIB);
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn host_vm_snapshot_returns_valid_counters_on_macos() {
        let snap = host_vm_snapshot().expect("host_statistics64 must succeed on macOS");
        assert!(snap.page_size_bytes >= 4096);
        assert!(snap.total_bytes >= 1024 * 1024 * 1024);
        assert!(
            snap.managed_ram_bytes > 0 && snap.managed_ram_bytes <= snap.total_bytes,
            "expected 0 < managed_ram_bytes ({}) <= total_bytes ({})",
            snap.managed_ram_bytes,
            snap.total_bytes
        );
        let managed = managed_memory_bytes().expect("managed_memory_bytes must succeed on macOS");
        assert_eq!(managed, snap.managed_ram_bytes);
        assert!(
            snap.wired_bytes > 0 && snap.wired_bytes < snap.total_bytes,
            "expected 0 < wired_bytes ({}) < total_bytes ({})",
            snap.wired_bytes,
            snap.total_bytes
        );
        let os_reserve = (snap.managed_ram_bytes / 10).max(2 * 1024 * 1024 * 1024);
        let ceil = live_wireable_genie_ceiling_bytes(0, os_reserve)
            .expect("live ceiling must succeed on macOS");
        assert!(ceil <= snap.managed_ram_bytes);
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn host_vm_snapshot_does_not_leak_mach_port_send_rights() {
        const MACH_PORT_RIGHT_SEND: u32 = 0;
        const KERN_SUCCESS: i32 = 0;
        extern "C" {
            static mach_task_self_: u32;
            fn mach_host_self() -> u32;
            fn mach_port_deallocate(task: u32, name: u32) -> i32;
            fn mach_port_get_refs(task: u32, name: u32, right: u32, refs: *mut u32) -> i32;
        }

        // Obtain the host port name once and check its send-right refcount before
        // and after 10,000 `host_vm_snapshot()` calls.
        let read_host_send_refs = || -> u32 {
            let mut refs: u32 = 0;
            // SAFETY: `mach_host_self()` increments send refs by 1, we read the
            // count, and immediately release our temporary ref.
            unsafe {
                let host = mach_host_self();
                let rc = mach_port_get_refs(mach_task_self_, host, MACH_PORT_RIGHT_SEND, &mut refs);
                let _ = mach_port_deallocate(mach_task_self_, host);
                assert_eq!(rc, KERN_SUCCESS, "mach_port_get_refs failed with {rc}");
            }
            refs
        };

        let before = read_host_send_refs();
        const CALLS: u32 = 10_000;
        for _ in 0..CALLS {
            let snap = host_vm_snapshot().expect("host_vm_snapshot failed inside leak test");
            assert!(snap.total_bytes > 0);
        }
        let after = read_host_send_refs();
        // Parallel test threads (e.g. Metal device initialization) may legitimately
        // acquire a few process-global `mach_host_self()` send rights concurrently;
        // any per-call leak across 10,000 calls would increase `after` by ~10,000.
        let delta = after.saturating_sub(before);
        assert!(
            delta < 64,
            "host_vm_snapshot leaked Mach host port send rights over {CALLS} calls: before={before}, after={after} (delta={delta})"
        );
    }

    /// Serialize tests that mutate or assert tightly on the current process's
    /// XNU physical-footprint ledger. `proc_pid_rusage` samples live footprint
    /// and lifetime/interval watermarks non-atomically, so concurrent 36 MiB
    /// anonymous `mmap` faults or `proc_reset_footprint_interval` calls on the
    /// same PID can cause `phys_footprint` to momentarily exceed sampled peaks
    /// or diverge from `task_vm_info`.
    #[cfg(target_os = "macos")]
    static SELF_FOOTPRINT_TEST_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

    #[cfg(target_os = "macos")]
    #[test]
    fn pid_memory_footprint_matches_task_vm_info_for_self() {
        let _guard = SELF_FOOTPRINT_TEST_LOCK
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let pid = std::process::id();
        let rusage = pid_memory_footprint(pid).expect("proc_pid_rusage must succeed for self");
        let task_vm = process_phys_footprint_bytes().expect("task_info must succeed for self");
        assert!(rusage.phys_footprint_bytes > 0);
        assert!(
            rusage.max_lifetime_phys_footprint_bytes >= rusage.phys_footprint_bytes,
            "lifetime max ({}) < phys_footprint ({}) [interval_max={}, task_vm={}]",
            rusage.max_lifetime_phys_footprint_bytes,
            rusage.phys_footprint_bytes,
            rusage.max_interval_phys_footprint_bytes,
            task_vm
        );
        assert!(
            rusage.max_interval_phys_footprint_bytes >= rusage.phys_footprint_bytes,
            "interval max ({}) < phys_footprint ({}) [lifetime_max={}, task_vm={}]",
            rusage.max_interval_phys_footprint_bytes,
            rusage.phys_footprint_bytes,
            rusage.max_lifetime_phys_footprint_bytes,
            task_vm
        );
        let diff = rusage.phys_footprint_bytes.abs_diff(task_vm);
        assert!(
            diff <= 4 * 1024 * 1024,
            "proc_pid_rusage ({}) and task_vm_info ({}) diverged by {} bytes",
            rusage.phys_footprint_bytes,
            task_vm,
            diff
        );
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn pid_memory_footprint_rejects_invalid_exited_and_root_pids() {
        extern "C" {
            fn geteuid() -> u32;
        }

        assert_eq!(pid_memory_footprint(0), None);
        assert_eq!(pid_memory_footprint(u32::MAX), None);
        assert!(!reset_pid_footprint_interval(0));
        assert!(!reset_pid_footprint_interval(u32::MAX));

        // Spawn and reap a short-lived child so its PID is known to have exited.
        let mut child = std::process::Command::new("/usr/bin/true")
            .spawn()
            .expect("spawn /usr/bin/true");
        let exited_pid = child.id();
        let status = child.wait().expect("reap /usr/bin/true");
        assert!(status.success());
        assert_eq!(
            pid_memory_footprint(exited_pid),
            None,
            "exited PID {exited_pid} must return None"
        );
        assert!(
            !reset_pid_footprint_interval(exited_pid),
            "exited PID {exited_pid} interval reset must return false"
        );

        // SAFETY: `geteuid` is a thread-safe POSIX query with no preconditions.
        if unsafe { geteuid() } != 0 {
            assert_eq!(
                pid_memory_footprint(1),
                None,
                "unprivileged query for root PID 1 must return None"
            );
            assert!(
                !reset_pid_footprint_interval(1),
                "unprivileged interval reset for root PID 1 must return false"
            );
        }
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn pid_memory_footprint_tracks_and_resets_interval_peak_via_anonymous_mmap() {
        let _guard = SELF_FOOTPRINT_TEST_LOCK
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        const EXPECTED_DELTA_BYTES: u64 = 32 * 1024 * 1024;
        // Reserve 36 MiB so concurrent test-thread stack/heap churn (~a few OS
        // pages) cannot pull the observed delta slightly below 32 MiB.
        const SPIKE_BYTES: usize = 36 * 1024 * 1024;
        const SLACK_BYTES: u64 = 8 * 1024 * 1024;

        let pid = std::process::id();
        assert!(
            reset_pid_footprint_interval(pid),
            "proc_reset_footprint_interval must succeed for self"
        );
        let baseline = pid_memory_footprint(pid).expect("baseline self footprint");

        let page_size = crate::darwin_vm::os_page_size();
        let mapping = crate::darwin_vm::reserve_anonymous(SPIKE_BYTES)
            .expect("reserve 36 MiB anonymous mmap");
        // Fault every OS page so XNU charges the allocation to phys_footprint.
        // SAFETY: `mapping` owns `SPIKE_BYTES` writable bytes reserved via `MAP_ANON`.
        unsafe {
            let base = mapping.as_ptr().cast::<u8>();
            let mut offset = 0usize;
            while offset < SPIKE_BYTES {
                base.add(offset).write_volatile(0xA5);
                offset += page_size;
            }
        }

        let spiked = pid_memory_footprint(pid).expect("spiked self footprint");
        let interval_delta = spiked
            .max_interval_phys_footprint_bytes
            .saturating_sub(baseline.phys_footprint_bytes);
        assert!(
            interval_delta >= EXPECTED_DELTA_BYTES,
            "expected interval peak delta >= {EXPECTED_DELTA_BYTES} bytes, got {interval_delta} (baseline={}, interval_max={})",
            baseline.phys_footprint_bytes,
            spiked.max_interval_phys_footprint_bytes
        );

        // Release via `munmap` (unlike `libmalloc` / `Vec`, XNU drops the anonymous
        // VM region immediately from `phys_footprint`).
        crate::darwin_vm::unmap_anonymous(mapping.as_ptr(), SPIKE_BYTES);

        let after_unmap = pid_memory_footprint(pid).expect("post-unmap self footprint");
        assert!(
            after_unmap.phys_footprint_bytes + (SPIKE_BYTES as u64 / 2)
                < spiked.phys_footprint_bytes,
            "expected phys_footprint to drop after munmap: spiked={}, after_unmap={}",
            spiked.phys_footprint_bytes,
            after_unmap.phys_footprint_bytes
        );
        assert!(
            after_unmap.max_interval_phys_footprint_bytes
                >= spiked.max_interval_phys_footprint_bytes,
            "interval peak must stay elevated prior to reset"
        );

        assert!(
            reset_pid_footprint_interval(pid),
            "interval reset must succeed after munmap"
        );
        let after_reset = pid_memory_footprint(pid).expect("post-reset self footprint");
        assert!(
            after_reset.max_interval_phys_footprint_bytes
                < spiked.max_interval_phys_footprint_bytes,
            "interval peak must drop after reset: spiked={}, after_reset={}",
            spiked.max_interval_phys_footprint_bytes,
            after_reset.max_interval_phys_footprint_bytes
        );
        assert!(
            after_reset
                .max_interval_phys_footprint_bytes
                .saturating_sub(after_reset.phys_footprint_bytes)
                <= SLACK_BYTES,
            "interval peak after reset ({}) should sit near live phys_footprint ({})",
            after_reset.max_interval_phys_footprint_bytes,
            after_reset.phys_footprint_bytes
        );
        assert!(
            after_reset.max_lifetime_phys_footprint_bytes
                >= spiked.max_interval_phys_footprint_bytes,
            "lifetime max ({}) must remain elevated at or above spike ({})",
            after_reset.max_lifetime_phys_footprint_bytes,
            spiked.max_interval_phys_footprint_bytes
        );
    }
}
