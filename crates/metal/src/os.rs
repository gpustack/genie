//! The host OS build string, read from one bounded helper process.
//!
//! The namespace that isolates compiled pipelines is the tuple
//! `(metallib identity, OS build, GPU identity)`. `kern.osversion` is the
//! value that names a macOS build: `NSProcessInfo.operatingSystemVersion`
//! carries only major, minor, and patch, and several builds share those three.
//!
//! The helper names one absolute path, passes one fixed argument, and reads
//! only the child's output. It takes no caller-supplied program or argument
//! list, so it cannot become a general command runner. Nothing here is
//! `unsafe`, so reading the OS build adds no foreign function interface.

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

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(target_os = "macos")]
    #[test]
    fn total_memory_bytes_returns_positive_physical_ram_on_macos() {
        let bytes = total_memory_bytes().expect("hw.memsize must succeed on macOS");
        assert!(
            bytes >= 1024 * 1024 * 1024,
            "expected at least 1 GiB physical memory, got {bytes}"
        );
    }
}
