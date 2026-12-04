//! Model-agnostic asynchronous NVMe-to-Metal I/O transport.
//!
//! Wraps Metal's `MTLIOCommandQueue` and `MTLIOFileHandle` (`MetalIoTransport`)
//! alongside a page-cache-bypassing POSIX `pread` fallback (`PreadTransport`)
//! for streaming weight slices and row ranges from indexed shard files directly
//! into `MTLBuffer` storage.

use std::fmt;
use std::fs::{self, File};
use std::path::{Path, PathBuf};

#[cfg(unix)]
use std::os::unix::fs::FileExt;

use mtl::prelude::{ProtocolObject, Retained};
use mtl::{
    MTLBuffer, MTLDeviceExt, MTLIOCommandBuffer, MTLIOCommandBufferExt, MTLIOCommandQueue,
    MTLIOCommandQueueDescriptor, MTLIOCommandQueueExt, MTLIOCommandQueueType, MTLIOFileHandle,
    MTLIOFileHandleExt, MTLIOPriority, MTLIOStatus, MTLSharedEvent,
};

use crate::nn::{Buffer, Device, GpuError};

/// Environment variable selecting the I/O transport backend (`metal`, `pread`,
/// or `auto`).
pub const IO_TRANSPORT_ENV: &str = "GENIE_IO_TRANSPORT";

/// Debug label attached to the `MTLIOCommandQueue`.
pub const IO_QUEUE_LABEL: &str = "genie.io";

/// Debug label attached to submitted `MTLIOCommandBuffer` instances.
pub const IO_COMMAND_BUFFER_LABEL: &str = "genie.io.batch";

/// Host wait timeout (in milliseconds) for `PreadTransport` `MTLSharedEvent`
/// fences, exceeding macOS GPU command buffer watchdog limits so failed GPU
/// work never hangs the host process indefinitely.
const DEFAULT_EVENT_WAIT_TIMEOUT_MS: u64 = 30_000;

#[cfg(target_os = "macos")]
const F_RDAHEAD: std::ffi::c_int = 45;

#[cfg(target_os = "macos")]
const F_NOCACHE: std::ffi::c_int = 48;

/// Errors returned by shard I/O transport creation, validation, or execution.
#[derive(Debug)]
pub enum IoError {
    /// Failed to create an `MTLIOCommandQueue` on the Metal device.
    QueueCreate(String),
    /// Failed to open or inspect a shard file on disk.
    FileOpen {
        /// Path of the shard file that could not be opened.
        path: PathBuf,
        /// Underlying OS or Metal failure description.
        reason: String,
    },
    /// Referenced shard index is outside `0..count`.
    InvalidShardIndex {
        /// Requested shard index.
        index: usize,
        /// Number of shards opened by the transport.
        count: usize,
    },
    /// Requested file byte range overflows or exceeds the shard's byte length.
    RangeOutOfBounds {
        /// Shard index of the out-of-bounds read.
        shard_index: usize,
        /// Starting byte offset in the shard file.
        file_offset: u64,
        /// Number of bytes requested.
        byte_len: usize,
        /// Total byte length of the shard file.
        file_len: u64,
    },
    /// Destination buffer offset and byte length overflow or exceed the buffer view.
    BufferOutOfBounds {
        /// Starting byte offset relative to the destination [`Buffer`] view.
        dst_offset: usize,
        /// Number of bytes requested.
        byte_len: usize,
        /// Byte length of the destination [`Buffer`] view.
        buffer_len: usize,
    },
    /// An asynchronous or fenced I/O command buffer did not finish cleanly.
    TransferFailed {
        /// Reported terminal command buffer status.
        status: String,
        /// Underlying device or timeout failure description.
        reason: String,
    },
    /// Invalid transport configuration or environment variable value.
    InvalidConfig(String),
    /// Host POSIX I/O failure.
    Io(std::io::Error),
    /// Device buffer or runtime failure.
    Gpu(GpuError),
}

impl fmt::Display for IoError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::QueueCreate(reason) => {
                write!(formatter, "cannot create MTLIOCommandQueue: {reason}")
            }
            Self::FileOpen { path, reason } => {
                write!(
                    formatter,
                    "cannot open shard '{}': {reason}",
                    path.display()
                )
            }
            Self::InvalidShardIndex { index, count } => write!(
                formatter,
                "shard index {index} is out of bounds for {count} opened shard(s)"
            ),
            Self::RangeOutOfBounds {
                shard_index,
                file_offset,
                byte_len,
                file_len,
            } => write!(
                formatter,
                "shard {shard_index} read at offset {file_offset} of {byte_len} bytes \
                 exceeds file length {file_len}"
            ),
            Self::BufferOutOfBounds {
                dst_offset,
                byte_len,
                buffer_len,
            } => write!(
                formatter,
                "destination write at offset {dst_offset} of {byte_len} bytes \
                 exceeds buffer length {buffer_len}"
            ),
            Self::TransferFailed { status, reason } => write!(
                formatter,
                "I/O transfer failed with status {status}: {reason}"
            ),
            Self::InvalidConfig(reason) => {
                write!(formatter, "invalid I/O transport config: {reason}")
            }
            Self::Io(error) => write!(formatter, "host I/O error: {error}"),
            Self::Gpu(error) => write!(formatter, "GPU buffer error: {error}"),
        }
    }
}

impl std::error::Error for IoError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Io(error) => Some(error),
            Self::Gpu(error) => Some(error),
            Self::QueueCreate(_)
            | Self::FileOpen { .. }
            | Self::InvalidShardIndex { .. }
            | Self::RangeOutOfBounds { .. }
            | Self::BufferOutOfBounds { .. }
            | Self::TransferFailed { .. }
            | Self::InvalidConfig(_) => None,
        }
    }
}

impl From<std::io::Error> for IoError {
    fn from(error: std::io::Error) -> Self {
        Self::Io(error)
    }
}

impl From<GpuError> for IoError {
    fn from(error: GpuError) -> Self {
        Self::Gpu(error)
    }
}

/// One contiguous byte range to transfer from an indexed shard file into a
/// destination [`Buffer`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ShardReadSpan {
    /// Index of the source shard in the transport's shard table.
    pub shard_index: usize,
    /// Starting byte offset inside the source shard file (arbitrary alignment).
    pub file_offset: u64,
    /// Number of bytes to read.
    pub byte_len: usize,
    /// Starting byte offset inside the destination [`Buffer`] view.
    pub dst_offset: usize,
}

/// One read operation in a batched transport submission.
#[derive(Clone, Copy)]
pub struct IoBatchOp<'a> {
    /// Source shard range and destination buffer offset.
    pub span: ShardReadSpan,
    /// Destination Metal buffer view.
    pub dst: &'a Buffer,
}

impl fmt::Debug for IoBatchOp<'_> {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("IoBatchOp")
            .field("span", &self.span)
            .field("dst_len", &self.dst.len())
            .finish()
    }
}

/// Shared-event fence that an I/O batch waits on before overwriting destination
/// buffers.
#[derive(Clone, Copy)]
pub struct IoWaitFence<'a> {
    /// Shared event raised by preceding GPU work.
    pub event: &'a ProtocolObject<dyn MTLSharedEvent>,
    /// Minimum signaled value required before the I/O reads begin.
    pub value: u64,
}

impl fmt::Debug for IoWaitFence<'_> {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("IoWaitFence")
            .field("value", &self.value)
            .finish()
    }
}

/// Shared-event fence that an I/O batch raises after all reads in the batch
/// complete cleanly.
#[derive(Clone, Copy)]
pub struct IoSignalFence<'a> {
    /// Shared event observed by subsequent GPU or host work.
    pub event: &'a ProtocolObject<dyn MTLSharedEvent>,
    /// Value signaled once all transfers in the batch finish.
    pub value: u64,
}

impl fmt::Debug for IoSignalFence<'_> {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("IoSignalFence")
            .field("value", &self.value)
            .finish()
    }
}

enum IoSubmissionInner {
    Completed,
    Metal(Retained<ProtocolObject<dyn MTLIOCommandBuffer>>),
}

/// Handle to an in-flight or completed I/O batch submission.
pub struct IoSubmission {
    inner: IoSubmissionInner,
}

impl IoSubmission {
    fn completed() -> Self {
        Self {
            inner: IoSubmissionInner::Completed,
        }
    }

    fn from_metal(command_buffer: Retained<ProtocolObject<dyn MTLIOCommandBuffer>>) -> Self {
        Self {
            inner: IoSubmissionInner::Metal(command_buffer),
        }
    }

    /// Block until the batch finishes and verify that all transfers completed
    /// with `MTLIOStatus::Complete`.
    pub fn wait_until_completed(&self) -> Result<(), IoError> {
        match &self.inner {
            IoSubmissionInner::Completed => Ok(()),
            IoSubmissionInner::Metal(command_buffer) => {
                command_buffer.wait_until_completed();
                let status = command_buffer.status();
                if status != MTLIOStatus::Complete {
                    let reason = command_buffer
                        .error()
                        .map(|error| error.to_string())
                        .unwrap_or_else(|| "no MTLIOCommandBuffer error was reported".to_string());
                    return Err(IoError::TransferFailed {
                        status: format!("{status:?}"),
                        reason,
                    });
                }
                Ok(())
            }
        }
    }
}

/// Model-agnostic shard byte-range transport into [`Buffer`] destinations.
pub trait ExpertIoTransport: Send + Sync {
    /// Number of shard files managed by this transport.
    fn shard_count(&self) -> usize;

    /// Total byte length of `shard_index`.
    fn shard_len(&self, shard_index: usize) -> Result<u64, IoError>;

    /// Validate and submit a batch of shard reads with optional wait and signal
    /// fences.
    fn submit_batch(
        &self,
        ops: &[IoBatchOp<'_>],
        wait: Option<IoWaitFence<'_>>,
        signal: Option<IoSignalFence<'_>>,
    ) -> Result<IoSubmission, IoError>;

    /// Validate, submit, and synchronously wait for a batch of shard reads.
    fn load_batch_sync(
        &self,
        ops: &[IoBatchOp<'_>],
        wait: Option<IoWaitFence<'_>>,
    ) -> Result<(), IoError> {
        let submission = self.submit_batch(ops, wait, None)?;
        submission.wait_until_completed()
    }

    /// Short backend identifier (`"metal"` or `"pread"`).
    fn name(&self) -> &'static str;
}

/// Validate every [`IoBatchOp`] against shard bounds and destination [`Buffer`]
/// bounds before touching hardware queues, waiting on fences, or mutating memory.
fn validate_batch_ops(shard_lens: &[u64], ops: &[IoBatchOp<'_>]) -> Result<(), IoError> {
    let count = shard_lens.len();
    for op in ops {
        let span = op.span;
        let Some(&file_len) = shard_lens.get(span.shard_index) else {
            return Err(IoError::InvalidShardIndex {
                index: span.shard_index,
                count,
            });
        };
        let byte_len_u64 = u64::try_from(span.byte_len).map_err(|_| IoError::RangeOutOfBounds {
            shard_index: span.shard_index,
            file_offset: span.file_offset,
            byte_len: span.byte_len,
            file_len,
        })?;
        let Some(file_end) = span.file_offset.checked_add(byte_len_u64) else {
            return Err(IoError::RangeOutOfBounds {
                shard_index: span.shard_index,
                file_offset: span.file_offset,
                byte_len: span.byte_len,
                file_len,
            });
        };
        if file_end > file_len || usize::try_from(span.file_offset).is_err() {
            return Err(IoError::RangeOutOfBounds {
                shard_index: span.shard_index,
                file_offset: span.file_offset,
                byte_len: span.byte_len,
                file_len,
            });
        }
        let buffer_len = op.dst.len();
        let raw_buffer_len = op.dst.raw_buffer().length();
        let dst_end = span.dst_offset.checked_add(span.byte_len);
        let raw_end = op
            .dst
            .span_offset()
            .checked_add(span.dst_offset)
            .and_then(|start| start.checked_add(span.byte_len));
        if dst_end.is_none_or(|end| end > buffer_len)
            || raw_end.is_none_or(|end| end > raw_buffer_len)
        {
            return Err(IoError::BufferOutOfBounds {
                dst_offset: span.dst_offset,
                byte_len: span.byte_len,
                buffer_len,
            });
        }
    }
    Ok(())
}

/// Asynchronous NVMe-to-Metal DMA transport backed by `MTLIOCommandQueue`.
pub struct MetalIoTransport {
    queue: Retained<ProtocolObject<dyn MTLIOCommandQueue>>,
    handles: Vec<Retained<ProtocolObject<dyn MTLIOFileHandle>>>,
    shard_lens: Vec<u64>,
}

impl MetalIoTransport {
    /// Open a concurrent high-priority `MTLIOCommandQueue` and file handles for
    /// `shard_paths`.
    pub fn open(device: &Device, shard_paths: &[PathBuf]) -> Result<Self, IoError> {
        objc2::rc::autoreleasepool(|_| {
            let descriptor = MTLIOCommandQueueDescriptor::new();
            descriptor.set_queue_type(MTLIOCommandQueueType::Concurrent);
            descriptor.set_priority(MTLIOPriority::High);
            let queue = device
                .raw_device()
                .new_io_command_queue_with_descriptor(&descriptor)
                .map_err(|error| IoError::QueueCreate(error.to_string()))?;
            queue.set_label(Some(IO_QUEUE_LABEL));

            let mut handles = Vec::with_capacity(shard_paths.len());
            let mut shard_lens = Vec::with_capacity(shard_paths.len());
            for path in shard_paths {
                let canonical = fs::canonicalize(path).map_err(|error| IoError::FileOpen {
                    path: path.clone(),
                    reason: error.to_string(),
                })?;
                let meta = fs::metadata(&canonical).map_err(|error| IoError::FileOpen {
                    path: path.clone(),
                    reason: error.to_string(),
                })?;
                if !meta.is_file() {
                    return Err(IoError::FileOpen {
                        path: path.clone(),
                        reason: "path is not a regular file".to_string(),
                    });
                }
                let handle = device
                    .raw_device()
                    .new_io_file_handle_with_url(&canonical)
                    .map_err(|error| IoError::FileOpen {
                        path: path.clone(),
                        reason: error.to_string(),
                    })?;
                if let Some(name) = path.file_name().and_then(|n| n.to_str()) {
                    handle.set_label(Some(name));
                }
                handles.push(handle);
                shard_lens.push(meta.len());
            }

            Ok(Self {
                queue,
                handles,
                shard_lens,
            })
        })
    }
}

impl ExpertIoTransport for MetalIoTransport {
    fn shard_count(&self) -> usize {
        self.shard_lens.len()
    }

    fn shard_len(&self, shard_index: usize) -> Result<u64, IoError> {
        self.shard_lens
            .get(shard_index)
            .copied()
            .ok_or(IoError::InvalidShardIndex {
                index: shard_index,
                count: self.shard_lens.len(),
            })
    }

    fn submit_batch(
        &self,
        ops: &[IoBatchOp<'_>],
        wait: Option<IoWaitFence<'_>>,
        signal: Option<IoSignalFence<'_>>,
    ) -> Result<IoSubmission, IoError> {
        validate_batch_ops(&self.shard_lens, ops)?;
        if ops.is_empty() && wait.is_none() && signal.is_none() {
            return Ok(IoSubmission::completed());
        }

        objc2::rc::autoreleasepool(|_| {
            let command_buffer = self.queue.command_buffer();
            command_buffer.set_label(Some(IO_COMMAND_BUFFER_LABEL));
            if let Some(wait_fence) = wait {
                command_buffer.wait_for_event_value(wait_fence.event, wait_fence.value);
            }
            let mut has_loads = false;
            for op in ops {
                if op.span.byte_len == 0 {
                    continue;
                }
                has_loads = true;
                let raw_dst_offset = op.dst.span_offset() + op.span.dst_offset;
                let src_offset = op.span.file_offset as usize;
                command_buffer.load_buffer_offset_size_source_handle_source_handle_offset(
                    op.dst.raw_buffer(),
                    raw_dst_offset,
                    op.span.byte_len,
                    &self.handles[op.span.shard_index],
                    src_offset,
                );
            }
            if let Some(signal_fence) = signal {
                if has_loads {
                    command_buffer.add_barrier();
                }
                command_buffer.signal_event_value(signal_fence.event, signal_fence.value);
            }
            command_buffer.commit();
            Ok(IoSubmission::from_metal(command_buffer))
        })
    }

    fn name(&self) -> &'static str {
        "metal"
    }
}

/// Configure `F_NOCACHE` and `F_RDAHEAD = 0` on macOS so streaming cold reads
/// bypass the unified buffer cache and avoid VM page-cache / compressor churn.
#[cfg(target_os = "macos")]
fn configure_nocache_fd(file: &File, path: &Path) -> Result<(), IoError> {
    use std::ffi::c_int;
    use std::os::fd::AsRawFd;

    extern "C" {
        fn fcntl(fd: c_int, cmd: c_int, ...) -> c_int;
    }

    let fd = file.as_raw_fd();
    // SAFETY: `fd` is a valid open file descriptor owned by `file`. On Darwin
    // ARM64 `fcntl` is a C variadic function taking one `c_int` flag argument
    // for `F_NOCACHE` and `F_RDAHEAD`.
    let rc_nocache = unsafe { fcntl(fd, F_NOCACHE, 1 as c_int) };
    if rc_nocache == -1 {
        return Err(IoError::FileOpen {
            path: path.to_path_buf(),
            reason: format!(
                "fcntl(F_NOCACHE, 1) failed: {}",
                std::io::Error::last_os_error()
            ),
        });
    }
    // SAFETY: Same contract as above for disabling kernel read-ahead.
    let rc_rdahead = unsafe { fcntl(fd, F_RDAHEAD, 0 as c_int) };
    if rc_rdahead == -1 {
        return Err(IoError::FileOpen {
            path: path.to_path_buf(),
            reason: format!(
                "fcntl(F_RDAHEAD, 0) failed: {}",
                std::io::Error::last_os_error()
            ),
        });
    }
    Ok(())
}

#[cfg(not(target_os = "macos"))]
fn configure_nocache_fd(_file: &File, _path: &Path) -> Result<(), IoError> {
    Ok(())
}

/// Best-effort macOS `F_NOCACHE` hint for cold-tier SSD prefix-cache payload
/// files so multi-GiB KV blob reads and writes bypass the unified buffer cache
/// (UBC) instead of duplicating cold payloads in physical UMA RAM.
#[cfg(target_os = "macos")]
pub fn configure_cold_file_nocache(file: &File) {
    use std::ffi::c_int;
    use std::os::fd::AsRawFd;

    extern "C" {
        fn fcntl(fd: c_int, cmd: c_int, ...) -> c_int;
    }

    let fd = file.as_raw_fd();
    // SAFETY: `fd` is a live file descriptor owned by `file`; Darwin `fcntl`
    // accepts a single `c_int` argument for `F_NOCACHE`. Best-effort: ignore
    // failures on filesystems that decline `F_NOCACHE`.
    let _ = unsafe { fcntl(fd, F_NOCACHE, 1 as c_int) };
}

#[cfg(not(target_os = "macos"))]
pub fn configure_cold_file_nocache(_file: &File) {}

/// Page-cache-bypassing POSIX `pread` fallback transport into shared Metal
/// buffers.
pub struct PreadTransport {
    files: Vec<File>,
    shard_lens: Vec<u64>,
}

impl PreadTransport {
    /// Open `shard_paths` with `F_NOCACHE` and `F_RDAHEAD = 0` on macOS.
    pub fn open(shard_paths: &[PathBuf]) -> Result<Self, IoError> {
        let mut files = Vec::with_capacity(shard_paths.len());
        let mut shard_lens = Vec::with_capacity(shard_paths.len());
        for path in shard_paths {
            let meta = fs::metadata(path).map_err(|error| IoError::FileOpen {
                path: path.clone(),
                reason: error.to_string(),
            })?;
            if !meta.is_file() {
                return Err(IoError::FileOpen {
                    path: path.clone(),
                    reason: "path is not a regular file".to_string(),
                });
            }
            let file = File::open(path).map_err(|error| IoError::FileOpen {
                path: path.clone(),
                reason: error.to_string(),
            })?;
            let file_len = file
                .metadata()
                .map_err(|error| IoError::FileOpen {
                    path: path.clone(),
                    reason: error.to_string(),
                })?
                .len();
            configure_nocache_fd(&file, path)?;
            files.push(file);
            shard_lens.push(file_len);
        }
        Ok(Self { files, shard_lens })
    }
}

impl ExpertIoTransport for PreadTransport {
    fn shard_count(&self) -> usize {
        self.shard_lens.len()
    }

    fn shard_len(&self, shard_index: usize) -> Result<u64, IoError> {
        self.shard_lens
            .get(shard_index)
            .copied()
            .ok_or(IoError::InvalidShardIndex {
                index: shard_index,
                count: self.shard_lens.len(),
            })
    }

    fn submit_batch(
        &self,
        ops: &[IoBatchOp<'_>],
        wait: Option<IoWaitFence<'_>>,
        signal: Option<IoSignalFence<'_>>,
    ) -> Result<IoSubmission, IoError> {
        validate_batch_ops(&self.shard_lens, ops)?;

        if let Some(wait_fence) = wait {
            let signaled = wait_fence.event.wait_until_signaled_value_timeout_ms(
                wait_fence.value,
                DEFAULT_EVENT_WAIT_TIMEOUT_MS,
            );
            if !signaled {
                return Err(IoError::TransferFailed {
                    status: "WaitTimeout".to_string(),
                    reason: format!(
                        "timed out after {DEFAULT_EVENT_WAIT_TIMEOUT_MS} ms waiting for \
                         MTLSharedEvent value {} (current {})",
                        wait_fence.value,
                        wait_fence.event.signaled_value()
                    ),
                });
            }
        }

        for op in ops {
            if op.span.byte_len == 0 {
                continue;
            }
            let raw_end = op
                .dst
                .span_offset()
                .checked_add(op.span.dst_offset)
                .and_then(|start| start.checked_add(op.span.byte_len));
            if raw_end.is_none_or(|end| end > op.dst.raw_buffer().length()) {
                return Err(IoError::BufferOutOfBounds {
                    dst_offset: op.span.dst_offset,
                    byte_len: op.span.byte_len,
                    buffer_len: op.dst.len(),
                });
            }
            let base = op.dst.contents_ptr();
            if base.is_null() {
                return Err(IoError::TransferFailed {
                    status: "NonHostVisibleBuffer".to_string(),
                    reason: "destination MTLBuffer has null CPU contents pointer".to_string(),
                });
            }
            // SAFETY: `validate_batch_ops` verified `dst_offset + byte_len <= dst.len()`
            // and `span_offset() + dst_offset + byte_len <= raw_buffer().length()`.
            // `Buffer::contents_ptr()` already points to `raw_buffer.contents() + span_offset()`,
            // any preceding GPU reader was fenced by `wait` above, and `dst_slice` lives
            // strictly for this single `read_exact_at` call so sequential ops in `ops`
            // never alias mutably.
            let dst_slice = unsafe {
                std::slice::from_raw_parts_mut(base.add(op.span.dst_offset), op.span.byte_len)
            };
            #[cfg(unix)]
            self.files[op.span.shard_index].read_exact_at(dst_slice, op.span.file_offset)?;
            #[cfg(not(unix))]
            {
                let _ = dst_slice;
                return Err(IoError::Io(std::io::Error::new(
                    std::io::ErrorKind::Unsupported,
                    "PreadTransport requires Unix FileExt::read_exact_at",
                )));
            }
        }

        if let Some(signal_fence) = signal {
            signal_fence.event.set_signaled_value(signal_fence.value);
        }

        Ok(IoSubmission::completed())
    }

    fn name(&self) -> &'static str {
        "pread"
    }
}

/// Runtime-selected shard I/O transport (`MetalIoTransport` or `PreadTransport`).
pub enum AnyIoTransport {
    /// Hardware `MTLIOCommandQueue` DMA transport.
    Metal(MetalIoTransport),
    /// Host `F_NOCACHE` POSIX `pread` fallback transport.
    Pread(PreadTransport),
}

impl AnyIoTransport {
    /// Open `MetalIoTransport` by default, falling back to `PreadTransport` if
    /// queue creation fails or when `GENIE_IO_TRANSPORT=pread` is set.
    pub fn open_auto(device: &Device, shard_paths: &[PathBuf]) -> Result<Self, IoError> {
        Self::open_with_mode(
            device,
            shard_paths,
            std::env::var(IO_TRANSPORT_ENV).ok().as_deref(),
        )
    }

    fn open_with_mode(
        device: &Device,
        shard_paths: &[PathBuf],
        mode: Option<&str>,
    ) -> Result<Self, IoError> {
        match mode.map(str::trim) {
            Some(value) if value.eq_ignore_ascii_case("pread") => {
                PreadTransport::open(shard_paths).map(Self::Pread)
            }
            Some(value) if value.eq_ignore_ascii_case("metal") => {
                MetalIoTransport::open(device, shard_paths).map(Self::Metal)
            }
            None | Some("") => match MetalIoTransport::open(device, shard_paths) {
                Ok(metal) => Ok(Self::Metal(metal)),
                Err(IoError::QueueCreate(_)) => PreadTransport::open(shard_paths).map(Self::Pread),
                Err(error) => Err(error),
            },
            Some(value) if value.eq_ignore_ascii_case("auto") => {
                match MetalIoTransport::open(device, shard_paths) {
                    Ok(metal) => Ok(Self::Metal(metal)),
                    Err(IoError::QueueCreate(_)) => {
                        PreadTransport::open(shard_paths).map(Self::Pread)
                    }
                    Err(error) => Err(error),
                }
            }
            Some(other) => Err(IoError::InvalidConfig(format!(
                "unsupported {IO_TRANSPORT_ENV} value '{other}' (expected 'metal', 'pread', or 'auto')"
            ))),
        }
    }
}

impl ExpertIoTransport for AnyIoTransport {
    fn shard_count(&self) -> usize {
        match self {
            Self::Metal(inner) => inner.shard_count(),
            Self::Pread(inner) => inner.shard_count(),
        }
    }

    fn shard_len(&self, shard_index: usize) -> Result<u64, IoError> {
        match self {
            Self::Metal(inner) => inner.shard_len(shard_index),
            Self::Pread(inner) => inner.shard_len(shard_index),
        }
    }

    fn submit_batch(
        &self,
        ops: &[IoBatchOp<'_>],
        wait: Option<IoWaitFence<'_>>,
        signal: Option<IoSignalFence<'_>>,
    ) -> Result<IoSubmission, IoError> {
        match self {
            Self::Metal(inner) => inner.submit_batch(ops, wait, signal),
            Self::Pread(inner) => inner.submit_batch(ops, wait, signal),
        }
    }

    fn load_batch_sync(
        &self,
        ops: &[IoBatchOp<'_>],
        wait: Option<IoWaitFence<'_>>,
    ) -> Result<(), IoError> {
        match self {
            Self::Metal(inner) => inner.load_batch_sync(ops, wait),
            Self::Pread(inner) => inner.load_batch_sync(ops, wait),
        }
    }

    fn name(&self) -> &'static str {
        match self {
            Self::Metal(inner) => inner.name(),
            Self::Pread(inner) => inner.name(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[cfg(feature = "device-tests")]
    use std::io::Write;
    use std::sync::atomic::{AtomicU64, Ordering};

    #[cfg(feature = "device-tests")]
    use crate::nn::{encode_rmsnorm, RMSNORM_KERNEL};

    #[cfg(feature = "device-tests")]
    const TOLERANCE_ABS: f32 = 1e-5;

    static NEXT_TEMP_ID: AtomicU64 = AtomicU64::new(1);

    struct TempDir {
        path: PathBuf,
    }

    impl TempDir {
        fn new(tag: &str) -> Self {
            let seq = NEXT_TEMP_ID.fetch_add(1, Ordering::Relaxed);
            let dir = std::env::temp_dir()
                .join(format!("genie_metal_io_{tag}_{}_{seq}", std::process::id()));
            fs::create_dir_all(&dir).expect("create temp test dir");
            Self { path: dir }
        }

        #[cfg(feature = "device-tests")]
        fn write_file(&self, name: &str, bytes: &[u8]) -> PathBuf {
            let path = self.path.join(name);
            let mut file = File::create(&path).expect("create shard fixture");
            file.write_all(bytes).expect("write shard fixture");
            file.sync_all().expect("sync shard fixture");
            path
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.path);
        }
    }

    #[cfg(feature = "device-tests")]
    fn deterministic_bytes(seed: u64, len: usize) -> Vec<u8> {
        let mut state = seed ^ 0x9E37_79B9_7F4A_7C15;
        let mut out = Vec::with_capacity(len);
        for _ in 0..len {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            out.push((state & 0xFF) as u8);
        }
        out
    }

    #[test]
    fn io_error_display_and_conversions_preserve_context() {
        let _dir = TempDir::new("display");
        let io_err = std::io::Error::new(std::io::ErrorKind::UnexpectedEof, "short read");
        let converted: IoError = io_err.into();
        assert!(converted.to_string().contains("short read"));
        assert!(std::error::Error::source(&converted).is_some());

        let gpu_err: IoError = GpuError::RangeOutOfBounds {
            offset: 8,
            len: 16,
            available: 12,
        }
        .into();
        assert!(gpu_err.to_string().contains("12 bytes"));
        assert!(std::error::Error::source(&gpu_err).is_some());
    }

    #[cfg(feature = "device-tests")]
    #[test]
    fn multi_shard_unaligned_subsliced_and_scattered_parity() {
        let device = Device::open(&[RMSNORM_KERNEL]).expect("open Metal device");
        let dir = TempDir::new("parity");

        // Two multi-page shards with non-power-of-two lengths.
        let shard0 = deterministic_bytes(0xA11C_E001, 20_537);
        let shard1 = deterministic_bytes(0xB22D_F002, 18_913);
        let shard_paths = vec![
            dir.write_file("shard-00001-of-00002.safetensors", &shard0),
            dir.write_file("shard-00002-of-00002.safetensors", &shard1),
        ];

        let metal_tx =
            MetalIoTransport::open(&device, &shard_paths).expect("open MetalIoTransport");
        let pread_tx = PreadTransport::open(&shard_paths).expect("open PreadTransport");
        let auto_metal =
            AnyIoTransport::open_with_mode(&device, &shard_paths, Some("auto")).expect("open auto");
        let auto_pread = AnyIoTransport::open_with_mode(&device, &shard_paths, Some("pread"))
            .expect("open pread override");
        assert_eq!(auto_metal.name(), "metal");
        assert_eq!(auto_pread.name(), "pread");
        assert!(matches!(
            AnyIoTransport::open_with_mode(&device, &shard_paths, Some("invalid_mode")),
            Err(IoError::InvalidConfig(_))
        ));

        for tx in [
            &metal_tx as &dyn ExpertIoTransport,
            &pread_tx as &dyn ExpertIoTransport,
        ] {
            assert_eq!(tx.shard_count(), 2);
            assert_eq!(tx.shard_len(0).unwrap(), shard0.len() as u64);
            assert_eq!(tx.shard_len(1).unwrap(), shard1.len() as u64);
        }

        // Run identical unaligned, sub-sliced, and scattered batches on both transports.
        let run_for = |tx: &dyn ExpertIoTransport| -> (Vec<u8>, Vec<u8>, Vec<u8>) {
            let mut main_buf = device.buffer_untracked(8192).expect("alloc main_buf");
            main_buf
                .write_range(0, &vec![0x5Au8; 8192])
                .expect("fill canary");

            let mut parent_buf = device.buffer_untracked(4096).expect("alloc parent_buf");
            parent_buf
                .write_range(0, &vec![0xA5u8; 4096])
                .expect("fill parent canary");
            // Unaligned sub-slice view inside `parent_buf` (`offset = 37`, `len = 1500`).
            let sub_slice = parent_buf.byte_slice(37, 1500).expect("sub-slice buffer");

            let mut row_table_buf = device.buffer_untracked(1024).expect("alloc row_table_buf");
            row_table_buf
                .write_range(0, &vec![0x3Cu8; 1024])
                .expect("fill row canary");

            // Unaligned offsets specifically covering `file_offset % 16 == 9` and `% 4096 != 0`.
            for off in [9u64, 4105, 12_313] {
                assert_eq!(off % 16, 9);
                assert_ne!(off % 4096, 0);
            }

            let mut ops = vec![
                // Shard 0, offset 9 (`% 16 == 9`), odd length 733, odd dst_offset 11.
                IoBatchOp {
                    span: ShardReadSpan {
                        shard_index: 0,
                        file_offset: 9,
                        byte_len: 733,
                        dst_offset: 11,
                    },
                    dst: &main_buf,
                },
                // Shard 1, offset 4105 (`% 16 == 9`, crosses 4 KiB page), length 4311, dst_offset 903.
                IoBatchOp {
                    span: ShardReadSpan {
                        shard_index: 1,
                        file_offset: 4105,
                        byte_len: 4311,
                        dst_offset: 903,
                    },
                    dst: &main_buf,
                },
                // Sub-sliced destination write (`parent_buf[37 + 19 .. 37 + 19 + 1117]`).
                IoBatchOp {
                    span: ShardReadSpan {
                        shard_index: 0,
                        file_offset: 12_313,
                        byte_len: 1117,
                        dst_offset: 19,
                    },
                    dst: &sub_slice,
                },
                // Valid zero-length boundary read at EOF and end of destination buffer.
                IoBatchOp {
                    span: ShardReadSpan {
                        shard_index: 1,
                        file_offset: shard1.len() as u64,
                        byte_len: 0,
                        dst_offset: sub_slice.len(),
                    },
                    dst: &sub_slice,
                },
            ];

            // 16 scattered small row-range reads across both shards (32 bytes per row).
            for row in 0..16usize {
                let shard_index = row % 2;
                let file_offset = (row as u64) * 521 + 9;
                ops.push(IoBatchOp {
                    span: ShardReadSpan {
                        shard_index,
                        file_offset,
                        byte_len: 32,
                        dst_offset: row * 48 + 5,
                    },
                    dst: &row_table_buf,
                });
            }

            tx.load_batch_sync(&ops, None).expect("load_batch_sync");
            (
                main_buf.read_bytes(),
                parent_buf.read_bytes(),
                row_table_buf.read_bytes(),
            )
        };

        let (metal_main, metal_parent, metal_rows) = run_for(&metal_tx);
        let (pread_main, pread_parent, pread_rows) = run_for(&pread_tx);
        let (auto_main, auto_parent, auto_rows) = run_for(&auto_pread);

        assert_eq!(metal_main, pread_main);
        assert_eq!(metal_parent, pread_parent);
        assert_eq!(metal_rows, pread_rows);
        assert_eq!(metal_main, auto_main);
        assert_eq!(metal_parent, auto_parent);
        assert_eq!(metal_rows, auto_rows);

        // Verify exact ground-truth bytes and untouched canary regions.
        let mut expected_main = vec![0x5Au8; 8192];
        expected_main[11..11 + 733].copy_from_slice(&shard0[9..9 + 733]);
        expected_main[903..903 + 4311].copy_from_slice(&shard1[4105..4105 + 4311]);
        assert_eq!(metal_main, expected_main);

        let mut expected_parent = vec![0xA5u8; 4096];
        expected_parent[37 + 19..37 + 19 + 1117].copy_from_slice(&shard0[12_313..12_313 + 1117]);
        assert_eq!(metal_parent, expected_parent);

        let mut expected_rows = vec![0x3Cu8; 1024];
        for row in 0..16usize {
            let src = if row % 2 == 0 { &shard0 } else { &shard1 };
            let off = row * 521 + 9;
            let dst = row * 48 + 5;
            expected_rows[dst..dst + 32].copy_from_slice(&src[off..off + 32]);
        }
        assert_eq!(metal_rows, expected_rows);
    }

    #[cfg(feature = "device-tests")]
    #[test]
    fn shared_event_gpu_to_io_and_io_to_host_round_trip() {
        let device = Device::open(&[RMSNORM_KERNEL]).expect("open Metal device");
        let dir = TempDir::new("event_roundtrip");

        // Prepare 64 FP32 values embedded at an unaligned file offset (`25`, `25 % 16 == 9`).
        let width = 64usize;
        let expected_x: Vec<f32> = (0..width).map(|i| ((i as f32) - 31.5) * 0.125).collect();
        let mut file_bytes = vec![0xEEu8; 25];
        for val in &expected_x {
            file_bytes.extend_from_slice(&val.to_le_bytes());
        }
        file_bytes.extend_from_slice(&[0x77u8; 91]);
        let shard_path = dir.write_file("f32_slice.bin", &file_bytes);
        let shard_paths = vec![shard_path];

        let metal_tx =
            MetalIoTransport::open(&device, &shard_paths).expect("open MetalIoTransport");
        let pread_tx = PreadTransport::open(&shard_paths).expect("open PreadTransport");

        let event = device.new_shared_event().expect("create MTLSharedEvent");
        assert_eq!(event.signaled_value(), 0);

        let io_dst = device
            .buffer_untracked(width * std::mem::size_of::<f32>())
            .expect("alloc io_dst");
        let warm_in = device
            .buffer_from_bytes(&bytemuck_f32_bytes(&vec![1.0f32; width]))
            .expect("alloc warm_in");
        let weights = device
            .buffer_from_bytes(&bytemuck_f32_bytes(&vec![1.0f32; width]))
            .expect("alloc weights");
        let warm_out = device
            .buffer_untracked(width * std::mem::size_of::<f32>())
            .expect("alloc warm_out");
        let final_out = device
            .buffer_untracked(width * std::mem::size_of::<f32>())
            .expect("alloc final_out");

        // Submit async Metal I/O gated on GPU signaling `event == 1`, raising `event == 2` on completion.
        let ops = [IoBatchOp {
            span: ShardReadSpan {
                shard_index: 0,
                file_offset: 25,
                byte_len: width * std::mem::size_of::<f32>(),
                dst_offset: 0,
            },
            dst: &io_dst,
        }];
        let submission = metal_tx
            .submit_batch(
                &ops,
                Some(IoWaitFence {
                    event: &event,
                    value: 1,
                }),
                Some(IoSignalFence {
                    event: &event,
                    value: 2,
                }),
            )
            .expect("submit async Metal I/O batch");

        // Encode GPU pass 1 that signals `event = 1`, unlocking `MetalIoTransport`.
        let enc1 = device.encode().expect("encode pass 1");
        encode_rmsnorm(&enc1, &warm_in, &weights, &warm_out, width, 1, 1e-5)
            .expect("encode warm rmsnorm");
        enc1.signal_event(&event, 1).expect("signal event 1");
        enc1.finish().expect("finish pass 1");

        // Host waits for I/O completion (`MTLIOStatus::Complete`), then runs GPU pass 2 gated on `event == 2`.
        submission
            .wait_until_completed()
            .expect("wait_until_completed on MetalIoTransport");
        assert!(event.signaled_value() >= 2);
        assert_eq!(io_dst.read_f32().expect("read io_dst"), expected_x);

        let enc2 = device.encode().expect("encode pass 2");
        enc2.wait_event(&event, 2).expect("wait event 2");
        encode_rmsnorm(&enc2, &io_dst, &weights, &final_out, width, 1, 1e-5)
            .expect("encode final rmsnorm");
        enc2.finish().expect("finish pass 2");

        let got = final_out.read_f32().expect("read final_out");
        let mean_sq = expected_x.iter().map(|v| v * v).sum::<f32>() / (width as f32);
        let inv_rms = 1.0f32 / (mean_sq + 1e-5).sqrt();
        for (idx, (&actual, &src)) in got.iter().zip(&expected_x).enumerate() {
            let reference = src * inv_rms;
            assert!(
                (actual - reference).abs() <= TOLERANCE_ABS,
                "element {idx}: got {actual}, reference {reference}"
            );
        }

        // Also verify `PreadTransport` wait + signal fence round-trip.
        let pread_dst = device
            .buffer_untracked(width * std::mem::size_of::<f32>())
            .expect("alloc pread_dst");
        let pread_ops = [IoBatchOp {
            span: ShardReadSpan {
                shard_index: 0,
                file_offset: 25,
                byte_len: width * std::mem::size_of::<f32>(),
                dst_offset: 0,
            },
            dst: &pread_dst,
        }];
        let pread_sub = pread_tx
            .submit_batch(
                &pread_ops,
                Some(IoWaitFence {
                    event: &event,
                    value: 2,
                }),
                Some(IoSignalFence {
                    event: &event,
                    value: 3,
                }),
            )
            .expect("submit pread batch");
        pread_sub
            .wait_until_completed()
            .expect("complete pread batch");
        assert_eq!(event.signaled_value(), 3);
        assert_eq!(pread_dst.read_f32().expect("read pread_dst"), expected_x);
    }

    #[cfg(feature = "device-tests")]
    #[test]
    fn fault_injection_rejects_bad_inputs_without_deadlock_or_mutation() {
        let device = Device::open(&[RMSNORM_KERNEL]).expect("open Metal device");
        let dir = TempDir::new("faults");

        // 1. Non-existent file and directory paths fail cleanly on open.
        let missing = vec![dir.path.join("does_not_exist.safetensors")];
        assert!(matches!(
            MetalIoTransport::open(&device, &missing),
            Err(IoError::FileOpen { .. })
        ));
        assert!(matches!(
            PreadTransport::open(&missing),
            Err(IoError::FileOpen { .. })
        ));
        assert!(matches!(
            AnyIoTransport::open_auto(&device, &missing),
            Err(IoError::FileOpen { .. })
        ));
        let dir_as_file = vec![dir.path.clone()];
        assert!(matches!(
            MetalIoTransport::open(&device, &dir_as_file),
            Err(IoError::FileOpen { .. })
        ));
        assert!(matches!(
            PreadTransport::open(&dir_as_file),
            Err(IoError::FileOpen { .. })
        ));

        // 2. Up-front span validation rejects invalid shard index, OOB offset,
        //    truncated range, and sub-slice buffer OOB BEFORE waiting on an
        //    unsignaled `MTLSharedEvent` and WITHOUT mutating destination bytes.
        let shard_bytes = deterministic_bytes(0xCAFE_1234, 512);
        let shard_paths = vec![dir.write_file("shard0.bin", &shard_bytes)];
        let metal_tx =
            MetalIoTransport::open(&device, &shard_paths).expect("open MetalIoTransport");
        let pread_tx = PreadTransport::open(&shard_paths).expect("open PreadTransport");

        let unsignaled_event = device.new_shared_event().expect("create event");
        assert_eq!(unsignaled_event.signaled_value(), 0);

        let mut dst = device.buffer_untracked(256).expect("alloc dst");
        let canary = vec![0xCCu8; 256];
        dst.write_range(0, &canary).expect("write canary");
        let sub_dst = dst.byte_slice(64, 64).expect("sub-slice dst");

        for tx in [
            &metal_tx as &dyn ExpertIoTransport,
            &pread_tx as &dyn ExpertIoTransport,
        ] {
            assert!(matches!(
                tx.shard_len(3),
                Err(IoError::InvalidShardIndex { index: 3, count: 1 })
            ));

            // Invalid shard index.
            let bad_shard = [IoBatchOp {
                span: ShardReadSpan {
                    shard_index: 1,
                    file_offset: 0,
                    byte_len: 32,
                    dst_offset: 0,
                },
                dst: &dst,
            }];
            assert!(matches!(
                tx.submit_batch(
                    &bad_shard,
                    Some(IoWaitFence {
                        event: &unsignaled_event,
                        value: 99,
                    }),
                    Some(IoSignalFence {
                        event: &unsignaled_event,
                        value: 100,
                    }),
                ),
                Err(IoError::InvalidShardIndex { index: 1, count: 1 })
            ));

            // Out-of-bounds file offset, truncated range, and u64 overflow.
            for (file_offset, byte_len) in [
                (600u64, 16usize),
                (500u64, 32usize),
                (u64::MAX - 4, 16usize),
            ] {
                let bad_range = [IoBatchOp {
                    span: ShardReadSpan {
                        shard_index: 0,
                        file_offset,
                        byte_len,
                        dst_offset: 0,
                    },
                    dst: &dst,
                }];
                assert!(matches!(
                    tx.submit_batch(
                        &bad_range,
                        Some(IoWaitFence {
                            event: &unsignaled_event,
                            value: 99,
                        }),
                        Some(IoSignalFence {
                            event: &unsignaled_event,
                            value: 100,
                        }),
                    ),
                    Err(IoError::RangeOutOfBounds { .. })
                ));
            }

            // Whole-buffer OOB and sub-slice OOB (fits parent 256, exceeds sub-slice 64).
            let bad_buf = [IoBatchOp {
                span: ShardReadSpan {
                    shard_index: 0,
                    file_offset: 0,
                    byte_len: 64,
                    dst_offset: 220,
                },
                dst: &dst,
            }];
            assert!(matches!(
                tx.submit_batch(
                    &bad_buf,
                    Some(IoWaitFence {
                        event: &unsignaled_event,
                        value: 99,
                    }),
                    None,
                ),
                Err(IoError::BufferOutOfBounds {
                    dst_offset: 220,
                    byte_len: 64,
                    buffer_len: 256,
                })
            ));

            let bad_sub_buf = [IoBatchOp {
                span: ShardReadSpan {
                    shard_index: 0,
                    file_offset: 0,
                    byte_len: 32,
                    dst_offset: 48,
                },
                dst: &sub_dst,
            }];
            assert!(matches!(
                tx.submit_batch(
                    &bad_sub_buf,
                    Some(IoWaitFence {
                        event: &unsignaled_event,
                        value: 99,
                    }),
                    None,
                ),
                Err(IoError::BufferOutOfBounds {
                    dst_offset: 48,
                    byte_len: 32,
                    buffer_len: 64,
                })
            ));

            assert_eq!(unsignaled_event.signaled_value(), 0);
            assert_eq!(dst.read_bytes(), canary);
        }

        // 3. Post-open file truncation fault on `PreadTransport` returns `IoError::Io`
        //    without signaling the completion fence.
        let trunc_path = dir.write_file("trunc.bin", &deterministic_bytes(0x7777, 4096));
        let pread_trunc = PreadTransport::open(std::slice::from_ref(&trunc_path))
            .expect("open PreadTransport before truncation");
        File::options()
            .write(true)
            .open(&trunc_path)
            .expect("reopen for truncate")
            .set_len(64)
            .expect("truncate shard on disk");
        let short_read_op = [IoBatchOp {
            span: ShardReadSpan {
                shard_index: 0,
                file_offset: 0,
                byte_len: 256,
                dst_offset: 0,
            },
            dst: &dst,
        }];
        let err = pread_trunc.submit_batch(
            &short_read_op,
            None,
            Some(IoSignalFence {
                event: &unsignaled_event,
                value: 55,
            }),
        );
        assert!(matches!(err, Err(IoError::Io(_))));
        assert_eq!(unsignaled_event.signaled_value(), 0);
    }

    #[cfg(feature = "device-tests")]
    #[test]
    fn encoder_signal_event_tracks_split_buffers_in_closed_and_finishes_cleanly() {
        let device = Device::open(&[RMSNORM_KERNEL]).expect("open Metal device");
        let event = device.new_shared_event().expect("create MTLSharedEvent");
        let width = 64usize;

        let x = device
            .buffer_from_bytes(&bytemuck_f32_bytes(&vec![2.0f32; width]))
            .expect("alloc x");
        let weight = device
            .buffer_from_bytes(&bytemuck_f32_bytes(&vec![1.0f32; width]))
            .expect("alloc weight");
        let out1 = device
            .buffer_untracked(width * std::mem::size_of::<f32>())
            .expect("alloc out1");
        let out2 = device
            .buffer_untracked(width * std::mem::size_of::<f32>())
            .expect("alloc out2");

        let enc = device.encode().expect("open encoder");
        let c0 = enc.closed_count();

        encode_rmsnorm(&enc, &x, &weight, &out1, width, 1, 1e-5).expect("rmsnorm 1");
        enc.signal_event(&event, 1).expect("signal_event 1");
        let c1 = enc.closed_count();

        encode_rmsnorm(&enc, &x, &weight, &out2, width, 1, 1e-5).expect("rmsnorm 2");
        enc.signal_event(&event, 2).expect("signal_event 2");
        let c2 = enc.closed_count();

        let timing = enc
            .finish_timed()
            .expect("finish_timed across split buffers");
        assert_eq!(c0, 0);
        assert_eq!(
            c1, 1,
            "first signal_event must push committed command buffer into self.closed"
        );
        assert_eq!(
            c2, 2,
            "second signal_event must push committed command buffer into self.closed"
        );
        assert_eq!(event.signaled_value(), 2);
        assert!(timing.gpu_end_seconds >= timing.gpu_start_seconds);

        for out in [&out1, &out2] {
            let values = out.read_f32().expect("read rmsnorm output");
            for (idx, &v) in values.iter().enumerate() {
                assert!(
                    (v - 1.0).abs() <= 1e-4,
                    "element {idx}: got {v}, expected ~1.0"
                );
            }
        }

        // Also verify `finish_deferred` across `signal_event` boundaries.
        let enc_def = device.encode_plain().expect("open plain encoder");
        encode_rmsnorm(&enc_def, &x, &weight, &out1, width, 1, 1e-5).expect("rmsnorm deferred");
        enc_def.signal_event(&event, 3).expect("signal_event 3");
        let def_closed = enc_def.closed_count();
        let deferred = enc_def.finish_deferred().expect("finish_deferred");
        deferred.wait().expect("deferred wait");
        assert_eq!(def_closed, 1);
        assert_eq!(event.signaled_value(), 3);

        // Verify `Device::buffer_untracked` omits large staging buffers (`>= 1 MiB`)
        // from the resident keep-alive registry while `Device::buffer` registers them.
        assert_eq!(device.keepalive_tracked_count(), 0);
        let untracked_large = device
            .buffer_untracked(2 * 1024 * 1024)
            .expect("alloc 2 MiB untracked buffer");
        assert_eq!(device.keepalive_tracked_count(), 0);
        let tracked_large = device
            .buffer(2 * 1024 * 1024)
            .expect("alloc 2 MiB tracked buffer");
        assert_eq!(device.keepalive_tracked_count(), 1);
        drop(tracked_large);
        drop(untracked_large);
        assert_eq!(device.keepalive_tracked_count(), 0);
    }

    #[cfg(feature = "device-tests")]
    fn bytemuck_f32_bytes(values: &[f32]) -> Vec<u8> {
        let mut out = Vec::with_capacity(std::mem::size_of_val(values));
        for v in values {
            out.extend_from_slice(&v.to_le_bytes());
        }
        out
    }
}
