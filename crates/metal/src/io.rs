//! Model-agnostic asynchronous NVMe-to-Metal I/O transport.
//!
//! Wraps Metal's `MTLIOCommandQueue` and `MTLIOFileHandle` (`MetalIoTransport`)
//! alongside a page-cache-bypassing POSIX `pread` fallback (`PreadTransport`)
//! for streaming weight slices and row ranges from indexed shard files directly
//! into `MTLBuffer` storage.

use std::collections::{HashMap, VecDeque};
use std::fmt;
use std::fs::{self, File};
use std::path::{Path, PathBuf};
use std::ptr::NonNull;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock};
use std::thread::{self, JoinHandle};

#[cfg(unix)]
use std::os::unix::fs::FileExt;

use mtl::prelude::{ProtocolObject, Retained};
use mtl::{
    MTLBuffer, MTLDevice, MTLDeviceExt, MTLIOCommandBuffer, MTLIOCommandBufferExt,
    MTLIOCommandQueue, MTLIOCommandQueueDescriptor, MTLIOCommandQueueExt, MTLIOCommandQueueType,
    MTLIOFileHandle, MTLIOFileHandleExt, MTLIOPriority, MTLIOStatus, MTLSharedEvent,
};

use crate::darwin_vm;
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

/// Number of persistent worker threads owned by each [`PreadTransport`].
const PREAD_WORKER_COUNT: usize = 4;

/// Per-worker page-aligned scratch window size in OS VM pages (`32 * 16 KiB = 512 KiB`,
/// `4 * 512 KiB = 2 MiB` total across the bounded worker pool).
const PREAD_SCRATCH_PAGES: usize = 32;

#[cfg(target_os = "macos")]
const F_RDAHEAD: std::ffi::c_int = 45;

#[cfg(target_os = "macos")]
const F_NOCACHE: std::ffi::c_int = 48;

#[cfg(target_os = "macos")]
const F_GLOBAL_NOCACHE: std::ffi::c_int = 55;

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
    Pread {
        batch: Arc<BatchCompletion>,
        bytes_read: Arc<AtomicU64>,
        waited: AtomicBool,
        // Retain destination `MTLBuffer` handles until `Drop` finishes joining
        // all worker tasks so workers can never write to a freed buffer.
        _pinned_buffers: Vec<Buffer>,
    },
}

/// Handle to an in-flight or completed I/O batch submission.
///
/// # Ordering contract
///
/// Fence-free [`PreadTransport`] submissions dispatch worker threads that write
/// directly into shared hazard-untracked destination [`Buffer`]s and return
/// asynchronously. No GPU fence or compute-encoder barrier is inserted between
/// those host writes and any GPU command buffer reading the same ranges; callers
/// must call [`Self::wait_until_completed`] (or drop the handle) before
/// enqueueing GPU work that reads the destination buffers.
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

    fn from_pread(
        batch: Arc<BatchCompletion>,
        bytes_read: Arc<AtomicU64>,
        pinned_buffers: Vec<Buffer>,
    ) -> Self {
        Self {
            inner: IoSubmissionInner::Pread {
                batch,
                bytes_read,
                waited: AtomicBool::new(false),
                _pinned_buffers: pinned_buffers,
            },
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
            IoSubmissionInner::Pread {
                batch,
                bytes_read,
                waited,
                ..
            } => {
                if waited.swap(true, Ordering::AcqRel) {
                    return Ok(());
                }
                let completed_bytes = batch.wait_all()?;
                bytes_read.fetch_add(completed_bytes, Ordering::Relaxed);
                Ok(())
            }
        }
    }
}

impl Drop for IoSubmission {
    fn drop(&mut self) {
        if let IoSubmissionInner::Pread {
            batch,
            bytes_read,
            waited,
            ..
        } = &self.inner
        {
            if !waited.swap(true, Ordering::AcqRel) {
                if let Ok(completed_bytes) = batch.wait_all() {
                    bytes_read.fetch_add(completed_bytes, Ordering::Relaxed);
                }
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
    ///
    /// Returns immediately with an [`IoSubmission`] when the backend executes
    /// asynchronously (both [`MetalIoTransport`] and fence-free
    /// [`PreadTransport`] batches). Callers must await the returned handle (or
    /// fence via `signal`) before enqueueing GPU work that reads the destination
    /// buffer ranges.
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

    /// Total payload bytes read through this transport since open.
    fn total_bytes_read(&self) -> u64;

    /// Short backend identifier (`"metal"` or `"pread"`).
    fn name(&self) -> &'static str;

    /// Apply best-effort `F_NOCACHE` hint to shard file descriptors when
    /// streaming cold MoE weights so random cold reads bypass XNU's VFS
    /// Unified Buffer Cache (UBC). Never call during sequential full-resident
    /// bulk loads.
    fn set_nocache_hint(&self) {}
}

/// Validate every [`IoBatchOp`] against shard bounds, destination [`Buffer`]
/// bounds, and pairwise destination disjointness before touching hardware
/// queues, waiting on fences, or mutating memory.
fn validate_batch_ops(shard_lens: &[u64], ops: &[IoBatchOp<'_>]) -> Result<(), IoError> {
    let count = shard_lens.len();
    let mut dst_ranges: Vec<(usize, usize, usize)> = Vec::with_capacity(ops.len());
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
        if span.byte_len > 0 {
            let (space_key, start, end) = if !op.dst.is_private() {
                let base = op.dst.contents_ptr() as usize;
                let start =
                    base.checked_add(span.dst_offset)
                        .ok_or(IoError::BufferOutOfBounds {
                            dst_offset: span.dst_offset,
                            byte_len: span.byte_len,
                            buffer_len,
                        })?;
                let end = start
                    .checked_add(span.byte_len)
                    .ok_or(IoError::BufferOutOfBounds {
                        dst_offset: span.dst_offset,
                        byte_len: span.byte_len,
                        buffer_len,
                    })?;
                (0usize, start, end)
            } else {
                let key = (op.dst.raw_buffer() as *const ProtocolObject<dyn MTLBuffer>).cast::<()>()
                    as usize;
                let start = op.dst.span_offset() + span.dst_offset;
                let end = start + span.byte_len;
                (key.max(1), start, end)
            };
            dst_ranges.push((space_key, start, end));
        }
    }
    if dst_ranges.len() > 1 {
        dst_ranges.sort_unstable();
        for pair in dst_ranges.windows(2) {
            let (k0, _s0, e0) = pair[0];
            let (k1, s1, _e1) = pair[1];
            if k0 == k1 && e0 > s1 {
                return Err(IoError::InvalidConfig(
                    "overlapping destination ranges in I/O batch".into(),
                ));
            }
        }
    }
    Ok(())
}

/// Process-wide cache of concurrent `MTLIOCommandQueue` instances keyed by
/// `MTLDevice::registry_id()`.
///
/// On macOS 26 / Metal 4, each `IOGPUMetalIOCommandQueue` spawns and retains
/// ~8-10 `com.Metal.IOThreads` libdispatch worker threads even after the
/// queue handle is dropped. Creating a fresh queue on every model open hits
/// libdispatch's 90-thread soft limit and deadlocks `wait_until_completed()`
/// after ~9-11 opens in a single process (affecting both multi-model
/// `genie serve` reload cycles and GPU test suites). Reusing one shared
/// `MTLIOCommandQueueType::Concurrent` queue per device keeps thread count
/// bounded while allowing concurrent batches across models.
fn shared_io_command_queue(
    device: &Device,
) -> Result<Retained<ProtocolObject<dyn MTLIOCommandQueue>>, IoError> {
    type SharedIoQueueMap = Mutex<HashMap<u64, Retained<ProtocolObject<dyn MTLIOCommandQueue>>>>;
    static QUEUES: OnceLock<SharedIoQueueMap> = OnceLock::new();
    let registry_id = device.raw_device().registry_id();
    let map = QUEUES.get_or_init(|| Mutex::new(HashMap::new()));
    let mut guard = map.lock().unwrap_or_else(|poison| poison.into_inner());
    if let Some(existing) = guard.get(&registry_id) {
        return Ok(existing.clone());
    }
    let descriptor = MTLIOCommandQueueDescriptor::new();
    descriptor.set_queue_type(MTLIOCommandQueueType::Concurrent);
    descriptor.set_priority(MTLIOPriority::High);
    let queue = device
        .raw_device()
        .new_io_command_queue_with_descriptor(&descriptor)
        .map_err(|error| IoError::QueueCreate(error.to_string()))?;
    queue.set_label(Some(IO_QUEUE_LABEL));
    guard.insert(registry_id, queue.clone());
    Ok(queue)
}

/// Asynchronous NVMe-to-Metal DMA transport backed by `MTLIOCommandQueue`.
pub struct MetalIoTransport {
    queue: Retained<ProtocolObject<dyn MTLIOCommandQueue>>,
    handles: Vec<Retained<ProtocolObject<dyn MTLIOFileHandle>>>,
    shard_paths: Vec<PathBuf>,
    shard_lens: Vec<u64>,
    bytes_read: AtomicU64,
    nocache_applied: AtomicBool,
}

impl MetalIoTransport {
    /// Open a concurrent high-priority `MTLIOCommandQueue` (shared per
    /// `MTLDevice`) and file handles for `shard_paths`.
    pub fn open(device: &Device, shard_paths: &[PathBuf]) -> Result<Self, IoError> {
        objc2::rc::autoreleasepool(|_| {
            let queue = shared_io_command_queue(device)?;

            let mut handles = Vec::with_capacity(shard_paths.len());
            let mut canonical_paths = Vec::with_capacity(shard_paths.len());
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
                canonical_paths.push(canonical);
                shard_lens.push(meta.len());
            }

            Ok(Self {
                queue,
                handles,
                shard_paths: canonical_paths,
                shard_lens,
                bytes_read: AtomicU64::new(0),
                nocache_applied: AtomicBool::new(false),
            })
        })
    }

    /// Apply fail-open vnode-wide `F_GLOBAL_NOCACHE` hints on all opened shard
    /// files when switching to streamed MoE execution so `MTLIO` cold expert
    /// reads bypass the macOS VFS Unified Buffer Cache (UBC).
    ///
    /// Because `MTLIOFileHandle` encapsulates its kernel descriptors, only the
    /// vnode-wide `F_GLOBAL_NOCACHE` flag persists after the transient probe
    /// descriptor closes (unlike [`PreadTransport`], which holds long-lived fds
    /// configured with per-fd `F_NOCACHE` and `F_RDAHEAD=0`).
    ///
    /// Uses a process-wide per-path reference count so overlapping transports
    /// over the same shards never clear `F_GLOBAL_NOCACHE` while another
    /// transport is still streaming. Clearing on drop is fail-open if the
    /// underlying path was renamed or removed.
    pub fn set_nocache_hint(&self) {
        if self.nocache_applied.swap(true, Ordering::AcqRel) {
            return;
        }
        let mut counts = global_nocache_refcounts()
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        for path in &self.shard_paths {
            let entry = counts.entry(path.clone()).or_insert(0);
            if *entry == 0 {
                if let Ok(file) = File::open(path) {
                    apply_nocache_hint_fd(&file, true);
                }
            }
            *entry = entry.saturating_add(1);
        }
    }
}

fn global_nocache_refcounts() -> &'static std::sync::Mutex<std::collections::HashMap<PathBuf, usize>>
{
    static REFCOUNTS: std::sync::OnceLock<
        std::sync::Mutex<std::collections::HashMap<PathBuf, usize>>,
    > = std::sync::OnceLock::new();
    REFCOUNTS.get_or_init(|| std::sync::Mutex::new(std::collections::HashMap::new()))
}

impl Drop for MetalIoTransport {
    fn drop(&mut self) {
        if self.nocache_applied.load(Ordering::Acquire) {
            let mut counts = global_nocache_refcounts()
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            for path in &self.shard_paths {
                let should_clear = match counts.get_mut(path) {
                    Some(c) if *c > 1 => {
                        *c -= 1;
                        false
                    }
                    Some(_) => {
                        counts.remove(path);
                        true
                    }
                    None => false,
                };
                if should_clear {
                    if let Ok(file) = File::open(path) {
                        clear_global_nocache_hint_fd(&file);
                    }
                }
            }
        }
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
            let mut batch_bytes = 0u64;
            for op in ops {
                if op.span.byte_len == 0 {
                    continue;
                }
                has_loads = true;
                batch_bytes = batch_bytes.saturating_add(op.span.byte_len as u64);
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
            self.bytes_read.fetch_add(batch_bytes, Ordering::Relaxed);
            Ok(IoSubmission::from_metal(command_buffer))
        })
    }

    fn total_bytes_read(&self) -> u64 {
        self.bytes_read.load(Ordering::Relaxed)
    }

    fn name(&self) -> &'static str {
        "metal"
    }

    fn set_nocache_hint(&self) {
        MetalIoTransport::set_nocache_hint(self);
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

/// Best-effort macOS `F_NOCACHE` hint (plus optional vnode-wide
/// `F_GLOBAL_NOCACHE` so `MTLIOFileHandle` internal descriptors also bypass UBC).
#[cfg(target_os = "macos")]
fn apply_nocache_hint_fd(file: &File, global_vnode: bool) {
    use std::ffi::c_int;
    use std::os::fd::AsRawFd;

    extern "C" {
        fn fcntl(fd: c_int, cmd: c_int, ...) -> c_int;
    }

    let fd = file.as_raw_fd();
    // SAFETY: `fd` is a live file descriptor owned by `file`; Darwin `fcntl`
    // accepts one `c_int` flag for `F_NOCACHE` and `F_GLOBAL_NOCACHE`.
    // Fail-open on filesystems that decline caching hints.
    unsafe {
        let _ = fcntl(fd, F_NOCACHE, 1 as c_int);
        if global_vnode {
            let _ = fcntl(fd, F_GLOBAL_NOCACHE, 1 as c_int);
        }
    }
}

#[cfg(not(target_os = "macos"))]
fn apply_nocache_hint_fd(_file: &File, _global_vnode: bool) {}

/// Clear a vnode-wide `F_GLOBAL_NOCACHE` hint previously applied by this transport.
#[cfg(target_os = "macos")]
fn clear_global_nocache_hint_fd(file: &File) {
    use std::ffi::c_int;
    use std::os::fd::AsRawFd;

    extern "C" {
        fn fcntl(fd: c_int, cmd: c_int, ...) -> c_int;
    }

    let fd = file.as_raw_fd();
    // SAFETY: `fd` is a live file descriptor owned by `file`.
    let _ = unsafe { fcntl(fd, F_GLOBAL_NOCACHE, 0 as c_int) };
}

#[cfg(not(target_os = "macos"))]
fn clear_global_nocache_hint_fd(_file: &File) {}

/// Best-effort macOS `F_NOCACHE` hint for cold-tier SSD prefix-cache payload
/// files so multi-GiB KV blob reads and writes bypass the unified buffer cache
/// (UBC) instead of duplicating cold payloads in physical UMA RAM.
#[cfg(target_os = "macos")]
pub fn configure_cold_file_nocache(file: &File) {
    apply_nocache_hint_fd(file, false);
}

#[cfg(not(target_os = "macos"))]
pub fn configure_cold_file_nocache(_file: &File) {}

/// Exclusively owned page-aligned scratch buffer for one `PreadWorkerPool` thread.
enum PageAlignedScratch {
    Mapped { ptr: NonNull<u8>, len: usize },
    Heap(Vec<u8>),
}

impl PageAlignedScratch {
    fn allocate(aligned_bytes: usize) -> Self {
        if let Some(raw) = darwin_vm::reserve_anonymous(aligned_bytes) {
            Self::Mapped {
                ptr: raw.cast::<u8>(),
                len: aligned_bytes,
            }
        } else {
            Self::Heap(vec![0u8; aligned_bytes])
        }
    }

    fn len(&self) -> usize {
        match self {
            Self::Mapped { len, .. } => *len,
            Self::Heap(buf) => buf.len(),
        }
    }

    fn as_ptr(&self) -> *const u8 {
        match self {
            Self::Mapped { ptr, .. } => ptr.as_ptr(),
            Self::Heap(buf) => buf.as_ptr(),
        }
    }

    fn as_mut_slice(&mut self) -> &mut [u8] {
        match self {
            Self::Mapped { ptr, len } => {
                // SAFETY: `ptr` points to an exclusively owned anonymous VM mapping of `*len` bytes.
                unsafe { std::slice::from_raw_parts_mut(ptr.as_ptr(), *len) }
            }
            Self::Heap(buf) => buf.as_mut_slice(),
        }
    }
}

impl Drop for PageAlignedScratch {
    fn drop(&mut self) {
        if let Self::Mapped { ptr, len } = *self {
            darwin_vm::unmap_anonymous(ptr.as_ptr().cast(), len);
        }
    }
}

#[derive(Clone, Copy)]
struct RawReadOp {
    shard_index: usize,
    file_offset: u64,
    byte_len: usize,
    dst_addr: usize,
}

struct BatchState {
    remaining: usize,
    first_error: Option<IoError>,
    bytes_read: u64,
}

struct BatchCompletion {
    state: Mutex<BatchState>,
    done: Condvar,
}

impl BatchCompletion {
    fn new(worker_tasks: usize) -> Self {
        Self {
            state: Mutex::new(BatchState {
                remaining: worker_tasks,
                first_error: None,
                bytes_read: 0,
            }),
            done: Condvar::new(),
        }
    }

    fn complete_one(&self, outcome: Result<u64, IoError>) {
        let mut guard = self
            .state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        match outcome {
            Ok(bytes) => {
                guard.bytes_read = guard.bytes_read.saturating_add(bytes);
            }
            Err(err) => {
                if guard.first_error.is_none() {
                    guard.first_error = Some(err);
                }
            }
        }
        guard.remaining = guard.remaining.saturating_sub(1);
        if guard.remaining == 0 {
            self.done.notify_all();
        }
    }

    fn wait_all(&self) -> Result<u64, IoError> {
        let mut guard = self
            .state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        while guard.remaining > 0 {
            guard = self
                .done
                .wait(guard)
                .unwrap_or_else(|poisoned| poisoned.into_inner());
        }
        if let Some(err) = guard.first_error.take() {
            Err(err)
        } else {
            Ok(guard.bytes_read)
        }
    }
}

struct WorkerJob {
    files: Arc<Vec<File>>,
    shard_lens: Arc<Vec<u64>>,
    page_size: usize,
    ops: Vec<RawReadOp>,
    batch: Arc<BatchCompletion>,
}

struct PoolQueue {
    jobs: VecDeque<WorkerJob>,
    shutdown: bool,
}

struct PoolShared {
    queue: Mutex<PoolQueue>,
    wake: Condvar,
}

/// Bounded 4-worker thread pool where each worker exclusively owns one
/// page-aligned `512 KiB` (`32 * os_page_size()`) scratch arena.
struct PreadWorkerPool {
    shared: Arc<PoolShared>,
    workers: Vec<JoinHandle<()>>,
}

impl PreadWorkerPool {
    fn new(page_size: usize) -> Result<Self, IoError> {
        let scratch_bytes = PREAD_SCRATCH_PAGES
            .checked_mul(page_size)
            .ok_or_else(|| IoError::InvalidConfig("pread scratch size overflow".into()))?;
        let shared = Arc::new(PoolShared {
            queue: Mutex::new(PoolQueue {
                jobs: VecDeque::new(),
                shutdown: false,
            }),
            wake: Condvar::new(),
        });
        let mut workers = Vec::with_capacity(PREAD_WORKER_COUNT);
        for worker_idx in 0..PREAD_WORKER_COUNT {
            let shared_clone = Arc::clone(&shared);
            let handle = thread::Builder::new()
                .name(format!("genie-pread-{worker_idx}"))
                .spawn(move || pread_worker_loop(shared_clone, scratch_bytes))
                .map_err(|error| {
                    {
                        let mut queue = shared
                            .queue
                            .lock()
                            .unwrap_or_else(|poisoned| poisoned.into_inner());
                        queue.shutdown = true;
                        shared.wake.notify_all();
                    }
                    IoError::Io(error)
                })?;
            workers.push(handle);
        }
        Ok(Self { shared, workers })
    }

    fn dispatch(&self, jobs: Vec<WorkerJob>) {
        if jobs.is_empty() {
            return;
        }
        let mut queue = self
            .shared
            .queue
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        for job in jobs {
            queue.jobs.push_back(job);
        }
        self.shared.wake.notify_all();
    }
}

impl Drop for PreadWorkerPool {
    fn drop(&mut self) {
        {
            let mut queue = self
                .shared
                .queue
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            queue.shutdown = true;
            self.shared.wake.notify_all();
        }
        for handle in self.workers.drain(..) {
            let _ = handle.join();
        }
    }
}

#[cfg(unix)]
fn read_exact_loop(file: &File, mut buf: &mut [u8], mut offset: u64) -> Result<(), std::io::Error> {
    while !buf.is_empty() {
        match file.read_at(buf, offset) {
            Ok(0) => {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::UnexpectedEof,
                    "failed to fill whole buffer",
                ));
            }
            Ok(n) => {
                buf = &mut buf[n..];
                offset = offset.checked_add(n as u64).ok_or_else(|| {
                    std::io::Error::new(std::io::ErrorKind::InvalidInput, "read offset overflow")
                })?;
            }
            Err(ref err) if err.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(err) => return Err(err),
        }
    }
    Ok(())
}

#[cfg(not(unix))]
fn read_exact_loop(_file: &File, _buf: &mut [u8], _offset: u64) -> Result<(), std::io::Error> {
    Err(std::io::Error::new(
        std::io::ErrorKind::Unsupported,
        "PreadTransport requires Unix FileExt::read_at",
    ))
}

#[inline]
fn is_direct_page_aligned(op: RawReadOp, page_size: usize) -> bool {
    let page_u64 = page_size as u64;
    op.file_offset.is_multiple_of(page_u64)
        && op.dst_addr.is_multiple_of(page_size)
        && op.byte_len.is_multiple_of(page_size)
}

fn execute_worker_job(job: &WorkerJob, scratch: &mut PageAlignedScratch) -> Result<u64, IoError> {
    let page_size = job.page_size;
    let page_u64 = page_size as u64;
    let scratch_cap = scratch.len();
    let scratch_cap_u64 = scratch_cap as u64;
    let mut total_bytes = 0u64;
    let mut idx = 0usize;

    while idx < job.ops.len() {
        let op = job.ops[idx];
        let file = &job.files[op.shard_index];
        let file_len = job.shard_lens[op.shard_index];

        if is_direct_page_aligned(op, page_size) {
            // SAFETY: `validate_batch_ops` verified every op is in bounds of its
            // live `Buffer` and pairwise disjoint from every other op in this batch.
            // `submit_batch` waits until all batch worker tasks complete before returning.
            let dst_slice =
                unsafe { std::slice::from_raw_parts_mut(op.dst_addr as *mut u8, op.byte_len) };
            read_exact_loop(file, dst_slice, op.file_offset)?;
            total_bytes = total_bytes.saturating_add(op.byte_len as u64);
            idx += 1;
            continue;
        }

        let op_aligned_start = (op.file_offset / page_u64) * page_u64;
        let op_end = op.file_offset + op.byte_len as u64;
        let op_aligned_end = op_end.div_ceil(page_u64) * page_u64;

        if op_aligned_end - op_aligned_start > scratch_cap_u64 {
            // Multi-strip unaligned transfer through the worker's page-aligned scratch buffer.
            let mut cur_file_off = op.file_offset;
            let mut cur_dst_off = 0usize;
            let mut remaining = op.byte_len;
            while remaining > 0 {
                let win_start = (cur_file_off / page_u64) * page_u64;
                let lead = (cur_file_off - win_start) as usize;
                let copy_len = remaining.min(scratch_cap - lead);
                let win_raw_end = cur_file_off + copy_len as u64;
                let win_aligned_end = win_raw_end.div_ceil(page_u64) * page_u64;
                let read_end = win_aligned_end.min(file_len);
                let read_len = (read_end - win_start) as usize;
                debug_assert!(lead + copy_len <= read_len);

                read_exact_loop(file, &mut scratch.as_mut_slice()[..read_len], win_start)?;
                // SAFETY: `scratch` is exclusively owned by this worker; destination range
                // `[op.dst_addr + cur_dst_off .. + copy_len]` was validated in-bounds and
                // pairwise disjoint from every other op in the batch.
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        scratch.as_ptr().add(lead),
                        (op.dst_addr as *mut u8).add(cur_dst_off),
                        copy_len,
                    );
                }
                cur_file_off += copy_len as u64;
                cur_dst_off += copy_len;
                remaining -= copy_len;
            }
            total_bytes = total_bytes.saturating_add(op.byte_len as u64);
            idx += 1;
            continue;
        }

        // Coalesce adjacent or overlapping-page unaligned spans on the same shard
        // within this worker's `512 KiB` page-aligned scratch window.
        let win_start = op_aligned_start;
        let mut win_end = op_aligned_end;
        let mut group_end = idx + 1;
        while group_end < job.ops.len() {
            let next = job.ops[group_end];
            if next.shard_index != op.shard_index || is_direct_page_aligned(next, page_size) {
                break;
            }
            let next_aligned_start = (next.file_offset / page_u64) * page_u64;
            let next_aligned_end =
                (next.file_offset + next.byte_len as u64).div_ceil(page_u64) * page_u64;
            if next_aligned_start > win_end {
                break;
            }
            let merged_end = win_end.max(next_aligned_end);
            if merged_end - win_start > scratch_cap_u64 {
                break;
            }
            win_end = merged_end;
            group_end += 1;
        }

        let read_end = win_end.min(file_len);
        let read_len = (read_end - win_start) as usize;
        read_exact_loop(file, &mut scratch.as_mut_slice()[..read_len], win_start)?;

        for item in &job.ops[idx..group_end] {
            let lead = (item.file_offset - win_start) as usize;
            debug_assert!(lead + item.byte_len <= read_len);
            // SAFETY: `scratch` is exclusively owned by this worker and contains
            // `[win_start..read_end)`; each `item`'s destination range is validated
            // in-bounds and pairwise disjoint across the entire batch.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    scratch.as_ptr().add(lead),
                    item.dst_addr as *mut u8,
                    item.byte_len,
                );
            }
            total_bytes = total_bytes.saturating_add(item.byte_len as u64);
        }
        idx = group_end;
    }

    Ok(total_bytes)
}

fn pread_worker_loop(shared: Arc<PoolShared>, scratch_bytes: usize) {
    let mut scratch = PageAlignedScratch::allocate(scratch_bytes);
    loop {
        let job = {
            let mut queue = shared
                .queue
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            while queue.jobs.is_empty() && !queue.shutdown {
                queue = shared
                    .wake
                    .wait(queue)
                    .unwrap_or_else(|poisoned| poisoned.into_inner());
            }
            if let Some(job) = queue.jobs.pop_front() {
                job
            } else if queue.shutdown {
                break;
            } else {
                continue;
            }
        };

        let outcome = match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            execute_worker_job(&job, &mut scratch)
        })) {
            Ok(result) => result,
            Err(_) => Err(IoError::TransferFailed {
                status: "WorkerPanic".to_string(),
                reason: "PreadTransport worker thread panicked".to_string(),
            }),
        };
        job.batch.complete_one(outcome);
    }
}

/// Partition sorted non-zero read ops into up to `max_chunks` contiguous groups
/// balanced by byte count so adjacent/overlapping pages stay together for coalescing.
fn partition_ops_for_workers(ops: Vec<RawReadOp>, max_chunks: usize) -> Vec<Vec<RawReadOp>> {
    if ops.is_empty() {
        return Vec::new();
    }
    let chunk_count = ops.len().min(max_chunks.max(1));
    if chunk_count == 1 {
        return vec![ops];
    }
    let total_bytes: u64 = ops.iter().map(|op| op.byte_len as u64).sum();
    let target_per_chunk = total_bytes.div_ceil(chunk_count as u64).max(1);

    let mut chunks = Vec::with_capacity(chunk_count);
    let mut current = Vec::new();
    let mut current_bytes = 0u64;
    let total_ops = ops.len();

    for (index, op) in ops.into_iter().enumerate() {
        let remaining_ops = total_ops - index;
        let remaining_chunks = chunk_count - chunks.len();
        current.push(op);
        current_bytes = current_bytes.saturating_add(op.byte_len as u64);

        let must_split_for_remaining = remaining_ops == remaining_chunks;
        let hit_target = current_bytes >= target_per_chunk && chunks.len() + 1 < chunk_count;
        if (hit_target || must_split_for_remaining) && chunks.len() + 1 < chunk_count {
            chunks.push(std::mem::take(&mut current));
            current_bytes = 0;
        }
    }
    if !current.is_empty() {
        chunks.push(current);
    }
    chunks
}

/// Page-cache-bypassing, OS-page-aligned POSIX `pread` fallback transport into
/// shared Metal buffers, backed by a bounded 4-worker pool with per-worker
/// `512 KiB` anonymous VM scratch arenas.
pub struct PreadTransport {
    files: Arc<Vec<File>>,
    shard_lens: Arc<Vec<u64>>,
    page_size: usize,
    pool: PreadWorkerPool,
    bytes_read: Arc<AtomicU64>,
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
        let page_size = darwin_vm::os_page_size();
        let pool = PreadWorkerPool::new(page_size)?;
        Ok(Self {
            files: Arc::new(files),
            shard_lens: Arc::new(shard_lens),
            page_size,
            pool,
            bytes_read: Arc::new(AtomicU64::new(0)),
        })
    }

    /// Host OS VM page size queried at open (`sysconf(_SC_PAGESIZE)`).
    pub const fn page_size(&self) -> usize {
        self.page_size
    }

    /// Re-apply fail-open `F_NOCACHE` hints across all open shard FDs.
    pub fn set_nocache_hint(&self) {
        for file in self.files.iter() {
            apply_nocache_hint_fd(file, false);
        }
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

        let mut raw_ops = Vec::with_capacity(ops.len());
        let mut pinned_buffers = Vec::new();
        let can_async = wait.is_none() && signal.is_none();
        for op in ops {
            if op.span.byte_len == 0 {
                continue;
            }
            if op.dst.is_private() {
                return Err(IoError::TransferFailed {
                    status: "NonHostVisibleBuffer".to_string(),
                    reason: "destination MTLBuffer is StorageModePrivate (not host-visible)"
                        .to_string(),
                });
            }
            let base = op.dst.contents_ptr();
            if base.is_null() {
                return Err(IoError::TransferFailed {
                    status: "NonHostVisibleBuffer".to_string(),
                    reason: "destination MTLBuffer has null CPU contents pointer".to_string(),
                });
            }
            let dst_addr = (base as usize).checked_add(op.span.dst_offset).ok_or(
                IoError::BufferOutOfBounds {
                    dst_offset: op.span.dst_offset,
                    byte_len: op.span.byte_len,
                    buffer_len: op.dst.len(),
                },
            )?;
            if can_async {
                pinned_buffers.push(op.dst.clone());
            }
            raw_ops.push(RawReadOp {
                shard_index: op.span.shard_index,
                file_offset: op.span.file_offset,
                byte_len: op.span.byte_len,
                dst_addr,
            });
        }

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

        if !raw_ops.is_empty() {
            raw_ops.sort_unstable_by_key(|op| (op.shard_index, op.file_offset));
            let chunks = partition_ops_for_workers(raw_ops, PREAD_WORKER_COUNT);
            let batch = Arc::new(BatchCompletion::new(chunks.len()));
            let jobs: Vec<WorkerJob> = chunks
                .into_iter()
                .map(|chunk| WorkerJob {
                    files: Arc::clone(&self.files),
                    shard_lens: Arc::clone(&self.shard_lens),
                    page_size: self.page_size,
                    ops: chunk,
                    batch: Arc::clone(&batch),
                })
                .collect();
            self.pool.dispatch(jobs);
            if can_async {
                return Ok(IoSubmission::from_pread(
                    batch,
                    Arc::clone(&self.bytes_read),
                    pinned_buffers,
                ));
            }
            // Fence-ordered batches join before signaling `signal_fence`.
            let completed_bytes = batch.wait_all()?;
            self.bytes_read
                .fetch_add(completed_bytes, Ordering::Relaxed);
        }

        if let Some(signal_fence) = signal {
            signal_fence.event.set_signaled_value(signal_fence.value);
        }

        Ok(IoSubmission::completed())
    }

    fn total_bytes_read(&self) -> u64 {
        self.bytes_read.load(Ordering::Relaxed)
    }

    fn name(&self) -> &'static str {
        "pread"
    }

    fn set_nocache_hint(&self) {
        PreadTransport::set_nocache_hint(self);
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

    /// Open a transport optimized for streaming into `StorageModeShared` GPU pools.
    ///
    /// Defaults to `F_NOCACHE + F_RDAHEAD=0` async [`PreadTransport`] so multi-GiB
    /// cold expert reads bypass both XNU's VFS Unified Buffer Cache and `IOGPU`'s
    /// wired-collector (`iogpu.dynamic_lwm`) budget, avoiding `IOGPUCommandQueue`
    /// eviction stalls under high wired UMA occupancy. Honors explicit
    /// `GENIE_IO_TRANSPORT=metal` / `pread` overrides.
    pub fn open_for_shared_stream(
        device: &Device,
        shard_paths: &[PathBuf],
    ) -> Result<Self, IoError> {
        Self::open_for_shared_stream_with_mode(
            device,
            shard_paths,
            std::env::var(IO_TRANSPORT_ENV).ok().as_deref(),
        )
    }

    fn open_for_shared_stream_with_mode(
        device: &Device,
        shard_paths: &[PathBuf],
        mode: Option<&str>,
    ) -> Result<Self, IoError> {
        match mode.map(str::trim) {
            Some(value) if value.eq_ignore_ascii_case("metal") => {
                MetalIoTransport::open(device, shard_paths).map(Self::Metal)
            }
            None | Some("") => PreadTransport::open(shard_paths).map(Self::Pread),
            Some(value)
                if value.eq_ignore_ascii_case("pread") || value.eq_ignore_ascii_case("auto") =>
            {
                PreadTransport::open(shard_paths).map(Self::Pread)
            }
            Some(other) => Err(IoError::InvalidConfig(format!(
                "unsupported {IO_TRANSPORT_ENV} value '{other}' (expected 'metal', 'pread', or 'auto')"
            ))),
        }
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
    /// Apply fail-open `F_NOCACHE` hints on all underlying shard files when
    /// running in streamed MoE mode.
    pub fn set_nocache_hint(&self) {
        match self {
            Self::Metal(inner) => inner.set_nocache_hint(),
            Self::Pread(inner) => inner.set_nocache_hint(),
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

    fn total_bytes_read(&self) -> u64 {
        match self {
            Self::Metal(inner) => inner.total_bytes_read(),
            Self::Pread(inner) => inner.total_bytes_read(),
        }
    }

    fn name(&self) -> &'static str {
        match self {
            Self::Metal(inner) => inner.name(),
            Self::Pread(inner) => inner.name(),
        }
    }

    fn set_nocache_hint(&self) {
        AnyIoTransport::set_nocache_hint(self);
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
    #[test]
    fn overlapping_destination_ranges_rejected_including_aliased_subslices() {
        let device = Device::open(&[RMSNORM_KERNEL]).expect("open Metal device");
        let dir = TempDir::new("overlap");
        let shard = deterministic_bytes(0xDEAD_BEEF, 8192);
        let shard_paths = vec![dir.write_file("shard.bin", &shard)];

        let metal_tx =
            MetalIoTransport::open(&device, &shard_paths).expect("open MetalIoTransport");
        let pread_tx = PreadTransport::open(&shard_paths).expect("open PreadTransport");
        let unsignaled = device.new_shared_event().expect("create event");

        let mut parent = device.buffer_untracked(4096).expect("alloc parent");
        let canary = vec![0x99u8; 4096];
        parent.write_range(0, &canary).expect("fill canary");
        let sub_a = parent.byte_slice(100, 512).expect("sub_a");
        let sub_b = parent.byte_slice(300, 512).expect("sub_b");

        for tx in [
            &metal_tx as &dyn ExpertIoTransport,
            &pread_tx as &dyn ExpertIoTransport,
        ] {
            // Direct overlap within same buffer (`[64..192)` vs `[191..255)`).
            let same_buf_overlap = [
                IoBatchOp {
                    span: ShardReadSpan {
                        shard_index: 0,
                        file_offset: 0,
                        byte_len: 128,
                        dst_offset: 64,
                    },
                    dst: &parent,
                },
                IoBatchOp {
                    span: ShardReadSpan {
                        shard_index: 0,
                        file_offset: 256,
                        byte_len: 64,
                        dst_offset: 191,
                    },
                    dst: &parent,
                },
            ];
            let err = tx.submit_batch(
                &same_buf_overlap,
                Some(IoWaitFence {
                    event: &unsignaled,
                    value: 1,
                }),
                None,
            );
            assert!(
                matches!(err, Err(IoError::InvalidConfig(ref msg)) if msg.contains("overlapping")),
                "expected overlapping InvalidConfig on same buffer"
            );

            // Aliased sub-slice overlap (`parent[100+150..100+250]` overlaps `parent[300+0..300+100]`
            // -> wait: `100+220..100+320 = 320..420` overlaps `300+0..300+100 = 300..400`).
            let subslice_overlap = [
                IoBatchOp {
                    span: ShardReadSpan {
                        shard_index: 0,
                        file_offset: 16,
                        byte_len: 100,
                        dst_offset: 220,
                    },
                    dst: &sub_a,
                },
                IoBatchOp {
                    span: ShardReadSpan {
                        shard_index: 0,
                        file_offset: 512,
                        byte_len: 100,
                        dst_offset: 0,
                    },
                    dst: &sub_b,
                },
            ];
            let err = tx.submit_batch(
                &subslice_overlap,
                Some(IoWaitFence {
                    event: &unsignaled,
                    value: 1,
                }),
                None,
            );
            assert!(
                matches!(err, Err(IoError::InvalidConfig(ref msg)) if msg.contains("overlapping")),
                "expected overlapping InvalidConfig on aliased sub-slices"
            );

            assert_eq!(tx.total_bytes_read(), 0);
            assert_eq!(parent.read_bytes(), canary);
        }

        // Adjacent non-overlapping sub-slices (`parent[100+0..300]` and `parent[300+0..400]`) succeed.
        let adjacent_ok = [
            IoBatchOp {
                span: ShardReadSpan {
                    shard_index: 0,
                    file_offset: 13,
                    byte_len: 200,
                    dst_offset: 0,
                },
                dst: &sub_a,
            },
            IoBatchOp {
                span: ShardReadSpan {
                    shard_index: 0,
                    file_offset: 213,
                    byte_len: 100,
                    dst_offset: 0,
                },
                dst: &sub_b,
            },
        ];
        pread_tx
            .load_batch_sync(&adjacent_ok, None)
            .expect("adjacent non-overlapping sub-slices must succeed");
        assert_eq!(pread_tx.total_bytes_read(), 300);
        let got = parent.read_bytes();
        assert_eq!(&got[100..300], &shard[13..213]);
        assert_eq!(&got[300..400], &shard[213..313]);
    }

    #[cfg(feature = "device-tests")]
    #[test]
    fn pread_4_thread_concurrent_unaligned_multistrip_and_eof_tail_stress() {
        let device = Arc::new(Device::open(&[RMSNORM_KERNEL]).expect("open Metal device"));
        let dir = TempDir::new("pread_stress");
        let page = darwin_vm::os_page_size();
        assert!(page >= 4096 && page.is_power_of_two());

        // Shard 0: ~3.1 MiB with a non-page-multiple EOF tail (`+ 137` bytes).
        let big_len = 3 * 1024 * 1024 + page + 137;
        let shard0 = Arc::new(deterministic_bytes(0x5150_AAAA, big_len));
        // Shard 1: 4 pages + 313 bytes (non-page-multiple EOF tail).
        let small_len = 4 * page + 313;
        let shard1 = Arc::new(deterministic_bytes(0x6261_BBBB, small_len));

        let shard_paths = vec![
            dir.write_file("big.safetensors", &shard0),
            dir.write_file("tail.safetensors", &shard1),
        ];
        let pread_tx = Arc::new(PreadTransport::open(&shard_paths).expect("open PreadTransport"));
        assert_eq!(pread_tx.page_size(), page);
        assert_eq!(pread_tx.total_bytes_read(), 0);

        let multi_strip_len = (5 * 512 * 1024) + 73; // ~2.5 MiB + odd tail (> 512 KiB window)
        let unaligned_off = (page - 7) as u64;
        let eof_tail_off = (small_len - (2 * page + 19)) as u64;
        let eof_tail_len = 2 * page + 19; // ends exactly at non-page-multiple EOF

        let mut handles = Vec::new();
        for tid in 0..4usize {
            let dev = Arc::clone(&device);
            let tx = Arc::clone(&pread_tx);
            let s0 = Arc::clone(&shard0);
            let s1 = Arc::clone(&shard1);
            handles.push(thread::spawn(move || -> u64 {
                // Allocate demand-paged destination buffers (page-aligned base for direct-aligned test too).
                let (dst_big, _, _) =
                    darwin_vm::allocate_demand_paged_buffer(&dev, multi_strip_len + 64, false)
                        .expect("alloc dst_big");
                let (dst_coalesce, _, _) =
                    darwin_vm::allocate_demand_paged_buffer(&dev, 64 * 1024, false)
                        .expect("alloc dst_coalesce");
                let (dst_aligned, _, _) =
                    darwin_vm::allocate_demand_paged_buffer(&dev, 2 * page, false)
                        .expect("alloc dst_aligned");
                let (dst_eof, _, _) =
                    darwin_vm::allocate_demand_paged_buffer(&dev, eof_tail_len + 32, false)
                        .expect("alloc dst_eof");

                let big_off = unaligned_off + (tid as u64) * 31;
                let ops = [
                    // 1. 2.5 MiB unaligned multi-strip transfer (`offset = page - 7 + 31*tid`).
                    IoBatchOp {
                        span: ShardReadSpan {
                            shard_index: 0,
                            file_offset: big_off,
                            byte_len: multi_strip_len,
                            dst_offset: 17,
                        },
                        dst: &dst_big,
                    },
                    // 2. Adjacent/overlapping-page unaligned spans for coalescing.
                    IoBatchOp {
                        span: ShardReadSpan {
                            shard_index: 1,
                            file_offset: (page - 7) as u64,
                            byte_len: 1024,
                            dst_offset: 11,
                        },
                        dst: &dst_coalesce,
                    },
                    IoBatchOp {
                        span: ShardReadSpan {
                            shard_index: 1,
                            file_offset: (page + 512) as u64,
                            byte_len: page + 19,
                            dst_offset: 2048,
                        },
                        dst: &dst_coalesce,
                    },
                    // 3. Direct zero-copy page-aligned span (`file_offset`, `dst_addr`, `byte_len` all % page == 0).
                    IoBatchOp {
                        span: ShardReadSpan {
                            shard_index: 0,
                            file_offset: (2 * page) as u64,
                            byte_len: 2 * page,
                            dst_offset: 0,
                        },
                        dst: &dst_aligned,
                    },
                    // 4. Non-page-multiple EOF tail read (`ends exactly at shard1.len()`).
                    IoBatchOp {
                        span: ShardReadSpan {
                            shard_index: 1,
                            file_offset: eof_tail_off,
                            byte_len: eof_tail_len,
                            dst_offset: 9,
                        },
                        dst: &dst_eof,
                    },
                ];

                tx.load_batch_sync(&ops, None)
                    .expect("concurrent pread load_batch_sync");

                assert_eq!(
                    &dst_big.read_bytes()[17..17 + multi_strip_len],
                    &s0[big_off as usize..big_off as usize + multi_strip_len],
                    "thread {tid} multi-strip mismatch"
                );
                let coal = dst_coalesce.read_bytes();
                assert_eq!(
                    &coal[11..11 + 1024],
                    &s1[page - 7..page - 7 + 1024],
                    "thread {tid} coalesce span 0 mismatch"
                );
                assert_eq!(
                    &coal[2048..2048 + page + 19],
                    &s1[page + 512..page + 512 + page + 19],
                    "thread {tid} coalesce span 1 mismatch"
                );
                assert_eq!(
                    dst_aligned.read_bytes(),
                    &s0[2 * page..4 * page],
                    "thread {tid} direct page-aligned mismatch"
                );
                assert_eq!(
                    &dst_eof.read_bytes()[9..9 + eof_tail_len],
                    &s1[eof_tail_off as usize..eof_tail_off as usize + eof_tail_len],
                    "thread {tid} EOF tail mismatch"
                );

                (multi_strip_len + 1024 + (page + 19) + (2 * page) + eof_tail_len) as u64
            }));
        }

        let mut expected_total = 0u64;
        for h in handles {
            expected_total += h.join().expect("pread stress thread panicked");
        }
        assert_eq!(pread_tx.total_bytes_read(), expected_total);
    }

    #[cfg(feature = "device-tests")]
    #[test]
    fn metal_and_pread_into_unfaulted_demand_paged_buffers_and_flush_and_wait() {
        let device = Device::open(&[RMSNORM_KERNEL]).expect("open Metal device");
        let dir = TempDir::new("demand_paged_io");
        let page = darwin_vm::os_page_size();

        let shard = deterministic_bytes(0x7373_4242, 4 * page + 517);
        let shard_paths = vec![dir.write_file("dp.safetensors", &shard)];
        let metal_tx =
            MetalIoTransport::open(&device, &shard_paths).expect("open MetalIoTransport");
        let pread_tx = PreadTransport::open(&shard_paths).expect("open PreadTransport");

        for tx in [
            &metal_tx as &dyn ExpertIoTransport,
            &pread_tx as &dyn ExpertIoTransport,
        ] {
            let (dp_buf, is_dp, _) =
                darwin_vm::allocate_demand_paged_buffer(&device, 3 * page + 128, false)
                    .expect("alloc unfaulted demand-paged target");
            if cfg!(target_os = "macos") {
                assert!(is_dp, "expected demand-paged buffer on macOS");
            }
            let ops = [
                IoBatchOp {
                    span: ShardReadSpan {
                        shard_index: 0,
                        file_offset: page as u64,
                        byte_len: page,
                        dst_offset: 0,
                    },
                    dst: &dp_buf,
                },
                IoBatchOp {
                    span: ShardReadSpan {
                        shard_index: 0,
                        file_offset: (2 * page + 13) as u64,
                        byte_len: page + 111,
                        dst_offset: page + 7,
                    },
                    dst: &dp_buf,
                },
            ];
            tx.load_batch_sync(&ops, None)
                .expect("DMA into unfaulted demand-paged buffer");
            assert_eq!(tx.total_bytes_read(), (2 * page + 111) as u64);

            let got = dp_buf.read_bytes();
            assert_eq!(&got[..page], &shard[page..2 * page]);
            assert_eq!(
                &got[page + 7..page + 7 + page + 111],
                &shard[2 * page + 13..3 * page + 124]
            );
        }

        // Verify interior-mutable `Encoder::flush_and_wait(&self)` inside `host_step_beside`
        // completes prior GPU work for host readback without breaking `HostStepTicket::finish()`.
        let runner =
            crate::nn::host_step::HostStepRunner::new(&device).expect("create HostStepRunner");
        let width = 64usize;
        let x = device
            .buffer_from_bytes(&bytemuck_f32_bytes(&vec![3.0f32; width]))
            .expect("alloc x");
        let weight = device
            .buffer_from_bytes(&bytemuck_f32_bytes(&vec![1.0f32; width]))
            .expect("alloc weight");
        let mid_out = device
            .buffer_untracked(width * std::mem::size_of::<f32>())
            .expect("alloc mid_out");
        let tail_out = device
            .buffer_untracked(width * std::mem::size_of::<f32>())
            .expect("alloc tail_out");

        let enc = device.encode_plain().expect("open plain encoder");
        let (mid_first, ticket) = enc
            .host_step_beside(
                &runner,
                || Ok(()),
                |beside_enc| -> Result<f32, GpuError> {
                    encode_rmsnorm(beside_enc, &x, &weight, &mid_out, width, 1, 1e-5)?;
                    beside_enc.flush_and_wait()?;
                    let readback = mid_out.read_f32()?;
                    encode_rmsnorm(beside_enc, &mid_out, &weight, &tail_out, width, 1, 1e-5)?;
                    Ok(readback[0])
                },
            )
            .expect("host_step_beside with flush_and_wait");
        assert!(
            (mid_first - 1.0).abs() <= 1e-4,
            "mid readback after flush_and_wait got {mid_first}, expected ~1.0"
        );
        enc.finish().expect("finish enclosing encoder");
        ticket
            .finish()
            .expect("HostStepTicket::finish must succeed");
        let tail_vals = tail_out.read_f32().expect("read tail_out");
        assert!(
            (tail_vals[0] - 1.0).abs() <= 1e-4,
            "tail output got {}, expected ~1.0",
            tail_vals[0]
        );
    }

    #[test]
    #[cfg(feature = "device-tests")]
    fn storage_mode_private_root_and_subslice_io_guards() {
        let device = Device::open(&[]).expect("open Metal device");
        let dir = TempDir::new("private_guard");
        let shard: Vec<u8> = (0..1024usize).map(|i| (i & 0xFF) as u8).collect();
        let shard_path = dir.write_file("shard.bin", &shard);

        let pread_tx =
            PreadTransport::open(std::slice::from_ref(&shard_path)).expect("open PreadTransport");
        let priv_a = device.buffer_private(256).expect("alloc private buffer a");
        let priv_a_slice = priv_a.byte_slice(64, 128).expect("sub-slice private a");
        let priv_b = device.buffer_private(256).expect("alloc private buffer b");
        let priv_b_slice = priv_b.byte_slice(64, 128).expect("sub-slice private b");

        // PreadTransport must reject both root and sub-sliced StorageModePrivate buffers cleanly.
        for dst in [&priv_a, &priv_a_slice] {
            let err = pread_tx
                .load_batch_sync(
                    &[IoBatchOp {
                        span: ShardReadSpan {
                            shard_index: 0,
                            file_offset: 0,
                            byte_len: 64,
                            dst_offset: 0,
                        },
                        dst,
                    }],
                    None,
                )
                .expect_err("PreadTransport must reject StorageModePrivate buffer");
            assert!(
                matches!(err, IoError::TransferFailed { ref status, .. } if status == "NonHostVisibleBuffer"),
                "unexpected error for private buffer: {err:?}"
            );
        }

        // MetalIoTransport accepts two distinct sub-sliced StorageModePrivate buffers at identical offset 64.
        let mtl_tx = MetalIoTransport::open(&device, std::slice::from_ref(&shard_path))
            .expect("open MetalIoTransport");
        mtl_tx
            .load_batch_sync(
                &[
                    IoBatchOp {
                        span: ShardReadSpan {
                            shard_index: 0,
                            file_offset: 0,
                            byte_len: 64,
                            dst_offset: 0,
                        },
                        dst: &priv_a_slice,
                    },
                    IoBatchOp {
                        span: ShardReadSpan {
                            shard_index: 0,
                            file_offset: 64,
                            byte_len: 64,
                            dst_offset: 0,
                        },
                        dst: &priv_b_slice,
                    },
                ],
                None,
            )
            .expect("MetalIoTransport must handle distinct sub-sliced private buffers");
    }

    #[test]
    #[cfg(feature = "device-tests")]
    fn metal_io_transport_reuses_shared_queue_across_many_opens_without_thread_exhaustion() {
        // Regression test for macOS 26 IOGPUMetalIOCommandQueue thread-soft-limit
        // deadlock when opening >= 16 transports in a single process.
        let device = Device::open(&[]).expect("open Metal device");
        let dir = TempDir::new("shared_io_queue");
        let shard = deterministic_bytes(0x5151_9090, 4096);
        let shard_path = dir.write_file("shard.bin", &shard);
        let dst = device.buffer_untracked(4096).expect("alloc dst");

        for iter in 0..20usize {
            let tx = MetalIoTransport::open(&device, std::slice::from_ref(&shard_path))
                .expect("open MetalIoTransport");
            let off = (iter % 16) * 256;
            tx.load_batch_sync(
                &[IoBatchOp {
                    span: ShardReadSpan {
                        shard_index: 0,
                        file_offset: off as u64,
                        byte_len: 256,
                        dst_offset: 0,
                    },
                    dst: &dst,
                }],
                None,
            )
            .expect("DMA read on shared MTLIOCommandQueue");
            assert_eq!(&dst.read_bytes()[..256], &shard[off..off + 256]);
        }
    }

    #[test]
    #[cfg(feature = "device-tests")]
    fn pread_transport_async_submission_joins_on_wait_and_drop_and_shared_stream_defaults_pread() {
        let device = Device::open(&[]).expect("open Metal device");
        let dir = TempDir::new("pread_async_shared_stream");
        let shard = deterministic_bytes(0xC0DE_BEEF, 128 * 1024);
        let shard_path = dir.write_file("shard.bin", &shard);

        // `open_for_shared_stream` defaults to `pread`, honors `metal`, rejects invalid modes.
        let shared_default = AnyIoTransport::open_for_shared_stream_with_mode(
            &device,
            std::slice::from_ref(&shard_path),
            None,
        )
        .expect("shared stream default");
        assert_eq!(shared_default.name(), "pread");
        let shared_metal = AnyIoTransport::open_for_shared_stream_with_mode(
            &device,
            std::slice::from_ref(&shard_path),
            Some("metal"),
        )
        .expect("shared stream metal override");
        assert_eq!(shared_metal.name(), "metal");
        assert!(matches!(
            AnyIoTransport::open_for_shared_stream_with_mode(
                &device,
                std::slice::from_ref(&shard_path),
                Some("bogus"),
            ),
            Err(IoError::InvalidConfig(_))
        ));

        // 1. Explicit `wait_until_completed` delivers exact bytes and updates counter once.
        let dst_a = device.buffer_untracked(64 * 1024).expect("alloc dst_a");
        let sub_a = shared_default
            .submit_batch(
                &[IoBatchOp {
                    span: ShardReadSpan {
                        shard_index: 0,
                        file_offset: 16 * 1024,
                        byte_len: 64 * 1024,
                        dst_offset: 0,
                    },
                    dst: &dst_a,
                }],
                None,
                None,
            )
            .expect("submit async pread batch");
        sub_a
            .wait_until_completed()
            .expect("wait async pread batch");
        // Idempotent second wait must not double-count `total_bytes_read`.
        sub_a
            .wait_until_completed()
            .expect("second wait must be idempotent");
        assert_eq!(dst_a.read_bytes(), &shard[16 * 1024..80 * 1024]);
        assert_eq!(shared_default.total_bytes_read(), (64 * 1024) as u64);

        // 2. Dropping an unawaited submission joins all workers before returning.
        let dst_b = device.buffer_untracked(32 * 1024).expect("alloc dst_b");
        {
            let _unawaited = shared_default
                .submit_batch(
                    &[IoBatchOp {
                        span: ShardReadSpan {
                            shard_index: 0,
                            file_offset: 80 * 1024,
                            byte_len: 32 * 1024,
                            dst_offset: 0,
                        },
                        dst: &dst_b,
                    }],
                    None,
                    None,
                )
                .expect("submit drop-guarded pread batch");
        }
        assert_eq!(dst_b.read_bytes(), &shard[80 * 1024..112 * 1024]);
        assert_eq!(shared_default.total_bytes_read(), (96 * 1024) as u64);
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
