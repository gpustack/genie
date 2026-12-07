//! Model-agnostic mid-graph GPU-to-host synchronization over `MTLSharedEvent`.
//!
//! Allows an open Metal [`Encoder`] to:
//! 1. Signal a persistent host worker via `Encoder::signal_event` (committing CB0),
//! 2. Keep the GPU busy executing independent `beside` compute dispatches (or wait
//!    immediately in [`HostStepMode::Inline`]),
//! 3. Hardware-wait on completion via `Encoder::wait_event` without draining the
//!    command queue or blocking the CPU encoding thread before CB1 commits.
//!
//! All `Send + Sync` wrappers around `MTLBuffer` and `MTLSharedEvent` live here so
//! model crates can remain `#![forbid(unsafe_code)]`.

use std::collections::VecDeque;
use std::fmt;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::slice;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::{self, JoinHandle};

use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;

use mtl::MTLSharedEvent;

use super::{Buffer, Device, Encoder, GpuError, Range};

/// Default kernel wait timeout (in milliseconds) for a [`HostStepRunner`] waiting
/// on the GPU to signal a mid-graph `MTLSharedEvent`.
pub const DEFAULT_HOST_STEP_TIMEOUT_MS: u64 = 10_000;

/// Mid-graph GPU-to-host synchronization schedule for [`Encoder::host_step_beside`]
/// and [`Encoder::host_step_inline`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HostStepMode {
    /// Keep the GPU busy executing independent `beside` compute dispatches
    /// while the host closure runs, then hardware-wait before dependent work.
    Beside,
    /// Signal the host worker and immediately hardware-wait for completion.
    Inline,
}

/// Errors produced by [`HostStepRunner`] or [`HostStepTicket`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum HostStepError {
    /// Runner was constructed in disabled mode (`--no-async-schedule`).
    Disabled,
    /// The persistent host worker exited unexpectedly.
    WorkerStopped,
    /// The GPU did not signal `expected_value` within `timeout_ms`.
    Timeout {
        expected_value: u64,
        current_value: u64,
        timeout_ms: u64,
    },
    /// The host closure returned an error message.
    Closure(String),
    /// The host closure panicked; the worker caught the unwind and released the GPU.
    Panic(String),
    /// Caller attempted to await a [`HostStepTicket`] synchronously before the
    /// owning [`Encoder`] committed the post-wait command buffer.
    AwaitedBeforeCommit,
}

impl fmt::Display for HostStepError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Disabled => write!(f, "host step runner is disabled"),
            Self::WorkerStopped => write!(f, "host step worker thread is not running"),
            Self::Timeout {
                expected_value,
                current_value,
                timeout_ms,
            } => write!(
                f,
                "host step timed out after {timeout_ms} ms waiting for MTLSharedEvent value {expected_value} (current {current_value})"
            ),
            Self::Closure(msg) => write!(f, "host step closure failed: {msg}"),
            Self::Panic(msg) => write!(f, "host step closure panicked: {msg}"),
            Self::AwaitedBeforeCommit => write!(
                f,
                "HostStepTicket cannot be awaited synchronously before the owning Encoder commits CB1"
            ),
        }
    }
}

impl std::error::Error for HostStepError {}

impl From<HostStepError> for GpuError {
    fn from(err: HostStepError) -> Self {
        Self::Encode(err.to_string())
    }
}

/// Audited `Send + Sync` wrapper around a retained `MTLSharedEvent`.
///
/// Apple's `MTLSharedEvent` API (`signaledValue`, `setSignaledValue:`,
/// `waitUntilSignaledValue:timeoutMS:`) is documented thread-safe for concurrent
/// CPU/GPU synchronization across threads.
#[derive(Clone)]
pub struct SharedEventHandle {
    inner: Retained<ProtocolObject<dyn MTLSharedEvent>>,
}

// SAFETY: `MTLSharedEvent` is explicitly thread-safe for cross-thread and
// CPU<->GPU event signaling and waiting; `Retained` manages ObjC refcounts atomically.
unsafe impl Send for SharedEventHandle {}
unsafe impl Sync for SharedEventHandle {}

impl fmt::Debug for SharedEventHandle {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SharedEventHandle")
            .field("signaled_value", &self.signaled_value())
            .finish()
    }
}

impl SharedEventHandle {
    /// Wrap a newly created `MTLSharedEvent`.
    pub fn new(device: &Device) -> Result<Self, GpuError> {
        let inner = device.new_shared_event()?;
        Ok(Self { inner })
    }

    /// Borrow the underlying Metal shared event protocol object.
    pub fn raw_event(&self) -> &ProtocolObject<dyn MTLSharedEvent> {
        &self.inner
    }

    /// Current monotonically signaled event value.
    pub fn signaled_value(&self) -> u64 {
        self.inner.signaled_value()
    }

    /// Advance the shared event from the host.
    pub fn set_signaled_value(&self, value: u64) {
        self.inner.set_signaled_value(value);
    }

    /// Block in the kernel until the event reaches `value` or `timeout_ms` elapses.
    pub fn wait_until_signaled_value_timeout_ms(&self, value: u64, timeout_ms: u64) -> bool {
        self.inner
            .wait_until_signaled_value_timeout_ms(value, timeout_ms)
    }
}

/// Audited `Send + Sync` read-only host view into a `StorageModeShared` [`Buffer`].
///
/// Retains the underlying `MTLBuffer` allocation alive for the lifetime of the view.
/// Safe to read inside a [`HostStepRunner`] closure after the GPU has signaled the
/// preceding `MTLSharedEvent` and before the host signals completion.
#[derive(Clone)]
pub struct HostBufferView {
    buffer: Buffer,
    offset: usize,
    len: usize,
}

// SAFETY: `Buffer` retains an `MTLBuffer` allocated with `STORAGE_MODE_SHARED` whose
// backing virtual address is immutable for the lifetime of the `MTLBuffer` (kept alive
// by `self.buffer`). `HostBufferView` exposes strictly shared read-only access, and
// phase separation against GPU writes is enforced by the `MTLSharedEvent` fence.
unsafe impl Send for HostBufferView {}
unsafe impl Sync for HostBufferView {}

impl fmt::Debug for HostBufferView {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("HostBufferView")
            .field("offset", &self.offset)
            .field("len", &self.len)
            .finish()
    }
}

impl HostBufferView {
    /// Construct a checked read-only host view covering `offset..offset + len` of `buffer`.
    pub fn from_buffer(buffer: &Buffer, offset: usize, len: usize) -> Result<Self, GpuError> {
        if buffer.is_private() {
            return Err(GpuError::Encode(
                "HostBufferView requires a StorageModeShared buffer".to_string(),
            ));
        }
        let _ = Range::check(offset, len, buffer.len())?;
        Ok(Self {
            buffer: buffer.clone(),
            offset,
            len,
        })
    }

    /// Construct a read-only host view covering the entire `buffer`.
    pub fn whole(buffer: &Buffer) -> Self {
        assert!(
            !buffer.is_private(),
            "HostBufferView::whole requires a StorageModeShared buffer"
        );
        Self {
            buffer: buffer.clone(),
            offset: 0,
            len: buffer.len(),
        }
    }

    /// Byte length of this view.
    pub const fn len(&self) -> usize {
        self.len
    }

    /// Whether this view covers zero bytes.
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Borrow the underlying shared bytes.
    pub fn as_slice(&self) -> &[u8] {
        if self.len == 0 {
            return &[];
        }
        let ptr = self.buffer.contents_ptr().wrapping_add(self.offset);
        // SAFETY: `offset..offset + len` was bounds-checked against `buffer.len()` at
        // construction, `self.buffer` keeps the `StorageModeShared` `MTLBuffer` alive,
        // and the caller synchronizes GPU writes via the `HostStep` event fence.
        unsafe { slice::from_raw_parts(ptr, self.len) }
    }

    /// Read a little-endian `u32` at element index `index` (byte offset `index * 4`).
    pub fn read_u32_at(&self, index: usize) -> Result<u32, GpuError> {
        let byte_off = index.checked_mul(4).ok_or(GpuError::RangeOutOfBounds {
            offset: usize::MAX,
            len: 4,
            available: self.len,
        })?;
        let end = byte_off.checked_add(4).ok_or(GpuError::RangeOutOfBounds {
            offset: byte_off,
            len: 4,
            available: self.len,
        })?;
        if end > self.len {
            return Err(GpuError::RangeOutOfBounds {
                offset: byte_off,
                len: 4,
                available: self.len,
            });
        }
        let bytes = self.as_slice();
        Ok(u32::from_le_bytes([
            bytes[byte_off],
            bytes[byte_off + 1],
            bytes[byte_off + 2],
            bytes[byte_off + 3],
        ]))
    }

    /// Copy `out.len()` little-endian `u32` elements starting at byte offset 0.
    pub fn read_u32_slice(&self, out: &mut [u32]) -> Result<(), GpuError> {
        let need = out.len().checked_mul(4).ok_or(GpuError::ReadbackTooLarge {
            wanted: usize::MAX,
            available: self.len,
        })?;
        if need > self.len {
            return Err(GpuError::ReadbackTooLarge {
                wanted: need,
                available: self.len,
            });
        }
        let src = self.as_slice();
        for (i, dst) in out.iter_mut().enumerate() {
            let b = i * 4;
            *dst = u32::from_le_bytes([src[b], src[b + 1], src[b + 2], src[b + 3]]);
        }
        Ok(())
    }
}

/// Audited `Send + Sync` mutable host view into a `StorageModeShared` [`Buffer`].
///
/// Retains the underlying `MTLBuffer` allocation alive for the lifetime of the view.
/// Mutating operations require `&mut self`, enforcing exclusive host write access, while
/// GPU visibility is synchronized by the `HostStep` `MTLSharedEvent` fence.
pub struct HostBufferMutView {
    buffer: Buffer,
    offset: usize,
    len: usize,
}

// SAFETY: `Buffer` retains an `MTLBuffer` allocated with `STORAGE_MODE_SHARED` whose
// backing virtual address is immutable for the lifetime of the `MTLBuffer` (kept alive
// by `self.buffer`). All writes require `&mut self` (matching `&mut [u8]: Send + Sync`),
// and GPU reads wait on the `MTLSharedEvent` completion value signaled after the host
// closure finishes.
unsafe impl Send for HostBufferMutView {}
unsafe impl Sync for HostBufferMutView {}

impl fmt::Debug for HostBufferMutView {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("HostBufferMutView")
            .field("offset", &self.offset)
            .field("len", &self.len)
            .finish()
    }
}

impl HostBufferMutView {
    /// Construct a checked mutable host view covering `offset..offset + len` of `buffer`.
    pub fn from_buffer(buffer: &Buffer, offset: usize, len: usize) -> Result<Self, GpuError> {
        if buffer.is_private() {
            return Err(GpuError::Encode(
                "HostBufferMutView requires a StorageModeShared buffer".to_string(),
            ));
        }
        let _ = Range::check(offset, len, buffer.len())?;
        Ok(Self {
            buffer: buffer.clone(),
            offset,
            len,
        })
    }

    /// Construct a mutable host view covering the entire `buffer`.
    pub fn whole(buffer: &Buffer) -> Self {
        assert!(
            !buffer.is_private(),
            "HostBufferMutView::whole requires a StorageModeShared buffer"
        );
        Self {
            buffer: buffer.clone(),
            offset: 0,
            len: buffer.len(),
        }
    }

    /// Byte length of this view.
    pub const fn len(&self) -> usize {
        self.len
    }

    /// Whether this view covers zero bytes.
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Borrow the underlying shared bytes immutably.
    pub fn as_slice(&self) -> &[u8] {
        if self.len == 0 {
            return &[];
        }
        let ptr = self.buffer.contents_ptr().wrapping_add(self.offset);
        // SAFETY: Checked bounds and retained `StorageModeShared` buffer.
        unsafe { slice::from_raw_parts(ptr, self.len) }
    }

    /// Borrow the underlying shared bytes mutably.
    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        if self.len == 0 {
            return &mut [];
        }
        let ptr = self.buffer.contents_ptr().wrapping_add(self.offset);
        // SAFETY: Checked bounds, retained `StorageModeShared` buffer, and `&mut self`
        // exclusivity during the host phase between `signal_event` and `wait_event`.
        unsafe { slice::from_raw_parts_mut(ptr, self.len) }
    }

    /// Write `src` bytes at `byte_offset` inside this view.
    pub fn write_bytes_at(&mut self, byte_offset: usize, src: &[u8]) -> Result<(), GpuError> {
        let range = Range::check(byte_offset, src.len(), self.len)?;
        self.as_mut_slice()[range.start()..range.end()].copy_from_slice(src);
        Ok(())
    }

    /// Write a little-endian `u32` at element index `index` (byte offset `index * 4`).
    pub fn write_u32_at(&mut self, index: usize, value: u32) -> Result<(), GpuError> {
        let byte_off = index.checked_mul(4).ok_or(GpuError::RangeOutOfBounds {
            offset: usize::MAX,
            len: 4,
            available: self.len,
        })?;
        self.write_bytes_at(byte_off, &value.to_le_bytes())
    }

    /// Write a slice of little-endian `u32` elements starting at byte offset 0.
    pub fn write_u32_slice(&mut self, values: &[u32]) -> Result<(), GpuError> {
        let need = values.len().checked_mul(4).ok_or(GpuError::WriteTooLarge {
            wanted: usize::MAX,
            available: self.len,
        })?;
        if need > self.len {
            return Err(GpuError::WriteTooLarge {
                wanted: need,
                available: self.len,
            });
        }
        let dst = self.as_mut_slice();
        for (i, &v) in values.iter().enumerate() {
            let b = i * 4;
            dst[b..b + 4].copy_from_slice(&v.to_le_bytes());
        }
        Ok(())
    }
}

struct CompletionState {
    done: bool,
    error: Option<HostStepError>,
}

struct HostStepCompletion {
    state: Mutex<CompletionState>,
    cv: Condvar,
}

impl HostStepCompletion {
    fn new() -> Arc<Self> {
        Arc::new(Self {
            state: Mutex::new(CompletionState {
                done: false,
                error: None,
            }),
            cv: Condvar::new(),
        })
    }

    fn complete(&self, error: Option<HostStepError>) {
        let mut guard = self
            .state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        guard.error = error;
        guard.done = true;
        self.cv.notify_all();
    }

    fn wait_and_take_result(&self) -> Result<(), HostStepError> {
        let mut guard = self
            .state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        while !guard.done {
            guard = self
                .cv
                .wait(guard)
                .unwrap_or_else(|poisoned| poisoned.into_inner());
        }
        match guard.error.take() {
            Some(err) => Err(err),
            None => Ok(()),
        }
    }
}

/// RAII guard guaranteeing `event.set_signaled_value(done_value)` runs on every
/// exit path (normal completion, closure error, timeout, or panic unwind) so the
/// GPU `wait_event` never hits a Metal watchdog timeout.
struct SignalOnExitGuard<'a> {
    event: &'a SharedEventHandle,
    done_value: u64,
    signaled: bool,
}

impl<'a> SignalOnExitGuard<'a> {
    fn new(event: &'a SharedEventHandle, done_value: u64) -> Self {
        Self {
            event,
            done_value,
            signaled: false,
        }
    }

    fn signal_now(&mut self) {
        if !self.signaled {
            self.event.set_signaled_value(self.done_value);
            self.signaled = true;
        }
    }
}

impl Drop for SignalOnExitGuard<'_> {
    fn drop(&mut self) {
        self.signal_now();
    }
}

type HostStepFn = Box<dyn FnOnce() -> Result<(), String> + Send + 'static>;

struct HostStepJob {
    wait_value: u64,
    done_value: u64,
    timeout_ms: u64,
    closure: HostStepFn,
    completion: Arc<HostStepCompletion>,
}

struct WorkerQueue {
    jobs: VecDeque<HostStepJob>,
    shutdown: bool,
}

struct WorkerShared {
    event: SharedEventHandle,
    queue: Mutex<WorkerQueue>,
    cv: Condvar,
}

fn panic_payload_to_string(payload: Box<dyn std::any::Any + Send>) -> String {
    if let Some(s) = payload.downcast_ref::<&str>() {
        (*s).to_owned()
    } else if let Some(s) = payload.downcast_ref::<String>() {
        s.clone()
    } else {
        "non-string panic payload".to_owned()
    }
}

fn worker_loop(shared: Arc<WorkerShared>) {
    loop {
        let job = {
            let mut guard = shared
                .queue
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            loop {
                if let Some(job) = guard.jobs.pop_front() {
                    break Some(job);
                }
                if guard.shutdown {
                    break None;
                }
                guard = shared
                    .cv
                    .wait(guard)
                    .unwrap_or_else(|poisoned| poisoned.into_inner());
            }
        };
        let Some(job) = job else {
            break;
        };

        let mut signal_guard = SignalOnExitGuard::new(&shared.event, job.done_value);
        let signaled = shared
            .event
            .wait_until_signaled_value_timeout_ms(job.wait_value, job.timeout_ms);

        let err = if !signaled {
            Some(HostStepError::Timeout {
                expected_value: job.wait_value,
                current_value: shared.event.signaled_value(),
                timeout_ms: job.timeout_ms,
            })
        } else {
            match catch_unwind(AssertUnwindSafe(job.closure)) {
                Ok(Ok(())) => None,
                Ok(Err(msg)) => Some(HostStepError::Closure(msg)),
                Err(payload) => Some(HostStepError::Panic(panic_payload_to_string(payload))),
            }
        };

        // Always advance the GPU completion fence before waking host waiters.
        signal_guard.signal_now();
        job.completion.complete(err);
    }
}

struct ActiveRunner {
    shared: Arc<WorkerShared>,
    next_value: AtomicU64,
    timeout_ms: AtomicU64,
    worker: Option<JoinHandle<()>>,
}

impl Drop for ActiveRunner {
    fn drop(&mut self) {
        {
            let mut guard = self
                .shared
                .queue
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            guard.shutdown = true;
        }
        self.shared.cv.notify_all();
        if let Some(handle) = self.worker.take() {
            let _ = handle.join();
        }
    }
}

/// Persistent single-thread mid-graph host-step runner backed by one `MTLSharedEvent`.
///
/// Blocks in kernel sleep (`Condvar` when idle, `waitUntilSignaledValue:timeoutMS:`
/// while waiting for the GPU) with zero busy-spinning. When constructed via
/// [`HostStepRunner::disabled`], spawns zero threads.
pub struct HostStepRunner {
    active: Option<ActiveRunner>,
}

impl fmt::Debug for HostStepRunner {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match &self.active {
            Some(a) => f
                .debug_struct("HostStepRunner")
                .field("enabled", &true)
                .field("next_value", &a.next_value.load(Ordering::Relaxed))
                .field("timeout_ms", &a.timeout_ms.load(Ordering::Relaxed))
                .finish(),
            None => f
                .debug_struct("HostStepRunner")
                .field("enabled", &false)
                .finish(),
        }
    }
}

impl HostStepRunner {
    /// Create an active runner with one persistent host worker thread and a fresh
    /// `MTLSharedEvent`.
    pub fn new(device: &Device) -> Result<Self, GpuError> {
        let event = SharedEventHandle::new(device)?;
        let shared = Arc::new(WorkerShared {
            event,
            queue: Mutex::new(WorkerQueue {
                jobs: VecDeque::new(),
                shutdown: false,
            }),
            cv: Condvar::new(),
        });
        let worker_shared = Arc::clone(&shared);
        let worker = thread::Builder::new()
            .name("genie-host-step".to_owned())
            .spawn(move || worker_loop(worker_shared))
            .map_err(|err| GpuError::Encode(format!("failed to spawn host step worker: {err}")))?;
        Ok(Self {
            active: Some(ActiveRunner {
                shared,
                next_value: AtomicU64::new(1),
                timeout_ms: AtomicU64::new(DEFAULT_HOST_STEP_TIMEOUT_MS),
                worker: Some(worker),
            }),
        })
    }

    /// Create a disabled runner that spawns zero threads (`--no-async-schedule`).
    pub const fn disabled() -> Self {
        Self { active: None }
    }

    /// Create an enabled runner when `enabled == true`, or a zero-thread disabled
    /// runner otherwise.
    pub fn new_with_enabled(device: &Device, enabled: bool) -> Result<Self, GpuError> {
        if enabled {
            Self::new(device)
        } else {
            Ok(Self::disabled())
        }
    }

    /// Whether this runner is active and owns a persistent worker thread.
    pub const fn is_enabled(&self) -> bool {
        self.active.is_some()
    }

    /// Override the kernel wait timeout (in milliseconds) for future host steps.
    pub fn set_timeout_ms(&self, timeout_ms: u64) {
        if let Some(active) = &self.active {
            active
                .timeout_ms
                .store(timeout_ms.max(1), Ordering::Relaxed);
        }
    }

    /// Current monotonic event counter (next GPU signal value to allocate).
    pub fn next_event_value(&self) -> u64 {
        self.active
            .as_ref()
            .map_or(0, |a| a.next_value.load(Ordering::Acquire))
    }

    /// Current signaled value on the underlying `MTLSharedEvent` (`0` if disabled).
    pub fn signaled_value(&self) -> u64 {
        self.active
            .as_ref()
            .map_or(0, |a| a.shared.event.signaled_value())
    }

    fn active(&self) -> Result<&ActiveRunner, HostStepError> {
        self.active.as_ref().ok_or(HostStepError::Disabled)
    }

    pub(crate) fn allocate_fence_pair(&self) -> Result<(u64, u64), HostStepError> {
        let active = self.active()?;
        let wait_value = active.next_value.fetch_add(2, Ordering::AcqRel);
        let done_value = wait_value + 1;
        Ok((wait_value, done_value))
    }

    pub(crate) fn raw_event(&self) -> Result<&ProtocolObject<dyn MTLSharedEvent>, HostStepError> {
        Ok(self.active()?.shared.event.raw_event())
    }

    pub(crate) fn submit_job<F>(
        &self,
        wait_value: u64,
        done_value: u64,
        encoder_committed: Arc<AtomicBool>,
        closure: F,
    ) -> Result<HostStepTicket, HostStepError>
    where
        F: FnOnce() -> Result<(), String> + Send + 'static,
    {
        let active = self.active()?;
        let timeout_ms = active.timeout_ms.load(Ordering::Relaxed);
        let completion = HostStepCompletion::new();
        {
            let mut guard = active
                .shared
                .queue
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            if guard.shutdown {
                return Err(HostStepError::WorkerStopped);
            }
            guard.jobs.push_back(HostStepJob {
                wait_value,
                done_value,
                timeout_ms,
                closure: Box::new(closure),
                completion: Arc::clone(&completion),
            });
        }
        active.shared.cv.notify_one();
        Ok(HostStepTicket {
            wait_value,
            done_value,
            completion,
            encoder_committed,
            finished: false,
        })
    }
}

/// RAII handle representing one submitted mid-graph host step.
///
/// Guarantees:
/// - Calling [`HostStepTicket::finish`] before the owning [`Encoder`] commits CB1
///   is rejected with [`HostStepError::AwaitedBeforeCommit`].
/// - Dropping the ticket without calling [`HostStepTicket::finish`] (for instance on
///   an early `?` encode error after `signal_event`) synchronously drains the worker
///   job in [`Drop`] so the background thread can never race against teardown or the
///   next round's buffers.
pub struct HostStepTicket {
    wait_value: u64,
    done_value: u64,
    completion: Arc<HostStepCompletion>,
    encoder_committed: Arc<AtomicBool>,
    finished: bool,
}

impl fmt::Debug for HostStepTicket {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("HostStepTicket")
            .field("wait_value", &self.wait_value)
            .field("done_value", &self.done_value)
            .field("finished", &self.finished)
            .finish()
    }
}

impl HostStepTicket {
    /// GPU signal value that wakes the host worker for this step.
    pub const fn wait_value(&self) -> u64 {
        self.wait_value
    }

    /// Host completion value that releases the GPU `wait_event` for this step.
    pub const fn done_value(&self) -> u64 {
        self.done_value
    }

    /// Check the host-step error latch after the owning [`Encoder`] has committed CB1
    /// (typically immediately after `encoder.finish()`).
    ///
    /// Returns [`HostStepError::AwaitedBeforeCommit`] if called before the owning
    /// [`Encoder`] commits CB1.
    pub fn finish(mut self) -> Result<(), HostStepError> {
        if !self.encoder_committed.load(Ordering::Acquire) {
            return Err(HostStepError::AwaitedBeforeCommit);
        }
        self.finished = true;
        self.completion.wait_and_take_result()
    }
}

impl Drop for HostStepTicket {
    fn drop(&mut self) {
        if !self.finished {
            self.finished = true;
            // CB0 was already committed by `signal_event`, so the worker is guaranteed
            // to wake (or time out) and finish; join here so no worker can outlive
            // early `?` returns or race against next-round state.
            let _ = self.completion.wait_and_take_result();
        }
    }
}

impl Encoder<'_> {
    /// Execute a mid-graph host step overlapped with independent GPU `beside_fn`
    /// compute dispatches ([`HostStepMode::Beside`]).
    ///
    /// Sequence:
    /// 1. `signal_event(wait_value)` — commits CB0 immediately so the GPU starts
    ///    executing pre-step work and wakes the host worker upon completion.
    /// 2. Submits `host_fn` to `runner`'s persistent worker thread.
    /// 3. Runs `beside_fn(self)` on the new CB1 while CB0 + `host_fn` run concurrently.
    ///    If `beside_fn` returns `Err`, the RAII [`HostStepTicket`] drains the worker
    ///    job cleanly before returning `Err`.
    /// 4. Encodes `wait_event(done_value)` on CB1 before returning `(beside_out, ticket)`.
    pub fn host_step_beside<F, B, R, E>(
        &self,
        runner: &HostStepRunner,
        host_fn: F,
        beside_fn: B,
    ) -> Result<(R, HostStepTicket), E>
    where
        F: FnOnce() -> Result<(), String> + Send + 'static,
        B: FnOnce(&Encoder<'_>) -> Result<R, E>,
        E: From<GpuError> + From<HostStepError>,
    {
        self.host_step_with_mode(runner, HostStepMode::Beside, host_fn, beside_fn)
    }

    /// Execute a mid-graph host step with no beside GPU work ([`HostStepMode::Inline`]).
    ///
    /// Sequence: `signal_event(wait_value)` -> submit `host_fn` -> `wait_event(done_value)`.
    pub fn host_step_inline<F>(
        &self,
        runner: &HostStepRunner,
        host_fn: F,
    ) -> Result<HostStepTicket, GpuError>
    where
        F: FnOnce() -> Result<(), String> + Send + 'static,
    {
        let ((), ticket) = self.host_step_with_mode::<F, _, (), GpuError>(
            runner,
            HostStepMode::Inline,
            host_fn,
            |_| Ok(()),
        )?;
        Ok(ticket)
    }

    /// Execute a mid-graph host step under an explicit [`HostStepMode`].
    pub fn host_step_with_mode<F, B, R, E>(
        &self,
        runner: &HostStepRunner,
        mode: HostStepMode,
        host_fn: F,
        beside_fn: B,
    ) -> Result<(R, HostStepTicket), E>
    where
        F: FnOnce() -> Result<(), String> + Send + 'static,
        B: FnOnce(&Encoder<'_>) -> Result<R, E>,
        E: From<GpuError> + From<HostStepError>,
    {
        let raw_event = runner.raw_event().map_err(E::from)?;
        let (wait_value, done_value) = runner.allocate_fence_pair().map_err(E::from)?;
        self.signal_event(raw_event, wait_value).map_err(E::from)?;
        let ticket = runner
            .submit_job(
                wait_value,
                done_value,
                Arc::clone(&self.host_step_committed),
                host_fn,
            )
            .map_err(E::from)?;
        let beside_out = match mode {
            HostStepMode::Beside => beside_fn(self)?,
            HostStepMode::Inline => beside_fn(self)?,
        };
        self.wait_event(raw_event, done_value).map_err(E::from)?;
        Ok((beside_out, ticket))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn host_step_disabled_spawns_no_thread_and_rejects_submit() {
        let runner = HostStepRunner::disabled();
        assert!(!runner.is_enabled());
        assert_eq!(runner.next_event_value(), 0);
        assert_eq!(runner.signaled_value(), 0);
        assert!(matches!(runner.active(), Err(HostStepError::Disabled)));
    }

    #[cfg(feature = "device-tests")]
    #[test]
    fn host_buffer_views_enforce_bounds() {
        let device = Device::open(&[]).expect("open Metal device");
        let buf = device.buffer(16).unwrap();
        assert!(HostBufferView::from_buffer(&buf, 0, 16).is_ok());
        assert!(HostBufferView::from_buffer(&buf, 12, 8).is_err());
        assert!(HostBufferView::from_buffer(&buf, usize::MAX, 4).is_err());
        assert!(HostBufferMutView::from_buffer(&buf, 4, 12).is_ok());
        assert!(HostBufferMutView::from_buffer(&buf, 8, 12).is_err());
        let view = HostBufferView::from_buffer(&buf, 0, 8).unwrap();
        assert!(view.read_u32_at(1).is_ok());
        assert!(view.read_u32_at(2).is_err());
        let mut mview = HostBufferMutView::from_buffer(&buf, 0, 8).unwrap();
        assert!(mview.write_u32_at(1, 42).is_ok());
        assert!(mview.write_u32_at(2, 42).is_err());
    }

    #[cfg(feature = "device-tests")]
    mod device_tests {
        use super::*;
        use crate::nn::{encode_gdn_copy_f32 as encode_copy_f32, GDN_COPY_F32_KERNEL};
        use std::time::Duration;

        fn open_test_device() -> Device {
            Device::open(&[GDN_COPY_F32_KERNEL]).expect("open Metal device for host_step tests")
        }

        #[test]
        fn host_step_gpu_to_host_beside_gpu_roundtrip_parity() {
            let device = open_test_device();
            let runner = HostStepRunner::new(&device).expect("create HostStepRunner");
            assert!(runner.is_enabled());

            let n = 64usize;
            let src_a: Vec<f32> = (0..n).map(|i| (i as f32) * 1.5 + 0.25).collect();
            let beside_src: Vec<f32> = (0..n).map(|i| (i as f32) * -2.0 + 10.0).collect();

            let mut buf_in = device.buffer(n * 4).unwrap();
            buf_in.write_f32(&src_a).unwrap();
            let buf_a = device.buffer(n * 4).unwrap();
            let buf_b = device.buffer(n * 4).unwrap();
            let buf_out = device.buffer(n * 4).unwrap();

            let mut buf_beside_in = device.buffer(n * 4).unwrap();
            buf_beside_in.write_f32(&beside_src).unwrap();
            let buf_beside_out = device.buffer(n * 4).unwrap();

            let view_a = HostBufferView::whole(&buf_a);
            let mut view_b = HostBufferMutView::whole(&buf_b);

            let enc = device.encode_plain().unwrap();
            // Phase 0 (CB0): GPU writes buffer A from buf_in.
            encode_copy_f32(&enc, &buf_in, &buf_a, n).unwrap();

            // Mid-graph HostStep Beside: CPU reads A, transforms x -> x * 2 + 1 into B,
            // while GPU runs an independent copy on beside_in -> beside_out.
            let ((), ticket) = enc
                .host_step_beside(
                    &runner,
                    move || {
                        let raw = view_a.as_slice();
                        let dst = view_b.as_mut_slice();
                        for i in 0..n {
                            let v = f32::from_le_bytes(raw[i * 4..i * 4 + 4].try_into().unwrap());
                            let out = v * 2.0 + 1.0;
                            dst[i * 4..i * 4 + 4].copy_from_slice(&out.to_le_bytes());
                        }
                        Ok(())
                    },
                    |e| encode_copy_f32(e, &buf_beside_in, &buf_beside_out, n),
                )
                .unwrap();

            // Phase 2 (CB1 after wait_event): GPU reads B and copies to buf_out.
            encode_copy_f32(&enc, &buf_b, &buf_out, n).unwrap();
            enc.finish().unwrap();
            ticket.finish().unwrap();

            let got_out = buf_out.read_f32().unwrap();
            for i in 0..n {
                let expected = src_a[i] * 2.0 + 1.0;
                assert_eq!(got_out[i], expected, "mismatch at index {i}");
            }

            let got_beside = buf_beside_out.read_f32().unwrap();
            assert_eq!(got_beside, beside_src);
            assert_eq!(runner.signaled_value(), 2);
            assert_eq!(runner.next_event_value(), 3);
        }

        #[test]
        fn host_step_inline_roundtrip_and_multi_step_sequence() {
            let device = open_test_device();
            let runner = HostStepRunner::new(&device).expect("create HostStepRunner");

            let n = 16usize;
            let mut buf_in = device.buffer(n * 4).unwrap();
            buf_in
                .write_u32(&(0..n as u32).collect::<Vec<_>>())
                .unwrap();
            let buf_mid = device.buffer(n * 4).unwrap();
            let buf_staged = device.buffer(n * 4).unwrap();
            let buf_out = device.buffer(n * 4).unwrap();

            let enc = device.encode_plain().unwrap();
            encode_copy_f32(&enc, &buf_in, &buf_mid, n).unwrap();

            let v_mid = HostBufferView::whole(&buf_mid);
            let mut v_staged = HostBufferMutView::whole(&buf_staged);
            let t1 = enc
                .host_step_inline(&runner, move || {
                    let mut tmp = vec![0u32; n];
                    v_mid.read_u32_slice(&mut tmp).map_err(|e| e.to_string())?;
                    for v in &mut tmp {
                        *v = v.wrapping_add(100);
                    }
                    v_staged.write_u32_slice(&tmp).map_err(|e| e.to_string())
                })
                .unwrap();

            let v_staged_ro = HostBufferView::whole(&buf_staged);
            let mut v_staged_rw = HostBufferMutView::whole(&buf_staged);
            let t2 = enc
                .host_step_inline(&runner, move || {
                    for i in 0..n {
                        let v = v_staged_ro.read_u32_at(i).map_err(|e| e.to_string())?;
                        v_staged_rw
                            .write_u32_at(i, v.wrapping_mul(3))
                            .map_err(|e| e.to_string())?;
                    }
                    Ok(())
                })
                .unwrap();

            encode_copy_f32(&enc, &buf_staged, &buf_out, n).unwrap();
            enc.finish().unwrap();
            t1.finish().unwrap();
            t2.finish().unwrap();

            let raw = buf_out.read_bytes();
            for i in 0..n {
                let got = u32::from_le_bytes(raw[i * 4..i * 4 + 4].try_into().unwrap());
                assert_eq!(got, (i as u32 + 100) * 3);
            }
            assert_eq!(runner.signaled_value(), 4);
        }

        #[test]
        fn host_step_early_question_mark_drains_worker_before_returning_err() {
            let device = open_test_device();
            let runner = HostStepRunner::new(&device).expect("create HostStepRunner");

            let n = 16usize;
            let buf_in = device.buffer(n * 4).unwrap();
            let buf_a = device.buffer(n * 4).unwrap();
            let worker_completed = Arc::new(AtomicBool::new(false));
            let flag = Arc::clone(&worker_completed);

            let enc = device.encode_plain().unwrap();
            encode_copy_f32(&enc, &buf_in, &buf_a, n).unwrap();

            let res: Result<((), HostStepTicket), GpuError> = enc.host_step_beside(
                &runner,
                move || {
                    thread::sleep(Duration::from_millis(25));
                    flag.store(true, Ordering::SeqCst);
                    Ok(())
                },
                |_e| Err(GpuError::Encode("simulated beside encode error".into())),
            );

            assert!(res.is_err());
            // RAII HostStepTicket::drop MUST have waited for the worker before returning Err.
            assert!(
                worker_completed.load(Ordering::SeqCst),
                "HostStepTicket::drop must drain in-flight worker on early ? error"
            );
            assert_eq!(runner.signaled_value(), 2);
            drop(enc);
        }

        #[test]
        fn host_step_rejects_awaiting_ticket_before_cb1_commit() {
            let device = open_test_device();
            let runner = HostStepRunner::new(&device).expect("create HostStepRunner");

            let n = 16usize;
            let buf_in = device.buffer(n * 4).unwrap();
            let buf_a = device.buffer(n * 4).unwrap();
            let enc = device.encode_plain().unwrap();
            encode_copy_f32(&enc, &buf_in, &buf_a, n).unwrap();

            let ticket = enc.host_step_inline(&runner, || Ok(())).unwrap();
            // Attempting to await ticket before `enc.finish()` must be rejected.
            let err = ticket
                .finish()
                .expect_err("must reject await before commit");
            assert_eq!(err, HostStepError::AwaitedBeforeCommit);
            enc.finish().unwrap();
        }

        #[test]
        fn host_step_closure_error_and_panic_release_gpu_without_hang() {
            let device = open_test_device();
            let runner = HostStepRunner::new(&device).expect("create HostStepRunner");

            let n = 16usize;
            let buf_in = device.buffer(n * 4).unwrap();
            let buf_a = device.buffer(n * 4).unwrap();
            let buf_out = device.buffer(n * 4).unwrap();

            // 1. Closure returns Err -> GPU wait_event still completes cleanly.
            {
                let enc = device.encode_plain().unwrap();
                encode_copy_f32(&enc, &buf_in, &buf_a, n).unwrap();
                let ticket = enc
                    .host_step_inline(&runner, || Err("simulated io failure".to_owned()))
                    .unwrap();
                encode_copy_f32(&enc, &buf_a, &buf_out, n).unwrap();
                enc.finish().unwrap();
                let err = ticket.finish().expect_err("expected closure error");
                assert_eq!(
                    err,
                    HostStepError::Closure("simulated io failure".to_owned())
                );
                assert_eq!(runner.signaled_value(), 2);
            }

            // 2. Closure panics -> worker catches unwind, releases GPU, stays alive for next step.
            {
                let enc = device.encode_plain().unwrap();
                encode_copy_f32(&enc, &buf_in, &buf_a, n).unwrap();
                let ticket = enc
                    .host_step_inline(&runner, || {
                        panic!("simulated host panic");
                    })
                    .unwrap();
                encode_copy_f32(&enc, &buf_a, &buf_out, n).unwrap();
                enc.finish().unwrap();
                let err = ticket.finish().expect_err("expected panic error");
                assert_eq!(err, HostStepError::Panic("simulated host panic".to_owned()));
                assert_eq!(runner.signaled_value(), 4);
            }

            // 3. Subsequent healthy step succeeds cleanly on the same persistent worker.
            {
                let enc = device.encode_plain().unwrap();
                encode_copy_f32(&enc, &buf_in, &buf_a, n).unwrap();
                let ticket = enc.host_step_inline(&runner, || Ok(())).unwrap();
                encode_copy_f32(&enc, &buf_a, &buf_out, n).unwrap();
                enc.finish().unwrap();
                ticket.finish().unwrap();
                assert_eq!(runner.signaled_value(), 6);
            }
        }

        #[test]
        fn host_step_timeout_releases_gpu_and_advances_monotonic_counter() {
            let device = open_test_device();
            let runner = HostStepRunner::new(&device).expect("create HostStepRunner");
            runner.set_timeout_ms(30);

            // Submit a job whose wait_value is never signaled by the GPU to force a timeout.
            let (wait_v, done_v) = runner.allocate_fence_pair().unwrap();
            assert_eq!((wait_v, done_v), (1, 2));
            let committed = Arc::new(AtomicBool::new(true));
            let ticket = runner
                .submit_job(wait_v, done_v, committed, || Ok(()))
                .unwrap();

            let err = ticket.finish().expect_err("expected timeout error");
            assert!(matches!(
                err,
                HostStepError::Timeout {
                    expected_value: 1,
                    current_value: 0,
                    timeout_ms: 30
                }
            ));
            // RAII SignalOnExitGuard MUST advance event to done_v so any waiting GPU unblocks.
            assert_eq!(runner.signaled_value(), 2);
            assert_eq!(runner.next_event_value(), 3);
        }
    }
}
