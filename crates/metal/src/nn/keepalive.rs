//! macOS GPU residency keep-alive heartbeat for long-lived serving processes.
//!
//! After roughly one second with no committed Metal command buffer, macOS AGX
//! unwires a process's GPU allocations even when attached to an
//! `MTLResidencySet`. The next real command buffer then stalls for 300–1,100 ms
//! re-wiring pages before `GPUStartTime`.
//!
//! When explicitly started (e.g. by `genie serve` unless `--no-gpu-keepalive`
//! is passed), a low-overhead background thread issues a 1-thread
//! `gpu_keepalive_touch` dispatch every 250 ms with `use_resource(..., Read)` on
//! every live tracked large buffer (`>= 1 MiB`), and skips whenever:
//!
//! 1. Active inference is in flight (`in_flight > 0`),
//! 2. A real command buffer was committed within the last 250 ms,
//! 3. macOS reports Warn or Critical VM memory pressure
//!    (`kern.memorystatus_vm_pressure_level > 1`), or
//! 4. No tracked large buffers are currently live.
//!
//! Tracked buffers are held via `Weak<TrackedBuffer>` so freed buffers are never
//! pinned alive by the keep-alive registry.

use std::collections::HashSet;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, Weak};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use mtl::prelude::{ProtocolObject, Retained};
use mtl::{
    MTLAllocation, MTLBuffer, MTLCommandBuffer, MTLCommandBufferExt, MTLCommandBufferStatus,
    MTLCommandEncoder, MTLCommandQueue, MTLComputeCommandEncoder, MTLComputePipelineState,
    MTLDevice, MTLDeviceExt, MTLLibrary, MTLLibraryExt, MTLResidencySet, MTLResource,
    MTLResourceOptions, MTLResourceUsage, MTLSize,
};

use super::GpuError;
use crate::runtime::{new_residency_set_handle, supports_residency_sets, ResidencySetHandle};

/// The minimal 1-thread Metal kernel dispatched by the residency keep-alive.
pub const KEEPALIVE_KERNEL: &str = "gpu_keepalive_touch";

/// Label attached to keep-alive heartbeat command buffers.
pub const KEEPALIVE_COMMAND_BUFFER_LABEL: &str = "genie.keepalive";

/// Minimum allocation size (`1 MiB`) tracked by the residency keep-alive.
///
/// Covers weight shards, KV pools, drafter weights, vision weights, and large
/// scratch allocations while skipping tiny transient metadata buffers.
pub const KEEPALIVE_MIN_BUFFER_BYTES: usize = 1024 * 1024;

/// Heartbeat period and minimum idle gap after a real command buffer commit.
pub const KEEPALIVE_INTERVAL: Duration = Duration::from_millis(250);

/// Refresh cadence for the opt-in unattached `MTLResidencySet` heartbeat.
pub const DEFAULT_RESIDENCY_HEARTBEAT_INTERVAL: Duration = Duration::from_secs(10);

/// Strong handle kept inside [`super::Buffer`] for allocations `>= 1 MiB`.
///
/// The keep-alive registry stores only `Weak<TrackedBuffer>`. Dropping the last
/// [`super::Buffer`] (and all its views) immediately releases this handle and
/// its `MTLBuffer`, allowing the registry to prune the dead weak reference.
/// When an opt-in unattached `MTLResidencySet` is active, dropping the last
/// handle also removes the allocation from the residency set so freed buffers
/// are never retained alive.
pub(super) struct TrackedBuffer {
    buffer: Retained<ProtocolObject<dyn MTLBuffer>>,
    residency_slot: Arc<UnattachedResidencySlot>,
    exclude_from_residency: AtomicBool,
}

impl Drop for TrackedBuffer {
    fn drop(&mut self) {
        if self.residency_slot.is_active() {
            self.residency_slot.remove_buffer(&self.buffer);
        }
    }
}

/// Shared lock-free + synchronized state between [`super::Device`] and the
/// background keep-alive heartbeat thread.
pub(super) struct KeepAliveShared {
    origin: Instant,
    /// Monotonic nanoseconds since `origin` of the last real command buffer
    /// commit (`0` means no real commit has happened yet).
    last_real_commit_ns: AtomicU64,
    /// Number of active inference scopes currently in flight.
    in_flight: AtomicUsize,
    /// Number of completed keep-alive heartbeats (observable in tests).
    ticks: AtomicU64,
    /// Weak references to live tracked large buffers (`>= 1 MiB`).
    buffers: Mutex<Vec<Weak<TrackedBuffer>>>,
    /// Optional opt-in unattached `MTLResidencySet` slot (always inactive for
    /// non-opted-in models, costing only one relaxed atomic check).
    residency_slot: Arc<UnattachedResidencySlot>,
    /// Stop flag paired with `wake` for instant thread teardown on `Drop`.
    stop: Mutex<bool>,
    wake: Condvar,
}

impl KeepAliveShared {
    fn new() -> Self {
        Self {
            origin: Instant::now(),
            last_real_commit_ns: AtomicU64::new(0),
            in_flight: AtomicUsize::new(0),
            ticks: AtomicU64::new(0),
            buffers: Mutex::new(Vec::new()),
            residency_slot: Arc::new(UnattachedResidencySlot::new()),
            stop: Mutex::new(false),
            wake: Condvar::new(),
        }
    }

    fn now_nanos(&self) -> u64 {
        let elapsed = self.origin.elapsed().as_nanos().min(u64::MAX as u128) as u64;
        elapsed.max(1)
    }

    /// Record a real (non-keepalive) command buffer commit on the hot path.
    pub(super) fn touch_real_commit(&self) {
        self.last_real_commit_ns
            .store(self.now_nanos(), Ordering::Relaxed);
    }

    /// Elapsed duration since the most recent real commit, or `None` if no real
    /// commit has been recorded yet.
    fn elapsed_since_real_commit(&self) -> Option<Duration> {
        let last = self.last_real_commit_ns.load(Ordering::Relaxed);
        if last == 0 {
            return None;
        }
        let now = self.now_nanos();
        Some(Duration::from_nanos(now.saturating_sub(last)))
    }

    /// Mark the start of an active inference scope.
    pub(super) fn begin_active_work(&self) {
        self.in_flight.fetch_add(1, Ordering::AcqRel);
    }

    /// Mark the end of an active inference scope.
    pub(super) fn end_active_work(&self) {
        let _ = self
            .in_flight
            .try_update(Ordering::AcqRel, Ordering::Acquire, |count| {
                Some(count.saturating_sub(1))
            });
    }

    /// Register a newly allocated buffer if it meets [`KEEPALIVE_MIN_BUFFER_BYTES`].
    pub(super) fn register_buffer(
        &self,
        buffer: &Retained<ProtocolObject<dyn MTLBuffer>>,
        bytes: usize,
    ) -> Option<Arc<TrackedBuffer>> {
        self.register_buffer_with_residency(buffer, bytes, true)
    }

    /// Register a newly allocated buffer with explicit residency-set participation.
    /// Demand-paged virtual arenas pass `include_in_residency = false` so they are
    /// never eagerly added to an already-active `MTLResidencySet`.
    pub(super) fn register_buffer_with_residency(
        &self,
        buffer: &Retained<ProtocolObject<dyn MTLBuffer>>,
        bytes: usize,
        include_in_residency: bool,
    ) -> Option<Arc<TrackedBuffer>> {
        if bytes < KEEPALIVE_MIN_BUFFER_BYTES {
            return None;
        }
        let tracked = Arc::new(TrackedBuffer {
            buffer: buffer.clone(),
            residency_slot: Arc::clone(&self.residency_slot),
            exclude_from_residency: AtomicBool::new(!include_in_residency),
        });
        {
            let mut guard = self
                .buffers
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            guard.retain(|weak| weak.strong_count() > 0);
            guard.push(Arc::downgrade(&tracked));
        }
        if include_in_residency && self.residency_slot.is_active() {
            self.residency_slot.add_buffers(&[&**buffer]);
        }
        Some(tracked)
    }

    /// Upgrade all currently live tracked buffers and prune dead weak entries.
    fn snapshot_live_buffers(&self) -> Vec<Arc<TrackedBuffer>> {
        let mut guard = self
            .buffers
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let mut live = Vec::with_capacity(guard.len());
        guard.retain(|weak| match weak.upgrade() {
            Some(strong) => {
                live.push(strong);
                true
            }
            None => false,
        });
        live
    }

    #[cfg(test)]
    pub(super) fn prune_and_count_tracked(&self) -> usize {
        let mut guard = self
            .buffers
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        guard.retain(|weak| weak.strong_count() > 0);
        guard.len()
    }

    #[cfg(test)]
    pub(super) fn tick_count(&self) -> u64 {
        self.ticks.load(Ordering::Relaxed)
    }
}

/// RAII guard marking active inference work on a [`super::Device`].
///
/// While any `ActiveWorkGuard` is held, the keep-alive heartbeat thread skips
/// every tick so active prefill/decode never sees interference.
pub struct ActiveWorkGuard {
    shared: Arc<KeepAliveShared>,
}

impl ActiveWorkGuard {
    pub(super) fn new(shared: Arc<KeepAliveShared>) -> Self {
        shared.begin_active_work();
        Self { shared }
    }
}

impl Drop for ActiveWorkGuard {
    fn drop(&mut self) {
        self.shared.end_active_work();
    }
}

/// Pure decision rule for whether a keep-alive heartbeat tick should run.
///
/// Skips whenever:
/// - `in_flight > 0` (active inference in progress),
/// - `elapsed_since_real_commit < interval` (device already kept warm by real work),
/// - `vm_pressure_level > 1` (macOS Warn = 2 or Critical = 4; yield wired RAM), or
/// - `tracked_buffers == 0` (nothing large to keep wired).
pub(crate) fn should_tick(
    in_flight: usize,
    elapsed_since_real_commit: Option<Duration>,
    vm_pressure_level: Option<u32>,
    tracked_buffers: usize,
    interval: Duration,
) -> bool {
    if in_flight > 0 {
        return false;
    }
    if let Some(elapsed) = elapsed_since_real_commit {
        if elapsed < interval {
            return false;
        }
    }
    if vm_pressure_level.is_some_and(|level| level > 1) {
        return false;
    }
    tracked_buffers > 0
}

/// Pure decision rule for whether the opt-in unattached `MTLResidencySet`
/// heartbeat should refresh residency (`requestResidency`) on this tick.
///
/// Yields residency when macOS reports Warn (`2`) or Critical (`4`) VM pressure
/// or when no allocations are currently committed to the set.
pub(crate) fn should_refresh_residency(
    vm_pressure_level: Option<u32>,
    allocation_count: usize,
) -> bool {
    if vm_pressure_level.is_some_and(|level| level > 1) {
        return false;
    }
    allocation_count > 0
}

struct ResidencySetTracker {
    tracked_ptrs: HashSet<usize>,
    resident: bool,
    stop: bool,
}

struct UnattachedResidencyState {
    set: Retained<ProtocolObject<dyn MTLResidencySet>>,
    tracker: Mutex<ResidencySetTracker>,
    wake: Condvar,
    ticks: AtomicU64,
}

impl UnattachedResidencyState {
    fn new(set: Retained<ProtocolObject<dyn MTLResidencySet>>) -> Self {
        Self {
            set,
            tracker: Mutex::new(ResidencySetTracker {
                tracked_ptrs: HashSet::new(),
                resident: false,
                stop: false,
            }),
            wake: Condvar::new(),
            ticks: AtomicU64::new(0),
        }
    }

    fn buffer_key(buffer: &ProtocolObject<dyn MTLBuffer>) -> usize {
        (buffer as *const ProtocolObject<dyn MTLBuffer>).cast::<()>() as usize
    }

    fn add_buffers(&self, buffers: &[&ProtocolObject<dyn MTLBuffer>]) -> usize {
        if buffers.is_empty() {
            return 0;
        }
        let mut guard = self
            .tracker
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        if guard.stop {
            return 0;
        }
        let mut added = 0usize;
        for &buf in buffers {
            let key = Self::buffer_key(buf);
            if guard.tracked_ptrs.insert(key) {
                let alloc: &ProtocolObject<dyn MTLAllocation> = ProtocolObject::from_ref(buf);
                self.set.add_allocation(alloc);
                added += 1;
            }
        }
        if added > 0 {
            self.set.commit();
            let count = guard.tracked_ptrs.len();
            if !guard.resident && should_refresh_residency(crate::os::vm_pressure_level(), count) {
                self.set.request_residency();
                guard.resident = true;
            }
        }
        added
    }

    fn remove_buffer(&self, buffer: &ProtocolObject<dyn MTLBuffer>) {
        let mut guard = self
            .tracker
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let key = Self::buffer_key(buffer);
        if guard.tracked_ptrs.remove(&key) {
            let alloc: &ProtocolObject<dyn MTLAllocation> = ProtocolObject::from_ref(buffer);
            self.set.remove_allocation(alloc);
            self.set.commit();
            if guard.tracked_ptrs.is_empty() && guard.resident {
                self.set.end_residency();
                guard.resident = false;
            }
        }
    }

    fn refresh_tick(&self) {
        let pressure = crate::os::vm_pressure_level();
        let mut guard = self
            .tracker
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        if guard.stop {
            return;
        }
        let count = guard.tracked_ptrs.len();
        if !should_refresh_residency(pressure, count) {
            if guard.resident {
                self.set.end_residency();
                guard.resident = false;
            }
            return;
        }
        self.set.request_residency();
        guard.resident = true;
        self.ticks.fetch_add(1, Ordering::Relaxed);
    }

    fn allocation_count(&self) -> usize {
        let _guard = self
            .tracker
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        self.set.allocation_count()
    }

    fn allocated_size(&self) -> u64 {
        let _guard = self
            .tracker
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        self.set.allocated_size()
    }

    #[cfg(test)]
    fn tick_count(&self) -> u64 {
        self.ticks.load(Ordering::Relaxed)
    }

    fn signal_stop(&self) {
        let mut guard = self
            .tracker
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        guard.stop = true;
        self.wake.notify_all();
    }

    fn release_all_on_drop(&self) {
        let mut guard = self
            .tracker
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        if guard.resident {
            self.set.end_residency();
            guard.resident = false;
        }
        if !guard.tracked_ptrs.is_empty() {
            self.set.remove_all_allocations();
            self.set.commit();
            guard.tracked_ptrs.clear();
        }
    }
}

/// Lock-free gate + optional active unattached `MTLResidencySet` handle.
///
/// Remains completely dormant (`active == false`, `inner == None`) for all
/// models that do not explicitly opt in via
/// [`super::Device::start_unattached_residency_heartbeat`].
struct UnattachedResidencySlot {
    active: AtomicBool,
    inner: Mutex<Option<Arc<UnattachedResidencyState>>>,
}

impl UnattachedResidencySlot {
    fn new() -> Self {
        Self {
            active: AtomicBool::new(false),
            inner: Mutex::new(None),
        }
    }

    #[inline]
    fn is_active(&self) -> bool {
        self.active.load(Ordering::Acquire)
    }

    fn get(&self) -> Option<Arc<UnattachedResidencyState>> {
        if !self.is_active() {
            return None;
        }
        self.inner
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .clone()
    }

    fn install(&self, state: Arc<UnattachedResidencyState>) {
        let mut guard = self
            .inner
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        *guard = Some(state);
        self.active.store(true, Ordering::Release);
    }

    fn clear(&self) -> Option<Arc<UnattachedResidencyState>> {
        self.active.store(false, Ordering::Release);
        self.inner
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .take()
    }

    fn add_buffers(&self, buffers: &[&ProtocolObject<dyn MTLBuffer>]) -> usize {
        let Some(state) = self.get() else {
            return 0;
        };
        state.add_buffers(buffers)
    }

    fn remove_buffer(&self, buffer: &ProtocolObject<dyn MTLBuffer>) {
        let Some(state) = self.get() else {
            return;
        };
        state.remove_buffer(buffer);
    }
}

struct UnattachedResidencyController {
    state: Arc<UnattachedResidencyState>,
    thread: Option<JoinHandle<()>>,
}

impl UnattachedResidencyController {
    fn shutdown(&mut self) {
        self.state.signal_stop();
        if let Some(handle) = self.thread.take() {
            let _ = handle.join();
        }
        self.state.release_all_on_drop();
    }
}

impl Drop for UnattachedResidencyController {
    fn drop(&mut self) {
        self.shutdown();
    }
}

fn residency_heartbeat_loop(state: Arc<UnattachedResidencyState>, interval: Duration) {
    let mut guard = state
        .tracker
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    while !guard.stop {
        let (next_guard, _) = state
            .wake
            .wait_timeout(guard, interval)
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        guard = next_guard;
        if guard.stop {
            break;
        }
        drop(guard);
        state.refresh_tick();
        guard = state
            .tracker
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
    }
}

/// Per-device keep-alive state and optional background heartbeat threads.
pub(super) struct KeepAliveController {
    shared: Arc<KeepAliveShared>,
    thread: Mutex<Option<JoinHandle<()>>>,
    unattached_residency: Mutex<Option<UnattachedResidencyController>>,
}

impl KeepAliveController {
    pub(super) fn new() -> Self {
        Self {
            shared: Arc::new(KeepAliveShared::new()),
            thread: Mutex::new(None),
            unattached_residency: Mutex::new(None),
        }
    }

    pub(super) fn shared(&self) -> &Arc<KeepAliveShared> {
        &self.shared
    }

    fn start_unattached_residency_with_interval(
        &self,
        metal: &ProtocolObject<dyn MTLDevice>,
        interval: Duration,
    ) -> Result<bool, GpuError> {
        let mut slot = self
            .unattached_residency
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        if slot.is_some() {
            return Ok(true);
        }
        let set = match new_residency_set_handle(metal)
            .map_err(|err| GpuError::Encode(format!("failed to create MTLResidencySet: {err}")))?
        {
            ResidencySetHandle::Active(set) => set,
            ResidencySetHandle::NoOp => return Ok(false),
        };

        let state = Arc::new(UnattachedResidencyState::new(set));
        // Snapshot and commit all currently live large tracked buffers (`>= 1 MiB`)
        // that are not demand-paged virtual arenas so uploaded weights stay resident.
        let live = self.shared.snapshot_live_buffers();
        if !live.is_empty() {
            let refs: Vec<&ProtocolObject<dyn MTLBuffer>> = live
                .iter()
                .filter(|entry| !entry.exclude_from_residency.load(Ordering::Acquire))
                .map(|entry| &*entry.buffer)
                .collect();
            state.add_buffers(&refs);
        }

        let thread_state = Arc::clone(&state);
        let handle = thread::Builder::new()
            .name("genie-residency-heartbeat".to_string())
            .spawn(move || residency_heartbeat_loop(thread_state, interval))
            .map_err(|error| {
                state.release_all_on_drop();
                GpuError::Encode(format!(
                    "cannot spawn residency set heartbeat thread: {error}"
                ))
            })?;

        self.shared.residency_slot.install(Arc::clone(&state));
        *slot = Some(UnattachedResidencyController {
            state,
            thread: Some(handle),
        });
        Ok(true)
    }

    /// Start the background keep-alive thread if not already running.
    pub(super) fn start(
        &self,
        metal: &ProtocolObject<dyn MTLDevice>,
        queue: &Retained<ProtocolObject<dyn MTLCommandQueue>>,
        library: &ProtocolObject<dyn MTLLibrary>,
    ) -> Result<(), GpuError> {
        self.start_with_interval(metal, queue, library, KEEPALIVE_INTERVAL)
    }

    fn start_with_interval(
        &self,
        metal: &ProtocolObject<dyn MTLDevice>,
        queue: &Retained<ProtocolObject<dyn MTLCommandQueue>>,
        library: &ProtocolObject<dyn MTLLibrary>,
        interval: Duration,
    ) -> Result<(), GpuError> {
        let mut thread_slot = self
            .thread
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        if thread_slot.is_some() {
            return Ok(());
        }

        let function = library
            .new_function_with_name(KEEPALIVE_KERNEL)
            .ok_or_else(|| GpuError::MissingKernel(KEEPALIVE_KERNEL.to_string()))?;
        let pipeline = metal
            .new_compute_pipeline_state_with_function(&function)
            .map_err(|source| GpuError::Pipeline {
                kernel: KEEPALIVE_KERNEL.to_string(),
                source,
            })?;
        let counter_bytes = std::mem::size_of::<u32>();
        let counter = metal
            .new_buffer(counter_bytes, MTLResourceOptions::STORAGE_MODE_SHARED)
            .ok_or(GpuError::AllocationFailed {
                bytes: counter_bytes,
            })?;

        {
            let mut stop = self
                .shared
                .stop
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            *stop = false;
        }

        let shared = Arc::clone(&self.shared);
        let queue = queue.clone();
        let handle = thread::Builder::new()
            .name("genie-gpu-keepalive".to_string())
            .spawn(move || heartbeat_loop(shared, queue, pipeline, counter, interval))
            .map_err(|error| {
                GpuError::Encode(format!("cannot spawn gpu keep-alive thread: {error}"))
            })?;

        *thread_slot = Some(handle);
        Ok(())
    }
}

impl Drop for KeepAliveController {
    fn drop(&mut self) {
        let _ = self.shared.residency_slot.clear();
        if let Some(mut residency) = self
            .unattached_residency
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .take()
        {
            residency.shutdown();
        }
        {
            let mut stop = self
                .shared
                .stop
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            *stop = true;
            self.shared.wake.notify_all();
        }
        let handle = self
            .thread
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .take();
        if let Some(handle) = handle {
            let _ = handle.join();
        }
    }
}

impl super::Device {
    /// Whether this macOS host and Metal device support `MTLResidencySet`
    /// (macOS 15.0+ / Metal 3.2+).
    pub fn supports_residency_sets(&self) -> bool {
        supports_residency_sets(&self.metal)
    }

    /// Start an opt-in unattached `MTLResidencySet` 10-second heartbeat for
    /// this device without attaching the set to the command queue or changing
    /// default [`KeepAliveController`] behavior for other models.
    ///
    /// Returns `Ok(true)` when the unattached residency set is active and
    /// `Ok(false)` on older macOS hosts where `MTLResidencySet` is unavailable.
    /// Idempotent when called more than once.
    pub fn start_unattached_residency_heartbeat(&self) -> Result<bool, GpuError> {
        self.keepalive.start_unattached_residency_with_interval(
            &self.metal,
            DEFAULT_RESIDENCY_HEARTBEAT_INTERVAL,
        )
    }

    /// Whether the opt-in unattached `MTLResidencySet` heartbeat is active.
    pub fn is_unattached_residency_active(&self) -> bool {
        self.keepalive.shared().residency_slot.is_active()
    }

    /// Exclude a demand-paged virtual arena buffer from the unattached
    /// `MTLResidencySet` so untouched anonymous pages are never eagerly wired.
    pub(crate) fn exclude_residency_buffer(&self, buffer: &super::Buffer) {
        if let Some(tracked) = &buffer._keepalive {
            tracked
                .exclude_from_residency
                .store(true, Ordering::Release);
        }
        if self.keepalive.shared().residency_slot.is_active() {
            self.keepalive
                .shared()
                .residency_slot
                .remove_buffer(&buffer.inner);
        }
    }

    /// Re-include a demand-paged virtual arena buffer (for example, an
    /// Identity-Slot `MoeLayerSlotPool` promoted to `FullResident`) in the
    /// keep-alive heartbeat and, when active, the unattached `MTLResidencySet`
    /// (respecting VM pressure backoff).
    pub fn include_residency_buffer(&self, buffer: &super::Buffer) {
        if let Some(tracked) = &buffer._keepalive {
            tracked
                .exclude_from_residency
                .store(false, Ordering::Release);
            if self.keepalive.shared().residency_slot.is_active() {
                self.keepalive
                    .shared()
                    .residency_slot
                    .add_buffers(&[&*tracked.buffer]);
            }
        }
    }

    /// Number of allocations currently committed to the opt-in unattached
    /// `MTLResidencySet` (`0` when inactive).
    pub fn unattached_residency_allocation_count(&self) -> usize {
        self.keepalive
            .shared()
            .residency_slot
            .get()
            .map_or(0, |state| state.allocation_count())
    }

    /// Total committed footprint reported by the opt-in unattached
    /// `MTLResidencySet` (`0` when inactive).
    pub fn unattached_residency_allocated_bytes(&self) -> u64 {
        self.keepalive
            .shared()
            .residency_slot
            .get()
            .map_or(0, |state| state.allocated_size())
    }

    #[cfg(test)]
    pub(crate) fn start_unattached_residency_heartbeat_with_interval(
        &self,
        interval: Duration,
    ) -> Result<bool, GpuError> {
        self.keepalive
            .start_unattached_residency_with_interval(&self.metal, interval)
    }

    #[cfg(test)]
    pub(crate) fn unattached_residency_tick_count(&self) -> u64 {
        self.keepalive
            .shared()
            .residency_slot
            .get()
            .map_or(0, |state| state.tick_count())
    }
}

fn heartbeat_loop(
    shared: Arc<KeepAliveShared>,
    queue: Retained<ProtocolObject<dyn MTLCommandQueue>>,
    pipeline: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    counter: Retained<ProtocolObject<dyn MTLBuffer>>,
    interval: Duration,
) {
    let mut stop = shared
        .stop
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    while !*stop {
        let (guard, _) = shared
            .wake
            .wait_timeout(stop, interval)
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        stop = guard;
        if *stop {
            break;
        }
        drop(stop);
        run_tick(&shared, &queue, &pipeline, &counter, interval);
        stop = shared
            .stop
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
    }
}

fn run_tick(
    shared: &KeepAliveShared,
    queue: &ProtocolObject<dyn MTLCommandQueue>,
    pipeline: &ProtocolObject<dyn MTLComputePipelineState>,
    counter: &ProtocolObject<dyn MTLBuffer>,
    interval: Duration,
) {
    // Fast lock-free pre-check before touching the buffer registry.
    let in_flight = shared.in_flight.load(Ordering::Acquire);
    let elapsed = shared.elapsed_since_real_commit();
    let pressure = crate::os::vm_pressure_level();
    if !should_tick(in_flight, elapsed, pressure, 1, interval) {
        return;
    }

    // Briefly lock registry, upgrade live weak refs & prune dead ones, then
    // filter out demand-paged buffers excluded from residency before any Metal
    // encoding or GPU wait.
    let live: Vec<Arc<TrackedBuffer>> = shared
        .snapshot_live_buffers()
        .into_iter()
        .filter(|entry| !entry.exclude_from_residency.load(Ordering::Acquire))
        .collect();
    if live.is_empty() {
        return;
    }

    // Re-check active work after snapshot to avoid encoding into a newly
    // started inference step.
    if shared.in_flight.load(Ordering::Acquire) > 0 {
        return;
    }

    let Some(command) = queue.command_buffer() else {
        return;
    };
    command.set_label(Some(KEEPALIVE_COMMAND_BUFFER_LABEL));
    let Some(encoder) = command.compute_command_encoder() else {
        return;
    };
    encoder.set_compute_pipeline_state(pipeline);
    encoder.set_buffer(Some(counter), 0, 0);
    for entry in &live {
        let resource: &ProtocolObject<dyn MTLResource> = ProtocolObject::from_ref(&*entry.buffer);
        encoder.use_resource(resource, MTLResourceUsage::Read);
    }
    let one = MTLSize {
        width: 1,
        height: 1,
        depth: 1,
    };
    encoder.dispatch_threadgroups(one, one);
    encoder.end_encoding();
    // Deliberately do NOT call `shared.touch_real_commit()` here.
    command.commit();
    command.wait_until_completed();
    if command.status() == MTLCommandBufferStatus::Completed {
        shared.ticks.fetch_add(1, Ordering::Relaxed);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::nn::Device;

    #[test]
    fn should_tick_skips_when_active_recent_pressured_or_empty_and_ticks_when_idle() {
        let interval = KEEPALIVE_INTERVAL;

        // Active inference in flight -> always skip.
        assert!(!should_tick(
            1,
            Some(Duration::from_secs(5)),
            Some(1),
            10,
            interval
        ));
        assert!(!should_tick(2, None, Some(1), 10, interval));

        // Recent real commit (< 250 ms) -> skip.
        assert!(!should_tick(
            0,
            Some(Duration::from_millis(0)),
            Some(1),
            10,
            interval
        ));
        assert!(!should_tick(
            0,
            Some(Duration::from_millis(249)),
            Some(1),
            10,
            interval
        ));

        // macOS VM memory pressure WARN (2) or CRITICAL (4) -> skip.
        assert!(!should_tick(
            0,
            Some(Duration::from_secs(5)),
            Some(2),
            10,
            interval
        ));
        assert!(!should_tick(
            0,
            Some(Duration::from_secs(5)),
            Some(4),
            10,
            interval
        ));

        // No tracked large buffers -> skip.
        assert!(!should_tick(
            0,
            Some(Duration::from_secs(5)),
            Some(1),
            0,
            interval
        ));

        // Idle + elapsed >= 250 ms (or no real commit yet) + normal/unknown
        // pressure + live tracked buffers -> tick.
        assert!(should_tick(
            0,
            Some(Duration::from_millis(250)),
            Some(1),
            1,
            interval
        ));
        assert!(should_tick(
            0,
            Some(Duration::from_secs(2)),
            None,
            4,
            interval
        ));
        assert!(should_tick(0, None, Some(1), 1, interval));
    }

    #[cfg(feature = "device-tests")]
    #[test]
    fn buffer_registration_tracks_large_buffers_and_prunes_on_drop() {
        let device = Device::open(&[]).expect("Metal device");
        assert_eq!(device.keepalive_tracked_count(), 0);

        // Buffers smaller than 1 MiB are not registered.
        let small = device
            .buffer(KEEPALIVE_MIN_BUFFER_BYTES - 1)
            .expect("small buffer");
        assert_eq!(device.keepalive_tracked_count(), 0);
        drop(small);

        // Buffers >= 1 MiB are registered and stay tracked while views exist.
        let large_a = device
            .buffer(KEEPALIVE_MIN_BUFFER_BYTES)
            .expect("1 MiB buffer");
        let large_b = device
            .buffer(KEEPALIVE_MIN_BUFFER_BYTES * 2)
            .expect("2 MiB buffer");
        assert_eq!(device.keepalive_tracked_count(), 2);

        let view_a = large_a.byte_slice(0, 4096).expect("view of large_a");
        drop(large_a);
        assert_eq!(
            device.keepalive_tracked_count(),
            2,
            "live view must keep tracked entry alive"
        );

        drop(view_a);
        assert_eq!(
            device.keepalive_tracked_count(),
            1,
            "dropping last handle to large_a must prune its weak entry"
        );

        drop(large_b);
        assert_eq!(
            device.keepalive_tracked_count(),
            0,
            "dropping all large buffers must leave zero tracked entries"
        );
    }

    #[test]
    fn allocation_failed_error_is_distinct_from_no_device() {
        let alloc = GpuError::AllocationFailed { bytes: 64 << 20 };
        let msg = alloc.to_string();
        assert!(msg.contains("67108864"));
        assert!(msg.contains("insufficient GPU/UMA memory"));
        assert_ne!(msg, GpuError::NoDevice.to_string());
    }

    #[cfg(feature = "device-tests")]
    #[test]
    fn keepalive_thread_starts_ticks_and_drops_cleanly() {
        let device = Device::open(&[]).expect("Metal device");
        let _resident = device
            .buffer(KEEPALIVE_MIN_BUFFER_BYTES)
            .expect("1 MiB resident buffer");

        // Starting twice is idempotent.
        device
            .start_gpu_keepalive()
            .expect("start gpu keepalive first time");
        device
            .start_gpu_keepalive()
            .expect("start gpu keepalive second time");

        // Wait up to 1.5 s for at least one heartbeat tick (normal VM pressure
        // on dev machine; if machine is under Warn/Critical pressure, skip
        // asserting tick count while still verifying clean drop).
        let deadline = Instant::now() + Duration::from_millis(1500);
        while device.keepalive_tick_count() == 0 && Instant::now() < deadline {
            thread::sleep(Duration::from_millis(25));
        }
        if crate::os::vm_pressure_level().is_none_or(|level| level <= 1) {
            assert!(
                device.keepalive_tick_count() >= 1,
                "expected at least one keep-alive tick while idle"
            );
        }

        // Active work guard must prevent ticks while held.
        {
            let _guard = device.active_work_guard();
            let before = device.keepalive_tick_count();
            thread::sleep(Duration::from_millis(400));
            assert_eq!(
                device.keepalive_tick_count(),
                before,
                "heartbeat must not tick while ActiveWorkGuard is held"
            );
        }

        // Dropping device must stop and join the background thread promptly.
        let drop_start = Instant::now();
        drop(device);
        assert!(
            drop_start.elapsed() < Duration::from_secs(1),
            "keep-alive thread must wake and join promptly on Device::drop"
        );
    }

    #[test]
    fn should_refresh_residency_gates_pressure_and_empty_sets() {
        assert!(!should_refresh_residency(Some(1), 0));
        assert!(!should_refresh_residency(None, 0));
        assert!(!should_refresh_residency(Some(2), 4));
        assert!(!should_refresh_residency(Some(4), 16));
        assert!(should_refresh_residency(Some(1), 1));
        assert!(should_refresh_residency(None, 8));
        assert_eq!(
            DEFAULT_RESIDENCY_HEARTBEAT_INTERVAL,
            Duration::from_secs(10)
        );
    }

    #[cfg(feature = "device-tests")]
    #[test]
    fn unattached_residency_set_lifecycle_commit_heartbeat_prune_and_drop() {
        let device = Device::open(&[]).expect("Metal device");
        assert!(
            !device.is_unattached_residency_active(),
            "unattached residency set must remain opt-in and dormant by default"
        );
        assert_eq!(device.unattached_residency_allocation_count(), 0);

        // Pre-existing >= 1 MiB buffer (e.g. model weights loaded before opt-in).
        let weight_buf = device
            .buffer(KEEPALIVE_MIN_BUFFER_BYTES * 2)
            .expect("2 MiB weight buffer");
        // Small (< 1 MiB) buffer committed explicitly later.
        let small_meta = device.buffer(64 * 1024).expect("64 KiB buffer");

        let started = device
            .start_unattached_residency_heartbeat_with_interval(Duration::from_millis(50))
            .expect("start unattached residency heartbeat");
        if !device.supports_residency_sets() {
            assert!(!started);
            assert!(!device.is_unattached_residency_active());
            return;
        }
        assert!(started);
        assert!(device.is_unattached_residency_active());

        // Starting twice must be idempotent.
        assert!(device
            .start_unattached_residency_heartbeat_with_interval(Duration::from_millis(50))
            .expect("idempotent second start"));

        // Pre-existing large buffer must be committed immediately on start.
        assert_eq!(device.unattached_residency_allocation_count(), 1);
        assert!(
            device.unattached_residency_allocated_bytes()
                >= (KEEPALIVE_MIN_BUFFER_BYTES * 2) as u64
        );

        // Newly allocated >= 1 MiB buffer must join automatically while active;
        // small (< 1 MiB) buffers stay untracked and never leak into the set.
        let kv_buf = device
            .buffer(KEEPALIVE_MIN_BUFFER_BYTES)
            .expect("1 MiB KV buffer");
        assert_eq!(device.unattached_residency_allocation_count(), 2);

        // Wait up to 1.5 s for at least one heartbeat tick under normal VM pressure.
        let deadline = Instant::now() + Duration::from_millis(1500);
        while device.unattached_residency_tick_count() == 0 && Instant::now() < deadline {
            thread::sleep(Duration::from_millis(20));
        }
        if crate::os::vm_pressure_level().is_none_or(|level| level <= 1) {
            assert!(
                device.unattached_residency_tick_count() >= 1,
                "expected at least one unattached residency heartbeat tick"
            );
        }

        // Dropping a tracked large buffer must remove it from the residency set
        // so freed allocations are never pinned alive.
        let kv_view = kv_buf.byte_slice(0, 4096).expect("view of kv_buf");
        drop(kv_buf);
        assert_eq!(
            device.unattached_residency_allocation_count(),
            2,
            "live view must keep allocation in residency set"
        );
        drop(kv_view);
        assert_eq!(
            device.unattached_residency_allocation_count(),
            1,
            "dropping last handle must remove allocation from residency set"
        );

        drop(weight_buf);
        assert_eq!(device.unattached_residency_allocation_count(), 0);
        drop(small_meta);

        // Dropping device must stop and join the residency heartbeat thread promptly.
        let drop_start = Instant::now();
        drop(device);
        assert!(
            drop_start.elapsed() < Duration::from_secs(1),
            "unattached residency heartbeat thread must stop promptly on Device::drop"
        );
    }

    #[cfg(all(feature = "device-tests", target_os = "macos"))]
    #[test]
    fn demand_paged_excluded_buffer_stays_unwired_across_keepalive_and_promotes_on_include() {
        const DEMAND_PAGED_BYTES: usize = 64 * 1024 * 1024;
        const MAX_FOOTPRINT_DELTA_BYTES: u64 = 4 * 1024 * 1024;

        let device = Device::open(&[]).expect("Metal device");
        device
            .start_gpu_keepalive()
            .expect("start gpu keepalive heartbeat");
        let residency_started = device
            .start_unattached_residency_heartbeat_with_interval(Duration::from_millis(50))
            .expect("start unattached residency heartbeat");

        // Warm up the command queue (and `MTL_DEBUG_LAYER=1` one-time validation
        // tables) with a small 1 MiB resident canary before sampling baseline
        // `phys_footprint`, so driver init does not pollute the 64 MiB delta.
        let canary = device
            .buffer(KEEPALIVE_MIN_BUFFER_BYTES)
            .expect("1 MiB resident canary");
        let warm_deadline = Instant::now() + Duration::from_millis(1500);
        while Instant::now() < warm_deadline {
            let ka_warm = device.keepalive_tick_count() >= 1;
            let rs_warm = !residency_started || device.unattached_residency_tick_count() >= 1;
            if ka_warm && rs_warm {
                break;
            }
            thread::sleep(Duration::from_millis(25));
        }
        drop(canary);
        assert_eq!(device.unattached_residency_allocation_count(), 0);

        let footprint_before = crate::os::process_phys_footprint_bytes();

        // Allocate the 64 MiB demand-paged anonymous VM buffer excluded from residency.
        let page = crate::darwin_vm::os_page_size();
        let aligned_bytes = DEMAND_PAGED_BYTES.next_multiple_of(page);
        let ptr =
            crate::darwin_vm::reserve_anonymous(aligned_bytes).expect("reserve 64 MiB anon VM");
        let demand_paged = device
            .buffer_zero_copy_with_residency(ptr, aligned_bytes, false, |raw, len| {
                crate::darwin_vm::unmap_anonymous(raw, len);
            })
            .expect("wrap 64 MiB zero-copy demand-paged buffer");

        assert_eq!(
            device.unattached_residency_allocation_count(),
            0,
            "excluded demand-paged buffer must not join unattached residency set"
        );

        // Phase 1: With only the excluded 64 MiB buffer live, keepalive must skip
        // committing empty command buffers across >= 2 heartbeat intervals.
        let ticks_only_excluded = device.keepalive_tick_count();
        thread::sleep(Duration::from_millis(600));
        assert_eq!(
            device.keepalive_tick_count(),
            ticks_only_excluded,
            "keepalive must skip committing when all live buffers are excluded from residency"
        );
        assert_eq!(device.unattached_residency_allocation_count(), 0);

        // Phase 2: Re-add a 1 MiB resident canary so both keepalive and the
        // unattached residency heartbeat actively execute >= 2 more ticks while
        // the 64 MiB excluded buffer stays live and unwired.
        let ka_base = device.keepalive_tick_count();
        let rs_base = device.unattached_residency_tick_count();
        let canary = device
            .buffer(KEEPALIVE_MIN_BUFFER_BYTES)
            .expect("1 MiB resident canary");
        if residency_started {
            assert_eq!(device.unattached_residency_allocation_count(), 1);
        }

        let deadline = Instant::now() + Duration::from_millis(2000);
        while Instant::now() < deadline {
            let ka_ready = device.keepalive_tick_count() >= ka_base + 2;
            let rs_ready =
                !residency_started || device.unattached_residency_tick_count() >= rs_base + 2;
            if ka_ready && rs_ready {
                break;
            }
            thread::sleep(Duration::from_millis(25));
        }
        if crate::os::vm_pressure_level().is_none_or(|level| level <= 1) {
            assert!(
                device.keepalive_tick_count() >= ka_base + 2,
                "expected >= 2 keepalive ticks with resident canary"
            );
            if residency_started {
                assert!(
                    device.unattached_residency_tick_count() >= rs_base + 2,
                    "expected >= 2 unattached residency ticks with resident canary"
                );
            }
        }

        drop(canary);
        assert_eq!(
            device.unattached_residency_allocation_count(),
            0,
            "after dropping canary, excluded 64 MiB buffer must still leave count == 0"
        );

        if let (Some(before), Some(after)) =
            (footprint_before, crate::os::process_phys_footprint_bytes())
        {
            let delta = after.saturating_sub(before);
            assert!(
                delta < MAX_FOOTPRINT_DELTA_BYTES,
                "demand-paged 64 MiB excluded buffer faulted unexpectedly: phys_footprint delta = {delta} bytes (limit {MAX_FOOTPRINT_DELTA_BYTES})"
            );
        }

        // Phase 3: Promote via `include_residency_buffer` and verify it joins
        // both the unattached residency set and keepalive ticks.
        let ticks_before_include = device.keepalive_tick_count();
        device.include_residency_buffer(&demand_paged);
        if residency_started {
            assert_eq!(
                device.unattached_residency_allocation_count(),
                1,
                "include_residency_buffer must register promoted buffer in unattached residency set"
            );
            assert!(device.unattached_residency_allocated_bytes() >= aligned_bytes as u64);
        }

        let promote_deadline = Instant::now() + Duration::from_millis(1500);
        while device.keepalive_tick_count() <= ticks_before_include
            && Instant::now() < promote_deadline
        {
            thread::sleep(Duration::from_millis(25));
        }
        if crate::os::vm_pressure_level().is_none_or(|level| level <= 1) {
            assert!(
                device.keepalive_tick_count() > ticks_before_include,
                "promoted buffer must participate in keepalive ticks"
            );
        }

        drop(demand_paged);
        assert_eq!(device.unattached_residency_allocation_count(), 0);
    }
}
