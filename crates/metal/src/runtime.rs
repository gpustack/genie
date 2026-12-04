//! The Metal 4 runtime surface: one device, one command queue, one command
//! allocator, and the residency sets attached to that queue.
//!
//! Every type here is reached through a safe function of the Metal or Objective-C
//! runtime binding, so this module contains no `unsafe` and adds no foreign
//! function interface of its own.
//!
//! # Cross-version macOS compatibility
//!
//! - `MTLResidencySet` (`newResidencySetWithDescriptor:error:`, `addResidencySet:`)
//!   was introduced in macOS 15.0 (Metal 3.2). Every residency-set entry point
//!   probes the Objective-C runtime (`AnyClass::get` and `respondsToSelector:`)
//!   before instantiating descriptors or messaging selectors, degrading cleanly
//!   to [`ResidencySetHandle::NoOp`] on macOS 14.x where resources remain bound
//!   per-encoder and kept warm via `use_resource`.
//! - `MTL4CommandQueue` / `MTL4CommandAllocator` require macOS 26.0+ (Metal 4.0)
//!   and are likewise selector-guarded in [`MetalRuntime::open`].

use std::sync::Once;

use mtl::prelude::{ProtocolObject, Retained};
use mtl::{
    MTL4CommandAllocator, MTL4CommandAllocatorDescriptor, MTL4CommandQueue,
    MTL4CommandQueueDescriptor, MTLDevice, MTLDeviceExt, MTLResidencySet,
    MTLResidencySetDescriptor, MetalError,
};
use objc2::runtime::{AnyClass, NSObjectProtocol};
use objc2::{sel, Message};

/// Environment variable that relaxes the Apple AGX compute dispatch manager
/// (CDM) context-store watchdog timeout.
///
/// Long cold prefills (such as 128K-token prompts) can exceed macOS's default
/// interactivity timeout and fail with
/// `kIOGPUCommandBufferCallbackErrorImpactingInteractivity`. Setting this
/// variable to `"1"` before the first `MTLCreateSystemDefaultDevice()` call
/// prevents premature watchdog aborts while `overwrite = 0` preserves any
/// explicit user override (including `AGX_RELAX_CDM_CTXSTORE_TIMEOUT=0`).
pub const AGX_RELAX_CDM_CTXSTORE_TIMEOUT_ENV: &str = "AGX_RELAX_CDM_CTXSTORE_TIMEOUT";

const DEFAULT_AGX_RELAX_CDM_CTXSTORE_TIMEOUT: &str = "1";

static AGX_WATCHDOG_ENV_ONCE: Once = Once::new();

/// Set `key = value` only when `key` is not already present in the process
/// environment (`overwrite = 0` semantics).
fn set_env_if_absent(key: &str, value: &str) -> bool {
    if std::env::var_os(key).is_some() {
        return false;
    }
    std::env::set_var(key, value);
    true
}

/// Ensure `AGX_RELAX_CDM_CTXSTORE_TIMEOUT=1` is applied once before the first
/// `MTLCreateSystemDefaultDevice()` call, without overwriting an explicit
/// caller-provided value (`overwrite = 0`).
pub fn ensure_agx_watchdog_env() {
    AGX_WATCHDOG_ENV_ONCE.call_once(|| {
        let _ = set_env_if_absent(
            AGX_RELAX_CDM_CTXSTORE_TIMEOUT_ENV,
            DEFAULT_AGX_RELAX_CDM_CTXSTORE_TIMEOUT,
        );
    });
}

fn supports_residency_set_object<T: NSObjectProtocol + Message>(
    object: &T,
    descriptor_class_available: bool,
) -> bool {
    descriptor_class_available
        && object.respondsToSelector(sel!(newResidencySetWithDescriptor:error:))
}

/// Whether the host macOS runtime and `device` support `MTLResidencySet`
/// (macOS 15.0+ / Metal 3.2+).
pub fn supports_residency_sets(device: &ProtocolObject<dyn MTLDevice>) -> bool {
    supports_residency_set_object(
        device,
        AnyClass::get(c"MTLResidencySetDescriptor").is_some(),
    )
}

/// Whether `queue` implements `addResidencySet:` (macOS 15.0+ / Metal 3.2+).
pub fn queue_supports_residency_sets<Q: NSObjectProtocol + Message>(queue: &Q) -> bool {
    queue.respondsToSelector(sel!(addResidencySet:))
}

/// Whether the host macOS runtime and `device` support Metal 4 command queues
/// and allocators (macOS 26.0+ / Metal 4.0+).
pub fn supports_metal4_runtime(device: &ProtocolObject<dyn MTLDevice>) -> bool {
    AnyClass::get(c"MTL4CommandQueueDescriptor").is_some()
        && AnyClass::get(c"MTL4CommandAllocatorDescriptor").is_some()
        && device.respondsToSelector(sel!(newMTL4CommandQueueWithDescriptor:error:))
        && device.respondsToSelector(sel!(newCommandAllocatorWithDescriptor:error:))
}

/// A cross-version residency set handle.
///
/// On macOS 15.0+ / 26.0+ this wraps a live `MTLResidencySet`. On macOS 14.x
/// (Metal 3.1), where `MTLResidencySet` does not exist, it degrades cleanly to
/// [`ResidencySetHandle::NoOp`] while resources stay bound per-encoder and via
/// `use_resource` in the keep-alive heartbeat.
#[derive(Clone)]
pub enum ResidencySetHandle {
    /// Live `MTLResidencySet` backed by macOS 15.0+ / Metal 3.2+.
    Active(Retained<ProtocolObject<dyn MTLResidencySet>>),
    /// Graceful macOS 14.x no-op fallback when `MTLResidencySet` is absent.
    NoOp,
}

impl ResidencySetHandle {
    /// Whether this handle wraps an active `MTLResidencySet`.
    pub fn is_active(&self) -> bool {
        matches!(self, Self::Active(_))
    }

    /// Borrow the underlying `MTLResidencySet` when active.
    pub fn as_residency_set(&self) -> Option<&Retained<ProtocolObject<dyn MTLResidencySet>>> {
        match self {
            Self::Active(set) => Some(set),
            Self::NoOp => None,
        }
    }
}

fn try_new_residency_handle_with<F>(
    supported: bool,
    create: F,
) -> Result<ResidencySetHandle, RuntimeError>
where
    F: FnOnce() -> Result<Retained<ProtocolObject<dyn MTLResidencySet>>, RuntimeError>,
{
    if !supported {
        return Ok(ResidencySetHandle::NoOp);
    }
    create().map(ResidencySetHandle::Active)
}

fn try_attach_residency_with<F>(supported: bool, attach: F) -> AttachOutcome
where
    F: FnOnce(),
{
    if !supported {
        return AttachOutcome::Unsupported;
    }
    attach();
    AttachOutcome::Added
}

/// Create a residency handle on `device`, falling back to
/// [`ResidencySetHandle::NoOp`] on macOS 14.x where `MTLResidencySet` is
/// unavailable.
pub fn new_residency_set_handle(
    device: &ProtocolObject<dyn MTLDevice>,
) -> Result<ResidencySetHandle, RuntimeError> {
    try_new_residency_handle_with(supports_residency_sets(device), || {
        device
            .new_residency_set_with_descriptor(&MTLResidencySetDescriptor::new())
            .map_err(RuntimeError::ResidencySet)
    })
}

/// How many unique residency set instances one command queue accepts.
///
/// The Metal 4 command queue header documents that one queue supports up to 32
/// unique residency set instances. Metal's own check is an assertion inside
/// `addResidencySets`, which on this device and OS build aborts the process
/// rather than reporting anything to the caller, so a caller cannot observe
/// the overflow and recover from it. The bound is therefore held here, and the
/// 33rd distinct set is refused before Metal is asked for it.
pub const MAX_RESIDENCY_SETS_PER_QUEUE: usize = 32;

/// The label the runtime sets on the command queue descriptor.
///
/// Reading it back from the queue is how a caller, or a test, tells that the
/// descriptor was used rather than the argument-free constructor.
pub const QUEUE_LABEL: &str = "genie.metal.command-queue";

/// The label the runtime sets on the command allocator descriptor.
pub const ALLOCATOR_LABEL: &str = "genie.metal.command-allocator";

/// The runtime a later task builds a compute graph on.
///
/// The runtime owns the residency sets it attaches, so a set stays alive for
/// as long as the queue may make it resident.
pub struct MetalRuntime {
    device: Retained<ProtocolObject<dyn MTLDevice>>,
    queue: Retained<ProtocolObject<dyn MTL4CommandQueue>>,
    allocator: Retained<ProtocolObject<dyn MTL4CommandAllocator>>,
    residency_sets: Vec<Retained<ProtocolObject<dyn MTLResidencySet>>>,
}

impl MetalRuntime {
    /// Open the default device and build the Metal 4 command queue and command
    /// allocator from their descriptors.
    pub fn open() -> Result<Self, RuntimeError> {
        ensure_agx_watchdog_env();
        let device = <dyn MTLDevice>::system_default().ok_or(RuntimeError::NoDefaultDevice)?;
        if !supports_metal4_runtime(&device) {
            return Err(RuntimeError::Unsupported(
                "Metal 4 command queue and allocator require macOS 26.0+",
            ));
        }

        let queue_descriptor = MTL4CommandQueueDescriptor::new();
        queue_descriptor.set_label(Some(QUEUE_LABEL));
        let queue = device
            .new_mtl4_command_queue_with_descriptor(&queue_descriptor)
            .map_err(RuntimeError::CommandQueue)?;

        let allocator_descriptor = MTL4CommandAllocatorDescriptor::new();
        allocator_descriptor.set_label(Some(ALLOCATOR_LABEL));
        let allocator = device
            .new_command_allocator_with_descriptor(&allocator_descriptor)
            .map_err(RuntimeError::CommandAllocator)?;

        Ok(Self {
            device,
            queue,
            allocator,
            residency_sets: Vec::new(),
        })
    }

    /// The device this runtime opened.
    pub fn device(&self) -> &ProtocolObject<dyn MTLDevice> {
        &self.device
    }

    /// The Metal 4 command queue command buffers are committed to.
    pub fn queue(&self) -> &ProtocolObject<dyn MTL4CommandQueue> {
        &self.queue
    }

    /// The Metal 4 command allocator backing command buffer encoding.
    pub fn allocator(&self) -> &ProtocolObject<dyn MTL4CommandAllocator> {
        &self.allocator
    }

    /// Create one residency set on this runtime's device, without attaching it.
    pub fn new_residency_set(
        &self,
    ) -> Result<Retained<ProtocolObject<dyn MTLResidencySet>>, RuntimeError> {
        if !supports_residency_sets(&self.device) {
            return Err(RuntimeError::Unsupported(
                "MTLResidencySet requires macOS 15.0+",
            ));
        }
        self.device
            .new_residency_set_with_descriptor(&MTLResidencySetDescriptor::new())
            .map_err(RuntimeError::ResidencySet)
    }

    /// Create one cross-version residency handle on this runtime's device,
    /// degrading cleanly to [`ResidencySetHandle::NoOp`] when `MTLResidencySet`
    /// is unsupported on the host OS.
    pub fn new_residency_handle(&self) -> Result<ResidencySetHandle, RuntimeError> {
        new_residency_set_handle(&self.device)
    }

    /// Attach a residency set to the queue.
    ///
    /// Reports whether the set was newly attached. A set already on the queue
    /// is the same instance rather than a second one, so it is left alone.
    /// If the queue does not respond to `addResidencySet:`, this degrades to
    /// [`AttachOutcome::Unsupported`] without throwing an Objective-C
    /// unrecognized-selector exception.
    ///
    /// # Errors
    ///
    /// Returns [`ResidencySetLimit`] once the queue already holds
    /// [`MAX_RESIDENCY_SETS_PER_QUEUE`] unique instances. The caller keeps its
    /// set: nothing is detached and nothing is counted.
    pub fn attach_residency_set(
        &mut self,
        set: &Retained<ProtocolObject<dyn MTLResidencySet>>,
    ) -> Result<AttachOutcome, ResidencySetLimit> {
        // Instance identity, not `isEqual:`. The bound counts instances, and
        // the queue holds at most that many distinct objects.
        if self
            .residency_sets
            .iter()
            .any(|attached| std::ptr::eq(Retained::as_ptr(attached), Retained::as_ptr(set)))
        {
            return Ok(AttachOutcome::AlreadyAttached);
        }
        if self.residency_sets.len() == MAX_RESIDENCY_SETS_PER_QUEUE {
            return Err(ResidencySetLimit {
                limit: MAX_RESIDENCY_SETS_PER_QUEUE,
            });
        }
        let outcome =
            try_attach_residency_with(queue_supports_residency_sets(&*self.queue), || {
                self.queue.add_residency_set(set);
                self.residency_sets.push(set.clone());
            });
        Ok(outcome)
    }

    /// Attach a cross-version residency handle to the queue.
    ///
    /// [`ResidencySetHandle::NoOp`] is treated as a clean no-op returning
    /// [`AttachOutcome::Unsupported`] without consuming a residency slot.
    pub fn attach_residency_handle(
        &mut self,
        handle: &ResidencySetHandle,
    ) -> Result<AttachOutcome, ResidencySetLimit> {
        match handle {
            ResidencySetHandle::Active(set) => self.attach_residency_set(set),
            ResidencySetHandle::NoOp => Ok(AttachOutcome::Unsupported),
        }
    }

    /// How many unique residency set instances are attached to the queue.
    pub fn residency_set_count(&self) -> usize {
        self.residency_sets.len()
    }
}

/// What attaching a residency set did.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AttachOutcome {
    /// The set was not on the queue and is now.
    Added,
    /// The same instance was already on the queue, so it is still one.
    AlreadyAttached,
    /// Residency sets are not supported by this OS/queue; degraded to a no-op.
    Unsupported,
}

/// A residency set was refused because the queue is already full.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ResidencySetLimit {
    /// The documented maximum, which the queue had already reached.
    pub limit: usize,
}

impl std::fmt::Display for ResidencySetLimit {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            formatter,
            "a Metal 4 command queue accepts at most {} unique residency set instances",
            self.limit
        )
    }
}

impl std::error::Error for ResidencySetLimit {}

/// Why the runtime could not be opened.
#[derive(Debug)]
pub enum RuntimeError {
    /// No default Metal device is available on this machine.
    NoDefaultDevice,
    /// The host macOS / Metal runtime lacks the requested selector or class.
    Unsupported(&'static str),
    /// The device refused a Metal 4 command queue.
    CommandQueue(MetalError),
    /// The device refused a Metal 4 command allocator.
    CommandAllocator(MetalError),
    /// The device refused a residency set.
    ResidencySet(MetalError),
}

impl std::fmt::Display for RuntimeError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::NoDefaultDevice => write!(formatter, "no default Metal device on this machine"),
            Self::Unsupported(reason) => {
                write!(formatter, "unsupported on this macOS version: {reason}")
            }
            Self::CommandQueue(error) => {
                write!(formatter, "could not open a command queue: {error}")
            }
            Self::CommandAllocator(error) => {
                write!(formatter, "could not allocate a command allocator: {error}")
            }
            Self::ResidencySet(error) => {
                write!(formatter, "could not create a residency set: {error}")
            }
        }
    }
}

impl std::error::Error for RuntimeError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::NoDefaultDevice | Self::Unsupported(_) => None,
            Self::CommandQueue(error)
            | Self::CommandAllocator(error)
            | Self::ResidencySet(error) => Some(error),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{
        queue_supports_residency_sets, set_env_if_absent, supports_residency_set_object,
        try_attach_residency_with, try_new_residency_handle_with, AttachOutcome,
        ResidencySetHandle, RuntimeError, AGX_RELAX_CDM_CTXSTORE_TIMEOUT_ENV,
    };
    use objc2::runtime::NSObject;

    #[test]
    fn agx_watchdog_env_respects_overwrite_zero_semantics() {
        const TEST_VAR: &str = "GENIE_TEST_AGX_RELAX_CDM_CTXSTORE_TIMEOUT";
        std::env::remove_var(TEST_VAR);

        // Unset -> populated with "1".
        assert!(set_env_if_absent(TEST_VAR, "1"));
        assert_eq!(std::env::var(TEST_VAR).as_deref(), Ok("1"));

        // Already set -> must NOT overwrite.
        assert!(!set_env_if_absent(TEST_VAR, "99"));
        assert_eq!(std::env::var(TEST_VAR).as_deref(), Ok("1"));

        // Explicit user disable ("0") -> preserved untouched.
        std::env::set_var(TEST_VAR, "0");
        assert!(!set_env_if_absent(TEST_VAR, "1"));
        assert_eq!(std::env::var(TEST_VAR).as_deref(), Ok("0"));

        std::env::remove_var(TEST_VAR);
        assert_eq!(
            AGX_RELAX_CDM_CTXSTORE_TIMEOUT_ENV,
            "AGX_RELAX_CDM_CTXSTORE_TIMEOUT"
        );
    }

    #[test]
    fn residency_set_unsupported_selector_degrades_to_noop_without_panicking() {
        // Plain NSObject implements neither `newResidencySetWithDescriptor:error:`
        // nor `addResidencySet:`, mirroring a macOS 14.x MTLDevice / queue.
        let plain = NSObject::new();
        assert!(!supports_residency_set_object(&*plain, true));
        assert!(!supports_residency_set_object(&*plain, false));
        assert!(!queue_supports_residency_sets(&*plain));

        let handle = try_new_residency_handle_with(false, || {
            panic!("constructor must not run when MTLResidencySet is unsupported")
        })
        .expect("unsupported residency set degrades to NoOp");
        assert!(!handle.is_active());
        assert!(handle.as_residency_set().is_none());
        assert!(matches!(handle, ResidencySetHandle::NoOp));

        let outcome = try_attach_residency_with(false, || {
            panic!("queue attach must not run when addResidencySet: is unsupported")
        });
        assert_eq!(outcome, AttachOutcome::Unsupported);

        let mut attached = false;
        let active_outcome = try_attach_residency_with(true, || {
            attached = true;
        });
        assert_eq!(active_outcome, AttachOutcome::Added);
        assert!(attached);

        let err = RuntimeError::Unsupported("MTLResidencySet requires macOS 15.0+");
        assert!(err.to_string().contains("macOS 15.0+"));
    }
}
