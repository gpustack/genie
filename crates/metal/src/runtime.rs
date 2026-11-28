//! The Metal 4 runtime surface: one device, one command queue, one command
//! allocator, and the residency sets attached to that queue.
//!
//! Every type here is reached through a safe function of the Metal binding, so
//! this module contains no `unsafe` and adds no foreign function interface of
//! its own.

use mtl::prelude::{ProtocolObject, Retained};
use mtl::{
    MTL4CommandAllocator, MTL4CommandAllocatorDescriptor, MTL4CommandQueue,
    MTL4CommandQueueDescriptor, MTLDevice, MTLDeviceExt, MTLResidencySet,
    MTLResidencySetDescriptor, MetalError,
};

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
        let device = <dyn MTLDevice>::system_default().ok_or(RuntimeError::NoDefaultDevice)?;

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
        self.device
            .new_residency_set_with_descriptor(&MTLResidencySetDescriptor::new())
            .map_err(RuntimeError::ResidencySet)
    }

    /// Attach a residency set to the queue.
    ///
    /// Reports whether the set was newly attached. A set already on the queue
    /// is the same instance rather than a second one, so it is left alone.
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
        self.queue.add_residency_set(set);
        self.residency_sets.push(set.clone());
        Ok(AttachOutcome::Added)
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
            Self::NoDefaultDevice => None,
            Self::CommandQueue(error)
            | Self::CommandAllocator(error)
            | Self::ResidencySet(error) => Some(error),
        }
    }
}
