//! A raw dispatch harness for one library's bytes.
//!
//! The bitwise pins compare a committed kernel against the same-named kernel
//! in a frozen metallib, and the committed `Device` can only ever load its
//! own embedded library. This harness loads any library's bytes on the real
//! default device and dispatches one function of it through the classic
//! positional bindings, so a test can run both libraries side by side and
//! compare their outputs byte for byte.
//!
//! Every buffer is an ordinary `metal::nn::Buffer`, written and read through
//! the module's checked surface and bound into the frozen pipeline through
//! the one seam it exposes for exactly this. The harness mirrors
//! `metal::nn::Encoder`'s own argument handling: buffers bind positionally
//! with their offsets, and a by-value argument's slot is sixteen bytes,
//! because Metal pads every vector argument out to a sixteen-byte multiple.

use std::ptr::NonNull;

use mtl::prelude::{ProtocolObject, Retained};
use mtl::{
    MTLCommandBuffer, MTLCommandBufferExt, MTLCommandBufferStatus, MTLCommandEncoder,
    MTLCommandQueue, MTLComputeCommandEncoder, MTLComputePipelineState, MTLDevice, MTLDeviceExt,
    MTLLibraryExt, MTLSize,
};

use metal::nn::Buffer;

/// The padded size of every by-value argument slot this harness binds.
const SLOT_BYTES: usize = 16;

/// One library's bytes, open on the default device, with one pipeline built.
pub struct RawLibrary {
    queue: Retained<ProtocolObject<dyn MTLCommandQueue>>,
    pipeline: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
}

impl RawLibrary {
    /// Open `bytes` and build the pipeline for `function`.
    ///
    /// A missing device, library or function is a failure that names what is
    /// missing, because a pin that cannot run must say why rather than pass.
    pub fn open(bytes: &[u8], function: &str) -> Self {
        let device = <dyn MTLDevice>::system_default()
            .expect("no default Metal device, so a frozen-library pin cannot run");
        let queue = device
            .new_command_queue()
            .expect("the default device opened but refused a command queue");
        let library = device
            .new_library_with_data(bytes)
            .expect("the metallib bytes did not load as a library");
        let function = library
            .new_function_with_name(function)
            .unwrap_or_else(|| panic!("the metallib has no '{function}'"));
        let pipeline = device
            .new_compute_pipeline_state_with_function(&function)
            .expect("the function did not compile into a pipeline");
        Self { queue, pipeline }
    }

    /// Dispatch the pipeline once.
    ///
    /// `buffers` binds positionally from slot zero, each entry the buffer
    /// and the byte offset into it the kernel reads it at; `args` are
    /// by-value slots, each given as `(index, bytes)` and padded to the slot
    /// size the kernel reads. Every threadgroup is full, so a barrier inside
    /// the kernel is well formed. The GPU time the dispatch held is
    /// returned, read from the command buffer's own timestamps.
    pub fn dispatch_threadgroups(
        &self,
        buffers: &[(&Buffer, usize)],
        args: &[(usize, Vec<u8>)],
        groups_x: usize,
        groups_y: usize,
        threads: usize,
    ) -> GpuSeconds {
        let command = self
            .queue
            .command_buffer()
            .expect("the queue refused a command buffer");
        let encoder = command
            .compute_command_encoder()
            .expect("the command buffer refused a compute encoder");
        encoder.set_compute_pipeline_state(&self.pipeline);
        for (index, (buffer, offset)) in buffers.iter().enumerate() {
            encoder.set_buffer(Some(buffer.raw_buffer()), *offset, index);
        }
        for (index, bytes) in args {
            let mut slot = [0u8; SLOT_BYTES];
            assert!(bytes.len() <= SLOT_BYTES, "an argument slot overflowed");
            slot[..bytes.len()].copy_from_slice(bytes);
            encoder.set_bytes(NonNull::from(&slot).cast(), bytes.len(), *index);
        }
        encoder.dispatch_threadgroups(
            MTLSize {
                width: groups_x,
                height: groups_y,
                depth: 1,
            },
            MTLSize {
                width: threads,
                height: 1,
                depth: 1,
            },
        );
        encoder.end_encoding();
        command.commit();
        command.wait_until_completed();
        assert_eq!(
            command.status(),
            MTLCommandBufferStatus::Completed,
            "the frozen library's dispatch did not complete"
        );
        GpuSeconds(command.gpu_end_time() - command.gpu_start_time())
    }
}

/// How long one dispatch held the GPU, in seconds.
///
/// The value comes from the command buffer's own GPU timestamps, so it is
/// the device's own measure of the work and not the host's view of the wait.
#[derive(Clone, Copy)]
pub struct GpuSeconds(pub f64);
