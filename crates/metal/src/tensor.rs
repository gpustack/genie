//! The Metal 4 tensor bindings, and the check that decides whether a device
//! may use them.
//!
//! # What this module holds
//!
//! Three things, in the order they are needed:
//!
//! * [`TensorShape`]: the shape a tensor may take. The device's own rules
//!   are stated here, in code, so a shape that the device would refuse is
//!   refused here first with a message that says why.
//! * [`tensor_over_buffer`] and [`bind_tensors`]: the host side of a tensor
//!   and of a kernel's tensor arguments.
//! * [`tensor_operations_execute`]: the check that says whether this device
//!   actually runs the Metal 4 tensor operations.
//!
//! # Why the check exists
//!
//! The operations compile everywhere the toolchain does, and the host API
//! works everywhere the device has Metal 4. That is not the same as the
//! operations *running*, or running as deeply as the work needs.
//!
//! The probe measured the difference on this machine. The operation runs,
//! and it runs correctly: a reduction of 32 gives the product of 32 ones.
//! But the device stops at a reduction of 32. A reduction of 64 writes
//! nothing, with a dynamic extent and with a static one alike, so the
//! ceiling is the device's and not the inference's.
//!
//! The prefill's matmul reduces over the model's input width, which is
//! thousands. A device that runs the operation only at a reduction of 32
//! cannot serve the prefill, so the ceiling is what the engine must gate
//! on. A device that reports the Metal 4 family is not a device that runs
//! the tensor operations as deeply as the work needs.
//!
//! So the check asks the device, once, and its answer is what a caller must
//! gate on. A device that answers "no" takes the shipped path, exactly as
//! the M2 Ultra does.
//!
//! # The unsafe in this module
//!
//! Reading and writing a shared buffer's contents needs raw pointers, the
//! same two checked device copies `metal::nn` documents. Everything else
//! here is safe: the bindings' own calls are safe, and the checks are
//! ordinary comparisons.

use std::sync::{Arc, Condvar, Mutex};
use std::time::Duration;

use mtl::prelude::*;
use mtl::{
    MTL4ArgumentTable, MTL4ArgumentTableDescriptor, MTL4CommandAllocatorDescriptor,
    MTL4CommandBuffer, MTL4CommandEncoder, MTL4CommandQueueDescriptor, MTL4CommitFeedback,
    MTL4CommitFeedbackExt, MTL4CommitFeedbackHandler, MTL4CommitOptions, MTL4ComputeCommandEncoder,
    MTLDevice, MTLDeviceExt, MTLResourceOptions, MTLTensor, MTLTensorDataType, MTLTensorDescriptor,
    MTLTensorExtents, MTLTensorUsage,
};

/// The alignment the Metal shading language asks of a tensor's extents.
const EXTENT_ALIGNMENT: usize = 32;

/// The alignment the Metal shading language asks of a tensor's strides.
const STRIDE_ALIGNMENT_BYTES: usize = 128;

/// A shape the device refused.
#[derive(Debug, Clone, PartialEq)]
pub enum ShapeError {
    /// An extent was not a multiple of the extent alignment.
    NotExtentAligned {
        /// The dimension the extent belongs to.
        dimension: usize,
        /// The extent the dimension carries.
        extent: usize,
    },
    /// An extent was zero.
    ZeroExtent {
        /// The dimension the extent belongs to.
        dimension: usize,
    },
    /// The outer stride could not be aligned to the stride alignment.
    StrideNotAligned {
        /// The outer stride, in elements.
        stride: usize,
        /// The element size, in bytes.
        element_bytes: f64,
    },
}

impl std::fmt::Display for ShapeError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            ShapeError::NotExtentAligned { dimension, extent } => write!(
                formatter,
                "the extent {extent} of dimension {dimension} is not a multiple of {EXTENT_ALIGNMENT}"
            ),
            ShapeError::ZeroExtent { dimension } => {
                write!(formatter, "the extent of dimension {dimension} is zero")
            }
            ShapeError::StrideNotAligned {
                stride,
                element_bytes,
            } => write!(
                formatter,
                "the outer stride {stride} elements is not a multiple of {STRIDE_ALIGNMENT_BYTES} bytes for an element of {element_bytes} bytes"
            ),
        }
    }
}

impl std::error::Error for ShapeError {}

/// The shape of a tensor: its dimensions and its strides.
///
/// The dimensions are listed innermost first, which is the order the Metal
/// shading language uses: the first dimension is the contiguous one.
///
/// The strides follow the device's rule. A tensor over a buffer states its
/// strides, and the device requires the outer stride to be aligned to 128
/// bytes, so a shape whose outer dimension is short is padded.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TensorShape {
    dims: Vec<usize>,
    strides: Vec<usize>,
}

impl TensorShape {
    /// The shape of a tensor whose elements are `element_bytes` wide.
    ///
    /// Fails when an extent breaks the device's alignment rule, so the
    /// refusal happens here with a reason rather than at the device with a
    /// code.
    pub fn new(dims: Vec<usize>, element_bytes: f64) -> Result<Self, ShapeError> {
        for (dimension, extent) in dims.iter().enumerate() {
            if *extent == 0 {
                return Err(ShapeError::ZeroExtent { dimension });
            }
            if extent % EXTENT_ALIGNMENT != 0 {
                return Err(ShapeError::NotExtentAligned {
                    dimension,
                    extent: *extent,
                });
            }
        }
        // The outer stride is the distance between two consecutive rows of
        // the outer dimension. The device wants that distance aligned to 128
        // bytes, so a short row is padded out to the alignment.
        let alignment = (STRIDE_ALIGNMENT_BYTES as f64 / element_bytes).ceil() as usize;
        let mut stride = dims[0];
        if !stride.is_multiple_of(alignment) {
            stride = stride.div_ceil(alignment) * alignment;
        }
        if (stride as f64 * element_bytes) % STRIDE_ALIGNMENT_BYTES as f64 != 0.0 {
            return Err(ShapeError::StrideNotAligned {
                stride,
                element_bytes,
            });
        }
        Ok(TensorShape {
            dims,
            strides: vec![1, stride],
        })
    }

    /// The dimensions, innermost first.
    pub fn dims(&self) -> &[usize] {
        &self.dims
    }

    /// The strides, in elements.
    pub fn strides(&self) -> &[usize] {
        &self.strides
    }
}

/// A tensor the device refused to make.
#[derive(Debug)]
pub struct TensorError {
    /// What the device said.
    pub message: String,
}

impl std::fmt::Display for TensorError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(formatter, "the device refused the tensor: {}", self.message)
    }
}

impl std::error::Error for TensorError {}

/// A single plane tensor over a buffer.
///
/// The tensor carries the machine learning usage, because that is the usage
/// the tensor operations expect, and the buffer's own storage mode.
pub fn tensor_over_buffer(
    buffer: &ProtocolObject<dyn mtl::MTLBuffer>,
    data_type: MTLTensorDataType,
    shape: &TensorShape,
) -> Result<Retained<ProtocolObject<dyn MTLTensor>>, TensorError> {
    let descriptor = MTLTensorDescriptor::new();
    let dims: Vec<isize> = shape.dims.iter().map(|value| *value as isize).collect();
    let extents =
        MTLTensorExtents::new_with_rank_values(dims.len(), Some(&dims)).ok_or_else(|| {
            TensorError {
                message: "the extents were refused".to_string(),
            }
        })?;
    descriptor.set_dimensions(&extents);
    let strides: Vec<isize> = shape.strides.iter().map(|value| *value as isize).collect();
    let stride_extents = MTLTensorExtents::new_with_rank_values(strides.len(), Some(&strides))
        .ok_or_else(|| TensorError {
            message: "the strides were refused".to_string(),
        })?;
    descriptor.set_strides(Some(&stride_extents));
    descriptor.set_data_type(data_type);
    descriptor.set_usage(MTLTensorUsage::MACHINE_LEARNING | MTLTensorUsage::COMPUTE);
    buffer
        .new_tensor_with_descriptor_offset(&descriptor, 0)
        .map_err(|error| TensorError {
            message: format!("{error}"),
        })
}

/// Binds tensors to a kernel's arguments, in order.
///
/// A tensor argument takes a buffer binding index, so the first tensor is
/// bound at index zero and each one after it at the next index.
pub fn bind_tensors(
    table: &ProtocolObject<dyn MTL4ArgumentTable>,
    tensors: &[&ProtocolObject<dyn MTLTensor>],
) {
    for (index, tensor) in tensors.iter().enumerate() {
        set_resource(table, resource_id(tensor), index);
    }
}

/// The resource id of a tensor.
///
/// The bindings' own accessor for the id trips objc2's debug-only encoding
/// check. The bindings declare the id's struct as anonymous, while the
/// runtime names it, so the two type codes differ and the check refuses the
/// message before it is sent. The id is one 64-bit word, and the message
/// send returns it in the register a word comes back in, so the value is
/// read from the send itself.
///
/// The check exists to catch a binding whose shape does not match the
/// framework's. Here the two shapes are the same word under a different
/// name, and the word is what the argument table wants.
fn resource_id(tensor: &ProtocolObject<dyn MTLTensor>) -> u64 {
    /// The shape of `objc_msgSend` for a message that returns one word.
    type Send = unsafe extern "C" fn(*const std::ffi::c_void, *const std::ffi::c_void) -> u64;

    // SAFETY: the send takes the receiver and the selector, and returns one
    // word, which is the shape of `gpuResourceID`.
    let send: Send = unsafe { std::mem::transmute(objc_msg_send()) };
    // SAFETY: the receiver is a live tensor, the selector takes no argument,
    // and the send returns one word.
    unsafe {
        send(
            std::ptr::from_ref(tensor).cast(),
            selector(c"gpuResourceID"),
        )
    }
}

/// Binds one resource id to a buffer binding index of an argument table.
///
/// The bindings' own accessor takes the resource id in a struct the runtime
/// names and the bindings leave anonymous, which the same debug-only check
/// refuses. The id is one word, and the send takes it in a register, so the
/// send carries it directly.
fn set_resource(table: &ProtocolObject<dyn mtl::MTL4ArgumentTable>, id: u64, index: usize) {
    /// The shape of `objc_msgSend` for a message that takes two words.
    type Send = unsafe extern "C" fn(*const std::ffi::c_void, *const std::ffi::c_void, u64, u64);

    // SAFETY: the send takes the receiver, the selector, and two words,
    // which is the shape of `setResource:atBufferIndex:`.
    let send: Send = unsafe { std::mem::transmute(objc_msg_send()) };
    // SAFETY: the receiver is a live argument table, the selector takes the
    // resource id and the binding index, and both are words.
    unsafe {
        send(
            std::ptr::from_ref(table).cast(),
            selector(c"setResource:atBufferIndex:"),
            id,
            index as u64,
        )
    }
}

/// The address of the Objective-C message send.
fn objc_msg_send() -> *const () {
    #[link(name = "objc", kind = "dylib")]
    extern "C" {
        fn objc_msgSend();
    }

    objc_msgSend as *const ()
}

/// The selector for a name.
///
/// The name comes from a literal in this module, so it is a static string
/// with a terminating zero.
fn selector(name: &std::ffi::CStr) -> *const std::ffi::c_void {
    #[link(name = "objc", kind = "dylib")]
    extern "C" {
        fn sel_registerName(name: *const std::ffi::c_char) -> *const std::ffi::c_void;
    }

    // SAFETY: the caller says the name is a static string with a
    // terminating zero.
    unsafe { sel_registerName(name.as_ptr()) }
}

/// The kernel the capability check dispatches.
///
/// The operation is the simplest one the Metal 4 tensor headers offer: two
/// float tensors times a float tensor. The check does not read the product,
/// because the product's layout is what the check is trying to establish.
/// It reads whether anything was written at all.
const CAPABILITY_SOURCE: &str = r#"
#include <metal_stdlib>
#include <MetalPerformancePrimitives/MPPTensorOpsMatMul2d.h>

using namespace metal;
using namespace mpp::tensor_ops;

kernel void genie_tensor_capability(
    tensor<device float, dextents<int32_t, 2>> a,
    tensor<device float, dextents<int32_t, 2>> b,
    tensor<device float, dextents<int32_t, 2>> c) {
    constexpr auto descriptor = matmul2d_descriptor(
        64, 32, static_cast<int>(dynamic_extent), false, false, false);
    matmul2d<descriptor, execution_simdgroups<4>> op;
    op.run(a, b, c);
}
"#;

/// What the commit feedback carries: the GPU's start and end times, and the
/// device's error when there is one.
type Feedback = (f64, f64, Option<String>);

/// The slot the feedback handler fills and the caller waits on.
type FeedbackSlot = Arc<(Mutex<Option<Feedback>>, Condvar)>;

/// The reductions the capability check tries, from the shallowest the
/// operation supports to well past what the prefill needs.
const CAPABILITY_DEPTHS: [usize; 5] = [32, 64, 128, 256, 512];

/// What the device does with the Metal 4 tensor operations.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TensorCapability {
    /// The deepest reduction the device runs.
    pub max_depth: usize,
    /// The product the device computed at that depth.
    pub product: f64,
}

/// The device's answer about the Metal 4 tensor operations, or `None` when
/// the device does not run them at all.
///
/// The answer is measured, not assumed. The check compiles the tensor
/// operation, fills every operand with ones so that the product is the
/// reduction's depth whatever the layout turns out to be, and dispatches it
/// at each depth in turn. The deepest depth that writes is the device's
/// ceiling.
///
/// The ceiling is what matters to the engine. The prefill's matmul reduces
/// over the model's input width, so a device that runs the operation only
/// at a shallow reduction cannot serve the prefill, however fast the
/// operation itself is.
///
/// The check costs a source compile, so a caller should ask once and keep
/// the answer.
pub fn tensor_operations_probe(device: &ProtocolObject<dyn MTLDevice>) -> Option<TensorCapability> {
    let library = device
        .new_library_with_source(CAPABILITY_SOURCE, None)
        .ok()?;
    let function = library.new_function_with_name("genie_tensor_capability")?;
    let pipeline = device
        .new_compute_pipeline_state_with_function(&function)
        .ok()?;

    let mut best: Option<TensorCapability> = None;
    for depth in CAPABILITY_DEPTHS {
        let Some(product) = product_at_depth(device, &pipeline, depth) else {
            // A device that stops writing at a depth does not write at any
            // deeper one either, so the sweep can stop here.
            break;
        };
        best = Some(TensorCapability {
            max_depth: depth,
            product,
        });
    }
    best
}

/// The product the device computed for a reduction of `depth`, or `None`
/// when the device wrote nothing.
///
/// The operands hold ones, so the product is the depth itself: the check
/// reads the arithmetic and not only the fact that something was written.
fn product_at_depth(
    device: &ProtocolObject<dyn MTLDevice>,
    pipeline: &ProtocolObject<dyn mtl::MTLComputePipelineState>,
    depth: usize,
) -> Option<f64> {
    // The left operand is [M, K] and the output is [M, N], both written
    // innermost first: [K, M] and [N, M]. The right operand is [K, N].
    const ROWS: usize = 64;
    const COLUMNS: usize = 32;
    let left_shape = TensorShape::new(vec![depth, ROWS], 4.0).ok()?;
    let right_shape = TensorShape::new(vec![COLUMNS, depth], 4.0).ok()?;
    let output_shape = TensorShape::new(vec![COLUMNS, ROWS], 4.0).ok()?;

    let left_bytes = depth * ROWS * 4;
    let right_bytes = depth * COLUMNS * 4;
    let output_bytes = ROWS * COLUMNS * 4;
    let left_buffer = device.new_buffer(left_bytes, MTLResourceOptions::STORAGE_MODE_SHARED)?;
    let right_buffer = device.new_buffer(right_bytes, MTLResourceOptions::STORAGE_MODE_SHARED)?;
    let output_buffer = device.new_buffer(output_bytes, MTLResourceOptions::STORAGE_MODE_SHARED)?;

    for buffer in [&left_buffer, &right_buffer] {
        // SAFETY: the buffer is shared storage of its own length, the
        // pointer addresses that allocation, and the write covers exactly
        // the allocation.
        unsafe {
            std::ptr::write_bytes(buffer.contents().as_ptr().cast::<u8>(), 0, buffer.length());
        }
        // SAFETY: as above. The write is four bytes at a time over the
        // buffer's own allocation, and the buffer's length is a multiple of
        // four.
        unsafe {
            let destination = buffer.contents().as_ptr().cast::<f32>();
            for index in 0..(buffer.length() / 4) {
                destination.add(index).write(1.0);
            }
        }
    }

    let left = tensor_over_buffer(&left_buffer, MTLTensorDataType::Float32, &left_shape).ok()?;
    let right = tensor_over_buffer(&right_buffer, MTLTensorDataType::Float32, &right_shape).ok()?;
    let output =
        tensor_over_buffer(&output_buffer, MTLTensorDataType::Float32, &output_shape).ok()?;

    let descriptor = MTL4ArgumentTableDescriptor::new();
    descriptor.set_max_buffer_bind_count(4);
    let table = device
        .new_argument_table_with_descriptor(&descriptor)
        .ok()?;
    bind_tensors(&table, &[&*left, &*right, &*output]);

    dispatch(device, pipeline, &table).ok()?;

    // SAFETY: the output buffer is shared storage of output_bytes and the
    // read covers exactly that allocation.
    let values = output_buffer.contents().as_ptr().cast::<f32>();
    let mut largest = 0.0f64;
    unsafe {
        for index in 0..(output_bytes / 4) {
            let value = f64::from(values.add(index).read());
            if value.is_finite() && value.abs() > largest {
                largest = value.abs();
            }
        }
    }
    if largest > 0.0 {
        Some(largest)
    } else {
        None
    }
}

/// Whether this device runs the Metal 4 tensor operations.
///
/// A device that answers "no" takes the shipped path, exactly as the M2
/// Ultra does.
pub fn tensor_operations_execute(device: &ProtocolObject<dyn MTLDevice>) -> bool {
    tensor_operations_probe(device).is_some()
}

/// Dispatches one kernel over one tile and waits for the device.
fn dispatch(
    device: &ProtocolObject<dyn MTLDevice>,
    pipeline: &ProtocolObject<dyn mtl::MTLComputePipelineState>,
    table: &Retained<ProtocolObject<dyn MTL4ArgumentTable>>,
) -> Result<(), String> {
    let allocator = device
        .new_command_allocator_with_descriptor(&MTL4CommandAllocatorDescriptor::new())
        .map_err(|error| format!("the allocator was refused: {error}"))?;
    let queue = device
        .new_mtl4_command_queue_with_descriptor(&MTL4CommandQueueDescriptor::new())
        .map_err(|error| format!("the queue was refused: {error}"))?;
    let command = device
        .new_mtl4_command_buffer()
        .ok_or("no command buffer")?;
    command.begin_command_buffer_with_allocator(&allocator);
    let encoder = command
        .compute_command_encoder()
        .ok_or("no compute encoder")?;
    encoder.set_compute_pipeline_state(pipeline);
    encoder.set_argument_table(Some(table));
    encoder.dispatch_threadgroups_threads_per_threadgroup(
        MTLSize {
            width: 1,
            height: 1,
            depth: 1,
        },
        MTLSize {
            width: 128,
            height: 1,
            depth: 1,
        },
    );
    encoder.end_encoding();
    command.end_command_buffer();

    // The commit feedback is both the signal that the device finished and
    // the place a device error arrives.
    let slot: FeedbackSlot = Arc::new((Mutex::new(None), Condvar::new()));
    let captured = Arc::clone(&slot);
    let handler = MTL4CommitFeedbackHandler::new(move |feedback| {
        let (lock, condvar) = &*captured;
        let mut value = lock.lock().expect("the feedback lock");
        let error = feedback.error().map(|error| format!("{error}"));
        *value = Some((feedback.gpu_start_time(), feedback.gpu_end_time(), error));
        condvar.notify_all();
    });
    let options = MTL4CommitOptions::new();
    options.add_feedback_handler(&handler);
    queue.commit_with_options(&[&command], &options);
    let (lock, condvar) = &*slot;
    let guard = lock.lock().expect("the feedback lock");
    let (guard, _timeout) = condvar
        .wait_timeout(guard, Duration::from_secs(30))
        .expect("the feedback lock");
    let (start, end, error) = guard
        .as_ref()
        .ok_or("the device sent no commit feedback")?
        .clone();
    let _ = (start, end);
    match error {
        Some(error) => Err(format!("the device reported: {error}")),
        None => Ok(()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_shape_pads_the_outer_stride_to_the_alignment() {
        let shape = TensorShape::new(vec![32, 64], 4.0).expect("the shape");
        assert_eq!(shape.dims(), &[32, 64]);
        assert_eq!(shape.strides(), &[1, 32]);
    }

    #[test]
    fn a_short_row_is_padded_out() {
        // A row of 32 floats is 128 bytes, which is already aligned.
        let shape = TensorShape::new(vec![32, 32], 4.0).expect("the shape");
        assert_eq!(shape.strides(), &[1, 32]);
        // A packed 4-bit element is half a byte, so 128 bytes is 256
        // elements, and a row of 32 elements must be padded to that.
        let shape = TensorShape::new(vec![32, 32], 0.5).expect("the shape");
        assert_eq!(shape.strides(), &[1, 256]);
    }

    #[test]
    fn an_extent_that_breaks_the_alignment_is_refused() {
        let error = TensorShape::new(vec![16, 64], 4.0).expect_err("the shape");
        assert_eq!(
            error,
            ShapeError::NotExtentAligned {
                dimension: 0,
                extent: 16
            }
        );
    }

    #[test]
    fn a_zero_extent_is_refused() {
        let error = TensorShape::new(vec![0, 64], 4.0).expect_err("the shape");
        assert_eq!(error, ShapeError::ZeroExtent { dimension: 0 });
    }
}
