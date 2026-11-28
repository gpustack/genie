//! The Metal 4 tensor bindings, on the device.
//!
//! # What these tests pin
//!
//! Three things, and the third one is the one that matters:
//!
//! * The device accepts a tensor whose shape follows the rules, and refuses
//!   a tensor whose shape breaks them. A gate that accepts everything is
//!   not a gate, so the refusal is checked as carefully as the acceptance.
//! * The shape rules themselves, on the host, where they are ordinary
//!   arithmetic.
//! * What this device does with the Metal 4 tensor operations. The answer is
//!   measured: the check dispatches the smallest tensor operation there is
//!   and looks at what came out.
//!
//! # What the numerical contract asks of the tensor path
//!
//! The contract (D-12) says kernel correctness is tolerance-based with a
//! pinned tolerance, and determinism is absolute. For the tensor path the
//! tolerance has a second half: the device must *run* the operation at all,
//! and it must run it as deeply as the work needs. A device that compiles
//! the operation and writes nothing cannot be compared against a reference,
//! because there is no answer to compare.
//!
//! So the pin here is on the answer the device gives. When the device runs
//! the operations, the product must be finite, it must be non-zero, and it
//! must be the reduction's depth: the operands hold ones, so the product
//! says the arithmetic is right and not only that something was written.
//! The answer must also be the same on every run.
//!
//! When the device does not run them, the check reports that, and the engine
//! takes the shipped path. The test records which case this machine is in,
//! so a machine that changes its mind shows up as a changed answer rather
//! than as a silent difference.
//!
//! The measured answer on the machine this was written on: the operations
//! run, and they run at a reduction of 32. A reduction of 64 writes
//! nothing. The prefill needs a reduction of thousands, so this machine
//! takes the shipped path, and the wall the earlier round found stands.

use metal::tensor::{tensor_operations_probe, tensor_over_buffer, ShapeError, TensorShape};
use mtl::prelude::*;
use mtl::{
    MTLDevice, MTLDeviceExt, MTLResourceOptions, MTLTensorDataType, MTLTensorDescriptor,
    MTLTensorExtents, MTLTensorUsage,
};

/// The device the tests run on.
fn device() -> Option<Retained<ProtocolObject<dyn MTLDevice>>> {
    <dyn MTLDevice>::system_default()
}

#[test]
fn the_shape_rules_are_arithmetic() {
    // A row of 32 floats is 128 bytes, so the outer stride is already the
    // alignment and nothing is padded.
    let shape = TensorShape::new(vec![32, 64], 4.0).expect("the shape");
    assert_eq!(shape.dims(), &[32, 64]);
    assert_eq!(shape.strides(), &[1, 32]);

    // A packed 4-bit element is half a byte, so 128 bytes is 256 elements
    // and a row of 32 elements must be padded out to that.
    let shape = TensorShape::new(vec![32, 32], 0.5).expect("the shape");
    assert_eq!(shape.strides(), &[1, 256]);

    // An extent that is not a multiple of 32 breaks the device's rule, and
    // the rule is stated here so the refusal has a reason.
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
fn the_device_accepts_a_tensor_the_rules_describe() {
    let Some(device) = device() else {
        eprintln!("no Metal device; the tensor bindings were not exercised");
        return;
    };
    let buffer = device
        .new_buffer(32 * 64 * 4, MTLResourceOptions::STORAGE_MODE_SHARED)
        .expect("a buffer");
    let shape = TensorShape::new(vec![32, 64], 4.0).expect("the shape");
    tensor_over_buffer(&buffer, MTLTensorDataType::Float32, &shape)
        .expect("the device accepts the shape the rules describe");
}

#[test]
fn the_device_refuses_a_tensor_that_breaks_the_rules() {
    let Some(device) = device() else {
        eprintln!("no Metal device; the tensor bindings were not exercised");
        return;
    };
    let buffer = device
        .new_buffer(32 * 64 * 4, MTLResourceOptions::STORAGE_MODE_SHARED)
        .expect("a buffer");

    // A zero extent is the first rule, and the device refuses it: the
    // dimension must be greater than zero.
    let descriptor = MTLTensorDescriptor::new();
    let extents = MTLTensorExtents::new_with_rank_values(2, Some(&[0, 64])).expect("the extents");
    descriptor.set_dimensions(&extents);
    let strides = MTLTensorExtents::new_with_rank_values(2, Some(&[1, 32])).expect("the strides");
    descriptor.set_strides(Some(&strides));
    descriptor.set_data_type(MTLTensorDataType::Float32);
    descriptor.set_usage(MTLTensorUsage::MACHINE_LEARNING | MTLTensorUsage::COMPUTE);
    let refused = buffer.new_tensor_with_descriptor_offset(&descriptor, 0);
    assert!(
        refused.is_err(),
        "the device accepted a tensor whose extent is zero"
    );

    // A ranked tensor over a buffer must carry strides, and the device
    // refuses one that does not.
    let descriptor = MTLTensorDescriptor::new();
    let extents = MTLTensorExtents::new_with_rank_values(2, Some(&[32, 64])).expect("the extents");
    descriptor.set_dimensions(&extents);
    descriptor.set_data_type(MTLTensorDataType::Float32);
    descriptor.set_usage(MTLTensorUsage::MACHINE_LEARNING | MTLTensorUsage::COMPUTE);
    let refused = buffer.new_tensor_with_descriptor_offset(&descriptor, 0);
    assert!(
        refused.is_err(),
        "the device accepted a tensor without strides"
    );
}

#[test]
fn the_device_says_whether_it_runs_the_tensor_operations() {
    let Some(device) = device() else {
        eprintln!("no Metal device; the tensor operations were not exercised");
        return;
    };
    let first = tensor_operations_probe(&device);
    let second = tensor_operations_probe(&device);
    match first {
        None => {
            println!(
                "this device does not run the Metal 4 tensor operations; the engine takes the shipped path"
            );
            assert_eq!(
                first, second,
                "the answer changed between two runs on the same device"
            );
        }
        Some(capability) => {
            println!(
                "this device runs the Metal 4 tensor operations to a reduction of {}; the product is {}",
                capability.max_depth, capability.product
            );
            // The operation's shallowest reduction is 32, so a device that
            // runs it at all runs it at least that deep.
            assert!(
                capability.max_depth >= 32,
                "the device ran the operation at a reduction of {}",
                capability.max_depth
            );
            assert!(capability.product.is_finite(), "the product is not finite");
            assert!(capability.product > 0.0, "the product is zero");
            // The operands hold ones, so the product is the reduction's
            // depth. Anything else means the arithmetic is wrong.
            assert_eq!(
                capability.product, capability.max_depth as f64,
                "the product is not the reduction's depth"
            );
            assert_eq!(
                first, second,
                "the answer changed between two runs on the same device"
            );
        }
    }
}
