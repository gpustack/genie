//! The routing lock: one resolution, resolved at startup, held for the life of
//! the process.
//!
//! # What the routing is
//!
//! The routing says which kernel file serves each family on this device. It
//! is resolved from two facts the device reports: the chip's own generation
//! and the Metal version the device runs.
//!
//! The resolution has two steps. A section of the per-machine selection table
//! whose architecture and Metal version are both the device's own names the
//! kernels that machine runs. A device no section names resolves by the
//! fallback instead: the newest kernel set its own Metal version supports.
//!
//! The plan is resolved once, when the device opens, and it is held for the
//! life of the process. Every request the process serves is routed the same
//! way.
//!
//! # What the pins hold
//!
//! - an unknown chip resolves to the newest set its Metal version supports,
//!   and not to the shipped kernels,
//! - a known chip resolves to its own section,
//! - the resolution happens once, and the requests do not resolve it again,
//! - the routing is over the device and not over the model.

use metal::identity::GpuFamily;
use metal::metallib::{
    HALF_MMA_KERNEL_STEM, ROW_KERNEL_STEM, SHIPPED_KERNEL_STEM, TENSOR_KERNEL_STEM,
};
use metal::routing::{self, DeviceFacts, RoutingOrigin, RoutingPlan, BLOCK_FAMILY, DECODE_FAMILY};

/// A device that is not this machine's.
///
/// The routing resolves over the two facts a device reports, so a device this
/// process does not have can be routed without one. The mock carries the
/// facts and nothing else, because the facts are all the routing reads.
struct MockDevice {
    architecture: Option<GpuFamily>,
    metal_version: Option<GpuFamily>,
}

impl MockDevice {
    /// A device that reports the chip and the Metal version.
    fn chip(architecture: GpuFamily, metal_version: GpuFamily) -> Self {
        Self {
            architecture: Some(architecture),
            metal_version: Some(metal_version),
        }
    }

    /// The facts the routing reads off the device.
    fn facts(&self) -> DeviceFacts {
        DeviceFacts {
            architecture: self.architecture,
            metal_version: self.metal_version,
        }
    }
}

/// The M5 Max's chip, read off the machine this round measures on.
const M5_ARCHITECTURE: GpuFamily = GpuFamily::Apple10;

/// The M2 Ultra's chip, read off the machine by the R10d kit's probe.
const M2U_ARCHITECTURE: GpuFamily = GpuFamily::Apple8;

/// The Metal version both of those machines report.
const METAL4: GpuFamily = GpuFamily::Metal4;

/// The Metal version a device on the older stack reports.
const METAL3: GpuFamily = GpuFamily::Metal3;

/// A chip the table names no section for.
///
/// The table names Apple10 (M5), Apple9 (M3/M4), and Apple8 (M2), so Apple7
/// (M1) is resolved by the fallback rather than by a table section.
const UNKNOWN_CHIP: GpuFamily = GpuFamily::Apple7;

#[test]
fn an_unknown_chip_resolves_to_the_newest_set_its_metal_version_supports() {
    // A non-Apple10 chip no section names, on Metal 4. The fallback takes the
    // newest kernel set that its architecture and Metal version both support:
    // the row kernel and half-MMA kernel, NEVER `nn_linear_tensor` (which
    // requires Apple10+ matrix units).
    let device = MockDevice::chip(UNKNOWN_CHIP, METAL4);
    let plan = RoutingPlan::resolve(device.facts()).expect("the routing resolves");

    assert_eq!(
        plan.origin(),
        RoutingOrigin::Fallback,
        "a chip the table does not name resolved by something other than the fallback"
    );
    assert_eq!(
        plan.kernel_for(DECODE_FAMILY),
        Some(ROW_KERNEL_STEM),
        "the fallback did not resolve the decode family to the row kernel"
    );
    assert_eq!(
        plan.kernel_for(BLOCK_FAMILY),
        Some(HALF_MMA_KERNEL_STEM),
        "the fallback did not resolve the block family to the half-MMA kernel"
    );
    assert_ne!(
        plan.kernel_for(BLOCK_FAMILY),
        Some(TENSOR_KERNEL_STEM),
        "a non-Apple10 chip must never fall back to the Apple10+ tensor kernel"
    );
    assert_ne!(
        plan.kernel_for(BLOCK_FAMILY),
        Some(SHIPPED_KERNEL_STEM),
        "the fallback resolved the block family to the shipped kernel, which is the conservative \
         choice the ruling refuses"
    );
}

#[test]
fn apple9_on_metal4_never_routes_to_tensor_kernel() {
    let device = MockDevice::chip(GpuFamily::Apple9, METAL4);
    let plan = RoutingPlan::resolve(device.facts()).expect("the routing resolves");
    assert_eq!(plan.origin(), RoutingOrigin::Table);
    assert_eq!(plan.kernel_for(DECODE_FAMILY), Some(ROW_KERNEL_STEM));
    assert_eq!(plan.kernel_for(BLOCK_FAMILY), Some(SHIPPED_KERNEL_STEM));
    assert!(!plan.runs(TENSOR_KERNEL_STEM));
}

#[test]
fn an_unknown_chip_on_the_older_stack_resolves_to_that_stack_s_set() {
    // The same unknown chip on Metal 3. The tensor kernel's sidecar names
    // Metal 4, so it does not run on a Metal 3 device, and the set the Metal
    // version supports is the row kernel alone.
    let device = MockDevice::chip(UNKNOWN_CHIP, METAL3);
    let plan = RoutingPlan::resolve(device.facts()).expect("the routing resolves");

    assert_eq!(
        plan.origin(),
        RoutingOrigin::Fallback,
        "a chip the table does not name resolved by something other than the fallback"
    );
    assert_eq!(
        plan.kernel_for(DECODE_FAMILY),
        Some(ROW_KERNEL_STEM),
        "the fallback did not resolve the decode family to the row kernel"
    );
    assert_eq!(
        plan.kernel_for(BLOCK_FAMILY),
        Some(SHIPPED_KERNEL_STEM),
        "the fallback resolved the block family to the tensor kernel, whose sidecar names Metal 4 \
         only, so it does not run on a Metal 3 device"
    );
}

#[test]
fn a_known_chip_resolves_to_its_own_section() {
    // The M2 Ultra's section names the row kernel and the half-operand
    // kernel, so its decode family runs the row kernel and its block family
    // runs the half-operand kernel: the section names it, and the kernel's
    // sidecar admits the machine's Metal version.
    let device = MockDevice::chip(M2U_ARCHITECTURE, METAL4);
    let plan = RoutingPlan::resolve(device.facts()).expect("the routing resolves");

    assert_eq!(
        plan.origin(),
        RoutingOrigin::Table,
        "a chip the table names resolved by something other than its own section"
    );
    assert_eq!(
        plan.kernel_for(DECODE_FAMILY),
        Some(ROW_KERNEL_STEM),
        "the M2 Ultra's section did not resolve the decode family to the row kernel"
    );
    assert_eq!(
        plan.kernel_for(BLOCK_FAMILY),
        Some(HALF_MMA_KERNEL_STEM),
        "the M2 Ultra's section did not resolve the block family to the half-operand kernel"
    );
}

#[test]
fn a_known_chip_resolves_to_the_kernel_its_section_names() {
    // The M5 Max's section names the row kernel and the tensor kernel, so its
    // two families resolve to the two of them.
    let device = MockDevice::chip(M5_ARCHITECTURE, METAL4);
    let plan = RoutingPlan::resolve(device.facts()).expect("the routing resolves");

    assert_eq!(
        plan.origin(),
        RoutingOrigin::Table,
        "a chip the table names resolved by something other than its own section"
    );
    assert_eq!(
        plan.kernel_for(DECODE_FAMILY),
        Some(ROW_KERNEL_STEM),
        "the M5 Max's section did not resolve the decode family to the row kernel"
    );
    assert_eq!(
        plan.kernel_for(BLOCK_FAMILY),
        Some(TENSOR_KERNEL_STEM),
        "the M5 Max's section did not resolve the block family to the tensor kernel"
    );
}

#[test]
fn the_routing_is_over_the_device_and_not_over_the_model() {
    // The same facts give the same plan, whichever order they are resolved
    // in and however many times. The routing reads two facts and nothing
    // else, so a model that arrives later cannot move it.
    let first = RoutingPlan::resolve(DeviceFacts::stated(M5_ARCHITECTURE, METAL4))
        .expect("the routing resolves");
    let second = RoutingPlan::resolve(DeviceFacts::stated(M5_ARCHITECTURE, METAL4))
        .expect("the routing resolves");
    assert_eq!(
        first, second,
        "two resolutions of the same facts gave two different plans"
    );
    assert_eq!(
        first.choices().len(),
        routing::families().len(),
        "the plan does not carry one choice per family"
    );
}

/// The routing is resolved once, and the requests do not resolve it again.
///
/// This is the lock's own pin. The device opens, the plan is resolved, and
/// every request reads the plan that was resolved.
#[cfg(feature = "device-tests")]
#[test]
fn the_routing_is_resolved_once_and_the_requests_do_not_resolve_it_again() {
    use metal::nn::Device;

    let device = Device::open(&[metal::nn::Q4_ROW_KERNEL]).expect("the default Metal device opens");

    let after_open = routing::resolution_count();
    assert_eq!(
        after_open, 1,
        "the routing was resolved {after_open} times while the device opened, and it is resolved \
         once for the life of the process"
    );

    // Sixteen requests. Each one asks the device which kernel serves a
    // family, which is what a request does when it routes a projection.
    for _ in 0..16 {
        let _ = device.supports_row_matmul();
        let _ = device.supports_tensor_matmul();
        let _ = device.routing().kernel_for(DECODE_FAMILY);
    }

    assert_eq!(
        routing::resolution_count(),
        after_open,
        "the routing was resolved again while the requests were served"
    );
}

/// The device answers with the plan it holds.
///
/// The device's answer and the plan's answer are the same answer, because the
/// device reads the plan and never resolves one of its own. Both of the
/// kernels are compiled, so the device's answer is the routing's answer and
/// not the pipeline set's.
#[cfg(feature = "device-tests")]
#[test]
fn the_device_answers_with_the_plan_it_holds() {
    use metal::nn::Device;

    let device = Device::open(&[metal::nn::Q4_ROW_KERNEL, metal::nn::Q4_TENSOR_KERNEL])
        .expect("the default Metal device opens");
    let plan = device.routing();

    assert_eq!(
        device.supports_row_matmul(),
        plan.runs(ROW_KERNEL_STEM),
        "the device answers that it runs the simdgroup-per-row kernel differently from what the \
         routing plan resolved"
    );
    assert_eq!(
        device.supports_tensor_matmul(),
        plan.runs(TENSOR_KERNEL_STEM),
        "the device answers that it runs the tensor kernel differently from what the routing plan \
         resolved"
    );
    assert_eq!(
        plan.architecture(),
        device.architecture(),
        "the plan resolved a different chip from the one the device reports"
    );
    assert_eq!(
        plan.metal_version(),
        device.metal_version(),
        "the plan resolved a different Metal version from the one the device reports"
    );
}
