//! The per-machine routing: which kernel each machine runs.
//!
//! # What the routing is
//!
//! A kernel runs on a device when two gates agree.
//!
//! The primary gate is the per-machine selection table, committed at
//! `crates/metal/kernels/machines.table`. It names the device architecture and
//! the Metal version of one machine, and the kernels that machine runs. The
//! table is policy, so it is committed by hand: no reading of a device can
//! decide which kernel a machine should run.
//!
//! The secondary gate is the kernel's own family sidecar. A sidecar's families
//! are of two kinds that bear on a routing. The architecture families name the
//! chip, and the Metal version families name the Metal version. A sidecar that
//! declares no family of a kind does not exclude the device on that kind.
//!
//! # Why the chip and the Metal version are both asked
//!
//! The Metal 4 tensor operations need the Metal version that carries them, and
//! only a chip with the matrix units can run them. A gate that asked one of
//! the two questions would let a device through on the strength of the other.
//! `llama.cpp` reads both as well: its device code takes the tensor path only
//! when the device reports `MTLGPUFamilyMetal4` and its name is one of the
//! chips that carry the matrix units.
//!
//! # The two machines
//!
//! The M5 Max reports the `apple10` architecture and the `metal4` version. It
//! is the machine the simdgroup-per-row kernel was measured on, and it is the
//! machine whose matrix units the tensor kernel needs. The table routes it to
//! both.
//!
//! The M2 Ultra reports the `apple8` architecture and the `metal4` version, read
//! off the machine by the R10d kit's probe. Its own A/B measured the
//! simdgroup-per-row kernel at 1.687x the shipped path on the decode's matmul
//! family, so the table routes it to the row kernel. It does not run the tensor
//! kernel: that library needs the Metal 4 matrix units, which the M2 Ultra
//! does not carry.

use metal::identity::GpuFamily;
use metal::metallib::{
    device_serves_kernel, kernel_families, kernel_serves_device, machine_section, machine_sections,
    machine_serves_kernel, ROW_KERNEL_STEM, TENSOR_KERNEL_STEM,
};

/// The M5 Max's architecture, read off the machine this round measures on.
const M5_ARCHITECTURE: &str = "apple10";

/// The M5 Max's Metal version.
const M5_METAL_VERSION: &str = "metal4";

/// The M2 Ultra's architecture, read off the machine by the R10d kit's probe.
const M2U_ARCHITECTURE: &str = "apple8";

/// The M2 Ultra's Metal version, read off the machine by the R10d kit's probe.
const M2U_METAL_VERSION: &str = "metal4";

/// Every architecture family the crate can name.
fn architectures() -> Vec<&'static str> {
    GpuFamily::ARCHITECTURES
        .iter()
        .map(|family| family.name())
        .collect()
}

#[test]
fn the_m5_max_is_routed_to_the_row_kernel_and_to_the_tensor_kernel() {
    assert!(
        device_serves_kernel(ROW_KERNEL_STEM, M5_ARCHITECTURE, M5_METAL_VERSION),
        "the table does not route the M5 Max to the simdgroup-per-row kernel"
    );
    assert!(
        device_serves_kernel(TENSOR_KERNEL_STEM, M5_ARCHITECTURE, M5_METAL_VERSION),
        "the table does not route the M5 Max to the tensor kernel"
    );
}

#[test]
fn the_m2_ultra_is_routed_to_the_row_kernel_and_not_to_the_tensor_kernel() {
    // The M2 Ultra's own A/B is the row kernel's routing: the row kernel is
    // faster there by 1.687x on the decode's matmul family. The tensor kernel
    // is not routed there: its library needs the Metal 4 matrix units, which
    // the M2 Ultra does not carry, and llama.cpp's own gate keeps it off that
    // path.
    assert!(
        device_serves_kernel(ROW_KERNEL_STEM, M2U_ARCHITECTURE, M2U_METAL_VERSION),
        "the table does not route the M2 Ultra to the simdgroup-per-row kernel, whose own A/B \
         measured 1.687x the shipped path on that machine's decode matmul family"
    );
    assert!(
        !device_serves_kernel(TENSOR_KERNEL_STEM, M2U_ARCHITECTURE, M2U_METAL_VERSION),
        "the table routes the M2 Ultra to the tensor kernel, whose library needs the Metal 4 \
         matrix units the M2 Ultra does not carry"
    );
}

#[test]
fn the_tensor_kernel_is_routed_to_the_m5_maxs_chip_alone() {
    // The tensor kernel's library needs the Metal 4 matrix units, and only the
    // M5 carries them. Every architecture the crate can name is tried, so the
    // claim does not rest on an architecture nobody has read off the device.
    assert!(device_serves_kernel(
        TENSOR_KERNEL_STEM,
        M5_ARCHITECTURE,
        M5_METAL_VERSION
    ));
    for architecture in architectures() {
        if architecture == M5_ARCHITECTURE {
            continue;
        }
        assert!(
            !device_serves_kernel(TENSOR_KERNEL_STEM, architecture, M5_METAL_VERSION),
            "the table routes the machine with the architecture {architecture} to the tensor \
             kernel, whose library needs the Metal 4 matrix units only the M5 carries"
        );
    }
}

#[test]
fn the_table_routes_a_machine_by_its_architecture_and_its_metal_version() {
    // Both facts are needed. A section that matched on one of them would route
    // a machine the other fact excludes.
    assert!(machine_serves_kernel(
        M5_ARCHITECTURE,
        M5_METAL_VERSION,
        ROW_KERNEL_STEM
    ));
    assert!(machine_serves_kernel(
        M2U_ARCHITECTURE,
        M2U_METAL_VERSION,
        ROW_KERNEL_STEM
    ));
    // The M2 Ultra's chip on a Metal 3 device matches no section, so it keeps
    // the shipped kernels.
    assert!(!machine_serves_kernel(
        M2U_ARCHITECTURE,
        "metal3",
        ROW_KERNEL_STEM
    ));
    // Apple9 on Metal 4 has an explicit safe section (row decode, no tensor).
    assert!(machine_serves_kernel(
        "apple9",
        M5_METAL_VERSION,
        ROW_KERNEL_STEM
    ));
    assert!(!machine_serves_kernel(
        "apple9",
        M5_METAL_VERSION,
        TENSOR_KERNEL_STEM
    ));
    // An architecture no section names matches no section, whichever Metal
    // version the device reports.
    assert!(!machine_serves_kernel(
        "apple7",
        M5_METAL_VERSION,
        ROW_KERNEL_STEM
    ));
}

#[test]
fn the_sidecar_is_the_secondary_gate() {
    // The tensor kernel's sidecar declares Metal 4 and Apple10/Apple11 so
    // non-Apple10 chips on Metal 4 and any chip on Metal 3 are excluded.
    assert!(kernel_serves_device(
        TENSOR_KERNEL_STEM,
        M5_ARCHITECTURE,
        M5_METAL_VERSION
    ));
    assert!(!kernel_serves_device(
        TENSOR_KERNEL_STEM,
        M5_ARCHITECTURE,
        "metal3"
    ));
    assert!(!kernel_serves_device(
        TENSOR_KERNEL_STEM,
        "apple9",
        M5_METAL_VERSION
    ));
    assert!(!kernel_serves_device(
        TENSOR_KERNEL_STEM,
        M2U_ARCHITECTURE,
        M2U_METAL_VERSION
    ));
    // The row kernel's sidecar declares the two Metal versions the round
    // measures on and no architecture, so it admits any chip on those versions.
    assert!(kernel_serves_device(
        ROW_KERNEL_STEM,
        M5_ARCHITECTURE,
        M5_METAL_VERSION
    ));
    assert!(kernel_serves_device(
        ROW_KERNEL_STEM,
        "apple9",
        M2U_METAL_VERSION
    ));
    // The shipped kernel's sidecar declares the architectures and no Metal
    // version, so it admits any Metal version on those chips.
    assert!(kernel_serves_device(
        "nn_linear",
        M5_ARCHITECTURE,
        M2U_METAL_VERSION
    ));
    // A chip the shipped kernel does not declare is excluded by the sidecar.
    assert!(!kernel_serves_device(
        "nn_linear",
        "apple1",
        M5_METAL_VERSION
    ));
}

#[test]
fn the_machine_table_names_only_kernels_the_tree_declares() {
    // A kernel the table routes to and the tree does not declare would be a
    // pipeline that cannot be built, so the table and the sidecars are checked
    // against each other.
    let sections = machine_sections();
    assert!(
        !sections.is_empty(),
        "the machine table names no machine, so it routes nothing"
    );
    let mut named = 0;
    for (architecture, metal_version, kernels) in &sections {
        assert!(
            !architecture.is_empty() && !metal_version.is_empty(),
            "a machine section names no architecture or no Metal version"
        );
        for kernel in kernels {
            named += 1;
            assert!(
                !kernel_families(kernel).is_empty(),
                "the machine table routes to the kernel {kernel}, and no sidecar declares it"
            );
        }
    }
    assert!(
        named > 0,
        "the machine table names no kernel, so it routes nothing"
    );
}

#[test]
fn the_machine_table_names_only_families_the_crate_can_name() {
    let names: Vec<&'static str> = GpuFamily::ASCENDING
        .iter()
        .map(|family| family.name())
        .collect();
    for (architecture, metal_version, _) in machine_sections() {
        for field in [architecture.as_str(), metal_version.as_str()] {
            assert!(
                names.contains(&field),
                "the machine table names the family {field}, and the crate cannot name it"
            );
        }
    }
}

/// The real device's identity, read off the device that will run the kernel.
#[cfg(feature = "device-tests")]
#[test]
fn the_device_reports_its_architecture_and_its_metal_version() {
    use metal::identity::GpuIdentity;
    use metal::nn::{Device, Q4_ROW_KERNEL};
    use mtl::MTLDevice;

    let device = Device::open(&[Q4_ROW_KERNEL]).expect("the default Metal device opens");
    let architecture = device
        .architecture()
        .expect("the device reported no architecture family");
    let metal_version = device
        .metal_version()
        .expect("the device reported no Metal version family");
    assert!(
        architecture.is_architecture(),
        "the architecture read is not an architecture family"
    );
    assert!(
        metal_version.is_metal_version(),
        "the Metal version read is not a Metal version family"
    );
    // The identity the pipeline key carries is the highest family the device
    // reports, and the two reads are cut from the same report.
    let metal_device = <dyn MTLDevice>::system_default().expect("no default Metal device");
    let identity =
        GpuIdentity::from_device(metal_device.as_ref()).expect("the device reported no GPU family");
    assert_eq!(identity.architecture(), Some(architecture));
    assert_eq!(identity.metal_version(), Some(metal_version));
    // The routing the device answers is the routing the plan resolved. The
    // plan was resolved when the device opened, and it is held for the life
    // of the process.
    let plan = device.routing();
    assert_eq!(
        device.supports_row_matmul(),
        plan.runs(ROW_KERNEL_STEM),
        "the device answers that it runs the simdgroup-per-row kernel differently from what the \
         routing plan resolved"
    );
    // The committed tables and the plan agree for a machine the table names.
    // A machine the table does not name is resolved by the fallback, and the
    // tables say nothing about it.
    if machine_section(architecture.name(), metal_version.name()).is_some() {
        assert_eq!(
            device.supports_row_matmul(),
            device_serves_kernel(ROW_KERNEL_STEM, architecture.name(), metal_version.name()),
            "the device answers that it runs the simdgroup-per-row kernel differently from what the \
             tables say about its architecture {} and its Metal version {}",
            architecture.name(),
            metal_version.name()
        );
    }
}
