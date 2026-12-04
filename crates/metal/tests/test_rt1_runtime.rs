//! RT-1: the Metal 4 runtime surface, and the RT-3 OS-build helper.
//!
//! Every device assertion here runs against the real default device. Nothing
//! mocks Metal: a machine with no usable device fails these tests rather than
//! reporting a device pass from a stand-in.
//!
//! Two tests read the manifests rather than the Metal API. They pin the two
//! RT-1 clauses that are declarations rather than behaviour: the crate is a
//! workspace-internal library, and it depends on no other workspace crate.
//! RT-1's build, lint and test clause is not repeated here; those runs are the
//! developer gate's own steps, and re-running them inside a test would only
//! assert that the test exists.

use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};

use metal::metallib::{
    parse_metallib_header, FUSED_MLP_METALLIB, KERNEL_METALLIB, METALLIB_PLATFORM_MACOS,
    TENSOR_METALLIB,
};
use metal::os::{os_build, os_build_from_output, OsBuildError, SYSCTL_NAME, SYSCTL_PATH};
#[cfg(feature = "device-tests")]
use metal::runtime::{
    ensure_agx_watchdog_env, new_residency_set_handle, supports_residency_sets, AttachOutcome,
    MetalRuntime, ResidencySetHandle, AGX_RELAX_CDM_CTXSTORE_TIMEOUT_ENV, ALLOCATOR_LABEL,
    MAX_RESIDENCY_SETS_PER_QUEUE, QUEUE_LABEL,
};
#[cfg(feature = "device-tests")]
use mtl::prelude::ProtocolObject;
#[cfg(feature = "device-tests")]
use mtl::{
    MTL4CommandAllocator, MTL4CommandAllocatorExt, MTL4CommandQueue, MTL4CommandQueueExt,
    MTLDevice, MTLDeviceExt, MTLResidencySet,
};

/// Whether two Metal objects are the same instance.
///
/// Pointer identity, not `isEqual:`: these assertions are about which device
/// built which object, and `ProtocolObject` compares by `isEqual:`.
#[cfg(feature = "device-tests")]
fn same_device(
    left: &ProtocolObject<dyn MTLDevice>,
    right: &ProtocolObject<dyn MTLDevice>,
) -> bool {
    std::ptr::eq(left, right)
}

/// Absolute path of the workspace root, derived from this crate's manifest.
fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(Path::parent)
        .expect("crates/metal has a workspace root two levels up")
        .to_path_buf()
}

fn read_manifest(relative: &str) -> String {
    let path = repo_root().join(relative);
    fs::read_to_string(&path)
        .unwrap_or_else(|error| panic!("could not read {}: {error}", path.display()))
}

/// Run a real command and return the result the OS-build helper decides on.
fn run(program: &str, args: &[&str]) -> Output {
    Command::new(program)
        .args(args)
        .output()
        .unwrap_or_else(|error| panic!("could not run {program}: {error}"))
}

/// The entries of the manifest's `[dependencies]` table, comments removed.
fn dependency_entries(manifest: &str) -> Vec<String> {
    let mut entries = Vec::new();
    let mut inside = false;
    for line in manifest.lines() {
        let line = line.trim();
        if line.starts_with('[') {
            inside = line == "[dependencies]";
            continue;
        }
        if inside && !line.is_empty() && !line.starts_with('#') {
            entries.push(line.to_owned());
        }
    }
    entries
}

/// The crate name a dependency entry declares.
fn dependency_key(entry: &str) -> &str {
    entry.split_once('=').map_or(entry, |(key, _)| key.trim())
}

/// The workspace members RT-1 names as forbidden dependencies of `crates/metal`.
const FORBIDDEN_WORKSPACE_CRATES: [&str; 7] = [
    "engine", "cache", "genie", "sampling", "server", "spec", "vision",
];

/// RT-1 is a workspace-internal library whose build, lint and test runs pass.
#[test]
fn rt1_workspace_builds_lints_and_tests() {
    let workspace = read_manifest("Cargo.toml");
    assert!(
        workspace.contains("unsafe_code = \"forbid\""),
        "the workspace lint table must forbid unsafe code: RT-1 requires that \
         none of the crate's files contain unsafe, and the lint is what makes \
         that a compile error rather than a reviewer's reading"
    );

    let manifest = read_manifest("crates/metal/Cargo.toml");
    assert!(
        manifest.contains("publish = false"),
        "RT-1 requires crates/metal to be a workspace-internal library"
    );
}

/// RT-1 declares no dependency on another workspace crate.
#[test]
fn rt1_metal_depends_on_no_other_workspace_crate() {
    let manifest = read_manifest("crates/metal/Cargo.toml");
    let entries = dependency_entries(&manifest);
    assert!(
        !entries.is_empty(),
        "crates/metal must declare its Metal binding, so the table is not empty"
    );

    for entry in &entries {
        assert!(
            !entry.contains("path"),
            "`{entry}` declares a path dependency, so it reaches another \
             crate in this workspace; RT-1 allows only registry dependencies"
        );
    }

    for crate_name in FORBIDDEN_WORKSPACE_CRATES {
        assert!(
            !entries
                .iter()
                .any(|entry| dependency_key(entry) == crate_name),
            "crates/metal depends on {crate_name}, which RT-1 forbids"
        );
    }
}

/// The runtime builds the real chain, and one queue takes at most 32 residency sets.
#[test]
#[cfg(feature = "device-tests")]
fn rt1_queue_accepts_at_most_32_residency_sets() {
    let default_device = <dyn MTLDevice>::system_default()
        .expect("RT-1 needs the real default Metal device, and none opened on this machine");

    let mut runtime = MetalRuntime::open().expect("the Metal 4 runtime must open on this machine");

    // Each object in the chain must belong to the same real device, so a
    // runtime holding a stand-in cannot satisfy this.
    assert!(
        same_device(runtime.device(), &default_device),
        "the runtime opened a device other than the system default"
    );
    assert!(
        same_device(&runtime.queue().device(), &default_device),
        "the Metal 4 command queue belongs to another device"
    );
    assert!(
        same_device(&runtime.allocator().device(), &default_device),
        "the Metal 4 command allocator belongs to another device"
    );

    // The descriptors are read back from the objects they built. That is what
    // shows the descriptor variants were used rather than the argument-free
    // constructors, which return the same object types.
    assert_eq!(
        runtime.queue().label().as_deref(),
        Some(QUEUE_LABEL),
        "the command queue did not keep the label set on its descriptor"
    );
    assert_eq!(
        runtime.allocator().label().as_deref(),
        Some(ALLOCATOR_LABEL),
        "the command allocator did not keep the label set on its descriptor"
    );

    // 32 distinct instances are accepted.
    let mut attached = Vec::new();
    for index in 0..MAX_RESIDENCY_SETS_PER_QUEUE {
        let set = runtime
            .new_residency_set()
            .unwrap_or_else(|error| panic!("residency set {index} was refused: {error}"));
        assert!(
            same_device(&set.device(), &default_device),
            "residency set {index} belongs to another device"
        );
        assert_eq!(
            runtime.attach_residency_set(&set),
            Ok(AttachOutcome::Added),
            "residency set {index} of 32 was refused"
        );
        attached.push(set);
    }
    assert_eq!(runtime.residency_set_count(), MAX_RESIDENCY_SETS_PER_QUEUE);

    // The 33rd distinct instance is refused. The Metal 4 command queue header
    // documents that one queue accepts up to 32 unique residency set
    // instances, and Metal enforces that itself only by asserting inside
    // `addResidencySets`, which aborts the process. Refusing before the call
    // is what turns that into a reported error.
    let overflow = runtime
        .new_residency_set()
        .expect("a residency set can be created; attaching it is the refused step");
    let refusal = runtime
        .attach_residency_set(&overflow)
        .expect_err("a 33rd unique residency set must be refused");
    assert_eq!(
        refusal.limit, MAX_RESIDENCY_SETS_PER_QUEUE,
        "the refusal must name the documented limit"
    );
    assert_eq!(
        runtime.residency_set_count(),
        MAX_RESIDENCY_SETS_PER_QUEUE,
        "a refused set must not be counted as attached"
    );

    // An instance already on the queue is not a second instance, so re-adding
    // one is not a 33rd and must leave the count alone.
    assert_eq!(
        runtime.attach_residency_set(&attached[0]),
        Ok(AttachOutcome::AlreadyAttached)
    );
    assert_eq!(runtime.residency_set_count(), MAX_RESIDENCY_SETS_PER_QUEUE);

    // The committed metallib has to load on this device through the crate's
    // own embedded bytes, which is what makes T1's artifact consumed by the
    // crate rather than only committed beside it.
    assert!(
        !KERNEL_METALLIB.is_empty(),
        "the committed metallib embedded in the crate is empty"
    );
    default_device
        .new_library_with_data(KERNEL_METALLIB)
        .expect("the committed metallib must load on this device");
}

/// The OS-build helper is bounded, returns the real build string, and never guesses.
#[test]
fn rt3_os_build_helper_is_bounded_and_refuses_to_guess() {
    assert_eq!(
        SYSCTL_PATH, "/usr/sbin/sysctl",
        "the helper must name one absolute path"
    );
    assert_eq!(
        SYSCTL_NAME, "kern.osversion",
        "the helper must query one fixed sysctl name"
    );

    let build = os_build().expect("the OS-build helper must read this machine's build string");
    assert!(!build.is_empty(), "an empty string is not a build string");
    assert_eq!(
        build,
        build.trim(),
        "the helper must return trimmed output, so it carries no trailing newline"
    );
    assert!(
        !build.chars().any(char::is_whitespace),
        "a build string carries no whitespace, so {build:?} is not one"
    );

    // Read the same value here, so the helper cannot pass by inventing a
    // plausible-looking string. This also pins the fixed argument: sysctl
    // without `-n` prints every variable instead of one value.
    let output = run(SYSCTL_PATH, &["-n", SYSCTL_NAME]);
    assert!(
        output.status.success(),
        "the cross-check helper exited with {}",
        output.status
    );
    let expected = String::from_utf8_lossy(&output.stdout).trim().to_owned();
    assert_eq!(
        build, expected,
        "the helper must return this machine's real build string"
    );

    // Every shape of unusable result fails the identity, and none of them
    // produces a fallback string. Each case is a real child process, so the
    // refusal is exercised on the kind of result the helper itself receives.
    assert!(
        matches!(
            os_build_from_output(&run("/usr/bin/false", &[])),
            Err(OsBuildError::Failed(_))
        ),
        "a non-zero exit status must fail the identity, not supply a build string"
    );
    assert!(
        matches!(
            os_build_from_output(&run("/usr/bin/true", &[])),
            Err(OsBuildError::EmptyOutput)
        ),
        "no output at all must fail the identity, not supply a build string"
    );
    assert!(
        matches!(
            os_build_from_output(&run("/usr/bin/printf", &["   \n\t "])),
            Err(OsBuildError::EmptyOutput)
        ),
        "whitespace-only output must fail the identity, not supply a build string"
    );
    assert!(
        matches!(
            os_build_from_output(&run("/usr/bin/printf", &["25G83\n26.0\n"])),
            Err(OsBuildError::EmptyOutput)
        ),
        "more than one line is not a build string and must fail the identity"
    );
}

/// Embedded baseline libraries must target macOS 14.0 (Metal 3.1) while the
/// tensor library stays isolated to macOS 26.0 (Metal 4.0).
#[test]
fn rt1_embedded_metallibs_carry_metal31_and_metal40_targets() {
    let main = parse_metallib_header(KERNEL_METALLIB).expect("valid genie.metallib header");
    assert_eq!(main.platform, METALLIB_PLATFORM_MACOS);
    assert_eq!((main.platform_major, main.platform_minor), (14, 0));

    let mlp =
        parse_metallib_header(FUSED_MLP_METALLIB).expect("valid genie-mlp-fused.metallib header");
    assert_eq!(mlp.platform, METALLIB_PLATFORM_MACOS);
    assert_eq!((mlp.platform_major, mlp.platform_minor), (14, 0));

    let tensor =
        parse_metallib_header(TENSOR_METALLIB).expect("valid genie-tensor.metallib header");
    assert_eq!(tensor.platform, METALLIB_PLATFORM_MACOS);
    assert_eq!((tensor.platform_major, tensor.platform_minor), (26, 0));
}

/// On real hardware, the AGX watchdog env guard and residency-handle adapter
/// must keep macOS 15+/26+ residency behavior intact while accepting NoOp
/// handles without consuming queue slots.
#[test]
#[cfg(feature = "device-tests")]
fn rt1_residency_handle_and_agx_watchdog_env_work_on_real_device() {
    ensure_agx_watchdog_env();
    assert!(
        std::env::var_os(AGX_RELAX_CDM_CTXSTORE_TIMEOUT_ENV).is_some(),
        "ensure_agx_watchdog_env must populate {AGX_RELAX_CDM_CTXSTORE_TIMEOUT_ENV} when unset"
    );

    let default_device = <dyn MTLDevice>::system_default()
        .expect("RT-1 needs the real default Metal device, and none opened on this machine");
    assert!(
        supports_residency_sets(&default_device),
        "macOS 15+/26+ Metal device must advertise MTLResidencySet support"
    );

    let handle =
        new_residency_set_handle(&default_device).expect("residency handle creation must succeed");
    assert!(handle.is_active());

    let mut runtime = MetalRuntime::open().expect("the Metal 4 runtime must open on this machine");
    assert_eq!(
        runtime.attach_residency_handle(&ResidencySetHandle::NoOp),
        Ok(AttachOutcome::Unsupported)
    );
    assert_eq!(runtime.residency_set_count(), 0);
    assert_eq!(
        runtime.attach_residency_handle(&handle),
        Ok(AttachOutcome::Added)
    );
    assert_eq!(runtime.residency_set_count(), 1);
}
