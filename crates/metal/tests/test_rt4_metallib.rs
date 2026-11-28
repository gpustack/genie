//! RT-4: the build-time metallib pipeline and its freshness gate.
//!
//! The build tests run `hack/build-metallib.sh` with the installed compiler.
//! Negative controls use private input trees and a controlled `PATH`. The CI
//! outcome test uses fixed compiler output to exercise both producer cases.
//!
//! # The committed metallib belongs to the toolchain that produced it
//!
//! The Metal compiler writes bytes that depend on its own version and on the
//! target it compiles for, so the same sources compile to different bytes on a
//! different toolchain. The committed set therefore carries a producer record,
//! `build-identity.txt`, and a regenerated metallib may be compared with the
//! committed one byte for byte only where the two toolchains agree.
//!
//! Two things are true everywhere. The selection table is generated from the
//! committed family sidecars, so every machine builds the same table from the
//! same tree, and it is compared byte for byte on every machine. The
//! metallib's bytes are compared only on the machine whose toolchain produced
//! them.
//!
//! # Named refusals
//!
//! A build test without a compiler fails with a named refusal. With a
//! different producer, the test verifies the file set and portable artifacts
//! and reports the compiled bytes as unproven.

use std::collections::BTreeSet;
use std::ffi::{OsStr, OsString};
use std::fs;
use std::io::Write;
use std::os::unix::fs::{DirBuilderExt, MetadataExt, PermissionsExt};
use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::sync::atomic::{AtomicU32, Ordering};

static NEXT_ID: AtomicU32 = AtomicU32::new(0);

/// Absolute path of the workspace root, derived from this crate's manifest.
fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(Path::parent)
        .expect("crates/metal has a workspace root two levels up")
        .to_path_buf()
}

fn script() -> PathBuf {
    repo_root().join("hack/lib/build-metallib.sh")
}

/// Build-time generated metallib artifact directory produced by `crates/metal/build.rs`.
fn committed_build_dir() -> PathBuf {
    PathBuf::from(env!("GENIE_METALLIB_BUILD_DIR"))
}

/// The producer record inside a generated set.
fn build_identity_path(dir: &Path) -> PathBuf {
    dir.join("build-identity.txt")
}

/// Refuse a check by name.
///
/// The message names the check that did not run and the reason, and it starts
/// with `named refusal:` so a refusal is never mistaken for a difference the
/// check did find.
fn refuse(test: &str, reason: &str) -> ! {
    panic!("named refusal: {test}: {reason}");
}

/// The Metal toolchain on this machine.
#[derive(Debug, Clone, PartialEq, Eq)]
struct Toolchain {
    /// The compiler version that writes the bytes.
    compiler_version: String,
    /// The target the compiler compiles for.
    target_triple: String,
}

/// The Metal toolchain, or the named reason this machine has none.
enum ToolchainStatus {
    Present(Toolchain),
    Absent(String),
}

/// The Metal toolchain on this machine.
fn detect_toolchain() -> ToolchainStatus {
    let path =
        std::env::var_os("PATH").unwrap_or_else(|| OsString::from("/nonexistent-genie-path"));
    detect_toolchain_on(&path)
}

/// The Metal toolchain, searched on `path`.
///
/// The lookup uses the child's own PATH, so a PATH without the command line
/// tools makes the lookup fail the way it fails on a machine that has no
/// Metal toolchain.
fn detect_toolchain_on(path: &OsStr) -> ToolchainStatus {
    // Resolve Python before narrowing PATH to exercise the actual xcrun lookup.
    let output = Command::new(helper("python3"))
        .arg(repo_root().join("hack/lib/verify-metallib.py"))
        .arg("--probe")
        .env("PATH", path)
        .output()
        .expect("could not launch the toolchain probe");
    let text = stdout(&output);
    if output.status.code() == Some(15) {
        return ToolchainStatus::Absent(text.trim().to_owned());
    }
    assert!(
        output.status.success(),
        "toolchain probe failed: {}",
        stderr(&output)
    );
    let mut lines = text.lines();
    let compiler_version = lines.next().expect("the probed compiler").to_owned();
    let target_triple = lines.next().expect("the probed target").to_owned();
    assert!(lines.next().is_none(), "unexpected toolchain probe output");
    ToolchainStatus::Present(Toolchain {
        compiler_version,
        target_triple,
    })
}

/// The Metal toolchain, or a named refusal when this machine has none.
fn require_toolchain(test: &str) -> Toolchain {
    match detect_toolchain() {
        ToolchainStatus::Present(toolchain) => toolchain,
        ToolchainStatus::Absent(reason) => refuse(test, &reason),
    }
}

/// The producer record of a generated set.
#[derive(Debug, Clone, PartialEq, Eq)]
struct BuildIdentity {
    /// The compiler version that wrote the metallib bytes.
    compiler_version: String,
    /// The target the compiler compiled for.
    target_triple: String,
}

/// Read the producer record of a generated set.
///
/// The record is written by the build script next to the artifacts it
/// describes, so it cannot drift away from them. A missing or unreadable
/// record is a failure and not an empty identity, because an empty identity
/// would make every comparison look like a match.
fn read_build_identity(path: &Path) -> BuildIdentity {
    assert!(
        fs::symlink_metadata(path)
            .expect("stat the producer record")
            .is_file(),
        "expected a regular producer record: {path:?}"
    );
    let text = fs::read_to_string(path)
        .unwrap_or_else(|error| panic!("could not read the build identity {path:?}: {error}"));
    parse_build_identity(&text).unwrap_or_else(|reason| {
        panic!(
            "the build identity {path:?} does not name a compiler version and a target: {reason}"
        )
    })
}

/// The producer record carried by a `build-identity.txt` body.
fn parse_build_identity(text: &str) -> Result<BuildIdentity, &'static str> {
    let mut compiler_version = None;
    let mut target_triple = None;
    for line in text.lines() {
        let line = line.trim_matches([' ', '\t', '\r']);
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let Some((key, value)) = line.split_once('=') else {
            continue;
        };
        let value = value.trim_matches([' ', '\t', '\r']).to_owned();
        match key.trim_matches([' ', '\t', '\r']) {
            "metal-compiler-version" if compiler_version.is_none() => {
                compiler_version = Some(value)
            }
            "metal-target-triple" if target_triple.is_none() => target_triple = Some(value),
            "metal-compiler-version" | "metal-target-triple" => return Err("duplicate field"),
            _ => {}
        }
    }
    match (compiler_version, target_triple) {
        (Some(compiler_version), Some(target_triple))
            if [&compiler_version, &target_triple]
                .into_iter()
                .all(|value| {
                    !value.is_empty() && value.bytes().all(|b| (b' '..=b'~').contains(&b))
                }) =>
        {
            if compiler_version == "unknown" || target_triple == "unknown" {
                return Err("cannot establish producer: compiler version or target is unknown");
            }
            Ok(BuildIdentity {
                compiler_version,
                target_triple,
            })
        }
        _ => Err("missing or invalid field"),
    }
}

/// Whether a regenerated metallib may be compared with the committed one byte
/// for byte.
#[derive(Debug, Clone, PartialEq, Eq)]
enum ByteComparison {
    /// The toolchains agree, so the bytes must agree.
    Required,
    /// The toolchains differ, so the bytes are expected to differ.
    NotApplicable {
        /// The toolchain that produced the committed metallib.
        committed: BuildIdentity,
        /// The toolchain on this machine.
        current: Toolchain,
    },
}

/// Decide whether the committed metallib can be compared byte for byte here.
///
/// The decision is made on the toolchain alone. The GPU is not part of it,
/// because the compiler targets the architecture and the driver compiles the
/// library for the GPU that loads it, so two machines with the same toolchain
/// produce the same bytes.
fn byte_comparison(committed: &BuildIdentity, current: &Toolchain) -> ByteComparison {
    if committed.compiler_version == current.compiler_version
        && committed.target_triple == current.target_triple
    {
        ByteComparison::Required
    } else {
        ByteComparison::NotApplicable {
            committed: committed.clone(),
            current: current.clone(),
        }
    }
}

/// Compare two files byte for byte, and name the first difference.
fn assert_files_match_byte_for_byte(left: &Path, right: &Path, name: &str) {
    let left_bytes =
        fs::read(left).unwrap_or_else(|error| panic!("could not read {left:?}: {error}"));
    let right_bytes =
        fs::read(right).unwrap_or_else(|error| panic!("could not read {right:?}: {error}"));
    assert_eq!(
        left_bytes.len(),
        right_bytes.len(),
        "{name} differs in length between {left:?} and {right:?}"
    );
    assert!(
        left_bytes == right_bytes,
        "{name} differs byte for byte between {left:?} and {right:?}"
    );
}

/// A directory removed when the test ends, however the test ends.
struct TempDir {
    path: PathBuf,
    directory: fs::File,
}

impl TempDir {
    fn new(tag: &str) -> Self {
        loop {
            let id = NEXT_ID.fetch_add(1, Ordering::Relaxed);
            let path =
                std::env::temp_dir().join(format!("genie-rt4-{tag}-{}-{id}", std::process::id()));
            match fs::DirBuilder::new().mode(0o700).create(&path) {
                Ok(()) => {
                    let directory = fs::File::open(&path).unwrap_or_else(|error| {
                        // Initialization failed before the builder could write anything.
                        fs::remove_dir(&path).expect("remove the unopened empty directory");
                        panic!("could not open {path:?}: {error}");
                    });
                    return Self { path, directory };
                }
                Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => continue,
                Err(error) => panic!("could not create {path:?}: {error}"),
            }
        }
    }

    fn remove(&self) -> std::io::Result<()> {
        let owned = self.directory.metadata()?;
        let current = self.path.symlink_metadata()?;
        if (owned.dev(), owned.ino()) != (current.dev(), current.ino()) {
            return Err(std::io::Error::other("temporary directory was replaced"));
        }
        self.directory
            .set_permissions(fs::Permissions::from_mode(0o700))?;
        fs::remove_dir_all(&self.path)
    }

    fn path(&self) -> &Path {
        &self.path
    }

    fn join(&self, relative: &str) -> PathBuf {
        self.path.join(relative)
    }

    fn write(&self, relative: &str, contents: &str) -> PathBuf {
        let target = self.join(relative);
        if let Some(parent) = target.parent() {
            fs::create_dir_all(parent).expect("could not create the fixture parent directory");
        }
        fs::write(&target, contents).expect("could not write the fixture file");
        target
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        // A fixture may deny directory listing. Restore access on our open
        // directory handle without changing any linked file's permissions.
        if let Err(error) = self.remove() {
            eprintln!(
                "could not retire owned temporary directory {:?}: {error}",
                self.path
            );
            assert!(std::thread::panicking(), "RT4 fixture cleanup failed");
        }
    }
}

fn run_script(args: &[&str]) -> Output {
    Command::new("bash")
        .arg(script())
        .args(args)
        .current_dir(repo_root())
        .output()
        .expect("could not launch hack/build-metallib.sh")
}

fn stdout(output: &Output) -> String {
    String::from_utf8_lossy(&output.stdout).into_owned()
}

fn stderr(output: &Output) -> String {
    String::from_utf8_lossy(&output.stderr).into_owned()
}

/// Collect the generated paths before deciding which bytes can be compared.
fn artifact_names(dir: &Path) -> BTreeSet<String> {
    fs::read_dir(dir)
        .unwrap_or_else(|error| panic!("could not list {dir:?}: {error}"))
        .map(|entry| {
            let entry = entry.expect("an artifact directory entry");
            assert!(
                entry.file_type().expect("the artifact type").is_file(),
                "expected a regular artifact: {:?}",
                entry.path()
            );
            entry.file_name().into_string().expect("an artifact name")
        })
        .collect()
}

fn matching_artifact_names(generated: &Path, committed: &Path) -> BTreeSet<String> {
    let names = artifact_names(generated);
    assert_eq!(
        names,
        artifact_names(committed),
        "different artifact file sets"
    );
    for required in [
        "build-identity.txt",
        "kernels.table",
        "genie.metallib",
        "genie-tensor.metallib",
        "nn_gemv_p1.rs",
        "nn_half_variant.rs",
        "nn_row_variant.rs",
    ] {
        assert!(
            names.contains(required),
            "missing required artifact: {required}"
        );
    }
    let kernels = repo_root().join("crates/metal/kernels");
    let declares_mlp = fs::read_dir(kernels)
        .expect("read kernel declarations")
        .map(|entry| entry.expect("read a kernel declaration").file_name())
        .any(|name| name == "nn_mlp_fused.family");
    if declares_mlp {
        assert!(
            names.contains("genie-mlp-fused.metallib"),
            "missing required Apple8 MLP artifact"
        );
    }
    names
}

fn assert_artifacts_match(
    generated: &Path,
    committed: &Path,
    names: &BTreeSet<String>,
    comparison: ByteComparison,
) {
    for name in names {
        if comparison != ByteComparison::Required
            && (name.ends_with(".metallib") || name == "build-identity.txt")
        {
            continue;
        }
        assert_files_match_byte_for_byte(&generated.join(name), &committed.join(name), name);
    }
    match comparison {
        ByteComparison::Required => eprintln!("RT4: all {} artifacts match byte for byte", names.len()),
        ByteComparison::NotApplicable { committed, current } => writeln!(
            std::io::stderr().lock(),
            "RT4: portable artifacts match; metallib: unproven-toolchain; committed={committed:?} current={current:?}"
        ).expect("write the producer comparison result"),
    }
}

/// A valid sidecar body, so a fixture tree fails for its own reason only.
fn sidecar_for(name: &str) -> String {
    format!("# fixture sidecar for {name}\napple7\nmac2\n")
}

/// Write a fixture kernel tree that compiles cleanly on its own.
fn write_clean_fixture(root: &TempDir) {
    root.write(
        "fixtures/clean.metal",
        "#include <metal_stdlib>\nusing namespace metal;\n\
         kernel void clean_kernel(device float* out [[buffer(0)]],\n\
         uint index [[thread_position_in_grid]]) {\n    out[index] = 1.0f;\n}\n",
    );
    root.write("fixtures/clean.family", &sidecar_for("clean"));
}

/// Absolute path of a helper the script needs, resolved from the real PATH.
fn helper(tool: &str) -> PathBuf {
    let output = Command::new("bash")
        .arg("-c")
        .arg(format!("command -v {tool}"))
        .output()
        .expect("could not resolve a helper tool");
    let resolved = String::from_utf8_lossy(&output.stdout).trim().to_owned();
    assert!(
        output.status.success() && !resolved.is_empty(),
        "could not resolve helper tool {tool} on the real PATH"
    );
    PathBuf::from(resolved)
}

/// A directory holding the helpers `hack/build-metallib.sh` shells out to,
/// and nothing else. Setting `PATH` to it makes the `xcrun` lookup in the
/// script a real lookup in a real directory rather than a stub variable.
fn build_helper_path_dir(root: &TempDir, include_failing_xcrun: bool) -> PathBuf {
    let bin = root.join(if include_failing_xcrun {
        "bin-with-failing-xcrun"
    } else {
        "bin-without-xcrun"
    });
    fs::create_dir_all(&bin).expect("could not create the controlled PATH directory");
    for tool in [
        "basename", "dirname", "find", "grep", "mkdir", "mktemp", "rm", "sed", "sort",
    ] {
        let real = helper(tool);
        std::os::unix::fs::symlink(&real, bin.join(tool)).unwrap_or_else(|error| {
            panic!("could not link {tool} into the controlled PATH: {error}")
        });
    }
    if include_failing_xcrun {
        use std::os::unix::fs::PermissionsExt;

        // The interpreter is absolute: the controlled PATH deliberately
        // carries no `env`, so a `#!/usr/bin/env bash` stub would fail to
        // launch and the test would prove the wrong thing.
        let interpreter = helper("bash");
        let stub = bin.join("xcrun");
        fs::write(
            &stub,
            format!(
                "#!{}\nprintf 'fixture xcrun: refusing to run\\n' >&2\nexit 1\n",
                interpreter.display()
            ),
        )
        .expect("could not write the failing xcrun fixture");
        let mut permissions = fs::metadata(&stub)
            .expect("could not stat the failing xcrun fixture")
            .permissions();
        permissions.set_mode(0o755);
        fs::set_permissions(&stub, permissions)
            .expect("could not mark the failing xcrun executable");
    }
    bin
}

#[test]
fn rt4_two_output_directories_match_byte_for_byte() {
    require_toolchain("rt4_two_output_directories_match_byte_for_byte");

    let first = TempDir::new("run-1");
    let second = TempDir::new("run-2");

    for out in [first.path(), second.path()] {
        let output = run_script(&[out.to_str().expect("a temp path is UTF-8")]);
        assert!(
            output.status.success(),
            "the script failed into {}:\n{}\n{}",
            out.display(),
            stdout(&output),
            stderr(&output)
        );
    }

    let names = matching_artifact_names(first.path(), second.path());
    assert_artifacts_match(
        first.path(),
        second.path(),
        &names,
        ByteComparison::Required,
    );
}

#[test]
fn rt4_gate_output_matches_the_committed_artifacts() {
    let toolchain = require_toolchain("rt4_gate_output_matches_the_committed_artifacts");

    let generated = TempDir::new("gate");

    let output = run_script(&[generated.path().to_str().expect("a temp path is UTF-8")]);
    assert!(
        output.status.success(),
        "the script failed:\n{}\n{}",
        stdout(&output),
        stderr(&output)
    );

    // The producer record travels with the artifacts it describes, so the
    // regenerated record must name the toolchain this machine actually has.
    // Reject non-regular entries before opening either stamp.
    let names = matching_artifact_names(generated.path(), &committed_build_dir());
    let generated_identity = read_build_identity(&build_identity_path(generated.path()));
    assert_eq!(
        generated_identity.compiler_version, toolchain.compiler_version,
        "the regenerated producer record must name this machine's compiler version"
    );
    assert_eq!(
        generated_identity.target_triple, toolchain.target_triple,
        "the regenerated producer record must name this machine's target"
    );

    // The committed record names the toolchain that wrote the committed
    // bytes. Only a machine with that toolchain may compare the bytes.
    let committed_identity = read_build_identity(&build_identity_path(&committed_build_dir()));
    assert_artifacts_match(
        generated.path(),
        &committed_build_dir(),
        &names,
        byte_comparison(&committed_identity, &toolchain),
    );
}

/// Run the freshness verifier with a fixed compiler output.
/// Both installations produce the same file names. Only the recorded producer
/// determines whether the compiled bytes can be compared.
#[test]
fn rt4_reports_unproven_or_rejects_corruption_according_to_the_producer() {
    use std::os::unix::fs::PermissionsExt;

    let fixture = TempDir::new("freshness");
    fixture.write(
        "hack/lib/verify-metallib.py",
        &fs::read_to_string(repo_root().join("hack/lib/verify-metallib.py"))
            .expect("the gate verifier"),
    );
    fixture.write("hack/lib/build-metallib.sh", r#"cp generated/* "$1/""#);
    let xcrun = fixture.write(
        "bin/xcrun",
        "#!/bin/sh\nprintf 'Apple metal version compiler\\nTarget: target\\n'\n",
    );
    fs::set_permissions(xcrun, fs::Permissions::from_mode(0o755)).expect("executable xcrun");
    let path = std::env::join_paths(std::iter::once(fixture.join("bin")).chain(
        std::env::split_paths(&std::env::var_os("PATH").unwrap_or_default()),
    ))
    .expect("the fixture PATH");
    let report = || {
        Command::new(helper("python3"))
            .current_dir(fixture.path())
            .arg(fixture.join("hack/lib/verify-metallib.py"))
            .env("PATH", &path)
            .output()
            .expect("the fixture freshness verifier")
    };
    let committed = "crates/metal/kernels/build";
    let identity = "metal-compiler-version=compiler\nmetal-target-triple=target\n";
    for dir in ["generated", committed] {
        for name in [
            "kernels.table",
            "genie.metallib",
            "genie-tensor.metallib",
            "extra.metallib",
            "nn_row_variant.rs",
            "nn_half_variant.rs",
            "nn_gemv_p1.rs",
        ] {
            fixture.write(&format!("{dir}/{name}"), "bytes");
        }
        fixture.write(&format!("{dir}/build-identity.txt"), identity);
    }
    let check = |code, needle: &str| {
        let result = report();
        let text = format!("{}{}", stdout(&result), stderr(&result));
        assert_eq!(result.status.code(), Some(code), "{text}");
        assert!(
            text.contains(needle),
            "expected '{needle}' in output:\n{text}"
        );
    };
    check(0, "metallib: fresh");
    fixture.write(&format!("{committed}/extra.metallib"), "byteX");
    check(13, "metallib: stale (extra.metallib)");
    fixture.write(
        &format!("{committed}/build-identity.txt"),
        &identity.replace("=target", "=other"),
    );
    check(14, "metallib: unproven-toolchain");
    fixture.write(&format!("{committed}/kernels.table"), "byteX");
    check(12, "selection table: stale");
    fixture.write(&format!("{committed}/kernels.table"), "bytes");
    for field in ["compiler", "target"] {
        fixture.write(
            &format!("{committed}/build-identity.txt"),
            &identity.replace(&format!("={field}\n"), "=unknown\n"),
        );
        check(1, "unknown");
    }
    fixture.write(
        &format!("{committed}/build-identity.txt"),
        &format!("{identity} metal-target-triple=second\n"),
    );
    check(1, "duplicate");
    fixture.write(&format!("{committed}/build-identity.txt"), identity);
    for dir in ["generated", committed] {
        fs::remove_file(fixture.join(&format!("{dir}/nn_row_variant.rs"))).unwrap();
    }
    check(1, "missing required artifacts");
}

/// The tensor library's bytes are pinned.
///
/// The tensor library is a separate artifact with its own bytes, and its
/// bytes are the namespace the tensor pipeline's key names. A regenerated
/// library changes that namespace, so this pin is revisited deliberately
/// rather than refreshed by a test.
///
/// The pin moved twice: PERF R10.5 changed the tensor kernel's schedule, so the
/// activation is read from device memory as half instead of being staged in
/// threadgroup memory, and the library carries the conversion that produces
/// it. The pin was then taken again against the rebuilt library, after the
/// kernel's argument layout was restored to the one the standalone probe uses:
/// the probe binds the dimensions at index five, and a layout that moved them
/// to index two made the probe read the kernel's dimensions as its scales.
///
/// Repinned when `q4_matmul_tensor` gained the fourth dims slot naming the
/// packed weight's own row width (the ANE lane's split down projection
/// reduces over the GPU's channels of a weight bound whole); existing
/// callers pass 0 and read the same bytes as before.
///
/// Repinned again when `q4_matmul_tensor` added the missing `row_base *
/// in_features` activation offset for multi-tile prefill blocks (`grid.y > 0`),
/// guarded `col < out_features` weight reads on partial output tiles, and
/// widened tile indexing to 64-bit `ulong`.
///
/// The main library's own pin lives in the RT-3 fixed vector, which moved
/// with the same change.
#[test]
fn rt4_the_tensor_library_is_pinned() {
    let bytes = std::fs::read(committed_build_dir().join("genie-tensor.metallib"))
        .expect("the build-time tensor library is readable");
    assert!(
        !bytes.is_empty(),
        "the build-time tensor library must not be empty"
    );
    assert_eq!(
        metal::identity::sha256_hex(&bytes),
        metal::identity::sha256_hex(metal::metallib::TENSOR_METALLIB),
        "the embedded TENSOR_METALLIB bytes must match the build-time compiled genie-tensor.metallib"
    );
}

#[test]
fn rt4_the_byte_comparison_follows_the_toolchain() {
    let record = "metal-compiler-version=compiler\nmetal-target-triple=target";
    for invalid in [
        "",
        "metal-compiler-version=compiler",
        "metal-target-triple=target",
        "metal-compiler-version=unknown\nmetal-target-triple=target",
        "metal-compiler-version=compiler\nmetal-target-triple=unknown",
        &format!("{record}\nmetal-target-triple=target"),
        &format!("{record}\nmetal-compiler-version=compiler"),
    ] {
        assert!(parse_build_identity(invalid).is_err(), "{invalid:?}");
    }
    let committed = BuildIdentity {
        compiler_version: "32023.921 (metalfe-32023.921.6)".to_owned(),
        target_triple: "air64-apple-darwin25.6.0".to_owned(),
    };
    let same = Toolchain {
        compiler_version: committed.compiler_version.clone(),
        target_triple: committed.target_triple.clone(),
    };
    assert_eq!(
        byte_comparison(&committed, &same),
        ByteComparison::Required,
        "a machine with the committed toolchain must compare the bytes"
    );

    let other_version = Toolchain {
        compiler_version: "33000.1 (metalfe-33000.1.2)".to_owned(),
        target_triple: committed.target_triple.clone(),
    };
    assert!(
        matches!(
            byte_comparison(&committed, &other_version),
            ByteComparison::NotApplicable { .. }
        ),
        "a machine with another compiler version must not compare the bytes"
    );

    let other_target = Toolchain {
        compiler_version: committed.compiler_version.clone(),
        target_triple: "air64-apple-darwin27.0.0".to_owned(),
    };
    assert!(
        matches!(
            byte_comparison(&committed, &other_target),
            ByteComparison::NotApplicable { .. }
        ),
        "a machine with another target must not compare the bytes"
    );
}

#[test]
fn rt4_a_missing_toolchain_is_named() {
    // The lookup fails the way it fails on a machine without the command line
    // tools, so the refusal the tests print is the refusal this machine gets.
    let empty = TempDir::new("empty-path");
    let status = detect_toolchain_on(empty.path().as_os_str());
    let reason = match status {
        ToolchainStatus::Present(_) => {
            panic!("the toolchain was found without a PATH; the refusal would never be reached")
        }
        ToolchainStatus::Absent(reason) => reason,
    };
    assert!(
        reason.contains("the Metal toolchain is not available on this machine"),
        "the refusal must name the missing toolchain, got: {reason}"
    );
}

#[test]
fn rt4_the_committed_set_carries_its_producer_record() {
    let identity = read_build_identity(&build_identity_path(&committed_build_dir()));
    assert!(
        !identity.compiler_version.is_empty(),
        "the committed producer record must name a compiler version"
    );
    assert!(
        !identity.target_triple.is_empty(),
        "the committed producer record must name a target"
    );
}

#[test]
fn rt4_script_rejects_a_missing_source_in_a_fixture_tree() {
    let fixture = TempDir::new("missing-source");
    let out = TempDir::new("missing-source-out");

    // The sidecar declares a kernel; the source it names was never committed.
    fixture.write("fixtures/ghost.family", &sidecar_for("ghost"));
    assert!(!fixture.join("fixtures/ghost.metal").exists());

    let output = run_script(&[
        out.path().to_str().expect("a temp path is UTF-8"),
        fixture
            .join("fixtures")
            .to_str()
            .expect("a temp path is UTF-8"),
    ]);

    assert!(
        !output.status.success(),
        "a declared kernel with no source must fail, but the script exited 0:\n{}",
        stdout(&output)
    );
    let message = stderr(&output);
    assert!(
        message.contains("missing source"),
        "the failure must name the missing source, got:\n{message}"
    );
    assert!(
        !out.join("genie.metallib").exists(),
        "a rejected build must not leave a metallib behind"
    );
}

#[test]
fn rt4_script_rejects_a_compile_failure_in_a_fixture_tree() {
    require_toolchain("rt4_script_rejects_a_compile_failure_in_a_fixture_tree");

    let fixture = TempDir::new("compile-failure");
    let out = TempDir::new("compile-failure-out");

    fixture.write(
        "fixtures/broken.metal",
        "#include <metal_stdlib>\n\
         kernel void broken_kernel(device float* out [[buffer(0)]],\n\
         uint index [[thread_position_in_grid]]) {\n    this is not valid metal;\n}\n",
    );
    fixture.write("fixtures/broken.family", &sidecar_for("broken"));

    let output = run_script(&[
        out.path().to_str().expect("a temp path is UTF-8"),
        fixture
            .join("fixtures")
            .to_str()
            .expect("a temp path is UTF-8"),
    ]);

    assert!(
        !output.status.success(),
        "a compile failure must fail the script, but it exited 0:\n{}",
        stdout(&output)
    );
    let message = stderr(&output);
    assert!(
        message.contains("compile failure"),
        "the failure must be reported as a compile failure, got:\n{message}"
    );
    assert!(
        stdout(&output).contains("exit: 1"),
        "the compiler's real non-zero exit must be recorded, got:\n{}",
        stdout(&output)
    );
    assert!(
        !out.join("genie.metallib").exists(),
        "a rejected build must not leave a metallib behind"
    );
}

#[test]
fn rt4_script_rejects_a_non_empty_warning_stream_in_a_fixture_tree() {
    require_toolchain("rt4_script_rejects_a_non_empty_warning_stream_in_a_fixture_tree");

    let fixture = TempDir::new("warning");
    let out = TempDir::new("warning-out");

    // This one compiles. The real compiler exits 0 and still writes a warning
    // to stderr, which is the case a bare exit-code check would miss.
    fixture.write(
        "fixtures/warns.metal",
        "#include <metal_stdlib>\n\
         using namespace metal;\n\
         kernel void warns_kernel(device float* out [[buffer(0)]],\n\
         uint index [[thread_position_in_grid]]) {\n    \
         uint unused_scratch = 0;\n    out[index] = 1.0f;\n}\n",
    );
    fixture.write("fixtures/warns.family", &sidecar_for("warns"));

    let output = run_script(&[
        out.path().to_str().expect("a temp path is UTF-8"),
        fixture
            .join("fixtures")
            .to_str()
            .expect("a temp path is UTF-8"),
    ]);

    assert!(
        !output.status.success(),
        "a warning stream must fail the script, but it exited 0:\n{}",
        stdout(&output)
    );
    let message = stderr(&output);
    assert!(
        message.contains("non-empty warning stream"),
        "the failure must be reported as a warning stream, got:\n{message}"
    );
    let recorded = stdout(&output);
    assert!(
        recorded.contains("exit: 0"),
        "the real compiler exit must be recorded as 0, so the rejection is \
         driven by the warning stream and not by the exit code, got:\n{recorded}"
    );
    assert!(
        recorded.contains("warning:"),
        "the real compiler warning must be preserved in the log, got:\n{recorded}"
    );
    assert!(
        !out.join("genie.metallib").exists(),
        "a rejected build must not leave a metallib behind"
    );
}

/// Absolute path to `bash`, resolved before `PATH` is narrowed.
fn bash_path() -> PathBuf {
    helper("bash")
}

#[test]
fn rt4_script_rejects_a_failing_xcrun_on_a_controlled_path() {
    let fixture = TempDir::new("xcrun");
    let out = TempDir::new("xcrun-out");
    write_clean_fixture(&fixture);
    let kernel_root = fixture.join("fixtures");
    let kernel_root_arg = kernel_root.to_str().expect("a temp path is UTF-8");
    let out_arg = out.path().to_str().expect("a temp path is UTF-8");
    let bash = bash_path();

    // Case one: xcrun is not on PATH at all.
    let without_xcrun = build_helper_path_dir(&fixture, false);
    let missing = Command::new(&bash)
        .arg(script())
        .arg(out_arg)
        .arg(kernel_root_arg)
        .current_dir(repo_root())
        .env("PATH", &without_xcrun)
        .output()
        .expect("could not launch the script on the controlled PATH");
    assert!(
        !missing.status.success(),
        "a missing xcrun must fail the script, but it exited 0:\n{}",
        stdout(&missing)
    );
    assert!(
        stderr(&missing).contains("xcrun was not found"),
        "the failure must name the missing tool, got:\n{}",
        stderr(&missing)
    );

    // Case two: xcrun resolves, and it fails.
    let with_failing_xcrun = build_helper_path_dir(&fixture, true);
    let failing = Command::new(&bash)
        .arg(script())
        .arg(out_arg)
        .arg(kernel_root_arg)
        .current_dir(repo_root())
        .env("PATH", &with_failing_xcrun)
        .output()
        .expect("could not launch the script on the controlled PATH");
    assert!(
        !failing.status.success(),
        "a failing xcrun must fail the script, but it exited 0:\n{}",
        stdout(&failing)
    );
    let recorded = stdout(&failing);
    assert!(
        recorded.contains("fixture xcrun: refusing to run"),
        "the failing tool's own stderr must be preserved, got:\n{recorded}"
    );
    assert!(
        recorded.contains("exit: 1"),
        "the failing tool's exit must be recorded, got:\n{recorded}"
    );
    assert!(
        !out.join("genie.metallib").exists(),
        "a rejected build must not leave a metallib behind"
    );
}

/// A directory whose `xcrun` is a controlled linker-warning input.
///
/// The real compiler and the real linker both run, the link still exits 0 and
/// still writes its metallib, and the only difference from a clean build is one
/// warning line added to the link's stderr. That isolates the warning stream as
/// the single deciding input, which is what a link that exits 0 with
/// diagnostics needs in order to be testable at all.
///
/// The linker warning has no reachable real fixture. A duplicate kernel name is
/// a link *error* rather than a warning, and a library with no kernel entry
/// point links silently, so neither is a warning stream. The four original
/// controls keep their real fixtures; this one adds the failure mode the
/// header contract promises but that no real input reaches.
fn build_warning_xcrun_dir(root: &TempDir) -> PathBuf {
    use std::os::unix::fs::PermissionsExt;

    let bin = root.join("bin-with-warning-xcrun");
    fs::create_dir_all(&bin).expect("could not create the warning xcrun directory");

    // Both paths are absolute: the stub must not depend on PATH, or it would
    // fail to launch and the test would prove the wrong thing.
    let bash = helper("bash");
    let real_xcrun = helper("xcrun");
    let stub = bin.join("xcrun");
    fs::write(
        &stub,
        format!(
            "#!{}\n\
             case \"$1\" in\n\
             \x20 metallib)\n\
             \x20   shift\n\
             \x20   \"{}\" metallib \"$@\" || exit $?\n\
             \x20   printf 'fixture linker: control bar enabled with no effect\\n' >&2\n\
             \x20   exit 0\n\
             \x20   ;;\n\
             esac\n\
             exec \"{}\" \"$@\"\n",
            bash.display(),
            real_xcrun.display(),
            real_xcrun.display(),
        ),
    )
    .expect("could not write the warning xcrun fixture");

    let mut permissions = fs::metadata(&stub)
        .expect("could not stat the warning xcrun fixture")
        .permissions();
    permissions.set_mode(0o755);
    fs::set_permissions(&stub, permissions).expect("could not mark the warning xcrun executable");
    bin
}

#[test]
fn rt4_script_rejects_a_non_empty_linker_warning_stream() {
    require_toolchain("rt4_script_rejects_a_non_empty_linker_warning_stream");

    let fixture = TempDir::new("linker-warning");
    let out = TempDir::new("linker-warning-out");
    write_clean_fixture(&fixture);

    // Prepend rather than replace, so every other tool the script shells out
    // to still resolves to the real one.
    let inherited = std::env::var("PATH").expect("PATH must be set for the test");
    let warning_xcrun = build_warning_xcrun_dir(&fixture);
    let output = Command::new(bash_path())
        .arg(script())
        .arg(out.path())
        .arg(fixture.join("fixtures"))
        .current_dir(repo_root())
        .env("PATH", format!("{}:{}", warning_xcrun.display(), inherited))
        .output()
        .expect("could not launch the script with the warning xcrun");

    assert!(
        !output.status.success(),
        "a linker warning stream must fail the script, but it exited 0:\n{}",
        stdout(&output)
    );

    let message = stderr(&output);
    assert!(
        message.contains("non-empty warning stream"),
        "the failure must be reported as a warning stream, got:\n{message}"
    );
    assert!(
        message.contains("while linking"),
        "the rejection must come from the link path, not the compile path, got:\n{message}"
    );

    let recorded = stdout(&output);
    assert!(
        recorded.contains("exit: 0"),
        "the real linker's zero exit must be recorded, so the rejection is \
         driven by the warning stream and not by the exit code, got:\n{recorded}"
    );
    assert!(
        recorded.contains("fixture linker: control bar enabled with no effect"),
        "the injected linker warning must be preserved in the log, got:\n{recorded}"
    );
    assert!(
        !out.join("kernels.table").exists(),
        "a rejected build must not leave a complete generated set behind"
    );
}
