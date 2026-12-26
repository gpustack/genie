//! Build-time Metal kernel library compilation for `crates/metal`.
//!
//! Invokes `hack/lib/build-metallib.sh` into `$OUT_DIR/kernels-build` so
//! `genie.metallib` and `genie-mlp-fused.metallib` (compiled for macOS 14.0+ /
//! Metal 3.1), `genie-tensor.metallib` (compiled for macOS 26.0+ / Metal 4.0),
//! `kernels.table`, and the variant Rust constants are generated fresh from
//! the committed `.metal` sources without storing binary `.metallib` blobs in
//! git.

use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

const VARIANT_ENV_VARS: &[&str] = &[
    "NN_HALF_VARIANT",
    "NN_ROW_VARIANT",
    "NN_ROW_FUSED",
    "NN_ROW_SPLITK",
    "NN_GEMV_P1",
    "NN_GEMV_P1_TG",
    "NN_GEMV_P1_ROWS",
    "NN_GEMV_P1_U4",
    "NN_GEMV_P1_KS",
    "NN_GEMV_P1_TOKENS",
];

fn emit_kernel_rerun_hints(kernels_dir: &Path) {
    println!("cargo:rerun-if-changed={}", kernels_dir.display());
    let mut entries: Vec<PathBuf> = fs::read_dir(kernels_dir)
        .expect("read crates/metal/kernels")
        .filter_map(|entry| entry.ok().map(|e| e.path()))
        .collect();
    entries.sort();
    for path in entries {
        if !path.is_file() {
            continue;
        }
        let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
            continue;
        };
        if name.ends_with(".metal")
            || name.ends_with(".h")
            || name.ends_with(".family")
            || name.ends_with(".tensor")
            || name == "machines.table"
        {
            println!("cargo:rerun-if-changed={}", path.display());
        }
    }
}

fn main() {
    let manifest_dir =
        PathBuf::from(env::var("CARGO_MANIFEST_DIR").expect("CARGO_MANIFEST_DIR is set"));
    let repo_root = manifest_dir
        .parent()
        .and_then(Path::parent)
        .expect("crates/metal sits two levels under workspace root");
    let kernels_dir = manifest_dir.join("kernels");
    let build_script = repo_root.join("hack/lib/build-metallib.sh");
    let verify_script = repo_root.join("hack/lib/verify-metallib.py");

    emit_kernel_rerun_hints(&kernels_dir);
    println!("cargo:rerun-if-changed={}", build_script.display());
    println!("cargo:rerun-if-changed={}", verify_script.display());
    for var in VARIANT_ENV_VARS {
        println!("cargo:rerun-if-env-changed={var}");
    }

    let out_dir = PathBuf::from(env::var("OUT_DIR").expect("OUT_DIR is set"));
    let target_dir = out_dir.join("kernels-build");
    fs::create_dir_all(&target_dir).expect("create $OUT_DIR/kernels-build");

    let output = Command::new("bash")
        .arg(&build_script)
        .arg(&target_dir)
        .arg(&kernels_dir)
        .output()
        .unwrap_or_else(|error| panic!("failed to launch {}: {error}", build_script.display()));

    if !output.status.success() {
        panic!(
            "Metal kernel build failed (exit {:?}):\n--- stdout ---\n{}\n--- stderr ---\n{}",
            output.status.code(),
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr),
        );
    }

    println!(
        "cargo:rustc-env=GENIE_METALLIB_BUILD_DIR={}",
        target_dir.display()
    );
    if env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("macos") {
        println!("cargo:rustc-link-lib=framework=Accelerate");
    }
}
