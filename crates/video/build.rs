use std::env;
use std::path::PathBuf;
use std::process::Command;

fn clang_target_triple(rust_target: &str) -> String {
    match rust_target {
        "aarch64-apple-darwin" => "arm64-apple-macos".to_owned(),
        "x86_64-apple-darwin" => "x86_64-apple-macos".to_owned(),
        other => other.to_owned(),
    }
}

fn compile_objc(
    clang: &str,
    clang_target: &str,
    sdkroot: Option<&str>,
    manifest_dir: &str,
    src: &str,
    obj_path: &PathBuf,
) {
    let mut cmd = Command::new(clang);
    cmd.arg(format!("--target={clang_target}"));
    if let Some(sdk) = sdkroot {
        if !sdk.is_empty() {
            cmd.args(["-isysroot", sdk]);
        }
    }
    let status = cmd
        .args([
            "-c",
            "-ObjC",
            "-fobjc-arc",
            "-O2",
            "-g0",
            "-Wall",
            "-Wextra",
            "-Werror",
            &format!("-ffile-prefix-map={manifest_dir}=."),
            src,
            "-o",
        ])
        .arg(obj_path)
        .status()
        .unwrap_or_else(|err| panic!("failed to invoke {clang} to compile {src}: {err}"));
    assert!(
        status.success(),
        "{clang} failed to compile {src} (status: {status})"
    );
}

fn main() {
    println!("cargo:rerun-if-changed=src/avfoundation_shim.h");
    println!("cargo:rerun-if-changed=src/avfoundation_shim.m");
    println!("cargo:rerun-if-changed=src/avfoundation_test_writer.m");
    println!("cargo:rerun-if-env-changed=CC");
    println!("cargo:rerun-if-env-changed=AR");
    println!("cargo:rerun-if-env-changed=SDKROOT");

    if env::var("CARGO_CFG_TARGET_OS").as_deref() != Ok("macos") {
        return;
    }

    let out_dir = PathBuf::from(env::var("OUT_DIR").expect("OUT_DIR must be set"));
    let manifest_dir = env::var("CARGO_MANIFEST_DIR").expect("CARGO_MANIFEST_DIR must be set");
    let rust_target = env::var("TARGET").expect("TARGET must be set");
    let clang_target = clang_target_triple(&rust_target);
    let clang = env::var("CC").unwrap_or_else(|_| "clang".to_owned());
    let ar = env::var("AR").unwrap_or_else(|_| "ar".to_owned());
    let sdkroot = env::var("SDKROOT").ok();

    let shim_obj = out_dir.join("avfoundation_shim.o");
    let test_writer_obj = out_dir.join("avfoundation_test_writer.o");
    let lib_path = out_dir.join("libgenie_video.a");

    compile_objc(
        &clang,
        &clang_target,
        sdkroot.as_deref(),
        &manifest_dir,
        "src/avfoundation_shim.m",
        &shim_obj,
    );
    compile_objc(
        &clang,
        &clang_target,
        sdkroot.as_deref(),
        &manifest_dir,
        "src/avfoundation_test_writer.m",
        &test_writer_obj,
    );

    // Archive both objects separately so production binaries that never
    // reference test-only writer symbols dead-strip avfoundation_test_writer.o.
    let ar_status = Command::new(&ar)
        .arg("rcs")
        .arg(&lib_path)
        .arg(&shim_obj)
        .arg(&test_writer_obj)
        .status()
        .unwrap_or_else(|err| panic!("failed to invoke {ar} to archive libgenie_video.a: {err}"));
    assert!(
        ar_status.success(),
        "{ar} failed to archive libgenie_video.a (status: {ar_status})"
    );

    println!("cargo:rustc-link-search=native={}", out_dir.display());
    println!("cargo:rustc-link-lib=static=genie_video");
    println!("cargo:rustc-link-lib=dylib=objc");
    println!("cargo:rustc-link-lib=framework=AVFoundation");
    println!("cargo:rustc-link-lib=framework=CoreMedia");
    println!("cargo:rustc-link-lib=framework=CoreVideo");
    println!("cargo:rustc-link-lib=framework=Foundation");
}
