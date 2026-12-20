use std::env;
use std::path::PathBuf;
use std::process::Command;

fn compile_objc(manifest_dir: &str, src: &str, obj_path: &PathBuf) {
    let status = Command::new("clang")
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
        .unwrap_or_else(|err| panic!("failed to invoke clang to compile {src}: {err}"));
    assert!(
        status.success(),
        "clang failed to compile {src} (status: {status})"
    );
}

fn main() {
    println!("cargo:rerun-if-changed=src/avfoundation_shim.h");
    println!("cargo:rerun-if-changed=src/avfoundation_shim.m");
    println!("cargo:rerun-if-changed=src/avfoundation_test_writer.m");

    if env::var("CARGO_CFG_TARGET_OS").as_deref() != Ok("macos") {
        return;
    }

    let out_dir = PathBuf::from(env::var("OUT_DIR").expect("OUT_DIR must be set"));
    let manifest_dir = env::var("CARGO_MANIFEST_DIR").expect("CARGO_MANIFEST_DIR must be set");

    let shim_obj = out_dir.join("avfoundation_shim.o");
    let test_writer_obj = out_dir.join("avfoundation_test_writer.o");
    let lib_path = out_dir.join("libgenie_video.a");

    compile_objc(&manifest_dir, "src/avfoundation_shim.m", &shim_obj);
    compile_objc(
        &manifest_dir,
        "src/avfoundation_test_writer.m",
        &test_writer_obj,
    );

    // Archive both objects separately so production binaries that never
    // reference test-only writer symbols dead-strip avfoundation_test_writer.o.
    let ar_status = Command::new("ar")
        .arg("rcs")
        .arg(&lib_path)
        .arg(&shim_obj)
        .arg(&test_writer_obj)
        .status()
        .expect("failed to invoke ar to archive libgenie_video.a");
    assert!(
        ar_status.success(),
        "ar failed to archive libgenie_video.a (status: {ar_status})"
    );

    println!("cargo:rustc-link-search=native={}", out_dir.display());
    println!("cargo:rustc-link-lib=static=genie_video");
    println!("cargo:rustc-link-lib=dylib=objc");
    println!("cargo:rustc-link-lib=framework=AVFoundation");
    println!("cargo:rustc-link-lib=framework=CoreMedia");
    println!("cargo:rustc-link-lib=framework=CoreVideo");
    println!("cargo:rustc-link-lib=framework=Foundation");
}
