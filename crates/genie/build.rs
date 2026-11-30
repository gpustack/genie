use std::env;
use std::path::PathBuf;
use std::process::Command;

fn main() {
    println!("cargo:rerun-if-changed=src/oslog.c");
    if env::var("CARGO_CFG_TARGET_OS").as_deref() != Ok("macos") {
        return;
    }

    let out_dir = PathBuf::from(env::var("OUT_DIR").expect("OUT_DIR must be set"));
    let obj_path = out_dir.join("oslog.o");
    let lib_path = out_dir.join("libgenie_oslog.a");
    let manifest_dir = env::var("CARGO_MANIFEST_DIR").expect("CARGO_MANIFEST_DIR must be set");

    let cc_status = Command::new("clang")
        .args([
            "-c",
            "-O2",
            "-g0",
            "-Wall",
            "-Wextra",
            "-Werror",
            &format!("-ffile-prefix-map={manifest_dir}=."),
            "src/oslog.c",
            "-o",
        ])
        .arg(&obj_path)
        .status()
        .expect("failed to invoke clang to compile src/oslog.c");
    assert!(
        cc_status.success(),
        "clang failed to compile src/oslog.c (status: {cc_status})"
    );

    let ar_status = Command::new("ar")
        .arg("rcs")
        .arg(&lib_path)
        .arg(&obj_path)
        .status()
        .expect("failed to invoke ar to archive libgenie_oslog.a");
    assert!(
        ar_status.success(),
        "ar failed to archive libgenie_oslog.a (status: {ar_status})"
    );

    println!("cargo:rustc-link-search=native={}", out_dir.display());
    println!("cargo:rustc-link-lib=static=genie_oslog");
}
