use std::env;
use std::path::PathBuf;
use std::process::Command;

fn emit_git_sha() {
    println!("cargo:rerun-if-env-changed=GENIE_GIT_SHA");

    if let Ok(explicit) = env::var("GENIE_GIT_SHA") {
        let trimmed = explicit.trim();
        if !trimmed.is_empty() {
            println!("cargo:rustc-env=GENIE_GIT_SHA={trimmed}");
            return;
        }
    }

    let git_path = |path: &str| -> Option<String> {
        let out = Command::new("git")
            .args(["rev-parse", "--git-path", path])
            .output()
            .ok()?;
        if !out.status.success() {
            return None;
        }
        let s = String::from_utf8(out.stdout).ok()?;
        let trimmed = s.trim();
        (!trimmed.is_empty()).then(|| trimmed.to_owned())
    };

    if let Some(head_path) = git_path("HEAD") {
        println!("cargo:rerun-if-changed={head_path}");
        if let Ok(head_contents) = std::fs::read_to_string(&head_path) {
            if let Some(ref_name) = head_contents.trim().strip_prefix("ref: ") {
                if let Some(ref_path) = git_path(ref_name) {
                    println!("cargo:rerun-if-changed={ref_path}");
                }
            }
        }
        if let Some(packed_refs) = git_path("packed-refs") {
            if std::path::Path::new(&packed_refs).exists() {
                println!("cargo:rerun-if-changed={packed_refs}");
            }
        }
    }

    let sha = Command::new("git")
        .args(["rev-parse", "--short=8", "HEAD"])
        .output()
        .ok()
        .filter(|out| out.status.success())
        .and_then(|out| String::from_utf8(out.stdout).ok())
        .map(|s| s.trim().to_owned())
        .filter(|s| !s.is_empty() && s.chars().all(|c| c.is_ascii_hexdigit()))
        .unwrap_or_else(|| "unknown".to_owned());

    println!("cargo:rustc-env=GENIE_GIT_SHA={sha}");
}

fn main() {
    emit_git_sha();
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
