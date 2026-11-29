//! The tool entries, end to end.
//!
//! Every test here runs the real binary. The tool has to be usable from a
//! shell, because the person who runs the gate is the person who has to read
//! its verdict.

use std::path::PathBuf;
use std::process::Command;

use serde_json::Value;

/// The tool under test.
fn tool() -> Command {
    Command::new(env!("CARGO_BIN_EXE_genie-verify"))
}

/// Run the tool with the given arguments and return its status and output.
fn run(arguments: &[&str]) -> (Option<i32>, String, String) {
    let output = tool().args(arguments).output().expect("the tool runs");
    (
        output.status.code(),
        String::from_utf8_lossy(&output.stdout).to_string(),
        String::from_utf8_lossy(&output.stderr).to_string(),
    )
}

#[test]
fn the_correct_candidate_passes_the_gate() {
    let (status, stdout, stderr) = run(&[
        "gate",
        "--operator",
        "scale_add",
        "--candidate",
        "scale_add",
    ]);
    assert_eq!(status, Some(0), "the gate failed: {stderr}");
    let report: Value = serde_json::from_str(&stdout).expect("the report is JSON");
    assert_eq!(report["passed"], Value::Bool(true));
    assert_eq!(report["failed_cases"], Value::from(0));
}

#[test]
fn the_negative_control_is_rejected_by_the_tool() {
    let (status, stdout, _stderr) = run(&[
        "gate",
        "--operator",
        "scale_add",
        "--candidate",
        "scale_add_tail",
    ]);
    assert_eq!(status, Some(1), "the wrong candidate was accepted");
    let report: Value = serde_json::from_str(&stdout).expect("the report is JSON");
    assert_eq!(report["passed"], Value::Bool(false));
    let failures = report["failures"]
        .as_array()
        .expect("the report lists the failures");
    assert!(!failures.is_empty(), "the report names no failing case");
}

#[test]
fn the_tool_names_the_failing_case_and_the_reason() {
    let (_, stdout, _) = run(&[
        "gate",
        "--operator",
        "scale_add",
        "--candidate",
        "scale_add_tail",
    ]);
    let report: Value = serde_json::from_str(&stdout).expect("the report is JSON");
    let first = report["failures"][0]
        .as_str()
        .expect("the failure is a line of text");
    assert!(
        first.contains("scale_add"),
        "the failure names the case: {first}"
    );
    assert!(
        first.contains("did not match"),
        "the failure says why: {first}"
    );
}

#[test]
fn an_unknown_operator_is_refused() {
    let (status, _, stderr) = run(&["gate", "--operator", "no_such_operator"]);
    assert_eq!(status, Some(2));
    assert!(stderr.contains("no operator named"));
}

#[test]
fn an_unknown_program_is_refused() {
    let (status, _, stderr) = run(&["gate", "--candidate", "no_such_program"]);
    assert_eq!(status, Some(2));
    assert!(stderr.contains("no host program named"));
}

#[test]
fn the_programs_entry_lists_the_source_digests() {
    let (status, stdout, _) = run(&["programs"]);
    assert_eq!(status, Some(0));
    let programs: Value = serde_json::from_str(&stdout).expect("the list is JSON");
    let programs = programs.as_array().expect("the list is an array");
    assert!(programs.len() >= 2);
    for program in programs {
        assert!(program["name"].is_string());
        assert_eq!(
            program["source_digest"].as_str().map(str::len),
            Some(64),
            "the digest is a SHA256 in hex"
        );
    }
}

#[test]
fn the_replay_entry_reports_a_divergence() {
    let directory = std::env::temp_dir().join("genie-bench-replay");
    std::fs::create_dir_all(&directory).expect("the directory is created");
    let baseline: PathBuf = directory.join("baseline.json");
    let candidate: PathBuf = directory.join("candidate.json");

    let (status, _, stderr) = run(&[
        "replay",
        "--make",
        baseline.to_str().expect("the path is text"),
        "--model",
        "reference",
        "--steps",
        "8",
    ]);
    assert_eq!(status, Some(0), "the trace was not written: {stderr}");

    let (status, _, stderr) = run(&[
        "replay",
        "--make",
        candidate.to_str().expect("the path is text"),
        "--model",
        "diverging",
        "--steps",
        "8",
    ]);
    assert_eq!(status, Some(0), "the trace was not written: {stderr}");

    let (status, stdout, _) = run(&[
        "replay",
        "--baseline",
        baseline.to_str().expect("the path is text"),
        "--candidate",
        candidate.to_str().expect("the path is text"),
    ]);
    assert_eq!(status, Some(1), "the divergence was not reported");
    let report: Value = serde_json::from_str(&stdout).expect("the report is JSON");
    assert_eq!(report["passed"], Value::Bool(false));
    assert!(report["first_divergence"].is_u64());
}

#[test]
fn the_replay_entry_accepts_two_identical_traces() {
    let directory = std::env::temp_dir().join("genie-bench-replay-equal");
    std::fs::create_dir_all(&directory).expect("the directory is created");
    let baseline: PathBuf = directory.join("baseline.json");
    let candidate: PathBuf = directory.join("candidate.json");

    for path in [&baseline, &candidate] {
        let (status, _, stderr) = run(&[
            "replay",
            "--make",
            path.to_str().expect("the path is text"),
            "--model",
            "reference",
            "--steps",
            "6",
        ]);
        assert_eq!(status, Some(0), "the trace was not written: {stderr}");
    }

    let (status, stdout, _) = run(&[
        "replay",
        "--baseline",
        baseline.to_str().expect("the path is text"),
        "--candidate",
        candidate.to_str().expect("the path is text"),
    ]);
    assert_eq!(status, Some(0));
    let report: Value = serde_json::from_str(&stdout).expect("the report is JSON");
    assert_eq!(report["passed"], Value::Bool(true));
}

#[test]
fn the_shadow_entry_reports_a_regression() {
    let directory = std::env::temp_dir().join("genie-bench-shadow");
    std::fs::create_dir_all(&directory).expect("the directory is created");
    let baseline: PathBuf = directory.join("baseline.json");
    let candidate: PathBuf = directory.join("candidate.json");

    std::fs::write(
        &baseline,
        r#"{"ttft_ms": 10.0, "tokens": 100, "elapsed_ms": 1000.0}"#,
    )
    .expect("the measurement is written");
    std::fs::write(
        &candidate,
        r#"{"ttft_ms": 20.0, "tokens": 50, "elapsed_ms": 1000.0}"#,
    )
    .expect("the measurement is written");

    let (status, stdout, _) = run(&[
        "shadow",
        "--baseline",
        baseline.to_str().expect("the path is text"),
        "--candidate",
        candidate.to_str().expect("the path is text"),
    ]);
    assert_eq!(status, Some(1), "the regression was not reported");
    let report: Value = serde_json::from_str(&stdout).expect("the report is JSON");
    assert_eq!(report["regression"], Value::Bool(true));
    assert_eq!(report["baseline_tokens_per_second"], Value::from(100.0));
    assert_eq!(report["candidate_tokens_per_second"], Value::from(50.0));
}

#[test]
fn an_unknown_command_is_refused() {
    let (status, _, stderr) = run(&["no-such-command"]);
    assert_eq!(status, Some(2));
    assert!(stderr.contains("unknown command"));
}

#[test]
fn the_kernels_list_prints_all_nineteen_suites() {
    let (status, stdout, stderr) = run(&["kernels", "--list"]);
    assert_eq!(status, Some(0), "kernels --list failed: {stderr}");
    let suites: Value = serde_json::from_str(&stdout).expect("the list is JSON");
    let suites = suites.as_array().expect("the list is an array");
    assert_eq!(suites.len(), 19);
    let names: Vec<&str> = suites
        .iter()
        .map(|s| s.as_str().expect("suite name is string"))
        .collect();
    for expected in [
        "q4_decode_pair",
        "apple8_mlp",
        "q4_decode_m2_m3",
        "q4_matmul_skinny",
        "q4_matmul_mma_half",
        "bf16_activations",
        "attention_prefill_mma_paged",
        "gdn_deferred",
        "gdn_wy_chunk",
        "dflash",
        "rmsnorm",
        "q5_affine",
        "q6_q8_affine",
        "linear_matrix",
        "moe_matrix",
        "mla_absorbed",
        "dsa_indexer",
        "ihc_engram",
        "moe_e512_clamped",
    ] {
        assert!(names.contains(&expected), "missing suite {expected}");
    }
}

#[test]
fn an_unknown_kernel_suite_exits_with_two() {
    let (status, _, stderr) = run(&["kernels", "--kernel", "no_such_kernel"]);
    assert_eq!(status, Some(2));
    assert!(stderr.contains("unknown kernel suite"));
    assert!(stderr.contains("q4_decode_pair"));
}

#[test]
fn the_kernels_entry_passes_on_real_gpu() {
    let (status, stdout, stderr) = run(&["kernels"]);
    assert_eq!(status, Some(0), "kernels failed: {stderr}\n{stdout}");
    let report: Value = serde_json::from_str(&stdout).expect("the report is JSON");
    assert_eq!(report["passed"], Value::Bool(true));
    assert_eq!(report["suites_failed"], Value::from(0));
    let suites_run = report["suites_run"].as_u64().expect("suites_run is u64");
    let suites_skipped = report["suites_skipped"]
        .as_u64()
        .expect("suites_skipped is u64");
    assert_eq!(suites_run + suites_skipped, 19);
}

#[test]
fn the_kernels_negative_control_is_rejected() {
    for suite in [
        "rmsnorm",
        "q6_q8_affine",
        "linear_matrix",
        "moe_matrix",
        "mla_absorbed",
        "dsa_indexer",
        "ihc_engram",
        "moe_e512_clamped",
    ] {
        let (status, stdout, stderr) = run(&["kernels", "--kernel", suite, "--negative-control"]);
        assert_eq!(
            status,
            Some(1),
            "negative control was not rejected for {suite}: {stderr}\n{stdout}"
        );
        let report: Value = serde_json::from_str(&stdout).expect("the report is JSON");
        assert_eq!(report["passed"], Value::Bool(false));
        assert_eq!(report["suites_failed"], Value::from(1));
        let first = &report["results"][0];
        assert_eq!(first["name"], Value::String(suite.to_owned()));
        assert_eq!(first["status"], Value::String("failed".to_owned()));
        assert!(first["failure"].is_string());
    }
}
