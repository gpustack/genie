//! End-to-end CLI tests for `genie-verify`.
//!
//! Every test executes the compiled `genie-verify` binary against the real
//! Apple Silicon GPU and shipped embedded `.metallib` archives.

use std::process::Command;

use serde_json::Value;

fn tool() -> Command {
    Command::new(env!("CARGO_BIN_EXE_genie-verify"))
}

fn run(arguments: &[&str]) -> (Option<i32>, String, String) {
    let output = tool().args(arguments).output().expect("the tool runs");
    (
        output.status.code(),
        String::from_utf8_lossy(&output.stdout).to_string(),
        String::from_utf8_lossy(&output.stderr).to_string(),
    )
}

#[test]
fn an_unknown_command_is_refused() {
    let (status, _, stderr) = run(&["no-such-command"]);
    assert_eq!(status, Some(2));
    assert!(stderr.contains("unknown command"));
}

#[test]
fn help_prints_usage_and_exits_zero() {
    let (status, _, stderr) = run(&["help"]);
    assert_eq!(status, Some(0));
    assert!(stderr.contains("genie-verify kernels"));
}

#[test]
fn the_kernels_list_prints_all_suites() {
    let (status, stdout, stderr) = run(&["kernels", "--list"]);
    assert_eq!(status, Some(0), "kernels --list failed: {stderr}");
    let suites: Value = serde_json::from_str(&stdout).expect("the list is JSON");
    let suites = suites.as_array().expect("the list is an array");
    assert_eq!(suites.len(), 45);
    let names: Vec<&str> = suites
        .iter()
        .map(|s| s.as_str().expect("suite name is string"))
        .collect();
    for expected in [
        "q4_decode_pair",
        "apple8_mlp",
        "q4_decode_r2_r3",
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
        "gated_hc_block_sparse",
        "q6_q8_small_m_and_gdn_f32",
        "ngram_row_cache",
        "moe_e512_clamped",
        "mxu_w4a8_w4a16",
        "int8_split_tree_attn_gdn",
        "q6_r8_and_attn_res",
        "relpos_split_t16",
        "draft_select_tree",
        "affine_g64_small_m_matrix",
        "planar_q6_q8_w8a8",
        "hc_bf16_pipeline",
        "bf16_splitk",
        "gdn_decode_fused_sg8_sg16",
        "dflash_draft_ahead",
        "cross_attn",
        "bd_gdn_coreset_verify",
        "conformer_asr",
        "sandwich_norm_swa_attn",
        "ggml_dense_linear",
        "ggml_moe_iq_and_router",
        "hybrid_kv_twolevel_dsa_mhc_engram",
        "mxfp4_linear_moe",
        "gdp_wide_residual_dsa_mqa",
        "mtp_draft_remap_q2_q6_skinny",
        "q3_g64_moe",
        "hq_kv",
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
    assert_eq!(suites_run + suites_skipped, 45);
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
        "gated_hc_block_sparse",
        "moe_e512_clamped",
        "mxu_w4a8_w4a16",
        "int8_split_tree_attn_gdn",
        "q6_r8_and_attn_res",
        "relpos_split_t16",
        "draft_select_tree",
        "ngram_row_cache",
        "cross_attn",
        "bd_gdn_coreset_verify",
        "conformer_asr",
        "sandwich_norm_swa_attn",
        "ggml_dense_linear",
        "ggml_moe_iq_and_router",
        "hybrid_kv_twolevel_dsa_mhc_engram",
        "mxfp4_linear_moe",
        "gdp_wide_residual_dsa_mqa",
        "mtp_draft_remap_q2_q6_skinny",
        "q3_g64_moe",
        "hq_kv",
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
