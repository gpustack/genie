//! PR: the GPU bandwidth probe.
//!
//! The probe measures a copy on the real device. Every iteration is checked
//! against the pattern the host computes independently, so a copy that
//! produced the wrong bytes fails the run instead of producing a number.
//!
//! The probe needs a Metal device. It does not need the Metal toolchain: the
//! kernel library it dispatches is the committed one.

use metal::bench::probe::{self, ProbeConfig, MIN_MEASURED_ITERATIONS, MIN_WARMUP_ITERATIONS};
use mtl::{MTLDevice, MTLDeviceExt};

/// A configuration the probe can run quickly.
fn small_config() -> ProbeConfig {
    ProbeConfig {
        buffer_bytes: 1024 * 1024,
        pair_count: 2,
        warmup_iterations: MIN_WARMUP_ITERATIONS,
        measured_iterations: MIN_MEASURED_ITERATIONS,
        peak_bytes_per_second: 614_000_000_000,
        peak_source: "a published device specification".to_owned(),
        corrupt_iteration: None,
    }
}

#[test]
fn pr_the_probe_measures_a_copy_and_reports_a_record() {
    let config = small_config();
    let record = probe::run(&config).expect("the probe runs on this device");

    assert!(
        record.failure.is_none(),
        "the probe stopped early: {:?}",
        record.failure
    );
    assert_eq!(
        record.validation_failures, 0,
        "every iteration is checked, and none of them failed"
    );
    assert_eq!(
        record.statistics.valid_samples, config.measured_iterations,
        "every measured iteration must produce a sample"
    );
    assert_eq!(record.requested_bytes, config.buffer_bytes as u64);
    let device = <dyn MTLDevice>::system_default().expect("the default probe device");
    assert_eq!(record.device, device.name());
    assert!(!record.device.is_empty(), "the record names its device");
    assert_eq!(record.queue_path, probe::QUEUE_PATH);
    assert_eq!(record.timing_source, probe::TIMING_SOURCE);
    assert_eq!(
        record.theoretical_peak_bytes_per_second,
        config.peak_bytes_per_second
    );
    assert_eq!(record.theoretical_peak_source, config.peak_source);

    let effective = record
        .effective_bandwidth_bytes_per_second
        .expect("a measured run has an effective bandwidth");
    assert!(effective > 0.0, "the effective bandwidth must be positive");
    let ratio = record.peak_ratio.expect("a measured run has a ratio");
    assert!(ratio > 0.0, "the ratio against the peak must be positive");
    assert!(
        record.statistics.gpu_seconds_min <= record.statistics.gpu_seconds_median
            && record.statistics.gpu_seconds_median <= record.statistics.gpu_seconds_max,
        "the median must sit between the shortest and the longest sample"
    );
    assert!(
        record.statistics.gpu_seconds_min > 0.0,
        "a measured copy takes a positive amount of GPU time"
    );
}

#[test]
fn pr_the_probe_binary_writes_a_record_and_exits_clean() {
    let directory = std::env::temp_dir().join(format!(
        "genie-probe-{}-{}",
        std::process::id(),
        probe::QUEUE_PATH
    ));
    let _ = std::fs::remove_dir_all(&directory);

    let output = std::process::Command::new(env!("CARGO_BIN_EXE_bandwidth_probe"))
        .args([
            "--peak-bytes-per-second",
            "614000000000",
            "--peak-source",
            "a published device specification",
            "--buffer-bytes",
            "1048576",
            "--out",
            directory.to_str().expect("a temp path is UTF-8"),
        ])
        .output()
        .expect("the probe binary runs");

    assert!(
        output.status.success(),
        "the probe binary failed:\n{}\n{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );

    let record: serde_json::Value =
        serde_json::from_slice(&output.stdout).expect("the payload is JSON");
    assert_eq!(record["requested_bytes"], 1_048_576);
    assert_eq!(record["validation_failures"], 0);
    assert!(record["failure"].is_null());
    assert_eq!(
        record["statistics"]["valid_samples"], MIN_MEASURED_ITERATIONS,
        "the record holds every measured sample"
    );

    let written = directory.join("bandwidth-probe.json");
    assert!(
        written.exists(),
        "the payload is written into the directory the caller named"
    );
    let _ = std::fs::remove_dir_all(&directory);
}

#[test]
fn pr_the_probe_binary_refuses_a_run_without_a_peak() {
    let output = std::process::Command::new(env!("CARGO_BIN_EXE_bandwidth_probe"))
        .output()
        .expect("the probe binary runs");

    assert!(
        !output.status.success(),
        "a run without a peak must not report a measurement"
    );
    let message = String::from_utf8_lossy(&output.stderr);
    assert!(
        message.contains("theoretical peak"),
        "the refusal names what is missing, got: {message}"
    );
}

#[test]
fn pr_the_probe_fails_on_a_corrupted_iteration_and_still_reports_its_samples() {
    // The negative control runs the full sample floor of valid iterations and
    // one deliberately corrupted iteration. The corrupted iteration leaves
    // stale bytes in the source buffer, so the copy returns bytes the host
    // did not expect.
    let mut config = small_config();
    config.measured_iterations = MIN_MEASURED_ITERATIONS + 1;
    let corrupted = config.warmup_iterations + config.measured_iterations - 1;
    config.corrupt_iteration = Some(corrupted);

    let record = probe::run(&config).expect("the probe runs on this device");

    assert_eq!(
        record.validation_failures, 1,
        "the corrupted iteration is the only failure"
    );
    let failure = record
        .failure
        .as_ref()
        .expect("a corrupted iteration is reported");
    assert!(
        matches!(failure, probe::Failure::Validation { iteration, .. } if *iteration == corrupted),
        "the failure names the corrupted iteration, got: {failure}"
    );
    assert_eq!(
        record.statistics.valid_samples, MIN_MEASURED_ITERATIONS,
        "the valid samples stay visible on a failing run"
    );
    assert!(
        record.effective_bandwidth_bytes_per_second.is_some(),
        "a failing run still reports what it measured"
    );
    assert_eq!(record.measured_iterations, MIN_MEASURED_ITERATIONS + 1);
}

#[test]
fn pr_the_probe_refuses_a_configuration_it_cannot_run() {
    let mut config = small_config();
    config.measured_iterations = MIN_MEASURED_ITERATIONS - 1;
    let error = probe::run(&config).expect_err("too few measured iterations cannot run");
    assert!(
        error
            .to_string()
            .contains("at least 100 measured iterations"),
        "the refusal names the minimum, got: {error}"
    );

    let mut config = small_config();
    config.warmup_iterations = MIN_WARMUP_ITERATIONS - 1;
    let error = probe::run(&config).expect_err("too few warmup iterations cannot run");
    assert!(
        error.to_string().contains("at least 10 warmup iterations"),
        "the refusal names the minimum, got: {error}"
    );

    let mut config = small_config();
    config.buffer_bytes = 1023;
    let error =
        probe::run(&config).expect_err("a buffer that is not a multiple of four cannot run");
    assert!(
        error.to_string().contains("multiple of four"),
        "the refusal names the constraint, got: {error}"
    );

    let mut config = small_config();
    config.pair_count = 0;
    let error = probe::run(&config).expect_err("a run without a buffer pair cannot run");
    assert!(
        error.to_string().contains("at least one buffer pair"),
        "the refusal names the constraint, got: {error}"
    );

    let mut config = small_config();
    config.peak_bytes_per_second = 0;
    let error = probe::run(&config).expect_err("a run without a peak cannot run");
    assert!(
        error.to_string().contains("theoretical peak"),
        "the refusal names what is missing, got: {error}"
    );

    let mut config = small_config();
    config.peak_source = "  ".to_owned();
    let error = probe::run(&config).expect_err("a run without a peak source cannot run");
    assert!(
        error.to_string().contains("device specification"),
        "the refusal names what is missing, got: {error}"
    );
}

#[test]
fn pr_the_probe_refuses_an_allocation_above_the_working_set() {
    let mut config = small_config();
    // Far above the working set of any device, so the refusal comes before
    // the allocation.
    config.buffer_bytes = 1 << 62;
    let error = probe::run(&config).expect_err("an allocation above the working set cannot run");
    assert!(
        error.to_string().contains("recommended working set"),
        "the refusal names the limit, got: {error}"
    );
}

#[test]
fn pr_the_host_computes_the_pattern_the_kernel_writes() {
    let pattern = probe::expected_pattern(0, 4);
    assert_eq!(
        pattern,
        vec![
            0,
            0x9E37_79B9,
            0x9E37_79B9u32.wrapping_mul(2),
            0x9E37_79B9u32.wrapping_mul(3),
        ],
        "the host must compute the kernel's value independently"
    );

    // The multiplier is odd, so two iterations never write the same value at
    // the same position.
    let first = probe::expected_pattern(1, 16);
    let second = probe::expected_pattern(2, 16);
    assert!(
        first
            .iter()
            .zip(second.iter())
            .all(|(left, right)| left != right),
        "two iterations must not write the same pattern"
    );
}

#[test]
fn pr_the_probe_finds_the_first_difference() {
    let expected = vec![1, 2, 3, 4];
    assert_eq!(probe::first_difference(&expected, &expected), None);
    assert_eq!(
        probe::first_difference(&expected, &[1, 2, 9, 4]),
        Some((2, 3, 9)),
        "the first differing word is the one that matters"
    );
    assert_eq!(
        probe::first_difference(&expected, &[1, 2, 3]),
        None,
        "a short buffer has no differing word to report"
    );
}
