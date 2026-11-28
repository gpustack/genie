//! The gate, end to end.
//!
//! Every test here runs the real worker in a real process. Nothing is
//! stubbed and nothing is simulated: the parent starts the worker, writes the
//! request, reads the answer, and decides.
//!
//! The negative control is the centre of the file. A gate that has never
//! rejected anything has not been shown to work, so a deliberately wrong
//! candidate is built and run against the same gate that the correct
//! candidate passes.

use std::collections::BTreeSet;
use std::time::Duration;

use metal::validation::case::CaseGenerator;
use metal::validation::equivalence::Verdict;
use metal::validation::gate::{
    build_request, CandidateProgram, FailureReason, GateRunner, GateVerdict, Stage,
    ValidatedCandidate, WorkerProgram, PROTOCOL_VERSION,
};
use metal::validation::operators::OperatorProfile;
use metal::validation::reference::FrozenReference;
use metal::validation::types::Operator;
use metal::validation::worker::HostProgram;

/// The deadline one case is given. It is short enough to keep the suite
/// quick and long enough that a worker which answers does so inside it.
const TIMEOUT: Duration = Duration::from_secs(20);

/// The worker program the gate drives.
fn worker() -> WorkerProgram {
    WorkerProgram::new(env!("CARGO_BIN_EXE_genie-gate-worker"))
}

/// A frozen reference for one operator, over a fixed seed.
fn reference(operator: Operator) -> FrozenReference {
    let profile = OperatorProfile::for_operator(operator);
    let generator = CaseGenerator::new(0x5EED);
    FrozenReference::freeze_from_cases(&profile, &generator, 1)
}

/// The candidate that implements the operator correctly.
fn correct_candidate() -> CandidateProgram {
    CandidateProgram::new(
        "scale_add",
        HostProgram::ScaleAdd.name(),
        HostProgram::ScaleAdd.source_digest(),
    )
}

/// The candidate that is wrong on the trailing tile.
fn wrong_candidate() -> CandidateProgram {
    CandidateProgram::new(
        "scale_add_tail",
        HostProgram::ScaleAddTail.name(),
        HostProgram::ScaleAddTail.source_digest(),
    )
}

/// Run the gate over one operator and one candidate.
fn run(operator: Operator, candidate: &CandidateProgram) -> GateVerdict {
    let profile = OperatorProfile::for_operator(operator);
    let runner = GateRunner::new(worker(), TIMEOUT, profile, reference(operator));
    runner.run(candidate)
}

#[test]
fn a_correct_candidate_passes_the_gate() {
    let verdict = run(Operator::ScaleAdd, &correct_candidate());
    assert!(
        verdict.is_pass(),
        "the correct candidate failed: {:?}",
        verdict.failures()
    );
    assert!(verdict.failures().is_empty());
}

#[test]
fn the_gate_runs_the_development_stage_and_the_canary_stage() {
    let verdict = run(Operator::ScaleAdd, &correct_candidate());
    assert_eq!(verdict.stages.len(), 2);
    assert_eq!(verdict.stages[0].stage, Stage::Development);
    assert_eq!(verdict.stages[1].stage, Stage::Canary);
    assert!(verdict.stages[0].cases > 0, "the development stage ran");
    assert!(verdict.stages[1].cases > 0, "the canary stage ran");
    assert_eq!(verdict.stages[0].failed, 0);
    assert_eq!(verdict.stages[1].failed, 0);
}

#[test]
fn the_negative_control_is_rejected() {
    let verdict = run(Operator::ScaleAdd, &wrong_candidate());
    assert!(
        !verdict.is_pass(),
        "the deliberately wrong candidate was accepted"
    );
    assert!(!verdict.failures().is_empty());
    let failure = &verdict.failures()[0];
    assert!(
        matches!(failure.reason, FailureReason::Numeric { .. }),
        "the wrong candidate failed for the wrong reason: {:?}",
        failure.reason
    );
}

#[test]
fn the_negative_control_fails_a_case_that_carries_a_tail() {
    let verdict = run(Operator::ScaleAdd, &wrong_candidate());
    let failed: BTreeSet<&str> = verdict
        .failures()
        .iter()
        .map(|failure| failure.case_id.as_str())
        .collect();

    let profile = OperatorProfile::for_operator(Operator::ScaleAdd);
    let generator = CaseGenerator::new(0x5EED);
    let tail_cases: Vec<String> = generator
        .development_cases(Operator::ScaleAdd)
        .into_iter()
        .chain(generator.canary_cases(Operator::ScaleAdd))
        .filter(|case| case.shape().has_tail())
        .map(|case| case.id().to_owned())
        .collect();

    assert!(
        !tail_cases.is_empty(),
        "the case set holds a case with a trailing tile"
    );
    for case in &tail_cases {
        assert!(
            failed.contains(case.as_str()),
            "the tail case '{case}' passed the wrong candidate"
        );
    }
    let _ = profile;
}

#[test]
fn a_failed_candidate_cannot_be_validated() {
    let verdict = run(Operator::ScaleAdd, &wrong_candidate());
    let key = metal::validation::key::ValidationKey::new(
        metal::validation::key::CandidateIdentity::new(
            "scale_add_tail",
            HostProgram::ScaleAddTail.source_digest(),
            "scale_add",
            metal::validation::key::CandidateOptions::new(),
            vec![],
            vec![],
            vec![],
        ),
        metal::identity::GpuFamily::Metal4,
        "Test Device",
        metal::validation::key::SdkIdentity::new("macosx", "15.5"),
        "24A335",
        metal::validation::stateful::StateLayout::none(),
    );
    let error = ValidatedCandidate::from_verdict(&verdict, key)
        .expect_err("a failed candidate cannot be validated");
    assert!(error.to_string().contains("failed"));
}

#[test]
fn a_passing_candidate_can_be_validated() {
    let verdict = run(Operator::ScaleAdd, &correct_candidate());
    let key = metal::validation::key::ValidationKey::new(
        metal::validation::key::CandidateIdentity::new(
            "scale_add",
            HostProgram::ScaleAdd.source_digest(),
            "scale_add",
            metal::validation::key::CandidateOptions::new(),
            vec![],
            vec![],
            vec![],
        ),
        metal::identity::GpuFamily::Metal4,
        "Test Device",
        metal::validation::key::SdkIdentity::new("macosx", "15.5"),
        "24A335",
        metal::validation::stateful::StateLayout::none(),
    );
    let validated =
        ValidatedCandidate::from_verdict(&verdict, key).expect("a passing candidate is validated");
    assert_eq!(
        validated.key().candidate().source_digest(),
        HostProgram::ScaleAdd.source_digest()
    );
}

#[test]
fn a_candidate_that_hangs_is_killed_and_the_gate_fails() {
    let profile = OperatorProfile::for_operator(Operator::ScaleAdd);
    let runner = GateRunner::new(
        WorkerProgram::with_args("/bin/sh", vec!["-c".to_owned(), "sleep 30".to_owned()]),
        Duration::from_millis(300),
        profile,
        reference(Operator::ScaleAdd),
    );
    let started = std::time::Instant::now();
    let verdict = runner.run(&correct_candidate());
    let elapsed = started.elapsed();

    assert!(!verdict.is_pass(), "a hanging candidate was accepted");
    assert!(
        verdict
            .failures()
            .iter()
            .all(|failure| matches!(failure.reason, FailureReason::Timeout)),
        "the failure was not a timeout: {:?}",
        verdict.failures()
    );
    assert!(
        elapsed < Duration::from_secs(20),
        "the gate waited for the hanging worker: {elapsed:?}"
    );
}

#[test]
fn a_candidate_that_exits_non_zero_fails() {
    let profile = OperatorProfile::for_operator(Operator::ScaleAdd);
    let runner = GateRunner::new(
        WorkerProgram::with_args("/bin/sh", vec!["-c".to_owned(), "exit 3".to_owned()]),
        TIMEOUT,
        profile,
        reference(Operator::ScaleAdd),
    );
    let verdict = runner.run(&correct_candidate());
    assert!(!verdict.is_pass());
    assert!(verdict
        .failures()
        .iter()
        .all(|failure| matches!(failure.reason, FailureReason::WorkerFailed { .. })));
}

#[test]
fn a_candidate_that_answers_for_the_wrong_case_is_refused() {
    // The answer names a case nobody asked about. The bits are the float
    // one, because the protocol carries values as their bit patterns.
    let answer = r#"{"protocol":1,"case_id":"not-the-case","program":"scale_add","source_digest":"x","output":[1065353216],"state":null}"#;
    let program = format!("printf '%s\\n' '{answer}'");
    let profile = OperatorProfile::for_operator(Operator::ScaleAdd);
    let runner = GateRunner::new(
        WorkerProgram::with_args("/bin/sh", vec!["-c".to_owned(), program]),
        TIMEOUT,
        profile,
        reference(Operator::ScaleAdd),
    );
    let verdict = runner.run(&correct_candidate());
    assert!(!verdict.is_pass());
    assert!(verdict
        .failures()
        .iter()
        .all(|failure| matches!(failure.reason, FailureReason::WrongCase { .. })));
}

#[test]
fn a_candidate_that_ran_another_source_is_refused() {
    // The candidate declares the digest of the correct program but asks for
    // the wrong one.
    let candidate = CandidateProgram::new(
        "scale_add",
        HostProgram::ScaleAddTail.name(),
        HostProgram::ScaleAdd.source_digest(),
    );
    let verdict = run(Operator::ScaleAdd, &candidate);
    assert!(!verdict.is_pass());
    assert!(verdict
        .failures()
        .iter()
        .all(|failure| matches!(failure.reason, FailureReason::IdentityMismatch { .. })));
}

#[test]
fn the_request_carries_no_answer_and_no_deadline() {
    let profile = OperatorProfile::for_operator(Operator::ScaleAdd);
    let generator = CaseGenerator::new(0x5EED);
    let reference = reference(Operator::ScaleAdd);
    let candidate = correct_candidate();

    for case in generator.development_cases(Operator::ScaleAdd) {
        let request = build_request(&profile, &case, &candidate);
        let json = serde_json::to_value(&request).expect("the request encodes");

        let keys = collect_keys(&json);
        for key in &keys {
            let lower = key.to_lowercase();
            for forbidden in [
                "expected",
                "answer",
                "reference",
                "threshold",
                "timeout",
                "deadline",
            ] {
                assert!(
                    !lower.contains(forbidden),
                    "the request carries a field named '{key}'"
                );
            }
        }

        // The values the reference holds are not among the request's floats.
        let expectation = reference
            .case(case.id())
            .expect("the reference covers the case");
        let expected = expectation.output();
        assert!(
            !json.get("output").is_some(),
            "the request carries an output field"
        );
        assert!(
            !float_vectors(&json).contains(&expected.to_vec()),
            "the request carries the expected values"
        );
    }
}

#[test]
fn the_answer_carries_no_verdict() {
    // The answer type has nowhere to put a verdict, so a candidate cannot
    // write one. The check is over the type's own fields.
    let response = metal::validation::gate::GateResponse {
        protocol: PROTOCOL_VERSION,
        case_id: "case".to_owned(),
        program: "scale_add".to_owned(),
        source_digest: "digest".to_owned(),
        output: vec![1.0],
        state: None,
    };
    let json = serde_json::to_value(&response).expect("the answer encodes");
    let object = json.as_object().expect("the answer is an object");
    for key in object.keys() {
        let lower = key.to_lowercase();
        assert!(
            !lower.contains("verdict") && !lower.contains("pass") && !lower.contains("ok"),
            "the answer carries a field named '{key}'"
        );
    }
}

#[test]
fn a_stateful_operator_is_checked_as_stateful() {
    let verdict = run(
        Operator::Conv1dSilu,
        &CandidateProgram::new(
            "conv1d_silu",
            HostProgram::Conv1dSilu.name(),
            HostProgram::Conv1dSilu.source_digest(),
        ),
    );
    assert!(
        verdict.is_pass(),
        "the correct stateful candidate failed: {:?}",
        verdict.failures()
    );
}

#[test]
fn a_stateful_candidate_that_never_shifts_its_state_is_rejected() {
    let verdict = run(
        Operator::Conv1dSilu,
        &CandidateProgram::new(
            "conv1d_silu_no_shift",
            HostProgram::Conv1dSiluNoShift.name(),
            HostProgram::Conv1dSiluNoShift.source_digest(),
        ),
    );
    assert!(
        !verdict.is_pass(),
        "the deliberately wrong stateful candidate was accepted"
    );
    assert!(!verdict.failures().is_empty());
}

/// Every key in a JSON value, at every depth.
fn collect_keys(value: &serde_json::Value) -> BTreeSet<String> {
    let mut keys = BTreeSet::new();
    match value {
        serde_json::Value::Object(map) => {
            for (key, child) in map {
                keys.insert(key.clone());
                keys.extend(collect_keys(child));
            }
        }
        serde_json::Value::Array(items) => {
            for item in items {
                keys.extend(collect_keys(item));
            }
        }
        _ => {}
    }
    keys
}

/// Every float vector a JSON value holds.
fn float_vectors(value: &serde_json::Value) -> Vec<Vec<f32>> {
    let mut found = Vec::new();
    match value {
        serde_json::Value::Object(map) => {
            for child in map.values() {
                found.extend(float_vectors(child));
            }
        }
        serde_json::Value::Array(items) => {
            let as_floats: Option<Vec<f32>> = items
                .iter()
                .map(|item| item.as_f64().map(|value| value as f32))
                .collect();
            if let Some(vector) = as_floats {
                found.push(vector);
            }
            for item in items {
                found.extend(float_vectors(item));
            }
        }
        _ => {}
    }
    found
}

#[test]
fn the_verdict_of_a_clean_run_is_a_pass() {
    let verdict = run(Operator::ScaleAdd, &correct_candidate());
    assert_eq!(verdict.verdict, Verdict::Pass);
}
