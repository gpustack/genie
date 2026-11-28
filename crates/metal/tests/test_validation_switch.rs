//! The switch protocol.
//!
//! A swap takes effect at a request boundary, an in-flight request keeps the
//! handle it started with, a failed swap falls back, and only a candidate
//! that passed the gate can be swapped in at all.

use std::sync::{Arc, Mutex};

use metal::identity::GpuFamily;
use metal::validation::equivalence::Verdict;
use metal::validation::gate::{GateVerdict, ValidatedCandidate};
use metal::validation::key::{CandidateIdentity, CandidateOptions, SdkIdentity, ValidationKey};
use metal::validation::stateful::StateLayout;
use metal::validation::switch::{
    PipelineVersion, SwapError, SwapOutcome, SwapState, Switcher, VersionedHandle,
};

/// The live state both handles share, so the test can see what the swap did.
type Live = Arc<Mutex<Vec<String>>>;

/// A state that records what it did.
#[derive(Debug, Clone)]
struct RecordingState {
    name: String,
    live: Live,
    fails: bool,
}

impl RecordingState {
    fn new(name: &str, live: &Live, fails: bool) -> Self {
        Self {
            name: name.to_owned(),
            live: live.clone(),
            fails,
        }
    }
}

impl SwapState for RecordingState {
    fn activate(&self) -> Result<(), SwapError> {
        if self.fails {
            return Err(SwapError::ActivationFailed(self.name.clone()));
        }
        self.live
            .lock()
            .expect("the lock is free")
            .push(self.name.clone());
        Ok(())
    }

    fn rollback(&self) {
        let mut live = self.live.lock().expect("the lock is free");
        if let Some(position) = live.iter().rposition(|entry| entry == &self.name) {
            live.remove(position);
        }
    }
}

fn key(name: &str) -> ValidationKey {
    ValidationKey::new(
        CandidateIdentity::new(
            name,
            format!("digest-{name}"),
            "scale_add",
            CandidateOptions::new().with("threads", "64"),
            vec![metal::validation::types::KernelShape::new(4, 64, 32)],
            vec![metal::validation::types::KernelDtype::F32],
            vec![metal::identity::FunctionConstant::new(
                0,
                metal::identity::ConstantValue::Float(0.5),
            )],
        ),
        GpuFamily::Metal4,
        "Test Device",
        SdkIdentity::new("macosx", "15.5"),
        "24A335",
        StateLayout::none(),
    )
}

/// A verdict that passes.
fn passing_verdict(name: &str) -> GateVerdict {
    GateVerdict {
        verdict: Verdict::Pass,
        candidate: name.to_owned(),
        stages: vec![],
        failures: vec![],
        elapsed: std::time::Duration::ZERO,
    }
}

/// A verdict that fails.
fn failing_verdict(name: &str) -> GateVerdict {
    GateVerdict {
        verdict: Verdict::Fail,
        candidate: name.to_owned(),
        stages: vec![],
        failures: vec![metal::validation::gate::CaseFailure {
            stage: metal::validation::gate::Stage::Development,
            case_id: "case".to_owned(),
            reason: metal::validation::gate::FailureReason::Timeout,
        }],
        elapsed: std::time::Duration::ZERO,
    }
}

fn switcher(live: &Live) -> Switcher<RecordingState> {
    Switcher::new(VersionedHandle::new(
        PipelineVersion::new(1),
        key("base"),
        RecordingState::new("base", live, false),
    ))
}

#[test]
fn a_swap_with_no_request_in_flight_takes_effect_at_once() {
    let live: Live = Arc::new(Mutex::new(Vec::new()));
    let mut switcher = switcher(&live);

    let candidate =
        ValidatedCandidate::from_verdict(&passing_verdict("candidate"), key("candidate"))
            .expect("the verdict passes");
    let outcome = switcher.request_swap(candidate, RecordingState::new("candidate", &live, false));

    assert!(outcome.is_applied());
    assert_eq!(switcher.current().version(), PipelineVersion::new(2));
    assert_eq!(
        live.lock().expect("the lock is free").as_slice(),
        &["candidate"]
    );
}

#[test]
fn a_swap_during_a_request_is_deferred_to_the_boundary() {
    let live: Live = Arc::new(Mutex::new(Vec::new()));
    let mut switcher = switcher(&live);

    let guard = switcher.begin_request();
    let candidate =
        ValidatedCandidate::from_verdict(&passing_verdict("candidate"), key("candidate"))
            .expect("the verdict passes");
    let outcome = switcher.request_swap(candidate, RecordingState::new("candidate", &live, false));

    assert!(outcome.is_deferred());
    assert_eq!(switcher.current().version(), PipelineVersion::new(1));
    assert!(live.lock().expect("the lock is free").is_empty());

    let applied = switcher
        .end_request(guard)
        .expect("the boundary applied the swap");
    assert!(applied.is_applied());
    assert_eq!(switcher.current().version(), PipelineVersion::new(2));
    assert_eq!(
        live.lock().expect("the lock is free").as_slice(),
        &["candidate"]
    );
}

#[test]
fn an_in_flight_request_keeps_the_handle_it_started_with() {
    let live: Live = Arc::new(Mutex::new(Vec::new()));
    let mut switcher = switcher(&live);

    let guard = switcher.begin_request();
    let candidate =
        ValidatedCandidate::from_verdict(&passing_verdict("candidate"), key("candidate"))
            .expect("the verdict passes");
    switcher.request_swap(candidate, RecordingState::new("candidate", &live, false));

    // The swap cannot land while the request is running.
    assert!(switcher.apply_pending().is_none());
    assert_eq!(switcher.current().version(), PipelineVersion::new(1));

    switcher
        .end_request(guard.clone())
        .expect("the boundary applied the swap");

    assert_eq!(guard.handle().version(), PipelineVersion::new(1));
    assert_eq!(switcher.current().version(), PipelineVersion::new(2));
}

#[test]
fn a_failed_swap_falls_back_and_restores_the_state() {
    let live: Live = Arc::new(Mutex::new(Vec::new()));
    let mut switcher = switcher(&live);

    let candidate =
        ValidatedCandidate::from_verdict(&passing_verdict("candidate"), key("candidate"))
            .expect("the verdict passes");
    let outcome = switcher.request_swap(candidate, RecordingState::new("candidate", &live, true));

    assert!(matches!(outcome, SwapOutcome::Failed { .. }));
    assert_eq!(switcher.current().version(), PipelineVersion::new(1));
    assert!(
        live.lock().expect("the lock is free").is_empty(),
        "the failed candidate left state behind"
    );
}

#[test]
fn an_unvalidated_candidate_cannot_be_swapped_in() {
    let error = ValidatedCandidate::from_verdict(&failing_verdict("candidate"), key("candidate"))
        .expect_err("a failed candidate is not validated");
    assert!(error.to_string().contains("failed"));
}

#[test]
fn the_version_of_a_handle_only_rises() {
    let live: Live = Arc::new(Mutex::new(Vec::new()));
    let mut switcher = switcher(&live);
    assert_eq!(switcher.current().version(), PipelineVersion::new(1));

    let candidate =
        ValidatedCandidate::from_verdict(&passing_verdict("candidate"), key("candidate"))
            .expect("the verdict passes");
    switcher.request_swap(candidate, RecordingState::new("candidate", &live, false));

    assert_eq!(switcher.current().version(), PipelineVersion::new(2));
    assert!(switcher.current().version().number() > 1);
}

#[test]
fn the_handle_names_the_key_of_the_pipeline_it_carries() {
    let live: Live = Arc::new(Mutex::new(Vec::new()));
    let switcher = switcher(&live);
    assert_eq!(
        switcher.current().key().candidate().name(),
        "base",
        "the handle names the pipeline it carries"
    );
}
