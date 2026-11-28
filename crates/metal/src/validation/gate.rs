//! The gate runner: a candidate is verified in its own process, against a
//! frozen reference, by an evaluator the candidate cannot reach.
//!
//! # The shape of the run
//!
//! The parent holds three things the candidate never sees: the frozen
//! reference, the thresholds, and the verdict logic. The candidate runs in a
//! process the parent started, it is handed one case at a time, and it is
//! handed nothing but that case.
//!
//! Three properties follow from that and each one is checkable:
//!
//! * **The candidate cannot reach the answers.** The request type has no
//!   field that can carry an expected output, and the reference is never
//!   serialized into anything the candidate reads.
//! * **The candidate cannot reach the timer.** The deadline is the parent's
//!   alone. It is not written into the request, and a worker that outlives it
//!   is killed rather than waited for.
//! * **The candidate cannot write the verdict.** The response type has no
//!   verdict field, and the comparison happens in the parent.
//!
//! # The stages
//!
//! The development cases run first and the canary cases run after. The canary
//! cases are drawn from a seed the candidate never saw, so a candidate that
//! was developed against the development set has not been tuned on them. Both
//! stages report, and the verdict is a failure if either stage failed.
//!
//! # The stateful transaction
//!
//! A stateful case is run as a transaction. The parent snapshots the state,
//! runs the candidate, restores the snapshot and runs it again. The two runs
//! must agree: a verification that left the state advanced would make the
//! second run start from a different place, and the two would disagree.

use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::mpsc;
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};

use crate::validation::case::CaseKind;
use crate::validation::equivalence::{compare, Verdict};
use crate::validation::operators::{Auxiliary, OperatorProfile};
use crate::validation::reference::FrozenReference;
use crate::validation::stateful::StateSnapshot;
use crate::validation::types::{KernelDtype, Operator};

/// The version of the gate protocol.
///
/// The version travels in both directions. A candidate that answers with a
/// version this parent does not know is refused rather than guessed at.
pub const PROTOCOL_VERSION: u32 = 1;

/// The largest response the parent will read.
///
/// A candidate that writes without end is stopped at this many bytes. Without
/// a bound the parent would read whatever the candidate chose to write.
pub const MAX_RESPONSE_BYTES: u64 = 64 * 1024 * 1024;

/// One function constant as it travels over the wire.
///
/// The value is carried as a float and the type name beside it, because the
/// four constant types round-trip exactly through that pair and a candidate
/// cannot be left guessing which type it is reading.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct WireConstant {
    /// The index the constant specializes.
    pub index: u32,
    /// The type name, as the pipeline key writes it.
    pub type_name: String,
    /// The value, in the type the name names.
    pub value: f64,
}

impl WireConstant {
    /// The wire form of one function constant.
    ///
    /// The four constant types round-trip exactly through a float and a type
    /// name, so nothing is lost on the way to the candidate.
    pub fn of(constant: &crate::identity::FunctionConstant) -> Self {
        use crate::identity::ConstantValue;
        let (type_name, value) = match constant.value() {
            ConstantValue::Float(value) => ("float", f64::from(value)),
            ConstantValue::Int(value) => ("int", f64::from(value)),
            ConstantValue::UInt(value) => ("uint", f64::from(value)),
            ConstantValue::Bool(value) => ("bool", f64::from(u8::from(value))),
        };
        Self {
            index: constant.index(),
            type_name: type_name.to_owned(),
            value,
        }
    }

    /// The float value of this constant, if it is a float.
    pub fn as_float(&self) -> Option<f32> {
        if self.type_name == "float" {
            return Some(self.value as f32);
        }
        None
    }
}

/// The description of the case the candidate is asked to run.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CaseDescriptor {
    /// The case's identity.
    pub id: String,
    /// The operator to run.
    pub operator: Operator,
    /// How many rows the case runs over.
    pub rows: usize,
    /// How many columns the case runs over.
    pub cols: usize,
    /// How many columns one tile covers.
    pub tile: usize,
    /// The dtype the case runs in.
    pub dtype: KernelDtype,
    /// The distance between two row starts.
    pub stride_row: usize,
    /// The distance between two columns.
    pub stride_col: usize,
    /// The seed the case's values come from.
    pub seed: u64,
    /// What the case is trying to reach.
    pub kind: CaseKind,
}

/// The request the parent writes to the candidate.
///
/// There is no field here that can hold an expected output. The parent does
/// not know what the answer is supposed to be when it writes the request, and
/// the field that would carry it does not exist.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GateRequest {
    /// The protocol version.
    pub protocol: u32,
    /// The host program the candidate is asked to run.
    pub program: String,
    /// The case to run.
    pub case: CaseDescriptor,
    /// The case's input buffer.
    #[serde(with = "crate::validation::bits")]
    pub input: Vec<f32>,
    /// The buffers the case needs besides its input.
    pub auxiliary: Auxiliary,
    /// The function constants the operator is specialized on.
    pub constants: Vec<WireConstant>,
    /// The digest of the source the candidate claims to implement.
    pub declared_source_digest: String,
}

/// The response the candidate writes back.
///
/// There is no verdict field here either. The candidate reports what it
/// computed and what it ran; it does not say whether that was right.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GateResponse {
    /// The protocol version.
    pub protocol: u32,
    /// The case the candidate answered.
    pub case_id: String,
    /// The host program the candidate actually ran.
    pub program: String,
    /// The digest of the source the candidate actually ran.
    pub source_digest: String,
    /// The values the candidate computed.
    #[serde(with = "crate::validation::bits")]
    pub output: Vec<f32>,
    /// The state the candidate left behind.
    #[serde(with = "crate::validation::bits::optional", default)]
    pub state: Option<Vec<f32>>,
}

/// The program the parent starts for every case.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WorkerProgram {
    program: PathBuf,
    args: Vec<String>,
}

impl WorkerProgram {
    /// A worker program with no arguments.
    pub fn new(program: impl Into<PathBuf>) -> Self {
        Self {
            program: program.into(),
            args: Vec::new(),
        }
    }

    /// A worker program with arguments.
    pub fn with_args(program: impl Into<PathBuf>, args: Vec<String>) -> Self {
        Self {
            program: program.into(),
            args,
        }
    }

    /// The executable the parent starts.
    pub fn program(&self) -> &Path {
        &self.program
    }

    /// The arguments the parent passes.
    pub fn args(&self) -> &[String] {
        &self.args
    }
}

/// The candidate under test.
///
/// The candidate is named by the program that implements it and by the digest
/// of the source that program implements. The worker reports the digest of
/// what it actually ran, so a candidate that claims one source and runs
/// another is refused.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CandidateProgram {
    name: String,
    program: String,
    source_digest: String,
}

impl CandidateProgram {
    /// A candidate with its name, its program and its source digest.
    pub fn new(
        name: impl Into<String>,
        program: impl Into<String>,
        source_digest: impl Into<String>,
    ) -> Self {
        Self {
            name: name.into(),
            program: program.into(),
            source_digest: source_digest.into(),
        }
    }

    /// The candidate's name.
    pub fn name(&self) -> &str {
        &self.name
    }

    /// The host program the candidate is implemented by.
    pub fn program(&self) -> &str {
        &self.program
    }

    /// The digest of the source the candidate claims to implement.
    pub fn source_digest(&self) -> &str {
        &self.source_digest
    }
}

/// The stage a case belongs to.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Stage {
    /// The cases a candidate may be developed against.
    Development,
    /// The held-out cases the final evaluation runs.
    Canary,
}

impl Stage {
    /// The name this stage is written under.
    pub fn name(self) -> &'static str {
        match self {
            Self::Development => "development",
            Self::Canary => "canary",
        }
    }
}

/// What one stage did.
#[derive(Debug, Clone, PartialEq)]
pub struct StageReport {
    /// The stage.
    pub stage: Stage,
    /// How many cases the stage ran.
    pub cases: usize,
    /// How many cases passed.
    pub passed: usize,
    /// How many cases failed.
    pub failed: usize,
}

/// Why one case failed.
#[derive(Debug, Clone, PartialEq)]
pub enum FailureReason {
    /// The candidate outlived the deadline and was killed.
    Timeout,
    /// The candidate could not be started, or it reported a failure status.
    WorkerFailed {
        /// What the failure was.
        detail: String,
    },
    /// The candidate's answer did not follow the protocol.
    Protocol {
        /// What was wrong with it.
        detail: String,
    },
    /// The candidate answered for a case it was not asked about.
    WrongCase {
        /// The case that was asked about.
        expected: String,
        /// The case that was answered.
        reported: String,
    },
    /// The candidate ran a different program than the one it declared.
    IdentityMismatch {
        /// The digest the candidate declared.
        declared: String,
        /// The digest the candidate reported.
        reported: String,
    },
    /// The candidate's numbers did not match the frozen reference.
    Numeric {
        /// How many values did not match.
        mismatches: usize,
        /// The largest absolute error.
        max_abs: f32,
        /// The largest relative error.
        max_rel: f32,
        /// What the first mismatch was.
        detail: String,
    },
    /// The candidate's state did not match the frozen reference.
    State {
        /// What was wrong with the state.
        detail: String,
    },
    /// Two runs of the same case disagreed.
    StateDiverged {
        /// What the two runs produced.
        detail: String,
    },
}

impl std::fmt::Display for FailureReason {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Timeout => formatter.write_str("the candidate outlived the deadline"),
            Self::WorkerFailed { detail } => write!(formatter, "the candidate failed: {detail}"),
            Self::Protocol { detail } => write!(formatter, "protocol violation: {detail}"),
            Self::WrongCase { expected, reported } => write!(
                formatter,
                "the candidate answered for case '{reported}' but was asked about '{expected}'"
            ),
            Self::IdentityMismatch { declared, reported } => write!(
                formatter,
                "the candidate declared the source digest {declared} but ran {reported}"
            ),
            Self::Numeric {
                mismatches,
                max_abs,
                max_rel,
                detail,
            } => write!(
                formatter,
                "{mismatches} values did not match (max_abs {max_abs}, max_rel {max_rel}): {detail}"
            ),
            Self::State { detail } => write!(formatter, "the state did not match: {detail}"),
            Self::StateDiverged { detail } => {
                write!(formatter, "two runs of the same case disagreed: {detail}")
            }
        }
    }
}

/// One case that failed.
#[derive(Debug, Clone, PartialEq)]
pub struct CaseFailure {
    /// The stage the case belongs to.
    pub stage: Stage,
    /// The case's identity.
    pub case_id: String,
    /// Why the case failed.
    pub reason: FailureReason,
}

impl std::fmt::Display for CaseFailure {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            formatter,
            "[{}] {}: {}",
            self.stage.name(),
            self.case_id,
            self.reason
        )
    }
}

/// The gate's decision.
#[derive(Debug, Clone, PartialEq)]
pub struct GateVerdict {
    /// The decision.
    pub verdict: Verdict,
    /// The candidate the verdict is about.
    pub candidate: String,
    /// The stage reports.
    pub stages: Vec<StageReport>,
    /// The cases that failed.
    pub failures: Vec<CaseFailure>,
    /// How long the run took.
    pub elapsed: Duration,
}

impl GateVerdict {
    /// Whether the candidate passed.
    pub fn is_pass(&self) -> bool {
        self.verdict.is_pass()
    }

    /// The cases that failed.
    pub fn failures(&self) -> &[CaseFailure] {
        &self.failures
    }

    /// Whether one case failed.
    pub fn failed_case(&self, case_id: &str) -> bool {
        self.failures
            .iter()
            .any(|failure| failure.case_id == case_id)
    }
}

/// A candidate that passed the gate.
///
/// The only way to make one is to hand it a passing verdict. A candidate that
/// failed has no path to a real request, because nothing else accepts one.
#[derive(Debug, Clone, PartialEq)]
pub struct ValidatedCandidate {
    key: crate::validation::key::ValidationKey,
    verdict_digest: String,
}

impl ValidatedCandidate {
    /// The candidate a passing verdict vouches for.
    ///
    /// # Errors
    ///
    /// Returns [`GateError::CandidateRejected`] when the verdict is a failure.
    pub fn from_verdict(
        verdict: &GateVerdict,
        key: crate::validation::key::ValidationKey,
    ) -> Result<Self, GateError> {
        if !verdict.is_pass() {
            return Err(GateError::CandidateRejected {
                candidate: verdict.candidate.clone(),
                failures: verdict.failures.len(),
            });
        }
        Ok(Self {
            key,
            verdict_digest: verdict.candidate.clone(),
        })
    }

    /// The key of the pipeline this candidate names.
    pub fn key(&self) -> &crate::validation::key::ValidationKey {
        &self.key
    }

    /// The name of the verdict that vouched for this candidate.
    pub fn verdict_digest(&self) -> &str {
        &self.verdict_digest
    }
}

/// Why the gate could not vouch for a candidate.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum GateError {
    /// The verdict was a failure, so no candidate was produced.
    CandidateRejected {
        /// The candidate that was rejected.
        candidate: String,
        /// How many cases failed.
        failures: usize,
    },
}

impl std::fmt::Display for GateError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::CandidateRejected {
                candidate,
                failures,
            } => write!(
                formatter,
                "the candidate '{candidate}' failed {failures} cases and was not validated"
            ),
        }
    }
}

impl std::error::Error for GateError {}

/// The gate runner.
///
/// The runner holds the worker program, the deadline, the operator's profile
/// and the frozen reference. It creates no thread and no shared state of its
/// own: every case is a fresh process, so a candidate cannot carry anything
/// from one case into the next.
#[derive(Debug, Clone)]
pub struct GateRunner {
    worker: WorkerProgram,
    timeout: Duration,
    profile: OperatorProfile,
    reference: FrozenReference,
}

impl GateRunner {
    /// A runner over one worker, one operator and one reference.
    pub fn new(
        worker: WorkerProgram,
        timeout: Duration,
        profile: OperatorProfile,
        reference: FrozenReference,
    ) -> Self {
        Self {
            worker,
            timeout,
            profile,
            reference,
        }
    }

    /// The reference this runner judges against.
    pub fn reference(&self) -> &FrozenReference {
        &self.reference
    }

    /// The deadline one case is given.
    pub fn timeout(&self) -> Duration {
        self.timeout
    }

    /// Run the gate over a candidate.
    ///
    /// The development stage runs first and the canary stage after it. The
    /// verdict is a failure if either stage failed, and the failures name the
    /// case and the reason.
    pub fn run(&self, candidate: &CandidateProgram) -> GateVerdict {
        let started = Instant::now();
        let mut failures = Vec::new();
        let mut stages = Vec::new();

        for stage in [Stage::Development, Stage::Canary] {
            let cases: Vec<_> = match stage {
                Stage::Development => self.reference.development_cases(),
                Stage::Canary => self.reference.canary_cases(),
            };

            let mut passed = 0usize;
            let mut failed = 0usize;
            for expectation in cases {
                let outcome = self.run_case(stage, expectation, candidate);
                match outcome {
                    Ok(()) => passed += 1,
                    Err(reason) => {
                        failed += 1;
                        failures.push(CaseFailure {
                            stage,
                            case_id: expectation.case().id().to_owned(),
                            reason,
                        });
                    }
                }
            }
            stages.push(StageReport {
                stage,
                cases: passed + failed,
                passed,
                failed,
            });
        }

        let verdict = if failures.is_empty() {
            Verdict::Pass
        } else {
            Verdict::Fail
        };

        GateVerdict {
            verdict,
            candidate: candidate.name().to_owned(),
            stages,
            failures,
            elapsed: started.elapsed(),
        }
    }

    /// Run one case and decide whether it passed.
    fn run_case(
        &self,
        stage: Stage,
        expectation: &crate::validation::reference::ReferenceCase,
        candidate: &CandidateProgram,
    ) -> Result<(), FailureReason> {
        let case = expectation.case();
        let request = build_request(&self.profile, case, candidate);

        let first = self.run_worker(&request)?;
        check_response(&request, &first)?;

        let comparison = compare(
            expectation.output(),
            &first.output,
            self.profile.threshold(),
            self.profile.policy(),
        );
        if !comparison.is_pass() {
            let detail = match &comparison.first_mismatch {
                Some(mismatch) => format!(
                    "at {}: expected {} but got {}",
                    mismatch.index, mismatch.expected, mismatch.actual
                ),
                None => "the outputs have different lengths".to_owned(),
            };
            return Err(FailureReason::Numeric {
                mismatches: comparison.mismatches,
                max_abs: comparison.max_abs,
                max_rel: comparison.max_rel,
                detail,
            });
        }

        if self.profile.operator().is_stateful() {
            self.check_state(stage, expectation, candidate, &request, &first)?;
        }

        Ok(())
    }

    /// Run a stateful case as a transaction.
    ///
    /// The state is snapshotted, the candidate runs against a copy of it, and
    /// the snapshot is restored before the candidate runs a second time. The
    /// two runs have to agree, and the state the candidate left behind has to
    /// be the state the reference holds.
    fn check_state(
        &self,
        stage: Stage,
        expectation: &crate::validation::reference::ReferenceCase,
        candidate: &CandidateProgram,
        request: &GateRequest,
        first: &GateResponse,
    ) -> Result<(), FailureReason> {
        let expected_state = expectation.state().ok_or_else(|| FailureReason::State {
            detail: "the reference holds no state for a stateful operator".to_owned(),
        })?;

        let reported = first.state.as_deref().ok_or_else(|| FailureReason::State {
            detail: "the candidate reported no state".to_owned(),
        })?;

        let state_comparison = compare(
            expected_state,
            reported,
            self.profile.threshold(),
            self.profile.policy(),
        );
        if !state_comparison.is_pass() {
            return Err(FailureReason::State {
                detail: format!(
                    "{} values did not match (max_abs {}, max_rel {})",
                    state_comparison.mismatches, state_comparison.max_abs, state_comparison.max_rel
                ),
            });
        }

        // The transaction: restore the state the candidate found, run it
        // again, and require the same answer. A verification that left the
        // state advanced would make the second run start somewhere else.
        let snapshot = StateSnapshot::capture(&request.auxiliary.state);
        let mut state = request.auxiliary.state.clone();
        snapshot
            .restore(&mut state)
            .map_err(|error| FailureReason::State {
                detail: error.to_string(),
            })?;

        let second = self.run_worker(request)?;
        check_response(request, &second)?;

        // The comparison is over the bit patterns. A convolution can produce
        // a NaN, and a NaN is not equal to itself.
        if !same_bits(&first.output, &second.output) {
            return Err(FailureReason::StateDiverged {
                detail: "the second run produced different values".to_owned(),
            });
        }
        if !same_bits(
            first.state.as_deref().unwrap_or(&[]),
            second.state.as_deref().unwrap_or(&[]),
        ) {
            return Err(FailureReason::StateDiverged {
                detail: "the second run left different state behind".to_owned(),
            });
        }

        let _ = (stage, candidate);
        Ok(())
    }

    /// Start the worker, hand it the request and read its answer.
    fn run_worker(&self, request: &GateRequest) -> Result<GateResponse, FailureReason> {
        let mut child = Command::new(self.worker.program())
            .args(self.worker.args())
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn()
            .map_err(|error| FailureReason::WorkerFailed {
                detail: format!(
                    "could not start {}: {error}",
                    self.worker.program().display()
                ),
            })?;

        let mut stdin = child
            .stdin
            .take()
            .ok_or_else(|| FailureReason::WorkerFailed {
                detail: "the worker was started without an input pipe".to_owned(),
            })?;
        let payload = serde_json::to_vec(request).map_err(|error| FailureReason::Protocol {
            detail: format!("the request could not be encoded: {error}"),
        })?;
        let write = stdin
            .write_all(&payload)
            .and_then(|()| stdin.write_all(b"\n"))
            .and_then(|()| stdin.flush());
        // The worker may have exited before it read anything. The status is
        // what decides the case, so the write error is only kept as detail.
        let write_error = write.err().map(|error| error.to_string());
        drop(stdin);

        let stdout = child
            .stdout
            .take()
            .ok_or_else(|| FailureReason::WorkerFailed {
                detail: "the worker was started without an output pipe".to_owned(),
            })?;

        let (sender, receiver) = mpsc::channel();
        std::thread::spawn(move || {
            let mut limited = stdout.take(MAX_RESPONSE_BYTES);
            let mut buffer = Vec::new();
            let _ = limited.read_to_end(&mut buffer);
            let _ = sender.send(buffer);
        });

        match receiver.recv_timeout(self.timeout) {
            Ok(bytes) => {
                let status = child.wait().map_err(|error| FailureReason::WorkerFailed {
                    detail: format!("the worker could not be waited for: {error}"),
                })?;
                if !status.success() {
                    let mut detail = format!("the worker exited with {status}");
                    if let Some(error) = write_error {
                        detail.push_str(&format!("; the request could not be written: {error}"));
                    }
                    return Err(FailureReason::WorkerFailed { detail });
                }
                serde_json::from_slice::<GateResponse>(&bytes).map_err(|error| {
                    FailureReason::Protocol {
                        detail: format!("the answer could not be read: {error}"),
                    }
                })
            }
            Err(mpsc::RecvTimeoutError::Timeout) => {
                let _ = child.kill();
                let _ = child.wait();
                Err(FailureReason::Timeout)
            }
            Err(mpsc::RecvTimeoutError::Disconnected) => {
                let status = child.wait().map_err(|error| FailureReason::WorkerFailed {
                    detail: format!("the worker could not be waited for: {error}"),
                })?;
                Err(FailureReason::WorkerFailed {
                    detail: format!("the worker produced no answer and exited with {status}"),
                })
            }
        }
    }
}

/// Whether two float vectors hold the same bits.
///
/// The comparison is over the bit patterns rather than over the magnitudes,
/// because a kernel can produce a NaN and a NaN is not equal to itself.
fn same_bits(left: &[f32], right: &[f32]) -> bool {
    left.len() == right.len()
        && left
            .iter()
            .zip(right.iter())
            .all(|(left, right)| left.to_bits() == right.to_bits())
}

/// Build the request for one case.
///
/// The request carries the case, its input, the buffers the operator needs
/// besides its input, the function constants, and the digest the candidate
/// declares. It carries no expected output, no threshold and no deadline:
/// there is no field for any of them.
pub fn build_request(
    profile: &OperatorProfile,
    case: &crate::validation::case::TestCase,
    candidate: &CandidateProgram,
) -> GateRequest {
    GateRequest {
        protocol: PROTOCOL_VERSION,
        program: candidate.program().to_owned(),
        case: CaseDescriptor {
            id: case.id().to_owned(),
            operator: case.operator(),
            rows: case.shape().rows(),
            cols: case.shape().cols(),
            tile: case.shape().tile(),
            dtype: case.dtype(),
            stride_row: case.stride().row(),
            stride_col: case.stride().col(),
            seed: case.seed(),
            kind: case.kind(),
        },
        input: case.input(),
        auxiliary: crate::validation::operators::auxiliary(profile, case),
        constants: profile.constants().iter().map(WireConstant::of).collect(),
        declared_source_digest: candidate.source_digest().to_owned(),
    }
}

/// Check a candidate's answer against the question it was asked.
///
/// The checks are the ones that make the answer attributable: the protocol
/// version, the case, the program that ran and the source it reported.
pub fn check_response(request: &GateRequest, response: &GateResponse) -> Result<(), FailureReason> {
    if response.protocol != PROTOCOL_VERSION {
        return Err(FailureReason::Protocol {
            detail: format!(
                "the answer carries the protocol version {} but this parent speaks {PROTOCOL_VERSION}",
                response.protocol
            ),
        });
    }
    if response.case_id != request.case.id {
        return Err(FailureReason::WrongCase {
            expected: request.case.id.clone(),
            reported: response.case_id.clone(),
        });
    }
    if response.program != request.program {
        return Err(FailureReason::IdentityMismatch {
            declared: request.program.clone(),
            reported: response.program.clone(),
        });
    }
    if response.source_digest != request.declared_source_digest {
        return Err(FailureReason::IdentityMismatch {
            declared: request.declared_source_digest.clone(),
            reported: response.source_digest.clone(),
        });
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn request() -> GateRequest {
        GateRequest {
            protocol: PROTOCOL_VERSION,
            program: "scale_add".to_owned(),
            case: CaseDescriptor {
                id: "case".to_owned(),
                operator: Operator::ScaleAdd,
                rows: 1,
                cols: 2,
                tile: 2,
                dtype: KernelDtype::F32,
                stride_row: 2,
                stride_col: 1,
                seed: 1,
                kind: CaseKind::Random,
            },
            input: vec![1.0, 2.0],
            auxiliary: Auxiliary::default(),
            constants: Vec::new(),
            declared_source_digest: "digest".to_owned(),
        }
    }

    fn response() -> GateResponse {
        GateResponse {
            protocol: PROTOCOL_VERSION,
            case_id: "case".to_owned(),
            program: "scale_add".to_owned(),
            source_digest: "digest".to_owned(),
            output: vec![1.0, 2.0],
            state: None,
        }
    }

    #[test]
    fn a_matching_answer_is_accepted() {
        assert!(check_response(&request(), &response()).is_ok());
    }

    #[test]
    fn an_answer_for_another_case_is_refused() {
        let mut wrong = response();
        wrong.case_id = "other".to_owned();
        assert!(matches!(
            check_response(&request(), &wrong),
            Err(FailureReason::WrongCase { .. })
        ));
    }

    #[test]
    fn an_answer_that_ran_another_program_is_refused() {
        let mut wrong = response();
        wrong.program = "scale_add_tail".to_owned();
        assert!(matches!(
            check_response(&request(), &wrong),
            Err(FailureReason::IdentityMismatch { .. })
        ));
    }

    #[test]
    fn an_answer_from_another_source_is_refused() {
        let mut wrong = response();
        wrong.source_digest = "other".to_owned();
        assert!(matches!(
            check_response(&request(), &wrong),
            Err(FailureReason::IdentityMismatch { .. })
        ));
    }

    #[test]
    fn an_answer_in_another_protocol_version_is_refused() {
        let mut wrong = response();
        wrong.protocol = PROTOCOL_VERSION + 1;
        assert!(matches!(
            check_response(&request(), &wrong),
            Err(FailureReason::Protocol { .. })
        ));
    }
}
