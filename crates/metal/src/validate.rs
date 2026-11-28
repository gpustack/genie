//! Per-key numerical validation.
//!
//! A pipeline key names one compiled pipeline: the metallib it came from, the
//! function it specializes, the constants it specializes on, the OS build it
//! was compiled under, and the GPU it was compiled for. The validation for
//! that key is the set of cases the pipeline has to reproduce and the
//! thresholds each case is judged under.
//!
//! The key and the reference have to agree. A key for `scale_add` validated
//! against a reference for `conv1d_silu` would prove nothing, so the check
//! is made when the validation is built rather than discovered when the
//! numbers disagree.

use std::time::Duration;

use crate::identity::PipelineKey;
use crate::validation::gate::{CandidateProgram, GateRunner, GateVerdict, WorkerProgram};
use crate::validation::operators::OperatorProfile;
use crate::validation::reference::{FrozenReference, ReferenceCase, ReferenceError};

/// The validation of one pipeline key.
#[derive(Debug, Clone)]
pub struct KeyValidation {
    key: PipelineKey,
    profile: OperatorProfile,
    reference: FrozenReference,
}

impl KeyValidation {
    /// The validation of one key, against one reference.
    ///
    /// # Errors
    ///
    /// Returns [`ValidationError::ReferenceInvalid`] when the reference does
    /// not reproduce its own digest, and [`ValidationError::OperatorMismatch`]
    /// when the reference is for a different operator than the key's
    /// function.
    pub fn new(
        key: PipelineKey,
        profile: OperatorProfile,
        reference: FrozenReference,
    ) -> Result<Self, ValidationError> {
        reference
            .verify()
            .map_err(ValidationError::ReferenceInvalid)?;

        let key_function = key.function_name();
        let reference_function = reference.operator().function_name();
        if key_function != reference_function {
            return Err(ValidationError::OperatorMismatch {
                key_function: key_function.to_owned(),
                reference_function: reference_function.to_owned(),
            });
        }

        Ok(Self {
            key,
            profile,
            reference,
        })
    }

    /// The key this validation is for.
    pub fn key(&self) -> &PipelineKey {
        &self.key
    }

    /// The operator profile the cases are judged under.
    pub fn profile(&self) -> &OperatorProfile {
        &self.profile
    }

    /// The frozen reference the cases are judged against.
    pub fn reference(&self) -> &FrozenReference {
        &self.reference
    }

    /// The cases this key has to satisfy.
    pub fn cases(&self) -> &[ReferenceCase] {
        self.reference.cases()
    }

    /// How many cases this key has to satisfy.
    pub fn case_count(&self) -> usize {
        self.reference.cases().len()
    }

    /// Run the gate for a candidate over this key.
    ///
    /// The runner is built over the worker program and the deadline, and the
    /// verdict is the gate's own.
    pub fn run(
        &self,
        worker: WorkerProgram,
        timeout: Duration,
        candidate: &CandidateProgram,
    ) -> GateVerdict {
        let runner = GateRunner::new(
            worker,
            timeout,
            self.profile.clone(),
            self.reference.clone(),
        );
        runner.run(candidate)
    }
}

/// The report of one key's validation.
#[derive(Debug, Clone, PartialEq)]
pub struct ValidationReport {
    /// The key that was validated.
    pub key: PipelineKey,
    /// The gate's verdict.
    pub verdict: GateVerdict,
    /// How many cases the key has to satisfy.
    pub case_count: usize,
}

impl ValidationReport {
    /// Whether the candidate passed.
    pub fn is_pass(&self) -> bool {
        self.verdict.is_pass()
    }
}

/// Why a validation could not be built.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ValidationError {
    /// The reference does not reproduce its own digest.
    ReferenceInvalid(ReferenceError),
    /// The reference is for a different operator than the key's function.
    OperatorMismatch {
        /// The function the key names.
        key_function: String,
        /// The function the reference covers.
        reference_function: String,
    },
}

impl std::fmt::Display for ValidationError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::ReferenceInvalid(error) => write!(formatter, "{error}"),
            Self::OperatorMismatch {
                key_function,
                reference_function,
            } => write!(
                formatter,
                "the key names '{key_function}' but the reference covers '{reference_function}'"
            ),
        }
    }
}

impl std::error::Error for ValidationError {}
