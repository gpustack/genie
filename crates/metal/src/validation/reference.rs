//! The frozen reference and the registry that holds it.
//!
//! The reference is the statement of what the baseline produces. It is
//! frozen: it carries the cases it covers and a digest over exactly what it
//! covers, and the registry refuses a reference that cannot prove its own
//! integrity.
//!
//! Two properties matter and both are enforced here.
//!
//! **A reference proves itself.** The digest is computed over the cases, the
//! operator, the version and every expected value. A reference whose content
//! does not reproduce its digest is refused, so a reference that was edited
//! after it was frozen cannot be used as evidence.
//!
//! **One operator, one reference.** Registering a second reference for an
//! operator that already has one is refused rather than resolved by a rule
//! the caller cannot see. Which reference is in force has to be a fact, not
//! a question of which one was registered last.

use std::collections::BTreeMap;
use std::fmt;

use serde::{Deserialize, Serialize};

use crate::identity::StreamingDigest;
use crate::validation::case::{CaseGenerator, TestCase};
use crate::validation::operators::{auxiliary, reference_outcome, OperatorProfile};
use crate::validation::types::Operator;

/// The schema version this crate writes and accepts for a frozen reference.
///
/// A record carrying any other version is refused rather than guessed at.
pub const REFERENCE_SCHEMA_VERSION: u32 = 1;

/// One case and what the reference holds for it.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ReferenceCase {
    case: TestCase,
    #[serde(with = "crate::validation::bits")]
    output: Vec<f32>,
    #[serde(with = "crate::validation::bits::optional", default)]
    state: Option<Vec<f32>>,
}

impl PartialEq for ReferenceCase {
    fn eq(&self, other: &Self) -> bool {
        // The comparison is over the bit patterns. A reference holds NaN
        // values on purpose, and NaN is not equal to itself.
        self.case == other.case
            && self.output.len() == other.output.len()
            && self
                .output
                .iter()
                .zip(other.output.iter())
                .all(|(left, right)| left.to_bits() == right.to_bits())
            && match (&self.state, &other.state) {
                (None, None) => true,
                (Some(left), Some(right)) => {
                    left.len() == right.len()
                        && left
                            .iter()
                            .zip(right.iter())
                            .all(|(left, right)| left.to_bits() == right.to_bits())
                }
                _ => false,
            }
    }
}

impl Eq for ReferenceCase {}

impl ReferenceCase {
    /// A reference case with the expected output and, for a stateful
    /// operator, the expected state.
    pub fn new(case: TestCase, output: Vec<f32>, state: Option<Vec<f32>>) -> Self {
        Self {
            case,
            output,
            state,
        }
    }

    /// The case this expectation belongs to.
    pub fn case(&self) -> &TestCase {
        &self.case
    }

    /// The values the reference expects the output buffer to hold.
    pub fn output(&self) -> &[f32] {
        &self.output
    }

    /// The values the reference expects the state buffer to hold.
    pub fn state(&self) -> Option<&[f32]> {
        self.state.as_deref()
    }
}

/// A frozen set of expectations for one operator.
///
/// The reference is a durable artifact: it is written to disk, read back, and
/// used as evidence. That is why it carries a schema version and a digest
/// over its own content. A record that was edited after it was frozen no
/// longer reproduces its digest, and the registry refuses it.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FrozenReference {
    schema_version: u32,
    operator: Operator,
    version: u32,
    digest: String,
    cases: Vec<ReferenceCase>,
}

impl PartialEq for FrozenReference {
    fn eq(&self, other: &Self) -> bool {
        // Two references are the same when they name the same operator at the
        // same version with the same digest. The digest covers the content,
        // so this says what the content is without comparing NaNs.
        self.operator == other.operator
            && self.version == other.version
            && self.digest == other.digest
    }
}

impl Eq for FrozenReference {}

impl FrozenReference {
    /// Freeze a reference over the given cases.
    ///
    /// The digest is computed here, so a frozen reference always agrees with
    /// itself.
    pub fn freeze(operator: Operator, version: u32, cases: Vec<ReferenceCase>) -> Self {
        let digest = compute_digest(operator, version, &cases);
        Self {
            schema_version: REFERENCE_SCHEMA_VERSION,
            operator,
            version,
            digest,
            cases,
        }
    }

    /// Freeze the reference for one operator by running the frozen semantics
    /// over the generator's case set.
    ///
    /// The development cases and the canary cases are frozen together, so a
    /// reference carries both and the canary cases are marked rather than
    /// kept in a second place.
    pub fn freeze_from_cases(
        profile: &OperatorProfile,
        generator: &CaseGenerator,
        version: u32,
    ) -> Self {
        let mut cases = Vec::new();
        for case in generator
            .development_cases(profile.operator())
            .into_iter()
            .chain(generator.canary_cases(profile.operator()))
        {
            let inputs = case.input();
            let buffers = auxiliary(profile, &case);
            let outcome = reference_outcome(profile, &case, &inputs, &buffers);
            cases.push(ReferenceCase::new(case, outcome.output, outcome.state));
        }
        Self::freeze(profile.operator(), version, cases)
    }

    /// The operator this reference describes.
    pub fn operator(&self) -> Operator {
        self.operator
    }

    /// The schema version this reference was written under.
    pub fn schema_version(&self) -> u32 {
        self.schema_version
    }

    /// Serialize this reference.
    ///
    /// # Errors
    ///
    /// Returns [`ReferenceError::Encode`] when the reference could not be
    /// written as JSON.
    pub fn to_json(&self) -> Result<String, ReferenceError> {
        serde_json::to_string(self).map_err(|error| ReferenceError::Encode(error.to_string()))
    }

    /// Parse a reference, refusing a schema version this crate does not know.
    ///
    /// # Errors
    ///
    /// Returns [`ReferenceError::UnknownSchemaVersion`] for an unknown
    /// version and [`ReferenceError::Malformed`] for bytes that are not the
    /// JSON this schema describes.
    pub fn from_json(json: &str) -> Result<Self, ReferenceError> {
        let reference: Self = serde_json::from_str(json)
            .map_err(|error| ReferenceError::Malformed(error.to_string()))?;
        if reference.schema_version != REFERENCE_SCHEMA_VERSION {
            return Err(ReferenceError::UnknownSchemaVersion {
                found: reference.schema_version,
                supported: REFERENCE_SCHEMA_VERSION,
            });
        }
        Ok(reference)
    }

    /// The version this reference was frozen at.
    pub fn version(&self) -> u32 {
        self.version
    }

    /// The digest over this reference's content.
    pub fn digest(&self) -> &str {
        &self.digest
    }

    /// Every case the reference covers.
    pub fn cases(&self) -> &[ReferenceCase] {
        &self.cases
    }

    /// The cases a candidate may be developed against.
    ///
    /// The held-out cases are not among them. The canary is drawn from a
    /// different seed, so a candidate that was developed against this view
    /// has not seen them.
    pub fn development_cases(&self) -> Vec<&ReferenceCase> {
        self.cases
            .iter()
            .filter(|case| !case.case().is_held_out())
            .collect()
    }

    /// The held-out cases the final evaluation runs.
    pub fn canary_cases(&self) -> Vec<&ReferenceCase> {
        self.cases
            .iter()
            .filter(|case| case.case().is_held_out())
            .collect()
    }

    /// The expectation for one case id.
    pub fn case(&self, id: &str) -> Option<&ReferenceCase> {
        self.cases.iter().find(|case| case.case().id() == id)
    }

    /// Check that the reference still reproduces its own digest.
    ///
    /// # Errors
    ///
    /// Returns [`ReferenceError::DigestMismatch`] when the content no longer
    /// hashes to the recorded digest.
    pub fn verify(&self) -> Result<(), ReferenceError> {
        let found = compute_digest(self.operator, self.version, &self.cases);
        if found == self.digest {
            return Ok(());
        }
        Err(ReferenceError::DigestMismatch {
            recorded: self.digest.clone(),
            found,
        })
    }
}

/// The digest over one reference's content.
///
/// Every field is framed with its length, so no two different contents can
/// produce the same stream by moving a boundary between two fields.
fn compute_digest(operator: Operator, version: u32, cases: &[ReferenceCase]) -> String {
    let mut digest = StreamingDigest::new();
    digest.update_framed(operator.name().as_bytes());
    digest.update_framed(&version.to_be_bytes());
    digest.update_framed(&cases.len().to_be_bytes());

    for case in cases {
        let descriptor = case.case();
        digest.update_framed(descriptor.id().as_bytes());
        digest.update_framed(&descriptor.shape().rows().to_be_bytes());
        digest.update_framed(&descriptor.shape().cols().to_be_bytes());
        digest.update_framed(&descriptor.shape().tile().to_be_bytes());
        digest.update_framed(descriptor.dtype().name().as_bytes());
        digest.update_framed(&descriptor.stride().row().to_be_bytes());
        digest.update_framed(&descriptor.stride().col().to_be_bytes());
        digest.update_framed(&descriptor.seed().to_be_bytes());
        digest.update_framed(descriptor.kind().name().as_bytes());
        digest.update_framed(&[u8::from(descriptor.is_held_out())]);
        for value in case.output() {
            digest.update_framed(&value.to_bits().to_be_bytes());
        }
        match case.state() {
            Some(state) => {
                digest.update_framed(b"state");
                for value in state {
                    digest.update_framed(&value.to_bits().to_be_bytes());
                }
            }
            None => {
                digest.update_framed(b"no-state");
            }
        }
    }

    digest.finish_hex()
}

/// The registry of frozen references.
#[derive(Debug, Clone, Default)]
pub struct ReferenceRegistry {
    entries: BTreeMap<Operator, FrozenReference>,
}

impl ReferenceRegistry {
    /// An empty registry.
    pub fn new() -> Self {
        Self {
            entries: BTreeMap::new(),
        }
    }

    /// Register one reference.
    ///
    /// # Errors
    ///
    /// Returns [`ReferenceError::DigestMismatch`] when the reference does not
    /// reproduce its own digest, and [`ReferenceError::DuplicateOperator`]
    /// when the operator already has a reference.
    pub fn register(&mut self, reference: FrozenReference) -> Result<(), ReferenceError> {
        reference.verify()?;
        let operator = reference.operator();
        if self.entries.contains_key(&operator) {
            return Err(ReferenceError::DuplicateOperator(operator));
        }
        self.entries.insert(operator, reference);
        Ok(())
    }

    /// The reference for one operator, if there is one.
    pub fn get(&self, operator: &Operator) -> Option<&FrozenReference> {
        self.entries.get(operator)
    }

    /// The reference for one operator.
    ///
    /// # Errors
    ///
    /// Returns [`ReferenceError::NoReference`] when the operator has none.
    pub fn require(&self, operator: &Operator) -> Result<&FrozenReference, ReferenceError> {
        self.entries
            .get(operator)
            .ok_or(ReferenceError::NoReference(*operator))
    }

    /// How many references the registry holds.
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Whether the registry holds no references.
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }
}

/// Why a reference could not be registered or used.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ReferenceError {
    /// The reference's content does not reproduce its digest.
    DigestMismatch {
        /// The digest the reference records.
        recorded: String,
        /// The digest its content actually hashes to.
        found: String,
    },
    /// The operator already has a reference.
    DuplicateOperator(Operator),
    /// The reference for one operator has no reference.
    NoReference(Operator),
    /// The bytes are not the JSON this schema describes.
    Malformed(String),
    /// The record could not be written.
    Encode(String),
    /// The record carries a schema version this crate does not know.
    UnknownSchemaVersion {
        /// The version the record carries.
        found: u32,
        /// The version this crate writes and accepts.
        supported: u32,
    },
}

impl fmt::Display for ReferenceError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::DigestMismatch { recorded, found } => write!(
                formatter,
                "the reference records the digest {recorded} but its content hashes to {found}"
            ),
            Self::DuplicateOperator(operator) => {
                write!(formatter, "operator '{operator}' already has a reference")
            }
            Self::NoReference(operator) => {
                write!(formatter, "operator '{operator}' has no frozen reference")
            }
            Self::Malformed(detail) => {
                write!(formatter, "malformed reference: {detail}")
            }
            Self::Encode(detail) => {
                write!(formatter, "could not encode the reference: {detail}")
            }
            Self::UnknownSchemaVersion { found, supported } => write!(
                formatter,
                "unknown reference schema version {found}; this crate supports {supported}"
            ),
        }
    }
}

impl std::error::Error for ReferenceError {}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_frozen_reference_verifies() {
        let profile = OperatorProfile::for_operator(Operator::ScaleAdd);
        let generator = CaseGenerator::new(19);
        let reference = FrozenReference::freeze_from_cases(&profile, &generator, 1);
        assert!(reference.verify().is_ok());
    }

    #[test]
    fn a_reference_whose_content_changed_is_refused() {
        let profile = OperatorProfile::for_operator(Operator::ScaleAdd);
        let generator = CaseGenerator::new(19);
        let reference = FrozenReference::freeze_from_cases(&profile, &generator, 1);

        // A record that was edited after it was frozen no longer reproduces
        // the digest it records.
        let json = reference.to_json().expect("the reference encodes");
        let mut record: serde_json::Value = serde_json::from_str(&json).expect("the record parses");
        record["cases"][0]["output"][0] = serde_json::json!(999.0f32.to_bits());
        let tampered = FrozenReference::from_json(&record.to_string()).expect("the record parses");
        assert!(tampered.verify().is_err());
    }

    #[test]
    fn a_reference_survives_a_round_trip_through_json() {
        let profile = OperatorProfile::for_operator(Operator::ScaleAdd);
        let generator = CaseGenerator::new(19);
        let reference = FrozenReference::freeze_from_cases(&profile, &generator, 1);
        let json = reference.to_json().expect("the reference encodes");
        let read = FrozenReference::from_json(&json).expect("the record parses");
        assert_eq!(read, reference);
        assert!(read.verify().is_ok());
    }

    #[test]
    fn two_references_for_one_operator_are_refused() {
        let profile = OperatorProfile::for_operator(Operator::ScaleAdd);
        let generator = CaseGenerator::new(19);
        let reference = FrozenReference::freeze_from_cases(&profile, &generator, 1);
        let mut registry = ReferenceRegistry::new();
        registry
            .register(reference.clone())
            .expect("the first is accepted");
        assert_eq!(
            registry.register(reference),
            Err(ReferenceError::DuplicateOperator(Operator::ScaleAdd))
        );
    }

    #[test]
    fn the_canary_cases_are_not_in_the_development_view() {
        let profile = OperatorProfile::for_operator(Operator::ScaleAdd);
        let generator = CaseGenerator::new(19);
        let reference = FrozenReference::freeze_from_cases(&profile, &generator, 1);
        let development = reference.development_cases();
        let canary = reference.canary_cases();
        assert!(!canary.is_empty());
        for case in &canary {
            assert!(!development
                .iter()
                .any(|other| other.case().id() == case.case().id()));
        }
    }
}
