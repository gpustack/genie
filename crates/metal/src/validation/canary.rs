//! The held-out canary set.
//!
//! The canary is the set a candidate is judged on and was not developed
//! against. It is drawn from its own seed, and the development set is drawn
//! from another one, so the two sets do not overlap and the canary is not
//! reachable from the development seed.
//!
//! The rule is stated here rather than left to whoever freezes a reference:
//! the two seeds must differ, the canary cases are marked as held out, and
//! the development view of a frozen reference leaves them out.

use crate::validation::case::{CaseGenerator, TestCase};
use crate::validation::types::Operator;

/// The held-out cases for one operator.
#[derive(Debug, Clone, PartialEq)]
pub struct CanarySet {
    operator: Operator,
    development_seed: u64,
    seed: u64,
    cases: Vec<TestCase>,
}

impl CanarySet {
    /// Hold out the canary cases the generator's seed produces.
    ///
    /// # Errors
    ///
    /// Returns [`CanaryError::SeedCollision`] when the canary seed and the
    /// development seed are the same, which would make the held-out set
    /// reachable from the development stream.
    pub fn hold_out(generator: &CaseGenerator, operator: Operator) -> Result<Self, CanaryError> {
        Self::from_seeds(operator, generator.seed(), generator.canary_seed())
    }

    /// Hold out a canary set from two stated seeds.
    ///
    /// # Errors
    ///
    /// Returns [`CanaryError::SeedCollision`] when the two seeds are the same.
    pub fn from_seeds(
        operator: Operator,
        development_seed: u64,
        canary_seed: u64,
    ) -> Result<Self, CanaryError> {
        if development_seed == canary_seed {
            return Err(CanaryError::SeedCollision {
                operator,
                seed: canary_seed,
            });
        }
        let generator = CaseGenerator::new(canary_seed);
        let cases = generator.canary_cases(operator);
        Ok(Self {
            operator,
            development_seed,
            seed: canary_seed,
            cases,
        })
    }

    /// The operator this canary belongs to.
    pub fn operator(&self) -> Operator {
        self.operator
    }

    /// The seed the development set was drawn from.
    pub fn development_seed(&self) -> u64 {
        self.development_seed
    }

    /// The seed the canary set was drawn from.
    pub fn seed(&self) -> u64 {
        self.seed
    }

    /// The held-out cases.
    pub fn cases(&self) -> &[TestCase] {
        &self.cases
    }

    /// Whether the canary set is empty.
    pub fn is_empty(&self) -> bool {
        self.cases.is_empty()
    }

    /// Whether a case is one of the held-out cases.
    pub fn contains(&self, case: &TestCase) -> bool {
        self.cases.contains(case)
    }

    /// Whether a seed reaches this canary set.
    ///
    /// Only the canary seed does. A development seed never reaches it, which
    /// is the whole point of holding the set out.
    pub fn is_reachable_from(&self, seed: u64) -> bool {
        seed == self.seed
    }
}

/// Why a canary set could not be held out.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CanaryError {
    /// The canary seed and the development seed are the same.
    SeedCollision {
        /// The operator the canary was held out for.
        operator: Operator,
        /// The seed both streams would read.
        seed: u64,
    },
}

impl std::fmt::Display for CanaryError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::SeedCollision { operator, seed } => write!(
                formatter,
                "the canary seed {seed} for operator '{operator}' is the development seed, \
                 so the held-out set would be reachable from the development stream"
            ),
        }
    }
}

impl std::error::Error for CanaryError {}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_canary_is_not_reachable_from_the_development_seed() {
        let generator = CaseGenerator::new(23);
        let canary = CanarySet::hold_out(&generator, Operator::ScaleAdd).expect("the seeds differ");
        assert!(!canary.is_reachable_from(generator.seed()));
        assert!(canary.is_reachable_from(canary.seed()));
    }

    #[test]
    fn a_canary_that_shares_the_development_seed_is_refused() {
        assert_eq!(
            CanarySet::from_seeds(Operator::ScaleAdd, 5, 5),
            Err(CanaryError::SeedCollision {
                operator: Operator::ScaleAdd,
                seed: 5
            })
        );
    }

    #[test]
    fn every_canary_case_is_marked_as_held_out() {
        let generator = CaseGenerator::new(23);
        let canary = CanarySet::hold_out(&generator, Operator::ScaleAdd).expect("the seeds differ");
        assert!(!canary.is_empty());
        for case in canary.cases() {
            assert!(case.is_held_out());
        }
    }
}
