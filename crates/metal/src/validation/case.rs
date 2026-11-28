//! The cases the gate runs.
//!
//! A case is fully described by its operator, its shape, its dtype, its
//! stride, its seed and its kind. Nothing about a case depends on the machine
//! it was generated on or on the moment it was generated, so the same seed
//! produces the same case on every machine and every run.
//!
//! The kinds are the three ways a kernel can be wrong in a way a threshold
//! can catch:
//!
//! * **random** — ordinary seeded values, which is where an arithmetic
//!   mistake shows up as a wrong number,
//! * **boundary** — zero, negative zero, one, the smallest normal, the
//!   largest finite value, both infinities and NaN, which is where a
//!   special-case branch shows up,
//! * **tail** — a shape that is not a whole number of tiles, which is where a
//!   trailing partial tile shows up.
//!
//! The input a case produces is a *strided* buffer. The gaps between the rows
//! carry NaN, which no correct program can produce, so a program that reads
//! the wrong stride cannot pass by accident.

use serde::{Deserialize, Serialize};

use crate::validation::types::{KernelDtype, KernelShape, Operator, Stride};

/// What a case is trying to reach.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum CaseKind {
    /// Ordinary seeded values.
    Random,
    /// The values at the edges of the float range.
    Boundary,
    /// A shape whose columns are not a whole number of tiles.
    Tail,
}

impl CaseKind {
    /// The name this kind is written under.
    pub fn name(self) -> &'static str {
        match self {
            Self::Random => "random",
            Self::Boundary => "boundary",
            Self::Tail => "tail",
        }
    }
}

/// The boundary values every boundary case walks through, in order.
///
/// Negative zero is here because it is a different bit pattern from zero and
/// a program that loses the sign is wrong in a way a threshold on the
/// magnitude cannot see.
pub const BOUNDARY_VALUES: [f32; 9] = [
    0.0,
    -0.0,
    1.0,
    -1.0,
    f32::MIN_POSITIVE,
    f32::MAX,
    f32::INFINITY,
    f32::NEG_INFINITY,
    f32::NAN,
];

/// The salt that separates the development seed from the canary seed.
///
/// The two seeds are related by this constant and by nothing else, so the
/// canary set is drawn from a stream the development set never reads.
pub const CANARY_SALT: u64 = 0x0CA1_1A12_5EED_0001;

/// One case the gate runs.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct TestCase {
    id: String,
    operator: Operator,
    shape: KernelShape,
    dtype: KernelDtype,
    stride: Stride,
    seed: u64,
    kind: CaseKind,
    held_out: bool,
}

impl TestCase {
    /// A case with every field stated.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        id: impl Into<String>,
        operator: Operator,
        shape: KernelShape,
        dtype: KernelDtype,
        stride: Stride,
        seed: u64,
        kind: CaseKind,
        held_out: bool,
    ) -> Self {
        Self {
            id: id.into(),
            operator,
            shape,
            dtype,
            stride,
            seed,
            kind,
            held_out,
        }
    }

    /// The case's identity. It appears in every failure report.
    pub fn id(&self) -> &str {
        &self.id
    }

    /// The operator the case runs.
    pub fn operator(&self) -> Operator {
        self.operator
    }

    /// The shape the case runs over.
    pub fn shape(&self) -> KernelShape {
        self.shape
    }

    /// The dtype the case runs in.
    pub fn dtype(&self) -> KernelDtype {
        self.dtype
    }

    /// The stride the case's buffers are laid out with.
    pub fn stride(&self) -> Stride {
        self.stride
    }

    /// The seed the case's values come from.
    pub fn seed(&self) -> u64 {
        self.seed
    }

    /// What the case is trying to reach.
    pub fn kind(&self) -> CaseKind {
        self.kind
    }

    /// Whether the case is held out for the final evaluation.
    ///
    /// A held-out case is drawn from the canary seed. The development phase
    /// must not see it, so the reference's development view leaves it out and
    /// the canary view is the only place it appears.
    pub fn is_held_out(&self) -> bool {
        self.held_out
    }

    /// The input buffer this case runs over.
    ///
    /// The buffer is strided: element `(row, column)` lives at
    /// `stride.offset(row, column)` and the gaps between the rows carry NaN.
    pub fn input(&self) -> Vec<f32> {
        let mut buffer = vec![f32::NAN; self.stride.buffer_len(self.shape.rows())];
        let mut random = SplitMix64::new(self.seed);
        for row in 0..self.shape.rows() {
            for column in 0..self.shape.cols() {
                let value = self.value_at(&mut random, row, column);
                buffer[self.stride.offset(row, column)] = value;
            }
        }
        buffer
    }

    /// The value at one element of the case's input.
    fn value_at(&self, random: &mut SplitMix64, row: usize, column: usize) -> f32 {
        match self.kind {
            CaseKind::Boundary => {
                let index = (row * self.shape.cols() + column) % BOUNDARY_VALUES.len();
                BOUNDARY_VALUES[index]
            }
            CaseKind::Random | CaseKind::Tail => random.next_signed(),
        }
    }
}

/// A deterministic pseudo-random source.
///
/// The gate has to produce the same inputs on every machine, so it cannot use
/// a source whose stream depends on the operating system, the thread, or the
/// order two unrelated draws happen in. SplitMix64 is a counter-based
/// generator: one seed gives one stream, and one stream gives one sequence.
#[derive(Debug, Clone)]
pub struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    /// A generator over the stream `seed` names.
    pub fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    /// The next 64 bits of the stream.
    pub fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut value = self.state;
        value = (value ^ (value >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        value = (value ^ (value >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        value ^ (value >> 31)
    }

    /// The next value of the stream in `[-8, 8)`.
    ///
    /// The range is bounded so a case's arithmetic stays well conditioned: a
    /// value near the top of the float range would make every comparison
    /// about relative error rather than about the kernel.
    pub fn next_signed(&mut self) -> f32 {
        let unit = (self.next_u64() >> 40) as f32 / (1u32 << 24) as f32;
        unit * 16.0 - 8.0
    }
}

/// The shapes the gate runs over.
///
/// The list mixes whole tiles with trailing partial tiles, and it includes a
/// single-column shape, because a kernel that assumes a row is at least a
/// tile wide is exactly the bug a tail case exists to find.
const SHAPES: [(usize, usize, usize); 6] = [
    (1, 16, 16),
    (4, 64, 32),
    (3, 48, 16),
    (5, 50, 16),
    (2, 33, 16),
    (7, 1, 4),
];

/// The dtypes the gate runs over, in the order they are assigned.
const DTYPES: [KernelDtype; 7] = KernelDtype::ALL;

/// How many cases the development set holds per operator.
pub const DEVELOPMENT_CASE_COUNT: usize = 8;

/// How many cases the canary set holds per operator.
///
/// Four is the smallest count that reaches a trailing partial tile: the
/// shape table is walked in order and the fourth shape is the first one
/// that leaves a tail.
pub const CANARY_CASE_COUNT: usize = 4;

/// The source of a case set.
///
/// The generator owns one seed. The development set is drawn from that seed
/// and the canary set from the seed the salt produces, so the two sets do not
/// overlap and the canary set is not reachable from the development seed.
#[derive(Debug, Clone, Copy)]
pub struct CaseGenerator {
    seed: u64,
}

impl CaseGenerator {
    /// A generator over the stream `seed` names.
    pub fn new(seed: u64) -> Self {
        Self { seed }
    }

    /// The seed the development set is drawn from.
    pub fn seed(&self) -> u64 {
        self.seed
    }

    /// The seed the canary set is drawn from.
    pub fn canary_seed(&self) -> u64 {
        self.seed ^ CANARY_SALT
    }

    /// The development cases for one operator.
    ///
    /// These are the cases a candidate may be developed against. The canary
    /// cases are not among them.
    pub fn development_cases(&self, operator: Operator) -> Vec<TestCase> {
        self.cases(operator, self.seed, "dev", false, DEVELOPMENT_CASE_COUNT)
    }

    /// The canary cases for one operator.
    ///
    /// These are held out. They come from the canary seed, and they are the
    /// cases the final evaluation runs.
    pub fn canary_cases(&self, operator: Operator) -> Vec<TestCase> {
        self.cases(
            operator,
            self.canary_seed(),
            "canary",
            true,
            CANARY_CASE_COUNT,
        )
    }

    /// Build `count` cases for one operator from one seed.
    fn cases(
        &self,
        operator: Operator,
        seed: u64,
        label: &str,
        held_out: bool,
        count: usize,
    ) -> Vec<TestCase> {
        (0..count)
            .map(|index| {
                let (rows, cols, tile) = SHAPES[index % SHAPES.len()];
                let shape = KernelShape::new(rows, cols, tile);
                let dtype = DTYPES[index % DTYPES.len()];
                // Every third case is padded, so the set covers both a
                // contiguous layout and one with gaps between the rows.
                let stride = if index % 3 == 2 {
                    Stride::new(cols + 3, 1)
                } else {
                    Stride::contiguous(cols)
                };
                let kind = if index == 0 {
                    CaseKind::Boundary
                } else if shape.has_tail() {
                    CaseKind::Tail
                } else {
                    CaseKind::Random
                };
                TestCase::new(
                    format!("{operator}-{label}-{index}"),
                    operator,
                    shape,
                    dtype,
                    stride,
                    seed.wrapping_add(u64::try_from(index).unwrap_or(0)),
                    kind,
                    held_out,
                )
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_case_is_reproduced_from_its_seed() {
        let generator = CaseGenerator::new(11);
        let cases = generator.development_cases(Operator::ScaleAdd);
        let first = cases[0].input();
        let second = cases[0].input();
        // The comparison is over the bit patterns: the padding of a strided
        // buffer is NaN, and NaN is not equal to itself.
        assert!(first
            .iter()
            .zip(second.iter())
            .all(|(left, right)| left.to_bits() == right.to_bits()));
    }

    #[test]
    fn the_canary_seed_differs_from_the_development_seed() {
        let generator = CaseGenerator::new(11);
        assert_ne!(generator.seed(), generator.canary_seed());
    }

    #[test]
    fn the_canary_set_is_not_in_the_development_set() {
        let generator = CaseGenerator::new(11);
        let development = generator.development_cases(Operator::ScaleAdd);
        let canary = generator.canary_cases(Operator::ScaleAdd);
        for case in &canary {
            assert!(case.is_held_out());
            assert!(!development.contains(case));
        }
    }

    #[test]
    fn a_padded_stride_leaves_nan_in_the_gaps() {
        let generator = CaseGenerator::new(3);
        let cases = generator.development_cases(Operator::ScaleAdd);
        let padded = cases
            .iter()
            .find(|case| case.stride().row() > case.shape().cols())
            .expect("the set contains a padded case");
        let input = padded.input();
        let gap = padded.stride().offset(0, padded.shape().cols());
        assert!(input[gap].is_nan());
    }
}
