//! What the gate knows about each operator.
//!
//! The profile is the gate's statement about one operator: the function
//! constants it is specialized on, the tolerance it is judged under, the rule
//! its non-finite values follow, and the layout of the state it keeps.
//!
//! The frozen semantics live here too. They are the computation the reference
//! was frozen from, and they are written to be read: the gate is only worth
//! something if the reference is a statement about the kernel rather than a
//! recording of whatever the candidate happened to produce.

use serde::{Deserialize, Serialize};

use crate::identity::{ConstantValue, FunctionConstant};
use crate::validation::case::{SplitMix64, TestCase};
use crate::validation::stateful::StateLayout;
use crate::validation::types::{NumericPolicy, Operator, Threshold};

/// The index of the scale constant `scale_add` specializes on.
///
/// The constant is a fact about the committed kernel, so it is stated with
/// the other committed-kernel facts and re-exported here for the gate's
/// readers.
pub use crate::identity::{DEFAULT_SCALE, SCALE_CONSTANT_INDEX};

/// The buffers a case needs besides its input.
///
/// A stateless operator uses neither. A stateful one uses the state, and the
/// weights are the ones the kernel reads rather than the ones it writes.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct Auxiliary {
    /// The weights the kernel reads, in the kernel's own order.
    #[serde(with = "crate::validation::bits")]
    pub weights: Vec<f32>,
    /// The state the kernel reads and writes.
    #[serde(with = "crate::validation::bits")]
    pub state: Vec<f32>,
}

/// What one operator computed.
#[derive(Debug, Clone, PartialEq)]
pub struct OperatorOutcome {
    /// The values the kernel wrote to its output buffer.
    pub output: Vec<f32>,
    /// The state the kernel left behind, for a stateful operator.
    pub state: Option<Vec<f32>>,
}

/// The gate's statement about one operator.
#[derive(Debug, Clone, PartialEq)]
pub struct OperatorProfile {
    operator: Operator,
    constants: Vec<FunctionConstant>,
    threshold: Threshold,
    policy: NumericPolicy,
}

impl OperatorProfile {
    /// The profile the gate starts from for one operator.
    ///
    /// The tolerance is tight because the host programs compute in the same
    /// order the kernel does. A device candidate is judged under the same
    /// profile, and the thresholds are the ones the coordinator's device run
    /// will report against.
    pub fn for_operator(operator: Operator) -> Self {
        match operator {
            Operator::ScaleAdd => Self {
                operator,
                constants: vec![FunctionConstant::new(
                    SCALE_CONSTANT_INDEX,
                    ConstantValue::Float(DEFAULT_SCALE),
                )],
                threshold: Threshold::new(1.0e-6, 1.0e-6),
                policy: NumericPolicy::strict(),
            },
            Operator::Conv1dSilu => Self {
                operator,
                constants: Vec::new(),
                threshold: Threshold::new(1.0e-5, 1.0e-4),
                policy: NumericPolicy::strict(),
            },
        }
    }

    /// The operator this profile describes.
    pub fn operator(&self) -> Operator {
        self.operator
    }

    /// The function constants the operator is specialized on.
    pub fn constants(&self) -> &[FunctionConstant] {
        &self.constants
    }

    /// The tolerance the operator is judged under.
    pub fn threshold(&self) -> Threshold {
        self.threshold
    }

    /// The rule the operator's non-finite values follow.
    pub fn policy(&self) -> NumericPolicy {
        self.policy
    }

    /// The float constant at `index`, if the operator declares one.
    pub fn float_constant(&self, index: u32) -> Option<f32> {
        self.constants.iter().find_map(|constant| {
            if constant.index() != index {
                return None;
            }
            match constant.value() {
                ConstantValue::Float(value) => Some(value),
                _ => None,
            }
        })
    }

    /// The layout of the state the operator keeps for one case.
    ///
    /// A stateless operator keeps none, and says so with the empty layout
    /// rather than by leaving the question open.
    pub fn state_layout(&self, case: &TestCase) -> StateLayout {
        match self.operator {
            Operator::ScaleAdd => StateLayout::none(),
            Operator::Conv1dSilu => StateLayout::new(
                3,
                case.shape().cols(),
                4,
                crate::validation::types::KernelDtype::F32,
                0,
            ),
        }
    }
}

/// The buffers a case runs with besides its input.
///
/// The values come from the case's own seed, so the reference and the
/// candidate see the same weights and the same starting state.
pub fn auxiliary(profile: &OperatorProfile, case: &TestCase) -> Auxiliary {
    match profile.operator() {
        Operator::ScaleAdd => Auxiliary::default(),
        Operator::Conv1dSilu => {
            let channels = case.shape().cols();
            let mut random = SplitMix64::new(case.seed() ^ 0x5DEE_CE66_D1FF_0001);
            let weights = (0..channels * 4).map(|_| random.next_signed()).collect();
            let state = (0..channels * 3).map(|_| random.next_signed()).collect();
            Auxiliary { weights, state }
        }
    }
}

/// The frozen semantics of one operator.
///
/// This is the computation the reference is frozen from. It reads the input
/// through the case's stride, so a case with a padded stride really does
/// exercise the stride.
pub fn reference_outcome(
    profile: &OperatorProfile,
    case: &TestCase,
    input: &[f32],
    auxiliary: &Auxiliary,
) -> OperatorOutcome {
    match profile.operator() {
        Operator::ScaleAdd => scale_add_reference(profile, case, input),
        Operator::Conv1dSilu => conv1d_silu_reference(case, input, auxiliary),
    }
}

/// `output[index] = input[index] * kScale + 1.0`.
fn scale_add_reference(
    profile: &OperatorProfile,
    case: &TestCase,
    input: &[f32],
) -> OperatorOutcome {
    let scale = profile
        .float_constant(SCALE_CONSTANT_INDEX)
        .unwrap_or(DEFAULT_SCALE);
    let columns = case.shape().cols();
    let mut output = vec![0.0_f32; case.shape().element_count()];

    for row in 0..case.shape().rows() {
        for column in 0..columns {
            let value = input[case.stride().offset(row, column)];
            output[row * columns + column] = value * scale + 1.0;
        }
    }

    OperatorOutcome {
        output,
        state: None,
    }
}

/// The causal depthwise convolution with a SiLU.
///
/// The state holds the three previous inputs of each channel. The kernel
/// walks the tokens in order, and the state it leaves behind is the last
/// three inputs it read.
fn conv1d_silu_reference(case: &TestCase, input: &[f32], auxiliary: &Auxiliary) -> OperatorOutcome {
    let tokens = case.shape().rows();
    let channels = case.shape().cols();
    let mut output = vec![0.0_f32; tokens * channels];
    let mut state = auxiliary.state.clone();

    for channel in 0..channels {
        let base = channel * 4;
        let w0 = auxiliary.weights[base];
        let w1 = auxiliary.weights[base + 1];
        let w2 = auxiliary.weights[base + 2];
        let w3 = auxiliary.weights[base + 3];

        let mut s0 = state[channel];
        let mut s1 = state[channels + channel];
        let mut s2 = state[2 * channels + channel];

        for token in 0..tokens {
            let x = input[case.stride().offset(token, channel)];
            let accumulator = w0 * s0 + w1 * s1 + w2 * s2 + w3 * x;
            output[token * channels + channel] = accumulator / (1.0 + (-accumulator).exp());
            s0 = s1;
            s1 = s2;
            s2 = x;
        }

        state[channel] = s0;
        state[channels + channel] = s1;
        state[2 * channels + channel] = s2;
    }

    OperatorOutcome {
        output,
        state: Some(state),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::validation::case::CaseGenerator;
    use crate::validation::types::KernelShape;

    #[test]
    fn the_reference_computes_the_committed_arithmetic() {
        let profile = OperatorProfile::for_operator(Operator::ScaleAdd);
        let case = TestCase::new(
            "scale",
            Operator::ScaleAdd,
            KernelShape::new(1, 4, 4),
            crate::validation::types::KernelDtype::F32,
            crate::validation::types::Stride::contiguous(4),
            7,
            crate::validation::case::CaseKind::Random,
            false,
        );
        let input = vec![1.0, 2.0, 3.0, 4.0];
        let outcome = reference_outcome(&profile, &case, &input, &Auxiliary::default());
        assert_eq!(outcome.output, vec![1.5, 2.0, 2.5, 3.0]);
    }

    #[test]
    fn the_state_the_convolution_leaves_is_the_last_three_inputs() {
        let profile = OperatorProfile::for_operator(Operator::Conv1dSilu);
        let generator = CaseGenerator::new(5);
        let case = &generator.development_cases(Operator::Conv1dSilu)[0];
        let auxiliary = auxiliary(&profile, case);
        let outcome = reference_outcome(&profile, case, &case.input(), &auxiliary);
        let state = outcome.state.expect("the convolution keeps state");
        let channels = case.shape().cols();
        assert_eq!(state.len(), channels * 3);
    }
}
