//! The tower's stages, and the question that decides them.
//!
//! The tower's own device path is bf16 weights, f32 activations, and f32
//! accumulation. A Core ML program that stores its tensors in binary16 is a
//! **different program**, not the same program on another device, so the
//! question is not whether the two agree within a tolerance — it is whether
//! they agree bit for bit.
//!
//! These tests measure that on the host, at the tower's own widths, and they
//! print the numbers so that a reader can see the size of the difference
//! rather than only its sign.

use ane::mil::DataType;
use ane::tower::{
    precision_verdict, reference, synthetic_input, TowerGeometry, TowerStage, TowerWeights,
};

/// The bucket the measurements use.
///
/// The rows are small enough to compute on the host and large enough that
/// the widths are the tower's. The widths are what the question is about.
const PATCH_ROWS: usize = 8;

/// The stages the measurements cover, with the widths each one reads and
/// writes.
const STAGES: [TowerStage; 5] = [
    TowerStage::PatchEmbed,
    TowerStage::Qkv,
    TowerStage::AttentionProjection,
    TowerStage::BlockMlp,
    TowerStage::Merger,
];

/// The gate: a binary16 program is not bit-equal to the tower's arithmetic.
///
/// This is the gate the round stops at. It is fed an input the program must
/// round, and a stage whose weights are not zero, so the comparison cannot
/// pass by accident.
#[test]
fn no_stage_is_bit_equal_to_the_tower_at_binary16() {
    let mut report = Vec::new();
    for stage in STAGES {
        let geometry = TowerGeometry::new(stage, PATCH_ROWS);
        let weights = TowerWeights::synthetic(&geometry, 7);
        let input = synthetic_input(&geometry, 11);
        let verdict = precision_verdict(&geometry, &weights, &input, DataType::Float16);

        assert!(
            !verdict.bit_equal(),
            "{}: a binary16 program must not be bit-equal to the tower's",
            stage.name()
        );
        assert!(
            verdict.exact_inputs < verdict.inputs,
            "{}: the program must round at least one input",
            stage.name()
        );
        assert!(
            verdict.differing_outputs > 0,
            "{}: the rounding must survive the projection",
            stage.name()
        );

        report.push(format!(
            "{:<22} inputs {:>5} exact {:>5} differing outputs {:>6} of {:>6} max rel {:.3e}",
            stage.name(),
            verdict.inputs,
            verdict.exact_inputs,
            verdict.differing_outputs,
            verdict.outputs,
            verdict.max_rel
        ));
    }
    println!("the tower's stages at binary16:\n{}", report.join("\n"));
}

/// The other side of the gate: at thirty-two bits the program's input is
/// exact, and only the arithmetic is left to differ.
#[test]
fn thirty_two_bits_keeps_the_input_exact() {
    for stage in STAGES {
        let geometry = TowerGeometry::new(stage, PATCH_ROWS);
        let weights = TowerWeights::synthetic(&geometry, 7);
        let input = synthetic_input(&geometry, 11);
        let verdict = precision_verdict(&geometry, &weights, &input, DataType::Float32);
        assert_eq!(
            verdict.exact_inputs,
            verdict.inputs,
            "{}: a thirty-two bit program keeps its input exactly",
            stage.name()
        );
    }
}

/// The reference is the tower's arithmetic, and the program at thirty-two
/// bits computes the same function, because the storage is exact.
#[test]
fn the_reference_and_the_program_agree_at_thirty_two_bits() {
    for stage in STAGES {
        let geometry = TowerGeometry::new(stage, PATCH_ROWS);
        let weights = TowerWeights::synthetic(&geometry, 7);
        let input = synthetic_input(&geometry, 11);
        let expected = reference(&geometry, &weights, &input);
        let actual = ane::tower::program_arithmetic(&geometry, &weights, &input, DataType::Float32);
        assert_eq!(expected, actual, "{}: the two must agree", stage.name());
    }
}
