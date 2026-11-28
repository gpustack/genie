//! The result the device program writes.
//!
//! The result is JSON, and it carries the conditions a number cannot be
//! read without: the machine, the geometry, the data type, the compute
//! unit, and the verdict that says which hardware did the work. A reader
//! that has only the latency has almost nothing; a reader that has the
//! whole record can check the claim.

use serde::{Deserialize, Serialize};

/// The lane's identifier.
pub const LANE: &str = "S12";

/// The seed the synthetic weights and the input are generated from.
///
/// The seed is fixed so that two runs compare the same work. A run with a
/// different seed is a different run.
pub const SEED: u64 = 20_261_026;

/// The absolute tolerance a dispatched result must meet.
///
/// The tolerance is a property of the program's data type, not of the run.
/// The program carries binary16, whose storage error is around one part in
/// a thousand, and the block sums thousands of terms, so the bound is
/// loose enough for the rounding and tight enough that a result which is
/// wrong by a tenth is refused.
pub const TOLERANCE_ABS: f32 = 1e-1;

/// The relative tolerance a dispatched result must meet.
pub const TOLERANCE_REL: f32 = 3e-2;

/// The geometry of a convolution program.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct ConvShape {
    /// The number of images the program processed at once.
    pub rows: usize,
    /// The number of channels an image carried in.
    pub channels_in: usize,
    /// The number of channels the first convolution produced.
    pub channels_mid: usize,
    /// The number of channels the second convolution produced.
    pub channels_out: usize,
    /// The height of an image.
    pub height: usize,
    /// The width of an image.
    pub width: usize,
    /// The size of the convolution kernel.
    pub kernel: usize,
}

/// The geometry a run used.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Shape {
    /// The number of rows the block processed.
    pub rows: usize,
    /// The model width.
    pub d_model: usize,
    /// The intermediate width of the whole block.
    pub d_ffn: usize,
    /// The first intermediate channel this run covered.
    pub channel_start: usize,
    /// The last intermediate channel this run covered, exclusive.
    pub channel_end: usize,
    /// The program the run dispatched.
    ///
    /// The field is optional so that a result written before the program
    /// was named still reads back.
    #[serde(default)]
    pub program: String,
    /// The convolution geometry, when the program was a convolution.
    #[serde(default)]
    pub conv: Option<ConvShape>,
    /// The tower geometry, when the program was a stage of the visual tower.
    #[serde(default)]
    pub tower: Option<TowerShape>,
}

/// The geometry of one stage of the visual tower.
///
/// The widths are the tower's own, so a result that carries this shape says
/// which stage of which tower it measured.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TowerShape {
    /// The name of the stage.
    pub stage: String,
    /// The number of rows the stage processed.
    pub rows: usize,
    /// The number of patch rows the bucket carried.
    pub patch_rows: usize,
    /// The width the stage read.
    pub input_width: usize,
    /// The width the stage expanded to, when it expanded.
    pub intermediate_width: usize,
    /// The width the stage wrote.
    pub output_width: usize,
}

/// The latency of a timed run.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Latency {
    /// The number of timed samples.
    pub count: usize,
    /// The median, in milliseconds.
    pub p50_ms: f64,
    /// The 95th percentile, in milliseconds.
    pub p95_ms: f64,
    /// The smallest sample, in milliseconds.
    pub min_ms: f64,
    /// The largest sample, in milliseconds.
    pub max_ms: f64,
    /// The rows the run processed per second, at the median.
    pub rows_per_second: f64,
}

/// How the dispatched result differed from the host reference.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Comparison {
    /// The largest absolute difference.
    pub max_abs: f32,
    /// The largest relative difference.
    pub max_rel: f32,
    /// The number of elements outside the tolerance.
    pub outside: usize,
    /// The number of elements that were compared.
    pub compared: usize,
    /// Whether the result carried a different number of elements than the
    /// reference.
    ///
    /// A result read at the wrong width carries twice the elements, and the
    /// evidence says so rather than counting it as a wrong number.
    #[serde(default)]
    pub length_mismatch: bool,
    /// The absolute tolerance that was applied.
    pub tolerance_abs: f32,
    /// The relative tolerance that was applied.
    pub tolerance_rel: f32,
    /// Whether every element was inside the tolerance.
    pub within: bool,
}

/// The wall time of the split path.
///
/// The two dispatches are dependent: the second one takes the activation the
/// first one produced, so they run one after the other and the hand-off sits
/// between them.
pub fn split_total_ms(produce_p50_ms: f64, handoff_p50_ms: f64, receive_p50_ms: f64) -> f64 {
    produce_p50_ms + handoff_p50_ms + receive_p50_ms
}

/// The wall time of the same work on one unit.
///
/// The one-unit path runs the program twice on the same unit, and the second
/// run takes the activation the first one produced.
pub fn single_total_ms(produce_p50_ms: f64) -> f64 {
    2.0 * produce_p50_ms
}

/// What the split costs against the one-unit path.
///
/// A negative number means the split pays. The split pays when the hand-off
/// costs less than the advantage the second unit has on the same work, and
/// that advantage is the difference between the two dispatches.
pub fn split_delta_ms(produce_p50_ms: f64, handoff_p50_ms: f64, receive_p50_ms: f64) -> f64 {
    split_total_ms(produce_p50_ms, handoff_p50_ms, receive_p50_ms) - single_total_ms(produce_p50_ms)
}

/// The cost of moving one activation between two compute units.
///
/// The lane measures the hand-off the way it can perform it: the first
/// unit's result is handed to the second unit as its input, on the host. A
/// framework that keeps the activation on the device pays less, so the
/// measurement is the lane's own hand-off and not the framework's.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Transfer {
    /// The lane the measurement belongs to.
    pub lane: String,
    /// The package the activation came from.
    pub package: String,
    /// The unit the activation came from.
    pub from: String,
    /// The unit the activation went to.
    pub to: String,
    /// The shape of the activation.
    pub shape: Vec<u64>,
    /// The number of bytes the activation holds.
    pub bytes: usize,
    /// The latency of the dispatch that produced the activation.
    pub produce_p50_ms: f64,
    /// The latency of the hand-off itself.
    pub handoff_p50_ms: f64,
    /// The latency of the dispatch that received the activation.
    pub receive_p50_ms: f64,
    /// The latency of the receiving unit on the same work without a hand-off.
    pub receive_baseline_p50_ms: f64,
    /// The advantage the second unit has on the same work.
    pub advantage_ms: f64,
    /// The wall time of the split path.
    pub split_total_ms: f64,
    /// The wall time of the same work on one unit.
    pub single_total_ms: f64,
    /// What the split costs against the one-unit path.
    ///
    /// A negative number means the split pays. The marginal win of the
    /// second unit has to be larger than the hand-off for the split to be
    /// worth it.
    pub split_delta_ms: f64,
    /// Whether the receiving dispatch matched the reference for the
    /// hand-offed activation.
    pub within: bool,
    /// The notes the result carries.
    pub notes: String,
}

/// The difference between two arms' outputs.
///
/// The arms run the same program on the same weights and the same input, so
/// their outputs are expected to agree. The difference between them says
/// whether a difference from the reference is a difference between the arms
/// or a difference that both of them share.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ArmDifference {
    /// The arm on the left of the comparison.
    pub left: String,
    /// The arm on the right of the comparison.
    pub right: String,
    /// The largest absolute difference.
    pub max_abs: f32,
    /// The largest relative difference.
    pub max_rel: f32,
    /// The number of elements outside the tolerance.
    pub outside: usize,
    /// The number of elements that were compared.
    pub compared: usize,
}

/// The result of one shape of the sweep.
///
/// A shape is the unit of comparison: the arms of one shape ran the same
/// program on the same weights and the same input, so they are read side by
/// side.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ShapeResult {
    /// The shape's geometry.
    pub shape: Shape,
    /// The data type the program carried.
    pub data_type: String,
    /// The seed the weights and the input came from.
    pub seed: u64,
    /// One entry per arm.
    pub arms: Vec<Dispatch>,
    /// The differences between the arms' outputs.
    pub arm_differences: Vec<ArmDifference>,
}

/// The signals the verdict rests on.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SignalRecord {
    /// The number of direct requests the Neural Engine was asked to run.
    pub ane_requests: Option<usize>,
    /// The number of lines that name a refusal to compile a program for the
    /// Neural Engine.
    pub ane_compile_failures: Option<usize>,
    /// The reasons the compiler gave for the refusal.
    ///
    /// The field is optional so that a result written before the reasons
    /// were read still reads back.
    #[serde(default)]
    pub ane_refusal_reasons: Vec<String>,
    /// The number of GPU intervals that belong to the process.
    pub gpu_intervals: Option<usize>,
    /// Why the GPU signal was not collected.
    ///
    /// A signal that is missing is named in `missing`, and the reason it is
    /// missing is named here. The reason is what tells a reader whether the
    /// GPU's share of the work was never measured or was measured and lost.
    ///
    /// The field is optional so that a result written before the reasons
    /// were recorded still reads back.
    #[serde(default)]
    pub gpu_trace_error: Option<String>,
    /// The signals that were not collected.
    pub missing: Vec<String>,
}

/// Where the evidence was written.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct EvidenceRecord {
    /// The Neural Engine compiler service log.
    pub ane_log: Option<String>,
    /// The Metal system trace.
    pub gpu_trace: Option<String>,
    /// The exported GPU intervals.
    pub gpu_export: Option<String>,
    /// The traced process's own output.
    pub child_output: Option<String>,
    /// The lines the process that produced this result printed.
    pub summary: Option<String>,
}

/// The result of one dispatch.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Dispatch {
    /// The lane's identifier.
    pub lane: String,
    /// The package that was dispatched.
    pub package: String,
    /// The arm that was dispatched.
    pub arm: String,
    /// The compute unit the dispatch asked for.
    pub compute_units: String,
    /// The machine the dispatch ran on.
    pub machine: String,
    /// The operating system the dispatch ran on.
    pub os: String,
    /// The geometry the dispatch used.
    pub shape: Shape,
    /// The data type the program carried.
    pub data_type: String,
    /// The data type the program's output carried.
    ///
    /// The input and the output are named by different schemas, so the two
    /// are recorded apart. A result read in the wrong one holds a different
    /// number of values, and the evidence has to show which was used.
    #[serde(default)]
    pub output_data_type: String,
    /// The seed the weights and the input came from.
    pub seed: u64,
    /// The number of warm-up dispatches.
    pub warmup: usize,
    /// The number of timed dispatches.
    pub iterations: usize,
    /// The latency of the timed dispatches.
    pub latency: Latency,
    /// The comparison against the host reference.
    pub comparison: Comparison,
    /// The verdict: which hardware did the work.
    pub verdict: String,
    /// Whether the verdict is a pass.
    pub verdict_is_pass: bool,
    /// The signals the verdict rests on.
    pub signals: SignalRecord,
    /// Where the evidence was written.
    pub evidence: EvidenceRecord,
    /// The framework's own error, when the framework refused the dispatch.
    pub error: Option<String>,
    /// What the result does and does not claim.
    pub notes: String,
}

/// The note every result carries.
///
/// The label matters: the number is an end-to-end predict latency, and
/// quoting it as a hardware dispatch overhead would be a different claim.
pub const NOTES: &str = "The latency is the wall time around Core ML's whole predict call, \
     including the framework's own work and its cooperation with the CPU. It is an end-to-end \
     predict latency, not a hardware dispatch overhead and not a kernel time.";

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_result_carries_the_conditions_a_number_cannot_be_read_without() {
        let result = Dispatch {
            lane: LANE.to_string(),
            package: "/tmp/package".to_string(),
            arm: "ne".to_string(),
            compute_units: "CPU_AND_NE".to_string(),
            machine: "arm64 (MacBookPro18,3)".to_string(),
            os: "macOS 26.0".to_string(),
            shape: Shape {
                rows: 128,
                d_model: 5120,
                d_ffn: 17408,
                channel_start: 0,
                channel_end: 17408,
                program: "ffn".to_string(),
                conv: None,
                tower: None,
            },
            data_type: "float16".to_string(),
            output_data_type: "float16".to_string(),
            seed: SEED,
            warmup: 10,
            iterations: 100,
            latency: Latency {
                count: 100,
                p50_ms: 1.0,
                p95_ms: 2.0,
                min_ms: 0.5,
                max_ms: 3.0,
                rows_per_second: 1000.0,
            },
            comparison: Comparison {
                max_abs: 0.0,
                max_rel: 0.0,
                outside: 0,
                compared: 128,
                length_mismatch: false,
                tolerance_abs: TOLERANCE_ABS,
                tolerance_rel: TOLERANCE_REL,
                within: true,
            },
            verdict: "ane".to_string(),
            verdict_is_pass: true,
            signals: SignalRecord {
                ane_requests: Some(110),
                ane_compile_failures: Some(0),
                ane_refusal_reasons: Vec::new(),
                gpu_intervals: Some(0),
                gpu_trace_error: None,
                missing: Vec::new(),
            },
            evidence: EvidenceRecord {
                ane_log: Some("/tmp/ane.log".to_string()),
                gpu_trace: None,
                gpu_export: None,
                child_output: None,
                summary: None,
            },
            error: None,
            notes: NOTES.to_string(),
        };
        let json = serde_json::to_string(&result).expect("the result writes as JSON");
        let read: Dispatch = serde_json::from_str(&json).expect("the result reads back");
        assert_eq!(read, result);
        assert!(json.contains("verdict_is_pass"));
        assert!(json.contains("compute_units"));
    }

    #[test]
    fn a_split_pays_when_the_handoff_costs_less_than_the_advantage() {
        // The second unit is faster on the same work, and the split pays
        // when the hand-off costs less than that advantage.
        let produce = 25.0;
        let receive = 24.03;
        assert!(
            split_delta_ms(produce, 0.2, receive) < 0.0,
            "a hand-off under the advantage pays"
        );
        assert!(
            split_delta_ms(produce, 1.5, receive) > 0.0,
            "a hand-off over the advantage does not"
        );
        // The split's wall time is the two dispatches and the hand-off, and
        // the one-unit path is the same work twice on one unit.
        assert!((split_total_ms(produce, 0.2, receive) - 49.23).abs() < 1e-9);
        assert_eq!(single_total_ms(produce), 50.0);
    }
}
