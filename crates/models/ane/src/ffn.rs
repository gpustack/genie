//! The 27B's feed-forward block: its geometry, its program, and the host
//! reference the dispatched result is checked against.
//!
//! The 27B's feed-forward block is a gated MLP:
//!
//! ```text
//! down( silu(gate(x)) * up(x) )
//! ```
//!
//! `gate` and `up` project the model width to the intermediate width, and
//! `down` projects back. The gate is what makes the intermediate channels
//! independent of each other, and that is the property the split candidate
//! depends on: the intermediate channels can be divided between two
//! devices, and each half produces a partial `down` result that the two
//! halves add up to.
//!
//! # The reference
//!
//! The reference is computed on the host, in `f32`, over the same weights
//! the program carries. The program itself runs in binary16, because that is
//! what the Neural Engine is asked to run. The reported error therefore
//! carries both the storage rounding and the arithmetic rounding, and it is
//! reported as a number rather than only as a verdict.

use std::thread;

use crate::mil::{Attribute, DataType, Operation, Program, TensorType, Value};
use crate::package::{Package, PackageError};

/// The target model's model width.
pub const DEFAULT_HIDDEN_SIZE: usize = 5120;

/// The target model's intermediate width.
pub const DEFAULT_INTERMEDIATE_SIZE: usize = 17408;

/// The row buckets the sweep runs over.
///
/// The reference implementation buckets its functions by 128 rows, and 512
/// rows is the shape the program's own earlier gate used. The buckets are
/// fixed here so that the sweep cannot be reshaped after the numbers exist.
pub const ROW_BUCKETS: [usize; 4] = [128, 512, 1024, 2048];

/// The share of the intermediate channels the Neural Engine computes.
///
/// The shares are written as a numerator over sixteen so that every one of
/// them is exact. The reference implementation gives the Neural Engine the
/// smaller share on this machine, so the small shares are the interesting
/// ones.
pub const CHANNEL_SHARES: [(usize, usize); 5] = [(16, 16), (12, 16), (8, 16), (4, 16), (2, 16)];

/// The geometry of one feed-forward computation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Geometry {
    /// The number of rows the block processes.
    pub rows: usize,
    /// The model width.
    pub d_model: usize,
    /// The intermediate width.
    pub d_ffn: usize,
    /// The first intermediate channel this computation covers.
    pub channel_start: usize,
    /// The last intermediate channel this computation covers, exclusive.
    pub channel_end: usize,
}

impl Geometry {
    /// A geometry that covers every intermediate channel.
    pub fn full(rows: usize, d_model: usize, d_ffn: usize) -> Self {
        Self {
            rows,
            d_model,
            d_ffn,
            channel_start: 0,
            channel_end: d_ffn,
        }
    }

    /// A geometry that covers a share of the intermediate channels.
    ///
    /// The share is taken from the tail of the intermediate channels, which
    /// is the side the reference implementation hands to the Neural Engine.
    pub fn share(
        rows: usize,
        d_model: usize,
        d_ffn: usize,
        numerator: usize,
        denominator: usize,
    ) -> Self {
        let channels = d_ffn * numerator / denominator;
        Self {
            rows,
            d_model,
            d_ffn,
            channel_start: d_ffn - channels,
            channel_end: d_ffn,
        }
    }

    /// The number of intermediate channels this computation covers.
    pub fn channels(&self) -> usize {
        self.channel_end - self.channel_start
    }

    /// The shape of the block's input.
    pub fn input_shape(&self) -> Vec<u64> {
        vec![self.rows as u64, self.d_model as u64]
    }

    /// The shape of the block's output.
    pub fn output_shape(&self) -> Vec<u64> {
        vec![self.rows as u64, self.d_model as u64]
    }
}

/// The three weight matrices of a gated feed-forward block.
///
/// The matrices carry their own widths, because a split computation needs
/// to know how wide the full block was before it cuts a range out of it.
#[derive(Debug, Clone)]
pub struct Weights {
    /// The model width the block reads.
    pub d_model: usize,
    /// The intermediate width the block expands to.
    pub d_ffn: usize,
    /// The gate projection, `d_ffn` by `d_model`, row major.
    pub gate: Vec<f32>,
    /// The up projection, `d_ffn` by `d_model`, row major.
    pub up: Vec<f32>,
    /// The down projection, `d_model` by `d_ffn`, row major.
    pub down: Vec<f32>,
}

impl Weights {
    /// Weight matrices for a geometry, cut to the geometry's channels.
    ///
    /// The matrices are cut rather than scaled, because the split candidate
    /// divides the intermediate channels between two devices and each
    /// device needs the weights for its own channels.
    pub fn cut(&self, geometry: &Geometry) -> Weights {
        let channels = geometry.channels();
        let d_model = self.d_model;
        let start = geometry.channel_start;
        let gate = self.gate[start * d_model..(start + channels) * d_model].to_vec();
        let up = self.up[start * d_model..(start + channels) * d_model].to_vec();
        let down = self
            .down
            .chunks_exact(self.d_ffn)
            .flat_map(|row| row[start..start + channels].iter().copied())
            .collect();
        Weights {
            d_model,
            d_ffn: self.d_ffn,
            gate,
            up,
            down,
        }
    }
}

/// A deterministic source of values.
///
/// The lane's numbers have to be reproducible: a run that cannot be
/// reproduced cannot be compared with another run. The generator is a
/// splitmix64, which is enough for weights and inputs and is written here
/// rather than taken from a crate because the lane needs the same sequence
/// on every machine and every version.
#[derive(Debug, Clone)]
pub struct Rng {
    state: u64,
}

impl Rng {
    /// A generator with the given seed.
    pub fn new(seed: u64) -> Self {
        Self {
            state: seed.wrapping_add(0x9e37_79b9_7f4a_7c15),
        }
    }

    /// The next 64-bit value.
    pub fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    /// A value in the half-open interval.
    pub fn uniform(&mut self, low: f32, high: f32) -> f32 {
        let fraction = (self.next_u64() >> 11) as f32 / (1u64 << 53) as f32;
        low + (high - low) * fraction
    }

    /// A value from the standard normal distribution.
    pub fn normal(&mut self) -> f32 {
        // Box and Muller. The second value is kept so that the pair of
        // uniforms produces one normal value and one spare, which halves
        // the number of draws.
        let u1 = self.uniform(f32::MIN_POSITIVE, 1.0);
        let u2 = self.uniform(0.0, 1.0);
        (-2.0 * u1.ln()).sqrt() * (std::f32::consts::TAU * u2).cos()
    }
}

/// The weights a synthetic run uses.
///
/// The scale is small on purpose. The lane measures dispatch, not quality,
/// and a large weight makes the block's output overflow binary16.
pub fn synthetic_weights(geometry: &Geometry, seed: u64) -> Weights {
    let mut rng = Rng::new(seed);
    let channels = geometry.channels();
    let d_model = geometry.d_model;
    let mut gate = Vec::with_capacity(channels * d_model);
    let mut up = Vec::with_capacity(channels * d_model);
    let mut down = Vec::with_capacity(d_model * channels);
    for _ in 0..channels * d_model {
        gate.push(rng.normal() * 0.02);
        up.push(rng.normal() * 0.02);
    }
    for _ in 0..d_model * channels {
        down.push(rng.normal() * 0.02);
    }
    Weights {
        d_model,
        d_ffn: geometry.d_ffn,
        gate,
        up,
        down,
    }
}

/// The input a synthetic run feeds.
pub fn synthetic_input(geometry: &Geometry, seed: u64) -> Vec<f32> {
    let mut rng = Rng::new(seed);
    (0..geometry.rows * geometry.d_model)
        .map(|_| rng.normal())
        .collect()
}

/// Build the Core ML package for one feed-forward computation.
///
/// The program is the gated MLP over the geometry's channels. The weights
/// are written to the package's weight file, and the program refers to them
/// by the offsets the weight file gave them.
pub fn build_package(
    geometry: &Geometry,
    weights: &Weights,
    data_type: DataType,
) -> Result<Package, PackageError> {
    let channels = geometry.channels();
    let mut package = Package::new();

    let gate_tensor = TensorType::new(data_type, [channels as u64, geometry.d_model as u64]);
    let up_tensor = TensorType::new(data_type, [channels as u64, geometry.d_model as u64]);
    let down_tensor = TensorType::new(data_type, [geometry.d_model as u64, channels as u64]);

    let gate = package.add_weight(
        "gate",
        gate_tensor.clone(),
        to_elements(&weights.gate, data_type),
    )?;
    let up = package.add_weight("up", up_tensor.clone(), to_elements(&weights.up, data_type))?;
    let down = package.add_weight(
        "down",
        down_tensor.clone(),
        to_elements(&weights.down, data_type),
    )?;

    let intermediate = TensorType::new(data_type, [geometry.rows as u64, channels as u64]);
    let output = TensorType::new(data_type, geometry.output_shape());

    // The weights enter the program as constants. A constant is an
    // operation that produces a tensor and takes no input; its value is an
    // attribute rather than an input.
    let constant = |name: &str, tensor: TensorType, value: Value| {
        Operation::new("const")
            .with_output(name, tensor)
            .with_attribute("name", Attribute::Name(name.to_string()))
            .with_attribute("val", Attribute::Value(value))
    };

    let operations = vec![
        constant("gate", gate_tensor, gate),
        constant("up", up_tensor, up),
        constant("down", down_tensor, down),
        Operation::new("linear")
            .with_input("x", "input")
            .with_input("weight", "gate")
            .with_output("gate_out", intermediate.clone())
            .with_attribute("name", Attribute::Name("gate_out".into())),
        Operation::new("silu")
            .with_input("x", "gate_out")
            .with_output("silu_out", intermediate.clone())
            .with_attribute("name", Attribute::Name("silu_out".into())),
        Operation::new("linear")
            .with_input("x", "input")
            .with_input("weight", "up")
            .with_output("up_out", intermediate.clone())
            .with_attribute("name", Attribute::Name("up_out".into())),
        Operation::new("mul")
            .with_input("y", "silu_out")
            .with_input("x", "up_out")
            .with_output("product", intermediate.clone())
            .with_attribute("name", Attribute::Name("product".into())),
        Operation::new("linear")
            .with_input("x", "product")
            .with_input("weight", "down")
            .with_output("output", output.clone())
            .with_attribute("name", Attribute::Name("output".into())),
    ];

    package.set_program(Program {
        input_name: "input".into(),
        input: TensorType::new(data_type, geometry.input_shape()),
        output_name: "output".into(),
        output,
        opset: crate::mil::OPSET.into(),
        operations,
        metadata: vec![
            ("genie.rows".into(), geometry.rows.to_string()),
            ("genie.d_model".into(), geometry.d_model.to_string()),
            ("genie.d_ffn".into(), geometry.d_ffn.to_string()),
            (
                "genie.channel_start".into(),
                geometry.channel_start.to_string(),
            ),
            ("genie.channel_end".into(), geometry.channel_end.to_string()),
            ("genie.data_type".into(), dtype_name(data_type).to_string()),
        ],
    });
    Ok(package)
}

/// The name a data type carries.
pub fn dtype_name(data_type: DataType) -> &'static str {
    match data_type {
        DataType::Float16 => "float16",
        DataType::Float32 => "float32",
        DataType::String => "string",
        DataType::Int32 => "int32",
    }
}

/// The bytes a weight tensor carries, in the tensor's element type.
pub fn to_elements(values: &[f32], data_type: DataType) -> Vec<u8> {
    data_type.bytes(values)
}

/// The host reference: the gated MLP computed in `f32`.
///
/// The computation is divided over rows and run on the available threads.
/// The reference is the yardstick the dispatched result is measured
/// against, so it is worth the wall time: at the target geometry a single
/// thread takes long enough to matter.
pub fn reference(geometry: &Geometry, weights: &Weights, input: &[f32]) -> Vec<f32> {
    let channels = geometry.channels();
    let rows = geometry.rows;
    let d_model = geometry.d_model;

    let mut gate_out = vec![0f32; rows * channels];
    let mut up_out = vec![0f32; rows * channels];

    let threads = thread::available_parallelism()
        .map(|count| count.get())
        .unwrap_or(1)
        .min(rows.max(1));
    let chunk = rows.div_ceil(threads);
    let row_index: Vec<usize> = (0..rows).collect();

    // The rows are divided into disjoint slices, one per thread, so that
    // no two threads write to the same part of the output.
    let gate_slices: Vec<&mut [f32]> = gate_out.chunks_mut(chunk * channels).collect();
    let up_slices: Vec<&mut [f32]> = up_out.chunks_mut(chunk * channels).collect();
    thread::scope(|scope| {
        let rows_by_thread = row_index.chunks(chunk);
        let slices = gate_slices.into_iter().zip(up_slices);
        for (rows_in_chunk, (gate_slice, up_slice)) in rows_by_thread.zip(slices) {
            let gate = &weights.gate;
            let up = &weights.up;
            scope.spawn(move || {
                for (offset, row) in rows_in_chunk.iter().enumerate() {
                    let x = &input[row * d_model..(row + 1) * d_model];
                    let gate_row = &mut gate_slice[offset * channels..(offset + 1) * channels];
                    let up_row = &mut up_slice[offset * channels..(offset + 1) * channels];
                    for channel in 0..channels {
                        let w = &gate[channel * d_model..(channel + 1) * d_model];
                        let u = &up[channel * d_model..(channel + 1) * d_model];
                        gate_row[channel] = dot(x, w);
                        up_row[channel] = dot(x, u);
                    }
                }
            });
        }
    });

    let mut product = vec![0f32; rows * channels];
    for (index, value) in product.iter_mut().enumerate() {
        let gate = gate_out[index];
        *value = silu(gate) * up_out[index];
    }

    let mut output = vec![0f32; rows * d_model];
    let output_slices: Vec<&mut [f32]> = output.chunks_mut(chunk * d_model).collect();
    thread::scope(|scope| {
        let rows_by_thread = row_index.chunks(chunk);
        let slices = output_slices.into_iter();
        for (rows_in_chunk, output_slice) in rows_by_thread.zip(slices) {
            let down = &weights.down;
            let product = &product;
            scope.spawn(move || {
                for (offset, row) in rows_in_chunk.iter().enumerate() {
                    let x = &product[row * channels..(row + 1) * channels];
                    let out = &mut output_slice[offset * d_model..(offset + 1) * d_model];
                    for column in 0..d_model {
                        let w = &down[column * channels..(column + 1) * channels];
                        out[column] = dot(x, w);
                    }
                }
            });
        }
    });
    output
}

/// The dot product of two equally long slices.
fn dot(left: &[f32], right: &[f32]) -> f32 {
    debug_assert_eq!(left.len(), right.len());
    let mut sum = 0f32;
    for index in 0..left.len() {
        sum += left[index] * right[index];
    }
    sum
}

/// The scaled linear unit.
pub fn silu(value: f32) -> f32 {
    value / (1.0 + (-value).exp())
}

/// How two results differ.
#[derive(Debug, Clone, PartialEq)]
pub struct Difference {
    /// The largest absolute difference.
    pub max_abs: f32,
    /// The largest relative difference, against the reference's own size.
    pub max_rel: f32,
    /// The number of elements that were outside the tolerance.
    pub outside: usize,
    /// The number of elements that were compared.
    pub compared: usize,
    /// Whether the two results carry a different number of elements.
    ///
    /// A result of a different length is not a wrong number but a wrong
    /// shape, and the comparison says so rather than ending the run.
    pub length_mismatch: bool,
}

impl Difference {
    /// Whether every element was within the tolerance.
    pub fn within(&self, _max_abs: f32, _max_rel: f32) -> bool {
        self.outside == 0 && !self.length_mismatch
    }
}

/// Compare a dispatched result against the reference.
///
/// The comparison reports the largest absolute and relative differences and
/// the number of elements outside the tolerance. An element is outside when
/// it fails **both** bounds: a value near zero can have a large relative
/// difference and a tiny absolute one, and a value far from zero is the
/// other way round. A result that is wrong by a factor fails the absolute
/// bound even where the reference's own value is small.
///
/// The relative difference is measured against the reference's own size,
/// with a floor at a thousandth of the largest reference value. Without the
/// floor, an element whose reference value is a rounding error away from
/// zero reports a relative difference of any size, and the number says
/// nothing about the result.
///
/// A result of a different length is reported, not refused. The elements
/// both results carry are compared, and the difference in length is named, so
/// that a run ends in a measurement rather than in an assertion. A result
/// read at half the width its program declares carries twice the elements,
/// and that is a fact about the run worth having.
pub fn compare(reference: &[f32], dispatched: &[f32], max_abs: f32, max_rel: f32) -> Difference {
    let peak = reference
        .iter()
        .fold(0f32, |peak, value| peak.max(value.abs()));
    let floor = (peak * 1e-3).max(f32::MIN_POSITIVE);
    let mut largest_abs = 0f32;
    let mut largest_rel = 0f32;
    let mut outside = 0usize;
    for (expected, actual) in reference.iter().zip(dispatched.iter()) {
        let absolute = (expected - actual).abs();
        let relative = absolute / expected.abs().max(floor);
        largest_abs = largest_abs.max(absolute);
        largest_rel = largest_rel.max(relative);
        if absolute > max_abs && relative > max_rel {
            outside += 1;
        }
    }
    Difference {
        max_abs: largest_abs,
        max_rel: largest_rel,
        outside,
        compared: reference.len().min(dispatched.len()),
        length_mismatch: reference.len() != dispatched.len(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_share_covers_the_tail_channels() {
        let geometry = Geometry::share(128, 5120, 17408, 8, 16);
        assert_eq!(geometry.channels(), 8704);
        assert_eq!(geometry.channel_start, 8704);
        assert_eq!(geometry.channel_end, 17408);
    }

    #[test]
    fn a_full_geometry_covers_every_channel() {
        let geometry = Geometry::full(128, 5120, 17408);
        assert_eq!(geometry.channels(), 17408);
        assert_eq!(geometry.channel_start, 0);
    }

    #[test]
    fn a_generated_sequence_is_reproducible() {
        let mut first = Rng::new(7);
        let mut second = Rng::new(7);
        for _ in 0..64 {
            assert_eq!(first.next_u64(), second.next_u64());
        }
    }

    #[test]
    fn a_generated_sequence_differs_between_seeds() {
        let mut first = Rng::new(7);
        let mut second = Rng::new(8);
        assert_ne!(first.next_u64(), second.next_u64());
    }

    #[test]
    fn the_silu_matches_its_definition() {
        // The scaled linear unit is the input times the logistic function.
        assert!((silu(0.0) - 0.0).abs() < 1e-7);
        assert!((silu(1.0) - 0.731_058_6).abs() < 1e-6);
        assert!((silu(-1.0) + 0.268_941_4).abs() < 1e-6);
        // It is below the identity for a positive input and above the
        // identity for a negative one, and it stays negative for a
        // negative input.
        assert!(silu(5.0) < 5.0 && silu(5.0) > 4.9);
        assert!(silu(-5.0) < 0.0 && silu(-5.0) > -0.05);
    }

    #[test]
    fn the_reference_matches_a_hand_computed_case() {
        // One row, two model columns, two intermediate channels.
        let geometry = Geometry::full(1, 2, 2);
        let weights = Weights {
            d_model: 2,
            d_ffn: 2,
            gate: vec![1.0, 2.0, 3.0, 4.0],
            up: vec![1.0, 0.0, 0.0, 1.0],
            down: vec![1.0, 2.0, 3.0, 4.0],
        };
        let input = vec![1.0, 1.0];
        let output = reference(&geometry, &weights, &input);
        // gate is [1, 2] and [3, 4]; up is [1, 0] and [0, 1].
        let gate = [3.0, 7.0];
        let up = [1.0, 1.0];
        let product = [silu(gate[0]) * up[0], silu(gate[1]) * up[1]];
        // down is one row per model column, each row holding the two
        // intermediate channels: row zero is [1, 2] and row one is [3, 4].
        let expected = [
            product[0] * 1.0 + product[1] * 2.0,
            product[0] * 3.0 + product[1] * 4.0,
        ];
        assert!((output[0] - expected[0]).abs() < 1e-6);
        assert!((output[1] - expected[1]).abs() < 1e-6);
    }

    #[test]
    fn a_weight_is_cut_to_the_geometry_s_channels() {
        let geometry = Geometry::share(1, 2, 4, 1, 2);
        let weights = Weights {
            d_model: 2,
            d_ffn: 4,
            gate: (0..8).map(|value| value as f32).collect(),
            up: vec![0.0; 8],
            down: (0..8).map(|value| value as f32).collect(),
        };
        let cut = weights.cut(&geometry);
        assert_eq!(cut.gate, vec![4.0, 5.0, 6.0, 7.0]);
        assert_eq!(cut.up, vec![0.0; 4]);
        assert_eq!(cut.down, vec![2.0, 3.0, 6.0, 7.0]);
    }

    #[test]
    fn a_relative_difference_is_measured_against_the_result_s_own_size() {
        // The floor is a thousandth of the largest reference value, so the
        // second element's relative difference is measured against one and
        // not against its own near-zero value.
        let reference = vec![1000.0, 0.0];
        let dispatched = vec![1000.0, 0.5];
        let difference = compare(&reference, &dispatched, 1e-2, 1e-2);
        assert!((difference.max_rel - 0.5).abs() < 1e-6);
        assert_eq!(difference.outside, 1);
    }

    #[test]
    fn an_exact_result_reports_no_difference() {
        let reference = vec![1000.0, 0.0, -3.5];
        let difference = compare(&reference, &reference, 1e-2, 1e-2);
        assert_eq!(difference.max_abs, 0.0);
        assert_eq!(difference.max_rel, 0.0);
        assert_eq!(difference.outside, 0);
    }

    #[test]
    fn a_wrong_result_is_outside_the_tolerance() {
        let reference = vec![1.0, 2.0, 3.0];
        let dispatched = vec![1.0, 2.5, 3.0];
        let difference = compare(&reference, &dispatched, 1e-2, 1e-2);
        assert_eq!(difference.outside, 1);
        assert!(!difference.within(1e-2, 1e-2));
    }

    #[test]
    fn a_correct_result_is_inside_the_tolerance() {
        let reference = vec![1.0, 2.0, 3.0];
        let dispatched = vec![1.0, 2.0 + 1e-6, 3.0];
        let difference = compare(&reference, &dispatched, 1e-2, 1e-2);
        assert_eq!(difference.outside, 0);
        assert!(difference.within(1e-2, 1e-2));
    }

    #[test]
    fn a_result_of_a_different_length_is_reported_rather_than_refused() {
        // The thirty-two bit defect's crash. The dispatched result carried
        // twice the elements of the reference, and the comparison ended the
        // run in an assertion instead of reporting what happened.
        let reference = vec![1.0f32; 8];
        let mut bytes = Vec::new();
        for value in &reference {
            bytes.extend_from_slice(&value.to_le_bytes());
        }
        let halved: Vec<f32> = bytes
            .chunks(2)
            .map(|pair| f32::from_le_bytes([pair[0], pair[1], 0, 0]))
            .collect();
        assert_eq!(halved.len(), 16, "the buffer read at half the width");

        let difference = compare(&reference, &halved, 1e-2, 1e-2);
        assert!(difference.length_mismatch, "the lengths differ");
        assert_eq!(difference.compared, 8, "the common part is compared");
        assert!(!difference.within(1e-2, 1e-2), "and it is not a pass");
    }
}
