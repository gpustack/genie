//! The conv control: a small convolution program.
//!
//! The refusal the lane measured is a property of one program class: a
//! gated feed-forward block that is wide in its intermediate channels. The
//! question the control answers is whether the *environment* refuses
//! programs, or whether that one class is refused. A convolution network is
//! the class the Neural Engine is known to take, so a program of that class
//! is the discriminating test.
//!
//! The program is deliberately small. It is a control, not a candidate: it
//! says whether the compiler takes a convolution at all on this machine, and
//! its latency is not a number any other arm may be compared with.
//!
//! # The program
//!
//! ```text
//! conv( conv( x, w1, b1 ), w2, b2 )
//! ```
//!
//! Both convolutions stride by one and pad validly, so the spatial size
//! shrinks by the kernel's reach at each step. The tensors are laid out the
//! way Core ML's MIL schema lays a convolution out: the batch first, then
//! the channels, then the spatial axes.
//!
//! # The reference
//!
//! The reference is computed on the host, in `f32`, over the same weights
//! the program carries, and it is divided over the batch so that a wide
//! control does not cost the coordinator minutes.

use std::ops::Range;
use std::thread;

use crate::ffn::{dtype_name, to_elements, Rng};
use crate::mil::{Attribute, DataType, Operation, Program, TensorType, Value};
use crate::package::{Package, PackageError};

/// The number of channels an image carries into the first convolution.
pub const CHANNELS_IN: usize = 3;

/// The number of channels the first convolution produces.
pub const CHANNELS_MID: usize = 64;

/// The number of channels the second convolution produces.
pub const CHANNELS_OUT: usize = 64;

/// The height of an image.
pub const HEIGHT: usize = 32;

/// The width of an image.
pub const WIDTH: usize = 32;

/// The size of the convolution kernel.
pub const KERNEL: usize = 3;

/// The name the package gives this program.
pub const PROGRAM: &str = "conv";

/// The geometry of one convolution program.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ConvGeometry {
    /// The number of images the program processes at once.
    pub rows: usize,
    /// The number of channels an image carries in.
    pub channels_in: usize,
    /// The number of channels the first convolution produces.
    pub channels_mid: usize,
    /// The number of channels the second convolution produces.
    pub channels_out: usize,
    /// The height of an image.
    pub height: usize,
    /// The width of an image.
    pub width: usize,
    /// The size of the convolution kernel.
    pub kernel: usize,
}

impl ConvGeometry {
    /// The geometry the control program uses, at a given batch size.
    pub fn control(rows: usize) -> Self {
        Self {
            rows,
            channels_in: CHANNELS_IN,
            channels_mid: CHANNELS_MID,
            channels_out: CHANNELS_OUT,
            height: HEIGHT,
            width: WIDTH,
            kernel: KERNEL,
        }
    }

    /// The shape of the program's input.
    pub fn input_shape(&self) -> Vec<u64> {
        vec![
            self.rows as u64,
            self.channels_in as u64,
            self.height as u64,
            self.width as u64,
        ]
    }

    /// The shape of the first convolution's output.
    pub fn middle_shape(&self) -> Vec<u64> {
        vec![
            self.rows as u64,
            self.channels_mid as u64,
            (self.height + 1 - self.kernel) as u64,
            (self.width + 1 - self.kernel) as u64,
        ]
    }

    /// The shape of the program's output.
    pub fn output_shape(&self) -> Vec<u64> {
        // Each valid convolution shrinks a spatial axis by the kernel's
        // reach, and there are two of them.
        let reach = 2 * (self.kernel - 1);
        vec![
            self.rows as u64,
            self.channels_out as u64,
            (self.height - reach) as u64,
            (self.width - reach) as u64,
        ]
    }
}

/// The weights a convolution program uses.
#[derive(Debug, Clone)]
pub struct ConvWeights {
    /// The first convolution's weights, row major over output channel,
    /// input channel, and the kernel's two axes.
    pub first: Vec<f32>,
    /// The first convolution's bias.
    pub first_bias: Vec<f32>,
    /// The second convolution's weights.
    pub second: Vec<f32>,
    /// The second convolution's bias.
    pub second_bias: Vec<f32>,
}

/// The weights a synthetic run uses.
///
/// The scale is one over the square root of the terms each output sums, so
/// that the output has the size of its input. A control whose output is a
/// rounding error away from zero would sit inside the absolute tolerance
/// whatever it computed, and the comparison would say nothing.
pub fn synthetic_weights(geometry: &ConvGeometry, seed: u64) -> ConvWeights {
    let mut rng = Rng::new(seed);
    let first_terms = (geometry.channels_in * geometry.kernel * geometry.kernel) as f32;
    let second_terms = (geometry.channels_mid * geometry.kernel * geometry.kernel) as f32;
    let first_scale = 1.0 / first_terms.sqrt();
    let second_scale = 1.0 / second_terms.sqrt();
    let mut first = Vec::with_capacity(
        geometry.channels_mid * geometry.channels_in * geometry.kernel * geometry.kernel,
    );
    let mut first_bias = Vec::with_capacity(geometry.channels_mid);
    let mut second = Vec::with_capacity(
        geometry.channels_out * geometry.channels_mid * geometry.kernel * geometry.kernel,
    );
    let mut second_bias = Vec::with_capacity(geometry.channels_out);
    for _ in 0..first.capacity() {
        first.push(rng.normal() * first_scale);
    }
    for _ in 0..first_bias.capacity() {
        first_bias.push(rng.normal() * first_scale);
    }
    for _ in 0..second.capacity() {
        second.push(rng.normal() * second_scale);
    }
    for _ in 0..second_bias.capacity() {
        second_bias.push(rng.normal() * second_scale);
    }
    ConvWeights {
        first,
        first_bias,
        second,
        second_bias,
    }
}

/// The input a synthetic run feeds.
pub fn synthetic_input(geometry: &ConvGeometry, seed: u64) -> Vec<f32> {
    let mut rng = Rng::new(seed);
    (0..geometry.rows * geometry.channels_in * geometry.height * geometry.width)
        .map(|_| rng.normal())
        .collect()
}

/// Build the Core ML package for one convolution program.
///
/// The weights enter the program as constants, the way a feed-forward
/// block's weights do. The convolution's own parameters — the strides, the
/// padding, the dilations, the groups, and the padding kind — are
/// constants too: Core ML's MIL schema holds them as integer and string
/// tensors, and the operation reads them by name.
pub fn build_package(
    geometry: &ConvGeometry,
    weights: &ConvWeights,
    data_type: DataType,
) -> Result<Package, PackageError> {
    let mut package = Package::new();

    let kernel = geometry.kernel as u64;
    let first_tensor = TensorType::new(
        data_type,
        [
            geometry.channels_mid as u64,
            geometry.channels_in as u64,
            kernel,
            kernel,
        ],
    );
    let first_bias_tensor = TensorType::new(data_type, [geometry.channels_mid as u64]);
    let second_tensor = TensorType::new(
        data_type,
        [
            geometry.channels_out as u64,
            geometry.channels_mid as u64,
            kernel,
            kernel,
        ],
    );
    let second_bias_tensor = TensorType::new(data_type, [geometry.channels_out as u64]);

    let first = package.add_weight(
        "first_weight",
        first_tensor.clone(),
        to_elements(&weights.first, data_type),
    )?;
    let first_bias = package.add_weight(
        "first_bias",
        first_bias_tensor.clone(),
        to_elements(&weights.first_bias, data_type),
    )?;
    let second = package.add_weight(
        "second_weight",
        second_tensor.clone(),
        to_elements(&weights.second, data_type),
    )?;
    let second_bias = package.add_weight(
        "second_bias",
        second_bias_tensor.clone(),
        to_elements(&weights.second_bias, data_type),
    )?;

    let middle = TensorType::new(data_type, geometry.middle_shape());
    let output = TensorType::new(data_type, geometry.output_shape());

    let operations = vec![
        constant("first_weight", first_tensor, first),
        constant("first_bias", first_bias_tensor, first_bias),
        constant("second_weight", second_tensor, second),
        constant("second_bias", second_bias_tensor, second_bias),
        int_constant("strides", &[1, 1]),
        int_constant("dilations", &[1, 1]),
        // The padding of a valid convolution is four zeros: two for each
        // spatial axis, one for each side of it.
        int_constant("pad", &[0, 0, 0, 0]),
        string_constant("pad_type", "valid"),
        // The number of groups is a single integer, not a tensor of them.
        scalar_int_constant("groups", 1),
        convolution(
            "first",
            "input",
            "first_weight",
            "first_bias",
            middle.clone(),
        ),
        // The last operation carries the program's own output, because the
        // block names its output after the operation that produces it.
        convolution(
            "output",
            "first",
            "second_weight",
            "second_bias",
            output.clone(),
        ),
    ];

    package.set_program(Program {
        input_name: "input".into(),
        input: TensorType::new(data_type, geometry.input_shape()),
        output_name: "output".into(),
        output,
        opset: crate::mil::OPSET.into(),
        operations,
        metadata: vec![
            ("genie.program".into(), PROGRAM.into()),
            ("genie.rows".into(), geometry.rows.to_string()),
            (
                "genie.conv.channels_in".into(),
                geometry.channels_in.to_string(),
            ),
            (
                "genie.conv.channels_mid".into(),
                geometry.channels_mid.to_string(),
            ),
            (
                "genie.conv.channels_out".into(),
                geometry.channels_out.to_string(),
            ),
            ("genie.conv.height".into(), geometry.height.to_string()),
            ("genie.conv.width".into(), geometry.width.to_string()),
            ("genie.conv.kernel".into(), geometry.kernel.to_string()),
            ("genie.data_type".into(), dtype_name(data_type).to_string()),
        ],
    });
    Ok(package)
}

/// A constant that carries a tensor.
fn constant(name: &str, tensor: TensorType, value: Value) -> Operation {
    Operation::new("const")
        .with_output(name, tensor)
        .with_attribute("name", Attribute::Name(name.to_string()))
        .with_attribute("val", Attribute::Value(value))
}

/// A constant that carries integers.
fn int_constant(name: &str, values: &[i32]) -> Operation {
    let tensor = TensorType::new(DataType::Int32, [values.len() as u64]);
    constant(name, tensor.clone(), Value::ints(tensor, values.to_vec()))
}

/// A constant that carries a string.
fn string_constant(name: &str, value: &str) -> Operation {
    // The MIL schema has no string type of its own: a string is a tensor of
    // the string element type with no dimensions.
    let tensor = TensorType::new(DataType::String, []);
    constant(
        name,
        tensor.clone(),
        Value::strings(tensor, vec![value.to_string()]),
    )
}

/// A constant that carries a single integer.
///
/// The number of groups is a scalar, not a tensor of them: Core ML's
/// convolution reads it as a rank-zero integer tensor.
fn scalar_int_constant(name: &str, value: i32) -> Operation {
    let tensor = TensorType::new(DataType::Int32, []);
    constant(name, tensor.clone(), Value::ints(tensor, vec![value]))
}

/// A convolution that reads the program's shared parameters.
fn convolution(name: &str, input: &str, weight: &str, bias: &str, output: TensorType) -> Operation {
    Operation::new("conv")
        .with_input("x", input)
        .with_input("weight", weight)
        .with_input("bias", bias)
        .with_input("strides", "strides")
        .with_input("pad_type", "pad_type")
        .with_input("pad", "pad")
        .with_input("dilations", "dilations")
        .with_input("groups", "groups")
        .with_output(name, output)
        .with_attribute("name", Attribute::Name(name.to_string()))
}

/// The host reference: the two convolutions computed in `f32`.
///
/// The work is divided over the batch, so that a wide control does not cost
/// the coordinator minutes.
pub fn reference(geometry: &ConvGeometry, weights: &ConvWeights, input: &[f32]) -> Vec<f32> {
    let middle = convolve(
        input,
        &Layer {
            images: geometry.rows,
            channels_in: geometry.channels_in,
            channels_out: geometry.channels_mid,
            height: geometry.height,
            width: geometry.width,
            kernel: geometry.kernel,
        },
        &weights.first,
        &weights.first_bias,
    );
    convolve(
        &middle,
        &Layer {
            images: geometry.rows,
            channels_in: geometry.channels_mid,
            channels_out: geometry.channels_out,
            height: geometry.height + 1 - geometry.kernel,
            width: geometry.width + 1 - geometry.kernel,
            kernel: geometry.kernel,
        },
        &weights.second,
        &weights.second_bias,
    )
}

/// The shape one convolution reads and writes.
struct Layer {
    /// The number of images.
    images: usize,
    /// The number of channels an image carries in.
    channels_in: usize,
    /// The number of channels the convolution produces.
    channels_out: usize,
    /// The height of an image.
    height: usize,
    /// The width of an image.
    width: usize,
    /// The size of the convolution kernel.
    kernel: usize,
}

/// One convolution, computed over the whole batch.
fn convolve(input: &[f32], shape: &Layer, weight: &[f32], bias: &[f32]) -> Vec<f32> {
    let out_height = shape.height + 1 - shape.kernel;
    let out_width = shape.width + 1 - shape.kernel;
    let mut output = vec![0f32; shape.images * shape.channels_out * out_height * out_width];

    let threads = thread::available_parallelism()
        .map(|count| count.get())
        .unwrap_or(1)
        .min(shape.images.max(1));
    let chunk = shape.images.div_ceil(threads);
    let images: Vec<usize> = (0..shape.images).collect();
    let slices: Vec<&mut [f32]> = output
        .chunks_mut(chunk * shape.channels_out * out_height * out_width)
        .collect();

    thread::scope(|scope| {
        let by_thread = images.chunks(chunk);
        let slices = slices.into_iter();
        for (images_in_chunk, slice) in by_thread.zip(slices) {
            let range = match (images_in_chunk.first(), images_in_chunk.last()) {
                (Some(first), Some(last)) => *first..(*last + 1),
                _ => continue,
            };
            scope.spawn(move || {
                convolve_range(input, slice, range, shape, weight, bias);
            });
        }
    });
    output
}

/// One convolution over a range of images.
fn convolve_range(
    input: &[f32],
    output: &mut [f32],
    images: Range<usize>,
    shape: &Layer,
    weight: &[f32],
    bias: &[f32],
) {
    let out_height = shape.height + 1 - shape.kernel;
    let out_width = shape.width + 1 - shape.kernel;
    let kernel_area = shape.kernel * shape.kernel;
    // The output slice holds the images of this thread only, so the index
    // is counted from the first of them.
    let first_image = images.start;
    for image in images {
        for out_channel in 0..shape.channels_out {
            for out_y in 0..out_height {
                for out_x in 0..out_width {
                    let mut sum = bias[out_channel];
                    for in_channel in 0..shape.channels_in {
                        let weights = &weight
                            [(out_channel * shape.channels_in + in_channel) * kernel_area..]
                            [..kernel_area];
                        let plane = &input[(image * shape.channels_in + in_channel)
                            * shape.height
                            * shape.width..][..shape.height * shape.width];
                        for ky in 0..shape.kernel {
                            let row = &plane[(out_y + ky) * shape.width..][..shape.width];
                            let line = &weights[ky * shape.kernel..][..shape.kernel];
                            for kx in 0..shape.kernel {
                                sum += row[out_x + kx] * line[kx];
                            }
                        }
                    }
                    let index = (((image - first_image) * shape.channels_out + out_channel)
                        * out_height
                        + out_y)
                        * out_width
                        + out_x;
                    output[index] = sum;
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_valid_convolution_shrinks_the_spatial_size_by_the_kernel() {
        let geometry = ConvGeometry::control(1);
        assert_eq!(
            geometry.input_shape(),
            vec![1, 3, 32, 32],
            "the input carries the batch, the channels, and the spatial axes"
        );
        assert_eq!(geometry.middle_shape(), vec![1, 64, 30, 30]);
        assert_eq!(geometry.output_shape(), vec![1, 64, 28, 28]);
    }

    #[test]
    fn the_reference_matches_a_hand_computed_case() {
        // One image, one input channel, one output channel, a two by two
        // kernel over a three by three image, with no padding.
        let geometry = ConvGeometry {
            rows: 1,
            channels_in: 1,
            channels_mid: 1,
            channels_out: 1,
            height: 3,
            width: 3,
            kernel: 2,
        };
        let weights = ConvWeights {
            first: vec![1.0, 2.0, 3.0, 4.0],
            first_bias: vec![0.0],
            second: vec![1.0, 1.0, 1.0, 1.0],
            second_bias: vec![0.0],
        };
        let input = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0];
        let output = reference(&geometry, &weights, &input);
        // The first convolution weighs each two by two window with the
        // kernel [1, 2; 3, 4].
        let first = [
            1.0 * 1.0 + 2.0 * 2.0 + 4.0 * 3.0 + 5.0 * 4.0,
            2.0 * 1.0 + 3.0 * 2.0 + 5.0 * 3.0 + 6.0 * 4.0,
            4.0 * 1.0 + 5.0 * 2.0 + 7.0 * 3.0 + 8.0 * 4.0,
            5.0 * 1.0 + 6.0 * 2.0 + 8.0 * 3.0 + 9.0 * 4.0,
        ];
        // The second convolution sums the two by two window of that.
        let expected = first.iter().sum::<f32>();
        assert_eq!(output, vec![expected]);
    }

    #[test]
    fn the_reference_reads_the_weights_the_way_the_program_does() {
        // Two output channels, so that a weight that is read against the
        // wrong axis shows up.
        let geometry = ConvGeometry {
            rows: 1,
            channels_in: 1,
            channels_mid: 2,
            channels_out: 1,
            height: 4,
            width: 4,
            kernel: 2,
        };
        let weights = ConvWeights {
            // The first output channel keeps the top left corner of each
            // window, and the second keeps the bottom right one.
            first: vec![
                1.0, 0.0, 0.0, 0.0, //
                0.0, 0.0, 0.0, 1.0,
            ],
            first_bias: vec![0.0, 0.0],
            // The second convolution reads the first channel and ignores the
            // second.
            second: vec![
                1.0, 1.0, 1.0, 1.0, //
                0.0, 0.0, 0.0, 0.0,
            ],
            second_bias: vec![0.0],
        };
        let input = (1..=16).map(|value| value as f32).collect::<Vec<f32>>();
        let output = reference(&geometry, &weights, &input);
        // The first channel holds the top left corner of each window, and
        // the second convolution sums two by two windows of it.
        assert_eq!(output, vec![14.0, 18.0, 30.0, 34.0]);
    }

    #[test]
    fn the_generated_weights_have_the_size_the_program_expects() {
        let geometry = ConvGeometry::control(2);
        let weights = synthetic_weights(&geometry, 7);
        assert_eq!(weights.first.len(), 64 * 3 * 3 * 3);
        assert_eq!(weights.first_bias.len(), 64);
        assert_eq!(weights.second.len(), 64 * 64 * 3 * 3);
        assert_eq!(weights.second_bias.len(), 64);
    }

    #[test]
    fn the_generated_input_has_the_size_the_program_expects() {
        let geometry = ConvGeometry::control(2);
        let input = synthetic_input(&geometry, 7);
        assert_eq!(input.len(), 2 * 3 * 32 * 32);
    }
}
