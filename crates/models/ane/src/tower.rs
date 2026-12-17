//! The visual tower's stages: their real shapes, the Core ML program one of
//! them becomes, and the numerical question that decides the stage.
//!
//! # What the tower actually is
//!
//! The in-tree tower is **not** convolution-dense. It is a 27-block
//! transformer over patch rows, and every one of its stages is a matrix
//! multiplication, a pointwise activation, a layer norm, or an attention.
//!
//! There is exactly **one** convolution-shaped artifact in it: the
//! patch-embedding weight, which the checkpoint stores as the five-dimensional
//! conv tensor `[1152, 3, 2, 16, 16]` and the tower **executes as a
//! matmul** over the flattened patch rows
//! (`qwen3_5::vision::encode_vision_patch_embed`). Its kernel is sixteen by
//! sixteen, its temporal extent is two frames, its stride is the patch size,
//! and it reads three channels. The tower has no other convolution.
//!
//! That matters to this lane because the matrix already answered the program
//! class question for the tower's actual class: the accepted cells M1 through
//! M4 are a `linear`, a pointwise activation, a multiply, and a `linear` —
//! which is the tower's stage shape. The open question is the tower's
//! **shapes**, not its class.
//!
//! # The widths come from the tower
//!
//! Every width here is read from `qwen3_5::vision`, so the inventory cannot
//! drift away from the tower it describes. A test asserts that.
//!
//! # The numerical question
//!
//! The tower's own device path is **bf16 weights, f32 activations, f32
//! accumulation** — the Metal kernel upcasts each bf16 weight to `float`
//! before multiplying and accumulates in `float`. A Core ML program that
//! stores its tensors in binary16 is therefore **a different program**, not
//! the same program on another device, and its output cannot be pinned
//! bit-equal to the tower's.
//!
//! [`precision_verdict`] measures that difference on the host, with the
//! program writer's own storage conversion, and it is what decides whether a
//! stage may move to the Neural Engine at all.

use crate::ffn::{dtype_name, to_elements, Rng};
use crate::mil::{Attribute, DataType, Operation, Program, TensorType, Value};
use crate::package::{Package, PackageError};
use qwen3_5::vision as tower;

/// The name the package gives this program.
pub const PROGRAM: &str = "tower";

/// The tower's activation, as the two kernels the tower itself uses.
///
/// The tower has **two** GELU kernels and they are not interchangeable: the
/// block MLP's is the tanh approximation and the merger's is the exact
/// erf form. They agree to about `1e-3` near the origin and differ by about
/// as much in the tails, so a stage that used the wrong one would be a
/// different program.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Activation {
    /// The block MLP's activation: `0.5 x (1 + tanh(sqrt(2/pi)(x + 0.044715 x^3)))`.
    TanhGelu,
    /// The merger's activation: `0.5 x (1 + erf(x / sqrt(2)))`.
    ExactGelu,
}

impl Activation {
    /// The name the package gives this activation.
    pub fn name(self) -> &'static str {
        match self {
            Self::TanhGelu => "gelu_tanh",
            Self::ExactGelu => "gelu_exact",
        }
    }
}

/// One stage of the visual tower.
///
/// The variants are the tower's own stages, named as the tower names them.
/// The widths are the tower's, read from `qwen3_5::vision`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TowerStage {
    /// The patch embedding: `[rows, 1536]` to `[rows, 1152]`.
    ///
    /// This is the tower's only convolution-shaped stage. The checkpoint
    /// stores its weight as the conv tensor `[1152, 3, 2, 16, 16]` and the
    /// tower executes it as a matmul over the flattened patch rows.
    ///
    /// The position embedding is **not** part of this stage: it is
    /// interpolated from the request's own grid, so it is a property of the
    /// request and not of the weights, and a program compiled for one bucket
    /// cannot carry it.
    PatchEmbed,
    /// The block's fused query-key-value projection: `[rows, 1152]` to
    /// `[rows, 3456]`.
    ///
    /// The tower runs this as three separate matmuls over three row slices of
    /// one fused weight, because its matmul seam has no output-offset variant.
    /// A Core ML program has no such limit, so the fused projection is the
    /// program the stage becomes.
    Qkv,
    /// The block's attention projection: `[rows, 1152]` to `[rows, 1152]`.
    AttentionProjection,
    /// The block's MLP: `[rows, 1152]` to `[rows, 4304]`, the tanh GELU, and
    /// `[rows, 4304]` back to `[rows, 1152]`.
    ///
    /// This is the stage that carries the tower's dominant matrix work, and
    /// it is the same program shape as the feed-forward cell the matrix
    /// accepted.
    BlockMlp,
    /// The merger: `[merged, 4608]` to `[merged, 4608]`, the exact GELU, and
    /// `[merged, 4608]` to `[merged, 5120]`.
    ///
    /// The merger's input is the four-row concatenation of the tower's merge
    /// groups, so its row count is a quarter of the patch rows.
    Merger,
}

impl TowerStage {
    /// The name the package gives this stage.
    pub fn name(self) -> &'static str {
        match self {
            Self::PatchEmbed => "patch_embed",
            Self::Qkv => "qkv",
            Self::AttentionProjection => "attention_projection",
            Self::BlockMlp => "block_mlp",
            Self::Merger => "merger",
        }
    }

    /// The width the stage reads.
    pub fn input_width(self) -> usize {
        match self {
            Self::PatchEmbed => tower::VISION_PATCH_INPUT_COLUMNS,
            Self::Qkv | Self::AttentionProjection | Self::BlockMlp => tower::VISION_HIDDEN,
            Self::Merger => tower::VISION_MERGER_FC_WIDTH,
        }
    }

    /// The width the stage expands to, when it expands.
    pub fn intermediate_width(self) -> Option<usize> {
        match self {
            Self::PatchEmbed | Self::Qkv | Self::AttentionProjection => None,
            Self::BlockMlp => Some(tower::VISION_MLP),
            Self::Merger => Some(tower::VISION_MERGER_FC_WIDTH),
        }
    }

    /// The width the stage writes (using the default 27B `5120` merger width).
    pub fn output_width(self) -> usize {
        self.output_width_for(tower::VISION_OUT_HIDDEN)
    }

    /// The width the stage writes for a checkpoint with merger output width
    /// `merger_out_hidden` (e.g. `4096` for 9B / Clef-Flash or `5120` for 27B).
    pub fn output_width_for(self, merger_out_hidden: usize) -> usize {
        match self {
            Self::PatchEmbed | Self::AttentionProjection | Self::BlockMlp => tower::VISION_HIDDEN,
            Self::Qkv => tower::VISION_FUSED_QKV_OUT,
            Self::Merger => merger_out_hidden,
        }
    }

    /// The activation the stage applies, when it applies one.
    pub fn activation(self) -> Option<Activation> {
        match self {
            Self::BlockMlp => Some(Activation::TanhGelu),
            Self::Merger => Some(Activation::ExactGelu),
            Self::PatchEmbed | Self::Qkv | Self::AttentionProjection => None,
        }
    }

    /// Whether the stage's rows are the tower's merge groups rather than its
    /// patch rows.
    pub fn works_on_merged_rows(self) -> bool {
        matches!(self, Self::Merger)
    }
}

/// The geometry of one tower stage at one bucket.
///
/// The bucket is counted in **patch rows**, because that is the tower's own
/// unit. The merger's rows are derived from it: the merger reads the
/// four-row concatenation of the tower's merge groups, so it has a quarter
/// of the patch rows.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TowerGeometry {
    /// The stage this geometry is for.
    pub stage: TowerStage,
    /// The number of patch rows the bucket carries.
    pub patch_rows: usize,
    /// Merger output width (`5120` by default; `4096` on 9B / Clef-Flash).
    merger_out_hidden: usize,
}

impl TowerGeometry {
    /// A geometry for one stage at one bucket (default 27B `5120` merger width).
    pub fn new(stage: TowerStage, patch_rows: usize) -> Self {
        Self {
            stage,
            patch_rows,
            merger_out_hidden: tower::VISION_OUT_HIDDEN,
        }
    }

    /// Override the merger output width (e.g. `4096` for 9B / Clef-Flash).
    pub fn with_merger_out_hidden(mut self, merger_out_hidden: usize) -> Self {
        self.merger_out_hidden = merger_out_hidden;
        self
    }

    /// The width this geometry writes.
    pub fn output_width(&self) -> usize {
        self.stage.output_width_for(self.merger_out_hidden)
    }

    /// The width the first projection writes.
    fn first_output_width(&self) -> usize {
        self.stage
            .intermediate_width()
            .unwrap_or_else(|| self.output_width())
    }

    /// The number of rows the stage's program reads and writes.
    pub fn rows(&self) -> usize {
        if self.stage.works_on_merged_rows() {
            self.patch_rows / tower::VISION_MERGE_AREA
        } else {
            self.patch_rows
        }
    }

    /// The shape the stage's program reads.
    pub fn input_shape(&self) -> Vec<u64> {
        vec![self.rows() as u64, self.stage.input_width() as u64]
    }

    /// The shape the stage's program writes.
    pub fn output_shape(&self) -> Vec<u64> {
        vec![self.rows() as u64, self.output_width() as u64]
    }
}

/// The weights one tower stage carries.
///
/// The matrices are row major over output and input, which is the layout the
/// tower's own checkpoint uses: `mlp.linear_fc1.weight` is `[4304, 1152]`.
#[derive(Debug, Clone)]
pub struct TowerWeights {
    /// The first projection's matrix.
    pub first: Vec<f32>,
    /// The first projection's bias.
    pub first_bias: Vec<f32>,
    /// The second projection's matrix, when the stage has one.
    pub second: Option<Vec<f32>>,
    /// The second projection's bias, when the stage has one.
    pub second_bias: Option<Vec<f32>>,
}

impl TowerWeights {
    /// The weights a synthetic run uses.
    ///
    /// The values are **bf16**, because the tower's own weights are bf16 and
    /// a program that stores them in binary16 stores them exactly: binary16
    /// carries eleven mantissa bits and bf16 carries eight. Rounding the
    /// weights to bf16 first therefore removes the weights from the
    /// comparison, and leaves the input's own precision as the only
    /// difference — the assumption most favourable to the Neural Engine.
    ///
    /// The scale is small on purpose: the lane measures dispatch and
    /// precision, not quality, and a large weight makes the stage's output
    /// overflow binary16.
    pub fn synthetic(geometry: &TowerGeometry, seed: u64) -> Self {
        let mut rng = Rng::new(seed);
        let stage = geometry.stage;
        let first_out = geometry.first_output_width();
        let first_scale = 1.0 / (stage.input_width() as f32).sqrt();
        let second_scale = 1.0 / (first_out as f32).sqrt();

        let first: Vec<f32> = (0..first_out * stage.input_width())
            .map(|_| to_bf16(rng.normal() * first_scale))
            .collect();
        let first_bias: Vec<f32> = (0..first_out)
            .map(|_| to_bf16(rng.normal() * first_scale))
            .collect();

        let (second, second_bias) = match stage.intermediate_width() {
            None => (None, None),
            Some(width) => (
                Some(
                    (0..geometry.output_width() * width)
                        .map(|_| to_bf16(rng.normal() * second_scale))
                        .collect(),
                ),
                Some(
                    (0..geometry.output_width())
                        .map(|_| to_bf16(rng.normal() * second_scale))
                        .collect(),
                ),
            ),
        };
        Self {
            first,
            first_bias,
            second,
            second_bias,
        }
    }
}

/// Round a value to bf16 and back.
///
/// The tower's checkpoint stores its weights in bf16, and the tower's kernel
/// widens each of them to `float` before it multiplies. A program that stores
/// the same weights in binary16 stores them exactly, so the weights are
/// modelled as bf16 here and the comparison is left with the input alone.
fn to_bf16(value: f32) -> f32 {
    half::bf16::from_f32(value).to_f32()
}

/// The input a synthetic run feeds.
///
/// The values are the tower's own scale: the patch rows the tower reads are
/// normalized pixel values, so a unit-variance row is the right shape for a
/// stage whose weights are drawn at `1/sqrt(in)`.
pub fn synthetic_input(geometry: &TowerGeometry, seed: u64) -> Vec<f32> {
    let mut rng = Rng::new(seed);
    (0..geometry.rows() * geometry.stage.input_width())
        .map(|_| rng.normal())
        .collect()
}

/// Build the Core ML package for one tower stage.
///
/// The program is the stage's own graph: one `linear` for a stage that has
/// one projection, and `linear`, a GELU, and a second `linear` for a stage
/// that has two. The weights enter as constants, the way the feed-forward
/// program's do.
pub fn build_package(
    geometry: &TowerGeometry,
    weights: &TowerWeights,
    data_type: DataType,
) -> Result<Package, PackageError> {
    let stage = geometry.stage;
    let mut package = Package::new();

    let first_tensor = TensorType::new(
        data_type,
        [
            geometry.first_output_width() as u64,
            stage.input_width() as u64,
        ],
    );
    let first_bias_tensor = TensorType::new(data_type, [geometry.first_output_width() as u64]);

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

    let constant = |name: &str, tensor: TensorType, value: Value| {
        Operation::new("const")
            .with_output(name, tensor)
            .with_attribute("name", Attribute::Name(name.to_string()))
            .with_attribute("val", Attribute::Value(value))
    };

    let mut operations = vec![
        constant("first_weight", first_tensor, first),
        constant("first_bias", first_bias_tensor, first_bias),
    ];

    let output = TensorType::new(data_type, geometry.output_shape());

    // The stage's graph. A stage with one projection is a single `linear`
    // from the program's input to the program's output. A stage with two is
    // a `linear`, the activation, and a second `linear`.
    match stage.intermediate_width() {
        None => {
            operations.push(
                Operation::new("linear")
                    .with_input("x", "input")
                    .with_input("weight", "first_weight")
                    .with_input("bias", "first_bias")
                    .with_output("output", output.clone())
                    .with_attribute("name", Attribute::Name("output".into())),
            );
        }
        Some(width) => {
            // The first projection writes the stage's intermediate width.
            let first_output = TensorType::new(data_type, [geometry.rows() as u64, width as u64]);
            operations.push(
                Operation::new("linear")
                    .with_input("x", "input")
                    .with_input("weight", "first_weight")
                    .with_input("bias", "first_bias")
                    .with_output("first_out", first_output.clone())
                    .with_attribute("name", Attribute::Name("first_out".into())),
            );

            // The activation. Core ML's `gelu` takes the approximation as a
            // **const string input**, not as an attribute, and it spells the
            // tower's two activations `TANH_APPROXIMATION` and `EXACT`.
            let mode = match stage.activation() {
                Some(Activation::ExactGelu) => "EXACT",
                _ => "TANH_APPROXIMATION",
            };
            let mode_tensor = TensorType::new(DataType::String, []);
            operations.push(
                Operation::new("const")
                    .with_output("mode_const", mode_tensor.clone())
                    .with_attribute("name", Attribute::Name("mode_const".into()))
                    .with_attribute(
                        "val",
                        Attribute::Value(Value::strings(
                            mode_tensor.clone(),
                            vec![mode.to_string()],
                        )),
                    ),
            );
            operations.push(
                Operation::new("gelu")
                    .with_input("x", "first_out")
                    .with_input("mode", "mode_const")
                    .with_output("activated", first_output.clone())
                    .with_attribute("name", Attribute::Name("activated".into())),
            );

            let second_tensor =
                TensorType::new(data_type, [geometry.output_width() as u64, width as u64]);
            let second_bias_tensor = TensorType::new(data_type, [geometry.output_width() as u64]);
            let second = package.add_weight(
                "second_weight",
                second_tensor.clone(),
                to_elements(
                    weights
                        .second
                        .as_ref()
                        .expect("the stage has a second weight"),
                    data_type,
                ),
            )?;
            let second_bias = package.add_weight(
                "second_bias",
                second_bias_tensor.clone(),
                to_elements(
                    weights
                        .second_bias
                        .as_ref()
                        .expect("the stage has a second bias"),
                    data_type,
                ),
            )?;
            operations.push(constant("second_weight", second_tensor, second));
            operations.push(constant("second_bias", second_bias_tensor, second_bias));
            operations.push(
                Operation::new("linear")
                    .with_input("x", "activated")
                    .with_input("weight", "second_weight")
                    .with_input("bias", "second_bias")
                    .with_output("output", output.clone())
                    .with_attribute("name", Attribute::Name("output".into())),
            );
        }
    }

    package.set_program(Program {
        input_name: "input".into(),
        input: TensorType::new(data_type, geometry.input_shape()),
        output_name: "output".into(),
        output,
        opset: crate::mil::OPSET.into(),
        operations,
        metadata: vec![
            ("genie.program".into(), PROGRAM.into()),
            ("genie.tower.stage".into(), stage.name().into()),
            ("genie.rows".into(), geometry.rows().to_string()),
            ("genie.patch_rows".into(), geometry.patch_rows.to_string()),
            (
                "genie.tower.input_width".into(),
                stage.input_width().to_string(),
            ),
            (
                "genie.tower.output_width".into(),
                geometry.output_width().to_string(),
            ),
            (
                "genie.tower.intermediate_width".into(),
                stage.intermediate_width().unwrap_or(0).to_string(),
            ),
            ("genie.data_type".into(), dtype_name(data_type).to_string()),
        ],
    });
    Ok(package)
}

/// The host reference: the stage computed in `f32`.
///
/// This is the tower's own arithmetic — a f32 activation, a f32 weight, and
/// a f32 accumulation — which is what the tower's Metal kernels do.
///
/// The reference accumulates in row-major order, where the tower's kernel
/// accumulates in a tiled order. The reference is therefore a **model** of the
/// stage's arithmetic rather than the stage's arithmetic bit for bit, and it
/// is used here to isolate the one difference that is measured exactly: the
/// program's storage precision.
pub fn reference(geometry: &TowerGeometry, weights: &TowerWeights, input: &[f32]) -> Vec<f32> {
    let stage = geometry.stage;
    let rows = geometry.rows();
    let in_width = stage.input_width();
    let first_out = geometry.first_output_width();

    let mut first = vec![0f32; rows * first_out];
    for row in 0..rows {
        let x = &input[row * in_width..(row + 1) * in_width];
        for column in 0..first_out {
            let w = &weights.first[column * in_width..(column + 1) * in_width];
            first[row * first_out + column] = dot(x, w) + weights.first_bias[column];
        }
    }

    let Some(width) = stage.intermediate_width() else {
        return first;
    };

    for value in &mut first {
        *value = match stage.activation() {
            Some(Activation::ExactGelu) => gelu_exact(*value),
            _ => gelu_tanh(*value),
        };
    }

    let out_width = geometry.output_width();
    let second = weights
        .second
        .as_ref()
        .expect("the stage has a second weight");
    let second_bias = weights
        .second_bias
        .as_ref()
        .expect("the stage has a second bias");
    let mut output = vec![0f32; rows * out_width];
    for row in 0..rows {
        let x = &first[row * width..(row + 1) * width];
        for column in 0..out_width {
            let w = &second[column * width..(column + 1) * width];
            output[row * out_width + column] = dot(x, w) + second_bias[column];
        }
    }
    output
}

/// The program's own arithmetic: the same stage, with its tensors stored in
/// the program's data type.
///
/// This is the **most favourable** assumption available to the Neural Engine:
/// the values are rounded to the program's storage precision once, and the
/// arithmetic that follows is f32, which is wider than any accumulator the
/// Neural Engine is known to use. A difference that survives this is a
/// difference the device cannot make go away.
///
/// The weights are modelled as bf16, which is what the checkpoint stores, so
/// a program that stores them in binary16 stores them exactly and the
/// weights are out of the comparison. What is left is the input's own
/// precision.
pub fn program_arithmetic(
    geometry: &TowerGeometry,
    weights: &TowerWeights,
    input: &[f32],
    data_type: DataType,
) -> Vec<f32> {
    let stored_input = stored(input, data_type);
    let stored_first = stored(&weights.first, data_type);
    let stored_bias = stored(&weights.first_bias, data_type);

    let stage = geometry.stage;
    let rows = geometry.rows();
    let in_width = stage.input_width();
    let first_out = geometry.first_output_width();

    let mut first = vec![0f32; rows * first_out];
    for row in 0..rows {
        let x = &stored_input[row * in_width..(row + 1) * in_width];
        for column in 0..first_out {
            let w = &stored_first[column * in_width..(column + 1) * in_width];
            first[row * first_out + column] = dot(x, w) + stored_bias[column];
        }
    }

    let Some(width) = stage.intermediate_width() else {
        return first;
    };

    for value in &mut first {
        *value = match stage.activation() {
            Some(Activation::ExactGelu) => gelu_exact(*value),
            _ => gelu_tanh(*value),
        };
    }

    let stored_second = stored(
        weights
            .second
            .as_ref()
            .expect("the stage has a second weight"),
        data_type,
    );
    let stored_second_bias = stored(
        weights
            .second_bias
            .as_ref()
            .expect("the stage has a second bias"),
        data_type,
    );
    let out_width = geometry.output_width();
    let mut output = vec![0f32; rows * out_width];
    for row in 0..rows {
        let x = &first[row * width..(row + 1) * width];
        for column in 0..out_width {
            let w = &stored_second[column * width..(column + 1) * width];
            output[row * out_width + column] = dot(x, w) + stored_second_bias[column];
        }
    }
    output
}

/// The values a tensor holds once it is stored in this type.
///
/// The conversion is the package writer's own, so the comparison uses the
/// same rounding the program would be given.
fn stored(values: &[f32], data_type: DataType) -> Vec<f32> {
    data_type.values(&data_type.bytes(values))
}

/// What the program's storage precision costs the stage's arithmetic.
///
/// This is the verdict that decides whether a stage may move to the Neural
/// Engine. The tower's own device path is f32 in, f32 throughout, and a
/// program that stores its tensors in binary16 is a different program, so the
/// question is not whether the two agree within a tolerance — it is whether
/// they agree **bit for bit**.
#[derive(Debug, Clone, PartialEq)]
pub struct PrecisionVerdict {
    /// The number of input elements the program stores exactly.
    pub exact_inputs: usize,
    /// The number of input elements the program was given.
    pub inputs: usize,
    /// The number of output elements that differ bit for bit.
    pub differing_outputs: usize,
    /// The number of output elements that were compared.
    pub outputs: usize,
    /// The largest relative difference between the two outputs.
    pub max_rel: f32,
}

impl PrecisionVerdict {
    /// Whether the program's output is bit-equal to the tower's.
    pub fn bit_equal(&self) -> bool {
        self.outputs > 0 && self.differing_outputs == 0
    }
}

/// Compare the tower's arithmetic against the program's own arithmetic.
///
/// The tower's side is the f32 reference; the program's side is the same
/// computation over the values the program is *given*, stored in the
/// program's data type. The verdict is a count, not a tolerance.
pub fn precision_verdict(
    geometry: &TowerGeometry,
    weights: &TowerWeights,
    input: &[f32],
    data_type: DataType,
) -> PrecisionVerdict {
    let expected = reference(geometry, weights, input);
    let actual = program_arithmetic(geometry, weights, input, data_type);

    let stored_input = stored(input, data_type);
    let exact_inputs = input
        .iter()
        .zip(stored_input.iter())
        .filter(|(left, right)| left.to_bits() == right.to_bits())
        .count();

    let peak = expected
        .iter()
        .fold(0f32, |peak, value| peak.max(value.abs()));
    let floor = (peak * 1e-3).max(f32::MIN_POSITIVE);
    let mut differing = 0usize;
    let mut max_rel = 0f32;
    for (left, right) in expected.iter().zip(actual.iter()) {
        if left.to_bits() != right.to_bits() {
            differing += 1;
        }
        let relative = (left - right).abs() / left.abs().max(floor);
        max_rel = max_rel.max(relative);
    }

    PrecisionVerdict {
        exact_inputs,
        inputs: input.len(),
        differing_outputs: differing,
        outputs: expected.len().min(actual.len()),
        max_rel,
    }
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

/// The tanh-approximate GELU, the block MLP's activation.
///
/// This is the kernel the tower's blocks call, including its clamp: the
/// kernel clamps the tanh argument to `±9` so that the exp-based tanh
/// cannot overflow. Rust's `tanh` has no overflow path, and the two agree to
/// within the float32 unit roundoff at the clamp boundary.
///
/// The arithmetic is done in double precision and rounded once at the end, so
/// that the host reference is not the thing under test: the question this
/// module answers is about storage precision, and a reference that carried
/// its own rounding error would confuse the two.
pub fn gelu_tanh(value: f32) -> f32 {
    const ROOT_2_OVER_PI: f64 = 0.797_884_560_802_865_4;
    let x = value as f64;
    let z = ROOT_2_OVER_PI * (x + 0.044_715 * x * x * x);
    (0.5 * x * (1.0 + z.tanh())) as f32
}

/// The exact GELU, the merger's activation.
///
/// `0.5 x (1 + erf(x / sqrt(2)))`. The tower's kernel uses a hand-rolled
/// `erf` with about `1.5e-7` of approximation error; this is the true
/// function, and the difference is far below the storage error the
/// comparison is about.
pub fn gelu_exact(value: f32) -> f32 {
    (0.5 * value as f64 * (1.0 + erf(value as f64 * std::f64::consts::FRAC_1_SQRT_2))) as f32
}

/// The error function.
///
/// The tower's kernel carries its own approximation; this is the accurate
/// one, so that the host reference is not the thing under test. The
/// approximation is Abramowitz and Stegun 7.1.26, whose error is below
/// `1.5e-7`.
fn erf(value: f64) -> f64 {
    let sign = if value < 0.0 { -1.0 } else { 1.0 };
    let x = value.abs();
    let t = 1.0 / (1.0 + 0.327_591_1 * x);
    let y = 1.0
        - (((((1.061_405_429 * t - 1.453_152_027) * t) + 1.421_413_741) * t - 0.284_496_736) * t
            + 0.254_829_592)
            * t
            * (-x * x).exp();
    sign * y
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mil::Storage;

    /// The tower's own widths, so the inventory cannot drift.
    #[test]
    fn the_inventory_uses_the_towers_own_widths() {
        assert_eq!(
            TowerStage::PatchEmbed.input_width(),
            tower::VISION_PATCH_INPUT_COLUMNS
        );
        assert_eq!(TowerStage::PatchEmbed.output_width(), tower::VISION_HIDDEN);
        assert_eq!(TowerStage::Qkv.output_width(), tower::VISION_FUSED_QKV_OUT);
        assert_eq!(
            TowerStage::BlockMlp.intermediate_width(),
            Some(tower::VISION_MLP)
        );
        assert_eq!(TowerStage::BlockMlp.output_width(), tower::VISION_HIDDEN);
        assert_eq!(
            TowerStage::Merger.input_width(),
            tower::VISION_MERGER_FC_WIDTH
        );
        assert_eq!(TowerStage::Merger.output_width(), tower::VISION_OUT_HIDDEN);
    }

    /// The tower's one convolution-shaped stage, and the shape of the conv
    /// tensor the checkpoint stores it as.
    #[test]
    fn the_patch_embedding_is_the_towers_only_convolution() {
        // 3 channels, a temporal patch of two frames, and a sixteen by
        // sixteen spatial kernel: 3 * 2 * 16 * 16 = 1536 columns.
        assert_eq!(
            tower::VISION_PATCH_INPUT_COLUMNS,
            3 * tower::VISION_TEMPORAL_PATCH * tower::VISION_PATCH_SIZE * tower::VISION_PATCH_SIZE
        );
        assert_eq!(tower::VISION_PATCH_SIZE, 16);
        assert_eq!(tower::VISION_TEMPORAL_PATCH, 2);
    }

    #[test]
    fn the_merger_reads_a_quarter_of_the_patch_rows() {
        let geometry = TowerGeometry::new(TowerStage::Merger, 1024);
        assert_eq!(geometry.rows(), 256);
        assert_eq!(
            geometry.input_shape(),
            vec![256, tower::VISION_MERGER_FC_WIDTH as u64]
        );
        assert_eq!(
            geometry.output_shape(),
            vec![256, tower::VISION_OUT_HIDDEN as u64]
        );
    }

    #[test]
    fn the_block_mlp_reads_the_patch_rows_it_writes() {
        let geometry = TowerGeometry::new(TowerStage::BlockMlp, 64);
        assert_eq!(geometry.rows(), 64);
        assert_eq!(
            geometry.input_shape(),
            vec![64, tower::VISION_HIDDEN as u64]
        );
        assert_eq!(
            geometry.output_shape(),
            vec![64, tower::VISION_HIDDEN as u64]
        );
    }

    /// A gate the verdict has to reject: a program that stores its tensors
    /// in binary16 does **not** reproduce the tower's f32 arithmetic.
    ///
    /// The fixture is the tower's own stage shape at a bucket small enough to
    /// compute on the host, with weights that are not zero. A zero weight
    /// would make the difference vanish and prove nothing.
    #[test]
    fn a_binary16_program_is_not_bit_equal_to_the_towers_arithmetic() {
        let geometry = TowerGeometry::new(TowerStage::PatchEmbed, 8);
        let weights = TowerWeights::synthetic(&geometry, 7);
        let input = synthetic_input(&geometry, 11);
        let verdict = precision_verdict(&geometry, &weights, &input, DataType::Float16);
        assert!(
            !verdict.bit_equal(),
            "the program's output must not be bit-equal to the tower's"
        );
        assert!(
            verdict.exact_inputs < verdict.inputs,
            "the program must round at least one input, or the comparison says nothing"
        );
        assert!(
            verdict.differing_outputs > 0,
            "the rounding must survive the projection"
        );
    }

    /// The other side of the gate: at thirty-two bits the program's input is
    /// exact, and the only difference left is the arithmetic.
    #[test]
    fn f32_program_keeps_input_exact() {
        let geometry = TowerGeometry::new(TowerStage::PatchEmbed, 8);
        let weights = TowerWeights::synthetic(&geometry, 7);
        let input = synthetic_input(&geometry, 11);
        let verdict = precision_verdict(&geometry, &weights, &input, DataType::Float32);
        assert_eq!(verdict.exact_inputs, verdict.inputs);
    }

    /// The reference agrees with itself, and the program's arithmetic agrees
    /// with the reference at thirty-two bits, because the storage is exact.
    #[test]
    fn reference_and_program_agree_at_f32() {
        let geometry = TowerGeometry::new(TowerStage::BlockMlp, 4);
        let weights = TowerWeights::synthetic(&geometry, 3);
        let input = synthetic_input(&geometry, 5);
        let expected = reference(&geometry, &weights, &input);
        let actual = program_arithmetic(&geometry, &weights, &input, DataType::Float32);
        assert_eq!(expected, actual);
    }

    #[test]
    fn the_two_activations_are_not_the_same_function() {
        // The tower's two GELU kernels differ by about 1e-3 in the tails.
        let value = 3.0f32;
        assert!((gelu_tanh(value) - gelu_exact(value)).abs() > 1e-4);
        // And they agree near the origin.
        assert!((gelu_tanh(0.1) - gelu_exact(0.1)).abs() < 1e-3);
    }

    #[test]
    fn the_package_carries_the_stage_it_was_built_for() {
        let geometry = TowerGeometry::new(TowerStage::BlockMlp, 8);
        let weights = TowerWeights::synthetic(&geometry, 13);
        let package = build_package(&geometry, &weights, DataType::Float16)
            .expect("the package could be built");
        let program = package.program().expect("the package carries a program");
        assert_eq!(program.input.dims, geometry.input_shape());
        assert_eq!(program.output.dims, geometry.output_shape());
        let metadata = &program.metadata;
        assert!(metadata
            .iter()
            .any(|(key, value)| key == "genie.tower.stage" && value == "block_mlp"));
        // The GELU binds the tower's own approximation as a const string.
        let activation = program
            .operations
            .iter()
            .find(|operation| operation.op == "gelu")
            .expect("the block MLP's program carries an activation");
        assert!(activation
            .inputs
            .iter()
            .any(|(role, name)| role == "mode" && name == "mode_const"));
        let mode = program
            .operations
            .iter()
            .find(|operation| {
                operation.op == "const"
                    && operation
                        .outputs
                        .first()
                        .is_some_and(|(name, _)| name == "mode_const")
            })
            .expect("the program carries the mode constant");
        assert!(mode.attributes.iter().any(|(key, attribute)| {
            key == "val"
                && match attribute {
                    Attribute::Value(value) => matches!(&value.storage, Storage::Strings(values) if values == &["TANH_APPROXIMATION".to_string()]),
                    _ => false,
                }
        }));
    }

    #[test]
    fn a_stage_without_an_activation_carries_no_gelu() {
        let geometry = TowerGeometry::new(TowerStage::Qkv, 8);
        let weights = TowerWeights::synthetic(&geometry, 13);
        let package = build_package(&geometry, &weights, DataType::Float16)
            .expect("the package could be built");
        let program = package.program().expect("the package carries a program");
        assert!(program
            .operations
            .iter()
            .all(|operation| operation.op != "gelu"));
    }

    #[test]
    fn the_merger_supports_4096_width_while_preserving_5120_default() {
        let geometry = TowerGeometry::new(TowerStage::Merger, 1024).with_merger_out_hidden(4096);
        assert_eq!(geometry.rows(), 256);
        assert_eq!(geometry.output_width(), 4096);
        assert_eq!(geometry.output_shape(), vec![256, 4096]);
        assert_eq!(TowerStage::Merger.output_width_for(4096), 4096);
        assert_eq!(TowerStage::Merger.output_width(), tower::VISION_OUT_HIDDEN);

        let small = TowerGeometry::new(TowerStage::Merger, 4).with_merger_out_hidden(4096);
        let weights = TowerWeights::synthetic(&small, 19);
        assert_eq!(
            weights.second.as_ref().expect("second weight").len(),
            4096 * tower::VISION_MERGER_FC_WIDTH
        );
        assert_eq!(
            weights.second_bias.as_ref().expect("second bias").len(),
            4096
        );
        let package =
            build_package(&small, &weights, DataType::Float16).expect("4096 merger package builds");
        let program = package.program().expect("program present");
        assert_eq!(program.output.dims, vec![1, 4096]);
        assert!(program
            .metadata
            .iter()
            .any(|(k, v)| k == "genie.tower.output_width" && v == "4096"));

        let input = synthetic_input(&small, 23);
        let ref_out = reference(&small, &weights, &input);
        let fp16_out = program_arithmetic(&small, &weights, &input, DataType::Float16);
        assert_eq!(ref_out.len(), 4096);
        assert_eq!(fp16_out.len(), 4096);
        assert!(ref_out.iter().all(|v| v.is_finite()));
        assert!(ref_out.iter().any(|&v| v != 0.0));
        let max_abs_err = ref_out
            .iter()
            .zip(fp16_out.iter())
            .fold(0.0f32, |acc, (&a, &b)| acc.max((a - b).abs()));
        assert!(
            max_abs_err < 1e-2,
            "4096-width merger FP16 program_arithmetic diverged from f32 reference: max_abs={max_abs_err}"
        );
    }
}
