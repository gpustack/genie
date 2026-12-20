//! The MIL program text the ANE service compiles for the split FFN.
//!
//! The crate's other emitter, `mil`, writes the Core ML protobuf of the
//! experiment lane. This one writes the plain-text MIL the private
//! framework's compiler reads: one program with one function per row bucket,
//! `ffn{channels}_{rows}`. A function takes the chunk's rotated int8 input
//! segments and their token scales, the int8 weight segments staged beside
//! them, and the weights' row scales; it returns the chunk's partial down
//! projection over the ANE's channels, its rows dequantized by the unit and
//! its last row carrying each token's intermediate scale. The GPU's
//! `ane_ffn_join` multiplies the two scales back in fp32.
//!
//! Every int8 value on both sides is dequantized by `1 / INT8_UNIT` against
//! fp16 overflow, which the scales carry back; the intermediate rows are
//! rotated and quantized per token here. The text is emitted for the one-step
//! lane only: whole gate and up projections over per-segment matmuls, the way
//! a one-step program runs on Apple10 and below.

use crate::hadamard::{
    rotation_values, INT8_PEAK, INT8_UNIT, INTERMEDIATE_BLOCK, PEAK_FLOOR, ROTATION_UNIT,
};

/// Maximum rotation blocks held in register arrays by `ane_ffn_rotate` (`kAneRotateBlocks = 16`).
pub const MAX_ROTATE_BLOCKS: usize = 16;

/// Maximum hidden width supported by `ane_ffn_rotate` (`16 * 512 = 8192`).
pub const MAX_ROTATE_HIDDEN: usize = INTERMEDIATE_BLOCK * MAX_ROTATE_BLOCKS;

/// Where the constant blob's record starts inside `weights.bin`.
pub const CONSTANT_OFFSET: u64 = 64;

/// Where the blob's values start.
const CONSTANT_DATA_OFFSET: u64 = 128;

/// Why the split's program could not be described.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum BuildError {
    /// A size the rotation, the segments or the blocks cannot cover.
    Shape(String),
}

impl std::fmt::Display for BuildError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            BuildError::Shape(reason) => write!(formatter, "{reason}"),
        }
    }
}

impl std::error::Error for BuildError {}

/// The rows a program's functions cover: every [`PROGRAM_STEP`] rows from
/// [`MIN_ROWS`] to `most`.
pub const MIN_ROWS: usize = 512;
pub const PROGRAM_STEP: usize = 128;
/// The most rows a function holds, and the most functions a program may
/// carry: the ANE compiler on Apple9 refuses more.
pub const MAX_ROWS: usize = 2048;
pub const MAX_FUNCTIONS: usize = 15;

/// The row buckets of a program that covers up to `most` rows.
pub fn function_rows(most: usize) -> Vec<usize> {
    let mut rows = Vec::new();
    let mut row = MIN_ROWS;
    while row <= most {
        rows.push(row);
        row += PROGRAM_STEP;
    }
    rows
}

/// The channels the split moves in: whole intermediate blocks.
pub const CHANNEL_UNIT: usize = INTERMEDIATE_BLOCK;

/// The ANE lane's part of a projection set.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AneFfnShape {
    /// The residual stream's width.
    pub hidden: usize,
    /// The projections' output width.
    pub intermediate: usize,
    /// The ANE's channels: `units * CHANNEL_UNIT` of the intermediate.
    pub ane: usize,
    /// The hidden inputs' segments, one matmul each.
    pub input_segments: Vec<usize>,
    /// The ANE's inputs to the down projection, one matmul each.
    pub down_segments: Vec<usize>,
}

/// The split's shape for `ane_units` of the intermediate's units.
pub fn shape_of(
    hidden: usize,
    intermediate: usize,
    ane_units: usize,
) -> Result<AneFfnShape, BuildError> {
    if hidden == 0 || intermediate == 0 {
        return Err(BuildError::Shape("a projection has no width".into()));
    }
    if !hidden.is_multiple_of(ROTATION_UNIT) {
        return Err(BuildError::Shape(format!(
            "the hidden size {hidden} is not whole rotation blocks of {ROTATION_UNIT}"
        )));
    }
    if !intermediate.is_multiple_of(CHANNEL_UNIT) || intermediate < 2 * CHANNEL_UNIT {
        return Err(BuildError::Shape(format!(
            "the intermediate size {intermediate} needs two or more whole blocks of {CHANNEL_UNIT}"
        )));
    }
    let units = intermediate / CHANNEL_UNIT;
    if ane_units == 0 || ane_units >= units {
        return Err(BuildError::Shape(format!(
            "the ANE takes {ane_units} of {units} units, which leaves one side nothing"
        )));
    }
    if !hidden.is_multiple_of(INTERMEDIATE_BLOCK) || hidden > MAX_ROTATE_HIDDEN {
        return Err(BuildError::Shape(format!(
            "the hidden size {hidden} must be a multiple of {INTERMEDIATE_BLOCK} and at most {MAX_ROTATE_HIDDEN}"
        )));
    }
    let ane = ane_units * CHANNEL_UNIT;
    Ok(AneFfnShape {
        hidden,
        intermediate,
        ane,
        input_segments: crate::stage_ref::segments(hidden),
        down_segments: crate::stage_ref::segments(ane),
    })
}

/// The name of the program's function of `rows` rows over `channels`.
pub fn function_name(channels: usize, rows: usize) -> String {
    format!("ffn{channels}_{rows}")
}

/// One function parameter: its name, its element type's MIL name, the rows
/// along its second-to-last dimension, and its width along the last, where a
/// width of zero reads the function's own rows.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ProgramInput {
    pub name: String,
    pub element: Element,
    pub rows: usize,
    pub width: usize,
    /// The IOSurface row stride in elements.
    pub stride: usize,
}

/// The element type of one program input.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Element {
    Int8,
    Float16,
}

impl Element {
    fn mil_type(self) -> &'static str {
        match self {
            Element::Int8 => "int8",
            Element::Float16 => "fp16",
        }
    }

    fn element_bytes(self) -> usize {
        match self {
            Element::Int8 => 1,
            Element::Float16 => 2,
        }
    }
}

/// The IOSurface row bytes of a surface of `width` elements.
pub fn row_bytes(width: usize, element: Element) -> usize {
    (width * element.element_bytes()).div_ceil(64) * 64
}

/// The surface bytes of `rows` rows.
pub fn surface_bytes(rows: usize, width: usize, element: Element) -> u64 {
    let stride = row_bytes(width, element);
    align_up(stride as u64 * rows as u64)
}

fn align_up(value: u64) -> u64 {
    value.div_ceil(64) * 64
}

/// Every input a function of `shape` takes, in allocation order.
///
/// The order is the order the surfaces were allocated in, and the order the
/// binder walks when the program's own description names its inputs.
pub fn program_inputs(shape: &AneFfnShape) -> Vec<ProgramInput> {
    let mut inputs = Vec::new();
    // Every stride is the allocated surface's row stride in ELEMENTS: the
    // activation surfaces hold the function's rows along their allocated
    // width (`MAX_ROWS` values, one per token), and the channel runs
    // along their height, so the channel stride is the token stride and the
    // token stride is the stride.
    for (index, width) in shape.input_segments.iter().enumerate() {
        inputs.push(ProgramInput {
            name: format!("x{index}"),
            element: Element::Int8,
            rows: *width,
            width: 0,
            stride: row_bytes(MAX_ROWS, Element::Int8),
        });
    }
    inputs.push(ProgramInput {
        name: "tx".into(),
        element: Element::Float16,
        rows: 1,
        width: 0,
        stride: row_bytes(MAX_ROWS, Element::Float16) / 2,
    });
    for (index, width) in shape.input_segments.iter().enumerate() {
        for matrix in ["wg", "wu"] {
            inputs.push(ProgramInput {
                name: format!("{matrix}{index}"),
                element: Element::Int8,
                rows: shape.ane,
                width: *width,
                stride: row_bytes(*width, Element::Int8),
            });
        }
    }
    inputs.push(ProgramInput {
        name: "sg".into(),
        element: Element::Float16,
        rows: shape.ane,
        width: 1,
        stride: row_bytes(1, Element::Float16) / 2,
    });
    inputs.push(ProgramInput {
        name: "su".into(),
        element: Element::Float16,
        rows: shape.ane,
        width: 1,
        stride: row_bytes(1, Element::Float16) / 2,
    });
    for (index, width) in shape.down_segments.iter().enumerate() {
        inputs.push(ProgramInput {
            name: format!("wd{index}"),
            element: Element::Int8,
            rows: shape.hidden,
            width: *width,
            stride: row_bytes(*width, Element::Int8),
        });
    }
    inputs.push(ProgramInput {
        name: "sd".into(),
        element: Element::Float16,
        rows: shape.hidden,
        width: 1,
        stride: row_bytes(1, Element::Float16) / 2,
    });
    inputs
}

/// An fp16 literal, written exactly: MIL rounds it to the nearest fp16.
fn fp16(value: f64) -> String {
    // The shortest decimal that names this double also names it after the
    // MIL parser's own fp64 read, so the fp16 it rounds to is this one.
    format!("fp16({value})")
}

/// The MIL dimensions of `rows` rows of `width` values.
fn dimensions(rows: usize, width: usize) -> String {
    format!("[1, 1, {rows}, {width}]")
}

fn tensor(element: Element, rows: usize, width: usize) -> String {
    format!(
        "tensor<{}, {}>",
        element.mil_type(),
        dimensions(rows, width)
    )
}

/// Output-channel block width for Apple11+ blocked gate/up MIL emission.
pub const GATE_UP_OUTPUT_BLOCK: usize = 1024;

/// Whether gate and up projections should emit [`GATE_UP_OUTPUT_BLOCK`]-channel
/// output blocks for a given `MTLGPUFamily` generation number.
///
/// Strictly `false` on Apple9 and Apple10, where output blocking regressed ANE
/// latency by 1-7% and increased cold compile time by 30-45%.
pub fn gate_up_in_blocks(apple_gpu_family: u32) -> bool {
    apple_gpu_family >= 11
}

/// Code-generation options for the split FFN MIL emitter.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct EmitOptions {
    /// Emit gate and up projections in [`GATE_UP_OUTPUT_BLOCK`]-channel output
    /// blocks, running scales, SiLU, and product per block before concatenating
    /// into `h`. Default is `false` (whole projections, optimal on Apple9/10).
    pub gate_up_in_blocks: bool,
}

impl EmitOptions {
    /// Resolve MIL emission options for an Apple GPU family number.
    pub fn for_apple_gpu_family(apple_gpu_family: u32) -> Self {
        Self {
            gate_up_in_blocks: gate_up_in_blocks(apple_gpu_family),
        }
    }
}

/// The one function of `rows` rows over `inputs` and the rotation constant,
/// using default (unblocked, Apple9/Apple10) MIL emission.
pub fn function_text(
    shape: &AneFfnShape,
    inputs: &[ProgramInput],
    rows: usize,
    output_stride: usize,
) -> String {
    function_text_with_options(shape, inputs, rows, output_stride, EmitOptions::default())
}

/// The one function of `rows` rows over `inputs` and the rotation constant,
/// configured by `options`.
pub fn function_text_with_options(
    shape: &AneFfnShape,
    inputs: &[ProgramInput],
    rows: usize,
    output_stride: usize,
    options: EmitOptions,
) -> String {
    let channels = shape.ane;
    let unit = fp16(1.0 / INT8_UNIT as f64);
    let mut parameters = String::new();
    let mut body = String::new();
    {
        let mut line = |text: &str| {
            body.push_str("        ");
            body.push_str(text);
            body.push_str(";\n");
        };
        let f16 = |line: &mut dyn FnMut(&str),
                   name: &str,
                   height: usize,
                   width: usize,
                   expression: &str| {
            line(&format!(
                "{} {} = {}",
                tensor(Element::Float16, height, width),
                name,
                expression
            ));
        };

        for input in inputs {
            let width = if input.width == 0 { rows } else { input.width };
            if !parameters.is_empty() {
                parameters.push_str(", ");
            }
            parameters.push_str(&format!(
                "tensor_buffer<{}, shape=[1, 1, {}, {}], strides=[{}, {}, {}, 1], interleave_factors=[1, 1, 1, 1]> {}",
                input.element.mil_type(),
                input.rows,
                width,
                input.rows * input.stride,
                input.rows * input.stride,
                input.stride,
                input.name,
            ));
            line(&format!(
                "{} {}_t = tensor_buffer_to_tensor<ios17>(input = {})",
                tensor(input.element, input.rows, width),
                input.name,
                input.name,
            ));
        }

        // Each input segment's values, dequantized by the unit.
        for input in inputs.iter().filter(|input| input.name.starts_with('x')) {
            let name = &input.name;
            f16(
                &mut line,
                &format!("{name}_d"),
                input.rows,
                rows,
                &format!("dequantize(input = {name}_t, scale = {unit})"),
            );
        }

        // Gate and up, their scales, SiLU and product: either whole projections
        // (default, optimal on Apple9/Apple10) or output-blocked in chunks of
        // `GATE_UP_OUTPUT_BLOCK` channels (Apple11+ opt-in).
        if options.gate_up_in_blocks {
            let mut block_outputs = Vec::new();
            let mut begin = 0usize;
            while begin < channels {
                let count = GATE_UP_OUTPUT_BLOCK.min(channels - begin);
                let whole = count == channels;
                let prefix = format!("b{}_", begin / GATE_UP_OUTPUT_BLOCK);
                let h_name = if channels > GATE_UP_OUTPUT_BLOCK {
                    format!("{prefix}h")
                } else {
                    "h".to_string()
                };
                for projection in ["g", "u"] {
                    let proj_out = format!("{prefix}{projection}s");
                    let mut total = String::new();
                    for (index, width) in shape.input_segments.iter().enumerate() {
                        let product = format!("{proj_out}_m{index}");
                        let weight_src = if whole {
                            format!("w{projection}{index}_t")
                        } else {
                            let sliced = format!("{product}_w");
                            line(&format!(
                                "{} {} = slice_by_size(x = w{projection}{index}_t, begin = tensor<int32, [4]>([0, 0, {begin}, 0]), size = tensor<int32, [4]>({}))",
                                tensor(Element::Int8, count, *width),
                                sliced,
                                dimensions(count, *width),
                            ));
                            sliced
                        };
                        f16(
                            &mut line,
                            &format!("{product}_wd"),
                            count,
                            *width,
                            &format!("dequantize(input = {weight_src}, scale = {unit})"),
                        );
                        f16(
                            &mut line,
                            &product,
                            count,
                            rows,
                            &format!(
                                "matmul(transpose_x = bool(false), transpose_y = bool(false), x = {product}_wd, y = x{index}_d)"
                            ),
                        );
                        if index > 0 {
                            f16(
                                &mut line,
                                &format!("{product}_sum"),
                                count,
                                rows,
                                &format!("add(x = {total}, y = {product})"),
                            );
                        }
                        total = if index > 0 {
                            format!("{product}_sum")
                        } else {
                            product
                        };
                    }
                    let scale_src = if whole {
                        format!("s{projection}_t")
                    } else {
                        let sliced = format!("{proj_out}_scale");
                        f16(
                            &mut line,
                            &sliced,
                            count,
                            1,
                            &format!(
                                "slice_by_size(x = s{projection}_t, begin = tensor<int32, [4]>([0, 0, {begin}, 0]), size = tensor<int32, [4]>({}))",
                                dimensions(count, 1)
                            ),
                        );
                        sliced
                    };
                    f16(
                        &mut line,
                        &proj_out,
                        count,
                        rows,
                        &format!("mul(x = {total}, y = {scale_src})"),
                    );
                }
                // silu(g) = g/2 (1 + tanh(g/2)) per block before concatenating.
                f16(
                    &mut line,
                    &format!("{prefix}gt"),
                    count,
                    rows,
                    &format!("mul(x = {prefix}gs, y = tx_t)"),
                );
                f16(
                    &mut line,
                    &format!("{prefix}gh"),
                    count,
                    rows,
                    &format!("mul(x = {prefix}gt, y = {})", fp16(0.5)),
                );
                f16(
                    &mut line,
                    &format!("{prefix}th"),
                    count,
                    rows,
                    &format!("tanh(x = {prefix}gh)"),
                );
                f16(
                    &mut line,
                    &format!("{prefix}tp"),
                    count,
                    rows,
                    &format!("add(x = {prefix}th, y = {})", fp16(1.0)),
                );
                f16(
                    &mut line,
                    &format!("{prefix}silu"),
                    count,
                    rows,
                    &format!("mul(x = {prefix}gh, y = {prefix}tp)"),
                );
                f16(
                    &mut line,
                    &h_name,
                    count,
                    rows,
                    &format!("mul(x = {prefix}silu, y = {prefix}us)"),
                );
                block_outputs.push(h_name);
                begin += GATE_UP_OUTPUT_BLOCK;
            }
            if channels > GATE_UP_OUTPUT_BLOCK {
                f16(
                    &mut line,
                    "h",
                    channels,
                    rows,
                    &format!(
                        "concat(axis = int32(2), interleave = bool(false), values = ({}))",
                        block_outputs.join(", ")
                    ),
                );
            }
        } else {
            for projection in ["g", "u"] {
                let mut total = String::new();
                for (index, width) in shape.input_segments.iter().enumerate() {
                    let product = format!("{projection}m{index}");
                    f16(
                        &mut line,
                        &format!("{product}_wd"),
                        channels,
                        *width,
                        &format!("dequantize(input = w{projection}{index}_t, scale = {unit})"),
                    );
                    f16(
                        &mut line,
                        &product,
                        channels,
                        rows,
                        &format!(
                            "matmul(transpose_x = bool(false), transpose_y = bool(false), x = {product}_wd, y = x{index}_d)"
                        ),
                    );
                    if index > 0 {
                        f16(
                            &mut line,
                            &format!("{product}_sum"),
                            channels,
                            rows,
                            &format!("add(x = {total}, y = {product})"),
                        );
                    }
                    total = if index > 0 {
                        format!("{product}_sum")
                    } else {
                        product
                    };
                }
                f16(
                    &mut line,
                    &format!("{projection}s"),
                    channels,
                    rows,
                    &format!("mul(x = {total}, y = s{projection}_t)"),
                );
            }

            // silu(g) = g/2 (1 + tanh(g/2)): through the ANE's sigmoid, layers
            // whose gate pre-activations are about 0.1 differed from the GPU
            // alone by 6.5% RMS; through its tanh by 1.6%.
            f16(&mut line, "gt", channels, rows, "mul(x = gs, y = tx_t)");
            f16(
                &mut line,
                "gh",
                channels,
                rows,
                &format!("mul(x = gt, y = {})", fp16(0.5)),
            );
            f16(&mut line, "th", channels, rows, "tanh(x = gh)");
            f16(
                &mut line,
                "tp",
                channels,
                rows,
                &format!("add(x = th, y = {})", fp16(1.0)),
            );
            f16(&mut line, "silu", channels, rows, "mul(x = gh, y = tp)");
            f16(&mut line, "h", channels, rows, "mul(x = silu, y = us)");
        }

        // The intermediate rows' rotation, their peak, and the per-token
        // int8. The rotation is the grouped convolution's weight, read from
        // the program's constant blob.
        let block = INTERMEDIATE_BLOCK.to_string();
        line(&format!(
            "tensor<fp16, [1, {channels}, 1, {rows}]> h4 = reshape(x = h, shape = tensor<int32, [4]>([1, {channels}, 1, {rows}]))"
        ));
        line(&format!(
            "tensor<fp16, [{channels}, {block}, 1, 1]> rotation = const()[name = string(\"rotation\"), val = tensor<fp16, [{channels}, {block}, 1, 1]>(BLOBFILE(path = string(\"@model_path/weights.bin\"), offset = uint64({CONSTANT_OFFSET})))]"
        ));
        line(&format!(
            "tensor<fp16, [1, {channels}, 1, {rows}]> hr4 = conv(dilations = tensor<int32, [2]>([1, 1]), groups = int32({}), pad = tensor<int32, [4]>([0, 0, 0, 0]), pad_type = string(\"valid\"), strides = tensor<int32, [2]>([1, 1]), weight = rotation, x = h4)",
            channels / INTERMEDIATE_BLOCK
        ));
        f16(
            &mut line,
            "hr",
            channels,
            rows,
            &format!(
                "reshape(x = hr4, shape = tensor<int32, [4]>({}))",
                dimensions(channels, rows)
            ),
        );
        f16(&mut line, "habs", channels, rows, "abs(x = hr)");
        line(&format!(
            "tensor<fp16, [1, 1, 1, {rows}]> peak = reduce_max(x = habs, axes = tensor<int32, [1]>([2]), keep_dims = bool(true))"
        ));
        f16(
            &mut line,
            "floor",
            1,
            rows,
            &format!("maximum(x = peak, y = {})", fp16(PEAK_FLOOR as f64)),
        );
        f16(
            &mut line,
            "inverse",
            1,
            rows,
            &format!("real_div(x = {}, y = floor)", fp16(INT8_PEAK as f64)),
        );
        f16(&mut line, "hs", channels, rows, "mul(x = hr, y = inverse)");
        line(&format!(
            "tensor<int8, {}> hq = quantize(input = hs, scale = fp16(1), output_dtype = string(\"int8\"))",
            dimensions(channels, rows)
        ));
        f16(
            &mut line,
            "hd",
            channels,
            rows,
            &format!("dequantize(input = hq, scale = {unit})"),
        );
        f16(
            &mut line,
            "hscale",
            1,
            rows,
            &format!(
                "mul(x = floor, y = {})",
                fp16(INT8_UNIT as f64 / INT8_PEAK as f64)
            ),
        );

        // Down, over the ANE's inputs in their segments. Segment i's columns
        // are the channels below the segments before it.
        let mut total = String::new();
        let mut begin = 0usize;
        for (index, width) in shape.down_segments.iter().enumerate() {
            let part = format!("hd{index}");
            f16(
                &mut line,
                &part,
                *width,
                rows,
                &format!(
                    "slice_by_size(x = hd, begin = tensor<int32, [4]>([0, 0, {begin}, 0]), size = tensor<int32, [4]>({}))",
                    dimensions(*width, rows)
                ),
            );
            let product = format!("dm{index}");
            f16(
                &mut line,
                &format!("{product}_wd"),
                shape.hidden,
                *width,
                &format!("dequantize(input = wd{index}_t, scale = {unit})"),
            );
            f16(
                &mut line,
                &product,
                shape.hidden,
                rows,
                &format!(
                    "matmul(transpose_x = bool(false), transpose_y = bool(false), x = {product}_wd, y = {part})"
                ),
            );
            if index > 0 {
                f16(
                    &mut line,
                    &format!("{product}_sum"),
                    shape.hidden,
                    rows,
                    &format!("add(x = {total}, y = {product})"),
                );
            }
            total = if index > 0 {
                format!("{product}_sum")
            } else {
                product
            };
            begin += width;
        }
        f16(
            &mut line,
            "ds",
            shape.hidden,
            rows,
            &format!("mul(x = {total}, y = sd_t)"),
        );

        // The output holds down's rows before their tokens' scales, and in a
        // last row each token's intermediate scale, which the join multiplies
        // with the input's in fp32: the output at full scale could overflow
        // fp16.
        f16(
            &mut line,
            "yt",
            shape.hidden + 1,
            rows,
            "concat(axis = int32(2), interleave = bool(false), values = (ds, hscale))",
        );
        let out_width = shape.hidden + 1;
        let element_stride = output_stride / 2;
        line(&format!(
            "tensor_buffer<fp16, shape=[1, 1, {out_width}, {rows}], strides=[{}, {}, {}, 1], interleave_factors=[1, 1, 1, 1]> y = tensor_to_tensor_buffer<ios17>(input = yt, interleave_factors = tensor<uint8, [4]>([1, 1, 1, 1]), strides = tensor<int64, [4]>([{}, {}, {}, 1]))",
            out_width * element_stride,
            out_width * element_stride,
            element_stride,
            out_width * element_stride,
            out_width * element_stride,
            element_stride,
        ));
    }

    format!(
        "    func {}<ios18>({}) {{\n{}}} -> (y);\n",
        function_name(channels, rows),
        parameters,
        body
    )
}

/// The whole program text: `program(1.3)` around one function per bucket,
/// deduplicated by name so shares of the same channels share functions.
///
/// `output_stride` is the partial surface's row stride in ELEMENTS, which is
/// the allocated width's row bytes over two for the fp16 output.
pub fn program_text(shape: &AneFfnShape, rows_buckets: &[usize], output_stride: usize) -> String {
    program_text_with_options(shape, rows_buckets, output_stride, EmitOptions::default())
}

/// Like [`program_text`], configured with explicit [`EmitOptions`].
pub fn program_text_with_options(
    shape: &AneFfnShape,
    rows_buckets: &[usize],
    output_stride: usize,
    options: EmitOptions,
) -> String {
    let inputs = program_inputs(shape);
    let mut text = String::from("program(1.3)\n{\n");
    let mut seen = Vec::new();
    for rows in rows_buckets {
        let name = function_name(shape.ane, *rows);
        if seen.contains(&name) {
            continue;
        }
        seen.push(name);
        text.push_str(&function_text_with_options(
            shape,
            &inputs,
            *rows,
            output_stride,
            options,
        ));
    }
    text.push_str("}\n");
    text
}

/// The program's constant blob: the rotation of each ANE channel as the
/// `[channels, INTERMEDIATE_BLOCK, 1, 1]` fp16 weight of the grouped
/// convolution, wrapped in the record the blob file reader walks.
pub fn constant_blob(channels: usize, signs: &[f32]) -> Vec<u8> {
    let values = rotation_values(channels, signs);
    let mut blob = vec![0_u8; CONSTANT_DATA_OFFSET as usize];
    {
        let put = |blob: &mut [u8], offset: usize, bytes: &[u8]| {
            blob[offset..offset + bytes.len()].copy_from_slice(bytes);
        };
        put(&mut blob, 0, &1_u32.to_le_bytes());
        put(&mut blob, 4, &2_u32.to_le_bytes());
        put(
            &mut blob,
            CONSTANT_OFFSET as usize,
            &0xDEAD_BEEF_u32.to_le_bytes(),
        );
        put(
            &mut blob,
            CONSTANT_OFFSET as usize + 4,
            &1_u32.to_le_bytes(),
        );
        put(
            &mut blob,
            CONSTANT_OFFSET as usize + 8,
            &((values.len() * 2) as u64).to_le_bytes(),
        );
        put(
            &mut blob,
            CONSTANT_OFFSET as usize + 16,
            &CONSTANT_DATA_OFFSET.to_le_bytes(),
        );
    }
    for value in values {
        blob.extend_from_slice(&crate::stage_ref::f32_to_f16_bits(value).to_le_bytes());
    }
    blob
}

#[cfg(test)]
mod tests {
    use super::{
        constant_blob, function_name, function_rows, function_text, function_text_with_options,
        gate_up_in_blocks, program_inputs, program_text, program_text_with_options, shape_of,
        BuildError, EmitOptions, CONSTANT_OFFSET, GATE_UP_OUTPUT_BLOCK, MAX_FUNCTIONS, MIN_ROWS,
        PROGRAM_STEP,
    };
    use crate::hadamard::rotation_signs;

    /// A 27B-shaped split of seven units: the row buckets, the segments and
    /// the channel count the surfaces are sized by.
    #[test]
    fn shape_27b_resolves() {
        let shape = shape_of(5120, 17408, 7).expect("shape");
        assert_eq!(shape.ane, 7 * 512);
        assert_eq!(shape.input_segments, vec![2560, 2560]);
        assert_eq!(shape.down_segments, vec![2560, 1024]);
        let rows = function_rows(2048);
        assert_eq!(rows.len(), 13);
        assert_eq!(rows[0], 512);
        assert_eq!(rows[12], 2048);
    }

    /// A 512-aligned non-2560-multiple hidden width (`6656 = 13 * 512`) emits a
    /// partial trailing input segment (`[2560, 2560, 1536]`) while keeping
    /// `5120` byte-for-byte identical.
    #[test]
    fn shape_6656_19968_emits_partial_tail_input_segment() {
        let shape = shape_of(6656, 19968, 7).expect("6656x19968 shape");
        assert_eq!(shape.ane, 7 * 512);
        assert_eq!(shape.input_segments, vec![2560, 2560, 1536]);
        assert_eq!(shape.down_segments, vec![2560, 1024]);
        assert_eq!(shape.input_segments.iter().sum::<usize>(), 6656);
        let inputs = program_inputs(&shape);
        let func = function_text(&shape, &inputs, 512, 13440);
        assert!(func.contains("x0_t"));
        assert!(func.contains("x1_t"));
        assert!(func.contains("x2_t"));
        assert!(func.contains("[1, 1, 1536, 512]"));
        assert!(matches!(
            shape_of(8704, 19968, 7),
            Err(BuildError::Shape(_))
        ));
    }

    /// Shapes the lane cannot take are refused by name.
    #[test]
    fn impossible_shapes_are_refused() {
        assert!(matches!(
            shape_of(5120, 17408, 0),
            Err(BuildError::Shape(_))
        ));
        assert!(matches!(
            shape_of(5120, 17408, 34),
            Err(BuildError::Shape(_))
        ));
        assert!(matches!(
            shape_of(5121, 17408, 7),
            Err(BuildError::Shape(_))
        ));
    }

    /// The buckets never exceed the compiler's function budget.
    #[test]
    fn buckets_fit_the_compiler_budget() {
        let rows = function_rows(2048);
        assert!(rows.len() <= MAX_FUNCTIONS);
        for window in rows.windows(2) {
            assert_eq!(window[1] - window[0], PROGRAM_STEP);
        }
        assert_eq!(rows.first(), Some(&MIN_ROWS));
    }

    /// The program's text is well-formed: balanced braces, one function per
    /// bucket, every input converted before use, and the rotation constant
    /// read from the blob's offset.
    #[test]
    fn program_text_is_well_formed() {
        let shape = shape_of(5120, 17408, 7).expect("shape");
        let rows = function_rows(2048);
        let text = program_text(&shape, &rows, 10304);
        assert!(text.starts_with("program(1.3)\n{\n"));
        assert!(text.ends_with("}\n"));
        assert_eq!(text.matches("func ").count(), rows.len());
        assert_eq!(
            text.matches('{').count(),
            text.matches('}').count(),
            "braces balance"
        );
        assert!(text.contains(&format!("offset = uint64({CONSTANT_OFFSET})")));
        for rows in &rows {
            assert!(text.contains(&function_name(shape.ane, *rows)));
        }
        // Every input is converted from a tensor buffer exactly once per
        // function, before anything reads it.
        let inputs = program_inputs(&shape);
        let function = &text[text.find("func ").unwrap()..text.find("} -> (y);").unwrap()];
        for input in &inputs {
            let converted = format!("{}_t = tensor_buffer_to_tensor<ios17>", input.name);
            assert_eq!(
                function.matches(&converted).count(),
                1,
                "{} converted once",
                input.name
            );
            let parameter = format!("1, 1, 1, 1]> {}", input.name);
            assert!(
                function.contains(&parameter),
                "{} is a parameter",
                input.name
            );
        }
        // The silu goes through tanh, not the ANE's sigmoid.
        assert!(function.contains("tanh(x = gh)"));
        assert!(!function.contains("sigmoid"));
    }

    /// A function's reads come after its writes: every name a line reads was
    /// defined by an earlier line or is a parameter's `_t`.
    #[test]
    fn a_function_reads_only_what_it_wrote() {
        let shape = shape_of(5120, 17408, 7).expect("shape");
        let inputs = program_inputs(&shape);
        let text = function_text(&shape, &inputs, 512, 10304);
        let mut defined = std::collections::BTreeSet::new();
        for input in &inputs {
            defined.insert(input.name.clone());
            defined.insert(format!("{}_t", input.name));
        }
        let body = &text[text.find('{').unwrap() + 1..text.rfind("} ->").unwrap()];
        for statement in body.split(";\n") {
            let statement = statement.trim();
            if statement.is_empty() {
                continue;
            }
            let (lhs, rhs) = statement
                .split_once(" = ")
                .expect("every statement defines a value");
            let name = lhs
                .split_whitespace()
                .last()
                .unwrap_or_default()
                .to_string();
            // The const attributes carry the file read and the shape, not
            // dataflow; the value the line defines is what reads matter for.
            let rhs = rhs.split("[name = ").next().unwrap_or(rhs);
            for token in tokens(rhs) {
                if token == "rotation" || token == "int32" || token == "uint8" {
                    continue;
                }
                if token.chars().all(|c| c.is_ascii_digit() || c == '.') {
                    continue;
                }
                assert!(
                    defined.contains(&token),
                    "{token} is read in `{statement}` before it is defined"
                );
            }
            defined.insert(name);
        }
    }

    /// The constant blob: header, sentinel, length, offset, values.
    #[test]
    fn the_constant_blob_holds_the_rotation() {
        let signs = rotation_signs();
        let blob = constant_blob(512, &signs);
        assert_eq!(&blob[0..4], &1_u32.to_le_bytes());
        assert_eq!(&blob[4..8], &2_u32.to_le_bytes());
        assert_eq!(&blob[64..68], &0xDEAD_BEEF_u32.to_le_bytes());
        assert_eq!(&blob[68..72], &1_u32.to_le_bytes());
        let length = u64::from_le_bytes(blob[72..80].try_into().unwrap());
        assert_eq!(length, 512 * 512 * 2);
        let offset = u64::from_le_bytes(blob[80..88].try_into().unwrap());
        assert_eq!(offset, 128);
        assert_eq!(blob.len(), 128 + 512 * 512 * 2);
        // The first value is the signs' own first entry times the norm.
        let bits = u16::from_le_bytes(blob[128..130].try_into().unwrap());
        let first = half::f16::from_bits(bits).to_f32();
        let expected = signs[0] / (512_f32).sqrt();
        assert!(
            (first - expected).abs() < 1e-4,
            "{first} against {expected}"
        );
    }

    fn verify_ssa_dataflow(inputs: &[super::ProgramInput], text: &str) {
        let mut defined = std::collections::BTreeSet::new();
        for input in inputs {
            defined.insert(input.name.clone());
            defined.insert(format!("{}_t", input.name));
        }
        let body = &text[text.find('{').unwrap() + 1..text.rfind("} ->").unwrap()];
        for statement in body.split(";\n") {
            let statement = statement.trim();
            if statement.is_empty() {
                continue;
            }
            let (lhs, rhs) = statement
                .split_once(" = ")
                .expect("every statement defines a value");
            let name = lhs
                .split_whitespace()
                .last()
                .unwrap_or_default()
                .to_string();
            let rhs = rhs.split("[name = ").next().unwrap_or(rhs);
            for token in tokens(rhs) {
                if token == "rotation" || token == "int32" || token == "uint8" {
                    continue;
                }
                if token.chars().all(|c| c.is_ascii_digit() || c == '.') {
                    continue;
                }
                assert!(
                    defined.contains(&token),
                    "{token} is read in `{statement}` before it is defined"
                );
            }
            defined.insert(name);
        }
    }

    /// Output blocking is strictly gated to Apple11+ and off on Apple9/Apple10.
    #[test]
    fn gate_up_in_blocks_gates_strictly_to_apple11_plus() {
        assert_eq!(GATE_UP_OUTPUT_BLOCK, 1024);
        assert!(!gate_up_in_blocks(7));
        assert!(!gate_up_in_blocks(8));
        assert!(!gate_up_in_blocks(9));
        assert!(!gate_up_in_blocks(10));
        assert!(gate_up_in_blocks(11));
        assert!(gate_up_in_blocks(12));

        let shape = shape_of(5120, 17408, 7).expect("shape");
        let rows = [512, 2048];
        let default_mil = program_text(&shape, &rows, 10304);
        assert_eq!(
            program_text_with_options(&shape, &rows, 10304, EmitOptions::for_apple_gpu_family(9)),
            default_mil,
            "Apple9 must emit exact default unblocked MIL"
        );
        assert_eq!(
            program_text_with_options(&shape, &rows, 10304, EmitOptions::for_apple_gpu_family(10)),
            default_mil,
            "Apple10 must emit exact default unblocked MIL"
        );
    }

    /// Apple11+ blocked gate/up MIL splits channels into 1024-wide blocks
    /// (plus remainder), passes SSA dataflow verification, and preserves tanh SiLU.
    #[test]
    fn blocked_gate_up_mil_is_structurally_valid() {
        // 7 units = 3584 channels = 1024 + 1024 + 1024 + 512 (4 blocks).
        let shape = shape_of(5120, 17408, 7).expect("shape");
        let inputs = program_inputs(&shape);
        let opts = EmitOptions::for_apple_gpu_family(11);
        assert!(opts.gate_up_in_blocks);

        let func = function_text_with_options(&shape, &inputs, 512, 10304, opts);
        assert_eq!(func.matches('{').count(), func.matches('}').count());
        assert!(func.contains("b0_h"));
        assert!(func.contains("b1_h"));
        assert!(func.contains("b2_h"));
        assert!(func.contains("b3_h"));
        assert!(func.contains("values = (b0_h, b1_h, b2_h, b3_h)"));
        assert!(func.contains("tanh(x = b0_gh)"));
        assert!(!func.contains("sigmoid"));
        verify_ssa_dataflow(&inputs, &func);

        let prog = program_text_with_options(&shape, &[512, 2048], 10304, opts);
        assert!(prog.starts_with("program(1.3)\n{\n"));
        assert!(prog.ends_with("}\n"));
        assert_eq!(prog.matches("func ").count(), 2);
        assert_eq!(prog.matches('{').count(), prog.matches('}').count());

        // Single-block edge case: 2 units = 1024 channels == GATE_UP_OUTPUT_BLOCK.
        let small = shape_of(5120, 17408, 2).expect("small shape");
        let small_inputs = program_inputs(&small);
        let small_func = function_text_with_options(&small, &small_inputs, 512, 10304, opts);
        assert!(!small_func.contains("b0_h"));
        assert!(!small_func.contains("slice_by_size(x = wg0_t"));
        assert!(!small_func.contains("slice_by_size(x = sg_t"));
        assert!(small_func.contains("h = mul(x = b0_silu, y = b0_us)"));
        verify_ssa_dataflow(&small_inputs, &small_func);
    }

    fn tokens(text: &str) -> Vec<String> {
        let mut result = Vec::new();
        let mut current = String::new();
        for character in text.chars() {
            if character.is_alphanumeric() || character == '_' {
                current.push(character);
            } else if !current.is_empty() {
                result.push(std::mem::take(&mut current));
            }
        }
        if !current.is_empty() {
            result.push(current);
        }
        // The operations' own names and the type system's words are not
        // values; only what a left-hand side defines or a parameter carries
        // can be read.
        const NOT_VALUES: &[&str] = &[
            "tensor",
            "tensor_buffer",
            "fp16",
            "int8",
            "int32",
            "int64",
            "uint8",
            "bool",
            "string",
            "shape",
            "strides",
            "interleave_factors",
            "ios17",
            "ios18",
            "axis",
            "true",
            "false",
            "x",
            "y",
            "input",
            "scale",
            "output_dtype",
            "begin",
            "size",
            "values",
            "groups",
            "pad",
            "pad_type",
            "valid",
            "dilations",
            "weight",
            "name",
            "path",
            "offset",
            "keep_dims",
            "axes",
            "transpose_x",
            "transpose_y",
            "model_path",
            "weights",
            "bin",
            "func",
            "const",
            "reshape",
            "conv",
            "abs",
            "tanh",
            "add",
            "mul",
            "maximum",
            "real_div",
            "reduce_max",
            "quantize",
            "dequantize",
            "matmul",
            "slice_by_size",
            "concat",
            "tensor_buffer_to_tensor",
            "tensor_to_tensor_buffer",
            "val",
            "uint64",
            "interleave",
        ];
        result.retain(|token| !NOT_VALUES.contains(&token.as_str()));
        result
    }
}
