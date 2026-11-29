//! The model-shaped workload probe.
//!
//! The program runs a forward that is shaped like the model's own — layers of
//! projections, each followed by the kernels around it — and writes the
//! attribution records the instrument produced. It exists so the whole chain
//! can be exercised without a checkpoint: the records the table builder reads
//! are the records a real run writes, and this run writes them.
//!
//! **The numbers are not the model's numbers.** The weights are synthetic and
//! the layers are few, so the families' shares here are the shares of this
//! workload and not of the model. What the run proves is that the instrument
//! measures a forward the way it measures the model's: one command buffer per
//! family run, a GPU time per family, and a wall time that the rows add up
//! to.
//!
//! With `--records` it names the file the records go to.

use std::path::PathBuf;
use std::process::ExitCode;
use std::sync::Arc;

use metal::attribution::{ForwardKind, Instrument, Setting, Split};
use metal::nn::{self, Buffer, Device, Encoder};

/// The file the payload is written to when `--out` names a directory.
const PAYLOAD_NAME: &str = "model-workload.json";

/// The layers the workload runs unless the caller says otherwise.
const DEFAULT_LAYERS: usize = 4;

/// The rows each layer's projection carries unless the caller says otherwise.
///
/// Sixteen, because that is the prefill's block size.
const DEFAULT_ROWS: usize = 16;

/// The projection's output rows unless the caller says otherwise.
const DEFAULT_OUT_FEATURES: usize = 5120;

/// The projection's input width unless the caller says otherwise.
const DEFAULT_IN_FEATURES: usize = 5120;

/// The blocks the workload runs unless the caller says otherwise.
const DEFAULT_BLOCKS: usize = 1;

fn main() -> ExitCode {
    match run() {
        Ok((rendered, failed)) => {
            println!("{rendered}");
            if failed {
                ExitCode::FAILURE
            } else {
                ExitCode::SUCCESS
            }
        }
        Err(message) => {
            eprintln!("model-workload: {message}");
            ExitCode::FAILURE
        }
    }
}

/// Run the workload and render what it measured.
fn run() -> Result<(String, bool), String> {
    let arguments = Arguments::parse(std::env::args().skip(1))?;
    let device = Device::open(&[nn::Q4_BLOCK_KERNEL, "mul_sigmoid", "add"])
        .map_err(|error| error.to_string())?;

    let (packed, scales, biases) = weight(arguments.out_features, arguments.in_features);
    let packed_buffer = device
        .buffer_from_bytes(&bytes_of_u32(&packed))
        .map_err(|error| error.to_string())?;
    let scale_buffer = device
        .buffer_from_bytes(&bytes_of_u16(&scales))
        .map_err(|error| error.to_string())?;
    let bias_buffer = device
        .buffer_from_bytes(&bytes_of_u16(&biases))
        .map_err(|error| error.to_string())?;
    let x = device
        .buffer_from_bytes(&bytes_of_f32(&values(
            arguments.rows * arguments.in_features,
            23,
        )))
        .map_err(|error| error.to_string())?;
    let projection_out = device
        .buffer(arguments.rows * arguments.out_features * 4)
        .map_err(|error| error.to_string())?;
    let gate = device
        .buffer_from_bytes(&bytes_of_f32(&values(
            arguments.rows * arguments.in_features,
            31,
        )))
        .map_err(|error| error.to_string())?;
    let mut elementwise_a = device
        .buffer(arguments.rows * arguments.in_features * 4)
        .map_err(|error| error.to_string())?;
    let elementwise_b = device
        .buffer(arguments.rows * arguments.in_features * 4)
        .map_err(|error| error.to_string())?;

    let instrument = Arc::new(Instrument::with_path(arguments.records.clone()));
    for _ in 0..arguments.blocks {
        instrument.label(ForwardKind::PrefillBlock, arguments.rows);
        let setting = Setting {
            instrument: instrument.clone(),
            split: arguments.split,
            wait_each: arguments.wait_each,
        };
        metal::attribution::with_setting(setting, || {
            let encoder = device.encode().map_err(|error| error.to_string())?;
            // The layers chain: each layer's projection is the next layer's
            // input, the way the model's layers are. A workload whose layers
            // were independent would let the device run them at once, and the
            // split would then measure something the engine's forward never
            // does.
            let mut input = x.clone();
            let mut carrier = elementwise_b.clone();
            for _ in 0..arguments.layers {
                layer(
                    &encoder,
                    arguments.rows,
                    arguments.out_features,
                    arguments.in_features,
                    &input,
                    &packed_buffer,
                    &scale_buffer,
                    &bias_buffer,
                    &projection_out,
                    &gate,
                    &carrier,
                    &elementwise_a,
                    arguments.mixed,
                )?;
                // The next layer reads what this layer's last kernel wrote,
                // so the layers are a chain the way the model's are.
                std::mem::swap(&mut input, &mut carrier);
                std::mem::swap(&mut carrier, &mut elementwise_a);
            }
            encoder.finish().map_err(|error| error.to_string())
        })?;
    }

    let forwards = instrument.forwards();
    if forwards.is_empty() {
        return Err("the workload measured no forward".to_owned());
    }
    let document = serde_json::json!({ "forwards": forwards });
    let rendered = serde_json::to_string_pretty(&document)
        .map_err(|error| format!("cannot render the records: {error}"))?;
    println!("{rendered}");
    if let Some(directory) = arguments.out {
        std::fs::create_dir_all(&directory)
            .map_err(|error| format!("cannot create {}: {error}", directory.display()))?;
        let path = directory.join(PAYLOAD_NAME);
        std::fs::write(&path, format!("{rendered}\n"))
            .map_err(|error| format!("cannot write {}: {error}", path.display()))?;
    }
    Ok((rendered, false))
}

/// One layer: a projection, a gated-delta kernel, and a residual add.
#[allow(clippy::too_many_arguments)]
fn layer(
    encoder: &Encoder<'_>,
    rows: usize,
    out_features: usize,
    in_features: usize,
    x: &Buffer,
    packed: &Buffer,
    scales: &Buffer,
    biases: &Buffer,
    projection_out: &Buffer,
    gate: &Buffer,
    carrier: &Buffer,
    elementwise_a: &Buffer,
    mixed: bool,
) -> Result<(), String> {
    let shape = nn::BlockMatmulShape::new(rows, out_features, in_features)
        .map_err(|error| error.to_string())?;
    nn::encode_q4_matmul_block(encoder, shape, x, packed, scales, biases, projection_out)
        .map_err(|error| error.to_string())?;

    if !mixed {
        return Ok(());
    }
    // The gated-delta kernel reads the projection's output, and the residual
    // add reads the gated-delta kernel's output, so the layer is a chain and
    // the next layer's input is what this layer last wrote.
    encoder.bind(0, projection_out);
    encoder.bind(1, gate);
    encoder.bind(2, elementwise_a);
    encoder
        .dispatch("mul_sigmoid", projection_out.len() / 4, 1, 1)
        .map_err(|error| error.to_string())?;

    encoder.bind(0, elementwise_a);
    encoder.bind(1, gate);
    encoder.bind(2, carrier);
    encoder
        .dispatch("add", elementwise_a.len() / 4, 1, 1)
        .map_err(|error| error.to_string())?;
    Ok(())
}

/// A quantized weight with the shape the workload runs at.
fn weight(out_features: usize, in_features: usize) -> (Vec<u32>, Vec<u16>, Vec<u16>) {
    let mut packed = Vec::with_capacity(out_features * in_features / 8);
    let mut scales = Vec::with_capacity(out_features * in_features / 64);
    let mut biases = Vec::with_capacity(out_features * in_features / 64);
    for row in 0..out_features {
        for group in 0..in_features / 64 {
            scales.push(bf16(0.01 + (row as f32 + group as f32) * 0.001));
            biases.push(bf16(row as f32 * 0.01 - 0.05));
            for word in 0..8 {
                let mut packed_word = 0u32;
                for nibble in 0..8usize {
                    let item = word * 8 + nibble;
                    let value = ((row * 7 + group * 13 + item) % 16) as u32;
                    packed_word |= value << (nibble * 4);
                }
                packed.push(packed_word);
            }
        }
    }
    (packed, scales, biases)
}

/// The bfloat16 the device reads for a float.
fn bf16(value: f32) -> u16 {
    (value.to_bits() >> 16) as u16
}

/// Deterministic values in a fixed range.
fn values(count: usize, seed: u64) -> Vec<f32> {
    let mut state = seed;
    (0..count)
        .map(|_| {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let unit = ((state >> 40) as f32) / ((1u32 << 24) as f32);
            unit * 4.0 - 2.0
        })
        .collect()
}

/// The bytes of a `u32` slice.
fn bytes_of_u32(values: &[u32]) -> Vec<u8> {
    values
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect()
}

/// The bytes of a `u16` slice.
fn bytes_of_u16(values: &[u16]) -> Vec<u8> {
    values
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect()
}

/// The bytes of a `f32` slice.
fn bytes_of_f32(values: &[f32]) -> Vec<u8> {
    values
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect()
}

/// What the caller asked for.
struct Arguments {
    split: Split,
    wait_each: bool,
    mixed: bool,
    layers: usize,
    rows: usize,
    out_features: usize,
    in_features: usize,
    blocks: usize,
    records: PathBuf,
    out: Option<PathBuf>,
}

impl Arguments {
    /// Read the arguments, or name the one that is missing.
    fn parse(arguments: impl Iterator<Item = String>) -> Result<Self, String> {
        let mut split = Split::Family;
        let mut wait_each = None;
        let mut mixed = true;
        let mut layers = DEFAULT_LAYERS;
        let mut rows = DEFAULT_ROWS;
        let mut out_features = DEFAULT_OUT_FEATURES;
        let mut in_features = DEFAULT_IN_FEATURES;
        let mut blocks = DEFAULT_BLOCKS;
        let mut records = None;
        let mut out = None;

        let mut arguments = arguments.peekable();
        while let Some(argument) = arguments.next() {
            match argument.as_str() {
                "--wait-each" => {
                    wait_each = Some(match text(&argument, arguments.next())?.as_str() {
                        "true" => true,
                        "false" => false,
                        other => {
                            return Err(format!("--wait-each is true or false, got '{other}'"))
                        }
                    })
                }
                "--mixed" => {
                    mixed = match text(&argument, arguments.next())?.as_str() {
                        "true" => true,
                        "false" => false,
                        other => return Err(format!("--mixed is true or false, got '{other}'")),
                    }
                }
                "--split" => {
                    split = match text(&argument, arguments.next())?.as_str() {
                        "true" => Split::Family,
                        "false" => Split::Off,
                        "family" => Split::Family,
                        "kernel" => Split::Kernel,
                        other => {
                            return Err(format!(
                                "--split is true, false, family or kernel, got '{other}'"
                            ))
                        }
                    }
                }
                "--layers" => layers = number(&argument, arguments.next())?,
                "--rows" => rows = number(&argument, arguments.next())?,
                "--out-features" => out_features = number(&argument, arguments.next())?,
                "--in-features" => in_features = number(&argument, arguments.next())?,
                "--blocks" => blocks = number(&argument, arguments.next())?,
                "--records" => {
                    records = Some(PathBuf::from(text(&argument, arguments.next())?));
                }
                "--out" => {
                    out = Some(PathBuf::from(text(&argument, arguments.next())?));
                }
                "--help" | "-h" => return Err(usage()),
                other => return Err(format!("unknown argument '{other}'\n{}", usage())),
            }
        }
        Ok(Self {
            split,
            // The wait follows the split: a split forward waits for each
            // buffer, so the device runs them in the order they were encoded
            // and its idle at the boundaries is measurable.
            wait_each: wait_each.unwrap_or(split.is_split()),
            mixed,
            layers,
            rows,
            out_features,
            in_features,
            blocks,
            records: records.ok_or_else(|| format!("--records is required\n{}", usage()))?,
            out,
        })
    }
}

/// A number argument.
fn number<T>(name: &str, value: Option<String>) -> Result<T, String>
where
    T: std::str::FromStr,
    T::Err: std::fmt::Display,
{
    let value = value.ok_or_else(|| format!("{name} needs a value\n{}", usage()))?;
    value
        .parse::<T>()
        .map_err(|error| format!("{name} needs a number, got '{value}': {error}"))
}

/// A text argument.
fn text(name: &str, value: Option<String>) -> Result<String, String> {
    value.ok_or_else(|| format!("{name} needs a value\n{}", usage()))
}

/// What the program accepts.
fn usage() -> String {
    [
        "usage: model-workload --records <file> [options]",
        "  --split <mode>          how far the forward is split: true, false, family or kernel
                               (default true, which is the family split)",
        "  --wait-each <true|false> whether each buffer is waited for before the next is",
        "                            committed (default false)",
        "  --mixed <true|false>     whether the layers carry the element-wise kernels",
        "                           (default true; false is projections only)",
        "  --layers <n>            the layers each block carries (default 4)",
        "  --rows <n>              the rows each projection carries (default 16)",
        "  --out-features <n>      the projection's output rows (default 5120)",
        "  --in-features <n>       the projection's input width (default 5120)",
        "  --blocks <n>            the blocks the workload runs (default 1)",
        "  --records <file>        the file the attribution records go to",
        "  --out <dir>             write the records into this directory too",
    ]
    .join("\n")
}
