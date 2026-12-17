//! The device program: the Neural Engine experiment lane's own program.
//!
//! The program is not wired into the engine. The coordinator runs it by
//! hand, and it writes a JSON result that says which hardware did the work.
//!
//! # The commands
//!
//! - `build` writes the package for a geometry.
//! - `inspect` describes a package that was written.
//! - `run` dispatches a package on one compute unit and writes the result.
//! - `sweep` runs the whole shape set and writes one result per arm.
//!
//! # The default-off contract
//!
//! This program is not built at all unless the crate feature `ane` is on.
//! A default build of the workspace cannot dispatch.

use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::time::Duration;

use ane::conv::{self, ConvGeometry};
use ane::evidence::{AneCapture, AneLog, Clock, Signals, Statistics, Verdict};
use ane::ffn::{
    build_package, compare, reference, synthetic_input, synthetic_weights, Geometry,
    CHANNEL_SHARES, D_FFN, D_MODEL, ROW_BUCKETS,
};
use ane::inspect::read_program;
use ane::mil::DataType;
use ane::report::{
    single_total_ms, split_delta_ms, split_total_ms, ArmDifference, Comparison, ConvShape,
    Dispatch, EvidenceRecord, Latency, Shape, ShapeResult, SignalRecord, TowerShape, Transfer,
    LANE, NOTES, SEED, TOLERANCE_ABS, TOLERANCE_REL,
};
use ane::runtime::{compile_to, dispatch, load, ComputeUnit};
use ane::tower::{self, TowerGeometry, TowerStage, TowerWeights};

/// The number of warm-up dispatches a timed run makes.
const WARMUP: usize = 10;

/// The number of timed dispatches a timed run makes.
const ITERATIONS: usize = 100;

/// The program the harness dispatches by default.
const PROGRAM_FFN: &str = "ffn";

/// The convolution control program.
const PROGRAM_CONV: &str = "conv";

/// The visual tower's stage program.
const PROGRAM_TOWER: &str = "tower";

/// The caches the compiler leaves behind.
///
/// The compiler service keeps the bundles it has compiled under the
/// directory of the process that asked for them, and Core ML keeps its own
/// cache beside it. A bundle that was compiled for an earlier program
/// answers for a program that has changed, so a measurement that means
/// anything starts from an empty cache.
const CACHE_PATHS: [&str; 3] = [
    "Library/Caches/ane-harness",
    "Library/Caches/com.apple.coreml",
    "Library/Caches/com.apple.CoreML",
];

/// The trace's time limit.
///
/// The limit is a ceiling on a stuck child, not a target: the recording ends
/// when the child ends. The widest shape of the sweep runs a hundred
/// dispatches under the trace, so the ceiling has to leave room for them.
const TRACE_LIMIT: Duration = Duration::from_secs(1800);

/// What a dispatch produced, when it produced anything.
///
/// The three parts are the dispatched output, the timed samples, and the
/// host's reference for the same work.
type Outcome = (Vec<f32>, Vec<f64>, Vec<f32>);

/// The machine the dispatch ran on.
///
/// A latency without the machine it was measured on is a number without
/// conditions, so the result names the machine and the operating system.
fn machine() -> String {
    format!(
        "{} ({})",
        fact("uname", &["-m"]),
        fact("/usr/sbin/sysctl", &["-n", "hw.model"])
    )
}

/// The operating system the dispatch ran on.
fn operating_system() -> String {
    format!(
        "{} {}",
        fact("/usr/bin/sw_vers", &["-productName"]),
        fact("/usr/bin/sw_vers", &["-productVersion"])
    )
}

/// A fact about the machine, read from the system.
///
/// A fact that cannot be read is `unknown` rather than absent, so that a
/// reader can tell the difference between a missing fact and a fact that is
/// not there.
fn fact(command: &str, arguments: &[&str]) -> String {
    std::process::Command::new(command)
        .args(arguments)
        .output()
        .ok()
        .filter(|output| output.status.success())
        .map(|output| String::from_utf8_lossy(&output.stdout).trim().to_string())
        .filter(|text| !text.is_empty())
        .unwrap_or_else(|| "unknown".to_string())
}

fn main() {
    let arguments: Vec<String> = std::env::args().skip(1).collect();
    let command = arguments.first().map(String::as_str).unwrap_or("");
    let rest = if arguments.is_empty() {
        &[][..]
    } else {
        &arguments[1..]
    };
    let outcome = match command {
        "build" => build(rest),
        "inspect" => inspect(rest),
        "run" => run(rest),
        "dispatch-once" => dispatch_once(rest),
        "sweep" => sweep(rest),
        "transfer" => transfer(rest),
        "" => Err(usage()),
        other => Err(format!("unknown command {other}\n{}", usage())),
    };
    if let Err(message) = outcome {
        eprintln!("{message}");
        std::process::exit(2);
    }
}

fn usage() -> String {
    concat!(
        "the Neural Engine experiment lane\n",
        "\n",
        "  ane-harness build --package <dir> [--program ffn|conv|tower] [--rows N] [--share N/16]\n",
        "                      [--dtype f16|f32] [--corrupt] [--clear-cache]\n",
        "  ane-harness build --package <dir> --program tower --stage <stage> --rows N\n",
        "                      [--dtype f16|f32]\n",
        "  ane-harness inspect --package <dir>\n",
        "  ane-harness run --package <dir> --arm ne|gpu|cpu [--out <file>] [--no-gpu-trace]\n",
        "                   [--clear-cache]\n",
        "  ane-harness sweep --out <file> [--package-dir <dir>] [--rows N] [--dtype f16|f32]\n",
        "  ane-harness transfer --package <dir> [--arm gpu] [--to ne] [--out <file>]\n",
        "  ane-harness dispatch-once --package <dir> --arm ne|gpu|cpu --out <file>\n",
        "\n",
        "the run command collects the Neural Engine's log and, unless it is told not to,\n",
        "the Metal system trace for the dispatching process. A run without the trace\n",
        "cannot reach the verdict `ane`, because a signal that was not collected is\n",
        "not a negative.\n",
        "\n",
        "a timed run is made twice: once without the trace, which measures the latency,\n",
        "and once under the trace, which says which hardware did the work. The trace\n",
        "instruments the GPU, so a latency measured under it would not be the latency\n",
        "of the program. The two passes write their evidence into `timed/` and\n",
        "`traced/` beside the package, and the result names the traced files.\n",
        "\n",
        "the `--clear-cache` flag empties the compiler's caches before the work. A\n",
        "bundle that was compiled for an earlier program answers for a program that\n",
        "has changed, so a measurement that means anything starts from an empty\n",
        "cache. The flag is not honoured by `dispatch-once`, because that command\n",
        "runs under the trace, beside the pass that measured the latency.\n",
        "\n",
        "the tower program is one stage of the visual tower, at the bucket's patch\n",
        "rows. The stage's widths are the tower's own, so the program the compiler\n",
        "sees is the stage the tower runs. The stages are `patch_embed`, `qkv`,\n",
        "`attention_projection`, `block_mlp`, and `merger`.\n"
    )
    .to_string()
}

/// The options a command was given.
#[derive(Debug, Default)]
struct Options {
    package: Option<PathBuf>,
    out: Option<PathBuf>,
    arm: Option<String>,
    to: Option<String>,
    rows: Option<usize>,
    d_model: Option<usize>,
    d_ffn: Option<usize>,
    share: Option<(usize, usize)>,
    dtype: Option<DataType>,
    program: Option<String>,
    stage: Option<String>,
    gpu_trace: bool,
    corrupt: bool,
    clear_cache: bool,
    pid_file: Option<PathBuf>,
    package_dir: Option<PathBuf>,
}

fn parse(rest: &[String]) -> Result<Options, String> {
    let mut options = Options {
        gpu_trace: true,
        ..Options::default()
    };
    let mut index = 0;
    while index < rest.len() {
        let flag = rest[index].as_str();
        let mut value = || {
            index += 1;
            rest.get(index)
                .cloned()
                .ok_or_else(|| format!("{flag} needs a value"))
        };
        match flag {
            "--package" => options.package = Some(PathBuf::from(value()?)),
            "--out" => options.out = Some(PathBuf::from(value()?)),
            "--arm" => options.arm = Some(value()?),
            "--to" => options.to = Some(value()?),
            "--rows" => {
                let text = value()?;
                options.rows = Some(
                    text.parse()
                        .map_err(|_| format!("--rows needs a number, not {text}"))?,
                );
            }
            "--d-model" => {
                let text = value()?;
                options.d_model = Some(
                    text.parse()
                        .map_err(|_| format!("--d-model needs a number, not {text}"))?,
                );
            }
            "--d-ffn" => {
                let text = value()?;
                options.d_ffn = Some(
                    text.parse()
                        .map_err(|_| format!("--d-ffn needs a number, not {text}"))?,
                );
            }
            "--share" => {
                let text = value()?;
                let (numerator, denominator) = text
                    .split_once('/')
                    .ok_or_else(|| format!("--share needs N/16, not {text}"))?;
                options.share = Some((
                    numerator
                        .parse()
                        .map_err(|_| format!("--share needs a number, not {text}"))?,
                    denominator
                        .parse()
                        .map_err(|_| format!("--share needs a number, not {text}"))?,
                ));
            }
            "--dtype" => {
                let text = value()?;
                options.dtype = Some(match text.as_str() {
                    "f16" | "float16" => DataType::Float16,
                    "f32" | "float32" => DataType::Float32,
                    other => return Err(format!("unknown data type {other}")),
                });
            }
            "--no-gpu-trace" => options.gpu_trace = false,
            "--corrupt" => options.corrupt = true,
            "--clear-cache" => options.clear_cache = true,
            "--program" => options.program = Some(value()?),
            "--stage" => options.stage = Some(value()?),
            "--pid-file" => options.pid_file = Some(PathBuf::from(value()?)),
            "--package-dir" => options.package_dir = Some(PathBuf::from(value()?)),
            other => return Err(format!("unknown option {other}")),
        }
        index += 1;
    }
    Ok(options)
}

/// The program a command was asked for.
fn program_of(options: &Options) -> Result<&'static str, String> {
    match options.program.as_deref().unwrap_or(PROGRAM_FFN) {
        PROGRAM_FFN => Ok(PROGRAM_FFN),
        PROGRAM_CONV => Ok(PROGRAM_CONV),
        PROGRAM_TOWER => Ok(PROGRAM_TOWER),
        other => Err(format!("unknown program {other}; use ffn, conv, or tower")),
    }
}

/// The tower stage a command was asked for.
///
/// The stage is named by the tower's own name for it, so that the command
/// and the tower's source use one word.
fn stage_of(options: &Options) -> Result<TowerStage, String> {
    let name = options.stage.as_deref().unwrap_or("block_mlp");
    [
        TowerStage::PatchEmbed,
        TowerStage::Qkv,
        TowerStage::AttentionProjection,
        TowerStage::BlockMlp,
        TowerStage::Merger,
    ]
    .into_iter()
    .find(|stage| stage.name() == name)
    .ok_or_else(|| format!("unknown tower stage {name}"))
}

/// Empty the compiler's caches.
///
/// The caches that exist are emptied and named. A cache that is not there
/// is not reported: there was nothing to empty.
fn clear_caches() -> Result<(), String> {
    let home = std::env::var_os("HOME").map(PathBuf::from).ok_or_else(|| {
        "the home directory is unknown, so the cache cannot be emptied".to_string()
    })?;
    for relative in CACHE_PATHS {
        let path = home.join(relative);
        if !path.exists() {
            continue;
        }
        std::fs::remove_dir_all(&path).map_err(|error| {
            format!("the cache {} could not be emptied: {error}", path.display())
        })?;
        println!("CACHE_CLEARED={}", path.display());
    }
    Ok(())
}

/// Write the package for a geometry.
fn build(rest: &[String]) -> Result<(), String> {
    let options = parse(rest)?;
    let program = program_of(&options)?;
    // The stage is read before the options are taken apart, because reading
    // it needs the whole of them.
    let stage = (program == PROGRAM_TOWER)
        .then(|| stage_of(&options))
        .transpose()?;
    let package = options
        .package
        .ok_or_else(|| "build needs --package".to_string())?;
    if options.clear_cache {
        clear_caches()?;
    }
    let rows = options.rows.unwrap_or(ROW_BUCKETS[0]);
    let data_type = dtype_of(options.dtype);
    let (built, channels) = match program {
        PROGRAM_CONV => {
            let geometry = ConvGeometry::control(rows);
            let mut weights = conv::synthetic_weights(&geometry, SEED);
            if options.corrupt {
                // The negative control: the program's weights are wrong by a
                // factor, so the dispatched result must be refused by the
                // comparison against the reference.
                for value in weights.first.iter_mut() {
                    *value *= 10.0;
                }
                for value in weights.second.iter_mut() {
                    *value *= 10.0;
                }
            }
            let built = conv::build_package(&geometry, &weights, data_type)
                .map_err(|error| format!("the package could not be built: {error}"))?;
            (built, geometry.channels_out)
        }
        PROGRAM_TOWER => {
            // The tower's stage, at the bucket's patch rows. The stage's own
            // widths come from the tower, so the program the compiler sees
            // is the stage the tower runs.
            let stage = stage.ok_or_else(|| "the tower program needs a stage".to_string())?;
            let geometry = TowerGeometry::new(stage, rows);
            let weights = TowerWeights::synthetic(&geometry, SEED);
            let built = tower::build_package(&geometry, &weights, data_type)
                .map_err(|error| format!("the package could not be built: {error}"))?;
            (built, geometry.output_width())
        }
        _ => {
            let geometry = geometry_for(
                rows,
                options.share,
                options.d_model.unwrap_or(D_MODEL),
                options.d_ffn.unwrap_or(D_FFN),
            );
            let mut weights = synthetic_weights(&geometry, SEED);
            if options.corrupt {
                // The negative control: the program computes a block whose
                // weights are wrong by a factor, so the dispatched result
                // must be refused by the comparison against the reference.
                for value in weights.gate.iter_mut() {
                    *value *= 10.0;
                }
                for value in weights.down.iter_mut() {
                    *value *= 10.0;
                }
            }
            let built = build_package(&geometry, &weights, data_type)
                .map_err(|error| format!("the package could not be built: {error}"))?;
            (built, geometry.channels())
        }
    };
    built
        .write(&package)
        .map_err(|error| format!("the package could not be written: {error}"))?;
    let compiled = compile_to(&package, &compiled_path(&package))
        .map_err(|error| format!("the package could not be compiled: {error}"))?;
    println!("PACKAGE={}", package.display());
    println!("COMPILED={}", compiled.display());
    println!("PROGRAM={program}");
    if let Some(stage) = stage {
        println!("STAGE={}", stage.name());
    }
    println!("ROWS={rows}");
    println!("CHANNELS={channels}");
    println!("DTYPE={}", dtype_name(data_type));
    println!("CORRUPT={}", options.corrupt);
    println!("PACKAGE_BYTES={}", package_bytes(&package));
    Ok(())
}

fn package_bytes(package: &Path) -> u64 {
    let mut total = 0;
    if let Ok(entries) = std::fs::read_dir(package) {
        for entry in entries.flatten() {
            let path = entry.path();
            if path.is_file() {
                total += std::fs::metadata(&path).map(|meta| meta.len()).unwrap_or(0);
            } else if path.is_dir() {
                total += package_bytes(&path);
            }
        }
    }
    total
}

/// Describe a package that was written.
fn inspect(rest: &[String]) -> Result<(), String> {
    let options = parse(rest)?;
    let package = options
        .package
        .ok_or_else(|| "inspect needs --package".to_string())?;
    let summary = read_program(&package)
        .map_err(|error| format!("the package could not be read: {error}"))?;
    println!("PACKAGE={}", package.display());
    println!("INPUT={}", summary.input_name);
    println!("INPUT_SHAPE={}", shape_name(&summary.input_shape));
    println!("OUTPUT={}", summary.output_name);
    println!("OUTPUT_SHAPE={}", shape_name(&summary.output_shape));
    println!("OPSET={}", summary.opset);
    for operation in &summary.operations {
        let inputs: Vec<String> = operation
            .inputs
            .iter()
            .map(|(role, name)| format!("{role}={name}"))
            .collect();
        let outputs: Vec<String> = operation
            .outputs
            .iter()
            .map(|(name, shape)| format!("{name}{}", shape_name(shape)))
            .collect();
        println!(
            "OP={} INPUTS={} OUTPUTS={}",
            operation.op,
            inputs.join(","),
            outputs.join(",")
        );
    }
    Ok(())
}

/// Dispatch a package on one compute unit, and write the result.
///
/// The run is made twice: once without the trace, which measures the latency,
/// and once under the trace, which says which hardware did the work. The two
/// are separate because the trace instruments the GPU, and a latency measured
/// under it is the latency of the instrumentation as much as of the program.
fn run(rest: &[String]) -> Result<(), String> {
    let options = parse(rest)?;
    let package = options
        .package
        .ok_or_else(|| "run needs --package".to_string())?;
    let arm = options.arm.clone().unwrap_or_else(|| "ne".to_string());
    let unit = ComputeUnit::parse(&arm)
        .ok_or_else(|| format!("unknown arm {arm}; use ne, gpu, or cpu"))?;
    if options.clear_cache {
        clear_caches()?;
    }

    let root = package.parent().unwrap_or(Path::new(".")).join("evidence");
    let (mut result, _output) = dispatch_here(&package, unit, None, &root.join("timed"))?;
    if options.gpu_trace {
        let traced = traced_dispatch(&package, unit, &root.join("traced"))?;
        merge_attribution(&mut result, &traced);
    }
    write_result(&options.out, &result)
}

/// What the traced pass produced.
struct Traced {
    /// The child's own result, when the child wrote one.
    result: Option<Dispatch>,
    /// Why the GPU signal was not collected.
    gpu_error: Option<String>,
}

/// Dispatch a package on one compute unit under the Metal system trace.
///
/// The trace covers a child process, because the trace records the work of
/// the process it launches. The child reports its own process id, and the
/// intervals are counted for that process. The child's own result carries the
/// Neural Engine's request count, so both signals describe the same dispatch.
fn traced_dispatch(package: &Path, unit: ComputeUnit, evidence: &Path) -> Result<Traced, String> {
    let _ = std::fs::create_dir_all(evidence);
    let pid_file = evidence.join("dispatch.pid");
    let child_result = evidence.join("dispatch.json");
    let _ = std::fs::remove_file(&pid_file);
    let _ = std::fs::remove_file(&child_result);

    let executable = std::env::current_exe()
        .map_err(|error| format!("this program could not be located: {error}"))?;
    let trace = ane::evidence::trace_gpu(
        &executable,
        &[
            "dispatch-once".to_string(),
            "--package".to_string(),
            package.display().to_string(),
            "--arm".to_string(),
            unit.argument().to_string(),
            "--out".to_string(),
            child_result.display().to_string(),
            "--pid-file".to_string(),
            pid_file.display().to_string(),
        ],
        evidence,
        &pid_file,
        TRACE_LIMIT,
    );
    let mut result = match read_result(&child_result) {
        Ok(result) => result,
        Err(error) => {
            // The child wrote nothing. The GPU signal was not collected, and
            // a signal that was not collected is missing rather than a
            // negative. Both failures are reported: the child's own output
            // is kept, because a process that stopped without saying why
            // cannot be acted on.
            eprintln!("the traced dispatch wrote no result: {error}");
            let reason = match &trace {
                Err(trace_error) => {
                    eprintln!("the Metal system trace was not collected: {trace_error}");
                    format!(
                        "the traced dispatch wrote no result ({error}), and the Metal \
                         system trace was not collected ({trace_error})"
                    )
                }
                Ok(_) => format!("the traced dispatch wrote no result ({error})"),
            };
            eprintln!(
                "the child's output is in {}",
                evidence.join("child-output.log").display()
            );
            return Ok(Traced {
                result: None,
                gpu_error: Some(reason),
            });
        }
    };
    let gpu_error = match trace {
        Ok(trace) => {
            result.signals.gpu_intervals = Some(trace.intervals);
            result.evidence.gpu_trace = Some(trace.path.display().to_string());
            result.evidence.gpu_export = Some(trace.export_path.display().to_string());
            result.evidence.child_output = Some(trace.child_output_path.display().to_string());
            result.evidence.summary = Some(evidence.join("summary.log").display().to_string());
            None
        }
        Err(error) => {
            eprintln!("the Metal system trace was not collected: {error}");
            Some(format!(
                "the Metal system trace was not collected ({error})"
            ))
        }
    };
    Ok(Traced {
        result: Some(result),
        gpu_error,
    })
}

/// Take the attribution from the traced pass and keep the timing from the
/// untraced one.
///
/// The timing and the verdict come from two dispatches of the same program
/// because the trace instruments the GPU. A latency measured under the trace
/// is not the latency of the program, so it is not the number a comparison
/// between the arms may be built on.
///
/// The verdict is recomputed from the signals in both cases. When the traced
/// pass produced a result, its signals are the ones the verdict rests on.
/// When it did not, the untraced pass's own signals stand, and the verdict
/// says that the Neural Engine was asked and the GPU's share was not
/// measured. A verdict that keeps the value it had before the attribution
/// would lag its own counters.
fn merge_attribution(timed: &mut Dispatch, traced: &Traced) {
    if let Some(attributed) = &traced.result {
        timed.signals = attributed.signals.clone();
        timed.evidence = attributed.evidence.clone();
    }
    timed.signals.gpu_trace_error = traced.gpu_error.clone();
    if timed.error.is_some() {
        // The dispatch was refused. The signals do not change that, and a
        // verdict computed from them would hide it.
        timed.verdict = Verdict::Refused.name().to_string();
        timed.verdict_is_pass = false;
        return;
    }
    let signals = Signals::new(
        timed.signals.ane_requests,
        timed.signals.ane_compile_failures,
        timed.signals.gpu_intervals,
    );
    let verdict = signals.verdict();
    timed.verdict = verdict.name().to_string();
    timed.verdict_is_pass = verdict.is_pass();
    timed.signals.missing = signals
        .missing()
        .into_iter()
        .map(|name| name.to_string())
        .collect();
}

/// The verdict a set of signals supports.
fn verdict_of(signals: &SignalRecord) -> Verdict {
    Signals::new(
        signals.ane_requests,
        signals.ane_compile_failures,
        signals.gpu_intervals,
    )
    .verdict()
}

/// The dispatch a child process performs under the trace.
fn dispatch_once(rest: &[String]) -> Result<(), String> {
    let options = parse(rest)?;
    let package = options
        .package
        .ok_or_else(|| "dispatch-once needs --package".to_string())?;
    let arm = options.arm.clone().unwrap_or_else(|| "ne".to_string());
    let unit = ComputeUnit::parse(&arm)
        .ok_or_else(|| format!("unknown arm {arm}; use ne, gpu, or cpu"))?;
    let out = options
        .out
        .clone()
        .ok_or_else(|| "dispatch-once needs --out".to_string())?;
    // The child writes its evidence next to its own result, so the evidence
    // belongs to the dispatch that produced it.
    let evidence = out.parent().unwrap_or(Path::new(".")).to_path_buf();
    let result = dispatch_here(&package, unit, options.pid_file.as_deref(), &evidence)?;
    write_result(&options.out, &result.0)
}

/// Load the package, dispatch it, and compare the result against the host
/// reference.
///
/// The evidence is written into the directory it is given, so that two
/// dispatches of the same package do not overwrite each other's evidence.
///
/// The dispatched output is returned with the result, because the arms of one
/// shape are compared with each other.
fn dispatch_here(
    package: &Path,
    unit: ComputeUnit,
    pid_file: Option<&Path>,
    evidence: &Path,
) -> Result<(Dispatch, Vec<f32>), String> {
    if let Some(path) = pid_file {
        let _ = std::fs::create_dir_all(path.parent().unwrap_or(Path::new(".")));
        let _ = std::fs::write(path, std::process::id().to_string());
    }

    let summary =
        read_program(package).map_err(|error| format!("the package could not be read: {error}"))?;
    // The package says what it is: the program comes from the package's
    // metadata, the shapes come from the program's own input, and the slice
    // of the block comes from the package's metadata.
    let program =
        metadata_text(&summary, "genie.program").unwrap_or_else(|| PROGRAM_FFN.to_string());
    let rows = summary.input_shape.first().copied().unwrap_or(0) as usize;
    let d_model = summary.input_shape.get(1).copied().unwrap_or(0) as usize;
    let fact = |name: &str| {
        summary
            .metadata
            .iter()
            .find(|(key, _)| key == name)
            .and_then(|(_, value)| value.parse::<usize>().ok())
    };
    let geometry = Geometry {
        rows,
        d_model,
        d_ffn: fact("genie.d_ffn").unwrap_or(D_FFN),
        channel_start: fact("genie.channel_start").unwrap_or(0),
        channel_end: fact("genie.channel_end").unwrap_or(d_ffn_of(&summary)),
    };
    let conv_geometry = conv_geometry(&summary, rows);
    // The two sides of the program carry their own types, and they are named
    // by different schemas. The input is written in the program's own input
    // type and the output is read in the program's own output type.
    let input_type = summary.input_data_type;
    let output_type = summary.output_data_type;
    let reported = match program.as_str() {
        PROGRAM_CONV => Shape {
            rows,
            d_model: 0,
            d_ffn: 0,
            channel_start: 0,
            channel_end: 0,
            program: PROGRAM_CONV.to_string(),
            conv: Some(ConvShape {
                rows: conv_geometry.rows,
                channels_in: conv_geometry.channels_in,
                channels_mid: conv_geometry.channels_mid,
                channels_out: conv_geometry.channels_out,
                height: conv_geometry.height,
                width: conv_geometry.width,
                kernel: conv_geometry.kernel,
            }),
            tower: None,
        },
        PROGRAM_TOWER => {
            let geometry = tower_geometry(&summary)?;
            Shape {
                rows: geometry.rows(),
                d_model: geometry.stage.input_width(),
                d_ffn: geometry.stage.intermediate_width().unwrap_or(0),
                channel_start: 0,
                channel_end: 0,
                program: PROGRAM_TOWER.to_string(),
                conv: None,
                tower: Some(TowerShape {
                    stage: geometry.stage.name().to_string(),
                    rows: geometry.rows(),
                    patch_rows: geometry.patch_rows,
                    input_width: geometry.stage.input_width(),
                    intermediate_width: geometry.stage.intermediate_width().unwrap_or(0),
                    output_width: geometry.output_width(),
                }),
            }
        }
        _ => Shape {
            rows,
            d_model,
            d_ffn: geometry.d_ffn,
            channel_start: geometry.channel_start,
            channel_end: geometry.channel_end,
            program: PROGRAM_FFN.to_string(),
            conv: None,
            tower: None,
        },
    };

    let directory = evidence.to_path_buf();
    let capture = AneCapture::start(unit.argument(), &directory)
        .map_err(|error| format!("the Neural Engine log could not be captured: {error}"))?;

    // A run loads the compiled bundle when the build made one, and
    // compiles the package when it did not.
    let compiled = compiled_path(package);
    let bundle = if compiled.exists() {
        compiled
    } else {
        compile_to(package, &compiled)
            .map_err(|error| format!("the package could not be compiled: {error}"))?
    };

    // A refusal by the framework is an answer, not a failure of the harness.
    // It is the answer this lane exists to give, so it becomes a result with
    // the verdict `refused` and the framework's own error in it.
    let outcome: Result<Outcome, String> = match program.as_str() {
        PROGRAM_CONV => {
            // The host's copy of the weights is the reference's copy. It is
            // held across the dispatches, so that the dispatch sees the same
            // memory pressure the reference does.
            let weights = conv::synthetic_weights(&conv_geometry, SEED);
            let input = conv::synthetic_input(&conv_geometry, SEED);
            let shape = conv_shape(&summary);
            let (output, samples) = dispatch_timed(
                &bundle,
                unit,
                &summary,
                &input,
                &shape,
                input_type,
                output_type,
            )?;
            let expected = conv::reference(&conv_geometry, &weights, &input);
            Ok((output, samples, expected))
        }
        PROGRAM_TOWER => {
            // The host's copy of the weights is the reference's copy, and the
            // reference is the tower's own f32 arithmetic.
            let geometry = tower_geometry(&summary)?;
            let weights = TowerWeights::synthetic(&geometry, SEED);
            let input = tower::synthetic_input(&geometry, SEED);
            let shape = conv_shape(&summary);
            let (output, samples) = dispatch_timed(
                &bundle,
                unit,
                &summary,
                &input,
                &shape,
                input_type,
                output_type,
            )?;
            let expected = tower::reference(&geometry, &weights, &input);
            Ok((output, samples, expected))
        }
        _ => {
            let weights = synthetic_weights(&geometry, SEED);
            let input = synthetic_input(&geometry, SEED);
            let shape = [rows, d_model];
            let (output, samples) = dispatch_timed(
                &bundle,
                unit,
                &summary,
                &input,
                &shape,
                input_type,
                output_type,
            )?;
            let expected = reference(&geometry, &weights, &input);
            Ok((output, samples, expected))
        }
    };

    let log: AneLog = capture
        .stop()
        .map_err(|error| format!("the Neural Engine log could not be read: {error}"))?;

    let signals = SignalRecord {
        ane_requests: Some(log.requests),
        ane_compile_failures: Some(log.compile_failures),
        ane_refusal_reasons: log.reasons.clone(),
        gpu_intervals: None,
        gpu_trace_error: None,
        missing: vec!["the Metal system trace".to_string()],
    };
    let evidence = EvidenceRecord {
        ane_log: Some(log.path.display().to_string()),
        gpu_trace: None,
        gpu_export: None,
        child_output: None,
        summary: None,
    };

    let (output, samples, expected) = match outcome {
        Ok(outcome) => outcome,
        Err(error) => {
            return Ok((
                Dispatch {
                    lane: LANE.to_string(),
                    package: package.display().to_string(),
                    arm: unit.argument().to_string(),
                    compute_units: unit.name().to_string(),
                    machine: machine(),
                    os: operating_system(),
                    shape: reported,
                    data_type: dtype_name(input_type).to_string(),
                    output_data_type: dtype_name(output_type).to_string(),
                    seed: SEED,
                    warmup: WARMUP,
                    iterations: ITERATIONS,
                    latency: Latency {
                        count: 0,
                        p50_ms: 0.0,
                        p95_ms: 0.0,
                        min_ms: 0.0,
                        max_ms: 0.0,
                        rows_per_second: 0.0,
                    },
                    comparison: Comparison {
                        max_abs: 0.0,
                        max_rel: 0.0,
                        outside: 0,
                        compared: 0,
                        length_mismatch: false,
                        tolerance_abs: TOLERANCE_ABS,
                        tolerance_rel: TOLERANCE_REL,
                        within: false,
                    },
                    verdict: Verdict::Refused.name().to_string(),
                    verdict_is_pass: false,
                    signals,
                    evidence,
                    error: Some(error),
                    notes: NOTES.to_string(),
                },
                Vec::new(),
            ));
        }
    };

    let difference = compare(&expected, &output, TOLERANCE_ABS, TOLERANCE_REL);
    let statistics = Statistics::of(&samples);
    // The verdict is a function of the signals, so that it cannot lag them.
    let verdict = verdict_of(&signals);
    Ok((
        Dispatch {
            lane: LANE.to_string(),
            package: package.display().to_string(),
            arm: unit.argument().to_string(),
            compute_units: unit.name().to_string(),
            machine: machine(),
            os: operating_system(),
            shape: reported,
            data_type: dtype_name(input_type).to_string(),
            output_data_type: dtype_name(output_type).to_string(),
            seed: SEED,
            warmup: WARMUP,
            iterations: ITERATIONS,
            latency: Latency {
                count: statistics.count,
                p50_ms: statistics.p50_ms,
                p95_ms: statistics.p95_ms,
                min_ms: statistics.min_ms,
                max_ms: statistics.max_ms,
                rows_per_second: if statistics.p50_ms > 0.0 {
                    rows as f64 / (statistics.p50_ms / 1000.0)
                } else {
                    0.0
                },
            },
            comparison: Comparison {
                max_abs: difference.max_abs,
                max_rel: difference.max_rel,
                outside: difference.outside,
                compared: difference.compared,
                length_mismatch: difference.length_mismatch,
                tolerance_abs: TOLERANCE_ABS,
                tolerance_rel: TOLERANCE_REL,
                within: difference.within(TOLERANCE_ABS, TOLERANCE_REL),
            },
            verdict: verdict.name().to_string(),
            verdict_is_pass: verdict.is_pass(),
            signals,
            evidence,
            error: None,
            notes: NOTES.to_string(),
        },
        output,
    ))
}

/// Dispatch a program on one compute unit and time the dispatches.
///
/// The warm-up and the timed dispatches are the harness's own: a warm-up,
/// then a hundred timed dispatches. The samples are returned rather than
/// the median, because the caller decides what to do with them.
fn dispatch_timed(
    bundle: &Path,
    unit: ComputeUnit,
    summary: &ane::inspect::ProgramSummary,
    input: &[f32],
    shape: &[usize],
    input_type: DataType,
    output_type: DataType,
) -> Result<(Vec<f32>, Vec<f64>), String> {
    let model = load(bundle, unit).map_err(|error| format!("the model was refused: {error}"))?;
    for _ in 0..WARMUP {
        dispatch(
            &model,
            &summary.input_name,
            &summary.output_name,
            input,
            shape,
            input_type,
            output_type,
        )
        .map_err(|error| format!("the warm-up dispatch was refused: {error}"))?;
    }
    let mut samples = Vec::with_capacity(ITERATIONS);
    let mut output = Vec::new();
    for _ in 0..ITERATIONS {
        let clock = Clock::start();
        output = dispatch(
            &model,
            &summary.input_name,
            &summary.output_name,
            input,
            shape,
            input_type,
            output_type,
        )
        .map_err(|error| format!("the dispatch was refused: {error}"))?;
        samples.push(clock.elapsed_ms());
    }
    Ok((output, samples))
}

/// The cost of moving one activation between two compute units.
///
/// Core ML does not let the lane pin part of a program to one unit and part
/// to the other, so the hand-off is measured the way the harness can perform
/// it: the first unit's result is handed to the second unit as its input.
/// The activation travels through the host rather than from one device to the
/// other, so the measurement is the lane's own hand-off, and a framework
/// that keeps the activation on the device pays less.
///
/// The number that decides a split is the difference between the split path
/// and the one-unit path. The two units work at the same time in a split, so
/// the split's wall time is the slower of the two dispatches plus the
/// hand-off, and the one-unit path is the same work twice on one unit.
fn transfer(rest: &[String]) -> Result<(), String> {
    let options = parse(rest)?;
    let package = options
        .package
        .ok_or_else(|| "transfer needs --package".to_string())?;
    let from_arm = options.arm.clone().unwrap_or_else(|| "gpu".to_string());
    let to_arm = options.to.clone().unwrap_or_else(|| "ne".to_string());
    let from = ComputeUnit::parse(&from_arm)
        .ok_or_else(|| format!("unknown arm {from_arm}; use ne, gpu, or cpu"))?;
    let to = ComputeUnit::parse(&to_arm)
        .ok_or_else(|| format!("unknown arm {to_arm}; use ne, gpu, or cpu"))?;
    if options.clear_cache {
        clear_caches()?;
    }

    let summary = read_program(&package)
        .map_err(|error| format!("the package could not be read: {error}"))?;
    let rows = summary.input_shape.first().copied().unwrap_or(0) as usize;
    let d_model = summary.input_shape.get(1).copied().unwrap_or(0) as usize;
    let fact = |name: &str| {
        summary
            .metadata
            .iter()
            .find(|(key, _)| key == name)
            .and_then(|(_, value)| value.parse::<usize>().ok())
    };
    let geometry = Geometry {
        rows,
        d_model,
        d_ffn: fact("genie.d_ffn").unwrap_or(D_FFN),
        channel_start: fact("genie.channel_start").unwrap_or(0),
        channel_end: fact("genie.channel_end").unwrap_or(d_ffn_of(&summary)),
    };
    let input_type = summary.input_data_type;
    let output_type = summary.output_data_type;
    let shape = [rows, d_model];

    // A run loads the compiled bundle when the build made one, and compiles
    // the package when it did not.
    let compiled = compiled_path(&package);
    let bundle = if compiled.exists() {
        compiled
    } else {
        compile_to(&package, &compiled)
            .map_err(|error| format!("the package could not be compiled: {error}"))?
    };

    let weights = synthetic_weights(&geometry, SEED);
    let input = synthetic_input(&geometry, SEED);

    // The first dispatch produces the activation that has to cross.
    let (activation, produce_samples) = dispatch_timed(
        &bundle,
        from,
        &summary,
        &input,
        &shape,
        input_type,
        output_type,
    )?;
    let produce = Statistics::of(&produce_samples);

    // The hand-off: the activation is taken from the first unit's result and
    // written into the second unit's input. The lane does this on the host,
    // and the measurement is the host's own cost.
    let mut handoff_samples = Vec::with_capacity(ITERATIONS);
    let mut bytes_len = 0usize;
    for _ in 0..ITERATIONS {
        let clock = Clock::start();
        let bytes = input_type.bytes(&activation);
        let elapsed = clock.elapsed_ms();
        bytes_len = bytes.len();
        std::hint::black_box(&bytes);
        handoff_samples.push(elapsed);
    }
    let handoff = Statistics::of(&handoff_samples);

    // The second dispatch receives the activation.
    let (received, receive_samples) = dispatch_timed(
        &bundle,
        to,
        &summary,
        &activation,
        &shape,
        input_type,
        output_type,
    )?;
    let receive = Statistics::of(&receive_samples);

    // The receiving unit on the same work, without a hand-off. It is the
    // unit's own cost, and the hand-off's cost is the difference between it
    // and the dispatch that received the activation.
    let (_, baseline_samples) = dispatch_timed(
        &bundle,
        to,
        &summary,
        &input,
        &shape,
        input_type,
        output_type,
    )?;
    let baseline = Statistics::of(&baseline_samples);

    // The hand-off has to carry the activation intact, so the received
    // result is compared against the reference for the activation that was
    // handed over.
    let expected = reference(&geometry, &weights, &activation);
    let difference = compare(&expected, &received, TOLERANCE_ABS, TOLERANCE_REL);

    let split_total = split_total_ms(produce.p50_ms, handoff.p50_ms, receive.p50_ms);
    let single = single_total_ms(produce.p50_ms);
    let result = Transfer {
        lane: LANE.to_string(),
        package: package.display().to_string(),
        from: from_arm,
        to: to_arm,
        shape: summary.input_shape.clone(),
        bytes: bytes_len,
        produce_p50_ms: produce.p50_ms,
        handoff_p50_ms: handoff.p50_ms,
        receive_p50_ms: receive.p50_ms,
        receive_baseline_p50_ms: baseline.p50_ms,
        advantage_ms: produce.p50_ms - receive.p50_ms,
        split_total_ms: split_total,
        single_total_ms: single,
        split_delta_ms: split_delta_ms(produce.p50_ms, handoff.p50_ms, receive.p50_ms),
        within: difference.within(TOLERANCE_ABS, TOLERANCE_REL),
        notes: NOTES.to_string(),
    };

    println!("PACKAGE={}", result.package);
    println!("FROM={} TO={}", result.from, result.to);
    println!("ACTIVATION_BYTES={}", result.bytes);
    println!("PRODUCE_P50_MS={:.6}", result.produce_p50_ms);
    println!("HANDOFF_P50_MS={:.6}", result.handoff_p50_ms);
    println!("RECEIVE_P50_MS={:.6}", result.receive_p50_ms);
    println!(
        "RECEIVE_BASELINE_P50_MS={:.6}",
        result.receive_baseline_p50_ms
    );
    println!("ADVANTAGE_MS={:.6}", result.advantage_ms);
    println!("SPLIT_TOTAL_MS={:.6}", result.split_total_ms);
    println!("SINGLE_TOTAL_MS={:.6}", result.single_total_ms);
    println!("SPLIT_DELTA_MS={:.6}", result.split_delta_ms);
    println!("WITHIN={}", result.within);
    if let Some(path) = options.out {
        if let Some(parent) = path.parent() {
            let _ = std::fs::create_dir_all(parent);
        }
        let text = serde_json::to_string_pretty(&result)
            .map_err(|error| format!("the result could not be written: {error}"))?;
        std::fs::write(&path, text)
            .map_err(|error| format!("the result could not be written: {error}"))?;
        println!("RESULT={}", path.display());
    }
    Ok(())
}

/// Where a package's compiled bundle is kept.
fn compiled_path(package: &Path) -> PathBuf {
    let mut name = package
        .file_name()
        .map(|name| name.to_string_lossy().to_string())
        .unwrap_or_else(|| "model".to_string());
    name.push_str(".mlmodelc");
    package.parent().unwrap_or(Path::new(".")).join(name)
}

/// The whole shape set, on every arm.
///
/// Every entry is measured twice: once without the trace, which gives the
/// latency, and once under the trace, which gives the verdict. Each entry
/// keeps its own evidence directory, so a shape's evidence is not overwritten
/// by the next shape's.
///
/// The results are written after every entry, so a run that stops early keeps
/// what it measured. A shape's package is removed once its three arms are
/// measured, because the packages of the whole set need more scratch than a
/// laptop has. The program is regenerated from the seed the result records,
/// so a removed package can be written again.
fn sweep(rest: &[String]) -> Result<(), String> {
    let options = parse(rest)?;
    let directory = options
        .package_dir
        .unwrap_or_else(|| PathBuf::from("target/ane-sweep"));
    let out = options
        .out
        .clone()
        .unwrap_or_else(|| directory.join("sweep.json"));
    if let Some(parent) = out.parent() {
        let _ = std::fs::create_dir_all(parent);
    }
    let mut results: Vec<ShapeResult> = Vec::new();
    // The row buckets are the sweep's own axis. A named bucket runs only that
    // bucket, so a leg that is missing from an earlier run can be run on its
    // own rather than together with the legs that already have a result.
    let buckets: Vec<usize> = match options.rows {
        Some(rows) => vec![rows],
        None => ROW_BUCKETS.to_vec(),
    };
    for rows in buckets {
        for (numerator, denominator) in CHANNEL_SHARES {
            let geometry = geometry_for(
                rows,
                Some((numerator, denominator)),
                options.d_model.unwrap_or(D_MODEL),
                options.d_ffn.unwrap_or(D_FFN),
            );
            let name = format!("ffn-{rows}-{numerator}{denominator}");
            let package = directory.join(&name);
            let weights = synthetic_weights(&geometry, SEED);
            let built = build_package(&geometry, &weights, dtype_of(options.dtype))
                .map_err(|error| format!("the package could not be built: {error}"))?;
            built
                .write(&package)
                .map_err(|error| format!("the package could not be written: {error}"))?;
            // The host's copy of the weights is the reference's copy. It is
            // not needed while the program is dispatched, and at the widest
            // shape it is a gigabyte.
            drop(weights);
            let mut arms = Vec::new();
            let mut outputs = Vec::new();
            for arm in ["ne", "gpu", "cpu"] {
                let unit = ComputeUnit::parse(arm).expect("the arms are known");
                let evidence = directory.join("evidence").join(format!("{name}-{arm}"));
                let (mut result, output) =
                    dispatch_here(&package, unit, None, &evidence.join("timed"))?;
                let traced = traced_dispatch(&package, unit, &evidence.join("traced"))?;
                merge_attribution(&mut result, &traced);
                outputs.push((arm.to_string(), output));
                arms.push(result);
            }
            results.push(ShapeResult {
                shape: arms[0].shape.clone(),
                data_type: arms[0].data_type.clone(),
                seed: SEED,
                arm_differences: arm_differences(&outputs),
                arms,
            });
            write_results(&out, &results)?;
            for removed in [package.clone(), compiled_path(&package)] {
                if removed.exists() {
                    let _ = std::fs::remove_dir_all(&removed);
                    println!("REMOVED={}", removed.display());
                }
            }
        }
    }
    println!("SWEEP={}", out.display());
    println!("RESULTS={}", results.len());
    Ok(())
}

/// The differences between the arms' outputs.
///
/// The arms ran the same program on the same weights and the same input, so
/// their outputs are expected to agree. The difference between them says
/// whether a difference from the reference is a difference between the arms
/// or a difference that both of them share.
fn arm_differences(outputs: &[(String, Vec<f32>)]) -> Vec<ArmDifference> {
    let mut differences = Vec::new();
    for (index, (left, left_output)) in outputs.iter().enumerate() {
        for (right, right_output) in outputs.iter().skip(index + 1) {
            // A refused arm has no output to compare. There is nothing to say
            // about two results, and one of them is missing.
            if left_output.is_empty() || right_output.is_empty() {
                continue;
            }
            let difference = compare(left_output, right_output, TOLERANCE_ABS, TOLERANCE_REL);
            differences.push(ArmDifference {
                left: left.clone(),
                right: right.clone(),
                max_abs: difference.max_abs,
                max_rel: difference.max_rel,
                outside: difference.outside,
                compared: difference.compared,
            });
        }
    }
    differences
}

/// Write the results a sweep has measured so far.
fn write_results(out: &Path, results: &[ShapeResult]) -> Result<(), String> {
    let json = serde_json::to_string_pretty(results)
        .map_err(|error| format!("the result could not be written: {error}"))?;
    std::fs::write(out, json)
        .map_err(|error| format!("the result could not be written: {error}"))?;
    Ok(())
}

/// The geometry a shape and a share name.
fn geometry_for(
    rows: usize,
    share: Option<(usize, usize)>,
    d_model: usize,
    d_ffn: usize,
) -> Geometry {
    match share {
        Some((numerator, denominator)) => {
            Geometry::share(rows, d_model, d_ffn, numerator, denominator)
        }
        None => Geometry::full(rows, d_model, d_ffn),
    }
}

/// The data type a feature description names.
/// The data type a command asked for.
fn dtype_of(dtype: Option<DataType>) -> DataType {
    dtype.unwrap_or(DataType::Float16)
}

/// The intermediate width a package's program used.
fn d_ffn_of(summary: &ane::inspect::ProgramSummary) -> usize {
    summary
        .operations
        .iter()
        .filter(|operation| operation.op == "linear")
        .filter_map(|operation| operation.outputs.first())
        .filter_map(|(_, shape)| shape.get(1).copied())
        .next()
        .unwrap_or(0) as usize
}

/// A package's metadata, read as text.
fn metadata_text(summary: &ane::inspect::ProgramSummary, name: &str) -> Option<String> {
    summary
        .metadata
        .iter()
        .find(|(key, _)| key == name)
        .map(|(_, value)| value.clone())
}

/// The geometry a convolution package used.
fn conv_geometry(summary: &ane::inspect::ProgramSummary, rows: usize) -> ConvGeometry {
    let fact = |name: &str| {
        summary
            .metadata
            .iter()
            .find(|(key, _)| key == name)
            .and_then(|(_, value)| value.parse::<usize>().ok())
    };
    ConvGeometry {
        rows,
        channels_in: fact("genie.conv.channels_in").unwrap_or(conv::CHANNELS_IN),
        channels_mid: fact("genie.conv.channels_mid").unwrap_or(conv::CHANNELS_MID),
        channels_out: fact("genie.conv.channels_out").unwrap_or(conv::CHANNELS_OUT),
        height: fact("genie.conv.height").unwrap_or(conv::HEIGHT),
        width: fact("genie.conv.width").unwrap_or(conv::WIDTH),
        kernel: fact("genie.conv.kernel").unwrap_or(conv::KERNEL),
    }
}

/// The shape a convolution package takes.
fn conv_shape(summary: &ane::inspect::ProgramSummary) -> Vec<usize> {
    summary
        .input_shape
        .iter()
        .map(|dimension| *dimension as usize)
        .collect()
}

/// The geometry a tower package used.
///
/// The package carries the stage's name and the bucket's patch rows, so the
/// geometry is read back from the package rather than guessed from the
/// shapes.
fn tower_geometry(summary: &ane::inspect::ProgramSummary) -> Result<TowerGeometry, String> {
    let name = metadata_text(summary, "genie.tower.stage")
        .ok_or_else(|| "the package does not name a tower stage".to_string())?;
    let stage = [
        TowerStage::PatchEmbed,
        TowerStage::Qkv,
        TowerStage::AttentionProjection,
        TowerStage::BlockMlp,
        TowerStage::Merger,
    ]
    .into_iter()
    .find(|stage| stage.name() == name)
    .ok_or_else(|| format!("the package names an unknown tower stage {name}"))?;
    let patch_rows = metadata_text(summary, "genie.patch_rows")
        .and_then(|text| text.parse().ok())
        .ok_or_else(|| "the package does not name its patch rows".to_string())?;
    let mut geometry = TowerGeometry::new(stage, patch_rows);
    if stage == TowerStage::Merger {
        if let Some(text) = metadata_text(summary, "genie.tower.output_width") {
            let output_width = text
                .parse::<usize>()
                .map_err(|_| format!("the package names an invalid tower output width {text}"))?;
            if output_width == 0 {
                return Err("the package names a zero tower output width".to_string());
            }
            geometry = geometry.with_merger_out_hidden(output_width);
        }
    }
    Ok(geometry)
}

fn dtype_name(data_type: DataType) -> &'static str {
    match data_type {
        DataType::Float16 => "float16",
        DataType::Float32 => "float32",
        DataType::String => "string",
        DataType::Int32 => "int32",
    }
}

fn shape_name(shape: &[u64]) -> String {
    shape
        .iter()
        .map(|dimension| dimension.to_string())
        .collect::<Vec<String>>()
        .join("x")
}

fn read_result(path: &Path) -> Result<Dispatch, String> {
    let text = std::fs::read_to_string(path)
        .map_err(|error| format!("the dispatch's result could not be read: {error}"))?;
    serde_json::from_str(&text)
        .map_err(|error| format!("the dispatch's result could not be parsed: {error}"))
}

/// Write a result and the lines that describe it.
///
/// The lines are written beside the result as well as printed. The process
/// that runs under the Metal trace has its console output swallowed by the
/// recorder, so without the file the traced dispatch's own account of the
/// run would be lost.
fn write_result(out: &Option<PathBuf>, result: &Dispatch) -> Result<(), String> {
    let json = serde_json::to_string_pretty(result)
        .map_err(|error| format!("the result could not be written: {error}"))?;
    let mut lines = String::new();
    if let Some(path) = out {
        if let Some(parent) = path.parent() {
            let _ = std::fs::create_dir_all(parent);
        }
        std::fs::write(path, &json)
            .map_err(|error| format!("the result could not be written: {error}"))?;
        lines.push_str(&format!("RESULT={}\n", path.display()));
    } else {
        lines.push_str(&format!("{json}\n"));
    }
    lines.push_str(&format!("VERDICT={}\n", result.verdict));
    lines.push_str(&format!("VERDICT_IS_PASS={}\n", result.verdict_is_pass));
    lines.push_str(&format!("ANE_REQUESTS={:?}\n", result.signals.ane_requests));
    lines.push_str(&format!(
        "ANE_COMPILE_FAILURES={:?}\n",
        result.signals.ane_compile_failures
    ));
    for reason in &result.signals.ane_refusal_reasons {
        lines.push_str(&format!("ANE_REFUSAL_REASON={reason}\n"));
    }
    lines.push_str(&format!(
        "GPU_INTERVALS={:?}\n",
        result.signals.gpu_intervals
    ));
    if let Some(reason) = &result.signals.gpu_trace_error {
        lines.push_str(&format!("GPU_TRACE_ERROR={reason}\n"));
    }
    lines.push_str(&format!(
        "P50_MS={:.6} P95_MS={:.6}\n",
        result.latency.p50_ms, result.latency.p95_ms
    ));
    lines.push_str(&format!(
        "REFERENCE_MAX_ABS={:.6e} REFERENCE_MAX_REL={:.6e} OUTSIDE={} LENGTH_MISMATCH={}\n",
        result.comparison.max_abs,
        result.comparison.max_rel,
        result.comparison.outside,
        result.comparison.length_mismatch
    ));
    if let Some(error) = &result.error {
        lines.push_str(&format!("ERROR={error}\n"));
    }
    print!("{lines}");
    if let Some(path) = out {
        if let Some(parent) = path.parent() {
            let _ = std::fs::write(parent.join("summary.log"), &lines);
        }
    }
    let _ = Stdio::null();
    Ok(())
}
