//! The gate, the replay and the shadow entries.
//!
//! The tool holds no logic of its own. Every decision it prints was made by
//! the validation modules in the device layer, and every number it prints
//! came from a measurement rather than from an argument.
//!
//! Four entries:
//!
//! * `gate` — run the gate over a candidate and print the verdict. The exit
//!   status is the verdict: zero for a pass, one for a failure.
//! * `replay` — compare two replayed sequences, or write one.
//! * `shadow` — compare two shadow A/B measurements.
//! * `worker` — serve one gate request, so the tool can be the program the
//!   gate drives.
//!
//! Every report is JSON on standard output, so two machines can be compared
//! without a bespoke parser.

mod kernels;

use std::collections::{BTreeMap, BTreeSet};
use std::process::ExitCode;
use std::time::Duration;

use metal::validation::case::CaseGenerator;
use metal::validation::gate::{CandidateProgram, GateRunner, WorkerProgram};
use metal::validation::operators::OperatorProfile;
use metal::validation::reference::FrozenReference;
use metal::validation::replay::{compare_traces, replay, ReplayModel, ReplayTrace};
use metal::validation::shadow::{ShadowOutcome, Throughput};
use metal::validation::types::{NumericPolicy, Operator, Threshold};
use metal::validation::worker::HostProgram;
use serde::{Deserialize, Serialize};

/// The name the tool prints in its usage.
const TOOL: &str = "genie-verify";

fn main() -> ExitCode {
    let arguments: Vec<String> = std::env::args().skip(1).collect();
    let Some(command) = arguments.first() else {
        print_usage();
        return ExitCode::from(2);
    };
    let options = if command == "kernels" {
        Options::parse_with_flags(&arguments[1..], &["list", "negative-control"])
    } else {
        Options::parse(&arguments[1..])
    };
    let options = match options {
        Ok(options) => options,
        Err(message) => {
            eprintln!("{TOOL}: {message}");
            return ExitCode::from(2);
        }
    };

    let outcome = match command.as_str() {
        "gate" => run_gate(&options),
        "kernels" => run_kernels(&options),
        "replay" => run_replay(&options),
        "shadow" => run_shadow(&options),
        "worker" => run_worker(),
        "programs" => run_programs(),
        "help" | "--help" | "-h" => {
            print_usage();
            return ExitCode::SUCCESS;
        }
        other => {
            eprintln!("{TOOL}: unknown command '{other}'");
            print_usage();
            return ExitCode::from(2);
        }
    };

    match outcome {
        Ok(true) => ExitCode::SUCCESS,
        Ok(false) => ExitCode::FAILURE,
        Err(message) => {
            eprintln!("{TOOL}: {message}");
            ExitCode::from(2)
        }
    }
}

/// The parsed command-line options.
///
/// The options are a flat map. A command reads the ones it needs and ignores
/// the rest, so an unknown option is a mistake rather than a silent
/// difference in behaviour.
struct Options {
    values: BTreeMap<String, String>,
    flags: BTreeSet<String>,
}

impl Options {
    /// The options in the given arguments.
    fn parse(arguments: &[String]) -> Result<Self, String> {
        Self::parse_with_flags(arguments, &[])
    }

    /// The options in the given arguments, allowing named boolean flags.
    fn parse_with_flags(arguments: &[String], known_flags: &[&str]) -> Result<Self, String> {
        let mut values = BTreeMap::new();
        let mut flags = BTreeSet::new();
        let mut index = 0;
        while index < arguments.len() {
            let argument = &arguments[index];
            let Some(name) = argument.strip_prefix("--") else {
                return Err(format!("'{argument}' is not an option"));
            };
            if let Some((name, value)) = name.split_once('=') {
                if known_flags.contains(&name) && value == "true" {
                    flags.insert(name.to_owned());
                } else {
                    values.insert(name.to_owned(), value.to_owned());
                }
                index += 1;
                continue;
            }
            if known_flags.contains(&name) {
                flags.insert(name.to_owned());
                index += 1;
                continue;
            }
            let Some(value) = arguments.get(index + 1) else {
                return Err(format!("the option '--{name}' has no value"));
            };
            values.insert(name.to_owned(), value.clone());
            index += 2;
        }
        Ok(Self { values, flags })
    }

    /// Whether a boolean flag was passed.
    fn has_flag(&self, name: &str) -> bool {
        self.flags.contains(name)
    }

    /// The value of one option.
    fn value(&self, name: &str) -> Option<&str> {
        self.values.get(name).map(String::as_str)
    }

    /// The value of one option, or the given fallback.
    fn value_or(&self, name: &str, fallback: &str) -> String {
        self.value(name).unwrap_or(fallback).to_owned()
    }

    /// The value of one option, parsed as a number.
    fn number(&self, name: &str, fallback: u64) -> Result<u64, String> {
        match self.value(name) {
            None => Ok(fallback),
            Some(text) => text
                .parse::<u64>()
                .map_err(|_| format!("the option '--{name}' wants a number, got '{text}'")),
        }
    }
}

/// Print the tool's usage.
fn print_usage() {
    eprintln!(
        "\
{TOOL}: the validation gate, the logits replay and the shadow timing.

usage:
  {TOOL} gate --operator <name> --candidate <program> [--worker <path>]
               [--timeout-ms <n>] [--seed <n>] [--reference <path>]
  {TOOL} kernels [--kernel <name|all>] [--list] [--negative-control]
  {TOOL} replay --baseline <path> --candidate <path>
  {TOOL} replay --make <path> --model <name> [--steps <n>] [--vocabulary <n>]
  {TOOL} shadow --baseline <path> --candidate <path>
  {TOOL} worker
  {TOOL} programs

The gate prints its verdict as JSON and exits non-zero when the candidate
failed. The replay and the shadow entries print their comparison as JSON and
exit non-zero when the comparison failed."
    );
}

/// The report the gate prints.
#[derive(Debug, Clone, Serialize, Deserialize)]
struct GateReport {
    /// The candidate the verdict is about.
    candidate: String,
    /// Whether the candidate passed.
    passed: bool,
    /// The operator the gate ran over.
    operator: String,
    /// How many cases the gate ran.
    cases: usize,
    /// How many cases failed.
    failed_cases: usize,
    /// The failures, one per line of text.
    failures: Vec<String>,
}

/// Run the shipped Metal kernel verification suite.
fn run_kernels(options: &Options) -> Result<bool, String> {
    if options.has_flag("list") {
        println!(
            "{}",
            serde_json::to_string_pretty(&kernels::KERNEL_SUITES)
                .map_err(|error| error.to_string())?
        );
        return Ok(true);
    }

    let kernel_spec = options.value_or("kernel", "all");
    let suites = kernels::resolve_suites(&kernel_spec)?;
    let negative_control = options.has_flag("negative-control");
    let report = kernels::run_suites(&suites, negative_control)?;
    println!(
        "{}",
        serde_json::to_string_pretty(&report).map_err(|error| error.to_string())?
    );
    Ok(report.passed)
}

/// Run the gate over a candidate.
fn run_gate(options: &Options) -> Result<bool, String> {
    let operator = operator_named(&options.value_or("operator", "scale_add"))?;
    let program_name = options.value_or("candidate", "scale_add");
    let program = HostProgram::from_name(&program_name).ok_or_else(|| {
        format!("no host program named '{program_name}'; run '{TOOL} programs' for the list")
    })?;

    // Without an explicit worker the tool drives itself: it serves the gate
    // protocol through its own `worker` entry.
    let worker = match options.value("worker") {
        Some(path) => WorkerProgram::new(path.to_owned()),
        None => {
            let executable = std::env::current_exe()
                .map_err(|error| format!("could not find this tool: {error}"))?;
            WorkerProgram::with_args(executable, vec!["worker".to_owned()])
        }
    };
    let timeout = Duration::from_millis(options.number("timeout-ms", 30_000)?);
    let seed = options.number("seed", 0x5EED)?;

    let profile = OperatorProfile::for_operator(operator);
    let reference = match options.value("reference") {
        Some(path) => {
            let json = std::fs::read_to_string(path)
                .map_err(|error| format!("could not read the reference '{path}': {error}"))?;
            FrozenReference::from_json(&json)
                .map_err(|error| format!("the reference '{path}' could not be read: {error}"))?
        }
        None => FrozenReference::freeze_from_cases(&profile, &CaseGenerator::new(seed), 1),
    };

    let candidate = CandidateProgram::new(program.name(), program.name(), program.source_digest());
    let runner = GateRunner::new(worker, timeout, profile, reference);
    let verdict = runner.run(&candidate);

    let report = GateReport {
        candidate: verdict.candidate.clone(),
        passed: verdict.is_pass(),
        operator: operator.name().to_owned(),
        cases: verdict.stages.iter().map(|stage| stage.cases).sum(),
        failed_cases: verdict.failures.len(),
        failures: verdict
            .failures
            .iter()
            .map(|failure| failure.to_string())
            .collect(),
    };
    println!(
        "{}",
        serde_json::to_string_pretty(&report).map_err(|error| error.to_string())?
    );
    Ok(verdict.is_pass())
}

/// The report the replay prints.
#[derive(Debug, Clone, Serialize, Deserialize)]
struct ReplayReport {
    /// Whether the two sequences agree.
    passed: bool,
    /// How many steps were compared.
    steps: usize,
    /// How many steps took the same token.
    token_agreements: usize,
    /// The first step the two sequences disagreed at.
    first_divergence: Option<usize>,
    /// The largest absolute error over the sequence.
    max_abs: f32,
    /// The largest relative error over the sequence.
    max_rel: f32,
}

/// Compare two replayed sequences, or write one.
fn run_replay(options: &Options) -> Result<bool, String> {
    if let Some(path) = options.value("make") {
        let model_name = options.value_or("model", "reference");
        let steps = options.number("steps", 8)? as usize;
        let vocabulary = options.number("vocabulary", 32)? as usize;
        let tokens: Vec<u32> = (0..steps).map(|index| (index as u32 + 1) * 11).collect();
        let trace = match model_name.as_str() {
            "reference" => replay(&ReplayModel::reference(vocabulary), &tokens),
            "diverging" => replay(&ReplayModel::diverging_at(vocabulary, steps / 2), &tokens),
            other => return Err(format!("no replay model named '{other}'")),
        };
        let json = serde_json::to_string_pretty(&trace).map_err(|error| error.to_string())?;
        std::fs::write(path, json).map_err(|error| format!("could not write '{path}': {error}"))?;
        println!("{{\"written\": \"{path}\", \"steps\": {steps}}}");
        return Ok(true);
    }

    let baseline = read_trace(
        options
            .value("baseline")
            .ok_or("the replay needs a baseline")?,
    )?;
    let candidate = read_trace(
        options
            .value("candidate")
            .ok_or("the replay needs a candidate")?,
    )?;

    let comparison = compare_traces(
        &baseline,
        &candidate,
        Threshold::new(1.0e-3, 1.0e-3),
        NumericPolicy::strict(),
    );
    let report = ReplayReport {
        passed: comparison.is_pass(),
        steps: comparison.steps_compared,
        token_agreements: comparison.token_agreements,
        first_divergence: comparison.first_divergence,
        max_abs: comparison.max_abs,
        max_rel: comparison.max_rel,
    };
    println!(
        "{}",
        serde_json::to_string_pretty(&report).map_err(|error| error.to_string())?
    );
    Ok(comparison.is_pass())
}

/// The measurement one side of a shadow comparison holds.
#[derive(Debug, Clone, Serialize, Deserialize)]
struct ShadowMeasurement {
    /// How long the first token took, in milliseconds.
    pub ttft_ms: f64,
    /// How many tokens were produced.
    pub tokens: u64,
    /// How long the run took, in milliseconds.
    pub elapsed_ms: f64,
}

/// Compare two shadow A/B measurements.
fn run_shadow(options: &Options) -> Result<bool, String> {
    let baseline = read_measurement(
        options
            .value("baseline")
            .ok_or("the shadow comparison needs a baseline")?,
    )?;
    let candidate = read_measurement(
        options
            .value("candidate")
            .ok_or("the shadow comparison needs a candidate")?,
    )?;

    let outcome = ShadowOutcome {
        baseline_ttft: Duration::from_secs_f64(baseline.ttft_ms / 1000.0),
        candidate_ttft: Duration::from_secs_f64(candidate.ttft_ms / 1000.0),
        baseline_throughput: Throughput::new(
            baseline.tokens,
            Duration::from_secs_f64(baseline.elapsed_ms / 1000.0),
        ),
        candidate_throughput: Throughput::new(
            candidate.tokens,
            Duration::from_secs_f64(candidate.elapsed_ms / 1000.0),
        ),
    };

    let report = serde_json::json!({
        "regression": outcome.is_regression(),
        "baseline_ttft_ms": baseline.ttft_ms,
        "candidate_ttft_ms": candidate.ttft_ms,
        "ttft_regression": outcome.ttft_regression(),
        "baseline_tokens_per_second": outcome.baseline_throughput.tokens_per_second(),
        "candidate_tokens_per_second": outcome.candidate_throughput.tokens_per_second(),
        "throughput_regression": outcome.throughput_regression(),
    });
    println!(
        "{}",
        serde_json::to_string_pretty(&report).map_err(|error| error.to_string())?
    );
    Ok(!outcome.is_regression())
}

/// Serve one gate request.
fn run_worker() -> Result<bool, String> {
    let status = metal::validation::worker::run_from_args();
    Ok(status == 0)
}

/// List the host programs and their source digests.
fn run_programs() -> Result<bool, String> {
    let programs: Vec<serde_json::Value> = HostProgram::ALL
        .iter()
        .map(|program| {
            serde_json::json!({
                "name": program.name(),
                "source_digest": program.source_digest(),
            })
        })
        .collect();
    println!(
        "{}",
        serde_json::to_string_pretty(&programs).map_err(|error| error.to_string())?
    );
    Ok(true)
}

/// The operator with the given name.
fn operator_named(name: &str) -> Result<Operator, String> {
    Operator::ALL
        .into_iter()
        .find(|operator| operator.name() == name)
        .ok_or_else(|| {
            format!(
                "no operator named '{name}'; the known operators are {}",
                Operator::ALL
                    .iter()
                    .map(|operator| operator.name())
                    .collect::<Vec<_>>()
                    .join(", ")
            )
        })
}

/// Read a replayed sequence from a file.
fn read_trace(path: &str) -> Result<ReplayTrace, String> {
    let json = std::fs::read_to_string(path)
        .map_err(|error| format!("could not read '{path}': {error}"))?;
    serde_json::from_str(&json).map_err(|error| format!("'{path}' is not a replay trace: {error}"))
}

/// Read a shadow measurement from a file.
fn read_measurement(path: &str) -> Result<ShadowMeasurement, String> {
    let json = std::fs::read_to_string(path)
        .map_err(|error| format!("could not read '{path}': {error}"))?;
    serde_json::from_str(&json)
        .map_err(|error| format!("'{path}' is not a shadow measurement: {error}"))
}
