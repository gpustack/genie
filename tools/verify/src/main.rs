//! Shipped Metal kernel verification tool (`genie-verify`).
//!
//! Opens the real Apple Silicon Metal device against the shipped embedded
//! `.metallib` archives and verifies each hot-path kernel family against an
//! independent CPU reference across canonical and tail shapes, including
//! `--negative-control` perturbation rejection.
//!
//! Every command prints one JSON object (or array) to stdout and exits zero on
//! pass, one on verification failure, and two on CLI usage errors.

mod kernels;

use std::collections::{BTreeMap, BTreeSet};
use std::process::ExitCode;

/// The name the tool prints in its usage.
const TOOL: &str = "genie-verify";

fn main() -> ExitCode {
    let arguments: Vec<String> = std::env::args().skip(1).collect();
    let Some(command) = arguments.first() else {
        print_usage();
        return ExitCode::from(2);
    };

    let (command, arg_slice) = if command.starts_with("--") {
        ("kernels", arguments.as_slice())
    } else {
        (command.as_str(), &arguments[1..])
    };

    if matches!(command, "help" | "--help" | "-h") {
        print_usage();
        return ExitCode::SUCCESS;
    }

    if command != "kernels" {
        eprintln!("{TOOL}: unknown command '{command}'");
        print_usage();
        return ExitCode::from(2);
    }

    let options = match Options::parse_with_flags(arg_slice, &["list", "negative-control"]) {
        Ok(options) => options,
        Err(message) => {
            eprintln!("{TOOL}: {message}");
            return ExitCode::from(2);
        }
    };

    match run_kernels(&options) {
        Ok(true) => ExitCode::SUCCESS,
        Ok(false) => ExitCode::FAILURE,
        Err(message) => {
            eprintln!("{TOOL}: {message}");
            ExitCode::from(2)
        }
    }
}

/// The parsed command-line options.
struct Options {
    values: BTreeMap<String, String>,
    flags: BTreeSet<String>,
}

impl Options {
    /// Parse `--key value` / `--key=value` options and named boolean flags.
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

    fn has_flag(&self, name: &str) -> bool {
        self.flags.contains(name)
    }

    fn value(&self, name: &str) -> Option<&str> {
        self.values.get(name).map(String::as_str)
    }

    fn value_or(&self, name: &str, fallback: &str) -> String {
        self.value(name).unwrap_or(fallback).to_owned()
    }
}

/// Print the tool's usage.
fn print_usage() {
    eprintln!(
        "\
{TOOL}: verify Genie's shipped Metal kernels on Apple Silicon GPUs.

usage:
  {TOOL} kernels [--kernel <name[,name...]|all>] [--list] [--negative-control]
  {TOOL} help

Options:
  --kernel <spec>     Comma-separated suite names or 'all' (default: all)
  --list              Print all registered kernel verification suites as JSON
  --negative-control  Inject a controlled perturbation to verify failure rejection

Prints a JSON report to stdout and exits 0 on pass, 1 on failure, 2 on usage error."
    );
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
