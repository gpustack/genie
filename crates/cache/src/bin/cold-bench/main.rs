//! The cold-read measurement harness's entry point.
//!
//! It materialises payloads at the tier's own record format, measures the
//! read patterns the specification names, and writes one JSON report per read
//! method.
//!
//! The entry is off by default: it runs when it is asked for and never as
//! part of anything else.
//!
//! **The mapped method.** The mapped read needs a reader that may map a file,
//! and the library may not have one: the library forbids `unsafe` and takes
//! no dependency. So the mapped reader lives in this bin target, and the
//! `cold-bench` feature is what brings it in. A build with the feature
//! measures both methods; a build without it measures the direct one and
//! says in its report that the mapped one was not possible here.
//!
//! ```text
//! cold-bench --root <dir> --output <dir> \
//!            --page-size <n> --page-bytes <n> \
//!            --snapshot-convolution-bytes <n> --snapshot-recurrent-bytes <n> \
//!            [--tier <label>:<bytes>]... [--runs <n>] [--min-tokens <n>] \
//!            [--entry-tokens <n>] [--purge <command>] \
//!            [--allow-page-cache | --nocache-ext]
//! ```

mod harness;
mod sys;

#[cfg(feature = "cold-bench")]
mod mapped;

use std::collections::BTreeMap;
use std::fs;
use std::path::PathBuf;
use std::process::ExitCode;

use harness::{measure, DirectReader, Options, PayloadReader, Report, TierSpec, Verdict};
use sys::NocacheMode;

#[cfg(feature = "cold-bench")]
use mapped::MappedReader;

/// How a reader is built, when this build has one.
type ReaderBuilder = Box<dyn FnOnce() -> Box<dyn PayloadReader>>;

/// The methods this build can measure.
///
/// `direct` runs first and `mapped` runs last, each on its own per-method
/// directory (`root/<method>`), so `mmap` page faults never warm UBC for
/// `DirectReader`.
fn methods(nocache_mode: NocacheMode) -> Vec<(&'static str, Option<ReaderBuilder>, &'static str)> {
    let mut methods: Vec<(&'static str, Option<ReaderBuilder>, &'static str)> = vec![(
        "direct",
        Some(Box::new(move || {
            Box::new(DirectReader::with_nocache_mode(nocache_mode))
        })),
        "",
    )];
    #[cfg(feature = "cold-bench")]
    methods.push(("mapped", Some(Box::new(|| Box::new(MappedReader))), ""));
    #[cfg(not(feature = "cold-bench"))]
    methods.push((
        "mapped",
        None,
        "this build has no mapped reader: the cold-bench feature is what brings one in, \
         and it was not enabled",
    ));
    methods
}

/// The tiers the harness measures when the caller names none.
const DEFAULT_TIERS: &[(&str, u64)] = &[("1GiB", 1 << 30), ("8GiB", 8 << 30), ("32GiB", 32 << 30)];

/// The command that drops the page cache, when the caller names none.
const DEFAULT_PURGE: &str = "sudo -n /usr/sbin/purge";

#[derive(Debug)]
enum CliAction {
    Help,
    Run {
        output: PathBuf,
        options: Options,
        tiers: Vec<TierSpec>,
    },
}

fn main() -> ExitCode {
    match run() {
        Ok(status) => status,
        Err(error) => {
            eprintln!("cold-bench: {error}");
            ExitCode::from(2)
        }
    }
}

/// Parse CLI arguments into an action.
fn parse_cli_args(arguments: &[String]) -> Result<CliAction, String> {
    if arguments
        .iter()
        .any(|argument| argument == "--help" || argument == "-h")
    {
        return Ok(CliAction::Help);
    }

    let mut named: BTreeMap<String, String> = BTreeMap::new();
    let mut tiers: Vec<TierSpec> = Vec::new();
    let mut allow_page_cache = false;
    let mut nocache_ext = false;
    let mut index = 0usize;
    while index < arguments.len() {
        let flag = arguments[index].as_str();
        match flag {
            "--allow-page-cache" => {
                allow_page_cache = true;
                index += 1;
                continue;
            }
            "--nocache-ext" => {
                nocache_ext = true;
                index += 1;
                continue;
            }
            _ => {}
        }
        let value = arguments
            .get(index + 1)
            .ok_or_else(|| format!("{flag} needs a value"))?;
        match flag {
            "--root" => {
                named.insert("root".to_owned(), value.clone());
            }
            "--output" => {
                named.insert("output".to_owned(), value.clone());
            }
            "--page-size" => {
                named.insert("page-size".to_owned(), value.clone());
            }
            "--page-bytes" => {
                named.insert("page-bytes".to_owned(), value.clone());
            }
            "--snapshot-convolution-bytes" => {
                named.insert("snapshot-convolution-bytes".to_owned(), value.clone());
            }
            "--snapshot-recurrent-bytes" => {
                named.insert("snapshot-recurrent-bytes".to_owned(), value.clone());
            }
            "--runs" => {
                named.insert("runs".to_owned(), value.clone());
            }
            "--min-tokens" => {
                named.insert("min-tokens".to_owned(), value.clone());
            }
            "--entry-tokens" => {
                named.insert("entry-tokens".to_owned(), value.clone());
            }
            "--purge" => {
                named.insert("purge".to_owned(), value.clone());
            }
            "--tier" => {
                let (label, bytes) = value
                    .split_once(':')
                    .ok_or_else(|| format!("--tier wants <label>:<bytes>, got {value}"))?;
                tiers.push(TierSpec {
                    label: label.to_owned(),
                    capacity_bytes: parse_bytes(bytes)?,
                });
            }
            other => return Err(format!("{other} is not a flag this harness knows")),
        }
        index += 2;
    }

    if allow_page_cache && nocache_ext {
        return Err("--allow-page-cache and --nocache-ext cannot be combined".to_owned());
    }
    let nocache_mode = if allow_page_cache {
        NocacheMode::AllowPageCache
    } else if nocache_ext {
        NocacheMode::NoCacheExt
    } else {
        NocacheMode::NoCache
    };

    let root = PathBuf::from(required(&named, "root")?);
    let output = PathBuf::from(required(&named, "output")?);
    let min_tokens = named
        .get("min-tokens")
        .map(|value| value.parse::<usize>())
        .transpose()
        .map_err(|_| "--min-tokens wants a number".to_string())?
        .unwrap_or(cache::cold::MIN_RESTORE_TOKENS);
    let options = Options {
        root,
        runs: named
            .get("runs")
            .map(|value| value.parse::<usize>())
            .transpose()
            .map_err(|_| "--runs wants a number".to_string())?
            .unwrap_or(5)
            .max(1),
        page_bytes: parse_bytes(&required(&named, "page-bytes")?)? as usize,
        page_size: required(&named, "page-size")?
            .parse::<usize>()
            .map_err(|_| "--page-size wants a number".to_string())?,
        entry_tokens: named
            .get("entry-tokens")
            .map(|value| value.parse::<usize>())
            .transpose()
            .map_err(|_| "--entry-tokens wants a number".to_string())?
            .unwrap_or(min_tokens),
        snapshot_convolution_bytes: parse_bytes(&required(&named, "snapshot-convolution-bytes")?)?
            as usize,
        snapshot_recurrent_bytes: parse_bytes(&required(&named, "snapshot-recurrent-bytes")?)?
            as usize,
        min_tokens,
        purge: named
            .get("purge")
            .cloned()
            .unwrap_or_else(|| DEFAULT_PURGE.to_owned()),
        nocache_mode,
    };

    if tiers.is_empty() {
        tiers = DEFAULT_TIERS
            .iter()
            .map(|(label, bytes)| TierSpec {
                label: (*label).to_owned(),
                capacity_bytes: *bytes,
            })
            .collect();
    }

    Ok(CliAction::Run {
        output,
        options,
        tiers,
    })
}

/// Run the harness.
fn run() -> Result<ExitCode, String> {
    let arguments: Vec<String> = std::env::args().skip(1).collect();
    let (output, options, tiers) = match parse_cli_args(&arguments)? {
        CliAction::Help => {
            print_help();
            return Ok(ExitCode::SUCCESS);
        }
        CliAction::Run {
            output,
            options,
            tiers,
        } => (output, options, tiers),
    };

    fs::create_dir_all(&output).map_err(|error| format!("the output directory: {error}"))?;
    fs::create_dir_all(&options.root).map_err(|error| format!("the tier's root: {error}"))?;

    let mut exit = ExitCode::SUCCESS;
    for (name, build, reason) in methods(options.nocache_mode) {
        let report = match build {
            None => Report::unavailable(name, reason, options.nocache_mode),
            Some(build) => {
                let mut reader = build();
                // Each method measures a tier of its own. A tier at capacity
                // holds what the previous method wrote, and the next method
                // would find the quota spent.
                let mut options = options.clone();
                options.root = options.root.join(name);
                measure(&mut *reader, &options, &tiers)
            }
        };
        let path = output.join(format!("cold-read.{}.json", report.method));
        fs::write(&path, report.to_json())
            .map_err(|error| format!("the report at {}: {error}", path.display()))?;

        println!(
            "{} {} — {}",
            report.method,
            report.verdict.name(),
            path.display()
        );
        if !report.reason.is_empty() {
            println!("  {}", report.reason);
        }
        for tier in &report.tiers {
            for case in &tier.cases {
                println!(
                    "  {} {} {}: {}",
                    tier.label,
                    case.case,
                    case.verdict.name(),
                    case.note
                );
            }
        }
        if report.verdict != Verdict::Measured {
            exit = ExitCode::FAILURE;
        }
    }

    Ok(exit)
}

/// A named argument the harness cannot do without.
fn required(named: &BTreeMap<String, String>, name: &str) -> Result<String, String> {
    named
        .get(name)
        .cloned()
        .ok_or_else(|| format!("--{name} is required"))
}

/// A byte count, with the suffixes the sizes are written in.
fn parse_bytes(value: &str) -> Result<u64, String> {
    let trimmed = value.trim();
    let (number, scale) = match trimmed.chars().last() {
        Some('k') | Some('K') => (&trimmed[..trimmed.len() - 1], 1u64 << 10),
        Some('m') | Some('M') => (&trimmed[..trimmed.len() - 1], 1u64 << 20),
        Some('g') | Some('G') => (&trimmed[..trimmed.len() - 1], 1u64 << 30),
        Some('t') | Some('T') => (&trimmed[..trimmed.len() - 1], 1u64 << 40),
        _ => (trimmed, 1),
    };
    let number: u64 = number
        .trim()
        .parse()
        .map_err(|_| format!("{value} is not a byte count"))?;
    Ok(number.saturating_mul(scale))
}

/// What the harness accepts.
fn print_help() {
    println!(
        "cold-bench — the cold-read measurement harness

  --root <dir>                        the directory the tier owns
  --output <dir>                      where the report is written
  --page-size <n>                     the tokens one page covers
  --page-bytes <n>                    the bytes one page holds
  --snapshot-convolution-bytes <n>    the bytes the convolution state holds
  --snapshot-recurrent-bytes <n>      the bytes the recurrent state holds
  --tier <label>:<bytes>              a tier's disk capacity; repeatable.
                                      The tier is filled with as many entries
                                      as it holds.
  --entry-tokens <n>                  the tokens one entry holds
                                      (default: the tier's minimum depth)
  --runs <n>                          how many times each case runs (default 5)
  --min-tokens <n>                    the fewest tokens a restore point may have
  --purge <command>                   the command that drops the page cache
                                      (default: sudo -n /usr/sbin/purge)
  --allow-page-cache                  disable macOS F_NOCACHE on ColdTier and
                                      DirectReader (for warm-UBC A/B runs)
  --nocache-ext                       use macOS F_NOCACHE_EXT (112) instead
                                      of F_NOCACHE (48)

  Sizes accept K, M, G and T suffixes. The exit status is the verdict.
  By default on macOS, ColdTier and DirectReader apply F_NOCACHE so unprivileged
  runs stay cold in UBC (verified via mmap + mincore); pass --allow-page-cache
  to compare against standard OS page caching."
    );
}

#[cfg(test)]
mod tests {
    use super::{parse_cli_args, CliAction};
    use crate::sys::NocacheMode;

    fn base_args() -> Vec<String> {
        [
            "--root",
            "/tmp/cold-bench-root",
            "--output",
            "/tmp/cold-bench-out",
            "--page-size",
            "32",
            "--page-bytes",
            "4096",
            "--snapshot-convolution-bytes",
            "512",
            "--snapshot-recurrent-bytes",
            "1024",
        ]
        .into_iter()
        .map(str::to_owned)
        .collect()
    }

    #[test]
    fn cli_defaults_to_nocache_and_parses_opt_out_flags() {
        let CliAction::Run { options, .. } = parse_cli_args(&base_args()).expect("default args")
        else {
            panic!("expected Run");
        };
        assert_eq!(options.nocache_mode, NocacheMode::NoCache);

        let mut allow = base_args();
        allow.push("--allow-page-cache".to_owned());
        let CliAction::Run { options, .. } = parse_cli_args(&allow).expect("allow-page-cache")
        else {
            panic!("expected Run");
        };
        assert_eq!(options.nocache_mode, NocacheMode::AllowPageCache);

        let mut ext = base_args();
        ext.push("--nocache-ext".to_owned());
        let CliAction::Run { options, .. } = parse_cli_args(&ext).expect("nocache-ext") else {
            panic!("expected Run");
        };
        assert_eq!(options.nocache_mode, NocacheMode::NoCacheExt);

        let mut conflict = base_args();
        conflict.push("--allow-page-cache".to_owned());
        conflict.push("--nocache-ext".to_owned());
        assert!(parse_cli_args(&conflict).is_err());
    }
}
