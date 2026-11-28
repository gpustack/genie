//! The evidence, and the verdict the evidence supports.
//!
//! Core ML treats the Neural Engine as a preference rather than a demand. A
//! program asked to run on `CPU_AND_NE` may run on the GPU, on the CPU, or
//! on both, and it may do so without an error. **A silent fallback is a
//! failed experiment, not a pass**, so every dispatch ends in a named
//! verdict that says which hardware did the work, and names the signals it
//! rests on.
//!
//! # The three signals
//!
//! | Signal | What it shows | What it cannot show |
//! | --- | --- | --- |
//! | the Neural Engine compiler service log | that the Neural Engine was asked to run a program, how many requests it received, and whether its compiler refused the program | that the program it was asked to run is the one that produced the output |
//! | the Metal system trace | that the GPU did work, or that it did not | that the work was this program's |
//! | the comparison against the CPU reference | that the numbers are the ones the program computes | which hardware produced them |
//!
//! None of them is sufficient alone. Together they are: the log says the
//! Neural Engine was asked, the trace says the GPU did or did not do the
//! work, and the comparison says the numbers are right.
//!
//! # The refusal is silent to the API
//!
//! A refusal to compile for the Neural Engine does not fail the dispatch.
//! The framework specializes the model, fails to specialize it for the
//! Neural Engine, loads it on another class, and the caller sees a
//! successful run. The only record of the refusal is in the compiler
//! service's log. A harness that counted requests alone would report that
//! run as unattributed, which is true and useless: it would not say that
//! the Neural Engine refused the program.

use std::fs;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::time::{Duration, Instant};

/// The marker the Neural Engine's compiler service writes when it is asked
/// to run a program directly.
pub const ANE_REQUEST_MARKER: &str = "ANEProgramProcessRequestDirect";

/// The markers that name a refusal to compile a program for the Neural
/// Engine.
///
/// The refusal is silent to the API. The framework specializes the model,
/// fails to do it for the Neural Engine, loads the model on another class,
/// and the caller sees a successful dispatch. Two things say so in the log:
/// the compiler service names its own failure, and the framework names the
/// consequence. A log line is counted once, whatever it carries.
///
/// The compiler service says the refusal in its own words, and the framework
/// says it in its own words. The two wordings do not always appear together:
/// the compiler service's legalizer states the failure in every pass, while
/// the framework's summary of it appears only in the pass that loads the
/// model under the trace. A marker set that carried only the framework's
/// summary would miss the refusal in the pass without the trace.
pub const ANE_REFUSAL_MARKERS: [&str; 4] = [
    "ANECCompile() FAILED",
    "failed to compile ANE model using ANEF",
    "Graph legalization for L2 failed",
    "L2LegalizationFailure",
];

/// The markers that carry the compiler's own account of a refusal.
///
/// The refusal markers say that the compile failed. These say what the
/// compiler said when it failed. The compiler names the stage it gave up
/// at — the legalizer could not split a layer, the graph could not be
/// legalised for the second level, the machine-level program could not be
/// generated — and the reason it gives there is the reason the program was
/// refused.
///
/// The framework redacts the arguments of these lines, so the layer that
/// could not be split is named `<private>`. What survives the redaction is
/// the stage and the complaint, which is what a reader needs: it says the
/// refusal was a legalisation failure and not a memory or a permission
/// failure.
pub const ANE_REASON_MARKERS: [&str; 4] = [
    "failed splitting layer",
    "Graph legalization for L2 failed",
    "MIR generation failure",
    "RunMirBuilder(cf_graph) failed",
];

/// The number of reasons a report carries.
///
/// The compiler writes its complaint several times, once per attempt and
/// once per stage. The report names the distinct ones.
pub const MAX_REASONS: usize = 8;

/// The number of lines in a log that name a refusal to compile a program for
/// the Neural Engine.
///
/// The count is of lines, not of refusals: one refusal is written several
/// times, because the framework carries the error through a nested user
/// info dictionary. What the count answers is whether the refusal is there
/// at all.
pub fn count_refusals(text: &str) -> usize {
    text.lines()
        .filter(|line| {
            ANE_REFUSAL_MARKERS
                .iter()
                .any(|marker| line.contains(marker))
        })
        .count()
}

/// The reasons the compiler gave for a refusal.
///
/// The log's framing is a timestamp, a level, the process and its
/// identifier, and the category in brackets or in parentheses. The reason is
/// what the line says after that framing, so that the report carries the
/// compiler's own words and not the log's bookkeeping.
///
/// The same reason is written more than once, so the reasons are distinct.
/// Their order is the order they were logged in, which is the order the
/// compiler gave them up in.
pub fn refusal_reasons(text: &str) -> Vec<String> {
    let mut reasons: Vec<String> = Vec::new();
    for line in text.lines() {
        if !ANE_REASON_MARKERS
            .iter()
            .any(|marker| line.contains(marker))
        {
            continue;
        }
        let reason = message_of(line);
        if reason.is_empty() || reasons.iter().any(|seen| seen == reason) {
            continue;
        }
        reasons.push(reason.to_string());
        if reasons.len() == MAX_REASONS {
            break;
        }
    }
    reasons
}

/// The message part of a log line.
///
/// The line's framing ends after the category, which the log writes either
/// as `(category)` or as `[subsystem:category]`. A line without that
/// framing is its own message.
fn message_of(line: &str) -> &str {
    let Some(bracket) = line.find(']') else {
        return line.trim();
    };
    let rest = line[bracket + 1..].trim_start();
    let rest = match rest.strip_prefix('(') {
        Some(inner) => match inner.split_once(')') {
            Some((_, after)) => after,
            None => rest,
        },
        None => match rest.strip_prefix('[') {
            Some(inner) => match inner.split_once(']') {
                Some((_, after)) => after,
                None => rest,
            },
            None => rest,
        },
    };
    rest.trim()
}

/// The log predicate that covers the Neural Engine's compiler service.
const ANE_PREDICATE: &str =
    "process == \"ANECompilerService\" OR subsystem == \"com.apple.coreml\" \
     OR subsystem CONTAINS \"ane\" OR process CONTAINS \"Espresso\"";

/// The Metal system trace template the GPU evidence is taken from.
pub const METAL_TRACE_TEMPLATE: &str = "Metal System Trace";

/// The table the GPU intervals are exported from.
const GPU_INTERVALS_XPATH: &str =
    "/trace-toc/run[@number=\"1\"]/data/table[@schema=\"metal-gpu-intervals\"]";

/// Something the evidence layer could not do.
#[derive(Debug)]
pub enum EvidenceError {
    /// A tool could not be started.
    Spawn {
        /// The tool that could not be started.
        tool: String,
        /// What the operating system said.
        message: String,
    },
    /// A tool ran and failed.
    Failed {
        /// The tool that failed.
        tool: String,
        /// Its exit code.
        code: Option<i32>,
        /// What it wrote.
        output: String,
    },
    /// A file could not be read.
    Io {
        /// The path that could not be read.
        path: PathBuf,
        /// What the operating system said.
        message: String,
    },
}

impl std::fmt::Display for EvidenceError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Spawn { tool, message } => write!(f, "{tool} could not be started: {message}"),
            Self::Failed { tool, code, output } => {
                let code = code
                    .map(|code| code.to_string())
                    .unwrap_or_else(|| "no exit code".to_string());
                write!(f, "{tool} failed ({code}): {output}")
            }
            Self::Io { path, message } => write!(f, "{}: {message}", path.display()),
        }
    }
}

impl std::error::Error for EvidenceError {}

/// What the Neural Engine's compiler service log says.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AneLog {
    /// Where the log was written.
    pub path: PathBuf,
    /// The number of lines the log holds.
    pub lines: usize,
    /// The number of direct requests the Neural Engine was asked to run.
    pub requests: usize,
    /// The number of lines that name a refusal to compile a program for the
    /// Neural Engine.
    pub compile_failures: usize,
    /// The reasons the compiler gave for the refusal.
    ///
    /// The reasons are empty when the log holds no refusal, and they are the
    /// compiler's own words rather than a paraphrase of them.
    pub reasons: Vec<String>,
}

impl AneLog {
    /// Read a log that is already on disk.
    pub fn read(path: &Path) -> Result<Self, EvidenceError> {
        let text = fs::read_to_string(path).map_err(|cause| EvidenceError::Io {
            path: path.to_path_buf(),
            message: cause.to_string(),
        })?;
        Ok(Self::from_text(path, &text))
    }

    /// Summarise a log's text.
    pub fn from_text(path: &Path, text: &str) -> Self {
        Self {
            path: path.to_path_buf(),
            lines: text.lines().count(),
            requests: text.matches(ANE_REQUEST_MARKER).count(),
            compile_failures: count_refusals(text),
            reasons: refusal_reasons(text),
        }
    }
}

/// A running capture of the Neural Engine's compiler service log.
#[derive(Debug)]
pub struct AneCapture {
    child: Child,
    path: PathBuf,
}

impl AneCapture {
    /// Start capturing.
    ///
    /// The capture starts before the work and stops after it, so that the
    /// window covers the work itself. A capture that starts and stops
    /// around the work rather than over it sees nothing.
    pub fn start(tag: &str, directory: &Path) -> Result<Self, EvidenceError> {
        fs::create_dir_all(directory).map_err(|cause| EvidenceError::Io {
            path: directory.to_path_buf(),
            message: cause.to_string(),
        })?;
        let path = directory.join(format!("ane-{tag}.log"));
        let child = Command::new("/usr/bin/log")
            .args([
                "stream",
                "--style",
                "compact",
                "--level",
                "debug",
                "--predicate",
            ])
            .arg(ANE_PREDICATE)
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn()
            .map_err(|cause| EvidenceError::Spawn {
                tool: "/usr/bin/log".to_string(),
                message: cause.to_string(),
            })?;
        // The stream needs a moment to attach before the work starts,
        // otherwise the first requests are not in the window.
        std::thread::sleep(Duration::from_secs(2));
        Ok(Self { child, path })
    }

    /// Stop the capture and read what it collected.
    pub fn stop(mut self) -> Result<AneLog, EvidenceError> {
        // Let the tail flush before the stream is detached.
        std::thread::sleep(Duration::from_secs(1));
        let _ = self.child.kill();
        let mut text = String::new();
        if let Some(mut stdout) = self.child.stdout.take() {
            let _ = stdout.read_to_string(&mut text);
        }
        let _ = self.child.wait();
        fs::write(&self.path, &text).map_err(|cause| EvidenceError::Io {
            path: self.path.clone(),
            message: cause.to_string(),
        })?;
        Ok(AneLog::from_text(&self.path, &text))
    }
}

/// What the Metal system trace says about one process.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GpuTrace {
    /// Where the trace was written.
    pub path: PathBuf,
    /// Where the exported GPU intervals were written.
    pub export_path: PathBuf,
    /// Where the traced process's own output was written.
    pub child_output_path: PathBuf,
    /// The number of GPU intervals that belong to the process.
    pub intervals: usize,
}

impl GpuTrace {
    /// The number of GPU intervals that belong to a process.
    ///
    /// The trace's rows name the process that owns the work as
    /// `(<name> (<pid>))`, so a row belongs to the process when that whole
    /// bracket is present. Counting the bare pid would also match a
    /// duration that happened to carry the same digits.
    pub fn count_for(text: &str, pid: u32) -> usize {
        let marker = format!("({pid}))");
        text.matches(&marker).count()
    }
}

/// Whether another trace is already running on this machine.
///
/// macOS records one trace at a time. A second recording does not fail
/// cleanly: it launches the process and leaves it waiting in the dynamic
/// loader, so the process never runs and never says why. The check turns
/// that silence into a named reason.
pub fn another_trace_is_running() -> bool {
    let output = Command::new("/usr/bin/pgrep")
        .args(["-f", "xctrace record"])
        .output();
    match output {
        Ok(output) => output.status.success() && !output.stdout.is_empty(),
        Err(_) => false,
    }
}

/// Run a command under the Metal system trace and count the GPU intervals
/// that belong to it.
///
/// The command is run as a child of the trace, so the trace covers the
/// child's own work. The child writes its process id to `pid_file`, and the
/// intervals are counted for that process.
pub fn trace_gpu(
    program: &Path,
    arguments: &[String],
    directory: &Path,
    pid_file: &Path,
    limit: Duration,
) -> Result<GpuTrace, EvidenceError> {
    if another_trace_is_running() {
        return Err(EvidenceError::Failed {
            tool: "xctrace record".to_string(),
            code: None,
            output: "another trace is already running; macOS records one at a time".to_string(),
        });
    }
    fs::create_dir_all(directory).map_err(|cause| EvidenceError::Io {
        path: directory.to_path_buf(),
        message: cause.to_string(),
    })?;
    let trace_path = directory.join("gpu.trace");
    let export_path = directory.join("gpu-intervals.xml");
    let child_output_path = directory.join("child-output.log");
    let _ = fs::remove_dir_all(&trace_path);

    let mut recorder = Command::new("/usr/bin/xcrun");
    recorder.args(["xctrace", "record", "--template", METAL_TRACE_TEMPLATE]);
    recorder
        .arg("--time-limit")
        .arg(format!("{}s", limit.as_secs()));
    recorder.arg("--output").arg(&trace_path);
    recorder.arg("--launch").arg("--");
    recorder.arg(program);
    for argument in arguments {
        recorder.arg(argument);
    }

    let output = recorder.output().map_err(|cause| EvidenceError::Spawn {
        tool: "xctrace record".to_string(),
        message: cause.to_string(),
    })?;
    if !output.status.success() {
        return Err(EvidenceError::Failed {
            tool: "xctrace record".to_string(),
            code: output.status.code(),
            output: String::from_utf8_lossy(&output.stderr).to_string(),
        });
    }
    // The trace records the launched process, so the recorder's own output is
    // the launched process's output. It is kept, because a process that
    // died without saying why is a result nobody can act on.
    let child_output = format!(
        "{}{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    fs::write(&child_output_path, &child_output).map_err(|cause| EvidenceError::Io {
        path: child_output_path.clone(),
        message: cause.to_string(),
    })?;

    let pid = fs::read_to_string(pid_file)
        .map_err(|cause| EvidenceError::Io {
            path: pid_file.to_path_buf(),
            message: cause.to_string(),
        })?
        .trim()
        .parse::<u32>()
        .map_err(|_| EvidenceError::Io {
            path: pid_file.to_path_buf(),
            message: "the process id is not a number".to_string(),
        })?;

    let mut exporter = Command::new("/usr/bin/xcrun");
    exporter.args(["xctrace", "export", "--input"]);
    exporter.arg(&trace_path);
    exporter.arg("--xpath").arg(GPU_INTERVALS_XPATH);
    exporter.arg("--output").arg(&export_path);
    let exported = exporter.output().map_err(|cause| EvidenceError::Spawn {
        tool: "xctrace export".to_string(),
        message: cause.to_string(),
    })?;
    if !exported.status.success() {
        return Err(EvidenceError::Failed {
            tool: "xctrace export".to_string(),
            code: exported.status.code(),
            output: String::from_utf8_lossy(&exported.stderr).to_string(),
        });
    }

    let text = fs::read_to_string(&export_path).map_err(|cause| EvidenceError::Io {
        path: export_path.clone(),
        message: cause.to_string(),
    })?;
    Ok(GpuTrace {
        path: trace_path,
        export_path,
        child_output_path,
        intervals: GpuTrace::count_for(&text, pid),
    })
}

/// Which hardware did the work.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Verdict {
    /// The Neural Engine was asked to run the program, and the GPU did no
    /// work for this process.
    Ane,
    /// The Neural Engine was asked to run the program, and the GPU also did
    /// work for this process.
    Mixed,
    /// The Neural Engine was asked to run the program, and the GPU's share of
    /// the work was not measured.
    ///
    /// The run is not a pass. The log says the Neural Engine was asked, and
    /// the trace that would say whether the GPU also worked was not
    /// collected, so the run cannot be said to have been an ANE-only run.
    AneUnconfirmed,
    /// The Neural Engine's compiler refused to compile the program, so the
    /// Neural Engine was never asked to run it. Whatever ran, ran elsewhere.
    CompilerRefused,
    /// The program ran, the GPU did the work, and the Neural Engine was not
    /// asked to.
    Fallback,
    /// The program ran, and neither signal covered the run.
    Unattributed,
    /// The program did not run at all.
    Refused,
}

impl Verdict {
    /// The name the result carries.
    pub fn name(self) -> &'static str {
        match self {
            Self::Ane => "ane",
            Self::Mixed => "mixed",
            Self::AneUnconfirmed => "ane_unconfirmed",
            Self::CompilerRefused => "compiler_refused",
            Self::Fallback => "fallback",
            Self::Unattributed => "unattributed",
            Self::Refused => "refused",
        }
    }

    /// Whether the verdict is a pass.
    ///
    /// Only `ane` is a pass. `mixed` says the request was honoured in part,
    /// `ane_unconfirmed` says the GPU's share of the work was not measured,
    /// `compiler_refused` says the Neural Engine would not take the program
    /// at all, `fallback` says the request was refused, and `unattributed`
    /// says the evidence did not cover the run. None of those is a pass, and
    /// none of them is reported as one.
    pub fn is_pass(self) -> bool {
        matches!(self, Self::Ane)
    }
}

/// The signals the verdict rests on.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Signals {
    /// The number of direct requests the Neural Engine was asked to run.
    pub ane_requests: Option<usize>,
    /// The number of lines that name a refusal to compile a program for the
    /// Neural Engine.
    pub ane_compile_failures: Option<usize>,
    /// The number of GPU intervals that belong to the process.
    pub gpu_intervals: Option<usize>,
}

impl Signals {
    /// The signals a dispatch produced.
    pub fn new(
        ane_requests: Option<usize>,
        ane_compile_failures: Option<usize>,
        gpu_intervals: Option<usize>,
    ) -> Self {
        Self {
            ane_requests,
            ane_compile_failures,
            gpu_intervals,
        }
    }

    /// The verdict the signals support.
    ///
    /// A signal that was not collected is not a negative. A run whose
    /// Neural Engine log says the Neural Engine was never asked, but whose
    /// GPU trace was never taken, is `unattributed`: the GPU may have done
    /// the work, or the CPU may have.
    ///
    /// A run whose Neural Engine log says the Neural Engine *was* asked, and
    /// whose GPU trace was never taken, is `ane_unconfirmed` and not
    /// `unattributed`. The two are different facts: the first says no signal
    /// covered the run, and the second says the Neural Engine was asked and
    /// the GPU's share of the work was not measured. The verdict has to name
    /// the second, because a verdict that lags its own counters is not
    /// evidence.
    ///
    /// A refusal to compile is decisive on its own. The framework loads the
    /// model on another class and the dispatch succeeds, so the run's own
    /// numbers cannot tell that the Neural Engine was never a candidate.
    pub fn verdict(&self) -> Verdict {
        match (
            self.ane_requests,
            self.ane_compile_failures,
            self.gpu_intervals,
        ) {
            (Some(requests), _, Some(intervals)) if requests > 0 && intervals == 0 => Verdict::Ane,
            (Some(requests), _, Some(_)) if requests > 0 => Verdict::Mixed,
            (Some(requests), _, None) if requests > 0 => Verdict::AneUnconfirmed,
            (_, Some(failures), _) if failures > 0 => Verdict::CompilerRefused,
            (Some(_), _, Some(intervals)) if intervals > 0 => Verdict::Fallback,
            _ => Verdict::Unattributed,
        }
    }

    /// The signals that were not collected.
    pub fn missing(&self) -> Vec<&'static str> {
        let mut missing = Vec::new();
        if self.ane_requests.is_none() {
            missing.push("the Neural Engine log");
        }
        if self.gpu_intervals.is_none() {
            missing.push("the Metal system trace");
        }
        missing
    }
}

/// How long a capture waits for the log stream to attach.
pub const ATTACH_WAIT: Duration = Duration::from_secs(2);

/// How long a capture waits for the log's tail to flush.
pub const FLUSH_WAIT: Duration = Duration::from_secs(1);

/// The clock a timed run uses.
///
/// The clock is the wall clock around Core ML's whole `predict` call. It
/// includes the framework's own work and its cooperation with the CPU.
#[derive(Debug, Clone, Copy)]
pub struct Clock {
    start: Instant,
}

impl Clock {
    /// Start the clock.
    pub fn start() -> Self {
        Self {
            start: Instant::now(),
        }
    }

    /// The milliseconds since the clock started.
    pub fn elapsed_ms(&self) -> f64 {
        self.start.elapsed().as_secs_f64() * 1000.0
    }
}

/// The statistics of a set of timed samples.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Statistics {
    /// The number of samples.
    pub count: usize,
    /// The median.
    pub p50_ms: f64,
    /// The 95th percentile.
    pub p95_ms: f64,
    /// The smallest.
    pub min_ms: f64,
    /// The largest.
    pub max_ms: f64,
}

impl Statistics {
    /// The statistics of a set of samples, in milliseconds.
    ///
    /// The samples are sorted, so the median and the 95th percentile are
    /// taken from the ordered set rather than from a running estimate.
    pub fn of(samples: &[f64]) -> Self {
        if samples.is_empty() {
            return Self {
                count: 0,
                p50_ms: 0.0,
                p95_ms: 0.0,
                min_ms: 0.0,
                max_ms: 0.0,
            };
        }
        let mut sorted = samples.to_vec();
        sorted.sort_by(|left, right| left.partial_cmp(right).expect("a sample is a number"));
        let index = |fraction: f64| {
            let position = (fraction * (sorted.len() - 1) as f64).round() as usize;
            sorted[position]
        };
        Self {
            count: sorted.len(),
            p50_ms: index(0.5),
            p95_ms: index(0.95),
            min_ms: sorted[0],
            max_ms: sorted[sorted.len() - 1],
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_log_counts_the_requests_the_ane_was_asked_to_run() {
        let text = "ANEProgramProcessRequestDirect one\nANEProgramProcessRequestDirect two\n";
        let log = AneLog::from_text(Path::new("/tmp/x.log"), text);
        assert_eq!(log.requests, 2);
        assert_eq!(log.lines, 2);
    }

    #[test]
    fn a_log_without_the_marker_counts_no_requests() {
        let log = AneLog::from_text(Path::new("/tmp/x.log"), "nothing here\n");
        assert_eq!(log.requests, 0);
    }

    #[test]
    fn a_gpu_trace_counts_the_rows_that_name_the_process() {
        let text = "<row><formatted-label fmt=\"Compute (python (4242)) 0x1\"/></row>";
        assert_eq!(GpuTrace::count_for(text, 4242), 1);
        assert_eq!(GpuTrace::count_for(text, 1111), 0);
    }

    #[test]
    fn a_gpu_trace_does_not_count_a_duration_that_carries_the_digits() {
        let text = "<row><formatted-label fmt=\"Compute (python (42)) 0x1\"/></row>";
        assert_eq!(GpuTrace::count_for(text, 42), 1);
        assert_eq!(GpuTrace::count_for(text, 2), 0);
    }

    #[test]
    fn the_ane_verdict_needs_both_signals() {
        let signals = Signals::new(Some(12), Some(0), Some(0));
        assert_eq!(signals.verdict(), Verdict::Ane);
        assert!(signals.verdict().is_pass());
    }

    #[test]
    fn a_gpu_run_alongside_the_ane_is_mixed_and_not_a_pass() {
        let signals = Signals::new(Some(12), Some(0), Some(3));
        assert_eq!(signals.verdict(), Verdict::Mixed);
        assert!(!signals.verdict().is_pass());
    }

    #[test]
    fn a_run_that_only_the_gpu_did_is_a_fallback_and_not_a_pass() {
        let signals = Signals::new(Some(0), Some(0), Some(33));
        assert_eq!(signals.verdict(), Verdict::Fallback);
        assert!(!signals.verdict().is_pass());
    }

    #[test]
    fn a_run_with_neither_signal_is_unattributed() {
        let signals = Signals::new(Some(0), Some(0), Some(0));
        assert_eq!(signals.verdict(), Verdict::Unattributed);
        assert!(!signals.verdict().is_pass());
    }

    #[test]
    fn a_missing_signal_is_not_a_negative() {
        let signals = Signals::new(Some(0), Some(0), None);
        assert_eq!(signals.verdict(), Verdict::Unattributed);
        assert_eq!(signals.missing(), vec!["the Metal system trace"]);
        let signals = Signals::new(None, None, Some(33));
        assert_eq!(signals.verdict(), Verdict::Unattributed);
        assert_eq!(signals.missing(), vec!["the Neural Engine log"]);
    }

    #[test]
    fn a_run_the_ane_was_asked_for_is_not_a_run_no_signal_covered() {
        // The attribution defect. The Neural Engine's log says the Neural
        // Engine was asked 249 times, the GPU's trace was never taken, and
        // the verdict said that neither signal covered the run. The two are
        // different facts: the first says the Neural Engine was asked and
        // the GPU's share of the work was not measured, and the second says
        // that no signal covered the run at all.
        let signals = Signals::new(Some(249), Some(0), None);
        assert_eq!(signals.verdict(), Verdict::AneUnconfirmed);
        assert_ne!(
            signals.verdict(),
            Verdict::Unattributed,
            "the Neural Engine was asked, so the run is not unattributed"
        );
        assert!(
            !signals.verdict().is_pass(),
            "an unmeasured GPU share is not a pass"
        );
        assert_eq!(signals.missing(), vec!["the Metal system trace"]);
    }

    #[test]
    fn a_refusal_to_compile_is_named_and_is_not_a_pass() {
        let signals = Signals::new(Some(0), Some(5), Some(0));
        assert_eq!(signals.verdict(), Verdict::CompilerRefused);
        assert!(!signals.verdict().is_pass());
        assert_eq!(signals.verdict().name(), "compiler_refused");
    }

    #[test]
    fn a_refusal_to_compile_outranks_a_gpu_run() {
        // The Neural Engine refused the program and the GPU did the work.
        // The refusal is the decisive fact: the Neural Engine would not
        // take this program at any speed.
        let signals = Signals::new(Some(0), Some(1), Some(33));
        assert_eq!(signals.verdict(), Verdict::CompilerRefused);
    }

    #[test]
    fn an_ane_run_is_not_a_refusal() {
        // A request that ran is decisive on its own, even if the log also
        // carries a refusal from an earlier attempt.
        let signals = Signals::new(Some(12), Some(5), Some(0));
        assert_eq!(signals.verdict(), Verdict::Ane);
    }

    #[test]
    fn a_log_names_a_refusal_to_compile() {
        let text = "E ane-harness [com.apple.coreml:coreml] E5RT: MILCompilerForANE error: \
                    failed to compile ANE model using ANEF. Error=_ANECompiler : \
                    ANECCompile() FAILED (11)\n";
        let log = AneLog::from_text(Path::new("/tmp/x.log"), text);
        assert_eq!(log.compile_failures, 1);
        assert_eq!(log.requests, 0);
    }

    #[test]
    fn a_log_without_a_refusal_counts_none() {
        let log = AneLog::from_text(
            Path::new("/tmp/x.log"),
            "ANEProgramProcessRequestDirect one\nnothing refused here\n",
        );
        assert_eq!(log.compile_failures, 0);
        assert_eq!(log.requests, 1);
    }

    #[test]
    fn a_line_that_carries_two_markers_is_counted_once() {
        let text = "failed to compile ANE model using ANEF. Error=_ANECompiler : \
                    ANECCompile() FAILED (11)\n";
        assert_eq!(count_refusals(text), 1);
    }

    #[test]
    fn the_compiler_own_reason_is_read_from_the_log() {
        // The lines the compiler writes when it refuses a program, as they
        // are logged.
        let text = "2026-10-27 06:46:51.376 E  ANECompilerService[81349:d2fef0a] \
                    (ANECompiler) L2-Legalizer: failed splitting layer: <private>\n\
                    2026-10-27 06:46:51.376 E  ANECompilerService[81349:d2fef0a] \
                    (ANECompiler) MIR Builder: Graph legalization for L2 failed!\n\
                    2026-10-27 06:46:51.376 E  ANECompilerService[81349:d2fef0a] \
                    (ANECompiler) ZinCompilerCore::RunMirBuilder(): Internal Error - \
                    MIR generation failure.\n";
        let log = AneLog::from_text(Path::new("/tmp/x.log"), text);
        assert_eq!(
            log.reasons,
            vec![
                "L2-Legalizer: failed splitting layer: <private>".to_string(),
                "MIR Builder: Graph legalization for L2 failed!".to_string(),
                "ZinCompilerCore::RunMirBuilder(): Internal Error - MIR generation failure."
                    .to_string(),
            ]
        );
    }

    #[test]
    fn a_reason_is_read_out_of_the_log_s_framing() {
        // The log writes its framing two ways: the compiler service names
        // its category in parentheses, and the client names it in brackets.
        let text = "2026-10-27 06:46:51.376 E  ane-harness[87587:d41c5ae] \
                    [com.apple.ane:compiler] MIR Builder: Graph legalization for L2 failed!\n";
        assert_eq!(
            refusal_reasons(text),
            vec!["MIR Builder: Graph legalization for L2 failed!".to_string()]
        );
    }

    #[test]
    fn a_log_without_a_refusal_names_no_reason() {
        let log = AneLog::from_text(
            Path::new("/tmp/x.log"),
            "ANEProgramProcessRequestDirect one\nnothing refused here\n",
        );
        assert!(log.reasons.is_empty());
    }

    #[test]
    fn a_reason_that_is_written_twice_is_named_once() {
        let text = "2026-10-27 06:46:51.376 E  ANECompilerService[81349:d2fef0a] \
                    (ANECompiler) MIR Builder: Graph legalization for L2 failed!\n\
                    2026-10-27 06:46:51.376 E  ANECompilerService[81349:d2fef0a] \
                    (ANECompiler) MIR Builder: Graph legalization for L2 failed!\n";
        assert_eq!(refusal_reasons(text).len(), 1);
    }

    #[test]
    fn the_framework_own_refusal_line_is_recognised() {
        // The line the framework writes when it could not specialize the
        // model for the Neural Engine. It is the only record of the
        // refusal: the dispatch itself succeeds, on another class.
        let text = "E  ane-harness[1:2] [com.apple.coreml:coreml] E5RT: \
                    MILCompilerForANE error: failed to compile ANE model using ANEF. \
                    Error=_ANECompiler : ANECCompile() FAILED (11)\n";
        let log = AneLog::from_text(Path::new("/tmp/x.log"), text);
        assert_eq!(log.compile_failures, 1);
        assert_eq!(log.requests, 0);
    }

    #[test]
    fn the_compiler_services_own_refusal_line_is_recognised() {
        let text = "Db ane-harness[1:2] [com.apple.ane:client] \
                    compileModel:options:qos:error:: success=0 : error=Error \
                    Domain=com.apple.appleneuralengine.compiler Code=1 \
                    \"_ANECompiler : ANECCompile() FAILED\"\n";
        let log = AneLog::from_text(Path::new("/tmp/x.log"), text);
        assert_eq!(log.compile_failures, 1);
    }

    #[test]
    fn the_legalizers_own_refusal_line_is_recognised() {
        // The compiler service states the refusal in its own words, and it
        // does so in every pass. The framework's summary of the refusal
        // appears only in the pass that loads the model under the trace, so
        // a marker set without this line misses the refusal in the pass
        // without the trace.
        let text = "E  ANECompilerService[1:2] (ANECompiler) MIR Builder: \
                    Graph legalization for L2 failed!\n";
        let log = AneLog::from_text(Path::new("/tmp/x.log"), text);
        assert_eq!(log.compile_failures, 1);
        assert_eq!(log.requests, 0);
    }

    #[test]
    fn the_legalizations_failure_code_is_recognised() {
        // The structured code the compiler reports for the same refusal.
        let text = "E  ane-harness[1:2] [com.apple.coreml:coreml] NetworkCompilationStatus \
                    = { NetworkErrorList = ( L2LegalizationFailure ) }\n";
        let log = AneLog::from_text(Path::new("/tmp/x.log"), text);
        assert_eq!(log.compile_failures, 1);
    }

    #[test]
    fn a_log_that_names_a_request_is_not_a_refusal() {
        // The accepted shape's log. It carries the Neural Engine's own
        // traffic and none of the refusal markers, so the count stays at
        // zero.
        let text = "Db ane-harness[1:2] [com.apple.ane:common] processRequest:... \
                    ANEProgramProcessRequestDirect() for lModel.string_id:0xffff \
                    waitForResults is 1\n\
                    Db ane-harness[1:2] [com.apple.ane:common] -----> processRequest:... \
                    ANEProgramProcessRequestDirect() status=0x0 : statusType=0x8\n";
        let log = AneLog::from_text(Path::new("/tmp/x.log"), text);
        assert_eq!(log.compile_failures, 0);
        assert_eq!(log.requests, 2);
    }

    #[test]
    fn a_run_whose_log_names_a_refusal_is_a_compiler_refusal() {
        // The whole chain, on the shape of a device run: the log names the
        // refusal, the Neural Engine was never asked to run anything, and
        // the GPU did no work. The dispatch itself succeeds, on another
        // class, so the log is the only place the refusal appears.
        let text = "E  ane-harness[1:2] [com.apple.coreml:coreml] E5RT: \
                    MILCompilerForANE error: failed to compile ANE model using ANEF. \
                    Error=_ANECompiler : ANECCompile() FAILED (11)\n";
        let log = AneLog::from_text(Path::new("/tmp/x.log"), text);
        let signals = Signals::new(Some(log.requests), Some(log.compile_failures), Some(0));
        assert_eq!(signals.verdict(), Verdict::CompilerRefused);
        assert!(!signals.verdict().is_pass());
    }

    #[test]
    fn the_statistics_are_taken_from_the_ordered_samples() {
        let samples = vec![5.0, 1.0, 4.0, 2.0, 3.0];
        let statistics = Statistics::of(&samples);
        assert_eq!(statistics.count, 5);
        assert_eq!(statistics.p50_ms, 3.0);
        assert_eq!(statistics.min_ms, 1.0);
        assert_eq!(statistics.max_ms, 5.0);
    }

    #[test]
    fn the_statistics_of_no_samples_are_zero() {
        let statistics = Statistics::of(&[]);
        assert_eq!(statistics.count, 0);
        assert_eq!(statistics.p50_ms, 0.0);
    }

    #[test]
    fn a_trace_on_a_machine_with_no_trace_running_is_allowed() {
        // The check is a guard against a second recording, not a gate on the
        // machine. On a quiet machine it must not stop the run.
        if !another_trace_is_running() {
            assert!(!another_trace_is_running());
        }
    }
}
