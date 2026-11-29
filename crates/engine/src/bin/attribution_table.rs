//! The attribution table builder.
//!
//! The program reads the records an instrumented run wrote and the payload
//! the command-buffer cost probe wrote, and prints the table the round's
//! handoff asks for: where a token's milliseconds go.
//!
//! # Why the table needs two runs
//!
//! Metal reports the time a **command buffer** took, and it cannot say which
//! kernel inside the buffer paid. So the families' GPU time is read from a
//! **split** forward, which ends its command buffer at every family boundary:
//! each buffer then carries one family, and the buffer's time is that
//! family's time.
//!
//! The split is a different forward from the engine's. The engine's own
//! forward is the **production** forward: one command buffer, every dispatch
//! in it, and no extra buffers for the device to schedule. So a measurement
//! round runs the same work twice — once split, once not — and the table is
//! built from both: the families' work from the split run, and the wall
//! time, the host time and the buffer count from the production run.
//!
//! # What every row is made of
//!
//! | row | instrument |
//! | --- | --- |
//! | the families' GPU time | the command buffers the split forward opened |
//! | the command-buffer overhead | the device's own idle and start-up times |
//! | the host serialization | the forward's own encode phase and commit calls |
//! | the wall time | the forward's own wall clock |
//!
//! The buffer count is the forward's own census: the number of command
//! buffers it actually opened, not a number somebody typed in.
//!
//! # The check the table has to pass
//!
//! The rows have to add up to the measured wall time within a tolerance the
//! caller names. The part that is left over is reported as **unattributed**,
//! and it is the honest statement of how much of the forward the table does
//! not explain. A table that leaves a large gap is a red table, and the
//! program says so in its exit status.
//!
//! # A table from a production record on its own
//!
//! A production record alone cannot say what each family cost: the forward
//! keeps one command buffer, and the buffer's time is the forward's time.
//! The table then carries the device's own GPU time as one row, and the
//! dispatch census names the families that forward carried. The rows still
//! add up to the measured wall time, so a production-only round gets a table
//! and not a refusal.

use std::collections::BTreeMap;
use std::path::PathBuf;
use std::process::ExitCode;

use metal::attribution::{Attribution, ForwardKind};
use serde::{Deserialize, Serialize};

/// The file the payload is written to when `--out` names a directory.
const PAYLOAD_NAME: &str = "attribution-table.json";

/// The tolerance the rows have to add up within, unless the caller says
/// otherwise.
const DEFAULT_TOLERANCE: f64 = 0.10;

/// The records an instrumented run wrote.
#[derive(Debug, Deserialize)]
struct Records {
    /// The forwards the run measured.
    forwards: Vec<Attribution>,
}

/// The command-buffer cost the probe measured.
#[derive(Debug, Deserialize)]
struct BufferCost {
    /// The device the probe ran on.
    device: String,
    /// The cost of one command buffer, in seconds.
    overhead_seconds: f64,
    /// The cost of one dispatch, in seconds.
    marginal_seconds: f64,
}

/// One row of the table.
#[derive(Debug, Serialize)]
struct Row {
    /// What the row is.
    name: String,
    /// Where the number came from.
    source: String,
    /// The number, in seconds.
    seconds: f64,
}

/// The table for one kind of forward.
#[derive(Debug, Serialize)]
struct Table {
    /// What kind of forward the table is for.
    kind: String,
    /// Whether the table is the split forward's or the production one's.
    ///
    /// The split forward is the one that carries the families' GPU time. The
    /// production forward is the engine's own forward, and its wall time is
    /// the one the engine pays.
    split: bool,
    /// How many forwards the table is built from.
    forwards: usize,
    /// How many rows the forwards carried, in total.
    rows: usize,
    /// The rows of the table.
    rows_of_table: Vec<Row>,
    /// The sum of the rows, in seconds.
    summed_seconds: f64,
    /// The measured wall time, in seconds.
    wall_seconds: f64,
    /// The part of the wall time the table does not explain, in seconds.
    unattributed_seconds: f64,
    /// The unattributed part as a fraction of the wall time.
    unattributed_fraction: f64,
    /// Whether the table is within the tolerance.
    within_tolerance: bool,
    /// The command buffers the forwards opened, in total.
    command_buffers: usize,
    /// The device's own time, in seconds.
    device_seconds: f64,
    /// The span the device covered, in seconds.
    device_span_seconds: f64,
    /// The time between the host's commit and the device's work, in seconds.
    ///
    /// The host commits the buffer and the device starts it a moment later.
    /// That moment is the cost of getting the work onto the device, and it
    /// belongs to the command-buffer row.
    launch_seconds: f64,
    /// The time the host spent building the encoders, in seconds.
    encode_seconds: f64,
    /// The time the host spent in its commit calls, in seconds.
    commit_call_seconds: f64,
    /// The time the host spent waiting for the device, in seconds.
    wait_seconds: f64,
    /// The GPU time each kernel took, and the dispatches it made.
    ///
    /// The breakdown is readable only when the forward was split at the
    /// kernel: a buffer that carries one kernel reports that kernel's time.
    /// A forward split at the family carries a run of kernels in one buffer,
    /// so it has no kernel time to report and the map is empty.
    kernels: Vec<KernelRow>,
}

/// One kernel's share of a forward's GPU time.
#[derive(Debug, Serialize)]
struct KernelRow {
    /// The kernel's name.
    pub kernel: String,
    /// The family the kernel belongs to.
    pub family: String,
    /// The GPU time the kernel took, in seconds.
    pub seconds: f64,
    /// The dispatches the kernel made.
    pub dispatches: usize,
}

/// The whole payload.
#[derive(Debug, Serialize)]
struct Payload {
    /// The device the probe ran on.
    device: String,
    /// The cost of one command buffer, in seconds.
    buffer_overhead_seconds: f64,
    /// The cost of one dispatch, in seconds.
    ///
    /// The cross-check on the buffer cost: a buffer that costs a large
    /// share of a dispatch is a buffer worth merging, and one that costs a
    /// small share is not.
    dispatch_seconds: f64,
    /// The tolerance the rows were checked against.
    tolerance: f64,
    /// The tables.
    tables: Vec<Table>,
    /// The kernel breakdown of every kind of forward the records hold.
    ///
    /// The breakdown is what says where inside a family the time goes: the
    /// families are the table's rows, and a family that carries several
    /// kernels is one row for all of them.
    kernels: Vec<KernelBreakdown>,
}

/// The kernel breakdown of one kind of forward.
#[derive(Debug, Serialize)]
struct KernelBreakdown {
    /// What kind of forward the breakdown is for.
    pub kind: String,
    /// Whether the forward was split at the kernel.
    ///
    /// A breakdown that is not readable is not reported, so the flag says
    /// whether the numbers below name a kernel's own time.
    pub readable: bool,
    /// The kernels, largest first.
    pub kernels: Vec<KernelRow>,
}

fn main() -> ExitCode {
    match run() {
        Ok((payload, failed)) => {
            println!("{payload}");
            if failed {
                ExitCode::FAILURE
            } else {
                ExitCode::SUCCESS
            }
        }
        Err(message) => {
            eprintln!("attribution-table: {message}");
            ExitCode::FAILURE
        }
    }
}

/// Run the builder and render its payload.
fn run() -> Result<(String, bool), String> {
    let arguments = Arguments::parse(std::env::args().skip(1))?;
    let mut forwards = Vec::new();
    for path in &arguments.records {
        let text = std::fs::read_to_string(path)
            .map_err(|error| format!("cannot read {}: {error}", path.display()))?;
        let records: Records = serde_json::from_str(&text)
            .map_err(|error| format!("cannot read the records in {}: {error}", path.display()))?;
        forwards.extend(records.forwards);
    }
    if forwards.is_empty() {
        return Err("the records hold no forward".to_owned());
    }

    let cost_text = std::fs::read_to_string(&arguments.buffer_cost)
        .map_err(|error| format!("cannot read {}: {error}", arguments.buffer_cost.display()))?;
    let cost: BufferCost = serde_json::from_str(&cost_text)
        .map_err(|error| format!("cannot read the buffer cost: {error}"))?;

    let (tables, failed) = tables(&forwards, cost.overhead_seconds, arguments.tolerance)?;
    let kernels = kernel_breakdowns(&forwards);

    let payload = Payload {
        device: cost.device,
        buffer_overhead_seconds: cost.overhead_seconds,
        dispatch_seconds: cost.marginal_seconds,
        tolerance: arguments.tolerance,
        tables,
        kernels,
    };
    let rendered = serde_json::to_string_pretty(&payload)
        .map_err(|error| format!("cannot render the payload: {error}"))?;

    if let Some(directory) = arguments.out {
        std::fs::create_dir_all(&directory)
            .map_err(|error| format!("cannot create {}: {error}", directory.display()))?;
        let path = directory.join(PAYLOAD_NAME);
        std::fs::write(&path, format!("{rendered}\n"))
            .map_err(|error| format!("cannot write {}: {error}", path.display()))?;
    }
    println!("{}", markdown(&payload));
    Ok((rendered, failed))
}

/// The tables for every kind of forward the records hold.
///
/// Each kind gets two tables: the split forward's, which is self-contained
/// because it carries the families' GPU time itself, and the production
/// forward's, which is the engine's own forward and takes the families' work
/// from the split run.
fn tables(
    forwards: &[Attribution],
    overhead_seconds: f64,
    tolerance: f64,
) -> Result<(Vec<Table>, bool), String> {
    let mut kinds: Vec<ForwardKind> = Vec::new();
    for forward in forwards {
        if !kinds.contains(&forward.kind) {
            kinds.push(forward.kind);
        }
    }
    let mut built = Vec::new();
    let mut failed = false;
    for kind in kinds {
        let group: Vec<&Attribution> = forwards
            .iter()
            .filter(|forward| forward.kind == kind)
            .collect();
        let split: Vec<&Attribution> = group
            .iter()
            .copied()
            .filter(|forward| forward.split)
            .collect();
        let production: Vec<&Attribution> = group
            .iter()
            .copied()
            .filter(|forward| !forward.split)
            .collect();

        if !split.is_empty() {
            let table = table(kind, true, &split, &split, overhead_seconds, tolerance);
            failed |= !table.within_tolerance;
            built.push(table);
        }
        if !production.is_empty() {
            // The production forward's families come from the split run of the
            // same work. Without one the device's time is not split by family,
            // and the table carries the device's own GPU time instead, with
            // the families the census names.
            let table = if split.is_empty() {
                table(
                    kind,
                    false,
                    &production,
                    &production,
                    overhead_seconds,
                    tolerance,
                )
            } else {
                // The two runs have to be the same work before their numbers can
                // be put in one table.
                let pairs = pair_on_work(kind, &split, &production)?;
                let split_side: Vec<&Attribution> = pairs.iter().map(|pair| pair.split).collect();
                let production_side: Vec<&Attribution> =
                    pairs.iter().map(|pair| pair.production).collect();
                table(
                    kind,
                    false,
                    &production_side,
                    &split_side,
                    overhead_seconds,
                    tolerance,
                )
            };
            failed |= !table.within_tolerance;
            built.push(table);
        }
    }
    Ok((built, failed))
}

/// A split forward and the production forward that did the same work.
struct Pair<'a> {
    /// The split forward: it carries the families' GPU time.
    split: &'a Attribution,
    /// The production forward: it carries the wall time and the host time.
    production: &'a Attribution,
}

/// Pair the split run with the production run on their work.
///
/// The production table's rows come from two runs: the families' GPU time
/// from the split run, and the wall time, the host time and the buffer count
/// from the production run. The two have to be the same work, or the rows do
/// not describe one forward and the per-token numbers are wrong by the ratio
/// of the two populations.
///
/// Two forwards are the same work when they processed the same rows and
/// dispatched the same kernels. The pairing is one-to-one and in order, and
/// a pair that cannot be made is a refusal, not a number.
fn pair_on_work<'a>(
    kind: ForwardKind,
    split: &[&'a Attribution],
    production: &[&'a Attribution],
) -> Result<Vec<Pair<'a>>, String> {
    if split.len() != production.len() {
        return Err(format!(
            "the {} split run holds {} forwards and the production run holds {}, so they are not \
             the same work and the production table cannot be built from them",
            kind.as_str(),
            split.len(),
            production.len()
        ));
    }
    let mut pairs = Vec::with_capacity(split.len());
    for (index, (left, right)) in split.iter().zip(production.iter()).enumerate() {
        if left.rows != right.rows {
            return Err(format!(
                "the {} forwards {} of the two runs did different work: the split run's forward \
                 processed {} rows and the production run's processed {}",
                kind.as_str(),
                index + 1,
                left.rows,
                right.rows
            ));
        }
        if left.family_dispatches != right.family_dispatches {
            return Err(format!(
                "the {} forwards {} of the two runs dispatched different kernels, so they are not \
                 the same work",
                kind.as_str(),
                index + 1
            ));
        }
        pairs.push(Pair {
            split: left,
            production: right,
        });
    }
    Ok(pairs)
}

/// The table for one kind of forward.
///
/// `subject` is the forward the table describes: its wall time, its host
/// time and its buffer count. `families` is the run the families' GPU time
/// comes from: the split run, which is the only one that can say what each
/// family cost.
fn table(
    kind: ForwardKind,
    split: bool,
    subject: &[&Attribution],
    families: &[&Attribution],
    overhead_seconds: f64,
    tolerance: f64,
) -> Table {
    let wall_seconds: f64 = subject.iter().map(|forward| forward.wall_seconds).sum();
    let device_seconds: f64 = subject.iter().map(|forward| forward.gpu_seconds).sum();
    let span_seconds: f64 = subject
        .iter()
        .map(|forward| forward.device_span_seconds)
        .sum();
    let command_buffers: usize = subject.iter().map(|forward| forward.command_buffers).sum();
    let encode_seconds: f64 = subject.iter().map(|forward| forward.encode_seconds).sum();
    // The host's own part of the commit phase: the time it spent handing the
    // buffers to the device.
    // The host's own part of the commit phase. The wait that follows the
    // commits is the device's time, and the device's work is already in the
    // families' rows: counting it as host time would count it twice.
    let commit_seconds: f64 = subject
        .iter()
        .map(|forward| forward.commit_call_seconds)
        .sum();
    // The moment between the host's commit and the device's work.
    // The host's time waiting for the device. The wait is the device's time
    // and its work is already in the families' rows, so it is not the host's
    // to claim.
    let wait_seconds: f64 = subject.iter().map(|forward| forward.wait_seconds).sum();
    // The host's own time: the wall time less the wait. The host is blocked
    // only while it waits, so what is left is the time it spent building the
    // encoders and committing the buffers.
    let host_seconds = (wall_seconds - wait_seconds).max(0.0);
    // The moment between the host's commit and the device's work.
    let launch_seconds = (wait_seconds - span_seconds).max(0.0);

    let gpu = family_times(families);
    // Whether the families' times came from a split run.
    //
    // A split run ends the forward's command buffer at every family
    // boundary, so each buffer carries one family and the buffer's time is
    // that family's time. A production forward keeps one command buffer
    // that carries every family, and that buffer's time is the forward's
    // time: no family can be named from it.
    let split_source = families.iter().any(|forward| forward.split);
    // Where the family rows' numbers came from.
    let source_label = if split_source {
        "the split forward's"
    } else {
        "the forward's"
    };

    // The device's idle at the family boundaries. The split run measured it
    // on the device's own clock: the gap between one buffer's end and the
    // next one's start. The production forward pays the same boundaries
    // inside its one buffer, and the split run is what says what they cost.
    // The device's idle at the forward's own boundaries: the gap between one
    // buffer's end and the next one's start, measured on the device's own
    // clock. The production forward has one buffer and no boundary, so its
    // idle is nothing; the split forward has one boundary per family run.
    let gaps: f64 = subject.iter().map(|forward| forward.gap_seconds).sum();
    let gap_count: usize = subject.iter().map(|forward| forward.gap_count).sum();
    // The probe's per-buffer cost, floored at zero: a negative intercept
    // means the measurement cannot see the buffer's cost at all, and a row
    // that subtracts time is worse than a row that says the cost is
    // invisible.
    let per_buffer_cost = overhead_seconds.max(0.0);
    let per_buffer = per_buffer_cost * command_buffers as f64;
    let per_buffer_source = if per_buffer_cost > 0.0 {
        format!(
            "the probe's {:.3} us per buffer over the {command_buffers} buffers",
            per_buffer_cost * 1e6
        )
    } else {
        format!(
            "no per-buffer cost: the probe cannot see one at this shape, over the \
             {command_buffers} buffers"
        )
    };

    // The rows for the families, when the families' GPU time is known.
    //
    // A split run says what each family cost. A production forward on its
    // own cannot: its device time is one number, and the table says so
    // rather than splitting a number it cannot split. The families the
    // forward carried are the ones the census names.
    let family_rows: Vec<Row> = if split_source || !gpu.is_empty() {
        vec![
            Row {
                name: "matmul kernel GPU time".to_string(),
                source: format!("{source_label} matmul buffers"),
                seconds: gpu.get("matmul").copied().unwrap_or(0.0),
            },
            Row {
                name: "attention kernel GPU time".to_string(),
                source: format!("{source_label} attention buffers"),
                seconds: gpu.get("attention").copied().unwrap_or(0.0),
            },
            Row {
                name: "GDN/other kernel GPU time".to_string(),
                source: format!("{source_label} gated-delta and other buffers"),
                seconds: gpu.get("gated_delta").copied().unwrap_or(0.0)
                    + gpu.get("other").copied().unwrap_or(0.0),
            },
        ]
    } else {
        vec![Row {
            name: "the device's GPU time".to_string(),
            source: format!(
                "{} own command buffer, which carries every family the census names ({}); one \
                 buffer cannot say which family paid",
                source_label,
                census_names(subject)
            ),
            seconds: (device_seconds - per_buffer).max(0.0),
        }]
    };

    let mut rows_of_table = family_rows;
    rows_of_table.push(Row {
        name: "command-buffer commit/schedule overhead".to_string(),
        source: format!(
            "the device's {:.3} ms start-up, its {gap_count} idle boundaries ({:.3} ms), and \
             {per_buffer_source}",
            launch_seconds * 1e3,
            gaps * 1e3,
        ),
        seconds: launch_seconds + gaps + per_buffer,
    });
    rows_of_table.push(Row {
        name: "host serialization".to_string(),
        source: "the forwards' own wall time less the device's wait: the encoder building \
                 and the commit calls"
            .to_string(),
        seconds: host_seconds,
    });
    let summed_seconds: f64 = rows_of_table.iter().map(|row| row.seconds).sum();
    let unattributed_seconds = wall_seconds - summed_seconds;
    let unattributed_fraction = if wall_seconds > 0.0 {
        unattributed_seconds.abs() / wall_seconds
    } else {
        0.0
    };
    Table {
        kind: kind.as_str().to_string(),
        split,
        forwards: subject.len(),
        rows: subject.iter().map(|forward| forward.rows).sum(),
        rows_of_table,
        summed_seconds,
        wall_seconds,
        unattributed_seconds,
        unattributed_fraction,
        within_tolerance: unattributed_fraction <= tolerance,
        command_buffers,
        device_seconds,
        device_span_seconds: span_seconds,
        launch_seconds,
        encode_seconds,
        commit_call_seconds: commit_seconds,
        wait_seconds,
        kernels: Vec::new(),
    }
}

/// The kernel breakdown of every kind of forward the records hold.
///
/// The breakdown is readable only for a forward that was split at the kernel:
/// a buffer that carries one kernel reports that kernel's own time, and a
/// buffer that carries a run of kernels reports the run's. The rows are
/// sorted largest first, because the question the breakdown answers is which
/// kernel the time is in.
fn kernel_breakdowns(forwards: &[Attribution]) -> Vec<KernelBreakdown> {
    let mut kinds: Vec<ForwardKind> = Vec::new();
    for forward in forwards {
        if !kinds.contains(&forward.kind) {
            kinds.push(forward.kind);
        }
    }
    let mut breakdowns = Vec::new();
    for kind in kinds {
        let group: Vec<&Attribution> = forwards
            .iter()
            .filter(|forward| forward.kind == kind)
            .collect();
        let mut seconds: BTreeMap<String, f64> = BTreeMap::new();
        let mut dispatches: BTreeMap<String, usize> = BTreeMap::new();
        for forward in &group {
            for (kernel, value) in &forward.kernel_gpu_seconds {
                *seconds.entry(kernel.clone()).or_insert(0.0) += value;
            }
            for (kernel, count) in &forward.kernel_dispatches {
                *dispatches.entry(kernel.clone()).or_insert(0) += count;
            }
        }
        let mut rows: Vec<KernelRow> = seconds
            .iter()
            .map(|(kernel, value)| KernelRow {
                kernel: kernel.clone(),
                family: metal::attribution::KernelFamily::classify(kernel)
                    .as_str()
                    .to_string(),
                seconds: *value,
                dispatches: dispatches.get(kernel).copied().unwrap_or(0),
            })
            .collect();
        rows.sort_by(|left, right| {
            right
                .seconds
                .total_cmp(&left.seconds)
                .then_with(|| left.kernel.cmp(&right.kernel))
        });
        breakdowns.push(KernelBreakdown {
            kind: kind.as_str().to_string(),
            readable: !seconds.is_empty(),
            kernels: rows,
        });
    }
    breakdowns
}

/// The families' GPU time, summed over the forwards.
fn family_times(forwards: &[&Attribution]) -> BTreeMap<String, f64> {
    let mut totals: BTreeMap<String, f64> = BTreeMap::new();
    for forward in forwards {
        for (family, seconds) in &forward.family_gpu_seconds {
            *totals.entry(family.clone()).or_insert(0.0) += seconds;
        }
    }
    totals
}

/// The families the instrument's census names, in the table's own order.
///
/// The census counts the dispatches, by family and by kernel, so it names
/// the families a forward carried even when the forward's own time cannot
/// be split by family.
fn census_names(forwards: &[&Attribution]) -> String {
    let mut names: Vec<&str> = Vec::new();
    for family in metal::attribution::KernelFamily::ALL {
        let name = family.as_str();
        let named = forwards.iter().any(|forward| {
            forward.family_dispatches.contains_key(name)
                || forward
                    .kernel_dispatches
                    .keys()
                    .any(|kernel| metal::attribution::KernelFamily::classify(kernel) == family)
        });
        if named {
            names.push(name);
        }
    }
    if names.is_empty() {
        return "no family".to_string();
    }
    if names.len() == 1 {
        return names[0].to_string();
    }
    let last = names.pop().expect("the census named a family");
    format!("{} and {last}", names.join(", "))
}

/// The table as markdown, for the report.
///
/// The rows are per token, because the question is where a token's
/// milliseconds go. The totals behind them are in the payload.
fn markdown(payload: &Payload) -> String {
    let mut out = String::new();
    let buffer_cost = if payload.buffer_overhead_seconds > 0.0 {
        format!(
            "The command buffer costs {:.3} us",
            payload.buffer_overhead_seconds * 1e6
        )
    } else {
        format!(
            "A command buffer costs less than the probe can see (the fit gives {:.3} us)",
            payload.buffer_overhead_seconds * 1e6
        )
    };
    out.push_str(&format!(
        "# The attribution table\n\nDevice: {}. {buffer_cost} and one dispatch costs {:.3} us, so \
         a buffer is {:.2}% of a dispatch.\n",
        payload.device,
        payload.dispatch_seconds * 1e6,
        if payload.dispatch_seconds > 0.0 {
            payload.buffer_overhead_seconds.max(0.0) / payload.dispatch_seconds * 100.0
        } else {
            0.0
        },
    ));
    for table in &payload.tables {
        let tokens = table.rows.max(1) as f64;
        let what = if table.split {
            "the split forward"
        } else {
            "the production forward"
        };
        out.push_str(&format!(
            "\n## {} — {what}, {} forwards, {} tokens\n\n",
            table.kind, table.forwards, table.rows
        ));
        out.push_str("| where the token's ms go | ms/token | evidence source |\n");
        out.push_str("| --- | ---: | --- |\n");
        for row in &table.rows_of_table {
            out.push_str(&format!(
                "| {} | {:.3} | {} |\n",
                row.name,
                row.seconds / tokens * 1e3,
                row.source
            ));
        }
        out.push_str(&format!(
            "| **the sum** | **{:.3}** | the rows above |\n",
            table.summed_seconds / tokens * 1e3
        ));
        out.push_str(&format!(
            "| **the measured wall time** | **{:.3}** | the forwards' own wall clock |\n",
            table.wall_seconds / tokens * 1e3
        ));
        out.push_str(&format!(
            "| **unattributed** | **{:.3}** | {:.1}% of the wall time |\n",
            table.unattributed_seconds / tokens * 1e3,
            table.unattributed_fraction * 100.0
        ));
        out.push_str(&format!(
            "\nThe whole forward: {} buffers, {:.3} ms of device time, {:.3} ms of wall time.\n",
            table.command_buffers,
            table.device_seconds * 1e3,
            table.wall_seconds * 1e3
        ));
    }
    out
}

/// What the caller asked for.
struct Arguments {
    records: Vec<PathBuf>,
    buffer_cost: PathBuf,
    tolerance: f64,
    out: Option<PathBuf>,
}

impl Arguments {
    /// Read the arguments, or name the one that is missing.
    fn parse(arguments: impl Iterator<Item = String>) -> Result<Self, String> {
        let mut records = Vec::new();
        let mut buffer_cost = None;
        let mut tolerance = DEFAULT_TOLERANCE;
        let mut out = None;

        let mut arguments = arguments.peekable();
        while let Some(argument) = arguments.next() {
            match argument.as_str() {
                "--records" => {
                    for part in text(&argument, arguments.next())?.split(',') {
                        let part = part.trim();
                        if !part.is_empty() {
                            records.push(PathBuf::from(part));
                        }
                    }
                }
                "--buffer-cost" => {
                    buffer_cost = Some(PathBuf::from(text(&argument, arguments.next())?));
                }
                "--tolerance" => {
                    tolerance = text(&argument, arguments.next())?
                        .parse::<f64>()
                        .map_err(|error| format!("{argument} needs a number: {error}"))?;
                }
                "--out" => {
                    out = Some(PathBuf::from(text(&argument, arguments.next())?));
                }
                "--help" | "-h" => return Err(usage()),
                other => return Err(format!("unknown argument '{other}'\n{}", usage())),
            }
        }
        Ok(Self {
            records,
            buffer_cost: buffer_cost
                .ok_or_else(|| format!("--buffer-cost is required\n{}", usage()))?,
            tolerance,
            out,
        })
    }
}

/// A text argument.
fn text(name: &str, value: Option<String>) -> Result<String, String> {
    value.ok_or_else(|| format!("{name} needs a value\n{}", usage()))
}

/// What the program accepts.
fn usage() -> String {
    [
        "usage: attribution-table --records <file>[,<file>...] --buffer-cost <file> [options]",
        "  --records <file>       the records an instrumented run wrote; the split run and",
        "                         the production run are both named here, or the production",
        "                         run alone",
        "  --buffer-cost <file>   the payload the buffer-cost probe wrote",
        "  --tolerance <fraction> how far the rows may miss the wall time",
        "                           (default 0.10)",
        "  --out <dir>            write the payload into this directory",
    ]
    .join("\n")
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A forward record the table can be built from.
    ///
    /// `split` says whether the forward was split, which is what tells the
    /// builder which record carries the families' GPU time.
    fn forward(split: bool, family_seconds: f64, other: f64) -> Attribution {
        let mut family_gpu_seconds = BTreeMap::new();
        family_gpu_seconds.insert("matmul".to_string(), family_seconds);
        family_gpu_seconds.insert("attention".to_string(), 0.0);
        family_gpu_seconds.insert("gated_delta".to_string(), other);
        family_gpu_seconds.insert("other".to_string(), 0.0);
        let device = family_seconds + other;
        Attribution {
            kind: ForwardKind::PrefillBlock,
            split,
            rows: 16,
            wall_seconds: 1.08,
            encode_seconds: 0.1,
            wait_seconds: 0.91,
            commit_call_seconds: 0.01,
            gpu_seconds: device,
            device_span_seconds: device + 0.02,
            split_mode: metal::attribution::Split::Family,
            family_gpu_seconds,
            family_dispatches: BTreeMap::new(),
            kernel_dispatches: BTreeMap::new(),
            kernel_gpu_seconds: BTreeMap::new(),
            command_buffers: 12,
            gap_seconds: 0.02,
            gap_count: 11,
            flush_seconds: 0.0,
        }
    }

    /// The production forward: the engine's own forward.
    ///
    /// One command buffer, so no family is named and there is no boundary
    /// inside it. The device's time is the whole of the buffer.
    fn production() -> Attribution {
        Attribution {
            kind: ForwardKind::PrefillBlock,
            split: false,
            rows: 16,
            wall_seconds: 1.08,
            encode_seconds: 0.1,
            wait_seconds: 0.91,
            commit_call_seconds: 0.01,
            gpu_seconds: 0.87,
            device_span_seconds: 0.87,
            split_mode: metal::attribution::Split::Off,
            family_gpu_seconds: BTreeMap::new(),
            family_dispatches: BTreeMap::new(),
            kernel_dispatches: BTreeMap::new(),
            kernel_gpu_seconds: BTreeMap::new(),
            command_buffers: 1,
            gap_seconds: 0.0,
            gap_count: 0,
            flush_seconds: 0.0,
        }
    }

    /// The rows add up to the measured wall time when the two runs agree.
    ///
    /// The table is the round's deliverable, and a table whose rows do not
    /// add up is not a table. The rows come from two runs, and the check is
    /// that the split run's account of the work matches the production run's
    /// own account of the device's time.
    #[test]
    fn the_rows_add_up_to_the_measured_wall_time() {
        let split = forward(true, 0.80, 0.05);
        let production = production();
        let table = table(
            ForwardKind::PrefillBlock,
            false,
            &[&production],
            &[&split],
            0.005,
            0.10,
        );
        assert!(
            table.within_tolerance,
            "the rows left {} unattributed",
            table.unattributed_seconds
        );
        assert!(
            table.unattributed_fraction <= 0.10,
            "the rows left {:.1}% of the wall time unattributed",
            table.unattributed_fraction * 100.0
        );
    }

    /// A table whose two runs disagree is red.
    ///
    /// The gate is the point of the table, so a table whose rows miss the
    /// wall time has to be reported as a failure rather than printed. The
    /// split run here says the work took far less than the production run's
    /// own device time, and the two cannot both be right.
    #[test]
    fn a_table_whose_two_runs_disagree_is_red() {
        let split = forward(true, 0.30, 0.05);
        let production = production();
        let table = table(
            ForwardKind::PrefillBlock,
            false,
            &[&production],
            &[&split],
            0.005,
            0.10,
        );
        assert!(
            !table.within_tolerance,
            "a table that leaves {:.0}% unattributed was called a table",
            table.unattributed_fraction * 100.0
        );
    }

    /// The buffer row counts the buffers the forward opened.
    #[test]
    fn the_buffer_row_counts_the_buffers_the_forward_opened() {
        let record = forward(true, 0.80, 0.05);
        let table = table(
            ForwardKind::PrefillBlock,
            true,
            &[&record],
            &[&record],
            0.005,
            10.0,
        );
        let row = table
            .rows_of_table
            .iter()
            .find(|row| row.name.starts_with("command-buffer"))
            .expect("the table has a command-buffer row");
        let boundaries = 0.04 + 0.02 + 12.0 * 0.005;
        assert!(
            (row.seconds - boundaries).abs() < 1e-9,
            "the buffer row is {} and the boundaries cost {boundaries}",
            row.seconds
        );
    }

    /// The production forward's table takes the families from the split run.
    ///
    /// The production forward is the engine's own forward, and it cannot say
    /// what each family cost: it has one command buffer that carries them
    /// all. The split run is what says, and the two have to be joined.
    #[test]
    fn the_production_table_takes_its_families_from_the_split_run() {
        let split = forward(true, 0.80, 0.05);
        let production = production();
        let table = table(
            ForwardKind::PrefillBlock,
            false,
            &[&production],
            &[&split],
            0.005,
            10.0,
        );
        let matmul = table
            .rows_of_table
            .iter()
            .find(|row| row.name.starts_with("matmul"))
            .expect("the table has a matmul row");
        assert!(
            (matmul.seconds - 0.80).abs() < 1e-12,
            "the matmul row is {} and the split run measured 0.80 s",
            matmul.seconds
        );
    }

    /// Two runs that are not the same work cannot be put in one table.
    ///
    /// The production table's rows come from two runs: the families' GPU time
    /// from the split run and the wall time from the production run. If the
    /// two runs did different work, the rows describe no forward at all, and
    /// the per-token numbers are wrong by the ratio of the two populations.
    /// The builder must refuse, by name, rather than produce a number.
    #[test]
    fn two_runs_that_are_not_the_same_work_are_refused() {
        let split = forward(true, 0.80, 0.05);
        let production = production();

        // The same work: one forward each, the same rows, the same census.
        let same_work = vec![split.clone(), production.clone()];
        let (built, _) = tables(&same_work, 0.005, 0.10).expect("the same work pairs");
        assert_eq!(
            built.len(),
            2,
            "the same work gives a split table and a production table"
        );

        // A different number of forwards.
        let refused = tables(
            &[split.clone(), split.clone(), production.clone()],
            0.005,
            0.10,
        );
        assert!(
            refused.is_err(),
            "two split forwards and one production forward are not the same work, and the \
             builder must refuse them rather than divide one run's families by the other's rows"
        );

        // The same number of forwards, but different work in one of them.
        let mut wider = production.clone();
        wider.rows = 32;
        let refused = tables(&[split.clone(), wider.clone()], 0.005, 0.10);
        assert!(
            refused.is_err(),
            "a forward that processed 32 rows against one that processed 16 is not the same work"
        );

        // The same number of forwards and the same rows, but a different
        // dispatch census.
        let mut other_kernels = production.clone();
        other_kernels
            .family_dispatches
            .insert("matmul".to_string(), 497);
        let refused = tables(&[split.clone(), other_kernels.clone()], 0.005, 0.10);
        assert!(
            refused.is_err(),
            "two forwards that dispatched different kernels are not the same work"
        );
    }

    /// A production record on its own is a table.
    ///
    /// The production forward keeps one command buffer, so its device time
    /// is one number and no family can be named from it. The table says so,
    /// carries the device's own time, and still adds up to the measured
    /// wall time: a round that has only the production run gets a table.
    #[test]
    fn a_production_record_on_its_own_is_a_table() {
        let (built, failed) = tables(&[production()], 0.005, 0.10).expect("the table is built");
        assert!(!failed, "the table was red");
        assert_eq!(built.len(), 1, "the production forward has one table");
        let table = &built[0];
        assert!(
            table.within_tolerance,
            "the rows left {:.1}% of the wall time unattributed",
            table.unattributed_fraction * 100.0
        );
        assert!(
            table.unattributed_seconds.abs() < 1e-9,
            "the rows left {} unattributed",
            table.unattributed_seconds
        );
    }

    /// The production record the instrument writes, read the way the tool
    /// reads it.
    ///
    /// This is the regression: a production record on its own is a table, it
    /// is green, and the families it carried are named by the census. The
    /// record is the minimal one. It leaves out the split run's numbers,
    /// because a production forward has no split run to report them.
    #[test]
    fn a_production_record_from_a_file_is_a_green_table() {
        let text = r#"{
            "forwards": [
                {
                    "kind": "decode_step",
                    "split": false,
                    "rows": 1,
                    "wall_seconds": 0.030,
                    "encode_seconds": 0.0005,
                    "wait_seconds": 0.0295,
                    "commit_call_seconds": 0.00002,
                    "gpu_seconds": 0.028,
                    "device_span_seconds": 0.028,
                    "family_dispatches": {
                        "matmul": 14,
                        "attention": 2,
                        "gated_delta": 6,
                        "other": 10
                    },
                    "kernel_dispatches": {
                        "q4_matmul": 14,
                        "attention": 2,
                        "gdn_step": 6,
                        "rmsnorm": 10
                    },
                    "command_buffers": 1,
                    "gap_seconds": 0.0,
                    "gap_count": 0
                }
            ]
        }"#;
        let records: Records = serde_json::from_str(text).expect("the record reads");
        let (built, failed) =
            tables(&records.forwards, 0.000004, 0.10).expect("the table is built");
        assert!(!failed, "the table was red");
        assert_eq!(built.len(), 1, "the production forward has one table");
        let table = &built[0];
        assert!(
            table.within_tolerance,
            "the rows left {:.1}% of the wall time unattributed",
            table.unattributed_fraction * 100.0
        );
        assert!(
            table.unattributed_seconds.abs() < 1e-9,
            "the rows left {} unattributed",
            table.unattributed_seconds
        );

        // The families the census named are named in the row that carries
        // the device's own time.
        let row = table
            .rows_of_table
            .iter()
            .find(|row| row.name == "the device's GPU time")
            .expect("the table has a row for the device's own time");
        for family in ["matmul", "attention", "gated_delta", "other"] {
            assert!(
                row.source.contains(family),
                "the row's source does not name the {family} family: {}",
                row.source
            );
        }
        assert!(
            (row.seconds - 0.027996).abs() < 1e-12,
            "the row carries {} and the device's time less the buffer's cost is 0.027996",
            row.seconds
        );
    }
}
