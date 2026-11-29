//! The cold-read measurement harness.
//!
//! The specification leaves the tier's read method open: a direct read into a
//! staging buffer, or a mapped read. It says the choice is made by
//! measurement, and this module is that measurement.
//!
//! **Where it lives.** This is measurement tooling, not production code, so it
//! lives in the `cold-bench` bin target rather than in the library. The
//! library keeps its contract: no dependency, no `unsafe`, and no feature of
//! its own that would pull either in. The bin target is where a reader that
//! maps a file can exist, and the `cold-bench` feature is what brings it.
//!
//! **What it measures.** The four access patterns the specification names — a
//! cold hit, a warm hit, a small random read and a large sequential read — at
//! payload sizes the caller names, with the page cache dropped between runs.
//! For each pattern it records how long the read took and what the resident
//! set did, once per run, and it keeps the raw numbers rather than only the
//! summaries.
//!
//! **What it does not decide.** The harness reports; the tier keeps the read
//! method it has. The seam for another reader is [`PayloadReader`], so a
//! reader that maps a file can be measured without the tier growing a second
//! production read path ahead of the measurement.
//!
//! **The page cache.** macOS has no unprivileged way to drop it, so the
//! harness runs a command the caller names and records whether it worked. A
//! purge that failed means the number beside it is a warm number, and the
//! report says so rather than calling it cold.

use std::fs;
use std::io::{self, Read};
use std::os::unix::fs::FileExt;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::Instant;

use cache::cold::{ColdConfig, ColdEvent, ColdTier, RestorePoint};
use cache::namespace::Namespace;
use cache::page::Page;
use cache::restore::{GatedDelta, Snapshot};

// ---------------------------------------------------------------------------
// The verdict
// ---------------------------------------------------------------------------

/// What a measurement concluded.
///
/// The verdict is a name rather than a boolean, because "it did not run" and
/// "it ran and the answer was no" are different facts and a reader of the
/// report has to be able to tell them apart.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Verdict {
    /// Every case ran, and its numbers are in the report.
    Measured,
    /// Some case could not run, so the report does not cover everything.
    Incomplete,
    /// There is no reader for this method here, so nothing was measured.
    Unavailable,
}

impl Verdict {
    /// The name the report carries.
    pub fn name(self) -> &'static str {
        match self {
            Self::Measured => "measured",
            Self::Incomplete => "incomplete",
            Self::Unavailable => "unavailable",
        }
    }
}

// ---------------------------------------------------------------------------
// The reader seam
// ---------------------------------------------------------------------------

/// How a payload is read for the measurement.
///
/// The tier reads a payload with an ordinary file read into a buffer it owns.
/// That is the method this harness measures first. The other method the
/// specification leaves open reads the file through a mapping, and a mapping
/// needs a reader the cache crate may not have, so the seam is here rather
/// than the choice.
pub trait PayloadReader {
    /// The name the report carries for this method.
    fn name(&self) -> &'static str;

    /// Read `length` bytes at `offset` from `path`.
    fn read_at(&mut self, path: &Path, offset: u64, length: u64) -> io::Result<Vec<u8>>;

    /// Read the whole of `path`.
    fn read_all(&mut self, path: &Path) -> io::Result<Vec<u8>>;
}

/// The method the tier uses today: an ordinary read into a buffer it owns.
///
/// This is the tier's own read, and the report says so. It is not a claim
/// about the production read method, which the specification leaves open.
#[derive(Debug, Default, Clone, Copy)]
pub struct DirectReader;

impl PayloadReader for DirectReader {
    fn name(&self) -> &'static str {
        "direct"
    }

    fn read_at(&mut self, path: &Path, offset: u64, length: u64) -> io::Result<Vec<u8>> {
        let file = fs::File::open(path)?;
        let mut buffer = vec![0u8; usize::try_from(length).unwrap_or(usize::MAX)];
        let mut filled = 0usize;
        while filled < buffer.len() {
            let read = file.read_at(&mut buffer[filled..], offset + filled as u64)?;
            if read == 0 {
                break;
            }
            filled += read;
        }
        buffer.truncate(filled);
        Ok(buffer)
    }

    fn read_all(&mut self, path: &Path) -> io::Result<Vec<u8>> {
        let mut file = fs::File::open(path)?;
        let mut buffer = Vec::new();
        file.read_to_end(&mut buffer)?;
        Ok(buffer)
    }
}

// ---------------------------------------------------------------------------
// The page cache
// ---------------------------------------------------------------------------

/// The command that drops the machine's page cache.
///
/// The command runs through the shell, because the caller names it in the
/// form they would type. What the harness records is whether it worked: a
/// purge that failed means the number beside it is a warm number.
#[derive(Debug, Clone)]
pub struct Purge {
    command: String,
}

impl Purge {
    /// A purge that runs `command` through the shell.
    pub fn new(command: impl Into<String>) -> Self {
        Self {
            command: command.into(),
        }
    }

    /// The command this purge runs.
    pub fn command(&self) -> &str {
        &self.command
    }

    /// Run the purge and report what happened.
    pub fn run(&self) -> PurgeOutcome {
        match Command::new("sh").arg("-c").arg(&self.command).output() {
            Ok(output) => PurgeOutcome {
                command: self.command.clone(),
                attempted: true,
                exit_status: output.status.code(),
                stderr: String::from_utf8_lossy(&output.stderr).trim().to_owned(),
            },
            Err(error) => PurgeOutcome {
                command: self.command.clone(),
                attempted: true,
                exit_status: None,
                stderr: error.to_string(),
            },
        }
    }
}

/// What one purge did.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PurgeOutcome {
    /// The command that was named.
    pub command: String,
    /// Whether a command was run at all.
    ///
    /// A warm measurement runs no purge, and that is a different fact from a
    /// purge that was named and could not be run. The report keeps them
    /// apart rather than leaving a null that reads as either.
    pub attempted: bool,
    /// Its exit status, or `None` when it did not run at all.
    pub exit_status: Option<i32>,
    /// What it wrote to its error stream.
    pub stderr: String,
}

impl PurgeOutcome {
    /// A purge that was never attempted.
    pub fn not_attempted(command: impl Into<String>) -> Self {
        Self {
            command: command.into(),
            attempted: false,
            exit_status: None,
            stderr: String::new(),
        }
    }

    /// Whether the page cache is genuinely cold after this.
    ///
    /// A purge that did not run, or that failed, leaves the cache as it was.
    pub fn dropped(&self) -> bool {
        self.attempted && self.exit_status == Some(0)
    }

    /// What happened, by name.
    ///
    /// The report carries the name beside the exit status, because a null
    /// exit status alone does not say whether the command was refused or was
    /// never there.
    pub fn outcome(&self) -> &'static str {
        if !self.attempted {
            return "not attempted";
        }
        match self.exit_status {
            Some(0) => "dropped",
            Some(_) => "failed",
            None => "did not run",
        }
    }

    /// What a reader needs to know about a number taken after this.
    ///
    /// The failures are different facts and the report keeps them apart: a
    /// command that was never there, one that could not be run, and one that
    /// ran and was refused. All three leave the number warm, and all three
    /// name the command so the reader can see which.
    pub fn note(&self) -> String {
        if self.dropped() {
            return String::new();
        }
        let why = match self.outcome() {
            "not attempted" => "no purge was run before this measurement".to_owned(),
            "did not run" => {
                format!("the command {} did not run: {}", self.command, self.stderr)
            }
            _ => format!(
                "the command {} failed with status {}: {}",
                self.command,
                self.exit_status.unwrap_or_default(),
                self.stderr
            ),
        };
        format!("the page cache was not dropped, so this number is a warm number: {why}")
    }
}

/// This process's resident set size, in bytes.
///
/// The cache crate may not ask the kernel for it, so the harness asks `ps`,
/// which every macOS has. The raw answer is kept beside the number so a
/// reader can see where it came from.
pub fn resident_bytes() -> Option<u64> {
    let pid = std::process::id().to_string();
    let output = Command::new("ps")
        .args(["-o", "rss=", "-p", &pid])
        .output()
        .ok()?;
    let kib: u64 = String::from_utf8_lossy(&output.stdout)
        .split_whitespace()
        .next()?
        .parse()
        .ok()?;
    Some(kib.saturating_mul(1024))
}

// ---------------------------------------------------------------------------
// What to measure
// ---------------------------------------------------------------------------

/// One payload size to measure.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TierSpec {
    /// The label the report carries.
    pub label: String,
    /// The tier's disk capacity, in bytes.
    ///
    /// The tier is a capacity, not one payload. The harness fills it with as
    /// many entries of the configured size as it holds, because a tier that
    /// holds one entry is a tier whose whole contents fit in the page cache,
    /// and a cold measurement of that is not cold.
    pub capacity_bytes: u64,
}

/// How the harness runs.
#[derive(Debug, Clone)]
pub struct Options {
    /// The directory the tier owns.
    pub root: PathBuf,
    /// How many times each case runs.
    pub runs: usize,
    /// The bytes one page holds.
    pub page_bytes: usize,
    /// The tokens one page covers.
    pub page_size: usize,
    /// The tokens one entry holds.
    ///
    /// An entry is what the tier stores: the attention pages of one context
    /// plus the gated-delta snapshot that goes with them.
    pub entry_tokens: usize,
    /// The bytes the snapshot's convolution state holds.
    pub snapshot_convolution_bytes: usize,
    /// The bytes the snapshot's recurrent state holds.
    pub snapshot_recurrent_bytes: usize,
    /// The fewest tokens a restore point may have.
    pub min_tokens: usize,
    /// The command that drops the page cache.
    pub purge: String,
}

impl Options {
    /// The bytes one page costs in the payload, over its own contents.
    fn page_cost(&self) -> u64 {
        // Eight bytes of identity, four of length, and the page's bytes.
        12 + self.page_bytes as u64
    }

    /// The bytes a payload of `pages` pages occupies.
    ///
    /// The payload is the token list, the page table, the pages themselves and
    /// one snapshot. The token list and the table both grow with the page
    /// count, because a point that covers `pages` pages covers
    /// `pages * page_size` tokens.
    fn payload_len(&self, pages: usize) -> u64 {
        let fixed =
            26 + self.snapshot_convolution_bytes as u64 + self.snapshot_recurrent_bytes as u64;
        let per_page = 4 * self.page_size as u64 + 4 + self.page_cost();
        fixed + pages as u64 * per_page
    }

    /// The pages one entry holds.
    fn entry_pages(&self) -> usize {
        self.entry_tokens / self.page_size
    }

    /// The bytes one entry's payload occupies.
    fn entry_bytes(&self) -> u64 {
        self.payload_len(self.entry_pages())
    }

    /// The queue a tier must hold to accept one entry.
    ///
    /// The tier refuses a payload the queue cannot hold, and one entry is
    /// what the harness submits at a time. The bound itself is the tier's
    /// own and stays; this only says how big the queue has to be for the
    /// measurement to be possible at all.
    fn queue_bytes_for(&self, entry_bytes: u64) -> u64 {
        entry_bytes.saturating_mul(2).saturating_add(1 << 20)
    }
}

// ---------------------------------------------------------------------------
// The report
// ---------------------------------------------------------------------------

/// One run of one case.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Run {
    /// How long the read took, in microseconds.
    pub latency_us: u64,
    /// The resident set before the read.
    pub rss_before_bytes: u64,
    /// The resident set while the read's bytes were held.
    pub rss_peak_bytes: u64,
    /// The resident set after the read's bytes were released.
    pub rss_released_bytes: u64,
    /// How many bytes the read moved.
    pub bytes_read: u64,
}

/// One access pattern's measurements.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CaseMeasurement {
    /// The pattern's name.
    pub case: &'static str,
    /// What the measurement concluded.
    pub verdict: Verdict,
    /// The raw runs.
    pub runs: Vec<Run>,
    /// The purge that ran before the runs.
    pub purge: PurgeOutcome,
    /// What the reader needs to know about the numbers.
    pub note: String,
}

/// One restore through the tier's own read path.
///
/// The tier has one read method today, so a restore is the same for every
/// method in the report. It is here because it is the number the engine would
/// see, and a reader of the report needs it beside the per-method numbers.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Restore {
    /// What the restore cost.
    pub run: Run,
    /// The purge that ran before it.
    ///
    /// Every restore carries one. A restore that ran no purge says so by
    /// name, so a reader never has to read a null and wonder whether it
    /// means "not attempted" or "the command failed".
    pub purge: PurgeOutcome,
    /// What the measurement concluded.
    pub verdict: Verdict,
    /// What the reader needs to know about the numbers.
    pub note: String,
}

/// The tier's own end-to-end restore, measured once.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TierRestore {
    /// The restore of one entry after the page cache was dropped.
    pub cold: Option<Restore>,
    /// The restore of one entry with the page cache warm.
    pub warm: Option<Restore>,
    /// The restore of every entry the tier holds, after the page cache was
    /// dropped.
    ///
    /// This is the aggregate the filled tier exists for. A tier that holds
    /// one entry answers from the page cache whether the cache was dropped or
    /// not, so the cold case is only cold when the tier holds more than the
    /// cache can keep.
    pub aggregate_cold: Option<Restore>,
}

/// One tier's report.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TierReport {
    /// The label the caller gave.
    pub label: String,
    /// The tier's disk capacity.
    pub capacity_bytes: u64,
    /// How many entries filled it.
    pub entry_count: usize,
    /// One entry's payload bytes, as the harness computed them.
    pub entry_bytes: u64,
    /// What one entry costs the tier: its payload and its record.
    pub entry_demand: u64,
    /// One entry's payload file on disk, as the reader will see it.
    pub entry_file_bytes: u64,
    /// One entry's pages.
    pub page_count: usize,
    /// One entry's tokens.
    pub token_count: usize,
    /// What the tier holds on disk.
    pub disk_bytes: u64,
    /// The queue the tier was given, in bytes.
    ///
    /// The tier refuses a payload the queue cannot hold. The report names the
    /// queue so a reader can see what the tier was allowed to accept.
    pub queue_bytes: u64,
    /// Why the fill stopped, when it stopped before the tier was full.
    ///
    /// A tier that cannot take one more entry but holds some is a
    /// measurement, not a failure. The report says so and names the entries
    /// it holds.
    pub fill_note: String,
    /// The access patterns.
    pub cases: Vec<CaseMeasurement>,
    /// The tier's own restore.
    pub tier_restore: TierRestore,
}

/// One method's report.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Report {
    /// The method's name.
    pub method: String,
    /// What the measurement concluded.
    pub verdict: Verdict,
    /// Why it concluded that, when it did not measure.
    pub reason: String,
    /// How many runs each case had.
    pub runs: usize,
    /// The purge command.
    pub purge_command: String,
    /// The directory this method's tier owns.
    ///
    /// Each method gets a tier of its own, so one method's files do not
    /// count against the next method's quota.
    pub root: String,
    /// The tiers.
    pub tiers: Vec<TierReport>,
}

// ---------------------------------------------------------------------------
// The measurement
// ---------------------------------------------------------------------------

/// Measure one read method over the tiers the caller names.
pub fn measure(reader: &mut dyn PayloadReader, options: &Options, specs: &[TierSpec]) -> Report {
    let mut tiers = Vec::new();
    let mut verdict = Verdict::Measured;
    for spec in specs {
        match measure_tier(reader, options, spec) {
            Ok(tier) => {
                if tier
                    .cases
                    .iter()
                    .any(|case| case.verdict != Verdict::Measured)
                {
                    verdict = Verdict::Incomplete;
                }
                tiers.push(tier);
            }
            Err(error) => {
                // The tier refused the first entry, so the fill stopped
                // there. The reason belongs in both places: the field that
                // says why the fill stopped, and the case that carries it.
                let reason = format!("the tier could not be filled: {error}");
                verdict = Verdict::Incomplete;
                tiers.push(TierReport {
                    label: spec.label.clone(),
                    capacity_bytes: spec.capacity_bytes,
                    entry_count: 0,
                    entry_bytes: options.entry_bytes(),
                    entry_demand: 0,
                    entry_file_bytes: 0,
                    page_count: 0,
                    token_count: 0,
                    disk_bytes: 0,
                    queue_bytes: 0,
                    cases: vec![CaseMeasurement {
                        case: "materialise",
                        verdict: Verdict::Incomplete,
                        runs: Vec::new(),
                        purge: PurgeOutcome::not_attempted(options.purge.clone()),
                        note: reason.clone(),
                    }],
                    fill_note: reason,
                    tier_restore: TierRestore {
                        cold: None,
                        warm: None,
                        aggregate_cold: None,
                    },
                });
            }
        }
    }
    Report {
        method: reader.name().to_owned(),
        verdict,
        reason: String::new(),
        runs: options.runs,
        purge_command: options.purge.clone(),
        root: options.root.display().to_string(),
        tiers,
    }
}

/// Measure one tier: a disk capacity filled with entries.
///
/// The tier is a capacity, not one payload. The harness fills it with as
/// many entries of the configured size as it holds, and then measures both
/// the read methods over one entry and the tier's own restore over all of
/// them. A tier holding one entry is a tier whose contents fit in the page
/// cache, and a cold measurement of that is not cold.
fn measure_tier(
    reader: &mut dyn PayloadReader,
    options: &Options,
    spec: &TierSpec,
) -> io::Result<TierReport> {
    let entry_pages = options.entry_pages();
    let entry_tokens = entry_pages * options.page_size;
    let entry_bytes = options.entry_bytes();
    if entry_pages == 0 || entry_bytes == 0 {
        return Err(io::Error::other("an entry of no pages has no payload"));
    }
    // The demand of one entry: its payload and the record that goes with it.
    // The tier charges the demand against its quota, so the demand is what
    // decides how many entries the tier holds. The payload alone would
    // overcount the tier's room.
    let probe = build_point(
        options,
        &Namespace::new("cold-bench", "cold-bench", "probe").with_salt("cold-bench"),
        entry_pages,
        &(0..entry_tokens)
            .map(|token| token as u32)
            .collect::<Vec<u32>>(),
    )?;
    if probe.payload_bytes() != entry_bytes {
        return Err(io::Error::other(
            "the payload length the harness expects is not the tier's",
        ));
    }
    let entry_demand = probe.disk_demand();
    drop(probe);

    // How many entries the harness expects the tier to hold. This is the
    // harness's arithmetic, and the tier's own accounting is the authority.
    // The loop therefore asks for one more than this and stops when the tier
    // refuses, rather than trusting the count and throwing away the entries
    // that did land.
    let expected = usize::try_from(spec.capacity_bytes / entry_demand).unwrap_or(usize::MAX) + 2;

    let queue_bytes = options.queue_bytes_for(entry_bytes);
    let mut tier = open_tier(options, spec, queue_bytes)?;
    let mut entries: Vec<(Namespace, Vec<u32>)> = Vec::new();
    let mut fill_note = String::new();
    for index in 0..expected {
        // Each entry gets its own namespace, so the tier stores them side by
        // side rather than as depths of one another. Every entry is then the
        // same size, and the aggregate over them is a count of one number.
        let namespace = Namespace::new("cold-bench", "cold-bench", format!("entry-{index}"))
            .with_salt("cold-bench");
        let token_ids: Vec<u32> = (0..entry_tokens).map(|token| token as u32).collect();
        let point = build_point(options, &namespace, entry_pages, &token_ids)?;
        // The harness's own arithmetic and the tier's must agree, or the size
        // the report names is not the size that was measured.
        if point.payload_bytes() != entry_bytes {
            return Err(io::Error::other(
                "the payload length the harness expects is not the tier's",
            ));
        }
        // The tier refuses the entry when it has no room for it. That is the
        // end of the fill, not the end of the measurement.
        let reservation = match tier.reserve(point.disk_demand()) {
            Ok(reservation) => reservation,
            Err(error) => {
                fill_note = format!("the tier refused another entry: {error}");
                break;
            }
        };
        if let Err(error) = tier.submit(point, reservation, 0) {
            fill_note = format!("the tier refused another entry: {error}");
            break;
        }
        if let Err(error) = wait_for_persist(&mut tier) {
            fill_note = format!("an entry did not land: {error}");
            break;
        }
        entries.push((namespace, token_ids));
    }
    // A tier that holds nothing is not a measurement. A tier that holds some
    // is, and the report says how many it holds.
    if entries.is_empty() {
        return Err(io::Error::other(format!(
            "a tier of {} bytes cannot hold one entry of {entry_demand} bytes",
            spec.capacity_bytes
        )));
    }

    let disk_bytes = tier.disk_bytes();
    let path = tier
        .payload_path(&entries[0].0, entry_tokens)
        .ok_or_else(|| io::Error::other("the tier holds no payload file"))?;
    tier.shutdown();

    let payload_bytes = fs::metadata(&path)?.len();
    let purge = Purge::new(options.purge.clone());

    let cases = vec![
        measure_case(reader, &path, "cold_hit", &purge, options, true)?,
        measure_case(reader, &path, "warm_hit", &purge, options, false)?,
        measure_small_random_read(reader, &path, &purge, options)?,
        measure_large_sequential_read(reader, &path, &purge, options)?,
    ];

    let tier_restore = measure_tier_restore(options, spec, queue_bytes, &entries)?;

    Ok(TierReport {
        label: spec.label.clone(),
        capacity_bytes: spec.capacity_bytes,
        entry_count: entries.len(),
        entry_bytes,
        entry_demand,
        entry_file_bytes: payload_bytes,
        page_count: entry_pages,
        token_count: entry_tokens,
        disk_bytes,
        queue_bytes,
        fill_note,
        cases,
        tier_restore,
    })
}

/// Wait for the worker to publish what was submitted.
///
/// The worker waits out the publication delay, and the clock is the one the
/// caller passes, so the delay costs no wall time here.
fn wait_for_persist(tier: &mut ColdTier) -> io::Result<()> {
    let mut clock = 0u64;
    for _ in 0..10_000 {
        clock = clock.saturating_add(1_000);
        for event in tier.tick(clock) {
            if matches!(event, ColdEvent::Persisted { .. }) {
                return Ok(());
            }
        }
        std::thread::sleep(std::time::Duration::from_millis(1));
    }
    Err(io::Error::other("the payload did not land"))
}

/// Build a restore point of `pages` pages.
fn build_point(
    options: &Options,
    namespace: &Namespace,
    pages: usize,
    token_ids: &[u32],
) -> io::Result<RestorePoint> {
    let mut handles = Vec::with_capacity(pages);
    for index in 0..pages {
        let bytes = vec![0u8; options.page_bytes];
        handles.push(Page::new(index as u64, bytes));
    }
    let state = GatedDelta {
        convolution: vec![0u8; options.snapshot_convolution_bytes],
        recurrent: vec![0u8; options.snapshot_recurrent_bytes],
    };
    let snapshot = Snapshot::complete(token_ids.len(), state);
    RestorePoint::new(
        namespace,
        token_ids,
        &handles,
        Some(snapshot),
        options.page_size,
        options.page_size,
    )
    .map_err(|error| io::Error::other(error.to_string()))
}

/// Open a tier that holds the entries the harness is about to write.
///
/// The quota is the tier's capacity. The queue has to be able to hold one
/// entry, because that is what the harness submits at a time; the tier's
/// bound itself is the tier's own and stays.
fn open_tier(options: &Options, spec: &TierSpec, queue_bytes: u64) -> io::Result<ColdTier> {
    // The quota is the tier's capacity. Headroom here would let the tier
    // hold more than the size the caller asked for, and the count the
    // report names would be a number the tier never agreed to.
    let quota = spec.capacity_bytes;
    let config = ColdConfig::builder()
        .persistent_restore()
        .root(options.root.clone())
        .disk_quota(quota)
        .queue_bytes(queue_bytes)
        .page_size(options.page_size)
        .grid(options.page_size)
        .min_tokens(options.min_tokens)
        .build()
        .map_err(|error| io::Error::other(error.to_string()))?;
    ColdTier::open(config).map_err(|error| io::Error::other(error.to_string()))
}

/// Measure one access pattern over the payload.
fn measure_case(
    reader: &mut dyn PayloadReader,
    path: &Path,
    case: &'static str,
    purge: &Purge,
    options: &Options,
    cold: bool,
) -> io::Result<CaseMeasurement> {
    let mut runs = Vec::new();
    let mut last = PurgeOutcome::not_attempted(purge.command().to_owned());
    for _ in 0..options.runs {
        if cold {
            last = purge.run();
        }
        let before = resident_bytes().unwrap_or(0);
        let started = Instant::now();
        let bytes = reader.read_all(path)?;
        let latency = started.elapsed();
        let peak = resident_bytes().unwrap_or(0);
        drop(bytes);
        let released = resident_bytes().unwrap_or(0);
        runs.push(Run {
            latency_us: u64::try_from(latency.as_micros()).unwrap_or(u64::MAX),
            rss_before_bytes: before,
            rss_peak_bytes: peak,
            rss_released_bytes: released,
            bytes_read: fs::metadata(path)?.len(),
        });
    }
    // A case that ran on a warm page cache says so, and says why the drop
    // did not happen. The warm case says it too: it is the warm measurement,
    // and a reader should not have to know which case is which to see it.
    let note = last.note();
    let verdict = if cold && !last.dropped() {
        Verdict::Incomplete
    } else {
        Verdict::Measured
    };
    Ok(CaseMeasurement {
        case,
        verdict,
        runs,
        purge: last,
        note,
    })
}

/// Measure a small read at an offset that moves between runs.
fn measure_small_random_read(
    reader: &mut dyn PayloadReader,
    path: &Path,
    purge: &Purge,
    options: &Options,
) -> io::Result<CaseMeasurement> {
    const SMALL_READ: u64 = 4096;
    let size = fs::metadata(path)?.len();
    let mut runs = Vec::new();
    let mut last = PurgeOutcome::not_attempted(purge.command().to_owned());
    for index in 0..options.runs {
        last = purge.run();
        // The offset moves so the read is not always the same bytes.
        let span = size.saturating_sub(SMALL_READ).max(1);
        let offset = span.saturating_mul(index as u64) / options.runs.max(1) as u64;
        let before = resident_bytes().unwrap_or(0);
        let started = Instant::now();
        let bytes = reader.read_at(path, offset, SMALL_READ)?;
        let latency = started.elapsed();
        let read = bytes_len(&bytes);
        let peak = resident_bytes().unwrap_or(0);
        drop(bytes);
        let released = resident_bytes().unwrap_or(0);
        runs.push(Run {
            latency_us: u64::try_from(latency.as_micros()).unwrap_or(u64::MAX),
            rss_before_bytes: before,
            rss_peak_bytes: peak,
            rss_released_bytes: released,
            bytes_read: read,
        });
    }
    let dropped = last.dropped();
    let verdict = if dropped {
        Verdict::Measured
    } else {
        Verdict::Incomplete
    };
    let note = last.note();
    Ok(CaseMeasurement {
        case: "small_random_read",
        verdict,
        runs,
        purge: last,
        note,
    })
}

/// Measure the whole payload read in one go.
fn measure_large_sequential_read(
    reader: &mut dyn PayloadReader,
    path: &Path,
    purge: &Purge,
    options: &Options,
) -> io::Result<CaseMeasurement> {
    measure_case(reader, path, "large_sequential_read", purge, options, true)
}

/// Measure the tier's own restore: one entry cold, one entry warm, and the
/// whole tier cold.
///
/// The aggregate is the number the filled tier exists for. A tier that holds
/// one entry answers from the page cache whether the cache was dropped or
/// not, so the cold case is only cold when the tier holds more than the
/// cache can keep.
fn measure_tier_restore(
    options: &Options,
    spec: &TierSpec,
    queue_bytes: u64,
    entries: &[(Namespace, Vec<u32>)],
) -> io::Result<TierRestore> {
    let mut tier = ColdTier::open(
        ColdConfig::builder()
            .persistent_restore()
            .root(options.root.clone())
            .disk_quota(spec.capacity_bytes)
            .queue_bytes(queue_bytes)
            .page_size(options.page_size)
            .grid(options.page_size)
            .min_tokens(options.min_tokens)
            .build()
            .map_err(|error| io::Error::other(error.to_string()))?,
    )
    .map_err(|error| io::Error::other(error.to_string()))?;

    let aggregate_cold = restore_all(&mut tier, entries, options)?;
    let cold = restore_once(&mut tier, &entries[0].0, &entries[0].1, options, true)?;
    let warm = restore_once(&mut tier, &entries[0].0, &entries[0].1, options, false)?;
    tier.shutdown();
    Ok(TierRestore {
        cold,
        warm,
        aggregate_cold,
    })
}

/// Restore every entry the tier holds, one after another, and report what
/// the whole pass cost.
///
/// Each entry is released before the next is asked for, so the resident set
/// the report carries is the peak of one entry rather than the sum of the
/// tier.
fn restore_all(
    tier: &mut ColdTier,
    entries: &[(Namespace, Vec<u32>)],
    options: &Options,
) -> io::Result<Option<Restore>> {
    let purge = Purge::new(options.purge.clone());
    let outcome = purge.run();
    let before = resident_bytes().unwrap_or(0);
    let started = Instant::now();
    let mut bytes_read = 0u64;
    let mut peak = before;
    for (namespace, tokens) in entries {
        let restored = restore_payload(tier, namespace, tokens)?;
        bytes_read = bytes_read.saturating_add(restored);
        peak = peak.max(resident_bytes().unwrap_or(0));
    }
    let latency = started.elapsed();
    let released = resident_bytes().unwrap_or(0);
    // A pass that ran on a warm page cache is not the cold measurement, and
    // the report says so rather than letting the number pass for one.
    let verdict = if outcome.dropped() {
        Verdict::Measured
    } else {
        Verdict::Incomplete
    };
    let note = outcome.note();
    Ok(Some(Restore {
        run: Run {
            latency_us: u64::try_from(latency.as_micros()).unwrap_or(u64::MAX),
            rss_before_bytes: before,
            rss_peak_bytes: peak,
            rss_released_bytes: released,
            bytes_read,
        },
        purge: outcome,
        verdict,
        note,
    }))
}

/// Restore once through the tier and report what it cost.
fn restore_once(
    tier: &mut ColdTier,
    namespace: &Namespace,
    tokens: &[u32],
    options: &Options,
    cold: bool,
) -> io::Result<Option<Restore>> {
    let purge = Purge::new(options.purge.clone());
    // A warm restore runs no purge, and the report says so by name rather
    // than leaving a null that could be read as a command that failed.
    let outcome = if cold {
        purge.run()
    } else {
        PurgeOutcome::not_attempted(purge.command().to_owned())
    };
    let before = resident_bytes().unwrap_or(0);
    let started = Instant::now();
    let bytes_read = restore_payload(tier, namespace, tokens)?;
    let latency = started.elapsed();
    let peak = resident_bytes().unwrap_or(0);
    let released = resident_bytes().unwrap_or(0);
    let note = outcome.note();
    // A restore that ran on a warm page cache is not the cold measurement,
    // and the report says so rather than letting the number pass for one.
    let verdict = if cold && !outcome.dropped() {
        Verdict::Incomplete
    } else {
        Verdict::Measured
    };
    Ok(Some(Restore {
        run: Run {
            latency_us: u64::try_from(latency.as_micros()).unwrap_or(u64::MAX),
            rss_before_bytes: before,
            rss_peak_bytes: peak,
            rss_released_bytes: released,
            bytes_read,
        },
        purge: outcome,
        verdict,
        note,
    }))
}

/// Ask the tier for one entry and wait for its answer.
///
/// Returns how many bytes the answer carried. The tier's read path is its
/// own, so the pages it brought back are the only place the count can come
/// from; a zero means the restore carried nothing.
fn restore_payload(tier: &mut ColdTier, namespace: &Namespace, tokens: &[u32]) -> io::Result<u64> {
    // The tier names the request itself, and the answer carries that name
    // back, so the answer is matched against the id the tier gave rather
    // than against the caller's.
    let request = tier
        .adopt(namespace, tokens, 0)
        .map_err(|error| io::Error::other(error.to_string()))?;
    let mut answered = None;
    let mut clock = 1_000u64;
    for _ in 0..100_000 {
        clock = clock.saturating_add(1_000);
        for event in tier.tick(clock) {
            if let ColdEvent::Adopted {
                request: answered_request,
                restore,
                ..
            } = event
            {
                if answered_request == request && restore.is_hit() {
                    answered = Some(restore);
                }
            }
        }
        if answered.is_some() {
            break;
        }
        std::thread::sleep(std::time::Duration::from_millis(1));
    }
    let bytes_read = answered.as_ref().map_or(0, |restore| {
        restore
            .pages()
            .iter()
            .map(|page| u64::try_from(page.bytes()).unwrap_or(u64::MAX))
            .sum()
    });
    drop(answered);
    Ok(bytes_read)
}

/// How many bytes a buffer holds.
fn bytes_len(bytes: &[u8]) -> u64 {
    bytes.len() as u64
}

// ---------------------------------------------------------------------------
// The report on disk
// ---------------------------------------------------------------------------

/// A JSON value, written by hand because the cache crate takes no dependency.
///
/// The report is the harness's only output, so it has to be readable by
/// something that is not this crate. The writer is small and only ever fed
/// numbers and strings this module controls, and a test pins what it writes.
#[derive(Debug, Clone, PartialEq)]
enum Json {
    Null,
    Bool(bool),
    Number(u64),
    Text(String),
    List(Vec<Json>),
    Object(Vec<(String, Json)>),
}

impl Json {
    /// Write this value, indented by `depth` spaces.
    fn write(&self, out: &mut String, depth: usize) {
        match self {
            Self::Null => out.push_str("null"),
            Self::Bool(value) => out.push_str(if *value { "true" } else { "false" }),
            Self::Number(value) => out.push_str(&value.to_string()),
            Self::Text(value) => out.push_str(&json_string(value)),
            Self::List(items) => {
                if items.is_empty() {
                    out.push_str("[]");
                    return;
                }
                out.push_str("[\n");
                for (index, item) in items.iter().enumerate() {
                    out.push_str(&" ".repeat(depth + 2));
                    item.write(out, depth + 2);
                    if index + 1 < items.len() {
                        out.push(',');
                    }
                    out.push('\n');
                }
                out.push_str(&" ".repeat(depth));
                out.push(']');
            }
            Self::Object(fields) => {
                if fields.is_empty() {
                    out.push_str("{}");
                    return;
                }
                out.push_str("{\n");
                for (index, (name, value)) in fields.iter().enumerate() {
                    out.push_str(&" ".repeat(depth + 2));
                    out.push_str(&json_string(name));
                    out.push_str(": ");
                    value.write(out, depth + 2);
                    if index + 1 < fields.len() {
                        out.push(',');
                    }
                    out.push('\n');
                }
                out.push_str(&" ".repeat(depth));
                out.push('}');
            }
        }
    }

    /// The value as the text a file would hold.
    fn to_pretty(&self) -> String {
        let mut out = String::new();
        self.write(&mut out, 0);
        out.push('\n');
        out
    }
}

/// A string as JSON, with the escapes JSON requires.
fn json_string(value: &str) -> String {
    let mut out = String::with_capacity(value.len() + 2);
    out.push('"');
    for character in value.chars() {
        match character {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            '\u{08}' => out.push_str("\\b"),
            '\u{0c}' => out.push_str("\\f"),
            control if (control as u32) < 0x20 => {
                out.push_str(&format!("\\u{:04x}", control as u32));
            }
            other => out.push(other),
        }
    }
    out.push('"');
    out
}

impl Report {
    /// A report for a method this build has no reader for.
    ///
    /// The report says so rather than staying silent, because a reader of the
    /// directory has to be able to tell "the mapped read was measured" from
    /// "the mapped read was never possible here".
    pub fn unavailable(method: &str, reason: &str) -> Self {
        Report {
            method: method.to_owned(),
            verdict: Verdict::Unavailable,
            reason: reason.to_owned(),
            runs: 0,
            purge_command: String::new(),
            root: String::new(),
            tiers: Vec::new(),
        }
    }

    /// The report as JSON.
    ///
    /// One document per method, so two methods are two files and a reader
    /// never has to tell them apart.
    pub fn to_json(&self) -> String {
        let tiers = self
            .tiers
            .iter()
            .map(|tier| {
                Json::Object(vec![
                    ("label".to_owned(), Json::Text(tier.label.clone())),
                    (
                        "capacity_bytes".to_owned(),
                        Json::Number(tier.capacity_bytes),
                    ),
                    (
                        "entry_count".to_owned(),
                        Json::Number(tier.entry_count as u64),
                    ),
                    ("entry_bytes".to_owned(), Json::Number(tier.entry_bytes)),
                    ("entry_demand".to_owned(), Json::Number(tier.entry_demand)),
                    (
                        "entry_file_bytes".to_owned(),
                        Json::Number(tier.entry_file_bytes),
                    ),
                    (
                        "page_count".to_owned(),
                        Json::Number(tier.page_count as u64),
                    ),
                    (
                        "token_count".to_owned(),
                        Json::Number(tier.token_count as u64),
                    ),
                    ("disk_bytes".to_owned(), Json::Number(tier.disk_bytes)),
                    ("queue_bytes".to_owned(), Json::Number(tier.queue_bytes)),
                    ("fill_note".to_owned(), Json::Text(tier.fill_note.clone())),
                    (
                        "cases".to_owned(),
                        Json::List(tier.cases.iter().map(case_to_json).collect()),
                    ),
                    (
                        "tier_restore".to_owned(),
                        Json::Object(vec![
                            (
                                "cold".to_owned(),
                                tier.tier_restore
                                    .cold
                                    .as_ref()
                                    .map_or(Json::Null, restore_to_json),
                            ),
                            (
                                "warm".to_owned(),
                                tier.tier_restore
                                    .warm
                                    .as_ref()
                                    .map_or(Json::Null, restore_to_json),
                            ),
                            (
                                "aggregate_cold".to_owned(),
                                tier.tier_restore
                                    .aggregate_cold
                                    .as_ref()
                                    .map_or(Json::Null, restore_to_json),
                            ),
                            (
                                "note".to_owned(),
                                Json::Text(
                                    "the tier's own read path, so it is the same for every method"
                                        .to_owned(),
                                ),
                            ),
                        ]),
                    ),
                ])
            })
            .collect();
        Json::Object(vec![
            ("lane".to_owned(), Json::Text("cold-read".to_owned())),
            ("method".to_owned(), Json::Text(self.method.clone())),
            (
                "verdict".to_owned(),
                Json::Text(self.verdict.name().to_owned()),
            ),
            ("reason".to_owned(), Json::Text(self.reason.clone())),
            ("runs".to_owned(), Json::Number(self.runs as u64)),
            (
                "purge_command".to_owned(),
                Json::Text(self.purge_command.clone()),
            ),
            ("root".to_owned(), Json::Text(self.root.clone())),
            ("tiers".to_owned(), Json::List(tiers)),
        ])
        .to_pretty()
    }
}

/// One case as JSON.
fn case_to_json(case: &CaseMeasurement) -> Json {
    let latencies: Vec<u64> = case.runs.iter().map(|run| run.latency_us).collect();
    Json::Object(vec![
        ("case".to_owned(), Json::Text(case.case.to_owned())),
        (
            "verdict".to_owned(),
            Json::Text(case.verdict.name().to_owned()),
        ),
        ("note".to_owned(), Json::Text(case.note.clone())),
        ("purge".to_owned(), purge_to_json(&case.purge)),
        (
            "latency_us".to_owned(),
            Json::List(latencies.iter().map(|value| Json::Number(*value)).collect()),
        ),
        (
            "latency_us_p50".to_owned(),
            Json::Number(percentile(&latencies, 50)),
        ),
        (
            "latency_us_p95".to_owned(),
            Json::Number(percentile(&latencies, 95)),
        ),
        (
            "runs".to_owned(),
            Json::List(case.runs.iter().map(run_to_json).collect()),
        ),
    ])
}

/// One restore as JSON.
///
/// The purge that ran before it is named, because a restore that ran on a
/// warm page cache is not the cold measurement and the report has to say so.
fn restore_to_json(restore: &Restore) -> Json {
    let mut fields = match run_to_json(&restore.run) {
        Json::Object(fields) => fields,
        _ => Vec::new(),
    };
    fields.push((
        "verdict".to_owned(),
        Json::Text(restore.verdict.name().to_owned()),
    ));
    fields.push(("note".to_owned(), Json::Text(restore.note.clone())));
    fields.push(("purge".to_owned(), purge_to_json(&restore.purge)));
    Json::Object(fields)
}

/// One purge as JSON.
fn purge_to_json(purge: &PurgeOutcome) -> Json {
    Json::Object(vec![
        ("command".to_owned(), Json::Text(purge.command.clone())),
        ("outcome".to_owned(), Json::Text(purge.outcome().to_owned())),
        (
            "exit_status".to_owned(),
            purge.exit_status.map_or(Json::Null, |status| {
                Json::Number(status.unsigned_abs() as u64)
            }),
        ),
        ("stderr".to_owned(), Json::Text(purge.stderr.clone())),
        ("page_cache_dropped".to_owned(), Json::Bool(purge.dropped())),
    ])
}

/// One run as JSON.
fn run_to_json(run: &Run) -> Json {
    Json::Object(vec![
        ("latency_us".to_owned(), Json::Number(run.latency_us)),
        (
            "rss_before_bytes".to_owned(),
            Json::Number(run.rss_before_bytes),
        ),
        (
            "rss_peak_bytes".to_owned(),
            Json::Number(run.rss_peak_bytes),
        ),
        (
            "rss_released_bytes".to_owned(),
            Json::Number(run.rss_released_bytes),
        ),
        ("bytes_read".to_owned(), Json::Number(run.bytes_read)),
    ])
}

/// The `percentile` of a set of samples, rounded down.
///
/// The samples are sorted first, so the answer does not depend on the order
/// the runs happened in. An empty set is zero, which says "nothing was
/// measured" rather than claiming a time nobody observed.
fn percentile(samples: &[u64], percentile: usize) -> u64 {
    if samples.is_empty() {
        return 0;
    }
    let mut sorted = samples.to_vec();
    sorted.sort_unstable();
    let index = (percentile * sorted.len()) / 100;
    sorted[index.min(sorted.len() - 1)]
}

#[cfg(test)]
mod tests {
    use super::{
        json_string, measure, percentile, DirectReader, Json, Options, PayloadReader, Purge,
        PurgeOutcome, TierSpec, Verdict,
    };
    use std::path::PathBuf;

    /// A directory this test owns, removed when the test ends.
    struct Root {
        path: PathBuf,
    }

    impl Root {
        fn new(name: &str) -> Self {
            let mut path = std::env::temp_dir();
            path.push(format!("cache-bench-{}-{name}", std::process::id()));
            let _ = std::fs::remove_dir_all(&path);
            std::fs::create_dir_all(&path).expect("a root this test owns");
            Self { path }
        }
    }

    impl Drop for Root {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.path);
        }
    }

    /// Options for a small tier, so the test runs in a moment.
    fn options(root: &Root) -> Options {
        Options {
            root: root.path.clone(),
            runs: 2,
            page_bytes: 4096,
            page_size: 32,
            // One page per entry, so a test tier holds a handful of entries
            // rather than hundreds and the test runs in a moment.
            entry_tokens: 32,
            snapshot_convolution_bytes: 512,
            snapshot_recurrent_bytes: 1024,
            min_tokens: 32,
            // The purge is a command that succeeds without touching the
            // machine's page cache, so the test does not need privileges.
            purge: "true".to_owned(),
        }
    }

    #[test]
    fn a_string_is_written_as_json_with_its_escapes() {
        assert_eq!(json_string("plain"), "\"plain\"");
        assert_eq!(json_string("a \"quote\""), "\"a \\\"quote\\\"\"");
        assert_eq!(json_string("a\\b"), "\"a\\\\b\"");
        assert_eq!(json_string("a\nb"), "\"a\\nb\"");
        assert_eq!(json_string("a\tb"), "\"a\\tb\"");
        assert_eq!(json_string("a\u{1}b"), "\"a\\u0001b\"");
    }

    #[test]
    fn a_json_document_is_written_with_its_shape() {
        let document = Json::Object(vec![
            ("name".to_owned(), Json::Text("direct".to_owned())),
            ("count".to_owned(), Json::Number(2)),
            ("empty".to_owned(), Json::List(Vec::new())),
            (
                "inner".to_owned(),
                Json::Object(vec![("flag".to_owned(), Json::Bool(true))]),
            ),
        ]);
        assert_eq!(
            document.to_pretty(),
            "{\n  \"name\": \"direct\",\n  \"count\": 2,\n  \"empty\": [],\n  \"inner\": {\n    \"flag\": true\n  }\n}\n"
        );
    }

    #[test]
    fn a_percentile_does_not_depend_on_the_order_the_runs_happened_in() {
        assert_eq!(percentile(&[30, 10, 20], 50), 20);
        assert_eq!(percentile(&[10, 20, 30], 50), 20);
        assert_eq!(percentile(&[10, 20, 30], 95), 30);
        assert_eq!(percentile(&[], 50), 0, "nothing measured is zero");
    }

    #[test]
    fn a_purge_that_did_not_run_leaves_the_cache_as_it_was() {
        let failed = Purge::new("false").run();
        assert!(!failed.dropped(), "a failed purge drops nothing");
        assert_eq!(failed.exit_status, Some(1));
        let succeeded = Purge::new("true").run();
        assert!(succeeded.dropped());
        assert_eq!(succeeded.exit_status, Some(0));
    }

    #[test]
    fn a_purge_names_why_the_page_cache_was_not_dropped() {
        // A command that ran and was refused.
        let failed = Purge::new("false").run();
        assert_eq!(failed.outcome(), "failed");
        let note = failed.note();
        assert!(note.contains("warm number"), "{note}");
        assert!(note.contains("failed with status 1"), "{note}");

        // A command that was never there. The harness runs the named command
        // through the shell, so this is a shell that reports it is not there.
        // This is the case the M2U leg hit: the purge was named at a path
        // the machine does not have.
        let missing = Purge::new("/usr/bin/a-command-that-is-not-there").run();
        assert_eq!(missing.outcome(), "failed");
        let note = missing.note();
        assert!(note.contains("warm number"), "{note}");
        assert!(
            note.contains("/usr/bin/a-command-that-is-not-there"),
            "and it names the command: {note}"
        );

        // A purge that was never attempted is a different fact from one that
        // failed, and the report keeps them apart.
        let none = PurgeOutcome::not_attempted("sudo purge");
        assert_eq!(none.outcome(), "not attempted");
        let note = none.note();
        assert!(note.contains("warm number"), "{note}");
        assert!(note.contains("no purge was run"), "{note}");

        // A command that worked leaves nothing to say.
        let worked = Purge::new("true").run();
        assert_eq!(worked.outcome(), "dropped");
        assert!(worked.note().is_empty());
    }

    #[test]
    fn the_direct_reader_reads_the_bytes_it_was_asked_for() {
        let root = Root::new("reader");
        let path = root.path.join("payload");
        let bytes: Vec<u8> = (0..64u8).collect();
        std::fs::write(&path, &bytes).expect("a file to read");
        let mut reader = DirectReader;
        assert_eq!(reader.name(), "direct");
        assert_eq!(
            reader.read_at(&path, 8, 4).expect("a range"),
            vec![8u8, 9, 10, 11]
        );
        assert_eq!(reader.read_all(&path).expect("the whole file"), bytes);
    }

    #[test]
    fn the_harness_measures_a_tier_and_says_so() {
        let root = Root::new("measure");
        let options = options(&root);
        let specs = vec![TierSpec {
            label: "64KiB".to_owned(),
            capacity_bytes: 64 << 10,
        }];
        let mut reader = DirectReader;
        let report = measure(&mut reader, &options, &specs);

        assert_eq!(report.verdict, Verdict::Measured, "{}", report.reason);
        assert_eq!(report.method, "direct");
        assert_eq!(report.tiers.len(), 1);
        let tier = &report.tiers[0];
        assert_eq!(tier.label, "64KiB");
        assert_eq!(tier.capacity_bytes, 64 << 10);
        assert!(tier.entry_bytes > 0, "an entry has a size");
        assert!(tier.entry_count > 0, "and the tier holds entries");
        assert!(tier.disk_bytes > 0, "and they are on disk");
        assert!(
            tier.page_count > 0 && tier.token_count > 0,
            "and an entry has pages and tokens"
        );

        // The four access patterns the specification names.
        let cases: Vec<&str> = tier.cases.iter().map(|case| case.case).collect();
        assert_eq!(
            cases,
            vec![
                "cold_hit",
                "warm_hit",
                "small_random_read",
                "large_sequential_read"
            ]
        );
        for case in &tier.cases {
            assert_eq!(
                case.verdict,
                Verdict::Measured,
                "{}: {}",
                case.case,
                case.note
            );
            assert_eq!(case.runs.len(), options.runs, "every case ran");
            assert!(
                case.runs.iter().all(|run| run.bytes_read > 0),
                "and every run moved bytes"
            );
        }

        // The tier's own restore is reported beside them.
        assert!(
            tier.tier_restore.cold.is_some(),
            "a cold restore was measured"
        );
        assert!(
            tier.tier_restore.warm.is_some(),
            "a warm restore was measured"
        );
        // A restore that carried no bytes would be a miss, not a restore, and
        // a counter that read zero would say nothing about what moved.
        for (label, restore) in [
            ("cold", &tier.tier_restore.cold),
            ("warm", &tier.tier_restore.warm),
            ("aggregate", &tier.tier_restore.aggregate_cold),
        ] {
            let restore = restore.as_ref().expect("the restore was measured");
            assert!(
                restore.run.bytes_read > 0,
                "the {label} restore carried bytes"
            );
        }

        // The aggregate is the whole tier, so it moved at least as many bytes
        // as one entry did.
        let aggregate = tier
            .tier_restore
            .aggregate_cold
            .as_ref()
            .expect("the aggregate was measured");
        let one = tier
            .tier_restore
            .cold
            .as_ref()
            .expect("the cold restore was measured");
        assert!(
            aggregate.run.bytes_read >= one.run.bytes_read,
            "the aggregate moved at least what one entry did"
        );

        // A restore that ran on a warm page cache says so, and says why.
        assert_eq!(
            aggregate.verdict,
            Verdict::Measured,
            "the purge worked, so the aggregate is a cold measurement"
        );
        assert_eq!(
            aggregate.purge.outcome(),
            "dropped",
            "and the report carries the purge that ran before it"
        );
        assert!(
            aggregate.note.is_empty(),
            "a purge that worked leaves nothing to say: {}",
            aggregate.note
        );

        // The report is JSON, and it says what it is.
        let json = report.to_json();
        assert!(json.contains("\"lane\": \"cold-read\""), "{json}");
        assert!(json.contains("\"method\": \"direct\""), "{json}");
        assert!(json.contains("\"verdict\": \"measured\""), "{json}");
        assert!(json.contains("\"page_cache_dropped\": true"), "{json}");
    }

    #[test]
    fn the_harness_reports_a_tier_it_could_not_fill() {
        let root = Root::new("too-small");
        let options = options(&root);
        // A capacity that cannot hold one entry.
        let specs = vec![TierSpec {
            label: "1KiB".to_owned(),
            capacity_bytes: 1 << 10,
        }];
        let mut reader = DirectReader;
        let report = measure(&mut reader, &options, &specs);
        assert_eq!(
            report.verdict,
            Verdict::Incomplete,
            "a tier that could not be filled is not a measurement"
        );
        assert_eq!(report.tiers.len(), 1);
        assert!(
            !report.tiers[0].cases[0].note.is_empty(),
            "and the report says why"
        );
        assert!(
            report.tiers[0].cases[0]
                .note
                .contains("cannot hold one entry"),
            "and the reason names what would not fit: {}",
            report.tiers[0].cases[0].note
        );
        assert!(
            !report.tiers[0].fill_note.is_empty(),
            "and the field that says why the fill stopped says it too"
        );
    }

    #[test]
    fn a_tier_is_filled_with_as_many_entries_as_it_holds() {
        let root = Root::new("fill");
        let options = options(&root);
        let capacity = 64 << 10;
        let specs = vec![TierSpec {
            label: "64KiB".to_owned(),
            capacity_bytes: capacity,
        }];
        let mut reader = DirectReader;
        let report = measure(&mut reader, &options, &specs);
        assert_eq!(report.verdict, Verdict::Measured, "{}", report.reason);
        let tier = &report.tiers[0];
        assert!(tier.entry_count > 0, "the tier holds entries");
        assert!(
            tier.disk_bytes as u64 >= tier.entry_bytes,
            "and they are on disk"
        );

        // The fill stopped because the tier refused one more entry, not
        // because the harness gave up. The entries it holds fit inside its
        // capacity, and one more would not.
        let held = tier.entry_count as u64 * tier.entry_demand;
        assert!(
            held <= capacity,
            "the entries the tier holds fit inside its capacity: {held} of {capacity}"
        );
        assert!(
            held + tier.entry_demand > capacity,
            "and one more entry would not fit"
        );
        assert!(
            tier.fill_note.contains("refused another entry"),
            "and the report says why the fill stopped: {}",
            tier.fill_note
        );
    }

    #[test]
    fn a_restore_that_ran_on_a_warm_page_cache_says_so() {
        let root = Root::new("warm");
        let mut options = options(&root);
        // A purge that runs and is refused, so every number below is warm.
        options.purge = "false".to_owned();
        let specs = vec![TierSpec {
            label: "64KiB".to_owned(),
            capacity_bytes: 64 << 10,
        }];
        let mut reader = DirectReader;
        let report = measure(&mut reader, &options, &specs);
        assert_eq!(
            report.verdict,
            Verdict::Incomplete,
            "a purge that was refused leaves the report incomplete"
        );
        let tier = &report.tiers[0];

        // Every case that claims to be cold says that it is not.
        for case in &tier.cases {
            if case.case == "warm_hit" {
                continue;
            }
            assert_eq!(case.verdict, Verdict::Incomplete, "{}", case.case);
            assert!(
                case.note.contains("warm number"),
                "{}: {}",
                case.case,
                case.note
            );
            assert_eq!(case.purge.outcome(), "failed", "{}", case.case);
        }

        // The aggregate is the number a reader of a device run looks at, so
        // it must not pass for a cold measurement when the purge failed.
        let aggregate = tier
            .tier_restore
            .aggregate_cold
            .as_ref()
            .expect("the aggregate was measured");
        assert_eq!(
            aggregate.verdict,
            Verdict::Incomplete,
            "the aggregate ran on a warm page cache"
        );
        assert!(
            aggregate.note.contains("warm number"),
            "and it says so: {}",
            aggregate.note
        );
        assert_eq!(aggregate.purge.outcome(), "failed");

        // A restore that ran no purge names that, rather than leaving a null
        // that reads like a command that failed.
        let warm = tier.tier_restore.warm.as_ref().expect("measured");
        assert_eq!(warm.purge.outcome(), "not attempted");
        assert_eq!(warm.verdict, Verdict::Measured);
    }

    #[test]
    fn a_tier_that_cannot_take_one_more_entry_is_still_a_measurement() {
        let root = Root::new("one-more");
        let options = options(&root);
        // A capacity that holds some entries and not one more.
        let specs = vec![TierSpec {
            label: "8KiB".to_owned(),
            capacity_bytes: 8 << 10,
        }];
        let mut reader = DirectReader;
        let report = measure(&mut reader, &options, &specs);
        assert_eq!(
            report.verdict,
            Verdict::Measured,
            "a tier that holds entries is a measurement: {}",
            report.reason
        );
        let tier = &report.tiers[0];
        assert!(tier.entry_count > 0, "the tier holds entries");
        assert!(
            tier.tier_restore.aggregate_cold.is_some(),
            "and the entries it holds were measured"
        );
        let aggregate = tier.tier_restore.aggregate_cold.as_ref().expect("measured");
        assert!(
            aggregate.run.bytes_read > 0,
            "and the aggregate moved the entries' bytes"
        );
    }
}
