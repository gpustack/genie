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

use crate::sys::{
    file_ubc_residency, reset_self_footprint_interval, self_memory_footprint, FileResidency,
    NocacheMode, ProcessMemoryFootprint,
};

/// Maximum UBC page residency fraction (`5%`) allowed for a file to be
/// classified as `PurgeStatus::NoCacheAssumedCold` via `mmap + mincore`.
const MAX_COLD_MINCORE_RESIDENCY: f64 = 0.05;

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

    /// Whether this reader bypasses the OS page cache (e.g. macOS `F_NOCACHE`).
    fn bypasses_page_cache(&self) -> bool {
        false
    }

    /// Read `length` bytes at `offset` from `path`.
    fn read_at(&mut self, path: &Path, offset: u64, length: u64) -> io::Result<Vec<u8>>;

    /// Read the whole of `path`.
    fn read_all(&mut self, path: &Path) -> io::Result<Vec<u8>>;

    /// Read the whole of `path` allowing OS page caching, used for the explicit
    /// `warm_hit` case so warm measurements genuinely exercise warm UBC hits.
    fn read_all_warm(&mut self, path: &Path) -> io::Result<Vec<u8>> {
        self.read_all(path)
    }
}

/// The method the tier uses today: an ordinary read into a buffer it owns.
///
/// Applies macOS `F_NOCACHE` by default unless configured with
/// `NocacheMode::AllowPageCache`.
#[derive(Debug, Default, Clone, Copy)]
pub struct DirectReader {
    pub nocache_mode: NocacheMode,
}

impl DirectReader {
    /// Construct a `DirectReader` with an explicit page-cache bypass mode.
    pub fn with_nocache_mode(nocache_mode: NocacheMode) -> Self {
        Self { nocache_mode }
    }
}

impl PayloadReader for DirectReader {
    fn name(&self) -> &'static str {
        "direct"
    }

    fn bypasses_page_cache(&self) -> bool {
        self.nocache_mode.bypasses_page_cache()
    }

    fn read_at(&mut self, path: &Path, offset: u64, length: u64) -> io::Result<Vec<u8>> {
        let file = fs::File::open(path)?;
        self.nocache_mode.apply(&file);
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
        self.nocache_mode.apply(&file);
        let mut buffer = Vec::new();
        file.read_to_end(&mut buffer)?;
        Ok(buffer)
    }

    fn read_all_warm(&mut self, path: &Path) -> io::Result<Vec<u8>> {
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
            Ok(output) => {
                let exit_status = output.status.code();
                let status = match exit_status {
                    Some(0) => PurgeStatus::Purged,
                    Some(_) => PurgeStatus::Failed,
                    None => PurgeStatus::DidNotRun,
                };
                PurgeOutcome {
                    command: self.command.clone(),
                    status,
                    attempted: true,
                    exit_status,
                    stderr: String::from_utf8_lossy(&output.stderr).trim().to_owned(),
                    mincore_resident_pct_tenths: None,
                    mincore_probe_error: None,
                }
            }
            Err(error) => PurgeOutcome {
                command: self.command.clone(),
                status: PurgeStatus::DidNotRun,
                attempted: true,
                exit_status: None,
                stderr: error.to_string(),
                mincore_resident_pct_tenths: None,
                mincore_probe_error: None,
            },
        }
    }
}

/// Classification of page-cache coldness before a measurement.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PurgeStatus {
    /// Privileged purge command ran and succeeded (`exit 0`).
    Purged,
    /// `F_NOCACHE` was active on write and read, and `mmap + mincore` verified
    /// `< 5%` UBC residency without requiring privileged `purge`.
    NoCacheAssumedCold,
    /// No purge was attempted (for example, an explicit warm case).
    NotAttempted,
    /// The purge command failed (or `mincore` detected warm UBC pages).
    Failed,
    /// The purge command could not be spawned.
    DidNotRun,
}

/// What one purge did.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PurgeOutcome {
    /// The command that was named.
    pub command: String,
    /// Structured coldness status.
    pub status: PurgeStatus,
    /// Whether a purge command was run at all.
    pub attempted: bool,
    /// Its exit status, or `None` when it did not run at all.
    pub exit_status: Option<i32>,
    /// What it wrote to its error stream.
    pub stderr: String,
    /// Optional `mincore` UBC residency percentage in tenths of a percent
    /// (e.g. `12` = `1.2%`) when verified under `F_NOCACHE`.
    pub mincore_resident_pct_tenths: Option<u64>,
    /// Optional error message if the post-read `mincore` probe failed.
    pub mincore_probe_error: Option<String>,
}

impl PurgeOutcome {
    /// A purge that was never attempted.
    pub fn not_attempted(command: impl Into<String>) -> Self {
        Self {
            command: command.into(),
            status: PurgeStatus::NotAttempted,
            attempted: false,
            exit_status: None,
            stderr: String::new(),
            mincore_resident_pct_tenths: None,
            mincore_probe_error: None,
        }
    }

    /// Coldness verified via `F_NOCACHE` + `mmap + mincore` residency probe
    /// when privileged `purge` was unavailable.
    pub fn nocache_assumed_cold(
        command: impl Into<String>,
        residency: FileResidency,
        failed_purge: &PurgeOutcome,
    ) -> Self {
        let pct_tenths = (residency.percent() * 10.0).round() as u64;
        Self {
            command: command.into(),
            status: PurgeStatus::NoCacheAssumedCold,
            attempted: failed_purge.attempted,
            exit_status: failed_purge.exit_status,
            stderr: failed_purge.stderr.clone(),
            mincore_resident_pct_tenths: Some(pct_tenths),
            mincore_probe_error: None,
        }
    }

    /// Whether the privileged purge command succeeded and dropped the cache.
    pub fn dropped(&self) -> bool {
        self.status == PurgeStatus::Purged
    }

    /// Whether the measurement is confirmed cold (either via privileged `purge`
    /// or via `F_NOCACHE` paired with `mincore` cold verification).
    pub fn is_cold(&self) -> bool {
        matches!(
            self.status,
            PurgeStatus::Purged | PurgeStatus::NoCacheAssumedCold
        )
    }

    /// What happened, by name.
    pub fn outcome(&self) -> &'static str {
        match self.status {
            PurgeStatus::Purged => "dropped",
            PurgeStatus::NoCacheAssumedCold => "nocache_assumed_cold",
            PurgeStatus::NotAttempted => "not attempted",
            PurgeStatus::Failed => "failed",
            PurgeStatus::DidNotRun => "did not run",
        }
    }

    /// What a reader needs to know about a number taken after this.
    pub fn note(&self) -> String {
        match self.status {
            PurgeStatus::Purged => String::new(),
            PurgeStatus::NoCacheAssumedCold => {
                let pct = self
                    .mincore_resident_pct_tenths
                    .map_or(0.0, |tenths| tenths as f64 / 10.0);
                format!(
                    "F_NOCACHE active (mincore verified {pct:.1}% resident in UBC); \
                     privileged purge unavailable ({})",
                    self.command
                )
            }
            PurgeStatus::NotAttempted => {
                "the page cache was not dropped, so this number is a warm number: \
                 no purge was run before this measurement"
                    .to_owned()
            }
            PurgeStatus::DidNotRun => format!(
                "the page cache was not dropped, so this number is a warm number: \
                 the command {} did not run: {}",
                self.command, self.stderr
            ),
            PurgeStatus::Failed => {
                let mincore_suffix = if let Some(err) = self.mincore_probe_error.as_deref() {
                    format!("; mincore post-read probe failed: {err}")
                } else if let Some(tenths) = self.mincore_resident_pct_tenths {
                    format!(
                        "; mincore measured {:.1}% resident in UBC (threshold < {:.1}%)",
                        tenths as f64 / 10.0,
                        MAX_COLD_MINCORE_RESIDENCY * 100.0
                    )
                } else {
                    String::new()
                };
                format!(
                    "the page cache was not dropped, so this number is a warm number: \
                     the command {} failed with status {}: {}{mincore_suffix}",
                    self.command,
                    self.exit_status.unwrap_or_default(),
                    self.stderr
                )
            }
        }
    }
}

/// Inspect aggregated UBC page residency across `paths` via `mmap + mincore`.
fn aggregate_ubc_residency(paths: &[&Path]) -> io::Result<FileResidency> {
    let mut total = FileResidency::default();
    for path in paths {
        let one = file_ubc_residency(path)?;
        total.resident_pages = total.resident_pages.saturating_add(one.resident_pages);
        total.total_pages = total.total_pages.saturating_add(one.total_pages);
    }
    Ok(total)
}

/// Ensure a cold measurement precondition: try `purge` first, and if privileged
/// `purge` is unavailable while `F_NOCACHE` is active (`bypass_ubc == true`),
/// verify coldness via `mmap + mincore` (`< 5%` resident) and report
/// `PurgeStatus::NoCacheAssumedCold`.
fn prepare_cold_read(purge: &Purge, paths: &[&Path], bypass_ubc: bool) -> PurgeOutcome {
    let mut outcome = purge.run();
    if outcome.dropped() || !bypass_ubc {
        return outcome;
    }
    if let Ok(residency) = aggregate_ubc_residency(paths) {
        let pct_tenths = (residency.percent() * 10.0).round() as u64;
        if residency.total_pages > 0 && residency.fraction() < MAX_COLD_MINCORE_RESIDENCY {
            return PurgeOutcome::nocache_assumed_cold(purge.command(), residency, &outcome);
        }
        outcome.mincore_resident_pct_tenths = Some(pct_tenths);
    }
    outcome
}

/// Apply a post-read `mincore` residency observation to a `NoCacheAssumedCold`
/// outcome, demoting it to [`PurgeStatus::Failed`] if the timed read
/// repopulated UBC (for example on a filesystem that declined fail-open
/// `F_NOCACHE`).
fn apply_post_read_residency(outcome: &mut PurgeOutcome, residency: FileResidency) {
    if outcome.status != PurgeStatus::NoCacheAssumedCold {
        return;
    }
    let pct_tenths = (residency.percent() * 10.0).round() as u64;
    outcome.mincore_resident_pct_tenths = Some(
        outcome
            .mincore_resident_pct_tenths
            .map_or(pct_tenths, |prev| prev.max(pct_tenths)),
    );
    if residency.total_pages > 0 && residency.fraction() >= MAX_COLD_MINCORE_RESIDENCY {
        outcome.status = PurgeStatus::Failed;
    }
}

/// Apply the result of a post-read `mincore` probe to a `NoCacheAssumedCold`
/// outcome, failing closed to [`PurgeStatus::Failed`] if the probe errors so
/// a failed check never silently passes as cold.
fn apply_post_read_probe_result(outcome: &mut PurgeOutcome, result: io::Result<FileResidency>) {
    if outcome.status != PurgeStatus::NoCacheAssumedCold {
        return;
    }
    match result {
        Ok(residency) => apply_post_read_residency(outcome, residency),
        Err(err) => {
            outcome.status = PurgeStatus::Failed;
            outcome.mincore_probe_error = Some(err.to_string());
        }
    }
}

/// Probe `mmap + mincore` after a timed read (outside the latency window) when
/// coldness relied on [`PurgeStatus::NoCacheAssumedCold`].
fn verify_post_read_cold(outcome: &mut PurgeOutcome, paths: &[&Path]) {
    if outcome.status != PurgeStatus::NoCacheAssumedCold {
        return;
    }
    apply_post_read_probe_result(outcome, aggregate_ubc_residency(paths));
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
    /// Page-cache bypass mode (`F_NOCACHE` default, `F_NOCACHE_EXT`, or
    /// `AllowPageCache` via `--allow-page-cache`).
    pub nocache_mode: NocacheMode,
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
    /// XNU `ri_phys_footprint` before the read (0 on non-macOS).
    pub phys_footprint_before_bytes: u64,
    /// XNU kernel-tracked `ri_interval_max_phys_footprint` peak during the read (0 on non-macOS).
    pub phys_footprint_peak_bytes: u64,
    /// XNU `ri_phys_footprint` after the read's bytes were released (0 on non-macOS).
    pub phys_footprint_released_bytes: u64,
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

impl TierReport {
    /// Whether every case and every present tier-restore measurement in this
    /// tier achieved [`Verdict::Measured`].
    pub fn is_measured(&self) -> bool {
        let cases_ok = self
            .cases
            .iter()
            .all(|case| case.verdict == Verdict::Measured);
        let restores_ok = [
            &self.tier_restore.cold,
            &self.tier_restore.warm,
            &self.tier_restore.aggregate_cold,
        ]
        .into_iter()
        .flatten()
        .all(|restore| restore.verdict == Verdict::Measured);
        cases_ok && restores_ok
    }
}

/// Resolve peak `phys_footprint` for one timed run.
///
/// When Darwin's `proc_reset_footprint_interval` SPI succeeded
/// (`interval_reset == true`), the kernel-tracked interval watermark is scoped
/// to this run and captures sub-poll spikes. When the SPI fails or is
/// unavailable (`interval_reset == false`), ignore stale
/// `max_interval_phys_footprint_bytes` and fall back to polled live
/// `phys_footprint_bytes`.
fn resolve_phys_footprint_peak(
    phys_before: u64,
    sample: Option<ProcessMemoryFootprint>,
    interval_reset: bool,
) -> u64 {
    match sample {
        Some(foot) if interval_reset => phys_before
            .max(foot.max_interval_phys_footprint_bytes)
            .max(foot.phys_footprint_bytes),
        Some(foot) => phys_before.max(foot.phys_footprint_bytes),
        None => phys_before,
    }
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
    /// Page-cache bypass mode label (`f_nocache`, `f_nocache_ext`, or `allow_page_cache`).
    pub nocache_mode: String,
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
                if !tier.is_measured() {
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
        nocache_mode: options.nocache_mode.name().to_owned(),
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
    let mut tier = open_tier(options, spec, queue_bytes, options.nocache_mode)?;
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
    let entry_paths: Vec<PathBuf> = entries
        .iter()
        .map(|(namespace, _)| {
            tier.payload_path(namespace, entry_tokens).ok_or_else(|| {
                io::Error::other(format!(
                    "persisted entry missing payload path (namespace {namespace:?}, depth {entry_tokens})"
                ))
            })
        })
        .collect::<io::Result<Vec<PathBuf>>>()?;
    let path = entry_paths
        .first()
        .cloned()
        .ok_or_else(|| io::Error::other("the tier holds no payload file"))?;
    tier.shutdown();

    let payload_bytes = fs::metadata(&path)?.len();
    let purge = Purge::new(options.purge.clone());

    // Run every cold measurement BEFORE any warm measurement so explicit warm
    // reads never populate UBC ahead of unprivileged F_NOCACHE cold cases.
    let cold_hit = measure_case(reader, &path, "cold_hit", &purge, options, true)?;
    let small_random = measure_small_random_read(reader, &path, &purge, options)?;
    let large_seq = measure_large_sequential_read(reader, &path, &purge, options)?;
    let tier_restore = measure_tier_restore(options, spec, queue_bytes, &entries, &entry_paths)?;
    let warm_hit = measure_case(reader, &path, "warm_hit", &purge, options, false)?;

    let cases = vec![cold_hit, warm_hit, small_random, large_seq];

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
fn open_tier(
    options: &Options,
    spec: &TierSpec,
    queue_bytes: u64,
    nocache_mode: NocacheMode,
) -> io::Result<ColdTier> {
    let quota = spec.capacity_bytes;
    let mut builder = ColdConfig::builder()
        .persistent_restore()
        .root(options.root.clone())
        .disk_quota(quota)
        .queue_bytes(queue_bytes)
        .page_size(options.page_size)
        .grid(options.page_size)
        .min_tokens(options.min_tokens);
    if let Some(hook) = nocache_mode.file_prepare_hook() {
        builder = builder.file_prepare(hook);
    }
    let config = builder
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
    if !cold {
        // Prime the OS page cache once so every timed warm run hits UBC.
        let _ = reader.read_all_warm(path)?;
    }
    let mut runs = Vec::new();
    let mut last = PurgeOutcome::not_attempted(purge.command().to_owned());
    let bypass_ubc = cold && reader.bypasses_page_cache();
    for _ in 0..options.runs {
        if cold {
            last = prepare_cold_read(purge, &[path], bypass_ubc);
        }
        let interval_reset = reset_self_footprint_interval();
        let before = resident_bytes().unwrap_or(0);
        let phys_before = self_memory_footprint().map_or(0, |f| f.phys_footprint_bytes);
        let started = Instant::now();
        let bytes = if cold {
            reader.read_all(path)?
        } else {
            reader.read_all_warm(path)?
        };
        let latency = started.elapsed();
        if cold {
            verify_post_read_cold(&mut last, &[path]);
        }
        let peak = resident_bytes().unwrap_or(0);
        let phys_peak =
            resolve_phys_footprint_peak(phys_before, self_memory_footprint(), interval_reset);
        drop(bytes);
        let released = resident_bytes().unwrap_or(0);
        let phys_released = self_memory_footprint().map_or(0, |f| f.phys_footprint_bytes);
        runs.push(Run {
            latency_us: u64::try_from(latency.as_micros()).unwrap_or(u64::MAX),
            rss_before_bytes: before,
            rss_peak_bytes: peak,
            rss_released_bytes: released,
            phys_footprint_before_bytes: phys_before,
            phys_footprint_peak_bytes: phys_peak,
            phys_footprint_released_bytes: phys_released,
            bytes_read: fs::metadata(path)?.len(),
        });
    }
    let note = last.note();
    let verdict = if cold && !last.is_cold() {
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
    let bypass_ubc = reader.bypasses_page_cache();
    for index in 0..options.runs {
        last = prepare_cold_read(purge, &[path], bypass_ubc);
        let span = size.saturating_sub(SMALL_READ).max(1);
        let offset = span.saturating_mul(index as u64) / options.runs.max(1) as u64;
        let interval_reset = reset_self_footprint_interval();
        let before = resident_bytes().unwrap_or(0);
        let phys_before = self_memory_footprint().map_or(0, |f| f.phys_footprint_bytes);
        let started = Instant::now();
        let bytes = reader.read_at(path, offset, SMALL_READ)?;
        let latency = started.elapsed();
        verify_post_read_cold(&mut last, &[path]);
        let read = bytes_len(&bytes);
        let peak = resident_bytes().unwrap_or(0);
        let phys_peak =
            resolve_phys_footprint_peak(phys_before, self_memory_footprint(), interval_reset);
        drop(bytes);
        let released = resident_bytes().unwrap_or(0);
        let phys_released = self_memory_footprint().map_or(0, |f| f.phys_footprint_bytes);
        runs.push(Run {
            latency_us: u64::try_from(latency.as_micros()).unwrap_or(u64::MAX),
            rss_before_bytes: before,
            rss_peak_bytes: peak,
            rss_released_bytes: released,
            phys_footprint_before_bytes: phys_before,
            phys_footprint_peak_bytes: phys_peak,
            phys_footprint_released_bytes: phys_released,
            bytes_read: read,
        });
    }
    let verdict = if last.is_cold() {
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
fn measure_tier_restore(
    options: &Options,
    spec: &TierSpec,
    queue_bytes: u64,
    entries: &[(Namespace, Vec<u32>)],
    entry_paths: &[PathBuf],
) -> io::Result<TierRestore> {
    let mut cold_tier = open_tier(options, spec, queue_bytes, options.nocache_mode)?;
    let all_path_refs: Vec<&Path> = entry_paths.iter().map(PathBuf::as_path).collect();
    let first_path_ref: Vec<&Path> = entry_paths
        .first()
        .map(PathBuf::as_path)
        .into_iter()
        .collect();

    let aggregate_cold = restore_all(&mut cold_tier, entries, &all_path_refs, options)?;
    let cold = restore_once(
        &mut cold_tier,
        &entries[0].0,
        &entries[0].1,
        &first_path_ref,
        options,
        true,
    )?;
    cold_tier.shutdown();

    // Open a separate warm-only tier with `AllowPageCache` so `tier_restore.warm`
    // disables `F_NOCACHE`, primes UBC, and genuinely measures warm restore.
    let mut warm_tier = open_tier(options, spec, queue_bytes, NocacheMode::AllowPageCache)?;
    let _ = restore_payload(&mut warm_tier, &entries[0].0, &entries[0].1)?;
    let warm = restore_once(
        &mut warm_tier,
        &entries[0].0,
        &entries[0].1,
        &first_path_ref,
        options,
        false,
    )?;
    warm_tier.shutdown();

    Ok(TierRestore {
        cold,
        warm,
        aggregate_cold,
    })
}

/// Restore every entry the tier holds, one after another, and report what
/// the whole pass cost.
fn restore_all(
    tier: &mut ColdTier,
    entries: &[(Namespace, Vec<u32>)],
    entry_paths: &[&Path],
    options: &Options,
) -> io::Result<Option<Restore>> {
    let purge = Purge::new(options.purge.clone());
    let mut outcome = prepare_cold_read(
        &purge,
        entry_paths,
        options.nocache_mode.bypasses_page_cache(),
    );
    let interval_reset = reset_self_footprint_interval();
    let before = resident_bytes().unwrap_or(0);
    let phys_before = self_memory_footprint().map_or(0, |f| f.phys_footprint_bytes);
    let started = Instant::now();
    let mut bytes_read = 0u64;
    let mut peak = before;
    let mut phys_peak = phys_before;
    for (namespace, tokens) in entries {
        let restored = restore_payload(tier, namespace, tokens)?;
        bytes_read = bytes_read.saturating_add(restored);
        peak = peak.max(resident_bytes().unwrap_or(0));
        phys_peak = resolve_phys_footprint_peak(phys_peak, self_memory_footprint(), interval_reset);
    }
    let latency = started.elapsed();
    verify_post_read_cold(&mut outcome, entry_paths);
    let released = resident_bytes().unwrap_or(0);
    let phys_released = self_memory_footprint().map_or(0, |f| f.phys_footprint_bytes);
    let verdict = if outcome.is_cold() {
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
            phys_footprint_before_bytes: phys_before,
            phys_footprint_peak_bytes: phys_peak,
            phys_footprint_released_bytes: phys_released,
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
    entry_paths: &[&Path],
    options: &Options,
    cold: bool,
) -> io::Result<Option<Restore>> {
    let purge = Purge::new(options.purge.clone());
    let mut outcome = if cold {
        prepare_cold_read(
            &purge,
            entry_paths,
            options.nocache_mode.bypasses_page_cache(),
        )
    } else {
        PurgeOutcome::not_attempted(purge.command().to_owned())
    };
    let interval_reset = reset_self_footprint_interval();
    let before = resident_bytes().unwrap_or(0);
    let phys_before = self_memory_footprint().map_or(0, |f| f.phys_footprint_bytes);
    let started = Instant::now();
    let bytes_read = restore_payload(tier, namespace, tokens)?;
    let latency = started.elapsed();
    if cold {
        verify_post_read_cold(&mut outcome, entry_paths);
    }
    let peak = resident_bytes().unwrap_or(0);
    let phys_peak =
        resolve_phys_footprint_peak(phys_before, self_memory_footprint(), interval_reset);
    let released = resident_bytes().unwrap_or(0);
    let phys_released = self_memory_footprint().map_or(0, |f| f.phys_footprint_bytes);
    let note = outcome.note();
    let verdict = if cold && !outcome.is_cold() {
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
            phys_footprint_before_bytes: phys_before,
            phys_footprint_peak_bytes: phys_peak,
            phys_footprint_released_bytes: phys_released,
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
    pub fn unavailable(method: &str, reason: &str, nocache_mode: NocacheMode) -> Self {
        Report {
            method: method.to_owned(),
            verdict: Verdict::Unavailable,
            reason: reason.to_owned(),
            runs: 0,
            purge_command: String::new(),
            nocache_mode: nocache_mode.name().to_owned(),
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
            (
                "nocache_mode".to_owned(),
                Json::Text(self.nocache_mode.clone()),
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
        ("is_cold".to_owned(), Json::Bool(purge.is_cold())),
        (
            "mincore_resident_pct_tenths".to_owned(),
            purge
                .mincore_resident_pct_tenths
                .map_or(Json::Null, Json::Number),
        ),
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
        (
            "phys_footprint_before_bytes".to_owned(),
            Json::Number(run.phys_footprint_before_bytes),
        ),
        (
            "phys_footprint_peak_bytes".to_owned(),
            Json::Number(run.phys_footprint_peak_bytes),
        ),
        (
            "phys_footprint_released_bytes".to_owned(),
            Json::Number(run.phys_footprint_released_bytes),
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
    use crate::sys::NocacheMode;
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
            nocache_mode: NocacheMode::NoCache,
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
        let mut reader = DirectReader::default();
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
        let mut reader = DirectReader::default();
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
        assert!(json.contains("\"phys_footprint_before_bytes\":"), "{json}");
        assert!(json.contains("\"phys_footprint_peak_bytes\":"), "{json}");
        assert!(
            json.contains("\"phys_footprint_released_bytes\":"),
            "{json}"
        );
        #[cfg(target_os = "macos")]
        {
            let first_run = &tier.cases[0].runs[0];
            assert!(first_run.phys_footprint_before_bytes > 0);
            assert!(first_run.phys_footprint_peak_bytes >= first_run.phys_footprint_before_bytes);
            assert!(first_run.phys_footprint_released_bytes > 0);
        }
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
        let mut reader = DirectReader::default();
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
        let mut reader = DirectReader::default();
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
        // With page caching allowed and a purge that is refused, every cold
        // number below is genuinely warm and must report Incomplete.
        options.purge = "false".to_owned();
        options.nocache_mode = NocacheMode::AllowPageCache;
        let specs = vec![TierSpec {
            label: "64KiB".to_owned(),
            capacity_bytes: 64 << 10,
        }];
        let mut reader = DirectReader::with_nocache_mode(NocacheMode::AllowPageCache);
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
        let mut reader = DirectReader::default();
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

    #[cfg(target_os = "macos")]
    #[test]
    fn unprivileged_nocache_run_reports_nocache_assumed_cold_when_purge_fails() {
        let root = Root::new("nocache-assumed-cold");
        let mut options = options(&root);
        options.purge = "false".to_owned();
        options.nocache_mode = NocacheMode::NoCache;
        // Use >= 2 MiB payload so mincore checks hundreds of pages cleanly.
        options.page_bytes = 64 << 10;
        options.entry_tokens = 32 * 32; // 32 pages -> 2 MiB
        let specs = vec![TierSpec {
            label: "4MiB".to_owned(),
            capacity_bytes: 4 << 20,
        }];
        let mut reader = DirectReader::with_nocache_mode(NocacheMode::NoCache);
        let report = measure(&mut reader, &options, &specs);
        assert_eq!(
            report.verdict,
            Verdict::Measured,
            "F_NOCACHE + mincore cold verification must yield Measured: {}",
            report.to_json()
        );
        let tier = &report.tiers[0];
        for case in &tier.cases {
            if case.case == "warm_hit" {
                continue;
            }
            assert_eq!(case.verdict, Verdict::Measured, "{}", case.case);
            assert_eq!(
                case.purge.outcome(),
                "nocache_assumed_cold",
                "{}: {}",
                case.case,
                case.note
            );
            assert!(case.purge.is_cold(), "{}", case.case);
            assert!(!case.purge.dropped(), "{}", case.case);
        }
        let cold_restore = tier.tier_restore.cold.as_ref().expect("cold restore");
        assert_eq!(cold_restore.verdict, Verdict::Measured);
        assert_eq!(cold_restore.purge.outcome(), "nocache_assumed_cold");
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn mincore_ubc_residency_positive_and_negative_controls() {
        use super::{open_tier, restore_payload, wait_for_persist};
        use crate::sys::file_ubc_residency;
        use cache::cold::RestorePoint;
        use cache::namespace::Namespace;
        use cache::page::Page;
        use cache::restore::{GatedDelta, Snapshot};

        // 64 MiB payload (256 pages * 256 KiB) per control run.
        const PAGE_SIZE: usize = 32;
        const PAGE_COUNT: usize = 256;
        const PAGE_BYTES: usize = 256 << 10;
        const TOKENS: usize = PAGE_SIZE * PAGE_COUNT;

        let run_control = |tag: &str, mode: NocacheMode| -> (f64, f64, u64) {
            let root = Root::new(tag);
            let opts = Options {
                root: root.path.clone(),
                runs: 1,
                page_bytes: PAGE_BYTES,
                page_size: PAGE_SIZE,
                entry_tokens: TOKENS,
                snapshot_convolution_bytes: 512,
                snapshot_recurrent_bytes: 1024,
                min_tokens: PAGE_SIZE,
                purge: "false".to_owned(),
                nocache_mode: mode,
            };
            let spec = TierSpec {
                label: "128MiB".to_owned(),
                capacity_bytes: 128 << 20,
            };
            let queue_bytes = opts.queue_bytes_for(opts.entry_bytes());
            let ns = Namespace::new("cold-bench", "mincore", tag).with_salt("ubc-gate");
            let token_ids: Vec<u32> = (0..TOKENS).map(|t| t as u32).collect();

            // Build non-zero patterned pages so CRC32C and payload round-trip are verified.
            let pages: Vec<_> = (0..PAGE_COUNT)
                .map(|i| {
                    Page::new(
                        i as u64,
                        vec![(i as u8).wrapping_mul(31).wrapping_add(7); PAGE_BYTES],
                    )
                })
                .collect();
            let snapshot = Snapshot::complete(
                TOKENS,
                GatedDelta {
                    convolution: vec![0x3Cu8; 512],
                    recurrent: vec![0xC3u8; 1024],
                },
            );
            let point = RestorePoint::new(
                &ns,
                &token_ids,
                &pages,
                Some(snapshot),
                PAGE_SIZE,
                PAGE_SIZE,
            )
            .expect("build 64 MiB restore point");

            // 1. Write 64 MiB payload through ColdTier.
            let mut writer_tier =
                open_tier(&opts, &spec, queue_bytes, mode).expect("open writer tier");
            let res = writer_tier.reserve(point.disk_demand()).expect("reserve");
            writer_tier.submit(point, res, 0).expect("submit");
            wait_for_persist(&mut writer_tier).expect("persist");
            let pay_path = writer_tier
                .payload_path(&ns, TOKENS)
                .expect("persisted .pay path");
            writer_tier.shutdown();

            let after_write = file_ubc_residency(&pay_path).expect("mincore after write");
            assert!(
                after_write.total_pages >= 4000,
                "expected >= 4000 OS pages in 64 MiB .pay, got {}",
                after_write.total_pages
            );

            // 2. Reopen ColdTier (verifying .rec directory recovery) and restore (CRC32C verified).
            let mut reader_tier =
                open_tier(&opts, &spec, queue_bytes, mode).expect("reopen reader tier");
            let restored_bytes =
                restore_payload(&mut reader_tier, &ns, &token_ids).expect("restore");
            reader_tier.shutdown();
            assert_eq!(
                restored_bytes,
                (PAGE_COUNT * PAGE_BYTES) as u64,
                "CRC32C-verified restore must return all 64 MiB of page bytes"
            );

            let after_read = file_ubc_residency(&pay_path).expect("mincore after read");
            (after_write.percent(), after_read.percent(), restored_bytes)
        };

        // Positive control (F_NOCACHE ON): residency must be < 5% after write AND after read.
        let (pos_write_pct, pos_read_pct, pos_bytes) =
            run_control("mincore-pos-nocache", NocacheMode::NoCache);
        assert_eq!(pos_bytes, (PAGE_COUNT * PAGE_BYTES) as u64);
        assert!(
            pos_write_pct < 5.0,
            "POSITIVE CONTROL FAILED: F_NOCACHE write left {pos_write_pct:.2}% resident in UBC (expected < 5%)"
        );
        assert!(
            pos_read_pct < 5.0,
            "POSITIVE CONTROL FAILED: F_NOCACHE read left {pos_read_pct:.2}% resident in UBC (expected < 5%)"
        );

        // Negative control (F_NOCACHE OFF / --allow-page-cache): residency must be >= 80%.
        let (neg_write_pct, neg_read_pct, neg_bytes) =
            run_control("mincore-neg-cached", NocacheMode::AllowPageCache);
        assert_eq!(neg_bytes, (PAGE_COUNT * PAGE_BYTES) as u64);
        assert!(
            neg_read_pct >= 80.0,
            "NEGATIVE CONTROL FAILED: AllowPageCache read only had {neg_read_pct:.2}% resident (write={neg_write_pct:.2}%, expected >= 80%)"
        );
        eprintln!(
            "[MEASURED] mincore UBC 64 MiB gate: F_NOCACHE write={pos_write_pct:.2}% read={pos_read_pct:.2}% | AllowPageCache write={neg_write_pct:.2}% read={neg_read_pct:.2}%"
        );
    }

    #[test]
    fn resolve_phys_footprint_peak_falls_back_to_polled_live_when_spi_reset_fails() {
        use super::resolve_phys_footprint_peak;
        use crate::sys::ProcessMemoryFootprint;

        let sample = Some(ProcessMemoryFootprint {
            phys_footprint_bytes: 24 << 20,
            max_lifetime_phys_footprint_bytes: 512 << 20,
            max_interval_phys_footprint_bytes: 256 << 20,
            resident_bytes: 32 << 20,
            wired_bytes: 0,
        });

        // When SPI interval reset succeeded, kernel interval peak captures transient spikes.
        assert_eq!(
            resolve_phys_footprint_peak(16 << 20, sample, true),
            256 << 20
        );

        // When SPI interval reset failed, stale `max_interval_phys_footprint_bytes` is ignored
        // and we fall back to `phys_before.max(phys_footprint_bytes)`.
        assert_eq!(
            resolve_phys_footprint_peak(16 << 20, sample, false),
            24 << 20
        );
        assert_eq!(
            resolve_phys_footprint_peak(40 << 20, sample, false),
            40 << 20
        );
        assert_eq!(resolve_phys_footprint_peak(16 << 20, None, true), 16 << 20);
        assert_eq!(resolve_phys_footprint_peak(16 << 20, None, false), 16 << 20);
    }

    #[test]
    fn tier_report_is_incomplete_when_any_tier_restore_is_incomplete() {
        use super::{CaseMeasurement, Restore, Run, TierReport, TierRestore};

        let make_run = || Run {
            latency_us: 100,
            rss_before_bytes: 1024,
            rss_peak_bytes: 2048,
            rss_released_bytes: 1024,
            phys_footprint_before_bytes: 1024,
            phys_footprint_peak_bytes: 2048,
            phys_footprint_released_bytes: 1024,
            bytes_read: 4096,
        };
        let make_restore = |verdict: Verdict| Restore {
            run: make_run(),
            purge: PurgeOutcome::not_attempted("false"),
            verdict,
            note: String::new(),
        };
        let mut tier = TierReport {
            label: "64KiB".to_owned(),
            capacity_bytes: 64 << 10,
            entry_count: 1,
            entry_bytes: 4096,
            entry_demand: 4096,
            entry_file_bytes: 4096,
            page_count: 1,
            token_count: 32,
            disk_bytes: 4096,
            queue_bytes: 1 << 20,
            fill_note: String::new(),
            cases: vec![CaseMeasurement {
                case: "cold_hit",
                verdict: Verdict::Measured,
                runs: vec![make_run()],
                purge: PurgeOutcome::not_attempted("false"),
                note: String::new(),
            }],
            tier_restore: TierRestore {
                cold: Some(make_restore(Verdict::Measured)),
                warm: Some(make_restore(Verdict::Measured)),
                aggregate_cold: Some(make_restore(Verdict::Measured)),
            },
        };

        assert!(tier.is_measured());

        tier.tier_restore.aggregate_cold = Some(make_restore(Verdict::Incomplete));
        assert!(
            !tier.is_measured(),
            "incomplete aggregate_cold must make tier incomplete even when all cases are Measured"
        );

        tier.tier_restore.aggregate_cold = Some(make_restore(Verdict::Measured));
        tier.tier_restore.cold = Some(make_restore(Verdict::Incomplete));
        assert!(
            !tier.is_measured(),
            "incomplete cold restore must make tier incomplete"
        );
    }

    #[test]
    fn post_read_mincore_demotes_nocache_assumed_cold_and_preserves_purge_stderr() {
        use super::{apply_post_read_probe_result, apply_post_read_residency, PurgeStatus};
        use crate::sys::FileResidency;

        let failed_purge = PurgeOutcome {
            command: "sudo -n /usr/sbin/purge".to_owned(),
            status: PurgeStatus::Failed,
            attempted: true,
            exit_status: Some(1),
            stderr: "sudo: a password is required".to_owned(),
            mincore_resident_pct_tenths: None,
            mincore_probe_error: None,
        };
        let pre_cold = FileResidency {
            resident_pages: 1,
            total_pages: 1000,
        };

        // 1. Post-read residency stays < 5% -> remains NoCacheAssumedCold with max(pre, post).
        let mut stayed_cold =
            PurgeOutcome::nocache_assumed_cold(&failed_purge.command, pre_cold, &failed_purge);
        apply_post_read_residency(
            &mut stayed_cold,
            FileResidency {
                resident_pages: 20,
                total_pages: 1000,
            },
        );
        assert_eq!(stayed_cold.status, PurgeStatus::NoCacheAssumedCold);
        assert!(stayed_cold.is_cold());
        assert_eq!(stayed_cold.mincore_resident_pct_tenths, Some(20));
        assert_eq!(stayed_cold.stderr, "sudo: a password is required");

        // 2. Post-read residency >= 5% -> demotes to Failed, keeps stderr pure, notes residency.
        let mut repopulated =
            PurgeOutcome::nocache_assumed_cold(&failed_purge.command, pre_cold, &failed_purge);
        apply_post_read_residency(
            &mut repopulated,
            FileResidency {
                resident_pages: 850,
                total_pages: 1000,
            },
        );
        assert_eq!(repopulated.status, PurgeStatus::Failed);
        assert!(!repopulated.is_cold());
        assert_eq!(repopulated.mincore_resident_pct_tenths, Some(850));
        assert_eq!(
            repopulated.stderr, "sudo: a password is required",
            "stderr must remain strictly the purge command stderr"
        );
        let note = repopulated.note();
        assert!(note.contains("85.0% resident in UBC"), "note: {note}");
        assert!(
            note.contains("sudo: a password is required"),
            "note: {note}"
        );

        // 3. Post-read probe error -> fails closed to Failed, keeps stderr pure, notes error.
        let mut probe_err =
            PurgeOutcome::nocache_assumed_cold(&failed_purge.command, pre_cold, &failed_purge);
        apply_post_read_probe_result(
            &mut probe_err,
            Err(std::io::Error::other("mincore syscall failed")),
        );
        assert_eq!(probe_err.status, PurgeStatus::Failed);
        assert!(!probe_err.is_cold());
        assert_eq!(
            probe_err.mincore_probe_error.as_deref(),
            Some("mincore syscall failed")
        );
        assert_eq!(
            probe_err.stderr, "sudo: a password is required",
            "stderr must remain strictly the purge command stderr"
        );
        let err_note = probe_err.note();
        assert!(
            err_note.contains("mincore post-read probe failed: mincore syscall failed"),
            "err_note: {err_note}"
        );
    }

    #[test]
    fn unavailable_report_records_actual_nocache_mode() {
        use super::Report;

        let allow = Report::unavailable("mapped", "no feature", NocacheMode::AllowPageCache);
        assert_eq!(allow.nocache_mode, "allow_page_cache");
        assert_eq!(allow.verdict, Verdict::Unavailable);

        let ext = Report::unavailable("mapped", "no feature", NocacheMode::NoCacheExt);
        assert_eq!(ext.nocache_mode, "f_nocache_ext");
    }
}
