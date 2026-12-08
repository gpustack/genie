//! Hugging Face Hub model and speculator download via `hf-hub` (with built-in Xet transfer).
//!
//! Downloads files into the standard Hugging Face Hub cache (`$HF_HUB_CACHE`,
//! `$HF_HOME/hub`, or `~/.cache/huggingface/hub`) using the exact snapshot/blob
//! layout shared by `hf`, `mlx-lm`, `mlx-vlm`, and `transformers`.

use std::collections::{HashMap, HashSet};
use std::fmt;
use std::io::{IsTerminal, Write};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use hf_hub::progress::{DownloadEvent, FileStatus, ProgressEvent, ProgressHandler};
use hf_hub::HFClient;

/// Standard Hugging Face environment variable for offline cache-only resolution.
pub const HF_HUB_OFFLINE_ENV: &str = "HF_HUB_OFFLINE";

/// Environment variable overriding the Hugging Face Hub cache directory directly.
pub const HF_HUB_CACHE_ENV: &str = "HF_HUB_CACHE";

/// Environment variable overriding the root Hugging Face home directory (`$HF_HOME/hub`).
pub const HF_HOME_ENV: &str = "HF_HOME";

/// Minimum interval between in-place TTY progress bar refreshes.
const TTY_PROGRESS_INTERVAL: Duration = Duration::from_millis(120);

/// Minimum interval between non-TTY stderr progress log lines when bytes advance.
const NON_TTY_PROGRESS_INTERVAL: Duration = Duration::from_secs(1);

/// Heartbeat interval on non-TTY stderr while waiting for the next Xet chunk.
const NON_TTY_STALL_HEARTBEAT_INTERVAL: Duration = Duration::from_secs(2);

/// Minimum interval between lightweight `blobs/` disk-size probes for Xet fallback.
const DISK_PROBE_INTERVAL: Duration = Duration::from_secs(1);

/// Character width of the graphical bar rendered on interactive TTY stderr.
const TTY_BAR_WIDTH: usize = 24;

/// Parsed Hugging Face Hub repository specification:
/// `<owner>/<repo>[/<subdir>][@<revision>]`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HfRepoSpec {
    owner: String,
    repo_name: String,
    repo_id: String,
    subdir: Option<String>,
    revision: Option<String>,
}

impl HfRepoSpec {
    /// Repository owner or organization (the first path segment).
    pub fn owner(&self) -> &str {
        &self.owner
    }

    /// Repository name (the second path segment).
    pub fn repo_name(&self) -> &str {
        &self.repo_name
    }

    /// Canonical `<owner>/<repo>` identifier.
    pub fn repo_id(&self) -> &str {
        &self.repo_id
    }

    /// Optional subdirectory inside the repository (e.g. `q5-dynamic` or `a/b`).
    pub fn subdir(&self) -> Option<&str> {
        self.subdir.as_deref()
    }

    /// Optional Git revision (branch, tag, or commit SHA) after `@`.
    pub fn revision(&self) -> Option<&str> {
        self.revision.as_deref()
    }

    /// Human-readable single-segment model identifier for HTTP endpoints.
    ///
    /// Uses `<repo_name>` when no subdirectory is selected, or
    /// `<repo_name>-<subdir>` with `/` replaced by `-` so `/v1/models/{model_id}`
    /// stays a single URL path segment and never falls back to a snapshot SHA.
    #[cfg(test)]
    pub fn default_model_id(&self) -> String {
        match &self.subdir {
            Some(subdir) => format!("{}-{}", self.repo_name, subdir.replace('/', "-")),
            None => self.repo_name.clone(),
        }
    }
}

impl fmt::Display for HfRepoSpec {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.repo_id())?;
        if let Some(subdir) = self.subdir() {
            write!(f, "/{subdir}")?;
        }
        if let Some(revision) = self.revision() {
            write!(f, "@{revision}")?;
        }
        Ok(())
    }
}

/// Errors returned while parsing or downloading a Hugging Face repository spec.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum HfDownloadError {
    /// The CLI or environment repository specification failed validation.
    InvalidSpec { spec: String, reason: String },
    /// Failed to initialize the `hf-hub` HTTP/cache client.
    ClientInit(String),
    /// Failed to start the local tokio runtime for synchronous CLI paths.
    RuntimeInit(String),
    /// Remote download or cache lookup failed.
    DownloadFailed { spec: String, detail: String },
    /// A requested subdirectory matched zero files in the repository.
    EmptySubdir { spec: String, subdir: String },
    /// The resolved snapshot directory does not exist after download.
    MissingResolvedDir { spec: String, path: PathBuf },
}

impl fmt::Display for HfDownloadError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidSpec { spec, reason } => {
                write!(
                    f,
                    "invalid Hugging Face repo spec '{spec}': {reason} \
                     (expected <owner>/<repo>[/<subdir>][@<revision>])"
                )
            }
            Self::ClientInit(detail) => {
                write!(f, "cannot initialize Hugging Face Hub client: {detail}")
            }
            Self::RuntimeInit(detail) => {
                write!(
                    f,
                    "cannot start async runtime for Hugging Face download: {detail}"
                )
            }
            Self::DownloadFailed { spec, detail } => {
                write!(f, "cannot download Hugging Face repo '{spec}': {detail}")
            }
            Self::EmptySubdir { spec, subdir } => {
                write!(
                    f,
                    "subdirectory '{subdir}' matched zero files in Hugging Face repo '{spec}'"
                )
            }
            Self::MissingResolvedDir { spec, path } => {
                write!(
                    f,
                    "resolved directory '{}' for Hugging Face repo '{spec}' does not exist",
                    path.display()
                )
            }
        }
    }
}

impl std::error::Error for HfDownloadError {}

/// Parse and strictly validate `<owner>/<repo>[/<subdir>][@<revision>]`.
pub fn parse_hf_repo_spec(raw: &str) -> Result<HfRepoSpec, HfDownloadError> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err(HfDownloadError::InvalidSpec {
            spec: raw.to_string(),
            reason: "repository spec must not be empty".to_string(),
        });
    }

    let (path_part, revision) = match trimmed.split_once('@') {
        Some((path, rev)) => {
            if rev.is_empty() {
                return Err(HfDownloadError::InvalidSpec {
                    spec: raw.to_string(),
                    reason: "revision after '@' must not be empty".to_string(),
                });
            }
            if rev.contains('@') {
                return Err(HfDownloadError::InvalidSpec {
                    spec: raw.to_string(),
                    reason: "revision must not contain '@'".to_string(),
                });
            }
            if rev.chars().any(char::is_whitespace) || rev.contains('\0') || rev.contains('\\') {
                return Err(HfDownloadError::InvalidSpec {
                    spec: raw.to_string(),
                    reason: "revision contains invalid whitespace or path characters".to_string(),
                });
            }
            if rev.starts_with('/') || rev.ends_with('/') {
                return Err(HfDownloadError::InvalidSpec {
                    spec: raw.to_string(),
                    reason: "revision must not start or end with '/'".to_string(),
                });
            }
            for seg in rev.split('/') {
                if seg.is_empty() || seg == "." || seg == ".." {
                    return Err(HfDownloadError::InvalidSpec {
                        spec: raw.to_string(),
                        reason: "revision contains empty or path-traversal segments".to_string(),
                    });
                }
            }
            (path, Some(rev.to_string()))
        }
        None => (trimmed, None),
    };

    if path_part.is_empty() {
        return Err(HfDownloadError::InvalidSpec {
            spec: raw.to_string(),
            reason: "repository path before '@' must not be empty".to_string(),
        });
    }
    if path_part.starts_with('/') || path_part.ends_with('/') {
        return Err(HfDownloadError::InvalidSpec {
            spec: raw.to_string(),
            reason: "repository path must not start or end with '/'".to_string(),
        });
    }
    if path_part.contains('\\') || path_part.contains('\0') {
        return Err(HfDownloadError::InvalidSpec {
            spec: raw.to_string(),
            reason: "repository path contains invalid path characters".to_string(),
        });
    }

    let segments: Vec<&str> = path_part.split('/').collect();
    if segments.len() < 2 {
        return Err(HfDownloadError::InvalidSpec {
            spec: raw.to_string(),
            reason: "repository path must include both owner and repo name".to_string(),
        });
    }

    for seg in &segments {
        if seg.is_empty() {
            return Err(HfDownloadError::InvalidSpec {
                spec: raw.to_string(),
                reason: "repository path must not contain empty segments".to_string(),
            });
        }
        if *seg == "." || *seg == ".." {
            return Err(HfDownloadError::InvalidSpec {
                spec: raw.to_string(),
                reason: "repository path must not contain '.' or '..' traversal segments"
                    .to_string(),
            });
        }
        if seg.chars().any(char::is_whitespace) {
            return Err(HfDownloadError::InvalidSpec {
                spec: raw.to_string(),
                reason: "repository path segments must not contain whitespace".to_string(),
            });
        }
    }

    let owner = segments[0].to_string();
    let repo_name = segments[1].to_string();
    let repo_id = format!("{owner}/{repo_name}");
    let subdir = if segments.len() > 2 {
        Some(segments[2..].join("/"))
    } else {
        None
    };

    Ok(HfRepoSpec {
        owner,
        repo_name,
        repo_id,
        subdir,
        revision,
    })
}

/// Build a `globset`-compatible allow pattern matching only files under `subdir/`.
pub fn subdir_allow_pattern(subdir: &str) -> String {
    let mut escaped = String::with_capacity(subdir.len() + 3);
    for ch in subdir.chars() {
        if matches!(ch, '*' | '?' | '[' | ']' | '{' | '}' | '\\') {
            escaped.push('\\');
        }
        escaped.push(ch);
    }
    escaped.push_str("/**");
    escaped
}

fn is_hf_offline() -> bool {
    std::env::var(HF_HUB_OFFLINE_ENV).ok().is_some_and(|raw| {
        matches!(
            raw.trim().to_ascii_lowercase().as_str(),
            "1" | "true" | "on" | "yes"
        )
    })
}

/// Resolve the standard Hugging Face Hub cache directory using the same
/// precedence as `hf-hub` (`$HF_HUB_CACHE` > `$HF_HOME/hub` > `~/.cache/huggingface/hub`).
pub fn resolve_hf_hub_cache_dir_with(env: &impl Fn(&str) -> Option<String>) -> Option<PathBuf> {
    if let Some(hub_cache) = env(HF_HUB_CACHE_ENV) {
        let trimmed = hub_cache.trim();
        if !trimmed.is_empty() {
            return Some(PathBuf::from(trimmed));
        }
    }
    if let Some(hf_home) = env(HF_HOME_ENV) {
        let trimmed = hf_home.trim();
        if !trimmed.is_empty() {
            return Some(PathBuf::from(trimmed).join("hub"));
        }
    }
    env("HOME")
        .filter(|home| !home.trim().is_empty())
        .map(|home| {
            PathBuf::from(home)
                .join(".cache")
                .join("huggingface")
                .join("hub")
        })
}

/// Resolve the standard Hugging Face Hub cache directory from process environment.
pub fn resolve_hf_hub_cache_dir() -> Option<PathBuf> {
    resolve_hf_hub_cache_dir_with(&|key| std::env::var(key).ok())
}

pub(crate) fn format_bytes(bytes: u64) -> String {
    const KIB: f64 = 1024.0;
    const MIB: f64 = 1024.0 * 1024.0;
    const GIB: f64 = 1024.0 * 1024.0 * 1024.0;
    let value = bytes as f64;
    if value >= GIB {
        format!("{:.2} GiB", value / GIB)
    } else if value >= MIB {
        format!("{:.1} MiB", value / MIB)
    } else if value >= KIB {
        format!("{:.1} KiB", value / KIB)
    } else {
        format!("{bytes} B")
    }
}

pub(crate) fn format_clock_duration(secs: u64) -> String {
    let hours = secs / 3600;
    let mins = (secs % 3600) / 60;
    let rem = secs % 60;
    if hours > 0 {
        format!("{hours}:{mins:02}:{rem:02}")
    } else {
        format!("{mins:02}:{rem:02}")
    }
}

fn render_bar(fraction: f64, width: usize) -> String {
    const BLOCKS: [char; 8] = [' ', '▏', '▎', '▍', '▌', '▋', '▊', '▉'];
    let clamped = fraction.clamp(0.0, 1.0);
    let total_eighths = (clamped * (width as f64) * 8.0).round() as usize;
    let full = (total_eighths / 8).min(width);
    let rem = total_eighths % 8;

    let mut out = String::with_capacity(width * 3);
    for _ in 0..full {
        out.push('█');
    }
    if full < width {
        out.push(BLOCKS[rem]);
        for _ in (full + 1)..width {
            out.push(' ');
        }
    }
    out
}

#[derive(Debug, Clone, Copy)]
struct ProgressSnapshot {
    completed_bytes: u64,
    total_bytes: u64,
    completed_files: usize,
    total_files: usize,
    elapsed_secs: f64,
    rate_bps: Option<f64>,
}

fn format_tty_progress_bar(label: &str, snap: ProgressSnapshot) -> String {
    let total = snap.total_bytes.max(1);
    let completed = snap.completed_bytes.min(total);
    let fraction = (completed as f64 / total as f64).clamp(0.0, 1.0);
    let pct = (fraction * 100.0).min(100.0);
    let bar = render_bar(fraction, TTY_BAR_WIDTH);
    let elapsed = format_clock_duration(snap.elapsed_secs.max(0.0) as u64);

    let files_part = if snap.total_files > 0 {
        format!(
            " ({}/{} files)",
            snap.completed_files.min(snap.total_files),
            snap.total_files
        )
    } else {
        String::new()
    };

    let timing_part = match snap.rate_bps {
        Some(bps) if bps > 0.0 => {
            let eta_secs = if completed < total {
                ((total - completed) as f64 / bps).round().max(0.0) as u64
            } else {
                0
            };
            format!(
                "[{elapsed}<{}, {}/s]",
                format_clock_duration(eta_secs),
                format_bytes(bps as u64),
            )
        }
        _ => format!("[{elapsed}]"),
    };

    format!(
        "Fetching {label}{files_part}: {pct:3.0}% |{bar}| {}/{} {timing_part}",
        format_bytes(completed),
        format_bytes(snap.total_bytes),
    )
}

fn format_non_tty_progress_line(label: &str, snap: ProgressSnapshot) -> String {
    let total = snap.total_bytes.max(1);
    let completed = snap.completed_bytes.min(total);
    let fraction = (completed as f64 / total as f64).clamp(0.0, 1.0);
    let pct = (fraction * 100.0).min(100.0);
    let bar = render_bar(fraction, TTY_BAR_WIDTH);
    let elapsed = format_clock_duration(snap.elapsed_secs.max(0.0) as u64);
    let files_part = if snap.total_files > 0 {
        format!(
            " ({}/{} files)",
            snap.completed_files.min(snap.total_files),
            snap.total_files
        )
    } else {
        String::new()
    };
    let timing_part = match snap.rate_bps {
        Some(bps) if bps > 0.0 => {
            let eta_secs = if completed < total {
                ((total - completed) as f64 / bps).round().max(0.0) as u64
            } else {
                0
            };
            format!(
                "[{elapsed}<{}, {}/s]",
                format_clock_duration(eta_secs),
                format_bytes(bps as u64),
            )
        }
        _ => format!("[{elapsed}]"),
    };
    format!(
        "downloading {label}{files_part}: {pct:3.0}% |{bar}| {}/{} {timing_part}",
        format_bytes(completed),
        format_bytes(snap.total_bytes),
    )
}

fn sum_blobs_dir_bytes(blobs_dir: &std::path::Path) -> u64 {
    let Ok(entries) = std::fs::read_dir(blobs_dir) else {
        return 0;
    };
    let mut total = 0u64;
    for entry in entries.flatten() {
        if let Ok(meta) = entry.metadata() {
            if meta.is_file() {
                total = total.saturating_add(meta.len());
            }
        }
    }
    total
}

fn repo_blobs_dir(spec: &HfRepoSpec) -> Option<PathBuf> {
    let hub_dir = resolve_hf_hub_cache_dir()?;
    Some(
        hub_dir
            .join(format!("models--{}--{}", spec.owner(), spec.repo_name()))
            .join("blobs"),
    )
}

struct ProgressState {
    started_at: Instant,
    last_reported_at: Option<Instant>,
    last_disk_probe_at: Option<Instant>,
    start_total_bytes: u64,
    aggregate_total_bytes: u64,
    aggregate_completed_bytes: u64,
    initial_blobs_bytes: u64,
    disk_delta_bytes: u64,
    saw_aggregate: bool,
    file_bytes: HashMap<String, u64>,
    completed_files: HashSet<String>,
    last_logged_completed: u64,
    last_logged_files: usize,
    last_rate_bps: Option<f64>,
    tty_line_active: bool,
}

impl ProgressState {
    fn snapshot(&self, total_files: usize, now: Instant) -> ProgressSnapshot {
        let file_sum: u64 = self.file_bytes.values().copied().sum();
        let total_bytes = self
            .start_total_bytes
            .max(self.aggregate_total_bytes)
            .max(file_sum);
        let raw_completed = self
            .aggregate_completed_bytes
            .max(file_sum)
            .max(self.disk_delta_bytes);
        let completed_bytes = if total_bytes > 0 {
            raw_completed.min(total_bytes)
        } else {
            raw_completed
        };
        let elapsed_secs = now.duration_since(self.started_at).as_secs_f64();
        let rate_bps = self.last_rate_bps.filter(|r| *r > 0.0).or_else(|| {
            (elapsed_secs > 0.25 && completed_bytes > 0)
                .then(|| completed_bytes as f64 / elapsed_secs)
        });
        ProgressSnapshot {
            completed_bytes,
            total_bytes,
            completed_files: self.completed_files.len(),
            total_files,
            elapsed_secs,
            rate_bps,
        }
    }
}

/// Interactive HF-style TTY progress bar and clean non-TTY progress logger for
/// `hf-hub` snapshot downloads.
///
/// Reconciles `Start.total_bytes`, Xet `AggregateProgress` (whose active window
/// can be smaller than the full repository total), per-file `Progress` deltas,
/// and live `blobs/` disk growth so totals never shrink and Xet `.incomplete`
/// progress renders smoothly in both TTY and `genie logs -f`.
struct HfProgressReporter {
    label: String,
    blobs_dir: Option<PathBuf>,
    is_tty: bool,
    start_seen: AtomicBool,
    total_files: AtomicUsize,
    state: Mutex<ProgressState>,
}

impl HfProgressReporter {
    fn new(label: String, blobs_dir: Option<PathBuf>) -> Self {
        Self::with_tty(label, blobs_dir, std::io::stderr().is_terminal())
    }

    fn with_tty(label: String, blobs_dir: Option<PathBuf>, is_tty: bool) -> Self {
        Self {
            label,
            blobs_dir,
            is_tty,
            start_seen: AtomicBool::new(false),
            total_files: AtomicUsize::new(0),
            state: Mutex::new(ProgressState {
                started_at: Instant::now(),
                last_reported_at: None,
                last_disk_probe_at: None,
                start_total_bytes: 0,
                aggregate_total_bytes: 0,
                aggregate_completed_bytes: 0,
                initial_blobs_bytes: 0,
                disk_delta_bytes: 0,
                saw_aggregate: false,
                file_bytes: HashMap::new(),
                completed_files: HashSet::new(),
                last_logged_completed: 0,
                last_logged_files: 0,
                last_rate_bps: None,
                tty_line_active: false,
            }),
        }
    }

    fn refresh_disk_progress_locked(&self, guard: &mut ProgressState, now: Instant) {
        let Some(ref dir) = self.blobs_dir else {
            return;
        };
        let due = guard
            .last_disk_probe_at
            .is_none_or(|prev| now.duration_since(prev) >= DISK_PROBE_INTERVAL);
        if !due {
            return;
        }
        guard.last_disk_probe_at = Some(now);
        let current = sum_blobs_dir_bytes(dir);
        let delta = current.saturating_sub(guard.initial_blobs_bytes);
        if delta > guard.disk_delta_bytes {
            guard.disk_delta_bytes = delta;
        }
    }

    fn matched_files(&self) -> Option<usize> {
        self.start_seen
            .load(Ordering::Acquire)
            .then(|| self.total_files.load(Ordering::Acquire))
    }

    fn render_tty(&self, snap: ProgressSnapshot, finish_line: bool) {
        if snap.total_bytes == 0 {
            return;
        }
        let line = format_tty_progress_bar(&self.label, snap);
        let mut stderr = std::io::stderr().lock();
        if finish_line {
            let _ = writeln!(stderr, "\r\x1b[2K{line}");
        } else {
            let _ = write!(stderr, "\r\x1b[2K{line}");
        }
        let _ = stderr.flush();
    }

    fn maybe_emit_locked(
        &self,
        guard: &mut ProgressState,
        now: Instant,
        force: bool,
    ) -> Option<ProgressSnapshot> {
        self.refresh_disk_progress_locked(guard, now);
        let total_files = self.total_files.load(Ordering::Acquire);
        let snap = guard.snapshot(total_files, now);
        if snap.total_bytes == 0 {
            return None;
        }
        let done = snap.completed_bytes >= snap.total_bytes;
        if self.is_tty {
            let elapsed_ok = guard
                .last_reported_at
                .is_none_or(|prev| now.duration_since(prev) >= TTY_PROGRESS_INTERVAL);
            if force || done || elapsed_ok {
                guard.last_reported_at = Some(now);
                guard.tty_line_active = true;
                return Some(snap);
            }
            return None;
        }

        let progressed = snap.completed_bytes > guard.last_logged_completed
            || snap.completed_files > guard.last_logged_files;
        let elapsed_since = guard
            .last_reported_at
            .map(|prev| now.duration_since(prev))
            .unwrap_or(Duration::MAX);
        let should_log = force
            || done
            || (progressed && elapsed_since >= NON_TTY_PROGRESS_INTERVAL)
            || (!progressed && elapsed_since >= NON_TTY_STALL_HEARTBEAT_INTERVAL);
        if should_log {
            guard.last_reported_at = Some(now);
            guard.last_logged_completed = snap.completed_bytes;
            guard.last_logged_files = snap.completed_files;
            return Some(snap);
        }
        None
    }
}

impl Drop for HfProgressReporter {
    fn drop(&mut self) {
        if self.is_tty {
            if let Ok(mut guard) = self.state.lock() {
                if guard.tty_line_active {
                    let mut stderr = std::io::stderr().lock();
                    let _ = writeln!(stderr);
                    let _ = stderr.flush();
                    guard.tty_line_active = false;
                }
            }
        }
    }
}

impl ProgressHandler for HfProgressReporter {
    fn on_progress(&self, event: &ProgressEvent) {
        let ProgressEvent::Download(download) = event else {
            return;
        };
        match download {
            DownloadEvent::Start {
                total_files,
                total_bytes,
            } => {
                self.total_files.store(*total_files, Ordering::Release);
                self.start_seen.store(true, Ordering::Release);
                let now = Instant::now();
                let initial_blobs = self
                    .blobs_dir
                    .as_deref()
                    .map(sum_blobs_dir_bytes)
                    .unwrap_or(0);
                let initial_tty = if let Ok(mut guard) = self.state.lock() {
                    guard.started_at = now;
                    guard.start_total_bytes = *total_bytes;
                    guard.aggregate_total_bytes = 0;
                    guard.aggregate_completed_bytes = 0;
                    guard.initial_blobs_bytes = initial_blobs;
                    guard.disk_delta_bytes = 0;
                    guard.last_disk_probe_at = Some(now);
                    guard.saw_aggregate = false;
                    guard.file_bytes.clear();
                    guard.completed_files.clear();
                    guard.last_logged_completed = 0;
                    guard.last_logged_files = 0;
                    guard.last_rate_bps = None;
                    guard.last_reported_at = Some(now);
                    if self.is_tty && *total_bytes > 0 {
                        guard.tty_line_active = true;
                        Some(guard.snapshot(*total_files, now))
                    } else {
                        None
                    }
                } else {
                    None
                };
                if let Some(snap) = initial_tty {
                    self.render_tty(snap, false);
                } else if *total_bytes > 0 {
                    metal::log_info!(
                        metal::log::LogDomain::Hub,
                        "downloading {} ({total_files} file{}, {})",
                        self.label,
                        if *total_files == 1 { "" } else { "s" },
                        format_bytes(*total_bytes),
                    );
                } else if *total_files > 0 {
                    metal::log_debug!(
                        metal::log::LogDomain::Hub,
                        "using cached Hugging Face snapshot for {} ({total_files} file{})",
                        self.label,
                        if *total_files == 1 { "" } else { "s" },
                    );
                }
            }
            DownloadEvent::AggregateProgress {
                bytes_completed,
                total_bytes,
                bytes_per_sec,
            } => {
                let now = Instant::now();
                let emit = match self.state.lock() {
                    Ok(mut guard) => {
                        guard.saw_aggregate = true;
                        if *total_bytes > guard.aggregate_total_bytes {
                            guard.aggregate_total_bytes = *total_bytes;
                        }
                        if *bytes_completed > guard.aggregate_completed_bytes {
                            guard.aggregate_completed_bytes = *bytes_completed;
                        }
                        if let Some(rate) = bytes_per_sec.filter(|r| *r > 0.0) {
                            guard.last_rate_bps = Some(rate);
                        }
                        self.maybe_emit_locked(&mut guard, now, false)
                    }
                    Err(_) => None,
                };
                if let Some(snap) = emit {
                    if self.is_tty {
                        self.render_tty(snap, false);
                    } else {
                        metal::log_info!(
                            metal::log::LogDomain::Hub,
                            "{}",
                            format_non_tty_progress_line(&self.label, snap)
                        );
                    }
                }
            }
            DownloadEvent::Progress { files } => {
                let now = Instant::now();
                let emit = match self.state.lock() {
                    Ok(mut guard) => {
                        for file in files {
                            let entry = guard.file_bytes.entry(file.filename.clone()).or_insert(0);
                            if file.bytes_completed > *entry {
                                *entry = file.bytes_completed;
                            }
                            if matches!(file.status, FileStatus::Complete) {
                                guard.completed_files.insert(file.filename.clone());
                            }
                        }
                        self.maybe_emit_locked(&mut guard, now, false)
                    }
                    Err(_) => None,
                };
                if let Some(snap) = emit {
                    if self.is_tty {
                        self.render_tty(snap, false);
                    } else {
                        metal::log_info!(
                            metal::log::LogDomain::Hub,
                            "{}",
                            format_non_tty_progress_line(&self.label, snap)
                        );
                    }
                }
            }
            DownloadEvent::Complete => {
                let now = Instant::now();
                let total_files = self.total_files.load(Ordering::Acquire);
                let final_snap = self.state.lock().ok().and_then(|mut guard| {
                    let had_transfer =
                        guard.start_total_bytes > 0 || guard.aggregate_total_bytes > 0;
                    if !had_transfer {
                        return None;
                    }
                    let mut snap = guard.snapshot(total_files, now);
                    snap.completed_bytes = snap.total_bytes;
                    if total_files > 0 {
                        snap.completed_files = total_files;
                    }
                    guard.tty_line_active = false;
                    Some(snap)
                });
                if let Some(snap) = final_snap {
                    if self.is_tty {
                        self.render_tty(snap, true);
                    } else {
                        metal::log_info!(
                            metal::log::LogDomain::Hub,
                            "download complete for {} ({}, {})",
                            self.label,
                            format_bytes(snap.total_bytes),
                            format_clock_duration(snap.elapsed_secs.max(0.0) as u64),
                        );
                    }
                }
            }
        }
    }
}

/// Download (or reuse from the standard HF Hub cache) a repository or subdirectory
/// using an existing [`HFClient`].
pub async fn download_hf_repo_with_client(
    client: &HFClient,
    spec: &HfRepoSpec,
) -> Result<PathBuf, HfDownloadError> {
    let label = spec.to_string();
    metal::log_info!(metal::log::LogDomain::Hub, "resolving {label}...");

    let repo = client.model(spec.owner(), spec.repo_name());
    let reporter = Arc::new(HfProgressReporter::new(label.clone(), repo_blobs_dir(spec)));
    let allow_patterns = spec
        .subdir()
        .map(|subdir| vec![subdir_allow_pattern(subdir)]);
    let offline = is_hf_offline();

    let snapshot_root = repo
        .snapshot_download()
        .maybe_revision(spec.revision().map(str::to_string))
        .maybe_allow_patterns(allow_patterns)
        .local_files_only(offline)
        .progress(reporter.clone())
        .send()
        .await
        .map_err(|err| HfDownloadError::DownloadFailed {
            spec: label.clone(),
            detail: err.to_string(),
        })?;

    if reporter.matched_files() == Some(0) {
        return match spec.subdir() {
            Some(subdir) => Err(HfDownloadError::EmptySubdir {
                spec: label,
                subdir: subdir.to_string(),
            }),
            None => Err(HfDownloadError::DownloadFailed {
                spec: label,
                detail: "repository snapshot matched zero files".to_string(),
            }),
        };
    }

    let resolved_dir = match spec.subdir() {
        Some(subdir) => snapshot_root.join(subdir),
        None => snapshot_root,
    };

    if !resolved_dir.is_dir() {
        return match spec.subdir() {
            Some(subdir) => Err(HfDownloadError::EmptySubdir {
                spec: label,
                subdir: subdir.to_string(),
            }),
            None => Err(HfDownloadError::MissingResolvedDir {
                spec: label,
                path: resolved_dir,
            }),
        };
    }

    metal::log_debug!(
        metal::log::LogDomain::Hub,
        "resolved {label} -> {}",
        resolved_dir.display()
    );
    Ok(resolved_dir)
}

/// Resolve an optional model spec and optional drafter spec asynchronously using
/// one shared [`HFClient`].
pub async fn download_hf_specs_async(
    model_spec: Option<&HfRepoSpec>,
    drafter_spec: Option<&HfRepoSpec>,
) -> Result<(Option<PathBuf>, Option<PathBuf>), HfDownloadError> {
    if model_spec.is_none() && drafter_spec.is_none() {
        return Ok((None, None));
    }
    let client = HFClient::new().map_err(|err| HfDownloadError::ClientInit(err.to_string()))?;
    let model_dir = match model_spec {
        Some(spec) => Some(download_hf_repo_with_client(&client, spec).await?),
        None => None,
    };
    let drafter_dir = match drafter_spec {
        Some(spec) => Some(download_hf_repo_with_client(&client, spec).await?),
        None => None,
    };
    Ok((model_dir, drafter_dir))
}

/// Resolve an optional model spec and optional drafter spec synchronously via a
/// single lightweight `current_thread` tokio runtime (for `genie generate`).
pub fn download_hf_specs_blocking(
    model_spec: Option<&HfRepoSpec>,
    drafter_spec: Option<&HfRepoSpec>,
) -> Result<(Option<PathBuf>, Option<PathBuf>), HfDownloadError> {
    if model_spec.is_none() && drafter_spec.is_none() {
        return Ok((None, None));
    }
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .map_err(|err| HfDownloadError::RuntimeInit(err.to_string()))?;
    runtime.block_on(download_hf_specs_async(model_spec, drafter_spec))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_hf_repo_spec_accepts_all_valid_forms() {
        let basic = parse_hf_repo_spec("owner/repo").expect("basic owner/repo parses");
        assert_eq!(basic.owner(), "owner");
        assert_eq!(basic.repo_name(), "repo");
        assert_eq!(basic.repo_id(), "owner/repo");
        assert_eq!(basic.subdir(), None);
        assert_eq!(basic.revision(), None);
        assert_eq!(basic.to_string(), "owner/repo");
        assert_eq!(basic.default_model_id(), "repo");

        let trimmed = parse_hf_repo_spec("  owner/repo  ").expect("whitespace-padded spec parses");
        assert_eq!(trimmed, basic);

        let subdir = parse_hf_repo_spec("owner/repo/q5-dynamic").expect("single subdir parses");
        assert_eq!(subdir.repo_id(), "owner/repo");
        assert_eq!(subdir.subdir(), Some("q5-dynamic"));
        assert_eq!(subdir.revision(), None);
        assert_eq!(subdir.to_string(), "owner/repo/q5-dynamic");
        assert_eq!(subdir.default_model_id(), "repo-q5-dynamic");

        let nested = parse_hf_repo_spec("owner/repo/a/b").expect("nested subdir parses");
        assert_eq!(nested.repo_id(), "owner/repo");
        assert_eq!(nested.subdir(), Some("a/b"));
        assert_eq!(nested.revision(), None);
        assert_eq!(nested.to_string(), "owner/repo/a/b");
        assert_eq!(nested.default_model_id(), "repo-a-b");

        let with_rev = parse_hf_repo_spec("owner/repo@main").expect("repo with revision parses");
        assert_eq!(with_rev.repo_id(), "owner/repo");
        assert_eq!(with_rev.subdir(), None);
        assert_eq!(with_rev.revision(), Some("main"));
        assert_eq!(with_rev.to_string(), "owner/repo@main");

        let subdir_rev = parse_hf_repo_spec("owner/repo/q5-dynamic@rev123")
            .expect("subdir with revision parses");
        assert_eq!(subdir_rev.repo_id(), "owner/repo");
        assert_eq!(subdir_rev.subdir(), Some("q5-dynamic"));
        assert_eq!(subdir_rev.revision(), Some("rev123"));
        assert_eq!(subdir_rev.to_string(), "owner/repo/q5-dynamic@rev123");

        let slash_rev =
            parse_hf_repo_spec("owner/repo/a/b@refs/pr/7").expect("slash revision parses");
        assert_eq!(slash_rev.subdir(), Some("a/b"));
        assert_eq!(slash_rev.revision(), Some("refs/pr/7"));
    }

    #[test]
    fn parse_hf_repo_spec_rejects_invalid_and_traversal_forms() {
        let invalid_cases = [
            "",
            "   ",
            "owner",
            "owner/",
            "/owner/repo",
            "owner/repo/",
            "owner/repo/sub/",
            "owner//repo",
            "owner/repo//sub",
            "./repo",
            "owner/.",
            "owner/repo/.",
            "owner/repo/a/./b",
            "../repo",
            "owner/..",
            "owner/repo/..",
            "owner/repo/a/../b",
            "owner/repo@",
            "owner/repo@   ",
            "@main",
            "owner@main",
            "owner/repo@rev/..",
            "owner/repo@rev/.",
            "owner/repo@/main",
            "owner/repo@main/",
            "owner/repo@a@b",
            "owner/repo@bad rev",
            "owner /repo",
            "owner/repo sub",
            "owner\\repo",
            "owner/repo\\sub",
        ];

        for raw in invalid_cases {
            let err = parse_hf_repo_spec(raw).expect_err(&format!("spec {raw:?} must be rejected"));
            assert!(
                matches!(err, HfDownloadError::InvalidSpec { .. }),
                "expected InvalidSpec for {raw:?}, got {err:?}"
            );
            assert!(
                !err.to_string().is_empty(),
                "error display for {raw:?} must be descriptive"
            );
        }
    }

    #[test]
    fn subdir_allow_pattern_scopes_strictly_to_subdir_and_escapes_globs() {
        assert_eq!(subdir_allow_pattern("q5-dynamic"), "q5-dynamic/**");
        assert_eq!(subdir_allow_pattern("a/b"), "a/b/**");
        assert_eq!(subdir_allow_pattern("v1[test]*?"), "v1\\[test\\]\\*\\?/**");
    }

    #[test]
    fn format_bytes_renders_readable_units() {
        assert_eq!(format_bytes(512), "512 B");
        assert_eq!(format_bytes(2048), "2.0 KiB");
        assert_eq!(format_bytes(5 * 1024 * 1024), "5.0 MiB");
        assert_eq!(format_bytes(2 * 1024 * 1024 * 1024), "2.00 GiB");
    }

    #[test]
    fn progress_reporter_aggregates_per_file_http_progress_without_xet_aggregate() {
        use hf_hub::progress::{FileProgress, FileStatus};

        let reporter = HfProgressReporter::new("owner/repo".to_string(), None);
        reporter.on_progress(&ProgressEvent::Download(DownloadEvent::Start {
            total_files: 2,
            total_bytes: 1000,
        }));
        reporter.on_progress(&ProgressEvent::Download(DownloadEvent::Progress {
            files: vec![FileProgress {
                filename: "a.safetensors".to_string(),
                bytes_completed: 400,
                total_bytes: 600,
                status: FileStatus::InProgress,
            }],
        }));
        reporter.on_progress(&ProgressEvent::Download(DownloadEvent::Progress {
            files: vec![FileProgress {
                filename: "b.safetensors".to_string(),
                bytes_completed: 250,
                total_bytes: 400,
                status: FileStatus::InProgress,
            }],
        }));

        let guard = reporter.state.lock().expect("state lock");
        assert!(!guard.saw_aggregate);
        assert_eq!(guard.file_bytes.values().copied().sum::<u64>(), 650);
    }

    #[test]
    fn progress_reporter_preserves_start_total_when_xet_aggregate_reports_partial_window() {
        let reporter = HfProgressReporter::with_tty("gpustack/qwen4".to_string(), None, false);
        let full_total = 32 * 1024 * 1024 * 1024u64;
        let partial_window = 8 * 1024 * 1024 * 1024u64;
        reporter.on_progress(&ProgressEvent::Download(DownloadEvent::Start {
            total_files: 50,
            total_bytes: full_total,
        }));
        reporter.on_progress(&ProgressEvent::Download(DownloadEvent::AggregateProgress {
            bytes_completed: 0,
            total_bytes: partial_window,
            bytes_per_sec: None,
        }));

        let guard = reporter.state.lock().expect("state lock");
        let snap = guard.snapshot(50, Instant::now());
        assert_eq!(
            snap.total_bytes, full_total,
            "partial Xet active-window total must never shrink Start.total_bytes"
        );
        assert_eq!(snap.completed_bytes, 0);
    }

    #[test]
    fn progress_reporter_non_tty_suppresses_zero_byte_spam_within_heartbeat_window() {
        let reporter = HfProgressReporter::with_tty("gpustack/qwen4".to_string(), None, false);
        let start = Instant::now();
        {
            let mut guard = reporter.state.lock().expect("state lock");
            guard.started_at = start;
            guard.start_total_bytes = 10_000;
            guard.aggregate_completed_bytes = 500;
            guard.last_logged_completed = 500;
            guard.last_reported_at = Some(start);
            assert!(
                reporter
                    .maybe_emit_locked(&mut guard, start + Duration::from_millis(500), false)
                    .is_none(),
                "unchanged state must not spam faster than the heartbeat interval"
            );
            assert!(
                reporter
                    .maybe_emit_locked(&mut guard, start + Duration::from_secs(3), false)
                    .is_some(),
                "heartbeat must still emit during mid-download Xet pauses so genie logs -f stays live"
            );
        }
    }

    #[test]
    fn tty_progress_bar_formats_hf_style_bar_and_eta() {
        let bar = format_tty_progress_bar(
            "gpustack/Qwen4-35B-A3B-MLX-4bit-dynamic",
            ProgressSnapshot {
                completed_bytes: 10 * 1024 * 1024 * 1024,
                total_bytes: 20 * 1024 * 1024 * 1024,
                completed_files: 12,
                total_files: 50,
                elapsed_secs: 72.0,
                rate_bps: Some(100.0 * 1024.0 * 1024.0),
            },
        );
        assert!(bar
            .starts_with("Fetching gpustack/Qwen4-35B-A3B-MLX-4bit-dynamic (12/50 files):  50% |"));
        assert!(bar.contains("10.00 GiB/20.00 GiB"));
        assert!(bar.contains("[01:12<01:42, 100.0 MiB/s]"));
    }

    #[test]
    fn resolve_hf_hub_cache_dir_follows_standard_env_precedence() {
        let explicit = resolve_hf_hub_cache_dir_with(&|k| match k {
            "HF_HUB_CACHE" => Some("/custom/hub".to_string()),
            "HF_HOME" => Some("/ignored/home".to_string()),
            "HOME" => Some("/Users/test".to_string()),
            _ => None,
        });
        assert_eq!(explicit, Some(PathBuf::from("/custom/hub")));

        let hf_home = resolve_hf_hub_cache_dir_with(&|k| match k {
            "HF_HOME" => Some("/custom/hf".to_string()),
            "HOME" => Some("/Users/test".to_string()),
            _ => None,
        });
        assert_eq!(hf_home, Some(PathBuf::from("/custom/hf/hub")));

        let fallback = resolve_hf_hub_cache_dir_with(&|k| match k {
            "HOME" => Some("/Users/test".to_string()),
            _ => None,
        });
        assert_eq!(
            fallback,
            Some(PathBuf::from("/Users/test/.cache/huggingface/hub"))
        );
    }
}
