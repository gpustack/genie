//! Hugging Face Hub model and speculator download via `hf-hub` (with built-in Xet transfer).
//!
//! Downloads files into the standard Hugging Face Hub cache (`$HF_HUB_CACHE`,
//! `$HF_HOME/hub`, or `~/.cache/huggingface/hub`) using the exact snapshot/blob
//! layout shared by `hf`, `mlx-lm`, `mlx-vlm`, and `transformers`.

use std::collections::{HashMap, HashSet};
use std::fmt;
use std::io::{IsTerminal, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use hf_hub::progress::{DownloadEvent, FileStatus, ProgressEvent, ProgressHandler};
use hf_hub::repository::RepoTreeEntry;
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

/// Interval at which an in-flight download re-checks its cancel flag.
const CANCEL_POLL_INTERVAL: Duration = Duration::from_millis(100);

/// Longest wait for a canceled download's runtime to join its worker and blocking threads.
const RUNTIME_SHUTDOWN_TIMEOUT: Duration = Duration::from_secs(5);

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
    /// The download was canceled before it completed.
    Canceled { spec: String },
    /// The Hugging Face repository contains `.gguf` shards without `config.json`.
    GgufOnlyRepo {
        spec: String,
        repo_id: String,
        gguf_files: Vec<String>,
        ple_files: Vec<String>,
    },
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
            Self::Canceled { spec } => {
                write!(f, "download of Hugging Face repo '{spec}' was canceled")
            }
            Self::GgufOnlyRepo {
                spec,
                repo_id,
                gguf_files,
                ple_files,
            } => {
                let sample_backbone = gguf_files
                    .first()
                    .map(String::as_str)
                    .unwrap_or("<shard-00001-of-NNNNN.gguf>");
                let ple_flag = match ple_files.first() {
                    Some(ple) => format!(" --ple ./{ple}"),
                    None => " [--ple <engram.gguf>]".to_string(),
                };
                let ple_include = match ple_files.first() {
                    Some(ple) => format!(" --include \"{ple}\""),
                    None => String::new(),
                };
                let preview_source = if gguf_files.is_empty() {
                    ple_files
                } else {
                    gguf_files
                };
                let preview: Vec<&str> =
                    preview_source.iter().take(4).map(String::as_str).collect();
                let more = preview_source.len().saturating_sub(preview.len());
                let preview_list = if more > 0 {
                    format!("{} (+{more} more)", preview.join(", "))
                } else {
                    preview.join(", ")
                };
                write!(
                    f,
                    "Hugging Face repo '{spec}' is a GGUF-only repository (no config.json; found: {preview_list}).\n\
                     `--model-hf` expects a safetensors/config.json checkpoint and will not auto-download multi-quant GGUF repos.\n\
                     Download the desired GGUF backbone shards and optional PLE/Engram shard locally, e.g.:\n\
                       hf download {repo_id} --include \"<quant-dir>/*.gguf\"{ple_include} --local-dir ./model\n\
                     Then run Genie with:\n\
                       --model ./model/{sample_backbone}{ple_flag} (or `--gguf-shard <engram.gguf>`)"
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

/// Callback receiving user-facing progress lines (`line`, `in_place`) during a
/// Hugging Face Hub download.
pub type DownloadProgressCallback = Arc<dyn Fn(&str, bool) + Send + Sync>;

/// Optional logging and live-progress wiring for Hugging Face Hub downloads.
#[derive(Clone, Default)]
pub struct HfDownloadOptions {
    /// Served model label attached to `[hub]` structured logs (`model=<name>`).
    pub log_model: Option<String>,
    /// Optional sink mirrored alongside `[hub]` logs for streaming clients
    /// (such as `genie attach --preload`).
    pub on_progress: Option<DownloadProgressCallback>,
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
    log_model: Option<String>,
    on_progress: Option<DownloadProgressCallback>,
    is_tty: bool,
    start_seen: AtomicBool,
    total_files: AtomicUsize,
    state: Mutex<ProgressState>,
}

impl HfProgressReporter {
    fn new(label: String, blobs_dir: Option<PathBuf>, options: &HfDownloadOptions) -> Self {
        Self::with_tty_and_options(label, blobs_dir, std::io::stderr().is_terminal(), options)
    }

    #[cfg(test)]
    fn with_tty(label: String, blobs_dir: Option<PathBuf>, is_tty: bool) -> Self {
        Self::with_tty_and_options(label, blobs_dir, is_tty, &HfDownloadOptions::default())
    }

    fn with_tty_and_options(
        label: String,
        blobs_dir: Option<PathBuf>,
        is_tty: bool,
        options: &HfDownloadOptions,
    ) -> Self {
        Self {
            label,
            blobs_dir,
            log_model: options.log_model.clone(),
            on_progress: options.on_progress.clone(),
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

    fn emit_log(&self, level: metal::log::LogLevel, message: &str) {
        metal::log::emit(
            level,
            metal::log::LogDomain::Hub,
            self.log_model.as_deref(),
            format_args!("{message}"),
        );
    }

    fn notify_observer(&self, line: &str, in_place: bool) {
        if let Some(cb) = &self.on_progress {
            cb(line, in_place);
        }
    }

    fn emit_progress_snapshot(&self, snap: ProgressSnapshot) {
        let line = format_non_tty_progress_line(&self.label, snap);
        if self.is_tty {
            self.render_tty(snap, false);
        } else {
            self.emit_log(metal::log::LogLevel::Info, &line);
        }
        self.notify_observer(&line, true);
    }

    /// Periodic tick driven while a download is active so `blobs/` disk growth
    /// and stall heartbeats continue emitting even when Xet pauses callbacks.
    fn tick(&self) {
        if !self.start_seen.load(Ordering::Acquire) {
            return;
        }
        let now = Instant::now();
        let emit = match self.state.lock() {
            Ok(mut guard) => self.maybe_emit_locked(&mut guard, now, false),
            Err(_) => None,
        };
        if let Some(snap) = emit {
            self.emit_progress_snapshot(snap);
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

    /// Emit the final completion line once the entire `snapshot_download()` call
    /// returns `Ok`.
    ///
    /// `hf-hub` 1.0 emits nested `DownloadEvent::Start` / `DownloadEvent::Complete`
    /// events for every individual non-Xet HTTP file inside `snapshot_download()`,
    /// so completion cannot be triggered from `on_progress(DownloadEvent::Complete)`.
    fn finish(&self) {
        let now = Instant::now();
        let total_files = self.total_files.load(Ordering::Acquire);
        let final_snap = self.state.lock().ok().and_then(|mut guard| {
            let had_transfer = guard.start_total_bytes > 0 || guard.aggregate_total_bytes > 0;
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
            let done_msg = format!(
                "download complete for {} ({}, {})",
                self.label,
                format_bytes(snap.total_bytes),
                format_clock_duration(snap.elapsed_secs.max(0.0) as u64),
            );
            if self.is_tty {
                self.render_tty(snap, true);
            } else {
                self.emit_log(metal::log::LogLevel::Info, &done_msg);
            }
            self.notify_observer(&done_msg, false);
        }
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
                // `hf-hub` 1.0 emits one outer `Start` for the full snapshot, then a
                // nested `Start { total_files: 1, total_bytes: file_size }` for each
                // non-Xet HTTP file downloaded concurrently. Only the first `Start`
                // owns the snapshot totals; nested `Start` events must not clobber it.
                if self.start_seen.swap(true, Ordering::AcqRel) {
                    return;
                }
                self.total_files.store(*total_files, Ordering::Release);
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
                    let start_msg = format!(
                        "downloading {} ({total_files} file{}, {})",
                        self.label,
                        if *total_files == 1 { "" } else { "s" },
                        format_bytes(*total_bytes),
                    );
                    self.notify_observer(&start_msg, false);
                } else if *total_bytes > 0 {
                    let start_msg = format!(
                        "downloading {} ({total_files} file{}, {})",
                        self.label,
                        if *total_files == 1 { "" } else { "s" },
                        format_bytes(*total_bytes),
                    );
                    self.emit_log(metal::log::LogLevel::Info, &start_msg);
                    self.notify_observer(&start_msg, false);
                } else if *total_files > 0 {
                    let cached_msg = format!(
                        "using cached Hugging Face snapshot for {} ({total_files} file{})",
                        self.label,
                        if *total_files == 1 { "" } else { "s" },
                    );
                    self.emit_log(metal::log::LogLevel::Debug, &cached_msg);
                    self.notify_observer(&cached_msg, false);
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
                    self.emit_progress_snapshot(snap);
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
                    self.emit_progress_snapshot(snap);
                }
            }
            DownloadEvent::Complete => {
                // `hf-hub` 1.0 emits `Complete` twice per nested non-Xet HTTP file
                // before the snapshot finishes; final completion is emitted once by
                // `HfProgressReporter::finish()` after `snapshot_download()` returns.
            }
        }
    }
}

/// Download (or reuse from the standard HF Hub cache) a repository or subdirectory
/// using an existing [`HFClient`].
#[allow(dead_code)]
pub async fn download_hf_repo_with_client(
    client: &HFClient,
    spec: &HfRepoSpec,
) -> Result<PathBuf, HfDownloadError> {
    download_hf_repo_with_client_options(client, spec, &HfDownloadOptions::default()).await
}

/// Drops an owned tokio [`JoinHandle`] by aborting its task on every exit path
/// (normal completion, future cancellation/drop, or panic unwind).
struct AbortOnDrop(tokio::task::JoinHandle<()>);

impl Drop for AbortOnDrop {
    fn drop(&mut self) {
        self.0.abort();
    }
}

/// Download (or reuse from the standard HF Hub cache) a repository or subdirectory
/// using an existing [`HFClient`] with explicit logging and progress options.
pub async fn download_hf_repo_with_client_options(
    client: &HFClient,
    spec: &HfRepoSpec,
    options: &HfDownloadOptions,
) -> Result<PathBuf, HfDownloadError> {
    let label = spec.to_string();
    let resolving_msg = format!("resolving {label}...");
    metal::log::emit(
        metal::log::LogLevel::Info,
        metal::log::LogDomain::Hub,
        options.log_model.as_deref(),
        format_args!("{resolving_msg}"),
    );
    if let Some(cb) = &options.on_progress {
        cb(&resolving_msg, false);
    }

    let repo = client.model(spec.owner(), spec.repo_name());
    let reporter = Arc::new(HfProgressReporter::new(
        label.clone(),
        repo_blobs_dir(spec),
        options,
    ));
    let allow_patterns = spec
        .subdir()
        .map(|subdir| vec![subdir_allow_pattern(subdir)]);
    let offline = is_hf_offline();

    if !offline && resolve_cached_hf_snapshot(spec).is_none() {
        if let Ok(info) = repo
            .info()
            .maybe_revision(spec.revision().map(str::to_string))
            .send()
            .await
        {
            let scoped_rels: Vec<String> = info
                .siblings
                .unwrap_or_default()
                .into_iter()
                .filter_map(|s| strip_repo_subdir(&s.rfilename, spec.subdir()).map(str::to_string))
                .collect();
            let rel_refs: Vec<&str> = scoped_rels.iter().map(String::as_str).collect();
            if let Some(err) = detect_gguf_only_hf_repo_error(spec, &rel_refs) {
                return Err(err);
            }
        }
    }

    let hb_reporter = Arc::clone(&reporter);
    let _heartbeat_guard = AbortOnDrop(tokio::spawn(async move {
        let mut ticker = tokio::time::interval(DISK_PROBE_INTERVAL);
        ticker.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
        ticker.tick().await;
        loop {
            ticker.tick().await;
            hb_reporter.tick();
        }
    }));

    let snapshot_result = repo
        .snapshot_download()
        .maybe_revision(spec.revision().map(str::to_string))
        .maybe_allow_patterns(allow_patterns)
        .local_files_only(offline)
        .progress(reporter.clone())
        .send()
        .await;
    drop(_heartbeat_guard);

    let snapshot_root = snapshot_result.map_err(|err| HfDownloadError::DownloadFailed {
        spec: label.clone(),
        detail: err.to_string(),
    })?;
    reporter.finish();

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

    check_gguf_only_hf_dir(spec, &resolved_dir)?;

    metal::log::emit(
        metal::log::LogLevel::Debug,
        metal::log::LogDomain::Hub,
        options.log_model.as_deref(),
        format_args!("resolved {label} -> {}", resolved_dir.display()),
    );
    Ok(resolved_dir)
}

/// Resolve an optional model spec and optional drafter spec asynchronously using
/// one shared [`HFClient`].
pub async fn download_hf_specs_async(
    model_spec: Option<&HfRepoSpec>,
    drafter_spec: Option<&HfRepoSpec>,
) -> Result<(Option<PathBuf>, Option<PathBuf>), HfDownloadError> {
    download_hf_specs_async_with_options(model_spec, drafter_spec, &HfDownloadOptions::default())
        .await
}

/// Resolve an optional model spec and optional drafter spec asynchronously using
/// one shared [`HFClient`] with explicit logging and progress options.
pub async fn download_hf_specs_async_with_options(
    model_spec: Option<&HfRepoSpec>,
    drafter_spec: Option<&HfRepoSpec>,
    options: &HfDownloadOptions,
) -> Result<(Option<PathBuf>, Option<PathBuf>), HfDownloadError> {
    if model_spec.is_none() && drafter_spec.is_none() {
        return Ok((None, None));
    }
    let client = HFClient::new().map_err(|err| HfDownloadError::ClientInit(err.to_string()))?;
    let model_dir = match model_spec {
        Some(spec) => Some(download_hf_repo_with_client_options(&client, spec, options).await?),
        None => None,
    };
    let drafter_dir = match drafter_spec {
        Some(spec) => Some(download_hf_repo_with_client_options(&client, spec, options).await?),
        None => None,
    };
    Ok((model_dir, drafter_dir))
}

/// Resolve an optional model spec and optional drafter spec on a dedicated tokio
/// runtime that is shut down when `cancel` is set.
///
/// Dropping an `hf-hub` download future leaves its Xet transfer running in the
/// background, so cancellation must tear down the runtime that owns it. The
/// partial `*.incomplete` blobs stay in the cache.
pub fn download_hf_specs_cancelable(
    model_spec: Option<&HfRepoSpec>,
    drafter_spec: Option<&HfRepoSpec>,
    cancel: &AtomicBool,
) -> Result<(Option<PathBuf>, Option<PathBuf>), HfDownloadError> {
    download_hf_specs_cancelable_with_options(
        model_spec,
        drafter_spec,
        cancel,
        &HfDownloadOptions::default(),
    )
}

/// Resolve an optional model spec and optional drafter spec on a dedicated tokio
/// runtime with explicit logging and live-progress options.
pub fn download_hf_specs_cancelable_with_options(
    model_spec: Option<&HfRepoSpec>,
    drafter_spec: Option<&HfRepoSpec>,
    cancel: &AtomicBool,
    options: &HfDownloadOptions,
) -> Result<(Option<PathBuf>, Option<PathBuf>), HfDownloadError> {
    let Some(label) = model_spec.or(drafter_spec).map(ToString::to_string) else {
        return Ok((None, None));
    };
    let emit_canceled = || {
        let msg = format!("download canceled for {label}");
        metal::log::emit(
            metal::log::LogLevel::Info,
            metal::log::LogDomain::Hub,
            options.log_model.as_deref(),
            format_args!("{msg}"),
        );
        if let Some(cb) = &options.on_progress {
            cb(&msg, false);
        }
    };
    if cancel.load(Ordering::SeqCst) {
        emit_canceled();
        return Err(HfDownloadError::Canceled { spec: label });
    }
    let runtime = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
        .map_err(|err| HfDownloadError::RuntimeInit(err.to_string()))?;
    let (sender, receiver) = std::sync::mpsc::channel();
    let model_spec = model_spec.cloned();
    let drafter_spec = drafter_spec.cloned();
    // Gate task observer callbacks behind `suppress_progress` so canceling
    // stops further progress lines before `emit_canceled()` fires and while
    // `runtime.shutdown_timeout()` drains background workers.
    let suppress_progress = Arc::new(AtomicBool::new(false));
    let mut task_options = options.clone();
    if let Some(inner_cb) = task_options.on_progress.take() {
        let gate = Arc::clone(&suppress_progress);
        task_options.on_progress = Some(Arc::new(move |line: &str, in_place: bool| {
            if !gate.load(Ordering::Acquire) {
                inner_cb(line, in_place);
            }
        }));
    }
    runtime.spawn(async move {
        let result = download_hf_specs_async_with_options(
            model_spec.as_ref(),
            drafter_spec.as_ref(),
            &task_options,
        )
        .await;
        let _ = sender.send(result);
    });
    let outcome = loop {
        if cancel.load(Ordering::SeqCst) {
            suppress_progress.store(true, Ordering::Release);
            emit_canceled();
            break Err(HfDownloadError::Canceled { spec: label });
        }
        match receiver.recv_timeout(CANCEL_POLL_INTERVAL) {
            Ok(result) => break result,
            Err(std::sync::mpsc::RecvTimeoutError::Timeout) => {}
            Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => {
                break Err(HfDownloadError::DownloadFailed {
                    spec: label,
                    detail: "download task ended without a result".to_string(),
                });
            }
        }
    };
    runtime.shutdown_timeout(RUNTIME_SHUTDOWN_TIMEOUT);
    outcome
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

/// One file entry inside a remote Hugging Face repository with its exact byte size.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RemoteRepoFile {
    /// Path relative to the target root (`subdir` stripped when `spec.subdir()` is set).
    pub path: String,
    /// Exact file size in bytes (preferring LFS payload size when LFS-backed).
    pub size_bytes: u64,
}

/// Lightweight metadata fetched from a remote Hugging Face repository without
/// downloading any model weights.
#[derive(Debug, Clone)]
pub struct RemoteModelMetadata {
    pub spec: HfRepoSpec,
    pub config_json: String,
    pub index_json: Option<String>,
    pub files: Vec<RemoteRepoFile>,
    /// Optional parsed safetensors JSON headers (fetched via small HTTP byte-range
    /// requests only for shards needed to separate disk-backed PLE/engrams or
    /// MoE routed experts from resident GPU weights).
    pub safetensors_headers: HashMap<String, serde_json::Value>,
}

/// Check if a Hugging Face repo spec already has a complete snapshot directory
/// on local disk (`config.json` + at least one `.safetensors` file).
pub fn resolve_cached_hf_snapshot(spec: &HfRepoSpec) -> Option<PathBuf> {
    let hub_dir = resolve_hf_hub_cache_dir()?;
    let repo_dir = hub_dir.join(format!("models--{}--{}", spec.owner(), spec.repo_name()));
    let snapshots_dir = repo_dir.join("snapshots");
    if !snapshots_dir.is_dir() {
        return None;
    }

    let rev = spec.revision().unwrap_or("main");
    let mut candidate_roots: Vec<PathBuf> = Vec::new();
    let ref_file = repo_dir.join("refs").join(rev);
    if let Ok(commit) = std::fs::read_to_string(&ref_file) {
        let trimmed = commit.trim();
        if !trimmed.is_empty() {
            candidate_roots.push(snapshots_dir.join(trimmed));
        }
    }
    // Direct commit SHA revision (not under refs/).
    candidate_roots.push(snapshots_dir.join(rev));

    for root in candidate_roots {
        let resolved = match spec.subdir() {
            Some(subdir) => root.join(subdir),
            None => root,
        };
        if resolved.join("config.json").is_file() && dir_has_safetensors(&resolved) {
            return Some(resolved);
        }
    }
    None
}

/// Return whether a lowercased GGUF filename contains a delimiter-bounded
/// `engram` or `ple` token (avoiding false matches like `Multiple.gguf`).
fn is_ple_filename_hint(lower_name: &str) -> bool {
    lower_name
        .split(|c: char| !c.is_ascii_alphanumeric())
        .any(|tok| matches!(tok, "engram" | "ple"))
}

/// Detect whether a Hugging Face repository file listing represents a GGUF-only
/// repo (contains `.gguf` files without `config.json`) and return an actionable
/// [`HfDownloadError::GgufOnlyRepo`] guiding the user to download the GGUF shards
/// and pass `--model <shard-1.gguf> [--ple <engram.gguf>]`.
pub fn detect_gguf_only_hf_repo_error(
    spec: &HfRepoSpec,
    repo_files: &[&str],
) -> Option<HfDownloadError> {
    if repo_files.contains(&"config.json") {
        return None;
    }
    let mut backbone_files = Vec::new();
    let mut ple_files = Vec::new();
    for path in repo_files {
        let is_gguf = Path::new(path)
            .extension()
            .and_then(|ext| ext.to_str())
            .is_some_and(|ext| ext.eq_ignore_ascii_case("gguf"));
        if !is_gguf {
            continue;
        }
        let lower_name = Path::new(path)
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or(path)
            .to_ascii_lowercase();
        if is_ple_filename_hint(&lower_name) {
            ple_files.push((*path).to_string());
        } else {
            backbone_files.push((*path).to_string());
        }
    }
    if backbone_files.is_empty() && ple_files.is_empty() {
        return None;
    }
    backbone_files.sort();
    ple_files.sort();
    Some(HfDownloadError::GgufOnlyRepo {
        spec: spec.to_string(),
        repo_id: spec.repo_id().to_string(),
        gguf_files: backbone_files,
        ple_files,
    })
}

/// Inspect a resolved local HF snapshot directory and reject GGUF-only layouts
/// (no `config.json`, one or more `.gguf` files) with [`HfDownloadError::GgufOnlyRepo`].
pub fn check_gguf_only_hf_dir(spec: &HfRepoSpec, dir: &Path) -> Result<(), HfDownloadError> {
    if dir.join("config.json").is_file() {
        return Ok(());
    }
    let mut rel_files = Vec::new();
    let entries = match std::fs::read_dir(dir) {
        Ok(entries) => entries,
        Err(err) => {
            metal::log::emit(
                metal::log::LogLevel::Warn,
                metal::log::LogDomain::Hub,
                None,
                format_args!(
                    "cannot inspect cached HF snapshot '{}' for GGUF-only layout: {err}",
                    dir.display()
                ),
            );
            return Ok(());
        }
    };
    for entry in entries.flatten() {
        let path = entry.path();
        let name = entry.file_name().to_string_lossy().into_owned();
        if path.is_file() {
            rel_files.push(name);
        } else if path.is_dir() && !name.starts_with('.') {
            if let Ok(sub_entries) = std::fs::read_dir(&path) {
                for sub in sub_entries.flatten() {
                    if sub.path().is_file() {
                        rel_files.push(format!("{name}/{}", sub.file_name().to_string_lossy()));
                    }
                }
            }
        }
    }
    let refs: Vec<&str> = rel_files.iter().map(String::as_str).collect();
    if let Some(err) = detect_gguf_only_hf_repo_error(spec, &refs) {
        return Err(err);
    }
    Ok(())
}

fn dir_has_safetensors(dir: &PathBuf) -> bool {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return false;
    };
    entries.flatten().any(|entry| {
        entry
            .path()
            .extension()
            .and_then(|ext| ext.to_str())
            .is_some_and(|ext| ext.eq_ignore_ascii_case("safetensors"))
    })
}

fn strip_repo_subdir<'a>(repo_path: &'a str, subdir: Option<&str>) -> Option<&'a str> {
    match subdir {
        Some(sub) => {
            let trimmed = sub.trim_matches('/');
            let rest = repo_path.strip_prefix(trimmed)?;
            rest.strip_prefix('/')
        }
        None => Some(repo_path),
    }
}

fn join_repo_path(subdir: Option<&str>, rel_path: &str) -> String {
    match subdir {
        Some(sub) => format!(
            "{}/{}",
            sub.trim_matches('/'),
            rel_path.trim_start_matches('/')
        ),
        None => rel_path.trim_start_matches('/').to_string(),
    }
}

/// Maximum safetensors JSON header size fetched via HTTP Range for remote
/// metadata inspection (`32 MiB`, far above real shard headers of 50–500 KiB).
const MAX_REMOTE_SAFETENSORS_HEADER_BYTES: u64 = 32 * 1024 * 1024;

async fn fetch_remote_safetensors_header(
    repo: &hf_hub::repository::HFRepository<hf_hub::repository::RepoTypeModel>,
    repo_path: &str,
    revision: Option<&str>,
) -> Option<serde_json::Value> {
    let prefix = repo
        .download_file_to_bytes()
        .filename(repo_path)
        .maybe_revision(revision.map(str::to_string))
        .range(0..8)
        .send()
        .await
        .ok()?;
    if prefix.len() < 8 {
        return None;
    }
    let header_len = u64::from_le_bytes(prefix[..8].try_into().ok()?);
    if header_len == 0 || header_len > MAX_REMOTE_SAFETENSORS_HEADER_BYTES {
        return None;
    }
    let header_bytes = repo
        .download_file_to_bytes()
        .filename(repo_path)
        .maybe_revision(revision.map(str::to_string))
        .range(8..(8 + header_len))
        .send()
        .await
        .ok()?;
    serde_json::from_slice::<serde_json::Value>(&header_bytes).ok()
}

/// Fetch lightweight repository metadata (`config.json`, exact `.safetensors`
/// sizes, and optional shard JSON headers for disk-backed PLE/expert splitting)
/// without downloading any weight blobs.
pub async fn fetch_remote_repo_metadata_async(
    spec: &HfRepoSpec,
) -> Result<RemoteModelMetadata, HfDownloadError> {
    let label = spec.to_string();
    let client = HFClient::new().map_err(|err| HfDownloadError::ClientInit(err.to_string()))?;
    let repo = client.model(spec.owner(), spec.repo_name());
    let revision = spec.revision();

    let info = repo
        .info()
        .maybe_revision(revision.map(str::to_string))
        .send()
        .await
        .map_err(|err| HfDownloadError::DownloadFailed {
            spec: label.clone(),
            detail: format!("failed to query HF repository metadata: {err}"),
        })?;

    let siblings = info.siblings.unwrap_or_default();
    let mut scoped_repo_paths: Vec<(String, String)> = Vec::new();
    for sibling in siblings {
        if let Some(rel) = strip_repo_subdir(&sibling.rfilename, spec.subdir()) {
            scoped_repo_paths.push((sibling.rfilename.clone(), rel.to_string()));
        }
    }
    if scoped_repo_paths.is_empty() {
        return match spec.subdir() {
            Some(subdir) => Err(HfDownloadError::EmptySubdir {
                spec: label,
                subdir: subdir.to_string(),
            }),
            None => Err(HfDownloadError::DownloadFailed {
                spec: label,
                detail: "repository contains no files".to_string(),
            }),
        };
    }

    let scoped_rel_refs: Vec<&str> = scoped_repo_paths
        .iter()
        .map(|(_, rel)| rel.as_str())
        .collect();
    if let Some(err) = detect_gguf_only_hf_repo_error(spec, &scoped_rel_refs) {
        return Err(err);
    }

    let config_repo_path = join_repo_path(spec.subdir(), "config.json");
    let config_bytes = repo
        .download_file_to_bytes()
        .filename(&config_repo_path)
        .maybe_revision(revision.map(str::to_string))
        .send()
        .await
        .map_err(|err| HfDownloadError::DownloadFailed {
            spec: label.clone(),
            detail: format!("failed to fetch {config_repo_path}: {err}"),
        })?;
    let config_json = String::from_utf8(config_bytes.to_vec()).map_err(|err| {
        HfDownloadError::DownloadFailed {
            spec: label.clone(),
            detail: format!("{config_repo_path} is not valid UTF-8: {err}"),
        }
    })?;

    // Query exact byte sizes for all `.safetensors` files (including LFS payload sizes).
    let safetensors_repo_paths: Vec<String> = scoped_repo_paths
        .iter()
        .filter(|(_, rel)| rel.ends_with(".safetensors"))
        .map(|(full, _)| full.clone())
        .collect();
    let mut size_by_repo_path: HashMap<String, u64> = HashMap::new();
    for chunk in safetensors_repo_paths.chunks(64) {
        let entries = repo
            .get_paths_info()
            .paths(chunk.to_vec())
            .maybe_revision(revision.map(str::to_string))
            .send()
            .await
            .map_err(|err| HfDownloadError::DownloadFailed {
                spec: label.clone(),
                detail: format!("failed to fetch file sizes: {err}"),
            })?;
        for entry in entries {
            if let RepoTreeEntry::File {
                path, size, lfs, ..
            } = entry
            {
                let effective = lfs.map_or(size, |meta| meta.size.unwrap_or(0).max(size));
                size_by_repo_path.insert(path, effective);
            }
        }
    }

    let files: Vec<RemoteRepoFile> = scoped_repo_paths
        .iter()
        .map(|(full, rel)| RemoteRepoFile {
            path: rel.clone(),
            size_bytes: size_by_repo_path.get(full).copied().unwrap_or(0),
        })
        .collect();

    let has_index = files
        .iter()
        .any(|f| f.path == "model.safetensors.index.json");
    let index_json = if has_index {
        let idx_repo_path = join_repo_path(spec.subdir(), "model.safetensors.index.json");
        repo.download_file_to_bytes()
            .filename(&idx_repo_path)
            .maybe_revision(revision.map(str::to_string))
            .send()
            .await
            .ok()
            .and_then(|bytes| String::from_utf8(bytes.to_vec()).ok())
    } else {
        None
    };

    // Fetch ONLY the small safetensors JSON headers of relevant shards via HTTP Range
    // so GPU-resident vs disk-backed byte counts and post-normalization MoE slot geometry
    // are exact without downloading any tensor data.
    let mut safetensors_headers: HashMap<String, serde_json::Value> = HashMap::new();
    for shard in select_remote_header_shards(&config_json, index_json.as_deref(), &files) {
        let shard_repo_path = join_repo_path(spec.subdir(), &shard);
        if let Some(hdr) = fetch_remote_safetensors_header(&repo, &shard_repo_path, revision).await
        {
            safetensors_headers.insert(shard, hdr);
        } else {
            metal::log_warn!(
                metal::log::LogDomain::Engine,
                "failed to fetch remote safetensors header for shard '{shard_repo_path}'; falling back to analytical weight estimate"
            );
        }
    }

    Ok(RemoteModelMetadata {
        spec: spec.clone(),
        config_json,
        index_json,
        files,
        safetensors_headers,
    })
}

/// Select the sorted list of remote `.safetensors` shard paths whose JSON headers
/// must be fetched via HTTP Range for exact local-vs-remote memory planning.
pub(crate) fn select_remote_header_shards(
    config_json: &str,
    index_json: Option<&str>,
    files: &[RemoteRepoFile],
) -> Vec<String> {
    let parsed_cfg = serde_json::from_str::<serde_json::Value>(config_json).ok();
    let top_type = parsed_cfg
        .as_ref()
        .and_then(|v| v.get("model_type"))
        .and_then(|v| v.as_str())
        .unwrap_or("");
    let text_type = parsed_cfg
        .as_ref()
        .and_then(|v| v.get("text_config"))
        .and_then(|v| v.get("model_type"))
        .and_then(|v| v.as_str())
        .unwrap_or("");
    let archs: Vec<&str> = parsed_cfg
        .as_ref()
        .and_then(|v| v.get("architectures"))
        .and_then(|v| v.as_array())
        .map(|arr| arr.iter().filter_map(|v| v.as_str()).collect())
        .unwrap_or_default();

    let needs_all_top_shards = matches!(top_type, "qwen4_moe" | "minicpm5_moe")
        || matches!(text_type, "qwen4_moe" | "qwen4_moe_text" | "minicpm5_moe")
        || archs
            .iter()
            .any(|a| a.contains("Qwen4Moe") || a.contains("MiniCPM5MoE"));
    let needs_expert_shards = matches!(top_type, "inkling2_loop" | "clover_moe" | "hy_v4_flash")
        || matches!(
            text_type,
            "inkling2_loop" | "inkling2_loop_text" | "clover_moe" | "hy_v4_flash"
        )
        || archs.iter().any(|a| {
            a.contains("Inkling2")
                || *a == "CloverMoeModelLM"
                || a.contains("Hy4")
                || a.contains("HunYuan")
        });

    if !needs_all_top_shards && !needs_expert_shards {
        return Vec::new();
    }

    let mut target_shards: HashSet<String> = HashSet::new();
    if let Some(idx_raw) = index_json {
        if let Ok(idx_val) = serde_json::from_str::<serde_json::Value>(idx_raw) {
            if let Some(weight_map) = idx_val.get("weight_map").and_then(|v| v.as_object()) {
                for (tensor_name, shard_val) in weight_map {
                    let Some(shard) = shard_val.as_str() else {
                        continue;
                    };
                    if needs_all_top_shards {
                        if !shard.contains('/') && shard.ends_with(".safetensors") {
                            target_shards.insert(shard.to_string());
                        }
                    } else if needs_expert_shards
                        && (tensor_name.contains(".experts.") || tensor_name.contains("switch_mlp"))
                    {
                        target_shards.insert(shard.to_string());
                    }
                }
            }
        }
    } else {
        // Single-shard checkpoint (`model.safetensors`).
        for f in files {
            if !f.path.contains('/') && f.path.ends_with(".safetensors") {
                target_shards.insert(f.path.clone());
            }
        }
    }
    let mut sorted_shards: Vec<String> = target_shards.into_iter().collect();
    sorted_shards.sort();
    sorted_shards
}

/// Synchronous wrapper around [`fetch_remote_repo_metadata_async`].
pub fn fetch_remote_repo_metadata_blocking(
    spec: &HfRepoSpec,
) -> Result<RemoteModelMetadata, HfDownloadError> {
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .map_err(|err| HfDownloadError::RuntimeInit(err.to_string()))?;
    runtime.block_on(fetch_remote_repo_metadata_async(spec))
}

/// Fetch only the total `.safetensors` byte size of a remote HF repository
/// (e.g., an external DFlash2 speculator) without downloading any weights.
pub fn fetch_remote_repo_weight_bytes_blocking(spec: &HfRepoSpec) -> Result<u64, HfDownloadError> {
    if let Some(cached_dir) = resolve_cached_hf_snapshot(spec) {
        let mut total = 0u64;
        if let Ok(entries) = std::fs::read_dir(&cached_dir) {
            for entry in entries.flatten() {
                let path = entry.path();
                if path
                    .extension()
                    .and_then(|ext| ext.to_str())
                    .is_some_and(|ext| ext.eq_ignore_ascii_case("safetensors"))
                {
                    if let Ok(meta) = entry.metadata() {
                        total = total.saturating_add(meta.len());
                    }
                }
            }
        }
        return Ok(total);
    }

    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .map_err(|err| HfDownloadError::RuntimeInit(err.to_string()))?;
    runtime.block_on(async {
        let label = spec.to_string();
        let client = HFClient::new().map_err(|err| HfDownloadError::ClientInit(err.to_string()))?;
        let repo = client.model(spec.owner(), spec.repo_name());
        let revision = spec.revision();
        let info = repo
            .info()
            .maybe_revision(revision.map(str::to_string))
            .send()
            .await
            .map_err(|err| HfDownloadError::DownloadFailed {
                spec: label.clone(),
                detail: format!("failed to query HF repository metadata: {err}"),
            })?;
        let paths: Vec<String> = info
            .siblings
            .unwrap_or_default()
            .into_iter()
            .filter_map(|s| {
                let rel = strip_repo_subdir(&s.rfilename, spec.subdir())?;
                rel.ends_with(".safetensors").then_some(s.rfilename)
            })
            .collect();
        let mut total = 0u64;
        for chunk in paths.chunks(64) {
            let entries = repo
                .get_paths_info()
                .paths(chunk.to_vec())
                .maybe_revision(revision.map(str::to_string))
                .send()
                .await
                .map_err(|err| HfDownloadError::DownloadFailed {
                    spec: label.clone(),
                    detail: format!("failed to fetch file sizes: {err}"),
                })?;
            for entry in entries {
                if let RepoTreeEntry::File { size, lfs, .. } = entry {
                    total =
                        total.saturating_add(lfs.map_or(size, |m| m.size.unwrap_or(0).max(size)));
                }
            }
        }
        Ok(total)
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cancelable_download_returns_canceled_when_flag_is_already_set() {
        let spec = parse_hf_repo_spec("owner/repo").unwrap();
        let cancel = AtomicBool::new(true);
        let result = download_hf_specs_cancelable(Some(&spec), None, &cancel);
        assert_eq!(
            result,
            Err(HfDownloadError::Canceled {
                spec: "owner/repo".to_string()
            })
        );
    }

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

        let reporter = HfProgressReporter::with_tty("owner/repo".to_string(), None, false);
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

    #[test]
    fn select_remote_header_shards_covers_all_active_shards_for_qwen4_minicpm5_and_experts_for_hy4()
    {
        let index_json = serde_json::json!({
            "weight_map": {
                "language_model.embed_tokens.weight": "model-00001-of-00003.safetensors",
                "language_model.layers.0.mlp.switch_mlp.gate_proj.weight": "model-00002-of-00003.safetensors",
                "language_model.layers.0.ple.ple_embedding.ngram_embedding.weight": "model-00003-of-00003.safetensors",
                "engrams/engram_01.safetensors": "engrams/engram_01.safetensors"
            }
        })
        .to_string();
        let files = vec![
            RemoteRepoFile {
                path: "model-00001-of-00003.safetensors".to_string(),
                size_bytes: 1024,
            },
            RemoteRepoFile {
                path: "model-00002-of-00003.safetensors".to_string(),
                size_bytes: 2048,
            },
            RemoteRepoFile {
                path: "model-00003-of-00003.safetensors".to_string(),
                size_bytes: 4096,
            },
        ];

        // Qwen4 via top-level `model_type` AND via `text_config.model_type`: ALL 3 active top-level shards.
        for cfg in [
            r#"{"model_type": "qwen4_moe"}"#,
            r#"{"model_type": "qwen4_vl", "text_config": {"model_type": "qwen4_moe_text"}}"#,
            r#"{"architectures": ["Qwen4MoeForConditionalGeneration"]}"#,
        ] {
            let shards = select_remote_header_shards(cfg, Some(&index_json), &files);
            assert_eq!(
                shards,
                vec![
                    "model-00001-of-00003.safetensors",
                    "model-00002-of-00003.safetensors",
                    "model-00003-of-00003.safetensors",
                ],
                "qwen4 cfg={cfg} must fetch headers for ALL active top-level shards"
            );
        }

        // MiniCPM5 via `model_type`, `text_config.model_type`, or `architectures`: ALL 3 active top-level shards.
        for cfg in [
            r#"{"model_type": "minicpm5_moe"}"#,
            r#"{"text_config": {"model_type": "minicpm5_moe"}}"#,
            r#"{"architectures": ["MiniCPM5MoEForCausalLM"]}"#,
        ] {
            let shards = select_remote_header_shards(cfg, Some(&index_json), &files);
            assert_eq!(
                shards,
                vec![
                    "model-00001-of-00003.safetensors",
                    "model-00002-of-00003.safetensors",
                    "model-00003-of-00003.safetensors",
                ],
                "minicpm5 cfg={cfg} must fetch headers for ALL active top-level shards"
            );
        }

        // Hy4-flash: fetches expert shard(s).
        let hy4_shards = select_remote_header_shards(
            r#"{"text_config": {"model_type": "hy_v4_flash"}}"#,
            Some(&index_json),
            &files,
        );
        assert_eq!(hy4_shards, vec!["model-00002-of-00003.safetensors"]);

        // Dense model (e.g. qwen3_5): fetches 0 headers.
        let dense_shards =
            select_remote_header_shards(r#"{"model_type": "qwen3_5"}"#, Some(&index_json), &files);
        assert!(dense_shards.is_empty());
    }

    #[test]
    fn progress_reporter_notifies_observer_and_ticks_from_disk_growth() {
        let dir = std::env::temp_dir().join(format!(
            "genie-hub-tick-test-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(&dir).unwrap();

        let observed: Arc<Mutex<Vec<(String, bool)>>> = Arc::new(Mutex::new(Vec::new()));
        let observed_cb = Arc::clone(&observed);
        let options = HfDownloadOptions {
            log_model: Some("qwen4".to_string()),
            on_progress: Some(Arc::new(move |line: &str, in_place: bool| {
                observed_cb
                    .lock()
                    .unwrap()
                    .push((line.to_string(), in_place));
            })),
        };
        let reporter = HfProgressReporter::with_tty_and_options(
            "gpustack/Swift-Qwen4-35B-A3B-MLX-4bit-dynamic".to_string(),
            Some(dir.clone()),
            false,
            &options,
        );

        reporter.on_progress(&ProgressEvent::Download(DownloadEvent::Start {
            total_files: 2,
            total_bytes: 10_000,
        }));

        // Simulate Xet writing bytes into blobs/*.incomplete without firing on_progress.
        std::fs::write(dir.join("blob.incomplete"), vec![0u8; 4096]).unwrap();
        {
            let mut guard = reporter.state.lock().unwrap();
            let past = Instant::now() - Duration::from_secs(3);
            guard.last_disk_probe_at = Some(past);
            guard.last_reported_at = Some(past);
        }
        reporter.tick();

        reporter.finish();

        let events = observed.lock().unwrap();
        assert_eq!(events.len(), 3);
        assert!(!events[0].1);
        assert!(events[0]
            .0
            .contains("downloading gpustack/Swift-Qwen4-35B-A3B-MLX-4bit-dynamic"));
        assert!(events[1].1);
        assert!(events[1].0.contains("4.0 KiB"));
        assert!(!events[2].1);
        assert!(events[2].0.contains("download complete"));

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn progress_reporter_ignores_nested_per_file_start_and_complete_events() {
        use hf_hub::progress::{FileProgress, FileStatus};

        let observed: Arc<Mutex<Vec<(String, bool)>>> = Arc::new(Mutex::new(Vec::new()));
        let observed_cb = Arc::clone(&observed);
        let options = HfDownloadOptions {
            log_model: Some("qwen4".to_string()),
            on_progress: Some(Arc::new(move |line: &str, in_place: bool| {
                observed_cb
                    .lock()
                    .unwrap()
                    .push((line.to_string(), in_place));
            })),
        };
        let full_total = 38 * 1024 * 1024 * 1024u64;
        let reporter = HfProgressReporter::with_tty_and_options(
            "gpustack/Swift-Qwen4-35B-A3B-MLX-5bit-dynamic".to_string(),
            None,
            false,
            &options,
        );

        // 1. Outer snapshot Start.
        reporter.on_progress(&ProgressEvent::Download(DownloadEvent::Start {
            total_files: 55,
            total_bytes: full_total,
        }));

        // 2. Nested per-file HTTP Start + Progress + double Complete (exact hf-hub 1.0 pattern).
        for (name, size) in [("config.json", 4096u64), ("tokenizer.json", 280_000u64)] {
            reporter.on_progress(&ProgressEvent::Download(DownloadEvent::Start {
                total_files: 1,
                total_bytes: size,
            }));
            reporter.on_progress(&ProgressEvent::Download(DownloadEvent::Progress {
                files: vec![FileProgress {
                    filename: name.to_string(),
                    bytes_completed: size,
                    total_bytes: size,
                    status: FileStatus::Complete,
                }],
            }));
            reporter.on_progress(&ProgressEvent::Download(DownloadEvent::Complete));
            reporter.on_progress(&ProgressEvent::Download(DownloadEvent::Complete));
        }

        // 3. Xet active-window AggregateProgress (smaller than full snapshot total).
        {
            let mut guard = reporter.state.lock().unwrap();
            guard.last_reported_at = Some(Instant::now() - Duration::from_secs(2));
        }
        reporter.on_progress(&ProgressEvent::Download(DownloadEvent::AggregateProgress {
            bytes_completed: 2 * 1024 * 1024 * 1024,
            total_bytes: 10 * 1024 * 1024 * 1024,
            bytes_per_sec: Some(100.0 * 1024.0 * 1024.0),
        }));

        // Verify snapshot totals and completed files were never clobbered.
        assert_eq!(reporter.matched_files(), Some(55));
        {
            let guard = reporter.state.lock().unwrap();
            let snap = guard.snapshot(55, Instant::now());
            assert_eq!(snap.total_files, 55);
            assert_eq!(snap.completed_files, 2);
            assert_eq!(snap.total_bytes, full_total);
            assert_eq!(snap.completed_bytes, 2 * 1024 * 1024 * 1024);
        }

        // 4. Final snapshot completion via `finish()`.
        reporter.finish();

        let events = observed.lock().unwrap();
        assert_eq!(
            events.len(),
            3,
            "expected exactly start + 1 progress + 1 final complete, got: {events:?}"
        );
        assert!(events[0].0.contains("(55 files, 38.00 GiB)"));
        assert!(events[1].1);
        assert!(events[1].0.contains("(2/55 files)"));
        assert!(events[1].0.contains("2.00 GiB/38.00 GiB"));
        assert!(events[2].0.contains("download complete"));
        assert!(events[2].0.contains("38.00 GiB"));
    }

    #[test]
    fn cancelable_download_with_options_notifies_observer_when_canceled() {
        let spec = parse_hf_repo_spec("owner/repo").unwrap();
        let cancel = AtomicBool::new(true);
        let observed: Arc<Mutex<Vec<(String, bool)>>> = Arc::new(Mutex::new(Vec::new()));
        let observed_cb = Arc::clone(&observed);
        let options = HfDownloadOptions {
            log_model: Some("qwen4".to_string()),
            on_progress: Some(Arc::new(move |line: &str, in_place: bool| {
                observed_cb
                    .lock()
                    .unwrap()
                    .push((line.to_string(), in_place));
            })),
        };

        let result =
            download_hf_specs_cancelable_with_options(Some(&spec), None, &cancel, &options);
        assert_eq!(
            result,
            Err(HfDownloadError::Canceled {
                spec: "owner/repo".to_string()
            })
        );
        let events = observed.lock().unwrap();
        assert_eq!(events.len(), 1);
        assert_eq!(events[0].0, "download canceled for owner/repo");
        assert!(!events[0].1);
    }

    #[test]
    fn gguf_only_hf_repo_returns_actionable_download_and_cli_error() {
        let spec = parse_hf_repo_spec("unsloth/DeepSeek-V4.1-GGUF").unwrap();

        // Standard safetensors repo with config.json is NOT rejected.
        assert!(detect_gguf_only_hf_repo_error(
            &spec,
            &["config.json", "model.safetensors", "README.md"]
        )
        .is_none());

        // GGUF-only repo without config.json produces actionable instructions.
        let err = detect_gguf_only_hf_repo_error(
            &spec,
            &[
                "README.md",
                "IQ1_M/DeepSeek-V4.1-IQ1_M-00001-of-00002.gguf",
                "IQ1_M/DeepSeek-V4.1-IQ1_M-00002-of-00002.gguf",
                "Engram-IQ4_NL.gguf",
            ],
        )
        .expect("GGUF-only repo must return actionable error");
        let msg = err.to_string();
        assert!(msg.contains("GGUF-only"), "msg:\n{msg}");
        assert!(msg.contains("no config.json"), "msg:\n{msg}");
        assert!(
            msg.contains("hf download unsloth/DeepSeek-V4.1-GGUF"),
            "msg:\n{msg}"
        );
        assert!(msg.contains("--model "), "msg:\n{msg}");
        assert!(msg.contains("--ple "), "msg:\n{msg}");
        assert!(msg.contains("Engram-IQ4_NL.gguf"), "msg:\n{msg}");
        assert!(msg.contains("--gguf-shard"), "msg:\n{msg}");

        // Local snapshot directory check also rejects GGUF-only layout without config.json.
        let dir =
            std::env::temp_dir().join(format!("genie-hub-gguf-only-dir-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(dir.join("IQ1_M")).unwrap();
        std::fs::write(dir.join("IQ1_M/model-00001-of-00001.gguf"), b"GGUF").unwrap();
        std::fs::write(dir.join("Engram-IQ4_NL.gguf"), b"GGUF").unwrap();
        let dir_err = check_gguf_only_hf_dir(&spec, &dir)
            .expect_err("local GGUF-only HF snapshot dir must fail with actionable error");
        assert!(matches!(dir_err, HfDownloadError::GgufOnlyRepo { .. }));
        let _ = std::fs::remove_dir_all(&dir);

        // Words containing "ple" as a substring (e.g. Multiple/Complete/Sample) must stay
        // classified as backbone shards rather than PLE shards.
        let sub_err = detect_gguf_only_hf_repo_error(
            &spec,
            &["Multiple-Q4_K_M.gguf", "Complete-Sample.gguf"],
        )
        .expect("GGUF repo with 'Multiple' filename must still be rejected");
        match sub_err {
            HfDownloadError::GgufOnlyRepo {
                gguf_files,
                ple_files,
                ..
            } => {
                assert_eq!(
                    gguf_files,
                    vec!["Complete-Sample.gguf", "Multiple-Q4_K_M.gguf"]
                );
                assert!(
                    ple_files.is_empty(),
                    "non-PLE names must not enter ple_files"
                );
            }
            other => panic!("unexpected error variant: {other:?}"),
        }

        // PLE-only repo must not suggest the PLE shard as the `--model` backbone.
        let ple_only = detect_gguf_only_hf_repo_error(&spec, &["Engram-PLE-IQ4_NL.gguf"])
            .expect("PLE-only repo must return GgufOnlyRepo");
        match &ple_only {
            HfDownloadError::GgufOnlyRepo {
                gguf_files,
                ple_files,
                ..
            } => {
                assert!(gguf_files.is_empty());
                assert_eq!(ple_files, &["Engram-PLE-IQ4_NL.gguf"]);
            }
            other => panic!("unexpected error variant: {other:?}"),
        }
        let ple_msg = ple_only.to_string();
        assert!(
            ple_msg.contains("<shard-00001-of-NNNNN.gguf>"),
            "msg:\n{ple_msg}"
        );
        assert!(
            ple_msg.contains("--ple ./Engram-PLE-IQ4_NL.gguf"),
            "msg:\n{ple_msg}"
        );
    }
}
