//! Hugging Face Hub model and speculator download via `hf-hub` (with built-in Xet transfer).
//!
//! Downloads files into the standard Hugging Face Hub cache (`$HF_HUB_CACHE`,
//! `$HF_HOME/hub`, or `~/.cache/huggingface/hub`) using the exact snapshot/blob
//! layout shared by `hf`, `mlx-lm`, `mlx-vlm`, and `transformers`.

use std::collections::{HashMap, HashSet};
use std::fmt;
use std::io::{IsTerminal, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use hf_hub::progress::{DownloadEvent, FileStatus, ProgressEvent, ProgressHandler};
use hf_hub::repository::{RepoSibling, RepoTreeEntry};
use hf_hub::HFClient;

/// Standard Hugging Face environment variable for offline cache-only resolution.
pub const HF_HUB_OFFLINE_ENV: &str = "HF_HUB_OFFLINE";

/// Environment variable overriding the Hugging Face Hub cache directory directly.
pub const HF_HUB_CACHE_ENV: &str = "HF_HUB_CACHE";

/// Environment variable overriding the root Hugging Face home directory (`$HF_HOME/hub`).
pub const HF_HOME_ENV: &str = "HF_HOME";

/// Environment variable overriding the zero-progress download stall timeout in seconds.
pub const HF_STALL_TIMEOUT_ENV: &str = "GENIE_HF_STALL_TIMEOUT_SECS";

/// Minimum interval between in-place TTY progress bar refreshes.
const TTY_PROGRESS_INTERVAL: Duration = Duration::from_millis(120);

/// Minimum interval between non-TTY stderr progress log lines when bytes advance.
const NON_TTY_PROGRESS_INTERVAL: Duration = Duration::from_secs(1);

/// Interval at which an in-flight download re-checks its cancel flag and stall watchdog.
const CANCEL_POLL_INTERVAL: Duration = Duration::from_millis(100);

/// Longest wait for a canceled or stalled download's runtime to join its worker and blocking threads.
const RUNTIME_SHUTDOWN_TIMEOUT: Duration = Duration::from_secs(5);

/// Default zero-progress timeout before treating an active shard download as stalled.
const DEFAULT_STALL_TIMEOUT: Duration = Duration::from_secs(60);

/// Bounded delay before retrying a stalled or transiently failed file transfer.
const DEFAULT_RETRY_DELAY: Duration = Duration::from_secs(2);

/// TCP/TLS connect timeout for resumable HTTP Range fallback requests.
const HTTP_CONNECT_TIMEOUT: Duration = Duration::from_secs(30);

/// Maximum wait when acquiring a per-blob HF cache lock file (matches `hf-hub`).
const CACHE_LOCK_TIMEOUT: Duration = Duration::from_secs(10);

/// Maximum Xet download attempts (initial + fresh-session retries) per file before
/// falling back to resumable HTTP Range transfer.
const DEFAULT_MAX_XET_ATTEMPTS: usize = 2;

/// Maximum resumable HTTP Range attempts per file during fallback or stall recovery.
const DEFAULT_MAX_HTTP_ATTEMPTS: usize = 3;

/// Maximum relative redirects followed during a fallback `HEAD` metadata probe.
const MAX_RELATIVE_REDIRECTS: usize = 10;

/// Environment variable overriding the Hugging Face authentication token.
const HF_TOKEN_ENV: &str = "HF_TOKEN";

/// Environment variable pointing to a file containing the Hugging Face auth token.
const HF_TOKEN_PATH_ENV: &str = "HF_TOKEN_PATH";

/// Environment variable disabling implicit Hugging Face token resolution.
const HF_HUB_DISABLE_IMPLICIT_TOKEN_ENV: &str = "HF_HUB_DISABLE_IMPLICIT_TOKEN";

/// XDG cache root used by `hf-hub` when `HF_HOME` is unset.
const XDG_CACHE_HOME_ENV: &str = "XDG_CACHE_HOME";

/// Hugging Face response header carrying the linked LFS/Xet object ETag.
const LINKED_ETAG_HEADER: &str = "x-linked-etag";

/// Hugging Face response header carrying the linked LFS/Xet payload byte length.
const LINKED_SIZE_HEADER: &str = "x-linked-size";

/// Heartbeat interval on non-TTY stderr while waiting for the next Xet chunk.
const NON_TTY_STALL_HEARTBEAT_INTERVAL: Duration = Duration::from_secs(2);

/// Minimum interval between lightweight `blobs/` disk-size probes for Xet fallback.
const DISK_PROBE_INTERVAL: Duration = Duration::from_secs(1);

/// Character width of the graphical bar rendered on interactive TTY stderr.
const TTY_BAR_WIDTH: usize = 24;

/// Default Hugging Face Git revision when `@<revision>` is omitted.
const DEFAULT_REVISION: &str = "main";

/// Maximum file paths sent per `POST .../paths-info/{rev}` metadata batch.
const PATHS_INFO_BATCH_SIZE: usize = 64;

/// Xet maximum xorb size (`64 MiB`, matching `xet_core_structures::MAX_XORB_BYTES`).
///
/// Files smaller than one xorb are RTT-bound and run in parallel waves; files
/// at or above one xorb saturate bandwidth via Xet's internal multi-stream
/// reconstructor and are scheduled with tight concurrency so each shard commits
/// durably to `blobs/<etag>` + `snapshots/<rev>/` as quickly as possible.
const XET_XORB_BYTES: u64 = 64 * 1024 * 1024;

/// Maximum concurrent per-file downloads for RTT-bound small files (`< XET_XORB_BYTES`).
/// Matches `hf-hub`'s default `snapshot_download` worker limit.
const MAX_SMALL_FILE_WORKERS: usize = 8;

/// Maximum concurrent per-file downloads for Xet-backed large shards (`>= XET_XORB_BYTES`).
/// Xet internally prefetches 1 GiB ahead across up to 64 parallel CAS streams per file,
/// so running 1 large Xet shard at a time saturates bandwidth while committing every
/// shard at maximum cadence and bounding uncommitted `.incomplete` data to 1 shard.
const MAX_LARGE_XET_WORKERS: usize = 1;

/// Maximum concurrent per-file downloads for non-Xet HTTP large shards (`>= XET_XORB_BYTES`).
/// Plain HTTP transfers use one stream per file; 2-way pipelining overlaps per-file
/// HEAD/tail latency while capping uncommitted `.incomplete` data to at most 2 shards.
const MAX_LARGE_HTTP_WORKERS: usize = 2;

/// Monotonic counter for unique temp filenames when atomically updating `refs/<rev>`.
static NEXT_REF_TEMP_ID: AtomicU64 = AtomicU64::new(0);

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
        mmproj_files: Vec<String>,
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
                mmproj_files,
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
                let mmproj_flag = match mmproj_files.first() {
                    Some(mmproj) => format!(" [--mmproj ./{mmproj}]"),
                    None => String::new(),
                };
                let mmproj_include = if mmproj_files.is_empty() {
                    String::new()
                } else {
                    " [--include \"mmproj-*.gguf\"]".to_string()
                };
                let aux_desc = if mmproj_files.is_empty() {
                    "PLE/Engram shard"
                } else {
                    "PLE/Engram and vision mmproj files"
                };
                let preview_source = if !gguf_files.is_empty() {
                    gguf_files
                } else if !ple_files.is_empty() {
                    ple_files
                } else {
                    mmproj_files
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
                     Download the desired GGUF backbone shards and optional {aux_desc} locally, e.g.:\n\
                       hf download {repo_id} --include \"<quant-dir>/*.gguf\"{ple_include}{mmproj_include} --local-dir ./model\n\
                     Then run Genie with:\n\
                       --model ./model/{sample_backbone}{ple_flag}{mmproj_flag} (or `--gguf-shard <engram.gguf>`)"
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
#[cfg(test)]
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

fn sum_incomplete_blobs_bytes(blobs_dir: &std::path::Path) -> u64 {
    let Ok(entries) = std::fs::read_dir(blobs_dir) else {
        return 0;
    };
    let mut total = 0u64;
    for entry in entries.flatten() {
        let path = entry.path();
        let is_incomplete = path
            .file_name()
            .and_then(|name| name.to_str())
            .is_some_and(|name| name.ends_with(".incomplete"));
        if !is_incomplete {
            continue;
        }
        if let Ok(meta) = entry.metadata() {
            if meta.is_file() {
                total = total.saturating_add(meta.len());
            }
        }
    }
    total
}

fn probe_file_incomplete_bytes(
    blobs_dir: &Path,
    expected_etag: Option<&str>,
    allow_dir_fallback: bool,
) -> u64 {
    if let Some(etag) = expected_etag {
        let path = blobs_dir.join(format!("{etag}.incomplete"));
        if let Ok(meta) = std::fs::metadata(&path) {
            if meta.is_file() {
                return meta.len();
            }
        }
    }
    if allow_dir_fallback {
        return sum_incomplete_blobs_bytes(blobs_dir);
    }
    0
}

fn is_commit_hash(revision: &str) -> bool {
    revision.len() == 40 && revision.chars().all(|c| c.is_ascii_hexdigit())
}

fn repo_folder_name(spec: &HfRepoSpec) -> String {
    format!("models--{}--{}", spec.owner(), spec.repo_name())
}

fn repo_cache_dir(cache_dir: &Path, spec: &HfRepoSpec) -> PathBuf {
    cache_dir.join(repo_folder_name(spec))
}

fn repo_blobs_dir_in(cache_dir: &Path, spec: &HfRepoSpec) -> PathBuf {
    repo_cache_dir(cache_dir, spec).join("blobs")
}

fn repo_snapshot_dir(cache_dir: &Path, spec: &HfRepoSpec, commit_hash: &str) -> PathBuf {
    repo_cache_dir(cache_dir, spec)
        .join("snapshots")
        .join(commit_hash)
}

fn repo_ref_path(cache_dir: &Path, spec: &HfRepoSpec, revision: &str) -> PathBuf {
    repo_cache_dir(cache_dir, spec).join("refs").join(revision)
}

fn write_repo_ref(
    cache_dir: &Path,
    spec: &HfRepoSpec,
    revision: &str,
    commit_hash: &str,
) -> std::io::Result<()> {
    let ref_path = repo_ref_path(cache_dir, spec, revision);
    let Some(parent) = ref_path.parent() else {
        return std::fs::write(&ref_path, commit_hash);
    };
    std::fs::create_dir_all(parent)?;
    let seq = NEXT_REF_TEMP_ID.fetch_add(1, Ordering::Relaxed);
    let temp_name = format!(
        ".{}.tmp.{}.{seq}",
        ref_path
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("ref"),
        std::process::id()
    );
    let temp_path = parent.join(temp_name);
    std::fs::write(&temp_path, commit_hash)?;
    if let Err(err) = std::fs::rename(&temp_path, &ref_path) {
        let _ = std::fs::remove_file(&temp_path);
        return Err(err);
    }
    Ok(())
}

fn resolve_offline_snapshot_dir(
    cache_dir: &Path,
    spec: &HfRepoSpec,
) -> Result<PathBuf, HfDownloadError> {
    let label = spec.to_string();
    let rev = spec.revision().unwrap_or(DEFAULT_REVISION);
    let commit_hash = if is_commit_hash(rev) {
        rev.to_string()
    } else {
        let ref_file = repo_ref_path(cache_dir, spec, rev);
        let raw =
            std::fs::read_to_string(&ref_file).map_err(|_| HfDownloadError::DownloadFailed {
                spec: label.clone(),
                detail: format!(
                    "offline cache entry not found for '{label}' (missing ref '{}')",
                    ref_file.display()
                ),
            })?;
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            return Err(HfDownloadError::DownloadFailed {
                spec: label,
                detail: format!("offline cache ref '{}' is empty", ref_file.display()),
            });
        }
        trimmed.to_string()
    };

    let snapshot_root = repo_snapshot_dir(cache_dir, spec, &commit_hash);
    if !snapshot_root.is_dir() {
        return Err(HfDownloadError::DownloadFailed {
            spec: label,
            detail: format!(
                "offline snapshot directory '{}' does not exist",
                snapshot_root.display()
            ),
        });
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
    Ok(resolved_dir)
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct PlannedRepoFile {
    path: String,
    size_bytes: u64,
    is_xet: bool,
    expected_etag: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct SnapshotDownloadPlan {
    total_files: usize,
    total_bytes: u64,
    cached_files: Vec<PlannedRepoFile>,
    cached_bytes: u64,
    pending_small: Vec<PlannedRepoFile>,
    pending_large_xet: Vec<PlannedRepoFile>,
    pending_large_http: Vec<PlannedRepoFile>,
    pending_bytes: u64,
}

impl SnapshotDownloadPlan {
    fn pending_is_empty(&self) -> bool {
        self.pending_small.is_empty()
            && self.pending_large_xet.is_empty()
            && self.pending_large_http.is_empty()
    }
}

fn filter_repo_siblings(siblings: &[RepoSibling], subdir: Option<&str>) -> Vec<(String, u64)> {
    let mut seen: HashSet<&str> = HashSet::new();
    let mut matched: Vec<(String, u64)> = Vec::new();
    for sibling in siblings {
        if strip_repo_subdir(&sibling.rfilename, subdir).is_none() {
            continue;
        }
        if !seen.insert(sibling.rfilename.as_str()) {
            continue;
        }
        let fallback_size = sibling
            .lfs
            .as_ref()
            .and_then(|lfs| lfs.size)
            .unwrap_or(0)
            .max(sibling.size.unwrap_or(0));
        matched.push((sibling.rfilename.clone(), fallback_size));
    }
    matched
}

fn plan_snapshot_download(snapshot_root: &Path, files: &[PlannedRepoFile]) -> SnapshotDownloadPlan {
    let mut cached_files = Vec::new();
    let mut cached_bytes = 0u64;
    let mut pending_small = Vec::new();
    let mut pending_large_xet = Vec::new();
    let mut pending_large_http = Vec::new();
    let mut pending_bytes = 0u64;

    for file in files {
        let pointer = snapshot_root.join(&file.path);
        if pointer.exists() {
            let disk_len = std::fs::metadata(&pointer).map(|m| m.len()).unwrap_or(0);
            let effective_size = file.size_bytes.max(disk_len);
            cached_bytes = cached_bytes.saturating_add(effective_size);
            cached_files.push(PlannedRepoFile {
                path: file.path.clone(),
                size_bytes: effective_size,
                is_xet: file.is_xet,
                expected_etag: file.expected_etag.clone(),
            });
        } else {
            pending_bytes = pending_bytes.saturating_add(file.size_bytes);
            if file.size_bytes < XET_XORB_BYTES {
                pending_small.push(file.clone());
            } else if file.is_xet {
                pending_large_xet.push(file.clone());
            } else {
                pending_large_http.push(file.clone());
            }
        }
    }

    let sort_by_size_then_path = |a: &PlannedRepoFile, b: &PlannedRepoFile| {
        a.size_bytes
            .cmp(&b.size_bytes)
            .then_with(|| a.path.cmp(&b.path))
    };
    pending_small.sort_by(sort_by_size_then_path);
    pending_large_xet.sort_by(sort_by_size_then_path);
    pending_large_http.sort_by(sort_by_size_then_path);

    SnapshotDownloadPlan {
        total_files: files.len(),
        total_bytes: cached_bytes.saturating_add(pending_bytes),
        cached_files,
        cached_bytes,
        pending_small,
        pending_large_xet,
        pending_large_http,
        pending_bytes,
    }
}

struct ProgressState {
    started_at: Instant,
    last_reported_at: Option<Instant>,
    last_disk_probe_at: Option<Instant>,
    start_total_bytes: u64,
    aggregate_total_bytes: u64,
    aggregate_completed_bytes: u64,
    resumed_bytes: u64,
    pending_bytes: u64,
    used_snapshot_plan: bool,
    had_network_transfer: bool,
    initial_blobs_bytes: u64,
    disk_delta_bytes: u64,
    saw_aggregate: bool,
    file_bytes: HashMap<String, u64>,
    file_expected_bytes: HashMap<String, u64>,
    file_transferred: HashSet<String>,
    active_file_rates: HashMap<String, f64>,
    completed_files: HashSet<String>,
    last_logged_completed: u64,
    last_logged_files: usize,
    last_rate_bps: Option<f64>,
    tty_line_active: bool,
}

impl ProgressState {
    fn snapshot(&self, total_files: usize, now: Instant) -> ProgressSnapshot {
        let file_sum: u64 = self.file_bytes.values().copied().sum();
        let expected_sum: u64 = self.file_expected_bytes.values().copied().sum();
        let total_bytes = self
            .start_total_bytes
            .max(self.aggregate_total_bytes)
            .max(expected_sum)
            .max(file_sum);
        let disk_completed = self.resumed_bytes.saturating_add(self.disk_delta_bytes);
        let raw_completed = self
            .aggregate_completed_bytes
            .max(file_sum)
            .max(disk_completed);
        let completed_bytes = if total_bytes > 0 {
            raw_completed.min(total_bytes)
        } else {
            raw_completed
        };
        let elapsed_secs = now.duration_since(self.started_at).as_secs_f64();
        let session_bytes = completed_bytes.saturating_sub(self.resumed_bytes);
        let active_rate_sum: f64 = self.active_file_rates.values().copied().sum();
        let rate_bps = if active_rate_sum > 0.0 {
            Some(active_rate_sum)
        } else {
            self.last_rate_bps.filter(|r| *r > 0.0).or_else(|| {
                (elapsed_secs > 0.25 && session_bytes > 0)
                    .then(|| session_bytes as f64 / elapsed_secs)
            })
        };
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
                resumed_bytes: 0,
                pending_bytes: 0,
                used_snapshot_plan: false,
                had_network_transfer: false,
                initial_blobs_bytes: 0,
                disk_delta_bytes: 0,
                saw_aggregate: false,
                file_bytes: HashMap::new(),
                file_expected_bytes: HashMap::new(),
                file_transferred: HashSet::new(),
                active_file_rates: HashMap::new(),
                completed_files: HashSet::new(),
                last_logged_completed: 0,
                last_logged_files: 0,
                last_rate_bps: None,
                tty_line_active: false,
            }),
        }
    }

    /// Pre-populate snapshot totals and already-cached files so resumed pulls
    /// display accurate cumulative file counts, byte progress, and session-only
    /// transfer speed / ETA from the very first progress line.
    fn begin_snapshot(&self, plan: &SnapshotDownloadPlan) {
        self.start_seen.store(true, Ordering::Release);
        self.total_files.store(plan.total_files, Ordering::Release);
        let now = Instant::now();
        let initial_blobs = self
            .blobs_dir
            .as_deref()
            .map(sum_blobs_dir_bytes)
            .unwrap_or(0);
        let has_pending = !plan.pending_is_empty();
        let initial_tty = if let Ok(mut guard) = self.state.lock() {
            guard.started_at = now;
            guard.start_total_bytes = plan.total_bytes;
            guard.aggregate_total_bytes = 0;
            guard.aggregate_completed_bytes = 0;
            guard.resumed_bytes = plan.cached_bytes;
            guard.pending_bytes = plan.pending_bytes;
            guard.used_snapshot_plan = true;
            guard.had_network_transfer = false;
            guard.initial_blobs_bytes = initial_blobs;
            guard.disk_delta_bytes = 0;
            guard.last_disk_probe_at = Some(now);
            guard.saw_aggregate = false;
            guard.file_bytes.clear();
            guard.file_expected_bytes.clear();
            guard.file_transferred.clear();
            guard.active_file_rates.clear();
            guard.completed_files.clear();
            for cached in &plan.cached_files {
                guard
                    .file_bytes
                    .insert(cached.path.clone(), cached.size_bytes);
                guard
                    .file_expected_bytes
                    .insert(cached.path.clone(), cached.size_bytes);
                guard.completed_files.insert(cached.path.clone());
            }
            for pending in plan
                .pending_small
                .iter()
                .chain(plan.pending_large_xet.iter())
                .chain(plan.pending_large_http.iter())
            {
                guard
                    .file_expected_bytes
                    .insert(pending.path.clone(), pending.size_bytes);
            }
            guard.last_logged_completed = plan.cached_bytes;
            guard.last_logged_files = plan.cached_files.len();
            guard.last_rate_bps = None;
            guard.last_reported_at = Some(now);
            if self.is_tty && has_pending && plan.total_bytes > 0 {
                guard.tty_line_active = true;
                Some(guard.snapshot(plan.total_files, now))
            } else {
                None
            }
        } else {
            None
        };

        if !has_pending {
            if plan.total_files > 0 {
                let cached_msg = format!(
                    "using cached Hugging Face snapshot for {} ({} file{})",
                    self.label,
                    plan.total_files,
                    if plan.total_files == 1 { "" } else { "s" },
                );
                self.emit_log(metal::log::LogLevel::Debug, &cached_msg);
                self.notify_observer(&cached_msg, false);
            }
            return;
        }

        let start_msg = if !plan.cached_files.is_empty() {
            format!(
                "resuming {} ({}/{} files cached, {}/{}, {} remaining)",
                self.label,
                plan.cached_files.len(),
                plan.total_files,
                format_bytes(plan.cached_bytes),
                format_bytes(plan.total_bytes),
                format_bytes(plan.pending_bytes),
            )
        } else {
            format!(
                "downloading {} ({} file{}, {})",
                self.label,
                plan.total_files,
                if plan.total_files == 1 { "" } else { "s" },
                format_bytes(plan.total_bytes),
            )
        };

        if let Some(snap) = initial_tty {
            self.render_tty(snap, false);
            self.notify_observer(&start_msg, false);
        } else {
            self.emit_log(metal::log::LogLevel::Info, &start_msg);
            self.notify_observer(&start_msg, false);
        }
    }

    fn record_file_started(&self, filename: &str, total_bytes: u64) {
        if total_bytes == 0 {
            return;
        }
        if let Ok(mut guard) = self.state.lock() {
            let entry = guard
                .file_expected_bytes
                .entry(filename.to_string())
                .or_insert(0);
            if total_bytes > *entry {
                *entry = total_bytes;
            }
        }
    }

    fn record_file_aggregate(
        &self,
        filename: &str,
        bytes_completed: u64,
        total_bytes: u64,
        bytes_per_sec: Option<f64>,
    ) {
        let now = Instant::now();
        let emit = match self.state.lock() {
            Ok(mut guard) => {
                guard.saw_aggregate = true;
                if bytes_completed > 0 {
                    guard.had_network_transfer = true;
                    guard.file_transferred.insert(filename.to_string());
                }
                if total_bytes > 0 {
                    let expected = guard
                        .file_expected_bytes
                        .entry(filename.to_string())
                        .or_insert(0);
                    if total_bytes > *expected {
                        *expected = total_bytes;
                    }
                }
                let entry = guard.file_bytes.entry(filename.to_string()).or_insert(0);
                if bytes_completed > *entry {
                    *entry = bytes_completed;
                }
                if let Some(rate) = bytes_per_sec.filter(|r| *r > 0.0) {
                    guard.active_file_rates.insert(filename.to_string(), rate);
                }
                self.maybe_emit_locked(&mut guard, now, false)
            }
            Err(_) => None,
        };
        if let Some(snap) = emit {
            self.emit_progress_snapshot(snap);
        }
    }

    fn record_file_progress(
        &self,
        filename: &str,
        bytes_completed: u64,
        total_bytes: u64,
        complete: bool,
    ) {
        let now = Instant::now();
        let emit = match self.state.lock() {
            Ok(mut guard) => {
                if bytes_completed > 0 {
                    guard.had_network_transfer = true;
                    guard.file_transferred.insert(filename.to_string());
                }
                if total_bytes > 0 {
                    let expected = guard
                        .file_expected_bytes
                        .entry(filename.to_string())
                        .or_insert(0);
                    if total_bytes > *expected {
                        *expected = total_bytes;
                    }
                }
                let entry = guard.file_bytes.entry(filename.to_string()).or_insert(0);
                if bytes_completed > *entry {
                    *entry = bytes_completed;
                }
                if complete {
                    guard.active_file_rates.remove(filename);
                }
                self.maybe_emit_locked(&mut guard, now, false)
            }
            Err(_) => None,
        };
        if let Some(snap) = emit {
            self.emit_progress_snapshot(snap);
        }
    }

    /// Record durable per-file completion once `download_file()` has renamed
    /// the `.incomplete` blob and created the `snapshots/<rev>/<path>` symlink.
    fn mark_file_complete(&self, filename: &str, size_bytes: u64) {
        let now = Instant::now();
        let total_files = self.total_files.load(Ordering::Acquire);
        let emit = match self.state.lock() {
            Ok(mut guard) => {
                let expected = guard
                    .file_expected_bytes
                    .entry(filename.to_string())
                    .or_insert(size_bytes);
                if size_bytes > *expected {
                    *expected = size_bytes;
                }
                let final_bytes = *expected;
                let prev_bytes = guard.file_bytes.get(filename).copied().unwrap_or(0);
                if !guard.file_transferred.contains(filename) {
                    // Existing blob in `blobs/<etag>` was linked with zero network transfer;
                    // count it as resumed so fallback transfer rate reflects network bytes only.
                    guard.resumed_bytes = guard
                        .resumed_bytes
                        .saturating_add(final_bytes.saturating_sub(prev_bytes));
                }
                guard.file_bytes.insert(filename.to_string(), final_bytes);
                guard.completed_files.insert(filename.to_string());
                guard.active_file_rates.remove(filename);
                // Force an immediate log/bar update when a large shard commits so
                // durable shard checkpoints are immediately visible (except on the
                // final file, where `finish()` immediately prints the completion line).
                let is_last_file = total_files > 0 && guard.completed_files.len() >= total_files;
                let force_emit = size_bytes >= XET_XORB_BYTES && !is_last_file;
                self.maybe_emit_locked(&mut guard, now, force_emit)
            }
            Err(_) => None,
        };
        if let Some(snap) = emit {
            self.emit_progress_snapshot(snap);
        }
    }

    /// Reset an in-flight file's progress accounting when a stalled attempt is
    /// restarted from byte 0 so live progress and non-TTY logging resume from
    /// the fresh transfer instead of appearing frozen at the stalled watermark.
    fn reset_file_progress(&self, filename: &str) {
        let now = Instant::now();
        let total_files = self.total_files.load(Ordering::Acquire);
        let current_blobs = self
            .blobs_dir
            .as_deref()
            .map(sum_blobs_dir_bytes)
            .unwrap_or(0);
        if let Ok(mut guard) = self.state.lock() {
            guard.file_bytes.insert(filename.to_string(), 0);
            guard.active_file_rates.remove(filename);
            guard.last_rate_bps = None;
            guard.initial_blobs_bytes = current_blobs;
            guard.disk_delta_bytes = 0;
            guard.last_disk_probe_at = Some(now);
            let snap = guard.snapshot(total_files, now);
            guard.last_logged_completed = snap.completed_bytes;
        }
    }

    /// Emit a standalone status or warning line without colliding with an
    /// active in-place TTY progress bar.
    fn emit_status(&self, level: metal::log::LogLevel, message: &str) {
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
        self.emit_log(level, message);
        self.notify_observer(message, false);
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
        if current < guard.initial_blobs_bytes {
            // A stale `.incomplete` blob from an interrupted pull was truncated
            // when the restarted shard reopened it; lower the baseline so new
            // bytes written into that file are still reflected accurately.
            guard.initial_blobs_bytes = current;
        }
        let delta = current.saturating_sub(guard.initial_blobs_bytes);
        if delta > guard.disk_delta_bytes {
            guard.disk_delta_bytes = delta;
        }
    }

    #[cfg(test)]
    fn matched_files(&self) -> Option<usize> {
        self.start_seen
            .load(Ordering::Acquire)
            .then(|| self.total_files.load(Ordering::Acquire))
    }

    /// Emit the final completion line once all files in the snapshot finish.
    fn finish(&self) {
        let now = Instant::now();
        let total_files = self.total_files.load(Ordering::Acquire);
        let final_snap = self.state.lock().ok().and_then(|mut guard| {
            let had_transfer = if guard.used_snapshot_plan {
                guard.pending_bytes > 0 || guard.had_network_transfer
            } else {
                guard.start_total_bytes > 0 || guard.aggregate_total_bytes > 0
            };
            if !had_transfer {
                return None;
            }
            guard.active_file_rates.clear();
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
        let done_unlogged = done && progressed;
        let should_log = force
            || done_unlogged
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

/// Sets a shared [`AtomicBool`] when dropped so an isolated background worker
/// thread stops immediately if the awaiting async task is canceled or dropped.
struct AbortFlagOnDrop(Arc<AtomicBool>);

impl Drop for AbortFlagOnDrop {
    fn drop(&mut self) {
        self.0.store(true, Ordering::SeqCst);
    }
}

/// Bounded stall-detection, retry, and fallback policy for per-file HF transfers.
#[derive(Debug, Clone, Copy)]
struct FileDownloadPolicy {
    stall_timeout: Duration,
    poll_interval: Duration,
    disk_probe_interval: Duration,
    max_xet_attempts: usize,
    max_http_attempts: usize,
    retry_delay: Duration,
    attempt_shutdown_timeout: Duration,
    hf_client_retry_max_attempts: Option<usize>,
}

impl FileDownloadPolicy {
    fn from_env() -> Self {
        Self::from_env_with(&|key| std::env::var(key).ok())
    }

    fn from_env_with(env: &impl Fn(&str) -> Option<String>) -> Self {
        let stall_timeout = env(HF_STALL_TIMEOUT_ENV)
            .and_then(|raw| raw.trim().parse::<u64>().ok())
            .filter(|secs| *secs > 0)
            .map(Duration::from_secs)
            .unwrap_or(DEFAULT_STALL_TIMEOUT);
        Self {
            stall_timeout,
            poll_interval: CANCEL_POLL_INTERVAL,
            disk_probe_interval: DISK_PROBE_INTERVAL,
            max_xet_attempts: DEFAULT_MAX_XET_ATTEMPTS,
            max_http_attempts: DEFAULT_MAX_HTTP_ATTEMPTS,
            retry_delay: DEFAULT_RETRY_DELAY,
            attempt_shutdown_timeout: RUNTIME_SHUTDOWN_TIMEOUT,
            hf_client_retry_max_attempts: None,
        }
    }
}

/// Tracks forward byte progress for one single-file download attempt so the
/// stall watchdog only resets when bytes actually advance (either via the
/// `hf-hub` progress bridge or via `.incomplete` file growth on disk).
struct AttemptProgressTracker {
    started_at: Instant,
    reported_bytes: AtomicU64,
    disk_bytes: AtomicU64,
    last_activity_ms: AtomicU64,
}

impl AttemptProgressTracker {
    fn new(initial_disk_bytes: u64) -> Self {
        Self {
            started_at: Instant::now(),
            reported_bytes: AtomicU64::new(0),
            disk_bytes: AtomicU64::new(initial_disk_bytes),
            last_activity_ms: AtomicU64::new(0),
        }
    }

    fn touch(&self, now: Instant) {
        let elapsed_ms = now
            .saturating_duration_since(self.started_at)
            .as_millis()
            .min(u64::MAX as u128) as u64;
        self.last_activity_ms
            .fetch_max(elapsed_ms, Ordering::AcqRel);
    }

    fn record_reported_bytes(&self, bytes: u64) {
        self.record_reported_bytes_at(bytes, Instant::now());
    }

    fn record_reported_bytes_at(&self, bytes: u64, now: Instant) {
        let prev = self.reported_bytes.fetch_max(bytes, Ordering::AcqRel);
        if bytes > prev {
            self.touch(now);
        }
    }

    fn record_disk_probe(&self, current_bytes: u64, now: Instant) {
        let prev = self.disk_bytes.load(Ordering::Acquire);
        if current_bytes > prev {
            self.disk_bytes.store(current_bytes, Ordering::Release);
            self.touch(now);
        } else if current_bytes < prev {
            // Reopened/truncated `.incomplete` file: lower baseline without
            // treating truncation as forward network progress.
            self.disk_bytes.store(current_bytes, Ordering::Release);
        }
    }

    fn stalled_for(&self, now: Instant) -> Duration {
        let elapsed_ms = now
            .saturating_duration_since(self.started_at)
            .as_millis()
            .min(u64::MAX as u128) as u64;
        let last_ms = self.last_activity_ms.load(Ordering::Acquire);
        Duration::from_millis(elapsed_ms.saturating_sub(last_ms))
    }

    fn bytes_observed(&self) -> u64 {
        self.reported_bytes
            .load(Ordering::Acquire)
            .max(self.disk_bytes.load(Ordering::Acquire))
    }
}

/// Bridges per-file `hf-hub` `download_file()` events into the shared
/// snapshot-wide [`HfProgressReporter`] and optional per-attempt stall tracker.
struct FileProgressBridge {
    reporter: Arc<HfProgressReporter>,
    filename: String,
    tracker: Option<Arc<AttemptProgressTracker>>,
}

impl FileProgressBridge {
    #[cfg(test)]
    fn new(reporter: Arc<HfProgressReporter>, filename: String) -> Self {
        Self {
            reporter,
            filename,
            tracker: None,
        }
    }

    fn with_tracker(
        reporter: Arc<HfProgressReporter>,
        filename: String,
        tracker: Arc<AttemptProgressTracker>,
    ) -> Self {
        Self {
            reporter,
            filename,
            tracker: Some(tracker),
        }
    }
}

impl ProgressHandler for FileProgressBridge {
    fn on_progress(&self, event: &ProgressEvent) {
        let ProgressEvent::Download(download) = event else {
            return;
        };
        match download {
            DownloadEvent::Start { total_bytes, .. } => {
                self.reporter
                    .record_file_started(&self.filename, *total_bytes);
            }
            DownloadEvent::AggregateProgress {
                bytes_completed,
                total_bytes,
                bytes_per_sec,
            } => {
                if let Some(tracker) = &self.tracker {
                    tracker.record_reported_bytes(*bytes_completed);
                }
                self.reporter.record_file_aggregate(
                    &self.filename,
                    *bytes_completed,
                    *total_bytes,
                    *bytes_per_sec,
                );
            }
            DownloadEvent::Progress { files } => {
                for file in files {
                    if let Some(tracker) = &self.tracker {
                        tracker.record_reported_bytes(file.bytes_completed);
                    }
                    self.reporter.record_file_progress(
                        &self.filename,
                        file.bytes_completed,
                        file.total_bytes,
                        matches!(file.status, FileStatus::Complete),
                    );
                }
            }
            DownloadEvent::Complete => {
                // Durable completion is recorded after `download_file().await`
                // returns `Ok` (after rename + symlink creation finish).
            }
        }
    }
}

#[derive(Debug, PartialEq, Eq)]
enum AttemptOutcome {
    Completed(PathBuf),
    Stalled {
        bytes_transferred: u64,
        stalled_for: Duration,
    },
    Failed {
        detail: String,
        permanent: bool,
    },
    Canceled,
}

fn is_permanent_hf_error(err: &hf_hub::HFError) -> bool {
    matches!(
        err,
        hf_hub::HFError::AuthRequired { .. }
            | hf_hub::HFError::Forbidden { .. }
            | hf_hub::HFError::RepoNotFound { .. }
            | hf_hub::HFError::RevisionNotFound { .. }
            | hf_hub::HFError::EntryNotFound { .. }
    )
}

fn is_permanent_http_status(status: reqwest::StatusCode) -> bool {
    matches!(
        status,
        reqwest::StatusCode::UNAUTHORIZED
            | reqwest::StatusCode::FORBIDDEN
            | reqwest::StatusCode::NOT_FOUND
            | reqwest::StatusCode::GONE
    )
}

fn format_stall_duration(duration: Duration) -> String {
    if duration >= Duration::from_secs(1) {
        format!("{}s", duration.as_secs())
    } else {
        format!("{}ms", duration.as_millis())
    }
}

fn is_canceled(cancel: Option<&AtomicBool>) -> bool {
    cancel.is_some_and(|flag| flag.load(Ordering::SeqCst))
}

async fn sleep_cancelable(
    duration: Duration,
    poll_interval: Duration,
    cancel: Option<&AtomicBool>,
) -> bool {
    if duration.is_zero() {
        return !is_canceled(cancel);
    }
    let deadline = Instant::now() + duration;
    let step = poll_interval.max(Duration::from_millis(10));
    loop {
        if is_canceled(cancel) {
            return false;
        }
        let now = Instant::now();
        if now >= deadline {
            return true;
        }
        tokio::time::sleep((deadline - now).min(step)).await;
    }
}

/// Percent-encode a Git revision segment using RFC 3986 unreserved characters
/// (`A-Z`, `a-z`, `0-9`, `-`, `.`, `_`, `~`), matching `hf-hub::client::encode_ref`.
fn percent_encode_ref(revision: &str) -> String {
    let mut out = String::with_capacity(revision.len());
    for byte in revision.bytes() {
        if byte.is_ascii_alphanumeric() || matches!(byte, b'-' | b'.' | b'_' | b'~') {
            out.push(byte as char);
        } else {
            out.push_str(&format!("%{byte:02X}"));
        }
    }
    out
}

fn build_resolve_url(
    endpoint: &str,
    spec: &HfRepoSpec,
    revision: &str,
    filename: &str,
) -> Result<reqwest::Url, String> {
    let base = format!(
        "{}/{}/resolve/{}",
        endpoint.trim_end_matches('/'),
        spec.repo_id(),
        percent_encode_ref(revision),
    );
    let mut url =
        reqwest::Url::parse(&base).map_err(|err| format!("invalid Hub URL '{base}': {err}"))?;
    {
        let mut segments = url
            .path_segments_mut()
            .map_err(|()| format!("URL '{base}' cannot be a base"))?;
        for seg in filename.split('/').filter(|s| !s.is_empty()) {
            segments.push(seg);
        }
    }
    Ok(url)
}

fn resolve_hf_token_with(env: &impl Fn(&str) -> Option<String>) -> Option<String> {
    if env(HF_HUB_DISABLE_IMPLICIT_TOKEN_ENV).is_some_and(|val| !val.trim().is_empty()) {
        return None;
    }
    if let Some(token) = env(HF_TOKEN_ENV).filter(|val| !val.trim().is_empty()) {
        return Some(token.trim().to_string());
    }
    if let Some(path) = env(HF_TOKEN_PATH_ENV).filter(|val| !val.trim().is_empty()) {
        if let Ok(token) = std::fs::read_to_string(path.trim()) {
            let trimmed = token.trim();
            if !trimmed.is_empty() {
                return Some(trimmed.to_string());
            }
        }
    }
    let hf_home = env(HF_HOME_ENV)
        .filter(|v| !v.trim().is_empty())
        .map(PathBuf::from)
        .or_else(|| {
            env(XDG_CACHE_HOME_ENV)
                .filter(|v| !v.trim().is_empty())
                .map(|xdg| PathBuf::from(xdg).join("huggingface"))
        })
        .or_else(|| {
            env("HOME")
                .filter(|v| !v.trim().is_empty())
                .map(|home| PathBuf::from(home).join(".cache").join("huggingface"))
        })?;
    let token_path = hf_home.join("token");
    std::fs::read_to_string(token_path)
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
}

fn resolve_hf_token() -> Option<String> {
    resolve_hf_token_with(&|key| std::env::var(key).ok())
}

fn build_auth_headers(token: Option<&str>) -> reqwest::header::HeaderMap {
    let mut headers = reqwest::header::HeaderMap::new();
    if let Some(tok) = token {
        if let Ok(val) = reqwest::header::HeaderValue::from_str(&format!("Bearer {tok}")) {
            headers.insert(reqwest::header::AUTHORIZATION, val);
        }
    }
    headers
}

fn extract_normalized_etag(headers: &reqwest::header::HeaderMap) -> Option<String> {
    let raw = headers
        .get(LINKED_ETAG_HEADER)
        .or_else(|| headers.get(reqwest::header::ETAG))
        .and_then(|v| v.to_str().ok())?;
    let normalized = raw.strip_prefix("W/").unwrap_or(raw);
    let trimmed = normalized.trim_matches('"');
    (!trimmed.is_empty()).then(|| trimmed.to_string())
}

fn extract_content_size(headers: &reqwest::header::HeaderMap) -> Option<u64> {
    headers
        .get(LINKED_SIZE_HEADER)
        .or_else(|| headers.get(reqwest::header::CONTENT_LENGTH))
        .and_then(|v| v.to_str().ok())
        .and_then(|v| v.parse::<u64>().ok())
}

fn is_relative_redirect_location(location: &str) -> bool {
    reqwest::Url::parse(location).is_err() && !location.starts_with("//")
}

struct BlobLockGuard {
    _file: std::fs::File,
}

async fn acquire_blob_lock(
    cache_dir: &Path,
    spec: &HfRepoSpec,
    etag: &str,
    poll_interval: Duration,
    cancel: Option<&AtomicBool>,
) -> Result<BlobLockGuard, AttemptOutcome> {
    let lock_path = cache_dir
        .join(".locks")
        .join(repo_folder_name(spec))
        .join(format!("{etag}.lock"));
    if let Some(parent) = lock_path.parent() {
        std::fs::create_dir_all(parent).map_err(|err| AttemptOutcome::Failed {
            detail: format!("failed to create lock dir '{}': {err}", parent.display()),
            permanent: false,
        })?;
    }
    let file = std::fs::File::create(&lock_path).map_err(|err| AttemptOutcome::Failed {
        detail: format!("failed to open lock file '{}': {err}", lock_path.display()),
        permanent: false,
    })?;
    let deadline = Instant::now() + CACHE_LOCK_TIMEOUT;
    let step = poll_interval.min(Duration::from_millis(50));
    loop {
        if is_canceled(cancel) {
            return Err(AttemptOutcome::Canceled);
        }
        match file.try_lock() {
            Ok(()) => return Ok(BlobLockGuard { _file: file }),
            Err(std::fs::TryLockError::WouldBlock) => {
                if Instant::now() >= deadline {
                    return Err(AttemptOutcome::Failed {
                        detail: format!(
                            "timed out waiting for HF cache lock '{}'",
                            lock_path.display()
                        ),
                        permanent: false,
                    });
                }
                tokio::time::sleep(step).await;
            }
            Err(std::fs::TryLockError::Error(err)) => {
                return Err(AttemptOutcome::Failed {
                    detail: format!("failed to lock '{}': {err}", lock_path.display()),
                    permanent: false,
                });
            }
        }
    }
}

/// Create the standard HF Hub relative symlink `snapshots/<commit>/<filename>`
/// pointing to `blobs/<etag>` (matching `hf-hub`'s `create_pointer_symlink`).
fn create_snapshot_pointer_symlink(
    cache_dir: &Path,
    spec: &HfRepoSpec,
    commit_hash: &str,
    filename: &str,
    etag: &str,
) -> std::io::Result<PathBuf> {
    let pointer = repo_snapshot_dir(cache_dir, spec, commit_hash).join(filename);
    if let Some(parent) = pointer.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let sub_depth = Path::new(filename)
        .parent()
        .map(|parent| {
            parent
                .components()
                .filter(|c| matches!(c, std::path::Component::Normal(_)))
                .count()
        })
        .unwrap_or(0);
    let mut relative = PathBuf::new();
    for _ in 0..(sub_depth + 2) {
        relative.push("..");
    }
    relative.push("blobs");
    relative.push(etag);

    let _ = std::fs::remove_file(&pointer);
    #[cfg(unix)]
    {
        match std::os::unix::fs::symlink(&relative, &pointer) {
            Ok(()) => {}
            Err(err) if err.kind() == std::io::ErrorKind::AlreadyExists => {}
            Err(err) => return Err(err),
        }
    }
    #[cfg(not(unix))]
    {
        let blob = repo_blobs_dir_in(cache_dir, spec).join(etag);
        match std::fs::copy(&blob, &pointer) {
            Ok(_) => {}
            Err(err) if err.kind() == std::io::ErrorKind::AlreadyExists => {}
            Err(err) => return Err(err),
        }
    }
    Ok(pointer)
}

fn validate_and_commit_downloaded_file(
    downloaded_path: &Path,
    file: &PlannedRepoFile,
    spec_label: &str,
    reporter: &HfProgressReporter,
) -> Result<(), HfDownloadError> {
    let disk_size = std::fs::metadata(downloaded_path)
        .map(|m| m.len())
        .unwrap_or(0);
    if file.size_bytes > 0 && disk_size != file.size_bytes {
        // Guard against truncated transfers or non-2xx HTTP error bodies
        // written by `hf-hub`'s non-Xet GET path: remove the corrupt symlink
        // and backing blob so retry re-fetches.
        let blob_target = std::fs::canonicalize(downloaded_path).ok();
        let _ = std::fs::remove_file(downloaded_path);
        if let Some(blob_path) = blob_target {
            let _ = std::fs::remove_file(blob_path);
        }
        return Err(HfDownloadError::DownloadFailed {
            spec: spec_label.to_string(),
            detail: format!(
                "downloaded '{}' has unexpected size ({disk_size} bytes, expected {} bytes)",
                file.path, file.size_bytes
            ),
        });
    }
    reporter.mark_file_complete(&file.path, file.size_bytes.max(disk_size));
    Ok(())
}

/// Run a single `hf-hub` `download_file()` attempt on an isolated multi-thread
/// tokio runtime and fresh [`HFClient`] (thus a fresh `XetSession` bound to
/// that runtime).
///
/// Dropping a `hf-hub` Xet future inside a shared runtime leaves its spawned
/// background reconstruction tasks running and writing to `.incomplete`.
/// Running each Xet attempt on an isolated runtime guarantees that on stall or
/// cancellation, `shutdown_timeout()` tears down every hung Xet task, closes
/// stalled CAS sockets, and releases `.incomplete` / `.lock` descriptors before
/// any retry or HTTP fallback begins.
#[allow(clippy::too_many_arguments)]
async fn run_isolated_hf_hub_attempt(
    endpoint: String,
    cache_dir: PathBuf,
    cache_enabled: bool,
    spec: HfRepoSpec,
    commit_hash: String,
    file: PlannedRepoFile,
    reporter: Arc<HfProgressReporter>,
    allow_dir_disk_fallback: bool,
    policy: FileDownloadPolicy,
    cancel: Option<Arc<AtomicBool>>,
) -> AttemptOutcome {
    if is_canceled(cancel.as_deref()) {
        return AttemptOutcome::Canceled;
    }

    let abort_flag = Arc::new(AtomicBool::new(false));
    let _abort_guard = AbortFlagOnDrop(Arc::clone(&abort_flag));
    let thread_abort = Arc::clone(&abort_flag);
    let thread_cancel = cancel;
    let (done_tx, done_rx) = tokio::sync::oneshot::channel();

    let worker_threads = if file.size_bytes >= XET_XORB_BYTES {
        std::thread::available_parallelism()
            .map(|n| n.get().clamp(2, 8))
            .unwrap_or(4)
    } else {
        2
    };

    let spawn_res = std::thread::Builder::new()
        .name("genie-hf-xet".to_string())
        .spawn(move || {
            let outcome = run_isolated_hf_hub_attempt_sync(
                &endpoint,
                &cache_dir,
                cache_enabled,
                &spec,
                &commit_hash,
                &file,
                reporter,
                allow_dir_disk_fallback,
                policy,
                worker_threads,
                thread_cancel.as_deref(),
                thread_abort.as_ref(),
            );
            let _ = done_tx.send(outcome);
        });

    if let Err(err) = spawn_res {
        return AttemptOutcome::Failed {
            detail: format!("failed to spawn isolated HF download thread: {err}"),
            permanent: false,
        };
    }

    match done_rx.await {
        Ok(outcome) => outcome,
        Err(_) => AttemptOutcome::Failed {
            detail: "isolated HF download thread ended without a result".to_string(),
            permanent: false,
        },
    }
}

#[allow(clippy::too_many_arguments)]
fn run_isolated_hf_hub_attempt_sync(
    endpoint: &str,
    cache_dir: &Path,
    cache_enabled: bool,
    spec: &HfRepoSpec,
    commit_hash: &str,
    file: &PlannedRepoFile,
    reporter: Arc<HfProgressReporter>,
    allow_dir_disk_fallback: bool,
    policy: FileDownloadPolicy,
    worker_threads: usize,
    cancel: Option<&AtomicBool>,
    abort_flag: &AtomicBool,
) -> AttemptOutcome {
    let runtime = match tokio::runtime::Builder::new_multi_thread()
        .worker_threads(worker_threads)
        .enable_all()
        .build()
    {
        Ok(rt) => rt,
        Err(err) => {
            return AttemptOutcome::Failed {
                detail: format!("failed to start isolated HF attempt runtime: {err}"),
                permanent: false,
            };
        }
    };

    let mut client_builder = HFClient::builder()
        .endpoint(endpoint)
        .cache_dir(cache_dir)
        .cache_enabled(cache_enabled);
    if let Some(max_retries) = policy.hf_client_retry_max_attempts {
        client_builder = client_builder.retry_max_attempts(max_retries);
    }
    let fresh_client = match client_builder.build() {
        Ok(c) => c,
        Err(err) => {
            runtime.shutdown_timeout(policy.attempt_shutdown_timeout);
            return AttemptOutcome::Failed {
                detail: format!("failed to build fresh HF client: {err}"),
                permanent: false,
            };
        }
    };

    let blobs_dir = repo_blobs_dir_in(cache_dir, spec);
    let initial_disk = probe_file_incomplete_bytes(
        &blobs_dir,
        file.expected_etag.as_deref(),
        allow_dir_disk_fallback,
    );
    let tracker = Arc::new(AttemptProgressTracker::new(initial_disk));
    let bridge = Arc::new(FileProgressBridge::with_tracker(
        reporter,
        file.path.clone(),
        Arc::clone(&tracker),
    ));

    let repo = fresh_client.model(spec.owner(), spec.repo_name());
    let filename = file.path.clone();
    let rev = commit_hash.to_string();
    let (tx, rx) = std::sync::mpsc::channel();

    let task = runtime.spawn(async move {
        let res = repo
            .download_file()
            .filename(filename)
            .revision(rev)
            .progress(bridge)
            .send()
            .await;
        let _ = tx.send(res);
    });

    let mut last_disk_probe_at = Instant::now();
    let poll_step = policy.poll_interval.max(Duration::from_millis(10));
    let outcome = loop {
        if is_canceled(cancel) || abort_flag.load(Ordering::SeqCst) {
            break AttemptOutcome::Canceled;
        }
        match rx.recv_timeout(poll_step) {
            Ok(Ok(path)) => break AttemptOutcome::Completed(path),
            Ok(Err(err)) => {
                break AttemptOutcome::Failed {
                    permanent: is_permanent_hf_error(&err),
                    detail: err.to_string(),
                };
            }
            Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => {
                break AttemptOutcome::Failed {
                    detail: "download attempt task terminated unexpectedly".to_string(),
                    permanent: false,
                };
            }
            Err(std::sync::mpsc::RecvTimeoutError::Timeout) => {
                let now = Instant::now();
                if now.duration_since(last_disk_probe_at) >= policy.disk_probe_interval {
                    last_disk_probe_at = now;
                    let disk_bytes = probe_file_incomplete_bytes(
                        &blobs_dir,
                        file.expected_etag.as_deref(),
                        allow_dir_disk_fallback,
                    );
                    tracker.record_disk_probe(disk_bytes, now);
                }
                let stalled_for = tracker.stalled_for(now);
                if stalled_for >= policy.stall_timeout {
                    break AttemptOutcome::Stalled {
                        bytes_transferred: tracker.bytes_observed(),
                        stalled_for,
                    };
                }
            }
        }
    };

    task.abort();
    runtime.shutdown_timeout(policy.attempt_shutdown_timeout);
    outcome
}

/// Run a non-Xet `hf-hub` `download_file()` attempt directly on the current
/// runtime under a stall + cancel watchdog. Dropping the future closes the
/// underlying `reqwest` TCP stream and releases the `.lock` file immediately.
#[allow(clippy::too_many_arguments)]
async fn run_direct_hf_hub_attempt(
    repo: hf_hub::repository::HFRepository<hf_hub::repository::RepoTypeModel>,
    blobs_dir: PathBuf,
    commit_hash: String,
    file: &PlannedRepoFile,
    reporter: Arc<HfProgressReporter>,
    allow_dir_disk_fallback: bool,
    policy: FileDownloadPolicy,
    cancel: Option<&AtomicBool>,
) -> AttemptOutcome {
    if is_canceled(cancel) {
        return AttemptOutcome::Canceled;
    }

    let initial_disk = probe_file_incomplete_bytes(
        &blobs_dir,
        file.expected_etag.as_deref(),
        allow_dir_disk_fallback,
    );
    let tracker = Arc::new(AttemptProgressTracker::new(initial_disk));
    let bridge = Arc::new(FileProgressBridge::with_tracker(
        reporter,
        file.path.clone(),
        Arc::clone(&tracker),
    ));

    let download_fut = repo
        .download_file()
        .filename(file.path.clone())
        .revision(commit_hash)
        .progress(bridge)
        .send();
    tokio::pin!(download_fut);

    let poll_step = policy.poll_interval.max(Duration::from_millis(10));
    let mut ticker = tokio::time::interval(poll_step);
    ticker.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
    ticker.tick().await;
    let mut last_disk_probe_at = Instant::now();

    loop {
        tokio::select! {
            biased;
            res = &mut download_fut => {
                return match res {
                    Ok(path) => AttemptOutcome::Completed(path),
                    Err(err) => AttemptOutcome::Failed {
                        permanent: is_permanent_hf_error(&err),
                        detail: err.to_string(),
                    },
                };
            }
            _ = ticker.tick() => {
                if is_canceled(cancel) {
                    return AttemptOutcome::Canceled;
                }
                let now = Instant::now();
                if now.duration_since(last_disk_probe_at) >= policy.disk_probe_interval {
                    last_disk_probe_at = now;
                    let disk_bytes = probe_file_incomplete_bytes(
                        &blobs_dir,
                        file.expected_etag.as_deref(),
                        allow_dir_disk_fallback,
                    );
                    tracker.record_disk_probe(disk_bytes, now);
                }
                let stalled_for = tracker.stalled_for(now);
                if stalled_for >= policy.stall_timeout {
                    return AttemptOutcome::Stalled {
                        bytes_transferred: tracker.bytes_observed(),
                        stalled_for,
                    };
                }
            }
        }
    }
}

struct HttpHeadMetadata {
    etag: String,
    expected_size: u64,
}

async fn resolve_http_fallback_metadata(
    resolve_url: &reqwest::Url,
    token: Option<&str>,
    file: &PlannedRepoFile,
    policy: FileDownloadPolicy,
    cancel: Option<&AtomicBool>,
) -> Result<HttpHeadMetadata, AttemptOutcome> {
    let no_redirect_client = reqwest::Client::builder()
        .redirect(reqwest::redirect::Policy::none())
        .connect_timeout(HTTP_CONNECT_TIMEOUT)
        .read_timeout(policy.stall_timeout)
        .user_agent(format!("genie/{}", env!("CARGO_PKG_VERSION")))
        .build()
        .map_err(|err| AttemptOutcome::Failed {
            detail: format!("failed to build HTTP fallback HEAD client: {err}"),
            permanent: false,
        })?;

    let auth_headers = build_auth_headers(token);
    let mut url = resolve_url.clone();
    let poll_step = policy.poll_interval.max(Duration::from_millis(10));

    for _ in 0..=MAX_RELATIVE_REDIRECTS {
        if is_canceled(cancel) {
            return Err(AttemptOutcome::Canceled);
        }
        let req_fut = no_redirect_client
            .head(url.clone())
            .headers(auth_headers.clone())
            .send();
        tokio::pin!(req_fut);
        let started = Instant::now();
        let mut ticker = tokio::time::interval(poll_step);
        ticker.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
        ticker.tick().await;

        let response = loop {
            tokio::select! {
                biased;
                res = &mut req_fut => {
                    break res.map_err(|err| AttemptOutcome::Failed {
                        detail: format!("HTTP fallback HEAD failed: {err}"),
                        permanent: false,
                    })?;
                }
                _ = ticker.tick() => {
                    if is_canceled(cancel) {
                        return Err(AttemptOutcome::Canceled);
                    }
                    let elapsed = Instant::now().saturating_duration_since(started);
                    if elapsed >= policy.stall_timeout {
                        return Err(AttemptOutcome::Stalled {
                            bytes_transferred: 0,
                            stalled_for: elapsed,
                        });
                    }
                }
            }
        };

        let status = response.status();
        if status.is_redirection() {
            if let Some(location) = response
                .headers()
                .get(reqwest::header::LOCATION)
                .and_then(|v| v.to_str().ok())
            {
                if is_relative_redirect_location(location) {
                    url = url.join(location).map_err(|err| AttemptOutcome::Failed {
                        detail: format!("invalid relative redirect '{location}': {err}"),
                        permanent: false,
                    })?;
                    continue;
                }
            }
        }

        if !status.is_success() && !status.is_redirection() {
            return Err(AttemptOutcome::Failed {
                detail: format!("HTTP fallback HEAD returned status {status}"),
                permanent: is_permanent_http_status(status),
            });
        }

        let etag = extract_normalized_etag(response.headers())
            .or_else(|| file.expected_etag.clone())
            .ok_or_else(|| AttemptOutcome::Failed {
                detail: format!("missing ETag header for '{}'", file.path),
                permanent: false,
            })?;
        let expected_size = extract_content_size(response.headers())
            .filter(|sz| *sz > 0)
            .unwrap_or(file.size_bytes);
        return Ok(HttpHeadMetadata {
            etag,
            expected_size,
        });
    }

    Err(AttemptOutcome::Failed {
        detail: "too many relative redirects during HTTP fallback HEAD".to_string(),
        permanent: false,
    })
}

/// Atomically rename `.incomplete` to `blobs/<etag>` and create the standard
/// relative `snapshots/<commit>/<path>` symlink.
fn commit_incomplete_blob_to_snapshot(
    incomplete_path: &Path,
    blob_path: &Path,
    cache_dir: &Path,
    spec: &HfRepoSpec,
    commit_hash: &str,
    filename: &str,
    etag: &str,
) -> AttemptOutcome {
    if let Err(err) = std::fs::rename(incomplete_path, blob_path) {
        return AttemptOutcome::Failed {
            detail: format!(
                "failed to commit '{}' to '{}': {err}",
                incomplete_path.display(),
                blob_path.display()
            ),
            permanent: false,
        };
    }
    match create_snapshot_pointer_symlink(cache_dir, spec, commit_hash, filename, etag) {
        Ok(pointer) => AttemptOutcome::Completed(pointer),
        Err(err) => AttemptOutcome::Failed {
            detail: format!("failed to create snapshot symlink for '{filename}': {err}"),
            permanent: false,
        },
    }
}

/// Download one file directly over resumable HTTP `Range` requests, bypassing
/// Xet and committing atomically into the standard HF Hub cache layout
/// (`blobs/<etag>` + relative `snapshots/<commit>/<path>` symlink).
#[allow(clippy::too_many_arguments)]
async fn download_file_via_http_range(
    endpoint: &str,
    cache_dir: &Path,
    spec: &HfRepoSpec,
    commit_hash: &str,
    file: &PlannedRepoFile,
    reporter: &HfProgressReporter,
    policy: FileDownloadPolicy,
    cancel: Option<&AtomicBool>,
) -> AttemptOutcome {
    if is_canceled(cancel) {
        return AttemptOutcome::Canceled;
    }

    let resolve_url = match build_resolve_url(endpoint, spec, commit_hash, &file.path) {
        Ok(url) => url,
        Err(detail) => {
            return AttemptOutcome::Failed {
                detail,
                permanent: true,
            };
        }
    };
    let token = resolve_hf_token();

    let head =
        match resolve_http_fallback_metadata(&resolve_url, token.as_deref(), file, policy, cancel)
            .await
        {
            Ok(meta) => meta,
            Err(outcome) => return outcome,
        };

    let blob_path = repo_blobs_dir_in(cache_dir, spec).join(&head.etag);
    if let Some(parent) = blob_path.parent() {
        if let Err(err) = std::fs::create_dir_all(parent) {
            return AttemptOutcome::Failed {
                detail: format!("failed to create blobs dir '{}': {err}", parent.display()),
                permanent: false,
            };
        }
    }

    let _lock =
        match acquire_blob_lock(cache_dir, spec, &head.etag, policy.poll_interval, cancel).await {
            Ok(lock) => lock,
            Err(outcome) => return outcome,
        };

    // If another attempt or concurrent run already committed the verified blob,
    // link it immediately.
    if blob_path.is_file() {
        let existing_len = std::fs::metadata(&blob_path).map(|m| m.len()).unwrap_or(0);
        if head.expected_size == 0 || existing_len == head.expected_size {
            return match create_snapshot_pointer_symlink(
                cache_dir,
                spec,
                commit_hash,
                &file.path,
                &head.etag,
            ) {
                Ok(pointer) => AttemptOutcome::Completed(pointer),
                Err(err) => AttemptOutcome::Failed {
                    detail: format!("failed to link cached blob for '{}': {err}", file.path),
                    permanent: false,
                },
            };
        }
    }

    let incomplete_path = PathBuf::from(format!("{}.incomplete", blob_path.display()));
    // Discard any partial `.incomplete` left behind by a killed Xet or prior
    // non-range transfer before starting our own sequentially-flushed HTTP Range
    // stream so byte offsets are 100% trustworthy across HTTP retries.
    let _ = std::fs::remove_file(&incomplete_path);
    reporter.reset_file_progress(&file.path);

    let max_attempts = policy.max_http_attempts.max(1);
    let poll_step = policy.poll_interval.max(Duration::from_millis(10));
    let mut last_error = String::new();

    for attempt in 1..=max_attempts {
        if is_canceled(cancel) {
            return AttemptOutcome::Canceled;
        }
        if attempt > 1 && !sleep_cancelable(policy.retry_delay, policy.poll_interval, cancel).await
        {
            return AttemptOutcome::Canceled;
        }

        let mut resume_offset = std::fs::metadata(&incomplete_path)
            .map(|m| m.len())
            .unwrap_or(0);
        if head.expected_size > 0 && resume_offset > head.expected_size {
            let _ = std::fs::remove_file(&incomplete_path);
            reporter.reset_file_progress(&file.path);
            resume_offset = 0;
        }
        if head.expected_size > 0 && resume_offset == head.expected_size {
            return commit_incomplete_blob_to_snapshot(
                &incomplete_path,
                &blob_path,
                cache_dir,
                spec,
                commit_hash,
                &file.path,
                &head.etag,
            );
        }

        if attempt > 1 {
            let msg = if resume_offset > 0 {
                format!(
                    "retrying HTTP download for {} from {} (attempt {attempt}/{max_attempts})",
                    file.path,
                    format_bytes(resume_offset),
                )
            } else {
                format!(
                    "retrying HTTP download for {} (attempt {attempt}/{max_attempts})",
                    file.path,
                )
            };
            reporter.emit_status(metal::log::LogLevel::Warn, &msg);
        }

        let http_client = match reqwest::Client::builder()
            .connect_timeout(HTTP_CONNECT_TIMEOUT)
            .read_timeout(policy.stall_timeout)
            .user_agent(format!("genie/{}", env!("CARGO_PKG_VERSION")))
            .build()
        {
            Ok(c) => c,
            Err(err) => {
                last_error = format!("failed to build HTTP fallback client: {err}");
                continue;
            }
        };

        let mut req = http_client
            .get(resolve_url.clone())
            .headers(build_auth_headers(token.as_deref()));
        if resume_offset > 0 {
            req = req.header(reqwest::header::RANGE, format!("bytes={resume_offset}-"));
        }

        let send_fut = req.send();
        tokio::pin!(send_fut);
        let send_started = Instant::now();
        let mut ticker = tokio::time::interval(poll_step);
        ticker.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
        ticker.tick().await;

        let mut response = match loop {
            tokio::select! {
                biased;
                res = &mut send_fut => break Ok(res),
                _ = ticker.tick() => {
                    if is_canceled(cancel) {
                        return AttemptOutcome::Canceled;
                    }
                    let elapsed = Instant::now().saturating_duration_since(send_started);
                    if elapsed >= policy.stall_timeout {
                        break Err(format!(
                            "HTTP fallback response headers stalled for {}",
                            format_stall_duration(elapsed),
                        ));
                    }
                }
            }
        } {
            Ok(Ok(resp)) => resp,
            Ok(Err(err)) => {
                last_error = format!("HTTP fallback GET failed: {err}");
                continue;
            }
            Err(stall_msg) => {
                last_error = stall_msg;
                continue;
            }
        };

        let status = response.status();
        let (mut out_file, mut written): (std::fs::File, u64) = if resume_offset > 0
            && status == reqwest::StatusCode::PARTIAL_CONTENT
        {
            let valid_range = response
                .headers()
                .get(reqwest::header::CONTENT_RANGE)
                .and_then(|v| v.to_str().ok())
                .is_none_or(|cr| cr.starts_with(&format!("bytes {resume_offset}-")));
            if !valid_range {
                last_error = format!(
                        "HTTP fallback server returned unexpected Content-Range for offset {resume_offset}"
                    );
                let _ = std::fs::remove_file(&incomplete_path);
                reporter.reset_file_progress(&file.path);
                continue;
            }
            match std::fs::OpenOptions::new()
                .append(true)
                .open(&incomplete_path)
            {
                Ok(f) => (f, resume_offset),
                Err(err) => {
                    return AttemptOutcome::Failed {
                        detail: format!(
                            "failed to reopen '{}' for resume: {err}",
                            incomplete_path.display()
                        ),
                        permanent: false,
                    };
                }
            }
        } else if status == reqwest::StatusCode::OK {
            if resume_offset > 0 {
                reporter.reset_file_progress(&file.path);
            }
            match std::fs::File::create(&incomplete_path) {
                Ok(f) => (f, 0),
                Err(err) => {
                    return AttemptOutcome::Failed {
                        detail: format!("failed to create '{}': {err}", incomplete_path.display()),
                        permanent: false,
                    };
                }
            }
        } else if resume_offset > 0 && status == reqwest::StatusCode::RANGE_NOT_SATISFIABLE {
            if head.expected_size > 0 && resume_offset == head.expected_size {
                return commit_incomplete_blob_to_snapshot(
                    &incomplete_path,
                    &blob_path,
                    cache_dir,
                    spec,
                    commit_hash,
                    &file.path,
                    &head.etag,
                );
            }
            let _ = std::fs::remove_file(&incomplete_path);
            reporter.reset_file_progress(&file.path);
            last_error = format!("HTTP 416 Range Not Satisfiable at offset {resume_offset}");
            continue;
        } else {
            let detail = format!("HTTP fallback GET returned status {status}");
            if is_permanent_http_status(status) {
                return AttemptOutcome::Failed {
                    detail,
                    permanent: true,
                };
            }
            last_error = detail;
            continue;
        };

        let expected_total = if head.expected_size > 0 {
            head.expected_size
        } else {
            response
                .content_length()
                .map(|len| written.saturating_add(len))
                .unwrap_or(0)
        };
        reporter.record_file_started(&file.path, expected_total);

        let stream_started = Instant::now();
        let stream_start_offset = written;
        let mut last_chunk_at = Instant::now();
        let mut chunk_ticker = tokio::time::interval(poll_step);
        chunk_ticker.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
        chunk_ticker.tick().await;

        let stream_complete = loop {
            let chunk_fut = response.chunk();
            tokio::pin!(chunk_fut);
            let next_chunk = loop {
                tokio::select! {
                    biased;
                    res = &mut chunk_fut => break Ok(res),
                    _ = chunk_ticker.tick() => {
                        if is_canceled(cancel) {
                            let _ = out_file.flush();
                            return AttemptOutcome::Canceled;
                        }
                        let stalled = Instant::now().saturating_duration_since(last_chunk_at);
                        if stalled >= policy.stall_timeout {
                            break Err(stalled);
                        }
                    }
                }
            };

            match next_chunk {
                Ok(Ok(Some(chunk))) => {
                    if !chunk.is_empty() {
                        if let Err(err) = out_file.write_all(&chunk) {
                            return AttemptOutcome::Failed {
                                detail: format!(
                                    "failed to write '{}': {err}",
                                    incomplete_path.display()
                                ),
                                permanent: false,
                            };
                        }
                        written = written.saturating_add(chunk.len() as u64);
                        last_chunk_at = Instant::now();
                        let elapsed_secs = last_chunk_at
                            .saturating_duration_since(stream_started)
                            .as_secs_f64();
                        let rate = (elapsed_secs > 0.1).then(|| {
                            written.saturating_sub(stream_start_offset) as f64 / elapsed_secs
                        });
                        reporter.record_file_aggregate(&file.path, written, expected_total, rate);
                    }
                }
                Ok(Ok(None)) => {
                    if let Err(err) = out_file.flush() {
                        return AttemptOutcome::Failed {
                            detail: format!(
                                "failed to flush '{}': {err}",
                                incomplete_path.display()
                            ),
                            permanent: false,
                        };
                    }
                    if expected_total > 0 && written < expected_total {
                        last_error = format!(
                            "HTTP fallback stream ended early at {written}/{expected_total} bytes"
                        );
                        break false;
                    }
                    if expected_total > 0 && written > expected_total {
                        let _ = std::fs::remove_file(&incomplete_path);
                        reporter.reset_file_progress(&file.path);
                        last_error = format!(
                            "HTTP fallback received {written} bytes (expected {expected_total})"
                        );
                        break false;
                    }
                    break true;
                }
                Ok(Err(err)) => {
                    let _ = out_file.flush();
                    last_error = format!(
                        "HTTP fallback stream interrupted at {}: {err}",
                        format_bytes(written),
                    );
                    break false;
                }
                Err(stalled) => {
                    let _ = out_file.flush();
                    last_error = format!(
                        "HTTP fallback stalled at {} after {} with no progress",
                        format_bytes(written),
                        format_stall_duration(stalled),
                    );
                    break false;
                }
            }
        };

        if stream_complete {
            return commit_incomplete_blob_to_snapshot(
                &incomplete_path,
                &blob_path,
                cache_dir,
                spec,
                commit_hash,
                &file.path,
                &head.etag,
            );
        }
    }

    AttemptOutcome::Failed {
        detail: if last_error.is_empty() {
            format!("HTTP fallback exhausted {max_attempts} attempts without completing")
        } else {
            format!("HTTP fallback failed after {max_attempts} attempts: {last_error}")
        },
        permanent: false,
    }
}

/// Orchestrate bounded Xet stall retries and automatic HTTP fallback for one
/// file using injected attempt runners so both production I/O and deterministic
/// unit tests exercise the exact same state machine.
async fn execute_with_stall_recovery<XetFn, XetFut, HttpFn, HttpFut>(
    file: &PlannedRepoFile,
    spec_label: &str,
    reporter: &HfProgressReporter,
    policy: FileDownloadPolicy,
    cancel: Option<&AtomicBool>,
    mut run_xet_or_primary: XetFn,
    mut run_http_fallback: HttpFn,
) -> Result<PathBuf, HfDownloadError>
where
    XetFn: FnMut(usize) -> XetFut,
    XetFut: std::future::Future<Output = AttemptOutcome>,
    HttpFn: FnMut() -> HttpFut,
    HttpFut: std::future::Future<Output = AttemptOutcome>,
{
    let primary_attempts = if file.is_xet {
        policy.max_xet_attempts.max(1)
    } else {
        1
    };
    let mut last_primary_failure = String::new();

    for attempt in 1..=primary_attempts {
        if is_canceled(cancel) {
            return Err(HfDownloadError::Canceled {
                spec: spec_label.to_string(),
            });
        }
        if attempt > 1 {
            if !sleep_cancelable(policy.retry_delay, policy.poll_interval, cancel).await {
                return Err(HfDownloadError::Canceled {
                    spec: spec_label.to_string(),
                });
            }
            reporter.reset_file_progress(&file.path);
            let retry_msg = format!(
                "retrying {} with fresh Xet session (attempt {attempt}/{primary_attempts})",
                file.path,
            );
            reporter.emit_status(metal::log::LogLevel::Warn, &retry_msg);
        }

        match run_xet_or_primary(attempt).await {
            AttemptOutcome::Completed(path) => return Ok(path),
            AttemptOutcome::Canceled => {
                return Err(HfDownloadError::Canceled {
                    spec: spec_label.to_string(),
                });
            }
            AttemptOutcome::Failed { detail, permanent } => {
                if permanent {
                    return Err(HfDownloadError::DownloadFailed {
                        spec: spec_label.to_string(),
                        detail: format!("failed to download '{}': {detail}", file.path),
                    });
                }
                last_primary_failure = detail.clone();
                // Non-Xet files get one primary attempt; a non-permanent
                // failure (e.g. a mirror HEAD without linked-metadata headers)
                // still has the resumable HTTP range fallback to try.
                let warn_msg = if file.is_xet {
                    format!(
                        "Xet download failed for {} (attempt {attempt}/{primary_attempts}): {detail}",
                        file.path,
                    )
                } else {
                    format!(
                        "{} download failed: {detail}; switching to resumable HTTP download",
                        file.path,
                    )
                };
                reporter.emit_status(metal::log::LogLevel::Warn, &warn_msg);
            }
            AttemptOutcome::Stalled {
                bytes_transferred,
                stalled_for,
            } => {
                let reason = format!(
                    "stalled at {} after {} with no progress",
                    format_bytes(bytes_transferred),
                    format_stall_duration(stalled_for),
                );
                last_primary_failure = reason.clone();
                let warn_msg = if file.is_xet {
                    format!(
                        "{} {reason} (Xet attempt {attempt}/{primary_attempts})",
                        file.path,
                    )
                } else {
                    format!(
                        "{} {reason}; switching to resumable HTTP download",
                        file.path
                    )
                };
                reporter.emit_status(metal::log::LogLevel::Warn, &warn_msg);
            }
        }
    }

    if is_canceled(cancel) {
        return Err(HfDownloadError::Canceled {
            spec: spec_label.to_string(),
        });
    }

    if file.is_xet {
        let fallback_msg = format!(
            "Xet stalled repeatedly on {}; falling back to resumable HTTP download",
            file.path,
        );
        reporter.emit_status(metal::log::LogLevel::Warn, &fallback_msg);
    }

    match run_http_fallback().await {
        AttemptOutcome::Completed(path) => Ok(path),
        AttemptOutcome::Canceled => Err(HfDownloadError::Canceled {
            spec: spec_label.to_string(),
        }),
        AttemptOutcome::Stalled {
            bytes_transferred,
            stalled_for,
        } => Err(HfDownloadError::DownloadFailed {
            spec: spec_label.to_string(),
            detail: format!(
                "failed to download '{}': stalled at {} after {} on HTTP fallback (after {})",
                file.path,
                format_bytes(bytes_transferred),
                format_stall_duration(stalled_for),
                last_primary_failure,
            ),
        }),
        AttemptOutcome::Failed { detail, .. } => Err(HfDownloadError::DownloadFailed {
            spec: spec_label.to_string(),
            detail: format!(
                "failed to download '{}': {detail} (after {})",
                file.path, last_primary_failure,
            ),
        }),
    }
}

async fn run_file_wave<F, Fut>(
    files: &[PlannedRepoFile],
    max_workers: usize,
    cancel: Option<&AtomicBool>,
    spec_label: &str,
    mut make_fut: F,
) -> Result<(), HfDownloadError>
where
    F: FnMut(PlannedRepoFile) -> Fut,
    Fut: std::future::Future<Output = Result<(), HfDownloadError>> + Send + 'static,
{
    if files.is_empty() {
        return Ok(());
    }
    let limit = max_workers.max(1);
    let mut join_set = tokio::task::JoinSet::new();
    let mut iter = files.iter().cloned();

    loop {
        while join_set.len() < limit {
            if cancel.is_some_and(|flag| flag.load(Ordering::SeqCst)) {
                join_set.abort_all();
                return Err(HfDownloadError::Canceled {
                    spec: spec_label.to_string(),
                });
            }
            let Some(file) = iter.next() else {
                break;
            };
            join_set.spawn(make_fut(file));
        }

        let Some(joined) = join_set.join_next().await else {
            break;
        };
        match joined {
            Ok(Ok(())) => {}
            Ok(Err(err)) => {
                join_set.abort_all();
                return Err(err);
            }
            Err(join_err) => {
                join_set.abort_all();
                return Err(HfDownloadError::DownloadFailed {
                    spec: spec_label.to_string(),
                    detail: format!("download worker task failed: {join_err}"),
                });
            }
        }
    }
    Ok(())
}

/// Download (or reuse from the standard HF Hub cache) a repository or subdirectory
/// using an existing [`HFClient`] with explicit logging and progress options.
pub async fn download_hf_repo_with_client_options(
    client: &HFClient,
    spec: &HfRepoSpec,
    options: &HfDownloadOptions,
) -> Result<PathBuf, HfDownloadError> {
    download_hf_repo_inner(client, spec, options, is_hf_offline(), None).await
}

async fn download_hf_repo_inner(
    client: &HFClient,
    spec: &HfRepoSpec,
    options: &HfDownloadOptions,
    offline: bool,
    cancel: Option<Arc<AtomicBool>>,
) -> Result<PathBuf, HfDownloadError> {
    download_hf_repo_inner_with_policy(
        client,
        spec,
        options,
        offline,
        cancel,
        FileDownloadPolicy::from_env(),
    )
    .await
}

async fn download_hf_repo_inner_with_policy(
    client: &HFClient,
    spec: &HfRepoSpec,
    options: &HfDownloadOptions,
    offline: bool,
    cancel: Option<Arc<AtomicBool>>,
    policy: FileDownloadPolicy,
) -> Result<PathBuf, HfDownloadError> {
    let label = spec.to_string();
    if is_canceled(cancel.as_deref()) {
        return Err(HfDownloadError::Canceled { spec: label });
    }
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

    if !client.cache_enabled() {
        return Err(HfDownloadError::DownloadFailed {
            spec: label,
            detail: "Hugging Face local cache is disabled".to_string(),
        });
    }

    if offline {
        let resolved_dir = resolve_offline_snapshot_dir(client.cache_dir(), spec)?;
        metal::log::emit(
            metal::log::LogLevel::Debug,
            metal::log::LogDomain::Hub,
            options.log_model.as_deref(),
            format_args!("resolved {label} (offline) -> {}", resolved_dir.display()),
        );
        return Ok(resolved_dir);
    }

    let repo = client.model(spec.owner(), spec.repo_name());
    let requested_revision = spec.revision().unwrap_or(DEFAULT_REVISION);
    let info = repo
        .info()
        .maybe_revision(spec.revision().map(str::to_string))
        .send()
        .await
        .map_err(|err| HfDownloadError::DownloadFailed {
            spec: label.clone(),
            detail: err.to_string(),
        })?;
    if is_canceled(cancel.as_deref()) {
        return Err(HfDownloadError::Canceled { spec: label });
    }

    let commit_hash = info
        .sha
        .filter(|sha| !sha.trim().is_empty())
        .or_else(|| is_commit_hash(requested_revision).then(|| requested_revision.to_string()))
        .ok_or_else(|| HfDownloadError::DownloadFailed {
            spec: label.clone(),
            detail: format!("HF repository metadata for '{label}' returned no commit sha"),
        })?;

    let siblings = info.siblings.unwrap_or_default();
    let matched_siblings = filter_repo_siblings(&siblings, spec.subdir());
    if matched_siblings.is_empty() {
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
    let scoped_rel_refs: Vec<&str> = matched_siblings
        .iter()
        .filter_map(|(path, _)| strip_repo_subdir(path, spec.subdir()))
        .collect();
    if let Some(err) = detect_gguf_only_hf_repo_error(spec, &scoped_rel_refs) {
        return Err(err);
    }

    // Fetch exact file sizes and Xet backing metadata in batches so resumed
    // progress totals and per-wave concurrency are accurate before downloading.
    let matched_paths: Vec<String> = matched_siblings
        .iter()
        .map(|(path, _)| path.clone())
        .collect();
    let mut path_meta: HashMap<String, (u64, bool, Option<String>)> =
        HashMap::with_capacity(matched_paths.len());
    for chunk in matched_paths.chunks(PATHS_INFO_BATCH_SIZE) {
        if is_canceled(cancel.as_deref()) {
            return Err(HfDownloadError::Canceled { spec: label });
        }
        let entries = repo
            .get_paths_info()
            .paths(chunk.to_vec())
            .revision(commit_hash.clone())
            .send()
            .await
            .map_err(|err| HfDownloadError::DownloadFailed {
                spec: label.clone(),
                detail: format!("failed to fetch file sizes: {err}"),
            })?;
        for entry in entries {
            if let RepoTreeEntry::File {
                path,
                oid,
                size,
                lfs,
                xet_hash,
                ..
            } = entry
            {
                let effective_size = lfs
                    .as_ref()
                    .and_then(|meta| meta.size)
                    .unwrap_or(0)
                    .max(size);
                let expected_etag = lfs
                    .as_ref()
                    .and_then(|meta| meta.sha256.clone())
                    .filter(|s| !s.is_empty())
                    .or_else(|| (!oid.is_empty()).then_some(oid));
                path_meta.insert(path, (effective_size, xet_hash.is_some(), expected_etag));
            }
        }
    }

    let planned_files: Vec<PlannedRepoFile> = matched_siblings
        .into_iter()
        .map(|(path, fallback_size)| {
            let (size_bytes, is_xet, expected_etag) = path_meta
                .remove(&path)
                .map(|(sz, xet, etag)| (sz.max(fallback_size), xet, etag))
                .unwrap_or((fallback_size, false, None));
            PlannedRepoFile {
                path,
                size_bytes,
                is_xet,
                expected_etag,
            }
        })
        .collect();

    let snapshot_root = repo_snapshot_dir(client.cache_dir(), spec, &commit_hash);
    let plan = plan_snapshot_download(&snapshot_root, &planned_files);

    let reporter = Arc::new(HfProgressReporter::new(
        label.clone(),
        Some(repo_blobs_dir_in(client.cache_dir(), spec)),
        options,
    ));
    reporter.begin_snapshot(&plan);

    // Download each uncached file individually via `repo.download_file()` pinned
    // to `commit_hash` so every shard is atomically renamed from `.incomplete`
    // to `blobs/<etag>` and symlinked into `snapshots/<commit_hash>/` as soon as
    // that file finishes (rather than holding all shards `.incomplete` in one
    // monolithic `xet_download_batch()`).
    if !plan.pending_is_empty() {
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

        let endpoint = client.endpoint().to_string();
        let cache_dir = client.cache_dir().to_path_buf();
        let cache_enabled = client.cache_enabled();
        let blobs_dir = repo_blobs_dir_in(&cache_dir, spec);

        let waves: [(&[PlannedRepoFile], usize); 3] = [
            (&plan.pending_small, MAX_SMALL_FILE_WORKERS),
            (&plan.pending_large_xet, MAX_LARGE_XET_WORKERS),
            (&plan.pending_large_http, MAX_LARGE_HTTP_WORKERS),
        ];
        for (wave_files, max_workers) in waves {
            let allow_dir_disk_fallback = max_workers == 1;
            run_file_wave(wave_files, max_workers, cancel.as_deref(), &label, |file| {
                let repo = repo.clone();
                let endpoint = endpoint.clone();
                let cache_dir = cache_dir.clone();
                let blobs_dir = blobs_dir.clone();
                let spec = spec.clone();
                let commit_hash = commit_hash.clone();
                let reporter = Arc::clone(&reporter);
                let spec_label = label.clone();
                let task_cancel = cancel.clone();
                async move {
                    let downloaded_path = execute_with_stall_recovery(
                        &file,
                        &spec_label,
                        &reporter,
                        policy,
                        task_cancel.as_deref(),
                        |_attempt| {
                            let repo = repo.clone();
                            let endpoint = endpoint.clone();
                            let cache_dir = cache_dir.clone();
                            let blobs_dir = blobs_dir.clone();
                            let spec = spec.clone();
                            let commit_hash = commit_hash.clone();
                            let file = file.clone();
                            let reporter = Arc::clone(&reporter);
                            let attempt_cancel = task_cancel.clone();
                            async move {
                                if file.is_xet {
                                    run_isolated_hf_hub_attempt(
                                        endpoint,
                                        cache_dir,
                                        cache_enabled,
                                        spec,
                                        commit_hash,
                                        file,
                                        reporter,
                                        allow_dir_disk_fallback,
                                        policy,
                                        attempt_cancel,
                                    )
                                    .await
                                } else {
                                    run_direct_hf_hub_attempt(
                                        repo,
                                        blobs_dir,
                                        commit_hash,
                                        &file,
                                        reporter,
                                        allow_dir_disk_fallback,
                                        policy,
                                        attempt_cancel.as_deref(),
                                    )
                                    .await
                                }
                            }
                        },
                        || {
                            let endpoint = endpoint.clone();
                            let cache_dir = cache_dir.clone();
                            let spec = spec.clone();
                            let commit_hash = commit_hash.clone();
                            let file = file.clone();
                            let reporter = Arc::clone(&reporter);
                            let fallback_cancel = task_cancel.clone();
                            async move {
                                download_file_via_http_range(
                                    &endpoint,
                                    &cache_dir,
                                    &spec,
                                    &commit_hash,
                                    &file,
                                    &reporter,
                                    policy,
                                    fallback_cancel.as_deref(),
                                )
                                .await
                            }
                        },
                    )
                    .await?;
                    validate_and_commit_downloaded_file(
                        &downloaded_path,
                        &file,
                        &spec_label,
                        &reporter,
                    )
                }
            })
            .await?;
        }
    }

    reporter.finish();

    // Update `refs/<revision>` only after every file in the snapshot has been
    // durably committed, matching `hf-hub`'s snapshot semantics so interrupted
    // pulls never publish a half-downloaded ref.
    if !is_commit_hash(requested_revision) {
        write_repo_ref(client.cache_dir(), spec, requested_revision, &commit_hash).map_err(
            |err| HfDownloadError::DownloadFailed {
                spec: label.clone(),
                detail: format!("failed to update HF cache ref '{requested_revision}': {err}"),
            },
        )?;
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
    download_hf_specs_async_inner(model_spec, drafter_spec, options, None).await
}

async fn download_hf_specs_async_inner(
    model_spec: Option<&HfRepoSpec>,
    drafter_spec: Option<&HfRepoSpec>,
    options: &HfDownloadOptions,
    cancel: Option<Arc<AtomicBool>>,
) -> Result<(Option<PathBuf>, Option<PathBuf>), HfDownloadError> {
    if model_spec.is_none() && drafter_spec.is_none() {
        return Ok((None, None));
    }
    let client = HFClient::new().map_err(|err| HfDownloadError::ClientInit(err.to_string()))?;
    let offline = is_hf_offline();
    let model_dir = match model_spec {
        Some(spec) => {
            Some(download_hf_repo_inner(&client, spec, options, offline, cancel.clone()).await?)
        }
        None => None,
    };
    let drafter_dir = match drafter_spec {
        Some(spec) => Some(download_hf_repo_inner(&client, spec, options, offline, cancel).await?),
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
    let cancel_bridge = Arc::new(AtomicBool::new(false));
    let task_cancel = Arc::clone(&cancel_bridge);
    runtime.spawn(async move {
        let result = download_hf_specs_async_inner(
            model_spec.as_ref(),
            drafter_spec.as_ref(),
            &task_options,
            Some(task_cancel),
        )
        .await;
        let _ = sender.send(result);
    });
    let outcome = loop {
        if cancel.load(Ordering::SeqCst) {
            cancel_bridge.store(true, Ordering::SeqCst);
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
/// on local disk (`config.json`, at least one `.safetensors` file, and every
/// shard referenced by any `*.safetensors.index.json` present).
pub fn resolve_cached_hf_snapshot(spec: &HfRepoSpec) -> Option<PathBuf> {
    let hub_dir = resolve_hf_hub_cache_dir()?;
    resolve_cached_hf_snapshot_in(&hub_dir, spec)
}

fn resolve_cached_hf_snapshot_in(hub_dir: &Path, spec: &HfRepoSpec) -> Option<PathBuf> {
    let repo_dir = repo_cache_dir(hub_dir, spec);
    let snapshots_dir = repo_dir.join("snapshots");
    if !snapshots_dir.is_dir() {
        return None;
    }

    let rev = spec.revision().unwrap_or(DEFAULT_REVISION);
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
        if resolved.join("config.json").is_file()
            && dir_has_safetensors(&resolved)
            && indexed_shards_complete(&resolved)
        {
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
/// and pass `--model <shard-1.gguf> [--ple <engram.gguf>] [--mmproj <mmproj.gguf>]`.
pub fn detect_gguf_only_hf_repo_error(
    spec: &HfRepoSpec,
    repo_files: &[&str],
) -> Option<HfDownloadError> {
    if repo_files.contains(&"config.json") {
        return None;
    }
    let mut backbone_files = Vec::new();
    let mut ple_files = Vec::new();
    let mut mmproj_files = Vec::new();
    for path in repo_files {
        let is_gguf = Path::new(path)
            .extension()
            .and_then(|ext| ext.to_str())
            .is_some_and(|ext| ext.eq_ignore_ascii_case("gguf"));
        if !is_gguf {
            continue;
        }
        let file_name = Path::new(path)
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or(path);
        if blocks::gguf::is_mmproj_filename_hint(file_name) {
            mmproj_files.push((*path).to_string());
        } else if is_ple_filename_hint(&file_name.to_ascii_lowercase()) {
            ple_files.push((*path).to_string());
        } else {
            backbone_files.push((*path).to_string());
        }
    }
    if backbone_files.is_empty() && ple_files.is_empty() && mmproj_files.is_empty() {
        return None;
    }
    backbone_files.sort();
    ple_files.sort();
    mmproj_files.sort();
    Some(HfDownloadError::GgufOnlyRepo {
        spec: spec.to_string(),
        repo_id: spec.repo_id().to_string(),
        gguf_files: backbone_files,
        ple_files,
        mmproj_files,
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

fn dir_has_safetensors(dir: &Path) -> bool {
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

fn indexed_shards_complete(dir: &Path) -> bool {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return false;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
            continue;
        };
        if !name.ends_with(".safetensors.index.json") {
            continue;
        }
        let Ok(raw) = std::fs::read_to_string(&path) else {
            return false;
        };
        let Ok(val) = serde_json::from_str::<serde_json::Value>(&raw) else {
            return false;
        };
        let Some(weight_map) = val.get("weight_map").and_then(|v| v.as_object()) else {
            continue;
        };
        let mut shards: HashSet<&str> = HashSet::new();
        for shard_val in weight_map.values() {
            if let Some(shard) = shard_val.as_str() {
                shards.insert(shard);
            }
        }
        if shards.is_empty() {
            continue;
        }
        for shard in shards {
            if !dir.join(shard).is_file() {
                return false;
            }
        }
    }
    true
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

    let needs_all_top_shards = matches!(top_type, "qwen4_moe" | "minicpm5_moe" | "mistral_large5")
        || matches!(
            text_type,
            "qwen4_moe" | "qwen4_moe_text" | "minicpm5_moe" | "mistral_large5"
        )
        || archs.iter().any(|a| {
            a.contains("Qwen4Moe") || a.contains("MiniCPM5MoE") || a.contains("MistralLarge5")
        });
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

        // MistralLarge5 via `model_type`, `text_config.model_type`, or `architectures`: ALL 3 active top-level shards.
        for cfg in [
            r#"{"model_type": "mistral_large5"}"#,
            r#"{"text_config": {"model_type": "mistral_large5"}}"#,
            r#"{"architectures": ["MistralLarge5ForConditionalGeneration"]}"#,
        ] {
            let shards = select_remote_header_shards(cfg, Some(&index_json), &files);
            assert_eq!(
                shards,
                vec![
                    "model-00001-of-00003.safetensors",
                    "model-00002-of-00003.safetensors",
                    "model-00003-of-00003.safetensors",
                ],
                "mistral_large5 cfg={cfg} must fetch headers for ALL active top-level shards"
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
        assert!(
            !ple_msg.contains("--mmproj"),
            "repos without mmproj files must not include --mmproj hint:\n{ple_msg}"
        );
    }

    #[test]
    fn gguf_only_hf_repo_classifies_mmproj_files_and_shows_mmproj_guidance() {
        let spec = parse_hf_repo_spec("ISTA-DASLab/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF").unwrap();

        let err = detect_gguf_only_hf_repo_error(
            &spec,
            &[
                "README.md",
                "IQ1_M/DeepSeek-V4.1-Flash-1214-IQ1_M-00001-of-00005.gguf",
                "IQ1_M/DeepSeek-V4.1-Flash-1214-IQ1_M-00002-of-00005.gguf",
                "DeepSeek-V4.1-Flash-1214-Engram-IQ4_NL.gguf",
                "mmproj-DeepSeek-V4.1-Flash-1214-BF16.gguf",
                "mmproj-DeepSeek-V4.1-Flash-1214-Q8_0.gguf",
            ],
        )
        .expect("GGUF repo with mmproj must return GgufOnlyRepo");

        match &err {
            HfDownloadError::GgufOnlyRepo {
                gguf_files,
                ple_files,
                mmproj_files,
                ..
            } => {
                assert_eq!(
                    gguf_files,
                    &[
                        "IQ1_M/DeepSeek-V4.1-Flash-1214-IQ1_M-00001-of-00005.gguf",
                        "IQ1_M/DeepSeek-V4.1-Flash-1214-IQ1_M-00002-of-00005.gguf",
                    ]
                );
                assert_eq!(ple_files, &["DeepSeek-V4.1-Flash-1214-Engram-IQ4_NL.gguf"]);
                assert_eq!(
                    mmproj_files,
                    &[
                        "mmproj-DeepSeek-V4.1-Flash-1214-BF16.gguf",
                        "mmproj-DeepSeek-V4.1-Flash-1214-Q8_0.gguf",
                    ]
                );
            }
            other => panic!("unexpected error variant: {other:?}"),
        }

        let msg = err.to_string();
        assert!(
            msg.contains("--include \"mmproj-*.gguf\""),
            "guidance must show mmproj include glob:\n{msg}"
        );
        assert!(
            msg.contains("--mmproj ./mmproj-DeepSeek-V4.1-Flash-1214-BF16.gguf"),
            "guidance must show sample --mmproj flag:\n{msg}"
        );
        assert!(
            msg.contains(
                "--model ./model/IQ1_M/DeepSeek-V4.1-Flash-1214-IQ1_M-00001-of-00005.gguf"
            ),
            "guidance must preserve backbone --model flag:\n{msg}"
        );
        assert!(
            msg.contains("--ple ./DeepSeek-V4.1-Flash-1214-Engram-IQ4_NL.gguf"),
            "guidance must preserve --ple flag:\n{msg}"
        );

        // mmproj-only repo must NEVER classify mmproj as a backbone shard.
        let mmproj_only =
            detect_gguf_only_hf_repo_error(&spec, &["mmproj-DeepSeek-V4.1-Flash-1214-Q8_0.gguf"])
                .expect("mmproj-only repo must return GgufOnlyRepo");
        match &mmproj_only {
            HfDownloadError::GgufOnlyRepo {
                gguf_files,
                ple_files,
                mmproj_files,
                ..
            } => {
                assert!(gguf_files.is_empty());
                assert!(ple_files.is_empty());
                assert_eq!(mmproj_files, &["mmproj-DeepSeek-V4.1-Flash-1214-Q8_0.gguf"]);
            }
            other => panic!("unexpected error variant: {other:?}"),
        }
        let only_msg = mmproj_only.to_string();
        assert!(
            only_msg.contains("<shard-00001-of-NNNNN.gguf>"),
            "mmproj-only repo must not suggest mmproj as --model:\n{only_msg}"
        );
        assert!(
            only_msg.contains("--mmproj ./mmproj-DeepSeek-V4.1-Flash-1214-Q8_0.gguf"),
            "mmproj-only repo must suggest --mmproj:\n{only_msg}"
        );
    }

    fn unique_temp_dir(prefix: &str) -> PathBuf {
        static NEXT_ID: AtomicU64 = AtomicU64::new(0);
        let dir = std::env::temp_dir().join(format!(
            "genie-hub-{prefix}-{}-{}-{}",
            std::process::id(),
            NEXT_ID.fetch_add(1, Ordering::Relaxed),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn plan_snapshot_download_skips_committed_files_and_splits_waves() {
        let dir = unique_temp_dir("plan");
        let snapshot_root = dir.join("snapshots").join("deadbeef");
        std::fs::create_dir_all(&snapshot_root).unwrap();
        let blobs_dir = dir.join("blobs");
        std::fs::create_dir_all(&blobs_dir).unwrap();

        // Two durably committed files (regular file and valid symlink).
        std::fs::write(snapshot_root.join("config.json"), b"{\"ok\":true}").unwrap();
        std::fs::write(blobs_dir.join("etag1"), vec![0u8; 128]).unwrap();
        #[cfg(unix)]
        std::os::unix::fs::symlink(
            blobs_dir.join("etag1"),
            snapshot_root.join("shard-01.safetensors"),
        )
        .unwrap();
        #[cfg(not(unix))]
        std::fs::write(snapshot_root.join("shard-01.safetensors"), vec![0u8; 128]).unwrap();

        // Dangling symlink pointing to a missing blob must be treated as pending.
        #[cfg(unix)]
        std::os::unix::fs::symlink(
            blobs_dir.join("missing-blob"),
            snapshot_root.join("dangling.safetensors"),
        )
        .unwrap();

        let files = vec![
            PlannedRepoFile {
                path: "config.json".to_string(),
                size_bytes: 11,
                is_xet: false,
                expected_etag: None,
            },
            PlannedRepoFile {
                path: "shard-01.safetensors".to_string(),
                size_bytes: 128,
                is_xet: true,
                expected_etag: None,
            },
            PlannedRepoFile {
                path: "tokenizer.json".to_string(),
                size_bytes: 4096,
                is_xet: false,
                expected_etag: None,
            },
            PlannedRepoFile {
                path: "README.md".to_string(),
                size_bytes: 512,
                is_xet: false,
                expected_etag: None,
            },
            PlannedRepoFile {
                path: "shard-03.safetensors".to_string(),
                size_bytes: 2 * XET_XORB_BYTES,
                is_xet: true,
                expected_etag: None,
            },
            PlannedRepoFile {
                path: "shard-02.safetensors".to_string(),
                size_bytes: XET_XORB_BYTES,
                is_xet: true,
                expected_etag: None,
            },
            PlannedRepoFile {
                path: "dangling.safetensors".to_string(),
                size_bytes: XET_XORB_BYTES + 1024,
                is_xet: false,
                expected_etag: None,
            },
        ];

        let plan = plan_snapshot_download(&snapshot_root, &files);
        assert_eq!(plan.total_files, 7);
        assert_eq!(plan.cached_files.len(), 2);
        assert_eq!(plan.cached_bytes, 11 + 128);
        assert_eq!(
            plan.pending_small
                .iter()
                .map(|f| f.path.as_str())
                .collect::<Vec<_>>(),
            vec!["README.md", "tokenizer.json"]
        );
        assert_eq!(
            plan.pending_large_xet
                .iter()
                .map(|f| f.path.as_str())
                .collect::<Vec<_>>(),
            vec!["shard-02.safetensors", "shard-03.safetensors"]
        );
        assert_eq!(
            plan.pending_large_http
                .iter()
                .map(|f| f.path.as_str())
                .collect::<Vec<_>>(),
            vec!["dangling.safetensors"]
        );
        assert_eq!(plan.total_bytes, plan.cached_bytes + plan.pending_bytes);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn progress_reporter_resumed_snapshot_tracks_cached_and_session_rate_independently() {
        use hf_hub::progress::FileProgress;

        let observed: Arc<Mutex<Vec<(String, bool)>>> = Arc::new(Mutex::new(Vec::new()));
        let observed_cb = Arc::clone(&observed);
        let options = HfDownloadOptions {
            log_model: Some("nemochonk".to_string()),
            on_progress: Some(Arc::new(move |line: &str, in_place: bool| {
                observed_cb
                    .lock()
                    .unwrap()
                    .push((line.to_string(), in_place));
            })),
        };
        let reporter = Arc::new(HfProgressReporter::with_tty_and_options(
            "mlx-community/NemoChonk".to_string(),
            None,
            false,
            &options,
        ));

        let gib = 1024 * 1024 * 1024u64;
        let cached_files: Vec<PlannedRepoFile> = (1..=18)
            .map(|idx| PlannedRepoFile {
                path: format!("model-{idx:05}-of-00024.safetensors"),
                size_bytes: 2 * gib,
                is_xet: true,
                expected_etag: None,
            })
            .collect();
        let pending_large_xet: Vec<PlannedRepoFile> = (19..=24)
            .map(|idx| PlannedRepoFile {
                path: format!("model-{idx:05}-of-00024.safetensors"),
                size_bytes: 3 * gib,
                is_xet: true,
                expected_etag: None,
            })
            .collect();
        let cached_bytes = 18 * 2 * gib;
        let pending_bytes = 6 * 3 * gib;
        let total_bytes = cached_bytes + pending_bytes;

        let plan = SnapshotDownloadPlan {
            total_files: 24,
            total_bytes,
            cached_files,
            cached_bytes,
            pending_small: Vec::new(),
            pending_large_xet,
            pending_large_http: Vec::new(),
            pending_bytes,
        };
        reporter.begin_snapshot(&plan);

        // Immediately after begin_snapshot, state reflects 18/24 cached files (36 GiB / 54 GiB)
        // with no bogus transfer speed derived from cached bytes.
        {
            let guard = reporter.state.lock().unwrap();
            let snap = guard.snapshot(24, guard.started_at + Duration::from_secs(5));
            assert_eq!(snap.completed_files, 18);
            assert_eq!(snap.total_files, 24);
            assert_eq!(snap.completed_bytes, cached_bytes);
            assert_eq!(snap.total_bytes, total_bytes);
            assert_eq!(
                snap.rate_bps, None,
                "cached bytes must not produce a fake transfer rate before session bytes move"
            );
        }

        // Feed per-file Xet events for shard 19 through FileProgressBridge.
        let shard19 = "model-00019-of-00024.safetensors".to_string();
        let bridge = FileProgressBridge::new(Arc::clone(&reporter), shard19.clone());
        bridge.on_progress(&ProgressEvent::Download(DownloadEvent::Start {
            total_files: 1,
            total_bytes: 3 * gib,
        }));
        let mib = 1024 * 1024u64;
        bridge.on_progress(&ProgressEvent::Download(DownloadEvent::AggregateProgress {
            bytes_completed: 500 * mib,
            total_bytes: 3 * gib,
            bytes_per_sec: None,
        }));
        // Per-file Progress event for the same shard must never double-count.
        bridge.on_progress(&ProgressEvent::Download(DownloadEvent::Progress {
            files: vec![FileProgress {
                filename: shard19.clone(),
                bytes_completed: 500 * mib,
                total_bytes: 3 * gib,
                status: FileStatus::InProgress,
            }],
        }));

        {
            let guard = reporter.state.lock().unwrap();
            let snap = guard.snapshot(24, guard.started_at + Duration::from_secs(5));
            assert_eq!(
                snap.completed_files, 18,
                "file count must remain 18 until shard 19 is durably committed"
            );
            assert_eq!(snap.completed_bytes, cached_bytes + 500 * mib);
            let rate = snap.rate_bps.expect("session rate should be computed");
            let expected_rate = (500 * mib) as f64 / 5.0;
            assert!(
                (rate - expected_rate).abs() < 1.0,
                "fallback rate {rate} must reflect session bytes only (expected {expected_rate})"
            );
        }

        // Durable commit increments completed_files to 19 and forces a progress line for large shards.
        reporter.mark_file_complete(&shard19, 3 * gib);
        {
            let guard = reporter.state.lock().unwrap();
            let snap = guard.snapshot(24, guard.started_at + Duration::from_secs(30));
            assert_eq!(snap.completed_files, 19);
            assert_eq!(snap.completed_bytes, cached_bytes + 3 * gib);
        }

        // Pure blob-hit on shard 20 (zero network transfer events) counts toward resumed_bytes
        // so fallback rate does not spike artificially.
        reporter.mark_file_complete("model-00020-of-00024.safetensors", 3 * gib);
        {
            let guard = reporter.state.lock().unwrap();
            assert_eq!(guard.resumed_bytes, cached_bytes + 3 * gib);
            let snap = guard.snapshot(24, guard.started_at + Duration::from_secs(30));
            assert_eq!(snap.completed_files, 20);
            assert_eq!(snap.completed_bytes, cached_bytes + 6 * gib);
            let rate = snap
                .rate_bps
                .expect("rate remains based on shard 19 transfer");
            let expected_rate = (3 * gib) as f64 / 30.0;
            assert!((rate - expected_rate).abs() < 1.0);
        }

        let events = observed.lock().unwrap();
        assert!(
            events[0]
                .0
                .contains("resuming mlx-community/NemoChonk (18/24 files cached"),
            "expected resume header, got: {:?}",
            events[0]
        );
        assert!(
            events.iter().any(|(line, in_place)| *in_place
                && line.contains("(19/24 files)")
                && line.contains("39.00 GiB/54.00 GiB")),
            "expected durable shard-19 progress update, got: {events:?}"
        );
    }

    #[test]
    fn progress_reporter_fully_cached_plan_does_not_emit_download_complete() {
        let observed: Arc<Mutex<Vec<(String, bool)>>> = Arc::new(Mutex::new(Vec::new()));
        let observed_cb = Arc::clone(&observed);
        let options = HfDownloadOptions {
            log_model: None,
            on_progress: Some(Arc::new(move |line: &str, in_place: bool| {
                observed_cb
                    .lock()
                    .unwrap()
                    .push((line.to_string(), in_place));
            })),
        };
        let reporter = HfProgressReporter::with_tty_and_options(
            "owner/cached-repo".to_string(),
            None,
            false,
            &options,
        );
        let plan = SnapshotDownloadPlan {
            total_files: 3,
            total_bytes: 10_000,
            cached_files: vec![
                PlannedRepoFile {
                    path: "config.json".to_string(),
                    size_bytes: 1_000,
                    is_xet: false,
                    expected_etag: None,
                },
                PlannedRepoFile {
                    path: "a.safetensors".to_string(),
                    size_bytes: 4_000,
                    is_xet: true,
                    expected_etag: None,
                },
                PlannedRepoFile {
                    path: "b.safetensors".to_string(),
                    size_bytes: 5_000,
                    is_xet: true,
                    expected_etag: None,
                },
            ],
            cached_bytes: 10_000,
            pending_small: Vec::new(),
            pending_large_xet: Vec::new(),
            pending_large_http: Vec::new(),
            pending_bytes: 0,
        };
        reporter.begin_snapshot(&plan);
        reporter.finish();

        let events = observed.lock().unwrap();
        assert_eq!(events.len(), 1);
        assert!(events[0]
            .0
            .contains("using cached Hugging Face snapshot for owner/cached-repo (3 files)"));
    }

    #[test]
    fn progress_reporter_disk_probe_handles_stale_incomplete_truncation() {
        let blobs_dir = unique_temp_dir("disk-probe");
        // 10 KiB already committed + 4 KiB stale `.incomplete` from an interrupted earlier run.
        std::fs::write(blobs_dir.join("etag_committed"), vec![1u8; 10_240]).unwrap();
        std::fs::write(blobs_dir.join("etag_pending.incomplete"), vec![2u8; 4_096]).unwrap();

        let reporter = HfProgressReporter::with_tty(
            "owner/resumed".to_string(),
            Some(blobs_dir.clone()),
            false,
        );
        let plan = SnapshotDownloadPlan {
            total_files: 2,
            total_bytes: 20_480,
            cached_files: vec![PlannedRepoFile {
                path: "shard-1.safetensors".to_string(),
                size_bytes: 10_240,
                is_xet: true,
                expected_etag: None,
            }],
            cached_bytes: 10_240,
            pending_small: vec![PlannedRepoFile {
                path: "shard-2.safetensors".to_string(),
                size_bytes: 10_240,
                is_xet: true,
                expected_etag: None,
            }],
            pending_large_xet: Vec::new(),
            pending_large_http: Vec::new(),
            pending_bytes: 10_240,
        };
        reporter.begin_snapshot(&plan);

        // Xet truncates the stale 4 KiB `.incomplete` back to 0 B when reopening shard 2.
        std::fs::write(blobs_dir.join("etag_pending.incomplete"), b"").unwrap();
        let t1 = Instant::now() + Duration::from_secs(2);
        {
            let mut guard = reporter.state.lock().unwrap();
            reporter.refresh_disk_progress_locked(&mut guard, t1);
            assert_eq!(guard.initial_blobs_bytes, 10_240);
            assert_eq!(guard.disk_delta_bytes, 0);
            let snap = guard.snapshot(2, t1);
            assert_eq!(snap.completed_bytes, 10_240);
        }

        // Now shard 2 writes 6 KiB into the truncated `.incomplete` file.
        std::fs::write(blobs_dir.join("etag_pending.incomplete"), vec![3u8; 6_144]).unwrap();
        let t2 = t1 + Duration::from_secs(2);
        {
            let mut guard = reporter.state.lock().unwrap();
            reporter.refresh_disk_progress_locked(&mut guard, t2);
            assert_eq!(guard.disk_delta_bytes, 6_144);
            let snap = guard.snapshot(2, t2);
            assert_eq!(snap.completed_bytes, 10_240 + 6_144);
        }

        let _ = std::fs::remove_dir_all(&blobs_dir);
    }

    #[test]
    fn resolve_cached_hf_snapshot_rejects_partial_sharded_snapshot_until_all_shards_exist() {
        let hub_dir = unique_temp_dir("cached-snapshot");
        let spec = parse_hf_repo_spec("owner/sharded-model").unwrap();
        let sha = "0123456789abcdef0123456789abcdef01234567";
        let snap_dir = repo_snapshot_dir(&hub_dir, &spec, sha);
        std::fs::create_dir_all(&snap_dir).unwrap();
        write_repo_ref(&hub_dir, &spec, "main", sha).unwrap();

        std::fs::write(snap_dir.join("config.json"), b"{}").unwrap();
        std::fs::write(
            snap_dir.join("model.safetensors.index.json"),
            r#"{"weight_map":{"a":"model-00001-of-00002.safetensors","b":"model-00002-of-00002.safetensors"}}"#,
        )
        .unwrap();
        std::fs::write(snap_dir.join("model-00001-of-00002.safetensors"), b"shard1").unwrap();

        assert_eq!(
            resolve_cached_hf_snapshot_in(&hub_dir, &spec),
            None,
            "partial sharded snapshot missing shard 2 must not be treated as complete"
        );

        std::fs::write(snap_dir.join("model-00002-of-00002.safetensors"), b"shard2").unwrap();
        assert_eq!(
            resolve_cached_hf_snapshot_in(&hub_dir, &spec),
            Some(snap_dir)
        );

        let _ = std::fs::remove_dir_all(&hub_dir);
    }

    #[test]
    fn resolve_offline_snapshot_dir_handles_refs_sha_subdirs_and_missing_cache() {
        let hub_dir = unique_temp_dir("offline");
        let sha = "abcdef0123456789abcdef0123456789abcdef01";

        let main_spec = parse_hf_repo_spec("owner/model").unwrap();
        let pr_spec = parse_hf_repo_spec("owner/model@refs/pr/7").unwrap();
        let sha_spec = parse_hf_repo_spec(&format!("owner/model@{sha}")).unwrap();
        let subdir_spec = parse_hf_repo_spec("owner/model/q4").unwrap();
        let missing_subdir_spec = parse_hf_repo_spec("owner/model/q8").unwrap();

        // Missing ref fails cleanly.
        assert!(matches!(
            resolve_offline_snapshot_dir(&hub_dir, &main_spec),
            Err(HfDownloadError::DownloadFailed { .. })
        ));

        // Populate snapshot + subdir + refs.
        let snap_dir = repo_snapshot_dir(&hub_dir, &main_spec, sha);
        std::fs::create_dir_all(snap_dir.join("q4")).unwrap();
        write_repo_ref(&hub_dir, &main_spec, "main", sha).unwrap();
        write_repo_ref(&hub_dir, &pr_spec, "refs/pr/7", sha).unwrap();

        assert_eq!(
            resolve_offline_snapshot_dir(&hub_dir, &main_spec).unwrap(),
            snap_dir
        );
        assert_eq!(
            resolve_offline_snapshot_dir(&hub_dir, &pr_spec).unwrap(),
            snap_dir
        );
        assert_eq!(
            resolve_offline_snapshot_dir(&hub_dir, &sha_spec).unwrap(),
            snap_dir
        );
        assert_eq!(
            resolve_offline_snapshot_dir(&hub_dir, &subdir_spec).unwrap(),
            snap_dir.join("q4")
        );
        assert_eq!(
            resolve_offline_snapshot_dir(&hub_dir, &missing_subdir_spec),
            Err(HfDownloadError::EmptySubdir {
                spec: "owner/model/q8".to_string(),
                subdir: "q8".to_string(),
            })
        );

        let _ = std::fs::remove_dir_all(&hub_dir);
    }

    struct MockHubFile {
        etag: String,
        body: Vec<u8>,
        xet_hash: Option<String>,
    }

    impl MockHubFile {
        fn http(etag: &str, body: Vec<u8>) -> Self {
            Self {
                etag: etag.to_string(),
                body,
                xet_hash: None,
            }
        }

        fn xet(etag: &str, xet_hash: &str, body: Vec<u8>) -> Self {
            Self {
                etag: etag.to_string(),
                body,
                xet_hash: Some(xet_hash.to_string()),
            }
        }
    }

    struct MockHubState {
        repo_id: String,
        commit_sha: String,
        files: HashMap<String, MockHubFile>,
        fail_get_paths: Mutex<HashSet<String>>,
        truncate_get_paths: Mutex<HashSet<String>>,
        stall_get_remaining: Mutex<HashMap<String, usize>>,
        stall_xet_token_remaining: Mutex<usize>,
        wait_for_path_before_get: Mutex<HashMap<String, PathBuf>>,
        cancel_after_get: Mutex<Option<(String, Arc<AtomicBool>)>>,
        requests: Mutex<Vec<(String, String)>>,
        range_requests: Mutex<Vec<(String, String)>>,
        mirror_head_redirect_paths: Mutex<HashSet<String>>,
    }

    struct MockHfHubServer {
        endpoint: String,
        state: Arc<MockHubState>,
        stop: Arc<AtomicBool>,
        addr: std::net::SocketAddr,
        join: Option<std::thread::JoinHandle<()>>,
    }

    impl MockHfHubServer {
        fn start(repo_id: &str, commit_sha: &str, files: HashMap<String, MockHubFile>) -> Self {
            let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
            let addr = listener.local_addr().unwrap();
            let state = Arc::new(MockHubState {
                repo_id: repo_id.to_string(),
                commit_sha: commit_sha.to_string(),
                files,
                fail_get_paths: Mutex::new(HashSet::new()),
                truncate_get_paths: Mutex::new(HashSet::new()),
                stall_get_remaining: Mutex::new(HashMap::new()),
                stall_xet_token_remaining: Mutex::new(0),
                wait_for_path_before_get: Mutex::new(HashMap::new()),
                cancel_after_get: Mutex::new(None),
                requests: Mutex::new(Vec::new()),
                range_requests: Mutex::new(Vec::new()),
                mirror_head_redirect_paths: Mutex::new(HashSet::new()),
            });
            let stop = Arc::new(AtomicBool::new(false));
            let thread_state = Arc::clone(&state);
            let thread_stop = Arc::clone(&stop);
            let join = std::thread::spawn(move || {
                for incoming in listener.incoming() {
                    if thread_stop.load(Ordering::SeqCst) {
                        break;
                    }
                    let Ok(stream) = incoming else {
                        continue;
                    };
                    let conn_state = Arc::clone(&thread_state);
                    let conn_stop = Arc::clone(&thread_stop);
                    std::thread::spawn(move || {
                        handle_mock_hub_connection(stream, &conn_state, &conn_stop);
                    });
                }
            });
            Self {
                endpoint: format!("http://{addr}"),
                state,
                stop,
                addr,
                join: Some(join),
            }
        }

        fn recorded_requests(&self) -> Vec<(String, String)> {
            self.state.requests.lock().unwrap().clone()
        }

        fn recorded_range_requests(&self) -> Vec<(String, String)> {
            self.state.range_requests.lock().unwrap().clone()
        }

        fn clear_requests(&self) {
            self.state.requests.lock().unwrap().clear();
            self.state.range_requests.lock().unwrap().clear();
        }
    }

    impl Drop for MockHfHubServer {
        fn drop(&mut self) {
            self.stop.store(true, Ordering::SeqCst);
            let _ = std::net::TcpStream::connect(self.addr);
            if let Some(handle) = self.join.take() {
                let _ = handle.join();
            }
        }
    }

    fn wait_while_stalled(stop: &AtomicBool, max_wait: Duration) {
        let deadline = Instant::now() + max_wait;
        while !stop.load(Ordering::SeqCst) && Instant::now() < deadline {
            std::thread::sleep(Duration::from_millis(20));
        }
    }

    fn handle_mock_hub_connection(
        mut stream: std::net::TcpStream,
        state: &MockHubState,
        stop: &AtomicBool,
    ) {
        use std::io::Read;

        let _ = stream.set_read_timeout(Some(Duration::from_secs(5)));
        let mut buf = Vec::new();
        let mut tmp = [0u8; 4096];
        let header_end = loop {
            match stream.read(&mut tmp) {
                Ok(0) | Err(_) => return,
                Ok(n) => {
                    buf.extend_from_slice(&tmp[..n]);
                    if let Some(pos) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
                        break pos + 4;
                    }
                }
            }
        };
        let header_text = String::from_utf8_lossy(&buf[..header_end]).into_owned();
        let mut lines = header_text.lines();
        let Some(request_line) = lines.next() else {
            return;
        };
        let mut parts = request_line.split_whitespace();
        let method = parts.next().unwrap_or("").to_string();
        let raw_target = parts.next().unwrap_or("").to_string();
        let target_path = raw_target
            .split('?')
            .next()
            .unwrap_or(&raw_target)
            .to_string();

        let mut content_length = 0usize;
        let mut range_header: Option<String> = None;
        let mut host_header: Option<String> = None;
        for line in lines {
            if let Some((k, v)) = line.split_once(':') {
                if k.trim().eq_ignore_ascii_case("content-length") {
                    content_length = v.trim().parse().unwrap_or(0);
                } else if k.trim().eq_ignore_ascii_case("range") {
                    range_header = Some(v.trim().to_string());
                } else if k.trim().eq_ignore_ascii_case("host") {
                    host_header = Some(v.trim().to_string());
                }
            }
        }
        while buf.len() < header_end + content_length {
            match stream.read(&mut tmp) {
                Ok(0) | Err(_) => break,
                Ok(n) => buf.extend_from_slice(&tmp[..n]),
            }
        }
        let req_body = &buf[header_end..(header_end + content_length).min(buf.len())];

        state
            .requests
            .lock()
            .unwrap()
            .push((method.clone(), target_path.clone()));

        let api_prefix = format!("/api/models/{}", state.repo_id);
        let resolve_prefix = format!("/{}/resolve/", state.repo_id);

        if method == "GET" && target_path.starts_with(&format!("{api_prefix}/xet-read-token/")) {
            let should_stall = {
                let mut rem = state.stall_xet_token_remaining.lock().unwrap();
                if *rem > 0 {
                    *rem -= 1;
                    true
                } else {
                    false
                }
            };
            if should_stall {
                wait_while_stalled(stop, Duration::from_secs(60));
                return;
            }
            let resp =
                "HTTP/1.1 503 Service Unavailable\r\nContent-Length: 15\r\nConnection: close\r\n\r\nxet unavailable";
            let _ = stream.write_all(resp.as_bytes());
            return;
        }

        if method == "GET"
            && (target_path == api_prefix
                || target_path.starts_with(&format!("{api_prefix}/revision/")))
        {
            let mut siblings: Vec<serde_json::Value> = state
                .files
                .keys()
                .map(|path| serde_json::json!({ "rfilename": path }))
                .collect();
            siblings.sort_by(|a, b| a["rfilename"].as_str().cmp(&b["rfilename"].as_str()));
            let payload = serde_json::json!({
                "id": state.repo_id,
                "sha": state.commit_sha,
                "siblings": siblings,
            })
            .to_string();
            let resp = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                payload.len(),
                payload
            );
            let _ = stream.write_all(resp.as_bytes());
            return;
        }

        if method == "POST" && target_path.starts_with(&format!("{api_prefix}/paths-info/")) {
            let parsed = serde_json::from_slice::<serde_json::Value>(req_body).ok();
            let req_paths: Vec<String> = parsed
                .as_ref()
                .and_then(|v| v.get("paths"))
                .and_then(|v| v.as_array())
                .map(|arr| {
                    arr.iter()
                        .filter_map(|v| v.as_str().map(str::to_string))
                        .collect()
                })
                .unwrap_or_default();
            let entries: Vec<serde_json::Value> = req_paths
                .iter()
                .filter_map(|p| {
                    let f = state.files.get(p)?;
                    let mut obj = serde_json::json!({
                        "type": "file",
                        "oid": f.etag,
                        "size": f.body.len() as u64,
                        "path": p,
                    });
                    if let Some(ref xh) = f.xet_hash {
                        obj["xetHash"] = serde_json::Value::String(xh.clone());
                    }
                    Some(obj)
                })
                .collect();
            let payload = serde_json::to_string(&entries).unwrap();
            let resp = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                payload.len(),
                payload
            );
            let _ = stream.write_all(resp.as_bytes());
            return;
        }

        if let Some(rest) = target_path.strip_prefix(&resolve_prefix) {
            if let Some((_rev, filename)) = rest.split_once('/') {
                if let Some(file) = state.files.get(filename) {
                    if method == "HEAD" {
                        // Mirror-mode HEAD: mirrors such as hf-mirror.com answer
                        // resolve HEADs with an absolute redirect carrying no
                        // linked-metadata headers. GETs are served directly so
                        // the redirect-following download client still works.
                        if state
                            .mirror_head_redirect_paths
                            .lock()
                            .unwrap()
                            .contains(filename)
                        {
                            let host = host_header.as_deref().unwrap_or("127.0.0.1");
                            let resp = format!(
                                "HTTP/1.1 308 Permanent Redirect\r\nLocation: http://{host}{target_path}\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
                            );
                            let _ = stream.write_all(resp.as_bytes());
                            return;
                        }
                        let xet_hdr = file
                            .xet_hash
                            .as_deref()
                            .map(|h| format!("X-Xet-Hash: {h}\r\n"))
                            .unwrap_or_default();
                        let resp = format!(
                            "HTTP/1.1 200 OK\r\nETag: \"{}\"\r\nX-Repo-Commit: {}\r\n{xet_hdr}Content-Length: {}\r\nConnection: close\r\n\r\n",
                            file.etag,
                            state.commit_sha,
                            file.body.len()
                        );
                        let _ = stream.write_all(resp.as_bytes());
                        return;
                    }
                    if method == "GET" {
                        if let Some(ref range) = range_header {
                            state
                                .range_requests
                                .lock()
                                .unwrap()
                                .push((filename.to_string(), range.clone()));
                        }
                        let wait_path = state
                            .wait_for_path_before_get
                            .lock()
                            .unwrap()
                            .get(filename)
                            .cloned();
                        if let Some(path) = wait_path {
                            let deadline = Instant::now() + Duration::from_secs(5);
                            while !path.exists() && Instant::now() < deadline {
                                std::thread::sleep(Duration::from_millis(10));
                            }
                        }
                        if state.fail_get_paths.lock().unwrap().contains(filename) {
                            let resp = "HTTP/1.1 500 Internal Server Error\r\nContent-Length: 4\r\nConnection: close\r\n\r\nfail";
                            let _ = stream.write_all(resp.as_bytes());
                            return;
                        }
                        let should_stall = {
                            let mut map = state.stall_get_remaining.lock().unwrap();
                            if let Some(rem) = map.get_mut(filename) {
                                if *rem > 0 {
                                    *rem -= 1;
                                    true
                                } else {
                                    false
                                }
                            } else {
                                false
                            }
                        };
                        let range_start = range_header
                            .as_deref()
                            .and_then(|r| r.strip_prefix("bytes="))
                            .and_then(|r| r.strip_suffix('-'))
                            .and_then(|n| n.parse::<usize>().ok());
                        let (start_offset, status_line, range_resp_hdr) = match range_start {
                            Some(start) if start < file.body.len() => (
                                start,
                                "HTTP/1.1 206 Partial Content",
                                format!(
                                    "Content-Range: bytes {}-{}/{}\r\n",
                                    start,
                                    file.body.len() - 1,
                                    file.body.len()
                                ),
                            ),
                            _ => (0, "HTTP/1.1 200 OK", String::new()),
                        };
                        let slice = &file.body[start_offset..];
                        if should_stall {
                            let header = format!(
                                "{status_line}\r\nETag: \"{}\"\r\nX-Repo-Commit: {}\r\n{range_resp_hdr}Content-Length: {}\r\nConnection: close\r\n\r\n",
                                file.etag,
                                state.commit_sha,
                                slice.len()
                            );
                            let _ = stream.write_all(header.as_bytes());
                            let prefix_len = (slice.len() / 2).max(1).min(slice.len());
                            let _ = stream.write_all(&slice[..prefix_len]);
                            let _ = stream.flush();
                            wait_while_stalled(stop, Duration::from_secs(60));
                            return;
                        }
                        if state.truncate_get_paths.lock().unwrap().contains(filename) {
                            // Simulate an interrupted mid-stream transfer: advertise full
                            // Content-Length, send only a partial prefix, then drop TCP.
                            let header = format!(
                                "{status_line}\r\nETag: \"{}\"\r\nX-Repo-Commit: {}\r\n{range_resp_hdr}Content-Length: {}\r\nConnection: close\r\n\r\n",
                                file.etag,
                                state.commit_sha,
                                slice.len()
                            );
                            let _ = stream.write_all(header.as_bytes());
                            let prefix_len = (slice.len() / 4).max(1);
                            let _ = stream.write_all(&slice[..prefix_len]);
                            let _ = stream.flush();
                            return;
                        }
                        let header = format!(
                            "{status_line}\r\nETag: \"{}\"\r\nX-Repo-Commit: {}\r\n{range_resp_hdr}Content-Length: {}\r\nConnection: close\r\n\r\n",
                            file.etag,
                            state.commit_sha,
                            slice.len()
                        );
                        let _ = stream.write_all(header.as_bytes());
                        let _ = stream.write_all(slice);
                        let _ = stream.flush();
                        let cancel_trigger = state.cancel_after_get.lock().unwrap().clone();
                        if let Some((trigger_file, flag)) = cancel_trigger {
                            if trigger_file == filename {
                                flag.store(true, Ordering::SeqCst);
                            }
                        }
                        return;
                    }
                }
            }
        }

        let resp =
            "HTTP/1.1 404 Not Found\r\nContent-Length: 9\r\nConnection: close\r\n\r\nnot found";
        let _ = stream.write_all(resp.as_bytes());
    }

    #[tokio::test]
    async fn mock_hub_per_file_commit_and_resume_skips_completed_shards() {
        let sha = "1111111111111111111111111111111111111111";
        let mut files = HashMap::new();
        files.insert(
            "config.json".to_string(),
            MockHubFile::http("etag_cfg", br#"{"model_type":"demo"}"#.to_vec()),
        );
        files.insert(
            "model.safetensors.index.json".to_string(),
            MockHubFile::http(
                "etag_idx",
                br#"{"weight_map":{"w1":"shard-1.safetensors","w2":"shard-2.safetensors"}}"#
                    .to_vec(),
            ),
        );
        files.insert(
            "shard-1.safetensors".to_string(),
            MockHubFile::http("etag_shard1", vec![0xA1; 2048]),
        );
        files.insert(
            "shard-2.safetensors".to_string(),
            MockHubFile::http("etag_shard2", vec![0xB2; 4096]),
        );

        let server = MockHfHubServer::start("owner/resumable", sha, files);
        let cache_dir = unique_temp_dir("mock-resume");
        let spec = parse_hf_repo_spec("owner/resumable").unwrap();
        let snap_dir = repo_snapshot_dir(&cache_dir, &spec, sha);

        // Wait until shard-1 is durably committed, then drop shard-2 mid-stream on attempt #1.
        server
            .state
            .wait_for_path_before_get
            .lock()
            .unwrap()
            .insert(
                "shard-2.safetensors".to_string(),
                snap_dir.join("shard-1.safetensors"),
            );
        server
            .state
            .truncate_get_paths
            .lock()
            .unwrap()
            .insert("shard-2.safetensors".to_string());

        let client = HFClient::builder()
            .endpoint(&server.endpoint)
            .cache_dir(&cache_dir)
            .retry_max_attempts(0)
            .build()
            .unwrap();

        let err =
            download_hf_repo_inner(&client, &spec, &HfDownloadOptions::default(), false, None)
                .await
                .expect_err("attempt #1 must fail on mid-stream truncated shard-2");
        assert!(matches!(err, HfDownloadError::DownloadFailed { .. }));

        // Verify completed files are ALREADY committed in blobs/ + snapshots/ (never stuck as .incomplete),
        // while only the interrupted shard-2 remains `.incomplete` (not committed).
        let blobs_dir = repo_blobs_dir_in(&cache_dir, &spec);
        assert!(blobs_dir.join("etag_shard1").is_file());
        assert!(!blobs_dir.join("etag_shard1.incomplete").exists());
        assert!(snap_dir.join("shard-1.safetensors").is_file());
        assert_eq!(
            std::fs::read(snap_dir.join("shard-1.safetensors")).unwrap(),
            vec![0xA1; 2048]
        );
        assert!(!snap_dir.join("shard-2.safetensors").exists());
        assert!(blobs_dir.join("etag_shard2.incomplete").is_file());
        // Incomplete snapshot must NOT have published refs/main or pass resolve_cached_hf_snapshot_in.
        assert!(!repo_ref_path(&cache_dir, &spec, "main").exists());
        assert_eq!(resolve_cached_hf_snapshot_in(&cache_dir, &spec), None);

        // Attempt #2: even an HTTP 500 error body on GET (which `hf-hub`'s non-Xet GET
        // does not reject on status) must be caught by our size check and purged.
        server.state.truncate_get_paths.lock().unwrap().clear();
        server
            .state
            .wait_for_path_before_get
            .lock()
            .unwrap()
            .clear();
        server
            .state
            .fail_get_paths
            .lock()
            .unwrap()
            .insert("shard-2.safetensors".to_string());
        let err =
            download_hf_repo_inner(&client, &spec, &HfDownloadOptions::default(), false, None)
                .await
                .expect_err("attempt #2 must reject 4-byte HTTP 500 body for 4096-byte shard-2");
        assert!(matches!(err, HfDownloadError::DownloadFailed { .. }));
        assert!(!snap_dir.join("shard-2.safetensors").exists());
        assert!(!blobs_dir.join("etag_shard2").exists());

        // Attempt #3: clear fault injection and resume cleanly.
        server.state.fail_get_paths.lock().unwrap().clear();
        server.clear_requests();

        let observed: Arc<Mutex<Vec<(String, bool)>>> = Arc::new(Mutex::new(Vec::new()));
        let observed_cb = Arc::clone(&observed);
        let options = HfDownloadOptions {
            log_model: Some("resumable".to_string()),
            on_progress: Some(Arc::new(move |line: &str, in_place: bool| {
                observed_cb
                    .lock()
                    .unwrap()
                    .push((line.to_string(), in_place));
            })),
        };

        let resolved = download_hf_repo_inner(&client, &spec, &options, false, None)
            .await
            .expect("attempt #2 must resume and succeed");
        assert_eq!(resolved, snap_dir);

        // Verify ZERO requests were sent for shard-1 (or any already-committed file).
        let reqs = server.recorded_requests();
        assert!(
            !reqs
                .iter()
                .any(|(_, p)| p.ends_with("/shard-1.safetensors")),
            "already-committed shard-1 must not be requested again on resume: {reqs:?}"
        );
        assert!(
            reqs.iter()
                .any(|(m, p)| m == "GET" && p.ends_with("/shard-2.safetensors")),
            "missing shard-2 must be fetched on resume: {reqs:?}"
        );

        // Verify refs/main is now written, all files match, and offline resolution works with 0 requests.
        assert_eq!(
            std::fs::read_to_string(repo_ref_path(&cache_dir, &spec, "main"))
                .unwrap()
                .trim(),
            sha
        );
        assert_eq!(
            std::fs::read(snap_dir.join("shard-2.safetensors")).unwrap(),
            vec![0xB2; 4096]
        );
        assert_eq!(
            resolve_cached_hf_snapshot_in(&cache_dir, &spec),
            Some(snap_dir.clone())
        );

        let events = observed.lock().unwrap().clone();
        assert!(
            events
                .iter()
                .any(|(line, _)| line.contains("resuming owner/resumable")
                    && line.contains("/4 files cached")),
            "expected resume progress log, got: {events:?}"
        );
        assert!(
            events
                .iter()
                .any(|(line, _)| line.contains("download complete")),
            "expected final completion log, got: {events:?}"
        );

        server.clear_requests();
        let offline_dir =
            download_hf_repo_inner(&client, &spec, &HfDownloadOptions::default(), true, None)
                .await
                .expect("offline resolution must succeed after completion");
        assert_eq!(offline_dir, snap_dir);
        assert!(
            server.recorded_requests().is_empty(),
            "offline mode must make zero network requests"
        );

        let _ = std::fs::remove_dir_all(&cache_dir);
    }

    #[tokio::test]
    async fn mock_hub_subdir_filtering_empty_subdir_and_revisions() {
        let sha = "2222222222222222222222222222222222222222";
        let mut files = HashMap::new();
        files.insert(
            "q4/config.json".to_string(),
            MockHubFile::http("etag_q4_cfg", b"{}".to_vec()),
        );
        files.insert(
            "q4/model.safetensors".to_string(),
            MockHubFile::http("etag_q4_w", vec![0x44; 512]),
        );
        files.insert(
            "q5/model.safetensors".to_string(),
            MockHubFile::http("etag_q5_w", vec![0x55; 512]),
        );

        let server = MockHfHubServer::start("owner/multi", sha, files);
        let cache_dir = unique_temp_dir("mock-subdir");
        let client = HFClient::builder()
            .endpoint(&server.endpoint)
            .cache_dir(&cache_dir)
            .retry_max_attempts(0)
            .build()
            .unwrap();

        // 1. Subdir with named revision `@v2` downloads only q4/* and writes refs/v2.
        let q4_spec = parse_hf_repo_spec("owner/multi/q4@v2").unwrap();
        let q4_dir = download_hf_repo_inner(
            &client,
            &q4_spec,
            &HfDownloadOptions::default(),
            false,
            None,
        )
        .await
        .unwrap();
        assert_eq!(
            q4_dir,
            repo_snapshot_dir(&cache_dir, &q4_spec, sha).join("q4")
        );
        assert!(q4_dir.join("config.json").is_file());
        assert!(q4_dir.join("model.safetensors").is_file());
        assert!(!repo_snapshot_dir(&cache_dir, &q4_spec, sha)
            .join("q5")
            .exists());
        assert_eq!(
            std::fs::read_to_string(repo_ref_path(&cache_dir, &q4_spec, "v2"))
                .unwrap()
                .trim(),
            sha
        );

        // 2. Non-existent subdir returns EmptySubdir.
        let empty_spec = parse_hf_repo_spec("owner/multi/missing@v2").unwrap();
        let err = download_hf_repo_inner(
            &client,
            &empty_spec,
            &HfDownloadOptions::default(),
            false,
            None,
        )
        .await
        .expect_err("missing subdir must return EmptySubdir");
        assert_eq!(
            err,
            HfDownloadError::EmptySubdir {
                spec: "owner/multi/missing@v2".to_string(),
                subdir: "missing".to_string(),
            }
        );

        // 3. Direct 40-char commit SHA resolves without writing refs/<sha>.
        let sha_spec = parse_hf_repo_spec(&format!("owner/multi/q4@{sha}")).unwrap();
        let sha_dir = download_hf_repo_inner(
            &client,
            &sha_spec,
            &HfDownloadOptions::default(),
            false,
            None,
        )
        .await
        .unwrap();
        assert_eq!(sha_dir, q4_dir);
        assert!(!repo_ref_path(&cache_dir, &sha_spec, sha).exists());

        let _ = std::fs::remove_dir_all(&cache_dir);
    }

    #[tokio::test]
    async fn mock_hub_cancellation_stops_remaining_files_while_keeping_committed_shards() {
        let sha = "3333333333333333333333333333333333333333";
        let mut files = HashMap::new();
        files.insert(
            "a.bin".to_string(),
            MockHubFile::http("etag_a", vec![1u8; 64]),
        );
        files.insert(
            "b.bin".to_string(),
            MockHubFile::http("etag_b", vec![2u8; 128]),
        );
        let server = MockHfHubServer::start("owner/cancel", sha, files);
        let cache_dir = unique_temp_dir("mock-cancel");
        let spec = parse_hf_repo_spec("owner/cancel").unwrap();
        let cancel = Arc::new(AtomicBool::new(false));
        *server.state.cancel_after_get.lock().unwrap() =
            Some(("a.bin".to_string(), Arc::clone(&cancel)));

        // Force wave-by-wave execution with max_workers = 1 via run_file_wave directly
        // so `a.bin` commits before `b.bin` is ever spawned.
        let client = HFClient::builder()
            .endpoint(&server.endpoint)
            .cache_dir(&cache_dir)
            .retry_max_attempts(0)
            .build()
            .unwrap();
        let repo = client.model(spec.owner(), spec.repo_name());
        let wave = vec![
            PlannedRepoFile {
                path: "a.bin".to_string(),
                size_bytes: 64,
                is_xet: true,
                expected_etag: None,
            },
            PlannedRepoFile {
                path: "b.bin".to_string(),
                size_bytes: 128,
                is_xet: true,
                expected_etag: None,
            },
        ];

        let err = run_file_wave(&wave, 1, Some(cancel.as_ref()), "owner/cancel", |file| {
            let repo = repo.clone();
            async move {
                repo.download_file()
                    .filename(file.path.clone())
                    .revision(sha)
                    .send()
                    .await
                    .map_err(|err| HfDownloadError::DownloadFailed {
                        spec: "owner/cancel".to_string(),
                        detail: err.to_string(),
                    })?;
                Ok(())
            }
        })
        .await
        .expect_err("second file must be canceled");
        assert_eq!(
            err,
            HfDownloadError::Canceled {
                spec: "owner/cancel".to_string()
            }
        );

        let snap_dir = repo_snapshot_dir(&cache_dir, &spec, sha);
        assert!(snap_dir.join("a.bin").is_file());
        assert!(!snap_dir.join("b.bin").exists());
        assert!(
            !server
                .recorded_requests()
                .iter()
                .any(|(_, p)| p.ends_with("/b.bin")),
            "b.bin must never be requested after cancel flag flips"
        );

        let _ = std::fs::remove_dir_all(&cache_dir);
    }

    fn fast_test_policy(stall_timeout: Duration) -> FileDownloadPolicy {
        FileDownloadPolicy {
            stall_timeout,
            poll_interval: Duration::from_millis(20),
            disk_probe_interval: Duration::from_millis(40),
            max_xet_attempts: 2,
            max_http_attempts: 3,
            retry_delay: Duration::from_millis(20),
            attempt_shutdown_timeout: Duration::from_secs(2),
            hf_client_retry_max_attempts: Some(0),
        }
    }

    #[test]
    fn file_download_policy_parses_stall_timeout_env_override() {
        let custom = FileDownloadPolicy::from_env_with(&|k| {
            (k == HF_STALL_TIMEOUT_ENV).then(|| "90".to_string())
        });
        assert_eq!(custom.stall_timeout, Duration::from_secs(90));

        for invalid in ["0", "-5", "abc", ""] {
            let fallback = FileDownloadPolicy::from_env_with(&|k| {
                (k == HF_STALL_TIMEOUT_ENV).then(|| invalid.to_string())
            });
            assert_eq!(
                fallback.stall_timeout, DEFAULT_STALL_TIMEOUT,
                "invalid env value {invalid:?} must fall back to DEFAULT_STALL_TIMEOUT"
            );
        }
    }

    #[test]
    fn attempt_progress_tracker_resets_only_on_strict_byte_growth() {
        let tracker = AttemptProgressTracker::new(100);
        let t0 = tracker.started_at;

        // Repeated 0-delta callbacks (like Xet's 100ms poller at 0 B/s) must NOT
        // reset the stall clock.
        tracker.record_reported_bytes_at(0, t0 + Duration::from_millis(20));
        tracker.record_disk_probe(100, t0 + Duration::from_millis(50));
        assert_eq!(
            tracker.stalled_for(t0 + Duration::from_millis(500)),
            Duration::from_millis(500)
        );

        // Truncation of stale `.incomplete` lowers baseline without resetting stall clock.
        tracker.record_disk_probe(0, t0 + Duration::from_millis(600));
        assert_eq!(
            tracker.stalled_for(t0 + Duration::from_millis(700)),
            Duration::from_millis(700)
        );

        // Forward `.incomplete` disk growth resets stall clock.
        tracker.record_disk_probe(4096, t0 + Duration::from_millis(800));
        assert_eq!(
            tracker.stalled_for(t0 + Duration::from_millis(850)),
            Duration::from_millis(50)
        );

        // Forward progress-bridge update resets stall clock; duplicate value does not.
        tracker.record_reported_bytes_at(8192, t0 + Duration::from_millis(900));
        assert_eq!(
            tracker.stalled_for(t0 + Duration::from_millis(910)),
            Duration::from_millis(10)
        );

        tracker.record_reported_bytes_at(8192, t0 + Duration::from_millis(950));
        assert_eq!(
            tracker.stalled_for(t0 + Duration::from_millis(950)),
            Duration::from_millis(50),
            "repeated same byte count must not reset stall timer"
        );
    }

    #[tokio::test]
    async fn stall_recovery_retries_xet_attempt_and_succeeds_without_http_fallback() {
        let reporter = HfProgressReporter::with_tty("owner/xet-retry".to_string(), None, false);
        let file = PlannedRepoFile {
            path: "model-00013-of-00022.safetensors".to_string(),
            size_bytes: 2 * 1024 * 1024,
            is_xet: true,
            expected_etag: Some("etag13".to_string()),
        };
        let policy = fast_test_policy(Duration::from_millis(100));
        let xet_attempts = Arc::new(AtomicUsize::new(0));
        let http_calls = Arc::new(AtomicUsize::new(0));

        let xet_counter = Arc::clone(&xet_attempts);
        let http_counter = Arc::clone(&http_calls);
        let expected_path = PathBuf::from("/tmp/shard-13.safetensors");
        let ret_path = expected_path.clone();

        let result = execute_with_stall_recovery(
            &file,
            "owner/xet-retry",
            &reporter,
            policy,
            None,
            move |attempt| {
                let xet_counter = Arc::clone(&xet_counter);
                let ret_path = ret_path.clone();
                async move {
                    xet_counter.fetch_add(1, Ordering::SeqCst);
                    if attempt == 1 {
                        AttemptOutcome::Stalled {
                            bytes_transferred: 851 * 1024 * 1024,
                            stalled_for: Duration::from_secs(60),
                        }
                    } else {
                        AttemptOutcome::Completed(ret_path)
                    }
                }
            },
            move || {
                let http_counter = Arc::clone(&http_counter);
                async move {
                    http_counter.fetch_add(1, Ordering::SeqCst);
                    AttemptOutcome::Failed {
                        detail: "unexpected HTTP fallback".to_string(),
                        permanent: false,
                    }
                }
            },
        )
        .await;

        assert_eq!(result, Ok(expected_path));
        assert_eq!(xet_attempts.load(Ordering::SeqCst), 2);
        assert_eq!(
            http_calls.load(Ordering::SeqCst),
            0,
            "HTTP fallback must not run when Xet retry succeeds"
        );
    }

    #[tokio::test]
    async fn mock_hub_xet_repeated_stall_falls_back_to_resumable_http_range_download() {
        let sha = "4444444444444444444444444444444444444444";
        let payload: Vec<u8> = (0..8192u32)
            .map(|i| (i.wrapping_mul(31) & 0xFF) as u8)
            .collect();
        let mut files = HashMap::new();
        files.insert(
            "config.json".to_string(),
            MockHubFile::http("etag_cfg", br#"{"model_type":"demo"}"#.to_vec()),
        );
        files.insert(
            "model-00001-of-00001.safetensors".to_string(),
            MockHubFile::xet(
                "etag_xet_shard",
                "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef",
                payload.clone(),
            ),
        );

        let server = MockHfHubServer::start("owner/xet-fallback", sha, files);
        // Stall BOTH Xet attempts on `/xet-read-token/`, AND stall the FIRST HTTP
        // fallback GET mid-stream so attempt #2 must resume via HTTP Range!
        *server.state.stall_xet_token_remaining.lock().unwrap() = 2;
        server
            .state
            .stall_get_remaining
            .lock()
            .unwrap()
            .insert("model-00001-of-00001.safetensors".to_string(), 1);

        let cache_dir = unique_temp_dir("mock-xet-fallback");
        let spec = parse_hf_repo_spec("owner/xet-fallback").unwrap();
        let client = HFClient::builder()
            .endpoint(&server.endpoint)
            .cache_dir(&cache_dir)
            .retry_max_attempts(0)
            .build()
            .unwrap();

        let observed: Arc<Mutex<Vec<(String, bool)>>> = Arc::new(Mutex::new(Vec::new()));
        let observed_cb = Arc::clone(&observed);
        let options = HfDownloadOptions {
            log_model: Some("xet-fallback".to_string()),
            on_progress: Some(Arc::new(move |line: &str, in_place: bool| {
                observed_cb
                    .lock()
                    .unwrap()
                    .push((line.to_string(), in_place));
            })),
        };

        let policy = fast_test_policy(Duration::from_millis(200));
        let resolved =
            download_hf_repo_inner_with_policy(&client, &spec, &options, false, None, policy)
                .await
                .expect("repeated Xet stall must recover cleanly via resumable HTTP fallback");

        let snap_dir = repo_snapshot_dir(&cache_dir, &spec, sha);
        assert_eq!(resolved, snap_dir);
        assert_eq!(
            std::fs::read(snap_dir.join("model-00001-of-00001.safetensors")).unwrap(),
            payload,
            "resumed HTTP Range fallback must produce exact byte-for-byte shard content"
        );
        assert!(repo_blobs_dir_in(&cache_dir, &spec)
            .join("etag_xet_shard")
            .is_file());
        assert!(!repo_blobs_dir_in(&cache_dir, &spec)
            .join("etag_xet_shard.incomplete")
            .exists());
        assert_eq!(
            std::fs::read_to_string(repo_ref_path(&cache_dir, &spec, "main"))
                .unwrap()
                .trim(),
            sha
        );
        #[cfg(unix)]
        {
            let link = std::fs::read_link(snap_dir.join("model-00001-of-00001.safetensors"))
                .expect("snapshot pointer must be a relative symlink");
            assert_eq!(link, PathBuf::from("../../blobs/etag_xet_shard"));
        }

        // Verify Xet was attempted twice before falling back to HTTP Range.
        let reqs = server.recorded_requests();
        let xet_token_calls = reqs
            .iter()
            .filter(|(m, p)| m == "GET" && p.contains("/xet-read-token/"))
            .count();
        assert_eq!(
            xet_token_calls, 2,
            "expected 2 isolated Xet attempts before HTTP fallback, got {xet_token_calls}: {reqs:?}"
        );

        let ranges = server.recorded_range_requests();
        assert!(
            ranges.iter().any(|(path, hdr)| {
                path == "model-00001-of-00001.safetensors" && hdr == "bytes=4096-"
            }),
            "expected HTTP Range resume from 4096 bytes after mid-stream stall, got: {ranges:?}"
        );

        let events = observed.lock().unwrap().clone();
        assert!(
            events
                .iter()
                .any(|(line, _)| line.contains("falling back to resumable HTTP download")),
            "expected HTTP fallback status line, got: {events:?}"
        );

        let _ = std::fs::remove_dir_all(&cache_dir);
    }

    #[tokio::test]
    async fn mock_hub_non_xet_stall_recovers_automatically_on_retry() {
        let sha = "5555555555555555555555555555555555555555";
        let payload: Vec<u8> = (0..4096u32)
            .map(|i| (i.wrapping_mul(17) & 0xFF) as u8)
            .collect();
        let mut files = HashMap::new();
        files.insert(
            "weights.safetensors".to_string(),
            MockHubFile::http("etag_http_stall", payload.clone()),
        );

        let server = MockHfHubServer::start("owner/http-stall", sha, files);
        // Stall attempt #1 (direct hf-hub GET), succeed on fallback HTTP GET.
        server
            .state
            .stall_get_remaining
            .lock()
            .unwrap()
            .insert("weights.safetensors".to_string(), 1);

        let cache_dir = unique_temp_dir("mock-http-stall");
        let spec = parse_hf_repo_spec("owner/http-stall").unwrap();
        let client = HFClient::builder()
            .endpoint(&server.endpoint)
            .cache_dir(&cache_dir)
            .retry_max_attempts(0)
            .build()
            .unwrap();

        let policy = fast_test_policy(Duration::from_millis(200));
        let resolved = download_hf_repo_inner_with_policy(
            &client,
            &spec,
            &HfDownloadOptions::default(),
            false,
            None,
            policy,
        )
        .await
        .expect("stalled non-Xet GET must recover automatically on retry");

        assert_eq!(
            std::fs::read(resolved.join("weights.safetensors")).unwrap(),
            payload
        );
        assert_eq!(
            std::fs::read_to_string(repo_ref_path(&cache_dir, &spec, "main"))
                .unwrap()
                .trim(),
            sha
        );

        let _ = std::fs::remove_dir_all(&cache_dir);
    }

    #[tokio::test]
    async fn mock_hub_missing_etag_head_falls_back_to_resumable_http_download() {
        let sha = "7777777777777777777777777777777777777777";
        let mirror_body = b"{\"model_type\":\"mirror\"}".to_vec();
        let plain_body = b"{}".to_vec();
        let mut files = HashMap::new();
        files.insert(
            "preprocessor_config.json".to_string(),
            MockHubFile::http("etag_mirror_head", mirror_body.clone()),
        );
        files.insert(
            "config.json".to_string(),
            MockHubFile::http("etag_plain", plain_body.clone()),
        );

        let server = MockHfHubServer::start("owner/mirror-head", sha, files);
        server
            .state
            .mirror_head_redirect_paths
            .lock()
            .unwrap()
            .insert("preprocessor_config.json".to_string());

        let cache_dir = unique_temp_dir("mock-mirror-head");
        let spec = parse_hf_repo_spec("owner/mirror-head").unwrap();
        let client = HFClient::builder()
            .endpoint(&server.endpoint)
            .cache_dir(&cache_dir)
            .retry_max_attempts(0)
            .build()
            .unwrap();

        let policy = fast_test_policy(Duration::from_millis(200));
        let resolved = download_hf_repo_inner_with_policy(
            &client,
            &spec,
            &HfDownloadOptions::default(),
            false,
            None,
            policy,
        )
        .await
        .expect("missing-ETag HEAD must fall back to resumable HTTP download");

        assert_eq!(
            std::fs::read(resolved.join("preprocessor_config.json")).unwrap(),
            mirror_body
        );
        assert_eq!(
            std::fs::read(resolved.join("config.json")).unwrap(),
            plain_body
        );
        // The fallback must commit under the listing-provided ETag (paths-info
        // oid), not under a header ETag that the mirror never sent.
        let link_target = std::fs::read_link(resolved.join("preprocessor_config.json")).unwrap();
        assert_eq!(
            link_target.file_name().unwrap().to_str().unwrap(),
            "etag_mirror_head"
        );
        // Traffic guard against vacuous passes: the mirror branch must fire
        // (primary and fallback both re-HEAD the bare 308), and only the
        // fallback GETs this path because the primary failed at its HEAD.
        let mirror_resolve_path =
            format!("/owner/mirror-head/resolve/{sha}/preprocessor_config.json");
        let requests = server.recorded_requests();
        let head_count = requests
            .iter()
            .filter(|(method, path)| method.as_str() == "HEAD" && path == &mirror_resolve_path)
            .count();
        let get_count = requests
            .iter()
            .filter(|(method, path)| method.as_str() == "GET" && path == &mirror_resolve_path)
            .count();
        assert!(
            head_count >= 2,
            "expected primary + fallback HEADs on the mirror path, saw {head_count}"
        );
        assert!(
            get_count >= 1,
            "expected the fallback to GET the mirror path, saw {get_count}"
        );
        assert_eq!(
            std::fs::read_to_string(repo_ref_path(&cache_dir, &spec, "main"))
                .unwrap()
                .trim(),
            sha
        );

        let _ = std::fs::remove_dir_all(&cache_dir);
    }

    #[tokio::test]
    async fn mock_hub_all_retries_stalled_fails_bounded_without_hanging() {
        let sha = "6666666666666666666666666666666666666666";
        let mut files = HashMap::new();
        files.insert(
            "stuck.safetensors".to_string(),
            MockHubFile::xet(
                "etag_stuck",
                "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
                vec![0xCD; 4096],
            ),
        );

        let server = MockHfHubServer::start("owner/always-stalled", sha, files);
        *server.state.stall_xet_token_remaining.lock().unwrap() = 10;
        server
            .state
            .stall_get_remaining
            .lock()
            .unwrap()
            .insert("stuck.safetensors".to_string(), 10);

        let cache_dir = unique_temp_dir("mock-all-stalled");
        let spec = parse_hf_repo_spec("owner/always-stalled").unwrap();
        let client = HFClient::builder()
            .endpoint(&server.endpoint)
            .cache_dir(&cache_dir)
            .retry_max_attempts(0)
            .build()
            .unwrap();

        let mut policy = fast_test_policy(Duration::from_millis(150));
        policy.max_xet_attempts = 2;
        policy.max_http_attempts = 2;

        let started = Instant::now();
        let err = download_hf_repo_inner_with_policy(
            &client,
            &spec,
            &HfDownloadOptions::default(),
            false,
            None,
            policy,
        )
        .await
        .expect_err("persistently stalled shard must fail bounded");
        let elapsed = started.elapsed();

        assert!(
            matches!(err, HfDownloadError::DownloadFailed { .. }),
            "expected DownloadFailed, got: {err:?}"
        );
        assert!(
            elapsed < Duration::from_secs(10),
            "bounded retry failure took too long ({elapsed:?})"
        );
        assert!(!repo_snapshot_dir(&cache_dir, &spec, sha)
            .join("stuck.safetensors")
            .exists());
        assert!(!repo_ref_path(&cache_dir, &spec, "main").exists());

        let _ = std::fs::remove_dir_all(&cache_dir);
    }

    #[tokio::test]
    async fn mock_hub_user_cancel_interrupts_stalled_xet_and_retry_immediately() {
        let sha = "7777777777777777777777777777777777777777";
        let mut files = HashMap::new();
        files.insert(
            "stalled-xet.safetensors".to_string(),
            MockHubFile::xet(
                "etag_cancel_xet",
                "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb",
                vec![0xEF; 4096],
            ),
        );

        let server = MockHfHubServer::start("owner/cancel-stall", sha, files);
        *server.state.stall_xet_token_remaining.lock().unwrap() = 5;

        let cache_dir = unique_temp_dir("mock-cancel-stall");
        let spec = parse_hf_repo_spec("owner/cancel-stall").unwrap();
        let client = HFClient::builder()
            .endpoint(&server.endpoint)
            .cache_dir(&cache_dir)
            .retry_max_attempts(0)
            .build()
            .unwrap();

        // Use a long 30s stall timeout so the ONLY way this finishes quickly is
        // immediate user cancellation.
        let policy = fast_test_policy(Duration::from_secs(30));
        let cancel = Arc::new(AtomicBool::new(false));
        let cancel_trigger = Arc::clone(&cancel);
        tokio::spawn(async move {
            tokio::time::sleep(Duration::from_millis(120)).await;
            cancel_trigger.store(true, Ordering::SeqCst);
        });

        let started = Instant::now();
        let err = download_hf_repo_inner_with_policy(
            &client,
            &spec,
            &HfDownloadOptions::default(),
            false,
            Some(Arc::clone(&cancel)),
            policy,
        )
        .await
        .expect_err("user cancel must interrupt stalled Xet attempt immediately");
        let elapsed = started.elapsed();

        assert_eq!(
            err,
            HfDownloadError::Canceled {
                spec: "owner/cancel-stall".to_string()
            }
        );
        assert!(
            elapsed < Duration::from_secs(3),
            "cancellation during 30s stall window must return immediately (took {elapsed:?})"
        );
        assert!(!repo_ref_path(&cache_dir, &spec, "main").exists());

        // Also verify cancellation interrupts retry backoff sleep immediately.
        let reporter =
            HfProgressReporter::with_tty("owner/cancel-backoff".to_string(), None, false);
        let backoff_file = PlannedRepoFile {
            path: "shard.safetensors".to_string(),
            size_bytes: 1024,
            is_xet: true,
            expected_etag: None,
        };
        let mut backoff_policy = fast_test_policy(Duration::from_secs(30));
        backoff_policy.retry_delay = Duration::from_secs(30);
        let backoff_cancel = Arc::new(AtomicBool::new(false));
        let backoff_trigger = Arc::clone(&backoff_cancel);
        tokio::spawn(async move {
            tokio::time::sleep(Duration::from_millis(100)).await;
            backoff_trigger.store(true, Ordering::SeqCst);
        });

        let backoff_started = Instant::now();
        let backoff_err = execute_with_stall_recovery(
            &backoff_file,
            "owner/cancel-backoff",
            &reporter,
            backoff_policy,
            Some(backoff_cancel.as_ref()),
            |_attempt| async {
                AttemptOutcome::Stalled {
                    bytes_transferred: 512,
                    stalled_for: Duration::from_secs(60),
                }
            },
            || async { AttemptOutcome::Completed(PathBuf::from("/tmp/unused")) },
        )
        .await
        .expect_err("user cancel must interrupt retry backoff immediately");
        assert_eq!(
            backoff_err,
            HfDownloadError::Canceled {
                spec: "owner/cancel-backoff".to_string()
            }
        );
        assert!(
            backoff_started.elapsed() < Duration::from_secs(2),
            "cancellation during 30s retry backoff must return immediately"
        );

        let _ = std::fs::remove_dir_all(&cache_dir);
    }
}
