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
/// `<owner>/<repo>[:<variant>][/<subdir>][@<revision>]`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HfRepoSpec {
    owner: String,
    repo_name: String,
    repo_id: String,
    variant: Option<String>,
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

    /// Optional GGUF quantization/variant selector after `:` (e.g. `IQ3_XXS`).
    pub fn variant(&self) -> Option<&str> {
        self.variant.as_deref()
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
    /// Uses `<repo_name>` when neither variant nor subdirectory is selected,
    /// `<repo_name>-<variant>` when `:variant` is selected, or
    /// `<repo_name>-<subdir>` with `/` replaced by `-` so `/v1/models/{model_id}`
    /// stays a single URL path segment and never falls back to a snapshot SHA.
    #[cfg(test)]
    pub fn default_model_id(&self) -> String {
        match (&self.variant, &self.subdir) {
            (Some(variant), _) => format!("{}-{}", self.repo_name, variant),
            (None, Some(subdir)) => format!("{}-{}", self.repo_name, subdir.replace('/', "-")),
            (None, None) => self.repo_name.clone(),
        }
    }
}

impl fmt::Display for HfRepoSpec {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.repo_id())?;
        if let Some(variant) = self.variant() {
            write!(f, ":{variant}")?;
        }
        if let Some(subdir) = self.subdir() {
            write!(f, "/{subdir}")?;
        }
        if let Some(revision) = self.revision() {
            write!(f, "@{revision}")?;
        }
        Ok(())
    }
}

/// Selectable GGUF variant option reported in [`HfDownloadError::GgufVariantSelection`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GgufVariantOption {
    pub variant: String,
    pub shard_count: usize,
    pub total_bytes: u64,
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
    /// The Hugging Face repository contains `.gguf` files whose variant could not
    /// be uniquely selected (`:variant` omitted on multi-variant repo, unknown
    /// `:variant`, ambiguous match, or zero selectable backbone targets).
    GgufVariantSelection {
        spec: String,
        requested_variant: Option<String>,
        available_variants: Vec<GgufVariantOption>,
        detail: String,
    },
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
                     (expected <owner>/<repo>[:<variant>][/<subdir>][@<revision>])"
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
            Self::GgufVariantSelection {
                spec,
                requested_variant,
                available_variants,
                detail,
            } => {
                const GIB: f64 = 1024.0 * 1024.0 * 1024.0;
                let header = match requested_variant {
                    Some(v) => format!(
                        "cannot select GGUF variant ':{v}' in Hugging Face repo '{spec}': {detail}"
                    ),
                    None => format!(
                        "GGUF variant selection required for Hugging Face repo '{spec}': {detail}"
                    ),
                };
                if available_variants.is_empty() {
                    write!(f, "{header} (selectable GGUF variants: none)")
                } else {
                    let listing: Vec<String> = available_variants
                        .iter()
                        .map(|opt| {
                            let gib = opt.total_bytes as f64 / GIB;
                            if opt.shard_count > 1 {
                                format!(
                                    ":{} ({} shards, {gib:.2} GiB)",
                                    opt.variant, opt.shard_count
                                )
                            } else {
                                format!(":{} ({gib:.2} GiB)", opt.variant)
                            }
                        })
                        .collect();
                    write!(
                        f,
                        "{header}\nSelectable GGUF variants: {}",
                        listing.join(", ")
                    )
                }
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

/// Parse and strictly validate `<owner>/<repo>[:<variant>][/<subdir>][@<revision>]`.
pub fn parse_hf_repo_spec(raw: &str) -> Result<HfRepoSpec, HfDownloadError> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err(HfDownloadError::InvalidSpec {
            spec: raw.to_string(),
            reason: "repository spec must not be empty".to_string(),
        });
    }
    if trimmed.contains("://") {
        return Err(HfDownloadError::InvalidSpec {
            spec: raw.to_string(),
            reason: "repository spec must not be a URI".to_string(),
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
            if rev.contains(':') {
                return Err(HfDownloadError::InvalidSpec {
                    spec: raw.to_string(),
                    reason: "':variant' must precede '@<revision>'".to_string(),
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

    if segments[0].contains(':') {
        return Err(HfDownloadError::InvalidSpec {
            spec: raw.to_string(),
            reason: "repository owner must not contain ':'".to_string(),
        });
    }

    let owner = segments[0].to_string();
    let (repo_name, variant) = match segments[1].split_once(':') {
        Some((repo_part, variant_part)) => {
            if repo_part.is_empty() {
                return Err(HfDownloadError::InvalidSpec {
                    spec: raw.to_string(),
                    reason: "repository name before ':' must not be empty".to_string(),
                });
            }
            if repo_part == "." || repo_part == ".." {
                return Err(HfDownloadError::InvalidSpec {
                    spec: raw.to_string(),
                    reason: "repository name must not be '.' or '..'".to_string(),
                });
            }
            if variant_part.is_empty() {
                return Err(HfDownloadError::InvalidSpec {
                    spec: raw.to_string(),
                    reason: "variant after ':' must not be empty".to_string(),
                });
            }
            if variant_part.contains(':') {
                return Err(HfDownloadError::InvalidSpec {
                    spec: raw.to_string(),
                    reason: "variant must not contain ':'".to_string(),
                });
            }
            if variant_part.chars().any(char::is_whitespace)
                || variant_part.contains('\0')
                || variant_part.contains('\\')
                || variant_part == "."
                || variant_part.contains("..")
            {
                return Err(HfDownloadError::InvalidSpec {
                    spec: raw.to_string(),
                    reason: "variant contains invalid characters or path-traversal segments"
                        .to_string(),
                });
            }
            if segments.len() > 2 {
                return Err(HfDownloadError::InvalidSpec {
                    spec: raw.to_string(),
                    reason: "':variant' cannot be combined with a '/<subdir>' path".to_string(),
                });
            }
            (repo_part.to_string(), Some(variant_part.to_string()))
        }
        None => (segments[1].to_string(), None),
    };

    for seg in &segments[2..] {
        if seg.contains(':') {
            return Err(HfDownloadError::InvalidSpec {
                spec: raw.to_string(),
                reason: "':variant' must follow '<owner>/<repo>', not a subdirectory".to_string(),
            });
        }
    }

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
        variant,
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

/// Sidecar filename under `models--<owner>--<repo>/` (outside `snapshots/<sha>/`)
/// recording how many selectable GGUF variants exist remotely for each downloaded
/// commit so omitted-`:variant` cache lookups do not falsely auto-select one of
/// multiple remote variants.
const GGUF_VARIANTS_SIDECAR_FILE: &str = ".genie-gguf-variants.json";

fn gguf_variant_sidecar_key(commit_hash: &str, subdir: Option<&str>) -> String {
    match subdir {
        Some(sub) => format!("{commit_hash}/{}", sub.trim_matches('/')),
        None => commit_hash.to_string(),
    }
}

fn read_gguf_variant_count_sidecar(
    cache_dir: &Path,
    spec: &HfRepoSpec,
    commit_hash: &str,
) -> Option<usize> {
    let sidecar_path = repo_cache_dir(cache_dir, spec).join(GGUF_VARIANTS_SIDECAR_FILE);
    let raw = std::fs::read_to_string(sidecar_path).ok()?;
    let map: HashMap<String, usize> = serde_json::from_str(&raw).ok()?;
    let key = gguf_variant_sidecar_key(commit_hash, spec.subdir());
    map.get(&key).copied()
}

fn write_gguf_variant_count_sidecar(
    cache_dir: &Path,
    spec: &HfRepoSpec,
    commit_hash: &str,
    variant_count: usize,
) -> std::io::Result<()> {
    let repo_dir = repo_cache_dir(cache_dir, spec);
    std::fs::create_dir_all(&repo_dir)?;
    let sidecar_path = repo_dir.join(GGUF_VARIANTS_SIDECAR_FILE);
    let mut map: HashMap<String, usize> = std::fs::read_to_string(&sidecar_path)
        .ok()
        .and_then(|raw| serde_json::from_str(&raw).ok())
        .unwrap_or_default();
    let key = gguf_variant_sidecar_key(commit_hash, spec.subdir());
    map.insert(key, variant_count);
    let payload = serde_json::to_vec(&map)
        .map_err(|err| std::io::Error::new(std::io::ErrorKind::InvalidData, err))?;
    let seq = NEXT_REF_TEMP_ID.fetch_add(1, Ordering::Relaxed);
    let temp_path = repo_dir.join(format!(
        ".{GGUF_VARIANTS_SIDECAR_FILE}.tmp.{}.{seq}",
        std::process::id()
    ));
    std::fs::write(&temp_path, payload)?;
    if let Err(err) = std::fs::rename(&temp_path, &sidecar_path) {
        let _ = std::fs::remove_file(&temp_path);
        return Err(err);
    }
    Ok(())
}

/// Structured resolution result for a Hugging Face repository download or cache lookup.
///
/// For SafeTensors repositories, `primary_path` is the snapshot (or subdirectory)
/// path and `ple_path` / `mmproj_path` / `drafter_path` are `None`.
/// For GGUF repositories, `primary_path` is Shard 1 `.gguf` inside the snapshot
/// so multiple variants from the same flat repository coexist cleanly without
/// directory-level `AmbiguousBackbone` collisions.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ResolvedHfModel {
    pub primary_path: PathBuf,
    pub ple_path: Option<PathBuf>,
    pub mmproj_path: Option<PathBuf>,
    pub drafter_path: Option<PathBuf>,
}

/// Resolved relative paths inside a Hugging Face repository for a GGUF variant.
#[derive(Debug, Clone, PartialEq, Eq)]
struct SelectedGgufFiles {
    shards: Vec<String>,
    ple_file: Option<String>,
    mmproj_file: Option<String>,
    drafter_file: Option<String>,
    selectable_variant_count: usize,
}

/// Return whether a relative repository path (`rfilename`) is strictly confined
/// beneath the repository root (no leading/trailing `/`, no `\` or NUL, no empty
/// segments, and no `.` or `..` path-traversal segments).
fn is_safe_repo_rel_path(path: &str) -> bool {
    if path.is_empty()
        || path.starts_with('/')
        || path.ends_with('/')
        || path.contains('\\')
        || path.contains('\0')
    {
        return false;
    }
    path.split('/')
        .all(|seg| !seg.is_empty() && seg != "." && seg != "..")
}

fn is_gguf_path(path: &str) -> bool {
    Path::new(path)
        .extension()
        .and_then(|ext| ext.to_str())
        .is_some_and(|ext| ext.eq_ignore_ascii_case("gguf"))
}

fn is_gguf_or_ngram_aux_path(path: &str) -> bool {
    if is_gguf_path(path) {
        return true;
    }
    if let Some((folder, rest)) = path.split_once('/') {
        if folder.eq_ignore_ascii_case("ngram") && !rest.is_empty() && !rest.contains('/') {
            return Path::new(rest)
                .extension()
                .and_then(|ext| ext.to_str())
                .is_some_and(|ext| ext.eq_ignore_ascii_case("gguf_file"));
        }
    }
    false
}

fn strip_gguf_suffix(name: &str) -> Option<&str> {
    let bytes = name.as_bytes();
    if bytes.len() >= 5 && bytes[bytes.len() - 5..].eq_ignore_ascii_case(b".gguf") {
        // The 5 trailing bytes are verified ASCII (`.gguf`), so `name.len() - 5`
        // is guaranteed to be a UTF-8 character boundary.
        Some(&name[..name.len() - 5])
    } else {
        None
    }
}

fn strip_gguf_or_aux_suffix(name: &str) -> Option<&str> {
    if let Some(stem) = strip_gguf_suffix(name) {
        return Some(stem);
    }
    let bytes = name.as_bytes();
    if bytes.len() >= 10 && bytes[bytes.len() - 10..].eq_ignore_ascii_case(b".gguf_file") {
        Some(&name[..name.len() - 10])
    } else {
        None
    }
}

/// Parse `-NNNNN-of-MMMMM.gguf` (case-insensitive `.gguf`), returning
/// `(model_prefix, part_no_1based, split_count)`.
fn parse_gguf_split_suffix(name: &str) -> Option<(&str, u16, u16)> {
    let stem = strip_gguf_suffix(name)?;
    // `-00001-of-00002` is 15 ASCII bytes.
    let stem_bytes = stem.as_bytes();
    if stem_bytes.len() <= 15 {
        return None;
    }
    let suffix_start = stem_bytes.len() - 15;
    let bytes = &stem_bytes[suffix_start..];
    if bytes[0] != b'-' || &bytes[6..10] != b"-of-" {
        return None;
    }
    if !bytes[1..6].iter().all(u8::is_ascii_digit) || !bytes[10..15].iter().all(u8::is_ascii_digit)
    {
        return None;
    }
    // All 15 trailing bytes are verified ASCII, so `suffix_start` and every
    // sub-offset within `&stem[suffix_start..]` are UTF-8 char boundaries.
    let suffix = &stem[suffix_start..];
    let part_no = suffix[1..6].parse::<u16>().ok()?;
    let split_count = suffix[10..15].parse::<u16>().ok()?;
    Some((&stem[..suffix_start], part_no, split_count))
}

fn is_drafter_or_aux_gguf_filename(file_name: &str) -> bool {
    if blocks::gguf::is_dspark_filename_hint(file_name)
        || blocks::gguf::is_dfly_filename_hint(file_name)
    {
        return true;
    }
    let stem = strip_gguf_suffix(file_name).unwrap_or(file_name);
    stem.to_ascii_lowercase()
        .split(|c: char| !c.is_ascii_alphanumeric())
        .any(|tok| matches!(tok, "dflash" | "draft" | "mtp" | "imatrix"))
}

fn dfly_precision_rank(file_name: &str) -> usize {
    let stem = strip_gguf_suffix(file_name).unwrap_or(file_name);
    let lower = stem.to_ascii_lowercase();
    let mut rank = 4usize;
    for tok in lower.split(|c: char| !c.is_ascii_alphanumeric() && c != '_') {
        let tok_rank = match tok {
            "bf16" => 0,
            "q8_0" => 1,
            "f16" => 2,
            "f32" => 3,
            _ => continue,
        };
        rank = rank.min(tok_rank);
    }
    rank
}

fn pick_preferred_drafter(candidates: &[&str]) -> Option<String> {
    if candidates.is_empty() {
        return None;
    }
    let dfly_candidates: Vec<&str> = candidates
        .iter()
        .copied()
        .filter(|path| {
            let file_name = Path::new(path)
                .file_name()
                .and_then(|n| n.to_str())
                .unwrap_or(path);
            blocks::gguf::is_dfly_filename_hint(file_name)
        })
        .collect();
    if !dfly_candidates.is_empty() {
        return dfly_candidates
            .into_iter()
            .min_by(|a, b| {
                let file_a = Path::new(a)
                    .file_name()
                    .and_then(|n| n.to_str())
                    .unwrap_or(a);
                let file_b = Path::new(b)
                    .file_name()
                    .and_then(|n| n.to_str())
                    .unwrap_or(b);
                dfly_precision_rank(file_a)
                    .cmp(&dfly_precision_rank(file_b))
                    .then_with(|| a.cmp(b))
            })
            .map(str::to_string);
    }
    None
}

fn mmproj_precision_rank(file_name: &str) -> usize {
    let stem = strip_gguf_suffix(file_name).unwrap_or(file_name);
    let lower = stem.to_ascii_lowercase();
    let mut rank = 4usize;
    for tok in lower.split(|c: char| !c.is_ascii_alphanumeric() && c != '_') {
        let tok_rank = match tok {
            "bf16" => 0,
            "f16" => 1,
            "f32" => 2,
            "q8_0" => 3,
            _ => continue,
        };
        rank = rank.min(tok_rank);
    }
    rank
}

fn ple_precision_rank(file_name: &str) -> usize {
    let stem = strip_gguf_or_aux_suffix(file_name).unwrap_or(file_name);
    let lower = stem.to_ascii_lowercase();
    let mut rank = 5usize;
    for tok in lower.split(|c: char| !c.is_ascii_alphanumeric() && c != '_') {
        let tok_rank = match tok {
            "bf16" => 0,
            "q8_0" => 1,
            "iq4_nl" => 2,
            "f16" => 3,
            "f32" => 4,
            _ => continue,
        };
        rank = rank.min(tok_rank);
    }
    rank
}

fn pick_preferred_mmproj(candidates: &[&str]) -> Option<String> {
    candidates
        .iter()
        .min_by(|a, b| {
            let file_a = Path::new(a)
                .file_name()
                .and_then(|n| n.to_str())
                .unwrap_or(a);
            let file_b = Path::new(b)
                .file_name()
                .and_then(|n| n.to_str())
                .unwrap_or(b);
            mmproj_precision_rank(file_a)
                .cmp(&mmproj_precision_rank(file_b))
                .then_with(|| a.cmp(b))
        })
        .map(|s| (*s).to_string())
}

fn pick_preferred_ple(candidates: &[&str]) -> Option<String> {
    if candidates.is_empty() {
        return None;
    }
    if candidates.len() == 1 {
        return Some(candidates[0].to_string());
    }
    let mut ranked: Vec<(usize, &str)> = candidates
        .iter()
        .map(|p| {
            let file_name = Path::new(p)
                .file_name()
                .and_then(|n| n.to_str())
                .unwrap_or(p);
            (ple_precision_rank(file_name), *p)
        })
        .collect();
    ranked.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(b.1)));
    let best_rank = ranked[0].0;
    let at_best = ranked.iter().filter(|(r, _)| *r == best_rank).count();
    if at_best == 1 {
        Some(ranked[0].1.to_string())
    } else {
        None
    }
}

fn validate_split_shard_list(
    files: &[&str],
    target_label: &str,
    shared_ple: Option<&str>,
    allow_lacking_last_part: bool,
) -> Result<(Vec<String>, Option<String>), String> {
    let mut parts: HashMap<u16, (u16, &str)> = HashMap::with_capacity(files.len());
    let mut model_prefixes: HashSet<&str> = HashSet::new();
    for &path in files {
        let file_name = Path::new(path)
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or(path);
        let Some((prefix, part_no, split_count)) = parse_gguf_split_suffix(file_name) else {
            return Err(format!(
                "'{path}' is not a valid split GGUF part of {target_label} (expected NAME-NNNNN-of-MMMMM.gguf)"
            ));
        };
        if split_count == 0 || part_no == 0 || part_no > split_count {
            return Err(format!(
                "split GGUF {target_label} has out-of-range shard index {part_no}/{split_count} in '{path}'"
            ));
        }
        model_prefixes.insert(prefix);
        if let Some((_, existing)) = parts.insert(part_no, (split_count, path)) {
            return Err(format!(
                "'{existing}' and '{path}' are both shard {part_no} of {target_label}"
            ));
        }
    }
    if model_prefixes.len() > 1 {
        let mut sorted: Vec<&str> = model_prefixes.into_iter().collect();
        sorted.sort();
        return Err(format!(
            "{target_label} mixes shards from multiple builds ({})",
            sorted.join(", ")
        ));
    }
    let counts: HashSet<u16> = parts.values().map(|(c, _)| *c).collect();
    if counts.len() != 1 {
        return Err(format!(
            "split GGUF {target_label} has inconsistent split counts across shards"
        ));
    }
    let split_count = *counts.iter().next().unwrap();
    let missing: Vec<u16> = (1..=split_count)
        .filter(|n| !parts.contains_key(n))
        .collect();
    if missing.is_empty() {
        let ordered = (1..=split_count).map(|n| parts[&n].1.to_string()).collect();
        return Ok((ordered, None));
    }
    if allow_lacking_last_part
        && split_count >= 2
        && missing.as_slice() == [split_count]
        && shared_ple.is_some()
    {
        let ordered = (1..split_count).map(|n| parts[&n].1.to_string()).collect();
        return Ok((ordered, shared_ple.map(str::to_string)));
    }
    let missing_list: Vec<String> = missing.iter().map(ToString::to_string).collect();
    Err(format!(
        "split GGUF {target_label} is incomplete: missing shard(s) {} of {split_count}",
        missing_list.join(", ")
    ))
}

#[derive(Debug, Clone)]
struct RootTargetCandidate {
    name: String,
    is_split: bool,
    shards: Vec<String>,
    paired_ple: Option<String>,
    total_bytes: u64,
}

#[derive(Debug, Clone)]
struct FolderTargetCandidate {
    folder_name: String,
    shards: Vec<String>,
    paired_ple: Option<String>,
    folder_ple: Option<String>,
    folder_mmprojs: Vec<String>,
    folder_drafters: Vec<String>,
    total_bytes: u64,
}

#[derive(Debug, Clone)]
struct IncompleteTargetFailure {
    match_name: String,
    detail: String,
}

fn common_dash_prefix_len(names: &[&str]) -> usize {
    if names.len() < 2 {
        return 0;
    }
    let split_words: Vec<Vec<&str>> = names.iter().map(|n| n.split('-').collect()).collect();
    let min_len = split_words.iter().map(Vec::len).min().unwrap_or(0);
    let mut shared = 0usize;
    while shared < min_len {
        let token = split_words[0][shared];
        if split_words[1..].iter().all(|w| w[shared] == token) {
            shared += 1;
        } else {
            break;
        }
    }
    shared
}

fn select_gguf_variant(
    files: &[RemoteRepoFile],
    requested_variant: Option<&str>,
    spec_label: &str,
) -> Result<SelectedGgufFiles, HfDownloadError> {
    let size_map: HashMap<&str, u64> = files
        .iter()
        .map(|f| (f.path.as_str(), f.size_bytes))
        .collect();
    let sum_sizes = |paths: &[String], extra: Option<&str>| -> u64 {
        let mut total = 0u64;
        for p in paths {
            total = total.saturating_add(size_map.get(p.as_str()).copied().unwrap_or(0));
        }
        if let Some(e) = extra {
            total = total.saturating_add(size_map.get(e).copied().unwrap_or(0));
        }
        total
    };

    let mut root_mmprojs: Vec<&str> = Vec::new();
    let mut root_ples: Vec<&str> = Vec::new();
    let mut ngram_ples: Vec<&str> = Vec::new();
    let mut root_drafters: Vec<&str> = Vec::new();

    // Group root backbone files by (target_name, is_split).
    let mut raw_root_groups: HashMap<(String, bool), Vec<&str>> = HashMap::new();
    // Group 1-level folder backbone files by lowercased folder name.
    struct RawFolderGroup<'a> {
        folder_name: &'a str,
        backbone_files: Vec<&'a str>,
        ple_files: Vec<&'a str>,
        mmproj_files: Vec<&'a str>,
        drafter_files: Vec<&'a str>,
    }
    let mut raw_folder_groups: HashMap<String, RawFolderGroup<'_>> = HashMap::new();

    for file in files {
        let path = file.path.as_str();
        if !is_safe_repo_rel_path(path) {
            return Err(HfDownloadError::DownloadFailed {
                spec: spec_label.to_string(),
                detail: format!("unsafe remote repository path '{path}'"),
            });
        }
        if !is_gguf_or_ngram_aux_path(path) {
            continue;
        }
        match path.split_once('/') {
            None => {
                let lower = path.to_ascii_lowercase();
                if blocks::gguf::is_mmproj_filename_hint(path) {
                    root_mmprojs.push(path);
                } else if is_ple_filename_hint(&lower) {
                    root_ples.push(path);
                } else if blocks::gguf::is_dfly_filename_hint(path) {
                    root_drafters.push(path);
                } else if !is_drafter_or_aux_gguf_filename(path) {
                    let (name, is_split) = match parse_gguf_split_suffix(path) {
                        Some((prefix, _, _)) => (prefix.to_string(), true),
                        None => (strip_gguf_suffix(path).unwrap_or(path).to_string(), false),
                    };
                    raw_root_groups
                        .entry((name, is_split))
                        .or_default()
                        .push(path);
                }
            }
            Some((folder, rest)) => {
                // Only 1-level subfolders are considered; deeper nested paths are ignored.
                if rest.is_empty() || rest.contains('/') {
                    continue;
                }
                let lower_file = rest.to_ascii_lowercase();
                if folder.eq_ignore_ascii_case("ngram") {
                    ngram_ples.push(path);
                    continue;
                }
                let folder_key = folder.to_ascii_lowercase();
                let entry = raw_folder_groups
                    .entry(folder_key)
                    .or_insert_with(|| RawFolderGroup {
                        folder_name: folder,
                        backbone_files: Vec::new(),
                        ple_files: Vec::new(),
                        mmproj_files: Vec::new(),
                        drafter_files: Vec::new(),
                    });
                if blocks::gguf::is_mmproj_filename_hint(rest) {
                    entry.mmproj_files.push(path);
                } else if is_ple_filename_hint(&lower_file) {
                    entry.ple_files.push(path);
                } else if blocks::gguf::is_dfly_filename_hint(rest) {
                    entry.drafter_files.push(path);
                } else if !is_drafter_or_aux_gguf_filename(rest) {
                    entry.backbone_files.push(path);
                }
            }
        }
    }

    root_mmprojs.sort();
    root_ples.sort();
    ngram_ples.sort();
    root_drafters.sort();

    let preferred_root_ple = pick_preferred_ple(&root_ples);
    let preferred_ngram_ple = pick_preferred_ple(&ngram_ples);
    let preferred_shared_ple = preferred_root_ple.or(preferred_ngram_ple);

    let mut root_candidates: Vec<RootTargetCandidate> = Vec::new();
    let mut incomplete_failures: Vec<IncompleteTargetFailure> = Vec::new();

    let mut sorted_root_keys: Vec<(String, bool)> = raw_root_groups.keys().cloned().collect();
    sorted_root_keys.sort();
    for key in sorted_root_keys {
        let mut group_files = raw_root_groups.remove(&key).unwrap_or_default();
        group_files.sort();
        let (name, is_split) = key;
        if !is_split {
            let shards: Vec<String> = group_files.into_iter().map(str::to_string).collect();
            let total_bytes = sum_sizes(&shards, None);
            root_candidates.push(RootTargetCandidate {
                name,
                is_split: false,
                shards,
                paired_ple: None,
                total_bytes,
            });
        } else {
            match validate_split_shard_list(
                &group_files,
                &format!("'{name}'"),
                preferred_shared_ple.as_deref(),
                true,
            ) {
                Ok((shards, paired_ple)) => {
                    let total_bytes = sum_sizes(&shards, paired_ple.as_deref());
                    root_candidates.push(RootTargetCandidate {
                        name,
                        is_split: true,
                        shards,
                        paired_ple,
                        total_bytes,
                    });
                }
                Err(detail) => {
                    incomplete_failures.push(IncompleteTargetFailure {
                        match_name: name,
                        detail,
                    });
                }
            }
        }
    }

    let mut folder_candidates: Vec<FolderTargetCandidate> = Vec::new();
    let mut sorted_folder_keys: Vec<String> = raw_folder_groups.keys().cloned().collect();
    sorted_folder_keys.sort();
    for fkey in sorted_folder_keys {
        let mut group = raw_folder_groups.remove(&fkey).unwrap();
        if group.backbone_files.is_empty() {
            continue;
        }
        group.backbone_files.sort();
        group.ple_files.sort();
        group.mmproj_files.sort();
        group.drafter_files.sort();
        let folder_ple = pick_preferred_ple(&group.ple_files);
        let effective_folder_ple = folder_ple.as_deref().or(preferred_shared_ple.as_deref());
        let is_single_whole = group.backbone_files.len() == 1
            && parse_gguf_split_suffix(
                Path::new(group.backbone_files[0])
                    .file_name()
                    .and_then(|n| n.to_str())
                    .unwrap_or(group.backbone_files[0]),
            )
            .is_none();
        let (shards, paired_ple) = if is_single_whole {
            (vec![group.backbone_files[0].to_string()], None)
        } else {
            match validate_split_shard_list(
                &group.backbone_files,
                &format!("folder '{}/'", group.folder_name),
                effective_folder_ple,
                true,
            ) {
                Ok((ordered, paired)) => (ordered, paired),
                Err(detail) => {
                    incomplete_failures.push(IncompleteTargetFailure {
                        match_name: group.folder_name.to_string(),
                        detail,
                    });
                    continue;
                }
            }
        };
        let total_bytes = sum_sizes(&shards, paired_ple.as_deref());
        folder_candidates.push(FolderTargetCandidate {
            folder_name: group.folder_name.to_string(),
            shards,
            paired_ple,
            folder_ple,
            folder_mmprojs: group.mmproj_files.into_iter().map(str::to_string).collect(),
            folder_drafters: group
                .drafter_files
                .into_iter()
                .map(str::to_string)
                .collect(),
            total_bytes,
        });
    }

    // Build human-readable selectable :VARIANT options for error reporting.
    let distinct_root_names: Vec<&str> = {
        let mut seen = HashSet::new();
        let mut list = Vec::new();
        for c in &root_candidates {
            if seen.insert(c.name.as_str()) {
                list.push(c.name.as_str());
            }
        }
        list
    };
    let shared_prefix = common_dash_prefix_len(&distinct_root_names);
    let total_targets = distinct_root_names.len() + folder_candidates.len();

    let build_available_options = || -> Vec<GgufVariantOption> {
        let mut opts = Vec::with_capacity(root_candidates.len() + folder_candidates.len());
        for c in &root_candidates {
            let label = if distinct_root_names.len() >= 2 && shared_prefix > 0 {
                let words: Vec<&str> = c.name.split('-').collect();
                let stripped = words[shared_prefix.min(words.len())..].join("-");
                if stripped.is_empty() {
                    c.name.clone()
                } else {
                    stripped
                }
            } else {
                c.name.clone()
            };
            let shard_count = c.shards.len() + usize::from(c.paired_ple.is_some());
            opts.push(GgufVariantOption {
                variant: label,
                shard_count,
                total_bytes: c.total_bytes,
            });
        }
        for f in &folder_candidates {
            let shard_count = f.shards.len() + usize::from(f.paired_ple.is_some());
            opts.push(GgufVariantOption {
                variant: f.folder_name.clone(),
                shard_count,
                total_bytes: f.total_bytes,
            });
        }
        opts
    };

    let finish_root = |cand: &RootTargetCandidate| -> SelectedGgufFiles {
        let ple_file = cand
            .paired_ple
            .clone()
            .or_else(|| preferred_shared_ple.clone());
        let mmproj_file = pick_preferred_mmproj(&root_mmprojs);
        let drafter_file = pick_preferred_drafter(&root_drafters);
        SelectedGgufFiles {
            shards: cand.shards.clone(),
            ple_file,
            mmproj_file,
            drafter_file,
            selectable_variant_count: total_targets,
        }
    };

    let finish_folder = |cand: &FolderTargetCandidate| -> SelectedGgufFiles {
        let ple_file = cand
            .paired_ple
            .clone()
            .or_else(|| cand.folder_ple.clone())
            .or_else(|| preferred_shared_ple.clone());
        let mut mmproj_pool: Vec<&str> = root_mmprojs.clone();
        for m in &cand.folder_mmprojs {
            mmproj_pool.push(m.as_str());
        }
        let mmproj_file = pick_preferred_mmproj(&mmproj_pool);
        let mut drafter_pool: Vec<&str> = root_drafters.clone();
        for d in &cand.folder_drafters {
            drafter_pool.push(d.as_str());
        }
        let drafter_file = pick_preferred_drafter(&drafter_pool);
        SelectedGgufFiles {
            shards: cand.shards.clone(),
            ple_file,
            mmproj_file,
            drafter_file,
            selectable_variant_count: total_targets,
        }
    };

    let pick_unique_root_by_names = |matched_names: &[&str]| -> Option<&RootTargetCandidate> {
        let unique: HashSet<&str> = matched_names.iter().copied().collect();
        if unique.len() != 1 {
            return None;
        }
        let target_name = *unique.iter().next().unwrap();
        // Prefer whole file (is_split = false) over split set of the same name.
        root_candidates
            .iter()
            .filter(|c| c.name == target_name)
            .min_by_key(|c| c.is_split)
    };

    // Resolution order:
    // (1) Omitted variant auto-selects when `targets.len() == 1`.
    // (2) Case-insensitive folder match.
    // (3) Case-insensitive exact suffix after stripping shared `-`-token common prefix of root targets.
    // (4) Unique `-<variant>` or `.<variant>` case-insensitive ending match.
    match requested_variant {
        None => {
            if total_targets == 1 {
                if let Some(root) = pick_unique_root_by_names(&distinct_root_names) {
                    return Ok(finish_root(root));
                }
                if let Some(folder) = folder_candidates.first() {
                    return Ok(finish_folder(folder));
                }
            }
            if total_targets == 0 && !incomplete_failures.is_empty() {
                return Err(HfDownloadError::DownloadFailed {
                    spec: spec_label.to_string(),
                    detail: incomplete_failures[0].detail.clone(),
                });
            }
            let available_variants = build_available_options();
            let detail = if available_variants.is_empty() {
                "no selectable GGUF backbone variants found".to_string()
            } else {
                "multiple GGUF variants exist; specify one as <owner>/<repo>:<variant>".to_string()
            };
            Err(HfDownloadError::GgufVariantSelection {
                spec: spec_label.to_string(),
                requested_variant: None,
                available_variants,
                detail,
            })
        }
        Some(variant) => {
            let variant_lower = variant.to_ascii_lowercase();

            // Step (2): Case-insensitive folder match.
            if let Some(folder) = folder_candidates
                .iter()
                .find(|f| f.folder_name.eq_ignore_ascii_case(variant))
            {
                return Ok(finish_folder(folder));
            }
            if let Some(inc) = incomplete_failures
                .iter()
                .find(|f| f.match_name.eq_ignore_ascii_case(variant))
            {
                return Err(HfDownloadError::DownloadFailed {
                    spec: spec_label.to_string(),
                    detail: inc.detail.clone(),
                });
            }

            // Step (3): Case-insensitive exact suffix after stripping shared `-`-token common prefix of root targets.
            let exact_names: Vec<&str> = if distinct_root_names.len() >= 2 {
                distinct_root_names
                    .iter()
                    .copied()
                    .filter(|name| {
                        let words: Vec<&str> = name.split('-').collect();
                        let suffix = words[shared_prefix.min(words.len())..].join("-");
                        suffix.eq_ignore_ascii_case(variant)
                    })
                    .collect()
            } else {
                distinct_root_names
                    .iter()
                    .copied()
                    .filter(|name| name.eq_ignore_ascii_case(variant))
                    .collect()
            };
            if let Some(root) = pick_unique_root_by_names(&exact_names) {
                return Ok(finish_root(root));
            }

            // Step (4): Unique `-<variant>` or `.<variant>` case-insensitive ending match.
            let dash_suffix = format!("-{variant_lower}");
            let dash_matches: Vec<&str> = distinct_root_names
                .iter()
                .copied()
                .filter(|name| name.to_ascii_lowercase().ends_with(&dash_suffix))
                .collect();
            if let Some(root) = pick_unique_root_by_names(&dash_matches) {
                return Ok(finish_root(root));
            }
            if dash_matches.is_empty() {
                let dot_suffix = format!(".{variant_lower}");
                let dot_matches: Vec<&str> = distinct_root_names
                    .iter()
                    .copied()
                    .filter(|name| name.to_ascii_lowercase().ends_with(&dot_suffix))
                    .collect();
                if let Some(root) = pick_unique_root_by_names(&dot_matches) {
                    return Ok(finish_root(root));
                }
            }

            // Also surface an incomplete root split target if its suffix matched `:variant`.
            for inc in &incomplete_failures {
                let lower_name = inc.match_name.to_ascii_lowercase();
                if lower_name == variant_lower
                    || lower_name.ends_with(&format!("-{variant_lower}"))
                    || lower_name.ends_with(&format!(".{variant_lower}"))
                {
                    return Err(HfDownloadError::DownloadFailed {
                        spec: spec_label.to_string(),
                        detail: inc.detail.clone(),
                    });
                }
            }

            let available_variants = build_available_options();
            let detail = if available_variants.is_empty() {
                "no selectable GGUF backbone variants found".to_string()
            } else {
                "no single GGUF variant matches the requested selector".to_string()
            };
            Err(HfDownloadError::GgufVariantSelection {
                spec: spec_label.to_string(),
                requested_variant: Some(variant.to_string()),
                available_variants,
                detail,
            })
        }
    }
}

fn collect_local_gguf_repo_files(dir: &Path) -> Vec<RemoteRepoFile> {
    let mut files = Vec::new();
    let Ok(entries) = std::fs::read_dir(dir) else {
        return files;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        let name = entry.file_name().to_string_lossy().into_owned();
        if name.starts_with('.') {
            continue;
        }
        if path.is_file() && is_gguf_path(&name) {
            let size_bytes = std::fs::metadata(&path).map(|m| m.len()).unwrap_or(0);
            files.push(RemoteRepoFile {
                path: name,
                size_bytes,
            });
        } else if path.is_dir() {
            if let Ok(sub_entries) = std::fs::read_dir(&path) {
                for sub in sub_entries.flatten() {
                    let sub_path = sub.path();
                    let sub_name = sub.file_name().to_string_lossy().into_owned();
                    if !sub_name.starts_with('.') && sub_path.is_file() && is_gguf_path(&sub_name) {
                        let size_bytes = std::fs::metadata(&sub_path).map(|m| m.len()).unwrap_or(0);
                        files.push(RemoteRepoFile {
                            path: format!("{name}/{sub_name}"),
                            size_bytes,
                        });
                    }
                }
            }
        }
    }
    files.sort_by(|a, b| a.path.cmp(&b.path));
    files
}

fn verify_local_gguf_selection(
    cache_dir: &Path,
    base_dir: &Path,
    selected: &SelectedGgufFiles,
    spec_label: &str,
) -> Result<ResolvedHfModel, HfDownloadError> {
    if selected.shards.is_empty() {
        return Err(HfDownloadError::DownloadFailed {
            spec: spec_label.to_string(),
            detail: "GGUF variant selection yielded zero backbone shards".to_string(),
        });
    }
    let canonical_cache_dir =
        std::fs::canonicalize(cache_dir).map_err(|err| HfDownloadError::DownloadFailed {
            spec: spec_label.to_string(),
            detail: format!(
                "failed to canonicalize HF cache root '{}': {err}",
                cache_dir.display()
            ),
        })?;
    let verify_contained_file = |rel: &str, role: &str| -> Result<PathBuf, HfDownloadError> {
        if !is_safe_repo_rel_path(rel) {
            return Err(HfDownloadError::DownloadFailed {
                spec: spec_label.to_string(),
                detail: format!("unsafe cached GGUF {role} path '{rel}'"),
            });
        }
        let path = base_dir.join(rel);
        if !path.is_file() {
            return Err(HfDownloadError::DownloadFailed {
                spec: spec_label.to_string(),
                detail: format!("missing cached GGUF {role} '{}'", path.display()),
            });
        }
        let canonical =
            std::fs::canonicalize(&path).map_err(|err| HfDownloadError::DownloadFailed {
                spec: spec_label.to_string(),
                detail: format!(
                    "failed to canonicalize cached GGUF {role} '{}': {err}",
                    path.display()
                ),
            })?;
        if !canonical.starts_with(&canonical_cache_dir) {
            return Err(HfDownloadError::DownloadFailed {
                spec: spec_label.to_string(),
                detail: format!(
                    "cached GGUF {role} '{}' escapes HF cache root '{}'",
                    path.display(),
                    canonical_cache_dir.display()
                ),
            });
        }
        Ok(path)
    };

    let mut primary_path = None;
    for rel in &selected.shards {
        let verified = verify_contained_file(rel, "shard")?;
        if primary_path.is_none() {
            primary_path = Some(verified);
        }
    }
    let primary_path = primary_path.unwrap();
    let ple_path = match selected.ple_file.as_deref() {
        Some(rel) => Some(verify_contained_file(rel, "PLE shard")?),
        None => None,
    };
    let mmproj_path = match selected.mmproj_file.as_deref() {
        Some(rel) => Some(verify_contained_file(rel, "mmproj file")?),
        None => None,
    };
    let drafter_path = match selected.drafter_file.as_deref() {
        Some(rel) => Some(verify_contained_file(rel, "drafter file")?),
        None => None,
    };

    let first_gguf = blocks::gguf::GgufFile::open(&primary_path).map_err(|err| {
        HfDownloadError::DownloadFailed {
            spec: spec_label.to_string(),
            detail: format!(
                "invalid cached GGUF primary shard '{}': {err}",
                primary_path.display()
            ),
        }
    })?;
    let declared_split_count = first_gguf
        .split_count()
        .map_err(|err| HfDownloadError::DownloadFailed {
            spec: spec_label.to_string(),
            detail: format!(
                "invalid split.count in GGUF primary shard '{}': {err}",
                primary_path.display()
            ),
        })?
        .unwrap_or(1);

    let aux_slice = ple_path.as_slice();
    let shard_set =
        blocks::gguf::GgufShardSet::open_with_auxiliary(&primary_path, aux_slice).map_err(
            |err| HfDownloadError::DownloadFailed {
                spec: spec_label.to_string(),
                detail: format!(
                    "incomplete or mismatched GGUF shards for '{spec_label}' (declared split.count = {declared_split_count}): {err}"
                ),
            },
        )?;

    // Explicitly verify every shard in `shard_set` matches Shard 1's `split_count()`
    // when `split_count > 1`, guarding against partial caches or mismatched versions.
    if declared_split_count > 1 {
        let total_split_shards = shard_set
            .shards()
            .iter()
            .filter(|s| s.split_count().ok().flatten().is_some())
            .count();
        let has_ple_tail = ple_path.is_some()
            && shard_set.backbone_shards().len() + 1 == usize::from(declared_split_count);
        if !has_ple_tail && total_split_shards < usize::from(declared_split_count) {
            return Err(HfDownloadError::DownloadFailed {
                spec: spec_label.to_string(),
                detail: format!(
                    "incomplete GGUF split set for '{spec_label}': found {total_split_shards} of {declared_split_count} shards"
                ),
            });
        }
    }

    if let Some(ref mmproj) = mmproj_path {
        blocks::gguf::GgufFile::open(mmproj).map_err(|err| HfDownloadError::DownloadFailed {
            spec: spec_label.to_string(),
            detail: format!(
                "invalid cached GGUF mmproj file '{}': {err}",
                mmproj.display()
            ),
        })?;
    }
    if let Some(ref drafter) = drafter_path {
        blocks::gguf::GgufFile::open(drafter).map_err(|err| HfDownloadError::DownloadFailed {
            spec: spec_label.to_string(),
            detail: format!(
                "invalid cached GGUF drafter file '{}': {err}",
                drafter.display()
            ),
        })?;
    }

    Ok(ResolvedHfModel {
        primary_path,
        ple_path,
        mmproj_path,
        drafter_path,
    })
}

fn resolve_offline_snapshot_dir_with_commit(
    cache_dir: &Path,
    spec: &HfRepoSpec,
) -> Result<(String, PathBuf), HfDownloadError> {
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
        if !is_commit_hash(trimmed) {
            return Err(HfDownloadError::DownloadFailed {
                spec: label,
                detail: format!(
                    "offline cache ref '{}' does not contain a valid 40-hex commit hash",
                    ref_file.display()
                ),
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
    Ok((commit_hash, resolved_dir))
}

#[cfg_attr(not(test), allow(dead_code))]
fn resolve_offline_snapshot_dir(
    cache_dir: &Path,
    spec: &HfRepoSpec,
) -> Result<PathBuf, HfDownloadError> {
    resolve_offline_snapshot_dir_with_commit(cache_dir, spec).map(|(_, dir)| dir)
}

/// Resolve and validate an offline cached Hugging Face snapshot (supporting both
/// SafeTensors checkpoints and `:variant` GGUF repositories).
///
/// For GGUF repositories, verifies all `1..=split.count` shards exist on disk
/// and match Shard 1's `split_count()`, failing with an actionable error if any
/// shard is missing or mismatched.
pub fn resolve_offline_snapshot_model(
    cache_dir: &Path,
    spec: &HfRepoSpec,
) -> Result<ResolvedHfModel, HfDownloadError> {
    let (commit_hash, resolved_dir) = resolve_offline_snapshot_dir_with_commit(cache_dir, spec)?;
    if spec.variant().is_none() && resolved_dir.join("config.json").is_file() {
        return Ok(ResolvedHfModel {
            primary_path: resolved_dir,
            ple_path: None,
            mmproj_path: None,
            drafter_path: None,
        });
    }
    let gguf_files = collect_local_gguf_repo_files(&resolved_dir);
    if spec.variant().is_none() && gguf_files.is_empty() {
        return Ok(ResolvedHfModel {
            primary_path: resolved_dir,
            ple_path: None,
            mmproj_path: None,
            drafter_path: None,
        });
    }
    let label = spec.to_string();
    if spec.variant().is_none() {
        if let Some(remote_variants) =
            read_gguf_variant_count_sidecar(cache_dir, spec, &commit_hash)
        {
            if remote_variants > 1 {
                return Err(HfDownloadError::GgufVariantSelection {
                    spec: label,
                    requested_variant: None,
                    available_variants: Vec::new(),
                    detail: format!(
                        "remote repository has {remote_variants} GGUF variants; specify one as <owner>/<repo>:<variant>"
                    ),
                });
            }
        }
    }
    let selected = select_gguf_variant(&gguf_files, spec.variant(), &label)?;
    verify_local_gguf_selection(cache_dir, &resolved_dir, &selected, &label)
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

fn filter_repo_siblings(
    siblings: &[RepoSibling],
    subdir: Option<&str>,
    spec_label: &str,
) -> Result<Vec<(String, u64)>, HfDownloadError> {
    let mut seen: HashSet<&str> = HashSet::new();
    let mut matched: Vec<(String, u64)> = Vec::new();
    for sibling in siblings {
        if !is_safe_repo_rel_path(&sibling.rfilename) {
            return Err(HfDownloadError::DownloadFailed {
                spec: spec_label.to_string(),
                detail: format!("unsafe remote repository path '{}'", sibling.rfilename),
            });
        }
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
    Ok(matched)
}

fn plan_snapshot_download(snapshot_root: &Path, files: &[PlannedRepoFile]) -> SnapshotDownloadPlan {
    let mut cached_files = Vec::new();
    let mut cached_bytes = 0u64;
    let mut pending_small = Vec::new();
    let mut pending_large_xet = Vec::new();
    let mut pending_large_http = Vec::new();
    let mut pending_bytes = 0u64;

    let canonical_blobs_dir = snapshot_root
        .parent()
        .and_then(Path::parent)
        .map(|repo_dir| repo_dir.join("blobs"))
        .and_then(|d| std::fs::canonicalize(d).ok());

    for file in files {
        let pointer = snapshot_root.join(&file.path);
        let cached_disk_len = if pointer.exists() {
            let disk_len = std::fs::metadata(&pointer).map(|m| m.len()).unwrap_or(0);
            if (file.size_bytes == 0 && disk_len > 0)
                || (file.size_bytes > 0 && disk_len == file.size_bytes)
            {
                Some(disk_len)
            } else {
                // Remove mismatched/truncated cached snapshot pointer (and any
                // truncated backing blob inside `blobs/`) so the file is re-downloaded.
                let blob_target = std::fs::symlink_metadata(&pointer)
                    .ok()
                    .filter(|m| m.file_type().is_symlink())
                    .and_then(|_| std::fs::canonicalize(&pointer).ok())
                    .filter(|target| {
                        canonical_blobs_dir
                            .as_ref()
                            .is_some_and(|blobs| target.starts_with(blobs))
                    });
                let _ = std::fs::remove_file(&pointer);
                if let Some(blob_path) = blob_target {
                    let _ = std::fs::remove_file(blob_path);
                }
                None
            }
        } else {
            None
        };
        if let Some(disk_len) = cached_disk_len {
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

/// Optional logging, live-progress, and selective-download wiring for Hugging Face Hub downloads.
#[derive(Clone, Default)]
pub struct HfDownloadOptions {
    /// Served model label attached to `[hub]` structured logs (`model=<name>`).
    pub log_model: Option<String>,
    /// Optional sink mirrored alongside `[hub]` logs for streaming clients
    /// (such as `genie attach --preload`).
    pub on_progress: Option<DownloadProgressCallback>,
    /// Skip downloading bundled GGUF drafter sidecars (`dfly-*.gguf` / `dspark-*.gguf`)
    /// when `--no-speculative` is set or an explicit drafter override is active.
    pub skip_bundled_drafter: bool,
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
    download_hf_repo_model_inner(client, spec, options, offline, cancel)
        .await
        .map(|resolved| resolved.primary_path)
}

async fn download_hf_repo_model_inner(
    client: &HFClient,
    spec: &HfRepoSpec,
    options: &HfDownloadOptions,
    offline: bool,
    cancel: Option<Arc<AtomicBool>>,
) -> Result<ResolvedHfModel, HfDownloadError> {
    download_hf_repo_model_inner_with_policy(
        client,
        spec,
        options,
        offline,
        cancel,
        FileDownloadPolicy::from_env(),
    )
    .await
}

#[cfg(test)]
async fn download_hf_repo_inner_with_policy(
    client: &HFClient,
    spec: &HfRepoSpec,
    options: &HfDownloadOptions,
    offline: bool,
    cancel: Option<Arc<AtomicBool>>,
    policy: FileDownloadPolicy,
) -> Result<PathBuf, HfDownloadError> {
    download_hf_repo_model_inner_with_policy(client, spec, options, offline, cancel, policy)
        .await
        .map(|resolved| resolved.primary_path)
}

type PathMetaMap = HashMap<String, (u64, bool, Option<String>)>;

async fn fetch_paths_info_metadata(
    repo: &hf_hub::repository::HFRepository<hf_hub::repository::RepoTypeModel>,
    paths: &[String],
    commit_hash: &str,
    spec_label: &str,
    cancel: Option<&AtomicBool>,
) -> Result<PathMetaMap, HfDownloadError> {
    let mut path_meta: PathMetaMap = HashMap::with_capacity(paths.len());
    for chunk in paths.chunks(PATHS_INFO_BATCH_SIZE) {
        if is_canceled(cancel) {
            return Err(HfDownloadError::Canceled {
                spec: spec_label.to_string(),
            });
        }
        let entries = repo
            .get_paths_info()
            .paths(chunk.to_vec())
            .revision(commit_hash.to_string())
            .send()
            .await
            .map_err(|err| HfDownloadError::DownloadFailed {
                spec: spec_label.to_string(),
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
    Ok(path_meta)
}

struct RemoteSnapshotSiblings {
    commit_hash: String,
    matched_siblings: Vec<(String, u64)>,
}

struct RemoteGgufSelection {
    selected: SelectedGgufFiles,
    gguf_meta: PathMetaMap,
    size_by_rel: HashMap<String, u64>,
    fallback_by_repo_path: HashMap<String, u64>,
}

async fn fetch_repo_snapshot_siblings(
    repo: &hf_hub::repository::HFRepository<hf_hub::repository::RepoTypeModel>,
    spec: &HfRepoSpec,
    label: &str,
    cancel: Option<&AtomicBool>,
) -> Result<RemoteSnapshotSiblings, HfDownloadError> {
    let requested_revision = spec.revision().unwrap_or(DEFAULT_REVISION);
    let info = repo
        .info()
        .maybe_revision(spec.revision().map(str::to_string))
        .send()
        .await
        .map_err(|err| HfDownloadError::DownloadFailed {
            spec: label.to_string(),
            detail: format!("failed to query HF repository metadata: {err}"),
        })?;
    if is_canceled(cancel) {
        return Err(HfDownloadError::Canceled {
            spec: label.to_string(),
        });
    }

    let commit_hash = info
        .sha
        .filter(|sha| !sha.trim().is_empty())
        .or_else(|| is_commit_hash(requested_revision).then(|| requested_revision.to_string()))
        .ok_or_else(|| HfDownloadError::DownloadFailed {
            spec: label.to_string(),
            detail: format!("HF repository metadata for '{label}' returned no commit sha"),
        })?;

    let siblings = info.siblings.unwrap_or_default();
    let matched_siblings = filter_repo_siblings(&siblings, spec.subdir(), label)?;
    if matched_siblings.is_empty() {
        return match spec.subdir() {
            Some(subdir) => Err(HfDownloadError::EmptySubdir {
                spec: label.to_string(),
                subdir: subdir.to_string(),
            }),
            None => Err(HfDownloadError::DownloadFailed {
                spec: label.to_string(),
                detail: "repository snapshot matched zero files".to_string(),
            }),
        };
    }

    Ok(RemoteSnapshotSiblings {
        commit_hash,
        matched_siblings,
    })
}

async fn resolve_remote_gguf_selection(
    repo: &hf_hub::repository::HFRepository<hf_hub::repository::RepoTypeModel>,
    spec: &HfRepoSpec,
    commit_hash: &str,
    matched_siblings: &[(String, u64)],
    label: &str,
    cancel: Option<&AtomicBool>,
) -> Result<RemoteGgufSelection, HfDownloadError> {
    let gguf_siblings: Vec<(String, u64)> = matched_siblings
        .iter()
        .filter(|(path, _)| is_gguf_path(path))
        .cloned()
        .collect();
    let gguf_paths: Vec<String> = gguf_siblings.iter().map(|(p, _)| p.clone()).collect();
    let gguf_meta = if gguf_paths.is_empty() {
        HashMap::new()
    } else {
        fetch_paths_info_metadata(repo, &gguf_paths, commit_hash, label, cancel).await?
    };

    let mut size_by_rel: HashMap<String, u64> = HashMap::new();
    let mut scoped_gguf_files: Vec<RemoteRepoFile> = Vec::new();
    for (repo_path, fallback_size) in &gguf_siblings {
        let Some(rel) = strip_repo_subdir(repo_path, spec.subdir()) else {
            continue;
        };
        let size_bytes = gguf_meta
            .get(repo_path)
            .map(|(sz, _, _)| (*sz).max(*fallback_size))
            .unwrap_or(*fallback_size);
        size_by_rel.insert(rel.to_string(), size_bytes);
        scoped_gguf_files.push(RemoteRepoFile {
            path: rel.to_string(),
            size_bytes,
        });
    }

    let selected = select_gguf_variant(&scoped_gguf_files, spec.variant(), label)?;
    let fallback_by_repo_path: HashMap<String, u64> = gguf_siblings.into_iter().collect();

    Ok(RemoteGgufSelection {
        selected,
        gguf_meta,
        size_by_rel,
        fallback_by_repo_path,
    })
}

async fn download_hf_repo_model_inner_with_policy(
    client: &HFClient,
    spec: &HfRepoSpec,
    options: &HfDownloadOptions,
    offline: bool,
    cancel: Option<Arc<AtomicBool>>,
    policy: FileDownloadPolicy,
) -> Result<ResolvedHfModel, HfDownloadError> {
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
        let cache_dir = client.cache_dir().to_path_buf();
        let spec_owned = spec.clone();
        let label_for_join = label.clone();
        let resolved = tokio::task::spawn_blocking(move || {
            resolve_offline_snapshot_model(&cache_dir, &spec_owned)
        })
        .await
        .map_err(|err| HfDownloadError::DownloadFailed {
            spec: label_for_join,
            detail: format!("offline snapshot resolution task failed: {err}"),
        })??;
        metal::log::emit(
            metal::log::LogLevel::Debug,
            metal::log::LogDomain::Hub,
            options.log_model.as_deref(),
            format_args!(
                "resolved {label} (offline) -> {}",
                resolved.primary_path.display()
            ),
        );
        return Ok(resolved);
    }

    let repo = client.model(spec.owner(), spec.repo_name());
    let requested_revision = spec.revision().unwrap_or(DEFAULT_REVISION);
    let RemoteSnapshotSiblings {
        commit_hash,
        matched_siblings,
    } = fetch_repo_snapshot_siblings(&repo, spec, &label, cancel.as_deref()).await?;
    let scoped_rel_refs: Vec<&str> = matched_siblings
        .iter()
        .filter_map(|(path, _)| strip_repo_subdir(path, spec.subdir()))
        .collect();
    let has_config_json = scoped_rel_refs.contains(&"config.json");
    let has_gguf = scoped_rel_refs.iter().any(|p| is_gguf_path(p));
    let is_gguf_mode = spec.variant().is_some() || (!has_config_json && has_gguf);

    let (target_siblings, mut path_meta, gguf_selection): (
        Vec<(String, u64)>,
        PathMetaMap,
        Option<SelectedGgufFiles>,
    ) = if is_gguf_mode {
        let RemoteGgufSelection {
            mut selected,
            gguf_meta,
            fallback_by_repo_path,
            ..
        } = resolve_remote_gguf_selection(
            &repo,
            spec,
            &commit_hash,
            &matched_siblings,
            &label,
            cancel.as_deref(),
        )
        .await?;
        if options.skip_bundled_drafter {
            selected.drafter_file = None;
        }
        let mut selected_rel_paths: Vec<String> = Vec::new();
        let mut seen: HashSet<String> = HashSet::new();
        for rel in &selected.shards {
            let repo_path = join_repo_path(spec.subdir(), rel);
            if seen.insert(repo_path.clone()) {
                selected_rel_paths.push(repo_path);
            }
        }
        if let Some(ref ple) = selected.ple_file {
            let repo_path = join_repo_path(spec.subdir(), ple);
            if seen.insert(repo_path.clone()) {
                selected_rel_paths.push(repo_path);
            }
        }
        if let Some(ref mmproj) = selected.mmproj_file {
            let repo_path = join_repo_path(spec.subdir(), mmproj);
            if seen.insert(repo_path.clone()) {
                selected_rel_paths.push(repo_path);
            }
        }
        if let Some(ref drafter) = selected.drafter_file {
            let repo_path = join_repo_path(spec.subdir(), drafter);
            if seen.insert(repo_path.clone()) {
                selected_rel_paths.push(repo_path);
            }
        }
        let target_siblings = selected_rel_paths
            .into_iter()
            .map(|p| {
                let fb = fallback_by_repo_path.get(&p).copied().unwrap_or(0);
                (p, fb)
            })
            .collect();
        (target_siblings, gguf_meta, Some(selected))
    } else {
        // Fetch exact file sizes and Xet backing metadata in batches so resumed
        // progress totals and per-wave concurrency are accurate before downloading.
        let matched_paths: Vec<String> = matched_siblings
            .iter()
            .map(|(path, _)| path.clone())
            .collect();
        let meta = fetch_paths_info_metadata(
            &repo,
            &matched_paths,
            &commit_hash,
            &label,
            cancel.as_deref(),
        )
        .await?;
        (matched_siblings, meta, None)
    };

    let planned_files: Vec<PlannedRepoFile> = target_siblings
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

    if let Some(selected) = gguf_selection {
        let cache_dir = client.cache_dir().to_path_buf();
        let resolved_dir_owned = resolved_dir.clone();
        let selected_owned = selected.clone();
        let label_owned = label.clone();
        let resolved = tokio::task::spawn_blocking(move || {
            verify_local_gguf_selection(
                &cache_dir,
                &resolved_dir_owned,
                &selected_owned,
                &label_owned,
            )
        })
        .await
        .map_err(|err| HfDownloadError::DownloadFailed {
            spec: label.clone(),
            detail: format!("local GGUF verification task failed: {err}"),
        })??;
        write_gguf_variant_count_sidecar(
            client.cache_dir(),
            spec,
            &commit_hash,
            selected.selectable_variant_count,
        )
        .map_err(|err| HfDownloadError::DownloadFailed {
            spec: label.clone(),
            detail: format!("failed to persist HF GGUF variant metadata sidecar: {err}"),
        })?;
        // Update `refs/<revision>` only after every GGUF shard and auxiliary
        // file has been verified on disk.
        if !is_commit_hash(requested_revision) {
            write_repo_ref(client.cache_dir(), spec, requested_revision, &commit_hash).map_err(
                |err| HfDownloadError::DownloadFailed {
                    spec: label.clone(),
                    detail: format!("failed to update HF cache ref '{requested_revision}': {err}"),
                },
            )?;
        }
        metal::log::emit(
            metal::log::LogLevel::Debug,
            metal::log::LogDomain::Hub,
            options.log_model.as_deref(),
            format_args!("resolved {label} -> {}", resolved.primary_path.display()),
        );
        return Ok(resolved);
    }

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

    check_gguf_only_hf_dir(spec, &resolved_dir)?;

    metal::log::emit(
        metal::log::LogLevel::Debug,
        metal::log::LogDomain::Hub,
        options.log_model.as_deref(),
        format_args!("resolved {label} -> {}", resolved_dir.display()),
    );
    Ok(ResolvedHfModel {
        primary_path: resolved_dir,
        ple_path: None,
        mmproj_path: None,
        drafter_path: None,
    })
}

/// Resolve an optional model spec and optional drafter spec asynchronously using
/// one shared [`HFClient`], returning structured [`ResolvedHfModel`] paths.
#[allow(dead_code)]
pub async fn download_hf_model_specs_async(
    model_spec: Option<&HfRepoSpec>,
    drafter_spec: Option<&HfRepoSpec>,
) -> Result<(Option<ResolvedHfModel>, Option<ResolvedHfModel>), HfDownloadError> {
    download_hf_model_specs_async_with_options(
        model_spec,
        drafter_spec,
        &HfDownloadOptions::default(),
    )
    .await
}

/// Resolve an optional model spec and optional drafter spec asynchronously using
/// one shared [`HFClient`] with explicit logging and progress options, returning
/// structured [`ResolvedHfModel`] paths.
pub async fn download_hf_model_specs_async_with_options(
    model_spec: Option<&HfRepoSpec>,
    drafter_spec: Option<&HfRepoSpec>,
    options: &HfDownloadOptions,
) -> Result<(Option<ResolvedHfModel>, Option<ResolvedHfModel>), HfDownloadError> {
    download_hf_model_specs_async_inner(model_spec, drafter_spec, options, None).await
}

async fn download_hf_model_specs_async_inner(
    model_spec: Option<&HfRepoSpec>,
    drafter_spec: Option<&HfRepoSpec>,
    options: &HfDownloadOptions,
    cancel: Option<Arc<AtomicBool>>,
) -> Result<(Option<ResolvedHfModel>, Option<ResolvedHfModel>), HfDownloadError> {
    if model_spec.is_none() && drafter_spec.is_none() {
        return Ok((None, None));
    }
    let client = HFClient::new().map_err(|err| HfDownloadError::ClientInit(err.to_string()))?;
    let offline = is_hf_offline();
    let model = match model_spec {
        Some(spec) => Some(
            download_hf_repo_model_inner(&client, spec, options, offline, cancel.clone()).await?,
        ),
        None => None,
    };
    let drafter = match drafter_spec {
        Some(spec) => {
            Some(download_hf_repo_model_inner(&client, spec, options, offline, cancel).await?)
        }
        None => None,
    };
    Ok((model, drafter))
}

/// Resolve an optional model spec and optional drafter spec on a dedicated tokio
/// runtime that is shut down when `cancel` is set, returning structured
/// [`ResolvedHfModel`] paths.
pub fn download_hf_model_specs_cancelable(
    model_spec: Option<&HfRepoSpec>,
    drafter_spec: Option<&HfRepoSpec>,
    cancel: &AtomicBool,
) -> Result<(Option<ResolvedHfModel>, Option<ResolvedHfModel>), HfDownloadError> {
    download_hf_model_specs_cancelable_with_options(
        model_spec,
        drafter_spec,
        cancel,
        &HfDownloadOptions::default(),
    )
}

/// Resolve an optional model spec and optional drafter spec on a dedicated tokio
/// runtime with explicit logging and live-progress options, returning structured
/// [`ResolvedHfModel`] paths.
pub fn download_hf_model_specs_cancelable_with_options(
    model_spec: Option<&HfRepoSpec>,
    drafter_spec: Option<&HfRepoSpec>,
    cancel: &AtomicBool,
    options: &HfDownloadOptions,
) -> Result<(Option<ResolvedHfModel>, Option<ResolvedHfModel>), HfDownloadError> {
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
        let result = download_hf_model_specs_async_inner(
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
/// single lightweight `current_thread` tokio runtime, returning structured
/// [`ResolvedHfModel`] paths.
pub fn download_hf_model_specs_blocking(
    model_spec: Option<&HfRepoSpec>,
    drafter_spec: Option<&HfRepoSpec>,
) -> Result<(Option<ResolvedHfModel>, Option<ResolvedHfModel>), HfDownloadError> {
    download_hf_model_specs_blocking_with_options(
        model_spec,
        drafter_spec,
        &HfDownloadOptions::default(),
    )
}

/// Resolve an optional model spec and optional drafter spec synchronously with
/// explicit [`HfDownloadOptions`] via a single `current_thread` tokio runtime.
pub fn download_hf_model_specs_blocking_with_options(
    model_spec: Option<&HfRepoSpec>,
    drafter_spec: Option<&HfRepoSpec>,
    options: &HfDownloadOptions,
) -> Result<(Option<ResolvedHfModel>, Option<ResolvedHfModel>), HfDownloadError> {
    if model_spec.is_none() && drafter_spec.is_none() {
        return Ok((None, None));
    }
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .map_err(|err| HfDownloadError::RuntimeInit(err.to_string()))?;
    runtime.block_on(download_hf_model_specs_async_with_options(
        model_spec,
        drafter_spec,
        options,
    ))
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
    let (model, drafter) =
        download_hf_model_specs_async_with_options(model_spec, drafter_spec, options).await?;
    Ok((
        model.map(|m| m.primary_path),
        drafter.map(|m| m.primary_path),
    ))
}

/// Resolve an optional model spec and optional drafter spec on a dedicated tokio
/// runtime that is shut down when `cancel` is set.
///
/// Dropping an `hf-hub` download future leaves its Xet transfer running in the
/// background, so cancellation must tear down the runtime that owns it. The
/// partial `*.incomplete` blobs stay in the cache.
#[cfg(test)]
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
#[cfg(test)]
pub fn download_hf_specs_cancelable_with_options(
    model_spec: Option<&HfRepoSpec>,
    drafter_spec: Option<&HfRepoSpec>,
    cancel: &AtomicBool,
    options: &HfDownloadOptions,
) -> Result<(Option<PathBuf>, Option<PathBuf>), HfDownloadError> {
    let (model, drafter) =
        download_hf_model_specs_cancelable_with_options(model_spec, drafter_spec, cancel, options)?;
    Ok((
        model.map(|m| m.primary_path),
        drafter.map(|m| m.primary_path),
    ))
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

/// Check if a Hugging Face repo spec already has a complete local snapshot
/// (returning [`ResolvedHfModel`] for both SafeTensors and GGUF repositories).
pub fn resolve_cached_hf_model(spec: &HfRepoSpec) -> Option<ResolvedHfModel> {
    let hub_dir = resolve_hf_hub_cache_dir()?;
    resolve_cached_hf_model_in(&hub_dir, spec)
}

fn resolve_cached_hf_model_in(hub_dir: &Path, spec: &HfRepoSpec) -> Option<ResolvedHfModel> {
    let repo_dir = repo_cache_dir(hub_dir, spec);
    let snapshots_dir = repo_dir.join("snapshots");
    if !snapshots_dir.is_dir() {
        return None;
    }

    let rev = spec.revision().unwrap_or(DEFAULT_REVISION);
    let mut candidate_roots: Vec<(String, PathBuf)> = Vec::new();
    let ref_file = repo_dir.join("refs").join(rev);
    if let Ok(commit) = std::fs::read_to_string(&ref_file) {
        let trimmed = commit.trim();
        if is_commit_hash(trimmed) {
            candidate_roots.push((trimmed.to_string(), snapshots_dir.join(trimmed)));
        }
    }
    // Direct commit SHA revision (not under refs/).
    if is_commit_hash(rev) {
        candidate_roots.push((rev.to_string(), snapshots_dir.join(rev)));
    }

    let label = spec.to_string();
    for (commit_hash, root) in candidate_roots {
        let resolved = match spec.subdir() {
            Some(subdir) => root.join(subdir),
            None => root,
        };
        let has_config_json = resolved.join("config.json").is_file();
        if spec.variant().is_none()
            && has_config_json
            && dir_has_safetensors(&resolved)
            && indexed_shards_complete(&resolved)
        {
            return Some(ResolvedHfModel {
                primary_path: resolved,
                ple_path: None,
                mmproj_path: None,
                drafter_path: None,
            });
        }
        if spec.variant().is_some() || !has_config_json {
            if spec.variant().is_none()
                && read_gguf_variant_count_sidecar(hub_dir, spec, &commit_hash)
                    .is_some_and(|count| count > 1)
            {
                continue;
            }
            let gguf_files = collect_local_gguf_repo_files(&resolved);
            if !gguf_files.is_empty() {
                if let Ok(selected) = select_gguf_variant(&gguf_files, spec.variant(), &label) {
                    if let Ok(model) =
                        verify_local_gguf_selection(hub_dir, &resolved, &selected, &label)
                    {
                        return Some(model);
                    }
                }
            }
        }
    }
    None
}

/// Check if a Hugging Face repo spec already has a complete snapshot directory
/// on local disk (`config.json`, at least one `.safetensors` file, and every
/// shard referenced by any `*.safetensors.index.json` present) or complete cached
/// GGUF primary shard.
pub fn resolve_cached_hf_snapshot(spec: &HfRepoSpec) -> Option<PathBuf> {
    let hub_dir = resolve_hf_hub_cache_dir()?;
    resolve_cached_hf_snapshot_in(&hub_dir, spec)
}

fn resolve_cached_hf_snapshot_in(hub_dir: &Path, spec: &HfRepoSpec) -> Option<PathBuf> {
    resolve_cached_hf_model_in(hub_dir, spec).map(|m| m.primary_path)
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

    if spec.variant().is_some() {
        return Err(HfDownloadError::DownloadFailed {
            spec: label,
            detail: "GGUF :variant specs require GGUF metadata inspection rather than SafeTensors config.json fetch".to_string(),
        });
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

/// Default initial HTTP `Range` prefix size for remote GGUF header inspection (`1 MiB`).
const DEFAULT_REMOTE_GGUF_HEADER_BYTES: u64 = 1024 * 1024;

/// Maximum bounded HTTP `Range` header inspection cap (`64 MiB`).
const MAX_REMOTE_GGUF_HEADER_BYTES: u64 = 64 * 1024 * 1024;

/// Safety limits mirroring `blocks::gguf` during zero-allocation GGUF v3 header pre-scan.
const MAX_GGUF_HEADER_STRING_BYTES: u64 = 1024 * 1024 * 1024;
const MAX_GGUF_HEADER_ARRAY_ELEMENTS: u64 = 1024 * 1024 * 1024;
const MAX_GGUF_HEADER_ARRAY_DEPTH: usize = 8;

/// Lightweight metadata fetched for an uncached GGUF repository via bounded
/// HTTP `Range` requests without downloading any tensor payload bytes.
#[derive(Debug, Clone)]
#[allow(dead_code)]
pub struct RemoteGgufMetadata {
    pub spec: HfRepoSpec,
    pub revision: String,
    pub primary_path: String,
    pub primary_size_bytes: u64,
    pub backbone_shards: Vec<(String, u64)>,
    pub shard_set: blocks::gguf::GgufShardSet,
    pub ple_path: Option<String>,
    pub ple_size_bytes: Option<u64>,
    pub mmproj_path: Option<String>,
    pub mmproj_size_bytes: Option<u64>,
    pub mmproj_file: Option<blocks::gguf::GgufFile>,
    pub drafter_path: Option<String>,
    pub drafter_size_bytes: Option<u64>,
    pub drafter_file: Option<blocks::gguf::GgufFile>,
}

/// Parse an RFC 9110 §14.4 `Content-Range: bytes <first>-<last>/<total-or-*>` header.
fn parse_content_range(
    headers: &reqwest::header::HeaderMap,
) -> Result<(u64, u64, Option<u64>), String> {
    let raw = headers
        .get(reqwest::header::CONTENT_RANGE)
        .ok_or_else(|| "missing Content-Range header on HTTP 206 response".to_string())?
        .to_str()
        .map_err(|_| "non-ASCII Content-Range header on HTTP 206 response".to_string())?
        .trim();
    let rest = if raw.len() >= 6 && raw.as_bytes()[..6].eq_ignore_ascii_case(b"bytes ") {
        raw[6..].trim()
    } else {
        return Err(format!("unsupported Content-Range unit in '{raw}'"));
    };
    let (range_part, total_part) = rest
        .split_once('/')
        .ok_or_else(|| format!("malformed Content-Range header '{raw}'"))?;
    let (first_str, last_str) = range_part
        .trim()
        .split_once('-')
        .ok_or_else(|| format!("malformed Content-Range byte range in '{raw}'"))?;
    let first = first_str
        .trim()
        .parse::<u64>()
        .map_err(|_| format!("invalid Content-Range start in '{raw}'"))?;
    let last = last_str
        .trim()
        .parse::<u64>()
        .map_err(|_| format!("invalid Content-Range end in '{raw}'"))?;
    if first > last {
        return Err(format!("inverted Content-Range bounds in '{raw}'"));
    }
    let total = match total_part.trim() {
        "*" => None,
        digits => {
            let parsed = digits
                .parse::<u64>()
                .map_err(|_| format!("invalid Content-Range total length in '{raw}'"))?;
            if parsed <= last {
                return Err(format!(
                    "Content-Range end {last} out of bounds for total length {parsed}"
                ));
            }
            Some(parsed)
        }
    };
    Ok((first, last, total))
}

#[derive(Debug)]
enum GgufHeaderPrescanError {
    Truncated,
    ExceedsCap(String),
    Invalid(String),
}

struct GgufHeaderPrescanner<'a> {
    buf: &'a [u8],
    pos: usize,
    max_bytes: u64,
}

impl<'a> GgufHeaderPrescanner<'a> {
    fn new(buf: &'a [u8], max_bytes: u64) -> Self {
        Self {
            buf,
            pos: 0,
            max_bytes,
        }
    }

    fn check_span(&self, needed: u64, context: &'static str) -> Result<(), GgufHeaderPrescanError> {
        let pos_u64 = self.pos as u64;
        let end = pos_u64.checked_add(needed).ok_or_else(|| {
            GgufHeaderPrescanError::Invalid(format!("{context} byte length overflow"))
        })?;
        if end > self.max_bytes {
            return Err(GgufHeaderPrescanError::ExceedsCap(format!(
                "{context} requires {end} bytes (> {} cap)",
                self.max_bytes
            )));
        }
        let available = (self.buf.len() - self.pos) as u64;
        if needed > available {
            return Err(GgufHeaderPrescanError::Truncated);
        }
        Ok(())
    }

    fn skip(&mut self, count: u64, context: &'static str) -> Result<(), GgufHeaderPrescanError> {
        self.check_span(count, context)?;
        let count_usize = usize::try_from(count)
            .map_err(|_| GgufHeaderPrescanError::Invalid(format!("{context} size overflow")))?;
        self.pos += count_usize;
        Ok(())
    }

    fn read_array<const N: usize>(
        &mut self,
        context: &'static str,
    ) -> Result<[u8; N], GgufHeaderPrescanError> {
        self.check_span(N as u64, context)?;
        let mut out = [0u8; N];
        out.copy_from_slice(&self.buf[self.pos..self.pos + N]);
        self.pos += N;
        Ok(out)
    }

    fn read_u8(&mut self, context: &'static str) -> Result<u8, GgufHeaderPrescanError> {
        Ok(self.read_array::<1>(context)?[0])
    }

    fn read_u32(&mut self, context: &'static str) -> Result<u32, GgufHeaderPrescanError> {
        Ok(u32::from_le_bytes(self.read_array::<4>(context)?))
    }

    fn read_u64(&mut self, context: &'static str) -> Result<u64, GgufHeaderPrescanError> {
        Ok(u64::from_le_bytes(self.read_array::<8>(context)?))
    }

    fn scan_string(&mut self, context: &'static str) -> Result<(), GgufHeaderPrescanError> {
        let len = self.read_u64(context)?;
        if len > MAX_GGUF_HEADER_STRING_BYTES {
            return Err(GgufHeaderPrescanError::Invalid(format!(
                "{context} length {len} exceeds maximum ({MAX_GGUF_HEADER_STRING_BYTES})"
            )));
        }
        self.skip(len, context)
    }

    fn scan_value(&mut self, raw_type: u32, depth: usize) -> Result<(), GgufHeaderPrescanError> {
        match raw_type {
            0 | 1 => self.skip(1, "metadata int8"),
            2 | 3 => self.skip(2, "metadata int16"),
            4..=6 => self.skip(4, "metadata scalar32"),
            7 => {
                let b = self.read_u8("metadata bool")?;
                if b > 1 {
                    return Err(GgufHeaderPrescanError::Invalid(format!(
                        "invalid GGUF bool byte {b}"
                    )));
                }
                Ok(())
            }
            8 => self.scan_string("metadata string"),
            9 => self.scan_array(depth),
            10..=12 => self.skip(8, "metadata scalar64"),
            other => Err(GgufHeaderPrescanError::Invalid(format!(
                "unknown GGUF metadata value type {other}"
            ))),
        }
    }

    fn scan_array(&mut self, depth: usize) -> Result<(), GgufHeaderPrescanError> {
        if depth >= MAX_GGUF_HEADER_ARRAY_DEPTH {
            return Err(GgufHeaderPrescanError::Invalid(format!(
                "metadata array nesting depth exceeds limit ({MAX_GGUF_HEADER_ARRAY_DEPTH})"
            )));
        }
        let elem_type = self.read_u32("metadata array element type")?;
        let min_elem_bytes: u64 = match elem_type {
            0 | 1 | 7 => 1,
            2 | 3 => 2,
            4..=6 => 4,
            8 | 10..=12 => 8,
            9 => 12,
            other => {
                return Err(GgufHeaderPrescanError::Invalid(format!(
                    "unknown GGUF metadata array element type {other}"
                )));
            }
        };
        let count = self.read_u64("metadata array length")?;
        if count > MAX_GGUF_HEADER_ARRAY_ELEMENTS {
            return Err(GgufHeaderPrescanError::Invalid(format!(
                "metadata array length {count} exceeds limit ({MAX_GGUF_HEADER_ARRAY_ELEMENTS})"
            )));
        }
        let min_bytes = count.checked_mul(min_elem_bytes).ok_or_else(|| {
            GgufHeaderPrescanError::Invalid("metadata array byte size overflow".to_string())
        })?;
        self.check_span(min_bytes, "metadata array payload")?;
        match elem_type {
            0..=6 | 10..=12 => self.skip(min_bytes, "metadata array"),
            7 => {
                let len = usize::try_from(min_bytes).map_err(|_| {
                    GgufHeaderPrescanError::Invalid("metadata bool array size overflow".to_string())
                })?;
                if let Some(&bad) = self.buf[self.pos..self.pos + len].iter().find(|&&b| b > 1) {
                    return Err(GgufHeaderPrescanError::Invalid(format!(
                        "invalid GGUF bool byte {bad} in array"
                    )));
                }
                self.pos += len;
                Ok(())
            }
            8 => {
                for _ in 0..count {
                    self.scan_string("metadata string array element")?;
                }
                Ok(())
            }
            9 => {
                for _ in 0..count {
                    self.scan_array(depth + 1)?;
                }
                Ok(())
            }
            _ => unreachable!(),
        }
    }
}

/// Zero-allocation pre-scan verifying that an entire GGUF v3 header (preamble,
/// KV metadata table including nested arrays/strings, and tensor descriptors)
/// fits within `buf` before passing `buf` to [`blocks::gguf::GgufFile::from_reader`].
///
/// Prevents OOM / `Vec::with_capacity` amplification when `from_reader` is given
/// a large `total_len` (multi-GB remote shard) over a small prefix buffer.
fn prescan_gguf_header_frame(buf: &[u8], max_bytes: u64) -> Result<(), GgufHeaderPrescanError> {
    let mut s = GgufHeaderPrescanner::new(buf, max_bytes);

    let magic = s.read_array::<4>("header magic")?;
    if magic != blocks::gguf::GGUF_MAGIC {
        return Err(GgufHeaderPrescanError::Invalid(format!(
            "invalid GGUF magic {magic:?}"
        )));
    }
    let version = s.read_u32("header version")?;
    if version != blocks::gguf::GGUF_VERSION_3 {
        return Err(GgufHeaderPrescanError::Invalid(format!(
            "unsupported GGUF version {version}"
        )));
    }
    let tensor_count = s.read_u64("header tensor count")?;
    if tensor_count > i64::MAX as u64 || tensor_count > MAX_GGUF_HEADER_ARRAY_ELEMENTS {
        return Err(GgufHeaderPrescanError::Invalid(format!(
            "tensor count {tensor_count} exceeds limit"
        )));
    }
    let kv_count = s.read_u64("header metadata count")?;
    if kv_count > i64::MAX as u64 || kv_count > MAX_GGUF_HEADER_ARRAY_ELEMENTS {
        return Err(GgufHeaderPrescanError::Invalid(format!(
            "metadata count {kv_count} exceeds limit"
        )));
    }

    // Minimum wire sizes: each KV entry needs >= 13 bytes (8 key len + 4 type + >=1 val),
    // and each tensor descriptor needs >= 24 bytes (8 name len + 4 rank + 4 type + 8 offset).
    let min_kv_bytes = kv_count.checked_mul(13).ok_or_else(|| {
        GgufHeaderPrescanError::Invalid("metadata KV table size overflow".to_string())
    })?;
    let min_tensor_bytes = tensor_count.checked_mul(24).ok_or_else(|| {
        GgufHeaderPrescanError::Invalid("tensor descriptor table size overflow".to_string())
    })?;
    let min_total_header_tail = min_kv_bytes.checked_add(min_tensor_bytes).ok_or_else(|| {
        GgufHeaderPrescanError::Invalid("header descriptor size overflow".to_string())
    })?;
    s.check_span(min_total_header_tail, "header tables")?;

    for _ in 0..kv_count {
        s.scan_string("metadata key")?;
        let raw_type = s.read_u32("metadata value type")?;
        s.scan_value(raw_type, 0)?;
    }

    for _ in 0..tensor_count {
        s.scan_string("tensor name")?;
        let rank = s.read_u32("tensor rank")?;
        if rank as usize > blocks::gguf::GGUF_MAX_DIMS {
            return Err(GgufHeaderPrescanError::Invalid(format!(
                "tensor rank {rank} exceeds maximum ({})",
                blocks::gguf::GGUF_MAX_DIMS
            )));
        }
        let dims_and_tail = u64::from(rank) * (std::mem::size_of::<i64>() as u64)
            + (std::mem::size_of::<u32>() as u64)
            + (std::mem::size_of::<u64>() as u64);
        s.skip(dims_and_tail, "tensor descriptor")?;
    }

    Ok(())
}

fn build_gguf_header_http_client(label: &str) -> Result<reqwest::Client, HfDownloadError> {
    reqwest::Client::builder()
        .connect_timeout(HTTP_CONNECT_TIMEOUT)
        .read_timeout(DEFAULT_STALL_TIMEOUT)
        .user_agent(format!("genie/{}", env!("CARGO_PKG_VERSION")))
        .build()
        .map_err(|err| HfDownloadError::DownloadFailed {
            spec: label.to_string(),
            detail: format!("failed to build HTTP client for GGUF header inspection: {err}"),
        })
}

/// Fetch and parse a remote GGUF v3 file's header via bounded HTTP `Range`
/// Test-only helper exercising bounded HTTP Range GGUF header fetch with custom
/// initial/maximum byte bounds without downloading tensor payloads.
#[cfg(test)]
async fn fetch_remote_gguf_header_with_bounds_async(
    client: &HFClient,
    spec: &HfRepoSpec,
    revision: &str,
    repo_path: &str,
    total_len: u64,
    initial_bytes: u64,
    max_bytes: u64,
) -> Result<blocks::gguf::GgufFile, HfDownloadError> {
    let label = spec.to_string();
    let http_client = build_gguf_header_http_client(&label)?;
    let auth_headers = build_auth_headers(resolve_hf_token().as_deref());
    fetch_remote_gguf_header_with_http_client_async(
        client,
        &http_client,
        &auth_headers,
        spec,
        revision,
        repo_path,
        total_len,
        initial_bytes,
        max_bytes,
    )
    .await
}

#[allow(clippy::too_many_arguments)]
async fn fetch_remote_gguf_header_with_http_client_async(
    client: &HFClient,
    http_client: &reqwest::Client,
    auth_headers: &reqwest::header::HeaderMap,
    spec: &HfRepoSpec,
    revision: &str,
    repo_path: &str,
    total_len: u64,
    initial_bytes: u64,
    max_bytes: u64,
) -> Result<blocks::gguf::GgufFile, HfDownloadError> {
    let label = spec.to_string();
    let resolve_url =
        build_resolve_url(client.endpoint(), spec, revision, repo_path).map_err(|detail| {
            HfDownloadError::DownloadFailed {
                spec: label.clone(),
                detail,
            }
        })?;

    let mut known_total: Option<u64> = (total_len > 0).then_some(total_len);
    let mut target_end = initial_bytes.max(1).min(max_bytes);
    if let Some(total) = known_total {
        target_end = target_end.min(total);
    }
    let mut buf: Vec<u8> = Vec::new();

    loop {
        let start = buf.len() as u64;
        if target_end <= start {
            return Err(HfDownloadError::DownloadFailed {
                spec: label,
                detail: format!(
                    "GGUF header for '{repo_path}' exceeds bounded inspection limit ({max_bytes} bytes)"
                ),
            });
        }
        let range_hdr = format!("bytes={start}-{}", target_end - 1);
        let mut response = http_client
            .get(resolve_url.clone())
            .headers(auth_headers.clone())
            .header(reqwest::header::RANGE, range_hdr)
            .send()
            .await
            .map_err(|err| HfDownloadError::DownloadFailed {
                spec: label.clone(),
                detail: format!("failed to fetch GGUF header range for '{repo_path}': {err}"),
            })?;
        let status = response.status();
        let expected_range_len = match status {
            reqwest::StatusCode::PARTIAL_CONTENT => {
                let (first, last, cr_total) =
                    parse_content_range(response.headers()).map_err(|detail| {
                        HfDownloadError::DownloadFailed {
                            spec: label.clone(),
                            detail: format!(
                                "invalid HTTP 206 response for '{repo_path}': {detail}"
                            ),
                        }
                    })?;
                if first != start {
                    return Err(HfDownloadError::DownloadFailed {
                        spec: label,
                        detail: format!(
                            "HTTP 206 Content-Range for '{repo_path}' started at {first}, expected {start}"
                        ),
                    });
                }
                if known_total.is_none() {
                    if let Some(total) = cr_total {
                        known_total = Some(total);
                    }
                }
                let range_len = last - first + 1;
                if start.saturating_add(range_len) > max_bytes {
                    return Err(HfDownloadError::DownloadFailed {
                        spec: label,
                        detail: format!(
                            "HTTP 206 range for '{repo_path}' exceeds {max_bytes}-byte header cap"
                        ),
                    });
                }
                if let Some(cl) = response.content_length() {
                    if start.saturating_add(cl) > max_bytes {
                        return Err(HfDownloadError::DownloadFailed {
                            spec: label,
                            detail: format!(
                                "HTTP 206 Content-Length ({cl} bytes) for '{repo_path}' exceeds {max_bytes}-byte header cap"
                            ),
                        });
                    }
                }
                Some(range_len)
            }
            reqwest::StatusCode::OK => {
                if start > 0 {
                    return Err(HfDownloadError::DownloadFailed {
                        spec: label,
                        detail: format!(
                            "server ignored Range header during GGUF header inspection of '{repo_path}'"
                        ),
                    });
                }
                if let Some(cl) = response.content_length() {
                    if cl > max_bytes {
                        return Err(HfDownloadError::DownloadFailed {
                            spec: label,
                            detail: format!(
                                "server ignored Range header and returned {cl} bytes (> {max_bytes} byte cap) for '{repo_path}'"
                            ),
                        });
                    }
                    if known_total.is_none() {
                        known_total = Some(cl);
                    }
                }
                None
            }
            _ => {
                return Err(HfDownloadError::DownloadFailed {
                    spec: label,
                    detail: format!(
                        "GGUF header range request for '{repo_path}' returned unexpected HTTP {status}"
                    ),
                });
            }
        };

        let mut received_bytes = 0u64;
        while let Some(piece) =
            response
                .chunk()
                .await
                .map_err(|err| HfDownloadError::DownloadFailed {
                    spec: label.clone(),
                    detail: format!("failed to read GGUF header bytes for '{repo_path}': {err}"),
                })?
        {
            if piece.is_empty() {
                continue;
            }
            let next_len = (buf.len() as u64).saturating_add(piece.len() as u64);
            if next_len > max_bytes {
                return Err(HfDownloadError::DownloadFailed {
                    spec: label,
                    detail: if status == reqwest::StatusCode::OK {
                        format!(
                            "server ignored Range header and exceeded {max_bytes}-byte cap while streaming '{repo_path}'"
                        )
                    } else {
                        format!(
                            "HTTP 206 stream exceeded {max_bytes}-byte header cap for '{repo_path}'"
                        )
                    },
                });
            }
            buf.extend_from_slice(&piece);
            received_bytes = received_bytes.saturating_add(piece.len() as u64);
        }

        if received_bytes == 0 {
            return Err(HfDownloadError::DownloadFailed {
                spec: label,
                detail: format!(
                    "empty HTTP Range response while reading GGUF header '{repo_path}'"
                ),
            });
        }
        if let Some(expected) = expected_range_len {
            if received_bytes != expected {
                return Err(HfDownloadError::DownloadFailed {
                    spec: label,
                    detail: format!(
                        "HTTP 206 body for '{repo_path}' ended after {received_bytes} bytes (Content-Range declared {expected} bytes)"
                    ),
                });
            }
        }
        if status == reqwest::StatusCode::OK && known_total.is_none() {
            known_total = Some(buf.len() as u64);
        }

        match prescan_gguf_header_frame(&buf, max_bytes) {
            Ok(()) => {
                // Only pass `u64::MAX` for tensor end-bound checks when the remote
                // file's total byte length is genuinely unknown (`206` with `/*`
                // and `total_len == 0`). Because `prescan_gguf_header_frame` has
                // already verified every header byte fits inside `&buf`, `from_reader`
                // cannot over-allocate.
                let parse_total_len = known_total.unwrap_or(u64::MAX);
                return blocks::gguf::GgufFile::from_reader(
                    std::io::Cursor::new(&buf),
                    parse_total_len,
                )
                .map_err(|err| HfDownloadError::DownloadFailed {
                    spec: label,
                    detail: format!("invalid remote GGUF header in '{repo_path}': {err}"),
                });
            }
            Err(GgufHeaderPrescanError::Truncated) => {
                if status == reqwest::StatusCode::OK {
                    return Err(HfDownloadError::DownloadFailed {
                        spec: label,
                        detail: format!("remote GGUF file '{repo_path}' has a truncated header"),
                    });
                }
                let current_len = buf.len() as u64;
                if known_total.is_some_and(|total| current_len >= total) {
                    return Err(HfDownloadError::DownloadFailed {
                        spec: label,
                        detail: format!(
                            "remote GGUF file '{repo_path}' header is truncated at EOF ({current_len} bytes)"
                        ),
                    });
                }
                if current_len >= max_bytes {
                    return Err(HfDownloadError::DownloadFailed {
                        spec: label,
                        detail: format!(
                            "GGUF header for '{repo_path}' exceeds maximum {max_bytes}-byte Range inspection cap"
                        ),
                    });
                }
                let next_end = target_end.max(current_len.saturating_mul(2)).min(max_bytes);
                target_end = match known_total {
                    Some(total) => next_end.min(total),
                    None => next_end,
                };
            }
            Err(GgufHeaderPrescanError::ExceedsCap(detail)) => {
                return Err(HfDownloadError::DownloadFailed {
                    spec: label,
                    detail: format!(
                        "GGUF header for '{repo_path}' exceeds maximum {max_bytes}-byte Range inspection cap: {detail}"
                    ),
                });
            }
            Err(GgufHeaderPrescanError::Invalid(detail)) => {
                return Err(HfDownloadError::DownloadFailed {
                    spec: label,
                    detail: format!("invalid remote GGUF header in '{repo_path}': {detail}"),
                });
            }
        }
    }
}

/// Fetch lightweight GGUF metadata for an uncached Hugging Face repository via
/// bounded HTTP `Range` header inspection without downloading tensor payloads.
#[cfg(test)]
pub async fn fetch_remote_gguf_metadata_async(
    spec: &HfRepoSpec,
) -> Result<RemoteGgufMetadata, HfDownloadError> {
    fetch_remote_gguf_metadata_with_options_async(spec, false).await
}

/// Like [`fetch_remote_gguf_metadata_async`], optionally skipping remote Range
/// header inspection of bundled GGUF drafters (e.g. under `--no-speculative`).
pub async fn fetch_remote_gguf_metadata_with_options_async(
    spec: &HfRepoSpec,
    skip_bundled_drafter: bool,
) -> Result<RemoteGgufMetadata, HfDownloadError> {
    if is_hf_offline() {
        return Err(HfDownloadError::DownloadFailed {
            spec: spec.to_string(),
            detail: format!(
                "cannot fetch remote GGUF metadata while {HF_HUB_OFFLINE_ENV} is enabled"
            ),
        });
    }
    let client = HFClient::new().map_err(|err| HfDownloadError::ClientInit(err.to_string()))?;
    fetch_remote_gguf_metadata_with_client_and_options_async(&client, spec, skip_bundled_drafter)
        .await
}

#[cfg(test)]
pub async fn fetch_remote_gguf_metadata_with_client_async(
    client: &HFClient,
    spec: &HfRepoSpec,
) -> Result<RemoteGgufMetadata, HfDownloadError> {
    fetch_remote_gguf_metadata_with_client_and_options_async(client, spec, false).await
}

pub async fn fetch_remote_gguf_metadata_with_client_and_options_async(
    client: &HFClient,
    spec: &HfRepoSpec,
    skip_bundled_drafter: bool,
) -> Result<RemoteGgufMetadata, HfDownloadError> {
    let label = spec.to_string();
    let repo = client.model(spec.owner(), spec.repo_name());
    let RemoteSnapshotSiblings {
        commit_hash,
        matched_siblings,
    } = fetch_repo_snapshot_siblings(&repo, spec, &label, None).await?;
    let RemoteGgufSelection {
        selected,
        size_by_rel,
        ..
    } = resolve_remote_gguf_selection(&repo, spec, &commit_hash, &matched_siblings, &label, None)
        .await?;

    let primary_rel = selected
        .shards
        .first()
        .ok_or_else(|| HfDownloadError::DownloadFailed {
            spec: label.clone(),
            detail: "GGUF variant selection yielded zero backbone shards".to_string(),
        })?
        .clone();
    let primary_size_bytes = size_by_rel.get(&primary_rel).copied().unwrap_or(0);

    let http_client = build_gguf_header_http_client(&label)?;
    let auth_headers = build_auth_headers(resolve_hf_token().as_deref());

    let mut selected_shards_meta: Vec<(String, u64, bool)> =
        Vec::with_capacity(selected.shards.len());
    let mut backbone_ggufs: Vec<blocks::gguf::GgufFile> = Vec::with_capacity(selected.shards.len());
    for rel in &selected.shards {
        let repo_path = join_repo_path(spec.subdir(), rel);
        let size_bytes = size_by_rel.get(rel).copied().unwrap_or(0);
        let gguf = fetch_remote_gguf_header_with_http_client_async(
            client,
            &http_client,
            &auth_headers,
            spec,
            &commit_hash,
            &repo_path,
            size_bytes,
            DEFAULT_REMOTE_GGUF_HEADER_BYTES,
            MAX_REMOTE_GGUF_HEADER_BYTES,
        )
        .await?;
        let is_ple_only = gguf.is_ple_only();
        selected_shards_meta.push((repo_path, size_bytes, is_ple_only));
        backbone_ggufs.push(gguf);
    }

    let mut aux_ggufs: Vec<blocks::gguf::GgufFile> = Vec::new();
    let mut ple_repo_path: Option<String> = None;
    let mut ple_size_bytes: Option<u64> = None;
    if let Some(ref ple_rel) = selected.ple_file {
        let repo_path = join_repo_path(spec.subdir(), ple_rel);
        let size_bytes = size_by_rel.get(ple_rel).copied().unwrap_or(0);
        let gguf = fetch_remote_gguf_header_with_http_client_async(
            client,
            &http_client,
            &auth_headers,
            spec,
            &commit_hash,
            &repo_path,
            size_bytes,
            DEFAULT_REMOTE_GGUF_HEADER_BYTES,
            MAX_REMOTE_GGUF_HEADER_BYTES,
        )
        .await?;
        aux_ggufs.push(gguf);
        ple_repo_path = Some(repo_path);
        ple_size_bytes = Some(size_bytes);
    }

    let mut mmproj_repo_path: Option<String> = None;
    let mut mmproj_size_bytes: Option<u64> = None;
    let mut mmproj_file: Option<blocks::gguf::GgufFile> = None;
    if let Some(ref mmproj_rel) = selected.mmproj_file {
        let repo_path = join_repo_path(spec.subdir(), mmproj_rel);
        let size_bytes = size_by_rel.get(mmproj_rel).copied().unwrap_or(0);
        let gguf = fetch_remote_gguf_header_with_http_client_async(
            client,
            &http_client,
            &auth_headers,
            spec,
            &commit_hash,
            &repo_path,
            size_bytes,
            DEFAULT_REMOTE_GGUF_HEADER_BYTES,
            MAX_REMOTE_GGUF_HEADER_BYTES,
        )
        .await?;
        mmproj_repo_path = Some(repo_path);
        mmproj_size_bytes = Some(size_bytes);
        mmproj_file = Some(gguf);
    }

    let mut drafter_repo_path: Option<String> = None;
    let mut drafter_size_bytes: Option<u64> = None;
    let mut drafter_file: Option<blocks::gguf::GgufFile> = None;
    if !skip_bundled_drafter {
        if let Some(ref drafter_rel) = selected.drafter_file {
            let repo_path = join_repo_path(spec.subdir(), drafter_rel);
            let size_bytes = size_by_rel.get(drafter_rel).copied().unwrap_or(0);
            match fetch_remote_gguf_header_with_http_client_async(
                client,
                &http_client,
                &auth_headers,
                spec,
                &commit_hash,
                &repo_path,
                size_bytes,
                DEFAULT_REMOTE_GGUF_HEADER_BYTES,
                MAX_REMOTE_GGUF_HEADER_BYTES,
            )
            .await
            {
                Ok(gguf) => {
                    drafter_repo_path = Some(repo_path);
                    drafter_size_bytes = Some(size_bytes);
                    drafter_file = Some(gguf);
                }
                Err(err) => {
                    metal::log_warn!(
                        metal::log::LogDomain::Hub,
                        "ignoring remote bundled GGUF drafter '{repo_path}' for '{label}': {err}"
                    );
                }
            }
        }
    }

    let shard_set =
        blocks::gguf::GgufShardSet::from_files(backbone_ggufs, aux_ggufs).map_err(|err| {
            HfDownloadError::DownloadFailed {
                spec: label.clone(),
                detail: format!("invalid remote GGUF shard set for '{label}': {err}"),
            }
        })?;

    // Partition split-PLE shards (e.g. Shard 2 containing solely
    // `per_layer_token_embd.weight`) out of `backbone_shards` and into
    // `ple_path` / `ple_size_bytes` to mirror `shard_set.backbone_shards()`
    // and prevent double-counting in planner accounting.
    let mut backbone_shards_meta: Vec<(String, u64)> =
        Vec::with_capacity(selected_shards_meta.len());
    for (repo_path, size_bytes, is_ple_only) in selected_shards_meta {
        if is_ple_only {
            if let Some(existing_ple) = &ple_repo_path {
                return Err(HfDownloadError::DownloadFailed {
                    spec: label.clone(),
                    detail: format!(
                        "multiple PLE-only GGUF shards in '{label}' ('{existing_ple}' and '{repo_path}') are not supported"
                    ),
                });
            }
            ple_repo_path = Some(repo_path);
            ple_size_bytes = Some(size_bytes);
        } else {
            backbone_shards_meta.push((repo_path, size_bytes));
        }
    }

    Ok(RemoteGgufMetadata {
        spec: spec.clone(),
        revision: commit_hash,
        primary_path: join_repo_path(spec.subdir(), &primary_rel),
        primary_size_bytes,
        backbone_shards: backbone_shards_meta,
        shard_set,
        ple_path: ple_repo_path,
        ple_size_bytes,
        mmproj_path: mmproj_repo_path,
        mmproj_size_bytes,
        mmproj_file,
        drafter_path: drafter_repo_path,
        drafter_size_bytes,
        drafter_file,
    })
}

/// Synchronous wrapper around [`fetch_remote_gguf_metadata_async`].
#[allow(dead_code)]
pub fn fetch_remote_gguf_metadata_blocking(
    spec: &HfRepoSpec,
) -> Result<RemoteGgufMetadata, HfDownloadError> {
    fetch_remote_gguf_metadata_blocking_with_options(spec, false)
}

/// Synchronous wrapper around [`fetch_remote_gguf_metadata_with_options_async`].
pub fn fetch_remote_gguf_metadata_blocking_with_options(
    spec: &HfRepoSpec,
    skip_bundled_drafter: bool,
) -> Result<RemoteGgufMetadata, HfDownloadError> {
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .map_err(|err| HfDownloadError::RuntimeInit(err.to_string()))?;
    runtime.block_on(fetch_remote_gguf_metadata_with_options_async(
        spec,
        skip_bundled_drafter,
    ))
}

fn cached_model_weight_bytes(model: &ResolvedHfModel) -> u64 {
    if model.primary_path.is_dir() {
        let mut total = 0u64;
        if let Ok(entries) = std::fs::read_dir(&model.primary_path) {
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
        return total;
    }

    if model.primary_path.is_file() {
        let mut unique_paths: HashSet<PathBuf> = HashSet::new();
        let mut add_path = |p: &Path| {
            let key = std::fs::canonicalize(p).unwrap_or_else(|_| p.to_path_buf());
            unique_paths.insert(key);
        };
        if let Ok(discovered) = blocks::gguf::discover_gguf_shards(&model.primary_path) {
            for shard in &discovered.backbone_shards {
                add_path(shard);
            }
            if let Some(ref ple) = discovered.ple_shard {
                add_path(ple);
            }
        } else {
            add_path(&model.primary_path);
        }
        if let Some(ref ple) = model.ple_path {
            add_path(ple);
        }
        if let Some(ref mmproj) = model.mmproj_path {
            add_path(mmproj);
        }
        if let Some(ref drafter) = model.drafter_path {
            add_path(drafter);
        }
        return unique_paths
            .into_iter()
            .map(|p| std::fs::metadata(&p).map(|m| m.len()).unwrap_or(0))
            .fold(0u64, u64::saturating_add);
    }

    0
}

/// Fetch only the total weight byte size of a remote HF repository
/// (e.g., an external DFlash2 or GGUF speculator) without downloading any weights.
pub fn fetch_remote_repo_weight_bytes_blocking(spec: &HfRepoSpec) -> Result<u64, HfDownloadError> {
    if let Some(cached) = resolve_cached_hf_model(spec) {
        return Ok(cached_model_weight_bytes(&cached));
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
        let siblings = info.siblings.unwrap_or_default();
        let scoped_rels: Vec<&str> = siblings
            .iter()
            .filter_map(|s| strip_repo_subdir(&s.rfilename, spec.subdir()))
            .collect();
        if spec.variant().is_some() || detect_gguf_only_hf_repo_error(spec, &scoped_rels).is_some() {
            return Err(HfDownloadError::DownloadFailed {
                spec: label.clone(),
                detail: format!(
                    "'{label}' is a GGUF repository; remote SafeTensors weight-byte estimation does not support GGUF repos"
                ),
            });
        }
        let paths: Vec<String> = siblings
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
            ..Default::default()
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
            ..Default::default()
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
            ..Default::default()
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
            ..Default::default()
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
            ..Default::default()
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
                        let range_bounds = range_header
                            .as_deref()
                            .and_then(|r| r.strip_prefix("bytes="))
                            .and_then(|r| {
                                let (start_s, end_s) = r.split_once('-')?;
                                let start = start_s.parse::<usize>().ok()?;
                                let end = if end_s.is_empty() {
                                    None
                                } else {
                                    Some(end_s.parse::<usize>().ok()?)
                                };
                                Some((start, end))
                            });
                        let (start_offset, end_exclusive, status_line, range_resp_hdr) =
                            match range_bounds {
                                Some((start, end_opt)) if start < file.body.len() => {
                                    let end_incl = end_opt
                                        .map(|e| e.min(file.body.len() - 1))
                                        .unwrap_or(file.body.len() - 1);
                                    if end_incl < start {
                                        (0, file.body.len(), "HTTP/1.1 200 OK", String::new())
                                    } else {
                                        (
                                            start,
                                            end_incl + 1,
                                            "HTTP/1.1 206 Partial Content",
                                            format!(
                                                "Content-Range: bytes {}-{}/{}\r\n",
                                                start,
                                                end_incl,
                                                file.body.len()
                                            ),
                                        )
                                    }
                                }
                                _ => (0, file.body.len(), "HTTP/1.1 200 OK", String::new()),
                            };
                        let slice = &file.body[start_offset..end_exclusive];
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
            ..Default::default()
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
            ..Default::default()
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

    fn build_minimal_gguf_bytes(
        kv_entries: &[(&str, &str)],
        split_no: Option<u16>,
        split_count: Option<u16>,
        split_tensors_count: Option<u64>,
        tensor_names: &[&str],
        payload_bytes_per_tensor: usize,
        is_mmproj: bool,
    ) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(b"GGUF");
        out.extend_from_slice(&3u32.to_le_bytes());
        out.extend_from_slice(&(tensor_names.len() as u64).to_le_bytes());

        let mut kv_count = kv_entries.len();
        if split_no.is_some() {
            kv_count += 1;
        }
        if split_count.is_some() {
            kv_count += 1;
        }
        if split_tensors_count.is_some() {
            kv_count += 1;
        }
        if is_mmproj {
            kv_count += 1;
        }
        out.extend_from_slice(&(kv_count as u64).to_le_bytes());

        let write_str = |buf: &mut Vec<u8>, s: &str| {
            buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
            buf.extend_from_slice(s.as_bytes());
        };
        let write_kv_str = |buf: &mut Vec<u8>, k: &str, v: &str| {
            write_str(buf, k);
            buf.extend_from_slice(&8u32.to_le_bytes()); // GGUF_TYPE_STRING
            write_str(buf, v);
        };
        let write_kv_u16 = |buf: &mut Vec<u8>, k: &str, v: u16| {
            write_str(buf, k);
            buf.extend_from_slice(&2u32.to_le_bytes()); // GGUF_TYPE_UINT16
            buf.extend_from_slice(&v.to_le_bytes());
        };
        let write_kv_u64 = |buf: &mut Vec<u8>, k: &str, v: u64| {
            write_str(buf, k);
            buf.extend_from_slice(&10u32.to_le_bytes()); // GGUF_TYPE_UINT64
            buf.extend_from_slice(&v.to_le_bytes());
        };

        for (k, v) in kv_entries {
            write_kv_str(&mut out, k, v);
        }
        if let Some(no) = split_no {
            write_kv_u16(&mut out, "split.no", no);
        }
        if let Some(count) = split_count {
            write_kv_u16(&mut out, "split.count", count);
        }
        if let Some(total) = split_tensors_count {
            write_kv_u64(&mut out, "split.tensors.count", total);
        }
        if is_mmproj {
            write_kv_str(&mut out, "general.type", "mmproj");
        }

        // Write tensor descriptors (1D F32 tensors aligned to 32 bytes).
        assert_eq!(payload_bytes_per_tensor % 4, 0);
        let elem_count = (payload_bytes_per_tensor / 4).max(1) as i64;
        let actual_tensor_bytes = (elem_count as usize) * 4;
        let stride = actual_tensor_bytes.div_ceil(32) * 32;
        for (idx, name) in tensor_names.iter().enumerate() {
            write_str(&mut out, name);
            out.extend_from_slice(&1u32.to_le_bytes()); // rank = 1
            out.extend_from_slice(&elem_count.to_le_bytes());
            out.extend_from_slice(&0u32.to_le_bytes()); // ggml_type = F32
            out.extend_from_slice(&((idx * stride) as u64).to_le_bytes());
        }

        // Align data section to 32 bytes and append dummy tensor payload.
        while !out.len().is_multiple_of(32) {
            out.push(0);
        }
        let total_payload = tensor_names.len() * stride;
        out.resize(out.len() + total_payload, 0x5A);
        out
    }

    #[test]
    fn parse_hf_repo_spec_accepts_and_validates_gguf_variant_syntax() {
        let with_variant =
            parse_hf_repo_spec("ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF:IQ3_XXS")
                .expect("owner/repo:variant must parse");
        assert_eq!(with_variant.owner(), "ISTA-DASLab");
        assert_eq!(with_variant.repo_name(), "Qwen3.8-Flash-Next-GSQ-RCO-GGUF");
        assert_eq!(
            with_variant.repo_id(),
            "ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF"
        );
        assert_eq!(with_variant.variant(), Some("IQ3_XXS"));
        assert_eq!(with_variant.subdir(), None);
        assert_eq!(with_variant.revision(), None);
        assert_eq!(
            with_variant.to_string(),
            "ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF:IQ3_XXS"
        );
        assert_eq!(
            with_variant.default_model_id(),
            "Qwen3.8-Flash-Next-GSQ-RCO-GGUF-IQ3_XXS"
        );

        let with_rev = parse_hf_repo_spec("owner/repo:IQ1_S@main").expect("variant + rev parses");
        assert_eq!(with_rev.variant(), Some("IQ1_S"));
        assert_eq!(with_rev.revision(), Some("main"));
        assert_eq!(with_rev.to_string(), "owner/repo:IQ1_S@main");

        let with_dot_variant =
            parse_hf_repo_spec("owner/repo:A3B.Q8_0@refs/pr/7").expect("dot variant parses");
        assert_eq!(with_dot_variant.variant(), Some("A3B.Q8_0"));
        assert_eq!(with_dot_variant.revision(), Some("refs/pr/7"));

        let safetensors = parse_hf_repo_spec("owner/repo/q5-dynamic@main").unwrap();
        assert_eq!(safetensors.variant(), None);
        assert_eq!(safetensors.subdir(), Some("q5-dynamic"));

        let invalid_variant_cases = [
            "owner/repo:",
            "owner/:IQ3_S",
            "https://huggingface.co/owner/repo",
            "hf://owner/repo",
            "hf:owner/repo",
            "owner:x/repo",
            "owner/repo@main:IQ3_S",
            "owner/repo:a:b",
            "owner/repo:IQ3 XXS",
            "owner/repo:IQ3\0S",
            "owner/repo:IQ3\\S",
            "owner/repo:.",
            "owner/repo:..",
            "owner/repo:../evil",
            "owner/..:IQ3_S",
            "owner/.:IQ3_S",
            "owner/repo:IQ3_S/subdir",
            "owner/repo/subdir:IQ3_S",
        ];
        for raw in invalid_variant_cases {
            let err =
                parse_hf_repo_spec(raw).expect_err(&format!("variant spec {raw:?} must fail"));
            assert!(
                matches!(err, HfDownloadError::InvalidSpec { .. }),
                "expected InvalidSpec for {raw:?}, got {err:?}"
            );
        }
    }

    #[test]
    fn select_gguf_variant_covers_auto_subdir_flat_mmproj_aux_and_errors() {
        let gib = 1024 * 1024 * 1024u64;

        // 1. Single-variant subdir repo auto-selects when :variant is omitted,
        //    and prefers BF16 > F16 > F32 > Q8_0 for mmproj.
        let single_subdir_files = vec![
            RemoteRepoFile {
                path: "IQ1_M/Model-IQ1_M-00001-of-00002.gguf".to_string(),
                size_bytes: 30 * gib,
            },
            RemoteRepoFile {
                path: "IQ1_M/Model-IQ1_M-00002-of-00002.gguf".to_string(),
                size_bytes: 29 * gib,
            },
            RemoteRepoFile {
                path: "mmproj-Model-Q8_0.gguf".to_string(),
                size_bytes: 500_000_000,
            },
            RemoteRepoFile {
                path: "mmproj-Model-F32.gguf".to_string(),
                size_bytes: 1_800_000_000,
            },
            RemoteRepoFile {
                path: "mmproj-Model-F16.gguf".to_string(),
                size_bytes: 900_000_000,
            },
            RemoteRepoFile {
                path: "mmproj-Model-BF16.gguf".to_string(),
                size_bytes: 900_000_000,
            },
            RemoteRepoFile {
                path: "README.md".to_string(),
                size_bytes: 1024,
            },
        ];
        let auto = select_gguf_variant(&single_subdir_files, None, "owner/coder").unwrap();
        assert_eq!(
            auto.shards,
            vec![
                "IQ1_M/Model-IQ1_M-00001-of-00002.gguf",
                "IQ1_M/Model-IQ1_M-00002-of-00002.gguf",
            ]
        );
        assert_eq!(auto.ple_file, None);
        assert_eq!(auto.mmproj_file.as_deref(), Some("mmproj-Model-BF16.gguf"));

        // Verify F16 > F32 > Q8_0 fallback order when BF16 is absent.
        let no_bf16: Vec<RemoteRepoFile> = single_subdir_files
            .iter()
            .filter(|f| !f.path.contains("BF16"))
            .cloned()
            .collect();
        assert_eq!(
            select_gguf_variant(&no_bf16, None, "owner/coder")
                .unwrap()
                .mmproj_file
                .as_deref(),
            Some("mmproj-Model-F16.gguf")
        );
        let only_f32_q8: Vec<RemoteRepoFile> = no_bf16
            .iter()
            .filter(|f| !f.path.contains("F16"))
            .cloned()
            .collect();
        assert_eq!(
            select_gguf_variant(&only_f32_q8, None, "owner/coder")
                .unwrap()
                .mmproj_file
                .as_deref(),
            Some("mmproj-Model-F32.gguf")
        );

        // 2. Multi-variant subdir repo + drafter/aux exclusion.
        let multi_subdir_files = vec![
            RemoteRepoFile {
                path: "IQ3_S/Model-IQ3_S-00001-of-00002.gguf".to_string(),
                size_bytes: 55 * gib,
            },
            RemoteRepoFile {
                path: "IQ3_S/Model-IQ3_S-00002-of-00002.gguf".to_string(),
                size_bytes: 29 * gib,
            },
            RemoteRepoFile {
                path: "IQ3_XXS/Model-IQ3_XXS-00001-of-00002.gguf".to_string(),
                size_bytes: 47 * gib,
            },
            RemoteRepoFile {
                path: "IQ3_XXS/Model-IQ3_XXS-00002-of-00002.gguf".to_string(),
                size_bytes: 29 * gib,
            },
            RemoteRepoFile {
                path: "dspark-Model-MXFP4.gguf".to_string(),
                size_bytes: 2 * gib,
            },
            RemoteRepoFile {
                path: "dflash-Model-Q8_0.gguf".to_string(),
                size_bytes: 2 * gib,
            },
            RemoteRepoFile {
                path: "Model-draft-Q4_0.gguf".to_string(),
                size_bytes: 2 * gib,
            },
            RemoteRepoFile {
                path: "mtp-Model-BF16.gguf".to_string(),
                size_bytes: 2 * gib,
            },
            RemoteRepoFile {
                path: "Model.imatrix.gguf".to_string(),
                size_bytes: 64 * 1024 * 1024,
            },
            RemoteRepoFile {
                path: "mmproj-Model-BF16.gguf".to_string(),
                size_bytes: 900_000_000,
            },
        ];
        let picked_ci =
            select_gguf_variant(&multi_subdir_files, Some("iq3_xxs"), "owner/multi").unwrap();
        assert_eq!(
            picked_ci.shards,
            vec![
                "IQ3_XXS/Model-IQ3_XXS-00001-of-00002.gguf",
                "IQ3_XXS/Model-IQ3_XXS-00002-of-00002.gguf",
            ]
        );
        assert_eq!(
            picked_ci.mmproj_file.as_deref(),
            Some("mmproj-Model-BF16.gguf")
        );
        assert_eq!(
            picked_ci.drafter_file.as_deref(),
            None,
            "dspark sidecars must not be auto-selected as bundled drafters across arbitrary repos"
        );

        // Selecting a drafter/aux name or unknown variant or omitting variant fails fast with GiB table.
        for bad in [None, Some("dspark"), Some("mtp"), Some("IQ4_K_M")] {
            let err = select_gguf_variant(&multi_subdir_files, bad, "owner/multi")
                .expect_err(&format!("variant {bad:?} must fail"));
            match &err {
                HfDownloadError::GgufVariantSelection {
                    available_variants, ..
                } => {
                    assert_eq!(available_variants.len(), 2);
                    assert_eq!(available_variants[0].variant, "IQ3_S");
                    assert_eq!(available_variants[0].total_bytes, 84 * gib);
                    assert_eq!(available_variants[1].variant, "IQ3_XXS");
                    assert_eq!(available_variants[1].total_bytes, 76 * gib);
                }
                other => panic!("expected GgufVariantSelection, got {other:?}"),
            }
            let rendered = err.to_string();
            assert!(rendered.contains(":IQ3_S"), "rendered:\n{rendered}");
            assert!(rendered.contains("84.00 GiB"), "rendered:\n{rendered}");
            assert!(rendered.contains(":IQ3_XXS"), "rendered:\n{rendered}");
            assert!(rendered.contains("76.00 GiB"), "rendered:\n{rendered}");
        }

        // 3. Flat multi-variant repo with common `-`-prefix + shared root PLE + ending match.
        let flat_files = vec![
            RemoteRepoFile {
                path: "DeepSeek-V4.1-Flash-1214-IQ1_S-00001-of-00002.gguf".to_string(),
                size_bytes: 20 * gib,
            },
            RemoteRepoFile {
                path: "DeepSeek-V4.1-Flash-1214-IQ1_S-00002-of-00002.gguf".to_string(),
                size_bytes: 21 * gib,
            },
            RemoteRepoFile {
                path: "DeepSeek-V4.1-Flash-1214-UD-IQ2_XXS-00001-of-00002.gguf".to_string(),
                size_bytes: 25 * gib,
            },
            RemoteRepoFile {
                path: "DeepSeek-V4.1-Flash-1214-UD-IQ2_XXS-00002-of-00002.gguf".to_string(),
                size_bytes: 26 * gib,
            },
            RemoteRepoFile {
                path: "DeepSeek-V4.1-Flash-1214-Engram-IQ4_NL.gguf".to_string(),
                size_bytes: 12 * gib,
            },
        ];
        let flat_iq1 = select_gguf_variant(&flat_files, Some("iq1_s"), "owner/flat").unwrap();
        assert_eq!(
            flat_iq1.shards,
            vec![
                "DeepSeek-V4.1-Flash-1214-IQ1_S-00001-of-00002.gguf",
                "DeepSeek-V4.1-Flash-1214-IQ1_S-00002-of-00002.gguf",
            ]
        );
        assert_eq!(
            flat_iq1.ple_file.as_deref(),
            Some("DeepSeek-V4.1-Flash-1214-Engram-IQ4_NL.gguf")
        );
        // Unique `-<variant>` ending match (`IQ2_XXS` matches `UD-IQ2_XXS`).
        let flat_iq2 = select_gguf_variant(&flat_files, Some("IQ2_XXS"), "owner/flat").unwrap();
        assert_eq!(
            flat_iq2.shards,
            vec![
                "DeepSeek-V4.1-Flash-1214-UD-IQ2_XXS-00001-of-00002.gguf",
                "DeepSeek-V4.1-Flash-1214-UD-IQ2_XXS-00002-of-00002.gguf",
            ]
        );

        // 4. Root split target lacking only trailing part N pairs with root/ngram shared PLE.
        let split_shared_ple = vec![
            RemoteRepoFile {
                path: "Model-IQ3_XXS-00001-of-00002.gguf".to_string(),
                size_bytes: 15 * gib,
            },
            RemoteRepoFile {
                path: "Model-IQ2_S-00001-of-00002.gguf".to_string(),
                size_bytes: 13 * gib,
            },
            RemoteRepoFile {
                path: "ngram/Model-ngram-BF16.gguf".to_string(),
                size_bytes: 28 * gib,
            },
        ];
        let paired =
            select_gguf_variant(&split_shared_ple, Some("IQ3_XXS"), "owner/shared-ple").unwrap();
        assert_eq!(paired.shards, vec!["Model-IQ3_XXS-00001-of-00002.gguf"]);
        assert_eq!(
            paired.ple_file.as_deref(),
            Some("ngram/Model-ngram-BF16.gguf")
        );

        // 5. Dot-ending unique match (`Model.Q4_K_M.gguf`).
        let dot_files = vec![
            RemoteRepoFile {
                path: "Qwen4-35B.Q4_K_M.gguf".to_string(),
                size_bytes: 10 * gib,
            },
            RemoteRepoFile {
                path: "Qwen4-35B.Q8_0.gguf".to_string(),
                size_bytes: 20 * gib,
            },
        ];
        let dot_match = select_gguf_variant(&dot_files, Some("q4_k_m"), "owner/dot").unwrap();
        assert_eq!(dot_match.shards, vec!["Qwen4-35B.Q4_K_M.gguf"]);

        // 6. Ambiguous `-<variant>` ending fails fast rather than picking arbitrarily.
        let ambiguous_ending = vec![
            RemoteRepoFile {
                path: "Model-UD-Q4_K_M.gguf".to_string(),
                size_bytes: 10 * gib,
            },
            RemoteRepoFile {
                path: "Model-XL-Q4_K_M.gguf".to_string(),
                size_bytes: 12 * gib,
            },
        ];
        let amb_err = select_gguf_variant(&ambiguous_ending, Some("Q4_K_M"), "owner/amb")
            .expect_err("ambiguous -Q4_K_M ending must fail");
        assert!(matches!(
            amb_err,
            HfDownloadError::GgufVariantSelection { .. }
        ));
        let amb_msg = amb_err.to_string();
        assert!(amb_msg.contains(":UD-Q4_K_M"), "msg:\n{amb_msg}");
        assert!(amb_msg.contains(":XL-Q4_K_M"), "msg:\n{amb_msg}");

        // 7. Single-variant root GGUF auto-selects when variant is omitted.
        let root_single = vec![
            RemoteRepoFile {
                path: "Solo-Model-Q6_K.gguf".to_string(),
                size_bytes: 8 * gib,
            },
            RemoteRepoFile {
                path: "dflash-Solo-Model-Q8_0.gguf".to_string(),
                size_bytes: gib,
            },
        ];
        let solo = select_gguf_variant(&root_single, None, "owner/solo").unwrap();
        assert_eq!(solo.shards, vec!["Solo-Model-Q6_K.gguf"]);
    }

    #[tokio::test]
    async fn mock_hub_ambiguous_or_unknown_gguf_variant_fails_with_zero_weight_gets() {
        let sha = "8888888888888888888888888888888888888888";
        let mut files = HashMap::new();
        files.insert(
            "IQ3_S/Model-IQ3_S-00001-of-00002.gguf".to_string(),
            MockHubFile::http(
                "etag_s1",
                build_minimal_gguf_bytes(&[], Some(0), Some(2), Some(2), &["a"], 16, false),
            ),
        );
        files.insert(
            "IQ3_S/Model-IQ3_S-00002-of-00002.gguf".to_string(),
            MockHubFile::http(
                "etag_s2",
                build_minimal_gguf_bytes(&[], Some(1), Some(2), Some(2), &["b"], 16, false),
            ),
        );
        files.insert(
            "IQ2_XS/Model-IQ2_XS-00001-of-00002.gguf".to_string(),
            MockHubFile::http(
                "etag_x1",
                build_minimal_gguf_bytes(&[], Some(0), Some(2), Some(2), &["a"], 16, false),
            ),
        );
        files.insert(
            "IQ2_XS/Model-IQ2_XS-00002-of-00002.gguf".to_string(),
            MockHubFile::http(
                "etag_x2",
                build_minimal_gguf_bytes(&[], Some(1), Some(2), Some(2), &["b"], 16, false),
            ),
        );

        let server = MockHfHubServer::start("owner/multi-gguf", sha, files);
        let cache_dir = unique_temp_dir("mock-gguf-ambiguous");
        let client = HFClient::builder()
            .endpoint(&server.endpoint)
            .cache_dir(&cache_dir)
            .retry_max_attempts(0)
            .build()
            .unwrap();

        for raw_spec in ["owner/multi-gguf", "owner/multi-gguf:NOPE"] {
            server.clear_requests();
            let spec = parse_hf_repo_spec(raw_spec).unwrap();
            let err = download_hf_repo_model_inner(
                &client,
                &spec,
                &HfDownloadOptions::default(),
                false,
                None,
            )
            .await
            .expect_err("ambiguous or unknown GGUF variant must fail fast");
            assert!(
                matches!(err, HfDownloadError::GgufVariantSelection { .. }),
                "expected GgufVariantSelection for {raw_spec}, got {err:?}"
            );
            let get_resolve_calls = server
                .recorded_requests()
                .into_iter()
                .filter(|(m, p)| m == "GET" && p.contains("/resolve/"))
                .count();
            assert_eq!(
                get_resolve_calls, 0,
                "failed variant selection for {raw_spec} must issue 0 /resolve/ GETs"
            );
        }

        let _ = std::fs::remove_dir_all(&cache_dir);
    }

    #[tokio::test]
    async fn mock_hub_flat_multi_variant_sequential_downloads_coexist_without_ambiguity() {
        let sha = "9999999999999999999999999999999999999999";
        let mut files = HashMap::new();
        files.insert(
            "DeepSeek-V4.1-IQ1_S-00001-of-00002.gguf".to_string(),
            MockHubFile::http(
                "etag_iq1_1",
                build_minimal_gguf_bytes(
                    &[("general.architecture", "deepseek41")],
                    Some(0),
                    Some(2),
                    Some(2),
                    &["blk.0.attn_q.weight"],
                    16,
                    false,
                ),
            ),
        );
        files.insert(
            "DeepSeek-V4.1-IQ1_S-00002-of-00002.gguf".to_string(),
            MockHubFile::http(
                "etag_iq1_2",
                build_minimal_gguf_bytes(
                    &[("general.architecture", "deepseek41")],
                    Some(1),
                    Some(2),
                    Some(2),
                    &["blk.1.attn_q.weight"],
                    16,
                    false,
                ),
            ),
        );
        files.insert(
            "DeepSeek-V4.1-IQ2_XXS-00001-of-00002.gguf".to_string(),
            MockHubFile::http(
                "etag_iq2_1",
                build_minimal_gguf_bytes(
                    &[("general.architecture", "deepseek41")],
                    Some(0),
                    Some(2),
                    Some(2),
                    &["blk.0.attn_q.weight"],
                    32,
                    false,
                ),
            ),
        );
        files.insert(
            "DeepSeek-V4.1-IQ2_XXS-00002-of-00002.gguf".to_string(),
            MockHubFile::http(
                "etag_iq2_2",
                build_minimal_gguf_bytes(
                    &[("general.architecture", "deepseek41")],
                    Some(1),
                    Some(2),
                    Some(2),
                    &["blk.1.attn_q.weight"],
                    32,
                    false,
                ),
            ),
        );
        files.insert(
            "DeepSeek-V4.1-Engram-IQ4_NL.gguf".to_string(),
            MockHubFile::http(
                "etag_engram",
                build_minimal_gguf_bytes(
                    &[],
                    None,
                    None,
                    None,
                    &["per_layer_token_embd.weight"],
                    16,
                    false,
                ),
            ),
        );
        files.insert(
            "mmproj-DeepSeek-V4.1-BF16.gguf".to_string(),
            MockHubFile::http(
                "etag_mmproj",
                build_minimal_gguf_bytes(&[], None, None, None, &["v.patch_embd.weight"], 16, true),
            ),
        );

        let server = MockHfHubServer::start("owner/flat-ds", sha, files);
        let cache_dir = unique_temp_dir("mock-flat-coexist");
        let client = HFClient::builder()
            .endpoint(&server.endpoint)
            .cache_dir(&cache_dir)
            .retry_max_attempts(0)
            .build()
            .unwrap();

        let iq1_spec = parse_hf_repo_spec("owner/flat-ds:IQ1_S").unwrap();
        let iq1 = download_hf_repo_model_inner(
            &client,
            &iq1_spec,
            &HfDownloadOptions::default(),
            false,
            None,
        )
        .await
        .expect("IQ1_S download succeeds");
        let snap_dir = repo_snapshot_dir(&cache_dir, &iq1_spec, sha);
        assert_eq!(
            iq1.primary_path,
            snap_dir.join("DeepSeek-V4.1-IQ1_S-00001-of-00002.gguf")
        );
        assert_eq!(
            iq1.ple_path,
            Some(snap_dir.join("DeepSeek-V4.1-Engram-IQ4_NL.gguf"))
        );
        assert_eq!(
            iq1.mmproj_path,
            Some(snap_dir.join("mmproj-DeepSeek-V4.1-BF16.gguf"))
        );
        // Must not download IQ2_XXS shards yet.
        assert!(!snap_dir
            .join("DeepSeek-V4.1-IQ2_XXS-00001-of-00002.gguf")
            .exists());

        // Download :IQ2_XXS sequentially into the exact same snapshot directory.
        server.clear_requests();
        let iq2_spec = parse_hf_repo_spec("owner/flat-ds:IQ2_XXS").unwrap();
        let iq2 = download_hf_repo_model_inner(
            &client,
            &iq2_spec,
            &HfDownloadOptions::default(),
            false,
            None,
        )
        .await
        .expect("IQ2_XXS download succeeds alongside IQ1_S");
        assert_eq!(
            iq2.primary_path,
            snap_dir.join("DeepSeek-V4.1-IQ2_XXS-00001-of-00002.gguf")
        );
        // Shared Engram and mmproj must be skipped (0 GETs) on the second download.
        let reqs = server.recorded_requests();
        assert!(
            !reqs
                .iter()
                .any(|(m, p)| m == "GET" && p.contains("Engram-IQ4_NL")),
            "already-cached shared PLE must not be re-downloaded: {reqs:?}"
        );
        assert!(
            !reqs.iter().any(|(m, p)| m == "GET" && p.contains("mmproj")),
            "already-cached shared mmproj must not be re-downloaded: {reqs:?}"
        );

        // Both resolved primary_paths discover cleanly without AmbiguousBackbone!
        let iq1_discovered = blocks::gguf::discover_gguf_shards(&iq1.primary_path).unwrap();
        assert_eq!(iq1_discovered.backbone_shards.len(), 2);
        let iq2_discovered = blocks::gguf::discover_gguf_shards(&iq2.primary_path).unwrap();
        assert_eq!(iq2_discovered.backbone_shards.len(), 2);

        // Cached resolution distinguishes both variants cleanly.
        assert_eq!(
            resolve_cached_hf_model_in(&cache_dir, &iq1_spec),
            Some(iq1.clone())
        );
        assert_eq!(
            resolve_cached_hf_model_in(&cache_dir, &iq2_spec),
            Some(iq2.clone())
        );

        let _ = std::fs::remove_dir_all(&cache_dir);
    }

    #[tokio::test]
    async fn cached_and_offline_gguf_resolution_rejects_incomplete_or_mismatched_shards() {
        let hub_dir = unique_temp_dir("gguf-incomplete-cache");
        let sha = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";
        let spec = parse_hf_repo_spec("owner/split-gguf:IQ3_XXS").unwrap();
        let snap_dir = repo_snapshot_dir(&hub_dir, &spec, sha);
        let variant_dir = snap_dir.join("IQ3_XXS");
        std::fs::create_dir_all(&variant_dir).unwrap();
        write_repo_ref(&hub_dir, &spec, "main", sha).unwrap();

        let shard1_path = variant_dir.join("Model-IQ3_XXS-00001-of-00002.gguf");
        let shard2_path = variant_dir.join("Model-IQ3_XXS-00002-of-00002.gguf");
        std::fs::write(
            &shard1_path,
            build_minimal_gguf_bytes(&[], Some(0), Some(2), Some(2), &["w1"], 16, false),
        )
        .unwrap();

        // Missing shard 2 -> online cached reuse returns None, offline fails cleanly.
        assert_eq!(resolve_cached_hf_model_in(&hub_dir, &spec), None);
        let offline_err = resolve_offline_snapshot_model(&hub_dir, &spec)
            .expect_err("offline resolution must reject missing shard 2");
        assert!(
            matches!(offline_err, HfDownloadError::DownloadFailed { .. }),
            "expected DownloadFailed for missing shard, got {offline_err:?}"
        );

        // Mismatched split.count in shard 2 (declares 3 instead of 2) must also be rejected!
        std::fs::write(
            &shard2_path,
            build_minimal_gguf_bytes(&[], Some(1), Some(3), Some(2), &["w2"], 16, false),
        )
        .unwrap();
        assert_eq!(resolve_cached_hf_model_in(&hub_dir, &spec), None);
        let mismatch_err = resolve_offline_snapshot_model(&hub_dir, &spec)
            .expect_err("offline resolution must reject split_count mismatch");
        assert!(matches!(
            mismatch_err,
            HfDownloadError::DownloadFailed { .. }
        ));

        // Complete, matching shards succeed in both cached and offline modes.
        std::fs::write(
            &shard2_path,
            build_minimal_gguf_bytes(&[], Some(1), Some(2), Some(2), &["w2"], 16, false),
        )
        .unwrap();
        let cached = resolve_cached_hf_model_in(&hub_dir, &spec).expect("complete cache resolves");
        assert_eq!(cached.primary_path, shard1_path);
        let offline = resolve_offline_snapshot_model(&hub_dir, &spec).unwrap();
        assert_eq!(offline, cached);

        let _ = std::fs::remove_dir_all(&hub_dir);
    }

    #[tokio::test]
    async fn bounded_http_range_gguf_header_fetch_grows_incrementally_without_reading_payload() {
        let sha = "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb";
        // Build a synthetic 2-shard GGUF with a >1.2 MiB metadata header in shard 1 so
        // `fetch_remote_gguf_header_async` MUST start at 1 MiB, receive `Truncated`,
        // then request ONLY the delta `[1 MiB .. 2 MiB)` without fetching tensor payload!
        let large_pad = "x".repeat(1_250_000);
        let shard1_bytes = build_minimal_gguf_bytes(
            &[
                ("general.architecture", "qwen4exp"),
                ("test.pad", &large_pad),
            ],
            Some(0),
            Some(2),
            Some(2),
            &["blk.0.attn_q.weight"],
            2 * 1024 * 1024, // 2 MiB payload at end of file (never fetched!)
            false,
        );
        let shard2_bytes = build_minimal_gguf_bytes(
            &[("general.architecture", "qwen4exp")],
            Some(1),
            Some(2),
            Some(2),
            &["per_layer_token_embd.weight"],
            512 * 1024, // 512 KiB payload
            false,
        );
        let mmproj_bytes = build_minimal_gguf_bytes(
            &[("clip.projector_type", "qwen3vl_merger")],
            None,
            None,
            None,
            &["v.patch_embd.weight"],
            64 * 1024,
            true,
        );

        let mut files = HashMap::new();
        files.insert(
            "IQ3_XXS/Qwen-IQ3_XXS-00001-of-00002.gguf".to_string(),
            MockHubFile::xet("etag_q1", "xet_q1", shard1_bytes.clone()),
        );
        files.insert(
            "IQ3_XXS/Qwen-IQ3_XXS-00002-of-00002.gguf".to_string(),
            MockHubFile::xet("etag_q2", "xet_q2", shard2_bytes.clone()),
        );
        files.insert(
            "mmproj-Qwen-BF16.gguf".to_string(),
            MockHubFile::http("etag_mm", mmproj_bytes.clone()),
        );

        let server = MockHfHubServer::start("owner/qwen4-gguf", sha, files);
        let cache_dir = unique_temp_dir("mock-range-gguf");
        let client = HFClient::builder()
            .endpoint(&server.endpoint)
            .cache_dir(&cache_dir)
            .retry_max_attempts(0)
            .build()
            .unwrap();

        let spec = parse_hf_repo_spec("owner/qwen4-gguf:IQ3_XXS").unwrap();
        let meta = fetch_remote_gguf_metadata_with_client_async(&client, &spec)
            .await
            .expect("remote GGUF metadata fetch via bounded Range succeeds");

        assert_eq!(
            meta.primary_path,
            "IQ3_XXS/Qwen-IQ3_XXS-00001-of-00002.gguf"
        );
        assert_eq!(meta.primary_size_bytes, shard1_bytes.len() as u64);
        assert_eq!(meta.shard_set.backbone_shards().len(), 1);
        assert_eq!(meta.shard_set.auxiliary_shards().len(), 1);
        assert_eq!(
            meta.backbone_shards,
            vec![(
                "IQ3_XXS/Qwen-IQ3_XXS-00001-of-00002.gguf".to_string(),
                shard1_bytes.len() as u64
            )],
            "split-PLE Shard 2 must be partitioned out of backbone_shards to avoid planner double-counting"
        );
        assert_eq!(
            meta.ple_path.as_deref(),
            Some("IQ3_XXS/Qwen-IQ3_XXS-00002-of-00002.gguf")
        );
        assert_eq!(meta.ple_size_bytes, Some(shard2_bytes.len() as u64));
        assert_eq!(meta.mmproj_path.as_deref(), Some("mmproj-Qwen-BF16.gguf"));
        assert!(meta.mmproj_file.as_ref().is_some_and(|f| f.is_mmproj()));

        let ranges = server.recorded_range_requests();
        let shard1_ranges: Vec<&str> = ranges
            .iter()
            .filter(|(p, _)| p == "IQ3_XXS/Qwen-IQ3_XXS-00001-of-00002.gguf")
            .map(|(_, r)| r.as_str())
            .collect();
        assert_eq!(
            shard1_ranges,
            vec!["bytes=0-1048575", "bytes=1048576-2097151"],
            "shard 1 must fetch 1 MiB then only delta bytes [1 MiB..2 MiB), zero tensor payload beyond 2 MiB"
        );

        let _ = std::fs::remove_dir_all(&cache_dir);
    }

    #[test]
    fn gguf_filename_helpers_handle_multibyte_utf8_and_reject_traversal_paths() {
        // Multi-byte UTF-8 names where byte offsets (`len - 5`, `len - 15`) fall
        // inside a multi-byte codepoint must never panic.
        assert_eq!(strip_gguf_suffix("模型.txt"), None);
        assert_eq!(
            strip_gguf_suffix("Model-français-1234567890.gguf"),
            Some("Model-français-1234567890")
        );
        assert_eq!(
            parse_gguf_split_suffix("Model-français-1234567890.gguf"),
            None
        );
        assert_eq!(parse_gguf_split_suffix("模型.txt"), None);
        assert_eq!(
            parse_gguf_split_suffix("日本語-00001-of-00002.gguf"),
            Some(("日本語", 1, 2))
        );

        let utf8_files = vec![
            RemoteRepoFile {
                path: "Model-français-1234567890.gguf".to_string(),
                size_bytes: 1024,
            },
            RemoteRepoFile {
                path: "模型.txt".to_string(),
                size_bytes: 64,
            },
        ];
        let selected = select_gguf_variant(&utf8_files, None, "owner/utf8")
            .expect("multi-byte UTF-8 GGUF filename must select without panicking");
        assert_eq!(selected.shards, vec!["Model-français-1234567890.gguf"]);

        // Untrusted traversal rfilenames must be rejected in select_gguf_variant.
        for bad_path in [
            "../evil.gguf",
            "/evil.gguf",
            "IQ3_S/../evil.gguf",
            "IQ3_S\\evil.gguf",
            "IQ3_S\0/evil.gguf",
            "IQ3_S//evil.gguf",
            "./evil.gguf",
        ] {
            let files = vec![RemoteRepoFile {
                path: bad_path.to_string(),
                size_bytes: 128,
            }];
            let err = select_gguf_variant(&files, None, "owner/evil")
                .expect_err(&format!("unsafe path {bad_path:?} must be rejected"));
            assert!(
                matches!(err, HfDownloadError::DownloadFailed { .. }),
                "expected DownloadFailed for {bad_path:?}, got {err:?}"
            );
        }
    }

    #[tokio::test]
    async fn mock_hub_rejects_traversal_rfilenames_and_ref_or_symlink_escapes() {
        let sha = "cccccccccccccccccccccccccccccccccccccccc";
        for evil_name in ["../evil.gguf", "/evil.gguf"] {
            let mut files = HashMap::new();
            files.insert(
                evil_name.to_string(),
                MockHubFile::http(
                    "etag_evil",
                    build_minimal_gguf_bytes(&[], None, None, None, &["w"], 16, false),
                ),
            );
            let server = MockHfHubServer::start("owner/evil-repo", sha, files);
            let cache_dir = unique_temp_dir("mock-traversal-rfilename");
            let client = HFClient::builder()
                .endpoint(&server.endpoint)
                .cache_dir(&cache_dir)
                .retry_max_attempts(0)
                .build()
                .unwrap();
            let spec = parse_hf_repo_spec("owner/evil-repo").unwrap();
            let err = download_hf_repo_model_inner(
                &client,
                &spec,
                &HfDownloadOptions::default(),
                false,
                None,
            )
            .await
            .expect_err(&format!("traversal rfilename {evil_name:?} must fail"));
            assert!(matches!(err, HfDownloadError::DownloadFailed { .. }));
            let _ = std::fs::remove_dir_all(&cache_dir);
        }

        // Local `refs/main` containing a path-traversal string must be rejected.
        let hub_dir = unique_temp_dir("gguf-ref-escape");
        let outside_dir = unique_temp_dir("gguf-outside");
        let spec = parse_hf_repo_spec("owner/local-escape").unwrap();
        let ref_path = repo_ref_path(&hub_dir, &spec, "main");
        std::fs::create_dir_all(ref_path.parent().unwrap()).unwrap();
        std::fs::write(&ref_path, "../../outside").unwrap();
        assert!(resolve_offline_snapshot_dir(&hub_dir, &spec).is_err());
        assert_eq!(resolve_cached_hf_model_in(&hub_dir, &spec), None);

        // Symlink inside `snapshots/<sha>/` pointing outside `hub_dir` must be rejected.
        let snap_dir = repo_snapshot_dir(&hub_dir, &spec, sha);
        std::fs::create_dir_all(&snap_dir).unwrap();
        write_repo_ref(&hub_dir, &spec, "main", sha).unwrap();
        let outside_gguf = outside_dir.join("outside.gguf");
        std::fs::write(
            &outside_gguf,
            build_minimal_gguf_bytes(&[], None, None, None, &["w"], 16, false),
        )
        .unwrap();
        #[cfg(unix)]
        {
            std::os::unix::fs::symlink(&outside_gguf, snap_dir.join("Model-Q4_0.gguf")).unwrap();
            assert_eq!(resolve_cached_hf_model_in(&hub_dir, &spec), None);
            let err = resolve_offline_snapshot_model(&hub_dir, &spec)
                .expect_err("symlink escaping HF cache root must be rejected");
            assert!(
                err.to_string().contains("escapes HF cache root"),
                "unexpected error: {err}"
            );
        }

        let _ = std::fs::remove_dir_all(&hub_dir);
        let _ = std::fs::remove_dir_all(&outside_dir);
    }

    #[tokio::test]
    async fn truncated_cached_gguf_shard_and_mmproj_are_rejected_and_repaired_online() {
        let sha = "dddddddddddddddddddddddddddddddddddddddd";
        let shard1_bytes =
            build_minimal_gguf_bytes(&[], Some(0), Some(2), Some(2), &["w1"], 64, false);
        let shard2_bytes =
            build_minimal_gguf_bytes(&[], Some(1), Some(2), Some(2), &["w2"], 64, false);
        let mmproj_bytes =
            build_minimal_gguf_bytes(&[], None, None, None, &["v.patch_embd.weight"], 64, true);

        let mut files = HashMap::new();
        files.insert(
            "IQ3_XXS/Model-IQ3_XXS-00001-of-00002.gguf".to_string(),
            MockHubFile::http("etag_s1", shard1_bytes.clone()),
        );
        files.insert(
            "IQ3_XXS/Model-IQ3_XXS-00002-of-00002.gguf".to_string(),
            MockHubFile::http("etag_s2", shard2_bytes.clone()),
        );
        files.insert(
            "mmproj-Model-BF16.gguf".to_string(),
            MockHubFile::http("etag_mm", mmproj_bytes.clone()),
        );

        let server = MockHfHubServer::start("owner/repair-gguf", sha, files);
        let cache_dir = unique_temp_dir("mock-repair-gguf");
        let spec = parse_hf_repo_spec("owner/repair-gguf:IQ3_XXS").unwrap();
        let snap_dir = repo_snapshot_dir(&cache_dir, &spec, sha);
        let variant_dir = snap_dir.join("IQ3_XXS");
        std::fs::create_dir_all(&variant_dir).unwrap();
        write_repo_ref(&cache_dir, &spec, "main", sha).unwrap();

        let shard1_path = variant_dir.join("Model-IQ3_XXS-00001-of-00002.gguf");
        let shard2_path = variant_dir.join("Model-IQ3_XXS-00002-of-00002.gguf");
        let mmproj_path = snap_dir.join("mmproj-Model-BF16.gguf");

        // 1. Complete backbone shards + truncated 0-byte mmproj -> rejected by cache & offline!
        std::fs::write(&shard1_path, &shard1_bytes).unwrap();
        std::fs::write(&shard2_path, &shard2_bytes).unwrap();
        std::fs::write(&mmproj_path, b"").unwrap();
        assert_eq!(resolve_cached_hf_model_in(&cache_dir, &spec), None);
        let err = resolve_offline_snapshot_model(&cache_dir, &spec)
            .expect_err("truncated mmproj must fail offline validation");
        assert!(
            err.to_string().contains("mmproj"),
            "expected mmproj validation error, got: {err}"
        );

        // 2. Also truncate shard 2; online download must detect both size mismatches,
        //    unlink stale pointers, re-download both files, verify, and succeed.
        std::fs::write(&shard2_path, &shard2_bytes[..16]).unwrap();
        let client = HFClient::builder()
            .endpoint(&server.endpoint)
            .cache_dir(&cache_dir)
            .retry_max_attempts(0)
            .build()
            .unwrap();
        let repaired = download_hf_repo_model_inner(
            &client,
            &spec,
            &HfDownloadOptions::default(),
            false,
            None,
        )
        .await
        .expect("online download must repair truncated shard2 and mmproj");
        assert_eq!(repaired.primary_path, shard1_path);
        assert_eq!(repaired.mmproj_path, Some(mmproj_path.clone()));
        assert_eq!(
            std::fs::metadata(&shard2_path).unwrap().len(),
            shard2_bytes.len() as u64
        );
        assert_eq!(
            std::fs::metadata(&mmproj_path).unwrap().len(),
            mmproj_bytes.len() as u64
        );
        // Verify cached_model_weight_bytes sums all 3 GGUF files cleanly without returning 0.
        let expected_total = (shard1_bytes.len() + shard2_bytes.len() + mmproj_bytes.len()) as u64;
        assert_eq!(cached_model_weight_bytes(&repaired), expected_total);

        let _ = std::fs::remove_dir_all(&cache_dir);
    }

    #[tokio::test]
    async fn omitted_variant_cache_lookup_refuses_single_cached_variant_of_multi_variant_repo() {
        let sha = "eeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeee";
        let mut files = HashMap::new();
        files.insert(
            "IQ3_S/Model-IQ3_S-00001-of-00001.gguf".to_string(),
            MockHubFile::http(
                "etag_s",
                build_minimal_gguf_bytes(&[], None, None, None, &["w1"], 16, false),
            ),
        );
        files.insert(
            "IQ3_XXS/Model-IQ3_XXS-00001-of-00001.gguf".to_string(),
            MockHubFile::http(
                "etag_xxs",
                build_minimal_gguf_bytes(&[], None, None, None, &["w1"], 16, false),
            ),
        );
        let server = MockHfHubServer::start("owner/multi-sidecar", sha, files);
        let cache_dir = unique_temp_dir("mock-variant-sidecar");
        let client = HFClient::builder()
            .endpoint(&server.endpoint)
            .cache_dir(&cache_dir)
            .retry_max_attempts(0)
            .build()
            .unwrap();

        let explicit = parse_hf_repo_spec("owner/multi-sidecar:IQ3_XXS").unwrap();
        let downloaded = download_hf_repo_model_inner(
            &client,
            &explicit,
            &HfDownloadOptions::default(),
            false,
            None,
        )
        .await
        .expect("explicit :IQ3_XXS download succeeds");
        assert_eq!(
            resolve_cached_hf_model_in(&cache_dir, &explicit),
            Some(downloaded)
        );

        // Omitted :variant must NOT falsely auto-select IQ3_XXS because the sidecar
        // recorded 2 remote selectable variants.
        let omitted = parse_hf_repo_spec("owner/multi-sidecar").unwrap();
        assert_eq!(resolve_cached_hf_model_in(&cache_dir, &omitted), None);
        let offline_err = resolve_offline_snapshot_model(&cache_dir, &omitted)
            .expect_err("offline lookup without :variant must fail for multi-variant repo");
        assert!(matches!(
            offline_err,
            HfDownloadError::GgufVariantSelection { .. }
        ));

        // Partial SafeTensors snapshot (config.json present + missing safetensors shard)
        // with a stray sidecar .gguf must return None rather than falling through to GGUF.
        let st_spec = parse_hf_repo_spec("owner/partial-st").unwrap();
        let st_snap = repo_snapshot_dir(&cache_dir, &st_spec, sha);
        std::fs::create_dir_all(&st_snap).unwrap();
        write_repo_ref(&cache_dir, &st_spec, "main", sha).unwrap();
        std::fs::write(st_snap.join("config.json"), b"{}").unwrap();
        std::fs::write(
            st_snap.join("model.safetensors.index.json"),
            r#"{"weight_map":{"a":"missing.safetensors"}}"#,
        )
        .unwrap();
        std::fs::write(
            st_snap.join("sidecar.gguf"),
            build_minimal_gguf_bytes(&[], None, None, None, &["w"], 16, false),
        )
        .unwrap();
        assert_eq!(resolve_cached_hf_model_in(&cache_dir, &st_spec), None);

        let _ = std::fs::remove_dir_all(&cache_dir);
    }

    #[test]
    fn select_gguf_variant_applies_ngram_shared_ple_to_complete_root_and_folder_targets() {
        let gib = 1024 * 1024 * 1024u64;

        // Complete folder target + ngram/ shared PLE.
        let folder_with_ngram = vec![
            RemoteRepoFile {
                path: "IQ3_XXS/Model-IQ3_XXS-00001-of-00002.gguf".to_string(),
                size_bytes: 20 * gib,
            },
            RemoteRepoFile {
                path: "IQ3_XXS/Model-IQ3_XXS-00002-of-00002.gguf".to_string(),
                size_bytes: 20 * gib,
            },
            RemoteRepoFile {
                path: "ngram/Model-ngram-BF16.gguf".to_string(),
                size_bytes: 28 * gib,
            },
        ];
        let folder_sel =
            select_gguf_variant(&folder_with_ngram, Some("IQ3_XXS"), "owner/folder-ngram").unwrap();
        assert_eq!(
            folder_sel.ple_file.as_deref(),
            Some("ngram/Model-ngram-BF16.gguf")
        );

        // Complete root target + ngram/ shared PLE.
        let root_with_ngram = vec![
            RemoteRepoFile {
                path: "Model-IQ3_XXS-00001-of-00002.gguf".to_string(),
                size_bytes: 20 * gib,
            },
            RemoteRepoFile {
                path: "Model-IQ3_XXS-00002-of-00002.gguf".to_string(),
                size_bytes: 20 * gib,
            },
            RemoteRepoFile {
                path: "ngram/Model-ngram-BF16.gguf".to_string(),
                size_bytes: 28 * gib,
            },
        ];
        let root_sel =
            select_gguf_variant(&root_with_ngram, Some("IQ3_XXS"), "owner/root-ngram").unwrap();
        assert_eq!(
            root_sel.ple_file.as_deref(),
            Some("ngram/Model-ngram-BF16.gguf")
        );
    }

    #[tokio::test]
    async fn fetch_remote_gguf_metadata_async_respects_hf_hub_offline_env() {
        struct EnvRestore {
            prev: Option<String>,
        }
        impl Drop for EnvRestore {
            fn drop(&mut self) {
                match &self.prev {
                    Some(v) => std::env::set_var(HF_HUB_OFFLINE_ENV, v),
                    None => std::env::remove_var(HF_HUB_OFFLINE_ENV),
                }
            }
        }
        let _restore = EnvRestore {
            prev: std::env::var(HF_HUB_OFFLINE_ENV).ok(),
        };
        std::env::set_var(HF_HUB_OFFLINE_ENV, "1");

        let spec = parse_hf_repo_spec("owner/offline-check:IQ3_XXS").unwrap();
        let err = fetch_remote_gguf_metadata_async(&spec)
            .await
            .expect_err("HF_HUB_OFFLINE=1 must reject fetch_remote_gguf_metadata_async");
        assert!(
            matches!(err, HfDownloadError::DownloadFailed { .. }),
            "expected DownloadFailed, got {err:?}"
        );
        assert!(
            err.to_string().contains(HF_HUB_OFFLINE_ENV),
            "error should mention {HF_HUB_OFFLINE_ENV}: {err}"
        );
    }

    #[tokio::test]
    async fn fetch_remote_gguf_header_negative_http_and_forged_count_cases() {
        use std::io::Read;

        fn start_custom_http_server<F>(handler: F) -> (String, std::thread::JoinHandle<()>)
        where
            F: Fn(Option<String>, &mut std::net::TcpStream) + Send + Sync + 'static,
        {
            let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
            let addr = listener.local_addr().unwrap();
            let handler = Arc::new(handler);
            let handle = std::thread::spawn(move || {
                // Accept up to 16 connections for the test; stop on QUIT.
                for incoming in listener.incoming().take(16) {
                    let Ok(mut stream) = incoming else {
                        break;
                    };
                    let h = Arc::clone(&handler);
                    let _ = stream.set_read_timeout(Some(Duration::from_secs(2)));
                    let _ = stream.set_write_timeout(Some(Duration::from_millis(500)));
                    let mut req_buf = Vec::new();
                    let mut tmp = [0u8; 1024];
                    loop {
                        match stream.read(&mut tmp) {
                            Ok(0) | Err(_) => break,
                            Ok(n) => {
                                req_buf.extend_from_slice(&tmp[..n]);
                                if req_buf.windows(4).any(|w| w == b"\r\n\r\n") {
                                    break;
                                }
                            }
                        }
                    }
                    let req_text = String::from_utf8_lossy(&req_buf);
                    if req_text.starts_with("QUIT") {
                        break;
                    }
                    let range_hdr = req_text.lines().find_map(|line| {
                        let (k, v) = line.split_once(':')?;
                        k.trim()
                            .eq_ignore_ascii_case("range")
                            .then(|| v.trim().to_string())
                    });
                    h(range_hdr, &mut stream);
                }
            });
            (format!("http://{addr}"), handle)
        }

        async fn stop_server(endpoint: &str, handle: std::thread::JoinHandle<()>) {
            // Yield so reqwest/hyper connection tasks close dropped sockets cleanly
            // before joining the server thread.
            tokio::task::yield_now().await;
            let addr = endpoint.trim_start_matches("http://").to_string();
            let _ = tokio::task::spawn_blocking(move || {
                if let Ok(mut s) = std::net::TcpStream::connect(&addr) {
                    let _ = s.write_all(b"QUIT\r\n\r\n");
                }
                let _ = handle.join();
            })
            .await;
        }

        let spec = parse_hf_repo_spec("owner/neg-range:IQ3_XXS").unwrap();
        let sha = "1212121212121212121212121212121212121212";
        let cache_dir = unique_temp_dir("neg-range-http");

        // 1a. `200 OK` streaming response (no Content-Length) exceeding `max_bytes`
        //     aborts without buffering the full multi-MB stream.
        let bytes_written_counter = Arc::new(AtomicUsize::new(0));
        let counter_clone = Arc::clone(&bytes_written_counter);
        let (ep1, h1) = start_custom_http_server(move |_range, stream| {
            let _ = stream.write_all(b"HTTP/1.1 200 OK\r\nConnection: close\r\n\r\n");
            let chunk = vec![0x41u8; 4096];
            for _ in 0..1024 {
                if stream.write_all(&chunk).is_err() {
                    break;
                }
                counter_clone.fetch_add(chunk.len(), Ordering::SeqCst);
            }
        });
        let client1 = HFClient::builder()
            .endpoint(&ep1)
            .cache_dir(&cache_dir)
            .retry_max_attempts(0)
            .build()
            .unwrap();
        let err = fetch_remote_gguf_header_with_bounds_async(
            &client1,
            &spec,
            sha,
            "model.gguf",
            0,
            4096,
            8192,
        )
        .await
        .expect_err("200 OK exceeding max_bytes must abort");
        assert!(
            err.to_string().contains("exceeded 8192-byte cap"),
            "unexpected 200 OK abort error: {err}"
        );
        stop_server(&ep1, h1).await;
        assert!(
            bytes_written_counter.load(Ordering::SeqCst) < 4 * 1024 * 1024,
            "stream must abort early rather than draining full 4 MiB body"
        );

        // 1b. `200 OK` advertising Content-Length > max_bytes aborts upfront before reading body.
        let (ep1b, h1b) = start_custom_http_server(move |_range, stream| {
            let _ = stream.write_all(
                b"HTTP/1.1 200 OK\r\nContent-Length: 50000000000\r\nConnection: close\r\n\r\n",
            );
        });
        let client1b = HFClient::builder()
            .endpoint(&ep1b)
            .cache_dir(&cache_dir)
            .retry_max_attempts(0)
            .build()
            .unwrap();
        let err = fetch_remote_gguf_header_with_bounds_async(
            &client1b,
            &spec,
            sha,
            "model.gguf",
            0,
            4096,
            8192,
        )
        .await
        .expect_err("200 OK with huge Content-Length must abort upfront");
        assert!(
            err.to_string().contains("50000000000"),
            "unexpected 200 OK upfront CL error: {err}"
        );
        stop_server(&ep1b, h1b).await;

        // 2. `206 Partial Content` returning shorter ranges than requested AND
        //    `Content-Range: bytes start-end/*` with `total_len == 0` succeeds!
        let pad = "p".repeat(12_000);
        let valid_gguf = Arc::new(build_minimal_gguf_bytes(
            &[("general.architecture", "qwen4exp"), ("test.pad", &pad)],
            None,
            None,
            None,
            &["blk.0.attn_q.weight"],
            4096,
            false,
        ));
        let gguf_clone = Arc::clone(&valid_gguf);
        let (ep2, h2) = start_custom_http_server(move |range_hdr, stream| {
            let start = range_hdr
                .as_deref()
                .and_then(|r| r.strip_prefix("bytes="))
                .and_then(|r| r.split_once('-'))
                .and_then(|(s, _)| s.parse::<usize>().ok())
                .unwrap_or(0);
            // Intentionally cap each 206 reply to 4096 bytes and report unknown total `/*`.
            let end_incl = (start + 4095).min(gguf_clone.len() - 1);
            let slice = &gguf_clone[start..=end_incl];
            let resp = format!(
                "HTTP/1.1 206 Partial Content\r\nContent-Range: bytes {start}-{end_incl}/*\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                slice.len()
            );
            let _ = stream.write_all(resp.as_bytes());
            let _ = stream.write_all(slice);
        });
        let client2 = HFClient::builder()
            .endpoint(&ep2)
            .cache_dir(&cache_dir)
            .retry_max_attempts(0)
            .build()
            .unwrap();
        let parsed = fetch_remote_gguf_header_with_bounds_async(
            &client2,
            &spec,
            sha,
            "model.gguf",
            0, // unknown total_len
            8192,
            65536,
        )
        .await
        .expect("206 with shorter chunks and Content-Range: bytes N-M/* must succeed");
        assert_eq!(
            parsed.metadata_str("general.architecture"),
            Some("qwen4exp")
        );
        assert!(parsed.tensor("blk.0.attn_q.weight").is_some());
        stop_server(&ep2, h2).await;

        // 3. Header exceeding `max_bytes` cap fails cleanly.
        let gguf_clone = Arc::clone(&valid_gguf);
        let (ep3, h3) = start_custom_http_server(move |range_hdr, stream| {
            let (start, req_end) = range_hdr
                .as_deref()
                .and_then(|r| r.strip_prefix("bytes="))
                .and_then(|r| r.split_once('-'))
                .and_then(|(s, e)| Some((s.parse::<usize>().ok()?, e.parse::<usize>().ok()?)))
                .unwrap_or((0, gguf_clone.len() - 1));
            let end_incl = req_end.min(gguf_clone.len() - 1);
            let slice = &gguf_clone[start..=end_incl];
            let resp = format!(
                "HTTP/1.1 206 Partial Content\r\nContent-Range: bytes {start}-{end_incl}/{}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                gguf_clone.len(),
                slice.len()
            );
            let _ = stream.write_all(resp.as_bytes());
            let _ = stream.write_all(slice);
        });
        let client3 = HFClient::builder()
            .endpoint(&ep3)
            .cache_dir(&cache_dir)
            .retry_max_attempts(0)
            .build()
            .unwrap();
        let err = fetch_remote_gguf_header_with_bounds_async(
            &client3,
            &spec,
            sha,
            "model.gguf",
            valid_gguf.len() as u64,
            2048,
            4096, // smaller than the ~12 KiB header
        )
        .await
        .expect_err("header exceeding max_bytes cap must fail");
        assert!(
            err.to_string().contains("4096"),
            "expected cap error, got: {err}"
        );
        stop_server(&ep3, h3).await;

        // 4. Forged huge GGUF array/string counts on a 30 GiB advertised file must be
        //    rejected immediately by zero-allocation prescan without OOM/panic.
        let mut forged_array = Vec::new();
        forged_array.extend_from_slice(b"GGUF");
        forged_array.extend_from_slice(&3u32.to_le_bytes());
        forged_array.extend_from_slice(&0u64.to_le_bytes()); // tensor_count = 0
        forged_array.extend_from_slice(&1u64.to_le_bytes()); // kv_count = 1
        forged_array.extend_from_slice(&1u64.to_le_bytes()); // key len = 1
        forged_array.push(b'k');
        forged_array.extend_from_slice(&9u32.to_le_bytes()); // value type = Array
        forged_array.extend_from_slice(&8u32.to_le_bytes()); // elem type = String
        forged_array.extend_from_slice(&1_000_000_000u64.to_le_bytes()); // 1B strings!
        let forged_bytes = Arc::new(forged_array);
        let forged_clone = Arc::clone(&forged_bytes);
        let range_hits = Arc::new(AtomicUsize::new(0));
        let hits_clone = Arc::clone(&range_hits);
        let (ep4, h4) = start_custom_http_server(move |_range, stream| {
            hits_clone.fetch_add(1, Ordering::SeqCst);
            let resp = format!(
                "HTTP/1.1 206 Partial Content\r\nContent-Range: bytes 0-{}/32212254720\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                forged_clone.len() - 1,
                forged_clone.len()
            );
            let _ = stream.write_all(resp.as_bytes());
            let _ = stream.write_all(&forged_clone);
        });
        let client4 = HFClient::builder()
            .endpoint(&ep4)
            .cache_dir(&cache_dir)
            .retry_max_attempts(0)
            .build()
            .unwrap();
        let err = fetch_remote_gguf_header_with_bounds_async(
            &client4,
            &spec,
            sha,
            "forged.gguf",
            30 * 1024 * 1024 * 1024,
            1024 * 1024,
            64 * 1024 * 1024,
        )
        .await
        .expect_err("forged 1B-element GGUF array must fail immediately without OOM");
        assert!(
            err.to_string().contains("exceeds maximum") || err.to_string().contains("invalid"),
            "unexpected forged error: {err}"
        );
        assert_eq!(
            range_hits.load(Ordering::SeqCst),
            1,
            "forged array count exceeding cap must abort on the very first Range request"
        );
        stop_server(&ep4, h4).await;

        // Also test forged huge string length and unexpected HTTP 204 / mismatched Content-Range start.
        let mut forged_str = Vec::new();
        forged_str.extend_from_slice(b"GGUF");
        forged_str.extend_from_slice(&3u32.to_le_bytes());
        forged_str.extend_from_slice(&0u64.to_le_bytes());
        forged_str.extend_from_slice(&1u64.to_le_bytes());
        forged_str.extend_from_slice(&1u64.to_le_bytes());
        forged_str.push(b's');
        forged_str.extend_from_slice(&8u32.to_le_bytes()); // String
        forged_str.extend_from_slice(&(1024 * 1024 * 1024u64).to_le_bytes()); // 1 GiB string
        assert!(matches!(
            prescan_gguf_header_frame(&forged_str, MAX_REMOTE_GGUF_HEADER_BYTES),
            Err(GgufHeaderPrescanError::ExceedsCap(_))
        ));

        let (ep5, h5) = start_custom_http_server(move |_range, stream| {
            let _ = stream.write_all(b"HTTP/1.1 204 No Content\r\nConnection: close\r\n\r\n");
        });
        let client5 = HFClient::builder()
            .endpoint(&ep5)
            .cache_dir(&cache_dir)
            .retry_max_attempts(0)
            .build()
            .unwrap();
        let err = fetch_remote_gguf_header_with_bounds_async(
            &client5,
            &spec,
            sha,
            "model.gguf",
            0,
            4096,
            8192,
        )
        .await
        .expect_err("HTTP 204 must be rejected");
        assert!(err.to_string().contains("204"), "unexpected error: {err}");
        stop_server(&ep5, h5).await;

        let (ep6, h6) = start_custom_http_server(move |_range, stream| {
            let resp = "HTTP/1.1 206 Partial Content\r\nContent-Range: bytes 5-10/100\r\nContent-Length: 6\r\nConnection: close\r\n\r\n123456";
            let _ = stream.write_all(resp.as_bytes());
        });
        let client6 = HFClient::builder()
            .endpoint(&ep6)
            .cache_dir(&cache_dir)
            .retry_max_attempts(0)
            .build()
            .unwrap();
        let err = fetch_remote_gguf_header_with_bounds_async(
            &client6,
            &spec,
            sha,
            "model.gguf",
            100,
            4096,
            8192,
        )
        .await
        .expect_err("mismatched Content-Range start must be rejected");
        assert!(
            err.to_string().contains("started at 5, expected 0"),
            "unexpected error: {err}"
        );
        stop_server(&ep6, h6).await;

        let _ = std::fs::remove_dir_all(&cache_dir);
    }

    #[test]
    fn select_gguf_variant_covers_all_five_target_gsq_rco_repo_layouts_and_dfly_prefix_fix() {
        let gib = 1024u64 * 1024 * 1024;

        // 1. `ukisai/Swift-Qwen4-35B-A3B-GSQ-RCO-GGUF:IQ3_XXS` (flat 2-shard + mmproj, no drafter).
        let swift_qwen4_files = vec![
            RemoteRepoFile {
                path: "Swift-Qwen4-35B-A3B-IQ3_XXS-00001-of-00002.gguf".to_string(),
                size_bytes: 14 * gib,
            },
            RemoteRepoFile {
                path: "Swift-Qwen4-35B-A3B-IQ3_XXS-00002-of-00002.gguf".to_string(),
                size_bytes: 38 * gib,
            },
            RemoteRepoFile {
                path: "Swift-Qwen4-35B-A3B-IQ3_S-00001-of-00002.gguf".to_string(),
                size_bytes: 15 * gib,
            },
            RemoteRepoFile {
                path: "Swift-Qwen4-35B-A3B-IQ3_S-00002-of-00002.gguf".to_string(),
                size_bytes: 38 * gib,
            },
            RemoteRepoFile {
                path: "mmproj-Qwen4-35B-A3B-BF16.gguf".to_string(),
                size_bytes: gib,
            },
        ];
        let swift = select_gguf_variant(
            &swift_qwen4_files,
            Some("IQ3_XXS"),
            "ukisai/Swift-Qwen4-35B-A3B-GSQ-RCO-GGUF:IQ3_XXS",
        )
        .expect("Swift-Qwen4 flat 2-shard + mmproj must resolve");
        assert_eq!(
            swift.shards,
            vec![
                "Swift-Qwen4-35B-A3B-IQ3_XXS-00001-of-00002.gguf",
                "Swift-Qwen4-35B-A3B-IQ3_XXS-00002-of-00002.gguf",
            ]
        );
        assert_eq!(swift.ple_file, None);
        assert_eq!(
            swift.mmproj_file.as_deref(),
            Some("mmproj-Qwen4-35B-A3B-BF16.gguf")
        );
        assert_eq!(swift.drafter_file, None);

        // 2. `ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF:IQ3_XXS` (missing shard 2 paired with ngram/*-Q8_0.gguf + mmproj).
        let ista_qwen4_files = vec![
            RemoteRepoFile {
                path: "Qwen4-35B-A3B-IQ3_XXS-00001-of-00002.gguf".to_string(),
                size_bytes: 14 * gib,
            },
            RemoteRepoFile {
                path: "Qwen4-35B-A3B-IQ3_S-00001-of-00002.gguf".to_string(),
                size_bytes: 15 * gib,
            },
            RemoteRepoFile {
                path: "ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf".to_string(),
                size_bytes: 20 * gib,
            },
            RemoteRepoFile {
                path: "mmproj-Qwen4-35B-A3B-BF16.gguf".to_string(),
                size_bytes: gib,
            },
        ];
        let ista_q4 = select_gguf_variant(
            &ista_qwen4_files,
            Some("IQ3_XXS"),
            "ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF:IQ3_XXS",
        )
        .expect("ISTA Qwen4 missing shard 2 paired with ngram/Q8_0 + mmproj must resolve");
        assert_eq!(
            ista_q4.shards,
            vec!["Qwen4-35B-A3B-IQ3_XXS-00001-of-00002.gguf"]
        );
        assert_eq!(
            ista_q4.ple_file.as_deref(),
            Some("ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf")
        );
        assert_eq!(
            ista_q4.mmproj_file.as_deref(),
            Some("mmproj-Qwen4-35B-A3B-BF16.gguf")
        );
        assert_eq!(ista_q4.drafter_file, None);

        // 3. `ISTA-DASLab/Hy4.1-flash-GSQ-RCO-GGUF:IQ2_S` & `:IQ2_XXS`
        //    `dfly-Hy4.1-flash-{BF16,Q8_0}.gguf` must NEVER pollute backbone variants
        //    or break `common_dash_prefix_len`, and `BF16` must be preferred over `Q8_0`.
        let hy4_files = vec![
            RemoteRepoFile {
                path: "Hy4.1-flash-IQ2_S.gguf".to_string(),
                size_bytes: 50 * gib,
            },
            RemoteRepoFile {
                path: "Hy4.1-flash-IQ2_XXS.gguf".to_string(),
                size_bytes: 41 * gib,
            },
            RemoteRepoFile {
                path: "Hy4.1-flash-Engram-BF16.gguf".to_string(),
                size_bytes: 118 * gib,
            },
            RemoteRepoFile {
                path: "mmproj-Hy4.1-flash-Q8_0.gguf".to_string(),
                size_bytes: 500 * 1024 * 1024,
            },
            RemoteRepoFile {
                path: "mmproj-Hy4.1-flash-BF16.gguf".to_string(),
                size_bytes: 900 * 1024 * 1024,
            },
            RemoteRepoFile {
                path: "dfly-Hy4.1-flash-Q8_0.gguf".to_string(),
                size_bytes: 2 * gib,
            },
            RemoteRepoFile {
                path: "dfly-Hy4.1-flash-BF16.gguf".to_string(),
                size_bytes: 4 * gib,
            },
        ];
        assert!(is_drafter_or_aux_gguf_filename(
            "dfly-Hy4.1-flash-BF16.gguf"
        ));
        assert!(is_drafter_or_aux_gguf_filename(
            "dfly-Hy4.1-flash-Q8_0.gguf"
        ));

        let hy4_iq2_s = select_gguf_variant(
            &hy4_files,
            Some("IQ2_S"),
            "ISTA-DASLab/Hy4.1-flash-GSQ-RCO-GGUF:IQ2_S",
        )
        .expect("Hy4.1-flash:IQ2_S must resolve cleanly");
        assert_eq!(hy4_iq2_s.shards, vec!["Hy4.1-flash-IQ2_S.gguf"]);
        assert_eq!(
            hy4_iq2_s.ple_file.as_deref(),
            Some("Hy4.1-flash-Engram-BF16.gguf")
        );
        assert_eq!(
            hy4_iq2_s.mmproj_file.as_deref(),
            Some("mmproj-Hy4.1-flash-BF16.gguf")
        );
        assert_eq!(
            hy4_iq2_s.drafter_file.as_deref(),
            Some("dfly-Hy4.1-flash-BF16.gguf")
        );
        assert_eq!(hy4_iq2_s.selectable_variant_count, 2);

        let hy4_iq2_xxs = select_gguf_variant(
            &hy4_files,
            Some("IQ2_XXS"),
            "ISTA-DASLab/Hy4.1-flash-GSQ-RCO-GGUF:IQ2_XXS",
        )
        .expect("Hy4.1-flash:IQ2_XXS must resolve cleanly");
        assert_eq!(hy4_iq2_xxs.shards, vec!["Hy4.1-flash-IQ2_XXS.gguf"]);
        assert_eq!(
            hy4_iq2_xxs.drafter_file.as_deref(),
            Some("dfly-Hy4.1-flash-BF16.gguf")
        );

        // Omitting variant or passing `:dfly` must list ONLY `IQ2_S` and `IQ2_XXS`
        // (proving `dfly` was excluded and `common_dash_prefix_len` stripped `Hy4.1-flash-`).
        for bad in [None, Some("dfly"), Some("dfly-Hy4.1-flash-BF16")] {
            let err = select_gguf_variant(&hy4_files, bad, "ISTA-DASLab/Hy4.1-flash-GSQ-RCO-GGUF")
                .expect_err("omitted or dfly variant must fail with variant list");
            match err {
                HfDownloadError::GgufVariantSelection {
                    available_variants, ..
                } => {
                    let labels: Vec<&str> = available_variants
                        .iter()
                        .map(|v| v.variant.as_str())
                        .collect();
                    assert_eq!(
                        labels,
                        vec!["IQ2_S", "IQ2_XXS"],
                        "dfly must be excluded and common_dash_prefix_len must strip Hy4.1-flash-"
                    );
                }
                other => panic!("expected GgufVariantSelection, got {other:?}"),
            }
        }

        // 4. `ISTA-DASLab/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-GGUF:IQ3_XXS`
        //    (backbone + pixtral mmproj, excluding `mtp-NemoChonk-MXFP4.gguf`).
        let nemochonk_files = vec![
            RemoteRepoFile {
                path: "NemoChonk-Nano-95B-A7B-Preview-IQ3_XXS.gguf".to_string(),
                size_bytes: 34 * gib,
            },
            RemoteRepoFile {
                path: "NemoChonk-Nano-95B-A7B-Preview-IQ3_S.gguf".to_string(),
                size_bytes: 37 * gib,
            },
            RemoteRepoFile {
                path: "mmproj-NemoChonk-Nano-95B-A7B-Preview-BF16.gguf".to_string(),
                size_bytes: 3 * gib,
            },
            RemoteRepoFile {
                path: "mtp-NemoChonk-MXFP4.gguf".to_string(),
                size_bytes: 2 * gib,
            },
        ];
        let nemo = select_gguf_variant(
            &nemochonk_files,
            Some("IQ3_XXS"),
            "ISTA-DASLab/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-GGUF:IQ3_XXS",
        )
        .expect("NemoChonk:IQ3_XXS must resolve cleanly");
        assert_eq!(
            nemo.shards,
            vec!["NemoChonk-Nano-95B-A7B-Preview-IQ3_XXS.gguf"]
        );
        assert_eq!(nemo.ple_file, None);
        assert_eq!(
            nemo.mmproj_file.as_deref(),
            Some("mmproj-NemoChonk-Nano-95B-A7B-Preview-BF16.gguf")
        );
        assert_eq!(nemo.drafter_file, None);
        assert_eq!(nemo.selectable_variant_count, 2);

        // 5. `ISTA-DASLab/Muse-Glimmer-1.5-30B-GSQ-RCO-GGUF:IQ3_XXS`
        //    (backbone + muse-glimmer-1.5 mmproj, excluding `dflash-Muse-Glimmer-Q4_K.gguf`).
        let muse_files = vec![
            RemoteRepoFile {
                path: "Muse-Glimmer-1.5-30B-IQ3_XXS.gguf".to_string(),
                size_bytes: 12 * gib,
            },
            RemoteRepoFile {
                path: "Muse-Glimmer-1.5-30B-IQ3_S.gguf".to_string(),
                size_bytes: 13 * gib,
            },
            RemoteRepoFile {
                path: "mmproj-Muse-Glimmer-1.5-30B-BF16.gguf".to_string(),
                size_bytes: 2 * gib,
            },
            RemoteRepoFile {
                path: "dflash-Muse-Glimmer-Q4_K.gguf".to_string(),
                size_bytes: gib,
            },
        ];
        let muse = select_gguf_variant(
            &muse_files,
            Some("IQ3_XXS"),
            "ISTA-DASLab/Muse-Glimmer-1.5-30B-GSQ-RCO-GGUF:IQ3_XXS",
        )
        .expect("Muse-Glimmer:IQ3_XXS must resolve cleanly");
        assert_eq!(muse.shards, vec!["Muse-Glimmer-1.5-30B-IQ3_XXS.gguf"]);
        assert_eq!(muse.ple_file, None);
        assert_eq!(
            muse.mmproj_file.as_deref(),
            Some("mmproj-Muse-Glimmer-1.5-30B-BF16.gguf")
        );
        assert_eq!(muse.drafter_file, None);
        assert_eq!(muse.selectable_variant_count, 2);
    }

    #[tokio::test]
    async fn mock_hub_hy4_dfly_selective_download_honors_no_speculative_zero_drafter_bytes() {
        let cache_dir = unique_temp_dir("mock-hub-hy4-dfly-selective");
        let sha = "1234567890abcdef1234567890abcdef12345678";

        let iq2_s_bytes = build_minimal_gguf_bytes(
            &[("general.architecture", "hy_v4_flash")],
            None,
            None,
            None,
            &["blk.0.attn_q.weight"],
            64,
            false,
        );
        let iq2_xxs_bytes = build_minimal_gguf_bytes(
            &[("general.architecture", "hy_v4_flash")],
            None,
            None,
            None,
            &["blk.0.attn_q.weight"],
            64,
            false,
        );
        let engram_bytes = build_minimal_gguf_bytes(
            &[("general.architecture", "hy_v4_flash")],
            None,
            None,
            None,
            &["per_layer_token_embd.weight"],
            64,
            false,
        );
        let mmproj_bytes =
            build_minimal_gguf_bytes(&[], None, None, None, &["v.patch_embd.weight"], 64, true);
        let dfly_bf16_bytes = build_minimal_gguf_bytes(
            &[("general.architecture", "hy_v4_next_dfly")],
            None,
            None,
            None,
            &["blk.0.attn_q.weight"],
            128,
            false,
        );
        let dfly_q8_bytes = build_minimal_gguf_bytes(
            &[("general.architecture", "hy_v4_next_dfly")],
            None,
            None,
            None,
            &["blk.0.attn_q.weight"],
            96,
            false,
        );

        let mut files = HashMap::new();
        files.insert(
            "Hy4.1-flash-IQ2_S.gguf".to_string(),
            MockHubFile::http("etag_iq2_s", iq2_s_bytes.clone()),
        );
        files.insert(
            "Hy4.1-flash-IQ2_XXS.gguf".to_string(),
            MockHubFile::http("etag_iq2_xxs", iq2_xxs_bytes),
        );
        files.insert(
            "Hy4.1-flash-Engram-BF16.gguf".to_string(),
            MockHubFile::http("etag_engram", engram_bytes),
        );
        files.insert(
            "mmproj-Hy4.1-flash-BF16.gguf".to_string(),
            MockHubFile::http("etag_mmproj", mmproj_bytes),
        );
        files.insert(
            "dfly-Hy4.1-flash-BF16.gguf".to_string(),
            MockHubFile::http("etag_dfly_bf16", dfly_bf16_bytes.clone()),
        );
        files.insert(
            "dfly-Hy4.1-flash-Q8_0.gguf".to_string(),
            MockHubFile::http("etag_dfly_q8", dfly_q8_bytes),
        );

        let server = MockHfHubServer::start("ISTA-DASLab/Hy4.1-flash-GSQ-RCO-GGUF", sha, files);
        let client = HFClient::builder()
            .endpoint(&server.endpoint)
            .cache_dir(&cache_dir)
            .retry_max_attempts(0)
            .build()
            .unwrap();

        let spec = parse_hf_repo_spec("ISTA-DASLab/Hy4.1-flash-GSQ-RCO-GGUF:IQ2_S").unwrap();
        let snap_dir = repo_snapshot_dir(&cache_dir, &spec, sha);

        // 1. With `--no-speculative` (`skip_bundled_drafter = true`): downloads 0 drafter bytes.
        let no_spec_opts = HfDownloadOptions {
            skip_bundled_drafter: true,
            ..Default::default()
        };
        let resolved_no_spec = download_hf_repo_model_inner_with_policy(
            &client,
            &spec,
            &no_spec_opts,
            false,
            None,
            fast_test_policy(Duration::from_secs(5)),
        )
        .await
        .expect("IQ2_S download with --no-speculative succeeds");
        assert_eq!(
            resolved_no_spec.primary_path,
            snap_dir.join("Hy4.1-flash-IQ2_S.gguf")
        );
        assert_eq!(
            resolved_no_spec.ple_path,
            Some(snap_dir.join("Hy4.1-flash-Engram-BF16.gguf"))
        );
        assert_eq!(
            resolved_no_spec.mmproj_path,
            Some(snap_dir.join("mmproj-Hy4.1-flash-BF16.gguf"))
        );
        assert_eq!(resolved_no_spec.drafter_path, None);
        assert!(!snap_dir.join("dfly-Hy4.1-flash-BF16.gguf").exists());
        assert!(!snap_dir.join("dfly-Hy4.1-flash-Q8_0.gguf").exists());
        let no_spec_reqs = server.recorded_requests();
        assert!(
            !no_spec_reqs
                .iter()
                .any(|(m, p)| m == "GET" && p.contains("dfly")),
            "--no-speculative must download 0 drafter bytes, got requests: {no_spec_reqs:?}"
        );

        // 2. Without `--no-speculative`: downloads ONLY preferred `dfly-Hy4.1-flash-BF16.gguf`
        //    (BF16 > Q8_0) and skips already-cached backbone/Engram/mmproj shards.
        server.clear_requests();
        let resolved_with_spec = download_hf_repo_model_inner_with_policy(
            &client,
            &spec,
            &HfDownloadOptions::default(),
            false,
            None,
            fast_test_policy(Duration::from_secs(5)),
        )
        .await
        .expect("IQ2_S download with bundled dfly succeeds");
        assert_eq!(
            resolved_with_spec.drafter_path,
            Some(snap_dir.join("dfly-Hy4.1-flash-BF16.gguf"))
        );
        assert_eq!(
            std::fs::metadata(snap_dir.join("dfly-Hy4.1-flash-BF16.gguf"))
                .unwrap()
                .len(),
            dfly_bf16_bytes.len() as u64
        );
        assert!(!snap_dir.join("dfly-Hy4.1-flash-Q8_0.gguf").exists());
        let spec_reqs = server.recorded_requests();
        assert!(
            spec_reqs
                .iter()
                .any(|(m, p)| m == "GET" && p.contains("dfly-Hy4.1-flash-BF16.gguf")),
            "expected GET for dfly-Hy4.1-flash-BF16.gguf: {spec_reqs:?}"
        );
        assert!(
            !spec_reqs
                .iter()
                .any(|(m, p)| m == "GET" && p.contains("dfly-Hy4.1-flash-Q8_0.gguf")),
            "must not download lower-ranked Q8_0 dfly when BF16 is present: {spec_reqs:?}"
        );
        assert!(
            !spec_reqs
                .iter()
                .any(|(m, p)| m == "GET" && p.contains("Hy4.1-flash-IQ2_S.gguf")),
            "already-cached backbone must not be re-downloaded: {spec_reqs:?}"
        );

        // 3. Remote HTTP Range metadata inspection populates `drafter_path` / `drafter_file`.
        let remote_meta = fetch_remote_gguf_metadata_with_client_async(&client, &spec)
            .await
            .expect("remote GGUF Range metadata fetch succeeds");
        assert_eq!(
            remote_meta.drafter_path.as_deref(),
            Some("dfly-Hy4.1-flash-BF16.gguf")
        );
        assert_eq!(
            remote_meta.drafter_size_bytes,
            Some(dfly_bf16_bytes.len() as u64)
        );
        assert!(remote_meta
            .drafter_file
            .as_ref()
            .is_some_and(|f| f.is_speculator_draft()));

        // 4. Remote HTTP Range metadata inspection skips drafter fetch when `skip_bundled_drafter` is set.
        server.clear_requests();
        let remote_meta_no_spec =
            fetch_remote_gguf_metadata_with_client_and_options_async(&client, &spec, true)
                .await
                .expect("remote GGUF Range metadata fetch with skip_bundled_drafter succeeds");
        assert!(remote_meta_no_spec.drafter_path.is_none());
        assert!(remote_meta_no_spec.drafter_size_bytes.is_none());
        assert!(remote_meta_no_spec.drafter_file.is_none());
        let no_spec_range_reqs = server.recorded_requests();
        assert!(
            !no_spec_range_reqs
                .iter()
                .any(|(_, p)| p.contains("dfly-Hy4.1-flash")),
            "skip_bundled_drafter must avoid fetching remote dfly headers: {no_spec_range_reqs:?}"
        );

        // 5. `ngram/*.gguf_file` auxiliary PLE entries are recognized alongside `.gguf`.
        let ngram_gguf_file_repo = vec![
            RemoteRepoFile {
                path: "Qwen4-35B-A3B-IQ3_XXS-00001-of-00002.gguf".to_string(),
                size_bytes: 14 * 1024 * 1024 * 1024,
            },
            RemoteRepoFile {
                path: "ngram/Qwen4-35B-A3B-PLE-Q8_0.gguf_file".to_string(),
                size_bytes: 20 * 1024 * 1024 * 1024,
            },
            RemoteRepoFile {
                path: "mmproj-Qwen4-35B-A3B-BF16.gguf".to_string(),
                size_bytes: 900 * 1024 * 1024,
            },
        ];
        let picked_ngram = select_gguf_variant(
            &ngram_gguf_file_repo,
            Some("IQ3_XXS"),
            "ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF",
        )
        .expect("ngram/*.gguf_file split repo resolves");
        assert_eq!(
            picked_ngram.ple_file.as_deref(),
            Some("ngram/Qwen4-35B-A3B-PLE-Q8_0.gguf_file")
        );

        let _ = std::fs::remove_dir_all(&cache_dir);
    }
}
