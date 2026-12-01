//! Hugging Face Hub model and speculator download via `hf-hub` (with built-in Xet transfer).
//!
//! Downloads files into the standard Hugging Face Hub cache (`$HF_HUB_CACHE`,
//! `$HF_HOME/hub`, or `~/.cache/huggingface/hub`) using the exact snapshot/blob
//! layout shared by `hf`, `mlx-lm`, `mlx-vlm`, and `transformers`.

use std::collections::HashMap;
use std::fmt;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use hf_hub::progress::{DownloadEvent, ProgressEvent, ProgressHandler};
use hf_hub::HFClient;

/// Standard Hugging Face environment variable for offline cache-only resolution.
pub const HF_HUB_OFFLINE_ENV: &str = "HF_HUB_OFFLINE";

/// Minimum interval between progress updates written to stderr.
const PROGRESS_INTERVAL: Duration = Duration::from_secs(2);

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

fn format_bytes(bytes: u64) -> String {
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

struct ProgressState {
    started_at: Instant,
    last_reported_at: Option<Instant>,
    total_bytes: u64,
    saw_aggregate: bool,
    file_bytes: HashMap<String, u64>,
}

/// Concise, throttled stderr progress handler for `hf-hub` snapshot downloads.
///
/// Handles both Xet (`AggregateProgress`) and HTTP/mirror (`Progress { files }`)
/// download paths. Never logs tokens or credentials and never blocks tasks.
struct HfProgressReporter {
    label: String,
    start_seen: AtomicBool,
    total_files: AtomicUsize,
    state: Mutex<ProgressState>,
}

impl HfProgressReporter {
    fn new(label: String) -> Self {
        Self {
            label,
            start_seen: AtomicBool::new(false),
            total_files: AtomicUsize::new(0),
            state: Mutex::new(ProgressState {
                started_at: Instant::now(),
                last_reported_at: None,
                total_bytes: 0,
                saw_aggregate: false,
                file_bytes: HashMap::new(),
            }),
        }
    }

    fn matched_files(&self) -> Option<usize> {
        self.start_seen
            .load(Ordering::Acquire)
            .then(|| self.total_files.load(Ordering::Acquire))
    }

    fn emit_line(&self, completed: u64, total: u64, rate: Option<f64>) {
        if total == 0 {
            return;
        }
        let pct = (completed as f64 / total as f64 * 100.0).min(100.0);
        match rate {
            Some(bps) if bps > 0.0 => eprintln!(
                "genie: downloading {}: {}/{} ({pct:.0}%, {}/s)",
                self.label,
                format_bytes(completed),
                format_bytes(total),
                format_bytes(bps as u64),
            ),
            _ => eprintln!(
                "genie: downloading {}: {}/{} ({pct:.0}%)",
                self.label,
                format_bytes(completed),
                format_bytes(total),
            ),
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
                if let Ok(mut guard) = self.state.lock() {
                    guard.started_at = now;
                    guard.total_bytes = *total_bytes;
                    guard.last_reported_at = Some(now);
                    guard.saw_aggregate = false;
                    guard.file_bytes.clear();
                }
                if *total_bytes > 0 {
                    eprintln!(
                        "genie: downloading {} ({total_files} file{}, {})",
                        self.label,
                        if *total_files == 1 { "" } else { "s" },
                        format_bytes(*total_bytes),
                    );
                } else if *total_files > 0 {
                    eprintln!(
                        "genie: using cached Hugging Face snapshot for {} ({total_files} file{})",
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
                        let done = *total_bytes > 0 && *bytes_completed >= *total_bytes;
                        let elapsed_ok = guard
                            .last_reported_at
                            .is_none_or(|prev| now.duration_since(prev) >= PROGRESS_INTERVAL);
                        if done || elapsed_ok {
                            guard.last_reported_at = Some(now);
                            let rate = bytes_per_sec.filter(|r| *r > 0.0).or_else(|| {
                                let secs = now.duration_since(guard.started_at).as_secs_f64();
                                (secs > 0.1).then(|| *bytes_completed as f64 / secs)
                            });
                            Some((*bytes_completed, *total_bytes, rate))
                        } else {
                            None
                        }
                    }
                    Err(_) => None,
                };
                if let Some((completed, total, rate)) = emit {
                    self.emit_line(completed, total, rate);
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
                        }
                        if guard.saw_aggregate {
                            None
                        } else {
                            let completed: u64 = guard.file_bytes.values().copied().sum();
                            let total = guard.total_bytes.max(completed);
                            let done = total > 0 && completed >= total;
                            let elapsed_ok = guard
                                .last_reported_at
                                .is_none_or(|prev| now.duration_since(prev) >= PROGRESS_INTERVAL);
                            if total > 0 && (done || elapsed_ok) {
                                guard.last_reported_at = Some(now);
                                let secs = now.duration_since(guard.started_at).as_secs_f64();
                                let rate = (secs > 0.1).then(|| completed as f64 / secs);
                                Some((completed, total, rate))
                            } else {
                                None
                            }
                        }
                    }
                    Err(_) => None,
                };
                if let Some((completed, total, rate)) = emit {
                    self.emit_line(completed, total, rate);
                }
            }
            DownloadEvent::Complete => {
                let had_transfer = self
                    .state
                    .lock()
                    .map(|guard| guard.total_bytes > 0)
                    .unwrap_or(false);
                if had_transfer {
                    eprintln!("genie: download complete for {}", self.label);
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
    eprintln!("genie: resolving Hugging Face repo {label}...");

    let repo = client.model(spec.owner(), spec.repo_name());
    let reporter = Arc::new(HfProgressReporter::new(label.clone()));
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

    eprintln!("genie: resolved {label} -> {}", resolved_dir.display());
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

        let reporter = HfProgressReporter::new("owner/repo".to_string());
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
}
