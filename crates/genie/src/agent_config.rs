//! Client-side lossless coding-agent configuration sync for `genie attach` and
//! `genie detach`.
//!
//! Mutates only Genie-owned keys and entries inside each target agent's JSON
//! (`serde_json`) or TOML (`toml_edit`) configuration file while preserving
//! unrelated providers, secrets, comments, symlinks, and POSIX file modes.

use std::fs::{self, OpenOptions};
use std::io::{ErrorKind, Write};
use std::os::unix::fs::{MetadataExt, OpenOptionsExt, PermissionsExt};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use serde_json::{Map, Number, Value as JsonValue};
use server::control::ModelAgentMetadata;
use server::engine::ModelKind;
use toml_edit::{
    Array, DocumentMut, InlineTable, Item, Table, TableLike, TomlError, Value as TomlValue,
};

const DEFAULT_GENERATION_CONTEXT: usize = 262_144;
const DEFAULT_DECISION_CONTEXT: usize = 65_536;
const MAX_AGENT_OUTPUT_TOKENS: usize = 128_000;
const NEW_CONFIG_FILE_MODE: u32 = 0o600;
const KIMI_CODE_HOME_ENV: &str = "KIMI_CODE_HOME";
const QWEN_GENIE_ENV_KEY: &str = "GENIE_API_KEY";
const ALLOWED_AGENTS_LIST: &str = "pi, codex, claude-code, kimi-code, qwen, all";

static TEMP_FILE_COUNTER: AtomicU64 = AtomicU64::new(0);

/// Supported coding-agent targets for client-side config sync.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) enum AgentTarget {
    Pi,
    Codex,
    ClaudeCode,
    KimiCode,
    Qwen,
}

pub(crate) const ALL_AGENTS: [AgentTarget; 5] = [
    AgentTarget::Pi,
    AgentTarget::Codex,
    AgentTarget::ClaudeCode,
    AgentTarget::KimiCode,
    AgentTarget::Qwen,
];

impl AgentTarget {
    pub(crate) fn as_str(self) -> &'static str {
        match self {
            Self::Pi => "pi",
            Self::Codex => "codex",
            Self::ClaudeCode => "claude-code",
            Self::KimiCode => "kimi-code",
            Self::Qwen => "qwen",
        }
    }

    fn parse_token(raw: &str) -> Option<Self> {
        match raw.to_ascii_lowercase().as_str() {
            "pi" => Some(Self::Pi),
            "codex" => Some(Self::Codex),
            "claude-code" => Some(Self::ClaudeCode),
            "kimi-code" => Some(Self::KimiCode),
            "qwen" => Some(Self::Qwen),
            _ => None,
        }
    }

    pub(crate) fn supports_model_kind(self, kind: ModelKind) -> bool {
        match kind {
            ModelKind::Generation => true,
            ModelKind::Decision => self == Self::Pi,
            ModelKind::Transcription => false,
        }
    }
}

/// Parsed `--agent` selection combining explicit target names and optional `all`.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub(crate) struct AgentSelection {
    pub(crate) include_installed_all: bool,
    pub(crate) explicit: Vec<AgentTarget>,
}

impl AgentSelection {
    pub(crate) fn is_empty(&self) -> bool {
        !self.include_installed_all && self.explicit.is_empty()
    }

    /// Parse one `--agent` argument value (single target or comma-separated list)
    /// and merge into this selection with deterministic deduplication.
    pub(crate) fn parse_arg(&mut self, raw: &str) -> Result<(), String> {
        if raw.trim().is_empty() {
            return Err(format!(
                "--agent value must not be empty; expected one of: {ALLOWED_AGENTS_LIST}"
            ));
        }
        for part in raw.split(',') {
            let token = part.trim();
            if token.is_empty() {
                return Err(format!(
                    "invalid --agent value '{raw}': empty agent name; expected one of: {ALLOWED_AGENTS_LIST}"
                ));
            }
            if token.eq_ignore_ascii_case("all") {
                self.include_installed_all = true;
            } else if let Some(target) = AgentTarget::parse_token(token) {
                if !self.explicit.contains(&target) {
                    self.explicit.push(target);
                }
            } else {
                return Err(format!(
                    "unknown --agent target '{token}'; expected one of: {ALLOWED_AGENTS_LIST}"
                ));
            }
        }
        Ok(())
    }

    /// Resolve concrete targets in deterministic order.
    ///
    /// Explicit targets are always returned with `is_explicit = true`. When
    /// `include_installed_all` is set, non-explicit agents are included with
    /// `is_explicit = false` only when their config file or parent config
    /// directory already exists on disk.
    fn resolve_targets(
        &self,
        env: &AgentPathsEnv,
    ) -> Result<Vec<(AgentTarget, bool, PathBuf)>, String> {
        let mut resolved = Vec::new();
        if self.include_installed_all {
            for agent in ALL_AGENTS {
                let is_explicit = self.explicit.contains(&agent);
                let (file_path, parent_dir) = env.paths_for(agent)?;
                if is_explicit || agent_is_installed(&file_path, &parent_dir) {
                    resolved.push((agent, is_explicit, file_path));
                }
            }
        } else {
            for &agent in &self.explicit {
                let (file_path, _parent_dir) = env.paths_for(agent)?;
                resolved.push((agent, true, file_path));
            }
        }
        Ok(resolved)
    }
}

fn agent_is_installed(file_path: &Path, parent_dir: &Path) -> bool {
    fs::symlink_metadata(file_path).is_ok() || parent_dir.is_dir()
}

/// Injectable environment for resolving coding-agent config paths without
/// touching the developer's real `$HOME` during tests.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct AgentPathsEnv {
    home_dir: Option<PathBuf>,
    kimi_code_home: Option<PathBuf>,
}

impl AgentPathsEnv {
    pub(crate) fn from_process() -> Self {
        Self::from_lookup(|key| std::env::var(key).ok())
    }

    pub(crate) fn from_lookup(env: impl Fn(&str) -> Option<String>) -> Self {
        let home_dir = env("HOME")
            .map(|v| v.trim().to_string())
            .filter(|v| !v.is_empty())
            .map(PathBuf::from);
        let kimi_code_home = env(KIMI_CODE_HOME_ENV)
            .map(|v| v.trim().to_string())
            .filter(|v| !v.is_empty())
            .map(PathBuf::from);
        Self {
            home_dir,
            kimi_code_home,
        }
    }

    #[cfg(test)]
    pub(crate) fn with_home(home: impl Into<PathBuf>, kimi_code_home: Option<PathBuf>) -> Self {
        let kimi_code_home = kimi_code_home.and_then(|p| {
            let trimmed = p.to_string_lossy().trim().to_string();
            if trimmed.is_empty() {
                None
            } else {
                Some(PathBuf::from(trimmed))
            }
        });
        Self {
            home_dir: Some(home.into()),
            kimi_code_home,
        }
    }

    /// Return `(config_file_path, parent_dir_for_all)` for `agent`.
    pub(crate) fn paths_for(&self, agent: AgentTarget) -> Result<(PathBuf, PathBuf), String> {
        if agent == AgentTarget::KimiCode {
            if let Some(kimi_home) = &self.kimi_code_home {
                return Ok((kimi_home.join("config.toml"), kimi_home.clone()));
            }
        }
        let home = self.home_dir.as_deref().ok_or_else(|| {
            format!(
                "cannot resolve config path for '{}': HOME environment variable is not set",
                agent.as_str()
            )
        })?;
        let (parent, file_name) = match agent {
            AgentTarget::Pi => (home.join(".pi").join("agent"), "models.json"),
            AgentTarget::Codex => (home.join(".codex"), "config.toml"),
            AgentTarget::ClaudeCode => (home.join(".claude"), "settings.json"),
            AgentTarget::KimiCode => (home.join(".kimi-code"), "config.toml"),
            AgentTarget::Qwen => (home.join(".qwen"), "settings.json"),
        };
        Ok((parent.join(file_name), parent))
    }
}

/// Validate `--agent` compatibility against a known [`ModelKind`] before
/// mutating the daemon or starting a `--preload` download.
pub(crate) fn validate_selection_for_model_kind(
    selection: &AgentSelection,
    kind: ModelKind,
) -> Result<(), String> {
    if selection.is_empty() {
        return Ok(());
    }
    match kind {
        ModelKind::Generation => Ok(()),
        ModelKind::Transcription => Err(
            "cannot sync transcription model to coding agents: none of the supported coding \
             agents (pi, codex, claude-code, kimi-code, qwen) accept transcription models"
                .to_string(),
        ),
        ModelKind::Decision => {
            let unsupported: Vec<&'static str> = selection
                .explicit
                .iter()
                .copied()
                .filter(|agent| !agent.supports_model_kind(ModelKind::Decision))
                .map(AgentTarget::as_str)
                .collect();
            if !unsupported.is_empty() {
                return Err(format!(
                    "cannot sync decision model to {}: only 'pi' supports SystemOne decision models",
                    unsupported.join(", ")
                ));
            }
            Ok(())
        }
    }
}

/// Normalize a Genie server endpoint into a canonical base URL without trailing
/// slash.
///
/// - Normalizes wildcard bind hosts (`0.0.0.0`, `::`, `[::]`) to `127.0.0.1`.
/// - Supports unbracketed IPv6 endpoints such as `http://:::8000` and
///   `http://::1:9000` via scheme strip + `rsplit_once(':')`.
/// - Brackets any remaining bare IPv6 host containing `:`.
/// - Omits default `:80` for `http` and `:443` for `https`, preserving all
///   other ports (including `:443` on `http` and `:80` on `https`).
pub(crate) fn normalize_base_url(endpoint: &str) -> Result<String, String> {
    normalize_url_inner(endpoint, false)
}

fn normalize_url_inner(raw: &str, canonicalize_localhost: bool) -> Result<String, String> {
    let trimmed = raw.trim().trim_end_matches('/');
    let (scheme_raw, rest) = trimmed
        .split_once("://")
        .ok_or_else(|| format!("invalid endpoint URL '{raw}': missing scheme"))?;
    let scheme = scheme_raw.to_ascii_lowercase();
    if scheme != "http" && scheme != "https" {
        return Err(format!(
            "invalid endpoint URL '{raw}': unsupported scheme '{scheme_raw}'"
        ));
    }
    let (authority, path_part) = match rest.find('/') {
        Some(idx) => (&rest[..idx], rest[idx..].trim_end_matches('/')),
        None => (rest, ""),
    };
    if authority.is_empty() {
        return Err(format!("invalid endpoint URL '{raw}': missing host"));
    }

    let (host_raw, port_opt) = parse_authority_host_port(authority, raw)?;
    let mut host = host_raw.trim().to_ascii_lowercase();
    if host.is_empty() {
        return Err(format!("invalid endpoint URL '{raw}': empty host"));
    }

    if host == "0.0.0.0"
        || host == "::"
        || host == "0:0:0:0:0:0:0:0"
        || (canonicalize_localhost && host == "localhost")
    {
        host = "127.0.0.1".to_string();
    }

    let formatted_host = if host.contains(':') {
        format!("[{host}]")
    } else {
        host
    };

    let port_suffix = match port_opt {
        Some(80) if scheme == "http" => String::new(),
        Some(443) if scheme == "https" => String::new(),
        Some(port) => format!(":{port}"),
        None => String::new(),
    };

    Ok(format!(
        "{scheme}://{formatted_host}{port_suffix}{path_part}"
    ))
}

fn parse_authority_host_port<'a>(
    authority: &'a str,
    full_raw: &str,
) -> Result<(&'a str, Option<u16>), String> {
    if let Some(after_open) = authority.strip_prefix('[') {
        let Some(close_idx) = after_open.find(']') else {
            return Err(format!(
                "invalid endpoint URL '{full_raw}': unclosed IPv6 bracket"
            ));
        };
        let host = &after_open[..close_idx];
        let tail = &after_open[close_idx + 1..];
        if tail.is_empty() {
            return Ok((host, None));
        }
        let Some(port_str) = tail.strip_prefix(':') else {
            return Err(format!(
                "invalid endpoint URL '{full_raw}': unexpected characters after IPv6 bracket"
            ));
        };
        let port = parse_nonzero_port(port_str, full_raw)?;
        return Ok((host, Some(port)));
    }

    let Some((left, right)) = authority.rsplit_once(':') else {
        return Ok((authority, None));
    };
    if left.is_empty() {
        return Err(format!("invalid endpoint URL '{full_raw}': missing host"));
    }
    if left == ":" {
        // Bare IPv6 loopback/wildcard without a port (e.g., `::1` or `::`).
        return Ok((authority, None));
    }
    if let Ok(port) = right.parse::<u16>() {
        if port == 0 {
            return Err(format!(
                "invalid endpoint URL '{full_raw}': port must be in 1..=65535"
            ));
        }
        return Ok((left, Some(port)));
    }
    if left.contains(':') && authority.parse::<std::net::Ipv6Addr>().is_ok() {
        return Ok((authority, None));
    }
    Err(format!(
        "invalid endpoint URL '{full_raw}': invalid port '{right}'"
    ))
}

fn parse_nonzero_port(port_str: &str, full_raw: &str) -> Result<u16, String> {
    let port = port_str
        .parse::<u16>()
        .map_err(|_| format!("invalid endpoint URL '{full_raw}': invalid port '{port_str}'"))?;
    if port == 0 {
        return Err(format!(
            "invalid endpoint URL '{full_raw}': port must be in 1..=65535"
        ));
    }
    Ok(port)
}

pub(crate) fn openai_base_url(normalized_base: &str) -> String {
    format!("{}/v1", normalized_base.trim_end_matches('/'))
}

/// Compare an existing Claude Code `ANTHROPIC_BASE_URL` value against Genie's
/// base URL, normalizing scheme/host case, trailing slashes, default `:80`/`:443`,
/// and treating `localhost` <-> `127.0.0.1` as equivalent.
pub(crate) fn claude_base_urls_match(existing: &str, genie_base: &str) -> bool {
    let Ok(lhs) = normalize_url_inner(existing, true) else {
        return false;
    };
    let Ok(rhs) = normalize_url_inner(genie_base, true) else {
        return false;
    };
    lhs == rhs
}

/// Inputs required to sync an attached model into coding-agent configs.
#[derive(Debug, Clone)]
pub(crate) struct AttachSyncInput {
    pub(crate) served_model_name: String,
    pub(crate) kind: ModelKind,
    pub(crate) context: Option<usize>,
    pub(crate) metadata: ModelAgentMetadata,
    pub(crate) endpoint: String,
}

/// Which model(s) to remove during a coding-agent config detach sync.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum DetachScope {
    All,
    Models(Vec<String>),
}

impl DetachScope {
    fn matches(&self, model_id: &str) -> bool {
        match self {
            Self::All => true,
            Self::Models(names) => names.iter().any(|name| name == model_id),
        }
    }
}

/// Inputs required to remove detached model(s) from coding-agent configs.
#[derive(Debug, Clone)]
pub(crate) struct DetachSyncInput {
    pub(crate) scope: DetachScope,
    pub(crate) endpoint: String,
    pub(crate) remaining_generation_model_count: usize,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum AgentSyncStatus {
    Updated,
    Skipped(String),
    Failed(String),
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct AgentSyncOutcome {
    pub(crate) agent: AgentTarget,
    pub(crate) path: Option<PathBuf>,
    pub(crate) status: AgentSyncStatus,
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub(crate) struct AgentSyncReport {
    pub(crate) outcomes: Vec<AgentSyncOutcome>,
    pub(crate) global_error: Option<String>,
    pub(crate) notice: Option<String>,
}

impl AgentSyncReport {
    pub(crate) fn error_summary(&self) -> Option<String> {
        if let Some(err) = &self.global_error {
            return Some(err.clone());
        }
        let failures: Vec<String> = self
            .outcomes
            .iter()
            .filter_map(|outcome| match &outcome.status {
                AgentSyncStatus::Failed(err) => Some(format!("{}: {err}", outcome.agent.as_str())),
                AgentSyncStatus::Updated | AgentSyncStatus::Skipped(_) => None,
            })
            .collect();
        if failures.is_empty() {
            None
        } else {
            Some(format!(
                "agent config sync failed for {}",
                failures.join("; ")
            ))
        }
    }
}

/// Sync an attached model across all selected coding agents with multi-agent
/// error isolation.
pub(crate) fn sync_attach(
    selection: &AgentSelection,
    env: &AgentPathsEnv,
    input: &AttachSyncInput,
) -> AgentSyncReport {
    if selection.is_empty() {
        return AgentSyncReport::default();
    }
    if input.kind == ModelKind::Transcription {
        return AgentSyncReport {
            global_error: Some(
                "cannot sync transcription model to coding agents: none of the supported coding \
                 agents (pi, codex, claude-code, kimi-code, qwen) accept transcription models"
                    .to_string(),
            ),
            ..AgentSyncReport::default()
        };
    }

    let base_url = match normalize_base_url(&input.endpoint) {
        Ok(url) => url,
        Err(err) => {
            return AgentSyncReport {
                global_error: Some(err),
                ..AgentSyncReport::default()
            };
        }
    };

    let targets = match selection.resolve_targets(env) {
        Ok(targets) => targets,
        Err(err) => {
            return AgentSyncReport {
                global_error: Some(err),
                ..AgentSyncReport::default()
            };
        }
    };

    if targets.is_empty() {
        return AgentSyncReport {
            notice: Some("no installed coding agent configs found for --agent all".to_string()),
            ..AgentSyncReport::default()
        };
    }

    let mut report = AgentSyncReport::default();
    for (agent, is_explicit, path) in targets {
        if !agent.supports_model_kind(input.kind) {
            let reason = "only 'pi' supports SystemOne decision models".to_string();
            let status = if is_explicit {
                AgentSyncStatus::Failed(reason)
            } else {
                AgentSyncStatus::Skipped(reason)
            };
            report.outcomes.push(AgentSyncOutcome {
                agent,
                path: Some(path),
                status,
            });
            continue;
        }

        let result = match agent {
            AgentTarget::Pi => attach_pi(&path, input, &base_url),
            AgentTarget::Codex => attach_codex(&path, input, &base_url),
            AgentTarget::ClaudeCode => attach_claude_code(&path, input, &base_url),
            AgentTarget::KimiCode => attach_kimi_code(&path, input, &base_url),
            AgentTarget::Qwen => attach_qwen(&path, input, &base_url),
        };
        let status = match result {
            Ok(()) => AgentSyncStatus::Updated,
            Err(err) => AgentSyncStatus::Failed(err),
        };
        report.outcomes.push(AgentSyncOutcome {
            agent,
            path: Some(path),
            status,
        });
    }
    report
}

/// Remove detached model(s) from all selected coding agents with multi-agent
/// error isolation.
pub(crate) fn sync_detach(
    selection: &AgentSelection,
    env: &AgentPathsEnv,
    input: &DetachSyncInput,
) -> AgentSyncReport {
    if selection.is_empty() {
        return AgentSyncReport::default();
    }

    let base_url = match normalize_base_url(&input.endpoint) {
        Ok(url) => url,
        Err(err) => {
            return AgentSyncReport {
                global_error: Some(err),
                ..AgentSyncReport::default()
            };
        }
    };

    let targets = match selection.resolve_targets(env) {
        Ok(targets) => targets,
        Err(err) => {
            return AgentSyncReport {
                global_error: Some(err),
                ..AgentSyncReport::default()
            };
        }
    };

    if targets.is_empty() {
        return AgentSyncReport {
            notice: Some("no installed coding agent configs found for --agent all".to_string()),
            ..AgentSyncReport::default()
        };
    }

    let mut report = AgentSyncReport::default();
    for (agent, _is_explicit, path) in targets {
        let result = match agent {
            AgentTarget::Pi => detach_pi(&path, &input.scope),
            AgentTarget::Codex => {
                detach_codex(&path, &input.scope, input.remaining_generation_model_count)
            }
            AgentTarget::ClaudeCode => detach_claude_code(&path, &input.scope, &base_url),
            AgentTarget::KimiCode => detach_kimi_code(&path, &input.scope),
            AgentTarget::Qwen => detach_qwen(&path, &input.scope),
        };
        let status = match result {
            Ok(Some(())) => AgentSyncStatus::Updated,
            Ok(None) => AgentSyncStatus::Skipped("no matching Genie entry".to_string()),
            Err(err) => AgentSyncStatus::Failed(err),
        };
        report.outcomes.push(AgentSyncOutcome {
            agent,
            path: Some(path),
            status,
        });
    }
    report
}

// ============================================================================
// Safe symlink-preserving atomic file I/O & secret-redacted error formatting
// ============================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct FileSnapshot {
    dev: u64,
    ino: u64,
    len: u64,
    mtime_sec: i64,
    mtime_nsec: i64,
    ctime_sec: i64,
    ctime_nsec: i64,
}

impl FileSnapshot {
    fn from_metadata(meta: &fs::Metadata) -> Self {
        Self {
            dev: meta.dev(),
            ino: meta.ino(),
            len: meta.len(),
            mtime_sec: meta.mtime(),
            mtime_nsec: meta.mtime_nsec(),
            ctime_sec: meta.ctime(),
            ctime_nsec: meta.ctime_nsec(),
        }
    }
}

struct ResolvedConfigTarget {
    original_path: PathBuf,
    write_path: PathBuf,
    existing_mode: Option<u32>,
    exists: bool,
    snapshot: Option<FileSnapshot>,
    existing_bytes: Option<Vec<u8>>,
}

fn resolve_config_target(path: &Path) -> Result<ResolvedConfigTarget, String> {
    match fs::symlink_metadata(path) {
        Err(err) if err.kind() == ErrorKind::NotFound => Ok(ResolvedConfigTarget {
            original_path: path.to_path_buf(),
            write_path: path.to_path_buf(),
            existing_mode: None,
            exists: false,
            snapshot: None,
            existing_bytes: None,
        }),
        Err(err) => Err(format!(
            "cannot inspect config path '{}': {err}",
            path.display()
        )),
        Ok(meta) => {
            if meta.file_type().is_symlink() {
                let canonical = fs::canonicalize(path).map_err(|err| {
                    format!(
                        "cannot resolve symlink '{}': {err} (refusing to overwrite dangling symlink)",
                        path.display()
                    )
                })?;
                let target_meta = fs::metadata(&canonical).map_err(|err| {
                    format!(
                        "cannot inspect symlink target '{}' for '{}': {err}",
                        canonical.display(),
                        path.display()
                    )
                })?;
                if !target_meta.file_type().is_file() {
                    return Err(format!(
                        "symlink '{}' points to '{}', which is not a regular file",
                        path.display(),
                        canonical.display()
                    ));
                }
                let bytes = fs::read(&canonical)
                    .map_err(|err| format!("failed to read config '{}': {err}", path.display()))?;
                Ok(ResolvedConfigTarget {
                    original_path: path.to_path_buf(),
                    write_path: canonical,
                    existing_mode: Some(target_meta.permissions().mode() & 0o777),
                    exists: true,
                    snapshot: Some(FileSnapshot::from_metadata(&target_meta)),
                    existing_bytes: Some(bytes),
                })
            } else if meta.file_type().is_file() {
                let bytes = fs::read(path)
                    .map_err(|err| format!("failed to read config '{}': {err}", path.display()))?;
                Ok(ResolvedConfigTarget {
                    original_path: path.to_path_buf(),
                    write_path: path.to_path_buf(),
                    existing_mode: Some(meta.permissions().mode() & 0o777),
                    exists: true,
                    snapshot: Some(FileSnapshot::from_metadata(&meta)),
                    existing_bytes: Some(bytes),
                })
            } else {
                Err(format!(
                    "config path '{}' exists and is not a regular file",
                    path.display()
                ))
            }
        }
    }
}

fn verify_target_unchanged(target: &ResolvedConfigTarget) -> Result<(), String> {
    let current = resolve_config_target(&target.original_path)?;
    if current.exists != target.exists
        || current.write_path != target.write_path
        || current.snapshot != target.snapshot
        || current.existing_bytes != target.existing_bytes
    {
        return Err(format!(
            "config path '{}' changed concurrently during update; aborting without overwriting",
            target.original_path.display()
        ));
    }
    Ok(())
}

fn write_file_atomic(target: &ResolvedConfigTarget, bytes: &[u8]) -> Result<(), String> {
    let parent = target.write_path.parent().ok_or_else(|| {
        format!(
            "config path '{}' has no parent directory",
            target.write_path.display()
        )
    })?;
    if !parent.as_os_str().is_empty() {
        fs::create_dir_all(parent).map_err(|err| {
            format!(
                "failed to create parent directory '{}': {err}",
                parent.display()
            )
        })?;
    }

    let mode = target.existing_mode.unwrap_or(NEW_CONFIG_FILE_MODE);
    let base_name = target
        .write_path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("config");
    let pid = std::process::id();

    let mut temp_path_and_file = None;
    for _ in 0..16 {
        let seq = TEMP_FILE_COUNTER.fetch_add(1, Ordering::Relaxed);
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos());
        let candidate = parent.join(format!(".{base_name}.genie-tmp-{pid}-{seq}-{nanos}"));
        match OpenOptions::new()
            .write(true)
            .create_new(true)
            .mode(mode)
            .open(&candidate)
        {
            Ok(file) => {
                temp_path_and_file = Some((candidate, file));
                break;
            }
            Err(err) if err.kind() == ErrorKind::AlreadyExists => continue,
            Err(err) => {
                return Err(format!(
                    "failed to create temporary config file in '{}': {err}",
                    parent.display()
                ));
            }
        }
    }

    let (temp_path, mut file) = temp_path_and_file.ok_or_else(|| {
        format!(
            "failed to allocate unique temporary file in '{}'",
            parent.display()
        )
    })?;

    let write_res = (|| -> std::io::Result<()> {
        file.set_permissions(fs::Permissions::from_mode(mode))?;
        file.write_all(bytes)?;
        file.sync_all()?;
        Ok(())
    })();

    drop(file);
    if let Err(err) = write_res {
        let _ = fs::remove_file(&temp_path);
        return Err(format!(
            "failed to write temporary config file '{}': {err}",
            temp_path.display()
        ));
    }

    if let Err(err) = verify_target_unchanged(target) {
        let _ = fs::remove_file(&temp_path);
        return Err(err);
    }

    if let Err(err) = fs::rename(&temp_path, &target.write_path) {
        let _ = fs::remove_file(&temp_path);
        return Err(format!(
            "failed to atomically replace '{}': {err}",
            target.write_path.display()
        ));
    }

    // Best-effort directory fsync so the atomic rename entry is durable across
    // power loss; ignore errors on filesystems that do not support dir sync.
    if let Ok(dir) = fs::File::open(parent) {
        let _ = dir.sync_all();
    }

    Ok(())
}

/// Format a `toml_edit::TomlError` using ONLY its parser message and 1-based
/// line/column offset — never raw source lines that could expose adjacent secrets.
fn format_toml_error_redacted(path: &Path, content: &str, err: &TomlError) -> String {
    let message = err.message();
    if let Some(span) = err.span() {
        let offset = span.start.min(content.len());
        let mut line = 1usize;
        let mut col = 1usize;
        for (idx, ch) in content.char_indices() {
            if idx >= offset {
                break;
            }
            if ch == '\n' {
                line += 1;
                col = 1;
            } else {
                col += 1;
            }
        }
        format!(
            "failed to parse TOML in '{}' at line {line}, column {col}: {message}",
            path.display()
        )
    } else {
        format!("failed to parse TOML in '{}': {message}", path.display())
    }
}

fn load_json_object(
    target: &ResolvedConfigTarget,
    display_path: &Path,
) -> Result<Map<String, JsonValue>, String> {
    let Some(bytes) = target.existing_bytes.as_deref() else {
        return Ok(Map::new());
    };
    let raw = std::str::from_utf8(bytes).map_err(|err| {
        format!(
            "failed to read JSON config '{}': {err}",
            display_path.display()
        )
    })?;
    if raw.trim().is_empty() {
        return Err(format!(
            "failed to parse JSON in '{}': file is empty",
            display_path.display()
        ));
    }
    let value: JsonValue = serde_json::from_str(raw).map_err(|err| {
        format!(
            "failed to parse JSON in '{}': {err}",
            display_path.display()
        )
    })?;
    match value {
        JsonValue::Object(map) => Ok(map),
        _ => Err(format!(
            "conflicting JSON type in '{}': expected a top-level JSON object",
            display_path.display()
        )),
    }
}

fn write_json_object(
    target: &ResolvedConfigTarget,
    map: Map<String, JsonValue>,
) -> Result<(), String> {
    let mut rendered = serde_json::to_string_pretty(&JsonValue::Object(map))
        .map_err(|err| format!("failed to serialize JSON config: {err}"))?;
    rendered.push('\n');
    write_file_atomic(target, rendered.as_bytes())
}

fn load_toml_document(
    target: &ResolvedConfigTarget,
    display_path: &Path,
) -> Result<DocumentMut, String> {
    let Some(bytes) = target.existing_bytes.as_deref() else {
        return Ok(DocumentMut::new());
    };
    let raw = std::str::from_utf8(bytes).map_err(|err| {
        format!(
            "failed to read TOML config '{}': {err}",
            display_path.display()
        )
    })?;
    raw.parse::<DocumentMut>()
        .map_err(|err| format_toml_error_redacted(display_path, raw, &err))
}

fn ensure_json_object<'a>(
    parent: &'a mut Map<String, JsonValue>,
    key: &str,
    path: &Path,
) -> Result<&'a mut Map<String, JsonValue>, String> {
    let entry = parent
        .entry(key.to_string())
        .or_insert_with(|| JsonValue::Object(Map::new()));
    entry.as_object_mut().ok_or_else(|| {
        format!(
            "conflicting JSON type at '{key}' in '{}': expected an object",
            path.display()
        )
    })
}

fn ensure_json_array<'a>(
    parent: &'a mut Map<String, JsonValue>,
    key: &str,
    path: &Path,
) -> Result<&'a mut Vec<JsonValue>, String> {
    let entry = parent
        .entry(key.to_string())
        .or_insert_with(|| JsonValue::Array(Vec::new()));
    entry.as_array_mut().ok_or_else(|| {
        format!(
            "conflicting JSON type at '{key}' in '{}': expected an array",
            path.display()
        )
    })
}

fn ensure_toml_root_table<'a>(
    doc: &'a mut DocumentMut,
    key: &str,
    path: &Path,
) -> Result<&'a mut Item, String> {
    if !doc.contains_key(key) {
        let mut table = Table::new();
        table.set_implicit(true);
        doc.insert(key, Item::Table(table));
    }
    let item = doc.get_mut(key).ok_or_else(|| {
        format!(
            "failed to access TOML table '{key}' in '{}'",
            path.display()
        )
    })?;
    if item.as_table_like().is_none() {
        return Err(format!(
            "conflicting TOML type at '{key}' in '{}': expected a table",
            path.display()
        ));
    }
    Ok(item)
}

fn ensure_toml_child_table<'a>(
    parent_item: &'a mut Item,
    child_key: &str,
    display_key: &str,
    path: &Path,
) -> Result<&'a mut dyn TableLike, String> {
    let parent_is_inline = parent_item.is_inline_table();
    let parent_tbl = parent_item.as_table_like_mut().ok_or_else(|| {
        format!(
            "conflicting TOML type for parent of '{display_key}' in '{}': expected a table",
            path.display()
        )
    })?;
    if !parent_tbl.contains_key(child_key) {
        let new_child = if parent_is_inline {
            Item::Value(TomlValue::InlineTable(InlineTable::new()))
        } else {
            Item::Table(Table::new())
        };
        parent_tbl.insert(child_key, new_child);
    }
    let child_item = parent_tbl.get_mut(child_key).ok_or_else(|| {
        format!(
            "failed to access TOML table '{display_key}' in '{}'",
            path.display()
        )
    })?;
    child_item.as_table_like_mut().ok_or_else(|| {
        format!(
            "conflicting TOML type at '{display_key}' in '{}': expected a table",
            path.display()
        )
    })
}

fn resolved_context_and_output(input: &AttachSyncInput) -> (usize, usize) {
    let context = input.context.unwrap_or(match input.kind {
        ModelKind::Decision => DEFAULT_DECISION_CONTEXT,
        ModelKind::Generation | ModelKind::Transcription => DEFAULT_GENERATION_CONTEXT,
    });
    let max_output = context.min(MAX_AGENT_OUTPUT_TOKENS);
    (context, max_output)
}

fn genie_display_name(served_model_name: &str) -> String {
    format!("[Genie] {served_model_name}")
}

// ============================================================================
// 1. Pi (`~/.pi/agent/models.json`)
// ============================================================================

fn attach_pi(path: &Path, input: &AttachSyncInput, base_url: &str) -> Result<(), String> {
    let target = resolve_config_target(path)?;
    let mut root = load_json_object(&target, path)?;
    let providers = ensure_json_object(&mut root, "providers", path)?;
    let genie = ensure_json_object(providers, "genie", path)?;

    genie.insert(
        "api".to_string(),
        JsonValue::String("openai-completions".to_string()),
    );
    genie.insert(
        "baseUrl".to_string(),
        JsonValue::String(openai_base_url(base_url)),
    );
    genie.insert("apiKey".to_string(), JsonValue::String("local".to_string()));

    let models = ensure_json_array(genie, "models", path)?;
    let (context, max_output) = resolved_context_and_output(input);
    let display_name = genie_display_name(&input.served_model_name);
    let modalities = if input.metadata.supports_vision {
        serde_json::json!(["text", "image"])
    } else {
        serde_json::json!(["text"])
    };

    let mut entry = Map::new();
    match input.kind {
        ModelKind::Generation => {
            entry.insert(
                "id".to_string(),
                JsonValue::String(input.served_model_name.clone()),
            );
            entry.insert("name".to_string(), JsonValue::String(display_name));
            entry.insert("reasoning".to_string(), JsonValue::Bool(true));
            entry.insert("input".to_string(), modalities);
            entry.insert("contextWindow".to_string(), serde_json::json!(context));
            entry.insert("maxTokens".to_string(), serde_json::json!(max_output));
        }
        ModelKind::Decision => {
            entry.insert(
                "type".to_string(),
                JsonValue::String("classifier".to_string()),
            );
            entry.insert(
                "id".to_string(),
                JsonValue::String(input.served_model_name.clone()),
            );
            entry.insert("name".to_string(), JsonValue::String(display_name));
            entry.insert(
                "api".to_string(),
                JsonValue::String("typesafe-system-one".to_string()),
            );
            entry.insert("input".to_string(), modalities);
            entry.insert("contextWindow".to_string(), serde_json::json!(context));
            if input.metadata.supports_vision {
                entry.insert(
                    "compat".to_string(),
                    serde_json::json!({
                        "imageInput": "images",
                        "sendImageOptInHeader": false
                    }),
                );
            }
        }
        ModelKind::Transcription => {
            return Err("pi does not support transcription models".to_string());
        }
    }

    let replacement = JsonValue::Object(entry);
    if let Some(pos) = models.iter().position(|item| {
        item.as_object()
            .and_then(|obj| obj.get("id"))
            .and_then(JsonValue::as_str)
            == Some(input.served_model_name.as_str())
    }) {
        models[pos] = replacement;
    } else {
        models.push(replacement);
    }

    write_json_object(&target, root)
}

fn detach_pi(path: &Path, scope: &DetachScope) -> Result<Option<()>, String> {
    let target = resolve_config_target(path)?;
    if !target.exists {
        return Ok(None);
    }
    let mut root = load_json_object(&target, path)?;
    let Some(providers_val) = root.get_mut("providers") else {
        return Ok(None);
    };
    let providers = providers_val.as_object_mut().ok_or_else(|| {
        format!(
            "conflicting JSON type at 'providers' in '{}': expected an object",
            path.display()
        )
    })?;
    let Some(genie_val) = providers.get_mut("genie") else {
        return Ok(None);
    };
    let genie = genie_val.as_object_mut().ok_or_else(|| {
        format!(
            "conflicting JSON type at 'providers.genie' in '{}': expected an object",
            path.display()
        )
    })?;

    let mut changed = false;
    let should_remove_provider = if let Some(models_val) = genie.get_mut("models") {
        let models = models_val.as_array_mut().ok_or_else(|| {
            format!(
                "conflicting JSON type at 'providers.genie.models' in '{}': expected an array",
                path.display()
            )
        })?;
        let before = models.len();
        match scope {
            DetachScope::All => {
                models.clear();
                changed = true;
            }
            DetachScope::Models(_) => {
                models.retain(|item| {
                    !item
                        .as_object()
                        .and_then(|obj| obj.get("id"))
                        .and_then(JsonValue::as_str)
                        .is_some_and(|id| scope.matches(id))
                });
                if models.len() != before {
                    changed = true;
                }
            }
        }
        models.is_empty()
    } else if matches!(scope, DetachScope::All) {
        changed = true;
        true
    } else {
        false
    };

    if should_remove_provider && changed {
        providers.remove("genie");
    }

    if !changed {
        return Ok(None);
    }
    write_json_object(&target, root)?;
    Ok(Some(()))
}

// ============================================================================
// 2. Codex (`~/.codex/config.toml`)
// ============================================================================

fn attach_codex(path: &Path, input: &AttachSyncInput, base_url: &str) -> Result<(), String> {
    let target = resolve_config_target(path)?;
    let mut doc = load_toml_document(&target, path)?;

    for root_key in ["model", "model_provider"] {
        if let Some(existing) = doc.get(root_key) {
            if !existing.is_str() {
                return Err(format!(
                    "conflicting TOML type at '{root_key}' in '{}': expected a string value",
                    path.display()
                ));
            }
        }
    }

    doc["model"] = toml_edit::value(input.served_model_name.as_str());
    doc["model_provider"] = toml_edit::value("genie");

    let providers_item = ensure_toml_root_table(&mut doc, "model_providers", path)?;
    let genie = ensure_toml_child_table(providers_item, "genie", "model_providers.genie", path)?;
    genie.insert("name", toml_edit::value("Genie"));
    genie.insert("base_url", toml_edit::value(openai_base_url(base_url)));
    genie.insert("wire_api", toml_edit::value("responses"));
    genie.insert("requires_openai_auth", toml_edit::value(true));

    write_file_atomic(&target, doc.to_string().as_bytes())
}

fn remove_toml_root_key_preserving_comments(doc: &mut DocumentMut, key: &str) {
    let saved_comments: Option<String> = doc
        .key(key)
        .and_then(|k| k.leaf_decor().prefix())
        .and_then(|raw| raw.as_str())
        .and_then(|prefix| {
            prefix.contains('#').then(|| {
                let mut kept = String::new();
                for line in prefix.lines() {
                    if line.trim_start().starts_with('#') {
                        kept.push_str(line);
                        kept.push('\n');
                    }
                }
                kept
            })
        })
        .filter(|s| !s.is_empty());

    doc.remove(key);

    if let Some(comments) = saved_comments {
        let mut combined = doc
            .decor()
            .prefix()
            .and_then(|raw| raw.as_str())
            .unwrap_or("")
            .to_string();
        combined.push_str(&comments);
        doc.decor_mut().set_prefix(combined);
    }
}

fn detach_codex(
    path: &Path,
    scope: &DetachScope,
    remaining_generation_model_count: usize,
) -> Result<Option<()>, String> {
    let target = resolve_config_target(path)?;
    if !target.exists {
        return Ok(None);
    }
    let mut doc = load_toml_document(&target, path)?;
    let mut changed = false;

    let root_provider = doc
        .get("model_provider")
        .and_then(Item::as_str)
        .map(str::to_string);
    let root_model = doc.get("model").and_then(Item::as_str).map(str::to_string);

    let root_matches = root_provider.as_deref() == Some("genie")
        && match scope {
            DetachScope::All => true,
            DetachScope::Models(_) => root_model
                .as_deref()
                .is_some_and(|model_id| scope.matches(model_id)),
        };

    if root_matches {
        remove_toml_root_key_preserving_comments(&mut doc, "model");
        remove_toml_root_key_preserving_comments(&mut doc, "model_provider");
        changed = true;
    }

    let root_still_uses_genie = doc.get("model_provider").and_then(Item::as_str) == Some("genie");
    let should_remove_provider = matches!(scope, DetachScope::All)
        || (remaining_generation_model_count == 0 && !root_still_uses_genie);

    if should_remove_provider {
        let mut remove_providers_table = false;
        if let Some(providers_item) = doc.get_mut("model_providers") {
            let providers = providers_item.as_table_like_mut().ok_or_else(|| {
                format!(
                    "conflicting TOML type at 'model_providers' in '{}': expected a table",
                    path.display()
                )
            })?;
            if providers.remove("genie").is_some() {
                changed = true;
                if providers.is_empty() {
                    remove_providers_table = true;
                }
            }
        }
        if remove_providers_table {
            doc.remove("model_providers");
        }
    }

    if !changed {
        return Ok(None);
    }
    write_file_atomic(&target, doc.to_string().as_bytes())?;
    Ok(Some(()))
}

// ============================================================================
// 3. Claude Code (`~/.claude/settings.json`)
// ============================================================================

fn attach_claude_code(path: &Path, input: &AttachSyncInput, base_url: &str) -> Result<(), String> {
    let target = resolve_config_target(path)?;
    let mut root = load_json_object(&target, path)?;
    let env_map = ensure_json_object(&mut root, "env", path)?;

    env_map.insert(
        "ANTHROPIC_BASE_URL".to_string(),
        JsonValue::String(base_url.to_string()),
    );
    env_map.insert(
        "ANTHROPIC_AUTH_TOKEN".to_string(),
        JsonValue::String("local".to_string()),
    );
    env_map.insert(
        "ANTHROPIC_MODEL".to_string(),
        JsonValue::String(input.served_model_name.clone()),
    );

    write_json_object(&target, root)
}

fn detach_claude_code(
    path: &Path,
    scope: &DetachScope,
    base_url: &str,
) -> Result<Option<()>, String> {
    let target = resolve_config_target(path)?;
    if !target.exists {
        return Ok(None);
    }
    let mut root = load_json_object(&target, path)?;
    let Some(env_val) = root.get_mut("env") else {
        return Ok(None);
    };
    let env_map = env_val.as_object_mut().ok_or_else(|| {
        format!(
            "conflicting JSON type at 'env' in '{}': expected an object",
            path.display()
        )
    })?;

    let url_matches = env_map
        .get("ANTHROPIC_BASE_URL")
        .and_then(JsonValue::as_str)
        .is_some_and(|existing| claude_base_urls_match(existing, base_url));
    if !url_matches {
        return Ok(None);
    }

    let model_matches = match scope {
        DetachScope::All => true,
        DetachScope::Models(_) => env_map
            .get("ANTHROPIC_MODEL")
            .and_then(JsonValue::as_str)
            .is_some_and(|model_id| scope.matches(model_id)),
    };
    if !model_matches {
        return Ok(None);
    }

    let removed_base = env_map.remove("ANTHROPIC_BASE_URL").is_some();
    let removed_token = env_map.remove("ANTHROPIC_AUTH_TOKEN").is_some();
    let removed_model = env_map.remove("ANTHROPIC_MODEL").is_some();
    if !removed_base && !removed_token && !removed_model {
        return Ok(None);
    }

    if env_map.is_empty() {
        root.remove("env");
    }

    write_json_object(&target, root)?;
    Ok(Some(()))
}

// ============================================================================
// 4. Kimi Code (`$KIMI_CODE_HOME/config.toml` or `~/.kimi-code/config.toml`)
// ============================================================================

fn attach_kimi_code(path: &Path, input: &AttachSyncInput, base_url: &str) -> Result<(), String> {
    let target = resolve_config_target(path)?;
    let mut doc = load_toml_document(&target, path)?;

    let providers_item = ensure_toml_root_table(&mut doc, "providers", path)?;
    let genie_provider = ensure_toml_child_table(providers_item, "genie", "providers.genie", path)?;
    genie_provider.insert("api_key", toml_edit::value("local"));
    genie_provider.insert("base_url", toml_edit::value(openai_base_url(base_url)));
    genie_provider.insert("type", toml_edit::value("openai"));

    let model_key = format!("genie/{}", input.served_model_name);
    let models_item = ensure_toml_root_table(&mut doc, "models", path)?;
    let model_display_key = format!("models.\"{model_key}\"");
    let model_table = ensure_toml_child_table(models_item, &model_key, &model_display_key, path)?;

    let (context, max_output) = resolved_context_and_output(input);
    let mut capabilities = Array::new();
    capabilities.push("thinking");
    capabilities.push("always_thinking");
    if input.metadata.supports_vision {
        capabilities.push("image_in");
    }
    if input.metadata.supports_video {
        capabilities.push("video_in");
    }
    capabilities.push("tool_use");
    capabilities.push("dynamically_loaded_tools");

    let support_efforts = Array::new();
    let context_i64 = i64::try_from(context).unwrap_or(i64::MAX);
    let max_output_i64 = i64::try_from(max_output).unwrap_or(i64::MAX);

    model_table.insert("default_effort", toml_edit::value("max"));
    model_table.insert("capabilities", toml_edit::value(capabilities));
    model_table.insert("max_context_size", toml_edit::value(context_i64));
    model_table.insert("max_output_size", toml_edit::value(max_output_i64));
    model_table.insert(
        "display_name",
        toml_edit::value(genie_display_name(&input.served_model_name)),
    );
    model_table.insert("model", toml_edit::value(input.served_model_name.as_str()));
    model_table.insert("provider", toml_edit::value("genie"));
    model_table.insert("support_efforts", toml_edit::value(support_efforts));

    write_file_atomic(&target, doc.to_string().as_bytes())
}

fn detach_kimi_code(path: &Path, scope: &DetachScope) -> Result<Option<()>, String> {
    let target = resolve_config_target(path)?;
    if !target.exists {
        return Ok(None);
    }
    let mut doc = load_toml_document(&target, path)?;
    let mut changed = false;
    let mut removed_keys = Vec::new();
    let mut has_remaining_genie_models = false;
    let mut remove_models_table = false;

    if let Some(models_item) = doc.get_mut("models") {
        let models = models_item.as_table_like_mut().ok_or_else(|| {
            format!(
                "conflicting TOML type at 'models' in '{}': expected a table",
                path.display()
            )
        })?;

        let keys_to_remove: Vec<String> = match scope {
            DetachScope::All => models
                .iter()
                .filter_map(|(key, item)| {
                    let is_genie = item
                        .as_table_like()
                        .and_then(|t| t.get("provider"))
                        .and_then(Item::as_str)
                        == Some("genie");
                    is_genie.then(|| key.to_string())
                })
                .collect(),
            DetachScope::Models(names) => names
                .iter()
                .map(|name| format!("genie/{name}"))
                .filter(|key| models.contains_key(key))
                .collect(),
        };

        for key in keys_to_remove {
            if models.remove(&key).is_some() {
                removed_keys.push(key);
                changed = true;
            }
        }

        has_remaining_genie_models = models.iter().any(|(_, item)| {
            item.as_table_like()
                .and_then(|t| t.get("provider"))
                .and_then(Item::as_str)
                == Some("genie")
        });

        if changed && models.is_empty() {
            remove_models_table = true;
        }
    }

    if remove_models_table {
        doc.remove("models");
    }

    if let Some(default_model) = doc
        .get("default_model")
        .and_then(Item::as_str)
        .map(str::to_string)
    {
        if removed_keys.iter().any(|key| key == &default_model) {
            remove_toml_root_key_preserving_comments(&mut doc, "default_model");
            changed = true;
        }
    }

    if !has_remaining_genie_models && (changed || matches!(scope, DetachScope::All)) {
        let mut remove_providers_table = false;
        if let Some(providers_item) = doc.get_mut("providers") {
            let providers = providers_item.as_table_like_mut().ok_or_else(|| {
                format!(
                    "conflicting TOML type at 'providers' in '{}': expected a table",
                    path.display()
                )
            })?;
            if providers.remove("genie").is_some() {
                changed = true;
                if providers.is_empty() {
                    remove_providers_table = true;
                }
            }
        }
        if remove_providers_table {
            doc.remove("providers");
        }
    }

    if !changed {
        return Ok(None);
    }
    write_file_atomic(&target, doc.to_string().as_bytes())?;
    Ok(Some(()))
}

// ============================================================================
// 5. Qwen (`~/.qwen/settings.json`)
// ============================================================================

fn qwen_default_temperature(metadata: &ModelAgentMetadata) -> Number {
    metadata
        .default_temperature
        .clone()
        .unwrap_or_else(|| Number::from(1u64))
}

fn qwen_default_top_p(metadata: &ModelAgentMetadata) -> Number {
    metadata.default_top_p.clone().unwrap_or_else(|| {
        serde_json::from_str::<Number>("0.9").expect("literal 0.9 is a valid JSON number")
    })
}

fn attach_qwen(path: &Path, input: &AttachSyncInput, base_url: &str) -> Result<(), String> {
    let target = resolve_config_target(path)?;
    let mut root = load_json_object(&target, path)?;

    {
        let env_map = ensure_json_object(&mut root, "env", path)?;
        env_map.insert(
            QWEN_GENIE_ENV_KEY.to_string(),
            JsonValue::String("local".to_string()),
        );
    }

    let model_providers = ensure_json_object(&mut root, "modelProviders", path)?;
    let openai_models = ensure_json_array(model_providers, "openai", path)?;

    let (context, _max_output) = resolved_context_and_output(input);
    let mut generation_config = Map::new();
    if input.metadata.supports_vision {
        generation_config.insert(
            "modalities".to_string(),
            serde_json::json!({ "image": true }),
        );
    }
    generation_config.insert(
        "extra_body".to_string(),
        serde_json::json!({
            "enable_thinking": true,
            "reasoning_effort": "max"
        }),
    );
    generation_config.insert(
        "samplingParams".to_string(),
        serde_json::json!({
            "temperature": qwen_default_temperature(&input.metadata),
            "top_p": qwen_default_top_p(&input.metadata)
        }),
    );
    generation_config.insert("contextWindowSize".to_string(), serde_json::json!(context));

    let entry = serde_json::json!({
        "id": input.served_model_name,
        "name": genie_display_name(&input.served_model_name),
        "baseUrl": openai_base_url(base_url),
        "envKey": QWEN_GENIE_ENV_KEY,
        "generationConfig": JsonValue::Object(generation_config),
    });

    if let Some(pos) = openai_models.iter().position(|item| {
        item.as_object().is_some_and(|obj| {
            obj.get("id").and_then(JsonValue::as_str) == Some(input.served_model_name.as_str())
                && obj.get("envKey").and_then(JsonValue::as_str) == Some(QWEN_GENIE_ENV_KEY)
        })
    }) {
        openai_models[pos] = entry;
    } else {
        openai_models.push(entry);
    }

    write_json_object(&target, root)
}

fn detach_qwen(path: &Path, scope: &DetachScope) -> Result<Option<()>, String> {
    let target = resolve_config_target(path)?;
    if !target.exists {
        return Ok(None);
    }
    let mut root = load_json_object(&target, path)?;
    let mut changed = false;
    let mut has_remaining_genie = false;

    if let Some(mp_val) = root.get_mut("modelProviders") {
        let model_providers = mp_val.as_object_mut().ok_or_else(|| {
            format!(
                "conflicting JSON type at 'modelProviders' in '{}': expected an object",
                path.display()
            )
        })?;
        if let Some(openai_val) = model_providers.get_mut("openai") {
            let openai_models = openai_val.as_array_mut().ok_or_else(|| {
                format!(
                    "conflicting JSON type at 'modelProviders.openai' in '{}': expected an array",
                    path.display()
                )
            })?;
            let before = openai_models.len();
            openai_models.retain(|item| {
                let Some(obj) = item.as_object() else {
                    return true;
                };
                if obj.get("envKey").and_then(JsonValue::as_str) != Some(QWEN_GENIE_ENV_KEY) {
                    return true;
                }
                match scope {
                    DetachScope::All => false,
                    DetachScope::Models(_) => !obj
                        .get("id")
                        .and_then(JsonValue::as_str)
                        .is_some_and(|id| scope.matches(id)),
                }
            });
            if openai_models.len() != before {
                changed = true;
            }
            has_remaining_genie = openai_models.iter().any(|item| {
                item.as_object()
                    .and_then(|obj| obj.get("envKey"))
                    .and_then(JsonValue::as_str)
                    == Some(QWEN_GENIE_ENV_KEY)
            });
        }
    }

    if !has_remaining_genie && (changed || matches!(scope, DetachScope::All)) {
        if let Some(env_val) = root.get_mut("env") {
            let env_map = env_val.as_object_mut().ok_or_else(|| {
                format!(
                    "conflicting JSON type at 'env' in '{}': expected an object",
                    path.display()
                )
            })?;
            if env_map.remove(QWEN_GENIE_ENV_KEY).is_some() {
                changed = true;
            }
        }
    }

    if !changed {
        return Ok(None);
    }
    write_json_object(&target, root)?;
    Ok(Some(()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::os::unix::fs::symlink;

    struct TempHome {
        root: PathBuf,
    }

    impl TempHome {
        fn new(label: &str) -> Self {
            static COUNTER: AtomicU64 = AtomicU64::new(0);
            let seq = COUNTER.fetch_add(1, Ordering::Relaxed);
            let nanos = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map_or(0, |d| d.as_nanos());
            let root = std::env::temp_dir().join(format!(
                "genie-agent-config-{label}-{}-{seq}-{nanos}",
                std::process::id()
            ));
            fs::create_dir_all(&root).expect("create temp home");
            Self { root }
        }

        fn path(&self) -> &Path {
            &self.root
        }

        fn env(&self) -> AgentPathsEnv {
            AgentPathsEnv::with_home(&self.root, None)
        }
    }

    impl Drop for TempHome {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.root);
        }
    }

    fn selection(args: &[&str]) -> AgentSelection {
        let mut sel = AgentSelection::default();
        for arg in args {
            sel.parse_arg(arg).expect("valid selection arg");
        }
        sel
    }

    fn gen_input(name: &str, endpoint: &str) -> AttachSyncInput {
        AttachSyncInput {
            served_model_name: name.to_string(),
            kind: ModelKind::Generation,
            context: Some(262_144),
            metadata: ModelAgentMetadata {
                supports_vision: true,
                supports_video: false,
                kind_verified: true,
                default_temperature: None,
                default_top_p: None,
            },
            endpoint: endpoint.to_string(),
        }
    }

    #[test]
    fn agent_selection_parses_case_insensitively_deduplicates_and_rejects_invalid() {
        let sel = selection(&["Pi,QWEN", "codex", "pi", "Claude-Code,kimi-code"]);
        assert!(!sel.include_installed_all);
        assert_eq!(
            sel.explicit,
            vec![
                AgentTarget::Pi,
                AgentTarget::Qwen,
                AgentTarget::Codex,
                AgentTarget::ClaudeCode,
                AgentTarget::KimiCode,
            ]
        );

        let all_sel = selection(&["ALL", "pi"]);
        assert!(all_sel.include_installed_all);
        assert_eq!(all_sel.explicit, vec![AgentTarget::Pi]);

        for invalid in ["", "   ", "pi,", ",qwen", "pi,,qwen", "pi, ,qwen", "cursor"] {
            let mut bad = AgentSelection::default();
            assert!(
                bad.parse_arg(invalid).is_err(),
                "expected invalid --agent value '{invalid}' to fail"
            );
        }
    }

    #[test]
    fn endpoint_normalization_handles_wildcards_ipv6_and_default_ports() {
        assert_eq!(
            normalize_base_url("http://0.0.0.0:8000").unwrap(),
            "http://127.0.0.1:8000"
        );
        assert_eq!(
            normalize_base_url("http://:::8000").unwrap(),
            "http://127.0.0.1:8000"
        );
        assert_eq!(
            normalize_base_url("http://[::]:8000/").unwrap(),
            "http://127.0.0.1:8000"
        );
        assert_eq!(
            normalize_base_url("http://::1:9000").unwrap(),
            "http://[::1]:9000"
        );
        assert_eq!(
            normalize_base_url("http://[::1]:9000").unwrap(),
            "http://[::1]:9000"
        );
        assert_eq!(
            normalize_base_url("http://127.0.0.1:80").unwrap(),
            "http://127.0.0.1"
        );
        assert_eq!(
            normalize_base_url("http://127.0.0.1:443").unwrap(),
            "http://127.0.0.1:443"
        );
        assert_eq!(
            normalize_base_url("https://127.0.0.1:443/").unwrap(),
            "https://127.0.0.1"
        );
        assert_eq!(
            normalize_base_url("https://127.0.0.1:80").unwrap(),
            "https://127.0.0.1:80"
        );
        assert_eq!(
            normalize_base_url("http://192.168.1.5:8080").unwrap(),
            "http://192.168.1.5:8080"
        );
        assert_eq!(
            openai_base_url("http://127.0.0.1:8000"),
            "http://127.0.0.1:8000/v1"
        );

        assert!(claude_base_urls_match(
            "http://localhost:8000/",
            "http://127.0.0.1:8000"
        ));
        assert!(claude_base_urls_match(
            "HTTP://LOCALHOST:80/",
            "http://127.0.0.1"
        ));
        assert!(claude_base_urls_match(
            "https://LocalHost:443",
            "https://127.0.0.1"
        ));
        assert!(!claude_base_urls_match(
            "http://127.0.0.1:443",
            "http://127.0.0.1"
        ));
        assert!(!claude_base_urls_match(
            "https://api.anthropic.com",
            "http://127.0.0.1:8000"
        ));
        assert!(!claude_base_urls_match(
            "http://127.0.0.1:8000/v1",
            "http://127.0.0.1:8000"
        ));
    }

    #[test]
    fn pi_attach_replace_kind_flip_and_detach_preserve_schema_and_siblings() {
        let home = TempHome::new("pi");
        let pi_path = home.path().join(".pi/agent/models.json");
        fs::create_dir_all(pi_path.parent().unwrap()).unwrap();
        fs::write(
            &pi_path,
            serde_json::to_string_pretty(&serde_json::json!({
                "$schema": "https://pi.dev/schemas/models.schema.json",
                "providers": {
                    "openai": {
                        "api": "openai-completions",
                        "baseUrl": "https://api.openai.com/v1",
                        "apiKey": "sk-preserve-me",
                        "models": [{"id": "gpt-5"}]
                    }
                }
            }))
            .unwrap(),
        )
        .unwrap();

        // 1. Attach Generation (vision)
        let report = sync_attach(
            &selection(&["pi"]),
            &home.env(),
            &gen_input("qwen4", "http://0.0.0.0:8000"),
        );
        assert!(report.error_summary().is_none());
        let doc: JsonValue = serde_json::from_str(&fs::read_to_string(&pi_path).unwrap()).unwrap();
        assert_eq!(doc["$schema"], "https://pi.dev/schemas/models.schema.json");
        assert_eq!(doc["providers"]["openai"]["apiKey"], "sk-preserve-me");
        assert_eq!(doc["providers"]["genie"]["api"], "openai-completions");
        assert_eq!(
            doc["providers"]["genie"]["baseUrl"],
            "http://127.0.0.1:8000/v1"
        );
        assert_eq!(doc["providers"]["genie"]["apiKey"], "local");
        let gen_entry = &doc["providers"]["genie"]["models"][0];
        assert_eq!(gen_entry["id"], "qwen4");
        assert_eq!(gen_entry["name"], "[Genie] qwen4");
        assert_eq!(gen_entry["reasoning"], true);
        assert_eq!(gen_entry["input"], serde_json::json!(["text", "image"]));
        assert_eq!(gen_entry["contextWindow"], 262_144);
        assert_eq!(gen_entry["maxTokens"], 128_000);

        // 2. Replace same id flipping Generation -> Decision (vision) removes stale fields
        let decision_vlm = AttachSyncInput {
            served_model_name: "qwen4".to_string(),
            kind: ModelKind::Decision,
            context: None,
            metadata: ModelAgentMetadata {
                supports_vision: true,
                supports_video: false,
                kind_verified: true,
                default_temperature: None,
                default_top_p: None,
            },
            endpoint: "http://0.0.0.0:8000".to_string(),
        };
        let report = sync_attach(&selection(&["pi"]), &home.env(), &decision_vlm);
        assert!(report.error_summary().is_none());
        let doc: JsonValue = serde_json::from_str(&fs::read_to_string(&pi_path).unwrap()).unwrap();
        assert_eq!(
            doc["providers"]["genie"]["models"]
                .as_array()
                .unwrap()
                .len(),
            1
        );
        let cls_entry = &doc["providers"]["genie"]["models"][0];
        assert_eq!(cls_entry["type"], "classifier");
        assert_eq!(cls_entry["api"], "typesafe-system-one");
        assert_eq!(cls_entry["contextWindow"], 65_536);
        assert_eq!(cls_entry["input"], serde_json::json!(["text", "image"]));
        assert_eq!(
            cls_entry["compat"],
            serde_json::json!({
                "imageInput": "images",
                "sendImageOptInHeader": false
            })
        );
        assert!(cls_entry.get("reasoning").is_none());
        assert!(cls_entry.get("maxTokens").is_none());

        // 3. Replace same id flipping to text-only Decision omits compat
        let decision_text = AttachSyncInput {
            metadata: ModelAgentMetadata {
                supports_vision: false,
                ..decision_vlm.metadata.clone()
            },
            ..decision_vlm
        };
        let report = sync_attach(&selection(&["pi"]), &home.env(), &decision_text);
        assert!(report.error_summary().is_none());
        let doc: JsonValue = serde_json::from_str(&fs::read_to_string(&pi_path).unwrap()).unwrap();
        let cls_text = &doc["providers"]["genie"]["models"][0];
        assert_eq!(cls_text["input"], serde_json::json!(["text"]));
        assert!(cls_text.get("compat").is_none());

        // 4. Replace back Decision -> Generation (text-only) removes classifier fields
        let gen_text = AttachSyncInput {
            served_model_name: "qwen4".to_string(),
            kind: ModelKind::Generation,
            context: Some(32_768),
            metadata: ModelAgentMetadata {
                supports_vision: false,
                supports_video: false,
                kind_verified: true,
                default_temperature: None,
                default_top_p: None,
            },
            endpoint: "http://0.0.0.0:8000".to_string(),
        };
        let report = sync_attach(&selection(&["pi"]), &home.env(), &gen_text);
        assert!(report.error_summary().is_none());
        let doc: JsonValue = serde_json::from_str(&fs::read_to_string(&pi_path).unwrap()).unwrap();
        let back_gen = &doc["providers"]["genie"]["models"][0];
        assert!(back_gen.get("type").is_none());
        assert!(back_gen.get("api").is_none());
        assert!(back_gen.get("compat").is_none());
        assert_eq!(back_gen["reasoning"], true);
        assert_eq!(back_gen["input"], serde_json::json!(["text"]));
        assert_eq!(back_gen["maxTokens"], 32_768);

        // 5. Detach last model removes providers.genie but keeps $schema & openai
        let report = sync_detach(
            &selection(&["pi"]),
            &home.env(),
            &DetachSyncInput {
                scope: DetachScope::Models(vec!["qwen4".to_string()]),
                endpoint: "http://0.0.0.0:8000".to_string(),
                remaining_generation_model_count: 0,
            },
        );
        assert!(report.error_summary().is_none());
        let doc: JsonValue = serde_json::from_str(&fs::read_to_string(&pi_path).unwrap()).unwrap();
        assert!(doc["providers"].get("genie").is_none());
        assert_eq!(doc["providers"]["openai"]["apiKey"], "sk-preserve-me");
        assert_eq!(doc["$schema"], "https://pi.dev/schemas/models.schema.json");
    }

    #[test]
    fn codex_preserves_comments_siblings_handles_inline_tables_and_guards_dangling_provider() {
        let home = TempHome::new("codex");
        let codex_path = home.path().join(".codex/config.toml");
        fs::create_dir_all(codex_path.parent().unwrap()).unwrap();
        let initial = "\
# User top comment
model = \"gpt-5\"
model_provider = \"openai\"

# Keep sibling provider intact
[model_providers.openai]
name = \"OpenAI\"
base_url = \"https://api.openai.com/v1\"
";
        fs::write(&codex_path, initial).unwrap();

        // Attach sets root model/provider and [model_providers.genie]
        let report = sync_attach(
            &selection(&["codex"]),
            &home.env(),
            &gen_input("qwen4", "http://:::8000"),
        );
        assert!(report.error_summary().is_none());
        let after_attach = fs::read_to_string(&codex_path).unwrap();
        assert!(after_attach.contains("# User top comment"));
        assert!(after_attach.contains("# Keep sibling provider intact"));
        let parsed: DocumentMut = after_attach.parse().unwrap();
        assert_eq!(parsed["model"].as_str(), Some("qwen4"));
        assert_eq!(parsed["model_provider"].as_str(), Some("genie"));
        assert_eq!(
            parsed["model_providers"]["genie"]["name"].as_str(),
            Some("Genie")
        );
        assert_eq!(
            parsed["model_providers"]["genie"]["base_url"].as_str(),
            Some("http://127.0.0.1:8000/v1")
        );
        assert_eq!(
            parsed["model_providers"]["genie"]["wire_api"].as_str(),
            Some("responses")
        );
        assert_eq!(
            parsed["model_providers"]["genie"]["requires_openai_auth"].as_bool(),
            Some(true)
        );
        assert_eq!(
            parsed["model_providers"]["openai"]["base_url"].as_str(),
            Some("https://api.openai.com/v1")
        );

        // Detaching a DIFFERENT model when remaining_generation_model_count == 0 MUST NOT
        // remove [model_providers.genie] because root model_provider == "genie" still
        // references "qwen4" (prevents dangling provider!).
        let report = sync_detach(
            &selection(&["codex"]),
            &home.env(),
            &DetachSyncInput {
                scope: DetachScope::Models(vec!["other-model".to_string()]),
                endpoint: "http://127.0.0.1:8000".to_string(),
                remaining_generation_model_count: 0,
            },
        );
        assert!(report.error_summary().is_none());
        let parsed: DocumentMut = fs::read_to_string(&codex_path).unwrap().parse().unwrap();
        assert_eq!(parsed["model"].as_str(), Some("qwen4"));
        assert_eq!(parsed["model_provider"].as_str(), Some("genie"));
        assert!(parsed["model_providers"].get("genie").is_some());

        // Detaching "qwen4" with 1 generation model still remaining removes root keys
        // but keeps [model_providers.genie].
        let report = sync_detach(
            &selection(&["codex"]),
            &home.env(),
            &DetachSyncInput {
                scope: DetachScope::Models(vec!["qwen4".to_string()]),
                endpoint: "http://127.0.0.1:8000".to_string(),
                remaining_generation_model_count: 1,
            },
        );
        assert!(report.error_summary().is_none());
        let after_detach = fs::read_to_string(&codex_path).unwrap();
        assert!(
            after_detach.contains("# User top comment"),
            "top comment above removed root model key must survive detach:\n{after_detach}"
        );
        assert!(after_detach.contains("# Keep sibling provider intact"));
        let parsed: DocumentMut = after_detach.parse().unwrap();
        assert!(parsed.get("model").is_none());
        assert!(parsed.get("model_provider").is_none());
        assert!(parsed["model_providers"].get("genie").is_some());

        // Switching user back to openai and detaching last generation model leaves
        // openai root untouched while removing [model_providers.genie].
        let mut switched = parsed;
        switched["model"] = toml_edit::value("gpt-5");
        switched["model_provider"] = toml_edit::value("openai");
        fs::write(&codex_path, switched.to_string()).unwrap();

        let report = sync_detach(
            &selection(&["codex"]),
            &home.env(),
            &DetachSyncInput {
                scope: DetachScope::Models(vec!["qwen4".to_string()]),
                endpoint: "http://127.0.0.1:8000".to_string(),
                remaining_generation_model_count: 0,
            },
        );
        assert!(report.error_summary().is_none());
        let final_doc: DocumentMut = fs::read_to_string(&codex_path).unwrap().parse().unwrap();
        assert_eq!(final_doc["model"].as_str(), Some("gpt-5"));
        assert_eq!(final_doc["model_provider"].as_str(), Some("openai"));
        assert!(final_doc["model_providers"].get("genie").is_none());
        assert!(final_doc["model_providers"].get("openai").is_some());

        // Existing inline table at model_providers handles attach cleanly without panic
        fs::write(
            &codex_path,
            "model_providers = { openai = { name = \"OpenAI\" } }\n",
        )
        .unwrap();
        let report = sync_attach(
            &selection(&["codex"]),
            &home.env(),
            &gen_input("qwen4", "http://127.0.0.1:8000"),
        );
        assert!(report.error_summary().is_none());
        let inline_doc: DocumentMut = fs::read_to_string(&codex_path).unwrap().parse().unwrap();
        assert_eq!(
            inline_doc["model_providers"]["genie"]["wire_api"].as_str(),
            Some("responses")
        );
        assert_eq!(
            inline_doc["model_providers"]["openai"]["name"].as_str(),
            Some("OpenAI")
        );

        // Non-string root model or model_provider (e.g. inline table, array, integer) fails closed
        let bad_codex = "model = { id = \"custom\" }\nmodel_provider = \"openai\"\n";
        fs::write(&codex_path, bad_codex).unwrap();
        let report = sync_attach(
            &selection(&["codex"]),
            &home.env(),
            &gen_input("qwen4", "http://127.0.0.1:8000"),
        );
        let err = report
            .error_summary()
            .expect("non-string root model must fail closed");
        assert!(err.contains("expected a string value"), "err={err}");
        assert_eq!(fs::read_to_string(&codex_path).unwrap(), bad_codex);
    }

    #[test]
    fn claude_code_attach_and_detach_honor_url_and_model_ownership() {
        let home = TempHome::new("claude");
        let claude_path = home.path().join(".claude/settings.json");
        fs::create_dir_all(claude_path.parent().unwrap()).unwrap();
        fs::write(
            &claude_path,
            serde_json::to_string_pretty(&serde_json::json!({
                "theme": "dark",
                "env": {
                    "CUSTOM_SECRET": "keep-this-secret"
                }
            }))
            .unwrap(),
        )
        .unwrap();

        let report = sync_attach(
            &selection(&["claude-code"]),
            &home.env(),
            &gen_input("qwen4", "http://0.0.0.0:8000"),
        );
        assert!(report.error_summary().is_none());
        let doc: JsonValue =
            serde_json::from_str(&fs::read_to_string(&claude_path).unwrap()).unwrap();
        assert_eq!(doc["theme"], "dark");
        assert_eq!(doc["env"]["CUSTOM_SECRET"], "keep-this-secret");
        assert_eq!(doc["env"]["ANTHROPIC_BASE_URL"], "http://127.0.0.1:8000");
        assert_eq!(doc["env"]["ANTHROPIC_AUTH_TOKEN"], "local");
        assert_eq!(doc["env"]["ANTHROPIC_MODEL"], "qwen4");

        // Rewrite URL to localhost with trailing slash; detach with different model skips
        let mut modified = doc;
        modified["env"]["ANTHROPIC_BASE_URL"] =
            JsonValue::String("http://LOCALHOST:8000/".to_string());
        fs::write(
            &claude_path,
            serde_json::to_string_pretty(&modified).unwrap(),
        )
        .unwrap();

        let report = sync_detach(
            &selection(&["claude-code"]),
            &home.env(),
            &DetachSyncInput {
                scope: DetachScope::Models(vec!["other".to_string()]),
                endpoint: "http://127.0.0.1:8000".to_string(),
                remaining_generation_model_count: 0,
            },
        );
        assert!(report.error_summary().is_none());
        let doc: JsonValue =
            serde_json::from_str(&fs::read_to_string(&claude_path).unwrap()).unwrap();
        assert_eq!(doc["env"]["ANTHROPIC_MODEL"], "qwen4");

        // Detach with matching model removes the 3 keys and preserves CUSTOM_SECRET
        let report = sync_detach(
            &selection(&["claude-code"]),
            &home.env(),
            &DetachSyncInput {
                scope: DetachScope::Models(vec!["qwen4".to_string()]),
                endpoint: "http://127.0.0.1:8000".to_string(),
                remaining_generation_model_count: 0,
            },
        );
        assert!(report.error_summary().is_none());
        let doc: JsonValue =
            serde_json::from_str(&fs::read_to_string(&claude_path).unwrap()).unwrap();
        assert!(doc["env"].get("ANTHROPIC_BASE_URL").is_none());
        assert!(doc["env"].get("ANTHROPIC_AUTH_TOKEN").is_none());
        assert!(doc["env"].get("ANTHROPIC_MODEL").is_none());
        assert_eq!(doc["env"]["CUSTOM_SECRET"], "keep-this-secret");

        // If env has ONLY the 3 Genie keys, detach removes the empty `env` key
        fs::write(
            &claude_path,
            serde_json::to_string_pretty(&serde_json::json!({
                "theme": "dark",
                "env": {
                    "ANTHROPIC_BASE_URL": "http://127.0.0.1:8000",
                    "ANTHROPIC_AUTH_TOKEN": "local",
                    "ANTHROPIC_MODEL": "qwen4"
                }
            }))
            .unwrap(),
        )
        .unwrap();
        let report = sync_detach(
            &selection(&["claude-code"]),
            &home.env(),
            &DetachSyncInput {
                scope: DetachScope::All,
                endpoint: "http://127.0.0.1:8000".to_string(),
                remaining_generation_model_count: 0,
            },
        );
        assert!(report.error_summary().is_none());
        let doc: JsonValue =
            serde_json::from_str(&fs::read_to_string(&claude_path).unwrap()).unwrap();
        assert!(doc.get("env").is_none());
        assert_eq!(doc["theme"], "dark");

        // Non-Genie URL is never touched even on `--all`
        fs::write(
            &claude_path,
            serde_json::to_string_pretty(&serde_json::json!({
                "env": {
                    "ANTHROPIC_BASE_URL": "https://api.anthropic.com",
                    "ANTHROPIC_AUTH_TOKEN": "sk-ant-real",
                    "ANTHROPIC_MODEL": "claude-sonnet"
                }
            }))
            .unwrap(),
        )
        .unwrap();
        let report = sync_detach(
            &selection(&["claude-code"]),
            &home.env(),
            &DetachSyncInput {
                scope: DetachScope::All,
                endpoint: "http://127.0.0.1:8000".to_string(),
                remaining_generation_model_count: 0,
            },
        );
        assert!(report.error_summary().is_none());
        let doc: JsonValue =
            serde_json::from_str(&fs::read_to_string(&claude_path).unwrap()).unwrap();
        assert_eq!(doc["env"]["ANTHROPIC_AUTH_TOKEN"], "sk-ant-real");
    }

    #[test]
    fn kimi_code_honors_env_literal_keys_video_caps_and_detach_cleanup() {
        let home = TempHome::new("kimi");
        let custom_kimi = home.path().join("custom-kimi");
        fs::create_dir_all(&custom_kimi).unwrap();
        let kimi_path = custom_kimi.join("config.toml");

        // Whitespace KIMI_CODE_HOME falls back to ~/.kimi-code
        let env_whitespace = AgentPathsEnv::from_lookup(|k| match k {
            "HOME" => Some(home.path().to_string_lossy().to_string()),
            "KIMI_CODE_HOME" => Some("   ".to_string()),
            _ => None,
        });
        let (fallback_file, _) = env_whitespace.paths_for(AgentTarget::KimiCode).unwrap();
        assert_eq!(fallback_file, home.path().join(".kimi-code/config.toml"));

        let env_custom = AgentPathsEnv::with_home(home.path(), Some(custom_kimi.clone()));
        fs::write(
            &kimi_path,
            "\
# Preserve Kimi comment
default_model = \"genie/muse.1.5/v1\"

[providers.moonshot]
type = \"openai\"
base_url = \"https://api.moonshot.ai/v1\"
api_key = \"sk-moonshot\"

[models.\"moonshot/k2\"]
provider = \"moonshot\"
model = \"k2\"
",
        )
        .unwrap();

        let video_input = AttachSyncInput {
            served_model_name: "muse.1.5/v1".to_string(),
            kind: ModelKind::Generation,
            context: Some(131_072),
            metadata: ModelAgentMetadata {
                supports_vision: true,
                supports_video: true,
                kind_verified: true,
                default_temperature: None,
                default_top_p: None,
            },
            endpoint: "http://::1:9000".to_string(),
        };
        let report = sync_attach(&selection(&["kimi-code"]), &env_custom, &video_input);
        assert!(report.error_summary().is_none());

        let raw = fs::read_to_string(&kimi_path).unwrap();
        assert!(raw.contains("# Preserve Kimi comment"));
        let doc: DocumentMut = raw.parse().unwrap();
        assert_eq!(
            doc["providers"]["genie"]["base_url"].as_str(),
            Some("http://[::1]:9000/v1")
        );
        assert_eq!(doc["providers"]["genie"]["api_key"].as_str(), Some("local"));
        assert_eq!(doc["providers"]["genie"]["type"].as_str(), Some("openai"));

        // Verify literal key insertion (NOT dotted nested table!)
        let models = doc["models"].as_table().unwrap();
        assert!(models.contains_key("genie/muse.1.5/v1"));
        assert!(!models.contains_key("genie"));
        let entry = models["genie/muse.1.5/v1"].as_table().unwrap();
        assert_eq!(entry["provider"].as_str(), Some("genie"));
        assert_eq!(entry["model"].as_str(), Some("muse.1.5/v1"));
        assert_eq!(entry["display_name"].as_str(), Some("[Genie] muse.1.5/v1"));
        assert_eq!(entry["max_context_size"].as_integer(), Some(131_072));
        assert_eq!(entry["max_output_size"].as_integer(), Some(128_000));
        assert_eq!(entry["default_effort"].as_str(), Some("max"));
        let caps: Vec<&str> = entry["capabilities"]
            .as_array()
            .unwrap()
            .iter()
            .filter_map(|v| v.as_str())
            .collect();
        assert_eq!(
            caps,
            vec![
                "thinking",
                "always_thinking",
                "image_in",
                "video_in",
                "tool_use",
                "dynamically_loaded_tools",
            ]
        );
        assert_eq!(entry["support_efforts"].as_array().unwrap().len(), 0);

        // Detach removes model, clears matching default_model, removes empty [providers.genie],
        // and preserves moonshot provider & model.
        let report = sync_detach(
            &selection(&["kimi-code"]),
            &env_custom,
            &DetachSyncInput {
                scope: DetachScope::Models(vec!["muse.1.5/v1".to_string()]),
                endpoint: "http://::1:9000".to_string(),
                remaining_generation_model_count: 0,
            },
        );
        assert!(report.error_summary().is_none());
        let after: DocumentMut = fs::read_to_string(&kimi_path).unwrap().parse().unwrap();
        assert!(after.get("default_model").is_none());
        assert!(after["providers"].get("genie").is_none());
        assert_eq!(
            after["providers"]["moonshot"]["api_key"].as_str(),
            Some("sk-moonshot")
        );
        assert!(after["models"]
            .as_table()
            .unwrap()
            .contains_key("moonshot/k2"));
    }

    #[test]
    fn qwen_preserves_secrets_non_genie_same_id_and_exact_decimal_sampling() {
        let home = TempHome::new("qwen");
        let qwen_path = home.path().join(".qwen/settings.json");
        fs::create_dir_all(qwen_path.parent().unwrap()).unwrap();
        fs::write(
            &qwen_path,
            serde_json::to_string_pretty(&serde_json::json!({
                "security": { "auth": { "selectedType": "openai" } },
                "env": {
                    "DASHSCOPE_API_KEY": "sk-dashscope-keep"
                },
                "modelProviders": {
                    "openai": [
                        {
                            "id": "qwen4",
                            "name": "Cloud Qwen4",
                            "baseUrl": "https://dashscope.aliyuncs.com/compatible-mode/v1",
                            "envKey": "DASHSCOPE_API_KEY"
                        },
                        "non-object-element-to-preserve"
                    ]
                }
            }))
            .unwrap(),
        )
        .unwrap();

        // 1. Text-only attach with fallback sampling params (1 and exact 0.9) omits modalities
        let text_input = AttachSyncInput {
            served_model_name: "qwen4".to_string(),
            kind: ModelKind::Generation,
            context: Some(65_536),
            metadata: ModelAgentMetadata {
                supports_vision: false,
                supports_video: false,
                kind_verified: true,
                default_temperature: None,
                default_top_p: None,
            },
            endpoint: "http://127.0.0.1:8000".to_string(),
        };
        let report = sync_attach(&selection(&["qwen"]), &home.env(), &text_input);
        assert!(report.error_summary().is_none());

        let raw = fs::read_to_string(&qwen_path).unwrap();
        assert!(
            raw.contains("\"top_p\": 0.9"),
            "expected exact decimal 0.9 without float drift in:\n{raw}"
        );
        assert!(!raw.contains("0.899999"));
        let doc: JsonValue = serde_json::from_str(&raw).unwrap();
        assert_eq!(doc["env"]["DASHSCOPE_API_KEY"], "sk-dashscope-keep");
        assert_eq!(doc["env"]["GENIE_API_KEY"], "local");
        let openai = doc["modelProviders"]["openai"].as_array().unwrap();
        assert_eq!(openai.len(), 3);
        assert_eq!(openai[0]["envKey"], "DASHSCOPE_API_KEY");
        assert_eq!(openai[1], "non-object-element-to-preserve");
        let genie_entry = &openai[2];
        assert_eq!(genie_entry["id"], "qwen4");
        assert_eq!(genie_entry["name"], "[Genie] qwen4");
        assert_eq!(genie_entry["envKey"], "GENIE_API_KEY");
        assert!(genie_entry["generationConfig"].get("modalities").is_none());
        assert_eq!(genie_entry["generationConfig"]["contextWindowSize"], 65_536);
        assert_eq!(
            genie_entry["generationConfig"]["samplingParams"]["temperature"],
            1
        );

        // 2. Update with vision + custom exact sampling params updates ONLY Genie entry
        let vlm_input = AttachSyncInput {
            metadata: ModelAgentMetadata {
                supports_vision: true,
                supports_video: false,
                kind_verified: true,
                default_temperature: Some(serde_json::from_str("0.6").unwrap()),
                default_top_p: Some(serde_json::from_str("0.95").unwrap()),
            },
            ..text_input
        };
        let report = sync_attach(&selection(&["qwen"]), &home.env(), &vlm_input);
        assert!(report.error_summary().is_none());
        let raw = fs::read_to_string(&qwen_path).unwrap();
        assert!(raw.contains("\"temperature\": 0.6"));
        assert!(raw.contains("\"top_p\": 0.95"));
        let doc: JsonValue = serde_json::from_str(&raw).unwrap();
        let openai = doc["modelProviders"]["openai"].as_array().unwrap();
        assert_eq!(openai.len(), 3);
        assert_eq!(openai[0]["envKey"], "DASHSCOPE_API_KEY");
        assert_eq!(
            openai[2]["generationConfig"]["modalities"],
            serde_json::json!({ "image": true })
        );

        // 3. Detach removes ONLY Genie entry and cleans GENIE_API_KEY while keeping DASHSCOPE_API_KEY
        let report = sync_detach(
            &selection(&["qwen"]),
            &home.env(),
            &DetachSyncInput {
                scope: DetachScope::Models(vec!["qwen4".to_string()]),
                endpoint: "http://127.0.0.1:8000".to_string(),
                remaining_generation_model_count: 0,
            },
        );
        assert!(report.error_summary().is_none());
        let doc: JsonValue =
            serde_json::from_str(&fs::read_to_string(&qwen_path).unwrap()).unwrap();
        let openai = doc["modelProviders"]["openai"].as_array().unwrap();
        assert_eq!(openai.len(), 2);
        assert_eq!(openai[0]["envKey"], "DASHSCOPE_API_KEY");
        assert_eq!(openai[1], "non-object-element-to-preserve");
        assert!(doc["env"].get("GENIE_API_KEY").is_none());
        assert_eq!(doc["env"]["DASHSCOPE_API_KEY"], "sk-dashscope-keep");
    }

    #[test]
    fn agent_all_discovery_and_model_kind_routing_matrix() {
        let home = TempHome::new("matrix");
        // Only pi and codex dirs exist on disk
        fs::create_dir_all(home.path().join(".pi/agent")).unwrap();
        fs::create_dir_all(home.path().join(".codex")).unwrap();

        // 1. `--agent all` with Decision syncs pi, skips codex with notice, never creates others
        let decision = AttachSyncInput {
            served_model_name: "clef-2".to_string(),
            kind: ModelKind::Decision,
            context: Some(65_536),
            metadata: ModelAgentMetadata {
                supports_vision: true,
                supports_video: false,
                kind_verified: true,
                default_temperature: None,
                default_top_p: None,
            },
            endpoint: "http://127.0.0.1:8000".to_string(),
        };
        let report = sync_attach(&selection(&["all"]), &home.env(), &decision);
        assert!(report.error_summary().is_none());
        assert_eq!(report.outcomes.len(), 2);
        assert_eq!(report.outcomes[0].agent, AgentTarget::Pi);
        assert_eq!(report.outcomes[0].status, AgentSyncStatus::Updated);
        assert_eq!(report.outcomes[1].agent, AgentTarget::Codex);
        assert!(matches!(
            report.outcomes[1].status,
            AgentSyncStatus::Skipped(_)
        ));
        assert!(home.path().join(".pi/agent/models.json").is_file());
        assert!(!home.path().join(".codex/config.toml").exists());
        assert!(!home.path().join(".claude").exists());
        assert!(!home.path().join(".kimi-code").exists());
        assert!(!home.path().join(".qwen").exists());

        // 2. Explicit non-pi for Decision fails and leaves codex untouched
        assert!(
            validate_selection_for_model_kind(&selection(&["codex"]), ModelKind::Decision).is_err()
        );
        assert!(
            validate_selection_for_model_kind(&selection(&["pi,codex"]), ModelKind::Decision)
                .is_err()
        );
        assert!(
            validate_selection_for_model_kind(&selection(&["pi"]), ModelKind::Decision).is_ok()
        );
        assert!(
            validate_selection_for_model_kind(&selection(&["all"]), ModelKind::Decision).is_ok()
        );

        let report = sync_attach(&selection(&["codex"]), &home.env(), &decision);
        assert!(report.error_summary().is_some());
        assert!(!home.path().join(".codex/config.toml").exists());

        // 3. Transcription fails across all targets without touching any file
        let asr = AttachSyncInput {
            served_model_name: "cohere-asr".to_string(),
            kind: ModelKind::Transcription,
            context: None,
            metadata: ModelAgentMetadata::default(),
            endpoint: "http://127.0.0.1:8000".to_string(),
        };
        assert!(
            validate_selection_for_model_kind(&selection(&["pi"]), ModelKind::Transcription)
                .is_err()
        );
        assert!(
            validate_selection_for_model_kind(&selection(&["all"]), ModelKind::Transcription)
                .is_err()
        );
        let report = sync_attach(&selection(&["pi,all"]), &home.env(), &asr);
        assert!(report.error_summary().is_some());
        let pi_text = fs::read_to_string(home.path().join(".pi/agent/models.json")).unwrap();
        assert!(!pi_text.contains("cohere-asr"));

        // 4. Explicit detach on missing file is a clean Skipped no-op
        let report = sync_detach(
            &selection(&["qwen"]),
            &home.env(),
            &DetachSyncInput {
                scope: DetachScope::Models(vec!["qwen4".to_string()]),
                endpoint: "http://127.0.0.1:8000".to_string(),
                remaining_generation_model_count: 0,
            },
        );
        assert!(report.error_summary().is_none());
        assert!(matches!(
            report.outcomes[0].status,
            AgentSyncStatus::Skipped(_)
        ));
        assert!(!home.path().join(".qwen").exists());
    }

    #[test]
    fn fail_closed_on_malformed_json_toml_redacts_secrets_and_isolates_multi_agent_errors() {
        let home = TempHome::new("security");
        let sentinel = "sk-TOP-SECRET-SENTINEL-DO-NOT-LEAK-8842";

        // Malformed TOML with adjacent secret in codex
        let codex_path = home.path().join(".codex/config.toml");
        fs::create_dir_all(codex_path.parent().unwrap()).unwrap();
        let bad_toml = format!("api_key = \"{sentinel}\"\nbroken = [1, 2\n");
        fs::write(&codex_path, &bad_toml).unwrap();

        // 0-byte JSON in claude-code
        let claude_path = home.path().join(".claude/settings.json");
        fs::create_dir_all(claude_path.parent().unwrap()).unwrap();
        fs::write(&claude_path, "   \n").unwrap();

        // Type conflict in qwen (.modelProviders.openai is an object, not array)
        let qwen_path = home.path().join(".qwen/settings.json");
        fs::create_dir_all(qwen_path.parent().unwrap()).unwrap();
        let bad_qwen = r#"{"modelProviders": {"openai": {"not": "an-array"}}}"#;
        fs::write(&qwen_path, bad_qwen).unwrap();

        // Multi-agent sync: pi succeeds even though codex, claude-code, and qwen fail!
        let report = sync_attach(
            &selection(&["codex", "claude-code", "qwen", "pi"]),
            &home.env(),
            &gen_input("qwen4", "http://127.0.0.1:8000"),
        );

        let summary = report.error_summary().expect("expected partial failure");
        assert!(
            !summary.contains(sentinel),
            "TOML parse error leaked secret sentinel: {summary}"
        );
        assert!(summary.contains("codex"));
        assert!(summary.contains("claude-code"));
        assert!(summary.contains("qwen"));
        assert!(!summary.contains("pi"));

        // Verify malformed files were untouched and pi succeeded
        assert_eq!(fs::read_to_string(&codex_path).unwrap(), bad_toml);
        assert_eq!(fs::read_to_string(&claude_path).unwrap(), "   \n");
        assert_eq!(fs::read_to_string(&qwen_path).unwrap(), bad_qwen);
        assert!(home.path().join(".pi/agent/models.json").is_file());
    }

    #[test]
    fn preserves_symlinks_permissions_and_rejects_dangling_or_directory_targets() {
        let home = TempHome::new("fs_safety");

        // 1. New file created with mode 0600
        let report = sync_attach(
            &selection(&["qwen"]),
            &home.env(),
            &gen_input("qwen4", "http://127.0.0.1:8000"),
        );
        assert!(report.error_summary().is_none());
        let qwen_path = home.path().join(".qwen/settings.json");
        let qwen_mode = fs::metadata(&qwen_path).unwrap().permissions().mode() & 0o777;
        assert_eq!(qwen_mode, 0o600);

        // 2. Existing symlink target keeps symlink intact and preserves 0640 mode
        let dotfiles_dir = home.path().join("dotfiles");
        fs::create_dir_all(&dotfiles_dir).unwrap();
        let real_codex = dotfiles_dir.join("codex.toml");
        fs::write(&real_codex, "# symlinked codex\n").unwrap();
        fs::set_permissions(&real_codex, fs::Permissions::from_mode(0o640)).unwrap();

        let codex_link = home.path().join(".codex/config.toml");
        fs::create_dir_all(codex_link.parent().unwrap()).unwrap();
        symlink(&real_codex, &codex_link).unwrap();

        let report = sync_attach(
            &selection(&["codex"]),
            &home.env(),
            &gen_input("qwen4", "http://127.0.0.1:8000"),
        );
        assert!(report.error_summary().is_none());
        assert!(
            fs::symlink_metadata(&codex_link)
                .unwrap()
                .file_type()
                .is_symlink(),
            "codex config must remain a symlink"
        );
        let preserved_mode = fs::metadata(&real_codex).unwrap().permissions().mode() & 0o777;
        assert_eq!(preserved_mode, 0o640);
        let updated = fs::read_to_string(&real_codex).unwrap();
        assert!(updated.contains("# symlinked codex"));
        assert!(updated.contains("model_provider = \"genie\""));

        // 3. Dangling symlink fails closed without replacing the symlink
        let dangling_link = home.path().join(".claude/settings.json");
        fs::create_dir_all(dangling_link.parent().unwrap()).unwrap();
        symlink(home.path().join("nonexistent-target.json"), &dangling_link).unwrap();

        let report = sync_attach(
            &selection(&["claude-code"]),
            &home.env(),
            &gen_input("qwen4", "http://127.0.0.1:8000"),
        );
        assert!(report.error_summary().is_some());
        assert!(fs::symlink_metadata(&dangling_link)
            .unwrap()
            .file_type()
            .is_symlink());
        assert!(!dangling_link.exists());

        // 4. Directory at config path fails closed
        let pi_as_dir = home.path().join(".pi/agent/models.json");
        fs::create_dir_all(&pi_as_dir).unwrap();
        let report = sync_attach(
            &selection(&["pi"]),
            &home.env(),
            &gen_input("qwen4", "http://127.0.0.1:8000"),
        );
        assert!(report.error_summary().is_some());
        assert!(pi_as_dir.is_dir());
    }

    #[test]
    fn multi_model_detach_retains_provider_until_last_genie_model_and_handles_text_only_kimi() {
        let home = TempHome::new("multi_model");

        let text_only = AttachSyncInput {
            served_model_name: "clover".to_string(),
            kind: ModelKind::Generation,
            context: Some(65_536),
            metadata: ModelAgentMetadata {
                supports_vision: false,
                supports_video: false,
                kind_verified: true,
                default_temperature: None,
                default_top_p: None,
            },
            endpoint: "http://127.0.0.1:8000".to_string(),
        };
        let vlm = gen_input("qwen4", "http://127.0.0.1:8000");

        let sel = selection(&["pi", "kimi-code", "qwen"]);
        assert!(sync_attach(&sel, &home.env(), &text_only)
            .error_summary()
            .is_none());
        assert!(sync_attach(&sel, &home.env(), &vlm)
            .error_summary()
            .is_none());

        // Verify text-only Kimi Code entry omits image_in and video_in
        let kimi_path = home.path().join(".kimi-code/config.toml");
        let kimi_doc: DocumentMut = fs::read_to_string(&kimi_path).unwrap().parse().unwrap();
        let clover_caps: Vec<&str> = kimi_doc["models"]["genie/clover"]["capabilities"]
            .as_array()
            .unwrap()
            .iter()
            .filter_map(|v| v.as_str())
            .collect();
        assert_eq!(
            clover_caps,
            vec![
                "thinking",
                "always_thinking",
                "tool_use",
                "dynamically_loaded_tools",
            ]
        );

        // Detach only "clover": provider / GENIE_API_KEY must stay because "qwen4" remains!
        let detach_one = DetachSyncInput {
            scope: DetachScope::Models(vec!["clover".to_string()]),
            endpoint: "http://127.0.0.1:8000".to_string(),
            remaining_generation_model_count: 1,
        };
        assert!(sync_detach(&sel, &home.env(), &detach_one)
            .error_summary()
            .is_none());

        let pi_doc: JsonValue = serde_json::from_str(
            &fs::read_to_string(home.path().join(".pi/agent/models.json")).unwrap(),
        )
        .unwrap();
        assert_eq!(
            pi_doc["providers"]["genie"]["models"]
                .as_array()
                .unwrap()
                .len(),
            1
        );
        assert_eq!(pi_doc["providers"]["genie"]["models"][0]["id"], "qwen4");

        let kimi_doc: DocumentMut = fs::read_to_string(&kimi_path).unwrap().parse().unwrap();
        assert!(kimi_doc["providers"].get("genie").is_some());
        assert!(!kimi_doc["models"]
            .as_table()
            .unwrap()
            .contains_key("genie/clover"));
        assert!(kimi_doc["models"]
            .as_table()
            .unwrap()
            .contains_key("genie/qwen4"));

        let qwen_doc: JsonValue = serde_json::from_str(
            &fs::read_to_string(home.path().join(".qwen/settings.json")).unwrap(),
        )
        .unwrap();
        assert_eq!(qwen_doc["env"]["GENIE_API_KEY"], "local");
        assert_eq!(
            qwen_doc["modelProviders"]["openai"]
                .as_array()
                .unwrap()
                .len(),
            1
        );

        // Detach `--all` cleans all remaining Genie entries across all three agents
        let detach_all = DetachSyncInput {
            scope: DetachScope::All,
            endpoint: "http://127.0.0.1:8000".to_string(),
            remaining_generation_model_count: 0,
        };
        assert!(sync_detach(&sel, &home.env(), &detach_all)
            .error_summary()
            .is_none());

        let pi_doc: JsonValue = serde_json::from_str(
            &fs::read_to_string(home.path().join(".pi/agent/models.json")).unwrap(),
        )
        .unwrap();
        assert!(pi_doc["providers"].get("genie").is_none());

        let kimi_doc: DocumentMut = fs::read_to_string(&kimi_path).unwrap().parse().unwrap();
        assert!(kimi_doc.get("providers").is_none());
        assert!(kimi_doc.get("models").is_none());

        let qwen_doc: JsonValue = serde_json::from_str(
            &fs::read_to_string(home.path().join(".qwen/settings.json")).unwrap(),
        )
        .unwrap();
        assert!(qwen_doc["env"].get("GENIE_API_KEY").is_none());
        assert!(qwen_doc["modelProviders"]["openai"]
            .as_array()
            .unwrap()
            .is_empty());
    }

    #[test]
    fn write_file_atomic_aborts_fail_closed_on_concurrent_modification_or_symlink_repoint() {
        let home = TempHome::new("toctou");

        // 1. Concurrent modification of an existing regular file
        let regular_path = home.path().join(".codex/config.toml");
        fs::create_dir_all(regular_path.parent().unwrap()).unwrap();
        fs::write(&regular_path, "model = \"old\"\n").unwrap();
        let resolved = resolve_config_target(&regular_path).unwrap();

        // Another writer modifies the file between resolve and atomic rename
        let concurrent_content = "model = \"concurrent-edit-from-agent\"\n";
        fs::write(&regular_path, concurrent_content).unwrap();

        let err = write_file_atomic(&resolved, b"model = \"stale-genie-write\"\n")
            .expect_err("concurrent file edit must abort fail-closed");
        assert!(err.contains("changed concurrently"), "err={err}");
        assert_eq!(
            fs::read_to_string(&regular_path).unwrap(),
            concurrent_content
        );
        let leftover_tmps: Vec<_> = fs::read_dir(regular_path.parent().unwrap())
            .unwrap()
            .flatten()
            .filter(|e| e.file_name().to_string_lossy().contains(".genie-tmp-"))
            .collect();
        assert!(
            leftover_tmps.is_empty(),
            "temp file must be cleaned up on abort"
        );

        // 1b. Same-length concurrent modification (even if timestamps matched)
        fs::write(&regular_path, "model = \"aaaa\"\n").unwrap();
        let mut resolved_same_len = resolve_config_target(&regular_path).unwrap();
        let same_len_edit = "model = \"bbbb\"\n";
        fs::write(&regular_path, same_len_edit).unwrap();
        // Force identical metadata snapshot to prove content comparison catches
        // same-length edits even on coarse-timestamp filesystems.
        resolved_same_len.snapshot = Some(FileSnapshot::from_metadata(
            &fs::metadata(&regular_path).unwrap(),
        ));
        let err = write_file_atomic(&resolved_same_len, b"model = \"cccc\"\n")
            .expect_err("same-length concurrent edit with identical stat must abort fail-closed");
        assert!(err.contains("changed concurrently"), "err={err}");
        assert_eq!(fs::read_to_string(&regular_path).unwrap(), same_len_edit);

        // 2. Concurrent creation when target did not exist at resolve time
        let new_path = home.path().join(".claude/settings.json");
        let resolved_absent = resolve_config_target(&new_path).unwrap();
        fs::create_dir_all(new_path.parent().unwrap()).unwrap();
        let created_content = r#"{"env":{"SECRET":"created-concurrently"}}"#;
        fs::write(&new_path, created_content).unwrap();
        let err = write_file_atomic(&resolved_absent, b"{}")
            .expect_err("concurrent file creation must abort fail-closed");
        assert!(err.contains("changed concurrently"), "err={err}");
        assert_eq!(fs::read_to_string(&new_path).unwrap(), created_content);

        // 3. Symlink repointed between resolve and atomic rename
        let target_a = home.path().join("target-a.json");
        let target_b = home.path().join("target-b.json");
        fs::write(&target_a, "{\"from\":\"a\"}\n").unwrap();
        fs::write(&target_b, "{\"from\":\"b\"}\n").unwrap();
        let link_path = home.path().join(".pi/agent/models.json");
        fs::create_dir_all(link_path.parent().unwrap()).unwrap();
        std::os::unix::fs::symlink(&target_a, &link_path).unwrap();

        let resolved_link = resolve_config_target(&link_path).unwrap();
        fs::remove_file(&link_path).unwrap();
        std::os::unix::fs::symlink(&target_b, &link_path).unwrap();

        let err = write_file_atomic(&resolved_link, b"{\"overwritten\":true}\n")
            .expect_err("repointed symlink must abort fail-closed");
        assert!(err.contains("changed concurrently"), "err={err}");
        assert_eq!(fs::read_to_string(&target_a).unwrap(), "{\"from\":\"a\"}\n");
        assert_eq!(fs::read_to_string(&target_b).unwrap(), "{\"from\":\"b\"}\n");
    }
}
