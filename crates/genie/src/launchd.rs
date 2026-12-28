//! macOS `launchd` LaunchAgent lifecycle management (`genie start`, `genie stop`, `genie ps`).
//!
//! Manages a single per-user LaunchAgent (`ai.gpustack.genie`) under
//! `~/Library/LaunchAgents/ai.gpustack.genie.plist` so `genie serve` runs in
//! the background with `RunAtLoad = true` (auto-start on macOS login) and
//! `ProcessType = Interactive` (avoiding E-core background QoS throttling on
//! Apple Silicon).

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::thread;
use std::time::{Duration, Instant};

/// Default macOS `launchd` service label owned by `genie start` / `stop` / `ps`.
pub const DEFAULT_LAUNCHD_LABEL: &str = "ai.gpustack.genie";

/// Subdirectory under `$HOME` where macOS user LaunchAgent plists live.
const LAUNCH_AGENTS_SUBDIR: &str = "Library/LaunchAgents";

/// Subdirectory under `$HOME` where macOS user application logs live.
const LOGS_SUBDIR: &str = "Library/Logs/genie";

/// Maximum time to wait for `launchctl bootout` to finish tearing down the agent.
const BOOTOUT_WAIT_TIMEOUT: Duration = Duration::from_secs(5);

/// Polling interval while waiting for `launchctl bootout` teardown.
const BOOTOUT_POLL_INTERVAL: Duration = Duration::from_millis(100);

/// Maximum time to wait after `launchctl bootstrap` for launchd to assign a PID.
const START_PROBE_TIMEOUT: Duration = Duration::from_secs(1);

/// Polling interval while probing post-bootstrap PID assignment.
const START_PROBE_INTERVAL: Duration = Duration::from_millis(100);

/// Path-valued CLI flags accepted by `genie serve` that must be absolutized
/// before writing into a LaunchAgent plist (since `launchd` runs in `$HOME`).
const PATH_CLI_FLAGS: &[&str] = &[
    "--model",
    "--gguf-shard",
    "--ple",
    "--mmproj",
    "--speculative",
    "--draft-model",
    "--prefix-cache-cold-dir",
    "--control-socket",
    "--registry",
];

/// Path-valued `GENIE_*` environment variables that must be absolutized before
/// capturing into a LaunchAgent plist.
const PATH_ENV_VARS: &[&str] = &[
    "GENIE_MODEL",
    "GENIE_PLE",
    "GENIE_MMPROJ",
    "GENIE_SPECULATIVE",
    "GENIE_PREFIX_CACHE_COLD_DIR",
    "GENIE_CACHE_DIR",
    "GENIE_CONTROL_SOCKET",
    "GENIE_REGISTRY",
];

/// Delimited path-list environment variable (`:` or `,`) whose entries must each
/// be absolutized before capturing into a LaunchAgent plist.
const PATH_LIST_ENV_VAR: &str = "GENIE_GGUF_SHARDS";

/// Exact non-prefix environment variables forwarded from the caller into the
/// LaunchAgent environment when present.
const FORWARDED_EXACT_ENV_VARS: &[&str] = &[
    "HOME",
    "PATH",
    "HUGGING_FACE_HUB_TOKEN",
    "HTTP_PROXY",
    "HTTPS_PROXY",
    "ALL_PROXY",
    "NO_PROXY",
    "http_proxy",
    "https_proxy",
    "all_proxy",
    "no_proxy",
];

/// Environment variable prefixes forwarded from the caller into the LaunchAgent.
const FORWARDED_ENV_PREFIXES: &[&str] = &["GENIE_", "HF_"];

/// Filesystem layout for the managed LaunchAgent.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LaunchdPaths {
    pub home_dir: PathBuf,
    pub launch_agents_dir: PathBuf,
    pub plist_path: PathBuf,
    pub logs_dir: PathBuf,
    pub stdout_log_path: PathBuf,
    pub stderr_log_path: PathBuf,
}

impl LaunchdPaths {
    /// Resolve all LaunchAgent paths rooted under `home_dir` for `label`.
    pub fn from_home(home_dir: PathBuf, label: &str) -> Self {
        let launch_agents_dir = home_dir.join(LAUNCH_AGENTS_SUBDIR);
        let plist_path = launch_agents_dir.join(format!("{label}.plist"));
        let logs_dir = home_dir.join(LOGS_SUBDIR);
        let stdout_log_path = logs_dir.join("genie.out.log");
        let stderr_log_path = logs_dir.join("genie.err.log");
        Self {
            home_dir,
            launch_agents_dir,
            plist_path,
            logs_dir,
            stdout_log_path,
            stderr_log_path,
        }
    }

    /// Resolve LaunchAgent paths from `$HOME`.
    pub fn current_user(label: &str) -> Result<Self, String> {
        let home = std::env::var_os("HOME")
            .filter(|v| !v.is_empty())
            .map(PathBuf::from)
            .ok_or_else(|| "HOME environment variable is not set".to_string())?;
        Ok(Self::from_home(home, label))
    }
}

/// Captured command output from a `launchctl` invocation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CommandOutput {
    pub status_code: Option<i32>,
    pub stdout: String,
    pub stderr: String,
}

impl CommandOutput {
    pub fn is_success(&self) -> bool {
        self.status_code == Some(0)
    }
}

/// Subprocess abstraction for `launchctl` and UID resolution (mockable in tests).
pub trait LaunchctlRunner {
    fn current_uid(&self) -> Result<u32, String>;
    fn run_launchctl(&self, args: &[&str]) -> Result<CommandOutput, String>;
}

/// Real macOS `launchctl` runner backed by `/bin/launchctl` and `/usr/bin/id`.
pub struct SystemLaunchctl;

impl LaunchctlRunner for SystemLaunchctl {
    fn current_uid(&self) -> Result<u32, String> {
        let output = Command::new("/usr/bin/id")
            .arg("-u")
            .output()
            .map_err(|err| format!("failed to run /usr/bin/id -u: {err}"))?;
        if !output.status.success() {
            return Err(format!(
                "/usr/bin/id -u failed: {}",
                String::from_utf8_lossy(&output.stderr).trim()
            ));
        }
        let raw = String::from_utf8_lossy(&output.stdout);
        raw.trim()
            .parse::<u32>()
            .map_err(|err| format!("invalid uid '{}': {err}", raw.trim()))
    }

    fn run_launchctl(&self, args: &[&str]) -> Result<CommandOutput, String> {
        let output = Command::new("/bin/launchctl")
            .args(args)
            .output()
            .map_err(|err| format!("failed to execute /bin/launchctl: {err}"))?;
        Ok(CommandOutput {
            status_code: output.status.code(),
            stdout: String::from_utf8_lossy(&output.stdout).into_owned(),
            stderr: String::from_utf8_lossy(&output.stderr).into_owned(),
        })
    }
}

/// Parsed live state from `launchctl print gui/<uid>/<label>`.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct LaunchdLiveStatus {
    pub state: Option<String>,
    pub pid: Option<u32>,
    pub last_exit_code: Option<i32>,
    pub plist_path: Option<PathBuf>,
}

/// Parsed configuration extracted from a LaunchAgent `.plist` file.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct PlistSummary {
    pub label: Option<String>,
    pub program_arguments: Vec<String>,
    pub environment: BTreeMap<String, String>,
    pub run_at_load: bool,
    pub stdout_log_path: Option<PathBuf>,
    pub stderr_log_path: Option<PathBuf>,
}

/// Combined view of one `genie` LaunchAgent row shown by `genie ps`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ServiceStatus {
    pub label: String,
    pub state: String,
    pub pid: Option<u32>,
    pub endpoint: String,
    pub autostart: bool,
    pub model: String,
    pub plist_path: Option<PathBuf>,
    pub stderr_log_path: Option<PathBuf>,
}

/// Outcome returned by `start_service`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StartOutcome {
    pub label: String,
    pub pid: Option<u32>,
    pub state: String,
    pub endpoint: String,
    pub model: String,
    pub plist_path: PathBuf,
    pub stdout_log_path: PathBuf,
    pub stderr_log_path: PathBuf,
}

/// Outcome returned by `stop_service`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StopOutcome {
    pub label: String,
    pub was_active: bool,
    pub removed_plist: bool,
}

/// Ensure we are running on macOS before touching `launchctl`.
fn require_macos() -> Result<(), String> {
    if !cfg!(target_os = "macos") {
        return Err("launchd service management is only supported on macOS".to_string());
    }
    Ok(())
}

/// Domain target string (`gui/<uid>`) for the current user's LaunchAgent session.
fn gui_domain(uid: u32) -> String {
    format!("gui/{uid}")
}

/// Service target string (`gui/<uid>/<label>`).
fn service_target(uid: u32, label: &str) -> String {
    format!("gui/{uid}/{label}")
}

/// Absolutize `raw` against `cwd` if relative; canonicalize when the path exists.
///
/// For symlinked files (such as Hugging Face Hub `snapshots/<sha>/.../*.gguf`
/// pointers into `blobs/<hash>`), canonicalize only the parent directory so the
/// symlink filename, `.gguf` extension, and sibling split-shard directory stay
/// intact.
pub fn absolutize_path(raw: &str, cwd: &Path) -> String {
    let path = PathBuf::from(raw);
    let abs = if path.is_absolute() {
        path
    } else {
        cwd.join(path)
    };
    if abs
        .symlink_metadata()
        .is_ok_and(|meta| meta.file_type().is_symlink())
        && abs.is_file()
    {
        if let (Some(parent), Some(name)) = (abs.parent(), abs.file_name()) {
            let canon_parent =
                std::fs::canonicalize(parent).unwrap_or_else(|_| parent.to_path_buf());
            return canon_parent.join(name).to_string_lossy().into_owned();
        }
    }
    std::fs::canonicalize(&abs)
        .unwrap_or(abs)
        .to_string_lossy()
        .into_owned()
}

/// Normalize `genie serve` CLI arguments for a LaunchAgent by absolutizing
/// path-valued flags (`--model`, `--gguf-shard`, `--ple`, `--mmproj`,
/// `--speculative`, `--draft-model`, `--prefix-cache-cold-dir`,
/// `--control-socket`, `--registry`).
pub fn normalize_serve_args(args: &[String], cwd: &Path) -> Vec<String> {
    let mut out = Vec::with_capacity(args.len());
    let mut i = 0usize;
    while i < args.len() {
        let arg = &args[i];
        if PATH_CLI_FLAGS.contains(&arg.as_str()) {
            out.push(arg.clone());
            if let Some(val) = args.get(i + 1) {
                out.push(absolutize_path(val, cwd));
                i += 2;
                continue;
            }
        }
        out.push(arg.clone());
        i += 1;
    }
    out
}

/// Collect relevant environment variables from `vars` to preserve inside the
/// LaunchAgent plist, absolutizing relative path values in `PATH_ENV_VARS`.
pub fn collect_launchd_env<I>(vars: I, cwd: &Path, home_dir: &Path) -> BTreeMap<String, String>
where
    I: IntoIterator<Item = (String, String)>,
{
    let mut env = BTreeMap::new();
    for (key, value) in vars {
        let keep = FORWARDED_EXACT_ENV_VARS.contains(&key.as_str())
            || FORWARDED_ENV_PREFIXES
                .iter()
                .any(|prefix| key.starts_with(prefix));
        if !keep || value.trim().is_empty() {
            continue;
        }
        let normalized = if key == PATH_LIST_ENV_VAR {
            value
                .split([':', ','])
                .map(str::trim)
                .filter(|entry| !entry.is_empty())
                .map(|entry| absolutize_path(entry, cwd))
                .collect::<Vec<_>>()
                .join(":")
        } else if PATH_ENV_VARS.contains(&key.as_str()) {
            absolutize_path(&value, cwd)
        } else {
            value
        };
        env.insert(key, normalized);
    }
    env.entry("HOME".to_string())
        .or_insert_with(|| home_dir.to_string_lossy().into_owned());
    env
}

/// Escape text for inclusion in XML character data.
pub fn xml_escape(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    for ch in input.chars() {
        match ch {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '"' => out.push_str("&quot;"),
            '\'' => out.push_str("&apos;"),
            other => out.push(other),
        }
    }
    out
}

/// Unescape standard XML entities back into plain text.
fn xml_unescape(input: &str) -> String {
    input
        .replace("&apos;", "'")
        .replace("&quot;", "\"")
        .replace("&gt;", ">")
        .replace("&lt;", "<")
        .replace("&amp;", "&")
}

/// Render a valid macOS LaunchAgent `.plist` XML document for `genie serve`.
pub fn render_launchd_plist(
    label: &str,
    program_arguments: &[String],
    environment: &BTreeMap<String, String>,
    paths: &LaunchdPaths,
) -> String {
    let mut xml = String::new();
    xml.push_str("<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n");
    xml.push_str("<!DOCTYPE plist PUBLIC \"-//Apple//DTD PLIST 1.0//EN\" \"http://www.apple.com/DTDs/PropertyList-1.0.dtd\">\n");
    xml.push_str("<plist version=\"1.0\">\n");
    xml.push_str("<dict>\n");
    xml.push_str("    <key>Label</key>\n");
    xml.push_str(&format!("    <string>{}</string>\n", xml_escape(label)));
    xml.push_str("    <key>ProgramArguments</key>\n");
    xml.push_str("    <array>\n");
    for arg in program_arguments {
        xml.push_str(&format!("        <string>{}</string>\n", xml_escape(arg)));
    }
    xml.push_str("    </array>\n");
    xml.push_str("    <key>RunAtLoad</key>\n");
    xml.push_str("    <true/>\n");
    xml.push_str("    <key>KeepAlive</key>\n");
    xml.push_str("    <dict>\n");
    xml.push_str("        <key>Crashed</key>\n");
    xml.push_str("        <true/>\n");
    xml.push_str("    </dict>\n");
    xml.push_str("    <key>ThrottleInterval</key>\n");
    xml.push_str("    <integer>10</integer>\n");
    xml.push_str("    <key>ProcessType</key>\n");
    xml.push_str("    <string>Interactive</string>\n");
    xml.push_str("    <key>WorkingDirectory</key>\n");
    xml.push_str(&format!(
        "    <string>{}</string>\n",
        xml_escape(&paths.home_dir.to_string_lossy())
    ));
    xml.push_str("    <key>StandardOutPath</key>\n");
    xml.push_str(&format!(
        "    <string>{}</string>\n",
        xml_escape(&paths.stdout_log_path.to_string_lossy())
    ));
    xml.push_str("    <key>StandardErrorPath</key>\n");
    xml.push_str(&format!(
        "    <string>{}</string>\n",
        xml_escape(&paths.stderr_log_path.to_string_lossy())
    ));
    if !environment.is_empty() {
        xml.push_str("    <key>EnvironmentVariables</key>\n");
        xml.push_str("    <dict>\n");
        for (key, value) in environment {
            xml.push_str(&format!("        <key>{}</key>\n", xml_escape(key)));
            xml.push_str(&format!("        <string>{}</string>\n", xml_escape(value)));
        }
        xml.push_str("    </dict>\n");
    }
    xml.push_str("</dict>\n");
    xml.push_str("</plist>\n");
    xml
}

/// Extract text inside `<tag>...</tag>` on a single XML line.
fn extract_xml_tag<'a>(line: &'a str, tag: &str) -> Option<&'a str> {
    let open = format!("<{tag}>");
    let close = format!("</{tag}>");
    let start = line.find(&open)? + open.len();
    let rest = &line[start..];
    let end = rest.find(&close)?;
    Some(&rest[..end])
}

/// Parse a `genie`-generated LaunchAgent `.plist` XML document into [`PlistSummary`].
pub fn parse_plist_summary(xml: &str) -> PlistSummary {
    let mut summary = PlistSummary::default();
    let mut pending_top_key: Option<String> = None;
    let mut in_program_args = false;
    let mut in_env_dict = false;
    let mut pending_env_key: Option<String> = None;
    let mut nested_dict_depth = 0usize;

    for raw_line in xml.lines() {
        let line = raw_line.trim();
        if in_program_args {
            if line == "</array>" {
                in_program_args = false;
            } else if let Some(val) = extract_xml_tag(line, "string") {
                summary.program_arguments.push(xml_unescape(val));
            }
            continue;
        }
        if in_env_dict {
            if line == "</dict>" {
                in_env_dict = false;
                pending_env_key = None;
            } else if let Some(key) = extract_xml_tag(line, "key") {
                pending_env_key = Some(xml_unescape(key));
            } else if let Some(val) = extract_xml_tag(line, "string") {
                if let Some(key) = pending_env_key.take() {
                    summary.environment.insert(key, xml_unescape(val));
                }
            }
            continue;
        }
        if nested_dict_depth > 0 {
            if line == "<dict>" {
                nested_dict_depth += 1;
            } else if line == "</dict>" {
                nested_dict_depth -= 1;
            }
            continue;
        }

        if let Some(key) = extract_xml_tag(line, "key") {
            pending_top_key = Some(xml_unescape(key));
            continue;
        }

        if let Some(key) = pending_top_key.take() {
            match key.as_str() {
                "Label" => {
                    if let Some(val) = extract_xml_tag(line, "string") {
                        summary.label = Some(xml_unescape(val));
                    }
                }
                "ProgramArguments" => {
                    if line == "<array>" {
                        in_program_args = true;
                    }
                }
                "RunAtLoad" => {
                    summary.run_at_load = line == "<true/>";
                }
                "StandardOutPath" => {
                    if let Some(val) = extract_xml_tag(line, "string") {
                        summary.stdout_log_path = Some(PathBuf::from(xml_unescape(val)));
                    }
                }
                "StandardErrorPath" => {
                    if let Some(val) = extract_xml_tag(line, "string") {
                        summary.stderr_log_path = Some(PathBuf::from(xml_unescape(val)));
                    }
                }
                "EnvironmentVariables" => {
                    if line == "<dict>" {
                        in_env_dict = true;
                    }
                }
                _ => {
                    if line == "<dict>" {
                        nested_dict_depth = 1;
                    }
                }
            }
        }
    }

    summary
}

/// Parse `launchctl print gui/<uid>/<label>` output into [`LaunchdLiveStatus`].
pub fn parse_launchctl_print(stdout: &str) -> LaunchdLiveStatus {
    let mut status = LaunchdLiveStatus::default();
    for raw_line in stdout.lines() {
        let line = raw_line.trim();
        if let Some(rest) = line.strip_prefix("state = ") {
            status.state = Some(rest.trim().to_string());
        } else if let Some(rest) = line.strip_prefix("pid = ") {
            if let Ok(pid) = rest.trim().parse::<u32>() {
                status.pid = Some(pid);
            }
        } else if let Some(rest) = line.strip_prefix("last exit code = ") {
            if let Ok(code) = rest.trim().parse::<i32>() {
                status.last_exit_code = Some(code);
            }
        } else if let Some(rest) = line.strip_prefix("path = ") {
            let trimmed = rest.trim();
            if !trimmed.is_empty() {
                status.plist_path = Some(PathBuf::from(trimmed));
            }
        }
    }
    status
}

/// Parse `launchctl list` output and return labels matching `base_label` or
/// `<base_label>.*`.
pub fn parse_launchctl_list_labels(stdout: &str, base_label: &str) -> Vec<String> {
    let prefix = format!("{base_label}.");
    let mut labels = Vec::new();
    for line in stdout.lines() {
        let mut parts = line.split_whitespace();
        let Some(_pid) = parts.next() else { continue };
        let Some(_status) = parts.next() else {
            continue;
        };
        let Some(label) = parts.next() else { continue };
        if label == "Label" {
            continue;
        }
        if label == base_label || label.starts_with(&prefix) {
            labels.push(label.to_string());
        }
    }
    labels.sort();
    labels.dedup();
    labels
}

/// Derive display `(endpoint, model)` from a plist's `ProgramArguments` and
/// `EnvironmentVariables`.
pub fn extract_endpoint_and_model(summary: &PlistSummary) -> (String, String) {
    let mut host = summary
        .environment
        .get("GENIE_HOST")
        .cloned()
        .unwrap_or_else(|| "0.0.0.0".to_string());
    let mut port = summary
        .environment
        .get("GENIE_PORT")
        .cloned()
        .unwrap_or_else(|| "8000".to_string());
    let mut model = summary
        .environment
        .get("GENIE_MODEL")
        .or_else(|| summary.environment.get("GENIE_MODEL_HF"))
        .cloned()
        .unwrap_or_else(|| "-".to_string());

    let args = &summary.program_arguments;
    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "--host" => {
                if let Some(v) = args.get(i + 1) {
                    host = v.clone();
                    i += 2;
                    continue;
                }
            }
            "--port" => {
                if let Some(v) = args.get(i + 1) {
                    port = v.clone();
                    i += 2;
                    continue;
                }
            }
            "--model" | "--model-hf" => {
                if let Some(v) = args.get(i + 1) {
                    model = v.clone();
                    i += 2;
                    continue;
                }
            }
            _ => {}
        }
        i += 1;
    }

    (format!("http://{host}:{port}"), model)
}

/// Return true if a failed `launchctl print` or `bootout` output indicates the
/// service is simply not loaded in the target domain.
fn is_not_loaded_error(output: &CommandOutput) -> bool {
    if matches!(output.status_code, Some(3) | Some(113)) {
        return true;
    }
    let combined = format!("{} {}", output.stdout, output.stderr).to_ascii_lowercase();
    combined.contains("could not find service")
        || combined.contains("no such process")
        || combined.contains("could not find specified service")
}

/// Query whether `gui/<uid>/<label>` is currently loaded in `launchd`.
fn probe_service(
    runner: &dyn LaunchctlRunner,
    uid: u32,
    label: &str,
) -> Result<Option<LaunchdLiveStatus>, String> {
    let target = service_target(uid, label);
    let out = runner.run_launchctl(&["print", &target])?;
    if out.is_success() {
        Ok(Some(parse_launchctl_print(&out.stdout)))
    } else if is_not_loaded_error(&out) {
        Ok(None)
    } else {
        Err(format!(
            "launchctl print {target} failed (exit {:?}): {}",
            out.status_code,
            out.stderr.trim()
        ))
    }
}

/// Write `content` atomically to `dest` via a sibling temporary file + rename.
fn write_file_atomic(dest: &Path, content: &str) -> Result<(), String> {
    let file_name = dest
        .file_name()
        .ok_or_else(|| format!("invalid target path '{}'", dest.display()))?
        .to_string_lossy();
    let tmp_path = dest.with_file_name(format!(".{file_name}.tmp.{}", std::process::id()));
    std::fs::write(&tmp_path, content)
        .map_err(|err| format!("failed to write '{}': {err}", tmp_path.display()))?;
    std::fs::rename(&tmp_path, dest).map_err(|err| {
        let _ = std::fs::remove_file(&tmp_path);
        format!(
            "failed to move '{}' to '{}': {err}",
            tmp_path.display(),
            dest.display()
        )
    })
}

/// Unload `gui/<uid>/<label>` if loaded and wait briefly until teardown completes.
fn bootout_and_wait(
    runner: &dyn LaunchctlRunner,
    uid: u32,
    label: &str,
    timeout: Duration,
) -> Result<bool, String> {
    let was_loaded = probe_service(runner, uid, label)?.is_some();
    if !was_loaded {
        return Ok(false);
    }
    let target = service_target(uid, label);
    let out = runner.run_launchctl(&["bootout", &target])?;
    if !out.is_success() && !is_not_loaded_error(&out) {
        return Err(format!(
            "launchctl bootout {target} failed (exit {:?}): {}",
            out.status_code,
            out.stderr.trim()
        ));
    }

    let deadline = Instant::now() + timeout;
    while Instant::now() < deadline {
        if probe_service(runner, uid, label)?.is_none() {
            return Ok(true);
        }
        thread::sleep(BOOTOUT_POLL_INTERVAL);
    }
    Ok(true)
}

/// Install (or replace) the `ai.gpustack.genie` LaunchAgent with `RunAtLoad = true`
/// and start it immediately in `gui/<uid>`.
pub fn start_service(
    runner: &dyn LaunchctlRunner,
    paths: &LaunchdPaths,
    label: &str,
    binary_path: &Path,
    serve_args: &[String],
    cwd: &Path,
    mut env_vars: BTreeMap<String, String>,
) -> Result<StartOutcome, String> {
    require_macos()?;
    let uid = runner.current_uid()?;

    // Route launchd-managed service output into Apple Unified Logging by default
    // without affecting foreground `genie serve`.
    env_vars
        .entry(crate::oslog::LOG_SINK_ENV.to_string())
        .or_insert_with(|| crate::oslog::LOG_SINK_OSLOG.to_string());

    std::fs::create_dir_all(&paths.launch_agents_dir).map_err(|err| {
        format!(
            "failed to create '{}': {err}",
            paths.launch_agents_dir.display()
        )
    })?;
    std::fs::create_dir_all(&paths.logs_dir)
        .map_err(|err| format!("failed to create '{}': {err}", paths.logs_dir.display()))?;

    let resolved_binary = std::fs::canonicalize(binary_path)
        .unwrap_or_else(|_| binary_path.to_path_buf())
        .to_string_lossy()
        .into_owned();
    let normalized_args = normalize_serve_args(serve_args, cwd);
    let mut program_arguments = Vec::with_capacity(2 + normalized_args.len());
    program_arguments.push(resolved_binary);
    program_arguments.push("serve".to_string());
    program_arguments.extend(normalized_args);

    let plist_xml = render_launchd_plist(label, &program_arguments, &env_vars, paths);
    let summary = parse_plist_summary(&plist_xml);
    let (endpoint, model) = extract_endpoint_and_model(&summary);

    // Tear down any existing instance cleanly before replacing the plist and bootstrapping.
    let _ = bootout_and_wait(runner, uid, label, BOOTOUT_WAIT_TIMEOUT)?;
    write_file_atomic(&paths.plist_path, &plist_xml)?;

    let domain = gui_domain(uid);
    let target = service_target(uid, label);
    let plist_str = paths.plist_path.to_string_lossy().into_owned();

    // Re-enable in case the user previously ran `launchctl disable`.
    let _ = runner.run_launchctl(&["enable", &target]);

    let bootstrap = runner.run_launchctl(&["bootstrap", &domain, &plist_str])?;
    if !bootstrap.is_success() {
        return Err(format!(
            "launchctl bootstrap {domain} '{plist_str}' failed (exit {:?}): {}",
            bootstrap.status_code,
            bootstrap.stderr.trim()
        ));
    }

    // Probe briefly so the caller sees the spawned PID immediately when launchd starts it.
    let mut live = LaunchdLiveStatus::default();
    let deadline = Instant::now() + START_PROBE_TIMEOUT;
    loop {
        if let Some(found) = probe_service(runner, uid, label)? {
            live = found;
            if live.pid.is_some() {
                break;
            }
        }
        if Instant::now() >= deadline {
            break;
        }
        thread::sleep(START_PROBE_INTERVAL);
    }

    let state = live.state.unwrap_or_else(|| "loaded".to_string());
    Ok(StartOutcome {
        label: label.to_string(),
        pid: live.pid,
        state,
        endpoint,
        model,
        plist_path: paths.plist_path.clone(),
        stdout_log_path: paths.stdout_log_path.clone(),
        stderr_log_path: paths.stderr_log_path.clone(),
    })
}

/// Stop and unload the managed `ai.gpustack.genie` LaunchAgent and remove its
/// plist so it will not restart on login. Succeeds cleanly when nothing is running.
pub fn stop_service(
    runner: &dyn LaunchctlRunner,
    paths: &LaunchdPaths,
    label: &str,
) -> Result<StopOutcome, String> {
    require_macos()?;
    let uid = runner.current_uid()?;

    let was_active = bootout_and_wait(runner, uid, label, BOOTOUT_WAIT_TIMEOUT)?;
    let removed_plist = if paths.plist_path.exists() {
        std::fs::remove_file(&paths.plist_path)
            .map_err(|err| format!("failed to remove '{}': {err}", paths.plist_path.display()))?;
        true
    } else {
        false
    };

    Ok(StopOutcome {
        label: label.to_string(),
        was_active,
        removed_plist,
    })
}

/// Inspect all `genie` LaunchAgent service(s) registered in `launchd` (and the
/// default plist if present on disk).
pub fn list_services(
    runner: &dyn LaunchctlRunner,
    paths: &LaunchdPaths,
    base_label: &str,
) -> Result<Vec<ServiceStatus>, String> {
    require_macos()?;
    let uid = runner.current_uid()?;

    let mut labels = match runner.run_launchctl(&["list"]) {
        Ok(out) if out.is_success() => parse_launchctl_list_labels(&out.stdout, base_label),
        _ => Vec::new(),
    };
    if paths.plist_path.exists() && !labels.iter().any(|l| l == base_label) {
        labels.push(base_label.to_string());
        labels.sort();
    }

    let mut services = Vec::with_capacity(labels.len());
    for label in labels {
        let live = probe_service(runner, uid, &label)?;
        let plist_path = live
            .as_ref()
            .and_then(|s| s.plist_path.clone())
            .or_else(|| {
                let candidate = paths.launch_agents_dir.join(format!("{label}.plist"));
                candidate.exists().then_some(candidate)
            });

        let summary = plist_path
            .as_deref()
            .and_then(|p| std::fs::read_to_string(p).ok())
            .map(|xml| parse_plist_summary(&xml))
            .unwrap_or_default();
        let (endpoint, model) = extract_endpoint_and_model(&summary);

        let (state, pid) = match live {
            Some(status) => {
                let st = status.state.unwrap_or_else(|| {
                    if status.pid.is_some() {
                        "running".to_string()
                    } else {
                        "loaded".to_string()
                    }
                });
                (st, status.pid)
            }
            None => ("unloaded".to_string(), None),
        };

        services.push(ServiceStatus {
            label,
            state,
            pid,
            endpoint,
            autostart: summary.run_at_load,
            model,
            plist_path,
            stderr_log_path: summary.stderr_log_path,
        });
    }

    Ok(services)
}

/// Format `genie ps` output as an aligned human-readable table.
#[cfg(test)]
pub fn format_ps_table(services: &[ServiceStatus]) -> String {
    if services.is_empty() {
        return "no genie services running".to_string();
    }

    let mut rows: Vec<[String; 6]> = Vec::with_capacity(services.len() + 1);
    rows.push([
        "LABEL".to_string(),
        "STATE".to_string(),
        "PID".to_string(),
        "ENDPOINT".to_string(),
        "AUTOSTART".to_string(),
        "MODEL".to_string(),
    ]);
    for svc in services {
        rows.push([
            svc.label.clone(),
            svc.state.clone(),
            svc.pid
                .map(|p| p.to_string())
                .unwrap_or_else(|| "-".to_string()),
            svc.endpoint.clone(),
            if svc.autostart { "yes" } else { "no" }.to_string(),
            svc.model.clone(),
        ]);
    }

    let mut widths = [0usize; 6];
    for row in &rows {
        for (col, cell) in row.iter().enumerate() {
            widths[col] = widths[col].max(cell.len());
        }
    }

    let mut out = String::new();
    for (idx, row) in rows.iter().enumerate() {
        if idx > 0 {
            out.push('\n');
        }
        for (col, cell) in row.iter().enumerate() {
            if col > 0 {
                out.push_str("  ");
            }
            if col + 1 == row.len() {
                out.push_str(cell);
            } else {
                out.push_str(&format!("{cell:<width$}", width = widths[col]));
            }
        }
    }
    for svc in services {
        if let Some(log) = &svc.stderr_log_path {
            out.push_str(&format!("\nlogs ({}): {}", svc.label, log.display()));
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::RefCell;
    use std::sync::atomic::{AtomicU64, Ordering};

    static TEST_COUNTER: AtomicU64 = AtomicU64::new(0);

    fn temp_home(tag: &str) -> PathBuf {
        let id = TEST_COUNTER.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "genie-launchd-test-{tag}-{}-{id}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("create temp home");
        dir
    }

    struct MockLaunchctl {
        uid: u32,
        loaded: RefCell<bool>,
        pid: RefCell<Option<u32>>,
        plist_path: RefCell<Option<PathBuf>>,
        calls: RefCell<Vec<Vec<String>>>,
    }

    impl MockLaunchctl {
        fn new(uid: u32) -> Self {
            Self {
                uid,
                loaded: RefCell::new(false),
                pid: RefCell::new(None),
                plist_path: RefCell::new(None),
                calls: RefCell::new(Vec::new()),
            }
        }

        fn with_running(self, pid: u32, plist_path: PathBuf) -> Self {
            *self.loaded.borrow_mut() = true;
            *self.pid.borrow_mut() = Some(pid);
            *self.plist_path.borrow_mut() = Some(plist_path);
            self
        }

        fn recorded_calls(&self) -> Vec<Vec<String>> {
            self.calls.borrow().clone()
        }
    }

    impl LaunchctlRunner for MockLaunchctl {
        fn current_uid(&self) -> Result<u32, String> {
            Ok(self.uid)
        }

        fn run_launchctl(&self, args: &[&str]) -> Result<CommandOutput, String> {
            self.calls
                .borrow_mut()
                .push(args.iter().map(|s| (*s).to_string()).collect());
            match args.first().copied() {
                Some("print") => {
                    if *self.loaded.borrow() {
                        let pid_line = self
                            .pid
                            .borrow()
                            .map(|p| format!("\tpid = {p}\n"))
                            .unwrap_or_default();
                        let path_line = self
                            .plist_path
                            .borrow()
                            .as_ref()
                            .map(|p| format!("\tpath = {}\n", p.display()))
                            .unwrap_or_default();
                        Ok(CommandOutput {
                            status_code: Some(0),
                            stdout: format!(
                                "gui/{}/{DEFAULT_LAUNCHD_LABEL} = {{\n\tstate = running\n{pid_line}{path_line}}}\n",
                                self.uid
                            ),
                            stderr: String::new(),
                        })
                    } else {
                        Ok(CommandOutput {
                            status_code: Some(113),
                            stdout: String::new(),
                            stderr: format!(
                                "Could not find service \"{DEFAULT_LAUNCHD_LABEL}\" in domain for user gui: {}",
                                self.uid
                            ),
                        })
                    }
                }
                Some("list") => {
                    let stdout = if *self.loaded.borrow() {
                        let pid = self
                            .pid
                            .borrow()
                            .map(|p| p.to_string())
                            .unwrap_or_else(|| "-".to_string());
                        format!("PID\tStatus\tLabel\n{pid}\t0\t{DEFAULT_LAUNCHD_LABEL}\n")
                    } else {
                        "PID\tStatus\tLabel\n-\t0\tcom.apple.example\n".to_string()
                    };
                    Ok(CommandOutput {
                        status_code: Some(0),
                        stdout,
                        stderr: String::new(),
                    })
                }
                Some("bootout") => {
                    if *self.loaded.borrow() {
                        *self.loaded.borrow_mut() = false;
                        *self.pid.borrow_mut() = None;
                        Ok(CommandOutput {
                            status_code: Some(0),
                            stdout: String::new(),
                            stderr: String::new(),
                        })
                    } else {
                        Ok(CommandOutput {
                            status_code: Some(3),
                            stdout: String::new(),
                            stderr: "Boot-out failed: 3: No such process".to_string(),
                        })
                    }
                }
                Some("enable") => Ok(CommandOutput {
                    status_code: Some(0),
                    stdout: String::new(),
                    stderr: String::new(),
                }),
                Some("bootstrap") => {
                    *self.loaded.borrow_mut() = true;
                    *self.pid.borrow_mut() = Some(42424);
                    if let Some(path) = args.get(2) {
                        *self.plist_path.borrow_mut() = Some(PathBuf::from(path));
                    }
                    Ok(CommandOutput {
                        status_code: Some(0),
                        stdout: String::new(),
                        stderr: String::new(),
                    })
                }
                other => Err(format!("unexpected launchctl subcommand {other:?}")),
            }
        }
    }

    #[test]
    fn plist_xml_roundtrips_escaping_and_autostart_fields() {
        let home = PathBuf::from("/Users/alice");
        let paths = LaunchdPaths::from_home(home.clone(), DEFAULT_LAUNCHD_LABEL);
        let args = vec![
            "/opt/homebrew/bin/genie".to_string(),
            "serve".to_string(),
            "--model".to_string(),
            "/models/a&b <test>".to_string(),
            "--host".to_string(),
            "0.0.0.0".to_string(),
            "--port".to_string(),
            "9000".to_string(),
        ];
        let mut env = BTreeMap::new();
        env.insert("HOME".to_string(), "/Users/alice".to_string());
        env.insert("HF_TOKEN".to_string(), "tok\"'<&>".to_string());

        let xml = render_launchd_plist(DEFAULT_LAUNCHD_LABEL, &args, &env, &paths);
        assert!(xml.contains("<key>RunAtLoad</key>\n    <true/>"));
        assert!(xml.contains("<key>Crashed</key>\n        <true/>"));
        assert!(!xml.contains("SuccessfulExit"));
        assert!(xml.contains("<key>ThrottleInterval</key>\n    <integer>10</integer>"));
        assert!(xml.contains("<key>ProcessType</key>\n    <string>Interactive</string>"));
        assert!(xml.contains("/models/a&amp;b &lt;test&gt;"));

        let parsed = parse_plist_summary(&xml);
        assert_eq!(parsed.label.as_deref(), Some(DEFAULT_LAUNCHD_LABEL));
        assert_eq!(parsed.program_arguments, args);
        assert!(parsed.run_at_load);
        assert_eq!(
            parsed.environment.get("HF_TOKEN").map(String::as_str),
            Some("tok\"'<&>")
        );
        assert_eq!(parsed.stderr_log_path, Some(paths.stderr_log_path));

        let (endpoint, model) = extract_endpoint_and_model(&parsed);
        assert_eq!(endpoint, "http://0.0.0.0:9000");
        assert_eq!(model, "/models/a&b <test>");
    }

    #[test]
    fn normalize_serve_args_absolutizes_only_path_flags() {
        let cwd = Path::new("/tmp/workspace");
        let raw = vec![
            "--model".to_string(),
            "models/hy4".to_string(),
            "--mmproj".to_string(),
            "models/mmproj-BF16.gguf".to_string(),
            "--no-vision".to_string(),
            "--speculative".to_string(),
            "drafts/dfly".to_string(),
            "--prefix-cache-cold-dir".to_string(),
            "cache/cold".to_string(),
            "--host".to_string(),
            "127.0.0.1".to_string(),
            "--port".to_string(),
            "8080".to_string(),
        ];
        let normalized = normalize_serve_args(&raw, cwd);
        assert_eq!(normalized[1], "/tmp/workspace/models/hy4");
        assert_eq!(normalized[3], "/tmp/workspace/models/mmproj-BF16.gguf");
        assert_eq!(normalized[4], "--no-vision");
        assert_eq!(normalized[6], "/tmp/workspace/drafts/dfly");
        assert_eq!(normalized[8], "/tmp/workspace/cache/cold");
        assert_eq!(normalized[10], "127.0.0.1");
        assert_eq!(normalized[12], "8080");
    }

    #[test]
    fn collect_launchd_env_filters_and_absolutizes_paths() {
        let cwd = Path::new("/tmp/work");
        let home = Path::new("/Users/tester");
        let env = collect_launchd_env(
            vec![
                ("GENIE_MODEL".to_string(), "rel/model".to_string()),
                (
                    "GENIE_MMPROJ".to_string(),
                    "rel/mmproj-Q8_0.gguf".to_string(),
                ),
                ("GENIE_NO_VISION".to_string(), "1".to_string()),
                ("GENIE_EXPERT_CACHE_BYTES".to_string(), "32G".to_string()),
                ("HF_TOKEN".to_string(), "hf_secret".to_string()),
                (
                    "HTTPS_PROXY".to_string(),
                    "http://127.0.0.1:7890".to_string(),
                ),
                ("UNRELATED_VAR".to_string(), "ignored".to_string()),
            ],
            cwd,
            home,
        );
        assert_eq!(
            env.get("GENIE_MODEL").map(String::as_str),
            Some("/tmp/work/rel/model")
        );
        assert_eq!(
            env.get("GENIE_MMPROJ").map(String::as_str),
            Some("/tmp/work/rel/mmproj-Q8_0.gguf")
        );
        assert_eq!(env.get("GENIE_NO_VISION").map(String::as_str), Some("1"));
        assert_eq!(
            env.get("GENIE_EXPERT_CACHE_BYTES").map(String::as_str),
            Some("32G")
        );
        assert_eq!(env.get("HF_TOKEN").map(String::as_str), Some("hf_secret"));
        assert_eq!(
            env.get("HTTPS_PROXY").map(String::as_str),
            Some("http://127.0.0.1:7890")
        );
        assert_eq!(env.get("HOME").map(String::as_str), Some("/Users/tester"));
        assert!(!env.contains_key("UNRELATED_VAR"));
    }

    #[test]
    fn parse_launchctl_print_and_list_extract_live_fields() {
        let print_out = "\
gui/502/ai.gpustack.genie = {
\tactive count = 1
\tpath = /Users/tester/Library/LaunchAgents/ai.gpustack.genie.plist
\ttype = LaunchAgent
\tstate = running
\tpid = 81234
\tlast exit code = 0
}
";
        let live = parse_launchctl_print(print_out);
        assert_eq!(live.state.as_deref(), Some("running"));
        assert_eq!(live.pid, Some(81234));
        assert_eq!(live.last_exit_code, Some(0));
        assert_eq!(
            live.plist_path,
            Some(PathBuf::from(
                "/Users/tester/Library/LaunchAgents/ai.gpustack.genie.plist"
            ))
        );

        let list_out = "\
PID\tStatus\tLabel
-\t0\tcom.apple.Dock.agent
81234\t0\tai.gpustack.genie
-\t0\tai.gpustack.genie.alt
999\t0\tcom.other.genie
";
        let labels = parse_launchctl_list_labels(list_out, DEFAULT_LAUNCHD_LABEL);
        assert_eq!(
            labels,
            vec![
                "ai.gpustack.genie".to_string(),
                "ai.gpustack.genie.alt".to_string()
            ]
        );
    }

    #[test]
    fn stop_is_idempotent_when_no_service_is_running() {
        let home = temp_home("stop-empty");
        let paths = LaunchdPaths::from_home(home.clone(), DEFAULT_LAUNCHD_LABEL);
        let mock = MockLaunchctl::new(502);

        let outcome = stop_service(&mock, &paths, DEFAULT_LAUNCHD_LABEL).unwrap();
        assert!(!outcome.was_active);
        assert!(!outcome.removed_plist);
        let _ = std::fs::remove_dir_all(&home);
    }

    #[test]
    fn start_ps_and_stop_lifecycle_writes_plist_replaces_existing_and_cleans_up() {
        let home = temp_home("lifecycle");
        let paths = LaunchdPaths::from_home(home.clone(), DEFAULT_LAUNCHD_LABEL);
        let mock = MockLaunchctl::new(502).with_running(11111, paths.plist_path.clone());

        let mut env = BTreeMap::new();
        env.insert("HOME".to_string(), home.to_string_lossy().into_owned());
        let serve_args = vec![
            "--model-hf".to_string(),
            "gpustack/Qwen3.8-27B-Coder390/q5-dynamic".to_string(),
            "--port".to_string(),
            "8090".to_string(),
        ];

        let started = start_service(
            &mock,
            &paths,
            DEFAULT_LAUNCHD_LABEL,
            Path::new("/usr/local/bin/genie"),
            &serve_args,
            &home,
            env,
        )
        .unwrap();
        assert_eq!(started.pid, Some(42424));
        assert_eq!(started.endpoint, "http://0.0.0.0:8090");
        assert_eq!(started.model, "gpustack/Qwen3.8-27B-Coder390/q5-dynamic");
        assert!(paths.plist_path.is_file());
        assert!(paths.logs_dir.is_dir());

        // Verify bootout ran before bootstrap to replace the prior instance cleanly.
        let calls = mock.recorded_calls();
        let bootout_pos = calls
            .iter()
            .position(|c| c.first().map(String::as_str) == Some("bootout"))
            .expect("bootout called for existing service");
        let bootstrap_pos = calls
            .iter()
            .position(|c| c.first().map(String::as_str) == Some("bootstrap"))
            .expect("bootstrap called");
        assert!(bootout_pos < bootstrap_pos);

        // `genie ps` reflects running service and plist metadata.
        let services = list_services(&mock, &paths, DEFAULT_LAUNCHD_LABEL).unwrap();
        assert_eq!(services.len(), 1);
        assert_eq!(services[0].state, "running");
        assert_eq!(services[0].pid, Some(42424));
        assert!(services[0].autostart);
        let table = format_ps_table(&services);
        assert!(table.contains("ai.gpustack.genie"));
        assert!(table.contains("42424"));
        assert!(table.contains("http://0.0.0.0:8090"));
        assert!(table.contains("gpustack/Qwen3.8-27B-Coder390/q5-dynamic"));

        // `genie stop` unloads service and removes plist; second `ps` is empty.
        let stopped = stop_service(&mock, &paths, DEFAULT_LAUNCHD_LABEL).unwrap();
        assert!(stopped.was_active);
        assert!(stopped.removed_plist);
        assert!(!paths.plist_path.exists());
        let after = list_services(&mock, &paths, DEFAULT_LAUNCHD_LABEL).unwrap();
        assert!(after.is_empty());
        assert_eq!(format_ps_table(&after), "no genie services running");

        let _ = std::fs::remove_dir_all(&home);
    }

    #[test]
    fn absolutize_path_preserves_symlinked_gguf_filename() {
        let root =
            std::env::temp_dir().join(format!("genie-launchd-symlink-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let blobs_dir = root.join("blobs");
        let snap_dir = root.join("snapshots").join("deadbeef").join("IQ1_M");
        std::fs::create_dir_all(&blobs_dir).unwrap();
        std::fs::create_dir_all(&snap_dir).unwrap();

        let blob = blobs_dir.join("0123456789abcdef");
        std::fs::write(&blob, b"GGUF").unwrap();
        let shard = snap_dir.join("model-00001-of-00002.gguf");
        std::os::unix::fs::symlink("../../../blobs/0123456789abcdef", &shard).unwrap();

        let resolved = absolutize_path("snapshots/deadbeef/IQ1_M/model-00001-of-00002.gguf", &root);
        let resolved_path = PathBuf::from(&resolved);
        assert_eq!(
            resolved_path.file_name().and_then(|n| n.to_str()),
            Some("model-00001-of-00002.gguf"),
            "symlinked .gguf filename must not dereference to blobs/<hash>: {resolved}"
        );
        assert_eq!(
            resolved_path
                .parent()
                .and_then(|p| p.file_name())
                .and_then(|n| n.to_str()),
            Some("IQ1_M"),
            "sibling shard directory must stay intact: {resolved}"
        );

        let _ = std::fs::remove_dir_all(&root);
    }
}
