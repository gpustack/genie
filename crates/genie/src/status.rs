//! Live `htop`-style runtime status dashboard (`genie ps [--watch] [--interval <duration>]`).
//!
//! Collects running Genie service state (`launchd` + supervised worker and any
//! standalone `genie serve` processes), live process RSS / CPU% / uptime, host
//! load average, Apple Silicon GPU utilization and UMA footprint via `ioreg`,
//! and cold-tier SSD prefix-cache occupancy without requiring elevated
//! privileges or opening a GPU device.

use std::fs;
use std::io::{IsTerminal, Write};
use std::os::fd::AsFd;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::Duration;

use server::control::{ControlClient, ManagedModelInfo, STATUS_PROBE_TIMEOUT};

use crate::launchd::{self, LaunchdPaths, PlistSummary};
use crate::models::{dir_real_size_bytes, resolve_genie_cache_root, DiskSpace};
use crate::registry;

/// Default cold-tier SSD quota matching `crates/genie/src/main.rs` (`4 GiB`).
const DEFAULT_COLD_QUOTA_BYTES: u64 = 8 * 1024 * 1024 * 1024;

/// Default refresh interval for `genie ps --watch`.
pub const DEFAULT_WATCH_INTERVAL: Duration = Duration::from_secs(1);

/// Minimum allowed refresh interval for `genie ps --watch`.
pub const MIN_WATCH_INTERVAL: Duration = Duration::from_millis(200);

/// Default terminal width used when width cannot be probed.
pub(crate) const DEFAULT_TERMINAL_COLS: usize = 96;

/// Parse `<rows> <cols>` output from `/bin/stty size`.
fn parse_stty_size_cols(output: &str) -> Option<usize> {
    let mut parts = output.split_whitespace();
    let _rows: usize = parts.next()?.parse().ok()?;
    let cols: usize = parts.next()?.parse().ok()?;
    (cols >= 40).then_some(cols)
}

/// Probe the live column width of the TTY attached to stdout via `/bin/stty size`.
///
/// Duplicating stdout's file descriptor onto `stty`'s stdin queries the exact
/// controlling terminal we write to (`TIOCGWINSZ`) without `unsafe` and without
/// falling back to `tput`'s hardcoded 80-column piped default.
fn probe_tty_cols() -> Option<usize> {
    let tty_fd = std::io::stdout().as_fd().try_clone_to_owned().ok()?;
    let out = Command::new("/bin/stty")
        .arg("size")
        .stdin(Stdio::from(tty_fd))
        .output()
        .ok()?;
    if !out.status.success() {
        return None;
    }
    parse_stty_size_cols(&String::from_utf8_lossy(&out.stdout))
}

fn env_columns_override() -> Option<usize> {
    std::env::var("COLUMNS")
        .ok()
        .and_then(|raw| raw.trim().parse::<usize>().ok())
        .filter(|&cols| cols >= 40)
}

/// Detect the current terminal column width (`Some(cols)` when stdout is a TTY or
/// `$COLUMNS` is explicitly set; `None` when piped without `$COLUMNS` so callers
/// can render full untruncated tables).
pub(crate) fn terminal_width_opt() -> Option<usize> {
    if std::io::stdout().is_terminal() {
        if let Some(cols) = probe_tty_cols() {
            return Some(cols.max(60));
        }
        return Some(
            env_columns_override()
                .unwrap_or(DEFAULT_TERMINAL_COLS)
                .max(60),
        );
    }
    env_columns_override().map(|cols| cols.max(60))
}

/// Choose an `htop` meter bar width proportional to terminal width.
pub(crate) fn adaptive_meter_width(cols: usize) -> usize {
    if cols >= 120 {
        30
    } else if cols >= 96 {
        24
    } else if cols >= 76 {
        20
    } else {
        14
    }
}

/// Truncate a plain text string to at most `max_chars` Unicode scalar values,
/// appending `…` when truncated.
pub(crate) fn truncate_ellipsis(text: &str, max_chars: usize) -> String {
    if max_chars == 0 {
        return String::new();
    }
    let count = text.chars().count();
    if count <= max_chars {
        return text.to_string();
    }
    if max_chars == 1 {
        return "…".to_string();
    }
    let mut out: String = text.chars().take(max_chars - 1).collect();
    out.push('…');
    out
}

/// Compact byte formatter (`1.68G`, `512M`, `0B`) for tight meter details.
pub(crate) fn format_bytes_compact(bytes: u64) -> String {
    const KIB: f64 = 1024.0;
    const MIB: f64 = 1024.0 * 1024.0;
    const GIB: f64 = 1024.0 * 1024.0 * 1024.0;
    const TIB: f64 = 1024.0 * 1024.0 * 1024.0 * 1024.0;
    let value = bytes as f64;
    if value >= TIB {
        format!("{:.2}T", value / TIB)
    } else if value >= GIB {
        format!("{:.2}G", value / GIB)
    } else if value >= MIB {
        format!("{:.0}M", value / MIB)
    } else if value >= KIB {
        format!("{:.0}K", value / KIB)
    } else {
        format!("{bytes}B")
    }
}

/// Parsed options for `genie ps`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StatusOptions {
    pub watch: bool,
    pub interval: Duration,
    pub control_socket: Option<PathBuf>,
    pub show_args: bool,
    pub model_filter: Option<String>,
}

impl Default for StatusOptions {
    fn default() -> Self {
        Self {
            watch: false,
            interval: DEFAULT_WATCH_INTERVAL,
            control_socket: None,
            show_args: false,
            model_filter: None,
        }
    }
}

/// Live process metrics extracted from `/bin/ps`.
#[derive(Debug, Clone, PartialEq)]
pub struct ProcessMetrics {
    pub pid: u32,
    pub ppid: u32,
    pub rss_bytes: u64,
    pub cpu_percent: f64,
    pub elapsed: String,
    pub state: String,
    pub command: String,
}

/// Live Apple Silicon GPU telemetry extracted from `/usr/sbin/ioreg -r -d 1 -c IOAccelerator`.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct GpuTelemetry {
    pub model: Option<String>,
    pub core_count: Option<u32>,
    pub device_util_pct: Option<u32>,
    pub renderer_util_pct: Option<u32>,
    pub tiler_util_pct: Option<u32>,
    pub in_use_bytes: Option<u64>,
    pub alloc_bytes: Option<u64>,
}

/// Cold-tier SSD prefix cache and host disk occupancy snapshot.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ColdCacheStatus {
    pub dir: PathBuf,
    pub exists: bool,
    pub used_bytes: u64,
    /// Per-model disk quota in bytes (each model digest subdirectory has its own quota).
    pub quota_bytes: u64,
    /// Whole host volume capacity snapshot for the filesystem hosting `dir`.
    pub disk: Option<DiskSpace>,
    /// Number of non-empty per-model cache namespaces discovered under `dir`.
    pub namespace_count: usize,
    pub file_count: usize,
    pub chunk_count: usize,
    pub manifest_count: usize,
}

/// One active service/process row rendered in the `htop`-style process table.
#[derive(Debug, Clone, PartialEq)]
pub struct ServiceProcessRow {
    pub pid: Option<u32>,
    pub mode: String,
    pub autostart: bool,
    pub state: String,
    pub cpu_percent: f64,
    pub rss_bytes: u64,
    /// Aggregated live XNU `ri_phys_footprint` across supervisor + worker PIDs
    /// when available via `metal::os::pid_memory_footprint`.
    pub phys_footprint_bytes: Option<u64>,
    /// Aggregated lifetime peak XNU `ri_lifetime_max_phys_footprint` across
    /// supervisor + worker PIDs when available.
    pub max_lifetime_phys_footprint_bytes: Option<u64>,
    pub uptime: String,
    pub endpoint: String,
    pub model: String,
}

/// Combined status snapshot rendered by `genie ps`.
#[derive(Debug, Clone)]
pub struct GenieStatusSnapshot {
    pub rows: Vec<ServiceProcessRow>,
    pub attached_models: Vec<ManagedModelInfo>,
    pub total_rss_bytes: u64,
    /// Sum of `phys_footprint_bytes` across discovered Genie services when
    /// available (`None` falls back to `total_rss_bytes`).
    pub total_phys_footprint_bytes: Option<u64>,
    /// Sum of `max_lifetime_phys_footprint_bytes` across discovered services.
    pub total_max_lifetime_phys_footprint_bytes: Option<u64>,
    pub total_cpu_percent: f64,
    pub host_cpu_cores: Option<u32>,
    pub load_avg: Option<String>,
    pub total_uma_bytes: Option<u64>,
    pub gpu: Option<GpuTelemetry>,
    pub cold_cache: ColdCacheStatus,
}

/// Parse `genie ps` CLI arguments (`--watch`/`-w`, `--interval <dur>`,
/// `--args [model]`, `--control-socket <path>`).
pub fn parse_status_args(arguments: &[String]) -> Result<StatusOptions, String> {
    let mut options = StatusOptions::default();
    let mut i = 0usize;
    while i < arguments.len() {
        match arguments[i].as_str() {
            "--watch" | "-w" => {
                options.watch = true;
                i += 1;
            }
            "--interval" | "-n" => {
                let raw = arguments.get(i + 1).ok_or_else(|| {
                    format!("{} requires a duration (e.g. 500ms, 1s, 2s)", arguments[i])
                })?;
                options.interval = parse_watch_interval(raw)?;
                i += 2;
            }
            "--args" => {
                options.show_args = true;
                i += 1;
            }
            "--control-socket" => {
                let raw = arguments
                    .get(i + 1)
                    .ok_or_else(|| "--control-socket requires a path".to_string())?;
                if raw.trim().is_empty() {
                    return Err("--control-socket must not be empty".to_string());
                }
                options.control_socket = Some(PathBuf::from(raw.trim()));
                i += 2;
            }
            other if other.starts_with('-') => {
                return Err(format!("unknown option '{other}'"));
            }
            positional => {
                let trimmed = positional.trim();
                if trimmed.is_empty() {
                    return Err("model filter must not be empty".to_string());
                }
                if options.model_filter.is_some() {
                    return Err(format!("unexpected extra argument '{positional}'"));
                }
                options.model_filter = Some(trimmed.to_string());
                i += 1;
            }
        }
    }
    if options.show_args && options.watch {
        return Err("--args cannot be combined with --watch".to_string());
    }
    if options.model_filter.is_some() && !options.show_args {
        return Err(format!(
            "unexpected argument '{}'; pass --args to filter attached model commands",
            options.model_filter.as_deref().unwrap_or("")
        ));
    }
    Ok(options)
}

pub(crate) fn parse_watch_interval(raw: &str) -> Result<Duration, String> {
    let dur = parse_watch_duration(raw)?;
    if dur < MIN_WATCH_INTERVAL {
        return Err(format!(
            "--interval must be at least {}ms (got '{raw}')",
            MIN_WATCH_INTERVAL.as_millis()
        ));
    }
    Ok(dur)
}

fn parse_watch_duration(raw: &str) -> Result<Duration, String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err("interval must not be empty".to_string());
    }
    if let Some(ms) = trimmed.strip_suffix("ms") {
        let value = ms
            .trim()
            .parse::<u64>()
            .map_err(|_| format!("invalid interval '{raw}'"))?;
        return Ok(Duration::from_millis(value));
    }
    if let Some(secs) = trimmed.strip_suffix('s') {
        let value = secs
            .trim()
            .parse::<f64>()
            .map_err(|_| format!("invalid interval '{raw}'"))?;
        if !value.is_finite() || value <= 0.0 {
            return Err(format!("invalid interval '{raw}'"));
        }
        return Ok(Duration::from_secs_f64(value));
    }
    let value = trimmed
        .parse::<f64>()
        .map_err(|_| format!("invalid interval '{raw}'; expected e.g. 500ms or 1s"))?;
    if !value.is_finite() || value <= 0.0 {
        return Err(format!("invalid interval '{raw}'"));
    }
    Ok(Duration::from_secs_f64(value))
}

/// Parse a byte-size flag string (e.g. `4G`, `8GiB`, `512M`) used in LaunchAgent plists.
fn parse_quota_bytes(raw: &str) -> Option<u64> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return None;
    }
    let split = trimmed
        .find(|c: char| !c.is_ascii_digit())
        .unwrap_or(trimmed.len());
    let num: u64 = trimmed[..split].parse().ok()?;
    let unit = trimmed[split..].trim().to_ascii_lowercase();
    let mult: u64 = match unit.as_str() {
        "" | "b" => 1,
        "k" | "kb" | "kib" => 1024,
        "m" | "mb" | "mib" => 1024 * 1024,
        "g" | "gb" | "gib" => 1024 * 1024 * 1024,
        "t" | "tb" | "tib" => 1024 * 1024 * 1024 * 1024,
        _ => return None,
    };
    num.checked_mul(mult)
}

/// Extract a flag value from a LaunchAgent plist where CLI arguments (last
/// occurrence) override the corresponding environment variable.
pub(crate) fn extract_plist_flag_value(
    summary: &PlistSummary,
    flag: &str,
    env_var: &str,
) -> Option<String> {
    let mut value = summary
        .environment
        .get(env_var)
        .map(|v| v.trim())
        .filter(|v| !v.is_empty())
        .map(str::to_string);
    let args = &summary.program_arguments;
    let mut i = 0usize;
    while i < args.len() {
        if args[i] == flag {
            if let Some(v) = args.get(i + 1) {
                let trimmed = v.trim();
                if !trimmed.is_empty() {
                    value = Some(trimmed.to_string());
                }
                i += 2;
                continue;
            }
        }
        i += 1;
    }
    value
}

/// Extract optional `(cold_dir, disk_quota_bytes)` overrides from a LaunchAgent plist.
pub fn extract_cold_cache_settings(summary: &PlistSummary) -> (Option<PathBuf>, Option<u64>) {
    let cold_dir = extract_plist_flag_value(
        summary,
        "--prefix-cache-cold-dir",
        "GENIE_PREFIX_CACHE_COLD_DIR",
    )
    .map(PathBuf::from);
    let quota = extract_plist_flag_value(
        summary,
        "--prefix-cache-disk-quota",
        "GENIE_PREFIX_CACHE_DISK_QUOTA",
    )
    .and_then(|v| parse_quota_bytes(&v));
    (cold_dir, quota)
}

/// Resolve the default cold-tier prefix cache directory (`$GENIE_CACHE_DIR/prefix-cache`
/// or `$HOME/.cache/genie/prefix-cache`).
pub fn default_cold_cache_dir() -> PathBuf {
    if let Ok(explicit) = std::env::var("GENIE_PREFIX_CACHE_COLD_DIR") {
        let trimmed = explicit.trim();
        if !trimmed.is_empty() {
            return PathBuf::from(trimmed);
        }
    }
    resolve_genie_cache_root()
        .unwrap_or_else(|| PathBuf::from(".cache/genie"))
        .join("prefix-cache")
}

/// Parse `/bin/ps -axo pid=,ppid=,rss=,%cpu=,etime=,state=,command=` output.
pub fn parse_ps_output(stdout: &str) -> Vec<ProcessMetrics> {
    let mut out = Vec::new();
    for line in stdout.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let mut iter = trimmed.split_whitespace();
        let Some(pid) = iter.next().and_then(|s| s.parse::<u32>().ok()) else {
            continue;
        };
        let Some(ppid) = iter.next().and_then(|s| s.parse::<u32>().ok()) else {
            continue;
        };
        let Some(rss_kib) = iter.next().and_then(|s| s.parse::<u64>().ok()) else {
            continue;
        };
        let Some(cpu_percent) = iter.next().and_then(|s| s.parse::<f64>().ok()) else {
            continue;
        };
        let Some(elapsed) = iter.next().map(str::to_string) else {
            continue;
        };
        let Some(state) = iter.next().map(str::to_string) else {
            continue;
        };
        let command = iter.collect::<Vec<_>>().join(" ");
        out.push(ProcessMetrics {
            pid,
            ppid,
            rss_bytes: rss_kib.saturating_mul(1024),
            cpu_percent,
            elapsed,
            state,
            command,
        });
    }
    out
}

fn query_processes() -> Vec<ProcessMetrics> {
    let Ok(output) = Command::new("/bin/ps")
        .args(["-axo", "pid=,ppid=,rss=,%cpu=,etime=,state=,command="])
        .output()
    else {
        return Vec::new();
    };
    if !output.status.success() {
        return Vec::new();
    }
    parse_ps_output(&String::from_utf8_lossy(&output.stdout))
}

fn query_sysctl_str(key: &str) -> Option<String> {
    let output = Command::new("/usr/sbin/sysctl")
        .args(["-n", key])
        .output()
        .ok()?;
    if !output.status.success() {
        return None;
    }
    let s = String::from_utf8_lossy(&output.stdout).trim().to_string();
    (!s.is_empty()).then_some(s)
}

fn query_total_uma_bytes() -> Option<u64> {
    query_sysctl_str("hw.memsize")?.parse().ok()
}

fn query_cpu_cores() -> Option<u32> {
    query_sysctl_str("hw.ncpu")?.parse().ok()
}

fn query_load_avg() -> Option<String> {
    let raw = query_sysctl_str("vm.loadavg")?;
    let trimmed = raw
        .trim()
        .trim_start_matches('{')
        .trim_end_matches('}')
        .trim();
    (!trimmed.is_empty()).then(|| trimmed.to_string())
}

fn extract_ioreg_string(text: &str, key: &str) -> Option<String> {
    let needle = format!("\"{key}\" = \"");
    let start = text.find(&needle)? + needle.len();
    let end = text[start..].find('"')?;
    Some(text[start..start + end].to_string())
}

fn extract_ioreg_u64(text: &str, key: &str) -> Option<u64> {
    for sep in [" = ", "="] {
        let needle = format!("\"{key}\"{sep}");
        if let Some(pos) = text.find(&needle) {
            let rest = &text[pos + needle.len()..];
            let digits: String = rest
                .trim_start()
                .chars()
                .take_while(|c| c.is_ascii_digit())
                .collect();
            if let Ok(value) = digits.parse::<u64>() {
                return Some(value);
            }
        }
    }
    None
}

/// Parse `/usr/sbin/ioreg -r -d 1 -c IOAccelerator` output into [`GpuTelemetry`].
pub fn parse_ioreg_gpu_telemetry(stdout: &str) -> Option<GpuTelemetry> {
    let stats_line = stdout
        .lines()
        .find(|line| line.contains("\"PerformanceStatistics\""));
    let model = extract_ioreg_string(stdout, "model");
    let core_count = extract_ioreg_u64(stdout, "gpu-core-count").map(|v| v as u32);
    let stats_src = stats_line.unwrap_or(stdout);

    let telemetry = GpuTelemetry {
        model,
        core_count,
        device_util_pct: extract_ioreg_u64(stats_src, "Device Utilization %").map(|v| v as u32),
        renderer_util_pct: extract_ioreg_u64(stats_src, "Renderer Utilization %").map(|v| v as u32),
        tiler_util_pct: extract_ioreg_u64(stats_src, "Tiler Utilization %").map(|v| v as u32),
        in_use_bytes: extract_ioreg_u64(stats_src, "In use system memory"),
        alloc_bytes: extract_ioreg_u64(stats_src, "Alloc system memory"),
    };

    if telemetry.model.is_none()
        && telemetry.device_util_pct.is_none()
        && telemetry.in_use_bytes.is_none()
    {
        None
    } else {
        Some(telemetry)
    }
}

fn query_gpu_telemetry() -> Option<GpuTelemetry> {
    let output = Command::new("/usr/sbin/ioreg")
        .args(["-r", "-d", "1", "-c", "IOAccelerator"])
        .output()
        .ok()?;
    if !output.status.success() {
        return None;
    }
    parse_ioreg_gpu_telemetry(&String::from_utf8_lossy(&output.stdout))
}

/// Inspect a cold-tier prefix cache directory and its backing SSD volume on disk.
pub fn inspect_cold_cache(dir: &Path, quota_bytes: u64) -> ColdCacheStatus {
    let disk = crate::models::query_disk_space(dir);
    if !dir.is_dir() {
        return ColdCacheStatus {
            dir: dir.to_path_buf(),
            exists: false,
            used_bytes: 0,
            quota_bytes,
            disk,
            namespace_count: 0,
            file_count: 0,
            chunk_count: 0,
            manifest_count: 0,
        };
    }

    let used_bytes = dir_real_size_bytes(dir, false);
    // Count non-empty top-level per-model digest namespaces (excluding direct `v1`/`chunks`
    // layouts used by single-namespace directories in unit tests).
    let mut namespace_count = 0usize;
    if let Ok(top_entries) = fs::read_dir(dir) {
        for entry in top_entries.flatten() {
            let path = entry.path();
            let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
                continue;
            };
            if name.starts_with('.') || name == "v1" || name == "chunks" || name == "manifests" {
                continue;
            }
            if path.is_dir() && dir_real_size_bytes(&path, false) > 0 {
                namespace_count += 1;
            }
        }
    }
    let mut file_count = 0usize;
    let mut chunk_count = 0usize;
    let mut manifest_count = 0usize;
    let mut stack = vec![dir.to_path_buf()];
    while let Some(cur) = stack.pop() {
        let Ok(entries) = fs::read_dir(&cur) else {
            continue;
        };
        let parent_name = cur.file_name().and_then(|n| n.to_str()).unwrap_or("");
        for entry in entries.flatten() {
            let path = entry.path();
            let Ok(meta) = fs::symlink_metadata(&path) else {
                continue;
            };
            if meta.is_dir() {
                stack.push(path);
            } else if meta.is_file() {
                let name = path.file_name().and_then(|n| n.to_str()).unwrap_or("");
                if name.starts_with('.') {
                    continue;
                }
                file_count += 1;
                if parent_name == "chunks" || name.ends_with(".chunk") {
                    chunk_count += 1;
                } else if parent_name == "manifests"
                    || name.ends_with(".rec")
                    || name.ends_with(".q4ck")
                    || name.ends_with(".bin")
                    || name.ends_with(".entry")
                {
                    manifest_count += 1;
                }
            }
        }
    }

    ColdCacheStatus {
        dir: dir.to_path_buf(),
        exists: true,
        used_bytes,
        quota_bytes,
        disk,
        namespace_count,
        file_count,
        chunk_count,
        manifest_count,
    }
}

fn extract_serve_flag_value(command: &str, flag: &str) -> Option<String> {
    let tokens: Vec<&str> = command.split_whitespace().collect();
    let mut found = None;
    for pair in tokens.windows(2) {
        if pair[0] == flag {
            found = Some(pair[1].to_string());
        }
    }
    found
}

fn resolve_active_registry(
    has_running_launchd: bool,
    plist_registry: Option<PathBuf>,
    foreground_registry: Option<PathBuf>,
) -> Option<PathBuf> {
    if has_running_launchd {
        // When launchd is the active daemon, omitting `--registry` means it uses
        // the default registry path — never a foreign foreground serve process.
        plist_registry
    } else {
        foreground_registry.or(plist_registry)
    }
}

/// Discover the active Genie control socket and whether any live Genie service
/// (LaunchAgent or standalone `genie serve`) is currently running.
///
/// Precedence: explicit `--control-socket` > caller's `GENIE_CONTROL_SOCKET` >
/// running LaunchAgent plist (CLI overriding env, falling back to default socket)
/// > foreground `genie serve --control-socket` > default socket path.
pub(crate) fn discover_active_control_socket(
    explicit: Option<&Path>,
) -> (PathBuf, bool, Option<PathBuf>) {
    let caller_env_sock = std::env::var(registry::CONTROL_SOCKET_ENV)
        .ok()
        .map(|v| v.trim().to_string())
        .filter(|v| !v.is_empty())
        .map(PathBuf::from);
    let paths = LaunchdPaths::current_user(launchd::DEFAULT_LAUNCHD_LABEL).ok();
    let plist_summary = paths.as_ref().and_then(|p| {
        p.plist_path
            .is_file()
            .then(|| fs::read_to_string(&p.plist_path).ok())
            .flatten()
            .map(|xml| launchd::parse_plist_summary(&xml))
    });
    let plist_sock = plist_summary.as_ref().and_then(|s| {
        extract_plist_flag_value(s, "--control-socket", registry::CONTROL_SOCKET_ENV)
            .map(PathBuf::from)
    });
    let plist_registry = plist_summary.as_ref().and_then(|s| {
        extract_plist_flag_value(s, "--registry", registry::MODEL_REGISTRY_ENV).map(PathBuf::from)
    });
    let services = paths
        .as_ref()
        .and_then(|p| {
            launchd::list_services(&launchd::SystemLaunchctl, p, launchd::DEFAULT_LAUNCHD_LABEL)
                .ok()
        })
        .unwrap_or_default();
    let has_running_launchd = services.iter().any(|s| s.pid.is_some());
    let self_pid = std::process::id();
    let processes = query_processes();
    let foreground_procs: Vec<&ProcessMetrics> = processes
        .iter()
        .filter(|p| is_live_genie_serve_process(p, self_pid))
        .collect();
    let has_live_service = has_running_launchd || !foreground_procs.is_empty();

    let socket = if let Some(sock) = explicit {
        sock.to_path_buf()
    } else if let Some(sock) = caller_env_sock {
        sock
    } else if has_running_launchd {
        plist_sock.unwrap_or_else(registry::default_control_socket_path)
    } else if let Some(fg_sock) = foreground_procs
        .iter()
        .find_map(|p| extract_serve_flag_value(&p.command, "--control-socket").map(PathBuf::from))
    {
        fg_sock
    } else {
        plist_sock.unwrap_or_else(registry::default_control_socket_path)
    };

    let fg_registry = foreground_procs
        .iter()
        .find_map(|p| extract_serve_flag_value(&p.command, "--registry").map(PathBuf::from));
    let active_registry = resolve_active_registry(has_running_launchd, plist_registry, fg_registry);

    (socket, has_live_service, active_registry)
}

/// Returns `false` for zombie (`Z`) or exiting (`E`) processes reported by
/// `ps -axo ... state=...`.
fn is_live_process_state(state: &str) -> bool {
    let trimmed = state.trim();
    if trimmed.is_empty() {
        return false;
    }
    !trimmed.starts_with('Z') && !trimmed.contains('E')
}

fn is_live_genie_serve_process(proc: &ProcessMetrics, self_pid: u32) -> bool {
    proc.pid != self_pid
        && is_live_process_state(&proc.state)
        && is_genie_serve_command(&proc.command)
}

fn is_genie_serve_command(command: &str) -> bool {
    let tokens: Vec<&str> = command.split_whitespace().collect();
    let Some(first) = tokens.first() else {
        return false;
    };
    let bin = Path::new(first)
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("");
    let is_genie_bin = bin == "genie" || bin.starts_with("genie-");
    is_genie_bin && tokens.get(1).copied() == Some("serve")
}

/// Aggregate live and lifetime-peak `phys_footprint` across a deduplicated list
/// of PIDs (e.g. both supervisor and worker PIDs, matching how `rss_bytes` sums
/// both).
///
/// All-or-nothing: returns `(None, None)` if `pids` contains no non-zero PIDs
/// or if **any** deduplicated non-zero PID fails to query, preventing a partial
/// sum (such as supervisor-only memory) from silently hiding a worker's
/// multi-GiB footprint.
fn aggregate_process_footprint_with(
    pids: &[u32],
    query: impl Fn(u32) -> Option<metal::os::ProcessMemoryFootprint>,
) -> (Option<u64>, Option<u64>) {
    let mut seen = Vec::with_capacity(pids.len());
    let mut total_foot = 0u64;
    let mut total_peak = 0u64;
    for &pid in pids {
        if pid == 0 || seen.contains(&pid) {
            continue;
        }
        seen.push(pid);
        let Some(fp) = query(pid) else {
            return (None, None);
        };
        total_foot = total_foot.saturating_add(fp.phys_footprint_bytes);
        total_peak = total_peak.saturating_add(fp.max_lifetime_phys_footprint_bytes);
    }
    if seen.is_empty() {
        (None, None)
    } else {
        (Some(total_foot), Some(total_peak))
    }
}

/// Aggregate total live and lifetime-peak `phys_footprint` across all running
/// services (`row.pid.is_some()`).
///
/// Stopped placeholder rows (`row.pid.is_none()`) do not disqualify totals,
/// whereas any running service missing footprint data returns `None` so the
/// `MEM` meter honestly falls back to `RSS` instead of silently omitting an
/// unqueried running process.
fn aggregate_total_footprints(rows: &[ServiceProcessRow]) -> (Option<u64>, Option<u64>) {
    let mut running_count = 0usize;
    let mut total_foot = 0u64;
    let mut all_foot = true;
    let mut total_peak = 0u64;
    let mut all_peak = true;
    for row in rows {
        if row.pid.is_none() {
            continue;
        }
        running_count += 1;
        match row.phys_footprint_bytes {
            Some(bytes) => total_foot = total_foot.saturating_add(bytes),
            None => all_foot = false,
        }
        match row.max_lifetime_phys_footprint_bytes {
            Some(bytes) => total_peak = total_peak.saturating_add(bytes),
            None => all_peak = false,
        }
    }
    if running_count == 0 {
        return (None, None);
    }
    (
        all_foot.then_some(total_foot),
        all_peak.then_some(total_peak),
    )
}

fn aggregate_process_footprint(pids: &[u32]) -> (Option<u64>, Option<u64>) {
    aggregate_process_footprint_with(pids, metal::os::pid_memory_footprint)
}

/// Collect a complete live status snapshot of Genie on this machine.
pub fn collect_status_with(control_socket: Option<&Path>) -> Result<GenieStatusSnapshot, String> {
    let self_pid = std::process::id();
    let paths = LaunchdPaths::current_user(launchd::DEFAULT_LAUNCHD_LABEL)?;
    let services = launchd::list_services(
        &launchd::SystemLaunchctl,
        &paths,
        launchd::DEFAULT_LAUNCHD_LABEL,
    )?;

    let plist_summary = paths
        .plist_path
        .is_file()
        .then(|| fs::read_to_string(&paths.plist_path).ok())
        .flatten()
        .map(|xml| launchd::parse_plist_summary(&xml));

    let (mut active_cold_dir, mut active_quota) = plist_summary
        .as_ref()
        .map(extract_cold_cache_settings)
        .unwrap_or((None, None));
    let plist_control_socket = plist_summary.as_ref().and_then(|summary| {
        extract_plist_flag_value(summary, "--control-socket", registry::CONTROL_SOCKET_ENV)
            .map(PathBuf::from)
    });
    let plist_registry = plist_summary.as_ref().and_then(|summary| {
        extract_plist_flag_value(summary, "--registry", registry::MODEL_REGISTRY_ENV)
            .map(PathBuf::from)
    });
    let caller_env_control_socket = std::env::var(registry::CONTROL_SOCKET_ENV)
        .ok()
        .map(|v| v.trim().to_string())
        .filter(|v| !v.is_empty())
        .map(PathBuf::from);
    let has_running_launchd = services.iter().any(|svc| svc.pid.is_some());
    let mut foreground_control_socket: Option<PathBuf> = None;
    let mut foreground_registry: Option<PathBuf> = None;

    let processes = query_processes();
    let mut rows = Vec::new();
    let mut launchd_pids = Vec::new();

    for svc in &services {
        if let Some(svc_pid) = svc.pid {
            launchd_pids.push(svc_pid);
            let worker = processes
                .iter()
                .find(|p| p.ppid == svc_pid && is_genie_serve_command(&p.command));
            let supervisor = processes.iter().find(|p| p.pid == svc_pid);
            let chosen = worker.or(supervisor);
            let rss = worker.map_or(0, |w| w.rss_bytes) + supervisor.map_or(0, |s| s.rss_bytes);
            let cpu =
                worker.map_or(0.0, |w| w.cpu_percent) + supervisor.map_or(0.0, |s| s.cpu_percent);
            let mut row_pids = vec![svc_pid];
            if let Some(w) = worker {
                row_pids.push(w.pid);
            }
            let (phys_footprint_bytes, max_lifetime_phys_footprint_bytes) =
                aggregate_process_footprint(&row_pids);
            rows.push(ServiceProcessRow {
                pid: Some(chosen.map_or(svc_pid, |c| c.pid)),
                mode: "launchd".to_string(),
                autostart: svc.autostart,
                state: svc.state.clone(),
                cpu_percent: cpu,
                rss_bytes: rss,
                phys_footprint_bytes,
                max_lifetime_phys_footprint_bytes,
                uptime: chosen.map_or_else(|| "-".to_string(), |c| c.elapsed.clone()),
                endpoint: svc.endpoint.clone(),
                model: svc.model.clone(),
            });
        } else {
            rows.push(ServiceProcessRow {
                pid: None,
                mode: "launchd".to_string(),
                autostart: svc.autostart,
                state: svc.state.clone(),
                cpu_percent: 0.0,
                rss_bytes: 0,
                phys_footprint_bytes: None,
                max_lifetime_phys_footprint_bytes: None,
                uptime: "-".to_string(),
                endpoint: svc.endpoint.clone(),
                model: svc.model.clone(),
            });
        }
    }

    let standalone_procs: Vec<&ProcessMetrics> = processes
        .iter()
        .filter(|proc| {
            is_live_genie_serve_process(proc, self_pid)
                && !launchd_pids.contains(&proc.pid)
                && !launchd_pids.contains(&proc.ppid)
        })
        .collect();
    let standalone_pids: Vec<u32> = standalone_procs.iter().map(|p| p.pid).collect();

    for proc in &standalone_procs {
        // Under foreground oslog tee supervision, the worker child's ppid is
        // the foreground supervisor (also a `genie serve` process); aggregate
        // both into one row instead of showing duplicates.
        if standalone_pids.contains(&proc.ppid) {
            continue;
        }
        let worker = standalone_procs
            .iter()
            .find(|c| c.ppid == proc.pid)
            .copied();
        let chosen = worker.unwrap_or(*proc);
        let rss_bytes = proc.rss_bytes + worker.map_or(0, |w| w.rss_bytes);
        let cpu_percent = proc.cpu_percent + worker.map_or(0.0, |w| w.cpu_percent);
        let mut row_pids = vec![proc.pid];
        if let Some(w) = worker {
            row_pids.push(w.pid);
        }
        let (phys_footprint_bytes, max_lifetime_phys_footprint_bytes) =
            aggregate_process_footprint(&row_pids);

        let host = extract_serve_flag_value(&proc.command, "--host")
            .unwrap_or_else(|| "0.0.0.0".to_string());
        let port =
            extract_serve_flag_value(&proc.command, "--port").unwrap_or_else(|| "8000".to_string());
        let model = extract_serve_flag_value(&proc.command, "--model-hf")
            .or_else(|| extract_serve_flag_value(&proc.command, "--model"))
            .unwrap_or_else(|| "-".to_string());
        if active_cold_dir.is_none() {
            active_cold_dir = extract_serve_flag_value(&proc.command, "--prefix-cache-cold-dir")
                .map(PathBuf::from);
        }
        if active_quota.is_none() {
            active_quota = extract_serve_flag_value(&proc.command, "--prefix-cache-disk-quota")
                .and_then(|v| parse_quota_bytes(&v));
        }
        if foreground_control_socket.is_none() {
            foreground_control_socket =
                extract_serve_flag_value(&proc.command, "--control-socket").map(PathBuf::from);
        }
        if foreground_registry.is_none() {
            foreground_registry =
                extract_serve_flag_value(&proc.command, "--registry").map(PathBuf::from);
        }
        rows.push(ServiceProcessRow {
            pid: Some(chosen.pid),
            mode: "foreground".to_string(),
            autostart: false,
            state: "running".to_string(),
            cpu_percent,
            rss_bytes,
            phys_footprint_bytes,
            max_lifetime_phys_footprint_bytes,
            uptime: chosen.elapsed.clone(),
            endpoint: format!("http://{host}:{port}"),
            model,
        });
    }

    let control_sock = if let Some(explicit) = control_socket {
        explicit.to_path_buf()
    } else if let Some(env_sock) = caller_env_control_socket {
        env_sock
    } else if has_running_launchd {
        plist_control_socket.unwrap_or_else(registry::default_control_socket_path)
    } else if let Some(fg_sock) = foreground_control_socket {
        fg_sock
    } else {
        plist_control_socket.unwrap_or_else(registry::default_control_socket_path)
    };
    let control_status = control_sock
        .exists()
        .then(|| {
            ControlClient::new(control_sock.clone())
                .with_timeout(Some(STATUS_PROBE_TIMEOUT))
                .status()
                .ok()
        })
        .flatten();

    let mut attached_models = if let Some(ref ctrl) = control_status {
        let loaded_count = ctrl.models.iter().filter(|m| m.state == "loaded").count();
        let summary = match ctrl.models.len() {
            0 => "(empty — run `genie attach`)".to_string(),
            1 => format!(
                "{} [{}]",
                ctrl.models[0].served_model_name, ctrl.models[0].state
            ),
            n => format!("{n} attached ({loaded_count} loaded)"),
        };
        if let Some(idx) = rows.iter().position(|r| r.pid == Some(ctrl.pid)) {
            rows[idx].model = summary;
        }
        ctrl.models.clone()
    } else {
        Vec::new()
    };

    // Hydrate `arguments` from the persisted registry when connected to an older
    // running Genie daemon whose `/v1/admin/status` payload omits `arguments`.
    if attached_models.iter().any(|m| m.arguments.is_empty()) {
        let reg_path =
            resolve_active_registry(has_running_launchd, plist_registry, foreground_registry)
                .unwrap_or_else(registry::default_registry_path);
        if let Ok(persisted) = registry::load_persisted_registry(&reg_path) {
            hydrate_attached_arguments(&mut attached_models, &persisted);
        }
    }

    let total_rss_bytes: u64 = rows.iter().map(|r| r.rss_bytes).sum();
    let (total_phys_footprint_bytes, total_max_lifetime_phys_footprint_bytes) =
        aggregate_total_footprints(&rows);
    let total_cpu_percent: f64 = rows.iter().map(|r| r.cpu_percent).sum::<f64>().max(0.0) + 0.0;
    let cold_dir = active_cold_dir.unwrap_or_else(default_cold_cache_dir);
    let quota_bytes = active_quota.unwrap_or(DEFAULT_COLD_QUOTA_BYTES);
    let cold_cache = inspect_cold_cache(&cold_dir, quota_bytes);

    Ok(GenieStatusSnapshot {
        rows,
        attached_models,
        total_rss_bytes,
        total_phys_footprint_bytes,
        total_max_lifetime_phys_footprint_bytes,
        total_cpu_percent,
        host_cpu_cores: query_cpu_cores(),
        load_avg: query_load_avg(),
        total_uma_bytes: query_total_uma_bytes(),
        gpu: query_gpu_telemetry(),
        cold_cache,
    })
}

fn color_for_pct(pct: f64) -> &'static str {
    if pct >= 85.0 {
        "\x1b[31m" // red
    } else if pct >= 60.0 {
        "\x1b[33m" // yellow
    } else {
        "\x1b[32m" // green
    }
}

/// Render an `htop`-style meter bar: `[||||||||||||            38.1%]`.
pub(crate) fn htop_meter(pct: f64, width: usize, right_label: &str, use_color: bool) -> String {
    let clamped = pct.clamp(0.0, 100.0);
    let label_len = right_label.len();
    let bar_space = width.saturating_sub(label_len + 1);
    let filled = ((clamped / 100.0) * bar_space as f64).round() as usize;
    let filled = filled.min(bar_space);
    let empty = bar_space.saturating_sub(filled);

    let ticks = "|".repeat(filled);
    let pad = " ".repeat(empty);

    if use_color {
        let color = color_for_pct(clamped);
        format!("[{color}{ticks}\x1b[0m{pad} \x1b[1m{right_label}\x1b[0m]")
    } else {
        format!("[{ticks}{pad} {right_label}]")
    }
}

pub(crate) fn styled_label(text: &str, use_color: bool) -> String {
    if use_color {
        format!("\x1b[36;1m{text}\x1b[0m")
    } else {
        text.to_string()
    }
}

/// Render the unified `SSD` whole-disk meter line shared by `genie ps`,
/// `genie model ls`, and `genie cache ls`.
///
/// Mirrors `MEM`'s `<used>/<total>  (<breakdown>)` grammar: plots whole-volume
/// occupancy when host disk stats are available, falling back to `fallback_quota`
/// or `n/a` when unavailable.
pub(crate) fn format_ssd_meter_line(
    disk: Option<DiskSpace>,
    summary: &str,
    fallback_quota: Option<(u64, u64)>,
    cols: usize,
    use_color: bool,
) -> String {
    let meter_w = adaptive_meter_width(cols);
    // Visible prefix width of `"  SSD  [" + meter_w + "]  "` = 2 + 3 + 2 + (meter_w + 2) + 2 = meter_w + 11.
    let detail_max = cols.saturating_sub(meter_w + 11);
    let (pct, label, detail) = match disk.filter(|d| d.total_bytes > 0) {
        Some(disk) => {
            let pct = disk.used_percent();
            let detail = format!(
                "{}/{}  ({summary}, {} free)",
                format_bytes_compact(disk.used_bytes),
                format_bytes_compact(disk.total_bytes),
                format_bytes_compact(disk.avail_bytes),
            );
            (pct, format!("{pct:5.1}%"), detail)
        }
        None => match fallback_quota {
            Some((used, quota)) => {
                let pct = if quota > 0 {
                    (used as f64 / quota as f64 * 100.0).clamp(0.0, 100.0)
                } else {
                    0.0
                };
                let detail = format!(
                    "{}/{}  ({summary})",
                    format_bytes_compact(used),
                    format_bytes_compact(quota),
                );
                (pct, format!("{pct:5.1}%"), detail)
            }
            None => (0.0, "  n/a".to_string(), summary.to_string()),
        },
    };
    format!(
        "  {}  {}  {}",
        styled_label("SSD", use_color),
        htop_meter(pct, meter_w, &label, use_color),
        truncate_ellipsis(&detail, detail_max),
    )
}

pub(crate) fn current_hms_local() -> String {
    Command::new("/bin/date")
        .arg("+%H:%M:%S")
        .output()
        .ok()
        .filter(|o| o.status.success())
        .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| "--:--:--".to_string())
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum MemColumn {
    Foot,
    Rss,
}

impl MemColumn {
    fn select(rows: &[ServiceProcessRow]) -> Self {
        if rows.iter().any(|r| r.phys_footprint_bytes.is_some()) {
            Self::Foot
        } else {
            Self::Rss
        }
    }

    fn header(self) -> &'static str {
        match self {
            Self::Foot => "FOOT",
            Self::Rss => "RSS",
        }
    }

    fn format_row(self, row: &ServiceProcessRow) -> String {
        match self {
            Self::Foot => row
                .phys_footprint_bytes
                .map(format_bytes_compact)
                .unwrap_or_else(|| "-".to_string()),
            Self::Rss => format_bytes_compact(row.rss_bytes),
        }
    }
}

struct StatusTableLayout {
    sep: &'static str,
    pid_w: usize,
    mode_w: usize,
    auto_w: usize,
    state_w: usize,
    cpu_w: usize,
    mem_w: usize,
    mem_col: MemColumn,
    time_w: usize,
    ep_w: usize,
    model_w: usize,
    show_mode: bool,
    show_auto: bool,
    show_time: bool,
    show_endpoint: bool,
}

fn short_endpoint(endpoint: &str) -> &str {
    endpoint.strip_prefix("http://").unwrap_or(endpoint)
}

fn status_column_natural_widths(
    rows: &[ServiceProcessRow],
    mem_col: MemColumn,
) -> (
    usize,
    usize,
    usize,
    usize,
    usize,
    usize,
    usize,
    usize,
    usize,
) {
    let pid_w = rows
        .iter()
        .map(|r| r.pid.map_or(1, |p| p.to_string().len()))
        .max()
        .unwrap_or(5)
        .max("PID".len());
    let mode_w = rows
        .iter()
        .map(|r| r.mode.chars().count())
        .max()
        .unwrap_or(7)
        .max("MODE".len());
    let auto_w = "AUTO".len();
    let state_w = rows
        .iter()
        .map(|r| r.state.chars().count())
        .max()
        .unwrap_or(7)
        .max("STATE".len());
    let cpu_w = rows
        .iter()
        .map(|r| format!("{:.1}%", r.cpu_percent).len())
        .max()
        .unwrap_or(5)
        .max("CPU%".len());
    let mem_w = rows
        .iter()
        .map(|r| mem_col.format_row(r).len())
        .max()
        .unwrap_or(5)
        .max(mem_col.header().len());
    let time_w = rows
        .iter()
        .map(|r| r.uptime.chars().count())
        .max()
        .unwrap_or(5)
        .max("TIME+".len());
    let ep_w = rows
        .iter()
        .map(|r| short_endpoint(&r.endpoint).chars().count())
        .max()
        .unwrap_or(12)
        .max("ENDPOINT".len())
        .min(24);
    let model_w = rows
        .iter()
        .map(|r| r.model.chars().count())
        .max()
        .unwrap_or(16)
        .max("MODEL".len());
    (
        pid_w, mode_w, auto_w, state_w, cpu_w, mem_w, time_w, ep_w, model_w,
    )
}

/// Full natural table width when stdout is piped (all columns + full model name).
fn natural_status_table_width(rows: &[ServiceProcessRow]) -> usize {
    let mem_col = MemColumn::select(rows);
    let (pid_w, mode_w, auto_w, state_w, cpu_w, mem_w, time_w, ep_w, model_w) =
        status_column_natural_widths(rows, mem_col);
    2 + pid_w
        + 2
        + mode_w
        + 2
        + auto_w
        + 2
        + state_w
        + 2
        + cpu_w
        + 2
        + mem_w
        + 2
        + time_w
        + 2
        + ep_w
        + 2
        + model_w
}

/// Full natural width of the `ATTACHED MODEL` table when stdout is piped.
fn natural_attached_table_width(models: &[ManagedModelInfo]) -> usize {
    if models.is_empty() {
        return 0;
    }
    let name_w = models
        .iter()
        .map(|m| m.served_model_name.chars().count())
        .max()
        .unwrap_or(14)
        .max("ATTACHED MODEL".len());
    let kind_w = models
        .iter()
        .map(|m| m.kind.as_str().len())
        .max()
        .unwrap_or(8)
        .max("KIND".len());
    let state_w = models
        .iter()
        .map(|m| m.state.len())
        .max()
        .unwrap_or(8)
        .max("STATE".len());
    let req_w = models
        .iter()
        .map(|m| m.active_requests.to_string().len())
        .max()
        .unwrap_or(3)
        .max("REQ".len());
    let ctx_w = models
        .iter()
        .map(|m| m.context.map_or(1, |c| c.to_string().len()))
        .max()
        .unwrap_or(6)
        .max("CTX".len());
    let uma_w = models
        .iter()
        .map(|m| {
            if m.estimated_uma_bytes > 0 {
                format_bytes_compact(m.estimated_uma_bytes).len()
            } else {
                1
            }
        })
        .max()
        .unwrap_or(6)
        .max("UMA".len());
    let idle_w = models
        .iter()
        .map(|m| format_idle_age(m.last_active_secs_ago).len())
        .max()
        .unwrap_or(5)
        .max("IDLE".len());
    let source_w = models
        .iter()
        .map(|m| m.source.chars().count())
        .max()
        .unwrap_or(6)
        .max("SOURCE".len());
    2 + name_w
        + 2
        + kind_w
        + 2
        + state_w
        + 2
        + req_w
        + 2
        + ctx_w
        + 2
        + uma_w
        + 2
        + idle_w
        + 2
        + source_w
}

/// Plan `genie ps` process-table columns for `cols`, keeping `MODEL` untruncated first
/// and progressively including `ENDPOINT`, `MODE`, `TIME+`, and `AUTO` as width permits.
fn plan_status_table_layout(rows: &[ServiceProcessRow], cols: usize) -> StatusTableLayout {
    let mem_col = MemColumn::select(rows);
    let (pid_w, mode_w, auto_w, state_w, cpu_w, mem_w, time_w, ep_w, nat_model_w) =
        status_column_natural_widths(rows, mem_col);
    let sep = if cols >= 92 { "  " } else { " " };
    let gap = sep.len();

    let core_prefix = 2 + pid_w + gap + state_w + gap + cpu_w + gap + mem_w + gap;
    let mut rem = cols.saturating_sub(core_prefix + nat_model_w);

    let mut show_endpoint = false;
    let mut show_mode = false;
    let mut show_time = false;
    let mut show_auto = false;

    if rem >= ep_w + gap {
        show_endpoint = true;
        rem -= ep_w + gap;
    }
    if rem >= mode_w + gap {
        show_mode = true;
        rem -= mode_w + gap;
    }
    if rem >= time_w + gap {
        show_time = true;
        rem -= time_w + gap;
    }
    if rem >= auto_w + gap {
        show_auto = true;
    }

    let used_prefix = core_prefix
        + if show_mode { mode_w + gap } else { 0 }
        + if show_auto { auto_w + gap } else { 0 }
        + if show_time { time_w + gap } else { 0 }
        + if show_endpoint { ep_w + gap } else { 0 };
    let model_w = cols.saturating_sub(used_prefix).max(12);

    StatusTableLayout {
        sep,
        pid_w,
        mode_w,
        auto_w,
        state_w,
        cpu_w,
        mem_w,
        mem_col,
        time_w,
        ep_w,
        model_w,
        show_mode,
        show_auto,
        show_time,
        show_endpoint,
    }
}

fn render_status_header(layout: &StatusTableLayout) -> String {
    let mut parts = Vec::with_capacity(9);
    parts.push(format!("{:<w$}", "PID", w = layout.pid_w));
    if layout.show_mode {
        parts.push(format!("{:<w$}", "MODE", w = layout.mode_w));
    }
    if layout.show_auto {
        parts.push(format!("{:<w$}", "AUTO", w = layout.auto_w));
    }
    parts.push(format!("{:<w$}", "STATE", w = layout.state_w));
    parts.push(format!("{:>w$}", "CPU%", w = layout.cpu_w));
    parts.push(format!("{:>w$}", layout.mem_col.header(), w = layout.mem_w));
    if layout.show_time {
        parts.push(format!("{:>w$}", "TIME+", w = layout.time_w));
    }
    if layout.show_endpoint {
        parts.push(format!("{:<w$}", "ENDPOINT", w = layout.ep_w));
    }
    parts.push("MODEL".to_string());
    format!("  {}", parts.join(layout.sep))
}

fn render_status_row(
    row: &ServiceProcessRow,
    layout: &StatusTableLayout,
    use_color: bool,
) -> String {
    let pid_str = row.pid.map_or_else(|| "-".to_string(), |p| p.to_string());
    let auto_str = if row.autostart { "yes" } else { "no" };
    let mem_str = layout.mem_col.format_row(row);
    let cpu_str = format!("{:.1}%", row.cpu_percent);
    let state_plain = format!(
        "{:<w$}",
        truncate_ellipsis(&row.state, layout.state_w),
        w = layout.state_w
    );
    let state_col = if use_color && matches!(row.state.as_str(), "running" | "active") {
        format!("\x1b[32m{state_plain}\x1b[0m")
    } else {
        state_plain
    };

    let mut parts = Vec::with_capacity(9);
    parts.push(format!(
        "{:<w$}",
        truncate_ellipsis(&pid_str, layout.pid_w),
        w = layout.pid_w
    ));
    if layout.show_mode {
        parts.push(format!(
            "{:<w$}",
            truncate_ellipsis(&row.mode, layout.mode_w),
            w = layout.mode_w
        ));
    }
    if layout.show_auto {
        parts.push(format!("{:<w$}", auto_str, w = layout.auto_w));
    }
    parts.push(state_col);
    parts.push(format!("{:>w$}", cpu_str, w = layout.cpu_w));
    parts.push(format!("{:>w$}", mem_str, w = layout.mem_w));
    if layout.show_time {
        parts.push(format!(
            "{:>w$}",
            truncate_ellipsis(&row.uptime, layout.time_w),
            w = layout.time_w
        ));
    }
    if layout.show_endpoint {
        parts.push(format!(
            "{:<w$}",
            truncate_ellipsis(short_endpoint(&row.endpoint), layout.ep_w),
            w = layout.ep_w
        ));
    }
    parts.push(truncate_ellipsis(&row.model, layout.model_w));
    format!("  {}", parts.join(layout.sep))
}

fn format_idle_age(secs: Option<u64>) -> String {
    let Some(s) = secs else {
        return "-".to_string();
    };
    if s >= 3600 {
        format!("{}h{}m", s / 3600, (s % 3600) / 60)
    } else if s >= 60 {
        format!("{}m{}s", s / 60, s % 60)
    } else {
        format!("{s}s")
    }
}

fn render_attached_models_section(
    models: &[ManagedModelInfo],
    cols: usize,
    use_color: bool,
    lines: &mut Vec<String>,
) {
    let nat_name = models
        .iter()
        .map(|m| m.served_model_name.chars().count())
        .max()
        .unwrap_or(5)
        .max("ATTACHED MODEL".len());
    let kind_w = models
        .iter()
        .map(|m| m.kind.as_str().len())
        .max()
        .unwrap_or(8)
        .max("KIND".len());
    let state_w = models
        .iter()
        .map(|m| m.state.chars().count())
        .max()
        .unwrap_or(8)
        .max("STATE".len());
    let req_w = models
        .iter()
        .map(|m| m.active_requests.to_string().len())
        .max()
        .unwrap_or(3)
        .max("REQ".len());
    let ctx_w = models
        .iter()
        .map(|m| m.context.map_or(1, |c| c.to_string().len()))
        .max()
        .unwrap_or(4)
        .max("CTX".len());
    let uma_w = models
        .iter()
        .map(|m| {
            if m.estimated_uma_bytes > 0 {
                format_bytes_compact(m.estimated_uma_bytes).len()
            } else {
                1
            }
        })
        .max()
        .unwrap_or(5)
        .max("UMA".len());
    let idle_w = models
        .iter()
        .map(|m| format_idle_age(m.last_active_secs_ago).len())
        .max()
        .unwrap_or(4)
        .max("IDLE".len());

    const GAP: usize = 2;
    let core_non_name = 2 + GAP + state_w + GAP + req_w;
    let mut name_w = nat_name;
    let mut show_kind = false;
    let mut show_uma = false;
    let mut show_ctx = false;
    let mut show_idle = false;
    let mut show_source = false;
    let mut source_w = 0usize;

    if core_non_name + name_w > cols {
        name_w = cols.saturating_sub(core_non_name).max(12);
    } else {
        let mut rem = cols - (core_non_name + name_w);
        if rem >= GAP + kind_w {
            show_kind = true;
            rem -= GAP + kind_w;
        }
        if rem >= GAP + uma_w {
            show_uma = true;
            rem -= GAP + uma_w;
        }
        if rem >= GAP + ctx_w {
            show_ctx = true;
            rem -= GAP + ctx_w;
        }
        if rem >= GAP + idle_w {
            show_idle = true;
            rem -= GAP + idle_w;
        }
        if rem >= GAP + 12 {
            show_source = true;
            source_w = rem - GAP;
        }
    }

    let mut hdr = vec![format!("{:<w$}", "ATTACHED MODEL", w = name_w)];
    if show_kind {
        hdr.push(format!("{:<w$}", "KIND", w = kind_w));
    }
    hdr.push(format!("{:<w$}", "STATE", w = state_w));
    hdr.push(format!("{:>w$}", "REQ", w = req_w));
    if show_ctx {
        hdr.push(format!("{:>w$}", "CTX", w = ctx_w));
    }
    if show_uma {
        hdr.push(format!("{:>w$}", "UMA", w = uma_w));
    }
    if show_idle {
        hdr.push(format!("{:>w$}", "IDLE", w = idle_w));
    }
    if show_source {
        hdr.push("SOURCE".to_string());
    }
    let header_line = truncate_ellipsis(&format!("  {}", hdr.join("  ")), cols);
    if use_color {
        lines.push(format!("\x1b[7;1m{header_line:<cols$}\x1b[0m"));
    } else {
        lines.push(header_line);
    }

    for model in models {
        let state_plain = format!(
            "{:<w$}",
            truncate_ellipsis(&model.state, state_w),
            w = state_w
        );
        let state_col = if use_color {
            match model.state.as_str() {
                "loaded" => format!("\x1b[32m{state_plain}\x1b[0m"),
                "loading" | "downloading" => format!("\x1b[36m{state_plain}\x1b[0m"),
                "unloading" => format!("\x1b[33m{state_plain}\x1b[0m"),
                _ => format!("\x1b[2m{state_plain}\x1b[0m"),
            }
        } else {
            state_plain
        };
        let mut parts = vec![format!(
            "{:<w$}",
            truncate_ellipsis(&model.served_model_name, name_w),
            w = name_w
        )];
        if show_kind {
            parts.push(format!("{:<w$}", model.kind.as_str(), w = kind_w));
        }
        parts.push(state_col);
        parts.push(format!("{:>w$}", model.active_requests, w = req_w));
        if show_ctx {
            let ctx_str = model
                .context
                .map_or_else(|| "-".to_string(), |c| c.to_string());
            parts.push(format!("{:>w$}", ctx_str, w = ctx_w));
        }
        if show_uma {
            let uma_str = if model.estimated_uma_bytes > 0 {
                format_bytes_compact(model.estimated_uma_bytes)
            } else {
                "-".to_string()
            };
            parts.push(format!("{:>w$}", uma_str, w = uma_w));
        }
        if show_idle {
            parts.push(format!(
                "{:>w$}",
                format_idle_age(model.last_active_secs_ago),
                w = idle_w
            ));
        }
        if show_source {
            parts.push(truncate_ellipsis(&model.source, source_w));
        }
        lines.push(format!("  {}", parts.join("  ")));
    }
}

pub(crate) fn display_path_tilde(path: &Path) -> String {
    if let Ok(home) = std::env::var("HOME") {
        let home = home.trim_end_matches('/');
        if !home.is_empty() {
            let full = path.display().to_string();
            if full == home {
                return "~".to_string();
            }
            if let Some(rest) = full.strip_prefix(&format!("{home}/")) {
                return format!("~/{rest}");
            }
        }
    }
    path.display().to_string()
}

/// Format [`GenieStatusSnapshot`] as a terminal-width-adaptive `htop`-style dashboard.
pub fn format_status_report(
    snap: &GenieStatusSnapshot,
    cols: usize,
    use_color: bool,
    watch_footer: Option<&str>,
) -> String {
    let cols = cols.max(60);
    let meter_w = adaptive_meter_width(cols);
    // Visible prefix width of `"  CPU  [" + meter_w + "]  "` = 2 + 3 + 2 + (meter_w + 2) + 2 = meter_w + 11.
    let detail_max = cols.saturating_sub(meter_w + 11);

    let mut lines = Vec::new();
    let version = env!("CARGO_PKG_VERSION");
    let sha_suffix = option_env!("GENIE_GIT_SHA")
        .map(str::trim)
        .filter(|s| !s.is_empty() && *s != "unknown")
        .map(|s| format!(" ({s})"))
        .unwrap_or_default();

    let hw_summary = match (&snap.gpu, snap.total_uma_bytes) {
        (Some(gpu), Some(uma)) => match (&gpu.model, gpu.core_count) {
            (Some(m), Some(c)) => format!("{m} ({c}c GPU, {} UMA)", format_bytes_compact(uma)),
            (Some(m), None) => format!("{m} ({} UMA)", format_bytes_compact(uma)),
            _ => format!("Apple Silicon ({} UMA)", format_bytes_compact(uma)),
        },
        (Some(gpu), None) => gpu
            .model
            .clone()
            .unwrap_or_else(|| "Apple Silicon".to_string()),
        (None, Some(uma)) => format!("{} UMA", format_bytes_compact(uma)),
        (None, None) => "macOS".to_string(),
    };
    let clock = current_hms_local();
    let banner = truncate_ellipsis(
        &format!("Genie {version}{sha_suffix}  •  {hw_summary}  [{clock}]"),
        cols,
    );
    if use_color {
        lines.push(format!("\x1b[1m{banner}\x1b[0m"));
    } else {
        lines.push(banner);
    }
    let rule = "─".repeat(cols);
    if use_color {
        lines.push(format!("\x1b[2m{rule}\x1b[0m"));
    } else {
        lines.push(rule.clone());
    }

    // 1. CPU meter
    let cpu_cores = snap.host_cpu_cores.unwrap_or(1).max(1) as f64;
    let cpu_norm_pct = (snap.total_cpu_percent / cpu_cores).clamp(0.0, 100.0);
    let cpu_label = format!("{cpu_norm_pct:5.1}%");
    let cpu_detail = match snap.load_avg.as_deref() {
        Some(l) if cols >= 78 => format!("genie {:.1}%  load {l}", snap.total_cpu_percent),
        _ => format!("genie {:.1}%", snap.total_cpu_percent),
    };
    lines.push(format!(
        "  {}  {}  {}",
        styled_label("CPU", use_color),
        htop_meter(cpu_norm_pct, meter_w, &cpu_label, use_color),
        truncate_ellipsis(&cpu_detail, detail_max),
    ));

    // 2. GPU meter
    if let Some(ref gpu) = snap.gpu {
        let gpu_pct = gpu.device_util_pct.unwrap_or(0) as f64;
        let gpu_label = format!("{gpu_pct:5.1}%");
        let mut extras = Vec::new();
        if let Some(r) = gpu.renderer_util_pct {
            extras.push(format!("rend {r}%"));
        }
        if let Some(t) = gpu.tiler_util_pct {
            extras.push(format!("tile {t}%"));
        }
        lines.push(format!(
            "  {}  {}  {}",
            styled_label("GPU", use_color),
            htop_meter(gpu_pct, meter_w, &gpu_label, use_color),
            truncate_ellipsis(&extras.join("  "), detail_max),
        ));
    } else {
        lines.push(format!(
            "  {}  {}  unavailable",
            styled_label("GPU", use_color),
            htop_meter(0.0, meter_w, "  n/a", use_color),
        ));
    }

    // 3. MEM meter (compact & terminal-width-adaptive across >=108, >=80, <80)
    // Note: `gpu_in_use` from `ioreg IOAccelerator` is system-wide across all
    // processes (including WindowServer), labeled `sys GPU` to distinguish it
    // from per-service Genie `Footprint` / `RSS`.
    let gpu_in_use = snap.gpu.as_ref().and_then(|g| g.in_use_bytes).unwrap_or(0);
    let gpu_alloc = snap.gpu.as_ref().and_then(|g| g.alloc_bytes);
    let genie_mem = snap
        .total_phys_footprint_bytes
        .unwrap_or(snap.total_rss_bytes);
    let active_mem = gpu_in_use.max(genie_mem);
    let (mem_pct, mem_label, mem_detail) = match snap.total_uma_bytes {
        Some(total) if total > 0 => {
            let pct = active_mem as f64 / total as f64 * 100.0;
            let detail = match snap.total_phys_footprint_bytes {
                Some(foot) => {
                    let peak_part = snap
                        .total_max_lifetime_phys_footprint_bytes
                        .filter(|&p| p > 0)
                        .map(|p| format!(", Peak {}", format_bytes_compact(p)))
                        .unwrap_or_default();
                    if cols >= 108 {
                        format!(
                            "{}/{}  (Footprint {}{peak_part}, sys GPU {}, RSS {})",
                            format_bytes_compact(active_mem),
                            format_bytes_compact(total),
                            format_bytes_compact(foot),
                            format_bytes_compact(gpu_in_use),
                            format_bytes_compact(snap.total_rss_bytes),
                        )
                    } else if cols >= 80 {
                        format!(
                            "{}/{}  (Foot {}, sys GPU {})",
                            format_bytes_compact(active_mem),
                            format_bytes_compact(total),
                            format_bytes_compact(foot),
                            format_bytes_compact(gpu_in_use),
                        )
                    } else {
                        format!(
                            "{}/{}  (Foot {})",
                            format_bytes_compact(active_mem),
                            format_bytes_compact(total),
                            format_bytes_compact(foot),
                        )
                    }
                }
                None => {
                    if cols >= 108 {
                        let alloc_part = gpu_alloc
                            .map(|a| format!(", alloc {}", format_bytes_compact(a)))
                            .unwrap_or_default();
                        format!(
                            "{}/{}  (sys GPU {}{alloc_part}, RSS {})",
                            format_bytes_compact(active_mem),
                            format_bytes_compact(total),
                            format_bytes_compact(gpu_in_use),
                            format_bytes_compact(snap.total_rss_bytes),
                        )
                    } else if cols >= 80 {
                        format!(
                            "{}/{}  (sys GPU {}, RSS {})",
                            format_bytes_compact(active_mem),
                            format_bytes_compact(total),
                            format_bytes_compact(gpu_in_use),
                            format_bytes_compact(snap.total_rss_bytes),
                        )
                    } else {
                        format!(
                            "{}/{}  (sys GPU {})",
                            format_bytes_compact(active_mem),
                            format_bytes_compact(total),
                            format_bytes_compact(gpu_in_use),
                        )
                    }
                }
            };
            (pct, format!("{pct:5.1}%"), detail)
        }
        _ => {
            let detail = match snap.total_phys_footprint_bytes {
                Some(foot) => format!(
                    "Footprint {}, sys GPU {}, RSS {}",
                    format_bytes_compact(foot),
                    format_bytes_compact(gpu_in_use),
                    format_bytes_compact(snap.total_rss_bytes)
                ),
                None => format!(
                    "sys GPU {}, RSS {}",
                    format_bytes_compact(gpu_in_use),
                    format_bytes_compact(snap.total_rss_bytes)
                ),
            };
            (0.0, "  n/a".to_string(), detail)
        }
    };
    lines.push(format!(
        "  {}  {}  {}",
        styled_label("MEM", use_color),
        htop_meter(mem_pct, meter_w, &mem_label, use_color),
        truncate_ellipsis(&mem_detail, detail_max),
    ));

    // 4. SSD whole-disk meter + cold-tier prefix cache summary (mirrors MEM layout).
    let ssd_entries = if !snap.cold_cache.exists || snap.cold_cache.file_count == 0 {
        "cache empty".to_string()
    } else if snap.cold_cache.chunk_count > 0 || snap.cold_cache.manifest_count > 0 {
        format!(
            "cache {}, {} entries, {} chunks",
            format_bytes_compact(snap.cold_cache.used_bytes),
            snap.cold_cache.manifest_count,
            snap.cold_cache.chunk_count,
        )
    } else {
        format!(
            "cache {}, {} files",
            format_bytes_compact(snap.cold_cache.used_bytes),
            snap.cold_cache.file_count,
        )
    };
    let effective_quota = snap
        .cold_cache
        .quota_bytes
        .saturating_mul(snap.cold_cache.namespace_count.max(1) as u64);
    lines.push(format_ssd_meter_line(
        snap.cold_cache.disk,
        &ssd_entries,
        Some((snap.cold_cache.used_bytes, effective_quota)),
        cols,
        use_color,
    ));

    // 5. Process table (content-aware & window-adaptive, prioritizing full MODEL names)
    lines.push(String::new());
    let layout = plan_status_table_layout(&snap.rows, cols);
    let header_line = truncate_ellipsis(&render_status_header(&layout), cols);
    if use_color {
        lines.push(format!("\x1b[7;1m{header_line:<cols$}\x1b[0m"));
    } else {
        lines.push(header_line);
    }

    if snap.rows.is_empty() {
        let idle = truncate_ellipsis(
            "  (no active genie service — run `genie start` or `genie serve`)",
            cols,
        );
        if use_color {
            lines.push(format!("\x1b[2m{idle}\x1b[0m"));
        } else {
            lines.push(idle);
        }
    } else {
        for row in &snap.rows {
            lines.push(render_status_row(row, &layout, use_color));
        }
    }

    if !snap.attached_models.is_empty() {
        lines.push(String::new());
        render_attached_models_section(&snap.attached_models, cols, use_color, &mut lines);
    }

    // 6. Footer
    lines.push(String::new());
    let footer_hint = watch_footer.unwrap_or("Tip: `genie ps -w` for live refresh");
    let footer = truncate_ellipsis(
        &format!(
            "  Prefix cache: {}  •  {footer_hint}",
            display_path_tilde(&snap.cold_cache.dir)
        ),
        cols,
    );
    if use_color {
        lines.push(format!("\x1b[2m{rule}\x1b[0m"));
        lines.push(format!("\x1b[2m{footer}\x1b[0m"));
    } else {
        lines.push(rule);
        lines.push(footer);
    }

    lines.join("\n")
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SignalOutcome {
    Signaled,
    NoSuchProcess,
    Failed,
}

fn classify_kill_output(success: bool, stderr: &str) -> SignalOutcome {
    if success {
        SignalOutcome::Signaled
    } else if stderr.to_ascii_lowercase().contains("no such process") {
        SignalOutcome::NoSuchProcess
    } else {
        SignalOutcome::Failed
    }
}

fn send_sigterm(pid: u32) -> (SignalOutcome, String) {
    match Command::new("/bin/kill")
        .args(["-TERM", &pid.to_string()])
        .output()
    {
        Ok(output) => {
            let stderr = String::from_utf8_lossy(&output.stderr).trim().to_string();
            (
                classify_kill_output(output.status.success(), &stderr),
                stderr,
            )
        }
        Err(err) => (SignalOutcome::Failed, err.to_string()),
    }
}

/// Gracefully stop any standalone `genie serve` processes (not owned by `launchd`)
/// via `SIGTERM` and wait until they exit. Returns the number of stopped top-level
/// servers, or an error if any `genie serve` process failed to exit in time.
pub fn stop_standalone_serve_processes() -> Result<usize, String> {
    stop_standalone_serve_processes_with(
        std::process::id(),
        query_processes,
        send_sigterm,
        Duration::from_secs(5),
        Duration::from_millis(100),
    )
}

fn stop_standalone_serve_processes_with<Q, S>(
    self_pid: u32,
    mut query_fn: Q,
    mut signal_fn: S,
    timeout: Duration,
    poll_interval: Duration,
) -> Result<usize, String>
where
    Q: FnMut() -> Vec<ProcessMetrics>,
    S: FnMut(u32) -> (SignalOutcome, String),
{
    let procs = query_fn();
    let all_serve: Vec<&ProcessMetrics> = procs
        .iter()
        .filter(|p| is_live_genie_serve_process(p, self_pid))
        .collect();
    if all_serve.is_empty() {
        return Ok(0);
    }
    let all_pids: Vec<u32> = all_serve.iter().map(|p| p.pid).collect();
    // Signal top-level parents first (foreground tee supervisors forward SIGTERM to workers).
    let roots: Vec<u32> = all_serve
        .iter()
        .filter(|p| !all_pids.contains(&p.ppid))
        .map(|p| p.pid)
        .collect();
    let mut signaled_roots = std::collections::HashSet::new();
    let mut signaled_orphans = std::collections::HashSet::new();
    let mut signal_errors = Vec::new();

    for &pid in &roots {
        match signal_fn(pid) {
            (SignalOutcome::Signaled, _) => {
                signaled_roots.insert(pid);
            }
            (SignalOutcome::NoSuchProcess, _) => {}
            (SignalOutcome::Failed, detail) => {
                signal_errors.push(format!("pid {pid}: {detail}"));
            }
        }
    }

    let deadline = std::time::Instant::now() + timeout;
    let mut first_poll = true;
    loop {
        if first_poll && !signaled_roots.is_empty() && !poll_interval.is_zero() {
            std::thread::sleep(poll_interval);
        }
        first_poll = false;

        let surviving: Vec<u32> = query_fn()
            .into_iter()
            .filter(|p| all_pids.contains(&p.pid) && is_live_process_state(&p.state))
            .map(|p| p.pid)
            .collect();
        if surviving.is_empty() {
            let stopped_count = if !signaled_roots.is_empty() {
                signaled_roots.len()
            } else {
                signaled_orphans.len()
            };
            return Ok(stopped_count);
        }

        if std::time::Instant::now() >= deadline {
            if !signal_errors.is_empty() {
                return Err(format!(
                    "failed to stop `genie serve` process(es) {:?}: {}",
                    surviving,
                    signal_errors.join("; ")
                ));
            }
            return Err(format!(
                "timed out waiting for `genie serve` process(es) {:?} to stop",
                surviving
            ));
        }

        for &pid in &surviving {
            match signal_fn(pid) {
                (SignalOutcome::Signaled, _) => {
                    if roots.contains(&pid) {
                        signaled_roots.insert(pid);
                    } else {
                        signaled_orphans.insert(pid);
                    }
                }
                (SignalOutcome::NoSuchProcess, _) => {}
                (SignalOutcome::Failed, detail) => {
                    let msg = format!("pid {pid}: {detail}");
                    if !signal_errors.contains(&msg) {
                        signal_errors.push(msg);
                    }
                }
            }
        }
        if !poll_interval.is_zero() {
            std::thread::sleep(poll_interval);
        }
    }
}

struct CursorGuard {
    active: bool,
}

impl Drop for CursorGuard {
    fn drop(&mut self) {
        if self.active {
            let mut out = std::io::stdout().lock();
            let _ = write!(out, "\x1b[?25h");
            let _ = out.flush();
        }
    }
}

pub(crate) fn should_use_color(is_tty: bool) -> bool {
    is_tty && std::env::var_os("NO_COLOR").is_none()
}

/// Run a periodic live-refresh dashboard until Ctrl-C, sharing terminal cursor
/// hiding, screen clearing, non-TTY frame separators, and interval footer
/// formatting across `genie ps --watch` and `genie cache ls --watch`.
pub(crate) fn run_watch_loop<F>(interval: Duration, mut render: F) -> Result<(), String>
where
    F: FnMut(bool, &str) -> Result<String, String>,
{
    let is_tty = std::io::stdout().is_terminal();
    let use_color = should_use_color(is_tty);
    let interval_label = if interval.subsec_millis() == 0 {
        format!("{}s", interval.as_secs())
    } else {
        format!("{}ms", interval.as_millis())
    };
    let footer = format!("Refreshing every {interval_label} (Ctrl-C to quit)");

    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .map_err(|err| format!("failed to initialize watch runtime: {err}"))?;

    let _cursor_guard = CursorGuard { active: is_tty };
    if is_tty {
        let mut out = std::io::stdout().lock();
        let _ = write!(out, "\x1b[?25l\x1b[2J");
        let _ = out.flush();
    }

    rt.block_on(async move {
        let mut first = true;
        loop {
            let body = render(use_color, &footer)?;
            {
                let mut out = std::io::stdout().lock();
                if is_tty {
                    let _ = writeln!(out, "\x1b[H\x1b[J{body}");
                } else {
                    if !first {
                        let _ = writeln!(out, "---");
                    }
                    let _ = writeln!(out, "{body}");
                }
                let _ = out.flush();
            }
            first = false;

            tokio::select! {
                _ = tokio::signal::ctrl_c() => {
                    break;
                }
                _ = tokio::time::sleep(interval) => {}
            }
        }
        Ok::<(), String>(())
    })
}

/// Quote a CLI token for safe POSIX (`bash`/`zsh`) copy-paste, leaving plain
/// flags, numbers, paths, and Hugging Face repo specs unquoted for readability.
pub fn shell_quote_arg(arg: &str) -> String {
    if arg.is_empty() {
        return "''".to_string();
    }
    let is_safe = arg.bytes().all(|b| {
        b.is_ascii_alphanumeric()
            || matches!(
                b,
                b'.' | b'_' | b'/' | b':' | b'@' | b'=' | b'+' | b'-' | b','
            )
    });
    if is_safe {
        arg.to_string()
    } else {
        format!("'{}'", arg.replace('\'', "'\\''"))
    }
}

fn hydrate_attached_arguments(
    models: &mut [ManagedModelInfo],
    persisted: &[registry::PersistedModelSpec],
) {
    for model in models {
        if !model.arguments.is_empty() {
            continue;
        }
        if let Some(spec) = persisted
            .iter()
            .find(|spec| spec.served_model_name == model.served_model_name)
        {
            model.arguments = spec.arguments.clone();
        }
    }
}

/// Format one attached model as a ready-to-copy `genie attach ... --replace`
/// command so users can tweak flags and re-apply them immediately.
pub fn format_attach_replace_command(model: &ManagedModelInfo) -> String {
    let mut parts = vec![
        "genie".to_string(),
        "attach".to_string(),
        "--served-model-name".to_string(),
        shell_quote_arg(&model.served_model_name),
    ];
    if !model.arguments.is_empty() {
        for arg in &model.arguments {
            if arg != "--replace" {
                parts.push(shell_quote_arg(arg));
            }
        }
    } else if let Some(repo) = model.source.strip_prefix("hf:") {
        parts.push("--model-hf".to_string());
        parts.push(shell_quote_arg(repo));
    } else if !model.source.is_empty() {
        parts.push("--model".to_string());
        parts.push(shell_quote_arg(&model.source));
    }
    parts.push("--replace".to_string());
    parts.join(" ")
}

/// Format copy-pasteable `genie attach ... --replace` commands for all (or one
/// filtered) attached models.
pub fn format_attached_args_report(
    models: &[ManagedModelInfo],
    filter: Option<&str>,
) -> Result<String, String> {
    if let Some(name) = filter {
        let Some(model) = models.iter().find(|m| m.served_model_name == name) else {
            return Err(format!("attached model '{name}' not found"));
        };
        return Ok(format_attach_replace_command(model));
    }
    if models.is_empty() {
        return Ok("(no attached models — run `genie attach`)".to_string());
    }
    Ok(models
        .iter()
        .map(format_attach_replace_command)
        .collect::<Vec<_>>()
        .join("\n"))
}

fn collect_attached_models_for_args(
    control_socket: Option<&Path>,
) -> Result<Vec<ManagedModelInfo>, String> {
    let (sock, _has_live, active_registry) = discover_active_control_socket(control_socket);
    let reg_path = active_registry.unwrap_or_else(registry::default_registry_path);
    if sock.exists() {
        if let Ok(ctrl) = ControlClient::new(sock)
            .with_timeout(Some(STATUS_PROBE_TIMEOUT))
            .status()
        {
            let mut models = ctrl.models;
            if models.iter().any(|m| m.arguments.is_empty()) {
                if let Ok(persisted) = registry::load_persisted_registry(&reg_path) {
                    hydrate_attached_arguments(&mut models, &persisted);
                }
            }
            return Ok(models);
        }
    }
    // When no daemon is reachable, fall back to the persisted attached-model
    // registry so users can still inspect and reuse saved attach commands.
    let persisted = registry::load_persisted_registry(&reg_path)?;
    Ok(persisted
        .into_iter()
        .map(|spec| ManagedModelInfo {
            served_model_name: spec.served_model_name,
            source: String::new(),
            kind: spec.kind,
            state: "sleeping".to_string(),
            active_requests: 0,
            estimated_uma_bytes: 0,
            context: None,
            max_concurrency: 0,
            idle_timeout_secs: None,
            last_active_secs_ago: None,
            last_error: None,
            arguments: spec.arguments,
            agent_metadata: server::control::ModelAgentMetadata {
                kind_verified: spec.kind_verified,
                ..Default::default()
            },
        })
        .collect())
}

/// Run `genie ps` once, print attach `--args` commands, or refresh continuously
/// when `--watch` is set.
pub fn run_status(options: &StatusOptions) -> Result<(), String> {
    if options.show_args {
        let models = collect_attached_models_for_args(options.control_socket.as_deref())?;
        let rendered = format_attached_args_report(&models, options.model_filter.as_deref())?;
        println!("{rendered}");
        return Ok(());
    }
    if !options.watch {
        let is_tty = std::io::stdout().is_terminal();
        let use_color = should_use_color(is_tty);
        let snap = collect_status_with(options.control_socket.as_deref())?;
        let cols = terminal_width_opt().unwrap_or_else(|| {
            natural_status_table_width(&snap.rows)
                .max(natural_attached_table_width(&snap.attached_models))
                .max(DEFAULT_TERMINAL_COLS)
        });
        println!("{}", format_status_report(&snap, cols, use_color, None));
        return Ok(());
    }

    run_watch_loop(options.interval, |use_color, footer| {
        let snap = collect_status_with(options.control_socket.as_deref())?;
        let cols = terminal_width_opt().unwrap_or_else(|| {
            natural_status_table_width(&snap.rows)
                .max(natural_attached_table_width(&snap.attached_models))
                .max(DEFAULT_TERMINAL_COLS)
        });
        Ok(format_status_report(&snap, cols, use_color, Some(footer)))
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_status_args_accepts_watch_and_interval() {
        assert_eq!(parse_status_args(&[]).unwrap(), StatusOptions::default());
        assert_eq!(
            parse_status_args(&[
                "--watch".to_string(),
                "--interval".to_string(),
                "500ms".to_string(),
            ])
            .unwrap(),
            StatusOptions {
                watch: true,
                interval: Duration::from_millis(500),
                control_socket: None,
                show_args: false,
                model_filter: None,
            }
        );
        assert_eq!(
            parse_status_args(&["--args".to_string()]).unwrap(),
            StatusOptions {
                watch: false,
                interval: DEFAULT_WATCH_INTERVAL,
                control_socket: None,
                show_args: true,
                model_filter: None,
            }
        );
        assert_eq!(
            parse_status_args(&["--args".to_string(), "qwen4".to_string()]).unwrap(),
            StatusOptions {
                watch: false,
                interval: DEFAULT_WATCH_INTERVAL,
                control_socket: None,
                show_args: true,
                model_filter: Some("qwen4".to_string()),
            }
        );
        assert!(
            parse_status_args(&["--args".to_string(), "--watch".to_string()])
                .unwrap_err()
                .contains("--args cannot be combined with --watch")
        );
        assert!(parse_status_args(&["qwen4".to_string()])
            .unwrap_err()
            .contains("pass --args"));
        assert!(parse_status_args(&["--interval".to_string(), "50ms".to_string()]).is_err());
        assert!(parse_status_args(&["--bogus".to_string()]).is_err());
    }

    #[test]
    fn format_attach_replace_command_quotes_and_preserves_flags() {
        let model = ManagedModelInfo {
            served_model_name: "qwen4".to_string(),
            source: "hf:gpustack/Qwen4-35B-A3B-MLX-4bit-dynamic".to_string(),
            kind: server::engine::ModelKind::Generation,
            state: "loaded".to_string(),
            active_requests: 0,
            estimated_uma_bytes: 0,
            context: Some(131072),
            max_concurrency: 2,
            idle_timeout_secs: Some(600),
            last_active_secs_ago: None,
            last_error: None,
            arguments: vec![
                "--model-hf".to_string(),
                "gpustack/Qwen4-35B-A3B-MLX-4bit-dynamic".to_string(),
                "--kv-format".to_string(),
                "int8".to_string(),
                "--prefix-cache-salt".to_string(),
                "my salt's value".to_string(),
            ],
            agent_metadata: server::control::ModelAgentMetadata::default(),
        };
        assert_eq!(
            format_attach_replace_command(&model),
            "genie attach --served-model-name qwen4 --model-hf gpustack/Qwen4-35B-A3B-MLX-4bit-dynamic --kv-format int8 --prefix-cache-salt 'my salt'\\''s value' --replace"
        );

        let fallback = ManagedModelInfo {
            arguments: vec![],
            ..model.clone()
        };
        assert_eq!(
            format_attach_replace_command(&fallback),
            "genie attach --served-model-name qwen4 --model-hf gpustack/Qwen4-35B-A3B-MLX-4bit-dynamic --replace"
        );

        assert_eq!(
            format_attached_args_report(std::slice::from_ref(&model), Some("qwen4")).unwrap(),
            format_attach_replace_command(&model)
        );
        assert!(
            format_attached_args_report(std::slice::from_ref(&model), Some("missing")).is_err()
        );
        assert!(format_attached_args_report(&[], None)
            .unwrap()
            .contains("no attached models"));
    }

    #[test]
    fn resolve_active_registry_isolates_launchd_from_foreground_fallback() {
        let plist = Some(PathBuf::from("/tmp/launchd-reg.json"));
        let fg = Some(PathBuf::from("/tmp/fg-reg.json"));

        assert_eq!(
            resolve_active_registry(true, plist.clone(), fg.clone()),
            plist
        );
        assert_eq!(resolve_active_registry(true, None, fg.clone()), None);
        assert_eq!(
            resolve_active_registry(false, plist.clone(), fg.clone()),
            fg
        );
        assert_eq!(resolve_active_registry(false, plist.clone(), None), plist);
    }

    #[test]
    fn parse_ioreg_gpu_telemetry_extracts_apple_silicon_metrics() {
        let sample = r#"
      "PerformanceStatistics" = {"In use system memory (driver)"=0,"Alloc system memory"=7867793408,"Tiler Utilization %"=5,"Renderer Utilization %"=8,"Device Utilization %"=18,"In use system memory"=1976762368}
      "model" = "Apple M5 Max"
      "gpu-core-count" = 40
"#;
        let gpu = parse_ioreg_gpu_telemetry(sample).expect("parses Apple Silicon ioreg");
        assert_eq!(gpu.model.as_deref(), Some("Apple M5 Max"));
        assert_eq!(gpu.core_count, Some(40));
        assert_eq!(gpu.device_util_pct, Some(18));
        assert_eq!(gpu.renderer_util_pct, Some(8));
        assert_eq!(gpu.tiler_util_pct, Some(5));
        assert_eq!(gpu.in_use_bytes, Some(1_976_762_368));
        assert_eq!(gpu.alloc_bytes, Some(7_867_793_408));
    }

    #[test]
    fn parse_ps_output_extracts_rss_cpu_and_command() {
        let sample = " 28513  1000 1048576  142.5  05:12 S+   /opt/homebrew/lib/node_modules/@gpustack/genie/bin/genie-darwin-arm64 serve --model-hf gpustack/Qwen4 --port 8000\n";
        let procs = parse_ps_output(sample);
        assert_eq!(procs.len(), 1);
        assert_eq!(procs[0].pid, 28513);
        assert_eq!(procs[0].ppid, 1000);
        assert_eq!(procs[0].rss_bytes, 1024 * 1024 * 1024);
        assert!((procs[0].cpu_percent - 142.5).abs() < 1e-6);
        assert_eq!(procs[0].elapsed, "05:12");
        assert!(is_genie_serve_command(&procs[0].command));
    }

    #[test]
    fn htop_status_report_renders_meters_and_process_table() {
        let snap = GenieStatusSnapshot {
            rows: vec![ServiceProcessRow {
                pid: Some(96950),
                mode: "launchd".to_string(),
                autostart: true,
                state: "running".to_string(),
                cpu_percent: 45.0,
                rss_bytes: 512 * 1024 * 1024,
                phys_footprint_bytes: None,
                max_lifetime_phys_footprint_bytes: None,
                uptime: "02:15".to_string(),
                endpoint: "http://0.0.0.0:8000".to_string(),
                model: "gpustack/Qwen4-35B-A3B-MLX-4bit-dynamic".to_string(),
            }],
            attached_models: vec![ManagedModelInfo {
                served_model_name: "qwen4".to_string(),
                source: "hf:gpustack/Qwen4-35B-A3B-MLX-4bit-dynamic".to_string(),
                kind: server::engine::ModelKind::Generation,
                state: "loaded".to_string(),
                active_requests: 0,
                estimated_uma_bytes: 24 * 1024 * 1024 * 1024,
                context: Some(65536),
                max_concurrency: 2,
                idle_timeout_secs: Some(600),
                last_active_secs_ago: Some(12),
                last_error: None,
                arguments: vec![],
                agent_metadata: server::control::ModelAgentMetadata::default(),
            }],
            total_rss_bytes: 512 * 1024 * 1024,
            total_phys_footprint_bytes: None,
            total_max_lifetime_phys_footprint_bytes: None,
            total_cpu_percent: 45.0,
            host_cpu_cores: Some(18),
            load_avg: Some("2.10 1.80 1.55".to_string()),
            total_uma_bytes: Some(64 * 1024 * 1024 * 1024),
            gpu: Some(GpuTelemetry {
                model: Some("Apple M5 Max".to_string()),
                core_count: Some(40),
                device_util_pct: Some(50),
                renderer_util_pct: Some(42),
                tiler_util_pct: Some(12),
                in_use_bytes: Some(24 * 1024 * 1024 * 1024),
                alloc_bytes: Some(29 * 1024 * 1024 * 1024),
            }),
            cold_cache: ColdCacheStatus {
                dir: PathBuf::from("/tmp/prefix-cache"),
                exists: true,
                used_bytes: 2 * 1024 * 1024 * 1024,
                quota_bytes: 8 * 1024 * 1024 * 1024,
                disk: DiskSpace::from_avail_total(
                    200 * 1024 * 1024 * 1024,
                    1000 * 1024 * 1024 * 1024,
                ),
                namespace_count: 1,
                file_count: 10,
                chunk_count: 8,
                manifest_count: 2,
            },
        };
        // Wide 120-column window shows every column plus full model name.
        let rendered_wide = format_status_report(&snap, 120, false, None);
        assert!(rendered_wide.contains("CPU  ["));
        assert!(rendered_wide.contains("GPU  ["));
        assert!(rendered_wide.contains("MEM  ["));
        let ssd_line = rendered_wide
            .lines()
            .find(|line| line.contains("SSD  ["))
            .expect("expected SSD meter line in status report");
        assert!(ssd_line.contains("80.0%"), "ssd_line: {ssd_line}");
        assert!(
            ssd_line.contains("800.00G/1000.00G  (cache 2.00G, 2 entries, 8 chunks, 200.00G free)"),
            "ssd_line: {ssd_line}"
        );
        assert!(rendered_wide.contains("PID"));
        assert!(rendered_wide.contains("ENDPOINT"));
        assert!(rendered_wide.contains("AUTO"));
        assert!(rendered_wide.contains("96950"));
        assert!(rendered_wide.contains("gpustack/Qwen4-35B-A3B-MLX-4bit-dynamic"));
        assert!(rendered_wide.contains("2 entries, 8 chunks"));
        assert!(rendered_wide.contains("Prefix cache: /tmp/prefix-cache  •  Tip:"));
        for line in rendered_wide.lines() {
            assert!(
                line.chars().count() <= 120,
                "wide line exceeded 120 cols ({}): {line:?}",
                line.chars().count()
            );
        }

        // Narrow 80-column pane must never wrap AND still keeps the full model name.
        let rendered_narrow = format_status_report(&snap, 80, false, None);
        assert!(
            rendered_narrow.contains("gpustack/Qwen4-35B-A3B-MLX-4bit-dynamic"),
            "narrow ps should drop secondary columns before truncating MODEL:\n{rendered_narrow}"
        );
        for line in rendered_narrow.lines() {
            assert!(
                line.chars().count() <= 80,
                "narrow line exceeded 80 cols ({}): {line:?}",
                line.chars().count()
            );
        }
    }

    #[test]
    fn parse_stty_size_cols_extracts_window_width() {
        assert_eq!(parse_stty_size_cols("42 165\n"), Some(165));
        assert_eq!(parse_stty_size_cols("24 80"), Some(80));
        assert_eq!(parse_stty_size_cols("24 30"), None);
        assert_eq!(parse_stty_size_cols(""), None);
    }

    #[test]
    fn inspect_cold_cache_counts_chunks_and_manifests() {
        let dir = std::env::temp_dir().join(format!(
            "genie-status-cold-test-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        fs::create_dir_all(dir.join("chunks")).unwrap();
        fs::create_dir_all(dir.join("manifests")).unwrap();
        fs::write(dir.join("chunks").join("c1.chunk"), vec![0u8; 4096]).unwrap();
        fs::write(dir.join("manifests").join("m1.q4ck"), vec![0u8; 1024]).unwrap();

        let status = inspect_cold_cache(&dir, 1024 * 1024);
        assert!(status.exists);
        assert_eq!(status.used_bytes, 5120);
        assert_eq!(status.file_count, 2);
        assert_eq!(status.chunk_count, 1);
        assert_eq!(status.manifest_count, 1);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn status_report_displays_decision_model_kind_column() {
        let snap = GenieStatusSnapshot {
            rows: vec![],
            attached_models: vec![ManagedModelInfo {
                served_model_name: "clef-flash".to_string(),
                source: "/tmp/clef-flash".to_string(),
                kind: server::engine::ModelKind::Decision,
                state: "sleeping".to_string(),
                active_requests: 0,
                estimated_uma_bytes: 0,
                context: Some(32768),
                max_concurrency: 4,
                idle_timeout_secs: Some(600),
                last_active_secs_ago: None,
                last_error: None,
                arguments: vec![],
                agent_metadata: server::control::ModelAgentMetadata::default(),
            }],
            total_rss_bytes: 0,
            total_phys_footprint_bytes: None,
            total_max_lifetime_phys_footprint_bytes: None,
            total_cpu_percent: 0.0,
            host_cpu_cores: Some(16),
            load_avg: None,
            total_uma_bytes: Some(64 * 1024 * 1024 * 1024),
            gpu: None,
            cold_cache: ColdCacheStatus {
                dir: PathBuf::from("/tmp/prefix-cache"),
                exists: false,
                used_bytes: 0,
                quota_bytes: DEFAULT_COLD_QUOTA_BYTES,
                disk: None,
                namespace_count: 0,
                file_count: 0,
                chunk_count: 0,
                manifest_count: 0,
            },
        };
        let rendered = format_status_report(&snap, 120, false, None);
        assert!(
            rendered.contains("KIND"),
            "expected KIND header:\n{rendered}"
        );
        assert!(
            rendered.contains("decision"),
            "expected decision kind in attached models table:\n{rendered}"
        );
    }

    fn make_serve_proc(pid: u32, ppid: u32, state: &str) -> ProcessMetrics {
        ProcessMetrics {
            pid,
            ppid,
            rss_bytes: 1024,
            cpu_percent: 0.0,
            elapsed: "00:05".to_string(),
            state: state.to_string(),
            command: "/opt/homebrew/bin/genie-darwin-arm64 serve".to_string(),
        }
    }

    #[test]
    fn live_process_state_filters_zombies_and_exiting_processes() {
        for dead in ["Z", "ZN", "Z+", "SE", "RE", ""] {
            assert!(
                !is_live_process_state(dead),
                "expected state {dead:?} to be treated as non-live"
            );
        }
        for live in ["S", "S+", "Ss", "SN", "R", "R+", "U", "I"] {
            assert!(
                is_live_process_state(live),
                "expected state {live:?} to be treated as live"
            );
        }
        assert_eq!(classify_kill_output(true, ""), SignalOutcome::Signaled);
        assert_eq!(
            classify_kill_output(false, "kill: 15730: No such process"),
            SignalOutcome::NoSuchProcess
        );
        assert_eq!(
            classify_kill_output(false, "kill: 15730: Operation not permitted"),
            SignalOutcome::Failed
        );
    }

    #[test]
    fn stop_standalone_skips_zombies_and_does_not_count_already_exited_pids() {
        // 4 processes seen in initial ps snapshot: 2 zombies (filtered out immediately)
        // and 2 exiting races that return NoSuchProcess when signaled.
        let mut snapshots = vec![
            vec![
                make_serve_proc(15730, 1, "S"),
                make_serve_proc(66622, 1, "S"),
                make_serve_proc(73092, 1, "Z"),
                make_serve_proc(93989, 1, "SE"),
            ],
            vec![make_serve_proc(73092, 1, "Z")],
        ]
        .into_iter();
        let mut signaled = Vec::new();
        let stopped = stop_standalone_serve_processes_with(
            99999,
            || snapshots.next().unwrap_or_default(),
            |pid| {
                signaled.push(pid);
                (
                    SignalOutcome::NoSuchProcess,
                    format!("kill: {pid}: No such process"),
                )
            },
            Duration::from_millis(50),
            Duration::ZERO,
        )
        .expect("already-exited processes must not fail stop");

        assert_eq!(signaled, vec![15730, 66622]);
        assert_eq!(
            stopped, 0,
            "processes that were already gone must not be counted as stopped"
        );
    }

    #[test]
    fn stop_standalone_counts_live_root_and_handles_orphaned_worker_and_timeout() {
        // 1. Live supervisor root + worker child: signaling root stops both and counts 1.
        let mut snapshots = vec![
            vec![
                make_serve_proc(46396, 1, "S"),
                make_serve_proc(46406, 46396, "S"),
            ],
            vec![],
        ]
        .into_iter();
        let mut signaled = Vec::new();
        let stopped = stop_standalone_serve_processes_with(
            99999,
            || snapshots.next().unwrap_or_default(),
            |pid| {
                signaled.push(pid);
                (SignalOutcome::Signaled, String::new())
            },
            Duration::from_millis(50),
            Duration::ZERO,
        )
        .unwrap();
        assert_eq!(signaled, vec![46396]);
        assert_eq!(stopped, 1);

        // 2. Root vanished before SIGTERM, orphaned child still live -> child gets signaled & counted.
        let mut orphan_snapshots = vec![
            vec![make_serve_proc(100, 1, "S"), make_serve_proc(101, 100, "S")],
            vec![make_serve_proc(101, 100, "S")],
            vec![],
        ]
        .into_iter();
        let mut orphan_signaled = Vec::new();
        let orphan_stopped = stop_standalone_serve_processes_with(
            99999,
            || orphan_snapshots.next().unwrap_or_default(),
            |pid| {
                orphan_signaled.push(pid);
                if pid == 100 {
                    (SignalOutcome::NoSuchProcess, "No such process".to_string())
                } else {
                    (SignalOutcome::Signaled, String::new())
                }
            },
            Duration::from_millis(50),
            Duration::ZERO,
        )
        .unwrap();
        assert_eq!(orphan_signaled, vec![100, 101]);
        assert_eq!(orphan_stopped, 1);

        // 3. Process refuses to exit -> returns timeout error naming remaining pid.
        let err = stop_standalone_serve_processes_with(
            99999,
            || vec![make_serve_proc(5555, 1, "S")],
            |_| (SignalOutcome::Signaled, String::new()),
            Duration::from_millis(10),
            Duration::from_millis(5),
        )
        .unwrap_err();
        assert!(
            err.contains("5555"),
            "expected remaining pid in error: {err}"
        );
    }

    #[test]
    fn aggregate_process_footprint_sums_supervisor_and_worker_without_double_counting() {
        let query = |pid: u32| match pid {
            100 => Some(metal::os::ProcessMemoryFootprint {
                phys_footprint_bytes: 20 << 20,
                max_lifetime_phys_footprint_bytes: 25 << 20,
                ..Default::default()
            }),
            101 => Some(metal::os::ProcessMemoryFootprint {
                phys_footprint_bytes: 18 << 30,
                max_lifetime_phys_footprint_bytes: 20 << 30,
                ..Default::default()
            }),
            _ => None,
        };
        let (foot, peak) = aggregate_process_footprint_with(&[100, 101, 100], query);
        assert_eq!(foot, Some((20 << 20) + (18 << 30)));
        assert_eq!(peak, Some((25 << 20) + (20 << 30)));

        // All queries failing -> (None, None) for clean RSS fallback.
        assert_eq!(
            aggregate_process_footprint_with(&[999], query),
            (None, None)
        );
        // Empty PID list -> (None, None).
        assert_eq!(aggregate_process_footprint_with(&[], query), (None, None));
        // Partial failure (supervisor succeeds, worker returns None) -> (None, None)
        // so a missing worker's multi-GiB footprint is never silently omitted.
        assert_eq!(
            aggregate_process_footprint_with(&[100, 999], query),
            (None, None)
        );
    }

    #[test]
    fn aggregate_total_footprints_and_foot_column_avoid_mixing_metrics() {
        const GIB: u64 = 1024 * 1024 * 1024;
        let running_with_foot = ServiceProcessRow {
            pid: Some(1001),
            mode: "launchd".to_string(),
            autostart: true,
            state: "running".to_string(),
            cpu_percent: 10.0,
            rss_bytes: 2 * GIB,
            phys_footprint_bytes: Some(18 * GIB),
            max_lifetime_phys_footprint_bytes: Some(20 * GIB),
            uptime: "01:00".to_string(),
            endpoint: "http://0.0.0.0:8000".to_string(),
            model: "model-a".to_string(),
        };
        let stopped_placeholder = ServiceProcessRow {
            pid: None,
            mode: "launchd".to_string(),
            autostart: false,
            state: "stopped".to_string(),
            cpu_percent: 0.0,
            rss_bytes: 0,
            phys_footprint_bytes: None,
            max_lifetime_phys_footprint_bytes: None,
            uptime: "-".to_string(),
            endpoint: "http://0.0.0.0:8001".to_string(),
            model: "model-stopped".to_string(),
        };
        let running_without_foot = ServiceProcessRow {
            pid: Some(2002),
            mode: "foreground".to_string(),
            autostart: false,
            state: "running".to_string(),
            cpu_percent: 5.0,
            rss_bytes: 7 * GIB,
            phys_footprint_bytes: None,
            max_lifetime_phys_footprint_bytes: None,
            uptime: "00:30".to_string(),
            endpoint: "http://0.0.0.0:8002".to_string(),
            model: "model-no-foot".to_string(),
        };

        // (a) Running row with footprint + stopped placeholder row:
        // stopped row does not disqualify totals, and renders "-" under FOOT.
        let rows_with_stopped = vec![running_with_foot.clone(), stopped_placeholder];
        let (tot_foot, tot_peak) = aggregate_total_footprints(&rows_with_stopped);
        assert_eq!(tot_foot, Some(18 * GIB));
        assert_eq!(tot_peak, Some(20 * GIB));
        let layout_a = plan_status_table_layout(&rows_with_stopped, 120);
        assert_eq!(layout_a.mem_col, MemColumn::Foot);
        let stopped_line = render_status_row(&rows_with_stopped[1], &layout_a, false);
        assert!(
            !stopped_line.contains("0B"),
            "stopped row under FOOT must render '-', not 0B: {stopped_line}"
        );
        assert!(stopped_line.contains(" - "), "stopped_line: {stopped_line}");

        // (b) Two running rows where one lacks footprint:
        // total falls back to None (MEM meter uses RSS), and FOOT column renders "-"
        // rather than silently showing 7.00G RSS under a FOOT header.
        let rows_partial = vec![running_with_foot, running_without_foot];
        assert_eq!(aggregate_total_footprints(&rows_partial), (None, None));
        let layout_b = plan_status_table_layout(&rows_partial, 120);
        assert_eq!(layout_b.mem_col, MemColumn::Foot);
        let missing_line = render_status_row(&rows_partial[1], &layout_b, false);
        assert!(
            !missing_line.contains("7.00G"),
            "missing footprint row under FOOT must not print RSS bytes: {missing_line}"
        );
        assert!(missing_line.contains(" - "), "missing_line: {missing_line}");

        // (c) Stopped-only rows -> (None, None).
        assert_eq!(
            aggregate_total_footprints(&rows_with_stopped[1..]),
            (None, None)
        );
    }

    #[test]
    fn status_report_renders_footprint_column_and_three_mem_meter_tiers() {
        const GIB: u64 = 1024 * 1024 * 1024;
        let snap = GenieStatusSnapshot {
            rows: vec![ServiceProcessRow {
                pid: Some(4242),
                mode: "foreground".to_string(),
                autostart: false,
                state: "running".to_string(),
                cpu_percent: 12.5,
                rss_bytes: 2 * GIB,
                phys_footprint_bytes: Some(18 * GIB),
                max_lifetime_phys_footprint_bytes: Some(21 * GIB),
                uptime: "01:05".to_string(),
                endpoint: "http://0.0.0.0:8000".to_string(),
                model: "gpustack/Swift-Qwen4-35B-A3B".to_string(),
            }],
            attached_models: vec![],
            total_rss_bytes: 2 * GIB,
            total_phys_footprint_bytes: Some(18 * GIB),
            total_max_lifetime_phys_footprint_bytes: Some(21 * GIB),
            total_cpu_percent: 12.5,
            host_cpu_cores: Some(16),
            load_avg: Some("1.20 1.10 1.00".to_string()),
            total_uma_bytes: Some(64 * GIB),
            gpu: Some(GpuTelemetry {
                model: Some("Apple M5 Max".to_string()),
                core_count: Some(40),
                device_util_pct: Some(25),
                renderer_util_pct: Some(20),
                tiler_util_pct: Some(5),
                in_use_bytes: Some(24 * GIB),
                alloc_bytes: Some(28 * GIB),
            }),
            cold_cache: ColdCacheStatus {
                dir: PathBuf::from("/tmp/prefix-cache"),
                exists: false,
                used_bytes: 0,
                quota_bytes: DEFAULT_COLD_QUOTA_BYTES,
                disk: None,
                namespace_count: 0,
                file_count: 0,
                chunk_count: 0,
                manifest_count: 0,
            },
        };

        // Tier 1: cols >= 108 -> Footprint, Peak, sys GPU, RSS + FOOT header.
        let wide = format_status_report(&snap, 120, false, None);
        let mem_wide = wide.lines().find(|l| l.contains("MEM  [")).unwrap();
        assert!(
            mem_wide.contains("Footprint 18.00G, Peak 21.00G, sys GPU 24.00G, RSS 2.00G"),
            "wide MEM line: {mem_wide}"
        );
        assert!(wide.contains("FOOT"), "expected FOOT column:\n{wide}");
        assert!(wide.contains("18.00G"), "expected row footprint:\n{wide}");

        // Tier 2: 80 <= cols < 108 -> Foot, sys GPU + FOOT header.
        let mid = format_status_report(&snap, 92, false, None);
        let mem_mid = mid.lines().find(|l| l.contains("MEM  [")).unwrap();
        assert!(
            mem_mid.contains("Foot 18.00G, sys GPU 24.00G"),
            "mid MEM line: {mem_mid}"
        );
        assert!(mid.contains("FOOT"), "expected FOOT column:\n{mid}");

        // Tier 3: cols < 80 -> compact Foot + FOOT header, never wraps.
        let narrow = format_status_report(&snap, 72, false, None);
        let mem_narrow = narrow.lines().find(|l| l.contains("MEM  [")).unwrap();
        assert!(
            mem_narrow.contains("(Foot 18.00G)"),
            "narrow MEM line: {mem_narrow}"
        );
        for line in narrow.lines() {
            assert!(
                line.chars().count() <= 72,
                "narrow line exceeded 72 cols: {line:?}"
            );
        }

        // Mocked / RSS fallback (phys_footprint_bytes == None) keeps RSS header & sys GPU label.
        let mut fallback = snap;
        fallback.rows[0].phys_footprint_bytes = None;
        fallback.rows[0].max_lifetime_phys_footprint_bytes = None;
        fallback.total_phys_footprint_bytes = None;
        fallback.total_max_lifetime_phys_footprint_bytes = None;
        let fb_wide = format_status_report(&fallback, 120, false, None);
        let mem_fb = fb_wide.lines().find(|l| l.contains("MEM  [")).unwrap();
        assert!(mem_fb.contains("sys GPU 24.00G"), "fb MEM line: {mem_fb}");
        assert!(mem_fb.contains("RSS 2.00G"), "fb MEM line: {mem_fb}");
        assert!(
            fb_wide
                .lines()
                .any(|l| l.contains("PID") && l.contains("RSS") && !l.contains("FOOT")),
            "expected RSS column fallback:\n{fb_wide}"
        );
    }
}
