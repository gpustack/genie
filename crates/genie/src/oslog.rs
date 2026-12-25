//! Apple Unified Logging (`os_log`) bridge and structured log filtering for
//! `genie serve`, `genie start`, and `genie logs`.
//!
//! All Genie crates emit structured stderr lines in the canonical format:
//! `[LEVEL] [domain] [model=<name>] <message>`.
//!
//! The supervisor parses each structured header once, routes the event to the
//! matching Apple Unified Logging category under subsystem `ai.gpustack.genie`
//! (`server`, `scheduler`, `hub`, `engine`, `cache`, `speculative`, `metal`),
//! and drops events above the configured `--log-level`.
//!
//! `genie logs` queries `/usr/bin/log` with `--style ndjson`, applies
//! `--level`, `--domain`, and `--model` filters, and renders aligned output:
//! `YYYY-MM-DD HH:MM:SS.mmm [LEVEL] [domain] [model=<name>] <message>`.

use std::ffi::{c_char, c_void, CString};
use std::io::{BufRead, BufReader, IsTerminal, Write};
use std::process::{Command, Stdio};
use std::sync::Arc;
use std::thread;

pub use metal::log::{parse_structured_line, LogDomain, LogLevel, LOG_LEVEL_ENV};

use crate::launchd::DEFAULT_LAUNCHD_LABEL;

/// Environment variable selecting the log sink (`oslog` when managed by `genie start`).
pub const LOG_SINK_ENV: &str = "GENIE_LOG_SINK";

/// Log sink value that activates Apple Unified Logging forwarding.
pub const LOG_SINK_OSLOG: &str = "oslog";

/// Internal guard environment variable set on the supervised child so it does
/// not re-enter the supervisor loop.
pub const LOG_FORWARDED_ENV: &str = "GENIE_LOG_FORWARDED";

/// Apple Unified Logging subsystem owned by Genie.
pub const OSLOG_SUBSYSTEM: &str = DEFAULT_LAUNCHD_LABEL;

/// Fallback Apple Unified Logging category for unstructured/legacy lines.
pub const OSLOG_FALLBACK_CATEGORY: &str = "serve";

/// Default history window for `genie logs` when `--last` is omitted.
pub const DEFAULT_LOGS_LAST: &str = "1h";

/// `OS_LOG_TYPE_DEFAULT` (persisted by Apple Unified Logging so `log show` retains it).
const OS_LOG_LEVEL_DEFAULT: u8 = 0;
/// `OS_LOG_TYPE_DEBUG` (in-memory unless host enables debug persistence).
const OS_LOG_LEVEL_DEBUG: u8 = 2;
/// `OS_LOG_TYPE_ERROR` (persisted by Apple Unified Logging).
const OS_LOG_LEVEL_ERROR: u8 = 16;

/// Map a Genie [`LogLevel`] to Apple Unified Logging `os_log_type_t`.
///
/// Both `Info` and `Warn` map to `OS_LOG_TYPE_DEFAULT` (`0`) so macOS persists
/// them on disk for `genie logs --last ...` queries without requiring
/// system-wide `sudo log config` overrides.
pub fn os_log_type(level: LogLevel) -> u8 {
    match level {
        LogLevel::Error => OS_LOG_LEVEL_ERROR,
        LogLevel::Warn | LogLevel::Info => OS_LOG_LEVEL_DEFAULT,
        LogLevel::Debug => OS_LOG_LEVEL_DEBUG,
    }
}

/// Apply `level` to both `metal::log` and `server::log` in-process thresholds.
pub fn apply_process_log_level(level: LogLevel) {
    metal::log::set_max_level(level);
    let server_level = match level {
        LogLevel::Error => server::log::ServerLogLevel::Error,
        LogLevel::Warn => server::log::ServerLogLevel::Warn,
        LogLevel::Info => server::log::ServerLogLevel::Info,
        LogLevel::Debug => server::log::ServerLogLevel::Debug,
    };
    server::log::set_max_level(server_level);
}

/// Resolve the configured server log level from CLI arguments (`--log-level`)
/// and environment (`GENIE_LOG_LEVEL`), defaulting to `LogLevel::Info`.
pub fn resolve_serve_log_level(
    serve_args: &[String],
    env: impl Fn(&str) -> Option<String>,
) -> Result<LogLevel, String> {
    let mut level = match env(LOG_LEVEL_ENV) {
        Some(raw) if !raw.trim().is_empty() => LogLevel::parse(&raw)?,
        _ => LogLevel::Info,
    };
    let mut index = 0usize;
    while index < serve_args.len() {
        let arg = serve_args[index].as_str();
        if arg == "--log-level" {
            let val = serve_args.get(index + 1).ok_or_else(|| {
                "--log-level needs a value (error, warn, info, debug)".to_string()
            })?;
            level = LogLevel::parse(val)?;
            index += 2;
            continue;
        }
        if let Some(val) = arg.strip_prefix("--log-level=") {
            level = LogLevel::parse(val)?;
        }
        index += 1;
    }
    Ok(level)
}

/// Parsed CLI options for `genie logs`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LogsOptions {
    pub follow: bool,
    pub last: Option<String>,
    pub level: LogLevel,
    pub domains: Vec<LogDomain>,
    pub models: Vec<String>,
}

fn push_csv_domains(raw: &str, out: &mut Vec<LogDomain>) -> Result<(), String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err("--domain must not be empty".to_string());
    }
    for part in trimmed.split(',') {
        let domain = LogDomain::parse(part)?;
        if !out.contains(&domain) {
            out.push(domain);
        }
    }
    Ok(())
}

fn push_csv_models(raw: &str, out: &mut Vec<String>) -> Result<(), String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err("--model must not be empty".to_string());
    }
    for part in trimmed.split(',') {
        let m = part.trim();
        if m.is_empty() {
            return Err("--model must not contain empty items".to_string());
        }
        if !out.iter().any(|prev| prev.eq_ignore_ascii_case(m)) {
            out.push(m.to_string());
        }
    }
    Ok(())
}

/// Parse `genie logs [-f|--follow] [--last <duration>] [--level <level>] [--domain <d1,d2>] [--model <m1,m2>]`.
pub fn parse_logs_args(arguments: &[String]) -> Result<LogsOptions, String> {
    let mut follow = false;
    let mut last: Option<String> = None;
    let mut level = LogLevel::Info;
    let mut domains = Vec::new();
    let mut models = Vec::new();
    let mut index = 0usize;
    while index < arguments.len() {
        let arg = arguments[index].as_str();
        if let Some(val) = arg.strip_prefix("--level=") {
            level = LogLevel::parse(val)?;
            index += 1;
            continue;
        }
        if let Some(val) = arg.strip_prefix("--last=") {
            let trimmed = val.trim();
            if trimmed.is_empty() {
                return Err("--last must not be empty".to_string());
            }
            last = Some(trimmed.to_string());
            index += 1;
            continue;
        }
        if let Some(val) = arg.strip_prefix("--domain=") {
            push_csv_domains(val, &mut domains)?;
            index += 1;
            continue;
        }
        if let Some(val) = arg.strip_prefix("--model=") {
            push_csv_models(val, &mut models)?;
            index += 1;
            continue;
        }
        match arg {
            "-f" | "--follow" => {
                follow = true;
                index += 1;
            }
            "--last" => {
                let value = arguments
                    .get(index + 1)
                    .ok_or_else(|| "--last needs a duration (for example 15m, 1h, 2d)".to_string())?
                    .trim()
                    .to_string();
                if value.is_empty() {
                    return Err("--last must not be empty".to_string());
                }
                last = Some(value);
                index += 2;
            }
            "--level" => {
                let value = arguments.get(index + 1).ok_or_else(|| {
                    "--level needs a value (error, warn, info, debug)".to_string()
                })?;
                level = LogLevel::parse(value)?;
                index += 2;
            }
            "-d" | "--domain" => {
                let value = arguments.get(index + 1).ok_or_else(|| {
                    "--domain needs a domain name (server, scheduler, hub, engine, cache, speculative, metal)".to_string()
                })?;
                push_csv_domains(value, &mut domains)?;
                index += 2;
            }
            "-m" | "--model" => {
                let value = arguments
                    .get(index + 1)
                    .ok_or_else(|| "--model needs a model name".to_string())?;
                push_csv_models(value, &mut models)?;
                index += 2;
            }
            other => {
                return Err(format!(
                    "unknown option '{other}' for `genie logs` (supported: -f/--follow, --last <duration>, --level <level>, -d/--domain <domain>, -m/--model <model>)"
                ));
            }
        }
    }
    Ok(LogsOptions {
        follow,
        last,
        level,
        domains,
        models,
    })
}

/// Predicate string passed to `/usr/bin/log show` and `/usr/bin/log stream`.
pub fn unified_log_predicate(subsystem: &str, options: &LogsOptions) -> String {
    let mut parts = vec![format!("subsystem == \"{subsystem}\"")];
    if options.level == LogLevel::Error {
        parts.push("messageType >= 16".to_string());
    }
    if !options.domains.is_empty() {
        let cat_clauses: Vec<String> = options
            .domains
            .iter()
            .map(|d| format!("category == \"{}\"", d.as_str()))
            .collect();
        if cat_clauses.len() == 1 {
            parts.push(cat_clauses[0].clone());
        } else {
            parts.push(format!("({})", cat_clauses.join(" || ")));
        }
    }
    parts.join(" && ")
}

/// Build `/usr/bin/log` argument lists for `genie logs` using `--style ndjson`.
pub fn build_log_commands(options: &LogsOptions, subsystem: &str) -> Vec<Vec<String>> {
    let predicate = unified_log_predicate(subsystem, options);
    let mut commands = Vec::new();
    if !options.follow || options.last.is_some() {
        let window = options
            .last
            .clone()
            .unwrap_or_else(|| DEFAULT_LOGS_LAST.to_string());
        let mut cmd = vec![
            "show".to_string(),
            "--style".to_string(),
            "ndjson".to_string(),
            "--predicate".to_string(),
            predicate.clone(),
        ];
        match options.level {
            LogLevel::Info => cmd.push("--info".to_string()),
            LogLevel::Debug => {
                cmd.push("--info".to_string());
                cmd.push("--debug".to_string());
            }
            LogLevel::Error | LogLevel::Warn => {}
        }
        cmd.push("--last".to_string());
        cmd.push(window);
        commands.push(cmd);
    }
    if options.follow {
        let mut cmd = vec![
            "stream".to_string(),
            "--style".to_string(),
            "ndjson".to_string(),
            "--predicate".to_string(),
            predicate,
        ];
        match options.level {
            LogLevel::Info => {
                cmd.push("--level".to_string());
                cmd.push("info".to_string());
            }
            LogLevel::Debug => {
                cmd.push("--level".to_string());
                cmd.push("debug".to_string());
            }
            LogLevel::Error | LogLevel::Warn => {}
        }
        commands.push(cmd);
    }
    commands
}

/// Trim an Apple Unified Logging timestamp such as
/// `"2026-12-04 13:35:46.470813+0800"` down to millisecond precision
/// (`"2026-12-04 13:35:46.470"`).
fn format_timestamp_ms(raw: &str) -> &str {
    if raw.len() >= 23 && raw.as_bytes().get(19) == Some(&b'.') {
        &raw[..23]
    } else {
        raw
    }
}

fn model_matches_filter(model: Option<&str>, filters: &[String]) -> bool {
    if filters.is_empty() {
        return true;
    }
    let Some(model_name) = model else {
        return false;
    };
    let lower = model_name.to_ascii_lowercase();
    filters.iter().any(|f| {
        let fl = f.to_ascii_lowercase();
        lower == fl
            || lower.starts_with(&format!("{fl}_"))
            || lower.starts_with(&format!("{fl}/"))
            || lower.starts_with(&format!("{fl}-"))
    })
}

/// Format an aligned display line for a structured event:
/// `YYYY-MM-DD HH:MM:SS.mmm [LEVEL] [domain]      [model=<m>] <msg>`.
fn format_aligned_structured(
    ts: &str,
    level: LogLevel,
    domain: LogDomain,
    model: Option<&str>,
    message: &str,
) -> String {
    let level_col = format!("[{}]", level.tag());
    let domain_col = format!("[{}]", domain.as_str());
    let domain_w = LogDomain::MAX_NAME_LEN + 2;
    match model {
        Some(m) if !message.is_empty() => {
            format!("{ts} {level_col:<7} {domain_col:<domain_w$} model={m} {message}")
        }
        Some(m) => format!("{ts} {level_col:<7} {domain_col:<domain_w$} model={m}"),
        None => format!("{ts} {level_col:<7} {domain_col:<domain_w$} {message}"),
    }
}

/// Parse one NDJSON line emitted by `/usr/bin/log --style ndjson`, filter by
/// `options` (`level`, `domains`, `models`), and format it as Genie's aligned
/// log line.
///
/// Non-JSON banner lines and summary sentinel objects return `None`.
pub fn format_ndjson_line(raw_line: &str, options: &LogsOptions) -> Option<String> {
    let trimmed = raw_line.trim();
    if !trimmed.starts_with('{') {
        return None;
    }
    let value: serde_json::Value = serde_json::from_str(trimmed).ok()?;
    let message = value.get("eventMessage")?.as_str()?;
    let timestamp = value.get("timestamp")?.as_str().unwrap_or("");
    let message_type = value
        .get("messageType")
        .and_then(serde_json::Value::as_str)
        .unwrap_or("Default");
    let category = value
        .get("category")
        .and_then(serde_json::Value::as_str)
        .unwrap_or("");
    let ts = format_timestamp_ms(timestamp);

    if let Some(parsed) = parse_structured_line(message) {
        if !options.level.allows(parsed.level) {
            return None;
        }
        if !options.domains.is_empty() && !options.domains.contains(&parsed.domain) {
            return None;
        }
        if !model_matches_filter(parsed.model, &options.models) {
            return None;
        }
        return Some(format_aligned_structured(
            ts,
            parsed.level,
            parsed.domain,
            parsed.model,
            parsed.message,
        ));
    }

    // Legacy / unstructured line fallback (e.g. panic backtraces or pre-upgrade log history).
    let event_level = match message_type {
        "Fault" | "Error" => LogLevel::Error,
        "Debug" => LogLevel::Debug,
        _ => classify_line_level(message),
    };
    if !options.level.allows(event_level) {
        return None;
    }
    let cat_domain = LogDomain::parse(category).ok();
    if !options.domains.is_empty() && !cat_domain.is_some_and(|d| options.domains.contains(&d)) {
        return None;
    }
    if !options.models.is_empty() {
        return None;
    }
    let level_col = format!("[{}]", event_level.tag());
    Some(format!("{ts} {level_col:<7} {message}"))
}

/// Whether a formatted `genie logs` line is an incremental download progress bar
/// that should update in-place when streaming to an interactive terminal (`genie logs -f`).
pub fn is_download_progress_line(formatted: &str) -> bool {
    (formatted.contains("[hub]") || formatted.contains("genie: downloading "))
        && formatted.contains("downloading ")
        && formatted.contains('|')
}

/// Default lookback window when `genie logs -f` starts without an explicit `--last`
/// so the user immediately sees recent startup / download progress before streaming.
const DEFAULT_FOLLOW_TAIL_WINDOW: &str = "5m";

/// Maximum number of recent historical lines printed before entering live `-f` stream
/// when `--last` was not explicitly requested.
const DEFAULT_FOLLOW_TAIL_LINES: usize = 20;

/// Execute `genie logs` against macOS Apple Unified Logging (`/usr/bin/log`),
/// parsing NDJSON events into clean Genie-formatted output.
pub fn run_logs(options: &LogsOptions) -> Result<(), String> {
    if !cfg!(target_os = "macos") {
        return Err("Apple Unified Logging (`genie logs`) is only supported on macOS".to_string());
    }
    let in_place_progress = options.follow && std::io::stdout().is_terminal();
    let mut progress_active = false;

    if options.follow && options.last.is_none() {
        let tail_opts = LogsOptions {
            follow: false,
            last: Some(DEFAULT_FOLLOW_TAIL_WINDOW.to_string()),
            level: options.level,
            domains: options.domains.clone(),
            models: options.models.clone(),
        };
        if let Some(show_args) = build_log_commands(&tail_opts, OSLOG_SUBSYSTEM)
            .into_iter()
            .next()
        {
            if let Ok(output) = Command::new("/usr/bin/log").args(&show_args).output() {
                if output.status.success() {
                    let mut recent: Vec<String> = Vec::new();
                    for line in String::from_utf8_lossy(&output.stdout).lines() {
                        if let Some(formatted) = format_ndjson_line(line, options) {
                            if is_download_progress_line(&formatted)
                                && recent
                                    .last()
                                    .is_some_and(|prev| is_download_progress_line(prev))
                            {
                                *recent.last_mut().expect("checked non-empty") = formatted;
                            } else {
                                recent.push(formatted);
                            }
                        }
                    }
                    let start = recent.len().saturating_sub(DEFAULT_FOLLOW_TAIL_LINES);
                    let mut out = std::io::stdout().lock();
                    for line in &recent[start..] {
                        if in_place_progress && is_download_progress_line(line) {
                            progress_active = true;
                            let _ = write!(out, "\r\x1b[2K{line}");
                        } else {
                            if progress_active {
                                let _ = writeln!(out);
                                progress_active = false;
                            }
                            let _ = writeln!(out, "{line}");
                        }
                    }
                    let _ = out.flush();
                }
            }
        }
    }

    for args in build_log_commands(options, OSLOG_SUBSYSTEM) {
        let mut child = Command::new("/usr/bin/log")
            .args(&args)
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn()
            .map_err(|err| format!("failed to execute /usr/bin/log: {err}"))?;

        if let Some(stdout) = child.stdout.take() {
            let reader = BufReader::new(stdout);
            let mut out = std::io::stdout().lock();
            for line in reader.lines().map_while(Result::ok) {
                if let Some(formatted) = format_ndjson_line(&line, options) {
                    let write_res = if in_place_progress && is_download_progress_line(&formatted) {
                        progress_active = true;
                        write!(out, "\r\x1b[2K{formatted}")
                    } else {
                        if progress_active {
                            let _ = writeln!(out);
                            progress_active = false;
                        }
                        writeln!(out, "{formatted}")
                    };
                    if write_res.is_err() || out.flush().is_err() {
                        let _ = child.kill();
                        let _ = child.wait();
                        return Ok(());
                    }
                }
            }
            if progress_active {
                let _ = writeln!(out);
                let _ = out.flush();
                progress_active = false;
            }
        }

        let status = child
            .wait()
            .map_err(|err| format!("failed while waiting for /usr/bin/log: {err}"))?;
        if !status.success() {
            if options.follow && status.code().is_none() {
                return Ok(());
            }
            return Err(format!("/usr/bin/log exited with status {status}"));
        }
    }
    Ok(())
}

/// Log supervision mode selected for `genie serve`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ServeLogSupervision {
    /// Run `genie serve` directly without spawning a log-forwarding supervisor.
    None,
    /// `launchd` background mode (`GENIE_LOG_SINK=oslog`): forward accepted lines
    /// to Apple Unified Logging and mirror only error lines to `stderr` (`genie.err.log`).
    LaunchdOslog,
    /// Foreground `genie serve` mode: mirror accepted stdout/stderr to the caller's
    /// terminal AND forward them to Apple Unified Logging so `genie logs -f`
    /// observes both `genie start` and `genie serve`.
    ForegroundTee,
}

/// Determine how `genie serve` should wire Apple Unified Logging supervision.
pub fn resolve_serve_log_supervision(env: impl Fn(&str) -> Option<String>) -> ServeLogSupervision {
    if !cfg!(target_os = "macos") {
        return ServeLogSupervision::None;
    }
    let already_forwarded = env(LOG_FORWARDED_ENV)
        .map(|v| v.trim() == "1")
        .unwrap_or(false);
    if already_forwarded {
        return ServeLogSupervision::None;
    }
    match env(LOG_SINK_ENV)
        .as_deref()
        .map(|v| v.trim().to_ascii_lowercase())
        .as_deref()
    {
        Some("oslog") => ServeLogSupervision::LaunchdOslog,
        Some("stderr" | "none" | "off") => ServeLogSupervision::None,
        _ => ServeLogSupervision::ForegroundTee,
    }
}

/// Classify a log line into `(LogLevel, Option<LogDomain>)`.
///
/// Structured `[LEVEL] [domain] ...` lines are parsed directly without any
/// heuristic keyword matching; unstructured lines (such as raw Rust panics)
/// fall back to minimal crash/level detection.
pub fn classify_line(line: &str) -> (LogLevel, Option<LogDomain>) {
    if let Some(parsed) = parse_structured_line(line) {
        return (parsed.level, Some(parsed.domain));
    }
    (classify_line_level(line), None)
}

/// Classify an unstructured or legacy log line into a [`LogLevel`].
pub fn classify_line_level(line: &str) -> LogLevel {
    if let Some(parsed) = parse_structured_line(line) {
        return parsed.level;
    }
    let trimmed = line.trim_start();
    if trimmed.starts_with("[ERROR]") {
        return LogLevel::Error;
    }
    if trimmed.starts_with("[WARN]") {
        return LogLevel::Warn;
    }
    if trimmed.starts_with("[DEBUG]") {
        return LogLevel::Debug;
    }
    if trimmed.starts_with("[INFO]") {
        return LogLevel::Info;
    }
    let lower = trimmed.to_ascii_lowercase();
    if lower.contains("panicked at") || lower.contains("fatal") || lower.contains("error:") {
        LogLevel::Error
    } else if lower.contains("warning:") || lower.contains("warn:") {
        LogLevel::Warn
    } else {
        LogLevel::Info
    }
}

/// Whether a classified log level should also be mirrored to `StandardErrorPath`
/// (`genie.err.log`).
pub fn should_mirror_to_error_log(level: u8) -> bool {
    level == OS_LOG_LEVEL_ERROR
}

/// Sanitize a log line into a valid NUL-free C string for `os_log`.
fn sanitize_c_message(line: &str) -> CString {
    if !line.as_bytes().contains(&0) {
        if let Ok(c) = CString::new(line) {
            return c;
        }
    }
    let cleaned: String = line
        .chars()
        .map(|ch| if ch == '\0' { ' ' } else { ch })
        .collect();
    CString::new(cleaned).unwrap_or_else(|_| CString::new("<unprintable>").expect("static cstr"))
}

#[cfg(target_os = "macos")]
#[allow(unsafe_code)]
mod sys {
    use super::*;

    extern "C" {
        fn genie_os_log_create(subsystem: *const c_char, category: *const c_char) -> *mut c_void;
        fn genie_os_log_emit(log: *mut c_void, level: u8, message: *const c_char);
    }

    pub struct OsLogger {
        handle: *mut c_void,
    }

    unsafe impl Send for OsLogger {}
    unsafe impl Sync for OsLogger {}

    impl OsLogger {
        pub fn new(subsystem: &str, category: &str) -> Self {
            let sub = sanitize_c_message(subsystem);
            let cat = sanitize_c_message(category);
            let handle = unsafe { genie_os_log_create(sub.as_ptr(), cat.as_ptr()) };
            Self { handle }
        }

        pub fn emit(&self, level: u8, line: &str) {
            let msg = sanitize_c_message(line);
            unsafe {
                genie_os_log_emit(self.handle, level, msg.as_ptr());
            }
        }
    }
}

#[cfg(not(target_os = "macos"))]
mod sys {
    pub struct OsLogger;

    impl OsLogger {
        pub fn new(_subsystem: &str, _category: &str) -> Self {
            Self
        }

        pub fn emit(&self, _level: u8, _line: &str) {}
    }
}

struct OsLogRouter {
    server: sys::OsLogger,
    scheduler: sys::OsLogger,
    hub: sys::OsLogger,
    engine: sys::OsLogger,
    cache: sys::OsLogger,
    speculative: sys::OsLogger,
    metal: sys::OsLogger,
    fallback: sys::OsLogger,
}

impl OsLogRouter {
    fn new(subsystem: &str) -> Self {
        Self {
            server: sys::OsLogger::new(subsystem, LogDomain::Server.as_str()),
            scheduler: sys::OsLogger::new(subsystem, LogDomain::Scheduler.as_str()),
            hub: sys::OsLogger::new(subsystem, LogDomain::Hub.as_str()),
            engine: sys::OsLogger::new(subsystem, LogDomain::Engine.as_str()),
            cache: sys::OsLogger::new(subsystem, LogDomain::Cache.as_str()),
            speculative: sys::OsLogger::new(subsystem, LogDomain::Speculative.as_str()),
            metal: sys::OsLogger::new(subsystem, LogDomain::Metal.as_str()),
            fallback: sys::OsLogger::new(subsystem, OSLOG_FALLBACK_CATEGORY),
        }
    }

    fn emit(&self, domain: Option<LogDomain>, os_level: u8, line: &str) {
        let target = match domain {
            Some(LogDomain::Server) => &self.server,
            Some(LogDomain::Scheduler) => &self.scheduler,
            Some(LogDomain::Hub) => &self.hub,
            Some(LogDomain::Engine) => &self.engine,
            Some(LogDomain::Cache) => &self.cache,
            Some(LogDomain::Speculative) => &self.speculative,
            Some(LogDomain::Metal) => &self.metal,
            None => &self.fallback,
        };
        target.emit(os_level, line);
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PipeMirror {
    ErrorOnlyToStderr,
    AllToStdout,
    AllToStderr,
}

fn forward_pipe_to_oslog(
    pipe: impl std::io::Read + Send + 'static,
    router: Arc<OsLogRouter>,
    max_level: LogLevel,
    mirror: PipeMirror,
) -> thread::JoinHandle<()> {
    thread::spawn(move || {
        let reader = BufReader::new(pipe);
        for line in reader.lines().map_while(Result::ok) {
            let (line_level, domain) = classify_line(&line);
            if !max_level.allows(line_level) {
                continue;
            }
            match mirror {
                PipeMirror::AllToStdout => {
                    let mut out = std::io::stdout().lock();
                    let _ = writeln!(out, "{line}");
                    let _ = out.flush();
                }
                PipeMirror::AllToStderr => {
                    let mut err = std::io::stderr().lock();
                    let _ = writeln!(err, "{line}");
                    let _ = err.flush();
                }
                PipeMirror::ErrorOnlyToStderr => {}
            }

            let os_level = os_log_type(line_level);
            router.emit(domain, os_level, &line);
            if mirror == PipeMirror::ErrorOnlyToStderr && should_mirror_to_error_log(os_level) {
                let mut err = std::io::stderr().lock();
                let _ = writeln!(err, "{line}");
                let _ = err.flush();
            }
        }
    })
}

/// Supervise a child `genie serve` process, forwarding every accepted
/// stdout/stderr line into its per-domain Apple Unified Logging category under
/// `subsystem == "ai.gpustack.genie"`.
pub fn run_oslog_supervised_serve(
    serve_args: &[String],
    max_level: LogLevel,
    mode: ServeLogSupervision,
) -> Result<(), String> {
    let exe = std::env::current_exe()
        .map_err(|err| format!("failed to resolve genie binary path: {err}"))?;
    let mut child = Command::new(&exe)
        .arg("serve")
        .args(serve_args)
        .env(LOG_FORWARDED_ENV, "1")
        .env(LOG_LEVEL_ENV, max_level.as_str())
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|err| format!("failed to launch supervised genie serve: {err}"))?;

    let child_pid = child.id();
    let router = Arc::new(OsLogRouter::new(OSLOG_SUBSYSTEM));

    let (stdout_mirror, stderr_mirror) = match mode {
        ServeLogSupervision::ForegroundTee => (PipeMirror::AllToStdout, PipeMirror::AllToStderr),
        ServeLogSupervision::LaunchdOslog | ServeLogSupervision::None => {
            (PipeMirror::ErrorOnlyToStderr, PipeMirror::ErrorOnlyToStderr)
        }
    };

    let stdout_handle = child
        .stdout
        .take()
        .map(|pipe| forward_pipe_to_oslog(pipe, Arc::clone(&router), max_level, stdout_mirror));
    let stderr_handle = child
        .stderr
        .take()
        .map(|pipe| forward_pipe_to_oslog(pipe, Arc::clone(&router), max_level, stderr_mirror));

    let signal_runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .ok();
    let _signal_guard = signal_runtime.map(|rt| {
        thread::spawn(move || {
            rt.block_on(async move {
                let mut sigterm =
                    tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate()).ok();
                tokio::select! {
                    _ = tokio::signal::ctrl_c() => {}
                    _ = async {
                        if let Some(ref mut s) = sigterm {
                            let _ = s.recv().await;
                        } else {
                            std::future::pending::<()>().await;
                        }
                    } => {}
                }
                let _ = Command::new("/bin/kill")
                    .args(["-TERM", &child_pid.to_string()])
                    .status();
            });
        })
    });

    let status = child
        .wait()
        .map_err(|err| format!("failed while waiting for supervised genie serve: {err}"))?;

    if let Some(handle) = stdout_handle {
        let _ = handle.join();
    }
    if let Some(handle) = stderr_handle {
        let _ = handle.join();
    }

    if status.success() {
        Ok(())
    } else {
        Err(format!("genie serve exited with status {status}"))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn opts(level: LogLevel) -> LogsOptions {
        LogsOptions {
            follow: false,
            last: None,
            level,
            domains: Vec::new(),
            models: Vec::new(),
        }
    }

    #[test]
    fn parse_logs_args_handles_default_follow_last_level_domain_and_model() {
        assert_eq!(parse_logs_args(&[]).unwrap(), opts(LogLevel::Info));
        assert_eq!(
            parse_logs_args(&[
                "-f".to_string(),
                "--level".to_string(),
                "warn".to_string(),
                "-d".to_string(),
                "scheduler,cache".to_string(),
                "-m".to_string(),
                "qwen4".to_string(),
            ])
            .unwrap(),
            LogsOptions {
                follow: true,
                last: None,
                level: LogLevel::Warn,
                domains: vec![LogDomain::Scheduler, LogDomain::Cache],
                models: vec!["qwen4".to_string()],
            }
        );
        assert_eq!(
            parse_logs_args(&[
                "--follow".to_string(),
                "--last=15m".to_string(),
                "--level=debug".to_string(),
                "--domain=spec".to_string(),
                "--model=qwen4,inkling2".to_string(),
            ])
            .unwrap(),
            LogsOptions {
                follow: true,
                last: Some("15m".to_string()),
                level: LogLevel::Debug,
                domains: vec![LogDomain::Speculative],
                models: vec!["qwen4".to_string(), "inkling2".to_string()],
            }
        );
        assert!(parse_logs_args(&["--last".to_string()]).is_err());
        assert!(parse_logs_args(&["--last".to_string(), "  ".to_string()]).is_err());
        assert!(parse_logs_args(&["--level".to_string()]).is_err());
        assert!(parse_logs_args(&["--level".to_string(), "verbose".to_string()]).is_err());
        assert!(parse_logs_args(&["--domain".to_string(), "invalid".to_string()]).is_err());
        assert!(parse_logs_args(&["--model".to_string(), " ".to_string()]).is_err());
        assert!(parse_logs_args(&["--bogus".to_string()]).is_err());
    }

    #[test]
    fn build_log_commands_uses_ndjson_level_and_domain_category_predicates() {
        let show = build_log_commands(&opts(LogLevel::Info), OSLOG_SUBSYSTEM);
        assert_eq!(show.len(), 1);
        assert_eq!(show[0][0], "show");
        assert!(show[0].contains(&"ndjson".to_string()));
        assert!(show[0].contains(&"--info".to_string()));
        assert!(show[0].contains(&"subsystem == \"ai.gpustack.genie\"".to_string()));
        assert!(show[0].contains(&"1h".to_string()));

        let filtered = build_log_commands(
            &LogsOptions {
                follow: true,
                last: Some("10m".to_string()),
                level: LogLevel::Error,
                domains: vec![LogDomain::Cache, LogDomain::Speculative],
                models: vec!["qwen4".to_string()],
            },
            OSLOG_SUBSYSTEM,
        );
        assert_eq!(filtered.len(), 2);
        assert!(filtered[0].contains(
            &"subsystem == \"ai.gpustack.genie\" && messageType >= 16 && (category == \"cache\" || category == \"speculative\")".to_string()
        ));
    }

    #[test]
    fn format_ndjson_line_aligns_and_filters_by_level_domain_and_model() {
        assert_eq!(
            format_ndjson_line(
                "Filtering the log data using \"subsystem == \"ai.gpustack.genie\"\"",
                &opts(LogLevel::Info)
            ),
            None
        );
        assert_eq!(
            format_ndjson_line(r#"{"count":0,"finished":1}"#, &opts(LogLevel::Debug)),
            None
        );

        let sched_json = r#"{"timestamp":"2026-12-09 00:05:05.273111+0800","messageType":"Default","category":"scheduler","eventMessage":"[INFO] [scheduler] model=qwen4 waking on demand"}"#;
        assert_eq!(
            format_ndjson_line(sched_json, &opts(LogLevel::Info)).as_deref(),
            Some("2026-12-09 00:05:05.273 [INFO]  [scheduler]   model=qwen4 waking on demand")
        );
        assert_eq!(format_ndjson_line(sched_json, &opts(LogLevel::Warn)), None);

        let domain_hit = LogsOptions {
            domains: vec![LogDomain::Scheduler],
            models: vec!["qwen4".to_string()],
            ..opts(LogLevel::Info)
        };
        assert!(format_ndjson_line(sched_json, &domain_hit).is_some());

        let domain_miss = LogsOptions {
            domains: vec![LogDomain::Cache],
            ..opts(LogLevel::Info)
        };
        assert_eq!(format_ndjson_line(sched_json, &domain_miss), None);

        let model_miss = LogsOptions {
            models: vec!["inkling2".to_string()],
            ..opts(LogLevel::Info)
        };
        assert_eq!(format_ndjson_line(sched_json, &model_miss), None);

        // Model prefix filter (`qwen4`) matches architecture model tag (`qwen4_moe`) too.
        let engine_json = r#"{"timestamp":"2026-12-09 00:05:08.374111+0800","messageType":"Default","category":"engine","eventMessage":"[INFO] [engine] model=qwen4_moe startup | device=Apple M5 Max"}"#;
        let qwen_filter = LogsOptions {
            models: vec!["qwen4".to_string()],
            ..opts(LogLevel::Info)
        };
        assert!(format_ndjson_line(engine_json, &qwen_filter).is_some());

        let dbg_json = r#"{"timestamp":"2026-12-09 00:05:09.001234+0800","messageType":"Debug","category":"speculative","eventMessage":"[DEBUG] [speculative] model=inkling2_loop step costs: w4=19.98ms"}"#;
        assert_eq!(format_ndjson_line(dbg_json, &opts(LogLevel::Info)), None);
        assert_eq!(
            format_ndjson_line(dbg_json, &opts(LogLevel::Debug)).as_deref(),
            Some("2026-12-09 00:05:09.001 [DEBUG] [speculative] model=inkling2_loop step costs: w4=19.98ms")
        );
    }

    #[test]
    fn resolve_serve_log_level_prefers_cli_over_env() {
        assert_eq!(
            resolve_serve_log_level(&[], |_| None).unwrap(),
            LogLevel::Info
        );
        assert_eq!(
            resolve_serve_log_level(&[], |k| match k {
                LOG_LEVEL_ENV => Some("warn".to_string()),
                _ => None,
            })
            .unwrap(),
            LogLevel::Warn
        );
        assert_eq!(
            resolve_serve_log_level(
                &["--log-level".to_string(), "debug".to_string()],
                |k| match k {
                    LOG_LEVEL_ENV => Some("error".to_string()),
                    _ => None,
                }
            )
            .unwrap(),
            LogLevel::Debug
        );
        assert_eq!(
            resolve_serve_log_level(&["--log-level=error".to_string()], |_| None).unwrap(),
            LogLevel::Error
        );
    }

    #[test]
    fn should_supervise_oslog_isolates_launchd_from_foreground_serve() {
        assert_eq!(
            resolve_serve_log_supervision(|_| None),
            if cfg!(target_os = "macos") {
                ServeLogSupervision::ForegroundTee
            } else {
                ServeLogSupervision::None
            }
        );
        assert_eq!(
            resolve_serve_log_supervision(|k| match k {
                LOG_SINK_ENV => Some("stderr".to_string()),
                _ => None,
            }),
            ServeLogSupervision::None
        );
        assert_eq!(
            resolve_serve_log_supervision(|k| match k {
                LOG_SINK_ENV => Some("oslog".to_string()),
                _ => None,
            }),
            if cfg!(target_os = "macos") {
                ServeLogSupervision::LaunchdOslog
            } else {
                ServeLogSupervision::None
            }
        );
        assert_eq!(
            resolve_serve_log_supervision(|k| match k {
                LOG_SINK_ENV => Some("oslog".to_string()),
                LOG_FORWARDED_ENV => Some("1".to_string()),
                _ => None,
            }),
            ServeLogSupervision::None
        );
    }

    #[test]
    fn classify_log_level_reads_structured_tags_and_download_progress() {
        assert_eq!(
            classify_line("[INFO] [scheduler] model=qwen4 waking on demand"),
            (LogLevel::Info, Some(LogDomain::Scheduler))
        );
        assert_eq!(
            classify_line("[WARN] [cache] model=inkling2 cold tier declined: quota"),
            (LogLevel::Warn, Some(LogDomain::Cache))
        );
        assert_eq!(
            classify_line("[DEBUG] [speculative] model=inkling2 step costs"),
            (LogLevel::Debug, Some(LogDomain::Speculative))
        );
        assert_eq!(
            classify_line("[ERROR] [server] HTTP server failed"),
            (LogLevel::Error, Some(LogDomain::Server))
        );
        assert_eq!(os_log_type(LogLevel::Error), OS_LOG_LEVEL_ERROR);
        assert!(should_mirror_to_error_log(OS_LOG_LEVEL_ERROR));
        assert!(!should_mirror_to_error_log(OS_LOG_LEVEL_DEFAULT));

        assert!(is_download_progress_line(
            "2026-12-08 16:08:06.548 [INFO]  [hub]         downloading owner/repo (11/17 files):  24% |█████                   | 3.74 GiB/15.56 GiB [00:45]"
        ));
        assert!(is_download_progress_line(
            "2026-12-08 16:08:06.548 [INFO]  [hub]         model=qwen4 downloading owner/repo (11/17 files):  24% |█████                   | 3.74 GiB/15.56 GiB [00:45]"
        ));
        assert!(!is_download_progress_line(
            "2026-12-08 16:08:06.548 [INFO]  [hub]         download complete for owner/repo (15.56 GiB, 02:10)"
        ));

        let ndjson = serde_json::json!({
            "timestamp": "2026-12-25 13:35:00.123456+0800",
            "messageType": "Default",
            "category": "hub",
            "eventMessage": "[INFO] [hub] model=qwen4 downloading owner/repo (1/4 files):  25% |██████                  | 1.00 GiB/4.00 GiB [00:10]"
        })
        .to_string();
        let opts = LogsOptions {
            follow: false,
            last: None,
            level: LogLevel::Info,
            domains: vec![LogDomain::Hub],
            models: vec!["qwen4".to_string()],
        };
        let formatted = format_ndjson_line(&ndjson, &opts)
            .expect("model-scoped [hub] line must match -d hub -m qwen4");
        assert!(formatted.contains("model=qwen4"));
        assert!(is_download_progress_line(&formatted));

        let panic = classify_line_level("thread 'main' panicked at foo.rs:1");
        assert_eq!(panic, LogLevel::Error);
    }
}
