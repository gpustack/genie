//! Apple Unified Logging (`os_log`) bridge and log-level management for
//! `genie serve`, `genie start`, and `genie logs`.
//!
//! `genie start` sets `GENIE_LOG_SINK=oslog` in the LaunchAgent plist so the
//! background `launchd` service forwards output into Apple Unified Logging
//! under subsystem `ai.gpustack.genie` (category `serve`) according to the
//! configured `--log-level` / `GENIE_LOG_LEVEL`.
//!
//! `genie logs` queries `/usr/bin/log` with `--style ndjson`, strips system
//! boilerplate headers and process/subsystem prefixes, filters by `--level`,
//! and prints clean Genie-formatted log lines (`YYYY-MM-DD HH:MM:SS.mmm [LEVEL] msg`).

use std::ffi::{c_char, c_void, CString};
use std::io::{BufRead, BufReader, IsTerminal, Write};
use std::process::{Command, Stdio};
use std::sync::Arc;
use std::thread;

use crate::launchd::DEFAULT_LAUNCHD_LABEL;

/// Environment variable selecting the log sink (`oslog` when managed by `genie start`).
pub const LOG_SINK_ENV: &str = "GENIE_LOG_SINK";

/// Environment variable selecting the server log level (`error|warn|info|debug`).
pub const LOG_LEVEL_ENV: &str = "GENIE_LOG_LEVEL";

/// Log sink value that activates Apple Unified Logging forwarding.
pub const LOG_SINK_OSLOG: &str = "oslog";

/// Internal guard environment variable set on the supervised child so it does
/// not re-enter the supervisor loop.
pub const LOG_FORWARDED_ENV: &str = "GENIE_LOG_FORWARDED";

/// Apple Unified Logging subsystem owned by Genie.
pub const OSLOG_SUBSYSTEM: &str = DEFAULT_LAUNCHD_LABEL;

/// Apple Unified Logging category for background serving logs.
pub const OSLOG_CATEGORY: &str = "serve";

/// Default history window for `genie logs` when `--last` is omitted.
pub const DEFAULT_LOGS_LAST: &str = "1h";

/// `OS_LOG_TYPE_DEFAULT` (persisted by Apple Unified Logging so `log show` retains it).
const OS_LOG_LEVEL_DEFAULT: u8 = 0;
/// `OS_LOG_TYPE_DEBUG` (in-memory unless host enables debug persistence).
const OS_LOG_LEVEL_DEBUG: u8 = 2;
/// `OS_LOG_TYPE_ERROR` (persisted by Apple Unified Logging).
const OS_LOG_LEVEL_ERROR: u8 = 16;

/// Ordered Genie log verbosity levels (`Error` is the strictest, `Debug` is the most verbose).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Default)]
pub enum LogLevel {
    Error = 1,
    Warn = 2,
    #[default]
    Info = 3,
    Debug = 4,
}

impl LogLevel {
    /// Parse a log level from CLI or environment text (`error|warn|info|debug`;
    /// accepts `warning` and `default` aliases).
    pub fn parse(raw: &str) -> Result<Self, String> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "error" | "err" | "fault" => Ok(Self::Error),
            "warn" | "warning" => Ok(Self::Warn),
            "info" | "default" => Ok(Self::Info),
            "debug" => Ok(Self::Debug),
            other => Err(format!(
                "invalid log level '{other}' (expected one of: error, warn, info, debug)"
            )),
        }
    }

    /// Canonical lowercase name.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Error => "error",
            Self::Warn => "warn",
            Self::Info => "info",
            Self::Debug => "debug",
        }
    }

    /// Uppercase bracket tag used in formatted `genie logs` output.
    pub fn tag(self) -> &'static str {
        match self {
            Self::Error => "ERROR",
            Self::Warn => "WARN",
            Self::Info => "INFO",
            Self::Debug => "DEBUG",
        }
    }

    /// Whether an event of `event_level` should be emitted/displayed under this threshold.
    pub fn allows(self, event_level: Self) -> bool {
        event_level <= self
    }

    /// Map a Genie log level to Apple Unified Logging `os_log_type_t`.
    ///
    /// Both `Info` and `Warn` map to `OS_LOG_TYPE_DEFAULT` (`0`) so macOS
    /// persists them on disk for `genie logs --last ...` queries without
    /// requiring system-wide `sudo log config` overrides.
    pub fn os_log_type(self) -> u8 {
        match self {
            Self::Error => OS_LOG_LEVEL_ERROR,
            Self::Warn | Self::Info => OS_LOG_LEVEL_DEFAULT,
            Self::Debug => OS_LOG_LEVEL_DEBUG,
        }
    }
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
}

/// Parse `genie logs [-f|--follow] [--last <duration>] [--level <error|warn|info|debug>]` arguments.
pub fn parse_logs_args(arguments: &[String]) -> Result<LogsOptions, String> {
    let mut follow = false;
    let mut last: Option<String> = None;
    let mut level = LogLevel::Info;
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
            other => {
                return Err(format!(
                    "unknown option '{other}' for `genie logs` (supported: -f, --follow, --last <duration>, --level <error|warn|info|debug>)"
                ));
            }
        }
    }
    Ok(LogsOptions {
        follow,
        last,
        level,
    })
}

/// Predicate string passed to `/usr/bin/log show` and `/usr/bin/log stream`.
pub fn unified_log_predicate(subsystem: &str, level: LogLevel) -> String {
    match level {
        LogLevel::Error => format!("subsystem == \"{subsystem}\" && messageType >= 16"),
        LogLevel::Warn | LogLevel::Info | LogLevel::Debug => {
            format!("subsystem == \"{subsystem}\"")
        }
    }
}

/// Build `/usr/bin/log` argument lists for `genie logs` using `--style ndjson`.
///
/// Returns 1 or 2 invocations:
/// - `genie logs` -> `[log show --style ndjson --predicate ... --last 1h]`
/// - `genie logs -f` -> `[log stream --style ndjson --predicate ...]`
/// - `genie logs --last 10m -f` -> `[log show ... --last 10m, log stream ...]`
pub fn build_log_commands(options: &LogsOptions, subsystem: &str) -> Vec<Vec<String>> {
    let predicate = unified_log_predicate(subsystem, options.level);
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

/// Parse one NDJSON line emitted by `/usr/bin/log --style ndjson`, filter by
/// `min_level`, and format it as Genie's own clean log line:
/// `YYYY-MM-DD HH:MM:SS.mmm [LEVEL] <message>`.
///
/// Non-JSON banner lines (such as `Filtering the log data using ...`) and
/// summary sentinel objects (`{"count":0,"finished":1}`) return `None`.
pub fn format_ndjson_line(raw_line: &str, max_level: LogLevel) -> Option<String> {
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

    let event_level = match message_type {
        "Fault" | "Error" => LogLevel::Error,
        "Debug" => LogLevel::Debug,
        _ => classify_line_level(message),
    };
    if !max_level.allows(event_level) {
        return None;
    }
    let ts = format_timestamp_ms(timestamp);
    Some(format!("{ts} [{}] {message}", event_level.tag()))
}

/// Whether a formatted `genie logs` line is an incremental download progress bar
/// that should update in-place when streaming to an interactive terminal (`genie logs -f`).
pub fn is_download_progress_line(formatted: &str) -> bool {
    formatted.contains("genie: downloading ") && formatted.contains('|')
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

    // When `genie logs -f` is invoked without `--last`, show a short recent tail
    // (collapsing consecutive download progress bars into the latest bar) so the
    // terminal never sits blank while waiting for the next log event.
    if options.follow && options.last.is_none() {
        let tail_opts = LogsOptions {
            follow: false,
            last: Some(DEFAULT_FOLLOW_TAIL_WINDOW.to_string()),
            level: options.level,
        };
        if let Some(show_args) = build_log_commands(&tail_opts, OSLOG_SUBSYSTEM)
            .into_iter()
            .next()
        {
            if let Ok(output) = Command::new("/usr/bin/log").args(&show_args).output() {
                if output.status.success() {
                    let mut recent: Vec<String> = Vec::new();
                    for line in String::from_utf8_lossy(&output.stdout).lines() {
                        if let Some(formatted) = format_ndjson_line(line, options.level) {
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
                if let Some(formatted) = format_ndjson_line(&line, options.level) {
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
            // Treat SIGINT exit (signal termination) during `-f` follow as clean user stop.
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
    /// Foreground `genie serve` mode: mirror all stdout/stderr to the caller's
    /// terminal AND forward accepted lines to Apple Unified Logging so `genie logs -f`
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

/// Classify a log line into a structured Genie [`LogLevel`].
pub fn classify_line_level(line: &str) -> LogLevel {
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
    if lower.contains("error")
        || lower.contains("fatal")
        || lower.contains("panic")
        || lower.contains("failed")
    {
        LogLevel::Error
    } else if lower.contains("warning")
        || lower.contains("warn:")
        || lower.contains("(warn)")
        || lower.contains("skipped:")
    {
        LogLevel::Warn
    } else if lower.contains("debug:")
        || lower.contains("trace:")
        || lower.starts_with("genie-server: ttft ")
    {
        LogLevel::Debug
    } else {
        LogLevel::Info
    }
}

/// Whether a classified log level should also be mirrored to `StandardErrorPath`
/// (`genie.err.log`). Only error lines are mirrored so healthy background
/// operation keeps `genie.err.log` at 0 bytes while still capturing runtime
/// errors and pre-startup crashes alongside Apple Unified Logging.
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

    // Apple's `os_log_t` handles created by `os_log_create` are thread-safe and
    // process-lifetime cached by `libSystem`.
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

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PipeMirror {
    ErrorOnlyToStderr,
    AllToStdout,
    AllToStderr,
}

fn forward_pipe_to_oslog(
    pipe: impl std::io::Read + Send + 'static,
    log: Arc<sys::OsLogger>,
    max_level: LogLevel,
    mirror: PipeMirror,
) -> thread::JoinHandle<()> {
    thread::spawn(move || {
        let reader = BufReader::new(pipe);
        for line in reader.lines().map_while(Result::ok) {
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

            let line_level = classify_line_level(&line);
            if !max_level.allows(line_level) {
                continue;
            }
            let os_level = line_level.os_log_type();
            log.emit(os_level, &line);
            if mirror == PipeMirror::ErrorOnlyToStderr && should_mirror_to_error_log(os_level) {
                let mut err = std::io::stderr().lock();
                let _ = writeln!(err, "{line}");
                let _ = err.flush();
            }
        }
    })
}

/// Supervise a child `genie serve` process, forwarding every accepted
/// stdout/stderr line into Apple Unified Logging (`subsystem == "ai.gpustack.genie"`).
///
/// Under [`ServeLogSupervision::LaunchdOslog`], only error lines are mirrored to
/// `stderr` (`genie.err.log`). Under [`ServeLogSupervision::ForegroundTee`], all
/// stdout/stderr lines are also teed directly to the caller's terminal.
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
    let logger = Arc::new(sys::OsLogger::new(OSLOG_SUBSYSTEM, OSLOG_CATEGORY));

    let (stdout_mirror, stderr_mirror) = match mode {
        ServeLogSupervision::ForegroundTee => (PipeMirror::AllToStdout, PipeMirror::AllToStderr),
        ServeLogSupervision::LaunchdOslog | ServeLogSupervision::None => {
            (PipeMirror::ErrorOnlyToStderr, PipeMirror::ErrorOnlyToStderr)
        }
    };

    let stdout_handle = child
        .stdout
        .take()
        .map(|pipe| forward_pipe_to_oslog(pipe, Arc::clone(&logger), max_level, stdout_mirror));
    let stderr_handle = child
        .stderr
        .take()
        .map(|pipe| forward_pipe_to_oslog(pipe, Arc::clone(&logger), max_level, stderr_mirror));

    // Forward SIGTERM / SIGINT to the supervised child so `genie stop` performs
    // graceful shutdown without leaving an orphaned serve process.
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

    #[test]
    fn parse_logs_args_handles_default_follow_last_and_level() {
        assert_eq!(
            parse_logs_args(&[]).unwrap(),
            LogsOptions {
                follow: false,
                last: None,
                level: LogLevel::Info,
            }
        );
        assert_eq!(
            parse_logs_args(&["-f".to_string(), "--level".to_string(), "warn".to_string()])
                .unwrap(),
            LogsOptions {
                follow: true,
                last: None,
                level: LogLevel::Warn,
            }
        );
        assert_eq!(
            parse_logs_args(&[
                "--follow".to_string(),
                "--last=15m".to_string(),
                "--level=debug".to_string()
            ])
            .unwrap(),
            LogsOptions {
                follow: true,
                last: Some("15m".to_string()),
                level: LogLevel::Debug,
            }
        );
        assert!(parse_logs_args(&["--last".to_string()]).is_err());
        assert!(parse_logs_args(&["--last".to_string(), "  ".to_string()]).is_err());
        assert!(parse_logs_args(&["--level".to_string()]).is_err());
        assert!(parse_logs_args(&["--level".to_string(), "verbose".to_string()]).is_err());
        assert!(parse_logs_args(&["--bogus".to_string()]).is_err());
    }

    #[test]
    fn build_log_commands_uses_ndjson_and_level_filters() {
        let show = build_log_commands(
            &LogsOptions {
                follow: false,
                last: None,
                level: LogLevel::Info,
            },
            OSLOG_SUBSYSTEM,
        );
        assert_eq!(show.len(), 1);
        assert_eq!(show[0][0], "show");
        assert!(show[0].contains(&"ndjson".to_string()));
        assert!(show[0].contains(&"--info".to_string()));
        assert!(show[0].contains(&"subsystem == \"ai.gpustack.genie\"".to_string()));
        assert!(show[0].contains(&"1h".to_string()));

        let stream_debug = build_log_commands(
            &LogsOptions {
                follow: true,
                last: None,
                level: LogLevel::Debug,
            },
            OSLOG_SUBSYSTEM,
        );
        assert_eq!(stream_debug.len(), 1);
        assert_eq!(stream_debug[0][0], "stream");
        assert!(stream_debug[0].contains(&"ndjson".to_string()));
        assert!(stream_debug[0].contains(&"debug".to_string()));

        let err_both = build_log_commands(
            &LogsOptions {
                follow: true,
                last: Some("10m".to_string()),
                level: LogLevel::Error,
            },
            OSLOG_SUBSYSTEM,
        );
        assert_eq!(err_both.len(), 2);
        assert_eq!(err_both[0][0], "show");
        assert_eq!(err_both[1][0], "stream");
        assert!(err_both[0]
            .contains(&"subsystem == \"ai.gpustack.genie\" && messageType >= 16".to_string()));
    }

    #[test]
    fn format_ndjson_line_strips_banners_and_formats_clean_genie_lines() {
        assert_eq!(
            format_ndjson_line(
                "Filtering the log data using \"subsystem == \"ai.gpustack.genie\"\"",
                LogLevel::Info
            ),
            None
        );
        assert_eq!(
            format_ndjson_line(r#"{"count":0,"finished":1}"#, LogLevel::Debug),
            None
        );

        let info_json = r#"{"timestamp":"2026-12-04 13:35:46.470813+0800","messageType":"Default","eventMessage":"genie: serving model 'genie' on 0.0.0.0:8000"}"#;
        assert_eq!(
            format_ndjson_line(info_json, LogLevel::Info).as_deref(),
            Some("2026-12-04 13:35:46.470 [INFO] genie: serving model 'genie' on 0.0.0.0:8000")
        );
        assert_eq!(format_ndjson_line(info_json, LogLevel::Warn), None);

        let warn_json = r#"{"timestamp":"2026-12-04 13:35:47.120456+0800","messageType":"Default","eventMessage":"genie: memory guard (Warn): evicted 2 pages"}"#;
        assert_eq!(
            format_ndjson_line(warn_json, LogLevel::Warn).as_deref(),
            Some("2026-12-04 13:35:47.120 [WARN] genie: memory guard (Warn): evicted 2 pages")
        );
        assert_eq!(format_ndjson_line(warn_json, LogLevel::Error), None);

        let err_json = r#"{"timestamp":"2026-12-04 13:35:48.005111+0800","messageType":"Error","eventMessage":"genie: error: failed to open model"}"#;
        assert_eq!(
            format_ndjson_line(err_json, LogLevel::Error).as_deref(),
            Some("2026-12-04 13:35:48.005 [ERROR] genie: error: failed to open model")
        );

        let dbg_json = r#"{"timestamp":"2026-12-04 13:35:49.001234+0800","messageType":"Debug","eventMessage":"genie-server: ttft 12.345 ms, total 45.678 ms"}"#;
        assert_eq!(format_ndjson_line(dbg_json, LogLevel::Info), None);
        assert_eq!(
            format_ndjson_line(dbg_json, LogLevel::Debug).as_deref(),
            Some("2026-12-04 13:35:49.001 [DEBUG] genie-server: ttft 12.345 ms, total 45.678 ms")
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
    fn classify_log_level_distinguishes_errors_warnings_info_and_debug() {
        let info =
            classify_line_level("genie: serving model 'genie' on 0.0.0.0:8000").os_log_type();
        assert_eq!(info, OS_LOG_LEVEL_DEFAULT);
        assert!(!should_mirror_to_error_log(info));

        assert_eq!(
            classify_line_level("genie: memory guard (Warn): evicted 2 pages"),
            LogLevel::Warn
        );
        assert_eq!(
            classify_line_level("genie-server: ttft 10.000 ms, total 20.000 ms"),
            LogLevel::Debug
        );
        assert_eq!(
            classify_line_level("genie-server: ttft 10.000 ms, total 20.000 ms").os_log_type(),
            OS_LOG_LEVEL_DEBUG
        );

        let err = classify_line_level("genie: error: failed to open model").os_log_type();
        assert_eq!(err, OS_LOG_LEVEL_ERROR);
        assert!(should_mirror_to_error_log(err));

        assert!(is_download_progress_line(
            "2026-12-08 16:08:06.548 [INFO] genie: downloading owner/repo (11/17 files):  24% |█████                   | 3.74 GiB/15.56 GiB [00:45]"
        ));
        assert!(!is_download_progress_line(
            "2026-12-08 16:08:06.548 [INFO] genie: download complete for owner/repo (15.56 GiB, 02:10)"
        ));

        let panic = classify_line_level("thread 'main' panicked at foo.rs:1").os_log_type();
        assert_eq!(panic, OS_LOG_LEVEL_ERROR);
        assert!(should_mirror_to_error_log(panic));
    }
}
