//! Apple Unified Logging (`os_log`) bridge for `genie start` and `genie logs`.
//!
//! `genie start` sets `GENIE_LOG_SINK=oslog` in the LaunchAgent plist so only
//! the background `launchd` service forwards output into Apple Unified Logging
//! under subsystem `ai.gpustack.genie` (category `serve`), leaving foreground
//! `genie serve` writing directly to terminal `stderr` with zero extra process
//! or pipe overhead.

use std::ffi::{c_char, c_void, CString};
use std::io::{BufRead, BufReader, Write};
use std::process::{Command, Stdio};
use std::sync::Arc;
use std::thread;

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

/// Apple Unified Logging category for background serving logs.
pub const OSLOG_CATEGORY: &str = "serve";

/// Default history window for `genie logs` when `--last` is omitted.
pub const DEFAULT_LOGS_LAST: &str = "1h";

/// `OS_LOG_TYPE_DEFAULT` (persisted by Apple Unified Logging so `log show` retains it).
const OS_LOG_LEVEL_DEFAULT: u8 = 0;
/// `OS_LOG_TYPE_ERROR`.
const OS_LOG_LEVEL_ERROR: u8 = 16;

/// Parsed CLI options for `genie logs`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LogsOptions {
    pub follow: bool,
    pub last: Option<String>,
}

/// Parse `genie logs [-f|--follow] [--last <duration>]` arguments.
pub fn parse_logs_args(arguments: &[String]) -> Result<LogsOptions, String> {
    let mut follow = false;
    let mut last: Option<String> = None;
    let mut index = 0usize;
    while index < arguments.len() {
        match arguments[index].as_str() {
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
            other => {
                return Err(format!(
                    "unknown option '{other}' for `genie logs` (supported: -f, --follow, --last <duration>)"
                ));
            }
        }
    }
    Ok(LogsOptions { follow, last })
}

/// Predicate string passed to `/usr/bin/log show` and `/usr/bin/log stream`.
pub fn unified_log_predicate(subsystem: &str) -> String {
    format!("subsystem == \"{subsystem}\"")
}

/// Build `/usr/bin/log` argument lists for `genie logs`.
///
/// Returns 1 or 2 invocations:
/// - `genie logs` -> `[log show --style compact --predicate ... --last 1h]`
/// - `genie logs -f` -> `[log stream --style compact --predicate ...]`
/// - `genie logs --last 10m -f` -> `[log show ... --last 10m, log stream ...]`
pub fn build_log_commands(options: &LogsOptions, subsystem: &str) -> Vec<Vec<String>> {
    let predicate = unified_log_predicate(subsystem);
    let mut commands = Vec::new();
    if !options.follow || options.last.is_some() {
        let window = options
            .last
            .clone()
            .unwrap_or_else(|| DEFAULT_LOGS_LAST.to_string());
        commands.push(vec![
            "show".to_string(),
            "--style".to_string(),
            "compact".to_string(),
            "--predicate".to_string(),
            predicate.clone(),
            "--last".to_string(),
            window,
        ]);
    }
    if options.follow {
        commands.push(vec![
            "stream".to_string(),
            "--style".to_string(),
            "compact".to_string(),
            "--predicate".to_string(),
            predicate,
        ]);
    }
    commands
}

/// Execute `genie logs` against macOS Apple Unified Logging (`/usr/bin/log`).
pub fn run_logs(options: &LogsOptions) -> Result<(), String> {
    if !cfg!(target_os = "macos") {
        return Err("Apple Unified Logging (`genie logs`) is only supported on macOS".to_string());
    }
    for args in build_log_commands(options, OSLOG_SUBSYSTEM) {
        let status = Command::new("/usr/bin/log")
            .args(&args)
            .status()
            .map_err(|err| format!("failed to execute /usr/bin/log: {err}"))?;
        if !status.success() {
            // Treat SIGINT exit (130 or signal termination) during `-f` follow as clean user stop.
            if options.follow && status.code().is_none() {
                return Ok(());
            }
            return Err(format!("/usr/bin/log exited with status {status}"));
        }
    }
    Ok(())
}

/// Whether `genie serve` should launch the AUL log-forwarding supervisor.
pub fn should_supervise_oslog(env: impl Fn(&str) -> Option<String>) -> bool {
    if !cfg!(target_os = "macos") {
        return false;
    }
    let sink_is_oslog = env(LOG_SINK_ENV)
        .map(|v| v.trim().eq_ignore_ascii_case(LOG_SINK_OSLOG))
        .unwrap_or(false);
    let already_forwarded = env(LOG_FORWARDED_ENV)
        .map(|v| v.trim() == "1")
        .unwrap_or(false);
    sink_is_oslog && !already_forwarded
}

/// Classify a log line into Apple Unified Logging default vs error level.
pub fn classify_log_level(line: &str) -> u8 {
    let lower = line.to_ascii_lowercase();
    if lower.contains("error")
        || lower.contains("fatal")
        || lower.contains("panic")
        || lower.contains("failed")
    {
        OS_LOG_LEVEL_ERROR
    } else {
        OS_LOG_LEVEL_DEFAULT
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

/// Supervise a child `genie serve` process under `launchd`, forwarding every
/// stdout/stderr line into Apple Unified Logging (`subsystem == "ai.gpustack.genie"`)
/// while mirroring only error-level lines to `stderr` (`genie.err.log`).
pub fn run_oslog_supervised_serve(serve_args: &[String]) -> Result<(), String> {
    let exe = std::env::current_exe()
        .map_err(|err| format!("failed to resolve genie binary path: {err}"))?;
    let mut child = Command::new(&exe)
        .arg("serve")
        .args(serve_args)
        .env(LOG_FORWARDED_ENV, "1")
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|err| format!("failed to launch supervised genie serve: {err}"))?;

    let child_pid = child.id();
    let logger = Arc::new(sys::OsLogger::new(OSLOG_SUBSYSTEM, OSLOG_CATEGORY));

    let stdout_handle = child.stdout.take().map(|pipe| {
        let log = Arc::clone(&logger);
        thread::spawn(move || {
            let reader = BufReader::new(pipe);
            for line in reader.lines().map_while(Result::ok) {
                let level = classify_log_level(&line);
                log.emit(level, &line);
                if should_mirror_to_error_log(level) {
                    let mut err = std::io::stderr().lock();
                    let _ = writeln!(err, "{line}");
                    let _ = err.flush();
                }
            }
        })
    });

    let stderr_handle = child.stderr.take().map(|pipe| {
        let log = Arc::clone(&logger);
        thread::spawn(move || {
            let reader = BufReader::new(pipe);
            for line in reader.lines().map_while(Result::ok) {
                let level = classify_log_level(&line);
                log.emit(level, &line);
                if should_mirror_to_error_log(level) {
                    let mut err = std::io::stderr().lock();
                    let _ = writeln!(err, "{line}");
                    let _ = err.flush();
                }
            }
        })
    });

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
    fn parse_logs_args_handles_default_follow_and_last() {
        assert_eq!(
            parse_logs_args(&[]).unwrap(),
            LogsOptions {
                follow: false,
                last: None,
            }
        );
        assert_eq!(
            parse_logs_args(&["-f".to_string()]).unwrap(),
            LogsOptions {
                follow: true,
                last: None,
            }
        );
        assert_eq!(
            parse_logs_args(&[
                "--follow".to_string(),
                "--last".to_string(),
                "15m".to_string()
            ])
            .unwrap(),
            LogsOptions {
                follow: true,
                last: Some("15m".to_string()),
            }
        );
        assert!(parse_logs_args(&["--last".to_string()]).is_err());
        assert!(parse_logs_args(&["--last".to_string(), "  ".to_string()]).is_err());
        assert!(parse_logs_args(&["--bogus".to_string()]).is_err());
    }

    #[test]
    fn build_log_commands_targets_genie_subsystem() {
        let show = build_log_commands(
            &LogsOptions {
                follow: false,
                last: None,
            },
            OSLOG_SUBSYSTEM,
        );
        assert_eq!(show.len(), 1);
        assert_eq!(show[0][0], "show");
        assert!(show[0].contains(&"subsystem == \"ai.gpustack.genie\"".to_string()));
        assert!(show[0].contains(&"1h".to_string()));

        let stream = build_log_commands(
            &LogsOptions {
                follow: true,
                last: None,
            },
            OSLOG_SUBSYSTEM,
        );
        assert_eq!(stream.len(), 1);
        assert_eq!(stream[0][0], "stream");

        let both = build_log_commands(
            &LogsOptions {
                follow: true,
                last: Some("10m".to_string()),
            },
            OSLOG_SUBSYSTEM,
        );
        assert_eq!(both.len(), 2);
        assert_eq!(both[0][0], "show");
        assert_eq!(both[1][0], "stream");
    }

    #[test]
    fn should_supervise_oslog_isolates_launchd_from_foreground_serve() {
        assert!(!should_supervise_oslog(|_| None));
        assert!(!should_supervise_oslog(|k| match k {
            LOG_SINK_ENV => Some("stderr".to_string()),
            _ => None,
        }));
        assert_eq!(
            should_supervise_oslog(|k| match k {
                LOG_SINK_ENV => Some("oslog".to_string()),
                _ => None,
            }),
            cfg!(target_os = "macos")
        );
        assert!(!should_supervise_oslog(|k| match k {
            LOG_SINK_ENV => Some("oslog".to_string()),
            LOG_FORWARDED_ENV => Some("1".to_string()),
            _ => None,
        }));
    }

    #[test]
    fn classify_log_level_distinguishes_errors_and_default() {
        let info = classify_log_level("genie: serving model 'genie' on 0.0.0.0:8000");
        assert_eq!(info, OS_LOG_LEVEL_DEFAULT);
        assert!(!should_mirror_to_error_log(info));

        let err = classify_log_level("genie: error: failed to open model");
        assert_eq!(err, OS_LOG_LEVEL_ERROR);
        assert!(should_mirror_to_error_log(err));

        let panic = classify_log_level("thread 'main' panicked at foo.rs:1");
        assert_eq!(panic, OS_LOG_LEVEL_ERROR);
        assert!(should_mirror_to_error_log(panic));
    }
}
