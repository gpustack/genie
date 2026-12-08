//! Lightweight zero-dependency structured logging for Genie.
//!
//! All workspace crates emit canonical single-line records to stderr:
//!
//! ```text
//! [LEVEL] [domain] [model=<name>] <message>
//! ```
//!
//! Levels (`ERROR`, `WARN`, `INFO`, `DEBUG`) are filtered in-process via an
//! atomic threshold initialized from `GENIE_LOG_LEVEL` (overridable via
//! [`set_max_level`]), so disabled `DEBUG` logs incur no formatting cost.
//! `crates/genie/src/oslog.rs` parses these exact headers to route each domain
//! into its dedicated Apple Unified Logging category and support
//! `genie logs --domain <...> --model <...>`.

use std::fmt;
use std::sync::atomic::{AtomicU8, Ordering};

/// Environment variable selecting the global log level (`error|warn|info|debug`).
pub const LOG_LEVEL_ENV: &str = "GENIE_LOG_LEVEL";

/// Ordered Genie log verbosity levels (`Error` is the strictest, `Debug` is the most verbose).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Default)]
#[repr(u8)]
pub enum LogLevel {
    Error = 1,
    Warn = 2,
    #[default]
    Info = 3,
    Debug = 4,
}

impl LogLevel {
    /// Parse a log level from CLI or environment text (`error|warn|info|debug`;
    /// accepts `err`, `fault`, `warning`, and `default` aliases).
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

    /// Uppercase bracket tag emitted on stderr and in `genie logs`.
    pub fn tag(self) -> &'static str {
        match self {
            Self::Error => "ERROR",
            Self::Warn => "WARN",
            Self::Info => "INFO",
            Self::Debug => "DEBUG",
        }
    }

    /// Whether an event of `event_level` should be emitted under this threshold.
    pub fn allows(self, event_level: Self) -> bool {
        event_level <= self
    }

    fn from_u8(raw: u8) -> Self {
        match raw {
            1 => Self::Error,
            2 => Self::Warn,
            4 => Self::Debug,
            _ => Self::Info,
        }
    }
}

/// Model-agnostic subsystem domains shared across all Genie crates and
/// Apple Unified Logging categories.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum LogDomain {
    /// HTTP/OpenAI/Anthropic APIs, request timing, and UDS control plane.
    Server,
    /// Multi-model attach/detach/wake/unload, queueing, and Smart Drain.
    Scheduler,
    /// Hugging Face repo resolution, snapshot reuse, and download progress.
    Hub,
    /// Engine startup summary, context/UMA sizing, and request execution.
    Engine,
    /// Hot/cold prefix cache hits, eviction, SSD spill, and visual cache.
    Cache,
    /// Speculative decoding (DFlash2 / Dfly2 / MTP / lookup) load and calibration.
    Speculative,
    /// Metal/ANE hardware routing, Roofline probes, MoE streaming, and memory guard.
    Metal,
}

impl LogDomain {
    /// All canonical log domains in display order.
    pub const ALL: [Self; 7] = [
        Self::Server,
        Self::Scheduler,
        Self::Hub,
        Self::Engine,
        Self::Cache,
        Self::Speculative,
        Self::Metal,
    ];

    /// Longest canonical domain name length (`"speculative"` = 11) for column alignment.
    pub const MAX_NAME_LEN: usize = 11;

    /// Parse a domain name (`server|scheduler|hub|engine|cache|speculative|metal`;
    /// accepts `spec` as a convenience alias for `speculative`).
    pub fn parse(raw: &str) -> Result<Self, String> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "server" => Ok(Self::Server),
            "scheduler" => Ok(Self::Scheduler),
            "hub" => Ok(Self::Hub),
            "engine" => Ok(Self::Engine),
            "cache" => Ok(Self::Cache),
            "speculative" | "spec" => Ok(Self::Speculative),
            "metal" => Ok(Self::Metal),
            other => Err(format!(
                "invalid log domain '{other}' (expected one of: server, scheduler, hub, engine, cache, speculative, metal)"
            )),
        }
    }

    /// Canonical lowercase domain identifier.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Server => "server",
            Self::Scheduler => "scheduler",
            Self::Hub => "hub",
            Self::Engine => "engine",
            Self::Cache => "cache",
            Self::Speculative => "speculative",
            Self::Metal => "metal",
        }
    }
}

/// Sentinel value `0` means "not yet initialized from `GENIE_LOG_LEVEL`".
static MAX_LEVEL: AtomicU8 = AtomicU8::new(0);

fn load_or_init_level() -> LogLevel {
    let raw = MAX_LEVEL.load(Ordering::Relaxed);
    if raw != 0 {
        return LogLevel::from_u8(raw);
    }
    let parsed = std::env::var(LOG_LEVEL_ENV)
        .ok()
        .and_then(|val| LogLevel::parse(&val).ok())
        .unwrap_or(LogLevel::Info);
    let _ = MAX_LEVEL.compare_exchange(0, parsed as u8, Ordering::Relaxed, Ordering::Relaxed);
    LogLevel::from_u8(MAX_LEVEL.load(Ordering::Relaxed))
}

/// Override the process-wide log threshold (called once CLI `--log-level` is resolved).
pub fn set_max_level(level: LogLevel) {
    MAX_LEVEL.store(level as u8, Ordering::Relaxed);
}

/// Return the active process-wide log threshold.
pub fn max_level() -> LogLevel {
    load_or_init_level()
}

/// Fast O(1) check used by log macros before formatting arguments.
#[inline]
pub fn is_enabled(level: LogLevel) -> bool {
    load_or_init_level().allows(level)
}

/// Emit one structured log line to stderr when `level` is enabled.
pub fn emit(level: LogLevel, domain: LogDomain, model: Option<&str>, args: fmt::Arguments<'_>) {
    if !is_enabled(level) {
        return;
    }
    match model.map(str::trim).filter(|m| !m.is_empty()) {
        Some(model_name) => {
            eprintln!(
                "[{}] [{}] model={model_name} {args}",
                level.tag(),
                domain.as_str()
            );
        }
        None => {
            eprintln!("[{}] [{}] {args}", level.tag(), domain.as_str());
        }
    }
}

/// Parsed fields from a canonical structured Genie log line:
/// `[LEVEL] [domain] [model=<name>] <message>`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ParsedLogLine<'a> {
    pub level: LogLevel,
    pub domain: LogDomain,
    pub model: Option<&'a str>,
    pub message: &'a str,
}

/// Parse a structured `[LEVEL] [domain] [model=<name>] <message>` line.
///
/// Returns `None` for legacy or unstructured lines (such as raw panic output).
pub fn parse_structured_line(line: &str) -> Option<ParsedLogLine<'_>> {
    let rest = line.trim_start();
    let after_lbracket = rest.strip_prefix('[')?;
    let level_end = after_lbracket.find(']')?;
    let level = LogLevel::parse(&after_lbracket[..level_end]).ok()?;
    let after_level = after_lbracket[level_end + 1..].trim_start();
    let after_dbracket = after_level.strip_prefix('[')?;
    let domain_end = after_dbracket.find(']')?;
    let domain = LogDomain::parse(&after_dbracket[..domain_end]).ok()?;
    let body = after_dbracket[domain_end + 1..].trim_start();

    let (model, message) = if let Some(after_model_key) = body.strip_prefix("model=") {
        match after_model_key.find(char::is_whitespace) {
            Some(ws_idx) if ws_idx > 0 => (
                Some(&after_model_key[..ws_idx]),
                after_model_key[ws_idx..].trim_start(),
            ),
            None if !after_model_key.is_empty() => (Some(after_model_key), ""),
            _ => (None, body),
        }
    } else {
        (None, body)
    };

    Some(ParsedLogLine {
        level,
        domain,
        model,
        message,
    })
}

/// Emit an `ERROR` log line for a Genie subsystem domain.
#[macro_export]
macro_rules! log_error {
    ($domain:expr, model = $model:expr, $($arg:tt)+) => {{
        if $crate::log::is_enabled($crate::log::LogLevel::Error) {
            $crate::log::emit(
                $crate::log::LogLevel::Error,
                $domain,
                Some($model.as_ref()),
                format_args!($($arg)+),
            );
        }
    }};
    ($domain:expr, $($arg:tt)+) => {{
        if $crate::log::is_enabled($crate::log::LogLevel::Error) {
            $crate::log::emit(
                $crate::log::LogLevel::Error,
                $domain,
                None,
                format_args!($($arg)+),
            );
        }
    }};
}

/// Emit a `WARN` log line for a Genie subsystem domain.
#[macro_export]
macro_rules! log_warn {
    ($domain:expr, model = $model:expr, $($arg:tt)+) => {{
        if $crate::log::is_enabled($crate::log::LogLevel::Warn) {
            $crate::log::emit(
                $crate::log::LogLevel::Warn,
                $domain,
                Some($model.as_ref()),
                format_args!($($arg)+),
            );
        }
    }};
    ($domain:expr, $($arg:tt)+) => {{
        if $crate::log::is_enabled($crate::log::LogLevel::Warn) {
            $crate::log::emit(
                $crate::log::LogLevel::Warn,
                $domain,
                None,
                format_args!($($arg)+),
            );
        }
    }};
}

/// Emit an `INFO` log line for a Genie subsystem domain.
#[macro_export]
macro_rules! log_info {
    ($domain:expr, model = $model:expr, $($arg:tt)+) => {{
        if $crate::log::is_enabled($crate::log::LogLevel::Info) {
            $crate::log::emit(
                $crate::log::LogLevel::Info,
                $domain,
                Some($model.as_ref()),
                format_args!($($arg)+),
            );
        }
    }};
    ($domain:expr, $($arg:tt)+) => {{
        if $crate::log::is_enabled($crate::log::LogLevel::Info) {
            $crate::log::emit(
                $crate::log::LogLevel::Info,
                $domain,
                None,
                format_args!($($arg)+),
            );
        }
    }};
}

/// Emit a `DEBUG` log line for a Genie subsystem domain.
#[macro_export]
macro_rules! log_debug {
    ($domain:expr, model = $model:expr, $($arg:tt)+) => {{
        if $crate::log::is_enabled($crate::log::LogLevel::Debug) {
            $crate::log::emit(
                $crate::log::LogLevel::Debug,
                $domain,
                Some($model.as_ref()),
                format_args!($($arg)+),
            );
        }
    }};
    ($domain:expr, $($arg:tt)+) => {{
        if $crate::log::is_enabled($crate::log::LogLevel::Debug) {
            $crate::log::emit(
                $crate::log::LogLevel::Debug,
                $domain,
                None,
                format_args!($($arg)+),
            );
        }
    }};
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_structured_lines_with_and_without_model() {
        let with_model =
            parse_structured_line("[INFO] [scheduler] model=qwen4 waking on demand").unwrap();
        assert_eq!(with_model.level, LogLevel::Info);
        assert_eq!(with_model.domain, LogDomain::Scheduler);
        assert_eq!(with_model.model, Some("qwen4"));
        assert_eq!(with_model.message, "waking on demand");

        let without_model =
            parse_structured_line("[WARN] [speculative] drafter skipped: missing config").unwrap();
        assert_eq!(without_model.level, LogLevel::Warn);
        assert_eq!(without_model.domain, LogDomain::Speculative);
        assert_eq!(without_model.model, None);
        assert_eq!(without_model.message, "drafter skipped: missing config");

        assert!(parse_structured_line("genie: legacy unstructured line").is_none());
    }

    #[test]
    fn domain_parser_accepts_canonical_names_and_spec_alias() {
        for domain in LogDomain::ALL {
            assert_eq!(LogDomain::parse(domain.as_str()).unwrap(), domain);
        }
        assert_eq!(LogDomain::parse("spec").unwrap(), LogDomain::Speculative);
        assert!(LogDomain::parse("unknown").is_err());
    }
}
