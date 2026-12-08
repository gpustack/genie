//! Minimal structured stderr logger for `crates/server`, matching Genie's
//! canonical `[LEVEL] [server] [model=<name>] <message>` wire format without
//! adding cross-crate dependencies to the HTTP server layer.

use std::fmt;
use std::sync::atomic::{AtomicU8, Ordering};

const LOG_LEVEL_ENV: &str = "GENIE_LOG_LEVEL";

/// Ordered server log levels mirroring `metal::log::LogLevel`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
#[repr(u8)]
pub enum ServerLogLevel {
    Error = 1,
    Warn = 2,
    Info = 3,
    Debug = 4,
}

impl ServerLogLevel {
    fn from_u8(raw: u8) -> Self {
        match raw {
            1 => Self::Error,
            2 => Self::Warn,
            4 => Self::Debug,
            _ => Self::Info,
        }
    }

    fn tag(self) -> &'static str {
        match self {
            Self::Error => "ERROR",
            Self::Warn => "WARN",
            Self::Info => "INFO",
            Self::Debug => "DEBUG",
        }
    }
}

static SERVER_MAX_LEVEL: AtomicU8 = AtomicU8::new(0);

fn load_or_init_level() -> ServerLogLevel {
    let raw = SERVER_MAX_LEVEL.load(Ordering::Relaxed);
    if raw != 0 {
        return ServerLogLevel::from_u8(raw);
    }
    let parsed = std::env::var(LOG_LEVEL_ENV)
        .ok()
        .map(|s| match s.trim().to_ascii_lowercase().as_str() {
            "error" | "err" | "fault" => ServerLogLevel::Error,
            "warn" | "warning" => ServerLogLevel::Warn,
            "debug" => ServerLogLevel::Debug,
            _ => ServerLogLevel::Info,
        })
        .unwrap_or(ServerLogLevel::Info);
    let _ =
        SERVER_MAX_LEVEL.compare_exchange(0, parsed as u8, Ordering::Relaxed, Ordering::Relaxed);
    ServerLogLevel::from_u8(SERVER_MAX_LEVEL.load(Ordering::Relaxed))
}

/// Set the active log threshold for `crates/server`.
pub fn set_max_level(level: ServerLogLevel) {
    SERVER_MAX_LEVEL.store(level as u8, Ordering::Relaxed);
}

#[inline]
pub(crate) fn is_enabled(level: ServerLogLevel) -> bool {
    level <= load_or_init_level()
}

pub(crate) fn emit(level: ServerLogLevel, model: Option<&str>, args: fmt::Arguments<'_>) {
    if !is_enabled(level) {
        return;
    }
    match model.map(str::trim).filter(|m| !m.is_empty()) {
        Some(model_name) => eprintln!("[{}] [server] model={model_name} {args}", level.tag()),
        None => eprintln!("[{}] [server] {args}", level.tag()),
    }
}

macro_rules! server_error {
    ($($arg:tt)+) => {{
        if $crate::log::is_enabled($crate::log::ServerLogLevel::Error) {
            $crate::log::emit($crate::log::ServerLogLevel::Error, None, format_args!($($arg)+));
        }
    }};
}

macro_rules! server_warn {
    ($($arg:tt)+) => {{
        if $crate::log::is_enabled($crate::log::ServerLogLevel::Warn) {
            $crate::log::emit($crate::log::ServerLogLevel::Warn, None, format_args!($($arg)+));
        }
    }};
}

macro_rules! server_info {
    ($($arg:tt)+) => {{
        if $crate::log::is_enabled($crate::log::ServerLogLevel::Info) {
            $crate::log::emit($crate::log::ServerLogLevel::Info, None, format_args!($($arg)+));
        }
    }};
}

macro_rules! server_debug {
    (model = $model:expr, $($arg:tt)+) => {{
        if $crate::log::is_enabled($crate::log::ServerLogLevel::Debug) {
            $crate::log::emit($crate::log::ServerLogLevel::Debug, Some($model.as_ref()), format_args!($($arg)+));
        }
    }};
}

pub(crate) use {server_debug, server_error, server_info, server_warn};
