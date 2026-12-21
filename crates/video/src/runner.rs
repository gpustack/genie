//! Out-of-process isolated subprocess runner and helper stdio entrypoint.
//!
//! Spawns `std::env::current_exe()` with [`HELPER_SUBCOMMAND`] (`__decode-video`)
//! so malformed bitstreams, AVFoundation decoder faults, and memory spikes stay
//! strictly isolated from the inference server process and are terminated on
//! wall-clock timeout.

use std::io::{Cursor, Read};
use std::process::{Command, Stdio};
use std::thread;
use std::time::{Duration, Instant};

use crate::ipc::{
    max_response_wire_bytes, read_request, read_response, write_request, write_response,
};
use crate::limits::{VideoDecodeError, VideoDecodeLimits};
use crate::{decode_video_in_process, DecodedVideo};

/// Hidden CLI subcommand passed to `std::env::current_exe()` for isolated
/// out-of-process video decoding (wired in `crates/genie` in T8).
pub const HELPER_SUBCOMMAND: &str = "__decode-video";

const MAX_STDERR_BYTES: u64 = 16 * 1024;
const WAIT_POLL_INTERVAL: Duration = Duration::from_millis(5);

/// Decodes an MP4/QuickTime payload in an isolated child process by invoking
/// `std::env::current_exe()` with [`HELPER_SUBCOMMAND`] (`__decode-video`).
///
/// Enforces `limits.max_input_bytes`, `limits.validate()`, and container magic
/// checks in the parent before spawning a subprocess, bounds child stdout/stderr
/// reads, and kills + reaps the helper process if `limits.timeout_ms` expires.
pub fn decode_video_isolated(
    bytes: &[u8],
    limits: &VideoDecodeLimits,
) -> Result<DecodedVideo, VideoDecodeError> {
    let exe = std::env::current_exe().map_err(|err| VideoDecodeError::Io {
        reason: format!("failed to resolve current executable for video helper: {err}"),
    })?;
    let mut command = Command::new(exe);
    command.arg(HELPER_SUBCOMMAND);
    decode_video_with_command(&mut command, bytes, limits)
}

/// Decodes an MP4/QuickTime payload using an explicit child [`Command`].
///
/// Used directly by [`decode_video_isolated`] and exposed so callers and tests
/// can verify helper isolation and wall-clock timeout termination cleanly.
pub fn decode_video_with_command(
    command: &mut Command,
    bytes: &[u8],
    limits: &VideoDecodeLimits,
) -> Result<DecodedVideo, VideoDecodeError> {
    limits.validate()?;
    if bytes.len() > limits.max_input_bytes {
        return Err(VideoDecodeError::InputTooLarge {
            limit_bytes: limits.max_input_bytes,
            demand_bytes: bytes.len(),
        });
    }
    let _ = crate::container::sniff_container_format(bytes)?;

    command
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());

    let mut child = command.spawn().map_err(|err| VideoDecodeError::Io {
        reason: format!("failed to spawn video decode helper: {err}"),
    })?;

    let mut stdin = child.stdin.take().ok_or_else(|| VideoDecodeError::Io {
        reason: "video decode helper stdin pipe missing".to_owned(),
    })?;
    let stdout = child.stdout.take().ok_or_else(|| VideoDecodeError::Io {
        reason: "video decode helper stdout pipe missing".to_owned(),
    })?;
    let stderr = child.stderr.take().ok_or_else(|| VideoDecodeError::Io {
        reason: "video decode helper stderr pipe missing".to_owned(),
    })?;

    let payload = bytes.to_vec();
    let limits_copy = *limits;
    let max_wire = max_response_wire_bytes(limits);

    let writer_handle = thread::spawn(move || {
        let res = write_request(&mut stdin, &limits_copy, &payload);
        drop(stdin);
        res
    });

    let stdout_handle = thread::spawn(move || {
        let mut buf = Vec::new();
        let read_res = stdout
            .take(max_wire.saturating_add(1))
            .read_to_end(&mut buf);
        (read_res, buf)
    });

    let stderr_handle = thread::spawn(move || {
        let mut buf = Vec::new();
        let _ = stderr.take(MAX_STDERR_BYTES).read_to_end(&mut buf);
        let truncated = buf.len() as u64 >= MAX_STDERR_BYTES;
        (buf, truncated)
    });

    let deadline = Instant::now() + Duration::from_millis(limits.timeout_ms);
    let mut timed_out = false;
    let status = loop {
        match child.try_wait() {
            Ok(Some(status)) => break Some(status),
            Ok(None) => {
                if Instant::now() >= deadline {
                    timed_out = true;
                    let _ = child.kill();
                    let _ = child.wait();
                    break None;
                }
                let remaining = deadline.saturating_duration_since(Instant::now());
                thread::sleep(WAIT_POLL_INTERVAL.min(remaining));
            }
            Err(err) => {
                let _ = child.kill();
                let _ = child.wait();
                let _ = writer_handle.join();
                let _ = stdout_handle.join();
                let _ = stderr_handle.join();
                return Err(VideoDecodeError::Io {
                    reason: format!("failed waiting on video decode helper: {err}"),
                });
            }
        }
    };

    let writer_result = writer_handle.join();
    let stdout_result = stdout_handle.join();
    let (stderr_bytes, stderr_truncated) = stderr_handle.join().unwrap_or_default();

    if timed_out {
        if let Ok(Err(VideoDecodeError::Io { reason })) = &writer_result {
            if !reason.contains("Broken pipe") && !reason.contains("EPIPE") {
                return Err(VideoDecodeError::Io {
                    reason: format!("failed writing request to video decode helper: {reason}"),
                });
            }
        }
        return Err(VideoDecodeError::TimedOut {
            timeout_ms: limits.timeout_ms,
        });
    }

    let (stdout_io, stdout_bytes) = stdout_result.map_err(|_| VideoDecodeError::HelperCrashed {
        detail: "stdout reader thread panicked".to_owned(),
    })?;
    stdout_io.map_err(|err| VideoDecodeError::Io {
        reason: format!("failed reading helper stdout: {err}"),
    })?;

    if stdout_bytes.len() as u64 > max_wire {
        return Err(VideoDecodeError::DecodedBytesExceeded {
            limit_bytes: limits.max_decoded_bytes,
            demand_bytes: stdout_bytes.len() as u64,
        });
    }

    if !stdout_bytes.is_empty() {
        let mut cursor = Cursor::new(stdout_bytes.as_slice());
        return read_response(&mut cursor, limits);
    }

    if let Ok(Err(VideoDecodeError::Io { reason })) = writer_result {
        if !reason.contains("Broken pipe") && !reason.contains("EPIPE") {
            return Err(VideoDecodeError::Io {
                reason: format!("failed writing request to video decode helper: {reason}"),
            });
        }
    }

    let mut stderr_text = String::from_utf8_lossy(&stderr_bytes).trim().to_owned();
    if stderr_truncated {
        stderr_text.push_str(" ...(stderr truncated at 16 KiB)");
    }
    let detail = match status {
        Some(exit) => {
            if stderr_text.is_empty() {
                format!("helper exited with {exit} and empty stdout")
            } else {
                format!("helper exited with {exit}: {stderr_text}")
            }
        }
        None => "helper exited without status".to_owned(),
    };
    Err(VideoDecodeError::HelperCrashed { detail })
}

/// Executes the helper side of `genie __decode-video`: reads one bounded binary
/// request from `stdin`, runs [`decode_video_in_process`], writes the structured
/// binary response to `stdout`, and returns a process exit code (`0` when a
/// structured response was written).
pub fn run_helper_stdio() -> i32 {
    let mut stdin = std::io::stdin().lock();
    let mut stdout = std::io::stdout().lock();

    let result = match read_request(&mut stdin) {
        Ok((limits, payload)) => decode_video_in_process(&payload, &limits),
        Err(err) => Err(err),
    };

    match write_response(&mut stdout, &result) {
        Ok(()) => 0,
        Err(_) => 2,
    }
}
