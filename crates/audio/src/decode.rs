use std::io::Cursor;
use std::sync::OnceLock;

use symphonia::core::codecs::audio::AudioDecoderOptions;
use symphonia::core::codecs::registry::CodecRegistry;
use symphonia::core::common::Tier;
use symphonia::core::errors::Error as SymphoniaError;
use symphonia::core::formats::probe::Hint;
use symphonia::core::formats::{FormatOptions, TrackType};
use symphonia::core::io::MediaSourceStream;
use symphonia::core::meta::MetadataOptions;
use symphonia_opus::OpusDecoder;

use crate::error::AudioError;
use crate::mel::{DEFAULT_HOP_LENGTH, MIN_VALID_MEL_FRAMES};
use crate::resample::{resample_to_16khz, MAX_SAMPLE_RATE_HZ};

/// Target ASR sample rate in Hz (`16 kHz`).
pub const TARGET_SAMPLE_RATE_HZ: u32 = 16_000;

/// Default maximum allowed decoded audio duration in seconds (2 hours).
pub const DEFAULT_MAX_AUDIO_SECS: u64 = 7_200;

/// Minimum required decoded output samples at `16 kHz` (`2` Mel frames = `320` samples).
pub const MIN_AUDIO_SAMPLES: usize = MIN_VALID_MEL_FRAMES * DEFAULT_HOP_LENGTH;

/// Maximum consecutive `ResetRequired` retries permitted without decoding a packet,
/// guarding against crafted chained-Ogg streams triggering infinite loops.
const MAX_CONSECUTIVE_RESETS: usize = 16;

/// Options controlling audio decoding limits.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DecodeOptions {
    /// Maximum allowed decoded audio duration in seconds, enforced during packet decoding
    /// before unbounded PCM memory can be allocated.
    pub max_duration_secs: u64,
    /// Minimum required decoded output sample count at `16 kHz`.
    /// Defaults to [`MIN_AUDIO_SAMPLES`] (`320` samples / `2` Mel frames).
    pub min_samples: usize,
}

impl Default for DecodeOptions {
    fn default() -> Self {
        Self {
            max_duration_secs: DEFAULT_MAX_AUDIO_SECS,
            min_samples: MIN_AUDIO_SAMPLES,
        }
    }
}

impl DecodeOptions {
    /// Updates the maximum allowed decoded duration in seconds.
    pub fn with_max_duration_secs(mut self, max_duration_secs: u64) -> Self {
        self.max_duration_secs = max_duration_secs;
        self
    }

    /// Updates the minimum required output samples at `16 kHz`.
    pub fn with_min_samples(mut self, min_samples: usize) -> Self {
        self.min_samples = min_samples;
        self
    }
}

/// Decoded, mono-downmixed, `16 kHz` FP32 PCM audio.
#[derive(Debug, Clone, PartialEq)]
pub struct DecodedAudio {
    /// Mono `16 kHz` FP32 PCM samples normalized to approximately `[-1.0, 1.0]`.
    pub samples: Vec<f32>,
    /// Output sample rate in Hz (always [`TARGET_SAMPLE_RATE_HZ`]).
    pub sample_rate_hz: u32,
    /// Original track sample rate in Hz prior to resampling.
    pub source_sample_rate_hz: u32,
    /// Original channel count prior to arithmetic-mean mono downmixing.
    pub source_channels: usize,
    /// Decoded duration in seconds (`samples.len() as f64 / 16000.0`).
    pub duration_secs: f64,
}

fn codec_registry() -> &'static CodecRegistry {
    static REGISTRY: OnceLock<CodecRegistry> = OnceLock::new();
    REGISTRY.get_or_init(|| {
        let mut registry = CodecRegistry::new();
        symphonia::default::register_enabled_codecs(&mut registry);
        registry.register_audio_decoder_at_tier::<OpusDecoder>(Tier::Fallback);
        registry
    })
}

/// Decodes multi-format audio bytes (WAV, FLAC, MP3, M4A/AAC-LC, OGG/Vorbis, OGG/Opus)
/// into mono `16 kHz` FP32 PCM using default limits ([`DecodeOptions::default`]).
pub fn decode_audio(
    bytes: &[u8],
    file_extension_hint: Option<&str>,
) -> Result<DecodedAudio, AudioError> {
    decode_audio_with_options(bytes, file_extension_hint, DecodeOptions::default())
}

/// Decodes multi-format audio bytes into mono `16 kHz` FP32 PCM with explicit options.
///
/// Multi-channel streams are downmixed to mono via exact channel arithmetic mean
/// **before** resampling. A streaming decoded sample cap is enforced on every packet
/// so compressed silence bombs are rejected before unbounded memory allocation.
///
/// This helper clones `bytes` into an owned buffer; callers that already hold an owned
/// `Vec<u8>` should prefer the zero-clone [`decode_audio_owned_with_hint`].
pub fn decode_audio_with_options(
    bytes: &[u8],
    file_extension_hint: Option<&str>,
    options: DecodeOptions,
) -> Result<DecodedAudio, AudioError> {
    decode_audio_owned_with_hint(bytes.to_vec(), file_extension_hint, &options)
}

/// Decodes an owned audio byte buffer into mono `16 kHz` FP32 PCM without cloning the
/// input buffer (useful for large HTTP multipart uploads up to 100 MiB).
pub fn decode_audio_owned(
    bytes: Vec<u8>,
    options: &DecodeOptions,
) -> Result<DecodedAudio, AudioError> {
    decode_audio_owned_with_hint(bytes, None, options)
}

/// Decodes an owned audio byte buffer with an optional file-extension probe hint and
/// explicit [`DecodeOptions`], consuming `bytes` directly without cloning.
pub fn decode_audio_owned_with_hint(
    bytes: Vec<u8>,
    file_extension_hint: Option<&str>,
    options: &DecodeOptions,
) -> Result<DecodedAudio, AudioError> {
    if bytes.is_empty() {
        return Err(AudioError::EmptyInput);
    }
    if options.max_duration_secs == 0 {
        return Err(AudioError::InvalidConfig {
            reason: "max_duration_secs must be greater than zero".to_string(),
        });
    }

    let mut hint = Hint::new();
    if let Some(ext) = file_extension_hint {
        let cleaned = ext.trim().trim_start_matches('.');
        if !cleaned.is_empty() {
            hint.with_extension(cleaned);
        }
    }

    let known_magic = looks_like_known_container_magic(&bytes);
    let cursor = Cursor::new(bytes);
    let mss = MediaSourceStream::new(Box::new(cursor), Default::default());
    let mut format = symphonia::default::get_probe()
        .probe(
            &hint,
            mss,
            FormatOptions::default(),
            MetadataOptions::default(),
        )
        .map_err(|err| classify_probe_error(err, known_magic))?;

    let track =
        format
            .default_track(TrackType::Audio)
            .ok_or_else(|| AudioError::UnsupportedFormat {
                reason: "container does not contain an audio track".to_string(),
            })?;
    let track_id = track.id;
    let codec_params = track
        .codec_params
        .as_ref()
        .and_then(|params| params.audio())
        .ok_or_else(|| AudioError::UnsupportedFormat {
            reason: "default track does not carry audio codec parameters".to_string(),
        })?
        .clone();

    let mut decoder = codec_registry()
        .make_audio_decoder(&codec_params, &AudioDecoderOptions::default())
        .map_err(|err| match err {
            SymphoniaError::Unsupported(msg) => AudioError::UnsupportedFormat {
                reason: msg.to_string(),
            },
            other => AudioError::CorruptStream {
                reason: other.to_string(),
            },
        })?;

    let mut source_sample_rate_hz = codec_params.sample_rate;
    let mut source_channels: Option<usize> = codec_params.channels.as_ref().map(|c| c.count());
    let mut mono_source: Vec<f32> = Vec::new();
    let mut planar_scratch: Vec<Vec<f32>> = Vec::new();
    let mut decoded_packets: usize = 0;
    let mut consecutive_resets: usize = 0;

    loop {
        let packet = match format.next_packet() {
            Ok(Some(pkt)) => pkt,
            Ok(None) => break,
            Err(SymphoniaError::ResetRequired) => {
                consecutive_resets += 1;
                if consecutive_resets > MAX_CONSECUTIVE_RESETS {
                    return Err(AudioError::CorruptStream {
                        reason: format!(
                            "stream exceeded maximum consecutive reset retries ({MAX_CONSECUTIVE_RESETS})"
                        ),
                    });
                }
                decoder.reset();
                continue;
            }
            Err(SymphoniaError::IoError(io_err))
                if io_err.kind() == std::io::ErrorKind::UnexpectedEof =>
            {
                if decoded_packets == 0 {
                    return Err(AudioError::CorruptStream {
                        reason: format!("unexpected end of stream: {io_err}"),
                    });
                }
                break;
            }
            Err(err) => {
                return Err(AudioError::CorruptStream {
                    reason: format!("failed reading packet: {err}"),
                });
            }
        };

        if packet.track_id != track_id {
            continue;
        }

        let decoded = match decoder.decode(&packet) {
            Ok(buf) => buf,
            Err(SymphoniaError::DecodeError(msg)) => {
                return Err(AudioError::CorruptStream {
                    reason: format!("codec decode error: {msg}"),
                });
            }
            Err(SymphoniaError::ResetRequired) => {
                consecutive_resets += 1;
                if consecutive_resets > MAX_CONSECUTIVE_RESETS {
                    return Err(AudioError::CorruptStream {
                        reason: format!(
                            "decoder exceeded maximum consecutive reset retries ({MAX_CONSECUTIVE_RESETS})"
                        ),
                    });
                }
                decoder.reset();
                continue;
            }
            Err(SymphoniaError::Unsupported(msg)) => {
                return Err(AudioError::UnsupportedFormat {
                    reason: msg.to_string(),
                });
            }
            Err(err) => {
                return Err(AudioError::CorruptStream {
                    reason: format!("decode failed: {err}"),
                });
            }
        };

        let total_frames = decoded.frames();
        if total_frames == 0 {
            continue;
        }
        // Clear reset budget only after a packet yields non-zero decoded frames so a
        // pathological stream cannot alternate `ResetRequired` and zero-frame packets
        // to bypass `MAX_CONSECUTIVE_RESETS`.
        consecutive_resets = 0;
        decoded_packets += 1;

        let spec = decoded.spec();
        let rate_hz = spec.rate();
        let channels = spec.channels().count();
        if rate_hz == 0 || rate_hz > MAX_SAMPLE_RATE_HZ {
            return Err(AudioError::CorruptStream {
                reason: format!("invalid source sample rate: {rate_hz} Hz"),
            });
        }
        if channels == 0 {
            return Err(AudioError::CorruptStream {
                reason: "audio packet reports zero channels".to_string(),
            });
        }

        match source_sample_rate_hz {
            None => source_sample_rate_hz = Some(rate_hz),
            Some(prev) if prev != rate_hz => {
                return Err(AudioError::CorruptStream {
                    reason: format!(
                        "mid-stream sample rate change ({prev} Hz -> {rate_hz} Hz) is not supported"
                    ),
                });
            }
            Some(_) => {}
        }
        match source_channels {
            None => source_channels = Some(channels),
            Some(prev) if prev != channels => {
                return Err(AudioError::CorruptStream {
                    reason: format!(
                        "mid-stream channel count change ({prev} -> {channels}) is not supported"
                    ),
                });
            }
            Some(_) => {}
        }

        // Apply packet-level gapless start/end trimming when the codec did not already trim
        // internally (e.g. RFC 7845 Opus pre-skip and end-padding).
        let (frame_start, frame_end) = compute_packet_frame_range(
            total_frames,
            packet.trim_start.get(),
            packet.trim_end.get(),
        );
        let kept_frames = frame_end.saturating_sub(frame_start);
        if kept_frames == 0 {
            continue;
        }

        // Enforce streaming duration cap BEFORE growing the PCM buffer.
        let max_source_samples = options.max_duration_secs.saturating_mul(u64::from(rate_hz));
        let next_total_samples = (mono_source.len() as u64).saturating_add(kept_frames as u64);
        if next_total_samples > max_source_samples {
            let max_target_samples = options
                .max_duration_secs
                .saturating_mul(u64::from(TARGET_SAMPLE_RATE_HZ))
                as usize;
            return Err(AudioError::TooLong {
                max_duration_secs: options.max_duration_secs,
                max_samples: max_target_samples,
                sample_rate_hz: TARGET_SAMPLE_RATE_HZ,
            });
        }

        decoded.copy_to_vecs_planar::<f32>(&mut planar_scratch);
        append_downmixed_mono(
            &mut mono_source,
            &planar_scratch,
            channels,
            frame_start,
            frame_end,
        )?;
    }

    if mono_source.is_empty() {
        return Err(AudioError::EmptyInput);
    }

    let source_rate_hz = source_sample_rate_hz.ok_or_else(|| AudioError::CorruptStream {
        reason: "missing audio sample rate".to_string(),
    })?;
    let source_ch = source_channels.ok_or_else(|| AudioError::CorruptStream {
        reason: "missing audio channel count".to_string(),
    })?;

    let samples = resample_to_16khz(&mono_source, source_rate_hz)?;

    let max_target_samples = options
        .max_duration_secs
        .saturating_mul(u64::from(TARGET_SAMPLE_RATE_HZ)) as usize;
    if samples.len() > max_target_samples {
        return Err(AudioError::TooLong {
            max_duration_secs: options.max_duration_secs,
            max_samples: max_target_samples,
            sample_rate_hz: TARGET_SAMPLE_RATE_HZ,
        });
    }

    if samples.len() < options.min_samples {
        return Err(AudioError::TooShort {
            actual_samples: samples.len(),
            min_samples: options.min_samples,
            sample_rate_hz: TARGET_SAMPLE_RATE_HZ,
        });
    }

    let duration_secs = (samples.len() as f64) / f64::from(TARGET_SAMPLE_RATE_HZ);

    Ok(DecodedAudio {
        samples,
        sample_rate_hz: TARGET_SAMPLE_RATE_HZ,
        source_sample_rate_hz: source_rate_hz,
        source_channels: source_ch,
        duration_secs,
    })
}

fn compute_packet_frame_range(
    decoded_frames: usize,
    trim_start: u64,
    trim_end: u64,
) -> (usize, usize) {
    if trim_start > 0 || trim_end > 0 {
        let start = usize::try_from(trim_start)
            .unwrap_or(usize::MAX)
            .min(decoded_frames);
        let end = decoded_frames
            .saturating_sub(usize::try_from(trim_end).unwrap_or(usize::MAX))
            .max(start);
        return (start, end);
    }
    (0, decoded_frames)
}

fn append_downmixed_mono(
    dst: &mut Vec<f32>,
    planar: &[Vec<f32>],
    channels: usize,
    frame_start: usize,
    frame_end: usize,
) -> Result<(), AudioError> {
    let count = frame_end - frame_start;
    dst.reserve(count);
    if channels == 1 {
        for &sample in &planar[0][frame_start..frame_end] {
            if !sample.is_finite() {
                return Err(AudioError::CorruptStream {
                    reason: "decoded audio contains non-finite (NaN/Inf) sample".to_string(),
                });
            }
            dst.push(sample);
        }
        return Ok(());
    }

    let inv_channels = 1.0_f64 / (channels as f64);
    for frame in frame_start..frame_end {
        let mut sum = 0.0_f64;
        for plane in planar.iter().take(channels) {
            let sample = plane[frame];
            if !sample.is_finite() {
                return Err(AudioError::CorruptStream {
                    reason: "decoded audio contains non-finite (NaN/Inf) sample".to_string(),
                });
            }
            sum += f64::from(sample);
        }
        dst.push((sum * inv_channels) as f32);
    }
    Ok(())
}

fn classify_probe_error(err: SymphoniaError, known_magic: bool) -> AudioError {
    match err {
        SymphoniaError::Unsupported(msg) => {
            if known_magic {
                AudioError::CorruptStream {
                    reason: format!("malformed or truncated container: {msg}"),
                }
            } else {
                AudioError::UnsupportedFormat {
                    reason: msg.to_string(),
                }
            }
        }
        SymphoniaError::IoError(io_err) => AudioError::CorruptStream {
            reason: format!("truncated or unreadable audio header: {io_err}"),
        },
        other => AudioError::CorruptStream {
            reason: other.to_string(),
        },
    }
}

/// Checks if the leading bytes match a container we support so truncated headers
/// are classified as `CorruptStream` (HTTP 400) rather than `UnsupportedFormat` (HTTP 415).
fn looks_like_known_container_magic(bytes: &[u8]) -> bool {
    bytes.starts_with(b"RIFF")
        || bytes.starts_with(b"fLaC")
        || bytes.starts_with(b"OggS")
        || bytes.starts_with(b"ID3")
        || (bytes.len() >= 8 && &bytes[4..8] == b"ftyp")
}

#[cfg(test)]
mod tests {
    use super::compute_packet_frame_range;

    #[test]
    fn compute_packet_frame_range_trims_short_final_and_zero_block_dur_packets() {
        // Short final packet (e.g. decoded_frames < block_dur or block_dur == 0):
        // trimming must still apply and clamp safely.
        assert_eq!(compute_packet_frame_range(480, 0, 120), (0, 360));
        assert_eq!(compute_packet_frame_range(480, 60, 120), (60, 360));

        // Trim values larger than decoded_frames collapse cleanly to an empty slice.
        assert_eq!(compute_packet_frame_range(100, 80, 50), (80, 80));
        assert_eq!(compute_packet_frame_range(100, 200, 0), (100, 100));
        assert_eq!(compute_packet_frame_range(100, 0, 200), (0, 0));

        // Zero trim preserves the full packet.
        assert_eq!(compute_packet_frame_range(960, 0, 0), (0, 960));
    }
}
