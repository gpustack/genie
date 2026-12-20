use std::f32::consts::PI;

use audio::{
    decode_audio, decode_audio_owned, decode_audio_owned_with_hint, decode_audio_with_options,
    extract_log_mel, is_chinese_or_japanese_script, is_cjk_or_kana_char, join_chunk_texts,
    resample_mono, resample_to_16khz, split_audio_chunks, split_audio_chunks_with_config,
    AudioError, ChunkConfig, CohereAsrFeatureExtractor, DecodeOptions, LogMelConfig,
    MAX_SAMPLE_RATE_HZ, MIN_AUDIO_SAMPLES, TARGET_SAMPLE_RATE_HZ,
};

const FIXTURE_FLAC_48K_STEREO: &[u8] = include_bytes!("fixtures/tone_48k_stereo.flac");
const FIXTURE_MP3_44K1_STEREO: &[u8] = include_bytes!("fixtures/tone_44k1_stereo.mp3");
const FIXTURE_M4A_44K1_STEREO: &[u8] = include_bytes!("fixtures/tone_44k1_stereo.m4a");
const FIXTURE_OGG_VORBIS_24K_MONO: &[u8] = include_bytes!("fixtures/tone_24k_mono.ogg");
const FIXTURE_OGG_OPUS_48K_STEREO: &[u8] = include_bytes!("fixtures/tone_48k_stereo.opus");
const FIXTURE_SILENCE_60S_FLAC: &[u8] = include_bytes!("fixtures/silence_60s.flac");

/// Builds a synthetic WAV file from per-channel planar FP32 samples (`[-1.0, 1.0]`).
fn encode_wav_pcm16(channels: &[Vec<f32>], sample_rate_hz: u32) -> Vec<u8> {
    let num_channels = channels.len() as u16;
    let num_frames = channels[0].len();
    let bits_per_sample: u16 = 16;
    let block_align = num_channels * (bits_per_sample / 8);
    let byte_rate = sample_rate_hz * u32::from(block_align);
    let data_bytes = (num_frames * usize::from(block_align)) as u32;

    let mut out = Vec::with_capacity(44 + data_bytes as usize);
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&(36 + data_bytes).to_le_bytes());
    out.extend_from_slice(b"WAVE");
    out.extend_from_slice(b"fmt ");
    out.extend_from_slice(&16u32.to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes()); // PCM
    out.extend_from_slice(&num_channels.to_le_bytes());
    out.extend_from_slice(&sample_rate_hz.to_le_bytes());
    out.extend_from_slice(&byte_rate.to_le_bytes());
    out.extend_from_slice(&block_align.to_le_bytes());
    out.extend_from_slice(&bits_per_sample.to_le_bytes());
    out.extend_from_slice(b"data");
    out.extend_from_slice(&data_bytes.to_le_bytes());

    for frame in 0..num_frames {
        for ch in channels {
            let clamped = ch[frame].clamp(-1.0, 1.0);
            let sample = (clamped * 32767.0).round() as i16;
            out.extend_from_slice(&sample.to_le_bytes());
        }
    }
    out
}

fn encode_wav_pcm24(samples: &[f32], sample_rate_hz: u32) -> Vec<u8> {
    let num_channels: u16 = 1;
    let bits_per_sample: u16 = 24;
    let block_align = num_channels * 3;
    let byte_rate = sample_rate_hz * u32::from(block_align);
    let data_bytes = (samples.len() * 3) as u32;

    let mut out = Vec::with_capacity(44 + data_bytes as usize);
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&(36 + data_bytes).to_le_bytes());
    out.extend_from_slice(b"WAVE");
    out.extend_from_slice(b"fmt ");
    out.extend_from_slice(&16u32.to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes()); // PCM
    out.extend_from_slice(&num_channels.to_le_bytes());
    out.extend_from_slice(&sample_rate_hz.to_le_bytes());
    out.extend_from_slice(&byte_rate.to_le_bytes());
    out.extend_from_slice(&block_align.to_le_bytes());
    out.extend_from_slice(&bits_per_sample.to_le_bytes());
    out.extend_from_slice(b"data");
    out.extend_from_slice(&data_bytes.to_le_bytes());

    for &s in samples {
        let clamped = s.clamp(-1.0, 1.0);
        let val = (clamped * 8_388_607.0).round() as i32;
        let le = val.to_le_bytes();
        out.extend_from_slice(&le[0..3]);
    }
    out
}

fn encode_wav_ieee_f32_channels(channels: &[Vec<f32>], sample_rate_hz: u32) -> Vec<u8> {
    let num_channels = channels.len() as u16;
    let num_frames = channels[0].len();
    let bits_per_sample: u16 = 32;
    let block_align = num_channels * 4;
    let byte_rate = sample_rate_hz * u32::from(block_align);
    let data_bytes = (num_frames * usize::from(block_align)) as u32;

    let mut out = Vec::with_capacity(44 + data_bytes as usize);
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&(36 + data_bytes).to_le_bytes());
    out.extend_from_slice(b"WAVE");
    out.extend_from_slice(b"fmt ");
    out.extend_from_slice(&16u32.to_le_bytes());
    out.extend_from_slice(&3u16.to_le_bytes()); // IEEE float
    out.extend_from_slice(&num_channels.to_le_bytes());
    out.extend_from_slice(&sample_rate_hz.to_le_bytes());
    out.extend_from_slice(&byte_rate.to_le_bytes());
    out.extend_from_slice(&block_align.to_le_bytes());
    out.extend_from_slice(&bits_per_sample.to_le_bytes());
    out.extend_from_slice(b"data");
    out.extend_from_slice(&data_bytes.to_le_bytes());

    for frame in 0..num_frames {
        for ch in channels {
            out.extend_from_slice(&ch[frame].to_le_bytes());
        }
    }
    out
}

fn encode_wav_ieee_f32(samples: &[f32], sample_rate_hz: u32) -> Vec<u8> {
    encode_wav_ieee_f32_channels(&[samples.to_vec()], sample_rate_hz)
}

fn sine_wave(freq_hz: f32, sample_rate_hz: u32, duration_secs: f32, amplitude: f32) -> Vec<f32> {
    let n = (duration_secs * sample_rate_hz as f32).round() as usize;
    (0..n)
        .map(|i| amplitude * (2.0 * PI * freq_hz * (i as f32) / (sample_rate_hz as f32)).sin())
        .collect()
}

/// Estimates dominant frequency of a 16 kHz mono slice around the middle of the signal
/// by scanning DFT energy across candidate frequencies.
fn estimate_dominant_freq_hz(samples: &[f32], sample_rate_hz: u32) -> f32 {
    // Skip edges to avoid codec fade-in/encoder-delay transients.
    let start = samples.len() / 5;
    let end = samples.len() - start;
    let slice = &samples[start..end];
    let n = slice.len() as f64;
    let sr = f64::from(sample_rate_hz);

    let mut best_freq = 0.0_f32;
    let mut best_power = -1.0_f64;
    for freq in (100..=2000).step_by(10) {
        let f = f64::from(freq);
        let mut re = 0.0_f64;
        let mut im = 0.0_f64;
        for (i, &s) in slice.iter().enumerate() {
            let angle = 2.0 * std::f64::consts::PI * f * (i as f64) / sr;
            re += f64::from(s) * angle.cos();
            im -= f64::from(s) * angle.sin();
        }
        let power = (re * re + im * im) / (n * n);
        if power > best_power {
            best_power = power;
            best_freq = freq as f32;
        }
    }
    best_freq
}

#[test]
fn decode_wav_pcm16_pcm24_and_f32_roundtrip() {
    let reference = sine_wave(440.0, TARGET_SAMPLE_RATE_HZ, 0.25, 0.5);

    let wav16 = encode_wav_pcm16(std::slice::from_ref(&reference), TARGET_SAMPLE_RATE_HZ);
    let dec16 = decode_audio(&wav16, Some("wav")).expect("PCM16 WAV should decode");
    assert_eq!(dec16.sample_rate_hz, TARGET_SAMPLE_RATE_HZ);
    assert_eq!(dec16.source_sample_rate_hz, TARGET_SAMPLE_RATE_HZ);
    assert_eq!(dec16.source_channels, 1);
    assert_eq!(dec16.samples.len(), reference.len());
    let max_diff16 = dec16
        .samples
        .iter()
        .zip(&reference)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f32, f32::max);
    assert!(
        max_diff16 < 1e-4,
        "PCM16 WAV roundtrip max diff {max_diff16}"
    );

    let wav24 = encode_wav_pcm24(&reference, TARGET_SAMPLE_RATE_HZ);
    let dec24 = decode_audio(&wav24, Some("wav")).expect("PCM24 WAV should decode");
    assert_eq!(dec24.samples.len(), reference.len());
    let max_diff24 = dec24
        .samples
        .iter()
        .zip(&reference)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f32, f32::max);
    assert!(
        max_diff24 < 1e-5,
        "PCM24 WAV roundtrip max diff {max_diff24}"
    );

    let wav32 = encode_wav_ieee_f32(&reference, TARGET_SAMPLE_RATE_HZ);
    let dec32 = decode_audio(&wav32, Some("wav")).expect("IEEE F32 WAV should decode");
    assert_eq!(dec32.samples.len(), reference.len());
    let max_diff32 = dec32
        .samples
        .iter()
        .zip(&reference)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f32, f32::max);
    assert!(
        max_diff32 < 1e-7,
        "IEEE F32 WAV roundtrip max diff {max_diff32}"
    );
}

#[test]
fn decode_stereo_downmix_uses_exact_arithmetic_mean_before_resampling() {
    // Opposite-phase channels at 48 kHz must cancel to 0 when averaged before resampling.
    let left = sine_wave(440.0, 48_000, 0.25, 0.75);
    let right: Vec<f32> = left.iter().map(|&x| -x).collect();
    let wav_cancel = encode_wav_pcm16(&[left, right], 48_000);
    let dec_cancel = decode_audio(&wav_cancel, Some("wav")).expect("stereo WAV should decode");
    assert_eq!(dec_cancel.source_channels, 2);
    assert_eq!(dec_cancel.source_sample_rate_hz, 48_000);
    assert_eq!(dec_cancel.samples.len(), 4_000);
    let max_abs = dec_cancel
        .samples
        .iter()
        .map(|x| x.abs())
        .fold(0.0_f32, f32::max);
    assert!(
        max_abs < 1e-4,
        "opposite-phase stereo mean should cancel to ~0, got {max_abs}"
    );

    // Asymmetric constant stereo (+0.8, -0.2) -> arithmetic mean = +0.3.
    let left_dc = vec![0.8_f32; 4_000];
    let right_dc = vec![-0.2_f32; 4_000];
    let wav_dc = encode_wav_pcm16(&[left_dc, right_dc], 16_000);
    let dec_dc = decode_audio(&wav_dc, Some("wav")).expect("stereo DC WAV should decode");
    let max_dc_err = dec_dc
        .samples
        .iter()
        .map(|x| (x - 0.3).abs())
        .fold(0.0_f32, f32::max);
    assert!(
        max_dc_err < 1e-4,
        "stereo arithmetic mean should be 0.3, max err {max_dc_err}"
    );
}

#[test]
fn decode_all_compressed_formats_pure_rust() {
    type FormatCase = (
        &'static str,
        &'static [u8],
        Option<&'static str>,
        u32,
        usize,
    );
    let cases: &[FormatCase] = &[
        ("flac", FIXTURE_FLAC_48K_STEREO, Some("flac"), 48_000, 2),
        ("mp3", FIXTURE_MP3_44K1_STEREO, Some("mp3"), 44_100, 2),
        ("m4a", FIXTURE_M4A_44K1_STEREO, Some("m4a"), 44_100, 2),
        (
            "ogg_vorbis",
            FIXTURE_OGG_VORBIS_24K_MONO,
            Some("ogg"),
            24_000,
            1,
        ),
        (
            "ogg_opus",
            FIXTURE_OGG_OPUS_48K_STEREO,
            Some("opus"),
            48_000,
            2,
        ),
        // Also verify extension-less probing works for OGG/Opus and FLAC.
        (
            "ogg_opus_no_hint",
            FIXTURE_OGG_OPUS_48K_STEREO,
            None,
            48_000,
            2,
        ),
        ("flac_no_hint", FIXTURE_FLAC_48K_STEREO, None, 48_000, 2),
    ];

    for &(label, bytes, ext, expected_sr, expected_ch) in cases {
        let decoded = decode_audio(bytes, ext)
            .unwrap_or_else(|err| panic!("format {label} failed to decode: {err}"));
        assert_eq!(
            decoded.sample_rate_hz, TARGET_SAMPLE_RATE_HZ,
            "{label}: wrong output rate"
        );
        assert_eq!(
            decoded.source_sample_rate_hz, expected_sr,
            "{label}: wrong source rate"
        );
        assert_eq!(
            decoded.source_channels, expected_ch,
            "{label}: wrong source channels"
        );
        // 0.25s tone -> ~4000 samples at 16 kHz (lossy codecs like AAC/MP3 may include small framing padding).
        assert!(
            (0.20..=0.35).contains(&decoded.duration_secs),
            "{label}: unexpected duration {}s",
            decoded.duration_secs
        );
        let freq = estimate_dominant_freq_hz(&decoded.samples, TARGET_SAMPLE_RATE_HZ);
        assert!(
            (freq - 440.0).abs() <= 20.0,
            "{label}: expected ~440 Hz tone, estimated {freq} Hz"
        );
    }
}

#[test]
fn resample_group_delay_compensation_and_length_alignment() {
    let rates = [8_000u32, 16_000, 22_050, 24_000, 44_100, 48_000];
    for sr in rates {
        let in_len = sr as usize; // exactly 1.0 s
        let mut impulse = vec![0.0_f32; in_len];
        let impulse_idx = in_len / 2; // t = 0.500 s
        impulse[impulse_idx] = 1.0;

        let out = resample_to_16khz(&impulse, sr).expect("resampling should succeed");
        let expected_len = ((in_len as f64) * 16_000.0 / f64::from(sr)).round() as usize;
        assert_eq!(out.len(), expected_len, "sr={sr}: output length mismatch");

        let (peak_idx, peak_val) = out
            .iter()
            .enumerate()
            .max_by(|(_, a), (_, b)| a.total_cmp(b))
            .expect("non-empty output");
        assert!(
            *peak_val > 0.2,
            "sr={sr}: impulse peak too weak ({peak_val})"
        );
        let expected_peak = 8_000usize; // 0.500 s * 16000 Hz
        let drift_samples = peak_idx.abs_diff(expected_peak);
        assert!(
            drift_samples <= 1,
            "sr={sr}: group-delay drift of {drift_samples} samples (peak at {peak_idx}, expected {expected_peak})"
        );
    }

    // Anti-aliasing check: 12 kHz tone at 48 kHz must be strongly attenuated when downsampled to 16 kHz (Nyquist 8 kHz).
    let high_freq = sine_wave(12_000.0, 48_000, 0.25, 1.0);
    let down = resample_to_16khz(&high_freq, 48_000).expect("downsample should succeed");
    let interior = &down[200..down.len() - 200];
    let rms = (interior
        .iter()
        .map(|&x| f64::from(x) * f64::from(x))
        .sum::<f64>()
        / (interior.len() as f64))
        .sqrt();
    assert!(
        rms < 1e-3,
        "12 kHz out-of-band tone was not attenuated sufficiently: rms={rms}"
    );

    // Invalid sample rate rejection, empty passthrough, same-rate passthrough, and DC unity gain.
    assert!(matches!(
        resample_mono(&[0.0; 16], 0, 16_000),
        Err(AudioError::InvalidConfig { .. })
    ));
    assert!(matches!(
        resample_mono(&[0.0; 16], 16_000, 0),
        Err(AudioError::InvalidConfig { .. })
    ));
    assert!(resample_to_16khz(&[], 48_000)
        .expect("empty resample")
        .is_empty());
    let passthrough = resample_to_16khz(&[0.25, -0.5, 0.75], 16_000).expect("same rate");
    assert_eq!(passthrough, vec![0.25, -0.5, 0.75]);

    for sr in [8_000u32, 44_100, 48_000] {
        let dc = vec![1.0_f32; sr as usize / 2];
        let out = resample_to_16khz(&dc, sr).expect("DC resample");
        let interior = &out[200..out.len() - 200];
        let max_dc_err = interior
            .iter()
            .map(|&v| (v - 1.0).abs())
            .fold(0.0_f32, f32::max);
        assert!(
            max_dc_err < 1e-4,
            "sr={sr}: DC gain drift {max_dc_err} exceeds 1e-4"
        );
    }
}

#[test]
fn decode_multichannel_and_options_edge_cases() {
    // 4-channel WAV exact arithmetic mean: (1.0 + 0.2 - 0.6 + 0.2) / 4 = 0.2.
    let wav_4ch = encode_wav_pcm16(
        &[
            vec![1.0; 1_600],
            vec![0.2; 1_600],
            vec![-0.6; 1_600],
            vec![0.2; 1_600],
        ],
        TARGET_SAMPLE_RATE_HZ,
    );
    let dec = decode_audio(&wav_4ch, Some("wav")).expect("4-channel WAV should decode");
    assert_eq!(dec.source_channels, 4);
    let max_err = dec
        .samples
        .iter()
        .map(|&v| (v - 0.2).abs())
        .fold(0.0_f32, f32::max);
    assert!(max_err < 1e-4, "4-channel arithmetic mean err {max_err}");

    // Allowing < 320 samples when caller explicitly overrides min_samples = 0.
    let tiny = encode_wav_pcm16(&[vec![0.1; 100]], TARGET_SAMPLE_RATE_HZ);
    let dec_tiny = decode_audio_with_options(
        &tiny,
        Some("wav"),
        DecodeOptions::default().with_min_samples(0),
    )
    .expect("tiny WAV with min_samples=0 should decode");
    assert_eq!(dec_tiny.samples.len(), 100);

    // Invalid max_duration_secs = 0 is rejected cleanly.
    assert!(matches!(
        decode_audio_with_options(
            &tiny,
            Some("wav"),
            DecodeOptions::default().with_max_duration_secs(0),
        ),
        Err(AudioError::InvalidConfig { .. })
    ));

    // Truncated Ogg and MP4 container headers map to CorruptStream (HTTP 400).
    assert!(matches!(
        decode_audio(b"OggS\x00\x02\x00", Some("ogg")),
        Err(AudioError::CorruptStream { .. })
    ));
    assert!(matches!(
        decode_audio(b"\x00\x00\x00\x18ftypM4A ", Some("m4a")),
        Err(AudioError::CorruptStream { .. })
    ));

    // Owned zero-clone decoding entry points work on WAV, FLAC, and OGG/Opus.
    let owned_flac =
        decode_audio_owned(FIXTURE_FLAC_48K_STEREO.to_vec(), &DecodeOptions::default())
            .expect("decode_audio_owned should decode FLAC");
    assert_eq!(owned_flac.sample_rate_hz, TARGET_SAMPLE_RATE_HZ);
    assert_eq!(owned_flac.source_sample_rate_hz, 48_000);

    let owned_opus = decode_audio_owned_with_hint(
        FIXTURE_OGG_OPUS_48K_STEREO.to_vec(),
        Some("opus"),
        &DecodeOptions::default(),
    )
    .expect("decode_audio_owned_with_hint should decode OGG/Opus");
    assert_eq!(owned_opus.sample_rate_hz, TARGET_SAMPLE_RATE_HZ);
    assert_eq!(owned_opus.source_sample_rate_hz, 48_000);
}

#[test]
fn non_finite_samples_rejected_across_decode_resample_and_mel() {
    // Mono IEEE F32 WAV containing NaN.
    let mut mono_nan = vec![0.1_f32; 640];
    mono_nan[123] = f32::NAN;
    let wav_nan = encode_wav_ieee_f32(&mono_nan, TARGET_SAMPLE_RATE_HZ);
    assert!(matches!(
        decode_audio(&wav_nan, Some("wav")),
        Err(AudioError::CorruptStream { .. })
    ));

    // Mono IEEE F32 WAV containing +Inf.
    let mut mono_inf = vec![0.1_f32; 640];
    mono_inf[400] = f32::INFINITY;
    let wav_inf = encode_wav_ieee_f32(&mono_inf, TARGET_SAMPLE_RATE_HZ);
    assert!(matches!(
        decode_audio(&wav_inf, Some("wav")),
        Err(AudioError::CorruptStream { .. })
    ));

    // Stereo IEEE F32 WAV containing -Inf in right channel.
    let left = vec![0.2_f32; 640];
    let mut right = vec![0.2_f32; 640];
    right[250] = f32::NEG_INFINITY;
    let wav_stereo_inf = encode_wav_ieee_f32_channels(&[left, right], 48_000);
    assert!(matches!(
        decode_audio(&wav_stereo_inf, Some("wav")),
        Err(AudioError::CorruptStream { .. })
    ));

    // Direct non-finite slices into resampler and Mel extractor.
    for bad_val in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        let mut slice = vec![0.0_f32; 640];
        slice[42] = bad_val;
        assert!(matches!(
            resample_mono(&slice, 48_000, 16_000),
            Err(AudioError::CorruptStream { .. })
        ));
        assert!(matches!(
            resample_to_16khz(&slice, 16_000),
            Err(AudioError::CorruptStream { .. })
        ));
        assert!(matches!(
            extract_log_mel(&slice, 0.0),
            Err(AudioError::CorruptStream { .. })
        ));
    }
}

#[test]
fn resample_bounds_and_tiny_length_edge_cases() {
    // len = 0 -> empty output for any valid rate pair.
    assert!(resample_mono(&[], 48_000, 16_000)
        .expect("empty resample")
        .is_empty());

    // len = 1 upsampling and downsampling stay finite and match round(len * target / source).
    let up1 = resample_mono(&[0.5_f32], 8_000, 16_000).expect("len=1 upsample");
    assert_eq!(up1.len(), 2);
    assert!(up1.iter().all(|v| v.is_finite()));

    let down1_zero = resample_mono(&[0.5_f32], 48_000, 16_000).expect("len=1 3x downsample");
    assert!(down1_zero.is_empty());

    let down1_one = resample_mono(&[0.5_f32], 32_000, 16_000).expect("len=1 2x downsample");
    assert_eq!(down1_one.len(), 1);
    assert!(down1_one[0].is_finite());

    // Extreme or out-of-range sample rates and ratios are rejected with InvalidConfig (never OOM/overflow).
    let invalid_rate_pairs = [
        (0u32, 16_000u32),
        (16_000, 0),
        (MAX_SAMPLE_RATE_HZ + 1, 16_000),
        (16_000, MAX_SAMPLE_RATE_HZ + 1),
        (1_000_000, 1),
        (1, u32::MAX),
        (384_000, 1),
        (1, 384_000),
    ];
    for (src_hz, dst_hz) in invalid_rate_pairs {
        assert!(
            matches!(
                resample_mono(&[0.25_f32; 8], src_hz, dst_hz),
                Err(AudioError::InvalidConfig { .. })
            ),
            "expected InvalidConfig for {src_hz} -> {dst_hz}"
        );
    }

    // Valid resampling ratio whose output length exceeds MAX_RESAMPLE_OUTPUT_SAMPLES
    // returns AudioError::TooLong (not InvalidConfig).
    let long_input = vec![0.0_f32; 1_800_001]; // * 64x = 115_200_064 > 115_200_000
    assert!(matches!(
        resample_mono(&long_input, 1_000, 64_000),
        Err(AudioError::TooLong {
            sample_rate_hz: 64_000,
            ..
        })
    ));
}

#[test]
fn decode_error_variants_and_decompression_bomb_rejection() {
    // Empty input -> EmptyInput (HTTP 400).
    assert_eq!(decode_audio(&[], None), Err(AudioError::EmptyInput));

    // Unsupported format -> UnsupportedFormat (HTTP 415).
    assert!(matches!(
        decode_audio(b"%PDF-1.7\nnot an audio file at all", Some("pdf")),
        Err(AudioError::UnsupportedFormat { .. })
    ));

    // Truncated known container header -> CorruptStream (HTTP 400).
    assert!(matches!(
        decode_audio(b"RIFF\x24\x00\x00\x00WAVEfmt ", Some("wav")),
        Err(AudioError::CorruptStream { .. })
    ));
    assert!(matches!(
        decode_audio(b"fLaC\x00\x00\x00", Some("flac")),
        Err(AudioError::CorruptStream { .. })
    ));

    // Too-short audio (< 320 samples / < 2 Mel frames) -> TooShort (HTTP 400).
    let short_samples = vec![0.1_f32; MIN_AUDIO_SAMPLES - 1];
    let short_wav = encode_wav_pcm16(&[short_samples], TARGET_SAMPLE_RATE_HZ);
    assert_eq!(
        decode_audio(&short_wav, Some("wav")),
        Err(AudioError::TooShort {
            actual_samples: MIN_AUDIO_SAMPLES - 1,
            min_samples: MIN_AUDIO_SAMPLES,
            sample_rate_hz: TARGET_SAMPLE_RATE_HZ,
        })
    );

    // Streaming decompression bomb: tiny 19 KB FLAC expanding to 60s of silence is rejected
    // immediately when max_duration_secs = 5 -> TooLong (HTTP 413).
    assert!(
        FIXTURE_SILENCE_60S_FLAC.len() < 32_768,
        "silence bomb fixture should be tiny compressed bytes"
    );
    let bomb_err = decode_audio_with_options(
        FIXTURE_SILENCE_60S_FLAC,
        Some("flac"),
        DecodeOptions::default().with_max_duration_secs(5),
    );
    assert_eq!(
        bomb_err,
        Err(AudioError::TooLong {
            max_duration_secs: 5,
            max_samples: 5 * TARGET_SAMPLE_RATE_HZ as usize,
            sample_rate_hz: TARGET_SAMPLE_RATE_HZ,
        })
    );

    // The same 60s FLAC decodes cleanly when the limit permits 60s.
    let ok_60s = decode_audio_with_options(
        FIXTURE_SILENCE_60S_FLAC,
        Some("flac"),
        DecodeOptions::default().with_max_duration_secs(65),
    )
    .expect("60s silence FLAC should decode within 65s cap");
    assert_eq!(ok_60s.samples.len(), 60 * TARGET_SAMPLE_RATE_HZ as usize);
}

#[test]
fn mel_extractor_guards_short_audio_silence_and_dither() {
    assert_eq!(extract_log_mel(&[], 0.0), Err(AudioError::EmptyInput));
    assert_eq!(
        extract_log_mel(&[0.0; 159], 0.0),
        Err(AudioError::TooShort {
            actual_samples: 159,
            min_samples: 320,
            sample_rate_hz: 16_000,
        })
    );
    assert_eq!(
        extract_log_mel(&[0.0; 319], 0.0),
        Err(AudioError::TooShort {
            actual_samples: 319,
            min_samples: 320,
            sample_rate_hz: 16_000,
        })
    );

    // Exact 320 samples (2 valid frames) must succeed with zero NaN and zeroed trailing frame.
    let min_sig = sine_wave(440.0, 16_000, 0.02, 0.5);
    assert_eq!(min_sig.len(), 320);
    let feats = extract_log_mel(&min_sig, 0.0).expect("320 samples (2 frames) should succeed");
    assert_eq!(feats.valid_frames, 2);
    assert_eq!(feats.total_frames, 3);
    assert_eq!(feats.num_mels, 128);
    assert!(feats.data.iter().all(|v| v.is_finite()));
    assert!(
        feats.frame(2).unwrap().iter().all(|&v| v == 0.0),
        "trailing masked frame must be exactly 0.0"
    );
    assert_eq!(feats.attention_mask(), vec![true, true, false]);

    // Pure silence must produce finite zero values (no NaN from 0 / 0 or log(0)).
    let silence = vec![0.0_f32; 16_000];
    let silence_feats = extract_log_mel(&silence, 0.0).expect("silence should succeed");
    assert_eq!(silence_feats.valid_frames, 100);
    assert!(silence_feats
        .data
        .iter()
        .all(|&v| v.is_finite() && v == 0.0));

    // Deterministic dither mode produces reproducible non-zero variation on silence.
    let dithered_a = extract_log_mel(&silence, 1e-5).expect("dithered silence should succeed");
    let dithered_b = extract_log_mel(&silence, 1e-5).expect("dithered silence should succeed");
    assert_eq!(dithered_a, dithered_b);
    assert!(dithered_a.data.iter().all(|v| v.is_finite()));
    assert!(dithered_a.valid_data().iter().any(|&v| v.abs() > 1e-3));

    // Out-of-bounds frame accessor returns None.
    assert!(feats.frame(3).is_none());

    // Saturating min_samples calculation prevents overflow even with extreme hop_length.
    let huge_hop_ext = CohereAsrFeatureExtractor::new(LogMelConfig {
        hop_length: usize::MAX,
        ..LogMelConfig::deterministic()
    })
    .expect("extreme hop_length config should construct");
    assert_eq!(
        huge_hop_ext.extract_log_mel(&[0.0_f32; 320]),
        Err(AudioError::TooShort {
            actual_samples: 320,
            min_samples: usize::MAX,
            sample_rate_hz: 16_000,
        })
    );

    // Invalid config rejections across all validated LogMelConfig fields.
    let invalid_configs = [
        LogMelConfig {
            sample_rate_hz: 0,
            ..LogMelConfig::default()
        },
        LogMelConfig {
            n_fft: 500,
            ..LogMelConfig::default()
        },
        LogMelConfig {
            win_length: 0,
            ..LogMelConfig::default()
        },
        LogMelConfig {
            win_length: 600,
            ..LogMelConfig::default()
        },
        LogMelConfig {
            hop_length: 0,
            ..LogMelConfig::default()
        },
        LogMelConfig {
            num_mels: 0,
            ..LogMelConfig::default()
        },
        LogMelConfig {
            fmax_hz: 9_000.0,
            ..LogMelConfig::default()
        },
        LogMelConfig {
            dither: -1e-5,
            ..LogMelConfig::default()
        },
        LogMelConfig {
            preemphasis: f32::NAN,
            ..LogMelConfig::default()
        },
    ];
    for cfg in invalid_configs {
        assert!(
            matches!(
                CohereAsrFeatureExtractor::new(cfg),
                Err(AudioError::InvalidConfig { .. })
            ),
            "expected InvalidConfig for {cfg:?}"
        );
    }
}

#[test]
fn mel_extractor_matches_transformers_golden_reference_points() {
    let extractor = CohereAsrFeatureExtractor::default_deterministic();
    assert_eq!(extractor.config(), LogMelConfig::deterministic());

    // Bit-exact Slaney Mel filterbank peaks verified against transformers==5.27.1.
    let expected_filter_peaks = [
        (0usize, 1usize, 2.837_754_2e-2_f32),
        (10, 8, 2.957_896_3e-2_f32),
        (32, 25, 2.517_375_5e-2_f32),
        (64, 55, 1.881_828_3e-2_f32),
        (100, 130, 9.136_911e-3_f32),
        (127, 250, 5.223_188_5e-3_f32),
    ];
    let num_bins = extractor.config().n_fft / 2 + 1;
    for (mel_idx, bin_idx, expected) in expected_filter_peaks {
        let actual = extractor.mel_filters()[mel_idx * num_bins + bin_idx];
        assert!(
            (actual - expected).abs() <= 1e-7,
            "mel_filter[{mel_idx}, {bin_idx}]: got {actual}, expected {expected}"
        );
    }

    // Deterministic multi-frequency signal (4000 samples = 25 valid frames) verified against
    // transformers==5.27.1 CohereAsrFeatureExtractor(dither=0.0).
    let sig: Vec<f32> = (0..4_000)
        .map(|i| {
            let t = (i as f32) / 16_000.0;
            0.4 * (2.0 * PI * 220.0 * t).sin()
                + 0.3 * (2.0 * PI * 880.0 * t + 0.5).sin()
                + 0.2 * (2.0 * PI * 3_300.0 * t + 1.1).sin()
        })
        .collect();
    let feats = extractor
        .extract_log_mel(&sig)
        .expect("multifreq_4000 should succeed");
    assert_eq!(feats.valid_frames, 25);
    assert_eq!(feats.total_frames, 26);

    let golden_points = [
        (0usize, 5usize, 4.785_971_f32),
        (0, 20, 3.734_221_f32),
        (3, 12, -2.417_075e-1_f32),
        (5, 35, 1.918_682e-1_f32),
        (10, 12, -2.374_889_6e-1_f32),
        (10, 42, -3.651_636_8e-1_f32),
        (12, 85, -3.456_603_3e-1_f32),
        (15, 35, 1.919_588e-1_f32),
        (20, 85, -3.402_676e-1_f32),
        (24, 12, 2.658_789e-1_f32),
        (24, 100, 2.035_773_8_f32),
        (25, 0, 0.0_f32),
    ];
    for (frame_idx, mel_idx, expected) in golden_points {
        let actual = feats.frame(frame_idx).expect("valid frame")[mel_idx];
        let diff = (actual - expected).abs();
        assert!(
            diff <= 2e-4,
            "multifreq_4000[{frame_idx}, {mel_idx}]: got {actual}, expected {expected}, diff={diff:.3e}"
        );
    }
}

#[test]
fn quiet_point_chunker_is_disjoint_and_tracks_frame_exact_offsets() {
    // Empty input -> empty chunks.
    assert!(split_audio_chunks(&[]).is_empty());

    // <= 35s input -> single chunk covering all samples at offset 0.0.
    let clip_35s = vec![0.1_f32; 35 * 16_000];
    let single = split_audio_chunks(&clip_35s);
    assert_eq!(single.len(), 1);
    assert_eq!(single[0].start_sample, 0);
    assert_eq!(single[0].end_sample, clip_35s.len());
    assert_eq!(single[0].timestamp_offset_secs, 0.0);

    // 80s waveform with explicit quiet pockets at 32.3s..32.5s and 64.7s..64.9s.
    let total_samples = 80 * 16_000;
    let mut long_sig = sine_wave(440.0, 16_000, 80.0, 0.5);
    assert_eq!(long_sig.len(), total_samples);
    for s in &mut long_sig[(323 * 1600)..(325 * 1600)] {
        *s = 0.001;
    }
    for s in &mut long_sig[(647 * 1600)..(649 * 1600)] {
        *s = 0.001;
    }

    let chunks = split_audio_chunks(&long_sig);
    assert_eq!(chunks.len(), 3);

    // Exact split points match upstream CohereAsrFeatureExtractor._split_audio_chunks_energy.
    assert_eq!(chunks[0].samples.len(), 516_800);
    assert_eq!(chunks[1].samples.len(), 518_400);
    assert_eq!(chunks[2].samples.len(), 244_800);

    // Disjoint conservation: sum(len) == total_samples and contiguous non-overlapping boundaries.
    let mut cursor = 0usize;
    let mut expected_preceding_samples = 0usize;
    for (idx, chunk) in chunks.iter().enumerate() {
        assert_eq!(chunk.chunk_index, idx);
        assert_eq!(chunk.start_sample, cursor);
        assert_eq!(chunk.end_sample, cursor + chunk.samples.len());
        let expected_offset = (expected_preceding_samples / 160) as f64 * 0.01;
        assert!(
            (chunk.timestamp_offset_secs - expected_offset).abs() < 1e-12,
            "chunk {idx}: offset {} != expected {expected_offset}",
            chunk.timestamp_offset_secs
        );
        cursor = chunk.end_sample;
        expected_preceding_samples += chunk.samples.len();
    }
    assert_eq!(cursor, total_samples);

    // overlap_chunk_secs == 0.0 splits cleanly at exact chunk_size boundaries without searching back.
    let zero_overlap_chunks = split_audio_chunks_with_config(
        &long_sig,
        ChunkConfig {
            overlap_chunk_secs: 0.0,
            ..ChunkConfig::default()
        },
    )
    .expect("zero overlap chunking should succeed");
    assert_eq!(zero_overlap_chunks.len(), 3);
    assert_eq!(zero_overlap_chunks[0].samples.len(), 560_000);
    assert_eq!(zero_overlap_chunks[1].samples.len(), 560_000);
    assert_eq!(zero_overlap_chunks[2].samples.len(), 160_000);
    assert!((zero_overlap_chunks[1].timestamp_offset_secs - 35.0).abs() < 1e-12);
    assert!((zero_overlap_chunks[2].timestamp_offset_secs - 70.0).abs() < 1e-12);

    // Zero-overlap clip just 160 samples over 35s must pull back the split so the
    // trailing chunk still has >= 2 Mel frames (320 samples) and passes Mel extraction.
    let just_over_35s = vec![0.1_f32; 560_160];
    let safe_tail_chunks = split_audio_chunks_with_config(
        &just_over_35s,
        ChunkConfig {
            overlap_chunk_secs: 0.0,
            ..ChunkConfig::default()
        },
    )
    .expect("35.01s zero-overlap chunking should succeed");
    assert_eq!(safe_tail_chunks.len(), 2);
    assert_eq!(safe_tail_chunks[0].samples.len(), 559_840);
    assert_eq!(safe_tail_chunks[1].samples.len(), 320);
    let extractor = CohereAsrFeatureExtractor::new(LogMelConfig::deterministic())
        .expect("default Mel extractor");
    for chunk in &safe_tail_chunks {
        extractor
            .extract_log_mel(chunk.samples)
            .expect("every emitted chunk must satisfy minimum Mel frame count");
    }

    // Midpoint fallback when search window <= min_energy_window_samples.
    let small_sig = vec![0.1_f32; 4_000];
    let small_chunks = split_audio_chunks_with_config(
        &small_sig,
        ChunkConfig {
            sample_rate_hz: 16_000,
            hop_length: 160,
            max_audio_clip_secs: 0.15, // 2400 samples
            overlap_chunk_secs: 0.05,  // 800 samples <= 1600 window
            min_energy_window_samples: 1_600,
        },
    )
    .expect("small chunk config should succeed");
    assert_eq!(small_chunks.len(), 2);
    assert_eq!(
        small_chunks[0].samples.len() + small_chunks[1].samples.len(),
        4_000
    );
    assert_eq!(small_chunks[0].end_sample, 2_000); // midpoint of [1600, 2400]

    // Pathological config where overlap_chunk_secs == max_audio_clip_secs and the quietest
    // window starts at idx: chunk length must still be clamped to >= min_energy_window_samples.
    let mut pathological = vec![0.5_f32; 10_000];
    for s in &mut pathological[..1_600] {
        *s = 0.0;
    }
    let pathological_chunks = split_audio_chunks_with_config(
        &pathological,
        ChunkConfig {
            sample_rate_hz: 16_000,
            hop_length: 160,
            max_audio_clip_secs: 0.3, // 4800 samples
            overlap_chunk_secs: 0.3,  // search_start == idx
            min_energy_window_samples: 1_600,
        },
    )
    .expect("pathological chunk config should succeed");
    assert!(pathological_chunks[0].samples.len() >= 1_600);
    assert_eq!(
        pathological_chunks
            .iter()
            .map(|c| c.samples.len())
            .sum::<usize>(),
        pathological.len()
    );

    // Invalid chunk config rejections.
    let invalid_chunk_cfgs = [
        ChunkConfig {
            sample_rate_hz: 0,
            ..ChunkConfig::default()
        },
        ChunkConfig {
            hop_length: 0,
            ..ChunkConfig::default()
        },
        ChunkConfig {
            max_audio_clip_secs: 0.0,
            ..ChunkConfig::default()
        },
        ChunkConfig {
            overlap_chunk_secs: -1.0,
            ..ChunkConfig::default()
        },
        ChunkConfig {
            min_energy_window_samples: 0,
            ..ChunkConfig::default()
        },
        ChunkConfig {
            max_audio_clip_secs: 0.05, // 800 samples < 1600 min_energy_window_samples
            ..ChunkConfig::default()
        },
    ];
    for cfg in invalid_chunk_cfgs {
        assert!(
            matches!(
                split_audio_chunks_with_config(&clip_35s, cfg),
                Err(AudioError::InvalidConfig { .. })
            ),
            "expected InvalidConfig for {cfg:?}"
        );
    }
}

#[test]
fn join_chunk_texts_handles_languages_cjk_auto_detect_and_whitespace() {
    assert_eq!(
        join_chunk_texts(&["Hello world.", "  How are you?  "], Some("en")),
        "Hello world. How are you?"
    );
    assert_eq!(join_chunk_texts(&["你好", "世界"], Some("zh")), "你好世界");
    assert_eq!(
        join_chunk_texts(&["こんにちは", "世界"], Some("JA")),
        "こんにちは世界"
    );
    // Auto-detect CJK / Japanese kana when language is None or "auto".
    assert_eq!(
        join_chunk_texts(&["今天天气", "非常好。"], None),
        "今天天气非常好。"
    );
    assert_eq!(
        join_chunk_texts(&["おはよう", "ございます"], Some("auto")),
        "おはようございます"
    );
    // Auto-detect Latin when language is None.
    assert_eq!(
        join_chunk_texts(&["Bonjour", "", "   ", "tout le monde"], None),
        "Bonjour tout le monde"
    );
    // All empty / whitespace chunks -> empty string.
    assert_eq!(join_chunk_texts(&["", "   "], None), "");

    // Character and script predicates.
    assert!(is_cjk_or_kana_char('中'));
    assert!(is_cjk_or_kana_char('あ'));
    assert!(is_cjk_or_kana_char('カ'));
    assert!(!is_cjk_or_kana_char('A'));
    assert!(!is_cjk_or_kana_char('한')); // Korean Hangul uses spaces.
    assert!(is_chinese_or_japanese_script("日本語テスト123"));
    assert!(!is_chinese_or_japanese_script("Hello 世界 world test"));
}

/// Live element-by-element oracle parity verification against `transformers>=5.27.0`
/// `CohereAsrFeatureExtractor(dither=0.0)`.
///
/// Run with:
/// `AUDIO_ORACLE_DIR=<dir> cargo test -p audio --test audio_tests live_transformers_mel_and_chunk_oracle_parity -- --ignored --nocapture`
#[test]
#[ignore = "requires oracle data generated by ephemeral uv transformers script in AUDIO_ORACLE_DIR"]
fn live_transformers_mel_and_chunk_oracle_parity() {
    let oracle_dir =
        std::env::var("AUDIO_ORACLE_DIR").expect("AUDIO_ORACLE_DIR env var must be set");

    let read_f32_bin = |file_name: &str| -> Vec<f32> {
        let path = format!("{oracle_dir}/{file_name}");
        let bytes = std::fs::read(&path).unwrap_or_else(|e| panic!("failed to read {path}: {e}"));
        let (chunks, remainder) = bytes.as_chunks::<4>();
        assert!(remainder.is_empty());
        chunks.iter().map(|&c| f32::from_le_bytes(c)).collect()
    };

    let extractor = CohereAsrFeatureExtractor::default_deterministic();

    // 1. Direct Mel filterbank parity check.
    let ref_filters = read_f32_bin("mel_filters.f32");
    let rust_filters = extractor.mel_filters();
    assert_eq!(rust_filters.len(), ref_filters.len());
    let filter_max_diff = rust_filters
        .iter()
        .zip(&ref_filters)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f32, f32::max);
    println!("mel_filters [128, 257]: max_abs_diff = {filter_max_diff:.3e}");
    assert!(
        filter_max_diff <= 1e-7,
        "mel_filters max_abs_diff {filter_max_diff} exceeds 1e-7"
    );

    // 2. Full log-Mel spectrogram parity across synthetic + 3 official Cohere speech waveforms.
    // Approved tolerances (reflecting PyTorch CPU FP32 vs FP64 torch.stft precision floor of
    // 5.91e-5..1.47e-4 on near-silent log-Mel bins):
    // - short_320: max_abs_diff <= 1e-5
    // - real speech & broadband (real_en, real_speech, real_zh, noisy_12345): mean <= 2e-6, max <= 2e-4
    // - synthetic narrowband tones (multifreq_4000, chirp_16000, long_35s): max <= 1e-3
    // - pure digital silence (silence_16000): Rust FP64 mean/var returns exact 0.0 (avoiding
    //   PyTorch's FP32 sum 1-ULP amplification to -0.1601 at dither=0.0).
    let cases: &[(&str, usize, usize, f32, Option<f64>)] = &[
        ("short_320", 3, 2, 1e-5, Some(1e-6)),
        ("noisy_12345", 78, 77, 2e-4, Some(2e-6)),
        ("real_speech", 1003, 1002, 2e-4, Some(2e-6)),
        ("real_en", 1003, 1002, 2e-4, Some(2e-6)),
        ("real_zh", 2503, 2502, 2e-4, Some(2e-6)),
        ("multifreq_4000", 26, 25, 1e-3, None),
        ("chirp_16000", 101, 100, 1e-3, None),
        ("long_35s", 3501, 3500, 1e-3, None),
    ];

    for &(name, exp_total_frames, exp_valid_frames, max_tol, mean_tol) in cases {
        let input = read_f32_bin(&format!("{name}_in.f32"));
        let ref_feats_f32 = read_f32_bin(&format!("{name}_ref.f32"));

        let got = extractor
            .extract_log_mel(&input)
            .unwrap_or_else(|e| panic!("{name} failed: {e}"));
        assert_eq!(got.total_frames, exp_total_frames, "{name}: total_frames");
        assert_eq!(got.valid_frames, exp_valid_frames, "{name}: valid_frames");
        assert_eq!(got.num_mels, 128, "{name}: num_mels");
        assert_eq!(got.data.len(), ref_feats_f32.len(), "{name}: flat len");

        let mut diffs: Vec<f32> = got
            .data
            .iter()
            .zip(&ref_feats_f32)
            .map(|(a, b)| (a - b).abs())
            .collect();
        diffs.sort_by(f32::total_cmp);
        let max_diff = *diffs.last().unwrap_or(&0.0);
        let p99_diff = diffs[(diffs.len() * 99) / 100];
        let mean_diff = diffs.iter().map(|&d| f64::from(d)).sum::<f64>() / (diffs.len() as f64);

        println!(
            "{name:14} (samples={:6}, shape=[{:4}, 128], valid={:4}): max={max_diff:.3e}, p99={p99_diff:.3e}, mean={mean_diff:.3e}",
            input.len(),
            got.total_frames,
            got.valid_frames
        );
        assert!(
            max_diff <= max_tol,
            "{name}: max_abs_diff {max_diff:.3e} exceeds {max_tol:.1e}"
        );
        if let Some(limit) = mean_tol {
            assert!(
                mean_diff <= limit,
                "{name}: mean_abs_diff {mean_diff:.3e} exceeds {limit:.1e}"
            );
        }
    }

    let silence_in = read_f32_bin("silence_16000_in.f32");
    let silence_got = extractor
        .extract_log_mel(&silence_in)
        .expect("silence_16000 should succeed");
    assert_eq!(silence_got.total_frames, 101);
    assert_eq!(silence_got.valid_frames, 100);
    assert!(
        silence_got.data.iter().all(|&v| v == 0.0),
        "pure digital silence with FP64 mean/var accumulation must be exact 0.0"
    );

    // 3. Exact 80s chunk split parity.
    let long_sig = read_f32_bin("chunk_80s_in.f32");
    let chunks = split_audio_chunks(&long_sig);
    let got_lens: Vec<usize> = chunks.iter().map(|c| c.samples.len()).collect();
    assert_eq!(got_lens, vec![516_800, 518_400, 244_800]);
    println!("chunk_80s split lengths = {got_lens:?} (EXACT match)");
}
