#![forbid(unsafe_code)]
#![cfg(feature = "device-tests")]

mod common;

use std::path::Path;

use cohere_asr_v2::{
    AlignOptions, CohereAsrV2Model, CohereAsrV2Weights, CohereModelError, EncoderRunMode,
    TimestampResolution, TranscribeOptions, TranscriptMode,
};
use common::{synthetic_waveform, write_synthetic_checkpoint, ShardLayout};
use tempfile::tempdir;

#[cfg(feature = "device-tests")]
#[test]
fn batched_4s_34s_mask_bleed_invariance_and_early_exit() {
    let dir = tempdir().unwrap();
    write_synthetic_checkpoint(dir.path(), ShardLayout::AlignedBf16);
    let mut model = CohereAsrV2Model::open(dir.path()).unwrap();

    let pcm_4s = synthetic_waveform(4.0, 11);
    let pcm_34s = synthetic_waveform(34.0, 29);

    // 1. Encoder hidden-state mask-bleed invariance: batched [4s, 34s] vs single [4s].
    let (single_h, single_layers) = model
        .encode_pcm_batch_for_test(&[&pcm_4s], EncoderRunMode::TranscribeOnly, 0.0)
        .unwrap();
    let (batch_h, batch_layers) = model
        .encode_pcm_batch_for_test(&[&pcm_4s, &pcm_34s], EncoderRunMode::TranscribeOnly, 0.0)
        .unwrap();
    assert_eq!(single_layers, 2);
    assert_eq!(batch_layers, 2);
    assert_eq!(single_h[0].len(), batch_h[0].len());
    let max_diff = single_h[0]
        .iter()
        .zip(batch_h[0].iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f32, f32::max);
    assert!(
        max_diff <= 1e-3,
        "batched [4s, 34s] mask-bleed max_abs_diff={max_diff} > 1e-3"
    );
    assert!(batch_h[0].iter().all(|v| v.is_finite()));
    assert!(batch_h[1].iter().all(|v| v.is_finite()));

    // 2. Greedy tokens + 10 ms word timestamps match 100% between single and batched.
    let opts = TranscribeOptions {
        language: Some("en".to_owned()),
        include_timestamps: true,
        include_segments: true,
        timestamp_resolution: TimestampResolution::Ms10,
        ..TranscribeOptions::default()
    };
    let single_res = model.transcribe_pcm(&pcm_4s, &opts, &mut || false).unwrap();
    let batch_res = model
        .transcribe_batch_pcm(&[(&pcm_4s, &opts), (&pcm_34s, &opts)], &mut || false)
        .unwrap();
    assert_eq!(single_res.text, batch_res[0].text);
    assert_eq!(single_res.words, batch_res[0].words);

    // 3. Encoder early-exit gate for standalone forced alignment.
    let (_, layers_80ms) = model
        .encode_pcm_batch_for_test(
            &[&pcm_4s],
            EncoderRunMode::AlignOnly(TimestampResolution::Ms80),
            0.0,
        )
        .unwrap();
    let (_, layers_10ms) = model
        .encode_pcm_batch_for_test(
            &[&pcm_4s],
            EncoderRunMode::AlignOnly(TimestampResolution::Ms10),
            0.0,
        )
        .unwrap();
    assert_eq!(layers_80ms, 1); // word_timestamp_layer = 0 -> stops after layer 0!
    assert_eq!(layers_10ms, 2); // word_boundary_layer = 1 -> stops after layer 1!

    let aln_80 = model
        .align_pcm(
            &pcm_4s,
            "abc def",
            &AlignOptions {
                language: Some("en".to_owned()),
                timestamp_resolution: TimestampResolution::Ms80,
                dither: 0.0,
            },
            &mut || false,
        )
        .unwrap();
    assert_eq!(aln_80.words.len(), 2);
    assert!(aln_80.alignment_error.is_none());

    let aln_10 = model
        .align_pcm(
            &pcm_4s,
            "abc def",
            &AlignOptions {
                language: Some("en".to_owned()),
                timestamp_resolution: TimestampResolution::Ms10,
                dither: 0.0,
            },
            &mut || false,
        )
        .unwrap();
    assert_eq!(aln_10.words.len(), 2);
    assert!(aln_10.alignment_error.is_none());
}

#[cfg(feature = "device-tests")]
#[test]
fn cancellation_and_multi_chunk_long_audio_work_cleanly() {
    let dir = tempdir().unwrap();
    write_synthetic_checkpoint(dir.path(), ShardLayout::AlignedBf16);
    let mut model = CohereAsrV2Model::open(dir.path()).unwrap();

    // Immediate cancellation
    let pcm_2s = synthetic_waveform(2.0, 3);
    let err = model
        .transcribe_pcm(&pcm_2s, &TranscribeOptions::default(), &mut || true)
        .unwrap_err();
    assert!(matches!(err, CohereModelError::Cancelled));

    // Mid-decode cancellation (cancel on 3rd check)
    let mut calls = 0usize;
    let err_mid = model
        .transcribe_pcm(&pcm_2s, &TranscribeOptions::default(), &mut || {
            calls += 1;
            calls >= 4
        })
        .unwrap_err();
    assert!(matches!(err_mid, CohereModelError::Cancelled));

    // Multi-chunk (> 35 s -> 2 chunks) transcription and alignment
    let pcm_40s = synthetic_waveform(40.0, 5);
    let tx = model
        .transcribe_pcm(
            &pcm_40s,
            &TranscribeOptions {
                language: Some("en".to_owned()),
                include_timestamps: true,
                include_segments: true,
                ..TranscribeOptions::default()
            },
            &mut || false,
        )
        .unwrap();
    assert!((tx.duration_secs - 40.0).abs() < 0.05);

    let aln = model
        .align_pcm(
            &pcm_40s,
            "abc def ghi jkl",
            &AlignOptions {
                language: Some("en".to_owned()),
                timestamp_resolution: TimestampResolution::Ms10,
                dither: 0.0,
            },
            &mut || false,
        )
        .unwrap();
    assert!((aln.duration_secs - 40.0).abs() < 0.05);
    assert!(!aln.words.is_empty());
}

/// Live Apple M5 Max BF16 Oracle Parity Gate + Quantized 6-Checkpoint Smoke Gate.
///
/// Run with:
/// `COHERE_ASR_V2_LIVE_PARITY=1 COHERE_ASR_V2_HF_ROOT="$HOME/Documents/huggingface.co" cargo test --release -p cohere_asr_v2 --test forward_parity live_bf16_oracle_parity_and_quantized_smoke_gate -- --nocapture`
#[cfg(feature = "device-tests")]
#[test]
fn live_bf16_oracle_parity_and_quantized_smoke_gate() {
    if std::env::var("COHERE_ASR_V2_LIVE_PARITY").ok().as_deref() != Some("1") {
        return;
    }
    let hf_root = std::env::var("COHERE_ASR_V2_HF_ROOT").expect(
        "COHERE_ASR_V2_LIVE_PARITY=1 requires COHERE_ASR_V2_HF_ROOT pointing to local Hugging Face mirror",
    );
    let base_hf = Path::new(&hf_root);
    let models_to_verify = [
        (
            "Nano BF16",
            base_hf.join("CohereLabs/cohere-transcribe-2.0-nano"),
            18usize,
        ),
        (
            "2.0 BF16",
            base_hf.join("CohereLabs/cohere-transcribe-2.0"),
            24usize,
        ),
    ];

    for (label, model_dir, expected_boundary_layer) in &models_to_verify {
        assert!(
            model_dir.exists(),
            "missing local checkpoint {}",
            model_dir.display()
        );
        eprintln!(
            "=== LIVE ORACLE PARITY: {label} ({}) ===",
            model_dir.display()
        );
        let mut model = CohereAsrV2Model::open(model_dir).unwrap();
        // Both upstream BF16 checkpoints have unaligned weights and must emit a warning.
        assert!(
            !model.warnings().is_empty(),
            "{label} expected alignment fallback warning"
        );

        let samples_path = model_dir.join("tests/samples.json");
        let samples_json: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(&samples_path).unwrap()).unwrap();
        let samples = samples_json["samples"].as_array().unwrap();
        assert_eq!(samples.len(), 28);

        let mut exact_matches = 0usize;
        let mut total_decodes = 0usize;
        let mut max_10ms_err_all = 0.0_f64;
        let mut max_10ms_err_nodiff = 0.0_f64;
        let mut max_80ms_err_all = 0.0_f64;
        let mut max_80ms_err_nodiff = 0.0_f64;
        let mut word_10ms_count = 0usize;
        let mut word_80ms_count = 0usize;
        let mut mismatches = Vec::new();
        let diff_lines: Vec<String> = samples_json["differences"]
            .as_array()
            .map(|arr| {
                arr.iter()
                    .filter_map(|v| v.as_str().map(str::to_owned))
                    .collect()
            })
            .unwrap_or_default();

        for sample in samples {
            let sample_id = sample["sample_id"].as_str().unwrap();
            let lang = sample["language"].as_str().unwrap();
            let audio_rel = sample["audio"].as_str().unwrap();
            let audio_file = Path::new(audio_rel)
                .file_name()
                .and_then(|n| n.to_str())
                .unwrap_or(audio_rel);
            let audio_bytes = std::fs::read(model_dir.join("tests").join(audio_rel)).unwrap();
            let decoded = audio::decode_audio(&audio_bytes, Some(audio_rel)).unwrap();

            for (mode_str, mode) in [
                ("verbatim", TranscriptMode::Verbatim),
                ("clean", TranscriptMode::Clean),
            ] {
                let out_obj = &sample["outputs"][mode_str];
                let expected_nemo = out_obj["nemo_transcript"].as_str().unwrap();

                // 10 ms timestamps run
                let res_10 = model
                    .transcribe_pcm(
                        &decoded.samples,
                        &TranscribeOptions {
                            language: Some(lang.to_owned()),
                            transcript_mode: mode,
                            temperature: 0.0,
                            seed: 0,
                            include_timestamps: true,
                            include_segments: true,
                            timestamp_resolution: TimestampResolution::Ms10,
                            dither: 0.0,
                        },
                        &mut || false,
                    )
                    .unwrap();

                total_decodes += 1;
                if res_10.text == expected_nemo {
                    exact_matches += 1;
                } else {
                    mismatches.push(format!(
                        "{label} {sample_id} [{mode_str}]:\n  genie: {}\n  nemo:  {}",
                        res_10.text, expected_nemo
                    ));
                }

                // Compare 10 ms word timestamps against samples.json["words"].
                let ref_words = out_obj["words"].as_array().unwrap();
                let is_documented_bnd_diff = |w: &str| {
                    let prefix = format!("{mode_str} {lang} boundary_head {audio_file}:");
                    diff_lines.iter().any(|l| {
                        l.starts_with(&prefix)
                            && (l.contains(&format!("'{w}'")) || l.contains("words differ"))
                    })
                };
                if res_10.words.len() == ref_words.len() {
                    for (got, r) in res_10.words.iter().zip(ref_words.iter()) {
                        let rw = r[0].as_str().unwrap();
                        let rs = r[1].as_f64().unwrap();
                        let re = r[2].as_f64().unwrap();
                        if got.word == rw {
                            let err = (got.start - rs).abs().max((got.end - re).abs());
                            max_10ms_err_all = max_10ms_err_all.max(err);
                            if !is_documented_bnd_diff(rw) {
                                max_10ms_err_nodiff = max_10ms_err_nodiff.max(err);
                            }
                            word_10ms_count += 1;
                        }
                    }
                }

                // 80 ms standalone forced alignment on verbatim clips (verifying early exit + 80 ms parity).
                if mode == TranscriptMode::Verbatim {
                    let aln_80 = model
                        .align_pcm(
                            &decoded.samples,
                            expected_nemo,
                            &AlignOptions {
                                language: Some(lang.to_owned()),
                                timestamp_resolution: TimestampResolution::Ms80,
                                dither: 0.0,
                            },
                            &mut || false,
                        )
                        .unwrap();
                    let ref_ctc = out_obj["ctc_words"].as_array().unwrap();
                    let is_documented_ctc_diff = |w: &str| {
                        let prefix = format!("{mode_str} {lang} ctc {audio_file}:");
                        diff_lines.iter().any(|l| {
                            l.starts_with(&prefix)
                                && (l.contains(&format!("'{w}'")) || l.contains("words differ"))
                        })
                    };
                    if aln_80.words.len() == ref_ctc.len() {
                        for (got, r) in aln_80.words.iter().zip(ref_ctc.iter()) {
                            let rw = r[0].as_str().unwrap();
                            let rs = r[1].as_f64().unwrap();
                            let re = r[2].as_f64().unwrap();
                            if got.word == rw {
                                let err = (got.start - rs).abs().max((got.end - re).abs());
                                max_80ms_err_all = max_80ms_err_all.max(err);
                                if !is_documented_ctc_diff(rw) {
                                    max_80ms_err_nodiff = max_80ms_err_nodiff.max(err);
                                }
                                word_80ms_count += 1;
                            }
                        }
                    }
                }
            }
        }

        // Verify auto-language (`None`) and standalone 10 ms alignment + early-exit layer counts on clip 0.
        let first_audio = std::fs::read(
            model_dir
                .join("tests")
                .join(samples[0]["audio"].as_str().unwrap()),
        )
        .unwrap();
        let first_decoded = audio::decode_audio(&first_audio, Some("clip.wav")).unwrap();
        let auto_res = model
            .transcribe_pcm(
                &first_decoded.samples,
                &TranscribeOptions {
                    language: None,
                    transcript_mode: TranscriptMode::Verbatim,
                    include_timestamps: true,
                    ..TranscribeOptions::default()
                },
                &mut || false,
            )
            .unwrap();
        assert!(
            !auto_res.text.is_empty(),
            "{label} auto-language produced empty transcript"
        );

        let (_, layers_80) = model
            .encode_pcm_batch_for_test(
                &[&first_decoded.samples],
                EncoderRunMode::AlignOnly(TimestampResolution::Ms80),
                0.0,
            )
            .unwrap();
        let (_, layers_10) = model
            .encode_pcm_batch_for_test(
                &[&first_decoded.samples],
                EncoderRunMode::AlignOnly(TimestampResolution::Ms10),
                0.0,
            )
            .unwrap();
        assert_eq!(layers_80, 9);
        assert_eq!(layers_10, expected_boundary_layer + 1);

        // Real-checkpoint [4s, 34s] mask-bleed & batched B=1 vs B=4 exact equivalence check on Nano!
        if *expected_boundary_layer == 18 {
            let clip_4s = &first_decoded.samples[..64_000.min(first_decoded.samples.len())];
            let mut clip_34s = Vec::with_capacity(34 * 16_000);
            while clip_34s.len() < 34 * 16_000 {
                let take = (34 * 16_000 - clip_34s.len()).min(first_decoded.samples.len());
                clip_34s.extend_from_slice(&first_decoded.samples[..take]);
            }
            let (s_h, _) = model
                .encode_pcm_batch_for_test(&[clip_4s], EncoderRunMode::TranscribeOnly, 0.0)
                .unwrap();
            let (b_h, _) = model
                .encode_pcm_batch_for_test(
                    &[clip_4s, &clip_34s],
                    EncoderRunMode::TranscribeOnly,
                    0.0,
                )
                .unwrap();
            let bleed_diff = s_h[0]
                .iter()
                .zip(b_h[0].iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0_f32, f32::max);
            eprintln!("  [{label}] real [4s, 34s] mask-bleed max_abs_diff = {bleed_diff:.6e}");
            assert!(
                bleed_diff <= 1e-3,
                "{label} real mask-bleed diff={bleed_diff}"
            );

            // Batched M=4 vs serial B=1 exact greedy transcript equivalence across 4 unequal clips.
            let batch_n = 4usize.min(samples.len());
            let mut batch_pcms = Vec::with_capacity(batch_n);
            let mut batch_opts = Vec::with_capacity(batch_n);
            let mut serial_texts = Vec::with_capacity(batch_n);
            for s in samples.iter().take(batch_n) {
                let ap = model_dir.join("tests").join(s["audio"].as_str().unwrap());
                let raw = std::fs::read(&ap).unwrap();
                let dec = audio::decode_audio(&raw, Some("clip.wav")).unwrap();
                let opt = TranscribeOptions {
                    language: s["language"].as_str().map(ToOwned::to_owned),
                    transcript_mode: TranscriptMode::Verbatim,
                    ..TranscribeOptions::default()
                };
                let serial = model
                    .transcribe_pcm(&dec.samples, &opt, &mut || false)
                    .unwrap();
                serial_texts.push(serial.text);
                batch_pcms.push(dec.samples);
                batch_opts.push(opt);
            }
            let batch_items: Vec<(&[f32], &TranscribeOptions)> = batch_pcms
                .iter()
                .zip(batch_opts.iter())
                .map(|(p, o)| (p.as_slice(), o))
                .collect();
            let batched_results = model
                .transcribe_batch_pcm(&batch_items, &mut || false)
                .unwrap();
            for (i, (ser, bat)) in serial_texts.iter().zip(batched_results.iter()).enumerate() {
                assert_eq!(
                    ser, &bat.text,
                    "{label} batched M={batch_n} item {i} diverged from serial B=1"
                );
            }
            eprintln!(
                "  [{label}] batched M={batch_n} vs serial B=1 greedy parity = {batch_n}/{batch_n}"
            );
        }

        eprintln!(
            "  [{label}] greedy parity = {exact_matches}/{total_decodes}, max_10ms_err_nodiff = {:.3}s (all={:.3}s, {word_10ms_count} words), max_80ms_err_nodiff = {:.3}s (all={:.3}s, {word_80ms_count} words)",
            max_10ms_err_nodiff, max_10ms_err_all, max_80ms_err_nodiff, max_80ms_err_all
        );
        for m in &mismatches {
            eprintln!("  MISMATCH:\n{m}");
        }
        assert_eq!(
            exact_matches, total_decodes,
            "{label} greedy parity failed ({exact_matches}/{total_decodes})"
        );
        assert!(
            max_10ms_err_nodiff <= 0.02 + 1e-9,
            "{label} 10ms timestamp error exceeded 20ms: {max_10ms_err_nodiff:.4}s"
        );
        assert!(
            max_80ms_err_nodiff <= 0.08 + 1e-9,
            "{label} 80ms timestamp error exceeded 80ms: {max_80ms_err_nodiff:.4}s"
        );
    }

    // Smoke-test ALL 6 local T8 quantized checkpoints (`4bit`/`5bit`/`8bit-dynamic` × Nano & 2.0).
    let en_clip_path = base_hf
        .join("CohereLabs/cohere-transcribe-2.0-nano/tests/audio/en_us-1852__row_000300.wav");
    let en_bytes = std::fs::read(&en_clip_path).unwrap();
    let en_pcm = audio::decode_audio(&en_bytes, Some("en.wav")).unwrap();

    let quant_dirs = [
        "gpustack/Cohere-Transcribe-2.0-Nano-MLX-4bit-dynamic",
        "gpustack/Cohere-Transcribe-2.0-Nano-MLX-5bit-dynamic",
        "gpustack/Cohere-Transcribe-2.0-Nano-MLX-8bit-dynamic",
        "gpustack/Cohere-Transcribe-2.0-MLX-4bit-dynamic",
        "gpustack/Cohere-Transcribe-2.0-MLX-5bit-dynamic",
        "gpustack/Cohere-Transcribe-2.0-MLX-8bit-dynamic",
    ];
    for rel in quant_dirs {
        let qdir = base_hf.join(rel);
        assert!(
            qdir.exists(),
            "missing quantized checkpoint {}",
            qdir.display()
        );
        let inspected = CohereAsrV2Weights::open(&qdir).unwrap();
        assert!(
            inspected.has_mapped_shard(0),
            "{rel}: expected zero-copy mmap to be taken"
        );
        assert!(
            inspected.warnings().is_empty(),
            "{rel}: unexpected warnings {:?}",
            inspected.warnings()
        );
        drop(inspected);

        let mut model = CohereAsrV2Model::open(&qdir).unwrap();
        let res = model
            .transcribe_pcm(
                &en_pcm.samples,
                &TranscribeOptions {
                    language: Some("en".to_owned()),
                    transcript_mode: TranscriptMode::Verbatim,
                    include_timestamps: true,
                    timestamp_resolution: TimestampResolution::Ms10,
                    dither: 0.0,
                    ..TranscribeOptions::default()
                },
                &mut || false,
            )
            .unwrap();
        eprintln!(
            "  [QUANT SMOKE] {rel}: len={} words={} text={:?}",
            res.text.len(),
            res.words.len(),
            res.text.chars().take(90).collect::<String>()
        );
        assert!(!res.text.is_empty(), "{rel} produced empty transcript");
        assert!(
            !res.words.is_empty(),
            "{rel} produced empty word timestamps"
        );
    }
}
