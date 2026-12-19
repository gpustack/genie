#![forbid(unsafe_code)]

mod common;

use cohere_asr_v2::{
    discover_shards, is_cohere_asr_v2_directory, planning_bytes, CohereAsrV2Weights,
    CohereWeightsError, IGNORED_FP8_SCALES_FILENAME,
};
#[cfg(feature = "device-tests")]
use cohere_asr_v2::{
    CohereAsrV2Model, DecoderWorkspace, EncoderRunMode, EncoderWorkspace, TranscribeOptions,
};
#[cfg(feature = "device-tests")]
use common::synthetic_waveform;
use common::{write_synthetic_checkpoint, ShardLayout};
use tempfile::tempdir;

#[test]
fn discover_shards_ignores_fp8_scales_and_planning_bytes_works_without_gpu() {
    let dir = tempdir().unwrap();
    write_synthetic_checkpoint(dir.path(), ShardLayout::AlignedBf16);
    assert!(is_cohere_asr_v2_directory(dir.path()));
    assert!(dir.path().join(IGNORED_FP8_SCALES_FILENAME).exists());

    let shards = discover_shards(dir.path()).unwrap();
    assert_eq!(shards, vec!["model.safetensors"]);

    let plan = planning_bytes(dir.path()).unwrap();
    assert!(plan.weight_bytes > 0);
    assert!(plan.per_chunk_workspace_bytes > 0);
    assert!(plan.per_stream_decoder_bytes > 0);
}

#[test]
fn unaligned_mode_a_and_mode_b_fallback_with_warning_and_zero_double_residency() {
    let dir_aligned = tempdir().unwrap();
    let dir_mode_a = tempdir().unwrap();
    let dir_mode_b = tempdir().unwrap();
    write_synthetic_checkpoint(dir_aligned.path(), ShardLayout::AlignedBf16);
    write_synthetic_checkpoint(dir_mode_a.path(), ShardLayout::UnalignedModeA);
    write_synthetic_checkpoint(dir_mode_b.path(), ShardLayout::UnalignedModeB);

    // Aligned shard takes zero-copy mmap without warnings.
    let w_aligned = CohereAsrV2Weights::open(dir_aligned.path()).unwrap();
    assert_eq!(w_aligned.shard_alignments()[0].data_base % 16, 0);
    assert!(w_aligned.shard_alignments()[0].zero_copy_eligible);
    assert!(w_aligned.has_mapped_shard(0));
    assert!(w_aligned.warnings().is_empty());

    // Mode A (data_base % 16 == 8, mimics Nano BF16): NO mmap retained + warning emitted.
    let w_a = CohereAsrV2Weights::open(dir_mode_a.path()).unwrap();
    assert_eq!(w_a.shard_alignments()[0].data_base % 16, 8);
    assert!(!w_a.shard_alignments()[0].zero_copy_eligible);
    assert!(!w_a.has_mapped_shard(0));
    assert_eq!(w_a.warnings().len(), 1);
    assert!(w_a.warnings()[0].starts_with("genie: warning: cohere_asr_v2:"));

    // Mode B (data_base % 16 == 0, interior abs_off % 16 == 14, mimics 2.0 2B BF16):
    // NO mmap retained + warning emitted.
    let w_b = CohereAsrV2Weights::open(dir_mode_b.path()).unwrap();
    assert_eq!(w_b.shard_alignments()[0].data_base % 16, 0);
    assert!(
        w_b.shard_alignments()[0].gpu_unaligned_bytes > w_b.shard_alignments()[0].gpu_aligned_bytes
    );
    assert!(!w_b.shard_alignments()[0].zero_copy_eligible);
    assert!(!w_b.has_mapped_shard(0));
    assert_eq!(w_b.warnings().len(), 1);
    assert!(w_b.warnings()[0].starts_with("genie: warning: cohere_asr_v2:"));

    #[cfg(feature = "device-tests")]
    {
        // All three layouts must produce identical encoder hidden states on GPU!
        let pcm = synthetic_waveform(1.0, 1);
        let mut m_aligned = CohereAsrV2Model::open(dir_aligned.path()).unwrap();
        let mut m_a = CohereAsrV2Model::open(dir_mode_a.path()).unwrap();
        let mut m_b = CohereAsrV2Model::open(dir_mode_b.path()).unwrap();

        let (h_ref, _) = m_aligned
            .encode_pcm_batch_for_test(&[&pcm], EncoderRunMode::TranscribeOnly, 0.0)
            .unwrap();
        let (h_a, _) = m_a
            .encode_pcm_batch_for_test(&[&pcm], EncoderRunMode::TranscribeOnly, 0.0)
            .unwrap();
        let (h_b, _) = m_b
            .encode_pcm_batch_for_test(&[&pcm], EncoderRunMode::TranscribeOnly, 0.0)
            .unwrap();

        let max_diff_a = h_ref[0]
            .iter()
            .zip(h_a[0].iter())
            .map(|(x, y)| (x - y).abs())
            .fold(0.0_f32, f32::max);
        let max_diff_b = h_ref[0]
            .iter()
            .zip(h_b[0].iter())
            .map(|(x, y)| (x - y).abs())
            .fold(0.0_f32, f32::max);
        assert!(max_diff_a <= 1e-5, "Mode A diff={max_diff_a}");
        assert!(max_diff_b <= 1e-5, "Mode B diff={max_diff_b}");
    }
}

#[test]
fn quantized_shard_takes_zero_copy_mmap_while_copying_odd_aligned_1d_bias() {
    let dir = tempdir().unwrap();
    write_synthetic_checkpoint(dir.path(), ShardLayout::MixedQuantized);

    let weights = CohereAsrV2Weights::open(dir.path()).unwrap();
    let summary = &weights.shard_alignments()[0];
    assert_eq!(summary.data_base % 16, 0);
    assert!(summary.zero_copy_eligible);
    assert!(weights.has_mapped_shard(0));
    assert!(weights.warnings().is_empty());

    // Verify the odd-aligned 1D CTC bias is indeed at `% 16 == 4`.
    let ctc_bias = weights.tensor("aux_ctc.heads.0.net.1.bias").unwrap();
    assert_eq!(ctc_bias.file_offset % 16, 4);

    // Verify 2D quantized `pointwise_conv1` coexists with both 1D `.bias` and 2D `.biases`.
    assert!(weights
        .tensor("encoder.layers.0.conv.pointwise_conv1.bias")
        .is_ok());
    assert!(weights
        .tensor("encoder.layers.0.conv.pointwise_conv1.biases")
        .is_ok());

    #[cfg(feature = "device-tests")]
    {
        let mut model = CohereAsrV2Model::open(dir.path()).unwrap();
        let pcm = synthetic_waveform(1.0, 2);
        let res = model
            .transcribe_pcm(
                &pcm,
                &TranscribeOptions {
                    include_timestamps: true,
                    ..TranscribeOptions::default()
                },
                &mut || false,
            )
            .unwrap();
        assert!(res.duration_secs > 0.9);
    }
}

#[test]
fn rejects_malformed_1d_scales_cross_config_mel_mismatch_and_false_quant_override() {
    // 1. Malformed 1D `.scales` tensor on a U32 weight must return ShapeMismatch (never panic).
    let dir = tempdir().unwrap();
    write_synthetic_checkpoint(dir.path(), ShardLayout::AlignedBf16);
    let mut header = serde_json::Map::new();
    let mut data = Vec::new();
    // Dummy U32 [4, 8] weight (128 bytes) + malformed 1D [4] scales (8 bytes)
    let w_bytes = vec![0u8; 4 * 8 * 4];
    data.extend_from_slice(&w_bytes);
    header.insert(
        "encoder.layers.0.self_attn.linear_q.weight".to_owned(),
        serde_json::json!({
            "dtype": "U32",
            "shape": [4, 8],
            "data_offsets": [0, w_bytes.len()]
        }),
    );
    let s_start = data.len();
    let s_bytes = vec![0u8; 4 * 2];
    data.extend_from_slice(&s_bytes);
    header.insert(
        "encoder.layers.0.self_attn.linear_q.scales".to_owned(),
        serde_json::json!({
            "dtype": "BF16",
            "shape": [4],
            "data_offsets": [s_start, s_start + s_bytes.len()]
        }),
    );
    let hdr_bytes = serde_json::to_vec(&serde_json::Value::Object(header)).unwrap();
    let mut raw = Vec::new();
    raw.extend_from_slice(&(hdr_bytes.len() as u64).to_le_bytes());
    raw.extend_from_slice(&hdr_bytes);
    raw.extend_from_slice(&data);
    std::fs::write(dir.path().join("model.safetensors"), raw).unwrap();

    let w = CohereAsrV2Weights::open(dir.path()).unwrap();
    let err = w.active_weight_formats().unwrap_err();
    assert!(
        matches!(err, CohereWeightsError::ShapeMismatch { .. }),
        "expected ShapeMismatch for 1D .scales, got {err:?}"
    );

    // 2. Cross-config mismatch: processor feature_size != encoder num_mel_bins.
    let dir_mel = tempdir().unwrap();
    write_synthetic_checkpoint(dir_mel.path(), ShardLayout::AlignedBf16);
    let proc_path = dir_mel.path().join("processor_config.json");
    let mut proc_json: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(&proc_path).unwrap()).unwrap();
    proc_json["feature_extractor"]["feature_size"] = serde_json::json!(80);
    std::fs::write(&proc_path, proc_json.to_string()).unwrap();
    let err_mel = CohereAsrV2Weights::open(dir_mel.path()).unwrap_err();
    assert!(
        err_mel.to_string().contains("feature_size"),
        "expected feature_size mismatch error, got {err_mel}"
    );

    // 3. Reject U32 weight when config.quantization marks module as `false`.
    #[cfg(feature = "device-tests")]
    {
        let dir_qfalse = tempdir().unwrap();
        write_synthetic_checkpoint(dir_qfalse.path(), ShardLayout::MixedQuantized);
        let cfg_path = dir_qfalse.path().join("config.json");
        let mut cfg_json: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(&cfg_path).unwrap()).unwrap();
        cfg_json["quantization"]["encoder.layers.0.conv.pointwise_conv1"] =
            serde_json::json!(false);
        std::fs::write(&cfg_path, cfg_json.to_string()).unwrap();
        let err_q = CohereAsrV2Model::open(dir_qfalse.path())
            .err()
            .expect("expected rejection for U32 weight marked false in config");
        assert!(
            err_q.to_string().contains("unquantized (false)"),
            "unexpected error: {err_q}"
        );
    }

    // 4. Reject out-of-range alignment_tokenizer token IDs in CohereAsrV2Model::open.
    #[cfg(feature = "device-tests")]
    {
        let dir_tok = tempdir().unwrap();
        write_synthetic_checkpoint(dir_tok.path(), ShardLayout::AlignedBf16);
        let aln_path = dir_tok
            .path()
            .join("alignment_tokenizer")
            .join("tokenizer.json");
        let mut aln_json: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(&aln_path).unwrap()).unwrap();
        aln_json["model"]["vocab"]["oob_tok"] = serde_json::json!(999);
        std::fs::write(&aln_path, aln_json.to_string()).unwrap();
        let err_tok = CohereAsrV2Model::open(dir_tok.path())
            .err()
            .expect("expected rejection for alignment_tokenizer token >= ctc vocab_size");
        assert!(
            err_tok
                .to_string()
                .contains("alignment_head_config.vocab_size"),
            "unexpected error: {err_tok}"
        );
    }
}

#[cfg(feature = "device-tests")]
#[test]
fn planning_bytes_covers_allocated_encoder_and_decoder_workspaces_at_b1_and_b4() {
    let dir = tempdir().unwrap();
    write_synthetic_checkpoint(dir.path(), ShardLayout::AlignedBf16);

    let weights = CohereAsrV2Weights::open(dir.path()).unwrap();
    let plan = weights.planning_bytes();

    let fe = &weights.processor_config.feature_extractor;
    let max_mel_t = (((fe.max_audio_clip_s * f64::from(fe.sampling_rate)) / (fe.hop_length as f64))
        .ceil() as usize)
        .div_ceil(8)
        * 8;
    let max_enc_t = max_mel_t / 8;
    let clamped_max_len = weights
        .generation_config
        .max_length
        .min(weights.config.decoder_config.max_position_embeddings);

    let device = metal::nn::Device::open(&[metal::nn::RMSNORM_KERNEL]).unwrap();

    // Verify both B = 1 and B = 4 (after `ensure_cross_capacity` and `ensure_batch_capacity`).
    for batch_size in [1usize, 4usize] {
        let enc_ws =
            EncoderWorkspace::allocate(&device, &weights.config, batch_size, max_mel_t, true, true)
                .unwrap();
        let mut dec_ws =
            DecoderWorkspace::allocate(&device, &weights.config, max_enc_t, clamped_max_len)
                .unwrap();
        dec_ws
            .ensure_cross_capacity(&device, &weights.config, batch_size * max_enc_t)
            .unwrap();
        dec_ws
            .ensure_batch_capacity(&device, &weights.config, batch_size)
            .unwrap();

        let planned_workspace = (batch_size as u64)
            .saturating_mul(plan.per_chunk_workspace_bytes)
            .saturating_add(plan.per_stream_decoder_bytes);
        let actual_workspace = enc_ws
            .allocated_bytes()
            .saturating_add(dec_ws.allocated_bytes());
        assert!(
            planned_workspace >= actual_workspace,
            "B={batch_size}: planned workspace ({planned_workspace}) < actual ({actual_workspace})"
        );
        // Tightness check: planned budget stays within 25% of actual allocated bytes.
        assert!(
            planned_workspace <= actual_workspace.saturating_mul(5) / 4,
            "B={batch_size}: planned workspace ({planned_workspace}) overly exceeds actual ({actual_workspace})"
        );
    }

    // Verify zero double-residency on zero-copy aligned shard: encoder projections
    // remain `Separate` mmap views while tiny decoder projections remain stacked.
    let gpu = weights.upload(&device).unwrap();
    for layer in &gpu.encoder_layers {
        assert!(matches!(
            layer.ffn1_gate_up,
            cohere_asr_v2::weights::StackedCohereLinear::Separate(_)
        ));
        assert!(matches!(
            layer.attn_qkv,
            cohere_asr_v2::weights::StackedCohereLinear::Separate(_)
        ));
        assert!(matches!(
            layer.ffn2_gate_up,
            cohere_asr_v2::weights::StackedCohereLinear::Separate(_)
        ));
    }
    for layer in &gpu.decoder_layers {
        assert!(matches!(
            layer.self_qkv,
            cohere_asr_v2::weights::StackedCohereLinear::Stacked { .. }
        ));
        assert!(matches!(
            layer.cross_kv,
            cohere_asr_v2::weights::StackedCohereLinear::Stacked { .. }
        ));
        assert!(matches!(
            layer.ffn_gate_up,
            cohere_asr_v2::weights::StackedCohereLinear::Stacked { .. }
        ));
    }
}
