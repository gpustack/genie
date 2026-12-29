#![forbid(unsafe_code)]

//! Phase 3 oracle parity, negative controls, `data_base % 16 == 8` alignment
//! regression, SWA `2047/2048/2049` boundary verification, `eps = 1e-8`
//! stability, `AneFfnHost` / `Q4G64` mixed precision, DFlash-2 layer-tap
//! capture, teacher-forced NLL/PPL, and ViT-G/14 multimodal injection parity.

use std::fs;
use std::path::Path;

#[cfg(feature = "device-tests")]
use blocks::NormWeightCentering;
#[cfg(feature = "device-tests")]
use metal::ane_ffn::{swa_ring_supports_zero_copy_retry, AneFfnHost};
#[cfg(feature = "device-tests")]
use metal::kv_pool::KvFormat;
#[cfg(feature = "device-tests")]
use metal::nn::norm_qk::{encode_rmsnorm_post_add_f32, RMSNORM_POST_ADD_F32_KERNEL};
#[cfg(feature = "device-tests")]
use metal::nn::swa_attn::SwaRingDtype;
#[cfg(feature = "device-tests")]
use metal::nn::{ActivationFormat, Device};
#[cfg(feature = "device-tests")]
use muse_glimmer::{
    bytes_to_f32_vec, is_identity_prefix, patchify_image, patchify_video,
    rms_norm_fp16_accum_negative_control, vision_forward_cpu, LogitMode, MuseGlimmerConfig,
    MuseGlimmerModel, MuseGlimmerRuntimeOptions, MuseGlimmerVerifyLane, MuseGlimmerWeights,
    VisionCpuWeights, VisionInjection,
};
use muse_glimmer::{
    compare_logits, f32_slice_to_bytes, f32_to_bf16_rne, round_f32_to_bf16_f32,
    MuseGlimmerCpuModel, OracleFaultMode,
};
use serde_json::json;

// ---------------------------------------------------------------------------
// Deterministic synthetic mini-model generator
// ---------------------------------------------------------------------------

struct MiniCheckpointSpec {
    num_layers: usize,
    hidden_size: usize,
    intermediate_size: usize,
    num_attention_heads: usize,
    num_key_value_heads: usize,
    head_dim: usize,
    vocab_size: usize,
    sliding_window: usize,
    one_centered_mlx: bool,
    q4_ffn: bool,
    mlx_prefix: bool,
    force_unaligned_mod16_eq_8: bool,
    include_vision: bool,
    corrupt_vision_quantized: bool,
    large_lm_head_for_softcap: bool,
    f32_weights: bool,
}

impl Default for MiniCheckpointSpec {
    fn default() -> Self {
        Self {
            num_layers: 4,
            hidden_size: 128,
            intermediate_size: 256,
            num_attention_heads: 4,
            num_key_value_heads: 2,
            head_dim: 128,
            vocab_size: 64,
            sliding_window: 4,
            one_centered_mlx: false,
            q4_ffn: false,
            mlx_prefix: false,
            force_unaligned_mod16_eq_8: true,
            include_vision: false,
            corrupt_vision_quantized: false,
            large_lm_head_for_softcap: false,
            f32_weights: false,
        }
    }
}

fn det_vec(len: usize, seed: u64, scale: f32) -> Vec<f32> {
    let mut state = seed.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let mut out = Vec::with_capacity(len);
    for _ in 0..len {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let bits = ((state >> 40) as u32) as f32 / ((1u32 << 24) as f32);
        out.push((bits * 2.0 - 1.0) * scale);
    }
    out
}

fn to_bf16_bytes(vals: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 2);
    for &v in vals {
        out.extend_from_slice(&f32_to_bf16_rne(v).to_le_bytes());
    }
    out
}

/// Affine group-64 4-bit quantizer matching MLX `Q4G64` layout (`u32` packed + `bf16` scales/biases).
fn quantize_q4g64(vals: &[f32], out_f: usize, in_f: usize) -> (Vec<u8>, Vec<u8>, Vec<u8>) {
    assert_eq!(in_f % 64, 0);
    let groups = in_f / 64;
    let words_per_row = in_f / 8;
    let mut packed = vec![0u32; out_f * words_per_row];
    let mut scales = Vec::with_capacity(out_f * groups * 2);
    let mut biases = Vec::with_capacity(out_f * groups * 2);

    for r in 0..out_f {
        for g in 0..groups {
            let slice = &vals[r * in_f + g * 64..r * in_f + (g + 1) * 64];
            let min_v = slice.iter().copied().fold(f32::INFINITY, f32::min);
            let max_v = slice.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let s = ((max_v - min_v) / 15.0).max(1e-6);
            let s_bf16 = round_f32_to_bf16_f32(s);
            let b_bf16 = round_f32_to_bf16_f32(min_v);
            scales.extend_from_slice(&f32_to_bf16_rne(s_bf16).to_le_bytes());
            biases.extend_from_slice(&f32_to_bf16_rne(b_bf16).to_le_bytes());
            for (k, &val) in slice.iter().enumerate() {
                let col = g * 64 + k;
                let q = (((val - b_bf16) / s_bf16).round().clamp(0.0, 15.0)) as u32;
                let w_idx = r * words_per_row + col / 8;
                let shift = (col % 8) * 4;
                packed[w_idx] |= q << shift;
            }
        }
    }
    let packed_bytes: Vec<u8> = packed.into_iter().flat_map(|w| w.to_le_bytes()).collect();
    (packed_bytes, scales, biases)
}

fn write_safetensors(
    path: &Path,
    tensors: &[(String, &'static str, Vec<usize>, Vec<u8>)],
    force_mod16_eq_8: bool,
) -> u64 {
    let mut header = serde_json::Map::new();
    let mut cursor = 0usize;
    let mut body = Vec::new();
    for (name, dtype, shape, data) in tensors {
        let start = cursor;
        let end = start + data.len();
        header.insert(
            name.clone(),
            json!({
                "dtype": dtype,
                "shape": shape,
                "data_offsets": [start, end],
            }),
        );
        body.extend_from_slice(data);
        cursor = end;
    }
    let mut hdr_bytes = serde_json::to_vec(&header).expect("serialize header");
    let target = if force_mod16_eq_8 { 8 } else { 0 };
    while (8 + hdr_bytes.len()) % 16 != target {
        hdr_bytes.push(b' ');
    }
    let data_base = 8 + hdr_bytes.len() as u64;
    let mut file_bytes = Vec::with_capacity(data_base as usize + body.len());
    file_bytes.extend_from_slice(&(hdr_bytes.len() as u64).to_le_bytes());
    file_bytes.extend_from_slice(&hdr_bytes);
    file_bytes.extend_from_slice(&body);
    fs::write(path, file_bytes).expect("write safetensors");
    data_base
}

fn build_mini_checkpoint(dir: &Path, spec: &MiniCheckpointSpec) -> u64 {
    let layer_types: Vec<&str> = (0..spec.num_layers)
        .map(|i| {
            if (i + 1) % 4 == 0 {
                "full_attention"
            } else {
                "sliding_attention"
            }
        })
        .collect();
    let layer_rope_theta: Vec<f64> = layer_types
        .iter()
        .map(|&k| {
            if k == "full_attention" {
                0.0
            } else {
                500_000.0
            }
        })
        .collect();

    let v_hidden = 64usize;
    let v_inter = 128usize;
    let v_heads = 4usize;
    let v_layers = 4usize;
    let v_pos_side = 4usize;
    let v_merge = 2usize;
    let v_proj_hidden = 64usize;
    let v_out_hidden = v_hidden * v_merge * v_merge; // 256

    let mut cfg = json!({
        "architectures": ["MuseGlimmerForConditionalGeneration"],
        "model_type": "muse_glimmer",
        "image_token_id": 200092,
        "video_token_id": 200091,
        "out_hidden_size": v_out_hidden,
        "projector_hidden_size": v_proj_hidden,
        "projector_hidden_act": "gelu",
        "text_config": {
            "model_type": "muse_glimmer_text",
            "hidden_size": spec.hidden_size,
            "intermediate_size": spec.intermediate_size,
            "num_hidden_layers": spec.num_layers,
            "num_attention_heads": spec.num_attention_heads,
            "num_key_value_heads": spec.num_key_value_heads,
            "head_dim": spec.head_dim,
            "vocab_size": spec.vocab_size,
            "max_position_embeddings": 8192,
            "sliding_window": spec.sliding_window,
            "layer_types": layer_types,
            "layer_rope_theta": layer_rope_theta,
            "rope_parameters": { "rope_theta": 500000.0, "rope_type": "default" },
            "rms_norm_eps": 1e-5,
            "post_norm_eps": 1e-8,
            "qk_scale_factor": 3.87,
            "output_multiplier": 0.19611613513818404,
            "final_logit_softcapping": 20.0,
            "hidden_activation": "silu",
            "attention_bias": false,
            "tie_word_embeddings": false,
            "bos_token_id": 200000,
            "eos_token_id": 200001,
            "pad_token_id": 200018
        }
    });

    if spec.include_vision {
        cfg["vision_config"] = json!({
            "model_type": "muse_glimmer_vision",
            "hidden_size": v_hidden,
            "intermediate_size": v_inter,
            "num_hidden_layers": v_layers,
            "num_attention_heads": v_heads,
            "patch_size": 14,
            "patch_temporal": 2,
            "merge_size": v_merge,
            "pos_emb_height": v_pos_side,
            "pos_emb_width": v_pos_side,
            "max_position_embeddings": v_pos_side * v_pos_side,
            "layer_norm_eps": 1e-5,
            "hidden_act": "gelu",
            "use_ij_pos_encoding": true,
            "video_compression_ratio": 4,
            "rope_parameters": { "rope_theta": 10000.0, "rope_type": "default" },
            "layer_types": ["window_attention", "window_attention", "window_attention", "full_attention"]
        });
    }
    if spec.one_centered_mlx {
        cfg["quantization"] = json!({ "group_size": 64, "bits": 4, "mode": "affine" });
        cfg["norm_weight_centering"] = json!("one_centered");
    }

    fs::write(dir.join("config.json"), cfg.to_string()).expect("write config.json");
    fs::write(
        dir.join("generation_config.json"),
        json!({
            "bos_token_id": 200000,
            "eos_token_id": [200001, 200008],
            "pad_token_id": 200018,
            "do_sample": true,
            "temperature": 1.0,
            "top_p": 0.95,
            "top_k": 64
        })
        .to_string(),
    )
    .expect("write generation_config.json");

    let text_prefix = if spec.mlx_prefix {
        "language_model.model."
    } else {
        "model.language_model."
    };
    let head_prefix = if spec.mlx_prefix {
        "language_model."
    } else {
        ""
    };

    let h = spec.hidden_size;
    let inter = spec.intermediate_size;
    let q_dim = spec.num_attention_heads * spec.head_dim;
    let kv_dim = spec.num_key_value_heads * spec.head_dim;
    let v = spec.vocab_size;

    let mut tensors: Vec<(String, &'static str, Vec<usize>, Vec<u8>)> = Vec::new();
    let f32_mode = spec.f32_weights;
    let push_weight = |tensors: &mut Vec<(String, &'static str, Vec<usize>, Vec<u8>)>,
                       name: String,
                       shape: Vec<usize>,
                       vals: Vec<f32>| {
        if f32_mode {
            tensors.push((name, "F32", shape, f32_slice_to_bytes(&vals)));
        } else {
            tensors.push((name, "BF16", shape, to_bf16_bytes(&vals)));
        }
    };
    fn push_bf16(
        tensors: &mut Vec<(String, &'static str, Vec<usize>, Vec<u8>)>,
        name: String,
        shape: Vec<usize>,
        vals: Vec<f32>,
    ) {
        tensors.push((name, "BF16", shape, to_bf16_bytes(&vals)));
    }

    let lm_scale = if spec.large_lm_head_for_softcap {
        10.0
    } else {
        0.35
    };
    push_weight(
        &mut tensors,
        format!("{text_prefix}embed_tokens.weight"),
        vec![v, h],
        det_vec(v * h, 1, 0.5),
    );
    push_weight(
        &mut tensors,
        format!("{head_prefix}lm_head.weight"),
        vec![v, h],
        det_vec(v * h, 2, lm_scale),
    );
    // Final norm is ALWAYS unshifted (`w`), intentionally centered near 0.9 so shifting +1.0 visibly breaks parity!
    let final_norm: Vec<f32> = det_vec(h, 3, 0.2).into_iter().map(|x| 0.9 + x).collect();
    push_weight(
        &mut tensors,
        format!("{text_prefix}norm.weight"),
        vec![h],
        final_norm,
    );

    let norm_base = if spec.one_centered_mlx { 0.88 } else { -0.12 };
    for i in 0..spec.num_layers {
        let p = format!("{text_prefix}layers.{i}.");
        let seed_base = 100 + (i as u64) * 31;
        for (k, name) in [
            "input_layernorm.weight",
            "post_attention_layernorm.weight",
            "pre_feedforward_layernorm.weight",
            "post_feedforward_layernorm.weight",
        ]
        .into_iter()
        .enumerate()
        {
            let vals: Vec<f32> = det_vec(h, seed_base + k as u64, 0.15)
                .into_iter()
                .map(|x| norm_base + x)
                .collect();
            push_weight(&mut tensors, format!("{p}{name}"), vec![h], vals);
        }

        push_weight(
            &mut tensors,
            format!("{p}self_attn.q_proj.weight"),
            vec![q_dim, h],
            det_vec(q_dim * h, seed_base + 10, 0.15),
        );
        push_weight(
            &mut tensors,
            format!("{p}self_attn.k_proj.weight"),
            vec![kv_dim, h],
            det_vec(kv_dim * h, seed_base + 11, 0.15),
        );
        push_weight(
            &mut tensors,
            format!("{p}self_attn.v_proj.weight"),
            vec![kv_dim, h],
            det_vec(kv_dim * h, seed_base + 12, 0.15),
        );
        push_weight(
            &mut tensors,
            format!("{p}self_attn.gate_proj.weight"),
            vec![q_dim, h],
            det_vec(q_dim * h, seed_base + 13, 0.15),
        );
        push_weight(
            &mut tensors,
            format!("{p}self_attn.o_proj.weight"),
            vec![h, q_dim],
            det_vec(h * q_dim, seed_base + 14, 0.12),
        );

        let mlp_specs = [
            ("mlp.gate_proj", inter, h, seed_base + 20),
            ("mlp.up_proj", inter, h, seed_base + 21),
            ("mlp.down_proj", h, inter, seed_base + 22),
        ];
        for (name, out_f, in_f, s) in mlp_specs {
            let raw = det_vec(out_f * in_f, s, 0.12);
            if spec.q4_ffn {
                let (packed, scales, biases) = quantize_q4g64(&raw, out_f, in_f);
                tensors.push((
                    format!("{p}{name}.weight"),
                    "U32",
                    vec![out_f, in_f / 8],
                    packed,
                ));
                tensors.push((
                    format!("{p}{name}.scales"),
                    "BF16",
                    vec![out_f, in_f / 64],
                    scales,
                ));
                tensors.push((
                    format!("{p}{name}.biases"),
                    "BF16",
                    vec![out_f, in_f / 64],
                    biases,
                ));
            } else {
                push_weight(
                    &mut tensors,
                    format!("{p}{name}.weight"),
                    vec![out_f, in_f],
                    raw,
                );
            }
        }
    }

    if spec.include_vision {
        let patch_in = 2 * 3 * 14 * 14;
        push_bf16(
            &mut tensors,
            "model.vision_tower.patch_embedder.patch_embedding.weight".into(),
            vec![v_hidden, patch_in],
            det_vec(v_hidden * patch_in, 900, 0.05),
        );
        push_bf16(
            &mut tensors,
            "model.vision_tower.patch_embedder.position_embedding_table.weight".into(),
            vec![v_pos_side * v_pos_side, v_hidden],
            det_vec(v_pos_side * v_pos_side * v_hidden, 901, 0.1),
        );
        push_bf16(
            &mut tensors,
            "model.vision_tower.ln_pre.weight".into(),
            vec![v_hidden],
            vec![1.0; v_hidden],
        );
        push_bf16(
            &mut tensors,
            "model.vision_tower.ln_pre.bias".into(),
            vec![v_hidden],
            vec![0.0; v_hidden],
        );
        push_bf16(
            &mut tensors,
            "model.vision_tower.ln_post.weight".into(),
            vec![v_hidden],
            vec![1.0; v_hidden],
        );
        push_bf16(
            &mut tensors,
            "model.vision_tower.ln_post.bias".into(),
            vec![v_hidden],
            vec![0.0; v_hidden],
        );
        for i in 0..v_layers {
            let p = format!("model.vision_tower.layers.{i}.");
            let s = 1000 + (i as u64) * 20;
            push_bf16(
                &mut tensors,
                format!("{p}norm1.weight"),
                vec![v_hidden],
                vec![1.0; v_hidden],
            );
            push_bf16(
                &mut tensors,
                format!("{p}norm1.bias"),
                vec![v_hidden],
                vec![0.0; v_hidden],
            );
            push_bf16(
                &mut tensors,
                format!("{p}norm2.weight"),
                vec![v_hidden],
                vec![1.0; v_hidden],
            );
            push_bf16(
                &mut tensors,
                format!("{p}norm2.bias"),
                vec![v_hidden],
                vec![0.0; v_hidden],
            );
            for (k, proj) in ["attn.q_proj", "attn.k_proj", "attn.v_proj", "attn.proj"]
                .into_iter()
                .enumerate()
            {
                push_bf16(
                    &mut tensors,
                    format!("{p}{proj}.weight"),
                    vec![v_hidden, v_hidden],
                    det_vec(v_hidden * v_hidden, s + k as u64, 0.1),
                );
                push_bf16(
                    &mut tensors,
                    format!("{p}{proj}.bias"),
                    vec![v_hidden],
                    det_vec(v_hidden, s + 10 + k as u64, 0.02),
                );
            }
            push_bf16(
                &mut tensors,
                format!("{p}mlp.fc1.weight"),
                vec![v_inter, v_hidden],
                det_vec(v_inter * v_hidden, s + 15, 0.1),
            );
            push_bf16(
                &mut tensors,
                format!("{p}mlp.fc1.bias"),
                vec![v_inter],
                det_vec(v_inter, s + 16, 0.02),
            );
            push_bf16(
                &mut tensors,
                format!("{p}mlp.fc2.weight"),
                vec![v_hidden, v_inter],
                det_vec(v_hidden * v_inter, s + 17, 0.1),
            );
            push_bf16(
                &mut tensors,
                format!("{p}mlp.fc2.bias"),
                vec![v_hidden],
                det_vec(v_hidden, s + 18, 0.02),
            );
        }
        push_bf16(
            &mut tensors,
            "model.vision_adapter.fc1.weight".into(),
            vec![v_proj_hidden, v_out_hidden],
            det_vec(v_proj_hidden * v_out_hidden, 2000, 0.1),
        );
        push_bf16(
            &mut tensors,
            "model.vision_adapter.fc2.weight".into(),
            vec![v_proj_hidden, v_proj_hidden],
            det_vec(v_proj_hidden * v_proj_hidden, 2001, 0.1),
        );
        if spec.corrupt_vision_quantized {
            tensors.push((
                "model.vision_projection.weight".into(),
                "U32",
                vec![h, v_proj_hidden / 8],
                vec![0u8; h * (v_proj_hidden / 8) * 4],
            ));
        } else {
            push_bf16(
                &mut tensors,
                "model.vision_projection.weight".into(),
                vec![h, v_proj_hidden],
                det_vec(h * v_proj_hidden, 2002, 0.1),
            );
        }
    }

    write_safetensors(
        &dir.join("model.safetensors"),
        &tensors,
        spec.force_unaligned_mod16_eq_8,
    )
}

// ---------------------------------------------------------------------------
// CPU-only Oracle Negative Control (always runs even under --no-default-features)
// ---------------------------------------------------------------------------

#[test]
fn cpu_oracle_negative_controls_detect_every_scoring_and_norm_fault() {
    let dir = tempfile::tempdir().expect("tempdir");
    let spec = MiniCheckpointSpec {
        large_lm_head_for_softcap: true,
        q4_ffn: true,
        one_centered_mlx: true,
        ..Default::default()
    };
    let data_base = build_mini_checkpoint(dir.path(), &spec);
    assert_eq!(data_base % 16, 8);

    let mut cpu = MuseGlimmerCpuModel::open(dir.path()).expect("open cpu oracle");
    let prompt = [1u32, 7, 13, 29, 42, 5];
    let mut exact_cache = cpu.new_cache();
    let exact = cpu.forward(&mut exact_cache, &prompt, None);
    let exact_last = &exact.logits[(prompt.len() - 1) * spec.vocab_size..];

    for fault in [
        OracleFaultMode::DropOutputMultiplier,
        OracleFaultMode::DropSoftcap,
        OracleFaultMode::SwapMultiplierSoftcap,
        OracleFaultMode::ShiftFinalNorm,
        OracleFaultMode::ScaleKeyWithQkFactor,
    ] {
        cpu.fault_mode = fault;
        let mut cache = cpu.new_cache();
        let bad = cpu.forward(&mut cache, &prompt, None);
        let bad_last = &bad.logits[(prompt.len() - 1) * spec.vocab_size..];
        let cmp = compare_logits(exact_last, bad_last);
        assert!(
            cmp.max_abs_diff > 0.2 || cmp.kl_divergence > 1e-2,
            "CPU oracle negative control {fault:?} failed to diverge: {cmp:?}"
        );
    }
}

// ---------------------------------------------------------------------------
// Phase 3 Oracle Parity & Negative Control Tests
// ---------------------------------------------------------------------------

#[cfg(feature = "device-tests")]
#[test]
fn phase3_oracle_layer_tap_full_vocab_kl_parity_and_negative_controls() {
    let dir = tempfile::tempdir().expect("tempdir");
    let spec = MiniCheckpointSpec {
        large_lm_head_for_softcap: true,
        ..Default::default()
    };
    let data_base = build_mini_checkpoint(dir.path(), &spec);
    assert_eq!(data_base % 16, 8, "fixture must exercise unaligned mod16=8");

    let opts = MuseGlimmerRuntimeOptions {
        max_context: 128,
        max_batch_tokens: 32,
        kv_format: KvFormat::Bf16,
        swa_dtype: SwaRingDtype::Bf16,
        page_size: 32,
        round_qk_bf16: true,
        load_vision: false,
        ..Default::default()
    };
    let model = MuseGlimmerModel::open(dir.path(), opts).expect("open gpu model");
    assert_eq!(
        model.layer_norm_centering(),
        NormWeightCentering::ZeroCentered
    );
    assert_eq!(model.alignment_warnings().len(), 1);
    assert!(model.alignment_warnings()[0].starts_with("genie: warning:"));
    assert!(model.alignment_warnings()[0].contains("mod 16 = 8"));

    let mut cpu = MuseGlimmerCpuModel::open(dir.path()).expect("open cpu oracle");
    let mut cpu_cache = cpu.new_cache();
    let mut gpu_session = model.new_session().expect("new session");
    let capture = model
        .new_capture_plan(&[0, 1, 2, 3], 16)
        .expect("capture plan");

    // 7-token prompt crosses sliding_window=4 on the 3 local layers while keeping full context on global layer 3!
    let prompt = [1u32, 7, 13, 29, 42, 5, 19];
    let gpu_prefill = model
        .forward_chunk(
            &mut gpu_session,
            &prompt,
            None,
            LogitMode::AllTokens,
            Some(&capture),
        )
        .expect("gpu prefill");
    let cpu_prefill = cpu.forward(&mut cpu_cache, &prompt, None);

    // 1. Verify layer-tap hidden states at all 4 layers (BF16-rounded; ULP at mag ~6 is 0.03125).
    for (layer_idx, cpu_h) in cpu_prefill.layer_hidden_states.iter().enumerate().take(4) {
        let gpu_h = capture
            .read_slot_f32(layer_idx, prompt.len())
            .expect("read capture slot");
        let mut max_h_diff = 0.0f64;
        let mut max_mag = 0.0f64;
        for (&g, &c) in gpu_h.iter().zip(cpu_h.iter()) {
            // Confirm GPU capture values are exact IEEE BF16-rounded values!
            assert_eq!(g.to_bits(), round_f32_to_bf16_f32(g).to_bits());
            let d = (f64::from(g) - f64::from(c)).abs();
            if d > max_h_diff {
                max_h_diff = d;
            }
            let m = f64::from(c).abs();
            if m > max_mag {
                max_mag = m;
            }
        }
        let rel = max_h_diff / max_mag.max(1.0);
        assert!(
            rel < 2.5e-2,
            "layer {layer_idx} hidden state max_abs {max_h_diff:.6} (max_mag={max_mag:.4}, rel={rel:.4}) exceeded tolerance"
        );
    }

    // 1b. Strict FP32-weights + FP32-KV exact reference parity (`round_qk_bf16: false`
    //     proves zero algorithmic error to `KL < 1e-9`; `round_qk_bf16: true` exercises
    //     BF16-rounded Q/K for both M=1 and batched prefill).
    {
        let f32_dir = tempfile::tempdir().expect("f32 tempdir");
        let f32_spec = MiniCheckpointSpec {
            f32_weights: true,
            large_lm_head_for_softcap: true,
            force_unaligned_mod16_eq_8: true,
            ..Default::default()
        };
        build_mini_checkpoint(f32_dir.path(), &f32_spec);

        // Strict FP32 zero-error pass (`round_qk_bf16: false`) avoids discontinuous
        // BF16 rounding so pure FP32 SWA + linear + KvPagePool matches to `KL < 1e-9`.
        let f32_exact_model = MuseGlimmerModel::open(
            f32_dir.path(),
            MuseGlimmerRuntimeOptions {
                max_context: 128,
                max_batch_tokens: 32,
                kv_format: KvFormat::Fp32,
                activation_format: ActivationFormat::Fp32,
                swa_dtype: SwaRingDtype::F32,
                page_size: 32,
                round_qk_bf16: false,
                load_vision: false,
                ..Default::default()
            },
        )
        .expect("open f32 exact model");
        let mut f32_exact_cpu =
            MuseGlimmerCpuModel::open(f32_dir.path()).expect("open f32 exact cpu oracle");
        f32_exact_cpu.round_qk_bf16 = false;
        let mut f32_exact_sess = f32_exact_model.new_session().expect("f32 exact session");
        let mut f32_exact_cpu_cache = f32_exact_cpu.new_cache();
        for (idx, &tok) in prompt.iter().enumerate() {
            let gpu_m1 = f32_exact_model
                .forward_chunk(
                    &mut f32_exact_sess,
                    &[tok],
                    None,
                    LogitMode::LastToken,
                    None,
                )
                .expect("f32 exact m1 decode");
            let cpu_m1 = f32_exact_cpu.forward(&mut f32_exact_cpu_cache, &[tok], None);
            let cmp = compare_logits(&cpu_m1.logits, &gpu_m1);
            assert!(
                cmp.max_abs_diff < 1e-4 && cmp.kl_divergence < 1e-9 && cmp.greedy_match,
                "FP32 M=1 strict parity (round_qk_bf16=false) failed at pos {idx}: {cmp:?}"
            );
        }

        // With `round_qk_bf16: true`, a 1-ULP FP32 `rsqrt` difference across Apple GPU
        // families (Apple8 vs Apple10) can flip a Q/K coordinate across a BF16 half-ULP
        // midpoint, so allow `< 1e-6` KL here while the `round_qk_bf16: false` pass
        // above enforces `< 1e-9` KL.
        let f32_model = MuseGlimmerModel::open(
            f32_dir.path(),
            MuseGlimmerRuntimeOptions {
                max_context: 128,
                max_batch_tokens: 32,
                kv_format: KvFormat::Fp32,
                activation_format: ActivationFormat::Fp32,
                swa_dtype: SwaRingDtype::F32,
                page_size: 32,
                round_qk_bf16: true,
                load_vision: false,
                ..Default::default()
            },
        )
        .expect("open f32 bf16-qk model");
        let f32_cpu = MuseGlimmerCpuModel::open(f32_dir.path()).expect("open f32 cpu oracle");
        let mut f32_cpu_cache = f32_cpu.new_cache();
        let mut f32_m1_sess = f32_model.new_session().expect("f32 m1 session");
        let mut f32_m1_cpu_cache = f32_cpu.new_cache();
        for (idx, &tok) in prompt.iter().enumerate() {
            let gpu_m1 = f32_model
                .forward_chunk(&mut f32_m1_sess, &[tok], None, LogitMode::LastToken, None)
                .expect("f32 m1 decode");
            let cpu_m1 = f32_cpu.forward(&mut f32_m1_cpu_cache, &[tok], None);
            let cmp = compare_logits(&cpu_m1.logits, &gpu_m1);
            assert!(
                cmp.max_abs_diff < 1e-2 && cmp.kl_divergence < 1e-6 && cmp.greedy_match,
                "FP32 M=1 bf16-qk parity failed at pos {idx}: {cmp:?}"
            );
        }

        // Batched prefill uses Metal 3 FP16 MMA SWA attention (`simdgroup_half8x8`) -> tight KL < 1e-4.
        let mut f32_sess = f32_model.new_session().expect("f32 session");
        let f32_gpu_logits = f32_model
            .forward_chunk(&mut f32_sess, &prompt, None, LogitMode::AllTokens, None)
            .expect("f32 prefill");
        let f32_cpu_out = f32_cpu.forward(&mut f32_cpu_cache, &prompt, None);
        for row in 0..prompt.len() {
            let ref_row = &f32_cpu_out.logits[row * spec.vocab_size..(row + 1) * spec.vocab_size];
            let gpu_row = &f32_gpu_logits[row * spec.vocab_size..(row + 1) * spec.vocab_size];
            let cmp = compare_logits(ref_row, gpu_row);
            assert!(
                cmp.max_abs_diff < 0.2 && cmp.kl_divergence < 1e-4 && cmp.greedy_match,
                "FP32 prefill parity failed on row {row}: {cmp:?}"
            );
        }
    }

    // 2. Verify full-vocab post-multiplier + post-softcap logit max-abs, KL divergence, and 100% greedy match!
    let vocab = spec.vocab_size;
    for row in 0..prompt.len() {
        let ref_row = &cpu_prefill.logits[row * vocab..(row + 1) * vocab];
        let gpu_row = &gpu_prefill[row * vocab..(row + 1) * vocab];
        let cmp = compare_logits(ref_row, gpu_row);
        assert!(
            cmp.max_abs_diff < 0.75 && cmp.kl_divergence < 1e-2 && cmp.greedy_match,
            "prefill row {row} parity failed: {cmp:?}"
        );
    }

    // 3. Verify 4-step single-token decode (M=1) parity past SWA window.
    let decode_tokens = [3u32, 11, 22, 60];
    for (step, &tok) in decode_tokens.iter().enumerate() {
        let gpu_logits = model
            .forward_chunk(&mut gpu_session, &[tok], None, LogitMode::LastToken, None)
            .expect("gpu decode");
        let cpu_out = cpu.forward(&mut cpu_cache, &[tok], None);
        let cmp = compare_logits(&cpu_out.logits, &gpu_logits);
        assert!(
            cmp.max_abs_diff < 0.75 && cmp.kl_divergence < 1e-2 && cmp.greedy_match,
            "decode step {step} parity failed: {cmp:?}"
        );
    }

    // 4. Mandatory negative controls: dropping/swapping output_multiplier or softcap,
    //    shifting final norm, or scaling K with qk_scale_factor MUST FAIL parity!
    let last_gpu_prefill = &gpu_prefill[(prompt.len() - 1) * vocab..prompt.len() * vocab];
    for fault in [
        OracleFaultMode::DropOutputMultiplier,
        OracleFaultMode::DropSoftcap,
        OracleFaultMode::SwapMultiplierSoftcap,
        OracleFaultMode::ShiftFinalNorm,
        OracleFaultMode::ScaleKeyWithQkFactor,
    ] {
        cpu.fault_mode = fault;
        let mut bad_cache = cpu.new_cache();
        let bad_out = cpu.forward(&mut bad_cache, &prompt, None);
        let bad_row = &bad_out.logits[(prompt.len() - 1) * vocab..prompt.len() * vocab];
        let cmp = compare_logits(bad_row, last_gpu_prefill);
        assert!(
            cmp.max_abs_diff > 0.2 || cmp.kl_divergence > 1e-2,
            "negative control {fault:?} unexpectedly passed parity: {cmp:?}"
        );
    }
}

#[cfg(feature = "device-tests")]
#[test]
fn one_centered_mlx_dual_prefix_q4g64_ane_ffn_host_and_vocab_parts() {
    let dir = tempfile::tempdir().expect("tempdir");
    let spec = MiniCheckpointSpec {
        one_centered_mlx: true,
        q4_ffn: true,
        mlx_prefix: true,
        force_unaligned_mod16_eq_8: false,
        ..Default::default()
    };
    let data_base = build_mini_checkpoint(dir.path(), &spec);
    assert_eq!(data_base % 16, 0);

    let opts = MuseGlimmerRuntimeOptions {
        max_context: 128,
        max_batch_tokens: 32,
        kv_format: KvFormat::Bf16,
        activation_format: metal::nn::ActivationFormat::Bf16,
        swa_dtype: SwaRingDtype::F32,
        page_size: 32,
        round_qk_bf16: true,
        load_vision: false,
        ..Default::default()
    };
    let model = MuseGlimmerModel::open(dir.path(), opts).expect("open mlx q4 model");
    assert_eq!(
        model.layer_norm_centering(),
        NormWeightCentering::OneCentered
    );
    assert!(model.centering_warning().is_none());
    assert!(model.alignment_warnings().is_empty());

    // AneFfnHost exports Q4G64 weights for all 4 layers.
    let ane_layers = model.ane_ffn_layer_weights();
    assert_eq!(ane_layers.len(), 4);
    assert!(ane_layers.iter().all(Option::is_some));
    assert_eq!(model.ffn_dimensions(), (128, 256));
    assert!(swa_ring_supports_zero_copy_retry(2048, 3072, 1024, 1024));

    // Borrowed DFlash-2 raw vocab parts (`draftEmbeddingNorm = false`, `draftSoftcap = false`).
    let vocab_parts = model.vocab_parts();
    assert_eq!(vocab_parts.vocab_size, 64);
    assert_eq!(vocab_parts.hidden_size, 128);

    // Full-vocab logit & KL parity against FP64 CPU dequantized oracle.
    let cpu = MuseGlimmerCpuModel::open(dir.path()).expect("open cpu oracle");
    let mut cpu_cache = cpu.new_cache();
    let mut gpu_session = model.new_session().expect("session");
    let tokens = [2u32, 9, 14, 31, 47, 63];
    let gpu_logits = model
        .forward_chunk(&mut gpu_session, &tokens, None, LogitMode::LastToken, None)
        .expect("gpu forward");
    let cpu_out = cpu.forward(&mut cpu_cache, &tokens, None);
    let ref_last = &cpu_out.logits[(tokens.len() - 1) * 64..tokens.len() * 64];
    let cmp = compare_logits(ref_last, &gpu_logits);
    assert!(
        cmp.max_abs_diff < 5e-2 && cmp.kl_divergence < 1e-4 && cmp.greedy_match,
        "Q4G64 OneCentered parity failed: {cmp:?}"
    );
}

#[cfg(feature = "device-tests")]
#[test]
fn swa_2047_2048_2049_boundary_and_snapshot_and_tree_compaction() {
    let dir = tempfile::tempdir().expect("tempdir");
    // Exact Muse Glimmer sliding_window = 2048 with minimal 1-layer local SWA + 1-layer global NoPE
    // so 2049 tokens run swiftly while testing the exact 2047/2048/2049 eviction boundary!
    let spec = MiniCheckpointSpec {
        num_layers: 4,
        hidden_size: 128,
        intermediate_size: 128,
        num_attention_heads: 4,
        num_key_value_heads: 2,
        head_dim: 128,
        vocab_size: 32,
        sliding_window: 2048,
        one_centered_mlx: true,
        force_unaligned_mod16_eq_8: false,
        ..Default::default()
    };
    build_mini_checkpoint(dir.path(), &spec);

    let opts = MuseGlimmerRuntimeOptions {
        max_context: 2100,
        max_batch_tokens: 512,
        kv_format: KvFormat::Bf16,
        swa_dtype: SwaRingDtype::Bf16,
        page_size: 32,
        round_qk_bf16: true,
        load_vision: false,
        ..Default::default()
    };
    let model = MuseGlimmerModel::open(dir.path(), opts).expect("open model");
    let mut session = model.new_session().expect("session");
    assert_eq!(session.swa_ring_capacity(), 2048 + 512);
    assert_eq!(session.local_layer_count(), 3);

    // Prefill 2047 tokens in chunks of 512 (ending at logical position 2046, seq_len = 2047).
    let prefix: Vec<u32> = (0..2047u32).map(|i| (i * 7 + 3) % 32).collect();
    for chunk in prefix.chunks(512) {
        let _ = model
            .forward_chunk(&mut session, chunk, None, LogitMode::None, None)
            .expect("prefill chunk");
    }
    assert_eq!(session.seq_len(), 2047);

    // Snapshot right at 2047 (just before crossing SWA-2048).
    let snap_2047 = session.snapshot().expect("snapshot 2047");

    // Advance through positions 2047 (window = 0..=2047), 2048 (window = 1..=2048), 2049 (window = 2..=2049).
    let l2047 = model
        .forward_chunk(&mut session, &[5], None, LogitMode::LastToken, None)
        .expect("pos 2047");
    let l2048 = model
        .forward_chunk(&mut session, &[11], None, LogitMode::LastToken, None)
        .expect("pos 2048");
    let l2049 = model
        .forward_chunk(&mut session, &[19], None, LogitMode::LastToken, None)
        .expect("pos 2049");
    assert_eq!(session.seq_len(), 2050);
    assert!(l2047.iter().all(|v| v.is_finite()));
    assert!(l2048.iter().all(|v| v.is_finite()));
    assert!(l2049.iter().all(|v| v.is_finite()));

    // Restore snapshot at 2047 into a second session and verify bit-identical replay across 2047/2048/2049!
    let mut restored = model.new_session().expect("restored session");
    restored
        .restore(model.device(), &snap_2047)
        .expect("restore 2047");
    let r2047 = model
        .forward_chunk(&mut restored, &[5], None, LogitMode::LastToken, None)
        .expect("replayed 2047");
    let r2048 = model
        .forward_chunk(&mut restored, &[11], None, LogitMode::LastToken, None)
        .expect("replayed 2048");
    let r2049 = model
        .forward_chunk(&mut restored, &[19], None, LogitMode::LastToken, None)
        .expect("replayed 2049");
    assert_eq!(l2047, r2047);
    assert_eq!(l2048, r2048);
    assert_eq!(l2049, r2049);

    // Speculative tree verify + SWA ring compaction rollback across the 2048 boundary.
    restored
        .restore(model.device(), &snap_2047)
        .expect("restore for tree");
    let tree_logits = model
        .forward_tree(
            &mut restored,
            &[5, 11, 19],
            &[0, 1, 2],
            &[0b001, 0b011, 0b111],
            None,
        )
        .expect("forward_tree");
    let cmp_2049 = compare_logits(&l2049, &tree_logits[2 * 32..3 * 32]);
    assert!(
        cmp_2049.max_abs_diff < 5e-2 && cmp_2049.greedy_match,
        "tree verify at pos 2049 drifted from sequential decode: {cmp_2049:?}"
    );
    // Keep only first 2 tree nodes (indices 0, 1) -> logical length becomes 2049, then decode token 19!
    restored
        .compact_swa_tree(model.device(), 2047, &[0, 1])
        .expect("compact");
    assert_eq!(restored.seq_len(), 2049);
    let after_compact = model
        .forward_chunk(&mut restored, &[19], None, LogitMode::LastToken, None)
        .expect("after compact");
    let cmp_compact = compare_logits(&l2049, &after_compact);
    assert!(
        cmp_compact.max_abs_diff < 5e-2 && cmp_compact.greedy_match,
        "post-compaction pos 2049 drifted: {cmp_compact:?}"
    );
}

#[cfg(feature = "device-tests")]
#[test]
fn post_norm_eps_1e8_stability_vs_fp16_negative_control() {
    let Ok(device) = Device::open(&[RMSNORM_POST_ADD_F32_KERNEL]) else {
        return;
    };
    let width = 128usize;
    let rows = 3usize;
    let mut sub_vals = vec![0.0f32; rows * width];
    // Row 0: exact zero row; Row 1: tiny 1e-5 values (below FP16 variance floor); Row 2: normal values.
    for d in 0..width {
        sub_vals[width + d] = 1e-5;
        sub_vals[2 * width + d] = 0.25;
    }
    let res_buf = device
        .buffer_from_bytes(&f32_slice_to_bytes(&vec![1.0f32; rows * width]))
        .expect("res");
    let sub_buf = device
        .buffer_from_bytes(&f32_slice_to_bytes(&sub_vals))
        .expect("sub");
    let w_buf = device
        .buffer_from_bytes(&f32_slice_to_bytes(&vec![1.0f32; width]))
        .expect("w");

    let enc = device.encode().expect("enc");
    encode_rmsnorm_post_add_f32(&enc, &res_buf, &sub_buf, &w_buf, width, rows, 1e-8)
        .expect("post_add 1e-8");
    enc.finish().expect("finish");

    let out = bytes_to_f32_vec(&res_buf.read_range(0, rows * width * 4).expect("read"));
    assert!(
        out.iter().all(|v| v.is_finite()),
        "FP32 post_norm_eps=1e-8 must stay finite on zero/tiny rows"
    );
    // Zero row adds 0 -> remains 1.0.
    assert!((out[0] - 1.0).abs() < 1e-6);

    // Negative control: FP16 variance accumulation flushes eps=1e-8 and (1e-5)^2 to 0 -> NaN/Inf!
    let fp16_zero = rms_norm_fp16_accum_negative_control(&sub_vals[0..width], 1e-8);
    let fp16_tiny = rms_norm_fp16_accum_negative_control(&sub_vals[width..2 * width], 1e-8);
    assert!(fp16_zero.iter().any(|v| !v.is_finite()));
    assert!(fp16_tiny.iter().any(|v| !v.is_finite()));
}

#[cfg(feature = "device-tests")]
#[test]
fn vision_tower_image_video_compression_multimodal_injection_and_fallback() {
    let dir = tempfile::tempdir().expect("tempdir");
    let spec = MiniCheckpointSpec {
        include_vision: true,
        force_unaligned_mod16_eq_8: true,
        ..Default::default()
    };
    build_mini_checkpoint(dir.path(), &spec);

    let opts = MuseGlimmerRuntimeOptions {
        max_context: 128,
        max_batch_tokens: 32,
        kv_format: KvFormat::Bf16,
        swa_dtype: SwaRingDtype::Bf16,
        page_size: 32,
        round_qk_bf16: true,
        load_vision: true,
        ..Default::default()
    };
    let model = MuseGlimmerModel::open(dir.path(), opts).expect("open multimodal model");
    let tower = model.vision_tower().expect("vision tower loaded");

    let cfg = MuseGlimmerConfig::from_dir(dir.path()).expect("cfg");
    let weights = MuseGlimmerWeights::open_dir(dir.path()).expect("weights");
    let cpu_vis = VisionCpuWeights::from_weights(&cfg, &weights).expect("cpu vis weights");

    // 1. Image forward parity (28x28 => 2x2 patches => 1 merged token after 2x2 pixel_shuffle).
    let img = det_vec(3 * 28 * 28, 777, 1.0);
    let (img_patches, img_grid) = patchify_image(&img, 28, 28, 14, 2).expect("patchify img");
    let gpu_img_emb = tower
        .forward(model.device(), &img_patches, &[img_grid], false)
        .expect("gpu vision img");
    let cpu_img_emb =
        vision_forward_cpu(&cpu_vis, &img_patches, &[img_grid], false).expect("cpu vision img");
    assert_eq!(gpu_img_emb.len(), spec.hidden_size);
    let img_max_diff = gpu_img_emb
        .iter()
        .zip(cpu_img_emb.iter())
        .map(|(g, c)| (f64::from(*g) - f64::from(*c)).abs())
        .fold(0.0f64, f64::max);
    assert!(
        img_max_diff < 2e-2,
        "GPU vs CPU image vision parity max_diff={img_max_diff}"
    );

    // 2. Odd-frame (3 frames -> padded to 4 -> grid_t=2) video with video_compression_ratio=4
    //    (56x56 => 4x4 patches -> 2x2 after ln_post spatial pool -> 1x1 = 1 token/group => 2 total tokens).
    let f0 = det_vec(3 * 56 * 56, 801, 1.0);
    let f1 = det_vec(3 * 56 * 56, 802, 1.0);
    let f2 = det_vec(3 * 56 * 56, 803, 1.0);
    let (vid_patches, vid_grid) =
        patchify_video(&[&f0, &f1, &f2], 56, 56, 14, 2, 2, 2).expect("patchify vid");
    let gpu_vid_emb = tower
        .forward(model.device(), &vid_patches, &[vid_grid], true)
        .expect("gpu vision vid");
    let cpu_vid_emb =
        vision_forward_cpu(&cpu_vis, &vid_patches, &[vid_grid], true).expect("cpu vision vid");
    assert_eq!(gpu_vid_emb.len(), 2 * spec.hidden_size);
    let vid_max_diff = gpu_vid_emb
        .iter()
        .zip(cpu_vid_emb.iter())
        .map(|(g, c)| (f64::from(*g) - f64::from(*c)).abs())
        .fold(0.0f64, f64::max);
    assert!(
        vid_max_diff < 2e-2,
        "GPU vs CPU video vision parity max_diff={vid_max_diff}"
    );

    // 3. Multimodal injection parity: raw vision_projection embeddings injected into model.rs
    //    receive the single weightless FP32 token RMSNorm ONCE right before Layer 0!
    let cpu = MuseGlimmerCpuModel::open(dir.path()).expect("cpu text");
    let mut cpu_cache = cpu.new_cache();
    let mut gpu_session = model.new_session().expect("session");
    let prompt = [1u32, 0, 0, 15, 22]; // positions 1 and 2 carry the 2 video embeddings
    let vis_gpu = VisionInjection {
        token_positions: &[1, 2],
        embeddings: &gpu_vid_emb,
    };
    let vis_cpu = VisionInjection {
        token_positions: &[1, 2],
        embeddings: &cpu_vid_emb,
    };
    let gpu_mm = model
        .forward_chunk(
            &mut gpu_session,
            &prompt,
            Some(vis_gpu),
            LogitMode::LastToken,
            None,
        )
        .expect("gpu multimodal");
    let cpu_mm = cpu.forward(&mut cpu_cache, &prompt, Some(vis_cpu));
    let ref_last = &cpu_mm.logits[(prompt.len() - 1) * spec.vocab_size..];
    let cmp = compare_logits(ref_last, &gpu_mm);
    assert!(
        cmp.max_abs_diff < 0.1 && cmp.kl_divergence < 1e-3 && cmp.greedy_match,
        "multimodal vision injection parity failed: {cmp:?}"
    );

    // 4. Clean text-only fallback with genie: warning: when vision weights are quantized.
    let bad_vis_dir = tempfile::tempdir().expect("tempdir bad vis");
    let bad_spec = MiniCheckpointSpec {
        include_vision: true,
        corrupt_vision_quantized: true,
        ..Default::default()
    };
    build_mini_checkpoint(bad_vis_dir.path(), &bad_spec);
    let fallback_model =
        MuseGlimmerModel::open(bad_vis_dir.path(), MuseGlimmerRuntimeOptions::default())
            .expect("text-only fallback must succeed");
    assert!(fallback_model.vision_tower().is_none());
    let warn = fallback_model
        .vision_fallback_warning()
        .expect("must emit fallback warning");
    assert!(warn.starts_with("genie: warning:"));
}

#[cfg(feature = "device-tests")]
#[test]
fn teacher_forced_eval_nll_and_int8_global_kv_parity() {
    let dir = tempfile::tempdir().expect("tempdir");
    let spec = MiniCheckpointSpec {
        force_unaligned_mod16_eq_8: false,
        ..Default::default()
    };
    build_mini_checkpoint(dir.path(), &spec);

    let tokens = [4u32, 9, 12, 18, 25, 31, 7, 15, 2];
    let model_bf16 = MuseGlimmerModel::open(
        dir.path(),
        MuseGlimmerRuntimeOptions {
            max_context: 128,
            max_batch_tokens: 16,
            kv_format: KvFormat::Bf16,
            swa_dtype: SwaRingDtype::Bf16,
            load_vision: false,
            ..Default::default()
        },
    )
    .expect("open bf16 kv");
    let ppl_c1 = model_bf16.eval_ppl(&tokens, 1).expect("eval chunk=1");
    let ppl_c4 = model_bf16.eval_ppl(&tokens, 4).expect("eval chunk=4");
    assert_eq!(ppl_c1.token_count, tokens.len() - 1);
    assert!((ppl_c1.total_nll - ppl_c4.total_nll).abs() < 1e-2);
    assert!((ppl_c1.mean_nll - ppl_c4.mean_nll).abs() < 2e-3);
    let rel_ppl_diff = (ppl_c1.perplexity - ppl_c4.perplexity).abs() / ppl_c1.perplexity;
    assert!(
        rel_ppl_diff < 2e-3,
        "chunk=1 vs chunk=4 perplexity drifted: c1={} c4={} rel={rel_ppl_diff}",
        ppl_c1.perplexity,
        ppl_c4.perplexity
    );

    // Cross-check GPU NLL against FP64 CPU reference NLL.
    let cpu = MuseGlimmerCpuModel::open(dir.path()).expect("cpu oracle");
    let mut cpu_cache = cpu.new_cache();
    let cpu_out = cpu.forward(&mut cpu_cache, &tokens[..tokens.len() - 1], None);
    let mut cpu_nll = 0.0f64;
    for pos in 0..tokens.len() - 1 {
        let target = tokens[pos + 1] as usize;
        let row = &cpu_out.logits[pos * spec.vocab_size..(pos + 1) * spec.vocab_size];
        let max_l = row.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
        let z: f64 = row.iter().map(|&v| (f64::from(v) - max_l).exp()).sum();
        cpu_nll += -(f64::from(row[target]) - (max_l + z.ln()));
    }
    assert!(
        (ppl_c1.total_nll - cpu_nll).abs() < 2e-2,
        "GPU vs FP64 CPU total_nll drifted: gpu={} cpu={cpu_nll}",
        ppl_c1.total_nll
    );

    // Int8 global NoPE KvPagePool parity check.
    let model_i8 = MuseGlimmerModel::open(
        dir.path(),
        MuseGlimmerRuntimeOptions {
            max_context: 128,
            max_batch_tokens: 16,
            kv_format: KvFormat::Int8,
            swa_dtype: SwaRingDtype::Bf16,
            load_vision: false,
            ..Default::default()
        },
    )
    .expect("open int8 kv");
    let ppl_i8 = model_i8.eval_ppl(&tokens, 4).expect("eval int8");
    assert!(
        (ppl_bf16_diff(ppl_c4.mean_nll, ppl_i8.mean_nll)) < 5e-2,
        "Int8 vs Bf16 global NoPE mean NLL drifted: bf16={} int8={}",
        ppl_c4.mean_nll,
        ppl_i8.mean_nll
    );
}

#[cfg(feature = "device-tests")]
fn ppl_bf16_diff(a: f64, b: f64) -> f64 {
    (a - b).abs()
}

/// Branched non-prefix speculative tree verification (`kept_indices = [0, 2, 5, 11]`)
/// crossing BOTH the SWA wrap boundary (`2047 -> 2052`) AND the global `KvPagePool`
/// page boundary (`page 63 slot 31 -> page 64 slot 4`, plus explicit `31 -> 36` check):
/// - Verifies exact subsequent target logits parity vs `M = 1` sequential baseline
///   after Invariant B compaction across all SWA rings and global paged layers.
/// - Verifies exact DFlash-2 capture slot compaction parity (Invariant C) vs `M = 1`.
/// - Includes a corrupted-`anc_masks` negative control that MUST diverge strongly.
#[cfg(feature = "device-tests")]
#[test]
fn branched_tree_compaction_swa_wrap_global_page_capture_parity_and_mask_negative_control() {
    let dir = tempfile::tempdir().expect("tempdir");
    let spec = MiniCheckpointSpec {
        num_layers: 4, // 3 sliding + 1 global full
        hidden_size: 64,
        intermediate_size: 128,
        num_attention_heads: 4,
        num_key_value_heads: 2,
        head_dim: 128,
        vocab_size: 64,
        sliding_window: 2048,
        force_unaligned_mod16_eq_8: false,
        ..Default::default()
    };
    build_mini_checkpoint(dir.path(), &spec);

    let model = MuseGlimmerModel::open(
        dir.path(),
        MuseGlimmerRuntimeOptions {
            max_context: 2112,
            max_batch_tokens: 512,
            kv_format: KvFormat::Bf16,
            swa_dtype: SwaRingDtype::Bf16,
            activation_format: ActivationFormat::Bf16,
            page_size: 32,
            round_qk_bf16: false,
            load_vision: false,
            ..Default::default()
        },
    )
    .expect("open model");

    // 12-node branched tree with non-prefix accepted path `[0, 2, 5, 11]`:
    //   0 (root) -> {1, 2}
    //   1 -> {3, 6}
    //   2 -> {4, 5}
    //   5 -> {7, 8, 11}
    //   4 -> {9, 10}
    let tree_tokens: [u32; 12] = [7, 41, 13, 55, 29, 23, 60, 18, 49, 3, 58, 37];
    let depths: [u32; 12] = [0, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 3];
    let anc_masks: [u32; 12] = [
        1 << 0,
        (1 << 0) | (1 << 1),
        (1 << 0) | (1 << 2),
        (1 << 0) | (1 << 1) | (1 << 3),
        (1 << 0) | (1 << 2) | (1 << 4),
        (1 << 0) | (1 << 2) | (1 << 5),
        (1 << 0) | (1 << 1) | (1 << 6),
        (1 << 0) | (1 << 2) | (1 << 5) | (1 << 7),
        (1 << 0) | (1 << 2) | (1 << 5) | (1 << 8),
        (1 << 0) | (1 << 2) | (1 << 4) | (1 << 9),
        (1 << 0) | (1 << 2) | (1 << 4) | (1 << 10),
        (1 << 0) | (1 << 2) | (1 << 5) | (1 << 11),
    ];
    let kept_indices: [u32; 4] = [0, 2, 5, 11];
    assert!(!is_identity_prefix(&kept_indices));
    assert!(is_identity_prefix(&[0, 1, 2, 3]));
    let accepted_tokens = [
        tree_tokens[0],
        tree_tokens[2],
        tree_tokens[5],
        tree_tokens[11],
    ];
    let followup_tokens = [15u32, 44, 9];
    let target_layers = [1usize, 3usize];

    // Check BOTH `start_pos = 31` (short global page boundary 31 -> 36) AND
    // `start_pos = 2047` (combined SWA wrap 2047 -> 2052 + global page 63->64!).
    for &prefix_len in &[31usize, 2047usize] {
        let mut base_session = model.new_session().expect("session");
        let prefix: Vec<u32> = (0..prefix_len)
            .map(|i| ((i * 19 + 5) % spec.vocab_size) as u32)
            .collect();
        for chunk in prefix.chunks(512) {
            model
                .forward_chunk(&mut base_session, chunk, None, LogitMode::None, None)
                .expect("prefill prefix");
        }
        assert_eq!(base_session.seq_len(), prefix_len);
        let snap = base_session.snapshot().expect("snapshot at boundary");

        // A. Sequential M=1 baseline on the 4 accepted tokens + 3 follow-ups.
        let mut ref_session = model.new_session().expect("ref session");
        ref_session
            .restore(model.device(), &snap)
            .expect("restore ref");
        let ref_cap = model
            .new_capture_plan(&target_layers, 1)
            .expect("ref capture");
        let mut ref_cap_rows: Vec<Vec<Vec<f32>>> = vec![Vec::new(); target_layers.len()];
        let mut ref_tree_logits: Vec<Vec<f32>> = Vec::new();
        for &tok in &accepted_tokens {
            let logits = model
                .forward_chunk(
                    &mut ref_session,
                    &[tok],
                    None,
                    LogitMode::LastToken,
                    Some(&ref_cap),
                )
                .expect("ref step");
            ref_tree_logits.push(logits);
            for (slot_idx, slot_rows) in ref_cap_rows.iter_mut().enumerate() {
                slot_rows.push(ref_cap.read_slot_f32(slot_idx, 1).expect("read cap"));
            }
        }
        let mut ref_followup_logits: Vec<Vec<f32>> = Vec::new();
        for &tok in &followup_tokens {
            ref_followup_logits.push(
                model
                    .forward_chunk(&mut ref_session, &[tok], None, LogitMode::LastToken, None)
                    .expect("ref followup"),
            );
        }

        // B. Branched tree forward + Invariant B session compaction + Invariant C capture compaction.
        let mut tree_session = model.new_session().expect("tree session");
        tree_session
            .restore(model.device(), &snap)
            .expect("restore tree");
        let tree_cap = model
            .new_capture_plan(&target_layers, tree_tokens.len())
            .expect("tree capture");
        let tree_logits = model
            .forward_tree(
                &mut tree_session,
                &tree_tokens,
                &depths,
                &anc_masks,
                Some(&tree_cap),
            )
            .expect("forward_tree");

        // Verify tree logits at every accepted node `[0, 2, 5, 11]` match M=1 baseline.
        for (step, &node_idx) in kept_indices.iter().enumerate() {
            let row = &tree_logits
                [node_idx as usize * spec.vocab_size..(node_idx as usize + 1) * spec.vocab_size];
            let cmp = compare_logits(&ref_tree_logits[step], row);
            assert!(
                cmp.greedy_match && cmp.max_abs_diff < 2e-2 && cmp.kl_divergence < 1e-4,
                "prefix_len={prefix_len} accepted tree node {node_idx} drifted vs M=1: {cmp:?}"
            );
        }

        // Invariant B: compact all SWA rings + global KvPagePool layers.
        tree_session
            .compact_tree(model.device(), prefix_len, &kept_indices)
            .expect("compact_tree");
        assert_eq!(tree_session.seq_len(), prefix_len + kept_indices.len());

        // Invariant C: compact capture slots and verify exact parity vs M=1 captured hidden states.
        let enc = model.device().encode().expect("enc capture compact");
        tree_cap
            .encode_compact_tree_rows(&enc, 0, &kept_indices)
            .expect("encode_compact_tree_rows");
        enc.finish().expect("finish capture compact");
        for (slot_idx, slot_rows) in ref_cap_rows.iter().enumerate() {
            let compacted = tree_cap
                .read_slot_f32(slot_idx, kept_indices.len())
                .expect("read compacted capture");
            let mut max_diff = 0.0f32;
            let mut dot = 0.0f64;
            let mut na = 0.0f64;
            let mut nb = 0.0f64;
            for (r, ref_row) in slot_rows.iter().enumerate() {
                for (c, &rv) in ref_row.iter().enumerate() {
                    let cv = compacted[r * spec.hidden_size + c];
                    max_diff = max_diff.max((rv - cv).abs());
                    dot += f64::from(rv) * f64::from(cv);
                    na += f64::from(rv) * f64::from(rv);
                    nb += f64::from(cv) * f64::from(cv);
                }
            }
            let cosine = dot / (na.sqrt() * nb.sqrt()).max(1e-12);
            // Capture slots are stored in BF16 (1 ULP = 0.0625 around residual magnitude ~10).
            assert!(
                max_diff <= 0.125 && cosine > 0.9999,
                "prefix_len={prefix_len} capture slot {slot_idx} drifted after compaction: max_diff={max_diff} cosine={cosine}"
            );
        }

        // Verify subsequent M=1 decode logits after compaction match M=1 baseline 100%!
        for (step, &tok) in followup_tokens.iter().enumerate() {
            let got = model
                .forward_chunk(&mut tree_session, &[tok], None, LogitMode::LastToken, None)
                .expect("post-compact followup");
            let cmp = compare_logits(&ref_followup_logits[step], &got);
            assert!(
                cmp.greedy_match && cmp.max_abs_diff < 2e-2 && cmp.kl_divergence < 1e-4,
                "prefix_len={prefix_len} post-compact followup step {step} drifted: {cmp:?}"
            );
        }

        // C. Corrupted-`anc_masks` negative control (MUST diverge on node 11!).
        let mut neg_session = model.new_session().expect("neg session");
        neg_session
            .restore(model.device(), &snap)
            .expect("restore neg");
        let mut bad_masks = anc_masks;
        // Corrupt node 11: attend to wrong sibling branch (1, 3, 4, 6, 9, 10) instead of (2, 5).
        bad_masks[11] =
            (1 << 0) | (1 << 1) | (1 << 3) | (1 << 4) | (1 << 6) | (1 << 9) | (1 << 10) | (1 << 11);
        let bad_logits = model
            .forward_tree(&mut neg_session, &tree_tokens, &depths, &bad_masks, None)
            .expect("forward_tree bad masks");
        let good_row11 = &tree_logits[11 * spec.vocab_size..12 * spec.vocab_size];
        let bad_row11 = &bad_logits[11 * spec.vocab_size..12 * spec.vocab_size];
        let neg_cmp = compare_logits(good_row11, bad_row11);
        assert!(
            neg_cmp.max_abs_diff > 1e-2,
            "corrupted anc_masks negative control failed to diverge at prefix_len={prefix_len}: {neg_cmp:?}"
        );
    }
}

/// Bidirectional profile parity (`--profile genie` Bf16/Bf16 AND `--profile splash`
/// Int8/Auto on Q4G64 weights) vs FP64 CPU reference, plus multi-lane `c = 1` vs
/// `c = 2` vs `c = 4` parity for BOTH `forward_decode_batch` and `forward_verify_lanes_with`.
#[cfg(feature = "device-tests")]
#[test]
fn bidirectional_profile_genie_and_splash_parity_and_multilane_batch_parity() {
    let dir = tempfile::tempdir().expect("tempdir");
    let spec = MiniCheckpointSpec {
        num_layers: 4,
        hidden_size: 128,
        intermediate_size: 256,
        num_attention_heads: 4,
        num_key_value_heads: 2,
        head_dim: 128,
        vocab_size: 64,
        sliding_window: 32,
        q4_ffn: true,
        force_unaligned_mod16_eq_8: false,
        ..Default::default()
    };
    build_mini_checkpoint(dir.path(), &spec);

    let cpu = MuseGlimmerCpuModel::open(dir.path()).expect("cpu oracle");
    let prompt = [2u32, 9, 14, 31, 47, 63, 11, 25];
    let mut cpu_cache = cpu.new_cache();
    let cpu_out = cpu.forward(&mut cpu_cache, &prompt, None);
    let ref_last = &cpu_out.logits[(prompt.len() - 1) * spec.vocab_size..];

    // 1. Bidirectional profile parity vs FP64 CPU reference:
    //    - `--profile genie`: KvFormat::Bf16 + ActivationFormat::Bf16 (W4A16 MXU)
    //    - `--profile splash`: KvFormat::Int8 + ActivationFormat::Auto (W4A8 MXU + Int8 KV)
    //    - `--kv-format hqk4v3`: KvFormat::HqK4V3 + ActivationFormat::Bf16 (4.41x compressed KV)
    for (name, kv_fmt, act_fmt, max_kl) in [
        ("genie", KvFormat::Bf16, ActivationFormat::Bf16, 1e-3),
        ("splash", KvFormat::Int8, ActivationFormat::Auto, 5e-3),
        ("hqk4v3", KvFormat::HqK4V3, ActivationFormat::Bf16, 1e-2),
    ] {
        let model = MuseGlimmerModel::open(
            dir.path(),
            MuseGlimmerRuntimeOptions {
                max_context: 1024,
                max_batch_tokens: 64,
                kv_format: kv_fmt,
                swa_dtype: SwaRingDtype::Bf16,
                activation_format: act_fmt,
                page_size: 32,
                round_qk_bf16: false,
                load_vision: false,
                ..Default::default()
            },
        )
        .expect("open profile model");
        let mut sess = model.new_session().expect("session");
        let gpu_last = model
            .forward_chunk(&mut sess, &prompt, None, LogitMode::LastToken, None)
            .expect("profile prefill");
        let cmp = compare_logits(ref_last, &gpu_last);
        assert!(
            cmp.greedy_match && cmp.kl_divergence < max_kl,
            "profile {name} (kv={kv_fmt:?}, act={act_fmt:?}) parity failed vs FP64 CPU: {cmp:?}"
        );

        // 2. Multi-lane `forward_decode_batch` & `forward_verify_lanes_with` parity:
        //    c = 1 single-lane vs c = 2 vs c = 4 staggered positions & branched trees!
        let lane_prompts: [&[u32]; 4] = [
            &[1, 2, 3, 4, 5],
            &[10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20],
            &[
                5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26,
                27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37,
            ], // crosses sliding_window=32 + page_size=32!
            &[40, 41, 42, 43, 44, 45, 46, 47],
        ];
        let decode_toks = [21u32, 33, 45, 12];

        // Compute c = 1 baseline logits for decode and for branched tree verify.
        let tree_toks: [&[u32]; 4] = [
            &[21, 5, 9, 14],
            &[33, 7, 19, 28, 42, 3],
            &[45, 11, 22, 38],
            &[12, 60, 17, 29, 50],
        ];
        let tree_depths: [&[u32]; 4] = [
            &[0, 1, 1, 2],
            &[0, 1, 1, 2, 2, 3],
            &[0, 1, 2, 2],
            &[0, 1, 1, 2, 2],
        ];
        let tree_masks: [&[u32]; 4] = [
            &[1, 3, 5, 13],
            &[1, 3, 5, 11, 21, 53],
            &[1, 3, 7, 11],
            &[1, 3, 5, 11, 21],
        ];

        let mut c1_decode_logits = Vec::new();
        let mut c1_tree_logits = Vec::new();
        let mut base_snaps = Vec::new();
        for l in 0..4 {
            let mut s = model.new_session().expect("c1 sess");
            model
                .forward_chunk(&mut s, lane_prompts[l], None, LogitMode::None, None)
                .expect("c1 prefill");
            let snap = s.snapshot().expect("c1 snap");
            base_snaps.push(snap.clone());
            let dl = model
                .forward_chunk(&mut s, &[decode_toks[l]], None, LogitMode::LastToken, None)
                .expect("c1 decode");
            c1_decode_logits.push(dl);

            let mut st = model.new_session().expect("c1 tree sess");
            st.restore(model.device(), &snap).expect("restore");
            let tl = model
                .forward_tree(&mut st, tree_toks[l], tree_depths[l], tree_masks[l], None)
                .expect("c1 tree");
            c1_tree_logits.push(tl);
        }

        for batch_c in [2usize, 4usize] {
            // 2a. `forward_decode_batch` parity vs c = 1.
            let mut b_sessions: Vec<_> = (0..batch_c)
                .map(|l| {
                    let mut s = model.new_session().expect("b sess");
                    s.restore(model.device(), &base_snaps[l]).expect("restore");
                    s
                })
                .collect();
            let mut pairs: Vec<(&mut _, u32)> = b_sessions
                .iter_mut()
                .enumerate()
                .map(|(l, s)| (s, decode_toks[l]))
                .collect();
            let batch_logits = model
                .forward_decode_batch(&mut pairs, None)
                .expect("forward_decode_batch");
            for l in 0..batch_c {
                let row = &batch_logits[l * spec.vocab_size..(l + 1) * spec.vocab_size];
                let cmp = compare_logits(&c1_decode_logits[l], row);
                let mut sorted = c1_decode_logits[l].clone();
                sorted.sort_by(|a, b| b.total_cmp(a));
                let top2_margin = sorted[0] - sorted[1];
                let allow_margin = name == "hqk4v3";
                assert!(
                    cmp.kl_divergence < 1e-3
                        && cmp.max_abs_diff < 5e-2
                        && (cmp.greedy_match || (allow_margin && top2_margin < 5e-2)),
                    "profile {name} decode_batch c={batch_c} lane {l} drifted vs c=1 (margin={top2_margin:.5}): {cmp:?}"
                );
            }

            // 2b. `forward_verify_lanes_with` parity vs c = 1.
            let mut v_sessions: Vec<_> = (0..batch_c)
                .map(|l| {
                    let mut s = model.new_session().expect("v sess");
                    s.restore(model.device(), &base_snaps[l]).expect("restore");
                    s
                })
                .collect();
            let total_rows: usize = (0..batch_c).map(|l| tree_toks[l].len()).sum();
            let mut v_lanes: Vec<MuseGlimmerVerifyLane<'_>> = v_sessions
                .iter_mut()
                .enumerate()
                .map(|(l, s)| MuseGlimmerVerifyLane {
                    session: s,
                    token_ids: tree_toks[l],
                    depths: tree_depths[l],
                    anc_masks: tree_masks[l],
                })
                .collect();
            let mut logits_handle = None;
            model
                .forward_verify_lanes_with(
                    &mut v_lanes,
                    None,
                    |_| Ok(()),
                    |_enc, logits_buf| {
                        logits_handle = Some(logits_buf.clone());
                        Ok(())
                    },
                )
                .expect("forward_verify_lanes_with");
            let raw = logits_handle
                .expect("captured logits buffer")
                .read_range(0, total_rows * spec.vocab_size * std::mem::size_of::<f32>())
                .expect("read verify logits");
            let all_v = bytes_to_f32_vec(&raw);
            let mut row_off = 0usize;
            for l in 0..batch_c {
                for r in 0..tree_toks[l].len() {
                    let ref_row =
                        &c1_tree_logits[l][r * spec.vocab_size..(r + 1) * spec.vocab_size];
                    let got_row = &all_v
                        [(row_off + r) * spec.vocab_size..(row_off + r + 1) * spec.vocab_size];
                    let cmp = compare_logits(ref_row, got_row);
                    assert!(
                        cmp.greedy_match && cmp.kl_divergence < 1e-3 && cmp.max_abs_diff < 0.1,
                        "profile {name} verify_lanes c={batch_c} lane {l} row {r} drifted vs c=1: {cmp:?}"
                    );
                }
                row_off += tree_toks[l].len();
            }
        }
    }

    // 3. Multi-page `eval_ppl` stability: `HqK4V3` vs `Bf16` across 96 tokens (> 3x page_size).
    let ppl_tokens: Vec<u32> = (0..96u32).map(|i| (i * 13 + 7) % 64).collect();
    let open_ppl = |kv_format: KvFormat| {
        MuseGlimmerModel::open(
            dir.path(),
            MuseGlimmerRuntimeOptions {
                max_context: 1024,
                max_batch_tokens: 32,
                kv_format,
                swa_dtype: SwaRingDtype::Bf16,
                activation_format: ActivationFormat::Bf16,
                page_size: 32,
                round_qk_bf16: false,
                load_vision: false,
                ..Default::default()
            },
        )
        .expect("open eval_ppl model")
    };
    let ppl_bf16 = open_ppl(KvFormat::Bf16)
        .eval_ppl(&ppl_tokens, 32)
        .expect("eval_ppl bf16");
    let ppl_hq = open_ppl(KvFormat::HqK4V3)
        .eval_ppl(&ppl_tokens, 32)
        .expect("eval_ppl hqk4v3");
    assert!(ppl_bf16.perplexity.is_finite() && ppl_hq.perplexity.is_finite());
    let rel_delta = (ppl_hq.perplexity - ppl_bf16.perplexity).abs() / ppl_bf16.perplexity;
    assert!(
        rel_delta < 0.02,
        "HqK4V3 eval_ppl drifted vs Bf16: bf16={:.6}, hqk4v3={:.6} (rel={:.4})",
        ppl_bf16.perplexity,
        ppl_hq.perplexity,
        rel_delta
    );
}
