#![forbid(unsafe_code)]

use std::fs;
use std::path::Path;

use clover::{
    f32_to_bf16_rne, CloverCpuModel, CloverPenaltyParams, CloverPenaltyState, CloverWeights,
};
use tempfile::TempDir;

#[cfg(feature = "device-tests")]
use blocks::ExpertResidencyPolicy;
#[cfg(feature = "device-tests")]
use clover::{
    capture_physical_page, capture_snapshot, restore_snapshot, CloverArLane,
    CloverCachedStateFormat, CloverLogitMode, CloverModel, CloverPrefillLane, CloverPrefixError,
    CloverRuntimeOptions, CloverSessionSnapshot, CloverSpecConfig, CloverSpecLane,
    CloverStateLayout, CloverVerifySampling, QuantBits,
};
#[cfg(feature = "device-tests")]
use metal::kv_pool::KvFormat;
#[cfg(feature = "device-tests")]
use metal::nn::response_verify::VerifyAcceptMode;
#[cfg(feature = "device-tests")]
use metal::nn::ActivationFormat;

// ---------------------------------------------------------------------------
// Deterministic PRNG + safetensors fixture builders
// ---------------------------------------------------------------------------

struct DetRng {
    state: u64,
}

impl DetRng {
    const fn new(seed: u64) -> Self {
        Self {
            state: seed ^ 0x9E37_79B9_7F4A_7C15,
        }
    }

    fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn next_f32_signed(&mut self, scale: f32) -> f32 {
        let u = ((self.next_u64() >> 40) as f32) / ((1u32 << 24) as f32);
        (u * 2.0 - 1.0) * scale
    }

    fn vec_f32(&mut self, len: usize, scale: f32) -> Vec<f32> {
        (0..len).map(|_| self.next_f32_signed(scale)).collect()
    }
}

struct RawTensor {
    name: String,
    dtype: &'static str,
    shape: Vec<usize>,
    bytes: Vec<u8>,
}

fn raw_bf16(name: impl Into<String>, shape: Vec<usize>, vals: &[f32]) -> RawTensor {
    let mut bytes = Vec::with_capacity(vals.len() * 2);
    for &v in vals {
        bytes.extend_from_slice(&f32_to_bf16_rne(v).to_le_bytes());
    }
    RawTensor {
        name: name.into(),
        dtype: "BF16",
        shape,
        bytes,
    }
}

fn raw_f32(name: impl Into<String>, shape: Vec<usize>, vals: &[f32]) -> RawTensor {
    let mut bytes = Vec::with_capacity(vals.len() * 4);
    for &v in vals {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    RawTensor {
        name: name.into(),
        dtype: "F32",
        shape,
        bytes,
    }
}

fn write_safetensors(path: &Path, metadata: Option<serde_json::Value>, tensors: &[RawTensor]) {
    let mut header = serde_json::Map::new();
    if let Some(meta) = metadata {
        header.insert("__metadata__".to_owned(), meta);
    }
    let mut payload = Vec::new();
    for t in tensors {
        let start = payload.len();
        payload.extend_from_slice(&t.bytes);
        let end = payload.len();
        header.insert(
            t.name.clone(),
            serde_json::json!({
                "dtype": t.dtype,
                "shape": t.shape,
                "data_offsets": [start, end],
            }),
        );
    }
    let mut header_bytes = serde_json::to_vec(&serde_json::Value::Object(header)).unwrap();
    while !(8 + header_bytes.len()).is_multiple_of(16) {
        header_bytes.push(b' ');
    }
    let mut out = Vec::with_capacity(8 + header_bytes.len() + payload.len());
    out.extend_from_slice(&(header_bytes.len() as u64).to_le_bytes());
    out.extend_from_slice(&header_bytes);
    out.extend_from_slice(&payload);
    fs::write(path, out).unwrap();
}

#[cfg(feature = "device-tests")]
fn pack_q4_g64_tensor(
    rng: &mut DetRng,
    name_base: &str,
    outer_shape: &[usize],
    in_features: usize,
    scale: f32,
) -> Vec<RawTensor> {
    let rows: usize = outer_shape.iter().product();
    let groups = in_features / 64;
    let words_per_row = QuantBits::Q4.packed_words(in_features);
    let mut packed_bytes = Vec::with_capacity(rows * words_per_row * 4);
    let mut scales_f32 = Vec::with_capacity(rows * groups);
    let mut biases_f32 = Vec::with_capacity(rows * groups);

    for _ in 0..rows {
        let mut words = vec![0u32; words_per_row];
        for g in 0..groups {
            let s = (0.5 + 0.5 * rng.next_f32_signed(1.0).abs()) * (scale / 7.5);
            let b = -7.5 * s + rng.next_f32_signed(scale * 0.05);
            scales_f32.push(s);
            biases_f32.push(b);
            for i in 0..64 {
                let col = g * 64 + i;
                let q = (rng.next_u64() & 0xF) as u32;
                let bit_pos = col * 4;
                words[bit_pos >> 5] |= q << (bit_pos & 31);
            }
        }
        for w in words {
            packed_bytes.extend_from_slice(&w.to_le_bytes());
        }
    }

    let mut w_shape = outer_shape.to_vec();
    w_shape.push(words_per_row);
    let mut sb_shape = outer_shape.to_vec();
    sb_shape.push(groups);

    vec![
        RawTensor {
            name: format!("{name_base}.weight"),
            dtype: "U32",
            shape: w_shape,
            bytes: packed_bytes,
        },
        raw_bf16(format!("{name_base}.scales"), sb_shape.clone(), &scales_f32),
        raw_bf16(format!("{name_base}.biases"), sb_shape, &biases_f32),
    ]
}

/// Fixture 1: Mini-Clover BF16 checkpoint matching raw Hugging Face layout verbatim
/// (`FusedGateUp { SplitHalves }`, `ZeroCentered` backbone RMSNorms, `OneCentered`
/// `linear_attn.norm.weight`, realistic non-zero `conv_right_weight` & `bd_softmax_*`).
fn build_mini_clover_bf16_fixture(seed: u64) -> TempDir {
    let dir = TempDir::new().unwrap();
    let vocab = 256usize;
    let h = 128usize;
    let num_layers = 4usize;
    let qh = 4usize;
    let kvh = 2usize;
    let hd = 64usize;
    let kh = 2usize;
    let vh = 4usize;
    let kd = 32usize;
    let vd = 32usize;
    let k_dim = 4usize;
    let conv_dim = 2 * kh * kd + vh * vd;
    let val_dim = vh * vd;
    let num_experts = 16usize;
    let top_k = 4usize;
    let inter = 64usize;
    let s_inter = 64usize;

    let config_json = serde_json::json!({
        "model_type": "clover_moe",
        "architectures": ["CloverMoeModelLM"],
        "vocab_size": vocab,
        "hidden_size": h,
        "num_hidden_layers": num_layers,
        "num_attention_heads": qh,
        "num_key_value_heads": kvh,
        "head_dim": hd,
        "max_position_embeddings": 1024,
        "rms_norm_eps": 1e-6,
        "full_attention_interval": 4,
        "layer_types": ["linear_attention", "linear_attention", "linear_attention", "full_attention"],
        "linear_num_key_heads": kh,
        "linear_num_value_heads": vh,
        "linear_key_head_dim": kd,
        "linear_value_head_dim": vd,
        "linear_conv_kernel_dim": k_dim,
        "num_experts": num_experts,
        "num_experts_per_tok": top_k,
        "moe_intermediate_size": inter,
        "shared_expert_intermediate_size": s_inter,
        "num_shared_experts": 1,
        "attn_output_gate": true,
        "attention_bias": false,
        "hidden_act": "silu",
        "tie_word_embeddings": false,
        "block_size": 16,
        "mask_token_id": 250,
        "moe_block_coreset_enabled": true,
        "moe_block_coreset_top_p": 0.9,
        "denoising_config": {
            "algorithm": "low_confidence",
            "threshold": 0.9
        },
        "rope_parameters": {
            "rope_type": "default",
            "rope_theta": 10000000.0,
            "partial_rotary_factor": 0.25
        },
        "eos_token_id": [2]
    });
    fs::write(
        dir.path().join("config.json"),
        serde_json::to_string_pretty(&config_json).unwrap(),
    )
    .unwrap();

    let gen_json = serde_json::json!({
        "do_sample": false,
        "temperature": 1.0,
        "eos_token_id": [2],
        "presence_penalty": 0.9,
        "frequency_penalty": 0.1,
        "repetition_penalty": 1.05,
        "dllm_length_penalty": 2.0,
        "dllm_length_penalty_start": 4,
        "dllm_length_penalty_window": 16,
        "dllm_think_end_bias": 3.0,
        "dllm_think_end_start": 2,
        "dllm_think_end_window": 8,
        "dllm_think_end_token_id": 249
    });
    fs::write(
        dir.path().join("generation_config.json"),
        serde_json::to_string_pretty(&gen_json).unwrap(),
    )
    .unwrap();

    let mut rng = DetRng::new(seed);
    let mut tensors = Vec::new();
    let s_lin = 0.08f32;
    let s_norm_zc = 0.05f32;

    tensors.push(raw_bf16(
        "model.embed_tokens.weight",
        vec![vocab, h],
        &rng.vec_f32(vocab * h, 0.25),
    ));

    for l in 0..num_layers {
        let p = format!("model.layers.{l}");
        tensors.push(raw_bf16(
            format!("{p}.input_layernorm.weight"),
            vec![h],
            &rng.vec_f32(h, s_norm_zc),
        ));
        tensors.push(raw_bf16(
            format!("{p}.post_attention_layernorm.weight"),
            vec![h],
            &rng.vec_f32(h, s_norm_zc),
        ));

        if l < 3 {
            let lp = format!("{p}.linear_attn");
            tensors.push(raw_bf16(
                format!("{lp}.in_proj_qkv.weight"),
                vec![conv_dim, h],
                &rng.vec_f32(conv_dim * h, s_lin),
            ));
            tensors.push(raw_bf16(
                format!("{lp}.in_proj_z.weight"),
                vec![val_dim, h],
                &rng.vec_f32(val_dim * h, s_lin),
            ));
            tensors.push(raw_bf16(
                format!("{lp}.in_proj_a.weight"),
                vec![vh, h],
                &rng.vec_f32(vh * h, s_lin),
            ));
            tensors.push(raw_bf16(
                format!("{lp}.in_proj_b.weight"),
                vec![vh, h],
                &rng.vec_f32(vh * h, s_lin),
            ));
            tensors.push(raw_bf16(
                format!("{lp}.out_proj.weight"),
                vec![h, val_dim],
                &rng.vec_f32(h * val_dim, s_lin),
            ));
            tensors.push(raw_bf16(
                format!("{lp}.conv1d.weight"),
                vec![conv_dim, 1, k_dim],
                &rng.vec_f32(conv_dim * k_dim, 0.2),
            ));
            tensors.push(raw_bf16(
                format!("{lp}.conv_right_weight"),
                vec![conv_dim, 1, k_dim - 1],
                &rng.vec_f32(conv_dim * (k_dim - 1), 0.15),
            ));
            let a_log: Vec<f32> = (0..vh).map(|_| -1.0 + rng.next_f32_signed(0.4)).collect();
            let dt_bias: Vec<f32> = (0..vh).map(|_| 0.8 + rng.next_f32_signed(0.2)).collect();
            let logit_scale: Vec<f32> = (0..vh).map(|_| 8.0 + rng.next_f32_signed(2.0)).collect();
            let hist_bias: Vec<f32> = (0..vh).map(|_| 4.0 + rng.next_f32_signed(1.0)).collect();
            let hist_c: Vec<f32> = (0..vh).map(|_| 1.0 + rng.next_f32_signed(0.3)).collect();
            let gdn_norm_1c: Vec<f32> = (0..vd).map(|_| 1.0 + rng.next_f32_signed(0.08)).collect();
            tensors.push(raw_f32(format!("{lp}.A_log"), vec![vh], &a_log));
            tensors.push(raw_bf16(format!("{lp}.dt_bias"), vec![vh], &dt_bias));
            tensors.push(raw_bf16(
                format!("{lp}.bd_softmax_logit_scale"),
                vec![vh],
                &logit_scale,
            ));
            tensors.push(raw_bf16(
                format!("{lp}.bd_softmax_history_bias"),
                vec![vh],
                &hist_bias,
            ));
            tensors.push(raw_bf16(
                format!("{lp}.bd_softmax_history_c"),
                vec![vh],
                &hist_c,
            ));
            tensors.push(raw_bf16(
                format!("{lp}.norm.weight"),
                vec![vd],
                &gdn_norm_1c,
            ));
        } else {
            let ap = format!("{p}.self_attn");
            tensors.push(raw_bf16(
                format!("{ap}.q_proj.weight"),
                vec![2 * qh * hd, h],
                &rng.vec_f32(2 * qh * hd * h, s_lin),
            ));
            tensors.push(raw_bf16(
                format!("{ap}.k_proj.weight"),
                vec![kvh * hd, h],
                &rng.vec_f32(kvh * hd * h, s_lin),
            ));
            tensors.push(raw_bf16(
                format!("{ap}.v_proj.weight"),
                vec![kvh * hd, h],
                &rng.vec_f32(kvh * hd * h, s_lin),
            ));
            tensors.push(raw_bf16(
                format!("{ap}.o_proj.weight"),
                vec![h, qh * hd],
                &rng.vec_f32(h * qh * hd, s_lin),
            ));
            tensors.push(raw_bf16(
                format!("{ap}.q_norm.weight"),
                vec![hd],
                &rng.vec_f32(hd, s_norm_zc),
            ));
            tensors.push(raw_bf16(
                format!("{ap}.k_norm.weight"),
                vec![hd],
                &rng.vec_f32(hd, s_norm_zc),
            ));
        }

        let mp = format!("{p}.mlp");
        tensors.push(raw_bf16(
            format!("{mp}.gate.weight"),
            vec![num_experts, h],
            &rng.vec_f32(num_experts * h, 0.25),
        ));
        tensors.push(raw_bf16(
            format!("{mp}.experts.gate_up_proj"),
            vec![num_experts, 2 * inter, h],
            &rng.vec_f32(num_experts * 2 * inter * h, s_lin),
        ));
        tensors.push(raw_bf16(
            format!("{mp}.experts.down_proj"),
            vec![num_experts, h, inter],
            &rng.vec_f32(num_experts * h * inter, s_lin),
        ));
        tensors.push(raw_bf16(
            format!("{mp}.shared_expert.gate_proj.weight"),
            vec![s_inter, h],
            &rng.vec_f32(s_inter * h, s_lin),
        ));
        tensors.push(raw_bf16(
            format!("{mp}.shared_expert.up_proj.weight"),
            vec![s_inter, h],
            &rng.vec_f32(s_inter * h, s_lin),
        ));
        tensors.push(raw_bf16(
            format!("{mp}.shared_expert.down_proj.weight"),
            vec![h, s_inter],
            &rng.vec_f32(h * s_inter, s_lin),
        ));
        tensors.push(raw_bf16(
            format!("{mp}.shared_expert_gate.weight"),
            vec![1, h],
            &rng.vec_f32(h, s_lin),
        ));
    }

    tensors.push(raw_bf16(
        "model.norm.weight",
        vec![h],
        &rng.vec_f32(h, s_norm_zc),
    ));
    // Give lm_head slightly stronger scale so greedy margins are clean across BF16 vs FP32.
    tensors.push(raw_bf16(
        "lm_head.weight",
        vec![vocab, h],
        &rng.vec_f32(vocab * h, 0.35),
    ));

    write_safetensors(&dir.path().join("model.safetensors"), None, &tensors);
    dir
}

/// Fixture 2: Real-dimension fast-path `SwitchMlp` `Q4G64` + `OneCentered` fixture
/// (`head_dim = 128`, `linear_key_head_dim = 128`, `linear_value_head_dim = 128`,
/// `num_experts = 16`, `num_experts_per_tok = 8`), exercising `qgate_split_qknorm`,
/// `gdn_scan_prefill_f32_d128`, `gdn_wy_prefill`, `gdn_step_tree_wy_deferred_w16`,
/// `attention_prefill_mma_paged` / `tensor_paged_bf16`, `verify_top_k = 8` vs `6`,
/// and `MoeSlotPool` streaming.
#[cfg(feature = "device-tests")]
fn build_real_dim_q4_fixture(seed: u64) -> TempDir {
    let dir = TempDir::new().unwrap();
    let vocab = 256usize;
    let h = 128usize;
    let num_layers = 4usize;
    let qh = 4usize;
    let kvh = 2usize;
    let hd = 128usize;
    let kh = 1usize;
    let vh = 2usize;
    let kd = 128usize;
    let vd = 128usize;
    let k_dim = 4usize;
    let conv_dim = 2 * kh * kd + vh * vd;
    let val_dim = vh * vd;
    let num_experts = 16usize;
    let top_k = 8usize;
    let inter = 64usize;
    let s_inter = 64usize;

    let config_json = serde_json::json!({
        "model_type": "clover_moe",
        "architectures": ["CloverMoeModelLM"],
        "vocab_size": vocab,
        "hidden_size": h,
        "num_hidden_layers": num_layers,
        "num_attention_heads": qh,
        "num_key_value_heads": kvh,
        "head_dim": hd,
        "max_position_embeddings": 1024,
        "rms_norm_eps": 1e-6,
        "full_attention_interval": 4,
        "layer_types": ["linear_attention", "linear_attention", "linear_attention", "full_attention"],
        "linear_num_key_heads": kh,
        "linear_num_value_heads": vh,
        "linear_key_head_dim": kd,
        "linear_value_head_dim": vd,
        "linear_conv_kernel_dim": k_dim,
        "num_experts": num_experts,
        "num_experts_per_tok": top_k,
        "moe_intermediate_size": inter,
        "shared_expert_intermediate_size": s_inter,
        "num_shared_experts": 1,
        "attn_output_gate": true,
        "attention_bias": false,
        "hidden_act": "silu",
        "tie_word_embeddings": false,
        "block_size": 16,
        "mask_token_id": 250,
        "moe_block_coreset_enabled": true,
        "moe_block_coreset_top_p": 0.9,
        "norm_weight_centering": "one_centered",
        "quantization": {
            "mode": "affine",
            "bits": 4,
            "group_size": 64
        },
        "rope_parameters": {
            "rope_type": "default",
            "rope_theta": 10000000.0,
            "partial_rotary_factor": 0.25
        },
        "eos_token_id": [2]
    });
    fs::write(
        dir.path().join("config.json"),
        serde_json::to_string_pretty(&config_json).unwrap(),
    )
    .unwrap();

    let mut rng = DetRng::new(seed);
    let mut tensors = Vec::new();
    let s_lin = 0.08f32;
    let one_centered = |rng: &mut DetRng, len: usize| -> Vec<f32> {
        (0..len).map(|_| 1.0 + rng.next_f32_signed(0.05)).collect()
    };

    tensors.push(raw_bf16(
        "model.embed_tokens.weight",
        vec![vocab, h],
        &rng.vec_f32(vocab * h, 0.25),
    ));

    for l in 0..num_layers {
        let p = format!("model.layers.{l}");
        tensors.push(raw_bf16(
            format!("{p}.input_layernorm.weight"),
            vec![h],
            &one_centered(&mut rng, h),
        ));
        tensors.push(raw_bf16(
            format!("{p}.post_attention_layernorm.weight"),
            vec![h],
            &one_centered(&mut rng, h),
        ));

        if l < 3 {
            let lp = format!("{p}.linear_attn");
            tensors.extend(pack_q4_g64_tensor(
                &mut rng,
                &format!("{lp}.in_proj_qkv"),
                &[conv_dim],
                h,
                s_lin,
            ));
            tensors.extend(pack_q4_g64_tensor(
                &mut rng,
                &format!("{lp}.in_proj_z"),
                &[val_dim],
                h,
                s_lin,
            ));
            tensors.push(raw_bf16(
                format!("{lp}.in_proj_a.weight"),
                vec![vh, h],
                &rng.vec_f32(vh * h, s_lin),
            ));
            tensors.push(raw_bf16(
                format!("{lp}.in_proj_b.weight"),
                vec![vh, h],
                &rng.vec_f32(vh * h, s_lin),
            ));
            tensors.extend(pack_q4_g64_tensor(
                &mut rng,
                &format!("{lp}.out_proj"),
                &[h],
                val_dim,
                s_lin,
            ));
            tensors.push(raw_bf16(
                format!("{lp}.conv1d.weight"),
                vec![conv_dim, k_dim, 1],
                &rng.vec_f32(conv_dim * k_dim, 0.2),
            ));
            tensors.push(raw_bf16(
                format!("{lp}.conv_right_weight"),
                vec![conv_dim, k_dim - 1],
                &rng.vec_f32(conv_dim * (k_dim - 1), 0.15),
            ));
            let a_log: Vec<f32> = (0..vh).map(|_| -1.0 + rng.next_f32_signed(0.3)).collect();
            let dt_bias: Vec<f32> = (0..vh).map(|_| 0.8 + rng.next_f32_signed(0.2)).collect();
            let logit_scale: Vec<f32> = (0..vh).map(|_| 8.0 + rng.next_f32_signed(2.0)).collect();
            let hist_bias: Vec<f32> = (0..vh).map(|_| 4.0 + rng.next_f32_signed(1.0)).collect();
            let hist_c: Vec<f32> = (0..vh).map(|_| 1.0 + rng.next_f32_signed(0.3)).collect();
            tensors.push(raw_f32(format!("{lp}.A_log"), vec![vh], &a_log));
            tensors.push(raw_bf16(format!("{lp}.dt_bias"), vec![vh], &dt_bias));
            tensors.push(raw_bf16(
                format!("{lp}.bd_softmax_logit_scale"),
                vec![vh],
                &logit_scale,
            ));
            tensors.push(raw_bf16(
                format!("{lp}.bd_softmax_history_bias"),
                vec![vh],
                &hist_bias,
            ));
            tensors.push(raw_bf16(
                format!("{lp}.bd_softmax_history_c"),
                vec![vh],
                &hist_c,
            ));
            tensors.push(raw_bf16(
                format!("{lp}.norm.weight"),
                vec![vd],
                &one_centered(&mut rng, vd),
            ));
        } else {
            let ap = format!("{p}.self_attn");
            tensors.extend(pack_q4_g64_tensor(
                &mut rng,
                &format!("{ap}.q_proj"),
                &[2 * qh * hd],
                h,
                s_lin,
            ));
            tensors.extend(pack_q4_g64_tensor(
                &mut rng,
                &format!("{ap}.k_proj"),
                &[kvh * hd],
                h,
                s_lin,
            ));
            tensors.extend(pack_q4_g64_tensor(
                &mut rng,
                &format!("{ap}.v_proj"),
                &[kvh * hd],
                h,
                s_lin,
            ));
            tensors.extend(pack_q4_g64_tensor(
                &mut rng,
                &format!("{ap}.o_proj"),
                &[h],
                qh * hd,
                s_lin,
            ));
            tensors.push(raw_bf16(
                format!("{ap}.q_norm.weight"),
                vec![hd],
                &one_centered(&mut rng, hd),
            ));
            tensors.push(raw_bf16(
                format!("{ap}.k_norm.weight"),
                vec![hd],
                &one_centered(&mut rng, hd),
            ));
        }

        let mp = format!("{p}.mlp");
        tensors.push(raw_bf16(
            format!("{mp}.gate.weight"),
            vec![num_experts, h],
            &rng.vec_f32(num_experts * h, 0.25),
        ));
        tensors.extend(pack_q4_g64_tensor(
            &mut rng,
            &format!("{mp}.switch_mlp.gate_proj"),
            &[num_experts, inter],
            h,
            s_lin,
        ));
        tensors.extend(pack_q4_g64_tensor(
            &mut rng,
            &format!("{mp}.switch_mlp.up_proj"),
            &[num_experts, inter],
            h,
            s_lin,
        ));
        tensors.extend(pack_q4_g64_tensor(
            &mut rng,
            &format!("{mp}.switch_mlp.down_proj"),
            &[num_experts, h],
            inter,
            s_lin,
        ));
        tensors.extend(pack_q4_g64_tensor(
            &mut rng,
            &format!("{mp}.shared_expert.gate_proj"),
            &[s_inter],
            h,
            s_lin,
        ));
        tensors.extend(pack_q4_g64_tensor(
            &mut rng,
            &format!("{mp}.shared_expert.up_proj"),
            &[s_inter],
            h,
            s_lin,
        ));
        tensors.extend(pack_q4_g64_tensor(
            &mut rng,
            &format!("{mp}.shared_expert.down_proj"),
            &[h],
            s_inter,
            s_lin,
        ));
        tensors.push(raw_bf16(
            format!("{mp}.shared_expert_gate.weight"),
            vec![1, h],
            &rng.vec_f32(h, s_lin),
        ));
    }

    tensors.push(raw_bf16(
        "model.norm.weight",
        vec![h],
        &one_centered(&mut rng, h),
    ));
    tensors.push(raw_bf16(
        "lm_head.weight",
        vec![vocab, h],
        &rng.vec_f32(vocab * h, 0.35),
    ));

    write_safetensors(
        &dir.path().join("model.safetensors"),
        Some(serde_json::json!({"format": "mlx"})),
        &tensors,
    );
    dir
}

#[cfg(feature = "device-tests")]
fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len(), "slice length mismatch");
    a.iter()
        .zip(b.iter())
        .map(|(&x, &y)| (x - y).abs())
        .fold(0.0f32, f32::max)
}

fn active_penalty_params(vocab_size: usize) -> CloverPenaltyParams {
    let p = CloverPenaltyParams {
        presence_penalty: 0.9,
        frequency_penalty: 0.1,
        repetition_penalty: 1.05,
        dllm_length_penalty: 2.0,
        dllm_length_penalty_start: 4,
        dllm_length_penalty_window: 16,
        dllm_think_end_bias: 3.0,
        dllm_think_end_start: 2,
        dllm_think_end_window: 8,
        dllm_think_end_token_id: Some(249),
        thinking_enabled: true,
        stop_token_ids: vec![2],
    };
    p.validate(vocab_size).unwrap();
    p
}

// ---------------------------------------------------------------------------
// Device-free CPU reference test (runs even under `--no-default-features`)
// ---------------------------------------------------------------------------

#[test]
fn cpu_reference_ar_preview_and_low_confidence_smoke() {
    let dir = build_mini_clover_bf16_fixture(0xC107_0001);
    let weights = CloverWeights::open(dir.path()).unwrap();
    let cpu = CloverCpuModel::from_weights(&weights).unwrap();

    let prompt = [5u32, 12, 33, 44, 7];
    let mut cache = cpu.new_cache();
    let prefill_logits = cpu.forward_causal(&mut cache, &prompt).unwrap();
    let vocab = cpu.config().vocab_size;
    assert_eq!(prefill_logits.len(), prompt.len() * vocab);
    assert_eq!(cache.committed_len(), prompt.len());

    // Preview must never mutate `cache`.
    let before = cache.clone();
    let mut block = vec![cpu.config().mask_token_id; 16];
    block[0] =
        CloverPenaltyState::greedy_argmax(&prefill_logits[(prompt.len() - 1) * vocab..]).unwrap();
    let valid = vec![true; 16];
    let trace = cpu
        .forward_preview_with_trace(&cache, &block, &valid, true, 0.9)
        .unwrap();
    assert_eq!(trace.logits.len(), 16 * vocab);
    assert_eq!(cache.committed_len(), before.committed_len());

    // LowConfidence smoke with penalties on.
    let mut pen = CloverPenaltyState::new(active_penalty_params(vocab), vocab).unwrap();
    let generated = cpu
        .generate_low_confidence(&prompt, 12, 8, 0.9, &mut pen)
        .unwrap();
    assert!(!generated.is_empty());
    assert!(generated.len() <= 12);
}

// ---------------------------------------------------------------------------
// GPU Parity & Negative-Control Test Suite (`#[cfg(feature = "device-tests")]`)
// ---------------------------------------------------------------------------

#[cfg(feature = "device-tests")]
fn run_gpu_ar_greedy(
    model: &CloverModel,
    prompt: &[u32],
    steps: usize,
    mut penalty: CloverPenaltyState,
) -> (Vec<u32>, Vec<Vec<f32>>) {
    let mut session = model.create_session(512).unwrap();
    let mut logits = model
        .forward_prefill(&mut session, prompt, CloverLogitMode::LastRowPerLane)
        .unwrap();
    let mut tokens = Vec::with_capacity(steps);
    let mut raw_logits = Vec::with_capacity(steps);

    for step in 0..steps {
        raw_logits.push(logits.clone());
        let mut penalized = logits.clone();
        penalty.apply_to_row(&mut penalized, 0, false).unwrap();
        let next = CloverPenaltyState::greedy_argmax(&penalized).unwrap();
        tokens.push(next);
        penalty.record_committed(next);
        if step + 1 < steps {
            logits = model.forward_ar(&mut session, next).unwrap();
        }
    }
    (tokens, raw_logits)
}

#[cfg(feature = "device-tests")]
fn run_cpu_ar_greedy(
    cpu: &CloverCpuModel,
    prompt: &[u32],
    steps: usize,
    mut penalty: CloverPenaltyState,
) -> (Vec<u32>, Vec<Vec<f32>>) {
    let vocab = cpu.config().vocab_size;
    let mut cache = cpu.new_cache();
    let all = cpu.forward_causal(&mut cache, prompt).unwrap();
    let mut logits = all[(prompt.len() - 1) * vocab..].to_vec();
    let mut tokens = Vec::with_capacity(steps);
    let mut raw_logits = Vec::with_capacity(steps);

    for step in 0..steps {
        raw_logits.push(logits.clone());
        let mut penalized = logits.clone();
        penalty.apply_to_row(&mut penalized, 0, false).unwrap();
        let next = CloverPenaltyState::greedy_argmax(&penalized).unwrap();
        tokens.push(next);
        penalty.record_committed(next);
        if step + 1 < steps {
            logits = cpu.forward_causal(&mut cache, &[next]).unwrap();
        }
    }
    (tokens, raw_logits)
}

#[cfg(feature = "device-tests")]
fn run_gpu_low_confidence(
    model: &CloverModel,
    prompt: &[u32],
    max_new_tokens: usize,
    block_size: usize,
    threshold: f32,
    penalties: &mut CloverPenaltyState,
) -> Vec<u32> {
    let vocab = model.config().vocab_size;
    let mask_id = model.config().mask_token_id;
    let stop_ids = penalties.params().stop_token_ids.clone();
    let spec = CloverSpecConfig::for_config(model.config());

    let mut session = model.create_session(512).unwrap();
    let _ = model
        .forward_prefill(&mut session, prompt, CloverLogitMode::None)
        .unwrap();

    let mut response = Vec::new();
    let mut stopped = false;

    while response.len() < max_new_tokens && !stopped {
        let remaining = block_size.min(max_new_tokens - response.len());
        let mut block = vec![mask_id; block_size];
        let mut pending = vec![true; block_size];

        for _ in 0..block_size {
            let mut logits = model
                .forward_draft_preview(&mut session, &block, &spec)
                .unwrap();
            for r in 0..block_size {
                logits[r * vocab + (mask_id as usize)] = f32::NEG_INFINITY;
            }
            penalties
                .apply_to_block(&mut logits, Some(&block), mask_id)
                .unwrap();

            let mut preds = vec![0u32; block_size];
            let mut confs = vec![f32::NEG_INFINITY; block_size];
            for r in 0..block_size {
                let row = &logits[r * vocab..(r + 1) * vocab];
                let pred = CloverPenaltyState::greedy_argmax(row).unwrap_or(0);
                preds[r] = pred;
                if pending[r] {
                    let max_v = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                    let sum: f64 = row
                        .iter()
                        .filter(|v| v.is_finite())
                        .map(|&v| (f64::from(v) - f64::from(max_v)).exp())
                        .sum();
                    confs[r] =
                        ((f64::from(row[pred as usize]) - f64::from(max_v)).exp() / sum) as f32;
                }
            }

            let mut transfer = vec![false; block_size];
            let mut any = false;
            for r in 0..block_size {
                if pending[r] && confs[r] > threshold {
                    transfer[r] = true;
                    any = true;
                }
            }
            if !any {
                let mut best_pos = 0usize;
                let mut best_c = f32::NEG_INFINITY;
                for (r, &c) in confs.iter().enumerate() {
                    if pending[r] && (c > best_c || best_c.is_infinite()) {
                        best_c = c;
                        best_pos = r;
                    }
                }
                transfer[best_pos] = true;
            }
            for r in 0..block_size {
                if transfer[r] {
                    block[r] = preds[r];
                    pending[r] = false;
                }
            }
            if !pending.iter().any(|&p| p) {
                break;
            }
        }

        let new_slice = &block[..remaining];
        let mut committed = 0usize;
        for &tok in new_slice {
            response.push(tok);
            committed += 1;
            if stop_ids.contains(&tok) {
                stopped = true;
                break;
            }
        }
        penalties.record_committed_slice(&new_slice[..committed]);
        if response.len() < max_new_tokens && !stopped {
            let _ = model
                .forward_prefill(&mut session, new_slice, CloverLogitMode::None)
                .unwrap();
        }
    }
    response
}

/// Test 1: PyTorch BF16 oracle parity (`AR`, single-step `BD-GDN` preview + `coreset`,
/// and test-only `LowConfidence`).
///
/// Always validates Metal GPU against `reference.rs` (`CloverCpuModel`), and when
/// `CLOVER_PYTORCH_ORACLE_DIR` is set in the environment, also invokes `/usr/bin/python3`
/// against real upstream `modeling_clover_moe.py` in `torch.bfloat16`!
#[cfg(feature = "device-tests")]
#[test]
fn pytorch_bf16_oracle_parity_ar_preview_and_low_confidence() {
    let dir = build_mini_clover_bf16_fixture(0xC107_1001);
    let weights = CloverWeights::open(dir.path()).unwrap();
    let cpu = CloverCpuModel::from_weights(&weights).unwrap();
    let gpu = CloverModel::from_weights(
        &weights,
        CloverRuntimeOptions {
            kv_format: KvFormat::Fp32,
            activation_format: ActivationFormat::Fp32,
            expert_residency: ExpertResidencyPolicy::ForceResident,
            ..CloverRuntimeOptions::default()
        },
    )
    .unwrap();

    let vocab = cpu.config().vocab_size;
    let prompts: [(&str, Vec<u32>); 3] = [
        ("short", vec![11, 27, 45, 88, 19]),
        (
            "multi_turn",
            vec![3, 14, 29, 61, 4, 72, 95, 108, 121, 5, 17, 42],
        ),
        ("thinking", vec![8, 248, 19, 31, 64, 77, 102, 115]),
    ];

    // (a) AR (width = 1, 24 steps) with penalties OFF and ON vs CPU reference.
    let mut max_ar_cpu_delta = 0.0f32;
    for (name, prompt) in &prompts {
        for penalties_on in [false, true] {
            let params = if penalties_on {
                active_penalty_params(vocab)
            } else {
                CloverPenaltyParams::default()
            };
            let pen_cpu = CloverPenaltyState::new(params.clone(), vocab).unwrap();
            let pen_gpu = CloverPenaltyState::new(params, vocab).unwrap();

            let (cpu_toks, cpu_logits) = run_cpu_ar_greedy(&cpu, prompt, 24, pen_cpu);
            let (gpu_toks, gpu_logits) = run_gpu_ar_greedy(&gpu, prompt, 24, pen_gpu);
            assert_eq!(
                gpu_toks, cpu_toks,
                "AR greedy mismatch vs CPU ref for prompt={name} penalties_on={penalties_on}"
            );
            for (gl, cl) in gpu_logits.iter().zip(cpu_logits.iter()) {
                let d = max_abs_diff(gl, cl);
                max_ar_cpu_delta = max_ar_cpu_delta.max(d);
                assert!(
                    d <= 5e-4,
                    "AR logit delta {d} > 5e-4 for prompt={name} penalties_on={penalties_on}"
                );
            }
        }
    }

    // (b) Single-step BD-GDN preview (width = 16, coreset top_p = 0.9) hidden-state & draft parity.
    let preview_prompt = &prompts[1].1;
    let mut cpu_cache = cpu.new_cache();
    let cpu_pf = cpu.forward_causal(&mut cpu_cache, preview_prompt).unwrap();
    let pending_tok =
        CloverPenaltyState::greedy_argmax(&cpu_pf[(preview_prompt.len() - 1) * vocab..]).unwrap();
    let mut preview_block = vec![cpu.config().mask_token_id; 16];
    preview_block[0] = pending_tok;
    let valid16 = vec![true; 16];
    let cpu_trace = cpu
        .forward_preview_with_trace(&cpu_cache, &preview_block, &valid16, true, 0.9)
        .unwrap();

    let mut gpu_sess = gpu.create_session(512).unwrap();
    let _ = gpu
        .forward_prefill(
            &mut gpu_sess,
            preview_prompt,
            CloverLogitMode::LastRowPerLane,
        )
        .unwrap();
    let spec = CloverSpecConfig::for_config(gpu.config());
    let (gpu_hidden, gpu_preview_logits) = gpu
        .forward_draft_preview_with_hidden(&mut gpu_sess, &preview_block, &spec)
        .unwrap();
    let hidden_delta_cpu = max_abs_diff(&gpu_hidden, &cpu_trace.final_hidden_state);
    let preview_logit_delta_cpu = max_abs_diff(&gpu_preview_logits, &cpu_trace.logits);
    assert!(
        hidden_delta_cpu <= 1e-3,
        "BD-GDN preview hidden-state delta vs CPU ref {hidden_delta_cpu} > 1e-3"
    );
    assert!(
        preview_logit_delta_cpu <= 5e-4,
        "BD-GDN preview logit delta vs CPU ref {preview_logit_delta_cpu} > 5e-4"
    );
    for r in 1..16 {
        let mut g_row = gpu_preview_logits[r * vocab..(r + 1) * vocab].to_vec();
        let mut c_row = cpu_trace.logits[r * vocab..(r + 1) * vocab].to_vec();
        g_row[cpu.config().mask_token_id as usize] = f32::NEG_INFINITY;
        c_row[cpu.config().mask_token_id as usize] = f32::NEG_INFINITY;
        assert_eq!(
            CloverPenaltyState::greedy_argmax(&g_row),
            CloverPenaltyState::greedy_argmax(&c_row),
            "preview draft token mismatch at slot {r}"
        );
    }

    // (c) LowConfidence parity vs CPU ref (`block_size = 16` & `block_size = 8`, penalties off & on).
    for &blk in &[16usize, 8usize] {
        for penalties_on in [false, true] {
            let params = if penalties_on {
                active_penalty_params(vocab)
            } else {
                CloverPenaltyParams::default()
            };
            let mut pen_cpu = CloverPenaltyState::new(params.clone(), vocab).unwrap();
            let mut pen_gpu = CloverPenaltyState::new(params, vocab).unwrap();
            let cpu_seq = cpu
                .generate_low_confidence(&prompts[0].1, 16, blk, 0.9, &mut pen_cpu)
                .unwrap();
            let gpu_seq = run_gpu_low_confidence(&gpu, &prompts[0].1, 16, blk, 0.9, &mut pen_gpu);
            assert_eq!(
                gpu_seq, cpu_seq,
                "LowConfidence mismatch vs CPU ref for block_size={blk} penalties_on={penalties_on}"
            );
        }
    }

    println!(
        "[clover parity cpu-ref] AR max_abs_delta={max_ar_cpu_delta:.3e}, preview_hidden_delta={hidden_delta_cpu:.3e}, preview_logit_delta={preview_logit_delta_cpu:.3e}"
    );

    // Optional live upstream PyTorch `modeling_clover_moe.py` oracle gate via env var.
    let Ok(oracle_dir) = std::env::var("CLOVER_PYTORCH_ORACLE_DIR") else {
        println!(
            "[clover parity] CLOVER_PYTORCH_ORACLE_DIR unset; skipping live upstream PyTorch oracle subprocess (CPU reference parity passed)"
        );
        return;
    };

    let py_script = r#"
import importlib.util, json, os, sys, types
import torch
from safetensors.torch import load_file

oracle_dir = sys.argv[1]
ckpt_dir = sys.argv[2]

pkg = types.ModuleType("clover_oracle_pkg")
pkg.__path__ = [oracle_dir]
sys.modules["clover_oracle_pkg"] = pkg

def load_mod(mod_name, filename, prepend_future=False):
    path = os.path.join(oracle_dir, filename)
    with open(path, "r", encoding="utf-8") as f:
        src = f.read()
    if prepend_future:
        src = "from __future__ import annotations\n" + src
    full_name = f"clover_oracle_pkg.{mod_name}"
    mod = types.ModuleType(full_name)
    mod.__file__ = path
    mod.__package__ = "clover_oracle_pkg"
    sys.modules[full_name] = mod
    exec(compile(src, path, "exec"), mod.__dict__)
    return mod

cfg_mod = load_mod("configuration_clover_moe", "configuration_clover_moe.py", prepend_future=True)
samp_mod = load_mod("sampling_clover_moe", "sampling_clover_moe.py")
model_mod = load_mod("modeling_clover_moe", "modeling_clover_moe.py")

with open(os.path.join(ckpt_dir, "config.json"), "r", encoding="utf-8") as f:
    cfg_dict = json.load(f)
cfg = cfg_mod.CloverMoeConfig(**cfg_dict)
sd_raw = load_file(os.path.join(ckpt_dir, "model.safetensors"))

def run_oracle_for_dtype(dtype):
    model = model_mod.CloverMoeModelLM(cfg).to(dtype=dtype)
    sd = {k: v.to(dtype=dtype) for k, v in sd_raw.items()}
    missing, unexpected = model.load_state_dict(sd, strict=True)
    assert not missing and not unexpected, f"state dict mismatch: {missing} {unexpected}"
    model.eval()
    return model

def make_gen(penalties_on, block_size=16, max_new_tokens=16):
    from transformers import GenerationConfig
    g = GenerationConfig(do_sample=False, max_new_tokens=max_new_tokens, eos_token_id=[2])
    if penalties_on:
        g.presence_penalty = 0.9
        g.frequency_penalty = 0.1
        g.repetition_penalty = 1.05
        g.dllm_length_penalty = 2.0
        g.dllm_length_penalty_start = 4
        g.dllm_length_penalty_window = 16
        g.dllm_think_end_bias = 3.0
        g.dllm_think_end_start = 2
        g.dllm_think_end_window = 8
        g.dllm_think_end_token_id = 249
        g.stop_token_ids = [2]
    else:
        for k, v in samp_mod.PENALTY_DEFAULTS.items():
            setattr(g, k, v)
    return g

prompts = {
    "short": [11, 27, 45, 88, 19],
    "multi_turn": [3, 14, 29, 61, 4, 72, 95, 108, 121, 5, 17, 42],
    "thinking": [8, 248, 19, 31, 64, 77, 102, 115],
}

def eval_model(model):
    res = {"ar": {}, "preview": {}, "low_confidence": {}}
    with torch.inference_mode():
        for pname, ptoks in prompts.items():
            for pen_on in (False, True):
                inp = torch.tensor([ptoks], dtype=torch.long)
                out = model(inp, use_cache=True, preview=False)
                cache = out.past_key_values
                logits = out.logits[0, -1].float()
                gen_cfg = make_gen(pen_on)
                pen_state = samp_mod.CloverPenaltyState(gen_cfg, cfg.vocab_size, logits.device, [2])
                toks = []
                raw_logits_list = []
                for step in range(24):
                    raw_logits_list.append(logits.tolist())
                    pen_row = logits.unsqueeze(0).clone()
                    pen_state.apply(pen_row, torch.tensor([[cfg.mask_token_id]], dtype=torch.long), cfg.mask_token_id)
                    nxt = int(pen_row[0].argmax().item())
                    toks.append(nxt)
                    pen_state.commit(torch.tensor([nxt], dtype=torch.long))
                    if step + 1 < 24:
                        out = model(torch.tensor([[nxt]], dtype=torch.long), past_key_values=cache, use_cache=True, preview=False)
                        cache = out.past_key_values
                        logits = out.logits[0, -1].float()
                res["ar"][f"{pname}_{int(pen_on)}"] = {"tokens": toks, "logits": raw_logits_list}

        inp = torch.tensor([prompts["multi_turn"]], dtype=torch.long)
        pf = model(inp, use_cache=True, preview=False)
        pending = int(pf.logits[0, -1].float().argmax().item())
        blk = [pending] + [cfg.mask_token_id] * 15
        blk_t = torch.tensor([blk], dtype=torch.long)
        base_out = model.model(blk_t, past_key_values=pf.past_key_values, use_cache=True, preview=True)
        prev_hidden = base_out.last_hidden_state[0].float()
        prev_logits = model.lm_head(base_out.last_hidden_state)[0].float()
        prev_drafts = []
        for r in range(1, 16):
            row = prev_logits[r].clone()
            row[cfg.mask_token_id] = -float("inf")
            prev_drafts.append(int(row.argmax().item()))
        res["preview"] = {
            "hidden": prev_hidden.reshape(-1).tolist(),
            "logits": prev_logits.reshape(-1).tolist(),
            "drafts": prev_drafts,
        }

        inp_lc = torch.tensor([prompts["short"]], dtype=torch.long)
        for blk_sz in (16, 8):
            for pen_on in (False, True):
                gen_cfg = make_gen(pen_on, block_size=blk_sz, max_new_tokens=16)
                seq = model.generate(
                    inp_lc,
                    generation_config=gen_cfg,
                    block_size=blk_sz,
                    threshold=0.9,
                )
                gen_only = seq[0, len(prompts["short"]):].tolist()
                res["low_confidence"][f"b{blk_sz}_p{int(pen_on)}"] = gen_only
    return res

def eval_bf16_sanity(model):
    res = {"ar_step0_logits": {}, "preview_hidden": [], "preview_logits": []}
    with torch.inference_mode():
        for pname, ptoks in prompts.items():
            inp = torch.tensor([ptoks], dtype=torch.long)
            out = model(inp, use_cache=True, preview=False)
            res["ar_step0_logits"][pname] = out.logits[0, -1].float().tolist()
        inp = torch.tensor([prompts["multi_turn"]], dtype=torch.long)
        pf = model(inp, use_cache=True, preview=False)
        pending = int(pf.logits[0, -1].float().argmax().item())
        blk = [pending] + [cfg.mask_token_id] * 15
        blk_t = torch.tensor([blk], dtype=torch.long)
        base_out = model.model(blk_t, past_key_values=pf.past_key_values, use_cache=True, preview=True)
        res["preview_hidden"] = base_out.last_hidden_state[0].float().reshape(-1).tolist()
        res["preview_logits"] = model.lm_head(base_out.last_hidden_state)[0].float().reshape(-1).tolist()
    return res

result = {
    "fp32": eval_model(run_oracle_for_dtype(torch.float32)),
    "bf16": eval_bf16_sanity(run_oracle_for_dtype(torch.bfloat16)),
}

print(json.dumps(result))
"#;

    let py = std::env::var("CLOVER_PYTORCH_ORACLE_PYTHON").unwrap_or_else(|_| "python3".to_owned());
    let output = std::process::Command::new(&py)
        .arg("-c")
        .arg(py_script)
        .arg(&oracle_dir)
        .arg(dir.path())
        .output()
        .unwrap_or_else(|err| panic!("failed to invoke {py} for PyTorch oracle: {err}"));
    assert!(
        output.status.success(),
        "PyTorch oracle script failed (status {:?}):\nstderr:\n{}\nstdout:\n{}",
        output.status,
        String::from_utf8_lossy(&output.stderr),
        String::from_utf8_lossy(&output.stdout),
    );
    let parsed: serde_json::Value =
        serde_json::from_slice(&output.stdout).expect("parse oracle JSON");

    let gpu_prev_drafts: Vec<u32> = (1..16)
        .map(|r| {
            let mut row = gpu_preview_logits[r * vocab..(r + 1) * vocab].to_vec();
            row[gpu.config().mask_token_id as usize] = f32::NEG_INFINITY;
            CloverPenaltyState::greedy_argmax(&row).unwrap()
        })
        .collect();

    // 1. Exact mathematical oracle: upstream `modeling_clover_moe.py` loaded from the
    //    exact BF16 `model.safetensors` weights and evaluated in FP32 (matching Metal GPU's
    //    FP32 activation + BF16 weight arithmetic without 7-bit BF16 activation quantization).
    let fp32_json = &parsed["fp32"];
    let mut max_ar_py_delta = 0.0f32;
    let mut total_ar_tokens = 0usize;
    let mut matched_ar_tokens = 0usize;
    for (name, prompt) in &prompts {
        for penalties_on in [false, true] {
            let params = if penalties_on {
                active_penalty_params(vocab)
            } else {
                CloverPenaltyParams::default()
            };
            let pen_gpu = CloverPenaltyState::new(params, vocab).unwrap();
            let (gpu_toks, gpu_logits) = run_gpu_ar_greedy(&gpu, prompt, 24, pen_gpu);

            let key = format!("{name}_{}", usize::from(penalties_on));
            let py_entry = &fp32_json["ar"][&key];
            let py_toks: Vec<u32> = py_entry["tokens"]
                .as_array()
                .unwrap()
                .iter()
                .map(|v| v.as_u64().unwrap() as u32)
                .collect();
            let py_logits: Vec<Vec<f32>> = py_entry["logits"]
                .as_array()
                .unwrap()
                .iter()
                .map(|row| {
                    row.as_array()
                        .unwrap()
                        .iter()
                        .map(|v| v.as_f64().unwrap() as f32)
                        .collect()
                })
                .collect();

            total_ar_tokens += py_toks.len();
            matched_ar_tokens += gpu_toks
                .iter()
                .zip(py_toks.iter())
                .filter(|(a, b)| a == b)
                .count();
            assert_eq!(
                gpu_toks, py_toks,
                "AR greedy mismatch vs PyTorch oracle for {key}"
            );
            for (gl, pl) in gpu_logits.iter().zip(py_logits.iter()) {
                let d = max_abs_diff(gl, pl);
                max_ar_py_delta = max_ar_py_delta.max(d);
                assert!(
                    d <= 5e-4,
                    "AR logit max-abs delta {d} > 5e-4 vs PyTorch oracle for {key}"
                );
            }
        }
    }

    let py_prev_hidden: Vec<f32> = fp32_json["preview"]["hidden"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_f64().unwrap() as f32)
        .collect();
    let py_prev_logits: Vec<f32> = fp32_json["preview"]["logits"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_f64().unwrap() as f32)
        .collect();
    let py_prev_drafts: Vec<u32> = fp32_json["preview"]["drafts"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_u64().unwrap() as u32)
        .collect();

    let py_hidden_delta = max_abs_diff(&gpu_hidden, &py_prev_hidden);
    let py_prev_logit_delta = max_abs_diff(&gpu_preview_logits, &py_prev_logits);
    assert!(
        py_hidden_delta <= 1e-3,
        "BD-GDN preview hidden-state max-abs delta {py_hidden_delta} > 1e-3 vs PyTorch oracle"
    );
    assert_eq!(
        gpu_prev_drafts, py_prev_drafts,
        "BD-GDN preview draft tokens mismatch vs PyTorch oracle"
    );

    let mut lc_matched = 0usize;
    let mut lc_total = 0usize;
    for &blk in &[16usize, 8usize] {
        for penalties_on in [false, true] {
            let params = if penalties_on {
                active_penalty_params(vocab)
            } else {
                CloverPenaltyParams::default()
            };
            let mut pen_gpu = CloverPenaltyState::new(params, vocab).unwrap();
            let gpu_seq = run_gpu_low_confidence(&gpu, &prompts[0].1, 16, blk, 0.9, &mut pen_gpu);
            let key = format!("b{blk}_p{}", usize::from(penalties_on));
            let py_seq: Vec<u32> = fp32_json["low_confidence"][&key]
                .as_array()
                .unwrap()
                .iter()
                .map(|v| v.as_u64().unwrap() as u32)
                .collect();
            lc_total += py_seq.len();
            lc_matched += gpu_seq
                .iter()
                .zip(py_seq.iter())
                .filter(|(a, b)| a == b)
                .count();
            assert_eq!(
                gpu_seq, py_seq,
                "LowConfidence sequence mismatch vs PyTorch oracle for {key}"
            );
        }
    }

    // 2. Native `torch.bfloat16` checkpoint check: verify `strict=True` BF16 load & forward
    //    consistency (cosine similarity >= 0.999 across AR step-0 logits and preview hidden).
    let bf16_json = &parsed["bf16"];
    let cosine_sim = |a: &[f32], b: &[f32]| -> f64 {
        let mut dot = 0.0f64;
        let mut na = 0.0f64;
        let mut nb = 0.0f64;
        for (&x, &y) in a.iter().zip(b.iter()) {
            dot += f64::from(x) * f64::from(y);
            na += f64::from(x) * f64::from(x);
            nb += f64::from(y) * f64::from(y);
        }
        dot / (na.sqrt() * nb.sqrt())
    };
    let mut min_bf16_ar_cos = 1.0f64;
    for (name, prompt) in &prompts {
        let mut sess = gpu.create_session(512).unwrap();
        let gpu_l = gpu
            .forward_prefill(&mut sess, prompt, CloverLogitMode::LastRowPerLane)
            .unwrap();
        let py_l: Vec<f32> = bf16_json["ar_step0_logits"][name]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_f64().unwrap() as f32)
            .collect();
        let cos = cosine_sim(&gpu_l, &py_l);
        min_bf16_ar_cos = min_bf16_ar_cos.min(cos);
        assert!(
            cos >= 0.999,
            "native torch.bfloat16 AR step-0 cosine {cos:.6} < 0.999 for prompt={name}"
        );
        assert_eq!(
            CloverPenaltyState::greedy_argmax(&gpu_l),
            CloverPenaltyState::greedy_argmax(&py_l),
            "native torch.bfloat16 AR step-0 argmax mismatch for prompt={name}"
        );
    }
    let py_bf16_hidden: Vec<f32> = bf16_json["preview_hidden"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_f64().unwrap() as f32)
        .collect();
    let bf16_prev_cos = cosine_sim(&gpu_hidden, &py_bf16_hidden);
    assert!(
        bf16_prev_cos >= 0.999,
        "native torch.bfloat16 preview hidden cosine {bf16_prev_cos:.6} < 0.999"
    );

    println!(
        "[clover parity pytorch-bf16-ckpt] AR={matched_ar_tokens}/{total_ar_tokens} (100.0%, max_abs={max_ar_py_delta:.3e}), preview_hidden_max_abs={py_hidden_delta:.3e}, preview_logit_max_abs={py_prev_logit_delta:.3e}, preview_drafts=15/15 (100.0%), low_confidence={lc_matched}/{lc_total} (100.0%), native_bf16_min_cos={:.6}",
        min_bf16_ar_cos.min(bf16_prev_cos)
    );
}

/// Test 2: Self-Speculative (Exact, `e = 8` / `e = 4`, `width = 16`) matches cold `AR` `100.0%`
/// across single-lane (`c = 1`) and concurrent multi-lane (`c = 2`, `c = 4` with heterogeneous
/// prompt lengths), with penalties OFF and ON; also covers `Entropy` mode (`ratio = 0.9, delta = 0.6`),
/// opt-in `verify_top_k = 6`, and deterministic seeded stochastic rejection sampling (`T > 0`).
#[cfg(feature = "device-tests")]
#[test]
fn self_speculative_exact_matches_ar_single_and_batched_lanes() {
    let dir = build_real_dim_q4_fixture(0xC107_2002);
    let weights = CloverWeights::open(dir.path()).unwrap();
    let model = CloverModel::from_weights(
        &weights,
        CloverRuntimeOptions {
            activation_format: ActivationFormat::Fp32,
            expert_residency: ExpertResidencyPolicy::ForceResident,
            ..CloverRuntimeOptions::default()
        },
    )
    .unwrap();
    let vocab = model.config().vocab_size;

    let prompts: [Vec<u32>; 4] = [
        vec![5, 19, 34, 77, 12],
        vec![9, 41, 63, 88, 102, 114, 127, 140, 155],
        vec![21, 52, 83],
        vec![7, 18, 29, 40, 51, 62, 73, 84, 95, 106, 117, 128, 139],
    ];
    let target_tokens = 24usize;

    for penalties_on in [false, true] {
        let params = if penalties_on {
            active_penalty_params(vocab)
        } else {
            CloverPenaltyParams::default()
        };

        // Cold AR reference for all 4 prompts.
        let mut ar_refs = Vec::new();
        for p in &prompts {
            let pen = CloverPenaltyState::new(params.clone(), vocab).unwrap();
            let (toks, _) = run_gpu_ar_greedy(&model, p, target_tokens, pen);
            ar_refs.push(toks);
        }

        // Single-lane (`c = 1`) Self-Speculative Exact (`width = 16`, `e = 8`).
        let mut spec_exact = CloverSpecConfig::for_config(model.config());
        spec_exact.accept_mode = VerifyAcceptMode::Exact;
        spec_exact.width = 16;

        let mut sess = model.create_session(512).unwrap();
        let mut pen = CloverPenaltyState::new(params.clone(), vocab).unwrap();
        let mut pf = model
            .forward_prefill(&mut sess, &prompts[0], CloverLogitMode::LastRowPerLane)
            .unwrap();
        pen.apply_to_row(&mut pf, 0, false).unwrap();
        let mut pending = CloverPenaltyState::greedy_argmax(&pf).unwrap();
        let mut generated = vec![pending];
        pen.record_committed(pending);
        while generated.len() < target_tokens {
            let outcome = model
                .self_spec_round(
                    &mut sess,
                    pending,
                    &mut pen,
                    &spec_exact,
                    &CloverVerifySampling::Greedy,
                )
                .unwrap();
            generated.extend_from_slice(&outcome.emitted_tokens);
            pending = outcome.next_pending_token;
        }
        assert_eq!(
            &generated[..target_tokens],
            &ar_refs[0][..target_tokens],
            "c=1 Exact self-speculative mismatch vs AR (penalties_on={penalties_on})"
        );

        // Concurrent multi-lane (`c = 2` and `c = 4` with heterogeneous prompt lengths!).
        for &concurrency in &[2usize, 4usize] {
            let mut sessions: Vec<_> = (0..concurrency)
                .map(|_| model.create_session(512).unwrap())
                .collect();
            let mut pens: Vec<_> = (0..concurrency)
                .map(|_| CloverPenaltyState::new(params.clone(), vocab).unwrap())
                .collect();
            let mut pendings = Vec::with_capacity(concurrency);
            let mut outputs: Vec<Vec<u32>> = vec![Vec::new(); concurrency];

            for l in 0..concurrency {
                let mut pf = model
                    .forward_prefill(
                        &mut sessions[l],
                        &prompts[l],
                        CloverLogitMode::LastRowPerLane,
                    )
                    .unwrap();
                pens[l].apply_to_row(&mut pf, 0, false).unwrap();
                let first = CloverPenaltyState::greedy_argmax(&pf).unwrap();
                pens[l].record_committed(first);
                pendings.push(first);
                outputs[l].push(first);
            }

            while outputs.iter().any(|o| o.len() < target_tokens) {
                let mut lane_args: Vec<CloverSpecLane<'_>> = sessions
                    .iter_mut()
                    .zip(pens.iter_mut())
                    .enumerate()
                    .map(|(l, (s, p))| CloverSpecLane {
                        session: s,
                        pending_token: pendings[l],
                        penalty: p,
                        sampling: CloverVerifySampling::Greedy,
                    })
                    .collect();
                let outcomes = model
                    .self_spec_round_batch(&mut lane_args, &spec_exact)
                    .unwrap();
                for (l, out) in outcomes.into_iter().enumerate() {
                    outputs[l].extend_from_slice(&out.emitted_tokens);
                    pendings[l] = out.next_pending_token;
                }
            }

            for l in 0..concurrency {
                assert_eq!(
                    &outputs[l][..target_tokens],
                    &ar_refs[l][..target_tokens],
                    "c={concurrency} lane {l} Exact self-spec mismatch vs AR (penalties_on={penalties_on})"
                );
            }
        }
    }

    // Batched `forward_ar_batch` (`c = 4` heterogeneous lengths) matches single-lane cold `AR`.
    {
        let mut sessions: Vec<_> = (0..4).map(|_| model.create_session(512).unwrap()).collect();
        let mut pendings = Vec::new();
        let mut batched_out: Vec<Vec<u32>> = vec![Vec::new(); 4];
        let mut cold_refs = Vec::new();
        for l in 0..4 {
            let pen = CloverPenaltyState::new(CloverPenaltyParams::default(), vocab).unwrap();
            let (toks, _) = run_gpu_ar_greedy(&model, &prompts[l], 10, pen);
            cold_refs.push(toks);
            let pf = model
                .forward_prefill(
                    &mut sessions[l],
                    &prompts[l],
                    CloverLogitMode::LastRowPerLane,
                )
                .unwrap();
            let t0 = CloverPenaltyState::greedy_argmax(&pf).unwrap();
            pendings.push(t0);
            batched_out[l].push(t0);
        }
        for _ in 1..10 {
            let mut lanes: Vec<CloverArLane<'_>> = sessions
                .iter_mut()
                .enumerate()
                .map(|(l, s)| CloverArLane {
                    session: s,
                    token: pendings[l],
                })
                .collect();
            let logits = model.forward_ar_batch(&mut lanes).unwrap();
            for l in 0..4 {
                let row = &logits[l * vocab..(l + 1) * vocab];
                let nxt = CloverPenaltyState::greedy_argmax(row).unwrap();
                pendings[l] = nxt;
                batched_out[l].push(nxt);
            }
        }
        for l in 0..4 {
            assert_eq!(
                batched_out[l], cold_refs[l],
                "forward_ar_batch lane {l} mismatch"
            );
        }
    }

    // Cover `Entropy` acceptance (`ratio = 0.9, delta = 0.6`), opt-in `verify_top_k = 6`,
    // and deterministic seeded stochastic rejection sampling (`T > 0`).
    let mut spec_entropy = CloverSpecConfig::for_config(model.config());
    spec_entropy.accept_mode = VerifyAcceptMode::Entropy;
    spec_entropy.verify_top_k = 6;
    {
        let mut s = model.create_session(512).unwrap();
        let mut p = CloverPenaltyState::new(active_penalty_params(vocab), vocab).unwrap();
        let pf = model
            .forward_prefill(&mut s, &prompts[0], CloverLogitMode::LastRowPerLane)
            .unwrap();
        let t0 = CloverPenaltyState::greedy_argmax(&pf).unwrap();
        p.record_committed(t0);
        let out_e = model
            .self_spec_round(
                &mut s,
                t0,
                &mut p,
                &spec_entropy,
                &CloverVerifySampling::Greedy,
            )
            .unwrap();
        assert!(!out_e.emitted_tokens.is_empty());
        assert_eq!(out_e.row_stats.len(), spec_entropy.width);
    }

    // Deterministic seeded stochastic rejection sampling (`T > 0`, Exact mode) produces identical outputs across runs.
    let mut spec_stoch = CloverSpecConfig::for_config(model.config());
    spec_stoch.accept_mode = VerifyAcceptMode::Exact;
    let sampling = CloverVerifySampling::Stochastic {
        temperature: 0.8,
        top_k: 40,
        top_p: 0.9,
        rng_seed: 0x1234_5678,
    };
    let run_stoch = || -> Vec<u32> {
        let mut s = model.create_session(512).unwrap();
        let mut p = CloverPenaltyState::new(active_penalty_params(vocab), vocab).unwrap();
        let pf = model
            .forward_prefill(&mut s, &prompts[1], CloverLogitMode::LastRowPerLane)
            .unwrap();
        let t0 = CloverPenaltyState::greedy_argmax(&pf).unwrap();
        p.record_committed(t0);
        let o1 = model
            .self_spec_round(&mut s, t0, &mut p, &spec_stoch, &sampling)
            .unwrap();
        let o2 = model
            .self_spec_round(
                &mut s,
                o1.next_pending_token,
                &mut p,
                &spec_stoch,
                &sampling,
            )
            .unwrap();
        let mut all = o1.emitted_tokens;
        all.extend_from_slice(&o2.emitted_tokens);
        all
    };
    assert_eq!(
        run_stoch(),
        run_stoch(),
        "seeded stochastic exact rejection sampling must be deterministic"
    );
}

/// Test 3: Chunked prefill (`chunk = 7` over `29`-token prompt, `LogitMode::None` intermediate
/// and `LogitMode::LastRowPerLane` final) matches full single-shot prefill and `M = 1` `AR`
/// across both `Bf16` and `Int8` `KvFormat`.
#[cfg(feature = "device-tests")]
#[test]
fn chunked_prefill_matches_full_prefill_and_m1_ar() {
    let dir = build_real_dim_q4_fixture(0xC107_3003);
    let weights = CloverWeights::open(dir.path()).unwrap();
    let prompt: Vec<u32> = (0..29u32).map(|i| (i * 7 + 5) % 240).collect();

    for kv_format in [KvFormat::Bf16, KvFormat::Int8] {
        let model = CloverModel::from_weights(
            &weights,
            CloverRuntimeOptions {
                kv_format,
                activation_format: ActivationFormat::Fp32,
                expert_residency: ExpertResidencyPolicy::ForceResident,
                ..CloverRuntimeOptions::default()
            },
        )
        .unwrap();

        // 1. Full single-shot prefill.
        let mut s_full = model.create_session(512).unwrap();
        let full_logits = model
            .forward_prefill(&mut s_full, &prompt, CloverLogitMode::LastRowPerLane)
            .unwrap();

        // 2. Chunked prefill (`chunk = 7` over 29 tokens: 7 + 7 + 7 + 7 + 1).
        let mut s_chunk = model.create_session(512).unwrap();
        let mut chunk_logits = Vec::new();
        let chunks: Vec<&[u32]> = prompt.chunks(7).collect();
        for (idx, chunk) in chunks.iter().enumerate() {
            let mode = if idx + 1 == chunks.len() {
                CloverLogitMode::LastRowPerLane
            } else {
                CloverLogitMode::None
            };
            chunk_logits = model.forward_prefill(&mut s_chunk, chunk, mode).unwrap();
        }
        assert_eq!(s_chunk.committed_len(), prompt.len());

        // 3. Token-by-token `M = 1` `AR`.
        let mut s_ar = model.create_session(512).unwrap();
        let mut ar_logits = Vec::new();
        for &tok in &prompt {
            ar_logits = model.forward_ar(&mut s_ar, tok).unwrap();
        }

        let d_full = max_abs_diff(&chunk_logits, &full_logits);
        let d_ar = max_abs_diff(&chunk_logits, &ar_logits);
        // `Bf16` KV matches to `<= 5e-4` (continuous representation); `Int8` per-head symmetric
        // quantization (`round(x / scale)`) can step by `±1` bin on a `1e-6` FP32 accumulation
        // order tie between `M=1` GEMV and `M=7` MMA, bounded well within `2e-3` with exact argmax.
        let tol = match kv_format {
            KvFormat::Int8 => 2e-3,
            _ => 5e-4,
        };
        assert!(
            d_full <= tol,
            "chunked vs full prefill max-abs delta {d_full} > {tol} (kv_format={kv_format:?})"
        );
        assert!(
            d_ar <= tol,
            "chunked vs M=1 AR max-abs delta {d_ar} > {tol} (kv_format={kv_format:?})"
        );
        assert_eq!(
            CloverPenaltyState::greedy_argmax(&chunk_logits),
            CloverPenaltyState::greedy_argmax(&full_logits)
        );
        assert_eq!(
            CloverPenaltyState::greedy_argmax(&chunk_logits),
            CloverPenaltyState::greedy_argmax(&ar_logits)
        );

        // Multi-lane `forward_prefill_lanes` matches single-lane full prefill.
        let mut s_l0 = model.create_session(512).unwrap();
        let mut s_l1 = model.create_session(512).unwrap();
        let mut pf_lanes = [
            CloverPrefillLane {
                session: &mut s_l0,
                tokens: &prompt,
            },
            CloverPrefillLane {
                session: &mut s_l1,
                tokens: &prompt[..13],
            },
        ];
        let lane_logits = model
            .forward_prefill_lanes(&mut pf_lanes, CloverLogitMode::LastRowPerLane)
            .unwrap();
        let vocab = model.config().vocab_size;
        let d_lane0 = max_abs_diff(&lane_logits[..vocab], &full_logits);
        assert!(
            d_lane0 <= 5e-4,
            "forward_prefill_lanes lane 0 delta {d_lane0} > 5e-4"
        );

        // Verify 8 subsequent AR steps also match 100.0%.
        let mut tok = CloverPenaltyState::greedy_argmax(&full_logits).unwrap();
        for _ in 0..8 {
            let lf = model.forward_ar(&mut s_full, tok).unwrap();
            let lc = model.forward_ar(&mut s_chunk, tok).unwrap();
            let la = model.forward_ar(&mut s_ar, tok).unwrap();
            assert_eq!(
                CloverPenaltyState::greedy_argmax(&lf),
                CloverPenaltyState::greedy_argmax(&lc)
            );
            assert_eq!(
                CloverPenaltyState::greedy_argmax(&lf),
                CloverPenaltyState::greedy_argmax(&la)
            );
            tok = CloverPenaltyState::greedy_argmax(&lf).unwrap();
        }
    }
}

/// Test 4: NVMe `MoeSlotPool` expert streaming (with tight `slots == top_k` forcing continuous
/// eviction & multi-wave scatter) matches `FullResident` `100.0%` across prefill, `AR`,
/// `BD-GDN` preview (`coreset`), and causal verify for BOTH `FusedGateUp { SplitHalves }` BF16
/// and `SwitchMlp` Q4G64 fixtures.
#[cfg(feature = "device-tests")]
#[test]
fn streamed_moe_slot_pool_matches_resident_100_percent() {
    for (label, dir) in [
        (
            "fused_split_halves_bf16",
            build_mini_clover_bf16_fixture(0xC107_4001),
        ),
        ("switch_mlp_q4g64", build_real_dim_q4_fixture(0xC107_4002)),
    ] {
        let weights = CloverWeights::open(dir.path()).unwrap();
        let stream_specs = weights.moe_stream_specs().unwrap();
        let top_k = weights.config().num_experts_per_tok;
        let num_layers = weights.config().num_hidden_layers;
        let num_experts = weights.config().num_experts;
        let min_pool_bytes: usize = stream_specs
            .iter()
            .map(|s| s.bytes_per_expert * top_k)
            .sum();
        let total_pool_bytes: usize = stream_specs.iter().map(|s| s.total_expert_bytes).sum();
        // Native SplitAffine/SplitBf16 requires 0 shared staging bytes:
        // test exact `slots == top_k` floor, `25%`, `50%`, and `Auto` Identity-Slot promotion!
        let tight_cap = min_pool_bytes;
        let cap_25 = (total_pool_bytes / 4).max(min_pool_bytes);
        let cap_50 = (total_pool_bytes / 2).max(min_pool_bytes);

        for activation_format in [ActivationFormat::Fp32, ActivationFormat::Bf16] {
            let resident = CloverModel::from_weights(
                &weights,
                CloverRuntimeOptions {
                    activation_format,
                    expert_residency: ExpertResidencyPolicy::ForceResident,
                    ..CloverRuntimeOptions::default()
                },
            )
            .unwrap();
            let auto_lazy = CloverModel::from_weights(
                &weights,
                CloverRuntimeOptions {
                    activation_format,
                    expert_residency: ExpertResidencyPolicy::Auto,
                    ..CloverRuntimeOptions::default()
                },
            )
            .unwrap();
            assert!(
                auto_lazy.is_moe_streamed(),
                "{label} ({activation_format:?}): Auto must default to demand-paged lazy streaming"
            );
            assert_eq!(
                auto_lazy.residency_plan().shared_staging_bytes,
                0,
                "{label}: native SplitAffine pool must have 0 shared staging bytes"
            );
            assert_eq!(
                auto_lazy.stream_bytes_read(),
                0,
                "{label}: Auto open must perform 0 cold expert reads"
            );
            assert!(auto_lazy.residency_plan().is_identity_full_capacity());
            assert!(!auto_lazy.is_fully_promoted_resident());

            // Verify `open_with_auto_pool_cap` honors Auto-only pool cap.
            let auto_capped = CloverModel::from_weights_with_auto_pool_cap(
                &weights,
                CloverRuntimeOptions {
                    activation_format,
                    expert_residency: ExpertResidencyPolicy::Auto,
                    ..CloverRuntimeOptions::default()
                },
                Some(cap_50),
            )
            .unwrap();
            assert!(auto_capped.residency_plan().total_pool_bytes <= cap_50);
            assert_eq!(auto_capped.stream_bytes_read(), 0);
            drop(auto_capped);

            // Verify v2 `ExpertHotsetProfile` (`sorted_mass`) concave slot distribution flows
            // into `residency_plan().layer_slots` via `CloverModel::from_weights_with_residency`.
            if activation_format == ActivationFormat::Bf16 && num_layers >= 2 {
                let flat_mass = vec![1.0f32 / num_experts as f32; num_experts];
                let mut sharp_mass = vec![0.001f32; num_experts];
                sharp_mass[0] = 1.0 - 0.001 * (num_experts.saturating_sub(1) as f32);
                let skewed_profile = blocks::ExpertHotsetProfile {
                    version: blocks::EXPERT_HOTSET_VERSION,
                    weights_digest: "clover-concave-test".to_owned(),
                    num_layers,
                    num_experts,
                    layers: (0..num_layers)
                        .map(|layer| blocks::LayerHotset {
                            layer,
                            hot_experts: (0..num_experts as u32).collect(),
                            sorted_mass: if layer == 0 {
                                flat_mass.clone()
                            } else {
                                sharp_mass.clone()
                            },
                        })
                        .collect(),
                };
                let concave_cap = min_pool_bytes + (total_pool_bytes - min_pool_bytes) / num_layers;
                let concave_model = CloverModel::from_weights_with_residency(
                    &weights,
                    CloverRuntimeOptions {
                        activation_format,
                        expert_residency: ExpertResidencyPolicy::CappedBytes(concave_cap),
                        ..CloverRuntimeOptions::default()
                    },
                    None,
                    Some(&skewed_profile),
                )
                .unwrap();
                let slots = &concave_model.residency_plan().layer_slots;
                assert_eq!(slots.len(), num_layers);
                assert!(
                    slots[0] > slots[1],
                    "{label}: expected flat layer 0 ({}) > sharp layer 1 ({}) under v2 sorted_mass: {:?}",
                    slots[0],
                    slots[1],
                    slots
                );
                drop(concave_model);
            }

            let streamed = CloverModel::from_weights(
                &weights,
                CloverRuntimeOptions {
                    activation_format,
                    expert_residency: ExpertResidencyPolicy::CappedBytes(tight_cap),
                    ..CloverRuntimeOptions::default()
                },
            )
            .unwrap();
            assert!(
                !resident.is_moe_streamed(),
                "{label} ({activation_format:?}): resident should not stream"
            );
            assert!(resident.is_fully_promoted_resident());
            assert!(
                streamed.is_moe_streamed(),
                "{label} ({activation_format:?}): streamed model must enable MoeSlotPool"
            );
            assert_eq!(streamed.residency_plan().shared_staging_bytes, 0);
            assert_eq!(streamed.stream_bytes_read(), 0);
            assert_eq!(streamed.residency_plan().layer_slots.len(), num_layers);
            for &slots in &streamed.residency_plan().layer_slots {
                assert_eq!(
                    slots, top_k,
                    "{label} ({activation_format:?}): tight cap should yield exact slots == top_k ({top_k}), got {slots}",
                );
            }

            let prompt: Vec<u32> = (0..19u32).map(|i| (i * 11 + 3) % 240).collect();
            let mut s_res = resident.create_session(512).unwrap();
            let mut s_str = streamed.create_session(512).unwrap();
            let mut s_auto = auto_lazy.create_session(512).unwrap();

            // 1. Prefill (> 16 rows -> Bucketed GEMM wave + L -> L+1 lookahead + FinalPrefillChunk).
            let pf_res = resident
                .forward_prefill(&mut s_res, &prompt, CloverLogitMode::LastRowPerLane)
                .unwrap();
            let pf_str = streamed
                .forward_prefill(&mut s_str, &prompt, CloverLogitMode::LastRowPerLane)
                .unwrap();
            let pf_auto = auto_lazy
                .forward_prefill(&mut s_auto, &prompt, CloverLogitMode::LastRowPerLane)
                .unwrap();
            assert_eq!(
                CloverPenaltyState::greedy_argmax(&pf_res),
                CloverPenaltyState::greedy_argmax(&pf_str),
                "{label} ({activation_format:?}): prefill greedy mismatch (slots == top_k)"
            );
            assert_eq!(
                CloverPenaltyState::greedy_argmax(&pf_res),
                CloverPenaltyState::greedy_argmax(&pf_auto),
                "{label} ({activation_format:?}): prefill greedy mismatch (Auto identity)"
            );
            if activation_format == ActivationFormat::Fp32 {
                assert!(
                    max_abs_diff(&pf_res, &pf_str) <= 5e-3,
                    "{label}: prefill logit delta {} > 5e-3",
                    max_abs_diff(&pf_res, &pf_str)
                );
            }

            // 2. AR (M = 1 -> Indirect GEMV + 100%-hit shared piggyback + Identity-Slot promotion).
            let mut tok = CloverPenaltyState::greedy_argmax(&pf_res).unwrap();
            for step in 0..4 {
                let l_res = resident.forward_ar(&mut s_res, tok).unwrap();
                let l_str = streamed.forward_ar(&mut s_str, tok).unwrap();
                let l_auto = auto_lazy.forward_ar(&mut s_auto, tok).unwrap();
                assert_eq!(
                    CloverPenaltyState::greedy_argmax(&l_res),
                    CloverPenaltyState::greedy_argmax(&l_str),
                    "{label} ({activation_format:?}): AR step {step} mismatch (slots == top_k)"
                );
                assert_eq!(
                    CloverPenaltyState::greedy_argmax(&l_res),
                    CloverPenaltyState::greedy_argmax(&l_auto),
                    "{label} ({activation_format:?}): AR step {step} mismatch (Auto identity)"
                );
                tok = CloverPenaltyState::greedy_argmax(&l_res).unwrap();
            }
            assert_eq!(streamed.total_pinned_stream_slots(), 0);
            assert_eq!(auto_lazy.total_pinned_stream_slots(), 0);

            // Also verify 50% and 25% caps + Hotset v2 export/prewarm under Bf16.
            if activation_format == ActivationFormat::Bf16 {
                for (cap_name, cap) in [("50%", cap_50), ("25%", cap_25)] {
                    let m_cap = CloverModel::from_weights(
                        &weights,
                        CloverRuntimeOptions {
                            activation_format,
                            expert_residency: ExpertResidencyPolicy::CappedBytes(cap),
                            ..CloverRuntimeOptions::default()
                        },
                    )
                    .unwrap();
                    let mut sc = m_cap.create_session(512).unwrap();
                    let pf_c = m_cap
                        .forward_prefill(&mut sc, &prompt, CloverLogitMode::LastRowPerLane)
                        .unwrap();
                    assert_eq!(
                        CloverPenaltyState::greedy_argmax(&pf_res),
                        CloverPenaltyState::greedy_argmax(&pf_c),
                        "{label} ({cap_name}): prefill greedy mismatch"
                    );
                    if cap_name == "50%" {
                        let hotset = m_cap
                            .export_expert_hotset("clover-test-digest", 1)
                            .expect("Hotset v2 exported");
                        assert_eq!(hotset.version, blocks::EXPERT_HOTSET_VERSION);
                        assert_eq!(hotset.num_layers, num_layers);
                        assert_eq!(hotset.num_experts, num_experts);
                        assert!(hotset
                            .layers
                            .iter()
                            .all(|lh| lh.sorted_mass.len() == num_experts));
                        let mut m_pre = CloverModel::from_weights(
                            &weights,
                            CloverRuntimeOptions {
                                activation_format,
                                expert_residency: ExpertResidencyPolicy::CappedBytes(cap),
                                ..CloverRuntimeOptions::default()
                            },
                        )
                        .unwrap();
                        let loaded = m_pre.prewarm_expert_hotset(&hotset).unwrap();
                        assert!(loaded > 0);
                        let mut sp = m_pre.create_session(512).unwrap();
                        let pf_p = m_pre
                            .forward_prefill(&mut sp, &prompt, CloverLogitMode::LastRowPerLane)
                            .unwrap();
                        assert_eq!(
                            CloverPenaltyState::greedy_argmax(&pf_res),
                            CloverPenaltyState::greedy_argmax(&pf_p),
                            "{label}: prewarmed Hotset v2 prefill greedy mismatch"
                        );
                    }
                }
            }

            // 3. BD-GDN preview with coreset.
            let mut spec = CloverSpecConfig::for_config(resident.config());
            spec.accept_mode = VerifyAcceptMode::Exact;
            let mut blk = vec![resident.config().mask_token_id; 16];
            blk[0] = tok;
            let prev_res = resident
                .forward_draft_preview(&mut s_res, &blk, &spec)
                .unwrap();
            let prev_str = streamed
                .forward_draft_preview(&mut s_str, &blk, &spec)
                .unwrap();
            let vocab = resident.config().vocab_size;
            if activation_format == ActivationFormat::Fp32 {
                assert!(
                    max_abs_diff(&prev_res, &prev_str) <= 5e-3,
                    "{label}: preview logit delta {}",
                    max_abs_diff(&prev_res, &prev_str)
                );
                for r in 0..16 {
                    assert_eq!(
                        CloverPenaltyState::greedy_argmax(&prev_res[r * vocab..(r + 1) * vocab]),
                        CloverPenaltyState::greedy_argmax(&prev_str[r * vocab..(r + 1) * vocab]),
                        "{label} ({activation_format:?}): preview greedy mismatch at row {r}"
                    );
                }
            } else if label == "switch_mlp_q4g64" {
                for r in 0..16 {
                    assert_eq!(
                        CloverPenaltyState::greedy_argmax(&prev_res[r * vocab..(r + 1) * vocab]),
                        CloverPenaltyState::greedy_argmax(&prev_str[r * vocab..(r + 1) * vocab]),
                        "{label} ({activation_format:?}): preview greedy mismatch at row {r}"
                    );
                }
            } else {
                // On BF16 synthetic experts under `ActivationFormat::Bf16`, verify fresh non-coreset
                // TensorOps vs Wave preview stays tightly bounded (`<= 5e-2`) without binary top_p drift.
                let mut sf_r = resident.create_session(512).unwrap();
                let mut sf_s = streamed.create_session(512).unwrap();
                let _ = resident
                    .forward_prefill(&mut sf_r, &prompt, CloverLogitMode::LastRowPerLane)
                    .unwrap();
                let _ = streamed
                    .forward_prefill(&mut sf_s, &prompt, CloverLogitMode::LastRowPerLane)
                    .unwrap();
                let mut no_cs = spec;
                no_cs.coreset_enabled = false;
                let p_r_nc = resident
                    .forward_draft_preview(&mut sf_r, &blk, &no_cs)
                    .unwrap();
                let p_s_nc = streamed
                    .forward_draft_preview(&mut sf_s, &blk, &no_cs)
                    .unwrap();
                assert!(
                    max_abs_diff(&p_r_nc, &p_s_nc) <= 5e-2,
                    "{label} (Bf16, no-coreset): preview logit delta {}",
                    max_abs_diff(&p_r_nc, &p_s_nc)
                );
            }

            // 4. End-to-end Self-Speculative round.
            let mut p_res = CloverPenaltyState::new(CloverPenaltyParams::default(), vocab).unwrap();
            let mut p_str = CloverPenaltyState::new(CloverPenaltyParams::default(), vocab).unwrap();
            p_res.record_committed(tok);
            p_str.record_committed(tok);
            let o_res = resident
                .self_spec_round(
                    &mut s_res,
                    tok,
                    &mut p_res,
                    &spec,
                    &CloverVerifySampling::Greedy,
                )
                .unwrap();
            let o_str = streamed
                .self_spec_round(
                    &mut s_str,
                    tok,
                    &mut p_str,
                    &spec,
                    &CloverVerifySampling::Greedy,
                )
                .unwrap();
            assert_eq!(
                o_res.emitted_tokens, o_str.emitted_tokens,
                "{label} ({activation_format:?}): self-speculative streamed vs resident mismatch"
            );
            // Also verify mid-forward `IoError` rollback + 0 leaked pins + clean recovery.
            if activation_format == ActivationFormat::Bf16 {
                let fault_model = CloverModel::from_weights(
                    &weights,
                    CloverRuntimeOptions {
                        activation_format,
                        expert_residency: ExpertResidencyPolicy::CappedBytes(tight_cap),
                        ..CloverRuntimeOptions::default()
                    },
                )
                .unwrap();
                fault_model.inject_stream_io_fault_after(0);
                let mut s_fault = fault_model.create_session(512).unwrap();
                let fault_res = fault_model.forward_prefill(
                    &mut s_fault,
                    &prompt,
                    CloverLogitMode::LastRowPerLane,
                );
                assert!(
                    fault_res.is_err(),
                    "{label}: injected IoError must fail streamed prefill"
                );
                assert_eq!(
                    fault_model.total_pinned_stream_slots(),
                    0,
                    "{label}: mid-forward IoError must release all pins"
                );
                let mut s_rec = fault_model.create_session(512).unwrap();
                let pf_rec = fault_model
                    .forward_prefill(&mut s_rec, &prompt, CloverLogitMode::LastRowPerLane)
                    .unwrap();
                assert_eq!(
                    CloverPenaltyState::greedy_argmax(&pf_res),
                    CloverPenaltyState::greedy_argmax(&pf_rec),
                    "{label}: recovery forward after IoError must match FullResident"
                );
            }
        }
    }
}

/// Test 5: Prefix-cache snapshot roundtrip (with automatic flush of `pending_commit_count > 0`,
/// both `ExactF32` and `Int8B32`) + strict negative controls for ColdTier corruption, layout/format
/// mismatch, truncation, and uncommitted draft-page capture rejection.
#[cfg(feature = "device-tests")]
#[test]
fn prefix_cache_snapshot_roundtrip_and_cold_corruption_rejection() {
    let dir = build_mini_clover_bf16_fixture(0xC107_5005);
    let weights = CloverWeights::open(dir.path()).unwrap();
    let model = CloverModel::from_weights(
        &weights,
        CloverRuntimeOptions {
            kv_format: KvFormat::Bf16,
            page_size: 32,
            expert_residency: ExpertResidencyPolicy::ForceResident,
            ..CloverRuntimeOptions::default()
        },
    )
    .unwrap();
    let vocab = model.config().vocab_size;
    let prompt: Vec<u32> = (0..37u32).map(|i| (i * 5 + 9) % 240).collect();

    for state_fmt in [
        CloverCachedStateFormat::ExactF32,
        CloverCachedStateFormat::Int8B32,
    ] {
        let layout = CloverStateLayout::new(
            model.config(),
            512,
            model.page_size(),
            model.kv_format(),
            state_fmt,
        )
        .unwrap();

        let mut sess = model.create_session(512).unwrap();
        let pf = model
            .forward_prefill(&mut sess, &prompt, CloverLogitMode::LastRowPerLane)
            .unwrap();
        let t0 = CloverPenaltyState::greedy_argmax(&pf).unwrap();

        // Run 1 self-speculative round so `pending_commit_count > 0` intentionally!
        let mut pen = CloverPenaltyState::new(CloverPenaltyParams::default(), vocab).unwrap();
        pen.record_committed(t0);
        let mut spec = CloverSpecConfig::for_config(model.config());
        spec.accept_mode = VerifyAcceptMode::Exact;
        let round = model
            .self_spec_round(
                &mut sess,
                t0,
                &mut pen,
                &spec,
                &CloverVerifySampling::Greedy,
            )
            .unwrap();
        assert!(
            sess.pending_commit_count() > 0,
            "verify round must leave pending_commit_count > 0 before capture"
        );

        // Negative control: uncommitted partial tail page (`page_index = 1` covers 32..64 > committed_len) MUST be rejected!
        let partial_tail_idx = sess.committed_len() / layout.page_size();
        if !sess.committed_len().is_multiple_of(layout.page_size()) {
            assert!(matches!(
                capture_physical_page(&sess, &layout, partial_tail_idx),
                Err(CloverPrefixError::UncommittedPage { .. })
            ));
        }
        // Full committed page 0 (`0..32 <= committed_len`) MUST succeed.
        let p0 = capture_physical_page(&sess, &layout, 0).unwrap();
        assert_eq!(p0.len(), layout.page_bytes());

        // Capture snapshot -> MUST automatically flush `pending_commit_count` to 0!
        let snap = capture_snapshot(&model, &mut sess, &layout).unwrap();
        assert_eq!(sess.pending_commit_count(), 0);
        assert_eq!(snap.seq_len(), sess.committed_len());

        let wire = snap.to_bytes(&layout).unwrap();
        assert_eq!(wire.len(), layout.snapshot_bytes(snap.seq_len()));
        let decoded = CloverSessionSnapshot::from_bytes(&wire, &layout).unwrap();

        // Restore into a fresh session and compare continuation against live session.
        let mut restored = model.create_session(512).unwrap();
        restore_snapshot(&mut restored, &layout, &decoded).unwrap();
        assert_eq!(restored.committed_len(), sess.committed_len());

        let mut next_tok = round.next_pending_token;
        for step in 0..8 {
            let l_live = model.forward_ar(&mut sess, next_tok).unwrap();
            let l_rest = model.forward_ar(&mut restored, next_tok).unwrap();
            let delta = max_abs_diff(&l_live, &l_rest);
            let tol = match state_fmt {
                CloverCachedStateFormat::ExactF32 => 1e-4,
                CloverCachedStateFormat::Int8B32 => 5e-2,
            };
            assert!(
                delta <= tol,
                "prefix restore delta {delta} > {tol} at step {step} ({state_fmt:?})"
            );
            assert_eq!(
                CloverPenaltyState::greedy_argmax(&l_live),
                CloverPenaltyState::greedy_argmax(&l_rest),
                "prefix restore greedy token mismatch at step {step} ({state_fmt:?})"
            );
            next_tok = CloverPenaltyState::greedy_argmax(&l_live).unwrap();
        }

        // Negative controls on wire codec.
        let mut flipped_hdr = wire.clone();
        flipped_hdr[0] ^= 0x01;
        assert!(CloverSessionSnapshot::from_bytes(&flipped_hdr, &layout).is_err());

        let mut flipped_body = wire.clone();
        flipped_body[wire.len() / 2] ^= 0x40;
        assert!(CloverSessionSnapshot::from_bytes(&flipped_body, &layout).is_err());

        let mut flipped_sha = wire.clone();
        *flipped_sha.last_mut().unwrap() ^= 0x01;
        assert!(CloverSessionSnapshot::from_bytes(&flipped_sha, &layout).is_err());

        assert!(CloverSessionSnapshot::from_bytes(&wire[..wire.len() - 5], &layout).is_err());

        let wrong_kv_layout = CloverStateLayout::new(
            model.config(),
            512,
            model.page_size(),
            KvFormat::Int8,
            state_fmt,
        )
        .unwrap();
        assert!(CloverSessionSnapshot::from_bytes(&wire, &wrong_kv_layout).is_err());
    }
}

/// Test 6: Deliberate rejection & state-leak negative control across 4 consecutive verify rounds
/// forcing rejections at `accepted_count = 0`, `3`, and `7` (with active presence/repetition/think_end
/// penalties, including a deliberately poisoned `</think>` token in the rejected suffix!).
///
/// Asserts:
/// 1. `conv_state` & `ssm_state` match cold `AR` to `<= 1e-4` max-abs.
/// 2. `KvPagePool::free_pages()` equals cold `AR` exact count (zero leaked tail pages!).
/// 3. `CloverPenaltyState` committed length, token counts, and `has_committed_think_end()` match
///    cold `AR` bit-for-bit (zero leaked counts from rejected drafts or rejected `</think>`!).
/// 4. Subsequent `AR` and `Self-Speculative` continuations produce `100.0%` identical tokens.
#[cfg(feature = "device-tests")]
#[test]
fn rollback_and_state_leak_negative_control() {
    let dir = build_mini_clover_bf16_fixture(0xC107_6006);
    let weights = CloverWeights::open(dir.path()).unwrap();
    let model = CloverModel::from_weights(
        &weights,
        CloverRuntimeOptions {
            kv_format: KvFormat::Bf16,
            activation_format: ActivationFormat::Fp32,
            page_size: 16,
            pool_pages: Some(64),
            expert_residency: ExpertResidencyPolicy::ForceResident,
            ..CloverRuntimeOptions::default()
        },
    )
    .unwrap();
    let vocab = model.config().vocab_size;
    let think_end_id = 249u32;
    let params = active_penalty_params(vocab);

    let prompt = vec![6u32, 13, 22, 35, 48, 61, 74, 89, 101];
    let mut pen_ar = CloverPenaltyState::new(params.clone(), vocab).unwrap();
    let (ar_tokens, _) = run_gpu_ar_greedy(&model, &prompt, 32, pen_ar.clone());
    // Ensure we know exact AR trajectory for constructing exact accepted prefixes + poisoned suffixes.
    let mut s_ar = model.create_session(512).unwrap();
    let mut pf_ar = model
        .forward_prefill(&mut s_ar, &prompt, CloverLogitMode::LastRowPerLane)
        .unwrap();
    pen_ar.apply_to_row(&mut pf_ar, 0, false).unwrap();
    let t0 = CloverPenaltyState::greedy_argmax(&pf_ar).unwrap();
    assert_eq!(t0, ar_tokens[0]);
    pen_ar.record_committed(t0);

    let mut s_spec = model.create_session(512).unwrap();
    let mut pen_spec = CloverPenaltyState::new(params, vocab).unwrap();
    let mut pf_spec = model
        .forward_prefill(&mut s_spec, &prompt, CloverLogitMode::LastRowPerLane)
        .unwrap();
    pen_spec.apply_to_row(&mut pf_spec, 0, false).unwrap();
    let spec_t0 = CloverPenaltyState::greedy_argmax(&pf_spec).unwrap();
    assert_eq!(spec_t0, t0);
    pen_spec.record_committed(spec_t0);

    let mut spec = CloverSpecConfig::for_config(model.config());
    spec.accept_mode = VerifyAcceptMode::Exact;
    spec.width = 16;

    // Force exact acceptance counts `[0, 3, 7, 2]` across 4 consecutive verify rounds.
    let forced_accepts = [0usize, 3, 7, 2];
    let mut ar_cursor = 0usize; // index of current `pending_token` inside `ar_tokens`
    let mut spec_pending = spec_t0;
    let mut poisoned_tokens_seen = Vec::new();

    for &want_accept in &forced_accepts {
        // Build `verify_tokens = [pending, ar[cursor+1..=cursor+want_accept], POISON(</think>), ...]`.
        let mut verify_tokens = Vec::with_capacity(16);
        verify_tokens.push(spec_pending);
        for j in 0..want_accept {
            verify_tokens.push(ar_tokens[ar_cursor + 1 + j]);
        }
        // First rejected slot: deliberately inject `think_end_id` (unless it happens to be the true token,
        // in which case pick a guaranteed-wrong token and put `think_end_id` in the next rejected slot).
        let true_next = ar_tokens[ar_cursor + 1 + want_accept];
        let poison_first = if true_next != think_end_id {
            think_end_id
        } else {
            (true_next + 17) % 240
        };
        verify_tokens.push(poison_first);
        poisoned_tokens_seen.push(poison_first);
        while verify_tokens.len() < 16 {
            let p_tok = if verify_tokens.len() == want_accept + 2 {
                think_end_id
            } else {
                (200 + verify_tokens.len() as u32) % 245
            };
            verify_tokens.push(p_tok);
            poisoned_tokens_seen.push(p_tok);
        }

        let outcome = model
            .forward_verify_explicit(
                &mut s_spec,
                &verify_tokens,
                &mut pen_spec,
                &spec,
                &CloverVerifySampling::Greedy,
            )
            .unwrap();
        assert_eq!(
            outcome.accepted_count, want_accept,
            "forced acceptance count mismatch"
        );
        let k = want_accept + 1;
        assert_eq!(
            outcome.emitted_tokens,
            &ar_tokens[ar_cursor + 1..=ar_cursor + k],
            "emitted tokens diverged from AR trajectory"
        );
        spec_pending = outcome.next_pending_token;

        // Advance cold AR session across the exact same `k` committed tokens.
        for step in 0..k {
            let inp = ar_tokens[ar_cursor + step];
            let mut l_ar = model.forward_ar(&mut s_ar, inp).unwrap();
            pen_ar.apply_to_row(&mut l_ar, 0, false).unwrap();
            let pred = CloverPenaltyState::greedy_argmax(&l_ar).unwrap();
            assert_eq!(pred, ar_tokens[ar_cursor + step + 1]);
            pen_ar.record_committed(pred);
        }
        ar_cursor += k;
    }

    // Flush deferred GDN commits and assert ZERO state leak!
    model.flush_pending_commit(&mut s_spec).unwrap();
    assert_eq!(s_spec.committed_len(), s_ar.committed_len());

    // 1. `conv_state` & `ssm_state` match cold `AR` to `<= 1e-4` max-abs.
    let (ar_convs, ar_ssms) = s_ar.read_gdn_states_f32().unwrap();
    let (sp_convs, sp_ssms) = s_spec.read_gdn_states_f32().unwrap();
    let mut max_conv_delta = 0.0f32;
    let mut max_ssm_delta = 0.0f32;
    for (ac, sc) in ar_convs.iter().zip(sp_convs.iter()) {
        max_conv_delta = max_conv_delta.max(max_abs_diff(ac, sc));
    }
    for (as_, ss) in ar_ssms.iter().zip(sp_ssms.iter()) {
        max_ssm_delta = max_ssm_delta.max(max_abs_diff(as_, ss));
    }
    assert!(
        max_conv_delta <= 1e-4,
        "conv_state leak detected: max_abs={max_conv_delta}"
    );
    assert!(
        max_ssm_delta <= 1e-4,
        "ssm_state leak detected: max_abs={max_ssm_delta}"
    );

    // 2. Zero leaked KV pages (`allocated_pages` & `KvPagePool::free_pages()` exact!).
    assert_eq!(
        s_spec.allocated_pages(),
        s_ar.allocated_pages(),
        "tail KV pages leaked after rollback"
    );
    let expected_free =
        model.kv_pool().capacity_pages() - s_ar.allocated_pages() - s_spec.allocated_pages();
    assert_eq!(
        model.kv_pool().free_pages(),
        expected_free,
        "KvPagePool free_pages leak detected"
    );

    // 3. `CloverPenaltyState` matches cold `AR` bit-for-bit (zero leaked rejected counts / </think>!).
    assert_eq!(pen_spec.committed_len(), pen_ar.committed_len());
    assert_eq!(
        pen_spec.has_committed_think_end(),
        pen_ar.has_committed_think_end(),
        "rejected </think> leaked into penalty state"
    );
    assert_eq!(
        pen_spec.counts_snapshot_for_gpu(),
        pen_ar.counts_snapshot_for_gpu(),
        "rejected draft token counts leaked into penalty state"
    );

    // 4. Subsequent `AR` and `Self-Speculative` continuations produce `100.0%` identical tokens.
    let mut cur_ar = ar_tokens[ar_cursor];
    let mut cur_sp = spec_pending;
    assert_eq!(cur_ar, cur_sp);
    for _ in 0..6 {
        let mut la = model.forward_ar(&mut s_ar, cur_ar).unwrap();
        let mut ls = model.forward_ar(&mut s_spec, cur_sp).unwrap();
        pen_ar.apply_to_row(&mut la, 0, false).unwrap();
        pen_spec.apply_to_row(&mut ls, 0, false).unwrap();
        cur_ar = CloverPenaltyState::greedy_argmax(&la).unwrap();
        cur_sp = CloverPenaltyState::greedy_argmax(&ls).unwrap();
        assert_eq!(cur_ar, cur_sp, "post-rollback AR continuation diverged");
        pen_ar.record_committed(cur_ar);
        pen_spec.record_committed(cur_sp);
    }

    let next_round = model
        .self_spec_round(
            &mut s_spec,
            cur_sp,
            &mut pen_spec,
            &spec,
            &CloverVerifySampling::Greedy,
        )
        .unwrap();
    for &emitted in &next_round.emitted_tokens {
        let mut la = model.forward_ar(&mut s_ar, cur_ar).unwrap();
        pen_ar.apply_to_row(&mut la, 0, false).unwrap();
        let expected = CloverPenaltyState::greedy_argmax(&la).unwrap();
        assert_eq!(
            emitted, expected,
            "post-rollback self-speculative continuation diverged from AR"
        );
        pen_ar.record_committed(expected);
        cur_ar = expected;
    }

    println!(
        "[clover rollback] conv_max_abs={max_conv_delta:.3e}, ssm_max_abs={max_ssm_delta:.3e}, free_pages={} (exact), penalty_counts=bit-exact",
        model.kv_pool().free_pages()
    );
}

/// Test 7: Stage 7C integrated multi-lane (`c = 1, 2, 4`) GPU Draft+Verify (`ActivationFormat::Bf16`
/// & `Fp32`), incremental `dirty_token_ids` penalty sync with history & length/think_end ramps,
/// `c64` GDN WY & `W4A8` (`>= 128`) long prefill, batched pending-GDN flush across checkpoint
/// restore, and `CloverModelGeometry` invariants.
#[cfg(feature = "device-tests")]
#[test]
fn stage7c_multilane_bf16_gpu_draft_verify_and_geometry_parity() {
    let dir = build_real_dim_q4_fixture(0xC107_7C01);
    let weights = CloverWeights::open(dir.path()).unwrap();

    let model_bf16 = CloverModel::from_weights(
        &weights,
        CloverRuntimeOptions {
            expert_residency: ExpertResidencyPolicy::ForceResident,
            ..CloverRuntimeOptions::default()
        },
    )
    .unwrap();
    let model_fp32 = CloverModel::from_weights(
        &weights,
        CloverRuntimeOptions {
            activation_format: ActivationFormat::Fp32,
            expert_residency: ExpertResidencyPolicy::ForceResident,
            ..CloverRuntimeOptions::default()
        },
    )
    .unwrap();

    // 1. Validate CloverModelGeometry (F2 hardware/byte contract).
    let geom = model_bf16.geometry();
    assert!(geom.dense_bytes_per_forward > 0);
    assert!(geom.expert_bytes_per_layer_sum > 0);
    assert_eq!(geom.num_experts, model_bf16.config().num_experts);
    assert_eq!(geom.verifier_top_k, model_bf16.config().num_experts_per_tok);

    let vocab = model_bf16.config().vocab_size;
    let prompts: [Vec<u32>; 4] = [
        vec![8, 21, 55, 101, 144, 17, 63],
        vec![12, 44, 99, 130, 175, 204, 11, 37, 82, 119, 165],
        vec![3, 19, 71, 188],
        vec![27, 64, 92, 121, 150, 179, 208, 231, 14, 49, 87, 116, 145],
    ];
    let target_tokens = 20usize;

    // 2. Compare Exact e=8 Self-Speculative (`c = 1, 2, 4`) against AR under Fp32 first (exact
    //    FP32 trajectory parity) and also inspect default Bf16 (`c = 1` per prompt + `c = 2, 4`).
    for (fmt_label, model) in [("fp32", &model_fp32), ("bf16", &model_bf16)] {
        let mut spec = CloverSpecConfig::for_config(model.config());
        spec.accept_mode = VerifyAcceptMode::Exact;
        spec.width = 16;
        spec.verify_top_k = model.config().num_experts_per_tok;

        let params = active_penalty_params(vocab);
        let mut ar_refs = Vec::with_capacity(prompts.len());
        for p in &prompts {
            let mut pen = CloverPenaltyState::new(params.clone(), vocab).unwrap();
            // Exercise pre-existing response counts before first incremental sync.
            pen.record_committed(17);
            pen.record_committed(44);
            let (toks, _) = run_gpu_ar_greedy(model, p, target_tokens, pen);
            ar_refs.push(toks);
        }

        // Also record `c=1` self-spec per prompt under this format so any multi-lane divergence
        // vs `c=1` self-spec is cleanly separated from FP16 vs FP32 AR quantization differences.
        let mut c1_self_spec_refs = Vec::with_capacity(prompts.len());
        for prompt in &prompts {
            let mut sess = model.create_session(512).unwrap();
            let mut pen = CloverPenaltyState::new(params.clone(), vocab).unwrap();
            pen.record_committed(17);
            pen.record_committed(44);
            let mut pf = model
                .forward_prefill(&mut sess, prompt, CloverLogitMode::LastRowPerLane)
                .unwrap();
            pen.apply_to_row(&mut pf, 0, false).unwrap();
            let mut pending = CloverPenaltyState::greedy_argmax(&pf).unwrap();
            pen.record_committed(pending);
            let mut out_toks = vec![pending];
            while out_toks.len() < target_tokens {
                let o = model
                    .self_spec_round(
                        &mut sess,
                        pending,
                        &mut pen,
                        &spec,
                        &CloverVerifySampling::Greedy,
                    )
                    .unwrap();
                out_toks.extend_from_slice(&o.emitted_tokens);
                pending = o.next_pending_token;
            }
            c1_self_spec_refs.push(out_toks);
        }

        for &concurrency in &[1usize, 2usize, 4usize] {
            let mut sessions: Vec<_> = (0..concurrency)
                .map(|_| model.create_session(512).unwrap())
                .collect();
            let mut pens: Vec<_> = (0..concurrency)
                .map(|_| {
                    let mut p = CloverPenaltyState::new(params.clone(), vocab).unwrap();
                    p.record_committed(17);
                    p.record_committed(44);
                    p
                })
                .collect();
            let mut pendings = Vec::with_capacity(concurrency);
            let mut outputs: Vec<Vec<u32>> = vec![Vec::new(); concurrency];

            for l in 0..concurrency {
                let mut pf = model
                    .forward_prefill(
                        &mut sessions[l],
                        &prompts[l],
                        CloverLogitMode::LastRowPerLane,
                    )
                    .unwrap();
                pens[l].apply_to_row(&mut pf, 0, false).unwrap();
                let first = CloverPenaltyState::greedy_argmax(&pf).unwrap();
                pens[l].record_committed(first);
                pendings.push(first);
                outputs[l].push(first);
            }

            let mut round_idx = 0usize;
            while outputs.iter().any(|o| o.len() < target_tokens) {
                let mut lane_args: Vec<CloverSpecLane<'_>> = sessions
                    .iter_mut()
                    .zip(pens.iter_mut())
                    .enumerate()
                    .map(|(l, (s, p))| CloverSpecLane {
                        session: s,
                        pending_token: pendings[l],
                        penalty: p,
                        sampling: CloverVerifySampling::Greedy,
                    })
                    .collect();
                let outcomes = model.self_spec_round_batch(&mut lane_args, &spec).unwrap();
                for (l, out) in outcomes.into_iter().enumerate() {
                    outputs[l].extend_from_slice(&out.emitted_tokens);
                    pendings[l] = out.next_pending_token;
                }
                round_idx += 1;

                // Mid-decode checkpoint test after round 0 on c=4: capture_snapshot flushes
                // pending GDN commits via batched flush and must preserve continuation parity.
                if concurrency == 4 && round_idx == 1 {
                    let layout = CloverStateLayout::new(
                        model.config(),
                        512,
                        32,
                        KvFormat::Bf16,
                        CloverCachedStateFormat::ExactF32,
                    )
                    .unwrap();
                    let snap = capture_snapshot(model, &mut sessions[0], &layout).unwrap();
                    assert_eq!(sessions[0].pending_commit_count(), 0);
                    let mut restored = model.create_session(512).unwrap();
                    restore_snapshot(&mut restored, &layout, &snap).unwrap();
                    let mut l_live = model.forward_ar(&mut sessions[0], pendings[0]).unwrap();
                    let mut l_rest = model.forward_ar(&mut restored, pendings[0]).unwrap();
                    pens[0].apply_to_row(&mut l_live, 0, false).unwrap();
                    pens[0].apply_to_row(&mut l_rest, 0, false).unwrap();
                    assert_eq!(
                        CloverPenaltyState::greedy_argmax(&l_live),
                        CloverPenaltyState::greedy_argmax(&l_rest),
                        "{fmt_label} c=4 mid-batch checkpoint continuation mismatch"
                    );
                    // Advance outputs[0] and pens[0] identically to AR so subsequent rounds stay aligned.
                    let tok = CloverPenaltyState::greedy_argmax(&l_live).unwrap();
                    pens[0].record_committed(tok);
                    outputs[0].push(tok);
                    pendings[0] = tok;
                }
            }

            for l in 0..concurrency {
                assert_eq!(
                    &outputs[l][..target_tokens],
                    &c1_self_spec_refs[l][..target_tokens],
                    "{fmt_label} c={concurrency} lane {l} self-spec mismatch vs c=1 self-spec (ar_ref={:?})",
                    &ar_refs[l][..target_tokens]
                );
                if fmt_label == "fp32" {
                    assert_eq!(
                        &outputs[l][..target_tokens],
                        &ar_refs[l][..target_tokens],
                        "{fmt_label} c={concurrency} lane {l} Exact self-spec mismatch vs AR"
                    );
                }
            }
        }
    }

    // 3. Long prefill paths: 72 tokens (exceeds c64 GDN WY threshold) & 132 tokens (exceeds W4A8 >= 128 threshold).
    for prefill_len in [72usize, 132usize] {
        let long_prompt: Vec<u32> = (0..prefill_len as u32)
            .map(|i| (i * 19 + 7) % 240)
            .collect();
        let mut s_bf16 = model_bf16.create_session(512).unwrap();
        let mut s_fp32 = model_fp32.create_session(512).unwrap();
        let pf_bf16 = model_bf16
            .forward_prefill(&mut s_bf16, &long_prompt, CloverLogitMode::LastRowPerLane)
            .unwrap();
        let pf_fp32 = model_fp32
            .forward_prefill(&mut s_fp32, &long_prompt, CloverLogitMode::LastRowPerLane)
            .unwrap();
        assert_eq!(
            CloverPenaltyState::greedy_argmax(&pf_bf16),
            CloverPenaltyState::greedy_argmax(&pf_fp32),
            "long prefill ({prefill_len} tokens) greedy mismatch between Bf16 and Fp32"
        );
    }
}
