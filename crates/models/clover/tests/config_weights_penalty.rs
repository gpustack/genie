#![forbid(unsafe_code)]

use std::fs;
use std::path::Path;

use blocks::ExpertResidencyPolicy;
use clover::{
    bf16_to_f32, dequantize_affine_row_f32, f32_to_bf16_rne, is_clover_directory,
    CloverConfigError, CloverGenerationConfig, CloverLayerType, CloverLoadOptions, CloverMoeConfig,
    CloverMoeExpertLayout, CloverPenaltyParams, CloverPenaltyState, CloverWeights, Dtype,
    GateUpSplitMode, LinearFormat, NormWeightCentering, QuantBits,
};
use tempfile::TempDir;

#[cfg(feature = "device-tests")]
use clover::{GpuLinearWeight, SCALE_BUFFER_ALIGNMENT, WEIGHT_BUFFER_ALIGNMENT};
#[cfg(feature = "device-tests")]
use metal::nn::Device;

struct RawTensor {
    name: String,
    dtype: &'static str,
    shape: Vec<usize>,
    bytes: Vec<u8>,
}

fn raw_tensor(name: &str, dtype: &'static str, shape: Vec<usize>, bytes: Vec<u8>) -> RawTensor {
    RawTensor {
        name: name.to_owned(),
        dtype,
        shape,
        bytes,
    }
}

fn bf16_bytes(vals: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 2);
    for &v in vals {
        out.extend_from_slice(&f32_to_bf16_rne(v).to_le_bytes());
    }
    out
}

fn f32_bytes(vals: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 4);
    for &v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

fn pack_affine_rows(vals: &[u32], rows: usize, cols: usize, bits: QuantBits) -> Vec<u8> {
    let b = bits.bits() as usize;
    let words_per_row = bits.packed_words(cols);
    let mut out = Vec::with_capacity(rows * words_per_row * 4);
    for r in 0..rows {
        let mut words = vec![0u32; words_per_row];
        for c in 0..cols {
            let v = vals[r * cols + c] & ((1u32 << b) - 1);
            let bit_pos = c * b;
            let word_idx = bit_pos >> 5;
            let bit_off = bit_pos & 31;
            words[word_idx] |= v << bit_off;
            if bit_off + b > 32 {
                words[word_idx + 1] |= v >> (32 - bit_off);
            }
        }
        for w in words {
            out.extend_from_slice(&w.to_le_bytes());
        }
    }
    out
}

fn write_safetensors_with_mod16(
    path: &Path,
    metadata: Option<serde_json::Value>,
    tensors: &[RawTensor],
    data_base_mod16: usize,
    tensor_align: usize,
) {
    let mut header = serde_json::Map::new();
    if let Some(meta) = metadata {
        header.insert("__metadata__".to_owned(), meta);
    }
    let mut payload = Vec::new();
    for t in tensors {
        if tensor_align > 0 {
            while !payload.len().is_multiple_of(tensor_align) {
                payload.push(0);
            }
        }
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
    while (8 + header_bytes.len()) % 16 != data_base_mod16 {
        header_bytes.push(b' ');
    }
    let mut out = Vec::with_capacity(8 + header_bytes.len() + payload.len());
    out.extend_from_slice(&(header_bytes.len() as u64).to_le_bytes());
    out.extend_from_slice(&header_bytes);
    out.extend_from_slice(&payload);
    fs::write(path, out).unwrap();
}

fn official_clover_config_json() -> &'static str {
    r#"{
      "architectures": ["CloverMoeModelLM"],
      "attention_bias": false,
      "attention_dropout": 0.0,
      "attn_output_gate": true,
      "block_size": 32,
      "bos_token_id": 248044,
      "dtype": "bfloat16",
      "eos_token_id": 248044,
      "full_attention_interval": 4,
      "head_dim": 256,
      "hidden_act": "silu",
      "hidden_size": 2048,
      "initializer_range": 0.02,
      "layer_types": [
        "linear_attention", "linear_attention", "linear_attention", "full_attention",
        "linear_attention", "linear_attention", "linear_attention", "full_attention",
        "linear_attention", "linear_attention", "linear_attention", "full_attention",
        "linear_attention", "linear_attention", "linear_attention", "full_attention",
        "linear_attention", "linear_attention", "linear_attention", "full_attention",
        "linear_attention", "linear_attention", "linear_attention", "full_attention",
        "linear_attention", "linear_attention", "linear_attention", "full_attention",
        "linear_attention", "linear_attention", "linear_attention", "full_attention",
        "linear_attention", "linear_attention", "linear_attention", "full_attention",
        "linear_attention", "linear_attention", "linear_attention", "full_attention"
      ],
      "linear_conv_kernel_dim": 4,
      "linear_key_head_dim": 128,
      "linear_num_key_heads": 16,
      "linear_num_value_heads": 32,
      "linear_value_head_dim": 128,
      "mamba_ssm_dtype": "float32",
      "mask_token_id": 151669,
      "max_position_embeddings": 131072,
      "model_type": "clover_moe",
      "moe_block_coreset_enabled": true,
      "moe_block_coreset_top_p": 0.9,
      "moe_intermediate_size": 512,
      "num_attention_heads": 16,
      "num_experts": 256,
      "num_experts_per_tok": 8,
      "num_hidden_layers": 40,
      "num_key_value_heads": 2,
      "output_router_logits": false,
      "pad_token_id": null,
      "partial_rotary_factor": 0.25,
      "rms_norm_eps": 1e-06,
      "rope_parameters": {
        "partial_rotary_factor": 0.25,
        "rope_theta": 10000000,
        "rope_type": "default"
      },
      "shared_expert_intermediate_size": 512,
      "tie_word_embeddings": false,
      "use_cache": true,
      "vocab_size": 248320,
      "num_shared_experts": 1,
      "denoising_config": {
        "algorithm": "low_confidence",
        "threshold": 0.95
      }
    }"#
}

fn official_clover_generation_config_json() -> &'static str {
    r#"{
      "max_new_tokens": 24576,
      "do_sample": false,
      "use_cache": true,
      "eos_token_id": [248046, 248044],
      "pad_token_id": 248044,
      "bos_token_id": 248044,
      "presence_penalty": 0.9,
      "frequency_penalty": 0.0,
      "repetition_penalty": 1.05,
      "dllm_length_penalty": 10.0,
      "dllm_length_penalty_start": 8192,
      "dllm_length_penalty_window": 8192,
      "dllm_think_end_bias": 10.0,
      "dllm_think_end_start": 4096,
      "dllm_think_end_window": 4096,
      "dllm_think_end_token_id": 248069,
      "temperature": 1.0,
      "top_k": null,
      "top_p": 1.0
    }"#
}

fn mini_clover_config_json(quantization: Option<&str>) -> String {
    let quant_block = quantization
        .map(|q| format!(r#","quantization": {q}"#))
        .unwrap_or_default();
    format!(
        r#"{{
          "architectures": ["CloverMoeModelLM"],
          "attention_bias": false,
          "attn_output_gate": true,
          "block_size": 32,
          "bos_token_id": 1,
          "eos_token_id": [2, 3],
          "full_attention_interval": 2,
          "head_dim": 64,
          "hidden_act": "silu",
          "hidden_size": 64,
          "layer_types": ["linear_attention", "full_attention"],
          "linear_conv_kernel_dim": 4,
          "linear_key_head_dim": 32,
          "linear_num_key_heads": 2,
          "linear_num_value_heads": 4,
          "linear_value_head_dim": 32,
          "mask_token_id": 15,
          "max_position_embeddings": 4096,
          "model_type": "clover_moe",
          "moe_block_coreset_enabled": true,
          "moe_block_coreset_top_p": 0.9,
          "moe_intermediate_size": 64,
          "num_attention_heads": 4,
          "num_experts": 4,
          "num_experts_per_tok": 2,
          "num_hidden_layers": 2,
          "num_key_value_heads": 2,
          "partial_rotary_factor": 0.25,
          "rms_norm_eps": 1e-6,
          "rope_parameters": {{
            "partial_rotary_factor": 0.25,
            "rope_theta": 10000000,
            "rope_type": "default"
          }},
          "shared_expert_intermediate_size": 64,
          "num_shared_experts": 1,
          "tie_word_embeddings": false,
          "vocab_size": 128,
          "denoising_config": {{
            "algorithm": "low_confidence",
            "threshold": 0.95
          }}
          {quant_block}
        }}"#
    )
}

#[test]
fn parses_official_clover_config_and_generation_config() {
    let dir = TempDir::new().unwrap();
    fs::write(
        dir.path().join("config.json"),
        official_clover_config_json(),
    )
    .unwrap();
    fs::write(
        dir.path().join("generation_config.json"),
        official_clover_generation_config_json(),
    )
    .unwrap();

    assert!(is_clover_directory(dir.path()));

    let cfg = CloverMoeConfig::from_dir(dir.path()).expect("valid official clover config");
    assert_eq!(cfg.model_type, "clover_moe");
    assert_eq!(cfg.architectures, vec!["CloverMoeModelLM".to_owned()]);
    assert_eq!(cfg.num_hidden_layers, 40);
    assert_eq!(cfg.layer_types.len(), 40);
    assert_eq!(cfg.layer_types[0], CloverLayerType::LinearAttention);
    assert_eq!(cfg.layer_types[3], CloverLayerType::FullAttention);
    assert_eq!(cfg.hidden_size, 2048);
    assert_eq!(cfg.head_dim, 256);
    assert_eq!(cfg.rotary_dim(), 64);
    assert_eq!(cfg.gdn_key_dim(), 2048);
    assert_eq!(cfg.gdn_value_dim(), 4096);
    assert_eq!(cfg.gdn_conv_dim(), 8192);
    assert_eq!(cfg.gdn_right_conv_width(), 3);
    assert_eq!(cfg.num_experts, 256);
    assert_eq!(cfg.num_experts_per_tok, 8);
    assert_eq!(cfg.moe_intermediate_size, 512);
    assert_eq!(cfg.shared_expert_intermediate_size, 512);
    assert_eq!(cfg.block_size, 32);
    assert_eq!(cfg.mask_token_id, 151_669);
    assert!(cfg.moe_block_coreset_enabled);
    assert!((cfg.moe_block_coreset_top_p - 0.9).abs() < 1e-6);
    assert!((cfg.threshold() - 0.95).abs() < 1e-6);

    let gen = CloverGenerationConfig::from_dir(dir.path())
        .expect("parse generation_config")
        .expect("generation_config exists");
    gen.validate(cfg.vocab_size)
        .expect("official generation_config validates");
    assert!(!gen.do_sample);
    assert!((gen.presence_penalty - 0.9).abs() < 1e-6);
    assert!((gen.frequency_penalty - 0.0).abs() < 1e-6);
    assert!((gen.repetition_penalty - 1.05).abs() < 1e-6);
    assert!((gen.dllm_length_penalty - 10.0).abs() < 1e-6);
    assert_eq!(gen.dllm_length_penalty_start, 8192);
    assert_eq!(gen.dllm_length_penalty_window, 8192);
    assert!((gen.dllm_think_end_bias - 10.0).abs() < 1e-6);
    assert_eq!(gen.dllm_think_end_start, 4096);
    assert_eq!(gen.dllm_think_end_window, 4096);
    assert_eq!(gen.dllm_think_end_token_id, Some(248_069));
    assert_eq!(gen.eos_token_ids, vec![248_046, 248_044]);
}

#[test]
fn rejects_invalid_clover_configs_and_generation_bounds() {
    let base = official_clover_config_json();

    let invalid_configs = [
        (
            "wrong model_type",
            base.replace("\"clover_moe\"", "\"qwen3_5_moe\""),
        ),
        (
            "missing CloverMoeModelLM",
            base.replace("\"CloverMoeModelLM\"", "\"Qwen3_5MoeForCausalLM\""),
        ),
        (
            "layer_types len mismatch",
            base.replace("\"num_hidden_layers\": 40", "\"num_hidden_layers\": 39"),
        ),
        (
            "block_size 0",
            base.replace("\"block_size\": 32", "\"block_size\": 0"),
        ),
        (
            "block_size not dividing 32",
            base.replace("\"block_size\": 32", "\"block_size\": 12"),
        ),
        (
            "block_size > 32",
            base.replace("\"block_size\": 32", "\"block_size\": 64"),
        ),
        (
            "threshold > 1",
            base.replace("\"threshold\": 0.95", "\"threshold\": 1.05"),
        ),
        (
            "threshold < 0",
            base.replace("\"threshold\": 0.95", "\"threshold\": -0.01"),
        ),
        (
            "coreset top_p == 0",
            base.replace(
                "\"moe_block_coreset_top_p\": 0.9",
                "\"moe_block_coreset_top_p\": 0.0",
            ),
        ),
        (
            "coreset top_p > 1",
            base.replace(
                "\"moe_block_coreset_top_p\": 0.9",
                "\"moe_block_coreset_top_p\": 1.1",
            ),
        ),
        (
            "mask_token_id >= vocab_size",
            base.replace("\"mask_token_id\": 151669", "\"mask_token_id\": 248320"),
        ),
        (
            "zero head_dim",
            base.replace("\"head_dim\": 256", "\"head_dim\": 0"),
        ),
        (
            "odd head_dim",
            base.replace("\"head_dim\": 256", "\"head_dim\": 255"),
        ),
        (
            "zero num_experts",
            base.replace("\"num_experts\": 256", "\"num_experts\": 0"),
        ),
        (
            "top_k > num_experts",
            base.replace("\"num_experts_per_tok\": 8", "\"num_experts_per_tok\": 257"),
        ),
        (
            "linear_num_value_heads not divisible by key heads",
            base.replace(
                "\"linear_num_value_heads\": 32",
                "\"linear_num_value_heads\": 30",
            ),
        ),
        (
            "conv_kernel_dim < 2",
            base.replace(
                "\"linear_conv_kernel_dim\": 4",
                "\"linear_conv_kernel_dim\": 1",
            ),
        ),
    ];

    for (label, raw) in invalid_configs {
        let err = CloverMoeConfig::from_json_str(&raw)
            .expect_err(&format!("config negative control '{label}' must fail"));
        assert!(
            matches!(
                err,
                CloverConfigError::Invalid { .. } | CloverConfigError::MissingField { .. }
            ),
            "unexpected error for '{label}': {err:?}"
        );
    }

    // is_clover_directory rejects non-clover dirs
    let dir = TempDir::new().unwrap();
    assert!(!is_clover_directory(dir.path()));
    fs::write(
        dir.path().join("config.json"),
        base.replace("\"clover_moe\"", "\"qwen4_moe\""),
    )
    .unwrap();
    assert!(!is_clover_directory(dir.path()));

    // Missing generation_config.json returns None cleanly.
    assert!(CloverGenerationConfig::from_dir(dir.path())
        .unwrap()
        .is_none());

    // Alias field names also parse cleanly.
    let alias_gen = CloverGenerationConfig::from_json_str(
        r#"{"dllm_think_end_bias": 5.0, "dllm_think_end_bias_start": 100, "dllm_think_end_bias_window": 200, "dllm_think_end_token_id": 42}"#,
    )
    .unwrap();
    assert_eq!(alias_gen.dllm_think_end_start, 100);
    assert_eq!(alias_gen.dllm_think_end_window, 200);
    alias_gen.validate(100).unwrap();

    // Generation config negative controls.
    let base_gen = official_clover_generation_config_json();
    let invalid_gens = [
        (
            "think_end_token_id >= vocab_size",
            base_gen.replace("248069", "248320"),
        ),
        (
            "think_end_bias > 0 without token_id",
            base_gen.replace("248069", "null"),
        ),
        (
            "length_penalty < 0",
            base_gen.replace(
                "\"dllm_length_penalty\": 10.0",
                "\"dllm_length_penalty\": -1.0",
            ),
        ),
        (
            "length_penalty window == 0",
            base_gen.replace(
                "\"dllm_length_penalty_window\": 8192",
                "\"dllm_length_penalty_window\": 0",
            ),
        ),
        (
            "think_end_bias < 0",
            base_gen.replace(
                "\"dllm_think_end_bias\": 10.0",
                "\"dllm_think_end_bias\": -0.5",
            ),
        ),
        (
            "think_end window == 0",
            base_gen.replace(
                "\"dllm_think_end_window\": 4096",
                "\"dllm_think_end_window\": 0",
            ),
        ),
        (
            "repetition_penalty <= 0",
            base_gen.replace(
                "\"repetition_penalty\": 1.05",
                "\"repetition_penalty\": 0.0",
            ),
        ),
        (
            "presence_penalty > 2",
            base_gen.replace("\"presence_penalty\": 0.9", "\"presence_penalty\": 2.5"),
        ),
        (
            "frequency_penalty < -2",
            base_gen.replace("\"frequency_penalty\": 0.0", "\"frequency_penalty\": -2.5"),
        ),
    ];
    for (label, raw) in invalid_gens {
        let parsed = CloverGenerationConfig::from_json_str(&raw).unwrap();
        let err = parsed
            .validate(248_320)
            .expect_err(&format!("generation negative control '{label}' must fail"));
        assert!(
            matches!(err, CloverConfigError::Invalid { .. }),
            "unexpected error for '{label}': {err:?}"
        );
    }
}

#[test]
fn loads_unaligned_mod16_eq_8_shard_via_nocache_without_dual_mmap_residency() {
    let dir = TempDir::new().unwrap();
    fs::write(
        dir.path().join("config.json"),
        mini_clover_config_json(None),
    )
    .unwrap();

    let h = 64usize;
    let conv_c = 2 * 2 * 32 + 4 * 32; // 256
    let conv_right_vals: Vec<f32> = (0..conv_c * 3)
        .map(|i| ((i % 19) as f32) * 0.0625 - 0.5)
        .collect();
    let embed_vals: Vec<f32> = (0..128 * h)
        .map(|i| ((i % 31) as f32) * 0.03125 - 0.4)
        .collect();
    let q_proj_vals: Vec<f32> = (0..8 * 64 * h)
        .map(|i| ((i % 23) as f32) * 0.03125)
        .collect();

    // Shard 0: data_base % 16 == 0 (aligned)
    let shard0 = "model-aligned.safetensors";
    write_safetensors_with_mod16(
        &dir.path().join(shard0),
        None,
        &[
            raw_tensor(
                "model.embed_tokens.weight",
                "BF16",
                vec![128, h],
                bf16_bytes(&embed_vals),
            ),
            raw_tensor(
                "model.layers.1.self_attn.q_proj.weight",
                "BF16",
                vec![8 * 64, h],
                bf16_bytes(&q_proj_vals),
            ),
        ],
        0,
        16,
    );

    // Shard 1: data_base % 16 == 8 (matches raw Clover bd_gdn_conv_right_weight.safetensors & model-00001)
    let shard1 = "bd_gdn_conv_right_weight.safetensors";
    write_safetensors_with_mod16(
        &dir.path().join(shard1),
        None,
        &[raw_tensor(
            "model.layers.0.linear_attn.conv_right_weight",
            "BF16",
            vec![conv_c, 1, 3],
            bf16_bytes(&conv_right_vals),
        )],
        8,
        0,
    );

    let index = serde_json::json!({
        "weight_map": {
            "model.embed_tokens.weight": shard0,
            "model.layers.1.self_attn.q_proj.weight": shard0,
            "model.layers.0.linear_attn.conv_right_weight": shard1,
        }
    });
    fs::write(
        dir.path().join("model.safetensors.index.json"),
        serde_json::to_vec(&index).unwrap(),
    )
    .unwrap();

    let weights = CloverWeights::open(dir.path()).expect("open weights with mod16==8 shard");
    let alignments = weights.shard_alignments();
    let idx0 = alignments
        .iter()
        .position(|a| a.shard_name == shard0)
        .unwrap();
    let idx1 = alignments
        .iter()
        .position(|a| a.shard_name == shard1)
        .unwrap();

    assert!(alignments[idx0].is_data_base_aligned);
    assert!(alignments[idx0].zero_copy_eligible);
    assert!(weights.is_shard_mapped(idx0));

    assert!(!alignments[idx1].is_data_base_aligned);
    assert_eq!(alignments[idx1].data_base % 16, 8);
    assert!(!alignments[idx1].zero_copy_eligible);
    // Crucial: unaligned shard retains ZERO MappedShard (no dual residency).
    assert!(!weights.is_shard_mapped(idx1));
    assert_eq!(weights.retained_mmap_count(), 1);

    let conv_meta = weights
        .resolve_tensor("layers.0.linear_attn.conv_right_weight")
        .unwrap();
    assert_eq!(conv_meta.file_offset % 16, 8);

    // Verify diagnostic warning mentions genie: warning: and the shard filename.
    assert!(
        weights
            .warnings()
            .iter()
            .any(|w| w.starts_with("genie: warning:") && w.contains(shard1)),
        "expected genie: warning naming {shard1}, got {:?}",
        weights.warnings()
    );

    // Exact byte read via F_NOCACHE pread.
    let read_conv = weights.read_tensor_bytes(conv_meta).unwrap();
    assert_eq!(read_conv.as_ref(), bf16_bytes(&conv_right_vals).as_slice());

    #[cfg(feature = "device-tests")]
    if let Ok(device) = Device::open(&[]) {
        let upload = weights.upload_context(&device);
        assert!(upload.is_shard_zero_copy(idx0));
        assert!(!upload.is_shard_zero_copy(idx1));
        assert!(
            upload
                .warnings()
                .iter()
                .any(|w| w.starts_with("genie: warning:") && w.contains(shard1)),
            "upload warnings must name {shard1}: {:?}",
            upload.warnings()
        );

        let gpu_conv = upload
            .upload_raw(conv_meta, WEIGHT_BUFFER_ALIGNMENT)
            .expect("upload unaligned shard tensor into 16B-aligned Metal buffer");
        assert_eq!(gpu_conv.gpu_address() % WEIGHT_BUFFER_ALIGNMENT as u64, 0);
        assert_eq!(
            gpu_conv.read_range(0, gpu_conv.len()).unwrap(),
            bf16_bytes(&conv_right_vals)
        );
    }
}

fn build_synthetic_clover_checkpoint(
    dir: &Path,
    mlx_converted: bool,
    backbone_norm_val: f32,
    gdn_norm_val: f32,
) {
    let h = 64usize;
    let kh = 2usize;
    let vh = 4usize;
    let kd = 32usize;
    let vd = 32usize;
    let conv_c = 2 * kh * kd + vh * vd; // 256
    let head_dim = 64usize;
    let num_heads = 4usize;
    let num_kv = 2usize;
    let e = 4usize;
    let inter = 64usize;

    let quant_json = if mlx_converted {
        Some(
            r#"{"bits": 4, "group_size": 64, "mode": "affine", "model.layers.0.mlp.gate": false, "model.layers.1.mlp.gate": false}"#,
        )
    } else {
        None
    };
    fs::write(dir.join("config.json"), mini_clover_config_json(quant_json)).unwrap();

    let mut tensors = Vec::new();
    let norm_vec = bf16_bytes(&vec![backbone_norm_val; h]);
    let head_norm_vec = bf16_bytes(&vec![backbone_norm_val; head_dim]);
    let gdn_norm_vec = bf16_bytes(&vec![gdn_norm_val; vd]);

    tensors.push(raw_tensor(
        "model.embed_tokens.weight",
        "BF16",
        vec![128, h],
        bf16_bytes(&vec![0.02f32; 128 * h]),
    ));
    tensors.push(raw_tensor(
        "lm_head.weight",
        "BF16",
        vec![128, h],
        bf16_bytes(&vec![0.03f32; 128 * h]),
    ));
    tensors.push(raw_tensor(
        "model.norm.weight",
        "BF16",
        vec![h],
        norm_vec.clone(),
    ));

    // Layer 0: LinearAttention (BD-GDN) + MoE
    tensors.push(raw_tensor(
        "model.layers.0.input_layernorm.weight",
        "BF16",
        vec![h],
        norm_vec.clone(),
    ));
    tensors.push(raw_tensor(
        "model.layers.0.post_attention_layernorm.weight",
        "BF16",
        vec![h],
        norm_vec.clone(),
    ));
    tensors.push(raw_tensor(
        "model.layers.0.linear_attn.in_proj_qkv.weight",
        "BF16",
        vec![conv_c, h],
        bf16_bytes(&vec![0.01f32; conv_c * h]),
    ));
    tensors.push(raw_tensor(
        "model.layers.0.linear_attn.in_proj_z.weight",
        "BF16",
        vec![vh * vd, h],
        bf16_bytes(&vec![0.01f32; vh * vd * h]),
    ));
    tensors.push(raw_tensor(
        "model.layers.0.linear_attn.in_proj_a.weight",
        "BF16",
        vec![vh, h],
        bf16_bytes(&vec![0.01f32; vh * h]),
    ));
    tensors.push(raw_tensor(
        "model.layers.0.linear_attn.in_proj_b.weight",
        "BF16",
        vec![vh, h],
        bf16_bytes(&vec![0.01f32; vh * h]),
    ));
    tensors.push(raw_tensor(
        "model.layers.0.linear_attn.out_proj.weight",
        "BF16",
        vec![h, vh * vd],
        bf16_bytes(&vec![0.01f32; h * vh * vd]),
    ));
    let conv_shape = if mlx_converted {
        vec![conv_c, 4, 1]
    } else {
        vec![conv_c, 1, 4]
    };
    tensors.push(raw_tensor(
        "model.layers.0.linear_attn.conv1d.weight",
        "BF16",
        conv_shape,
        bf16_bytes(&vec![0.05f32; conv_c * 4]),
    ));
    tensors.push(raw_tensor(
        "model.layers.0.linear_attn.conv_right_weight",
        "BF16",
        vec![conv_c, 1, 3],
        bf16_bytes(
            &(0..conv_c * 3)
                .map(|i| (i % 7) as f32 * 0.125)
                .collect::<Vec<_>>(),
        ),
    ));
    tensors.push(raw_tensor(
        "model.layers.0.linear_attn.A_log",
        "F32",
        vec![vh],
        f32_bytes(&vec![-1.0f32; vh]),
    ));
    tensors.push(raw_tensor(
        "model.layers.0.linear_attn.dt_bias",
        "BF16",
        vec![vh],
        bf16_bytes(&vec![1.0f32; vh]),
    ));
    tensors.push(raw_tensor(
        "model.layers.0.linear_attn.bd_softmax_logit_scale",
        "F32",
        vec![vh],
        f32_bytes(&vec![10.0f32; vh]),
    ));
    tensors.push(raw_tensor(
        "model.layers.0.linear_attn.bd_softmax_history_bias",
        "F32",
        vec![vh],
        f32_bytes(&vec![5.0f32; vh]),
    ));
    tensors.push(raw_tensor(
        "model.layers.0.linear_attn.bd_softmax_history_c",
        "F32",
        vec![vh],
        f32_bytes(&vec![1.0f32; vh]),
    ));
    tensors.push(raw_tensor(
        "model.layers.0.linear_attn.norm.weight",
        "BF16",
        vec![vd],
        gdn_norm_vec,
    ));

    // Layer 1: FullAttention + MoE
    tensors.push(raw_tensor(
        "model.layers.1.input_layernorm.weight",
        "BF16",
        vec![h],
        norm_vec.clone(),
    ));
    tensors.push(raw_tensor(
        "model.layers.1.post_attention_layernorm.weight",
        "BF16",
        vec![h],
        norm_vec,
    ));
    tensors.push(raw_tensor(
        "model.layers.1.self_attn.q_proj.weight",
        "BF16",
        vec![num_heads * head_dim * 2, h],
        bf16_bytes(&vec![0.01f32; num_heads * head_dim * 2 * h]),
    ));
    tensors.push(raw_tensor(
        "model.layers.1.self_attn.k_proj.weight",
        "BF16",
        vec![num_kv * head_dim, h],
        bf16_bytes(&vec![0.01f32; num_kv * head_dim * h]),
    ));
    tensors.push(raw_tensor(
        "model.layers.1.self_attn.v_proj.weight",
        "BF16",
        vec![num_kv * head_dim, h],
        bf16_bytes(&vec![0.01f32; num_kv * head_dim * h]),
    ));
    tensors.push(raw_tensor(
        "model.layers.1.self_attn.o_proj.weight",
        "BF16",
        vec![h, num_heads * head_dim],
        bf16_bytes(&vec![0.01f32; h * num_heads * head_dim]),
    ));
    tensors.push(raw_tensor(
        "model.layers.1.self_attn.q_norm.weight",
        "BF16",
        vec![head_dim],
        head_norm_vec.clone(),
    ));
    tensors.push(raw_tensor(
        "model.layers.1.self_attn.k_norm.weight",
        "BF16",
        vec![head_dim],
        head_norm_vec,
    ));

    // MoE for both layers
    for l in 0..2 {
        tensors.push(raw_tensor(
            &format!("model.layers.{l}.mlp.gate.weight"),
            "BF16",
            vec![e, h],
            bf16_bytes(&vec![0.01f32; e * h]),
        ));
        tensors.push(raw_tensor(
            &format!("model.layers.{l}.mlp.shared_expert.gate_proj.weight"),
            "BF16",
            vec![inter, h],
            bf16_bytes(&vec![0.01f32; inter * h]),
        ));
        tensors.push(raw_tensor(
            &format!("model.layers.{l}.mlp.shared_expert.up_proj.weight"),
            "BF16",
            vec![inter, h],
            bf16_bytes(&vec![0.01f32; inter * h]),
        ));
        tensors.push(raw_tensor(
            &format!("model.layers.{l}.mlp.shared_expert.down_proj.weight"),
            "BF16",
            vec![h, inter],
            bf16_bytes(&vec![0.01f32; h * inter]),
        ));
        tensors.push(raw_tensor(
            &format!("model.layers.{l}.mlp.shared_expert_gate.weight"),
            "BF16",
            vec![1, h],
            bf16_bytes(&vec![0.01f32; h]),
        ));
        if mlx_converted {
            let packed_w =
                pack_affine_rows(&vec![3u32; e * inter * h], e * inter, h, QuantBits::Q4);
            let sb = bf16_bytes(&vec![0.25f32; e * inter * (h / 64)]);
            for proj in ["gate_proj", "up_proj", "down_proj"] {
                tensors.push(raw_tensor(
                    &format!("model.layers.{l}.mlp.switch_mlp.{proj}.weight"),
                    "U32",
                    vec![e, inter, h / 8],
                    packed_w.clone(),
                ));
                tensors.push(raw_tensor(
                    &format!("model.layers.{l}.mlp.switch_mlp.{proj}.scales"),
                    "BF16",
                    vec![e, inter, h / 64],
                    sb.clone(),
                ));
                tensors.push(raw_tensor(
                    &format!("model.layers.{l}.mlp.switch_mlp.{proj}.biases"),
                    "BF16",
                    vec![e, inter, h / 64],
                    sb.clone(),
                ));
            }
        } else {
            tensors.push(raw_tensor(
                &format!("model.layers.{l}.mlp.experts.gate_up_proj"),
                "BF16",
                vec![e, 2 * inter, h],
                bf16_bytes(&vec![0.02f32; e * 2 * inter * h]),
            ));
            tensors.push(raw_tensor(
                &format!("model.layers.{l}.mlp.experts.down_proj"),
                "BF16",
                vec![e, h, inter],
                bf16_bytes(&vec![0.02f32; e * h * inter]),
            ));
        }
    }

    let meta = if mlx_converted {
        Some(serde_json::json!({"format": "mlx"}))
    } else {
        None
    };
    write_safetensors_with_mod16(&dir.join("model.safetensors"), meta, &tensors, 0, 16);
}

#[test]
fn detects_norm_centering_structurally_while_keeping_gdn_norm_one_centered() {
    // 1. Raw HF checkpoint: backbone norms ~0.0, GDN output norm ~1.0 -> ZeroCentered + no warning.
    let hf_dir = TempDir::new().unwrap();
    build_synthetic_clover_checkpoint(hf_dir.path(), false, 0.03, 1.0);
    let hf_w = CloverWeights::open(hf_dir.path()).unwrap();
    assert_eq!(
        hf_w.norm_weight_centering(),
        NormWeightCentering::ZeroCentered
    );
    assert_eq!(
        hf_w.norm_weight_centering_for_tensor("model.layers.0.input_layernorm.weight"),
        NormWeightCentering::ZeroCentered
    );
    assert_eq!(
        hf_w.norm_weight_centering_for_tensor("model.layers.1.self_attn.q_norm.weight"),
        NormWeightCentering::ZeroCentered
    );
    assert_eq!(
        hf_w.norm_weight_centering_for_tensor("model.layers.0.linear_attn.norm.weight"),
        NormWeightCentering::OneCentered
    );
    assert_eq!(hf_w.norm_weight_centering_warning(), None);

    // Verify BD-GDN 4 tensors and raw HF split-halves MoE resolved.
    let l0 = hf_w.resolve_linear_attn_layer(0).unwrap();
    assert_eq!(l0.conv_right_weight.normalized_shape, [256, 3]);
    assert_eq!(l0.bd_softmax_logit_scale.shape, vec![4]);
    assert_eq!(l0.bd_softmax_history_bias.shape, vec![4]);
    assert_eq!(l0.bd_softmax_history_c.shape, vec![4]);
    let conv_r = hf_w
        .read_bd_gdn_conv_right_f32(&l0.conv_right_weight)
        .unwrap();
    assert_eq!(conv_r.len(), 256 * 3);
    assert!((conv_r[1] - 0.125).abs() < 1e-6);

    let m0 = hf_w.resolve_moe_layer(0).unwrap();
    assert!(matches!(
        m0.experts,
        CloverMoeExpertLayout::FusedGateUp {
            split_mode: GateUpSplitMode::SplitHalves,
            ..
        }
    ));
    let layer0 = hf_w.resolve_layer(0).unwrap();
    assert!(matches!(
        layer0.attn,
        clover::CloverLayerAttnSpec::Linear(_)
    ));
    let layer1 = hf_w.resolve_layer(1).unwrap();
    assert!(matches!(layer1.attn, clover::CloverLayerAttnSpec::Full(_)));
    assert_eq!(hf_w.resolve_embed_tokens().unwrap().out_features, 128);
    assert_eq!(hf_w.resolve_lm_head().unwrap().out_features, 128);
    assert_eq!(hf_w.resolve_final_norm().unwrap().shape, vec![64]);

    // 2. MLX converted checkpoint: backbone norms ~1.0, GDN norm ~1.0 -> OneCentered + no warning.
    let mlx_dir = TempDir::new().unwrap();
    build_synthetic_clover_checkpoint(mlx_dir.path(), true, 1.04, 1.0);
    let mlx_w = CloverWeights::open(mlx_dir.path()).unwrap();
    assert_eq!(
        mlx_w.norm_weight_centering(),
        NormWeightCentering::OneCentered
    );
    assert_eq!(
        mlx_w.norm_weight_centering_for_tensor("model.layers.0.input_layernorm.weight"),
        NormWeightCentering::OneCentered
    );
    assert_eq!(
        mlx_w.norm_weight_centering_for_tensor("model.layers.0.linear_attn.norm.weight"),
        NormWeightCentering::OneCentered
    );
    assert_eq!(mlx_w.norm_weight_centering_warning(), None);

    let m0_mlx = mlx_w.resolve_moe_layer(0).unwrap();
    assert!(matches!(
        m0_mlx.experts,
        CloverMoeExpertLayout::SwitchMlp { .. }
    ));

    // 3. Contradictory/ambiguous means trigger genie: warning:.
    let hf_bad = TempDir::new().unwrap();
    build_synthetic_clover_checkpoint(hf_bad.path(), false, 1.08, 1.0);
    let hf_bad_w = CloverWeights::open(hf_bad.path()).unwrap();
    assert_eq!(
        hf_bad_w.norm_weight_centering(),
        NormWeightCentering::ZeroCentered
    );
    let warn_hf = hf_bad_w
        .norm_weight_centering_warning()
        .expect("HF ZeroCentered with ~1.08 norms must warn");
    assert!(warn_hf.starts_with("genie: warning: clover:"), "{warn_hf}");

    let mlx_bad = TempDir::new().unwrap();
    build_synthetic_clover_checkpoint(mlx_bad.path(), true, 0.02, 1.0);
    let mlx_bad_w = CloverWeights::open(mlx_bad.path()).unwrap();
    assert_eq!(
        mlx_bad_w.norm_weight_centering(),
        NormWeightCentering::OneCentered
    );
    let warn_mlx = mlx_bad_w
        .norm_weight_centering_warning()
        .expect("MLX OneCentered with ~0.02 norms must warn");
    assert!(
        warn_mlx.starts_with("genie: warning: clover:"),
        "{warn_mlx}"
    );

    // 4. Minimal structural-rule cases matching T2 converter conventions:
    //    conv1d [C, K, 1] without quantization -> OneCentered;
    //    conv1d [C, 1, K] -> ZeroCentered;
    //    switch_mlp.* without conv1d -> OneCentered;
    //    experts.gate_up_proj without conv1d -> ZeroCentered.
    for (label, tensor_name, shape, expected) in [
        (
            "conv1d_ck1",
            "model.layers.0.linear_attn.conv1d.weight",
            vec![256usize, 4, 1],
            NormWeightCentering::OneCentered,
        ),
        (
            "conv1d_c1k",
            "model.layers.0.linear_attn.conv1d.weight",
            vec![256usize, 1, 4],
            NormWeightCentering::ZeroCentered,
        ),
        (
            "switch_mlp_only",
            "model.layers.0.mlp.switch_mlp.gate_proj.weight",
            vec![4usize, 64, 64],
            NormWeightCentering::OneCentered,
        ),
        (
            "experts_fused_only",
            "model.layers.0.mlp.experts.gate_up_proj",
            vec![4usize, 128, 64],
            NormWeightCentering::ZeroCentered,
        ),
    ] {
        let d = TempDir::new().unwrap();
        fs::write(d.path().join("config.json"), mini_clover_config_json(None)).unwrap();
        let elems: usize = shape.iter().product();
        write_safetensors_with_mod16(
            &d.path().join("model.safetensors"),
            None,
            &[raw_tensor(
                tensor_name,
                "BF16",
                shape,
                bf16_bytes(&vec![0.1f32; elems]),
            )],
            0,
            16,
        );
        let w = CloverWeights::open(d.path()).unwrap();
        assert_eq!(w.norm_weight_centering(), expected, "case {label}");
    }
}

#[test]
fn supports_mixed_precision_q4_q5_q6_q8_bf16_f32_and_streaming_experts() {
    let dir = TempDir::new().unwrap();
    let quant_json = r#"{"bits": 4, "group_size": 64, "mode": "affine"}"#;
    fs::write(
        dir.path().join("config.json"),
        mini_clover_config_json(Some(quant_json)),
    )
    .unwrap();

    let rows = 8usize;
    let cols = 64usize;
    let q_vals: Vec<u32> = (0..rows * cols).map(|i| (i % 15) as u32).collect();
    let scales = bf16_bytes(&vec![0.5f32; rows]);
    let biases = bf16_bytes(&vec![-0.25f32; rows]);

    let mut tensors = Vec::new();
    for (idx, bits) in [
        (0, QuantBits::Q4),
        (1, QuantBits::Q5),
        (2, QuantBits::Q6),
        (3, QuantBits::Q8),
    ] {
        let packed = pack_affine_rows(&q_vals, rows, cols, bits);
        let words = bits.packed_words(cols);
        tensors.push(raw_tensor(
            &format!("model.layers.0.proj_{idx}.weight"),
            "U32",
            vec![rows, words],
            packed,
        ));
        tensors.push(raw_tensor(
            &format!("model.layers.0.proj_{idx}.scales"),
            "BF16",
            vec![rows, 1],
            scales.clone(),
        ));
        tensors.push(raw_tensor(
            &format!("model.layers.0.proj_{idx}.biases"),
            "BF16",
            vec![rows, 1],
            biases.clone(),
        ));
    }
    tensors.push(raw_tensor(
        "model.layers.0.proj_bf16.weight",
        "BF16",
        vec![rows, cols],
        bf16_bytes(&vec![0.75f32; rows * cols]),
    ));
    tensors.push(raw_tensor(
        "model.layers.0.proj_f32.weight",
        "F32",
        vec![rows, cols],
        f32_bytes(&vec![1.25f32; rows * cols]),
    ));

    // Also include switch_mlp experts in shard 1 so streaming_experts option can be verified.
    let e = 4usize;
    let h = 64usize;
    let inter = 64usize;
    let exp_packed = pack_affine_rows(&vec![2u32; e * inter * h], e * inter, h, QuantBits::Q4);
    let exp_sb = bf16_bytes(&vec![0.5f32; e * inter]);
    let mut expert_tensors = Vec::new();
    for proj in ["gate_proj", "up_proj", "down_proj"] {
        expert_tensors.push(raw_tensor(
            &format!("model.layers.0.mlp.switch_mlp.{proj}.weight"),
            "U32",
            vec![e, inter, h / 8],
            exp_packed.clone(),
        ));
        expert_tensors.push(raw_tensor(
            &format!("model.layers.0.mlp.switch_mlp.{proj}.scales"),
            "BF16",
            vec![e, inter, 1],
            exp_sb.clone(),
        ));
        expert_tensors.push(raw_tensor(
            &format!("model.layers.0.mlp.switch_mlp.{proj}.biases"),
            "BF16",
            vec![e, inter, 1],
            exp_sb.clone(),
        ));
    }
    // Layer 1 experts too (required by moe_stream_specs over all layers).
    for proj in ["gate_proj", "up_proj", "down_proj"] {
        expert_tensors.push(raw_tensor(
            &format!("model.layers.1.mlp.switch_mlp.{proj}.weight"),
            "U32",
            vec![e, inter, h / 8],
            exp_packed.clone(),
        ));
        expert_tensors.push(raw_tensor(
            &format!("model.layers.1.mlp.switch_mlp.{proj}.scales"),
            "BF16",
            vec![e, inter, 1],
            exp_sb.clone(),
        ));
        expert_tensors.push(raw_tensor(
            &format!("model.layers.1.mlp.switch_mlp.{proj}.biases"),
            "BF16",
            vec![e, inter, 1],
            exp_sb.clone(),
        ));
    }

    let s0 = "trunk.safetensors";
    let s1 = "experts.safetensors";
    write_safetensors_with_mod16(&dir.path().join(s0), None, &tensors, 0, 16);
    write_safetensors_with_mod16(&dir.path().join(s1), None, &expert_tensors, 0, 16);
    let mut weight_map = serde_json::Map::new();
    for t in &tensors {
        weight_map.insert(t.name.clone(), serde_json::json!(s0));
    }
    for t in &expert_tensors {
        weight_map.insert(t.name.clone(), serde_json::json!(s1));
    }
    fs::write(
        dir.path().join("model.safetensors.index.json"),
        serde_json::to_vec(&serde_json::json!({ "weight_map": weight_map })).unwrap(),
    )
    .unwrap();

    let weights = CloverWeights::open_with_options(
        dir.path(),
        CloverLoadOptions {
            streaming_experts: true,
        },
    )
    .unwrap();

    // Expert shard is NOT retained in mmap when streaming_experts = true.
    let s0_idx = weights
        .shard_alignments()
        .iter()
        .position(|a| a.shard_name == s0)
        .unwrap();
    let s1_idx = weights
        .shard_alignments()
        .iter()
        .position(|a| a.shard_name == s1)
        .unwrap();
    assert!(weights.is_shard_mapped(s0_idx));
    assert!(!weights.is_shard_mapped(s1_idx));

    for (idx, expected_bits) in [
        (0, QuantBits::Q4),
        (1, QuantBits::Q5),
        (2, QuantBits::Q6),
        (3, QuantBits::Q8),
    ] {
        let spec = weights
            .resolve_linear_exact(&format!("layers.0.proj_{idx}"), rows, cols)
            .unwrap();
        assert_eq!(
            spec.format,
            LinearFormat::Affine {
                bits: expected_bits,
                group_size: 64,
                scale_dtype: Dtype::Bf16
            }
        );
        let bytes = weights.load_linear_g64_bytes(&spec).unwrap();
        let mut row0 = vec![0.0f32; cols];
        match bytes {
            clover::LoadedLinearBytes::AffineG64 {
                weight,
                scales_bf16,
                biases_bf16,
                ..
            } => {
                let w_row_bytes = expected_bits.packed_words(cols) * 4;
                dequantize_affine_row_f32(
                    &weight[..w_row_bytes],
                    &scales_bf16[..2],
                    &biases_bf16[..2],
                    expected_bits,
                    64,
                    Dtype::Bf16,
                    &mut row0,
                )
                .unwrap();
                for (c, &got) in row0.iter().enumerate() {
                    let want =
                        ((q_vals[c] & ((1 << expected_bits.bits()) - 1)) as f32) * 0.5 - 0.25;
                    assert!((got - want).abs() < 1e-6);
                }
            }
            other => panic!("expected AffineG64, got {other:?}"),
        }
    }

    let spec_bf16 = weights
        .resolve_linear_exact("layers.0.proj_bf16", rows, cols)
        .unwrap();
    assert_eq!(spec_bf16.format, LinearFormat::Bf16);
    let spec_f32 = weights
        .resolve_linear_exact("layers.0.proj_f32", rows, cols)
        .unwrap();
    assert_eq!(spec_f32.format, LinearFormat::F32);

    let stream_specs = weights.moe_stream_specs().unwrap();
    assert_eq!(stream_specs.len(), 2);
    assert_eq!(stream_specs[0].expert_spans.len(), e);
    assert!(stream_specs[0].bytes_per_expert > 0);
    let plan = weights
        .plan_expert_residency(
            16 * 1024 * 1024 * 1024,
            16 * 1024 * 1024 * 1024,
            1024 * 1024,
            0,
            ExpertResidencyPolicy::Auto,
        )
        .unwrap();
    assert!(plan.is_identity_full_capacity());
    assert_eq!(plan.shared_staging_bytes, 0);
    assert_eq!(plan.layer_slots, vec![e, e]);

    #[cfg(feature = "device-tests")]
    if let Ok(device) = Device::open(&[]) {
        let upload = weights.upload_context(&device);
        assert!(upload.is_shard_zero_copy(s0_idx));
        assert!(!upload.is_shard_zero_copy(s1_idx));
        let g_q5 = upload
            .upload_linear(
                &weights
                    .resolve_linear_exact("layers.0.proj_1", rows, cols)
                    .unwrap(),
            )
            .unwrap();
        match g_q5 {
            GpuLinearWeight::AffineG64(aff) => {
                assert_eq!(aff.bits, QuantBits::Q5);
                assert_eq!(aff.weight.gpu_address() % WEIGHT_BUFFER_ALIGNMENT as u64, 0);
                assert_eq!(aff.scales.gpu_address() % SCALE_BUFFER_ALIGNMENT as u64, 0);
            }
            other => panic!("expected AffineG64, got {other:?}"),
        }
        let g_f32 = upload.upload_linear(&spec_f32).unwrap();
        assert!(matches!(g_f32, GpuLinearWeight::F32 { .. }));
    }
}

/// Independent FP32 oracle mirroring upstream `sampling_clover_moe.py` lines 97-133 verbatim.
fn reference_sampling_clover_apply(
    logits: &mut [f32],
    vocab_size: usize,
    counts: &[u32],
    committed_len: usize,
    params: &CloverPenaltyParams,
    block: Option<&[u32]>,
    mask_id: u32,
) {
    assert_eq!(logits.len() % vocab_size, 0);
    let block_len = logits.len() / vocab_size;
    let visible_close = block.is_some_and(|blk| {
        params
            .dllm_think_end_token_id
            .is_some_and(|close| blk.iter().any(|&t| t != mask_id && t == close))
    });
    for row in 0..block_len {
        let row_logits = &mut logits[row * vocab_size..(row + 1) * vocab_size];
        // 1. frequency_penalty
        if params.frequency_penalty != 0.0 {
            for (id, &c) in counts.iter().enumerate() {
                if c > 0 {
                    row_logits[id] -= (c as f32) * params.frequency_penalty;
                }
            }
        }
        // 2. presence_penalty
        if params.presence_penalty != 0.0 {
            for (id, &c) in counts.iter().enumerate() {
                if c > 0 {
                    row_logits[id] -= params.presence_penalty;
                }
            }
        }
        // 3. repetition_penalty
        if params.repetition_penalty != 1.0 {
            for (id, &c) in counts.iter().enumerate() {
                if c > 0 {
                    let v = row_logits[id];
                    row_logits[id] = if v < 0.0 {
                        v * params.repetition_penalty
                    } else {
                        v / params.repetition_penalty
                    };
                }
            }
        }
        let pos = (committed_len + 1 + row) as f32;
        // 4. dllm_length_penalty
        if params.dllm_length_penalty != 0.0 && !params.stop_token_ids.is_empty() {
            let r = ((pos - params.dllm_length_penalty_start as f32)
                / params.dllm_length_penalty_window as f32)
                .clamp(0.0, 1.0)
                * params.dllm_length_penalty;
            for &stop in &params.stop_token_ids {
                row_logits[stop as usize] += r;
            }
        }
        // 5. dllm_think_end_bias
        if params.dllm_think_end_bias != 0.0 && params.thinking_enabled {
            if let Some(close) = params.dllm_think_end_token_id {
                let seen_close = counts[close as usize] > 0;
                if !(seen_close || visible_close) {
                    let r = ((pos - params.dllm_think_end_start as f32)
                        / params.dllm_think_end_window as f32)
                        .clamp(0.0, 1.0)
                        * params.dllm_think_end_bias;
                    row_logits[close as usize] += r;
                }
            }
        }
    }
}

#[test]
fn penalty_state_matches_upstream_fp32_order_ramps_and_exclusions() {
    let vocab_size = 64usize;
    let eos_id = 2u32;
    let stop_id = 3u32;
    let think_end_id = 7u32;
    let mask_id = 15u32;

    let params = CloverPenaltyParams {
        presence_penalty: 0.9,
        frequency_penalty: 0.35,
        repetition_penalty: 1.05,
        dllm_length_penalty: 10.0,
        dllm_length_penalty_start: 10,
        dllm_length_penalty_window: 10,
        dllm_think_end_bias: 10.0,
        dllm_think_end_start: 4,
        dllm_think_end_window: 4,
        dllm_think_end_token_id: Some(think_end_id),
        thinking_enabled: true,
        stop_token_ids: vec![eos_id, stop_id],
    };

    let mut state = CloverPenaltyState::new(params.clone(), vocab_size).unwrap();
    let mut ref_counts = vec![0u32; vocab_size];

    // Prompt tokens and rejected drafts must NEVER be recorded (only record_committed updates state).
    let snap_before_draft = state.snapshot();
    state.record_committed(20);
    state.record_committed(21);
    // Speculative rejection rolls back cleanly:
    state.restore(snap_before_draft);
    assert_eq!(state.committed_len(), 0);
    assert_eq!(state.token_count(20), 0);

    // Commit 5 response tokens (pos = 5 after commit, so row 0 is pos 6: mid-think-end ramp, before length ramp).
    let committed = [10u32, 10, 11, 12, 13];
    state.record_committed_slice(&committed);
    for &t in &committed {
        ref_counts[t as usize] += 1;
    }
    assert_eq!(state.committed_len(), 5);
    assert_eq!(state.token_count(10), 2);

    // Block of 8 rows (positions 6..=13):
    // - row 0 (pos=6): think_end ramp = (6-4)/4 * 10 = 5.0; length ramp = 0.0
    // - row 2 (pos=8): think_end ramp = 10.0 (saturated); length ramp = 0.0
    // - row 4 (pos=10): think_end ramp = 10.0; length ramp = 0.0
    // - row 5 (pos=11): length ramp = (11-10)/10 * 10 = 1.0
    let block_len = 8usize;
    let base_logits: Vec<f32> = (0..block_len * vocab_size)
        .map(|i| ((i % 29) as f32) * 0.37 - 5.1)
        .collect();

    let mut got = base_logits.clone();
    let mut want = base_logits.clone();
    state.apply_to_block(&mut got, None, mask_id).unwrap();
    reference_sampling_clover_apply(
        &mut want,
        vocab_size,
        &ref_counts,
        5,
        &params,
        None,
        mask_id,
    );
    for (idx, (&g, &w)) in got.iter().zip(want.iter()).enumerate() {
        assert!(
            (g - w).abs() <= 1e-6,
            "mismatch at idx {idx}: got {g}, want {w}"
        );
    }

    // Verify greedy argmax (T = 0) respects penalties identically:
    // Make token 10 highest pre-penalty, token 14 second highest; penalty drops token 10 below 14.
    // (Keep think_end_id low so think_end_bias doesn't overtake token 14 here.)
    let mut t0_logits = vec![0.0f32; vocab_size];
    t0_logits[think_end_id as usize] = -20.0;
    t0_logits[10] = 2.0; // count=2 -> 2.0 - 0.7 - 0.9 = 0.4 -> /1.05 = 0.38095
    t0_logits[14] = 1.0; // unseen -> stays 1.0
    assert_eq!(CloverPenaltyState::greedy_argmax(&t0_logits), Some(10));
    state.apply_to_logits(&mut t0_logits).unwrap();
    assert_eq!(CloverPenaltyState::greedy_argmax(&t0_logits), Some(14));
    // Also verify think_end_bias boosts think_end_id to win greedy argmax at T = 0 when near threshold:
    let mut t0_think = vec![0.0f32; vocab_size];
    t0_think[think_end_id as usize] = -1.0; // +5.0 bias at pos=6 -> 4.0
    t0_think[14] = 2.0;
    assert_eq!(CloverPenaltyState::greedy_argmax(&t0_think), Some(14));
    state.apply_to_logits(&mut t0_think).unwrap();
    assert_eq!(
        CloverPenaltyState::greedy_argmax(&t0_think),
        Some(think_end_id)
    );

    // Verify visible </think> in uncommitted block suppresses think_end_bias for the block.
    let mut got_vis = base_logits[..vocab_size].to_vec();
    let mut want_vis = got_vis.clone();
    let block_with_close = [mask_id, think_end_id];
    state
        .apply_to_block(&mut got_vis, Some(&block_with_close), mask_id)
        .unwrap();
    reference_sampling_clover_apply(
        &mut want_vis,
        vocab_size,
        &ref_counts,
        5,
        &params,
        Some(&block_with_close),
        mask_id,
    );
    assert!((got_vis[think_end_id as usize] - base_logits[think_end_id as usize]).abs() < 1e-6);
    for (g, w) in got_vis.iter().zip(want_vis.iter()) {
        assert!((g - w).abs() <= 1e-6);
    }

    // Commit </think> -> permanently suppresses dllm_think_end_bias even when block=None.
    state.record_committed(think_end_id);
    ref_counts[think_end_id as usize] += 1;
    assert!(state.has_committed_think_end());
    let mut got_after_close = base_logits[..vocab_size].to_vec();
    let mut want_after_close = got_after_close.clone();
    state
        .apply_to_block(&mut got_after_close, None, mask_id)
        .unwrap();
    reference_sampling_clover_apply(
        &mut want_after_close,
        vocab_size,
        &ref_counts,
        6,
        &params,
        None,
        mask_id,
    );
    for (g, w) in got_after_close.iter().zip(want_after_close.iter()) {
        assert!((g - w).abs() <= 1e-6);
    }

    // Advance past length_penalty saturation (committed_len = 25 -> pos >= 26 > 10 + 10 = 20).
    for _ in 0..19 {
        state.record_committed(30);
        ref_counts[30] += 1;
    }
    let mut got_sat = vec![0.0f32; vocab_size];
    state.apply_to_logits(&mut got_sat).unwrap();
    assert!((got_sat[eos_id as usize] - 10.0).abs() <= 1e-6);
    assert!((got_sat[stop_id as usize] - 10.0).abs() <= 1e-6);

    // Thinking disabled suppresses dllm_think_end_bias from step 0.
    let mut no_think_params = params;
    no_think_params.thinking_enabled = false;
    let mut no_think = CloverPenaltyState::new(no_think_params, vocab_size).unwrap();
    for _ in 0..6 {
        no_think.record_committed(12);
    }
    let mut got_no_think = vec![0.0f32; vocab_size];
    no_think.apply_to_logits(&mut got_no_think).unwrap();
    assert_eq!(got_no_think[think_end_id as usize], 0.0);

    // Verify helper bf16 roundtrip sanity too.
    assert!((bf16_to_f32(f32_to_bf16_rne(0.95)) - 0.94921875).abs() < 1e-6);
}
