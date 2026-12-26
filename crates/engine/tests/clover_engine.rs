#![forbid(unsafe_code)]

//! Integration tests for `CloverResident` (`clover_moe`):
//! 1. `CloverEngineConfig` CLI + `GENIE_CLOVER_*` env validation (positive & negative controls).
//! 2. `AR` (`width = 1`) vs `Self-Speculative (exact)` 100.0% greedy parity on `c = 1` & `c = 4`
//!    concurrent heterogeneous prompts, smooth SSE chunks, `StopString`, `Eos`, `max_tokens`,
//!    and `ignore_eos = true` without `dllm_length_penalty` bias.
//! 3. `Entropy` acceptance mode, reduced `verify_top_k`, `GENIE_CLOVER_PENALTIES=off` vs `on`,
//!    and `Stream::cancel()` cleanup without affecting concurrent siblings.
//! 4. Hot `RadixCache` hit, hot eviction -> SSD `ColdTier` spill -> cold restore, fresh-instance
//!    restart recovery (`Engine::shutdown()` flush), corrupt `.pay` fail-open recovery,
//!    `--no-prefix-cache-cold` (`cold_dir: None`), and `cold_dir_optional` fallback vs fail-fast.
//! 5. NVMe `MoeSlotPool` streamed MoE (`CappedBytes`) 100.0% greedy parity vs `FullResident`,
//!    and `KvFormat::Int8` + `CachedStateFormat::Int8` (`Int8B32`) generation + prefix restore.

use std::collections::HashMap;

use clover::CloverMoeConfig;
use engine::{
    CloverAcceptanceMode, CloverEngineConfig, EngineError, EngineOpenOptions,
    CLOVER_ACCEPTANCE_ENV, CLOVER_PENALTIES_ENV, CLOVER_VERIFY_EXPERTS_ENV,
};
use metal::nn::response_verify::VerifyAcceptMode;

#[cfg(feature = "device-tests")]
use std::fs;
#[cfg(feature = "device-tests")]
use std::path::{Path, PathBuf};
#[cfg(feature = "device-tests")]
use std::sync::atomic::{AtomicU64, Ordering};

#[cfg(feature = "device-tests")]
use clover::{f32_to_bf16_rne, CloverCachedStateFormat, CloverStateLayout, CloverWeights};
#[cfg(feature = "device-tests")]
use engine::{
    ActivationFormat, CachedStateFormat, DecodeMlp, Engine, EngineConfig, ExpertResidencyPolicy,
    FinishReason, GenerationRequest, KvFormat, PrefixCacheConfig, SamplingOverrides, StreamEvent,
};

fn sample_clover_config() -> CloverMoeConfig {
    let raw = r#"{
        "model_type": "clover_moe",
        "architectures": ["CloverMoeModelLM"],
        "hidden_size": 64,
        "num_hidden_layers": 4,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 32,
        "vocab_size": 512,
        "max_position_embeddings": 4096,
        "rms_norm_eps": 1e-6,
        "full_attention_interval": 4,
        "layer_types": ["linear_attention", "linear_attention", "linear_attention", "full_attention"],
        "linear_num_key_heads": 2,
        "linear_num_value_heads": 4,
        "linear_key_head_dim": 16,
        "linear_value_head_dim": 16,
        "linear_conv_kernel_dim": 4,
        "num_experts": 8,
        "num_experts_per_tok": 4,
        "moe_intermediate_size": 64,
        "shared_expert_intermediate_size": 64,
        "num_shared_experts": 1,
        "block_size": 16,
        "mask_token_id": 270,
        "moe_block_coreset_enabled": true,
        "moe_block_coreset_top_p": 0.9,
        "rope_parameters": {
            "rope_type": "default",
            "rope_theta": 10000000.0,
            "partial_rotary_factor": 0.25
        }
    }"#;
    CloverMoeConfig::from_json_str(raw).expect("valid sample clover config")
}

// ---------------------------------------------------------------------------
// Test 1: Pure (device-free) CloverEngineConfig & GENIE_CLOVER_* validation
// ---------------------------------------------------------------------------

#[test]
fn clover_config_env_validation_positive_and_negative() {
    let cfg = sample_clover_config();
    let empty_env = |_k: &str| -> Option<String> { None };

    // Default policy: Entropy (ratio=0.9, delta=0.6), width=16, e=num_experts_per_tok(4), coreset=0.9, penalties=on.
    let def = CloverEngineConfig::resolve_with_env(&cfg, &EngineOpenOptions::default(), &empty_env)
        .expect("default config resolves");
    assert!(def.penalties_enabled);
    assert!(!def.spec_width_pinned);
    let spec = def.spec.expect("self-spec enabled by default");
    assert_eq!(spec.accept_mode, VerifyAcceptMode::Entropy);
    assert!((spec.entropy_ratio - 0.9).abs() < 1e-6);
    assert!((spec.entropy_delta - 0.6).abs() < 1e-6);
    assert_eq!(spec.width, 16);
    assert_eq!(spec.verify_top_k, 4);
    assert!(spec.coreset_enabled);
    assert!((spec.coreset_top_p - 0.9).abs() < 1e-6);

    // --no-speculative disables self-spec cleanly.
    let no_spec = CloverEngineConfig::resolve_with_env(
        &cfg,
        &EngineOpenOptions::default().with_disable_speculative(true),
        &empty_env,
    )
    .expect("disable_speculative resolves");
    assert!(no_spec.spec.is_none());
    assert!(!no_spec.spec_width_pinned);
    assert!(no_spec.penalties_enabled);

    // Explicit env vars: exact, verify_experts=6, penalties=off.
    let env_map: HashMap<&str, &str> = HashMap::from([
        (CLOVER_ACCEPTANCE_ENV, "  EXACT "),
        (CLOVER_VERIFY_EXPERTS_ENV, "6"),
        (CLOVER_PENALTIES_ENV, "off"),
    ]);
    let env_fn = |k: &str| env_map.get(k).map(|s| (*s).to_string());
    let custom = CloverEngineConfig::resolve_with_env(&cfg, &EngineOpenOptions::default(), &env_fn)
        .expect("custom env resolves");
    assert!(!custom.penalties_enabled);
    assert!(!custom.spec_width_pinned);
    let custom_spec = custom.spec.expect("self-spec enabled");
    assert_eq!(custom_spec.accept_mode, VerifyAcceptMode::Exact);
    assert_eq!(custom_spec.verify_top_k, 6);

    // EngineOpenOptions overrides take precedence over env vars.
    let overridden = CloverEngineConfig::resolve_with_env(
        &cfg,
        &EngineOpenOptions::default()
            .with_clover_acceptance(CloverAcceptanceMode::Entropy)
            .with_clover_verify_experts(2)
            .with_clover_penalties(true),
        &env_fn,
    )
    .expect("options override env");
    assert!(overridden.penalties_enabled);
    assert!(!overridden.spec_width_pinned);
    assert_eq!(
        overridden.spec.unwrap().accept_mode,
        VerifyAcceptMode::Entropy
    );
    assert_eq!(overridden.spec.unwrap().verify_top_k, 2);

    // --speculative-max-proposals width mapping, explicit pin flag, and clamping: 1->2, 7->8, 15->16, 32->16.
    for (proposals, expected_width) in [(1, 2), (7, 8), (15, 16), (32, 16)] {
        let resolved = CloverEngineConfig::resolve_with_env(
            &cfg,
            &EngineOpenOptions::default().with_speculative_max_proposals(Some(proposals)),
            &empty_env,
        )
        .expect("proposals resolve");
        assert!(resolved.spec_width_pinned);
        assert_eq!(resolved.spec.unwrap().width, expected_width);
    }

    // Negative controls: bad acceptance, verify_experts=0, verify_experts>num_experts, bad penalties, 0 proposals.
    let bad_accept = |k: &str| (k == CLOVER_ACCEPTANCE_ENV).then(|| "bogus".to_string());
    let err =
        CloverEngineConfig::resolve_with_env(&cfg, &EngineOpenOptions::default(), &bad_accept)
            .expect_err("bogus acceptance must fail");
    assert!(
        matches!(err, EngineError::InvalidConfig(ref m) if m.contains(CLOVER_ACCEPTANCE_ENV)),
        "unexpected error: {err:?}"
    );

    let zero_experts = |k: &str| (k == CLOVER_VERIFY_EXPERTS_ENV).then(|| "0".to_string());
    let err =
        CloverEngineConfig::resolve_with_env(&cfg, &EngineOpenOptions::default(), &zero_experts)
            .expect_err("zero verify_experts must fail");
    assert!(
        matches!(err, EngineError::InvalidConfig(ref m) if m.contains(CLOVER_VERIFY_EXPERTS_ENV)),
        "unexpected error: {err:?}"
    );

    let too_many_experts = |k: &str| (k == CLOVER_VERIFY_EXPERTS_ENV).then(|| "9".to_string());
    let err = CloverEngineConfig::resolve_with_env(
        &cfg,
        &EngineOpenOptions::default(),
        &too_many_experts,
    )
    .expect_err("verify_experts > num_experts must fail");
    assert!(
        matches!(err, EngineError::InvalidConfig(ref m) if m.contains(CLOVER_VERIFY_EXPERTS_ENV)),
        "unexpected error: {err:?}"
    );

    let bad_penalties = |k: &str| (k == CLOVER_PENALTIES_ENV).then(|| "maybe".to_string());
    let err =
        CloverEngineConfig::resolve_with_env(&cfg, &EngineOpenOptions::default(), &bad_penalties)
            .expect_err("bad penalties must fail");
    assert!(
        matches!(err, EngineError::InvalidConfig(ref m) if m.contains(CLOVER_PENALTIES_ENV)),
        "unexpected error: {err:?}"
    );

    let zero_prop = CloverEngineConfig::resolve_with_env(
        &cfg,
        &EngineOpenOptions::default().with_speculative_max_proposals(Some(0)),
        &empty_env,
    )
    .expect_err("0 proposals must fail");
    assert!(matches!(zero_prop, EngineError::InvalidConfig(_)));
}

// ---------------------------------------------------------------------------
// Metal GPU test fixture & helpers (`#[cfg(feature = "device-tests")]`)
// ---------------------------------------------------------------------------

#[cfg(feature = "device-tests")]
mod gpu_tests {
    use super::*;

    static TEMP_COUNTER: AtomicU64 = AtomicU64::new(0);

    const TOK_EOS_IM_END: u32 = 264;
    const TOK_EOS_ENDOFTEXT: u32 = 265;
    const TOK_IM_START: u32 = 266;
    const TOK_THINK_OPEN: u32 = 267;
    const TOK_THINK_CLOSE: u32 = 268;
    const TOK_TOOL_OPEN: u32 = 269;
    const TOK_MASK: u32 = 270;
    const TOK_TOOL_CLOSE: u32 = 271;

    struct TempDir {
        path: PathBuf,
    }

    impl TempDir {
        fn new(prefix: &str) -> Self {
            let id = TEMP_COUNTER.fetch_add(1, Ordering::Relaxed);
            let path = std::env::temp_dir().join(format!(
                "genie-clover-engine-{prefix}-{}-{id}",
                std::process::id()
            ));
            let _ = fs::remove_dir_all(&path);
            fs::create_dir_all(&path).expect("create temp dir");
            Self { path }
        }

        fn path(&self) -> &Path {
            &self.path
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.path);
        }
    }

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

    fn write_safetensors(path: &Path, tensors: &[RawTensor]) {
        let mut header = serde_json::Map::new();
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

    fn write_clover_tokenizer(dir: &Path) {
        let mut vocab = serde_json::Map::new();
        let mut extra = 0u32;
        for b in 0u16..=255 {
            let byte = b as u8;
            let ch = if matches!(byte, 33..=126 | 161..=172 | 174..=255) {
                char::from(byte)
            } else {
                let c = char::from_u32(256 + extra).expect("unicode scalar");
                extra += 1;
                c
            };
            vocab.insert(ch.to_string(), serde_json::json!(b));
        }
        let doc = serde_json::json!({
            "version": "1.0",
            "added_tokens": [
                {"id": TOK_EOS_IM_END, "content": "<|im_end|>", "special": true, "normalized": false},
                {"id": TOK_EOS_ENDOFTEXT, "content": "<|endoftext|>", "special": true, "normalized": false},
                {"id": TOK_IM_START, "content": "<|im_start|>", "special": true, "normalized": false},
                {"id": TOK_THINK_OPEN, "content": "<think>", "special": true, "normalized": false},
                {"id": TOK_THINK_CLOSE, "content": "</think>", "special": true, "normalized": false},
                {"id": TOK_TOOL_OPEN, "content": "<tool_call>", "special": true, "normalized": false},
                {"id": TOK_MASK, "content": "<|mask|>", "special": true, "normalized": false},
                {"id": TOK_TOOL_CLOSE, "content": "</tool_call>", "special": true, "normalized": false}
            ],
            "normalizer": null,
            "pre_tokenizer": {
                "type": "ByteLevel",
                "add_prefix_space": false,
                "trim_offsets": true,
                "use_regex": false
            },
            "post_processor": null,
            "decoder": {
                "type": "ByteLevel",
                "add_prefix_space": false,
                "trim_offsets": true,
                "use_regex": false
            },
            "model": {
                "type": "BPE",
                "vocab": vocab,
                "merges": []
            }
        });
        fs::write(
            dir.join("tokenizer.json"),
            serde_json::to_vec(&doc).unwrap(),
        )
        .unwrap();
    }

    fn write_clover_chat_template(dir: &Path) {
        let tpl = r##"{%- if tools -%}
{{- '<|im_start|>system\n' -}}
{%- if messages[0].role == 'system' -%}{{- messages[0].content + '\n\n' -}}{%- endif -%}
{{- "# Tools\n\nYou have access to the following functions:\n\n<tools>" -}}
{%- for tool in tools -%}{{- "\n" -}}{{- tool | tojson -}}{%- endfor -%}
{{- "\n</tools>\n\nIf you choose to call a function ONLY reply in the following format:\n<tool_call>\n<function=example_function_name>\n<parameter=example_parameter_1>\nvalue_1\n</parameter>\n</function>\n</tool_call><|im_end|>\n" -}}
{%- elif messages[0].role == 'system' -%}
{{- '<|im_start|>system\n' + messages[0].content + '<|im_end|>\n' -}}
{%- endif -%}
{%- for message in messages -%}
{%- if message.role == 'user' -%}
{{- '<|im_start|>user\n' + message.content + '<|im_end|>\n' -}}
{%- elif message.role == 'assistant' -%}
{{- '<|im_start|>assistant\n' -}}
{%- if message.reasoning_content -%}{{- '<think>\n' + message.reasoning_content + '\n</think>\n\n' -}}{%- endif -%}
{%- if message.content -%}{{- message.content -}}{%- endif -%}
{{- '<|im_end|>\n' -}}
{%- elif message.role == 'tool' -%}
{{- '<|im_start|>user\n<tool_response>\n' + message.content + '\n</tool_response><|im_end|>\n' -}}
{%- endif -%}
{%- endfor -%}
{%- if add_generation_prompt -%}
{{- '<|im_start|>assistant\n' -}}
{%- if enable_thinking is defined and enable_thinking is false -%}
{{- '<think>\n\n</think>\n\n' -}}
{%- else -%}
{{- '<think>\n' -}}
{%- endif -%}
{%- endif -%}"##;
        fs::write(dir.join("chat_template.jinja"), tpl).unwrap();
    }

    struct MiniCloverOptions {
        seed: u64,
        presence_penalty: f32,
        repetition_penalty: f32,
        dllm_length_penalty: f32,
        dllm_length_penalty_start: usize,
        dllm_length_penalty_window: usize,
        boost_ascii_only: bool,
        boost_eos_after_ascii: bool,
    }

    impl Default for MiniCloverOptions {
        fn default() -> Self {
            Self {
                seed: 42,
                presence_penalty: 0.9,
                repetition_penalty: 1.05,
                dllm_length_penalty: 0.0,
                dllm_length_penalty_start: 8192,
                dllm_length_penalty_window: 8192,
                boost_ascii_only: true,
                boost_eos_after_ascii: false,
            }
        }
    }

    fn build_mini_clover_dir(tag: &str, opts: MiniCloverOptions) -> TempDir {
        let dir = TempDir::new(tag);
        let vocab = 512usize;
        let h = 64usize;
        let num_layers = 4usize;
        let qh = 4usize;
        let kvh = 2usize;
        let hd = 32usize;
        let kh = 2usize;
        let vh = 4usize;
        let kd = 16usize;
        let vd = 16usize;
        let k_dim = 4usize;
        let conv_dim = 2 * kh * kd + vh * vd;
        let val_dim = vh * vd;
        let num_experts = 8usize;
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
            "max_position_embeddings": 4096,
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
            "mask_token_id": TOK_MASK,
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
            "eos_token_id": [TOK_EOS_IM_END, TOK_EOS_ENDOFTEXT]
        });
        fs::write(
            dir.path().join("config.json"),
            serde_json::to_string_pretty(&config_json).unwrap(),
        )
        .unwrap();

        let gen_json = serde_json::json!({
            "do_sample": false,
            "temperature": 1.0,
            "eos_token_id": [TOK_EOS_IM_END, TOK_EOS_ENDOFTEXT],
            "presence_penalty": opts.presence_penalty,
            "frequency_penalty": 0.0,
            "repetition_penalty": opts.repetition_penalty,
            "dllm_length_penalty": opts.dllm_length_penalty,
            "dllm_length_penalty_start": opts.dllm_length_penalty_start,
            "dllm_length_penalty_window": opts.dllm_length_penalty_window,
            "dllm_think_end_bias": 0.0,
            "dllm_think_end_start": 4096,
            "dllm_think_end_window": 4096,
            "dllm_think_end_token_id": TOK_THINK_CLOSE
        });
        fs::write(
            dir.path().join("generation_config.json"),
            serde_json::to_string_pretty(&gen_json).unwrap(),
        )
        .unwrap();

        write_clover_tokenizer(dir.path());
        write_clover_chat_template(dir.path());

        let mut rng = DetRng::new(opts.seed);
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
                let logit_scale: Vec<f32> =
                    (0..vh).map(|_| 8.0 + rng.next_f32_signed(2.0)).collect();
                let hist_bias: Vec<f32> = (0..vh).map(|_| 4.0 + rng.next_f32_signed(1.0)).collect();
                let hist_c: Vec<f32> = (0..vh).map(|_| 1.0 + rng.next_f32_signed(0.3)).collect();
                let gdn_norm_1c: Vec<f32> =
                    (0..vd).map(|_| 1.0 + rng.next_f32_signed(0.08)).collect();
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

        let mut lm_head = rng.vec_f32(vocab * h, 0.35);
        if opts.boost_ascii_only {
            // Keep generated tokens cleanly inside printable lowercase ASCII (`a..=z`, 97..=122)
            // so decoded text is readable UTF-8 and deterministic stop strings are easy to test.
            for row in 0..vocab {
                let keep = (97..=122).contains(&row)
                    || (opts.boost_eos_after_ascii && row == TOK_EOS_IM_END as usize);
                if !keep {
                    for col in 0..h {
                        lm_head[row * h + col] *= 0.01;
                    }
                }
            }
        }
        tensors.push(raw_bf16("lm_head.weight", vec![vocab, h], &lm_head));

        write_safetensors(&dir.path().join("model.safetensors"), &tensors);
        dir
    }

    fn base_engine_config(
        context: usize,
        max_concurrency: usize,
        prefix_cache: Option<PrefixCacheConfig>,
    ) -> EngineConfig {
        EngineConfig {
            context,
            queue_capacity: 16,
            max_concurrency,
            ignore_model_generation_config: false,
            overrides: SamplingOverrides::default(),
            prefix_cache,
            speculative: None,
            disable_ane_accelerate: true,
            kv_format: KvFormat::Bf16,
            kv_pool_bytes: None,
            activation_format: ActivationFormat::Bf16,
            gpu_keepalive: false,
            max_images: engine::DEFAULT_MAX_IMAGES,
            extra_gguf_shards: Vec::new(),
            mmproj_path: None,
            disable_vision: false,
        }
    }

    fn collect_stream(stream: engine::Stream) -> (Vec<String>, String, engine::Outcome) {
        let mut chunks = Vec::new();
        let mut text = String::new();
        while let Some(event) = stream.next_event() {
            match event {
                StreamEvent::Chunk { text: chunk } => {
                    text.push_str(&chunk);
                    chunks.push(chunk);
                }
                StreamEvent::Done(outcome) => return (chunks, text, outcome),
                StreamEvent::Failed(err) => panic!("unexpected stream failure: {err:?}"),
            }
        }
        panic!("stream ended without Done");
    }

    // -----------------------------------------------------------------------
    // Test 2: AR vs Self-Speculative (exact) 100.0% parity (c=1 & c=4), SSE,
    // StopString, EOS truncation, max_tokens, and ignore_eos without length ramp
    // -----------------------------------------------------------------------

    #[test]
    fn clover_ar_vs_self_spec_exact_parity_single_and_concurrent_sse() {
        let model_dir = build_mini_clover_dir(
            "parity-sse",
            MiniCloverOptions {
                seed: 101,
                presence_penalty: 0.9,
                repetition_penalty: 1.05,
                dllm_length_penalty: 0.0,
                ..Default::default()
            },
        );

        let ar_engine = Engine::open_with_options(
            model_dir.path(),
            base_engine_config(1024, 4, None),
            DecodeMlp::default(),
            EngineOpenOptions::default()
                .with_disable_speculative(true)
                .with_clover_penalties(true),
        )
        .expect("open AR clover engine");

        let spec_engine = Engine::open_with_options(
            model_dir.path(),
            base_engine_config(1024, 4, None),
            DecodeMlp::default(),
            EngineOpenOptions::default()
                .with_speculative_max_proposals(Some(7)) // width = 8
                .with_clover_acceptance(CloverAcceptanceMode::Exact)
                .with_clover_verify_experts(4)
                .with_clover_penalties(true),
        )
        .expect("open Exact self-spec clover engine");

        // (a) Single-request (c = 1) greedy parity + smooth SSE chunk delivery + exact max_tokens cap.
        let mut req_single = GenerationRequest::from_prompt("hello clover world");
        req_single.max_tokens = Some(20);
        req_single.sampling.temperature = Some(0.0);

        let (ar_chunks, ar_text, ar_out) =
            collect_stream(ar_engine.submit(req_single.clone()).expect("submit AR"));
        let (sp_chunks, sp_text, sp_out) =
            collect_stream(spec_engine.submit(req_single).expect("submit spec"));

        assert_eq!(ar_text, sp_text, "c=1 AR vs exact self-spec text mismatch");
        assert_eq!(ar_out.generated_tokens, 20);
        assert_eq!(sp_out.generated_tokens, 20);
        assert_eq!(ar_out.finish_reason, FinishReason::MaxTokens);
        assert_eq!(sp_out.finish_reason, FinishReason::MaxTokens);
        assert!(
            !ar_chunks.is_empty() && !sp_chunks.is_empty(),
            "SSE chunks must stream incrementally"
        );

        // (b) StopString truncation: pick a 2-char substring mid-output; verify stop never emitted
        //     and zero post-stop tokens leak in either AR or self-spec.
        assert!(ar_text.len() >= 10, "expected >= 10 chars, got {ar_text:?}");
        let stop_slice = ar_text[5..7].to_string();
        let expected_prefix = ar_text.split(&stop_slice).next().unwrap().to_string();
        let mut stop_req = GenerationRequest::from_prompt("hello clover world");
        stop_req.max_tokens = Some(20);
        stop_req.stop = Some(vec![stop_slice.clone()]);
        stop_req.sampling.temperature = Some(0.0);

        let (_, ar_stop_text, ar_stop_out) =
            collect_stream(ar_engine.submit(stop_req.clone()).expect("submit AR stop"));
        let (_, sp_stop_text, sp_stop_out) =
            collect_stream(spec_engine.submit(stop_req).expect("submit spec stop"));
        assert_eq!(ar_stop_out.finish_reason, FinishReason::StopString);
        assert_eq!(sp_stop_out.finish_reason, FinishReason::StopString);
        assert_eq!(
            ar_stop_out.stop_string.as_deref(),
            Some(stop_slice.as_str())
        );
        assert_eq!(
            sp_stop_out.stop_string.as_deref(),
            Some(stop_slice.as_str())
        );
        assert!(!ar_stop_text.contains(&stop_slice));
        assert!(!sp_stop_text.contains(&stop_slice));
        assert_eq!(ar_stop_text, expected_prefix);
        assert_eq!(sp_stop_text, expected_prefix);

        // (c) Concurrent (c = 4) heterogeneous prompts greedy parity.
        let prompts = [
            "alpha beta gamma delta",
            "the quick brown fox jumps over the lazy dog",
            "0123456789 rust metal clover diffusion",
            "short",
        ];
        let ar_streams: Vec<_> = prompts
            .iter()
            .map(|p| {
                let mut r = GenerationRequest::from_prompt(*p);
                r.max_tokens = Some(16);
                r.sampling.temperature = Some(0.0);
                ar_engine.submit(r).expect("submit AR concurrent")
            })
            .collect();
        let sp_streams: Vec<_> = prompts
            .iter()
            .map(|p| {
                let mut r = GenerationRequest::from_prompt(*p);
                r.max_tokens = Some(16);
                r.sampling.temperature = Some(0.0);
                spec_engine.submit(r).expect("submit spec concurrent")
            })
            .collect();

        for (i, (ar_s, sp_s)) in ar_streams.into_iter().zip(sp_streams).enumerate() {
            let (_, t_ar, o_ar) = collect_stream(ar_s);
            let (_, t_sp, o_sp) = collect_stream(sp_s);
            assert_eq!(
                t_ar, t_sp,
                "c=4 lane {i} AR vs exact self-spec text mismatch"
            );
            assert_eq!(
                o_ar.generated_tokens, o_sp.generated_tokens,
                "c=4 lane {i} token count mismatch"
            );
            assert_eq!(o_ar.generated_tokens, 16);
        }

        ar_engine.shutdown();
        spec_engine.shutdown();

        // (d) EOS truncation (zero post-EOS tokens leaked) AND ignore_eos=true continuing past EOS
        //     without receiving dllm_length_penalty bias.
        let eos_dir = build_mini_clover_dir(
            "eos-length-ramp",
            MiniCloverOptions {
                seed: 202,
                presence_penalty: 0.0,
                repetition_penalty: 1.0,
                // Huge length penalty starting at pos=1 guarantees EOS fires immediately when
                // ignore_eos=false, while ignore_eos=true must suppress the length ramp and
                // generate full max_tokens cleanly!
                dllm_length_penalty: 500.0,
                dllm_length_penalty_start: 1,
                dllm_length_penalty_window: 1,
                boost_ascii_only: true,
                boost_eos_after_ascii: true,
            },
        );
        let eos_engine = Engine::open_with_options(
            eos_dir.path(),
            base_engine_config(512, 2, None),
            DecodeMlp::default(),
            EngineOpenOptions::default()
                .with_speculative_max_proposals(Some(7))
                .with_clover_acceptance(CloverAcceptanceMode::Exact)
                .with_clover_penalties(true),
        )
        .expect("open EOS ramp engine");

        let mut req_eos = GenerationRequest::from_prompt("trigger eos quickly");
        req_eos.max_tokens = Some(16);
        req_eos.sampling.temperature = Some(0.0);
        let (_, eos_text, eos_out) =
            collect_stream(eos_engine.submit(req_eos).expect("submit eos"));
        assert_eq!(eos_out.finish_reason, FinishReason::Eos);
        assert!(
            eos_out.generated_tokens < 16,
            "strong dllm_length_penalty must trigger EOS before max_tokens (got {})",
            eos_out.generated_tokens
        );
        assert!(
            !eos_text.contains("<|im_end|>"),
            "EOS token text must never be emitted: {eos_text:?}"
        );

        let mut req_ignore_eos = GenerationRequest::from_prompt("trigger eos quickly");
        req_ignore_eos.max_tokens = Some(12);
        req_ignore_eos.ignore_eos = true;
        req_ignore_eos.sampling.temperature = Some(0.0);
        let (_, _, ignore_out) = collect_stream(
            eos_engine
                .submit(req_ignore_eos)
                .expect("submit ignore_eos"),
        );
        assert_eq!(ignore_out.finish_reason, FinishReason::MaxTokens);
        assert_eq!(ignore_out.generated_tokens, 12);

        eos_engine.shutdown();
    }

    // -----------------------------------------------------------------------
    // Test 3: Entropy mode, reduced verify_top_k, penalties=off vs on, cancel
    // -----------------------------------------------------------------------

    #[test]
    fn clover_entropy_verify_experts_penalties_off_and_cancel() {
        let model_dir = build_mini_clover_dir(
            "entropy-penalties-cancel",
            MiniCloverOptions {
                seed: 303,
                presence_penalty: 1.5,
                repetition_penalty: 1.4,
                dllm_length_penalty: 0.0,
                ..Default::default()
            },
        );

        // (a) Entropy mode + reduced verify_top_k (2 out of 8 experts).
        let entropy_engine = Engine::open_with_options(
            model_dir.path(),
            base_engine_config(1024, 4, None),
            DecodeMlp::default(),
            EngineOpenOptions::default()
                .with_speculative_max_proposals(Some(7))
                .with_clover_acceptance(CloverAcceptanceMode::Entropy)
                .with_clover_verify_experts(2)
                .with_clover_penalties(true),
        )
        .expect("open entropy e=2 engine");

        let mut req = GenerationRequest::from_prompt("entropy verify test prompt");
        req.max_tokens = Some(20);
        req.sampling.temperature = Some(0.0);
        let (_, entropy_text, entropy_out) =
            collect_stream(entropy_engine.submit(req.clone()).expect("submit entropy"));
        assert_eq!(entropy_out.generated_tokens, 20);
        assert_eq!(entropy_out.finish_reason, FinishReason::MaxTokens);
        assert!(!entropy_text.is_empty());

        // (d) Stream::cancel() terminates an in-flight request cleanly without affecting sibling.
        let mut long_req = GenerationRequest::from_prompt("long cancelled request");
        long_req.max_tokens = Some(200);
        long_req.sampling.temperature = Some(0.0);
        let mut sibling_req = GenerationRequest::from_prompt("healthy concurrent sibling");
        sibling_req.max_tokens = Some(16);
        sibling_req.sampling.temperature = Some(0.0);

        let cancel_stream = entropy_engine.submit(long_req).expect("submit cancel");
        let sibling_stream = entropy_engine.submit(sibling_req).expect("submit sibling");
        cancel_stream.cancel();

        let mut saw_cancelled = false;
        while let Some(ev) = cancel_stream.next_event() {
            if let StreamEvent::Done(out) = ev {
                saw_cancelled = out.finish_reason == FinishReason::Cancelled;
                break;
            }
        }
        assert!(
            saw_cancelled,
            "cancelled stream must finish with FinishReason::Cancelled"
        );

        let (_, sibling_text, sibling_out) = collect_stream(sibling_stream);
        assert_eq!(sibling_out.finish_reason, FinishReason::MaxTokens);
        assert_eq!(sibling_out.generated_tokens, 16);
        assert!(!sibling_text.is_empty());

        entropy_engine.shutdown();

        // (c) GENIE_CLOVER_PENALTIES=off matches zero-penalty greedy baseline and differs from on.
        let pen_on_engine = Engine::open_with_options(
            model_dir.path(),
            base_engine_config(1024, 2, None),
            DecodeMlp::default(),
            EngineOpenOptions::default()
                .with_disable_speculative(true)
                .with_clover_penalties(true),
        )
        .expect("open penalties=on engine");
        let pen_off_engine = Engine::open_with_options(
            model_dir.path(),
            base_engine_config(1024, 2, None),
            DecodeMlp::default(),
            EngineOpenOptions::default()
                .with_disable_speculative(true)
                .with_clover_penalties(false),
        )
        .expect("open penalties=off engine");
        let mut ignore_gc_cfg = base_engine_config(1024, 2, None);
        ignore_gc_cfg.ignore_model_generation_config = true;
        let baseline_engine = Engine::open_with_options(
            model_dir.path(),
            ignore_gc_cfg,
            DecodeMlp::default(),
            EngineOpenOptions::default().with_disable_speculative(true),
        )
        .expect("open zero-penalty baseline engine");

        let mut p_req = GenerationRequest::from_prompt("penalties comparison prompt");
        p_req.max_tokens = Some(24);
        p_req.sampling.temperature = Some(0.0);
        let (_, text_on, _) = collect_stream(pen_on_engine.submit(p_req.clone()).unwrap());
        let (_, text_off, _) = collect_stream(pen_off_engine.submit(p_req.clone()).unwrap());
        let (_, text_base, _) = collect_stream(baseline_engine.submit(p_req).unwrap());

        assert_eq!(
            text_off, text_base,
            "GENIE_CLOVER_PENALTIES=off must match zero-penalty greedy baseline"
        );
        assert_ne!(
            text_on, text_off,
            "strong presence/repetition penalties=on must diverge from penalties=off"
        );

        pen_on_engine.shutdown();
        pen_off_engine.shutdown();
        baseline_engine.shutdown();
    }

    // -----------------------------------------------------------------------
    // Test 4: Hot RadixCache, Hot Eviction -> SSD ColdTier Spill -> Cold Restore,
    // Fresh-Instance Restart Recovery, Corrupt `.pay` Fail-Open, No-Cold & Optional
    // -----------------------------------------------------------------------

    fn find_pay_files(root: &Path, out: &mut Vec<PathBuf>) {
        let Ok(entries) = fs::read_dir(root) else {
            return;
        };
        for entry in entries.flatten() {
            let p = entry.path();
            if p.is_dir() {
                find_pay_files(&p, out);
            } else if p.extension().and_then(|e| e.to_str()) == Some("pay") {
                out.push(p);
            }
        }
    }

    #[test]
    fn clover_prefix_cache_hot_cold_eviction_corrupt_and_restart_recovery() {
        let model_dir = build_mini_clover_dir(
            "prefix-cache",
            MiniCloverOptions {
                seed: 404,
                presence_penalty: 0.5,
                repetition_penalty: 1.05,
                ..Default::default()
            },
        );
        let cold_dir = TempDir::new("cold-tier");

        // Compute exact byte budget for strictly 1 full 2048-token checkpoint (pages + GDN snapshot).
        let cfg = CloverMoeConfig::from_dir(model_dir.path()).expect("read config");
        let page_size = 32usize;
        let layout = CloverStateLayout::new(
            &cfg,
            4096,
            page_size,
            KvFormat::Bf16,
            CloverCachedStateFormat::ExactF32,
        )
        .expect("layout");
        let one_ckpt_pages = 2048 / page_size;
        let one_ckpt_bytes = (one_ckpt_pages * layout.page_bytes()
            + layout.total_conv_bytes()
            + layout.total_ssm_bytes()) as u64;
        // Strictly enough for 1 checkpoint, strictly less than 2 checkpoints!
        let hot_bytes = one_ckpt_bytes + (one_ckpt_bytes / 2);

        // Build two distinct 2050-token prompts (`>= MIN_RESTORE_TOKENS (2048) + 2`).
        let prompt_a: String = (0..2050)
            .map(|i| char::from(b'a' + (i % 26) as u8))
            .collect();
        let prompt_b: String = (0..2050)
            .map(|i| char::from(b'z' - (i % 26) as u8))
            .collect();

        // (a) Cold uncached baseline (AR & Exact self-spec).
        let uncached_engine = Engine::open_with_options(
            model_dir.path(),
            base_engine_config(4096, 2, None),
            DecodeMlp::default(),
            EngineOpenOptions::default()
                .with_speculative_max_proposals(Some(7))
                .with_clover_acceptance(CloverAcceptanceMode::Exact)
                .with_clover_penalties(true),
        )
        .expect("open uncached engine");
        let mut req_a = GenerationRequest::from_prompt(&prompt_a);
        req_a.max_tokens = Some(12);
        req_a.sampling.temperature = Some(0.0);
        let (_, base_text_a, base_out_a) =
            collect_stream(uncached_engine.submit(req_a.clone()).unwrap());
        assert_eq!(base_out_a.cached_tokens, 0);
        assert_eq!(base_out_a.generated_tokens, 12);
        uncached_engine.shutdown();

        let make_cached_cfg = |cold_path: Option<PathBuf>| -> EngineConfig {
            base_engine_config(
                4096,
                2,
                Some(PrefixCacheConfig {
                    page_size,
                    gdn_chunk: 1,
                    hot_bytes,
                    ttl_ms: 300_000,
                    admission_total_bytes: hot_bytes * 4,
                    admission_session_bytes: hot_bytes * 4,
                    salt: "clover-t6-test".to_string(),
                    cold_dir: cold_path,
                    cold_disk_quota: Some(128 * 1024 * 1024),
                }),
            )
        };

        // (b) Hot RadixCache hit + (c) Hot eviction -> SSD ColdTier spill -> Cold restore.
        let engine_1 = Engine::open_with_options(
            model_dir.path(),
            make_cached_cfg(Some(cold_dir.path().to_path_buf())),
            DecodeMlp::default(),
            EngineOpenOptions::default()
                .with_speculative_max_proposals(Some(7))
                .with_clover_acceptance(CloverAcceptanceMode::Exact)
                .with_clover_penalties(true),
        )
        .expect("open cached engine 1");

        // Run 1: populate Prompt A (cold miss -> stores 2048 tokens).
        let (_, text_a1, out_a1) = collect_stream(engine_1.submit(req_a.clone()).unwrap());
        assert_eq!(text_a1, base_text_a);
        assert_eq!(out_a1.cached_tokens, 0);
        assert_eq!(out_a1.cache_creation_tokens, 2048);

        // Run 2: Hot RadixCache hit on Prompt A (`cached_tokens == 2048`, 100.0% parity).
        let (_, text_a2, out_a2) = collect_stream(engine_1.submit(req_a.clone()).unwrap());
        assert_eq!(text_a2, base_text_a, "hot prefix hit must match baseline");
        assert_eq!(out_a2.cached_tokens, 2048);

        // Run 3: Prompt B evicts Prompt A from hot RAM and spills Prompt A to SSD ColdTier.
        let mut req_b = GenerationRequest::from_prompt(&prompt_b);
        req_b.max_tokens = Some(12);
        req_b.sampling.temperature = Some(0.0);
        let (_, text_b1, out_b1) = collect_stream(engine_1.submit(req_b.clone()).unwrap());
        assert_eq!(out_b1.cached_tokens, 0);
        assert_eq!(out_b1.generated_tokens, 12);

        // Run 4: Re-running Prompt A restores `cached_tokens == 2048` from SSD ColdTier with 100.0% parity!
        let (_, text_a3, out_a3) = collect_stream(engine_1.submit(req_a.clone()).unwrap());
        assert_eq!(
            text_a3, base_text_a,
            "cold-restored Prompt A must match baseline"
        );
        assert_eq!(
            out_a3.cached_tokens, 2048,
            "Prompt A must restore 2048 tokens from SSD ColdTier after hot eviction"
        );

        // (d) Fresh-instance restart recovery: shutdown flushes ColdTier cleanly.
        engine_1.shutdown();
        drop(engine_1);

        let engine_2 = Engine::open_with_options(
            model_dir.path(),
            make_cached_cfg(Some(cold_dir.path().to_path_buf())),
            DecodeMlp::default(),
            EngineOpenOptions::default()
                .with_speculative_max_proposals(Some(7))
                .with_clover_acceptance(CloverAcceptanceMode::Exact)
                .with_clover_penalties(true),
        )
        .expect("open fresh engine 2 on persisted cold_dir");

        let (_, text_a_restart, out_a_restart) =
            collect_stream(engine_2.submit(req_a.clone()).unwrap());
        assert_eq!(
            text_a_restart, base_text_a,
            "restart-recovered Prompt A must match baseline"
        );
        assert_eq!(
            out_a_restart.cached_tokens, 2048,
            "fresh engine instance must restore 2048 tokens from SSD ColdTier"
        );

        // Also confirm Prompt B survived restart cleanly.
        let (_, text_b_restart, _) = collect_stream(engine_2.submit(req_b).unwrap());
        assert_eq!(text_b_restart, text_b1);

        engine_2.shutdown();
        drop(engine_2);

        // (e) Corrupt-record fail-open: flip bytes in every `.pay` file inside `cold_dir`.
        let mut pay_files = Vec::new();
        find_pay_files(cold_dir.path(), &mut pay_files);
        assert!(
            !pay_files.is_empty(),
            "expected persisted .pay files inside cold_dir"
        );
        for pay in &pay_files {
            let mut data = fs::read(pay).expect("read .pay file");
            assert!(!data.is_empty());
            let mid = data.len() / 2;
            data[mid] ^= 0xFF;
            fs::write(pay, data).expect("write corrupted .pay file");
        }

        let engine_corrupt = Engine::open_with_options(
            model_dir.path(),
            make_cached_cfg(Some(cold_dir.path().to_path_buf())),
            DecodeMlp::default(),
            EngineOpenOptions::default()
                .with_speculative_max_proposals(Some(7))
                .with_clover_acceptance(CloverAcceptanceMode::Exact)
                .with_clover_penalties(true),
        )
        .expect("open engine on corrupted cold_dir");
        let (_, text_a_corrupt, out_a_corrupt) =
            collect_stream(engine_corrupt.submit(req_a.clone()).unwrap());
        assert_eq!(
            out_a_corrupt.cached_tokens, 0,
            "corrupted cold payload must fail open cleanly with cached_tokens == 0"
        );
        assert_eq!(
            text_a_corrupt, base_text_a,
            "fail-open cold prefill must still match baseline 100.0%"
        );
        engine_corrupt.shutdown();

        // (f) `--no-prefix-cache-cold` (`cold_dir: None`) creates zero SSD files,
        //     and `cold_dir_optional = true` falls back on unwritable path while `false` fails fast.
        let no_cold_cfg = base_engine_config(
            4096,
            2,
            Some(PrefixCacheConfig {
                page_size,
                gdn_chunk: 1,
                hot_bytes,
                ttl_ms: 300_000,
                admission_total_bytes: hot_bytes * 4,
                admission_session_bytes: hot_bytes * 4,
                salt: "clover-no-cold".to_string(),
                cold_dir: None,
                cold_disk_quota: None,
            }),
        );
        let engine_no_cold = Engine::open_with_options(
            model_dir.path(),
            no_cold_cfg,
            DecodeMlp::default(),
            EngineOpenOptions::default().with_disable_speculative(true),
        )
        .expect("open hot-only engine");
        let (_, text_nc, out_nc) = collect_stream(engine_no_cold.submit(req_a).unwrap());
        assert_eq!(text_nc, base_text_a);
        assert_eq!(out_nc.cached_tokens, 0);
        engine_no_cold.shutdown();

        // Use a regular file as the cold_dir path so creating a directory underneath it fails!
        let blocking_file = TempDir::new("cold-blocked");
        let blocked_path = blocking_file.path().join("not-a-dir");
        fs::write(&blocked_path, b"blocker").unwrap();

        let err_strict = Engine::open_with_options(
            model_dir.path(),
            make_cached_cfg(Some(blocked_path.clone())),
            DecodeMlp::default(),
            EngineOpenOptions::default().with_cold_dir_optional(false),
        );
        assert!(
            err_strict.is_err(),
            "explicit cold_dir_optional=false must fail fast on unusable cold_dir"
        );

        let ok_optional = Engine::open_with_options(
            model_dir.path(),
            make_cached_cfg(Some(blocked_path)),
            DecodeMlp::default(),
            EngineOpenOptions::default().with_cold_dir_optional(true),
        )
        .expect("cold_dir_optional=true must fall back to hot-only cleanly");
        ok_optional.shutdown();
    }

    // -----------------------------------------------------------------------
    // Test 5: NVMe Streamed MoE parity + KvFormat::Int8 & Int8B32 GDN restore
    // -----------------------------------------------------------------------

    #[test]
    fn clover_streamed_moe_and_int8_kv_parity() {
        let model_dir = build_mini_clover_dir(
            "streamed-int8",
            MiniCloverOptions {
                seed: 505,
                presence_penalty: 0.9,
                repetition_penalty: 1.05,
                ..Default::default()
            },
        );

        let weights = CloverWeights::open(model_dir.path()).expect("open mini clover weights");
        let stream_specs = weights.moe_stream_specs().expect("moe stream specs");
        let top_k = weights.config().num_experts_per_tok;
        let min_pool_bytes: usize = stream_specs
            .iter()
            .map(|s| s.bytes_per_expert * top_k)
            .sum();
        let staging_bytes = stream_specs[0].bytes_per_expert * top_k;
        let tight_cap = min_pool_bytes + staging_bytes + 4096;

        let resident_engine = Engine::open_with_options(
            model_dir.path(),
            base_engine_config(1024, 2, None),
            DecodeMlp::default(),
            EngineOpenOptions::default()
                .with_expert_residency(ExpertResidencyPolicy::ForceResident)
                .with_speculative_max_proposals(Some(7))
                .with_clover_acceptance(CloverAcceptanceMode::Exact),
        )
        .expect("open FullResident engine");

        let streamed_engine = Engine::open_with_options(
            model_dir.path(),
            base_engine_config(1024, 2, None),
            DecodeMlp::default(),
            EngineOpenOptions::default()
                .with_expert_residency(ExpertResidencyPolicy::CappedBytes(tight_cap))
                .with_speculative_max_proposals(Some(7))
                .with_clover_acceptance(CloverAcceptanceMode::Exact),
        )
        .expect("open Streamed MoE engine");

        let mut req = GenerationRequest::from_prompt("streamed moe parity prompt");
        req.max_tokens = Some(16);
        req.sampling.temperature = Some(0.0);

        let (_, res_text, res_out) = collect_stream(resident_engine.submit(req.clone()).unwrap());
        let (_, str_text, str_out) = collect_stream(streamed_engine.submit(req.clone()).unwrap());
        assert_eq!(
            res_text, str_text,
            "FullResident vs NVMe Streamed MoE must have 100.0% greedy parity"
        );
        assert_eq!(res_out.generated_tokens, 16);
        assert_eq!(str_out.generated_tokens, 16);

        resident_engine.shutdown();
        streamed_engine.shutdown();

        // Int8 KV + Int8B32 cached GDN state prefix cache generation and hot restore.
        let mut int8_cfg = base_engine_config(
            1024,
            2,
            Some(PrefixCacheConfig {
                page_size: 32,
                gdn_chunk: 1,
                hot_bytes: 32 * 1024 * 1024,
                ttl_ms: 300_000,
                admission_total_bytes: 64 * 1024 * 1024,
                admission_session_bytes: 64 * 1024 * 1024,
                salt: "clover-int8".to_string(),
                cold_dir: None,
                cold_disk_quota: None,
            }),
        );
        int8_cfg.kv_format = KvFormat::Int8;

        let int8_engine = Engine::open_with_options(
            model_dir.path(),
            int8_cfg,
            DecodeMlp::default(),
            EngineOpenOptions::default()
                .with_cached_state_format(CachedStateFormat::Int8)
                .with_speculative_max_proposals(Some(7))
                .with_clover_acceptance(CloverAcceptanceMode::Exact),
        )
        .expect("open Int8 KV + Int8B32 engine");

        let long_prompt: String = (0..96).map(|i| char::from(b'a' + (i % 26) as u8)).collect();
        let mut req_i8 = GenerationRequest::from_prompt(&long_prompt);
        req_i8.max_tokens = Some(12);
        req_i8.sampling.temperature = Some(0.0);

        let (_, i8_t1, i8_o1) = collect_stream(int8_engine.submit(req_i8.clone()).unwrap());
        assert_eq!(i8_o1.cached_tokens, 0);
        assert_eq!(i8_o1.cache_creation_tokens, 64);
        assert_eq!(i8_o1.generated_tokens, 12);
        assert!(!i8_t1.is_empty());

        let (_, i8_t2, i8_o2) = collect_stream(int8_engine.submit(req_i8).unwrap());
        assert_eq!(
            i8_o2.cached_tokens, 64,
            "Int8B32 GDN snapshot + Int8 KV pages must restore from hot prefix cache"
        );
        assert_eq!(i8_o2.generated_tokens, 12);
        assert!(!i8_t2.is_empty());

        int8_engine.shutdown();
    }

    #[test]
    fn clover_live_width_transition_w16_ar_w16_preserves_greedy_parity_with_penalties() {
        let model_dir = build_mini_clover_dir(
            "live-width-transition",
            MiniCloverOptions {
                seed: 707,
                presence_penalty: 0.9,
                repetition_penalty: 1.05,
                dllm_length_penalty: 1.5,
                dllm_length_penalty_start: 4,
                dllm_length_penalty_window: 8,
                boost_ascii_only: true,
                boost_eos_after_ascii: false,
            },
        );

        let ar_engine = Engine::open_with_options(
            model_dir.path(),
            base_engine_config(1024, 8, None),
            DecodeMlp::default(),
            EngineOpenOptions::default()
                .with_disable_speculative(true)
                .with_clover_penalties(true),
        )
        .expect("open AR clover engine");

        // Unpinned adaptive engine: F2 keeps W=16 at c=1, transitions through W=1 (batched AR)
        // when c*8 exceeds admissible rows (e.g. c=6), and transitions back cleanly to W=16.
        let adaptive_engine = Engine::open_with_options(
            model_dir.path(),
            base_engine_config(1024, 8, None),
            DecodeMlp::default(),
            EngineOpenOptions::default()
                .with_clover_acceptance(CloverAcceptanceMode::Exact)
                .with_clover_verify_experts(4)
                .with_clover_penalties(true),
        )
        .expect("open adaptive Exact clover engine");

        // Phase 1: isolated c = 1 request (W = 16).
        let mut single_req = GenerationRequest::from_prompt("adaptive width phase one");
        single_req.max_tokens = Some(18);
        single_req.sampling.temperature = Some(0.0);
        let (_, ar_t1, ar_o1) =
            collect_stream(ar_engine.submit(single_req.clone()).expect("submit AR 1"));
        let (_, ad_t1, ad_o1) = collect_stream(
            adaptive_engine
                .submit(single_req)
                .expect("submit adaptive 1"),
        );
        assert_eq!(ar_t1, ad_t1, "phase 1 c=1 adaptive mismatch vs AR");
        assert_eq!(ar_o1.generated_tokens, ad_o1.generated_tokens);
        assert_eq!(ar_o1.finish_reason, ad_o1.finish_reason);
        assert!(ar_o1.generated_tokens > 0 && ar_o1.generated_tokens <= 18);

        // Phase 2: c = 6 concurrent requests with staggered max_tokens so concurrency steps across
        // W=1 (AR, since 6*8=48 > 32) -> W=8 -> W=16 and flushes pending GDN commits cleanly.
        let specs = [
            ("alpha width transition short lane", 6u32),
            ("beta middle length prompt across layers", 10u32),
            ("gamma intermediate prompt for transition", 14u32),
            ("delta extended prompt surviving narrowing", 18u32),
            ("epsilon long prompt returning toward width 16", 22u32),
            ("zeta longest prompt surviving to single lane exit", 26u32),
        ];
        let ar_streams: Vec<_> = specs
            .iter()
            .map(|(p, max_toks)| {
                let mut r = GenerationRequest::from_prompt(*p);
                r.max_tokens = Some(*max_toks);
                r.sampling.temperature = Some(0.0);
                ar_engine.submit(r).expect("submit AR batch")
            })
            .collect();
        let ad_streams: Vec<_> = specs
            .iter()
            .map(|(p, max_toks)| {
                let mut r = GenerationRequest::from_prompt(*p);
                r.max_tokens = Some(*max_toks);
                r.sampling.temperature = Some(0.0);
                adaptive_engine.submit(r).expect("submit adaptive batch")
            })
            .collect();

        for (i, ((_, max_toks), (ar_s, ad_s))) in specs
            .iter()
            .zip(ar_streams.into_iter().zip(ad_streams))
            .enumerate()
        {
            let (_, t_ar, o_ar) = collect_stream(ar_s);
            let (_, t_ad, o_ad) = collect_stream(ad_s);
            assert_eq!(t_ar, t_ad, "phase 2 lane {i} adaptive mismatch vs AR");
            assert_eq!(
                o_ar.generated_tokens, o_ad.generated_tokens,
                "phase 2 lane {i} token count mismatch"
            );
            assert_eq!(o_ar.finish_reason, o_ad.finish_reason);
            assert!(o_ar.generated_tokens > 0 && o_ar.generated_tokens <= *max_toks as usize);
        }

        // Phase 3: return to c = 1 (W = 16) cleanly after multi-lane adaptive transitions.
        let mut final_req = GenerationRequest::from_prompt("adaptive width phase three exit");
        final_req.max_tokens = Some(18);
        final_req.sampling.temperature = Some(0.0);
        let (_, ar_t3, _) =
            collect_stream(ar_engine.submit(final_req.clone()).expect("submit AR 3"));
        let (_, ad_t3, _) = collect_stream(
            adaptive_engine
                .submit(final_req)
                .expect("submit adaptive 3"),
        );
        assert_eq!(ar_t3, ad_t3, "phase 3 c=1 adaptive mismatch vs AR");

        ar_engine.shutdown();
        adaptive_engine.shutdown();
    }

    #[test]
    fn clover_streamed_auto_cap_hotset_v2_gating_and_prewarm_parity() {
        use inkling2::model::{
            ExpertHotsetProfile, LayerHotset, EXPERT_HOTSET_FILENAME, EXPERT_HOTSET_VERSION,
        };

        let model_dir = build_mini_clover_dir("clover-hotset-v2", MiniCloverOptions::default());
        let cold_force = TempDir::new("clover-hotset-force");
        let cold_v2 = TempDir::new("clover-hotset-v2-dir");

        let weights = CloverWeights::open(model_dir.path()).expect("open synthetic clover weights");
        let weights_digest = weights.weight_identity().to_string();
        let cfg_model = weights.config().clone();
        let stream_specs = weights.moe_stream_specs().expect("moe stream specs");
        let top_k = cfg_model.num_experts_per_tok;
        let min_pool_bytes: usize = stream_specs
            .iter()
            .map(|s| s.bytes_per_expert * top_k)
            .sum();
        let tight_cap = min_pool_bytes.saturating_add(4096);
        drop(weights);

        let make_cfg = |cold: Option<PathBuf>, salt: &str| {
            base_engine_config(
                1024,
                2,
                Some(PrefixCacheConfig {
                    page_size: 32,
                    gdn_chunk: 1,
                    hot_bytes: 32 * 1024 * 1024,
                    ttl_ms: 300_000,
                    admission_total_bytes: 64 * 1024 * 1024,
                    admission_session_bytes: 64 * 1024 * 1024,
                    salt: salt.to_string(),
                    cold_disk_quota: cold.as_ref().map(|_| 32 * 1024 * 1024),
                    cold_dir: cold,
                }),
            )
        };

        let mut req = GenerationRequest::from_prompt("clover streamed hotset v2 parity prompt");
        req.max_tokens = Some(12);
        req.sampling.temperature = Some(0.0);

        // 1. ForceResident + cold_dir=Some(...) must never write expert-hotset.json.
        let (force_text, force_uma) = {
            let eng = Engine::open_with_options(
                model_dir.path(),
                make_cfg(Some(cold_force.path().to_path_buf()), "clover-force"),
                DecodeMlp::default(),
                EngineOpenOptions::default()
                    .with_expert_residency(ExpertResidencyPolicy::ForceResident)
                    .with_speculative_max_proposals(Some(7))
                    .with_clover_acceptance(CloverAcceptanceMode::Exact),
            )
            .expect("open ForceResident clover");
            let uma = eng.planned_uma_bytes().expect("force planned UMA");
            let (_, txt, out) = collect_stream(eng.submit(req.clone()).unwrap());
            assert_eq!(out.generated_tokens, 12);
            eng.shutdown();
            (txt, uma)
        };
        let force_created_hotset = fs::read_dir(cold_force.path())
            .ok()
            .into_iter()
            .flatten()
            .flatten()
            .any(|e| e.path().join(EXPERT_HOTSET_FILENAME).exists());
        assert!(
            !force_created_hotset && !cold_force.path().join(EXPERT_HOTSET_FILENAME).exists(),
            "ForceResident Clover must never create expert-hotset.json"
        );

        // 2. Auto + auto_expert_pool_cap_bytes + cold_dir=None: bounded UMA + 100.0% parity.
        {
            let eng = Engine::open_with_options(
                model_dir.path(),
                make_cfg(None, "clover-nocold"),
                DecodeMlp::default(),
                EngineOpenOptions::default()
                    .with_expert_residency(ExpertResidencyPolicy::Auto)
                    .with_auto_expert_pool_cap_bytes(Some(tight_cap))
                    .with_speculative_max_proposals(Some(7))
                    .with_clover_acceptance(CloverAcceptanceMode::Exact),
            )
            .expect("open Auto-capped clover");
            let capped_uma = eng.planned_uma_bytes().expect("capped planned UMA");
            assert!(
                capped_uma < force_uma,
                "Auto-capped Clover planned_uma_bytes ({capped_uma}) must be < ForceResident ({force_uma})"
            );
            let (_, txt, out) = collect_stream(eng.submit(req.clone()).unwrap());
            assert_eq!(out.generated_tokens, 12);
            assert_eq!(
                txt, force_text,
                "Auto-capped Clover without cold_dir must match ForceResident 100.0%"
            );
            eng.shutdown();
        }

        // 3. Auto + auto_expert_pool_cap_bytes + cold_dir=Some(...) with seeded v2 hotset:
        //    loads at startup, prewarms, matches ForceResident 100.0%, and persists v2 on shutdown.
        let seeded = ExpertHotsetProfile {
            version: EXPERT_HOTSET_VERSION,
            weights_digest: weights_digest.clone(),
            num_layers: cfg_model.num_hidden_layers,
            num_experts: cfg_model.num_experts,
            layers: (0..cfg_model.num_hidden_layers)
                .map(|l| LayerHotset {
                    layer: l,
                    hot_experts: (0..cfg_model.num_experts as u32).take(top_k).collect(),
                    sorted_mass: vec![
                        (top_k as f32) / (cfg_model.num_experts as f32);
                        cfg_model.num_experts
                    ],
                })
                .collect(),
        };
        seeded
            .save_atomic(&cold_v2.path().join(EXPERT_HOTSET_FILENAME))
            .expect("save seeded clover v2 hotset");

        {
            let eng = Engine::open_with_options(
                model_dir.path(),
                make_cfg(Some(cold_v2.path().to_path_buf()), "clover-v2"),
                DecodeMlp::default(),
                EngineOpenOptions::default()
                    .with_expert_residency(ExpertResidencyPolicy::Auto)
                    .with_auto_expert_pool_cap_bytes(Some(tight_cap))
                    .with_speculative_max_proposals(Some(7))
                    .with_clover_acceptance(CloverAcceptanceMode::Exact),
            )
            .expect("open seeded v2 clover");
            let (_, txt, out) = collect_stream(eng.submit(req).unwrap());
            assert_eq!(out.generated_tokens, 12);
            assert_eq!(
                txt, force_text,
                "prewarmed v2 Clover must match ForceResident 100.0%"
            );
            // Drive >= MIN_EXPERT_HOTSET_TOKENS (4096) uncached routed tokens so
            // shutdown persists a fresh v2 profile into scoped cold root.
            for batch_idx in 0..8usize {
                let unique_prompt =
                    format!("clover_hotset_{batch_idx}_ {}", "clover token ".repeat(55));
                let mut r = GenerationRequest::from_prompt(unique_prompt);
                r.max_tokens = Some(1);
                r.sampling.temperature = Some(0.0);
                let _ = collect_stream(eng.submit(r).unwrap());
            }
            eng.shutdown();
        }

        let persisted = fs::read_dir(cold_v2.path())
            .expect("read clover cold_v2")
            .flatten()
            .map(|e| e.path().join(EXPERT_HOTSET_FILENAME))
            .find(|p| p.is_file())
            .expect("Clover shutdown must persist scoped v2 expert-hotset.json");
        let reloaded = ExpertHotsetProfile::load_validated_with_top_k(
            &persisted,
            &weights_digest,
            cfg_model.num_hidden_layers,
            cfg_model.num_experts,
            top_k,
        )
        .expect("persisted Clover v2 hotset must reload cleanly");
        assert_eq!(reloaded.version, EXPERT_HOTSET_VERSION);
        assert!(
            reloaded
                .layers
                .iter()
                .all(|l| l.sorted_mass.len() == cfg_model.num_experts),
            "persisted Clover v2 hotset must include sorted_mass"
        );
    }
}
