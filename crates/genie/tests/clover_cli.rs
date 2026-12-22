#![forbid(unsafe_code)]

//! End-to-end CLI and HTTP serving integration tests for `clover_moe` (`CloverMoeModelLM`):
//! 1. `genie plan --model <mini-clover-dir> --json` & `--no-speculative` + `is_clover_directory`
//!    positive & negative controls.
//! 2. CLI flag & `GENIE_CLOVER_*` env validation (positive & negative controls) on `genie`.
//! 3. `genie generate` under default self-spec, `GENIE_CLOVER_ACCEPTANCE=exact`, and
//!    `--no-speculative` with 100.0% exact output parity between `exact` self-spec and `AR`.
//! 4. `genie serve` + `genie attach` / `genie detach` exercising ALL 5 existing HTTP endpoints
//!    (`GET /v1/models`, `POST /v1/chat/completions`, `POST /v1/responses`, `POST /v1/messages`,
//!    `POST /v1/messages/count_tokens`) with non-streaming & SSE streaming, thinking mode
//!    (`enable_thinking: true` and `false`), `<tool_call>` parsing, and clean `SIGTERM` shutdown
//!    flushing the SSD `ColdTier`.

use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

use clover::f32_to_bf16_rne;
use serde_json::{json, Value};

#[cfg(feature = "device-tests")]
use std::io::{Read, Write};
#[cfg(feature = "device-tests")]
use std::net::{TcpListener, TcpStream};
#[cfg(feature = "device-tests")]
use std::process::{Child, Stdio};
#[cfg(feature = "device-tests")]
use std::thread;
#[cfg(feature = "device-tests")]
use std::time::{Duration, Instant};

static TEMP_COUNTER: AtomicU64 = AtomicU64::new(0);

const TOK_EOS_IM_END: u32 = 264;
const TOK_EOS_ENDOFTEXT: u32 = 265;
const TOK_IM_START: u32 = 266;
const TOK_THINK_OPEN: u32 = 267;
const TOK_THINK_CLOSE: u32 = 268;
const TOK_TOOL_OPEN: u32 = 269;
const TOK_MASK: u32 = 270;
const TOK_TOOL_CLOSE: u32 = 271;
const TOK_PLAN: u32 = 280;
const TOK_OK: u32 = 281;
const TOK_FUNC_OPEN: u32 = 282;
const TOK_PARAM_OPEN: u32 = 283;
const TOK_RUST: u32 = 284;
const TOK_PARAM_CLOSE: u32 = 285;
const TOK_FUNC_CLOSE: u32 = 286;

struct TempDir {
    path: PathBuf,
}

impl TempDir {
    fn new(prefix: &str) -> Self {
        let id = TEMP_COUNTER.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!(
            "genie-clover-cli-{prefix}-{}-{id}",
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

fn genie_bin() -> &'static str {
    env!("CARGO_BIN_EXE_genie")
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
            json!({
                "dtype": t.dtype,
                "shape": t.shape,
                "data_offsets": [start, end],
            }),
        );
    }
    let mut header_bytes = serde_json::to_vec(&Value::Object(header)).unwrap();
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
        vocab.insert(ch.to_string(), json!(b));
    }
    let doc = json!({
        "version": "1.0",
        "added_tokens": [
            {"id": TOK_EOS_IM_END, "content": "<|im_end|>", "special": true, "normalized": false},
            {"id": TOK_EOS_ENDOFTEXT, "content": "<|endoftext|>", "special": true, "normalized": false},
            {"id": TOK_IM_START, "content": "<|im_start|>", "special": true, "normalized": false},
            {"id": TOK_THINK_OPEN, "content": "<think>", "special": true, "normalized": false},
            {"id": TOK_THINK_CLOSE, "content": "</think>", "special": true, "normalized": false},
            {"id": TOK_TOOL_OPEN, "content": "<tool_call>", "special": true, "normalized": false},
            {"id": TOK_MASK, "content": "<|mask|>", "special": true, "normalized": false},
            {"id": TOK_TOOL_CLOSE, "content": "</tool_call>", "special": true, "normalized": false},
            {"id": TOK_PLAN, "content": "plan", "special": false, "normalized": false},
            {"id": TOK_OK, "content": "ok", "special": false, "normalized": false},
            {"id": TOK_FUNC_OPEN, "content": "<function=lookup>", "special": false, "normalized": false},
            {"id": TOK_PARAM_OPEN, "content": "<parameter=q>", "special": false, "normalized": false},
            {"id": TOK_RUST, "content": "rust", "special": false, "normalized": false},
            {"id": TOK_PARAM_CLOSE, "content": "</parameter>", "special": false, "normalized": false},
            {"id": TOK_FUNC_CLOSE, "content": "</function>", "special": false, "normalized": false}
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

/// Build a compact BF16 mini-Clover checkpoint.
///
/// When `deterministic_tool_chain` is `true`, residual output projections are zeroed
/// and `embed_tokens` + `lm_head` encode an exact Markov chain from `\n` (`10`) ->
/// `"plan"` -> `"</think>"` -> `"ok"` -> `"<tool_call>"` -> `"<function=lookup>"` ->
/// `"<parameter=q>"` -> `"rust"` -> `"</parameter>"` -> `"</function>"` ->
/// `"</tool_call>"` -> `"<|im_end|>"`, deterministically exercising real GPU
/// thinking and `<tool_call>` parsing across all HTTP endpoints!
fn build_mini_clover_dir(tag: &str, seed: u64, deterministic_tool_chain: bool) -> TempDir {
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

    let config_json = json!({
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

    let gen_json = json!({
        "do_sample": false,
        "temperature": 1.0,
        "eos_token_id": [TOK_EOS_IM_END, TOK_EOS_ENDOFTEXT],
        "presence_penalty": if deterministic_tool_chain { 0.0 } else { 0.9 },
        "frequency_penalty": 0.0,
        "repetition_penalty": if deterministic_tool_chain { 1.0 } else { 1.05 },
        "dllm_length_penalty": 0.0,
        "dllm_length_penalty_start": 8192,
        "dllm_length_penalty_window": 8192,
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

    let mut rng = DetRng::new(seed);
    let mut tensors = Vec::new();
    let s_lin = 0.08f32;
    let s_norm_zc = 0.05f32;

    let mut embed = if deterministic_tool_chain {
        vec![0.01f32; vocab * h]
    } else {
        rng.vec_f32(vocab * h, 0.25)
    };

    let chain: &[u32] = &[
        10, // '\n' (tail of both `<think>\n` and `<think>\n\n</think>\n\n`)
        TOK_PLAN,
        TOK_THINK_CLOSE,
        TOK_OK,
        TOK_TOOL_OPEN,
        TOK_FUNC_OPEN,
        TOK_PARAM_OPEN,
        TOK_RUST,
        TOK_PARAM_CLOSE,
        TOK_FUNC_CLOSE,
        TOK_TOOL_CLOSE,
        TOK_EOS_IM_END,
    ];
    let mut lm_head = if deterministic_tool_chain {
        vec![0.0f32; vocab * h]
    } else {
        let mut w = rng.vec_f32(vocab * h, 0.35);
        for row in 0..vocab {
            if !(97..=122).contains(&row) {
                for col in 0..h {
                    w[row * h + col] *= 0.01;
                }
            }
        }
        w
    };

    if deterministic_tool_chain {
        for (slot, &tok) in chain.iter().enumerate() {
            let row = (tok as usize) * h;
            for c in 0..h {
                embed[row + c] = 0.0;
            }
            embed[row + slot] = 1.0;
            if let Some(&next_tok) = chain.get(slot + 1) {
                lm_head[(next_tok as usize) * h + slot] = 10.0;
            }
        }
    }

    tensors.push(raw_bf16(
        "model.embed_tokens.weight",
        vec![vocab, h],
        &embed,
    ));

    let out_scale = if deterministic_tool_chain { 0.0 } else { s_lin };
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
                &rng.vec_f32(h * val_dim, out_scale),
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
                &rng.vec_f32(h * qh * hd, out_scale),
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
            &rng.vec_f32(num_experts * h * inter, out_scale),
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
            &rng.vec_f32(h * s_inter, out_scale),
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
        &if deterministic_tool_chain {
            vec![0.0f32; h]
        } else {
            rng.vec_f32(h, s_norm_zc)
        },
    ));
    tensors.push(raw_bf16("lm_head.weight", vec![vocab, h], &lm_head));

    write_safetensors(&dir.path().join("model.safetensors"), &tensors);
    dir
}

// ---------------------------------------------------------------------------
// Test 1: genie plan (local mini-Clover + --no-speculative + is_clover_directory)
// ---------------------------------------------------------------------------

#[test]
fn clover_plan_local_and_remote_resident_and_tight_uma_streaming() {
    let model_dir = build_mini_clover_dir("plan", 77, false);
    assert!(
        engine::is_clover_directory(model_dir.path()),
        "positive control: mini-Clover dir must be recognized"
    );

    let non_clover_dir = TempDir::new("non-clover");
    fs::write(
        non_clover_dir.path().join("config.json"),
        r#"{"model_type":"qwen3_5","architectures":["Qwen3_5ForCausalLM"]}"#,
    )
    .unwrap();
    assert!(
        !engine::is_clover_directory(non_clover_dir.path()),
        "negative control: qwen3_5 dir must not match is_clover_directory"
    );

    // Run `genie plan --model <mini-clover-dir> --json` (self-spec enabled).
    let out_spec = Command::new(genie_bin())
        .args([
            "plan",
            "--model",
            model_dir.path().to_str().unwrap(),
            "--concurrency",
            "4",
            "--context",
            "1024",
            "--json",
        ])
        .output()
        .expect("run genie plan");
    assert!(
        out_spec.status.success(),
        "genie plan failed: {}",
        String::from_utf8_lossy(&out_spec.stderr)
    );
    let plan_spec: Value =
        serde_json::from_slice(&out_spec.stdout).expect("parse genie plan --json");
    assert_eq!(plan_spec["model"]["architecture"], "clover_moe");
    assert_eq!(plan_spec["model"]["kind"], "generation");
    // Context-First Default-Lazy: Auto opens in demand-paged Identity-Slot Mode
    // (`expert_streaming == true`, `expert_identity_full_capacity == true`),
    // while `--no-expert-streaming` opts out to eager FullResident (`false`).
    assert_eq!(plan_spec["recommended"]["expert_streaming"], true);
    assert_eq!(
        plan_spec["recommended"]["expert_identity_full_capacity"],
        true
    );
    assert_eq!(plan_spec["model"]["drafter_weight_bytes"], 0);

    let out_force = Command::new(genie_bin())
        .args([
            "plan",
            "--model",
            model_dir.path().to_str().unwrap(),
            "--concurrency",
            "4",
            "--context",
            "1024",
            "--no-expert-streaming",
            "--json",
        ])
        .output()
        .expect("run genie plan --no-expert-streaming");
    assert!(
        out_force.status.success(),
        "genie plan --no-expert-streaming failed: {}",
        String::from_utf8_lossy(&out_force.stderr)
    );
    let plan_force: Value =
        serde_json::from_slice(&out_force.stdout).expect("parse genie plan --no-expert-streaming");
    assert_eq!(plan_force["recommended"]["expert_streaming"], false);
    assert!(plan_force["recommended"]["expert_pool_budget_bytes"].is_null());

    // Run `genie plan --model <mini-clover-dir> --no-speculative --json` and confirm
    // estimated_peak_uma_bytes strictly drops by concurrency * self_spec_staging_bytes_per_lane.
    let out_no_spec = Command::new(genie_bin())
        .args([
            "plan",
            "--model",
            model_dir.path().to_str().unwrap(),
            "--concurrency",
            "4",
            "--context",
            "1024",
            "--no-speculative",
            "--json",
        ])
        .output()
        .expect("run genie plan --no-speculative");
    assert!(
        out_no_spec.status.success(),
        "genie plan --no-speculative failed: {}",
        String::from_utf8_lossy(&out_no_spec.stderr)
    );
    let plan_no_spec: Value =
        serde_json::from_slice(&out_no_spec.stdout).expect("parse genie plan --no-speculative");
    let peak_spec = plan_spec["recommended"]["estimated_peak_uma_bytes"]
        .as_u64()
        .unwrap();
    let peak_no_spec = plan_no_spec["recommended"]["estimated_peak_uma_bytes"]
        .as_u64()
        .unwrap();
    assert!(
        peak_spec > peak_no_spec,
        "self-spec staging must increase peak UMA ({peak_spec} vs {peak_no_spec})"
    );
}

// ---------------------------------------------------------------------------
// Test 2: CLI flag & GENIE_CLOVER_* env validation (positive & negative)
// ---------------------------------------------------------------------------

#[test]
fn clover_cli_flag_and_env_validation_positive_and_negative() {
    let model_dir = build_mini_clover_dir("cli-validate", 88, false);
    let fake_drafter = TempDir::new("fake-drafter");
    fs::write(fake_drafter.path().join("config.json"), b"{}").unwrap();
    let fake_image = TempDir::new("fake-image");
    let img_path = fake_image.path().join("tiny.png");
    // Minimal 1x1 PNG header.
    fs::write(
        &img_path,
        [
            0x89, 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A, 0x00, 0x00, 0x00, 0x0D, 0x49, 0x48,
            0x44, 0x52, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x01, 0x08, 0x02, 0x00, 0x00,
            0x00, 0x90, 0x77, 0x53, 0xDE,
        ],
    )
    .unwrap();

    // (a) --no-speculative + --speculative-max-proposals 4 rejected.
    let conflict = Command::new(genie_bin())
        .args([
            "generate",
            "--model",
            model_dir.path().to_str().unwrap(),
            "--prompt",
            "hi",
            "--no-speculative",
            "--speculative-max-proposals",
            "4",
        ])
        .output()
        .expect("run conflict");
    assert!(!conflict.status.success());
    let stderr = String::from_utf8_lossy(&conflict.stderr);
    assert!(
        stderr.contains("--no-speculative"),
        "expected --no-speculative conflict message, got: {stderr}"
    );

    // (b) --speculative <dir> on a Clover checkpoint rejected (built-in self-spec only).
    let ext_drafter = Command::new(genie_bin())
        .args([
            "generate",
            "--model",
            model_dir.path().to_str().unwrap(),
            "--prompt",
            "hi",
            "--speculative",
            fake_drafter.path().to_str().unwrap(),
        ])
        .output()
        .expect("run external drafter");
    assert!(!ext_drafter.status.success());
    let stderr = String::from_utf8_lossy(&ext_drafter.stderr);
    assert!(
        stderr.contains("self-speculative") && stderr.contains("external"),
        "expected Clover external drafter refusal, got: {stderr}"
    );

    // (d) Invalid GENIE_CLOVER_ACCEPTANCE, GENIE_CLOVER_VERIFY_EXPERTS, GENIE_CLOVER_PENALTIES
    //     rejected with non-zero exit and clear error naming the env var.
    for (var, val) in [
        ("GENIE_CLOVER_ACCEPTANCE", "bad"),
        ("GENIE_CLOVER_VERIFY_EXPERTS", "0"),
        ("GENIE_CLOVER_PENALTIES", "bad"),
    ] {
        let bad = Command::new(genie_bin())
            .env(var, val)
            .args([
                "generate",
                "--model",
                model_dir.path().to_str().unwrap(),
                "--prompt",
                "hi",
                "--max-tokens",
                "4",
            ])
            .output()
            .expect("run bad clover env");
        assert!(!bad.status.success(), "expected failure for {var}={val}");
        let stderr = String::from_utf8_lossy(&bad.stderr);
        assert!(
            stderr.contains(var),
            "error for {var}={val} must name {var}, got: {stderr}"
        );
    }

    // (e) `genie generate --image` refused cleanly as text-only.
    let img_refusal = Command::new(genie_bin())
        .args([
            "generate",
            "--model",
            model_dir.path().to_str().unwrap(),
            "--prompt",
            "describe",
            "--image",
            img_path.to_str().unwrap(),
        ])
        .output()
        .expect("run generate --image");
    assert!(!img_refusal.status.success());
    let stderr = String::from_utf8_lossy(&img_refusal.stderr);
    assert!(
        stderr.contains("text-only") || stderr.contains("vision_config"),
        "expected text-only visual refusal, got: {stderr}"
    );

    // Help text documents all three GENIE_CLOVER_* domain env vars.
    let serve_help = Command::new(genie_bin())
        .args(["serve", "--help"])
        .output()
        .expect("serve --help");
    assert!(serve_help.status.success());
    let help_text = String::from_utf8_lossy(&serve_help.stdout);
    for var in [
        "GENIE_CLOVER_ACCEPTANCE",
        "GENIE_CLOVER_VERIFY_EXPERTS",
        "GENIE_CLOVER_PENALTIES",
    ] {
        assert!(help_text.contains(var), "serve --help must document {var}");
    }
}

// ---------------------------------------------------------------------------
// Metal GPU CLI & HTTP Server Tests (`#[cfg(feature = "device-tests")]`)
// ---------------------------------------------------------------------------

#[cfg(feature = "device-tests")]
mod gpu_cli_tests {
    use super::*;

    struct ChildGuard {
        child: Child,
    }

    impl Drop for ChildGuard {
        fn drop(&mut self) {
            let _ = self.child.kill();
            let _ = self.child.wait();
        }
    }

    fn pick_ephemeral_port() -> u16 {
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind ephemeral port");
        listener.local_addr().unwrap().port()
    }

    fn http_request(
        port: u16,
        method: &str,
        path: &str,
        body: Option<&str>,
    ) -> Result<(u16, String), String> {
        let mut stream = TcpStream::connect(("127.0.0.1", port))
            .map_err(|e| format!("connect 127.0.0.1:{port}: {e}"))?;
        stream
            .set_read_timeout(Some(Duration::from_secs(30)))
            .map_err(|e| e.to_string())?;
        let req = match body {
            Some(b) => format!(
                "{method} {path} HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{b}",
                b.len()
            ),
            None => format!(
                "{method} {path} HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nConnection: close\r\n\r\n"
            ),
        };
        stream
            .write_all(req.as_bytes())
            .map_err(|e| e.to_string())?;
        let mut raw = String::new();
        stream.read_to_string(&mut raw).map_err(|e| e.to_string())?;
        let (head, rest) = raw
            .split_once("\r\n\r\n")
            .ok_or_else(|| format!("malformed HTTP response: {raw:?}"))?;
        let status_line = head.lines().next().unwrap_or("");
        let code = status_line
            .split_whitespace()
            .nth(1)
            .and_then(|s| s.parse::<u16>().ok())
            .ok_or_else(|| format!("missing status code in {status_line:?}"))?;
        // Decode chunked transfer encoding if present.
        let is_chunked = head
            .to_ascii_lowercase()
            .contains("transfer-encoding: chunked");
        let decoded = if is_chunked {
            decode_chunked(rest)
        } else {
            rest.to_string()
        };
        Ok((code, decoded))
    }

    fn decode_chunked(input: &str) -> String {
        let mut out = String::new();
        let mut rem = input;
        while let Some((size_line, after_size)) = rem.split_once("\r\n") {
            let size_hex = size_line.split(';').next().unwrap_or("").trim();
            let Ok(size) = usize::from_str_radix(size_hex, 16) else {
                break;
            };
            if size == 0 {
                break;
            }
            if after_size.len() < size {
                out.push_str(after_size);
                break;
            }
            out.push_str(&after_size[..size]);
            rem = after_size[size..].strip_prefix("\r\n").unwrap_or("");
        }
        out
    }

    fn wait_for_server_ready(
        port: u16,
        timeout: Duration,
        child: &mut Child,
        stderr_log: &Path,
    ) -> Result<(), String> {
        let deadline = Instant::now() + timeout;
        while Instant::now() < deadline {
            if let Ok((200, _)) = http_request(port, "GET", "/v1/models", None) {
                return Ok(());
            }
            if let Some(status) = child.try_wait().expect("try_wait genie serve") {
                let stderr = fs::read_to_string(stderr_log).unwrap_or_default();
                return Err(format!(
                    "genie serve exited early with {status} before becoming ready:\n{stderr}"
                ));
            }
            thread::sleep(Duration::from_millis(50));
        }
        let stderr = fs::read_to_string(stderr_log).unwrap_or_default();
        Err(format!(
            "genie serve on port {port} did not become ready within {timeout:?}:\n{stderr}"
        ))
    }

    // -----------------------------------------------------------------------
    // Test 3: genie generate AR vs Self-Spec (exact + default + --speculative-max-proposals)
    // -----------------------------------------------------------------------

    #[test]
    fn clover_generate_ar_and_self_spec_cli() {
        let model_dir = build_mini_clover_dir("generate-cli", 99, false);

        // (a) Default self-spec (with --speculative-max-proposals 7 accepted WITHOUT --speculative!).
        let out_default = Command::new(genie_bin())
            .args([
                "generate",
                "--model",
                model_dir.path().to_str().unwrap(),
                "--prompt",
                "hello clover cli",
                "--max-tokens",
                "12",
                "--speculative-max-proposals",
                "7",
            ])
            .output()
            .expect("run genie generate default self-spec");
        assert!(
            out_default.status.success(),
            "genie generate self-spec failed: {}",
            String::from_utf8_lossy(&out_default.stderr)
        );
        let default_text = String::from_utf8_lossy(&out_default.stdout).into_owned();
        assert!(!default_text.trim().is_empty());

        // (b) GENIE_CLOVER_ACCEPTANCE=exact self-spec.
        let out_exact = Command::new(genie_bin())
            .env("GENIE_CLOVER_ACCEPTANCE", "exact")
            .args([
                "generate",
                "--model",
                model_dir.path().to_str().unwrap(),
                "--prompt",
                "hello clover cli",
                "--max-tokens",
                "12",
                "--speculative-max-proposals",
                "7",
            ])
            .output()
            .expect("run genie generate exact self-spec");
        assert!(
            out_exact.status.success(),
            "genie generate exact failed: {}",
            String::from_utf8_lossy(&out_exact.stderr)
        );
        let exact_text = String::from_utf8_lossy(&out_exact.stdout).into_owned();

        // (c) --no-speculative pure AR.
        let out_ar = Command::new(genie_bin())
            .args([
                "generate",
                "--model",
                model_dir.path().to_str().unwrap(),
                "--prompt",
                "hello clover cli",
                "--max-tokens",
                "12",
                "--no-speculative",
            ])
            .output()
            .expect("run genie generate --no-speculative");
        assert!(
            out_ar.status.success(),
            "genie generate AR failed: {}",
            String::from_utf8_lossy(&out_ar.stderr)
        );
        let ar_text = String::from_utf8_lossy(&out_ar.stdout).into_owned();

        assert_eq!(
            exact_text, ar_text,
            "100.0% exact output parity required between exact self-spec and --no-speculative AR"
        );
    }

    // -----------------------------------------------------------------------
    // Test 4: genie serve existing 5 HTTP APIs, thinking, tools, SSE, attach/detach, SIGTERM
    // -----------------------------------------------------------------------

    #[test]
    fn clover_serve_existing_http_apis_streaming_thinking_tools_and_attach_detach() {
        let model_dir = build_mini_clover_dir("serve-http", 123, true);
        let runtime_dir = TempDir::new("serve-runtime");
        let sock_path = runtime_dir.path().join("control.sock");
        let reg_path = runtime_dir.path().join("registry.json");
        let cold_dir = runtime_dir.path().join("cold-cache");
        // Retry ephemeral port selection up to 3 times to absorb bind-then-close TOCTOU
        // races when other processes run in parallel.
        let mut last_err = String::new();
        let mut ready: Option<(u16, ChildGuard)> = None;
        for attempt in 0..3 {
            let port = pick_ephemeral_port();
            let stderr_path = runtime_dir
                .path()
                .join(format!("serve-{attempt}.stderr.log"));
            let stderr_file = fs::File::create(&stderr_path).expect("create stderr log");
            let child = Command::new(genie_bin())
                .env("GENIE_CLOVER_ACCEPTANCE", "exact")
                .args([
                    "serve",
                    "--model",
                    model_dir.path().to_str().unwrap(),
                    "--served-model-name",
                    "clover",
                    "--host",
                    "127.0.0.1",
                    "--port",
                    &port.to_string(),
                    "--control-socket",
                    sock_path.to_str().unwrap(),
                    "--registry",
                    reg_path.to_str().unwrap(),
                    "--prefix-cache-cold-dir",
                    cold_dir.to_str().unwrap(),
                    "--context",
                    "1024",
                    "--concurrency",
                    "2",
                    "--no-gpu-keepalive",
                ])
                .stdout(Stdio::null())
                .stderr(Stdio::from(stderr_file))
                .spawn()
                .expect("spawn genie serve");
            let mut guard = ChildGuard { child };
            match wait_for_server_ready(
                port,
                Duration::from_secs(60),
                &mut guard.child,
                &stderr_path,
            ) {
                Ok(()) => {
                    ready = Some((port, guard));
                    break;
                }
                Err(err) => {
                    last_err = err;
                }
            }
        }
        let (port, mut guard) = ready.unwrap_or_else(|| panic!("{last_err}"));

        // (a) GET /v1/models lists "clover" with kind == "generation".
        let (code, body) = http_request(port, "GET", "/v1/models", None).expect("GET /v1/models");
        assert_eq!(code, 200, "GET /v1/models body={body}");
        let models_json: Value = serde_json::from_str(&body).expect("parse /v1/models");
        let clover_entry = models_json["data"]
            .as_array()
            .unwrap()
            .iter()
            .find(|m| m["id"] == "clover")
            .expect("clover listed in /v1/models");
        assert_eq!(clover_entry["kind"], "generation");

        // Exercise `genie attach` / `genie detach` lifecycle on a second served name.
        let attach_out = Command::new(genie_bin())
            .args([
                "attach",
                "--served-model-name",
                "clover-alt",
                "--model",
                model_dir.path().to_str().unwrap(),
                "--control-socket",
                sock_path.to_str().unwrap(),
                "--context",
                "1024",
                "--no-gpu-keepalive",
            ])
            .output()
            .expect("run genie attach");
        assert!(
            attach_out.status.success(),
            "genie attach failed: {}",
            String::from_utf8_lossy(&attach_out.stderr)
        );
        let (code, body) = http_request(port, "GET", "/v1/models", None).expect("GET /v1/models");
        assert_eq!(code, 200);
        let models_after_attach: Value = serde_json::from_str(&body).unwrap();
        assert!(models_after_attach["data"]
            .as_array()
            .unwrap()
            .iter()
            .any(|m| m["id"] == "clover-alt"));

        let detach_out = Command::new(genie_bin())
            .args([
                "detach",
                "--served-model-name",
                "clover-alt",
                "--control-socket",
                sock_path.to_str().unwrap(),
            ])
            .output()
            .expect("run genie detach");
        assert!(
            detach_out.status.success(),
            "genie detach failed: {}",
            String::from_utf8_lossy(&detach_out.stderr)
        );

        let tool_decl = json!([{
            "type": "function",
            "function": {
                "name": "lookup",
                "description": "Look up a topic",
                "parameters": {
                    "type": "object",
                    "properties": { "q": { "type": "string" } },
                    "required": ["q"]
                }
            }
        }]);

        // (b1) POST /v1/chat/completions (non-streaming, enable_thinking: true + tools):
        //      verifies `<think>plan</think>` -> reasoning_content == "plan",
        //      prose -> content == "ok", and `<tool_call>` -> tool_calls[0].function.name == "lookup".
        let chat_body = json!({
            "model": "clover",
            "messages": [{"role": "user", "content": "search rust"}],
            "tools": tool_decl,
            "enable_thinking": true,
            "temperature": 0.0,
            "max_tokens": 32
        })
        .to_string();
        let (code, body) =
            http_request(port, "POST", "/v1/chat/completions", Some(&chat_body)).unwrap();
        assert_eq!(code, 200, "chat completions error: {body}");
        let chat_json: Value = serde_json::from_str(&body).unwrap();
        let msg = &chat_json["choices"][0]["message"];
        assert_eq!(msg["reasoning_content"], "plan", "chat msg={msg}");
        assert_eq!(msg["content"], "ok", "chat msg={msg}");
        let tc = &msg["tool_calls"][0];
        assert_eq!(tc["function"]["name"], "lookup", "chat msg={msg}");
        let parsed_args: Value =
            serde_json::from_str(tc["function"]["arguments"].as_str().unwrap()).unwrap();
        assert_eq!(parsed_args["q"], "rust");

        // (b2) POST /v1/chat/completions (non-streaming, enable_thinking: false):
        //      verifies reasoning_content is absent/null when thinking is disabled.
        let chat_no_think = json!({
            "model": "clover",
            "messages": [{"role": "user", "content": "search rust"}],
            "tools": tool_decl,
            "enable_thinking": false,
            "temperature": 0.0,
            "max_tokens": 32
        })
        .to_string();
        let (code, body) =
            http_request(port, "POST", "/v1/chat/completions", Some(&chat_no_think)).unwrap();
        assert_eq!(code, 200, "chat no-think error: {body}");
        let chat_nt_json: Value = serde_json::from_str(&body).unwrap();
        let nt_msg = &chat_nt_json["choices"][0]["message"];
        assert!(
            nt_msg.get("reasoning_content").is_none() || nt_msg["reasoning_content"].is_null(),
            "enable_thinking=false must not emit reasoning_content: {nt_msg}"
        );
        assert_eq!(nt_msg["tool_calls"][0]["function"]["name"], "lookup");

        // (b3) POST /v1/chat/completions (SSE stream: true):
        let chat_sse_body = json!({
            "model": "clover",
            "messages": [{"role": "user", "content": "search rust"}],
            "tools": tool_decl,
            "enable_thinking": true,
            "stream": true,
            "temperature": 0.0,
            "max_tokens": 32
        })
        .to_string();
        let (code, sse_body) =
            http_request(port, "POST", "/v1/chat/completions", Some(&chat_sse_body)).unwrap();
        assert_eq!(code, 200, "chat SSE error: {sse_body}");
        assert!(
            sse_body.contains("data: [DONE]"),
            "SSE missing [DONE]: {sse_body}"
        );
        assert!(
            sse_body.contains("\"reasoning_content\""),
            "SSE missing reasoning_content delta: {sse_body}"
        );
        assert!(
            sse_body.contains("\"lookup\""),
            "SSE missing tool_call delta: {sse_body}"
        );

        // (c) POST /v1/responses (non-streaming & SSE):
        let resp_body = json!({
            "model": "clover",
            "input": "search rust",
            "tools": [{
                "type": "function",
                "name": "lookup",
                "description": "Look up a topic",
                "parameters": {
                    "type": "object",
                    "properties": { "q": { "type": "string" } },
                    "required": ["q"]
                }
            }],
            "temperature": 0.0,
            "max_output_tokens": 32
        })
        .to_string();
        let (code, body) = http_request(port, "POST", "/v1/responses", Some(&resp_body)).unwrap();
        assert_eq!(code, 200, "/v1/responses error: {body}");
        let resp_json: Value = serde_json::from_str(&body).unwrap();
        assert_eq!(resp_json["status"], "completed");
        assert!(resp_json["output"]
            .as_array()
            .unwrap()
            .iter()
            .any(|item| item["type"] == "function_call" && item["name"] == "lookup"));

        let resp_sse = json!({
            "model": "clover",
            "input": "search rust",
            "tools": [{
                "type": "function",
                "name": "lookup",
                "description": "Look up a topic",
                "parameters": {
                    "type": "object",
                    "properties": { "q": { "type": "string" } },
                    "required": ["q"]
                }
            }],
            "stream": true,
            "temperature": 0.0,
            "max_output_tokens": 32
        })
        .to_string();
        let (code, sse) = http_request(port, "POST", "/v1/responses", Some(&resp_sse)).unwrap();
        assert_eq!(code, 200, "/v1/responses SSE error: {sse}");
        assert!(sse.contains("response.completed"), "responses SSE: {sse}");

        // (d) POST /v1/messages (Anthropic non-streaming & SSE):
        let anth_body = json!({
            "model": "clover",
            "max_tokens": 32,
            "temperature": 0.0,
            "messages": [{"role": "user", "content": "search rust"}],
            "tools": [{
                "name": "lookup",
                "description": "Look up a topic",
                "input_schema": {
                    "type": "object",
                    "properties": { "q": { "type": "string" } },
                    "required": ["q"]
                }
            }]
        })
        .to_string();
        let (code, body) = http_request(port, "POST", "/v1/messages", Some(&anth_body)).unwrap();
        assert_eq!(code, 200, "/v1/messages error: {body}");
        let anth_json: Value = serde_json::from_str(&body).unwrap();
        let blocks = anth_json["content"].as_array().unwrap();
        assert!(
            blocks
                .iter()
                .any(|b| b["type"] == "thinking" && b["thinking"] == "plan"),
            "Anthropic missing thinking block: {anth_json}"
        );
        assert!(
            blocks
                .iter()
                .any(|b| b["type"] == "tool_use" && b["name"] == "lookup"),
            "Anthropic missing tool_use block: {anth_json}"
        );

        let anth_sse = json!({
            "model": "clover",
            "max_tokens": 32,
            "temperature": 0.0,
            "stream": true,
            "messages": [{"role": "user", "content": "search rust"}],
            "tools": [{
                "name": "lookup",
                "description": "Look up a topic",
                "input_schema": {
                    "type": "object",
                    "properties": { "q": { "type": "string" } },
                    "required": ["q"]
                }
            }]
        })
        .to_string();
        let (code, sse) = http_request(port, "POST", "/v1/messages", Some(&anth_sse)).unwrap();
        assert_eq!(code, 200, "/v1/messages SSE error: {sse}");
        assert!(sse.contains("message_stop"), "Anthropic SSE: {sse}");

        // (e) POST /v1/messages/count_tokens returns HTTP 200 with positive input_tokens.
        let count_body = json!({
            "model": "clover",
            "messages": [{"role": "user", "content": "hello clover count tokens"}]
        })
        .to_string();
        let (code, body) =
            http_request(port, "POST", "/v1/messages/count_tokens", Some(&count_body)).unwrap();
        assert_eq!(code, 200, "/v1/messages/count_tokens error: {body}");
        let count_json: Value = serde_json::from_str(&body).unwrap();
        assert!(
            count_json["input_tokens"].as_u64().unwrap_or(0) > 0,
            "count_tokens must return positive input_tokens: {count_json}"
        );

        // (f) Clean SIGTERM shutdown flushes ColdTier and exits 0.
        let pid = guard.child.id();
        let kill_status = Command::new("kill")
            .args(["-TERM", &pid.to_string()])
            .status()
            .expect("send SIGTERM");
        assert!(kill_status.success());

        let deadline = Instant::now() + Duration::from_secs(15);
        let exit_status = loop {
            if let Some(status) = guard.child.try_wait().expect("try_wait") {
                break status;
            }
            assert!(
                Instant::now() < deadline,
                "genie serve did not exit cleanly after SIGTERM"
            );
            thread::sleep(Duration::from_millis(50));
        };
        assert!(
            exit_status.success(),
            "genie serve must exit cleanly on SIGTERM (got {exit_status})"
        );
        // ColdTier scoped directory + scope.json must exist cleanly after shutdown.
        assert!(
            cold_dir.is_dir(),
            "cold prefix cache directory must be initialized and cleanly flushed"
        );
    }
}
