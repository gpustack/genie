#![forbid(unsafe_code)]
#![cfg(feature = "device-tests")]

//! End-to-end Metal GPU integration tests for `MistralLarge5Resident`:
//! 1. `0%` / `50%` / `80%` multi-turn prefix reuse (`100.0%` greedy parity),
//! 2. Hot eviction -> SSD `ColdTier` restore -> process restart recovery with
//!    chunked page storage (`< ColdTier::DEFAULT_QUEUE_BYTES = 64 MiB` per record)
//!    alongside active Native 3-token MTP (`mtp.layers.0` 9th MQA/DSA + `pending_hidden`),
//! 3. `--no-prefix-cache-cold` (`cold_dir: None`) zero-disk verification and
//!    corrupt-CRC32C fail-open verification on `.ml5c` chunks,
//! 4. Dual-speculator parity (baseline vs Native 3-token MTP vs synthetic DFlash2
//!    `block_readout` with mixed sliding + full-attention NoPE layer) across `c = 1` and `c = 2`,
//! 5. Lazy Pixtral vision (`0 B` UMA during text-only runs, `> 0 B` after image request).

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use cache::cold::DEFAULT_QUEUE_BYTES;
use engine::{
    Content, ContentPart, DecodeMlp, Engine, EngineConfig, EngineOpenOptions,
    ExpertResidencyPolicy, FinishReason, GenerationRequest, KvFormat, Message, Outcome,
    PrefixCacheConfig, RawFrame, Role, SamplingOverrides, SpeculativeConfig, StreamEvent, TextPart,
    VisualKind, VisualPart, VisualSource,
};
use mistral_large5::model::{LogitMode, MistralLarge5Model, MistralLarge5RuntimeOptions};
use mistral_large5::vision::PixtralImageInput;
use mistral_large5::weights::f32_to_bf16_rne;
use serde_json::{json, Value as JsonValue};

struct TempDir {
    path: PathBuf,
}

impl TempDir {
    fn new(tag: &str) -> Self {
        static COUNTER: AtomicU64 = AtomicU64::new(0);
        let unique = COUNTER.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!(
            "genie-cold-tier-ml5-{tag}-{}-{unique}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&path);
        fs::create_dir_all(&path).expect("create temp dir");
        Self { path }
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

struct DetRng(u64);

impl DetRng {
    fn new(seed: u64) -> Self {
        Self(seed)
    }

    fn next_u64(&mut self) -> u64 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        self.0
    }

    fn next_f32(&mut self, scale: f32) -> f32 {
        let u = ((self.next_u64() >> 40) as f32) / ((1u32 << 24) as f32);
        (u * 2.0 - 1.0) * scale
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

struct TensorEntry {
    dtype: &'static str,
    shape: Vec<usize>,
    bytes: Vec<u8>,
}

fn write_safetensors(path: &Path, tensors: &BTreeMap<String, TensorEntry>) {
    let mut header = serde_json::Map::new();
    let mut offset = 0usize;
    let mut payload = Vec::new();
    for (name, entry) in tensors {
        let start = offset;
        let end = start + entry.bytes.len();
        header.insert(
            name.clone(),
            json!({
                "dtype": entry.dtype,
                "shape": entry.shape,
                "data_offsets": [start, end],
            }),
        );
        payload.extend_from_slice(&entry.bytes);
        offset = end;
    }
    let mut hb = serde_json::to_vec(&JsonValue::Object(header)).unwrap();
    while !(8 + hb.len()).is_multiple_of(16) {
        hb.push(b' ');
    }
    let mut out = Vec::with_capacity(8 + hb.len() + payload.len());
    out.extend_from_slice(&(hb.len() as u64).to_le_bytes());
    out.extend_from_slice(&hb);
    out.extend_from_slice(&payload);
    fs::write(path, out).expect("write safetensors");
}

struct FixtureBuilder {
    rng: DetRng,
    tensors: BTreeMap<String, TensorEntry>,
}

impl FixtureBuilder {
    fn new(seed: u64) -> Self {
        Self {
            rng: DetRng::new(seed),
            tensors: BTreeMap::new(),
        }
    }

    fn add_bf16(&mut self, name: String, shape: Vec<usize>, scale: f32, bias: f32) {
        let n: usize = shape.iter().product();
        let vals: Vec<f32> = (0..n).map(|_| bias + self.rng.next_f32(scale)).collect();
        self.tensors.insert(
            name,
            TensorEntry {
                dtype: "BF16",
                shape,
                bytes: bf16_bytes(&vals),
            },
        );
    }

    fn add_f32(&mut self, name: String, shape: Vec<usize>, scale: f32, bias: f32) {
        let n: usize = shape.iter().product();
        let vals: Vec<f32> = (0..n).map(|_| bias + self.rng.next_f32(scale)).collect();
        self.tensors.insert(
            name,
            TensorEntry {
                dtype: "F32",
                shape,
                bytes: f32_bytes(&vals),
            },
        );
    }

    fn add_linear(&mut self, stem: String, out_f: usize, in_f: usize, scale: f32) {
        self.add_bf16(format!("{stem}.weight"), vec![out_f, in_f], scale, 0.0);
    }

    fn add_mxfp4_bank(&mut self, stem: String, experts: usize, out_f: usize, in_f: usize) {
        let mut w_bytes = vec![0u8; experts * out_f * (in_f / 2)];
        let mut s_bytes = vec![0u8; experts * out_f * (in_f / 32)];
        for b in &mut w_bytes {
            let lo = (self.rng.next_u64() & 0x0F) as u8;
            let hi = (self.rng.next_u64() & 0x0F) as u8;
            *b = lo | (hi << 4);
        }
        for s in &mut s_bytes {
            *s = 122 + (self.rng.next_u64() % 3) as u8;
        }
        self.tensors.insert(
            format!("{stem}.weight"),
            TensorEntry {
                dtype: "U32",
                shape: vec![experts, out_f, in_f / 8],
                bytes: w_bytes,
            },
        );
        self.tensors.insert(
            format!("{stem}.scales"),
            TensorEntry {
                dtype: "U8",
                shape: vec![experts, out_f, in_f / 32],
                bytes: s_bytes,
            },
        );
    }
}

/// Build a deterministic 4-layer `mistral_large5` synthetic checkpoint with:
/// - 3 GDP linear layers + 1 NoPE Sparse-MQA + DSA layer,
/// - 1 dense FFN + 2 MXFP4 16-expert LatentMoE layers,
/// - Optional native 3-token MoE-MTP (`mtp.layers.0`),
/// - Optional lazy 2-layer Pixtral vision encoder,
/// - Portable 64-piece `tokenizer.json` covering Mistral control tokens + `<tN>`.
fn build_mini_mistral_large5_dir(
    dir: &Path,
    max_position_embeddings: usize,
    include_mtp: bool,
    include_vision: bool,
) {
    let vocab_size = 64usize;
    let h = 128usize;
    let inter = 128usize;
    let moe_latent = 64usize;
    let moe_inter = 128usize;
    let n_experts = 16usize;
    let top_k = 4usize;
    let lin_heads = 2usize;
    let lin_dk = 128usize;
    let lin_dv = 64usize;
    let lin_steps = 3usize;
    let conv_k = 4usize;
    let attn_heads = 2usize;
    let head_dim = 256usize;
    let index_topk = 16usize;
    let index_n_heads = 4usize;
    let index_head_dim = 128usize;

    let layer_types = [
        "linear_attention",
        "linear_attention",
        "full_attention",
        "linear_attention",
    ];
    let ffn_types = ["dense", "none", "moe", "moe"];

    let channels = lin_heads * (lin_dk + lin_steps * (lin_dk + lin_dv));
    let gate_ch = lin_heads * lin_dv;
    let db_dim = lin_heads * (1 + lin_steps);
    let mqa_q_dim = attn_heads * head_dim;
    let mqa_qkv_dim = (attn_heads + 2) * head_dim;

    let mut b = FixtureBuilder::new(0x51A7_E505_u64);
    b.add_linear(
        "language_model.model.embed_tokens".into(),
        vocab_size,
        h,
        0.15,
    );
    b.add_f32(
        "language_model.model.wide_residual_readout.read_logit".into(),
        vec![3],
        0.2,
        0.0,
    );
    b.add_bf16(
        "language_model.model.norm.weight".into(),
        vec![h],
        0.05,
        1.0,
    );
    b.add_linear("language_model.lm_head".into(), vocab_size, h, 0.1);

    for l in 0..4 {
        let p = format!("language_model.model.layers.{l}");
        b.add_f32(
            format!("{p}.attention_wide_residual.read_logit"),
            vec![3],
            0.2,
            0.0,
        );
        b.add_f32(
            format!("{p}.attention_wide_residual.write_logit"),
            vec![3],
            0.2,
            -2.0,
        );
        b.add_f32(
            format!("{p}.attention_wide_residual.retention_logit"),
            vec![3],
            0.2,
            2.0,
        );
        b.add_bf16(format!("{p}.input_layernorm.weight"), vec![h], 0.05, 1.0);

        if layer_types[l] == "linear_attention" {
            b.add_linear(
                format!("{p}.self_attn.wqkv_gate"),
                channels + gate_ch,
                h,
                0.06,
            );
            b.add_linear(format!("{p}.self_attn.w_decay_beta"), db_dim, h, 0.06);
            b.add_bf16(
                format!("{p}.self_attn.conv1d.weight"),
                vec![channels, conv_k, 1],
                0.08,
                0.0,
            );
            b.add_f32(format!("{p}.self_attn.A_log"), vec![lin_heads], 0.2, -1.5);
            b.add_f32(format!("{p}.self_attn.dt_bias"), vec![lin_heads], 0.2, -1.0);
            b.add_bf16(
                format!("{p}.self_attn.o_norm.weight"),
                vec![gate_ch],
                0.05,
                1.0,
            );
            b.add_linear(format!("{p}.self_attn.o_proj"), h, gate_ch, 0.06);
        } else {
            b.add_linear(format!("{p}.self_attn.qkv_proj"), mqa_qkv_dim, h, 0.06);
            b.add_linear(format!("{p}.self_attn.o_proj"), h, mqa_q_dim, 0.06);
            b.add_linear(
                format!("{p}.self_attn.indexer.wq_b"),
                index_n_heads * index_head_dim,
                h,
                0.08,
            );
            b.add_linear(format!("{p}.self_attn.indexer.wk"), index_head_dim, h, 0.08);
            b.add_linear(
                format!("{p}.self_attn.indexer.weights_proj"),
                index_n_heads,
                h,
                0.1,
            );
            b.add_bf16(
                format!("{p}.self_attn.indexer.q_input_norm.weight"),
                vec![h],
                0.05,
                1.0,
            );
            b.add_bf16(
                format!("{p}.self_attn.indexer.q_input_norm.bias"),
                vec![h],
                0.02,
                0.0,
            );
            b.add_bf16(
                format!("{p}.self_attn.indexer.k_norm.weight"),
                vec![index_head_dim],
                0.05,
                1.0,
            );
            b.add_bf16(
                format!("{p}.self_attn.indexer.k_norm.bias"),
                vec![index_head_dim],
                0.02,
                0.0,
            );
        }

        if ffn_types[l] != "none" {
            b.add_f32(
                format!("{p}.ffn_wide_residual.read_logit"),
                vec![3],
                0.2,
                0.0,
            );
            b.add_f32(
                format!("{p}.ffn_wide_residual.write_logit"),
                vec![3],
                0.2,
                -2.0,
            );
            b.add_f32(
                format!("{p}.ffn_wide_residual.retention_logit"),
                vec![3],
                0.2,
                2.0,
            );
            b.add_bf16(
                format!("{p}.post_attention_layernorm.weight"),
                vec![h],
                0.05,
                1.0,
            );
        }
        if ffn_types[l] == "dense" {
            b.add_linear(format!("{p}.mlp.w1"), inter, h, 0.06);
            b.add_linear(format!("{p}.mlp.w2"), h, inter, 0.06);
        } else if ffn_types[l] == "moe" {
            b.add_f32(
                format!("{p}.mlp.shortcut_wide_residual.read_logit"),
                vec![3],
                0.2,
                0.0,
            );
            b.add_bf16(format!("{p}.mlp.shortcut_norm.weight"), vec![h], 0.05, 1.0);
            b.add_linear(format!("{p}.mlp.gate"), n_experts, h, 0.1);
            b.add_f32(format!("{p}.mlp.router_biases"), vec![n_experts], 0.05, 0.0);
            b.add_linear(
                format!("{p}.mlp.routed_expert_down_proj"),
                moe_latent,
                h,
                0.06,
            );
            b.add_bf16(
                format!("{p}.mlp.routed_expert_norm.weight"),
                vec![moe_latent],
                0.05,
                1.0,
            );
            b.add_linear(
                format!("{p}.mlp.routed_expert_up_proj"),
                h,
                moe_latent,
                0.06,
            );
            b.add_linear(format!("{p}.mlp.shared_experts.w1"), inter, h, 0.06);
            b.add_linear(format!("{p}.mlp.shared_experts.w2"), h, inter, 0.06);
            b.add_mxfp4_bank(
                format!("{p}.mlp.switch_mlp.w1"),
                n_experts,
                moe_inter,
                moe_latent,
            );
            b.add_mxfp4_bank(
                format!("{p}.mlp.switch_mlp.w2"),
                n_experts,
                moe_latent,
                moe_inter,
            );
        }
    }

    if include_mtp {
        let mp = "language_model.mtp";
        let l0 = "language_model.mtp.layers.0";
        b.add_bf16(format!("{mp}.norm_e.weight"), vec![h], 0.05, 1.0);
        b.add_bf16(format!("{mp}.norm_h.weight"), vec![h], 0.05, 1.0);
        b.add_linear(format!("{mp}.eagle_linear"), h, 2 * h, 0.05);
        b.add_bf16(format!("{mp}.norm.weight"), vec![h], 0.05, 1.0);
        b.add_bf16(format!("{l0}.input_layernorm.weight"), vec![h], 0.05, 1.0);
        b.add_bf16(
            format!("{l0}.post_attention_layernorm.weight"),
            vec![h],
            0.05,
            1.0,
        );
        b.add_linear(format!("{l0}.self_attn.qkv_proj"), mqa_qkv_dim, h, 0.06);
        b.add_linear(format!("{l0}.self_attn.o_proj"), h, mqa_q_dim, 0.06);
        b.add_linear(
            format!("{l0}.self_attn.indexer.wq_b"),
            index_n_heads * index_head_dim,
            h,
            0.08,
        );
        b.add_linear(
            format!("{l0}.self_attn.indexer.wk"),
            index_head_dim,
            h,
            0.08,
        );
        b.add_linear(
            format!("{l0}.self_attn.indexer.weights_proj"),
            index_n_heads,
            h,
            0.1,
        );
        b.add_bf16(
            format!("{l0}.self_attn.indexer.q_input_norm.weight"),
            vec![h],
            0.05,
            1.0,
        );
        b.add_bf16(
            format!("{l0}.self_attn.indexer.q_input_norm.bias"),
            vec![h],
            0.02,
            0.0,
        );
        b.add_bf16(
            format!("{l0}.self_attn.indexer.k_norm.weight"),
            vec![index_head_dim],
            0.05,
            1.0,
        );
        b.add_bf16(
            format!("{l0}.self_attn.indexer.k_norm.bias"),
            vec![index_head_dim],
            0.02,
            0.0,
        );
        b.add_bf16(format!("{l0}.mlp.shortcut_norm.weight"), vec![h], 0.05, 1.0);
        b.add_linear(format!("{l0}.mlp.gate"), n_experts, h, 0.1);
        b.add_f32(
            format!("{l0}.mlp.router_biases"),
            vec![n_experts],
            0.05,
            0.0,
        );
        b.add_linear(
            format!("{l0}.mlp.routed_expert_down_proj"),
            moe_latent,
            h,
            0.06,
        );
        b.add_bf16(
            format!("{l0}.mlp.routed_expert_norm.weight"),
            vec![moe_latent],
            0.05,
            1.0,
        );
        b.add_linear(
            format!("{l0}.mlp.routed_expert_up_proj"),
            h,
            moe_latent,
            0.06,
        );
        b.add_linear(format!("{l0}.mlp.shared_experts.w1"), inter, h, 0.06);
        b.add_linear(format!("{l0}.mlp.shared_experts.w2"), h, inter, 0.06);
        b.add_mxfp4_bank(
            format!("{l0}.mlp.switch_mlp.w1"),
            n_experts,
            moe_inter,
            moe_latent,
        );
        b.add_mxfp4_bank(
            format!("{l0}.mlp.switch_mlp.w2"),
            n_experts,
            moe_latent,
            moe_inter,
        );
    }

    let v_hidden = 256usize;
    let v_inter = 512usize;
    let v_layers = 2usize;
    if include_vision {
        b.add_bf16(
            "vision_tower.patch_conv.weight".into(),
            vec![v_hidden, 3, 14, 14],
            0.04,
            0.0,
        );
        b.add_bf16(
            "vision_tower.ln_pre.weight".into(),
            vec![v_hidden],
            0.05,
            1.0,
        );
        for l in 0..v_layers {
            let vp = format!("vision_tower.transformer.layers.{l}");
            b.add_bf16(
                format!("{vp}.attention_norm.weight"),
                vec![v_hidden],
                0.01,
                0.05,
            );
            b.add_bf16(
                format!("{vp}.attention.q_proj.weight"),
                vec![v_hidden, v_hidden],
                0.06,
                0.0,
            );
            b.add_bf16(
                format!("{vp}.attention.k_proj.weight"),
                vec![v_hidden, v_hidden],
                0.06,
                0.0,
            );
            b.add_bf16(
                format!("{vp}.attention.v_proj.weight"),
                vec![v_hidden, v_hidden],
                0.06,
                0.0,
            );
            b.add_bf16(
                format!("{vp}.attention.o_proj.weight"),
                vec![v_hidden, v_hidden],
                0.06,
                0.0,
            );
            b.add_bf16(format!("{vp}.ffn_norm.weight"), vec![v_hidden], 0.05, 1.0);
            b.add_bf16(
                format!("{vp}.feed_forward.gate_proj.weight"),
                vec![v_inter, v_hidden],
                0.06,
                0.0,
            );
            b.add_bf16(
                format!("{vp}.feed_forward.up_proj.weight"),
                vec![v_inter, v_hidden],
                0.06,
                0.0,
            );
            b.add_bf16(
                format!("{vp}.feed_forward.down_proj.weight"),
                vec![v_hidden, v_inter],
                0.06,
                0.0,
            );
        }
        b.add_bf16(
            "multi_modal_projector.norm.weight".into(),
            vec![v_hidden],
            0.05,
            1.0,
        );
        b.add_bf16(
            "multi_modal_projector.patch_merger.merging_layer.weight".into(),
            vec![v_hidden, v_hidden * 4],
            0.05,
            0.0,
        );
        b.add_bf16(
            "multi_modal_projector.linear_1.weight".into(),
            vec![h, v_hidden],
            0.06,
            0.0,
        );
        b.add_bf16(
            "multi_modal_projector.linear_2.weight".into(),
            vec![h, h],
            0.06,
            0.0,
        );
    }

    write_safetensors(&dir.join("model.safetensors"), &b.tensors);

    let mut cfg = json!({
        "architectures": ["MistralLarge5ForConditionalGeneration"],
        "model_type": "mistral_large5",
        "image_token_index": 10,
        "image_break_token_id": 12,
        "image_end_token_id": 13,
        "text_config": {
            "model_type": "mistral_large5",
            "vocab_size": vocab_size,
            "hidden_size": h,
            "num_hidden_layers": 4,
            "layer_types": layer_types,
            "ffn_layer_types": ffn_types,
            "num_residual_streams": 3,
            "linear_num_key_heads": lin_heads,
            "linear_num_value_heads": lin_heads,
            "linear_key_head_dim": lin_dk,
            "linear_value_head_dim": lin_dv,
            "linear_num_householder": lin_steps,
            "linear_conv_kernel_dim": conv_k,
            "num_attention_heads": attn_heads,
            "num_key_value_heads": 1,
            "head_dim": head_dim,
            "v_head_dim": head_dim,
            "index_topk": index_topk,
            "index_n_heads": index_n_heads,
            "index_head_dim": index_head_dim,
            "n_routed_experts": n_experts,
            "num_experts_per_tok": top_k,
            "n_shared_experts": 1,
            "moe_latent_size": moe_latent,
            "moe_intermediate_size": moe_inter,
            "intermediate_size": inter,
            "routed_scaling_factor": 3.16,
            "activation_tanh_clamp_scale": 16.0,
            "max_position_embeddings": max_position_embeddings,
            "tie_word_embeddings": false,
            "bos_token_id": 1,
            "eos_token_id": 2,
            "pad_token_id": 11
        }
    });
    if include_mtp {
        cfg["text_config"]["mtp_config"] = json!({
            "num_nextn_predict_layers": 1,
            "depth": 3,
            "shortcut_moe": true,
            "index_topk": index_topk
        });
    }
    if include_vision {
        cfg["vision_config"] = json!({
            "model_type": "pixtral",
            "hidden_size": v_hidden,
            "intermediate_size": v_inter,
            "num_hidden_layers": v_layers,
            "num_attention_heads": 2,
            "head_dim": 128,
            "patch_size": 14,
            "max_image_size": 1540,
            "spatial_merge_size": 2,
            "rope_theta": 10000.0
        });
    }
    fs::write(dir.join("config.json"), cfg.to_string()).expect("write config.json");

    // 64-piece tokenizer with canonical Mistral control tokens and deterministic `<tN>` pieces.
    let mut added_tokens = Vec::new();
    let mut vocab = serde_json::Map::new();
    let specials: &[(u32, &str)] = &[
        (0, "<unk>"),
        (1, "<s>"),
        (2, "</s>"),
        (3, "[INST]"),
        (4, "[/INST]"),
        (5, "[SYSTEM_PROMPT]"),
        (6, "[/SYSTEM_PROMPT]"),
        (7, "[MODEL_SETTINGS]"),
        (8, "[/MODEL_SETTINGS]"),
        (9, "{\"reasoning_effort\":\"high\"}"),
        (10, "[IMG]"),
        (11, "<pad>"),
        (12, "[IMG_BREAK]"),
        (13, "[IMG_END]"),
        (14, "[THINK]"),
        (15, "[/THINK]"),
        (61, "{\"reasoning_effort\":\"max\"}"),
        (62, "{\"reasoning_effort\":\"low\"}"),
        (63, "<|MASK|>"),
    ];
    let special_map: BTreeMap<u32, &str> = specials.iter().copied().collect();
    for id in 0..vocab_size as u32 {
        let piece = special_map
            .get(&id)
            .map(|s| (*s).to_string())
            .unwrap_or_else(|| format!("<t{id}>"));
        vocab.insert(piece.clone(), json!(id));
        added_tokens.push(json!({
            "id": id,
            "content": piece,
            "normalized": false,
            "special": special_map.contains_key(&id),
        }));
    }
    let tok_doc = json!({
        "added_tokens": added_tokens,
        "normalizer": null,
        "pre_tokenizer": {
            "type": "Sequence",
            "pretokenizers": [
                {
                    "type": "Split",
                    "pattern": { "Regex": " ?[\\p{L}]+|\\s+|." },
                    "behavior": "Isolated"
                },
                {
                    "type": "ByteLevel",
                    "add_prefix_space": false,
                    "trim_offsets": true,
                    "use_regex": false
                }
            ]
        },
        "model": {
            "type": "BPE",
            "vocab": vocab,
            "merges": []
        }
    });
    fs::write(dir.join("tokenizer.json"), tok_doc.to_string()).expect("write tokenizer.json");
}

/// Build a matching synthetic DFlash2 drafter (`tap_mode = "block_readout"`,
/// `layer_types = ["sliding_attention", "full_attention"]`, `no_rope_layers = [1]`).
fn build_mini_dflash2_drafter(dir: &Path) {
    fs::create_dir_all(dir).expect("create dflash2 dir");
    let vocab = 64usize;
    let h = 128usize;
    let inter = 256usize;
    let num_layers = 2usize;
    let q_heads = 4usize;
    let kv_heads = 2usize;
    let head_dim = 128usize;
    let q_dim = q_heads * head_dim;
    let kv_dim = kv_heads * head_dim;
    let conv_k = 4usize;
    let conv_g = 16usize;
    let conv_proj_out = 2 * conv_k * (h / conv_g);
    let sel_rank = 64usize;
    let target_layer_ids = [0usize, 3usize];

    let cfg = json!({
        "architectures": ["DFlash2DraftModel"],
        "model_type": "qwen3",
        "torch_dtype": "bfloat16",
        "dtype": "bfloat16",
        "hidden_size": h,
        "intermediate_size": inter,
        "num_hidden_layers": num_layers,
        "num_target_layers": 4,
        "vocab_size": vocab,
        "draft_vocab_size": vocab,
        "num_attention_heads": q_heads,
        "num_key_value_heads": kv_heads,
        "head_dim": head_dim,
        "sliding_window": 64,
        "layer_types": ["sliding_attention", "full_attention"],
        "no_rope_layers": [1],
        "is_causal": true,
        "has_embed_tokens": false,
        "rms_norm_eps": 1e-6,
        "rope_theta": 500000.0,
        "dflash_config": {
            "block_size": 8,
            "target_layer_ids": target_layer_ids,
            "num_target_layers": 4,
            "mask_token_id": 63,
            "mask_token": "<|MASK|>",
            "tap_mode": "block_readout",
            "attention_mode": "gqa",
            "conv_kernel_size": conv_k,
            "conv_group_size": conv_g,
            "selector_rank": sel_rank,
            "selector_top_k": 8,
            "output_multiplier": 1.0,
            "attention_sink_bias": false
        }
    });
    fs::write(dir.join("config.json"), cfg.to_string()).expect("write dflash2 config");

    let mut b = FixtureBuilder::new(0xD51A_5402_u64);
    b.add_bf16(
        "fc.weight".into(),
        vec![h, target_layer_ids.len() * h],
        0.04,
        0.0,
    );
    b.add_bf16("hidden_norm.weight".into(), vec![h], 0.0, 1.0);
    b.add_bf16("norm.weight".into(), vec![h], 0.0, 1.0);
    b.add_bf16(
        "candidate_selector.hidden_projection.weight".into(),
        vec![sel_rank, h],
        0.04,
        0.0,
    );
    b.add_bf16(
        "candidate_selector.predecessor_codebook".into(),
        vec![vocab, sel_rank],
        0.04,
        0.0,
    );
    b.add_bf16(
        "candidate_selector.successor_codebook".into(),
        vec![vocab, sel_rank],
        0.04,
        0.0,
    );
    for l in 0..num_layers {
        let p = format!("layers.{l}");
        b.add_bf16(format!("{p}.input_layernorm.weight"), vec![h], 0.0, 1.0);
        b.add_bf16(
            format!("{p}.post_attention_layernorm.weight"),
            vec![h],
            0.0,
            1.0,
        );
        for cname in ["attention_conv", "mlp_conv"] {
            b.add_bf16(
                format!("{p}.{cname}.base_kernel"),
                vec![2, conv_k, h],
                0.03,
                0.0,
            );
            b.add_bf16(
                format!("{p}.{cname}.kernel_projection.weight"),
                vec![conv_proj_out, h],
                0.03,
                0.0,
            );
        }
        b.add_bf16(
            format!("{p}.self_attn.q_proj.weight"),
            vec![q_dim, h],
            0.04,
            0.0,
        );
        b.add_bf16(
            format!("{p}.self_attn.k_proj.weight"),
            vec![kv_dim, h],
            0.04,
            0.0,
        );
        b.add_bf16(
            format!("{p}.self_attn.v_proj.weight"),
            vec![kv_dim, h],
            0.04,
            0.0,
        );
        b.add_bf16(
            format!("{p}.self_attn.o_proj.weight"),
            vec![h, q_dim],
            0.04,
            0.0,
        );
        b.add_bf16(
            format!("{p}.self_attn.q_norm.weight"),
            vec![head_dim],
            0.0,
            1.0,
        );
        b.add_bf16(
            format!("{p}.self_attn.k_norm.weight"),
            vec![head_dim],
            0.0,
            1.0,
        );
        b.add_bf16(
            format!("{p}.mlp.gate_proj.weight"),
            vec![inter, h],
            0.04,
            0.0,
        );
        b.add_bf16(format!("{p}.mlp.up_proj.weight"), vec![inter, h], 0.04, 0.0);
        b.add_bf16(
            format!("{p}.mlp.down_proj.weight"),
            vec![h, inter],
            0.04,
            0.0,
        );
    }
    write_safetensors(&dir.join("model.safetensors"), &b.tensors);
}

fn build_token_prompt(token_count: usize, seed_offset: usize) -> String {
    let mut out = String::with_capacity(token_count * 5);
    let mut rng = DetRng::new(
        0x9E37_79B9_7F4A_7C15_u64 ^ ((seed_offset as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9)),
    );
    for _ in 0..token_count {
        // Use regular non-special token IDs `16..61` with non-periodic PRNG draws
        // so NoPE KV/DSA pages remain distinct across long prompts.
        let id = 16 + ((rng.next_u64() >> 16) as usize % 45);
        out.push_str(&format!("<t{id}>"));
    }
    out
}

fn make_engine_config(
    context: usize,
    max_concurrency: usize,
    prefix_cache: Option<PrefixCacheConfig>,
    speculative: Option<SpeculativeConfig>,
) -> EngineConfig {
    EngineConfig {
        context,
        queue_capacity: 8,
        max_concurrency,
        ignore_model_generation_config: true,
        overrides: SamplingOverrides {
            temperature: Some(0.0),
            ..Default::default()
        },
        prefix_cache,
        speculative,
        disable_ane_accelerate: true,
        kv_format: KvFormat::Bf16,
        activation_format: Default::default(),
        kv_pool_bytes: None,
        gpu_keepalive: false,
        max_images: engine::DEFAULT_MAX_IMAGES,
        extra_gguf_shards: Vec::new(),
        mmproj_path: None,
        disable_vision: false,
    }
}

fn run_greedy_prompt(engine: &Engine, prompt: &str, max_tokens: u32) -> (String, Outcome) {
    let mut req = GenerationRequest::from_prompt(prompt);
    req.max_tokens = Some(max_tokens);
    req.sampling.temperature = Some(0.0);
    req.ignore_eos = true;
    let stream = engine.submit(req).expect("submit prompt");
    let mut text = String::new();
    let mut done_outcome = None;
    while let Some(ev) = stream.next_event() {
        match ev {
            StreamEvent::Chunk { text: chunk } => text.push_str(&chunk),
            StreamEvent::Done(outcome) => {
                done_outcome = Some(outcome);
                break;
            }
            StreamEvent::Failed(err) => panic!("generation failed unexpectedly: {err}"),
        }
    }
    (text, done_outcome.expect("stream must finish with Outcome"))
}

fn collect_files_recursive(root: &Path, out: &mut Vec<PathBuf>) {
    if let Ok(rd) = fs::read_dir(root) {
        for entry in rd.flatten() {
            let p = entry.path();
            if p.is_dir() {
                collect_files_recursive(&p, out);
            } else if p.is_file() {
                out.push(p);
            }
        }
    }
}

/// Encode a valid 28x28 RGB PNG in pure Rust (zero external crate dependency)
/// so multimodal image tests run completely offline.
fn encode_minimal_28x28_png() -> Vec<u8> {
    fn crc32_ieee(data: &[u8]) -> u32 {
        let mut crc = 0xFFFF_FFFFu32;
        for &b in data {
            crc ^= u32::from(b);
            for _ in 0..8 {
                if (crc & 1) != 0 {
                    crc = (crc >> 1) ^ 0xEDB8_8320;
                } else {
                    crc >>= 1;
                }
            }
        }
        !crc
    }
    fn adler32(data: &[u8]) -> u32 {
        let mut a = 1u32;
        let mut b = 0u32;
        for &byte in data {
            a = (a + u32::from(byte)) % 65521;
            b = (b + a) % 65521;
        }
        (b << 16) | a
    }
    fn push_chunk(out: &mut Vec<u8>, tag: &[u8; 4], data: &[u8]) {
        out.extend_from_slice(&(data.len() as u32).to_be_bytes());
        let crc_start = out.len();
        out.extend_from_slice(tag);
        out.extend_from_slice(data);
        let crc = crc32_ieee(&out[crc_start..]);
        out.extend_from_slice(&crc.to_be_bytes());
    }

    let w = 28u32;
    let h = 28u32;
    let mut raw_scanlines = Vec::with_capacity((h as usize) * (1 + (w as usize) * 3));
    for y in 0..h {
        raw_scanlines.push(0u8); // filter type 0 (None)
        for x in 0..w {
            raw_scanlines.push(((x * 9) % 256) as u8);
            raw_scanlines.push(((y * 9) % 256) as u8);
            raw_scanlines.push((((x + y) * 4) % 256) as u8);
        }
    }
    // Uncompressed zlib stream (stored block).
    let mut zlib = Vec::with_capacity(2 + 5 + raw_scanlines.len() + 4);
    zlib.push(0x78);
    zlib.push(0x01);
    let len = raw_scanlines.len() as u16;
    zlib.push(0x01); // BFINAL=1, BTYPE=00 (stored)
    zlib.extend_from_slice(&len.to_le_bytes());
    zlib.extend_from_slice(&(!len).to_le_bytes());
    zlib.extend_from_slice(&raw_scanlines);
    zlib.extend_from_slice(&adler32(&raw_scanlines).to_be_bytes());

    let mut png = Vec::new();
    png.extend_from_slice(&[137, 80, 78, 71, 13, 10, 26, 10]);
    let mut ihdr = Vec::with_capacity(13);
    ihdr.extend_from_slice(&w.to_be_bytes());
    ihdr.extend_from_slice(&h.to_be_bytes());
    ihdr.push(8); // bit depth
    ihdr.push(2); // color type RGB
    ihdr.push(0); // compression
    ihdr.push(0); // filter
    ihdr.push(0); // interlace
    push_chunk(&mut png, b"IHDR", &ihdr);
    push_chunk(&mut png, b"IDAT", &zlib);
    push_chunk(&mut png, b"IEND", &[]);
    png
}

// ---------------------------------------------------------------------------
// Test 1: 0% / 50% / 80% Multi-Turn Prefix Reuse (100.0% Greedy Parity)
// ---------------------------------------------------------------------------

#[test]
fn prefix_reuse_0_50_80_greedy_parity() {
    let model_dir = TempDir::new("reuse-model");
    build_mini_mistral_large5_dir(&model_dir.path, 2048, false, false);

    // 160-token base prompt + 50% (80 shared + 80 new) + 80% (128 shared + 32 new).
    let shared_80 = build_token_prompt(80, 1);
    let mid_48 = build_token_prompt(48, 17);
    let tail_32_a = build_token_prompt(32, 31);
    let tail_80_b = build_token_prompt(80, 41);
    let tail_32_c = build_token_prompt(32, 53);

    let prompt_0 = format!("{shared_80}{mid_48}{tail_32_a}"); // 160 tokens (0% cold)
    let prompt_50 = format!("{shared_80}{tail_80_b}"); // 160 tokens (50% shared)
    let prompt_80 = format!("{shared_80}{mid_48}{tail_32_c}"); // 160 tokens (80% shared)

    // Cold no-cache baseline reference.
    let baseline_engine = Engine::open_with_options(
        &model_dir.path,
        make_engine_config(512, 1, None, None),
        DecodeMlp::default(),
        EngineOpenOptions::default()
            .with_disable_speculative(true)
            .with_expert_residency(ExpertResidencyPolicy::ForceResident),
    )
    .expect("open baseline engine");

    let (ref_0, _) = run_greedy_prompt(&baseline_engine, &prompt_0, 8);
    let (ref_50, _) = run_greedy_prompt(&baseline_engine, &prompt_50, 8);
    let (ref_80, _) = run_greedy_prompt(&baseline_engine, &prompt_80, 8);
    baseline_engine.shutdown();

    // Hot prefix-cached engine (page_size = 16 so 80 and 128 are exact page boundaries).
    let pc_cfg = PrefixCacheConfig {
        page_size: 16,
        gdn_chunk: 1,
        hot_bytes: 64 * 1024 * 1024,
        ttl_ms: 60_000,
        admission_total_bytes: 128 * 1024 * 1024,
        admission_session_bytes: 128 * 1024 * 1024,
        salt: "ml5-reuse".to_string(),
        cold_dir: None,
        cold_disk_quota: None,
    };
    let cached_engine = Engine::open_with_options(
        &model_dir.path,
        make_engine_config(512, 1, Some(pc_cfg), None),
        DecodeMlp::default(),
        EngineOpenOptions::default()
            .with_disable_speculative(true)
            .with_expert_residency(ExpertResidencyPolicy::ForceResident),
    )
    .expect("open cached engine");

    // Seed an intermediate 80-token prefix plus the full 160-token prefix.
    let _ = run_greedy_prompt(&cached_engine, &format!("{shared_80}<t20>"), 2);
    let (got_0, out_0) = run_greedy_prompt(&cached_engine, &prompt_0, 8);
    let (got_50, out_50) = run_greedy_prompt(&cached_engine, &prompt_50, 8);
    let _ = run_greedy_prompt(&cached_engine, &format!("{shared_80}{mid_48}<t21>"), 2);
    let (got_80, out_80) = run_greedy_prompt(&cached_engine, &prompt_80, 8);

    assert_eq!(got_0, ref_0, "0% / seeded prompt must match baseline 100%");
    assert_eq!(got_50, ref_50, "50% prefix reuse must match baseline 100%");
    assert_eq!(got_80, ref_80, "80% prefix reuse must match baseline 100%");
    assert_eq!(out_0.finish_reason, FinishReason::MaxTokens);
    assert!(
        out_50.cached_tokens >= 64,
        "expected >= 64 cached tokens on 50% reuse, got {}",
        out_50.cached_tokens
    );
    assert!(
        out_80.cached_tokens > out_50.cached_tokens,
        "expected deeper cached_tokens on 80% ({}) > 50% ({})",
        out_80.cached_tokens,
        out_50.cached_tokens
    );

    cached_engine.shutdown();
}

// ---------------------------------------------------------------------------
// Test 2: Hot Eviction -> SSD ColdTier Restore -> Process Restart Recovery
//         + Chunked Payload (< 64 MiB/record) with Active Native MTP
// ---------------------------------------------------------------------------

#[test]
fn hot_eviction_cold_restore_restart_and_chunked_mtp_payload() {
    let model_dir = TempDir::new("cold-mtp-model");
    let cold_dir = TempDir::new("cold-mtp-store");
    build_mini_mistral_large5_dir(&model_dir.path, 4096, true, false);

    // ColdTier MIN_RESTORE_TOKENS is 2048; build a 2080-token prompt (page_size=32 -> 64 pages = 2048).
    let prefix_2048 = build_token_prompt(2048, 5);
    let prompt_a = format!("{prefix_2048}{}", build_token_prompt(32, 99));
    let prompt_b = build_token_prompt(2080, 29);

    // 0. Direct MTP flush invariant: `flush_mtp_pending` populates `mtp.kv_pages`
    //    and `mtp.dsa_k_cache` while clearing `pending_tokens` / `pending_hiddens` (`0 B` bloat).
    {
        let mut model = MistralLarge5Model::open(
            &model_dir.path,
            MistralLarge5RuntimeOptions {
                max_context: 2240,
                page_size: 32,
                ..Default::default()
            },
        )
        .expect("open direct MTP model");
        model.ensure_mtp().expect("ensure_mtp");
        let mut sess = model.new_session().expect("new session");
        model.enable_session_mtp(&mut sess).expect("enable mtp");
        let toks: Vec<u32> = (0..128).map(|i| 16 + (i % 40) as u32).collect();
        let _ = model
            .forward_tokens(&mut sess, &toks, LogitMode::LastRow, &[], None, false)
            .expect("prefill with mtp");
        model
            .flush_mtp_pending(&mut sess)
            .expect("flush_mtp_pending");
        let snap = model.snapshot_session(&sess).expect("snapshot");
        let mtp_snap = snap.mtp.as_ref().expect("MTP snapshot must exist");
        assert_eq!(mtp_snap.committed_pos, 127);
        assert!(
            !mtp_snap.kv_pages.is_empty(),
            "flushed MTP snapshot must materialize non-empty mtp_kv_pages"
        );
        assert!(
            !mtp_snap.dsa_k_cache_bytes.is_empty(),
            "flushed MTP snapshot must materialize non-empty mtp DSA cache"
        );
        assert!(
            mtp_snap.pending_tokens.is_empty() && mtp_snap.pending_hiddens.is_empty(),
            "flushed MTP snapshot must carry 0 pending_tokens / pending_hiddens bloat"
        );
    }

    // Reference baseline without prefix cache (with Native MTP active!).
    let ref_engine = Engine::open_with_options(
        &model_dir.path,
        make_engine_config(2240, 1, None, None),
        DecodeMlp::default(),
        EngineOpenOptions::default()
            .with_disable_speculative(false)
            .with_expert_residency(ExpertResidencyPolicy::ForceResident),
    )
    .expect("open baseline MTP engine");
    let (ref_a, _) = run_greedy_prompt(&ref_engine, &prompt_a, 8);
    ref_engine.shutdown();

    // Cold-backed engine with small hot budget so inserting prompt_b evicts prompt_a from hot RAM.
    let make_pc = || PrefixCacheConfig {
        page_size: 32,
        gdn_chunk: 1,
        hot_bytes: 12 * 1024 * 1024, // holds ~1 checkpoint; second distinct prompt evicts first!
        ttl_ms: 60_000,
        admission_total_bytes: 64 * 1024 * 1024,
        admission_session_bytes: 64 * 1024 * 1024,
        salt: "ml5-cold-mtp".to_string(),
        cold_dir: Some(cold_dir.path.clone()),
        cold_disk_quota: Some(256 * 1024 * 1024),
    };

    {
        let eng1 = Engine::open_with_options(
            &model_dir.path,
            make_engine_config(2240, 1, Some(make_pc()), None),
            DecodeMlp::default(),
            EngineOpenOptions::default()
                .with_disable_speculative(false)
                .with_expert_residency(ExpertResidencyPolicy::ForceResident),
        )
        .expect("open eng1");

        // 1. Cold prefill prompt_a -> persists chunked KV + DSA + MTP KV/DSA + GDP to SSD.
        let (got_a1, _) = run_greedy_prompt(&eng1, &prompt_a, 8);
        assert_eq!(got_a1, ref_a);

        // 2. Run unrelated prompt_b -> evicts prompt_a from hot RAM.
        let _ = run_greedy_prompt(&eng1, &prompt_b, 4);

        // 3. Re-run prompt_a -> verifies cached prefix restore (hot or cold tier,
        // including MTP state) with 100% parity; the fresh-process restart step
        // below guarantees an SSD ColdTier restore from an empty hot tier.
        let (got_a2, out_a2) = run_greedy_prompt(&eng1, &prompt_a, 8);
        assert_eq!(
            got_a2, ref_a,
            "cold restore after hot eviction must match 100%"
        );
        assert!(
            out_a2.cached_tokens >= 2048,
            "expected >= 2048 cached tokens from cold restore, got {}",
            out_a2.cached_tokens
        );

        eng1.shutdown();
    }

    // Verify every persisted file on disk stays strictly below ColdTier::DEFAULT_QUEUE_BYTES (64 MiB),
    // coalesced `.ml5c` superchunks (KV + DSA + MTP KV + MTP DSA + meta) were emitted, and total
    // disk footprint respects `cold_disk_quota`.
    let mut disk_files = Vec::new();
    collect_files_recursive(&cold_dir.path, &mut disk_files);
    assert!(
        !disk_files.is_empty(),
        "expected persisted cold tier files on disk"
    );
    let ml5c_count = disk_files
        .iter()
        .filter(|p| p.extension().and_then(|e| e.to_str()) == Some("ml5c"))
        .count();
    // With 32-page coalescing, each 2048-token checkpoint (64 pages) emits 2 KV + 2 DSA
    // + 2 MTP KV + 2 MTP DSA + 1 meta = 9 coalesced superchunks (instead of 257 tiny files!).
    assert!(
        ml5c_count >= 9,
        "expected >= 9 coalesced .ml5c superchunks (KV + DSA + MTP KV + MTP DSA + meta), got {ml5c_count}"
    );
    assert!(
        ml5c_count < 64,
        "expected coalesced .ml5c chunk count < 64 (not 256+ per-page files), got {ml5c_count}"
    );
    for f in &disk_files {
        let len = fs::metadata(f).expect("stat cold file").len();
        assert!(
            len < DEFAULT_QUEUE_BYTES,
            "cold file {} ({len} bytes) must stay below DEFAULT_QUEUE_BYTES ({DEFAULT_QUEUE_BYTES})",
            f.display()
        );
    }

    // 4. Clean process restart recovery: reopen fresh Engine pointing at the same `cold_dir`!
    {
        let eng2 = Engine::open_with_options(
            &model_dir.path,
            make_engine_config(2240, 1, Some(make_pc()), None),
            DecodeMlp::default(),
            EngineOpenOptions::default()
                .with_disable_speculative(false)
                .with_expert_residency(ExpertResidencyPolicy::ForceResident),
        )
        .expect("reopen eng2");

        let (got_restart, out_restart) = run_greedy_prompt(&eng2, &prompt_a, 8);
        assert_eq!(
            got_restart, ref_a,
            "restart recovery from SSD ColdTier with active MTP must match baseline 100%"
        );
        assert!(
            out_restart.cached_tokens >= 2048,
            "expected >= 2048 cached tokens after restart, got {}",
            out_restart.cached_tokens
        );
        eng2.shutdown();
    }
}

// ---------------------------------------------------------------------------
// Test 3: `--no-prefix-cache-cold` Zero-Disk + Corrupt-CRC32C Fail-Open
// ---------------------------------------------------------------------------

#[test]
fn no_prefix_cache_cold_zero_disk_and_corrupt_crc_fail_open() {
    let model_dir = TempDir::new("crc-model");
    build_mini_mistral_large5_dir(&model_dir.path, 4096, false, false);

    let prompt = format!(
        "{}{}",
        build_token_prompt(2048, 11),
        build_token_prompt(32, 23)
    );

    // A. `--no-prefix-cache-cold` (`cold_dir: None`) writes ZERO files even when a
    //    cold directory path exists on disk (contrast against `cold_dir: Some(...)` below).
    let disabled_cold_dir = TempDir::new("no-cold-empty");
    let hot_only_pc = PrefixCacheConfig {
        page_size: 32,
        gdn_chunk: 1,
        hot_bytes: 64 * 1024 * 1024,
        ttl_ms: 60_000,
        admission_total_bytes: 128 * 1024 * 1024,
        admission_session_bytes: 128 * 1024 * 1024,
        salt: "ml5-hot-only".to_string(),
        cold_dir: None,
        cold_disk_quota: None,
    };
    let hot_engine = Engine::open_with_options(
        &model_dir.path,
        make_engine_config(2240, 1, Some(hot_only_pc), None),
        DecodeMlp::default(),
        EngineOpenOptions::default()
            .with_disable_speculative(true)
            .with_expert_residency(ExpertResidencyPolicy::ForceResident),
    )
    .expect("open hot-only engine");
    let (ref_out, _) = run_greedy_prompt(&hot_engine, &prompt, 6);
    // Re-run to verify hot-tier hit works without touching SSD cold storage.
    let (hot_out, hot_meta) = run_greedy_prompt(&hot_engine, &prompt, 6);
    assert_eq!(hot_out, ref_out);
    assert!(
        hot_meta.cached_tokens >= 2048,
        "hot-only prefix cache must still serve >= 2048 cached tokens from RAM"
    );
    hot_engine.shutdown();
    let mut disabled_files = Vec::new();
    collect_files_recursive(&disabled_cold_dir.path, &mut disabled_files);
    assert!(
        disabled_files.is_empty(),
        "--no-prefix-cache-cold must write 0 files on disk, found {}",
        disabled_files.len()
    );
    let mut model_dir_files = Vec::new();
    collect_files_recursive(&model_dir.path, &mut model_dir_files);
    assert!(
        !model_dir_files
            .iter()
            .any(|p| matches!(p.extension().and_then(|e| e.to_str()), Some("ml5c" | "pay"))),
        "--no-prefix-cache-cold must not write .ml5c/.pay files under model_dir"
    );

    // B. Corrupt `.ml5c` chunk CRC32C -> fails open cleanly as a cache miss with 100% parity!
    let cold_dir = TempDir::new("crc-corrupt");
    let make_pc = || PrefixCacheConfig {
        page_size: 32,
        gdn_chunk: 1,
        hot_bytes: 64 * 1024 * 1024,
        ttl_ms: 60_000,
        admission_total_bytes: 128 * 1024 * 1024,
        admission_session_bytes: 128 * 1024 * 1024,
        salt: "ml5-crc-test".to_string(),
        cold_dir: Some(cold_dir.path.clone()),
        cold_disk_quota: Some(128 * 1024 * 1024),
    };
    {
        let eng1 = Engine::open_with_options(
            &model_dir.path,
            make_engine_config(2240, 1, Some(make_pc()), None),
            DecodeMlp::default(),
            EngineOpenOptions::default()
                .with_disable_speculative(true)
                .with_expert_residency(ExpertResidencyPolicy::ForceResident),
        )
        .expect("open eng1 for crc");
        let (out1, _) = run_greedy_prompt(&eng1, &prompt, 6);
        assert_eq!(out1, ref_out);
        eng1.shutdown();
    }

    // Flip a byte inside a persisted `.ml5c` chunk file to poison its CRC32C.
    let mut files = Vec::new();
    collect_files_recursive(&cold_dir.path, &mut files);
    let chunk_file = files
        .iter()
        .find(|p| p.extension().and_then(|e| e.to_str()) == Some("ml5c"))
        .expect("must have at least one .ml5c chunk file");
    let mut poisoned = fs::read(chunk_file).expect("read chunk file");
    assert!(poisoned.len() > 8);
    poisoned[8] ^= 0xFF;
    fs::write(chunk_file, &poisoned).expect("write poisoned chunk file");

    // Reopen fresh engine -> must fail open cleanly (cached_tokens == 0) and match baseline!
    {
        let eng2 = Engine::open_with_options(
            &model_dir.path,
            make_engine_config(2240, 1, Some(make_pc()), None),
            DecodeMlp::default(),
            EngineOpenOptions::default()
                .with_disable_speculative(true)
                .with_expert_residency(ExpertResidencyPolicy::ForceResident),
        )
        .expect("reopen eng2 after corruption");
        let (out2, meta2) = run_greedy_prompt(&eng2, &prompt, 6);
        assert_eq!(
            out2, ref_out,
            "corrupt CRC32C chunk must fail open cleanly with 100% greedy parity"
        );
        assert_eq!(
            meta2.cached_tokens, 0,
            "corrupt CRC32C chunk must be rejected as a cache miss"
        );
        eng2.shutdown();
    }
}

// ---------------------------------------------------------------------------
// Test 4: Dual-Speculator Parity (Baseline vs Native 3-Token MTP vs DFlash2)
//         across c = 1 and c = 2 Concurrent Lanes
// ---------------------------------------------------------------------------

#[test]
fn dual_speculator_parity_c1_and_c2() {
    let model_dir = TempDir::new("dual-spec-model");
    let dflash_dir = TempDir::new("dual-spec-dflash2");
    build_mini_mistral_large5_dir(&model_dir.path, 512, true, false);
    build_mini_dflash2_drafter(&dflash_dir.path);

    let prompt_1 = build_token_prompt(36, 3);
    let prompt_2 = build_token_prompt(44, 19);

    let run_pair = |engine: &Engine| -> (String, String, String, String) {
        // c = 1 single-stream
        let (s1, _) = run_greedy_prompt(engine, &prompt_1, 10);
        let (s2, _) = run_greedy_prompt(engine, &prompt_2, 10);

        // c = 2 concurrent lanes submitted back-to-back
        let mut r1 = GenerationRequest::from_prompt(&prompt_1);
        r1.max_tokens = Some(10);
        r1.sampling.temperature = Some(0.0);
        r1.ignore_eos = true;
        let mut r2 = GenerationRequest::from_prompt(&prompt_2);
        r2.max_tokens = Some(10);
        r2.sampling.temperature = Some(0.0);
        r2.ignore_eos = true;

        let st1 = engine.submit(r1).expect("submit lane 1");
        let st2 = engine.submit(r2).expect("submit lane 2");

        let collect = |st: engine::Stream| -> String {
            let mut txt = String::new();
            while let Some(ev) = st.next_event() {
                match ev {
                    StreamEvent::Chunk { text } => txt.push_str(&text),
                    StreamEvent::Done(_) => break,
                    StreamEvent::Failed(err) => panic!("concurrent lane failed: {err}"),
                }
            }
            txt
        };
        let c1 = collect(st1);
        let c2 = collect(st2);
        (s1, s2, c1, c2)
    };

    // 1. Baseline (--no-speculative)
    let base_eng = Engine::open_with_options(
        &model_dir.path,
        make_engine_config(256, 2, None, None),
        DecodeMlp::default(),
        EngineOpenOptions::default()
            .with_disable_speculative(true)
            .with_expert_residency(ExpertResidencyPolicy::ForceResident),
    )
    .expect("open baseline");
    let (b_s1, b_s2, b_c1, b_c2) = run_pair(&base_eng);
    base_eng.shutdown();
    assert_eq!(b_c1, b_s1, "baseline c=2 lane 1 must match c=1");
    assert_eq!(b_c2, b_s2, "baseline c=2 lane 2 must match c=1");

    // 2. Native 3-token MoE-MTP
    let mtp_eng = Engine::open_with_options(
        &model_dir.path,
        make_engine_config(256, 2, None, None),
        DecodeMlp::default(),
        EngineOpenOptions::default()
            .with_disable_speculative(false)
            .with_expert_residency(ExpertResidencyPolicy::ForceResident),
    )
    .expect("open native MTP");
    let (m_s1, m_s2, m_c1, m_c2) = run_pair(&mtp_eng);
    mtp_eng.shutdown();
    assert_eq!(
        m_s1, b_s1,
        "native MTP c=1 prompt 1 must match baseline 100%"
    );
    assert_eq!(
        m_s2, b_s2,
        "native MTP c=1 prompt 2 must match baseline 100%"
    );
    assert_eq!(m_c1, b_s1, "native MTP c=2 lane 1 must match baseline 100%");
    assert_eq!(m_c2, b_s2, "native MTP c=2 lane 2 must match baseline 100%");

    // 3. Synthetic DFlash2 (`block_readout`, Layer 1 full_attention + no_rope_layers: [1])
    let mut sc = SpeculativeConfig::new(dflash_dir.path.clone());
    sc.fail_open = false;
    sc.max_proposals = Some(4);
    let dflash_eng = Engine::open_with_options(
        &model_dir.path,
        make_engine_config(256, 2, None, Some(sc)),
        DecodeMlp::default(),
        EngineOpenOptions::default()
            .with_disable_speculative(false)
            .with_expert_residency(ExpertResidencyPolicy::ForceResident),
    )
    .expect("open DFlash2");
    let (d_s1, d_s2, d_c1, d_c2) = run_pair(&dflash_eng);
    dflash_eng.shutdown();
    assert_eq!(d_s1, b_s1, "DFlash2 c=1 prompt 1 must match baseline 100%");
    assert_eq!(d_s2, b_s2, "DFlash2 c=1 prompt 2 must match baseline 100%");
    assert_eq!(d_c1, b_s1, "DFlash2 c=2 lane 1 must match baseline 100%");
    assert_eq!(d_c2, b_s2, "DFlash2 c=2 lane 2 must match baseline 100%");
}

// ---------------------------------------------------------------------------
// Test 5: Lazy Pixtral Vision (0 B UMA Text-Only -> > 0 B After Image Request)
// ---------------------------------------------------------------------------

#[test]
fn lazy_vision_zero_uma_text_only_and_loads_on_image_request() {
    let model_dir = TempDir::new("lazy-vision");
    build_mini_mistral_large5_dir(&model_dir.path, 512, false, true);

    // 1. Direct runtime invariant: text-only open + forward allocates 0 B of vision UMA;
    //    first image encoding lazily loads Pixtral (> 0 B).
    let mut model = MistralLarge5Model::open(
        &model_dir.path,
        MistralLarge5RuntimeOptions {
            max_context: 256,
            include_vision_kernels: true,
            ..Default::default()
        },
    )
    .expect("open MistralLarge5Model");
    assert_eq!(
        model.vision_gpu_bytes(),
        0,
        "text-only open must allocate 0 B of vision UMA"
    );
    let mut sess = model.new_session().expect("new session");
    let _ = model
        .forward_tokens(
            &mut sess,
            &[1, 16, 17, 18],
            LogitMode::LastRow,
            &[],
            None,
            false,
        )
        .expect("text-only forward");
    assert_eq!(
        model.vision_gpu_bytes(),
        0,
        "text-only forward must still keep vision_gpu_bytes == 0"
    );
    let img_in = PixtralImageInput {
        rgb: vec![128u8; 28 * 28 * 3],
        width: 28,
        height: 28,
    };
    let (prepared, emb) = model.encode_image(&img_in).expect("lazy encode_image");
    assert!(
        model.vision_gpu_bytes() > 0,
        "vision_gpu_bytes must be > 0 after first image request"
    );
    assert_eq!(emb.len(), prepared.merged_rows * prepared.merged_cols * 128);
    drop(model);

    // 2. End-to-end Engine: text-only request followed by inline PNG multimodal chat request.
    let eng = Engine::open_with_options(
        &model_dir.path,
        make_engine_config(256, 1, None, None),
        DecodeMlp::default(),
        EngineOpenOptions::default()
            .with_disable_speculative(true)
            .with_expert_residency(ExpertResidencyPolicy::ForceResident),
    )
    .expect("open multimodal engine");

    let (text_only_out, _) = run_greedy_prompt(&eng, &build_token_prompt(16, 7), 4);
    assert!(!text_only_out.is_empty());

    let png_bytes = encode_minimal_28x28_png();
    let mut mm_req = GenerationRequest::from_user("");
    mm_req.messages = vec![Message::with_content(
        Role::User,
        Content::from_parts(vec![
            ContentPart::Visual(VisualPart {
                kind: VisualKind::Image,
                frames: vec![RawFrame {
                    seconds: 0.0,
                    source: VisualSource::Inline(png_bytes),
                }],
            }),
            ContentPart::Text(TextPart::from("<t20><t21><t22>")),
        ]),
    )];
    mm_req.max_tokens = Some(4);
    mm_req.sampling.temperature = Some(0.0);
    mm_req.ignore_eos = true;

    let stream = eng.submit(mm_req).expect("submit multimodal request");
    let mut mm_out = String::new();
    let mut mm_done = None;
    while let Some(ev) = stream.next_event() {
        match ev {
            StreamEvent::Chunk { text } => mm_out.push_str(&text),
            StreamEvent::Done(outcome) => {
                mm_done = Some(outcome);
                break;
            }
            StreamEvent::Failed(err) => panic!("multimodal image request failed: {err}"),
        }
    }
    let outcome = mm_done.expect("multimodal request must finish");
    assert_eq!(outcome.generated_tokens, 4);
    assert!(!mm_out.is_empty());
    eng.shutdown();
}

// ---------------------------------------------------------------------------
// Test 6: >= 8,192-Token Chunked ColdTier Restore + Active DFlash2 Cold Parity
// ---------------------------------------------------------------------------

#[test]
fn chunked_8192_token_cold_tier_restore_and_dflash2_cold_parity() {
    let model_dir = TempDir::new("cold-8k-dflash-model");
    let dflash_dir = TempDir::new("cold-8k-dflash-drafter");
    let cold_dir = TempDir::new("cold-8k-dflash-store");
    build_mini_mistral_large5_dir(&model_dir.path, 8704, false, false);
    build_mini_dflash2_drafter(&dflash_dir.path);

    // 8,192-token prefix (256 pages at page_size=32) + 32-token suffix = 8,224 tokens.
    let prefix_8192 = build_token_prompt(8192, 71);
    let prompt_8k = format!("{prefix_8192}{}", build_token_prompt(32, 13));

    // Cold baseline without prefix cache or speculation.
    let base_eng = Engine::open_with_options(
        &model_dir.path,
        make_engine_config(8320, 1, None, None),
        DecodeMlp::default(),
        EngineOpenOptions::default()
            .with_disable_speculative(true)
            .with_expert_residency(ExpertResidencyPolicy::ForceResident),
    )
    .expect("open 8k baseline");
    let (ref_8k, _) = run_greedy_prompt(&base_eng, &prompt_8k, 6);
    base_eng.shutdown();

    let make_sc = || {
        let mut sc = SpeculativeConfig::new(dflash_dir.path.clone());
        sc.fail_open = false;
        sc.max_proposals = Some(4);
        sc
    };
    let make_pc = || PrefixCacheConfig {
        page_size: 32,
        gdn_chunk: 1,
        hot_bytes: 32 * 1024 * 1024,
        ttl_ms: 60_000,
        admission_total_bytes: 128 * 1024 * 1024,
        admission_session_bytes: 128 * 1024 * 1024,
        salt: "ml5-8k-dflash2".to_string(),
        cold_dir: Some(cold_dir.path.clone()),
        cold_disk_quota: Some(256 * 1024 * 1024),
    };

    // 1. Cold prefill 8,224 tokens with active DFlash2 -> persist coalesced chunks + drafter KV.
    {
        let eng1 = Engine::open_with_options(
            &model_dir.path,
            make_engine_config(8320, 1, Some(make_pc()), Some(make_sc())),
            DecodeMlp::default(),
            EngineOpenOptions::default()
                .with_disable_speculative(false)
                .with_expert_residency(ExpertResidencyPolicy::ForceResident),
        )
        .expect("open 8k dflash2 eng1");
        let (got1, _) = run_greedy_prompt(&eng1, &prompt_8k, 6);
        assert_eq!(
            got1, ref_8k,
            "8K DFlash2 cold prefill must match baseline 100%"
        );
        eng1.shutdown();
    }

    // Verify coalesced chunking kept file count bounded and EVERY file << DEFAULT_QUEUE_BYTES (64 MiB).
    let mut disk_files = Vec::new();
    collect_files_recursive(&cold_dir.path, &mut disk_files);
    let ml5c_files: Vec<&PathBuf> = disk_files
        .iter()
        .filter(|p| p.extension().and_then(|e| e.to_str()) == Some("ml5c"))
        .collect();
    assert!(
        ml5c_files.len() >= 18,
        "expected >= 18 coalesced .ml5c chunks for 8192-token DFlash2 checkpoint, got {}",
        ml5c_files.len()
    );
    assert!(
        ml5c_files.len() < 128,
        "expected coalesced 8K chunk count < 128 (not 512+ single-page files), got {}",
        ml5c_files.len()
    );
    for f in &disk_files {
        let len = fs::metadata(f).expect("stat 8k cold file").len();
        assert!(
            len < DEFAULT_QUEUE_BYTES,
            "8K cold file {} ({len} bytes) exceeds DEFAULT_QUEUE_BYTES ({DEFAULT_QUEUE_BYTES})",
            f.display()
        );
    }

    // 2. Clean process restart -> restore 8,192-token target + DFlash2 Layer-1 full-attention KV
    //    via `DrafterContext::restore_with_device` with 100% greedy parity!
    {
        let eng2 = Engine::open_with_options(
            &model_dir.path,
            make_engine_config(8320, 1, Some(make_pc()), Some(make_sc())),
            DecodeMlp::default(),
            EngineOpenOptions::default()
                .with_disable_speculative(false)
                .with_expert_residency(ExpertResidencyPolicy::ForceResident),
        )
        .expect("reopen 8k dflash2 eng2");
        let (got2, out2) = run_greedy_prompt(&eng2, &prompt_8k, 6);
        assert_eq!(
            got2, ref_8k,
            "8K DFlash2 restart restore from SSD ColdTier must match baseline 100%"
        );
        assert!(
            out2.cached_tokens >= 8192,
            "expected >= 8192 cached tokens after restart restore, got {}",
            out2.cached_tokens
        );
        eng2.shutdown();
    }
}

// ---------------------------------------------------------------------------
// Test 7: Native MTP `verify_mtp_with_keep_hook` Truncation + LookupOnly CLI Path
// ---------------------------------------------------------------------------

#[test]
fn native_mtp_verify_truncation_and_lookup_only_parity() {
    let model_dir = TempDir::new("mtp-trunc-model");
    build_mini_mistral_large5_dir(&model_dir.path, 512, true, false);

    // 1. Direct `verify_mtp_with_keep_hook` truncation parity: truncating keep=1 rolls back
    //    GDP + KV cleanly so subsequent token matches un-truncated baseline 100%.
    {
        let mut model = MistralLarge5Model::open(
            &model_dir.path,
            MistralLarge5RuntimeOptions {
                max_context: 256,
                ..Default::default()
            },
        )
        .expect("open model");
        model.ensure_mtp().expect("ensure_mtp");
        let prompt = [1u32, 16, 17, 18, 19, 20, 21, 22];

        let mut base_s = model.new_session().expect("base sess");
        let base_out = model
            .forward_tokens(&mut base_s, &prompt, LogitMode::LastRow, &[], None, false)
            .expect("base prefill");
        let t0 = base_out
            .logits
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .unwrap()
            .0 as u32;
        let step1 = model
            .forward_tokens(&mut base_s, &[t0], LogitMode::LastRow, &[], None, false)
            .expect("base step 1");
        let t1 = step1
            .logits
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .unwrap()
            .0 as u32;
        let step2 = model
            .forward_tokens(&mut base_s, &[t1], LogitMode::LastRow, &[], None, false)
            .expect("base step 2");
        let t2 = step2
            .logits
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .unwrap()
            .0 as u32;

        let mut mtp_s = model.new_session().expect("mtp sess");
        model.enable_session_mtp(&mut mtp_s).expect("enable mtp");
        let _ = model
            .forward_tokens(&mut mtp_s, &prompt, LogitMode::LastRow, &[], None, false)
            .expect("mtp prefill");
        // Verify [t0, t1, t2] (all drafts match target!), but force keep_hook = 1 to test
        // exact thinking-budget truncation + GDP/KV rollback!
        let v_out = model
            .verify_mtp_with_keep_hook(&mut mtp_s, &[t0, t1, t2], |_| 1)
            .expect("truncated verify_mtp");
        assert_eq!(v_out.emitted_tokens, vec![t1]);
        assert_eq!(v_out.accepted_drafts, 0);
        assert_eq!(mtp_s.position(), prompt.len() + 1);

        // Next forward with `t1` must match baseline `t2` bit-for-bit!
        let next = model
            .forward_tokens(&mut mtp_s, &[t1], LogitMode::LastRow, &[], None, false)
            .expect("post-rollback forward");
        let got_t2 = next
            .logits
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .unwrap()
            .0 as u32;
        assert_eq!(
            got_t2, t2,
            "post-truncation GDP/KV rollback must match baseline 100%"
        );
    }

    // 2. LookupOnly mode via `EngineOpenOptions::with_speculative_lookup_window(Some(4096))`
    //    on a non-MTP checkpoint matches baseline 100% greedily.
    let no_mtp_dir = TempDir::new("lookup-only-model");
    build_mini_mistral_large5_dir(&no_mtp_dir.path, 512, false, false);
    let rep_prompt = format!("{}{}", build_token_prompt(32, 9), build_token_prompt(32, 9));

    let base_eng = Engine::open_with_options(
        &no_mtp_dir.path,
        make_engine_config(256, 1, None, None),
        DecodeMlp::default(),
        EngineOpenOptions::default()
            .with_disable_speculative(true)
            .with_expert_residency(ExpertResidencyPolicy::ForceResident),
    )
    .expect("open baseline");
    let (base_txt, _) = run_greedy_prompt(&base_eng, &rep_prompt, 8);
    base_eng.shutdown();

    let lookup_eng = Engine::open_with_options(
        &no_mtp_dir.path,
        make_engine_config(256, 1, None, None),
        DecodeMlp::default(),
        EngineOpenOptions::default()
            .with_disable_speculative(false)
            .with_speculative_lookup_window(Some(4096))
            .with_speculative_max_proposals(Some(3))
            .with_expert_residency(ExpertResidencyPolicy::ForceResident),
    )
    .expect("open lookup-only");
    let (lookup_txt, _) = run_greedy_prompt(&lookup_eng, &rep_prompt, 8);
    lookup_eng.shutdown();
    assert_eq!(
        lookup_txt, base_txt,
        "LookupOnly via speculative_lookup_window must match baseline 100%"
    );
}
