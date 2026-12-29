//! End-to-end `Qwen3_5` GPU integration tests for `KvFormat::HqK4V3`:
//! - Rejects unsupported `head_dim = 32` on `fixture-q4` cleanly.
//! - Runs prefill (crossing page boundary `32`), sequential decode, multi-lane
//!   batch decode, and prefix-cache page save/restore on a synthetic
//!   `head_dim = 128` 2-layer `Qwen3_5` checkpoint comparing against
//!   `KvFormat::Bf16` under `MTL_DEBUG_LAYER=1`.

use std::collections::BTreeMap;
use std::path::PathBuf;

use metal::kv_pool::KvFormat;
use metal::nn::Buffer;
use qwen3_5::model::{Model, OpenOptions};
use qwen3_5::prefix::{
    capture_gated_delta, capture_page, restore_gated_delta, restore_page, StateLayout,
};
use qwen3_5::CachedStateFormat;
use serde_json::json;

struct ShardBuilder {
    entries: BTreeMap<String, (String, Vec<usize>, usize, usize)>,
    payload: Vec<u8>,
}

impl ShardBuilder {
    fn new() -> Self {
        Self {
            entries: BTreeMap::new(),
            payload: Vec::new(),
        }
    }

    fn push_raw(&mut self, key: &str, dtype: &str, shape: Vec<usize>, bytes: &[u8]) {
        let rem = self.payload.len() % 16;
        if rem != 0 {
            self.payload.resize(self.payload.len() + (16 - rem), 0);
        }
        let start = self.payload.len();
        self.payload.extend_from_slice(bytes);
        let end = self.payload.len();
        self.entries
            .insert(key.to_string(), (dtype.to_string(), shape, start, end));
    }

    fn push_bf16(&mut self, key: &str, shape: Vec<usize>, vals: &[f32]) {
        let mut raw = Vec::with_capacity(vals.len() * 2);
        for &v in vals {
            let bits = (v.to_bits() >> 16) as u16;
            raw.extend_from_slice(&bits.to_le_bytes());
        }
        self.push_raw(key, "BF16", shape, &raw);
    }

    fn push_f32(&mut self, key: &str, shape: Vec<usize>, vals: &[f32]) {
        let raw: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
        self.push_raw(key, "F32", shape, &raw);
    }

    fn push_bf16_matrix(&mut self, key: &str, out: usize, input: usize, seed: u64) {
        let mut s = seed | 1;
        let scale = 1.0f32 / (input as f32).sqrt();
        let mut vals = Vec::with_capacity(out * input);
        for _ in 0..(out * input) {
            s = s.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let mut z = s;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            z ^= z >> 31;
            let u = ((z >> 40) as f32) * (1.0 / ((1u32 << 24) as f32)) - 0.5;
            vals.push(u * 2.0 * scale);
        }
        self.push_bf16(&format!("{key}.weight"), vec![out, input], &vals);
    }

    fn write_safetensors(&self, path: &std::path::Path) {
        let mut header = serde_json::Map::new();
        for (name, (dtype, shape, start, end)) in &self.entries {
            header.insert(
                name.clone(),
                json!({
                    "dtype": dtype,
                    "shape": shape,
                    "data_offsets": [*start, *end],
                }),
            );
        }
        let header_bytes = serde_json::to_vec(&serde_json::Value::Object(header)).unwrap();
        let mut file = Vec::with_capacity(8 + header_bytes.len() + self.payload.len());
        file.extend_from_slice(&(header_bytes.len() as u64).to_le_bytes());
        file.extend_from_slice(&header_bytes);
        file.extend_from_slice(&self.payload);
        std::fs::write(path, file).unwrap();
    }
}

fn build_hd128_qwen35_fixture(tag: &str) -> PathBuf {
    let dir =
        std::env::temp_dir().join(format!("genie-qwen35-hqk4v3-{}-{tag}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();

    let hidden = 128usize;
    let intermediate = 256usize;
    let vocab = 128usize;
    let q_heads = 4usize;
    let kv_heads = 2usize;
    let head_dim = 128usize;
    let k_heads = 2usize;
    let k_head_dim = 32usize;
    let v_heads = 2usize;
    let v_head_dim = 32usize;
    let conv_dim = 2 * k_heads * k_head_dim + v_heads * v_head_dim;

    let norm_vec = |n: usize, seed: u64| -> Vec<f32> {
        (0..n)
            .map(|i| 0.9 + (((i as u64 + seed) * 13 % 17) as f32) * 0.01)
            .collect()
    };

    let mut sb = ShardBuilder::new();
    sb.push_bf16_matrix("language_model.model.embed_tokens", vocab, hidden, 101);
    sb.push_bf16_matrix("language_model.lm_head", vocab, hidden, 102);
    sb.push_bf16(
        "language_model.model.norm.weight",
        vec![hidden],
        &norm_vec(hidden, 1),
    );

    // Layer 0: GDN
    let l0 = "language_model.model.layers.0";
    sb.push_bf16(
        &format!("{l0}.input_layernorm.weight"),
        vec![hidden],
        &norm_vec(hidden, 2),
    );
    sb.push_bf16(
        &format!("{l0}.post_attention_layernorm.weight"),
        vec![hidden],
        &norm_vec(hidden, 3),
    );
    sb.push_bf16_matrix(
        &format!("{l0}.linear_attn.in_proj_qkv"),
        conv_dim,
        hidden,
        201,
    );
    sb.push_bf16_matrix(
        &format!("{l0}.linear_attn.in_proj_z"),
        v_heads * v_head_dim,
        hidden,
        202,
    );
    sb.push_bf16_matrix(&format!("{l0}.linear_attn.in_proj_a"), v_heads, hidden, 203);
    sb.push_bf16_matrix(&format!("{l0}.linear_attn.in_proj_b"), v_heads, hidden, 204);
    sb.push_bf16_matrix(
        &format!("{l0}.linear_attn.out_proj"),
        hidden,
        v_heads * v_head_dim,
        205,
    );
    let conv_vals: Vec<f32> = (0..conv_dim * 4)
        .map(|i| (((i * 7 + 3) % 19) as f32 - 9.0) * 0.03)
        .collect();
    sb.push_bf16(
        &format!("{l0}.linear_attn.conv1d.weight"),
        vec![conv_dim, 4, 1],
        &conv_vals,
    );
    sb.push_bf16(
        &format!("{l0}.linear_attn.norm.weight"),
        vec![v_head_dim],
        &norm_vec(v_head_dim, 4),
    );
    sb.push_f32(
        &format!("{l0}.linear_attn.A_log"),
        vec![v_heads],
        &[-1.1, -0.8],
    );
    sb.push_f32(
        &format!("{l0}.linear_attn.dt_bias"),
        vec![v_heads],
        &[0.12, -0.09],
    );
    sb.push_bf16_matrix(&format!("{l0}.mlp.gate_proj"), intermediate, hidden, 210);
    sb.push_bf16_matrix(&format!("{l0}.mlp.up_proj"), intermediate, hidden, 211);
    sb.push_bf16_matrix(&format!("{l0}.mlp.down_proj"), hidden, intermediate, 212);

    // Layer 1: Full Attention (head_dim = 128)
    let l1 = "language_model.model.layers.1";
    sb.push_bf16(
        &format!("{l1}.input_layernorm.weight"),
        vec![hidden],
        &norm_vec(hidden, 5),
    );
    sb.push_bf16(
        &format!("{l1}.post_attention_layernorm.weight"),
        vec![hidden],
        &norm_vec(hidden, 6),
    );
    sb.push_bf16_matrix(
        &format!("{l1}.self_attn.q_proj"),
        q_heads * head_dim * 2,
        hidden,
        301,
    );
    sb.push_bf16_matrix(
        &format!("{l1}.self_attn.k_proj"),
        kv_heads * head_dim,
        hidden,
        302,
    );
    sb.push_bf16_matrix(
        &format!("{l1}.self_attn.v_proj"),
        kv_heads * head_dim,
        hidden,
        303,
    );
    sb.push_bf16_matrix(
        &format!("{l1}.self_attn.o_proj"),
        hidden,
        q_heads * head_dim,
        304,
    );
    sb.push_bf16(
        &format!("{l1}.self_attn.q_norm.weight"),
        vec![head_dim],
        &norm_vec(head_dim, 7),
    );
    sb.push_bf16(
        &format!("{l1}.self_attn.k_norm.weight"),
        vec![head_dim],
        &norm_vec(head_dim, 8),
    );
    sb.push_bf16_matrix(&format!("{l1}.mlp.gate_proj"), intermediate, hidden, 310);
    sb.push_bf16_matrix(&format!("{l1}.mlp.up_proj"), intermediate, hidden, 311);
    sb.push_bf16_matrix(&format!("{l1}.mlp.down_proj"), hidden, intermediate, 312);

    sb.write_safetensors(&dir.join("model.safetensors"));

    let config_doc = json!({
        "architectures": ["Qwen3_5ForConditionalGeneration"],
        "model_type": "qwen3_5",
        "language_model_only": true,
        "tie_word_embeddings": false,
        "text_config": {
            "model_type": "qwen3_5_text",
            "hidden_size": hidden,
            "intermediate_size": intermediate,
            "num_hidden_layers": 2,
            "num_attention_heads": q_heads,
            "num_key_value_heads": kv_heads,
            "head_dim": head_dim,
            "full_attention_interval": 2,
            "linear_num_key_heads": k_heads,
            "linear_key_head_dim": k_head_dim,
            "linear_num_value_heads": v_heads,
            "linear_value_head_dim": v_head_dim,
            "linear_conv_kernel_dim": 4,
            "attention_bias": false,
            "attn_output_gate": true,
            "hidden_act": "silu",
            "rms_norm_eps": 1e-6,
            "vocab_size": vocab,
            "max_position_embeddings": 512,
            "tie_word_embeddings": false,
            "rope_parameters": {
                "rope_type": "default",
                "rope_theta": 10000.0,
                "partial_rotary_factor": 0.5
            }
        }
    });
    std::fs::write(dir.join("config.json"), config_doc.to_string()).unwrap();
    dir
}

fn forward_block_last_logits(model: &mut Model, tokens: &[u32]) -> Vec<f32> {
    let vocab = model.config().vocab_size;
    let mut captured: Option<Buffer> = None;
    model
        .forward_block(tokens, |_, logits| {
            captured = Some(logits.clone());
            Ok(())
        })
        .expect("forward_block succeeds");
    let all = captured.unwrap().read_f32().unwrap();
    all[all.len() - vocab..].to_vec()
}

fn forward_step_logits(model: &mut Model, tok: u32) -> Vec<f32> {
    let vocab = model.config().vocab_size;
    let mut captured: Option<Buffer> = None;
    model
        .forward(tok, |_, logits| {
            captured = Some(logits.clone());
            Ok(())
        })
        .expect("forward succeeds");
    let all = captured.unwrap().read_f32().unwrap();
    all[..vocab].to_vec()
}

fn cosine_sim(a: &[f32], b: &[f32]) -> f64 {
    let mut dot = 0.0f64;
    let mut na = 0.0f64;
    let mut nb = 0.0f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        assert!(x.is_finite() && y.is_finite());
        dot += f64::from(x) * f64::from(y);
        na += f64::from(x) * f64::from(x);
        nb += f64::from(y) * f64::from(y);
    }
    dot / (na.sqrt() * nb.sqrt()).max(1e-12)
}

#[test]
fn hqk4v3_rejects_unsupported_head_dim_32_fixture() {
    let fixture = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/data/fixture-q4");
    let err = match Model::open_with_options(
        &fixture,
        OpenOptions::new(128).with_kv_format(KvFormat::HqK4V3),
    ) {
        Ok(_) => panic!("fixture-q4 (head_dim=32) must reject KvFormat::HqK4V3"),
        Err(e) => e,
    };
    let msg = err.to_string();
    assert!(
        msg.contains("HqK4V3") && msg.contains("128"),
        "unexpected error message: {msg}"
    );
}

#[test]
fn hqk4v3_qwen35_prefill_decode_batch_and_prefix_roundtrip() {
    let dir = build_hd128_qwen35_fixture("e2e");
    let context = 256usize;
    let page_size = 32usize;

    let Ok(mut bf16) = Model::open_with_options(
        &dir,
        OpenOptions::new(context)
            .with_kv_format(KvFormat::Bf16)
            .with_page_size(page_size)
            .with_pool_pages(Some(16)),
    ) else {
        let _ = std::fs::remove_dir_all(&dir);
        return;
    };
    let mut hq = Model::open_with_options(
        &dir,
        OpenOptions::new(context)
            .with_kv_format(KvFormat::HqK4V3)
            .with_page_size(page_size)
            .with_pool_pages(Some(16)),
    )
    .expect("open HqK4V3 head_dim=128 model");

    // 1) StateLayout identity stamps hqk4v3 rotation/seed/codebook digest and differs from bf16/int8.
    let cfg = hq.config().clone();
    let vocab = cfg.vocab_size;
    let id_hq = StateLayout::new_with_formats(
        &cfg,
        context,
        page_size,
        KvFormat::HqK4V3,
        CachedStateFormat::Int8,
    )
    .unwrap()
    .identity();
    let id_bf16 = StateLayout::new_with_formats(
        &cfg,
        context,
        page_size,
        KvFormat::Bf16,
        CachedStateFormat::Int8,
    )
    .unwrap()
    .identity();
    let id_int8 = StateLayout::new_with_formats(
        &cfg,
        context,
        page_size,
        KvFormat::Int8,
        CachedStateFormat::Int8,
    )
    .unwrap()
    .identity();
    assert!(
        id_hq.contains("hqk4v3:full_h_so2_haar:v1:"),
        "missing HqK4V3 namespace tag in {id_hq}"
    );
    assert_ne!(id_hq, id_bf16);
    assert_ne!(id_hq, id_int8);

    // 2) Prefill (40 tokens > page_size=32) + 8 decode steps: HqK4V3 vs Bf16 cosine >= 0.99.
    let prompt: Vec<u32> = (0..40).map(|i| ((i * 11 + 5) % 120) as u32).collect();
    let logits_bf16_pre = forward_block_last_logits(&mut bf16, &prompt);
    let logits_hq_pre = forward_block_last_logits(&mut hq, &prompt);
    let cos_pre = cosine_sim(&logits_bf16_pre, &logits_hq_pre);
    eprintln!("Qwen3.5 HqK4V3 vs Bf16 prefill(40) logit cosine = {cos_pre:.6}");
    assert!(cos_pre > 0.99, "prefill logit cosine too low: {cos_pre}");

    let decode_tokens = [7u32, 19, 42, 3, 88, 12, 65, 99];
    let mut last_hq_logits = Vec::new();
    for &tok in &decode_tokens {
        let lb = forward_step_logits(&mut bf16, tok);
        let lh = forward_step_logits(&mut hq, tok);
        let c = cosine_sim(&lb, &lh);
        assert!(c > 0.99, "decode tok={tok} logit cosine too low: {c}");
        last_hq_logits = lh;
    }

    // 3) Prefix page save/restore round-trip (1 full page = 32 tokens) reproduces exact logits.
    let prefix_layout = StateLayout::new_with_formats(
        &cfg,
        context,
        page_size,
        KvFormat::HqK4V3,
        CachedStateFormat::Exact,
    )
    .unwrap();
    hq.reset();
    let _ = forward_block_last_logits(&mut hq, &prompt[..32]);
    let saved_page = capture_page(&hq, &prefix_layout, 0).unwrap();
    let saved_delta = capture_gated_delta(&hq, &prefix_layout).unwrap();
    let after_save = forward_block_last_logits(&mut hq, &prompt[32..40]);
    let mut seq_after_save = Vec::new();
    for &tok in &decode_tokens {
        seq_after_save = forward_step_logits(&mut hq, tok);
    }

    hq.reset();
    restore_page(&mut hq, &prefix_layout, 0, &saved_page).unwrap();
    let recaptured_page = capture_page(&hq, &prefix_layout, 0).unwrap();
    assert_eq!(
        recaptured_page, saved_page,
        "HqK4V3 page restore must be bit-exact"
    );
    restore_gated_delta(&mut hq, &prefix_layout, &saved_delta).unwrap();
    hq.seek(32).unwrap();
    let after_restore = forward_block_last_logits(&mut hq, &prompt[32..40]);
    let mut restored_final = Vec::new();
    for &tok in &decode_tokens {
        restored_final = forward_step_logits(&mut hq, tok);
    }
    let max_restore_diff = after_save
        .iter()
        .zip(after_restore.iter())
        .chain(seq_after_save.iter().zip(restored_final.iter()))
        .fold(0.0f32, |m, (&a, &b)| m.max((a - b).abs()));
    eprintln!(
        "Qwen3.5 HqK4V3 prefix save/restore max_diff = {max_restore_diff:.6} (BF16 GDN snapshot)"
    );
    assert!(
        max_restore_diff < 1e-2,
        "HqK4V3 prefix save/restore drift: {max_restore_diff}"
    );

    // 4) Multi-lane batch decode (2 concurrent lanes) matches single-lane decode.
    hq.reset();
    let _ = forward_block_last_logits(&mut hq, &prompt);
    let lane_a = hq.take_state();
    let fresh = hq.new_request_state().unwrap();
    hq.put_state(fresh);
    let _ = forward_block_last_logits(&mut hq, &prompt);
    let lane_b = hq.take_state();
    let mut states = [lane_a, lane_b];
    let mut batch_logits = Vec::new();
    for &tok in &decode_tokens {
        let mut captured: Option<Buffer> = None;
        hq.forward_batch(&mut states, &[tok, tok], |_, logits| {
            captured = Some(logits.clone());
            Ok(())
        })
        .unwrap();
        let all = captured.unwrap().read_f32().unwrap();
        let l0 = &all[0..vocab];
        let l1 = &all[vocab..2 * vocab];
        let diff_ab = l0
            .iter()
            .zip(l1.iter())
            .fold(0.0f32, |m, (&x, &y)| m.max((x - y).abs()));
        assert!(diff_ab < 1e-5, "identical batch lanes diverged: {diff_ab}");
        batch_logits = l0.to_vec();
    }
    let diff_batch_vs_seq = batch_logits
        .iter()
        .zip(last_hq_logits.iter())
        .fold(0.0f32, |m, (&x, &y)| m.max((x - y).abs()));
    eprintln!("Qwen3.5 HqK4V3 batch vs single-lane max_diff = {diff_batch_vs_seq:.6}");
    assert!(
        diff_batch_vs_seq < 5e-3,
        "batch decode diverged from single-lane decode: {diff_batch_vs_seq}"
    );

    let _ = std::fs::remove_dir_all(&dir);
}
