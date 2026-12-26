//! Cold Tier SSD integration tests for `Hy4-flash` (`Hy4PrefixCache`) on Metal.
//!
//! Verifies end-to-end through [`engine::Engine`]:
//! 1. Hot cache LRU eviction spills `Hy4Checkpoint` (MLA SWA ring + DSA KV/IVG/pooled
//!    IndexPool + 3D MRoPE + Engram token history) to `cold_dir`, restoring on the
//!    first subsequent request with exact greedy token parity.
//! 2. Corrupted cold payload records (CRC32C mismatch or truncated `.pay`) fail
//!    open cleanly as a cache miss without panicking or corrupting generation.
//! 3. Clean process restart recovery (`Engine::shutdown` + drop + reopen pointing
//!    at the same `cold_dir`) restores persisted `Hy4Checkpoint`s across restarts.
//! 4. Cold-off (`cold_dir: None`, `--no-prefix-cache-cold`) creates zero disk
//!    directories, and `EngineOpenOptions::cold_dir_optional` falls back to
//!    hot-only on unavailable default directories while failing fast on explicit ones.

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use engine::{
    DecodeMlp, Engine, EngineConfig, EngineOpenOptions, ExpertResidencyPolicy, FinishReason,
    GenerationRequest, KvFormat, Outcome, PrefixCacheConfig, SamplingOverrides, StreamEvent,
};
use hy4_flash::{
    Hy4FlashModel, Hy4LogitMode, Hy4OpenOptions, TOK_HY_END, TOK_HY_MIDDLE, TOK_HY_PAD,
    TOK_HY_START, TOK_REASONING_MODE, TOK_THINK_BEGIN, TOK_THINK_END,
};
use serde_json::json;

struct TempDir {
    path: PathBuf,
}

impl TempDir {
    fn new(tag: &str) -> Self {
        static COUNTER: AtomicU64 = AtomicU64::new(0);
        let unique = COUNTER.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!(
            "genie-cold-tier-hy4-{tag}-{}-{unique}",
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

fn splitmix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

fn rand_f32_vec(seed: u64, len: usize, scale: f32) -> Vec<f32> {
    let mut st = seed;
    (0..len)
        .map(|_| {
            let u = ((splitmix64(&mut st) >> 40) as f32) / ((1u32 << 24) as f32);
            (u * 2.0 - 1.0) * scale
        })
        .collect()
}

fn f32_to_bf16_rne(val: f32) -> u16 {
    let bits = val.to_bits();
    if (bits & 0x7f80_0000) == 0x7f80_0000 && (bits & 0x007f_ffff) != 0 {
        return ((bits >> 16) as u16) | 0x0040;
    }
    let lsb = (bits >> 16) & 1;
    let rounding_bias = 0x0000_7fff + lsb;
    (bits.wrapping_add(rounding_bias) >> 16) as u16
}

fn bf16_round(val: f32) -> f32 {
    f32::from_bits(u32::from(f32_to_bf16_rne(val)) << 16)
}

fn f32_to_bf16_bytes(vals: &[f32]) -> Vec<u8> {
    vals.iter()
        .flat_map(|&v| f32_to_bf16_rne(v).to_le_bytes())
        .collect()
}

fn f32_slice_to_bytes(vals: &[f32]) -> Vec<u8> {
    vals.iter().flat_map(|&v| v.to_le_bytes()).collect()
}

fn pack_q4g64(vals: &[f32], rows: usize, cols: usize) -> (Vec<u8>, Vec<u8>, Vec<u8>) {
    assert_eq!(vals.len(), rows * cols);
    assert_eq!(cols % 64, 0);
    let groups = cols / 64;
    let mut packed = Vec::with_capacity(rows * groups * 32);
    let mut scales = Vec::with_capacity(rows * groups * 2);
    let mut biases = Vec::with_capacity(rows * groups * 2);

    for r in 0..rows {
        for g in 0..groups {
            let base = r * cols + g * 64;
            let slice = &vals[base..base + 64];
            let min_v = slice.iter().copied().fold(f32::INFINITY, f32::min);
            let max_v = slice.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let s = bf16_round(((max_v - min_v) / 15.0).max(1e-5));
            let b = bf16_round(min_v);
            scales.extend_from_slice(&f32_to_bf16_rne(s).to_le_bytes());
            biases.extend_from_slice(&f32_to_bf16_rne(b).to_le_bytes());

            let mut q = [0u8; 64];
            for i in 0..64 {
                q[i] = ((slice[i] - b) / s).round().clamp(0.0, 15.0) as u8;
            }
            for w in 0..8 {
                let mut word = 0u32;
                for nib in 0..8 {
                    word |= u32::from(q[w * 8 + nib]) << (nib * 4);
                }
                packed.extend_from_slice(&word.to_le_bytes());
            }
        }
    }
    (packed, scales, biases)
}

struct SafetensorsBuilder {
    entries: BTreeMap<String, (String, Vec<usize>, Vec<u8>)>,
}

impl SafetensorsBuilder {
    fn new() -> Self {
        Self {
            entries: BTreeMap::new(),
        }
    }

    fn add(&mut self, name: &str, dtype: &str, shape: &[usize], bytes: Vec<u8>) {
        self.entries
            .insert(name.to_string(), (dtype.to_string(), shape.to_vec(), bytes));
    }

    fn add_f32(&mut self, name: &str, shape: &[usize], vals: &[f32]) {
        self.add(name, "F32", shape, f32_slice_to_bytes(vals));
    }

    fn add_bf16(&mut self, name: &str, shape: &[usize], vals: &[f32]) {
        let rounded: Vec<f32> = vals.iter().copied().map(bf16_round).collect();
        self.add(name, "BF16", shape, f32_to_bf16_bytes(&rounded));
    }

    fn add_q4_2d(&mut self, base: &str, rows: usize, cols: usize, vals: &[f32]) {
        let (p, s, b) = pack_q4g64(vals, rows, cols);
        let groups = cols / 64;
        self.add(&format!("{base}.weight"), "U32", &[rows, cols / 8], p);
        self.add(&format!("{base}.scales"), "BF16", &[rows, groups], s);
        self.add(&format!("{base}.biases"), "BF16", &[rows, groups], b);
    }

    fn add_q4_3d(&mut self, base: &str, d0: usize, rows: usize, cols: usize, vals: &[f32]) {
        let (p, s, b) = pack_q4g64(vals, d0 * rows, cols);
        let groups = cols / 64;
        self.add(&format!("{base}.weight"), "U32", &[d0, rows, cols / 8], p);
        self.add(&format!("{base}.scales"), "BF16", &[d0, rows, groups], s);
        self.add(&format!("{base}.biases"), "BF16", &[d0, rows, groups], b);
    }

    fn write(&self, path: &Path) {
        let mut header = serde_json::Map::new();
        let mut cursor = 0usize;
        for (k, (dtype, shape, bytes)) in &self.entries {
            let start = cursor;
            cursor += bytes.len();
            header.insert(
                k.clone(),
                json!({
                    "dtype": dtype,
                    "shape": shape,
                    "data_offsets": [start, cursor],
                }),
            );
        }
        let mut hdr_bytes = serde_json::to_vec(&serde_json::Value::Object(header)).unwrap();
        while !hdr_bytes.len().is_multiple_of(16) {
            hdr_bytes.push(b' ');
        }
        let mut out = Vec::with_capacity(8 + hdr_bytes.len() + cursor);
        out.extend_from_slice(&(hdr_bytes.len() as u64).to_le_bytes());
        out.extend_from_slice(&hdr_bytes);
        for (_, _, bytes) in self.entries.values() {
            out.extend_from_slice(bytes);
        }
        fs::write(path, out).expect("write safetensors");
    }
}

/// Build a complete 3-layer `hy_v4_flash` checkpoint (`DSA + Engram + SWA + LatentMoE`)
/// with `max_position_embeddings = 4096` and a 64-piece `tokenizer.json`.
fn build_hy4_mini_model_dir(dir: &Path) {
    fs::create_dir_all(dir.join("engrams")).expect("create engrams dir");

    let cfg_str = r#"{
        "architectures": ["HYV4FlashForCausalLM"],
        "model_type": "hy_v4_flash",
        "tie_word_embeddings": false,
        "eos_token_id": [1],
        "quantization": {
            "bits": 4,
            "group_size": 64,
            "mode": "affine",
            "mlp.gate": false
        },
        "text_config": {
            "model_type": "hy_v4_flash",
            "vocab_size": 64,
            "hidden_size": 64,
            "intermediate_size": 128,
            "moe_intermediate_size": 64,
            "routed_expert_hidden_size": 64,
            "num_hidden_layers": 3,
            "num_attention_heads": 2,
            "num_key_value_heads": 1,
            "swa_num_attention_heads": 4,
            "head_dim": 64,
            "qk_nope_head_dim": 64,
            "qk_rope_head_dim": 64,
            "qk_head_dim": 128,
            "v_head_dim": 64,
            "q_lora_rank": 64,
            "kv_lora_rank": 64,
            "sliding_window": 8,
            "max_position_embeddings": 4096,
            "rms_norm_eps": 1e-5,
            "swa_pattern": [0, 0, 1],
            "layer_types": ["deepseek_sparse_attention", "deepseek_sparse_attention", "sliding_attention"],
            "mlp_layer_types": ["dense", "sparse", "sparse"],
            "rope_parameters": {
                "deepseek_sparse_attention": {
                    "rope_theta": 1000000.0,
                    "rope_type": "default",
                    "mrope_interleaved": true,
                    "mrope_section": [12, 10, 10]
                },
                "sliding_attention": {
                    "rope_theta": 10000.0,
                    "rope_type": "default",
                    "mrope_interleaved": true,
                    "mrope_section": [12, 10, 10]
                }
            },
            "use_mla": true,
            "use_dsa": true,
            "gated_mla": true,
            "learnable_sink": true,
            "sandwich_norm": true,
            "use_compressed_indexer": true,
            "compressed_indexer_num_attention_heads": 4,
            "compressed_indexer_head_dim": 128,
            "compressed_indexer_compress_ratio": 4,
            "compressed_indexer_candidate_topk": 16,
            "index_topk": 16,
            "enable_ihc": true,
            "hc_mult": 4,
            "hc_eps": 1e-6,
            "hc_magnitude": 2.0,
            "engram_layer_ids": [2],
            "engram_max_ngram_size": 3,
            "engram_n_embed_per_ngram": 64,
            "engram_n_head_per_ngram": 4,
            "engram_pad_id": 2,
            "engram_seed": 7,
            "engram_layer_head_vocab_sizes": {
                "2": [[17, 19, 23, 29], [31, 37, 41, 43]]
            },
            "engram_storage": {
                "manifest": "engram-store.json",
                "cache_rows": 64
            },
            "n_routed_experts": 16,
            "num_experts_per_tok": 4,
            "n_shared_experts": 1,
            "swiglu_limit": 10.0,
            "routed_scaling_factor": 3.998,
            "norm_topk_prob": true,
            "moe_router_use_sigmoid": true,
            "moe_router_enable_expert_bias": true
        }
    }"#;
    fs::write(dir.join("config.json"), cfg_str).expect("write config.json");

    // Tokenizer covering all 64 token IDs with deterministic 1-token `<tK>` pieces (`3..57`).
    let mut added_tokens = Vec::new();
    let mut vocab = serde_json::Map::new();
    for id in 0..57u32 {
        let piece = format!("<t{id}>");
        vocab.insert(piece.clone(), json!(id));
        added_tokens.push(json!({
            "id": id,
            "content": piece,
            "normalized": false,
            "special": id < 3,
        }));
    }
    let specials = [
        (57u32, TOK_HY_START),
        (58u32, TOK_HY_MIDDLE),
        (59u32, TOK_HY_END),
        (60u32, TOK_HY_PAD),
        (61u32, TOK_THINK_BEGIN),
        (62u32, TOK_THINK_END),
        (63u32, TOK_REASONING_MODE),
    ];
    for (id, tok_str) in specials {
        vocab.insert(tok_str.to_string(), json!(id));
        added_tokens.push(json!({
            "id": id,
            "content": tok_str,
            "normalized": false,
            "special": true,
        }));
    }
    let tokenizer_doc = json!({
        "added_tokens": added_tokens,
        "normalizer": {"type": "Sequence", "normalizers": []},
        "pre_tokenizer": {
            "type": "Sequence",
            "pretokenizers": [
                {"type": "Split", "pattern": {"Regex": " ?[\\p{L}]+|\\s+"}, "behavior": "Isolated"},
                {"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": true, "use_regex": false}
            ]
        },
        "model": {
            "type": "BPE",
            "vocab": vocab,
            "merges": []
        }
    });
    fs::write(dir.join("tokenizer.json"), tokenizer_doc.to_string()).expect("write tokenizer.json");

    // Engram binary table + manifest.
    let total_eng_rows = 17 + 19 + 23 + 29 + 31 + 37 + 41 + 43;
    let raw_eng = rand_f32_vec(0xE001, total_eng_rows * 16, 0.8);
    fs::write(dir.join("engrams/eng_l1.bin"), f32_to_bf16_bytes(&raw_eng))
        .expect("write engram bin");
    fs::write(
        dir.join("engram-store.json"),
        json!({
            "version": 1,
            "source_root": "engrams",
            "cache_rows": 64,
            "tables": [{
                "layer": 1,
                "dim": 16,
                "weight": {
                    "file": "eng_l1.bin",
                    "offset": 0,
                    "dtype": "BF16",
                    "shape": [total_eng_rows, 16]
                }
            }]
        })
        .to_string(),
    )
    .expect("write engram-store.json");

    let mut sw = SafetensorsBuilder::new();
    sw.add_q4_2d(
        "language_model.model.embed_tokens",
        64,
        64,
        &rand_f32_vec(10, 64 * 64, 0.5),
    );
    sw.add_bf16(
        "language_model.model.norm.weight",
        &[64],
        &rand_f32_vec(11, 64, 0.3)
            .into_iter()
            .map(|v| 1.0 + v)
            .collect::<Vec<_>>(),
    );
    sw.add_q4_2d(
        "language_model.lm_head",
        64,
        64,
        &rand_f32_vec(12, 64 * 64, 0.4),
    );
    sw.add_f32(
        "language_model.model.hc_head.hc_head_base",
        &[4],
        &rand_f32_vec(13, 4, 0.2),
    );
    sw.add_f32(
        "language_model.model.hc_head.hc_head_fn",
        &[4, 256],
        &rand_f32_vec(14, 4 * 256, 0.15),
    );
    sw.add_f32("language_model.model.hc_head.hc_head_scale", &[1], &[0.75]);

    let lookup_i32: Vec<i32> = (0..57).map(|i| i % 30).collect();
    sw.add(
        "language_model.model.engram_lookup_table",
        "I32",
        &[57],
        lookup_i32.iter().flat_map(|v| v.to_le_bytes()).collect(),
    );

    let ep = "language_model.model.layers.1.engram_layer";
    for s in 0..4u64 {
        sw.add_q4_2d(
            &format!("{ep}.key_projs.{s}"),
            64,
            128,
            &rand_f32_vec(100 + s, 64 * 128, 0.3),
        );
        sw.add_bf16(
            &format!("{ep}.key_projs.{s}.bias"),
            &[64],
            &rand_f32_vec(110 + s, 64, 0.1),
        );
        sw.add_bf16(
            &format!("{ep}.norm_key.{s}.weight"),
            &[64],
            &rand_f32_vec(120 + s, 64, 0.2)
                .into_iter()
                .map(|v| 1.0 + v)
                .collect::<Vec<_>>(),
        );
        sw.add_bf16(
            &format!("{ep}.norm_query.{s}.weight"),
            &[64],
            &rand_f32_vec(130 + s, 64, 0.2)
                .into_iter()
                .map(|v| 1.0 + v)
                .collect::<Vec<_>>(),
        );
        sw.add_bf16(
            &format!("{ep}.unified_per_hc_scales.{s}"),
            &[64],
            &rand_f32_vec(140 + s, 64, 0.15),
        );
    }
    sw.add_q4_2d(
        &format!("{ep}.value_proj"),
        64,
        128,
        &rand_f32_vec(150, 64 * 128, 0.3),
    );
    sw.add_bf16(
        &format!("{ep}.value_proj.bias"),
        &[64],
        &rand_f32_vec(151, 64, 0.1),
    );
    for head in 0..8u64 {
        sw.add_bf16(
            &format!("{ep}.lookup_per_head_norms.{head}.weight"),
            &[16],
            &rand_f32_vec(160 + head, 16, 0.2)
                .into_iter()
                .map(|v| 1.0 + v)
                .collect::<Vec<_>>(),
        );
    }
    sw.add_bf16(
        &format!("{ep}.unified_pre_gamma"),
        &[64],
        &rand_f32_vec(180, 64, 0.2)
            .into_iter()
            .map(|v| 0.5 + v)
            .collect::<Vec<_>>(),
    );

    for l in 0..3usize {
        let p = format!("language_model.model.layers.{l}");
        let seed_base = (l as u64 + 1) * 1000;
        sw.add_bf16(
            &format!("{p}.input_layernorm.weight"),
            &[64],
            &rand_f32_vec(seed_base + 1, 64, 0.2)
                .into_iter()
                .map(|v| 1.0 + v)
                .collect::<Vec<_>>(),
        );
        sw.add_bf16(
            &format!("{p}.post_attention_layernorm.weight"),
            &[64],
            &rand_f32_vec(seed_base + 2, 64, 0.2)
                .into_iter()
                .map(|v| 1.0 + v)
                .collect::<Vec<_>>(),
        );
        sw.add_f32(
            &format!("{p}.hc_attn_layer.hc_pre.hc_base"),
            &[8],
            &rand_f32_vec(seed_base + 3, 8, 0.2),
        );
        sw.add_f32(
            &format!("{p}.hc_attn_layer.hc_pre.hc_fn"),
            &[8, 256],
            &rand_f32_vec(seed_base + 4, 8 * 256, 0.1),
        );
        sw.add_f32(
            &format!("{p}.hc_attn_layer.hc_pre.hc_scale"),
            &[2],
            &[0.6, 0.4],
        );
        sw.add_f32(
            &format!("{p}.hc_mlp_layer.hc_pre.hc_base"),
            &[8],
            &rand_f32_vec(seed_base + 5, 8, 0.2),
        );
        sw.add_f32(
            &format!("{p}.hc_mlp_layer.hc_pre.hc_fn"),
            &[8, 256],
            &rand_f32_vec(seed_base + 6, 8 * 256, 0.1),
        );
        sw.add_f32(
            &format!("{p}.hc_mlp_layer.hc_pre.hc_scale"),
            &[2],
            &[0.5, 0.35],
        );

        let is_swa = l == 2;
        let nh = if is_swa { 4 } else { 2 };
        sw.add_q4_2d(
            &format!("{p}.self_attn.q_a_proj"),
            64,
            64,
            &rand_f32_vec(seed_base + 10, 64 * 64, 0.35),
        );
        sw.add_bf16(
            &format!("{p}.self_attn.q_a_layernorm.weight"),
            &[64],
            &rand_f32_vec(seed_base + 11, 64, 0.15)
                .into_iter()
                .map(|v| 1.0 + v)
                .collect::<Vec<_>>(),
        );
        sw.add_q4_2d(
            &format!("{p}.self_attn.q_b_proj"),
            nh * 128,
            64,
            &rand_f32_vec(seed_base + 12, nh * 128 * 64, 0.35),
        );
        sw.add_q4_2d(
            &format!("{p}.self_attn.kv_a_proj_with_mqa"),
            128,
            64,
            &rand_f32_vec(seed_base + 13, 128 * 64, 0.35),
        );
        sw.add_bf16(
            &format!("{p}.self_attn.kv_a_layernorm.weight"),
            &[64],
            &rand_f32_vec(seed_base + 14, 64, 0.15)
                .into_iter()
                .map(|v| 1.0 + v)
                .collect::<Vec<_>>(),
        );
        sw.add_q4_3d(
            &format!("{p}.self_attn.embed_q"),
            nh,
            64,
            64,
            &rand_f32_vec(seed_base + 15, nh * 64 * 64, 0.3),
        );
        sw.add_q4_3d(
            &format!("{p}.self_attn.unembed_out"),
            nh,
            64,
            64,
            &rand_f32_vec(seed_base + 16, nh * 64 * 64, 0.3),
        );
        sw.add_q4_2d(
            &format!("{p}.self_attn.linear_gate"),
            nh * 64,
            64,
            &rand_f32_vec(seed_base + 17, nh * 64 * 64, 0.3),
        );
        sw.add_q4_2d(
            &format!("{p}.self_attn.o_proj"),
            64,
            nh * 64,
            &rand_f32_vec(seed_base + 18, 64 * nh * 64, 0.3),
        );
        sw.add_bf16(
            &format!("{p}.self_attn.post_proj_norm.weight"),
            &[64],
            &rand_f32_vec(seed_base + 19, 64, 0.15)
                .into_iter()
                .map(|v| 1.0 + v)
                .collect::<Vec<_>>(),
        );
        sw.add_f32(
            &format!("{p}.self_attn.learnable_sink_param"),
            &[nh],
            &rand_f32_vec(seed_base + 20, nh, 0.5),
        );

        if !is_swa {
            let cp = format!("{p}.self_attn.compressed_indexer");
            sw.add_q4_2d(
                &format!("{cp}.query_projection"),
                4 * 128,
                64,
                &rand_f32_vec(seed_base + 30, 4 * 128 * 64, 0.3),
            );
            sw.add_bf16(
                &format!("{cp}.head_weight_projection.weight"),
                &[4, 64],
                &rand_f32_vec(seed_base + 31, 4 * 64, 0.3),
            );
            sw.add_q4_2d(
                &format!("{cp}.token_key_projection"),
                128,
                64,
                &rand_f32_vec(seed_base + 32, 128 * 64, 0.3),
            );
            sw.add_bf16(
                &format!("{cp}.token_key_norm.weight"),
                &[128],
                &rand_f32_vec(seed_base + 33, 128, 0.15)
                    .into_iter()
                    .map(|v| 1.0 + v)
                    .collect::<Vec<_>>(),
            );
            sw.add_q4_2d(
                &format!("{cp}.key_gate_projection"),
                128,
                128,
                &rand_f32_vec(seed_base + 34, 128 * 128, 0.3),
            );
            sw.add_q4_2d(
                &format!("{cp}.key_value_projection"),
                128,
                128,
                &rand_f32_vec(seed_base + 35, 128 * 128, 0.3),
            );
            sw.add_bf16(
                &format!("{cp}.key_norm.weight"),
                &[128],
                &rand_f32_vec(seed_base + 36, 128, 0.15)
                    .into_iter()
                    .map(|v| 1.0 + v)
                    .collect::<Vec<_>>(),
            );
            sw.add_f32(
                &format!("{cp}.intra_group_ape"),
                &[4, 128],
                &rand_f32_vec(seed_base + 37, 4 * 128, 0.2),
            );
        }

        if l == 0 {
            sw.add_q4_2d(
                &format!("{p}.mlp.gate_proj"),
                128,
                64,
                &rand_f32_vec(seed_base + 50, 128 * 64, 0.35),
            );
            sw.add_q4_2d(
                &format!("{p}.mlp.up_proj"),
                128,
                64,
                &rand_f32_vec(seed_base + 51, 128 * 64, 0.35),
            );
            sw.add_q4_2d(
                &format!("{p}.mlp.down_proj"),
                64,
                128,
                &rand_f32_vec(seed_base + 52, 64 * 128, 0.35),
            );
            sw.add_bf16(
                &format!("{p}.mlp.post_fc2_norm.weight"),
                &[64],
                &rand_f32_vec(seed_base + 53, 64, 0.15)
                    .into_iter()
                    .map(|v| 1.0 + v)
                    .collect::<Vec<_>>(),
            );
        } else {
            sw.add_bf16(
                &format!("{p}.mlp.gate.weight"),
                &[16, 64],
                &rand_f32_vec(seed_base + 60, 16 * 64, 0.9),
            );
            let router_b: Vec<f32> = (0..16)
                .map(|e| (((e * 7 + l * 5 + 3) % 16) as f32) * 0.05 - 0.375)
                .collect();
            sw.add_f32(
                &format!("{p}.mlp.gate.e_score_correction_bias"),
                &[16],
                &router_b,
            );
            sw.add_q4_2d(
                &format!("{p}.mlp.routed_expert_down_proj"),
                64,
                64,
                &rand_f32_vec(seed_base + 62, 64 * 64, 1.4),
            );
            sw.add_q4_2d(
                &format!("{p}.mlp.routed_expert_up_proj"),
                64,
                64,
                &rand_f32_vec(seed_base + 63, 64 * 64, 0.4),
            );
            sw.add_q4_3d(
                &format!("{p}.mlp.switch_mlp.gate_up_proj"),
                16,
                128,
                64,
                &rand_f32_vec(seed_base + 64, 16 * 128 * 64, 2.2),
            );
            sw.add_q4_3d(
                &format!("{p}.mlp.switch_mlp.down_proj"),
                16,
                64,
                64,
                &rand_f32_vec(seed_base + 65, 16 * 64 * 64, 0.35),
            );
            sw.add_q4_2d(
                &format!("{p}.mlp.shared_experts.gate_proj"),
                64,
                64,
                &rand_f32_vec(seed_base + 66, 64 * 64, 0.4),
            );
            sw.add_q4_2d(
                &format!("{p}.mlp.shared_experts.up_proj"),
                64,
                64,
                &rand_f32_vec(seed_base + 67, 64 * 64, 0.4),
            );
            sw.add_q4_2d(
                &format!("{p}.mlp.shared_experts.down_proj"),
                64,
                64,
                &rand_f32_vec(seed_base + 68, 64 * 64, 0.4),
            );
            sw.add_bf16(
                &format!("{p}.mlp.combine_output_norm.weight"),
                &[64],
                &rand_f32_vec(seed_base + 69, 64, 0.15)
                    .into_iter()
                    .map(|v| 1.0 + v)
                    .collect::<Vec<_>>(),
            );
        }
    }

    sw.write(&dir.join("model.safetensors"));
}

fn measure_checkpoint_bytes_at_2048(model_dir: &Path) -> u64 {
    let mut model = Hy4FlashModel::open_with_options(
        model_dir,
        Hy4OpenOptions::new()
            .with_max_context_tokens(2112)
            .with_max_batch_tokens(2048)
            .with_residency_policy(ExpertResidencyPolicy::ForceResident),
    )
    .expect("open Hy4FlashModel for sizing")
    .0;
    let mut sess = model.new_session().expect("new session");
    let seq: Vec<u32> = (0..2048).map(|i| 3 + (i % 50) as u32).collect();
    let _ = model
        .forward(&mut sess, &seq, Hy4LogitMode::LastToken)
        .expect("sizing forward");
    sess.snapshot_checkpoint().byte_len() as u64
}

fn build_token_prompt(token_count: usize, seed_offset: usize) -> String {
    let mut out = String::with_capacity(token_count * 5);
    for i in 0..token_count {
        let id = 3 + ((i * 7 + seed_offset) % 54);
        out.push_str(&format!("<t{id}>"));
    }
    out
}

fn make_engine_config(prefix_cache: Option<PrefixCacheConfig>) -> EngineConfig {
    EngineConfig {
        context: 2176,
        queue_capacity: 8,
        max_concurrency: 2,
        ignore_model_generation_config: true,
        overrides: SamplingOverrides::default(),
        prefix_cache,
        speculative: None,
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
    req.sampling = SamplingOverrides {
        temperature: Some(0.0),
        top_k: Some(1),
        top_p: Some(1.0),
        ..Default::default()
    };
    req.max_tokens = Some(max_tokens);
    req.ignore_eos = true;

    let stream = engine.submit(req).expect("submit request");
    let mut text = String::new();
    let mut outcome = None;
    while let Some(event) = stream.next_event() {
        match event {
            StreamEvent::Chunk { text: chunk } => text.push_str(&chunk),
            StreamEvent::Done(done) => {
                outcome = Some(done);
                break;
            }
            StreamEvent::Failed(err) => panic!("unexpected generation failure: {err}"),
        }
    }
    (text, outcome.expect("terminal Done outcome"))
}

fn total_files_and_bytes(root: &Path) -> (usize, u64, Option<PathBuf>) {
    let mut count = 0usize;
    let mut total_bytes = 0u64;
    let mut largest_pay: Option<(u64, PathBuf)> = None;
    let mut stack = vec![root.to_path_buf()];
    while let Some(dir) = stack.pop() {
        let Ok(entries) = fs::read_dir(&dir) else {
            continue;
        };
        for entry in entries.flatten() {
            let path = entry.path();
            if path.is_dir() {
                stack.push(path);
            } else if let Ok(meta) = entry.metadata() {
                count += 1;
                total_bytes += meta.len();
                if path.extension().and_then(|e| e.to_str()) == Some("pay")
                    && largest_pay.as_ref().is_none_or(|(b, _)| meta.len() > *b)
                {
                    largest_pay = Some((meta.len(), path));
                }
            }
        }
    }
    (count, total_bytes, largest_pay.map(|(_, p)| p))
}

#[test]
fn cold_tier_hy4_eviction_restore_and_restart_recovery() {
    let model_tmp = TempDir::new("model-evict-restart");
    build_hy4_mini_model_dir(&model_tmp.path);
    assert!(engine::is_hy4_flash_directory(&model_tmp.path));

    let prompt_a = build_token_prompt(2050, 1);
    let prompt_b = build_token_prompt(2050, 19);

    // 1. Uncached greedy reference outputs.
    let (base_text_a, base_out_a) = {
        let baseline = Engine::open(&model_tmp.path, make_engine_config(None)).expect("open base");
        let a = run_greedy_prompt(&baseline, &prompt_a, 4);
        baseline.shutdown();
        a
    };
    assert_eq!(base_out_a.finish_reason, FinishReason::MaxTokens);
    assert_eq!(base_out_a.prompt_tokens, 2050);
    assert_eq!(base_out_a.generated_tokens, 4);

    let (base_text_b, base_out_b) = {
        let baseline = Engine::open(&model_tmp.path, make_engine_config(None)).expect("open base");
        let b = run_greedy_prompt(&baseline, &prompt_b, 4);
        baseline.shutdown();
        b
    };
    assert_eq!(base_out_b.prompt_tokens, 2050);
    assert_eq!(base_out_b.generated_tokens, 4);

    // 2. Size `hot_bytes` to hold strictly 1 full 2048-token checkpoint so prompt B evicts prompt A.
    let one_ckpt_bytes = measure_checkpoint_bytes_at_2048(&model_tmp.path);
    let hot_bytes = one_ckpt_bytes + one_ckpt_bytes / 4;
    let cold_quota = 64 * 1024 * 1024u64;
    let cold_tmp = TempDir::new("cold-store");
    let cold_root = cold_tmp.path.join("prefix-cold");

    let pcfg = PrefixCacheConfig {
        page_size: 16,
        gdn_chunk: 1,
        hot_bytes,
        ttl_ms: 60_000,
        admission_total_bytes: hot_bytes * 8,
        admission_session_bytes: hot_bytes * 8,
        salt: "hy4-cold-e2e".to_string(),
        cold_dir: Some(cold_root.clone()),
        cold_disk_quota: Some(cold_quota),
    };

    let engine = Engine::open(&model_tmp.path, make_engine_config(Some(pcfg.clone())))
        .expect("open cached hy4 engine");

    // Miss + store on Conversation A.
    let (cold_text_a, cold_out_a) = run_greedy_prompt(&engine, &prompt_a, 4);
    assert_eq!(cold_out_a.cached_tokens, 0);
    assert_eq!(cold_out_a.cache_creation_tokens, 2048);
    assert_eq!(cold_text_a, base_text_a);

    // Miss + store on Conversation B -> evicts Conversation A from hot RAM!
    let (cold_text_b, cold_out_b) = run_greedy_prompt(&engine, &prompt_b, 4);
    assert_eq!(cold_out_b.cached_tokens, 0);
    assert_eq!(cold_out_b.cache_creation_tokens, 2048);
    assert_eq!(cold_text_b, base_text_b);

    // Re-issue Conversation A -> restores 2048 tokens from ColdTier SSD on the first request!
    let (restored_text_a, restored_out_a) = run_greedy_prompt(&engine, &prompt_a, 4);
    assert_eq!(
        restored_out_a.cached_tokens, 2048,
        "evicted Conversation A must restore 2048 tokens from ColdTier SSD"
    );
    assert_eq!(restored_out_a.cache_creation_tokens, 0);
    assert_eq!(
        restored_text_a, base_text_a,
        "cold-restored greedy tokens must match baseline exactly"
    );

    // Verify scoped NamespaceDigest subdirectory on disk and quota compliance.
    let scoped_subdirs: Vec<PathBuf> = fs::read_dir(&cold_root)
        .expect("read cold_root")
        .flatten()
        .map(|e| e.path())
        .filter(|p| p.is_dir())
        .collect();
    assert_eq!(
        scoped_subdirs.len(),
        1,
        "cold_root must contain exactly one scoped NamespaceDigest directory"
    );
    assert_eq!(
        scoped_subdirs[0]
            .file_name()
            .and_then(|n| n.to_str())
            .map(str::len),
        Some(32)
    );

    // 3. Restart recovery: cleanly shut down + drop engine, reopen against the same `cold_dir`.
    engine.shutdown();
    drop(engine);

    let (file_count, disk_bytes, pay_file) = total_files_and_bytes(&cold_root);
    assert!(file_count >= 2 && pay_file.is_some());
    assert!(disk_bytes > 0 && disk_bytes <= cold_quota);

    let reopened = Engine::open(&model_tmp.path, make_engine_config(Some(pcfg)))
        .expect("reopen hy4 engine after restart");

    let (restart_text_b, restart_out_b) = run_greedy_prompt(&reopened, &prompt_b, 4);
    assert_eq!(
        restart_out_b.cached_tokens, 2048,
        "Conversation B must recover from ColdTier SSD after restart"
    );
    assert_eq!(restart_out_b.cache_creation_tokens, 0);
    assert_eq!(restart_text_b, base_text_b);

    let (restart_text_a, restart_out_a) = run_greedy_prompt(&reopened, &prompt_a, 4);
    assert_eq!(
        restart_out_a.cached_tokens, 2048,
        "Conversation A must recover from ColdTier SSD after restart"
    );
    assert_eq!(restart_out_a.cache_creation_tokens, 0);
    assert_eq!(restart_text_a, base_text_a);

    reopened.shutdown();
}

#[test]
fn cold_tier_hy4_corrupt_record_fails_open_cleanly() {
    let model_tmp = TempDir::new("model-corrupt");
    build_hy4_mini_model_dir(&model_tmp.path);
    let prompt = build_token_prompt(2050, 7);

    let (base_text, _) = {
        let baseline = Engine::open(&model_tmp.path, make_engine_config(None)).unwrap();
        let res = run_greedy_prompt(&baseline, &prompt, 4);
        baseline.shutdown();
        res
    };

    let cold_tmp = TempDir::new("cold-corrupt");
    let cold_root = cold_tmp.path.join("store");
    let pcfg = PrefixCacheConfig {
        page_size: 16,
        gdn_chunk: 1,
        hot_bytes: 32 * 1024 * 1024,
        ttl_ms: 60_000,
        admission_total_bytes: 128 * 1024 * 1024,
        admission_session_bytes: 128 * 1024 * 1024,
        salt: "hy4-corrupt-salt".to_string(),
        cold_dir: Some(cold_root.clone()),
        cold_disk_quota: Some(64 * 1024 * 1024),
    };

    {
        let engine = Engine::open(&model_tmp.path, make_engine_config(Some(pcfg.clone()))).unwrap();
        let (text1, out1) = run_greedy_prompt(&engine, &prompt, 4);
        assert_eq!(out1.cache_creation_tokens, 2048);
        assert_eq!(text1, base_text);
        engine.shutdown();
    }

    // Part A: Flip bytes inside `.pay` without touching `.rec` so outer CRC32C fails on reopen.
    let (_, _, pay_opt) = total_files_and_bytes(&cold_root);
    let pay_path = pay_opt.expect("persisted .pay file must exist");
    let mut raw = fs::read(&pay_path).expect("read .pay");
    assert!(raw.len() > 128);
    let mid = raw.len() / 2;
    raw[mid] ^= 0xff;
    fs::write(&pay_path, &raw).expect("write corrupted .pay");

    {
        let reopened =
            Engine::open(&model_tmp.path, make_engine_config(Some(pcfg.clone()))).unwrap();
        let (recovered_text, recovered_out) = run_greedy_prompt(&reopened, &prompt, 4);
        assert_eq!(
            recovered_out.cached_tokens, 0,
            "CRC-corrupted cold record must fail open cleanly as a cache miss"
        );
        assert_eq!(recovered_out.cache_creation_tokens, 2048);
        assert_eq!(
            recovered_text, base_text,
            "fresh prefill after fail-open miss must produce exact greedy output"
        );
        reopened.shutdown();
    }

    // Part B: Corrupt inner `HY4CKPT\0` header inside `.pay` AND update `.rec`'s `payload_crc`
    // so outer ColdTier CRC32C passes while `Hy4Checkpoint::from_bytes` rejects the checkpoint!
    let (_, _, pay_opt2) = total_files_and_bytes(&cold_root);
    let pay_path2 = pay_opt2.expect("newly persisted .pay file must exist");
    let rec_path2 = pay_path2.with_extension("rec");
    let mut pay_bytes = fs::read(&pay_path2).expect("read .pay");
    let magic_pos = pay_bytes
        .windows(8)
        .position(|w| w == b"HY4CKPT\0")
        .expect("serialized HY4CKPT magic inside .pay");
    pay_bytes[magic_pos] ^= 0x55;
    let updated_crc = cache::cold::crc32c(&pay_bytes);
    fs::write(&pay_path2, &pay_bytes).expect("write inner-corrupted .pay");

    let mut rec_bytes = fs::read(&rec_path2).expect("read .rec");
    let crc_off = rec_bytes.len() - 24;
    rec_bytes[crc_off..crc_off + 4].copy_from_slice(&updated_crc.to_le_bytes());
    fs::write(&rec_path2, &rec_bytes).expect("write re-signed .rec");

    let reopened2 = Engine::open(&model_tmp.path, make_engine_config(Some(pcfg))).unwrap();
    let (recovered_text2, recovered_out2) = run_greedy_prompt(&reopened2, &prompt, 4);
    assert_eq!(
        recovered_out2.cached_tokens, 0,
        "valid-CRC cold record carrying corrupt Hy4Checkpoint bytes must fail open as a miss"
    );
    assert_eq!(recovered_out2.cache_creation_tokens, 2048);
    assert_eq!(recovered_text2, base_text);
    reopened2.shutdown();
}

#[test]
fn cold_tier_hy4_disabled_creates_zero_disk_and_optional_dir_falls_back() {
    let model_tmp = TempDir::new("model-cold-off");
    build_hy4_mini_model_dir(&model_tmp.path);
    let prompt = build_token_prompt(66, 3);

    let untouched_parent = TempDir::new("untouched");
    let nonexistent_cold = untouched_parent.path.join("never-created");
    assert!(!nonexistent_cold.exists());

    // 1. Cold-off (`cold_dir: None`) must create zero disk directories while keeping hot cache active.
    let pcfg_off = PrefixCacheConfig {
        page_size: 16,
        gdn_chunk: 1,
        hot_bytes: 16 * 1024 * 1024,
        ttl_ms: 60_000,
        admission_total_bytes: 64 * 1024 * 1024,
        admission_session_bytes: 64 * 1024 * 1024,
        salt: "hy4-hot-only".to_string(),
        cold_dir: None,
        cold_disk_quota: None,
    };
    let engine = Engine::open(&model_tmp.path, make_engine_config(Some(pcfg_off))).unwrap();
    let (t1, o1) = run_greedy_prompt(&engine, &prompt, 3);
    assert_eq!(o1.cached_tokens, 0);
    assert_eq!(o1.cache_creation_tokens, 64);
    let (t2, o2) = run_greedy_prompt(&engine, &prompt, 3);
    assert_eq!(o2.cached_tokens, 64);
    assert_eq!(o2.cache_creation_tokens, 0);
    assert_eq!(t1, t2);
    assert!(!nonexistent_cold.exists());
    engine.shutdown();

    // 2. Point `cold_dir` at an existing regular file:
    //    - `cold_dir_optional = false` (explicit dir) must return `Err(...)`.
    //    - `cold_dir_optional = true` (default dir) must warn and fall back to hot-only.
    let blocking_file = untouched_parent.path.join("not-a-directory");
    fs::write(&blocking_file, b"blocker").unwrap();

    let pcfg_blocked = PrefixCacheConfig {
        page_size: 16,
        gdn_chunk: 1,
        hot_bytes: 16 * 1024 * 1024,
        ttl_ms: 60_000,
        admission_total_bytes: 64 * 1024 * 1024,
        admission_session_bytes: 64 * 1024 * 1024,
        salt: "hy4-blocked-cold".to_string(),
        cold_dir: Some(blocking_file),
        cold_disk_quota: Some(16 * 1024 * 1024),
    };

    let explicit_err = Engine::open_with_options(
        &model_tmp.path,
        make_engine_config(Some(pcfg_blocked.clone())),
        DecodeMlp::default(),
        EngineOpenOptions::default().with_cold_dir_optional(false),
    );
    assert!(
        explicit_err.is_err(),
        "explicit unusable cold_dir must fail startup"
    );

    let fallback_engine = Engine::open_with_options(
        &model_tmp.path,
        make_engine_config(Some(pcfg_blocked)),
        DecodeMlp::default(),
        EngineOpenOptions::default().with_cold_dir_optional(true),
    )
    .expect("optional default cold_dir failure must fall back to hot-only");

    let (_, fb1) = run_greedy_prompt(&fallback_engine, &prompt, 3);
    assert_eq!(fb1.cached_tokens, 0);
    assert_eq!(fb1.cache_creation_tokens, 64);
    let (_, fb2) = run_greedy_prompt(&fallback_engine, &prompt, 3);
    assert_eq!(fb2.cached_tokens, 64);
    fallback_engine.shutdown();
}

#[test]
fn hy4_streamed_auto_cap_hotset_v2_gating_and_prewarm_parity() {
    use hy4_flash::model::{
        ExpertHotsetProfile, LayerHotset, EXPERT_HOTSET_FILENAME, EXPERT_HOTSET_VERSION,
    };

    let model_tmp = TempDir::new("hy4-hotset-v2");
    build_hy4_mini_model_dir(&model_tmp.path);
    let cold_force = TempDir::new("hy4-hotset-force");
    let cold_v2 = TempDir::new("hy4-hotset-v2-cold");

    let prompt = build_token_prompt(48, 5);

    let make_pcfg = |cold: Option<PathBuf>, salt: &str| PrefixCacheConfig {
        page_size: 16,
        gdn_chunk: 1,
        hot_bytes: 16 * 1024 * 1024,
        ttl_ms: 60_000,
        admission_total_bytes: 64 * 1024 * 1024,
        admission_session_bytes: 64 * 1024 * 1024,
        salt: salt.to_string(),
        cold_disk_quota: cold.as_ref().map(|_| 32 * 1024 * 1024),
        cold_dir: cold,
    };

    // 1. ForceResident + cold_dir=Some(...) must never write expert-hotset.json.
    let (force_text, force_uma) = {
        let eng = Engine::open_with_options(
            &model_tmp.path,
            make_engine_config(Some(make_pcfg(
                Some(cold_force.path.clone()),
                "hy4-hotset-force",
            ))),
            DecodeMlp::default(),
            EngineOpenOptions::default()
                .with_expert_residency(ExpertResidencyPolicy::ForceResident),
        )
        .expect("open ForceResident Hy4");
        let uma = eng.planned_uma_bytes().expect("force planned UMA");
        let (txt, out) = run_greedy_prompt(&eng, &prompt, 6);
        assert_eq!(out.generated_tokens, 6);
        eng.shutdown();
        (txt, uma)
    };
    let force_wrote_hotset = fs::read_dir(&cold_force.path)
        .ok()
        .into_iter()
        .flatten()
        .flatten()
        .any(|e| e.path().join(EXPERT_HOTSET_FILENAME).exists());
    assert!(
        !force_wrote_hotset && !cold_force.path.join(EXPERT_HOTSET_FILENAME).exists(),
        "ForceResident Hy4 must never create expert-hotset.json"
    );

    // 2. Auto + auto_expert_pool_cap_bytes + cold_dir=None: bounded UMA + 100.0% parity.
    let tight_cap = 1usize; // Clamped cleanly to B_moe_min (`slots == top_k`) inside model planner.
    {
        let eng = Engine::open_with_options(
            &model_tmp.path,
            make_engine_config(Some(make_pcfg(None, "hy4-hotset-nocold"))),
            DecodeMlp::default(),
            EngineOpenOptions::default()
                .with_expert_residency(ExpertResidencyPolicy::Auto)
                .with_auto_expert_pool_cap_bytes(Some(tight_cap)),
        )
        .expect("open Auto-capped Hy4");
        let capped_uma = eng.planned_uma_bytes().expect("capped planned UMA");
        assert!(
            capped_uma <= force_uma,
            "Auto-capped Hy4 planned_uma_bytes ({capped_uma}) must not exceed ForceResident ({force_uma})"
        );
        let (txt, out) = run_greedy_prompt(&eng, &prompt, 6);
        assert_eq!(out.generated_tokens, 6);
        assert_eq!(
            txt, force_text,
            "Auto-capped Hy4 without cold_dir must match ForceResident 100.0%"
        );
        eng.shutdown();
    }

    // 3. Auto + auto_expert_pool_cap_bytes + cold_dir=Some(...):
    //    First run writes v2 expert-hotset.json on shutdown; second run loads it at startup
    //    before open, prewarms, and matches ForceResident 100.0%.
    {
        let eng = Engine::open_with_options(
            &model_tmp.path,
            make_engine_config(Some(make_pcfg(Some(cold_v2.path.clone()), "hy4-hotset-v2"))),
            DecodeMlp::default(),
            EngineOpenOptions::default()
                .with_expert_residency(ExpertResidencyPolicy::Auto)
                .with_auto_expert_pool_cap_bytes(Some(tight_cap)),
        )
        .expect("open Hy4 v2 writer");
        let (txt, _) = run_greedy_prompt(&eng, &prompt, 6);
        assert_eq!(txt, force_text);
        // Drive >= MIN_EXPERT_HOTSET_TOKENS (4096) distinct uncached routed tokens so
        // shutdown persists v2 expert-hotset.json atomically.
        for seed in 0..4usize {
            let distinct_long = build_token_prompt(1200, 100 + seed);
            let _ = run_greedy_prompt(&eng, &distinct_long, 1);
        }
        eng.shutdown();
    }

    let persisted = fs::read_dir(&cold_v2.path)
        .expect("read hy4 cold_v2")
        .flatten()
        .map(|e| e.path().join(EXPERT_HOTSET_FILENAME))
        .find(|p| p.is_file())
        .expect("Hy4 shutdown must persist scoped v2 expert-hotset.json");
    let raw = fs::read(&persisted).expect("read persisted hy4 hotset");
    let parsed: ExpertHotsetProfile =
        serde_json::from_slice(&raw).expect("parse persisted hy4 v2 hotset");
    assert_eq!(parsed.version, EXPERT_HOTSET_VERSION);
    assert!(!parsed.layers.is_empty());
    assert!(
        parsed
            .layers
            .iter()
            .all(|l: &LayerHotset| l.sorted_mass.len() == parsed.num_experts),
        "persisted Hy4 v2 hotset must include full sorted_mass"
    );

    // Reopen against the persisted v2 hotset and verify 100.0% parity.
    {
        let eng = Engine::open_with_options(
            &model_tmp.path,
            make_engine_config(Some(make_pcfg(Some(cold_v2.path.clone()), "hy4-hotset-v2"))),
            DecodeMlp::default(),
            EngineOpenOptions::default()
                .with_expert_residency(ExpertResidencyPolicy::Auto)
                .with_auto_expert_pool_cap_bytes(Some(tight_cap)),
        )
        .expect("reopen Hy4 with persisted v2 hotset");
        let (txt, _) = run_greedy_prompt(&eng, &prompt, 6);
        assert_eq!(
            txt, force_text,
            "reopened prewarmed Hy4 v2 must match ForceResident 100.0%"
        );
        eng.shutdown();
    }
}
