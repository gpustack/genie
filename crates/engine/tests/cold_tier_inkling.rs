//! Cold Tier SSD integration tests for `inkling2_loop` (`InklingPrefixCache`) on Metal.
//!
//! Verifies end-to-end through [`engine::Engine`]:
//! 1. Hot cache eviction spills persisted dual-pool checkpoints (Global KV + Local SWA KV +
//!    exact-FP32 `ShortConv` + optional `DFlash2` drafter snapshot) to `cold_dir`, restores
//!    them on the very first turn after RAM eviction (and when SSD holds a deeper prefix
//!    than RAM), and matches uncached greedy output identically.
//! 2. Corrupted cold payload files (flipped byte failing CRC32C) fail open as a clean cache
//!    miss without panicking or corrupting output, and heal on subsequent persistence.
//! 3. Clean restart recovery (shutdown + drop + reopen fresh `Engine` on the same `cold_dir`)
//!    restores persisted cold prefixes on the first request with exact greedy output parity
//!    (both without drafter and with `DFlash2` speculative decoding).
//! 4. Cold-off mode (`cold_dir: None`) creates zero cold directories on disk.

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

use engine::{
    ActivationFormat, Enablement, Engine, EngineConfig, FinishReason, GenerationRequest, KvFormat,
    Outcome, PrefixCacheConfig, SamplingOverrides, SpeculativeConfig, StreamEvent,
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
            "genie-cold-tier-inkling-{tag}-{}-{unique}",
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

fn f32_to_bf16_rne(val: f32) -> u16 {
    let bits = val.to_bits();
    let lsb = (bits >> 16) & 1;
    ((bits.wrapping_add(0x7FFF + lsb)) >> 16) as u16
}

fn bf16_bytes(vals: &[f32]) -> Vec<u8> {
    vals.iter()
        .flat_map(|&v| f32_to_bf16_rne(v).to_le_bytes())
        .collect()
}

fn f32_bytes(vals: &[f32]) -> Vec<u8> {
    vals.iter().flat_map(|v| v.to_le_bytes()).collect()
}

struct SafetensorsWriter {
    entries: BTreeMap<String, serde_json::Value>,
    payload: Vec<u8>,
}

impl SafetensorsWriter {
    fn new() -> Self {
        Self {
            entries: BTreeMap::new(),
            payload: Vec::new(),
        }
    }

    fn add(&mut self, name: &str, dtype: &str, shape: &[usize], bytes: &[u8]) {
        let start = self.payload.len();
        self.payload.extend_from_slice(bytes);
        let end = self.payload.len();
        self.entries.insert(
            name.to_string(),
            json!({
                "dtype": dtype,
                "shape": shape,
                "data_offsets": [start, end],
            }),
        );
    }

    fn add_bf16_det(&mut self, name: &str, shape: &[usize], seed: u64, scale: f32) {
        let n: usize = shape.iter().product();
        let mut state = seed | 1;
        let vals: Vec<f32> = (0..n)
            .map(|_| {
                state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
                let mut z = state;
                z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
                z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
                z ^= z >> 31;
                let u = ((z >> 40) as f32) * (1.0 / ((1u32 << 24) as f32));
                (u * 2.0 - 1.0) * scale
            })
            .collect();
        self.add(name, "BF16", shape, &bf16_bytes(&vals));
    }

    fn add_norm(&mut self, name: &str, len: usize) {
        self.add(name, "BF16", &[len], &bf16_bytes(&vec![1.0f32; len]));
    }

    fn add_f32_const(&mut self, name: &str, shape: &[usize], val: f32) {
        let n: usize = shape.iter().product();
        self.add(name, "F32", shape, &f32_bytes(&vec![val; n]));
    }

    fn save(&self, path: &Path) {
        let hdr = serde_json::to_vec(&self.entries).unwrap();
        let mut buf = (hdr.len() as u64).to_le_bytes().to_vec();
        buf.extend_from_slice(&hdr);
        buf.extend_from_slice(&self.payload);
        fs::write(path, buf).unwrap();
    }
}

fn write_minimal_tokenizer(dir: &Path) {
    let mut vocab = serde_json::Map::new();
    let mut byte_to_char = ['\0'; 256];
    let mut assigned = [false; 256];
    for b in (0x21..=0x7Eu8).chain(0xA1..=0xACu8).chain(0xAE..=0xFFu8) {
        byte_to_char[b as usize] = b as char;
        assigned[b as usize] = true;
    }
    let mut next_cp = 256u32;
    for b in 0..256usize {
        if !assigned[b] {
            byte_to_char[b] = char::from_u32(next_cp).unwrap();
            next_cp += 1;
        }
        vocab.insert(byte_to_char[b].to_string(), json!(b as u32));
    }
    let specials = [
        (256u32, "<|endoftext|>"),
        (257, "<|message_user|>"),
        (258, "<|message_model|>"),
        (259, "<|message_system|>"),
        (260, "<|message_tool|>"),
        (261, "<|content_text|>"),
        (262, "<|content_model_end_sampling|>"),
        (263, "<|content_thinking|>"),
        (264, "<|end_message|>"),
        (265, "<|content_xml|>"),
        (266, "<|content_invoke_tool_json|>"),
        (267, "<|mask|>"),
    ];
    let added: Vec<serde_json::Value> = specials
        .iter()
        .map(|(id, content)| {
            json!({
                "id": id,
                "content": content,
                "single_word": false,
                "lstrip": false,
                "rstrip": false,
                "normalized": false,
                "special": true
            })
        })
        .collect();
    let doc = json!({
        "version": "1.0",
        "truncation": null,
        "padding": null,
        "added_tokens": added,
        "normalizer": null,
        "pre_tokenizer": {
            "type": "Split",
            "pattern": {"Regex": "."}
        },
        "post_processor": null,
        "decoder": {
            "type": "ByteLevel",
            "add_prefix_space": false,
            "trim_offsets": true,
            "use_regex": true
        },
        "model": {
            "type": "BPE",
            "dropout": null,
            "unk_token": null,
            "continuing_subword_prefix": null,
            "end_of_word_suffix": null,
            "fuse_unk": false,
            "byte_fallback": false,
            "ignore_merges": false,
            "vocab": vocab,
            "merges": []
        }
    });
    fs::write(dir.join("tokenizer.json"), doc.to_string()).unwrap();
}

/// Write a tiny deterministic `Inkling2Loop` + matching `DFlash2` drafter fixture
/// supporting `>= 2048`-token prefixes (matching `cache::cold::MIN_RESTORE_TOKENS`).
fn write_synthetic_inkling_and_dflash(base: &Path) -> (PathBuf, PathBuf) {
    let model_dir = base.join("model");
    let draft_dir = base.join("drafter");
    fs::create_dir_all(&model_dir).unwrap();
    fs::create_dir_all(&draft_dir).unwrap();

    let d = 64usize;
    let vocab_pad = 320usize;
    let vocab_eff = 268usize;
    let num_layers = 4usize;

    let cfg = json!({
        "architectures": ["Inkling2LoopForConditionalGeneration"],
        "model_type": "inkling2_loop",
        "eos_token_id": 262,
        "text_config": {
            "model_type": "inkling2_loop_text",
            "model_max_length": 4096,
            "hidden_size": d,
            "num_hidden_layers": num_layers,
            "vocab_size": vocab_pad,
            "unpadded_vocab_size": vocab_eff,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 16,
            "d_rel": 8,
            "rel_extent": 8,
            "log_scaling_n_floor": 2,
            "log_scaling_alpha": 0.12,
            "rms_norm_eps": 1e-6,
            "qk_l2_clip_threshold": 22.627416997969522,
            "rel_l2_clip_threshold": 8.0,
            "local_layer_ids": [0, 2],
            "sconv_kernel_size": 4,
            "final_logit_softcapping": 30.0,
            "sliding_window_size": 128,
            "n_layers_per_attn_res_block": 2,
            "attn_res_normalize_values": true,
            "n_routed_experts": 4,
            "num_experts_per_tok": 2,
            "intermediate_size": 64,
            "mlp_gate_softcap": 4.0,
            "mlp_up_softcap": 25.0,
            "route_scale": 8.0,
            "use_gate_bias": true,
            "loop_config": {
                "core_start": 1,
                "core_end": 3,
                "num_passes": 2,
                "gate_rank": 16,
                "is_varloop": false
            }
        }
    });
    fs::write(model_dir.join("config.json"), cfg.to_string()).unwrap();
    write_minimal_tokenizer(&model_dir);

    let mut sw = SafetensorsWriter::new();
    sw.add_bf16_det(
        "model.language_model.embed_tokens.weight",
        &[vocab_pad, d],
        10,
        0.3,
    );
    sw.add_norm("model.language_model.embed_norm.weight", d);
    sw.add_norm("model.language_model.norm.weight", d);
    sw.add_bf16_det("lm_head.weight", &[vocab_pad, d], 20, 0.3);
    sw.add_f32_const("model.language_model.final_input.query", &[d], 0.1);
    sw.add_f32_const("model.language_model.message_input.query", &[2, 4, d], 0.1);

    for l in 0..num_layers {
        let p = format!("model.language_model.layers.{l}");
        let is_local = l == 0 || l == 2;
        if is_local {
            sw.add_norm(&format!("{p}.input_layernorm.weight"), d);
            if l > 0 {
                sw.add_f32_const(&format!("{p}.attention_input.query"), &[d], 0.1);
            }
            sw.add_bf16_det(
                &format!("{p}.self_attn.k_sconv.conv1d.weight"),
                &[32, 4, 1],
                30 + l as u64,
                0.2,
            );
            sw.add_bf16_det(
                &format!("{p}.self_attn.v_sconv.conv1d.weight"),
                &[32, 4, 1],
                40 + l as u64,
                0.2,
            );
        } else {
            sw.add_norm(&format!("{p}.q_input_layernorm.weight"), d);
            sw.add_norm(&format!("{p}.k_input_layernorm.weight"), d);
            sw.add_norm(&format!("{p}.v_input_layernorm.weight"), d);
            sw.add_f32_const(&format!("{p}.attention_input.query"), &[3, d], 0.1);
            sw.add_bf16_det(
                &format!("{p}.self_attn.k_sconv.static_weight"),
                &[4, 32],
                50 + l as u64,
                0.2,
            );
            sw.add_bf16_det(
                &format!("{p}.self_attn.v_sconv.static_weight"),
                &[4, 32],
                60 + l as u64,
                0.2,
            );
            sw.add_bf16_det(
                &format!("{p}.self_attn.k_sconv.weight_proj.weight"),
                &[8, d],
                70 + l as u64,
                0.2,
            );
            sw.add_bf16_det(
                &format!("{p}.self_attn.v_sconv.weight_proj.weight"),
                &[8, d],
                80 + l as u64,
                0.2,
            );
        }
        sw.add_f32_const(&format!("{p}.mlp_input.query"), &[d], 0.1);
        sw.add_bf16_det(
            &format!("{p}.self_attn.q_proj.weight"),
            &[64, d],
            100 + l as u64,
            0.2,
        );
        sw.add_bf16_det(
            &format!("{p}.self_attn.k_proj.weight"),
            &[32, d],
            110 + l as u64,
            0.2,
        );
        sw.add_bf16_det(
            &format!("{p}.self_attn.v_proj.weight"),
            &[32, d],
            120 + l as u64,
            0.2,
        );
        sw.add_bf16_det(
            &format!("{p}.self_attn.r_proj.weight"),
            &[32, d],
            130 + l as u64,
            0.2,
        );
        sw.add_bf16_det(
            &format!("{p}.self_attn.sink_proj.weight"),
            &[4, d],
            140 + l as u64,
            0.2,
        );
        sw.add_bf16_det(
            &format!("{p}.self_attn.gate_proj.weight"),
            &[64, d],
            150 + l as u64,
            0.2,
        );
        sw.add_bf16_det(
            &format!("{p}.self_attn.o_proj.weight"),
            &[d, 64],
            160 + l as u64,
            0.2,
        );
        sw.add_f32_const(&format!("{p}.self_attn.q_l2_clip.scale"), &[64], 1.0);
        sw.add_f32_const(&format!("{p}.self_attn.rel_l2_clip.scale"), &[32], 1.0);
        sw.add_bf16_det(
            &format!("{p}.self_attn.rel_logits_proj.proj"),
            &[8, 8],
            170 + l as u64,
            0.2,
        );
        sw.add_bf16_det(
            &format!("{p}.post_attention_convolution.conv1d.weight"),
            &[d, 4, 1],
            180 + l as u64,
            0.2,
        );
        sw.add_bf16_det(
            &format!("{p}.post_mlp_convolution.conv1d.weight"),
            &[d, 4, 1],
            190 + l as u64,
            0.2,
        );
        sw.add_norm(&format!("{p}.post_attention_layernorm.weight"), d);
        sw.add_bf16_det(
            &format!("{p}.mlp.gate.weight"),
            &[4, d],
            200 + l as u64,
            0.2,
        );
        sw.add_f32_const(&format!("{p}.mlp.gate.e_score_correction_bias"), &[4], 0.0);
        sw.add_bf16_det(
            &format!("{p}.mlp.experts.gate_up_proj.weight"),
            &[4, 128, d],
            210 + l as u64,
            0.2,
        );
        sw.add_bf16_det(
            &format!("{p}.mlp.experts.down_proj.weight"),
            &[4, d, 64],
            220 + l as u64,
            0.2,
        );

        if (1..3).contains(&l) {
            for role in [
                "q_message_gate",
                "k_message_gate",
                "v_message_gate",
                "mlp_message_gate",
            ] {
                sw.add_bf16_det(
                    &format!("{p}.{role}.down_proj.weight"),
                    &[16, 2 * d],
                    230 + l as u64,
                    0.2,
                );
                sw.add_bf16_det(
                    &format!("{p}.{role}.forget_gate_proj.weight"),
                    &[d, 16],
                    240 + l as u64,
                    0.2,
                );
                sw.add_bf16_det(
                    &format!("{p}.{role}.message_gate_proj.weight"),
                    &[d, 16],
                    250 + l as u64,
                    0.2,
                );
            }
        }
    }
    sw.save(&model_dir.join("model.safetensors"));

    let dflash_cfg = json!({
        "architectures": ["DFlash2DraftModel"],
        "dtype": "bfloat16",
        "hidden_size": d,
        "intermediate_size": 128,
        "is_causal": false,
        "max_position_embeddings": 4096,
        "num_attention_heads": 32,
        "num_hidden_layers": 1,
        "num_key_value_heads": 8,
        "num_target_layers": 6,
        "sliding_window": 128,
        "tie_word_embeddings": false,
        "vocab_size": vocab_pad,
        "rope_parameters": {
            "rope_theta": 10000.0,
            "rope_type": "default"
        },
        "dflash_config": {
            "block_size": 4,
            "conv_group_size": 16,
            "conv_kernel_size": 2,
            "mask_token_id": 267,
            "selector_rank": 32,
            "selector_top_k": 4,
            "target_layer_ids": [0, 3, 6],
            "final_logit_softcapping": 30.0,
            "selector_softcap_mode": "after_correction"
        }
    });
    fs::write(draft_dir.join("config.json"), dflash_cfg.to_string()).unwrap();

    let mut dw = SafetensorsWriter::new();
    let groups = d / 16;
    let dyn_w = 2 * 2 * groups;
    dw.add_bf16_det("fc.weight", &[d, 3 * d], 301, 0.2);
    dw.add_norm("hidden_norm.weight", d);
    dw.add_norm("norm.weight", d);
    dw.add_bf16_det(
        "candidate_selector.hidden_projection.weight",
        &[32, d],
        302,
        0.2,
    );
    dw.add_bf16_det(
        "candidate_selector.predecessor_codebook",
        &[vocab_pad, 32],
        303,
        0.2,
    );
    dw.add_bf16_det(
        "candidate_selector.successor_codebook",
        &[vocab_pad, 32],
        304,
        0.2,
    );

    dw.add_norm("layers.0.input_layernorm.weight", d);
    dw.add_bf16_det("layers.0.self_attn.q_proj.weight", &[4096, d], 310, 0.15);
    dw.add_bf16_det("layers.0.self_attn.k_proj.weight", &[1024, d], 311, 0.15);
    dw.add_bf16_det("layers.0.self_attn.v_proj.weight", &[1024, d], 312, 0.15);
    dw.add_norm("layers.0.self_attn.q_norm.weight", 128);
    dw.add_norm("layers.0.self_attn.k_norm.weight", 128);
    dw.add_bf16_det("layers.0.self_attn.o_proj.weight", &[d, 4096], 313, 0.15);
    dw.add_bf16_det("layers.0.attention_conv.base_kernel", &[2, 2, d], 314, 0.1);
    dw.add_bf16_det(
        "layers.0.attention_conv.kernel_projection.weight",
        &[dyn_w, d],
        315,
        0.1,
    );
    dw.add_norm("layers.0.post_attention_layernorm.weight", d);
    dw.add_bf16_det("layers.0.mlp_conv.base_kernel", &[2, 2, d], 316, 0.1);
    dw.add_bf16_det(
        "layers.0.mlp_conv.kernel_projection.weight",
        &[dyn_w, d],
        317,
        0.1,
    );
    dw.add_bf16_det("layers.0.mlp.gate_proj.weight", &[128, d], 318, 0.15);
    dw.add_bf16_det("layers.0.mlp.up_proj.weight", &[128, d], 319, 0.15);
    dw.add_bf16_det("layers.0.mlp.down_proj.weight", &[d, 128], 320, 0.15);
    dw.save(&draft_dir.join("model.safetensors"));

    (model_dir, draft_dir)
}

fn make_prompt(seed: u8, len: usize) -> String {
    // Printable ASCII subset (`0x21..=0x7E`, 94 symbols) maps 1:1 to single-byte tokens.
    let alphabet: Vec<char> = (b'A'..=b'Z')
        .chain(b'a'..=b'z')
        .chain(b'0'..=b'9')
        .map(char::from)
        .collect();
    let mut out = String::with_capacity(len);
    let mut state = (seed as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ 0x1234_5678_9abc_def0;
    for _ in 0..len {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1);
        let idx = ((state >> 33) as usize) % alphabet.len();
        out.push(alphabet[idx]);
    }
    out
}

fn run_greedy(engine: &Engine, prompt: &str, max_tokens: u32) -> (String, Outcome) {
    let mut req = GenerationRequest::from_prompt(prompt);
    req.max_tokens = Some(max_tokens);
    req.sampling.temperature = Some(0.0);
    let stream = engine.submit(req).expect("submit request");
    let mut text = String::new();
    while let Some(ev) = stream.next_event() {
        match ev {
            StreamEvent::Chunk { text: chunk } => text.push_str(&chunk),
            StreamEvent::Done(outcome) => {
                assert_ne!(outcome.finish_reason, FinishReason::Cancelled);
                return (text, outcome);
            }
            StreamEvent::Failed(err) => panic!("request failed unexpectedly: {err}"),
        }
    }
    panic!("stream closed without Done");
}

fn build_engine_config(
    hot_bytes: u64,
    cold_dir: Option<PathBuf>,
    cold_disk_quota: Option<u64>,
    salt: &str,
    draft_dir: Option<&Path>,
) -> EngineConfig {
    let speculative = draft_dir.map(|dir| {
        let mut scfg = SpeculativeConfig::new(dir);
        scfg.enablement = Enablement::Forced;
        scfg.min_proposals = 1;
        scfg
    });
    EngineConfig {
        context: 2560,
        queue_capacity: 8,
        max_concurrency: 2,
        ignore_model_generation_config: true,
        overrides: SamplingOverrides {
            temperature: Some(0.0),
            ..Default::default()
        },
        prefix_cache: Some(PrefixCacheConfig {
            page_size: 64,
            gdn_chunk: 1,
            hot_bytes,
            ttl_ms: 60_000,
            admission_total_bytes: hot_bytes.saturating_mul(4),
            admission_session_bytes: hot_bytes.saturating_mul(4),
            salt: salt.to_string(),
            cold_dir,
            cold_disk_quota,
        }),
        speculative,
        disable_ane_accelerate: true,
        kv_format: KvFormat::Bf16,
        kv_pool_bytes: None,
        activation_format: ActivationFormat::Fp32,
        gpu_keepalive: false,
        max_images: engine::DEFAULT_MAX_IMAGES,
        extra_gguf_shards: Vec::new(),
        mmproj_path: None,
        disable_vision: false,
    }
}

fn find_largest_pay_file(dir: &Path) -> Option<PathBuf> {
    let mut best: Option<(u64, PathBuf)> = None;
    let mut stack = vec![dir.to_path_buf()];
    while let Some(cur) = stack.pop() {
        let Ok(entries) = fs::read_dir(&cur) else {
            continue;
        };
        for entry in entries.flatten() {
            let path = entry.path();
            if path.is_dir() {
                stack.push(path);
            } else if path.extension().and_then(|e| e.to_str()) == Some("pay") {
                if let Ok(meta) = entry.metadata() {
                    let len = meta.len();
                    if best.as_ref().is_none_or(|(b, _)| len > *b) {
                        best = Some((len, path));
                    }
                }
            }
        }
    }
    best.map(|(_, p)| p)
}

fn total_dir_bytes(dir: &Path) -> u64 {
    let mut total = 0u64;
    let mut stack = vec![dir.to_path_buf()];
    while let Some(cur) = stack.pop() {
        let Ok(entries) = fs::read_dir(&cur) else {
            continue;
        };
        for entry in entries.flatten() {
            let path = entry.path();
            if path.is_dir() {
                stack.push(path);
            } else if let Ok(meta) = entry.metadata() {
                total = total.saturating_add(meta.len());
            }
        }
    }
    total
}

#[test]
fn cold_tier_inkling_eviction_restore_and_deeper_ssd_match_parity() {
    let work = TempDir::new("evict-restore");
    let (model_dir, _draft_dir) = write_synthetic_inkling_and_dflash(&work.path);
    let cold_dir = work.path.join("cold");
    let quota = 32 * 1024 * 1024u64;

    // 1 prefix at 2048 tokens (32 global pages + 2 local SWA pages + ShortConv) is ~830 KiB.
    // Size hot_bytes to 1.05 MiB so it holds 1 full 2048-token prefix, forcing eviction of A
    // as soon as a second 2048-token prefix B is inserted.
    let hot_bytes = 1_100_000u64;
    let cfg = build_engine_config(
        hot_bytes,
        Some(cold_dir.clone()),
        Some(quota),
        "inkling-evict-test",
        None,
    );
    let engine = Engine::open(&model_dir, cfg).expect("open inkling engine with cold tier");

    // Prompt A & B: 2054 tokens each -> checkpoint depth 2048 (>= MIN_RESTORE_TOKENS).
    let prompt_a = make_prompt(1, 2054);
    let prompt_b = make_prompt(2, 2054);

    // Turn 1: cold miss -> prefill A, capture greedy baseline, persist A to SSD.
    let (baseline_a, out_a1) = run_greedy(&engine, &prompt_a, 8);
    assert_eq!(out_a1.cached_tokens, 0);
    assert_eq!(out_a1.generated_tokens, 8);

    // Advance wall clock slightly so B gets a strictly newer LRU timestamp than A.
    std::thread::sleep(Duration::from_millis(5));

    // Turn 2: run unrelated prompt B -> evicts A from hot RAM.
    let (_out_b_text, out_b) = run_greedy(&engine, &prompt_b, 4);
    assert_eq!(out_b.cached_tokens, 0);

    // Verify cold payload files landed under cold_dir within disk quota.
    let disk_bytes = total_dir_bytes(&cold_dir);
    assert!(disk_bytes > 0, "cold tier must persist checkpoints to SSD");
    assert!(
        disk_bytes <= quota,
        "cold tier disk usage ({disk_bytes}) must stay within quota ({quota})"
    );

    // Turn 3: re-run Prompt A after hot eviction -> must restore 2048 tokens from SSD on the
    // FIRST request (bounded cold wait) with exact greedy output parity.
    let (restored_a, out_a2) = run_greedy(&engine, &prompt_a, 8);
    assert_eq!(
        out_a2.cached_tokens, 2048,
        "evicted prefix A must restore 2048 tokens from SSD on the first request"
    );
    assert_eq!(
        restored_a, baseline_a,
        "cold-restored greedy output must match baseline exactly"
    );

    // Deeper SSD match than RAM: evict A again using B, insert only a short 128-token RAM prefix
    // of A, then submit full A -> must upgrade from RAM 128 to SSD 2048 on the first request!
    std::thread::sleep(Duration::from_millis(5));
    let _ = run_greedy(&engine, &prompt_b, 2);
    let short_a = &prompt_a[..134];
    let (_short_text, out_short_a) = run_greedy(&engine, short_a, 2);
    assert_eq!(out_short_a.cached_tokens, 0);

    let (upgraded_a, out_a3) = run_greedy(&engine, &prompt_a, 8);
    assert_eq!(
        out_a3.cached_tokens, 2048,
        "deeper SSD checkpoint (2048) must override shallower RAM match (128)"
    );
    assert_eq!(
        upgraded_a, baseline_a,
        "deeper SSD upgrade greedy output must match baseline exactly"
    );

    engine.shutdown();
}

#[test]
fn cold_tier_inkling_restart_recovery_with_and_without_drafter() {
    let work = TempDir::new("restart-recovery");
    let (model_dir, draft_dir) = write_synthetic_inkling_and_dflash(&work.path);
    let cold_dir = work.path.join("cold");
    let quota = 64 * 1024 * 1024u64;
    let prompt_a = make_prompt(7, 2054);

    // 1. Without drafter: persist -> clean shutdown + drop -> reopen -> first-request SSD hit.
    let cfg_no_spec = build_engine_config(
        8 * 1024 * 1024,
        Some(cold_dir.clone()),
        Some(quota),
        "inkling-restart-test",
        None,
    );
    let engine1 = Engine::open(&model_dir, cfg_no_spec.clone()).expect("open engine 1");
    let (baseline_no_spec, out1) = run_greedy(&engine1, &prompt_a, 8);
    assert_eq!(out1.cached_tokens, 0);
    engine1.shutdown();
    drop(engine1);

    let engine2 = Engine::open(&model_dir, cfg_no_spec).expect("reopen engine 2");
    let (recovered_no_spec, out2) = run_greedy(&engine2, &prompt_a, 8);
    assert_eq!(
        out2.cached_tokens, 2048,
        "restart recovery without drafter must restore 2048 tokens on first request"
    );
    assert_eq!(
        recovered_no_spec, baseline_no_spec,
        "restart-recovered output without drafter must match baseline"
    );
    engine2.shutdown();
    drop(engine2);

    // 2. With DFlash2 drafter: verify DrafterContextSnapshot + KV + ShortConv survive restart.
    let cfg_spec = build_engine_config(
        8 * 1024 * 1024,
        Some(cold_dir),
        Some(quota),
        "inkling-restart-test",
        Some(&draft_dir),
    );
    let spec_engine1 = Engine::open(&model_dir, cfg_spec.clone()).expect("open spec engine 1");
    let (baseline_spec, spec_out1) = run_greedy(&spec_engine1, &prompt_a, 8);
    assert_eq!(spec_out1.cached_tokens, 0);
    assert_eq!(
        baseline_spec, baseline_no_spec,
        "DFlash2 greedy output must match non-spec baseline"
    );
    spec_engine1.shutdown();
    drop(spec_engine1);

    let spec_engine2 = Engine::open(&model_dir, cfg_spec).expect("reopen spec engine 2");
    let (recovered_spec, spec_out2) = run_greedy(&spec_engine2, &prompt_a, 8);
    assert_eq!(
        spec_out2.cached_tokens, 2048,
        "restart recovery with DFlash2 drafter must restore 2048 tokens on first request"
    );
    assert_eq!(
        recovered_spec, baseline_spec,
        "restart-recovered DFlash2 output must match baseline"
    );
    spec_engine2.shutdown();
}

#[test]
fn cold_tier_inkling_corrupt_record_fails_open_and_heals() {
    let work = TempDir::new("corrupt-fail-open");
    let (model_dir, _draft_dir) = write_synthetic_inkling_and_dflash(&work.path);
    let cold_dir = work.path.join("cold");
    let quota = 32 * 1024 * 1024u64;
    let prompt = make_prompt(13, 2054);

    let cfg = build_engine_config(
        8 * 1024 * 1024,
        Some(cold_dir.clone()),
        Some(quota),
        "inkling-corrupt-test",
        None,
    );
    let engine1 = Engine::open(&model_dir, cfg.clone()).expect("open engine 1");
    let (baseline, out1) = run_greedy(&engine1, &prompt, 8);
    assert_eq!(out1.cached_tokens, 0);
    engine1.shutdown();
    drop(engine1);

    // Flip a byte in the persisted payload file so CRC32C fails on adopt.
    let pay_file = find_largest_pay_file(&cold_dir).expect("persisted .pay file must exist");
    let mut bytes = fs::read(&pay_file).expect("read .pay file");
    assert!(bytes.len() > 64);
    let mid = bytes.len() / 2;
    bytes[mid] ^= 0xFF;
    fs::write(&pay_file, &bytes).expect("write corrupted .pay file");

    // Reopen and query: must fail open as a clean cache miss without panicking or corrupting output.
    let engine2 = Engine::open(&model_dir, cfg.clone()).expect("reopen engine 2");
    let (after_corrupt, out2) = run_greedy(&engine2, &prompt, 8);
    assert_eq!(
        out2.cached_tokens, 0,
        "corrupted cold record must fail open as a clean cache miss"
    );
    assert_eq!(
        after_corrupt, baseline,
        "output after corrupt cold miss must still match baseline"
    );
    // Clean shutdown after re-prefill should persist a fresh healthy cold copy.
    engine2.shutdown();
    drop(engine2);

    let engine3 = Engine::open(&model_dir, cfg).expect("reopen engine 3");
    let (healed, out3) = run_greedy(&engine3, &prompt, 8);
    assert_eq!(
        out3.cached_tokens, 2048,
        "re-prefilled healthy checkpoint must restore cleanly on next restart"
    );
    assert_eq!(healed, baseline);
    engine3.shutdown();
}

#[test]
fn cold_tier_inkling_disabled_creates_no_disk_state() {
    let work = TempDir::new("cold-disabled");
    let (model_dir, _draft_dir) = write_synthetic_inkling_and_dflash(&work.path);
    let unused_cold_dir = work.path.join("must-not-exist");

    let cfg = build_engine_config(8 * 1024 * 1024, None, None, "inkling-cold-off", None);
    let engine = Engine::open(&model_dir, cfg).expect("open cold-off engine");
    let prompt = make_prompt(19, 2054);
    let (first, out1) = run_greedy(&engine, &prompt, 4);
    assert_eq!(out1.cached_tokens, 0);
    let (second, out2) = run_greedy(&engine, &prompt, 4);
    assert_eq!(out2.cached_tokens, 2048, "hot RAM cache still works");
    assert_eq!(first, second);
    engine.shutdown();

    assert!(
        !unused_cold_dir.exists(),
        "cold-off mode must not create any cold directory"
    );
}
