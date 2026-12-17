//! Integration tests for [`engine::ClefEngine`]:
//! - 3-track `(KV, GDN, memory)` prefix-cache coherence (`cold vs cached <= 1e-4`)
//! - Forced BF16 `memory` eviction fallback while `(KV, GDN)` remains hot
//! - Natural GDN->KV `[applied..depth]` replay populating `memory`
//! - SSD `ColdTier` restore without hot `memory`
//! - Suffix visual spans past `schema_offset` not invalidating prefix visual salt
//! - Concurrent `c = 8` mixed-cohort burst & mid-chunk cancellation with zero KV page leaks

#![cfg(feature = "device-tests")]

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;
use std::thread;
use std::time::{Duration, Instant};

use engine::{
    compute_visual_prefix_salt, detect_clef_directory, is_clef_directory, ActivationFormat,
    ClefEngine, DecisionAnswer, DecisionFailure, DecisionRequest, EngineConfig, EngineOpenOptions,
    GenerationError, JointHeadConfig, JointHeadDetection, KvFormat, NoulCriteria,
    PrefixCacheConfig, QuestionSpec, SamplingOverrides,
};
use joint_schema::{f32_to_bf16_rne, VisualSpan, JOINT_HEAD_CONFIG_FILE, JOINT_HEAD_WEIGHTS_FILE};
use serde_json::{json, Value};
use vision::geometry::PatchGeometry;
use vision::VisualPlan;

static TEMP_COUNTER: AtomicU64 = AtomicU64::new(0);

struct TempDir {
    path: PathBuf,
}

impl TempDir {
    fn new(prefix: &str) -> Self {
        let id = TEMP_COUNTER.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!(
            "genie-engine-clef-{prefix}-{}-{id}",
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

fn fixture_q4_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../models/qwen3_5/tests/data/fixture-q4")
}

struct DetRng(u64);

impl DetRng {
    fn new(seed: u64) -> Self {
        Self(seed)
    }

    fn next_f32(&mut self, scale: f32) -> f32 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let bits = ((self.0 >> 40) as f32) / ((1u32 << 24) as f32);
        (bits * 2.0 - 1.0) * scale
    }
}

fn write_synthetic_joint_head(dir: &Path, config: &JointHeadConfig, seed: u64) {
    let config_json = serde_json::to_string_pretty(config).expect("serialize config");
    fs::write(dir.join(JOINT_HEAD_CONFIG_FILE), config_json).expect("write config");

    // Put the 0-D 2-byte scalar first so subsequent 2-D BF16 weights land on
    // odd 2-byte offsets (`offset % 4 == 2`), matching real `clef-flash` layout.
    let mut tensors = config.expected_tensors();
    let pos = tensors
        .iter()
        .position(|(name, _)| name == "prior_logit_scale")
        .expect("prior_logit_scale exists");
    let scalar = tensors.remove(pos);
    tensors.insert(0, scalar);

    let mut rng = DetRng::new(seed);
    let mut payload = Vec::<u8>::new();
    let mut header_map = serde_json::Map::new();

    for (name, shape) in tensors {
        let count: usize = shape.iter().product::<usize>().max(1);
        let start = payload.len() as u64;
        let is_norm_weight = name.ends_with("norm.weight")
            || name.ends_with("norm1.weight")
            || name.ends_with("norm2.weight")
            || name.ends_with("norm3.weight");
        let is_bias = name.ends_with(".bias") || name.ends_with("_bias");
        let is_scalar = shape.is_empty();

        for _ in 0..count {
            let val = if is_norm_weight {
                1.0 + rng.next_f32(0.05)
            } else if is_bias {
                rng.next_f32(0.02)
            } else if is_scalar {
                rng.next_f32(0.35)
            } else {
                rng.next_f32(0.05)
            };
            payload.extend_from_slice(&f32_to_bf16_rne(val).to_le_bytes());
        }
        let end = payload.len() as u64;
        header_map.insert(
            name,
            json!({
                "dtype": "BF16",
                "shape": shape,
                "data_offsets": [start, end]
            }),
        );
    }

    let mut header_bytes = serde_json::to_vec(&Value::Object(header_map)).expect("header json");
    while ((8 + header_bytes.len()) % 16) != 8 {
        header_bytes.push(b' ');
    }
    let header_len = header_bytes.len() as u64;
    let mut file_bytes = Vec::with_capacity(8 + header_bytes.len() + payload.len());
    file_bytes.extend_from_slice(&header_len.to_le_bytes());
    file_bytes.extend_from_slice(&header_bytes);
    file_bytes.extend_from_slice(&payload);
    fs::write(dir.join(JOINT_HEAD_WEIGHTS_FILE), file_bytes).expect("write joint_head.safetensors");
}

/// Build a standard GPT-2 ByteLevel 256-byte tokenizer JSON fitting inside
/// `fixture-q4`'s `vocab_size = 512` so `encode_record` can tokenize arbitrary
/// UTF-8 text, newlines (`Ċ`), spaces (`Ġ`), and chat delimiters cleanly.
fn write_bytelevel_tokenizer(dir: &Path) {
    let mut vocab = serde_json::Map::new();
    let mut extra = 0u32;
    for b in 0u16..=255 {
        let byte = b as u8;
        let ch = if matches!(byte, 33..=126 | 161..=172 | 174..=255) {
            char::from(byte)
        } else {
            let c = char::from_u32(256 + extra).expect("valid unicode scalar");
            extra += 1;
            c
        };
        vocab.insert(ch.to_string(), json!(b));
    }
    let doc = json!({
        "version": "1.0",
        "added_tokens": [
            {"id": 260, "content": "<image>", "special": true, "normalized": false},
            {"id": 261, "content": "<video>", "special": true, "normalized": false},
            {"id": 262, "content": "<vision_start>", "special": true, "normalized": false},
            {"id": 263, "content": "<vision_end>", "special": true, "normalized": false},
            {"id": 264, "content": "<|im_start|>", "special": true, "normalized": false},
            {"id": 265, "content": "<|im_end|>", "special": true, "normalized": false}
        ],
        "normalizer": null,
        "pre_tokenizer": {
            "type": "Sequence",
            "pretokenizers": [
                {
                    "type": "Split",
                    "pattern": {
                        "Regex": "(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?\\p{L}+|\\p{N}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+"
                    },
                    "behavior": "Isolated",
                    "invert": false
                },
                {
                    "type": "ByteLevel",
                    "add_prefix_space": false,
                    "trim_offsets": true,
                    "use_regex": false
                }
            ]
        },
        "post_processor": null,
        "decoder": null,
        "model": {
            "type": "BPE",
            "vocab": vocab,
            "merges": []
        }
    });
    fs::write(
        dir.join("tokenizer.json"),
        serde_json::to_vec(&doc).expect("serialize tokenizer"),
    )
    .expect("write tokenizer.json");
}

/// Build a synthetic Clef decision checkpoint directory from `fixture-q4`
/// (deliberately omitting `chat_template.jinja` and `generation_config.json`!).
fn build_synthetic_clef_dir(tag: &str) -> TempDir {
    let dir = TempDir::new(tag);
    let src = fixture_q4_dir();
    for entry in fs::read_dir(&src).expect("read fixture-q4") {
        let entry = entry.expect("dir entry");
        let name = entry.file_name();
        let name_str = name.to_string_lossy();
        if name_str == "chat_template.jinja"
            || name_str == "generation_config.json"
            || name_str == "tokenizer.json"
        {
            continue;
        }
        let target = dir.path().join(&name);
        if entry.path().is_file() {
            fs::copy(entry.path(), target).expect("copy fixture file");
        }
    }
    write_bytelevel_tokenizer(dir.path());
    let head_cfg = JointHeadConfig {
        hidden_size: 128,
        width: 64,
        routing_layers: 2,
        layers: 2,
        heads: 4,
        feedforward: 128,
    };
    write_synthetic_joint_head(dir.path(), &head_cfg, 20261217);
    dir
}

fn clef_engine_config(
    context: usize,
    prefix_cache: Option<PrefixCacheConfig>,
    queue_capacity: usize,
) -> EngineConfig {
    EngineConfig {
        context,
        queue_capacity,
        max_concurrency: 8,
        ignore_model_generation_config: true,
        overrides: SamplingOverrides::default(),
        prefix_cache,
        speculative: None,
        disable_ane_accelerate: true,
        kv_format: KvFormat::Bf16,
        kv_pool_bytes: None,
        activation_format: ActivationFormat::Bf16,
        gpu_keepalive: false,
    }
}

fn default_prefix_config(cold_dir: Option<PathBuf>) -> PrefixCacheConfig {
    PrefixCacheConfig {
        page_size: 32,
        gdn_chunk: 1,
        hot_bytes: 32 * 1024 * 1024,
        ttl_ms: 600_000,
        admission_total_bytes: 64 * 1024 * 1024,
        admission_session_bytes: 64 * 1024 * 1024,
        salt: "clef-test".to_string(),
        cold_dir,
        cold_disk_quota: None,
    }
}

fn long_state_text(seed_word: &str, repeats: usize) -> Value {
    let mut text = String::with_capacity(repeats * 48);
    for i in 0..repeats {
        text.push_str(&format!(
            "Record {seed_word} entry {i}: telemetry signal nominal with delta={}. ",
            (i * 17 + 3) % 97
        ));
    }
    Value::String(text)
}

fn sample_questions(tag: &str) -> Vec<(String, QuestionSpec)> {
    vec![
        (
            format!("is_urgent_{tag}"),
            QuestionSpec::Noul {
                instructions: Some(json!(format!("Is {tag} urgent?"))),
                criteria: Some(NoulCriteria {
                    when_true: Some(json!("Immediate action required")),
                    when_false: Some(json!("Routine event")),
                }),
            },
        ),
        (
            format!("route_{tag}"),
            QuestionSpec::Choice {
                instructions: Some(json!(format!("Pick route for {tag}"))),
                criteria: vec![
                    ("zeta".to_string(), json!("Escalate to tier 2")),
                    ("alpha".to_string(), json!("Auto-resolve")),
                    ("mid".to_string(), json!("Queue for review")),
                ],
            },
        ),
        (
            format!("severity_{tag}"),
            QuestionSpec::Score {
                instructions: Some(json!(format!("Rate severity for {tag}"))),
                criteria: vec![
                    json!("Low"),
                    json!({"label": "Medium", "sla_min": 60}),
                    json!("High"),
                ],
            },
        ),
    ]
}

fn max_abs_logit_diff(a: &[Vec<f32>], b: &[Vec<f32>]) -> f32 {
    assert_eq!(a.len(), b.len(), "question count mismatch");
    let mut max_diff = 0.0_f32;
    for (qa, qb) in a.iter().zip(b.iter()) {
        assert_eq!(qa.len(), qb.len(), "option count mismatch");
        for (&la, &lb) in qa.iter().zip(qb.iter()) {
            max_diff = max_diff.max((la - lb).abs());
        }
    }
    max_diff
}

#[test]
fn clef_directory_detection_handles_absent_present_and_incomplete() {
    let absent = TempDir::new("det-absent");
    assert!(!is_clef_directory(absent.path()));
    assert_eq!(
        detect_clef_directory(absent.path()).unwrap(),
        JointHeadDetection::Absent
    );

    let present = build_synthetic_clef_dir("det-present");
    assert!(is_clef_directory(present.path()));
    assert!(matches!(
        detect_clef_directory(present.path()).unwrap(),
        JointHeadDetection::Present(_)
    ));

    // Remove weights -> Incomplete must be reported, NEVER silently treated as Absent.
    fs::remove_file(present.path().join(JOINT_HEAD_WEIGHTS_FILE)).unwrap();
    assert!(!is_clef_directory(present.path()));
    assert!(matches!(
        detect_clef_directory(present.path()).unwrap(),
        JointHeadDetection::Incomplete(_)
    ));
    assert!(ClefEngine::open(present.path(), clef_engine_config(512, None, 4)).is_err());
}

#[test]
fn clef_3track_prefix_cache_coherence_eviction_and_gdn_replay() {
    let model_dir = build_synthetic_clef_dir("coherence");
    assert!(
        !model_dir.path().join("chat_template.jinja").exists(),
        "Clef resident must open cleanly without chat_template.jinja"
    );

    let cold_engine = ClefEngine::open(model_dir.path(), clef_engine_config(4096, None, 8))
        .expect("open cold ClefEngine");
    let cached_engine = ClefEngine::open(
        model_dir.path(),
        clef_engine_config(4096, Some(default_prefix_config(None)), 8),
    )
    .expect("open cached ClefEngine");

    let shared_state = long_state_text("alpha", 140);
    let req_q1 = DecisionRequest {
        model: "clef-test".to_string(),
        state: shared_state.clone(),
        questions: sample_questions("q1"),
        assets: Vec::new(),
        images: Vec::new(),
    };
    let req_q2 = DecisionRequest {
        model: "clef-test".to_string(),
        state: shared_state,
        questions: sample_questions("q2"),
        assets: Vec::new(),
        images: Vec::new(),
    };

    let no_cancel = Arc::new(AtomicBool::new(false));

    // 1. Cold baseline (`T > 1024`) on no-cache engine vs first run on cached engine.
    let cold_q1 = cold_engine
        .decide(req_q1.clone(), Arc::clone(&no_cancel))
        .expect("cold q1");
    assert!(
        cold_q1.input_tokens > 1024,
        "expected multi-chunk prompt T > 1024, got {}",
        cold_q1.input_tokens
    );
    assert_eq!(cold_q1.output_tokens, 0);
    assert!(cold_q1.schema_offset > 1024);
    assert_eq!(cold_q1.answers.len(), 3);
    // Validate answer structure and full-precision probabilities.
    match &cold_q1.answers[0].1 {
        DecisionAnswer::Noul { noul } => assert!((0.0..=1.0).contains(noul)),
        other => panic!("expected Noul, got {other:?}"),
    }
    match &cold_q1.answers[1].1 {
        DecisionAnswer::Choice {
            choice,
            confidence,
            probabilities,
        } => {
            let keys: Vec<&str> = probabilities.iter().map(|(k, _)| k.as_str()).collect();
            assert_eq!(keys, vec!["alpha", "mid", "zeta"]);
            let sum: f64 = probabilities.iter().map(|(_, p)| *p).sum();
            assert!((sum - 1.0).abs() < 1e-6);
            assert!(probabilities
                .iter()
                .any(|(k, p)| k == choice && (p - confidence).abs() < 1e-12));
        }
        other => panic!("expected Choice, got {other:?}"),
    }
    match &cold_q1.answers[2].1 {
        DecisionAnswer::Score {
            score,
            confidence,
            legend,
            probabilities,
        } => {
            assert_eq!(legend.len(), 3);
            assert_eq!(legend[1].1, json!({"label": "Medium", "sla_min": 60}));
            let expected: f64 = probabilities
                .iter()
                .enumerate()
                .map(|(i, (_, p))| (i as f64) * p)
                .sum();
            assert!((score - expected).abs() < 1e-12);
            assert!(*confidence > 0.0 && *confidence <= 1.0);
        }
        other => panic!("expected Score, got {other:?}"),
    }

    // First run on cached engine populates all 3 tracks up to floor_to_page(schema_offset).
    let expected_cache_depth = (cold_q1.schema_offset / 32) * 32;
    let first_cached = cached_engine
        .decide(req_q1.clone(), Arc::clone(&no_cancel))
        .expect("first cached q1");
    assert_eq!(first_cached.reuse.stored, expected_cache_depth);
    let diff_first = max_abs_logit_diff(&cold_q1.logits, &first_cached.logits);
    assert!(
        diff_first <= 1e-4,
        "first cached run logit diff {diff_first:.6e} > 1e-4"
    );

    // 2. Warm 3-track hit (same state + different schema questions).
    let cold_q2 = cold_engine
        .decide(req_q2.clone(), Arc::clone(&no_cancel))
        .expect("cold q2");
    let warm_q2 = cached_engine
        .decide(req_q2.clone(), Arc::clone(&no_cancel))
        .expect("warm q2");
    assert!(
        warm_q2.reuse.hit,
        "shared-state request must hit 3-track cache"
    );
    assert_eq!(warm_q2.reuse.restored, expected_cache_depth);
    assert_eq!(warm_q2.reuse.replayed, 0);
    let diff_warm = max_abs_logit_diff(&cold_q2.logits, &warm_q2.logits);
    assert!(
        diff_warm <= 1e-4,
        "warm 3-track cache logit diff {diff_warm:.6e} > 1e-4"
    );
    eprintln!(
        "clef_3track: T={}, schema_offset={}, restored={}, cold_vs_warm_max_abs_logit_diff={diff_warm:.6e}",
        warm_q2.input_tokens, warm_q2.schema_offset, warm_q2.reuse.restored
    );

    // 3. Forced BF16 `memory` eviction while `(KV, GDN)` stays hot: must cleanly
    //    degrade restore depth, recompute `memory`, match cold <= 1e-4, and repopulate.
    cached_engine.clear_memory_prefix_cache();
    let after_evict = cached_engine
        .decide(req_q2.clone(), Arc::clone(&no_cancel))
        .expect("after memory eviction");
    assert_eq!(
        after_evict.reuse.restored, 0,
        "evicted memory track must clamp effective restore depth to 0"
    );
    let diff_evict = max_abs_logit_diff(&cold_q2.logits, &after_evict.logits);
    assert!(
        diff_evict <= 1e-4,
        "post-memory-eviction fallback logit diff {diff_evict:.6e} > 1e-4"
    );

    // Subsequent call hits all 3 tracks again because `memory` was repopulated!
    let repopulated = cached_engine
        .decide(req_q2, Arc::clone(&no_cancel))
        .expect("repopulated hit");
    assert!(repopulated.reuse.hit);
    assert_eq!(repopulated.reuse.restored, expected_cache_depth);
    assert!(max_abs_logit_diff(&cold_q2.logits, &repopulated.logits) <= 1e-4);

    // 4. Natural GDN->KV `[applied..depth]` replay: shorten state to 90 repeats
    //    (same leading tokens as 140 repeats, diverging before `expected_cache_depth`)
    //    so KV pages match deeper than the `system_prompt_depth = 32` GDN checkpoint!
    let mut short_prefix = match long_state_text("alpha", 90) {
        Value::String(s) => s,
        _ => unreachable!(),
    };
    short_prefix.push_str(" DIVERGENT_TAIL_END");
    let req_short = DecisionRequest {
        model: "clef-test".to_string(),
        state: Value::String(short_prefix),
        questions: sample_questions("short"),
        assets: Vec::new(),
        images: Vec::new(),
    };
    let cold_short = cold_engine
        .decide(req_short.clone(), Arc::clone(&no_cancel))
        .expect("cold short");
    let gdn_replay = cached_engine
        .decide(req_short, Arc::clone(&no_cancel))
        .expect("gdn->kv replay");
    assert!(
        gdn_replay.reuse.hit && gdn_replay.reuse.restored > 0 && gdn_replay.reuse.replayed > 0,
        "expected natural GDN->KV replay (restored={}, matched={}, replayed={})",
        gdn_replay.reuse.restored,
        gdn_replay.reuse.matched,
        gdn_replay.reuse.replayed
    );
    let diff_replay = max_abs_logit_diff(&cold_short.logits, &gdn_replay.logits);
    assert!(
        diff_replay <= 1e-4,
        "GDN->KV replay logit diff {diff_replay:.6e} > 1e-4"
    );
    eprintln!(
        "clef_gdn_replay: matched={}, restored={}, replayed={}, max_abs_logit_diff={diff_replay:.6e}",
        gdn_replay.reuse.matched,
        gdn_replay.reuse.restored,
        gdn_replay.reuse.replayed
    );

    // 5. SSD ColdTier restore without hot `memory` (cold dir survives engine restart).
    let cold_dir = TempDir::new("cold-tier");
    let cold_state = long_state_text("coldssd", 240);
    let req_cold_ssd = DecisionRequest {
        model: "clef-test".to_string(),
        state: cold_state,
        questions: sample_questions("ssd"),
        assets: Vec::new(),
        images: Vec::new(),
    };
    let cold_ref_ssd = cold_engine
        .decide(req_cold_ssd.clone(), Arc::clone(&no_cancel))
        .expect("cold ssd ref");
    assert!(
        cold_ref_ssd.schema_offset >= 2048,
        "need schema_offset >= 2048 for ColdTier MIN_RESTORE_TOKENS, got {}",
        cold_ref_ssd.schema_offset
    );

    let ssd_engine_1 = ClefEngine::open_with_options(
        model_dir.path(),
        clef_engine_config(
            4096,
            Some(default_prefix_config(Some(cold_dir.path().to_path_buf()))),
            8,
        ),
        EngineOpenOptions::default(),
    )
    .expect("open ssd engine 1");
    let ssd_first = ssd_engine_1
        .decide(req_cold_ssd.clone(), Arc::clone(&no_cancel))
        .expect("ssd engine 1 first");
    assert!(max_abs_logit_diff(&cold_ref_ssd.logits, &ssd_first.logits) <= 1e-4);
    ssd_engine_1.shutdown();

    let ssd_engine_2 = ClefEngine::open_with_options(
        model_dir.path(),
        clef_engine_config(
            4096,
            Some(default_prefix_config(Some(cold_dir.path().to_path_buf()))),
            8,
        ),
        EngineOpenOptions::default(),
    )
    .expect("open ssd engine 2");
    let ssd_after_restart = ssd_engine_2
        .decide(req_cold_ssd.clone(), Arc::clone(&no_cancel))
        .expect("ssd engine 2 cold-restore fallback");
    assert!(
        max_abs_logit_diff(&cold_ref_ssd.logits, &ssd_after_restart.logits) <= 1e-4,
        "SSD cold-tier restart without hot memory must match cold baseline <= 1e-4"
    );
    let ssd_warm = ssd_engine_2
        .decide(req_cold_ssd, Arc::clone(&no_cancel))
        .expect("ssd engine 2 warm");
    assert!(ssd_warm.reuse.hit);
    assert!(max_abs_logit_diff(&cold_ref_ssd.logits, &ssd_warm.logits) <= 1e-4);

    ssd_engine_2.shutdown();
    cached_engine.shutdown();
    cold_engine.shutdown();
}

#[test]
fn clef_suffix_visual_span_outside_schema_offset_preserves_visual_prefix_salt() {
    let geom = PatchGeometry::new(16, 2, 2).expect("patch geometry");
    let plan_state = VisualPlan::image(geom, 64, 64).expect("plan state");
    let plan_suffix_1 = VisualPlan::image(geom, 64, 64).expect("plan suffix 1");
    let plan_suffix_2 = VisualPlan::image(geom, 96, 96).expect("plan suffix 2");
    let rgb_state = vec![42u8; 64 * 64 * 3];
    let rgb_suffix_1 = vec![10u8; 64 * 64 * 3];
    let rgb_suffix_2 = vec![240u8; 96 * 96 * 3];
    let positions: Vec<[u32; 3]> = (0..256).map(|i| [i, 0, 0]).collect();

    let spans_a = vec![
        VisualSpan {
            start: 16,
            end: 32,
            image_index: 0,
        },
        VisualSpan {
            start: 140,
            end: 160,
            image_index: 1,
        },
    ];
    let spans_b = vec![
        VisualSpan {
            start: 16,
            end: 32,
            image_index: 0,
        },
        VisualSpan {
            start: 148,
            end: 184,
            image_index: 1,
        },
    ];

    let salt_a = compute_visual_prefix_salt(
        "clef-vis",
        &spans_a,
        128,
        &[
            (plan_state.clone(), 64, 64, rgb_state.as_slice()),
            (plan_suffix_1, 64, 64, rgb_suffix_1.as_slice()),
        ],
        &positions,
    );
    let salt_b = compute_visual_prefix_salt(
        "clef-vis",
        &spans_b,
        128,
        &[
            (plan_state, 64, 64, rgb_state.as_slice()),
            (plan_suffix_2, 96, 96, rgb_suffix_2.as_slice()),
        ],
        &positions,
    );
    assert_eq!(
        salt_a, salt_b,
        "suffix visual spans past schema_offset must never invalidate shared state visual salt"
    );
}

#[test]
fn clef_concurrent_c8_burst_and_mid_chunk_cancellation_zero_leaks() {
    let model_dir = build_synthetic_clef_dir("burst-cancel");

    // 1. Deterministic pre-cancel and mid-chunk cancel leak check on a no-cache engine
    //    (where `kv_used_pages()` MUST return strictly to `0` after every request/cancel!).
    let no_cache_engine = ClefEngine::open(model_dir.path(), clef_engine_config(4096, None, 16))
        .expect("open no-cache ClefEngine");
    assert_eq!(no_cache_engine.kv_used_pages(), 0);

    let state_a = long_state_text("cohortA", 230); // T > 2048 -> 3+ chunks of 1024
    let state_b = long_state_text("cohortB", 130); // T > 1024 -> 2 chunks

    let ref_a_1 = no_cache_engine
        .decide(
            DecisionRequest {
                model: "clef-burst".to_string(),
                state: state_a.clone(),
                questions: sample_questions("a1"),
                assets: Vec::new(),
                images: Vec::new(),
            },
            Arc::new(AtomicBool::new(false)),
        )
        .expect("ref a1");
    assert!(ref_a_1.input_tokens > 2048);
    assert_eq!(
        no_cache_engine.kv_used_pages(),
        0,
        "no-cache engine must release all KV pages after normal completion"
    );

    let ref_b_1 = no_cache_engine
        .decide(
            DecisionRequest {
                model: "clef-burst".to_string(),
                state: state_b.clone(),
                questions: sample_questions("b1"),
                assets: Vec::new(),
                images: Vec::new(),
            },
            Arc::new(AtomicBool::new(false)),
        )
        .expect("ref b1");
    assert_eq!(no_cache_engine.kv_used_pages(), 0);

    // Pre-cancelled request must fail cleanly with Cancelled and 0 leaked pages.
    let pre_cancel = Arc::new(AtomicBool::new(true));
    let pre_res = no_cache_engine.decide(
        DecisionRequest {
            model: "clef-burst".to_string(),
            state: state_a.clone(),
            questions: sample_questions("precancel"),
            assets: Vec::new(),
            images: Vec::new(),
        },
        pre_cancel,
    );
    assert!(matches!(
        pre_res,
        Err(DecisionFailure::Request(GenerationError::Cancelled))
    ));
    assert_eq!(no_cache_engine.kv_used_pages(), 0);

    // Mid-chunk cancellation across T > 2048 chunks.
    let mid_cancel = Arc::new(AtomicBool::new(false));
    let mid_cancel_trigger = Arc::clone(&mid_cancel);
    let eng_for_cancel = no_cache_engine.clone();
    let state_for_cancel = state_a.clone();
    let cancel_thread = thread::spawn(move || {
        eng_for_cancel.decide(
            DecisionRequest {
                model: "clef-burst".to_string(),
                state: state_for_cancel,
                questions: sample_questions("midcancel"),
                assets: Vec::new(),
                images: Vec::new(),
            },
            mid_cancel,
        )
    });
    thread::sleep(Duration::from_millis(1));
    mid_cancel_trigger.store(true, Ordering::Release);
    let mid_res = cancel_thread.join().expect("mid-cancel thread joined");
    match mid_res {
        Ok(_) | Err(DecisionFailure::Request(GenerationError::Cancelled)) => {}
        Err(other) => panic!("unexpected error during mid-chunk cancellation: {other}"),
    }
    assert_eq!(
        no_cache_engine.kv_used_pages(),
        0,
        "mid-chunk cancellation must leak ZERO KV pages"
    );

    // 2. Concurrent `c = 8` mixed-cohort burst on cached engine (6 live + 2 cancelled).
    let cached_engine = ClefEngine::open(
        model_dir.path(),
        clef_engine_config(4096, Some(default_prefix_config(None)), 16),
    )
    .expect("open cached ClefEngine");

    let start = Instant::now();
    let mut handles = Vec::with_capacity(8);
    for idx in 0..8usize {
        let eng = cached_engine.clone();
        let is_cancel = idx == 3 || idx == 6;
        let is_cohort_a = idx % 2 == 0;
        let req = DecisionRequest {
            model: "clef-burst".to_string(),
            state: if is_cohort_a {
                state_a.clone()
            } else {
                state_b.clone()
            },
            questions: sample_questions(if is_cohort_a { "a1" } else { "b1" }),
            assets: Vec::new(),
            images: Vec::new(),
        };
        let cancel = Arc::new(AtomicBool::new(false));
        let cancel_flip = Arc::clone(&cancel);
        if is_cancel {
            // Cancel one while queued/prefilling and one immediately.
            if idx == 3 {
                cancel_flip.store(true, Ordering::Release);
            } else {
                thread::spawn(move || {
                    thread::sleep(Duration::from_millis(2));
                    cancel_flip.store(true, Ordering::Release);
                });
            }
        }
        handles.push((
            idx,
            is_cancel,
            is_cohort_a,
            thread::spawn(move || eng.decide(req, cancel)),
        ));
    }

    let mut live_hits = 0usize;
    let mut max_burst_diff = 0.0_f32;
    for (idx, is_cancel, is_cohort_a, handle) in handles {
        let res = handle.join().expect("worker thread must not panic");
        if is_cancel {
            match res {
                Ok(resp) => {
                    let expected = if is_cohort_a { &ref_a_1 } else { &ref_b_1 };
                    assert!(max_abs_logit_diff(&expected.logits, &resp.logits) <= 1e-4);
                }
                Err(DecisionFailure::Request(GenerationError::Cancelled)) => {}
                Err(other) => panic!("cancelled slot {idx} returned unexpected error: {other}"),
            }
        } else {
            let resp = res.unwrap_or_else(|e| panic!("live slot {idx} failed: {e}"));
            let expected = if is_cohort_a { &ref_a_1 } else { &ref_b_1 };
            let diff = max_abs_logit_diff(&expected.logits, &resp.logits);
            max_burst_diff = max_burst_diff.max(diff);
            assert!(
                diff <= 1e-4,
                "live slot {idx} burst logit diff {diff:.6e} > 1e-4"
            );
            assert_eq!(resp.answers.len(), expected.answers.len());
            if resp.reuse.hit {
                live_hits += 1;
            }
        }
    }
    let elapsed_ms = start.elapsed().as_secs_f64() * 1000.0;
    assert!(
        live_hits >= 4,
        "expected >= 4 shared-state prefix cache hits across c=8 mixed cohorts, got {live_hits}"
    );
    eprintln!(
        "clef_c8_burst: elapsed_ms={elapsed_ms:.1}, live_hits={live_hits}/6, max_burst_logit_diff={max_burst_diff:.6e}"
    );

    cached_engine.shutdown();
    no_cache_engine.shutdown();
}
