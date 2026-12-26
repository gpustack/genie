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
    ExpertResidencyPolicy, GenerationError, JointHeadConfig, JointHeadDetection, KvFormat,
    NoulCriteria, PrefixCacheConfig, QuestionSpec, SamplingOverrides,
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
        max_images: engine::DEFAULT_MAX_IMAGES,
        extra_gguf_shards: Vec::new(),
        mmproj_path: None,
        disable_vision: false,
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
        max_length: None,
        max_state_tokens: None,
    };
    let req_q2 = DecisionRequest {
        model: "clef-test".to_string(),
        state: shared_state,
        questions: sample_questions("q2"),
        assets: Vec::new(),
        images: Vec::new(),
        max_length: None,
        max_state_tokens: None,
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
        max_length: None,
        max_state_tokens: None,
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
        max_length: None,
        max_state_tokens: None,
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
                max_length: None,
                max_state_tokens: None,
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
                max_length: None,
                max_state_tokens: None,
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
            max_length: None,
            max_state_tokens: None,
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
                max_length: None,
                max_state_tokens: None,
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
            max_length: None,
            max_state_tokens: None,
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

// ---------------------------------------------------------------------------
// Qwen4-MoE + ViT + JointSchemaHead synthetic fixture & T6 integration tests
// ---------------------------------------------------------------------------

fn crc32_ieee(bytes: &[u8]) -> u32 {
    let mut crc = 0xffff_ffff_u32;
    for &b in bytes {
        crc ^= u32::from(b);
        for _ in 0..8 {
            let mask = (crc & 1).wrapping_neg();
            crc = (crc >> 1) ^ (0xedb8_8320 & mask);
        }
    }
    !crc
}

fn adler32(bytes: &[u8]) -> u32 {
    let mut a = 1u32;
    let mut b = 0u32;
    for &byte in bytes {
        a = (a + u32::from(byte)) % 65521;
        b = (b + a) % 65521;
    }
    (b << 16) | a
}

fn push_png_chunk(out: &mut Vec<u8>, tag: &[u8; 4], payload: &[u8]) {
    out.extend_from_slice(&(payload.len() as u32).to_be_bytes());
    out.extend_from_slice(tag);
    out.extend_from_slice(payload);
    let mut crc_in = Vec::with_capacity(4 + payload.len());
    crc_in.extend_from_slice(tag);
    crc_in.extend_from_slice(payload);
    out.extend_from_slice(&crc32_ieee(&crc_in).to_be_bytes());
}

/// Build a valid uncompressed RGB PNG image with deterministic solid/patterned pixels.
fn make_rgb_png(width: u32, height: u32, r: u8, g: u8, b: u8) -> Vec<u8> {
    let mut raw = Vec::with_capacity((height as usize) * (1 + (width as usize) * 3));
    for y in 0..height {
        raw.push(0u8); // filter type None
        for x in 0..width {
            raw.push(r.wrapping_add((x as u8).wrapping_mul(3)));
            raw.push(g.wrapping_add((y as u8).wrapping_mul(5)));
            raw.push(b);
        }
    }
    let mut zlib = Vec::with_capacity(raw.len() + 32);
    zlib.push(0x78);
    zlib.push(0x01);
    let mut pos = 0usize;
    while pos < raw.len() {
        let take = (raw.len() - pos).min(65535);
        let is_final = u8::from(pos + take == raw.len());
        zlib.push(is_final);
        let len = take as u16;
        zlib.extend_from_slice(&len.to_le_bytes());
        zlib.extend_from_slice(&(!len).to_le_bytes());
        zlib.extend_from_slice(&raw[pos..pos + take]);
        pos += take;
    }
    zlib.extend_from_slice(&adler32(&raw).to_be_bytes());

    let mut out = Vec::with_capacity(zlib.len() + 64);
    out.extend_from_slice(&[137, 80, 78, 71, 13, 10, 26, 10]);
    let mut ihdr = Vec::with_capacity(13);
    ihdr.extend_from_slice(&width.to_be_bytes());
    ihdr.extend_from_slice(&height.to_be_bytes());
    ihdr.push(8); // bit depth
    ihdr.push(2); // color type RGB
    ihdr.push(0); // compression
    ihdr.push(0); // filter
    ihdr.push(0); // interlace
    push_png_chunk(&mut out, b"IHDR", &ihdr);
    push_png_chunk(&mut out, b"IDAT", &zlib);
    push_png_chunk(&mut out, b"IEND", &[]);
    out
}

struct SafetensorsBuilder {
    entries: Vec<(String, String, Vec<usize>, Vec<u8>)>,
}

impl SafetensorsBuilder {
    fn new() -> Self {
        Self {
            entries: Vec::new(),
        }
    }

    fn bf16(&mut self, name: impl Into<String>, shape: Vec<usize>, vals: &[f32]) {
        let mut bytes = Vec::with_capacity(vals.len() * 2);
        for &v in vals {
            bytes.extend_from_slice(&f32_to_bf16_rne(v).to_le_bytes());
        }
        self.entries
            .push((name.into(), "BF16".into(), shape, bytes));
    }

    fn f32(&mut self, name: impl Into<String>, shape: Vec<usize>, vals: &[f32]) {
        let mut bytes = Vec::with_capacity(vals.len() * 4);
        for &v in vals {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        self.entries.push((name.into(), "F32".into(), shape, bytes));
    }

    fn write(&self, path: &Path) {
        let mut header = serde_json::Map::new();
        let mut payload = Vec::new();
        for (name, dtype, shape, bytes) in &self.entries {
            while !payload.len().is_multiple_of(16) {
                payload.push(0);
            }
            let start = payload.len();
            payload.extend_from_slice(bytes);
            let end = payload.len();
            header.insert(
                name.clone(),
                json!({
                    "dtype": dtype,
                    "shape": shape,
                    "data_offsets": [start, end],
                }),
            );
        }
        let mut header_bytes = serde_json::to_vec(&Value::Object(header)).unwrap();
        while !(8 + header_bytes.len()).is_multiple_of(16) {
            header_bytes.push(b' ');
        }
        let mut file = Vec::with_capacity(8 + header_bytes.len() + payload.len());
        file.extend_from_slice(&(header_bytes.len() as u64).to_le_bytes());
        file.extend_from_slice(&header_bytes);
        file.extend_from_slice(&payload);
        fs::write(path, file).expect("write model.safetensors");
    }
}

fn det_vec(len: usize, seed: u64, scale: f32) -> Vec<f32> {
    let mut rng = DetRng::new(seed);
    (0..len).map(|_| rng.next_f32(scale)).collect()
}

/// Build a synthetic `qwen4_moe` + ViT + `JointSchemaHead` checkpoint directory
/// (3 layers: 2 GDN + 1 QSA + Layer-1 PLE + 4-stream HC + 4-expert MoE + 1-block ViT).
fn build_synthetic_qwen4_clef_dir(tag: &str) -> TempDir {
    let dir = TempDir::new(tag);
    let h = 128usize;
    let hc_count = 4usize;
    let hc_hidden = hc_count * h;
    let hc_lowrank = 16usize;
    let vocab = 320usize;
    let num_experts = 4usize;
    let moe_inter = 64usize;
    let shared_inter = 64usize;
    let ple_dim = 16usize;
    let ple_kernel = 3usize;
    let ple_vocab = 64usize;
    let gdn_kh = 2usize;
    let gdn_vh = 2usize;
    let gdn_kd = 32usize;
    let gdn_vd = 32usize;
    let gdn_conv_k = 4usize;
    let qsa_hd = 32usize;
    let qsa_qh = 4usize;
    let qsa_kvh = 1usize;
    let idx_heads = 2usize;
    let idx_hd = 16usize;
    let num_layers = 3usize;

    let image_token_id = 260u32;
    let video_token_id = 261u32;
    let vision_start_token_id = 262u32;
    let vision_end_token_id = 263u32;

    let vh = 64usize;
    let vi = 128usize;
    let v_depth = 1usize;
    let patch_size = 16usize;
    let temporal_patch_size = 2usize;
    let spatial_merge_size = 2usize;
    let in_channels = 3usize;
    let num_pos_embed = 16usize; // 4x4 grid

    let mut text_cfg = serde_json::Map::new();
    text_cfg.insert("model_type".into(), json!("qwen4_moe_text"));
    text_cfg.insert("hidden_size".into(), json!(h));
    text_cfg.insert("num_hidden_layers".into(), json!(num_layers));
    text_cfg.insert("num_attention_heads".into(), json!(qsa_qh));
    text_cfg.insert("num_key_value_heads".into(), json!(qsa_kvh));
    text_cfg.insert("head_dim".into(), json!(qsa_hd));
    text_cfg.insert("vocab_size".into(), json!(vocab));
    text_cfg.insert("max_position_embeddings".into(), json!(8192));
    text_cfg.insert("rms_norm_eps".into(), json!(1e-6));
    text_cfg.insert("full_attention_interval".into(), json!(num_layers));
    text_cfg.insert(
        "layer_types".into(),
        json!(["linear_attention", "linear_attention", "full_attention"]),
    );
    text_cfg.insert("linear_num_key_heads".into(), json!(gdn_kh));
    text_cfg.insert("linear_num_value_heads".into(), json!(gdn_vh));
    text_cfg.insert("linear_key_head_dim".into(), json!(gdn_kd));
    text_cfg.insert("linear_value_head_dim".into(), json!(gdn_vd));
    text_cfg.insert("linear_conv_kernel_dim".into(), json!(gdn_conv_k));
    text_cfg.insert("indexer_num_heads".into(), json!(idx_heads));
    text_cfg.insert("indexer_kv_heads".into(), json!(1));
    text_cfg.insert("indexer_head_dim".into(), json!(idx_hd));
    text_cfg.insert("indexer_budget".into(), json!(16));
    text_cfg.insert("indexer_compress_ratio".into(), json!(4));
    text_cfg.insert("num_experts".into(), json!(num_experts));
    text_cfg.insert("num_experts_per_tok".into(), json!(2));
    text_cfg.insert("moe_intermediate_size".into(), json!(moe_inter));
    text_cfg.insert(
        "shared_expert_intermediate_size".into(),
        json!(shared_inter),
    );
    text_cfg.insert("norm_topk_prob".into(), json!(true));
    text_cfg.insert("hc_count".into(), json!(hc_count));
    text_cfg.insert("hc_lowrank".into(), json!(hc_lowrank));
    text_cfg.insert("ple_layer_ids".into(), json!([2]));
    text_cfg.insert("ple_embed_dim".into(), json!(ple_dim));
    text_cfg.insert("ple_conv_kernel_size".into(), json!(ple_kernel));
    text_cfg.insert("ngram_size".into(), json!(2));
    text_cfg.insert("heads_per_ngram".into(), json!(1));
    text_cfg.insert("ngram_vocab_size_base".into(), json!(ple_vocab));
    text_cfg.insert("make_ngram_vocab_size_divisible_by".into(), json!(16));
    text_cfg.insert("split_ngram_parts".into(), json!(1));
    text_cfg.insert("seed".into(), json!(42));
    text_cfg.insert("output_gate_type".into(), json!("sigmoid"));
    text_cfg.insert("hidden_act".into(), json!("silu"));
    text_cfg.insert("tie_word_embeddings".into(), json!(false));
    text_cfg.insert("attention_bias".into(), json!(false));
    text_cfg.insert("eos_token_id".into(), json!([264, 265]));
    text_cfg.insert(
        "rope_parameters".into(),
        json!({
            "rope_theta": 10000.0,
            "partial_rotary_factor": 0.5,
            "mrope_section": [4, 2, 2],
            "mrope_interleaved": true
        }),
    );
    let text_config = Value::Object(text_cfg);
    let vision_config = json!({
        "model_type": "qwen4_moe_vision",
        "depth": v_depth,
        "hidden_size": vh,
        "intermediate_size": vi,
        "num_heads": 4,
        "in_channels": in_channels,
        "patch_size": patch_size,
        "temporal_patch_size": temporal_patch_size,
        "spatial_merge_size": spatial_merge_size,
        "out_hidden_size": h,
        "num_position_embeddings": num_pos_embed,
        "hidden_act": "gelu_pytorch_tanh"
    });
    let config = json!({
        "model_type": "qwen4_moe",
        "architectures": ["Qwen4MoeForConditionalGeneration"],
        "eos_token_id": [264, 265],
        "image_token_id": image_token_id,
        "video_token_id": video_token_id,
        "vision_start_token_id": vision_start_token_id,
        "vision_end_token_id": vision_end_token_id,
        "text_config": text_config,
        "vision_config": vision_config
    });
    fs::write(
        dir.path().join("config.json"),
        serde_json::to_string_pretty(&config).unwrap(),
    )
    .expect("write qwen4 config.json");

    // ByteLevel 256-byte tokenizer with Qwen4 control & vision tokens inside vocab=320.
    let mut vocab_map = serde_json::Map::new();
    let mut extra = 0u32;
    for b in 0u16..=255 {
        let byte = b as u8;
        let ch = if matches!(byte, 33..=126 | 161..=172 | 174..=255) {
            char::from(byte)
        } else {
            let c = char::from_u32(256 + extra).expect("valid unicode");
            extra += 1;
            c
        };
        vocab_map.insert(ch.to_string(), json!(b));
    }
    let added = [
        (image_token_id, "<|image_pad|>"),
        (video_token_id, "<|video_pad|>"),
        (vision_start_token_id, "<|vision_start|>"),
        (vision_end_token_id, "<|vision_end|>"),
        (264, "<|im_start|>"),
        (265, "<|im_end|>"),
        (266, "<think>"),
        (267, "</think>"),
        (268, "<|endoftext|>"),
    ];
    let mut added_tokens = Vec::with_capacity(added.len());
    for (id, lit) in added {
        vocab_map.insert(lit.to_string(), json!(id));
        added_tokens.push(json!({"id": id, "content": lit, "special": true, "normalized": false}));
    }
    let tok_doc = json!({
        "version": "1.0",
        "added_tokens": added_tokens,
        "model": {
            "type": "BPE",
            "vocab": vocab_map,
            "merges": []
        }
    });
    fs::write(
        dir.path().join("tokenizer.json"),
        serde_json::to_vec(&tok_doc).unwrap(),
    )
    .expect("write qwen4 tokenizer.json");

    let parsed_cfg = qwen4::Qwen4Config::from_dir(dir.path()).expect("parse qwen4 cfg");
    let ple_layer_idx = 1usize;
    let ple_hash_spec = qwen4::PleHashSpec::from_config(&parsed_cfg.text, ple_layer_idx).unwrap();

    let mut tb = SafetensorsBuilder::new();
    let p = "model.language_model";
    tb.bf16(
        format!("{p}.embed_tokens.weight"),
        vec![vocab, h],
        &det_vec(vocab * h, 1001, 0.05),
    );
    tb.bf16(
        "lm_head.weight",
        vec![vocab, h],
        &det_vec(vocab * h, 1002, 0.05),
    );
    tb.bf16(
        format!("{p}.hyper_connection_mixer.hc_norm.weight"),
        vec![hc_hidden],
        &vec![0.0f32; hc_hidden],
    );
    tb.bf16(
        format!("{p}.hyper_connection_mixer.input_mix_weight_down.weight"),
        vec![hc_lowrank, hc_hidden],
        &det_vec(hc_lowrank * hc_hidden, 1003, 0.04),
    );
    tb.bf16(
        format!("{p}.hyper_connection_mixer.input_mix_weight_up.weight"),
        vec![hc_hidden, hc_lowrank],
        &det_vec(hc_hidden * hc_lowrank, 1004, 0.04),
    );

    for layer_idx in 0..num_layers {
        let lp = format!("{p}.layers.{layer_idx}");
        for (slot, salt) in [
            ("attn_hyper_connection", 1100u64 + layer_idx as u64 * 100),
            ("mlp_hyper_connection", 1120u64 + layer_idx as u64 * 100),
        ] {
            tb.bf16(
                format!("{lp}.{slot}.hc_norm.weight"),
                vec![hc_hidden],
                &vec![0.0f32; hc_hidden],
            );
            tb.bf16(
                format!("{lp}.{slot}.input_mix_weight_down.weight"),
                vec![hc_lowrank, hc_hidden],
                &det_vec(hc_lowrank * hc_hidden, salt + 1, 0.04),
            );
            tb.bf16(
                format!("{lp}.{slot}.input_mix_weight_up.weight"),
                vec![hc_hidden, hc_lowrank],
                &det_vec(hc_hidden * hc_lowrank, salt + 2, 0.04),
            );
            tb.bf16(
                format!("{lp}.{slot}.block_inject_weight.weight"),
                vec![hc_count, hc_hidden],
                &det_vec(hc_count * hc_hidden, salt + 3, 0.04),
            );
        }
        tb.bf16(
            format!("{lp}.input_layernorm.weight"),
            vec![h],
            &vec![0.0f32; h],
        );
        tb.bf16(
            format!("{lp}.post_attention_layernorm.weight"),
            vec![h],
            &vec![0.0f32; h],
        );

        if layer_idx + 1 < num_layers {
            let qkv_dim = gdn_kh * gdn_kd * 2 + gdn_vh * gdn_vd;
            let val_dim = gdn_vh * gdn_vd;
            let s = 2000u64 + layer_idx as u64 * 50;
            tb.bf16(
                format!("{lp}.linear_attn.in_proj_qkv.weight"),
                vec![qkv_dim, h],
                &det_vec(qkv_dim * h, s + 1, 0.04),
            );
            tb.bf16(
                format!("{lp}.linear_attn.in_proj_z.weight"),
                vec![val_dim, h],
                &det_vec(val_dim * h, s + 2, 0.04),
            );
            tb.bf16(
                format!("{lp}.linear_attn.in_proj_b.weight"),
                vec![gdn_vh, h],
                &det_vec(gdn_vh * h, s + 3, 0.04),
            );
            tb.bf16(
                format!("{lp}.linear_attn.in_proj_a.weight"),
                vec![gdn_vh, h],
                &det_vec(gdn_vh * h, s + 4, 0.04),
            );
            tb.bf16(
                format!("{lp}.linear_attn.conv1d.weight"),
                vec![qkv_dim, 1, gdn_conv_k],
                &det_vec(qkv_dim * gdn_conv_k, s + 5, 0.04),
            );
            tb.f32(
                format!("{lp}.linear_attn.A_log"),
                vec![gdn_vh],
                &vec![-1.0f32; gdn_vh],
            );
            tb.f32(
                format!("{lp}.linear_attn.dt_bias"),
                vec![gdn_vh],
                &vec![0.1f32; gdn_vh],
            );
            tb.f32(
                format!("{lp}.linear_attn.norm.weight"),
                vec![gdn_vd],
                &vec![1.0f32; gdn_vd],
            );
            tb.bf16(
                format!("{lp}.linear_attn.out_proj.weight"),
                vec![h, val_dim],
                &det_vec(h * val_dim, s + 6, 0.04),
            );
        } else {
            let q_dim = qsa_qh * qsa_hd;
            let kv_dim = qsa_kvh * qsa_hd;
            tb.bf16(
                format!("{lp}.self_attn.q_proj.weight"),
                vec![q_dim * 2, h],
                &det_vec(q_dim * 2 * h, 3001, 0.04),
            );
            tb.bf16(
                format!("{lp}.self_attn.k_proj.weight"),
                vec![kv_dim, h],
                &det_vec(kv_dim * h, 3002, 0.04),
            );
            tb.bf16(
                format!("{lp}.self_attn.v_proj.weight"),
                vec![kv_dim, h],
                &det_vec(kv_dim * h, 3003, 0.04),
            );
            tb.bf16(
                format!("{lp}.self_attn.o_proj.weight"),
                vec![h, q_dim],
                &det_vec(h * q_dim, 3004, 0.04),
            );
            tb.bf16(
                format!("{lp}.self_attn.q_norm.weight"),
                vec![qsa_hd],
                &vec![0.0f32; qsa_hd],
            );
            tb.bf16(
                format!("{lp}.self_attn.k_norm.weight"),
                vec![qsa_hd],
                &vec![0.0f32; qsa_hd],
            );
            let idx_out = (parsed_cfg.text.indexer_num_heads + parsed_cfg.text.indexer_kv_heads)
                * parsed_cfg.text.indexer_head_dim;
            tb.bf16(
                format!("{lp}.self_attn.indexer.index_qk_proj.weight"),
                vec![idx_out, h],
                &det_vec(idx_out * h, 3005, 0.04),
            );
            tb.bf16(
                format!("{lp}.self_attn.indexer.q_layernorm.weight"),
                vec![parsed_cfg.text.indexer_head_dim],
                &vec![0.0f32; parsed_cfg.text.indexer_head_dim],
            );
            tb.bf16(
                format!("{lp}.self_attn.indexer.k_layernorm.weight"),
                vec![parsed_cfg.text.indexer_head_dim],
                &vec![0.0f32; parsed_cfg.text.indexer_head_dim],
            );
        }

        if layer_idx == ple_layer_idx {
            tb.bf16(
                format!("{lp}.ple.ple_embedding.ngram_embedding.weight"),
                vec![ple_hash_spec.padded_vocab_size, ple_hash_spec.ple_head_dim],
                &det_vec(
                    ple_hash_spec.padded_vocab_size * ple_hash_spec.ple_head_dim,
                    4001,
                    0.05,
                ),
            );
            tb.bf16(
                format!("{lp}.ple.key_proj.weight"),
                vec![hc_hidden, ple_dim],
                &det_vec(hc_hidden * ple_dim, 4002, 0.04),
            );
            tb.bf16(
                format!("{lp}.ple.value_proj.weight"),
                vec![h, ple_dim],
                &det_vec(h * ple_dim, 4003, 0.04),
            );
            tb.bf16(
                format!("{lp}.ple.norm_key.weight"),
                vec![hc_hidden],
                &vec![0.0f32; hc_hidden],
            );
            tb.bf16(
                format!("{lp}.ple.norm_query.weight"),
                vec![hc_hidden],
                &vec![0.0f32; hc_hidden],
            );
            tb.bf16(
                format!("{lp}.ple.norm_conv.weight"),
                vec![hc_hidden],
                &vec![0.0f32; hc_hidden],
            );
            tb.bf16(
                format!("{lp}.ple.conv1d.weight"),
                vec![hc_hidden, 1, ple_kernel],
                &det_vec(hc_hidden * ple_kernel, 4004, 0.04),
            );
        }

        let ms = 5000u64 + layer_idx as u64 * 50;
        tb.bf16(
            format!("{lp}.mlp.gate.weight"),
            vec![num_experts, h],
            &det_vec(num_experts * h, ms + 1, 0.05),
        );
        tb.bf16(
            format!("{lp}.mlp.switch_mlp.gate_proj.weight"),
            vec![num_experts, moe_inter, h],
            &det_vec(num_experts * moe_inter * h, ms + 2, 0.04),
        );
        tb.bf16(
            format!("{lp}.mlp.switch_mlp.up_proj.weight"),
            vec![num_experts, moe_inter, h],
            &det_vec(num_experts * moe_inter * h, ms + 3, 0.04),
        );
        tb.bf16(
            format!("{lp}.mlp.switch_mlp.down_proj.weight"),
            vec![num_experts, h, moe_inter],
            &det_vec(num_experts * h * moe_inter, ms + 4, 0.04),
        );
        tb.bf16(
            format!("{lp}.mlp.shared_expert.gate_proj.weight"),
            vec![shared_inter, h],
            &det_vec(shared_inter * h, ms + 5, 0.04),
        );
        tb.bf16(
            format!("{lp}.mlp.shared_expert.up_proj.weight"),
            vec![shared_inter, h],
            &det_vec(shared_inter * h, ms + 6, 0.04),
        );
        tb.bf16(
            format!("{lp}.mlp.shared_expert.down_proj.weight"),
            vec![h, shared_inter],
            &det_vec(h * shared_inter, ms + 7, 0.04),
        );
        tb.bf16(
            format!("{lp}.mlp.shared_expert_gate.weight"),
            vec![1, h],
            &det_vec(h, ms + 8, 0.04),
        );
    }

    // Synthetic ViT vision tower (`model.visual.*`).
    let vp = "model.visual.";
    let patch_dim = in_channels * temporal_patch_size * patch_size * patch_size;
    let merge_area = spatial_merge_size * spatial_merge_size;
    let merger_w = merge_area * vh;
    tb.bf16(
        format!("{vp}patch_embed.proj.weight"),
        vec![vh, patch_dim],
        &det_vec(vh * patch_dim, 9001, 0.08),
    );
    tb.bf16(
        format!("{vp}patch_embed.proj.bias"),
        vec![vh],
        &det_vec(vh, 9002, 0.05),
    );
    tb.bf16(
        format!("{vp}pos_embed.weight"),
        vec![num_pos_embed, vh],
        &det_vec(num_pos_embed * vh, 9003, 0.1),
    );
    for b_idx in 0..v_depth {
        let bp = format!("{vp}blocks.{b_idx}");
        let s = 9100 + (b_idx as u64) * 30;
        tb.bf16(
            format!("{bp}.norm1.weight"),
            vec![vh],
            &det_vec(vh, s + 1, 0.1)
                .into_iter()
                .map(|v| 1.0 + v)
                .collect::<Vec<_>>(),
        );
        tb.bf16(
            format!("{bp}.norm1.bias"),
            vec![vh],
            &det_vec(vh, s + 2, 0.05),
        );
        tb.bf16(
            format!("{bp}.attn.qkv.weight"),
            vec![3 * vh, vh],
            &det_vec(3 * vh * vh, s + 3, 0.08),
        );
        tb.bf16(
            format!("{bp}.attn.qkv.bias"),
            vec![3 * vh],
            &det_vec(3 * vh, s + 4, 0.05),
        );
        tb.bf16(
            format!("{bp}.attn.proj.weight"),
            vec![vh, vh],
            &det_vec(vh * vh, s + 5, 0.08),
        );
        tb.bf16(
            format!("{bp}.attn.proj.bias"),
            vec![vh],
            &det_vec(vh, s + 6, 0.05),
        );
        tb.bf16(
            format!("{bp}.norm2.weight"),
            vec![vh],
            &det_vec(vh, s + 7, 0.1)
                .into_iter()
                .map(|v| 1.0 + v)
                .collect::<Vec<_>>(),
        );
        tb.bf16(
            format!("{bp}.norm2.bias"),
            vec![vh],
            &det_vec(vh, s + 8, 0.05),
        );
        tb.bf16(
            format!("{bp}.mlp.linear_fc1.weight"),
            vec![vi, vh],
            &det_vec(vi * vh, s + 9, 0.08),
        );
        tb.bf16(
            format!("{bp}.mlp.linear_fc1.bias"),
            vec![vi],
            &det_vec(vi, s + 10, 0.05),
        );
        tb.bf16(
            format!("{bp}.mlp.linear_fc2.weight"),
            vec![vh, vi],
            &det_vec(vh * vi, s + 11, 0.08),
        );
        tb.bf16(
            format!("{bp}.mlp.linear_fc2.bias"),
            vec![vh],
            &det_vec(vh, s + 12, 0.05),
        );
    }
    tb.bf16(
        format!("{vp}merger.norm.weight"),
        vec![vh],
        &det_vec(vh, 9501, 0.1)
            .into_iter()
            .map(|v| 1.0 + v)
            .collect::<Vec<_>>(),
    );
    tb.bf16(
        format!("{vp}merger.norm.bias"),
        vec![vh],
        &det_vec(vh, 9502, 0.05),
    );
    tb.bf16(
        format!("{vp}merger.linear_fc1.weight"),
        vec![merger_w, merger_w],
        &det_vec(merger_w * merger_w, 9503, 0.06),
    );
    tb.bf16(
        format!("{vp}merger.linear_fc1.bias"),
        vec![merger_w],
        &det_vec(merger_w, 9504, 0.05),
    );
    tb.bf16(
        format!("{vp}merger.linear_fc2.weight"),
        vec![h, merger_w],
        &det_vec(h * merger_w, 9505, 0.06),
    );
    tb.bf16(
        format!("{vp}merger.linear_fc2.bias"),
        vec![h],
        &det_vec(h, 9506, 0.05),
    );

    tb.write(&dir.path().join("model.safetensors"));

    let head_cfg = JointHeadConfig {
        hidden_size: h,
        width: 64,
        routing_layers: 2,
        layers: 2,
        heads: 4,
        feedforward: 128,
    };
    write_synthetic_joint_head(dir.path(), &head_cfg, 20261219);
    dir
}

#[test]
fn qwen4_clef_4track_prefix_cache_coherence_eviction_and_ssd_cold_tier() {
    let model_dir = build_synthetic_qwen4_clef_dir("q4-coherence");
    assert!(is_clef_directory(model_dir.path()));
    assert!(engine::is_qwen4_directory(model_dir.path()));

    // Invalid page_size (not a multiple of indexer_compress_ratio = 4) must be refused at open.
    let mut bad_prefix = default_prefix_config(None);
    bad_prefix.page_size = 6;
    assert!(
        ClefEngine::open(
            model_dir.path(),
            clef_engine_config(4096, Some(bad_prefix), 8)
        )
        .is_err(),
        "qwen4 ClefEngine must refuse page_size not divisible by indexer_compress_ratio"
    );

    let cold_engine = ClefEngine::open(model_dir.path(), clef_engine_config(4096, None, 8))
        .expect("open cold Qwen4 ClefEngine");
    let cached_engine = ClefEngine::open(
        model_dir.path(),
        clef_engine_config(4096, Some(default_prefix_config(None)), 8),
    )
    .expect("open cached Qwen4 ClefEngine");

    let shared_state = long_state_text("q4alpha", 36);
    let req_q1 = DecisionRequest {
        model: "clef-2-test".to_string(),
        state: shared_state.clone(),
        questions: sample_questions("q1"),
        assets: Vec::new(),
        images: Vec::new(),
        max_length: None,
        max_state_tokens: None,
    };
    let req_q2 = DecisionRequest {
        model: "clef-2-test".to_string(),
        state: shared_state,
        questions: sample_questions("q2"),
        assets: Vec::new(),
        images: Vec::new(),
        max_length: None,
        max_state_tokens: None,
    };
    let no_cancel = Arc::new(AtomicBool::new(false));

    // 1. Cold baseline vs first run on cached engine.
    let cold_q1 = cold_engine
        .decide(req_q1.clone(), Arc::clone(&no_cancel))
        .expect("cold q4 q1");
    let cold_q2 = cold_engine
        .decide(req_q2.clone(), Arc::clone(&no_cancel))
        .expect("cold q4 q2");
    assert_eq!(cold_q1.output_tokens, 0);
    assert!(cold_q1.schema_offset >= 128);

    let warm_q1 = cached_engine
        .decide(req_q1, Arc::clone(&no_cancel))
        .expect("warm q4 q1");
    let expected_depth = warm_q1.reuse.stored;
    assert!(!warm_q1.reuse.hit);
    assert!(
        expected_depth >= 128
            && expected_depth <= cold_q1.schema_offset
            && expected_depth.is_multiple_of(64)
            && cold_q1.schema_offset - expected_depth < 128,
        "expected hardware-aligned stored depth near schema_offset={}, got {expected_depth}",
        cold_q1.schema_offset
    );
    let diff_first = max_abs_logit_diff(&cold_q1.logits, &warm_q1.logits);
    assert!(
        diff_first <= 1e-4,
        "qwen4 first-store logit diff {diff_first:.6e} > 1e-4"
    );

    // 2. Shared-state 4-track cache hit on distinct schema (`req_q2`).
    let cached_q2 = cached_engine
        .decide(req_q2.clone(), Arc::clone(&no_cancel))
        .expect("cached q4 q2");
    assert!(cached_q2.reuse.hit, "expected 4-track hit on shared state");
    assert_eq!(cached_q2.reuse.restored, expected_depth);
    let diff_hit = max_abs_logit_diff(&cold_q2.logits, &cached_q2.logits);
    assert!(
        diff_hit <= 1e-4,
        "qwen4 4-track cached replay logit diff {diff_hit:.6e} > 1e-4"
    );
    eprintln!("qwen4_clef_4track_hit: depth={expected_depth}, max_abs_logit_diff={diff_hit:.6e}");

    // 3. Forced `MemoryPageStore` eviction while Tracks 1-3 remain hot:
    //    must clamp to 0 (do NOT restore Qwen4Session), match cold <= 1e-4, and repopulate.
    cached_engine.clear_memory_prefix_cache();
    let after_evict = cached_engine
        .decide(req_q2.clone(), Arc::clone(&no_cancel))
        .expect("q4 after memory eviction");
    assert!(!after_evict.reuse.hit);
    assert_eq!(after_evict.reuse.restored, 0);
    let diff_evict = max_abs_logit_diff(&cold_q2.logits, &after_evict.logits);
    assert!(
        diff_evict <= 1e-4,
        "qwen4 post-memory-eviction logit diff {diff_evict:.6e} > 1e-4"
    );

    let repopulated = cached_engine
        .decide(req_q2, Arc::clone(&no_cancel))
        .expect("q4 repopulated hit");
    assert!(repopulated.reuse.hit);
    assert_eq!(repopulated.reuse.restored, expected_depth);
    let diff_repop = max_abs_logit_diff(&cold_q2.logits, &repopulated.logits);
    assert!(
        diff_repop <= 1e-4,
        "qwen4 repopulated hit logit diff {diff_repop:.6e} > 1e-4"
    );

    // 3b. Partial-prefix interior `system_prompt_depth` checkpoint replay (aligned to 64
    //     so remaining prefix > 64 avoids RawBf16Act / GDN WY regime crossover).
    let req_divergent = DecisionRequest {
        model: "clef-2-test".to_string(),
        state: long_state_text("completely_different_state", 30),
        questions: sample_questions("div"),
        assets: Vec::new(),
        images: Vec::new(),
        max_length: None,
        max_state_tokens: None,
    };
    let cold_div = cold_engine
        .decide(req_divergent.clone(), Arc::clone(&no_cancel))
        .expect("cold q4 divergent");
    let partial_hit = cached_engine
        .decide(req_divergent, Arc::clone(&no_cancel))
        .expect("cached q4 interior system prompt hit");
    assert!(
        partial_hit.reuse.hit
            && partial_hit.reuse.restored > 0
            && partial_hit.reuse.restored < expected_depth
            && partial_hit.reuse.restored.is_multiple_of(64),
        "expected 64-aligned interior system_prompt_depth hit (restored={}, full={expected_depth})",
        partial_hit.reuse.restored
    );
    let diff_partial = max_abs_logit_diff(&cold_div.logits, &partial_hit.logits);
    assert!(
        diff_partial <= 1e-4,
        "qwen4 interior partial-prefix replay logit diff {diff_partial:.6e} > 1e-4"
    );
    eprintln!(
        "qwen4_clef_partial_hit: restored={}, full={expected_depth}, max_abs_logit_diff={diff_partial:.6e}",
        partial_hit.reuse.restored
    );

    // 4. SSD ColdTier restart without hot `memory`: cold dir survives shutdown/reopen.
    let cold_dir = TempDir::new("q4-cold-tier");
    let cold_state = long_state_text("q4coldssd", 44);
    let req_cold_ssd = DecisionRequest {
        model: "clef-2-test".to_string(),
        state: cold_state,
        questions: sample_questions("ssd"),
        assets: Vec::new(),
        images: Vec::new(),
        max_length: None,
        max_state_tokens: None,
    };
    let cold_ref_ssd = cold_engine
        .decide(req_cold_ssd.clone(), Arc::clone(&no_cancel))
        .expect("q4 cold ssd ref");

    let ssd_engine_1 = ClefEngine::open_with_options(
        model_dir.path(),
        clef_engine_config(
            4096,
            Some(default_prefix_config(Some(cold_dir.path().to_path_buf()))),
            8,
        ),
        EngineOpenOptions::default(),
    )
    .expect("open q4 ssd engine 1");
    let ssd_first = ssd_engine_1
        .decide(req_cold_ssd.clone(), Arc::clone(&no_cancel))
        .expect("q4 ssd engine 1 first");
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
    .expect("open q4 ssd engine 2");
    let ssd_after_restart = ssd_engine_2
        .decide(req_cold_ssd.clone(), Arc::clone(&no_cancel))
        .expect("q4 ssd engine 2 restart");
    assert_eq!(
        ssd_after_restart.reuse.restored, 0,
        "empty hot MemoryPageStore after restart must prevent uncoupled Qwen4Session restore"
    );
    assert!(max_abs_logit_diff(&cold_ref_ssd.logits, &ssd_after_restart.logits) <= 1e-4);

    let ssd_warm = ssd_engine_2
        .decide(req_cold_ssd, Arc::clone(&no_cancel))
        .expect("q4 ssd engine 2 warm");
    assert!(ssd_warm.reuse.hit);
    assert!(max_abs_logit_diff(&cold_ref_ssd.logits, &ssd_warm.logits) <= 1e-4);

    ssd_engine_2.shutdown();
    cached_engine.shutdown();
    cold_engine.shutdown();
}

#[test]
fn qwen4_clef_distinct_prefix_images_never_collide_and_hit_own_salted_namespace() {
    let model_dir = build_synthetic_qwen4_clef_dir("q4-vis-salt");
    let cold_engine = ClefEngine::open(model_dir.path(), clef_engine_config(4096, None, 8))
        .expect("open cold Qwen4 ClefEngine");
    let cached_engine = ClefEngine::open(
        model_dir.path(),
        clef_engine_config(4096, Some(default_prefix_config(None)), 8),
    )
    .expect("open cached Qwen4 ClefEngine");

    let img_a = make_rgb_png(32, 32, 20, 40, 220);
    let img_b = make_rgb_png(32, 32, 230, 180, 15);
    let shared_state = long_state_text("visstate", 24);
    let no_cancel = Arc::new(AtomicBool::new(false));

    let req_a_q1 = DecisionRequest {
        model: "clef-2-vis".to_string(),
        state: shared_state.clone(),
        questions: sample_questions("va1"),
        assets: Vec::new(),
        images: vec![img_a.clone()],
        max_length: None,
        max_state_tokens: None,
    };
    let req_b_q1 = DecisionRequest {
        model: "clef-2-vis".to_string(),
        state: shared_state.clone(),
        questions: sample_questions("va1"),
        assets: Vec::new(),
        images: vec![img_b],
        max_length: None,
        max_state_tokens: None,
    };
    let req_a_q2 = DecisionRequest {
        model: "clef-2-vis".to_string(),
        state: shared_state,
        questions: sample_questions("va2"),
        assets: Vec::new(),
        images: vec![img_a],
        max_length: None,
        max_state_tokens: None,
    };

    let cold_a_q1 = cold_engine
        .decide(req_a_q1.clone(), Arc::clone(&no_cancel))
        .expect("cold img A q1");
    let cold_b_q1 = cold_engine
        .decide(req_b_q1.clone(), Arc::clone(&no_cancel))
        .expect("cold img B q1");
    let cold_a_q2 = cold_engine
        .decide(req_a_q2.clone(), Arc::clone(&no_cancel))
        .expect("cold img A q2");

    // Distinct prefix images of identical dimensions must produce distinct logits.
    let diff_ab = max_abs_logit_diff(&cold_a_q1.logits, &cold_b_q1.logits);
    assert!(
        diff_ab > 1e-5,
        "distinct prefix images must produce distinct logits (got diff {diff_ab:.6e})"
    );

    // Warm Image A, then send Image B (identical `input_ids[..schema_offset]`!):
    // Image B MUST miss Image A's namespace and match cold Image B <= 1e-4!
    let cached_a_q1 = cached_engine
        .decide(req_a_q1, Arc::clone(&no_cancel))
        .expect("cached img A q1");
    assert!(!cached_a_q1.reuse.hit);
    assert!(max_abs_logit_diff(&cold_a_q1.logits, &cached_a_q1.logits) <= 1e-4);

    let cached_b_q1 = cached_engine
        .decide(req_b_q1, Arc::clone(&no_cancel))
        .expect("cached img B q1");
    assert!(
        !cached_b_q1.reuse.hit,
        "distinct same-size prefix image MUST NOT collide with Image A's cached prefix"
    );
    let diff_b = max_abs_logit_diff(&cold_b_q1.logits, &cached_b_q1.logits);
    assert!(
        diff_b <= 1e-4,
        "Image B cached engine diff vs cold {diff_b:.6e} > 1e-4"
    );

    // Image A with a new question set hits Image A's visual-salted prefix cache cleanly!
    let cached_a_q2 = cached_engine
        .decide(req_a_q2, Arc::clone(&no_cancel))
        .expect("cached img A q2");
    assert!(
        cached_a_q2.reuse.hit,
        "Image A must hit its own salted prefix"
    );
    let diff_a2 = max_abs_logit_diff(&cold_a_q2.logits, &cached_a_q2.logits);
    assert!(
        diff_a2 <= 1e-4,
        "Image A warm multimodal replay diff {diff_a2:.6e} > 1e-4"
    );
    eprintln!("qwen4_clef_visual_salt: img_ab_diff={diff_ab:.6e}, warm_a2_diff={diff_a2:.6e}");

    cached_engine.shutdown();
    cold_engine.shutdown();
}

#[test]
fn qwen4_clef_max_images_32_and_clamped_max_length_max_state_tokens() {
    let model_dir = build_synthetic_qwen4_clef_dir("q4-max-imgs");
    let no_cancel = Arc::new(AtomicBool::new(false));

    // 1. Default max_images=16 refuses 17 images cleanly before GPU execution.
    let default_engine = ClefEngine::open(model_dir.path(), clef_engine_config(4096, None, 4))
        .expect("open default max_images=16 Qwen4 ClefEngine");
    let img_17: Vec<Vec<u8>> = (0..17u8)
        .map(|i| make_rgb_png(32, 32, i * 11, i * 7, 100))
        .collect();
    let refused_17 = default_engine.decide(
        DecisionRequest {
            model: "clef-2-img17".to_string(),
            state: Value::String("inspect 17 images".to_string()),
            questions: sample_questions("img17"),
            assets: Vec::new(),
            images: img_17,
            max_length: None,
            max_state_tokens: None,
        },
        Arc::clone(&no_cancel),
    );
    assert!(
        matches!(
            refused_17,
            Err(DecisionFailure::Request(GenerationError::InvalidRequest(_)))
        ),
        "default max_images=16 must reject 17 images, got {refused_17:?}"
    );
    default_engine.shutdown();

    // 2. Raised max_images=32 admits 32 images in one Qwen4 Clef forward pass.
    let mut cfg_32 = clef_engine_config(4096, None, 4);
    cfg_32.max_images = 32;
    let engine_32 =
        ClefEngine::open(model_dir.path(), cfg_32).expect("open max_images=32 Qwen4 ClefEngine");

    let imgs_32: Vec<Vec<u8>> = (0..32u8)
        .map(|i| make_rgb_png(32, 32, i.wrapping_mul(7), i.wrapping_mul(13), 80))
        .collect();
    let resp_32 = engine_32
        .decide(
            DecisionRequest {
                model: "clef-2-img32".to_string(),
                state: Value::String("inspect 32 images".to_string()),
                questions: sample_questions("img32"),
                assets: Vec::new(),
                images: imgs_32,
                max_length: None,
                max_state_tokens: None,
            },
            Arc::clone(&no_cancel),
        )
        .expect("max_images=32 engine must admit 32 images");
    assert_eq!(resp_32.answers.len(), 3);
    assert_eq!(resp_32.output_tokens, 0);

    // 3. Clamped `max_length` and `max_state_tokens` truncation.
    let long_state = long_state_text("truncate", 40);
    let uncapped = engine_32
        .decide(
            DecisionRequest {
                model: "clef-2-trunc".to_string(),
                state: long_state.clone(),
                questions: sample_questions("tr"),
                assets: Vec::new(),
                images: Vec::new(),
                max_length: None,
                max_state_tokens: None,
            },
            Arc::clone(&no_cancel),
        )
        .expect("uncapped");
    let state_capped = engine_32
        .decide(
            DecisionRequest {
                model: "clef-2-trunc".to_string(),
                state: long_state.clone(),
                questions: sample_questions("tr"),
                assets: Vec::new(),
                images: Vec::new(),
                max_length: None,
                max_state_tokens: Some(48),
            },
            Arc::clone(&no_cancel),
        )
        .expect("max_state_tokens=48");
    assert!(
        state_capped.input_tokens < uncapped.input_tokens,
        "max_state_tokens=48 must truncate state ({} < {})",
        state_capped.input_tokens,
        uncapped.input_tokens
    );

    let len_capped = engine_32
        .decide(
            DecisionRequest {
                model: "clef-2-trunc".to_string(),
                state: long_state.clone(),
                questions: sample_questions("tr"),
                assets: Vec::new(),
                images: Vec::new(),
                max_length: Some(uncapped.input_tokens - 64),
                max_state_tokens: None,
            },
            Arc::clone(&no_cancel),
        )
        .expect("clamped max_length");
    assert!(len_capped.input_tokens <= uncapped.input_tokens - 64);

    // Caller `max_length` > server context clamps cleanly to server context.
    let over_context = engine_32
        .decide(
            DecisionRequest {
                model: "clef-2-trunc".to_string(),
                state: long_state.clone(),
                questions: sample_questions("tr"),
                assets: Vec::new(),
                images: Vec::new(),
                max_length: Some(999_999),
                max_state_tokens: None,
            },
            Arc::clone(&no_cancel),
        )
        .expect("max_length above server context clamps cleanly");
    assert_eq!(over_context.input_tokens, uncapped.input_tokens);

    // `max_length = Some(0)` is rejected cleanly.
    let zero_len = engine_32.decide(
        DecisionRequest {
            model: "clef-2-trunc".to_string(),
            state: long_state,
            questions: sample_questions("tr"),
            assets: Vec::new(),
            images: Vec::new(),
            max_length: Some(0),
            max_state_tokens: None,
        },
        Arc::clone(&no_cancel),
    );
    assert!(matches!(
        zero_len,
        Err(DecisionFailure::Request(GenerationError::InvalidRequest(_)))
    ));

    engine_32.shutdown();
}

#[test]
fn qwen4_clef_c8_burst_and_mid_chunk_cancellation_zero_qsa_leaks() {
    let model_dir = build_synthetic_qwen4_clef_dir("q4-burst-cancel");

    let no_cache_engine = ClefEngine::open(model_dir.path(), clef_engine_config(4096, None, 16))
        .expect("open no-cache Qwen4 ClefEngine");
    assert_eq!(no_cache_engine.kv_used_pages(), 0);

    // T > 2048 so Qwen4 exercises multi-chunk prefill (`QWEN4_PREFILL_CHUNK_TOKENS = 2048`)
    // and cross-chunk PLE read-ahead + cancellation cleanup!
    let state_a = long_state_text("q4cohortA", 42);
    let state_b = long_state_text("q4cohortB", 26);

    let ref_a_1 = no_cache_engine
        .decide(
            DecisionRequest {
                model: "clef-2-burst".to_string(),
                state: state_a.clone(),
                questions: sample_questions("a1"),
                assets: Vec::new(),
                images: Vec::new(),
                max_length: None,
                max_state_tokens: None,
            },
            Arc::new(AtomicBool::new(false)),
        )
        .expect("q4 ref a1");
    assert!(
        ref_a_1.input_tokens > 2048,
        "expected multi-chunk Qwen4 prompt > 2048 tokens, got {}",
        ref_a_1.input_tokens
    );
    assert_eq!(
        no_cache_engine.kv_used_pages(),
        0,
        "Qwen4 ClefEngine must release all QSA KV pages after completion"
    );

    let ref_b_1 = no_cache_engine
        .decide(
            DecisionRequest {
                model: "clef-2-burst".to_string(),
                state: state_b.clone(),
                questions: sample_questions("b1"),
                assets: Vec::new(),
                images: Vec::new(),
                max_length: None,
                max_state_tokens: None,
            },
            Arc::new(AtomicBool::new(false)),
        )
        .expect("q4 ref b1");
    assert_eq!(no_cache_engine.kv_used_pages(), 0);

    // Pre-cancelled request -> Cancelled + 0 leaked QSA pages.
    let pre_res = no_cache_engine.decide(
        DecisionRequest {
            model: "clef-2-burst".to_string(),
            state: state_a.clone(),
            questions: sample_questions("precancel"),
            assets: Vec::new(),
            images: Vec::new(),
            max_length: None,
            max_state_tokens: None,
        },
        Arc::new(AtomicBool::new(true)),
    );
    assert!(matches!(
        pre_res,
        Err(DecisionFailure::Request(GenerationError::Cancelled))
    ));
    assert_eq!(no_cache_engine.kv_used_pages(), 0);

    // Mid-chunk cancellation across > 2048 chunks -> 0 leaked QSA pages.
    let mid_cancel = Arc::new(AtomicBool::new(false));
    let mid_cancel_trigger = Arc::clone(&mid_cancel);
    let eng_for_cancel = no_cache_engine.clone();
    let state_for_cancel = state_a.clone();
    let cancel_thread = thread::spawn(move || {
        eng_for_cancel.decide(
            DecisionRequest {
                model: "clef-2-burst".to_string(),
                state: state_for_cancel,
                questions: sample_questions("midcancel"),
                assets: Vec::new(),
                images: Vec::new(),
                max_length: None,
                max_state_tokens: None,
            },
            mid_cancel,
        )
    });
    thread::sleep(Duration::from_millis(1));
    mid_cancel_trigger.store(true, Ordering::Release);
    let mid_res = cancel_thread.join().expect("mid-cancel thread joined");
    match mid_res {
        Ok(_) | Err(DecisionFailure::Request(GenerationError::Cancelled)) => {}
        Err(other) => panic!("unexpected error during Qwen4 mid-chunk cancel: {other}"),
    }
    assert_eq!(
        no_cache_engine.kv_used_pages(),
        0,
        "mid-chunk cancellation must leak ZERO QSA KV pages"
    );

    // Concurrent `c = 8` mixed-cohort burst on cached Qwen4 ClefEngine (6 live + 2 cancelled).
    let cached_engine = ClefEngine::open(
        model_dir.path(),
        clef_engine_config(4096, Some(default_prefix_config(None)), 16),
    )
    .expect("open cached Qwen4 ClefEngine");

    let mut handles = Vec::with_capacity(8);
    for idx in 0..8usize {
        let eng = cached_engine.clone();
        let is_cancel = idx == 3 || idx == 6;
        let is_cohort_a = idx % 2 == 0;
        let req = DecisionRequest {
            model: "clef-2-burst".to_string(),
            state: if is_cohort_a {
                state_a.clone()
            } else {
                state_b.clone()
            },
            questions: sample_questions(if is_cohort_a { "a1" } else { "b1" }),
            assets: Vec::new(),
            images: Vec::new(),
            max_length: None,
            max_state_tokens: None,
        };
        let cancel = Arc::new(AtomicBool::new(false));
        let cancel_flip = Arc::clone(&cancel);
        if is_cancel {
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
                Err(other) => panic!("cancelled slot {idx} unexpected error: {other}"),
            }
        } else {
            let resp = res.unwrap_or_else(|e| panic!("live slot {idx} failed: {e}"));
            let expected = if is_cohort_a { &ref_a_1 } else { &ref_b_1 };
            let diff = max_abs_logit_diff(&expected.logits, &resp.logits);
            max_burst_diff = max_burst_diff.max(diff);
            assert!(
                diff <= 1e-4,
                "live slot {idx} Qwen4 burst logit diff {diff:.6e} > 1e-4"
            );
            if resp.reuse.hit {
                live_hits += 1;
            }
        }
    }
    assert!(
        live_hits >= 4,
        "expected >= 4 shared-state 4-track hits across Qwen4 c=8 burst, got {live_hits}"
    );
    assert_eq!(
        cached_engine.kv_used_pages(),
        0,
        "cached Qwen4 ClefEngine must leak ZERO QSA KV pages after c=8 burst"
    );
    eprintln!(
        "qwen4_clef_c8_burst: live_hits={live_hits}/6, max_burst_logit_diff={max_burst_diff:.6e}"
    );

    cached_engine.shutdown();
    no_cache_engine.shutdown();
}

#[test]
fn qwen4_clef_coalesced_tail_and_split_fallback_parity() {
    let model_dir = build_synthetic_qwen4_clef_dir("q4-coalesce-parity");
    let no_cancel = Arc::new(AtomicBool::new(false));

    // Cold engine (`DEFAULT_QWEN4_CLEF_PAGE_SIZE = 64`), page_size=64 cached engine,
    // and explicit page_size=32 cached engine (backward-compatible split fallback).
    let cold_engine = ClefEngine::open(model_dir.path(), clef_engine_config(4096, None, 4))
        .expect("open cold Qwen4 ClefEngine");
    let mut cfg_p64 = default_prefix_config(None);
    cfg_p64.page_size = 64;
    let cached_p64 = ClefEngine::open(model_dir.path(), clef_engine_config(4096, Some(cfg_p64), 4))
        .expect("open page_size=64 cached Qwen4 ClefEngine");
    let cached_p32 = ClefEngine::open(
        model_dir.path(),
        clef_engine_config(4096, Some(default_prefix_config(None)), 4),
    )
    .expect("open page_size=32 cached Qwen4 ClefEngine");

    let shared_state = long_state_text("coalescestate", 28);

    // 1. Coalesced regime: large schema (`tail_rows >= 160`, `page_size = 64`, `tail_start_row % 64 == 0`).
    let mut large_questions_a = Vec::new();
    let mut large_questions_b = Vec::new();
    for idx in 0..4 {
        large_questions_a.push((
            format!("qa_{idx}"),
            QuestionSpec::Choice {
                instructions: Some(json!(format!(
                    "Classify incident dimension {idx} with detailed routing rationale."
                ))),
                criteria: vec![
                    ("alpha".to_string(), json!("Route to alpha responder")),
                    ("beta".to_string(), json!("Route to beta responder")),
                    ("gamma".to_string(), json!("Route to gamma responder")),
                ],
            },
        ));
        large_questions_b.push((
            format!("qb_{idx}"),
            QuestionSpec::Choice {
                instructions: Some(json!(format!(
                    "Evaluate escalation tier {idx} for this incident state."
                ))),
                criteria: vec![
                    ("low".to_string(), json!("Low priority queue")),
                    ("med".to_string(), json!("Standard SLA queue")),
                    ("high".to_string(), json!("Immediate page")),
                ],
            },
        ));
    }

    let req_coal_a = DecisionRequest {
        model: "clef-2-coal".to_string(),
        state: shared_state.clone(),
        questions: large_questions_a,
        assets: Vec::new(),
        images: Vec::new(),
        max_length: None,
        max_state_tokens: None,
    };
    let req_coal_b = DecisionRequest {
        model: "clef-2-coal".to_string(),
        state: shared_state.clone(),
        questions: large_questions_b,
        assets: Vec::new(),
        images: Vec::new(),
        max_length: None,
        max_state_tokens: None,
    };

    let cold_a = cold_engine
        .decide(req_coal_a.clone(), Arc::clone(&no_cancel))
        .expect("cold coalesced a");
    let cold_b = cold_engine
        .decide(req_coal_b.clone(), Arc::clone(&no_cancel))
        .expect("cold coalesced b");
    let expected_depth_64 = (cold_a.schema_offset / 64) * 64;
    let tail_rows_a = cold_a.input_tokens - expected_depth_64;
    assert!(
        expected_depth_64 >= 128 && tail_rows_a >= 160,
        "expected coalesced geometry depth={expected_depth_64} >= 128, tail_rows={tail_rows_a} >= 160"
    );

    let first_p64_a = cached_p64
        .decide(req_coal_a, Arc::clone(&no_cancel))
        .expect("first p64 coalesced a");
    assert!(!first_p64_a.reuse.hit);
    let stored_depth = first_p64_a.reuse.stored;
    assert!(
        stored_depth >= 128
            && stored_depth <= expected_depth_64
            && stored_depth.is_multiple_of(64)
            && cold_a.schema_offset - stored_depth < 128,
        "expected hardware-aligned stored depth near {}, got {stored_depth}",
        cold_a.schema_offset
    );
    let diff_first_p64 = max_abs_logit_diff(&cold_a.logits, &first_p64_a.logits);
    assert!(
        diff_first_p64 <= 1e-4,
        "coalesced first-store diff vs cold {diff_first_p64:.6e} > 1e-4"
    );

    let warm_p64_b = cached_p64
        .decide(req_coal_b, Arc::clone(&no_cancel))
        .expect("warm p64 coalesced b");
    assert!(warm_p64_b.reuse.hit);
    assert_eq!(warm_p64_b.reuse.restored, stored_depth);
    let diff_warm_p64 = max_abs_logit_diff(&cold_b.logits, &warm_p64_b.logits);
    assert!(
        diff_warm_p64 <= 1e-4,
        "coalesced warm 4-track replay diff vs cold {diff_warm_p64:.6e} > 1e-4"
    );

    // 2. Split-fallback regime A: `page_size = 64` with `total_seq_len > 2048`
    //    and `tail_start_row <= 2048` (`rem_total > QWEN4_PREFILL_CHUNK_TOKENS`),
    //    forcing split Phase A + Phase B execution while preserving <= 1e-4 parity.
    let long_split_state = long_state_text("splitfallback2048", 38);
    let req_split_a = DecisionRequest {
        model: "clef-2-split".to_string(),
        state: long_split_state.clone(),
        questions: sample_questions("sp1"),
        assets: Vec::new(),
        images: Vec::new(),
        max_length: None,
        max_state_tokens: None,
    };
    let req_split_b = DecisionRequest {
        model: "clef-2-split".to_string(),
        state: long_split_state,
        questions: sample_questions("sp2"),
        assets: Vec::new(),
        images: Vec::new(),
        max_length: None,
        max_state_tokens: None,
    };
    let cold_split_a = cold_engine
        .decide(req_split_a.clone(), Arc::clone(&no_cancel))
        .expect("cold split a");
    let cold_split_b = cold_engine
        .decide(req_split_b.clone(), Arc::clone(&no_cancel))
        .expect("cold split b");
    assert!(
        cold_split_a.input_tokens > 2048,
        "expected > 2048 tokens for split-fallback test, got {}",
        cold_split_a.input_tokens
    );

    let p64_split_first = cached_p64
        .decide(req_split_a, Arc::clone(&no_cancel))
        .expect("p64 split first");
    let expected_split_depth = p64_split_first.reuse.stored;
    assert!(
        expected_split_depth >= 128
            && expected_split_depth <= cold_split_a.schema_offset
            && expected_split_depth.is_multiple_of(64)
            && cold_split_a.schema_offset - expected_split_depth < 128,
        "expected hardware-aligned split depth near {}, got {expected_split_depth}",
        cold_split_a.schema_offset
    );
    assert!(
        p64_split_first.reuse.restored < expected_split_depth,
        "first >2048 request should not have a full prefix hit (restored={}, expected={expected_split_depth})",
        p64_split_first.reuse.restored
    );
    assert!(
        max_abs_logit_diff(&cold_split_a.logits, &p64_split_first.logits) <= 1e-4,
        "page_size=64 >2048 split-fallback first diff > 1e-4"
    );
    let p64_split_warm = cached_p64
        .decide(req_split_b, Arc::clone(&no_cancel))
        .expect("p64 split warm");
    assert!(p64_split_warm.reuse.hit);
    assert_eq!(p64_split_warm.reuse.restored, expected_split_depth);
    assert!(
        max_abs_logit_diff(&cold_split_b.logits, &p64_split_warm.logits) <= 1e-4,
        "page_size=64 >2048 split-fallback warm diff > 1e-4"
    );

    // 3. Explicit `page_size = 32` config remains accepted and coherent with `--no-prefix-cache`.
    let p32_state = Value::String("y".repeat(220));
    let req_p32_a = DecisionRequest {
        model: "clef-2-p32".to_string(),
        state: p32_state.clone(),
        questions: vec![(
            "a".to_string(),
            QuestionSpec::Noul {
                instructions: None,
                criteria: None,
            },
        )],
        assets: Vec::new(),
        images: Vec::new(),
        max_length: None,
        max_state_tokens: None,
    };
    let req_p32_b = DecisionRequest {
        model: "clef-2-p32".to_string(),
        state: p32_state,
        questions: vec![(
            "b".to_string(),
            QuestionSpec::Noul {
                instructions: None,
                criteria: None,
            },
        )],
        assets: Vec::new(),
        images: Vec::new(),
        max_length: None,
        max_state_tokens: None,
    };
    let cold_p32_a = cold_engine
        .decide(req_p32_a.clone(), Arc::clone(&no_cancel))
        .expect("cold p32 a");
    let cold_p32_b = cold_engine
        .decide(req_p32_b.clone(), Arc::clone(&no_cancel))
        .expect("cold p32 b");
    let p32_first = cached_p32
        .decide(req_p32_a, Arc::clone(&no_cancel))
        .expect("p32 short first");
    assert!(!p32_first.reuse.hit);
    assert!(
        p32_first.reuse.stored > 0 && p32_first.reuse.stored.is_multiple_of(64),
        "page_size=32 stored depth {} must align to hardware tile boundary",
        p32_first.reuse.stored
    );
    assert!(
        max_abs_logit_diff(&cold_p32_a.logits, &p32_first.logits) <= 1e-4,
        "page_size=32 first diff > 1e-4"
    );
    let p32_warm = cached_p32
        .decide(req_p32_b, Arc::clone(&no_cancel))
        .expect("p32 short warm");
    assert!(p32_warm.reuse.hit);
    assert_eq!(p32_warm.reuse.restored, p32_first.reuse.stored);
    assert!(
        max_abs_logit_diff(&cold_p32_b.logits, &p32_warm.logits) <= 1e-4,
        "page_size=32 warm diff > 1e-4"
    );

    cached_p32.shutdown();
    cached_p64.shutdown();
    cold_engine.shutdown();
}

#[test]
fn qwen4_clef_multi_image_batched_uncached_and_partial_cache_hit_parity() {
    let model_dir = build_synthetic_qwen4_clef_dir("q4-vit-batch-parity");
    let no_cancel = Arc::new(AtomicBool::new(false));

    let mut cfg_cold = clef_engine_config(4096, None, 4);
    cfg_cold.max_images = 16;
    let cold_engine =
        ClefEngine::open(model_dir.path(), cfg_cold).expect("open cold multi-image engine");

    let mut prefix_cfg = default_prefix_config(None);
    prefix_cfg.page_size = 64;
    let mut cfg_cached = clef_engine_config(4096, Some(prefix_cfg), 4);
    cfg_cached.max_images = 16;
    let cached_engine =
        ClefEngine::open(model_dir.path(), cfg_cached).expect("open cached multi-image engine");

    let imgs_a: Vec<Vec<u8>> = (0..8u8)
        .map(|i| {
            make_rgb_png(
                32,
                32,
                25 + i.wrapping_mul(27),
                40 + i.wrapping_mul(19),
                210 - i.wrapping_mul(21),
            )
        })
        .collect();

    // 1. Warm VisualEngineCache with images `0..4` one-by-one (single-image encoding).
    for (idx, img) in imgs_a.iter().take(4).enumerate() {
        let _ = cached_engine
            .decide(
                DecisionRequest {
                    model: "clef-2-warm-single".to_string(),
                    state: Value::String(format!("warmup single image {idx}")),
                    questions: sample_questions("w"),
                    assets: Vec::new(),
                    images: vec![img.clone()],
                    max_length: None,
                    max_state_tokens: None,
                },
                Arc::clone(&no_cancel),
            )
            .expect("single-image warmup");
    }

    // 2. Partial cache hit (`4` cached single-image views + `4` fresh batched images -> 8 images)
    //    compared against cold engine (which encodes all `8` fresh in 1 `cu_seqlens` ViT batch).
    let req_8_q1 = DecisionRequest {
        model: "clef-2-img8".to_string(),
        state: long_state_text("imgbatchstate", 18),
        questions: sample_questions("mb1"),
        assets: Vec::new(),
        images: imgs_a.clone(),
        max_length: None,
        max_state_tokens: None,
    };
    let req_8_q2 = DecisionRequest {
        model: "clef-2-img8".to_string(),
        state: long_state_text("imgbatchstate", 18),
        questions: sample_questions("mb2"),
        assets: Vec::new(),
        images: imgs_a,
        max_length: None,
        max_state_tokens: None,
    };

    let cold_8_q1 = cold_engine
        .decide(req_8_q1.clone(), Arc::clone(&no_cancel))
        .expect("cold 8-image batched");
    let cold_8_q2 = cold_engine
        .decide(req_8_q2.clone(), Arc::clone(&no_cancel))
        .expect("cold 8-image batched q2");

    let partial_hit_8_q1 = cached_engine
        .decide(req_8_q1, Arc::clone(&no_cancel))
        .expect("partial-cache-hit 8-image");
    assert!(!partial_hit_8_q1.reuse.hit);
    let diff_partial = max_abs_logit_diff(&cold_8_q1.logits, &partial_hit_8_q1.logits);
    assert!(
        diff_partial <= 1e-4,
        "partial-cache-hit vs full-batch 8-image logit diff {diff_partial:.6e} > 1e-4"
    );

    // 3. Warm 4-track prefix replay over the same 8 images (`req_8_q2`) matches cold <= 1e-4.
    let warm_8_q2 = cached_engine
        .decide(req_8_q2, Arc::clone(&no_cancel))
        .expect("warm 8-image 4-track replay");
    assert!(warm_8_q2.reuse.hit);
    let diff_warm = max_abs_logit_diff(&cold_8_q2.logits, &warm_8_q2.logits);
    assert!(
        diff_warm <= 1e-4,
        "warm 8-image 4-track replay diff {diff_warm:.6e} > 1e-4"
    );

    cached_engine.shutdown();
    cold_engine.shutdown();
}

fn assert_decision_answers_parity(
    label: &str,
    want: &[(String, DecisionAnswer)],
    got: &[(String, DecisionAnswer)],
    max_prob_abs: f64,
) {
    assert_eq!(want.len(), got.len(), "{label}: answer count mismatch");
    for ((wk, wa), (gk, ga)) in want.iter().zip(got.iter()) {
        assert_eq!(wk, gk, "{label}: question key mismatch");
        match (wa, ga) {
            (DecisionAnswer::Noul { noul: wn }, DecisionAnswer::Noul { noul: gn }) => {
                let diff = (wn - gn).abs();
                assert!(
                    diff <= max_prob_abs,
                    "{label}: Noul {wk} prob diff {diff:.6e} > {max_prob_abs:.1e} ({wn} vs {gn})"
                );
                assert_eq!(
                    *wn >= 0.5,
                    *gn >= 0.5,
                    "{label}: Noul {wk} decision flipped ({wn} vs {gn})"
                );
            }
            (
                DecisionAnswer::Choice {
                    choice: wc,
                    confidence: wconf,
                    probabilities: wp,
                },
                DecisionAnswer::Choice {
                    choice: gc,
                    confidence: gconf,
                    probabilities: gp,
                },
            ) => {
                assert_eq!(wc, gc, "{label}: Choice {wk} argmax mismatch");
                assert!(
                    (wconf - gconf).abs() <= max_prob_abs,
                    "{label}: Choice {wk} confidence diff {:.6e} > {max_prob_abs:.1e}",
                    (wconf - gconf).abs()
                );
                assert_eq!(wp.len(), gp.len());
                for ((wopt, wval), (gopt, gval)) in wp.iter().zip(gp.iter()) {
                    assert_eq!(wopt, gopt);
                    let diff = (wval - gval).abs();
                    assert!(
                        diff <= max_prob_abs,
                        "{label}: Choice {wk}/{wopt} prob diff {diff:.6e} > {max_prob_abs:.1e}"
                    );
                }
            }
            (
                DecisionAnswer::Score {
                    score: ws,
                    confidence: wconf,
                    probabilities: wp,
                    ..
                },
                DecisionAnswer::Score {
                    score: gs,
                    confidence: gconf,
                    probabilities: gp,
                    ..
                },
            ) => {
                assert!(
                    (ws - gs).abs() <= max_prob_abs * (wp.len().max(1) as f64),
                    "{label}: Score {wk} expected score diff {:.6e}",
                    (ws - gs).abs()
                );
                assert!(
                    (wconf - gconf).abs() <= max_prob_abs,
                    "{label}: Score {wk} confidence diff {:.6e} > {max_prob_abs:.1e}",
                    (wconf - gconf).abs()
                );
                assert_eq!(wp.len(), gp.len());
                for ((wopt, wval), (gopt, gval)) in wp.iter().zip(gp.iter()) {
                    assert_eq!(wopt, gopt);
                    let diff = (wval - gval).abs();
                    assert!(
                        diff <= max_prob_abs,
                        "{label}: Score {wk}/{wopt} prob diff {diff:.6e} > {max_prob_abs:.1e}"
                    );
                }
            }
            (w, g) => panic!("{label}: answer variant mismatch for {wk}: {w:?} vs {g:?}"),
        }
    }
}

#[test]
fn qwen4_clef_streamed_auto_and_capped_decision_multimodal_prefix_cache_and_hotset_v2_parity() {
    let model_dir = build_synthetic_qwen4_clef_dir("q4-streamed-parity");
    let cold_root = TempDir::new("q4-streamed-cold");
    let no_cancel = Arc::new(AtomicBool::new(false));

    // Compute tight routed-expert byte cap (~50% of routed experts) from weights.
    let weights =
        qwen4::Qwen4Weights::open(model_dir.path()).expect("open synthetic qwen4 weights");
    let total_routed_bytes = weights
        .routed_expert_weight_bytes()
        .expect("routed expert weight bytes");
    let tight_cap = (total_routed_bytes / 2).max(1);
    drop(weights);

    let make_prefix_cfg = |cold: Option<PathBuf>, salt: &str| {
        let mut p = default_prefix_config(cold);
        p.page_size = 64;
        p.salt = salt.to_string();
        p
    };

    let mut cfg_force = clef_engine_config(
        4096,
        Some(make_prefix_cfg(
            Some(cold_root.path().to_path_buf()),
            "force",
        )),
        4,
    );
    cfg_force.max_images = 16;
    let force_engine = ClefEngine::open_with_options(
        model_dir.path(),
        cfg_force,
        EngineOpenOptions::default().with_expert_residency(ExpertResidencyPolicy::ForceResident),
    )
    .expect("open ForceResident Clef-2 engine");

    let mut cfg_auto = clef_engine_config(
        4096,
        Some(make_prefix_cfg(
            Some(cold_root.path().to_path_buf()),
            "auto",
        )),
        4,
    );
    cfg_auto.max_images = 16;
    let auto_engine = ClefEngine::open_with_options(
        model_dir.path(),
        cfg_auto,
        EngineOpenOptions::default()
            .with_expert_residency(ExpertResidencyPolicy::Auto)
            .with_auto_expert_pool_cap_bytes(Some(tight_cap)),
    )
    .expect("open Auto-capped Clef-2 engine");

    let mut cfg_capped = clef_engine_config(4096, Some(make_prefix_cfg(None, "capped")), 4);
    cfg_capped.max_images = 16;
    let capped_engine = ClefEngine::open_with_options(
        model_dir.path(),
        cfg_capped,
        EngineOpenOptions::default()
            .with_expert_residency(ExpertResidencyPolicy::CappedBytes(tight_cap)),
    )
    .expect("open CappedBytes Clef-2 engine");

    // Reported post-open GPU footprint must reflect bounded streamed pools accurately.
    let force_uma = force_engine.planned_uma_bytes().expect("force planned UMA");
    let auto_uma = auto_engine.planned_uma_bytes().expect("auto planned UMA");
    let capped_uma = capped_engine
        .planned_uma_bytes()
        .expect("capped planned UMA");
    assert!(force_uma > 0 && auto_uma > 0 && capped_uma > 0);
    assert!(
        capped_uma < force_uma,
        "CappedBytes planned_uma_bytes ({capped_uma}) must be smaller than ForceResident ({force_uma})"
    );

    let imgs = vec![
        make_rgb_png(32, 32, 30, 120, 210),
        make_rgb_png(32, 32, 200, 75, 40),
    ];
    let req_cold = DecisionRequest {
        model: "clef-2-streamed".to_string(),
        state: long_state_text("streamedstate", 18),
        questions: sample_questions("cold"),
        assets: Vec::new(),
        images: imgs.clone(),
        max_length: None,
        max_state_tokens: None,
    };
    let req_warm = DecisionRequest {
        model: "clef-2-streamed".to_string(),
        state: long_state_text("streamedstate", 18),
        questions: sample_questions("warm"),
        assets: Vec::new(),
        images: imgs.clone(),
        max_length: None,
        max_state_tokens: None,
    };
    let req_after_mem_evict = DecisionRequest {
        model: "clef-2-streamed".to_string(),
        state: long_state_text("streamedstate", 18),
        questions: sample_questions("evict"),
        assets: Vec::new(),
        images: imgs,
        max_length: None,
        max_state_tokens: None,
    };

    // 1. Cold multimodal `Noul` + `Choice` + `Score` parity (`ForceResident` vs `Auto` vs `CappedBytes`).
    let force_cold = force_engine
        .decide(req_cold.clone(), Arc::clone(&no_cancel))
        .expect("force cold decide");
    let auto_cold = auto_engine
        .decide(req_cold.clone(), Arc::clone(&no_cancel))
        .expect("auto cold decide");
    let capped_cold = capped_engine
        .decide(req_cold, Arc::clone(&no_cancel))
        .expect("capped cold decide");

    for (label, got) in [("auto_cold", &auto_cold), ("capped_cold", &capped_cold)] {
        let logit_diff = max_abs_logit_diff(&force_cold.logits, &got.logits);
        assert!(
            logit_diff <= 1e-4,
            "{label}: raw logit max_abs {logit_diff:.6e} > 1e-4"
        );
        assert_decision_answers_parity(label, &force_cold.answers, &got.answers, 1e-5);
    }

    // 2. Warm 3-track prefix cache reuse parity (`reuse.hit == true`).
    let force_warm = force_engine
        .decide(req_warm.clone(), Arc::clone(&no_cancel))
        .expect("force warm decide");
    let auto_warm = auto_engine
        .decide(req_warm.clone(), Arc::clone(&no_cancel))
        .expect("auto warm decide");
    let capped_warm = capped_engine
        .decide(req_warm, Arc::clone(&no_cancel))
        .expect("capped warm decide");
    assert!(force_warm.reuse.hit && auto_warm.reuse.hit && capped_warm.reuse.hit);

    for (label, got) in [("auto_warm", &auto_warm), ("capped_warm", &capped_warm)] {
        let logit_diff = max_abs_logit_diff(&force_warm.logits, &got.logits);
        assert!(
            logit_diff <= 1e-4,
            "{label}: warm raw logit max_abs {logit_diff:.6e} > 1e-4"
        );
        assert_decision_answers_parity(label, &force_warm.answers, &got.answers, 1e-5);
    }

    // 3. `MemoryPageStore` eviction fallback while `(QSA KV, GDN, PLE)` remains hot.
    force_engine.clear_memory_prefix_cache();
    auto_engine.clear_memory_prefix_cache();
    capped_engine.clear_memory_prefix_cache();

    let force_evict = force_engine
        .decide(req_after_mem_evict.clone(), Arc::clone(&no_cancel))
        .expect("force post-mem-evict");
    let auto_evict = auto_engine
        .decide(req_after_mem_evict.clone(), Arc::clone(&no_cancel))
        .expect("auto post-mem-evict");
    let capped_evict = capped_engine
        .decide(req_after_mem_evict, Arc::clone(&no_cancel))
        .expect("capped post-mem-evict");

    for (label, got) in [("auto_evict", &auto_evict), ("capped_evict", &capped_evict)] {
        let logit_diff = max_abs_logit_diff(&force_evict.logits, &got.logits);
        assert!(
            logit_diff <= 1e-4,
            "{label}: post-memory-evict raw logit max_abs {logit_diff:.6e} > 1e-4"
        );
        assert_decision_answers_parity(label, &force_evict.answers, &got.answers, 1e-5);
    }

    force_engine.shutdown();
    auto_engine.shutdown();
    capped_engine.shutdown();
}
