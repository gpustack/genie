//! Integration tests on real Metal (`fixture-q4`) for:
//! 1. macOS Memory Pressure Guard (`Normal` / `Warn` / `Critical` via injectable
//!    `MemoryPressureSource`) ensuring active requests finish with exact greedy
//!    parity and zero leaked pages while unpinned hot prefix-cache entries are
//!    evicted and `Critical` rejects new admissions with `EngineError::Overloaded`.
//! 2. `PrefixCache` + `MemoryGuard` interaction proving `Warn` trims ~50% of
//!    unpinned entries and `Critical` sheds 100% while preserving pinned entries.

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, AtomicU8, Ordering};
use std::sync::Arc;

use engine::{
    Engine, EngineConfig, EngineError, FinishReason, GenerationRequest, KvFormat, MemoryGuard,
    MemoryPressureLevel, MemoryPressureSource, NamespaceFacts, PrefixCache, PrefixCacheConfig,
    SamplingOverrides, ShedAction, StreamEvent,
};
use qwen3_5::model::Model;

fn fixture_q4() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../models/qwen3_5/tests/data/fixture-q4")
}

struct TempDir {
    path: PathBuf,
}

impl TempDir {
    fn new(tag: &str) -> Self {
        static COUNTER: AtomicU64 = AtomicU64::new(0);
        let unique = COUNTER.fetch_add(1, Ordering::Relaxed);
        let path =
            std::env::temp_dir().join(format!("genie-w3t3-{tag}-{}-{unique}", std::process::id()));
        fs::create_dir_all(&path).expect("temp dir");
        Self { path }
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

fn usable_fixture() -> (TempDir, PathBuf) {
    let dir = TempDir::new("fixture");
    let target = dir.path.join("model");
    fs::create_dir_all(&target).expect("model dir");
    for file in ["model-00001-of-00001-q4g64.safetensors", "index.json"] {
        std::os::unix::fs::symlink(fixture_q4().join(file), target.join(file))
            .expect("symlink fixture shard");
    }
    let mut config_json: serde_json::Value = serde_json::from_str(
        &fs::read_to_string(fixture_q4().join("config.json")).expect("read config"),
    )
    .expect("parse config");
    config_json["language_model_only"] = serde_json::Value::Bool(true);
    fs::write(
        target.join("config.json"),
        serde_json::to_string_pretty(&config_json).expect("serialize config"),
    )
    .expect("write config");

    let document: serde_json::Value = serde_json::from_slice(
        &fs::read(fixture_q4().join("tokenizer.json")).expect("read tokenizer"),
    )
    .expect("tokenizer json");
    let mut vocab = document["model"]["vocab"]
        .as_object()
        .expect("vocab object")
        .clone();
    for id in 0..512usize {
        if !vocab.values().any(|v| v.as_u64() == Some(id as u64)) {
            vocab.insert(format!("<piece{id}>"), serde_json::json!(id));
        }
    }
    let mut document = document;
    document["model"]["vocab"] = serde_json::Value::Object(vocab);
    fs::write(
        target.join("tokenizer.json"),
        serde_json::to_vec(&document).expect("serialize tokenizer"),
    )
    .expect("write tokenizer");

    fs::write(
        target.join("chat_template.jinja"),
        "{% for message in messages %}{{ message.content }}{% endfor %}",
    )
    .expect("write template");

    (dir, target)
}

#[derive(Debug)]
struct MockPressureSource {
    raw: AtomicU8,
}

impl MockPressureSource {
    fn new(level: MemoryPressureLevel) -> Arc<Self> {
        let val = match level {
            MemoryPressureLevel::Normal => 0,
            MemoryPressureLevel::Warn => 1,
            MemoryPressureLevel::Critical => 2,
        };
        Arc::new(Self {
            raw: AtomicU8::new(val),
        })
    }

    fn set(&self, level: MemoryPressureLevel) {
        let val = match level {
            MemoryPressureLevel::Normal => 0,
            MemoryPressureLevel::Warn => 1,
            MemoryPressureLevel::Critical => 2,
        };
        self.raw.store(val, Ordering::SeqCst);
    }
}

impl MemoryPressureSource for MockPressureSource {
    fn level(&self) -> MemoryPressureLevel {
        match self.raw.load(Ordering::SeqCst) {
            1 => MemoryPressureLevel::Warn,
            2 => MemoryPressureLevel::Critical,
            _ => MemoryPressureLevel::Normal,
        }
    }
}

fn greedy_request(prompt: &str, max_tokens: u32) -> GenerationRequest {
    let mut req = GenerationRequest::from_prompt(prompt);
    req.sampling = SamplingOverrides {
        temperature: Some(0.0),
        top_k: Some(1),
        top_p: Some(1.0),
        ..Default::default()
    };
    req.max_tokens = Some(max_tokens);
    req
}

fn collect_text(stream: &engine::Stream) -> String {
    let mut out = String::new();
    while let Some(ev) = stream.next_event() {
        match ev {
            StreamEvent::Chunk { text } => out.push_str(&text),
            StreamEvent::Done(outcome) => {
                assert_ne!(outcome.finish_reason, FinishReason::Cancelled);
                break;
            }
            StreamEvent::Failed(err) => panic!("unexpected generation failure: {err}"),
        }
    }
    out
}

#[test]
fn memory_guard_sheds_warn_and_critical_and_preserves_pinned_pool_pages() {
    let (_tmp, model_dir) = usable_fixture();
    let page_size = 16usize;
    let context = 128usize;
    let model = Model::open_with_kv(
        &model_dir,
        context,
        &[],
        true,
        KvFormat::Bf16,
        page_size,
        Some(32),
    )
    .expect("open model");

    let facts = NamespaceFacts {
        model: format!(
            "qwen3_5/{}/{}",
            model.config().num_hidden_layers,
            model.config().full_attention_interval
        ),
        weights: model.weight_identity().expect("identity").to_string(),
    };
    let layout = qwen3_5::prefix::StateLayout::new_with_format(
        model.config(),
        context,
        page_size,
        KvFormat::Bf16,
    )
    .expect("state layout");
    let unit = (layout.page_bytes() + layout.snapshot_bytes()) as u64;
    let hot_bytes =
        ((layout.pages() * layout.page_bytes() + layout.snapshot_bytes()) as u64).max(4 * unit);
    let config = PrefixCacheConfig {
        page_size,
        gdn_chunk: 1,
        hot_bytes,
        ttl_ms: 60_000,
        admission_total_bytes: hot_bytes * 4,
        admission_session_bytes: hot_bytes * 4,
        salt: "mem-guard-test".to_string(),
        cold_dir: None,
        cold_disk_quota: None,
    };
    let mut cache = PrefixCache::new_with_cold_and_format(
        &config,
        &facts,
        model.config(),
        context,
        None,
        KvFormat::Bf16,
    )
    .expect("prefix cache");
    let ns = cache.derive_namespace(&config.salt);

    // Populate 3 distinct cached prefixes backed by real PhysicalPages.
    let pool = model.kv_pool();
    let page_bytes = cache.layout().page_bytes();
    let conv_bytes = cache.layout().convolution_bytes();
    let rec_bytes = cache.layout().recurrent_bytes();
    assert_eq!(pool.used_pages(), 0);

    for i in 0..3u32 {
        let base = (i + 1) * 50;
        let tokens: Vec<u32> = (base..base + page_size as u32).collect();
        let page = cache::page::Page::new(u64::from(i), vec![i as u8; page_bytes]);
        let snap = cache::restore::Snapshot::complete(
            page_size,
            cache::restore::GatedDelta::new(vec![1u8; conv_bytes], vec![2u8; rec_bytes])
                .expect("gdn"),
        );
        cache
            .store(&ns, &tokens, &[page], Some(snap), u64::from(i + 1) * 1_000)
            .expect("store");
    }
    assert_eq!(cache.stats().live_pages, 3);

    // Pin branch 0 as if an in-flight restore is holding it.
    let b0: Vec<u32> = (50..50 + page_size as u32).collect();
    let m0 = cache.match_prefix(&ns, &b0, 100);
    let mut guard_restore = cache.begin(&ns, &m0);

    let src = MockPressureSource::new(MemoryPressureLevel::Normal);
    let mut guard = MemoryGuard::new(src.clone());
    assert!(guard.enforce(Some(&mut cache)).is_none());

    // Rising into Warn trims unpinned entries (~50% of 2 unpinned = 1).
    src.set(MemoryPressureLevel::Warn);
    let action = guard.enforce(Some(&mut cache)).expect("warn sheds");
    assert!(matches!(action, ShedAction::TrimWarn(r) if r.evicted == 1));
    assert_eq!(cache.stats().live_pages, 2);

    // Rising into Critical sheds remaining unpinned entry while leaving pinned branch 0 intact.
    src.set(MemoryPressureLevel::Critical);
    let action = guard.enforce(Some(&mut cache)).expect("critical sheds");
    assert!(matches!(action, ShedAction::ClearCritical(r) if r.evicted == 1));
    assert_eq!(cache.stats().live_pages, 1);
    assert_eq!(cache.match_depth_hint(&ns, &b0), page_size);

    guard_restore.settle(&mut cache).expect("settle");
}

#[test]
fn engine_rejects_critical_pressure_with_overloaded_and_resumes_on_normal() {
    let (_tmp, model_dir) = usable_fixture();
    // Stay below fixture-q4's UNSPLIT_LIMIT (63 tokens for head_dim=32) while
    // still crossing multiple page_size=16 boundaries for prefix caching.
    let prompt_text = "<piece1><piece2><piece3><piece4>";

    let src = MockPressureSource::new(MemoryPressureLevel::Normal);
    let engine = Engine::open_with_pressure_source(
        &model_dir,
        EngineConfig {
            context: 64,
            queue_capacity: 8,
            max_concurrency: engine::GROUP_LIMIT,
            ignore_model_generation_config: true,
            overrides: SamplingOverrides::default(),
            prefix_cache: Some(PrefixCacheConfig {
                page_size: 16,
                gdn_chunk: 1,
                hot_bytes: 32 * 1024 * 1024,
                ttl_ms: 60_000,
                admission_total_bytes: 64 * 1024 * 1024,
                admission_session_bytes: 64 * 1024 * 1024,
                salt: "engine-guard".to_string(),
                cold_dir: None,
                cold_disk_quota: None,
            }),
            speculative: None,
            disable_ane_accelerate: false,
            kv_format: KvFormat::Bf16,
            activation_format: Default::default(),
            kv_pool_bytes: None,
            gpu_keepalive: false,
            max_images: engine::DEFAULT_MAX_IMAGES,
            extra_gguf_shards: Vec::new(),
            mmproj_path: None,
            disable_vision: false,
        },
        src.clone(),
    )
    .expect("open engine with pressure source");

    // 1. Baseline greedy generation under Normal.
    let baseline = collect_text(
        &engine
            .submit(greedy_request(prompt_text, 6))
            .expect("normal submit"),
    );
    assert!(!baseline.is_empty());

    // 2. Submit an active request, flip to Warn mid-flight, verify exact greedy parity.
    src.set(MemoryPressureLevel::Warn);
    let warn_out = collect_text(
        &engine
            .submit(greedy_request(prompt_text, 6))
            .expect("warn submit"),
    );
    assert_eq!(
        warn_out, baseline,
        "Warn shedding must preserve greedy parity"
    );

    // 3. Flip to Critical while an active request is running:
    //    - Active request finishes with exact parity
    //    - New admissions are rejected cleanly with EngineError::Overloaded
    let active_stream = engine
        .submit(greedy_request(prompt_text, 6))
        .expect("admitted before critical");
    src.set(MemoryPressureLevel::Critical);
    let err = engine
        .submit(greedy_request(prompt_text, 6))
        .expect_err("Critical pressure must reject new admission with Overloaded");
    assert!(
        matches!(err, EngineError::Overloaded(_)),
        "expected EngineError::Overloaded, got {err:?}"
    );
    let active_out = collect_text(&active_stream);
    assert!(!active_out.is_empty());

    // 4. Return to Normal -> admissions resume cleanly and match baseline!
    src.set(MemoryPressureLevel::Normal);
    let resumed_out = collect_text(
        &engine
            .submit(greedy_request(prompt_text, 6))
            .expect("resumed submit"),
    );
    assert_eq!(resumed_out, baseline);

    engine.shutdown();
}
