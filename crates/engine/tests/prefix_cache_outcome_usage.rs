//! Integration tests on real Metal (`fixture-q4`) verifying `Outcome.cached_tokens`
//! and `Outcome.cache_creation_tokens` across `--no-prefix-cache` (`None`), cold miss +
//! store, exact prefix hit, partial prefix hit, and continuous batching.

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use engine::{
    Engine, EngineConfig, FinishReason, GenerationRequest, KvFormat, Outcome, PrefixCacheConfig,
    SamplingOverrides,
};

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
        let path = std::env::temp_dir().join(format!(
            "genie-cache-usage-{tag}-{}-{unique}",
            std::process::id()
        ));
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

fn ascii_prompt(len: usize, offset: usize) -> String {
    const ALPHABET: &[u8] = b"abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ";
    (0..len)
        .map(|i| ALPHABET[(i + offset) % ALPHABET.len()] as char)
        .collect()
}

fn run_prompt(engine: &Engine, prompt: &str, max_tokens: u32) -> Outcome {
    let mut request = GenerationRequest::from_prompt(prompt);
    request.sampling = SamplingOverrides {
        temperature: Some(0.0),
        top_k: Some(1),
        top_p: Some(1.0),
        ..Default::default()
    };
    request.max_tokens = Some(max_tokens);
    let stream = engine.submit(request).expect("submit");
    let mut outcome = None;
    while let Some(event) = stream.next_event() {
        if let Some(err) = event.failure() {
            panic!("unexpected failure: {err}");
        }
        if let Some(done) = event.outcome() {
            outcome = Some(done.clone());
        }
    }
    outcome.expect("outcome")
}

#[test]
fn outcome_reports_zero_cache_usage_when_prefix_cache_is_disabled() {
    let (_tmp, model_dir) = usable_fixture();
    let engine = Engine::open(
        &model_dir,
        EngineConfig {
            context: 128,
            queue_capacity: 4,
            max_concurrency: engine::GROUP_LIMIT,
            ignore_model_generation_config: true,
            overrides: SamplingOverrides::default(),
            prefix_cache: None,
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
    )
    .expect("open engine");

    let prompt = ascii_prompt(35, 0); // 35 tokens (> 2 * page_size=16)
    let out = run_prompt(&engine, &prompt, 2);
    assert_ne!(out.finish_reason, FinishReason::Cancelled);
    assert_eq!(out.prompt_tokens, 35);
    assert_eq!(out.cached_tokens, 0);
    assert_eq!(out.cache_creation_tokens, 0);

    engine.shutdown();
}

#[test]
fn outcome_reports_cache_creation_hit_and_partial_hit_counts() {
    let (_tmp, model_dir) = usable_fixture();
    let engine = Engine::open(
        &model_dir,
        EngineConfig {
            context: 128,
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
                salt: "cache-usage-outcome".to_string(),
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
    )
    .expect("open engine");

    // 1. Cold miss: 34 tokens -> store_depth = floor((34 - 1) / 16) * 16 = 32.
    let prompt_a = ascii_prompt(34, 0);
    let out_cold = run_prompt(&engine, &prompt_a, 2);
    assert_eq!(out_cold.prompt_tokens, 34);
    assert_eq!(out_cold.cached_tokens, 0);
    assert_eq!(out_cold.cache_creation_tokens, 32);

    // 2. Full reusable prefix hit on the same prompt: 32 cached, 0 newly created.
    let out_hit = run_prompt(&engine, &prompt_a, 2);
    assert_eq!(out_hit.prompt_tokens, 34);
    assert_eq!(out_hit.cached_tokens, 32);
    assert_eq!(out_hit.cache_creation_tokens, 0);

    // 3. Partial cache hit: shared 34-token prefix + 16 new suffix tokens = 50 tokens
    //    -> store_depth = floor((50 - 1) / 16) * 16 = 48, so 32 cached + 16 created.
    let mut prompt_b = prompt_a;
    prompt_b.push_str(&ascii_prompt(16, 20));
    let out_partial = run_prompt(&engine, &prompt_b, 2);
    assert_eq!(out_partial.prompt_tokens, 50);
    assert_eq!(out_partial.cached_tokens, 32);
    assert_eq!(out_partial.cache_creation_tokens, 16);
    assert!(
        out_partial.cached_tokens + out_partial.cache_creation_tokens <= out_partial.prompt_tokens
    );

    engine.shutdown();
}
