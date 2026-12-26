//! The request-end telemetry, on the engine's own request path.
//!
//! Two things are only knowable once a request is over, and both are recorded
//! at its one shared exit: the penalty history the request left behind, and
//! the reuse the prefix cache made of it.
//!
//! The trace is process-global, so this file holds one test and arms it for
//! the duration of a single run. The test lives in its own binary so that no
//! other test's request can land in the armed trace.
//!
//! The fixture is the committed tiny model with the real architecture. Its
//! tokenizer is not a usable one — its vocabulary covers neither the
//! whitespace pieces nor the ids above 259 — so the test writes a temporary
//! copy with a tokenizer shaped like a real one's.

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use engine::{Engine, EngineConfig, GenerationRequest, SamplingOverrides};

/// The committed fixture directory.
fn fixture() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../models/qwen3_5/tests/data/fixture-q4")
}

/// A temporary directory removed when the value is dropped.
struct TempDir {
    path: PathBuf,
}

impl TempDir {
    fn new(tag: &str) -> Self {
        static COUNTER: AtomicU64 = AtomicU64::new(0);
        let unique = COUNTER.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!(
            "genie-telemetry-{tag}-{}-{unique}",
            std::process::id()
        ));
        fs::create_dir_all(&path).expect("the temporary directory");
        Self { path }
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

/// The fixture with a tokenizer shaped like a real one.
///
/// Two gaps in the fixture, both of them the fixture's rather than the
/// engine's: the vocabulary does not cover every id the model can produce,
/// and it has no piece for the whitespace bytes a rendered template carries.
fn usable_fixture() -> (TempDir, PathBuf) {
    let directory = TempDir::new("fixture");
    let target = directory.path.join("model");
    fs::create_dir_all(&target).expect("the model directory");
    for entry in fs::read_dir(fixture()).expect("the fixture reads") {
        let entry = entry.expect("the fixture entry");
        let name = entry.file_name();
        if name == "tokenizer.json" || name == "chat_template.jinja" {
            continue;
        }
        fs::copy(entry.path(), target.join(&name)).expect("the fixture file copies");
    }

    let document: serde_json::Value = serde_json::from_slice(
        &fs::read(fixture().join("tokenizer.json")).expect("the tokenizer reads"),
    )
    .expect("the tokenizer is JSON");
    let mut vocab = document["model"]["vocab"]
        .as_object()
        .expect("the tokenizer has a vocabulary")
        .clone();
    for id in 0..512usize {
        if !vocab
            .values()
            .any(|value| value.as_u64() == Some(id as u64))
        {
            vocab.insert(format!("<piece{id}>"), serde_json::json!(id));
        }
    }
    let mut document = document;
    document["model"]["vocab"] = serde_json::Value::Object(vocab);
    fs::write(
        target.join("tokenizer.json"),
        serde_json::to_vec(&document).expect("the tokenizer serialises"),
    )
    .expect("the tokenizer writes");
    fs::write(
        target.join("chat_template.jinja"),
        "{% for message in messages %}{{ message.content }}{% endfor %}",
    )
    .expect("the template writes");

    (directory, target)
}

/// Run one request and return the outcome.
fn run(directory: &Path, prompt: &str, max_tokens: u32) -> engine::Outcome {
    let engine = Engine::open(
        directory,
        EngineConfig {
            context: 512,
            queue_capacity: 1,
            max_concurrency: engine::GROUP_LIMIT,
            ignore_model_generation_config: true,
            overrides: SamplingOverrides::default(),
            prefix_cache: None,
            speculative: None,
            disable_ane_accelerate: false,
            kv_format: engine::KvFormat::Bf16,
            activation_format: Default::default(),
            kv_pool_bytes: None,
            gpu_keepalive: false,
            max_images: engine::DEFAULT_MAX_IMAGES,
            extra_gguf_shards: Vec::new(),
            mmproj_path: None,
            disable_vision: false,
        },
    )
    .expect("the fixture opens");
    let mut request = GenerationRequest::from_user(prompt.to_string());
    request.max_tokens = Some(max_tokens);
    let stream = engine.submit(request).expect("the request is admitted");
    let mut outcome = None;
    while let Some(event) = stream.next_event() {
        if let Some(error) = event.failure() {
            panic!("the run failed: {error}");
        }
        if let Some(done) = event.outcome() {
            outcome = Some(done.clone());
        }
    }
    outcome.expect("the run ended with an outcome")
}

#[test]
fn a_request_records_its_history_and_its_reuse_at_its_end() {
    let (_directory, model) = usable_fixture();
    let arm = engine::acceptance::Arm::trace();
    let outcome = run(&model, "Hello", 4);
    let trace = arm.take();

    assert!(
        outcome.generated_tokens > 0,
        "the run generated no token, so the decode path did not run"
    );

    // No drafter is loaded, so every round refuses before dispatching and
    // every response token is claimed by one named ordinary round.
    assert_eq!(
        trace.observations.fallback_rounds.len(),
        outcome.generated_tokens,
        "each round of a drafter-less run refuses and emits one token, so the \
         named rounds account for the whole response"
    );

    assert_eq!(
        trace.observations.reuse.len(),
        1,
        "the request recorded one reuse observation, so a second request has \
         something to reuse"
    );

    assert!(
        trace.observations.history.is_some(),
        "the request recorded the penalty history it left behind"
    );
}

/// Each arm runs in its own process. The release HTTP check is separate.
#[test]
#[ignore = "requires the real Apple8 checkpoint"]
fn apple8_mlp_sampled_ids() {
    let target = std::env::var_os("GENIE_ACCEPTANCE_TARGET").expect("real checkpoint");
    let mode = match std::env::var("GENIE_MLP_TEST_ARM").unwrap().as_str() {
        "A" => engine::DecodeMlp::Standard,
        "B" => engine::DecodeMlp::Apple8,
        other => panic!("unknown arm {other}"),
    };
    let config = EngineConfig {
        context: 4096,
        queue_capacity: 8,
        max_concurrency: engine::GROUP_LIMIT,
        ignore_model_generation_config: false,
        overrides: SamplingOverrides::default(),
        prefix_cache: None,
        speculative: None,
        disable_ane_accelerate: false,
        kv_format: engine::KvFormat::Bf16,
        activation_format: Default::default(),
        kv_pool_bytes: None,
        gpu_keepalive: false,
        max_images: engine::DEFAULT_MAX_IMAGES,
        extra_gguf_shards: Vec::new(),
        mmproj_path: None,
        disable_vision: false,
    };
    let resident = Engine::open_with_mlp(Path::new(&target), config, mode).unwrap();
    let mut request = GenerationRequest::from_user("Explain in detail how an asynchronous runtime schedules tasks across worker threads. Include work stealing, wakeups, timer wheels, and implementation tradeoffs. Write at least five paragraphs.");
    request.sampling.temperature = Some(0.0);
    request.max_tokens = Some(128);
    request.enable_thinking = Some(false);
    let stream = resident.submit(request).unwrap();
    let outcome = loop {
        let event = stream.next_event().expect("stream ended before completion");
        assert!(event.failure().is_none(), "{:?}", event.failure());
        if let Some(done) = event.outcome() {
            break done.clone();
        }
    };
    assert_eq!(outcome.finish_reason, engine::FinishReason::MaxTokens);
    assert_eq!((outcome.prompt_tokens, outcome.generated_tokens), (47, 128));
    let ids = outcome.token_ids.expect("acceptance captures sampled ids");
    assert_eq!(ids.len(), 128);
    let bytes = serde_json::to_vec(&ids).unwrap();
    println!("sampled_ids={}", std::str::from_utf8(&bytes).unwrap());
    assert_eq!(
        metal::identity::sha256_hex(&bytes),
        "6b58ef3ea555246c01b2f3071cfe700128e82b50f8c1b1d86744a502551aa565"
    );
    resident.shutdown();
}
