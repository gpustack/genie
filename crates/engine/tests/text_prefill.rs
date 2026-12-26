//! A text request through the engine's own surface.
//!
//! The engine is the seam the acceptance harness measures: it submits a
//! request, drains the stream, and reads the outcome. The outcome carries the
//! generated token ids, and an acceptance build compares those ids for exact
//! equality — two runs at temperature zero must emit the same sequence, and a
//! count cannot say that.
//!
//! The model is the committed fixture, the tiny model with the real
//! architecture. The fixture's own tokenizer is not a usable one: its
//! vocabulary covers the printable bytes but neither the whitespace pieces
//! nor the ids above 259, so it cannot encode a rendered chat template nor
//! decode a token the model produced. A real model's tokenizer covers its
//! whole vocabulary, so the test writes a temporary copy of the fixture with
//! a tokenizer shaped like one.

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
            "genie-engine-{tag}-{}-{unique}",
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
/// Two things are repaired, and both are gaps in the fixture rather than
/// behaviour of the engine:
///
/// - the vocabulary covers every id the model can produce, so a generated
///   token always has a piece;
/// - the chat template renders without whitespace, because the fixture's
///   vocabulary has no piece for the whitespace bytes. A real tokenizer has
///   one for every byte.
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

    // The vocabulary: the fixture's own, extended to the model's whole
    // vocabulary. The added pieces decode as their own bytes.
    let document: serde_json::Value = serde_json::from_slice(
        &fs::read(fixture().join("tokenizer.json")).expect("the tokenizer reads"),
    )
    .expect("the tokenizer is JSON");
    let mut vocab = document["model"]["vocab"]
        .as_object()
        .expect("the tokenizer has a vocabulary")
        .clone();
    let width = 512usize;
    for id in 0..width {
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

    // The template: the content, with no whitespace around it.
    fs::write(
        target.join("chat_template.jinja"),
        "{% for message in messages %}{{ message.content }}{% endfor %}",
    )
    .expect("the template writes");

    (directory, target)
}

/// The engine's own configuration for the fixture.
fn config() -> EngineConfig {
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
    }
}

/// Run one request and return its outcome.
fn run(directory: &Path, prompt: &str, max_tokens: u32) -> engine::Outcome {
    let engine = Engine::open(directory, config()).expect("the fixture opens");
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
fn a_text_request_generates_tokens() {
    let (_directory, model) = usable_fixture();
    let outcome = run(&model, "Hello", 4);
    assert!(
        outcome.generated_tokens > 0,
        "the run generated no token, so the decode path did not run"
    );
}

#[test]
fn an_acceptance_build_records_the_generated_ids() {
    let (_directory, model) = usable_fixture();
    let outcome = run(&model, "Hello", 4);
    // The field is behind the feature, so this assertion exists only in an
    // acceptance build. The workspace run compiles the test without it, and
    // the acceptance run compiles it with it.
    #[cfg(feature = "acceptance")]
    {
        let ids = outcome
            .token_ids
            .expect("an acceptance build records the ids on every run");
        assert_eq!(
            ids.len(),
            outcome.generated_tokens,
            "the ids and the count describe the same sequence"
        );
    }
    #[cfg(not(feature = "acceptance"))]
    let _ = outcome;
}
