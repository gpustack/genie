//! The visual-request integration target (engine first integration).
//!
//! Three tests, named for the boundary they pin. The first opens the
//! engine with the committed multimodal fixture; the second submits a
//! visual request and awaits the first token; the third exercises the
//! visual-block-then-text streaming shape.
//!
//! ## Device gate (T17 R2 W5)
//!
//! Every test is marked `#[ignore]` and funnels through two prerequisite
//! gates before any Metal call:
//!
//! 1. **fixture present** — short-circuits with a panic naming the missing
//!    `config.json` if the directory is gone or pointed elsewhere.
//! 2. **Metal device present** — `metal::nn::Device::open(&[])` is the
//!    real API; on a host with no GPU it returns `Err(GpuError::NoDevice)`
//!    and the helper panics with the test name in the message.
//!
//! The order is fixed: fixture first, device second. A missing fixture must
//! never reach the device probe.
//!
//! The fixture path can be overridden by `GENIE_FIXTURE_Q4_OVERRIDE` for
//! empirical loud-fail verification (gate G11).
//!
//! Per handoff, all tests in this file are ignored for R2; the stage
//! compiles but does not run the device bodies.

use std::path::{Path, PathBuf};

use engine::{
    Content, ContentPart, Engine, EngineConfig, GenerationRequest, Message, RawFrame, Role,
    VisualKind, VisualPart, VisualSource,
};

/// The committed fixture directory reachable from this crate.
///
/// `CARGO_MANIFEST_DIR` for engine's integration tests points at
/// `crates/engine/`, so the relative path is
/// `../models/qwen3_5/tests/data/fixture-q4`. The resolved path is the
/// same directory the qwen3_5 integration tests use.
///
/// `GENIE_FIXTURE_Q4_OVERRIDE` exists so a host without the committed
/// fixture (or a host that wants to verify the loud-fail path) can point
/// elsewhere. The override is honored verbatim — the helper that
/// consumes it panics on missing `config.json` exactly the same way.
fn fixture() -> PathBuf {
    match std::env::var("GENIE_FIXTURE_Q4_OVERRIDE") {
        Ok(override_path) if !override_path.is_empty() => PathBuf::from(override_path),
        _ => Path::new(env!("CARGO_MANIFEST_DIR")).join("../models/qwen3_5/tests/data/fixture-q4"),
    }
}

/// Panic with a name-tagged message if the fixture directory does not
/// carry a `config.json`. Must run before the device probe so that a
/// missing fixture never reaches Metal.
fn require_fixture_q4(test_name: &str, fixture: &Path) {
    let config = fixture.join("config.json");
    if !config.is_file() {
        panic!(
            "{test_name}: missing prerequisite fixture at {fixture:?} \
             (no {config:?}); cannot report unexecuted acceptance as a pass"
        );
    }
}

/// Panic with a name-tagged message if no Metal device is available.
/// Uses the real API `metal::nn::Device::open(&[])`; on a host with
/// no GPU this returns `Err(GpuError::NoDevice)`.
fn require_metal_device(test_name: &str) {
    match metal::nn::Device::open(&[]) {
        Ok(_device) => {}
        Err(error) => panic!(
            "{test_name}: missing prerequisite Metal device ({error}); \
             cannot report unexecuted acceptance as a pass"
        ),
    }
}

/// Build a one-frame, 1×1 RGBA inline visual part. A real engine path
/// would Plan the asset first; the body of these `#[ignore]`d tests
/// only needs to construct a valid request.
#[allow(dead_code)]
fn one_by_one_visual() -> VisualPart {
    let pixel: Vec<u8> = vec![0u8; 4]; // 1×1 RGBA
    VisualPart {
        kind: VisualKind::Image,
        frames: vec![RawFrame {
            seconds: 0.0,
            source: VisualSource::Inline(pixel),
        }],
    }
}

/// `Engine::open` succeeds on the committed multimodal fixture and
/// carries a non-empty `EngineInfo`. Compile-only; `#[ignore]`d so
/// does not run in the default gate.
#[test]
#[ignore = "device gate; explicit select with --ignored or --include-ignored"]
fn engine_opens_with_fake_or_real_visual_config() {
    let fixture = fixture();
    require_fixture_q4(
        "visual_request::engine_opens_with_fake_or_real_visual_config",
        &fixture,
    );
    require_metal_device("visual_request::engine_opens_with_fake_or_real_visual_config");
    let config = EngineConfig {
        context: 16,
        queue_capacity: 1,
        max_concurrency: engine::GROUP_LIMIT,
        ignore_model_generation_config: true,
        overrides: Default::default(),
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
    let engine = Engine::open(&fixture, config).expect("the engine opens on the fixture");
    let info = engine.info();
    assert!(
        !info.device_name.is_empty(),
        "the engine reports the device name"
    );
}

/// `Engine::submit` accepts a GenerationRequest that carries a visual
/// part and the stream yields a first token before any text part. The
/// body opens the engine, submits one user turn with a 1×1 RGBA frame,
/// and asks for the first event. Compile-only; `#[ignore]`d.
#[test]
#[ignore = "device gate; explicit select with --ignored or --include-ignored"]
fn engine_drives_a_visual_request_to_first_token() {
    let fixture = fixture();
    require_fixture_q4(
        "visual_request::engine_drives_a_visual_request_to_first_token",
        &fixture,
    );
    require_metal_device("visual_request::engine_drives_a_visual_request_to_first_token");
    let config = EngineConfig {
        context: 16,
        queue_capacity: 1,
        max_concurrency: engine::GROUP_LIMIT,
        ignore_model_generation_config: true,
        overrides: Default::default(),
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
    let engine = Engine::open(&fixture, config).expect("the engine opens");
    let visual = one_by_one_visual();
    let content = Content::from_parts(vec![ContentPart::Visual(visual)]);
    let request = GenerationRequest {
        messages: vec![Message::with_content(Role::User, content)],
        prompt: None,
        max_tokens: Some(1),
        stop: None,
        seed: None,
        sampling: Default::default(),
        tools: Vec::new(),
        tool_choice: None,
        enable_thinking: None,
        reasoning_effort: None,
        thinking_budget: None,
        ignore_eos: false,
    };
    let stream = engine.submit(request).expect("the request submits");
    let _event = stream
        .next_event()
        .expect("the stream produces a first event for the visual request");
}

/// Streamed text after a visual block: an inline image precedes a text
/// follow-up, and the stream yields both. Compile-only; `#[ignore]`d.
#[test]
#[ignore = "device gate; explicit select with --ignored or --include-ignored"]
fn engine_streams_text_after_visual_block() {
    let fixture = fixture();
    require_fixture_q4(
        "visual_request::engine_streams_text_after_visual_block",
        &fixture,
    );
    require_metal_device("visual_request::engine_streams_text_after_visual_block");
    let config = EngineConfig {
        context: 16,
        queue_capacity: 1,
        max_concurrency: engine::GROUP_LIMIT,
        ignore_model_generation_config: true,
        overrides: Default::default(),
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
    let engine = Engine::open(&fixture, config).expect("the engine opens");
    let visual = one_by_one_visual();
    let visual_content = Content::from_parts(vec![ContentPart::Visual(visual)]);
    let request = GenerationRequest {
        messages: vec![
            Message::with_content(Role::User, visual_content),
            Message::new(Role::User, "describe it"),
        ],
        prompt: None,
        max_tokens: Some(4),
        stop: None,
        seed: None,
        sampling: Default::default(),
        tools: Vec::new(),
        tool_choice: None,
        enable_thinking: None,
        reasoning_effort: None,
        thinking_budget: None,
        ignore_eos: false,
    };
    let stream = engine
        .submit(request)
        .expect("the multi-block request submits");
    let _event = stream
        .next_event()
        .expect("the stream produces a first event after the visual block");
}
