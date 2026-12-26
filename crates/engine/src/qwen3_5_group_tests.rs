//! The group path: several requests served together.
//!
//! The engine hands the resident a group, and the resident serves it with one
//! model forward for the whole group. Two things have to hold for that to be
//! worth anything, and both are pinned here:
//!
//! - the group's requests advance together, so the device reads the model's
//!   weights once for the group rather than once per request;
//! - a request's answer does not depend on what else is in its group, so the
//!   same request answered alone and answered inside a group is the same
//!   answer.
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
use std::sync::Arc;

use crate::config::EngineConfig;
use crate::engine::{Job, EVENT_QUEUE_CAPACITY};
use crate::request::GenerationRequest;
use crate::sampling::SamplingOverrides;
use crate::stream::{Cancel, EventQueue, FinishReason, Outcome, Stream};

use super::qwen3_5_resident::{load, load_with_full_options};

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
        let path =
            std::env::temp_dir().join(format!("genie-group-{tag}-{}-{unique}", std::process::id()));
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
        max_concurrency: crate::engine::GROUP_LIMIT,
        ignore_model_generation_config: true,
        overrides: SamplingOverrides::default(),
        prefix_cache: None,
        speculative: None,
        disable_ane_accelerate: false,
        kv_format: metal::kv_pool::KvFormat::Bf16,
        activation_format: Default::default(),
        kv_pool_bytes: None,
        gpu_keepalive: false,
        max_images: crate::config::DEFAULT_MAX_IMAGES,
        extra_gguf_shards: Vec::new(),
        mmproj_path: None,
        disable_vision: false,
    }
}

/// One request, and the stream that carries its answer.
fn request(prompt: &str, max_tokens: u32) -> (Job, Stream) {
    let cancel = Cancel::new();
    let events = Arc::new(EventQueue::new(EVENT_QUEUE_CAPACITY, cancel.clone()));
    let stream = Stream::new(Arc::clone(&events), cancel.clone());
    let mut generation = GenerationRequest::from_user(prompt.to_string());
    generation.max_tokens = Some(max_tokens);
    generation.seed = Some(0);
    let job = Job {
        request: generation,
        events,
        cancel,
    };
    (job, stream)
}

/// What a request's stream carried: its text and its outcome.
#[derive(Debug, PartialEq)]
struct Answer {
    chunks: Vec<String>,
    outcome: Outcome,
}

fn collect(stream: &Stream) -> Answer {
    let mut chunks = Vec::new();
    let mut outcome = None;
    while let Some(event) = stream.next_event() {
        if let Some(error) = event.failure() {
            panic!("the request failed: {error}");
        }
        if let Some(done) = event.outcome() {
            outcome = Some(done.clone());
        }
        if let Some(text) = event.chunk_text() {
            chunks.push(text.to_string());
        }
    }
    Answer {
        chunks,
        outcome: outcome.expect("the request ended with an outcome"),
    }
}

/// The four prompts the group is made of.
///
/// The first one is the request under test. The others are different, so a
/// group that shared its state would show it.
///
/// The prompts carry no space: the fixture's vocabulary covers the printable
/// bytes but has no piece for the whitespace a real tokenizer would use.
const PROMPTS: [&str; 4] = ["Hello", "Another", "Third", "Fourth"];

#[test]
fn a_request_s_answer_does_not_depend_on_the_rest_of_its_group() {
    let (_directory, model) = usable_fixture();
    let mut resident = load(&model, &config()).expect("the fixture opens");

    // The request on its own.
    let (alone, alone_stream) = request(PROMPTS[0], 4);
    resident.run(alone);
    let alone = collect(&alone_stream);

    // The same request inside a group of four.
    let (first, first_stream) = request(PROMPTS[0], 4);
    let (second, _second) = request(PROMPTS[1], 4);
    let (third, _third) = request(PROMPTS[2], 4);
    let (fourth, _fourth) = request(PROMPTS[3], 4);
    resident.run_group(vec![first, second, third, fourth]);
    let grouped = collect(&first_stream);

    assert_eq!(
        alone.chunks, grouped.chunks,
        "the answer's text must not depend on the rest of the group"
    );
    assert_eq!(
        alone.outcome.finish_reason, grouped.outcome.finish_reason,
        "the answer's reason must not depend on the rest of the group"
    );
    assert_eq!(
        alone.outcome.generated_tokens, grouped.outcome.generated_tokens,
        "the answer's length must not depend on the rest of the group"
    );
    // The ids are the exact statement of the answer, and an acceptance build
    // records them on every run. A default build has no such field, so the
    // count above is all it can compare.
    #[cfg(feature = "acceptance")]
    assert_eq!(
        alone.outcome.token_ids, grouped.outcome.token_ids,
        "the answer's ids must not depend on the rest of the group"
    );
}

#[test]
fn a_group_is_served_in_one_forward_per_round() {
    const CHILD: &str = "GENIE_GROUP_FORWARD_TEST_CHILD";
    const TEST: &str = "qwen3_5_group_tests::a_group_is_served_in_one_forward_per_round";

    // The resident consults `GENIE_KERNEL_DISABLE`. Exercise default-on,
    // unrelated kernel disables, and explicit `decode_batch` disable without
    // changing the environment of another unit test.
    let Ok(mode) = std::env::var(CHILD) else {
        let exe = std::env::current_exe().expect("the engine unit-test executable");
        for mode in ["unset", "unrelated", "disabled"] {
            let mut child = std::process::Command::new(&exe);
            child
                .args(["--exact", TEST, "--nocapture"])
                .env(CHILD, mode)
                .env_remove("GENIE_KERNEL_DISABLE");
            match mode {
                "unrelated" => {
                    child.env("GENIE_KERNEL_DISABLE", "fused_mlp");
                }
                "disabled" => {
                    child.env("GENIE_KERNEL_DISABLE", "decode_batch");
                }
                _ => {}
            }
            let output = child.output().expect("the isolated group test starts");
            let stdout = String::from_utf8_lossy(&output.stdout);
            let stderr = String::from_utf8_lossy(&output.stderr);
            assert!(
                output.status.success() && stdout.contains("test result: ok. 1 passed;"),
                "{mode} must complete the selected test: {stdout}\n{stderr}"
            );
            eprint!("{stderr}");
        }
        return;
    };

    let (_directory, model) = usable_fixture();
    let mut resident = load(&model, &config()).expect("the fixture opens");

    // The four requests, served together. Their streams are held: a dropped
    // stream cancels its request, and a cancelled request never reaches the
    // model.
    let before = resident.decode_forwards();
    let mut streams = Vec::new();
    let jobs: Vec<Job> = PROMPTS
        .iter()
        .map(|prompt| {
            let (job, stream) = request(prompt, 4);
            streams.push(stream);
            job
        })
        .collect();
    resident.run_group(jobs);
    let grouped = resident.decode_forwards() - before;

    // The same four requests, served one at a time.
    let before = resident.decode_forwards();
    let mut serial_streams = Vec::new();
    let jobs: Vec<Job> = PROMPTS
        .iter()
        .map(|prompt| {
            let (job, stream) = request(prompt, 4);
            serial_streams.push(stream);
            job
        })
        .collect();
    for job in jobs {
        resident.run(job);
    }
    let serial = resident.decode_forwards() - before;

    assert!(grouped > 0, "the group must run decode forwards of its own");
    match mode.as_str() {
        "unset" | "unrelated" => {
            assert!(grouped < serial, "{mode}: {grouped} against {serial}");
        }
        "disabled" => assert_eq!(
            grouped, serial,
            "GENIE_KERNEL_DISABLE=decode_batch serves each request in its own forward"
        ),
        _ => panic!("unexpected group test mode {mode}"),
    }
    for stream in streams.iter().chain(serial_streams.iter()) {
        let answer = collect(stream);
        assert!(
            answer.outcome.generated_tokens > 0,
            "every request generated an answer"
        );
    }
    eprintln!(
        "batch={mode} grouped_forwards={grouped} serial_forwards={serial} answers={}",
        streams.len() + serial_streams.len()
    );
}

#[test]
fn a_group_that_is_cancelled_ends_every_request() {
    let (_directory, model) = usable_fixture();
    let mut resident = load(&model, &config()).expect("the fixture opens");

    let (first, first_stream) = request(PROMPTS[0], 4);
    let (second, second_stream) = request(PROMPTS[1], 4);
    first.cancel.cancel();
    resident.run_group(vec![first, second]);

    let first = collect(&first_stream);
    assert_eq!(
        first.outcome.finish_reason,
        FinishReason::Cancelled,
        "a cancelled request ends as cancelled"
    );
    // The other request is unaffected: it is its own request, and one
    // request's cancellation is not the group's.
    let second = collect(&second_stream);
    assert_ne!(
        second.outcome.finish_reason,
        FinishReason::Cancelled,
        "one request's cancellation does not cancel the rest of the group"
    );
}

#[test]
fn every_request_in_a_group_carries_its_own_answer() {
    // The group's requests do not read each other's streams. Each one
    // carries its own text, and each stream ends on its own outcome.
    let (_directory, model) = usable_fixture();
    let mut resident = load(&model, &config()).expect("the fixture opens");

    let (first, first_stream) = request(PROMPTS[0], 4);
    let (second, second_stream) = request(PROMPTS[1], 4);
    resident.run_group(vec![first, second]);

    let first = collect(&first_stream);
    let second = collect(&second_stream);
    assert!(
        first.outcome.generated_tokens > 0,
        "the first request ran its own decode"
    );
    assert!(
        second.outcome.generated_tokens > 0,
        "the second request ran its own decode"
    );
    // The terminal event ends each stream, so a reader never waits for a
    // second answer on the same stream.
    assert!(first_stream.next_event().is_none());
    assert!(second_stream.next_event().is_none());
}

#[test]
fn continuous_loop_reclaims_all_kv_pages_on_early_leave_and_cancellation() {
    let (_directory, model) = usable_fixture();
    let mut resident = load(&model, &config()).expect("the fixture opens");

    let (first, first_stream) = request(PROMPTS[0], 6);
    let (short, short_stream) = request(PROMPTS[1], 2);
    let (cancelled, cancelled_stream) = request(PROMPTS[2], 6);
    cancelled.cancel.cancel();

    resident.run_group(vec![first, short, cancelled]);

    let first_ans = collect(&first_stream);
    let short_ans = collect(&short_stream);
    let cancelled_ans = collect(&cancelled_stream);

    assert_eq!(first_ans.outcome.generated_tokens, 6);
    assert_eq!(short_ans.outcome.generated_tokens, 2);
    assert_eq!(cancelled_ans.outcome.finish_reason, FinishReason::Cancelled);
    assert_eq!(
        resident.kv_used_pages(),
        0,
        "keep_state must reset RequestState and release all physical KV pages immediately"
    );
}

#[test]
fn mid_prefill_chunk_cancellation_aborts_reservation_and_frees_captured_kv_pages() {
    let (_directory, model) = usable_fixture();
    let mut cfg = config();
    cfg.context = 2048;
    cfg.prefix_cache = Some(crate::prefix_cache::PrefixCacheConfig {
        page_size: 16,
        gdn_chunk: 1,
        hot_bytes: 4 * 1024 * 1024,
        ttl_ms: 60_000,
        // Tight admission budget: standing hot_bytes + room for 1 request's transient peak.
        admission_total_bytes: 8 * 1024 * 1024,
        admission_session_bytes: 8 * 1024 * 1024,
        salt: "mid-chunk-cancel".to_string(),
        cold_dir: None,
        cold_disk_quota: None,
    });
    let mut resident = load(&model, &cfg).expect("qwen resident opens");

    // 1200-token prompt (> PREFILL_COLD_BLOCK_ROWS = 1024): chunk 1 runs 1024 rows
    // with mid-block checkpoint capture, then cancels deterministically before chunk 2!
    let long_prompt = "A".repeat(1200);
    let (job, _stream_guard) = request(&long_prompt, 4);
    let outcome = resident.step_one_prefill_then_cancel(job);
    assert_eq!(outcome.finish_reason, FinishReason::Cancelled);
    assert_eq!(outcome.generated_tokens, 0);
    assert_eq!(
        resident.kv_used_pages(),
        0,
        "mid-chunk cancellation must release all KV pages (including any captured checkpoints)"
    );

    // Subsequent cached request must still acquire a PrefixCache reservation cleanly!
    let (follow, follow_stream) = request("A".repeat(40).as_str(), 3);
    resident.run(follow);
    let follow_ans = collect(&follow_stream);
    assert_eq!(follow_ans.outcome.generated_tokens, 3);
}

#[test]
fn int8_cached_state_intermediate_checkpoint_hits_and_matches_greedy_baseline() {
    let (_directory, model) = usable_fixture();
    let mut cfg = config();
    cfg.context = 512;
    let shared_prefix = "AC".repeat(18);
    let prompt_turn1 = format!("{shared_prefix}{}", "BD".repeat(6));
    let prompt_turn2 = format!("{shared_prefix}{}", "EF".repeat(6));
    let prompt_turn3 = format!("{shared_prefix}{}", "GH".repeat(6));

    // 1. Uncached greedy reference for Turn 3.
    let mut uncached_resident = load(&model, &cfg).expect("uncached opens");
    let (ref_job, ref_stream) = request(&prompt_turn3, 6);
    uncached_resident.run(ref_job);
    let ref_ans = collect(&ref_stream);
    assert_eq!(ref_ans.outcome.finish_reason, FinishReason::MaxTokens);
    assert_eq!(ref_ans.outcome.generated_tokens, 6);

    // 2. Cached Int8 resident stores intermediate (256) + deepest (304) checkpoints on Turn 1,
    //    then restores depth 256 on Turn 2 (20%..80% partial hit) and matches greedy output.
    cfg.prefix_cache = Some(crate::prefix_cache::PrefixCacheConfig {
        page_size: 8,
        gdn_chunk: 1,
        hot_bytes: 16 * 1024 * 1024,
        ttl_ms: 60_000,
        admission_total_bytes: 32 * 1024 * 1024,
        admission_session_bytes: 32 * 1024 * 1024,
        salt: "int8-mid-ckpt".to_string(),
        cold_dir: None,
        cold_disk_quota: None,
    });
    let mut int8_resident = load_with_full_options(
        &model,
        &cfg,
        None,
        crate::DecodeMlp::default(),
        crate::EngineOpenOptions::default()
            .with_cached_state_format(crate::CachedStateFormat::Int8),
    )
    .expect("int8 resident opens");

    let (j1, s1) = request(&prompt_turn1, 2);
    int8_resident.run(j1);
    let a1 = collect(&s1);
    assert_eq!(a1.outcome.cached_tokens, 0);
    assert!(a1.outcome.cache_creation_tokens >= 32);

    // Turn 2 misses snapshot but plants an Int8 intermediate checkpoint at the LCP boundary.
    let (j2, s2) = request(&prompt_turn2, 2);
    int8_resident.run(j2);
    let _a2 = collect(&s2);

    // Turn 3 hits that intermediate Int8 checkpoint and matches uncached greedy output.
    let (j3, s3) = request(&prompt_turn3, 6);
    int8_resident.run(j3);
    let a3 = collect(&s3);
    assert!(
        a3.outcome.cached_tokens >= 24,
        "Turn 3 must hit intermediate Int8 checkpoint >= 24, got {}",
        a3.outcome.cached_tokens
    );
    assert_eq!(a3.chunks, ref_ans.chunks);
    assert_eq!(a3.outcome.generated_tokens, 6);
}
