//! Zero-copy RadixCache + paged KV integration tests on the real Metal device.
//!
//! Proves that:
//! 1. `PrefixCache::capture_page` wraps the model's live `PhysicalPage` with
//!    zero KV byte copies (`slot_id()` matches the model's page table).
//! 2. `PrefixCache::restore` attaches the exact same physical slot back into
//!    the model with zero KV byte copies and zero additional pool slots
//!    allocated.
//! 3. Subsequent greedy token generation after a zero-copy restore matches
//!    from-scratch generation across `bf16` and `int8`.

use std::path::{Path, PathBuf};

use engine::{KvFormat, NamespaceFacts, PrefixCache, PrefixCacheConfig};
use qwen3_5::model::Model;

fn fixture_q4() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../models/qwen3_5/tests/data/fixture-q4")
}

fn run_zero_copy_roundtrip(format: KvFormat) {
    let dir = fixture_q4();
    let page_size = 16usize;
    let context = 128usize;

    let mut model =
        Model::open_with_kv(&dir, context, &[], true, format, page_size, Some(16)).expect("open");

    let facts = NamespaceFacts {
        model: format!(
            "qwen3_5/{}/{}",
            model.config().num_hidden_layers,
            model.config().full_attention_interval
        ),
        weights: model
            .weight_identity()
            .expect("weight identity")
            .to_string(),
    };
    let config = PrefixCacheConfig {
        page_size,
        gdn_chunk: 1,
        hot_bytes: 64 * 1024 * 1024,
        ttl_ms: 60_000,
        admission_total_bytes: 128 * 1024 * 1024,
        admission_session_bytes: 128 * 1024 * 1024,
        salt: "zero-copy-test".to_string(),
        cold_dir: None,
        cold_disk_quota: None,
    };
    let mut cache = PrefixCache::new_with_cold_and_format(
        &config,
        &facts,
        model.config(),
        context,
        None,
        format,
    )
    .expect("prefix cache");
    let ns = cache.derive_namespace(&config.salt);

    // Build a 33-token prompt: 2 full pages (32 tokens) + 1 final query token.
    let prompt: Vec<u32> = (10..43).collect();

    // Baseline: run the whole prompt from scratch and record the predicted token.
    for &tok in &prompt[..32] {
        model.step(tok).expect("baseline prefix step");
    }
    // Capture the 2 physical pages and GDN snapshot at depth 32.
    let orig_slot_0 = model.kv_page(0).expect("page 0").slot_id();
    let orig_slot_1 = model.kv_page(1).expect("page 1").slot_id();
    let page_0 = cache.capture_page(&model, 0).expect("capture page 0");
    let page_1 = cache.capture_page(&model, 1).expect("capture page 1");
    assert_eq!(
        page_0.slot_id(),
        Some(orig_slot_0),
        "capture_page must retain the exact GPU physical slot with zero copies"
    );
    assert_eq!(
        page_1.slot_id(),
        Some(orig_slot_1),
        "capture_page must retain the exact GPU physical slot with zero copies"
    );
    let snapshot = cache.capture_snapshot(&model, 32).expect("capture gdn");
    let baseline_next = model.step(prompt[32]).expect("baseline final token");

    // Insert into the radix tree.
    cache
        .store(&ns, &prompt[..32], &[page_0, page_1], Some(snapshot), 1_000)
        .expect("store prefix");

    // Reset the model: the radix tree still holds the 2 physical slots, so pool
    // used_pages must stay at 2 (only the 2 cached pages, not freed while cached).
    model.reset();
    assert_eq!(
        model.kv_pool().used_pages(),
        2,
        "radix tree retains the 2 physical slots after model.reset()"
    );

    // Match and restore with ZERO KV byte copies.
    let matched = cache.match_prefix(&ns, &prompt[..32], 2_000);
    assert_eq!(matched.matched_tokens(), 32);
    let used_before_restore = model.kv_pool().used_pages();
    let mut guard = cache.begin(&ns, &matched);
    let telemetry = cache.restore(&mut model, &matched).expect("restore");
    guard.settle(&mut cache).expect("settle");

    assert_eq!(telemetry.restored, 32);
    assert_eq!(telemetry.replayed, 0);
    assert_eq!(
        model.kv_pool().used_pages(),
        used_before_restore,
        "zero-copy restore must allocate 0 new physical pool slots"
    );
    assert_eq!(
        model.kv_page(0).expect("restored page 0").slot_id(),
        orig_slot_0,
        "restored page 0 must point to the exact same GPU slot"
    );
    assert_eq!(
        model.kv_page(1).expect("restored page 1").slot_id(),
        orig_slot_1,
        "restored page 1 must point to the exact same GPU slot"
    );

    // Generating the next token from the zero-copy restored state must match
    // the from-scratch baseline identically (and allocate a new slot for page 2
    // without touching the shared slots 0 and 1).
    let restored_next = model.step(prompt[32]).expect("restored final token");
    assert_eq!(
        restored_next, baseline_next,
        "zero-copy restored prediction must match from-scratch baseline for {format}"
    );
    assert_eq!(
        model.kv_pool().used_pages(),
        3,
        "token 32 allocates only 1 fresh slot for page 2 while sharing pages 0..2"
    );
    assert_eq!(model.kv_page(0).unwrap().slot_id(), orig_slot_0);
    assert_eq!(model.kv_page(1).unwrap().slot_id(), orig_slot_1);

    // Dropping the match handle, cache, and resetting the model reclaims all
    // physical slots back to the pool free list.
    drop(matched);
    drop(cache);
    model.reset();
    assert_eq!(
        model.kv_pool().used_pages(),
        0,
        "dropping match handle + radix tree and resetting model reclaims all physical slots"
    );
}

#[test]
fn zero_copy_radix_sharing_works_for_bf16() {
    run_zero_copy_roundtrip(KvFormat::Bf16);
}

#[test]
fn zero_copy_radix_sharing_works_for_int8() {
    run_zero_copy_roundtrip(KvFormat::Int8);
}

#[test]
fn zero_copy_radix_sharing_works_for_fp32() {
    run_zero_copy_roundtrip(KvFormat::Fp32);
}

/// Proves that storing an intermediate GDN boundary snapshot alongside the full
/// prompt snapshot allows a diverging second request (`[shared system + <|im_end|> + user B]`)
/// to achieve zero-copy restore (`restored >= system_boundary_floor`) with zero
/// KV page copies and exact greedy token parity against uncached execution.
fn run_diverging_turn_boundary_restore(format: KvFormat) {
    let dir = fixture_q4();
    let page_size = 16usize;
    let context = 128usize;

    let mut model =
        Model::open_with_kv(&dir, context, &[], true, format, page_size, Some(32)).expect("open");

    let facts = NamespaceFacts {
        model: format!(
            "qwen3_5/{}/{}",
            model.config().num_hidden_layers,
            model.config().full_attention_interval
        ),
        weights: model
            .weight_identity()
            .expect("weight identity")
            .to_string(),
    };
    let config = PrefixCacheConfig {
        page_size,
        gdn_chunk: 1,
        hot_bytes: 64 * 1024 * 1024,
        ttl_ms: 60_000,
        admission_total_bytes: 128 * 1024 * 1024,
        admission_session_bytes: 128 * 1024 * 1024,
        salt: "boundary-ckpt-test".to_string(),
        cold_dir: None,
        cold_disk_quota: None,
    };
    let mut cache = PrefixCache::new_with_cold_and_format(
        &config,
        &facts,
        model.config(),
        context,
        None,
        format,
    )
    .expect("prefix cache");
    let ns = cache.derive_namespace(&config.salt);

    // Shared 34-token system prompt ending with `<|im_end|>` (token 264):
    // boundary = 34 -> system_boundary_floor = floor(34 / 16) * 16 = 32.
    let im_end = 264u32;
    let mut system_prefix: Vec<u32> = (10..43).collect();
    system_prefix.push(im_end);
    assert_eq!(system_prefix.len(), 34);
    let system_boundary_floor = (system_prefix.len() / page_size) * page_size;
    assert_eq!(system_boundary_floor, 32);

    // Request 1: [34-tok shared system] + [18-tok user A] = 52 tokens (store_depth = 48).
    let mut prompt_a = system_prefix.clone();
    prompt_a.extend(100..118);
    assert_eq!(prompt_a.len(), 52);

    // Request 2: [34-tok shared system] + [18-tok diverging user B] = 52 tokens.
    let mut prompt_b = system_prefix;
    prompt_b.extend(200..218);
    assert_eq!(prompt_b.len(), 52);

    // Baseline uncached execution of Request 2 (5 greedy generated tokens, max
    // visible = 52 + 5 = 57 <= 63, staying within fixture's head_dim=32 unsplit limit).
    let mut baseline_tokens = Vec::new();
    for &tok in &prompt_b[..prompt_b.len() - 1] {
        model.step(tok).expect("uncached prompt_b prefill");
    }
    let mut next = model
        .step(*prompt_b.last().unwrap())
        .expect("uncached prompt_b first token");
    baseline_tokens.push(next);
    for _ in 0..4 {
        next = model.step(next).expect("uncached prompt_b decode");
        baseline_tokens.push(next);
    }

    // Request 1: prefill with multi-checkpoint capture at depth 32 (system boundary)
    // and depth 48 (final store_depth).
    model.reset();
    for &tok in &prompt_a[..32] {
        model.step(tok).expect("req1 prefill to boundary");
    }
    let boundary_slots = [
        model.kv_page(0).expect("req1 page 0").slot_id(),
        model.kv_page(1).expect("req1 page 1").slot_id(),
    ];
    let p0 = cache.capture_page(&model, 0).expect("capture page 0");
    let p1 = cache.capture_page(&model, 1).expect("capture page 1");
    let snap_boundary = cache
        .capture_snapshot(&model, system_boundary_floor)
        .expect("capture boundary snapshot");

    for &tok in &prompt_a[32..48] {
        model.step(tok).expect("req1 prefill to store_depth");
    }
    let p2 = cache.capture_page(&model, 2).expect("capture page 2");
    let snap_full = cache
        .capture_snapshot(&model, 48)
        .expect("capture full snapshot");

    // Store deepest checkpoint first (48), then system-boundary checkpoint (32).
    cache
        .store(
            &ns,
            &prompt_a[..48],
            &[p0.clone(), p1.clone(), p2],
            Some(snap_full),
            1_000,
        )
        .expect("store full prefix");
    cache
        .store(&ns, &prompt_a[..32], &[p0, p1], Some(snap_boundary), 1_000)
        .expect("store system boundary checkpoint");

    // Request 2: reset, match diverging prompt_b, restore zero-copy at system boundary.
    model.reset();
    let matched = cache.match_prefix(&ns, &prompt_b[..prompt_b.len() - 1], 2_000);
    assert!(
        matched.matched_tokens() >= system_boundary_floor,
        "diverging turn must match at least system_boundary_floor ({system_boundary_floor})"
    );
    assert_eq!(
        matched.snapshot_depth(),
        Some(system_boundary_floor),
        "diverging turn must find the GDN snapshot at system_boundary_floor"
    );

    let used_before = model.kv_pool().used_pages();
    let mut guard = cache.begin(&ns, &matched);
    let telemetry = cache.restore(&mut model, &matched).expect("restore");
    guard.settle(&mut cache).expect("settle");

    assert!(
        telemetry.restored >= system_boundary_floor,
        "expected restored ({}) >= system_boundary_floor ({system_boundary_floor})",
        telemetry.restored
    );
    assert_eq!(
        model.kv_pool().used_pages(),
        used_before,
        "zero-copy restore must allocate 0 physical pool slots"
    );
    assert_eq!(model.kv_page(0).unwrap().slot_id(), boundary_slots[0]);
    assert_eq!(model.kv_page(1).unwrap().slot_id(), boundary_slots[1]);

    // Finish Request 2 prefill from restored depth and decode 5 greedy tokens.
    for &tok in &prompt_b[telemetry.restored..prompt_b.len() - 1] {
        model.step(tok).expect("req2 tail prefill");
    }
    let mut cached_tokens = Vec::new();
    let mut next = model
        .step(*prompt_b.last().unwrap())
        .expect("req2 first token");
    cached_tokens.push(next);
    for _ in 0..4 {
        next = model.step(next).expect("req2 decode");
        cached_tokens.push(next);
    }

    assert_eq!(
        cached_tokens, baseline_tokens,
        "diverging turn greedy tokens after boundary restore must match uncached baseline ({format})"
    );

    drop(matched);
    drop(cache);
    model.reset();
    assert_eq!(model.kv_pool().used_pages(), 0);
}

#[test]
fn diverging_user_turns_after_system_boundary_restore_zero_copy_bf16() {
    run_diverging_turn_boundary_restore(KvFormat::Bf16);
}

#[test]
fn diverging_user_turns_after_system_boundary_restore_zero_copy_int8() {
    run_diverging_turn_boundary_restore(KvFormat::Int8);
}

#[test]
fn diverging_user_turns_after_system_boundary_restore_zero_copy_fp32() {
    run_diverging_turn_boundary_restore(KvFormat::Fp32);
}

/// End-to-end `Engine` test exercising `QwenResident::plan_prefix_reuse`,
/// `derive_turn_end_tokens`, `boundary_checkpoint_depths`, multi-checkpoint
/// prefill pauses, and diverging-turn restore on a ChatML-formatted fixture.
#[test]
fn engine_diverging_user_turns_reuse_system_boundary_with_greedy_parity() {
    use engine::{
        Engine, EngineConfig, GenerationRequest, Message, Role, SamplingOverrides, StreamEvent,
    };

    let src = fixture_q4();
    let unique = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .expect("clock")
        .as_nanos();
    let temp_dir = std::env::temp_dir().join(format!("genie-gdn-ckpt-e2e-{unique}"));
    std::fs::create_dir_all(&temp_dir).expect("create temp fixture dir");

    // Copy/symlink weights & index, set `language_model_only: true` so the test
    // runs text-only without loading a visual tower, and add `<|im_end|>` +
    // `<|im_start|>` to `tokenizer.json` with a ChatML template.
    for file in ["model-00001-of-00001-q4g64.safetensors", "index.json"] {
        std::os::unix::fs::symlink(src.join(file), temp_dir.join(file))
            .expect("symlink fixture artifact");
    }
    let mut config_json: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(src.join("config.json")).expect("config"))
            .expect("parse config");
    config_json["language_model_only"] = serde_json::Value::Bool(true);
    std::fs::write(
        temp_dir.join("config.json"),
        serde_json::to_string_pretty(&config_json).expect("serialize config"),
    )
    .expect("write temp config");

    let mut tok_json: serde_json::Value = serde_json::from_str(
        &std::fs::read_to_string(src.join("tokenizer.json")).expect("tokenizer"),
    )
    .expect("parse tokenizer");
    let added = tok_json["added_tokens"]
        .as_array_mut()
        .expect("added_tokens array");
    added.push(serde_json::json!({
        "id": 264,
        "content": "<|im_end|>",
        "special": true,
        "normalized": false
    }));
    added.push(serde_json::json!({
        "id": 265,
        "content": "<|im_start|>",
        "special": true,
        "normalized": false
    }));
    std::fs::write(
        temp_dir.join("tokenizer.json"),
        serde_json::to_string_pretty(&tok_json).expect("serialize tokenizer"),
    )
    .expect("write temp tokenizer");

    // Use printable ASCII `:` separator because `fixture-q4`'s byte-level vocab
    // omits the GPT-2 newline glyph (`Ċ`).
    let chatml = "\
{%- for message in messages -%}\
{{- '<|im_start|>' + message.role + ':' + message.content + '<|im_end|>' -}}\
{%- endfor -%}\
{%- if add_generation_prompt -%}\
{{- '<|im_start|>assistant:' -}}\
{%- endif -%}";
    std::fs::write(temp_dir.join("chat_template.jinja"), chatml).expect("write chat template");

    // Shared system prompt: `<|im_start|>system:` (8) + 25 ASCII chars + `<|im_end|>` (1)
    // = 34 tokens -> boundary floor = 32 at page_size = 16.
    // User + assistant header = 23 tokens -> total prompt = 57 tokens -> store_depth = 48.
    // With 4 generated tokens, max visible = 61 <= 63 (fixture head_dim=32 unsplit limit).
    let shared_system = "SYSTEM_RULES_ALPHA_BETA_1";
    let make_req = |user_text: &str| GenerationRequest {
        messages: vec![
            Message::new(Role::System, shared_system),
            Message::new(Role::User, user_text),
        ],
        max_tokens: Some(4),
        sampling: SamplingOverrides {
            temperature: Some(0.0),
            do_sample: Some(false),
            ..Default::default()
        },
        seed: Some(0),
        ..GenerationRequest::from_user("")
    };

    let run_one = |engine: &Engine, req: GenerationRequest| -> String {
        let stream = engine.submit(req).expect("submit");
        let mut text = String::new();
        while let Some(event) = stream.next_event() {
            match event {
                StreamEvent::Chunk { text: chunk } => text.push_str(&chunk),
                StreamEvent::Done(_) => break,
                StreamEvent::Failed(err) => panic!("request failed: {err}"),
            }
        }
        text
    };

    let base_config = |prefix_cache: Option<PrefixCacheConfig>| EngineConfig {
        context: 128,
        queue_capacity: 4,
        max_concurrency: engine::GROUP_LIMIT,
        ignore_model_generation_config: true,
        overrides: SamplingOverrides::default(),
        prefix_cache,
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
    };

    // Uncached reference for Request 2.
    let uncached = Engine::open(&temp_dir, base_config(None)).expect("open uncached engine");
    let expected_b = run_one(&uncached, make_req("ask_B"));
    uncached.shutdown();

    // Cached engine: Request 1 stores checkpoints at [32 (system boundary), 48 (store_depth)],
    // Request 2 diverges after `<|im_end|>` and restores from the system boundary checkpoint.
    let cached = Engine::open(
        &temp_dir,
        base_config(Some(PrefixCacheConfig {
            page_size: 16,
            gdn_chunk: 1,
            hot_bytes: 64 * 1024 * 1024,
            ttl_ms: 60_000,
            admission_total_bytes: 128 * 1024 * 1024,
            admission_session_bytes: 128 * 1024 * 1024,
            salt: "e2e-boundary-test".to_string(),
            cold_dir: None,
            cold_disk_quota: None,
        })),
    )
    .expect("open cached engine");
    let _out_a = run_one(&cached, make_req("ask_A"));
    let actual_b = run_one(&cached, make_req("ask_B"));
    cached.shutdown();

    let _ = std::fs::remove_dir_all(&temp_dir);

    assert_eq!(
        actual_b, expected_b,
        "cached Engine diverging turn must produce identical greedy text to uncached Engine"
    );
}
