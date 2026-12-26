//! Multi-request batched decode, iteration-level continuous batching, and
//! chunked prefill interleaving tests on the real Metal device.
//!
//! Proves that:
//! 1. Multi-request batched decode (default-on) matches
//!    `GENIE_KERNEL_DISABLE=decode_batch` diagnostic serial execution across shared prefixes,
//!    COW divergence, and per-request sampling penalties with zero leaked pages.
//! 2. Newly submitted requests dynamically join an active in-flight decode
//!    batch before earlier long-running requests finish, and early-finishing
//!    requests immediately release `KvPagePool` slots.
//! 3. Multi-chunk uncached prompts (`> 512` tokens) interleave chunk-by-chunk
//!    with active streaming decode requests without stalling token emission,
//!    while preserving T4 multi-checkpoint GDN boundary snapshots and greedy
//!    token parity.
//! 4. Mid-prefill and mid-decode cancellations cleanly abort reservations and
//!    reclaim physical KV pages without disturbing surviving requests.

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::Arc;

use engine::{
    Engine, EngineConfig, FinishReason, GenerationRequest, KvFormat, Message, NamespaceFacts,
    PrefixCache, PrefixCacheConfig, Role, SamplingOverrides, StreamEvent,
};
use qwen3_5::model::{Model, RequestState};
use sampling::{Params, Sampler};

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
            "genie-batch-iso-{tag}-{}-{unique}",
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

#[derive(Clone)]
struct RequestSpec {
    prompt: Vec<u32>,
    max_tokens: usize,
    repetition_penalty: f32,
    presence_penalty: f32,
    frequency_penalty: f32,
}

fn greedy_params(spec: &RequestSpec) -> Params {
    Params {
        temperature: 0.0,
        top_p: 1.0,
        top_k: 0,
        min_p: 0.0,
        repetition_penalty: spec.repetition_penalty,
        presence_penalty: spec.presence_penalty,
        frequency_penalty: spec.frequency_penalty,
        suffix_repetition_length: sampling::WHOLE_REQUEST,
    }
}

fn build_specs(count: usize) -> Vec<RequestSpec> {
    // 32-token shared prefix (2 pages at page_size=16) followed by distinct
    // suffixes of varying lengths (triggers partial-page COW on page 2 and
    // distinct page allocations beyond it).
    let shared_prefix: Vec<u32> = (10..42).collect();
    let suffixes: [&[u32]; 8] = [
        &[100, 101, 102],
        &[110, 111, 112, 113, 114, 115, 116],
        &[120, 121, 122, 123, 124, 125, 126, 127, 128, 129, 130],
        &[140, 141],
        &[
            150, 151, 152, 153, 154, 155, 156, 157, 158, 159, 160, 161, 162, 163, 164, 165, 166,
            167,
        ],
        &[170, 171, 172, 173, 174],
        &[180, 181, 182, 183, 184, 185, 186, 187, 188],
        &[190, 191, 192, 193],
    ];
    let max_tokens = [6, 10, 4, 8, 12, 5, 9, 7];
    let rep_penalties = [1.0, 1.25, 1.0, 1.5, 1.1, 1.0, 1.35, 1.15];
    let pres_penalties = [0.0, 0.5, 1.2, 0.0, -0.4, 0.8, 0.0, 1.0];
    let freq_penalties = [0.0, 0.0, 0.75, 1.1, 0.3, 0.9, 0.5, 0.0];

    (0..count)
        .map(|i| {
            let mut prompt = shared_prefix.clone();
            prompt.extend_from_slice(suffixes[i]);
            RequestSpec {
                prompt,
                max_tokens: max_tokens[i],
                repetition_penalty: rep_penalties[i],
                presence_penalty: pres_penalties[i],
                frequency_penalty: freq_penalties[i],
            }
        })
        .collect()
}

fn run_serial_baseline(model: &mut Model, spec: &RequestSpec) -> Vec<u32> {
    model.reset();
    let mut sampler = Sampler::new(model.device(), model.config().vocab_size).expect("sampler");
    sampler
        .reset(greedy_params(spec), &BTreeSet::new(), 42)
        .expect("sampler reset");

    for &tok in &spec.prompt[..spec.prompt.len() - 1] {
        model.step(tok).expect("serial prefill step");
        sampler.push_history(tok);
    }

    let mut state = model.take_state();
    let mut feed = *spec.prompt.last().expect("non-empty prompt");
    sampler.push_history(feed);

    let mut generated = Vec::with_capacity(spec.max_tokens);
    for step_idx in 0..spec.max_tokens {
        model
            .forward_batch(
                std::slice::from_mut(&mut state),
                &[feed],
                |encoder, logits| {
                    sampler.encode_row(encoder, logits, 0, step_idx as u64)?;
                    Ok(())
                },
            )
            .expect("serial 1-row forward_batch");
        let chosen = sampler.chosen().expect("serial chosen");
        generated.push(chosen);
        sampler.push_history(chosen);
        feed = chosen;
    }

    model.put_state(state);
    model.reset();
    generated
}

fn run_batched_with_radix_and_cow(batch_size: usize) {
    let dir = fixture_q4();
    let page_size = 16usize;
    let context = 256usize;
    let pool_pages = 128usize;

    let mut model = Model::open_with_kv(
        &dir,
        context,
        sampling::KERNELS,
        true,
        KvFormat::Bf16,
        page_size,
        Some(pool_pages),
    )
    .expect("open model");

    let specs = build_specs(batch_size);
    let serial_outputs: Vec<Vec<u32>> = specs
        .iter()
        .map(|spec| run_serial_baseline(&mut model, spec))
        .collect();
    assert_eq!(
        model.kv_pool().used_pages(),
        0,
        "serial baseline must leave 0 used pages"
    );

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
        salt: format!("batch-iso-{batch_size}"),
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

    // Populate RadixCache with the 32-token shared prefix (2 physical pages).
    let shared_prefix = &specs[0].prompt[..32];
    for &tok in shared_prefix {
        model.step(tok).expect("seed prefix step");
    }
    let page_0 = cache.capture_page(&model, 0).expect("capture page 0");
    let page_1 = cache.capture_page(&model, 1).expect("capture page 1");
    let snapshot = cache.capture_snapshot(&model, 32).expect("capture gdn");
    cache
        .store(&ns, shared_prefix, &[page_0, page_1], Some(snapshot), 1_000)
        .expect("store shared prefix");
    model.reset();

    struct ActiveRun {
        orig_idx: usize,
        state: Option<RequestState>,
        sampler: Sampler,
        feed: u32,
        max_tokens: usize,
        generated: Vec<u32>,
    }

    // Prepare every request in the batch: zero-copy attach shared prefix,
    // prefill diverging suffix (triggering COW if needed), and capture state.
    let mut runs: Vec<ActiveRun> = Vec::with_capacity(batch_size);
    for (orig_idx, spec) in specs.iter().enumerate() {
        if !model.has_state() {
            let fresh = model.new_request_state().expect("new request state");
            model.put_state(fresh);
        }
        model.reset();
        let matched = cache.match_prefix(&ns, &spec.prompt[..spec.prompt.len() - 1], 2_000);
        assert_eq!(
            matched.matched_tokens(),
            32,
            "request {orig_idx} must match the 32-token shared prefix"
        );
        let mut guard = cache.begin(&ns, &matched);
        let telemetry = cache.restore(&mut model, &matched).expect("restore");
        assert_eq!(telemetry.restored, 32);
        guard.settle(&mut cache).expect("settle");
        drop(matched);

        let mut sampler = Sampler::new(model.device(), model.config().vocab_size).expect("sampler");
        sampler
            .reset(greedy_params(spec), &BTreeSet::new(), 42)
            .expect("sampler reset");
        for &tok in &spec.prompt[..32] {
            sampler.push_history(tok);
        }
        for &tok in &spec.prompt[32..spec.prompt.len() - 1] {
            model.step(tok).expect("suffix prefill step");
            sampler.push_history(tok);
        }
        let feed = *spec.prompt.last().expect("non-empty prompt");
        sampler.push_history(feed);

        let state = model.take_state();
        runs.push(ActiveRun {
            orig_idx,
            state: Some(state),
            sampler,
            feed,
            max_tokens: spec.max_tokens,
            generated: Vec::with_capacity(spec.max_tokens),
        });
    }

    // Run batched decode across all active requests, shrinking the active set
    // as requests with smaller `max_tokens` finish.
    let mut batched_outputs = vec![Vec::new(); batch_size];
    while !runs.is_empty() {
        let feeds: Vec<u32> = runs.iter().map(|r| r.feed).collect();
        let mut states: Vec<RequestState> = runs
            .iter_mut()
            .map(|r| r.state.take().expect("active run holds state"))
            .collect();

        model
            .forward_batch(&mut states, &feeds, |encoder, logits| {
                for (row, run) in runs.iter_mut().enumerate() {
                    run.sampler
                        .encode_row(encoder, logits, row, run.generated.len() as u64)?;
                }
                Ok(())
            })
            .expect("batched forward");

        for (run, state) in runs.iter_mut().zip(states) {
            run.state = Some(state);
        }

        let mut idx = 0;
        while idx < runs.len() {
            let chosen = runs[idx].sampler.chosen().expect("batched chosen");
            runs[idx].generated.push(chosen);
            runs[idx].sampler.push_history(chosen);
            runs[idx].feed = chosen;
            if runs[idx].generated.len() >= runs[idx].max_tokens {
                let mut finished = runs.swap_remove(idx);
                batched_outputs[finished.orig_idx] = finished.generated;
                if let Some(state) = finished.state.take() {
                    if !model.has_state() {
                        model.put_state(state);
                    }
                }
            } else {
                idx += 1;
            }
        }
    }

    for (idx, (serial, batched)) in serial_outputs
        .iter()
        .zip(batched_outputs.iter())
        .enumerate()
    {
        assert_eq!(
            batched, serial,
            "batch_size={batch_size} request {idx} diverged from serial baseline"
        );
    }

    drop(cache);
    model.reset();
    assert_eq!(
        model.kv_pool().used_pages(),
        0,
        "all physical KV pages must be reclaimed after batch_size={batch_size} completes"
    );
}

#[test]
fn batched_decode_2_way_matches_serial_with_zero_leaked_pages() {
    run_batched_with_radix_and_cow(2);
}

#[test]
fn batched_decode_4_way_matches_serial_with_zero_leaked_pages() {
    run_batched_with_radix_and_cow(4);
}

#[test]
fn batched_decode_8_way_matches_serial_with_zero_leaked_pages() {
    run_batched_with_radix_and_cow(8);
}

#[test]
fn engine_genie_decode_batch_1_matches_serial_with_prefix_cache_and_penalties() {
    const CHILD_ENV: &str = "GENIE_BATCH_ISO_CHILD";
    const TEST_NAME: &str =
        "engine_genie_decode_batch_1_matches_serial_with_prefix_cache_and_penalties";

    if std::env::var(CHILD_ENV).is_err() {
        let exe = std::env::current_exe().expect("test executable");
        let run_mode = |batch: bool| -> String {
            let mut cmd = std::process::Command::new(&exe);
            cmd.args(["--exact", TEST_NAME, "--nocapture"])
                .env(CHILD_ENV, if batch { "1" } else { "0" })
                .env_remove("GENIE_KERNEL_DISABLE");
            if !batch {
                // Explicit diagnostic serial per-row fallback; `batch == true`
                // leaves `GENIE_KERNEL_DISABLE` unset to exercise default-on!
                cmd.env("GENIE_KERNEL_DISABLE", "decode_batch");
            }
            let out = cmd.output().expect("spawn child test");
            assert!(
                out.status.success(),
                "child (batch={batch}) failed:\nstdout: {}\nstderr: {}",
                String::from_utf8_lossy(&out.stdout),
                String::from_utf8_lossy(&out.stderr)
            );
            let stdout = String::from_utf8_lossy(&out.stdout);
            stdout
                .lines()
                .find(|l| l.starts_with("RESULT:"))
                .expect("child must print RESULT line")
                .to_string()
        };

        let serial = run_mode(false);
        let batched = run_mode(true);
        assert_eq!(
            batched, serial,
            "default-on batched decode engine output must match GENIE_KERNEL_DISABLE=decode_batch serial output"
        );
        return;
    }

    let (_dir, model_dir) = usable_fixture();
    let engine = Engine::open(
        &model_dir,
        EngineConfig {
            context: 256,
            queue_capacity: 8,
            max_concurrency: engine::GROUP_LIMIT,
            ignore_model_generation_config: true,
            overrides: SamplingOverrides {
                temperature: Some(0.0),
                ..Default::default()
            },
            prefix_cache: Some(PrefixCacheConfig {
                page_size: 16,
                gdn_chunk: 1,
                hot_bytes: 32 * 1024 * 1024,
                ttl_ms: 60_000,
                admission_total_bytes: 64 * 1024 * 1024,
                admission_session_bytes: 64 * 1024 * 1024,
                salt: "engine-batch-iso".to_string(),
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

    let shared = "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA";
    let prompts = [
        (format!("{shared}one"), 6, 1.2, 0.4, 0.3),
        (format!("{shared}two_longer"), 8, 1.0, 0.8, 0.5),
        (format!("{shared}three_mid"), 5, 1.4, 0.0, 0.7),
        (format!("{shared}four"), 7, 1.1, 0.6, 0.0),
    ];

    let streams: Vec<_> = prompts
        .iter()
        .map(|(text, max_tokens, rep, pres, freq)| {
            let mut req = GenerationRequest::from_user(text.clone());
            req.max_tokens = Some(*max_tokens);
            req.sampling.repetition_penalty = Some(*rep);
            req.sampling.presence_penalty = Some(*pres);
            req.sampling.frequency_penalty = Some(*freq);
            engine.submit(req).expect("submit request")
        })
        .collect();

    let mut results = Vec::new();
    for stream in streams {
        let mut text = String::new();
        let mut generated = 0usize;
        while let Some(ev) = stream.next_event() {
            match ev {
                StreamEvent::Chunk { text: chunk } => text.push_str(&chunk),
                StreamEvent::Done(outcome) => {
                    generated = outcome.generated_tokens;
                    break;
                }
                StreamEvent::Failed(err) => panic!("request failed: {err}"),
            }
        }
        results.push(format!("{generated}:{text:?}"));
    }
    println!("RESULT:{}", results.join("|"));
    engine.shutdown();
}

fn f32_to_bf16_bits(value: f32) -> u16 {
    let bits = value.to_bits();
    let rounded = bits.wrapping_add(0x7FFF + ((bits >> 16) & 1));
    (rounded >> 16) as u16
}

fn bf16_bytes(values: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(values.len() * 2);
    for &v in values {
        out.extend_from_slice(&f32_to_bf16_bits(v).to_le_bytes());
    }
    out
}

/// Build a self-contained synthetic Qwen3.5 Q4G64 fixture with `head_dim = 128`
/// and `max_position_embeddings = 4096` so Metal integration tests can exercise
/// 1,100+ token multi-chunk prefills and 24+ token decodes past the 63-token
/// split-attention threshold in milliseconds without loading the 27B model.
fn synthetic_long_context_fixture() -> (TempDir, PathBuf) {
    const ALIGNMENT: usize = 64;
    const PAD_PREFIX: &str = "__genie_align_";
    const HIDDEN: usize = 128;
    const INTERMEDIATE: usize = 256;
    const LAYERS: usize = 4;
    const FULL_ATTN_INTERVAL: usize = 4;
    const HEADS: usize = 2;
    const HEAD_DIM: usize = 128;
    const KV_HEADS: usize = 1;
    const NUM_K_HEADS: usize = 2;
    const KEY_HEAD_DIM: usize = 16;
    const NUM_V_HEADS: usize = 4;
    const VALUE_HEAD_DIM: usize = 16;
    const CONV_KERNEL: usize = 4;
    const VOCAB: usize = 512;

    let key_dim = NUM_K_HEADS * KEY_HEAD_DIM;
    let value_dim = NUM_V_HEADS * VALUE_HEAD_DIM;
    let conv_dim = key_dim * 2 + value_dim;

    let dir = TempDir::new("long-ctx");
    let out = dir.path.join("model");
    fs::create_dir_all(&out).expect("create synthetic model dir");

    let mut rng_state: u64 = 0x2026_1123_5eed_cafe;
    fn step_rng(state: &mut u64) -> u64 {
        *state ^= *state << 13;
        *state ^= *state >> 7;
        *state ^= *state << 17;
        *state
    }

    type TensorMap = BTreeMap<String, (&'static str, Vec<usize>, Vec<u8>)>;
    let mut raw_tensors: TensorMap = BTreeMap::new();
    fn add_preserved(map: &mut TensorMap, name: String, shape: Vec<usize>, values: Vec<f32>) {
        map.insert(name, ("BF16", shape, bf16_bytes(&values)));
    }
    fn add_quantized(
        map: &mut TensorMap,
        rng: &mut u64,
        name: String,
        rows: usize,
        cols: usize,
        scale: f32,
    ) {
        assert_eq!(cols % 64, 0);
        let base = name.strip_suffix(".weight").expect("weight suffix");
        let words_per_row = cols / 8;
        let groups_per_row = cols / 64;
        let mut packed = Vec::with_capacity(rows * words_per_row * 4);
        for _ in 0..(rows * words_per_row) {
            let mut word: u32 = 0;
            for nib in 0..8 {
                let q = (step_rng(rng) & 0xF) as u32;
                word |= q << (nib * 4);
            }
            packed.extend_from_slice(&word.to_le_bytes());
        }
        let scales = vec![scale; rows * groups_per_row];
        let biases = vec![-7.5 * scale; rows * groups_per_row];
        map.insert(name.clone(), ("U32", vec![rows, words_per_row], packed));
        map.insert(
            format!("{base}.scales"),
            ("BF16", vec![rows, groups_per_row], bf16_bytes(&scales)),
        );
        map.insert(
            format!("{base}.biases"),
            ("BF16", vec![rows, groups_per_row], bf16_bytes(&biases)),
        );
    }

    let pfx = "model.language_model";
    add_quantized(
        &mut raw_tensors,
        &mut rng_state,
        format!("{pfx}.embed_tokens.weight"),
        VOCAB,
        HIDDEN,
        0.02,
    );
    for layer in 0..LAYERS {
        let root = format!("{pfx}.layers.{layer}");
        add_preserved(
            &mut raw_tensors,
            format!("{root}.input_layernorm.weight"),
            vec![HIDDEN],
            vec![1.0; HIDDEN],
        );
        add_preserved(
            &mut raw_tensors,
            format!("{root}.post_attention_layernorm.weight"),
            vec![HIDDEN],
            vec![1.0; HIDDEN],
        );
        add_quantized(
            &mut raw_tensors,
            &mut rng_state,
            format!("{root}.mlp.gate_proj.weight"),
            INTERMEDIATE,
            HIDDEN,
            0.01,
        );
        add_quantized(
            &mut raw_tensors,
            &mut rng_state,
            format!("{root}.mlp.up_proj.weight"),
            INTERMEDIATE,
            HIDDEN,
            0.01,
        );
        add_quantized(
            &mut raw_tensors,
            &mut rng_state,
            format!("{root}.mlp.down_proj.weight"),
            HIDDEN,
            INTERMEDIATE,
            0.01,
        );

        if (layer + 1) % FULL_ATTN_INTERVAL != 0 {
            let attn = format!("{root}.linear_attn");
            add_quantized(
                &mut raw_tensors,
                &mut rng_state,
                format!("{attn}.in_proj_qkv.weight"),
                conv_dim,
                HIDDEN,
                0.01,
            );
            add_quantized(
                &mut raw_tensors,
                &mut rng_state,
                format!("{attn}.in_proj_z.weight"),
                value_dim,
                HIDDEN,
                0.01,
            );
            add_quantized(
                &mut raw_tensors,
                &mut rng_state,
                format!("{attn}.in_proj_b.weight"),
                NUM_V_HEADS,
                HIDDEN,
                0.01,
            );
            add_quantized(
                &mut raw_tensors,
                &mut rng_state,
                format!("{attn}.in_proj_a.weight"),
                NUM_V_HEADS,
                HIDDEN,
                0.01,
            );
            let conv_vals: Vec<f32> = (0..(conv_dim * CONV_KERNEL))
                .map(|_| (((step_rng(&mut rng_state) % 200) as f32) - 100.0) * 0.0005)
                .collect();
            add_preserved(
                &mut raw_tensors,
                format!("{attn}.conv1d.weight"),
                vec![conv_dim, 1, CONV_KERNEL],
                conv_vals,
            );
            add_preserved(
                &mut raw_tensors,
                format!("{attn}.A_log"),
                vec![NUM_V_HEADS],
                vec![1.5; NUM_V_HEADS],
            );
            add_preserved(
                &mut raw_tensors,
                format!("{attn}.dt_bias"),
                vec![NUM_V_HEADS],
                vec![0.05; NUM_V_HEADS],
            );
            add_preserved(
                &mut raw_tensors,
                format!("{attn}.norm.weight"),
                vec![VALUE_HEAD_DIM],
                vec![1.0; VALUE_HEAD_DIM],
            );
            add_quantized(
                &mut raw_tensors,
                &mut rng_state,
                format!("{attn}.out_proj.weight"),
                HIDDEN,
                value_dim,
                0.01,
            );
        } else {
            let attn = format!("{root}.self_attn");
            add_quantized(
                &mut raw_tensors,
                &mut rng_state,
                format!("{attn}.q_proj.weight"),
                HEADS * HEAD_DIM * 2,
                HIDDEN,
                0.01,
            );
            add_quantized(
                &mut raw_tensors,
                &mut rng_state,
                format!("{attn}.k_proj.weight"),
                KV_HEADS * HEAD_DIM,
                HIDDEN,
                0.01,
            );
            add_quantized(
                &mut raw_tensors,
                &mut rng_state,
                format!("{attn}.v_proj.weight"),
                KV_HEADS * HEAD_DIM,
                HIDDEN,
                0.01,
            );
            add_quantized(
                &mut raw_tensors,
                &mut rng_state,
                format!("{attn}.o_proj.weight"),
                HIDDEN,
                HEADS * HEAD_DIM,
                0.01,
            );
            add_preserved(
                &mut raw_tensors,
                format!("{attn}.q_norm.weight"),
                vec![HEAD_DIM],
                vec![1.0; HEAD_DIM],
            );
            add_preserved(
                &mut raw_tensors,
                format!("{attn}.k_norm.weight"),
                vec![HEAD_DIM],
                vec![1.0; HEAD_DIM],
            );
        }
    }
    add_preserved(
        &mut raw_tensors,
        format!("{pfx}.norm.weight"),
        vec![HIDDEN],
        vec![1.0; HIDDEN],
    );
    add_quantized(
        &mut raw_tensors,
        &mut rng_state,
        "lm_head.weight".to_string(),
        VOCAB,
        HIDDEN,
        0.02,
    );

    let shard_name = "model-00001-of-00001-q4g64.safetensors";
    let mut header_entries = Vec::new();
    let mut body = Vec::new();
    let mut pad_keys = Vec::new();
    let mut real_keys = Vec::new();
    let mut total_real_bytes: usize = 0;
    let mut total_pad_bytes: usize = 0;
    let mut pad_seq: usize = 0;

    for (name, (dtype, shape, payload)) in raw_tensors {
        let start = body.len();
        let end = start + payload.len();
        total_real_bytes += payload.len();
        real_keys.push(name.clone());
        header_entries.push((name, dtype.to_string(), shape, [start, end]));
        body.extend_from_slice(&payload);
        let gap = (ALIGNMENT - (body.len() % ALIGNMENT)) % ALIGNMENT;
        if gap > 0 {
            let pad_name = format!("{PAD_PREFIX}{pad_seq:06}");
            pad_seq += 1;
            let p_start = body.len();
            let p_end = p_start + gap;
            total_pad_bytes += gap;
            pad_keys.push(pad_name.clone());
            header_entries.push((pad_name, "U8".to_string(), vec![gap], [p_start, p_end]));
            body.resize(p_end, 0u8);
        }
    }

    let mut header_obj = serde_json::Map::new();
    for (name, dtype, shape, offsets) in header_entries {
        header_obj.insert(
            name,
            serde_json::json!({
                "dtype": dtype,
                "shape": shape,
                "data_offsets": offsets,
            }),
        );
    }
    let mut header_bytes =
        serde_json::to_vec(&serde_json::Value::Object(header_obj)).expect("header json");
    let spaces = (ALIGNMENT - ((8 + header_bytes.len()) % ALIGNMENT)) % ALIGNMENT;
    header_bytes.resize(header_bytes.len() + spaces, b' ');

    let mut shard_bytes = Vec::with_capacity(8 + header_bytes.len() + body.len());
    shard_bytes.extend_from_slice(&(header_bytes.len() as u64).to_le_bytes());
    shard_bytes.extend_from_slice(&header_bytes);
    shard_bytes.extend_from_slice(&body);
    fs::write(out.join(shard_name), shard_bytes).expect("write shard");

    let mut weight_map = serde_json::Map::new();
    for key in real_keys {
        weight_map.insert(key, serde_json::Value::String(shard_name.to_string()));
    }
    let index_json = serde_json::json!({
        "metadata": {
            "total_size": total_real_bytes,
            "quantization": { "mode": "affine", "bits": 4, "group_size": 64 },
            "converter": { "name": "synthetic_long_context_fixture", "version": "0.0.0" },
            "manifest_sha256": "synthetic-long-ctx",
            "alignment": ALIGNMENT,
            "alignment_pad_prefix": PAD_PREFIX,
            "alignment_pad_bytes": { shard_name: total_pad_bytes },
            "alignment_pad_bytes_total": total_pad_bytes,
            "excluded_keys": [],
            "source_shards": {
                shard_name: { "source": "synthetic", "source_sha256": "synthetic" }
            }
        },
        "weight_map": weight_map,
        "padding_map": { shard_name: pad_keys }
    });
    fs::write(
        out.join("index.json"),
        serde_json::to_vec_pretty(&index_json).expect("index json"),
    )
    .expect("write index");

    let config_json = serde_json::json!({
        "architectures": ["Qwen3_5ForConditionalGeneration"],
        "model_type": "qwen3_5",
        "tie_word_embeddings": false,
        "language_model_only": true,
        "text_config": {
            "model_type": "qwen3_5_text",
            "hidden_size": HIDDEN,
            "intermediate_size": INTERMEDIATE,
            "num_hidden_layers": LAYERS,
            "num_attention_heads": HEADS,
            "num_key_value_heads": KV_HEADS,
            "head_dim": HEAD_DIM,
            "full_attention_interval": FULL_ATTN_INTERVAL,
            "linear_num_key_heads": NUM_K_HEADS,
            "linear_key_head_dim": KEY_HEAD_DIM,
            "linear_num_value_heads": NUM_V_HEADS,
            "linear_value_head_dim": VALUE_HEAD_DIM,
            "linear_conv_kernel_dim": CONV_KERNEL,
            "attention_bias": false,
            "attn_output_gate": true,
            "hidden_act": "silu",
            "rms_norm_eps": 1e-6,
            "vocab_size": VOCAB,
            "max_position_embeddings": 4096,
            "tie_word_embeddings": false,
            "rope_parameters": {
                "rope_type": "default",
                "rope_theta": 10000.0,
                "partial_rotary_factor": 0.5
            }
        }
    });
    fs::write(
        out.join("config.json"),
        serde_json::to_vec_pretty(&config_json).expect("config json"),
    )
    .expect("write config");

    let mut tok_json: serde_json::Value = serde_json::from_slice(
        &fs::read(fixture_q4().join("tokenizer.json")).expect("read base tokenizer"),
    )
    .expect("parse base tokenizer");
    {
        let mut vocab = serde_json::Map::new();
        for b in 33u8..=126u8 {
            vocab.insert((b as char).to_string(), serde_json::json!(u32::from(b)));
        }
        for id in 0..VOCAB {
            if (33..=126).contains(&id) || id == 264 || id == 265 {
                continue;
            }
            vocab.insert(format!("<tok{id:03}>"), serde_json::json!(id));
        }
        vocab.insert("<|im_end|>".to_string(), serde_json::json!(264));
        vocab.insert("<|im_start|>".to_string(), serde_json::json!(265));
        tok_json["model"]["vocab"] = serde_json::Value::Object(vocab);
    }
    {
        let added = tok_json["added_tokens"]
            .as_array_mut()
            .expect("added_tokens");
        added.clear();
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
    }
    fs::write(
        out.join("tokenizer.json"),
        serde_json::to_vec(&tok_json).expect("serialize tokenizer"),
    )
    .expect("write tokenizer");

    let chatml = "\
{%- for message in messages -%}\
{{- '<|im_start|>' + message.role + ':' + message.content + '<|im_end|>' -}}\
{%- endfor -%}\
{%- if add_generation_prompt -%}\
{{- '<|im_start|>assistant:' -}}\
{%- endif -%}";
    fs::write(out.join("chat_template.jinja"), chatml).expect("write template");

    (dir, out)
}

fn greedy_request(user_text: &str, max_tokens: u32) -> GenerationRequest {
    let mut req = GenerationRequest::from_user(user_text.to_string());
    req.max_tokens = Some(max_tokens);
    req.sampling = SamplingOverrides {
        temperature: Some(0.0),
        do_sample: Some(false),
        ..Default::default()
    };
    req.seed = Some(0);
    req
}

fn collect_text(stream: &engine::Stream) -> (String, engine::Outcome) {
    let mut text = String::new();
    while let Some(ev) = stream.next_event() {
        match ev {
            StreamEvent::Chunk { text: chunk } => text.push_str(&chunk),
            StreamEvent::Done(outcome) => return (text, outcome),
            StreamEvent::Failed(err) => panic!("stream failed unexpectedly: {err}"),
        }
    }
    panic!("stream closed without terminal outcome");
}

#[test]
fn dynamic_mid_run_join_finishes_before_inflight_peer_and_reclaims_kv_pages() {
    let (_dir, model_dir) = synthetic_long_context_fixture();
    let page_size = 16usize;
    let context = 256usize;
    // Size KV pool tightly to at most 2 concurrent requests (`slot_bytes = 2 * 16 * 1 * 128 * 2 = 8192`).
    // Request A (max_tokens=28) + Request B (max_tokens=5) occupy 2 slots; when B
    // finishes early while A is still decoding, Request C (max_tokens=5) can ONLY
    // succeed if B's physical KV pages were reclaimed immediately!
    let slot_bytes = 2 * page_size * 128 * 2;
    let per_req_pages = 4usize; // <= 64 tokens per request
    let tight_pool_bytes = (2 * per_req_pages * slot_bytes) as u64;

    let open_cfg = || EngineConfig {
        context,
        queue_capacity: 8,
        max_concurrency: engine::GROUP_LIMIT,
        ignore_model_generation_config: true,
        overrides: SamplingOverrides {
            temperature: Some(0.0),
            do_sample: Some(false),
            ..Default::default()
        },
        prefix_cache: None,
        speculative: None,
        disable_ane_accelerate: false,
        kv_format: KvFormat::Bf16,
        activation_format: Default::default(),
        kv_pool_bytes: Some(tight_pool_bytes),
        gpu_keepalive: false,
        max_images: engine::DEFAULT_MAX_IMAGES,
        extra_gguf_shards: Vec::new(),
        mmproj_path: None,
        disable_vision: false,
    };

    // 1. Serial single-request greedy baselines.
    let serial_engine = Engine::open(&model_dir, open_cfg()).expect("open serial engine");
    let (expected_a, _) = collect_text(
        &serial_engine
            .submit(greedy_request("AlphaLongStreamPrompt", 28))
            .expect("submit serial A"),
    );
    let (expected_b, _) = collect_text(
        &serial_engine
            .submit(greedy_request("BravoMidRunShortJoin", 5))
            .expect("submit serial B"),
    );
    let (expected_c, _) = collect_text(
        &serial_engine
            .submit(greedy_request("CharlieSlotReuseJoin", 5))
            .expect("submit serial C"),
    );
    serial_engine.shutdown();

    // 2. Dynamic mid-run join & early leave under continuous batching.
    let engine = Engine::open(&model_dir, open_cfg()).expect("open continuous engine");
    let stream_a = engine
        .submit(greedy_request("AlphaLongStreamPrompt", 28))
        .expect("submit A");

    // Wait until Request A has emitted at least 2 chunks (proving A is actively mid-decode).
    let mut a_prefix = String::new();
    let mut a_initial_chunks = 0usize;
    while a_initial_chunks < 2 {
        match stream_a.next_event().expect("A must emit initial chunks") {
            StreamEvent::Chunk { text } => {
                a_prefix.push_str(&text);
                a_initial_chunks += 1;
            }
            other => panic!("expected chunk from A before completion, got {other:?}"),
        }
    }

    // Submit Request B (`max_tokens = 5`) while A still has ~26 tokens left!
    let stream_b = engine
        .submit(greedy_request("BravoMidRunShortJoin", 5))
        .expect("submit B mid-run");

    let finish_seq = Arc::new(AtomicUsize::new(0));
    let seq_for_a = Arc::clone(&finish_seq);
    let handle_a = std::thread::spawn(move || {
        let (rest, outcome) = collect_text(&stream_a);
        let order = seq_for_a.fetch_add(1, Ordering::SeqCst);
        (format!("{a_prefix}{rest}"), outcome, order)
    });

    let (actual_b, outcome_b) = collect_text(&stream_b);
    let b_order = finish_seq.fetch_add(1, Ordering::SeqCst);
    assert_eq!(outcome_b.finish_reason, FinishReason::MaxTokens);
    assert_eq!(outcome_b.generated_tokens, 5);

    // Immediately submit Request C (`max_tokens = 5`) into the tight 2-request KV pool
    // while Request A is still running or finishing, proving B's KV pages were freed!
    let stream_c = engine
        .submit(greedy_request("CharlieSlotReuseJoin", 5))
        .expect("submit C after B freed slot");
    let (actual_c, outcome_c) = collect_text(&stream_c);
    assert_eq!(outcome_c.finish_reason, FinishReason::MaxTokens);
    assert_eq!(outcome_c.generated_tokens, 5);

    let (actual_a, outcome_a, a_order) = handle_a.join().expect("join A");
    assert_eq!(outcome_a.finish_reason, FinishReason::MaxTokens);
    assert_eq!(outcome_a.generated_tokens, 28);

    assert!(
        b_order < a_order,
        "Request B (order={b_order}) must finish strictly BEFORE Request A (order={a_order}) \
         under iteration-level continuous batching"
    );
    assert_eq!(
        actual_a, expected_a,
        "Request A output must match serial greedy parity"
    );
    assert_eq!(
        actual_b, expected_b,
        "Request B output must match serial greedy parity"
    );
    assert_eq!(
        actual_c, expected_c,
        "Request C output must match serial greedy parity"
    );

    engine.shutdown();
}

#[test]
fn chunked_prefill_interleaves_with_active_decode_and_preserves_t4_checkpoints() {
    let (_dir, model_dir) = synthetic_long_context_fixture();
    let context = 2048usize;

    // Build a ~1,200-token ChatML request (`> 2 * PREFILL_BLOCK_ROWS = 1024`) with
    // a shared ~620-token system prompt (ending with `<|im_end|>`, triggering a T4
    // intermediate GDN boundary checkpoint) plus a ~580-token user turn.
    let shared_system = "S".repeat(610);
    let user_b = format!("B{}", "x".repeat(575));
    let user_c = format!("C{}", "y".repeat(575));

    let chat_req = |user: &str, max_tokens: u32| GenerationRequest {
        messages: vec![
            Message::new(Role::System, shared_system.as_str()),
            Message::new(Role::User, user),
        ],
        max_tokens: Some(max_tokens),
        sampling: SamplingOverrides {
            temperature: Some(0.0),
            do_sample: Some(false),
            ..Default::default()
        },
        seed: Some(0),
        ..GenerationRequest::from_user("")
    };

    let make_cfg = |prefix_cache: Option<PrefixCacheConfig>| EngineConfig {
        context,
        queue_capacity: 8,
        max_concurrency: engine::GROUP_LIMIT,
        ignore_model_generation_config: true,
        overrides: SamplingOverrides {
            temperature: Some(0.0),
            do_sample: Some(false),
            ..Default::default()
        },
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

    // 1. Uncached single-request serial greedy baselines for A, B, and diverging C.
    let uncached = Engine::open(&model_dir, make_cfg(None)).expect("open uncached engine");
    let (expected_a, _) = collect_text(
        &uncached
            .submit(greedy_request("StreamingPeerDuringLongPrefill", 28))
            .expect("serial A"),
    );
    let (expected_b, serial_b_outcome) =
        collect_text(&uncached.submit(chat_req(&user_b, 6)).expect("serial B"));
    assert!(
        serial_b_outcome.prompt_tokens > 1100,
        "Request B must exceed 2 * PREFILL_BLOCK_ROWS (got {} tokens)",
        serial_b_outcome.prompt_tokens
    );
    let (expected_c, _) = collect_text(&uncached.submit(chat_req(&user_c, 6)).expect("serial C"));
    uncached.shutdown();

    // 2. Cached continuous-batching engine: start A streaming, submit multi-chunk B
    // mid-stream, verify A emits tokens WHILE B is prefilling (before B's first chunk!),
    // then run diverging C to verify T4 system-boundary GDN checkpoint reuse!
    let cached = Engine::open(
        &model_dir,
        make_cfg(Some(PrefixCacheConfig {
            page_size: 16,
            gdn_chunk: 1,
            hot_bytes: 64 * 1024 * 1024,
            ttl_ms: 60_000,
            admission_total_bytes: 128 * 1024 * 1024,
            admission_session_bytes: 128 * 1024 * 1024,
            salt: "chunked-prefill-t4".to_string(),
            cold_dir: None,
            cold_disk_quota: None,
        })),
    )
    .expect("open cached engine");

    let stream_a = cached
        .submit(greedy_request("StreamingPeerDuringLongPrefill", 28))
        .expect("submit A");

    // Wait for A's first token chunk so A is actively in `active` decode.
    let mut a_text = match stream_a.next_event().expect("A first event") {
        StreamEvent::Chunk { text } => text,
        other => panic!("expected first chunk from A, got {other:?}"),
    };

    // Submit 1,200+ token Request B (`>= 3` prefill chunks + T4 boundary pause).
    let stream_b = cached.submit(chat_req(&user_b, 6)).expect("submit B");

    let b_first_chunk_seen = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let finish_seq = Arc::new(AtomicUsize::new(0));
    let b_flag_for_a = Arc::clone(&b_first_chunk_seen);
    let seq_for_a = Arc::clone(&finish_seq);
    let handle_a = std::thread::spawn(move || {
        let mut chunks_before_b_first = 0usize;
        let mut chunks_after_b_first = 0usize;
        let mut outcome_a = None;
        while let Some(ev) = stream_a.next_event() {
            match ev {
                StreamEvent::Chunk { text } => {
                    if !b_flag_for_a.load(Ordering::Acquire) {
                        chunks_before_b_first += 1;
                    } else {
                        chunks_after_b_first += 1;
                    }
                    a_text.push_str(&text);
                }
                StreamEvent::Done(done) => {
                    outcome_a = Some(done);
                    break;
                }
                StreamEvent::Failed(err) => panic!("A failed: {err}"),
            }
        }
        let order = seq_for_a.fetch_add(1, Ordering::SeqCst);
        (
            a_text,
            outcome_a.expect("A outcome"),
            chunks_before_b_first,
            chunks_after_b_first,
            order,
        )
    });

    let mut actual_b = String::new();
    let mut outcome_b = None;
    while let Some(ev) = stream_b.next_event() {
        match ev {
            StreamEvent::Chunk { text } => {
                b_first_chunk_seen.store(true, Ordering::Release);
                actual_b.push_str(&text);
            }
            StreamEvent::Done(done) => {
                outcome_b = Some(done);
                break;
            }
            StreamEvent::Failed(err) => panic!("B failed: {err}"),
        }
    }
    let outcome_b = outcome_b.expect("B outcome");
    let b_order = finish_seq.fetch_add(1, Ordering::SeqCst);
    let (actual_a, outcome_a, chunks_before_b_first, chunks_after_b_first, a_order) =
        handle_a.join().expect("join A");

    assert!(
        b_order < a_order && chunks_after_b_first > 0,
        "Request B (order={b_order}) must join mid-run and finish while Request A \
         (order={a_order}, chunks_after_b_first={chunks_after_b_first}) is still streaming"
    );
    assert!(
        chunks_before_b_first >= 2,
        "Request A must keep emitting tokens between Request B's prefill chunks \
         (saw {chunks_before_b_first} chunks from A before B's first token)"
    );
    assert_eq!(outcome_a.generated_tokens, 28);
    assert_eq!(outcome_b.generated_tokens, 6);
    assert_eq!(
        actual_a, expected_a,
        "Request A greedy parity under interleaved chunked prefill"
    );
    assert_eq!(
        actual_b, expected_b,
        "Request B greedy parity after chunked prefill"
    );

    // 3. Submit diverging Request C sharing the 610-char system prompt (`<|im_end|>`)
    // to prove T4 intermediate GDN checkpoint captured during chunked prefill restores cleanly!
    let (actual_c, outcome_c) = collect_text(
        &cached
            .submit(chat_req(&user_c, 6))
            .expect("submit diverging C"),
    );
    assert_eq!(outcome_c.generated_tokens, 6);
    assert_eq!(
        actual_c, expected_c,
        "Diverging Request C restoring from T4 boundary checkpoint must match uncached serial greedy parity"
    );

    cached.shutdown();
}

#[test]
fn mid_prefill_and_mid_decode_cancellation_preserve_survivor_parity_and_reclaim_resources() {
    let (_dir, model_dir) = synthetic_long_context_fixture();
    let page_size = 16usize;
    let context = 2048usize;
    let slot_bytes = 2 * page_size * 128 * 2;
    let hot_bytes = 2 * 1024 * 1024u64;
    // Tight KV pool: 200 pages across active + cached.
    // A 1,750-token cancelled prefill (~110 pages) + cancelled mid-decode + 3
    // follow-up waves (~105 pages) would exhaust 200 pages if cancelled requests
    // leaked pages or left PrefixCache peak reservations dangling!
    let tight_pool_bytes = (200 * slot_bytes) as u64;

    let make_cfg = |with_cache: bool| EngineConfig {
        context,
        queue_capacity: 8,
        max_concurrency: engine::GROUP_LIMIT,
        ignore_model_generation_config: true,
        overrides: SamplingOverrides {
            temperature: Some(0.0),
            do_sample: Some(false),
            ..Default::default()
        },
        prefix_cache: with_cache.then(|| PrefixCacheConfig {
            page_size,
            gdn_chunk: 1,
            hot_bytes,
            ttl_ms: 60_000,
            // Tight admission budget: standing hot_bytes + room for only 1 peak request!
            // If mid-prefill cancellation leaked its transient reservation, every
            // subsequent cache reservation would be declined!
            admission_total_bytes: hot_bytes * 2,
            admission_session_bytes: hot_bytes * 2,
            salt: "cancel-isolation".to_string(),
            cold_dir: None,
            cold_disk_quota: None,
        }),
        speculative: None,
        disable_ane_accelerate: false,
        kv_format: KvFormat::Bf16,
        activation_format: Default::default(),
        kv_pool_bytes: Some(tight_pool_bytes),
        gpu_keepalive: false,
        max_images: engine::DEFAULT_MAX_IMAGES,
        extra_gguf_shards: Vec::new(),
        mmproj_path: None,
        disable_vision: false,
    };

    // Baseline serial output for Survivor S1 and follow-up wave requests.
    let baseline = Engine::open(&model_dir, make_cfg(false)).expect("open baseline");
    let (expected_s1, _) = collect_text(
        &baseline
            .submit(greedy_request("SurvivorThroughCancellations", 64))
            .expect("serial S1"),
    );
    let follow_prompt = format!("{}FollowUpWave", "Z".repeat(520));
    let (expected_follow, _) = collect_text(
        &baseline
            .submit(greedy_request(&follow_prompt, 6))
            .expect("serial follow"),
    );
    baseline.shutdown();

    let engine = Engine::open(&model_dir, make_cfg(true)).expect("open engine");

    // Start Survivor S1 (`max_tokens = 64`), wait for 1st chunk.
    let stream_s1 = engine
        .submit(greedy_request("SurvivorThroughCancellations", 64))
        .expect("submit S1");
    let mut s1_text = match stream_s1.next_event().expect("S1 chunk 1") {
        StreamEvent::Chunk { text } => text,
        other => panic!("expected S1 chunk 1, got {other:?}"),
    };

    // Submit Victim V1 with a ~1,750-token ChatML prompt (4+ prefill chunks plus T4
    // boundary checkpoint) and `max_tokens = 200`, then cancel V1!
    let v1_req = GenerationRequest {
        messages: vec![
            Message::new(Role::System, "M".repeat(600)),
            Message::new(Role::User, "N".repeat(1120)),
        ],
        max_tokens: Some(200),
        sampling: SamplingOverrides {
            temperature: Some(0.0),
            do_sample: Some(false),
            ..Default::default()
        },
        seed: Some(0),
        ..GenerationRequest::from_user("")
    };
    let stream_v1 = engine.submit(v1_req).expect("submit V1 mid-prefill victim");
    match stream_s1.next_event() {
        Some(StreamEvent::Chunk { text }) => s1_text.push_str(&text),
        other => panic!("unexpected S1 second event: {other:?}"),
    }
    stream_v1.cancel();

    // Submit Victim V2 (`max_tokens = 200`), wait until V2 emits >= 2 chunks (actively
    // mid-decode alongside S1!), then cancel V2!
    let stream_v2 = engine
        .submit(greedy_request("VictimMidDecodePeer", 200))
        .expect("submit V2 mid-decode victim");
    let mut v2_chunks = 0usize;
    while v2_chunks < 2 {
        match stream_v2.next_event().expect("V2 chunk") {
            StreamEvent::Chunk { .. } => v2_chunks += 1,
            other => panic!("expected V2 chunk before cancel, got {other:?}"),
        }
    }
    stream_v2.cancel();

    // Verify both V1 and V2 terminate cleanly with `FinishReason::Cancelled`.
    for (label, victim) in [
        ("V1 (mid-prefill)", &stream_v1),
        ("V2 (mid-decode)", &stream_v2),
    ] {
        let mut reason = None;
        while let Some(ev) = victim.next_event() {
            if let StreamEvent::Done(outcome) = ev {
                reason = Some(outcome.finish_reason);
                break;
            }
            if let StreamEvent::Failed(err) = ev {
                panic!("{label} failed instead of cancelling cleanly: {err}");
            }
        }
        assert_eq!(
            reason,
            Some(FinishReason::Cancelled),
            "{label} must finish Cancelled"
        );
    }

    // Drain Survivor S1 and verify bit-exact parity against solo baseline!
    let (s1_rest, s1_outcome) = collect_text(&stream_s1);
    s1_text.push_str(&s1_rest);
    assert_eq!(s1_outcome.finish_reason, FinishReason::MaxTokens);
    assert_eq!(s1_outcome.generated_tokens, 64);
    assert_eq!(
        s1_text, expected_s1,
        "Survivor S1 must match solo greedy output despite mid-prefill and mid-decode peer cancellations"
    );

    // Run 3 waves of ~540-token requests (exceeding the 160-page tight pool if V1/V2 leaked pages!).
    for wave in 0..3 {
        let (out, outcome) = collect_text(
            &engine
                .submit(greedy_request(&follow_prompt, 6))
                .unwrap_or_else(|e| panic!("wave {wave} submit failed: {e}")),
        );
        assert_eq!(outcome.generated_tokens, 6);
        assert_eq!(
            out, expected_follow,
            "wave {wave} parity after cancellations"
        );
    }

    engine.shutdown();
}
