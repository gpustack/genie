//! End-to-end integration tests for Fast Hybrid DFlash2:
//! 1. Uncapped speculative text prefill (`> block_size` and `> sliding_window`)
//!    with trailing DFlash2 ring context commits.
//! 2. GPU GDN deferred state commit (`forward_block_speculative`, zero 144 MB
//!    CPU snapshot/restore and zero 64-layer single-token replay) across zero,
//!    partial, full, and consecutive partial acceptances, plus clean flush into
//!    `forward_batch` and `capture_gated_delta`.
//! 3. Single-sync batched verify row draws for greedy / penalty-neutral requests
//!    and sequential per-row fallback when dynamic repetition penalties are set.
//! 4. Seamless 1-stream DFlash2 ↔ multi-request `forward_batch` auto-switching
//!    under concurrent load with exact greedy parity and zero leaked KV pages.

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use engine::{
    Engine, EngineConfig, FinishReason, GenerationRequest, KvFormat, PrefixCacheConfig,
    SamplingOverrides, SpeculativeConfig, StreamEvent,
};
use qwen3_5::model::Model;
use qwen3_5::prefix::{capture_gated_delta, StateLayout};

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
            "genie-spec-switch-{tag}-{}-{unique}",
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

fn usable_target_and_drafter() -> (TempDir, PathBuf, PathBuf) {
    let dir = TempDir::new("pair");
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

    let drafter = dir.path.join("drafter");
    write_synthetic_dflash2(&drafter);
    (dir, target, drafter)
}

fn write_synthetic_dflash2(out: &Path) {
    fs::create_dir_all(out).expect("drafter dir");
    const HIDDEN: usize = 128;
    const INTERMEDIATE: usize = 256;
    const Q_DIM: usize = 4096;
    const KV_DIM: usize = 1024;
    const HEAD_DIM: usize = 128;
    const VOCAB: usize = 512;
    const SELECTOR_RANK: usize = 32;
    const DYNAMIC_WIDTH: usize = 2 * 2 * (HIDDEN / 16); // stages(2) * taps(2) * groups(8) = 32

    let config_json = serde_json::json!({
        "hidden_size": HIDDEN,
        "intermediate_size": INTERMEDIATE,
        "num_hidden_layers": 1,
        "num_target_layers": 4,
        "vocab_size": VOCAB,
        "is_causal": false,
        "sliding_window": 16,
        "num_attention_heads": 32,
        "num_key_value_heads": 8,
        "rope_parameters": {
            "rope_theta": 10000.0,
            "rope_type": "default"
        },
        "dflash_config": {
            "block_size": 8,
            "conv_group_size": 16,
            "conv_kernel_size": 2,
            "selector_rank": SELECTOR_RANK,
            "selector_top_k": 8,
            "target_layer_ids": [0, 3],
            "mask_token_id": 511
        },
        "quantization_config": {
            "fmt": "e4m3",
            "quant_method": "fp8",
            "scale_fmt": "float",
            "weight_block_size": [128, 128],
            "modules_to_not_convert": [
                "fc",
                "candidate_selector",
                "attention_conv.kernel_projection",
                "mlp_conv.kernel_projection"
            ]
        }
    });
    fs::write(
        out.join("config.json"),
        serde_json::to_vec_pretty(&config_json).expect("drafter config"),
    )
    .expect("write drafter config");

    fn bf16_bytes(values: &[f32]) -> Vec<u8> {
        values
            .iter()
            .flat_map(|v| ((v.to_bits() >> 16) as u16).to_le_bytes())
            .collect()
    }

    fn patterned_bf16(len: usize, scale: f32, salt: u32) -> Vec<u8> {
        let mut s = 0x9e37_79b9u32 ^ salt;
        let vals: Vec<f32> = (0..len)
            .map(|_| {
                s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                (((s >> 16) as f32 / 32_768.0) - 1.0) * scale
            })
            .collect();
        bf16_bytes(&vals)
    }

    type TensorEntry = (&'static str, Vec<usize>, Vec<u8>);
    let mut tensors: BTreeMap<String, TensorEntry> = BTreeMap::new();

    fn add_fp8(
        tensors: &mut BTreeMap<String, TensorEntry>,
        name: &str,
        rows: usize,
        cols: usize,
        salt: u32,
    ) {
        let mut s = 0x1234_5678u32 ^ salt;
        let body: Vec<u8> = (0..(rows * cols))
            .map(|_| {
                s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                // Safe finite E4M3 codes (`0x18..=0x38`).
                0x18 + ((s >> 24) as u8 % 0x20)
            })
            .collect();
        let grid_r = rows.div_ceil(128);
        let grid_c = cols.div_ceil(128);
        let scales: Vec<u8> = vec![0.02f32; grid_r * grid_c]
            .into_iter()
            .flat_map(f32::to_le_bytes)
            .collect();
        let stem = name.strip_suffix(".weight").expect("weight suffix");
        tensors.insert(name.to_string(), ("F8_E4M3", vec![rows, cols], body));
        tensors.insert(
            format!("{stem}.weight_scale_inv"),
            ("F32", vec![grid_r, grid_c], scales),
        );
    }

    tensors.insert(
        "layers.0.input_layernorm.weight".to_string(),
        ("BF16", vec![HIDDEN], bf16_bytes(&vec![1.0; HIDDEN])),
    );
    add_fp8(
        &mut tensors,
        "layers.0.self_attn.q_proj.weight",
        Q_DIM,
        HIDDEN,
        1,
    );
    add_fp8(
        &mut tensors,
        "layers.0.self_attn.k_proj.weight",
        KV_DIM,
        HIDDEN,
        2,
    );
    add_fp8(
        &mut tensors,
        "layers.0.self_attn.v_proj.weight",
        KV_DIM,
        HIDDEN,
        3,
    );
    tensors.insert(
        "layers.0.self_attn.q_norm.weight".to_string(),
        ("BF16", vec![HEAD_DIM], bf16_bytes(&vec![1.0; HEAD_DIM])),
    );
    tensors.insert(
        "layers.0.self_attn.k_norm.weight".to_string(),
        ("BF16", vec![HEAD_DIM], bf16_bytes(&vec![1.0; HEAD_DIM])),
    );
    tensors.insert(
        "layers.0.attention_conv.base_kernel".to_string(),
        (
            "BF16",
            vec![2, 2, HIDDEN],
            patterned_bf16(2 * 2 * HIDDEN, 0.05, 4),
        ),
    );
    tensors.insert(
        "layers.0.attention_conv.kernel_projection.weight".to_string(),
        (
            "BF16",
            vec![DYNAMIC_WIDTH, HIDDEN],
            patterned_bf16(DYNAMIC_WIDTH * HIDDEN, 0.02, 5),
        ),
    );
    add_fp8(
        &mut tensors,
        "layers.0.self_attn.o_proj.weight",
        HIDDEN,
        Q_DIM,
        6,
    );
    tensors.insert(
        "layers.0.post_attention_layernorm.weight".to_string(),
        ("BF16", vec![HIDDEN], bf16_bytes(&vec![1.0; HIDDEN])),
    );
    tensors.insert(
        "layers.0.mlp_conv.base_kernel".to_string(),
        (
            "BF16",
            vec![2, 2, HIDDEN],
            patterned_bf16(2 * 2 * HIDDEN, 0.05, 7),
        ),
    );
    tensors.insert(
        "layers.0.mlp_conv.kernel_projection.weight".to_string(),
        (
            "BF16",
            vec![DYNAMIC_WIDTH, HIDDEN],
            patterned_bf16(DYNAMIC_WIDTH * HIDDEN, 0.02, 8),
        ),
    );
    add_fp8(
        &mut tensors,
        "layers.0.mlp.gate_proj.weight",
        INTERMEDIATE,
        HIDDEN,
        9,
    );
    add_fp8(
        &mut tensors,
        "layers.0.mlp.up_proj.weight",
        INTERMEDIATE,
        HIDDEN,
        10,
    );
    add_fp8(
        &mut tensors,
        "layers.0.mlp.down_proj.weight",
        HIDDEN,
        INTERMEDIATE,
        11,
    );

    tensors.insert(
        "fc.weight".to_string(),
        (
            "BF16",
            vec![HIDDEN, 2 * HIDDEN],
            patterned_bf16(HIDDEN * 2 * HIDDEN, 0.02, 12),
        ),
    );
    tensors.insert(
        "hidden_norm.weight".to_string(),
        ("BF16", vec![HIDDEN], bf16_bytes(&vec![1.0; HIDDEN])),
    );
    tensors.insert(
        "norm.weight".to_string(),
        ("BF16", vec![HIDDEN], bf16_bytes(&vec![1.0; HIDDEN])),
    );
    tensors.insert(
        "candidate_selector.hidden_projection.weight".to_string(),
        (
            "BF16",
            vec![SELECTOR_RANK, HIDDEN],
            patterned_bf16(SELECTOR_RANK * HIDDEN, 0.05, 13),
        ),
    );
    tensors.insert(
        "candidate_selector.predecessor_codebook".to_string(),
        (
            "BF16",
            vec![VOCAB, SELECTOR_RANK],
            patterned_bf16(VOCAB * SELECTOR_RANK, 0.05, 14),
        ),
    );
    tensors.insert(
        "candidate_selector.successor_codebook".to_string(),
        (
            "BF16",
            vec![VOCAB, SELECTOR_RANK],
            patterned_bf16(VOCAB * SELECTOR_RANK, 0.05, 15),
        ),
    );

    let mut header_map = serde_json::Map::new();
    let mut payload = Vec::new();
    for (name, (dtype, shape, bytes)) in tensors {
        let start = payload.len();
        let end = start + bytes.len();
        header_map.insert(
            name,
            serde_json::json!({
                "dtype": dtype,
                "shape": shape,
                "data_offsets": [start, end],
            }),
        );
        payload.extend_from_slice(&bytes);
    }
    let header_bytes =
        serde_json::to_vec(&serde_json::Value::Object(header_map)).expect("safetensors header");
    let mut file_bytes = Vec::with_capacity(8 + header_bytes.len() + payload.len());
    file_bytes.extend_from_slice(&(header_bytes.len() as u64).to_le_bytes());
    file_bytes.extend_from_slice(&header_bytes);
    file_bytes.extend_from_slice(&payload);
    fs::write(out.join("model.safetensors"), file_bytes).expect("write model.safetensors");
}

fn forced_spec_config(drafter: &Path) -> SpeculativeConfig {
    let mut cfg = SpeculativeConfig::new(drafter);
    cfg.enablement = spec::Enablement::Forced;
    cfg.lookup = spec::LookupWindow::new(64, 8);
    cfg.min_proposals = 1;
    cfg
}

fn greedy_request(text: &str, max_tokens: u32) -> GenerationRequest {
    let mut req = GenerationRequest::from_user(text.to_string());
    req.max_tokens = Some(max_tokens);
    req.sampling = SamplingOverrides {
        temperature: Some(0.0),
        do_sample: Some(false),
        ..Default::default()
    };
    req.seed = Some(0);
    req
}

fn collect_stream(stream: &engine::Stream) -> (String, engine::Outcome) {
    let mut text = String::new();
    while let Some(event) = stream.next_event() {
        match event {
            StreamEvent::Chunk { text: chunk } => text.push_str(&chunk),
            StreamEvent::Done(outcome) => return (text, outcome),
            StreamEvent::Failed(error) => panic!("stream failed unexpectedly: {error}"),
        }
    }
    panic!("stream closed without terminal outcome");
}

#[test]
fn single_stream_dflash2_uncapped_prefill_and_deferred_gdn_match_plain_engine() {
    let (_dir, model_dir, drafter_dir) = usable_target_and_drafter();
    let context = 512usize;

    let base_cfg = EngineConfig {
        context,
        queue_capacity: 8,
        max_concurrency: engine::GROUP_LIMIT,
        ignore_model_generation_config: true,
        overrides: SamplingOverrides {
            temperature: Some(0.0),
            do_sample: Some(false),
            ..Default::default()
        },
        prefix_cache: Some(PrefixCacheConfig {
            page_size: 16,
            gdn_chunk: 1,
            hot_bytes: 16 * 1024 * 1024,
            ttl_ms: 60_000,
            admission_total_bytes: 32 * 1024 * 1024,
            admission_session_bytes: 32 * 1024 * 1024,
            salt: "spec-parity".to_string(),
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
    };

    let mut spec_cfg = base_cfg.clone();
    spec_cfg.speculative = Some(forced_spec_config(&drafter_dir));

    // 38-token prompt (`> block_size = 8` and `> sliding_window = 16`, while keeping
    // `38 + 20 = 58 <= 63` within `fixture-q4`'s 32-dim head unsplit attention limit)
    // exercising uncapped prefill + 2-page prefix checkpoint capture + trailing ring commit.
    let long_prompt = "AlphaBravoCharlieDeltaEchoFoxtrotGolfX";
    // Second request sharing a 32-token cached prefix to verify prefix-cache restore + DFlash2.
    let cached_followup = "AlphaBravoCharlieDeltaEchoFoxtrot_Tail";

    let plain_engine = Engine::open(&model_dir, base_cfg).expect("open plain engine");
    let spec_engine = Engine::open(&model_dir, spec_cfg).expect("open speculative engine");

    // 1. Greedy uncached long prompt (batched single-sync verify draw path).
    let (plain_1, out_p1) = collect_stream(
        &plain_engine
            .submit(greedy_request(long_prompt, 20))
            .expect("submit plain 1"),
    );
    let (spec_1, out_s1) = collect_stream(
        &spec_engine
            .submit(greedy_request(long_prompt, 20))
            .expect("submit spec 1"),
    );
    assert_eq!(out_p1.finish_reason, FinishReason::MaxTokens);
    assert_eq!(out_s1.finish_reason, FinishReason::MaxTokens);
    assert_eq!(spec_1, plain_1, "uncapped prefill + DFlash2 greedy parity");

    // 2. Prefix-cache hit follow-up with dynamic repetition penalty (sequential per-row fallback draw path).
    let mut pen_req = greedy_request(cached_followup, 16);
    pen_req.sampling.repetition_penalty = Some(1.3);
    let (plain_2, _) = collect_stream(
        &plain_engine
            .submit(pen_req.clone())
            .expect("submit plain 2"),
    );
    let (spec_2, _) = collect_stream(&spec_engine.submit(pen_req).expect("submit spec 2"));
    assert_eq!(
        spec_2, plain_2,
        "prefix-restored + penalized DFlash2 parity"
    );

    plain_engine.shutdown();
    spec_engine.shutdown();
}

#[test]
fn dynamic_switch_between_dflash2_and_continuous_batching_preserves_parity_and_reclaims_kv_pages() {
    let (_dir, model_dir, drafter_dir) = usable_target_and_drafter();
    let page_size = 16usize;
    let context = 64usize;
    // `fixture-q4` has 1 full-attention layer, 2 kv_heads, head_dim = 32, BF16 (2B):
    // `slot_bytes = 2 (K+V) * 1 * 16 * 2 * 32 * 2 = 4096` bytes/page.
    // 4 pages/request * 2 concurrent requests = 8 pages total. Request A uses 4 pages
    // (`22 + 28 = 50` tokens -> 4 pages) and Request B uses 2 pages (`18 + 6 = 24` tokens -> 2 pages),
    // leaving only 2 free pages during peak concurrency; solo Request C (`20 + 18 = 38` tokens -> 3 pages)
    // can ONLY allocate its 3rd page if A and B released their KV pages cleanly!
    let slot_bytes = 2 * page_size * 2 * 32 * 2;
    let tight_pool_bytes = (8 * slot_bytes) as u64;

    let make_cfg = |speculative: Option<SpeculativeConfig>| EngineConfig {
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
        speculative,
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

    let prompt_a = "AlphaStreamSwitchToBat";
    let prompt_b = "BravoConcurrentReq";
    let prompt_c = "CharlieSoloAfterBatc";

    // 1. Plain serial greedy baselines.
    let plain = Engine::open(&model_dir, make_cfg(None)).expect("open plain engine");
    let (want_a, _) = collect_stream(
        &plain
            .submit(greedy_request(prompt_a, 28))
            .expect("serial A"),
    );
    let (want_b, _) = collect_stream(&plain.submit(greedy_request(prompt_b, 6)).expect("serial B"));
    let (want_c, _) = collect_stream(
        &plain
            .submit(greedy_request(prompt_c, 18))
            .expect("serial C"),
    );
    plain.shutdown();

    // 2. Speculative engine: 1-stream DFlash2 -> 2-stream `forward_batch` -> 1-stream DFlash2 -> solo Request C.
    let spec_engine = Engine::open(&model_dir, make_cfg(Some(forced_spec_config(&drafter_dir))))
        .expect("open speculative engine");

    let stream_a = spec_engine
        .submit(greedy_request(prompt_a, 28))
        .expect("submit A");

    // Wait until A has emitted >= 3 chunks in 1-stream DFlash2 mode (ensuring
    // `pending_gdn_rows > 0` is staged on GPU when B arrives!).
    let mut got_a = String::new();
    let mut initial_chunks = 0usize;
    let mut a_done = None;
    while initial_chunks < 3 {
        match stream_a.next_event().expect("A chunk event") {
            StreamEvent::Chunk { text } => {
                got_a.push_str(&text);
                initial_chunks += 1;
            }
            StreamEvent::Done(outcome) => {
                a_done = Some(outcome);
                break;
            }
            StreamEvent::Failed(error) => panic!("A failed before B joined: {error}"),
        }
    }

    // Submit B mid-flight -> triggers automatic GDN flush + `forward_batch`, then B
    // finishes early (6 tokens) while A continues back in 1-stream DFlash2!
    let stream_b = spec_engine
        .submit(greedy_request(prompt_b, 6))
        .expect("submit B");
    let (got_b, out_b) = collect_stream(&stream_b);
    assert_eq!(out_b.finish_reason, FinishReason::MaxTokens);
    assert_eq!(got_b, want_b, "Request B greedy parity across batch join");

    if a_done.is_none() {
        let (rest_a, out_a) = collect_stream(&stream_a);
        got_a.push_str(&rest_a);
        assert_eq!(out_a.finish_reason, FinishReason::MaxTokens);
    }
    assert_eq!(
        got_a, want_a,
        "Request A greedy parity across 1 -> 2 -> 1 DFlash2/batch transitions"
    );

    // Submit solo Request C after batch drains: proves zero leaked KV pages in
    // the tight 8-page pool AND clean resumption of 1-stream DFlash2!
    let (got_c, out_c) = collect_stream(
        &spec_engine
            .submit(greedy_request(prompt_c, 18))
            .expect("submit C"),
    );
    assert_eq!(out_c.finish_reason, FinishReason::MaxTokens);
    assert_eq!(
        got_c, want_c,
        "Request C greedy parity on solo DFlash2 resumption"
    );

    spec_engine.shutdown();
}

#[test]
fn model_deferred_gdn_commit_and_batch_handover_match_sequential_step_and_leak_zero_pages() {
    let dir = fixture_q4();
    let context = 64usize;
    let page_size = 16usize;

    let mut ref_model =
        Model::open_with_kv(&dir, context, &[], false, KvFormat::Fp32, page_size, None)
            .expect("ref model");
    let mut block_ref_model =
        Model::open_with_kv(&dir, context, &[], false, KvFormat::Fp32, page_size, None)
            .expect("block ref model");
    let mut spec_model =
        Model::open_with_kv(&dir, context, &[], false, KvFormat::Fp32, page_size, None)
            .expect("spec model");

    let layout =
        StateLayout::new_with_format(ref_model.config(), context, page_size, KvFormat::Fp32)
            .expect("layout");

    // True sequence of 24 accepted tokens across:
    // - 5 speculative rounds (`surviving = [1, 3, 5, 8, 2]` -> 19 tokens, covering
    //   0-accepted anchor-only, partial accepts, consecutive partial accepts, and full 8-accept),
    // - 2 `forward_batch` steps alongside a concurrent peer request,
    // - 1 final speculative round (`3` of `8` surviving), followed by `capture_gated_delta`.
    let true_tokens: Vec<u32> = (10..34).collect(); // 24 tokens total

    // Reference 1: pure token-by-token `step()` (FP32 1-row projections; agrees within
    // `5e-3` on Apple10 where multi-row blocks convert activations to FP16 `2^-10` for
    // `q4_matmul_tensor`, while Run 2 below pins 0-ULP / `1e-6` against multi-row `forward_block`).
    let mut ref_last_logits = Vec::new();
    for &tok in &true_tokens {
        let _ = ref_model.step(tok).expect("ref step");
        ref_last_logits = ref_model.last_logits().expect("ref logits");
    }
    let ref_gdn = capture_gated_delta(&ref_model, &layout).expect("ref gdn");

    // Reference 2: exact block-projection reference (`surviving = [2, 3, 5, 8, 2]` -> 20 tokens
    // + 1 `forward_batch` + 3-row `forward_block`) running `forward_block` ONLY on surviving
    // rows with zero rejected tokens, proving 0-ULP `conv_state` and `<= 1e-6` `recurrent_state`
    // parity when linear projections take the identical multi-row path.
    let exact_rounds = [2usize, 3, 5, 8, 2];
    let mut b_cursor = 0usize;
    for &surviving in &exact_rounds {
        block_ref_model
            .forward_block(&true_tokens[b_cursor..b_cursor + surviving], |_, _| Ok(()))
            .expect("block ref forward");
        b_cursor += surviving;
    }
    {
        let state_a = block_ref_model.take_state();
        let state_b = block_ref_model.new_request_state().expect("peer");
        let mut states = [state_a, state_b];
        block_ref_model
            .forward_batch(&mut states, &[true_tokens[b_cursor], 42], |_, _| Ok(()))
            .expect("block ref batch");
        b_cursor += 1;
        let [state_a, mut state_b] = states;
        state_b.reset();
        block_ref_model.put_state(state_a);
    }
    block_ref_model
        .forward_block(&true_tokens[b_cursor..b_cursor + 3], |_, _| Ok(()))
        .expect("block ref final");
    let block_ref_gdn = capture_gated_delta(&block_ref_model, &layout).expect("block ref gdn");

    // Run 1 on `spec_model`: `[1, 3, 5, 8, 2]` + 2 `forward_batch` + `3` speculative against `step()`!
    let rounds = [1usize, 3, 5, 8, 2];
    let mut cursor = 0usize;
    for (r_idx, &surviving) in rounds.iter().enumerate() {
        let mut block = vec![200 + r_idx as u32; 8];
        block[..surviving].copy_from_slice(&true_tokens[cursor..cursor + surviving]);
        spec_model
            .forward_block_speculative(&block)
            .expect("forward_block_speculative");
        if surviving < 8 {
            spec_model
                .rewind(cursor + surviving)
                .expect("rewind speculative block");
        }
        spec_model.commit_speculative_gdn(surviving);
        cursor += surviving;
    }
    assert_eq!(cursor, 19);
    assert_eq!(spec_model.pending_gdn_rows(), 2);

    // Hand over to `forward_batch` with a second concurrent request state!
    let state_a = spec_model.take_state();
    let state_b = spec_model.new_request_state().expect("peer state");
    let mut batch_states = [state_a, state_b];
    for step_idx in 0..2 {
        let batch_tok_a = true_tokens[cursor];
        cursor += 1;
        spec_model
            .forward_batch(&mut batch_states, &[batch_tok_a, 42 + step_idx], |_, _| {
                Ok(())
            })
            .expect("forward_batch flushes pending_gdn_rows automatically");
    }
    let [state_a, mut state_b] = batch_states;
    state_b.reset();
    drop(state_b);

    // Return `state_a` to single-stream `forward_block_speculative` for the final 3 true tokens!
    spec_model.put_state(state_a);
    assert_eq!(spec_model.pending_gdn_rows(), 0);
    let mut final_block = vec![250u32; 8];
    final_block[..3].copy_from_slice(&true_tokens[cursor..cursor + 3]);
    spec_model
        .forward_block_speculative(&final_block)
        .expect("final speculative block");
    let vocab = spec_model.config().vocab_size;
    let all_block_logits = spec_model
        .block_logits()
        .expect("block logits")
        .read_f32()
        .expect("read logits");
    let spec_last_logits = &all_block_logits[2 * vocab..3 * vocab];
    spec_model.rewind(cursor + 3).expect("final rewind");
    spec_model.commit_speculative_gdn(3);

    // Prefix-cache `capture_gated_delta` automatically flushes the final 3 pending GDN rows!
    let spec_gdn = capture_gated_delta(&spec_model, &layout).expect("spec gdn");
    assert_eq!(spec_model.pending_gdn_rows(), 0);

    // Reference: sequential `step()` (FP32 intermediate activations). Fused BF16-output
    // tensor projections (`in_proj_qkv` / `qkv` epilogues, 1 BF16 ULP = 2^-7 ≈ 7.8e-3)
    // in deferred speculative blocks allow up to 1.5e-2 relative drift across 4 layers.
    for (idx, (s_chunk, r_chunk)) in spec_gdn
        .convolution
        .as_chunks::<4>()
        .0
        .iter()
        .zip(ref_gdn.convolution.as_chunks::<4>().0.iter())
        .enumerate()
    {
        let got = f32::from_le_bytes(*s_chunk);
        let want = f32::from_le_bytes(*r_chunk);
        assert!(
            (got - want).abs() <= 1.5e-2 * want.abs().max(1.0),
            "conv mismatch vs step() at {idx}: got {got} vs want {want}"
        );
    }
    for (idx, (s_chunk, r_chunk)) in spec_gdn
        .recurrent
        .as_chunks::<4>()
        .0
        .iter()
        .zip(ref_gdn.recurrent.as_chunks::<4>().0.iter())
        .enumerate()
    {
        let got = f32::from_le_bytes(*s_chunk);
        let want = f32::from_le_bytes(*r_chunk);
        assert!(
            (got - want).abs() <= 1.5e-2 * want.abs().max(1.0),
            "recurrent mismatch vs step() at {idx}: got {got} vs want {want}"
        );
    }
    for (idx, (&got, &want)) in spec_last_logits
        .iter()
        .zip(ref_last_logits.iter())
        .enumerate()
    {
        assert!(
            (got - want).abs() <= 2.5e-2 * want.abs().max(1.0),
            "logit mismatch vs step() at {idx}: got {got} vs want {want}"
        );
    }

    // Run 2 on `spec_model` after `reset()`: `[2, 3, 5, 8, 2]` + 1 `forward_batch` + `3` speculative
    // vs `block_ref_model` -> 0-ULP bit-exact `conv_state` and `<= 1e-6` `recurrent_state`!
    spec_model.reset();
    assert_eq!(
        spec_model.kv_pool().used_pages(),
        0,
        "zero leaked KV pages after Run 1"
    );

    let mut cursor2 = 0usize;
    for (r_idx, &surviving) in exact_rounds.iter().enumerate() {
        let mut block = vec![300 + r_idx as u32; 8];
        block[..surviving].copy_from_slice(&true_tokens[cursor2..cursor2 + surviving]);
        spec_model
            .forward_block_speculative(&block)
            .expect("spec exact round");
        if surviving < 8 {
            spec_model.rewind(cursor2 + surviving).expect("rewind2");
        }
        spec_model.commit_speculative_gdn(surviving);
        cursor2 += surviving;
    }
    {
        let state_a = spec_model.take_state();
        let state_b = spec_model.new_request_state().expect("peer2");
        let mut states = [state_a, state_b];
        spec_model
            .forward_batch(&mut states, &[true_tokens[cursor2], 42], |_, _| Ok(()))
            .expect("spec batch2");
        cursor2 += 1;
        let [state_a, mut state_b] = states;
        state_b.reset();
        spec_model.put_state(state_a);
    }
    let mut final_block2 = vec![350u32; 8];
    final_block2[..3].copy_from_slice(&true_tokens[cursor2..cursor2 + 3]);
    spec_model
        .forward_block_speculative(&final_block2)
        .expect("spec final2");
    spec_model.rewind(cursor2 + 3).expect("final rewind2");
    spec_model.commit_speculative_gdn(3);
    let spec_gdn2 = capture_gated_delta(&spec_model, &layout).expect("spec gdn2");
    assert_eq!(
        spec_gdn2.convolution, block_ref_gdn.convolution,
        "0-ULP bit-exact conv_state parity against multi-row forward_block"
    );
    for (idx, (s_chunk, r_chunk)) in spec_gdn2
        .recurrent
        .as_chunks::<4>()
        .0
        .iter()
        .zip(block_ref_gdn.recurrent.as_chunks::<4>().0.iter())
        .enumerate()
    {
        let got = f32::from_le_bytes(*s_chunk);
        let want = f32::from_le_bytes(*r_chunk);
        assert!(
            (got - want).abs() <= 1e-6 * want.abs().max(1.0),
            "recurrent mismatch vs forward_block at {idx}: got {got} vs want {want}"
        );
    }

    spec_model.reset();
    block_ref_model.reset();
    ref_model.reset();
    assert_eq!(spec_model.kv_pool().used_pages(), 0, "zero leaked KV pages");
}
