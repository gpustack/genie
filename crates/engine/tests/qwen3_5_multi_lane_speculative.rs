//! Integration tests for Multi-Lane Batched DFlash2 Speculative Decoding:
//! 1. `Model::forward_batch_speculative_with` + `Model::commit_batch_speculative`
//!    across heterogeneous multi-lane blocks (uneven widths, branching trees,
//!    non-contiguous side-branch compactions, linear chains, hidden-state capture
//!    slicing, handover to `forward_batch`, and zero KV page leaks), plus
//!    negative input rejection gates.
//! 2. Concurrent `2x`, `4x`, and `8x` greedy DFlash2 speculative decoding in
//!    `Engine` (both `--no-prefix-cache` and `--prefix-cache`, and across
//!    `1x -> 4x -> 8x -> 1x` concurrency transitions) matching serial plain
//!    single-request `Engine` output bit-for-bit.

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::thread;

use engine::{
    Engine, EngineConfig, FinishReason, GenerationRequest, KvFormat, PrefixCacheConfig,
    SamplingOverrides, SpeculativeConfig, StreamEvent,
};
use qwen3_5::model::{Model, SpeculativeBatchLane, SpeculativeTree};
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
            "genie-multilane-spec-{tag}-{}-{unique}",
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
    const DYNAMIC_WIDTH: usize = 2 * 2 * (HIDDEN / 16);

    let config_json = serde_json::json!({
        "hidden_size": HIDDEN,
        "intermediate_size": INTERMEDIATE,
        "num_hidden_layers": 1,
        "num_target_layers": 4,
        "vocab_size": VOCAB,
        "is_causal": false,
        "sliding_window": 32,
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

/// Build tree metadata (`depths`, `ancestor_masks`, `conv_indices`) from `parent`.
fn build_tree_meta(parent: &[i32], conv_kernel_dim: usize) -> (Vec<u32>, Vec<u32>, Vec<i32>) {
    let w = parent.len();
    let mut depths = vec![0u32; w];
    let mut masks = vec![0u32; w];
    for r in 0..w {
        if parent[r] < 0 {
            depths[r] = 0;
            masks[r] = 1u32 << r;
        } else {
            let p = parent[r] as usize;
            depths[r] = depths[p] + 1;
            masks[r] = masks[p] | (1u32 << r);
        }
    }
    let state_rows = conv_kernel_dim.saturating_sub(1);
    let mut conv_indices = Vec::with_capacity(w * conv_kernel_dim);
    for r in 0..w {
        let mut chain = Vec::with_capacity(w);
        let mut cur = r as i32;
        while cur >= 0 {
            chain.push(cur as usize);
            cur = parent[cur as usize];
        }
        chain.reverse();
        let mut seq: Vec<i32> = (0..state_rows as i32).collect();
        for node in chain {
            seq.push((state_rows + node) as i32);
        }
        conv_indices.extend_from_slice(&seq[seq.len() - conv_kernel_dim..]);
    }
    (depths, masks, conv_indices)
}

#[test]
fn model_multi_lane_speculative_trees_chains_and_capture_match_serial_and_reject_bad_inputs() {
    let dir = fixture_q4();
    let context = 64usize;
    let page_size = 16usize;

    let mut spec_model =
        Model::open_with_kv(&dir, context, &[], false, KvFormat::Fp32, page_size, None)
            .expect("spec model");
    let conv_k = spec_model.config().linear_conv_kernel_dim;
    let hidden = spec_model.config().hidden_size;
    let vocab = spec_model.config().vocab_size;
    let layout =
        StateLayout::new_with_format(spec_model.config(), context, page_size, KvFormat::Fp32)
            .expect("layout");

    // Negative gate checks: feed invalid shapes/indices and require immediate rejection.
    {
        let mut s0 = spec_model.new_request_state().expect("s0");
        assert!(
            spec_model.forward_batch_speculative(&mut [], &[]).is_err(),
            "empty batch must be rejected"
        );
        let lane = SpeculativeBatchLane::chain(&[10, 11]);
        assert!(
            spec_model
                .forward_batch_speculative(std::slice::from_mut(&mut s0), &[lane, lane])
                .is_err(),
            "mismatched state vs lane count must be rejected"
        );
        s0.reset();
    }

    // Plan hidden capture across layers [0, 3] for up to 32 total verify rows.
    spec_model
        .capture_hidden(&[0, 3], 32)
        .expect("capture_hidden");

    // 3 concurrent lanes with distinct token trajectories:
    // Lane 0: 3(side-branch) + 2(chain) + 8(full chain) + 1(forward_batch) + 3(chain) = 17 tokens
    // Lane 1: 1(anchor-only) + 3(tree spine) + 5(uneven W=6 chain) + 1(forward_batch) + 2(chain) = 12 tokens
    // Lane 2: 4(chain) + 3(side-branch) + 3(uneven W=5 chain) + 1(forward_batch) + 4(chain) = 15 tokens
    let seq0: Vec<u32> = (10..27).collect();
    let seq1: Vec<u32> = (40..52).collect();
    let seq2: Vec<u32> = (70..85).collect();

    // Build per-lane serial references using `step()` (FP32 reference; tolerance 5e-3 on Apple10
    // where multi-row blocks run FP16-input tensor matmuls).
    let run_serial_ref = |seq: &[u32]| -> (qwen3_5::prefix::GatedDelta, Vec<f32>, Vec<Vec<f32>>) {
        let mut m = Model::open_with_kv(&dir, context, &[], false, KvFormat::Fp32, page_size, None)
            .expect("ref model");
        m.capture_hidden(&[0, 3], seq.len()).expect("ref capture");
        m.forward_block(seq, |_, _| Ok(())).expect("ref block");
        let gdn = capture_gated_delta(&m, &layout).expect("ref gdn");
        let all_logits = m
            .block_logits()
            .expect("ref block logits")
            .read_f32()
            .expect("read ref logits");
        let last_logits = all_logits[(seq.len() - 1) * vocab..seq.len() * vocab].to_vec();
        let cap_slots: Vec<Vec<f32>> = m
            .captured()
            .expect("ref captured")
            .slots()
            .iter()
            .map(|slot| slot.read_f32().expect("read ref slot"))
            .collect();
        (gdn, last_logits, cap_slots)
    };
    let (ref_gdn0, ref_logits0, ref_cap0) = run_serial_ref(&seq0);
    let (ref_gdn1, ref_logits1, ref_cap1) = run_serial_ref(&seq1);
    let (ref_gdn2, ref_logits2, ref_cap2) = run_serial_ref(&seq2);

    let s0 = spec_model.take_state();
    let s1 = spec_model.new_request_state().expect("s1");
    let s2 = spec_model.new_request_state().expect("s2");
    let mut states = [s0, s1, s2];
    let mut cur = [0usize, 0, 0];

    // Round 1:
    // - Lane 0: branching tree width 6 (`parent = [-1, 0, 1, 0, 3, 4]`), side branch `[0, 3, 4]` wins!
    // - Lane 1: chain width 8, only anchor `[0]` survives!
    // - Lane 2: chain width 8, prefix `[0, 1, 2, 3]` survives!
    let r1_parent0 = [-1i32, 0, 1, 0, 3, 4];
    let (r1_d0, r1_m0, r1_c0) = build_tree_meta(&r1_parent0, conv_k);
    let r1_toks0 = [seq0[0], 201, 202, seq0[1], seq0[2], 205];
    let r1_tree0 = SpeculativeTree {
        tokens: &r1_toks0,
        parent: &r1_parent0,
        depths: &r1_d0,
        ancestor_masks: &r1_m0,
        conv_indices: &r1_c0,
    };
    let mut r1_toks1 = [210u32; 8];
    r1_toks1[0] = seq1[0];
    let mut r1_toks2 = [220u32; 8];
    r1_toks2[..4].copy_from_slice(&seq2[0..4]);

    spec_model
        .forward_batch_speculative(
            &mut states,
            &[
                SpeculativeBatchLane::tree(&r1_tree0),
                SpeculativeBatchLane::chain(&r1_toks1),
                SpeculativeBatchLane::chain(&r1_toks2),
            ],
        )
        .expect("round 1 forward_batch_speculative");

    // Negative gate check on commit_batch_speculative: non-increasing accepted_rows must fail
    // without corrupting state, then valid commit succeeds.
    assert!(
        spec_model
            .commit_batch_speculative(&mut states, &[&[0, 4, 3][..], &[0], &[0, 1, 2, 3]])
            .is_err(),
        "out-of-order accepted_rows must be rejected"
    );

    spec_model
        .commit_batch_speculative(&mut states, &[&[0, 3, 4][..], &[0], &[0, 1, 2, 3]])
        .expect("round 1 commit_batch_speculative");

    // Verify captured hidden states after side-branch compaction for all 3 lanes!
    // Offsets in capture slots: lane 0 at row 0 (3 surviving), lane 1 at row 6 (1 surviving),
    // lane 2 at row 14 (4 surviving).
    {
        let plan = spec_model.captured().expect("captured plan");
        for (slot_idx, slot) in plan.slots().iter().enumerate() {
            let got = slot.read_f32().expect("read slot");
            for r in 0..3 {
                let g_slice = &got[r * hidden..(r + 1) * hidden];
                let w_slice = &ref_cap0[slot_idx][(cur[0] + r) * hidden..(cur[0] + r + 1) * hidden];
                for (g, w) in g_slice.iter().zip(w_slice.iter()) {
                    assert!(
                        (g - w).abs() <= 5e-3 * w.abs().max(1.0),
                        "r1 lane0 capture mismatch slot {slot_idx} row {r}: {g} vs {w}"
                    );
                }
            }
            {
                let g_slice = &got[6 * hidden..7 * hidden];
                let w_slice = &ref_cap1[slot_idx][cur[1] * hidden..(cur[1] + 1) * hidden];
                for (g, w) in g_slice.iter().zip(w_slice.iter()) {
                    assert!(
                        (g - w).abs() <= 5e-3 * w.abs().max(1.0),
                        "r1 lane1 capture mismatch slot {slot_idx}: {g} vs {w}"
                    );
                }
            }
            for r in 0..4 {
                let g_slice = &got[(14 + r) * hidden..(14 + r + 1) * hidden];
                let w_slice = &ref_cap2[slot_idx][(cur[2] + r) * hidden..(cur[2] + r + 1) * hidden];
                for (g, w) in g_slice.iter().zip(w_slice.iter()) {
                    assert!(
                        (g - w).abs() <= 5e-3 * w.abs().max(1.0),
                        "r1 lane2 capture mismatch slot {slot_idx} row {r}: {g} vs {w}"
                    );
                }
            }
        }
    }
    cur[0] += 3;
    cur[1] += 1;
    cur[2] += 4;

    // Round 2:
    // - Lane 0: chain width 8, 2 surviving
    // - Lane 1: branching tree width 6 (`parent = [-1, 0, 1, 2, 0, 4]`), main spine `[0, 1, 2]` wins
    // - Lane 2: branching tree width 6 (`parent = [-1, 0, 1, 0, 3, 4]`), side branch `[0, 3, 4]` wins
    let mut r2_toks0 = [230u32; 8];
    r2_toks0[..2].copy_from_slice(&seq0[cur[0]..cur[0] + 2]);

    let r2_parent1 = [-1i32, 0, 1, 2, 0, 4];
    let (r2_d1, r2_m1, r2_c1) = build_tree_meta(&r2_parent1, conv_k);
    let r2_toks1 = [
        seq1[cur[1]],
        seq1[cur[1] + 1],
        seq1[cur[1] + 2],
        241,
        242,
        243,
    ];
    let r2_tree1 = SpeculativeTree {
        tokens: &r2_toks1,
        parent: &r2_parent1,
        depths: &r2_d1,
        ancestor_masks: &r2_m1,
        conv_indices: &r2_c1,
    };

    let r2_parent2 = [-1i32, 0, 1, 0, 3, 4];
    let (r2_d2, r2_m2, r2_c2) = build_tree_meta(&r2_parent2, conv_k);
    let r2_toks2 = [
        seq2[cur[2]],
        251,
        252,
        seq2[cur[2] + 1],
        seq2[cur[2] + 2],
        255,
    ];
    let r2_tree2 = SpeculativeTree {
        tokens: &r2_toks2,
        parent: &r2_parent2,
        depths: &r2_d2,
        ancestor_masks: &r2_m2,
        conv_indices: &r2_c2,
    };

    spec_model
        .forward_batch_speculative(
            &mut states,
            &[
                SpeculativeBatchLane::chain(&r2_toks0),
                SpeculativeBatchLane::tree(&r2_tree1),
                SpeculativeBatchLane::tree(&r2_tree2),
            ],
        )
        .expect("round 2 forward_batch_speculative");
    spec_model
        .commit_batch_speculative(&mut states, &[&[0, 1][..], &[0, 1, 2], &[0, 3, 4]])
        .expect("round 2 commit_batch_speculative");
    cur[0] += 2;
    cur[1] += 3;
    cur[2] += 3;

    // Round 3: uneven widths (8, 6, 5)
    // - Lane 0: full 8 of 8 accepted
    // - Lane 1: 5 of 6 accepted
    // - Lane 2: 3 of 5 accepted
    let mut r3_toks0 = [0u32; 8];
    r3_toks0.copy_from_slice(&seq0[cur[0]..cur[0] + 8]);
    let mut r3_toks1 = [260u32; 6];
    r3_toks1[..5].copy_from_slice(&seq1[cur[1]..cur[1] + 5]);
    let mut r3_toks2 = [270u32; 5];
    r3_toks2[..3].copy_from_slice(&seq2[cur[2]..cur[2] + 3]);

    spec_model
        .forward_batch_speculative(
            &mut states,
            &[
                SpeculativeBatchLane::chain(&r3_toks0),
                SpeculativeBatchLane::chain(&r3_toks1),
                SpeculativeBatchLane::chain(&r3_toks2),
            ],
        )
        .expect("round 3 forward_batch_speculative");
    spec_model
        .commit_batch_speculative(
            &mut states,
            &[&[0, 1, 2, 3, 4, 5, 6, 7][..], &[0, 1, 2, 3, 4], &[0, 1, 2]],
        )
        .expect("round 3 commit_batch_speculative");
    cur[0] += 8;
    cur[1] += 5;
    cur[2] += 3;

    // Hand over all 3 states to 1-token `forward_batch` (must flush all 3 states' pending GDN rows).
    spec_model
        .forward_batch(
            &mut states,
            &[seq0[cur[0]], seq1[cur[1]], seq2[cur[2]]],
            |_, _| Ok(()),
        )
        .expect("forward_batch handover");
    cur[0] += 1;
    cur[1] += 1;
    cur[2] += 1;

    // Final Round 4: speculative verify after `forward_batch`!
    // - Lane 0: 3 of 8 (`cur[0] = 14..17`)
    // - Lane 1: 2 of 8 (`cur[1] = 10..12`)
    // - Lane 2: 4 of 8 (`cur[2] = 11..15`)
    let mut r4_toks0 = [280u32; 8];
    r4_toks0[..3].copy_from_slice(&seq0[cur[0]..cur[0] + 3]);
    let mut r4_toks1 = [281u32; 8];
    r4_toks1[..2].copy_from_slice(&seq1[cur[1]..cur[1] + 2]);
    let mut r4_toks2 = [282u32; 8];
    r4_toks2[..4].copy_from_slice(&seq2[cur[2]..cur[2] + 4]);

    spec_model
        .forward_batch_speculative_with(
            &mut states,
            &[
                SpeculativeBatchLane::chain(&r4_toks0),
                SpeculativeBatchLane::chain(&r4_toks1),
                SpeculativeBatchLane::chain(&r4_toks2),
            ],
            |_enc, _logits_buf| Ok(()),
        )
        .expect("round 4 forward_batch_speculative_with");
    let r4_logits_all = spec_model
        .block_logits()
        .expect("round 4 block_logits")
        .read_f32()
        .expect("read round 4 logits");
    spec_model
        .commit_batch_speculative(&mut states, &[&[0, 1, 2][..], &[0, 1], &[0, 1, 2, 3]])
        .expect("round 4 commit_batch_speculative");

    // Check final surviving row logits for all 3 lanes against the serial `forward_block`
    // reference: Lane 0 row 2 (global row 2), Lane 1 row 1 (global row 9), Lane 2 row 3
    // (global row 19). Fused BF16-output tensor projections (`in_proj_qkv` / `qkv` epilogues,
    // 1 BF16 ULP = 2^-7 ≈ 7.8e-3) in multi-lane speculative rounds allow up to 1.5e-2
    // relative drift across 4 layers (observed max ~9.4e-3 logits, ~6.4e-3 GDN conv).
    let check_vec = |label: &str, got: &[f32], want: &[f32]| {
        assert_eq!(got.len(), want.len(), "{label} len");
        for (i, (&g, &w)) in got.iter().zip(want.iter()).enumerate() {
            assert!(
                (g - w).abs() <= 1.5e-2 * w.abs().max(1.0),
                "{label} mismatch at {i}: got {g} vs want {w}"
            );
        }
    };
    check_vec(
        "lane0 final logits",
        &r4_logits_all[2 * vocab..3 * vocab],
        &ref_logits0,
    );
    check_vec(
        "lane1 final logits",
        &r4_logits_all[9 * vocab..10 * vocab],
        &ref_logits1,
    );
    check_vec(
        "lane2 final logits",
        &r4_logits_all[19 * vocab..20 * vocab],
        &ref_logits2,
    );

    // Put each state back into `spec_model`, capture GDN state (auto-flushing pending_gdn_rows),
    // verify against reference, and reset to confirm zero leaked KV pages!
    let [s0, mut s1, mut s2] = states;
    let check_gdn =
        |label: &str, got: &qwen3_5::prefix::GatedDelta, want: &qwen3_5::prefix::GatedDelta| {
            for (idx, (gc, wc)) in got
                .convolution
                .as_chunks::<4>()
                .0
                .iter()
                .zip(want.convolution.as_chunks::<4>().0.iter())
                .enumerate()
            {
                let g = f32::from_le_bytes(*gc);
                let w = f32::from_le_bytes(*wc);
                assert!(
                    (g - w).abs() <= 1.5e-2 * w.abs().max(1.0),
                    "{label} conv mismatch at {idx}: {g} vs {w}"
                );
            }
            for (idx, (gc, wc)) in got
                .recurrent
                .as_chunks::<4>()
                .0
                .iter()
                .zip(want.recurrent.as_chunks::<4>().0.iter())
                .enumerate()
            {
                let g = f32::from_le_bytes(*gc);
                let w = f32::from_le_bytes(*wc);
                assert!(
                    (g - w).abs() <= 1.5e-2 * w.abs().max(1.0),
                    "{label} recurrent mismatch at {idx}: {g} vs {w}"
                );
            }
        };

    spec_model.put_state(s0);
    let got_gdn0 = capture_gated_delta(&spec_model, &layout).expect("got_gdn0");
    check_gdn("lane0", &got_gdn0, &ref_gdn0);
    spec_model.reset();

    let prev = spec_model.take_state();
    drop(prev);
    spec_model.put_state(s1);
    let got_gdn1 = capture_gated_delta(&spec_model, &layout).expect("got_gdn1");
    check_gdn("lane1", &got_gdn1, &ref_gdn1);
    s1 = spec_model.take_state();
    s1.reset();
    drop(s1);

    spec_model.put_state(s2);
    let got_gdn2 = capture_gated_delta(&spec_model, &layout).expect("got_gdn2");
    check_gdn("lane2", &got_gdn2, &ref_gdn2);
    s2 = spec_model.take_state();
    s2.reset();
    spec_model.put_state(s2);
    spec_model.reset();

    assert_eq!(
        spec_model.kv_pool().used_pages(),
        0,
        "zero leaked KV pages after multi-lane speculative run"
    );
}

#[test]
fn concurrent_2x_4x_8x_batched_dflash2_preserves_exact_greedy_parity_with_and_without_prefix_cache()
{
    let (_dir, model_dir, drafter_dir) = usable_target_and_drafter();
    // Keep prompt + max_tokens + block_size <= 60 within `fixture-q4`'s 32-dim head context=64 limit.
    let context = 64usize;

    let prompts = [
        ("SharedPrefixAlpha_Lane0", 18u32),
        ("SharedPrefixAlpha_Lane1", 16u32),
        ("BravoDistinctPrompt_2", 20u32),
        ("CharlieDistinctPrompt_3", 14u32),
        ("DeltaDistinctPrompt_4", 18u32),
        ("EchoDistinctPrompt_5", 12u32),
        ("FoxtrotDistinctPrompt_6", 16u32),
        ("GolfDistinctPrompt_7", 15u32),
    ];

    let make_cfg = |speculative: Option<SpeculativeConfig>, with_prefix: bool| EngineConfig {
        context,
        queue_capacity: 16,
        max_concurrency: 8,
        ignore_model_generation_config: true,
        overrides: SamplingOverrides {
            temperature: Some(0.0),
            do_sample: Some(false),
            ..Default::default()
        },
        prefix_cache: with_prefix.then(|| PrefixCacheConfig {
            page_size: 16,
            gdn_chunk: 1,
            hot_bytes: 16 * 1024 * 1024,
            ttl_ms: 60_000,
            admission_total_bytes: 32 * 1024 * 1024,
            admission_session_bytes: 32 * 1024 * 1024,
            salt: "multilane-spec".to_string(),
            cold_dir: None,
            cold_disk_quota: None,
        }),
        speculative,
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

    // 1. Serial single-request plain greedy ground truth.
    let plain = Engine::open(&model_dir, make_cfg(None, false)).expect("open plain engine");
    let mut expected = Vec::with_capacity(prompts.len());
    for &(prompt, max_toks) in &prompts {
        let (text, out) = collect_stream(
            &plain
                .submit(greedy_request(prompt, max_toks))
                .expect("submit plain"),
        );
        assert_eq!(out.finish_reason, FinishReason::MaxTokens);
        expected.push(text);
    }
    plain.shutdown();

    // 2. Test 2x, 4x, and 8x concurrent DFlash2 without prefix cache AND with prefix cache.
    for with_prefix in [false, true] {
        let spec_engine = Engine::open(
            &model_dir,
            make_cfg(Some(forced_spec_config(&drafter_dir)), with_prefix),
        )
        .expect("open speculative engine");

        for conc in [2usize, 4, 8] {
            let streams: Vec<_> = (0..conc)
                .map(|i| {
                    let (prompt, max_toks) = prompts[i];
                    spec_engine
                        .submit(greedy_request(prompt, max_toks))
                        .expect("submit concurrent spec")
                })
                .collect();

            let results: Vec<(String, engine::Outcome)> = thread::scope(|scope| {
                let handles: Vec<_> = streams
                    .iter()
                    .map(|stream| scope.spawn(move || collect_stream(stream)))
                    .collect();
                handles
                    .into_iter()
                    .map(|h| h.join().expect("join"))
                    .collect()
            });

            for (i, (got, out)) in results.into_iter().enumerate() {
                assert_eq!(
                    out.finish_reason,
                    FinishReason::MaxTokens,
                    "conc={conc} prefix={with_prefix} lane={i} finish_reason"
                );
                assert_eq!(
                    got, expected[i],
                    "conc={conc} prefix={with_prefix} lane={i} greedy parity mismatch"
                );
            }
        }

        // Follow with a solo 1x request to verify clean transition from multi-lane -> 1x DFlash2!
        let (solo_got, solo_out) = collect_stream(
            &spec_engine
                .submit(greedy_request(prompts[0].0, prompts[0].1))
                .expect("submit solo after 8x"),
        );
        assert_eq!(solo_out.finish_reason, FinishReason::MaxTokens);
        assert_eq!(
            solo_got, expected[0],
            "solo 1x request after 8x batch parity (prefix={with_prefix})"
        );

        spec_engine.shutdown();
    }

    // 3. Also verify multi-lane linear-chain drafting (`confidence_threshold = Some(0.0)`
    // disables tree edge selection and exercises `commit_and_draft_chains_batch`).
    {
        let mut chain_spec = forced_spec_config(&drafter_dir);
        chain_spec.confidence_threshold = Some(0.0);
        let chain_engine =
            Engine::open(&model_dir, make_cfg(Some(chain_spec), false)).expect("open chain engine");
        let streams: Vec<_> = (0..4)
            .map(|i| {
                let (prompt, max_toks) = prompts[i];
                chain_engine
                    .submit(greedy_request(prompt, max_toks))
                    .expect("submit chain concurrent")
            })
            .collect();
        let results: Vec<(String, engine::Outcome)> = thread::scope(|scope| {
            let handles: Vec<_> = streams
                .iter()
                .map(|stream| scope.spawn(move || collect_stream(stream)))
                .collect();
            handles
                .into_iter()
                .map(|h| h.join().expect("join"))
                .collect()
        });
        for (i, (got, out)) in results.into_iter().enumerate() {
            assert_eq!(out.finish_reason, FinishReason::MaxTokens);
            assert_eq!(got, expected[i], "4x chain-mode greedy parity lane={i}");
        }
        chain_engine.shutdown();
    }
}
